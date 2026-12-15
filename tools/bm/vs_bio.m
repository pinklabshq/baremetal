// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/bio.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define BIO_VS_TRIAL_SAMPLES 5
#define BIO_VS_TRIAL_WARM_NS 10000000ull
#define BIO_VS_CPU_PARTS 10u

typedef enum bio_vs_case {
    BIO_VS_GPU_SW_DNA = 0,
    BIO_VS_HETERO_SW_DNA = 1,
    BIO_VS_GPU_MYERS_ED = 2,
    BIO_VS_HETERO_MYERS_ED = 3,
    BIO_VS_HETERO_MINIMIZERS = 4,
    BIO_VS_HETERO_FM_SEARCH = 5,
} bio_vs_case;

typedef enum bio_cand_kind {
    BIO_CAND_SW_GCD32 = 0,
    BIO_CAND_SW_GCD16 = 1,
    BIO_CAND_MYERS_WF32 = 2,
    BIO_CAND_MYERS_WF16 = 3,
    BIO_CAND_MIN_DEQUE = 4,
    BIO_CAND_MIN_SCAN = 5,
    BIO_CAND_FM_STD = 6,
    BIO_CAND_FM_SB = 7,
} bio_cand_kind;

static id<MTLDevice> g_bio_dev;
static id<MTLCommandQueue> g_bio_queue;

static bm_status open_bio_metal(char *message, size_t message_size)
{
    if (g_bio_dev != nil) {
        return BM_OK;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (q == nil) {
        snprintf(message, message_size, "Metal refused command queue");
        return BM_ERR_METAL;
    }
    g_bio_dev = dev;
    g_bio_queue = q;
    return BM_OK;
}

static inline uint64_t bio_sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static int bio_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double bio_median(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), bio_cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double bio_shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static id<MTLBuffer> bio_new_shared(size_t bytes)
{
    return [g_bio_dev newBufferWithLength:bytes > 0u ? bytes : 16u
                                  options:MTLResourceStorageModeShared];
}

static const uint8_t g_vs_dna_lut[256] = {
    ['A'] = 1u, ['a'] = 1u, ['C'] = 2u, ['c'] = 2u,
    ['G'] = 3u, ['g'] = 3u, ['T'] = 4u, ['t'] = 4u,
};

static inline uint8_t vs_decode_dna(uint8_t ch)
{
    uint8_t v = g_vs_dna_lut[ch];
    return v == 0u ? 0xFFu : (uint8_t)(v - 1u);
}

typedef struct bio_vs_dq {
    uint64_t hash;
    uint32_t pos;
    uint32_t strand;
} bio_vs_dq;

typedef struct bio_vs_cand {
    const char *name;
    bio_cand_kind kind;
} bio_vs_cand;

typedef struct bio_vs_state {
    bio_vs_case which;
    int is_hetero;
    uint32_t d0, d1, d2;
    bm_gpu_bio *eng;
    bio_vs_cand winner;

    // SW / Myers buffers
    bm_bio_align_desc adesc;
    bm_bio_myers_desc mdesc;
    id<MTLBuffer> o_q, o_r, o_mat, o_out;
    id<MTLBuffer> b_q, b_r, b_out;
    // Preallocated 10-core GCD DP scratch (zero malloc inside timing!)
    int32_t *gcd_dp32;  // BIO_VS_CPU_PARTS * 2 * (Lq + 1)
    int16_t *gcd_dp16;  // BIO_VS_CPU_PARTS * 2 * (Lq + 1)

    // Minimizer buffers
    bm_bio_minimizer_desc mindesc;
    id<MTLBuffer> o_seq, o_min;
    id<MTLBuffer> b_seq, b_min;
    uint32_t o_min_cnt;
    uint32_t b_min_cnt;
    uint32_t min_part_cnt[BIO_VS_CPU_PARTS];
    bm_bio_minimizer *min_wave_tmp; // preallocated 1-pass wave scratch (zero malloc)
    uint32_t min_wave_per_part;
    bio_vs_dq *min_dq;  // BIO_VS_CPU_PARTS * dq_sz
    uint32_t min_dq_sz;

    // FM-Index buffers
    bm_bio_fm_count_desc fdesc;
    id<MTLBuffer> o_idx, o_reads, o_fm_out;
    id<MTLBuffer> b_idx, b_reads, b_fm_out;
} bio_vs_state;

// ---------------------------------------------------------------------------
// Realistic Mutated DNA Data Generators (Strictly Outside Timing)
// ---------------------------------------------------------------------------

static void fill_mutated_dna_pairs(uint32_t B, uint32_t lq, uint32_t lr,
                                   uint8_t *Q, uint8_t *R)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / BIO_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / BIO_VS_CPU_PARTS);
        uint64_t rng =
            0xB1011001ull ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        for (uint32_t b = b0; b < b1; b++) {
            uint8_t *rp = R + (size_t)b * lr;
            uint8_t *qp = Q + (size_t)b * lq;
            for (uint32_t j = 0u; j < lr; j++) {
                rp[j] = (uint8_t)(bio_sm64(&rng) & 3u);
            }
            // Start query at varied offset in ref, applying ~8% SNPs + ~3% indels.
            uint32_t rpos =
                (lr > 16u) ? (uint32_t)(bio_sm64(&rng) % (lr / 8u + 1u)) : 0u;
            for (uint32_t i = 0u; i < lq; i++) {
                uint64_t rv = bio_sm64(&rng);
                uint32_t ev = (uint32_t)(rv % 100u);
                if (rpos < lr && ev < 88u) {
                    qp[i] = rp[rpos++];
                } else if (rpos < lr && ev < 96u) {
                    qp[i] = (uint8_t)((rp[rpos++] + 1u + ((rv >> 8) % 3u)) & 3u);
                } else if (ev < 98u && rpos + 2u < lr) {
                    rpos += 1u + (uint32_t)((rv >> 16) % 3u);
                    qp[i] = (rpos < lr) ? rp[rpos++] : (uint8_t)((rv >> 24) & 3u);
                } else {
                    qp[i] = (uint8_t)((rv >> 20) & 3u);
                }
            }
        }
    });
}

static void fill_realistic_fasta(uint32_t N, uint8_t *seq)
{
    static const uint8_t bases[4] = {'A', 'C', 'G', 'T'};
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * part) / BIO_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (part + 1u)) / BIO_VS_CPU_PARTS);
        uint64_t rng =
            0xB1022003ull ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        for (uint32_t i = i0; i < i1; i++) {
            uint64_t rv = bio_sm64(&rng);
            // ~0.5% scattered ambiguous 'N' bases
            if ((rv % 200u) == 0u) {
                seq[i] = (uint8_t)'N';
            } else {
                seq[i] = bases[(rv >> 10) & 3u];
            }
        }
    });
}

static void fill_fm_ref_and_reads(uint32_t ref_len, uint32_t n_reads,
                                  uint32_t read_len, uint8_t *ref,
                                  uint8_t *reads)
{
    static const uint8_t bases[4] = {'A', 'C', 'G', 'T'};
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)ref_len * part) / BIO_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)ref_len * (part + 1u)) / BIO_VS_CPU_PARTS);
        uint64_t rng =
            0xB1033005ull ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        for (uint32_t i = i0; i < i1; i++) {
            ref[i] = bases[bio_sm64(&rng) & 3u];
        }
    });
    // Plant 16 short repeat motifs so multi-hit intervals occur naturally.
    if (ref_len >= 4096u) {
        for (uint32_t m = 0u; m < 16u; m++) {
            uint32_t src = 128u + m * 200u;
            for (uint32_t c = 1u; c <= 4u; c++) {
                uint32_t dst = src + c * (ref_len / 5u);
                if (dst + 64u < ref_len) {
                    memcpy(ref + dst, ref + src, 64u);
                }
            }
        }
    }
    dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t r0 = (uint32_t)(((uint64_t)n_reads * part) / BIO_VS_CPU_PARTS);
        uint32_t r1 =
            (uint32_t)(((uint64_t)n_reads * (part + 1u)) / BIO_VS_CPU_PARTS);
        uint64_t rng =
            0xB1044007ull ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        uint32_t max_off = (ref_len > read_len) ? (ref_len - read_len) : 1u;
        for (uint32_t r = r0; r < r1; r++) {
            uint8_t *dst = reads + (size_t)r * read_len;
            uint64_t rv = bio_sm64(&rng);
            uint32_t off = (uint32_t)(rv % max_off);
            memcpy(dst, ref + off, read_len);
            // ~30% reads receive 1-2 realistic SNPs (exercising early exits)
            if ((rv % 10u) >= 7u) {
                uint32_t pos = (uint32_t)((rv >> 16) % read_len);
                uint8_t cur = vs_decode_dna(dst[pos]);
                dst[pos] = bases[(cur + 1u + ((rv >> 24) % 3u)) & 3u];
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Zero-Malloc 10-Core GCD Baselines
// ---------------------------------------------------------------------------

static void base_sw_gcd32(bio_vs_state *st)
{
    const uint32_t B = st->d0, lq = st->d1, lr = st->d2;
    const uint8_t *Q = (const uint8_t *)st->b_q.contents;
    const uint8_t *R = (const uint8_t *)st->b_r.contents;
    bm_bio_align_result *out = (bm_bio_align_result *)st->b_out.contents;
    int32_t *dp_all = st->gcd_dp32;
    const int32_t match = 2, mis = -4, go_ge = 7, ge = 1;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / BIO_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / BIO_VS_CPU_PARTS);
        int32_t *H = dp_all + part * (size_t)(2u * (lq + 1u));
        int32_t *E = H + (lq + 1u);
        for (uint32_t b = b0; b < b1; b++) {
            const uint8_t *qp = Q + (size_t)b * lq;
            const uint8_t *rp = R + (size_t)b * lr;
            memset(H, 0, (size_t)lq * sizeof(int32_t));
            memset(E, 0, (size_t)lq * sizeof(int32_t));
            int32_t best = 0;
            uint32_t bi = 0u, bj = 0u;
            for (uint32_t j = 0u; j < lr; j++) {
                uint8_t rc = rp[j];
                int32_t hd = 0, f = 0, cm = 0;
                for (uint32_t i = 0u; i < lq; i++) {
                    int32_t hl = H[i], el = E[i];
                    int32_t dg = hd + ((qp[i] == rc) ? match : mis);
                    int32_t h = dg > 0 ? dg : 0;
                    if (el > h) h = el;
                    if (f > h) h = f;
                    hd = hl;
                    H[i] = h;
                    if (h > cm) cm = h;
                    int32_t ho = h - go_ge;
                    if (ho < 0) ho = 0;
                    int32_t ee = el - ge;
                    E[i] = ee > ho ? ee : ho;
                    int32_t fe = f - ge;
                    f = fe > ho ? fe : ho;
                }
                if (cm > best) {
                    best = cm;
                    bj = j + 1u;
                    for (uint32_t i = 0u; i < lq; i++) {
                        if (H[i] == cm) { bi = i + 1u; break; }
                    }
                }
            }
            out[b].score = best;
            out[b].query_end = bi;
            out[b].ref_end = bj;
            out[b].pad = 0u;
        }
    });
}

static void base_sw_gcd16(bio_vs_state *st)
{
    const uint32_t B = st->d0, lq = st->d1, lr = st->d2;
    const uint8_t *Q = (const uint8_t *)st->b_q.contents;
    const uint8_t *R = (const uint8_t *)st->b_r.contents;
    bm_bio_align_result *out = (bm_bio_align_result *)st->b_out.contents;
    int16_t *dp_all = st->gcd_dp16;
    const int16_t match = 2, mis = -4, go_ge = 7, ge = 1;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / BIO_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / BIO_VS_CPU_PARTS);
        int16_t *H = dp_all + part * (size_t)(2u * (lq + 1u));
        int16_t *E = H + (lq + 1u);
        for (uint32_t b = b0; b < b1; b++) {
            const uint8_t *qp = Q + (size_t)b * lq;
            const uint8_t *rp = R + (size_t)b * lr;
            memset(H, 0, (size_t)lq * sizeof(int16_t));
            memset(E, 0, (size_t)lq * sizeof(int16_t));
            int16_t best = 0;
            uint32_t bi = 0u, bj = 0u;
            for (uint32_t j = 0u; j < lr; j++) {
                uint8_t rc = rp[j];
                int16_t hd = 0, f = 0, cm = 0;
                for (uint32_t i = 0u; i < lq; i++) {
                    int16_t hl = H[i], el = E[i];
                    int16_t dg = (int16_t)(hd + ((qp[i] == rc) ? match : mis));
                    int16_t h = dg > 0 ? dg : 0;
                    if (el > h) h = el;
                    if (f > h) h = f;
                    hd = hl;
                    H[i] = h;
                    if (h > cm) cm = h;
                    int16_t ho = (int16_t)(h - go_ge);
                    if (ho < 0) ho = 0;
                    int16_t ee = (int16_t)(el - ge);
                    E[i] = ee > ho ? ee : ho;
                    int16_t fe = (int16_t)(f - ge);
                    f = fe > ho ? fe : ho;
                }
                if (cm > best) {
                    best = cm;
                    bj = j + 1u;
                    for (uint32_t i = 0u; i < lq; i++) {
                        if (H[i] == cm) { bi = i + 1u; break; }
                    }
                }
            }
            out[b].score = (int32_t)best;
            out[b].query_end = bi;
            out[b].ref_end = bj;
            out[b].pad = 0u;
        }
    });
}

static void base_myers_wf32(bio_vs_state *st)
{
    const uint32_t B = st->d0, lq = st->d1, lr = st->d2;
    const uint8_t *Q = (const uint8_t *)st->b_q.contents;
    const uint8_t *R = (const uint8_t *)st->b_r.contents;
    bm_bio_myers_result *out = (bm_bio_myers_result *)st->b_out.contents;
    int32_t *dp_all = st->gcd_dp32;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / BIO_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / BIO_VS_CPU_PARTS);
        uint32_t *prev = (uint32_t *)(dp_all + part * (size_t)(2u * (lq + 1u)));
        uint32_t *cur = prev + (lq + 1u);
        for (uint32_t b = b0; b < b1; b++) {
            const uint8_t *qp = Q + (size_t)b * lq;
            const uint8_t *rp = R + (size_t)b * lr;
            for (uint32_t i = 0u; i <= lq; i++) prev[i] = i;
            for (uint32_t j = 1u; j <= lr; j++) {
                cur[0] = j;
                uint8_t rc = rp[j - 1u];
                for (uint32_t i = 1u; i <= lq; i++) {
                    uint32_t a = prev[i - 1u] + (uint32_t)(qp[i - 1u] != rc);
                    uint32_t c1 = cur[i - 1u] + 1u;
                    uint32_t c2 = prev[i] + 1u;
                    uint32_t mn = a < c1 ? a : c1;
                    if (c2 < mn) mn = c2;
                    cur[i] = mn;
                }
                uint32_t *t = prev; prev = cur; cur = t;
            }
            out[b].distance = prev[lq];
            out[b].end_pos = lr;
        }
    });
}

static void base_myers_wf16(bio_vs_state *st)
{
    const uint32_t B = st->d0, lq = st->d1, lr = st->d2;
    const uint8_t *Q = (const uint8_t *)st->b_q.contents;
    const uint8_t *R = (const uint8_t *)st->b_r.contents;
    bm_bio_myers_result *out = (bm_bio_myers_result *)st->b_out.contents;
    int16_t *dp_all = st->gcd_dp16;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / BIO_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / BIO_VS_CPU_PARTS);
        uint16_t *prev = (uint16_t *)(dp_all + part * (size_t)(2u * (lq + 1u)));
        uint16_t *cur = prev + (lq + 1u);
        for (uint32_t b = b0; b < b1; b++) {
            const uint8_t *qp = Q + (size_t)b * lq;
            const uint8_t *rp = R + (size_t)b * lr;
            for (uint32_t i = 0u; i <= lq; i++) prev[i] = (uint16_t)i;
            for (uint32_t j = 1u; j <= lr; j++) {
                cur[0] = (uint16_t)j;
                uint8_t rc = rp[j - 1u];
                for (uint32_t i = 1u; i <= lq; i++) {
                    uint16_t a =
                        (uint16_t)(prev[i - 1u] + (uint16_t)(qp[i - 1u] != rc));
                    uint16_t c1 = (uint16_t)(cur[i - 1u] + 1u);
                    uint16_t c2 = (uint16_t)(prev[i] + 1u);
                    uint16_t mn = a < c1 ? a : c1;
                    if (c2 < mn) mn = c2;
                    cur[i] = mn;
                }
                uint16_t *t = prev; prev = cur; cur = t;
            }
            out[b].distance = (uint32_t)prev[lq];
            out[b].end_pos = lr;
        }
    });
}

static uint32_t base_min_deque_pass(const uint8_t *seq, uint32_t w, uint32_t k,
                                    uint32_t w0, uint32_t w1,
                                    bm_bio_minimizer *out, uint32_t cap,
                                    bio_vs_dq *dq, uint32_t dq_mask)
{
    const uint64_t mask = (1ull << (2u * k)) - 1ull;
    const uint32_t rc_sh = 2u * (k - 1u);
    uint32_t first_w = (w0 > 0u) ? (w0 - 1u) : 0u;
    uint32_t last_k = (w1 - 1u) + (w - 1u);
    uint32_t head = 0u, tail = 0u;
    uint64_t fwd = 0ull, rev = 0ull;
    uint32_t valid = 0u, prev_pos = UINT32_MAX, cnt = 0u;

    for (uint32_t i = first_w; i < first_w + k - 1u; i++) {
        uint8_t b = vs_decode_dna(seq[i]);
        if (b < 4u) {
            fwd = ((fwd << 2) | b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_sh);
            valid++;
        } else {
            fwd = rev = 0ull; valid = 0u;
        }
    }
    for (uint32_t kp = first_w; kp <= last_k; kp++) {
        uint8_t b = vs_decode_dna(seq[kp + k - 1u]);
        uint64_t h = UINT64_MAX;
        uint32_t strand = 0u;
        if (b < 4u) {
            fwd = ((fwd << 2) | b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_sh);
            valid++;
            if (valid >= k) {
                strand = (fwd <= rev) ? 0u : 1u;
                h = bm_bio_kmer_hash(strand == 0u ? fwd : rev);
            }
        } else {
            fwd = rev = 0ull; valid = 0u;
        }
        if (h != UINT64_MAX) {
            while (tail != head && dq[(tail - 1u) & dq_mask].hash > h) tail--;
            dq[tail & dq_mask].hash = h;
            dq[tail & dq_mask].pos = kp;
            dq[tail & dq_mask].strand = strand;
            tail++;
        }
        if (kp >= first_w + w - 1u) {
            uint32_t win = kp - (w - 1u);
            while (head != tail && dq[head & dq_mask].pos < win) head++;
            uint32_t cp = (head != tail) ? dq[head & dq_mask].pos : UINT32_MAX;
            if (win >= w0 && cp != UINT32_MAX && cp != prev_pos) {
                if (out != NULL && cnt < cap) {
                    out[cnt].hash = dq[head & dq_mask].hash;
                    out[cnt].pos = cp;
                    out[cnt].strand = dq[head & dq_mask].strand;
                }
                cnt++;
            }
            prev_pos = cp;
        }
    }
    return cnt;
}

static void base_min_gcd_deque(bio_vs_state *st)
{
    const uint32_t N = st->d0, w = st->d1, k = st->d2;
    const uint32_t n_win = N - k - w + 2u;
    const uint8_t *seq = (const uint8_t *)st->b_seq.contents;
    bm_bio_minimizer *out = (bm_bio_minimizer *)st->b_min.contents;
    uint32_t cap = st->mindesc.out_cap;
    uint32_t *pcnt = st->min_part_cnt;
    bm_bio_minimizer *wtmp = st->min_wave_tmp;
    uint32_t p_cap = st->min_wave_per_part;
    bio_vs_dq *dq_all = st->min_dq;
    uint32_t dq_sz = st->min_dq_sz;
    uint32_t dq_mask = dq_sz - 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    const uint32_t wave_win = 1048576u;
    uint32_t tot = 0u;
    for (uint32_t ws = 0u; ws < n_win; ws += wave_win) {
        uint32_t we = (n_win - ws < wave_win) ? n_win : (ws + wave_win);
        uint32_t wlen = we - ws;
        dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
            uint32_t w0 =
                ws + (uint32_t)(((uint64_t)wlen * part) / BIO_VS_CPU_PARTS);
            uint32_t w1 = ws + (uint32_t)(((uint64_t)wlen * (part + 1u)) /
                                          BIO_VS_CPU_PARTS);
            if (w0 >= w1) {
                pcnt[part] = 0u;
                return;
            }
            pcnt[part] = base_min_deque_pass(seq, w, k, w0, w1,
                                             wtmp + part * (size_t)p_cap, p_cap,
                                             dq_all + part * dq_sz, dq_mask);
        });
        for (uint32_t p = 0u; p < BIO_VS_CPU_PARTS; p++) {
            uint32_t c = pcnt[p];
            if (c > 0u && tot < cap) {
                uint32_t room = cap - tot;
                uint32_t copy_n = c < room ? c : room;
                memcpy(out + tot, wtmp + (size_t)p * p_cap,
                       (size_t)copy_n * sizeof(bm_bio_minimizer));
            }
            tot += c;
        }
    }
    st->b_min_cnt = tot;
}

static uint32_t base_min_scan_pass(const uint8_t *seq, uint32_t w, uint32_t k,
                                   uint32_t w0, uint32_t w1,
                                   bm_bio_minimizer *out, uint32_t cap,
                                   bio_vs_dq *ring, uint32_t rmask)
{
    const uint64_t mask = (1ull << (2u * k)) - 1ull;
    const uint32_t rc_sh = 2u * (k - 1u);
    uint32_t first_w = (w0 > 0u) ? (w0 - 1u) : 0u;
    uint32_t last_k = (w1 - 1u) + (w - 1u);
    uint64_t fwd = 0ull, rev = 0ull;
    uint32_t valid = 0u, prev_pos = UINT32_MAX, cnt = 0u;

    for (uint32_t i = first_w; i < first_w + k - 1u; i++) {
        uint8_t b = vs_decode_dna(seq[i]);
        if (b < 4u) {
            fwd = ((fwd << 2) | b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_sh);
            valid++;
        } else {
            fwd = rev = 0ull; valid = 0u;
        }
    }
    for (uint32_t kp = first_w; kp <= last_k; kp++) {
        uint8_t b = vs_decode_dna(seq[kp + k - 1u]);
        uint64_t h = UINT64_MAX;
        uint32_t strand = 0u;
        if (b < 4u) {
            fwd = ((fwd << 2) | b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_sh);
            valid++;
            if (valid >= k) {
                strand = (fwd <= rev) ? 0u : 1u;
                h = bm_bio_kmer_hash(strand == 0u ? fwd : rev);
            }
        } else {
            fwd = rev = 0ull; valid = 0u;
        }
        ring[kp & rmask].hash = h;
        ring[kp & rmask].pos = kp;
        ring[kp & rmask].strand = strand;

        if (kp >= first_w + w - 1u) {
            uint32_t win = kp - (w - 1u);
            uint64_t mh = UINT64_MAX;
            uint32_t mp = UINT32_MAX, ms = 0u;
            for (uint32_t d = 0u; d < w; d++) {
                bio_vs_dq it = ring[(win + d) & rmask];
                if (it.hash < mh) {
                    mh = it.hash; mp = it.pos; ms = it.strand;
                }
            }
            if (win >= w0 && mp != UINT32_MAX && mp != prev_pos) {
                if (out != NULL && cnt < cap) {
                    out[cnt].hash = mh;
                    out[cnt].pos = mp;
                    out[cnt].strand = ms;
                }
                cnt++;
            }
            prev_pos = mp;
        }
    }
    return cnt;
}

static void base_min_gcd_scan(bio_vs_state *st)
{
    const uint32_t N = st->d0, w = st->d1, k = st->d2;
    const uint32_t n_win = N - k - w + 2u;
    const uint8_t *seq = (const uint8_t *)st->b_seq.contents;
    bm_bio_minimizer *out = (bm_bio_minimizer *)st->b_min.contents;
    uint32_t cap = st->mindesc.out_cap;
    uint32_t *pcnt = st->min_part_cnt;
    bm_bio_minimizer *wtmp = st->min_wave_tmp;
    uint32_t p_cap = st->min_wave_per_part;
    bio_vs_dq *dq_all = st->min_dq;
    uint32_t dq_sz = st->min_dq_sz;
    uint32_t dq_mask = dq_sz - 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    const uint32_t wave_win = 1048576u;
    uint32_t tot = 0u;
    for (uint32_t ws = 0u; ws < n_win; ws += wave_win) {
        uint32_t we = (n_win - ws < wave_win) ? n_win : (ws + wave_win);
        uint32_t wlen = we - ws;
        dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
            uint32_t w0 =
                ws + (uint32_t)(((uint64_t)wlen * part) / BIO_VS_CPU_PARTS);
            uint32_t w1 = ws + (uint32_t)(((uint64_t)wlen * (part + 1u)) /
                                          BIO_VS_CPU_PARTS);
            if (w0 >= w1) {
                pcnt[part] = 0u;
                return;
            }
            pcnt[part] = base_min_scan_pass(seq, w, k, w0, w1,
                                            wtmp + part * (size_t)p_cap, p_cap,
                                            dq_all + part * dq_sz, dq_mask);
        });
        for (uint32_t p = 0u; p < BIO_VS_CPU_PARTS; p++) {
            uint32_t c = pcnt[p];
            if (c > 0u && tot < cap) {
                uint32_t room = cap - tot;
                uint32_t copy_n = c < room ? c : room;
                memcpy(out + tot, wtmp + (size_t)p * p_cap,
                       (size_t)copy_n * sizeof(bm_bio_minimizer));
            }
            tot += c;
        }
    }
    st->b_min_cnt = tot;
}

static inline uint32_t vs_fm_occ(const bm_bio_fm_block *blocks, uint32_t pblk,
                                 uint32_t prem, uint32_t c, uint32_t pos)
{
    uint32_t blk = pos >> 6;
    uint32_t rem = pos & 63u;
    const bm_bio_fm_block *b = &blocks[blk];
    uint32_t cnt = b->occ[c];
    if (rem != 0u) {
        uint64_t m0 = (c & 1u) ? b->b0 : ~b->b0;
        uint64_t m1 = (c & 2u) ? b->b1 : ~b->b1;
        cnt += (uint32_t)__builtin_popcountll((m0 & m1) &
                                              ((1ull << rem) - 1ull));
        if (c == 0u && blk == pblk && prem < rem) cnt--;
    }
    return cnt;
}

static void base_fm_gcd(bio_vs_state *st, int fuse_same_blk)
{
    const uint32_t n_reads = st->d0, rlen = st->d2;
    const bm_bio_fm_header *hdr = (const bm_bio_fm_header *)st->b_idx.contents;
    const bm_bio_fm_block *blocks =
        (const bm_bio_fm_block *)((const uint8_t *)st->b_idx.contents +
                                  sizeof(bm_bio_fm_header));
    const uint8_t *reads = (const uint8_t *)st->b_reads.contents;
    bm_bio_fm_interval *out = (bm_bio_fm_interval *)st->b_fm_out.contents;
    const uint32_t M = hdr->ref_len + 1u;
    const uint32_t pblk = hdr->primary_idx >> 6;
    const uint32_t prem = hdr->primary_idx & 63u;
    const uint32_t c0 = hdr->c_tab[0], c1 = hdr->c_tab[1], c2 = hdr->c_tab[2],
                   c3 = hdr->c_tab[3];
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)BIO_VS_CPU_PARTS, dq, ^(size_t part) {
        const uint32_t ctab[4] = {c0, c1, c2, c3};
        uint32_t r0 = (uint32_t)(((uint64_t)n_reads * part) / BIO_VS_CPU_PARTS);
        uint32_t r1 =
            (uint32_t)(((uint64_t)n_reads * (part + 1u)) / BIO_VS_CPU_PARTS);
        for (uint32_t r = r0; r < r1; r++) {
            const uint8_t *rp = reads + (size_t)r * rlen;
            uint32_t sp = 0u, ep = M;
            for (uint32_t s = rlen; s > 0u; s--) {
                uint8_t c = vs_decode_dna(rp[s - 1u]);
                if (c >= 4u) { sp = 0u; ep = 0u; break; }
                uint32_t cb = ctab[c];
                if (fuse_same_blk && (sp >> 6) == (ep >> 6)) {
                    uint32_t sb = sp >> 6;
                    const bm_bio_fm_block *b = &blocks[sb];
                    uint32_t bo = b->occ[c];
                    uint64_t bits =
                        ((c & 1u) ? b->b0 : ~b->b0) & ((c & 2u) ? b->b1 : ~b->b1);
                    uint32_t sr = sp & 63u, er = ep & 63u;
                    uint32_t os = bo, oe = bo;
                    if (sr != 0u) {
                        os += (uint32_t)__builtin_popcountll(
                            bits & ((1ull << sr) - 1ull));
                        if (c == 0u && sb == pblk && prem < sr) os--;
                    }
                    if (er != 0u) {
                        oe += (uint32_t)__builtin_popcountll(
                            bits & ((1ull << er) - 1ull));
                        if (c == 0u && sb == pblk && prem < er) oe--;
                    }
                    sp = cb + os;
                    ep = cb + oe;
                } else {
                    sp = cb + vs_fm_occ(blocks, pblk, prem, c, sp);
                    ep = cb + vs_fm_occ(blocks, pblk, prem, c, ep);
                }
                if (sp >= ep) { sp = 0u; ep = 0u; break; }
            }
            out[r].sp = sp;
            out[r].ep = ep;
        }
    });
}

// ---------------------------------------------------------------------------
// Execution, Trial, Verification, & Teardown
// ---------------------------------------------------------------------------

static bm_status run_ours_once(bio_vs_state *st)
{
    switch (st->which) {
    case BIO_VS_GPU_SW_DNA:
    case BIO_VS_HETERO_SW_DNA:
        return bm_gpu_bio_sw_score(st->eng, &st->adesc,
                                   (__bridge void *)st->o_q, NULL,
                                   (__bridge void *)st->o_r, NULL,
                                   (__bridge void *)st->o_mat,
                                   (__bridge void *)st->o_out, NULL);
    case BIO_VS_GPU_MYERS_ED:
    case BIO_VS_HETERO_MYERS_ED:
        return bm_gpu_bio_myers_ed(st->eng, &st->mdesc,
                                   (__bridge void *)st->o_q, NULL,
                                   (__bridge void *)st->o_r, NULL,
                                   (__bridge void *)st->o_out, NULL);
    case BIO_VS_HETERO_MINIMIZERS:
        return bm_gpu_bio_minimizers(st->eng, &st->mindesc,
                                     (__bridge void *)st->o_seq,
                                     (__bridge void *)st->o_min,
                                     &st->o_min_cnt, NULL);
    case BIO_VS_HETERO_FM_SEARCH:
        return bm_gpu_bio_fm_count(st->eng, &st->fdesc,
                                   (__bridge void *)st->o_idx,
                                   (__bridge void *)st->o_reads, NULL,
                                   (__bridge void *)st->o_fm_out, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_once(bio_vs_state *st, bio_cand_kind kind)
{
    switch (kind) {
    case BIO_CAND_SW_GCD32:
        base_sw_gcd32(st);
        return BM_OK;
    case BIO_CAND_SW_GCD16:
        base_sw_gcd16(st);
        return BM_OK;
    case BIO_CAND_MYERS_WF32:
        base_myers_wf32(st);
        return BM_OK;
    case BIO_CAND_MYERS_WF16:
        base_myers_wf16(st);
        return BM_OK;
    case BIO_CAND_MIN_DEQUE:
        base_min_gcd_deque(st);
        return BM_OK;
    case BIO_CAND_MIN_SCAN:
        base_min_gcd_scan(st);
        return BM_OK;
    case BIO_CAND_FM_STD:
        base_fm_gcd(st, 0);
        return BM_OK;
    case BIO_CAND_FM_SB:
        base_fm_gcd(st, 1);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status bio_vs_sample(void *vstate, int side, uint32_t calls,
                               uint64_t *ns_out)
{
    bio_vs_state *st = (bio_vs_state *)vstate;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_once(st, st->winner.kind);
        if (rc != BM_OK) return rc;
    }
    *ns_out = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void bio_vs_release(void *vstate)
{
    bio_vs_state *st = (bio_vs_state *)vstate;
    if (st == NULL) return;
    bm_gpu_bio_free(st->eng);
    free(st->gcd_dp32);
    free(st->gcd_dp16);
    free(st->min_wave_tmp);
    free(st->min_dq);
    st->o_q = nil; st->o_r = nil; st->o_mat = nil; st->o_out = nil;
    st->b_q = nil; st->b_r = nil; st->b_out = nil;
    st->o_seq = nil; st->o_min = nil; st->b_seq = nil; st->b_min = nil;
    st->o_idx = nil; st->o_reads = nil; st->o_fm_out = nil;
    st->b_idx = nil; st->b_reads = nil; st->b_fm_out = nil;
    free(st);
}

typedef struct bio_ref_data {
    bm_bio_align_result *sw_ref;
    bm_bio_myers_result *my_ref;
    bm_bio_minimizer *min_ref;
    uint32_t min_cnt;
    bm_bio_fm_interval *fm_ref;
} bio_ref_data;

static void verify_bio_side(bio_vs_state *st, const bio_ref_data *ref, int side,
                            int corrupt, int *pass_out, char *chk,
                            size_t chk_sz)
{
    if (st->which == BIO_VS_GPU_SW_DNA || st->which == BIO_VS_HETERO_SW_DNA) {
        bm_bio_align_result *got =
            (bm_bio_align_result *)(side == VS_OURS ? st->o_out.contents
                                                    : st->b_out.contents);
        if (corrupt) got[0].score ^= 1;
        uint32_t bad = 0u;
        for (uint32_t b = 0u; b < st->d0; b++) {
            if (got[b].score != ref->sw_ref[b].score ||
                got[b].query_end != ref->sw_ref[b].query_end ||
                got[b].ref_end != ref->sw_ref[b].ref_end) {
                bad++;
            }
        }
        *pass_out = (bad == 0u);
        snprintf(chk, chk_sz, "exact=%u/%u bad=%u", st->d0 - bad, st->d0, bad);
    } else if (st->which == BIO_VS_GPU_MYERS_ED ||
               st->which == BIO_VS_HETERO_MYERS_ED) {
        bm_bio_myers_result *got =
            (bm_bio_myers_result *)(side == VS_OURS ? st->o_out.contents
                                                    : st->b_out.contents);
        if (corrupt) got[0].distance ^= 1u;
        uint32_t bad = 0u;
        for (uint32_t b = 0u; b < st->d0; b++) {
            if (got[b].distance != ref->my_ref[b].distance ||
                got[b].end_pos != ref->my_ref[b].end_pos) {
                bad++;
            }
        }
        *pass_out = (bad == 0u);
        snprintf(chk, chk_sz, "exact=%u/%u bad=%u", st->d0 - bad, st->d0, bad);
    } else if (st->which == BIO_VS_HETERO_MINIMIZERS) {
        bm_bio_minimizer *got =
            (bm_bio_minimizer *)(side == VS_OURS ? st->o_min.contents
                                                 : st->b_min.contents);
        uint32_t gcnt = (side == VS_OURS) ? st->o_min_cnt : st->b_min_cnt;
        if (corrupt) {
            if (gcnt > 0u) got[0].pos ^= 1u;
            else gcnt ^= 1u;
        }
        uint32_t bad = (gcnt != ref->min_cnt) ? 1u : 0u;
        if (bad == 0u) {
            for (uint32_t i = 0u; i < ref->min_cnt; i++) {
                if (got[i].hash != ref->min_ref[i].hash ||
                    got[i].pos != ref->min_ref[i].pos ||
                    got[i].strand != ref->min_ref[i].strand) {
                    bad++;
                }
            }
        }
        *pass_out = (bad == 0u);
        snprintf(chk, chk_sz, "count=%u/%u bad=%u", gcnt, ref->min_cnt, bad);
    } else {
        bm_bio_fm_interval *got =
            (bm_bio_fm_interval *)(side == VS_OURS ? st->o_fm_out.contents
                                                   : st->b_fm_out.contents);
        if (corrupt) got[0].ep ^= 1u;
        uint32_t bad = 0u;
        for (uint32_t r = 0u; r < st->d0; r++) {
            if (got[r].sp != ref->fm_ref[r].sp ||
                got[r].ep != ref->fm_ref[r].ep) {
                bad++;
            }
        }
        *pass_out = (bad == 0u);
        snprintf(chk, chk_sz, "exact=%u/%u bad=%u", st->d0 - bad, st->d0, bad);
    }
}

static bm_status trial_base_cand(bio_vs_state *st, bio_cand_kind kind,
                                 double first_ns, double *med_out)
{
    uint64_t t_end = bm_cpu_now_ns() + BIO_VS_TRIAL_WARM_NS;
    int warm_iters = (first_ns < 5e6) ? 3 : 1;
    for (int w = 0; w < warm_iters && bm_cpu_now_ns() < t_end; w++) {
        bm_status s = run_base_once(st, kind);
        if (s != BM_OK) return s;
    }
    double samps[BIO_VS_TRIAL_SAMPLES];
    int n_samps = (first_ns > 150e6) ? 3 : BIO_VS_TRIAL_SAMPLES;
    for (int i = 0; i < n_samps; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_base_once(st, kind);
        if (s != BM_OK) return s;
        samps[i] = (double)(bm_cpu_now_ns() - t0);
    }
    *med_out = bio_median(samps, n_samps);
    return BM_OK;
}

static int parse_bio_case(const char *name, bio_vs_case *out)
{
    if (strcmp(name, "gpu.bio.sw.dna") == 0) {
        *out = BIO_VS_GPU_SW_DNA; return 1;
    }
    if (strcmp(name, "bio.hetero.sw.dna") == 0) {
        *out = BIO_VS_HETERO_SW_DNA; return 1;
    }
    if (strcmp(name, "gpu.bio.myers.ed") == 0) {
        *out = BIO_VS_GPU_MYERS_ED; return 1;
    }
    if (strcmp(name, "bio.hetero.myers.ed") == 0) {
        *out = BIO_VS_HETERO_MYERS_ED; return 1;
    }
    if (strcmp(name, "bio.hetero.minimizers") == 0) {
        *out = BIO_VS_HETERO_MINIMIZERS; return 1;
    }
    if (strcmp(name, "bio.hetero.fm_search") == 0) {
        *out = BIO_VS_HETERO_FM_SEARCH; return 1;
    }
    return 0;
}

bm_status vs_bio_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    bio_vs_case which;
    if (!parse_bio_case(request->name, &which)) {
        snprintf(message, message_size, "unknown bio case %s", request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != 3 || request->dims[0] == 0u ||
        request->dims[1] == 0u || request->dims[2] == 0u) {
        snprintf(message, message_size, "%s expects 3 positive dimensions",
                 request->name);
        return BM_ERR_ARG;
    }
    bm_status rc = open_bio_metal(message, message_size);
    if (rc != BM_OK) return rc;

    bio_vs_state *st = (bio_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "out of host memory");
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->d0 = (uint32_t)request->dims[0];
    st->d1 = (uint32_t)request->dims[1];
    st->d2 = (uint32_t)request->dims[2];
    st->is_hetero = (which == BIO_VS_HETERO_SW_DNA ||
                     which == BIO_VS_HETERO_MYERS_ED ||
                     which == BIO_VS_HETERO_MINIMIZERS ||
                     which == BIO_VS_HETERO_FM_SEARCH);

    bio_ref_data ref = {0};
    double ideal_bytes = 0.0, ideal_flops = 0.0;
    bio_vs_cand cands[4];
    int n_cands = 0;

    @autoreleasepool {
        bm_bio_mode mode = st->is_hetero ? BM_BIO_HETERO : BM_BIO_GPU;
        rc = bm_gpu_bio_create((__bridge void *)g_bio_dev,
                               (__bridge void *)g_bio_queue, mode, &st->eng,
                               message, message_size);
        if (rc != BM_OK) {
            bio_vs_release(st);
            return rc;
        }

        if (which == BIO_VS_GPU_SW_DNA || which == BIO_VS_HETERO_SW_DNA) {
            uint32_t B = st->d0, lq = st->d1, lr = st->d2;
            st->adesc = (bm_bio_align_desc){B, lq, lr, 0u, 0u, 4u, 6, 1};
            size_t qb = (size_t)B * lq, rb = (size_t)B * lr;
            size_t ob = (size_t)B * sizeof(bm_bio_align_result);
            st->o_q = bio_new_shared(qb);
            st->o_r = bio_new_shared(rb);
            st->o_mat = bio_new_shared(16u * sizeof(int32_t));
            st->o_out = bio_new_shared(ob);
            st->b_q = bio_new_shared(qb);
            st->b_r = bio_new_shared(rb);
            st->b_out = bio_new_shared(ob);
            st->gcd_dp32 = (int32_t *)malloc(
                (size_t)BIO_VS_CPU_PARTS * 2u * (lq + 1u) * sizeof(int32_t));
            st->gcd_dp16 = (int16_t *)malloc(
                (size_t)BIO_VS_CPU_PARTS * 2u * (lq + 1u) * sizeof(int16_t));
            ref.sw_ref = (bm_bio_align_result *)malloc(ob);
            if (!st->o_q || !st->o_r || !st->o_mat || !st->o_out || !st->b_q ||
                !st->b_r || !st->b_out || !st->gcd_dp32 || !st->gcd_dp16 ||
                !ref.sw_ref) {
                snprintf(message, message_size,
                         "%s: out of memory allocating SW buffers",
                         request->name);
                free(ref.sw_ref);
                bio_vs_release(st);
                return BM_ERR_MEMORY;
            }
            bm_bio_dna_score_matrix(2, -4, (int32_t *)st->o_mat.contents);
            fill_mutated_dna_pairs(B, lq, lr, (uint8_t *)st->o_q.contents,
                                   (uint8_t *)st->o_r.contents);
            memcpy(st->b_q.contents, st->o_q.contents, qb);
            memcpy(st->b_r.contents, st->o_r.contents, rb);

            rc = bm_cpu_bio_sw_score(&st->adesc, (const uint8_t *)st->o_q.contents,
                                     NULL, (const uint8_t *)st->o_r.contents,
                                     NULL, (const int32_t *)st->o_mat.contents,
                                     ref.sw_ref, 0u);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: SW reference failed: %s", request->name,
                         bm_status_str(rc));
                free(ref.sw_ref);
                bio_vs_release(st);
                return rc;
            }
            cands[n_cands++] = (bio_vs_cand){"gcd.gotoh32.10c", BIO_CAND_SW_GCD32};
            if (lq <= 15000u && lr <= 15000u) {
                cands[n_cands++] =
                    (bio_vs_cand){"gcd.gotoh16.10c", BIO_CAND_SW_GCD16};
            }
            ideal_bytes = (double)(qb + rb + ob);
            ideal_flops = (double)B * (double)lq * (double)lr; // exact CUPS
        } else if (which == BIO_VS_GPU_MYERS_ED ||
                   which == BIO_VS_HETERO_MYERS_ED) {
            uint32_t B = st->d0, lq = st->d1, lr = st->d2;
            st->mdesc = (bm_bio_myers_desc){B, lq, lr, 0u, 0u, 4u,
                                            BM_BIO_MYERS_GLOBAL};
            size_t qb = (size_t)B * lq, rb = (size_t)B * lr;
            size_t ob = (size_t)B * sizeof(bm_bio_myers_result);
            st->o_q = bio_new_shared(qb);
            st->o_r = bio_new_shared(rb);
            st->o_out = bio_new_shared(ob);
            st->b_q = bio_new_shared(qb);
            st->b_r = bio_new_shared(rb);
            st->b_out = bio_new_shared(ob);
            st->gcd_dp32 = (int32_t *)malloc(
                (size_t)BIO_VS_CPU_PARTS * 2u * (lq + 1u) * sizeof(int32_t));
            st->gcd_dp16 = (int16_t *)malloc(
                (size_t)BIO_VS_CPU_PARTS * 2u * (lq + 1u) * sizeof(int16_t));
            ref.my_ref = (bm_bio_myers_result *)malloc(ob);
            if (!st->o_q || !st->o_r || !st->o_out || !st->b_q || !st->b_r ||
                !st->b_out || !st->gcd_dp32 || !st->gcd_dp16 || !ref.my_ref) {
                snprintf(message, message_size,
                         "%s: out of memory allocating Myers buffers",
                         request->name);
                free(ref.my_ref);
                bio_vs_release(st);
                return BM_ERR_MEMORY;
            }
            fill_mutated_dna_pairs(B, lq, lr, (uint8_t *)st->o_q.contents,
                                   (uint8_t *)st->o_r.contents);
            memcpy(st->b_q.contents, st->o_q.contents, qb);
            memcpy(st->b_r.contents, st->o_r.contents, rb);

            rc = bm_cpu_bio_myers_ed(&st->mdesc, (const uint8_t *)st->o_q.contents,
                                     NULL, (const uint8_t *)st->o_r.contents,
                                     NULL, ref.my_ref, 0u);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: Myers reference failed: %s", request->name,
                         bm_status_str(rc));
                free(ref.my_ref);
                bio_vs_release(st);
                return rc;
            }
            cands[n_cands++] = (bio_vs_cand){"gcd.wf32.10c", BIO_CAND_MYERS_WF32};
            if ((uint64_t)lq + (uint64_t)lr <= 60000ull) {
                cands[n_cands++] =
                    (bio_vs_cand){"gcd.wf16.10c", BIO_CAND_MYERS_WF16};
            }
            ideal_bytes = (double)(qb + rb + ob);
            ideal_flops = (double)B * (double)lq * (double)lr; // exact CUPS
        } else if (which == BIO_VS_HETERO_MINIMIZERS) {
            uint32_t N = st->d0, w = st->d1, k = st->d2;
            if (k < 1u || k > 31u || w < 1u ||
                (uint64_t)N < (uint64_t)k + (uint64_t)w - 1ull) {
                snprintf(message, message_size,
                         "%s requires 1<=k<=31, w>=1, and N>=k+w-1",
                         request->name);
                bio_vs_release(st);
                return BM_ERR_ARG;
            }
            st->o_seq = bio_new_shared(N);
            st->b_seq = bio_new_shared(N);
            if (!st->o_seq || !st->b_seq) {
                snprintf(message, message_size,
                         "%s: out of memory allocating sequence buffers",
                         request->name);
                bio_vs_release(st);
                return BM_ERR_MEMORY;
            }
            fill_realistic_fasta(N, (uint8_t *)st->o_seq.contents);
            memcpy(st->b_seq.contents, st->o_seq.contents, N);

            // Compute exact reference count first so output buffers are sized
            // tightly without over-allocating GiB of RAM.
            bm_bio_minimizer_desc cnt_desc = {N, w, k, 0u};
            uint32_t exact_cnt = 0u;
            bm_status cr = bm_cpu_bio_minimizers(
                &cnt_desc, (const uint8_t *)st->o_seq.contents, NULL,
                &exact_cnt, 0u);
            if (cr != BM_OK && cr != BM_ERR_RANGE) {
                snprintf(message, message_size,
                         "%s: minimizer count failed: %s", request->name,
                         bm_status_str(cr));
                bio_vs_release(st);
                return cr;
            }
            uint32_t cap = exact_cnt + 4096u;
            st->mindesc = (bm_bio_minimizer_desc){N, w, k, cap};
            size_t ob = (size_t)cap * sizeof(bm_bio_minimizer);
            st->o_min = bio_new_shared(ob);
            st->b_min = bio_new_shared(ob);
            uint32_t dq_sz = 1u;
            while (dq_sz <= w + 1u) dq_sz <<= 1;
            if (dq_sz < 64u) dq_sz = 64u;
            st->min_dq_sz = dq_sz;
            uint32_t p_cap = (1048576u + BIO_VS_CPU_PARTS - 1u) /
                                 BIO_VS_CPU_PARTS +
                             1u;
            st->min_wave_per_part = p_cap;
            st->min_wave_tmp = (bm_bio_minimizer *)malloc(
                (size_t)BIO_VS_CPU_PARTS * p_cap * sizeof(bm_bio_minimizer));
            st->min_dq = (bio_vs_dq *)malloc(
                (size_t)BIO_VS_CPU_PARTS * dq_sz * sizeof(bio_vs_dq));
            ref.min_ref = (bm_bio_minimizer *)malloc(ob);
            if (!st->o_min || !st->b_min || !st->min_wave_tmp || !st->min_dq ||
                !ref.min_ref) {
                snprintf(message, message_size,
                         "%s: out of memory allocating minimizer buffers",
                         request->name);
                free(ref.min_ref);
                bio_vs_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_cpu_bio_minimizers(&st->mindesc,
                                       (const uint8_t *)st->o_seq.contents,
                                       ref.min_ref, &ref.min_cnt, 0u);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: minimizer reference failed: %s", request->name,
                         bm_status_str(rc));
                free(ref.min_ref);
                bio_vs_release(st);
                return rc;
            }
            cands[n_cands++] = (bio_vs_cand){"gcd.deque.10c", BIO_CAND_MIN_DEQUE};
            cands[n_cands++] = (bio_vs_cand){"gcd.scan.10c", BIO_CAND_MIN_SCAN};
            ideal_bytes =
                (double)N + (double)ref.min_cnt * sizeof(bm_bio_minimizer);
            ideal_flops = (double)N;
        } else {
            // BIO_VS_HETERO_FM_SEARCH: N_reads x Ref_len x Read_len
            uint32_t n_reads = st->d0, ref_len = st->d1, rlen = st->d2;
            size_t ib = bm_bio_fm_index_bytes(ref_len);
            size_t rb = (size_t)n_reads * rlen;
            size_t ob = (size_t)n_reads * sizeof(bm_bio_fm_interval);
            if (ib == 0u || ref_len < rlen) {
                snprintf(message, message_size,
                         "%s requires ref_len >= read_len", request->name);
                bio_vs_release(st);
                return BM_ERR_ARG;
            }
            uint8_t *raw_ref = (uint8_t *)malloc(ref_len);
            st->o_idx = bio_new_shared(ib);
            st->b_idx = bio_new_shared(ib);
            st->o_reads = bio_new_shared(rb);
            st->b_reads = bio_new_shared(rb);
            st->o_fm_out = bio_new_shared(ob);
            st->b_fm_out = bio_new_shared(ob);
            ref.fm_ref = (bm_bio_fm_interval *)malloc(ob);
            if (!raw_ref || !st->o_idx || !st->b_idx || !st->o_reads ||
                !st->b_reads || !st->o_fm_out || !st->b_fm_out || !ref.fm_ref) {
                snprintf(message, message_size,
                         "%s: out of memory allocating FM-Index buffers",
                         request->name);
                free(raw_ref);
                free(ref.fm_ref);
                bio_vs_release(st);
                return BM_ERR_MEMORY;
            }
            fill_fm_ref_and_reads(ref_len, n_reads, rlen, raw_ref,
                                  (uint8_t *)st->o_reads.contents);
            rc = bm_cpu_bio_fm_build(raw_ref, ref_len, st->o_idx.contents, ib);
            free(raw_ref);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: FM-Index build failed: %s", request->name,
                         bm_status_str(rc));
                free(ref.fm_ref);
                bio_vs_release(st);
                return rc;
            }
            memcpy(st->b_idx.contents, st->o_idx.contents, ib);
            memcpy(st->b_reads.contents, st->o_reads.contents, rb);

            st->fdesc = (bm_bio_fm_count_desc){n_reads, rlen, 0u, ref_len};
            rc = bm_cpu_bio_fm_count(&st->fdesc, st->o_idx.contents, ib,
                                     (const uint8_t *)st->o_reads.contents,
                                     NULL, ref.fm_ref, 0u);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: FM-Index reference failed: %s", request->name,
                         bm_status_str(rc));
                free(ref.fm_ref);
                bio_vs_release(st);
                return rc;
            }
            cands[n_cands++] = (bio_vs_cand){"gcd.fm.10c", BIO_CAND_FM_STD};
            cands[n_cands++] = (bio_vs_cand){"gcd.fm_sb.10c", BIO_CAND_FM_SB};
            ideal_bytes = (double)(rb + ob);
            ideal_flops = (double)n_reads * (double)rlen; // exact base steps
        }

        // Warm HETERO calibration tracker (7 calls) strictly outside timing!
        if (st->is_hetero) {
            for (int w = 0; w < 7; w++) {
                bm_status wr = run_ours_once(st);
                if (wr != BM_OK) {
                    snprintf(message, message_size,
                             "%s: hetero warmup failed: %s", request->name,
                             bm_status_str(wr));
                    free(ref.sw_ref); free(ref.my_ref);
                    free(ref.min_ref); free(ref.fm_ref);
                    bio_vs_release(st);
                    return wr;
                }
            }
        }

        // Race all verified baseline candidates with shown_4g tie-breaking.
        double trial_walls[4] = {0};
        double trial_shown[4] = {0};
        const char *trial_names[4] = {0};
        int trial_cnt = 0;
        double best_shown = INFINITY, best_wall = INFINITY;
        int chosen_idx = -1;

        for (int ci = 0; ci < n_cands; ci++) {
            uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_base_once(st, cands[ci].kind);
            double first_ns = (double)(bm_cpu_now_ns() - t0);
            if (s != BM_OK) continue;

            int pass = 0;
            char chk[160] = {0};
            verify_bio_side(st, &ref, VS_BASE, 0, &pass, chk, sizeof chk);
            if (!pass) continue;

            double wns = 0.0;
            s = trial_base_cand(st, cands[ci].kind, first_ns, &wns);
            if (s != BM_OK) continue;

            verify_bio_side(st, &ref, VS_BASE, 0, &pass, chk, sizeof chk);
            if (!pass) continue;

            double sh = bio_shown_4g(wns);
            int idx = trial_cnt++;
            trial_names[idx] = cands[ci].name;
            trial_walls[idx] = wns;
            trial_shown[idx] = sh;
            if (sh < best_shown || (sh == best_shown && wns < best_wall)) {
                best_shown = sh;
                best_wall = wns;
                st->winner = cands[ci];
                chosen_idx = idx;
            }
        }

        if (chosen_idx < 0) {
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification",
                     request->name);
            free(ref.sw_ref); free(ref.my_ref);
            free(ref.min_ref); free(ref.fm_ref);
            bio_vs_release(st);
            return BM_ERR_MISMATCH;
        }

        // Clean final verified execution on BOTH sides (+ --corrupt check!)
        rc = run_ours_once(st);
        if (rc == BM_OK) rc = run_base_once(st, st->winner.kind);
        if (rc != BM_OK) {
            snprintf(message, message_size, "%s: final check run failed: %s",
                     request->name, bm_status_str(rc));
            free(ref.sw_ref); free(ref.my_ref);
            free(ref.min_ref); free(ref.fm_ref);
            bio_vs_release(st);
            return rc;
        }

        verify_bio_side(st, &ref, VS_OURS, request->corrupt == VS_OURS,
                        &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                        sizeof pair->check[VS_OURS]);
        verify_bio_side(st, &ref, VS_BASE, request->corrupt == VS_BASE,
                        &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                        sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 st->winner.name);

        // Format trials string with winner first, then remaining sorted.
        pair->trials[0] = '\0';
        size_t pos = 0u;
        int order[4], ord_cnt = 0;
        order[ord_cnt++] = chosen_idx;
        for (int i = 0; i < trial_cnt; i++) {
            if (i != chosen_idx) order[ord_cnt++] = i;
        }
        for (int k = 0; k < ord_cnt; k++) {
            int idx = order[k];
            char entry[96];
            int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                pos == 0u ? "" : " ", trial_names[idx],
                                trial_walls[idx]);
            if (elen > 0 && pos + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                pos += (size_t)elen;
            }
        }

        pair->state = st;
        pair->sample = bio_vs_sample;
        pair->release = bio_vs_release;
    }

    free(ref.sw_ref);
    free(ref.my_ref);
    free(ref.min_ref);
    free(ref.fm_ref);
    return BM_OK;
}
