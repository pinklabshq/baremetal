// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sort.h>

#include "sme_pool.h"

#define BM_SORT_MAX_BYTES ((size_t)4u << 30)
#define BM_SORT_MAX_N (1u << 30)
#define BM_SORT_INS_LIMIT 64u
#define BM_SORT_SMALL_LSD_LIMIT 8192u
#define BM_SORT_PAR_SORT_MIN 65536u
#define BM_SORT_PAR_SCAN_MIN 131072u
#define BM_SORT_PAR_TOPK_MIN 262144u
#define BM_SORT_SCAN_WAVE_CHUNK 524288u

static pthread_once_t sort_p_cores_once = PTHREAD_ONCE_INIT;
static uint32_t sort_cached_p_cores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_SORT_MAX_THREADS) {
        cores = BM_SORT_MAX_THREADS;
    }
    sort_cached_p_cores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&sort_p_cores_once, detect_p_cores);
    return sort_cached_p_cores;
}

static int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static void *aligned_alloc64(size_t bytes)
{
    void *p = NULL;
    size_t sz = bytes > 0u ? bytes : 64u;
    if (posix_memalign(&p, 64u, sz) != 0) {
        return NULL;
    }
    return p;
}

// ---------------------------------------------------------------------------
// Public descriptor validation and byte-size helpers
// ---------------------------------------------------------------------------

static bm_status desc_compute_bytes(const bm_sort_desc *desc,
                                    size_t *keys_in_b, size_t *keys_out_b,
                                    size_t *vals_out_b)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->op != BM_SORT_OP_KEYS && desc->op != BM_SORT_OP_KV &&
        desc->op != BM_SORT_OP_ARGSORT && desc->op != BM_SORT_OP_SCAN_INC &&
        desc->op != BM_SORT_OP_SCAN_EXC && desc->op != BM_SORT_OP_TOPK) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_SORT_U32 && desc->dtype != BM_SORT_I32 &&
        desc->dtype != BM_SORT_F32) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->n == 0u || desc->n > BM_SORT_MAX_N) {
        return BM_ERR_ARG;
    }
    if (desc->descending != 0 && desc->descending != 1) {
        return BM_ERR_ARG;
    }
    if (desc->op == BM_SORT_OP_TOPK) {
        if (desc->k == 0u || desc->k > desc->n || desc->k > BM_SORT_MAX_TOPK) {
            return BM_ERR_ARG;
        }
    }

    size_t total_elems = 0u;
    size_t in_bytes = 0u;
    if (mul_size_ovf((size_t)desc->batch, (size_t)desc->n, &total_elems) ||
        mul_size_ovf(total_elems, sizeof(uint32_t), &in_bytes) ||
        in_bytes > BM_SORT_MAX_BYTES) {
        return BM_ERR_ARG;
    }

    size_t kout = in_bytes;
    size_t vout = 0u;
    if (desc->op == BM_SORT_OP_TOPK) {
        size_t top_elems = 0u;
        if (mul_size_ovf((size_t)desc->batch, (size_t)desc->k, &top_elems) ||
            mul_size_ovf(top_elems, sizeof(uint32_t), &kout) ||
            kout > BM_SORT_MAX_BYTES) {
            return BM_ERR_ARG;
        }
        vout = kout;
    } else if (desc->op == BM_SORT_OP_KV || desc->op == BM_SORT_OP_ARGSORT) {
        vout = in_bytes;
    }

    if (keys_in_b != NULL) {
        *keys_in_b = in_bytes;
    }
    if (keys_out_b != NULL) {
        *keys_out_b = kout;
    }
    if (vals_out_b != NULL) {
        *vals_out_b = vout;
    }
    return BM_OK;
}

bm_status bm_sort_desc_check(const bm_sort_desc *desc)
{
    return desc_compute_bytes(desc, NULL, NULL, NULL);
}

size_t bm_sort_keys_in_bytes(const bm_sort_desc *desc)
{
    size_t b = 0u;
    return desc_compute_bytes(desc, &b, NULL, NULL) == BM_OK ? b : 0u;
}

size_t bm_sort_keys_out_bytes(const bm_sort_desc *desc)
{
    size_t b = 0u;
    return desc_compute_bytes(desc, NULL, &b, NULL) == BM_OK ? b : 0u;
}

size_t bm_sort_vals_out_bytes(const bm_sort_desc *desc)
{
    size_t b = 0u;
    return desc_compute_bytes(desc, NULL, NULL, &b) == BM_OK ? b : 0u;
}

// ---------------------------------------------------------------------------
// Order-preserving 32-bit key bijections (pure unsigned arithmetic + NEON)
// ---------------------------------------------------------------------------

static inline uint32_t key_to_ord(uint32_t bits, bm_sort_dtype dt, int desc)
{
    uint32_t u = bits;
    if (dt == BM_SORT_I32) {
        u = bits ^ 0x80000000u;
    } else if (dt == BM_SORT_F32) {
        uint32_t mask = (0u - (bits >> 31)) | 0x80000000u;
        u = bits ^ mask;
    }
    return desc ? ~u : u;
}

static inline uint32_t ord_to_key(uint32_t u, bm_sort_dtype dt, int desc)
{
    uint32_t v = desc ? ~u : u;
    if (dt == BM_SORT_I32) {
        return v ^ 0x80000000u;
    }
    if (dt == BM_SORT_F32) {
        uint32_t mask = ((v >> 31) - 1u) | 0x80000000u;
        return v ^ mask;
    }
    return v;
}

static inline uint32x4_t neon_key_to_ord(uint32x4_t b, bm_sort_dtype dt,
                                         int desc)
{
    uint32x4_t u = b;
    if (dt == BM_SORT_I32) {
        u = veorq_u32(b, vdupq_n_u32(0x80000000u));
    } else if (dt == BM_SORT_F32) {
        uint32x4_t sign = vshrq_n_u32(b, 31);
        uint32x4_t m = vorrq_u32(vsubq_u32(vdupq_n_u32(0u), sign),
                                 vdupq_n_u32(0x80000000u));
        u = veorq_u32(b, m);
    }
    return desc ? vmvnq_u32(u) : u;
}

static inline int pair_lt(uint32_t k1, uint32_t i1, uint32_t k2, uint32_t i2)
{
    return (k1 < k2) || (k1 == k2 && i1 < i2);
}

static int ptrs_partial_overlap(const void *a, size_t na, const void *b,
                                size_t nb, int allow_exact_equal)
{
    if (a == NULL || b == NULL || na == 0u || nb == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (allow_exact_equal && ua == ub && na == nb) {
        return 0;
    }
    return (ua < ub + nb) && (ub < ua + na);
}

// ---------------------------------------------------------------------------
// Single-row sequential sort helpers (exact stability across all sizes)
// ---------------------------------------------------------------------------

static void sort_row_insertion(const uint32_t *in_k, const uint32_t *in_v,
                               uint32_t *out_k, uint32_t *out_v, uint32_t n,
                               bm_sort_dtype dt, int desc, int has_v,
                               int gen_idx)
{
    uint32_t uk[BM_SORT_INS_LIMIT];
    uint32_t uv[BM_SORT_INS_LIMIT];
    for (uint32_t i = 0u; i < n; i++) {
        uk[i] = key_to_ord(in_k[i], dt, desc);
        if (has_v) {
            uv[i] = gen_idx ? i : in_v[i];
        }
    }
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t k = uk[i];
        uint32_t v = has_v ? uv[i] : 0u;
        uint32_t j = i;
        // Strict > preserves exact stability on equal keys.
        while (j > 0u && uk[j - 1u] > k) {
            uk[j] = uk[j - 1u];
            if (has_v) {
                uv[j] = uv[j - 1u];
            }
            j--;
        }
        uk[j] = k;
        if (has_v) {
            uv[j] = v;
        }
    }
    if (out_k != NULL) {
        for (uint32_t i = 0u; i < n; i++) {
            out_k[i] = ord_to_key(uk[i], dt, desc);
        }
    }
    if (has_v && out_v != NULL) {
        memcpy(out_v, uv, (size_t)n * sizeof(uint32_t));
    }
}

// 4-pass 8-bit LSD (single-threaded, 1-pass fused 4-byte histogram, ideal for
// 65 <= n <= 8192 where 256-bin histograms stay L1-resident).
static void sort_row_lsd8(const uint32_t *in_k, const uint32_t *in_v,
                          uint32_t *out_k, uint32_t *out_v, uint32_t *tmp_k,
                          uint32_t *tmp_k2, uint32_t *tmp_v, uint32_t n,
                          bm_sort_dtype dt, int desc, int has_v, int gen_idx)
{
    uint32_t h[4][256];
    memset(h, 0, sizeof h);
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = key_to_ord(in_k[i], dt, desc);
        h[0][u & 255u]++;
        h[1][(u >> 8) & 255u]++;
        h[2][(u >> 16) & 255u]++;
        h[3][(u >> 24) & 255u]++;
    }
    for (uint32_t p = 0u; p < 4u; p++) {
        uint32_t s = 0u;
        for (uint32_t d = 0u; d < 256u; d++) {
            uint32_t c = h[p][d];
            h[p][d] = s;
            s += c;
        }
    }

    uint32_t *mid_k = (out_k != NULL) ? out_k : tmp_k2;

    if (!has_v) {
        // Pass 0: in_k -> tmp_k
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t u = key_to_ord(in_k[i], dt, desc);
            tmp_k[h[0][u & 255u]++] = u;
        }
        // Pass 1: tmp_k -> mid_k (safe even if out_k == in_k because in_k was fully read!)
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t u = tmp_k[i];
            mid_k[h[1][(u >> 8) & 255u]++] = u;
        }
        // Pass 2: mid_k -> tmp_k
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t u = mid_k[i];
            tmp_k[h[2][(u >> 16) & 255u]++] = u;
        }
        // Pass 3: tmp_k -> out_k (with inverse key bijection)
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t u = tmp_k[i];
            out_k[h[3][(u >> 24) & 255u]++] = ord_to_key(u, dt, desc);
        }
        return;
    }

    // Pass 0: in -> tmp (in-place safe for both keys and vals!)
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = key_to_ord(in_k[i], dt, desc);
        uint32_t pos = h[0][u & 255u]++;
        tmp_k[pos] = u;
        tmp_v[pos] = gen_idx ? i : in_v[i];
    }
    // Pass 1: tmp -> mid_k / out_v
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = tmp_k[i];
        uint32_t pos = h[1][(u >> 8) & 255u]++;
        mid_k[pos] = u;
        out_v[pos] = tmp_v[i];
    }
    // Pass 2: mid_k / out_v -> tmp_k / tmp_v
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = mid_k[i];
        uint32_t pos = h[2][(u >> 16) & 255u]++;
        tmp_k[pos] = u;
        tmp_v[pos] = out_v[i];
    }
    // Pass 3: tmp_k / tmp_v -> out_k (optional) / out_v
    if (out_k != NULL) {
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t u = tmp_k[i];
            uint32_t pos = h[3][(u >> 24) & 255u]++;
            out_k[pos] = ord_to_key(u, dt, desc);
            out_v[pos] = tmp_v[i];
        }
    } else {
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t u = tmp_k[i];
            uint32_t pos = h[3][(u >> 24) & 255u]++;
            out_v[pos] = tmp_v[i];
        }
    }
}

// 3-pass 11-11-10 bit LSD (single-threaded, 1-pass fused 3-level histogram).
static void sort_row_lsd11(const uint32_t *in_k, const uint32_t *in_v,
                           uint32_t *out_k, uint32_t *out_v, uint32_t *tmp_k,
                           uint32_t *tmp_k2, uint32_t *tmp_v, uint32_t *tmp_v2,
                           uint32_t n, bm_sort_dtype dt, int desc, int has_v,
                           int gen_idx)
{
    uint32_t h0[2048];
    uint32_t h1[2048];
    uint32_t h2[1024];
    memset(h0, 0, sizeof h0);
    memset(h1, 0, sizeof h1);
    memset(h2, 0, sizeof h2);

    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t v = neon_key_to_ord(vld1q_u32(in_k + i), dt, desc);
        uint32_t u0 = vgetq_lane_u32(v, 0);
        uint32_t u1 = vgetq_lane_u32(v, 1);
        uint32_t u2 = vgetq_lane_u32(v, 2);
        uint32_t u3 = vgetq_lane_u32(v, 3);
        h0[u0 & 2047u]++;
        h0[u1 & 2047u]++;
        h0[u2 & 2047u]++;
        h0[u3 & 2047u]++;
        h1[(u0 >> 11) & 2047u]++;
        h1[(u1 >> 11) & 2047u]++;
        h1[(u2 >> 11) & 2047u]++;
        h1[(u3 >> 11) & 2047u]++;
        h2[(u0 >> 22) & 1023u]++;
        h2[(u1 >> 22) & 1023u]++;
        h2[(u2 >> 22) & 1023u]++;
        h2[(u3 >> 22) & 1023u]++;
    }
    for (; i < n; i++) {
        uint32_t u = key_to_ord(in_k[i], dt, desc);
        h0[u & 2047u]++;
        h1[(u >> 11) & 2047u]++;
        h2[(u >> 22) & 1023u]++;
    }

    uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
    for (uint32_t d = 0u; d < 2048u; d++) {
        uint32_t c0 = h0[d];
        h0[d] = s0;
        s0 += c0;
        uint32_t c1 = h1[d];
        h1[d] = s1;
        s1 += c1;
    }
    for (uint32_t d = 0u; d < 1024u; d++) {
        uint32_t c2 = h2[d];
        h2[d] = s2;
        s2 += c2;
    }

    // Choose ping-pong destinations cleanly for both out-of-place and in-place:
    //   Pass 0: in_k -> p0_k (out_k if disjoint & non-NULL, else tmp_k2)
    //   Pass 1: p0_k -> tmp_k
    //   Pass 2: tmp_k -> out_k (optional for ARGSORT)
    int k_inplace = (out_k == NULL || out_k == in_k);
    int v_inplace = (has_v && !gen_idx && out_v == in_v);
    uint32_t *p0_k = k_inplace ? tmp_k2 : out_k;
    uint32_t *p0_v = v_inplace ? tmp_v2 : out_v;

    if (!has_v) {
        for (uint32_t j = 0u; j < n; j++) {
            uint32_t u = key_to_ord(in_k[j], dt, desc);
            p0_k[h0[u & 2047u]++] = u;
        }
        for (uint32_t j = 0u; j < n; j++) {
            uint32_t u = p0_k[j];
            tmp_k[h1[(u >> 11) & 2047u]++] = u;
        }
        for (uint32_t j = 0u; j < n; j++) {
            uint32_t u = tmp_k[j];
            out_k[h2[(u >> 22) & 1023u]++] = ord_to_key(u, dt, desc);
        }
        return;
    }

    for (uint32_t j = 0u; j < n; j++) {
        uint32_t u = key_to_ord(in_k[j], dt, desc);
        uint32_t pos = h0[u & 2047u]++;
        p0_k[pos] = u;
        p0_v[pos] = gen_idx ? j : in_v[j];
    }
    for (uint32_t j = 0u; j < n; j++) {
        uint32_t u = p0_k[j];
        uint32_t pos = h1[(u >> 11) & 2047u]++;
        tmp_k[pos] = u;
        tmp_v[pos] = p0_v[j];
    }
    if (out_k != NULL) {
        for (uint32_t j = 0u; j < n; j++) {
            uint32_t u = tmp_k[j];
            uint32_t pos = h2[(u >> 22) & 1023u]++;
            out_k[pos] = ord_to_key(u, dt, desc);
            out_v[pos] = tmp_v[j];
        }
    } else {
        for (uint32_t j = 0u; j < n; j++) {
            uint32_t u = tmp_k[j];
            uint32_t pos = h2[(u >> 22) & 1023u]++;
            out_v[pos] = tmp_v[j];
        }
    }
}

static void sort_row_seq(const uint32_t *in_k, const uint32_t *in_v,
                         uint32_t *out_k, uint32_t *out_v, uint32_t *tmp_k,
                         uint32_t *tmp_k2, uint32_t *tmp_v, uint32_t *tmp_v2,
                         uint32_t n, bm_sort_dtype dt, int desc, int has_v,
                         int gen_idx)
{
    if (n <= BM_SORT_INS_LIMIT) {
        sort_row_insertion(in_k, in_v, out_k, out_v, n, dt, desc, has_v,
                           gen_idx);
    } else if (n <= BM_SORT_SMALL_LSD_LIMIT) {
        sort_row_lsd8(in_k, in_v, out_k, out_v, tmp_k, tmp_k2, tmp_v, n, dt,
                      desc, has_v, gen_idx);
    } else {
        sort_row_lsd11(in_k, in_v, out_k, out_v, tmp_k, tmp_k2, tmp_v, tmp_v2,
                       n, dt, desc, has_v, gen_idx);
    }
}

// ---------------------------------------------------------------------------
// 10-Core Parallel 11-11-10 LSD Radix Sort (single bm_sme_pool_run_report +
// bm_sme_barrier, pure normal-mode ARM64 NEON)
// ---------------------------------------------------------------------------

typedef struct par_lsd_ctx {
    const uint32_t *in_k;
    const uint32_t *in_v;
    uint32_t *out_k;
    uint32_t *out_v;
    uint32_t *p0_k;
    uint32_t *p0_v;
    uint32_t *tmp_k;
    uint32_t *tmp_v;
    uint32_t n;
    bm_sort_dtype dt;
    int desc;
    int has_v;
    int gen_idx;
    uint32_t threads;
    uint32_t at_once;
    bm_sme_barrier bar;
    uint32_t h[BM_SORT_MAX_THREADS][2048];
} par_lsd_ctx;

static void par_lsd_part(void *vp, uint32_t tid)
{
    par_lsd_ctx *c = (par_lsd_ctx *)vp;
    if (c->at_once < c->threads) {
        // Pool busy or fewer helpers started: run cleanly on caller thread 0
        // with zero barrier calls.
        if (tid == 0u) {
            sort_row_lsd11(c->in_k, c->in_v, c->out_k, c->out_v, c->tmp_k,
                           c->p0_k, c->tmp_v, c->p0_v, c->n, c->dt, c->desc,
                           c->has_v, c->gen_idx);
        }
        return;
    }

    const uint32_t T = c->threads;
    const uint32_t s = (uint32_t)((uint64_t)c->n * tid / T);
    const uint32_t e = (uint32_t)((uint64_t)c->n * (tid + 1u) / T);
    const uint32_t shifts[3] = {0u, 11u, 22u};
    const uint32_t bins[3] = {2048u, 2048u, 1024u};
    const uint32_t masks[3] = {2047u, 2047u, 1023u};

    for (uint32_t pass = 0u; pass < 3u; pass++) {
        const uint32_t *src_k =
            (pass == 0u) ? c->in_k : ((pass == 1u) ? c->p0_k : c->tmp_k);
        const uint32_t *src_v =
            (pass == 0u) ? c->in_v : ((pass == 1u) ? c->p0_v : c->tmp_v);
        uint32_t *dst_k =
            (pass == 0u) ? c->p0_k : ((pass == 1u) ? c->tmp_k : c->out_k);
        uint32_t *dst_v =
            (pass == 0u) ? c->p0_v : ((pass == 1u) ? c->tmp_v : c->out_v);
        const uint32_t B = bins[pass];
        const uint32_t sh = shifts[pass];
        const uint32_t mk = masks[pass];
        uint32_t *h = c->h[tid];
        memset(h, 0, (size_t)B * sizeof(uint32_t));

        if (pass == 0u) {
            uint32_t i = s;
            for (; i + 4u <= e; i += 4u) {
                uint32x4_t v =
                    neon_key_to_ord(vld1q_u32(src_k + i), c->dt, c->desc);
                h[vgetq_lane_u32(v, 0) & mk]++;
                h[vgetq_lane_u32(v, 1) & mk]++;
                h[vgetq_lane_u32(v, 2) & mk]++;
                h[vgetq_lane_u32(v, 3) & mk]++;
            }
            for (; i < e; i++) {
                h[key_to_ord(src_k[i], c->dt, c->desc) & mk]++;
            }
        } else {
            uint32_t i = s;
            for (; i + 4u <= e; i += 4u) {
                h[(src_k[i + 0u] >> sh) & mk]++;
                h[(src_k[i + 1u] >> sh) & mk]++;
                h[(src_k[i + 2u] >> sh) & mk]++;
                h[(src_k[i + 3u] >> sh) & mk]++;
            }
            for (; i < e; i++) {
                h[(src_k[i] >> sh) & mk]++;
            }
        }

        bm_sme_barrier_wait(&c->bar);

        uint32_t off[2048];
        uint32_t g = 0u;
        for (uint32_t d = 0u; d < B; d++) {
            uint32_t before = 0u;
            for (uint32_t t = 0u; t < tid; t++) {
                before += c->h[t][d];
            }
            off[d] = g + before;
            for (uint32_t t = 0u; t < T; t++) {
                g += c->h[t][d];
            }
        }

        if (!c->has_v) {
            if (pass == 0u) {
                for (uint32_t i = s; i < e; i++) {
                    uint32_t u = key_to_ord(src_k[i], c->dt, c->desc);
                    dst_k[off[u & mk]++] = u;
                }
            } else if (pass == 1u) {
                for (uint32_t i = s; i < e; i++) {
                    uint32_t u = src_k[i];
                    dst_k[off[(u >> sh) & mk]++] = u;
                }
            } else {
                for (uint32_t i = s; i < e; i++) {
                    uint32_t u = src_k[i];
                    dst_k[off[(u >> sh) & mk]++] =
                        ord_to_key(u, c->dt, c->desc);
                }
            }
        } else {
            if (pass == 0u) {
                for (uint32_t i = s; i < e; i++) {
                    uint32_t u = key_to_ord(src_k[i], c->dt, c->desc);
                    uint32_t pos = off[u & mk]++;
                    dst_k[pos] = u;
                    dst_v[pos] = c->gen_idx ? i : src_v[i];
                }
            } else if (pass == 1u) {
                for (uint32_t i = s; i < e; i++) {
                    uint32_t u = src_k[i];
                    uint32_t pos = off[(u >> sh) & mk]++;
                    dst_k[pos] = u;
                    dst_v[pos] = src_v[i];
                }
            } else if (dst_k != NULL) {
                for (uint32_t i = s; i < e; i++) {
                    uint32_t u = src_k[i];
                    uint32_t pos = off[(u >> sh) & mk]++;
                    dst_k[pos] = ord_to_key(u, c->dt, c->desc);
                    dst_v[pos] = src_v[i];
                }
            } else {
                for (uint32_t i = s; i < e; i++) {
                    uint32_t u = src_k[i];
                    uint32_t pos = off[(u >> sh) & mk]++;
                    dst_v[pos] = src_v[i];
                }
            }
        }

        bm_sme_barrier_wait(&c->bar);
    }
}

// ---------------------------------------------------------------------------
// Prefix Scan (single-row NEON + 10-core L2-waved parallel NEON)
// ---------------------------------------------------------------------------

static void scan_row_u32_seq(const uint32_t *in, uint32_t *out, uint32_t n,
                             int exclusive)
{
    uint32x4_t z = vdupq_n_u32(0u);
    uint32_t acc = 0u;
    uint32_t i = 0u;
    if (!exclusive) {
        for (; i + 4u <= n; i += 4u) {
            uint32x4_t v = vld1q_u32(in + i);
            v = vaddq_u32(v, vextq_u32(z, v, 3));
            v = vaddq_u32(v, vextq_u32(z, v, 2));
            v = vaddq_u32(v, vdupq_n_u32(acc));
            vst1q_u32(out + i, v);
            acc = vgetq_lane_u32(v, 3);
        }
        for (; i < n; i++) {
            acc += in[i];
            out[i] = acc;
        }
    } else {
        for (; i + 4u <= n; i += 4u) {
            uint32x4_t v = vld1q_u32(in + i);
            uint32x4_t s = vaddq_u32(v, vextq_u32(z, v, 3));
            s = vaddq_u32(s, vextq_u32(z, s, 2));
            uint32x4_t ex = vaddq_u32(vextq_u32(z, s, 3), vdupq_n_u32(acc));
            vst1q_u32(out + i, ex);
            acc += vgetq_lane_u32(s, 3);
        }
        for (; i < n; i++) {
            uint32_t x = in[i];
            out[i] = acc;
            acc += x;
        }
    }
}

static void scan_row_f32_seq(const float *in, float *out, uint32_t n,
                             int exclusive)
{
    float32x4_t z = vdupq_n_f32(0.0f);
    float acc = 0.0f;
    uint32_t i = 0u;
    if (!exclusive) {
        for (; i + 4u <= n; i += 4u) {
            float32x4_t v = vld1q_f32(in + i);
            v = vaddq_f32(v, vextq_f32(z, v, 3));
            v = vaddq_f32(v, vextq_f32(z, v, 2));
            v = vaddq_f32(v, vdupq_n_f32(acc));
            vst1q_f32(out + i, v);
            acc = vgetq_lane_f32(v, 3);
        }
        for (; i < n; i++) {
            acc += in[i];
            out[i] = acc;
        }
    } else {
        for (; i + 4u <= n; i += 4u) {
            float32x4_t v = vld1q_f32(in + i);
            float32x4_t s = vaddq_f32(v, vextq_f32(z, v, 3));
            s = vaddq_f32(s, vextq_f32(z, s, 2));
            float32x4_t ex = vaddq_f32(vextq_f32(z, s, 3), vdupq_n_f32(acc));
            vst1q_f32(out + i, ex);
            acc += vgetq_lane_f32(s, 3);
        }
        for (; i < n; i++) {
            float x = in[i];
            out[i] = acc;
            acc += x;
        }
    }
}

typedef struct par_scan_ctx {
    const void *in;
    void *out;
    uint32_t n;
    bm_sort_dtype dt;
    int exclusive;
    uint32_t threads;
    uint32_t at_once;
    bm_sme_barrier bar;
    uint32_t u_sums[BM_SORT_MAX_THREADS];
    float f_sums[BM_SORT_MAX_THREADS];
    uint32_t u_wave_off;
    float f_wave_off;
} par_scan_ctx;

static void par_scan_part(void *vp, uint32_t tid)
{
    par_scan_ctx *c = (par_scan_ctx *)vp;
    if (c->at_once < c->threads) {
        if (tid == 0u) {
            if (c->dt == BM_SORT_F32) {
                scan_row_f32_seq((const float *)c->in, (float *)c->out, c->n,
                                 c->exclusive);
            } else {
                scan_row_u32_seq((const uint32_t *)c->in, (uint32_t *)c->out,
                                 c->n, c->exclusive);
            }
        }
        return;
    }

    const uint32_t T = c->threads;
    const uint32_t ch = BM_SORT_SCAN_WAVE_CHUNK;
    const uint32_t wave = ch * T;

    if (c->dt == BM_SORT_F32) {
        const float *in = (const float *)c->in;
        float *out = (float *)c->out;
        float32x4_t z = vdupq_n_f32(0.0f);
        for (uint32_t wb = 0u; wb < c->n; wb += wave) {
            uint32_t s = wb + tid * ch;
            uint32_t e = (s < c->n) ? (s + ch) : c->n;
            if (e > c->n) {
                e = c->n;
            }
            float acc = 0.0f;
            if (s < e) {
                uint32_t i = s;
                if (!c->exclusive) {
                    for (; i + 4u <= e; i += 4u) {
                        float32x4_t v = vld1q_f32(in + i);
                        v = vaddq_f32(v, vextq_f32(z, v, 3));
                        v = vaddq_f32(v, vextq_f32(z, v, 2));
                        v = vaddq_f32(v, vdupq_n_f32(acc));
                        vst1q_f32(out + i, v);
                        acc = vgetq_lane_f32(v, 3);
                    }
                    for (; i < e; i++) {
                        acc += in[i];
                        out[i] = acc;
                    }
                } else {
                    for (; i + 4u <= e; i += 4u) {
                        float32x4_t v = vld1q_f32(in + i);
                        float32x4_t sv = vaddq_f32(v, vextq_f32(z, v, 3));
                        sv = vaddq_f32(sv, vextq_f32(z, sv, 2));
                        float32x4_t ex =
                            vaddq_f32(vextq_f32(z, sv, 3), vdupq_n_f32(acc));
                        vst1q_f32(out + i, ex);
                        acc += vgetq_lane_f32(sv, 3);
                    }
                    for (; i < e; i++) {
                        float x = in[i];
                        out[i] = acc;
                        acc += x;
                    }
                }
            }
            c->f_sums[tid] = acc;
            bm_sme_barrier_wait(&c->bar);

            float off = c->f_wave_off;
            for (uint32_t t = 0u; t < tid; t++) {
                off += c->f_sums[t];
            }
            if (s < e && off != 0.0f) {
                float32x4_t vo = vdupq_n_f32(off);
                uint32_t i = s;
                for (; i + 16u <= e; i += 16u) {
                    vst1q_f32(out + i + 0u,
                              vaddq_f32(vld1q_f32(out + i + 0u), vo));
                    vst1q_f32(out + i + 4u,
                              vaddq_f32(vld1q_f32(out + i + 4u), vo));
                    vst1q_f32(out + i + 8u,
                              vaddq_f32(vld1q_f32(out + i + 8u), vo));
                    vst1q_f32(out + i + 12u,
                              vaddq_f32(vld1q_f32(out + i + 12u), vo));
                }
                for (; i + 4u <= e; i += 4u) {
                    vst1q_f32(out + i, vaddq_f32(vld1q_f32(out + i), vo));
                }
                for (; i < e; i++) {
                    out[i] += off;
                }
            }
            bm_sme_barrier_wait(&c->bar);
            if (tid == 0u) {
                float wt = c->f_wave_off;
                for (uint32_t t = 0u; t < T; t++) {
                    wt += c->f_sums[t];
                }
                c->f_wave_off = wt;
            }
            bm_sme_barrier_wait(&c->bar);
        }
    } else {
        const uint32_t *in = (const uint32_t *)c->in;
        uint32_t *out = (uint32_t *)c->out;
        uint32x4_t z = vdupq_n_u32(0u);
        for (uint32_t wb = 0u; wb < c->n; wb += wave) {
            uint32_t s = wb + tid * ch;
            uint32_t e = (s < c->n) ? (s + ch) : c->n;
            if (e > c->n) {
                e = c->n;
            }
            uint32_t acc = 0u;
            if (s < e) {
                uint32_t i = s;
                if (!c->exclusive) {
                    for (; i + 4u <= e; i += 4u) {
                        uint32x4_t v = vld1q_u32(in + i);
                        v = vaddq_u32(v, vextq_u32(z, v, 3));
                        v = vaddq_u32(v, vextq_u32(z, v, 2));
                        v = vaddq_u32(v, vdupq_n_u32(acc));
                        vst1q_u32(out + i, v);
                        acc = vgetq_lane_u32(v, 3);
                    }
                    for (; i < e; i++) {
                        acc += in[i];
                        out[i] = acc;
                    }
                } else {
                    for (; i + 4u <= e; i += 4u) {
                        uint32x4_t v = vld1q_u32(in + i);
                        uint32x4_t sv = vaddq_u32(v, vextq_u32(z, v, 3));
                        sv = vaddq_u32(sv, vextq_u32(z, sv, 2));
                        uint32x4_t ex =
                            vaddq_u32(vextq_u32(z, sv, 3), vdupq_n_u32(acc));
                        vst1q_u32(out + i, ex);
                        acc += vgetq_lane_u32(sv, 3);
                    }
                    for (; i < e; i++) {
                        uint32_t x = in[i];
                        out[i] = acc;
                        acc += x;
                    }
                }
            }
            c->u_sums[tid] = acc;
            bm_sme_barrier_wait(&c->bar);

            uint32_t off = c->u_wave_off;
            for (uint32_t t = 0u; t < tid; t++) {
                off += c->u_sums[t];
            }
            if (s < e && off != 0u) {
                uint32x4_t vo = vdupq_n_u32(off);
                uint32_t i = s;
                for (; i + 16u <= e; i += 16u) {
                    vst1q_u32(out + i + 0u,
                              vaddq_u32(vld1q_u32(out + i + 0u), vo));
                    vst1q_u32(out + i + 4u,
                              vaddq_u32(vld1q_u32(out + i + 4u), vo));
                    vst1q_u32(out + i + 8u,
                              vaddq_u32(vld1q_u32(out + i + 8u), vo));
                    vst1q_u32(out + i + 12u,
                              vaddq_u32(vld1q_u32(out + i + 12u), vo));
                }
                for (; i + 4u <= e; i += 4u) {
                    vst1q_u32(out + i, vaddq_u32(vld1q_u32(out + i), vo));
                }
                for (; i < e; i++) {
                    out[i] += off;
                }
            }
            bm_sme_barrier_wait(&c->bar);
            if (tid == 0u) {
                uint32_t wt = c->u_wave_off;
                for (uint32_t t = 0u; t < T; t++) {
                    wt += c->u_sums[t];
                }
                c->u_wave_off = wt;
            }
            bm_sme_barrier_wait(&c->bar);
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Top-K (NEON threshold-rejecting max-heap, deterministic lowest-index)
// ---------------------------------------------------------------------------

// Max-heap on (ord_key, idx): root [0] is the WORST (largest) element among
// the K smallest (ord_key, idx) pairs kept so far.
static inline void heap_sift_down(uint32_t *hk, uint32_t *hi, uint32_t sz,
                                  uint32_t pos)
{
    uint32_t kv = hk[pos];
    uint32_t iv = hi[pos];
    for (;;) {
        uint32_t lc = pos * 2u + 1u;
        if (lc >= sz) {
            break;
        }
        uint32_t rc = lc + 1u;
        uint32_t best = lc;
        if (rc < sz && pair_lt(hk[lc], hi[lc], hk[rc], hi[rc])) {
            best = rc;
        }
        if (!pair_lt(kv, iv, hk[best], hi[best])) {
            break;
        }
        hk[pos] = hk[best];
        hi[pos] = hi[best];
        pos = best;
    }
    hk[pos] = kv;
    hi[pos] = iv;
}

static void heap_extract_sorted(uint32_t *hk, uint32_t *hi, uint32_t k,
                                uint32_t *out_k, uint32_t *out_i,
                                bm_sort_dtype dt, int desc, int convert_out)
{
    for (uint32_t end = k; end > 1u; end--) {
        uint32_t rk = hk[0];
        uint32_t ri = hi[0];
        hk[0] = hk[end - 1u];
        hi[0] = hi[end - 1u];
        hk[end - 1u] = rk;
        hi[end - 1u] = ri;
        heap_sift_down(hk, hi, end - 1u, 0u);
    }
    for (uint32_t i = 0u; i < k; i++) {
        out_k[i] = convert_out ? ord_to_key(hk[i], dt, desc) : hk[i];
        out_i[i] = hi[i];
    }
}

static void topk_slice_neon(const uint32_t *row_in, uint32_t start,
                            uint32_t end, uint32_t k, bm_sort_dtype dt,
                            int desc, uint32_t *out_k, uint32_t *out_i,
                            int convert_out)
{
    if (k == 1u) {
        uint32_t bk = 0xFFFFFFFFu;
        uint32_t bi = 0xFFFFFFFFu;
        uint32_t i = start;
        for (; i + 4u <= end; i += 4u) {
            uint32x4_t ov =
                neon_key_to_ord(vld1q_u32(row_in + i), dt, desc);
            if (vminvq_u32(ov) <= bk) {
                uint32_t a0 = vgetq_lane_u32(ov, 0);
                uint32_t a1 = vgetq_lane_u32(ov, 1);
                uint32_t a2 = vgetq_lane_u32(ov, 2);
                uint32_t a3 = vgetq_lane_u32(ov, 3);
                if (pair_lt(a0, i + 0u, bk, bi)) {
                    bk = a0;
                    bi = i + 0u;
                }
                if (pair_lt(a1, i + 1u, bk, bi)) {
                    bk = a1;
                    bi = i + 1u;
                }
                if (pair_lt(a2, i + 2u, bk, bi)) {
                    bk = a2;
                    bi = i + 2u;
                }
                if (pair_lt(a3, i + 3u, bk, bi)) {
                    bk = a3;
                    bi = i + 3u;
                }
            }
        }
        for (; i < end; i++) {
            uint32_t u = key_to_ord(row_in[i], dt, desc);
            if (pair_lt(u, i, bk, bi)) {
                bk = u;
                bi = i;
            }
        }
        out_k[0] = convert_out ? ord_to_key(bk, dt, desc) : bk;
        out_i[0] = bi;
        return;
    }

    uint32_t hk[BM_SORT_MAX_TOPK];
    uint32_t hi[BM_SORT_MAX_TOPK];
    uint32_t fill = end - start;
    if (fill > k) {
        fill = k;
    }
    for (uint32_t j = 0u; j < fill; j++) {
        hk[j] = key_to_ord(row_in[start + j], dt, desc);
        hi[j] = start + j;
    }
    for (uint32_t j = fill; j < k; j++) {
        hk[j] = 0xFFFFFFFFu;
        hi[j] = 0xFFFFFFFFu;
    }
    for (uint32_t j = k / 2u; j > 0u; j--) {
        heap_sift_down(hk, hi, k, j - 1u);
    }

    uint32_t i = start + fill;
    uint32_t th_k = hk[0];
    uint32_t th_i = hi[0];
    for (; i + 4u <= end; i += 4u) {
        uint32x4_t ov = neon_key_to_ord(vld1q_u32(row_in + i), dt, desc);
        if (vminvq_u32(ov) > th_k) {
            continue;
        }
        uint32_t a[4] = {vgetq_lane_u32(ov, 0), vgetq_lane_u32(ov, 1),
                         vgetq_lane_u32(ov, 2), vgetq_lane_u32(ov, 3)};
        for (uint32_t e = 0u; e < 4u; e++) {
            if (pair_lt(a[e], i + e, th_k, th_i)) {
                hk[0] = a[e];
                hi[0] = i + e;
                heap_sift_down(hk, hi, k, 0u);
                th_k = hk[0];
                th_i = hi[0];
            }
        }
    }
    for (; i < end; i++) {
        uint32_t u = key_to_ord(row_in[i], dt, desc);
        if (pair_lt(u, i, th_k, th_i)) {
            hk[0] = u;
            hi[0] = i;
            heap_sift_down(hk, hi, k, 0u);
            th_k = hk[0];
            th_i = hi[0];
        }
    }

    heap_extract_sorted(hk, hi, k, out_k, out_i, dt, desc, convert_out);
}

typedef struct par_topk_1d_ctx {
    const uint32_t *row_in;
    uint32_t n;
    uint32_t k;
    bm_sort_dtype dt;
    int desc;
    uint32_t threads;
    uint32_t pk[BM_SORT_MAX_THREADS][BM_SORT_MAX_TOPK];
    uint32_t pi[BM_SORT_MAX_THREADS][BM_SORT_MAX_TOPK];
} par_topk_1d_ctx;

static void par_topk_1d_part(void *vp, uint32_t tid)
{
    par_topk_1d_ctx *c = (par_topk_1d_ctx *)vp;
    uint32_t s = (uint32_t)((uint64_t)c->n * tid / c->threads);
    uint32_t e = (uint32_t)((uint64_t)c->n * (tid + 1u) / c->threads);
    topk_slice_neon(c->row_in, s, e, c->k, c->dt, c->desc, c->pk[tid],
                    c->pi[tid], 0);
}

static void topk_merge_parts(const par_topk_1d_ctx *c, uint32_t *out_k,
                             uint32_t *out_i)
{
    uint32_t hk[BM_SORT_MAX_TOPK];
    uint32_t hi[BM_SORT_MAX_TOPK];
    const uint32_t k = c->k;
    for (uint32_t j = 0u; j < k; j++) {
        hk[j] = c->pk[0][j];
        hi[j] = c->pi[0][j];
    }
    for (uint32_t j = k / 2u; j > 0u; j--) {
        heap_sift_down(hk, hi, k, j - 1u);
    }
    for (uint32_t t = 1u; t < c->threads; t++) {
        for (uint32_t j = 0u; j < k; j++) {
            uint32_t kv = c->pk[t][j];
            uint32_t iv = c->pi[t][j];
            if (iv == 0xFFFFFFFFu) {
                break;
            }
            if (pair_lt(kv, iv, hk[0], hi[0])) {
                hk[0] = kv;
                hi[0] = iv;
                heap_sift_down(hk, hi, k, 0u);
            }
        }
    }
    heap_extract_sorted(hk, hi, k, out_k, out_i, c->dt, c->desc, 1);
}

// ---------------------------------------------------------------------------
// Batched parallel row dispatcher (zero barriers between independent rows!)
// ---------------------------------------------------------------------------

typedef struct par_batch_ctx {
    bm_sort_desc desc;
    const uint32_t *in_k;
    const uint32_t *in_v;
    uint32_t *out_k;
    uint32_t *out_v;
    uint32_t batch_start;
    uint32_t batch_count;
    uint32_t *t_k[BM_SORT_MAX_THREADS];
    uint32_t *t_k2[BM_SORT_MAX_THREADS];
    uint32_t *t_v[BM_SORT_MAX_THREADS];
    uint32_t *t_v2[BM_SORT_MAX_THREADS];
    _Atomic uint32_t next_row;
} par_batch_ctx;

static void par_batch_part(void *vp, uint32_t tid)
{
    par_batch_ctx *c = (par_batch_ctx *)vp;
    const bm_sort_desc *d = &c->desc;
    const uint32_t n = d->n;
    for (;;) {
        uint32_t r = atomic_fetch_add_explicit(&c->next_row, 1u,
                                               memory_order_relaxed);
        if (r >= c->batch_count) {
            break;
        }
        uint32_t b = c->batch_start + r;
        size_t row_off = (size_t)b * n;
        const uint32_t *rk_in = c->in_k + row_off;

        if (d->op == BM_SORT_OP_SCAN_INC || d->op == BM_SORT_OP_SCAN_EXC) {
            int exc = (d->op == BM_SORT_OP_SCAN_EXC);
            if (d->dtype == BM_SORT_F32) {
                scan_row_f32_seq((const float *)rk_in,
                                 (float *)(c->out_k + row_off), n, exc);
            } else {
                scan_row_u32_seq(rk_in, c->out_k + row_off, n, exc);
            }
        } else if (d->op == BM_SORT_OP_TOPK) {
            size_t top_off = (size_t)b * d->k;
            topk_slice_neon(rk_in, 0u, n, d->k, d->dtype, d->descending,
                            c->out_k + top_off, c->out_v + top_off, 1);
        } else {
            int has_v =
                (d->op == BM_SORT_OP_KV || d->op == BM_SORT_OP_ARGSORT);
            int gen_idx = (d->op == BM_SORT_OP_ARGSORT);
            const uint32_t *rv_in = (c->in_v != NULL) ? (c->in_v + row_off) : NULL;
            uint32_t *rk_out = (c->out_k != NULL) ? (c->out_k + row_off) : NULL;
            uint32_t *rv_out = (c->out_v != NULL) ? (c->out_v + row_off) : NULL;
            sort_row_seq(rk_in, rv_in, rk_out, rv_out, c->t_k[tid],
                         c->t_k2[tid], c->t_v[tid], c->t_v2[tid], n, d->dtype,
                         d->descending, has_v, gen_idx);
        }
    }
}

// ---------------------------------------------------------------------------
// Plan struct & public CPU API
// ---------------------------------------------------------------------------

struct bm_cpu_sort {
    bm_sort_desc desc;
    uint32_t threads;
    pthread_mutex_t lock;

    // Reusable 1D scratch (for single-row / large parallel sort)
    uint32_t *tmp_k;
    uint32_t *tmp_k2;
    uint32_t *tmp_v;
    uint32_t *tmp_v2;
    size_t tmp_k_cap;
    size_t tmp_k2_cap;
    size_t tmp_v_cap;
    size_t tmp_v2_cap;

    // Per-thread scratch for parallel batched row sorting
    uint32_t *row_k[BM_SORT_MAX_THREADS];
    uint32_t *row_k2[BM_SORT_MAX_THREADS];
    uint32_t *row_v[BM_SORT_MAX_THREADS];
    uint32_t *row_v2[BM_SORT_MAX_THREADS];
    uint32_t row_scratch_threads;
    int row_scratch_has_extra;
};

static bm_status ensure_u32_buf(uint32_t **ptr, size_t *cap, size_t need)
{
    if (need == 0u || *cap >= need) {
        return BM_OK;
    }
    uint32_t *p = (uint32_t *)aligned_alloc64(need * sizeof(uint32_t));
    if (p == NULL) {
        return BM_ERR_MEMORY;
    }
    free(*ptr);
    *ptr = p;
    *cap = need;
    return BM_OK;
}

static bm_status ensure_row_scratch_locked(bm_cpu_sort *p, uint32_t threads,
                                           int need_extra)
{
    const bm_sort_desc *d = &p->desc;
    int has_v = (d->op == BM_SORT_OP_KV || d->op == BM_SORT_OP_ARGSORT);
    size_t bytes = (size_t)d->n * sizeof(uint32_t);
    for (uint32_t t = 0u; t < threads; t++) {
        if (p->row_k[t] == NULL) {
            p->row_k[t] = (uint32_t *)aligned_alloc64(bytes);
            if (p->row_k[t] == NULL) {
                return BM_ERR_MEMORY;
            }
        }
        if (need_extra && p->row_k2[t] == NULL) {
            p->row_k2[t] = (uint32_t *)aligned_alloc64(bytes);
            if (p->row_k2[t] == NULL) {
                return BM_ERR_MEMORY;
            }
        }
        if (has_v && p->row_v[t] == NULL) {
            p->row_v[t] = (uint32_t *)aligned_alloc64(bytes);
            if (p->row_v[t] == NULL) {
                return BM_ERR_MEMORY;
            }
        }
        if (has_v && need_extra && p->row_v2[t] == NULL) {
            p->row_v2[t] = (uint32_t *)aligned_alloc64(bytes);
            if (p->row_v2[t] == NULL) {
                return BM_ERR_MEMORY;
            }
        }
    }
    if (threads > p->row_scratch_threads) {
        p->row_scratch_threads = threads;
    }
    if (need_extra) {
        p->row_scratch_has_extra = 1;
    }
    return BM_OK;
}

bm_status bm_cpu_sort_create(const bm_sort_desc *desc, uint32_t threads,
                             bm_cpu_sort **out)
{
    if (desc == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (bm_sort_desc_check(desc) != BM_OK) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SORT_MAX_THREADS) {
        return BM_ERR_ARG;
    }

    bm_cpu_sort *p = (bm_cpu_sort *)calloc(1u, sizeof *p);
    if (p == NULL) {
        return BM_ERR_MEMORY;
    }
    if (pthread_mutex_init(&p->lock, NULL) != 0) {
        free(p);
        return BM_ERR_MEMORY;
    }
    p->desc = *desc;
    p->threads = (threads == 0u) ? get_p_cores() : threads;
    if (p->threads == 0u) {
        p->threads = 1u;
    }
    *out = p;
    return BM_OK;
}

void bm_cpu_sort_free(bm_cpu_sort *plan)
{
    if (plan == NULL) {
        return;
    }
    pthread_mutex_destroy(&plan->lock);
    free(plan->tmp_k);
    free(plan->tmp_k2);
    free(plan->tmp_v);
    free(plan->tmp_v2);
    for (uint32_t t = 0u; t < BM_SORT_MAX_THREADS; t++) {
        free(plan->row_k[t]);
        free(plan->row_k2[t]);
        free(plan->row_v[t]);
        free(plan->row_v2[t]);
    }
    free(plan);
}

static bm_status validate_cpu_ptrs(const bm_sort_desc *d, const void *keys_in,
                                   const uint32_t *vals_in, void *keys_out,
                                   uint32_t *vals_out)
{
    if (keys_in == NULL) {
        return BM_ERR_ARG;
    }
    size_t kin_b = (size_t)d->batch * d->n * sizeof(uint32_t);
    size_t kout_b = (d->op == BM_SORT_OP_TOPK)
                        ? ((size_t)d->batch * d->k * sizeof(uint32_t))
                        : kin_b;

    if (d->op == BM_SORT_OP_KEYS || d->op == BM_SORT_OP_SCAN_INC ||
        d->op == BM_SORT_OP_SCAN_EXC) {
        if (keys_out == NULL) {
            return BM_ERR_ARG;
        }
        if (ptrs_partial_overlap(keys_in, kin_b, keys_out, kout_b, 1)) {
            return BM_ERR_ARG;
        }
    } else if (d->op == BM_SORT_OP_KV) {
        if (vals_in == NULL || keys_out == NULL || vals_out == NULL) {
            return BM_ERR_ARG;
        }
        if (ptrs_partial_overlap(keys_in, kin_b, keys_out, kout_b, 1) ||
            ptrs_partial_overlap(vals_in, kin_b, vals_out, kout_b, 1) ||
            ptrs_partial_overlap(keys_in, kin_b, vals_out, kout_b, 0) ||
            ptrs_partial_overlap(vals_in, kin_b, keys_out, kout_b, 0) ||
            ptrs_partial_overlap(keys_out, kout_b, vals_out, kout_b, 0)) {
            return BM_ERR_ARG;
        }
    } else if (d->op == BM_SORT_OP_ARGSORT) {
        if (vals_out == NULL) {
            return BM_ERR_ARG;
        }
        if (ptrs_partial_overlap(keys_in, kin_b, vals_out, kout_b, 0)) {
            return BM_ERR_ARG;
        }
        if (keys_out != NULL) {
            if (ptrs_partial_overlap(keys_in, kin_b, keys_out, kout_b, 1) ||
                ptrs_partial_overlap(keys_out, kout_b, vals_out, kout_b, 0)) {
                return BM_ERR_ARG;
            }
        }
    } else if (d->op == BM_SORT_OP_TOPK) {
        if (keys_out == NULL || vals_out == NULL) {
            return BM_ERR_ARG;
        }
        if (ptrs_partial_overlap(keys_in, kin_b, keys_out, kout_b, 0) ||
            ptrs_partial_overlap(keys_in, kin_b, vals_out, kout_b, 0) ||
            ptrs_partial_overlap(keys_out, kout_b, vals_out, kout_b, 0)) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

bm_status bm_cpu_sort_run_range(bm_cpu_sort *plan, const void *keys_in,
                                const uint32_t *vals_in, void *keys_out,
                                uint32_t *vals_out, uint32_t batch_start,
                                uint32_t batch_count)
{
    if (plan == NULL) {
        return BM_ERR_ARG;
    }
    const bm_sort_desc *d = &plan->desc;
    if (batch_start > d->batch || batch_count > d->batch - batch_start) {
        return BM_ERR_ARG;
    }
    bm_status v_st = validate_cpu_ptrs(d, keys_in, vals_in, keys_out, vals_out);
    if (v_st != BM_OK) {
        return v_st;
    }
    if (batch_count == 0u) {
        return BM_OK;
    }

    const uint32_t n = d->n;
    const uint32_t *in_k = (const uint32_t *)keys_in;
    uint32_t *out_k = (uint32_t *)keys_out;

    pthread_mutex_lock(&plan->lock);
    bm_status st = BM_OK;

    if (d->op == BM_SORT_OP_SCAN_INC || d->op == BM_SORT_OP_SCAN_EXC) {
        int exc = (d->op == BM_SORT_OP_SCAN_EXC);
        if (batch_count > 1u && plan->threads > 1u &&
            (size_t)batch_count * n >= 65536u) {
            uint32_t use_t =
                batch_count < plan->threads ? batch_count : plan->threads;
            par_batch_ctx bctx;
            memset(&bctx, 0, sizeof bctx);
            bctx.desc = *d;
            bctx.in_k = in_k;
            bctx.out_k = out_k;
            bctx.batch_start = batch_start;
            bctx.batch_count = batch_count;
            atomic_store_explicit(&bctx.next_row, 0u, memory_order_relaxed);
            bm_sme_pool_run(par_batch_part, &bctx, use_t);
        } else {
            for (uint32_t r = 0u; r < batch_count; r++) {
                size_t off = (size_t)(batch_start + r) * n;
                if (n >= BM_SORT_PAR_SCAN_MIN && plan->threads > 1u) {
                    par_scan_ctx sctx;
                    memset(&sctx, 0, sizeof sctx);
                    sctx.in = in_k + off;
                    sctx.out = out_k + off;
                    sctx.n = n;
                    sctx.dt = d->dtype;
                    sctx.exclusive = exc;
                    sctx.threads = plan->threads;
                    bm_sme_barrier_init(&sctx.bar, plan->threads);
                    bm_sme_pool_run_report(par_scan_part, &sctx, plan->threads,
                                           &sctx.at_once);
                } else if (d->dtype == BM_SORT_F32) {
                    scan_row_f32_seq((const float *)(in_k + off),
                                     (float *)(out_k + off), n, exc);
                } else {
                    scan_row_u32_seq(in_k + off, out_k + off, n, exc);
                }
            }
        }
    } else if (d->op == BM_SORT_OP_TOPK) {
        if (batch_count > 1u && plan->threads > 1u &&
            (size_t)batch_count * n >= 32768u) {
            uint32_t use_t =
                batch_count < plan->threads ? batch_count : plan->threads;
            par_batch_ctx bctx;
            memset(&bctx, 0, sizeof bctx);
            bctx.desc = *d;
            bctx.in_k = in_k;
            bctx.out_k = out_k;
            bctx.out_v = vals_out;
            bctx.batch_start = batch_start;
            bctx.batch_count = batch_count;
            atomic_store_explicit(&bctx.next_row, 0u, memory_order_relaxed);
            bm_sme_pool_run(par_batch_part, &bctx, use_t);
        } else {
            for (uint32_t r = 0u; r < batch_count; r++) {
                size_t roff = (size_t)(batch_start + r) * n;
                size_t toff = (size_t)(batch_start + r) * d->k;
                if (n >= BM_SORT_PAR_TOPK_MIN && plan->threads > 1u) {
                    par_topk_1d_ctx tctx;
                    memset(&tctx, 0, sizeof tctx);
                    tctx.row_in = in_k + roff;
                    tctx.n = n;
                    tctx.k = d->k;
                    tctx.dt = d->dtype;
                    tctx.desc = d->descending;
                    tctx.threads = plan->threads;
                    bm_sme_pool_run(par_topk_1d_part, &tctx, plan->threads);
                    topk_merge_parts(&tctx, out_k + toff, vals_out + toff);
                } else {
                    topk_slice_neon(in_k + roff, 0u, n, d->k, d->dtype,
                                    d->descending, out_k + toff,
                                    vals_out + toff, 1);
                }
            }
        }
    } else {
        // KEYS, KV, ARGSORT
        int has_v = (d->op == BM_SORT_OP_KV || d->op == BM_SORT_OP_ARGSORT);
        int gen_idx = (d->op == BM_SORT_OP_ARGSORT);
        int k_extra = (out_k == NULL || out_k == in_k);
        int v_extra = (has_v && !gen_idx && vals_out == vals_in);

        // Parallelize across rows when batch_count >= 2 and each thread can
        // take at least one whole row cleanly without cross-row barriers
        // (or when rows are small enough that row-parallelism beats 1D split).
        int use_row_par = (batch_count >= 2u && plan->threads > 1u &&
                           (batch_count >= plan->threads ||
                            n < BM_SORT_PAR_SORT_MIN) &&
                           (size_t)batch_count * n >= 16384u);

        if (use_row_par) {
            uint32_t use_t =
                batch_count < plan->threads ? batch_count : plan->threads;
            st = ensure_row_scratch_locked(plan, use_t, k_extra || v_extra);
            if (st == BM_OK) {
                par_batch_ctx bctx;
                memset(&bctx, 0, sizeof bctx);
                bctx.desc = *d;
                bctx.in_k = in_k;
                bctx.in_v = vals_in;
                bctx.out_k = out_k;
                bctx.out_v = vals_out;
                bctx.batch_start = batch_start;
                bctx.batch_count = batch_count;
                for (uint32_t t = 0u; t < use_t; t++) {
                    bctx.t_k[t] = plan->row_k[t];
                    bctx.t_k2[t] = plan->row_k2[t];
                    bctx.t_v[t] = plan->row_v[t];
                    bctx.t_v2[t] = plan->row_v2[t];
                }
                atomic_store_explicit(&bctx.next_row, 0u, memory_order_relaxed);
                bm_sme_pool_run(par_batch_part, &bctx, use_t);
            }
        } else {
            if (n > BM_SORT_INS_LIMIT) {
                st = ensure_u32_buf(&plan->tmp_k, &plan->tmp_k_cap, n);
                if (st == BM_OK && k_extra) {
                    st = ensure_u32_buf(&plan->tmp_k2, &plan->tmp_k2_cap, n);
                }
                if (st == BM_OK && has_v) {
                    st = ensure_u32_buf(&plan->tmp_v, &plan->tmp_v_cap, n);
                }
                if (st == BM_OK && v_extra) {
                    st = ensure_u32_buf(&plan->tmp_v2, &plan->tmp_v2_cap, n);
                }
            }
            if (st == BM_OK) {
                for (uint32_t r = 0u; r < batch_count; r++) {
                    size_t off = (size_t)(batch_start + r) * n;
                    const uint32_t *rk_in = in_k + off;
                    const uint32_t *rv_in =
                        (vals_in != NULL) ? (vals_in + off) : NULL;
                    uint32_t *rk_out =
                        (out_k != NULL) ? (out_k + off) : NULL;
                    uint32_t *rv_out =
                        (vals_out != NULL) ? (vals_out + off) : NULL;

                    if (n >= BM_SORT_PAR_SORT_MIN && plan->threads > 1u) {
                        uint32_t use_t = plan->threads;
                        if (n < 262144u && use_t > 4u) {
                            use_t = 4u;
                        }
                        par_lsd_ctx *lctx =
                            (par_lsd_ctx *)calloc(1u, sizeof *lctx);
                        if (lctx == NULL) {
                            st = BM_ERR_MEMORY;
                            break;
                        }
                        lctx->in_k = rk_in;
                        lctx->in_v = rv_in;
                        lctx->out_k = rk_out;
                        lctx->out_v = rv_out;
                        lctx->p0_k = k_extra ? plan->tmp_k2 : rk_out;
                        lctx->p0_v = v_extra ? plan->tmp_v2 : rv_out;
                        lctx->tmp_k = plan->tmp_k;
                        lctx->tmp_v = plan->tmp_v;
                        lctx->n = n;
                        lctx->dt = d->dtype;
                        lctx->desc = d->descending;
                        lctx->has_v = has_v;
                        lctx->gen_idx = gen_idx;
                        lctx->threads = use_t;
                        bm_sme_barrier_init(&lctx->bar, use_t);
                        bm_sme_pool_run_report(par_lsd_part, lctx, use_t,
                                               &lctx->at_once);
                        free(lctx);
                    } else {
                        sort_row_seq(rk_in, rv_in, rk_out, rv_out, plan->tmp_k,
                                     plan->tmp_k2, plan->tmp_v, plan->tmp_v2, n,
                                     d->dtype, d->descending, has_v, gen_idx);
                    }
                }
            }
        }
    }

    pthread_mutex_unlock(&plan->lock);
    return st;
}

bm_status bm_cpu_sort_run(bm_cpu_sort *plan, const void *keys_in,
                          const uint32_t *vals_in, void *keys_out,
                          uint32_t *vals_out)
{
    if (plan == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_sort_run_range(plan, keys_in, vals_in, keys_out, vals_out, 0u,
                                 plan->desc.batch);
}

// ---------------------------------------------------------------------------
// Internal hidden helper for whole-machine 1D MSB-256 hetero sort:
// Sorts pre-flipped ord keys in buckets [b_start, b_end) across the remaining
// 24 bits using 2-pass 12-bit + 12-bit LSD on all P-cores.
// ---------------------------------------------------------------------------

typedef struct par_msb24_ctx {
    const uint32_t *src_k;
    const uint32_t *src_v;
    uint32_t *dst_k;
    uint32_t *dst_v;
    uint32_t *tmp_k;
    uint32_t *tmp_v;
    uint32_t n;
    bm_sort_dtype dt;
    int desc;
    int has_v;
    uint32_t threads;
    uint32_t at_once;
    bm_sme_barrier bar;
    uint32_t h[BM_SORT_MAX_THREADS][4096];
} par_msb24_ctx;

static void sort_msb24_seq(const uint32_t *src_k, const uint32_t *src_v,
                           uint32_t *dst_k, uint32_t *dst_v, uint32_t *tmp_k,
                           uint32_t *tmp_v, uint32_t n, bm_sort_dtype dt,
                           int desc, int has_v)
{
    if (n == 0u) {
        return;
    }
    if (n <= BM_SORT_INS_LIMIT) {
        uint32_t uk[BM_SORT_INS_LIMIT];
        uint32_t uv[BM_SORT_INS_LIMIT];
        for (uint32_t i = 0u; i < n; i++) {
            uk[i] = src_k[i];
            if (has_v) {
                uv[i] = src_v[i];
            }
        }
        for (uint32_t i = 1u; i < n; i++) {
            uint32_t k = uk[i];
            uint32_t v = has_v ? uv[i] : 0u;
            uint32_t j = i;
            while (j > 0u && uk[j - 1u] > k) {
                uk[j] = uk[j - 1u];
                if (has_v) {
                    uv[j] = uv[j - 1u];
                }
                j--;
            }
            uk[j] = k;
            if (has_v) {
                uv[j] = v;
            }
        }
        if (dst_k != NULL) {
            for (uint32_t i = 0u; i < n; i++) {
                dst_k[i] = ord_to_key(uk[i], dt, desc);
            }
        }
        if (has_v && dst_v != NULL) {
            memcpy(dst_v, uv, (size_t)n * sizeof(uint32_t));
        }
        return;
    }

    uint32_t h0[4096];
    uint32_t h1[4096];
    memset(h0, 0, sizeof h0);
    memset(h1, 0, sizeof h1);
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t k = src_k[i];
        h0[k & 4095u]++;
        h1[(k >> 12) & 4095u]++;
    }
    uint32_t s0 = 0u, s1 = 0u;
    for (uint32_t d = 0u; d < 4096u; d++) {
        uint32_t c0 = h0[d];
        h0[d] = s0;
        s0 += c0;
        uint32_t c1 = h1[d];
        h1[d] = s1;
        s1 += c1;
    }
    if (!has_v) {
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t k = src_k[i];
            tmp_k[h0[k & 4095u]++] = k;
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t k = tmp_k[i];
            dst_k[h1[(k >> 12) & 4095u]++] = ord_to_key(k, dt, desc);
        }
    } else {
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t k = src_k[i];
            uint32_t pos = h0[k & 4095u]++;
            tmp_k[pos] = k;
            tmp_v[pos] = src_v[i];
        }
        if (dst_k != NULL) {
            for (uint32_t i = 0u; i < n; i++) {
                uint32_t k = tmp_k[i];
                uint32_t pos = h1[(k >> 12) & 4095u]++;
                dst_k[pos] = ord_to_key(k, dt, desc);
                dst_v[pos] = tmp_v[i];
            }
        } else {
            for (uint32_t i = 0u; i < n; i++) {
                uint32_t k = tmp_k[i];
                uint32_t pos = h1[(k >> 12) & 4095u]++;
                dst_v[pos] = tmp_v[i];
            }
        }
    }
}

static void par_msb24_part(void *vp, uint32_t tid)
{
    par_msb24_ctx *c = (par_msb24_ctx *)vp;
    if (c->at_once < c->threads) {
        if (tid == 0u) {
            sort_msb24_seq(c->src_k, c->src_v, c->dst_k, c->dst_v, c->tmp_k,
                           c->tmp_v, c->n, c->dt, c->desc, c->has_v);
        }
        return;
    }

    const uint32_t T = c->threads;
    const uint32_t s = (uint32_t)((uint64_t)c->n * tid / T);
    const uint32_t e = (uint32_t)((uint64_t)c->n * (tid + 1u) / T);
    uint32_t *h = c->h[tid];

    // Pass 0: bits 0..11 (src -> tmp)
    memset(h, 0, 4096u * sizeof(uint32_t));
    for (uint32_t i = s; i < e; i++) {
        h[c->src_k[i] & 4095u]++;
    }
    bm_sme_barrier_wait(&c->bar);

    uint32_t off[4096];
    uint32_t g = 0u;
    for (uint32_t d = 0u; d < 4096u; d++) {
        uint32_t bef = 0u;
        for (uint32_t t = 0u; t < tid; t++) {
            bef += c->h[t][d];
        }
        off[d] = g + bef;
        for (uint32_t t = 0u; t < T; t++) {
            g += c->h[t][d];
        }
    }
    if (!c->has_v) {
        for (uint32_t i = s; i < e; i++) {
            uint32_t k = c->src_k[i];
            c->tmp_k[off[k & 4095u]++] = k;
        }
    } else {
        for (uint32_t i = s; i < e; i++) {
            uint32_t k = c->src_k[i];
            uint32_t pos = off[k & 4095u]++;
            c->tmp_k[pos] = k;
            c->tmp_v[pos] = c->src_v[i];
        }
    }
    bm_sme_barrier_wait(&c->bar);

    // Pass 1: bits 12..23 (tmp -> dst with inverse key bijection)
    memset(h, 0, 4096u * sizeof(uint32_t));
    for (uint32_t i = s; i < e; i++) {
        h[(c->tmp_k[i] >> 12) & 4095u]++;
    }
    bm_sme_barrier_wait(&c->bar);

    g = 0u;
    for (uint32_t d = 0u; d < 4096u; d++) {
        uint32_t bef = 0u;
        for (uint32_t t = 0u; t < tid; t++) {
            bef += c->h[t][d];
        }
        off[d] = g + bef;
        for (uint32_t t = 0u; t < T; t++) {
            g += c->h[t][d];
        }
    }
    if (!c->has_v) {
        for (uint32_t i = s; i < e; i++) {
            uint32_t k = c->tmp_k[i];
            c->dst_k[off[(k >> 12) & 4095u]++] = ord_to_key(k, c->dt, c->desc);
        }
    } else if (c->dst_k != NULL) {
        for (uint32_t i = s; i < e; i++) {
            uint32_t k = c->tmp_k[i];
            uint32_t pos = off[(k >> 12) & 4095u]++;
            c->dst_k[pos] = ord_to_key(k, c->dt, c->desc);
            c->dst_v[pos] = c->tmp_v[i];
        }
    } else {
        for (uint32_t i = s; i < e; i++) {
            uint32_t k = c->tmp_k[i];
            uint32_t pos = off[(k >> 12) & 4095u]++;
            c->dst_v[pos] = c->tmp_v[i];
        }
    }
    bm_sme_barrier_wait(&c->bar);
}

__attribute__((visibility("hidden")))
bm_status bm_cpu_sort_msb24_buckets(bm_cpu_sort *plan, const uint32_t *ord_in,
                                    const uint32_t *vals_in, uint32_t *keys_out,
                                    uint32_t *vals_out, const uint32_t *boff,
                                    uint32_t b_start, uint32_t b_end)
{
    if (plan == NULL || ord_in == NULL || boff == NULL || b_start > b_end ||
        b_end > 256u) {
        return BM_ERR_ARG;
    }
    const bm_sort_desc *d = &plan->desc;
    int has_v = (d->op == BM_SORT_OP_KV || d->op == BM_SORT_OP_ARGSORT);

    // Find max bucket size in [b_start, b_end) to size scratch once.
    uint32_t max_bn = 0u;
    for (uint32_t b = b_start; b < b_end; b++) {
        uint32_t bn = boff[b + 1u] - boff[b];
        if (bn > max_bn) {
            max_bn = bn;
        }
    }
    if (max_bn == 0u) {
        return BM_OK;
    }

    pthread_mutex_lock(&plan->lock);
    bm_status st = ensure_u32_buf(&plan->tmp_k, &plan->tmp_k_cap, max_bn);
    if (st == BM_OK && has_v) {
        st = ensure_u32_buf(&plan->tmp_v, &plan->tmp_v_cap, max_bn);
    }
    if (st == BM_OK) {
        par_msb24_ctx *mctx = NULL;
        for (uint32_t b = b_start; b < b_end; b++) {
            uint32_t bs = boff[b];
            uint32_t bn = boff[b + 1u] - bs;
            if (bn == 0u) {
                continue;
            }
            const uint32_t *sk = ord_in + bs;
            const uint32_t *sv = (vals_in != NULL) ? (vals_in + bs) : NULL;
            uint32_t *dk = (keys_out != NULL) ? (keys_out + bs) : NULL;
            uint32_t *dv = (vals_out != NULL) ? (vals_out + bs) : NULL;

            if (bn >= BM_SORT_PAR_SORT_MIN && plan->threads > 1u) {
                if (mctx == NULL) {
                    mctx = (par_msb24_ctx *)calloc(1u, sizeof *mctx);
                    if (mctx == NULL) {
                        st = BM_ERR_MEMORY;
                        break;
                    }
                }
                uint32_t use_t = plan->threads;
                if (bn < 262144u && use_t > 4u) {
                    use_t = 4u;
                }
                mctx->src_k = sk;
                mctx->src_v = sv;
                mctx->dst_k = dk;
                mctx->dst_v = dv;
                mctx->tmp_k = plan->tmp_k;
                mctx->tmp_v = plan->tmp_v;
                mctx->n = bn;
                mctx->dt = d->dtype;
                mctx->desc = d->descending;
                mctx->has_v = has_v;
                mctx->threads = use_t;
                bm_sme_barrier_init(&mctx->bar, use_t);
                bm_sme_pool_run_report(par_msb24_part, mctx, use_t,
                                       &mctx->at_once);
            } else {
                sort_msb24_seq(sk, sv, dk, dv, plan->tmp_k, plan->tmp_v, bn,
                               d->dtype, d->descending, has_v);
            }
        }
        free(mctx);
    }
    pthread_mutex_unlock(&plan->lock);
    return st;
}
