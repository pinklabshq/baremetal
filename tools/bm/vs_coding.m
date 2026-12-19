// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/coding.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define KVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define KVS_PARTS 40u
#define KVS_TRIAL_SAMPLES 5
#define KVS_TRIAL_WARM_NS 8000000ull
#define KVS_SPIN_TIMEOUT_NS 60000000000ull
#define KVS_MM_BLOCK 4096u
#define KVS_FFT_BLOCK 512u
#define KVS_BITS_CHUNK_BYTES ((uint64_t)128u << 20)
#define KVS_MAX_GRAPH_CHUNKS 256u
#define KVS_SAMPLE_COLS 4096u
#define KVS_SETTLE_CALLS 8

typedef enum kvs_case {
    KVS_ENC = 0,
    KVS_REC = 1,
    KVS_FENC = 2,
    KVS_FREC = 3,
    KVS_DEC = 4,
    KVS_RLNC = 5,
} kvs_case;

typedef enum kvs_cand {
    KC_GCD = 0,
    KC_MPSG_EX_L1 = 1,
    KC_MPSG_EX_L0 = 2,
    KC_MPSG_L1 = 3,
    KC_MPSG_L0 = 4,
} kvs_cand;

static id<MTLDevice> g_kvs_dev;
static id<MTLCommandQueue> g_kvs_queue;
static id<MTLSharedEvent> g_kvs_ev;
static uint64_t g_kvs_sig;

static bm_status open_kvs_metal(char *message, size_t message_size)
{
    if (g_kvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_kvs_dev = dev;
    g_kvs_queue = q;
    g_kvs_ev = ev;
    return BM_OK;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_double(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static id<MTLBuffer> new_kvs_shared(uint64_t bytes)
{
    return [g_kvs_dev newBufferWithLength:(NSUInteger)(bytes > 0u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_kvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_kvs_sig;
        [cb encodeSignalEvent:g_kvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_kvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > KVS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static void fill_rand(uint8_t *p, uint64_t n, uint64_t seed)
{
    uint64_t s = seed | 1u;
    uint64_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const uint64_t v = rng_next(&s);
        memcpy(p + i, &v, 8u);
    }
    for (; i < n; i++) p[i] = (uint8_t)rng_next(&s);
}

// ---------------------------------------------------------------------------
// 10-core GCD
// ---------------------------------------------------------------------------

typedef void (*kvs_part_fn)(void *ctx, uint32_t part, uint64_t lo,
                            uint64_t hi);

typedef struct kvs_par_ctx {
    kvs_part_fn fn;
    void *ctx;
    uint64_t units;
    uint64_t align;
    uint32_t parts;
} kvs_par_ctx;

static void kvs_par_tramp(void *vctx, size_t i)
{
    const kvs_par_ctx *p = (const kvs_par_ctx *)vctx;
    const uint64_t g = p->units / p->align;
    const uint64_t lo = g * (uint64_t)i / p->parts * p->align;
    const uint64_t hi = (uint64_t)(i + 1u) == p->parts
                            ? p->units
                            : g * (uint64_t)(i + 1u) / p->parts * p->align;
    if (hi > lo) p->fn(p->ctx, (uint32_t)i, lo, hi);
}

// Splits [0, units) into up to KVS_PARTS ranges whose inner boundaries are
// multiples of align.
static void kvs_par(uint64_t units, uint64_t align, kvs_part_fn fn, void *ctx)
{
    if (units == 0u) return;
    const uint64_t groups = units / align;
    uint32_t parts = groups < KVS_PARTS ? (uint32_t)groups : KVS_PARTS;
    if (parts == 0u) parts = 1u;
    kvs_par_ctx p = {fn, ctx, units, align, parts};
    dispatch_apply_f(parts,
                     dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                     &p, kvs_par_tramp);
}

// ---------------------------------------------------------------------------
// Field tables: GF(2^8) 0x11D with generator 2, and GF(2^16) 0x1100B
// logarithms re-indexed by Cantor coordinates.
// ---------------------------------------------------------------------------

static uint8_t g8_exp[512];
static uint8_t g8_log[256];
static uint8_t g8_mul[256][256];
static uint8_t g8_inv[256];
static uint16_t c16_exp[2u * 65535u];
static uint16_t c16_log[65536];
static dispatch_once_t g_kvs_tables_once;

static uint16_t p16_mul_slow(uint16_t a, uint32_t b)
{
    uint32_t r = 0u, x = a;
    while (b != 0u) {
        if (b & 1u) r ^= x;
        b >>= 1;
        x <<= 1;
        if (x & 0x10000u) x ^= 0x1100Bu;
    }
    return (uint16_t)r;
}

static void kvs_tables_build(void *unused)
{
    (void)unused;
    uint32_t x = 1u;
    for (uint32_t i = 0u; i < 255u; i++) {
        g8_exp[i] = (uint8_t)x;
        g8_exp[i + 255u] = (uint8_t)x;
        g8_log[x] = (uint8_t)i;
        x <<= 1;
        if (x & 0x100u) x ^= 0x11Du;
    }
    g8_exp[510] = g8_exp[0];
    g8_exp[511] = g8_exp[1];
    for (uint32_t a = 0u; a < 256u; a++) {
        for (uint32_t b = 0u; b < 256u; b++) {
            g8_mul[a][b] = (a == 0u || b == 0u)
                               ? 0u
                               : g8_exp[(uint32_t)g8_log[a] + g8_log[b]];
        }
        g8_inv[a] = a == 0u ? 0u : g8_exp[255u - g8_log[a]];
    }

    uint32_t gen = 0u;
    for (uint32_t g = 2u; g < 65536u && gen == 0u; g++) {
        uint16_t v = 1u;
        uint32_t ord = 0u;
        do {
            v = p16_mul_slow(v, g);
            ord++;
        } while (v != 1u && ord < 65535u);
        if (ord == 65535u && v == 1u) gen = g;
    }
    uint16_t basis[16];
    bm_coding_gf16_cantor_basis(basis);
    uint16_t *from = (uint16_t *)malloc(65536u * sizeof(uint16_t));
    uint16_t *plog = (uint16_t *)malloc(65536u * sizeof(uint16_t));
    uint16_t *pexp = (uint16_t *)malloc(65535u * sizeof(uint16_t));
    if (from == NULL || plog == NULL || pexp == NULL) abort();
    for (uint32_t c = 0u; c < 65536u; c++) {
        uint16_t v = 0u;
        for (uint32_t i = 0u; i < 16u; i++) {
            if ((c >> i) & 1u) v ^= basis[i];
        }
        from[v] = (uint16_t)c;
    }
    uint16_t v = 1u;
    for (uint32_t i = 0u; i < 65535u; i++) {
        pexp[i] = v;
        plog[v] = (uint16_t)i;
        v = p16_mul_slow(v, gen);
    }
    for (uint32_t i = 0u; i < 65535u; i++) {
        c16_exp[i] = from[pexp[i]];
        c16_exp[i + 65535u] = from[pexp[i]];
        c16_log[from[pexp[i]]] = (uint16_t)i;
    }
    c16_log[0] = 0u;
    free(from);
    free(plog);
    free(pexp);
}

static void kvs_tables(void)
{
    dispatch_once_f(&g_kvs_tables_once, NULL, kvs_tables_build);
}

static inline uint16_t c16_mul(uint16_t a, uint16_t b)
{
    if (a == 0u || b == 0u) return 0u;
    return c16_exp[(uint32_t)c16_log[a] + c16_log[b]];
}

static inline uint16_t c16_inv(uint16_t a)
{
    return a == 0u ? 0u : c16_exp[(65535u - c16_log[a]) % 65535u];
}

// Gauss-Jordan inverse of an n x n GF(2^8) matrix with first-nonzero pivots.
// aug holds n * 2n bytes. Returns the rank; inv is valid when it is n.
static uint32_t g8_invert(uint32_t n, const uint8_t *a, uint8_t *inv,
                          uint8_t *aug)
{
    const uint32_t w = 2u * n;
    for (uint32_t r = 0u; r < n; r++) {
        memcpy(aug + (size_t)r * w, a + (size_t)r * n, n);
        memset(aug + (size_t)r * w + n, 0, n);
        aug[(size_t)r * w + n + r] = 1u;
    }
    uint32_t rank = 0u;
    for (uint32_t c = 0u; c < n; c++) {
        uint32_t p = rank;
        while (p < n && aug[(size_t)p * w + c] == 0u) p++;
        if (p == n) continue;
        if (p != rank) {
            for (uint32_t j = 0u; j < w; j++) {
                const uint8_t t = aug[(size_t)p * w + j];
                aug[(size_t)p * w + j] = aug[(size_t)rank * w + j];
                aug[(size_t)rank * w + j] = t;
            }
        }
        uint8_t *pr = aug + (size_t)rank * w;
        const uint8_t *iv = g8_mul[g8_inv[pr[c]]];
        for (uint32_t j = 0u; j < w; j++) pr[j] = iv[pr[j]];
        for (uint32_t r = 0u; r < n; r++) {
            if (r == rank) continue;
            uint8_t *rr = aug + (size_t)r * w;
            const uint8_t f = rr[c];
            if (f == 0u) continue;
            const uint8_t *fm = g8_mul[f];
            for (uint32_t j = 0u; j < w; j++) rr[j] ^= fm[pr[j]];
        }
        rank++;
    }
    if (rank == n) {
        for (uint32_t r = 0u; r < n; r++) {
            memcpy(inv + (size_t)r * n, aug + (size_t)r * w + n, n);
        }
    }
    return rank;
}

// ---------------------------------------------------------------------------
// NEON split-nibble GF(2^8) matrix product: out_i = sum_j M[i][j] in_j over
// a column range. nib holds 32 bytes per coefficient: c * l and c * (l << 4).
// ---------------------------------------------------------------------------

static void nib_tables(uint32_t count, const uint8_t *coef, uint8_t *nib)
{
    for (uint32_t e = 0u; e < count; e++) {
        const uint8_t *mr = g8_mul[coef[e]];
        for (uint32_t l = 0u; l < 16u; l++) {
            nib[(size_t)e * 32u + l] = mr[l];
            nib[(size_t)e * 32u + 16u + l] = mr[l << 4];
        }
    }
}

typedef struct mm_job {
    uint32_t rows_out, rows_in;
    const uint8_t *coef;
    const uint8_t *nib;
    const uint8_t *const *in;
    uint8_t *const *out;
} mm_job;

static void mm_range(const mm_job *jb, uint64_t lo, uint64_t hi)
{
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    for (uint64_t b0 = lo; b0 < hi; b0 += KVS_MM_BLOCK) {
        const uint64_t b1 = b0 + KVS_MM_BLOCK < hi ? b0 + KVS_MM_BLOCK : hi;
        for (uint32_t i = 0u; i < jb->rows_out; i++) {
            uint8_t *o = jb->out[i];
            const uint8_t *nb = jb->nib + (size_t)i * jb->rows_in * 32u;
            uint64_t x = b0;
            for (; x + 64u <= b1; x += 64u) {
                uint8x16_t a0 = vdupq_n_u8(0), a1 = a0, a2 = a0, a3 = a0;
                for (uint32_t j = 0u; j < jb->rows_in; j++) {
                    const uint8x16_t tl = vld1q_u8(nb + (size_t)j * 32u);
                    const uint8x16_t th = vld1q_u8(nb + (size_t)j * 32u + 16u);
                    const uint8_t *s = jb->in[j] + x;
                    const uint8x16_t v0 = vld1q_u8(s), v1 = vld1q_u8(s + 16);
                    const uint8x16_t v2 = vld1q_u8(s + 32), v3 = vld1q_u8(s + 48);
                    a0 = veorq_u8(a0, veorq_u8(vqtbl1q_u8(tl, vandq_u8(v0, mask)),
                                               vqtbl1q_u8(th, vshrq_n_u8(v0, 4))));
                    a1 = veorq_u8(a1, veorq_u8(vqtbl1q_u8(tl, vandq_u8(v1, mask)),
                                               vqtbl1q_u8(th, vshrq_n_u8(v1, 4))));
                    a2 = veorq_u8(a2, veorq_u8(vqtbl1q_u8(tl, vandq_u8(v2, mask)),
                                               vqtbl1q_u8(th, vshrq_n_u8(v2, 4))));
                    a3 = veorq_u8(a3, veorq_u8(vqtbl1q_u8(tl, vandq_u8(v3, mask)),
                                               vqtbl1q_u8(th, vshrq_n_u8(v3, 4))));
                }
                vst1q_u8(o + x, a0);
                vst1q_u8(o + x + 16, a1);
                vst1q_u8(o + x + 32, a2);
                vst1q_u8(o + x + 48, a3);
            }
            for (; x < b1; x++) {
                uint8_t acc = 0u;
                for (uint32_t j = 0u; j < jb->rows_in; j++) {
                    acc ^= g8_mul[jb->coef[(size_t)i * jb->rows_in + j]][jb->in[j][x]];
                }
                o[x] = acc;
            }
        }
    }
}

static void mm_part(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    (void)part;
    mm_range((const mm_job *)vctx, lo, hi);
}

// ---------------------------------------------------------------------------
// Scalar additive FFT over shard rows: log/exp products, butterflies applied
// to row segments, every symbol column independent.
// ---------------------------------------------------------------------------

static inline void row_mul_xor(uint16_t *x, const uint16_t *y, uint32_t lc,
                               uint64_t lo, uint64_t hi)
{
    for (uint64_t s = lo; s < hi; s++) {
        const uint16_t v = y[s];
        if (v != 0u) x[s] ^= c16_exp[(uint32_t)c16_log[v] + lc];
    }
}

static inline void row_xor(uint16_t *y, const uint16_t *x, uint64_t lo,
                           uint64_t hi)
{
    for (uint64_t s = lo; s < hi; s++) y[s] ^= x[s];
}

static void ifft_rows(uint16_t *const *rows, uint32_t N, uint32_t base,
                      uint64_t lo, uint64_t hi)
{
    for (uint32_t d = 1u, i = 0u; d < N; d <<= 1, i++) {
        for (uint32_t r = 0u; r < N; r += 2u * d) {
            const uint16_t c = (uint16_t)((base + r) >> i);
            for (uint32_t q = r; q < r + d; q++) {
                row_xor(rows[q + d], rows[q], lo, hi);
                if (c != 0u) row_mul_xor(rows[q], rows[q + d], c16_log[c], lo, hi);
            }
        }
    }
}

static void fft_rows(uint16_t *const *rows, uint32_t N, uint32_t base,
                     uint64_t lo, uint64_t hi)
{
    uint32_t lg = 0u;
    while ((1u << lg) < N) lg++;
    for (uint32_t s = 0u; s < lg; s++) {
        const uint32_t i = lg - 1u - s, d = 1u << i;
        for (uint32_t r = 0u; r < N; r += 2u * d) {
            const uint16_t c = (uint16_t)((base + r) >> i);
            for (uint32_t q = r; q < r + d; q++) {
                if (c != 0u) row_mul_xor(rows[q], rows[q + d], c16_log[c], lo, hi);
                row_xor(rows[q + d], rows[q], lo, hi);
            }
        }
    }
}

// FWHT modulo 65535.
static void fwht_mod(uint32_t *a, uint32_t n)
{
    for (uint32_t d = 1u; d < n; d <<= 1) {
        for (uint32_t r = 0u; r < n; r += 2u * d) {
            for (uint32_t q = r; q < r + d; q++) {
                const uint32_t x = a[q], y = a[q + d];
                uint32_t s = x + y, t = x + 65535u - y;
                if (s >= 65535u) s -= 65535u;
                if (t >= 65535u) t -= 65535u;
                a[q] = s;
                a[q + d] = t;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar narrow-sense RS(n, k) errors-only decoding over GF(2^8)
// ---------------------------------------------------------------------------

// All syndromes in one pass, one Horner chain per root.
static int dec_syndromes(uint32_t n, uint32_t nsym, const uint8_t *cw,
                         uint8_t *S)
{
    const uint8_t *mr[255];
    for (uint32_t j = 0u; j < nsym; j++) {
        mr[j] = g8_mul[g8_exp[j + 1u]];
        S[j] = 0u;
    }
    for (uint32_t i = 0u; i < n; i++) {
        const uint8_t c = cw[i];
        for (uint32_t j = 0u; j < nsym; j++) S[j] = (uint8_t)(mr[j][S[j]] ^ c);
    }
    int nz = 0;
    for (uint32_t j = 0u; j < nsym; j++) nz |= S[j] != 0u;
    return nz;
}

static int32_t dec_one(uint32_t n, uint32_t k, const uint8_t *in, uint8_t *out)
{
    const uint32_t nsym = n - k;
    uint8_t S[255], C[256], B[256], T[256];
    memcpy(out, in, n);
    if (!dec_syndromes(n, nsym, in, S)) return 0;
    memset(C, 0, sizeof C);
    memset(B, 0, sizeof B);
    C[0] = B[0] = 1u;
    uint32_t L = 0u, m = 1u;
    uint8_t b = 1u;
    for (uint32_t r = 0u; r < nsym; r++) {
        uint8_t d = S[r];
        for (uint32_t i = 1u; i <= L; i++) d ^= g8_mul[C[i]][S[r - i]];
        if (d == 0u) {
            m++;
            continue;
        }
        const uint8_t coef = g8_mul[d][g8_inv[b]];
        if (2u * L <= r) {
            memcpy(T, C, sizeof T);
            for (uint32_t i = 0u; i + m <= nsym; i++) C[i + m] ^= g8_mul[coef][B[i]];
            L = r + 1u - L;
            memcpy(B, T, sizeof B);
            b = d;
            m = 1u;
        } else {
            for (uint32_t i = 0u; i + m <= nsym; i++) C[i + m] ^= g8_mul[coef][B[i]];
            m++;
        }
    }
    if (2u * L > nsym) return -1;
    uint8_t omega[255];
    for (uint32_t i = 0u; i < nsym; i++) {
        uint8_t acc = 0u;
        for (uint32_t j = 0u; j <= i && j <= L; j++) acc ^= g8_mul[C[j]][S[i - j]];
        omega[i] = acc;
    }
    // Chien search: term_j = C_j X^-j, and X^-1 gains a factor alpha from
    // one byte to the next.
    uint8_t term[256];
    const uint32_t x0 = (256u - n) % 255u;
    for (uint32_t j = 0u; j <= L; j++) {
        term[j] = C[j] ? g8_exp[((uint32_t)g8_log[C[j]] + x0 * j) % 255u] : 0u;
    }
    uint32_t found = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        uint8_t v = 0u;
        for (uint32_t j = 0u; j <= L; j++) v ^= term[j];
        for (uint32_t j = 1u; j <= L; j++) term[j] = g8_mul[term[j]][g8_exp[j]];
        if (v != 0u) continue;
        const uint32_t xinv_log = (x0 + i) % 255u;
        uint8_t num = 0u, den = 0u;
        for (uint32_t j = 0u; j < nsym; j++) {
            if (omega[j] != 0u) {
                num ^= g8_exp[((uint32_t)g8_log[omega[j]] + xinv_log * j) % 255u];
            }
        }
        for (uint32_t j = 1u; j <= L; j += 2u) {
            if (C[j] != 0u) {
                den ^= g8_exp[((uint32_t)g8_log[C[j]] + xinv_log * (j - 1u)) % 255u];
            }
        }
        if (den == 0u || num == 0u) {
            memcpy(out, in, n);
            return -1;
        }
        out[i] ^= g8_mul[num][g8_inv[den]];
        found++;
    }
    if (found != L || dec_syndromes(n, nsym, out, S)) {
        memcpy(out, in, n);
        return -1;
    }
    return (int32_t)L;
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

@interface BMVsCodGraph : NSObject
@property(nonatomic, strong) MPSGraph *g;
@property(nonatomic, strong) MPSGraphTensor *x;
@property(nonatomic, strong) MPSGraphTensor *y;
@property(nonatomic, strong) MPSGraphExecutable *ex1;
@property(nonatomic, strong) MPSGraphExecutable *ex0;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *ed1;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *ed0;
@property(nonatomic, strong) MPSGraphTensorData *xd;
@property(nonatomic, strong) MPSGraphTensorData *yd;
@end

@implementation BMVsCodGraph
@end

typedef struct kvs_state {
    kvs_case which;
    bm_gpu_coding *ctx;
    uint32_t k, m, ne;       // stripes
    uint32_t n, kd;          // decode RS(n, kd)
    uint32_t rk;             // rlnc k
    uint64_t len, batch;
    uint32_t mp, npts;       // fft layout
    uint32_t erased[256];
    uint32_t *ferased;       // fft erasures
    uint64_t in_bytes, aux_bytes, out_bytes, res_count;

    id<MTLBuffer> in[2];
    id<MTLBuffer> aux[2];
    id<MTLBuffer> out[2];
    int32_t *res[2];

    uint8_t *ref;
    int32_t *ref_res;

    // Base workspaces, allocated once.
    uint8_t *coef;           // rows_out x rows_in GF(2^8) matrix
    uint8_t *nib;
    uint32_t src[255];
    const uint8_t *mm_in[255];
    uint8_t *mm_out[255];
    uint16_t **rows;         // fft row pointers, one table per part
    uint8_t *work;           // fft work rows
    uint8_t *work2;
    uint32_t *ind, *lw, *logw;
    uint8_t *part_aug;       // rlnc per-part scratch
    uint8_t *part_inv;
    uint8_t *part_nib;

    BMVsCodGraph *graph;
    kvs_cand base_cand;
    int base_event;
    int corrupt;
} kvs_state;

// ---------------------------------------------------------------------------
// Base implementations
// ---------------------------------------------------------------------------

static void run_mm_base(kvs_state *st, uint32_t rows_out, uint32_t rows_in,
                        uint64_t cols)
{
    mm_job jb = {rows_out, rows_in, st->coef, st->nib, st->mm_in, st->mm_out};
    kvs_par(cols, 64u, mm_part, &jb);
}

typedef struct fenc_job {
    kvs_state *st;
    const uint8_t *data;
    uint8_t *parity;
} fenc_job;

static void fenc_part(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    (void)part;
    fenc_job *jb = (fenc_job *)vctx;
    kvs_state *st = jb->st;
    const uint32_t mp = st->mp, k = st->k;
    const uint64_t L = st->len;
    uint16_t *const *w = st->rows;
    uint16_t *const *t = st->rows + mp;
    const uint32_t chunks = (k + mp - 1u) / mp;
    for (uint64_t b0 = lo; b0 < hi; b0 += KVS_FFT_BLOCK) {
        const uint64_t b1 = b0 + KVS_FFT_BLOCK < hi ? b0 + KVS_FFT_BLOCK : hi;
        for (uint32_t ch = 0u; ch < chunks; ch++) {
            uint16_t *const *dst = ch == 0u ? w : t;
            for (uint32_t r = 0u; r < mp; r++) {
                const uint32_t z = ch * mp + r;
                if (z < k) {
                    const uint16_t *s = (const uint16_t *)(const void *)(jb->data + (size_t)z * L);
                    memcpy(dst[r] + b0, s + b0, (size_t)(b1 - b0) * 2u);
                } else {
                    memset(dst[r] + b0, 0, (size_t)(b1 - b0) * 2u);
                }
            }
            ifft_rows(dst, mp, (ch + 1u) * mp, b0, b1);
            if (ch != 0u) {
                for (uint32_t r = 0u; r < mp; r++) row_xor(w[r], t[r], b0, b1);
            }
        }
        fft_rows(w, mp, 0u, b0, b1);
        for (uint32_t j = 0u; j < st->m; j++) {
            uint16_t *p = (uint16_t *)(void *)(jb->parity + (size_t)j * L);
            memcpy(p + b0, w[j] + b0, (size_t)(b1 - b0) * 2u);
        }
    }
}

typedef struct frec_job {
    kvs_state *st;
    const uint8_t *stripe;
    uint8_t *out;
} frec_job;

static void frec_part(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    (void)part;
    frec_job *jb = (frec_job *)vctx;
    kvs_state *st = jb->st;
    const uint32_t n = st->npts, mp = st->mp, k = st->k, m = st->m;
    const uint64_t L = st->len;
    uint16_t *const *w = st->rows;
    for (uint64_t b0 = lo; b0 < hi; b0 += KVS_FFT_BLOCK) {
        const uint64_t b1 = b0 + KVS_FFT_BLOCK < hi ? b0 + KVS_FFT_BLOCK : hi;
        for (uint32_t p = 0u; p < n; p++) {
            const uint8_t *row = NULL;
            if (!st->ind[p]) {
                if (p < m) row = jb->stripe + (size_t)(k + p) * L;
                else if (p >= mp && p < mp + k) row = jb->stripe + (size_t)(p - mp) * L;
            }
            uint16_t *dst = w[p];
            if (row == NULL) {
                memset(dst + b0, 0, (size_t)(b1 - b0) * 2u);
                continue;
            }
            const uint16_t *s = (const uint16_t *)(const void *)row;
            const uint32_t lc = st->lw[p];
            for (uint64_t q = b0; q < b1; q++) {
                const uint16_t v = s[q];
                dst[q] = v ? c16_exp[(uint32_t)c16_log[v] + lc] : 0u;
            }
        }
        ifft_rows(w, n, 0u, b0, b1);
        for (uint32_t t = 0u; t < n; t++) {
            for (uint32_t bit = 1u; bit < n; bit <<= 1) {
                if ((t & bit) == 0u) row_xor(w[t], w[t | bit], b0, b1);
            }
        }
        fft_rows(w, n, 0u, b0, b1);
        for (uint32_t q = 0u; q < st->ne; q++) {
            const uint32_t e = st->ferased[q];
            const uint32_t p = e < k ? mp + e : e - k;
            const uint32_t lc = (65535u - st->lw[p]) % 65535u;
            const uint16_t *s = w[p];
            uint16_t *o = (uint16_t *)(void *)(jb->out + (size_t)q * L);
            for (uint64_t x = b0; x < b1; x++) {
                const uint16_t v = s[x];
                o[x] = v ? c16_exp[(uint32_t)c16_log[v] + lc] : 0u;
            }
        }
    }
}

// Erasure locator logarithms at every position: lw[p] = log prod (p - e)
// over erased e != p, through log-domain Walsh-Hadamard convolution.
static void frec_locator(kvs_state *st)
{
    const uint32_t n = st->npts;
    memset(st->ind, 0, (size_t)n * sizeof(uint32_t));
    for (uint32_t p = st->m; p < st->mp; p++) st->ind[p] = 1u;
    for (uint32_t q = 0u; q < st->ne; q++) {
        const uint32_t e = st->ferased[q];
        st->ind[e < st->k ? st->mp + e : e - st->k] = 1u;
    }
    memcpy(st->lw, st->ind, (size_t)n * sizeof(uint32_t));
    fwht_mod(st->lw, n);
    for (uint32_t p = 0u; p < n; p++) {
        st->lw[p] = (uint32_t)(((uint64_t)st->lw[p] * st->logw[p]) % 65535u);
    }
    fwht_mod(st->lw, n);
    // 2^16 = 1 (mod 65535), so the inverse of n = 2^s is 2^(16 - s).
    uint32_t lg = 0u;
    while ((1u << lg) < n) lg++;
    const uint32_t inv_n = (uint32_t)((1ull << (16u - lg)) % 65535u);
    for (uint32_t p = 0u; p < n; p++) {
        st->lw[p] = (uint32_t)(((uint64_t)st->lw[p] * inv_n) % 65535u);
    }
    for (uint32_t p = 0u; p < n; p++) st->ind[p] = st->ind[p] != 0u;
}

typedef struct dec_job {
    kvs_state *st;
    const uint8_t *in;
    uint8_t *out;
    int32_t *cor;
} dec_job;

static void dec_part(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    (void)part;
    dec_job *jb = (dec_job *)vctx;
    const uint32_t n = jb->st->n, k = jb->st->kd;
    for (uint64_t b = lo; b < hi; b++) {
        jb->cor[b] = dec_one(n, k, jb->in + b * n, jb->out + b * n);
    }
}

typedef struct rlnc_job {
    kvs_state *st;
    const uint8_t *coef;
    const uint8_t *pay;
    uint8_t *out;
    uint32_t *rank;
} rlnc_job;

static void rlnc_part(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    rlnc_job *jb = (rlnc_job *)vctx;
    kvs_state *st = jb->st;
    const uint32_t k = st->rk;
    const uint64_t L = st->len;
    uint8_t *aug = st->part_aug + (size_t)part * 2u * k * k;
    uint8_t *inv = st->part_inv + (size_t)part * k * k;
    uint8_t *nib = st->part_nib + (size_t)part * k * k * 32u;
    const uint8_t *in[64];
    uint8_t *out[64];
    for (uint64_t b = lo; b < hi; b++) {
        const size_t kl = (size_t)k * L;
        const uint32_t rank = g8_invert(k, jb->coef + b * k * k, inv, aug);
        jb->rank[b] = rank;
        if (rank != k) {
            memset(jb->out + b * kl, 0, kl);
            continue;
        }
        nib_tables(k * k, inv, nib);
        for (uint32_t r = 0u; r < k; r++) {
            in[r] = jb->pay + b * kl + (size_t)r * L;
            out[r] = jb->out + b * kl + (size_t)r * L;
        }
        mm_job mj = {k, k, inv, nib, in, out};
        mm_range(&mj, 0u, L);
    }
}

// ---------------------------------------------------------------------------
// MPSGraph GF(2) bit-matrix product: GF(2^8) products by constants are
// linear over GF(2), so out = W bits(in) mod 2 with W 8 rows_out x 8 rows_in.
// Columns are cut into slices whose float16 bit planes fit the chunk budget.
// ---------------------------------------------------------------------------

static MPSGraphTensor *bits_slice(MPSGraph *g, MPSGraphTensor *x,
                                  MPSGraphTensor *W, MPSGraphTensor *sh8,
                                  MPSGraphTensor *sh32, uint32_t R,
                                  uint32_t ro, uint64_t c0, uint64_t lc)
{
    MPSGraphTensor *one8 = [g constantWithScalar:1.0 dataType:MPSDataTypeUInt8];
    MPSGraphTensor *one32 = [g constantWithScalar:1.0 dataType:MPSDataTypeInt32];
    MPSGraphTensor *s = [g sliceTensor:x dimension:1 start:(NSInteger)c0
                                length:(NSInteger)lc name:nil];
    s = [g reshapeTensor:s withShape:@[@(R), @1, @(lc)] name:nil];
    MPSGraphTensor *b = [g bitwiseRightShiftWithPrimaryTensor:s
                                              secondaryTensor:sh8
                                                         name:nil];
    b = [g bitwiseANDWithPrimaryTensor:b secondaryTensor:one8 name:nil];
    b = [g reshapeTensor:b withShape:@[@(8u * R), @(lc)] name:nil];
    b = [g castTensor:b toType:MPSDataTypeFloat16 name:nil];
    MPSGraphTensor *y = [g matrixMultiplicationWithPrimaryTensor:W
                                                 secondaryTensor:b
                                                            name:nil];
    y = [g castTensor:y toType:MPSDataTypeInt32 name:nil];
    y = [g bitwiseANDWithPrimaryTensor:y secondaryTensor:one32 name:nil];
    y = [g reshapeTensor:y withShape:@[@(ro), @8, @(lc)] name:nil];
    y = [g bitwiseLeftShiftWithPrimaryTensor:y secondaryTensor:sh32 name:nil];
    y = [g reductionSumWithTensor:y axis:1 name:nil];
    y = [g reshapeTensor:y withShape:@[@(ro), @(lc)] name:nil];
    return [g castTensor:y toType:MPSDataTypeUInt8 name:nil];
}

// coef is ro x R; returns nil when no slicing fits.
static BMVsCodGraph *make_bits_graph(const uint8_t *coef, uint32_t R,
                                     uint32_t ro, uint64_t L,
                                     id<MTLBuffer> in, id<MTLBuffer> out)
{
    uint64_t lc = L;
    while (16u * (uint64_t)R * lc > KVS_BITS_CHUNK_BYTES && (lc & 1u) == 0u &&
           lc > 64u) {
        lc >>= 1;
    }
    if (16u * (uint64_t)R * lc > 4u * KVS_BITS_CHUNK_BYTES ||
        L / lc > KVS_MAX_GRAPH_CHUNKS) {
        return nil;
    }
    const size_t wn = (size_t)64u * R * ro;
    __fp16 *w = (__fp16 *)calloc(wn, sizeof(__fp16));
    if (w == NULL) return nil;
    for (uint32_t i = 0u; i < ro; i++) {
        for (uint32_t j = 0u; j < R; j++) {
            const uint8_t c = coef[(size_t)i * R + j];
            for (uint32_t bi = 0u; bi < 8u; bi++) {
                const uint8_t p = g8_mul[c][1u << bi];
                for (uint32_t bo = 0u; bo < 8u; bo++) {
                    w[(size_t)(8u * i + bo) * (8u * R) + 8u * j + bi] =
                        (__fp16)((p >> bo) & 1u);
                }
            }
        }
    }
    BMVsCodGraph *gr = [BMVsCodGraph new];
    MPSGraph *g = [MPSGraph new];
    gr.g = g;
    gr.x = [g placeholderWithShape:@[@(R), @(L)] dataType:MPSDataTypeUInt8
                              name:nil];
    MPSGraphTensor *W = [g constantWithData:[NSData dataWithBytes:w
                                                           length:wn * sizeof(__fp16)]
                                      shape:@[@(8u * ro), @(8u * R)]
                                   dataType:MPSDataTypeFloat16];
    free(w);
    uint8_t s8[8];
    int32_t s32[8];
    for (int i = 0; i < 8; i++) {
        s8[i] = (uint8_t)i;
        s32[i] = i;
    }
    MPSGraphTensor *sh8 = [g constantWithData:[NSData dataWithBytes:s8 length:8u]
                                        shape:@[@1, @8, @1]
                                     dataType:MPSDataTypeUInt8];
    MPSGraphTensor *sh32 = [g constantWithData:[NSData dataWithBytes:s32 length:32u]
                                         shape:@[@1, @8, @1]
                                      dataType:MPSDataTypeInt32];
    NSMutableArray<MPSGraphTensor *> *parts = [NSMutableArray new];
    for (uint64_t c0 = 0u; c0 < L; c0 += lc) {
        [parts addObject:bits_slice(g, gr.x, W, sh8, sh32, R, ro, c0, lc)];
    }
    gr.y = parts.count == 1u ? parts[0] : [g concatTensors:parts dimension:1
                                                      name:nil];
    MPSGraphCompilationDescriptor *cd1 = [MPSGraphCompilationDescriptor new];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [MPSGraphCompilationDescriptor new];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    gr.ed1 = [MPSGraphExecutionDescriptor new];
    gr.ed1.compilationDescriptor = cd1;
    gr.ed0 = [MPSGraphExecutionDescriptor new];
    gr.ed0.compilationDescriptor = cd0;
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_kvs_dev];
    NSDictionary *feeds = @{
        gr.x : [[MPSGraphShapedType alloc] initWithShape:@[@(R), @(L)]
                                                dataType:MPSDataTypeUInt8]
    };
    gr.ex1 = [g compileWithDevice:mdev
                            feeds:feeds
                    targetTensors:@[gr.y]
                 targetOperations:nil
            compilationDescriptor:cd1];
    gr.ex0 = [g compileWithDevice:mdev
                            feeds:feeds
                    targetTensors:@[gr.y]
                 targetOperations:nil
            compilationDescriptor:cd0];
    gr.xd = [[MPSGraphTensorData alloc] initWithMTLBuffer:in
                                                    shape:@[@(R), @(L)]
                                                 dataType:MPSDataTypeUInt8];
    gr.yd = [[MPSGraphTensorData alloc] initWithMTLBuffer:out
                                                    shape:@[@(ro), @(L)]
                                                 dataType:MPSDataTypeUInt8];
    return gr;
}

static bm_status run_graph(BMVsCodGraph *gr, kvs_cand c, int use_ev)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_kvs_queue];
        if (mcb == nil) return BM_ERR_METAL;
        @try {
            switch (c) {
            case KC_MPSG_EX_L1:
                if (gr.ex1 == nil) return BM_ERR_UNSUPPORTED;
                [gr.ex1 encodeToCommandBuffer:mcb
                                  inputsArray:@[gr.xd]
                                 resultsArray:@[gr.yd]
                          executionDescriptor:nil];
                break;
            case KC_MPSG_EX_L0:
                if (gr.ex0 == nil) return BM_ERR_UNSUPPORTED;
                [gr.ex0 encodeToCommandBuffer:mcb
                                  inputsArray:@[gr.xd]
                                 resultsArray:@[gr.yd]
                          executionDescriptor:nil];
                break;
            case KC_MPSG_L1:
            case KC_MPSG_L0:
                [gr.g encodeToCommandBuffer:mcb
                                      feeds:@{gr.x : gr.xd}
                           targetOperations:nil
                          resultsDictionary:@{gr.y : gr.yd}
                        executionDescriptor:c == KC_MPSG_L1 ? gr.ed1 : gr.ed0];
                break;
            default:
                return BM_ERR_ARG;
            }
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_GPU;
        }
        return wait_cb_kvs(mcb, use_ev);
    }
}

// ---------------------------------------------------------------------------
// Running each side
// ---------------------------------------------------------------------------

static bm_status run_ours_once(kvs_state *st)
{
    void *in = (__bridge void *)st->in[VS_OURS];
    void *aux = (__bridge void *)st->aux[VS_OURS];
    void *out = (__bridge void *)st->out[VS_OURS];
    switch (st->which) {
    case KVS_ENC:
        return bm_gpu_coding_rs_encode_u8(st->ctx, st->k, st->m, st->len, in,
                                          out, NULL, NULL);
    case KVS_REC:
        return bm_gpu_coding_rs_reconstruct_u8(st->ctx, st->k, st->m, st->len,
                                               in, st->erased, st->ne, out,
                                               NULL, NULL);
    case KVS_FENC:
        return bm_gpu_coding_fft_rs_encode_u16(st->ctx, st->k, st->m, st->len,
                                               in, out, NULL, NULL);
    case KVS_FREC:
        return bm_gpu_coding_fft_rs_reconstruct_u16(st->ctx, st->k, st->m,
                                                    st->len, in, st->ferased,
                                                    st->ne, out, NULL, NULL);
    case KVS_DEC:
        return bm_gpu_coding_rs_decode_errors_u8(st->ctx, st->n, st->kd,
                                                 st->batch, in, NULL, out,
                                                 st->res[VS_OURS], NULL, NULL);
    case KVS_RLNC:
        return bm_gpu_coding_rlnc_solve_u8(st->ctx, st->rk, st->len, st->batch,
                                           aux, in, out,
                                           (uint32_t *)st->res[VS_OURS], NULL,
                                           NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_gcd(kvs_state *st, int side)
{
    const uint8_t *in = (const uint8_t *)st->in[side].contents;
    uint8_t *out = (uint8_t *)st->out[side].contents;
    const uint64_t L = st->len;
    switch (st->which) {
    case KVS_ENC:
        for (uint32_t j = 0u; j < st->k; j++) st->mm_in[j] = in + (size_t)j * L;
        for (uint32_t i = 0u; i < st->m; i++) st->mm_out[i] = out + (size_t)i * L;
        run_mm_base(st, st->m, st->k, L);
        return BM_OK;
    case KVS_REC:
        for (uint32_t j = 0u; j < st->k; j++) {
            st->mm_in[j] = in + (size_t)st->src[j] * L;
        }
        for (uint32_t i = 0u; i < st->ne; i++) st->mm_out[i] = out + (size_t)i * L;
        run_mm_base(st, st->ne, st->k, L);
        return BM_OK;
    case KVS_FENC: {
        fenc_job jb = {st, in, out};
        kvs_par(L / 2u, KVS_FFT_BLOCK, fenc_part, &jb);
        return BM_OK;
    }
    case KVS_FREC: {
        frec_locator(st);
        frec_job jb = {st, in, out};
        kvs_par(L / 2u, KVS_FFT_BLOCK, frec_part, &jb);
        return BM_OK;
    }
    case KVS_DEC: {
        dec_job jb = {st, in, out, st->res[side]};
        kvs_par(st->batch, 1u, dec_part, &jb);
        return BM_OK;
    }
    case KVS_RLNC: {
        rlnc_job jb = {st, (const uint8_t *)st->aux[side].contents, in, out,
                       (uint32_t *)st->res[side]};
        kvs_par(st->batch, 1u, rlnc_part, &jb);
        return BM_OK;
    }
    }
    return BM_ERR_ARG;
}

static bm_status run_base(kvs_state *st, kvs_cand c, int use_ev)
{
    if (c == KC_GCD) return run_base_gcd(st, VS_BASE);
    if (st->graph == nil) return BM_ERR_UNSUPPORTED;
    return run_graph(st->graph, c, use_ev);
}

static bm_status trial_base(kvs_state *st, kvs_cand c, int use_ev,
                            double *med_ns)
{
    const uint64_t t_warm0 = bm_cpu_now_ns();
    do {
        const bm_status s = run_base(st, c, use_ev);
        if (s != BM_OK) return s;
    } while (bm_cpu_now_ns() - t_warm0 < KVS_TRIAL_WARM_NS);
    double samples[KVS_TRIAL_SAMPLES];
    for (int i = 0; i < KVS_TRIAL_SAMPLES; i++) {
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status s = run_base(st, c, use_ev);
        const uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) return s;
        samples[i] = (double)(t1 - t0);
    }
    *med_ns = median_double(samples, KVS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status kvs_sample(void *vstate, int side, uint32_t calls,
                            uint64_t *ns)
{
    kvs_state *st = (kvs_state *)vstate;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        const bm_status s = side == VS_OURS
                                ? run_ours_once(st)
                                : run_base(st, st->base_cand, st->base_event);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void kvs_release(void *vstate)
{
    kvs_state *st = (kvs_state *)vstate;
    if (st == NULL) return;
    bm_gpu_coding_free(st->ctx);
    for (int s = 0; s < 2; s++) {
        st->in[s] = nil;
        st->aux[s] = nil;
        st->out[s] = nil;
        free(st->res[s]);
    }
    free(st->ferased);
    free(st->ref);
    free(st->ref_res);
    free(st->coef);
    free(st->nib);
    free(st->rows);
    free(st->work);
    free(st->work2);
    free(st->ind);
    free(st->lw);
    free(st->logw);
    free(st->part_aug);
    free(st->part_inv);
    free(st->part_nib);
    st->graph = nil;
    free(st);
}

static void zero_side_output(kvs_state *st, int side)
{
    memset(st->out[side].contents, 0, st->out[side].length);
    if (st->res[side] != NULL) {
        memset(st->res[side], 0x55, (size_t)st->res_count * 4u);
    }
}

static void corrupt_side(kvs_state *st, int side)
{
    ((uint8_t *)st->out[side].contents)[0] ^= 0xFFu;
}

static int verify_side(const kvs_state *st, int side, char *txt, size_t txt_sz)
{
    const uint8_t *o = (const uint8_t *)st->out[side].contents;
    uint64_t bad = 0u;
    for (uint64_t i = 0u; i < st->out_bytes; i++) bad += o[i] != st->ref[i];
    uint64_t bad_res = 0u;
    if (st->res_count > 0u) {
        for (uint64_t i = 0u; i < st->res_count; i++) {
            bad_res += st->res[side][i] != st->ref_res[i];
        }
    }
    switch (st->which) {
    case KVS_ENC:
    case KVS_FENC:
        snprintf(txt, txt_sz, "parity bytes=%llu mismatched=%llu vs %s",
                 (unsigned long long)st->out_bytes, (unsigned long long)bad,
                 st->which == KVS_ENC ? "NEON reference (scalar-sampled)"
                                      : "scalar FFT reference (Lagrange-sampled)");
        break;
    case KVS_REC:
    case KVS_FREC:
        snprintf(txt, txt_sz,
                 "%u erased shards bytes=%llu mismatched=%llu vs originals",
                 st->ne, (unsigned long long)st->out_bytes,
                 (unsigned long long)bad);
        break;
    case KVS_DEC:
        snprintf(txt, txt_sz,
                 "%llu words t=%u bytes mismatched=%llu corrected-count "
                 "mismatched=%llu vs originals",
                 (unsigned long long)st->batch, (st->n - st->kd) / 2u,
                 (unsigned long long)bad, (unsigned long long)bad_res);
        break;
    case KVS_RLNC:
        snprintf(txt, txt_sz,
                 "%llu blocks bytes mismatched=%llu rank mismatched=%llu vs "
                 "originals",
                 (unsigned long long)st->batch, (unsigned long long)bad,
                 (unsigned long long)bad_res);
        break;
    }
    return bad == 0u && bad_res == 0u;
}

static const char *cand_name(kvs_cand c, kvs_case w)
{
    switch (c) {
    case KC_GCD:
        return (w == KVS_ENC || w == KVS_REC || w == KVS_RLNC) ? "gcd.10T.neon"
                                                              : "gcd.10T.scalar";
    case KC_MPSG_EX_L1: return "mpsg.exL1";
    case KC_MPSG_EX_L0: return "mpsg.exL0";
    case KC_MPSG_L1: return "mpsg.L1";
    case KC_MPSG_L0: return "mpsg.L0";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// Inputs and references
// ---------------------------------------------------------------------------

static void cauchy(uint32_t k, uint32_t m, uint8_t *c)
{
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < k; j++) {
            c[(size_t)i * k + j] = g8_inv[(uint8_t)((k + i) ^ j)];
        }
    }
}

static void pick_distinct(uint32_t total, uint32_t count, uint32_t *out,
                          uint64_t *s)
{
    uint8_t *used = (uint8_t *)calloc(total, 1u);
    if (used == NULL) abort();
    uint32_t c = 0u;
    while (c < count) {
        const uint32_t e = (uint32_t)(rng_next(s) % total);
        if (used[e]) continue;
        used[e] = 1u;
        out[c++] = e;
    }
    free(used);
}

// Scalar spot check of a GF(2^8) matrix product on sampled columns.
static int mm_sample_ok(uint32_t rows_out, uint32_t rows_in, const uint8_t *coef,
                        const uint8_t *const *in, const uint8_t *out,
                        uint64_t L, uint64_t seed)
{
    uint64_t s = seed | 1u;
    for (uint32_t t = 0u; t < KVS_SAMPLE_COLS; t++) {
        const uint64_t x = rng_next(&s) % L;
        for (uint32_t i = 0u; i < rows_out; i++) {
            uint8_t acc = 0u;
            for (uint32_t j = 0u; j < rows_in; j++) {
                acc ^= g8_mul[coef[(size_t)i * rows_in + j]][in[j][x]];
            }
            if (acc != out[(size_t)i * L + x]) return 0;
        }
    }
    return 1;
}

// Lagrange interpolation of the FFT code's parity at two symbol columns.
static int fft_sample_ok(const kvs_state *st, const uint8_t *data,
                         const uint8_t *parity)
{
    const uint32_t k = st->k, m = st->m, mp = st->mp, P = st->npts - mp;
    uint16_t *dinv = (uint16_t *)malloc((size_t)k * 2u);
    if (dinv == NULL) return 0;
    for (uint32_t q = 0u; q < k; q++) {
        uint16_t den = 1u;
        for (uint32_t r = 0u; r < P; r++) {
            if (r != q) den = c16_mul(den, (uint16_t)((mp + q) ^ (mp + r)));
        }
        dinv[q] = c16_inv(den);
    }
    const uint64_t syms = st->len / 2u;
    const uint64_t cols[2] = {0u, syms - 1u};
    int ok = 1;
    const uint32_t jstep = m > 64u ? m / 64u : 1u;
    for (uint32_t j = 0u; j < m && ok; j += jstep) {
        uint16_t all = 1u;
        for (uint32_t r = 0u; r < P; r++) {
            all = c16_mul(all, (uint16_t)(j ^ (mp + r)));
        }
        for (int c = 0; c < 2; c++) {
            uint16_t acc = 0u;
            for (uint32_t q = 0u; q < k; q++) {
                const uint8_t *p = data + (size_t)q * st->len + cols[c] * 2u;
                const uint16_t v = (uint16_t)(p[0] | (p[1] << 8));
                const uint16_t wq = c16_mul(c16_mul(all, c16_inv((uint16_t)(j ^ (mp + q)))),
                                            dinv[q]);
                acc ^= c16_mul(wq, v);
            }
            const uint8_t *pp = parity + (size_t)j * st->len + cols[c] * 2u;
            ok &= acc == (uint16_t)(pp[0] | (pp[1] << 8));
        }
    }
    free(dinv);
    return ok;
}

static bm_status kvs_fail(kvs_state *st, bm_status status, char *message,
                          size_t message_size, const char *name,
                          const char *why)
{
    kvs_release(st);
    snprintf(message, message_size, "%s: %s", name, why);
    return status;
}

// ---------------------------------------------------------------------------
// Prepare
// ---------------------------------------------------------------------------

bm_status vs_coding_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            return BM_ERR_ARG;
        }
        memset(pair, 0, sizeof *pair);
        const char *nm = request->name;
        kvs_case which;
        if (strcmp(nm, "coding.hetero.rs_encode.u8") == 0) {
            which = KVS_ENC;
        } else if (strcmp(nm, "coding.hetero.rs_reconstruct.u8") == 0) {
            which = KVS_REC;
        } else if (strcmp(nm, "coding.hetero.fft_rs_encode.u16") == 0) {
            which = KVS_FENC;
        } else if (strcmp(nm, "coding.hetero.fft_rs_reconstruct.u16") == 0) {
            which = KVS_FREC;
        } else if (strcmp(nm, "coding.hetero.rs_decode_errors.u8") == 0) {
            which = KVS_DEC;
        } else if (strcmp(nm, "coding.hetero.rlnc_solve.u8") == 0) {
            which = KVS_RLNC;
        } else {
            snprintf(message, message_size, "unknown coding vs case: %s", nm);
            return BM_ERR_ARG;
        }
        if (request->dim_count != 3) {
            snprintf(message, message_size, "%s expects 3 dims, got %d", nm,
                     request->dim_count);
            return BM_ERR_RANGE;
        }
        for (int i = 0; i < 3; i++) {
            if (request->dims[i] == 0u ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size, "%s: dim[%d] out of range", nm,
                         i);
                return BM_ERR_RANGE;
            }
        }
        const uint32_t d0 = (uint32_t)request->dims[0];
        const uint32_t d1 = (uint32_t)request->dims[1];
        const uint32_t d2 = (uint32_t)request->dims[2];
        int shape_ok = 1;
        switch (which) {
        case KVS_ENC:
        case KVS_REC:
            shape_ok = (uint64_t)d0 + d1 <= BM_CODING_RS_MAX_SHARDS;
            break;
        case KVS_FENC:
        case KVS_FREC:
            shape_ok = bm_coding_fft_rs_layout(d0, d1, NULL, NULL) == BM_OK &&
                       (d2 & 1u) == 0u;
            break;
        case KVS_DEC:
            shape_ok = d1 <= BM_CODING_DECODE_MAX_N && d2 < d1;
            break;
        case KVS_RLNC:
            shape_ok = d1 <= BM_CODING_RLNC_MAX_K;
            break;
        }
        if (!shape_ok) {
            snprintf(message, message_size, "%s: invalid code shape", nm);
            return BM_ERR_RANGE;
        }
        bm_status status = open_kvs_metal(message, message_size);
        if (status != BM_OK) return status;
        kvs_tables();

        kvs_state *st = (kvs_state *)calloc(1u, sizeof(kvs_state));
        if (st == NULL) return BM_ERR_MEMORY;
        st->which = which;
        st->corrupt = request->corrupt;
        double flops = 0.0;
        uint64_t work_bytes = 0u;
        switch (which) {
        case KVS_ENC:
        case KVS_REC:
        case KVS_FENC:
        case KVS_FREC: {
            st->k = d0;
            st->m = d1;
            st->len = d2;
            const int rec = which == KVS_REC || which == KVS_FREC;
            st->ne = rec ? d1 : 0u;
            st->in_bytes = (uint64_t)(rec ? d0 + d1 : d0) * d2;
            st->out_bytes = (uint64_t)d1 * d2;
            if (which == KVS_FENC || which == KVS_FREC) {
                (void)bm_coding_fft_rs_layout(d0, d1, &st->mp, &st->npts);
                const double lg_mp = log2((double)st->mp);
                const double lg_n = log2((double)st->npts);
                const double syms = (double)d2 / 2.0;
                if (which == KVS_FENC) {
                    const double chunks = ceil((double)d0 / (double)st->mp);
                    flops = 2.0 * (chunks + 1.0) * 0.5 * st->mp * lg_mp * syms;
                    work_bytes = 2u * (uint64_t)st->mp * d2;
                } else {
                    flops = 2.0 * 2.0 * 0.5 * st->npts * lg_n * syms;
                    work_bytes = (uint64_t)st->npts * d2;
                }
            } else {
                flops = 2.0 * (double)d0 * (double)d1 * (double)d2;
            }
            break;
        }
        case KVS_DEC:
            st->batch = d0;
            st->n = d1;
            st->kd = d2;
            st->in_bytes = st->out_bytes = (uint64_t)d0 * d1;
            st->res_count = d0;
            flops = 2.0 * (double)d0 * (double)d1 * (double)(d1 - d2);
            break;
        case KVS_RLNC:
            st->batch = d0;
            st->rk = d1;
            st->len = d2;
            st->in_bytes = st->out_bytes = (uint64_t)d0 * d1 * d2;
            st->aux_bytes = (uint64_t)d0 * d1 * d1;
            st->res_count = d0;
            flops = (double)d0 * (2.0 * (double)d1 * d1 * d1 +
                                  2.0 * (double)d1 * d1 * (double)d2);
            break;
        }
        const double mem = 2.0 * (double)(st->in_bytes + st->aux_bytes +
                                          st->out_bytes) +
                           (double)st->out_bytes + (double)work_bytes;
        if (mem > (double)KVS_MAX_MEM_BYTES) {
            return kvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                            "working set above the 6 GiB cap");
        }
        for (int s = 0; s < 2; s++) {
            st->in[s] = new_kvs_shared(st->in_bytes);
            st->out[s] = new_kvs_shared(st->out_bytes);
            if (st->aux_bytes > 0u) st->aux[s] = new_kvs_shared(st->aux_bytes);
            if (st->res_count > 0u) {
                st->res[s] = (int32_t *)calloc(st->res_count, 4u);
            }
            if (st->in[s] == nil || st->out[s] == nil ||
                (st->aux_bytes > 0u && st->aux[s] == nil) ||
                (st->res_count > 0u && st->res[s] == NULL)) {
                return kvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "out of memory");
            }
        }
        st->ref = (uint8_t *)malloc((size_t)st->out_bytes);
        if (st->res_count > 0u) {
            st->ref_res = (int32_t *)malloc((size_t)st->res_count * 4u);
        }
        if (st->ref == NULL || (st->res_count > 0u && st->ref_res == NULL)) {
            return kvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                            "out of memory");
        }
        uint64_t rs = 153001ull + (uint64_t)which * 7919ull;
        uint8_t *in0 = (uint8_t *)st->in[VS_OURS].contents;

        // Base workspaces, inputs, and references.
        int ref_ok = 1;
        if (which == KVS_ENC || which == KVS_REC) {
            const uint32_t k = st->k, m = st->m;
            const uint64_t L = st->len;
            fill_rand(in0, (uint64_t)k * L, rs);
            uint8_t *cm = (uint8_t *)malloc((size_t)k * m);
            st->coef = (uint8_t *)malloc((size_t)k * m);
            st->nib = (uint8_t *)malloc((size_t)k * m * 32u);
            uint8_t *full = NULL;
            if (cm == NULL || st->coef == NULL || st->nib == NULL) {
                free(cm);
                return kvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "out of memory");
            }
            cauchy(k, m, cm);
            if (which == KVS_ENC) {
                memcpy(st->coef, cm, (size_t)k * m);
                nib_tables(k * m, st->coef, st->nib);
                for (uint32_t j = 0u; j < k; j++) st->mm_in[j] = in0 + (size_t)j * L;
                for (uint32_t i = 0u; i < m; i++) st->mm_out[i] = st->ref + (size_t)i * L;
                run_mm_base(st, m, k, L);
                ref_ok = mm_sample_ok(m, k, st->coef, st->mm_in, st->ref, L, rs);
            } else {
                // Parity of the stripe, then m erasures; rebuilding them
                // takes the first k surviving shards.
                nib_tables(k * m, cm, st->nib);
                memcpy(st->coef, cm, (size_t)k * m);
                for (uint32_t j = 0u; j < k; j++) st->mm_in[j] = in0 + (size_t)j * L;
                for (uint32_t i = 0u; i < m; i++) {
                    st->mm_out[i] = in0 + (size_t)(k + i) * L;
                }
                run_mm_base(st, m, k, L);
                ref_ok = mm_sample_ok(m, k, cm, st->mm_in, in0 + (size_t)k * L, L, rs);
                pick_distinct(k + m, m, st->erased, &rs);
                uint8_t used[256] = {0};
                for (uint32_t q = 0u; q < m; q++) used[st->erased[q]] = 1u;
                uint32_t c = 0u;
                for (uint32_t i = 0u; i < k + m && c < k; i++) {
                    if (!used[i]) st->src[c++] = i;
                }
                full = (uint8_t *)malloc((size_t)(k + m) * k);
                uint8_t *gs = (uint8_t *)malloc((size_t)k * k);
                uint8_t *gi = (uint8_t *)malloc((size_t)k * k);
                uint8_t *aug = (uint8_t *)malloc((size_t)2u * k * k);
                if (full == NULL || gs == NULL || gi == NULL || aug == NULL) {
                    free(cm);
                    free(full);
                    free(gs);
                    free(gi);
                    free(aug);
                    return kvs_fail(st, BM_ERR_MEMORY, message, message_size,
                                    nm, "out of memory");
                }
                memset(full, 0, (size_t)(k + m) * k);
                for (uint32_t i = 0u; i < k; i++) full[(size_t)i * k + i] = 1u;
                memcpy(full + (size_t)k * k, cm, (size_t)k * m);
                for (uint32_t j = 0u; j < k; j++) {
                    memcpy(gs + (size_t)j * k, full + (size_t)st->src[j] * k, k);
                }
                ref_ok &= g8_invert(k, gs, gi, aug) == k;
                for (uint32_t q = 0u; q < m; q++) {
                    const uint8_t *row = full + (size_t)st->erased[q] * k;
                    for (uint32_t j = 0u; j < k; j++) {
                        uint8_t acc = 0u;
                        for (uint32_t t = 0u; t < k; t++) {
                            acc ^= g8_mul[row[t]][gi[(size_t)t * k + j]];
                        }
                        st->coef[(size_t)q * k + j] = acc;
                    }
                }
                nib_tables(k * m, st->coef, st->nib);
                for (uint32_t q = 0u; q < m; q++) {
                    memcpy(st->ref + (size_t)q * L,
                           in0 + (size_t)st->erased[q] * L, (size_t)L);
                    memset(in0 + (size_t)st->erased[q] * L, 0xC3, (size_t)L);
                }
                free(gs);
                free(gi);
                free(aug);
            }
            free(cm);
            memcpy(st->in[VS_BASE].contents, in0, (size_t)st->in_bytes);
            // MPSGraph reads every stripe row; erased and unused rows get
            // zero weight.
            const uint32_t R = which == KVS_ENC ? k : k + m;
            uint8_t *gw = (uint8_t *)calloc((size_t)m * R, 1u);
            if (gw != NULL) {
                for (uint32_t i = 0u; i < m; i++) {
                    for (uint32_t j = 0u; j < k; j++) {
                        const uint32_t col = which == KVS_ENC ? j : st->src[j];
                        gw[(size_t)i * R + col] = st->coef[(size_t)i * k + j];
                    }
                }
                const double gmem = mem + 3.0 * (double)KVS_BITS_CHUNK_BYTES;
                if (gmem <= (double)KVS_MAX_MEM_BYTES) {
                    st->graph = make_bits_graph(gw, R, m, L, st->in[VS_BASE],
                                                st->out[VS_BASE]);
                }
                free(gw);
            }
            free(full);
        } else if (which == KVS_FENC || which == KVS_FREC) {
            const uint32_t k = st->k, m = st->m, mp = st->mp, n = st->npts;
            const uint64_t L = st->len;
            const uint32_t rows = which == KVS_FENC ? 2u * mp : n;
            st->rows = (uint16_t **)malloc((size_t)rows * sizeof(uint16_t *));
            st->work = (uint8_t *)malloc((size_t)(which == KVS_FENC ? mp : n) * L);
            st->work2 = which == KVS_FENC ? (uint8_t *)malloc((size_t)mp * L) : NULL;
            st->ind = (uint32_t *)malloc((size_t)n * 4u);
            st->lw = (uint32_t *)malloc((size_t)n * 4u);
            st->logw = (uint32_t *)malloc((size_t)n * 4u);
            st->ferased = (uint32_t *)malloc((size_t)m * 4u);
            if (st->rows == NULL || st->work == NULL ||
                (which == KVS_FENC && st->work2 == NULL) || st->ind == NULL ||
                st->lw == NULL || st->logw == NULL || st->ferased == NULL) {
                return kvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "out of memory");
            }
            for (uint32_t r = 0u; r < rows; r++) {
                uint8_t *base = which == KVS_FENC && r >= mp
                                    ? st->work2 + (size_t)(r - mp) * L
                                    : st->work + (size_t)r * L;
                st->rows[r] = (uint16_t *)(void *)base;
            }
            for (uint32_t p = 0u; p < n; p++) st->logw[p] = c16_log[p];
            st->logw[0] = 0u;
            fwht_mod(st->logw, n);
            fill_rand(in0, (uint64_t)k * L, rs);
            uint8_t *par = which == KVS_FENC ? st->ref : in0 + (size_t)k * L;
            fenc_job fj = {st, in0, par};
            kvs_par(L / 2u, KVS_FFT_BLOCK, fenc_part, &fj);
            ref_ok = fft_sample_ok(st, in0, par);
            if (which == KVS_FREC) {
                st->ne = m;
                pick_distinct(k + m, m, st->ferased, &rs);
                for (uint32_t q = 0u; q < m; q++) {
                    memcpy(st->ref + (size_t)q * L,
                           in0 + (size_t)st->ferased[q] * L, (size_t)L);
                    memset(in0 + (size_t)st->ferased[q] * L, 0xC3, (size_t)L);
                }
            }
            memcpy(st->in[VS_BASE].contents, in0, (size_t)st->in_bytes);
        } else if (which == KVS_DEC) {
            const uint32_t n = st->n, kd = st->kd, t = (n - kd) / 2u;
            uint8_t msg[255];
            for (uint64_t b = 0u; b < st->batch; b++) {
                for (uint32_t i = 0u; i < kd; i++) msg[i] = (uint8_t)rng_next(&rs);
                uint8_t *cw = st->ref + b * n;
                if (bm_coding_rs_codeword_u8(n, kd, msg, cw) != BM_OK) ref_ok = 0;
                memcpy(in0 + b * n, cw, n);
                uint32_t pos[128];
                pick_distinct(n, t, pos, &rs);
                for (uint32_t q = 0u; q < t; q++) {
                    in0[b * n + pos[q]] ^= (uint8_t)(rng_next(&rs) % 255u + 1u);
                }
                st->ref_res[b] = (int32_t)t;
            }
            // The codeword helper's output must be a codeword here as well.
            uint8_t S[255];
            for (uint64_t b = 0u; b < st->batch && b < 64u; b++) {
                if (dec_syndromes(n, n - kd, st->ref + b * n, S)) ref_ok = 0;
            }
            memcpy(st->in[VS_BASE].contents, in0, (size_t)st->in_bytes);
        } else {
            const uint32_t k = st->rk;
            const uint64_t L = st->len, B = st->batch;
            uint8_t *a0 = (uint8_t *)st->aux[VS_OURS].contents;
            uint8_t *inv = (uint8_t *)malloc((size_t)k * k);
            uint8_t *aug = (uint8_t *)malloc((size_t)2u * k * k);
            st->part_aug = (uint8_t *)malloc((size_t)KVS_PARTS * 2u * k * k);
            st->part_inv = (uint8_t *)malloc((size_t)KVS_PARTS * k * k);
            st->part_nib = (uint8_t *)malloc((size_t)KVS_PARTS * k * k * 32u);
            st->coef = (uint8_t *)malloc((size_t)k * k);
            st->nib = (uint8_t *)malloc((size_t)k * k * 32u);
            if (inv == NULL || aug == NULL || st->part_aug == NULL ||
                st->part_inv == NULL || st->part_nib == NULL ||
                st->coef == NULL || st->nib == NULL) {
                free(inv);
                free(aug);
                return kvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "out of memory");
            }
            fill_rand(st->ref, B * k * L, rs);
            for (uint64_t b = 0u; b < B; b++) {
                uint8_t *a = a0 + b * k * k;
                do {
                    for (uint32_t i = 0u; i < k * k; i++) a[i] = (uint8_t)rng_next(&rs);
                } while (g8_invert(k, a, inv, aug) != k);
                st->ref_res[b] = (int32_t)k;
            }
            // Y_b = A_b X_b, block by block.
            for (uint64_t b = 0u; b < B; b++) {
                memcpy(st->coef, a0 + b * k * k, (size_t)k * k);
                nib_tables(k * k, st->coef, st->nib);
                for (uint32_t j = 0u; j < k; j++) {
                    st->mm_in[j] = st->ref + (b * k + j) * L;
                    st->mm_out[j] = in0 + (b * k + j) * L;
                }
                if (L >= 65536u) {
                    run_mm_base(st, k, k, L);
                } else {
                    mm_job mj = {k, k, st->coef, st->nib, st->mm_in, st->mm_out};
                    mm_range(&mj, 0u, L);
                }
                if (b < 4u) {
                    ref_ok &= mm_sample_ok(k, k, st->coef, st->mm_in,
                                           in0 + b * k * L, L, rs + b);
                }
            }
            free(inv);
            free(aug);
            memcpy(st->in[VS_BASE].contents, in0, (size_t)st->in_bytes);
            memcpy(st->aux[VS_BASE].contents, a0, (size_t)st->aux_bytes);
        }
        if (!ref_ok) {
            return kvs_fail(st, BM_ERR_GPU, message, message_size, nm,
                            "reference failed its own spot check");
        }

        status = bm_gpu_coding_create((__bridge void *)g_kvs_dev,
                                      (__bridge void *)g_kvs_queue,
                                      BM_CODING_HETERO, &st->ctx, message,
                                      message_size);
        if (status != BM_OK) {
            kvs_release(st);
            return status;
        }

        // Ours once on fresh outputs, then its check.
        zero_side_output(st, VS_OURS);
        status = run_ours_once(st);
        if (status != BM_OK) {
            char why[64];
            snprintf(why, sizeof why, "ours failed (%s)", bm_status_str(status));
            return kvs_fail(st, status, message, message_size, nm, why);
        }
        if (st->corrupt == VS_OURS) corrupt_side(st, VS_OURS);
        pair->check_pass[VS_OURS] = verify_side(st, VS_OURS, pair->check[VS_OURS],
                                                sizeof pair->check[VS_OURS]);

        // Base candidates: each checked, then timed if it passed.
        kvs_cand cands[5] = {KC_GCD, KC_MPSG_EX_L1, KC_MPSG_EX_L0, KC_MPSG_L1,
                             KC_MPSG_L0};
        const int ncand = st->graph != nil ? 5 : 1;
        int best = -1, best_gpu = -1;
        double best_shown = INFINITY, best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncand; ci++) {
            zero_side_output(st, VS_BASE);
            const bm_status rs_st = run_base(st, cands[ci], 0);
            char ctxt[sizeof pair->check[0]] = "";
            const int cpass = rs_st == BM_OK &&
                              verify_side(st, VS_BASE, ctxt, sizeof ctxt);
            double ns = INFINITY;
            if (cpass && trial_base(st, cands[ci], 0, &ns) != BM_OK) {
                ns = INFINITY;
            }
            const double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                const int nw = snprintf(pair->trials + used,
                                        sizeof pair->trials - used, "%s%s=%.4g",
                                        ci == 0 ? "" : " ",
                                        cand_name(cands[ci], which), ns);
                if (nw > 0) {
                    const size_t rem = sizeof pair->trials - used;
                    used += (size_t)nw < rem ? (size_t)nw : rem;
                }
            }
            if (sh < best_shown) {
                best_shown = sh;
                best = ci;
            }
            if (cands[ci] != KC_GCD && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu = ci;
            }
        }
        if (best < 0) {
            char why[sizeof pair->trials + 32];
            snprintf(why, sizeof why, "no baseline passed its check (%s)",
                     pair->trials);
            return kvs_fail(st, BM_ERR_GPU, message, message_size, nm, why);
        }
        if (best_gpu >= 0) {
            double ev_ns = INFINITY;
            if (trial_base(st, cands[best_gpu], 1, &ev_ns) == BM_OK &&
                isfinite(ev_ns)) {
                if (used < sizeof pair->trials) {
                    snprintf(pair->trials + used, sizeof pair->trials - used,
                             " %s.ev=%.4g", cand_name(cands[best_gpu], which),
                             ev_ns);
                }
                if (shown_4g(ev_ns) < best_shown) {
                    best_shown = shown_4g(ev_ns);
                    best = best_gpu;
                    st->base_event = 1;
                }
            }
        }
        st->base_cand = cands[best];
        if (st->base_cand == KC_GCD) st->base_event = 0;
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 cand_name(st->base_cand, which), st->base_event ? ".ev" : "");

        // The winner once more on fresh outputs, then its check.
        zero_side_output(st, VS_BASE);
        status = run_base(st, st->base_cand, st->base_event);
        if (status != BM_OK) {
            return kvs_fail(st, status, message, message_size, nm,
                            "winning base failed");
        }
        if (st->corrupt == VS_BASE) corrupt_side(st, VS_BASE);
        pair->check_pass[VS_BASE] = verify_side(st, VS_BASE, pair->check[VS_BASE],
                                                sizeof pair->check[VS_BASE]);

        // Settle the split calibration outside the timed blocks.
        if (pair->check_pass[VS_OURS]) {
            for (int w = 0; w < KVS_SETTLE_CALLS; w++) (void)run_ours_once(st);
        }

        pair->state = st;
        pair->sample = kvs_sample;
        pair->release = kvs_release;
        pair->bytes = (double)(st->in_bytes + st->aux_bytes + st->out_bytes);
        pair->flops = flops;
        pair->calls = 1u;
        return BM_OK;
    }
}
