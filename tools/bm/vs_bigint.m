// SPDX-License-Identifier: Apache-2.0
//
// bm vs head-to-head cases for the arbitrary-precision BigInt engine:
//   1. gpu.bigint.ntt_mul.u32       (3-prime CRT Four-Step Metal NTT vs fastest
//                                    of Accelerate vDSP_fft_zripD balanced-digit
//                                    FP64 FFT and zero-malloc 10-core GCD NTT)
//   2. gpu.bigint.divrem.u32        (single-CB Metal Newton-Raphson division vs
//                                    fastest of zero-malloc 10-core GCD Newton
//                                    with vDSP_fft_zripD or 3-prime NTT)
//   3. bigint.hetero.modexp512.u32  (HETERO Metal + 10-core CPU vs zero-malloc
//                                    10-core GCD 64-bit CIOS Montgomery)
//   4. bigint.hetero.modexp2048.u32 (HETERO Metal + 10-core CPU vs zero-malloc
//                                    10-core GCD 64-bit CIOS Montgomery)
//   5. bigint.hetero.batch_gcd.u32  (HETERO Metal + 10-core CPU vs zero-malloc
//                                    10-core GCD binary-matrix Stein/Lehmer)
//   6. bigint.hetero.miller_rabin.u32 (HETERO Metal 3-stage compacted + 10-core
//                                      CPU vs zero-malloc 10-core GCD wheel+MR)
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/bigint.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define BVS_THREADS 10u
#define BVS_TRIAL_SAMPLES 3
#define BVS_TRIAL_WARM_NS 15000000ull
#define BVS_MAX_RAM_BYTES (6ull << 30)
#define BVS_SEED 0xB161A71540000154ull

typedef enum bvs_kind {
    BK_MUL = 0,
    BK_DIVREM,
    BK_MODEXP512,
    BK_MODEXP2048,
    BK_GCD,
    BK_PRIME
} bvs_kind;

static id<MTLDevice> g_bvs_dev;
static id<MTLCommandQueue> g_bvs_q;

static bm_status bvs_open_metal(char *msg, size_t msz)
{
    if (g_bvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(msg, msz, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (q == nil) {
        snprintf(msg, msz, "Metal refused command queue");
        return BM_ERR_METAL;
    }
    g_bvs_dev = dev;
    g_bvs_q = q;
    return BM_OK;
}

static inline uint64_t bvs_sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static void bvs_fill_rand(uint32_t *p, size_t n, uint64_t *rng)
{
    for (size_t i = 0u; i < n; i++) p[i] = (uint32_t)bvs_sm64(rng);
}

static int bvs_cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static inline uint32_t bvs_next_pow2(uint32_t x)
{
    uint32_t n = 1u;
    while (n < x) n <<= 1;
    return n;
}

static inline uint32_t bvs_log2(uint32_t x)
{
    uint32_t k = 0u;
    while ((1u << k) < x) k++;
    return k;
}

static void *bvs_alloc64(size_t bytes)
{
    void *p = NULL;
    size_t n = bytes > 64u ? ((bytes + 63u) & ~(size_t)63u) : 64u;
    if (posix_memalign(&p, 64u, n) != 0) return NULL;
    memset(p, 0, n);
    return p;
}

// ---------------------------------------------------------------------------
// Baseline 1: Apple Accelerate vDSP_fft_zripD Balanced-Digit Exact FP64 Mul
// (Preallocated FFTSetupD and split-complex buffers; zero malloc in timed loop)
// ---------------------------------------------------------------------------

typedef struct bvs_vdsp_mul {
    uint32_t max_limbs; // max operand limb count
    uint32_t digit_bits; // 16 for <=65536 limbs, 8 for >65536 limbs
    uint32_t max_log2n;
    FFTSetupD setup;
    double *ar, *ai, *br, *bi; // each max_n / 2 doubles
} bvs_vdsp_mul;

static int bvs_vdsp_init(bvs_vdsp_mul *V, uint32_t max_out_limbs)
{
    memset(V, 0, sizeof *V);
    // Use 16-bit balanced digits up to 131072 output limbs (65536 x 65536:
    // D = 131072, max conv <= 2^47 << 2^53), 8-bit balanced digits above
    // (up to 4M output limbs: D = 8M, max conv <= 2^37 << 2^53 -> 16 guard bits)
    V->digit_bits = (max_out_limbs <= 131072u) ? 16u : 8u;
    const uint32_t dpl = 32u / V->digit_bits;
    const uint32_t max_digits = max_out_limbs * dpl + 4u;
    const uint32_t max_n = bvs_next_pow2(max_digits);
    V->max_log2n = bvs_log2(max_n);
    V->max_limbs = max_out_limbs;
    V->setup = vDSP_create_fftsetupD(V->max_log2n, kFFTRadix2);
    const size_t half = (size_t)(max_n >> 1);
    V->ar = (double *)bvs_alloc64(half * sizeof(double));
    V->ai = (double *)bvs_alloc64(half * sizeof(double));
    V->br = (double *)bvs_alloc64(half * sizeof(double));
    V->bi = (double *)bvs_alloc64(half * sizeof(double));
    if (!V->setup || !V->ar || !V->ai || !V->br || !V->bi) {
        if (V->setup) vDSP_destroy_fftsetupD(V->setup);
        free(V->ar);
        free(V->ai);
        free(V->br);
        free(V->bi);
        memset(V, 0, sizeof *V);
        return 0;
    }
    return 1;
}

static void bvs_vdsp_free(bvs_vdsp_mul *V)
{
    if (V->setup) vDSP_destroy_fftsetupD(V->setup);
    free(V->ar);
    free(V->ai);
    free(V->br);
    free(V->bi);
    memset(V, 0, sizeof *V);
}

static void bvs_unpack_balanced(const uint32_t *src, uint32_t n_limbs,
                                uint32_t digit_bits, double *re, double *im,
                                uint32_t half_n)
{
    const uint32_t dpl = 32u / digit_bits;
    const int64_t base = (int64_t)1 << digit_bits;
    const int64_t half = base >> 1;
    const uint32_t mask = (uint32_t)(base - 1);
    memset(re, 0, (size_t)half_n * sizeof(double));
    memset(im, 0, (size_t)half_n * sizeof(double));
    int64_t carry = 0;
    uint32_t di = 0u;
    for (uint32_t i = 0u; i < n_limbs; i++) {
        uint32_t w = src[i];
        for (uint32_t k = 0u; k < dpl; k++) {
            int64_t v = (int64_t)((w >> (k * digit_bits)) & mask) + carry;
            if (v >= half) {
                v -= base;
                carry = 1;
            } else {
                carry = 0;
            }
            if ((di & 1u) == 0u) re[di >> 1] = (double)v;
            else im[di >> 1] = (double)v;
            di++;
        }
    }
    if (carry != 0) {
        if ((di & 1u) == 0u) re[di >> 1] = (double)carry;
        else im[di >> 1] = (double)carry;
    }
}

static void bvs_vdsp_mul_run(bvs_vdsp_mul *V, const uint32_t *a, uint32_t n_a,
                             const uint32_t *b, uint32_t n_b, uint32_t *out)
{
    const uint32_t n_out = n_a + n_b;
    if (n_a <= 32u || n_b <= 32u) {
        memset(out, 0, (size_t)n_out * 4u);
        for (uint32_t i = 0u; i < n_a; i++) {
            uint64_t c = 0ull, ai = a[i];
            for (uint32_t j = 0u; j < n_b; j++) {
                c += ai * (uint64_t)b[j] + (uint64_t)out[i + j];
                out[i + j] = (uint32_t)c;
                c >>= 32;
            }
            uint32_t k = i + n_b;
            while (c != 0ull && k < n_out) {
                c += out[k];
                out[k++] = (uint32_t)c;
                c >>= 32;
            }
        }
        return;
    }
    const uint32_t B = V->digit_bits;
    const uint32_t dpl = 32u / B;
    const uint32_t need_d = n_out * dpl + 2u;
    const uint32_t N = bvs_next_pow2(need_d);
    const uint32_t lg = bvs_log2(N);
    const uint32_t half = N >> 1;

    bvs_unpack_balanced(a, n_a, B, V->ar, V->ai, half);
    bvs_unpack_balanced(b, n_b, B, V->br, V->bi, half);

    DSPDoubleSplitComplex A = {V->ar, V->ai};
    DSPDoubleSplitComplex Bm = {V->br, V->bi};
    vDSP_fft_zripD(V->setup, &A, 1, lg, kFFTDirection_Forward);
    vDSP_fft_zripD(V->setup, &Bm, 1, lg, kFFTDirection_Forward);

    // Pointwise real-FFT spectrum product: DC in [0].r, Nyquist in [0].i
    const double dc = A.realp[0] * Bm.realp[0];
    const double nyq = A.imagp[0] * Bm.imagp[0];
    DSPDoubleSplitComplex A1 = {V->ar + 1, V->ai + 1};
    DSPDoubleSplitComplex B1 = {V->br + 1, V->bi + 1};
    vDSP_zvmulD(&A1, 1, &B1, 1, &A1, 1, (vDSP_Length)(half - 1u), 1);
    A.realp[0] = dc;
    A.imagp[0] = nyq;

    vDSP_fft_zripD(V->setup, &A, 1, lg, kFFTDirection_Inverse);

    // Scale = 1 / (4 * N) and exact signed carry propagation into base-2^32
    const double inv = 1.0 / (4.0 * (double)N);
    const int64_t base = (int64_t)1 << B;
    const uint32_t mask = (uint32_t)(base - 1);
    int64_t carry = 0;
    uint32_t di = 0u;
    for (uint32_t i = 0u; i < n_out; i++) {
        uint32_t word = 0u;
        for (uint32_t k = 0u; k < dpl; k++) {
            const double val =
                ((di & 1u) == 0u ? V->ar[di >> 1] : V->ai[di >> 1]) * inv;
            const int64_t s = llround(val) + carry;
            const uint32_t d = (uint32_t)s & mask;
            carry = (s - (int64_t)d) / base;
            word |= d << (k * B);
            di++;
        }
        out[i] = word;
    }
}

// ---------------------------------------------------------------------------
// Baseline 2: Zero-Malloc 10-Core GCD 3-Prime CRT NTT (Independent of lib)
// ---------------------------------------------------------------------------

static const uint32_t kBvsP[3] = {2013265921u, 1811939329u, 2113929217u};
static const uint32_t kBvsG[3] = {31u, 13u, 5u};

static uint32_t bvs_pow_mod(uint32_t a, uint64_t e, uint32_t p)
{
    uint64_t r = 1ull, b = a % p;
    while (e > 0ull) {
        if ((e & 1ull) != 0ull) r = (r * b) % p;
        b = (b * b) % p;
        e >>= 1;
    }
    return (uint32_t)r;
}

typedef struct bvs_gcd_ntt {
    uint32_t max_n;
    uint32_t *z[3];
    uint32_t *wa;
    uint32_t *wb;
    uint32_t *tw_f[3];
    uint32_t *tw_i[3];
} bvs_gcd_ntt;

static void bvs_gcd_ntt_free(bvs_gcd_ntt *G)
{
    free(G->wa);
    free(G->wb);
    for (int p = 0; p < 3; p++) {
        free(G->z[p]);
        free(G->tw_f[p]);
        free(G->tw_i[p]);
    }
    memset(G, 0, sizeof *G);
}

static int bvs_gcd_ntt_init(bvs_gcd_ntt *G, uint32_t max_out_limbs)
{
    memset(G, 0, sizeof *G);
    const uint32_t N = bvs_next_pow2(max_out_limbs);
    G->max_n = N;
    G->wa = (uint32_t *)bvs_alloc64((size_t)N * 4u);
    G->wb = (uint32_t *)bvs_alloc64((size_t)N * 4u);
    if (!G->wa || !G->wb) {
        bvs_gcd_ntt_free(G);
        return 0;
    }
    for (int p = 0; p < 3; p++) {
        G->z[p] = (uint32_t *)bvs_alloc64((size_t)N * 4u);
        G->tw_f[p] = (uint32_t *)bvs_alloc64((size_t)N * 4u);
        G->tw_i[p] = (uint32_t *)bvs_alloc64((size_t)N * 4u);
        if (!G->z[p] || !G->tw_f[p] || !G->tw_i[p]) {
            bvs_gcd_ntt_free(G);
            return 0;
        }
        const uint32_t mod = kBvsP[p];
        for (uint32_t len = 2u; len <= N; len <<= 1) {
            const uint32_t h = len >> 1;
            const uint32_t wf = bvs_pow_mod(kBvsG[p], (mod - 1u) / len, mod);
            const uint32_t wi = bvs_pow_mod(wf, mod - 2u, mod);
            uint32_t cf = 1u, ci = 1u;
            for (uint32_t j = 0u; j < h; j++) {
                G->tw_f[p][h + j] = cf;
                G->tw_i[p][h + j] = ci;
                cf = (uint32_t)(((uint64_t)cf * wf) % mod);
                ci = (uint32_t)(((uint64_t)ci * wi) % mod);
            }
        }
    }
    return 1;
}

static void bvs_ntt_dif_gcd(uint32_t *x, uint32_t N, const uint32_t *tw,
                            uint32_t p)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint32_t len = N; len >= 2u; len >>= 1) {
        const uint32_t h = len >> 1;
        const uint32_t nblk = N / len;
        if (N >= 16384u && nblk >= BVS_THREADS) {
            dispatch_apply(BVS_THREADS, dq, ^(size_t t) {
                const uint32_t b0 = (uint32_t)((t * nblk) / BVS_THREADS);
                const uint32_t b1 = (uint32_t)(((t + 1u) * nblk) / BVS_THREADS);
                for (uint32_t b = b0; b < b1; b++) {
                    uint32_t *xb = x + (size_t)b * len;
                    for (uint32_t j = 0u; j < h; j++) {
                        uint32_t u = xb[j], v = xb[j + h];
                        uint32_t s = u + v;
                        if (s >= p) s -= p;
                        uint32_t d = u >= v ? (u - v) : (u + p - v);
                        xb[j] = s;
                        xb[j + h] =
                            (uint32_t)(((uint64_t)d * tw[h + j]) % p);
                    }
                }
            });
        } else if (N >= 16384u && h >= 4096u) {
            dispatch_apply(BVS_THREADS, dq, ^(size_t t) {
                const uint32_t j0 = (uint32_t)((t * h) / BVS_THREADS);
                const uint32_t j1 = (uint32_t)(((t + 1u) * h) / BVS_THREADS);
                for (uint32_t b = 0u; b < nblk; b++) {
                    uint32_t *xb = x + (size_t)b * len;
                    for (uint32_t j = j0; j < j1; j++) {
                        uint32_t u = xb[j], v = xb[j + h];
                        uint32_t s = u + v;
                        if (s >= p) s -= p;
                        uint32_t d = u >= v ? (u - v) : (u + p - v);
                        xb[j] = s;
                        xb[j + h] =
                            (uint32_t)(((uint64_t)d * tw[h + j]) % p);
                    }
                }
            });
        } else {
            for (uint32_t b = 0u; b < nblk; b++) {
                uint32_t *xb = x + (size_t)b * len;
                for (uint32_t j = 0u; j < h; j++) {
                    uint32_t u = xb[j], v = xb[j + h];
                    uint32_t s = u + v;
                    if (s >= p) s -= p;
                    uint32_t d = u >= v ? (u - v) : (u + p - v);
                    xb[j] = s;
                    xb[j + h] = (uint32_t)(((uint64_t)d * tw[h + j]) % p);
                }
            }
        }
    }
}

static void bvs_ntt_dit_gcd(uint32_t *x, uint32_t N, const uint32_t *tw,
                            uint32_t p)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint32_t len = 2u; len <= N; len <<= 1) {
        const uint32_t h = len >> 1;
        const uint32_t nblk = N / len;
        if (N >= 16384u && nblk >= BVS_THREADS) {
            dispatch_apply(BVS_THREADS, dq, ^(size_t t) {
                const uint32_t b0 = (uint32_t)((t * nblk) / BVS_THREADS);
                const uint32_t b1 = (uint32_t)(((t + 1u) * nblk) / BVS_THREADS);
                for (uint32_t b = b0; b < b1; b++) {
                    uint32_t *xb = x + (size_t)b * len;
                    for (uint32_t j = 0u; j < h; j++) {
                        uint32_t u = xb[j];
                        uint32_t v =
                            (uint32_t)(((uint64_t)xb[j + h] * tw[h + j]) % p);
                        uint32_t s = u + v;
                        if (s >= p) s -= p;
                        uint32_t d = u >= v ? (u - v) : (u + p - v);
                        xb[j] = s;
                        xb[j + h] = d;
                    }
                }
            });
        } else if (N >= 16384u && h >= 4096u) {
            dispatch_apply(BVS_THREADS, dq, ^(size_t t) {
                const uint32_t j0 = (uint32_t)((t * h) / BVS_THREADS);
                const uint32_t j1 = (uint32_t)(((t + 1u) * h) / BVS_THREADS);
                for (uint32_t b = 0u; b < nblk; b++) {
                    uint32_t *xb = x + (size_t)b * len;
                    for (uint32_t j = j0; j < j1; j++) {
                        uint32_t u = xb[j];
                        uint32_t v =
                            (uint32_t)(((uint64_t)xb[j + h] * tw[h + j]) % p);
                        uint32_t s = u + v;
                        if (s >= p) s -= p;
                        uint32_t d = u >= v ? (u - v) : (u + p - v);
                        xb[j] = s;
                        xb[j + h] = d;
                    }
                }
            });
        } else {
            for (uint32_t b = 0u; b < nblk; b++) {
                uint32_t *xb = x + (size_t)b * len;
                for (uint32_t j = 0u; j < h; j++) {
                    uint32_t u = xb[j];
                    uint32_t v =
                        (uint32_t)(((uint64_t)xb[j + h] * tw[h + j]) % p);
                    uint32_t s = u + v;
                    if (s >= p) s -= p;
                    uint32_t d = u >= v ? (u - v) : (u + p - v);
                    xb[j] = s;
                    xb[j + h] = d;
                }
            }
        }
    }
    const uint32_t inv_n = bvs_pow_mod(N, p - 2u, p);
    for (uint32_t i = 0u; i < N; i++) {
        x[i] = (uint32_t)(((uint64_t)x[i] * inv_n) % p);
    }
}

static void bvs_gcd_ntt_mul_run(bvs_gcd_ntt *G, const uint32_t *a, uint32_t n_a,
                                const uint32_t *b, uint32_t n_b, uint32_t *out)
{
    const uint32_t n_out = n_a + n_b;
    if (n_a <= 32u || n_b <= 32u) {
        memset(out, 0, (size_t)n_out * 4u);
        for (uint32_t i = 0u; i < n_a; i++) {
            uint64_t c = 0ull, ai = a[i];
            for (uint32_t j = 0u; j < n_b; j++) {
                c += ai * (uint64_t)b[j] + (uint64_t)out[i + j];
                out[i + j] = (uint32_t)c;
                c >>= 32;
            }
            uint32_t k = i + n_b;
            while (c != 0ull && k < n_out) {
                c += out[k];
                out[k++] = (uint32_t)c;
                c >>= 32;
            }
        }
        return;
    }
    const uint32_t N = bvs_next_pow2(n_out);
    for (int pi = 0; pi < 3; pi++) {
        const uint32_t p = kBvsP[pi];
        for (uint32_t i = 0u; i < n_a; i++) G->wa[i] = a[i] % p;
        memset(G->wa + n_a, 0, (size_t)(N - n_a) * 4u);
        for (uint32_t i = 0u; i < n_b; i++) G->wb[i] = b[i] % p;
        memset(G->wb + n_b, 0, (size_t)(N - n_b) * 4u);
        bvs_ntt_dif_gcd(G->wa, N, G->tw_f[pi], p);
        bvs_ntt_dif_gcd(G->wb, N, G->tw_f[pi], p);
        uint32_t *zp = G->z[pi];
        for (uint32_t i = 0u; i < N; i++) {
            zp[i] = (uint32_t)(((uint64_t)G->wa[i] * G->wb[i]) % p);
        }
        bvs_ntt_dit_gcd(zp, N, G->tw_i[pi], p);
    }
    // Exact Garner CRT + carry propagation
    uint64_t carry = 0ull;
    const uint64_t p01_lo = 0xe4000001ull, p01_hi = 0x32a00000ull;
    for (uint32_t k = 0u; k < n_out; k++) {
        const uint32_t r0 = G->z[0][k], r1 = G->z[1][k], r2 = G->z[2][k];
        const uint32_t x0m1 = r0 >= kBvsP[1] ? (r0 - kBvsP[1]) : r0;
        const uint32_t d1 = r1 >= x0m1 ? (r1 - x0m1) : (r1 + kBvsP[1] - x0m1);
        const uint32_t x1 = (uint32_t)(((uint64_t)d1 * 1811939320ull) % kBvsP[1]);
        const uint64_t t01 = (uint64_t)r0 + (uint64_t)x1 * kBvsP[0];
        const uint32_t t01m2 = (uint32_t)(t01 % kBvsP[2]);
        const uint32_t d2 =
            r2 >= t01m2 ? (r2 - t01m2) : (r2 + kBvsP[2] - t01m2);
        const uint32_t x2 = (uint32_t)(((uint64_t)d2 * 147ull) % kBvsP[2]);
        const uint64_t lo = (uint64_t)x2 * p01_lo + (uint32_t)t01;
        const uint64_t mid =
            (uint64_t)x2 * p01_hi + (t01 >> 32) + (lo >> 32);
        const uint64_t s0 = (uint64_t)(uint32_t)lo + (uint32_t)carry;
        out[k] = (uint32_t)s0;
        carry = (s0 >> 32) + (carry >> 32) + (uint32_t)mid +
                ((mid >> 32) << 32);
    }
}

// ---------------------------------------------------------------------------
// Baseline 3: Zero-Malloc Newton-Raphson Division (backed by vDSP or GCD NTT)
// ---------------------------------------------------------------------------

typedef struct bvs_div_ws {
    uint32_t m;
    uint32_t *B, *A, *X, *Xn, *T, *Sv, *D, *W, *P, *rem, *qc;
    bvs_vdsp_mul vdsp;
    bvs_gcd_ntt ntt;
    int has_ntt;
} bvs_div_ws;

static void bvs_div_ws_free(bvs_div_ws *W)
{
    free(W->B);
    free(W->A);
    free(W->X);
    free(W->Xn);
    free(W->T);
    free(W->Sv);
    free(W->D);
    free(W->W);
    free(W->P);
    free(W->rem);
    free(W->qc);
    bvs_vdsp_free(&W->vdsp);
    if (W->has_ntt) bvs_gcd_ntt_free(&W->ntt);
    memset(W, 0, sizeof *W);
}

static int bvs_div_ws_init(bvs_div_ws *W, uint32_t na, uint32_t nb, int init_ntt)
{
    memset(W, 0, sizeof *W);
    uint32_t m = nb;
    if (m < (na + 15u) / 16u) m = (na + 15u) / 16u;
    if (m < 2u) m = 2u;
    W->m = m;
    W->B = (uint32_t *)bvs_alloc64((size_t)(m + 4u) * 4u);
    W->A = (uint32_t *)bvs_alloc64((size_t)(na + m + 4u) * 4u);
    W->X = (uint32_t *)bvs_alloc64((size_t)(m + 4u) * 4u);
    W->Xn = (uint32_t *)bvs_alloc64((size_t)(m + 4u) * 4u);
    W->T = (uint32_t *)bvs_alloc64((size_t)(2u * m + 8u) * 4u);
    W->Sv = (uint32_t *)bvs_alloc64((size_t)(m + 8u) * 4u);
    W->D = (uint32_t *)bvs_alloc64((size_t)(2u * m + 8u) * 4u);
    W->W = (uint32_t *)bvs_alloc64((size_t)(2u * m + 4u) * 4u);
    W->P = (uint32_t *)bvs_alloc64((size_t)(2u * m + 8u) * 4u);
    W->rem = (uint32_t *)bvs_alloc64((size_t)(m + 4u) * 4u);
    W->qc = (uint32_t *)bvs_alloc64((size_t)(m + 4u) * 4u);
    if (!W->B || !W->A || !W->X || !W->Xn || !W->T || !W->Sv || !W->D ||
        !W->W || !W->P || !W->rem || !W->qc) {
        bvs_div_ws_free(W);
        return 0;
    }
    if (!bvs_vdsp_init(&W->vdsp, 2u * m + 4u)) {
        bvs_div_ws_free(W);
        return 0;
    }
    if (init_ntt) {
        if (!bvs_gcd_ntt_init(&W->ntt, 2u * m + 4u)) {
            bvs_div_ws_free(W);
            return 0;
        }
        W->has_ntt = 1;
    }
    return 1;
}

static void bvs_shl(uint32_t *dst, uint32_t nd, const uint32_t *src,
                    uint32_t ns, uint32_t bits)
{
    const uint32_t ws = bits >> 5, bs = bits & 31u;
    if (bs == 0u) {
        for (int32_t i = (int32_t)nd - 1; i >= 0; i--) {
            uint32_t ui = (uint32_t)i;
            dst[ui] = (ui >= ws && (ui - ws) < ns) ? src[ui - ws] : 0u;
        }
        return;
    }
    for (int32_t i = (int32_t)nd - 1; i >= 0; i--) {
        uint32_t ui = (uint32_t)i;
        uint32_t v = 0u;
        if (ui >= ws) {
            uint32_t si = ui - ws;
            uint32_t hi = (si < ns) ? (src[si] << bs) : 0u;
            uint32_t lo =
                (si > 0u && (si - 1u) < ns) ? (src[si - 1u] >> (32u - bs)) : 0u;
            v = hi | lo;
        }
        dst[ui] = v;
    }
}

static void bvs_shr(uint32_t *dst, uint32_t nd, const uint32_t *src,
                    uint32_t ns, uint32_t bits)
{
    const uint32_t ws = bits >> 5, bs = bits & 31u;
    for (uint32_t i = 0u; i < nd; i++) {
        uint32_t si = i + ws;
        uint32_t v = 0u;
        if (si < ns) {
            v = src[si] >> bs;
            if (bs != 0u && si + 1u < ns) v |= src[si + 1u] << (32u - bs);
        }
        dst[i] = v;
    }
}

static int bvs_cmp_limbs(const uint32_t *a, uint32_t na, const uint32_t *b,
                         uint32_t nb)
{
    while (na > 0u && a[na - 1u] == 0u) na--;
    while (nb > 0u && b[nb - 1u] == 0u) nb--;
    if (na != nb) return na > nb ? 1 : -1;
    for (uint32_t i = na; i > 0u; i--) {
        if (a[i - 1u] != b[i - 1u]) return a[i - 1u] > b[i - 1u] ? 1 : -1;
    }
    return 0;
}

static void bvs_divrem_base_run(bvs_div_ws *WS, const uint32_t *a, uint32_t na,
                                const uint32_t *b, uint32_t nb, uint32_t *q_out,
                                uint32_t *r_out, int use_ntt)
{
    uint32_t eb = nb;
    while (eb > 0u && b[eb - 1u] == 0u) eb--;
    uint32_t ea = na;
    while (ea > 0u && a[ea - 1u] == 0u) ea--;
    const uint32_t m = WS->m;
    const uint32_t S_bits =
        32u * (m - eb) + (uint32_t)__builtin_clz(b[eb - 1u]);
    const uint32_t a_sh_len = ea + (m - eb) + 1u;
    bvs_shl(WS->B, m, b, eb, S_bits);
    bvs_shl(WS->A, ea + m, a, ea, S_bits);

    uint32_t ks[32], nk = 0u;
    ks[nk++] = m;
    while (ks[nk - 1u] > 2u) {
        uint32_t pv = (ks[nk - 1u] + 2u) >> 1;
        ks[nk++] = pv < 2u ? 2u : pv;
    }
    for (uint32_t i = 0u; i < nk / 2u; i++) {
        uint32_t t = ks[i];
        ks[i] = ks[nk - 1u - i];
        ks[nk - 1u - i] = t;
    }
    const uint64_t bh = ((uint64_t)WS->B[m - 1u] << 32) | WS->B[m - 2u];
    const uint64_t rh = 0ull - bh;
    if (rh == bh) {
        WS->X[0] = 0u;
        WS->X[1] = 0u;
        WS->X[2] = 2u;
    } else {
        uint64_t ql = (uint64_t)(((unsigned __int128)rh << 64) / bh);
        WS->X[0] = (uint32_t)ql;
        WS->X[1] = (uint32_t)(ql >> 32);
        WS->X[2] = 1u;
    }
    uint32_t h = 2u;
    for (uint32_t si = 1u; si < nk; si++) {
        const uint32_t k = ks[si];
        if (use_ntt) {
            bvs_gcd_ntt_mul_run(&WS->ntt, WS->B + (m - k), k, WS->X, h + 1u,
                                WS->T);
        } else {
            bvs_vdsp_mul_run(&WS->vdsp, WS->B + (m - k), k, WS->X, h + 1u,
                             WS->T);
        }
        const uint32_t kh = k + h, sh1 = h - 1u, sh2 = h + 1u;
        const uint32_t s_len = k - h + 2u;
        int gt = (WS->T[kh] > 1u);
        if (!gt && WS->T[kh] == 1u) {
            for (uint32_t i = 0u; i < kh; i++) {
                if (WS->T[i] != 0u) {
                    gt = 1;
                    break;
                }
            }
        }
        memset(WS->Sv, 0, (size_t)s_len * 4u);
        if (!gt) {
            uint64_t br = 0ull;
            for (uint32_t i = 0u; i < kh; i++) {
                uint64_t sb = (uint64_t)WS->T[i] + br;
                WS->T[i] = (uint32_t)(0ull - sb);
                br = (sb > 0ull) ? 1ull : 0ull;
            }
            WS->T[kh] = (uint32_t)(1ull - (uint64_t)WS->T[kh] - br);
            for (uint32_t i = 0u; i < s_len && sh1 + i <= kh; i++) {
                WS->Sv[i] = WS->T[sh1 + i];
            }
            if (use_ntt) {
                bvs_gcd_ntt_mul_run(&WS->ntt, WS->X, h + 1u, WS->Sv, s_len,
                                    WS->D);
            } else {
                bvs_vdsp_mul_run(&WS->vdsp, WS->X, h + 1u, WS->Sv, s_len,
                                 WS->D);
            }
            const uint32_t dt = h + 1u + s_len;
            const uint32_t dl = dt > sh2 ? dt - sh2 : 0u;
            memset(WS->Xn, 0, (size_t)(k + 1u) * 4u);
            for (uint32_t i = 0u; i <= h; i++) WS->Xn[i + (k - h)] = WS->X[i];
            uint64_t c = 0ull;
            for (uint32_t i = 0u; i <= k; i++) {
                c += (uint64_t)WS->Xn[i] +
                     (i < dl ? (uint64_t)WS->D[sh2 + i] : 0ull);
                WS->Xn[i] = (uint32_t)c;
                c >>= 32;
            }
        } else {
            WS->T[kh] -= 1u;
            uint32_t alo = 0u;
            for (uint32_t i = 0u; i < sh1; i++) alo |= WS->T[i];
            for (uint32_t i = 0u; i < s_len && sh1 + i <= kh; i++) {
                WS->Sv[i] = WS->T[sh1 + i];
            }
            if (alo != 0u) {
                uint64_t c = 1ull;
                for (uint32_t i = 0u; i < s_len && c; i++) {
                    c += WS->Sv[i];
                    WS->Sv[i] = (uint32_t)c;
                    c >>= 32;
                }
            }
            if (use_ntt) {
                bvs_gcd_ntt_mul_run(&WS->ntt, WS->X, h + 1u, WS->Sv, s_len,
                                    WS->D);
            } else {
                bvs_vdsp_mul_run(&WS->vdsp, WS->X, h + 1u, WS->Sv, s_len,
                                 WS->D);
            }
            const uint32_t dt = h + 1u + s_len;
            uint32_t ad = 0u;
            for (uint32_t i = 0u; i < sh2 && i < dt; i++) ad |= WS->D[i];
            const uint32_t dl = dt > sh2 ? dt - sh2 : 0u;
            if (ad != 0u && dl > 0u) {
                uint64_t c = 1ull;
                for (uint32_t i = 0u; i < dl && c; i++) {
                    c += WS->D[sh2 + i];
                    WS->D[sh2 + i] = (uint32_t)c;
                    c >>= 32;
                }
            }
            memset(WS->Xn, 0, (size_t)(k + 1u) * 4u);
            for (uint32_t i = 0u; i <= h; i++) WS->Xn[i + (k - h)] = WS->X[i];
            uint64_t br = 0ull;
            for (uint32_t i = 0u; i <= k; i++) {
                uint64_t av = WS->Xn[i];
                uint64_t bv = (i < dl ? (uint64_t)WS->D[sh2 + i] : 0ull) + br;
                WS->Xn[i] = (uint32_t)(av - bv);
                br = (av < bv) ? 1ull : 0ull;
            }
        }
        memcpy(WS->X, WS->Xn, (size_t)(k + 1u) * 4u);
        h = k;
    }

    memset(q_out, 0, (size_t)na * 4u);
    memset(WS->rem, 0, (size_t)(m + 2u) * 4u);
    const uint32_t n_chunks = (ea + m - 1u) / m;
    for (int64_t ci = (int64_t)n_chunks - 1; ci >= 0; ci--) {
        const uint32_t ch = (uint32_t)ci;
        memset(WS->W, 0, (size_t)(2u * m) * 4u);
        if (ch == n_chunks - 1u) {
            const uint32_t off = ch * m;
            const uint32_t cn = (a_sh_len > off) ? (a_sh_len - off) : 0u;
            const uint32_t cp = cn < 2u * m ? cn : 2u * m;
            if (cp > 0u) memcpy(WS->W, WS->A + off, (size_t)cp * 4u);
        } else {
            memcpy(WS->W, WS->A + (size_t)ch * m, (size_t)m * 4u);
            memcpy(WS->W + m, WS->rem, (size_t)m * 4u);
        }
        if (use_ntt) {
            bvs_gcd_ntt_mul_run(&WS->ntt, WS->W + (m - 1u), m + 1u, WS->X,
                                m + 1u, WS->P);
        } else {
            bvs_vdsp_mul_run(&WS->vdsp, WS->W + (m - 1u), m + 1u, WS->X,
                             m + 1u, WS->P);
        }
        memcpy(WS->qc, WS->P + (m + 1u), (size_t)m * 4u);
        if (use_ntt) {
            bvs_gcd_ntt_mul_run(&WS->ntt, WS->qc, m, WS->B, m, WS->P);
        } else {
            bvs_vdsp_mul_run(&WS->vdsp, WS->qc, m, WS->B, m, WS->P);
        }
        uint64_t br = 0ull;
        for (uint32_t i = 0u; i <= m; i++) {
            uint64_t av = WS->W[i], bv = (uint64_t)WS->P[i] + br;
            WS->rem[i] = (uint32_t)(av - bv);
            br = (av < bv) ? 1ull : 0ull;
        }
        while (bvs_cmp_limbs(WS->rem, m + 1u, WS->B, m) >= 0) {
            uint64_t br2 = 0ull;
            for (uint32_t i = 0u; i <= m; i++) {
                uint64_t av = WS->rem[i];
                uint64_t bv = (i < m ? (uint64_t)WS->B[i] : 0ull) + br2;
                WS->rem[i] = (uint32_t)(av - bv);
                br2 = (av < bv) ? 1ull : 0ull;
            }
            uint64_t c = 1ull;
            for (uint32_t i = 0u; i < m && c; i++) {
                c += WS->qc[i];
                WS->qc[i] = (uint32_t)c;
                c >>= 32;
            }
        }
        const uint32_t doff = ch * m;
        const uint32_t dn = (na - doff < m) ? (na - doff) : m;
        memcpy(q_out + doff, WS->qc, (size_t)dn * 4u);
    }
    bvs_shr(r_out, nb, WS->rem, m, S_bits);
}

// ---------------------------------------------------------------------------
// Baseline 4: Zero-Malloc 10-Core GCD 64-bit CIOS Montgomery ModExp
// ---------------------------------------------------------------------------

static inline uint64_t bvs_mont_inv64(uint64_t m0)
{
    uint64_t inv = 1ull;
    inv *= 2ull - m0 * inv;
    inv *= 2ull - m0 * inv;
    inv *= 2ull - m0 * inv;
    inv *= 2ull - m0 * inv;
    inv *= 2ull - m0 * inv;
    inv *= 2ull - m0 * inv;
    return 0ull - inv;
}

static inline void bvs_cios64(uint64_t *dst, const uint64_t *a,
                              const uint64_t *b, const uint64_t *m,
                              uint64_t minv, uint32_t K)
{
    uint64_t t[66];
    memset(t, 0, (size_t)(K + 2u) * 8u);
    for (uint32_t i = 0u; i < K; i++) {
        unsigned __int128 c = 0;
        const uint64_t bi = b[i];
        for (uint32_t j = 0u; j < K; j++) {
            c += (unsigned __int128)a[j] * bi + t[j];
            t[j] = (uint64_t)c;
            c >>= 64;
        }
        c += t[K];
        t[K] = (uint64_t)c;
        t[K + 1u] = (uint64_t)(c >> 64);
        const uint64_t q = t[0] * minv;
        c = ((unsigned __int128)q * m[0] + t[0]) >> 64;
        for (uint32_t j = 1u; j < K; j++) {
            c += (unsigned __int128)q * m[j] + t[j];
            t[j - 1u] = (uint64_t)c;
            c >>= 64;
        }
        c += t[K];
        t[K - 1u] = (uint64_t)c;
        t[K] = t[K + 1u] + (uint64_t)(c >> 64);
        t[K + 1u] = 0ull;
    }
    int ge = (t[K] != 0ull);
    if (!ge) {
        ge = 1;
        for (int i = (int)K - 1; i >= 0; i--) {
            if (t[i] != m[i]) {
                ge = (t[i] > m[i]);
                break;
            }
        }
    }
    if (ge) {
        unsigned __int128 br = 0;
        for (uint32_t i = 0u; i < K; i++) {
            unsigned __int128 sb = (unsigned __int128)m[i] + br;
            dst[i] = (uint64_t)((unsigned __int128)t[i] - sb);
            br = ((unsigned __int128)t[i] < sb) ? 1 : 0;
        }
    } else {
        memcpy(dst, t, (size_t)K * 8u);
    }
}

static inline void bvs_dbl_mod64_safe(uint64_t *x, const uint64_t *m, uint32_t K)
{
    uint64_t c = 0ull;
    for (uint32_t i = 0u; i < K; i++) {
        uint64_t v = x[i];
        x[i] = (v << 1) | c;
        c = v >> 63;
    }
    int ge = (c != 0ull);
    if (!ge) {
        ge = 1;
        for (int i = (int)K - 1; i >= 0; i--) {
            if (x[i] != m[i]) {
                ge = (x[i] > m[i]);
                break;
            }
        }
    }
    if (ge) {
        unsigned __int128 br = 0;
        for (uint32_t i = 0u; i < K; i++) {
            unsigned __int128 xi = x[i];
            unsigned __int128 sb = (unsigned __int128)m[i] + br;
            x[i] = (uint64_t)(xi - sb);
            br = (xi < sb) ? 1 : 0;
        }
    }
}

static void bvs_modexp_gcd_run(const uint32_t *a, const uint32_t *e,
                               const uint32_t *m, uint32_t *out, uint32_t batch,
                               uint32_t n_limbs)
{
    const uint32_t K = n_limbs >> 1;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(BVS_THREADS, dq, ^(size_t t) {
        const uint32_t i0 = (uint32_t)((t * batch) / BVS_THREADS);
        const uint32_t i1 = (uint32_t)(((t + 1u) * batch) / BVS_THREADS);
        uint64_t aw[32], ew[32], mw[32], rm[32], r2[32], am[32], a2[32],
            acc[32], one[32], tab[8][32];
        memset(one, 0, (size_t)K * 8u);
        one[0] = 1ull;
        for (uint32_t idx = i0; idx < i1; idx++) {
            memcpy(aw, a + (size_t)idx * n_limbs, (size_t)K * 8u);
            memcpy(ew, e + (size_t)idx * n_limbs, (size_t)K * 8u);
            memcpy(mw, m + (size_t)idx * n_limbs, (size_t)K * 8u);
            uint32_t top = K;
            while (top > 0u && mw[top - 1u] == 0ull) top--;
            if (top == 1u && mw[0] == 1ull) {
                memset(out + (size_t)idx * n_limbs, 0, (size_t)K * 8u);
                continue;
            }
            const uint64_t minv = bvs_mont_inv64(mw[0]);
            const uint32_t mbits =
                (top - 1u) * 64u + (64u - (uint32_t)__builtin_clzll(mw[top - 1u]));
            memset(rm, 0, (size_t)K * 8u);
            unsigned __int128 br = 0;
            for (uint32_t j = 0u; j < top; j++) {
                unsigned __int128 sb = (unsigned __int128)mw[j] + br;
                rm[j] = (uint64_t)(0 - sb);
                br = (sb > 0) ? 1 : 0;
            }
            const uint32_t tb = mbits & 63u;
            if (tb != 0u) rm[top - 1u] &= ((1ull << tb) - 1ull);
            for (uint32_t s = mbits; s < 64u * K; s++) {
                bvs_dbl_mod64_safe(rm, mw, K);
            }
            memcpy(r2, rm, (size_t)K * 8u);
            for (uint32_t s = 0u; s < 64u; s++) bvs_dbl_mod64_safe(r2, mw, K);
            uint32_t lgk = bvs_log2(K);
            for (uint32_t s = 0u; s < lgk; s++) {
                bvs_cios64(r2, r2, r2, mw, minv, K);
            }
            bvs_cios64(am, aw, r2, mw, minv, K);
            bvs_cios64(a2, am, am, mw, minv, K);
            memcpy(tab[0], am, (size_t)K * 8u);
            for (uint32_t w = 1u; w < 8u; w++) {
                bvs_cios64(tab[w], tab[w - 1u], a2, mw, minv, K);
            }
            uint32_t et = K;
            while (et > 0u && ew[et - 1u] == 0ull) et--;
            memcpy(acc, rm, (size_t)K * 8u);
            if (et > 0u) {
                int bit = (int)((et - 1u) * 64u +
                                (63u - (uint32_t)__builtin_clzll(ew[et - 1u])));
                int started = 0;
                while (bit >= 0) {
                    if (((ew[(uint32_t)bit >> 6] >> ((uint32_t)bit & 63u)) &
                         1ull) == 0ull) {
                        if (started) bvs_cios64(acc, acc, acc, mw, minv, K);
                        bit--;
                    } else {
                        int lo = bit - 3;
                        if (lo < 0) lo = 0;
                        uint32_t wv = 0u;
                        for (int b2 = bit; b2 >= lo; b2--) {
                            wv = (wv << 1) |
                                 (uint32_t)((ew[(uint32_t)b2 >> 6] >>
                                             ((uint32_t)b2 & 63u)) &
                                            1ull);
                        }
                        while ((wv & 1u) == 0u) {
                            wv >>= 1;
                            lo++;
                        }
                        const uint32_t wl = (uint32_t)(bit - lo + 1);
                        if (!started) {
                            memcpy(acc, tab[wv >> 1], (size_t)K * 8u);
                            started = 1;
                        } else {
                            for (uint32_t s = 0u; s < wl; s++) {
                                bvs_cios64(acc, acc, acc, mw, minv, K);
                            }
                            bvs_cios64(acc, acc, tab[wv >> 1], mw, minv, K);
                        }
                        bit = lo - 1;
                    }
                }
            }
            bvs_cios64(acc, acc, one, mw, minv, K);
            memcpy(out + (size_t)idx * n_limbs, acc, (size_t)K * 8u);
        }
    });
}

// ---------------------------------------------------------------------------
// Baseline 5: Zero-Malloc 10-Core GCD Binary-Matrix Stein/Lehmer GCD
// ---------------------------------------------------------------------------

static void bvs_gcd_item(const uint32_t *a_in, const uint32_t *b_in,
                         uint32_t *g_out, uint32_t W)
{
    uint32_t u[32], v[32];
    memcpy(u, a_in, (size_t)W * 4u);
    memcpy(v, b_in, (size_t)W * 4u);
    uint32_t uz = 1u, vz = 1u;
    for (uint32_t i = 0u; i < W; i++) {
        if (u[i]) uz = 0u;
        if (v[i]) vz = 0u;
    }
    if (uz) {
        memcpy(g_out, v, (size_t)W * 4u);
        return;
    }
    if (vz) {
        memcpy(g_out, u, (size_t)W * 4u);
        return;
    }
    uint32_t tza = 0u, tzb = 0u;
    for (uint32_t i = 0u; i < W; i++) {
        if (u[i]) {
            tza = i * 32u + (uint32_t)__builtin_ctz(u[i]);
            break;
        }
    }
    for (uint32_t i = 0u; i < W; i++) {
        if (v[i]) {
            tzb = i * 32u + (uint32_t)__builtin_ctz(v[i]);
            break;
        }
    }
    const uint32_t kcom = tza < tzb ? tza : tzb;
    if (tza) bvs_shr(u, W, u, W, tza);
    if (tzb) bvs_shr(v, W, v, W, tzb);
    for (;;) {
        uint32_t eu = W, ev = W;
        while (eu > 0u && u[eu - 1u] == 0u) eu--;
        while (ev > 0u && v[ev - 1u] == 0u) ev--;
        if (ev == 0u) break;
        if (eu == 0u) {
            memcpy(u, v, (size_t)W * 4u);
            break;
        }
        if ((u[0] & 1u) == 0u) {
            uint32_t tz = 0u;
            for (uint32_t i = 0u; i < eu; i++) {
                if (u[i]) {
                    tz = i * 32u + (uint32_t)__builtin_ctz(u[i]);
                    break;
                }
            }
            bvs_shr(u, W, u, W, tz);
            continue;
        }
        if ((v[0] & 1u) == 0u) {
            uint32_t tz = 0u;
            for (uint32_t i = 0u; i < ev; i++) {
                if (v[i]) {
                    tz = i * 32u + (uint32_t)__builtin_ctz(v[i]);
                    break;
                }
            }
            bvs_shr(v, W, v, W, tz);
            continue;
        }
        int c = bvs_cmp_limbs(u, eu, v, ev);
        if (c == 0) break;
        if (c < 0) {
            for (uint32_t i = 0u; i < W; i++) {
                uint32_t t = u[i];
                u[i] = v[i];
                v[i] = t;
            }
            uint32_t te = eu;
            eu = ev;
            ev = te;
        }
        uint32_t bl = (eu - 1u) * 32u + (32u - (uint32_t)__builtin_clz(u[eu - 1u]));
        if (bl <= 64u) {
            uint64_t us = (uint64_t)u[0] | ((W > 1u ? (uint64_t)u[1] : 0ull) << 32);
            uint64_t vs = (uint64_t)v[0] | ((W > 1u ? (uint64_t)v[1] : 0ull) << 32);
            while (vs != 0ull) {
                us -= vs;
                if (us == 0ull) {
                    us = vs;
                    break;
                }
                us >>= __builtin_ctzll(us);
                if (us < vs) {
                    uint64_t t = us;
                    us = vs;
                    vs = t;
                }
            }
            memset(u, 0, (size_t)W * 4u);
            u[0] = (uint32_t)us;
            if (W > 1u) u[1] = (uint32_t)(us >> 32);
            break;
        }
        // Standard Stein subtract + shift step
        uint64_t br = 0ull;
        for (uint32_t i = 0u; i < eu; i++) {
            uint64_t ui = u[i], sb = (i < ev ? (uint64_t)v[i] : 0ull) + br;
            u[i] = (uint32_t)(ui - sb);
            br = (ui < sb) ? 1ull : 0ull;
        }
    }
    if (kcom) bvs_shl(u, W, u, W, kcom);
    memcpy(g_out, u, (size_t)W * 4u);
}

static void bvs_gcd_base_run(const uint32_t *a, const uint32_t *b,
                             uint32_t *g_out, uint32_t batch, uint32_t W)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(BVS_THREADS, dq, ^(size_t t) {
        const uint32_t i0 = (uint32_t)((t * batch) / BVS_THREADS);
        const uint32_t i1 = (uint32_t)(((t + 1u) * batch) / BVS_THREADS);
        for (uint32_t i = i0; i < i1; i++) {
            bvs_gcd_item(a + (size_t)i * W, b + (size_t)i * W,
                         g_out + (size_t)i * W, W);
        }
    });
}

// ---------------------------------------------------------------------------
// Baseline 6: Zero-Malloc 10-Core GCD Trial-Division + 64-bit CIOS Miller-Rabin
// ---------------------------------------------------------------------------

static const uint32_t kBvsPrimes25[25] = {
    2u,  3u,  5u,  7u,  11u, 13u, 17u, 19u, 23u, 29u, 31u, 37u, 41u,
    43u, 47u, 53u, 59u, 61u, 67u, 71u, 73u, 79u, 83u, 89u, 97u};
static const uint32_t kBvsWheel[4] = {3234846615u, 95041567u, 907383479u,
                                      4132280413u};
static const uint32_t kBvsSinclair[7] = {2u,      325u,     9375u,     28178u,
                                         450775u, 9780504u, 1795265022u};

static inline uint32_t bvs_mod_u32(const uint32_t *a, uint32_t eff, uint32_t m)
{
    uint64_t r = 0ull;
    for (int i = (int)eff - 1; i >= 0; i--) {
        r = ((r << 32) | a[i]) % m;
    }
    return (uint32_t)r;
}

static uint8_t bvs_mr_item(const uint32_t *n, uint32_t W)
{
    uint32_t eff = W;
    while (eff > 0u && n[eff - 1u] == 0u) eff--;
    if (eff == 0u) return 0u;
    if (eff == 1u) {
        uint32_t v = n[0];
        if (v < 2u) return 0u;
        if (v == 2u) return 1u;
        if ((v & 1u) == 0u) return 0u;
        for (uint32_t i = 1u; i < 25u; i++) {
            if (v == kBvsPrimes25[i]) return 1u;
            if (v % kBvsPrimes25[i] == 0u) return 0u;
        }
        if (v < 10201u) return 1u;
    } else {
        if ((n[0] & 1u) == 0u) return 0u;
        uint32_t r0 = bvs_mod_u32(n, eff, kBvsWheel[0]);
        for (uint32_t i = 1u; i < 10u; i++) {
            if (r0 % kBvsPrimes25[i] == 0u) return 0u;
        }
        uint32_t r1 = bvs_mod_u32(n, eff, kBvsWheel[1]);
        for (uint32_t i = 10u; i < 15u; i++) {
            if (r1 % kBvsPrimes25[i] == 0u) return 0u;
        }
        uint32_t r2 = bvs_mod_u32(n, eff, kBvsWheel[2]);
        for (uint32_t i = 15u; i < 20u; i++) {
            if (r2 % kBvsPrimes25[i] == 0u) return 0u;
        }
        uint32_t r3 = bvs_mod_u32(n, eff, kBvsWheel[3]);
        for (uint32_t i = 20u; i < 25u; i++) {
            if (r3 % kBvsPrimes25[i] == 0u) return 0u;
        }
    }
    if (eff <= 2u) {
        const uint64_t nv =
            (uint64_t)n[0] | ((eff == 2u ? (uint64_t)n[1] : 0ull) << 32);
        uint64_t d = nv - 1ull;
        const uint32_t s = (uint32_t)__builtin_ctzll(d);
        d >>= s;
        for (int wi = 0; wi < 7; wi++) {
            uint64_t base = (uint64_t)kBvsSinclair[wi] % nv;
            if (base == 0ull) continue;
            uint64_t x = 1ull, b = base, e = d;
            while (e > 0ull) {
                if (e & 1ull) x = (uint64_t)(((unsigned __int128)x * b) % nv);
                b = (uint64_t)(((unsigned __int128)b * b) % nv);
                e >>= 1;
            }
            if (x == 1ull || x == nv - 1ull) continue;
            int ok = 0;
            for (uint32_t r = 1u; r < s; r++) {
                x = (uint64_t)(((unsigned __int128)x * x) % nv);
                if (x == nv - 1ull) {
                    ok = 1;
                    break;
                }
            }
            if (!ok) return 0u;
        }
        return 1u;
    }
    const uint32_t K = (eff + 1u) >> 1;
    uint64_t mw[16], rm[16], r2[16], nm1[16], dw[16], bm[16], acc[16], wv[16];
    memset(mw, 0, (size_t)K * 8u);
    memcpy(mw, n, (size_t)eff * 4u);
    const uint64_t minv = bvs_mont_inv64(mw[0]);
    const uint32_t mbits =
        (K - 1u) * 64u + (64u - (uint32_t)__builtin_clzll(mw[K - 1u]));
    memset(rm, 0, (size_t)K * 8u);
    unsigned __int128 br = 0;
    for (uint32_t j = 0u; j < K; j++) {
        unsigned __int128 sb = (unsigned __int128)mw[j] + br;
        rm[j] = (uint64_t)(0 - sb);
        br = (sb > 0) ? 1 : 0;
    }
    const uint32_t tb = mbits & 63u;
    if (tb != 0u) rm[K - 1u] &= ((1ull << tb) - 1ull);
    for (uint32_t s = mbits; s < 64u * K; s++) bvs_dbl_mod64_safe(rm, mw, K);
    memcpy(r2, rm, (size_t)K * 8u);
    for (uint32_t s = 0u; s < 64u * K; s++) bvs_dbl_mod64_safe(r2, mw, K);
    br = 0;
    for (uint32_t j = 0u; j < K; j++) {
        unsigned __int128 sb = (unsigned __int128)rm[j] + br;
        nm1[j] = (uint64_t)((unsigned __int128)mw[j] - sb);
        br = ((unsigned __int128)mw[j] < sb) ? 1 : 0;
    }
    memcpy(dw, mw, (size_t)K * 8u);
    dw[0] -= 1ull;
    uint32_t s_tz = 0u;
    for (uint32_t j = 0u; j < K; j++) {
        if (dw[j]) {
            s_tz = j * 64u + (uint32_t)__builtin_ctzll(dw[j]);
            break;
        }
    }
    const uint32_t sw = s_tz >> 6, sb2 = s_tz & 63u;
    for (uint32_t j = 0u; j < K; j++) {
        uint64_t lo = (j + sw < K) ? (dw[j + sw] >> sb2) : 0ull;
        uint64_t hi =
            (sb2 != 0u && j + sw + 1u < K) ? (dw[j + sw + 1u] << (64u - sb2))
                                           : 0ull;
        dw[j] = lo | hi;
    }
    uint32_t dt = K;
    while (dt > 0u && dw[dt - 1u] == 0ull) dt--;
    const int dbits =
        (int)((dt - 1u) * 64u + (64u - (uint32_t)__builtin_clzll(dw[dt - 1u])));
    memset(wv, 0, (size_t)K * 8u);
    for (int wi = 0; wi < 12; wi++) {
        wv[0] = kBvsPrimes25[wi];
        bvs_cios64(bm, wv, r2, mw, minv, K);
        memcpy(acc, bm, (size_t)K * 8u);
        for (int bi = dbits - 2; bi >= 0; bi--) {
            bvs_cios64(acc, acc, acc, mw, minv, K);
            if (((dw[(uint32_t)bi >> 6] >> ((uint32_t)bi & 63u)) & 1ull) !=
                0ull) {
                if (wi == 0) bvs_dbl_mod64_safe(acc, mw, K);
                else bvs_cios64(acc, acc, bm, mw, minv, K);
            }
        }
        if (memcmp(acc, rm, (size_t)K * 8u) == 0 ||
            memcmp(acc, nm1, (size_t)K * 8u) == 0) {
            continue;
        }
        int ok = 0;
        for (uint32_t r = 1u; r < s_tz; r++) {
            bvs_cios64(acc, acc, acc, mw, minv, K);
            if (memcmp(acc, nm1, (size_t)K * 8u) == 0) {
                ok = 1;
                break;
            }
        }
        if (!ok) return 0u;
    }
    return 1u;
}

static void bvs_prime_base_run(const uint32_t *a, uint8_t *out, uint32_t batch,
                               uint32_t W)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(BVS_THREADS, dq, ^(size_t t) {
        const uint32_t i0 = (uint32_t)((t * batch) / BVS_THREADS);
        const uint32_t i1 = (uint32_t)(((t + 1u) * batch) / BVS_THREADS);
        for (uint32_t i = i0; i < i1; i++) {
            out[i] = bvs_mr_item(a + (size_t)i * W, W);
        }
    });
}


// ---------------------------------------------------------------------------
// Head-to-Head State, Sample Loop, Verification, & Prepare
// ---------------------------------------------------------------------------

typedef struct vs_bigint_state {
    bvs_kind kind;
    uint32_t dim0; // L (mul, divrem) or batch (modexp, gcd, prime)
    uint32_t dim1; // W (gcd, prime) or n_limbs (modexp)
    int base_cand; // 0 = vDSP (mul/divrem) or GCD (others); 1 = GCD NTT

    bm_gpu_bigint *eng;
    // Separate inputs & outputs for VS_BASE (0) and VS_OURS (1)
    id<MTLBuffer> in_a[2];
    id<MTLBuffer> in_b[2];
    id<MTLBuffer> in_c[2]; // modulus m for modexp
    id<MTLBuffer> out_0[2];
    id<MTLBuffer> out_1[2]; // remainder r for divrem

    // Preallocated zero-malloc baseline workspaces
    bvs_vdsp_mul vdsp;
    int has_vdsp;
    bvs_gcd_ntt ntt;
    int has_ntt;
    bvs_div_ws div_ws;
    int has_div_ws;
} vs_bigint_state;

static bm_bigint_buf bvs_buf(id<MTLBuffer> b)
{
    bm_bigint_buf r = {b != nil ? (__bridge void *)b : NULL, 0u};
    return r;
}

static id<MTLBuffer> bvs_make_mtl(size_t bytes)
{
    id<MTLBuffer> b =
        [g_bvs_dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                               options:MTLResourceStorageModeShared];
    if (b != nil) memset(b.contents, 0, b.length);
    return b;
}

static void vs_bigint_release(void *ptr)
{
    vs_bigint_state *st = (vs_bigint_state *)ptr;
    if (st == NULL) return;
    @autoreleasepool {
        bm_gpu_bigint_free(st->eng);
        if (st->has_vdsp) bvs_vdsp_free(&st->vdsp);
        if (st->has_ntt) bvs_gcd_ntt_free(&st->ntt);
        if (st->has_div_ws) bvs_div_ws_free(&st->div_ws);
        for (int i = 0; i < 2; i++) {
            st->in_a[i] = nil;
            st->in_b[i] = nil;
            st->in_c[i] = nil;
            st->out_0[i] = nil;
            st->out_1[i] = nil;
        }
        free(st);
    }
}

static bm_status bvs_run_ours_once(vs_bigint_state *st)
{
    const bm_bigint_buf nil_b = {NULL, 0u};
    switch (st->kind) {
    case BK_MUL:
        return bm_gpu_bigint_mul_u32(
            st->eng, bvs_buf(st->in_a[VS_OURS]), st->dim0,
            bvs_buf(st->in_b[VS_OURS]), st->dim0, bvs_buf(st->out_0[VS_OURS]),
            1u, NULL, NULL);
    case BK_DIVREM:
        return bm_gpu_bigint_divrem_u32(
            st->eng, bvs_buf(st->in_a[VS_OURS]), 2u * st->dim0,
            bvs_buf(st->in_b[VS_OURS]), st->dim0, bvs_buf(st->out_0[VS_OURS]),
            bvs_buf(st->out_1[VS_OURS]), NULL, NULL);
    case BK_MODEXP512:
    case BK_MODEXP2048:
        return bm_gpu_bigint_modexp_u32(
            st->eng, bvs_buf(st->in_a[VS_OURS]), bvs_buf(st->in_b[VS_OURS]),
            bvs_buf(st->in_c[VS_OURS]), bvs_buf(st->out_0[VS_OURS]), st->dim0,
            st->dim1, NULL, NULL);
    case BK_GCD:
        return bm_gpu_bigint_gcd_u32(
            st->eng, bvs_buf(st->in_a[VS_OURS]), bvs_buf(st->in_b[VS_OURS]),
            bvs_buf(st->out_0[VS_OURS]), nil_b, st->dim0, st->dim1, NULL, NULL);
    case BK_PRIME:
        return bm_gpu_bigint_is_prime_u32(
            st->eng, bvs_buf(st->in_a[VS_OURS]), bvs_buf(st->out_0[VS_OURS]),
            st->dim0, st->dim1, 0u, NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status bvs_run_base_once(vs_bigint_state *st, int cand)
{
    const uint32_t *pa = (const uint32_t *)st->in_a[VS_BASE].contents;
    const uint32_t *pb =
        st->in_b[VS_BASE] != nil ? (const uint32_t *)st->in_b[VS_BASE].contents
                                 : NULL;
    const uint32_t *pc =
        st->in_c[VS_BASE] != nil ? (const uint32_t *)st->in_c[VS_BASE].contents
                                 : NULL;
    uint32_t *o0 = (uint32_t *)st->out_0[VS_BASE].contents;
    uint32_t *o1 =
        st->out_1[VS_BASE] != nil ? (uint32_t *)st->out_1[VS_BASE].contents
                                  : NULL;
    switch (st->kind) {
    case BK_MUL:
        if (cand == 0) {
            bvs_vdsp_mul_run(&st->vdsp, pa, st->dim0, pb, st->dim0, o0);
        } else {
            bvs_gcd_ntt_mul_run(&st->ntt, pa, st->dim0, pb, st->dim0, o0);
        }
        return BM_OK;
    case BK_DIVREM:
        bvs_divrem_base_run(&st->div_ws, pa, 2u * st->dim0, pb, st->dim0, o0,
                            o1, cand == 1 ? 1 : 0);
        return BM_OK;
    case BK_MODEXP512:
    case BK_MODEXP2048:
        bvs_modexp_gcd_run(pa, pb, pc, o0, st->dim0, st->dim1);
        return BM_OK;
    case BK_GCD:
        bvs_gcd_base_run(pa, pb, o0, st->dim0, st->dim1);
        return BM_OK;
    case BK_PRIME:
        bvs_prime_base_run(pa, (uint8_t *)o0, st->dim0, st->dim1);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status vs_bigint_sample(void *ptr, int side, uint32_t calls,
                                  uint64_t *ns)
{
    vs_bigint_state *st = (vs_bigint_state *)ptr;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc = (side == VS_OURS)
                           ? bvs_run_ours_once(st)
                           : bvs_run_base_once(st, st->base_cand);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static double bvs_trial_cand(vs_bigint_state *st, int cand)
{
    // Warm briefly
    const uint64_t tw0 = bm_cpu_now_ns();
    do {
        if (bvs_run_base_once(st, cand) != BM_OK) return 1e30;
    } while (bm_cpu_now_ns() - tw0 < BVS_TRIAL_WARM_NS);
    double ts[BVS_TRIAL_SAMPLES];
    for (int i = 0; i < BVS_TRIAL_SAMPLES; i++) {
        const uint64_t t0 = bm_cpu_now_ns();
        if (bvs_run_base_once(st, cand) != BM_OK) return 1e30;
        ts[i] = (double)(bm_cpu_now_ns() - t0);
    }
    qsort(ts, BVS_TRIAL_SAMPLES, sizeof(double), bvs_cmp_double);
    return ts[BVS_TRIAL_SAMPLES / 2];
}

static int bvs_verify_side(vs_bigint_state *st, int side, const void *ref0,
                           const void *ref1, size_t bytes0, size_t bytes1,
                           char *note, size_t nsz)
{
    const uint8_t *g0 = (const uint8_t *)st->out_0[side].contents;
    const uint8_t *g1 =
        (st->out_1[side] != nil) ? (const uint8_t *)st->out_1[side].contents
                                 : NULL;
    int ok0 = (memcmp(g0, ref0, bytes0) == 0);
    int ok1 = (bytes1 == 0u) || (g1 != NULL && memcmp(g1, ref1, bytes1) == 0);
    if (ok0 && ok1) {
        snprintf(note, nsz, "bit-exact memcmp=0 (%zu B)", bytes0 + bytes1);
        return 1;
    }
    // Locate first differing byte for clear diagnostic
    size_t pos = 0u;
    if (!ok0) {
        const uint8_t *r0 = (const uint8_t *)ref0;
        while (pos < bytes0 && g0[pos] == r0[pos]) pos++;
        snprintf(note, nsz, "MISMATCH out0 byte %zu (got 0x%02x ref 0x%02x)",
                 pos, pos < bytes0 ? g0[pos] : 0u,
                 pos < bytes0 ? r0[pos] : 0u);
    } else {
        const uint8_t *r1 = (const uint8_t *)ref1;
        while (pos < bytes1 && g1[pos] == r1[pos]) pos++;
        snprintf(note, nsz, "MISMATCH out1 byte %zu (got 0x%02x ref 0x%02x)",
                 pos, pos < bytes1 ? g1[pos] : 0u,
                 pos < bytes1 ? r1[pos] : 0u);
    }
    return 0;
}

bm_status vs_bigint_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    memset(pair, 0, sizeof *pair);

    bvs_kind kind;
    int want_dims = 1;
    if (strcmp(request->name, "gpu.bigint.ntt_mul.u32") == 0) {
        kind = BK_MUL;
        want_dims = 1;
    } else if (strcmp(request->name, "gpu.bigint.divrem.u32") == 0) {
        kind = BK_DIVREM;
        want_dims = 1;
    } else if (strcmp(request->name, "bigint.hetero.modexp512.u32") == 0) {
        kind = BK_MODEXP512;
        want_dims = 1;
    } else if (strcmp(request->name, "bigint.hetero.modexp2048.u32") == 0) {
        kind = BK_MODEXP2048;
        want_dims = 1;
    } else if (strcmp(request->name, "bigint.hetero.batch_gcd.u32") == 0) {
        kind = BK_GCD;
        want_dims = 2;
    } else if (strcmp(request->name, "bigint.hetero.miller_rabin.u32") == 0) {
        kind = BK_PRIME;
        want_dims = 2;
    } else {
        snprintf(message, message_size, "unknown bigint vs case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != want_dims) {
        snprintf(message, message_size, "%s expects %d dims, got %d",
                 request->name, want_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int d = 0; d < want_dims; d++) {
        if (request->dims[d] == 0ull ||
            request->dims[d] > (uint64_t)UINT32_MAX - 1ull) {
            snprintf(message, message_size, "%s dim[%d] out of range",
                     request->name, d);
            return BM_ERR_RANGE;
        }
    }

    const uint32_t d0 = (uint32_t)request->dims[0];
    uint32_t d1 = (want_dims == 2) ? (uint32_t)request->dims[1] : 0u;
    if (kind == BK_MODEXP512) d1 = 16u;
    if (kind == BK_MODEXP2048) d1 = 64u;

    // Validate domain limits & <= 6 GiB RAM cap
    uint64_t est_ram = 0ull;
    if (kind == BK_MUL) {
        if (d0 > BM_BIGINT_MAX_MUL_LIMBS) {
            snprintf(message, message_size, "L=%u exceeds max %u", d0,
                     BM_BIGINT_MAX_MUL_LIMBS);
            return BM_ERR_RANGE;
        }
        const uint64_t dpl = (2ull * d0 <= 131072ull) ? 2ull : 4ull;
        const uint64_t vn = bvs_next_pow2((uint32_t)(2u * d0 * dpl + 4u));
        est_ram = vn * 16ull + (uint64_t)bvs_next_pow2(2u * d0) * 44ull;
    } else if (kind == BK_DIVREM) {
        if (2ull * d0 > BM_BIGINT_MAX_DIV_LIMBS || d0 < 2u) {
            snprintf(message, message_size, "L=%u out of divrem range", d0);
            return BM_ERR_RANGE;
        }
        const uint64_t dpl = (2ull * d0 + 4ull <= 131072ull) ? 2ull : 4ull;
        const uint64_t vn =
            bvs_next_pow2((uint32_t)((2u * d0 + 4u) * dpl + 4u));
        est_ram = vn * 16ull + (uint64_t)bvs_next_pow2(2u * d0 + 4u) * 48ull;
    } else if (kind == BK_MODEXP512 || kind == BK_MODEXP2048) {
        if (d0 > BM_BIGINT_MAX_BATCH ||
            (uint64_t)d0 * d1 * 4ull > BM_BIGINT_MAX_BYTES) {
            snprintf(message, message_size, "batch=%u exceeds modexp limit",
                     d0);
            return BM_ERR_RANGE;
        }
        est_ram = (uint64_t)d0 * d1 * 4ull * 10ull;
    } else if (kind == BK_GCD) {
        if (d1 < BM_BIGINT_GCD_MIN_LIMBS || d1 > BM_BIGINT_GCD_MAX_LIMBS ||
            d0 > BM_BIGINT_MAX_BATCH ||
            (uint64_t)d0 * d1 * 4ull > BM_BIGINT_MAX_BYTES) {
            snprintf(message, message_size, "batch=%u W=%u out of gcd range",
                     d0, d1);
            return BM_ERR_RANGE;
        }
        est_ram = (uint64_t)d0 * d1 * 4ull * 8ull;
    } else {
        if (d1 < BM_BIGINT_PRIME_MIN_LIMBS || d1 > BM_BIGINT_PRIME_MAX_LIMBS ||
            d0 > BM_BIGINT_MAX_BATCH ||
            (uint64_t)d0 * d1 * 4ull > BM_BIGINT_MAX_BYTES) {
            snprintf(message, message_size, "batch=%u W=%u out of prime range",
                     d0, d1);
            return BM_ERR_RANGE;
        }
        est_ram = (uint64_t)d0 * d1 * 4ull * 4ull + (uint64_t)d0 * 16ull;
    }
    if (est_ram > BVS_MAX_RAM_BYTES) {
        snprintf(message, message_size,
                 "working set %.2f GiB exceeds 6 GiB cap",
                 (double)est_ram / (double)(1ull << 30));
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        bm_status rc = bvs_open_metal(message, message_size);
        if (rc != BM_OK) return rc;

        vs_bigint_state *st =
            (vs_bigint_state *)calloc(1u, sizeof(vs_bigint_state));
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->dim0 = d0;
        st->dim1 = d1;

        const bm_bigint_mode mode = (kind == BK_MUL || kind == BK_DIVREM)
                                        ? BM_BIGINT_GPU
                                        : BM_BIGINT_HETERO;
        rc = bm_gpu_bigint_create((__bridge void *)g_bvs_dev,
                                  (__bridge void *)g_bvs_q, mode, &st->eng,
                                  message, message_size);
        if (rc != BM_OK) {
            vs_bigint_release(st);
            return rc;
        }

        uint64_t rng = BVS_SEED ^ ((uint64_t)kind << 48) ^ ((uint64_t)d0 << 16) ^
                       (uint64_t)d1;
        size_t bytes0 = 0u, bytes1 = 0u;
        void *ref0 = NULL, *ref1 = NULL;

        if (kind == BK_MUL) {
            const size_t in_b = (size_t)d0 * 4u;
            bytes0 = (size_t)(2u * d0) * 4u;
            for (int s = 0; s < 2; s++) {
                st->in_a[s] = bvs_make_mtl(in_b);
                st->in_b[s] = bvs_make_mtl(in_b);
                st->out_0[s] = bvs_make_mtl(bytes0);
                if (!st->in_a[s] || !st->in_b[s] || !st->out_0[s]) {
                    vs_bigint_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            bvs_fill_rand((uint32_t *)st->in_a[VS_OURS].contents, d0, &rng);
            bvs_fill_rand((uint32_t *)st->in_b[VS_OURS].contents, d0, &rng);
            memcpy(st->in_a[VS_BASE].contents, st->in_a[VS_OURS].contents, in_b);
            memcpy(st->in_b[VS_BASE].contents, st->in_b[VS_OURS].contents, in_b);
            if (!bvs_vdsp_init(&st->vdsp, 2u * d0)) {
                vs_bigint_release(st);
                return BM_ERR_MEMORY;
            }
            st->has_vdsp = 1;
            if (!bvs_gcd_ntt_init(&st->ntt, 2u * d0)) {
                vs_bigint_release(st);
                return BM_ERR_MEMORY;
            }
            st->has_ntt = 1;
            ref0 = malloc(bytes0);
            if (ref0 == NULL) {
                vs_bigint_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_cpu_bigint_mul_u32(
                (const uint32_t *)st->in_a[VS_OURS].contents, d0,
                (const uint32_t *)st->in_b[VS_OURS].contents, d0,
                (uint32_t *)ref0, 1u, NULL, NULL);
            if (rc != BM_OK) {
                free(ref0);
                vs_bigint_release(st);
                return rc;
            }
            pair->bytes = (double)(2u * in_b + bytes0);
            const double N = (double)bvs_next_pow2(2u * d0);
            pair->flops = 3.0 * 15.0 * N * log2(N);
        } else if (kind == BK_DIVREM) {
            const uint32_t na = 2u * d0, nb = d0;
            const size_t ab = (size_t)na * 4u, bb = (size_t)nb * 4u;
            bytes0 = ab;
            bytes1 = bb;
            for (int s = 0; s < 2; s++) {
                st->in_a[s] = bvs_make_mtl(ab);
                st->in_b[s] = bvs_make_mtl(bb);
                st->out_0[s] = bvs_make_mtl(ab);
                st->out_1[s] = bvs_make_mtl(bb);
                if (!st->in_a[s] || !st->in_b[s] || !st->out_0[s] ||
                    !st->out_1[s]) {
                    vs_bigint_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            bvs_fill_rand((uint32_t *)st->in_a[VS_OURS].contents, na, &rng);
            bvs_fill_rand((uint32_t *)st->in_b[VS_OURS].contents, nb, &rng);
            ((uint32_t *)st->in_b[VS_OURS].contents)[nb - 1u] |= 0x80000000u;
            memcpy(st->in_a[VS_BASE].contents, st->in_a[VS_OURS].contents, ab);
            memcpy(st->in_b[VS_BASE].contents, st->in_b[VS_OURS].contents, bb);
            if (!bvs_div_ws_init(&st->div_ws, na, nb, 1)) {
                vs_bigint_release(st);
                return BM_ERR_MEMORY;
            }
            st->has_div_ws = 1;
            ref0 = malloc(bytes0);
            ref1 = malloc(bytes1);
            if (!ref0 || !ref1) {
                free(ref0);
                free(ref1);
                vs_bigint_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_cpu_bigint_divrem_u32(
                (const uint32_t *)st->in_a[VS_OURS].contents, na,
                (const uint32_t *)st->in_b[VS_OURS].contents, nb,
                (uint32_t *)ref0, (uint32_t *)ref1, NULL, NULL);
            if (rc != BM_OK) {
                free(ref0);
                free(ref1);
                vs_bigint_release(st);
                return rc;
            }
            pair->bytes = (double)(2u * (ab + bb));
            const double N = (double)bvs_next_pow2(2u * d0);
            pair->flops = 8.0 * 3.0 * 15.0 * N * log2(N);
        } else if (kind == BK_MODEXP512 || kind == BK_MODEXP2048) {
            bytes0 = (size_t)d0 * d1 * 4u;
            for (int s = 0; s < 2; s++) {
                st->in_a[s] = bvs_make_mtl(bytes0);
                st->in_b[s] = bvs_make_mtl(bytes0);
                st->in_c[s] = bvs_make_mtl(bytes0);
                st->out_0[s] = bvs_make_mtl(bytes0);
                if (!st->in_a[s] || !st->in_b[s] || !st->in_c[s] ||
                    !st->out_0[s]) {
                    vs_bigint_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            uint32_t *pa = (uint32_t *)st->in_a[VS_OURS].contents;
            uint32_t *pe = (uint32_t *)st->in_b[VS_OURS].contents;
            uint32_t *pm = (uint32_t *)st->in_c[VS_OURS].contents;
            bvs_fill_rand(pa, (size_t)d0 * d1, &rng);
            bvs_fill_rand(pe, (size_t)d0 * d1, &rng);
            bvs_fill_rand(pm, (size_t)d0 * d1, &rng);
            for (uint32_t i = 0u; i < d0; i++) {
                pm[(size_t)i * d1] |= 1u;
                pm[(size_t)i * d1 + d1 - 1u] |= 0x80000000u;
            }
            memcpy(st->in_a[VS_BASE].contents, pa, bytes0);
            memcpy(st->in_b[VS_BASE].contents, pe, bytes0);
            memcpy(st->in_c[VS_BASE].contents, pm, bytes0);
            ref0 = malloc(bytes0);
            if (!ref0) {
                vs_bigint_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_cpu_bigint_modexp_u32(pa, pe, pm, (uint32_t *)ref0, d0, d1,
                                          NULL, NULL);
            if (rc != BM_OK) {
                free(ref0);
                vs_bigint_release(st);
                return rc;
            }
            pair->bytes = (double)(bytes0 * 4u);
            const double K = (double)(d1 >> 1);
            pair->flops =
                (double)d0 * (double)(d1 * 32u) * 1.25 * (2.0 * K * K);
        } else if (kind == BK_GCD) {
            bytes0 = (size_t)d0 * d1 * 4u;
            for (int s = 0; s < 2; s++) {
                st->in_a[s] = bvs_make_mtl(bytes0);
                st->in_b[s] = bvs_make_mtl(bytes0);
                st->out_0[s] = bvs_make_mtl(bytes0);
                if (!st->in_a[s] || !st->in_b[s] || !st->out_0[s]) {
                    vs_bigint_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            bvs_fill_rand((uint32_t *)st->in_a[VS_OURS].contents,
                          (size_t)d0 * d1, &rng);
            bvs_fill_rand((uint32_t *)st->in_b[VS_OURS].contents,
                          (size_t)d0 * d1, &rng);
            memcpy(st->in_a[VS_BASE].contents, st->in_a[VS_OURS].contents,
                   bytes0);
            memcpy(st->in_b[VS_BASE].contents, st->in_b[VS_OURS].contents,
                   bytes0);
            ref0 = malloc(bytes0);
            if (!ref0) {
                vs_bigint_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_cpu_bigint_gcd_u32(
                (const uint32_t *)st->in_a[VS_OURS].contents,
                (const uint32_t *)st->in_b[VS_OURS].contents, (uint32_t *)ref0,
                NULL, d0, d1, NULL, NULL);
            if (rc != BM_OK) {
                free(ref0);
                vs_bigint_release(st);
                return rc;
            }
            pair->bytes = (double)(bytes0 * 3u);
            pair->flops = (double)d0 * (double)(d1 * 32u) * (double)d1;
        } else {
            // BK_PRIME: realistic random odd candidates + ~2% embedded primes
            const size_t ab = (size_t)d0 * d1 * 4u;
            bytes0 = (size_t)d0;
            for (int s = 0; s < 2; s++) {
                st->in_a[s] = bvs_make_mtl(ab);
                st->out_0[s] = bvs_make_mtl(bytes0);
                if (!st->in_a[s] || !st->out_0[s]) {
                    vs_bigint_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            uint32_t *pa = (uint32_t *)st->in_a[VS_OURS].contents;
            bvs_fill_rand(pa, (size_t)d0 * d1, &rng);
            for (uint32_t i = 0u; i < d0; i++) {
                pa[(size_t)i * d1] |= 1u;
                pa[(size_t)i * d1 + d1 - 1u] |= 0x80000000u;
            }
            // Generate 16 distinct genuine W-limb primes and scatter them across
            // ~2% of slots so both sides execute realistic multi-witness paths
            uint32_t primes[16][32];
            uint32_t n_found = 0u;
            for (uint32_t p = 0u; p < 16u; p++) {
                uint32_t cand[32];
                bvs_fill_rand(cand, d1, &rng);
                cand[0] |= 1u;
                cand[d1 - 1u] |= 0x80000000u;
                for (uint32_t step = 0u; step < 4096u; step++) {
                    uint8_t is_p = 0u;
                    if (bm_cpu_bigint_is_prime_u32(cand, &is_p, 1u, d1, 0u,
                                                   NULL, NULL) == BM_OK &&
                        is_p != 0u) {
                        memcpy(primes[n_found++], cand, (size_t)d1 * 4u);
                        break;
                    }
                    uint64_t c = 2ull;
                    for (uint32_t k = 0u; k < d1 && c; k++) {
                        c += cand[k];
                        cand[k] = (uint32_t)c;
                        c >>= 32;
                    }
                }
            }
            if (n_found > 0u) {
                for (uint32_t i = 0u; i < d0; i += 64u) {
                    memcpy(pa + (size_t)i * d1, primes[(i >> 6) % n_found],
                           (size_t)d1 * 4u);
                }
            }
            memcpy(st->in_a[VS_BASE].contents, pa, ab);
            ref0 = malloc(bytes0);
            if (!ref0) {
                vs_bigint_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_cpu_bigint_is_prime_u32(pa, (uint8_t *)ref0, d0, d1, 0u,
                                            NULL, NULL);
            if (rc != BM_OK) {
                free(ref0);
                vs_bigint_release(st);
                return rc;
            }
            pair->bytes = (double)(ab + bytes0);
            pair->flops = (double)d0 * (double)(d1 * 32u) * 4.0;
        }

        // Run ours once and verify
        rc = bvs_run_ours_once(st);
        if (rc != BM_OK) {
            free(ref0);
            free(ref1);
            vs_bigint_release(st);
            snprintf(message, message_size, "ours failed with status %d",
                     (int)rc);
            return rc;
        }
        if (request->corrupt == VS_OURS) {
            ((uint8_t *)st->out_0[VS_OURS].contents)[0] ^= 0xFFu;
        }
        pair->check_pass[VS_OURS] = bvs_verify_side(
            st, VS_OURS, ref0, ref1, bytes0, bytes1, pair->check[VS_OURS],
            sizeof pair->check[VS_OURS]);

        // Race baseline candidates and pick the fastest passing candidate
        if (kind == BK_MUL || kind == BK_DIVREM) {
            const char *names[2] = {
                kind == BK_MUL ? "vDSP_fft_zripD" : "gcd_vdsp_newton",
                kind == BK_MUL ? "gcd_ntt_10c" : "gcd_ntt_newton"};
            double med[2] = {1e30, 1e30};
            int ok[2] = {0, 0};
            for (int c = 0; c < 2; c++) {
                if (bvs_run_base_once(st, c) == BM_OK) {
                    char tmp[160];
                    ok[c] = bvs_verify_side(st, VS_BASE, ref0, ref1, bytes0,
                                            bytes1, tmp, sizeof tmp);
                    if (ok[c]) med[c] = bvs_trial_cand(st, c);
                }
            }
            int best = -1;
            for (int c = 0; c < 2; c++) {
                if (ok[c] && (best < 0 || med[c] < med[best])) best = c;
            }
            if (best < 0) best = 0;
            st->base_cand = best;
            snprintf(pair->base_call, sizeof pair->base_call, "%s",
                     names[best]);
            snprintf(pair->trials, sizeof pair->trials,
                     "%s=%.0fns %s=%.0fns", names[0], ok[0] ? med[0] : -1.0,
                     names[1], ok[1] ? med[1] : -1.0);
        } else {
            st->base_cand = 0;
            const char *bname = (kind == BK_MODEXP512)
                                    ? "gcd_cios512_10c"
                                    : ((kind == BK_MODEXP2048)
                                           ? "gcd_cios2048_10c"
                                           : ((kind == BK_GCD)
                                                  ? "gcd_stein_10c"
                                                  : "gcd_mr_10c"));
            snprintf(pair->base_call, sizeof pair->base_call, "%s", bname);
            double m0 = bvs_trial_cand(st, 0);
            snprintf(pair->trials, sizeof pair->trials, "%s=%.0fns", bname, m0);
        }

        // Run selected base once on clean outputs, apply --corrupt base if set,
        // and verify bit-exactness
        memset(st->out_0[VS_BASE].contents, 0x5A, bytes0);
        if (bytes1 > 0u) memset(st->out_1[VS_BASE].contents, 0x5A, bytes1);
        rc = bvs_run_base_once(st, st->base_cand);
        if (rc != BM_OK) {
            free(ref0);
            free(ref1);
            vs_bigint_release(st);
            return rc;
        }
        if (request->corrupt == VS_BASE) {
            ((uint8_t *)st->out_0[VS_BASE].contents)[0] ^= 0xFFu;
        }
        pair->check_pass[VS_BASE] = bvs_verify_side(
            st, VS_BASE, ref0, ref1, bytes0, bytes1, pair->check[VS_BASE],
            sizeof pair->check[VS_BASE]);

        free(ref0);
        free(ref1);

        // Choose calls per hot sample (~1 ms per sample, min 1)
        const uint64_t t0 = bm_cpu_now_ns();
        (void)bvs_run_ours_once(st);
        const uint64_t dt = bm_cpu_now_ns() - t0;
        uint32_t calls = 1u;
        if (dt > 0ull && dt < 250000ull) {
            calls = (uint32_t)(1000000ull / dt);
            if (calls < 1u) calls = 1u;
            if (calls > 32u) calls = 32u;
        }
        pair->state = st;
        pair->sample = vs_bigint_sample;
        pair->release = vs_bigint_release;
        pair->calls = calls;
        return BM_OK;
    }
}
