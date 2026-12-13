// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/fft.h>

#include "linalg_pool.h"

#define BM_FFT_PI 3.14159265358979323846264338327950288
#define BM_FFT_C8 0.70710678118654752440084436210484904f
#define BM_FFT_MAX_BYTES ((size_t)4u << 30)
#define BM_FFT_SPLIT_PAD 16u
#define BM_FFT_BAILEY_PAD 8u
#define BM_FFT_FACTOR_LO 32u

static pthread_once_t fft_p_cores_once = PTHREAD_ONCE_INIT;
static uint32_t fft_cached_p_cores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_FFT_MAX_THREADS) {
        cores = BM_FFT_MAX_THREADS;
    }
    fft_cached_p_cores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&fft_p_cores_once, detect_p_cores);
    return fft_cached_p_cores;
}

static int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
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

static bm_status desc_compute_bytes(const bm_fft_desc *desc, size_t *in_bytes,
                                    size_t *out_bytes)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->rank != 1u && desc->rank != 2u) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->kind != BM_FFT_C2C && desc->kind != BM_FFT_R2C &&
        desc->kind != BM_FFT_C2R) {
        return BM_ERR_ARG;
    }
    if (desc->dir != BM_FFT_FORWARD && desc->dir != BM_FFT_INVERSE) {
        return BM_ERR_ARG;
    }
    if (desc->scale != BM_FFT_SCALE_NONE && desc->scale != BM_FFT_SCALE_INV_N) {
        return BM_ERR_ARG;
    }

    size_t slice_in = 0u;
    size_t slice_out = 0u;
    if (desc->rank == 1u) {
        if (desc->n1 != 1u || !is_pow2_u32(desc->n0) ||
            desc->n0 < BM_FFT_MIN_1D || desc->n0 > BM_FFT_MAX_1D) {
            return BM_ERR_ARG;
        }
        if (desc->kind == BM_FFT_R2C) {
            if (desc->dir != BM_FFT_FORWARD) {
                return BM_ERR_ARG;
            }
            slice_in = (size_t)desc->n0 * sizeof(float);
            slice_out = ((size_t)(desc->n0 / 2u) + 1u) * sizeof(bm_cfloat);
        } else if (desc->kind == BM_FFT_C2R) {
            if (desc->dir != BM_FFT_INVERSE) {
                return BM_ERR_ARG;
            }
            slice_in = ((size_t)(desc->n0 / 2u) + 1u) * sizeof(bm_cfloat);
            slice_out = (size_t)desc->n0 * sizeof(float);
        } else {
            slice_in = (size_t)desc->n0 * sizeof(bm_cfloat);
            slice_out = slice_in;
        }
    } else {
        if (desc->kind != BM_FFT_C2C) {
            return BM_ERR_ARG;
        }
        if (!is_pow2_u32(desc->n0) || !is_pow2_u32(desc->n1) ||
            desc->n0 < BM_FFT_MIN_2D || desc->n0 > BM_FFT_MAX_2D ||
            desc->n1 < BM_FFT_MIN_2D || desc->n1 > BM_FFT_MAX_2D) {
            return BM_ERR_ARG;
        }
        size_t hw = 0u;
        if (mul_size_ovf((size_t)desc->n0, (size_t)desc->n1, &hw) ||
            mul_size_ovf(hw, sizeof(bm_cfloat), &slice_in)) {
            return BM_ERR_ARG;
        }
        slice_out = slice_in;
    }

    size_t tot_in = 0u;
    size_t tot_out = 0u;
    if (mul_size_ovf((size_t)desc->batch, slice_in, &tot_in) ||
        mul_size_ovf((size_t)desc->batch, slice_out, &tot_out)) {
        return BM_ERR_ARG;
    }
    if (tot_in > BM_FFT_MAX_BYTES || tot_out > BM_FFT_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    if (in_bytes != NULL) {
        *in_bytes = tot_in;
    }
    if (out_bytes != NULL) {
        *out_bytes = tot_out;
    }
    return BM_OK;
}

bm_status bm_fft_desc_check(const bm_fft_desc *desc)
{
    return desc_compute_bytes(desc, NULL, NULL);
}

size_t bm_fft_input_bytes(const bm_fft_desc *desc)
{
    size_t b = 0u;
    return desc_compute_bytes(desc, &b, NULL) == BM_OK ? b : 0u;
}

size_t bm_fft_output_bytes(const bm_fft_desc *desc)
{
    size_t b = 0u;
    return desc_compute_bytes(desc, NULL, &b) == BM_OK ? b : 0u;
}

// ---------------------------------------------------------------------------
// Precomputed 1D subplan (radix-8 / radix-4 Stockham, N in [8, 4096])
// ---------------------------------------------------------------------------

typedef struct fft_subplan {
    uint32_t n;
    uint32_t nstages;
    uint32_t rad[6];
    uint32_t tw_off[6];
    uint32_t inter_off[6];
    // For split4: packed per r as 8 floats [p=0..7] (rad==8) or 4 floats
    // [p=0..3] (rad==4) so each r loads all twiddles with 1-2 vld1q_f32
    // and uses ARM64 indexed-element FMA intrinsics.
    float *tw_re;
    float *tw_im;
    float *tw_inter; // populated when n <= 512 for interleaved FCMLA kernel
} fft_subplan;

static void subplan_free(fft_subplan *sp)
{
    free(sp->tw_re);
    free(sp->tw_im);
    free(sp->tw_inter);
    memset(sp, 0, sizeof *sp);
}

static bm_status subplan_init(fft_subplan *sp, uint32_t n, int inv,
                              int want_inter)
{
    memset(sp, 0, sizeof *sp);
    sp->n = n;
    uint32_t rem = (uint32_t)__builtin_ctz(n);
    uint32_t ns = 0u;
    while (rem > 0u) {
        if (rem == 4u) {
            sp->rad[ns++] = 4u;
            sp->rad[ns++] = 4u;
            rem = 0u;
        } else if (rem == 2u) {
            sp->rad[ns++] = 4u;
            rem = 0u;
        } else {
            sp->rad[ns++] = 8u;
            rem -= 3u;
        }
    }
    sp->nstages = ns;

    size_t total_split_tw = 0u;
    size_t total_inter_tw = 0u;
    uint32_t m = 1u;
    for (uint32_t st = 0u; st < ns; st++) {
        sp->tw_off[st] = (uint32_t)total_split_tw;
        sp->inter_off[st] = (uint32_t)total_inter_tw;
        if (st > 0u) {
            total_split_tw += (size_t)sp->rad[st] * m; // 8*m or 4*m
            total_inter_tw += (size_t)(sp->rad[st] - 1u) * m;
        }
        m *= sp->rad[st];
    }

    if (total_split_tw > 0u) {
        sp->tw_re = aligned_alloc64(total_split_tw * sizeof(float));
        sp->tw_im = aligned_alloc64(total_split_tw * sizeof(float));
        if (want_inter) {
            sp->tw_inter = aligned_alloc64(2u * total_inter_tw * sizeof(float));
        }
        if (sp->tw_re == NULL || sp->tw_im == NULL ||
            (want_inter && sp->tw_inter == NULL)) {
            subplan_free(sp);
            return BM_ERR_MEMORY;
        }

        const double sign = inv ? 1.0 : -1.0;
        m = 1u;
        size_t inter_off = 0u;
        for (uint32_t st = 0u; st < ns; st++) {
            uint32_t rad = sp->rad[st];
            if (st > 0u) {
                uint32_t off = sp->tw_off[st];
                uint32_t nsub = m * rad;
                for (uint32_t r = 0u; r < m; r++) {
                    float *pr = sp->tw_re + off + (size_t)r * rad;
                    float *pi = sp->tw_im + off + (size_t)r * rad;
                    pr[0] = 1.0f;
                    pi[0] = 0.0f;
                    for (uint32_t p = 1u; p < rad; p++) {
                        double ang = sign * 2.0 * BM_FFT_PI *
                                     (double)((uint64_t)p * r) / (double)nsub;
                        float c = (float)cos(ang);
                        float s = (float)sin(ang);
                        pr[p] = c;
                        pi[p] = s;
                        if (sp->tw_inter != NULL) {
                            size_t iidx = inter_off + (size_t)(p - 1u) * m + r;
                            sp->tw_inter[2u * iidx + 0u] = c;
                            sp->tw_inter[2u * iidx + 1u] = s;
                        }
                    }
                }
                inter_off += (size_t)(rad - 1u) * m;
            }
            m *= rad;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Four-Step Bailey twiddle table for large 1D N >= 8192 (N = N1 * N2)
// For N <= 65536: flat [N1][N2] split table.
// For N > 65536: factored exact two-table W_N^(k1*(hi*32 + lo)) = W_hi * W_lo.
// ---------------------------------------------------------------------------

typedef struct bailey_twiddles {
    uint32_t n1;
    uint32_t n2;
    int factored;
    float *flat_re; // [n1 * n2] when !factored
    float *flat_im;
    float *lo_re; // [n1 * 32] when factored
    float *lo_im;
    float *hi_re; // [n1 * (n2 / 32)] when factored
    float *hi_im;
} bailey_twiddles;

static void bailey_tw_free(bailey_twiddles *bt)
{
    free(bt->flat_re);
    free(bt->flat_im);
    free(bt->lo_re);
    free(bt->lo_im);
    free(bt->hi_re);
    free(bt->hi_im);
    memset(bt, 0, sizeof *bt);
}

static bm_status bailey_tw_init(bailey_twiddles *bt, uint32_t n1, uint32_t n2,
                                int inv)
{
    memset(bt, 0, sizeof *bt);
    bt->n1 = n1;
    bt->n2 = n2;
    const uint64_t N = (uint64_t)n1 * n2;
    const double sign = inv ? 1.0 : -1.0;

    if (N <= 65536ull) {
        bt->factored = 0;
        bt->flat_re = aligned_alloc64((size_t)N * sizeof(float));
        bt->flat_im = aligned_alloc64((size_t)N * sizeof(float));
        if (bt->flat_re == NULL || bt->flat_im == NULL) {
            bailey_tw_free(bt);
            return BM_ERR_MEMORY;
        }
        // Store in [n2/4][n1][4] order so each 4-col strip reads sequentially!
        for (uint32_t c0 = 0u; c0 < n2; c0 += 4u) {
            size_t base = (size_t)(c0 / 4u) * n1 * 4u;
            for (uint32_t k1 = 0u; k1 < n1; k1++) {
                for (uint32_t dc = 0u; dc < 4u; dc++) {
                    double ang = sign * 2.0 * BM_FFT_PI *
                                 (double)((uint64_t)k1 * (c0 + dc)) / (double)N;
                    size_t idx = base + (size_t)k1 * 4u + dc;
                    bt->flat_re[idx] = (float)cos(ang);
                    bt->flat_im[idx] = (float)sin(ang);
                }
            }
        }
    } else {
        bt->factored = 1;
        uint32_t hi_cnt = n2 / BM_FFT_FACTOR_LO;
        size_t lo_sz = (size_t)n1 * BM_FFT_FACTOR_LO;
        size_t hi_sz = (size_t)n1 * hi_cnt;
        bt->lo_re = aligned_alloc64(lo_sz * sizeof(float));
        bt->lo_im = aligned_alloc64(lo_sz * sizeof(float));
        bt->hi_re = aligned_alloc64(hi_sz * sizeof(float));
        bt->hi_im = aligned_alloc64(hi_sz * sizeof(float));
        if (!bt->lo_re || !bt->lo_im || !bt->hi_re || !bt->hi_im) {
            bailey_tw_free(bt);
            return BM_ERR_MEMORY;
        }
        // lo stored as [lo/4][n1][4] and hi stored as [hi][n1] for contiguous reads.
        for (uint32_t lo0 = 0u; lo0 < BM_FFT_FACTOR_LO; lo0 += 4u) {
            size_t base = (size_t)(lo0 / 4u) * n1 * 4u;
            for (uint32_t k1 = 0u; k1 < n1; k1++) {
                for (uint32_t dl = 0u; dl < 4u; dl++) {
                    double ang = sign * 2.0 * BM_FFT_PI *
                                 (double)((uint64_t)k1 * (lo0 + dl)) /
                                 (double)N;
                    size_t idx = base + (size_t)k1 * 4u + dl;
                    bt->lo_re[idx] = (float)cos(ang);
                    bt->lo_im[idx] = (float)sin(ang);
                }
            }
        }
        for (uint32_t hi = 0u; hi < hi_cnt; hi++) {
            size_t base = (size_t)hi * n1;
            for (uint32_t k1 = 0u; k1 < n1; k1++) {
                uint64_t prod = (uint64_t)k1 * (uint64_t)hi * BM_FFT_FACTOR_LO;
                double ang = sign * 2.0 * BM_FFT_PI * (double)prod / (double)N;
                bt->hi_re[base + k1] = (float)cos(ang);
                bt->hi_im[base + k1] = (float)sin(ang);
            }
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// CPU FFT Plan struct
// ---------------------------------------------------------------------------

struct bm_cpu_fft {
    bm_fft_desc desc;
    uint32_t threads;
    int inv;
    float inv_scale; // 1.0f or 1.0f / (n0 * n1)
    size_t slice_in_bytes;
    size_t slice_out_bytes;

    // 1D C2C (or M = N/2 sub-C2C for R2C/C2R):
    //   m <= 512: sub0 = subplan(m, want_inter=1)
    //   m in {1024, 2048, 4096}: DIF 8 x (m/8) -> sub0 = subplan(m/8), plus dif_tw
    //   m >= 8192: Four-Step Bailey n1 * n2 -> sub0 = subplan(n1), sub1 = subplan(n2), bailey_tw
    // 2D C2C (H x W):
    //   row (W): same strategy using row_sub0 / row_dif_tw
    //   col (H): col_sub0 = subplan(H) for 4-col parallel split4
    uint32_t core_n; // N for 1D C2C, N/2 for 1D R2C/C2R, W for 2D rows
    int core_mode;   // 0=inter_small, 1=dif8, 2=bailey
    fft_subplan sub0;
    fft_subplan sub1;
    fft_subplan col_sub; // 2D column subplan (H)
    float *dif_tw_re;    // [7 * (core_n / 8)] when core_mode == 1
    float *dif_tw_im;
    bailey_twiddles bailey;
    // R2C / C2R Hermitian twiddles W_N^k (for k = 0 .. N/4):
    float *herm_re;
    float *herm_im;

    pthread_mutex_t scratch_lock;
    int scratch_busy;
    void *cached_scratch;
    size_t cached_scratch_bytes;
};

static void pick_bailey_factors(uint32_t n, uint32_t *n1_out, uint32_t *n2_out)
{
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    uint32_t lg1 = lg / 2u;
    uint32_t lg2 = lg - lg1;
    *n1_out = 1u << lg1;
    *n2_out = 1u << lg2;
}

static bm_status init_core_1d(bm_cpu_fft *p, uint32_t m, int inv)
{
    p->core_n = m;
    if (m <= 512u) {
        p->core_mode = 0;
        return subplan_init(&p->sub0, m, inv, 1);
    }
    if (m <= 4096u) {
        p->core_mode = 1;
        uint32_t sub_m = m / 8u;
        bm_status st = subplan_init(&p->sub0, sub_m, inv, 0);
        if (st != BM_OK) {
            return st;
        }
        size_t tw_cnt = (size_t)7u * sub_m;
        p->dif_tw_re = aligned_alloc64(tw_cnt * sizeof(float));
        p->dif_tw_im = aligned_alloc64(tw_cnt * sizeof(float));
        if (p->dif_tw_re == NULL || p->dif_tw_im == NULL) {
            return BM_ERR_MEMORY;
        }
        const double sign = inv ? 1.0 : -1.0;
        for (uint32_t q = 1u; q < 8u; q++) {
            for (uint32_t j = 0u; j < sub_m; j++) {
                double ang = sign * 2.0 * BM_FFT_PI *
                             (double)((uint64_t)q * j) / (double)m;
                size_t idx = (size_t)(q - 1u) * sub_m + j;
                p->dif_tw_re[idx] = (float)cos(ang);
                p->dif_tw_im[idx] = (float)sin(ang);
            }
        }
        return BM_OK;
    }
    p->core_mode = 2;
    uint32_t n1 = 0u, n2 = 0u;
    pick_bailey_factors(m, &n1, &n2);
    bm_status st = subplan_init(&p->sub0, n1, inv, 0);
    if (st != BM_OK) {
        return st;
    }
    st = subplan_init(&p->sub1, n2, inv, 0);
    if (st != BM_OK) {
        return st;
    }
    return bailey_tw_init(&p->bailey, n1, n2, inv);
}

bm_status bm_cpu_fft_create(const bm_fft_desc *desc, uint32_t threads,
                            bm_cpu_fft **out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    size_t tot_in = 0u, tot_out = 0u;
    bm_status st = desc_compute_bytes(desc, &tot_in, &tot_out);
    if (st != BM_OK) {
        return st;
    }

    bm_cpu_fft *p = calloc(1u, sizeof *p);
    if (p == NULL) {
        return BM_ERR_MEMORY;
    }
    p->desc = *desc;
    uint32_t max_t = get_p_cores();
    if (threads == 0u || threads > max_t) {
        p->threads = max_t;
    } else {
        p->threads = threads;
    }
    p->inv = (desc->dir == BM_FFT_INVERSE) ? 1 : 0;
    double vol = (double)desc->n0 * (double)desc->n1;
    p->inv_scale = (desc->scale == BM_FFT_SCALE_INV_N) ? (float)(1.0 / vol)
                                                       : 1.0f;
    p->slice_in_bytes = tot_in / desc->batch;
    p->slice_out_bytes = tot_out / desc->batch;
    if (pthread_mutex_init(&p->scratch_lock, NULL) != 0) {
        free(p);
        return BM_ERR_MEMORY;
    }

    if (desc->rank == 1u) {
        uint32_t m =
            (desc->kind == BM_FFT_C2C) ? desc->n0 : (desc->n0 / 2u);
        st = init_core_1d(p, m, p->inv);
        if (st == BM_OK && desc->kind != BM_FFT_C2C) {
            uint32_t qn = desc->n0 / 4u + 1u;
            p->herm_re = aligned_alloc64((size_t)qn * sizeof(float));
            p->herm_im = aligned_alloc64((size_t)qn * sizeof(float));
            if (p->herm_re == NULL || p->herm_im == NULL) {
                st = BM_ERR_MEMORY;
            } else {
                // Store forward W_N^k = exp(-i * 2*pi*k / N); C2R uses conj.
                for (uint32_t k = 0u; k < qn; k++) {
                    double ang =
                        -2.0 * BM_FFT_PI * (double)k / (double)desc->n0;
                    p->herm_re[k] = (float)cos(ang);
                    p->herm_im[k] = (float)sin(ang);
                }
            }
        }
    } else {
        // 2D C2C: rows of length W = n1, columns of length H = n0
        st = init_core_1d(p, desc->n1, p->inv);
        if (st == BM_OK) {
            st = subplan_init(&p->col_sub, desc->n0, p->inv, 0);
        }
    }

    if (st != BM_OK) {
        bm_cpu_fft_free(p);
        return st;
    }
    *out = p;
    return BM_OK;
}

void bm_cpu_fft_free(bm_cpu_fft *plan)
{
    if (plan == NULL) {
        return;
    }
    subplan_free(&plan->sub0);
    subplan_free(&plan->sub1);
    subplan_free(&plan->col_sub);
    bailey_tw_free(&plan->bailey);
    free(plan->dif_tw_re);
    free(plan->dif_tw_im);
    free(plan->herm_re);
    free(plan->herm_im);
    free(plan->cached_scratch);
    pthread_mutex_destroy(&plan->scratch_lock);
    free(plan);
}

// ---------------------------------------------------------------------------
// Thread-safe scratch acquisition (zero-alloc steady state + TSan-safe fallback)
// ---------------------------------------------------------------------------

static void *acquire_scratch(bm_cpu_fft *p, size_t need, int *owned_out)
{
    *owned_out = 0;
    if (need == 0u) {
        return NULL;
    }
    pthread_mutex_lock(&p->scratch_lock);
    if (!p->scratch_busy) {
        if (p->cached_scratch_bytes < need) {
            void *grown = aligned_alloc64(need);
            if (grown == NULL) {
                pthread_mutex_unlock(&p->scratch_lock);
                return NULL;
            }
            free(p->cached_scratch);
            p->cached_scratch = grown;
            p->cached_scratch_bytes = need;
        }
        p->scratch_busy = 1;
        void *ptr = p->cached_scratch;
        pthread_mutex_unlock(&p->scratch_lock);
        return ptr;
    }
    pthread_mutex_unlock(&p->scratch_lock);
    void *tmp = aligned_alloc64(need);
    if (tmp != NULL) {
        *owned_out = 1;
    }
    return tmp;
}

static void release_scratch(bm_cpu_fft *p, void *ptr, int owned)
{
    if (ptr == NULL) {
        return;
    }
    if (owned) {
        free(ptr);
        return;
    }
    pthread_mutex_lock(&p->scratch_lock);
    p->scratch_busy = 0;
    pthread_mutex_unlock(&p->scratch_lock);
}

// ---------------------------------------------------------------------------
// ARM64 NEON butterfly primitives (split-complex 4-wide & interleaved FCMLA)
// ---------------------------------------------------------------------------

static inline void cmul4_split(float32x4_t ar, float32x4_t ai, float32x4_t br,
                               float32x4_t bi, float32x4_t *or_,
                               float32x4_t *oi_)
{
    *or_ = vmlsq_f32(vmulq_f32(ar, br), ai, bi);
    *oi_ = vmlaq_f32(vmulq_f32(ar, bi), ai, br);
}

static inline void transpose4x4_f32(float32x4_t a0, float32x4_t a1,
                                    float32x4_t a2, float32x4_t a3,
                                    float32x4_t *b0, float32x4_t *b1,
                                    float32x4_t *b2, float32x4_t *b3)
{
    float32x4x2_t t01 = vtrnq_f32(a0, a1);
    float32x4x2_t t23 = vtrnq_f32(a2, a3);
    *b0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
    *b1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
    *b2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
    *b3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
}

static inline void radix4_split4(
    int inv, float32x4_t x0r, float32x4_t x0i, float32x4_t x1r, float32x4_t x1i,
    float32x4_t x2r, float32x4_t x2i, float32x4_t x3r, float32x4_t x3i,
    float32x4_t *y0r, float32x4_t *y0i, float32x4_t *y1r, float32x4_t *y1i,
    float32x4_t *y2r, float32x4_t *y2i, float32x4_t *y3r, float32x4_t *y3i)
{
    float32x4_t a0r = vaddq_f32(x0r, x2r), a0i = vaddq_f32(x0i, x2i);
    float32x4_t a1r = vsubq_f32(x0r, x2r), a1i = vsubq_f32(x0i, x2i);
    float32x4_t a2r = vaddq_f32(x1r, x3r), a2i = vaddq_f32(x1i, x3i);
    float32x4_t a3r = vsubq_f32(x1r, x3r), a3i = vsubq_f32(x1i, x3i);
    *y0r = vaddq_f32(a0r, a2r);
    *y0i = vaddq_f32(a0i, a2i);
    *y2r = vsubq_f32(a0r, a2r);
    *y2i = vsubq_f32(a0i, a2i);
    if (!inv) {
        *y1r = vaddq_f32(a1r, a3i);
        *y1i = vsubq_f32(a1i, a3r);
        *y3r = vsubq_f32(a1r, a3i);
        *y3i = vaddq_f32(a1i, a3r);
    } else {
        *y1r = vsubq_f32(a1r, a3i);
        *y1i = vaddq_f32(a1i, a3r);
        *y3r = vaddq_f32(a1r, a3i);
        *y3i = vsubq_f32(a1i, a3r);
    }
}

static inline void radix8_split4(
    int inv, float32x4_t x0r, float32x4_t x0i, float32x4_t x1r, float32x4_t x1i,
    float32x4_t x2r, float32x4_t x2i, float32x4_t x3r, float32x4_t x3i,
    float32x4_t x4r, float32x4_t x4i, float32x4_t x5r, float32x4_t x5i,
    float32x4_t x6r, float32x4_t x6i, float32x4_t x7r, float32x4_t x7i,
    float32x4_t *y0r, float32x4_t *y0i, float32x4_t *y1r, float32x4_t *y1i,
    float32x4_t *y2r, float32x4_t *y2i, float32x4_t *y3r, float32x4_t *y3i,
    float32x4_t *y4r, float32x4_t *y4i, float32x4_t *y5r, float32x4_t *y5i,
    float32x4_t *y6r, float32x4_t *y6i, float32x4_t *y7r, float32x4_t *y7i)
{
    const float32x4_t c8 = vdupq_n_f32(BM_FFT_C8);
    float32x4_t a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i;
    float32x4_t b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i;
    radix4_split4(inv, x0r, x0i, x2r, x2i, x4r, x4i, x6r, x6i, &a0r, &a0i, &a1r,
                  &a1i, &a2r, &a2i, &a3r, &a3i);
    radix4_split4(inv, x1r, x1i, x3r, x3i, x5r, x5i, x7r, x7i, &b0r, &b0i, &b1r,
                  &b1i, &b2r, &b2i, &b3r, &b3i);

    *y0r = vaddq_f32(a0r, b0r);
    *y0i = vaddq_f32(a0i, b0i);
    *y4r = vsubq_f32(a0r, b0r);
    *y4i = vsubq_f32(a0i, b0i);
    if (!inv) {
        float32x4_t t1r = vmulq_f32(c8, vaddq_f32(b1r, b1i));
        float32x4_t t1i = vmulq_f32(c8, vsubq_f32(b1i, b1r));
        *y1r = vaddq_f32(a1r, t1r);
        *y1i = vaddq_f32(a1i, t1i);
        *y5r = vsubq_f32(a1r, t1r);
        *y5i = vsubq_f32(a1i, t1i);

        *y2r = vaddq_f32(a2r, b2i);
        *y2i = vsubq_f32(a2i, b2r);
        *y6r = vsubq_f32(a2r, b2i);
        *y6i = vaddq_f32(a2i, b2r);

        float32x4_t t3r = vmulq_f32(c8, vsubq_f32(b3i, b3r));
        float32x4_t t3i = vmulq_f32(c8, vnegq_f32(vaddq_f32(b3r, b3i)));
        *y3r = vaddq_f32(a3r, t3r);
        *y3i = vaddq_f32(a3i, t3i);
        *y7r = vsubq_f32(a3r, t3r);
        *y7i = vsubq_f32(a3i, t3i);
    } else {
        float32x4_t t1r = vmulq_f32(c8, vsubq_f32(b1r, b1i));
        float32x4_t t1i = vmulq_f32(c8, vaddq_f32(b1r, b1i));
        *y1r = vaddq_f32(a1r, t1r);
        *y1i = vaddq_f32(a1i, t1i);
        *y5r = vsubq_f32(a1r, t1r);
        *y5i = vsubq_f32(a1i, t1i);

        *y2r = vsubq_f32(a2r, b2i);
        *y2i = vaddq_f32(a2i, b2r);
        *y6r = vaddq_f32(a2r, b2i);
        *y6i = vsubq_f32(a2i, b2r);

        float32x4_t t3r = vmulq_f32(c8, vnegq_f32(vaddq_f32(b3r, b3i)));
        float32x4_t t3i = vmulq_f32(c8, vsubq_f32(b3r, b3i));
        *y3r = vaddq_f32(a3r, t3r);
        *y3i = vaddq_f32(a3i, t3i);
        *y7r = vsubq_f32(a3r, t3r);
        *y7i = vsubq_f32(a3i, t3i);
    }
}

static inline float32x4_t cmul_inter2(float32x4_t a, float32x4_t b)
{
    float32x4_t z = vdupq_n_f32(0.0f);
    z = vcmlaq_f32(z, a, b);
    z = vcmlaq_rot90_f32(z, a, b);
    return z;
}

static inline void r4_inter2(int inv, float32x4_t *x0, float32x4_t *x1,
                             float32x4_t *x2, float32x4_t *x3)
{
    float32x4_t a0 = vaddq_f32(*x0, *x2);
    float32x4_t a1 = vsubq_f32(*x0, *x2);
    float32x4_t a2 = vaddq_f32(*x1, *x3);
    float32x4_t a3 = vsubq_f32(*x1, *x3);
    *x0 = vaddq_f32(a0, a2);
    *x2 = vsubq_f32(a0, a2);
    if (!inv) {
        *x1 = vcaddq_rot270_f32(a1, a3);
        *x3 = vcaddq_rot90_f32(a1, a3);
    } else {
        *x1 = vcaddq_rot90_f32(a1, a3);
        *x3 = vcaddq_rot270_f32(a1, a3);
    }
}

static inline void r8_inter2(int inv, float32x4_t *x0, float32x4_t *x1,
                             float32x4_t *x2, float32x4_t *x3, float32x4_t *x4,
                             float32x4_t *x5, float32x4_t *x6, float32x4_t *x7)
{
    const float32x4_t w1 =
        !inv ? (float32x4_t){BM_FFT_C8, -BM_FFT_C8, BM_FFT_C8, -BM_FFT_C8}
             : (float32x4_t){BM_FFT_C8, BM_FFT_C8, BM_FFT_C8, BM_FFT_C8};
    const float32x4_t w3 =
        !inv ? (float32x4_t){-BM_FFT_C8, -BM_FFT_C8, -BM_FFT_C8, -BM_FFT_C8}
             : (float32x4_t){-BM_FFT_C8, BM_FFT_C8, -BM_FFT_C8, BM_FFT_C8};
    float32x4_t a0 = *x0, a1 = *x2, a2 = *x4, a3 = *x6;
    r4_inter2(inv, &a0, &a1, &a2, &a3);
    float32x4_t b0 = *x1, b1 = *x3, b2 = *x5, b3 = *x7;
    r4_inter2(inv, &b0, &b1, &b2, &b3);
    float32x4_t t1 = cmul_inter2(b1, w1);
    float32x4_t t3 = cmul_inter2(b3, w3);
    *x0 = vaddq_f32(a0, b0);
    *x4 = vsubq_f32(a0, b0);
    *x1 = vaddq_f32(a1, t1);
    *x5 = vsubq_f32(a1, t1);
    if (!inv) {
        *x2 = vcaddq_rot270_f32(a2, b2);
        *x6 = vcaddq_rot90_f32(a2, b2);
    } else {
        *x2 = vcaddq_rot90_f32(a2, b2);
        *x6 = vcaddq_rot270_f32(a2, b2);
    }
    *x3 = vaddq_f32(a3, t3);
    *x7 = vsubq_f32(a3, t3);
}

// ---------------------------------------------------------------------------
// Core A: 4-parallel Split-Complex Stockham FFT on [N][4] arrays (N <= 4096)
// Ping-pongs between (b0r, b0i) and (b1r, b1i); returns 0 if output is in b0,
// 1 if output is in b1.
// ---------------------------------------------------------------------------

#define CMUL4_IDX(ar, ai, wr, wi, idx, or_, oi_)                               \
    do {                                                                       \
        float32x4_t _ar = (ar), _ai = (ai);                                    \
        (or_) = vfmsq_laneq_f32(vmulq_laneq_f32(_ar, (wr), (idx)), _ai, (wi),  \
                                (idx));                                        \
        (oi_) = vfmaq_laneq_f32(vmulq_laneq_f32(_ar, (wi), (idx)), _ai, (wr),  \
                                (idx));                                        \
    } while (0)

#define STORE_SPLIT_OR_INTER(is_fused, do_sc, vsc, dr, di, out_i, out_st,      \
                             k_idx, vr, vi)                                    \
    do {                                                                       \
        float32x4_t _vr = (vr), _vi = (vi);                                    \
        if (is_fused) {                                                        \
            if (do_sc) {                                                       \
                _vr = vmulq_f32(_vr, (vsc));                                   \
                _vi = vmulq_f32(_vi, (vsc));                                   \
            }                                                                  \
            float32x4x2_t _p = {{_vr, _vi}};                                   \
            vst2q_f32((out_i) + 2u * ((size_t)(k_idx) * (out_st)), _p);        \
        } else {                                                               \
            vst1q_f32((dr) + (k_idx) * 4u, _vr);                               \
            vst1q_f32((di) + (k_idx) * 4u, _vi);                               \
        }                                                                      \
    } while (0)

static inline int fft_split4_exec(const fft_subplan *sp, int inv, float *b0r,
                                  float *b0i, float *b1r, float *b1i,
                                  int fused_out, float *out_inter,
                                  size_t out_cpx_stride, float out_scale)
{
    const uint32_t N = sp->n;
    float *sr = b0r, *si = b0i;
    float *dr = b1r, *di = b1i;
    uint32_t m = 1u;
    const int do_sc = (out_scale != 1.0f);
    const float32x4_t vsc = vdupq_n_f32(out_scale);

    for (uint32_t st = 0u; st < sp->nstages; st++) {
        const uint32_t rad = sp->rad[st];
        const uint32_t s = N / (m * rad);
        const int is_last = fused_out && (st + 1u == sp->nstages);
        if (rad == 8u) {
            if (st == 0u) {
                for (uint32_t j = 0u; j < s; j++) {
                    float32x4_t y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
                    float32x4_t y4r, y4i, y5r, y5i, y6r, y6i, y7r, y7i;
                    radix8_split4(
                        inv, vld1q_f32(sr + (j + 0u * s) * 4u),
                        vld1q_f32(si + (j + 0u * s) * 4u),
                        vld1q_f32(sr + (j + 1u * s) * 4u),
                        vld1q_f32(si + (j + 1u * s) * 4u),
                        vld1q_f32(sr + (j + 2u * s) * 4u),
                        vld1q_f32(si + (j + 2u * s) * 4u),
                        vld1q_f32(sr + (j + 3u * s) * 4u),
                        vld1q_f32(si + (j + 3u * s) * 4u),
                        vld1q_f32(sr + (j + 4u * s) * 4u),
                        vld1q_f32(si + (j + 4u * s) * 4u),
                        vld1q_f32(sr + (j + 5u * s) * 4u),
                        vld1q_f32(si + (j + 5u * s) * 4u),
                        vld1q_f32(sr + (j + 6u * s) * 4u),
                        vld1q_f32(si + (j + 6u * s) * 4u),
                        vld1q_f32(sr + (j + 7u * s) * 4u),
                        vld1q_f32(si + (j + 7u * s) * 4u), &y0r, &y0i, &y1r,
                        &y1i, &y2r, &y2i, &y3r, &y3i, &y4r, &y4i, &y5r, &y5i,
                        &y6r, &y6i, &y7r, &y7i);
                    uint32_t ob = j * 8u;
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 0u, y0r, y0i);
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 1u, y1r, y1i);
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 2u, y2r, y2i);
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 3u, y3r, y3i);
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 4u, y4r, y4i);
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 5u, y5r, y5i);
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 6u, y6r, y6i);
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 7u, y7r, y7i);
                }
            } else {
                const float *twr = sp->tw_re + sp->tw_off[st];
                const float *twi = sp->tw_im + sp->tw_off[st];
                for (uint32_t j = 0u; j < s; j++) {
                    uint32_t ob = j * 8u * m;
                    // r == 0: all twiddles are 1.0 + 0i (zero complex muls!)
                    {
                        float32x4_t y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
                        float32x4_t y4r, y4i, y5r, y5i, y6r, y6i, y7r, y7i;
                        radix8_split4(
                            inv, vld1q_f32(sr + (j + 0u * s) * m * 4u),
                            vld1q_f32(si + (j + 0u * s) * m * 4u),
                            vld1q_f32(sr + (j + 1u * s) * m * 4u),
                            vld1q_f32(si + (j + 1u * s) * m * 4u),
                            vld1q_f32(sr + (j + 2u * s) * m * 4u),
                            vld1q_f32(si + (j + 2u * s) * m * 4u),
                            vld1q_f32(sr + (j + 3u * s) * m * 4u),
                            vld1q_f32(si + (j + 3u * s) * m * 4u),
                            vld1q_f32(sr + (j + 4u * s) * m * 4u),
                            vld1q_f32(si + (j + 4u * s) * m * 4u),
                            vld1q_f32(sr + (j + 5u * s) * m * 4u),
                            vld1q_f32(si + (j + 5u * s) * m * 4u),
                            vld1q_f32(sr + (j + 6u * s) * m * 4u),
                            vld1q_f32(si + (j + 6u * s) * m * 4u),
                            vld1q_f32(sr + (j + 7u * s) * m * 4u),
                            vld1q_f32(si + (j + 7u * s) * m * 4u), &y0r, &y0i,
                            &y1r, &y1i, &y2r, &y2i, &y3r, &y3i, &y4r, &y4i,
                            &y5r, &y5i, &y6r, &y6i, &y7r, &y7i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 0u * m, y0r, y0i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 1u * m, y1r, y1i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 2u * m, y2r, y2i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 3u * m, y3r, y3i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 4u * m, y4r, y4i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 5u * m, y5r, y5i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 6u * m, y6r, y6i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 7u * m, y7r, y7i);
                    }
                    for (uint32_t r = 1u; r < m; r++) {
                        float32x4_t wr0 = vld1q_f32(twr + (size_t)r * 8u);
                        float32x4_t wi0 = vld1q_f32(twi + (size_t)r * 8u);
                        float32x4_t wr1 = vld1q_f32(twr + (size_t)r * 8u + 4u);
                        float32x4_t wi1 = vld1q_f32(twi + (size_t)r * 8u + 4u);
                        float32x4_t x0r = vld1q_f32(sr + ((j + 0u * s) * m + r) * 4u);
                        float32x4_t x0i = vld1q_f32(si + ((j + 0u * s) * m + r) * 4u);
                        float32x4_t x1r, x1i, x2r, x2i, x3r, x3i;
                        float32x4_t x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
                        CMUL4_IDX(vld1q_f32(sr + ((j + 1u * s) * m + r) * 4u),
                                   vld1q_f32(si + ((j + 1u * s) * m + r) * 4u),
                                   wr0, wi0, 1, x1r, x1i);
                        CMUL4_IDX(vld1q_f32(sr + ((j + 2u * s) * m + r) * 4u),
                                   vld1q_f32(si + ((j + 2u * s) * m + r) * 4u),
                                   wr0, wi0, 2, x2r, x2i);
                        CMUL4_IDX(vld1q_f32(sr + ((j + 3u * s) * m + r) * 4u),
                                   vld1q_f32(si + ((j + 3u * s) * m + r) * 4u),
                                   wr0, wi0, 3, x3r, x3i);
                        CMUL4_IDX(vld1q_f32(sr + ((j + 4u * s) * m + r) * 4u),
                                   vld1q_f32(si + ((j + 4u * s) * m + r) * 4u),
                                   wr1, wi1, 0, x4r, x4i);
                        CMUL4_IDX(vld1q_f32(sr + ((j + 5u * s) * m + r) * 4u),
                                   vld1q_f32(si + ((j + 5u * s) * m + r) * 4u),
                                   wr1, wi1, 1, x5r, x5i);
                        CMUL4_IDX(vld1q_f32(sr + ((j + 6u * s) * m + r) * 4u),
                                   vld1q_f32(si + ((j + 6u * s) * m + r) * 4u),
                                   wr1, wi1, 2, x6r, x6i);
                        CMUL4_IDX(vld1q_f32(sr + ((j + 7u * s) * m + r) * 4u),
                                   vld1q_f32(si + ((j + 7u * s) * m + r) * 4u),
                                   wr1, wi1, 3, x7r, x7i);
                        float32x4_t y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
                        float32x4_t y4r, y4i, y5r, y5i, y6r, y6i, y7r, y7i;
                        radix8_split4(inv, x0r, x0i, x1r, x1i, x2r, x2i, x3r,
                                      x3i, x4r, x4i, x5r, x5i, x6r, x6i, x7r,
                                      x7i, &y0r, &y0i, &y1r, &y1i, &y2r, &y2i,
                                      &y3r, &y3i, &y4r, &y4i, &y5r, &y5i, &y6r,
                                      &y6i, &y7r, &y7i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 0u * m + r, y0r, y0i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 1u * m + r, y1r, y1i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 2u * m + r, y2r, y2i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 3u * m + r, y3r, y3i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 4u * m + r, y4r, y4i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 5u * m + r, y5r, y5i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 6u * m + r, y6r, y6i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 7u * m + r, y7r, y7i);
                    }
                }
            }
        } else {
            // rad == 4
            if (st == 0u) {
                for (uint32_t j = 0u; j < s; j++) {
                    float32x4_t y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
                    radix4_split4(
                        inv, vld1q_f32(sr + (j + 0u * s) * 4u),
                        vld1q_f32(si + (j + 0u * s) * 4u),
                        vld1q_f32(sr + (j + 1u * s) * 4u),
                        vld1q_f32(si + (j + 1u * s) * 4u),
                        vld1q_f32(sr + (j + 2u * s) * 4u),
                        vld1q_f32(si + (j + 2u * s) * 4u),
                        vld1q_f32(sr + (j + 3u * s) * 4u),
                        vld1q_f32(si + (j + 3u * s) * 4u), &y0r, &y0i, &y1r,
                        &y1i, &y2r, &y2i, &y3r, &y3i);
                    uint32_t ob = j * 4u;
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 0u, y0r, y0i);
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 1u, y1r, y1i);
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 2u, y2r, y2i);
                    STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 3u, y3r, y3i);
                }
            } else {
                const float *twr = sp->tw_re + sp->tw_off[st];
                const float *twi = sp->tw_im + sp->tw_off[st];
                for (uint32_t j = 0u; j < s; j++) {
                    uint32_t ob = j * 4u * m;
                    {
                        float32x4_t y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
                        radix4_split4(
                            inv, vld1q_f32(sr + (j + 0u * s) * m * 4u),
                            vld1q_f32(si + (j + 0u * s) * m * 4u),
                            vld1q_f32(sr + (j + 1u * s) * m * 4u),
                            vld1q_f32(si + (j + 1u * s) * m * 4u),
                            vld1q_f32(sr + (j + 2u * s) * m * 4u),
                            vld1q_f32(si + (j + 2u * s) * m * 4u),
                            vld1q_f32(sr + (j + 3u * s) * m * 4u),
                            vld1q_f32(si + (j + 3u * s) * m * 4u), &y0r, &y0i,
                            &y1r, &y1i, &y2r, &y2i, &y3r, &y3i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 0u * m, y0r, y0i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 1u * m, y1r, y1i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 2u * m, y2r, y2i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 3u * m, y3r, y3i);
                    }
                    for (uint32_t r = 1u; r < m; r++) {
                        float32x4_t wr0 = vld1q_f32(twr + (size_t)r * 4u);
                        float32x4_t wi0 = vld1q_f32(twi + (size_t)r * 4u);
                        float32x4_t x0r = vld1q_f32(sr + ((j + 0u * s) * m + r) * 4u);
                        float32x4_t x0i = vld1q_f32(si + ((j + 0u * s) * m + r) * 4u);
                        float32x4_t x1r, x1i, x2r, x2i, x3r, x3i;
                        CMUL4_IDX(vld1q_f32(sr + ((j + 1u * s) * m + r) * 4u),
                                   vld1q_f32(si + ((j + 1u * s) * m + r) * 4u),
                                   wr0, wi0, 1, x1r, x1i);
                        CMUL4_IDX(vld1q_f32(sr + ((j + 2u * s) * m + r) * 4u),
                                   vld1q_f32(si + ((j + 2u * s) * m + r) * 4u),
                                   wr0, wi0, 2, x2r, x2i);
                        CMUL4_IDX(vld1q_f32(sr + ((j + 3u * s) * m + r) * 4u),
                                   vld1q_f32(si + ((j + 3u * s) * m + r) * 4u),
                                   wr0, wi0, 3, x3r, x3i);
                        float32x4_t y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
                        radix4_split4(inv, x0r, x0i, x1r, x1i, x2r, x2i, x3r,
                                      x3i, &y0r, &y0i, &y1r, &y1i, &y2r, &y2i,
                                      &y3r, &y3i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 0u * m + r, y0r, y0i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 1u * m + r, y1r, y1i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 2u * m + r, y2r, y2i);
                        STORE_SPLIT_OR_INTER(is_last, do_sc, vsc, dr, di, out_inter, out_cpx_stride, ob + 3u * m + r, y3r, y3i);
                    }
                }
            }
        }
        m *= rad;
        float *tr = sr;
        sr = dr;
        dr = tr;
        float *ti = si;
        si = di;
        di = ti;
    }
    return (int)(sp->nstages & 1u);
}

static int fft_split4_run(const fft_subplan *sp, int inv, float *b0r,
                          float *b0i, float *b1r, float *b1i)
{
    return inv ? fft_split4_exec(sp, 1, b0r, b0i, b1r, b1i, 0, NULL, 0u, 1.0f)
               : fft_split4_exec(sp, 0, b0r, b0i, b1r, b1i, 0, NULL, 0u, 1.0f);
}

static void fft_split4_run_to_inter(const fft_subplan *sp, int inv, float *b0r,
                                    float *b0i, float *b1r, float *b1i,
                                    float *out_inter, size_t out_cpx_stride,
                                    float out_scale)
{
    if (inv) {
        fft_split4_exec(sp, 1, b0r, b0i, b1r, b1i, 1, out_inter, out_cpx_stride,
                        out_scale);
    } else {
        fft_split4_exec(sp, 0, b0r, b0i, b1r, b1i, 1, out_inter, out_cpx_stride,
                        out_scale);
    }
}

// ---------------------------------------------------------------------------
// Core B: Single-slice interleaved FCMLA Stockham FFT (N in [8, 512])
// Supports in-place (in == out) and optional output scale.
// ---------------------------------------------------------------------------

static void fft8_inter(int inv, const float *in, float *out, float scale)
{
    bm_cfloat x[8];
    memcpy(x, in, sizeof x);
    // Even 4-pt (x0, x2, x4, x6) and odd 4-pt (x1, x3, x5, x7)
    float sgn = inv ? 1.0f : -1.0f;
    float e0r = x[0].re + x[4].re, e0i = x[0].im + x[4].im;
    float e1r = x[0].re - x[4].re, e1i = x[0].im - x[4].im;
    float e2r = x[2].re + x[6].re, e2i = x[2].im + x[6].im;
    float e3r = x[2].re - x[6].re, e3i = x[2].im - x[6].im;
    float a0r = e0r + e2r, a0i = e0i + e2i;
    float a2r = e0r - e2r, a2i = e0i - e2i;
    float a1r = e1r - sgn * e3i, a1i = e1i + sgn * e3r;
    float a3r = e1r + sgn * e3i, a3i = e1i - sgn * e3r;

    float o0r = x[1].re + x[5].re, o0i = x[1].im + x[5].im;
    float o1r = x[1].re - x[5].re, o1i = x[1].im - x[5].im;
    float o2r = x[3].re + x[7].re, o2i = x[3].im + x[7].im;
    float o3r = x[3].re - x[7].re, o3i = x[3].im - x[7].im;
    float b0r = o0r + o2r, b0i = o0i + o2i;
    float b2r = o0r - o2r, b2i = o0i - o2i;
    float b1r = o1r - sgn * o3i, b1i = o1i + sgn * o3r;
    float b3r = o1r + sgn * o3i, b3i = o1i - sgn * o3r;

    float t1r = BM_FFT_C8 * (b1r - sgn * b1i);
    float t1i = BM_FFT_C8 * (b1i + sgn * b1r);
    float t2r = -sgn * b2i, t2i = sgn * b2r;
    float t3r = BM_FFT_C8 * (-b3r - sgn * b3i);
    float t3i = BM_FFT_C8 * (-b3i + sgn * b3r);

    bm_cfloat y[8] = {
        {(a0r + b0r) * scale, (a0i + b0i) * scale},
        {(a1r + t1r) * scale, (a1i + t1i) * scale},
        {(a2r + t2r) * scale, (a2i + t2i) * scale},
        {(a3r + t3r) * scale, (a3i + t3i) * scale},
        {(a0r - b0r) * scale, (a0i - b0i) * scale},
        {(a1r - t1r) * scale, (a1i - t1i) * scale},
        {(a2r - t2r) * scale, (a2i - t2i) * scale},
        {(a3r - t3r) * scale, (a3i - t3i) * scale},
    };
    memcpy(out, y, sizeof y);
}

static inline void fft_inter_small_exec(const fft_subplan *sp, int inv,
                                        const float *in, float *out,
                                        float scale)
{
    const uint32_t N = sp->n;
    if (N == 8u) {
        fft8_inter(inv, in, out, scale);
        return;
    }
    // Max N == 512 -> 1024 floats = 4 KiB per buffer (<= 8 KiB stack total).
    float buf0[2u * 512u + 16u] __attribute__((aligned(64)));
    float buf1[2u * 512u + 16u] __attribute__((aligned(64)));

    // Stage 0 reads `in` and writes buf0 (always safe even when in == out!).
    uint32_t rad0 = sp->rad[0];
    uint32_t s0 = N / rad0;
    if (rad0 == 8u) {
        for (uint32_t j = 0u; j < s0; j += 2u) {
            float32x4_t v0 = vld1q_f32(in + 2u * (j + 0u * s0));
            float32x4_t v1 = vld1q_f32(in + 2u * (j + 1u * s0));
            float32x4_t v2 = vld1q_f32(in + 2u * (j + 2u * s0));
            float32x4_t v3 = vld1q_f32(in + 2u * (j + 3u * s0));
            float32x4_t v4 = vld1q_f32(in + 2u * (j + 4u * s0));
            float32x4_t v5 = vld1q_f32(in + 2u * (j + 5u * s0));
            float32x4_t v6 = vld1q_f32(in + 2u * (j + 6u * s0));
            float32x4_t v7 = vld1q_f32(in + 2u * (j + 7u * s0));
            r8_inter2(inv, &v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7);
            float *o0 = buf0 + 2u * (j * 8u);
            float *o1 = buf0 + 2u * ((j + 1u) * 8u);
            vst1q_f32(o0 + 0u, vcombine_f32(vget_low_f32(v0), vget_low_f32(v1)));
            vst1q_f32(o0 + 4u, vcombine_f32(vget_low_f32(v2), vget_low_f32(v3)));
            vst1q_f32(o0 + 8u, vcombine_f32(vget_low_f32(v4), vget_low_f32(v5)));
            vst1q_f32(o0 + 12u, vcombine_f32(vget_low_f32(v6), vget_low_f32(v7)));
            vst1q_f32(o1 + 0u, vcombine_f32(vget_high_f32(v0), vget_high_f32(v1)));
            vst1q_f32(o1 + 4u, vcombine_f32(vget_high_f32(v2), vget_high_f32(v3)));
            vst1q_f32(o1 + 8u, vcombine_f32(vget_high_f32(v4), vget_high_f32(v5)));
            vst1q_f32(o1 + 12u, vcombine_f32(vget_high_f32(v6), vget_high_f32(v7)));
        }
    } else {
        for (uint32_t j = 0u; j < s0; j += 2u) {
            float32x4_t v0 = vld1q_f32(in + 2u * (j + 0u * s0));
            float32x4_t v1 = vld1q_f32(in + 2u * (j + 1u * s0));
            float32x4_t v2 = vld1q_f32(in + 2u * (j + 2u * s0));
            float32x4_t v3 = vld1q_f32(in + 2u * (j + 3u * s0));
            r4_inter2(inv, &v0, &v1, &v2, &v3);
            float *o0 = buf0 + 2u * (j * 4u);
            float *o1 = buf0 + 2u * ((j + 1u) * 4u);
            vst1q_f32(o0 + 0u, vcombine_f32(vget_low_f32(v0), vget_low_f32(v1)));
            vst1q_f32(o0 + 4u, vcombine_f32(vget_low_f32(v2), vget_low_f32(v3)));
            vst1q_f32(o1 + 0u, vcombine_f32(vget_high_f32(v0), vget_high_f32(v1)));
            vst1q_f32(o1 + 4u, vcombine_f32(vget_high_f32(v2), vget_high_f32(v3)));
        }
    }

    float *src = buf0;
    float *dst = buf1;
    uint32_t m = rad0;
    const float32x4_t vsc = vdupq_n_f32(scale);
    const int do_scale = (scale != 1.0f);

    for (uint32_t st = 1u; st < sp->nstages; st++) {
        const uint32_t rad = sp->rad[st];
        const uint32_t s = N / (m * rad);
        const float *tw = sp->tw_inter + 2u * sp->inter_off[st];
        const int is_last = (st + 1u == sp->nstages);
        float *out_p = is_last ? out : dst;

        if (rad == 8u) {
            for (uint32_t j = 0u; j < s; j++) {
                float *ob = out_p + 2u * (j * 8u * m);
                for (uint32_t r = 0u; r < m; r += 2u) {
                    float32x4_t v0 = vld1q_f32(src + 2u * ((j + 0u * s) * m + r));
                    float32x4_t v1 = cmul_inter2(vld1q_f32(src + 2u * ((j + 1u * s) * m + r)),
                                                 vld1q_f32(tw + 2u * (0u * m + r)));
                    float32x4_t v2 = cmul_inter2(vld1q_f32(src + 2u * ((j + 2u * s) * m + r)),
                                                 vld1q_f32(tw + 2u * (1u * m + r)));
                    float32x4_t v3 = cmul_inter2(vld1q_f32(src + 2u * ((j + 3u * s) * m + r)),
                                                 vld1q_f32(tw + 2u * (2u * m + r)));
                    float32x4_t v4 = cmul_inter2(vld1q_f32(src + 2u * ((j + 4u * s) * m + r)),
                                                 vld1q_f32(tw + 2u * (3u * m + r)));
                    float32x4_t v5 = cmul_inter2(vld1q_f32(src + 2u * ((j + 5u * s) * m + r)),
                                                 vld1q_f32(tw + 2u * (4u * m + r)));
                    float32x4_t v6 = cmul_inter2(vld1q_f32(src + 2u * ((j + 6u * s) * m + r)),
                                                 vld1q_f32(tw + 2u * (5u * m + r)));
                    float32x4_t v7 = cmul_inter2(vld1q_f32(src + 2u * ((j + 7u * s) * m + r)),
                                                 vld1q_f32(tw + 2u * (6u * m + r)));
                    r8_inter2(inv, &v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7);
                    if (is_last && do_scale) {
                        v0 = vmulq_f32(v0, vsc);
                        v1 = vmulq_f32(v1, vsc);
                        v2 = vmulq_f32(v2, vsc);
                        v3 = vmulq_f32(v3, vsc);
                        v4 = vmulq_f32(v4, vsc);
                        v5 = vmulq_f32(v5, vsc);
                        v6 = vmulq_f32(v6, vsc);
                        v7 = vmulq_f32(v7, vsc);
                    }
                    vst1q_f32(ob + 2u * (0u * m + r), v0);
                    vst1q_f32(ob + 2u * (1u * m + r), v1);
                    vst1q_f32(ob + 2u * (2u * m + r), v2);
                    vst1q_f32(ob + 2u * (3u * m + r), v3);
                    vst1q_f32(ob + 2u * (4u * m + r), v4);
                    vst1q_f32(ob + 2u * (5u * m + r), v5);
                    vst1q_f32(ob + 2u * (6u * m + r), v6);
                    vst1q_f32(ob + 2u * (7u * m + r), v7);
                }
            }
        } else {
            for (uint32_t j = 0u; j < s; j++) {
                float *ob = out_p + 2u * (j * 4u * m);
                for (uint32_t r = 0u; r < m; r += 2u) {
                    float32x4_t v0 = vld1q_f32(src + 2u * ((j + 0u * s) * m + r));
                    float32x4_t v1 = cmul_inter2(vld1q_f32(src + 2u * ((j + 1u * s) * m + r)),
                                                 vld1q_f32(tw + 2u * (0u * m + r)));
                    float32x4_t v2 = cmul_inter2(vld1q_f32(src + 2u * ((j + 2u * s) * m + r)),
                                                 vld1q_f32(tw + 2u * (1u * m + r)));
                    float32x4_t v3 = cmul_inter2(vld1q_f32(src + 2u * ((j + 3u * s) * m + r)),
                                                 vld1q_f32(tw + 2u * (2u * m + r)));
                    r4_inter2(inv, &v0, &v1, &v2, &v3);
                    if (is_last && do_scale) {
                        v0 = vmulq_f32(v0, vsc);
                        v1 = vmulq_f32(v1, vsc);
                        v2 = vmulq_f32(v2, vsc);
                        v3 = vmulq_f32(v3, vsc);
                    }
                    vst1q_f32(ob + 2u * (0u * m + r), v0);
                    vst1q_f32(ob + 2u * (1u * m + r), v1);
                    vst1q_f32(ob + 2u * (2u * m + r), v2);
                    vst1q_f32(ob + 2u * (3u * m + r), v3);
                }
            }
        }
        m *= rad;
        float *t = src;
        src = dst;
        dst = t;
    }
}

static void fft_inter_small(const fft_subplan *sp, int inv, const float *in,
                            float *out, float scale)
{
    if (inv) {
        fft_inter_small_exec(sp, 1, in, out, scale);
    } else {
        fft_inter_small_exec(sp, 0, in, out, scale);
    }
}

// ---------------------------------------------------------------------------
// Core C: Single-slice DIF 8 x (N/8) for N in {1024, 2048, 4096}
// Uses 4-parallel split4 on p=0..3 and p=4..7 (L1D-hot, zero 4 KiB aliasing).
// Caller supplies scratch of 6 * (M*4 + BM_FFT_SPLIT_PAD) floats (<= 49.5 KiB).
// ---------------------------------------------------------------------------

static size_t dif8_scratch_floats(uint32_t n)
{
    uint32_t m = n / 8u;
    return (size_t)6u * ((size_t)m * 4u + BM_FFT_SPLIT_PAD);
}

static void fft_dif8_1d(const bm_cpu_fft *p, const float *in, float *out,
                        float scale, float *scratch)
{
    const uint32_t N = p->core_n;
    const uint32_t M = N / 8u;
    const size_t stride = (size_t)M * 4u + BM_FFT_SPLIT_PAD;
    float *subA_r = scratch + 0u * stride;
    float *subA_i = scratch + 1u * stride;
    float *subB_r = scratch + 2u * stride;
    float *subB_i = scratch + 3u * stride;
    float *tmp_r = scratch + 4u * stride;
    float *tmp_i = scratch + 5u * stride;
    const int inv = p->inv;

    // Step 1: radix-8 DIF splits in[N] -> subA[M][4] (p=0..3) & subB[M][4] (p=4..7)
    for (uint32_t j = 0u; j < M; j += 4u) {
        float32x4x2_t x0 = vld2q_f32(in + 2u * (j + 0u * M));
        float32x4x2_t x1 = vld2q_f32(in + 2u * (j + 1u * M));
        float32x4x2_t x2 = vld2q_f32(in + 2u * (j + 2u * M));
        float32x4x2_t x3 = vld2q_f32(in + 2u * (j + 3u * M));
        float32x4x2_t x4 = vld2q_f32(in + 2u * (j + 4u * M));
        float32x4x2_t x5 = vld2q_f32(in + 2u * (j + 5u * M));
        float32x4x2_t x6 = vld2q_f32(in + 2u * (j + 6u * M));
        float32x4x2_t x7 = vld2q_f32(in + 2u * (j + 7u * M));
        float32x4_t y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
        float32x4_t y4r, y4i, y5r, y5i, y6r, y6i, y7r, y7i;
        if (!inv) {
            radix8_split4(0, x0.val[0], x0.val[1], x1.val[0], x1.val[1],
                          x2.val[0], x2.val[1], x3.val[0], x3.val[1], x4.val[0],
                          x4.val[1], x5.val[0], x5.val[1], x6.val[0], x6.val[1],
                          x7.val[0], x7.val[1], &y0r, &y0i, &y1r, &y1i, &y2r,
                          &y2i, &y3r, &y3i, &y4r, &y4i, &y5r, &y5i, &y6r, &y6i,
                          &y7r, &y7i);
        } else {
            radix8_split4(1, x0.val[0], x0.val[1], x1.val[0], x1.val[1],
                          x2.val[0], x2.val[1], x3.val[0], x3.val[1], x4.val[0],
                          x4.val[1], x5.val[0], x5.val[1], x6.val[0], x6.val[1],
                          x7.val[0], x7.val[1], &y0r, &y0i, &y1r, &y1i, &y2r,
                          &y2i, &y3r, &y3i, &y4r, &y4i, &y5r, &y5i, &y6r, &y6i,
                          &y7r, &y7i);
        }
        // Apply DIF twiddles W_N^(p*j) for p=1..7
        const float *tr = p->dif_tw_re;
        const float *ti = p->dif_tw_im;
        cmul4_split(y1r, y1i, vld1q_f32(tr + 0u * M + j),
                    vld1q_f32(ti + 0u * M + j), &y1r, &y1i);
        cmul4_split(y2r, y2i, vld1q_f32(tr + 1u * M + j),
                    vld1q_f32(ti + 1u * M + j), &y2r, &y2i);
        cmul4_split(y3r, y3i, vld1q_f32(tr + 2u * M + j),
                    vld1q_f32(ti + 2u * M + j), &y3r, &y3i);
        cmul4_split(y4r, y4i, vld1q_f32(tr + 3u * M + j),
                    vld1q_f32(ti + 3u * M + j), &y4r, &y4i);
        cmul4_split(y5r, y5i, vld1q_f32(tr + 4u * M + j),
                    vld1q_f32(ti + 4u * M + j), &y5r, &y5i);
        cmul4_split(y6r, y6i, vld1q_f32(tr + 5u * M + j),
                    vld1q_f32(ti + 5u * M + j), &y6r, &y6i);
        cmul4_split(y7r, y7i, vld1q_f32(tr + 6u * M + j),
                    vld1q_f32(ti + 6u * M + j), &y7r, &y7i);

        float32x4_t b0, b1, b2, b3;
        transpose4x4_f32(y0r, y1r, y2r, y3r, &b0, &b1, &b2, &b3);
        vst1q_f32(subA_r + (j + 0u) * 4u, b0);
        vst1q_f32(subA_r + (j + 1u) * 4u, b1);
        vst1q_f32(subA_r + (j + 2u) * 4u, b2);
        vst1q_f32(subA_r + (j + 3u) * 4u, b3);
        transpose4x4_f32(y0i, y1i, y2i, y3i, &b0, &b1, &b2, &b3);
        vst1q_f32(subA_i + (j + 0u) * 4u, b0);
        vst1q_f32(subA_i + (j + 1u) * 4u, b1);
        vst1q_f32(subA_i + (j + 2u) * 4u, b2);
        vst1q_f32(subA_i + (j + 3u) * 4u, b3);

        transpose4x4_f32(y4r, y5r, y6r, y7r, &b0, &b1, &b2, &b3);
        vst1q_f32(subB_r + (j + 0u) * 4u, b0);
        vst1q_f32(subB_r + (j + 1u) * 4u, b1);
        vst1q_f32(subB_r + (j + 2u) * 4u, b2);
        vst1q_f32(subB_r + (j + 3u) * 4u, b3);
        transpose4x4_f32(y4i, y5i, y6i, y7i, &b0, &b1, &b2, &b3);
        vst1q_f32(subB_i + (j + 0u) * 4u, b0);
        vst1q_f32(subB_i + (j + 1u) * 4u, b1);
        vst1q_f32(subB_i + (j + 2u) * 4u, b2);
        vst1q_f32(subB_i + (j + 3u) * 4u, b3);
    }

    // Step 2: 4-parallel M-pt FFT on subA (p=0..3) and subB (p=4..7),
    // fusing final scale + vst2q directly into out[8*k + 0..3 / 4..7]!
    fft_split4_run_to_inter(&p->sub0, inv, subA_r, subA_i, tmp_r, tmp_i, out,
                            8u, scale);
    fft_split4_run_to_inter(&p->sub0, inv, subB_r, subB_i, tmp_r, tmp_i,
                            out + 8u, 8u, scale);
}

static void run_single_small_or_dif(const bm_cpu_fft *p, const float *in,
                                    float *out, float scale, float *worker_tmp)
{
    if (p->core_mode == 0) {
        fft_inter_small(&p->sub0, p->inv, in, out, scale);
    } else {
        fft_dif8_1d(p, in, out, scale, worker_tmp);
    }
}

// ---------------------------------------------------------------------------
// Core D: 10-Core Cache-Blocked Four-Step Bailey (N = N1 * N2 >= 8192)
// Uses padded intermediate stride (N2 + BM_FFT_BAILEY_PAD) to avoid 4 KiB
// L1D aliasing, and per-chunk worker scratch from the shared scratch buffer.
// ---------------------------------------------------------------------------

static size_t bailey_worker_floats(uint32_t n1, uint32_t n2)
{
    uint32_t nmax = n1 > n2 ? n1 : n2;
    // Allow 8-column (2x4) blocking when nmax <= 1024 (64 KiB, fits L1D).
    size_t mult = (nmax <= 1024u) ? 6u : 4u;
    return mult * ((size_t)nmax * 4u + BM_FFT_SPLIT_PAD);
}

static void bailey_pass1_cols(const bm_cpu_fft *p, const float *in,
                              bm_cfloat *tmp, uint32_t tmp_ld, uint32_t c_begin,
                              uint32_t c_end, float *wbuf)
{
    const uint32_t n1 = p->bailey.n1;
    const uint32_t n2 = p->bailey.n2;
    const size_t st = (size_t)n1 * 4u + BM_FFT_SPLIT_PAD;
    float *b0r = wbuf + 0u * st;
    float *b0i = wbuf + 1u * st;
    float *b1r = wbuf + 2u * st;
    float *b1i = wbuf + 3u * st;

    uint32_t c0 = c_begin;
    // 8-column (64-byte full cache-line) blocked pass when n1 <= 1024
    if (n1 <= 1024u) {
        float *c0r = wbuf + 4u * st;
        float *c0i = wbuf + 5u * st;
        for (; c0 + 8u <= c_end; c0 += 8u) {
            for (uint32_t n1i = 0u; n1i < n1; n1i++) {
                const float *row = in + 2u * ((size_t)n1i * n2 + c0);
                float32x4x2_t v0 = vld2q_f32(row);
                float32x4x2_t v1 = vld2q_f32(row + 8u);
                vst1q_f32(b0r + n1i * 4u, v0.val[0]);
                vst1q_f32(b0i + n1i * 4u, v0.val[1]);
                vst1q_f32(c0r + n1i * 4u, v1.val[0]);
                vst1q_f32(c0i + n1i * 4u, v1.val[1]);
            }
            int w0 = fft_split4_run(&p->sub0, p->inv, b0r, b0i, b1r, b1i);
            float *o0r = w0 ? b1r : b0r;
            float *o0i = w0 ? b1i : b0i;
            float *tmp2r = w0 ? b0r : b1r;
            float *tmp2i = w0 ? b0i : b1i;
            int w1 = fft_split4_run(&p->sub0, p->inv, c0r, c0i, tmp2r, tmp2i);
            const float *o1r = w1 ? tmp2r : c0r;
            const float *o1i = w1 ? tmp2i : c0i;

            if (!p->bailey.factored) {
                const float *fr0 = p->bailey.flat_re + (size_t)(c0 / 4u) * n1 * 4u;
                const float *fi0 = p->bailey.flat_im + (size_t)(c0 / 4u) * n1 * 4u;
                const float *fr1 = fr0 + (size_t)n1 * 4u;
                const float *fi1 = fi0 + (size_t)n1 * 4u;
                for (uint32_t k1 = 0u; k1 < n1; k1++) {
                    float32x4_t zr0, zi0, zr1, zi1;
                    cmul4_split(vld1q_f32(o0r + k1 * 4u), vld1q_f32(o0i + k1 * 4u),
                                vld1q_f32(fr0 + k1 * 4u), vld1q_f32(fi0 + k1 * 4u),
                                &zr0, &zi0);
                    cmul4_split(vld1q_f32(o1r + k1 * 4u), vld1q_f32(o1i + k1 * 4u),
                                vld1q_f32(fr1 + k1 * 4u), vld1q_f32(fi1 + k1 * 4u),
                                &zr1, &zi1);
                    float *dst = (float *)(tmp + (size_t)k1 * tmp_ld + c0);
                    float32x4x2_t p0 = {{zr0, zi0}}, p1 = {{zr1, zi1}};
                    vst2q_f32(dst, p0);
                    vst2q_f32(dst + 8u, p1);
                }
            } else {
                uint32_t hi = c0 / BM_FFT_FACTOR_LO;
                uint32_t lg0 = (c0 & (BM_FFT_FACTOR_LO - 1u)) / 4u;
                uint32_t lg1 = ((c0 + 4u) & (BM_FFT_FACTOR_LO - 1u)) / 4u;
                uint32_t hi1 = (c0 + 4u) / BM_FFT_FACTOR_LO;
                const float *hr0 = p->bailey.hi_re + (size_t)hi * n1;
                const float *hi0 = p->bailey.hi_im + (size_t)hi * n1;
                const float *hr1 = p->bailey.hi_re + (size_t)hi1 * n1;
                const float *hi1p = p->bailey.hi_im + (size_t)hi1 * n1;
                const float *lr0 = p->bailey.lo_re + (size_t)lg0 * n1 * 4u;
                const float *li0 = p->bailey.lo_im + (size_t)lg0 * n1 * 4u;
                const float *lr1 = p->bailey.lo_re + (size_t)lg1 * n1 * 4u;
                const float *li1 = p->bailey.lo_im + (size_t)lg1 * n1 * 4u;
                for (uint32_t k1 = 0u; k1 < n1; k1++) {
                    float32x4_t wr0, wi0, zr0, zi0, wr1, wi1, zr1, zi1;
                    cmul4_split(vdupq_n_f32(hr0[k1]), vdupq_n_f32(hi0[k1]),
                                vld1q_f32(lr0 + k1 * 4u), vld1q_f32(li0 + k1 * 4u),
                                &wr0, &wi0);
                    cmul4_split(vld1q_f32(o0r + k1 * 4u), vld1q_f32(o0i + k1 * 4u),
                                wr0, wi0, &zr0, &zi0);
                    cmul4_split(vdupq_n_f32(hr1[k1]), vdupq_n_f32(hi1p[k1]),
                                vld1q_f32(lr1 + k1 * 4u), vld1q_f32(li1 + k1 * 4u),
                                &wr1, &wi1);
                    cmul4_split(vld1q_f32(o1r + k1 * 4u), vld1q_f32(o1i + k1 * 4u),
                                wr1, wi1, &zr1, &zi1);
                    float *dst = (float *)(tmp + (size_t)k1 * tmp_ld + c0);
                    float32x4x2_t p0 = {{zr0, zi0}}, p1 = {{zr1, zi1}};
                    vst2q_f32(dst, p0);
                    vst2q_f32(dst + 8u, p1);
                }
            }
        }
    }

    for (; c0 < c_end; c0 += 4u) {
        for (uint32_t n1i = 0u; n1i < n1; n1i++) {
            float32x4x2_t v =
                vld2q_f32(in + 2u * ((size_t)n1i * n2 + c0));
            vst1q_f32(b0r + n1i * 4u, v.val[0]);
            vst1q_f32(b0i + n1i * 4u, v.val[1]);
        }
        int which = fft_split4_run(&p->sub0, p->inv, b0r, b0i, b1r, b1i);
        const float *or_ = which ? b1r : b0r;
        const float *oi = which ? b1i : b0i;

        if (!p->bailey.factored) {
            const float *fr = p->bailey.flat_re + (size_t)(c0 / 4u) * n1 * 4u;
            const float *fi = p->bailey.flat_im + (size_t)(c0 / 4u) * n1 * 4u;
            for (uint32_t k1 = 0u; k1 < n1; k1++) {
                float32x4_t wr = vld1q_f32(fr + (size_t)k1 * 4u);
                float32x4_t wi = vld1q_f32(fi + (size_t)k1 * 4u);
                float32x4_t zr, zi;
                cmul4_split(vld1q_f32(or_ + k1 * 4u), vld1q_f32(oi + k1 * 4u),
                            wr, wi, &zr, &zi);
                float32x4x2_t v = {{zr, zi}};
                vst2q_f32((float *)(tmp + (size_t)k1 * tmp_ld + c0), v);
            }
        } else {
            uint32_t hi = c0 / BM_FFT_FACTOR_LO;
            uint32_t lo_grp = (c0 & (BM_FFT_FACTOR_LO - 1u)) / 4u;
            const float *hr = p->bailey.hi_re + (size_t)hi * n1;
            const float *hi_p = p->bailey.hi_im + (size_t)hi * n1;
            const float *lr = p->bailey.lo_re + (size_t)lo_grp * n1 * 4u;
            const float *li = p->bailey.lo_im + (size_t)lo_grp * n1 * 4u;
            for (uint32_t k1 = 0u; k1 < n1; k1++) {
                float32x4_t hre = vdupq_n_f32(hr[k1]);
                float32x4_t him = vdupq_n_f32(hi_p[k1]);
                float32x4_t lre = vld1q_f32(lr + (size_t)k1 * 4u);
                float32x4_t lim = vld1q_f32(li + (size_t)k1 * 4u);
                float32x4_t wr, wi, zr, zi;
                cmul4_split(hre, him, lre, lim, &wr, &wi);
                cmul4_split(vld1q_f32(or_ + k1 * 4u), vld1q_f32(oi + k1 * 4u),
                            wr, wi, &zr, &zi);
                float32x4x2_t v = {{zr, zi}};
                vst2q_f32((float *)(tmp + (size_t)k1 * tmp_ld + c0), v);
            }
        }
    }
}

static void bailey_pass2_rows(const bm_cpu_fft *p, const bm_cfloat *tmp,
                              uint32_t tmp_ld, float *out, float scale,
                              uint32_t r_begin, uint32_t r_end, float *wbuf)
{
    const uint32_t n1 = p->bailey.n1;
    const uint32_t n2 = p->bailey.n2;
    const size_t st = (size_t)n2 * 4u + BM_FFT_SPLIT_PAD;
    float *b0r = wbuf + 0u * st;
    float *b0i = wbuf + 1u * st;
    float *b1r = wbuf + 2u * st;
    float *b1i = wbuf + 3u * st;

    for (uint32_t r0 = r_begin; r0 < r_end; r0 += 4u) {
        const float *row0 = (const float *)(tmp + (size_t)(r0 + 0u) * tmp_ld);
        const float *row1 = (const float *)(tmp + (size_t)(r0 + 1u) * tmp_ld);
        const float *row2 = (const float *)(tmp + (size_t)(r0 + 2u) * tmp_ld);
        const float *row3 = (const float *)(tmp + (size_t)(r0 + 3u) * tmp_ld);
        for (uint32_t j = 0u; j < n2; j += 4u) {
            float32x4x2_t v0 = vld2q_f32(row0 + 2u * j);
            float32x4x2_t v1 = vld2q_f32(row1 + 2u * j);
            float32x4x2_t v2 = vld2q_f32(row2 + 2u * j);
            float32x4x2_t v3 = vld2q_f32(row3 + 2u * j);
            float32x4_t t0, t1, t2, t3;
            transpose4x4_f32(v0.val[0], v1.val[0], v2.val[0], v3.val[0], &t0,
                             &t1, &t2, &t3);
            vst1q_f32(b0r + (j + 0u) * 4u, t0);
            vst1q_f32(b0r + (j + 1u) * 4u, t1);
            vst1q_f32(b0r + (j + 2u) * 4u, t2);
            vst1q_f32(b0r + (j + 3u) * 4u, t3);
            transpose4x4_f32(v0.val[1], v1.val[1], v2.val[1], v3.val[1], &t0,
                             &t1, &t2, &t3);
            vst1q_f32(b0i + (j + 0u) * 4u, t0);
            vst1q_f32(b0i + (j + 1u) * 4u, t1);
            vst1q_f32(b0i + (j + 2u) * 4u, t2);
            vst1q_f32(b0i + (j + 3u) * 4u, t3);
        }
        fft_split4_run_to_inter(&p->sub1, p->inv, b0r, b0i, b1r, b1i,
                                out + 2u * r0, n1, scale);
    }
}

// ---------------------------------------------------------------------------
// Pool job dispatchers
// ---------------------------------------------------------------------------

typedef struct batch_small_job {
    const bm_cpu_fft *p;
    const float *in;
    float *out;
    uint32_t count;
    float scale;
    float *worker_scratch; // chunks * dif8_scratch_floats
    size_t worker_stride;
} batch_small_job;

static void batch_small_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    batch_small_job *j = ctx;
    uint32_t b0 = (uint32_t)(((uint64_t)idx * j->count) / chunks);
    uint32_t b1 = (uint32_t)(((uint64_t)(idx + 1u) * j->count) / chunks);
    float *wbuf =
        j->worker_scratch != NULL ? j->worker_scratch + idx * j->worker_stride
                                  : NULL;
    const size_t step = (size_t)j->p->core_n * 2u;
    for (uint32_t b = b0; b < b1; b++) {
        run_single_small_or_dif(j->p, j->in + b * step, j->out + b * step,
                                j->scale, wbuf);
    }
}

typedef struct bailey_par_job {
    const bm_cpu_fft *p;
    const float *in;
    bm_cfloat *tmp;
    float *out;
    uint32_t tmp_ld;
    float scale;
    float *worker_scratch;
    size_t worker_stride;
} bailey_par_job;

static void bailey_pass1_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    bailey_par_job *j = ctx;
    uint32_t strips = j->p->bailey.n2 / 4u;
    uint32_t s0 = (uint32_t)(((uint64_t)idx * strips) / chunks);
    uint32_t s1 = (uint32_t)(((uint64_t)(idx + 1u) * strips) / chunks);
    if (s0 < s1) {
        bailey_pass1_cols(j->p, j->in, j->tmp, j->tmp_ld, s0 * 4u, s1 * 4u,
                          j->worker_scratch + idx * j->worker_stride);
    }
}

static void bailey_pass2_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    bailey_par_job *j = ctx;
    uint32_t strips = j->p->bailey.n1 / 4u;
    uint32_t s0 = (uint32_t)(((uint64_t)idx * strips) / chunks);
    uint32_t s1 = (uint32_t)(((uint64_t)(idx + 1u) * strips) / chunks);
    if (s0 < s1) {
        bailey_pass2_rows(j->p, j->tmp, j->tmp_ld, j->out, j->scale, s0 * 4u,
                          s1 * 4u, j->worker_scratch + idx * j->worker_stride);
    }
}

typedef struct bailey_batch_job {
    const bm_cpu_fft *p;
    const float *in;
    float *out;
    uint32_t count;
    float scale;
    uint8_t *scratch_base;
    size_t per_chunk_bytes;
    uint32_t tmp_ld;
    size_t tmp_bytes;
} bailey_batch_job;

static void bailey_batch_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    bailey_batch_job *j = ctx;
    uint32_t b0 = (uint32_t)(((uint64_t)idx * j->count) / chunks);
    uint32_t b1 = (uint32_t)(((uint64_t)(idx + 1u) * j->count) / chunks);
    uint8_t *base = j->scratch_base + (size_t)idx * j->per_chunk_bytes;
    bm_cfloat *tmp = (bm_cfloat *)base;
    float *wbuf = (float *)(base + j->tmp_bytes);
    const size_t step = (size_t)j->p->core_n * 2u;
    const uint32_t n1 = j->p->bailey.n1;
    const uint32_t n2 = j->p->bailey.n2;
    for (uint32_t b = b0; b < b1; b++) {
        bailey_pass1_cols(j->p, j->in + b * step, tmp, j->tmp_ld, 0u, n2, wbuf);
        bailey_pass2_rows(j->p, tmp, j->tmp_ld, j->out + b * step, j->scale, 0u,
                          n1, wbuf);
    }
}

static size_t align64(size_t n)
{
    return (n + 63u) & ~(size_t)63u;
}

static bm_status run_1d_c2c_core(bm_cpu_fft *p, const float *in, float *out,
                                 uint32_t count, float scale)
{
    if (count == 0u) {
        return BM_OK;
    }
    const uint32_t N = p->core_n;
    const uint32_t T = p->threads;

    if (p->core_mode == 0 || p->core_mode == 1) {
        size_t wf = (p->core_mode == 1) ? dif8_scratch_floats(N) : 0u;
        uint32_t use_t = 1u;
        if (T > 1u && count > 1u && (uint64_t)count * N >= 8192ull) {
            use_t = T < count ? T : count;
        }
        uint32_t chunks = use_t;
        if (use_t > 1u && count >= use_t * 4u) {
            chunks = use_t * 2u;
            if (chunks > BM_POOL_MAX_CHUNKS) {
                chunks = BM_POOL_MAX_CHUNKS;
            }
        }
        int owned = 0;
        float *wscratch = NULL;
        if (wf > 0u) {
            size_t need = (size_t)chunks * wf * sizeof(float);
            wscratch = acquire_scratch(p, need, &owned);
            if (wscratch == NULL) {
                return BM_ERR_MEMORY;
            }
        }
        if (use_t == 1u) {
            const size_t step = (size_t)N * 2u;
            for (uint32_t b = 0u; b < count; b++) {
                run_single_small_or_dif(p, in + b * step, out + b * step, scale,
                                        wscratch);
            }
        } else {
            batch_small_job job = {
                .p = p,
                .in = in,
                .out = out,
                .count = count,
                .scale = scale,
                .worker_scratch = wscratch,
                .worker_stride = wf,
            };
            bm_pool_run(batch_small_part, &job, use_t, chunks);
        }
        release_scratch(p, wscratch, owned);
        return BM_OK;
    }

    // Core mode 2: Four-Step Bailey (N >= 8192)
    const uint32_t n1 = p->bailey.n1;
    const uint32_t n2 = p->bailey.n2;
    const uint32_t tmp_ld = n2 + BM_FFT_BAILEY_PAD;
    const size_t tmp_bytes = align64((size_t)n1 * tmp_ld * sizeof(bm_cfloat));
    const size_t wf = bailey_worker_floats(n1, n2);
    const size_t wbytes = align64(wf * sizeof(float));

    // When batch >= threads and N <= 65536, run whole slices per worker to
    // keep each slice's intermediate matrix inside per-core L2 with 1 sync.
    if (T > 1u && count >= T && N <= 65536u) {
        uint32_t use_t = T;
        uint32_t chunks = use_t;
        if (chunks > BM_POOL_MAX_CHUNKS) {
            chunks = BM_POOL_MAX_CHUNKS;
        }
        size_t per_chunk = tmp_bytes + wbytes;
        int owned = 0;
        uint8_t *sc = acquire_scratch(p, (size_t)chunks * per_chunk, &owned);
        if (sc == NULL) {
            return BM_ERR_MEMORY;
        }
        bailey_batch_job job = {
            .p = p,
            .in = in,
            .out = out,
            .count = count,
            .scale = scale,
            .scratch_base = sc,
            .per_chunk_bytes = per_chunk,
            .tmp_ld = tmp_ld,
            .tmp_bytes = tmp_bytes,
        };
        bm_pool_run(bailey_batch_part, &job, use_t, chunks);
        release_scratch(p, sc, owned);
        return BM_OK;
    }

    // Parallelize each slice internally across all threads.
    uint32_t use_t = T;
    uint32_t min_strips = (n1 < n2 ? n1 : n2) / 4u;
    if (use_t > min_strips) {
        use_t = min_strips > 0u ? min_strips : 1u;
    }
    uint32_t chunks = use_t;
    if (use_t > 1u && N >= 262144u && min_strips >= use_t * 4u) {
        chunks = use_t * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) {
            chunks = BM_POOL_MAX_CHUNKS;
        }
        if (chunks > min_strips) {
            chunks = min_strips;
        }
    }
    size_t need = tmp_bytes + (size_t)chunks * wbytes;
    int owned = 0;
    uint8_t *sc = acquire_scratch(p, need, &owned);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_cfloat *tmp = (bm_cfloat *)sc;
    float *wscratch = (float *)(sc + tmp_bytes);
    const size_t step = (size_t)N * 2u;

    for (uint32_t b = 0u; b < count; b++) {
        if (use_t == 1u) {
            bailey_pass1_cols(p, in + b * step, tmp, tmp_ld, 0u, n2, wscratch);
            bailey_pass2_rows(p, tmp, tmp_ld, out + b * step, scale, 0u, n1,
                              wscratch);
        } else {
            bailey_par_job job = {
                .p = p,
                .in = in + b * step,
                .tmp = tmp,
                .out = out + b * step,
                .tmp_ld = tmp_ld,
                .scale = scale,
                .worker_scratch = wscratch,
                .worker_stride = wbytes / sizeof(float),
            };
            bm_pool_run(bailey_pass1_part, &job, use_t, chunks);
            bm_pool_run(bailey_pass2_part, &job, use_t, chunks);
        }
    }
    release_scratch(p, sc, owned);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Core E: 1D R2C and C2R Hermitian recombination / pre-pack (NEON + 10-core)
// ---------------------------------------------------------------------------

static void r2c_herm_range(const bm_cpu_fft *p, bm_cfloat *out, uint32_t k0,
                           uint32_t k1, float scale)
{
    const uint32_t M = p->desc.n0 / 2u;
    const float *wr = p->herm_re;
    const float *wi = p->herm_im;
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vsc = vdupq_n_f32(scale);

    uint32_t k = k0;
    for (; k + 4u <= k1; k += 4u) {
        // Load out[k..k+3] and out[M-k-3 .. M-k] (reversed!)
        float32x4x2_t zk = vld2q_f32((const float *)(out + k));
        float32x4x2_t zm_raw = vld2q_f32((const float *)(out + M - k - 3u));
        // Reverse 4 elements: [3,2,1,0]
        float32x4_t zm_r = vrev64q_f32(zm_raw.val[0]);
        zm_r = vcombine_f32(vget_high_f32(zm_r), vget_low_f32(zm_r));
        float32x4_t zm_i = vrev64q_f32(zm_raw.val[1]);
        zm_i = vcombine_f32(vget_high_f32(zm_i), vget_low_f32(zm_i));

        // conj(Z_{M-k}) = (zm_r, -zm_i)
        float32x4_t fe_r = vmulq_f32(vhalf, vaddq_f32(zk.val[0], zm_r));
        float32x4_t fe_i = vmulq_f32(vhalf, vsubq_f32(zk.val[1], zm_i));
        // fo = -0.5i * (zk - conj(zm)) = (0.5*(zk.i + zm.i), -0.5*(zk.r - zm.r))
        float32x4_t fo_r = vmulq_f32(vhalf, vaddq_f32(zk.val[1], zm_i));
        float32x4_t fo_i = vmulq_f32(vhalf, vsubq_f32(zm_r, zk.val[0]));

        float32x4_t tr, ti;
        cmul4_split(vld1q_f32(wr + k), vld1q_f32(wi + k), fo_r, fo_i, &tr, &ti);
        float32x4_t xk_r = vmulq_f32(vaddq_f32(fe_r, tr), vsc);
        float32x4_t xk_i = vmulq_f32(vaddq_f32(fe_i, ti), vsc);
        // X[M-k] = conj(fe - t) = (fe_r - tr, -(fe_i - ti))
        float32x4_t xm_r = vmulq_f32(vsubq_f32(fe_r, tr), vsc);
        float32x4_t xm_i = vmulq_f32(vsubq_f32(ti, fe_i), vsc);

        float32x4x2_t ok = {{xk_r, xk_i}};
        vst2q_f32((float *)(out + k), ok);

        // Reverse xm back to [M-k-3 .. M-k]
        xm_r = vrev64q_f32(xm_r);
        xm_r = vcombine_f32(vget_high_f32(xm_r), vget_low_f32(xm_r));
        xm_i = vrev64q_f32(xm_i);
        xm_i = vcombine_f32(vget_high_f32(xm_i), vget_low_f32(xm_i));
        float32x4x2_t om = {{xm_r, xm_i}};
        vst2q_f32((float *)(out + M - k - 3u), om);
    }
    for (; k < k1; k++) {
        bm_cfloat zk = out[k];
        bm_cfloat zm = out[M - k];
        float fe_r = 0.5f * (zk.re + zm.re);
        float fe_i = 0.5f * (zk.im - zm.im);
        float fo_r = 0.5f * (zk.im + zm.im);
        float fo_i = 0.5f * (zm.re - zk.re);
        float c = wr[k], s = wi[k];
        float tr = c * fo_r - s * fo_i;
        float ti = c * fo_i + s * fo_r;
        out[k].re = (fe_r + tr) * scale;
        out[k].im = (fe_i + ti) * scale;
        out[M - k].re = (fe_r - tr) * scale;
        out[M - k].im = (ti - fe_i) * scale;
    }
}

static void r2c_herm_slice(const bm_cpu_fft *p, bm_cfloat *out, float scale)
{
    const uint32_t M = p->desc.n0 / 2u;
    const uint32_t half = M / 2u;
    bm_cfloat z0 = out[0];
    out[0].re = (z0.re + z0.im) * scale;
    out[0].im = 0.0f;
    out[M].re = (z0.re - z0.im) * scale;
    out[M].im = 0.0f;
    bm_cfloat zm = out[half];
    out[half].re = zm.re * scale;
    out[half].im = -zm.im * scale;
    if (half > 1u) {
        r2c_herm_range(p, out, 1u, half, scale);
    }
}

static void c2r_pack_range(const bm_cpu_fft *p, const bm_cfloat *in,
                           bm_cfloat *z, uint32_t k0, uint32_t k1, float fac)
{
    const uint32_t M = p->desc.n0 / 2u;
    const float *wr = p->herm_re;
    const float *wi = p->herm_im; // forward sin; C2R needs conj -> -wi!
    const float half_fac = 0.5f * fac;
    const float32x4_t vhf = vdupq_n_f32(half_fac);

    uint32_t k = k0;
    for (; k + 4u <= k1; k += 4u) {
        float32x4x2_t xk = vld2q_f32((const float *)(in + k));
        float32x4x2_t xm_raw = vld2q_f32((const float *)(in + M - k - 3u));
        float32x4_t xm_r = vrev64q_f32(xm_raw.val[0]);
        xm_r = vcombine_f32(vget_high_f32(xm_r), vget_low_f32(xm_r));
        float32x4_t xm_i = vrev64q_f32(xm_raw.val[1]);
        xm_i = vcombine_f32(vget_high_f32(xm_i), vget_low_f32(xm_i));

        // fe = half_fac * (xk + conj(xm))
        float32x4_t fe_r = vmulq_f32(vhf, vaddq_f32(xk.val[0], xm_r));
        float32x4_t fe_i = vmulq_f32(vhf, vsubq_f32(xk.val[1], xm_i));
        // d = half_fac * (xk - conj(xm))
        float32x4_t dr = vmulq_f32(vhf, vsubq_f32(xk.val[0], xm_r));
        float32x4_t di = vmulq_f32(vhf, vaddq_f32(xk.val[1], xm_i));
        // fo = conj(W_N^k) * d = (c, -s) * d
        float32x4_t fo_r, fo_i;
        cmul4_split(vld1q_f32(wr + k), vnegq_f32(vld1q_f32(wi + k)), dr, di,
                    &fo_r, &fo_i);
        // Z[k] = fe + i*fo = (fe_r - fo_i, fe_i + fo_r)
        // Z[M-k] = conj(fe - i*fo) = (fe_r + fo_i, -(fe_i - fo_r)) = (fe_r + fo_i, fo_r - fe_i)
        float32x4_t zk_r = vsubq_f32(fe_r, fo_i);
        float32x4_t zk_i = vaddq_f32(fe_i, fo_r);
        float32x4_t zm_r = vaddq_f32(fe_r, fo_i);
        float32x4_t zm_i = vsubq_f32(fo_r, fe_i);

        float32x4x2_t ok = {{zk_r, zk_i}};
        vst2q_f32((float *)(z + k), ok);

        zm_r = vrev64q_f32(zm_r);
        zm_r = vcombine_f32(vget_high_f32(zm_r), vget_low_f32(zm_r));
        zm_i = vrev64q_f32(zm_i);
        zm_i = vcombine_f32(vget_high_f32(zm_i), vget_low_f32(zm_i));
        float32x4x2_t om = {{zm_r, zm_i}};
        vst2q_f32((float *)(z + M - k - 3u), om);
    }
    for (; k < k1; k++) {
        bm_cfloat xk = in[k];
        bm_cfloat xm = in[M - k];
        float fe_r = half_fac * (xk.re + xm.re);
        float fe_i = half_fac * (xk.im - xm.im);
        float dr = half_fac * (xk.re - xm.re);
        float di = half_fac * (xk.im + xm.im);
        float c = wr[k], ns = -wi[k];
        float fo_r = c * dr - ns * di;
        float fo_i = c * di + ns * dr;
        z[k].re = fe_r - fo_i;
        z[k].im = fe_i + fo_r;
        z[M - k].re = fe_r + fo_i;
        z[M - k].im = fo_r - fe_i;
    }
}

static void c2r_pack_slice(const bm_cpu_fft *p, const bm_cfloat *in,
                           bm_cfloat *z, float fac)
{
    const uint32_t M = p->desc.n0 / 2u;
    const uint32_t half = M / 2u;
    const float hf = 0.5f * fac;
    z[0].re = hf * (in[0].re + in[M].re);
    z[0].im = hf * (in[0].re - in[M].re);
    z[half].re = fac * in[half].re;
    z[half].im = -fac * in[half].im;
    if (half > 1u) {
        c2r_pack_range(p, in, z, 1u, half, fac);
    }
}

typedef struct herm_job {
    const bm_cpu_fft *p;
    const uint8_t *in_base;
    uint8_t *out_base;
    uint32_t count;
    int is_c2r;
    float param; // scale for R2C, fac for C2R
} herm_job;

static void herm_batch_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    herm_job *j = ctx;
    uint32_t b0 = (uint32_t)(((uint64_t)idx * j->count) / chunks);
    uint32_t b1 = (uint32_t)(((uint64_t)(idx + 1u) * j->count) / chunks);
    const size_t in_step = j->p->slice_in_bytes;
    const size_t out_step = j->p->slice_out_bytes;
    for (uint32_t b = b0; b < b1; b++) {
        if (!j->is_c2r) {
            r2c_herm_slice(j->p, (bm_cfloat *)(j->out_base + b * out_step),
                           j->param);
        } else {
            c2r_pack_slice(j->p, (const bm_cfloat *)(j->in_base + b * in_step),
                           (bm_cfloat *)(j->out_base + b * out_step), j->param);
        }
    }
}

static void herm_single_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    herm_job *j = ctx;
    const uint32_t half = j->p->desc.n0 / 4u;
    const uint32_t span = half - 1u;
    uint32_t k0 = 1u + (uint32_t)(((uint64_t)idx * span) / chunks);
    uint32_t k1 = 1u + (uint32_t)(((uint64_t)(idx + 1u) * span) / chunks);
    if (k0 < k1) {
        if (!j->is_c2r) {
            r2c_herm_range(j->p, (bm_cfloat *)j->out_base, k0, k1, j->param);
        } else {
            c2r_pack_range(j->p, (const bm_cfloat *)j->in_base,
                           (bm_cfloat *)j->out_base, k0, k1, j->param);
        }
    }
}

typedef struct r2c_fused_batch_job {
    const bm_cpu_fft *p;
    const uint8_t *in_base;
    uint8_t *out_base;
    uint32_t count;
    float *worker_scratch;
    size_t worker_stride;
} r2c_fused_batch_job;

static void r2c_fused_batch_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    r2c_fused_batch_job *j = ctx;
    uint32_t b0 = (uint32_t)(((uint64_t)idx * j->count) / chunks);
    uint32_t b1 = (uint32_t)(((uint64_t)(idx + 1u) * j->count) / chunks);
    float *wbuf = j->worker_scratch != NULL
                      ? j->worker_scratch + idx * j->worker_stride
                      : NULL;
    const size_t in_step = j->p->slice_in_bytes;
    const size_t out_step = j->p->slice_out_bytes;
    for (uint32_t b = b0; b < b1; b++) {
        const float *src = (const float *)(j->in_base + b * in_step);
        float *dst = (float *)(j->out_base + b * out_step);
        run_single_small_or_dif(j->p, src, dst, 1.0f, wbuf);
        r2c_herm_slice(j->p, (bm_cfloat *)dst, j->p->inv_scale);
    }
}

static void c2r_fused_batch_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    r2c_fused_batch_job *j = ctx;
    uint32_t b0 = (uint32_t)(((uint64_t)idx * j->count) / chunks);
    uint32_t b1 = (uint32_t)(((uint64_t)(idx + 1u) * j->count) / chunks);
    float *wbuf = j->worker_scratch != NULL
                      ? j->worker_scratch + idx * j->worker_stride
                      : NULL;
    const size_t in_step = j->p->slice_in_bytes;
    const size_t out_step = j->p->slice_out_bytes;
    const int do_inv = (j->p->desc.scale == BM_FFT_SCALE_INV_N);
    const float fac = do_inv ? 1.0f : 2.0f;
    const float c2c_sc = do_inv ? (1.0f / (float)j->p->core_n) : 1.0f;
    for (uint32_t b = b0; b < b1; b++) {
        const bm_cfloat *src = (const bm_cfloat *)(j->in_base + b * in_step);
        float *dst = (float *)(j->out_base + b * out_step);
        c2r_pack_slice(j->p, src, (bm_cfloat *)dst, fac);
        run_single_small_or_dif(j->p, dst, dst, c2c_sc, wbuf);
    }
}

static bm_status run_1d_real(bm_cpu_fft *p, const uint8_t *in_base,
                             uint8_t *out_base, uint32_t count)
{
    const uint32_t N = p->desc.n0;
    const uint32_t M = p->core_n; // N / 2
    const uint32_t T = p->threads;
    const int is_c2r = (p->desc.kind == BM_FFT_C2R);

    // Fast fused per-slice path when M <= 4096 (single pool dispatch!)
    if (p->core_mode == 0 || p->core_mode == 1) {
        size_t wf = (p->core_mode == 1) ? dif8_scratch_floats(M) : 0u;
        uint32_t use_t = 1u;
        if (T > 1u && count > 1u && (uint64_t)count * N >= 16384ull) {
            use_t = T < count ? T : count;
        }
        uint32_t chunks = use_t;
        if (use_t > 1u && count >= use_t * 4u) {
            chunks = use_t * 2u;
            if (chunks > BM_POOL_MAX_CHUNKS) {
                chunks = BM_POOL_MAX_CHUNKS;
            }
        }
        int owned = 0;
        float *wscratch = NULL;
        if (wf > 0u) {
            wscratch =
                acquire_scratch(p, (size_t)chunks * wf * sizeof(float), &owned);
            if (wscratch == NULL) {
                return BM_ERR_MEMORY;
            }
        }
        r2c_fused_batch_job job = {
            .p = p,
            .in_base = in_base,
            .out_base = out_base,
            .count = count,
            .worker_scratch = wscratch,
            .worker_stride = wf,
        };
        if (use_t == 1u) {
            if (!is_c2r) {
                r2c_fused_batch_part(&job, 0u, 1u);
            } else {
                c2r_fused_batch_part(&job, 0u, 1u);
            }
        } else {
            bm_pool_run(is_c2r ? c2r_fused_batch_part : r2c_fused_batch_part,
                        &job, use_t, chunks);
        }
        release_scratch(p, wscratch, owned);
        return BM_OK;
    }

    // Large real FFT (M >= 8192 -> N >= 16384): Bailey C2C + parallel Hermitian
    const size_t in_step = p->slice_in_bytes;
    const size_t out_step = p->slice_out_bytes;
    if (!is_c2r) {
        // R2C: note out slices have stride (M+1)*8 != M*8!
        // Run each slice into out_base + b*out_step (size >= M*8).
        for (uint32_t b = 0u; b < count; b++) {
            bm_status st = run_1d_c2c_core(
                p, (const float *)(in_base + b * in_step),
                (float *)(out_base + b * out_step), 1u, 1.0f);
            if (st != BM_OK) {
                return st;
            }
        }
        if (T > 1u && count >= 2u) {
            uint32_t use_t = T < count ? T : count;
            herm_job hj = {p, in_base, out_base, count, 0, p->inv_scale};
            bm_pool_run(herm_batch_part, &hj, use_t, use_t);
        } else {
            for (uint32_t b = 0u; b < count; b++) {
                bm_cfloat *ob = (bm_cfloat *)(out_base + b * out_step);
                const uint32_t half = M / 2u;
                bm_cfloat z0 = ob[0];
                ob[0].re = (z0.re + z0.im) * p->inv_scale;
                ob[0].im = 0.0f;
                ob[M].re = (z0.re - z0.im) * p->inv_scale;
                ob[M].im = 0.0f;
                bm_cfloat zm = ob[half];
                ob[half].re = zm.re * p->inv_scale;
                ob[half].im = -zm.im * p->inv_scale;
                if (T > 1u && half >= 4096u) {
                    herm_job hj = {p, NULL, (uint8_t *)ob, 1u, 0, p->inv_scale};
                    bm_pool_run(herm_single_part, &hj, T, T);
                } else if (half > 1u) {
                    r2c_herm_range(p, ob, 1u, half, p->inv_scale);
                }
            }
        }
        return BM_OK;
    } else {
        // C2R: pre-pack in -> out (exact size M*8 per slice!), then run M-pt IFFT!
        const int do_inv = (p->desc.scale == BM_FFT_SCALE_INV_N);
        const float fac = do_inv ? 1.0f : 2.0f;
        const float c2c_sc = do_inv ? (1.0f / (float)M) : 1.0f;
        if (T > 1u && count >= 2u) {
            uint32_t use_t = T < count ? T : count;
            herm_job hj = {p, in_base, out_base, count, 1, fac};
            bm_pool_run(herm_batch_part, &hj, use_t, use_t);
        } else {
            for (uint32_t b = 0u; b < count; b++) {
                const bm_cfloat *ib = (const bm_cfloat *)(in_base + b * in_step);
                bm_cfloat *ob = (bm_cfloat *)(out_base + b * out_step);
                const uint32_t half = M / 2u;
                const float hf = 0.5f * fac;
                ob[0].re = hf * (ib[0].re + ib[M].re);
                ob[0].im = hf * (ib[0].re - ib[M].re);
                ob[half].re = fac * ib[half].re;
                ob[half].im = -fac * ib[half].im;
                if (T > 1u && half >= 4096u) {
                    herm_job hj = {p, (const uint8_t *)ib, (uint8_t *)ob, 1u, 1,
                                   fac};
                    bm_pool_run(herm_single_part, &hj, T, T);
                } else if (half > 1u) {
                    c2r_pack_range(p, ib, ob, 1u, half, fac);
                }
            }
        }
        // out slices have contiguous stride M*8 = N*4!
        return run_1d_c2c_core(p, (const float *)out_base, (float *)out_base,
                               count, c2c_sc);
    }
}

// ---------------------------------------------------------------------------
// Core F: 2D C2C (batch x H x W): parallel rows -> parallel 4-col strips
// ---------------------------------------------------------------------------

typedef struct col2d_job {
    const bm_cpu_fft *p;
    float *data;
    uint32_t batch_count;
    float scale;
    float *worker_scratch;
    size_t worker_stride;
} col2d_job;

static void col2d_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    col2d_job *j = ctx;
    const uint32_t H = j->p->desc.n0;
    const uint32_t W = j->p->desc.n1;
    const uint32_t strips_per = W / 4u;
    const uint64_t total_strips = (uint64_t)j->batch_count * strips_per;
    uint64_t s0 = ((uint64_t)idx * total_strips) / chunks;
    uint64_t s1 = ((uint64_t)(idx + 1u) * total_strips) / chunks;
    if (s0 >= s1) {
        return;
    }

    const size_t st = (size_t)H * 4u + BM_FFT_SPLIT_PAD;
    float *wbuf = j->worker_scratch + idx * j->worker_stride;
    float *b0r = wbuf + 0u * st;
    float *b0i = wbuf + 1u * st;
    float *b1r = wbuf + 2u * st;
    float *b1i = wbuf + 3u * st;
    const size_t slice_floats = (size_t)H * W * 2u;

    for (uint64_t s = s0; s < s1; s++) {
        uint32_t b = (uint32_t)(s / strips_per);
        uint32_t c0 = (uint32_t)(s % strips_per) * 4u;
        float *mat = j->data + (size_t)b * slice_floats;
        for (uint32_t r = 0u; r < H; r++) {
            float32x4x2_t v = vld2q_f32(mat + 2u * ((size_t)r * W + c0));
            vst1q_f32(b0r + r * 4u, v.val[0]);
            vst1q_f32(b0i + r * 4u, v.val[1]);
        }
        fft_split4_run_to_inter(&j->p->col_sub, j->p->inv, b0r, b0i, b1r, b1i,
                                mat + 2u * c0, W, j->scale);
    }
}

static bm_status run_2d_c2c(bm_cpu_fft *p, const float *in, float *out,
                            uint32_t batch_count)
{
    const uint32_t H = p->desc.n0;
    const uint32_t W = p->desc.n1;
    // Pass 1: batch_count * H rows of length W (unscaled), in -> out
    uint64_t total_rows = (uint64_t)batch_count * H;
    if (total_rows > UINT32_MAX) {
        return BM_ERR_ARG;
    }
    bm_status st = run_1d_c2c_core(p, in, out, (uint32_t)total_rows, 1.0f);
    if (st != BM_OK) {
        return st;
    }

    // Pass 2: batch_count * (W / 4) column strips of length H in-place on out
    const uint64_t total_strips = (uint64_t)batch_count * (W / 4u);
    uint32_t use_t = 1u;
    if (p->threads > 1u && total_strips > 1u &&
        (uint64_t)batch_count * H * W >= 8192ull) {
        use_t = (uint64_t)p->threads < total_strips ? p->threads
                                                    : (uint32_t)total_strips;
    }
    uint32_t chunks = use_t;
    if (use_t > 1u && total_strips >= (uint64_t)use_t * 4u) {
        chunks = use_t * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) {
            chunks = BM_POOL_MAX_CHUNKS;
        }
        if ((uint64_t)chunks > total_strips) {
            chunks = (uint32_t)total_strips;
        }
    }

    const size_t wf = (size_t)4u * ((size_t)H * 4u + BM_FFT_SPLIT_PAD);
    int owned = 0;
    float *wscratch =
        acquire_scratch(p, (size_t)chunks * wf * sizeof(float), &owned);
    if (wscratch == NULL) {
        return BM_ERR_MEMORY;
    }
    col2d_job job = {
        .p = p,
        .data = out,
        .batch_count = batch_count,
        .scale = p->inv_scale,
        .worker_scratch = wscratch,
        .worker_stride = wf,
    };
    if (use_t == 1u) {
        col2d_part(&job, 0u, 1u);
    } else {
        bm_pool_run(col2d_part, &job, use_t, chunks);
    }
    release_scratch(p, wscratch, owned);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public CPU run entry points
// ---------------------------------------------------------------------------

bm_status bm_cpu_fft_run_range(bm_cpu_fft *plan, const void *in, void *out,
                               uint32_t batch_start, uint32_t batch_count)
{
    if (plan == NULL || in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (batch_start > plan->desc.batch ||
        batch_count > plan->desc.batch - batch_start) {
        return BM_ERR_ARG;
    }
    if (plan->desc.kind != BM_FFT_C2C && in == out) {
        return BM_ERR_ARG;
    }
    if (batch_count == 0u) {
        return BM_OK;
    }

    const uint8_t *in_p =
        (const uint8_t *)in + (size_t)batch_start * plan->slice_in_bytes;
    uint8_t *out_p =
        (uint8_t *)out + (size_t)batch_start * plan->slice_out_bytes;

    if (plan->desc.rank == 2u) {
        return run_2d_c2c(plan, (const float *)in_p, (float *)out_p,
                          batch_count);
    }
    if (plan->desc.kind != BM_FFT_C2C) {
        return run_1d_real(plan, in_p, out_p, batch_count);
    }
    return run_1d_c2c_core(plan, (const float *)in_p, (float *)out_p,
                           batch_count, plan->inv_scale);
}

bm_status bm_cpu_fft_run(bm_cpu_fft *plan, const void *in, void *out)
{
    if (plan == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_fft_run_range(plan, in, out, 0u, plan->desc.batch);
}
