// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/tns.h>

#include "sme_pool.h"

#define TNS_SCRATCH_SLOTS 8u
#define TNS_SCRATCH_CAP_BYTES ((size_t)1u << 30)
#define TNS_SVD_EPS 1.1920928955078125e-7f

// ---------------------------------------------------------------------------
// Performance-Core Detection, Thread Resolution & Bounded Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_tns_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_tns_pcores = 1u;

static void detect_tns_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_TNS_MAX_THREADS) cores = BM_TNS_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_tns_pcores = cores;
}

static uint32_t tns_pcores(void)
{
    pthread_once(&g_tns_pcores_once, detect_tns_pcores);
    return g_tns_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint64_t n = requested == 0u ? tns_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : (uint32_t)n;
}

typedef struct tns_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} tns_scratch_slot;

static pthread_mutex_t g_tns_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static tns_scratch_slot g_tns_scratch[TNS_SCRATCH_SLOTS];
static size_t g_tns_scratch_total = 0u;

static void *tns_scratch_get(size_t bytes, int *slot_out)
{
    *slot_out = -1;
    if (bytes == 0u) bytes = 64u;
    if (bytes > SIZE_MAX - 64u) return NULL;
    bytes = (bytes + 63u) & ~(size_t)63u;
    if (bytes <= TNS_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_tns_scratch_lock);
        for (uint32_t i = 0u; i < TNS_SCRATCH_SLOTS; i++) {
            if (!g_tns_scratch[i].in_use && g_tns_scratch[i].cap >= bytes) {
                g_tns_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_tns_scratch[i].ptr;
                pthread_mutex_unlock(&g_tns_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < TNS_SCRATCH_SLOTS; i++) {
            if (g_tns_scratch[i].in_use) continue;
            size_t new_cap = bytes < 262144u ? 262144u : bytes;
            size_t cur_cap = g_tns_scratch[i].cap;
            if (g_tns_scratch_total - cur_cap + new_cap >
                TNS_SCRATCH_CAP_BYTES) {
                continue;
            }
            void *np = NULL;
            if (posix_memalign(&np, 64u, new_cap) != 0) np = NULL;
            if (np == NULL) break;
            free(g_tns_scratch[i].ptr);
            g_tns_scratch_total = g_tns_scratch_total - cur_cap + new_cap;
            g_tns_scratch[i].ptr = np;
            g_tns_scratch[i].cap = new_cap;
            g_tns_scratch[i].in_use = 1;
            *slot_out = (int)i;
            pthread_mutex_unlock(&g_tns_scratch_lock);
            return np;
        }
        pthread_mutex_unlock(&g_tns_scratch_lock);
    }
    void *p = NULL;
    if (posix_memalign(&p, 64u, bytes) != 0) return NULL;
    return p;
}

static void tns_scratch_put(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < TNS_SCRATCH_SLOTS) {
        pthread_mutex_lock(&g_tns_scratch_lock);
        g_tns_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_tns_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void tns_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_tns_scratch_lock);
    for (uint32_t i = 0u; i < TNS_SCRATCH_SLOTS; i++) {
        free(g_tns_scratch[i].ptr);
        g_tns_scratch[i].ptr = NULL;
        g_tns_scratch[i].cap = 0u;
        g_tns_scratch[i].in_use = 0;
    }
    g_tns_scratch_total = 0u;
    pthread_mutex_unlock(&g_tns_scratch_lock);
}

static inline bm_status err_bits_to_status(uint32_t bits)
{
    if ((bits & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((bits & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int ptr_ranges_overlap(const void *a, size_t alen, const void *b,
                                     size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    const uintptr_t pa = (uintptr_t)a;
    const uintptr_t pb = (uintptr_t)b;
    if (pa < pb) return (pb - pa) < alen;
    return (pa - pb) < blen;
}

typedef struct ptr_range {
    const void *ptr;
    size_t len;
} ptr_range;

static int check_ptr_overlaps(const ptr_range *outs, size_t n_outs,
                              const ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_ranges_overlap(outs[i].ptr, outs[i].len, outs[j].ptr,
                                   outs[j].len)) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_ranges_overlap(outs[i].ptr, outs[i].len, ins[j].ptr,
                                   ins[j].len)) {
                return 1;
            }
        }
    }
    return 0;
}

static inline int all_finite_f32(const float *p, size_t n)
{
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t v = vld1q_f32(p + i);
        const float32x4_t diff = vsubq_f32(v, v);
        const uint32x4_t ok = vceqq_f32(diff, vdupq_n_f32(0.0f));
        if (vminvq_u32(ok) == 0u) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(p[i])) return 0;
    }
    return 1;
}

// Overflow-proof full-range [FLT_MIN, FLT_MAX] componentwise L_inf summary.
__attribute__((visibility("hidden"))) bm_status
bm_tns_stats_f32(const float *v, size_t count, int cpx, double *rms_out,
                 double *peak_out)
{
    const size_t nf = cpx ? 2u * count : count;
    float sc = 0.0f;
    for (size_t i = 0u; i < nf; i++) {
        const float x = v[i];
        if (!isfinite(x)) return BM_ERR_NONFINITE;
        const float ax = fabsf(x);
        if (ax > sc) sc = ax;
    }
    if (count == 0u || sc == 0.0f) {
        if (rms_out != NULL) *rms_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    double sum_s = 0.0;
    double pk_s = 0.0;
    if (cpx) {
        for (size_t i = 0u; i < count; i++) {
            const double xr = (double)(v[2u * i] / sc);
            const double xi = (double)(v[2u * i + 1u] / sc);
            const double m2 = xr * xr + xi * xi;
            sum_s += m2;
            if (m2 > pk_s) pk_s = m2;
        }
    } else {
        for (size_t i = 0u; i < count; i++) {
            const double xr = (double)(v[i] / sc);
            const double m2 = xr * xr;
            sum_s += m2;
            if (m2 > pk_s) pk_s = m2;
        }
    }
    const double rms = (double)sc * sqrt(sum_s / (double)count);
    const double pk = (double)sc * sqrt(pk_s);
    if (!isfinite(rms) || !isfinite(pk)) return BM_ERR_NONFINITE;
    if (rms_out != NULL) *rms_out = rms;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

static inline float hypot_safe_f32(float a, float b)
{
    const float aa = fabsf(a), bb = fabsf(b);
    const float mx = aa > bb ? aa : bb;
    if (mx == 0.0f) return 0.0f;
    const float ra = aa / mx, rb = bb / mx;
    return mx * sqrtf(ra * ra + rb * rb);
}

// ---------------------------------------------------------------------------
// Descriptor Validators & Pure-Baremetal Hamiltonian/Gate Builders
// ---------------------------------------------------------------------------

bm_status bm_tns_params_check(const bm_tns_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_TNS_MAX_THREADS) return BM_ERR_ARG;
    if (params->flags != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_tns_expect_desc_check(const bm_tns_expect_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_TNS_MAX_BATCH) return BM_ERR_ARG;
    if (desc->L < BM_TNS_MIN_L || desc->L > BM_TNS_MAX_L) return BM_ERR_ARG;
    if (desc->d < BM_TNS_MIN_D || desc->d > BM_TNS_MAX_D) return BM_ERR_ARG;
    if (desc->chi == 0u || desc->chi > BM_TNS_MAX_CHI) return BM_ERR_ARG;
    if (desc->dw > BM_TNS_MAX_DW) return BM_ERR_ARG;
    if (desc->corr_site_i >= desc->L) return BM_ERR_ARG;
    const uint32_t ok_flags = BM_TNS_FLAG_COMPLEX | BM_TNS_FLAG_MPO_BATCHED;
    if ((desc->flags & ~ok_flags) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_tns_canon_desc_check(const bm_tns_canon_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_TNS_MAX_BATCH) return BM_ERR_ARG;
    if (desc->L < BM_TNS_MIN_L || desc->L > BM_TNS_MAX_L) return BM_ERR_ARG;
    if (desc->d < BM_TNS_MIN_D || desc->d > BM_TNS_MAX_D) return BM_ERR_ARG;
    if (desc->chi_in == 0u || desc->chi_in > BM_TNS_MAX_CHI) return BM_ERR_ARG;
    if (desc->chi_out == 0u || desc->chi_out > desc->chi_in) return BM_ERR_ARG;
    if (!isfinite(desc->cutoff) || desc->cutoff < 0.0f) return BM_ERR_ARG;
    const uint32_t ok_flags = BM_TNS_FLAG_NORMALIZE | BM_TNS_FLAG_RIGHT_CANON;
    if ((desc->flags & ~ok_flags) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_tns_mpo_apply_desc_check(const bm_tns_mpo_apply_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_TNS_MAX_BATCH) return BM_ERR_ARG;
    if (desc->L < BM_TNS_MIN_L || desc->L > BM_TNS_MAX_L) return BM_ERR_ARG;
    if (desc->d < BM_TNS_MIN_D || desc->d > BM_TNS_MAX_D) return BM_ERR_ARG;
    if (desc->chi_in == 0u || desc->chi_in > BM_TNS_MAX_CHI) return BM_ERR_ARG;
    if (desc->chi_out == 0u || desc->chi_out > BM_TNS_MAX_CHI) {
        return BM_ERR_ARG;
    }
    if (desc->dw == 0u || desc->dw > BM_TNS_MAX_DW) return BM_ERR_ARG;
    if (!isfinite(desc->cutoff) || desc->cutoff < 0.0f) return BM_ERR_ARG;
    const uint32_t ok_flags = BM_TNS_FLAG_MPO_BATCHED | BM_TNS_FLAG_NORMALIZE;
    if ((desc->flags & ~ok_flags) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_tns_tebd_desc_check(const bm_tns_tebd_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_TNS_MAX_BATCH) return BM_ERR_ARG;
    if (desc->L < BM_TNS_MIN_L || desc->L > BM_TNS_MAX_L) return BM_ERR_ARG;
    if (desc->d < BM_TNS_MIN_D || desc->d > BM_TNS_MAX_D) return BM_ERR_ARG;
    if (desc->chi == 0u || desc->chi > BM_TNS_MAX_CHI) return BM_ERR_ARG;
    if (desc->n_steps == 0u || desc->n_steps > BM_TNS_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->cutoff) || desc->cutoff < 0.0f) return BM_ERR_ARG;
    const uint32_t ok_flags = BM_TNS_FLAG_COMPLEX | BM_TNS_FLAG_MPO_BATCHED |
                              BM_TNS_FLAG_NORMALIZE | BM_TNS_FLAG_IMAG_TIME |
                              BM_TNS_FLAG_ASYMM_SPLIT;
    if ((desc->flags & ~ok_flags) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_tns_heff_desc_check(const bm_tns_heff_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_TNS_MAX_BATCH) return BM_ERR_ARG;
    if (desc->d < BM_TNS_MIN_D || desc->d > BM_TNS_MAX_D) return BM_ERR_ARG;
    if (desc->chi == 0u || desc->chi > BM_TNS_MAX_HEFF_CHI) return BM_ERR_ARG;
    if (desc->dw == 0u || desc->dw > BM_TNS_MAX_DW) return BM_ERR_ARG;
    if ((desc->flags & ~BM_TNS_FLAG_MPO_BATCHED) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_tns_dmrg_desc_check(const bm_tns_dmrg_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_TNS_MAX_BATCH) return BM_ERR_ARG;
    if (desc->L < BM_TNS_MIN_L || desc->L > BM_TNS_MAX_L) return BM_ERR_ARG;
    if (desc->d < BM_TNS_MIN_D || desc->d > BM_TNS_MAX_D) return BM_ERR_ARG;
    if (desc->chi == 0u || desc->chi > BM_TNS_MAX_CHI) return BM_ERR_ARG;
    if (desc->dw == 0u || desc->dw > BM_TNS_MAX_DW) return BM_ERR_ARG;
    if (desc->n_sweeps == 0u || desc->n_sweeps > BM_TNS_MAX_SWEEPS) {
        return BM_ERR_ARG;
    }
    if (desc->lanczos_iters != 0u &&
        (desc->lanczos_iters < 2u || desc->lanczos_iters > BM_TNS_MAX_LANCZOS)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->cutoff) || desc->cutoff < 0.0f) return BM_ERR_ARG;
    if ((desc->flags & ~BM_TNS_FLAG_MPO_BATCHED) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

static inline void mpo_set2(float *W, uint32_t dw, uint32_t wl, uint32_t wr,
                            float a00, float a01, float a10, float a11)
{
    float *p = W + ((size_t)wl * dw + wr) * 4u;
    p[0] = a00;
    p[1] = a01;
    p[2] = a10;
    p[3] = a11;
}

bm_status bm_tns_mpo_heisenberg_xxz_f32(uint32_t L, float jxy, float jz,
                                        float hz, float *mpo_out)
{
    if (L < BM_TNS_MIN_L || L > BM_TNS_MAX_L || mpo_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(jxy) || !isfinite(jz) || !isfinite(hz)) {
        return BM_ERR_NONFINITE;
    }
    const uint32_t dw = 5u;
    memset(mpo_out, 0, (size_t)L * 100u * sizeof(float));
    for (uint32_t i = 0u; i < L; i++) {
        float *Wi = mpo_out + (size_t)i * 100u;
        if (i == 0u) {
            mpo_set2(Wi, dw, 0u, 0u, 1.0f, 0.0f, 0.0f, 1.0f);
            mpo_set2(Wi, dw, 0u, 1u, 0.0f, 0.5f * jxy, 0.0f, 0.0f);
            mpo_set2(Wi, dw, 0u, 2u, 0.0f, 0.0f, 0.5f * jxy, 0.0f);
            mpo_set2(Wi, dw, 0u, 3u, 0.5f * jz, 0.0f, 0.0f, -0.5f * jz);
            mpo_set2(Wi, dw, 0u, 4u, -0.5f * hz, 0.0f, 0.0f, 0.5f * hz);
        } else if (i + 1u == L) {
            mpo_set2(Wi, dw, 0u, 0u, -0.5f * hz, 0.0f, 0.0f, 0.5f * hz);
            mpo_set2(Wi, dw, 1u, 0u, 0.0f, 0.0f, 1.0f, 0.0f);
            mpo_set2(Wi, dw, 2u, 0u, 0.0f, 1.0f, 0.0f, 0.0f);
            mpo_set2(Wi, dw, 3u, 0u, 0.5f, 0.0f, 0.0f, -0.5f);
            mpo_set2(Wi, dw, 4u, 0u, 1.0f, 0.0f, 0.0f, 1.0f);
        } else {
            mpo_set2(Wi, dw, 0u, 0u, 1.0f, 0.0f, 0.0f, 1.0f);
            mpo_set2(Wi, dw, 0u, 1u, 0.0f, 0.5f * jxy, 0.0f, 0.0f);
            mpo_set2(Wi, dw, 0u, 2u, 0.0f, 0.0f, 0.5f * jxy, 0.0f);
            mpo_set2(Wi, dw, 0u, 3u, 0.5f * jz, 0.0f, 0.0f, -0.5f * jz);
            mpo_set2(Wi, dw, 0u, 4u, -0.5f * hz, 0.0f, 0.0f, 0.5f * hz);
            mpo_set2(Wi, dw, 1u, 4u, 0.0f, 0.0f, 1.0f, 0.0f);
            mpo_set2(Wi, dw, 2u, 4u, 0.0f, 1.0f, 0.0f, 0.0f);
            mpo_set2(Wi, dw, 3u, 4u, 0.5f, 0.0f, 0.0f, -0.5f);
            mpo_set2(Wi, dw, 4u, 4u, 1.0f, 0.0f, 0.0f, 1.0f);
        }
    }
    return BM_OK;
}

bm_status bm_tns_mpo_tfim_f32(uint32_t L, float jz, float hx, float *mpo_out)
{
    if (L < BM_TNS_MIN_L || L > BM_TNS_MAX_L || mpo_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(jz) || !isfinite(hx)) return BM_ERR_NONFINITE;
    const uint32_t dw = 3u;
    memset(mpo_out, 0, (size_t)L * 36u * sizeof(float));
    for (uint32_t i = 0u; i < L; i++) {
        float *Wi = mpo_out + (size_t)i * 36u;
        if (i == 0u) {
            mpo_set2(Wi, dw, 0u, 0u, 1.0f, 0.0f, 0.0f, 1.0f);
            mpo_set2(Wi, dw, 0u, 1u, -jz, 0.0f, 0.0f, jz);
            mpo_set2(Wi, dw, 0u, 2u, 0.0f, -hx, -hx, 0.0f);
        } else if (i + 1u == L) {
            mpo_set2(Wi, dw, 0u, 0u, 0.0f, -hx, -hx, 0.0f);
            mpo_set2(Wi, dw, 1u, 0u, 1.0f, 0.0f, 0.0f, -1.0f);
            mpo_set2(Wi, dw, 2u, 0u, 1.0f, 0.0f, 0.0f, 1.0f);
        } else {
            mpo_set2(Wi, dw, 0u, 0u, 1.0f, 0.0f, 0.0f, 1.0f);
            mpo_set2(Wi, dw, 0u, 1u, -jz, 0.0f, 0.0f, jz);
            mpo_set2(Wi, dw, 0u, 2u, 0.0f, -hx, -hx, 0.0f);
            mpo_set2(Wi, dw, 1u, 2u, 1.0f, 0.0f, 0.0f, -1.0f);
            mpo_set2(Wi, dw, 2u, 2u, 1.0f, 0.0f, 0.0f, 1.0f);
        }
    }
    return BM_OK;
}

// Pure-baremetal symmetric double Jacobi eigensolver for tiny n <= 16 matrices.
static void sym_eig_f64_small(uint32_t n, double *A, double *V, double *w)
{
    double amax = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            V[i * n + j] = (i == j) ? 1.0 : 0.0;
            const double av = fabs(A[i * n + j]);
            if (av > amax) amax = av;
        }
    }
    if (amax == 0.0) {
        for (uint32_t i = 0u; i < n; i++) w[i] = 0.0;
        return;
    }
    for (uint32_t sweep = 0u; sweep < 64u; sweep++) {
        double off = 0.0;
        for (uint32_t p = 0u; p < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                off += fabs(A[p * n + q]);
            }
        }
        if (off <= 1e-15 * (double)n * amax) break;
        for (uint32_t p = 0u; p < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                const double apq = A[p * n + q];
                if (fabs(apq) <= 1e-16 * amax) continue;
                const double app = A[p * n + p], aqq = A[q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t =
                    (tau >= 0.0) ? (1.0 / (tau + hypot(1.0, tau)))
                                 : (-1.0 / (-tau + hypot(1.0, tau)));
                const double c = 1.0 / hypot(1.0, t);
                const double s = t * c;
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;
                for (uint32_t k = 0u; k < n; k++) {
                    if (k == p || k == q) continue;
                    const double akp = A[k * n + p], akq = A[k * n + q];
                    A[k * n + p] = A[p * n + k] = c * akp - s * akq;
                    A[k * n + q] = A[q * n + k] = s * akp + c * akq;
                }
                for (uint32_t k = 0u; k < n; k++) {
                    const double vkp = V[k * n + p], vkq = V[k * n + q];
                    V[k * n + p] = c * vkp - s * vkq;
                    V[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) w[i] = A[i * n + i];
}

bm_status bm_tns_tebd_gate_exp_f32(uint32_t d, const float *h_mat, float dt,
                                   int imag_time, float *gate_out)
{
    if (d < BM_TNS_MIN_D || d > BM_TNS_MAX_D || h_mat == NULL ||
        gate_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(dt)) return BM_ERR_NONFINITE;
    const uint32_t n = d * d;
    double A[256], V[256], w[16];
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            const float hij = h_mat[i * n + j];
            if (!isfinite(hij)) return BM_ERR_NONFINITE;
            A[i * n + j] = 0.5 * ((double)hij + (double)h_mat[j * n + i]);
        }
    }
    sym_eig_f64_small(n, A, V, w);
    if (imag_time) {
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                double s = 0.0;
                for (uint32_t k = 0u; k < n; k++) {
                    s += V[i * n + k] * exp(-(double)dt * w[k]) * V[j * n + k];
                }
                const float v = (float)s;
                if (!isfinite(v)) return BM_ERR_NONFINITE;
                gate_out[i * n + j] = v;
            }
        }
    } else {
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                double sr = 0.0, si = 0.0;
                for (uint32_t k = 0u; k < n; k++) {
                    const double ang = -(double)dt * w[k];
                    const double vv = V[i * n + k] * V[j * n + k];
                    sr += vv * cos(ang);
                    si += vv * sin(ang);
                }
                const float fr = (float)sr, fi = (float)si;
                if (!isfinite(fr) || !isfinite(fi)) return BM_ERR_NONFINITE;
                gate_out[2u * (i * n + j)] = fr;
                gate_out[2u * (i * n + j) + 1u] = fi;
            }
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pure Normal-Mode NEON Small/Medium GEMM Primitives (Real & Complex)
// ---------------------------------------------------------------------------

// C[M, N] = beta * C + alpha * A[M, K] * B[K, N] (row-major)
static void neon_gemm_nn_f32(uint32_t M, uint32_t N, uint32_t K, float alpha,
                             const float *A, uint32_t lda, const float *B,
                             uint32_t ldb, float beta, float *C, uint32_t ldc)
{
    const int a_one = (alpha == 1.0f);
    const int b_zero = (beta == 0.0f);
    const int b_one = (beta == 1.0f);
    const float32x4_t valpha = vdupq_n_f32(alpha);
    const float32x4_t vbeta = vdupq_n_f32(beta);
    uint32_t i = 0u;
    for (; i + 4u <= M; i += 4u) {
        const float *a0 = A + (size_t)(i + 0u) * lda;
        const float *a1 = A + (size_t)(i + 1u) * lda;
        const float *a2 = A + (size_t)(i + 2u) * lda;
        const float *a3 = A + (size_t)(i + 3u) * lda;
        float *c0 = C + (size_t)(i + 0u) * ldc;
        float *c1 = C + (size_t)(i + 1u) * ldc;
        float *c2 = C + (size_t)(i + 2u) * ldc;
        float *c3 = C + (size_t)(i + 3u) * ldc;
        uint32_t j = 0u;
        for (; j + 12u <= N; j += 12u) {
            float32x4_t s00 = vdupq_n_f32(0.0f), s01 = vdupq_n_f32(0.0f), s02 = vdupq_n_f32(0.0f);
            float32x4_t s10 = vdupq_n_f32(0.0f), s11 = vdupq_n_f32(0.0f), s12 = vdupq_n_f32(0.0f);
            float32x4_t s20 = vdupq_n_f32(0.0f), s21 = vdupq_n_f32(0.0f), s22 = vdupq_n_f32(0.0f);
            float32x4_t s30 = vdupq_n_f32(0.0f), s31 = vdupq_n_f32(0.0f), s32 = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                const float32x4_t av0 = vld1q_f32(a0 + k);
                const float32x4_t av1 = vld1q_f32(a1 + k);
                const float32x4_t av2 = vld1q_f32(a2 + k);
                const float32x4_t av3 = vld1q_f32(a3 + k);
#define NN4X12_STEP(IDX) do {                                                  \
    const float *bk = B + (size_t)(k + (IDX)) * ldb + j;                       \
    const float32x4_t b0 = vld1q_f32(bk);                                      \
    const float32x4_t b1 = vld1q_f32(bk + 4u);                                 \
    const float32x4_t b2 = vld1q_f32(bk + 8u);                                 \
    s00 = vfmaq_laneq_f32(s00, b0, av0, IDX);                                  \
    s01 = vfmaq_laneq_f32(s01, b1, av0, IDX);                                  \
    s02 = vfmaq_laneq_f32(s02, b2, av0, IDX);                                  \
    s10 = vfmaq_laneq_f32(s10, b0, av1, IDX);                                  \
    s11 = vfmaq_laneq_f32(s11, b1, av1, IDX);                                  \
    s12 = vfmaq_laneq_f32(s12, b2, av1, IDX);                                  \
    s20 = vfmaq_laneq_f32(s20, b0, av2, IDX);                                  \
    s21 = vfmaq_laneq_f32(s21, b1, av2, IDX);                                  \
    s22 = vfmaq_laneq_f32(s22, b2, av2, IDX);                                  \
    s30 = vfmaq_laneq_f32(s30, b0, av3, IDX);                                  \
    s31 = vfmaq_laneq_f32(s31, b1, av3, IDX);                                  \
    s32 = vfmaq_laneq_f32(s32, b2, av3, IDX);                                  \
} while (0)
                NN4X12_STEP(0);
                NN4X12_STEP(1);
                NN4X12_STEP(2);
                NN4X12_STEP(3);
#undef NN4X12_STEP
            }
            for (; k < K; k++) {
                const float *bk = B + (size_t)k * ldb + j;
                const float32x4_t b0 = vld1q_f32(bk);
                const float32x4_t b1 = vld1q_f32(bk + 4u);
                const float32x4_t b2 = vld1q_f32(bk + 8u);
                const float32x4_t v0 = vdupq_n_f32(a0[k]);
                const float32x4_t v1 = vdupq_n_f32(a1[k]);
                const float32x4_t v2 = vdupq_n_f32(a2[k]);
                const float32x4_t v3 = vdupq_n_f32(a3[k]);
                s00 = vfmaq_f32(s00, v0, b0); s01 = vfmaq_f32(s01, v0, b1); s02 = vfmaq_f32(s02, v0, b2);
                s10 = vfmaq_f32(s10, v1, b0); s11 = vfmaq_f32(s11, v1, b1); s12 = vfmaq_f32(s12, v1, b2);
                s20 = vfmaq_f32(s20, v2, b0); s21 = vfmaq_f32(s21, v2, b1); s22 = vfmaq_f32(s22, v2, b2);
                s30 = vfmaq_f32(s30, v3, b0); s31 = vfmaq_f32(s31, v3, b1); s32 = vfmaq_f32(s32, v3, b2);
            }
#define STORE_V(PTR, S) do {                                                   \
    float32x4_t res = a_one ? (S) : vmulq_f32(valpha, (S));                    \
    if (b_one) res = vaddq_f32(res, vld1q_f32(PTR));                           \
    else if (!b_zero) res = vfmaq_f32(res, vbeta, vld1q_f32(PTR));             \
    vst1q_f32((PTR), res);                                                     \
} while (0)
            STORE_V(c0 + j, s00); STORE_V(c0 + j + 4u, s01); STORE_V(c0 + j + 8u, s02);
            STORE_V(c1 + j, s10); STORE_V(c1 + j + 4u, s11); STORE_V(c1 + j + 8u, s12);
            STORE_V(c2 + j, s20); STORE_V(c2 + j + 4u, s21); STORE_V(c2 + j + 8u, s22);
            STORE_V(c3 + j, s30); STORE_V(c3 + j + 4u, s31); STORE_V(c3 + j + 8u, s32);
        }
        for (; j + 4u <= N; j += 4u) {
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < K; k++) {
                const float32x4_t b0 = vld1q_f32(B + (size_t)k * ldb + j);
                s0 = vfmaq_f32(s0, vdupq_n_f32(a0[k]), b0);
                s1 = vfmaq_f32(s1, vdupq_n_f32(a1[k]), b0);
                s2 = vfmaq_f32(s2, vdupq_n_f32(a2[k]), b0);
                s3 = vfmaq_f32(s3, vdupq_n_f32(a3[k]), b0);
            }
            STORE_V(c0 + j, s0); STORE_V(c1 + j, s1);
            STORE_V(c2 + j, s2); STORE_V(c3 + j, s3);
        }
        for (; j < N; j++) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                const float bkj = B[(size_t)k * ldb + j];
                s0 += a0[k] * bkj; s1 += a1[k] * bkj;
                s2 += a2[k] * bkj; s3 += a3[k] * bkj;
            }
            c0[j] = (b_zero ? 0.0f : beta * c0[j]) + alpha * s0;
            c1[j] = (b_zero ? 0.0f : beta * c1[j]) + alpha * s1;
            c2[j] = (b_zero ? 0.0f : beta * c2[j]) + alpha * s2;
            c3[j] = (b_zero ? 0.0f : beta * c3[j]) + alpha * s3;
        }
    }
    for (; i < M; i++) {
        const float *ai = A + (size_t)i * lda;
        float *ci = C + (size_t)i * ldc;
        if (b_zero) {
            memset(ci, 0, (size_t)N * sizeof(float));
        } else if (!b_one) {
            uint32_t j = 0u;
            for (; j + 4u <= N; j += 4u) {
                vst1q_f32(ci + j, vmulq_f32(vld1q_f32(ci + j), vbeta));
            }
            for (; j < N; j++) ci[j] *= beta;
        }
        for (uint32_t k = 0u; k < K; k++) {
            const float a = alpha * ai[k];
            const float *bk = B + (size_t)k * ldb;
            uint32_t j = 0u;
            const float32x4_t va = vdupq_n_f32(a);
            for (; j + 4u <= N; j += 4u) {
                vst1q_f32(ci + j,
                          vfmaq_f32(vld1q_f32(ci + j), va, vld1q_f32(bk + j)));
            }
            for (; j < N; j++) ci[j] += a * bk[j];
        }
    }
#undef STORE_V
}

// C[M, N] = beta * C + alpha * A^T[M, K] * B[K, N] (A is [K, M])
// Register-blocked 4x12 microkernel: keeps all C accumulators in registers across K!
static void neon_gemm_tn_f32(uint32_t M, uint32_t N, uint32_t K, float alpha,
                             const float *A, uint32_t lda, const float *B,
                             uint32_t ldb, float beta, float *C, uint32_t ldc)
{
    const int a_one = (alpha == 1.0f);
    const int b_zero = (beta == 0.0f);
    const int b_one = (beta == 1.0f);
    const float32x4_t valpha = vdupq_n_f32(alpha);
    const float32x4_t vbeta = vdupq_n_f32(beta);
#define STORE_V(PTR, S) do {                                                   \
    float32x4_t res = a_one ? (S) : vmulq_f32(valpha, (S));                    \
    if (b_one) res = vaddq_f32(res, vld1q_f32(PTR));                           \
    else if (!b_zero) res = vfmaq_f32(res, vbeta, vld1q_f32(PTR));             \
    vst1q_f32((PTR), res);                                                     \
} while (0)
    uint32_t i = 0u;
    for (; i + 4u <= M; i += 4u) {
        float *c0 = C + (size_t)(i + 0u) * ldc;
        float *c1 = C + (size_t)(i + 1u) * ldc;
        float *c2 = C + (size_t)(i + 2u) * ldc;
        float *c3 = C + (size_t)(i + 3u) * ldc;
        uint32_t j = 0u;
        for (; j + 12u <= N; j += 12u) {
            float32x4_t s00 = vdupq_n_f32(0.0f), s01 = vdupq_n_f32(0.0f), s02 = vdupq_n_f32(0.0f);
            float32x4_t s10 = vdupq_n_f32(0.0f), s11 = vdupq_n_f32(0.0f), s12 = vdupq_n_f32(0.0f);
            float32x4_t s20 = vdupq_n_f32(0.0f), s21 = vdupq_n_f32(0.0f), s22 = vdupq_n_f32(0.0f);
            float32x4_t s30 = vdupq_n_f32(0.0f), s31 = vdupq_n_f32(0.0f), s32 = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < K; k++) {
                const float32x4_t av = vld1q_f32(A + (size_t)k * lda + i);
                const float *bk = B + (size_t)k * ldb + j;
                const float32x4_t b0 = vld1q_f32(bk);
                const float32x4_t b1 = vld1q_f32(bk + 4u);
                const float32x4_t b2 = vld1q_f32(bk + 8u);
                s00 = vfmaq_laneq_f32(s00, b0, av, 0);
                s01 = vfmaq_laneq_f32(s01, b1, av, 0);
                s02 = vfmaq_laneq_f32(s02, b2, av, 0);
                s10 = vfmaq_laneq_f32(s10, b0, av, 1);
                s11 = vfmaq_laneq_f32(s11, b1, av, 1);
                s12 = vfmaq_laneq_f32(s12, b2, av, 1);
                s20 = vfmaq_laneq_f32(s20, b0, av, 2);
                s21 = vfmaq_laneq_f32(s21, b1, av, 2);
                s22 = vfmaq_laneq_f32(s22, b2, av, 2);
                s30 = vfmaq_laneq_f32(s30, b0, av, 3);
                s31 = vfmaq_laneq_f32(s31, b1, av, 3);
                s32 = vfmaq_laneq_f32(s32, b2, av, 3);
            }
            STORE_V(c0 + j, s00); STORE_V(c0 + j + 4u, s01); STORE_V(c0 + j + 8u, s02);
            STORE_V(c1 + j, s10); STORE_V(c1 + j + 4u, s11); STORE_V(c1 + j + 8u, s12);
            STORE_V(c2 + j, s20); STORE_V(c2 + j + 4u, s21); STORE_V(c2 + j + 8u, s22);
            STORE_V(c3 + j, s30); STORE_V(c3 + j + 4u, s31); STORE_V(c3 + j + 8u, s32);
        }
        for (; j + 4u <= N; j += 4u) {
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < K; k++) {
                const float32x4_t av = vld1q_f32(A + (size_t)k * lda + i);
                const float32x4_t b0 = vld1q_f32(B + (size_t)k * ldb + j);
                s0 = vfmaq_laneq_f32(s0, b0, av, 0);
                s1 = vfmaq_laneq_f32(s1, b0, av, 1);
                s2 = vfmaq_laneq_f32(s2, b0, av, 2);
                s3 = vfmaq_laneq_f32(s3, b0, av, 3);
            }
            STORE_V(c0 + j, s0); STORE_V(c1 + j, s1);
            STORE_V(c2 + j, s2); STORE_V(c3 + j, s3);
        }
        for (; j < N; j++) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                const float *ak = A + (size_t)k * lda + i;
                const float bkj = B[(size_t)k * ldb + j];
                s0 += ak[0] * bkj; s1 += ak[1] * bkj;
                s2 += ak[2] * bkj; s3 += ak[3] * bkj;
            }
            c0[j] = (b_zero ? 0.0f : beta * c0[j]) + alpha * s0;
            c1[j] = (b_zero ? 0.0f : beta * c1[j]) + alpha * s1;
            c2[j] = (b_zero ? 0.0f : beta * c2[j]) + alpha * s2;
            c3[j] = (b_zero ? 0.0f : beta * c3[j]) + alpha * s3;
        }
    }
    for (; i < M; i++) {
        float *ci = C + (size_t)i * ldc;
        if (b_zero) {
            memset(ci, 0, (size_t)N * sizeof(float));
        } else if (!b_one) {
            for (uint32_t j = 0u; j < N; j++) ci[j] *= beta;
        }
        for (uint32_t k = 0u; k < K; k++) {
            const float a = alpha * A[(size_t)k * lda + i];
            const float *bk = B + (size_t)k * ldb;
            uint32_t j = 0u;
            const float32x4_t va = vdupq_n_f32(a);
            for (; j + 4u <= N; j += 4u) {
                vst1q_f32(ci + j,
                          vfmaq_f32(vld1q_f32(ci + j), va, vld1q_f32(bk + j)));
            }
            for (; j < N; j++) ci[j] += a * bk[j];
        }
    }
#undef STORE_V
}

// C[M, N] = beta * C + alpha * A[M, K] * B^T[K, N] (B is [N, K])
// Register-blocked 4x4 microkernel: reuses 4 rows of A against 4 rows of B!
static void neon_gemm_nt_f32(uint32_t M, uint32_t N, uint32_t K, float alpha,
                             const float *A, uint32_t lda, const float *B,
                             uint32_t ldb, float beta, float *C, uint32_t ldc)
{
    const int a_one = (alpha == 1.0f);
    const int b_zero = (beta == 0.0f);
    const int b_one = (beta == 1.0f);
    const float32x4_t valpha = vdupq_n_f32(alpha);
    const float32x4_t vbeta = vdupq_n_f32(beta);
    uint32_t i = 0u;
    for (; i + 4u <= M; i += 4u) {
        const float *a0 = A + (size_t)(i + 0u) * lda;
        const float *a1 = A + (size_t)(i + 1u) * lda;
        const float *a2 = A + (size_t)(i + 2u) * lda;
        const float *a3 = A + (size_t)(i + 3u) * lda;
        float *c0 = C + (size_t)(i + 0u) * ldc;
        float *c1 = C + (size_t)(i + 1u) * ldc;
        float *c2 = C + (size_t)(i + 2u) * ldc;
        float *c3 = C + (size_t)(i + 3u) * ldc;
        uint32_t j = 0u;
        for (; j + 4u <= N; j += 4u) {
            const float *b0 = B + (size_t)(j + 0u) * ldb;
            const float *b1 = B + (size_t)(j + 1u) * ldb;
            const float *b2 = B + (size_t)(j + 2u) * ldb;
            const float *b3 = B + (size_t)(j + 3u) * ldb;
            float32x4_t d00 = vdupq_n_f32(0.0f), d01 = vdupq_n_f32(0.0f), d02 = vdupq_n_f32(0.0f), d03 = vdupq_n_f32(0.0f);
            float32x4_t d10 = vdupq_n_f32(0.0f), d11 = vdupq_n_f32(0.0f), d12 = vdupq_n_f32(0.0f), d13 = vdupq_n_f32(0.0f);
            float32x4_t d20 = vdupq_n_f32(0.0f), d21 = vdupq_n_f32(0.0f), d22 = vdupq_n_f32(0.0f), d23 = vdupq_n_f32(0.0f);
            float32x4_t d30 = vdupq_n_f32(0.0f), d31 = vdupq_n_f32(0.0f), d32 = vdupq_n_f32(0.0f), d33 = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                const float32x4_t va0 = vld1q_f32(a0 + k), va1 = vld1q_f32(a1 + k);
                const float32x4_t va2 = vld1q_f32(a2 + k), va3 = vld1q_f32(a3 + k);
                const float32x4_t vb0 = vld1q_f32(b0 + k), vb1 = vld1q_f32(b1 + k);
                const float32x4_t vb2 = vld1q_f32(b2 + k), vb3 = vld1q_f32(b3 + k);
                d00 = vfmaq_f32(d00, va0, vb0); d01 = vfmaq_f32(d01, va0, vb1); d02 = vfmaq_f32(d02, va0, vb2); d03 = vfmaq_f32(d03, va0, vb3);
                d10 = vfmaq_f32(d10, va1, vb0); d11 = vfmaq_f32(d11, va1, vb1); d12 = vfmaq_f32(d12, va1, vb2); d13 = vfmaq_f32(d13, va1, vb3);
                d20 = vfmaq_f32(d20, va2, vb0); d21 = vfmaq_f32(d21, va2, vb1); d22 = vfmaq_f32(d22, va2, vb2); d23 = vfmaq_f32(d23, va2, vb3);
                d30 = vfmaq_f32(d30, va3, vb0); d31 = vfmaq_f32(d31, va3, vb1); d32 = vfmaq_f32(d32, va3, vb2); d33 = vfmaq_f32(d33, va3, vb3);
            }
            float32x4_t r0 = vpaddq_f32(vpaddq_f32(d00, d01), vpaddq_f32(d02, d03));
            float32x4_t r1 = vpaddq_f32(vpaddq_f32(d10, d11), vpaddq_f32(d12, d13));
            float32x4_t r2 = vpaddq_f32(vpaddq_f32(d20, d21), vpaddq_f32(d22, d23));
            float32x4_t r3 = vpaddq_f32(vpaddq_f32(d30, d31), vpaddq_f32(d32, d33));
            if (k < K) {
                float t0[4] = {0}, t1[4] = {0}, t2[4] = {0}, t3[4] = {0};
                for (; k < K; k++) {
                    const float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                    const float y0 = b0[k], y1 = b1[k], y2 = b2[k], y3 = b3[k];
                    t0[0] += x0 * y0; t0[1] += x0 * y1; t0[2] += x0 * y2; t0[3] += x0 * y3;
                    t1[0] += x1 * y0; t1[1] += x1 * y1; t1[2] += x1 * y2; t1[3] += x1 * y3;
                    t2[0] += x2 * y0; t2[1] += x2 * y1; t2[2] += x2 * y2; t2[3] += x2 * y3;
                    t3[0] += x3 * y0; t3[1] += x3 * y1; t3[2] += x3 * y2; t3[3] += x3 * y3;
                }
                r0 = vaddq_f32(r0, vld1q_f32(t0));
                r1 = vaddq_f32(r1, vld1q_f32(t1));
                r2 = vaddq_f32(r2, vld1q_f32(t2));
                r3 = vaddq_f32(r3, vld1q_f32(t3));
            }
#define STORE_NT(PTR, R) do {                                                  \
    float32x4_t res = a_one ? (R) : vmulq_f32(valpha, (R));                    \
    if (b_one) res = vaddq_f32(res, vld1q_f32(PTR));                           \
    else if (!b_zero) res = vfmaq_f32(res, vbeta, vld1q_f32(PTR));             \
    vst1q_f32((PTR), res);                                                     \
} while (0)
            STORE_NT(c0 + j, r0); STORE_NT(c1 + j, r1);
            STORE_NT(c2 + j, r2); STORE_NT(c3 + j, r3);
#undef STORE_NT
        }
        for (; j < N; j++) {
            const float *bj = B + (size_t)j * ldb;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                const float32x4_t bv = vld1q_f32(bj + k);
                s0 = vfmaq_f32(s0, vld1q_f32(a0 + k), bv);
                s1 = vfmaq_f32(s1, vld1q_f32(a1 + k), bv);
                s2 = vfmaq_f32(s2, vld1q_f32(a2 + k), bv);
                s3 = vfmaq_f32(s3, vld1q_f32(a3 + k), bv);
            }
            float d0 = vaddvq_f32(s0), d1 = vaddvq_f32(s1);
            float d2 = vaddvq_f32(s2), d3 = vaddvq_f32(s3);
            for (; k < K; k++) {
                const float bv = bj[k];
                d0 += a0[k] * bv; d1 += a1[k] * bv; d2 += a2[k] * bv; d3 += a3[k] * bv;
            }
            c0[j] = (b_zero ? 0.0f : beta * c0[j]) + alpha * d0;
            c1[j] = (b_zero ? 0.0f : beta * c1[j]) + alpha * d1;
            c2[j] = (b_zero ? 0.0f : beta * c2[j]) + alpha * d2;
            c3[j] = (b_zero ? 0.0f : beta * c3[j]) + alpha * d3;
        }
    }
    for (; i < M; i++) {
        const float *ai = A + (size_t)i * lda;
        float *ci = C + (size_t)i * ldc;
        uint32_t j = 0u;
        for (; j + 4u <= N; j += 4u) {
            const float *b0 = B + (size_t)(j + 0u) * ldb;
            const float *b1 = B + (size_t)(j + 1u) * ldb;
            const float *b2 = B + (size_t)(j + 2u) * ldb;
            const float *b3 = B + (size_t)(j + 3u) * ldb;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                const float32x4_t av = vld1q_f32(ai + k);
                s0 = vfmaq_f32(s0, av, vld1q_f32(b0 + k));
                s1 = vfmaq_f32(s1, av, vld1q_f32(b1 + k));
                s2 = vfmaq_f32(s2, av, vld1q_f32(b2 + k));
                s3 = vfmaq_f32(s3, av, vld1q_f32(b3 + k));
            }
            float d0 = vaddvq_f32(s0), d1 = vaddvq_f32(s1);
            float d2 = vaddvq_f32(s2), d3 = vaddvq_f32(s3);
            for (; k < K; k++) {
                const float av = ai[k];
                d0 += av * b0[k]; d1 += av * b1[k]; d2 += av * b2[k]; d3 += av * b3[k];
            }
            ci[j + 0u] = (b_zero ? 0.0f : beta * ci[j + 0u]) + alpha * d0;
            ci[j + 1u] = (b_zero ? 0.0f : beta * ci[j + 1u]) + alpha * d1;
            ci[j + 2u] = (b_zero ? 0.0f : beta * ci[j + 2u]) + alpha * d2;
            ci[j + 3u] = (b_zero ? 0.0f : beta * ci[j + 3u]) + alpha * d3;
        }
        for (; j < N; j++) {
            const float *bj = B + (size_t)j * ldb;
            float32x4_t s = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                s = vfmaq_f32(s, vld1q_f32(ai + k), vld1q_f32(bj + k));
            }
            float d = vaddvq_f32(s);
            for (; k < K; k++) d += ai[k] * bj[k];
            ci[j] = (b_zero ? 0.0f : beta * ci[j]) + alpha * d;
        }
    }
}

// Complex interleaved {re, im}: C[M, N] = beta * C + A[M, K] * B[K, N]
// Register-blocked 4x4 complex microkernel (8 NEON accumulators kept across K!).
static void neon_cgemm_nn_f32(uint32_t M, uint32_t N, uint32_t K,
                              const float *A, uint32_t lda, const float *B,
                              uint32_t ldb, float beta, float *C, uint32_t ldc)
{
    const int b_zero = (beta == 0.0f), b_one = (beta == 1.0f);
    const float32x4_t vbeta = vdupq_n_f32(beta);
    uint32_t i = 0u;
    for (; i + 4u <= M; i += 4u) {
        const float *a0 = A + (size_t)(i + 0u) * lda * 2u;
        const float *a1 = A + (size_t)(i + 1u) * lda * 2u;
        const float *a2 = A + (size_t)(i + 2u) * lda * 2u;
        const float *a3 = A + (size_t)(i + 3u) * lda * 2u;
        float *c0 = C + (size_t)(i + 0u) * ldc * 2u;
        float *c1 = C + (size_t)(i + 1u) * ldc * 2u;
        float *c2 = C + (size_t)(i + 2u) * ldc * 2u;
        float *c3 = C + (size_t)(i + 3u) * ldc * 2u;
        uint32_t j = 0u;
        for (; j + 4u <= N; j += 4u) {
            float32x4_t r0 = vdupq_n_f32(0.0f), m0 = vdupq_n_f32(0.0f);
            float32x4_t r1 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
            float32x4_t r2 = vdupq_n_f32(0.0f), m2 = vdupq_n_f32(0.0f);
            float32x4_t r3 = vdupq_n_f32(0.0f), m3 = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < K; k++) {
                const float32x4x2_t bv = vld2q_f32(B + ((size_t)k * ldb + j) * 2u);
                const float32x4_t ar0 = vdupq_n_f32(a0[2u * k]), ai0 = vdupq_n_f32(a0[2u * k + 1u]);
                const float32x4_t ar1 = vdupq_n_f32(a1[2u * k]), ai1 = vdupq_n_f32(a1[2u * k + 1u]);
                const float32x4_t ar2 = vdupq_n_f32(a2[2u * k]), ai2 = vdupq_n_f32(a2[2u * k + 1u]);
                const float32x4_t ar3 = vdupq_n_f32(a3[2u * k]), ai3 = vdupq_n_f32(a3[2u * k + 1u]);
                r0 = vfmaq_f32(r0, ar0, bv.val[0]); r0 = vfmsq_f32(r0, ai0, bv.val[1]);
                m0 = vfmaq_f32(m0, ar0, bv.val[1]); m0 = vfmaq_f32(m0, ai0, bv.val[0]);
                r1 = vfmaq_f32(r1, ar1, bv.val[0]); r1 = vfmsq_f32(r1, ai1, bv.val[1]);
                m1 = vfmaq_f32(m1, ar1, bv.val[1]); m1 = vfmaq_f32(m1, ai1, bv.val[0]);
                r2 = vfmaq_f32(r2, ar2, bv.val[0]); r2 = vfmsq_f32(r2, ai2, bv.val[1]);
                m2 = vfmaq_f32(m2, ar2, bv.val[1]); m2 = vfmaq_f32(m2, ai2, bv.val[0]);
                r3 = vfmaq_f32(r3, ar3, bv.val[0]); r3 = vfmsq_f32(r3, ai3, bv.val[1]);
                m3 = vfmaq_f32(m3, ar3, bv.val[1]); m3 = vfmaq_f32(m3, ai3, bv.val[0]);
            }
#define STORE_CV(PTR, RV, MV) do {                                             \
    float32x4x2_t out = {{(RV), (MV)}};                                        \
    if (!b_zero) {                                                             \
        float32x4x2_t old = vld2q_f32(PTR);                                    \
        if (b_one) {                                                           \
            out.val[0] = vaddq_f32(out.val[0], old.val[0]);                    \
            out.val[1] = vaddq_f32(out.val[1], old.val[1]);                    \
        } else {                                                               \
            out.val[0] = vfmaq_f32(out.val[0], vbeta, old.val[0]);             \
            out.val[1] = vfmaq_f32(out.val[1], vbeta, old.val[1]);             \
        }                                                                      \
    }                                                                          \
    vst2q_f32((PTR), out);                                                     \
} while (0)
            STORE_CV(c0 + 2u * j, r0, m0); STORE_CV(c1 + 2u * j, r1, m1);
            STORE_CV(c2 + 2u * j, r2, m2); STORE_CV(c3 + 2u * j, r3, m3);
        }
        for (; j < N; j++) {
            float sr0 = 0.0f, sm0 = 0.0f, sr1 = 0.0f, sm1 = 0.0f;
            float sr2 = 0.0f, sm2 = 0.0f, sr3 = 0.0f, sm3 = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                const float br = B[((size_t)k * ldb + j) * 2u];
                const float bm = B[((size_t)k * ldb + j) * 2u + 1u];
                sr0 += a0[2u * k] * br - a0[2u * k + 1u] * bm;
                sm0 += a0[2u * k] * bm + a0[2u * k + 1u] * br;
                sr1 += a1[2u * k] * br - a1[2u * k + 1u] * bm;
                sm1 += a1[2u * k] * bm + a1[2u * k + 1u] * br;
                sr2 += a2[2u * k] * br - a2[2u * k + 1u] * bm;
                sm2 += a2[2u * k] * bm + a2[2u * k + 1u] * br;
                sr3 += a3[2u * k] * br - a3[2u * k + 1u] * bm;
                sm3 += a3[2u * k] * bm + a3[2u * k + 1u] * br;
            }
            c0[2u * j] = (b_zero ? 0.0f : beta * c0[2u * j]) + sr0;
            c0[2u * j + 1u] = (b_zero ? 0.0f : beta * c0[2u * j + 1u]) + sm0;
            c1[2u * j] = (b_zero ? 0.0f : beta * c1[2u * j]) + sr1;
            c1[2u * j + 1u] = (b_zero ? 0.0f : beta * c1[2u * j + 1u]) + sm1;
            c2[2u * j] = (b_zero ? 0.0f : beta * c2[2u * j]) + sr2;
            c2[2u * j + 1u] = (b_zero ? 0.0f : beta * c2[2u * j + 1u]) + sm2;
            c3[2u * j] = (b_zero ? 0.0f : beta * c3[2u * j]) + sr3;
            c3[2u * j + 1u] = (b_zero ? 0.0f : beta * c3[2u * j + 1u]) + sm3;
        }
    }
    for (; i < M; i++) {
        float *ci = C + (size_t)i * ldc * 2u;
        if (b_zero) {
            memset(ci, 0, (size_t)N * 2u * sizeof(float));
        } else if (!b_one) {
            for (uint32_t j = 0u; j < 2u * N; j++) ci[j] *= beta;
        }
        const float *ai = A + (size_t)i * lda * 2u;
        for (uint32_t k = 0u; k < K; k++) {
            const float ar = ai[2u * k], am = ai[2u * k + 1u];
            const float *bk = B + (size_t)k * ldb * 2u;
            uint32_t j = 0u;
            const float32x4_t var = vdupq_n_f32(ar), vam = vdupq_n_f32(am);
            for (; j + 4u <= N; j += 4u) {
                float32x4x2_t b = vld2q_f32(bk + 2u * j);
                float32x4x2_t c = vld2q_f32(ci + 2u * j);
                c.val[0] = vfmaq_f32(c.val[0], var, b.val[0]);
                c.val[0] = vfmsq_f32(c.val[0], vam, b.val[1]);
                c.val[1] = vfmaq_f32(c.val[1], var, b.val[1]);
                c.val[1] = vfmaq_f32(c.val[1], vam, b.val[0]);
                vst2q_f32(ci + 2u * j, c);
            }
            for (; j < N; j++) {
                const float br = bk[2u * j], bm = bk[2u * j + 1u];
                ci[2u * j] += ar * br - am * bm;
                ci[2u * j + 1u] += ar * bm + am * br;
            }
        }
    }
#undef STORE_CV
}

// Complex interleaved: C[M, N] = beta * C + A^H[M, K] * B[K, N] (A is [K, M])
static void neon_cgemm_hn_f32(uint32_t M, uint32_t N, uint32_t K,
                              const float *A, uint32_t lda, const float *B,
                              uint32_t ldb, float beta, float *C, uint32_t ldc)
{
    const int b_zero = (beta == 0.0f), b_one = (beta == 1.0f);
    const float32x4_t vbeta = vdupq_n_f32(beta);
    uint32_t i = 0u;
    for (; i + 4u <= M; i += 4u) {
        float *c0 = C + (size_t)(i + 0u) * ldc * 2u;
        float *c1 = C + (size_t)(i + 1u) * ldc * 2u;
        float *c2 = C + (size_t)(i + 2u) * ldc * 2u;
        float *c3 = C + (size_t)(i + 3u) * ldc * 2u;
        uint32_t j = 0u;
        for (; j + 4u <= N; j += 4u) {
            float32x4_t r0 = vdupq_n_f32(0.0f), m0 = vdupq_n_f32(0.0f);
            float32x4_t r1 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
            float32x4_t r2 = vdupq_n_f32(0.0f), m2 = vdupq_n_f32(0.0f);
            float32x4_t r3 = vdupq_n_f32(0.0f), m3 = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < K; k++) {
                const float32x4x2_t av = vld2q_f32(A + ((size_t)k * lda + i) * 2u);
                const float32x4x2_t bv = vld2q_f32(B + ((size_t)k * ldb + j) * 2u);
                r0 = vfmaq_laneq_f32(r0, bv.val[0], av.val[0], 0);
                r0 = vfmaq_laneq_f32(r0, bv.val[1], av.val[1], 0);
                m0 = vfmaq_laneq_f32(m0, bv.val[1], av.val[0], 0);
                m0 = vfmsq_laneq_f32(m0, bv.val[0], av.val[1], 0);
                r1 = vfmaq_laneq_f32(r1, bv.val[0], av.val[0], 1);
                r1 = vfmaq_laneq_f32(r1, bv.val[1], av.val[1], 1);
                m1 = vfmaq_laneq_f32(m1, bv.val[1], av.val[0], 1);
                m1 = vfmsq_laneq_f32(m1, bv.val[0], av.val[1], 1);
                r2 = vfmaq_laneq_f32(r2, bv.val[0], av.val[0], 2);
                r2 = vfmaq_laneq_f32(r2, bv.val[1], av.val[1], 2);
                m2 = vfmaq_laneq_f32(m2, bv.val[1], av.val[0], 2);
                m2 = vfmsq_laneq_f32(m2, bv.val[0], av.val[1], 2);
                r3 = vfmaq_laneq_f32(r3, bv.val[0], av.val[0], 3);
                r3 = vfmaq_laneq_f32(r3, bv.val[1], av.val[1], 3);
                m3 = vfmaq_laneq_f32(m3, bv.val[1], av.val[0], 3);
                m3 = vfmsq_laneq_f32(m3, bv.val[0], av.val[1], 3);
            }
#define STORE_CV(PTR, RV, MV) do {                                             \
    float32x4x2_t out = {{(RV), (MV)}};                                        \
    if (!b_zero) {                                                             \
        float32x4x2_t old = vld2q_f32(PTR);                                    \
        if (b_one) {                                                           \
            out.val[0] = vaddq_f32(out.val[0], old.val[0]);                    \
            out.val[1] = vaddq_f32(out.val[1], old.val[1]);                    \
        } else {                                                               \
            out.val[0] = vfmaq_f32(out.val[0], vbeta, old.val[0]);             \
            out.val[1] = vfmaq_f32(out.val[1], vbeta, old.val[1]);             \
        }                                                                      \
    }                                                                          \
    vst2q_f32((PTR), out);                                                     \
} while (0)
            STORE_CV(c0 + 2u * j, r0, m0); STORE_CV(c1 + 2u * j, r1, m1);
            STORE_CV(c2 + 2u * j, r2, m2); STORE_CV(c3 + 2u * j, r3, m3);
#undef STORE_CV
        }
        for (; j < N; j++) {
            float sr0 = 0.0f, sm0 = 0.0f, sr1 = 0.0f, sm1 = 0.0f;
            float sr2 = 0.0f, sm2 = 0.0f, sr3 = 0.0f, sm3 = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                const float *ak = A + ((size_t)k * lda + i) * 2u;
                const float br = B[((size_t)k * ldb + j) * 2u];
                const float bm = B[((size_t)k * ldb + j) * 2u + 1u];
                sr0 += ak[0] * br + ak[1] * bm; sm0 += ak[0] * bm - ak[1] * br;
                sr1 += ak[2] * br + ak[3] * bm; sm1 += ak[2] * bm - ak[3] * br;
                sr2 += ak[4] * br + ak[5] * bm; sm2 += ak[4] * bm - ak[5] * br;
                sr3 += ak[6] * br + ak[7] * bm; sm3 += ak[6] * bm - ak[7] * br;
            }
            c0[2u * j] = (b_zero ? 0.0f : beta * c0[2u * j]) + sr0;
            c0[2u * j + 1u] = (b_zero ? 0.0f : beta * c0[2u * j + 1u]) + sm0;
            c1[2u * j] = (b_zero ? 0.0f : beta * c1[2u * j]) + sr1;
            c1[2u * j + 1u] = (b_zero ? 0.0f : beta * c1[2u * j + 1u]) + sm1;
            c2[2u * j] = (b_zero ? 0.0f : beta * c2[2u * j]) + sr2;
            c2[2u * j + 1u] = (b_zero ? 0.0f : beta * c2[2u * j + 1u]) + sm2;
            c3[2u * j] = (b_zero ? 0.0f : beta * c3[2u * j]) + sr3;
            c3[2u * j + 1u] = (b_zero ? 0.0f : beta * c3[2u * j + 1u]) + sm3;
        }
    }
    for (; i < M; i++) {
        float *ci = C + (size_t)i * ldc * 2u;
        if (b_zero) {
            memset(ci, 0, (size_t)N * 2u * sizeof(float));
        } else if (!b_one) {
            for (uint32_t j = 0u; j < 2u * N; j++) ci[j] *= beta;
        }
        for (uint32_t k = 0u; k < K; k++) {
            const float ar = A[((size_t)k * lda + i) * 2u];
            const float am = -A[((size_t)k * lda + i) * 2u + 1u];
            const float *bk = B + (size_t)k * ldb * 2u;
            uint32_t j = 0u;
            const float32x4_t var = vdupq_n_f32(ar), vam = vdupq_n_f32(am);
            for (; j + 4u <= N; j += 4u) {
                float32x4x2_t b = vld2q_f32(bk + 2u * j);
                float32x4x2_t c = vld2q_f32(ci + 2u * j);
                c.val[0] = vfmaq_f32(c.val[0], var, b.val[0]);
                c.val[0] = vfmsq_f32(c.val[0], vam, b.val[1]);
                c.val[1] = vfmaq_f32(c.val[1], var, b.val[1]);
                c.val[1] = vfmaq_f32(c.val[1], vam, b.val[0]);
                vst2q_f32(ci + 2u * j, c);
            }
            for (; j < N; j++) {
                const float br = bk[2u * j], bm = bk[2u * j + 1u];
                ci[2u * j] += ar * br - am * bm;
                ci[2u * j + 1u] += ar * bm + am * br;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Baremetal Householder QR, Bidiagonalization & Golub-Kahan SVD
// ---------------------------------------------------------------------------

// Real thin Householder QR: A[m, n] (m >= n) -> Q[m, n], R[n, n] (non-neg diag).
// Modifies A in-place to hold Q; writes R (zeroed lower triangle).
// Scratch needs: n floats (tau) + m floats (v).
// Row-major contiguous NEON rank-1 updates (zero column-strided inner loops).
// Factor A[m, n] (m >= n) -> upper triangular R[n, n] and Householder reflectors in A + tau (skips Q build).
static int householder_qr_factor_f32(uint32_t m, uint32_t n, float *A, float *R,
                                     float *tau)
{
    float sc = 0.0f;
    for (size_t i = 0u; i < (size_t)m * n; i++) {
        if (!isfinite(A[i])) return 0;
        const float a = fabsf(A[i]);
        if (a > sc) sc = a;
    }
    memset(R, 0, (size_t)n * n * sizeof(float));
    if (sc == 0.0f) {
        memset(tau, 0, (size_t)n * sizeof(float));
        return 1;
    }
    {
        const size_t tot = (size_t)m * n;
        if (sc >= 1.0e-37f && sc <= 1.0e37f) {
            const float inv_sc = 1.0f / sc;
            const float32x4_t vis = vdupq_n_f32(inv_sc);
            size_t i = 0u;
            for (; i + 4u <= tot; i += 4u) {
                vst1q_f32(A + i, vmulq_f32(vld1q_f32(A + i), vis));
            }
            for (; i < tot; i++) A[i] *= inv_sc;
        } else {
            for (size_t i = 0u; i < tot; i++) A[i] = A[i] / sc;
        }
    }
    float w_tile[256];
    for (uint32_t k = 0u; k < n; k++) {
        float nrm2 = 0.0f;
        for (uint32_t i = k; i < m; i++) {
            const float x = A[(size_t)i * n + k];
            nrm2 += x * x;
        }
        const float nrm = sqrtf(nrm2);
        if (nrm <= 1e-34f) {
            tau[k] = 0.0f;
            continue;
        }
        const float x0 = A[(size_t)k * n + k];
        const float alpha = (x0 >= 0.0f) ? -nrm : nrm;
        const float v0 = x0 - alpha;
        A[(size_t)k * n + k] = alpha;
        float v2 = 1.0f;
        for (uint32_t i = k + 1u; i < m; i++) {
            const float vi = A[(size_t)i * n + k] / v0;
            A[(size_t)i * n + k] = vi;
            v2 += vi * vi;
        }
        const float tk = 2.0f / v2;
        tau[k] = tk;
        for (uint32_t j0 = k + 1u; j0 < n; j0 += 256u) {
            const uint32_t jb = (n - j0 < 256u) ? (n - j0) : 256u;
            float *ak = A + (size_t)k * n + j0;
            memcpy(w_tile, ak, (size_t)jb * sizeof(float));
            for (uint32_t i = k + 1u; i < m; i++) {
                const float vi = A[(size_t)i * n + k];
                if (vi == 0.0f) continue;
                const float *ai = A + (size_t)i * n + j0;
                const float32x4_t vv = vdupq_n_f32(vi);
                uint32_t j = 0u;
                for (; j + 8u <= jb; j += 8u) {
                    vst1q_f32(w_tile + j, vfmaq_f32(vld1q_f32(w_tile + j), vv, vld1q_f32(ai + j)));
                    vst1q_f32(w_tile + j + 4u, vfmaq_f32(vld1q_f32(w_tile + j + 4u), vv, vld1q_f32(ai + j + 4u)));
                }
                for (; j + 4u <= jb; j += 4u) {
                    vst1q_f32(w_tile + j, vfmaq_f32(vld1q_f32(w_tile + j), vv, vld1q_f32(ai + j)));
                }
                for (; j < jb; j++) w_tile[j] += vi * ai[j];
            }
            {
                const float32x4_t vtk = vdupq_n_f32(tk);
                uint32_t j = 0u;
                for (; j + 4u <= jb; j += 4u) {
                    const float32x4_t wt = vmulq_f32(vld1q_f32(w_tile + j), vtk);
                    vst1q_f32(w_tile + j, wt);
                    vst1q_f32(ak + j, vsubq_f32(vld1q_f32(ak + j), wt));
                }
                for (; j < jb; j++) {
                    w_tile[j] *= tk;
                    ak[j] -= w_tile[j];
                }
            }
            for (uint32_t i = k + 1u; i < m; i++) {
                const float vi = A[(size_t)i * n + k];
                if (vi == 0.0f) continue;
                float *ai = A + (size_t)i * n + j0;
                const float32x4_t vv = vdupq_n_f32(vi);
                uint32_t j = 0u;
                for (; j + 8u <= jb; j += 8u) {
                    vst1q_f32(ai + j, vfmsq_f32(vld1q_f32(ai + j), vv, vld1q_f32(w_tile + j)));
                    vst1q_f32(ai + j + 4u, vfmsq_f32(vld1q_f32(ai + j + 4u), vv, vld1q_f32(w_tile + j + 4u)));
                }
                for (; j + 4u <= jb; j += 4u) {
                    vst1q_f32(ai + j, vfmsq_f32(vld1q_f32(ai + j), vv, vld1q_f32(w_tile + j)));
                }
                for (; j < jb; j++) ai[j] -= vi * w_tile[j];
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i; j < n; j++) {
            const float rv = A[(size_t)i * n + j] * sc;
            if (!isfinite(rv)) return 0;
            R[(size_t)i * n + j] = rv;
        }
    }
    return 1;
}

// Compute C[rk, m_q] = [C_init[rk, n_q], 0] * H_{n_q-1} * ... * H_0 in-place (row-major NEON).
static void householder_apply_qt_right_f32(uint32_t rk, uint32_t m_q,
                                           uint32_t n_q, const float *Qr,
                                           const float *tau, float *C, float *v)
{
    for (int kk = (int)n_q - 1; kk >= 0; kk--) {
        const uint32_t k = (uint32_t)kk;
        const float tk = tau[k];
        if (tk == 0.0f) continue;
        const uint32_t len = m_q - (k + 1u);
        for (uint32_t j = 0u; j < len; j++) {
            v[j] = Qr[(size_t)(k + 1u + j) * n_q + k];
        }
        uint32_t r = 0u;
        for (; r + 4u <= rk; r += 4u) {
            float *c0 = C + (size_t)(r + 0u) * m_q + k;
            float *c1 = C + (size_t)(r + 1u) * m_q + k;
            float *c2 = C + (size_t)(r + 2u) * m_q + k;
            float *c3 = C + (size_t)(r + 3u) * m_q + k;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= len; j += 4u) {
                const float32x4_t vv = vld1q_f32(v + j);
                a0 = vfmaq_f32(a0, vld1q_f32(c0 + 1u + j), vv);
                a1 = vfmaq_f32(a1, vld1q_f32(c1 + 1u + j), vv);
                a2 = vfmaq_f32(a2, vld1q_f32(c2 + 1u + j), vv);
                a3 = vfmaq_f32(a3, vld1q_f32(c3 + 1u + j), vv);
            }
            float d0 = c0[0] + vaddvq_f32(a0), d1 = c1[0] + vaddvq_f32(a1);
            float d2 = c2[0] + vaddvq_f32(a2), d3 = c3[0] + vaddvq_f32(a3);
            for (; j < len; j++) {
                const float vj = v[j];
                d0 += c0[1u + j] * vj;
                d1 += c1[1u + j] * vj;
                d2 += c2[1u + j] * vj;
                d3 += c3[1u + j] * vj;
            }
            d0 *= tk; d1 *= tk; d2 *= tk; d3 *= tk;
            c0[0] -= d0; c1[0] -= d1; c2[0] -= d2; c3[0] -= d3;
            const float32x4_t f0 = vdupq_n_f32(d0), f1 = vdupq_n_f32(d1);
            const float32x4_t f2 = vdupq_n_f32(d2), f3 = vdupq_n_f32(d3);
            j = 0u;
            for (; j + 4u <= len; j += 4u) {
                const float32x4_t vv = vld1q_f32(v + j);
                vst1q_f32(c0 + 1u + j, vfmsq_f32(vld1q_f32(c0 + 1u + j), f0, vv));
                vst1q_f32(c1 + 1u + j, vfmsq_f32(vld1q_f32(c1 + 1u + j), f1, vv));
                vst1q_f32(c2 + 1u + j, vfmsq_f32(vld1q_f32(c2 + 1u + j), f2, vv));
                vst1q_f32(c3 + 1u + j, vfmsq_f32(vld1q_f32(c3 + 1u + j), f3, vv));
            }
            for (; j < len; j++) {
                const float vj = v[j];
                c0[1u + j] -= d0 * vj;
                c1[1u + j] -= d1 * vj;
                c2[1u + j] -= d2 * vj;
                c3[1u + j] -= d3 * vj;
            }
        }
        for (; r < rk; r++) {
            float *cr = C + (size_t)r * m_q + k;
            float32x4_t a0 = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= len; j += 4u) {
                a0 = vfmaq_f32(a0, vld1q_f32(cr + 1u + j), vld1q_f32(v + j));
            }
            float d0 = cr[0] + vaddvq_f32(a0);
            for (; j < len; j++) d0 += cr[1u + j] * v[j];
            d0 *= tk;
            cr[0] -= d0;
            const float32x4_t f0 = vdupq_n_f32(d0);
            j = 0u;
            for (; j + 4u <= len; j += 4u) {
                vst1q_f32(cr + 1u + j, vfmsq_f32(vld1q_f32(cr + 1u + j), f0, vld1q_f32(v + j)));
            }
            for (; j < len; j++) cr[1u + j] -= d0 * v[j];
        }
    }
}

static int householder_qr_f32(uint32_t m, uint32_t n, float *A, float *R,
                              float *tau, float *v)
{
    float sc = 0.0f;
    for (size_t i = 0u; i < (size_t)m * n; i++) {
        if (!isfinite(A[i])) return 0;
        const float a = fabsf(A[i]);
        if (a > sc) sc = a;
    }
    memset(R, 0, (size_t)n * n * sizeof(float));
    if (sc == 0.0f) {
        memset(A, 0, (size_t)m * n * sizeof(float));
        for (uint32_t j = 0u; j < n; j++) A[(size_t)j * n + j] = 1.0f;
        return 1;
    }
    {
        const size_t tot = (size_t)m * n;
        if (sc >= 1.0e-37f && sc <= 1.0e37f) {
            const float inv_sc = 1.0f / sc;
            const float32x4_t vis = vdupq_n_f32(inv_sc);
            size_t i = 0u;
            for (; i + 4u <= tot; i += 4u) {
                vst1q_f32(A + i, vmulq_f32(vld1q_f32(A + i), vis));
            }
            for (; i < tot; i++) A[i] *= inv_sc;
        } else {
            for (size_t i = 0u; i < tot; i++) A[i] = A[i] / sc;
        }
    }

    float w_tile[256];
    for (uint32_t k = 0u; k < n; k++) {
        float nrm2 = 0.0f;
        for (uint32_t i = k; i < m; i++) {
            const float x = A[(size_t)i * n + k];
            nrm2 += x * x;
        }
        const float nrm = sqrtf(nrm2);
        if (nrm <= 1e-34f) {
            tau[k] = 0.0f;
            continue;
        }
        const float x0 = A[(size_t)k * n + k];
        const float alpha = (x0 >= 0.0f) ? -nrm : nrm;
        const float v0 = x0 - alpha;
        A[(size_t)k * n + k] = alpha;
        float v2 = 1.0f;
        for (uint32_t i = k + 1u; i < m; i++) {
            const float vi = A[(size_t)i * n + k] / v0;
            A[(size_t)i * n + k] = vi;
            v2 += vi * vi;
        }
        const float tk = 2.0f / v2;
        tau[k] = tk;
        for (uint32_t j0 = k + 1u; j0 < n; j0 += 256u) {
            const uint32_t jb = (n - j0 < 256u) ? (n - j0) : 256u;
            float *ak = A + (size_t)k * n + j0;
            memcpy(w_tile, ak, (size_t)jb * sizeof(float));
            for (uint32_t i = k + 1u; i < m; i++) {
                const float vi = A[(size_t)i * n + k];
                if (vi == 0.0f) continue;
                const float *ai = A + (size_t)i * n + j0;
                const float32x4_t vv = vdupq_n_f32(vi);
                uint32_t j = 0u;
                for (; j + 8u <= jb; j += 8u) {
                    vst1q_f32(w_tile + j, vfmaq_f32(vld1q_f32(w_tile + j), vv, vld1q_f32(ai + j)));
                    vst1q_f32(w_tile + j + 4u, vfmaq_f32(vld1q_f32(w_tile + j + 4u), vv, vld1q_f32(ai + j + 4u)));
                }
                for (; j + 4u <= jb; j += 4u) {
                    vst1q_f32(w_tile + j, vfmaq_f32(vld1q_f32(w_tile + j), vv, vld1q_f32(ai + j)));
                }
                for (; j < jb; j++) w_tile[j] += vi * ai[j];
            }
            {
                const float32x4_t vtk = vdupq_n_f32(tk);
                uint32_t j = 0u;
                for (; j + 4u <= jb; j += 4u) {
                    const float32x4_t wt = vmulq_f32(vld1q_f32(w_tile + j), vtk);
                    vst1q_f32(w_tile + j, wt);
                    vst1q_f32(ak + j, vsubq_f32(vld1q_f32(ak + j), wt));
                }
                for (; j < jb; j++) {
                    w_tile[j] *= tk;
                    ak[j] -= w_tile[j];
                }
            }
            for (uint32_t i = k + 1u; i < m; i++) {
                const float vi = A[(size_t)i * n + k];
                if (vi == 0.0f) continue;
                float *ai = A + (size_t)i * n + j0;
                const float32x4_t vv = vdupq_n_f32(vi);
                uint32_t j = 0u;
                for (; j + 8u <= jb; j += 8u) {
                    vst1q_f32(ai + j, vfmsq_f32(vld1q_f32(ai + j), vv, vld1q_f32(w_tile + j)));
                    vst1q_f32(ai + j + 4u, vfmsq_f32(vld1q_f32(ai + j + 4u), vv, vld1q_f32(w_tile + j + 4u)));
                }
                for (; j + 4u <= jb; j += 4u) {
                    vst1q_f32(ai + j, vfmsq_f32(vld1q_f32(ai + j), vv, vld1q_f32(w_tile + j)));
                }
                for (; j < jb; j++) ai[j] -= vi * w_tile[j];
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i; j < n; j++) {
            const float rv = A[(size_t)i * n + j] * sc;
            if (!isfinite(rv)) return 0;
            R[(size_t)i * n + j] = rv;
        }
    }
    // Accumulate thin Q in A (from k = n-1 down to 0) with row-major NEON.
    for (int kk = (int)n - 1; kk >= 0; kk--) {
        const uint32_t k = (uint32_t)kk;
        const float tk = tau[k];
        v[k] = 1.0f;
        for (uint32_t i = k + 1u; i < m; i++) v[i] = A[(size_t)i * n + k];
        for (uint32_t i = 0u; i < m; i++) {
            A[(size_t)i * n + k] = (i == k) ? 1.0f : 0.0f;
        }
        if (tk != 0.0f) {
            for (uint32_t j0 = k; j0 < n; j0 += 256u) {
                const uint32_t jb = (n - j0 < 256u) ? (n - j0) : 256u;
                float *ak = A + (size_t)k * n + j0;
                memcpy(w_tile, ak, (size_t)jb * sizeof(float));
                for (uint32_t i = k + 1u; i < m; i++) {
                    const float vi = v[i];
                    if (vi == 0.0f) continue;
                    const float *ai = A + (size_t)i * n + j0;
                    const float32x4_t vv = vdupq_n_f32(vi);
                    uint32_t j = 0u;
                    for (; j + 8u <= jb; j += 8u) {
                        vst1q_f32(w_tile + j, vfmaq_f32(vld1q_f32(w_tile + j), vv, vld1q_f32(ai + j)));
                        vst1q_f32(w_tile + j + 4u, vfmaq_f32(vld1q_f32(w_tile + j + 4u), vv, vld1q_f32(ai + j + 4u)));
                    }
                    for (; j + 4u <= jb; j += 4u) {
                        vst1q_f32(w_tile + j, vfmaq_f32(vld1q_f32(w_tile + j), vv, vld1q_f32(ai + j)));
                    }
                    for (; j < jb; j++) w_tile[j] += vi * ai[j];
                }
                {
                    const float32x4_t vtk = vdupq_n_f32(tk);
                    uint32_t j = 0u;
                    for (; j + 4u <= jb; j += 4u) {
                        const float32x4_t wt = vmulq_f32(vld1q_f32(w_tile + j), vtk);
                        vst1q_f32(w_tile + j, wt);
                        vst1q_f32(ak + j, vsubq_f32(vld1q_f32(ak + j), wt));
                    }
                    for (; j < jb; j++) {
                        w_tile[j] *= tk;
                        ak[j] -= w_tile[j];
                    }
                }
                for (uint32_t i = k + 1u; i < m; i++) {
                    const float vi = v[i];
                    if (vi == 0.0f) continue;
                    float *ai = A + (size_t)i * n + j0;
                    const float32x4_t vv = vdupq_n_f32(vi);
                    uint32_t j = 0u;
                    for (; j + 8u <= jb; j += 8u) {
                        vst1q_f32(ai + j, vfmsq_f32(vld1q_f32(ai + j), vv, vld1q_f32(w_tile + j)));
                        vst1q_f32(ai + j + 4u, vfmsq_f32(vld1q_f32(ai + j + 4u), vv, vld1q_f32(w_tile + j + 4u)));
                    }
                    for (; j + 4u <= jb; j += 4u) {
                        vst1q_f32(ai + j, vfmsq_f32(vld1q_f32(ai + j), vv, vld1q_f32(w_tile + j)));
                    }
                    for (; j < jb; j++) ai[j] -= vi * w_tile[j];
                }
            }
        }
    }
    // Canonical sign: non-negative diagonal of R.
    for (uint32_t k = 0u; k < n; k++) {
        if (R[(size_t)k * n + k] < 0.0f) {
            for (uint32_t j = k; j < n; j++) R[(size_t)k * n + j] = -R[(size_t)k * n + j];
            for (uint32_t i = 0u; i < m; i++) A[(size_t)i * n + k] = -A[(size_t)i * n + k];
        }
    }
    return 1;
}

static inline void givens_f32(float a, float b, float *c, float *s, float *r)
{
    if (b == 0.0f) {
        *c = 1.0f;
        *s = 0.0f;
        *r = a;
        return;
    }
    if (a == 0.0f) {
        *c = 0.0f;
        *s = (b >= 0.0f) ? 1.0f : -1.0f;
        *r = fabsf(b);
        return;
    }
    const float rr = hypot_safe_f32(a, b);
    *c = a / rr;
    *s = b / rr;
    *r = rr;
}

static inline void neon_rot_rows_f32(float *r0, float *r1, uint32_t len,
                                     float c, float s)
{
    uint32_t j = 0u;
    const float32x4_t vc = vdupq_n_f32(c), vs = vdupq_n_f32(s);
    for (; j + 8u <= len; j += 8u) {
        const float32x4_t a0 = vld1q_f32(r0 + j), b0 = vld1q_f32(r1 + j);
        const float32x4_t a1 = vld1q_f32(r0 + j + 4u), b1 = vld1q_f32(r1 + j + 4u);
        vst1q_f32(r0 + j, vfmaq_f32(vmulq_f32(vc, a0), vs, b0));
        vst1q_f32(r1 + j, vfmsq_f32(vmulq_f32(vc, b0), vs, a0));
        vst1q_f32(r0 + j + 4u, vfmaq_f32(vmulq_f32(vc, a1), vs, b1));
        vst1q_f32(r1 + j + 4u, vfmsq_f32(vmulq_f32(vc, b1), vs, a1));
    }
    for (; j + 4u <= len; j += 4u) {
        const float32x4_t a0 = vld1q_f32(r0 + j), b0 = vld1q_f32(r1 + j);
        vst1q_f32(r0 + j, vfmaq_f32(vmulq_f32(vc, a0), vs, b0));
        vst1q_f32(r1 + j, vfmsq_f32(vmulq_f32(vc, b0), vs, a0));
    }
    for (; j < len; j++) {
        const float v0 = r0[j], v1 = r1[j];
        r0[j] = c * v0 + s * v1;
        r1[j] = -s * v0 + c * v1;
    }
}

// Implicit Golub-Kahan QR on real bidiagonal B (d[n], e[n-1]):
// Updates Ut[n, m] (U^T row-major) and Vt[n, n] (row-major) via 100% contiguous
// 8-wide NEON row rotations!
static void golub_kahan_bidiag_ut_f32(uint32_t m, uint32_t n, float *d,
                                      float *e, float *Ut, float *Vt, int cpx)
{
    if (n <= 1u) return;
    float bmax = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        if (fabsf(d[i]) > bmax) bmax = fabsf(d[i]);
        if (i + 1u < n && fabsf(e[i]) > bmax) bmax = fabsf(e[i]);
    }
    if (bmax == 0.0f) return;

    const uint32_t nc_u = cpx ? 2u * m : m;
    const uint32_t nc_v = cpx ? 2u * n : n;
    const uint32_t max_iter = 60u * n;
    uint32_t q = n - 1u;
    for (uint32_t iter = 0u; iter < max_iter && q > 0u; iter++) {
        for (uint32_t i = 0u; i < q; i++) {
            const float thresh = TNS_SVD_EPS * (fabsf(d[i]) + fabsf(d[i + 1u]));
            if (fabsf(e[i]) <= thresh || fabsf(e[i]) <= FLT_MIN * 64.0f) {
                e[i] = 0.0f;
            }
        }
        while (q > 0u && e[q - 1u] == 0.0f) q--;
        if (q == 0u) break;
        uint32_t p = q;
        while (p > 0u && e[p - 1u] != 0.0f) p--;

        // Check for zero diagonal in [p, q): chase superdiagonal e[k] out to right.
        int split_zero = 0;
        for (uint32_t k = p; k < q; k++) {
            if (fabsf(d[k]) <= TNS_SVD_EPS * bmax) {
                d[k] = 0.0f;
                float f = e[k];
                e[k] = 0.0f;
                for (uint32_t j = k + 1u; j <= q; j++) {
                    float c, s, r;
                    givens_f32(d[j], f, &c, &s, &r);
                    d[j] = r;
                    if (j < q) {
                        f = -s * e[j];
                        e[j] = c * e[j];
                    }
                    if (Ut != NULL) {
                        neon_rot_rows_f32(Ut + (size_t)j * nc_u,
                                          Ut + (size_t)k * nc_u, nc_u, c, s);
                    }
                }
                split_zero = 1;
                break;
            }
        }
        if (split_zero) continue;

        // Check zero at d[q]: chase e[q-1] up to column q using right rotations.
        if (fabsf(d[q]) <= TNS_SVD_EPS * bmax) {
            d[q] = 0.0f;
            float f = e[q - 1u];
            e[q - 1u] = 0.0f;
            for (int jj = (int)q - 1; jj >= (int)p; jj--) {
                const uint32_t j = (uint32_t)jj;
                float c, s, r;
                givens_f32(d[j], f, &c, &s, &r);
                d[j] = r;
                if (j > p) {
                    f = -s * e[j - 1u];
                    e[j - 1u] = c * e[j - 1u];
                }
                if (Vt != NULL) {
                    neon_rot_rows_f32(Vt + (size_t)j * nc_v,
                                      Vt + (size_t)q * nc_v, nc_v, c, s);
                }
            }
            continue;
        }

        // Wilkinson shift from trailing 2x2 of B^T B (scaled to avoid overflow).
        const float dq = d[q], dq1 = d[q - 1u], eq1 = e[q - 1u];
        const float eq2 = (q >= p + 2u) ? e[q - 2u] : 0.0f;
        const float s2 = fmaxf(fmaxf(fabsf(dq), fabsf(dq1)),
                               fmaxf(fabsf(eq1), fabsf(eq2)));
        float mu = 0.0f;
        if (s2 > 0.0f) {
            const float adq = dq / s2, adq1 = dq1 / s2;
            const float aeq1 = eq1 / s2, aeq2 = eq2 / s2;
            const float t11 = adq1 * adq1 + aeq2 * aeq2;
            const float t22 = adq * adq + aeq1 * aeq1;
            const float t12 = adq1 * aeq1;
            const float del = 0.5f * (t11 - t22);
            const float den =
                del + (del >= 0.0f ? hypot_safe_f32(del, t12)
                                   : -hypot_safe_f32(del, t12));
            mu = t22 - (den != 0.0f ? (t12 * t12) / den : 0.0f);
        }
        const float shift = (mu > 0.0f && s2 > 0.0f) ? (sqrtf(mu) * s2) : 0.0f;
        const float sp = fmaxf(fmaxf(fabsf(d[p]), fabsf(e[p])), shift);
        const float dp_s = (sp > 0.0f) ? (d[p] / sp) : 0.0f;
        const float ep_s = (sp > 0.0f) ? (e[p] / sp) : 0.0f;
        const float sh_s = (sp > 0.0f) ? (shift / sp) : 0.0f;
        float y = (dp_s - sh_s) * (dp_s + sh_s);
        float z = dp_s * ep_s;

        for (uint32_t k = p; k < q; k++) {
            float c, s, r;
            givens_f32(y, z, &c, &s, &r);
            if (k > p) e[k - 1u] = r;
            const float dk = d[k], ek = e[k], dk1 = d[k + 1u];
            const float n_dk = c * dk + s * ek;
            const float n_ek = -s * dk + c * ek;
            const float bulge = s * dk1;
            const float n_dk1 = c * dk1;
            if (Vt != NULL) {
                neon_rot_rows_f32(Vt + (size_t)k * nc_v,
                                  Vt + (size_t)(k + 1u) * nc_v, nc_v, c, s);
            }
            givens_f32(n_dk, bulge, &c, &s, &r);
            d[k] = r;
            y = c * n_ek + s * n_dk1;
            d[k + 1u] = -s * n_ek + c * n_dk1;
            if (k + 1u < q) {
                z = s * e[k + 1u];
                e[k + 1u] = c * e[k + 1u];
            } else {
                e[k] = y;
            }
            if (Ut != NULL) {
                neon_rot_rows_f32(Ut + (size_t)k * nc_u,
                                  Ut + (size_t)(k + 1u) * nc_u, nc_u, c, s);
            }
        }
    }
}

// Pure-baremetal thin real SVD: M[m, n] (m >= n) -> U[m, n], S[n], Vt[n, n].
// Pre-scales M by L_inf via direct division so [FLT_MIN, FLT_MAX] never
// overflows or underflows. Uses contiguous row-major NEON + transposed Ut.
// Scratch needs: m*n (A) + 4*n + m floats.
static int thin_svd_real_f32(uint32_t m, uint32_t n, const float *M, float *U,
                             float *S, float *Vt, float *work)
{
    float sc = 0.0f;
    const size_t mn = (size_t)m * n;
    for (size_t i = 0u; i < mn; i++) {
        if (!isfinite(M[i])) return 0;
        const float a = fabsf(M[i]);
        if (a > sc) sc = a;
    }
    if (sc == 0.0f) {
        memset(U, 0, mn * sizeof(float));
        memset(Vt, 0, (size_t)n * n * sizeof(float));
        memset(S, 0, (size_t)n * sizeof(float));
        for (uint32_t i = 0u; i < n; i++) {
            U[(size_t)i * n + i] = 1.0f;
            Vt[(size_t)i * n + i] = 1.0f;
        }
        return 1;
    }

    float *A = work;
    float *e = A + mn;
    float *tau_l = e + n;
    float *tau_r = tau_l + n;
    float *vec = tau_r + n;

    {
        if (sc >= 1.0e-37f && sc <= 1.0e37f) {
            const float inv_sc = 1.0f / sc;
            const float32x4_t vis = vdupq_n_f32(inv_sc);
            size_t i = 0u;
            for (; i + 4u <= mn; i += 4u) {
                vst1q_f32(A + i, vmulq_f32(vld1q_f32(M + i), vis));
            }
            for (; i < mn; i++) A[i] = M[i] * inv_sc;
        } else {
            for (size_t i = 0u; i < mn; i++) A[i] = M[i] / sc;
        }
    }
    memset(e, 0, (size_t)n * sizeof(float));
    memset(tau_l, 0, (size_t)n * sizeof(float));
    memset(tau_r, 0, (size_t)n * sizeof(float));

    float w_tile[256];
    // Householder bidiagonalization of A[m, n] (m >= n) with contiguous NEON.
    for (uint32_t k = 0u; k < n; k++) {
        float nrm2 = 0.0f;
        for (uint32_t i = k; i < m; i++) {
            const float x = A[(size_t)i * n + k];
            nrm2 += x * x;
        }
        const float nrm = sqrtf(nrm2);
        if (nrm > 1e-34f) {
            const float x0 = A[(size_t)k * n + k];
            const float alpha = (x0 >= 0.0f) ? -nrm : nrm;
            const float v0 = x0 - alpha;
            S[k] = alpha;
            float v2 = 1.0f;
            for (uint32_t i = k + 1u; i < m; i++) {
                const float vi = A[(size_t)i * n + k] / v0;
                A[(size_t)i * n + k] = vi;
                v2 += vi * vi;
            }
            const float tk = 2.0f / v2;
            tau_l[k] = tk;
            for (uint32_t j0 = k + 1u; j0 < n; j0 += 256u) {
                const uint32_t jb = (n - j0 < 256u) ? (n - j0) : 256u;
                float *ak = A + (size_t)k * n + j0;
                memcpy(w_tile, ak, (size_t)jb * sizeof(float));
                for (uint32_t i = k + 1u; i < m; i++) {
                    const float vi = A[(size_t)i * n + k];
                    if (vi == 0.0f) continue;
                    const float *ai = A + (size_t)i * n + j0;
                    const float32x4_t vv = vdupq_n_f32(vi);
                    uint32_t j = 0u;
                    for (; j + 8u <= jb; j += 8u) {
                        vst1q_f32(w_tile + j, vfmaq_f32(vld1q_f32(w_tile + j), vv, vld1q_f32(ai + j)));
                        vst1q_f32(w_tile + j + 4u, vfmaq_f32(vld1q_f32(w_tile + j + 4u), vv, vld1q_f32(ai + j + 4u)));
                    }
                    for (; j + 4u <= jb; j += 4u) {
                        vst1q_f32(w_tile + j, vfmaq_f32(vld1q_f32(w_tile + j), vv, vld1q_f32(ai + j)));
                    }
                    for (; j < jb; j++) w_tile[j] += vi * ai[j];
                }
                {
                    const float32x4_t vtk = vdupq_n_f32(tk);
                    uint32_t j = 0u;
                    for (; j + 4u <= jb; j += 4u) {
                        const float32x4_t wt = vmulq_f32(vld1q_f32(w_tile + j), vtk);
                        vst1q_f32(w_tile + j, wt);
                        vst1q_f32(ak + j, vsubq_f32(vld1q_f32(ak + j), wt));
                    }
                    for (; j < jb; j++) {
                        w_tile[j] *= tk;
                        ak[j] -= w_tile[j];
                    }
                }
                for (uint32_t i = k + 1u; i < m; i++) {
                    const float vi = A[(size_t)i * n + k];
                    if (vi == 0.0f) continue;
                    float *ai = A + (size_t)i * n + j0;
                    const float32x4_t vv = vdupq_n_f32(vi);
                    uint32_t j = 0u;
                    for (; j + 8u <= jb; j += 8u) {
                        vst1q_f32(ai + j, vfmsq_f32(vld1q_f32(ai + j), vv, vld1q_f32(w_tile + j)));
                        vst1q_f32(ai + j + 4u, vfmsq_f32(vld1q_f32(ai + j + 4u), vv, vld1q_f32(w_tile + j + 4u)));
                    }
                    for (; j + 4u <= jb; j += 4u) {
                        vst1q_f32(ai + j, vfmsq_f32(vld1q_f32(ai + j), vv, vld1q_f32(w_tile + j)));
                    }
                    for (; j < jb; j++) ai[j] -= vi * w_tile[j];
                }
            }
        } else {
            S[k] = 0.0f;
            tau_l[k] = 0.0f;
        }
        if (k + 1u < n) {
            float *rk = A + (size_t)k * n;
            float rn2 = 0.0f;
            for (uint32_t j = k + 1u; j < n; j++) rn2 += rk[j] * rk[j];
            const float rn = sqrtf(rn2);
            if (rn > 1e-34f && k + 2u < n) {
                const float x0 = rk[k + 1u];
                const float alpha = (x0 >= 0.0f) ? -rn : rn;
                const float v0 = x0 - alpha;
                e[k] = alpha;
                float v2 = 1.0f;
                for (uint32_t j = k + 2u; j < n; j++) {
                    const float vj = rk[j] / v0;
                    rk[j] = vj;
                    v2 += vj * vj;
                }
                const float tk = 2.0f / v2;
                tau_r[k] = tk;
                const uint32_t len = n - (k + 2u);
                const float *vp = rk + (k + 2u);
                for (uint32_t i = k + 1u; i < m; i++) {
                    float *ai = A + (size_t)i * n;
                    float *ap = ai + (k + 2u);
                    float32x4_t sd = vdupq_n_f32(0.0f);
                    uint32_t j = 0u;
                    for (; j + 4u <= len; j += 4u) {
                        sd = vfmaq_f32(sd, vld1q_f32(ap + j), vld1q_f32(vp + j));
                    }
                    float dot = ai[k + 1u] + vaddvq_f32(sd);
                    for (; j < len; j++) dot += ap[j] * vp[j];
                    const float fac = tk * dot;
                    ai[k + 1u] -= fac;
                    const float32x4_t vf = vdupq_n_f32(fac);
                    j = 0u;
                    for (; j + 4u <= len; j += 4u) {
                        vst1q_f32(ap + j, vfmsq_f32(vld1q_f32(ap + j), vf, vld1q_f32(vp + j)));
                    }
                    for (; j < len; j++) ap[j] -= fac * vp[j];
                }
            } else {
                e[k] = rk[k + 1u];
                tau_r[k] = 0.0f;
            }
        }
    }

    // Accumulate Ut[n, m] (= U^T) directly inside buffer U with contiguous NEON!
    float *Ut = U;
    memset(Ut, 0, mn * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) Ut[(size_t)i * m + i] = 1.0f;
    for (int kk = (int)n - 1; kk >= 0; kk--) {
        const uint32_t k = (uint32_t)kk;
        const float tk = tau_l[k];
        if (tk == 0.0f) continue;
        vec[k] = 1.0f;
        for (uint32_t i = k + 1u; i < m; i++) vec[i] = A[(size_t)i * n + k];
        const uint32_t len = m - k;
        const float *vp = vec + k;
        for (uint32_t i = k; i < n; i++) {
            float *ui = Ut + (size_t)i * m + k;
            float32x4_t sd = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= len; j += 4u) {
                sd = vfmaq_f32(sd, vld1q_f32(ui + j), vld1q_f32(vp + j));
            }
            float dot = vaddvq_f32(sd);
            for (; j < len; j++) dot += ui[j] * vp[j];
            const float fac = tk * dot;
            const float32x4_t vf = vdupq_n_f32(fac);
            j = 0u;
            for (; j + 4u <= len; j += 4u) {
                vst1q_f32(ui + j, vfmsq_f32(vld1q_f32(ui + j), vf, vld1q_f32(vp + j)));
            }
            for (; j < len; j++) ui[j] -= fac * vp[j];
        }
    }

    // Accumulate Vt[n, n] with contiguous NEON!
    memset(Vt, 0, (size_t)n * n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) Vt[(size_t)i * n + i] = 1.0f;
    for (int kk = (int)n - 3; kk >= 0; kk--) {
        const uint32_t k = (uint32_t)kk;
        const float tk = tau_r[k];
        if (tk == 0.0f) continue;
        vec[k + 1u] = 1.0f;
        for (uint32_t j = k + 2u; j < n; j++) vec[j] = A[(size_t)k * n + j];
        const uint32_t len = n - (k + 1u);
        const float *vp = vec + (k + 1u);
        for (uint32_t i = k + 1u; i < n; i++) {
            float *vi = Vt + (size_t)i * n + (k + 1u);
            float32x4_t sd = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= len; j += 4u) {
                sd = vfmaq_f32(sd, vld1q_f32(vi + j), vld1q_f32(vp + j));
            }
            float dot = vaddvq_f32(sd);
            for (; j < len; j++) dot += vi[j] * vp[j];
            const float fac = tk * dot;
            const float32x4_t vf = vdupq_n_f32(fac);
            j = 0u;
            for (; j + 4u <= len; j += 4u) {
                vst1q_f32(vi + j, vfmsq_f32(vld1q_f32(vi + j), vf, vld1q_f32(vp + j)));
            }
            for (; j < len; j++) vi[j] -= fac * vp[j];
        }
    }

    golub_kahan_bidiag_ut_f32(m, n, S, e, Ut, Vt, 0);

    // Non-negative singular values, rescale by sc, sort descending, canonical sign (all row-contiguous!).
    for (uint32_t k = 0u; k < n; k++) {
        if (S[k] < 0.0f) {
            S[k] = -S[k];
            float *uk = Ut + (size_t)k * m;
            for (uint32_t r = 0u; r < m; r++) uk[r] = -uk[r];
        }
        S[k] *= sc;
        if (!isfinite(S[k])) return 0;
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < n; j++) {
            if (S[j] > S[best]) best = j;
        }
        if (best != i) {
            const float ts = S[i];
            S[i] = S[best];
            S[best] = ts;
            float *ui = Ut + (size_t)i * m, *ub = Ut + (size_t)best * m;
            for (uint32_t r = 0u; r < m; r++) {
                const float tu = ui[r]; ui[r] = ub[r]; ub[r] = tu;
            }
            float *vi = Vt + (size_t)i * n, *vb = Vt + (size_t)best * n;
            for (uint32_t c = 0u; c < n; c++) {
                const float tv = vi[c]; vi[c] = vb[c]; vb[c] = tv;
            }
        }
        float *ui = Ut + (size_t)i * m;
        float mx = 0.0f;
        uint32_t mi = 0u;
        for (uint32_t r = 0u; r < m; r++) {
            const float a = fabsf(ui[r]);
            if (a > mx) { mx = a; mi = r; }
        }
        if (mx > 0.0f && ui[mi] < 0.0f) {
            for (uint32_t r = 0u; r < m; r++) ui[r] = -ui[r];
            float *vi = Vt + (size_t)i * n;
            for (uint32_t c = 0u; c < n; c++) vi[c] = -vi[c];
        }
    }
    // Transpose Ut[n, m] -> A[m, n] -> U[m, n].
    for (uint32_t c = 0u; c < n; c++) {
        const float *uc = Ut + (size_t)c * m;
        for (uint32_t r = 0u; r < m; r++) A[(size_t)r * n + c] = uc[r];
    }
    memcpy(U, A, mn * sizeof(float));
    return 1;
}

// Pure-baremetal complex square/thin SVD: M[m, n] (m >= n, interleaved {re, im})
// -> U[m, n], real S[n], Vh[n, n] (interleaved {re, im}) with M = U * diag(S) * Vh.
// Uses underflow-safe phase normalization, row-major NEON bidiagonalization, and
// transposed Ut for contiguous 8-wide NEON Golub-Kahan rotations!
// Scratch needs: 2*m*n (A) + 7*n + 2*max(m, n) floats.
static int thin_svd_cpx_f32(uint32_t m, uint32_t n, const float *M, float *U,
                            float *S, float *Vh, float *work)
{
    float sc = 0.0f;
    const size_t mn2 = 2u * (size_t)m * n;
    for (size_t i = 0u; i < mn2; i++) {
        if (!isfinite(M[i])) return 0;
        const float a = fabsf(M[i]);
        if (a > sc) sc = a;
    }
    if (sc == 0.0f) {
        memset(U, 0, mn2 * sizeof(float));
        memset(Vh, 0, 2u * (size_t)n * n * sizeof(float));
        memset(S, 0, (size_t)n * sizeof(float));
        for (uint32_t i = 0u; i < n; i++) {
            U[2u * ((size_t)i * n + i)] = 1.0f;
            Vh[2u * ((size_t)i * n + i)] = 1.0f;
        }
        return 1;
    }

    float *A = work;
    float *e = A + mn2;
    float *tau_l = e + n;
    float *tau_r = tau_l + n;
    float *ph_l = tau_r + n;
    float *ph_r = ph_l + 2u * n;
    float *vec = ph_r + 2u * n;

    {
        if (sc >= 1.0e-37f && sc <= 1.0e37f) {
            const float inv_sc = 1.0f / sc;
            const float32x4_t vis = vdupq_n_f32(inv_sc);
            size_t i = 0u;
            for (; i + 4u <= mn2; i += 4u) {
                vst1q_f32(A + i, vmulq_f32(vld1q_f32(M + i), vis));
            }
            for (; i < mn2; i++) A[i] = M[i] * inv_sc;
        } else {
            for (size_t i = 0u; i < mn2; i++) A[i] = M[i] / sc;
        }
    }
    memset(e, 0, (size_t)n * sizeof(float));
    memset(tau_l, 0, (size_t)n * sizeof(float));
    memset(tau_r, 0, (size_t)n * sizeof(float));
    for (uint32_t k = 0u; k < n; k++) {
        ph_l[2u * k] = 1.0f; ph_l[2u * k + 1u] = 0.0f;
        ph_r[2u * k] = 1.0f; ph_r[2u * k + 1u] = 0.0f;
    }

    float wr_tile[256], wi_tile[256];
    // Complex Householder bidiagonalization -> REAL non-negative bidiagonal (S, e).
    for (uint32_t k = 0u; k < n; k++) {
        float nrm2 = 0.0f;
        for (uint32_t i = k; i < m; i++) {
            const float xr = A[2u * ((size_t)i * n + k)];
            const float xi = A[2u * ((size_t)i * n + k) + 1u];
            nrm2 += xr * xr + xi * xi;
        }
        const float nrm = sqrtf(nrm2);
        if (nrm > 1e-34f) {
            const float x0r = A[2u * ((size_t)k * n + k)];
            const float x0i = A[2u * ((size_t)k * n + k) + 1u];
            const float a0 = hypot_safe_f32(x0r, x0i);
            const float pr = (a0 > 0.0f) ? (x0r / a0) : 1.0f;
            const float pi = (a0 > 0.0f) ? (x0i / a0) : 0.0f;
            // v0 = (a0 + nrm) * p -> x / v0 = (x * conj(p)) / (a0 + nrm) (never underflows!)
            const float v0_mag = a0 + nrm;
            S[k] = nrm;
            ph_l[2u * k] = -pr;
            ph_l[2u * k + 1u] = -pi;
            float v2 = 1.0f;
            for (uint32_t i = k + 1u; i < m; i++) {
                const float xr = A[2u * ((size_t)i * n + k)];
                const float xi = A[2u * ((size_t)i * n + k) + 1u];
                const float vr = (xr * pr + xi * pi) / v0_mag;
                const float vi = (xi * pr - xr * pi) / v0_mag;
                A[2u * ((size_t)i * n + k)] = vr;
                A[2u * ((size_t)i * n + k) + 1u] = vi;
                v2 += vr * vr + vi * vi;
            }
            const float tk = 2.0f / v2;
            tau_l[k] = tk;
            // Row-major NEON left reflector update: w[j] = sum_i conj(v[i]) * A[i, j]
            for (uint32_t j0 = k + 1u; j0 < n; j0 += 256u) {
                const uint32_t jb = (n - j0 < 256u) ? (n - j0) : 256u;
                float *ak = A + 2u * ((size_t)k * n + j0);
                for (uint32_t j = 0u; j < jb; j++) {
                    wr_tile[j] = ak[2u * j];
                    wi_tile[j] = ak[2u * j + 1u];
                }
                for (uint32_t i = k + 1u; i < m; i++) {
                    const float vr = A[2u * ((size_t)i * n + k)];
                    const float vi = A[2u * ((size_t)i * n + k) + 1u];
                    const float *ai = A + 2u * ((size_t)i * n + j0);
                    const float32x4_t vvr = vdupq_n_f32(vr), vvi = vdupq_n_f32(vi);
                    uint32_t j = 0u;
                    for (; j + 4u <= jb; j += 4u) {
                        const float32x4x2_t a = vld2q_f32(ai + 2u * j);
                        float32x4_t wr = vld1q_f32(wr_tile + j);
                        float32x4_t wi = vld1q_f32(wi_tile + j);
                        wr = vfmaq_f32(wr, vvr, a.val[0]);
                        wr = vfmaq_f32(wr, vvi, a.val[1]);
                        wi = vfmaq_f32(wi, vvr, a.val[1]);
                        wi = vfmsq_f32(wi, vvi, a.val[0]);
                        vst1q_f32(wr_tile + j, wr);
                        vst1q_f32(wi_tile + j, wi);
                    }
                    for (; j < jb; j++) {
                        const float ar = ai[2u * j], aim = ai[2u * j + 1u];
                        wr_tile[j] += vr * ar + vi * aim;
                        wi_tile[j] += vr * aim - vi * ar;
                    }
                }
                for (uint32_t j = 0u; j < jb; j++) {
                    const float fr = tk * wr_tile[j], fi = tk * wi_tile[j];
                    wr_tile[j] = fr;
                    wi_tile[j] = fi;
                    const float rr = ak[2u * j] - fr;
                    const float ri = ak[2u * j + 1u] - fi;
                    ak[2u * j] = (-pr) * rr - pi * ri;
                    ak[2u * j + 1u] = (-pr) * ri + pi * rr;
                }
                for (uint32_t i = k + 1u; i < m; i++) {
                    const float vr = A[2u * ((size_t)i * n + k)];
                    const float vi = A[2u * ((size_t)i * n + k) + 1u];
                    float *ai = A + 2u * ((size_t)i * n + j0);
                    const float32x4_t vvr = vdupq_n_f32(vr), vvi = vdupq_n_f32(vi);
                    uint32_t j = 0u;
                    for (; j + 4u <= jb; j += 4u) {
                        float32x4x2_t a = vld2q_f32(ai + 2u * j);
                        const float32x4_t fr = vld1q_f32(wr_tile + j);
                        const float32x4_t fi = vld1q_f32(wi_tile + j);
                        a.val[0] = vfmsq_f32(a.val[0], vvr, fr);
                        a.val[0] = vfmaq_f32(a.val[0], vvi, fi);
                        a.val[1] = vfmsq_f32(a.val[1], vvr, fi);
                        a.val[1] = vfmsq_f32(a.val[1], vvi, fr);
                        vst2q_f32(ai + 2u * j, a);
                    }
                    for (; j < jb; j++) {
                        ai[2u * j] -= (vr * wr_tile[j] - vi * wi_tile[j]);
                        ai[2u * j + 1u] -= (vr * wi_tile[j] + vi * wr_tile[j]);
                    }
                }
            }
        } else {
            S[k] = 0.0f;
            tau_l[k] = 0.0f;
        }
        // Right reflector on row k, cols k+1..n-1.
        if (k + 1u < n) {
            float *rk = A + 2u * (size_t)k * n;
            float rn2 = 0.0f;
            for (uint32_t j = k + 1u; j < n; j++) {
                const float xr = rk[2u * j], xi = rk[2u * j + 1u];
                rn2 += xr * xr + xi * xi;
            }
            const float rn = sqrtf(rn2);
            if (rn > 1e-34f) {
                const float x0r = rk[2u * (k + 1u)];
                const float x0i = rk[2u * (k + 1u) + 1u];
                const float a0 = hypot_safe_f32(x0r, x0i);
                const float pr = (a0 > 0.0f) ? (x0r / a0) : 1.0f;
                const float pi = (a0 > 0.0f) ? (x0i / a0) : 0.0f;
                e[k] = rn;
                ph_r[2u * k] = -pr;
                ph_r[2u * k + 1u] = -pi;
                if (k + 2u < n) {
                    // u0 = (a0 + rn) * conj(p) -> conj(x) / u0 = (conj(x) * p) / (a0 + rn)
                    const float u0_mag = a0 + rn;
                    float v2 = 1.0f;
                    for (uint32_t j = k + 2u; j < n; j++) {
                        const float xr = rk[2u * j], xi = rk[2u * j + 1u];
                        const float vr = (xr * pr + xi * pi) / u0_mag;
                        const float vi = (xr * pi - xi * pr) / u0_mag;
                        rk[2u * j] = vr;
                        rk[2u * j + 1u] = vi;
                        v2 += vr * vr + vi * vi;
                    }
                    const float tk = 2.0f / v2;
                    tau_r[k] = tk;
                    const uint32_t len = n - (k + 2u);
                    const float *vp = rk + 2u * (k + 2u);
                    for (uint32_t i = k + 1u; i < m; i++) {
                        float *ai = A + 2u * (size_t)i * n;
                        float *ap = ai + 2u * (k + 2u);
                        float32x4_t sdr = vdupq_n_f32(0.0f), sdi = vdupq_n_f32(0.0f);
                        uint32_t j = 0u;
                        for (; j + 4u <= len; j += 4u) {
                            const float32x4x2_t a = vld2q_f32(ap + 2u * j);
                            const float32x4x2_t vv = vld2q_f32(vp + 2u * j);
                            sdr = vfmaq_f32(sdr, a.val[0], vv.val[0]);
                            sdr = vfmsq_f32(sdr, a.val[1], vv.val[1]);
                            sdi = vfmaq_f32(sdi, a.val[0], vv.val[1]);
                            sdi = vfmaq_f32(sdi, a.val[1], vv.val[0]);
                        }
                        float dr = ai[2u * (k + 1u)] + vaddvq_f32(sdr);
                        float di = ai[2u * (k + 1u) + 1u] + vaddvq_f32(sdi);
                        for (; j < len; j++) {
                            const float ar = ap[2u * j], aim = ap[2u * j + 1u];
                            const float vr = vp[2u * j], vi = vp[2u * j + 1u];
                            dr += ar * vr - aim * vi;
                            di += ar * vi + aim * vr;
                        }
                        const float fr = tk * dr, fi = tk * di;
                        ai[2u * (k + 1u)] -= fr;
                        ai[2u * (k + 1u) + 1u] -= fi;
                        const float32x4_t vfr = vdupq_n_f32(fr), vfi = vdupq_n_f32(fi);
                        j = 0u;
                        for (; j + 4u <= len; j += 4u) {
                            float32x4x2_t a = vld2q_f32(ap + 2u * j);
                            const float32x4x2_t vv = vld2q_f32(vp + 2u * j);
                            a.val[0] = vfmsq_f32(a.val[0], vfr, vv.val[0]);
                            a.val[0] = vfmsq_f32(a.val[0], vfi, vv.val[1]);
                            a.val[1] = vfmsq_f32(a.val[1], vfi, vv.val[0]);
                            a.val[1] = vfmaq_f32(a.val[1], vfr, vv.val[1]);
                            vst2q_f32(ap + 2u * j, a);
                        }
                        for (; j < len; j++) {
                            const float vr = vp[2u * j], vi = vp[2u * j + 1u];
                            ap[2u * j] -= (fr * vr + fi * vi);
                            ap[2u * j + 1u] -= (fi * vr - fr * vi);
                        }
                    }
                } else {
                    tau_r[k] = 0.0f;
                    ph_r[2u * k] = pr;
                    ph_r[2u * k + 1u] = pi;
                }
                const float qr = ph_r[2u * k], qi = -ph_r[2u * k + 1u];
                for (uint32_t i = k + 1u; i < m; i++) {
                    float *p_el = A + 2u * ((size_t)i * n + (k + 1u));
                    const float ar = p_el[0], aim = p_el[1];
                    p_el[0] = ar * qr - aim * qi;
                    p_el[1] = ar * qi + aim * qr;
                }
            } else {
                e[k] = 0.0f;
                tau_r[k] = 0.0f;
            }
        }
    }

    // Accumulate Ut[n, m] (= U^T, non-conjugate) inside U with contiguous NEON!
    float *Ut = U;
    memset(Ut, 0, mn2 * sizeof(float));
    for (uint32_t k = 0u; k < n; k++) {
        Ut[2u * ((size_t)k * m + k)] = ph_l[2u * k];
        Ut[2u * ((size_t)k * m + k) + 1u] = ph_l[2u * k + 1u];
    }
    for (int kk = (int)n - 1; kk >= 0; kk--) {
        const uint32_t k = (uint32_t)kk;
        const float tk = tau_l[k];
        if (tk == 0.0f) continue;
        vec[2u * k] = 1.0f; vec[2u * k + 1u] = 0.0f;
        for (uint32_t i = k + 1u; i < m; i++) {
            vec[2u * i] = A[2u * ((size_t)i * n + k)];
            vec[2u * i + 1u] = A[2u * ((size_t)i * n + k) + 1u];
        }
        const uint32_t len = m - k;
        const float *vp = vec + 2u * k;
        for (uint32_t r = k; r < n; r++) {
            float *ur = Ut + 2u * ((size_t)r * m + k);
            float32x4_t sdr = vdupq_n_f32(0.0f), sdi = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= len; j += 4u) {
                const float32x4x2_t u = vld2q_f32(ur + 2u * j);
                const float32x4x2_t vv = vld2q_f32(vp + 2u * j);
                sdr = vfmaq_f32(sdr, u.val[0], vv.val[0]);
                sdr = vfmaq_f32(sdr, u.val[1], vv.val[1]);
                sdi = vfmaq_f32(sdi, u.val[1], vv.val[0]);
                sdi = vfmsq_f32(sdi, u.val[0], vv.val[1]);
            }
            float dr = vaddvq_f32(sdr), di = vaddvq_f32(sdi);
            for (; j < len; j++) {
                const float vr = vp[2u * j], vi = vp[2u * j + 1u];
                const float u0 = ur[2u * j], u1 = ur[2u * j + 1u];
                dr += u0 * vr + u1 * vi;
                di += u1 * vr - u0 * vi;
            }
            const float fr = tk * dr, fi = tk * di;
            const float32x4_t vfr = vdupq_n_f32(fr), vfi = vdupq_n_f32(fi);
            j = 0u;
            for (; j + 4u <= len; j += 4u) {
                float32x4x2_t u = vld2q_f32(ur + 2u * j);
                const float32x4x2_t vv = vld2q_f32(vp + 2u * j);
                u.val[0] = vfmsq_f32(u.val[0], vfr, vv.val[0]);
                u.val[0] = vfmaq_f32(u.val[0], vfi, vv.val[1]);
                u.val[1] = vfmsq_f32(u.val[1], vfr, vv.val[1]);
                u.val[1] = vfmsq_f32(u.val[1], vfi, vv.val[0]);
                vst2q_f32(ur + 2u * j, u);
            }
            for (; j < len; j++) {
                const float vr = vp[2u * j], vi = vp[2u * j + 1u];
                ur[2u * j] -= (vr * fr - vi * fi);
                ur[2u * j + 1u] -= (vr * fi + vi * fr);
            }
        }
    }

    // Accumulate Vh[n, n] with contiguous NEON!
    memset(Vh, 0, 2u * (size_t)n * n * sizeof(float));
    Vh[0] = 1.0f;
    for (uint32_t k = 0u; k + 1u < n; k++) {
        Vh[2u * ((size_t)(k + 1u) * n + (k + 1u))] = ph_r[2u * k];
        Vh[2u * ((size_t)(k + 1u) * n + (k + 1u)) + 1u] = ph_r[2u * k + 1u];
    }
    for (int kk = (int)n - 3; kk >= 0; kk--) {
        const uint32_t k = (uint32_t)kk;
        const float tk = tau_r[k];
        if (tk == 0.0f) continue;
        vec[2u * (k + 1u)] = 1.0f; vec[2u * (k + 1u) + 1u] = 0.0f;
        for (uint32_t j = k + 2u; j < n; j++) {
            vec[2u * j] = A[2u * ((size_t)k * n + j)];
            vec[2u * j + 1u] = A[2u * ((size_t)k * n + j) + 1u];
        }
        const uint32_t len = n - (k + 1u);
        const float *vp = vec + 2u * (k + 1u);
        for (uint32_t i = k + 1u; i < n; i++) {
            float *vi = Vh + 2u * ((size_t)i * n + (k + 1u));
            float32x4_t sdr = vdupq_n_f32(0.0f), sdi = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= len; j += 4u) {
                const float32x4x2_t r = vld2q_f32(vi + 2u * j);
                const float32x4x2_t vv = vld2q_f32(vp + 2u * j);
                sdr = vfmaq_f32(sdr, r.val[0], vv.val[0]);
                sdr = vfmsq_f32(sdr, r.val[1], vv.val[1]);
                sdi = vfmaq_f32(sdi, r.val[0], vv.val[1]);
                sdi = vfmaq_f32(sdi, r.val[1], vv.val[0]);
            }
            float dr = vaddvq_f32(sdr), di = vaddvq_f32(sdi);
            for (; j < len; j++) {
                const float vr = vp[2u * j], vim = vp[2u * j + 1u];
                const float rr = vi[2u * j], rim = vi[2u * j + 1u];
                dr += rr * vr - rim * vim;
                di += rr * vim + rim * vr;
            }
            const float fr = tk * dr, fi = tk * di;
            const float32x4_t vfr = vdupq_n_f32(fr), vfi = vdupq_n_f32(fi);
            j = 0u;
            for (; j + 4u <= len; j += 4u) {
                float32x4x2_t r = vld2q_f32(vi + 2u * j);
                const float32x4x2_t vv = vld2q_f32(vp + 2u * j);
                r.val[0] = vfmsq_f32(r.val[0], vfr, vv.val[0]);
                r.val[0] = vfmsq_f32(r.val[0], vfi, vv.val[1]);
                r.val[1] = vfmsq_f32(r.val[1], vfi, vv.val[0]);
                r.val[1] = vfmaq_f32(r.val[1], vfr, vv.val[1]);
                vst2q_f32(vi + 2u * j, r);
            }
            for (; j < len; j++) {
                const float vr = vp[2u * j], vim = vp[2u * j + 1u];
                vi[2u * j] -= (fr * vr + fi * vim);
                vi[2u * j + 1u] -= (fi * vr - fr * vim);
            }
        }
    }

    // Real Golub-Kahan QR on real (S, e), updating complex Ut and Vh with 8-wide NEON!
    golub_kahan_bidiag_ut_f32(m, n, S, e, Ut, Vh, 1);

    for (uint32_t k = 0u; k < n; k++) {
        if (S[k] < 0.0f) {
            S[k] = -S[k];
            float *uk = Ut + (size_t)k * 2u * m;
            for (uint32_t r = 0u; r < 2u * m; r++) uk[r] = -uk[r];
        }
        S[k] *= sc;
        if (!isfinite(S[k])) return 0;
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < n; j++) {
            if (S[j] > S[best]) best = j;
        }
        if (best != i) {
            const float ts = S[i];
            S[i] = S[best];
            S[best] = ts;
            float *ui = Ut + (size_t)i * 2u * m, *ub = Ut + (size_t)best * 2u * m;
            for (uint32_t r = 0u; r < 2u * m; r++) {
                const float tu = ui[r]; ui[r] = ub[r]; ub[r] = tu;
            }
            float *vi = Vh + (size_t)i * 2u * n, *vb = Vh + (size_t)best * 2u * n;
            for (uint32_t c = 0u; c < 2u * n; c++) {
                const float tv = vi[c]; vi[c] = vb[c]; vb[c] = tv;
            }
        }
        float *ui = Ut + (size_t)i * 2u * m;
        float mx = 0.0f;
        uint32_t mi = 0u;
        for (uint32_t r = 0u; r < m; r++) {
            const float a = hypot_safe_f32(ui[2u * r], ui[2u * r + 1u]);
            if (a > mx) { mx = a; mi = r; }
        }
        if (mx > 0.0f) {
            const float pr = ui[2u * mi] / mx;
            const float pi = ui[2u * mi + 1u] / mx;
            for (uint32_t r = 0u; r < m; r++) {
                const float ur = ui[2u * r], uim = ui[2u * r + 1u];
                ui[2u * r] = ur * pr + uim * pi;
                ui[2u * r + 1u] = uim * pr - ur * pi;
            }
            float *vi = Vh + (size_t)i * 2u * n;
            for (uint32_t c = 0u; c < n; c++) {
                const float vr = vi[2u * c], vim = vi[2u * c + 1u];
                vi[2u * c] = vr * pr - vim * pi;
                vi[2u * c + 1u] = vr * pi + vim * pr;
            }
        }
    }
    // Transpose Ut[n, m] -> A[m, n] -> U[m, n] (complex pairs).
    for (uint32_t c = 0u; c < n; c++) {
        const float *uc = Ut + (size_t)c * 2u * m;
        for (uint32_t r = 0u; r < m; r++) {
            A[2u * ((size_t)r * n + c)] = uc[2u * r];
            A[2u * ((size_t)r * n + c) + 1u] = uc[2u * r + 1u];
        }
    }
    memcpy(U, A, mn2 * sizeof(float));
    return 1;
}

// Implicit QL (tql2) for real symmetric tridiagonal matrix T[n, n]:
// d[n] diagonal, e[n] off-diagonal with e[0..n-2] active, e[n-1] = 0.
// Outputs eigenvalues in d[0..n-1] and eigenvectors as columns of Z[n, n].
static void tridiag_tql2_f32(uint32_t n, float *d, float *e, float *Z)
{
    memset(Z, 0, (size_t)n * n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) Z[(size_t)i * n + i] = 1.0f;
    if (n <= 1u) return;
    e[n - 1u] = 0.0f;
    float tmax = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        const float ad = fabsf(d[i]);
        if (ad > tmax) tmax = ad;
        if (i + 1u < n) {
            const float ae = fabsf(e[i]);
            if (ae > tmax) tmax = ae;
        }
    }
    if (tmax == 0.0f || !isfinite(tmax)) return;
    for (uint32_t i = 0u; i < n; i++) {
        d[i] /= tmax;
        if (i + 1u < n) e[i] /= tmax;
    }
    for (uint32_t l = 0u; l < n; l++) {
        for (uint32_t iter = 0u; iter < 50u; iter++) {
            uint32_t m = l;
            while (m + 1u < n) {
                const float dd = fabsf(d[m]) + fabsf(d[m + 1u]);
                if (fabsf(e[m]) <= TNS_SVD_EPS * dd) break;
                m++;
            }
            if (m == l) break;
            float g = (d[l + 1u] - d[l]) / (2.0f * e[l]);
            float r = hypot_safe_f32(g, 1.0f);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0f ? r : -r));
            float s = 1.0f, c = 1.0f, p = 0.0f;
            int broke = 0;
            for (int ii = (int)m - 1; ii >= (int)l; ii--) {
                const uint32_t i = (uint32_t)ii;
                const float f = s * e[i];
                const float b = c * e[i];
                r = hypot_safe_f32(f, g);
                e[i + 1u] = r;
                if (r == 0.0f) {
                    d[i + 1u] -= p;
                    e[m] = 0.0f;
                    broke = 1;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1u] - p;
                r = (d[i] - g) * s + 2.0f * c * b;
                p = s * r;
                d[i + 1u] = g + p;
                g = c * r - b;
                for (uint32_t k = 0u; k < n; k++) {
                    const float z0 = Z[(size_t)k * n + i];
                    const float z1 = Z[(size_t)k * n + i + 1u];
                    Z[(size_t)k * n + i + 1u] = s * z0 + c * z1;
                    Z[(size_t)k * n + i] = c * z0 - s * z1;
                }
            }
            if (!broke) {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0f;
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) d[i] *= tmax;
}

static inline float compute_vn_entropy(const float *S, uint32_t n)
{
    double sum2 = 0.0;
    float mx = 0.0f;
    for (uint32_t k = 0u; k < n; k++) {
        if (S[k] > mx) mx = S[k];
    }
    if (mx <= 0.0f) return 0.0f;
    for (uint32_t k = 0u; k < n; k++) {
        const double r = (double)(S[k] / mx);
        sum2 += r * r;
    }
    if (sum2 <= 0.0) return 0.0f;
    double ent = 0.0;
    for (uint32_t k = 0u; k < n; k++) {
        const double r = (double)(S[k] / mx);
        const double p = (r * r) / sum2;
        if (p > 1e-30) ent -= p * log(p);
    }
    return ent < 0.0 ? 0.0f : (float)ent;
}

static inline uint32_t choose_trunc_rank(const float *S, uint32_t n,
                                         uint32_t chi_max, float cutoff,
                                         double *disc_out)
{
    uint32_t r = n < chi_max ? n : chi_max;
    if (r == 0u) r = 1u;
    if (cutoff > 0.0f && n > 0u && S[0] > 0.0f) {
        const float thresh = cutoff * S[0];
        uint32_t rc = 1u;
        while (rc < r && S[rc] >= thresh) rc++;
        r = rc;
    }
    double disc = 0.0;
    for (uint32_t k = r; k < n; k++) {
        const double sk = (double)S[k];
        disc += sk * sk;
    }
    if (disc_out != NULL) *disc_out = disc;
    return r;
}

// ---------------------------------------------------------------------------
// Operation 1: Batched MPS Overlap, MPO Expectation, Variance, Local & Corr
// ---------------------------------------------------------------------------

// Real single-chain expect worker. Scratch size per chain:
//   env_a, env_b: 2 * dw_eff * chi^2 (plus dw_eff^2 * chi^2 if var)
//   EL, ER: (L + 1) * chi^2 * 2 if local or corr
//   tmp: 2 * chi^2
static uint32_t cpu_expect_chain_real(
    const bm_tns_expect_desc *d, const float *psi_b, const float *phi_b,
    const float *mpo_b, const float *op1, const float *op2, float *ov_out,
    float *ex_out, float *var_out, float *loc_out, float *corr_out,
    float *work)
{
    const uint32_t L = d->L, P = d->d, chi = d->chi;
    const uint32_t dw = (mpo_b != NULL) ? d->dw : 1u;
    const size_t c2 = (size_t)chi * chi;
    const size_t site_sz = (size_t)P * c2;
    const size_t mpo_site_sz = (size_t)dw * dw * P * P;
    uint32_t eb = 0u;

    if (!all_finite_f32(psi_b, (size_t)L * site_sz)) eb |= 1u;
    if (phi_b != psi_b && !all_finite_f32(phi_b, (size_t)L * site_sz)) eb |= 1u;
    if (mpo_b != NULL && !all_finite_f32(mpo_b, (size_t)L * mpo_site_sz)) {
        eb |= 1u;
    }
    if (op1 != NULL && !all_finite_f32(op1, (size_t)P * P)) eb |= 1u;
    if (op2 != NULL && op2 != op1 && !all_finite_f32(op2, (size_t)P * P)) {
        eb |= 1u;
    }
    if ((eb & 1u) != 0u) return eb;

    float *tmp0 = work;
    float *tmp1 = tmp0 + c2;
    float *ptr = tmp1 + c2;

    const int need_ov = (ov_out != NULL) || (var_out != NULL);
    const int need_loc = (loc_out != NULL) || (corr_out != NULL);
    float ov_val = 0.0f;

    // 1a. Overlap & optional left/right overlap environments EL[0..L], ER[0..L].
    if (need_ov || need_loc) {
        if (need_loc) {
            float *EL = ptr;
            float *ER = EL + (size_t)(L + 1u) * c2;
            memset(EL, 0, c2 * sizeof(float));
            EL[0] = 1.0f;
            for (uint32_t i = 0u; i < L; i++) {
                const float *El = EL + (size_t)i * c2;
                float *En = EL + (size_t)(i + 1u) * c2;
                const float *Ps = psi_b + (size_t)i * site_sz;
                const float *Ph = phi_b + (size_t)i * site_sz;
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                memset(En, 0, c2 * sizeof(float));
                for (uint32_t s = 0u; s < P; s++) {
                    const float *ps = Ps + (size_t)s * c2;
                    const float *ph = Ph + (size_t)s * c2;
                    neon_gemm_nn_f32(dl, dr, dl, 1.0f, El, chi, ps, chi, 0.0f,
                                     tmp0, chi);
                    neon_gemm_tn_f32(dr, dr, dl, 1.0f, ph, chi, tmp0, chi, 1.0f,
                                     En, chi);
                }
            }
            ov_val = EL[(size_t)L * c2];
            if (!isfinite(ov_val)) eb |= 1u;

            memset(ER + (size_t)L * c2, 0, c2 * sizeof(float));
            ER[(size_t)L * c2] = 1.0f;
            for (int ii = (int)L - 1; ii >= 0; ii--) {
                const uint32_t i = (uint32_t)ii;
                const float *Er = ER + (size_t)(i + 1u) * c2;
                float *En = ER + (size_t)i * c2;
                const float *Ps = psi_b + (size_t)i * site_sz;
                const float *Ph = phi_b + (size_t)i * site_sz;
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                memset(En, 0, c2 * sizeof(float));
                for (uint32_t s = 0u; s < P; s++) {
                    const float *ps = Ps + (size_t)s * c2;
                    const float *ph = Ph + (size_t)s * c2;
                    // tmp0[al, ar'] = sum_ar ps[al, ar] * Er[ar', ar]
                    neon_gemm_nt_f32(dl, dr, dr, 1.0f, ps, chi, Er, chi, 0.0f,
                                     tmp0, chi);
                    // En[al', al] += sum_{ar'} ph[al', ar'] * tmp0[al, ar']
                    neon_gemm_nt_f32(dl, dl, dr, 1.0f, ph, chi, tmp0, chi, 1.0f,
                                     En, chi);
                }
            }

            // Local site observables <phi | O1_i | psi>.
            if (loc_out != NULL) {
                for (uint32_t i = 0u; i < L; i++) {
                    const float *El = EL + (size_t)i * c2;
                    const float *Er = ER + (size_t)(i + 1u) * c2;
                    const float *Ps = psi_b + (size_t)i * site_sz;
                    const float *Ph = phi_b + (size_t)i * site_sz;
                    const uint32_t dl = (i == 0u) ? 1u : chi;
                    const uint32_t dr = (i + 1u == L) ? 1u : chi;
                    float acc = 0.0f;
                    for (uint32_t s = 0u; s < P; s++) {
                        // tmp0[al, ar'] = sum_{al_k, ar} El[al, al_k] * Ps[s, al_k, ar] -> Wait:
                        // First tmp0[al_b, ar_k] = El * Ps[s]
                        neon_gemm_nn_f32(dl, dr, dl, 1.0f, El, chi,
                                         Ps + (size_t)s * c2, chi, 0.0f, tmp0,
                                         chi);
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            const float o = op1[(size_t)sp * P + s];
                            if (o == 0.0f) continue;
                            // tmp1[ar_b, ar_k] = Ph[sp]^T * tmp0
                            neon_gemm_tn_f32(dr, dr, dl, 1.0f,
                                             Ph + (size_t)sp * c2, chi, tmp0,
                                             chi, 0.0f, tmp1, chi);
                            float tr = 0.0f;
                            for (uint32_t r = 0u; r < dr; r++) {
                                for (uint32_t c = 0u; c < dr; c++) {
                                    tr += tmp1[(size_t)r * chi + c] *
                                          Er[(size_t)r * chi + c];
                                }
                            }
                            acc += o * tr;
                        }
                    }
                    if (!isfinite(acc)) eb |= 1u;
                    loc_out[i] = acc;
                }
            }

            // Spatial two-point correlator <phi | O1_{i0} O2_j | psi>.
            if (corr_out != NULL) {
                const uint32_t i0 = d->corr_site_i;
                const float *O2 = (op2 != NULL) ? op2 : op1;
                float *Ccur = ER + (size_t)(L + 1u) * c2;
                float *Cnxt = Ccur + c2;

                // j == i0: product operator O1 * O2 at site i0.
                {
                    const float *El = EL + (size_t)i0 * c2;
                    const float *Er = ER + (size_t)(i0 + 1u) * c2;
                    const float *Ps = psi_b + (size_t)i0 * site_sz;
                    const float *Ph = phi_b + (size_t)i0 * site_sz;
                    const uint32_t dl = (i0 == 0u) ? 1u : chi;
                    const uint32_t dr = (i0 + 1u == L) ? 1u : chi;
                    float acc = 0.0f;
                    for (uint32_t s = 0u; s < P; s++) {
                        neon_gemm_nn_f32(dl, dr, dl, 1.0f, El, chi,
                                         Ps + (size_t)s * c2, chi, 0.0f, tmp0,
                                         chi);
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            float o12 = 0.0f;
                            for (uint32_t sm = 0u; sm < P; sm++) {
                                o12 += op1[(size_t)sp * P + sm] *
                                       O2[(size_t)sm * P + s];
                            }
                            if (o12 == 0.0f) continue;
                            neon_gemm_tn_f32(dr, dr, dl, 1.0f,
                                             Ph + (size_t)sp * c2, chi, tmp0,
                                             chi, 0.0f, tmp1, chi);
                            float tr = 0.0f;
                            for (uint32_t r = 0u; r < dr; r++) {
                                for (uint32_t c = 0u; c < dr; c++) {
                                    tr += tmp1[(size_t)r * chi + c] *
                                          Er[(size_t)r * chi + c];
                                }
                            }
                            acc += o12 * tr;
                        }
                    }
                    if (!isfinite(acc)) eb |= 1u;
                    corr_out[i0] = acc;
                }

                // j > i0: seed Ccur at i0 with O1, sweep right.
                if (i0 + 1u < L) {
                    const float *El = EL + (size_t)i0 * c2;
                    const float *Ps = psi_b + (size_t)i0 * site_sz;
                    const float *Ph = phi_b + (size_t)i0 * site_sz;
                    const uint32_t dl = (i0 == 0u) ? 1u : chi;
                    const uint32_t dr = chi;
                    memset(Ccur, 0, c2 * sizeof(float));
                    for (uint32_t s = 0u; s < P; s++) {
                        neon_gemm_nn_f32(dl, dr, dl, 1.0f, El, chi,
                                         Ps + (size_t)s * c2, chi, 0.0f, tmp0,
                                         chi);
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            const float o = op1[(size_t)sp * P + s];
                            if (o == 0.0f) continue;
                            neon_gemm_tn_f32(dr, dr, dl, o,
                                             Ph + (size_t)sp * c2, chi, tmp0,
                                             chi, 1.0f, Ccur, chi);
                        }
                    }
                    for (uint32_t j = i0 + 1u; j < L; j++) {
                        const float *Er = ER + (size_t)(j + 1u) * c2;
                        const float *Pj = psi_b + (size_t)j * site_sz;
                        const float *Fj = phi_b + (size_t)j * site_sz;
                        const uint32_t dj_r = (j + 1u == L) ? 1u : chi;
                        float acc = 0.0f;
                        memset(Cnxt, 0, c2 * sizeof(float));
                        for (uint32_t s = 0u; s < P; s++) {
                            neon_gemm_nn_f32(chi, dj_r, chi, 1.0f, Ccur, chi,
                                             Pj + (size_t)s * c2, chi, 0.0f,
                                             tmp0, chi);
                            // Propagate identity transfer to j+1
                            if (j + 1u < L) {
                                neon_gemm_tn_f32(dj_r, dj_r, chi, 1.0f,
                                                 Fj + (size_t)s * c2, chi, tmp0,
                                                 chi, 1.0f, Cnxt, chi);
                            }
                            for (uint32_t sp = 0u; sp < P; sp++) {
                                const float o = O2[(size_t)sp * P + s];
                                if (o == 0.0f) continue;
                                neon_gemm_tn_f32(dj_r, dj_r, chi, 1.0f,
                                                 Fj + (size_t)sp * c2, chi,
                                                 tmp0, chi, 0.0f, tmp1, chi);
                                float tr = 0.0f;
                                for (uint32_t r = 0u; r < dj_r; r++) {
                                    for (uint32_t c = 0u; c < dj_r; c++) {
                                        tr += tmp1[(size_t)r * chi + c] *
                                              Er[(size_t)r * chi + c];
                                    }
                                }
                                acc += o * tr;
                            }
                        }
                        if (!isfinite(acc)) eb |= 1u;
                        corr_out[j] = acc;
                        float *sw = Ccur;
                        Ccur = Cnxt;
                        Cnxt = sw;
                    }
                }

                // j < i0: seed Ccur at i0 with O1 from right, sweep left.
                if (i0 > 0u) {
                    const float *Er = ER + (size_t)(i0 + 1u) * c2;
                    const float *Ps = psi_b + (size_t)i0 * site_sz;
                    const float *Ph = phi_b + (size_t)i0 * site_sz;
                    const uint32_t dl = chi;
                    const uint32_t dr = (i0 + 1u == L) ? 1u : chi;
                    memset(Ccur, 0, c2 * sizeof(float));
                    for (uint32_t s = 0u; s < P; s++) {
                        neon_gemm_nt_f32(dl, dr, dr, 1.0f, Ps + (size_t)s * c2,
                                         chi, Er, chi, 0.0f, tmp0, chi);
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            const float o = op1[(size_t)sp * P + s];
                            if (o == 0.0f) continue;
                            neon_gemm_nt_f32(dl, dl, dr, o,
                                             Ph + (size_t)sp * c2, chi, tmp0,
                                             chi, 1.0f, Ccur, chi);
                        }
                    }
                    for (int jj = (int)i0 - 1; jj >= 0; jj--) {
                        const uint32_t j = (uint32_t)jj;
                        const float *El = EL + (size_t)j * c2;
                        const float *Pj = psi_b + (size_t)j * site_sz;
                        const float *Fj = phi_b + (size_t)j * site_sz;
                        const uint32_t dj_l = (j == 0u) ? 1u : chi;
                        float acc = 0.0f;
                        memset(Cnxt, 0, c2 * sizeof(float));
                        for (uint32_t s = 0u; s < P; s++) {
                            neon_gemm_nt_f32(dj_l, chi, chi, 1.0f,
                                             Pj + (size_t)s * c2, chi, Ccur,
                                             chi, 0.0f, tmp0, chi);
                            if (j > 0u) {
                                neon_gemm_nt_f32(dj_l, dj_l, chi, 1.0f,
                                                 Fj + (size_t)s * c2, chi, tmp0,
                                                 chi, 1.0f, Cnxt, chi);
                            }
                            for (uint32_t sp = 0u; sp < P; sp++) {
                                const float o = O2[(size_t)sp * P + s];
                                if (o == 0.0f) continue;
                                neon_gemm_nt_f32(dj_l, dj_l, chi, 1.0f,
                                                 Fj + (size_t)sp * c2, chi,
                                                 tmp0, chi, 0.0f, tmp1, chi);
                                float tr = 0.0f;
                                for (uint32_t r = 0u; r < dj_l; r++) {
                                    for (uint32_t c = 0u; c < dj_l; c++) {
                                        tr += El[(size_t)r * chi + c] *
                                              tmp1[(size_t)r * chi + c];
                                    }
                                }
                                acc += o * tr;
                            }
                        }
                        if (!isfinite(acc)) eb |= 1u;
                        corr_out[j] = acc;
                        float *sw = Ccur;
                        Ccur = Cnxt;
                        Cnxt = sw;
                    }
                }
            }
        } else {
            // Fast 2-buffer overlap sweep.
            float *E0 = ptr;
            float *E1 = E0 + c2;
            memset(E0, 0, c2 * sizeof(float));
            E0[0] = 1.0f;
            for (uint32_t i = 0u; i < L; i++) {
                const float *Ps = psi_b + (size_t)i * site_sz;
                const float *Ph = phi_b + (size_t)i * site_sz;
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                memset(E1, 0, c2 * sizeof(float));
                for (uint32_t s = 0u; s < P; s++) {
                    neon_gemm_nn_f32(dl, dr, dl, 1.0f, E0, chi,
                                     Ps + (size_t)s * c2, chi, 0.0f, tmp0, chi);
                    neon_gemm_tn_f32(dr, dr, dl, 1.0f, Ph + (size_t)s * c2, chi,
                                     tmp0, chi, 1.0f, E1, chi);
                }
                float *sw = E0;
                E0 = E1;
                E1 = sw;
            }
            ov_val = E0[0];
            if (!isfinite(ov_val)) eb |= 1u;
        }
        if (ov_out != NULL) *ov_out = ov_val;
    }

    // 1b. MPO expectation <phi | W | psi>.
    float ex_val = 0.0f;
    if (mpo_b != NULL && (ex_out != NULL || var_out != NULL)) {
        float *Env0 = ptr;
        float *Env1 = Env0 + (size_t)dw * c2;
        float *U = Env1 + (size_t)dw * c2; // [dw, P, chi, chi]
        memset(Env0, 0, (size_t)dw * c2 * sizeof(float));
        Env0[0] = 1.0f;
        for (uint32_t i = 0u; i < L; i++) {
            const float *Ps = psi_b + (size_t)i * site_sz;
            const float *Ph = phi_b + (size_t)i * site_sz;
            const float *Wi = mpo_b + (size_t)i * mpo_site_sz;
            const uint32_t dl = (i == 0u) ? 1u : chi;
            const uint32_t dr = (i + 1u == L) ? 1u : chi;
            const uint32_t wl_max = (i == 0u) ? 1u : dw;
            const uint32_t wr_max = (i + 1u == L) ? 1u : dw;
            memset(U, 0, (size_t)wr_max * P * c2 * sizeof(float));
            uint64_t u_nz = 0ull;
            for (uint32_t wl = 0u; wl < wl_max; wl++) {
                const float *Lw = Env0 + (size_t)wl * c2;
                for (uint32_t s = 0u; s < P; s++) {
                    int any_nz = 0;
                    for (uint32_t wr = 0u; wr < wr_max && !any_nz; wr++) {
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            if (Wi[(((size_t)wl * dw + wr) * P + sp) * P + s] !=
                                0.0f) {
                                any_nz = 1;
                                break;
                            }
                        }
                    }
                    if (!any_nz) continue;
                    neon_gemm_nn_f32(dl, dr, dl, 1.0f, Lw, chi,
                                     Ps + (size_t)s * c2, chi, 0.0f, tmp0, chi);
                    for (uint32_t wr = 0u; wr < wr_max; wr++) {
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            const float wv =
                                Wi[(((size_t)wl * dw + wr) * P + sp) * P + s];
                            if (wv == 0.0f) continue;
                            u_nz |= 1ull << (wr * P + sp);
                            float *dst = U + ((size_t)wr * P + sp) * c2;
                            const float32x4_t vw = vdupq_n_f32(wv);
                            for (uint32_t r = 0u; r < dl; r++) {
                                float *drp = dst + (size_t)r * chi;
                                const float *srp = tmp0 + (size_t)r * chi;
                                uint32_t c = 0u;
                                for (; c + 4u <= dr; c += 4u) {
                                    vst1q_f32(drp + c,
                                              vfmaq_f32(vld1q_f32(drp + c), vw,
                                                        vld1q_f32(srp + c)));
                                }
                                for (; c < dr; c++) drp[c] += wv * srp[c];
                            }
                        }
                    }
                }
            }
            memset(Env1, 0, (size_t)wr_max * c2 * sizeof(float));
            for (uint32_t wr = 0u; wr < wr_max; wr++) {
                float *En = Env1 + (size_t)wr * c2;
                for (uint32_t sp = 0u; sp < P; sp++) {
                    if ((u_nz & (1ull << (wr * P + sp))) == 0ull) continue;
                    neon_gemm_tn_f32(dr, dr, dl, 1.0f, Ph + (size_t)sp * c2,
                                     chi, U + ((size_t)wr * P + sp) * c2, chi,
                                     1.0f, En, chi);
                }
            }
            float *sw = Env0;
            Env0 = Env1;
            Env1 = sw;
        }
        ex_val = Env0[0];
        if (!isfinite(ex_val)) eb |= 1u;
        if (ex_out != NULL) *ex_out = ex_val;
    }

    // 1c. Optional Hamiltonian variance <psi | W^2 | psi> / n2 - (<psi|W|psi>/n2)^2.
    if (var_out != NULL && mpo_b != NULL) {
        if (ov_val <= 0.0f) {
            eb |= 2u;
            *var_out = 0.0f;
        } else {
            const size_t dw2 = (size_t)dw * dw;
            float *Env0 = ptr;
            float *Env1 = Env0 + dw2 * c2;
            float *U1 = Env1 + dw2 * c2; // [dw * dw * P * c2]
            float *U2 = U1 + dw2 * P * c2;
            memset(Env0, 0, dw2 * c2 * sizeof(float));
            Env0[0] = 1.0f;
            for (uint32_t i = 0u; i < L; i++) {
                const float *Ps = psi_b + (size_t)i * site_sz;
                const float *Wi = mpo_b + (size_t)i * mpo_site_sz;
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                const uint32_t wl_max = (i == 0u) ? 1u : dw;
                const uint32_t wr_max = (i + 1u == L) ? 1u : dw;
                // Contract lower W on (w2, s) -> U1[w1, w2', sm, dl, dr]
                memset(U1, 0, (size_t)wl_max * wr_max * P * c2 * sizeof(float));
                for (uint32_t w1 = 0u; w1 < wl_max; w1++) {
                    for (uint32_t w2 = 0u; w2 < wl_max; w2++) {
                        const float *Lw = Env0 + ((size_t)w1 * dw + w2) * c2;
                        for (uint32_t s = 0u; s < P; s++) {
                            int any_nz = 0;
                            for (uint32_t w2p = 0u; w2p < wr_max && !any_nz; w2p++) {
                                for (uint32_t sm = 0u; sm < P; sm++) {
                                    if (Wi[(((size_t)w2 * dw + w2p) * P + sm) * P +
                                           s] != 0.0f) {
                                        any_nz = 1;
                                        break;
                                    }
                                }
                            }
                            if (!any_nz) continue;
                            neon_gemm_nn_f32(dl, dr, dl, 1.0f, Lw, chi,
                                             Ps + (size_t)s * c2, chi, 0.0f,
                                             tmp0, chi);
                            for (uint32_t w2p = 0u; w2p < wr_max; w2p++) {
                                for (uint32_t sm = 0u; sm < P; sm++) {
                                    const float wv =
                                        Wi[(((size_t)w2 * dw + w2p) * P + sm) * P +
                                           s];
                                    if (wv == 0.0f) continue;
                                    float *dst =
                                        U1 +
                                        (((size_t)w1 * wr_max + w2p) * P + sm) *
                                            c2;
                                    for (uint32_t r = 0u; r < dl; r++) {
                                        for (uint32_t c = 0u; c < dr; c++) {
                                            dst[(size_t)r * chi + c] +=
                                                wv * tmp0[(size_t)r * chi + c];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Contract upper W on (w1, sm) -> U2[w1', w2', sp, dl, dr]
                memset(U2, 0, (size_t)wr_max * wr_max * P * c2 * sizeof(float));
                for (uint32_t w1 = 0u; w1 < wl_max; w1++) {
                    for (uint32_t w1p = 0u; w1p < wr_max; w1p++) {
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            for (uint32_t sm = 0u; sm < P; sm++) {
                                const float wv =
                                    Wi[(((size_t)w1 * dw + w1p) * P + sp) * P +
                                       sm];
                                if (wv == 0.0f) continue;
                                for (uint32_t w2p = 0u; w2p < wr_max; w2p++) {
                                    const float *src =
                                        U1 +
                                        (((size_t)w1 * wr_max + w2p) * P + sm) *
                                            c2;
                                    float *dst =
                                        U2 +
                                        (((size_t)w1p * wr_max + w2p) * P +
                                         sp) *
                                            c2;
                                    for (uint32_t r = 0u; r < dl; r++) {
                                        for (uint32_t c = 0u; c < dr; c++) {
                                            dst[(size_t)r * chi + c] +=
                                                wv * src[(size_t)r * chi + c];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Contract bra Ps^T
                memset(Env1, 0, dw2 * c2 * sizeof(float));
                for (uint32_t w1p = 0u; w1p < wr_max; w1p++) {
                    for (uint32_t w2p = 0u; w2p < wr_max; w2p++) {
                        float *En = Env1 + ((size_t)w1p * dw + w2p) * c2;
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            neon_gemm_tn_f32(
                                dr, dr, dl, 1.0f, Ps + (size_t)sp * c2, chi,
                                U2 + (((size_t)w1p * wr_max + w2p) * P + sp) *
                                         c2,
                                chi, 1.0f, En, chi);
                        }
                    }
                }
                float *sw = Env0;
                Env0 = Env1;
                Env1 = sw;
            }
            const float h2 = Env0[0];
            const double mean = (double)ex_val / (double)ov_val;
            const double v = (double)h2 / (double)ov_val - mean * mean;
            if (!isfinite(h2) || !isfinite(v)) eb |= 1u;
            *var_out = (float)v;
        }
    }
    return eb;
}

// Complex single-chain expect worker (interleaved {re, im}).
static uint32_t cpu_expect_chain_cpx(
    const bm_tns_expect_desc *d, const float *psi_b, const float *phi_b,
    const float *mpo_b, const float *op1, const float *op2, float *ov_out,
    float *ex_out, float *var_out, float *loc_out, float *corr_out,
    float *work)
{
    const uint32_t L = d->L, P = d->d, chi = d->chi;
    const uint32_t dw = (mpo_b != NULL) ? d->dw : 1u;
    const size_t c2 = (size_t)chi * chi;
    const size_t c2f = 2u * c2;
    const size_t site_sz = (size_t)P * c2f;
    const size_t mpo_site_sz = (size_t)dw * dw * P * P * 2u;
    uint32_t eb = 0u;

    if (!all_finite_f32(psi_b, (size_t)L * site_sz)) eb |= 1u;
    if (phi_b != psi_b && !all_finite_f32(phi_b, (size_t)L * site_sz)) eb |= 1u;
    if (mpo_b != NULL && !all_finite_f32(mpo_b, (size_t)L * mpo_site_sz)) {
        eb |= 1u;
    }
    if (op1 != NULL && !all_finite_f32(op1, (size_t)P * P * 2u)) eb |= 1u;
    if (op2 != NULL && op2 != op1 && !all_finite_f32(op2, (size_t)P * P * 2u)) {
        eb |= 1u;
    }
    if ((eb & 1u) != 0u) return eb;

    float *tmp0 = work;
    float *tmp1 = tmp0 + c2f;
    float *ptr = tmp1 + c2f;

    const int need_ov = (ov_out != NULL) || (var_out != NULL);
    const int need_loc = (loc_out != NULL) || (corr_out != NULL);
    float ov_re = 0.0f, ov_im = 0.0f;

    if (need_ov || need_loc) {
        if (need_loc) {
            float *EL = ptr;
            float *ER = EL + (size_t)(L + 1u) * c2f;
            memset(EL, 0, c2f * sizeof(float));
            EL[0] = 1.0f;
            for (uint32_t i = 0u; i < L; i++) {
                const float *El = EL + (size_t)i * c2f;
                float *En = EL + (size_t)(i + 1u) * c2f;
                const float *Ps = psi_b + (size_t)i * site_sz;
                const float *Ph = phi_b + (size_t)i * site_sz;
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                memset(En, 0, c2f * sizeof(float));
                for (uint32_t s = 0u; s < P; s++) {
                    neon_cgemm_nn_f32(dl, dr, dl, El, chi, Ps + (size_t)s * c2f,
                                      chi, 0.0f, tmp0, chi);
                    neon_cgemm_hn_f32(dr, dr, dl, Ph + (size_t)s * c2f, chi,
                                      tmp0, chi, 1.0f, En, chi);
                }
            }
            ov_re = EL[(size_t)L * c2f];
            ov_im = EL[(size_t)L * c2f + 1u];
            if (!isfinite(ov_re) || !isfinite(ov_im)) eb |= 1u;

            // ER[i][al_b, al_k] = sum_s sum_{ar_b, ar_k} conj(Ph[s, al_b, ar_b]) * Ps[s, al_k, ar_k] * ER[i+1][ar_b, ar_k]
            memset(ER + (size_t)L * c2f, 0, c2f * sizeof(float));
            ER[(size_t)L * c2f] = 1.0f;
            for (int ii = (int)L - 1; ii >= 0; ii--) {
                const uint32_t i = (uint32_t)ii;
                const float *Er = ER + (size_t)(i + 1u) * c2f;
                float *En = ER + (size_t)i * c2f;
                const float *Ps = psi_b + (size_t)i * site_sz;
                const float *Ph = phi_b + (size_t)i * site_sz;
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                memset(En, 0, c2f * sizeof(float));
                for (uint32_t s = 0u; s < P; s++) {
                    const float *ps = Ps + (size_t)s * c2f;
                    const float *ph = Ph + (size_t)s * c2f;
                    // tmp0[ar_b, al_k] = sum_{ar_k} Er[ar_b, ar_k] * ps[al_k, ar_k]
                    for (uint32_t rb = 0u; rb < dr; rb++) {
                        for (uint32_t lk = 0u; lk < dl; lk++) {
                            float sr = 0.0f, si = 0.0f;
                            for (uint32_t rk = 0u; rk < dr; rk++) {
                                const float er = Er[2u * ((size_t)rb * chi + rk)];
                                const float ei =
                                    Er[2u * ((size_t)rb * chi + rk) + 1u];
                                const float pr = ps[2u * ((size_t)lk * chi + rk)];
                                const float pi =
                                    ps[2u * ((size_t)lk * chi + rk) + 1u];
                                sr += er * pr - ei * pi;
                                si += er * pi + ei * pr;
                            }
                            tmp0[2u * ((size_t)rb * chi + lk)] = sr;
                            tmp0[2u * ((size_t)rb * chi + lk) + 1u] = si;
                        }
                    }
                    // En[al_b, al_k] += sum_{ar_b} conj(ph[al_b, ar_b]) * tmp0[ar_b, al_k]
                    for (uint32_t lb = 0u; lb < dl; lb++) {
                        for (uint32_t lk = 0u; lk < dl; lk++) {
                            float sr = 0.0f, si = 0.0f;
                            for (uint32_t rb = 0u; rb < dr; rb++) {
                                const float fr = ph[2u * ((size_t)lb * chi + rb)];
                                const float fi =
                                    -ph[2u * ((size_t)lb * chi + rb) + 1u];
                                const float tr =
                                    tmp0[2u * ((size_t)rb * chi + lk)];
                                const float ti =
                                    tmp0[2u * ((size_t)rb * chi + lk) + 1u];
                                sr += fr * tr - fi * ti;
                                si += fr * ti + fi * tr;
                            }
                            En[2u * ((size_t)lb * chi + lk)] += sr;
                            En[2u * ((size_t)lb * chi + lk) + 1u] += si;
                        }
                    }
                }
            }

            if (loc_out != NULL) {
                for (uint32_t i = 0u; i < L; i++) {
                    const float *El = EL + (size_t)i * c2f;
                    const float *Er = ER + (size_t)(i + 1u) * c2f;
                    const float *Ps = psi_b + (size_t)i * site_sz;
                    const float *Ph = phi_b + (size_t)i * site_sz;
                    const uint32_t dl = (i == 0u) ? 1u : chi;
                    const uint32_t dr = (i + 1u == L) ? 1u : chi;
                    float ar = 0.0f, ai = 0.0f;
                    for (uint32_t s = 0u; s < P; s++) {
                        neon_cgemm_nn_f32(dl, dr, dl, El, chi,
                                          Ps + (size_t)s * c2f, chi, 0.0f, tmp0,
                                          chi);
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            const float or0 = op1[2u * ((size_t)sp * P + s)];
                            const float oi0 =
                                op1[2u * ((size_t)sp * P + s) + 1u];
                            if (or0 == 0.0f && oi0 == 0.0f) continue;
                            neon_cgemm_hn_f32(dr, dr, dl, Ph + (size_t)sp * c2f,
                                              chi, tmp0, chi, 0.0f, tmp1, chi);
                            float tr = 0.0f, ti = 0.0f;
                            for (uint32_t r = 0u; r < dr; r++) {
                                for (uint32_t c = 0u; c < dr; c++) {
                                    const float ur =
                                        tmp1[2u * ((size_t)r * chi + c)];
                                    const float ui =
                                        tmp1[2u * ((size_t)r * chi + c) + 1u];
                                    const float er =
                                        Er[2u * ((size_t)r * chi + c)];
                                    const float ei =
                                        Er[2u * ((size_t)r * chi + c) + 1u];
                                    tr += ur * er - ui * ei;
                                    ti += ur * ei + ui * er;
                                }
                            }
                            ar += or0 * tr - oi0 * ti;
                            ai += or0 * ti + oi0 * tr;
                        }
                    }
                    if (!isfinite(ar) || !isfinite(ai)) eb |= 1u;
                    loc_out[2u * i] = ar;
                    loc_out[2u * i + 1u] = ai;
                }
            }

            if (corr_out != NULL) {
                const uint32_t i0 = d->corr_site_i;
                const float *O2 = (op2 != NULL) ? op2 : op1;
                float *Ccur = ER + (size_t)(L + 1u) * c2f;
                float *Cnxt = Ccur + c2f;

                // j == i0
                {
                    const float *El = EL + (size_t)i0 * c2f;
                    const float *Er = ER + (size_t)(i0 + 1u) * c2f;
                    const float *Ps = psi_b + (size_t)i0 * site_sz;
                    const float *Ph = phi_b + (size_t)i0 * site_sz;
                    const uint32_t dl = (i0 == 0u) ? 1u : chi;
                    const uint32_t dr = (i0 + 1u == L) ? 1u : chi;
                    float ar = 0.0f, ai = 0.0f;
                    for (uint32_t s = 0u; s < P; s++) {
                        neon_cgemm_nn_f32(dl, dr, dl, El, chi,
                                          Ps + (size_t)s * c2f, chi, 0.0f, tmp0,
                                          chi);
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            float o12r = 0.0f, o12i = 0.0f;
                            for (uint32_t sm = 0u; sm < P; sm++) {
                                const float a0 = op1[2u * ((size_t)sp * P + sm)];
                                const float a1 =
                                    op1[2u * ((size_t)sp * P + sm) + 1u];
                                const float b0 = O2[2u * ((size_t)sm * P + s)];
                                const float b1 =
                                    O2[2u * ((size_t)sm * P + s) + 1u];
                                o12r += a0 * b0 - a1 * b1;
                                o12i += a0 * b1 + a1 * b0;
                            }
                            if (o12r == 0.0f && o12i == 0.0f) continue;
                            neon_cgemm_hn_f32(dr, dr, dl, Ph + (size_t)sp * c2f,
                                              chi, tmp0, chi, 0.0f, tmp1, chi);
                            float tr = 0.0f, ti = 0.0f;
                            for (uint32_t r = 0u; r < dr; r++) {
                                for (uint32_t c = 0u; c < dr; c++) {
                                    const float ur =
                                        tmp1[2u * ((size_t)r * chi + c)];
                                    const float ui =
                                        tmp1[2u * ((size_t)r * chi + c) + 1u];
                                    const float er =
                                        Er[2u * ((size_t)r * chi + c)];
                                    const float ei =
                                        Er[2u * ((size_t)r * chi + c) + 1u];
                                    tr += ur * er - ui * ei;
                                    ti += ur * ei + ui * er;
                                }
                            }
                            ar += o12r * tr - o12i * ti;
                            ai += o12r * ti + o12i * tr;
                        }
                    }
                    if (!isfinite(ar) || !isfinite(ai)) eb |= 1u;
                    corr_out[2u * i0] = ar;
                    corr_out[2u * i0 + 1u] = ai;
                }

                // j > i0
                if (i0 + 1u < L) {
                    const float *El = EL + (size_t)i0 * c2f;
                    const float *Ps = psi_b + (size_t)i0 * site_sz;
                    const float *Ph = phi_b + (size_t)i0 * site_sz;
                    const uint32_t dl = (i0 == 0u) ? 1u : chi;
                    memset(Ccur, 0, c2f * sizeof(float));
                    for (uint32_t s = 0u; s < P; s++) {
                        neon_cgemm_nn_f32(dl, chi, dl, El, chi,
                                          Ps + (size_t)s * c2f, chi, 0.0f, tmp0,
                                          chi);
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            const float or0 = op1[2u * ((size_t)sp * P + s)];
                            const float oi0 =
                                op1[2u * ((size_t)sp * P + s) + 1u];
                            if (or0 == 0.0f && oi0 == 0.0f) continue;
                            neon_cgemm_hn_f32(chi, chi, dl, Ph + (size_t)sp * c2f,
                                              chi, tmp0, chi, 0.0f, tmp1, chi);
                            for (size_t idx = 0u; idx < c2; idx++) {
                                const float ur = tmp1[2u * idx];
                                const float ui = tmp1[2u * idx + 1u];
                                Ccur[2u * idx] += or0 * ur - oi0 * ui;
                                Ccur[2u * idx + 1u] += or0 * ui + oi0 * ur;
                            }
                        }
                    }
                    for (uint32_t j = i0 + 1u; j < L; j++) {
                        const float *Er = ER + (size_t)(j + 1u) * c2f;
                        const float *Pj = psi_b + (size_t)j * site_sz;
                        const float *Fj = phi_b + (size_t)j * site_sz;
                        const uint32_t dj_r = (j + 1u == L) ? 1u : chi;
                        float ar = 0.0f, ai = 0.0f;
                        memset(Cnxt, 0, c2f * sizeof(float));
                        for (uint32_t s = 0u; s < P; s++) {
                            neon_cgemm_nn_f32(chi, dj_r, chi, Ccur, chi,
                                              Pj + (size_t)s * c2f, chi, 0.0f,
                                              tmp0, chi);
                            if (j + 1u < L) {
                                neon_cgemm_hn_f32(dj_r, dj_r, chi,
                                                  Fj + (size_t)s * c2f, chi,
                                                  tmp0, chi, 1.0f, Cnxt, chi);
                            }
                            for (uint32_t sp = 0u; sp < P; sp++) {
                                const float or0 = O2[2u * ((size_t)sp * P + s)];
                                const float oi0 =
                                    O2[2u * ((size_t)sp * P + s) + 1u];
                                if (or0 == 0.0f && oi0 == 0.0f) continue;
                                neon_cgemm_hn_f32(dj_r, dj_r, chi,
                                                  Fj + (size_t)sp * c2f, chi,
                                                  tmp0, chi, 0.0f, tmp1, chi);
                                float tr = 0.0f, ti = 0.0f;
                                for (uint32_t r = 0u; r < dj_r; r++) {
                                    for (uint32_t c = 0u; c < dj_r; c++) {
                                        const float ur =
                                            tmp1[2u * ((size_t)r * chi + c)];
                                        const float ui =
                                            tmp1[2u * ((size_t)r * chi + c) + 1u];
                                        const float er =
                                            Er[2u * ((size_t)r * chi + c)];
                                        const float ei =
                                            Er[2u * ((size_t)r * chi + c) + 1u];
                                        tr += ur * er - ui * ei;
                                        ti += ur * ei + ui * er;
                                    }
                                }
                                ar += or0 * tr - oi0 * ti;
                                ai += or0 * ti + oi0 * tr;
                            }
                        }
                        if (!isfinite(ar) || !isfinite(ai)) eb |= 1u;
                        corr_out[2u * j] = ar;
                        corr_out[2u * j + 1u] = ai;
                        float *sw = Ccur;
                        Ccur = Cnxt;
                        Cnxt = sw;
                    }
                }

                // j < i0: sweep from site j up to i0 using EL[j] directly for simplicity & exactness.
                for (uint32_t j = 0u; j < i0; j++) {
                    const float *El = EL + (size_t)j * c2f;
                    const float *Pj = psi_b + (size_t)j * site_sz;
                    const float *Fj = phi_b + (size_t)j * site_sz;
                    const uint32_t dj_l = (j == 0u) ? 1u : chi;
                    memset(Ccur, 0, c2f * sizeof(float));
                    for (uint32_t s = 0u; s < P; s++) {
                        neon_cgemm_nn_f32(dj_l, chi, dj_l, El, chi,
                                          Pj + (size_t)s * c2f, chi, 0.0f, tmp0,
                                          chi);
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            const float or0 = O2[2u * ((size_t)sp * P + s)];
                            const float oi0 =
                                O2[2u * ((size_t)sp * P + s) + 1u];
                            if (or0 == 0.0f && oi0 == 0.0f) continue;
                            neon_cgemm_hn_f32(chi, chi, dj_l,
                                              Fj + (size_t)sp * c2f, chi, tmp0,
                                              chi, 0.0f, tmp1, chi);
                            for (size_t idx = 0u; idx < c2; idx++) {
                                const float ur = tmp1[2u * idx];
                                const float ui = tmp1[2u * idx + 1u];
                                Ccur[2u * idx] += or0 * ur - oi0 * ui;
                                Ccur[2u * idx + 1u] += or0 * ui + oi0 * ur;
                            }
                        }
                    }
                    for (uint32_t k = j + 1u; k < i0; k++) {
                        const float *Pk = psi_b + (size_t)k * site_sz;
                        const float *Fk = phi_b + (size_t)k * site_sz;
                        memset(Cnxt, 0, c2f * sizeof(float));
                        for (uint32_t s = 0u; s < P; s++) {
                            neon_cgemm_nn_f32(chi, chi, chi, Ccur, chi,
                                              Pk + (size_t)s * c2f, chi, 0.0f,
                                              tmp0, chi);
                            neon_cgemm_hn_f32(chi, chi, chi,
                                              Fk + (size_t)s * c2f, chi, tmp0,
                                              chi, 1.0f, Cnxt, chi);
                        }
                        float *sw = Ccur;
                        Ccur = Cnxt;
                        Cnxt = sw;
                    }
                    const float *Er = ER + (size_t)(i0 + 1u) * c2f;
                    const float *Pi0 = psi_b + (size_t)i0 * site_sz;
                    const float *Fi0 = phi_b + (size_t)i0 * site_sz;
                    const uint32_t di_r = (i0 + 1u == L) ? 1u : chi;
                    float ar = 0.0f, ai = 0.0f;
                    for (uint32_t s = 0u; s < P; s++) {
                        neon_cgemm_nn_f32(chi, di_r, chi, Ccur, chi,
                                          Pi0 + (size_t)s * c2f, chi, 0.0f,
                                          tmp0, chi);
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            const float or0 = op1[2u * ((size_t)sp * P + s)];
                            const float oi0 =
                                op1[2u * ((size_t)sp * P + s) + 1u];
                            if (or0 == 0.0f && oi0 == 0.0f) continue;
                            neon_cgemm_hn_f32(di_r, di_r, chi,
                                              Fi0 + (size_t)sp * c2f, chi, tmp0,
                                              chi, 0.0f, tmp1, chi);
                            float tr = 0.0f, ti = 0.0f;
                            for (uint32_t r = 0u; r < di_r; r++) {
                                for (uint32_t c = 0u; c < di_r; c++) {
                                    const float ur =
                                        tmp1[2u * ((size_t)r * chi + c)];
                                    const float ui =
                                        tmp1[2u * ((size_t)r * chi + c) + 1u];
                                    const float er =
                                        Er[2u * ((size_t)r * chi + c)];
                                    const float ei =
                                        Er[2u * ((size_t)r * chi + c) + 1u];
                                    tr += ur * er - ui * ei;
                                    ti += ur * ei + ui * er;
                                }
                            }
                            ar += or0 * tr - oi0 * ti;
                            ai += or0 * ti + oi0 * tr;
                        }
                    }
                    if (!isfinite(ar) || !isfinite(ai)) eb |= 1u;
                    corr_out[2u * j] = ar;
                    corr_out[2u * j + 1u] = ai;
                }
            }
        } else {
            float *E0 = ptr;
            float *E1 = E0 + c2f;
            memset(E0, 0, c2f * sizeof(float));
            E0[0] = 1.0f;
            for (uint32_t i = 0u; i < L; i++) {
                const float *Ps = psi_b + (size_t)i * site_sz;
                const float *Ph = phi_b + (size_t)i * site_sz;
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                memset(E1, 0, c2f * sizeof(float));
                for (uint32_t s = 0u; s < P; s++) {
                    neon_cgemm_nn_f32(dl, dr, dl, E0, chi, Ps + (size_t)s * c2f,
                                      chi, 0.0f, tmp0, chi);
                    neon_cgemm_hn_f32(dr, dr, dl, Ph + (size_t)s * c2f, chi,
                                      tmp0, chi, 1.0f, E1, chi);
                }
                float *sw = E0;
                E0 = E1;
                E1 = sw;
            }
            ov_re = E0[0];
            ov_im = E0[1];
            if (!isfinite(ov_re) || !isfinite(ov_im)) eb |= 1u;
        }
        if (ov_out != NULL) {
            ov_out[0] = ov_re;
            ov_out[1] = ov_im;
        }
    }

    float ex_re = 0.0f, ex_im = 0.0f;
    if (mpo_b != NULL && (ex_out != NULL || var_out != NULL)) {
        float *Env0 = ptr;
        float *Env1 = Env0 + (size_t)dw * c2f;
        float *U = Env1 + (size_t)dw * c2f;
        memset(Env0, 0, (size_t)dw * c2f * sizeof(float));
        Env0[0] = 1.0f;
        for (uint32_t i = 0u; i < L; i++) {
            const float *Ps = psi_b + (size_t)i * site_sz;
            const float *Ph = phi_b + (size_t)i * site_sz;
            const float *Wi = mpo_b + (size_t)i * mpo_site_sz;
            const uint32_t dl = (i == 0u) ? 1u : chi;
            const uint32_t dr = (i + 1u == L) ? 1u : chi;
            const uint32_t wl_max = (i == 0u) ? 1u : dw;
            const uint32_t wr_max = (i + 1u == L) ? 1u : dw;
            memset(U, 0, (size_t)wr_max * P * c2f * sizeof(float));
            for (uint32_t wl = 0u; wl < wl_max; wl++) {
                const float *Lw = Env0 + (size_t)wl * c2f;
                for (uint32_t s = 0u; s < P; s++) {
                    int any_nz = 0;
                    for (uint32_t wr = 0u; wr < wr_max && !any_nz; wr++) {
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            const size_t wi =
                                2u * ((((size_t)wl * dw + wr) * P + sp) * P + s);
                            if (Wi[wi] != 0.0f || Wi[wi + 1u] != 0.0f) {
                                any_nz = 1;
                                break;
                            }
                        }
                    }
                    if (!any_nz) continue;
                    neon_cgemm_nn_f32(dl, dr, dl, Lw, chi, Ps + (size_t)s * c2f,
                                      chi, 0.0f, tmp0, chi);
                    for (uint32_t wr = 0u; wr < wr_max; wr++) {
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            const size_t wi =
                                2u * ((((size_t)wl * dw + wr) * P + sp) * P + s);
                            const float wrv = Wi[wi], wiv = Wi[wi + 1u];
                            if (wrv == 0.0f && wiv == 0.0f) continue;
                            float *dst = U + ((size_t)wr * P + sp) * c2f;
                            for (uint32_t r = 0u; r < dl; r++) {
                                for (uint32_t c = 0u; c < dr; c++) {
                                    const size_t idx = 2u * ((size_t)r * chi + c);
                                    const float tr = tmp0[idx];
                                    const float ti = tmp0[idx + 1u];
                                    dst[idx] += wrv * tr - wiv * ti;
                                    dst[idx + 1u] += wrv * ti + wiv * tr;
                                }
                            }
                        }
                    }
                }
            }
            memset(Env1, 0, (size_t)wr_max * c2f * sizeof(float));
            for (uint32_t wr = 0u; wr < wr_max; wr++) {
                float *En = Env1 + (size_t)wr * c2f;
                for (uint32_t sp = 0u; sp < P; sp++) {
                    neon_cgemm_hn_f32(dr, dr, dl, Ph + (size_t)sp * c2f, chi,
                                      U + ((size_t)wr * P + sp) * c2f, chi,
                                      1.0f, En, chi);
                }
            }
            float *sw = Env0;
            Env0 = Env1;
            Env1 = sw;
        }
        ex_re = Env0[0];
        ex_im = Env0[1];
        if (!isfinite(ex_re) || !isfinite(ex_im)) eb |= 1u;
        if (ex_out != NULL) {
            ex_out[0] = ex_re;
            ex_out[1] = ex_im;
        }
    }

    if (var_out != NULL && mpo_b != NULL) {
        if (ov_re <= 0.0f) {
            eb |= 2u;
            *var_out = 0.0f;
        } else {
            const size_t dw2 = (size_t)dw * dw;
            float *Env0 = ptr;
            float *Env1 = Env0 + dw2 * c2f;
            float *U1 = Env1 + dw2 * c2f;
            float *U2 = U1 + dw2 * P * c2f;
            memset(Env0, 0, dw2 * c2f * sizeof(float));
            Env0[0] = 1.0f;
            for (uint32_t i = 0u; i < L; i++) {
                const float *Ps = psi_b + (size_t)i * site_sz;
                const float *Wi = mpo_b + (size_t)i * mpo_site_sz;
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                const uint32_t wl_max = (i == 0u) ? 1u : dw;
                const uint32_t wr_max = (i + 1u == L) ? 1u : dw;
                memset(U1, 0, (size_t)wl_max * wr_max * P * c2f * sizeof(float));
                for (uint32_t w1 = 0u; w1 < wl_max; w1++) {
                    for (uint32_t w2 = 0u; w2 < wl_max; w2++) {
                        const float *Lw = Env0 + ((size_t)w1 * dw + w2) * c2f;
                        for (uint32_t s = 0u; s < P; s++) {
                            int any_nz = 0;
                            for (uint32_t w2p = 0u; w2p < wr_max && !any_nz; w2p++) {
                                for (uint32_t sm = 0u; sm < P; sm++) {
                                    const size_t wi =
                                        2u *
                                        ((((size_t)w2 * dw + w2p) * P + sm) * P +
                                         s);
                                    if (Wi[wi] != 0.0f || Wi[wi + 1u] != 0.0f) {
                                        any_nz = 1;
                                        break;
                                    }
                                }
                            }
                            if (!any_nz) continue;
                            neon_cgemm_nn_f32(dl, dr, dl, Lw, chi,
                                              Ps + (size_t)s * c2f, chi, 0.0f,
                                              tmp0, chi);
                            for (uint32_t w2p = 0u; w2p < wr_max; w2p++) {
                                for (uint32_t sm = 0u; sm < P; sm++) {
                                    const size_t wi =
                                        2u *
                                        ((((size_t)w2 * dw + w2p) * P + sm) * P +
                                         s);
                                    const float wrv = Wi[wi], wiv = Wi[wi + 1u];
                                    if (wrv == 0.0f && wiv == 0.0f) continue;
                                    float *dst =
                                        U1 +
                                        (((size_t)w1 * wr_max + w2p) * P + sm) *
                                            c2f;
                                    for (uint32_t r = 0u; r < dl; r++) {
                                        for (uint32_t c = 0u; c < dr; c++) {
                                            const size_t idx =
                                                2u * ((size_t)r * chi + c);
                                            const float tr = tmp0[idx];
                                            const float ti = tmp0[idx + 1u];
                                            dst[idx] += wrv * tr - wiv * ti;
                                            dst[idx + 1u] += wrv * ti + wiv * tr;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                memset(U2, 0, (size_t)wr_max * wr_max * P * c2f * sizeof(float));
                for (uint32_t w1 = 0u; w1 < wl_max; w1++) {
                    for (uint32_t w1p = 0u; w1p < wr_max; w1p++) {
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            for (uint32_t sm = 0u; sm < P; sm++) {
                                const size_t wi =
                                    2u *
                                    ((((size_t)w1 * dw + w1p) * P + sp) * P +
                                     sm);
                                const float wrv = Wi[wi], wiv = Wi[wi + 1u];
                                if (wrv == 0.0f && wiv == 0.0f) continue;
                                for (uint32_t w2p = 0u; w2p < wr_max; w2p++) {
                                    const float *src =
                                        U1 +
                                        (((size_t)w1 * wr_max + w2p) * P + sm) *
                                            c2f;
                                    float *dst =
                                        U2 +
                                        (((size_t)w1p * wr_max + w2p) * P +
                                         sp) *
                                            c2f;
                                    for (uint32_t r = 0u; r < dl; r++) {
                                        for (uint32_t c = 0u; c < dr; c++) {
                                            const size_t idx =
                                                2u * ((size_t)r * chi + c);
                                            const float tr = src[idx];
                                            const float ti = src[idx + 1u];
                                            dst[idx] += wrv * tr - wiv * ti;
                                            dst[idx + 1u] += wrv * ti + wiv * tr;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                memset(Env1, 0, dw2 * c2f * sizeof(float));
                for (uint32_t w1p = 0u; w1p < wr_max; w1p++) {
                    for (uint32_t w2p = 0u; w2p < wr_max; w2p++) {
                        float *En = Env1 + ((size_t)w1p * dw + w2p) * c2f;
                        for (uint32_t sp = 0u; sp < P; sp++) {
                            neon_cgemm_hn_f32(
                                dr, dr, dl, Ps + (size_t)sp * c2f, chi,
                                U2 + (((size_t)w1p * wr_max + w2p) * P + sp) *
                                         c2f,
                                chi, 1.0f, En, chi);
                        }
                    }
                }
                float *sw = Env0;
                Env0 = Env1;
                Env1 = sw;
            }
            const float h2r = Env0[0];
            const double mr = (double)ex_re / (double)ov_re;
            const double mi = (double)ex_im / (double)ov_re;
            const double v = (double)h2r / (double)ov_re - (mr * mr + mi * mi);
            if (!isfinite(h2r) || !isfinite(v)) eb |= 1u;
            *var_out = (float)v;
        }
    }
    return eb;
}

typedef struct expect_job {
    const bm_tns_expect_desc *d;
    const float *psi, *phi, *mpo, *op1, *op2;
    float *ov, *ex, *var, *loc, *corr;
    uint32_t b0, b1, nt;
    float *scratch;
    size_t per_thread_floats;
    _Atomic uint32_t err;
} expect_job;

static void expect_worker(void *ctx, uint32_t tid)
{
    expect_job *J = (expect_job *)ctx;
    const bm_tns_expect_desc *d = J->d;
    const int cpx = (d->flags & BM_TNS_FLAG_COMPLEX) != 0u;
    const int mpo_batched = (d->flags & BM_TNS_FLAG_MPO_BATCHED) != 0u;
    const size_t el = cpx ? 2u : 1u;
    const size_t chain_sz = (size_t)d->L * d->d * d->chi * d->chi * el;
    const size_t mpo_sz =
        (J->mpo != NULL) ? (size_t)d->L * d->dw * d->dw * d->d * d->d * el : 0u;
    float *work = J->scratch + (size_t)tid * J->per_thread_floats;
    const uint32_t n = J->b1 - J->b0;
    const uint32_t lo = J->b0 + (uint32_t)(((uint64_t)n * tid) / J->nt);
    const uint32_t hi = J->b0 + (uint32_t)(((uint64_t)n * (tid + 1u)) / J->nt);
    uint32_t eb = 0u;
    for (uint32_t b = lo; b < hi; b++) {
        const float *ps = J->psi + (size_t)b * chain_sz;
        const float *ph = (J->phi != NULL) ? (J->phi + (size_t)b * chain_sz) : ps;
        const float *mp =
            (J->mpo != NULL) ? (mpo_batched ? J->mpo + (size_t)b * mpo_sz : J->mpo)
                             : NULL;
        float *ov = J->ov ? J->ov + (size_t)(b - J->b0) * el : NULL;
        float *ex = J->ex ? J->ex + (size_t)(b - J->b0) * el : NULL;
        float *va = J->var ? J->var + (size_t)(b - J->b0) : NULL;
        float *lc = J->loc ? J->loc + (size_t)(b - J->b0) * d->L * el : NULL;
        float *cr = J->corr ? J->corr + (size_t)(b - J->b0) * d->L * el : NULL;
        eb |= cpx ? cpu_expect_chain_cpx(d, ps, ph, mp, J->op1, J->op2, ov, ex,
                                         va, lc, cr, work)
                  : cpu_expect_chain_real(d, ps, ph, mp, J->op1, J->op2, ov, ex,
                                          va, lc, cr, work);
    }
    if (eb != 0u) atomic_fetch_or_explicit(&J->err, eb, memory_order_relaxed);
}

__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_expect_range(const bm_tns_expect_desc *d, const float *psi,
                        const float *phi, const float *mpo, const float *op1,
                        const float *op2, float *ov, float *ex, float *var,
                        float *loc, float *corr, uint32_t b0, uint32_t b1,
                        uint32_t req_threads)
{
    if (b0 >= b1) return BM_OK;
    const int cpx = (d->flags & BM_TNS_FLAG_COMPLEX) != 0u;
    const size_t el = cpx ? 2u : 1u;
    const size_t c2 = (size_t)d->chi * d->chi;
    const size_t dw = (mpo != NULL) ? (size_t)d->dw : 1u;
    size_t per_t = 2u * c2;
    size_t branch = 2u * c2;
    if (loc != NULL || corr != NULL) {
        const size_t need = (2u * ((size_t)d->L + 1u) + 2u) * c2;
        if (need > branch) branch = need;
    }
    if (mpo != NULL && (ex != NULL || var != NULL)) {
        const size_t need = (2u * dw + dw * d->d) * c2;
        if (need > branch) branch = need;
    }
    if (var != NULL && mpo != NULL) {
        const size_t need = (2u * dw * dw + 2u * dw * dw * d->d) * c2;
        if (need > branch) branch = need;
    }
    per_t = (per_t + branch) * el;
    const uint32_t nt = resolve_threads(req_threads, b1 - b0, 1u);
    int slot = -1;
    float *sc = (float *)tns_scratch_get((size_t)nt * per_t * sizeof(float), &slot);
    if (sc == NULL) return BM_ERR_MEMORY;
    expect_job job = {.d = d,
                      .psi = psi,
                      .phi = phi,
                      .mpo = mpo,
                      .op1 = op1,
                      .op2 = op2,
                      .ov = ov,
                      .ex = ex,
                      .var = var,
                      .loc = loc,
                      .corr = corr,
                      .b0 = b0,
                      .b1 = b1,
                      .nt = nt,
                      .scratch = sc,
                      .per_thread_floats = per_t,
                      .err = 0u};
    if (nt <= 1u) {
        expect_worker(&job, 0u);
    } else {
        bm_sme_pool_run(expect_worker, &job, nt);
    }
    tns_scratch_put(sc, slot);
    return err_bits_to_status(atomic_load_explicit(&job.err, memory_order_relaxed));
}

bm_status bm_cpu_tns_expect_f32(const bm_tns_expect_desc *desc,
                                const float *psi, const float *phi,
                                const float *mpo, const float *op1,
                                const float *op2, float *overlap_out,
                                float *expect_out, float *var_out,
                                float *local_out, float *corr_out,
                                const bm_tns_params *params, bm_tns_info *info)
{
    if (bm_tns_expect_desc_check(desc) != BM_OK ||
        bm_tns_params_check(params) != BM_OK) {
        return BM_ERR_ARG;
    }
    if (psi == NULL) return BM_ERR_ARG;
    if (overlap_out == NULL && expect_out == NULL && var_out == NULL &&
        local_out == NULL && corr_out == NULL) {
        return BM_ERR_ARG;
    }
    if ((expect_out != NULL || var_out != NULL) &&
        (mpo == NULL || desc->dw == 0u)) {
        return BM_ERR_ARG;
    }
    if (var_out != NULL && phi != NULL) return BM_ERR_ARG;
    if ((local_out != NULL || corr_out != NULL) && op1 == NULL) {
        return BM_ERR_ARG;
    }
    const int cpx = (desc->flags & BM_TNS_FLAG_COMPLEX) != 0u;
    const size_t el_b = cpx ? 8u : 4u;
    const size_t mps_b =
        (size_t)desc->batch * desc->L * desc->d * desc->chi * desc->chi * el_b;
    const size_t mpo_b =
        (mpo != NULL)
            ? ((desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u) *
                  desc->L * desc->dw * desc->dw * desc->d * desc->d * el_b
            : 0u;
    const size_t op_b = (size_t)desc->d * desc->d * el_b;
    const ptr_range ins[5] = {{psi, mps_b},
                              {phi, phi ? mps_b : 0u},
                              {mpo, mpo_b},
                              {op1, op1 ? op_b : 0u},
                              {op2, op2 ? op_b : 0u}};
    const ptr_range outs[5] = {
        {overlap_out, overlap_out ? (size_t)desc->batch * el_b : 0u},
        {expect_out, expect_out ? (size_t)desc->batch * el_b : 0u},
        {var_out, var_out ? (size_t)desc->batch * 4u : 0u},
        {local_out, local_out ? (size_t)desc->batch * desc->L * el_b : 0u},
        {corr_out, corr_out ? (size_t)desc->batch * desc->L * el_b : 0u}};
    if (check_ptr_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    const uint32_t req = params ? params->threads : 0u;
    bm_status st = bm_tns_cpu_expect_range(
        desc, psi, phi, mpo, op1, op2, overlap_out, expect_out, var_out,
        local_out, corr_out, 0u, desc->batch, req);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->batch;
        const float *prim = expect_out ? expect_out
                            : overlap_out ? overlap_out
                            : local_out ? local_out
                            : corr_out ? corr_out
                                       : var_out;
        const size_t pcnt =
            (prim == expect_out || prim == overlap_out || prim == var_out)
                ? (size_t)desc->batch
                : (size_t)desc->batch * desc->L;
        const int pcpx = (prim == var_out) ? 0 : cpx;
        st = bm_tns_stats_f32(prim, pcnt, pcpx, &info->output_rms,
                              &info->output_peak);
        if (st != BM_OK) return st;
        if (expect_out != NULL) {
            double s = 0.0;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                s += (double)expect_out[cpx ? 2u * b : b];
            }
            info->aux_value = s / (double)desc->batch;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation 2: Batched MPS Canonicalization & Optimal TT-SVD Truncation
// ---------------------------------------------------------------------------

// Packs site i [d, chi, chi] (active dl x dr) into matrix M[(d*dl), dr] (left)
// or M^T[(d*dr), dl] (right), runs QR/SVD, writes back.
static uint32_t cpu_canon_chain(const bm_tns_canon_desc *desc,
                                const float *psi_in_b, float *psi_out_b,
                                float *ent_b, float *disc_b, float *norm_b,
                                float *work)
{
    const uint32_t L = desc->L, P = desc->d;
    const uint32_t ci = desc->chi_in, co = desc->chi_out;
    const int right_c = (desc->flags & BM_TNS_FLAG_RIGHT_CANON) != 0u;
    const int norm_f = (desc->flags & BM_TNS_FLAG_NORMALIZE) != 0u;
    const size_t ci2 = (size_t)ci * ci;
    const size_t co2 = (size_t)co * co;
    const size_t site_in = (size_t)P * ci2;
    const size_t site_out = (size_t)P * co2;

    if (!all_finite_f32(psi_in_b, (size_t)L * site_in)) return 1u;

    // Workspace layout (all inside per-thread scratch):
    //   cur[L * site_in], M[(P*ci)*ci], R[ci*ci], U[(P*ci)*ci], Vt[ci*ci],
    //   S[ci], tmp[P*ci*ci], svd_work[(P*ci)*ci + 5*P*ci]
    const size_t max_m = (size_t)P * ci;
    float *cur = work;
    float *M = cur + (size_t)L * site_in;
    float *R = M + max_m * ci;
    float *U = R + ci2;
    float *Vt = U + max_m * ci;
    float *S = Vt + ci2;
    float *tmp = S + ci;
    float *svd_w = tmp + max_m * ci;

    memcpy(cur, psi_in_b, (size_t)L * site_in * sizeof(float));
    memset(psi_out_b, 0, (size_t)L * site_out * sizeof(float));

    uint32_t r_dim[BM_TNS_MAX_L + 1u];
    r_dim[0] = 1u;
    for (uint32_t i = 1u; i < L; i++) r_dim[i] = ci;
    r_dim[L] = 1u;

    double disc_total = 0.0;
    float final_norm = 0.0f;
    uint32_t eb = 0u;

    if (!right_c) {
        // Default: Sweep 1 Right-to-Left QR (exact shrinking at boundaries),
        // Sweep 2 Left-to-Right TT-SVD -> left-canonical.
        for (uint32_t step = 0u; step + 1u < L; step++) {
            const uint32_t i = L - 1u - step;
            const uint32_t dl = r_dim[i];
            const uint32_t dr = r_dim[i + 1u];
            const uint32_t rows = P * dr; // M^T is (P*dr) x dl
            const uint32_t cols = dl;
            float *Ai = cur + (size_t)i * site_in;
            const uint32_t dl_prev = r_dim[i - 1u];
            float *Ap = cur + (size_t)(i - 1u) * site_in;
            if (rows >= cols) {
                for (uint32_t s = 0u; s < P; s++) {
                    for (uint32_t a = 0u; a < dl; a++) {
                        for (uint32_t b = 0u; b < dr; b++) {
                            M[(size_t)(s * dr + b) * cols + a] =
                                Ai[(size_t)s * ci2 + (size_t)a * ci + b];
                        }
                    }
                }
                if (!householder_qr_f32(rows, cols, M, R, svd_w, svd_w + cols)) {
                    return 1u;
                }
                memset(Ai, 0, site_in * sizeof(float));
                for (uint32_t s = 0u; s < P; s++) {
                    for (uint32_t a = 0u; a < cols; a++) {
                        for (uint32_t b = 0u; b < dr; b++) {
                            Ai[(size_t)s * ci2 + (size_t)a * ci + b] =
                                M[(size_t)(s * dr + b) * cols + a];
                        }
                    }
                }
                for (uint32_t s = 0u; s < P; s++) {
                    neon_gemm_nt_f32(dl_prev, cols, cols, 1.0f,
                                     Ap + (size_t)s * ci2, ci, R, cols, 0.0f,
                                     tmp, ci);
                    memset(Ap + (size_t)s * ci2, 0, ci2 * sizeof(float));
                    for (uint32_t a = 0u; a < dl_prev; a++) {
                        memcpy(Ap + (size_t)s * ci2 + (size_t)a * ci,
                               tmp + (size_t)a * ci, (size_t)cols * sizeof(float));
                    }
                }
            } else {
                // Exact boundary rank reduction: A_i[dl, rows] = A_i * I_rows.
                for (uint32_t a = 0u; a < dl; a++) {
                    for (uint32_t s = 0u; s < P; s++) {
                        for (uint32_t b = 0u; b < dr; b++) {
                            M[(size_t)a * rows + (size_t)(s * dr + b)] =
                                Ai[(size_t)s * ci2 + (size_t)a * ci + b];
                        }
                    }
                }
                memset(Ai, 0, site_in * sizeof(float));
                for (uint32_t s = 0u; s < P; s++) {
                    for (uint32_t b = 0u; b < dr; b++) {
                        const uint32_t k = s * dr + b;
                        Ai[(size_t)s * ci2 + (size_t)k * ci + b] = 1.0f;
                    }
                }
                for (uint32_t s = 0u; s < P; s++) {
                    neon_gemm_nn_f32(dl_prev, rows, dl, 1.0f,
                                     Ap + (size_t)s * ci2, ci, M, rows, 0.0f,
                                     tmp, ci);
                    memset(Ap + (size_t)s * ci2, 0, ci2 * sizeof(float));
                    for (uint32_t a = 0u; a < dl_prev; a++) {
                        memcpy(Ap + (size_t)s * ci2 + (size_t)a * ci,
                               tmp + (size_t)a * ci, (size_t)rows * sizeof(float));
                    }
                }
                r_dim[i] = rows;
            }
        }

        // Sweep 2: Left-to-Right TT-SVD truncation.
        uint32_t cur_dl = 1u;
        for (uint32_t i = 0u; i + 1u < L; i++) {
            const uint32_t dr = r_dim[i + 1u];
            const uint32_t m = P * cur_dl;
            const uint32_t n = dr;
            const float *Ai = cur + (size_t)i * site_in;
            for (uint32_t s = 0u; s < P; s++) {
                for (uint32_t a = 0u; a < cur_dl; a++) {
                    for (uint32_t b = 0u; b < dr; b++) {
                        M[(size_t)(s * cur_dl + a) * n + b] =
                            Ai[(size_t)s * ci2 + (size_t)a * ci + b];
                    }
                }
            }
            uint32_t k_svd = (m < n) ? m : n;
            if (m >= n) {
                // QR: M[m, n] = Q[m, n] * R[n, n], then SVD of R[n, n] -> U_r * S * Vt
                if (!householder_qr_f32(m, n, M, R, svd_w, svd_w + n)) return 1u;
                if (!thin_svd_real_f32(n, n, R, tmp, S, Vt, svd_w)) return 1u;
                // U[m, n] = Q[m, n] * tmp[n, n]
                neon_gemm_nn_f32(m, n, n, 1.0f, M, n, tmp, n, 0.0f, U, n);
            } else {
                // m < n: transpose M -> Mt[n, m], QR Mt = Q_r[n, m] * R_r[m, m]
                // => M = R_r^T[m, m] * Q_r^T[m, n]; SVD(R_r^T) = U[m, m] * S * Vt_r[m, m]
                for (uint32_t r = 0u; r < m; r++) {
                    for (uint32_t c = 0u; c < n; c++) {
                        tmp[(size_t)c * m + r] = M[(size_t)r * n + c];
                    }
                }
                if (!householder_qr_f32(n, m, tmp, R, svd_w, svd_w + m)) return 1u;
                // Transpose R into M[m, m]
                for (uint32_t r = 0u; r < m; r++) {
                    for (uint32_t c = 0u; c < m; c++) {
                        M[(size_t)r * m + c] = R[(size_t)c * m + r];
                    }
                }
                if (!thin_svd_real_f32(m, m, M, U, S, R, svd_w)) return 1u;
                // Vt[m, n] = R[m, m] * tmp^T[m, n]
                neon_gemm_nt_f32(m, n, m, 1.0f, R, m, tmp, m, 0.0f, Vt, n);
            }

            if (ent_b != NULL) ent_b[i] = compute_vn_entropy(S, k_svd);
            double bond_disc = 0.0;
            const uint32_t rk =
                choose_trunc_rank(S, k_svd, co, desc->cutoff, &bond_disc);
            disc_total += bond_disc;

            // Write left-isometric tensor U[(s, a), k] into psi_out_b[i].
            float *Ao = psi_out_b + (size_t)i * site_out;
            for (uint32_t s = 0u; s < P; s++) {
                for (uint32_t a = 0u; a < cur_dl; a++) {
                    for (uint32_t k = 0u; k < rk; k++) {
                        Ao[(size_t)s * co2 + (size_t)a * co + k] =
                            U[(size_t)(s * cur_dl + a) * k_svd + k];
                    }
                }
            }
            // C[rk, n] = diag(S[0..rk-1]) * Vt[0..rk-1, 0..n-1]
            for (uint32_t k = 0u; k < rk; k++) {
                const float sk = S[k];
                for (uint32_t c = 0u; c < n; c++) {
                    R[(size_t)k * n + c] = sk * Vt[(size_t)k * n + c];
                }
            }
            // Contract C into site i+1 on the left: A_{i+1}^s <- C * A_{i+1}^s
            const uint32_t dr_next = r_dim[i + 2u];
            float *An = cur + (size_t)(i + 1u) * site_in;
            for (uint32_t s = 0u; s < P; s++) {
                neon_gemm_nn_f32(rk, dr_next, n, 1.0f, R, n,
                                 An + (size_t)s * ci2, ci, 0.0f, tmp, ci);
                memset(An + (size_t)s * ci2, 0, ci2 * sizeof(float));
                for (uint32_t k = 0u; k < rk; k++) {
                    memcpy(An + (size_t)s * ci2 + (size_t)k * ci,
                           tmp + (size_t)k * ci, (size_t)dr_next * sizeof(float));
                }
            }
            cur_dl = rk;
        }
        // Final site L-1 holds orthogonality center.
        const float *Alast = cur + (size_t)(L - 1u) * site_in;
        float *Ao_last = psi_out_b + (size_t)(L - 1u) * site_out;
        float mx = 0.0f;
        for (uint32_t s = 0u; s < P; s++) {
            for (uint32_t a = 0u; a < cur_dl; a++) {
                const float v = Alast[(size_t)s * ci2 + (size_t)a * ci];
                if (!isfinite(v)) return 1u;
                if (fabsf(v) > mx) mx = fabsf(v);
            }
        }
        if (mx > 0.0f) {
            double ss = 0.0;
            for (uint32_t s = 0u; s < P; s++) {
                for (uint32_t a = 0u; a < cur_dl; a++) {
                    const double r =
                        (double)(Alast[(size_t)s * ci2 + (size_t)a * ci] / mx);
                    ss += r * r;
                }
            }
            final_norm = (float)((double)mx * sqrt(ss));
        }
        if (norm_f && final_norm == 0.0f) eb |= 2u;
        for (uint32_t s = 0u; s < P; s++) {
            for (uint32_t a = 0u; a < cur_dl; a++) {
                float v = Alast[(size_t)s * ci2 + (size_t)a * ci];
                if (norm_f && final_norm > 0.0f) v = v / final_norm;
                Ao_last[(size_t)s * co2 + (size_t)a * co] = v;
            }
        }
    } else {
        // Right-canonical: Sweep 1 Left-to-Right QR (exact shrinking), Sweep 2 Right-to-Left TT-SVD.
        for (uint32_t i = 0u; i + 1u < L; i++) {
            const uint32_t dl = r_dim[i];
            const uint32_t dr = r_dim[i + 1u];
            const uint32_t rows = P * dl, cols = dr;
            float *Ai = cur + (size_t)i * site_in;
            const uint32_t dr_next = r_dim[i + 2u];
            float *An = cur + (size_t)(i + 1u) * site_in;
            if (rows >= cols) {
                for (uint32_t s = 0u; s < P; s++) {
                    for (uint32_t a = 0u; a < dl; a++) {
                        for (uint32_t b = 0u; b < dr; b++) {
                            M[(size_t)(s * dl + a) * cols + b] =
                                Ai[(size_t)s * ci2 + (size_t)a * ci + b];
                        }
                    }
                }
                if (!householder_qr_f32(rows, cols, M, R, svd_w, svd_w + cols)) {
                    return 1u;
                }
                memset(Ai, 0, site_in * sizeof(float));
                for (uint32_t s = 0u; s < P; s++) {
                    for (uint32_t a = 0u; a < dl; a++) {
                        for (uint32_t b = 0u; b < cols; b++) {
                            Ai[(size_t)s * ci2 + (size_t)a * ci + b] =
                                M[(size_t)(s * dl + a) * cols + b];
                        }
                    }
                }
                for (uint32_t s = 0u; s < P; s++) {
                    neon_gemm_nn_f32(cols, dr_next, cols, 1.0f, R, cols,
                                     An + (size_t)s * ci2, ci, 0.0f, tmp, ci);
                    memset(An + (size_t)s * ci2, 0, ci2 * sizeof(float));
                    for (uint32_t a = 0u; a < cols; a++) {
                        memcpy(An + (size_t)s * ci2 + (size_t)a * ci,
                               tmp + (size_t)a * ci,
                               (size_t)dr_next * sizeof(float));
                    }
                }
            } else {
                // Exact boundary rank reduction: A_i[rows, cols] = I_rows * A_i.
                for (uint32_t s = 0u; s < P; s++) {
                    for (uint32_t a = 0u; a < dl; a++) {
                        for (uint32_t b = 0u; b < dr; b++) {
                            M[(size_t)(s * dl + a) * cols + b] =
                                Ai[(size_t)s * ci2 + (size_t)a * ci + b];
                        }
                    }
                }
                memset(Ai, 0, site_in * sizeof(float));
                for (uint32_t s = 0u; s < P; s++) {
                    for (uint32_t a = 0u; a < dl; a++) {
                        const uint32_t k = s * dl + a;
                        Ai[(size_t)s * ci2 + (size_t)a * ci + k] = 1.0f;
                    }
                }
                for (uint32_t s = 0u; s < P; s++) {
                    neon_gemm_nn_f32(rows, dr_next, cols, 1.0f, M, cols,
                                     An + (size_t)s * ci2, ci, 0.0f, tmp, ci);
                    memset(An + (size_t)s * ci2, 0, ci2 * sizeof(float));
                    for (uint32_t a = 0u; a < rows; a++) {
                        memcpy(An + (size_t)s * ci2 + (size_t)a * ci,
                               tmp + (size_t)a * ci,
                               (size_t)dr_next * sizeof(float));
                    }
                }
                r_dim[i + 1u] = rows;
            }
        }

        // Sweep 2: Right-to-Left TT-SVD truncation.
        uint32_t cur_dr = 1u;
        for (uint32_t step = 0u; step + 1u < L; step++) {
            const uint32_t i = L - 1u - step;
            const uint32_t dl = r_dim[i];
            const uint32_t m = dl;
            const uint32_t n = P * cur_dr; // A_i reshaped dl x (P*cur_dr)
            const float *Ai = cur + (size_t)i * site_in;
            // Pack transpose Mt[n, m] so rows >= cols when n >= m.
            for (uint32_t s = 0u; s < P; s++) {
                for (uint32_t a = 0u; a < dl; a++) {
                    for (uint32_t b = 0u; b < cur_dr; b++) {
                        M[(size_t)(s * cur_dr + b) * m + a] =
                            Ai[(size_t)s * ci2 + (size_t)a * ci + b];
                    }
                }
            }
            const uint32_t k_svd = (m < n) ? m : n;
            // Compute SVD of Mt[n, m] = Q_n * S * U_m^T => A_i[m, n] = U_m * S * Q_n^T
            if (n >= m) {
                if (!householder_qr_f32(n, m, M, R, svd_w, svd_w + m)) return 1u;
                if (!thin_svd_real_f32(m, m, R, tmp, S, Vt, svd_w)) return 1u;
                // Q_n = M[n, m] * tmp[m, m] -> U[n, m]; U_m = Vt^T[m, m]
                neon_gemm_nn_f32(n, m, m, 1.0f, M, m, tmp, m, 0.0f, U, m);
            } else {
                // n < m: QR of A_i[m, n] = Q_m[m, n] * R_n[n, n]
                for (uint32_t r = 0u; r < m; r++) {
                    for (uint32_t c = 0u; c < n; c++) {
                        tmp[(size_t)r * n + c] = M[(size_t)c * m + r];
                    }
                }
                if (!householder_qr_f32(m, n, tmp, R, svd_w, svd_w + n)) return 1u;
                if (!thin_svd_real_f32(n, n, R, M, S, U, svd_w)) return 1u;
                // Wait: A_i = (tmp * M) * S * U => store U_m^T in Vt[n, m] and Q_n in U_tmp[n, n]
                // Transpose U[n, n] -> Q_n_cols[n, n] so Q_n^T[k, (s,b)] = U[k, (s,b)]!
                neon_gemm_nn_f32(m, n, n, 1.0f, tmp, n, M, n, 0.0f, R, n); // U_m[m, n]
                // Transpose U_m into Vt[n, m] and transpose U into U_out[n, n]
                for (uint32_t r = 0u; r < n; r++) {
                    for (uint32_t c = 0u; c < m; c++) {
                        Vt[(size_t)r * m + c] = R[(size_t)c * n + r];
                    }
                }
                for (uint32_t r = 0u; r < n; r++) {
                    for (uint32_t c = 0u; c < n; c++) {
                        M[(size_t)r * n + c] = U[(size_t)c * n + r];
                    }
                }
                memcpy(U, M, (size_t)n * n * sizeof(float));
            }
            if (ent_b != NULL) ent_b[i - 1u] = compute_vn_entropy(S, k_svd);
            double bond_disc = 0.0;
            const uint32_t rk =
                choose_trunc_rank(S, k_svd, co, desc->cutoff, &bond_disc);
            disc_total += bond_disc;

            // Write right-isometric B_i[s, k, b] = U[(s*cur_dr+b), k] into psi_out_b[i].
            float *Ao = psi_out_b + (size_t)i * site_out;
            for (uint32_t s = 0u; s < P; s++) {
                for (uint32_t k = 0u; k < rk; k++) {
                    for (uint32_t b = 0u; b < cur_dr; b++) {
                        Ao[(size_t)s * co2 + (size_t)k * co + b] =
                            U[(size_t)(s * cur_dr + b) * k_svd + k];
                    }
                }
            }
            // C[m, rk] = U_m[m, rk] * diag(S) = Vt[0..rk-1, 0..m-1]^T * diag(S)
            for (uint32_t a = 0u; a < m; a++) {
                for (uint32_t k = 0u; k < rk; k++) {
                    R[(size_t)a * rk + k] = Vt[(size_t)k * m + a] * S[k];
                }
            }
            // Contract site i-1 on right: A_{i-1}^s <- A_{i-1}^s * C
            const uint32_t dl_prev = r_dim[i - 1u];
            float *Ap = cur + (size_t)(i - 1u) * site_in;
            for (uint32_t s = 0u; s < P; s++) {
                neon_gemm_nn_f32(dl_prev, rk, m, 1.0f, Ap + (size_t)s * ci2, ci,
                                 R, rk, 0.0f, tmp, ci);
                memset(Ap + (size_t)s * ci2, 0, ci2 * sizeof(float));
                for (uint32_t a = 0u; a < dl_prev; a++) {
                    memcpy(Ap + (size_t)s * ci2 + (size_t)a * ci,
                           tmp + (size_t)a * ci, (size_t)rk * sizeof(float));
                }
            }
            cur_dr = rk;
        }
        // Final site 0 holds orthogonality center.
        const float *A0 = cur;
        float *Ao0 = psi_out_b;
        float mx = 0.0f;
        for (uint32_t s = 0u; s < P; s++) {
            for (uint32_t b = 0u; b < cur_dr; b++) {
                const float v = A0[(size_t)s * ci2 + b];
                if (!isfinite(v)) return 1u;
                if (fabsf(v) > mx) mx = fabsf(v);
            }
        }
        if (mx > 0.0f) {
            double ss = 0.0;
            for (uint32_t s = 0u; s < P; s++) {
                for (uint32_t b = 0u; b < cur_dr; b++) {
                    const double r = (double)(A0[(size_t)s * ci2 + b] / mx);
                    ss += r * r;
                }
            }
            final_norm = (float)((double)mx * sqrt(ss));
        }
        if (norm_f && final_norm == 0.0f) eb |= 2u;
        for (uint32_t s = 0u; s < P; s++) {
            for (uint32_t b = 0u; b < cur_dr; b++) {
                float v = A0[(size_t)s * ci2 + b];
                if (norm_f && final_norm > 0.0f) v = v / final_norm;
                Ao0[(size_t)s * co2 + b] = v;
            }
        }
    }

    if (!isfinite(final_norm) || !isfinite((float)disc_total)) eb |= 1u;
    if (disc_b != NULL) *disc_b = (float)disc_total;
    if (norm_b != NULL) *norm_b = final_norm;
    return eb;
}

typedef struct canon_job {
    const bm_tns_canon_desc *d;
    const float *psi_in;
    float *psi_out, *ent, *disc, *norm;
    uint32_t b0, b1, nt;
    float *scratch;
    size_t per_thread_floats;
    _Atomic uint32_t err;
} canon_job;

static void canon_worker(void *ctx, uint32_t tid)
{
    canon_job *J = (canon_job *)ctx;
    const bm_tns_canon_desc *d = J->d;
    const size_t in_ch = (size_t)d->L * d->d * d->chi_in * d->chi_in;
    const size_t out_ch = (size_t)d->L * d->d * d->chi_out * d->chi_out;
    float *work = J->scratch + (size_t)tid * J->per_thread_floats;
    const uint32_t n = J->b1 - J->b0;
    const uint32_t lo = J->b0 + (uint32_t)(((uint64_t)n * tid) / J->nt);
    const uint32_t hi = J->b0 + (uint32_t)(((uint64_t)n * (tid + 1u)) / J->nt);
    uint32_t eb = 0u;
    for (uint32_t b = lo; b < hi; b++) {
        eb |= cpu_canon_chain(
            d, J->psi_in + (size_t)b * in_ch, J->psi_out + (size_t)b * out_ch,
            J->ent ? J->ent + (size_t)(b - J->b0) * (d->L - 1u) : NULL,
            J->disc ? J->disc + (size_t)(b - J->b0) : NULL,
            J->norm ? J->norm + (size_t)(b - J->b0) : NULL, work);
    }
    if (eb != 0u) atomic_fetch_or_explicit(&J->err, eb, memory_order_relaxed);
}

__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_canon_range(const bm_tns_canon_desc *d, const float *psi_in,
                       float *psi_out, float *ent, float *disc, float *norm,
                       uint32_t b0, uint32_t b1, uint32_t req_threads)
{
    if (b0 >= b1) return BM_OK;
    const size_t ci = d->chi_in, max_m = (size_t)d->d * ci;
    const size_t per_t = (size_t)d->L * max_m * ci + 4u * max_m * ci +
                         2u * ci * ci + 6u * max_m + 64u;
    const uint32_t nt = resolve_threads(req_threads, b1 - b0, 1u);
    int slot = -1;
    float *sc = (float *)tns_scratch_get((size_t)nt * per_t * sizeof(float), &slot);
    if (sc == NULL) return BM_ERR_MEMORY;
    canon_job job = {.d = d,
                     .psi_in = psi_in,
                     .psi_out = psi_out,
                     .ent = ent,
                     .disc = disc,
                     .norm = norm,
                     .b0 = b0,
                     .b1 = b1,
                     .nt = nt,
                     .scratch = sc,
                     .per_thread_floats = per_t,
                     .err = 0u};
    if (nt <= 1u) {
        canon_worker(&job, 0u);
    } else {
        bm_sme_pool_run(canon_worker, &job, nt);
    }
    tns_scratch_put(sc, slot);
    return err_bits_to_status(atomic_load_explicit(&job.err, memory_order_relaxed));
}

bm_status bm_cpu_tns_canonicalize_f32(const bm_tns_canon_desc *desc,
                                      const float *psi_in, float *psi_out,
                                      float *entropy_out,
                                      float *disc_weight_out, float *norm_out,
                                      const bm_tns_params *params,
                                      bm_tns_info *info)
{
    if (bm_tns_canon_desc_check(desc) != BM_OK ||
        bm_tns_params_check(params) != BM_OK) {
        return BM_ERR_ARG;
    }
    if (psi_in == NULL || psi_out == NULL) return BM_ERR_ARG;
    const size_t in_b =
        (size_t)desc->batch * desc->L * desc->d * desc->chi_in * desc->chi_in * 4u;
    const size_t out_b =
        (size_t)desc->batch * desc->L * desc->d * desc->chi_out * desc->chi_out * 4u;
    const ptr_range ins[1] = {{psi_in, in_b}};
    const ptr_range outs[4] = {
        {psi_out, out_b},
        {entropy_out, entropy_out ? (size_t)desc->batch * (desc->L - 1u) * 4u : 0u},
        {disc_weight_out, disc_weight_out ? (size_t)desc->batch * 4u : 0u},
        {norm_out, norm_out ? (size_t)desc->batch * 4u : 0u}};
    if (check_ptr_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

    const uint32_t req = params ? params->threads : 0u;
    bm_status st = bm_tns_cpu_canon_range(desc, psi_in, psi_out, entropy_out,
                                          disc_weight_out, norm_out, 0u,
                                          desc->batch, req);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->batch;
        st = bm_tns_stats_f32(psi_out, out_b / 4u, 0, &info->output_rms,
                              &info->output_peak);
        if (st != BM_OK) return st;
        if (disc_weight_out != NULL) {
            double mx = 0.0;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                if ((double)disc_weight_out[b] > mx) mx = (double)disc_weight_out[b];
            }
            info->aux_value = mx;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation 3: Batched MPO-MPS Zip-Up Compression
// ---------------------------------------------------------------------------

static uint32_t cpu_mpo_apply_chain(const bm_tns_mpo_apply_desc *desc,
                                    const float *psi_in_b, const float *mpo_b,
                                    float *psi_out_b, float *disc_b,
                                    float *work)
{
    const uint32_t L = desc->L, P = desc->d;
    const uint32_t ci = desc->chi_in, co = desc->chi_out, dw = desc->dw;
    const int norm_f = (desc->flags & BM_TNS_FLAG_NORMALIZE) != 0u;
    const size_t ci2 = (size_t)ci * ci;
    const size_t co2 = (size_t)co * co;
    const size_t site_in = (size_t)P * ci2;
    const size_t site_out = (size_t)P * co2;
    const size_t mpo_site = (size_t)dw * dw * P * P;

    if (!all_finite_f32(psi_in_b, (size_t)L * site_in)) return 1u;
    if (!all_finite_f32(mpo_b, (size_t)L * mpo_site)) return 1u;

    memset(psi_out_b, 0, (size_t)L * site_out * sizeof(float));

    const size_t max_m = (size_t)P * co;
    const size_t max_n = (size_t)dw * ci;
    const size_t max_k = max_m < max_n ? max_m : max_n;
    const size_t max_mn = max_m * max_n;

    // Workspace layout:
    float *Ccur = work;                        // [co, dw, ci]
    float *X = Ccur + (size_t)co * max_n;      // [co, dw, P, ci]
    float *Y = X + (size_t)co * dw * P * ci;   // [max_m, max_n]
    float *Q = Y + max_mn;                     // [max(max_m, max_n) * max_k]
    float *R = Q + (max_m > max_n ? max_m : max_n) * max_k; // [max_k * max_k]
    float *U = R + max_k * max_k;              // [max_m * max_k]
    float *Vt = U + max_m * max_k;             // [max_k * max_n]
    float *S = Vt + max_k * max_n;             // [max_k]
    float *svd_w = S + max_k;                  // [max_k^2 + 6*max_k + max_m + max_n]

    uint32_t r_prev = 1u;
    uint32_t dw_prev = 1u;
    Ccur[0] = 1.0f;
    double disc_total = 0.0;
    uint32_t eb = 0u;

    for (uint32_t i = 0u; i < L; i++) {
        const uint32_t chi_l = (i == 0u) ? 1u : ci;
        const uint32_t chi_r = (i + 1u == L) ? 1u : ci;
        const uint32_t dw_r = (i + 1u == L) ? 1u : dw;
        const float *Ps = psi_in_b + (size_t)i * site_in;
        const float *Wi = mpo_b + (size_t)i * mpo_site;

        // Step 1: X[g, wl, s, beta] = sum_alpha Ccur[g, wl, alpha] * Ps[s, alpha, beta]
        for (uint32_t s = 0u; s < P; s++) {
            // Treat Ccur as (r_prev * dw_prev) x chi_l, Ps[s] as chi_l x chi_r.
            // Output slice packed per (g, wl, s, beta).
            const float *ps = Ps + (size_t)s * ci2;
            for (uint32_t wl = 0u; wl < dw_prev; wl++) {
                // Pack C_wl[r_prev, chi_l] into Q temporarily, or direct GEMM:
                for (uint32_t g = 0u; g < r_prev; g++) {
                    const float *cg =
                        Ccur + ((size_t)g * dw_prev + wl) * chi_l;
                    float *xg =
                        X + (((size_t)g * dw_prev + wl) * P + s) * chi_r;
                    memset(xg, 0, (size_t)chi_r * sizeof(float));
                    for (uint32_t al = 0u; al < chi_l; al++) {
                        const float cv = cg[al];
                        if (cv == 0.0f) continue;
                        const float *prow = ps + (size_t)al * ci;
                        const float32x4_t vc = vdupq_n_f32(cv);
                        uint32_t bt = 0u;
                        for (; bt + 4u <= chi_r; bt += 4u) {
                            vst1q_f32(xg + bt,
                                      vfmaq_f32(vld1q_f32(xg + bt), vc,
                                                vld1q_f32(prow + bt)));
                        }
                        for (; bt < chi_r; bt++) xg[bt] += cv * prow[bt];
                    }
                }
            }
        }

        // Step 2: Y[(sp, g), (wr, beta)] = sum_{wl, s} Wi[wl, wr, sp, s] * X[g, wl, s, beta]
        const uint32_t m = P * r_prev;
        const uint32_t n = dw_r * chi_r;
        memset(Y, 0, (size_t)m * n * sizeof(float));
        for (uint32_t wl = 0u; wl < dw_prev; wl++) {
            for (uint32_t wr = 0u; wr < dw_r; wr++) {
                for (uint32_t sp = 0u; sp < P; sp++) {
                    for (uint32_t s = 0u; s < P; s++) {
                        const float wv =
                            Wi[(((size_t)wl * dw + wr) * P + sp) * P + s];
                        if (wv == 0.0f) continue;
                        const float32x4_t vw = vdupq_n_f32(wv);
                        for (uint32_t g = 0u; g < r_prev; g++) {
                            const float *src =
                                X + (((size_t)g * dw_prev + wl) * P + s) * chi_r;
                            float *dst = Y +
                                         (size_t)(sp * r_prev + g) * n +
                                         (size_t)wr * chi_r;
                            uint32_t bt = 0u;
                            for (; bt + 4u <= chi_r; bt += 4u) {
                                vst1q_f32(dst + bt,
                                          vfmaq_f32(vld1q_f32(dst + bt), vw,
                                                    vld1q_f32(src + bt)));
                            }
                            for (; bt < chi_r; bt++) dst[bt] += wv * src[bt];
                        }
                    }
                }
            }
        }

        if (i + 1u == L) {
            // Last site: n == 1.
            float *Ao = psi_out_b + (size_t)i * site_out;
            float mx = 0.0f;
            for (uint32_t sp = 0u; sp < P; sp++) {
                for (uint32_t g = 0u; g < r_prev; g++) {
                    const float v = Y[(size_t)(sp * r_prev + g)];
                    if (!isfinite(v)) return 1u;
                    if (fabsf(v) > mx) mx = fabsf(v);
                }
            }
            float fnrm = 0.0f;
            if (mx > 0.0f) {
                double ss = 0.0;
                for (uint32_t idx = 0u; idx < m; idx++) {
                    const double r = (double)(Y[idx] / mx);
                    ss += r * r;
                }
                fnrm = (float)((double)mx * sqrt(ss));
            }
            if (norm_f && fnrm == 0.0f) eb |= 2u;
            for (uint32_t sp = 0u; sp < P; sp++) {
                for (uint32_t g = 0u; g < r_prev; g++) {
                    float v = Y[(size_t)(sp * r_prev + g)];
                    if (norm_f && fnrm > 0.0f) v = v / fnrm;
                    Ao[(size_t)sp * co2 + (size_t)g * co] = v;
                }
            }
            break;
        }

        // Truncated SVD of Y[m, n] via implicit LQ (skips Q build & full GEMM!) or QR + square SVD.
        const uint32_t k_svd = (m < n) ? m : n;
        double bond_disc = 0.0;
        uint32_t rk = 0u;
        if (m <= n) {
            // LQ: Y^T[n, m] = Q_full * [R; 0] => Y = R^T * Q_thin^T.
            for (uint32_t r = 0u; r < m; r++) {
                for (uint32_t c = 0u; c < n; c++) {
                    Q[(size_t)c * m + r] = Y[(size_t)r * n + c];
                }
            }
            float *tau_q = Vt; // Vt[m*n] is unused on this path; m <= m*n
            if (!householder_qr_factor_f32(n, m, Q, R, tau_q)) return 1u;
            for (uint32_t r = 0u; r < m; r++) {
                for (uint32_t c = 0u; c < m; c++) {
                    Y[(size_t)r * m + c] = R[(size_t)c * m + r];
                }
            }
            if (!thin_svd_real_f32(m, m, Y, U, S, R, svd_w)) return 1u;
            rk = choose_trunc_rank(S, k_svd, co, desc->cutoff, &bond_disc);
            disc_total += bond_disc;
            // Ccur[rk, n] = [diag(S)*R[0..rk-1, :], 0] * Q_full^T directly via reflectors!
            for (uint32_t k = 0u; k < rk; k++) {
                const float sk = S[k];
                float *dst = Ccur + (size_t)k * n;
                const float *src = R + (size_t)k * m;
                for (uint32_t c = 0u; c < m; c++) dst[c] = sk * src[c];
                if (n > m) memset(dst + m, 0, (size_t)(n - m) * sizeof(float));
            }
            householder_apply_qt_right_f32(rk, n, m, Q, tau_q, Ccur, svd_w);
        } else {
            // QR: Y[m, n] = Q[m, n] * R[n, n]
            memcpy(Q, Y, (size_t)m * n * sizeof(float));
            if (!householder_qr_f32(m, n, Q, R, svd_w, svd_w + n)) return 1u;
            if (!thin_svd_real_f32(n, n, R, Y, S, Vt, svd_w)) return 1u;
            rk = choose_trunc_rank(S, k_svd, co, desc->cutoff, &bond_disc);
            disc_total += bond_disc;
            // U[m, rk] = Q[m, n] * Y[n, rk]
            neon_gemm_nn_f32(m, rk, n, 1.0f, Q, n, Y, n, 0.0f, U, k_svd);
            for (uint32_t k = 0u; k < rk; k++) {
                const float sk = S[k];
                for (uint32_t c = 0u; c < n; c++) {
                    Ccur[(size_t)k * n + c] = sk * Vt[(size_t)k * n + c];
                }
            }
        }

        float *Ao = psi_out_b + (size_t)i * site_out;
        for (uint32_t sp = 0u; sp < P; sp++) {
            for (uint32_t g = 0u; g < r_prev; g++) {
                for (uint32_t k = 0u; k < rk; k++) {
                    Ao[(size_t)sp * co2 + (size_t)g * co + k] =
                        U[(size_t)(sp * r_prev + g) * k_svd + k];
                }
            }
        }
        r_prev = rk;
        dw_prev = dw_r;
    }

    if (!isfinite((float)disc_total)) eb |= 1u;
    if (disc_b != NULL) *disc_b = (float)disc_total;
    return eb;
}

typedef struct mpo_apply_job {
    const bm_tns_mpo_apply_desc *d;
    const float *psi_in, *mpo;
    float *psi_out, *disc;
    uint32_t b0, b1, nt;
    float *scratch;
    size_t per_thread_floats;
    _Atomic uint32_t err;
} mpo_apply_job;

static void mpo_apply_worker(void *ctx, uint32_t tid)
{
    mpo_apply_job *J = (mpo_apply_job *)ctx;
    const bm_tns_mpo_apply_desc *d = J->d;
    const int mpo_b = (d->flags & BM_TNS_FLAG_MPO_BATCHED) != 0u;
    const size_t in_ch = (size_t)d->L * d->d * d->chi_in * d->chi_in;
    const size_t out_ch = (size_t)d->L * d->d * d->chi_out * d->chi_out;
    const size_t mpo_ch = (size_t)d->L * d->dw * d->dw * d->d * d->d;
    float *work = J->scratch + (size_t)tid * J->per_thread_floats;
    const uint32_t n = J->b1 - J->b0;
    const uint32_t lo = J->b0 + (uint32_t)(((uint64_t)n * tid) / J->nt);
    const uint32_t hi = J->b0 + (uint32_t)(((uint64_t)n * (tid + 1u)) / J->nt);
    uint32_t eb = 0u;
    for (uint32_t b = lo; b < hi; b++) {
        eb |= cpu_mpo_apply_chain(
            d, J->psi_in + (size_t)b * in_ch,
            mpo_b ? J->mpo + (size_t)b * mpo_ch : J->mpo,
            J->psi_out + (size_t)b * out_ch,
            J->disc ? J->disc + (size_t)(b - J->b0) : NULL, work);
    }
    if (eb != 0u) atomic_fetch_or_explicit(&J->err, eb, memory_order_relaxed);
}

__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_mpo_apply_range(const bm_tns_mpo_apply_desc *d, const float *psi_in,
                           const float *mpo, float *psi_out, float *disc,
                           uint32_t b0, uint32_t b1, uint32_t req_threads)
{
    if (b0 >= b1) return BM_OK;
    const size_t max_m = (size_t)d->d * d->chi_out;
    const size_t max_n = (size_t)d->dw * d->chi_in;
    const size_t max_k = max_m < max_n ? max_m : max_n;
    const size_t max_dim = max_m > max_n ? max_m : max_n;
    const size_t per_t = (size_t)d->chi_out * max_n +
                         (size_t)d->chi_out * d->dw * d->d * d->chi_in +
                         max_m * max_n + max_dim * max_k + max_k * max_k +
                         max_m * max_k + max_k * max_n + max_k +
                         max_k * max_k + 6u * max_k + max_dim + 64u;
    const uint32_t nt = resolve_threads(req_threads, b1 - b0, 1u);
    int slot = -1;
    float *sc = (float *)tns_scratch_get((size_t)nt * per_t * sizeof(float), &slot);
    if (sc == NULL) return BM_ERR_MEMORY;
    mpo_apply_job job = {.d = d,
                         .psi_in = psi_in,
                         .mpo = mpo,
                         .psi_out = psi_out,
                         .disc = disc,
                         .b0 = b0,
                         .b1 = b1,
                         .nt = nt,
                         .scratch = sc,
                         .per_thread_floats = per_t,
                         .err = 0u};
    if (nt <= 1u) {
        mpo_apply_worker(&job, 0u);
    } else {
        bm_sme_pool_run(mpo_apply_worker, &job, nt);
    }
    tns_scratch_put(sc, slot);
    return err_bits_to_status(atomic_load_explicit(&job.err, memory_order_relaxed));
}

bm_status bm_cpu_tns_mpo_apply_f32(const bm_tns_mpo_apply_desc *desc,
                                   const float *psi_in, const float *mpo,
                                   float *psi_out, float *disc_weight_out,
                                   const bm_tns_params *params,
                                   bm_tns_info *info)
{
    if (bm_tns_mpo_apply_desc_check(desc) != BM_OK ||
        bm_tns_params_check(params) != BM_OK) {
        return BM_ERR_ARG;
    }
    if (psi_in == NULL || mpo == NULL || psi_out == NULL) return BM_ERR_ARG;
    const size_t in_b =
        (size_t)desc->batch * desc->L * desc->d * desc->chi_in * desc->chi_in * 4u;
    const size_t out_b =
        (size_t)desc->batch * desc->L * desc->d * desc->chi_out * desc->chi_out * 4u;
    const size_t mpo_b =
        ((desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u) *
        desc->L * desc->dw * desc->dw * desc->d * desc->d * 4u;
    const ptr_range ins[2] = {{psi_in, in_b}, {mpo, mpo_b}};
    const ptr_range outs[2] = {
        {psi_out, out_b},
        {disc_weight_out, disc_weight_out ? (size_t)desc->batch * 4u : 0u}};
    if (check_ptr_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    const uint32_t req = params ? params->threads : 0u;
    bm_status st = bm_tns_cpu_mpo_apply_range(desc, psi_in, mpo, psi_out,
                                              disc_weight_out, 0u, desc->batch,
                                              req);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->batch;
        st = bm_tns_stats_f32(psi_out, out_b / 4u, 0, &info->output_rms,
                              &info->output_peak);
        if (st != BM_OK) return st;
        if (disc_weight_out != NULL) {
            double mx = 0.0;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                if ((double)disc_weight_out[b] > mx) mx = (double)disc_weight_out[b];
            }
            info->aux_value = mx;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation 4: Batched Two-Site TEBD (Real & Complex, 1st/2nd-Order Trotter)
// ---------------------------------------------------------------------------

static uint32_t tebd_apply_bond_real(uint32_t i, uint32_t L, uint32_t P,
                                     uint32_t chi, float cutoff, int imag_t,
                                     int asymm, const float *gate, float *cur,
                                     double *disc_acc, float *ent_slot,
                                     float *work)
{
    const size_t c2 = (size_t)chi * chi;
    const size_t site_sz = (size_t)P * c2;
    const uint32_t dl = (i == 0u) ? 1u : chi;
    const uint32_t dr = (i + 2u == L) ? 1u : chi;
    const uint32_t dm = chi;
    const uint32_t p2 = P * P;
    const uint32_t m = P * dl;
    const uint32_t n = P * dr;

    float *Ai = cur + (size_t)i * site_sz;
    float *Aj = cur + (size_t)(i + 1u) * site_sz;

    // Workspace: Th[p2 * c2], ThG[p2 * c2], M[m * n], U[m * k], Vt[k * n], S[k], svd_w
    const size_t max_d = (size_t)P * chi;
    float *Th = work;
    float *ThG = Th + (size_t)p2 * c2;
    float *M = ThG + (size_t)p2 * c2;
    float *U = M + max_d * max_d;
    float *Vt = U + max_d * max_d;
    float *S = Vt + max_d * max_d;
    float *svd_w = S + max_d;

    // 1. Form two-site tensor Th[s1, s2, al, ar] = sum_bt Ai[s1, al, bt] * Aj[s2, bt, ar].
    for (uint32_t s1 = 0u; s1 < P; s1++) {
        for (uint32_t s2 = 0u; s2 < P; s2++) {
            neon_gemm_nn_f32(dl, dr, dm, 1.0f, Ai + (size_t)s1 * c2, chi,
                             Aj + (size_t)s2 * c2, chi, 0.0f,
                             Th + (size_t)(s1 * P + s2) * c2, chi);
        }
    }

    // 2. Apply gate: ThG[s1', s2', al, ar] = sum_{s1, s2} G[(s1',s2'), (s1,s2)] * Th[s1, s2, al, ar].
    for (uint32_t o = 0u; o < p2; o++) {
        float *dst = ThG + (size_t)o * c2;
        memset(dst, 0, c2 * sizeof(float));
        for (uint32_t q = 0u; q < p2; q++) {
            const float gv = gate[(size_t)o * p2 + q];
            if (gv == 0.0f) continue;
            const float *src = Th + (size_t)q * c2;
            const float32x4_t vg = vdupq_n_f32(gv);
            for (uint32_t r = 0u; r < dl; r++) {
                float *drp = dst + (size_t)r * chi;
                const float *srp = src + (size_t)r * chi;
                uint32_t c = 0u;
                for (; c + 4u <= dr; c += 4u) {
                    vst1q_f32(drp + c,
                              vfmaq_f32(vld1q_f32(drp + c), vg, vld1q_f32(srp + c)));
                }
                for (; c < dr; c++) drp[c] += gv * srp[c];
            }
        }
    }

    // 3. Pack M[(s1, al), (s2, ar)] of shape m x n, run thin SVD (transpose if m < n).
    const uint32_t k_svd = (m < n) ? m : n;
    if (m >= n) {
        for (uint32_t s1 = 0u; s1 < P; s1++) {
            for (uint32_t al = 0u; al < dl; al++) {
                for (uint32_t s2 = 0u; s2 < P; s2++) {
                    const float *src =
                        ThG + (size_t)(s1 * P + s2) * c2 + (size_t)al * chi;
                    float *dst =
                        M + (size_t)(s1 * dl + al) * n + (size_t)s2 * dr;
                    memcpy(dst, src, (size_t)dr * sizeof(float));
                }
            }
        }
        if (!thin_svd_real_f32(m, n, M, U, S, Vt, svd_w)) return 1u;
    } else {
        // Pack M^T[n, m] -> U_t[n, m], S[m], Vt_t[m, m] => M = Vt_t^T * S * U_t^T
        for (uint32_t s1 = 0u; s1 < P; s1++) {
            for (uint32_t al = 0u; al < dl; al++) {
                for (uint32_t s2 = 0u; s2 < P; s2++) {
                    const float *src =
                        ThG + (size_t)(s1 * P + s2) * c2 + (size_t)al * chi;
                    for (uint32_t ar = 0u; ar < dr; ar++) {
                        M[(size_t)(s2 * dr + ar) * m + (size_t)(s1 * dl + al)] =
                            src[ar];
                    }
                }
            }
        }
        if (!thin_svd_real_f32(n, m, M, Th, S, ThG, svd_w)) return 1u;
        // U[m, m] = ThG^T, Vt[m, n] = Th^T
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < m; c++) {
                U[(size_t)r * m + c] = ThG[(size_t)c * m + r];
            }
        }
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < n; c++) {
                Vt[(size_t)r * n + c] = Th[(size_t)c * m + r];
            }
        }
    }

    if (ent_slot != NULL) *ent_slot = compute_vn_entropy(S, k_svd);
    double bond_disc = 0.0;
    const uint32_t rk = choose_trunc_rank(S, k_svd, chi, cutoff, &bond_disc);
    *disc_acc += bond_disc;

    // Imaginary-time local bond renormalization to prevent exp(-tau*E0) overflow.
    float snrm = 1.0f;
    if (imag_t) {
        float mx = 0.0f;
        for (uint32_t k = 0u; k < rk; k++) {
            if (S[k] > mx) mx = S[k];
        }
        if (mx == 0.0f) return 2u;
        double ss = 0.0;
        for (uint32_t k = 0u; k < rk; k++) {
            const double r = (double)(S[k] / mx);
            ss += r * r;
        }
        snrm = (float)((double)mx * sqrt(ss));
    }

    memset(Ai, 0, site_sz * sizeof(float));
    memset(Aj, 0, site_sz * sizeof(float));
    for (uint32_t k = 0u; k < rk; k++) {
        const float sk = imag_t ? (S[k] / snrm) : S[k];
        const float wl = asymm ? 1.0f : sqrtf(sk > 0.0f ? sk : 0.0f);
        const float wr = asymm ? sk : wl;
        for (uint32_t s1 = 0u; s1 < P; s1++) {
            for (uint32_t al = 0u; al < dl; al++) {
                Ai[(size_t)s1 * c2 + (size_t)al * chi + k] =
                    U[(size_t)(s1 * dl + al) * k_svd + k] * wl;
            }
        }
        for (uint32_t s2 = 0u; s2 < P; s2++) {
            float *dst = Aj + (size_t)s2 * c2 + (size_t)k * chi;
            const float *src = Vt + (size_t)k * n + (size_t)s2 * dr;
            for (uint32_t ar = 0u; ar < dr; ar++) dst[ar] = src[ar] * wr;
        }
    }
    return 0u;
}

static uint32_t tebd_apply_bond_cpx(uint32_t i, uint32_t L, uint32_t P,
                                    uint32_t chi, float cutoff, int imag_t,
                                    int asymm, const float *gate, float *cur,
                                    double *disc_acc, float *ent_slot,
                                    float *work)
{
    const size_t c2 = (size_t)chi * chi;
    const size_t c2f = 2u * c2;
    const size_t site_sz = (size_t)P * c2f;
    const uint32_t dl = (i == 0u) ? 1u : chi;
    const uint32_t dr = (i + 2u == L) ? 1u : chi;
    const uint32_t dm = chi;
    const uint32_t p2 = P * P;
    const uint32_t m = P * dl;
    const uint32_t n = P * dr;

    float *Ai = cur + (size_t)i * site_sz;
    float *Aj = cur + (size_t)(i + 1u) * site_sz;

    const size_t max_d = (size_t)P * chi;
    float *Th = work;
    float *ThG = Th + (size_t)p2 * c2f;
    float *M = ThG + (size_t)p2 * c2f;
    float *U = M + 2u * max_d * max_d;
    float *Vh = U + 2u * max_d * max_d;
    float *S = Vh + 2u * max_d * max_d;
    float *svd_w = S + max_d;

    for (uint32_t s1 = 0u; s1 < P; s1++) {
        for (uint32_t s2 = 0u; s2 < P; s2++) {
            neon_cgemm_nn_f32(dl, dr, dm, Ai + (size_t)s1 * c2f, chi,
                              Aj + (size_t)s2 * c2f, chi, 0.0f,
                              Th + (size_t)(s1 * P + s2) * c2f, chi);
        }
    }

    for (uint32_t o = 0u; o < p2; o++) {
        float *dst = ThG + (size_t)o * c2f;
        memset(dst, 0, c2f * sizeof(float));
        for (uint32_t q = 0u; q < p2; q++) {
            const float gr = gate[2u * ((size_t)o * p2 + q)];
            const float gi = gate[2u * ((size_t)o * p2 + q) + 1u];
            if (gr == 0.0f && gi == 0.0f) continue;
            const float *src = Th + (size_t)q * c2f;
            for (uint32_t r = 0u; r < dl; r++) {
                for (uint32_t c = 0u; c < dr; c++) {
                    const size_t idx = 2u * ((size_t)r * chi + c);
                    const float tr = src[idx], ti = src[idx + 1u];
                    dst[idx] += gr * tr - gi * ti;
                    dst[idx + 1u] += gr * ti + gi * tr;
                }
            }
        }
    }

    const uint32_t k_svd = (m < n) ? m : n;
    if (m >= n) {
        for (uint32_t s1 = 0u; s1 < P; s1++) {
            for (uint32_t al = 0u; al < dl; al++) {
                for (uint32_t s2 = 0u; s2 < P; s2++) {
                    const float *src = ThG + (size_t)(s1 * P + s2) * c2f +
                                       2u * (size_t)al * chi;
                    float *dst = M + 2u * ((size_t)(s1 * dl + al) * n +
                                           (size_t)s2 * dr);
                    memcpy(dst, src, 2u * (size_t)dr * sizeof(float));
                }
            }
        }
        if (!thin_svd_cpx_f32(m, n, M, U, S, Vh, svd_w)) return 1u;
    } else {
        // Pack M^H[n, m] -> U_h[n, m], S[m], Vh_h[m, m] => M = Vh_h^H * S * U_h^H
        for (uint32_t s1 = 0u; s1 < P; s1++) {
            for (uint32_t al = 0u; al < dl; al++) {
                for (uint32_t s2 = 0u; s2 < P; s2++) {
                    const float *src = ThG + (size_t)(s1 * P + s2) * c2f +
                                       2u * (size_t)al * chi;
                    for (uint32_t ar = 0u; ar < dr; ar++) {
                        const size_t dst =
                            2u * ((size_t)(s2 * dr + ar) * m +
                                  (size_t)(s1 * dl + al));
                        M[dst] = src[2u * ar];
                        M[dst + 1u] = -src[2u * ar + 1u];
                    }
                }
            }
        }
        if (!thin_svd_cpx_f32(n, m, M, Th, S, ThG, svd_w)) return 1u;
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < m; c++) {
                U[2u * ((size_t)r * m + c)] = ThG[2u * ((size_t)c * m + r)];
                U[2u * ((size_t)r * m + c) + 1u] =
                    -ThG[2u * ((size_t)c * m + r) + 1u];
            }
        }
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < n; c++) {
                Vh[2u * ((size_t)r * n + c)] = Th[2u * ((size_t)c * m + r)];
                Vh[2u * ((size_t)r * n + c) + 1u] =
                    -Th[2u * ((size_t)c * m + r) + 1u];
            }
        }
    }

    if (ent_slot != NULL) *ent_slot = compute_vn_entropy(S, k_svd);
    double bond_disc = 0.0;
    const uint32_t rk = choose_trunc_rank(S, k_svd, chi, cutoff, &bond_disc);
    *disc_acc += bond_disc;

    float snrm = 1.0f;
    if (imag_t) {
        float mx = 0.0f;
        for (uint32_t k = 0u; k < rk; k++) {
            if (S[k] > mx) mx = S[k];
        }
        if (mx == 0.0f) return 2u;
        double ss = 0.0;
        for (uint32_t k = 0u; k < rk; k++) {
            const double r = (double)(S[k] / mx);
            ss += r * r;
        }
        snrm = (float)((double)mx * sqrt(ss));
    }

    memset(Ai, 0, site_sz * sizeof(float));
    memset(Aj, 0, site_sz * sizeof(float));
    for (uint32_t k = 0u; k < rk; k++) {
        const float sk = imag_t ? (S[k] / snrm) : S[k];
        const float wl = asymm ? 1.0f : sqrtf(sk > 0.0f ? sk : 0.0f);
        const float wr = asymm ? sk : wl;
        for (uint32_t s1 = 0u; s1 < P; s1++) {
            for (uint32_t al = 0u; al < dl; al++) {
                const size_t uidx = 2u * ((size_t)(s1 * dl + al) * k_svd + k);
                const size_t aidx =
                    (size_t)s1 * c2f + 2u * ((size_t)al * chi + k);
                Ai[aidx] = U[uidx] * wl;
                Ai[aidx + 1u] = U[uidx + 1u] * wl;
            }
        }
        for (uint32_t s2 = 0u; s2 < P; s2++) {
            float *dst = Aj + (size_t)s2 * c2f + 2u * (size_t)k * chi;
            const float *src = Vh + 2u * ((size_t)k * n + (size_t)s2 * dr);
            for (uint32_t ar = 0u; ar < dr; ar++) {
                dst[2u * ar] = src[2u * ar] * wr;
                dst[2u * ar + 1u] = src[2u * ar + 1u] * wr;
            }
        }
    }
    return 0u;
}

static uint32_t cpu_tebd_chain(const bm_tns_tebd_desc *d, const float *psi_in_b,
                               const float *gf_b, const float *gh_b,
                               float *psi_out_b, float *disc_b, float *ent_b,
                               float *work)
{
    const uint32_t L = d->L, P = d->d, chi = d->chi;
    const int cpx = (d->flags & BM_TNS_FLAG_COMPLEX) != 0u;
    const int imag_t = (d->flags & BM_TNS_FLAG_IMAG_TIME) != 0u;
    const int norm_f = (d->flags & BM_TNS_FLAG_NORMALIZE) != 0u || imag_t;
    const int asymm = (d->flags & BM_TNS_FLAG_ASYMM_SPLIT) != 0u;
    const size_t el = cpx ? 2u : 1u;
    const size_t chain_f = (size_t)L * P * chi * chi * el;
    const size_t gate_f = (size_t)P * P * P * P * el;
    const size_t gates_f = (size_t)(L - 1u) * gate_f;

    if (!all_finite_f32(psi_in_b, chain_f)) return 1u;
    if (!all_finite_f32(gf_b, gates_f)) return 1u;
    if (gh_b != NULL && !all_finite_f32(gh_b, gates_f)) return 1u;

    memcpy(psi_out_b, psi_in_b, chain_f * sizeof(float));
    double disc_acc = 0.0;
    uint32_t eb = 0u;

    if (gh_b != NULL) {
        // 2nd-order Suzuki-Trotter with merged interior even steps:
        // E(dt/2) [ O(dt) E(dt) ]^{N-1} O(dt) E(dt/2).
        for (uint32_t i = 0u; i + 1u < L; i += 2u) {
            float *es = (d->n_steps == 0u) ? (ent_b ? ent_b + i : NULL) : NULL;
            eb |= cpx ? tebd_apply_bond_cpx(i, L, P, chi, d->cutoff, imag_t,
                                            asymm, gh_b + (size_t)i * gate_f,
                                            psi_out_b, &disc_acc, es, work)
                      : tebd_apply_bond_real(i, L, P, chi, d->cutoff, imag_t,
                                             asymm, gh_b + (size_t)i * gate_f,
                                             psi_out_b, &disc_acc, es, work);
            if ((eb & 1u) != 0u) return 1u;
        }
        for (uint32_t st = 0u; st < d->n_steps; st++) {
            const int last = (st + 1u == d->n_steps);
            for (uint32_t i = 1u; i + 1u < L; i += 2u) {
                float *es = (last && ent_b != NULL) ? (ent_b + i) : NULL;
                eb |= cpx ? tebd_apply_bond_cpx(
                                i, L, P, chi, d->cutoff, imag_t, asymm,
                                gf_b + (size_t)i * gate_f, psi_out_b, &disc_acc,
                                es, work)
                          : tebd_apply_bond_real(
                                i, L, P, chi, d->cutoff, imag_t, asymm,
                                gf_b + (size_t)i * gate_f, psi_out_b, &disc_acc,
                                es, work);
                if ((eb & 1u) != 0u) return 1u;
            }
            const float *ge = last ? gh_b : gf_b;
            for (uint32_t i = 0u; i + 1u < L; i += 2u) {
                float *es = (last && ent_b != NULL) ? (ent_b + i) : NULL;
                eb |= cpx ? tebd_apply_bond_cpx(
                                i, L, P, chi, d->cutoff, imag_t, asymm,
                                ge + (size_t)i * gate_f, psi_out_b, &disc_acc,
                                es, work)
                          : tebd_apply_bond_real(
                                i, L, P, chi, d->cutoff, imag_t, asymm,
                                ge + (size_t)i * gate_f, psi_out_b, &disc_acc,
                                es, work);
                if ((eb & 1u) != 0u) return 1u;
            }
        }
    } else {
        // 1st-order even-odd Trotter using gates_full.
        for (uint32_t st = 0u; st < d->n_steps; st++) {
            const int last = (st + 1u == d->n_steps);
            for (uint32_t i = 0u; i + 1u < L; i += 2u) {
                float *es = (last && ent_b != NULL) ? (ent_b + i) : NULL;
                eb |= cpx ? tebd_apply_bond_cpx(
                                i, L, P, chi, d->cutoff, imag_t, asymm,
                                gf_b + (size_t)i * gate_f, psi_out_b, &disc_acc,
                                es, work)
                          : tebd_apply_bond_real(
                                i, L, P, chi, d->cutoff, imag_t, asymm,
                                gf_b + (size_t)i * gate_f, psi_out_b, &disc_acc,
                                es, work);
                if ((eb & 1u) != 0u) return 1u;
            }
            for (uint32_t i = 1u; i + 1u < L; i += 2u) {
                float *es = (last && ent_b != NULL) ? (ent_b + i) : NULL;
                eb |= cpx ? tebd_apply_bond_cpx(
                                i, L, P, chi, d->cutoff, imag_t, asymm,
                                gf_b + (size_t)i * gate_f, psi_out_b, &disc_acc,
                                es, work)
                          : tebd_apply_bond_real(
                                i, L, P, chi, d->cutoff, imag_t, asymm,
                                gf_b + (size_t)i * gate_f, psi_out_b, &disc_acc,
                                es, work);
                if ((eb & 1u) != 0u) return 1u;
            }
        }
    }

    // Optional final exact chain normalization using exact overlap <psi|psi>.
    if (norm_f && eb == 0u) {
        const size_t c2 = (size_t)chi * chi;
        const size_t c2f = c2 * el;
        const size_t site_sz = (size_t)P * c2f;
        float *E0 = work;
        float *E1 = E0 + c2f;
        float *tmp0 = E1 + c2f;
        memset(E0, 0, c2f * sizeof(float));
        E0[0] = 1.0f;
        for (uint32_t i = 0u; i < L; i++) {
            const float *Ps = psi_out_b + (size_t)i * site_sz;
            const uint32_t dl = (i == 0u) ? 1u : chi;
            const uint32_t dr = (i + 1u == L) ? 1u : chi;
            memset(E1, 0, c2f * sizeof(float));
            for (uint32_t s = 0u; s < P; s++) {
                if (cpx) {
                    neon_cgemm_nn_f32(dl, dr, dl, E0, chi, Ps + (size_t)s * c2f,
                                      chi, 0.0f, tmp0, chi);
                    neon_cgemm_hn_f32(dr, dr, dl, Ps + (size_t)s * c2f, chi,
                                      tmp0, chi, 1.0f, E1, chi);
                } else {
                    neon_gemm_nn_f32(dl, dr, dl, 1.0f, E0, chi,
                                     Ps + (size_t)s * c2, chi, 0.0f, tmp0, chi);
                    neon_gemm_tn_f32(dr, dr, dl, 1.0f, Ps + (size_t)s * c2, chi,
                                     tmp0, chi, 1.0f, E1, chi);
                }
            }
            float *sw = E0;
            E0 = E1;
            E1 = sw;
        }
        const float n2 = E0[0];
        if (!isfinite(n2)) {
            eb |= 1u;
        } else if (n2 <= 0.0f) {
            eb |= 2u;
        } else {
            const float nrm = sqrtf(n2);
            const size_t s0_n = (size_t)P * c2f;
            for (size_t k = 0u; k < s0_n; k++) psi_out_b[k] = psi_out_b[k] / nrm;
        }
    }

    if (!isfinite((float)disc_acc)) eb |= 1u;
    if (disc_b != NULL) *disc_b = (float)disc_acc;
    return eb;
}

typedef struct tebd_job {
    const bm_tns_tebd_desc *d;
    const float *psi_in, *gf, *gh;
    float *psi_out, *disc, *ent;
    uint32_t b0, b1, nt;
    float *scratch;
    size_t per_thread_floats;
    _Atomic uint32_t err;
} tebd_job;

static void tebd_worker(void *ctx, uint32_t tid)
{
    tebd_job *J = (tebd_job *)ctx;
    const bm_tns_tebd_desc *d = J->d;
    const int cpx = (d->flags & BM_TNS_FLAG_COMPLEX) != 0u;
    const int gb = (d->flags & BM_TNS_FLAG_MPO_BATCHED) != 0u;
    const size_t el = cpx ? 2u : 1u;
    const size_t chain_f = (size_t)d->L * d->d * d->chi * d->chi * el;
    const size_t gates_f = (size_t)(d->L - 1u) * d->d * d->d * d->d * d->d * el;
    float *work = J->scratch + (size_t)tid * J->per_thread_floats;
    const uint32_t n = J->b1 - J->b0;
    const uint32_t lo = J->b0 + (uint32_t)(((uint64_t)n * tid) / J->nt);
    const uint32_t hi = J->b0 + (uint32_t)(((uint64_t)n * (tid + 1u)) / J->nt);
    uint32_t eb = 0u;
    for (uint32_t b = lo; b < hi; b++) {
        eb |= cpu_tebd_chain(
            d, J->psi_in + (size_t)b * chain_f,
            gb ? J->gf + (size_t)b * gates_f : J->gf,
            J->gh ? (gb ? J->gh + (size_t)b * gates_f : J->gh) : NULL,
            J->psi_out + (size_t)b * chain_f,
            J->disc ? J->disc + (size_t)(b - J->b0) : NULL,
            J->ent ? J->ent + (size_t)(b - J->b0) * (d->L - 1u) : NULL, work);
    }
    if (eb != 0u) atomic_fetch_or_explicit(&J->err, eb, memory_order_relaxed);
}

__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_tebd_range(const bm_tns_tebd_desc *d, const float *psi_in,
                      const float *gf, const float *gh, float *psi_out,
                      float *disc, float *ent, uint32_t b0, uint32_t b1,
                      uint32_t req_threads)
{
    if (b0 >= b1) return BM_OK;
    const int cpx = (d->flags & BM_TNS_FLAG_COMPLEX) != 0u;
    const size_t el = cpx ? 2u : 1u;
    const size_t max_d = (size_t)d->d * d->chi;
    const size_t per_t = (6u * max_d * max_d + 10u * max_d + 64u) * el;
    const uint32_t nt = resolve_threads(req_threads, b1 - b0, 1u);
    int slot = -1;
    float *sc = (float *)tns_scratch_get((size_t)nt * per_t * sizeof(float), &slot);
    if (sc == NULL) return BM_ERR_MEMORY;
    tebd_job job = {.d = d,
                    .psi_in = psi_in,
                    .gf = gf,
                    .gh = gh,
                    .psi_out = psi_out,
                    .disc = disc,
                    .ent = ent,
                    .b0 = b0,
                    .b1 = b1,
                    .nt = nt,
                    .scratch = sc,
                    .per_thread_floats = per_t,
                    .err = 0u};
    if (nt <= 1u) {
        tebd_worker(&job, 0u);
    } else {
        bm_sme_pool_run(tebd_worker, &job, nt);
    }
    tns_scratch_put(sc, slot);
    return err_bits_to_status(atomic_load_explicit(&job.err, memory_order_relaxed));
}

bm_status bm_cpu_tns_tebd_f32(const bm_tns_tebd_desc *desc, const float *psi_in,
                              const float *gates_full, const float *gates_half,
                              float *psi_out, float *disc_weight_out,
                              float *entropy_out, const bm_tns_params *params,
                              bm_tns_info *info)
{
    if (bm_tns_tebd_desc_check(desc) != BM_OK ||
        bm_tns_params_check(params) != BM_OK) {
        return BM_ERR_ARG;
    }
    if (psi_in == NULL || gates_full == NULL || psi_out == NULL) {
        return BM_ERR_ARG;
    }
    const int cpx = (desc->flags & BM_TNS_FLAG_COMPLEX) != 0u;
    const size_t el_b = cpx ? 8u : 4u;
    const size_t mps_b =
        (size_t)desc->batch * desc->L * desc->d * desc->chi * desc->chi * el_b;
    const size_t g_b =
        ((desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u) *
        (desc->L - 1u) * desc->d * desc->d * desc->d * desc->d * el_b;
    const ptr_range ins[3] = {{psi_in, mps_b},
                              {gates_full, g_b},
                              {gates_half, gates_half ? g_b : 0u}};
    const ptr_range outs[3] = {
        {psi_out, mps_b},
        {disc_weight_out, disc_weight_out ? (size_t)desc->batch * 4u : 0u},
        {entropy_out, entropy_out ? (size_t)desc->batch * (desc->L - 1u) * 4u : 0u}};
    if (check_ptr_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    const uint32_t req = params ? params->threads : 0u;
    bm_status st = bm_tns_cpu_tebd_range(desc, psi_in, gates_full, gates_half,
                                         psi_out, disc_weight_out, entropy_out,
                                         0u, desc->batch, req);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->batch;
        st = bm_tns_stats_f32(psi_out, mps_b / el_b, cpx, &info->output_rms,
                              &info->output_peak);
        if (st != BM_OK) return st;
        if (disc_weight_out != NULL) {
            double mx = 0.0;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                if ((double)disc_weight_out[b] > mx) mx = (double)disc_weight_out[b];
            }
            info->aux_value = mx;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation 5: Batched Two-Site DMRG Effective-Hamiltonian H_eff * Theta
// ---------------------------------------------------------------------------

// Applies H_eff to a single two-site tensor Theta[d, d, chi, chi] (active dl x dr).
// Work needs: (2 * dw * d^2 + 1) * chi^2 floats.
static uint32_t cpu_heff_apply_one(uint32_t P, uint32_t chi, uint32_t dw,
                                   uint32_t dl, uint32_t dr, const float *L_env,
                                   const float *R_env, const float *W1,
                                   const float *W2, const float *th_in,
                                   float *th_out, float *work)
{
    const size_t c2 = (size_t)chi * chi;
    const uint32_t p2 = P * P;
    float *T1 = work;                            // [dw, p2, chi, chi]
    float *T2 = T1 + (size_t)dw * p2 * c2;       // [dw, p2, chi, chi]

    // Step 1: T1[wl, s1, s2, al', ar] = sum_al L[wl, al', al] * th_in[s1, s2, al, ar]
    for (uint32_t wl = 0u; wl < dw; wl++) {
        const float *Lw = L_env + (size_t)wl * c2;
        for (uint32_t s12 = 0u; s12 < p2; s12++) {
            neon_gemm_nn_f32(dl, dr, dl, 1.0f, Lw, chi,
                             th_in + (size_t)s12 * c2, chi, 0.0f,
                             T1 + ((size_t)wl * p2 + s12) * c2, chi);
        }
    }

    // Step 2: T2[wm, s1', s2, al', ar] = sum_{wl, s1} W1[wl, wm, s1', s1] * T1[wl, s1, s2]
    memset(T2, 0, (size_t)dw * p2 * c2 * sizeof(float));
    for (uint32_t wl = 0u; wl < dw; wl++) {
        for (uint32_t wm = 0u; wm < dw; wm++) {
            for (uint32_t s1p = 0u; s1p < P; s1p++) {
                for (uint32_t s1 = 0u; s1 < P; s1++) {
                    const float wv =
                        W1[(((size_t)wl * dw + wm) * P + s1p) * P + s1];
                    if (wv == 0.0f) continue;
                    const float32x4_t vw = vdupq_n_f32(wv);
                    for (uint32_t s2 = 0u; s2 < P; s2++) {
                        const float *src =
                            T1 + ((size_t)wl * p2 + s1 * P + s2) * c2;
                        float *dst = T2 + ((size_t)wm * p2 + s1p * P + s2) * c2;
                        for (uint32_t r = 0u; r < dl; r++) {
                            float *drp = dst + (size_t)r * chi;
                            const float *srp = src + (size_t)r * chi;
                            uint32_t c = 0u;
                            for (; c + 4u <= dr; c += 4u) {
                                vst1q_f32(drp + c,
                                          vfmaq_f32(vld1q_f32(drp + c), vw,
                                                    vld1q_f32(srp + c)));
                            }
                            for (; c < dr; c++) drp[c] += wv * srp[c];
                        }
                    }
                }
            }
        }
    }

    // Step 3 (reuse T1 as T3): T3[wr, s1', s2'] = sum_{wm, s2} W2[wm, wr, s2', s2] * T2[wm, s1', s2]
    memset(T1, 0, (size_t)dw * p2 * c2 * sizeof(float));
    for (uint32_t wm = 0u; wm < dw; wm++) {
        for (uint32_t wr = 0u; wr < dw; wr++) {
            for (uint32_t s2p = 0u; s2p < P; s2p++) {
                for (uint32_t s2 = 0u; s2 < P; s2++) {
                    const float wv =
                        W2[(((size_t)wm * dw + wr) * P + s2p) * P + s2];
                    if (wv == 0.0f) continue;
                    const float32x4_t vw = vdupq_n_f32(wv);
                    for (uint32_t s1p = 0u; s1p < P; s1p++) {
                        const float *src =
                            T2 + ((size_t)wm * p2 + s1p * P + s2) * c2;
                        float *dst =
                            T1 + ((size_t)wr * p2 + s1p * P + s2p) * c2;
                        for (uint32_t r = 0u; r < dl; r++) {
                            float *drp = dst + (size_t)r * chi;
                            const float *srp = src + (size_t)r * chi;
                            uint32_t c = 0u;
                            for (; c + 4u <= dr; c += 4u) {
                                vst1q_f32(drp + c,
                                          vfmaq_f32(vld1q_f32(drp + c), vw,
                                                    vld1q_f32(srp + c)));
                            }
                            for (; c < dr; c++) drp[c] += wv * srp[c];
                        }
                    }
                }
            }
        }
    }

    // Step 4: Y[s1', s2', al', ar'] = sum_{wr, ar} T3[wr, s1', s2', al', ar] * R[wr, ar', ar]
    memset(th_out, 0, (size_t)p2 * c2 * sizeof(float));
    for (uint32_t wr = 0u; wr < dw; wr++) {
        const float *Rw = R_env + (size_t)wr * c2;
        for (uint32_t s12 = 0u; s12 < p2; s12++) {
            neon_gemm_nt_f32(dl, dr, dr, 1.0f,
                             T1 + ((size_t)wr * p2 + s12) * c2, chi, Rw, chi,
                             1.0f, th_out + (size_t)s12 * c2, chi);
        }
    }
    return all_finite_f32(th_out, (size_t)p2 * c2) ? 0u : 1u;
}

typedef struct heff_job {
    const bm_tns_heff_desc *d;
    const float *L_env, *R_env, *W1, *W2, *th_in;
    float *th_out;
    uint32_t b0, b1, nt;
    float *scratch;
    size_t per_thread_floats;
    _Atomic uint32_t err;
} heff_job;

static void heff_worker(void *ctx, uint32_t tid)
{
    heff_job *J = (heff_job *)ctx;
    const bm_tns_heff_desc *d = J->d;
    const int wb = (d->flags & BM_TNS_FLAG_MPO_BATCHED) != 0u;
    const size_t c2 = (size_t)d->chi * d->chi;
    const size_t env_sz = (size_t)d->dw * c2;
    const size_t w_sz = (size_t)d->dw * d->dw * d->d * d->d;
    const size_t th_sz = (size_t)d->d * d->d * c2;
    float *work = J->scratch + (size_t)tid * J->per_thread_floats;
    const uint32_t n = J->b1 - J->b0;
    const uint32_t lo = J->b0 + (uint32_t)(((uint64_t)n * tid) / J->nt);
    const uint32_t hi = J->b0 + (uint32_t)(((uint64_t)n * (tid + 1u)) / J->nt);
    uint32_t eb = 0u;
    for (uint32_t b = lo; b < hi; b++) {
        const float *Lb = J->L_env + (size_t)b * env_sz;
        const float *Rb = J->R_env + (size_t)b * env_sz;
        const float *W1b = wb ? J->W1 + (size_t)b * w_sz : J->W1;
        const float *W2b = wb ? J->W2 + (size_t)b * w_sz : J->W2;
        const float *Tb = J->th_in + (size_t)b * th_sz;
        float *Ob = J->th_out + (size_t)b * th_sz;
        if (!all_finite_f32(Lb, env_sz) || !all_finite_f32(Rb, env_sz) ||
            !all_finite_f32(W1b, w_sz) || !all_finite_f32(W2b, w_sz) ||
            !all_finite_f32(Tb, th_sz)) {
            eb |= 1u;
            continue;
        }
        eb |= cpu_heff_apply_one(d->d, d->chi, d->dw, d->chi, d->chi, Lb, Rb,
                                 W1b, W2b, Tb, Ob, work);
    }
    if (eb != 0u) atomic_fetch_or_explicit(&J->err, eb, memory_order_relaxed);
}

__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_heff_range(const bm_tns_heff_desc *d, const float *L_env,
                      const float *R_env, const float *W1, const float *W2,
                      const float *th_in, float *th_out, uint32_t b0,
                      uint32_t b1, uint32_t req_threads)
{
    if (b0 >= b1) return BM_OK;
    const size_t per_t =
        2u * (size_t)d->dw * d->d * d->d * d->chi * d->chi + 64u;
    const uint32_t nt = resolve_threads(req_threads, b1 - b0, 1u);
    int slot = -1;
    float *sc = (float *)tns_scratch_get((size_t)nt * per_t * sizeof(float), &slot);
    if (sc == NULL) return BM_ERR_MEMORY;
    heff_job job = {.d = d,
                    .L_env = L_env,
                    .R_env = R_env,
                    .W1 = W1,
                    .W2 = W2,
                    .th_in = th_in,
                    .th_out = th_out,
                    .b0 = b0,
                    .b1 = b1,
                    .nt = nt,
                    .scratch = sc,
                    .per_thread_floats = per_t,
                    .err = 0u};
    if (nt <= 1u) {
        heff_worker(&job, 0u);
    } else {
        bm_sme_pool_run(heff_worker, &job, nt);
    }
    tns_scratch_put(sc, slot);
    return err_bits_to_status(atomic_load_explicit(&job.err, memory_order_relaxed));
}

bm_status bm_cpu_tns_heff_matvec_f32(const bm_tns_heff_desc *desc,
                                     const float *L_env, const float *R_env,
                                     const float *W1, const float *W2,
                                     const float *theta_in, float *theta_out,
                                     const bm_tns_params *params,
                                     bm_tns_info *info)
{
    if (bm_tns_heff_desc_check(desc) != BM_OK ||
        bm_tns_params_check(params) != BM_OK) {
        return BM_ERR_ARG;
    }
    if (L_env == NULL || R_env == NULL || W1 == NULL || W2 == NULL ||
        theta_in == NULL || theta_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t env_b =
        (size_t)desc->batch * desc->dw * desc->chi * desc->chi * 4u;
    const size_t w_b =
        ((desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u) *
        desc->dw * desc->dw * desc->d * desc->d * 4u;
    const size_t th_b =
        (size_t)desc->batch * desc->d * desc->d * desc->chi * desc->chi * 4u;
    const ptr_range ins[5] = {
        {L_env, env_b}, {R_env, env_b}, {W1, w_b}, {W2, w_b}, {theta_in, th_b}};
    const ptr_range outs[1] = {{theta_out, th_b}};
    if (check_ptr_overlaps(outs, 1u, ins, 5u)) return BM_ERR_ARG;

    const uint32_t req = params ? params->threads : 0u;
    bm_status st = bm_tns_cpu_heff_range(desc, L_env, R_env, W1, W2, theta_in,
                                         theta_out, 0u, desc->batch, req);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->batch;
        st = bm_tns_stats_f32(theta_out, th_b / 4u, 0, &info->output_rms,
                              &info->output_peak);
        if (st != BM_OK) return st;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation 6: Batched Two-Site Variational DMRG Lanczos Sweep Engine
// ---------------------------------------------------------------------------

static void dmrg_update_left_env(uint32_t P, uint32_t chi, uint32_t dw,
                                 uint32_t dl, uint32_t dr, uint32_t wl_max,
                                 uint32_t wr_max, const float *L_prev,
                                 const float *W_site, const float *A_site,
                                 float *L_next, float *tmp0, float *U)
{
    const size_t c2 = (size_t)chi * chi;
    memset(U, 0, (size_t)wr_max * P * c2 * sizeof(float));
    for (uint32_t wl = 0u; wl < wl_max; wl++) {
        const float *Lw = L_prev + (size_t)wl * c2;
        for (uint32_t s = 0u; s < P; s++) {
            int any_nz = 0;
            for (uint32_t wr = 0u; wr < wr_max && !any_nz; wr++) {
                for (uint32_t sp = 0u; sp < P; sp++) {
                    if (W_site[(((size_t)wl * dw + wr) * P + sp) * P + s] !=
                        0.0f) {
                        any_nz = 1;
                        break;
                    }
                }
            }
            if (!any_nz) continue;
            neon_gemm_nn_f32(dl, dr, dl, 1.0f, Lw, chi,
                             A_site + (size_t)s * c2, chi, 0.0f, tmp0, chi);
            for (uint32_t wr = 0u; wr < wr_max; wr++) {
                for (uint32_t sp = 0u; sp < P; sp++) {
                    const float wv =
                        W_site[(((size_t)wl * dw + wr) * P + sp) * P + s];
                    if (wv == 0.0f) continue;
                    float *dst = U + ((size_t)wr * P + sp) * c2;
                    for (uint32_t r = 0u; r < dl; r++) {
                        for (uint32_t c = 0u; c < dr; c++) {
                            dst[(size_t)r * chi + c] +=
                                wv * tmp0[(size_t)r * chi + c];
                        }
                    }
                }
            }
        }
    }
    memset(L_next, 0, (size_t)dw * c2 * sizeof(float));
    for (uint32_t wr = 0u; wr < wr_max; wr++) {
        float *Ln = L_next + (size_t)wr * c2;
        for (uint32_t sp = 0u; sp < P; sp++) {
            neon_gemm_tn_f32(dr, dr, dl, 1.0f, A_site + (size_t)sp * c2, chi,
                             U + ((size_t)wr * P + sp) * c2, chi, 1.0f, Ln, chi);
        }
    }
}

static void dmrg_update_right_env(uint32_t P, uint32_t chi, uint32_t dw,
                                  uint32_t dl, uint32_t dr, uint32_t wl_max,
                                  uint32_t wr_max, const float *R_next,
                                  const float *W_site, const float *B_site,
                                  float *R_prev, float *tmp0, float *U)
{
    const size_t c2 = (size_t)chi * chi;
    // R_prev[wl, al', al] = sum_{wr, s', s, ar', ar} W[wl, wr, s', s] B[s', al', ar'] R_next[wr, ar', ar] B[s, al, ar]
    memset(U, 0, (size_t)wl_max * P * c2 * sizeof(float));
    for (uint32_t wr = 0u; wr < wr_max; wr++) {
        const float *Rw = R_next + (size_t)wr * c2;
        for (uint32_t s = 0u; s < P; s++) {
            int any_nz = 0;
            for (uint32_t wl = 0u; wl < wl_max && !any_nz; wl++) {
                for (uint32_t sp = 0u; sp < P; sp++) {
                    if (W_site[(((size_t)wl * dw + wr) * P + sp) * P + s] !=
                        0.0f) {
                        any_nz = 1;
                        break;
                    }
                }
            }
            if (!any_nz) continue;
            // tmp0[al, ar'] = sum_ar B[s, al, ar] * Rw[ar', ar]
            neon_gemm_nt_f32(dl, dr, dr, 1.0f, B_site + (size_t)s * c2, chi, Rw,
                             chi, 0.0f, tmp0, chi);
            for (uint32_t wl = 0u; wl < wl_max; wl++) {
                for (uint32_t sp = 0u; sp < P; sp++) {
                    const float wv =
                        W_site[(((size_t)wl * dw + wr) * P + sp) * P + s];
                    if (wv == 0.0f) continue;
                    float *dst = U + ((size_t)wl * P + sp) * c2;
                    for (uint32_t r = 0u; r < dl; r++) {
                        for (uint32_t c = 0u; c < dr; c++) {
                            dst[(size_t)r * chi + c] +=
                                wv * tmp0[(size_t)r * chi + c];
                        }
                    }
                }
            }
        }
    }
    memset(R_prev, 0, (size_t)dw * c2 * sizeof(float));
    for (uint32_t wl = 0u; wl < wl_max; wl++) {
        float *Rp = R_prev + (size_t)wl * c2;
        for (uint32_t sp = 0u; sp < P; sp++) {
            // Rp[al', al] += sum_{ar'} B[sp, al', ar'] * U[wl, sp, al, ar']
            neon_gemm_nt_f32(dl, dl, dr, 1.0f, B_site + (size_t)sp * c2, chi,
                             U + ((size_t)wl * P + sp) * c2, chi, 1.0f, Rp, chi);
        }
    }
}

static inline float vec_dot_active(uint32_t p2, uint32_t chi, uint32_t dl,
                                   uint32_t dr, const float *a, const float *b)
{
    const size_t c2 = (size_t)chi * chi;
    double acc = 0.0;
    for (uint32_t s = 0u; s < p2; s++) {
        const float *as = a + (size_t)s * c2;
        const float *bs = b + (size_t)s * c2;
        for (uint32_t r = 0u; r < dl; r++) {
            const float *ar = as + (size_t)r * chi;
            const float *br = bs + (size_t)r * chi;
            for (uint32_t c = 0u; c < dr; c++) {
                acc += (double)ar[c] * (double)br[c];
            }
        }
    }
    return (float)acc;
}

static uint32_t dmrg_lanczos_solve(
    uint32_t P, uint32_t chi, uint32_t dw, uint32_t dl, uint32_t dr,
    uint32_t max_k, const float *L_env, const float *R_env, const float *W1,
    const float *W2, float *theta, float *energy_out, float *Q_buf,
    float *w_buf, float *heff_work)
{
    const uint32_t p2 = P * P;
    const size_t c2 = (size_t)chi * chi;
    const size_t th_sz = (size_t)p2 * c2;
    const uint32_t act_dim = p2 * dl * dr;
    const uint32_t k_lim = (max_k < act_dim) ? max_k : act_dim;

    const float n0_sq = vec_dot_active(p2, chi, dl, dr, theta, theta);
    if (!isfinite(n0_sq)) return 1u;
    if (n0_sq <= 0.0f) return 2u;
    const float n0 = sqrtf(n0_sq);
    memset(Q_buf, 0, th_sz * sizeof(float));
    for (uint32_t s = 0u; s < p2; s++) {
        for (uint32_t r = 0u; r < dl; r++) {
            for (uint32_t c = 0u; c < dr; c++) {
                const size_t idx = (size_t)s * c2 + (size_t)r * chi + c;
                Q_buf[idx] = theta[idx] / n0;
            }
        }
    }

    float alpha[BM_TNS_MAX_LANCZOS];
    float beta[BM_TNS_MAX_LANCZOS];
    memset(alpha, 0, sizeof alpha);
    memset(beta, 0, sizeof beta);

    uint32_t m_used = 0u;
    for (uint32_t k = 0u; k < k_lim; k++) {
        const float *qk = Q_buf + (size_t)k * th_sz;
        if (cpu_heff_apply_one(P, chi, dw, dl, dr, L_env, R_env, W1, W2, qk,
                               w_buf, heff_work) != 0u) {
            return 1u;
        }
        const float ak = vec_dot_active(p2, chi, dl, dr, qk, w_buf);
        if (!isfinite(ak)) return 1u;
        alpha[k] = ak;
        m_used = k + 1u;

        // Two-pass Modified Gram-Schmidt full reorthogonalization against q_0..q_k.
        for (int pass = 0; pass < 2; pass++) {
            for (uint32_t j = 0u; j <= k; j++) {
                const float *qj = Q_buf + (size_t)j * th_sz;
                const float h = vec_dot_active(p2, chi, dl, dr, qj, w_buf);
                for (uint32_t s = 0u; s < p2; s++) {
                    for (uint32_t r = 0u; r < dl; r++) {
                        float *wrp = w_buf + (size_t)s * c2 + (size_t)r * chi;
                        const float *qrp = qj + (size_t)s * c2 + (size_t)r * chi;
                        for (uint32_t c = 0u; c < dr; c++) wrp[c] -= h * qrp[c];
                    }
                }
            }
        }

        const float bk_sq = vec_dot_active(p2, chi, dl, dr, w_buf, w_buf);
        if (!isfinite(bk_sq)) return 1u;
        const float bk = sqrtf(bk_sq > 0.0f ? bk_sq : 0.0f);
        beta[k] = bk;
        if (bk <= 1.0e-6f * (fabsf(ak) + 1.0f) || k + 1u == k_lim) break;

        float *qn = Q_buf + (size_t)(k + 1u) * th_sz;
        memset(qn, 0, th_sz * sizeof(float));
        for (uint32_t s = 0u; s < p2; s++) {
            for (uint32_t r = 0u; r < dl; r++) {
                for (uint32_t c = 0u; c < dr; c++) {
                    const size_t idx = (size_t)s * c2 + (size_t)r * chi + c;
                    qn[idx] = w_buf[idx] / bk;
                }
            }
        }
    }

    float d_tri[BM_TNS_MAX_LANCZOS], e_tri[BM_TNS_MAX_LANCZOS];
    float Z_tri[BM_TNS_MAX_LANCZOS * BM_TNS_MAX_LANCZOS];
    for (uint32_t j = 0u; j < m_used; j++) {
        d_tri[j] = alpha[j];
        e_tri[j] = (j + 1u < m_used) ? beta[j] : 0.0f;
    }
    tridiag_tql2_f32(m_used, d_tri, e_tri, Z_tri);

    uint32_t best = 0u;
    for (uint32_t j = 1u; j < m_used; j++) {
        if (d_tri[j] < d_tri[best]) best = j;
    }
    float e_opt = d_tri[best];
    if (!isfinite(e_opt)) return 1u;

    // Rayleigh-Ritz variational safeguard: never exceed initial guess energy alpha[0].
    if (e_opt > alpha[0]) {
        memcpy(theta, Q_buf, th_sz * sizeof(float));
        *energy_out = alpha[0];
        return 0u;
    }
    memset(theta, 0, th_sz * sizeof(float));
    for (uint32_t j = 0u; j < m_used; j++) {
        const float yj = Z_tri[(size_t)j * m_used + best];
        const float *qj = Q_buf + (size_t)j * th_sz;
        for (uint32_t s = 0u; s < p2; s++) {
            for (uint32_t r = 0u; r < dl; r++) {
                float *trp = theta + (size_t)s * c2 + (size_t)r * chi;
                const float *qrp = qj + (size_t)s * c2 + (size_t)r * chi;
                for (uint32_t c = 0u; c < dr; c++) trp[c] += yj * qrp[c];
            }
        }
    }
    const float tn2 = vec_dot_active(p2, chi, dl, dr, theta, theta);
    if (!isfinite(tn2) || tn2 <= 0.0f) return 1u;
    const float tn = sqrtf(tn2);
    for (uint32_t s = 0u; s < p2; s++) {
        for (uint32_t r = 0u; r < dl; r++) {
            for (uint32_t c = 0u; c < dr; c++) {
                const size_t idx = (size_t)s * c2 + (size_t)r * chi + c;
                theta[idx] = theta[idx] / tn;
            }
        }
    }
    *energy_out = e_opt;
    return 0u;
}

static uint32_t cpu_dmrg_chain(const bm_tns_dmrg_desc *desc,
                               const float *psi_in_b, const float *mpo_b,
                               float *psi_out_b, float *e_out, float *sw_e_out,
                               float *ent_out, float *work)
{
    const uint32_t L = desc->L, P = desc->d, chi = desc->chi, dw = desc->dw;
    const uint32_t lanc_k = desc->lanczos_iters ? desc->lanczos_iters
                                                : BM_TNS_DEFAULT_LANCZOS;
    const size_t c2 = (size_t)chi * chi;
    const size_t site_sz = (size_t)P * c2;
    const size_t env_sz = (size_t)dw * c2;
    const size_t mpo_site = (size_t)dw * dw * P * P;
    const uint32_t p2 = P * P;
    const size_t th_sz = (size_t)p2 * c2;
    const size_t max_d = (size_t)P * chi;

    if (!all_finite_f32(psi_in_b, (size_t)L * site_sz)) return 1u;
    if (!all_finite_f32(mpo_b, (size_t)L * mpo_site)) return 1u;

    memcpy(psi_out_b, psi_in_b, (size_t)L * site_sz * sizeof(float));

    // Workspace layout:
    float *Lenv = work;                                     // [(L+1) * dw * c2]
    float *Renv = Lenv + (size_t)(L + 1u) * env_sz;         // [(L+1) * dw * c2]
    float *Q_buf = Renv + (size_t)(L + 1u) * env_sz;        // [lanc_k * th_sz]
    float *w_buf = Q_buf + (size_t)lanc_k * th_sz;          // [th_sz]
    float *theta = w_buf + th_sz;                           // [th_sz]
    float *heff_w = theta + th_sz;                          // [2 * dw * p2 * c2]
    float *M = heff_w + 2u * (size_t)dw * p2 * c2;          // [max_d^2]
    float *U = M + max_d * max_d;                           // [max_d^2]
    float *Vt = U + max_d * max_d;                          // [max_d^2]
    float *S = Vt + max_d * max_d;                          // [max_d]
    float *svd_w = S + max_d;                               // [max_d^2 + 6*max_d]

    // Track exact active bond widths r_dim[0..L].
    uint32_t r_dim[BM_TNS_MAX_L + 1u];
    r_dim[0] = 1u;
    for (uint32_t i = 1u; i < L; i++) r_dim[i] = chi;
    r_dim[L] = 1u;

    // 1. Right-canonicalize psi_out_b (sites L-1 down to 1) & normalize site 0.
    for (uint32_t step = 0u; step + 1u < L; step++) {
        const uint32_t i = L - 1u - step;
        const uint32_t dl = r_dim[i], dr = r_dim[i + 1u];
        const uint32_t rows = P * dr, cols = dl;
        const uint32_t dl_prev = r_dim[i - 1u];
        float *Ai = psi_out_b + (size_t)i * site_sz;
        float *Ap = psi_out_b + (size_t)(i - 1u) * site_sz;
        if (rows >= cols) {
            for (uint32_t s = 0u; s < P; s++) {
                for (uint32_t a = 0u; a < dl; a++) {
                    for (uint32_t b = 0u; b < dr; b++) {
                        M[(size_t)(s * dr + b) * cols + a] =
                            Ai[(size_t)s * c2 + (size_t)a * chi + b];
                    }
                }
            }
            if (!householder_qr_f32(rows, cols, M, U, svd_w, svd_w + cols)) {
                return 1u;
            }
            memset(Ai, 0, site_sz * sizeof(float));
            for (uint32_t s = 0u; s < P; s++) {
                for (uint32_t a = 0u; a < cols; a++) {
                    for (uint32_t b = 0u; b < dr; b++) {
                        Ai[(size_t)s * c2 + (size_t)a * chi + b] =
                            M[(size_t)(s * dr + b) * cols + a];
                    }
                }
            }
            for (uint32_t s = 0u; s < P; s++) {
                neon_gemm_nt_f32(dl_prev, cols, cols, 1.0f,
                                 Ap + (size_t)s * c2, chi, U, cols, 0.0f, Vt,
                                 chi);
                memset(Ap + (size_t)s * c2, 0, c2 * sizeof(float));
                for (uint32_t a = 0u; a < dl_prev; a++) {
                    memcpy(Ap + (size_t)s * c2 + (size_t)a * chi,
                           Vt + (size_t)a * chi, (size_t)cols * sizeof(float));
                }
            }
        } else {
            for (uint32_t a = 0u; a < dl; a++) {
                for (uint32_t s = 0u; s < P; s++) {
                    for (uint32_t b = 0u; b < dr; b++) {
                        M[(size_t)a * rows + (size_t)(s * dr + b)] =
                            Ai[(size_t)s * c2 + (size_t)a * chi + b];
                    }
                }
            }
            memset(Ai, 0, site_sz * sizeof(float));
            for (uint32_t s = 0u; s < P; s++) {
                for (uint32_t b = 0u; b < dr; b++) {
                    const uint32_t k = s * dr + b;
                    Ai[(size_t)s * c2 + (size_t)k * chi + b] = 1.0f;
                }
            }
            for (uint32_t s = 0u; s < P; s++) {
                neon_gemm_nn_f32(dl_prev, rows, dl, 1.0f, Ap + (size_t)s * c2,
                                 chi, M, rows, 0.0f, Vt, chi);
                memset(Ap + (size_t)s * c2, 0, c2 * sizeof(float));
                for (uint32_t a = 0u; a < dl_prev; a++) {
                    memcpy(Ap + (size_t)s * c2 + (size_t)a * chi,
                           Vt + (size_t)a * chi, (size_t)rows * sizeof(float));
                }
            }
            r_dim[i] = rows;
        }
    }
    // Normalize site 0 (active 1 x r_dim[1]).
    {
        float mx = 0.0f;
        const uint32_t dr0 = r_dim[1];
        for (uint32_t s = 0u; s < P; s++) {
            for (uint32_t b = 0u; b < dr0; b++) {
                const float v = psi_out_b[(size_t)s * c2 + b];
                if (!isfinite(v)) return 1u;
                if (fabsf(v) > mx) mx = fabsf(v);
            }
        }
        if (mx == 0.0f) return 2u;
        double ss = 0.0;
        for (uint32_t s = 0u; s < P; s++) {
            for (uint32_t b = 0u; b < dr0; b++) {
                const double r = (double)(psi_out_b[(size_t)s * c2 + b] / mx);
                ss += r * r;
            }
        }
        const float nrm = (float)((double)mx * sqrt(ss));
        for (uint32_t s = 0u; s < P; s++) {
            for (uint32_t b = 0u; b < dr0; b++) {
                psi_out_b[(size_t)s * c2 + b] =
                    psi_out_b[(size_t)s * c2 + b] / nrm;
            }
        }
    }

    // 2. Initialize boundary environments L[0], R[L] and build R[L-1 .. 2].
    memset(Lenv, 0, env_sz * sizeof(float));
    Lenv[0] = 1.0f;
    memset(Renv + (size_t)L * env_sz, 0, env_sz * sizeof(float));
    Renv[(size_t)L * env_sz] = 1.0f;
    for (int ii = (int)L - 1; ii >= 2; ii--) {
        const uint32_t i = (uint32_t)ii;
        dmrg_update_right_env(P, chi, dw, r_dim[i], r_dim[i + 1u], dw,
                              (i + 1u == L) ? 1u : dw,
                              Renv + (size_t)(i + 1u) * env_sz,
                              mpo_b + (size_t)i * mpo_site,
                              psi_out_b + (size_t)i * site_sz,
                              Renv + (size_t)i * env_sz, M, heff_w);
    }

    // 3. Full two-site DMRG sweeps (rightward 0..L-2, then leftward L-2..0).
    float last_energy = 0.0f;
    for (uint32_t sw = 0u; sw < desc->n_sweeps; sw++) {
        // Rightward half-sweep: i = 0 .. L - 2
        for (uint32_t i = 0u; i + 1u < L; i++) {
            const uint32_t dl = r_dim[i], dm = r_dim[i + 1u],
                           dr = r_dim[i + 2u];
            float *Ai = psi_out_b + (size_t)i * site_sz;
            float *Aj = psi_out_b + (size_t)(i + 1u) * site_sz;
            memset(theta, 0, th_sz * sizeof(float));
            for (uint32_t s1 = 0u; s1 < P; s1++) {
                for (uint32_t s2 = 0u; s2 < P; s2++) {
                    neon_gemm_nn_f32(dl, dr, dm, 1.0f, Ai + (size_t)s1 * c2,
                                     chi, Aj + (size_t)s2 * c2, chi, 0.0f,
                                     theta + (size_t)(s1 * P + s2) * c2, chi);
                }
            }
            const uint32_t le = dmrg_lanczos_solve(
                P, chi, dw, dl, dr, lanc_k, Lenv + (size_t)i * env_sz,
                Renv + (size_t)(i + 2u) * env_sz, mpo_b + (size_t)i * mpo_site,
                mpo_b + (size_t)(i + 1u) * mpo_site, theta, &last_energy, Q_buf,
                w_buf, heff_w);
            if (le != 0u) return le;

            // Two-site SVD split: m = P*dl, n = P*dr -> A_i = U, B_{i+1} = S * Vt.
            const uint32_t m = P * dl, n = P * dr;
            const uint32_t k_svd = (m < n) ? m : n;
            if (m >= n) {
                for (uint32_t s1 = 0u; s1 < P; s1++) {
                    for (uint32_t al = 0u; al < dl; al++) {
                        for (uint32_t s2 = 0u; s2 < P; s2++) {
                            memcpy(M + (size_t)(s1 * dl + al) * n +
                                       (size_t)s2 * dr,
                                   theta + (size_t)(s1 * P + s2) * c2 +
                                       (size_t)al * chi,
                                   (size_t)dr * sizeof(float));
                        }
                    }
                }
                if (!thin_svd_real_f32(m, n, M, U, S, Vt, svd_w)) return 1u;
            } else {
                for (uint32_t s1 = 0u; s1 < P; s1++) {
                    for (uint32_t al = 0u; al < dl; al++) {
                        for (uint32_t s2 = 0u; s2 < P; s2++) {
                            const float *src = theta +
                                               (size_t)(s1 * P + s2) * c2 +
                                               (size_t)al * chi;
                            for (uint32_t ar = 0u; ar < dr; ar++) {
                                M[(size_t)(s2 * dr + ar) * m +
                                  (size_t)(s1 * dl + al)] = src[ar];
                            }
                        }
                    }
                }
                if (!thin_svd_real_f32(n, m, M, heff_w, S, w_buf, svd_w)) {
                    return 1u;
                }
                for (uint32_t r = 0u; r < m; r++) {
                    for (uint32_t c = 0u; c < m; c++) {
                        U[(size_t)r * m + c] = w_buf[(size_t)c * m + r];
                    }
                }
                for (uint32_t r = 0u; r < m; r++) {
                    for (uint32_t c = 0u; c < n; c++) {
                        Vt[(size_t)r * n + c] = heff_w[(size_t)c * m + r];
                    }
                }
            }
            if (ent_out != NULL) ent_out[i] = compute_vn_entropy(S, k_svd);
            double disc_tmp = 0.0;
            const uint32_t rk =
                choose_trunc_rank(S, k_svd, chi, desc->cutoff, &disc_tmp);
            // Renormalize kept singular values to keep ||psi|| = 1 exact.
            double ss = 0.0;
            for (uint32_t k = 0u; k < rk; k++) ss += (double)S[k] * (double)S[k];
            const float sn = (ss > 0.0) ? (float)sqrt(ss) : 1.0f;

            memset(Ai, 0, site_sz * sizeof(float));
            memset(Aj, 0, site_sz * sizeof(float));
            for (uint32_t k = 0u; k < rk; k++) {
                const float sk = S[k] / sn;
                for (uint32_t s1 = 0u; s1 < P; s1++) {
                    for (uint32_t al = 0u; al < dl; al++) {
                        Ai[(size_t)s1 * c2 + (size_t)al * chi + k] =
                            U[(size_t)(s1 * dl + al) * k_svd + k];
                    }
                }
                for (uint32_t s2 = 0u; s2 < P; s2++) {
                    float *dst = Aj + (size_t)s2 * c2 + (size_t)k * chi;
                    const float *src = Vt + (size_t)k * n + (size_t)s2 * dr;
                    for (uint32_t ar = 0u; ar < dr; ar++) dst[ar] = sk * src[ar];
                }
            }
            r_dim[i + 1u] = rk;
            if (i + 2u < L) {
                dmrg_update_left_env(P, chi, dw, dl, rk, (i == 0u) ? 1u : dw,
                                     dw, Lenv + (size_t)i * env_sz,
                                     mpo_b + (size_t)i * mpo_site, Ai,
                                     Lenv + (size_t)(i + 1u) * env_sz, M,
                                     heff_w);
            }
        }

        // Leftward half-sweep: i = L - 2 down to 0
        for (int ii = (int)L - 2; ii >= 0; ii--) {
            const uint32_t i = (uint32_t)ii;
            const uint32_t dl = r_dim[i], dm = r_dim[i + 1u],
                           dr = r_dim[i + 2u];
            float *Ai = psi_out_b + (size_t)i * site_sz;
            float *Aj = psi_out_b + (size_t)(i + 1u) * site_sz;
            memset(theta, 0, th_sz * sizeof(float));
            for (uint32_t s1 = 0u; s1 < P; s1++) {
                for (uint32_t s2 = 0u; s2 < P; s2++) {
                    neon_gemm_nn_f32(dl, dr, dm, 1.0f, Ai + (size_t)s1 * c2,
                                     chi, Aj + (size_t)s2 * c2, chi, 0.0f,
                                     theta + (size_t)(s1 * P + s2) * c2, chi);
                }
            }
            const uint32_t le = dmrg_lanczos_solve(
                P, chi, dw, dl, dr, lanc_k, Lenv + (size_t)i * env_sz,
                Renv + (size_t)(i + 2u) * env_sz, mpo_b + (size_t)i * mpo_site,
                mpo_b + (size_t)(i + 1u) * mpo_site, theta, &last_energy, Q_buf,
                w_buf, heff_w);
            if (le != 0u) return le;

            const uint32_t m = P * dl, n = P * dr;
            const uint32_t k_svd = (m < n) ? m : n;
            if (m >= n) {
                for (uint32_t s1 = 0u; s1 < P; s1++) {
                    for (uint32_t al = 0u; al < dl; al++) {
                        for (uint32_t s2 = 0u; s2 < P; s2++) {
                            memcpy(M + (size_t)(s1 * dl + al) * n +
                                       (size_t)s2 * dr,
                                   theta + (size_t)(s1 * P + s2) * c2 +
                                       (size_t)al * chi,
                                   (size_t)dr * sizeof(float));
                        }
                    }
                }
                if (!thin_svd_real_f32(m, n, M, U, S, Vt, svd_w)) return 1u;
            } else {
                for (uint32_t s1 = 0u; s1 < P; s1++) {
                    for (uint32_t al = 0u; al < dl; al++) {
                        for (uint32_t s2 = 0u; s2 < P; s2++) {
                            const float *src = theta +
                                               (size_t)(s1 * P + s2) * c2 +
                                               (size_t)al * chi;
                            for (uint32_t ar = 0u; ar < dr; ar++) {
                                M[(size_t)(s2 * dr + ar) * m +
                                  (size_t)(s1 * dl + al)] = src[ar];
                            }
                        }
                    }
                }
                if (!thin_svd_real_f32(n, m, M, heff_w, S, w_buf, svd_w)) {
                    return 1u;
                }
                for (uint32_t r = 0u; r < m; r++) {
                    for (uint32_t c = 0u; c < m; c++) {
                        U[(size_t)r * m + c] = w_buf[(size_t)c * m + r];
                    }
                }
                for (uint32_t r = 0u; r < m; r++) {
                    for (uint32_t c = 0u; c < n; c++) {
                        Vt[(size_t)r * n + c] = heff_w[(size_t)c * m + r];
                    }
                }
            }
            if (ent_out != NULL) ent_out[i] = compute_vn_entropy(S, k_svd);
            double disc_tmp = 0.0;
            const uint32_t rk =
                choose_trunc_rank(S, k_svd, chi, desc->cutoff, &disc_tmp);
            double ss = 0.0;
            for (uint32_t k = 0u; k < rk; k++) ss += (double)S[k] * (double)S[k];
            const float sn = (ss > 0.0) ? (float)sqrt(ss) : 1.0f;

            // Leftward move: A_i = U * S, B_{i+1} = Vt (right-isometric!).
            memset(Ai, 0, site_sz * sizeof(float));
            memset(Aj, 0, site_sz * sizeof(float));
            for (uint32_t k = 0u; k < rk; k++) {
                const float sk = S[k] / sn;
                for (uint32_t s1 = 0u; s1 < P; s1++) {
                    for (uint32_t al = 0u; al < dl; al++) {
                        Ai[(size_t)s1 * c2 + (size_t)al * chi + k] =
                            U[(size_t)(s1 * dl + al) * k_svd + k] * sk;
                    }
                }
                for (uint32_t s2 = 0u; s2 < P; s2++) {
                    float *dst = Aj + (size_t)s2 * c2 + (size_t)k * chi;
                    const float *src = Vt + (size_t)k * n + (size_t)s2 * dr;
                    memcpy(dst, src, (size_t)dr * sizeof(float));
                }
            }
            r_dim[i + 1u] = rk;
            if (i > 0u) {
                dmrg_update_right_env(
                    P, chi, dw, rk, dr, dw, (i + 2u == L) ? 1u : dw,
                    Renv + (size_t)(i + 2u) * env_sz,
                    mpo_b + (size_t)(i + 1u) * mpo_site, Aj,
                    Renv + (size_t)(i + 1u) * env_sz, M, heff_w);
            }
        }
        if (sw_e_out != NULL) sw_e_out[sw] = last_energy;
    }

    if (!isfinite(last_energy)) return 1u;
    *e_out = last_energy;
    return 0u;
}

typedef struct dmrg_job {
    const bm_tns_dmrg_desc *d;
    const float *psi_in, *mpo;
    float *psi_out, *e_out, *sw_e, *ent;
    uint32_t b0, b1, nt;
    float *scratch;
    size_t per_thread_floats;
    _Atomic uint32_t err;
} dmrg_job;

static void dmrg_worker(void *ctx, uint32_t tid)
{
    dmrg_job *J = (dmrg_job *)ctx;
    const bm_tns_dmrg_desc *d = J->d;
    const int mb = (d->flags & BM_TNS_FLAG_MPO_BATCHED) != 0u;
    const size_t chain_f = (size_t)d->L * d->d * d->chi * d->chi;
    const size_t mpo_f = (size_t)d->L * d->dw * d->dw * d->d * d->d;
    float *work = J->scratch + (size_t)tid * J->per_thread_floats;
    const uint32_t n = J->b1 - J->b0;
    const uint32_t lo = J->b0 + (uint32_t)(((uint64_t)n * tid) / J->nt);
    const uint32_t hi = J->b0 + (uint32_t)(((uint64_t)n * (tid + 1u)) / J->nt);
    uint32_t eb = 0u;
    for (uint32_t b = lo; b < hi; b++) {
        eb |= cpu_dmrg_chain(
            d, J->psi_in + (size_t)b * chain_f,
            mb ? J->mpo + (size_t)b * mpo_f : J->mpo,
            J->psi_out + (size_t)b * chain_f,
            J->e_out + (size_t)(b - J->b0),
            J->sw_e ? J->sw_e + (size_t)(b - J->b0) * d->n_sweeps : NULL,
            J->ent ? J->ent + (size_t)(b - J->b0) * (d->L - 1u) : NULL, work);
    }
    if (eb != 0u) atomic_fetch_or_explicit(&J->err, eb, memory_order_relaxed);
}

__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_dmrg_range(const bm_tns_dmrg_desc *d, const float *psi_in,
                      const float *mpo, float *psi_out, float *e_out,
                      float *sw_e, float *ent, uint32_t b0, uint32_t b1,
                      uint32_t req_threads)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t lanc_k =
        d->lanczos_iters ? d->lanczos_iters : BM_TNS_DEFAULT_LANCZOS;
    const size_t c2 = (size_t)d->chi * d->chi;
    const size_t env_sz = (size_t)d->dw * c2;
    const size_t th_sz = (size_t)d->d * d->d * c2;
    const size_t max_d = (size_t)d->d * d->chi;
    const size_t per_t = 2u * ((size_t)d->L + 1u) * env_sz +
                         ((size_t)lanc_k + 2u) * th_sz +
                         2u * (size_t)d->dw * th_sz + 4u * max_d * max_d +
                         8u * max_d + 64u;
    const uint32_t nt = resolve_threads(req_threads, b1 - b0, 1u);
    int slot = -1;
    float *sc = (float *)tns_scratch_get((size_t)nt * per_t * sizeof(float), &slot);
    if (sc == NULL) return BM_ERR_MEMORY;
    dmrg_job job = {.d = d,
                    .psi_in = psi_in,
                    .mpo = mpo,
                    .psi_out = psi_out,
                    .e_out = e_out,
                    .sw_e = sw_e,
                    .ent = ent,
                    .b0 = b0,
                    .b1 = b1,
                    .nt = nt,
                    .scratch = sc,
                    .per_thread_floats = per_t,
                    .err = 0u};
    if (nt <= 1u) {
        dmrg_worker(&job, 0u);
    } else {
        bm_sme_pool_run(dmrg_worker, &job, nt);
    }
    tns_scratch_put(sc, slot);
    return err_bits_to_status(atomic_load_explicit(&job.err, memory_order_relaxed));
}

bm_status bm_cpu_tns_dmrg_sweep_f32(const bm_tns_dmrg_desc *desc,
                                    const float *psi_in, const float *mpo,
                                    float *psi_out, float *energy_out,
                                    float *sweep_energies_out,
                                    float *entropy_out,
                                    const bm_tns_params *params,
                                    bm_tns_info *info)
{
    if (bm_tns_dmrg_desc_check(desc) != BM_OK ||
        bm_tns_params_check(params) != BM_OK) {
        return BM_ERR_ARG;
    }
    if (psi_in == NULL || mpo == NULL || psi_out == NULL ||
        energy_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t mps_b =
        (size_t)desc->batch * desc->L * desc->d * desc->chi * desc->chi * 4u;
    const size_t mpo_b =
        ((desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u) *
        desc->L * desc->dw * desc->dw * desc->d * desc->d * 4u;
    const ptr_range ins[2] = {{psi_in, mps_b}, {mpo, mpo_b}};
    const ptr_range outs[4] = {
        {psi_out, mps_b},
        {energy_out, (size_t)desc->batch * 4u},
        {sweep_energies_out,
         sweep_energies_out ? (size_t)desc->batch * desc->n_sweeps * 4u : 0u},
        {entropy_out,
         entropy_out ? (size_t)desc->batch * (desc->L - 1u) * 4u : 0u}};
    if (check_ptr_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    const uint32_t req = params ? params->threads : 0u;
    bm_status st = bm_tns_cpu_dmrg_range(desc, psi_in, mpo, psi_out, energy_out,
                                         sweep_energies_out, entropy_out, 0u,
                                         desc->batch, req);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->batch;
        st = bm_tns_stats_f32(psi_out, mps_b / 4u, 0, &info->output_rms,
                              &info->output_peak);
        if (st != BM_OK) return st;
        double es = 0.0;
        for (uint32_t b = 0u; b < desc->batch; b++) es += (double)energy_out[b];
        info->aux_value = es / (double)desc->batch;
    }
    return BM_OK;
}
