// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/gp.h>
#include <baremetal/lapack.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define GP_CPU_SCRATCH_SLOTS 4u
#define GP_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define GP_MAX_ELEMS ((size_t)1u << 30)

#define GP_SQRT3_F 1.7320508075688772935f
#define GP_SQRT5_F 2.2360679774997896964f
#define GP_FIVE_THIRDS_F 1.6666666666666666667f
#define GP_INV_SQRT2_F 0.7071067811865475244f
#define GP_INV_SQRTPI_F 0.5641895835477562869f
#define GP_INV_SQRT2PI_F 0.3989422804014326779f
#define GP_HALF_LOG_2PI_F 0.9189385332046727418f
#define GP_LOG_2PI_D 1.8378770664093454836
#define GP_LOG_EI_ZERO_SENTINEL (-1e30f)

#define GP_DEFAULT_CG_ITERS 64u
#define GP_DEFAULT_CG_TOL 1e-4f
#define GP_DEFAULT_ACQ_MC 64u
#define GP_SGM_MAX_NORM2 1024.0f

static pthread_once_t g_gp_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_gp_pcores = 1u;

static void detect_gp_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_GP_MAX_THREADS) {
        cores = BM_GP_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_gp_pcores = cores;
}

static uint32_t gp_pcores(void)
{
    pthread_once(&g_gp_pcores_once, detect_gp_pcores);
    return g_gp_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? gp_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
    }
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) {
            cap = 1u;
        }
        if ((uint64_t)n > cap) {
            n = (uint32_t)cap;
        }
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

// ---------------------------------------------------------------------------
// Bounded CPU Scratch Cache (<= 32 MiB Total, __attribute__((destructor)))
// ---------------------------------------------------------------------------

typedef struct gp_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} gp_scratch_slot;

static pthread_mutex_t g_gp_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static gp_scratch_slot g_gp_scratch[GP_CPU_SCRATCH_SLOTS];
static size_t g_gp_scratch_total_cap = 0u;

static void *gp_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= GP_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_gp_scratch_lock);
        for (uint32_t i = 0u; i < GP_CPU_SCRATCH_SLOTS; i++) {
            if (!g_gp_scratch[i].in_use && g_gp_scratch[i].cap >= bytes) {
                g_gp_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_gp_scratch[i].ptr;
                pthread_mutex_unlock(&g_gp_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < GP_CPU_SCRATCH_SLOTS; i++) {
            if (!g_gp_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_gp_scratch[i].cap;
                if (g_gp_scratch_total_cap - cur_cap + new_cap <=
                    GP_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_gp_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_gp_scratch_lock);
                        return NULL;
                    }
                    g_gp_scratch_total_cap =
                        g_gp_scratch_total_cap - cur_cap + new_cap;
                    g_gp_scratch[i].ptr = np;
                    g_gp_scratch[i].cap = new_cap;
                    g_gp_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_gp_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_gp_scratch_lock);
    }
    return malloc(bytes);
}

static void gp_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_gp_scratch_lock);
        g_gp_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_gp_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_gp_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_gp_scratch_lock);
    for (uint32_t i = 0u; i < GP_CPU_SCRATCH_SLOTS; i++) {
        free(g_gp_scratch[i].ptr);
        g_gp_scratch[i].ptr = NULL;
        g_gp_scratch[i].cap = 0u;
        g_gp_scratch[i].in_use = 0;
    }
    g_gp_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_gp_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, & Descriptor Validation
// ---------------------------------------------------------------------------

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int ranges_overlap(const void *a, size_t ab, const void *b,
                                 size_t bb)
{
    if (a == NULL || b == NULL || ab == 0u || bb == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) {
        return (ub - ua) < ab;
    }
    return (ua - ub) < bb;
}

typedef struct ptr_range {
    const void *p;
    size_t n;
} ptr_range;

static int check_all_overlaps(const ptr_range *outs, size_t n_outs,
                              const ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].p == NULL || outs[i].n == 0u) {
            continue;
        }
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ranges_overlap(outs[i].p, outs[i].n, outs[j].p, outs[j].n)) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ranges_overlap(outs[i].p, outs[i].n, ins[j].p, ins[j].n)) {
                return 1;
            }
        }
    }
    return 0;
}

static inline int valid_kernel_type(bm_gp_kernel_type t)
{
    return t >= BM_GP_KERNEL_RBF && t <= BM_GP_KERNEL_RQ;
}

static inline int valid_sgpr_method(bm_gp_sgpr_method m)
{
    return m == BM_GP_SGPR_VFE || m == BM_GP_SGPR_FITC;
}

static inline int valid_acq_type(bm_gp_acq_type t)
{
    return t >= BM_GP_ACQ_EI && t <= BM_GP_ACQ_QEI;
}

static inline int neon_any_nonfinite(float32x4_t v)
{
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t eq = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_m), exp_m);
    return vmaxvq_u32(eq) != 0u;
}

bm_status bm_gp_params_check(const bm_gp_params *params, uint32_t allowed_flags)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_GP_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~allowed_flags) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_gp_kernel_params_check(const bm_gp_kernel_params *kp,
                                    int require_pos_noise)
{
    if (kp == NULL) {
        return BM_ERR_ARG;
    }
    if (!valid_kernel_type(kp->type)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(kp->signal_std) || !isfinite(kp->lengthscale) ||
        !isfinite(kp->noise_std) || !isfinite(kp->rq_alpha)) {
        return BM_ERR_NONFINITE;
    }
    if (kp->signal_std <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const float sf2 = kp->signal_std * kp->signal_std;
    if (!isfinite(sf2) || sf2 <= 0.0f || !isfinite(1.0f / kp->signal_std)) {
        return BM_ERR_RANGE;
    }
    if (kp->lengthscale <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const float inv_l = 1.0f / kp->lengthscale;
    const float inv_l2 = inv_l * inv_l;
    if (!isfinite(inv_l) || !isfinite(inv_l2) || inv_l2 <= 0.0f) {
        return BM_ERR_RANGE;
    }
    if (kp->noise_std < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (require_pos_noise && kp->noise_std <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const float sn2 = kp->noise_std * kp->noise_std;
    if (!isfinite(sn2)) {
        return BM_ERR_RANGE;
    }
    if (require_pos_noise && (sn2 <= 0.0f || !isfinite(1.0f / sn2))) {
        return BM_ERR_RANGE;
    }
    if (kp->type == BM_GP_KERNEL_RQ) {
        if (kp->rq_alpha <= 0.0f) {
            return BM_ERR_RANGE;
        }
        const float two_a = 2.0f * kp->rq_alpha;
        if (!isfinite(two_a) || !isfinite(1.0f / two_a)) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_gp_kernel_desc_check(const bm_gp_kernel_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_GP_KERNEL_SYMMETRIC | BM_GP_KERNEL_UPPER_ONLY;
    if ((desc->flags & ~allowed) != 0u) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & BM_GP_KERNEL_UPPER_ONLY) != 0u &&
        (desc->flags & BM_GP_KERNEL_SYMMETRIC) == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n == 0u || desc->m == 0u || desc->d == 0u) {
        return BM_ERR_EMPTY;
    }
    if (desc->d > BM_GP_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    if ((desc->flags & BM_GP_KERNEL_SYMMETRIC) != 0u && desc->n != desc->m) {
        return BM_ERR_ARG;
    }
    size_t nm = 0u, nd = 0u, md = 0u, kbytes = 0u;
    if (mul_ovf_sz(desc->n, desc->m, &nm) || nm > GP_MAX_ELEMS ||
        mul_ovf_sz(nm, sizeof(float), &kbytes) ||
        mul_ovf_sz(desc->n, desc->d, &nd) || nd > GP_MAX_ELEMS ||
        mul_ovf_sz(desc->m, desc->d, &md) || md > GP_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    return bm_gp_kernel_params_check(&desc->kernel, 0);
}

bm_status bm_gp_mvm_desc_check(const bm_gp_mvm_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n == 0u || desc->d == 0u || desc->r == 0u) {
        return BM_ERR_EMPTY;
    }
    if (desc->d > BM_GP_MAX_DIM || desc->r > BM_GP_MAX_MVM_RHS) {
        return BM_ERR_RANGE;
    }
    size_t nd = 0u, nr = 0u, dummy = 0u;
    if (mul_ovf_sz(desc->n, desc->d, &nd) || nd > GP_MAX_ELEMS ||
        mul_ovf_sz(nd, sizeof(float), &dummy) ||
        mul_ovf_sz(desc->n, desc->r, &nr) || nr > GP_MAX_ELEMS ||
        mul_ovf_sz(nr, sizeof(float), &dummy)) {
        return BM_ERR_RANGE;
    }
    return bm_gp_kernel_params_check(&desc->kernel, 0);
}

bm_status bm_gp_fit_desc_check(const bm_gp_fit_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n == 0u || desc->d == 0u) {
        return BM_ERR_EMPTY;
    }
    if (desc->d > BM_GP_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    size_t nn = 0u, nd = 0u, dummy = 0u;
    if (mul_ovf_sz(desc->n, desc->n, &nn) || nn > GP_MAX_ELEMS ||
        mul_ovf_sz(nn, sizeof(float), &dummy) ||
        mul_ovf_sz(desc->n, desc->d, &nd) || nd > GP_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    return bm_gp_kernel_params_check(&desc->kernel, 0);
}

bm_status bm_gp_predict_desc_check(const bm_gp_predict_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_GP_PREDICT_OBS_VAR) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_train == 0u || desc->n_test == 0u || desc->d == 0u) {
        return BM_ERR_EMPTY;
    }
    if (desc->d > BM_GP_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    size_t nn = 0u, nt = 0u, nd = 0u, mtd = 0u, dummy = 0u;
    if (mul_ovf_sz(desc->n_train, desc->n_train, &nn) || nn > GP_MAX_ELEMS ||
        mul_ovf_sz(nn, sizeof(float), &dummy) ||
        mul_ovf_sz(desc->n_test, desc->n_train, &nt) || nt > GP_MAX_ELEMS ||
        mul_ovf_sz(desc->n_train, desc->d, &nd) || nd > GP_MAX_ELEMS ||
        mul_ovf_sz(desc->n_test, desc->d, &mtd) || mtd > GP_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    return bm_gp_kernel_params_check(&desc->kernel, 0);
}

bm_status bm_gp_sgpr_desc_check(const bm_gp_sgpr_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u || !valid_sgpr_method(desc->method)) {
        return BM_ERR_ARG;
    }
    if (desc->n == 0u || desc->m == 0u || desc->d == 0u) {
        return BM_ERR_EMPTY;
    }
    if (desc->d > BM_GP_MAX_DIM || desc->m > BM_GP_MAX_SGPR_M) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->jitter)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->jitter < 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t nd = 0u, md = 0u, mm = 0u, dummy = 0u;
    if (mul_ovf_sz(desc->n, desc->d, &nd) || nd > GP_MAX_ELEMS ||
        mul_ovf_sz(nd, sizeof(float), &dummy) ||
        mul_ovf_sz(desc->m, desc->d, &md) || md > GP_MAX_ELEMS ||
        mul_ovf_sz(desc->m, desc->m, &mm) || mm > GP_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    return bm_gp_kernel_params_check(&desc->kernel, 1);
}

bm_status bm_gp_sgpr_predict_desc_check(const bm_gp_sgpr_predict_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_GP_PREDICT_OBS_VAR) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->m == 0u || desc->n_test == 0u || desc->d == 0u) {
        return BM_ERR_EMPTY;
    }
    if (desc->d > BM_GP_MAX_DIM || desc->m > BM_GP_MAX_SGPR_M) {
        return BM_ERR_RANGE;
    }
    size_t md = 0u, td = 0u, mm = 0u, dummy = 0u;
    if (mul_ovf_sz(desc->m, desc->d, &md) || md > GP_MAX_ELEMS ||
        mul_ovf_sz(desc->n_test, desc->d, &td) || td > GP_MAX_ELEMS ||
        mul_ovf_sz(td, sizeof(float), &dummy) ||
        mul_ovf_sz(desc->m, desc->m, &mm) || mm > GP_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    return bm_gp_kernel_params_check(&desc->kernel, 0);
}

bm_status bm_gp_cg_desc_check(const bm_gp_cg_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n == 0u || desc->d == 0u || desc->r == 0u) {
        return BM_ERR_EMPTY;
    }
    if (desc->d > BM_GP_MAX_DIM || desc->r > BM_GP_MAX_MVM_RHS ||
        desc->precond_rank > BM_GP_MAX_PRECOND_RANK ||
        desc->max_iters > BM_GP_MAX_CG_ITERS) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t nd = 0u, nr = 0u, dummy = 0u;
    if (mul_ovf_sz(desc->n, desc->d, &nd) || nd > GP_MAX_ELEMS ||
        mul_ovf_sz(nd, sizeof(float), &dummy) ||
        mul_ovf_sz(desc->n, desc->r, &nr) || nr > GP_MAX_ELEMS ||
        mul_ovf_sz(nr, sizeof(float), &dummy)) {
        return BM_ERR_RANGE;
    }
    const int need_pos_noise = (desc->precond_rank > 0u) ? 1 : 0;
    return bm_gp_kernel_params_check(&desc->kernel, need_pos_noise);
}

bm_status bm_gp_acq_desc_check(const bm_gp_acq_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_GP_ACQ_MINIMIZE) != 0u ||
        !valid_acq_type(desc->type)) {
        return BM_ERR_ARG;
    }
    if (desc->n_cand == 0u) {
        return BM_ERR_EMPTY;
    }
    if (!isfinite(desc->f_best) || !isfinite(desc->xi) ||
        !isfinite(desc->ucb_kappa)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->xi < 0.0f || desc->ucb_kappa < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (desc->type == BM_GP_ACQ_QEI) {
        if (desc->q == 0u || desc->q > BM_GP_MAX_Q) {
            return BM_ERR_RANGE;
        }
        if (desc->n_mc > BM_GP_MAX_MC) {
            return BM_ERR_RANGE;
        }
    } else {
        if (desc->q != 1u) {
            return BM_ERR_ARG;
        }
    }
    size_t qq = 0u, tot = 0u, bytes = 0u;
    if (mul_ovf_sz(desc->q, desc->q, &qq) ||
        mul_ovf_sz(desc->n_cand, qq, &tot) || tot > GP_MAX_ELEMS ||
        mul_ovf_sz(tot, sizeof(float), &bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Fast Accurate Scalar & NEON Math Helpers (Matches Metal GPU < 1.5 ULP)
// ---------------------------------------------------------------------------

static inline float gp_exp_f32(float x)
{
    uint32_t xi;
    memcpy(&xi, &x, sizeof xi);
    uint32_t ax = xi & 0x7FFFFFFFu;
    if (ax < 0x42AD47AEu) {
        float k = rintf(x * 1.4426950408889634f);
        float r = fmaf(-k, 0.693145751953125f, x);
        r = fmaf(-k, 1.428606765330187045e-6f, r);
        float r2 = r * r;
        float p23 = fmaf(0x1.5554dep-3f, r, 0x1.000000p-1f);
        float p45 = fmaf(0x1.120b66p-7f, r, 0x1.5554b8p-5f);
        float poly =
            fmaf(r2, fmaf(r2, fmaf(0x1.6d7580p-10f, r2, p45), p23), r);
        int32_t ki = (int32_t)k;
        uint32_t sb = (uint32_t)((ki + 127) << 23);
        float s;
        memcpy(&s, &sb, sizeof s);
        return fmaf(poly, s, s);
    }
    if (ax > 0x7F800000u) {
        return x;
    }
    if (x >= 88.72283935546875f) {
        return INFINITY;
    }
    if (x <= -87.3365478515625f) {
        return 0.0f;
    }
    return expf(x);
}

static inline float32x4_t gp_exp_neg4_neon(float32x4_t x)
{
    // x <= 0.0f finite (all stationary kernel exponents are non-positive).
    const float32x4_t lo = vdupq_n_f32(-87.3365478515625f);
    uint32x4_t zero_mask = vcleq_f32(x, lo);
    float32x4_t xc = vmaxq_f32(x, lo);
    float32x4_t k = vrndnq_f32(vmulq_n_f32(xc, 1.4426950408889634f));
    float32x4_t r = vfmsq_n_f32(xc, k, 0.693145751953125f);
    r = vfmsq_n_f32(r, k, 1.428606765330187045e-6f);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p23 =
        vfmaq_f32(vdupq_n_f32(0x1.000000p-1f), vdupq_n_f32(0x1.5554dep-3f), r);
    float32x4_t p45 =
        vfmaq_f32(vdupq_n_f32(0x1.5554b8p-5f), vdupq_n_f32(0x1.120b66p-7f), r);
    float32x4_t t = vfmaq_f32(p45, vdupq_n_f32(0x1.6d7580p-10f), r2);
    t = vfmaq_f32(p23, r2, t);
    float32x4_t poly = vfmaq_f32(r, r2, t);
    int32x4_t ki = vcvtq_s32_f32(k);
    int32x4_t sb = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    float32x4_t s = vreinterpretq_f32_s32(sb);
    float32x4_t res = vfmaq_f32(s, poly, s);
    return vbslq_f32(zero_mask, vdupq_n_f32(0.0f), res);
}

static inline float gp_log_f32(float x)
{
    uint32_t xi;
    memcpy(&xi, &x, sizeof xi);
    uint32_t ax = xi & 0x7FFFFFFFu;
    if (ax == 0u) return -INFINITY;
    if (ax > 0x7F800000u) return x;
    if ((xi & 0x80000000u) != 0u) return NAN;
    if (xi == 0x7F800000u) return INFINITY;
    int32_t e_bias = 0;
    if (xi < 0x00800000u) {
        uint32_t sh = (uint32_t)__builtin_clz(xi) - 8u;
        xi = ((xi << sh) & 0x007FFFFFu) | 0x3F800000u;
        e_bias = -126 - (int32_t)sh;
    }
    uint32_t tmp = xi - 0x3F3504F3u;
    int32_t e = ((int32_t)tmp >> 23) + e_bias;
    uint32_t mb = (tmp & 0x007FFFFFu) + 0x3F3504F3u;
    float m;
    memcpy(&m, &mb, sizeof m);
    float r = m - 1.0f;
    float r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;
    float p0 = fmaf(0x1.555548p-2f, r, -0x1.fffffep-2f);
    float p1 = fmaf(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);
    float p2 = fmaf(0x1.22463ep-3f, r, -0x1.548f8cp-3f);
    float p3 = fmaf(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);
    float poly = r2 * fmaf(r8, -0x1.4a4e3cp-4f,
                           fmaf(r4, fmaf(r2, p3, p2), fmaf(r2, p1, p0)));
    float ef = (float)e;
    float lo = fmaf(ef, 1.428606765330187045e-6f, poly);
    float a = ef * 0.693145751953125f;
    float s = a + r;
    float v = s - a;
    float err = (a - (s - v)) + (r - v);
    return s + (err + lo);
}

static inline float gp_norm_cdf_f32(float x)
{
    if (!isfinite(x)) {
        return isnan(x) ? x : (x > 0.0f ? 1.0f : 0.0f);
    }
    float a = fabsf(x) * GP_INV_SQRT2_F;
    if (a <= 0.92f) {
        float u = a * a, u2 = u * u, u4 = u2 * u2;
        float p01 = fmaf(0x1.ce2e24p-4f, u, -0x1.812744p-2f);
        float p23 = fmaf(0x1.54df1cp-8f, u, -0x1.b810e8p-6f);
        float p45 = fmaf(0x1.5f958ep-14f, u, -0x1.ab1074p-11f);
        float pu = fmaf(u4, p45, fmaf(u2, p23, p01));
        float erf_a = fmaf(a, fmaf(u, pu, 0x1.06eba8p-3f), a);
        return (x >= 0.0f) ? fmaf(0.5f, erf_a, 0.5f)
                           : fmaf(-0.5f, erf_a, 0.5f);
    }
    if (a < 4.0f) {
        float t = a - 2.0f, t2 = t * t, t4 = t2 * t2;
        float q01 = fmaf(-0x1.ac325cp-2f, t, -0x1.5d6ccap+0f);
        float q23 = fmaf(-0x1.0dc22ap-6f, t, 0x1.385108p-4f);
        float q45 = fmaf(-0x1.80730cp-11f, t, 0x1.d40a0ap-9f);
        float q67 = fmaf(-0x1.4d8b60p-16f, t, 0x1.1bd014p-13f);
        float ql = fmaf(
            t4, fmaf(t4, 0x1.b93140p-20f, fmaf(t2, q67, q45)),
            fmaf(t2, q23, q01));
        float a2_hi = a * a;
        float a2_lo = fmaf(a, a, -a2_hi);
        float ex = gp_exp_f32(ql - a2_hi);
        float erfc_a = fmaf(-ex, a2_lo, ex);
        return (x >= 0.0f) ? fmaf(-0.5f, erfc_a, 1.0f) : (0.5f * erfc_a);
    }
    if (a < 9.30f) {
        float cf = a + 3.0f / a;
        cf = a + 2.5f / cf;
        cf = a + 2.0f / cf;
        cf = a + 1.5f / cf;
        cf = a + 1.0f / cf;
        cf = a + 0.5f / cf;
        float a2_hi = a * a;
        float a2_lo = fmaf(a, a, -a2_hi);
        float ex = gp_exp_f32(-a2_hi);
        ex = fmaf(-ex, a2_lo, ex);
        float erfc_a = (GP_INV_SQRTPI_F * ex) / cf;
        return (x >= 0.0f) ? fmaf(-0.5f, erfc_a, 1.0f) : (0.5f * erfc_a);
    }
    return (x >= 0.0f) ? 1.0f : 0.0f;
}

static inline float gp_log_h_f32(float z)
{
    if (z > -3.0f) {
        float phi = GP_INV_SQRT2PI_F * gp_exp_f32(-0.5f * z * z);
        float h = fmaf(z, gp_norm_cdf_f32(z), phi);
        return gp_log_f32(h > 1e-38f ? h : 1e-38f);
    }
    float t = -z;
    float log_denom;
    if (t > 1e15f) {
        log_denom = 2.0f * gp_log_f32(t);
    } else {
        int top = (t > 10.0f) ? 7 : 19;
        float cf = t + (float)(top + 1) / t;
        for (int k = top; k >= 2; k--) {
            cf = t + (float)k / cf;
        }
        log_denom = gp_log_f32(fmaf(t, cf, 1.0f));
    }
    return (-0.5f * t * t) - GP_HALF_LOG_2PI_F - log_denom;
}

// Bit-exact Philox4x32-10 + Box-Muller matching Metal GPU.
static inline float gp_bm_log_f1(float x)
{
    uint32_t xi;
    memcpy(&xi, &x, sizeof xi);
    uint32_t tmp = xi - 0x3F3504F3u;
    int32_t e = (int32_t)tmp >> 23;
    uint32_t mb = (tmp & 0x007FFFFFu) + 0x3F3504F3u;
    float m;
    memcpy(&m, &mb, sizeof m);
    float r = m - 1.0f;
    float r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;
    float p0 = fmaf(0x1.555548p-2f, r, -0x1.fffffep-2f);
    float p1 = fmaf(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);
    float p2 = fmaf(0x1.22463ep-3f, r, -0x1.548f8cp-3f);
    float p3 = fmaf(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);
    float poly = r2 * fmaf(r8, -0x1.4a4e3cp-4f,
                           fmaf(r4, fmaf(r2, p3, p2), fmaf(r2, p1, p0)));
    float ef = (float)e;
    float lo = fmaf(ef, 1.428606765330187045e-6f, poly);
    return fmaf(ef, 0.693145751953125f, r + lo);
}

static inline void gp_bm_sincospi2(float u, float *sn, float *cs)
{
    float u4 = u * 4.0f;
    float qf = rintf(u4);
    uint32_t q = (uint32_t)(int32_t)qf;
    float t = u4 - qf;
    float t2 = t * t, t4 = t2 * t2;
    float s01 = fmaf(t2, -0x1.4abbcep-1f, 0x1.921fb6p+0f);
    float s23 = fmaf(t2, -0x1.32ca9ep-8f, 0x1.466bbap-4f);
    float sr = t * fmaf(t4, fmaf(t4, 0x1.4bc87ap-13f, s23), s01);
    float c01 = fmaf(t2, 0x1.03c1f0p-2f, -0x1.3bd3ccp+0f);
    float c23 = fmaf(t2, 0x1.e1ece8p-11f, -0x1.55d3c2p-6f);
    float cr = fmaf(t2, fmaf(t4, fmaf(t4, -0x1.a20280p-16f, c23), c01), 1.0f);
    int sw = (q & 1u) != 0u;
    uint32_t s_neg = (q & 2u) << 30;
    uint32_t c_neg = ((q + 1u) & 2u) << 30;
    float sv = sw ? cr : sr;
    float cv = sw ? sr : cr;
    uint32_t sb, cb;
    memcpy(&sb, &sv, sizeof sb);
    memcpy(&cb, &cv, sizeof cb);
    sb ^= s_neg;
    cb ^= c_neg;
    memcpy(sn, &sb, sizeof sb);
    memcpy(cs, &cb, sizeof cb);
}

static inline void gp_philox_normals4(uint32_t c0, uint32_t c1, uint32_t tag,
                                      uint32_t k0, uint32_t k1, float out[4])
{
    uint32_t c2 = tag, c3 = 0u;
    for (int s = 0; s < 10; s++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    float u0 = fmaf((float)(c0 >> 9), 0x1.0p-23f, 0x1.0p-24f);
    float u1 = fmaf((float)(c1 >> 9), 0x1.0p-23f, 0x1.0p-24f);
    float u2 = fmaf((float)(c2 >> 9), 0x1.0p-23f, 0x1.0p-24f);
    float u3 = fmaf((float)(c3 >> 9), 0x1.0p-23f, 0x1.0p-24f);
    float r0 = sqrtf(-2.0f * gp_bm_log_f1(u0));
    float r1 = sqrtf(-2.0f * gp_bm_log_f1(u2));
    float s0, cs0, s1, cs1;
    gp_bm_sincospi2(u1, &s0, &cs0);
    gp_bm_sincospi2(u3, &s1, &cs1);
    out[0] = r0 * cs0;
    out[1] = r0 * s0;
    out[2] = r1 * cs1;
    out[3] = r1 * s1;
}

// ---------------------------------------------------------------------------
// Kernel Evaluation (Scalar & 4-Wide NEON) + Analytic psi(r^2)
// ---------------------------------------------------------------------------

static inline float eval_kernel_f32(bm_gp_kernel_type type, float r2,
                                    float sf2, float rq_alpha,
                                    float inv_2alpha)
{
    if (r2 <= 0.0f) {
        return sf2;
    }
    switch (type) {
    case BM_GP_KERNEL_RBF:
        return sf2 * gp_exp_f32(-0.5f * r2);
    case BM_GP_KERNEL_MATERN12:
        return sf2 * gp_exp_f32(-sqrtf(r2));
    case BM_GP_KERNEL_MATERN32: {
        float u = GP_SQRT3_F * sqrtf(r2);
        return sf2 * (1.0f + u) * gp_exp_f32(-u);
    }
    case BM_GP_KERNEL_MATERN52: {
        float u = GP_SQRT5_F * sqrtf(r2);
        float poly = fmaf(GP_FIVE_THIRDS_F, r2, 1.0f + u);
        return sf2 * poly * gp_exp_f32(-u);
    }
    case BM_GP_KERNEL_RQ: {
        float t = fmaf(r2, inv_2alpha, 1.0f);
        return sf2 * gp_exp_f32(-rq_alpha * gp_log_f32(t));
    }
    }
    return 0.0f;
}

static inline void eval_kernel_and_psi_f32(bm_gp_kernel_type type, float r2,
                                           float sf2, float rq_alpha,
                                           float inv_2alpha, float *k_out,
                                           float *psi_out)
{
    if (r2 <= 0.0f) {
        *k_out = sf2;
        *psi_out = 0.0f;
        return;
    }
    switch (type) {
    case BM_GP_KERNEL_RBF: {
        float kv = sf2 * gp_exp_f32(-0.5f * r2);
        *k_out = kv;
        *psi_out = kv;
        return;
    }
    case BM_GP_KERNEL_MATERN12: {
        float r = sqrtf(r2);
        float kv = sf2 * gp_exp_f32(-r);
        *k_out = kv;
        *psi_out = (r > 1e-12f) ? (kv / r) : 0.0f;
        return;
    }
    case BM_GP_KERNEL_MATERN32: {
        float u = GP_SQRT3_F * sqrtf(r2);
        float ex = sf2 * gp_exp_f32(-u);
        *k_out = (1.0f + u) * ex;
        *psi_out = 3.0f * ex;
        return;
    }
    case BM_GP_KERNEL_MATERN52: {
        float u = GP_SQRT5_F * sqrtf(r2);
        float ex = sf2 * gp_exp_f32(-u);
        *k_out = fmaf(GP_FIVE_THIRDS_F, r2, 1.0f + u) * ex;
        *psi_out = GP_FIVE_THIRDS_F * (1.0f + u) * ex;
        return;
    }
    case BM_GP_KERNEL_RQ: {
        float t = fmaf(r2, inv_2alpha, 1.0f);
        float kv = sf2 * gp_exp_f32(-rq_alpha * gp_log_f32(t));
        *k_out = kv;
        *psi_out = kv / t;
        return;
    }
    }
    *k_out = 0.0f;
    *psi_out = 0.0f;
}

static inline float32x4_t eval_kernel4_neon(bm_gp_kernel_type type,
                                            float32x4_t r2, float sf2,
                                            float rq_alpha, float inv_2alpha)
{
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    r2 = vmaxq_f32(r2, zero);
    if (type == BM_GP_KERNEL_RBF) {
        return vmulq_n_f32(gp_exp_neg4_neon(vmulq_n_f32(r2, -0.5f)), sf2);
    }
    if (type == BM_GP_KERNEL_MATERN52) {
        float32x4_t u = vmulq_n_f32(vsqrtq_f32(r2), GP_SQRT5_F);
        float32x4_t poly =
            vfmaq_n_f32(vaddq_f32(one, u), r2, GP_FIVE_THIRDS_F);
        float32x4_t ex = gp_exp_neg4_neon(vnegq_f32(u));
        return vmulq_n_f32(vmulq_f32(poly, ex), sf2);
    }
    if (type == BM_GP_KERNEL_MATERN32) {
        float32x4_t u = vmulq_n_f32(vsqrtq_f32(r2), GP_SQRT3_F);
        float32x4_t ex = gp_exp_neg4_neon(vnegq_f32(u));
        return vmulq_n_f32(vmulq_f32(vaddq_f32(one, u), ex), sf2);
    }
    if (type == BM_GP_KERNEL_MATERN12) {
        float32x4_t r = vsqrtq_f32(r2);
        return vmulq_n_f32(gp_exp_neg4_neon(vnegq_f32(r)), sf2);
    }
    // Rational Quadratic
    float tmp[4];
    vst1q_f32(tmp, r2);
    for (int i = 0; i < 4; i++) {
        tmp[i] = eval_kernel_f32(BM_GP_KERNEL_RQ, tmp[i], sf2, rq_alpha,
                                 inv_2alpha);
    }
    return vld1q_f32(tmp);
}

// ---------------------------------------------------------------------------
// Input Finiteness, Lengthscale Validation, & Centered Scaling
// ---------------------------------------------------------------------------

static bm_status build_inv_ls(const bm_gp_kernel_params *kp,
                              const float *lengthscales, uint32_t d,
                              float *inv_ls_out)
{
    if (lengthscales == NULL) {
        float inv_l = 1.0f / kp->lengthscale;
        for (uint32_t j = 0u; j < d; j++) {
            inv_ls_out[j] = inv_l;
        }
        return BM_OK;
    }
    for (uint32_t j = 0u; j < d; j++) {
        float l = lengthscales[j];
        if (!isfinite(l)) {
            return BM_ERR_NONFINITE;
        }
        if (l <= 0.0f) {
            return BM_ERR_RANGE;
        }
        float inv_l = 1.0f / l;
        float inv_l2 = inv_l * inv_l;
        if (!isfinite(inv_l) || !isfinite(inv_l2) || inv_l2 <= 0.0f) {
            return BM_ERR_RANGE;
        }
        inv_ls_out[j] = inv_l;
    }
    return BM_OK;
}

static bm_status check_vec_finite_f32(const float *p, size_t n)
{
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        if (neon_any_nonfinite(vld1q_f32(p + i))) {
            return BM_ERR_NONFINITE;
        }
    }
    for (; i < n; i++) {
        if (!isfinite(p[i])) {
            return BM_ERR_NONFINITE;
        }
    }
    return BM_OK;
}

// Computes midpoint shift c[0..d-1], centered scaled X_s[n*d], norm2_x[n],
// optional centered scaled Y_s[m*d], norm2_y[m], checks finiteness of every
// input entry, and reports max squared norm in *max_norm2_out.
static bm_status prepare_scaled_xy(const float *x, uint32_t n, const float *y,
                                   uint32_t m, uint32_t d, const float *inv_ls,
                                   float *x_s, float *nx, float *y_s, float *ny,
                                   float *max_norm2_out)
{
    float lo[BM_GP_MAX_DIM];
    float hi[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < d; j++) {
        float v = x[j];
        if (!isfinite(v)) {
            return BM_ERR_NONFINITE;
        }
        lo[j] = v;
        hi[j] = v;
    }
    for (uint32_t i = 1u; i < n; i++) {
        const float *row = x + (size_t)i * d;
        uint32_t j = 0u;
        for (; j + 4u <= d; j += 4u) {
            float32x4_t v = vld1q_f32(row + j);
            if (neon_any_nonfinite(v)) {
                return BM_ERR_NONFINITE;
            }
            vst1q_f32(lo + j, vminq_f32(vld1q_f32(lo + j), v));
            vst1q_f32(hi + j, vmaxq_f32(vld1q_f32(hi + j), v));
        }
        for (; j < d; j++) {
            float v = row[j];
            if (!isfinite(v)) {
                return BM_ERR_NONFINITE;
            }
            if (v < lo[j]) lo[j] = v;
            if (v > hi[j]) hi[j] = v;
        }
    }
    if (y != NULL && (y != x || m > n)) {
        for (uint32_t i = 0u; i < m; i++) {
            const float *row = y + (size_t)i * d;
            uint32_t j = 0u;
            for (; j + 4u <= d; j += 4u) {
                float32x4_t v = vld1q_f32(row + j);
                if (neon_any_nonfinite(v)) {
                    return BM_ERR_NONFINITE;
                }
                vst1q_f32(lo + j, vminq_f32(vld1q_f32(lo + j), v));
                vst1q_f32(hi + j, vmaxq_f32(vld1q_f32(hi + j), v));
            }
            for (; j < d; j++) {
                float v = row[j];
                if (!isfinite(v)) {
                    return BM_ERR_NONFINITE;
                }
                if (v < lo[j]) lo[j] = v;
                if (v > hi[j]) hi[j] = v;
            }
        }
    }
    float center[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < d; j++) {
        // Compute midpoint without overflow on extreme finite coordinates.
        center[j] = 0.5f * lo[j] + 0.5f * hi[j];
        if (!isfinite(center[j])) {
            center[j] = 0.0f;
        }
    }

    float max_n2 = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        const float *src = x + (size_t)i * d;
        float *dst = x_s + (size_t)i * d;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t j = 0u;
        for (; j + 4u <= d; j += 4u) {
            float32x4_t s = vmulq_f32(
                vsubq_f32(vld1q_f32(src + j), vld1q_f32(center + j)),
                vld1q_f32(inv_ls + j));
            if (neon_any_nonfinite(s)) {
                return BM_ERR_RANGE;
            }
            vst1q_f32(dst + j, s);
            acc = vfmaq_f32(acc, s, s);
        }
        float n2 = vaddvq_f32(acc);
        for (; j < d; j++) {
            float s = (src[j] - center[j]) * inv_ls[j];
            if (!isfinite(s)) {
                return BM_ERR_RANGE;
            }
            dst[j] = s;
            n2 = fmaf(s, s, n2);
        }
        if (!isfinite(n2)) {
            max_n2 = INFINITY;
        } else if (n2 > max_n2) {
            max_n2 = n2;
        }
        nx[i] = n2;
    }
    if (y != NULL && y_s != NULL && ny != NULL) {
        for (uint32_t i = 0u; i < m; i++) {
            const float *src = y + (size_t)i * d;
            float *dst = y_s + (size_t)i * d;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= d; j += 4u) {
                float32x4_t s = vmulq_f32(
                    vsubq_f32(vld1q_f32(src + j), vld1q_f32(center + j)),
                    vld1q_f32(inv_ls + j));
                if (neon_any_nonfinite(s)) {
                    return BM_ERR_RANGE;
                }
                vst1q_f32(dst + j, s);
                acc = vfmaq_f32(acc, s, s);
            }
            float n2 = vaddvq_f32(acc);
            for (; j < d; j++) {
                float s = (src[j] - center[j]) * inv_ls[j];
                if (!isfinite(s)) {
                    return BM_ERR_RANGE;
                }
                dst[j] = s;
                n2 = fmaf(s, s, n2);
            }
            if (!isfinite(n2)) {
                max_n2 = INFINITY;
            } else if (n2 > max_n2) {
                max_n2 = n2;
            }
            ny[i] = n2;
        }
    }
    *max_norm2_out = max_n2;
    return BM_OK;
}

typedef struct transpose_job {
    const float *src;
    float *dst;
    size_t rows;
    size_t cols;
    uint32_t parts;
} transpose_job;

static void transpose_worker(void *arg, uint32_t tid)
{
    transpose_job *j = (transpose_job *)arg;
    const size_t blk = 32u;
    const size_t rblks = (j->rows + blk - 1u) / blk;
    for (size_t b = tid; b < rblks; b += j->parts) {
        size_t r0 = b * blk;
        size_t r1 = r0 + blk < j->rows ? r0 + blk : j->rows;
        for (size_t c0 = 0u; c0 < j->cols; c0 += blk) {
            size_t c1 = c0 + blk < j->cols ? c0 + blk : j->cols;
            for (size_t r = r0; r < r1; r++) {
                const float *sr = j->src + r * j->cols;
                for (size_t c = c0; c < c1; c++) {
                    j->dst[c * j->rows + r] = sr[c];
                }
            }
        }
    }
}

static void transpose_f32_mt(const float *src, float *dst, size_t rows,
                             size_t cols, uint32_t threads)
{
    if (rows * cols >= 65536u && rows >= 64u) {
        const size_t rblks = (rows + 31u) / 32u;
        uint32_t parts = resolve_threads(threads, (uint64_t)rblks, 1u);
        if (parts > 1u) {
            transpose_job tj = {src, dst, rows, cols, parts};
            bm_sme_pool_run(transpose_worker, &tj, parts);
            return;
        }
    }
    const size_t blk = 32u;
    for (size_t r0 = 0u; r0 < rows; r0 += blk) {
        size_t r1 = r0 + blk < rows ? r0 + blk : rows;
        for (size_t c0 = 0u; c0 < cols; c0 += blk) {
            size_t c1 = c0 + blk < cols ? c0 + blk : cols;
            for (size_t r = r0; r < r1; r++) {
                const float *sr = src + r * cols;
                for (size_t c = c0; c < c1; c++) {
                    dst[c * rows + r] = sr[c];
                }
            }
        }
    }
}

static void transpose_f32(const float *src, float *dst, size_t rows,
                          size_t cols)
{
    transpose_f32_mt(src, dst, rows, cols, 1u);
}

// ---------------------------------------------------------------------------
// 1. Dense Stationary Kernel Matrix (Direct NEON + Dual-SME2 L2-Stripped)
// ---------------------------------------------------------------------------

typedef struct kernel_direct_job {
    const float *x_s;
    const float *y_s;
    float *k_out;
    float *psi_out;
    uint32_t r_start;
    uint32_t r_end;
    uint32_t m;
    uint32_t d;
    uint32_t parts;
    bm_gp_kernel_type type;
    float sf2;
    float sn2;
    float rq_alpha;
    float inv_2alpha;
    int symmetric;
    int upper_only;
} kernel_direct_job;

static inline float direct_dist2_neon(const float *a, const float *b,
                                      uint32_t d)
{
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= d; k += 8u) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + k), vld1q_f32(b + k));
        float32x4_t d1 =
            vsubq_f32(vld1q_f32(a + k + 4u), vld1q_f32(b + k + 4u));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
    }
    for (; k + 4u <= d; k += 4u) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + k), vld1q_f32(b + k));
        s0 = vfmaq_f32(s0, d0, d0);
    }
    float r2 = vaddvq_f32(vaddq_f32(s0, s1));
    for (; k < d; k++) {
        float diff = a[k] - b[k];
        r2 = fmaf(diff, diff, r2);
    }
    return r2;
}

static void kernel_direct_worker(void *arg, uint32_t tid)
{
    kernel_direct_job *j = (kernel_direct_job *)arg;
    const uint32_t total = j->r_end - j->r_start;
    const uint32_t m = j->m;
    const uint32_t d = j->d;

    // Cyclic row assignment balances upper-triangle work evenly across cores.
    for (uint32_t idx = tid; idx < total; idx += j->parts) {
        const uint32_t r = j->r_start + idx;
        const float *xr = j->x_s + (size_t)r * d;
        float *kr = j->k_out + (size_t)r * m;
        float *pr = (j->psi_out != NULL) ? (j->psi_out + (size_t)r * m) : NULL;
        const uint32_t c_start = j->symmetric ? r : 0u;
        uint32_t c = c_start;

        if (j->symmetric) {
            kr[r] = j->sf2 + j->sn2;
            if (pr != NULL) {
                pr[r] = 0.0f;
            }
            c = r + 1u;
        }

        if (pr == NULL) {
            for (; c + 4u <= m; c += 4u) {
                const float *y0 = j->y_s + (size_t)(c + 0u) * d;
                const float *y1 = j->y_s + (size_t)(c + 1u) * d;
                const float *y2 = j->y_s + (size_t)(c + 2u) * d;
                const float *y3 = j->y_s + (size_t)(c + 3u) * d;
                float32x4_t a0 = vdupq_n_f32(0.0f);
                float32x4_t a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f);
                float32x4_t a3 = vdupq_n_f32(0.0f);
                uint32_t k = 0u;
                for (; k + 4u <= d; k += 4u) {
                    float32x4_t xv = vld1q_f32(xr + k);
                    float32x4_t d0 = vsubq_f32(xv, vld1q_f32(y0 + k));
                    float32x4_t d1 = vsubq_f32(xv, vld1q_f32(y1 + k));
                    float32x4_t d2 = vsubq_f32(xv, vld1q_f32(y2 + k));
                    float32x4_t d3 = vsubq_f32(xv, vld1q_f32(y3 + k));
                    a0 = vfmaq_f32(a0, d0, d0);
                    a1 = vfmaq_f32(a1, d1, d1);
                    a2 = vfmaq_f32(a2, d2, d2);
                    a3 = vfmaq_f32(a3, d3, d3);
                }
                float r2_arr[4] = {vaddvq_f32(a0), vaddvq_f32(a1),
                                   vaddvq_f32(a2), vaddvq_f32(a3)};
                for (; k < d; k++) {
                    float xv = xr[k];
                    float t0 = xv - y0[k];
                    float t1 = xv - y1[k];
                    float t2 = xv - y2[k];
                    float t3 = xv - y3[k];
                    r2_arr[0] = fmaf(t0, t0, r2_arr[0]);
                    r2_arr[1] = fmaf(t1, t1, r2_arr[1]);
                    r2_arr[2] = fmaf(t2, t2, r2_arr[2]);
                    r2_arr[3] = fmaf(t3, t3, r2_arr[3]);
                }
                float32x4_t kv =
                    eval_kernel4_neon(j->type, vld1q_f32(r2_arr), j->sf2,
                                      j->rq_alpha, j->inv_2alpha);
                vst1q_f32(kr + c, kv);
            }
            for (; c < m; c++) {
                float r2 = direct_dist2_neon(xr, j->y_s + (size_t)c * d, d);
                kr[c] = eval_kernel_f32(j->type, r2, j->sf2, j->rq_alpha,
                                        j->inv_2alpha);
            }
        } else {
            for (; c < m; c++) {
                float r2 = direct_dist2_neon(xr, j->y_s + (size_t)c * d, d);
                eval_kernel_and_psi_f32(j->type, r2, j->sf2, j->rq_alpha,
                                        j->inv_2alpha, &kr[c], &pr[c]);
            }
        }
    }
}

typedef struct kernel_epilogue_job {
    float *k_strip;
    float *psi_strip;
    const float *nx;
    const float *ny;
    uint32_t r_base;
    uint32_t rows;
    uint32_t m;
    uint32_t parts;
    bm_gp_kernel_type type;
    float sf2;
    float sn2;
    float rq_alpha;
    float inv_2alpha;
    int symmetric;
    int upper_only;
} kernel_epilogue_job;

static void kernel_epilogue_worker(void *arg, uint32_t tid)
{
    kernel_epilogue_job *j = (kernel_epilogue_job *)arg;
    const uint32_t m = j->m;
    const float32x4_t neg2 = vdupq_n_f32(-2.0f);
    for (uint32_t lr = tid; lr < j->rows; lr += j->parts) {
        const uint32_t gr = j->r_base + lr;
        const float nxi = j->nx[gr];
        const float32x4_t vnx = vdupq_n_f32(nxi);
        float *kr = j->k_strip + (size_t)lr * m;
        float *pr =
            (j->psi_strip != NULL) ? (j->psi_strip + (size_t)lr * m) : NULL;
        uint32_t c = j->symmetric ? gr : 0u;
        if (pr == NULL) {
            for (; c + 4u <= m; c += 4u) {
                float32x4_t dot = vld1q_f32(kr + c);
                float32x4_t vny = vld1q_f32(j->ny + c);
                float32x4_t r2 = vfmaq_f32(vaddq_f32(vnx, vny), neg2, dot);
                float32x4_t kv = eval_kernel4_neon(j->type, r2, j->sf2,
                                                   j->rq_alpha, j->inv_2alpha);
                vst1q_f32(kr + c, kv);
            }
            for (; c < m; c++) {
                float r2 = fmaf(-2.0f, kr[c], nxi + j->ny[c]);
                kr[c] = eval_kernel_f32(j->type, r2, j->sf2, j->rq_alpha,
                                        j->inv_2alpha);
            }
        } else {
            for (; c < m; c++) {
                float r2 = fmaf(-2.0f, kr[c], nxi + j->ny[c]);
                eval_kernel_and_psi_f32(j->type, r2, j->sf2, j->rq_alpha,
                                        j->inv_2alpha, &kr[c], &pr[c]);
            }
        }
        if (j->symmetric) {
            kr[gr] = j->sf2 + j->sn2;
            if (pr != NULL) {
                pr[gr] = 0.0f;
            }
        }
    }
}

static void mirror_upper_to_lower(float *mat, uint32_t n)
{
    const uint32_t blk = 32u;
    for (uint32_t r0 = 0u; r0 < n; r0 += blk) {
        uint32_t r1 = r0 + blk < n ? r0 + blk : n;
        for (uint32_t c0 = r0; c0 < n; c0 += blk) {
            uint32_t c1 = c0 + blk < n ? c0 + blk : n;
            for (uint32_t r = r0; r < r1; r++) {
                uint32_t cs = (c0 > r + 1u) ? c0 : (r + 1u);
                const float *mr = mat + (size_t)r * n;
                for (uint32_t c = cs; c < c1; c++) {
                    mat[(size_t)c * n + r] = mr[c];
                }
            }
        }
    }
}

// Core range helper: computes rows [r_start, r_end) of K(X, Y).
// When symmetric && !upper_only && r_start == 0 && r_end == n, also mirrors
// upper triangle into lower triangle so K[i,j] == K[j,i] bit-for-bit.
static bm_status cpu_gp_kernel_core_f32(const bm_gp_kernel_desc *desc,
                                        const float *x, const float *y,
                                        const float *lengthscales,
                                        uint32_t r_start, uint32_t r_end,
                                        float *k_out, float *psi_out,
                                        uint32_t threads)
{
    const uint32_t n = desc->n;
    const uint32_t m = desc->m;
    const uint32_t d = desc->d;
    const int sym = (desc->flags & BM_GP_KERNEL_SYMMETRIC) != 0u;
    const int upper_only = (desc->flags & BM_GP_KERNEL_UPPER_ONLY) != 0u;
    const float *y_use = sym ? x : y;
    const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
    const float sn2 = sym ? (desc->kernel.noise_std * desc->kernel.noise_std)
                          : 0.0f;
    const float rq_alpha = desc->kernel.rq_alpha;
    const float inv_2alpha =
        (desc->kernel.type == BM_GP_KERNEL_RQ) ? (0.5f / rq_alpha) : 0.0f;

    float inv_ls[BM_GP_MAX_DIM];
    bm_status st = build_inv_ls(&desc->kernel, lengthscales, d, inv_ls);
    if (st != BM_OK) {
        return st;
    }

    const uint32_t rows = r_end - r_start;
    const int slice_x = (!sym && r_start > 0u);
    const float *x_in = slice_x ? (x + (size_t)r_start * d) : x;
    const uint32_t x_n = slice_x ? rows : n;
    const uint32_t r0_loc = slice_x ? 0u : r_start;
    const uint32_t r1_loc = slice_x ? rows : r_end;
    float *k_base = slice_x ? (k_out + (size_t)r_start * m) : k_out;
    float *p_base =
        (slice_x && psi_out != NULL) ? (psi_out + (size_t)r_start * m) : psi_out;

    const size_t x_el = (size_t)x_n * d;
    const size_t y_el = sym ? 0u : (size_t)m * d;
    const size_t total_sc_floats = x_el + y_el + x_n + (sym ? 0u : m) +
                                   (size_t)m * d; // + Y_T for SME2
    int sc_slot = -1;
    float *sc = (float *)gp_scratch_borrow(total_sc_floats * sizeof(float),
                                           &sc_slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    float *x_s = sc;
    float *nx = x_s + x_el;
    float *y_s = sym ? x_s : (nx + x_n);
    float *ny = sym ? nx : (y_s + y_el);
    float *y_t = sym ? (nx + x_n) : (ny + m);

    float max_norm2 = 0.0f;
    st = prepare_scaled_xy(x_in, x_n, y_use, m, d, inv_ls, x_s, nx,
                           sym ? NULL : y_s, sym ? NULL : ny, &max_norm2);
    if (st != BM_OK) {
        gp_scratch_release(sc_slot, sc);
        return st;
    }

    const int use_sgm =
        (desc->kernel.type != BM_GP_KERNEL_MATERN12 && d >= 16u &&
         max_norm2 <= GP_SGM_MAX_NORM2 && bm_sme_present() && rows >= 32u &&
         m >= 32u && !(sym && upper_only));

    if (use_sgm) {
        transpose_f32_mt(y_s, y_t, m, d, threads);
        // L2-resident row strip (~4 MiB per strip at m=8192).
        uint32_t strip = (uint32_t)((1024u * 1024u) / (m > 0u ? m : 1u));
        if (strip < 64u) strip = 64u;
        if (strip > 256u) strip = 256u;
        for (uint32_t lr = 0u; lr < rows; lr += strip) {
            uint32_t cur = (lr + strip < rows) ? strip : (rows - lr);
            uint32_t gr = r0_loc + lr;
            float *k_strip = k_base + (size_t)gr * m;
            float *p_strip =
                (p_base != NULL) ? (p_base + (size_t)gr * m) : NULL;
            st = bm_sme_sgemm(cur, m, d, x_s + (size_t)gr * d, y_t, k_strip,
                              threads);
            if (st != BM_OK) {
                gp_scratch_release(sc_slot, sc);
                return st;
            }
            uint32_t parts = resolve_threads(threads, cur, 4u);
            kernel_epilogue_job ej = {
                k_strip, p_strip, nx,       ny,       gr,
                cur,     m,       parts,    desc->kernel.type,
                sf2,     sn2,     rq_alpha, inv_2alpha,
                sym,     upper_only};
            if (parts > 1u) {
                bm_sme_pool_run(kernel_epilogue_worker, &ej, parts);
            } else {
                kernel_epilogue_worker(&ej, 0u);
            }
        }
    } else {
        uint32_t parts = resolve_threads(threads, rows, 1u);
        kernel_direct_job dj = {
            x_s, y_s,      k_base,     p_base,  r0_loc,
            r1_loc, m,     d,          parts,   desc->kernel.type,
            sf2, sn2,      rq_alpha,   inv_2alpha, sym,
            upper_only};
        if (parts > 1u) {
            bm_sme_pool_run(kernel_direct_worker, &dj, parts);
        } else {
            kernel_direct_worker(&dj, 0u);
        }
    }

    if (sym && !upper_only && r_start == 0u && r_end == n) {
        mirror_upper_to_lower(k_out, n);
        if (psi_out != NULL) {
            mirror_upper_to_lower(psi_out, n);
        }
    }

    gp_scratch_release(sc_slot, sc);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_kernel_range_f32(const bm_gp_kernel_desc *desc, const float *x,
                           const float *y, const float *lengthscales,
                           uint32_t r_start, uint32_t r_end, float *k_out,
                           uint32_t threads)
{
    if (r_start >= r_end) {
        return BM_OK;
    }
    return cpu_gp_kernel_core_f32(desc, x, y, lengthscales, r_start, r_end,
                                  k_out, NULL, threads);
}

bm_status bm_cpu_gp_kernel_f32(const bm_gp_kernel_desc *desc, const float *x,
                               const float *y, const float *lengthscales,
                               float *k_out, const bm_gp_params *params,
                               bm_gp_info *info)
{
    bm_status st = bm_gp_kernel_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;
    const int sym = (desc->flags & BM_GP_KERNEL_SYMMETRIC) != 0u;
    if (x == NULL || k_out == NULL || (!sym && y == NULL)) {
        return BM_ERR_ARG;
    }
    if (sym && y != NULL && y != x) {
        return BM_ERR_ARG;
    }
    const float *y_use = sym ? x : y;
    const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
    const size_t y_b = (size_t)desc->m * desc->d * sizeof(float);
    const size_t ls_b =
        (lengthscales != NULL) ? ((size_t)desc->d * sizeof(float)) : 0u;
    const size_t k_b = (size_t)desc->n * desc->m * sizeof(float);
    ptr_range outs[1] = {{k_out, k_b}};
    ptr_range ins[3] = {{x, x_b}, {y_use, y_b}, {lengthscales, ls_b}};
    if (check_all_overlaps(outs, 1u, ins, 3u)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = (params != NULL) ? params->threads : 0u;
    st = cpu_gp_kernel_core_f32(desc, x, y_use, lengthscales, 0u, desc->n,
                                k_out, NULL, threads);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 2. Zero-Materialization Matrix-Free Kernel-Vector Product (K + sn^2 I) * V
// ---------------------------------------------------------------------------

typedef struct mvm_direct_job {
    const float *x_s;
    const float *v;
    float *y_out;
    uint32_t r_start;
    uint32_t r_end;
    uint32_t n;
    uint32_t d;
    uint32_t r_cols;
    uint32_t parts;
    bm_gp_kernel_type type;
    float sf2;
    float sn2;
    float rq_alpha;
    float inv_2alpha;
} mvm_direct_job;

static void mvm_direct_worker(void *arg, uint32_t tid)
{
    mvm_direct_job *j = (mvm_direct_job *)arg;
    const uint32_t total = j->r_end - j->r_start;
    const uint32_t n = j->n;
    const uint32_t d = j->d;
    const uint32_t rc = j->r_cols;

    for (uint32_t idx = tid; idx < total; idx += j->parts) {
        const uint32_t row = j->r_start + idx;
        const float *xr = j->x_s + (size_t)row * d;
        float acc[BM_GP_MAX_MVM_RHS];
        memset(acc, 0, rc * sizeof(float));

        uint32_t col = 0u;
        for (; col + 4u <= n; col += 4u) {
            const float *y0 = j->x_s + (size_t)(col + 0u) * d;
            const float *y1 = j->x_s + (size_t)(col + 1u) * d;
            const float *y2 = j->x_s + (size_t)(col + 2u) * d;
            const float *y3 = j->x_s + (size_t)(col + 3u) * d;
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= d; k += 4u) {
                float32x4_t xv = vld1q_f32(xr + k);
                float32x4_t d0 = vsubq_f32(xv, vld1q_f32(y0 + k));
                float32x4_t d1 = vsubq_f32(xv, vld1q_f32(y1 + k));
                float32x4_t d2 = vsubq_f32(xv, vld1q_f32(y2 + k));
                float32x4_t d3 = vsubq_f32(xv, vld1q_f32(y3 + k));
                a0 = vfmaq_f32(a0, d0, d0);
                a1 = vfmaq_f32(a1, d1, d1);
                a2 = vfmaq_f32(a2, d2, d2);
                a3 = vfmaq_f32(a3, d3, d3);
            }
            float r2_arr[4] = {vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2),
                               vaddvq_f32(a3)};
            for (; k < d; k++) {
                float xv = xr[k];
                float t0 = xv - y0[k], t1 = xv - y1[k];
                float t2 = xv - y2[k], t3 = xv - y3[k];
                r2_arr[0] = fmaf(t0, t0, r2_arr[0]);
                r2_arr[1] = fmaf(t1, t1, r2_arr[1]);
                r2_arr[2] = fmaf(t2, t2, r2_arr[2]);
                r2_arr[3] = fmaf(t3, t3, r2_arr[3]);
            }
            float k4[4];
            vst1q_f32(k4, eval_kernel4_neon(j->type, vld1q_f32(r2_arr), j->sf2,
                                            j->rq_alpha, j->inv_2alpha));
            for (uint32_t s = 0u; s < 4u; s++) {
                if (col + s == row) {
                    k4[s] = j->sf2 + j->sn2;
                }
            }
            const float *v0 = j->v + (size_t)(col + 0u) * rc;
            const float *v1 = j->v + (size_t)(col + 1u) * rc;
            const float *v2 = j->v + (size_t)(col + 2u) * rc;
            const float *v3 = j->v + (size_t)(col + 3u) * rc;
            uint32_t c = 0u;
            for (; c + 4u <= rc; c += 4u) {
                float32x4_t av = vld1q_f32(acc + c);
                av = vfmaq_n_f32(av, vld1q_f32(v0 + c), k4[0]);
                av = vfmaq_n_f32(av, vld1q_f32(v1 + c), k4[1]);
                av = vfmaq_n_f32(av, vld1q_f32(v2 + c), k4[2]);
                av = vfmaq_n_f32(av, vld1q_f32(v3 + c), k4[3]);
                vst1q_f32(acc + c, av);
            }
            for (; c < rc; c++) {
                acc[c] = fmaf(k4[0], v0[c], acc[c]);
                acc[c] = fmaf(k4[1], v1[c], acc[c]);
                acc[c] = fmaf(k4[2], v2[c], acc[c]);
                acc[c] = fmaf(k4[3], v3[c], acc[c]);
            }
        }
        for (; col < n; col++) {
            float kv;
            if (col == row) {
                kv = j->sf2 + j->sn2;
            } else {
                float r2 = direct_dist2_neon(xr, j->x_s + (size_t)col * d, d);
                kv = eval_kernel_f32(j->type, r2, j->sf2, j->rq_alpha,
                                     j->inv_2alpha);
            }
            const float *vc = j->v + (size_t)col * rc;
            for (uint32_t c = 0u; c < rc; c++) {
                acc[c] = fmaf(kv, vc[c], acc[c]);
            }
        }
        memcpy(j->y_out + (size_t)row * rc, acc, rc * sizeof(float));
    }
}

typedef struct mvm_tile_epilogue_job {
    float *k_tile;
    const float *nx;
    uint32_t r0;
    uint32_t rows;
    uint32_t c0;
    uint32_t cols;
    uint32_t parts;
    bm_gp_kernel_type type;
    float sf2;
    float sn2;
    float rq_alpha;
    float inv_2alpha;
} mvm_tile_epilogue_job;

static void mvm_tile_epilogue_worker(void *arg, uint32_t tid)
{
    mvm_tile_epilogue_job *j = (mvm_tile_epilogue_job *)arg;
    const uint32_t cols = j->cols;
    const float32x4_t neg2 = vdupq_n_f32(-2.0f);
    for (uint32_t lr = tid; lr < j->rows; lr += j->parts) {
        const uint32_t gr = j->r0 + lr;
        const float nxi = j->nx[gr];
        const float32x4_t vnx = vdupq_n_f32(nxi);
        float *kr = j->k_tile + (size_t)lr * cols;
        uint32_t lc = 0u;
        for (; lc + 4u <= cols; lc += 4u) {
            float32x4_t dot = vld1q_f32(kr + lc);
            float32x4_t vny = vld1q_f32(j->nx + j->c0 + lc);
            float32x4_t r2 = vfmaq_f32(vaddq_f32(vnx, vny), neg2, dot);
            vst1q_f32(kr + lc, eval_kernel4_neon(j->type, r2, j->sf2,
                                                 j->rq_alpha, j->inv_2alpha));
        }
        for (; lc < cols; lc++) {
            float r2 = fmaf(-2.0f, kr[lc], nxi + j->nx[j->c0 + lc]);
            kr[lc] = eval_kernel_f32(j->type, r2, j->sf2, j->rq_alpha,
                                     j->inv_2alpha);
        }
        if (gr >= j->c0 && gr < j->c0 + cols) {
            kr[gr - j->c0] = j->sf2 + j->sn2;
        }
    }
}

static bm_status cpu_gp_mvm_core_f32(const bm_gp_mvm_desc *desc,
                                     const float *x_s, const float *nx,
                                     float max_norm2, const float *v,
                                     uint32_t r_start, uint32_t r_end,
                                     float *y_out, uint32_t threads)
{
    const uint32_t n = desc->n;
    const uint32_t d = desc->d;
    const uint32_t rc = desc->r;
    const uint32_t rows = r_end - r_start;
    const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
    const float sn2 = desc->kernel.noise_std * desc->kernel.noise_std;
    const float rq_alpha = desc->kernel.rq_alpha;
    const float inv_2alpha =
        (desc->kernel.type == BM_GP_KERNEL_RQ) ? (0.5f / rq_alpha) : 0.0f;

    const int use_sgm =
        (desc->kernel.type != BM_GP_KERNEL_MATERN12 && d >= 16u &&
         max_norm2 <= GP_SGM_MAX_NORM2 && bm_sme_present() && rows >= 64u &&
         n >= 128u);

    if (!use_sgm) {
        uint32_t parts = resolve_threads(threads, rows, 1u);
        mvm_direct_job dj = {x_s, v,        y_out,      r_start, r_end,
                             n,   d,        rc,         parts,   desc->kernel.type,
                             sf2, sn2,      rq_alpha,   inv_2alpha};
        if (parts > 1u) {
            bm_sme_pool_run(mvm_direct_worker, &dj, parts);
        } else {
            mvm_direct_worker(&dj, 0u);
        }
        return BM_OK;
    }

    // Dual-SME2 tiled Flash-GP MVM: streams 256 x 512 L2-hot kernel tiles!
    const uint32_t BM = 256u;
    const uint32_t BN = 512u;
    const size_t need = ((size_t)BM * BN + (size_t)BN * d + (size_t)BM * rc) *
                        sizeof(float);
    int sc_slot = -1;
    float *sc = (float *)gp_scratch_borrow(need, &sc_slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    float *k_tile = sc;
    float *xj_t = k_tile + (size_t)BM * BN;
    float *y_tmp = xj_t + (size_t)BN * d;

    for (uint32_t r0 = r_start; r0 < r_end; r0 += BM) {
        uint32_t cur_m = (r0 + BM < r_end) ? BM : (r_end - r0);
        float *y_dst = y_out + (size_t)r0 * rc;
        memset(y_dst, 0, (size_t)cur_m * rc * sizeof(float));

        for (uint32_t c0 = 0u; c0 < n; c0 += BN) {
            uint32_t cur_n = (c0 + BN < n) ? BN : (n - c0);
            transpose_f32(x_s + (size_t)c0 * d, xj_t, cur_n, d);
            bm_status st = bm_sme_sgemm(cur_m, cur_n, d, x_s + (size_t)r0 * d,
                                        xj_t, k_tile, threads);
            if (st != BM_OK) {
                gp_scratch_release(sc_slot, sc);
                return st;
            }
            uint32_t parts = resolve_threads(threads, cur_m, 8u);
            mvm_tile_epilogue_job ej = {
                k_tile, nx,       r0,       cur_m,
                c0,     cur_n,    parts,    desc->kernel.type,
                sf2,    sn2,      rq_alpha, inv_2alpha};
            if (parts > 1u) {
                bm_sme_pool_run(mvm_tile_epilogue_worker, &ej, parts);
            } else {
                mvm_tile_epilogue_worker(&ej, 0u);
            }
            st = bm_sme_sgemm(cur_m, rc, cur_n, k_tile, v + (size_t)c0 * rc,
                              y_tmp, threads);
            if (st != BM_OK) {
                gp_scratch_release(sc_slot, sc);
                return st;
            }
            const size_t cnt = (size_t)cur_m * rc;
            size_t i = 0u;
            for (; i + 4u <= cnt; i += 4u) {
                vst1q_f32(y_dst + i,
                          vaddq_f32(vld1q_f32(y_dst + i), vld1q_f32(y_tmp + i)));
            }
            for (; i < cnt; i++) {
                y_dst[i] += y_tmp[i];
            }
        }
    }

    gp_scratch_release(sc_slot, sc);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_kernel_mvm_range_f32(const bm_gp_mvm_desc *desc, const float *x,
                               const float *lengthscales, const float *v,
                               uint32_t r_start, uint32_t r_end, float *y_out,
                               uint32_t threads)
{
    if (r_start >= r_end) {
        return BM_OK;
    }
    const uint32_t n = desc->n;
    const uint32_t d = desc->d;
    const uint32_t rc = desc->r;
    float inv_ls[BM_GP_MAX_DIM];
    bm_status st = build_inv_ls(&desc->kernel, lengthscales, d, inv_ls);
    if (st != BM_OK) return st;
    st = check_vec_finite_f32(v, (size_t)n * rc);
    if (st != BM_OK) return st;

    const size_t x_el = (size_t)n * d;
    int sc_slot = -1;
    float *sc = (float *)gp_scratch_borrow((x_el + n) * sizeof(float), &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;
    float *x_s = sc;
    float *nx = x_s + x_el;
    float max_norm2 = 0.0f;
    st = prepare_scaled_xy(x, n, NULL, 0u, d, inv_ls, x_s, nx, NULL, NULL,
                           &max_norm2);
    if (st == BM_OK) {
        st = cpu_gp_mvm_core_f32(desc, x_s, nx, max_norm2, v, r_start, r_end,
                                 y_out, threads);
    }
    gp_scratch_release(sc_slot, sc);
    return st;
}

bm_status bm_cpu_gp_kernel_mvm_f32(const bm_gp_mvm_desc *desc, const float *x,
                                   const float *lengthscales, const float *v,
                                   float *y_out, const bm_gp_params *params,
                                   bm_gp_info *info)
{
    bm_status st = bm_gp_mvm_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (x == NULL || v == NULL || y_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
    const size_t ls_b =
        (lengthscales != NULL) ? ((size_t)desc->d * sizeof(float)) : 0u;
    const size_t vr_b = (size_t)desc->n * desc->r * sizeof(float);
    ptr_range outs[1] = {{y_out, vr_b}};
    ptr_range ins[3] = {{x, x_b}, {lengthscales, ls_b}, {v, vr_b}};
    if (check_all_overlaps(outs, 1u, ins, 3u)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = (params != NULL) ? params->threads : 0u;
    st = bm_cpu_gp_kernel_mvm_range_f32(desc, x, lengthscales, v, 0u, desc->n,
                                        y_out, threads);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 3. Exact Cholesky GP Training, LML & Analytic Hyperparameter Gradients
// ---------------------------------------------------------------------------

typedef struct grad_direct_job {
    const float *g_mat;
    const float *x_s;
    double *part_grad; // [parts, d]
    uint32_t n;
    uint32_t d;
    uint32_t parts;
} grad_direct_job;

static void grad_direct_worker(void *arg, uint32_t tid)
{
    grad_direct_job *j = (grad_direct_job *)arg;
    const uint32_t n = j->n;
    const uint32_t d = j->d;
    double *acc = j->part_grad + (size_t)tid * d;
    memset(acc, 0, d * sizeof(double));
    for (uint32_t r = tid; r < n; r += j->parts) {
        const float *gr = j->g_mat + (size_t)r * n;
        const float *xr = j->x_s + (size_t)r * d;
        for (uint32_t c = r + 1u; c < n; c++) {
            double gij = (double)gr[c];
            if (gij == 0.0) continue;
            const float *xc = j->x_s + (size_t)c * d;
            // Factor 0.5 * 2 (upper + lower triangle) = 1.0!
            for (uint32_t k = 0u; k < d; k++) {
                double diff = (double)xr[k] - (double)xc[k];
                acc[k] += gij * diff * diff;
            }
        }
    }
}

bm_status bm_cpu_gp_fit_exact_f32(const bm_gp_fit_desc *desc, const float *x,
                                  const float *y, const float *lengthscales,
                                  float *l_out, float *alpha_out,
                                  float *grad_out, const bm_gp_params *params,
                                  bm_gp_fit_info *info)
{
    bm_status st = bm_gp_fit_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (x == NULL || y == NULL || l_out == NULL || alpha_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = desc->n;
    const uint32_t d = desc->d;
    const size_t x_b = (size_t)n * d * sizeof(float);
    const size_t y_b = (size_t)n * sizeof(float);
    const size_t ls_b =
        (lengthscales != NULL) ? ((size_t)d * sizeof(float)) : 0u;
    const size_t l_b = (size_t)n * n * sizeof(float);
    const size_t g_b =
        (grad_out != NULL) ? ((size_t)(2u + d) * sizeof(float)) : 0u;
    ptr_range outs[3] = {{l_out, l_b}, {alpha_out, y_b}, {grad_out, g_b}};
    ptr_range ins[3] = {{x, x_b}, {y, y_b}, {lengthscales, ls_b}};
    if (check_all_overlaps(outs, 3u, ins, 3u)) {
        return BM_ERR_ARG;
    }

    st = check_vec_finite_f32(y, n);
    if (st != BM_OK) return st;
    float inv_ls[BM_GP_MAX_DIM];
    st = build_inv_ls(&desc->kernel, lengthscales, d, inv_ls);
    if (st != BM_OK) return st;
    const uint32_t threads = (params != NULL) ? params->threads : 0u;

    float *psi = NULL;
    if (grad_out != NULL) {
        psi = (float *)malloc(l_b);
        if (psi == NULL) {
            return BM_ERR_MEMORY;
        }
    }

    bm_gp_kernel_desc kdesc = {n, n, d, desc->kernel, BM_GP_KERNEL_SYMMETRIC};
    st = cpu_gp_kernel_core_f32(&kdesc, x, x, lengthscales, 0u, n, l_out, psi,
                                threads);
    if (st != BM_OK) {
        free(psi);
        return st;
    }

    int32_t chol_info = 0;
    st = bm_cpu_spotrf(BM_LAPACK_LOWER, n, l_out, n, &chol_info, threads);
    if (st != BM_OK) {
        free(psi);
        return st;
    }
    if (chol_info > 0) {
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->spd_fail_row = (uint32_t)chol_info;
        }
        free(psi);
        return BM_ERR_RANGE;
    }

    // Zero strictly upper triangle and compute exact logdet_half.
    double logdet_half = 0.0;
    for (uint32_t r = 0u; r < n; r++) {
        float *row = l_out + (size_t)r * n;
        float diag = row[r];
        if (!isfinite(diag)) {
            free(psi);
            return BM_ERR_NONFINITE;
        }
        if (diag <= 0.0f) {
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->spd_fail_row = r + 1u;
            }
            free(psi);
            return BM_ERR_RANGE;
        }
        logdet_half += log((double)diag);
        if (r + 1u < n) {
            memset(row + r + 1u, 0, (size_t)(n - r - 1u) * sizeof(float));
        }
    }

    memcpy(alpha_out, y, y_b);
    st = bm_cpu_spotrs(BM_LAPACK_LOWER, n, 1u, l_out, n, alpha_out, 1u,
                       threads);
    if (st != BM_OK) {
        free(psi);
        return st;
    }

    double quad_form = 0.0;
    double alpha_norm2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(alpha_out[i])) {
            free(psi);
            return BM_ERR_NONFINITE;
        }
        quad_form += (double)y[i] * (double)alpha_out[i];
        alpha_norm2 += (double)alpha_out[i] * (double)alpha_out[i];
    }
    const double lml =
        -0.5 * quad_form - logdet_half - 0.5 * (double)n * GP_LOG_2PI_D;

    if (grad_out != NULL) {
        float *linv = (float *)calloc((size_t)n * n, sizeof(float));
        float *linv_t = (float *)malloc(l_b);
        float *kinv = (float *)malloc(l_b);
        float *x_s = (float *)malloc(x_b);
        float *nx = (float *)malloc(y_b);
        if (linv == NULL || linv_t == NULL || kinv == NULL || x_s == NULL ||
            nx == NULL) {
            free(linv);
            free(linv_t);
            free(kinv);
            free(x_s);
            free(nx);
            free(psi);
            return BM_ERR_MEMORY;
        }
        for (uint32_t i = 0u; i < n; i++) {
            linv[(size_t)i * n + i] = 1.0f;
        }
        st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                          BM_LAPACK_NON_UNIT, n, n, 1.0f, l_out, n, linv, n,
                          threads);
        if (st == BM_OK) {
            // Compute tr(K^{-1}) = ||L^{-1}||_F^2 (strictly lower + diagonal).
            double tr_kinv = 0.0;
            for (uint32_t r = 0u; r < n; r++) {
                const float *lr = linv + (size_t)r * n;
                for (uint32_t c = 0u; c <= r; c++) {
                    double v = (double)lr[c];
                    tr_kinv += v * v;
                }
            }
            const double sn2 =
                (double)desc->kernel.noise_std * (double)desc->kernel.noise_std;
            const double grad_sn = sn2 * (alpha_norm2 - tr_kinv);
            const double grad_sf = quad_form - (double)n - grad_sn;
            grad_out[0] = (float)grad_sf;
            grad_out[1] = (float)grad_sn;

            // K^{-1} = L^{-T} * L^{-1}
            transpose_f32(linv, linv_t, n, n);
            if (bm_sme_present()) {
                st = bm_sme_sgemm(n, n, n, linv_t, linv, kinv, threads);
            } else {
                for (uint32_t r = 0u; r < n; r++) {
                    const float *ar = linv_t + (size_t)r * n;
                    float *cr = kinv + (size_t)r * n;
                    for (uint32_t c = 0u; c < n; c++) {
                        double s = 0.0;
                        uint32_t k0 = (r > c) ? r : c;
                        for (uint32_t k = k0; k < n; k++) {
                            s += (double)ar[k] * (double)linv[(size_t)k * n + c];
                        }
                        cr[c] = (float)s;
                    }
                }
            }
        }
        float max_norm2 = 0.0f;
        if (st == BM_OK) {
            st = prepare_scaled_xy(x, n, NULL, 0u, d, inv_ls, x_s, nx, NULL,
                                   NULL, &max_norm2);
        }
        if (st == BM_OK) {
            // Overwrite psi in-place with G_ij = (alpha_i*alpha_j - Kinv_ij) * psi_ij
            for (uint32_t r = 0u; r < n; r++) {
                const float ai = alpha_out[r];
                const float *kr = kinv + (size_t)r * n;
                float *pr = psi + (size_t)r * n;
                for (uint32_t c = 0u; c < n; c++) {
                    pr[c] = (r == c) ? 0.0f : (ai * alpha_out[c] - kr[c]) * pr[c];
                }
            }
            const int use_fast_grad =
                (n > 512u && max_norm2 <= 256.0f && bm_sme_present());
            if (use_fast_grad) {
                float *h_mat = (float *)malloc(x_b);
                double *g_row = (double *)malloc((size_t)n * sizeof(double));
                if (h_mat == NULL || g_row == NULL) {
                    free(h_mat);
                    free(g_row);
                    st = BM_ERR_MEMORY;
                } else {
                    for (uint32_t r = 0u; r < n; r++) {
                        const float *gr = psi + (size_t)r * n;
                        double rs = 0.0;
                        for (uint32_t c = 0u; c < n; c++) {
                            rs += (double)gr[c];
                        }
                        g_row[r] = rs;
                    }
                    st = bm_sme_sgemm(n, d, n, psi, x_s, h_mat, threads);
                    if (st == BM_OK) {
                        for (uint32_t k = 0u; k < d; k++) {
                            double acc = 0.0;
                            for (uint32_t r = 0u; r < n; r++) {
                                double xv = (double)x_s[(size_t)r * d + k];
                                double hv = (double)h_mat[(size_t)r * d + k];
                                acc += xv * (g_row[r] * xv - hv);
                            }
                            grad_out[2u + k] = (float)acc;
                        }
                    }
                    free(h_mat);
                    free(g_row);
                }
            } else {
                uint32_t parts = resolve_threads(threads, n, 4u);
                double *pgrad =
                    (double *)calloc((size_t)parts * d, sizeof(double));
                if (pgrad == NULL) {
                    st = BM_ERR_MEMORY;
                } else {
                    grad_direct_job gj = {psi, x_s, pgrad, n, d, parts};
                    if (parts > 1u) {
                        bm_sme_pool_run(grad_direct_worker, &gj, parts);
                    } else {
                        grad_direct_worker(&gj, 0u);
                    }
                    for (uint32_t k = 0u; k < d; k++) {
                        double acc = 0.0;
                        for (uint32_t p = 0u; p < parts; p++) {
                            acc += pgrad[(size_t)p * d + k];
                        }
                        grad_out[2u + k] = (float)acc;
                    }
                    free(pgrad);
                }
            }
        }
        free(linv);
        free(linv_t);
        free(kinv);
        free(x_s);
        free(nx);
        if (st != BM_OK) {
            free(psi);
            return st;
        }
        if (check_vec_finite_f32(grad_out, 2u + d) != BM_OK) {
            free(psi);
            return BM_ERR_NONFINITE;
        }
    }

    free(psi);
    if (info != NULL) {
        info->lml = lml;
        info->quad_form = quad_form;
        info->logdet_half = logdet_half;
        info->spd_fail_row = 0u;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. Exact GP Posterior Prediction
// ---------------------------------------------------------------------------

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_predict_range_f32(const bm_gp_predict_desc *desc,
                            const float *x_train, const float *l_factor,
                            const float *alpha, const float *x_test,
                            const float *lengthscales, uint32_t t_start,
                            uint32_t t_end, float *mean_out, float *var_out,
                            float *cov_out, uint32_t threads)
{
    if (t_start >= t_end) {
        return BM_OK;
    }
    const uint32_t nt = desc->n_train;
    const uint32_t cur_test = t_end - t_start;
    const uint32_t d = desc->d;
    const int need_var = (var_out != NULL || cov_out != NULL);
    const int obs_var = (desc->flags & BM_GP_PREDICT_OBS_VAR) != 0u;
    const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
    const float sn2 = obs_var
                          ? (desc->kernel.noise_std * desc->kernel.noise_std)
                          : 0.0f;

    bm_status st = check_vec_finite_f32(alpha, nt);
    if (st != BM_OK) return st;
    if (need_var) {
        for (uint32_t i = 0u; i < nt; i++) {
            const float *lr = l_factor + (size_t)i * nt;
            if (check_vec_finite_f32(lr, i + 1u) != BM_OK) {
                return BM_ERR_NONFINITE;
            }
            if (lr[i] <= 0.0f) return BM_ERR_RANGE;
        }
    }

    const size_t ks_el = (size_t)cur_test * nt;
    float *k_star = (float *)malloc(ks_el * sizeof(float));
    if (k_star == NULL) return BM_ERR_MEMORY;

    bm_gp_kernel_desc kd = {cur_test, nt, d, desc->kernel, 0u};
    st = cpu_gp_kernel_core_f32(&kd, x_test + (size_t)t_start * d, x_train,
                                lengthscales, 0u, cur_test, k_star, NULL,
                                threads);
    if (st != BM_OK) {
        free(k_star);
        return st;
    }

    for (uint32_t i = 0u; i < cur_test; i++) {
        const float *kr = k_star + (size_t)i * nt;
        double s = 0.0;
        for (uint32_t j = 0u; j < nt; j++) {
            s += (double)kr[j] * (double)alpha[j];
        }
        mean_out[t_start + i] = (float)s;
    }

    if (need_var) {
        float *v_mat = (float *)malloc(ks_el * sizeof(float));
        if (v_mat == NULL) {
            free(k_star);
            return BM_ERR_MEMORY;
        }
        transpose_f32(k_star, v_mat, cur_test, nt);
        st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                          BM_LAPACK_NON_UNIT, nt, cur_test, 1.0f, l_factor, nt,
                          v_mat, cur_test, threads);
        if (st != BM_OK) {
            free(v_mat);
            free(k_star);
            return st;
        }
        if (var_out != NULL) {
            for (uint32_t i = 0u; i < cur_test; i++) {
                double v2 = 0.0;
                for (uint32_t k = 0u; k < nt; k++) {
                    double vv = (double)v_mat[(size_t)k * cur_test + i];
                    v2 += vv * vv;
                }
                double vr = (double)sf2 - v2;
                if (vr < 0.0) vr = 0.0;
                var_out[t_start + i] = (float)(vr + (double)sn2);
            }
        }
        if (cov_out != NULL) {
            // Full covariance only called with t_start == 0, t_end == n_test.
            bm_gp_kernel_desc kss_d = {cur_test, cur_test, d, desc->kernel,
                                       BM_GP_KERNEL_SYMMETRIC};
            if (!obs_var) {
                kss_d.kernel.noise_std = 0.0f;
            }
            st = cpu_gp_kernel_core_f32(&kss_d, x_test, x_test, lengthscales,
                                        0u, cur_test, cov_out, NULL, threads);
            if (st == BM_OK) {
                float *v_t = k_star; // reuse ks_el buffer!
                float *vtv =
                    (float *)malloc((size_t)cur_test * cur_test * sizeof(float));
                if (vtv == NULL) {
                    st = BM_ERR_MEMORY;
                } else {
                    transpose_f32(v_mat, v_t, nt, cur_test);
                    if (bm_sme_present()) {
                        st = bm_sme_sgemm(cur_test, cur_test, nt, v_t, v_mat,
                                          vtv, threads);
                    } else {
                        for (uint32_t r = 0u; r < cur_test; r++) {
                            const float *vr = v_t + (size_t)r * nt;
                            for (uint32_t c = 0u; c < cur_test; c++) {
                                double s = 0.0;
                                for (uint32_t k = 0u; k < nt; k++) {
                                    s += (double)vr[k] *
                                         (double)v_mat[(size_t)k * cur_test + c];
                                }
                                vtv[(size_t)r * cur_test + c] = (float)s;
                            }
                        }
                    }
                    if (st == BM_OK) {
                        for (uint32_t r = 0u; r < cur_test; r++) {
                            for (uint32_t c = r; c < cur_test; c++) {
                                size_t ij = (size_t)r * cur_test + c;
                                size_t ji = (size_t)c * cur_test + r;
                                float val =
                                    cov_out[ij] - 0.5f * (vtv[ij] + vtv[ji]);
                                if (r == c && val < 0.0f) val = 0.0f;
                                cov_out[ij] = val;
                                cov_out[ji] = val;
                            }
                        }
                    }
                    free(vtv);
                }
            }
        }
        free(v_mat);
    }

    free(k_star);
    return st;
}

bm_status bm_cpu_gp_predict_f32(const bm_gp_predict_desc *desc,
                                const float *x_train, const float *l_factor,
                                const float *alpha, const float *x_test,
                                const float *lengthscales, float *mean_out,
                                float *var_out, float *cov_out,
                                const bm_gp_params *params, bm_gp_info *info)
{
    bm_status st = bm_gp_predict_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;
    const int need_l = (var_out != NULL || cov_out != NULL);
    if (x_train == NULL || alpha == NULL || x_test == NULL ||
        mean_out == NULL || (need_l && l_factor == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t xtr_b = (size_t)desc->n_train * desc->d * sizeof(float);
    const size_t xte_b = (size_t)desc->n_test * desc->d * sizeof(float);
    const size_t l_b =
        need_l ? ((size_t)desc->n_train * desc->n_train * sizeof(float)) : 0u;
    const size_t a_b = (size_t)desc->n_train * sizeof(float);
    const size_t ls_b =
        (lengthscales != NULL) ? ((size_t)desc->d * sizeof(float)) : 0u;
    const size_t m_b = (size_t)desc->n_test * sizeof(float);
    const size_t v_b = (var_out != NULL) ? m_b : 0u;
    size_t c_b = 0u;
    if (cov_out != NULL) {
        size_t tt = 0u;
        if (mul_ovf_sz(desc->n_test, desc->n_test, &tt) || tt > GP_MAX_ELEMS ||
            mul_ovf_sz(tt, sizeof(float), &c_b)) {
            return BM_ERR_RANGE;
        }
    }
    ptr_range outs[3] = {{mean_out, m_b}, {var_out, v_b}, {cov_out, c_b}};
    ptr_range ins[5] = {{x_train, xtr_b},
                        {l_factor, l_b},
                        {alpha, a_b},
                        {x_test, xte_b},
                        {lengthscales, ls_b}};
    if (check_all_overlaps(outs, 3u, ins, 5u)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = (params != NULL) ? params->threads : 0u;
    st = bm_cpu_gp_predict_range_f32(desc, x_train, l_factor, alpha, x_test,
                                     lengthscales, 0u, desc->n_test, mean_out,
                                     var_out, cov_out, threads);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 5. Scalable Inducing-Point Sparse GP Regression (Titsias VFE / FITC SGPR)
// ---------------------------------------------------------------------------

typedef struct sgpr_row_scale_job {
    float *b_tile;       // [cur_n, m] in-place scaled by d_i^{-1/2}
    const float *y_tile; // [cur_n]
    float *y_scaled;     // [cur_n]
    double *part_yd;
    double *part_logdet;
    double *part_trq;
    uint32_t cur_n;
    uint32_t m;
    uint32_t parts;
    float sf2;
    float sn2;
    float inv_sn;
    double log_sn2;
    int is_fitc;
} sgpr_row_scale_job;

static void sgpr_row_scale_worker(void *arg, uint32_t tid)
{
    sgpr_row_scale_job *j = (sgpr_row_scale_job *)arg;
    const uint32_t m = j->m;
    double yd = 0.0, ldet = 0.0, trq = 0.0;
    for (uint32_t r = tid; r < j->cur_n; r += j->parts) {
        float *br = j->b_tile + (size_t)r * m;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t c = 0u;
        for (; c + 4u <= m; c += 4u) {
            float32x4_t bv = vld1q_f32(br + c);
            acc = vfmaq_f32(acc, bv, bv);
        }
        float qii = vaddvq_f32(acc);
        for (; c < m; c++) {
            qii = fmaf(br[c], br[c], qii);
        }
        trq += (double)qii;
        float inv_sd;
        double di_d;
        if (j->is_fitc) {
            float rem = j->sf2 - qii;
            if (rem < 0.0f) rem = 0.0f;
            float di = j->sn2 + rem;
            di_d = (double)di;
            inv_sd = 1.0f / sqrtf(di);
            ldet += log(di_d);
        } else {
            di_d = (double)j->sn2;
            inv_sd = j->inv_sn;
            ldet += j->log_sn2;
        }
        double yr = (double)j->y_tile[r];
        yd += (yr * yr) / di_d;
        j->y_scaled[r] = j->y_tile[r] * inv_sd;
        float32x4_t vs = vdupq_n_f32(inv_sd);
        c = 0u;
        for (; c + 4u <= m; c += 4u) {
            vst1q_f32(br + c, vmulq_f32(vld1q_f32(br + c), vs));
        }
        for (; c < m; c++) {
            br[c] *= inv_sd;
        }
    }
    j->part_yd[tid] = yd;
    j->part_logdet[tid] = ldet;
    j->part_trq[tid] = trq;
}

typedef struct vfe_trsm_f64_job {
    const float *lm;
    double *mat;
    uint32_t m;
    uint32_t parts;
} vfe_trsm_f64_job;

// Solves L_m * X = X in-place (m x m row-major double) across columns in parallel.
static void vfe_trsm_f64_worker(void *arg, uint32_t tid)
{
    vfe_trsm_f64_job *j = (vfe_trsm_f64_job *)arg;
    const uint32_t m = j->m;
    for (uint32_t c = tid; c < m; c += j->parts) {
        for (uint32_t r = 0u; r < m; r++) {
            const float *lr = j->lm + (size_t)r * m;
            double s = j->mat[(size_t)r * m + c];
            for (uint32_t k = 0u; k < r; k++) {
                s -= (double)lr[k] * j->mat[(size_t)k * m + c];
            }
            j->mat[(size_t)r * m + c] = s / (double)lr[r];
        }
    }
}

// Hidden helper: exact 53-bit double congruence A = I_M + (1/sn^2) L_m^{-1} S L_m^{-T},
// c = (1/sn^2) L_m^{-1} g, tr_q = sn^2 * trace(A - I_M).
__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_vfe_congruence_f64(const float *lm, const double *s_mat,
                             const double *g_vec, uint32_t m, double sn2,
                             float *la_out, float *c_out, double *tr_q_out,
                             uint32_t threads)
{
    const size_t mm = (size_t)m * m;
    double *tmp = (double *)malloc(mm * sizeof(double));
    double *trp = (double *)malloc(mm * sizeof(double));
    double *gv = (double *)malloc((size_t)m * sizeof(double));
    if (tmp == NULL || trp == NULL || gv == NULL) {
        free(tmp);
        free(trp);
        free(gv);
        return BM_ERR_MEMORY;
    }
    const double inv_sn2 = 1.0 / sn2;
    for (uint32_t r = 0u; r < m; r++) {
        gv[r] = g_vec[r] * inv_sn2;
        for (uint32_t c = r; c < m; c++) {
            double v = 0.5 * (s_mat[(size_t)r * m + c] +
                              s_mat[(size_t)c * m + r]) * inv_sn2;
            tmp[(size_t)r * m + c] = v;
            tmp[(size_t)c * m + r] = v;
        }
    }
    const uint32_t parts = resolve_threads(threads, m, 8u);
    vfe_trsm_f64_job tj1 = {lm, tmp, m, parts};
    if (parts > 1u) {
        bm_sme_pool_run(vfe_trsm_f64_worker, &tj1, parts);
    } else {
        vfe_trsm_f64_worker(&tj1, 0u);
    }
    for (uint32_t r = 0u; r < m; r++) {
        for (uint32_t c = 0u; c < m; c++) {
            trp[(size_t)c * m + r] = tmp[(size_t)r * m + c];
        }
    }
    vfe_trsm_f64_job tj2 = {lm, trp, m, parts};
    if (parts > 1u) {
        bm_sme_pool_run(vfe_trsm_f64_worker, &tj2, parts);
    } else {
        vfe_trsm_f64_worker(&tj2, 0u);
    }
    double tr_a = 0.0;
    for (uint32_t r = 0u; r < m; r++) {
        tr_a += trp[(size_t)r * m + r];
        for (uint32_t c = r; c < m; c++) {
            double v = 0.5 * (trp[(size_t)r * m + c] + trp[(size_t)c * m + r]);
            if (r == c) v += 1.0;
            la_out[(size_t)r * m + c] = (float)v;
            la_out[(size_t)c * m + r] = (float)v;
        }
    }
    for (uint32_t r = 0u; r < m; r++) {
        const float *lr = lm + (size_t)r * m;
        double s = gv[r];
        for (uint32_t k = 0u; k < r; k++) s -= (double)lr[k] * gv[k];
        gv[r] = s / (double)lr[r];
        c_out[r] = (float)gv[r];
    }
    *tr_q_out = sn2 * tr_a;
    free(tmp);
    free(trp);
    free(gv);
    return BM_OK;
}

typedef struct sgpr_c_accum_job {
    const float *b_tr;
    const float *y_use;
    double *c_acc;
    uint32_t m;
    uint32_t cur_n;
    uint32_t parts;
} sgpr_c_accum_job;

static void sgpr_c_accum_worker(void *arg, uint32_t tid)
{
    sgpr_c_accum_job *j = (sgpr_c_accum_job *)arg;
    for (uint32_t col = tid; col < j->m; col += j->parts) {
        const float *bj = j->b_tr + (size_t)col * j->cur_n;
        double s = 0.0;
        for (uint32_t r = 0u; r < j->cur_n; r++) {
            s += (double)bj[r] * (double)j->y_use[r];
        }
        j->c_acc[col] += s;
    }
}

// Hidden helper: accumulates rows [r_start, r_end) of SGPR sufficient
// statistics. When lm_inv_t != NULL, accumulates B^T B and B^T y_sc directly.
// When lm_inv_t == NULL (VFE raw fast path), accumulates S = K^T K and g = K^T y.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_sgpr_accum_range_f32(const bm_gp_sgpr_desc *desc, const float *x,
                               const float *y, const float *z,
                               const float *lengthscales, const float *lm_inv_t,
                               uint32_t r_start, uint32_t r_end,
                               double *a_acc_out, double *c_acc_out,
                               double *yd_out, double *logdet_d_out,
                               double *tr_q_out, uint32_t threads)
{
    const uint32_t m = desc->m;
    const uint32_t d = desc->d;
    const size_t mm = (size_t)m * m;
    memset(a_acc_out, 0, mm * sizeof(double));
    memset(c_acc_out, 0, (size_t)m * sizeof(double));
    *yd_out = 0.0;
    *logdet_d_out = 0.0;
    *tr_q_out = 0.0;
    if (r_start >= r_end) {
        return BM_OK;
    }

    const uint32_t rows = r_end - r_start;
    bm_status st = check_vec_finite_f32(y + r_start, rows);
    if (st != BM_OK) return st;

    const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
    const float sn2 = desc->kernel.noise_std * desc->kernel.noise_std;
    const float inv_sn = 1.0f / desc->kernel.noise_std;
    const double log_sn2 = log((double)sn2);
    const int is_fitc = (desc->method == BM_GP_SGPR_FITC);
    const int raw_vfe = (lm_inv_t == NULL && !is_fitc);

    // Choose L2-resident row tile size BN (e.g. 2048 for M=256).
    uint32_t bn = (uint32_t)((512u * 1024u) / (m > 0u ? m : 1u));
    if (bn < 128u) bn = 128u;
    if (bn > 2048u) bn = 2048u;
    if (bn > rows) bn = rows;

    const size_t tile_nm = (size_t)bn * m;
    const size_t need_floats = (raw_vfe ? 2u : 3u) * tile_nm + mm + bn;
    int sc_slot = -1;
    float *sc = (float *)gp_scratch_borrow(need_floats * sizeof(float), &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;
    float *k_tile = sc;
    float *b_tile = raw_vfe ? k_tile : (k_tile + tile_nm);
    float *b_tr = b_tile + tile_nm;
    float *a_tile = b_tr + tile_nm;
    float *y_sc = a_tile + mm;

    double pyd[BM_GP_MAX_THREADS];
    double pld[BM_GP_MAX_THREADS];
    double ptq[BM_GP_MAX_THREADS];

    for (uint32_t r0 = r_start; r0 < r_end; r0 += bn) {
        const uint32_t cur_n = (r0 + bn < r_end) ? bn : (r_end - r0);
        bm_gp_kernel_desc kd = {cur_n, m, d, desc->kernel, 0u};
        st = cpu_gp_kernel_core_f32(&kd, x + (size_t)r0 * d, z, lengthscales,
                                    0u, cur_n, k_tile, NULL, threads);
        if (st != BM_OK) {
            gp_scratch_release(sc_slot, sc);
            return st;
        }
        const float *y_use = y + r0;
        if (raw_vfe) {
            double yd_t = 0.0;
            for (uint32_t r = 0u; r < cur_n; r++) {
                double yv = (double)y_use[r];
                yd_t += (yv * yv) / (double)sn2;
            }
            *yd_out += yd_t;
            *logdet_d_out += (double)cur_n * log_sn2;
        } else {
            // B_tile = K_tile * L_m^{-T}  [cur_n x m]
            if (bm_sme_present()) {
                st = bm_sme_sgemm(cur_n, m, m, k_tile, lm_inv_t, b_tile, threads);
            } else {
                for (uint32_t r = 0u; r < cur_n; r++) {
                    const float *kr = k_tile + (size_t)r * m;
                    float *br = b_tile + (size_t)r * m;
                    for (uint32_t c = 0u; c < m; c++) {
                        double s = 0.0;
                        for (uint32_t k = 0u; k <= c; k++) {
                            s += (double)kr[k] * (double)lm_inv_t[(size_t)k * m + c];
                        }
                        br[c] = (float)s;
                    }
                }
            }
            if (st != BM_OK) {
                gp_scratch_release(sc_slot, sc);
                return st;
            }

            // Row norms + scaling by d_i^{-1/2} (parallel across 10 P-cores).
            uint32_t parts = resolve_threads(threads, cur_n, 16u);
            sgpr_row_scale_job rj = {b_tile,  y + r0, y_sc,   pyd,   pld,
                                     ptq,     cur_n,  m,      parts, sf2,
                                     sn2,     inv_sn, log_sn2, is_fitc};
            if (parts > 1u) {
                bm_sme_pool_run(sgpr_row_scale_worker, &rj, parts);
            } else {
                sgpr_row_scale_worker(&rj, 0u);
            }
            for (uint32_t p = 0u; p < parts; p++) {
                *yd_out += pyd[p];
                *logdet_d_out += pld[p];
                *tr_q_out += ptq[p];
            }
            y_use = y_sc;
        }

        // Transpose b_tile [cur_n x m] -> b_tr [m x cur_n] (parallel!)
        transpose_f32_mt(b_tile, b_tr, cur_n, m, threads);

        // c_acc += b_tr * y_use  [m] (parallel across P-cores!)
        {
            uint32_t cparts = resolve_threads(threads, m, 8u);
            sgpr_c_accum_job cj = {b_tr, y_use, c_acc_out, m, cur_n, cparts};
            if (cparts > 1u) {
                bm_sme_pool_run(sgpr_c_accum_worker, &cj, cparts);
            } else {
                sgpr_c_accum_worker(&cj, 0u);
            }
        }

        // a_tile = b_tr * b_tile  [m x m]
        if (bm_sme_present()) {
            st = bm_sme_sgemm(m, m, cur_n, b_tr, b_tile, a_tile, threads);
        } else {
            for (uint32_t i = 0u; i < m; i++) {
                const float *bi = b_tr + (size_t)i * cur_n;
                for (uint32_t j = 0u; j < m; j++) {
                    const float *bj = b_tr + (size_t)j * cur_n;
                    double s = 0.0;
                    for (uint32_t r = 0u; r < cur_n; r++) {
                        s += (double)bi[r] * (double)bj[r];
                    }
                    a_tile[(size_t)i * m + j] = (float)s;
                }
            }
        }
        if (st != BM_OK) {
            gp_scratch_release(sc_slot, sc);
            return st;
        }
        for (size_t idx = 0u; idx < mm; idx++) {
            a_acc_out[idx] += (double)a_tile[idx];
        }
    }

    gp_scratch_release(sc_slot, sc);
    return BM_OK;
}

bm_status bm_cpu_gp_sgpr_fit_f32(const bm_gp_sgpr_desc *desc, const float *x,
                                 const float *y, const float *z,
                                 const float *lengthscales, float *lm_out,
                                 float *la_out, float *alpha_m_out,
                                 const bm_gp_params *params,
                                 bm_gp_sgpr_info *info)
{
    bm_status st = bm_gp_sgpr_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (x == NULL || y == NULL || z == NULL || lm_out == NULL ||
        la_out == NULL || alpha_m_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = desc->n;
    const uint32_t m = desc->m;
    const uint32_t d = desc->d;
    const size_t x_b = (size_t)n * d * sizeof(float);
    const size_t y_b = (size_t)n * sizeof(float);
    const size_t z_b = (size_t)m * d * sizeof(float);
    const size_t ls_b =
        (lengthscales != NULL) ? ((size_t)d * sizeof(float)) : 0u;
    const size_t mm_b = (size_t)m * m * sizeof(float);
    const size_t am_b = (size_t)m * sizeof(float);
    ptr_range outs[3] = {{lm_out, mm_b}, {la_out, mm_b}, {alpha_m_out, am_b}};
    ptr_range ins[4] = {
        {x, x_b}, {y, y_b}, {z, z_b}, {lengthscales, ls_b}};
    if (check_all_overlaps(outs, 3u, ins, 4u)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = (params != NULL) ? params->threads : 0u;

    // 1. K_mm = K(Z, Z) + jitter * I -> L_m = chol(K_mm)
    bm_gp_kernel_desc kmm_d = {m, m, d, desc->kernel, BM_GP_KERNEL_SYMMETRIC};
    kmm_d.kernel.noise_std = sqrtf(desc->jitter);
    st = cpu_gp_kernel_core_f32(&kmm_d, z, z, lengthscales, 0u, m, lm_out, NULL,
                                threads);
    if (st != BM_OK) return st;

    int32_t chol_info = 0;
    st = bm_cpu_spotrf(BM_LAPACK_LOWER, m, lm_out, m, &chol_info, threads);
    if (st != BM_OK) return st;
    if (chol_info > 0) {
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->spd_fail_row = (uint32_t)chol_info;
        }
        return BM_ERR_RANGE;
    }
    for (uint32_t r = 0u; r < m; r++) {
        float dg = lm_out[(size_t)r * m + r];
        if (!isfinite(dg)) return BM_ERR_NONFINITE;
        if (dg <= 0.0f) {
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->spd_fail_row = r + 1u;
            }
            return BM_ERR_RANGE;
        }
        if (r + 1u < m) {
            memset(lm_out + (size_t)r * m + r + 1u, 0,
                   (size_t)(m - r - 1u) * sizeof(float));
        }
    }

    // 2. Choose VFE raw fast path (factors L_m^{-1} out of N-row loop) or general path
    const float sf2_f = desc->kernel.signal_std * desc->kernel.signal_std;
    const int use_vfe_raw =
        (desc->method == BM_GP_SGPR_VFE && desc->jitter >= 1e-6f * sf2_f &&
         m >= 64u)
            ? 1
            : 0;
    float *lm_inv =
        use_vfe_raw ? NULL : (float *)calloc((size_t)m * m, sizeof(float));
    float *lm_inv_t = use_vfe_raw ? NULL : (float *)malloc(mm_b);
    double *a_acc = (double *)malloc((size_t)m * m * sizeof(double));
    double *c_acc = (double *)malloc((size_t)m * sizeof(double));
    if ((!use_vfe_raw && (lm_inv == NULL || lm_inv_t == NULL)) ||
        a_acc == NULL || c_acc == NULL) {
        free(lm_inv);
        free(lm_inv_t);
        free(a_acc);
        free(c_acc);
        return BM_ERR_MEMORY;
    }
    if (!use_vfe_raw) {
        for (uint32_t i = 0u; i < m; i++) {
            lm_inv[(size_t)i * m + i] = 1.0f;
        }
        st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                          BM_LAPACK_NON_UNIT, m, m, 1.0f, lm_out, m, lm_inv, m,
                          threads);
        if (st == BM_OK) {
            transpose_f32(lm_inv, lm_inv_t, m, m);
        }
    }

    // 3. Tiled O(N M^2) accumulation
    double yd = 0.0, logdet_d = 0.0, tr_q = 0.0;
    if (st == BM_OK) {
        st = bm_cpu_gp_sgpr_accum_range_f32(desc, x, y, z, lengthscales,
                                            lm_inv_t, 0u, n, a_acc, c_acc, &yd,
                                            &logdet_d, &tr_q, threads);
    }
    free(lm_inv);
    free(lm_inv_t);
    if (st != BM_OK) {
        free(a_acc);
        free(c_acc);
        return st;
    }

    // 4. Form symmetric A = I_M + ... and c = L_m^{-1} K^T D^{-1} y
    if (use_vfe_raw) {
        const double sn2_d =
            (double)desc->kernel.noise_std * (double)desc->kernel.noise_std;
        st = bm_cpu_gp_vfe_congruence_f64(lm_out, a_acc, c_acc, m, sn2_d,
                                          la_out, alpha_m_out, &tr_q, threads);
        free(a_acc);
        free(c_acc);
        if (st != BM_OK) return st;
    } else {
        for (uint32_t r = 0u; r < m; r++) {
            alpha_m_out[r] = (float)c_acc[r];
            for (uint32_t c = r; c < m; c++) {
                double v = 0.5 * (a_acc[(size_t)r * m + c] +
                                  a_acc[(size_t)c * m + r]);
                if (r == c) v += 1.0;
                la_out[(size_t)r * m + c] = (float)v;
                la_out[(size_t)c * m + r] = (float)v;
            }
        }
        free(a_acc);
        free(c_acc);
    }

    chol_info = 0;
    st = bm_cpu_spotrf(BM_LAPACK_LOWER, m, la_out, m, &chol_info, threads);
    if (st != BM_OK) return st;
    if (chol_info > 0) {
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->spd_fail_row = (uint32_t)chol_info;
        }
        return BM_ERR_RANGE;
    }
    double logdet_la = 0.0;
    for (uint32_t r = 0u; r < m; r++) {
        float dg = la_out[(size_t)r * m + r];
        if (!isfinite(dg)) return BM_ERR_NONFINITE;
        if (dg <= 0.0f) {
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->spd_fail_row = r + 1u;
            }
            return BM_ERR_RANGE;
        }
        logdet_la += log((double)dg);
        if (r + 1u < m) {
            memset(la_out + (size_t)r * m + r + 1u, 0,
                   (size_t)(m - r - 1u) * sizeof(float));
        }
    }

    // 5. Solve beta = L_A^{-1} c_acc, then alpha_m = L_m^{-T} L_A^{-T} beta
    st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                      BM_LAPACK_NON_UNIT, m, 1u, 1.0f, la_out, m, alpha_m_out,
                      1u, threads);
    if (st != BM_OK) return st;

    double beta2 = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double bv = (double)alpha_m_out[i];
        beta2 += bv * bv;
    }

    st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_TRANS,
                      BM_LAPACK_NON_UNIT, m, 1u, 1.0f, la_out, m, alpha_m_out,
                      1u, threads);
    if (st != BM_OK) return st;
    st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_TRANS,
                      BM_LAPACK_NON_UNIT, m, 1u, 1.0f, lm_out, m, alpha_m_out,
                      1u, threads);
    if (st != BM_OK) return st;
    if (check_vec_finite_f32(alpha_m_out, m) != BM_OK) {
        return BM_ERR_NONFINITE;
    }

    const double sf2 =
        (double)desc->kernel.signal_std * (double)desc->kernel.signal_std;
    const double sn2 =
        (double)desc->kernel.noise_std * (double)desc->kernel.noise_std;
    double trace_pen = 0.0;
    if (desc->method == BM_GP_SGPR_VFE) {
        double tr_diff = (double)n * sf2 - tr_q;
        if (tr_diff < 0.0) tr_diff = 0.0;
        trace_pen = 0.5 * tr_diff / sn2;
    }
    const double quad = yd - beta2;
    const double logdet_half = 0.5 * logdet_d + logdet_la;
    const double elbo =
        -0.5 * (double)n * GP_LOG_2PI_D - logdet_half - 0.5 * quad - trace_pen;

    if (info != NULL) {
        info->elbo = elbo;
        info->trace_penalty = trace_pen;
        info->logdet_half = logdet_half;
        info->spd_fail_row = 0u;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_sgpr_predict_range_f32(const bm_gp_sgpr_predict_desc *desc,
                                 const float *z, const float *lm_factor,
                                 const float *la_factor, const float *alpha_m,
                                 const float *x_test, const float *lengthscales,
                                 uint32_t t_start, uint32_t t_end,
                                 float *mean_out, float *var_out,
                                 uint32_t threads)
{
    if (t_start >= t_end) {
        return BM_OK;
    }
    const uint32_t m = desc->m;
    const uint32_t cur_test = t_end - t_start;
    const uint32_t d = desc->d;
    const int obs_var = (desc->flags & BM_GP_PREDICT_OBS_VAR) != 0u;
    const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
    const float sn2 = obs_var
                          ? (desc->kernel.noise_std * desc->kernel.noise_std)
                          : 0.0f;

    bm_status st = check_vec_finite_f32(alpha_m, m);
    if (st != BM_OK) return st;
    if (var_out != NULL) {
        for (uint32_t i = 0u; i < m; i++) {
            const float *lr0 = lm_factor + (size_t)i * m;
            const float *lr1 = la_factor + (size_t)i * m;
            if (check_vec_finite_f32(lr0, i + 1u) != BM_OK ||
                check_vec_finite_f32(lr1, i + 1u) != BM_OK) {
                return BM_ERR_NONFINITE;
            }
            if (lr0[i] <= 0.0f || lr1[i] <= 0.0f) return BM_ERR_RANGE;
        }
    }

    const size_t ks_el = (size_t)cur_test * m;
    float *k_star = (float *)malloc(ks_el * sizeof(float));
    if (k_star == NULL) return BM_ERR_MEMORY;

    bm_gp_kernel_desc kd = {cur_test, m, d, desc->kernel, 0u};
    st = cpu_gp_kernel_core_f32(&kd, x_test + (size_t)t_start * d, z,
                                lengthscales, 0u, cur_test, k_star, NULL,
                                threads);
    if (st != BM_OK) {
        free(k_star);
        return st;
    }
    for (uint32_t i = 0u; i < cur_test; i++) {
        const float *kr = k_star + (size_t)i * m;
        double s = 0.0;
        for (uint32_t j = 0u; j < m; j++) {
            s += (double)kr[j] * (double)alpha_m[j];
        }
        mean_out[t_start + i] = (float)s;
    }

    if (var_out != NULL) {
        float *v1 = (float *)malloc(ks_el * sizeof(float));
        float *v2 = (float *)malloc(ks_el * sizeof(float));
        if (v1 == NULL || v2 == NULL) {
            free(v1);
            free(v2);
            free(k_star);
            return BM_ERR_MEMORY;
        }
        transpose_f32(k_star, v1, cur_test, m);
        st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                          BM_LAPACK_NON_UNIT, m, cur_test, 1.0f, lm_factor, m,
                          v1, cur_test, threads);
        if (st == BM_OK) {
            memcpy(v2, v1, ks_el * sizeof(float));
            st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                              BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, m,
                              cur_test, 1.0f, la_factor, m, v2, cur_test,
                              threads);
        }
        if (st == BM_OK) {
            for (uint32_t i = 0u; i < cur_test; i++) {
                double n1 = 0.0, n2 = 0.0;
                for (uint32_t k = 0u; k < m; k++) {
                    double a = (double)v1[(size_t)k * cur_test + i];
                    double b = (double)v2[(size_t)k * cur_test + i];
                    n1 += a * a;
                    n2 += b * b;
                }
                double vr = (double)sf2 - n1 + n2;
                if (vr < 0.0) vr = 0.0;
                var_out[t_start + i] = (float)(vr + (double)sn2);
            }
        }
        free(v1);
        free(v2);
    }

    free(k_star);
    return st;
}

bm_status bm_cpu_gp_sgpr_predict_f32(const bm_gp_sgpr_predict_desc *desc,
                                     const float *z, const float *lm_factor,
                                     const float *la_factor,
                                     const float *alpha_m, const float *x_test,
                                     const float *lengthscales, float *mean_out,
                                     float *var_out, const bm_gp_params *params,
                                     bm_gp_info *info)
{
    bm_status st = bm_gp_sgpr_predict_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;
    const int need_var = (var_out != NULL);
    if (z == NULL || alpha_m == NULL || x_test == NULL || mean_out == NULL ||
        (need_var && (lm_factor == NULL || la_factor == NULL))) {
        return BM_ERR_ARG;
    }
    const size_t z_b = (size_t)desc->m * desc->d * sizeof(float);
    const size_t mm_b = need_var ? ((size_t)desc->m * desc->m * sizeof(float))
                                 : 0u;
    const size_t am_b = (size_t)desc->m * sizeof(float);
    const size_t xt_b = (size_t)desc->n_test * desc->d * sizeof(float);
    const size_t ls_b =
        (lengthscales != NULL) ? ((size_t)desc->d * sizeof(float)) : 0u;
    const size_t out_b = (size_t)desc->n_test * sizeof(float);
    ptr_range outs[2] = {{mean_out, out_b}, {var_out, need_var ? out_b : 0u}};
    ptr_range ins[6] = {{z, z_b},
                        {lm_factor, mm_b},
                        {la_factor, mm_b},
                        {alpha_m, am_b},
                        {x_test, xt_b},
                        {lengthscales, ls_b}};
    if (check_all_overlaps(outs, 2u, ins, 6u)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = (params != NULL) ? params->threads : 0u;
    st = bm_cpu_gp_sgpr_predict_range_f32(desc, z, lm_factor, la_factor,
                                          alpha_m, x_test, lengthscales, 0u,
                                          desc->n_test, mean_out, var_out,
                                          threads);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 6. Matrix-Free Preconditioned Conjugate Gradient + Pivoted-Cholesky Precond
// ---------------------------------------------------------------------------

// Small r x r lower Cholesky in double (r <= 64).
static int small_chol_f64(double *a, uint32_t r)
{
    for (uint32_t j = 0u; j < r; j++) {
        double s = a[(size_t)j * r + j];
        for (uint32_t k = 0u; k < j; k++) {
            double v = a[(size_t)j * r + k];
            s -= v * v;
        }
        if (!(s > 0.0) || !isfinite(s)) {
            return 0;
        }
        double d = sqrt(s);
        a[(size_t)j * r + j] = d;
        for (uint32_t i = j + 1u; i < r; i++) {
            double t = a[(size_t)i * r + j];
            for (uint32_t k = 0u; k < j; k++) {
                t -= a[(size_t)i * r + k] * a[(size_t)j * r + k];
            }
            a[(size_t)i * r + j] = t / d;
        }
        for (uint32_t i = 0u; i < j; i++) {
            a[(size_t)i * r + j] = 0.0;
        }
    }
    return 1;
}

static void small_potrs_f64(const double *l, uint32_t r, uint32_t nrhs,
                            double *rhs)
{
    for (uint32_t c = 0u; c < nrhs; c++) {
        for (uint32_t i = 0u; i < r; i++) {
            double s = rhs[(size_t)i * nrhs + c];
            for (uint32_t k = 0u; k < i; k++) {
                s -= l[(size_t)i * r + k] * rhs[(size_t)k * nrhs + c];
            }
            rhs[(size_t)i * nrhs + c] = s / l[(size_t)i * r + i];
        }
        for (uint32_t i = r; i > 0u; i--) {
            uint32_t row = i - 1u;
            double s = rhs[(size_t)row * nrhs + c];
            for (uint32_t k = row + 1u; k < r; k++) {
                s -= l[(size_t)k * r + row] * rhs[(size_t)k * nrhs + c];
            }
            rhs[(size_t)row * nrhs + c] = s / l[(size_t)row * r + row];
        }
    }
}

bm_status bm_cpu_gp_cg_solve_f32(const bm_gp_cg_desc *desc, const float *x,
                                 const float *lengthscales, const float *b,
                                 float *v_out, const bm_gp_params *params,
                                 bm_gp_cg_info *info)
{
    bm_status st = bm_gp_cg_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (x == NULL || b == NULL || v_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = desc->n;
    const uint32_t d = desc->d;
    const uint32_t rc = desc->r;
    const size_t x_b = (size_t)n * d * sizeof(float);
    const size_t ls_b =
        (lengthscales != NULL) ? ((size_t)d * sizeof(float)) : 0u;
    const size_t nr_b = (size_t)n * rc * sizeof(float);
    ptr_range outs[1] = {{v_out, nr_b}};
    ptr_range ins[3] = {{x, x_b}, {lengthscales, ls_b}, {b, nr_b}};
    if (check_all_overlaps(outs, 1u, ins, 3u)) {
        return BM_ERR_ARG;
    }

    float inv_ls[BM_GP_MAX_DIM];
    st = build_inv_ls(&desc->kernel, lengthscales, d, inv_ls);
    if (st != BM_OK) return st;
    st = check_vec_finite_f32(b, (size_t)n * rc);
    if (st != BM_OK) return st;

    const uint32_t threads = (params != NULL) ? params->threads : 0u;
    const uint32_t max_iters =
        (desc->max_iters == 0u) ? GP_DEFAULT_CG_ITERS : desc->max_iters;
    const float tol = (desc->tol == 0.0f) ? GP_DEFAULT_CG_TOL : desc->tol;
    const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
    const float sn2 = desc->kernel.noise_std * desc->kernel.noise_std;
    const float rq_alpha = desc->kernel.rq_alpha;
    const float inv_2alpha =
        (desc->kernel.type == BM_GP_KERNEL_RQ) ? (0.5f / rq_alpha) : 0.0f;

    float *x_s = (float *)malloc(x_b);
    float *nx = (float *)malloc((size_t)n * sizeof(float));
    float *r_vec = (float *)malloc(nr_b);
    float *z_vec = (float *)malloc(nr_b);
    float *p_vec = (float *)malloc(nr_b);
    float *q_vec = (float *)malloc(nr_b);
    if (x_s == NULL || nx == NULL || r_vec == NULL || z_vec == NULL ||
        p_vec == NULL || q_vec == NULL) {
        free(x_s);
        free(nx);
        free(r_vec);
        free(z_vec);
        free(p_vec);
        free(q_vec);
        return BM_ERR_MEMORY;
    }

    float max_norm2 = 0.0f;
    st = prepare_scaled_xy(x, n, NULL, 0u, d, inv_ls, x_s, nx, NULL, NULL,
                           &max_norm2);
    if (st != BM_OK) {
        free(x_s);
        free(nx);
        free(r_vec);
        free(z_vec);
        free(p_vec);
        free(q_vec);
        return st;
    }

    // Build rank-r Pivoted-Cholesky Woodbury preconditioner (if requested).
    uint32_t req_rank = desc->precond_rank;
    if (req_rank > n) req_rank = n;
    uint32_t eff_rank = 0u;
    float *lr_mat = NULL; // [n, req_rank]
    double *cr_chol = NULL; // [eff_rank, eff_rank]
    if (req_rank > 0u) {
        lr_mat = (float *)calloc((size_t)n * req_rank, sizeof(float));
        float *diag = (float *)malloc((size_t)n * sizeof(float));
        if (lr_mat == NULL || diag == NULL) {
            free(lr_mat);
            free(diag);
            free(x_s);
            free(nx);
            free(r_vec);
            free(z_vec);
            free(p_vec);
            free(q_vec);
            return BM_ERR_MEMORY;
        }
        for (uint32_t i = 0u; i < n; i++) {
            diag[i] = sf2;
        }
        const float stop_thr = 1e-7f * sf2;
        for (uint32_t k = 0u; k < req_rank; k++) {
            uint32_t piv = 0u;
            float best = -1.0f;
            for (uint32_t i = 0u; i < n; i++) {
                if (diag[i] > best) {
                    best = diag[i];
                    piv = i;
                }
            }
            if (best <= stop_thr) {
                break;
            }
            float sq_piv = sqrtf(best);
            float inv_sq = 1.0f / sq_piv;
            const float *xp = x_s + (size_t)piv * d;
            float lp_row[BM_GP_MAX_PRECOND_RANK];
            for (uint32_t s = 0u; s < k; s++) {
                lp_row[s] = lr_mat[(size_t)piv * req_rank + s];
            }
            for (uint32_t i = 0u; i < n; i++) {
                float kij;
                if (i == piv) {
                    kij = sf2;
                } else {
                    float r2 = direct_dist2_neon(x_s + (size_t)i * d, xp, d);
                    kij = eval_kernel_f32(desc->kernel.type, r2, sf2, rq_alpha,
                                          inv_2alpha);
                }
                float *li = lr_mat + (size_t)i * req_rank;
                float dot = 0.0f;
                for (uint32_t s = 0u; s < k; s++) {
                    dot = fmaf(lp_row[s], li[s], dot);
                }
                float val = (i == piv) ? sq_piv : ((kij - dot) * inv_sq);
                li[k] = val;
                float nd = diag[i] - val * val;
                diag[i] = (i == piv || nd < 0.0f) ? 0.0f : nd;
            }
            eff_rank = k + 1u;
        }
        free(diag);

        if (eff_rank > 0u) {
            cr_chol =
                (double *)calloc((size_t)eff_rank * eff_rank, sizeof(double));
            if (cr_chol == NULL) {
                free(lr_mat);
                free(x_s);
                free(nx);
                free(r_vec);
                free(z_vec);
                free(p_vec);
                free(q_vec);
                return BM_ERR_MEMORY;
            }
            const double inv_sn2 = 1.0 / (double)sn2;
            for (uint32_t i = 0u; i < n; i++) {
                const float *li = lr_mat + (size_t)i * req_rank;
                for (uint32_t a = 0u; a < eff_rank; a++) {
                    double la = (double)li[a] * inv_sn2;
                    for (uint32_t b_idx = 0u; b_idx <= a; b_idx++) {
                        cr_chol[(size_t)a * eff_rank + b_idx] +=
                            la * (double)li[b_idx];
                    }
                }
            }
            for (uint32_t a = 0u; a < eff_rank; a++) {
                cr_chol[(size_t)a * eff_rank + a] += 1.0;
                for (uint32_t b_idx = a + 1u; b_idx < eff_rank; b_idx++) {
                    cr_chol[(size_t)a * eff_rank + b_idx] =
                        cr_chol[(size_t)b_idx * eff_rank + a];
                }
            }
            if (!small_chol_f64(cr_chol, eff_rank)) {
                free(cr_chol);
                cr_chol = NULL;
                eff_rank = 0u;
            }
        }
    }

    // Initialize V = 0, R = B, compute ||B_c||_2^2 per column.
    memset(v_out, 0, nr_b);
    memcpy(r_vec, b, nr_b);
    double b2[BM_GP_MAX_MVM_RHS];
    double r2[BM_GP_MAX_MVM_RHS];
    double rz[BM_GP_MAX_MVM_RHS];
    uint8_t col_done[BM_GP_MAX_MVM_RHS];
    memset(b2, 0, sizeof b2);
    for (uint32_t i = 0u; i < n; i++) {
        const float *bi = b + (size_t)i * rc;
        for (uint32_t c = 0u; c < rc; c++) {
            double v = (double)bi[c];
            b2[c] += v * v;
        }
    }
    const double tol2 = (double)tol * (double)tol;
    uint32_t active = 0u;
    for (uint32_t c = 0u; c < rc; c++) {
        r2[c] = b2[c];
        if (b2[c] == 0.0) {
            col_done[c] = 1u;
        } else {
            col_done[c] = 0u;
            active++;
        }
    }

    const float inv_diag = 1.0f / (sf2 + sn2);
    const double inv_sn2 = (sn2 > 0.0f) ? (1.0 / (double)sn2) : 0.0;
    const double inv_sn4 = inv_sn2 * inv_sn2;
    double w_rhs[BM_GP_MAX_PRECOND_RANK * BM_GP_MAX_MVM_RHS];

    // Apply preconditioner Z = P^{-1} R.
    if (eff_rank > 0u) {
        memset(w_rhs, 0, (size_t)eff_rank * rc * sizeof(double));
        for (uint32_t i = 0u; i < n; i++) {
            const float *li = lr_mat + (size_t)i * req_rank;
            const float *ri = r_vec + (size_t)i * rc;
            for (uint32_t a = 0u; a < eff_rank; a++) {
                double la = (double)li[a];
                for (uint32_t c = 0u; c < rc; c++) {
                    w_rhs[(size_t)a * rc + c] += la * (double)ri[c];
                }
            }
        }
        small_potrs_f64(cr_chol, eff_rank, rc, w_rhs);
        for (uint32_t i = 0u; i < n; i++) {
            const float *li = lr_mat + (size_t)i * req_rank;
            const float *ri = r_vec + (size_t)i * rc;
            float *zi = z_vec + (size_t)i * rc;
            for (uint32_t c = 0u; c < rc; c++) {
                double lw = 0.0;
                for (uint32_t a = 0u; a < eff_rank; a++) {
                    lw += (double)li[a] * w_rhs[(size_t)a * rc + c];
                }
                zi[c] = (float)(inv_sn2 * (double)ri[c] - inv_sn4 * lw);
            }
        }
    } else {
        for (size_t i = 0u; i < (size_t)n * rc; i++) {
            z_vec[i] = r_vec[i] * inv_diag;
        }
    }

    memcpy(p_vec, z_vec, nr_b);
    memset(rz, 0, sizeof rz);
    for (uint32_t i = 0u; i < n; i++) {
        const float *ri = r_vec + (size_t)i * rc;
        const float *zi = z_vec + (size_t)i * rc;
        for (uint32_t c = 0u; c < rc; c++) {
            rz[c] += (double)ri[c] * (double)zi[c];
        }
    }

    bm_gp_mvm_desc mvm_d = {n, d, rc, desc->kernel, 0u};
    uint32_t iters_done = 0u;
    int converged = (active == 0u) ? 1 : 0;
    int breakdown = 0;
    int nonfinite = 0;

    for (uint32_t it = 0u; it < max_iters && active > 0u; it++) {
        st = cpu_gp_mvm_core_f32(&mvm_d, x_s, nx, max_norm2, p_vec, 0u, n,
                                 q_vec, threads);
        if (st != BM_OK) break;

        double pq[BM_GP_MAX_MVM_RHS];
        memset(pq, 0, sizeof pq);
        for (uint32_t i = 0u; i < n; i++) {
            const float *pi = p_vec + (size_t)i * rc;
            const float *qi = q_vec + (size_t)i * rc;
            for (uint32_t c = 0u; c < rc; c++) {
                pq[c] += (double)pi[c] * (double)qi[c];
            }
        }

        double alpha[BM_GP_MAX_MVM_RHS];
        for (uint32_t c = 0u; c < rc; c++) {
            if (col_done[c]) {
                alpha[c] = 0.0;
                continue;
            }
            if (!isfinite(pq[c]) || !isfinite(rz[c])) {
                nonfinite = 1;
                breakdown = 1;
                break;
            }
            if (pq[c] <= 0.0 || rz[c] <= 0.0) {
                breakdown = 1;
                break;
            }
            alpha[c] = rz[c] / pq[c];
            if (!isfinite(alpha[c])) {
                nonfinite = 1;
                breakdown = 1;
                break;
            }
        }
        if (breakdown) {
            break;
        }

        iters_done = it + 1u;
        memset(r2, 0, sizeof r2);
        for (uint32_t i = 0u; i < n; i++) {
            float *vi = v_out + (size_t)i * rc;
            float *ri = r_vec + (size_t)i * rc;
            const float *pi = p_vec + (size_t)i * rc;
            const float *qi = q_vec + (size_t)i * rc;
            for (uint32_t c = 0u; c < rc; c++) {
                if (col_done[c]) continue;
                float a = (float)alpha[c];
                vi[c] = fmaf(a, pi[c], vi[c]);
                float nr = fmaf(-a, qi[c], ri[c]);
                ri[c] = nr;
                r2[c] += (double)nr * (double)nr;
            }
        }

        active = 0u;
        for (uint32_t c = 0u; c < rc; c++) {
            if (col_done[c]) continue;
            if (!isfinite(r2[c])) {
                nonfinite = 1;
                breakdown = 1;
                break;
            }
            if (r2[c] <= tol2 * b2[c]) {
                col_done[c] = 1u;
            } else {
                active++;
            }
        }
        if (breakdown) {
            break;
        }
        if (active == 0u) {
            converged = 1;
            break;
        }
        if (it + 1u == max_iters) {
            break;
        }

        // Apply preconditioner Z = P^{-1} R.
        if (eff_rank > 0u) {
            memset(w_rhs, 0, (size_t)eff_rank * rc * sizeof(double));
            for (uint32_t i = 0u; i < n; i++) {
                const float *li = lr_mat + (size_t)i * req_rank;
                const float *ri = r_vec + (size_t)i * rc;
                for (uint32_t a = 0u; a < eff_rank; a++) {
                    double la = (double)li[a];
                    for (uint32_t c = 0u; c < rc; c++) {
                        w_rhs[(size_t)a * rc + c] += la * (double)ri[c];
                    }
                }
            }
            small_potrs_f64(cr_chol, eff_rank, rc, w_rhs);
            for (uint32_t i = 0u; i < n; i++) {
                const float *li = lr_mat + (size_t)i * req_rank;
                const float *ri = r_vec + (size_t)i * rc;
                float *zi = z_vec + (size_t)i * rc;
                for (uint32_t c = 0u; c < rc; c++) {
                    double lw = 0.0;
                    for (uint32_t a = 0u; a < eff_rank; a++) {
                        lw += (double)li[a] * w_rhs[(size_t)a * rc + c];
                    }
                    zi[c] = (float)(inv_sn2 * (double)ri[c] - inv_sn4 * lw);
                }
            }
        } else {
            for (size_t i = 0u; i < (size_t)n * rc; i++) {
                z_vec[i] = r_vec[i] * inv_diag;
            }
        }

        double rz_new[BM_GP_MAX_MVM_RHS];
        memset(rz_new, 0, sizeof rz_new);
        for (uint32_t i = 0u; i < n; i++) {
            const float *ri = r_vec + (size_t)i * rc;
            const float *zi = z_vec + (size_t)i * rc;
            for (uint32_t c = 0u; c < rc; c++) {
                if (!col_done[c]) {
                    rz_new[c] += (double)ri[c] * (double)zi[c];
                }
            }
        }
        double beta[BM_GP_MAX_MVM_RHS];
        for (uint32_t c = 0u; c < rc; c++) {
            if (col_done[c]) {
                beta[c] = 0.0;
                continue;
            }
            if (!isfinite(rz_new[c])) {
                nonfinite = 1;
                breakdown = 1;
                break;
            }
            if (rz_new[c] <= 0.0) {
                breakdown = 1;
                break;
            }
            beta[c] = rz_new[c] / rz[c];
            rz[c] = rz_new[c];
        }
        if (breakdown) {
            break;
        }
        for (uint32_t i = 0u; i < n; i++) {
            float *pi = p_vec + (size_t)i * rc;
            const float *zi = z_vec + (size_t)i * rc;
            for (uint32_t c = 0u; c < rc; c++) {
                pi[c] = col_done[c] ? 0.0f : fmaf((float)beta[c], pi[c], zi[c]);
            }
        }
    }

    double max_rel = 0.0;
    for (uint32_t c = 0u; c < rc; c++) {
        if (b2[c] > 0.0) {
            double rel = sqrt(r2[c] / b2[c]);
            if (rel > max_rel) max_rel = rel;
        }
    }

    free(cr_chol);
    free(lr_mat);
    free(x_s);
    free(nx);
    free(r_vec);
    free(z_vec);
    free(p_vec);
    free(q_vec);

    if (info != NULL) {
        info->rel_residual = max_rel;
        info->iters_done = iters_done;
        info->eff_precond_rank = eff_rank;
        info->converged = converged;
        info->gpu_ns = 0.0;
    }
    if (st != BM_OK) return st;
    if (nonfinite) return BM_ERR_NONFINITE;
    if (breakdown) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 7. Batched Bayesian Optimization Acquisition Engine (EI/LogEI/UCB/PI/qEI)
// ---------------------------------------------------------------------------

// Generates deterministic Common-Random-Numbers antithetic normal table
// z_tab[n_mc * q] via Philox4x32-10 + Box-Muller (bit-exact with Metal GPU).
static void build_qei_z_table(float *z_tab, uint32_t n_mc, uint32_t q,
                              uint64_t seed)
{
    const uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(seed >> 32);
    const uint32_t half = (n_mc + 1u) / 2u;
    for (uint32_t s = 0u; s < half; s++) {
        float *row_pos = z_tab + (size_t)(2u * s) * q;
        float *row_neg =
            (2u * s + 1u < n_mc) ? (z_tab + (size_t)(2u * s + 1u) * q) : NULL;
        for (uint32_t j = 0u; j < q; j += 4u) {
            float g4[4];
            gp_philox_normals4(s, j >> 2u, 0x4750424Fu, k0, k1, g4);
            for (uint32_t t = 0u; t < 4u && j + t < q; t++) {
                row_pos[j + t] = g4[t];
                if (row_neg != NULL) {
                    row_neg[j + t] = -g4[t];
                }
            }
        }
    }
}

typedef struct acq_job {
    const bm_gp_acq_desc *desc;
    const float *mean;
    const float *cov;
    const float *z_tab; // [n_mc, q] for QEI
    float *acq_out;
    uint32_t c_start;
    uint32_t c_end;
    uint32_t n_mc;
    uint32_t parts;
    float part_best_v[BM_GP_MAX_THREADS];
    uint32_t part_best_i[BM_GP_MAX_THREADS];
    int part_has_best[BM_GP_MAX_THREADS];
    int err; // atomic: 0=OK, 1=NONFINITE, 2=RANGE
} acq_job;

static void acq_worker(void *arg, uint32_t tid)
{
    acq_job *j = (acq_job *)arg;
    const bm_gp_acq_desc *desc = j->desc;
    const uint32_t total = j->c_end - j->c_start;
    const uint32_t chunk = (total + j->parts - 1u) / j->parts;
    const uint32_t lo = j->c_start + tid * chunk;
    const uint32_t hi = (lo + chunk < j->c_end) ? (lo + chunk) : j->c_end;
    if (lo >= hi) {
        j->part_has_best[tid] = 0;
        return;
    }

    const int minimize = (desc->flags & BM_GP_ACQ_MINIMIZE) != 0u;
    const float f_best = desc->f_best;
    const float xi = desc->xi;
    const float kappa = desc->ucb_kappa;
    const bm_gp_acq_type type = desc->type;
    float best_v = -INFINITY;
    uint32_t best_i = lo;
    int has_best = 0;
    int local_err = 0;

    if (type != BM_GP_ACQ_QEI) {
        for (uint32_t i = lo; i < hi; i++) {
            float mu = j->mean[i];
            float vr = j->cov[i];
            if (!isfinite(mu) || !isfinite(vr)) {
                local_err |= 1;
                j->acq_out[i] = 0.0f;
                continue;
            }
            if (vr < 0.0f) {
                local_err |= 2;
                j->acq_out[i] = 0.0f;
                continue;
            }
            float sd = sqrtf(vr);
            float delta = (minimize ? (f_best - mu) : (mu - f_best)) - xi;
            float val = 0.0f;
            if (type == BM_GP_ACQ_EI) {
                if (sd > 0.0f) {
                    float z = delta / sd;
                    float phi = GP_INV_SQRT2PI_F * gp_exp_f32(-0.5f * z * z);
                    val = fmaf(delta, gp_norm_cdf_f32(z), sd * phi);
                    if (val < 0.0f) val = 0.0f;
                } else {
                    val = delta > 0.0f ? delta : 0.0f;
                }
            } else if (type == BM_GP_ACQ_LOG_EI) {
                if (sd > 0.0f) {
                    float z = delta / sd;
                    val = gp_log_f32(sd) + gp_log_h_f32(z);
                } else {
                    val = (delta > 0.0f) ? gp_log_f32(delta)
                                         : GP_LOG_EI_ZERO_SENTINEL;
                }
            } else if (type == BM_GP_ACQ_UCB) {
                val = (minimize ? -mu : mu) + kappa * sd;
            } else { // BM_GP_ACQ_PI
                if (sd > 0.0f) {
                    val = gp_norm_cdf_f32(delta / sd);
                } else {
                    val = (delta > 0.0f) ? 1.0f : 0.0f;
                }
            }
            if (!isfinite(val)) {
                local_err |= 1;
                val = 0.0f;
            }
            j->acq_out[i] = val;
            if (!has_best || val > best_v || (val == best_v && i < best_i)) {
                best_v = val;
                best_i = i;
                has_best = 1;
            }
        }
    } else {
        const uint32_t q = desc->q;
        const uint32_t qq = q * q;
        const uint32_t n_mc = j->n_mc;
        const float inv_mc = 1.0f / (float)n_mc;
        const float sign = minimize ? -1.0f : 1.0f;

        for (uint32_t i = lo; i < hi; i++) {
            const float *mu = j->mean + (size_t)i * q;
            const float *cm = j->cov + (size_t)i * qq;
            float l_mat[BM_GP_MAX_Q * BM_GP_MAX_Q];
            float delta_q[BM_GP_MAX_Q];
            int bad_nf = 0, bad_rng = 0;
            float max_diag = 0.0f;
            for (uint32_t r = 0u; r < q; r++) {
                if (!isfinite(mu[r])) bad_nf = 1;
                delta_q[r] =
                    (minimize ? (f_best - mu[r]) : (mu[r] - f_best)) - xi;
                float dg = cm[r * q + r];
                if (!isfinite(dg)) bad_nf = 1;
                if (dg > max_diag) max_diag = dg;
                for (uint32_t c = 0u; c < q; c++) {
                    if (!isfinite(cm[r * q + c])) bad_nf = 1;
                }
            }
            if (bad_nf) {
                local_err |= 1;
                j->acq_out[i] = 0.0f;
                continue;
            }
            // PSD-tolerant Cholesky of q x q covariance.
            const float neg_tol = -1e-5f * (max_diag > 1.0f ? max_diag : 1.0f);
            for (uint32_t r = 0u; r < q; r++) {
                for (uint32_t c = 0u; c < r; c++) {
                    float s = 0.5f * (cm[r * q + c] + cm[c * q + r]);
                    for (uint32_t k = 0u; k < c; k++) {
                        s = fmaf(-l_mat[r * q + k], l_mat[c * q + k], s);
                    }
                    float lc = l_mat[c * q + c];
                    l_mat[r * q + c] = (lc > 0.0f) ? (s / lc) : 0.0f;
                }
                float dval = cm[r * q + r];
                for (uint32_t k = 0u; k < r; k++) {
                    float lv = l_mat[r * q + k];
                    dval = fmaf(-lv, lv, dval);
                }
                if (dval < neg_tol) {
                    bad_rng = 1;
                    break;
                }
                l_mat[r * q + r] = (dval > 0.0f) ? sqrtf(dval) : 0.0f;
                for (uint32_t c = r + 1u; c < q; c++) {
                    l_mat[r * q + c] = 0.0f;
                }
            }
            if (bad_rng) {
                local_err |= 2;
                j->acq_out[i] = 0.0f;
                continue;
            }
            double sum_imp = 0.0;
            for (uint32_t s = 0u; s < n_mc; s++) {
                const float *zs = j->z_tab + (size_t)s * q;
                float best_imp = 0.0f;
                for (uint32_t r = 0u; r < q; r++) {
                    float lz = 0.0f;
                    const float *lr = l_mat + r * q;
                    for (uint32_t c = 0u; c <= r; c++) {
                        lz = fmaf(lr[c], zs[c], lz);
                    }
                    float imp = delta_q[r] + sign * lz;
                    if (imp > best_imp) best_imp = imp;
                }
                sum_imp += (double)best_imp;
            }
            float val = (float)(sum_imp * (double)inv_mc);
            if (!isfinite(val)) {
                local_err |= 1;
                val = 0.0f;
            }
            j->acq_out[i] = val;
            if (!has_best || val > best_v || (val == best_v && i < best_i)) {
                best_v = val;
                best_i = i;
                has_best = 1;
            }
        }
    }

    if (local_err != 0) {
        __atomic_fetch_or(&j->err, local_err, __ATOMIC_RELAXED);
    }
    j->part_best_v[tid] = best_v;
    j->part_best_i[tid] = best_i;
    j->part_has_best[tid] = has_best;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_acq_range_f32(const bm_gp_acq_desc *desc, const float *mean,
                        const float *cov_or_var, uint32_t c_start,
                        uint32_t c_end, float *acq_out, float *best_val_out,
                        uint32_t *best_idx_out, uint32_t threads)
{
    if (c_start >= c_end) {
        if (best_val_out != NULL) *best_val_out = -INFINITY;
        if (best_idx_out != NULL) *best_idx_out = 0u;
        return BM_OK;
    }
    const uint32_t n_mc =
        (desc->type == BM_GP_ACQ_QEI)
            ? (desc->n_mc == 0u ? GP_DEFAULT_ACQ_MC : desc->n_mc)
            : 0u;
    float *z_tab = NULL;
    int sc_slot = -1;
    if (desc->type == BM_GP_ACQ_QEI) {
        z_tab = (float *)gp_scratch_borrow(
            (size_t)n_mc * desc->q * sizeof(float), &sc_slot);
        if (z_tab == NULL) return BM_ERR_MEMORY;
        build_qei_z_table(z_tab, n_mc, desc->q, desc->seed);
    }

    const uint32_t rows = c_end - c_start;
    uint32_t parts = resolve_threads(
        threads, rows, (desc->type == BM_GP_ACQ_QEI) ? 16u : 256u);
    acq_job aj;
    memset(&aj, 0, sizeof aj);
    aj.desc = desc;
    aj.mean = mean;
    aj.cov = cov_or_var;
    aj.z_tab = z_tab;
    aj.acq_out = acq_out;
    aj.c_start = c_start;
    aj.c_end = c_end;
    aj.n_mc = n_mc;
    aj.parts = parts;
    if (parts > 1u) {
        bm_sme_pool_run(acq_worker, &aj, parts);
    } else {
        acq_worker(&aj, 0u);
    }
    if (z_tab != NULL) {
        gp_scratch_release(sc_slot, z_tab);
    }
    const int err = __atomic_load_n(&aj.err, __ATOMIC_RELAXED);
    if ((err & 1) != 0) return BM_ERR_NONFINITE;
    if ((err & 2) != 0) return BM_ERR_RANGE;

    float bv = -INFINITY;
    uint32_t bi = c_start;
    int have = 0;
    for (uint32_t p = 0u; p < parts; p++) {
        if (!aj.part_has_best[p]) continue;
        if (!have || aj.part_best_v[p] > bv ||
            (aj.part_best_v[p] == bv && aj.part_best_i[p] < bi)) {
            bv = aj.part_best_v[p];
            bi = aj.part_best_i[p];
            have = 1;
        }
    }
    if (best_val_out != NULL) *best_val_out = bv;
    if (best_idx_out != NULL) *best_idx_out = bi;
    return BM_OK;
}

bm_status bm_cpu_gp_acq_f32(const bm_gp_acq_desc *desc, const float *mean,
                            const float *cov_or_var, float *acq_out,
                            uint32_t *best_idx_out, const bm_gp_params *params,
                            bm_gp_acq_info *info)
{
    bm_status st = bm_gp_acq_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (mean == NULL || cov_or_var == NULL || acq_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t mean_b = (size_t)desc->n_cand * desc->q * sizeof(float);
    const size_t cov_b =
        (size_t)desc->n_cand * desc->q * desc->q * sizeof(float);
    const size_t out_b = (size_t)desc->n_cand * sizeof(float);
    const size_t bi_b = (best_idx_out != NULL) ? sizeof(uint32_t) : 0u;
    ptr_range outs[2] = {{acq_out, out_b}, {best_idx_out, bi_b}};
    ptr_range ins[2] = {{mean, mean_b}, {cov_or_var, cov_b}};
    if (check_all_overlaps(outs, 2u, ins, 2u)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = (params != NULL) ? params->threads : 0u;
    float bv = 0.0f;
    uint32_t bi = 0u;
    st = bm_cpu_gp_acq_range_f32(desc, mean, cov_or_var, 0u, desc->n_cand,
                                 acq_out, &bv, &bi, threads);
    if (st != BM_OK) return st;
    if (best_idx_out != NULL) *best_idx_out = bi;
    if (info != NULL) {
        info->best_val = (double)bv;
        info->best_idx = bi;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}
