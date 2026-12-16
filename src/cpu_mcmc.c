// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/mcmc.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Bayesian inference, HMC, stack-free iterative
// NUTS, zero-materialization SVGD, Parallel-Tempering MALA, and multi-chain
// convergence diagnostics (Split-R_hat and Geyer IPS ESS via baremetal FFT).
// Uses bm_sme_sgemm externally on large batched dense-precision and logistic
// regression workloads when SME2 is present; emits zero SVE/SME instructions
// in this translation.

#define MCMC_CPU_SCRATCH_SLOTS 4u
#define MCMC_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define MCMC_MAX_ELEMS ((size_t)1u << 30)
#define MCMC_MAX_FFT_LEN (1u << 22)
#define MCMC_SVGD_MED_SUB 128u
#define MCMC_PI_D 3.14159265358979323846264338327950288

static pthread_once_t g_mcmc_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_mcmc_pcores = 1u;

static void detect_mcmc_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_MCMC_MAX_THREADS) {
        cores = BM_MCMC_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_mcmc_pcores = cores;
}

static uint32_t mcmc_pcores(void)
{
    pthread_once(&g_mcmc_pcores_once, detect_mcmc_pcores);
    return g_mcmc_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? mcmc_pcores() : requested;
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

typedef struct mcmc_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} mcmc_scratch_slot;

static pthread_mutex_t g_mcmc_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static mcmc_scratch_slot g_mcmc_scratch[MCMC_CPU_SCRATCH_SLOTS];
static size_t g_mcmc_scratch_total_cap = 0u;

static void *mcmc_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= MCMC_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_mcmc_scratch_lock);
        for (uint32_t i = 0u; i < MCMC_CPU_SCRATCH_SLOTS; i++) {
            if (!g_mcmc_scratch[i].in_use && g_mcmc_scratch[i].cap >= bytes) {
                g_mcmc_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_mcmc_scratch[i].ptr;
                pthread_mutex_unlock(&g_mcmc_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < MCMC_CPU_SCRATCH_SLOTS; i++) {
            if (!g_mcmc_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_mcmc_scratch[i].cap;
                if (g_mcmc_scratch_total_cap - cur_cap + new_cap <=
                    MCMC_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_mcmc_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_mcmc_scratch_lock);
                        return NULL;
                    }
                    g_mcmc_scratch_total_cap =
                        g_mcmc_scratch_total_cap - cur_cap + new_cap;
                    g_mcmc_scratch[i].ptr = np;
                    g_mcmc_scratch[i].cap = new_cap;
                    g_mcmc_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_mcmc_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_mcmc_scratch_lock);
    }
    return malloc(bytes);
}

static void mcmc_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_mcmc_scratch_lock);
        g_mcmc_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_mcmc_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_mcmc_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_mcmc_scratch_lock);
    for (uint32_t i = 0u; i < MCMC_CPU_SCRATCH_SLOTS; i++) {
        free(g_mcmc_scratch[i].ptr);
        g_mcmc_scratch[i].ptr = NULL;
        g_mcmc_scratch[i].cap = 0u;
        g_mcmc_scratch[i].in_use = 0;
    }
    g_mcmc_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_mcmc_scratch_lock);
}

// ---------------------------------------------------------------------------
// Bit-Identical Deterministic Math & Philox4x32-10 PRNG (Shared with MSL)
// ---------------------------------------------------------------------------

static inline uint32_t f32_to_bits(float v)
{
    uint32_t b;
    memcpy(&b, &v, sizeof b);
    return b;
}

static inline float bits_to_f32(uint32_t b)
{
    float v;
    memcpy(&v, &b, sizeof v);
    return v;
}

static inline float mcmc_expf(float x)
{
    if (!(x == x)) {
        return x;
    }
    if (x >= 88.72283935546875f) {
        return INFINITY;
    }
    if (x <= -87.3365478515625f) {
        return 0.0f;
    }
    const float kf = rintf(x * 1.4426950408889634f);
    float r = fmaf(kf, -0.693145751953125f, x);
    r = fmaf(kf, -1.428606765330187e-6f, r);
    float p = 1.9841269841269841e-4f;
    p = fmaf(p, r, 1.3888888888888889e-3f);
    p = fmaf(p, r, 8.3333333333333332e-3f);
    p = fmaf(p, r, 4.1666666666666664e-2f);
    p = fmaf(p, r, 1.6666666666666666e-1f);
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r * r, r + 1.0f);
    const int32_t k = (int32_t)kf;
    if (k == 128) {
        return (p * 0x1.0p64f) * 0x1.0p64f;
    }
    return p * bits_to_f32((uint32_t)(k + 127) << 23);
}

static inline float mcmc_logf(float x)
{
    if (!(x == x) || x < 0.0f) {
        return NAN;
    }
    if (x == 0.0f) {
        return -INFINITY;
    }
    if (!isfinite(x)) {
        return INFINITY;
    }
    uint32_t u = f32_to_bits(x);
    int32_t e = 0;
    if (u < 0x00800000u) {
        x *= 0x1.0p24f;
        u = f32_to_bits(x);
        e = -24;
    }
    e += (int32_t)(u >> 23) - 127;
    float m = bits_to_f32((u & 0x007FFFFFu) | 0x3F800000u);
    if (m >= 1.4142135623730951f) {
        m *= 0.5f;
        e += 1;
    }
    const float t = (m - 1.0f) / (m + 1.0f);
    const float s = t * t;
    float p = fmaf(s, 0.1111111111f, 0.1428571429f);
    p = fmaf(s, p, 0.2f);
    p = fmaf(s, p, 0.3333333333f);
    const float lm = fmaf(2.0f * t * s, p, 2.0f * t);
    const float ef = (float)e;
    return fmaf(ef, 0.693145751953125f, fmaf(ef, 1.428606765330187e-6f, lm));
}

static inline float mcmc_log1pf_pos(float e)
{
    if (e < 1e-2f) {
        float p = fmaf(e, -0.25f, 0.3333333333f);
        p = fmaf(e, p, -0.5f);
        p = fmaf(e, p, 1.0f);
        return e * p;
    }
    return mcmc_logf(1.0f + e);
}

static inline void mcmc_softplus_sigmoid(float z, float *sp_out, float *sig_out)
{
    if (z >= 0.0f) {
        const float e = mcmc_expf(-z);
        *sig_out = 1.0f / (1.0f + e);
        *sp_out = z + mcmc_log1pf_pos(e);
    } else {
        const float e = mcmc_expf(z);
        *sig_out = e / (1.0f + e);
        *sp_out = mcmc_log1pf_pos(e);
    }
}

static inline void mcmc_sincos_2pi(float u, float *s_out, float *c_out)
{
    const float u4 = u * 4.0f;
    const float qf = rintf(u4);
    const int32_t q = (int32_t)qf;
    const float r = (u4 - qf) * 1.5707963267948966f;
    const float r2 = r * r;
    float s = fmaf(r2, 2.755731922e-6f, -1.984126984e-4f);
    s = fmaf(r2, s, 8.333333333e-3f);
    s = fmaf(r2, s, -1.666666667e-1f);
    s = fmaf(r * r2, s, r);
    float c = fmaf(r2, 2.480158730e-5f, -1.388888889e-3f);
    c = fmaf(r2, c, 4.166666667e-2f);
    c = fmaf(r2, c, -0.5f);
    c = fmaf(r2, c, 1.0f);
    switch ((uint32_t)q & 3u) {
    case 0u:
        *s_out = s;
        *c_out = c;
        break;
    case 1u:
        *s_out = c;
        *c_out = -s;
        break;
    case 2u:
        *s_out = -s;
        *c_out = -c;
        break;
    default:
        *s_out = -c;
        *c_out = s;
        break;
    }
}

static inline float mcmc_log_add_exp(float a, float b)
{
    if (a == -INFINITY) {
        return b;
    }
    if (b == -INFINITY) {
        return a;
    }
    const float m = a > b ? a : b;
    const float d = fabsf(a - b);
    return m + mcmc_log1pf_pos(mcmc_expf(-d));
}

static inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                 uint32_t c3, uint32_t k0, uint32_t k1,
                                 uint32_t out[4])
{
    for (uint32_t s = 0u; s < 10u; s++) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        const uint32_t hi0 = (uint32_t)(p0 >> 32);
        const uint32_t lo0 = (uint32_t)p0;
        const uint32_t hi1 = (uint32_t)(p1 >> 32);
        const uint32_t lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline float u32_to_u01_open(uint32_t r)
{
    return fmaf((float)(r >> 9), 0x1.0p-23f, 0x1.0p-24f);
}

static inline void box_muller_4(const uint32_t r[4], float z[4])
{
    const float u0 = u32_to_u01_open(r[0]);
    const float u1 = u32_to_u01_open(r[1]);
    const float u2 = u32_to_u01_open(r[2]);
    const float u3 = u32_to_u01_open(r[3]);
    const float rad0 = sqrtf(-2.0f * mcmc_logf(u0));
    const float rad1 = sqrtf(-2.0f * mcmc_logf(u2));
    float s0, c0, s1, c1;
    mcmc_sincos_2pi(u1, &s0, &c0);
    mcmc_sincos_2pi(u3, &s1, &c1);
    z[0] = rad0 * c0;
    z[1] = rad0 * s0;
    z[2] = rad1 * c1;
    z[3] = rad1 * s1;
}

static inline uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) {
        return 1u;
    }
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, & Parameter Validation
// ---------------------------------------------------------------------------

static inline int mul_overflow_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t pa = (uintptr_t)a;
    const uintptr_t pb = (uintptr_t)b;
    if (pa == pb) {
        return 1;
    }
    if (pa < pb) {
        return (pb - pa) < a_bytes;
    }
    return (pa - pb) < b_bytes;
}

bm_status bm_mcmc_model_desc_check(const bm_mcmc_model_desc *desc)
{
    if (desc == NULL || desc->dim == 0u || (size_t)desc->dim > MCMC_MAX_ELEMS) {
        return BM_ERR_ARG;
    }
    switch (desc->kind) {
    case BM_MCMC_MODEL_MVN_DIAG:
        return BM_OK;
    case BM_MCMC_MODEL_MVN_PREC: {
        size_t dd = 0u;
        if (mul_overflow_sz((size_t)desc->dim, (size_t)desc->dim, &dd) ||
            dd > MCMC_MAX_ELEMS) {
            return BM_ERR_RANGE;
        }
        return BM_OK;
    }
    case BM_MCMC_MODEL_BAYES_LOGREG: {
        size_t nd = 0u;
        if (desc->n_data == 0u || !isfinite(desc->prior_prec) ||
            !(desc->prior_prec > 0.0f)) {
            return BM_ERR_ARG;
        }
        if (mul_overflow_sz((size_t)desc->n_data, (size_t)desc->dim, &nd) ||
            nd > MCMC_MAX_ELEMS) {
            return BM_ERR_RANGE;
        }
        return BM_OK;
    }
    case BM_MCMC_MODEL_ROSENBROCK: {
        if (desc->dim < 2u) {
            return BM_ERR_ARG;
        }
        const float a = desc->param_a == 0.0f ? 1.0f : desc->param_a;
        const float b = desc->param_b == 0.0f ? 10.0f : desc->param_b;
        if (!isfinite(a) || !(a > 0.0f) || !isfinite(b) || !(b > 0.0f) ||
            !isfinite(desc->param_c)) {
            return BM_ERR_ARG;
        }
        return BM_OK;
    }
    case BM_MCMC_MODEL_FUNNEL: {
        if (desc->dim < 2u) {
            return BM_ERR_ARG;
        }
        const float sv = desc->param_a == 0.0f ? 3.0f : desc->param_a;
        if (!isfinite(sv) || !(sv > 0.0f)) {
            return BM_ERR_ARG;
        }
        const float sv2 = sv * sv;
        if (!isfinite(sv2) || !(sv2 > 0.0f) || !isfinite(1.0f / sv2)) {
            return BM_ERR_RANGE;
        }
        return BM_OK;
    }
    case BM_MCMC_MODEL_GMM: {
        size_t kd = 0u;
        if (desc->n_components == 0u || desc->n_components > 4096u) {
            return BM_ERR_ARG;
        }
        if (mul_overflow_sz((size_t)desc->n_components, (size_t)desc->dim,
                            &kd) ||
            kd > MCMC_MAX_ELEMS) {
            return BM_ERR_RANGE;
        }
        return BM_OK;
    }
    }
    return BM_ERR_ARG;
}

bm_status bm_mcmc_hmc_params_check(const bm_mcmc_hmc_params *p)
{
    if (p == NULL || p->n_chains == 0u || p->n_draws == 0u ||
        p->n_leapfrog == 0u) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_MCMC_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((p->flags & ~(BM_MCMC_FLAG_ADAPT_STEP | BM_MCMC_FLAG_NO_MH)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->step_size) || !(p->step_size > 0.0f)) {
        return BM_ERR_ARG;
    }
    const float ta = p->target_accept == 0.0f ? 0.65f : p->target_accept;
    if (!isfinite(ta) || !(ta > 0.0f) || !(ta < 1.0f)) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)p->n_warmup + (uint64_t)p->n_draws > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mcmc_nuts_params_check(const bm_mcmc_nuts_params *p)
{
    if (p == NULL || p->n_chains == 0u || p->n_draws == 0u ||
        p->max_depth == 0u || p->max_depth > BM_MCMC_MAX_NUTS_DEPTH) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_MCMC_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((p->flags & ~BM_MCMC_FLAG_ADAPT_STEP) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->step_size) || !(p->step_size > 0.0f)) {
        return BM_ERR_ARG;
    }
    const float ta = p->target_accept == 0.0f ? 0.80f : p->target_accept;
    if (!isfinite(ta) || !(ta > 0.0f) || !(ta < 1.0f)) {
        return BM_ERR_ARG;
    }
    const float mdh = p->max_delta_h == 0.0f ? 1000.0f : p->max_delta_h;
    if (!isfinite(mdh) || !(mdh > 0.0f)) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)p->n_warmup + (uint64_t)p->n_draws > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mcmc_svgd_params_check(const bm_mcmc_svgd_params *p)
{
    if (p == NULL || p->n_particles == 0u || p->n_iters == 0u) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_MCMC_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (p->opt != BM_MCMC_SVGD_OPT_SGD && p->opt != BM_MCMC_SVGD_OPT_ADAGRAD &&
        p->opt != BM_MCMC_SVGD_OPT_RMSPROP) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->step_size) || !(p->step_size > 0.0f)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->bandwidth) || p->bandwidth < 0.0f) {
        return BM_ERR_ARG;
    }
    const float alpha = p->rms_alpha == 0.0f ? 0.9f : p->rms_alpha;
    const float eps = p->rms_eps == 0.0f ? 1e-6f : p->rms_eps;
    if (!isfinite(alpha) || !(alpha > 0.0f) || !(alpha < 1.0f) ||
        !isfinite(eps) || !(eps > 0.0f)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_mcmc_pt_mala_params_check(const bm_mcmc_pt_mala_params *p)
{
    if (p == NULL || p->n_ensembles == 0u || p->n_replicas == 0u ||
        p->n_steps == 0u) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_MCMC_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->step_size) || !(p->step_size > 0.0f)) {
        return BM_ERR_ARG;
    }
    const float mb = p->min_beta == 0.0f ? 0.05f : p->min_beta;
    if (!isfinite(mb) || !(mb > 0.0f) || !(mb < 1.0f)) {
        return BM_ERR_ARG;
    }
    const float eps_cold2 = p->step_size * p->step_size;
    const float eps_hot = p->step_size / sqrtf(mb);
    const float eps_hot2 = eps_hot * eps_hot;
    if (!isfinite(eps_cold2) || !(eps_cold2 > 0.0f) ||
        !isfinite(0.5f / eps_cold2) || !isfinite(eps_hot2) ||
        !(eps_hot2 > 0.0f) || !isfinite(0.5f / eps_hot2)) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)p->n_warmup + (uint64_t)p->n_steps > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    size_t cr = 0u;
    if (mul_overflow_sz((size_t)p->n_ensembles, (size_t)p->n_replicas, &cr) ||
        cr > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mcmc_diag_params_check(const bm_mcmc_diag_params *p)
{
    if (p == NULL || p->n_chains == 0u || p->n_draws < 4u || p->dim == 0u) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_MCMC_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->flags != 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t half = p->n_draws / 2u;
    if (half > MCMC_MAX_FFT_LEN / 2u) {
        return BM_ERR_RANGE;
    }
    size_t cs = 0u, csd = 0u;
    if (mul_overflow_sz((size_t)p->n_chains, (size_t)p->n_draws, &cs) ||
        mul_overflow_sz(cs, (size_t)p->dim, &csd) || csd > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status check_cpu_model_data(const bm_mcmc_model_desc *m,
                                      const bm_mcmc_cpu_model *d)
{
    if (d == NULL) {
        if (m->kind == BM_MCMC_MODEL_MVN_DIAG ||
            m->kind == BM_MCMC_MODEL_ROSENBROCK ||
            m->kind == BM_MCMC_MODEL_FUNNEL) {
            return BM_OK;
        }
        return BM_ERR_ARG;
    }
    switch (m->kind) {
    case BM_MCMC_MODEL_MVN_DIAG:
        if (d->prec != NULL) {
            for (uint32_t j = 0u; j < m->dim; j++) {
                if (!isfinite(d->prec[j]) || !(d->prec[j] > 0.0f)) {
                    return BM_ERR_ARG;
                }
            }
        }
        return BM_OK;
    case BM_MCMC_MODEL_MVN_PREC:
        if (d->prec == NULL) {
            return BM_ERR_ARG;
        }
        return BM_OK;
    case BM_MCMC_MODEL_BAYES_LOGREG:
        if (d->x_data == NULL || d->y_data == NULL) {
            return BM_ERR_ARG;
        }
        return BM_OK;
    case BM_MCMC_MODEL_ROSENBROCK:
    case BM_MCMC_MODEL_FUNNEL:
        return BM_OK;
    case BM_MCMC_MODEL_GMM:
        if (d->gmm_means == NULL) {
            return BM_ERR_ARG;
        }
        if (d->gmm_inv_vars != NULL) {
            for (uint32_t k = 0u; k < m->n_components; k++) {
                if (!isfinite(d->gmm_inv_vars[k]) ||
                    !(d->gmm_inv_vars[k] > 0.0f)) {
                    return BM_ERR_ARG;
                }
            }
        }
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status check_inv_mass_cpu(const float *inv_mass, uint32_t dim)
{
    if (inv_mass == NULL) {
        return BM_OK;
    }
    for (uint32_t j = 0u; j < dim; j++) {
        if (!isfinite(inv_mass[j]) || !(inv_mass[j] > 0.0f)) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

static int model_overlaps_out(const bm_mcmc_model_desc *m,
                              const bm_mcmc_cpu_model *d, const void *out,
                              size_t out_bytes)
{
    if (d == NULL || out == NULL || out_bytes == 0u) {
        return 0;
    }
    const size_t db = (size_t)m->dim * sizeof(float);
    switch (m->kind) {
    case BM_MCMC_MODEL_MVN_DIAG:
        return ptrs_overlap(d->mu, db, out, out_bytes) ||
               ptrs_overlap(d->prec, db, out, out_bytes);
    case BM_MCMC_MODEL_MVN_PREC:
        return ptrs_overlap(d->mu, db, out, out_bytes) ||
               ptrs_overlap(d->prec, (size_t)m->dim * db, out, out_bytes);
    case BM_MCMC_MODEL_BAYES_LOGREG:
        return ptrs_overlap(d->x_data, (size_t)m->n_data * db, out,
                            out_bytes) ||
               ptrs_overlap(d->y_data, (size_t)m->n_data * sizeof(float), out,
                            out_bytes);
    case BM_MCMC_MODEL_GMM:
        return ptrs_overlap(d->gmm_means, (size_t)m->n_components * db, out,
                            out_bytes) ||
               ptrs_overlap(d->gmm_inv_vars,
                            (size_t)m->n_components * sizeof(float), out,
                            out_bytes) ||
               ptrs_overlap(d->gmm_log_weights,
                            (size_t)m->n_components * sizeof(float), out,
                            out_bytes);
    case BM_MCMC_MODEL_ROSENBROCK:
    case BM_MCMC_MODEL_FUNNEL:
        return 0;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Single-State NEON Potential Energy & Gradient Evaluator
// ---------------------------------------------------------------------------

static float eval_potential_single(const bm_mcmc_model_desc *m,
                                   const bm_mcmc_cpu_model *d, const float *q,
                                   float *g_out)
{
    const uint32_t D = m->dim;
    const float *mu = (d != NULL) ? d->mu : NULL;
    const float *prec = (d != NULL) ? d->prec : NULL;

    switch (m->kind) {
    case BM_MCMC_MODEL_MVN_DIAG: {
        float32x4_t vsum = vdupq_n_f32(0.0f);
        uint32_t j = 0u;
        for (; j + 4u <= D; j += 4u) {
            float32x4_t vq = vld1q_f32(q + j);
            if (mu != NULL) {
                vq = vsubq_f32(vq, vld1q_f32(mu + j));
            }
            float32x4_t vp = prec != NULL ? vld1q_f32(prec + j) : vdupq_n_f32(1.0f);
            float32x4_t vg = vmulq_f32(vp, vq);
            if (g_out != NULL) {
                vst1q_f32(g_out + j, vg);
            }
            vsum = vfmaq_f32(vsum, vq, vg);
        }
        float acc = vaddvq_f32(vsum);
        for (; j < D; j++) {
            const float r = mu != NULL ? (q[j] - mu[j]) : q[j];
            const float p = prec != NULL ? prec[j] : 1.0f;
            const float gj = p * r;
            if (g_out != NULL) {
                g_out[j] = gj;
            }
            acc = fmaf(r, gj, acc);
        }
        return 0.5f * acc;
    }

    case BM_MCMC_MODEL_MVN_PREC: {
        float r_stack[256];
        float *r_buf = D <= 256u ? r_stack : (float *)malloc((size_t)D * sizeof(float));
        if (r_buf == NULL) {
            return NAN;
        }
        for (uint32_t j = 0u; j < D; j++) {
            r_buf[j] = mu != NULL ? (q[j] - mu[j]) : q[j];
        }
        float u_acc = 0.0f;
        for (uint32_t row = 0u; row < D; row++) {
            const float *prow = prec + (size_t)row * D;
            float32x4_t v0 = vdupq_n_f32(0.0f);
            float32x4_t v1 = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 8u <= D; k += 8u) {
                v0 = vfmaq_f32(v0, vld1q_f32(prow + k), vld1q_f32(r_buf + k));
                v1 = vfmaq_f32(v1, vld1q_f32(prow + k + 4u),
                               vld1q_f32(r_buf + k + 4u));
            }
            float s = vaddvq_f32(vaddq_f32(v0, v1));
            for (; k < D; k++) {
                s = fmaf(prow[k], r_buf[k], s);
            }
            if (g_out != NULL) {
                g_out[row] = s;
            }
            u_acc = fmaf(r_buf[row], s, u_acc);
        }
        if (r_buf != r_stack) {
            free(r_buf);
        }
        return 0.5f * u_acc;
    }

    case BM_MCMC_MODEL_BAYES_LOGREG: {
        const uint32_t N = m->n_data;
        const float pp = m->prior_prec;
        const float *X = d->x_data;
        const float *y = d->y_data;
        if (g_out != NULL) {
            for (uint32_t j = 0u; j < D; j++) {
                g_out[j] = pp * q[j];
            }
        }
        double u_sum = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            const float *xi = X + (size_t)i * D;
            float32x4_t v0 = vdupq_n_f32(0.0f);
            float32x4_t v1 = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 8u <= D; j += 8u) {
                v0 = vfmaq_f32(v0, vld1q_f32(xi + j), vld1q_f32(q + j));
                v1 = vfmaq_f32(v1, vld1q_f32(xi + j + 4u),
                               vld1q_f32(q + j + 4u));
            }
            float z = vaddvq_f32(vaddq_f32(v0, v1));
            for (; j < D; j++) {
                z = fmaf(xi[j], q[j], z);
            }
            float sp, sig;
            mcmc_softplus_sigmoid(z, &sp, &sig);
            const float yi = y[i];
            u_sum += (double)(sp - yi * z);
            if (g_out != NULL) {
                const float r = sig - yi;
                const float32x4_t vr = vdupq_n_f32(r);
                uint32_t k = 0u;
                for (; k + 4u <= D; k += 4u) {
                    float32x4_t vg = vld1q_f32(g_out + k);
                    vg = vfmaq_f32(vg, vr, vld1q_f32(xi + k));
                    vst1q_f32(g_out + k, vg);
                }
                for (; k < D; k++) {
                    g_out[k] = fmaf(r, xi[k], g_out[k]);
                }
            }
        }
        double q2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            q2 += (double)q[j] * (double)q[j];
        }
        return (float)(u_sum + 0.5 * (double)pp * q2);
    }

    case BM_MCMC_MODEL_ROSENBROCK: {
        const float a = m->param_a == 0.0f ? 1.0f : m->param_a;
        const float b = m->param_b == 0.0f ? 10.0f : m->param_b;
        const float c = m->param_c;
        double u = 0.0;
        const uint32_t pairs = D / 2u;
        for (uint32_t k = 0u; k < pairs; k++) {
            const float x = q[2u * k];
            const float y = q[2u * k + 1u];
            const float dx = x - c;
            const float dy = y - x * x;
            u += 0.5 * (double)a * (double)dx * (double)dx +
                 0.5 * (double)b * (double)dy * (double)dy;
            if (g_out != NULL) {
                g_out[2u * k] = a * dx - 2.0f * b * x * dy;
                g_out[2u * k + 1u] = b * dy;
            }
        }
        if ((D & 1u) != 0u) {
            const float x = q[D - 1u];
            u += 0.5 * (double)a * (double)x * (double)x;
            if (g_out != NULL) {
                g_out[D - 1u] = a * x;
            }
        }
        return (float)u;
    }

    case BM_MCMC_MODEL_FUNNEL: {
        const float sv = m->param_a == 0.0f ? 3.0f : m->param_a;
        const float inv_sv2 = 1.0f / (sv * sv);
        const float v = q[0];
        const float ev = mcmc_expf(-v);
        float32x4_t vs = vdupq_n_f32(0.0f);
        uint32_t j = 1u;
        for (; j + 4u <= D; j += 4u) {
            float32x4_t x = vld1q_f32(q + j);
            vs = vfmaq_f32(vs, x, x);
            if (g_out != NULL) {
                vst1q_f32(g_out + j, vmulq_n_f32(x, ev));
            }
        }
        float sum_x2 = vaddvq_f32(vs);
        for (; j < D; j++) {
            const float x = q[j];
            sum_x2 = fmaf(x, x, sum_x2);
            if (g_out != NULL) {
                g_out[j] = ev * x;
            }
        }
        const float quad = sum_x2 == 0.0f ? 0.0f : 0.5f * ev * sum_x2;
        const float dm1 = (float)(D - 1u);
        if (g_out != NULL) {
            g_out[0] = v * inv_sv2 + 0.5f * dm1 - quad;
        }
        return 0.5f * v * v * inv_sv2 + 0.5f * dm1 * v + quad;
    }

    case BM_MCMC_MODEL_GMM: {
        const uint32_t K = m->n_components;
        const float *means = d->gmm_means;
        const float *iv = d->gmm_inv_vars;
        const float *lw = d->gmm_log_weights;
        float ell_stack[256];
        float *ell = K <= 256u ? ell_stack : (float *)malloc((size_t)K * sizeof(float));
        if (ell == NULL) {
            return NAN;
        }
        float max_ell = -INFINITY;
        const float half_d = 0.5f * (float)D;
        for (uint32_t k = 0u; k < K; k++) {
            const float *mk = means + (size_t)k * D;
            float32x4_t vs = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= D; j += 4u) {
                float32x4_t diff = vsubq_f32(vld1q_f32(q + j), vld1q_f32(mk + j));
                vs = vfmaq_f32(vs, diff, diff);
            }
            float d2 = vaddvq_f32(vs);
            for (; j < D; j++) {
                const float diff = q[j] - mk[j];
                d2 = fmaf(diff, diff, d2);
            }
            const float tau = iv != NULL ? iv[k] : 1.0f;
            const float w0 = lw != NULL ? lw[k] : 0.0f;
            const float ek = w0 + half_d * mcmc_logf(tau) - 0.5f * tau * d2;
            ell[k] = ek;
            if (ek > max_ell) {
                max_ell = ek;
            }
        }
        float sum_e = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            const float e = mcmc_expf(ell[k] - max_ell);
            ell[k] = e;
            sum_e += e;
        }
        const float log_p = max_ell + mcmc_logf(sum_e);
        if (g_out != NULL) {
            memset(g_out, 0, (size_t)D * sizeof(float));
            const float inv_sum = 1.0f / sum_e;
            for (uint32_t k = 0u; k < K; k++) {
                const float tau = iv != NULL ? iv[k] : 1.0f;
                const float coeff = (ell[k] * inv_sum) * tau;
                const float *mk = means + (size_t)k * D;
                const float32x4_t vc = vdupq_n_f32(coeff);
                uint32_t j = 0u;
                for (; j + 4u <= D; j += 4u) {
                    float32x4_t diff =
                        vsubq_f32(vld1q_f32(q + j), vld1q_f32(mk + j));
                    float32x4_t vg = vld1q_f32(g_out + j);
                    vst1q_f32(g_out + j, vfmaq_f32(vg, vc, diff));
                }
                for (; j < D; j++) {
                    g_out[j] = fmaf(coeff, q[j] - mk[j], g_out[j]);
                }
            }
        }
        if (ell != ell_stack) {
            free(ell);
        }
        return -log_p;
    }
    }
    return NAN;
}

// ---------------------------------------------------------------------------
// Batched Potential & Gradient Evaluator (Dual-SME2 Accelerated for LogReg/MVN)
// ---------------------------------------------------------------------------

typedef struct pot_batch_job {
    const bm_mcmc_model_desc *m;
    const bm_mcmc_cpu_model *d;
    const float *q;
    float *u_out;
    float *g_out;
    uint32_t n_states;
    uint32_t n_parts;
} pot_batch_job;

static void pot_batch_worker(void *ctx, uint32_t part)
{
    pot_batch_job *j = (pot_batch_job *)ctx;
    const uint32_t start =
        (uint32_t)(((uint64_t)j->n_states * part) / j->n_parts);
    const uint32_t end =
        (uint32_t)(((uint64_t)j->n_states * (part + 1u)) / j->n_parts);
    const uint32_t D = j->m->dim;
    for (uint32_t s = start; s < end; s++) {
        float *gs = j->g_out != NULL ? (j->g_out + (size_t)s * D) : NULL;
        const float u = eval_potential_single(j->m, j->d, j->q + (size_t)s * D,
                                              gs);
        if (j->u_out != NULL) {
            j->u_out[s] = u;
        }
    }
}

static inline float32x4_t mcmc_expf_neg_neon4(float32x4_t x)
{
    const uint32x4_t under = vcleq_f32(x, vdupq_n_f32(-87.3365478515625f));
    const float32x4_t xc = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    const float32x4_t kf = vrndnq_f32(vmulq_n_f32(xc, 1.4426950408889634f));
    float32x4_t r = vfmaq_n_f32(xc, kf, -0.693145751953125f);
    r = vfmaq_n_f32(r, kf, -1.428606765330187e-6f);
    float32x4_t p = vdupq_n_f32(1.9841269841269841e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3888888888888889e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3333333333333332e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666666666666664e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666666666666666e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), p, vmulq_f32(r, r));
    const int32x4_t k = vaddq_s32(vcvtq_s32_f32(kf), vdupq_n_s32(127));
    const float32x4_t sc =
        vreinterpretq_f32_u32(vshlq_n_u32(vreinterpretq_u32_s32(k), 23));
    return vbslq_f32(under, vdupq_n_f32(0.0f), vmulq_f32(p, sc));
}

static inline float32x4_t mcmc_log1pf_pos01_neon4(float32x4_t e)
{
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t tp = vfmaq_n_f32(vdupq_n_f32(0.3333333333f), e, -0.25f);
    tp = vfmaq_f32(vdupq_n_f32(-0.5f), e, tp);
    tp = vfmaq_f32(one, e, tp);
    const float32x4_t small_l = vmulq_f32(e, tp);

    float32x4_t m = vaddq_f32(one, e);
    const uint32x4_t hi = vcgeq_f32(m, vdupq_n_f32(1.4142135623730951f));
    m = vbslq_f32(hi, vmulq_n_f32(m, 0.5f), m);
    const float32x4_t t = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one));
    const float32x4_t s = vmulq_f32(t, t);
    float32x4_t lp = vfmaq_n_f32(vdupq_n_f32(0.1428571429f), s, 0.1111111111f);
    lp = vfmaq_f32(vdupq_n_f32(0.2f), s, lp);
    lp = vfmaq_f32(vdupq_n_f32(0.3333333333f), s, lp);
    const float32x4_t two_t = vaddq_f32(t, t);
    const float32x4_t lm = vfmaq_f32(two_t, vmulq_f32(two_t, s), lp);
    const float32x4_t big_l =
        vbslq_f32(hi, vaddq_f32(lm, vdupq_n_f32(0.6931471805599453f)), lm);
    const uint32x4_t is_small = vcltq_f32(e, vdupq_n_f32(1e-2f));
    return vbslq_f32(is_small, small_l, big_l);
}

typedef struct logreg_act_job {
    float *Z;         // [C, nb] row-major, overwritten in-place with R = sig(Z) - y
    const float *y;   // [nb]
    double *U_acc;    // [C]
    uint32_t nb;
    uint32_t C;
    uint32_t n_parts;
} logreg_act_job;

static void logreg_act_worker(void *ctx, uint32_t part)
{
    logreg_act_job *j = (logreg_act_job *)ctx;
    const uint32_t c0 = (uint32_t)(((uint64_t)j->C * part) / j->n_parts);
    const uint32_t c1 = (uint32_t)(((uint64_t)j->C * (part + 1u)) / j->n_parts);
    const uint32_t nb = j->nb;
    const float *y = j->y;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);

    for (uint32_t c = c0; c < c1; c++) {
        float *zrow = j->Z + (size_t)c * nb;
        float64x2_t acc_v = vdupq_n_f64(0.0);
        double acc_s = j->U_acc[c];
        uint32_t r = 0u;
        for (; r + 4u <= nb; r += 4u) {
            const float32x4_t vz = vld1q_f32(zrow + r);
            const uint32x4_t fin = vcltq_u32(
                vandq_u32(vreinterpretq_u32_f32(vz), abs_mask), inf_bits);
            if (vminvq_u32(fin) != 0u) {
                const float32x4_t vy = vld1q_f32(y + r);
                const float32x4_t az = vabsq_f32(vz);
                const float32x4_t ve = mcmc_expf_neg_neon4(vnegq_f32(az));
                const float32x4_t inv1pe = vdivq_f32(one, vaddq_f32(one, ve));
                const float32x4_t vsig = vbslq_f32(
                    vcgeq_f32(vz, zero), inv1pe, vmulq_f32(ve, inv1pe));
                const float32x4_t vsp =
                    vaddq_f32(vmaxq_f32(vz, zero), mcmc_log1pf_pos01_neon4(ve));
                const float32x4_t vloss = vmlsq_f32(vsp, vy, vz);
                acc_v = vaddq_f64(acc_v, vcvt_f64_f32(vget_low_f32(vloss)));
                acc_v = vaddq_f64(acc_v, vcvt_f64_f32(vget_high_f32(vloss)));
                vst1q_f32(zrow + r, vsubq_f32(vsig, vy));
            } else {
                for (uint32_t u = 0u; u < 4u; u++) {
                    const float z = zrow[r + u];
                    float sp, sig;
                    mcmc_softplus_sigmoid(z, &sp, &sig);
                    const float yr = y[r + u];
                    acc_s += (double)(sp - yr * z);
                    zrow[r + u] = sig - yr;
                }
            }
        }
        for (; r < nb; r++) {
            const float z = zrow[r];
            float sp, sig;
            mcmc_softplus_sigmoid(z, &sp, &sig);
            const float yr = y[r];
            acc_s += (double)(sp - yr * z);
            zrow[r] = sig - yr;
        }
        j->U_acc[c] = acc_s + vaddvq_f64(acc_v);
    }
}

typedef struct vec_add_job {
    float *dst;
    const float *src;
    size_t n;
    uint32_t n_parts;
} vec_add_job;

static void vec_add_worker(void *ctx, uint32_t part)
{
    vec_add_job *j = (vec_add_job *)ctx;
    const size_t s = (j->n * part) / j->n_parts;
    const size_t e = (j->n * (part + 1u)) / j->n_parts;
    size_t i = s;
    for (; i + 4u <= e; i += 4u) {
        vst1q_f32(j->dst + i,
                  vaddq_f32(vld1q_f32(j->dst + i), vld1q_f32(j->src + i)));
    }
    for (; i < e; i++) {
        j->dst[i] += j->src[i];
    }
}

static void transpose_f32_blocked(const float *src, float *dst, uint32_t rows,
                                  uint32_t cols)
{
    for (uint32_t r0 = 0u; r0 < rows; r0 += 32u) {
        const uint32_t r1 = (rows - r0 < 32u) ? rows : (r0 + 32u);
        for (uint32_t c0 = 0u; c0 < cols; c0 += 32u) {
            const uint32_t c1 = (cols - c0 < 32u) ? cols : (c0 + 32u);
            for (uint32_t r = r0; r < r1; r++) {
                const float *srow = src + (size_t)r * cols;
                for (uint32_t c = c0; c < c1; c++) {
                    dst[(size_t)c * rows + r] = srow[c];
                }
            }
        }
    }
}

static bm_status eval_potential_batch_ex(
    const bm_mcmc_model_desc *m, const bm_mcmc_cpu_model *d,
    const float *x_t_opt, uint32_t C, const float *Q, float *U_out,
    double *U_out_f64, float *G_out, uint32_t threads)
{
    const uint32_t D = m->dim;
    if (m->kind == BM_MCMC_MODEL_BAYES_LOGREG && C >= 16u && m->n_data >= 64u &&
        D >= 16u && G_out != NULL && bm_sme_present()) {
        const uint32_t N = m->n_data;
        const float pp = m->prior_prec;
        const size_t cn_bytes = (size_t)C * (size_t)N * sizeof(float);
        const int single_pass = (cn_bytes <= (24u * 1024u * 1024u));
        uint32_t nb = N;
        if (!single_pass) {
            nb = (uint32_t)((12u * 1024u * 1024u) /
                            ((size_t)C * sizeof(float)));
            if (nb < 64u) nb = 64u;
            if (nb > N) nb = N;
        }

        const size_t zb_f = (size_t)C * nb;
        const size_t xt_need_f =
            (x_t_opt == NULL) ? (size_t)D * N
                              : (single_pass ? 0u : (size_t)D * nb);
        const size_t gt_f = single_pass ? 0u : (size_t)C * D;
        const size_t need_bytes = (zb_f + xt_need_f + gt_f) * sizeof(float) +
                                  (size_t)C * sizeof(double) + 128u;
        int slot = -1;
        uint8_t *raw = (uint8_t *)mcmc_scratch_borrow(need_bytes, &slot);
        if (raw == NULL) {
            return BM_ERR_MEMORY;
        }
        float *Z_blk = (float *)raw;
        float *X_T_ws = Z_blk + zb_f;
        float *G_tmp = X_T_ws + xt_need_f;
        uintptr_t uptr = (uintptr_t)(G_tmp + gt_f);
        uptr = (uptr + 7u) & ~(uintptr_t)7u;
        double *U_acc = (double *)uptr;

        const float *X_T_full = x_t_opt;
        if (X_T_full == NULL) {
            transpose_f32_blocked(d->x_data, X_T_ws, N, D);
            X_T_full = X_T_ws;
        }

        const uint32_t act_nt = resolve_threads(threads, C, 4u);
        bm_status st = BM_OK;
        if (single_pass) {
            memset(U_acc, 0, (size_t)C * sizeof(double));
            st = bm_sme_sgemm(C, N, D, Q, X_T_full, Z_blk, threads);
            if (st == BM_OK) {
                logreg_act_job aj = {Z_blk, d->y_data, U_acc, N, C, act_nt};
                if (act_nt <= 1u) {
                    logreg_act_worker(&aj, 0u);
                } else {
                    bm_sme_pool_run(logreg_act_worker, &aj, act_nt);
                }
                st = bm_sme_sgemm(C, D, N, Z_blk, d->x_data, G_out, threads);
            }
            if (st == BM_OK) {
                for (uint32_t c = 0u; c < C; c++) {
                    const float *qc = Q + (size_t)c * D;
                    float *gc = G_out + (size_t)c * D;
                    double q2 = 0.0;
                    for (uint32_t j = 0u; j < D; j++) {
                        const float v = qc[j];
                        gc[j] = fmaf(pp, v, gc[j]);
                        q2 += (double)v * (double)v;
                    }
                    const double tot_u = U_acc[c] + 0.5 * (double)pp * q2;
                    if (U_out != NULL) U_out[c] = (float)tot_u;
                    if (U_out_f64 != NULL) U_out_f64[c] = tot_u;
                }
            }
        } else {
            for (uint32_t c = 0u; c < C; c++) {
                const float *qc = Q + (size_t)c * D;
                float *gc = G_out + (size_t)c * D;
                double q2 = 0.0;
                for (uint32_t j = 0u; j < D; j++) {
                    const float v = qc[j];
                    gc[j] = pp * v;
                    q2 += (double)v * (double)v;
                }
                U_acc[c] = 0.5 * (double)pp * q2;
            }
            const uint32_t add_nt =
                resolve_threads(threads, (size_t)C * D, 4096u);
            for (uint32_t i0 = 0u; i0 < N; i0 += nb) {
                const uint32_t cur_nb = (N - i0 < nb) ? (N - i0) : nb;
                const float *X_blk = d->x_data + (size_t)i0 * D;
                float *xt_blk = X_T_ws;
                if (x_t_opt != NULL) {
                    for (uint32_t j = 0u; j < D; j++) {
                        memcpy(xt_blk + (size_t)j * cur_nb,
                               x_t_opt + (size_t)j * N + i0,
                               (size_t)cur_nb * sizeof(float));
                    }
                } else {
                    transpose_f32_blocked(X_blk, xt_blk, cur_nb, D);
                }
                st = bm_sme_sgemm(C, cur_nb, D, Q, xt_blk, Z_blk, threads);
                if (st != BM_OK) break;
                logreg_act_job aj = {Z_blk, d->y_data + i0, U_acc, cur_nb, C,
                                     act_nt};
                if (act_nt <= 1u) {
                    logreg_act_worker(&aj, 0u);
                } else {
                    bm_sme_pool_run(logreg_act_worker, &aj, act_nt);
                }
                st = bm_sme_sgemm(C, D, cur_nb, Z_blk, X_blk, G_tmp, threads);
                if (st != BM_OK) break;
                vec_add_job vj = {G_out, G_tmp, (size_t)C * D, add_nt};
                if (add_nt <= 1u) {
                    vec_add_worker(&vj, 0u);
                } else {
                    bm_sme_pool_run(vec_add_worker, &vj, add_nt);
                }
            }
            if (st == BM_OK) {
                for (uint32_t c = 0u; c < C; c++) {
                    if (U_out != NULL) U_out[c] = (float)U_acc[c];
                    if (U_out_f64 != NULL) U_out_f64[c] = U_acc[c];
                }
            }
        }
        mcmc_scratch_release(slot, raw);
        return st;
    }

    if (m->kind == BM_MCMC_MODEL_MVN_PREC && C >= 32u && D >= 32u &&
        G_out != NULL && bm_sme_present()) {
        const size_t cd = (size_t)C * D;
        const size_t dd = (size_t)D * D;
        int slot = -1;
        float *sc = (float *)mcmc_scratch_borrow((cd + dd) * sizeof(float),
                                                 &slot);
        if (sc == NULL) {
            return BM_ERR_MEMORY;
        }
        float *R = sc;
        float *P_T = sc + cd;
        for (uint32_t r = 0u; r < D; r++) {
            for (uint32_t k = 0u; k < D; k++) {
                P_T[(size_t)k * D + r] = d->prec[(size_t)r * D + k];
            }
        }
        if (d->mu != NULL) {
            for (uint32_t c = 0u; c < C; c++) {
                const float *qc = Q + (size_t)c * D;
                float *rc = R + (size_t)c * D;
                for (uint32_t j = 0u; j < D; j++) {
                    rc[j] = qc[j] - d->mu[j];
                }
            }
        } else {
            memcpy(R, Q, cd * sizeof(float));
        }
        bm_status st = bm_sme_sgemm(C, D, D, R, P_T, G_out, threads);
        if (st == BM_OK && (U_out != NULL || U_out_f64 != NULL)) {
            for (uint32_t c = 0u; c < C; c++) {
                const float *rc = R + (size_t)c * D;
                const float *gc = G_out + (size_t)c * D;
                float32x4_t vs = vdupq_n_f32(0.0f);
                uint32_t j = 0u;
                for (; j + 4u <= D; j += 4u) {
                    vs = vfmaq_f32(vs, vld1q_f32(rc + j), vld1q_f32(gc + j));
                }
                float acc = vaddvq_f32(vs);
                for (; j < D; j++) {
                    acc = fmaf(rc[j], gc[j], acc);
                }
                if (U_out != NULL) U_out[c] = 0.5f * acc;
                if (U_out_f64 != NULL) U_out_f64[c] = 0.5 * (double)acc;
            }
        }
        mcmc_scratch_release(slot, sc);
        return st;
    }

    const uint32_t nt = resolve_threads(threads, C, 1u);
    pot_batch_job job = {m, d, Q, U_out, G_out, C, nt};
    if (nt <= 1u) {
        pot_batch_worker(&job, 0u);
    } else {
        bm_sme_pool_run(pot_batch_worker, &job, nt);
    }
    if (U_out_f64 != NULL && U_out != NULL) {
        for (uint32_t c = 0u; c < C; c++) U_out_f64[c] = (double)U_out[c];
    }
    return BM_OK;
}

static bm_status eval_potential_batch_fast(
    const bm_mcmc_model_desc *m, const bm_mcmc_cpu_model *d, uint32_t C,
    const float *Q, float *U_out, float *G_out, uint32_t threads)
{
    return eval_potential_batch_ex(m, d, NULL, C, Q, U_out, NULL, G_out,
                                   threads);
}

bm_status bm_cpu_mcmc_potential_f32(const bm_mcmc_model_desc *model,
                                    const bm_mcmc_cpu_model *data,
                                    uint32_t n_states, const float *q,
                                    float *u_out, float *grad_out,
                                    uint32_t threads)
{
    bm_status st = bm_mcmc_model_desc_check(model);
    if (st != BM_OK) {
        return st;
    }
    if (n_states == 0u || q == NULL || (u_out == NULL && grad_out == NULL)) {
        return BM_ERR_ARG;
    }
    if (threads > BM_MCMC_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    st = check_cpu_model_data(model, data);
    if (st != BM_OK) {
        return st;
    }
    size_t sd = 0u;
    if (mul_overflow_sz((size_t)n_states, (size_t)model->dim, &sd) ||
        sd > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    const size_t q_bytes = sd * sizeof(float);
    const size_t u_bytes = (size_t)n_states * sizeof(float);
    if (u_out != NULL) {
        if (ptrs_overlap(q, q_bytes, u_out, u_bytes) ||
            model_overlaps_out(model, data, u_out, u_bytes)) {
            return BM_ERR_ARG;
        }
    }
    if (grad_out != NULL) {
        if (ptrs_overlap(q, q_bytes, grad_out, q_bytes) ||
            (u_out != NULL && ptrs_overlap(u_out, u_bytes, grad_out, q_bytes)) ||
            model_overlaps_out(model, data, grad_out, q_bytes)) {
            return BM_ERR_ARG;
        }
    }
    return eval_potential_batch_fast(model, data, n_states, q, u_out, grad_out,
                                     threads);
}

// ---------------------------------------------------------------------------
// Exact Symplectic Velocity-Verlet Leapfrog
// ---------------------------------------------------------------------------

typedef struct leapfrog_job {
    const bm_mcmc_model_desc *m;
    const bm_mcmc_cpu_model *d;
    const float *inv_mass;
    const float *q_init;
    const float *p_init;
    float *q_out;
    float *p_out;
    float *u_out;
    uint32_t n_states;
    uint32_t n_steps;
    float dt;
    uint32_t n_parts;
    int err;
} leapfrog_job;

static void leapfrog_worker(void *ctx, uint32_t part)
{
    leapfrog_job *j = (leapfrog_job *)ctx;
    const uint32_t s0 =
        (uint32_t)(((uint64_t)j->n_states * part) / j->n_parts);
    const uint32_t s1 =
        (uint32_t)(((uint64_t)j->n_states * (part + 1u)) / j->n_parts);
    const uint32_t D = j->m->dim;
    float g_stack[256];
    float *g = D <= 256u ? g_stack : (float *)malloc((size_t)D * sizeof(float));
    if (g == NULL) {
        __atomic_store_n(&j->err, (int)BM_ERR_MEMORY, __ATOMIC_RELEASE);
        return;
    }
    const float dt = j->dt;
    const float half_dt = 0.5f * dt;
    for (uint32_t s = s0; s < s1; s++) {
        float *q = j->q_out + (size_t)s * D;
        float *p = j->p_out + (size_t)s * D;
        memcpy(q, j->q_init + (size_t)s * D, (size_t)D * sizeof(float));
        memcpy(p, j->p_init + (size_t)s * D, (size_t)D * sizeof(float));
        float u = eval_potential_single(j->m, j->d, q, g);
        for (uint32_t d = 0u; d < D; d++) {
            p[d] = fmaf(-half_dt, g[d], p[d]);
        }
        for (uint32_t step = 0u; step < j->n_steps; step++) {
            for (uint32_t d = 0u; d < D; d++) {
                const float im = j->inv_mass != NULL ? j->inv_mass[d] : 1.0f;
                q[d] = fmaf(dt, im * p[d], q[d]);
            }
            u = eval_potential_single(j->m, j->d, q, g);
            const float kick = (step + 1u < j->n_steps) ? -dt : -half_dt;
            for (uint32_t d = 0u; d < D; d++) {
                p[d] = fmaf(kick, g[d], p[d]);
            }
        }
        if (j->u_out != NULL) {
            j->u_out[s] = u;
        }
    }
    if (g != g_stack) {
        free(g);
    }
}

bm_status bm_cpu_mcmc_leapfrog_f32(const bm_mcmc_model_desc *model,
                                   const bm_mcmc_cpu_model *data,
                                   uint32_t n_states, uint32_t n_steps,
                                   float step_size, const float *inv_mass,
                                   const float *q_init, const float *p_init,
                                   float *q_out, float *p_out, float *u_out,
                                   uint32_t threads)
{
    bm_status st = bm_mcmc_model_desc_check(model);
    if (st != BM_OK) {
        return st;
    }
    if (n_states == 0u || n_steps == 0u || !isfinite(step_size) ||
        !(step_size > 0.0f) || q_init == NULL || p_init == NULL ||
        q_out == NULL || p_out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_MCMC_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    st = check_cpu_model_data(model, data);
    if (st != BM_OK) {
        return st;
    }
    st = check_inv_mass_cpu(inv_mass, model->dim);
    if (st != BM_OK) {
        return st;
    }
    size_t sd = 0u;
    if (mul_overflow_sz((size_t)n_states, (size_t)model->dim, &sd) ||
        sd > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    const size_t qb = sd * sizeof(float);
    const size_t ub = (size_t)n_states * sizeof(float);
    const size_t mb = (size_t)model->dim * sizeof(float);
    if (ptrs_overlap(q_out, qb, p_out, qb) ||
        ptrs_overlap(q_out, qb, q_init, qb) ||
        ptrs_overlap(q_out, qb, p_init, qb) ||
        ptrs_overlap(p_out, qb, q_init, qb) ||
        ptrs_overlap(p_out, qb, p_init, qb) ||
        ptrs_overlap(q_out, qb, inv_mass, mb) ||
        ptrs_overlap(p_out, qb, inv_mass, mb) ||
        model_overlaps_out(model, data, q_out, qb) ||
        model_overlaps_out(model, data, p_out, qb)) {
        return BM_ERR_ARG;
    }
    if (u_out != NULL) {
        if (ptrs_overlap(u_out, ub, q_init, qb) ||
            ptrs_overlap(u_out, ub, p_init, qb) ||
            ptrs_overlap(u_out, ub, q_out, qb) ||
            ptrs_overlap(u_out, ub, p_out, qb) ||
            ptrs_overlap(u_out, ub, inv_mass, mb) ||
            model_overlaps_out(model, data, u_out, ub)) {
            return BM_ERR_ARG;
        }
    }
    const uint32_t nt = resolve_threads(threads, n_states, 1u);
    leapfrog_job job = {model,   data,   inv_mass, q_init, p_init,  q_out,
                        p_out,   u_out,  n_states, n_steps, step_size, nt,
                        0};
    if (nt <= 1u) {
        leapfrog_worker(&job, 0u);
    } else {
        bm_sme_pool_run(leapfrog_worker, &job, nt);
    }
    int err = __atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
    return err == 0 ? BM_OK : (bm_status)err;
}

// ---------------------------------------------------------------------------
// Batched Multi-Chain HMC (Hidden Range Helper + Public CPU API)
// ---------------------------------------------------------------------------

static inline void sample_momentum_chain(uint32_t chain_id, uint32_t step_idx,
                                         uint32_t k0, uint32_t k1, uint32_t D,
                                         const float *inv_sqrt_im, float *p_out,
                                         float *ke_out)
{
    double ke = 0.0;
    const uint32_t blocks = (D + 3u) / 4u;
    for (uint32_t b = 0u; b < blocks; b++) {
        uint32_t r[4];
        float z[4];
        philox4x32_10(chain_id, step_idx, 0u, b, k0, k1, r);
        box_muller_4(r, z);
        const uint32_t base = b * 4u;
        for (uint32_t t = 0u; t < 4u && base + t < D; t++) {
            const uint32_t j = base + t;
            const float zj = z[t];
            p_out[j] = inv_sqrt_im != NULL ? (zj * inv_sqrt_im[j]) : zj;
            ke += 0.5 * (double)zj * (double)zj;
        }
    }
    *ke_out = (float)ke;
}

static inline float kinetic_energy(const float *p, const float *inv_mass,
                                   uint32_t D)
{
    float32x4_t vs = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 4u <= D; j += 4u) {
        float32x4_t vp = vld1q_f32(p + j);
        float32x4_t vp2 = vmulq_f32(vp, vp);
        if (inv_mass != NULL) {
            vp2 = vmulq_f32(vp2, vld1q_f32(inv_mass + j));
        }
        vs = vaddq_f32(vs, vp2);
    }
    float acc = vaddvq_f32(vs);
    for (; j < D; j++) {
        const float im = inv_mass != NULL ? inv_mass[j] : 1.0f;
        acc = fmaf(im * p[j], p[j], acc);
    }
    return 0.5f * acc;
}

typedef struct hmc_range_job {
    const bm_mcmc_model_desc *m;
    const bm_mcmc_cpu_model *d;
    const float *inv_mass;
    const float *inv_sqrt_im;
    const float *q_init;
    float *q_final;
    float *draws_out;
    float *accept_out;
    const bm_mcmc_hmc_params *p;
    uint32_t c_start;
    uint32_t c_end;
    uint32_t n_parts;
    double part_acc_sum[BM_MCMC_MAX_THREADS];
    double part_step_sum[BM_MCMC_MAX_THREADS];
    double part_dh_sum[BM_MCMC_MAX_THREADS];
    uint32_t part_div[BM_MCMC_MAX_THREADS];
    int err;
} hmc_range_job;

static void hmc_range_worker(void *ctx, uint32_t part)
{
    hmc_range_job *j = (hmc_range_job *)ctx;
    const uint32_t total = j->c_end - j->c_start;
    const uint32_t c0 =
        j->c_start + (uint32_t)(((uint64_t)total * part) / j->n_parts);
    const uint32_t c1 =
        j->c_start + (uint32_t)(((uint64_t)total * (part + 1u)) / j->n_parts);
    const uint32_t D = j->m->dim;
    const bm_mcmc_hmc_params *par = j->p;
    const uint32_t k0 = (uint32_t)par->seed;
    const uint32_t k1 = (uint32_t)(par->seed >> 32);
    const uint32_t total_steps = par->n_warmup + par->n_draws;
    const int adapt = (par->flags & BM_MCMC_FLAG_ADAPT_STEP) != 0u;
    const int no_mh = (par->flags & BM_MCMC_FLAG_NO_MH) != 0u;
    const float target_acc =
        par->target_accept == 0.0f ? 0.65f : par->target_accept;

    float *ws = (float *)malloc((size_t)D * 5u * sizeof(float));
    if (ws == NULL) {
        __atomic_store_n(&j->err, (int)BM_ERR_MEMORY, __ATOMIC_RELEASE);
        return;
    }
    float *q_cur = ws;
    float *g_cur = ws + D;
    float *q_prop = ws + 2u * D;
    float *p_mom = ws + 3u * D;
    float *g_prop = ws + 4u * D;

    double acc_sum_all = 0.0;
    double step_sum_all = 0.0;
    double dh_sum_all = 0.0;
    uint32_t div_all = 0u;

    for (uint32_t c = c0; c < c1; c++) {
        memcpy(q_cur, j->q_init + (size_t)c * D, (size_t)D * sizeof(float));
        float u_cur = eval_potential_single(j->m, j->d, q_cur, g_cur);

        float dt = par->step_size;
        const float mu_da = mcmc_logf(10.0f * dt);
        float log_eps_bar = mcmc_logf(dt);
        float h_bar = 0.0f;

        double chain_acc = 0.0;

        for (uint32_t s = 0u; s < total_steps; s++) {
            float ke0 = 0.0f;
            sample_momentum_chain(c, s, k0, k1, D, j->inv_sqrt_im, p_mom, &ke0);
            const float h0 = u_cur + ke0;

            memcpy(q_prop, q_cur, (size_t)D * sizeof(float));
            const float half_dt = 0.5f * dt;
            for (uint32_t d = 0u; d < D; d++) {
                p_mom[d] = fmaf(-half_dt, g_cur[d], p_mom[d]);
            }
            float u_prop = u_cur;
            for (uint32_t lf = 0u; lf < par->n_leapfrog; lf++) {
                for (uint32_t d = 0u; d < D; d++) {
                    const float im =
                        j->inv_mass != NULL ? j->inv_mass[d] : 1.0f;
                    q_prop[d] = fmaf(dt, im * p_mom[d], q_prop[d]);
                }
                u_prop = eval_potential_single(j->m, j->d, q_prop, g_prop);
                const float kick =
                    (lf + 1u < par->n_leapfrog) ? -dt : -half_dt;
                for (uint32_t d = 0u; d < D; d++) {
                    p_mom[d] = fmaf(kick, g_prop[d], p_mom[d]);
                }
            }
            const float ke1 = kinetic_energy(p_mom, j->inv_mass, D);
            const float h1 = u_prop + ke1;
            const float dh = h1 - h0;
            const int is_div = (!isfinite(h1) || !isfinite(dh) || dh > 1000.0f);
            float alpha = 0.0f;
            if (!is_div) {
                alpha = dh <= 0.0f ? 1.0f : mcmc_expf(-dh);
            }

            int accept = 0;
            if (no_mh) {
                accept = isfinite(h1) ? 1 : 0;
            } else if (!is_div) {
                uint32_t ur[4];
                philox4x32_10(c, s, 1u, 0u, k0, k1, ur);
                const float u_mh = u32_to_u01_open(ur[0]);
                if (dh <= 0.0f || mcmc_logf(u_mh) < -dh) {
                    accept = 1;
                }
            }

            if (accept) {
                memcpy(q_cur, q_prop, (size_t)D * sizeof(float));
                memcpy(g_cur, g_prop, (size_t)D * sizeof(float));
                u_cur = u_prop;
            }

            if (s < par->n_warmup) {
                if (adapt) {
                    const float m_it = (float)(s + 1u);
                    const float w = 1.0f / (m_it + 10.0f);
                    h_bar = (1.0f - w) * h_bar + w * (target_acc - alpha);
                    const float log_eps =
                        mu_da - (sqrtf(m_it) / 0.05f) * h_bar;
                    const float eta = mcmc_expf(-0.75f * mcmc_logf(m_it));
                    log_eps_bar = eta * log_eps + (1.0f - eta) * log_eps_bar;
                    dt = mcmc_expf(fmaxf(-12.0f, fminf(4.0f, log_eps)));
                    if (s + 1u == par->n_warmup) {
                        dt = mcmc_expf(fmaxf(-12.0f, fminf(4.0f, log_eps_bar)));
                    }
                }
            } else {
                const uint32_t di = s - par->n_warmup;
                chain_acc += (double)alpha;
                if (isfinite(dh)) {
                    dh_sum_all += fabs((double)dh);
                }
                if (is_div) {
                    div_all++;
                }
                if (j->draws_out != NULL) {
                    float *dst = j->draws_out +
                                 ((size_t)c * par->n_draws + di) * D;
                    memcpy(dst, q_cur, (size_t)D * sizeof(float));
                }
            }
        }

        memcpy(j->q_final + (size_t)c * D, q_cur, (size_t)D * sizeof(float));
        const double mean_c_acc = chain_acc / (double)par->n_draws;
        if (j->accept_out != NULL) {
            j->accept_out[c] = (float)mean_c_acc;
        }
        acc_sum_all += mean_c_acc;
        step_sum_all += (double)dt;
    }

    j->part_acc_sum[part] = acc_sum_all;
    j->part_step_sum[part] = step_sum_all;
    j->part_dh_sum[part] = dh_sum_all;
    j->part_div[part] = div_all;
    free(ws);
}

// Fast batched HMC for BAYES_LOGREG / MVN_PREC using Dual-SME2 bm_sme_sgemm
// across the entire chain range simultaneously.
static bm_status hmc_range_batched_sme(
    const bm_mcmc_model_desc *m, const bm_mcmc_cpu_model *d,
    const float *inv_mass, const float *inv_sqrt_im, const float *q_init,
    float *q_final, float *draws_out, float *accept_out,
    const bm_mcmc_hmc_params *par, uint32_t c_start, uint32_t c_end,
    double *acc_sum_out, double *step_sum_out, double *dh_sum_out,
    uint32_t *div_out)
{
    const uint32_t C = c_end - c_start;
    const uint32_t D = m->dim;
    const size_t cd = (size_t)C * D;
    const uint32_t k0 = (uint32_t)par->seed;
    const uint32_t k1 = (uint32_t)(par->seed >> 32);
    const uint32_t total_steps = par->n_warmup + par->n_draws;
    const int adapt = (par->flags & BM_MCMC_FLAG_ADAPT_STEP) != 0u;
    const int no_mh = (par->flags & BM_MCMC_FLAG_NO_MH) != 0u;
    const float target_acc =
        par->target_accept == 0.0f ? 0.65f : par->target_accept;

    const size_t n_floats = 5u * cd + 5u * (size_t)C;
    const size_t xt_floats =
        (m->kind == BM_MCMC_MODEL_BAYES_LOGREG) ? ((size_t)D * m->n_data) : 0u;
    const size_t total_bytes = (n_floats + xt_floats) * sizeof(float) +
                               2u * (size_t)C * sizeof(double) + 16u;
    uint8_t *raw = (uint8_t *)malloc(total_bytes);
    if (raw == NULL) {
        return BM_ERR_MEMORY;
    }
    float *buf = (float *)raw;
    float *q_cur = buf;
    float *g_cur = q_cur + cd;
    float *q_prop = g_cur + cd;
    float *p_mom = q_prop + cd;
    float *g_prop = p_mom + cd;
    float *ke0 = g_prop + cd;
    float *dt_arr = ke0 + C;
    float *log_eps_bar = dt_arr + C;
    float *h_bar = log_eps_bar + C;
    float *chain_acc = h_bar + C;
    float *x_t_pre = xt_floats > 0u ? (buf + n_floats) : NULL;
    uintptr_t uptr = (uintptr_t)(buf + n_floats + xt_floats);
    uptr = (uptr + 7u) & ~(uintptr_t)7u;
    double *u_cur = (double *)uptr;
    double *u_prop = u_cur + C;
    if (x_t_pre != NULL) {
        transpose_f32_blocked(d->x_data, x_t_pre, m->n_data, D);
    }

    memcpy(q_cur, q_init + (size_t)c_start * D, cd * sizeof(float));
    const float mu_da = mcmc_logf(10.0f * par->step_size);
    const float log_dt0 = mcmc_logf(par->step_size);
    for (uint32_t i = 0u; i < C; i++) {
        dt_arr[i] = par->step_size;
        log_eps_bar[i] = log_dt0;
        h_bar[i] = 0.0f;
        chain_acc[i] = 0.0f;
    }

    bm_status st = eval_potential_batch_ex(m, d, x_t_pre, C, q_cur, NULL,
                                           u_cur, g_cur, par->threads);
    if (st != BM_OK) {
        free(raw);
        return st;
    }

    double dh_sum = 0.0;
    uint32_t div_cnt = 0u;

    for (uint32_t s = 0u; s < total_steps; s++) {
        for (uint32_t i = 0u; i < C; i++) {
            const uint32_t cid = c_start + i;
            sample_momentum_chain(cid, s, k0, k1, D, inv_sqrt_im,
                                  p_mom + (size_t)i * D, &ke0[i]);
            const float half_dt = 0.5f * dt_arr[i];
            float *pm = p_mom + (size_t)i * D;
            const float *gc = g_cur + (size_t)i * D;
            float *qp = q_prop + (size_t)i * D;
            const float *qc = q_cur + (size_t)i * D;
            for (uint32_t j = 0u; j < D; j++) {
                qp[j] = qc[j];
                pm[j] = fmaf(-half_dt, gc[j], pm[j]);
            }
        }
        for (uint32_t lf = 0u; lf < par->n_leapfrog; lf++) {
            for (uint32_t i = 0u; i < C; i++) {
                const float dt = dt_arr[i];
                float *qp = q_prop + (size_t)i * D;
                const float *pm = p_mom + (size_t)i * D;
                for (uint32_t j = 0u; j < D; j++) {
                    const float im = inv_mass != NULL ? inv_mass[j] : 1.0f;
                    qp[j] = fmaf(dt, im * pm[j], qp[j]);
                }
            }
            st = eval_potential_batch_ex(m, d, x_t_pre, C, q_prop, NULL,
                                         u_prop, g_prop, par->threads);
            if (st != BM_OK) {
                free(raw);
                return st;
            }
            const int last = (lf + 1u == par->n_leapfrog);
            for (uint32_t i = 0u; i < C; i++) {
                const float kick = last ? (-0.5f * dt_arr[i]) : (-dt_arr[i]);
                float *pm = p_mom + (size_t)i * D;
                const float *gp = g_prop + (size_t)i * D;
                for (uint32_t j = 0u; j < D; j++) {
                    pm[j] = fmaf(kick, gp[j], pm[j]);
                }
            }
        }
        for (uint32_t i = 0u; i < C; i++) {
            const uint32_t cid = c_start + i;
            const float ke1 = kinetic_energy(p_mom + (size_t)i * D, inv_mass, D);
            const double h1_d = u_prop[i] + (double)ke1;
            const double dh_d = (u_prop[i] - u_cur[i]) +
                                ((double)ke1 - (double)ke0[i]);
            const float h1 = (float)h1_d;
            const float dh = (float)dh_d;
            const int is_div = (!isfinite(h1) || !isfinite(dh) || dh > 1000.0f);
            float alpha = 0.0f;
            if (!is_div) {
                alpha = dh <= 0.0f ? 1.0f : mcmc_expf(-dh);
            }
            int accept = 0;
            if (no_mh) {
                accept = isfinite(h1) ? 1 : 0;
            } else if (!is_div) {
                uint32_t ur[4];
                philox4x32_10(cid, s, 1u, 0u, k0, k1, ur);
                const float u_mh = u32_to_u01_open(ur[0]);
                if (dh <= 0.0f || mcmc_logf(u_mh) < -dh) {
                    accept = 1;
                }
            }
            if (accept) {
                memcpy(q_cur + (size_t)i * D, q_prop + (size_t)i * D,
                       (size_t)D * sizeof(float));
                memcpy(g_cur + (size_t)i * D, g_prop + (size_t)i * D,
                       (size_t)D * sizeof(float));
                u_cur[i] = u_prop[i];
            }
            if (s < par->n_warmup) {
                if (adapt) {
                    const float m_it = (float)(s + 1u);
                    const float w = 1.0f / (m_it + 10.0f);
                    h_bar[i] =
                        (1.0f - w) * h_bar[i] + w * (target_acc - alpha);
                    const float log_eps =
                        mu_da - (sqrtf(m_it) / 0.05f) * h_bar[i];
                    const float eta = mcmc_expf(-0.75f * mcmc_logf(m_it));
                    log_eps_bar[i] =
                        eta * log_eps + (1.0f - eta) * log_eps_bar[i];
                    dt_arr[i] = mcmc_expf(fmaxf(-12.0f, fminf(4.0f, log_eps)));
                    if (s + 1u == par->n_warmup) {
                        dt_arr[i] = mcmc_expf(
                            fmaxf(-12.0f, fminf(4.0f, log_eps_bar[i])));
                    }
                }
            } else {
                const uint32_t di = s - par->n_warmup;
                chain_acc[i] += alpha;
                if (isfinite(dh)) {
                    dh_sum += fabs(dh_d);
                }
                if (is_div) {
                    div_cnt++;
                }
                if (draws_out != NULL) {
                    memcpy(draws_out + ((size_t)cid * par->n_draws + di) * D,
                           q_cur + (size_t)i * D, (size_t)D * sizeof(float));
                }
            }
        }
    }

    memcpy(q_final + (size_t)c_start * D, q_cur, cd * sizeof(float));
    double acc_sum = 0.0;
    double step_sum = 0.0;
    for (uint32_t i = 0u; i < C; i++) {
        const double ma = (double)chain_acc[i] / (double)par->n_draws;
        if (accept_out != NULL) {
            accept_out[c_start + i] = (float)ma;
        }
        acc_sum += ma;
        step_sum += (double)dt_arr[i];
    }
    *acc_sum_out = acc_sum;
    *step_sum_out = step_sum;
    *dh_sum_out = dh_sum;
    *div_out = div_cnt;
    free(raw);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mcmc_hmc_range(const bm_mcmc_model_desc *model,
                      const bm_mcmc_cpu_model *data, const float *inv_mass,
                      const float *q_init, float *q_final, float *draws_out,
                      float *accept_out, const bm_mcmc_hmc_params *params,
                      uint32_t c_start, uint32_t c_end, double *acc_sum_out,
                      double *step_sum_out, double *dh_sum_out,
                      uint32_t *div_out)
{
    if (c_start >= c_end) {
        if (acc_sum_out != NULL) *acc_sum_out = 0.0;
        if (step_sum_out != NULL) *step_sum_out = 0.0;
        if (dh_sum_out != NULL) *dh_sum_out = 0.0;
        if (div_out != NULL) *div_out = 0u;
        return BM_OK;
    }
    const uint32_t D = model->dim;
    float inv_sqrt_stack[256];
    float *inv_sqrt_im = NULL;
    if (inv_mass != NULL) {
        inv_sqrt_im = D <= 256u ? inv_sqrt_stack
                                : (float *)malloc((size_t)D * sizeof(float));
        if (inv_sqrt_im == NULL) {
            return BM_ERR_MEMORY;
        }
        for (uint32_t j = 0u; j < D; j++) {
            inv_sqrt_im[j] = 1.0f / sqrtf(inv_mass[j]);
        }
    }

    const uint32_t C = c_end - c_start;
    double acc_sum = 0.0, step_sum = 0.0, dh_sum = 0.0;
    uint32_t div_cnt = 0u;
    bm_status st = BM_OK;

    if (bm_sme_present() &&
        ((model->kind == BM_MCMC_MODEL_BAYES_LOGREG && C >= 16u &&
          model->n_data >= 64u && D >= 16u) ||
         (model->kind == BM_MCMC_MODEL_MVN_PREC && C >= 32u && D >= 32u))) {
        st = hmc_range_batched_sme(model, data, inv_mass, inv_sqrt_im, q_init,
                                   q_final, draws_out, accept_out, params,
                                   c_start, c_end, &acc_sum, &step_sum, &dh_sum,
                                   &div_cnt);
    } else {
        const uint32_t nt = resolve_threads(params->threads, C, 1u);
        hmc_range_job job;
        memset(&job, 0, sizeof job);
        job.m = model;
        job.d = data;
        job.inv_mass = inv_mass;
        job.inv_sqrt_im = inv_sqrt_im;
        job.q_init = q_init;
        job.q_final = q_final;
        job.draws_out = draws_out;
        job.accept_out = accept_out;
        job.p = params;
        job.c_start = c_start;
        job.c_end = c_end;
        job.n_parts = nt;
        if (nt <= 1u) {
            hmc_range_worker(&job, 0u);
        } else {
            bm_sme_pool_run(hmc_range_worker, &job, nt);
        }
        int err = __atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
        st = err == 0 ? BM_OK : (bm_status)err;
        for (uint32_t t = 0u; t < nt; t++) {
            acc_sum += job.part_acc_sum[t];
            step_sum += job.part_step_sum[t];
            dh_sum += job.part_dh_sum[t];
            div_cnt += job.part_div[t];
        }
    }

    if (inv_sqrt_im != NULL && inv_sqrt_im != inv_sqrt_stack) {
        free(inv_sqrt_im);
    }
    if (acc_sum_out != NULL) *acc_sum_out = acc_sum;
    if (step_sum_out != NULL) *step_sum_out = step_sum;
    if (dh_sum_out != NULL) *dh_sum_out = dh_sum;
    if (div_out != NULL) *div_out = div_cnt;
    return st;
}

bm_status bm_cpu_mcmc_hmc_f32(const bm_mcmc_model_desc *model,
                              const bm_mcmc_cpu_model *data,
                              const float *inv_mass, const float *q_init,
                              float *q_final, float *draws_out,
                              float *accept_out,
                              const bm_mcmc_hmc_params *params,
                              bm_mcmc_hmc_info *info)
{
    bm_status st = bm_mcmc_model_desc_check(model);
    if (st != BM_OK) return st;
    st = bm_mcmc_hmc_params_check(params);
    if (st != BM_OK) return st;
    if (q_init == NULL || q_final == NULL) return BM_ERR_ARG;
    st = check_cpu_model_data(model, data);
    if (st != BM_OK) return st;
    st = check_inv_mass_cpu(inv_mass, model->dim);
    if (st != BM_OK) return st;

    size_t cd = 0u, csd = 0u;
    if (mul_overflow_sz((size_t)params->n_chains, (size_t)model->dim, &cd) ||
        cd > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    if (draws_out != NULL &&
        (mul_overflow_sz(cd, (size_t)params->n_draws, &csd) ||
         csd > MCMC_MAX_ELEMS)) {
        return BM_ERR_RANGE;
    }
    const size_t qb = cd * sizeof(float);
    const size_t db = csd * sizeof(float);
    const size_t ab = (size_t)params->n_chains * sizeof(float);
    const size_t mb = (size_t)model->dim * sizeof(float);

    if (ptrs_overlap(q_init, qb, q_final, qb) ||
        ptrs_overlap(inv_mass, mb, q_final, qb) ||
        model_overlaps_out(model, data, q_final, qb)) {
        return BM_ERR_ARG;
    }
    if (draws_out != NULL) {
        if (ptrs_overlap(draws_out, db, q_init, qb) ||
            ptrs_overlap(draws_out, db, q_final, qb) ||
            ptrs_overlap(draws_out, db, inv_mass, mb) ||
            model_overlaps_out(model, data, draws_out, db)) {
            return BM_ERR_ARG;
        }
    }
    if (accept_out != NULL) {
        if (ptrs_overlap(accept_out, ab, q_init, qb) ||
            ptrs_overlap(accept_out, ab, q_final, qb) ||
            ptrs_overlap(accept_out, ab, inv_mass, mb) ||
            (draws_out != NULL && ptrs_overlap(accept_out, ab, draws_out, db)) ||
            model_overlaps_out(model, data, accept_out, ab)) {
            return BM_ERR_ARG;
        }
    }

    double acc_sum = 0.0, step_sum = 0.0, dh_sum = 0.0;
    uint32_t div_cnt = 0u;
    st = bm_cpu_mcmc_hmc_range(model, data, inv_mass, q_init, q_final,
                               draws_out, accept_out, params, 0u,
                               params->n_chains, &acc_sum, &step_sum, &dh_sum,
                               &div_cnt);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        const double inv_c = 1.0 / (double)params->n_chains;
        const uint64_t total_draws_u64 =
            (uint64_t)params->n_chains * (uint64_t)params->n_draws;
        const double total_draws = (double)total_draws_u64;
        info->mean_accept_prob = acc_sum * inv_c;
        info->mean_step_size = step_sum * inv_c;
        info->mean_abs_energy_err =
            total_draws > 0.0 ? (dh_sum / total_draws) : 0.0;
        info->divergent_transitions = div_cnt;
        info->status_flag = ((uint64_t)div_cnt >= total_draws_u64)
                                ? BM_MCMC_STATUS_BREAKDOWN
                                : BM_MCMC_STATUS_OK;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Stack-Free Iterative Multi-Chain NUTS (Hidden Range Helper + Public CPU API)
// ---------------------------------------------------------------------------

static inline int check_u_turn(const float *q_minus, const float *p_minus,
                               const float *q_plus, const float *p_plus,
                               const float *inv_mass, uint32_t D)
{
    float32x4_t vd0 = vdupq_n_f32(0.0f);
    float32x4_t vd1 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 4u <= D; j += 4u) {
        float32x4_t dq = vsubq_f32(vld1q_f32(q_plus + j), vld1q_f32(q_minus + j));
        float32x4_t pm = vld1q_f32(p_minus + j);
        float32x4_t pp = vld1q_f32(p_plus + j);
        if (inv_mass != NULL) {
            float32x4_t vim = vld1q_f32(inv_mass + j);
            pm = vmulq_f32(pm, vim);
            pp = vmulq_f32(pp, vim);
        }
        vd0 = vfmaq_f32(vd0, dq, pm);
        vd1 = vfmaq_f32(vd1, dq, pp);
    }
    float d0 = vaddvq_f32(vd0);
    float d1 = vaddvq_f32(vd1);
    for (; j < D; j++) {
        const float dq = q_plus[j] - q_minus[j];
        const float im = inv_mass != NULL ? inv_mass[j] : 1.0f;
        d0 = fmaf(dq, im * p_minus[j], d0);
        d1 = fmaf(dq, im * p_plus[j], d1);
    }
    return (d0 < 0.0f) || (d1 < 0.0f);
}

typedef struct nuts_range_job {
    const bm_mcmc_model_desc *m;
    const bm_mcmc_cpu_model *d;
    const float *inv_mass;
    const float *inv_sqrt_im;
    const float *q_init;
    float *q_final;
    float *draws_out;
    float *accept_out;
    uint32_t *depth_out;
    const bm_mcmc_nuts_params *p;
    uint32_t c_start;
    uint32_t c_end;
    uint32_t n_parts;
    double part_acc_sum[BM_MCMC_MAX_THREADS];
    double part_depth_sum[BM_MCMC_MAX_THREADS];
    double part_steps_sum[BM_MCMC_MAX_THREADS];
    double part_eps_sum[BM_MCMC_MAX_THREADS];
    uint32_t part_div[BM_MCMC_MAX_THREADS];
    int err;
} nuts_range_job;

static void nuts_range_worker(void *ctx, uint32_t part)
{
    nuts_range_job *j = (nuts_range_job *)ctx;
    const uint32_t total = j->c_end - j->c_start;
    const uint32_t c0 =
        j->c_start + (uint32_t)(((uint64_t)total * part) / j->n_parts);
    const uint32_t c1 =
        j->c_start + (uint32_t)(((uint64_t)total * (part + 1u)) / j->n_parts);
    const uint32_t D = j->m->dim;
    const bm_mcmc_nuts_params *par = j->p;
    const uint32_t max_depth = par->max_depth;
    const uint32_t k0 = (uint32_t)par->seed;
    const uint32_t k1 = (uint32_t)(par->seed >> 32);
    const uint32_t total_draws = par->n_warmup + par->n_draws;
    const int adapt = (par->flags & BM_MCMC_FLAG_ADAPT_STEP) != 0u;
    const float target_acc =
        par->target_accept == 0.0f ? 0.80f : par->target_accept;
    const float max_dh = par->max_delta_h == 0.0f ? 1000.0f : par->max_delta_h;

    // 14 state vectors + 2 * max_depth checkpoint vectors (zero recursion!).
    const size_t n_vecs = 14u + 2u * (size_t)max_depth;
    float *ws = (float *)malloc(n_vecs * (size_t)D * sizeof(float));
    if (ws == NULL) {
        __atomic_store_n(&j->err, (int)BM_ERR_MEMORY, __ATOMIC_RELEASE);
        return;
    }
    float *q_cur = ws + 0u * D;
    float *g_cur = ws + 1u * D;
    float *q_m = ws + 2u * D;
    float *p_m = ws + 3u * D;
    float *g_m = ws + 4u * D;
    float *q_p = ws + 5u * D;
    float *p_p = ws + 6u * D;
    float *g_p = ws + 7u * D;
    float *q_prop = ws + 8u * D;
    float *g_prop = ws + 9u * D;
    float *sub_q = ws + 10u * D;
    float *sub_g = ws + 11u * D;
    float *cur_q = ws + 12u * D;
    float *cur_p = ws + 13u * D;
    float *ckpt_q = ws + 14u * D;
    float *ckpt_p = ckpt_q + (size_t)max_depth * D;

    float g_tmp_stack[256];
    float *cur_g =
        D <= 256u ? g_tmp_stack : (float *)malloc((size_t)D * sizeof(float));
    if (cur_g == NULL) {
        free(ws);
        __atomic_store_n(&j->err, (int)BM_ERR_MEMORY, __ATOMIC_RELEASE);
        return;
    }

    double acc_all = 0.0, depth_all = 0.0, steps_all = 0.0, eps_all = 0.0;
    uint32_t div_all = 0u;

    for (uint32_t c = c0; c < c1; c++) {
        memcpy(q_cur, j->q_init + (size_t)c * D, (size_t)D * sizeof(float));
        float u_cur = eval_potential_single(j->m, j->d, q_cur, g_cur);

        float dt = par->step_size;
        const float mu_da = mcmc_logf(10.0f * dt);
        float log_eps_bar = mcmc_logf(dt);
        float h_bar = 0.0f;

        double chain_acc = 0.0;
        uint32_t last_depth = 0u;

        for (uint32_t s = 0u; s < total_draws; s++) {
            float ke0 = 0.0f;
            sample_momentum_chain(c, s, k0, k1, D, j->inv_sqrt_im, p_m, &ke0);
            const float h0 = u_cur + ke0;

            memcpy(q_m, q_cur, (size_t)D * sizeof(float));
            memcpy(g_m, g_cur, (size_t)D * sizeof(float));
            memcpy(q_p, q_cur, (size_t)D * sizeof(float));
            memcpy(p_p, p_m, (size_t)D * sizeof(float));
            memcpy(g_p, g_cur, (size_t)D * sizeof(float));
            memcpy(q_prop, q_cur, (size_t)D * sizeof(float));
            memcpy(g_prop, g_cur, (size_t)D * sizeof(float));
            float u_prop = u_cur;

            float log_sum_w = 0.0f;
            float alpha_sum = 0.0f;
            uint32_t n_alpha = 0u;
            uint32_t tree_depth = 0u;
            uint32_t total_lf = 0u;
            int divergent = 0;

            for (uint32_t depth = 0u; depth < max_depth; depth++) {
                uint32_t dir_r[4];
                philox4x32_10(c, s, 2u, depth, k0, k1, dir_r);
                const int dir = (dir_r[0] & 1u) != 0u ? 1 : -1;
                const float signed_dt = dir > 0 ? dt : -dt;
                const float half_sdt = 0.5f * signed_dt;

                if (dir > 0) {
                    memcpy(cur_q, q_p, (size_t)D * sizeof(float));
                    memcpy(cur_p, p_p, (size_t)D * sizeof(float));
                    memcpy(cur_g, g_p, (size_t)D * sizeof(float));
                } else {
                    memcpy(cur_q, q_m, (size_t)D * sizeof(float));
                    memcpy(cur_p, p_m, (size_t)D * sizeof(float));
                    memcpy(cur_g, g_m, (size_t)D * sizeof(float));
                }

                float sub_log_w = -INFINITY;
                float sub_u = u_cur;
                int sub_turning = 0;
                int sub_div = 0;
                const uint32_t n_sub = 1u << depth;

                for (uint32_t k = 0u; k < n_sub; k++) {
                    // Single Velocity-Verlet leapfrog step in direction dir.
                    for (uint32_t d = 0u; d < D; d++) {
                        cur_p[d] = fmaf(-half_sdt, cur_g[d], cur_p[d]);
                        const float im =
                            j->inv_mass != NULL ? j->inv_mass[d] : 1.0f;
                        cur_q[d] = fmaf(signed_dt, im * cur_p[d], cur_q[d]);
                    }
                    const float u_new =
                        eval_potential_single(j->m, j->d, cur_q, cur_g);
                    for (uint32_t d = 0u; d < D; d++) {
                        cur_p[d] = fmaf(-half_sdt, cur_g[d], cur_p[d]);
                    }
                    total_lf++;

                    const float ke_new =
                        kinetic_energy(cur_p, j->inv_mass, D);
                    const float h_new = u_new + ke_new;
                    const float dh = h_new - h0;
                    if (!isfinite(h_new) || !isfinite(dh) || dh > max_dh) {
                        sub_div = 1;
                        divergent = 1;
                        break;
                    }
                    alpha_sum += (dh <= 0.0f) ? 1.0f : mcmc_expf(-dh);
                    n_alpha++;

                    const float lw = -dh;
                    const float new_sub_lw = mcmc_log_add_exp(sub_log_w, lw);
                    if (k == 0u) {
                        memcpy(sub_q, cur_q, (size_t)D * sizeof(float));
                        memcpy(sub_g, cur_g, (size_t)D * sizeof(float));
                        sub_u = u_new;
                    } else {
                        uint32_t lr[4];
                        const uint32_t leaf_idx = (1u << depth) + k;
                        philox4x32_10(c, s, 3u, leaf_idx, k0, k1, lr);
                        const float u_leaf = u32_to_u01_open(lr[0]);
                        const float p_pick = mcmc_expf(lw - new_sub_lw);
                        if (u_leaf < p_pick) {
                            memcpy(sub_q, cur_q, (size_t)D * sizeof(float));
                            memcpy(sub_g, cur_g, (size_t)D * sizeof(float));
                            sub_u = u_new;
                        }
                    }
                    sub_log_w = new_sub_lw;

                    // Stack-free iterative binary-tree checkpoint U-turn check.
                    if ((k & 1u) == 0u) {
                        const uint32_t slot =
                            (uint32_t)__builtin_popcount(k);
                        memcpy(ckpt_q + (size_t)slot * D, cur_q,
                               (size_t)D * sizeof(float));
                        memcpy(ckpt_p + (size_t)slot * D, cur_p,
                               (size_t)D * sizeof(float));
                    } else {
                        const uint32_t pop = (uint32_t)__builtin_popcount(k);
                        const uint32_t trailing =
                            (uint32_t)__builtin_ctz(~k);
                        for (uint32_t m_lvl = 1u; m_lvl <= trailing; m_lvl++) {
                            const uint32_t slot = pop - m_lvl;
                            const float *cq = ckpt_q + (size_t)slot * D;
                            const float *cp = ckpt_p + (size_t)slot * D;
                            const int turned =
                                dir > 0
                                    ? check_u_turn(cq, cp, cur_q, cur_p,
                                                   j->inv_mass, D)
                                    : check_u_turn(cur_q, cur_p, cq, cp,
                                                   j->inv_mass, D);
                            if (turned) {
                                sub_turning = 1;
                                break;
                            }
                        }
                        if (sub_turning) {
                            break;
                        }
                    }
                }

                tree_depth = depth + 1u;
                if (sub_div || sub_turning) {
                    break;
                }

                if (dir > 0) {
                    memcpy(q_p, cur_q, (size_t)D * sizeof(float));
                    memcpy(p_p, cur_p, (size_t)D * sizeof(float));
                    memcpy(g_p, cur_g, (size_t)D * sizeof(float));
                } else {
                    memcpy(q_m, cur_q, (size_t)D * sizeof(float));
                    memcpy(p_m, cur_p, (size_t)D * sizeof(float));
                    memcpy(g_m, cur_g, (size_t)D * sizeof(float));
                }

                // Biased progressive multinomial proposal merge.
                const float accept_sub =
                    sub_log_w >= log_sum_w ? 1.0f
                                           : mcmc_expf(sub_log_w - log_sum_w);
                const float u_merge = u32_to_u01_open(dir_r[1]);
                if (u_merge < accept_sub) {
                    memcpy(q_prop, sub_q, (size_t)D * sizeof(float));
                    memcpy(g_prop, sub_g, (size_t)D * sizeof(float));
                    u_prop = sub_u;
                }
                log_sum_w = mcmc_log_add_exp(log_sum_w, sub_log_w);

                if (check_u_turn(q_m, p_m, q_p, p_p, j->inv_mass, D)) {
                    break;
                }
            }

            memcpy(q_cur, q_prop, (size_t)D * sizeof(float));
            memcpy(g_cur, g_prop, (size_t)D * sizeof(float));
            u_cur = u_prop;
            const float alpha_draw =
                n_alpha > 0u ? (alpha_sum / (float)n_alpha) : 0.0f;

            if (s < par->n_warmup) {
                if (adapt) {
                    const float m_it = (float)(s + 1u);
                    const float w = 1.0f / (m_it + 10.0f);
                    h_bar = (1.0f - w) * h_bar + w * (target_acc - alpha_draw);
                    const float log_eps =
                        mu_da - (sqrtf(m_it) / 0.05f) * h_bar;
                    const float eta = mcmc_expf(-0.75f * mcmc_logf(m_it));
                    log_eps_bar = eta * log_eps + (1.0f - eta) * log_eps_bar;
                    dt = mcmc_expf(fmaxf(-12.0f, fminf(4.0f, log_eps)));
                    if (s + 1u == par->n_warmup) {
                        dt = mcmc_expf(fmaxf(-12.0f, fminf(4.0f, log_eps_bar)));
                    }
                }
            } else {
                const uint32_t di = s - par->n_warmup;
                chain_acc += (double)alpha_draw;
                depth_all += (double)tree_depth;
                steps_all += (double)total_lf;
                last_depth = tree_depth;
                if (divergent) {
                    div_all++;
                }
                if (j->draws_out != NULL) {
                    memcpy(j->draws_out + ((size_t)c * par->n_draws + di) * D,
                           q_cur, (size_t)D * sizeof(float));
                }
            }
        }

        memcpy(j->q_final + (size_t)c * D, q_cur, (size_t)D * sizeof(float));
        const double mean_c_acc = chain_acc / (double)par->n_draws;
        if (j->accept_out != NULL) {
            j->accept_out[c] = (float)mean_c_acc;
        }
        if (j->depth_out != NULL) {
            j->depth_out[c] = last_depth;
        }
        acc_all += mean_c_acc;
        eps_all += (double)dt;
    }

    j->part_acc_sum[part] = acc_all;
    j->part_depth_sum[part] = depth_all;
    j->part_steps_sum[part] = steps_all;
    j->part_eps_sum[part] = eps_all;
    j->part_div[part] = div_all;
    if (cur_g != g_tmp_stack) {
        free(cur_g);
    }
    free(ws);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mcmc_nuts_range(const bm_mcmc_model_desc *model,
                       const bm_mcmc_cpu_model *data, const float *inv_mass,
                       const float *q_init, float *q_final, float *draws_out,
                       float *accept_out, uint32_t *depth_out,
                       const bm_mcmc_nuts_params *params, uint32_t c_start,
                       uint32_t c_end, double *acc_sum_out,
                       double *depth_sum_out, double *steps_sum_out,
                       double *eps_sum_out, uint32_t *div_out)
{
    if (c_start >= c_end) {
        if (acc_sum_out != NULL) *acc_sum_out = 0.0;
        if (depth_sum_out != NULL) *depth_sum_out = 0.0;
        if (steps_sum_out != NULL) *steps_sum_out = 0.0;
        if (eps_sum_out != NULL) *eps_sum_out = 0.0;
        if (div_out != NULL) *div_out = 0u;
        return BM_OK;
    }
    const uint32_t D = model->dim;
    float inv_sqrt_stack[256];
    float *inv_sqrt_im = NULL;
    if (inv_mass != NULL) {
        inv_sqrt_im = D <= 256u ? inv_sqrt_stack
                                : (float *)malloc((size_t)D * sizeof(float));
        if (inv_sqrt_im == NULL) {
            return BM_ERR_MEMORY;
        }
        for (uint32_t j = 0u; j < D; j++) {
            inv_sqrt_im[j] = 1.0f / sqrtf(inv_mass[j]);
        }
    }
    const uint32_t C = c_end - c_start;
    const uint32_t nt = resolve_threads(params->threads, C, 1u);
    nuts_range_job job;
    memset(&job, 0, sizeof job);
    job.m = model;
    job.d = data;
    job.inv_mass = inv_mass;
    job.inv_sqrt_im = inv_sqrt_im;
    job.q_init = q_init;
    job.q_final = q_final;
    job.draws_out = draws_out;
    job.accept_out = accept_out;
    job.depth_out = depth_out;
    job.p = params;
    job.c_start = c_start;
    job.c_end = c_end;
    job.n_parts = nt;
    if (nt <= 1u) {
        nuts_range_worker(&job, 0u);
    } else {
        bm_sme_pool_run(nuts_range_worker, &job, nt);
    }
    int err = __atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
    if (inv_sqrt_im != NULL && inv_sqrt_im != inv_sqrt_stack) {
        free(inv_sqrt_im);
    }
    if (err != 0) {
        return (bm_status)err;
    }
    double acc = 0.0, dep = 0.0, stp = 0.0, eps = 0.0;
    uint32_t dv = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        acc += job.part_acc_sum[t];
        dep += job.part_depth_sum[t];
        stp += job.part_steps_sum[t];
        eps += job.part_eps_sum[t];
        dv += job.part_div[t];
    }
    if (acc_sum_out != NULL) *acc_sum_out = acc;
    if (depth_sum_out != NULL) *depth_sum_out = dep;
    if (steps_sum_out != NULL) *steps_sum_out = stp;
    if (eps_sum_out != NULL) *eps_sum_out = eps;
    if (div_out != NULL) *div_out = dv;
    return BM_OK;
}

bm_status bm_cpu_mcmc_nuts_f32(const bm_mcmc_model_desc *model,
                               const bm_mcmc_cpu_model *data,
                               const float *inv_mass, const float *q_init,
                               float *q_final, float *draws_out,
                               float *accept_out, uint32_t *depth_out,
                               const bm_mcmc_nuts_params *params,
                               bm_mcmc_nuts_info *info)
{
    bm_status st = bm_mcmc_model_desc_check(model);
    if (st != BM_OK) return st;
    st = bm_mcmc_nuts_params_check(params);
    if (st != BM_OK) return st;
    if (q_init == NULL || q_final == NULL) return BM_ERR_ARG;
    st = check_cpu_model_data(model, data);
    if (st != BM_OK) return st;
    st = check_inv_mass_cpu(inv_mass, model->dim);
    if (st != BM_OK) return st;

    size_t cd = 0u, csd = 0u;
    if (mul_overflow_sz((size_t)params->n_chains, (size_t)model->dim, &cd) ||
        cd > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    if (draws_out != NULL &&
        (mul_overflow_sz(cd, (size_t)params->n_draws, &csd) ||
         csd > MCMC_MAX_ELEMS)) {
        return BM_ERR_RANGE;
    }
    const size_t qb = cd * sizeof(float);
    const size_t db = csd * sizeof(float);
    const size_t ab = (size_t)params->n_chains * sizeof(float);
    const size_t dpb = (size_t)params->n_chains * sizeof(uint32_t);
    const size_t mb = (size_t)model->dim * sizeof(float);

    if (ptrs_overlap(q_init, qb, q_final, qb) ||
        ptrs_overlap(inv_mass, mb, q_final, qb) ||
        model_overlaps_out(model, data, q_final, qb)) {
        return BM_ERR_ARG;
    }
    if (draws_out != NULL) {
        if (ptrs_overlap(draws_out, db, q_init, qb) ||
            ptrs_overlap(draws_out, db, q_final, qb) ||
            ptrs_overlap(draws_out, db, inv_mass, mb) ||
            model_overlaps_out(model, data, draws_out, db)) {
            return BM_ERR_ARG;
        }
    }
    if (accept_out != NULL) {
        if (ptrs_overlap(accept_out, ab, q_init, qb) ||
            ptrs_overlap(accept_out, ab, q_final, qb) ||
            ptrs_overlap(accept_out, ab, inv_mass, mb) ||
            (draws_out != NULL && ptrs_overlap(accept_out, ab, draws_out, db)) ||
            model_overlaps_out(model, data, accept_out, ab)) {
            return BM_ERR_ARG;
        }
    }
    if (depth_out != NULL) {
        if (ptrs_overlap(depth_out, dpb, q_init, qb) ||
            ptrs_overlap(depth_out, dpb, q_final, qb) ||
            ptrs_overlap(depth_out, dpb, inv_mass, mb) ||
            (draws_out != NULL && ptrs_overlap(depth_out, dpb, draws_out, db)) ||
            (accept_out != NULL && ptrs_overlap(depth_out, dpb, accept_out, ab)) ||
            model_overlaps_out(model, data, depth_out, dpb)) {
            return BM_ERR_ARG;
        }
    }

    double acc = 0.0, dep = 0.0, stp = 0.0, eps = 0.0;
    uint32_t dv = 0u;
    st = bm_cpu_mcmc_nuts_range(model, data, inv_mass, q_init, q_final,
                                draws_out, accept_out, depth_out, params, 0u,
                                params->n_chains, &acc, &dep, &stp, &eps, &dv);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        const double inv_c = 1.0 / (double)params->n_chains;
        const uint64_t total_draws_u64 =
            (uint64_t)params->n_chains * (uint64_t)params->n_draws;
        const double total_draws = (double)total_draws_u64;
        info->mean_accept_prob = acc * inv_c;
        info->mean_tree_depth = total_draws > 0.0 ? (dep / total_draws) : 0.0;
        info->mean_leapfrog_steps =
            total_draws > 0.0 ? (stp / total_draws) : 0.0;
        info->mean_step_size = eps * inv_c;
        info->divergent_transitions = dv;
        info->status_flag = ((uint64_t)dv >= total_draws_u64)
                                ? BM_MCMC_STATUS_BREAKDOWN
                                : BM_MCMC_STATUS_OK;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Zero-Materialization Stein Variational Gradient Descent (SVGD)
// ---------------------------------------------------------------------------

static int cmp_float_asc(const void *a, const void *b)
{
    const float x = *(const float *)a;
    const float y = *(const float *)b;
    return (x > y) - (x < y);
}

static float svgd_median_bandwidth(const float *X, uint32_t M, uint32_t D)
{
    if (M <= 1u) {
        return 1.0f;
    }
    const uint32_t P = M < MCMC_SVGD_MED_SUB ? M : MCMC_SVGD_MED_SUB;
    const uint32_t n_pairs = (P * (P - 1u)) / 2u;
    float d2_buf[(MCMC_SVGD_MED_SUB * (MCMC_SVGD_MED_SUB - 1u)) / 2u];
    uint32_t idx = 0u;
    for (uint32_t a = 0u; a < P; a++) {
        const uint32_t ia = (uint32_t)(((uint64_t)a * M) / P);
        const float *xa = X + (size_t)ia * D;
        for (uint32_t b = a + 1u; b < P; b++) {
            const uint32_t ib = (uint32_t)(((uint64_t)b * M) / P);
            const float *xb = X + (size_t)ib * D;
            float32x4_t vs = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= D; j += 4u) {
                float32x4_t diff =
                    vsubq_f32(vld1q_f32(xa + j), vld1q_f32(xb + j));
                vs = vfmaq_f32(vs, diff, diff);
            }
            float d2 = vaddvq_f32(vs);
            for (; j < D; j++) {
                const float diff = xa[j] - xb[j];
                d2 = fmaf(diff, diff, d2);
            }
            d2_buf[idx++] = d2;
        }
    }
    qsort(d2_buf, n_pairs, sizeof(float), cmp_float_asc);
    float med = (n_pairs & 1u) != 0u
                    ? d2_buf[n_pairs / 2u]
                    : 0.5f * (d2_buf[n_pairs / 2u - 1u] + d2_buf[n_pairs / 2u]);
    const float denom = mcmc_logf((float)M + 1.0f);
    float h = denom > 0.0f ? (med / denom) : med;
    if (!isfinite(h) || h < 1e-6f) {
        h = 1e-6f;
    }
    return h;
}

typedef struct svgd_step_job {
    const float *X;      // [M, D]
    const float *V;      // [M, D], v_j = -grad_U(x_j) - (2/h) * x_j
    float *X_next;       // [M, D]
    float *acc_buf;      // [M, D] or NULL for SGD
    uint32_t M;
    uint32_t D;
    uint32_t i_start;
    uint32_t i_end;
    float inv_h;
    float two_over_h;
    float inv_m;
    float lr;
    bm_mcmc_svgd_opt opt;
    float rms_alpha;
    float rms_eps;
    uint32_t iter_idx;
    uint32_t n_parts;
    double part_phi2[BM_MCMC_MAX_THREADS];
    uint32_t part_nf[BM_MCMC_MAX_THREADS];
    int err;
} svgd_step_job;

static void svgd_step_worker(void *ctx, uint32_t part)
{
    svgd_step_job *j = (svgd_step_job *)ctx;
    const uint32_t span = j->i_end - j->i_start;
    const uint32_t r0 =
        j->i_start + (uint32_t)(((uint64_t)span * part) / j->n_parts);
    const uint32_t r1 =
        j->i_start + (uint32_t)(((uint64_t)span * (part + 1u)) / j->n_parts);
    const uint32_t M = j->M;
    const uint32_t D = j->D;

    float phi_stack[256];
    float *phi =
        D <= 256u ? phi_stack : (float *)malloc((size_t)D * sizeof(float));
    if (phi == NULL) {
        __atomic_store_n(&j->err, (int)BM_ERR_MEMORY, __ATOMIC_RELEASE);
        return;
    }

    double sum_phi2 = 0.0;
    uint32_t nf = 0u;

    for (uint32_t i = r0; i < r1; i++) {
        const float *xi = j->X + (size_t)i * D;
        memset(phi, 0, (size_t)D * sizeof(float));
        float ksum = 0.0f;
        for (uint32_t p = 0u; p < M; p++) {
            const float *xp = j->X + (size_t)p * D;
            float d2 = 0.0f;
            if (p != i) {
                float32x4_t vs = vdupq_n_f32(0.0f);
                uint32_t d = 0u;
                for (; d + 4u <= D; d += 4u) {
                    float32x4_t diff =
                        vsubq_f32(vld1q_f32(xi + d), vld1q_f32(xp + d));
                    vs = vfmaq_f32(vs, diff, diff);
                }
                d2 = vaddvq_f32(vs);
                for (; d < D; d++) {
                    const float diff = xi[d] - xp[d];
                    d2 = fmaf(diff, diff, d2);
                }
            }
            const float kij = (p == i) ? 1.0f : mcmc_expf(-d2 * j->inv_h);
            ksum += kij;
            const float *vp = j->V + (size_t)p * D;
            const float32x4_t vk = vdupq_n_f32(kij);
            uint32_t d = 0u;
            for (; d + 4u <= D; d += 4u) {
                float32x4_t va = vld1q_f32(phi + d);
                vst1q_f32(phi + d, vfmaq_f32(va, vk, vld1q_f32(vp + d)));
            }
            for (; d < D; d++) {
                phi[d] = fmaf(kij, vp[d], phi[d]);
            }
        }

        const float scale_x = j->two_over_h * ksum;
        float *xout = j->X_next + (size_t)i * D;
        float *acc = j->acc_buf != NULL ? (j->acc_buf + (size_t)i * D) : NULL;
        for (uint32_t d = 0u; d < D; d++) {
            const float ph = fmaf(scale_x, xi[d], phi[d]) * j->inv_m;
            if (!isfinite(ph)) {
                nf = 1u;
            }
            sum_phi2 += (double)ph * (double)ph;
            float step_val = ph;
            if (j->opt == BM_MCMC_SVGD_OPT_ADAGRAD) {
                const float a = acc[d] + ph * ph;
                acc[d] = a;
                step_val = ph / (sqrtf(a) + j->rms_eps);
            } else if (j->opt == BM_MCMC_SVGD_OPT_RMSPROP) {
                const float a =
                    j->iter_idx == 0u
                        ? (ph * ph)
                        : fmaf(j->rms_alpha, acc[d],
                               (1.0f - j->rms_alpha) * ph * ph);
                acc[d] = a;
                step_val = ph / (sqrtf(a) + j->rms_eps);
            }
            xout[d] = fmaf(j->lr, step_val, xi[d]);
        }
    }

    j->part_phi2[part] = sum_phi2;
    j->part_nf[part] = nf;
    if (phi != phi_stack) {
        free(phi);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mcmc_svgd_iter_range(const float *X, const float *V, float *X_next,
                            float *acc_buf, uint32_t M, uint32_t D,
                            uint32_t i_start, uint32_t i_end, float h,
                            const bm_mcmc_svgd_params *params,
                            uint32_t iter_idx, double *phi2_out,
                            uint32_t *nf_out)
{
    if (i_start >= i_end) {
        if (phi2_out != NULL) *phi2_out = 0.0;
        if (nf_out != NULL) *nf_out = 0u;
        return BM_OK;
    }
    const uint32_t span = i_end - i_start;
    const uint32_t nt = resolve_threads(params->threads, span, 1u);
    svgd_step_job job;
    memset(&job, 0, sizeof job);
    job.X = X;
    job.V = V;
    job.X_next = X_next;
    job.acc_buf = acc_buf;
    job.M = M;
    job.D = D;
    job.i_start = i_start;
    job.i_end = i_end;
    job.inv_h = 1.0f / h;
    job.two_over_h = 2.0f / h;
    job.inv_m = 1.0f / (float)M;
    job.lr = params->step_size;
    job.opt = params->opt;
    job.rms_alpha = params->rms_alpha == 0.0f ? 0.9f : params->rms_alpha;
    job.rms_eps = params->rms_eps == 0.0f ? 1e-6f : params->rms_eps;
    job.iter_idx = iter_idx;
    job.n_parts = nt;
    if (nt <= 1u) {
        svgd_step_worker(&job, 0u);
    } else {
        bm_sme_pool_run(svgd_step_worker, &job, nt);
    }
    int err = __atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
    if (err != 0) {
        return (bm_status)err;
    }
    double p2 = 0.0;
    uint32_t nf = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        p2 += job.part_phi2[t];
        nf |= job.part_nf[t];
    }
    if (phi2_out != NULL) *phi2_out = p2;
    if (nf_out != NULL) *nf_out = nf;
    return BM_OK;
}

bm_status bm_cpu_mcmc_svgd_f32(const bm_mcmc_model_desc *model,
                               const bm_mcmc_cpu_model *data,
                               const float *x_init, float *x_final,
                               float *acc_io, const bm_mcmc_svgd_params *params,
                               bm_mcmc_svgd_info *info)
{
    bm_status st = bm_mcmc_model_desc_check(model);
    if (st != BM_OK) return st;
    st = bm_mcmc_svgd_params_check(params);
    if (st != BM_OK) return st;
    if (x_init == NULL || x_final == NULL) return BM_ERR_ARG;
    st = check_cpu_model_data(model, data);
    if (st != BM_OK) return st;

    const uint32_t M = params->n_particles;
    const uint32_t D = model->dim;
    size_t md = 0u;
    if (mul_overflow_sz((size_t)M, (size_t)D, &md) || md > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    const size_t xb = md * sizeof(float);
    if (ptrs_overlap(x_init, xb, x_final, xb) ||
        model_overlaps_out(model, data, x_final, xb)) {
        return BM_ERR_ARG;
    }
    if (acc_io != NULL) {
        if (ptrs_overlap(acc_io, xb, x_init, xb) ||
            ptrs_overlap(acc_io, xb, x_final, xb) ||
            model_overlaps_out(model, data, acc_io, xb)) {
            return BM_ERR_ARG;
        }
    }

    const int need_acc = params->opt != BM_MCMC_SVGD_OPT_SGD;
    const size_t total_f =
        md * (need_acc && acc_io == NULL ? 4u : 3u) + (size_t)M;
    int slot = -1;
    float *ws = (float *)mcmc_scratch_borrow(total_f * sizeof(float), &slot);
    if (ws == NULL) {
        return BM_ERR_MEMORY;
    }
    float *x_cur = ws;
    float *x_nxt = x_cur + md;
    float *v_buf = x_nxt + md;
    float *u_buf = v_buf + md;
    float *acc_buf = acc_io;
    if (need_acc && acc_buf == NULL) {
        acc_buf = u_buf + M;
        memset(acc_buf, 0, xb);
    }

    memcpy(x_cur, x_init, xb);
    float last_h = params->bandwidth > 0.0f ? params->bandwidth : 1.0f;
    double last_phi2 = 0.0;
    double last_mean_u = 0.0;
    uint32_t any_nf = 0u;

    for (uint32_t it = 0u; it < params->n_iters; it++) {
        // v_buf initially receives grad U(x); then v_j = -grad U(x_j) - (2/h) x_j.
        st = eval_potential_batch_fast(model, data, M, x_cur, u_buf, v_buf,
                                       params->threads);
        if (st != BM_OK) {
            mcmc_scratch_release(slot, ws);
            return st;
        }
        const float h = params->bandwidth > 0.0f
                            ? params->bandwidth
                            : svgd_median_bandwidth(x_cur, M, D);
        last_h = h;
        const float neg_two_h = -2.0f / h;
        for (size_t k = 0u; k < md; k++) {
            v_buf[k] = fmaf(neg_two_h, x_cur[k], -v_buf[k]);
        }

        double u_sum = 0.0;
        for (uint32_t i = 0u; i < M; i++) {
            if (!isfinite(u_buf[i])) {
                any_nf = 1u;
            }
            u_sum += (double)u_buf[i];
        }
        last_mean_u = u_sum / (double)M;

        uint32_t nf_it = 0u;
        st = bm_cpu_mcmc_svgd_iter_range(x_cur, v_buf, x_nxt, acc_buf, M, D, 0u,
                                         M, h, params, it, &last_phi2, &nf_it);
        if (st != BM_OK) {
            mcmc_scratch_release(slot, ws);
            return st;
        }
        any_nf |= nf_it;
        float *tmp = x_cur;
        x_cur = x_nxt;
        x_nxt = tmp;
    }

    memcpy(x_final, x_cur, xb);
    mcmc_scratch_release(slot, ws);

    if (info != NULL) {
        info->final_bandwidth = (double)last_h;
        info->final_grad_rms = sqrt(last_phi2 / (double)md);
        info->mean_potential = last_mean_u;
        info->status_flag =
            any_nf != 0u ? BM_MCMC_STATUS_BREAKDOWN : BM_MCMC_STATUS_OK;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Parallel-Tempering Replica-Exchange MALA (Hidden Range Helper + Public API)
// ---------------------------------------------------------------------------

static bm_status build_pt_ladders(uint32_t R, float step0, float min_beta,
                                  const float *betas_in,
                                  const float *steps_in, float *betas_out,
                                  float *steps_out)
{
    if (betas_in != NULL) {
        if (!isfinite(betas_in[0]) || fabsf(betas_in[0] - 1.0f) > 1e-5f) {
            return BM_ERR_ARG;
        }
        betas_out[0] = betas_in[0];
        for (uint32_t r = 1u; r < R; r++) {
            if (!isfinite(betas_in[r]) || !(betas_in[r] > 0.0f) ||
                !(betas_in[r] < betas_in[r - 1u])) {
                return BM_ERR_ARG;
            }
            betas_out[r] = betas_in[r];
        }
    } else {
        betas_out[0] = 1.0f;
        if (R > 1u) {
            const float log_mb = mcmc_logf(min_beta);
            const float inv_rm1 = 1.0f / (float)(R - 1u);
            for (uint32_t r = 1u; r < R; r++) {
                betas_out[r] = mcmc_expf(log_mb * ((float)r * inv_rm1));
            }
        }
    }
    if (steps_in != NULL) {
        for (uint32_t r = 0u; r < R; r++) {
            if (!isfinite(steps_in[r]) || !(steps_in[r] > 0.0f)) {
                return BM_ERR_ARG;
            }
            const float s2 = steps_in[r] * steps_in[r];
            if (!isfinite(s2) || !(s2 > 0.0f) || !isfinite(0.5f / s2)) {
                return BM_ERR_RANGE;
            }
            steps_out[r] = steps_in[r];
        }
    } else {
        for (uint32_t r = 0u; r < R; r++) {
            const float s = step0 / sqrtf(betas_out[r]);
            const float s2 = s * s;
            if (!isfinite(s2) || !(s2 > 0.0f) || !isfinite(0.5f / s2)) {
                return BM_ERR_RANGE;
            }
            steps_out[r] = s;
        }
    }
    return BM_OK;
}

typedef struct pt_range_job {
    const bm_mcmc_model_desc *m;
    const bm_mcmc_cpu_model *d;
    const float *betas;
    const float *steps;
    const float *q_init;
    float *q_final;
    float *cold_draws_out;
    float *accept_out;
    const bm_mcmc_pt_mala_params *p;
    uint32_t e_start;
    uint32_t e_end;
    uint32_t n_parts;
    double *part_swap_acc;  // [n_parts * max(1, R - 1)]
    double *part_swap_att;  // [n_parts * max(1, R - 1)]
    double part_cold_acc[BM_MCMC_MAX_THREADS];
    double part_cold_u[BM_MCMC_MAX_THREADS];
    uint32_t part_nf[BM_MCMC_MAX_THREADS];
    int err;
} pt_range_job;

static void pt_range_worker(void *ctx, uint32_t part)
{
    pt_range_job *j = (pt_range_job *)ctx;
    const uint32_t span = j->e_end - j->e_start;
    const uint32_t e0 =
        j->e_start + (uint32_t)(((uint64_t)span * part) / j->n_parts);
    const uint32_t e1 =
        j->e_start + (uint32_t)(((uint64_t)span * (part + 1u)) / j->n_parts);
    const uint32_t R = j->p->n_replicas;
    const uint32_t D = j->m->dim;
    const uint32_t total_steps = j->p->n_warmup + j->p->n_steps;
    const uint32_t swap_int =
        j->p->swap_interval == 0u ? 1u : j->p->swap_interval;
    const uint32_t k0 = (uint32_t)j->p->seed;
    const uint32_t k1 = (uint32_t)(j->p->seed >> 32);

    const size_t rd = (size_t)R * D;
    float *ws = (float *)malloc((2u * rd + 3u * (size_t)D + 2u * (size_t)R) *
                                sizeof(float));
    uint32_t *slot_of_temp = (uint32_t *)malloc(2u * (size_t)R * sizeof(uint32_t));
    if (ws == NULL || slot_of_temp == NULL) {
        free(ws);
        free(slot_of_temp);
        __atomic_store_n(&j->err, (int)BM_ERR_MEMORY, __ATOMIC_RELEASE);
        return;
    }
    float *q_slots = ws;
    float *g_slots = q_slots + rd;
    float *q_prop = g_slots + rd;
    float *g_prop = q_prop + D;
    float *z_vec = g_prop + D;
    float *u_slots = z_vec + D;
    float *rep_acc = u_slots + R;
    uint32_t *temp_of_slot = slot_of_temp + R;

    const uint32_t n_pairs = R > 1u ? (R - 1u) : 1u;
    double *sw_acc = j->part_swap_acc + (size_t)part * n_pairs;
    double *sw_att = j->part_swap_att + (size_t)part * n_pairs;
    for (uint32_t r = 0u; r < n_pairs; r++) {
        sw_acc[r] = 0.0;
        sw_att[r] = 0.0;
    }

    double cold_acc_sum = 0.0;
    double cold_u_sum = 0.0;
    uint32_t any_nf = 0u;
    const uint32_t n_blocks = (D + 3u) / 4u;

    for (uint32_t e = e0; e < e1; e++) {
        const size_t base_q = (size_t)e * rd;
        memcpy(q_slots, j->q_init + base_q, rd * sizeof(float));
        for (uint32_t r = 0u; r < R; r++) {
            slot_of_temp[r] = r;
            temp_of_slot[r] = r;
            u_slots[r] = eval_potential_single(j->m, j->d,
                                               q_slots + (size_t)r * D,
                                               g_slots + (size_t)r * D);
            rep_acc[r] = 0.0f;
        }

        uint32_t swap_cycle = 0u;
        for (uint32_t t = 0u; t < total_steps; t++) {
            const int post_warm = (t >= j->p->n_warmup);
            // MALA transition for every temperature r in [0, R).
            for (uint32_t r = 0u; r < R; r++) {
                const uint32_t sl = slot_of_temp[r];
                const uint32_t cid = e * R + r;
                const float beta = j->betas[r];
                const float eps = j->steps[r];
                const float eps2 = eps * eps;
                const float drift_c = -0.5f * eps2 * beta;
                const float inv_2eps2 = 0.5f / eps2;

                float *qc = q_slots + (size_t)sl * D;
                float *gc = g_slots + (size_t)sl * D;
                const float uc = u_slots[sl];

                float z2 = 0.0f;
                for (uint32_t b = 0u; b < n_blocks; b++) {
                    uint32_t pr[4];
                    float z4[4];
                    philox4x32_10(cid, t, 0u, b, k0, k1, pr);
                    box_muller_4(pr, z4);
                    const uint32_t d0 = b * 4u;
                    for (uint32_t w = 0u; w < 4u && d0 + w < D; w++) {
                        const uint32_t d = d0 + w;
                        const float zv = z4[w];
                        z_vec[d] = zv;
                        z2 = fmaf(zv, zv, z2);
                        q_prop[d] =
                            fmaf(eps, zv, fmaf(drift_c, gc[d], qc[d]));
                    }
                }
                const float up =
                    eval_potential_single(j->m, j->d, q_prop, g_prop);
                float rev_d2 = 0.0f;
                const float half_eps2_b = 0.5f * eps2 * beta;
                for (uint32_t d = 0u; d < D; d++) {
                    const float diff =
                        fmaf(half_eps2_b, gc[d] + g_prop[d], -eps * z_vec[d]);
                    rev_d2 = fmaf(diff, diff, rev_d2);
                }
                const float log_alpha =
                    beta * (uc - up) + 0.5f * z2 - rev_d2 * inv_2eps2;
                float acc_p = 0.0f;
                int accept = 0;
                if (isfinite(up) && isfinite(log_alpha)) {
                    acc_p = log_alpha >= 0.0f ? 1.0f : mcmc_expf(log_alpha);
                    uint32_t ur[4];
                    philox4x32_10(cid, t, 1u, 0u, k0, k1, ur);
                    const float u_mh = u32_to_u01_open(ur[0]);
                    if (log_alpha >= 0.0f || mcmc_logf(u_mh) < log_alpha) {
                        accept = 1;
                    }
                } else {
                    any_nf = 1u;
                }
                if (accept) {
                    memcpy(qc, q_prop, (size_t)D * sizeof(float));
                    memcpy(gc, g_prop, (size_t)D * sizeof(float));
                    u_slots[sl] = up;
                }
                if (post_warm) {
                    rep_acc[r] += acc_p;
                }
            }

            // Alternating even/odd adjacent replica-exchange swap.
            if (R >= 2u && ((t + 1u) % swap_int) == 0u) {
                const uint32_t par = swap_cycle & 1u;
                swap_cycle++;
                for (uint32_t r = par; r + 1u < R; r += 2u) {
                    const uint32_t s0 = slot_of_temp[r];
                    const uint32_t s1 = slot_of_temp[r + 1u];
                    const float log_as =
                        (j->betas[r] - j->betas[r + 1u]) *
                        (u_slots[s0] - u_slots[s1]);
                    int do_swap = 0;
                    if (isfinite(log_as)) {
                        uint32_t sr[4];
                        philox4x32_10(e * R + r, t, 3u, 0u, k0, k1, sr);
                        const float u_sw = u32_to_u01_open(sr[0]);
                        if (log_as >= 0.0f || mcmc_logf(u_sw) < log_as) {
                            do_swap = 1;
                        }
                    }
                    if (do_swap) {
                        slot_of_temp[r] = s1;
                        slot_of_temp[r + 1u] = s0;
                        temp_of_slot[s1] = r;
                        temp_of_slot[s0] = r + 1u;
                    }
                    if (post_warm) {
                        sw_att[r] += 1.0;
                        if (do_swap) {
                            sw_acc[r] += 1.0;
                        }
                    }
                }
            }

            if (post_warm) {
                const uint32_t di = t - j->p->n_warmup;
                const uint32_t sl0 = slot_of_temp[0];
                if (j->cold_draws_out != NULL) {
                    memcpy(j->cold_draws_out +
                               ((size_t)e * j->p->n_steps + di) * D,
                           q_slots + (size_t)sl0 * D,
                           (size_t)D * sizeof(float));
                }
                if (di + 1u == j->p->n_steps) {
                    cold_u_sum += (double)u_slots[sl0];
                }
            }
        }

        const float inv_s = 1.0f / (float)j->p->n_steps;
        for (uint32_t r = 0u; r < R; r++) {
            const uint32_t sl = slot_of_temp[r];
            memcpy(j->q_final + base_q + (size_t)r * D,
                   q_slots + (size_t)sl * D, (size_t)D * sizeof(float));
            const float ma = rep_acc[r] * inv_s;
            if (j->accept_out != NULL) {
                j->accept_out[(size_t)e * R + r] = ma;
            }
            if (r == 0u) {
                cold_acc_sum += (double)ma;
            }
        }
    }

    j->part_cold_acc[part] = cold_acc_sum;
    j->part_cold_u[part] = cold_u_sum;
    j->part_nf[part] = any_nf;
    free(slot_of_temp);
    free(ws);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mcmc_pt_mala_range(const bm_mcmc_model_desc *model,
                          const bm_mcmc_cpu_model *data, const float *betas,
                          const float *steps, const float *q_init,
                          float *q_final, float *cold_draws_out,
                          float *accept_out, const bm_mcmc_pt_mala_params *p,
                          uint32_t e_start, uint32_t e_end, double *swap_acc,
                          double *swap_att, double *cold_acc_out,
                          double *cold_u_out, uint32_t *nf_out)
{
    const uint32_t R = p->n_replicas;
    const uint32_t n_pairs = R > 1u ? (R - 1u) : 1u;
    if (e_start >= e_end) {
        if (swap_acc != NULL && R > 1u) {
            memset(swap_acc, 0, (size_t)(R - 1u) * sizeof(double));
        }
        if (swap_att != NULL && R > 1u) {
            memset(swap_att, 0, (size_t)(R - 1u) * sizeof(double));
        }
        if (cold_acc_out != NULL) *cold_acc_out = 0.0;
        if (cold_u_out != NULL) *cold_u_out = 0.0;
        if (nf_out != NULL) *nf_out = 0u;
        return BM_OK;
    }
    const uint32_t span = e_end - e_start;
    const uint32_t nt = resolve_threads(p->threads, span, 1u);
    double *p_sw_acc =
        (double *)calloc((size_t)nt * n_pairs, sizeof(double));
    double *p_sw_att =
        (double *)calloc((size_t)nt * n_pairs, sizeof(double));
    if (p_sw_acc == NULL || p_sw_att == NULL) {
        free(p_sw_acc);
        free(p_sw_att);
        return BM_ERR_MEMORY;
    }

    pt_range_job job;
    memset(&job, 0, sizeof job);
    job.m = model;
    job.d = data;
    job.betas = betas;
    job.steps = steps;
    job.q_init = q_init;
    job.q_final = q_final;
    job.cold_draws_out = cold_draws_out;
    job.accept_out = accept_out;
    job.p = p;
    job.e_start = e_start;
    job.e_end = e_end;
    job.n_parts = nt;
    job.part_swap_acc = p_sw_acc;
    job.part_swap_att = p_sw_att;

    if (nt <= 1u) {
        pt_range_worker(&job, 0u);
    } else {
        bm_sme_pool_run(pt_range_worker, &job, nt);
    }
    int err = __atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
    if (err != 0) {
        free(p_sw_acc);
        free(p_sw_att);
        return (bm_status)err;
    }

    if (swap_acc != NULL && swap_att != NULL && R > 1u) {
        for (uint32_t r = 0u; r + 1u < R; r++) {
            double a = 0.0, t = 0.0;
            for (uint32_t k = 0u; k < nt; k++) {
                a += p_sw_acc[(size_t)k * n_pairs + r];
                t += p_sw_att[(size_t)k * n_pairs + r];
            }
            swap_acc[r] = a;
            swap_att[r] = t;
        }
    }
    double ca = 0.0, cu = 0.0;
    uint32_t nf = 0u;
    for (uint32_t k = 0u; k < nt; k++) {
        ca += job.part_cold_acc[k];
        cu += job.part_cold_u[k];
        nf |= job.part_nf[k];
    }
    if (cold_acc_out != NULL) *cold_acc_out = ca;
    if (cold_u_out != NULL) *cold_u_out = cu;
    if (nf_out != NULL) *nf_out = nf;
    free(p_sw_acc);
    free(p_sw_att);
    return BM_OK;
}

bm_status bm_cpu_mcmc_pt_mala_f32(
    const bm_mcmc_model_desc *model, const bm_mcmc_cpu_model *data,
    const float *betas, const float *step_sizes, const float *q_init,
    float *q_final, float *cold_draws_out, float *accept_out,
    float *swap_rate_out, const bm_mcmc_pt_mala_params *params,
    bm_mcmc_pt_mala_info *info)
{
    bm_status st = bm_mcmc_model_desc_check(model);
    if (st != BM_OK) return st;
    st = bm_mcmc_pt_mala_params_check(params);
    if (st != BM_OK) return st;
    if (q_init == NULL || q_final == NULL) return BM_ERR_ARG;
    st = check_cpu_model_data(model, data);
    if (st != BM_OK) return st;

    const uint32_t C = params->n_ensembles;
    const uint32_t R = params->n_replicas;
    const uint32_t D = model->dim;
    size_t cr = 0u, crd = 0u, csd = 0u;
    if (mul_overflow_sz((size_t)C, (size_t)R, &cr) ||
        mul_overflow_sz(cr, (size_t)D, &crd) || crd > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    if (cold_draws_out != NULL) {
        size_t cs = 0u;
        if (mul_overflow_sz((size_t)C, (size_t)params->n_steps, &cs) ||
            mul_overflow_sz(cs, (size_t)D, &csd) || csd > MCMC_MAX_ELEMS) {
            return BM_ERR_RANGE;
        }
    }
    const size_t qb = crd * sizeof(float);
    const size_t cb = csd * sizeof(float);
    const size_t ab = cr * sizeof(float);
    const size_t rb = (size_t)R * sizeof(float);
    const size_t swb = R > 1u ? (size_t)(R - 1u) * sizeof(float) : 0u;

    if (ptrs_overlap(q_init, qb, q_final, qb) ||
        ptrs_overlap(betas, rb, q_final, qb) ||
        ptrs_overlap(step_sizes, rb, q_final, qb) ||
        model_overlaps_out(model, data, q_final, qb)) {
        return BM_ERR_ARG;
    }
    if (cold_draws_out != NULL) {
        if (ptrs_overlap(cold_draws_out, cb, q_init, qb) ||
            ptrs_overlap(cold_draws_out, cb, q_final, qb) ||
            ptrs_overlap(cold_draws_out, cb, betas, rb) ||
            ptrs_overlap(cold_draws_out, cb, step_sizes, rb) ||
            model_overlaps_out(model, data, cold_draws_out, cb)) {
            return BM_ERR_ARG;
        }
    }
    if (accept_out != NULL) {
        if (ptrs_overlap(accept_out, ab, q_init, qb) ||
            ptrs_overlap(accept_out, ab, q_final, qb) ||
            ptrs_overlap(accept_out, ab, betas, rb) ||
            ptrs_overlap(accept_out, ab, step_sizes, rb) ||
            (cold_draws_out != NULL &&
             ptrs_overlap(accept_out, ab, cold_draws_out, cb)) ||
            model_overlaps_out(model, data, accept_out, ab)) {
            return BM_ERR_ARG;
        }
    }
    if (swap_rate_out != NULL && swb > 0u) {
        if (ptrs_overlap(swap_rate_out, swb, q_init, qb) ||
            ptrs_overlap(swap_rate_out, swb, q_final, qb) ||
            ptrs_overlap(swap_rate_out, swb, betas, rb) ||
            ptrs_overlap(swap_rate_out, swb, step_sizes, rb) ||
            (cold_draws_out != NULL &&
             ptrs_overlap(swap_rate_out, swb, cold_draws_out, cb)) ||
            (accept_out != NULL &&
             ptrs_overlap(swap_rate_out, swb, accept_out, ab)) ||
            model_overlaps_out(model, data, swap_rate_out, swb)) {
            return BM_ERR_ARG;
        }
    }

    float *ladder = (float *)malloc(2u * (size_t)R * sizeof(float));
    double *sw_acc =
        R > 1u ? (double *)calloc((size_t)(R - 1u), sizeof(double)) : NULL;
    double *sw_att =
        R > 1u ? (double *)calloc((size_t)(R - 1u), sizeof(double)) : NULL;
    if (ladder == NULL || (R > 1u && (sw_acc == NULL || sw_att == NULL))) {
        free(ladder);
        free(sw_acc);
        free(sw_att);
        return BM_ERR_MEMORY;
    }
    float *b_arr = ladder;
    float *s_arr = ladder + R;
    const float mb = params->min_beta == 0.0f ? 0.05f : params->min_beta;
    st = build_pt_ladders(R, params->step_size, mb, betas, step_sizes, b_arr,
                          s_arr);
    if (st != BM_OK) {
        free(ladder);
        free(sw_acc);
        free(sw_att);
        return st;
    }

    double cold_acc = 0.0, cold_u = 0.0;
    uint32_t nf = 0u;
    st = bm_cpu_mcmc_pt_mala_range(model, data, b_arr, s_arr, q_init, q_final,
                                   cold_draws_out, accept_out, params, 0u, C,
                                   sw_acc, sw_att, &cold_acc, &cold_u, &nf);
    if (st == BM_OK) {
        double tot_sa = 0.0, tot_st = 0.0;
        if (R > 1u) {
            for (uint32_t r = 0u; r + 1u < R; r++) {
                const double rate =
                    sw_att[r] > 0.0 ? (sw_acc[r] / sw_att[r]) : 0.0;
                if (swap_rate_out != NULL) {
                    swap_rate_out[r] = (float)rate;
                }
                tot_sa += sw_acc[r];
                tot_st += sw_att[r];
            }
        }
        if (info != NULL) {
            info->cold_accept_prob = cold_acc / (double)C;
            info->mean_swap_rate = tot_st > 0.0 ? (tot_sa / tot_st) : 0.0;
            info->cold_mean_potential = cold_u / (double)C;
            info->status_flag =
                nf != 0u ? BM_MCMC_STATUS_BREAKDOWN : BM_MCMC_STATUS_OK;
            info->gpu_ns = 0.0;
        }
    }
    free(ladder);
    free(sw_acc);
    free(sw_att);
    return st;
}

// ---------------------------------------------------------------------------
// Exact Multi-Chain Convergence Diagnostics: Split-R_hat & Geyer IPS ESS
// (Baremetal 4-Dim NEON Radix-2/4 FFT — Zero vDSP!)
// ---------------------------------------------------------------------------

static void build_fft_tables(uint32_t L, uint32_t *bitrev, float *tw_re,
                             float *tw_im)
{
    uint32_t log2_l = 0u;
    for (uint32_t t = L; t > 1u; t >>= 1u) {
        log2_l++;
    }
    for (uint32_t i = 0u; i < L; i++) {
        uint32_t x = i, rev = 0u;
        for (uint32_t b = 0u; b < log2_l; b++) {
            rev = (rev << 1u) | (x & 1u);
            x >>= 1u;
        }
        bitrev[i] = rev;
    }
    for (uint32_t k = 0u; k < L / 2u; k++) {
        const double ang = -2.0 * MCMC_PI_D * (double)k / (double)L;
        tw_re[k] = (float)cos(ang);
        tw_im[k] = (float)sin(ang);
    }
}

// 4-dim NEON radix-2 DIT FFT over SoA re[L*4], im[L*4].
// inv == 0: forward exp(-i 2pi k n / L); inv == 1: inverse exp(+i 2pi k n / L).
static void fft_neon4(float *re, float *im, uint32_t L, const uint32_t *bitrev,
                      const float *tw_re, const float *tw_im, int inv)
{
    for (uint32_t i = 0u; i < L; i++) {
        const uint32_t r = bitrev[i];
        if (i < r) {
            float32x4_t ar = vld1q_f32(re + (size_t)i * 4u);
            float32x4_t ai = vld1q_f32(im + (size_t)i * 4u);
            float32x4_t br = vld1q_f32(re + (size_t)r * 4u);
            float32x4_t bi = vld1q_f32(im + (size_t)r * 4u);
            vst1q_f32(re + (size_t)i * 4u, br);
            vst1q_f32(im + (size_t)i * 4u, bi);
            vst1q_f32(re + (size_t)r * 4u, ar);
            vst1q_f32(im + (size_t)r * 4u, ai);
        }
    }
    for (uint32_t m = 2u; m <= L; m <<= 1u) {
        const uint32_t half = m >> 1u;
        const uint32_t step = L / m;
        for (uint32_t k = 0u; k < L; k += m) {
            for (uint32_t j = 0u; j < half; j++) {
                const uint32_t ti = j * step;
                const float wr = tw_re[ti];
                const float wi = inv ? -tw_im[ti] : tw_im[ti];
                const float32x4_t vwr = vdupq_n_f32(wr);
                const float32x4_t vwi = vdupq_n_f32(wi);
                const size_t i0 = (size_t)(k + j) * 4u;
                const size_t i1 = (size_t)(k + j + half) * 4u;
                float32x4_t ur = vld1q_f32(re + i0);
                float32x4_t ui = vld1q_f32(im + i0);
                float32x4_t vr = vld1q_f32(re + i1);
                float32x4_t vi = vld1q_f32(im + i1);
                float32x4_t tr = vfmsq_f32(vmulq_f32(vwr, vr), vwi, vi);
                float32x4_t ti_v = vfmaq_f32(vmulq_f32(vwr, vi), vwi, vr);
                vst1q_f32(re + i0, vaddq_f32(ur, tr));
                vst1q_f32(im + i0, vaddq_f32(ui, ti_v));
                vst1q_f32(re + i1, vsubq_f32(ur, tr));
                vst1q_f32(im + i1, vsubq_f32(ui, ti_v));
            }
        }
    }
}

typedef struct diag_range_job {
    const float *draws;
    float *rhat_out;
    float *ess_out;
    float *mean_out;
    float *var_out;
    const uint32_t *bitrev;
    const float *tw_re;
    const float *tw_im;
    uint32_t C;
    uint32_t S;
    uint32_t D;
    uint32_t N;
    uint32_t L;
    uint32_t d_start;
    uint32_t d_end;
    uint32_t n_parts;
    double part_max_rhat[BM_MCMC_MAX_THREADS];
    double part_min_ess[BM_MCMC_MAX_THREADS];
    uint32_t part_nf[BM_MCMC_MAX_THREADS];
    int err;
} diag_range_job;

static void diag_range_worker(void *ctx, uint32_t part)
{
    diag_range_job *j = (diag_range_job *)ctx;
    const uint32_t span = j->d_end - j->d_start;
    const uint32_t d0 =
        j->d_start + (uint32_t)(((uint64_t)span * part) / j->n_parts);
    const uint32_t d1 =
        j->d_start + (uint32_t)(((uint64_t)span * (part + 1u)) / j->n_parts);
    if (d0 >= d1) {
        j->part_max_rhat[part] = 0.0;
        j->part_min_ess[part] = INFINITY;
        j->part_nf[part] = 0u;
        return;
    }

    const uint32_t C = j->C;
    const uint32_t S = j->S;
    const uint32_t D = j->D;
    const uint32_t N = j->N;
    const uint32_t L = j->L;
    const uint32_t M = 2u * C;
    const uint32_t half1_off = S - N;

    // Block up to 32 contiguous dims (128B cache line) per DRAM scan of draws.
    uint32_t tile_w = 32u;
    if ((size_t)tile_w * (size_t)L * sizeof(double) > (2u * 1024u * 1024u)) {
        size_t lim = (2u * 1024u * 1024u) / ((size_t)L * sizeof(double));
        tile_w = (uint32_t)((lim / 4u) * 4u);
        if (tile_w < 4u) tile_w = 4u;
    }
    if (tile_w > d1 - d0) {
        tile_w = ((d1 - d0) + 3u) & ~3u;
        if (tile_w > 32u) tile_w = 32u;
    }

    float *re = (float *)malloc((size_t)L * 4u * sizeof(float));
    float *im = (float *)malloc((size_t)L * 4u * sizeof(float));
    float *ctile0 = (float *)malloc((size_t)N * tile_w * sizeof(float));
    float *ctile1 = (float *)malloc((size_t)N * tile_w * sizeof(float));
    double *qsum = (double *)malloc((size_t)L * tile_w * sizeof(double));
    double *c_means = (double *)malloc((size_t)M * tile_w * sizeof(double));
    double *c_vars = (double *)malloc((size_t)M * tile_w * sizeof(double));
    if (re == NULL || im == NULL || ctile0 == NULL || ctile1 == NULL ||
        qsum == NULL || c_means == NULL || c_vars == NULL) {
        free(re);
        free(im);
        free(ctile0);
        free(ctile1);
        free(qsum);
        free(c_means);
        free(c_vars);
        __atomic_store_n(&j->err, (int)BM_ERR_MEMORY, __ATOMIC_RELEASE);
        return;
    }

    double local_max_rhat = 0.0;
    double local_min_ess = INFINITY;
    uint32_t local_nf = 0u;

    for (uint32_t dblk = d0; dblk < d1; dblk += tile_w) {
        const uint32_t cur_w =
            (d1 - dblk >= tile_w) ? tile_w : (d1 - dblk);
        const uint32_t n_grps = (cur_w + 3u) / 4u;
        uint32_t nf_dim[32];
        memset(nf_dim, 0, sizeof nf_dim);
        memset(qsum, 0, (size_t)L * (size_t)n_grps * 4u * sizeof(double));

        for (uint32_t c = 0u; c < C; c++) {
            const float *chain_base = j->draws + (size_t)c * S * D;
            double sum0[32], sum1[32];
            memset(sum0, 0, cur_w * sizeof(double));
            memset(sum1, 0, cur_w * sizeof(double));

            // Single cache-line-coalesced DRAM pass over draws[c, 0..S-1, dblk..+cur_w].
            for (uint32_t n = 0u; n < N; n++) {
                const float *p0 = chain_base + (size_t)n * D + dblk;
                const float *p1 =
                    chain_base + (size_t)(half1_off + n) * D + dblk;
                float *t0 = ctile0 + (size_t)n * cur_w;
                float *t1 = ctile1 + (size_t)n * cur_w;
                for (uint32_t u = 0u; u < cur_w; u++) {
                    const float v0 = p0[u];
                    const float v1 = p1[u];
                    t0[u] = v0;
                    t1[u] = v1;
                    if (!isfinite(v0) || !isfinite(v1)) {
                        nf_dim[u] = 1u;
                    }
                    sum0[u] += (double)v0;
                    sum1[u] += (double)v1;
                }
            }

            for (uint32_t g = 0u; g < n_grps; g++) {
                const uint32_t g0 = g * 4u;
                const uint32_t w = (cur_w - g0 >= 4u) ? 4u : (cur_w - g0);
                double *cm_g = c_means + (size_t)g * M * 4u;
                double *cv_g = c_vars + (size_t)g * M * 4u;
                double *qs_g = qsum + (size_t)g * L * 4u;
                double m0[4], m1[4];
                double ss0[4] = {0.0, 0.0, 0.0, 0.0};
                double ss1[4] = {0.0, 0.0, 0.0, 0.0};
                for (uint32_t u = 0u; u < w; u++) {
                    m0[u] = sum0[g0 + u] / (double)N;
                    m1[u] = sum1[g0 + u] / (double)N;
                    cm_g[(size_t)(2u * c) * 4u + u] = m0[u];
                    cm_g[(size_t)(2u * c + 1u) * 4u + u] = m1[u];
                }
                for (uint32_t n = 0u; n < N; n++) {
                    const float *t0 = ctile0 + (size_t)n * cur_w + g0;
                    const float *t1 = ctile1 + (size_t)n * cur_w + g0;
                    float *rptr = re + (size_t)n * 4u;
                    float *iptr = im + (size_t)n * 4u;
                    for (uint32_t u = 0u; u < w; u++) {
                        const double d_a = (double)t0[u] - m0[u];
                        const double d_b = (double)t1[u] - m1[u];
                        ss0[u] += d_a * d_a;
                        ss1[u] += d_b * d_b;
                        rptr[u] = (float)d_a;
                        iptr[u] = (float)d_b;
                    }
                    for (uint32_t u = w; u < 4u; u++) {
                        rptr[u] = 0.0f;
                        iptr[u] = 0.0f;
                    }
                }
                for (uint32_t u = 0u; u < w; u++) {
                    cv_g[(size_t)(2u * c) * 4u + u] = ss0[u] / (double)(N - 1u);
                    cv_g[(size_t)(2u * c + 1u) * 4u + u] =
                        ss1[u] / (double)(N - 1u);
                }
                memset(re + (size_t)N * 4u, 0,
                       (size_t)(L - N) * 4u * sizeof(float));
                memset(im + (size_t)N * 4u, 0,
                       (size_t)(L - N) * 4u * sizeof(float));

                // Pack both real halves a[n] + i * b[n] into one complex FFT.
                fft_neon4(re, im, L, j->bitrev, j->tw_re, j->tw_im, 0);

                for (uint32_t k = 0u; k < L; k++) {
                    const float *rk = re + (size_t)k * 4u;
                    const float *ik = im + (size_t)k * 4u;
                    double *qk = qs_g + (size_t)k * 4u;
                    for (uint32_t u = 0u; u < w; u++) {
                        const double rv = (double)rk[u];
                        const double iv = (double)ik[u];
                        qk[u] += rv * rv + iv * iv;
                    }
                }
            }
        }

        const double inv_l_m_nm1 =
            1.0 / ((double)L * (double)M * (double)(N - 1u));
        for (uint32_t g = 0u; g < n_grps; g++) {
            const uint32_t g0 = g * 4u;
            const uint32_t db = dblk + g0;
            const uint32_t w = (cur_w - g0 >= 4u) ? 4u : (cur_w - g0);
            const double *cm_g = c_means + (size_t)g * M * 4u;
            const double *cv_g = c_vars + (size_t)g * M * 4u;
            const double *qs_g = qsum + (size_t)g * L * 4u;

            // Exact two-real power spectrum recovery:
            // |A[k]|^2 + |B[k]|^2 = 0.5 * (|W[k]|^2 + |W[(L - k) % L]|^2).
            for (uint32_t k = 0u; k < L; k++) {
                const uint32_t km = (L - k) & (L - 1u);
                const double *q0 = qs_g + (size_t)k * 4u;
                const double *q1 = qs_g + (size_t)km * 4u;
                float *rk = re + (size_t)k * 4u;
                float *ik = im + (size_t)k * 4u;
                for (uint32_t u = 0u; u < w; u++) {
                    rk[u] = (float)(0.5 * (q0[u] + q1[u]));
                    ik[u] = 0.0f;
                }
                for (uint32_t u = w; u < 4u; u++) {
                    rk[u] = 0.0f;
                    ik[u] = 0.0f;
                }
            }

            // One inverse FFT recovers summed autocovariance across all 2C halves.
            fft_neon4(re, im, L, j->bitrev, j->tw_re, j->tw_im, 1);

            for (uint32_t u = 0u; u < w; u++) {
                const uint32_t d = db + u;
                if (nf_dim[g0 + u] != 0u) {
                    local_nf++;
                    j->rhat_out[d] = NAN;
                    j->ess_out[d] = NAN;
                    if (j->mean_out != NULL) j->mean_out[d] = NAN;
                    if (j->var_out != NULL) j->var_out[d] = NAN;
                    continue;
                }
                double grand_mean = 0.0;
                double W = 0.0;
                for (uint32_t m_idx = 0u; m_idx < M; m_idx++) {
                    grand_mean += cm_g[(size_t)m_idx * 4u + u];
                    W += cv_g[(size_t)m_idx * 4u + u];
                }
                grand_mean /= (double)M;
                W /= (double)M;

                double b_ss = 0.0;
                for (uint32_t m_idx = 0u; m_idx < M; m_idx++) {
                    const double dm = cm_g[(size_t)m_idx * 4u + u] - grand_mean;
                    b_ss += dm * dm;
                }
                const double B = ((double)N / (double)(M - 1u)) * b_ss;
                const double var_plus =
                    ((double)(N - 1u) / (double)N) * W + B / (double)N;

                if (j->mean_out != NULL) j->mean_out[d] = (float)grand_mean;
                if (j->var_out != NULL) j->var_out[d] = (float)var_plus;

                double rhat = 1.0;
                double ess = 0.0;
                if (W > 0.0 && var_plus > 0.0) {
                    rhat = sqrt(var_plus / W);
                    const uint32_t max_pairs = N / 2u;
                    double sum_p = 0.0;
                    uint32_t accepted_pairs = 0u;
                    double rho1 = 0.0;
                    for (uint32_t k = 0u; k < max_pairs; k++) {
                        const uint32_t l0 = 2u * k;
                        const uint32_t l1 = 2u * k + 1u;
                        const double ac0 =
                            l0 == 0u ? W
                                     : ((double)re[(size_t)l0 * 4u + u] *
                                        inv_l_m_nm1);
                        const double ac1 =
                            (double)re[(size_t)l1 * 4u + u] * inv_l_m_nm1;
                        const double r0 = 1.0 - (W - ac0) / var_plus;
                        const double r1 = 1.0 - (W - ac1) / var_plus;
                        if (k == 0u) {
                            rho1 = r1;
                        }
                        const double pk = r0 + r1;
                        if (pk <= 0.0) {
                            break;
                        }
                        sum_p += pk;
                        accepted_pairs++;
                    }
                    double tau = accepted_pairs > 0u ? (-1.0 + 2.0 * sum_p)
                                                     : (1.0 + 2.0 * rho1);
                    if (tau < 1e-6) {
                        tau = 1e-6;
                    }
                    ess = ((double)M * (double)N) / tau;
                } else if (W == 0.0 && B > 0.0) {
                    rhat = INFINITY;
                    ess = 0.0;
                }

                j->rhat_out[d] = (float)rhat;
                j->ess_out[d] = (float)ess;
                if (!isfinite(rhat) || !isfinite(ess)) {
                    local_nf++;
                } else {
                    if (rhat > local_max_rhat) {
                        local_max_rhat = rhat;
                    }
                    if (ess < local_min_ess) {
                        local_min_ess = ess;
                    }
                }
            }
        }
    }

    j->part_max_rhat[part] = local_max_rhat;
    j->part_min_ess[part] = local_min_ess;
    j->part_nf[part] = local_nf;

    free(re);
    free(im);
    free(ctile0);
    free(ctile1);
    free(qsum);
    free(c_means);
    free(c_vars);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mcmc_diagnostics_range(const float *draws, float *rhat_out,
                              float *ess_out, float *mean_out, float *var_out,
                              const bm_mcmc_diag_params *params,
                              uint32_t d_start, uint32_t d_end,
                              double *max_rhat_out, double *min_ess_out,
                              uint32_t *nf_out)
{
    if (d_start >= d_end) {
        if (max_rhat_out != NULL) *max_rhat_out = 0.0;
        if (min_ess_out != NULL) *min_ess_out = INFINITY;
        if (nf_out != NULL) *nf_out = 0u;
        return BM_OK;
    }
    const uint32_t N = params->n_draws / 2u;
    const uint32_t L = next_pow2_u32(2u * N);
    uint32_t *bitrev = (uint32_t *)malloc((size_t)L * sizeof(uint32_t));
    float *tw_re = (float *)malloc((size_t)(L / 2u) * sizeof(float));
    float *tw_im = (float *)malloc((size_t)(L / 2u) * sizeof(float));
    if (bitrev == NULL || tw_re == NULL || tw_im == NULL) {
        free(bitrev);
        free(tw_re);
        free(tw_im);
        return BM_ERR_MEMORY;
    }
    build_fft_tables(L, bitrev, tw_re, tw_im);

    const uint32_t span = d_end - d_start;
    const uint32_t nt = resolve_threads(params->threads, span, 1u);
    diag_range_job job;
    memset(&job, 0, sizeof job);
    job.draws = draws;
    job.rhat_out = rhat_out;
    job.ess_out = ess_out;
    job.mean_out = mean_out;
    job.var_out = var_out;
    job.bitrev = bitrev;
    job.tw_re = tw_re;
    job.tw_im = tw_im;
    job.C = params->n_chains;
    job.S = params->n_draws;
    job.D = params->dim;
    job.N = N;
    job.L = L;
    job.d_start = d_start;
    job.d_end = d_end;
    job.n_parts = nt;

    if (nt <= 1u) {
        diag_range_worker(&job, 0u);
    } else {
        bm_sme_pool_run(diag_range_worker, &job, nt);
    }

    int err = __atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
    free(bitrev);
    free(tw_re);
    free(tw_im);
    if (err != 0) {
        return (bm_status)err;
    }

    double mr = 0.0;
    double me = INFINITY;
    uint32_t nf = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        if (job.part_max_rhat[t] > mr) mr = job.part_max_rhat[t];
        if (job.part_min_ess[t] < me) me = job.part_min_ess[t];
        nf += job.part_nf[t];
    }
    if (max_rhat_out != NULL) *max_rhat_out = mr;
    if (min_ess_out != NULL) *min_ess_out = me;
    if (nf_out != NULL) *nf_out = nf;
    return BM_OK;
}

bm_status bm_cpu_mcmc_diagnostics_f32(const float *draws, float *rhat_out,
                                      float *ess_out, float *mean_out,
                                      float *var_out,
                                      const bm_mcmc_diag_params *params,
                                      bm_mcmc_diag_info *info)
{
    bm_status st = bm_mcmc_diag_params_check(params);
    if (st != BM_OK) return st;
    if (draws == NULL || rhat_out == NULL || ess_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t draws_bytes = (size_t)params->n_chains *
                               (size_t)params->n_draws * (size_t)params->dim *
                               sizeof(float);
    const size_t db = (size_t)params->dim * sizeof(float);

    const void *outs[4] = {rhat_out, ess_out, mean_out, var_out};
    for (int i = 0; i < 4; i++) {
        if (outs[i] == NULL) continue;
        if (ptrs_overlap(draws, draws_bytes, outs[i], db)) {
            return BM_ERR_ARG;
        }
        for (int k = i + 1; k < 4; k++) {
            if (outs[k] != NULL && ptrs_overlap(outs[i], db, outs[k], db)) {
                return BM_ERR_ARG;
            }
        }
    }

    double mr = 0.0, me = INFINITY;
    uint32_t nf = 0u;
    st = bm_cpu_mcmc_diagnostics_range(draws, rhat_out, ess_out, mean_out,
                                       var_out, params, 0u, params->dim, &mr,
                                       &me, &nf);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        info->max_rhat = mr;
        info->min_ess = isfinite(me) ? me : 0.0;
        info->n_nonfinite = nf;
        info->status_flag =
            nf != 0u ? BM_MCMC_STATUS_BREAKDOWN
                     : (mr > 0.0 && mr <= 1.05 ? BM_MCMC_STATUS_CONVERGED
                                               : BM_MCMC_STATUS_OK);
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}
