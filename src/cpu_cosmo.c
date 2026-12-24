// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/cosmo.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Cosmology & Astrophysics engine.
// Zero SVE outside streaming mode; zero Apple compute frameworks.

#define BM_COSMO_HIDDEN __attribute__((visibility("hidden")))
#define CS_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define CS_ST_NONFINITE 1u
#define CS_ST_RANGE 2u
#define CS_ST_MEMORY 4u
#define CS_PI 3.14159265358979323846264338327950288
#define CS_TWO_PI 6.28318530717958647692528676655900577
#define CS_INV_PI 0.31830988618379067153776752674502872
#define CS_DH100 2997.92458

// ---------------------------------------------------------------------------
// Performance-Core Detection, Pool Wrapper & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_cs_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_cs_pcores = 1u;

static void detect_cs_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_COSMO_MAX_THREADS) cores = BM_COSMO_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_cs_pcores = cores;
}

BM_COSMO_HIDDEN uint32_t bm_cosmo_pcores(void)
{
    pthread_once(&g_cs_pcores_once, detect_cs_pcores);
    return g_cs_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_cosmo_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct cs_pool_wrap {
    void (*fn)(void *, uint32_t, uint32_t);
    void *ctx;
    uint32_t parts;
} cs_pool_wrap;

static void cs_pool_tramp(void *raw, uint32_t idx)
{
    cs_pool_wrap *w = (cs_pool_wrap *)raw;
    w->fn(w->ctx, idx, w->parts);
}

static void cs_pool_run(void (*fn)(void *, uint32_t, uint32_t), void *ctx,
                        uint32_t parts)
{
    if (parts <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    cs_pool_wrap w = {fn, ctx, parts};
    bm_sme_pool_run(cs_pool_tramp, &w, parts);
}

#define CS_TLS_SLOTS 16u

typedef struct cs_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} cs_tls_slot;

typedef struct cs_tls_pool {
    cs_tls_slot slots[CS_TLS_SLOTS];
} cs_tls_pool;

static pthread_once_t g_cs_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_cs_tls_key;

static void cs_tls_destroy(void *p)
{
    cs_tls_pool *tp = (cs_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < CS_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void cs_tls_key_init(void)
{
    pthread_key_create(&g_cs_tls_key, cs_tls_destroy);
}

static void *cs_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_cs_tls_once, cs_tls_key_init);
        cs_tls_pool *tp = (cs_tls_pool *)pthread_getspecific(g_cs_tls_key);
        if (tp == NULL) {
            tp = (cs_tls_pool *)calloc(1u, sizeof(cs_tls_pool));
            if (tp != NULL) pthread_setspecific(g_cs_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < CS_TLS_SLOTS; i++) {
                if (!tp->slots[i].in_use) {
                    if (tp->slots[i].cap < bytes) {
                        void *np = realloc(tp->slots[i].ptr, bytes);
                        if (np == NULL) return NULL;
                        tp->slots[i].ptr = np;
                        tp->slots[i].cap = bytes;
                    }
                    tp->slots[i].in_use = 1;
                    *slot_out = (int)i;
                    return tp->slots[i].ptr;
                }
            }
        }
    }
    return malloc(bytes);
}

static void cs_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < CS_TLS_SLOTS) {
        cs_tls_pool *tp = (cs_tls_pool *)pthread_getspecific(g_cs_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Subnormal/Overflow Guards & Scaled SSQ Helpers
// ---------------------------------------------------------------------------

typedef struct cs_ptr_range {
    const void *ptr;
    size_t len;
} cs_ptr_range;

static inline int ptr_ranges_overlap(cs_ptr_range a, cs_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const cs_ptr_range *outs, size_t n_outs,
                              const cs_ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline bm_status flags_to_status(uint32_t fl)
{
    if ((fl & CS_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & CS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & CS_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int check_pos_f32(float v)
{
    if (!isfinite(v) || !(v >= FLT_MIN)) return 0;
    float inv = 1.0f / v;
    return isfinite(inv) && inv > 0.0f;
}

static inline int check_prod_pos_f32(float a, float b)
{
    if (!isfinite(a) || !isfinite(b)) return 0;
    float p = a * b;
    if (!isfinite(p) || !(p >= FLT_MIN)) return 0;
    float inv = 1.0f / p;
    return isfinite(inv) && inv > 0.0f;
}

static inline int scan_finite_f32(const float *a, size_t n)
{
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v = vld1q_f32(a + i);
        float32x4_t d = vsubq_f32(v, v);
        uint32x4_t ok = vceqq_f32(d, vdupq_n_f32(0.0f));
        if (vminvq_u32(ok) == 0u) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static inline void ssq_add_d(double *sc, double *ss, double x)
{
    double ax = fabs(x);
    if (ax == 0.0) return;
    if (!isfinite(ax)) {
        *sc = ax;
        *ss = 1.0;
        return;
    }
    if (!isfinite(*sc)) return;
    if (*sc == 0.0) {
        *sc = ax;
        *ss = 1.0;
    } else if (ax > *sc) {
        double r = *sc / ax;
        *ss = 1.0 + (*ss) * (r * r);
        *sc = ax;
    } else {
        double r = ax / (*sc);
        *ss += r * r;
    }
}

static inline void ssq_merge_d(double *sc, double *ss, double b_sc, double b_ss)
{
    if (b_sc == 0.0) return;
    if (!isfinite(b_sc) || !isfinite(b_ss)) {
        *sc = b_sc;
        *ss = b_ss;
        return;
    }
    if (!isfinite(*sc)) return;
    if (*sc == 0.0) {
        *sc = b_sc;
        *ss = b_ss;
    } else if (b_sc > *sc) {
        double r = *sc / b_sc;
        *ss = b_ss + (*ss) * (r * r);
        *sc = b_sc;
    } else {
        double r = b_sc / (*sc);
        *ss += b_ss * (r * r);
    }
}

static inline double safe_hypot_d(double a, double b)
{
    double aa = fabs(a), ab = fabs(b);
    double mx = aa > ab ? aa : ab;
    if (mx == 0.0) return 0.0;
    double ra = a / mx, rb = b / mx;
    return mx * sqrt(ra * ra + rb * rb);
}

// Fast 4-wide NEON expf (for |x| <= 88.0f; caller pre-checks finiteness)
static inline float32x4_t neon_exp_f32x4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-87.3f);
    const float32x4_t hi = vdupq_n_f32(88.7f);
    x = vminq_f32(vmaxq_f32(x, lo), hi);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t n = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, ln2_hi), n, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(ni, 23));
    return vmulq_f32(p, pow2n);
}

// Fast 4-wide NEON sincosf for |x| <= 1e5f (Cody-Waite reduction)
static inline void neon_sincos_f32x4(float32x4_t x, float32x4_t *sout,
                                     float32x4_t *cout)
{
    const float32x4_t inv_pio2 = vdupq_n_f32(0.636619772367581343f);
    const float32x4_t dp1 = vdupq_n_f32(1.57079637050628662109375f);
    const float32x4_t dp2 = vdupq_n_f32(-4.37113900018624283e-8f);
    float32x4_t fn = vrndnq_f32(vmulq_f32(x, inv_pio2));
    int32x4_t q = vcvtq_s32_f32(fn);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, fn, dp1), fn, dp2);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t ps = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f),
                               vdupq_n_f32(-1.9515295891e-4f), r2);
    ps = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), ps, r2);
    float32x4_t sr = vfmaq_f32(r, vmulq_f32(r, r2), ps);
    float32x4_t pc = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f),
                               vdupq_n_f32(2.443315711809948e-5f), r2);
    pc = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), pc, r2);
    float32x4_t cr = vfmaq_f32(vfmsq_f32(vdupq_n_f32(1.0f), vdupq_n_f32(0.5f), r2),
                               vmulq_f32(r2, r2), pc);
    uint32x4_t q1 = vtstq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(1u));
    uint32x4_t q2 = vtstq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(2u));
    uint32x4_t c_neg = veorq_u32(q1, q2);
    float32x4_t s = vbslq_f32(q1, cr, sr);
    float32x4_t c = vbslq_f32(q1, sr, cr);
    uint32x4_t sign_bit = vdupq_n_u32(0x80000000u);
    s = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(s), vandq_u32(q2, sign_bit)));
    c = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(c), vandq_u32(c_neg, sign_bit)));
    *sout = s;
    *cout = c;
}

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_cosmo_flrw_params bm_cosmo_flrw_params_default(uint32_t n_models,
                                                  uint32_t n_z)
{
    bm_cosmo_flrw_params p;
    memset(&p, 0, sizeof p);
    p.n_models = n_models;
    p.n_z = n_z;
    return p;
}

bm_cosmo_transit_params bm_cosmo_transit_params_default(uint32_t n_models,
                                                        uint32_t n_times)
{
    bm_cosmo_transit_params p;
    memset(&p, 0, sizeof p);
    p.n_models = n_models;
    p.n_times = n_times;
    return p;
}

bm_cosmo_pm3d_params bm_cosmo_pm3d_params_default(uint32_t grid_n,
                                                  uint32_t n_particles,
                                                  uint32_t n_steps,
                                                  float box_size, float a_start,
                                                  float a_end)
{
    bm_cosmo_pm3d_params p;
    memset(&p, 0, sizeof p);
    p.grid_n = grid_n;
    p.n_particles = n_particles;
    p.n_steps = n_steps;
    p.fd_order = 4u;
    p.box_size = box_size;
    p.a_start = a_start;
    p.a_end = a_end;
    p.omega_m = 0.31f;
    p.omega_de = 0.69f;
    p.h0 = 1.0f;
    return p;
}

bm_cosmo_lensing_params bm_cosmo_lensing_params_default(uint32_t n_pixels,
                                                        uint32_t n_lenses)
{
    bm_cosmo_lensing_params p;
    memset(&p, 0, sizeof p);
    p.n_pixels = n_pixels;
    p.n_lenses = n_lenses;
    p.eps_reg = 1e-12f;
    p.crit_thresh = 0.05f;
    return p;
}

bm_cosmo_pk_cl_params bm_cosmo_pk_cl_params_default(uint32_t n_models,
                                                    uint32_t n_k,
                                                    uint32_t n_ell,
                                                    uint32_t n_bins,
                                                    uint32_t n_z_limber,
                                                    uint32_t n_r)
{
    bm_cosmo_pk_cl_params p;
    memset(&p, 0, sizeof p);
    p.n_models = n_models;
    p.n_k = n_k;
    p.n_ell = n_ell;
    p.n_bins = n_bins;
    p.n_z_limber = n_z_limber;
    p.n_r = n_r;
    p.r8_mpc_h = 8.0f;
    p.damping_alpha = 0.0f;
    return p;
}

bm_cosmo_stellar_params bm_cosmo_stellar_params_default(uint32_t n_models,
                                                        uint32_t n_steps,
                                                        uint32_t n_mu)
{
    bm_cosmo_stellar_params p;
    memset(&p, 0, sizeof p);
    p.n_models = n_models;
    p.n_steps = n_steps;
    p.n_mu = n_mu;
    p.n_tau = 32u;
    p.tau_max = 20.0f;
    return p;
}

bm_status bm_cosmo_flrw_params_check(const bm_cosmo_flrw_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_COSMO_MAX_THREADS) return BM_ERR_ARG;
    if (p->n_models == 0u || p->n_z == 0u || p->n_z > BM_COSMO_MAX_FLRW_Z) {
        return BM_ERR_RANGE;
    }
    uint64_t dist_bytes =
        (uint64_t)p->n_models * (uint64_t)p->n_z * 8ull * sizeof(float);
    if (dist_bytes > (uint64_t)UINT32_MAX || dist_bytes > CS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cosmo_transit_params_check(const bm_cosmo_transit_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_COSMO_MAX_THREADS) return BM_ERR_ARG;
    if (p->n_models == 0u || p->n_times == 0u ||
        p->n_times > BM_COSMO_MAX_TRANSIT_TIMES) {
        return BM_ERR_RANGE;
    }
    uint64_t flux_bytes =
        (uint64_t)p->n_models * (uint64_t)p->n_times * sizeof(float);
    if (flux_bytes > (uint64_t)UINT32_MAX || flux_bytes > CS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cosmo_pm3d_params_check(const bm_cosmo_pm3d_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->box_size) || !isfinite(p->a_start) ||
        !isfinite(p->a_end) || !isfinite(p->omega_m) ||
        !isfinite(p->omega_de) || !isfinite(p->h0)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_COSMO_MAX_THREADS ||
        (p->fd_order != 2u && p->fd_order != 4u)) {
        return BM_ERR_ARG;
    }
    if (p->grid_n < BM_COSMO_MIN_PM3D_N || p->grid_n > BM_COSMO_MAX_PM3D_N ||
        (p->grid_n & (p->grid_n - 1u)) != 0u || p->n_particles == 0u ||
        p->n_steps == 0u || p->n_steps > BM_COSMO_MAX_PM3D_STEPS) {
        return BM_ERR_RANGE;
    }
    if (!check_pos_f32(p->box_size) || !check_pos_f32(p->a_start) ||
        !check_pos_f32(p->a_end) || !(p->a_end > p->a_start) ||
        !check_pos_f32(p->omega_m) || p->omega_de < 0.0f ||
        !check_pos_f32(p->h0)) {
        return BM_ERR_RANGE;
    }
    float dx = p->box_size / (float)p->grid_n;
    if (!check_pos_f32(dx) || !check_prod_pos_f32(dx, dx) ||
        !check_prod_pos_f32(dx * dx, dx)) {
        return BM_ERR_RANGE;
    }
    float h0_sq = p->h0 * p->h0;
    if (!check_pos_f32(h0_sq) || !check_prod_pos_f32(p->omega_m, h0_sq)) {
        return BM_ERR_RANGE;
    }
    // Check E^2(a) > 0 on [a_start, a_end]
    double ok = 1.0 - (double)p->omega_m - (double)p->omega_de;
    double a_chk[3] = {(double)p->a_start,
                       0.5 * ((double)p->a_start + (double)p->a_end),
                       (double)p->a_end};
    for (int i = 0; i < 3; i++) {
        double a = a_chk[i];
        double e2 = ((double)p->omega_m / (a * a * a)) + (ok / (a * a)) +
                    (double)p->omega_de;
        if (!isfinite(e2) || !(e2 > 1e-30)) return BM_ERR_RANGE;
    }
    uint64_t p_bytes = (uint64_t)p->n_particles * 4ull * sizeof(float);
    uint64_t g_bytes =
        (uint64_t)p->grid_n * p->grid_n * p->grid_n * sizeof(float);
    if (p_bytes > (uint64_t)UINT32_MAX || g_bytes > (uint64_t)UINT32_MAX ||
        p_bytes + 8ull * g_bytes > CS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cosmo_lensing_params_check(const bm_cosmo_lensing_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->gamma_ext1) || !isfinite(p->gamma_ext2) ||
        !isfinite(p->kappa_ext) || !isfinite(p->eps_reg) ||
        !isfinite(p->crit_thresh)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_COSMO_MAX_THREADS) return BM_ERR_ARG;
    if (p->n_pixels == 0u || p->n_lenses == 0u ||
        p->n_lenses > BM_COSMO_MAX_LENSES || p->eps_reg < 0.0f ||
        !check_pos_f32(p->crit_thresh)) {
        return BM_ERR_RANGE;
    }
    uint64_t l_bytes = (uint64_t)p->n_pixels * 4ull * sizeof(float);
    if (l_bytes > (uint64_t)UINT32_MAX || l_bytes > CS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cosmo_pk_cl_params_check(const bm_cosmo_pk_cl_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->r8_mpc_h) || !isfinite(p->damping_alpha)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_COSMO_MAX_THREADS) return BM_ERR_ARG;
    if (p->n_models == 0u || p->n_k < BM_COSMO_MIN_PK_K ||
        p->n_k > BM_COSMO_MAX_PK_K || p->n_ell > BM_COSMO_MAX_PK_ELL ||
        p->n_bins > BM_COSMO_MAX_PK_BINS || p->n_z_limber > BM_COSMO_MAX_PK_Z ||
        p->n_r > BM_COSMO_MAX_PK_R || !check_pos_f32(p->r8_mpc_h) ||
        p->damping_alpha < 0.0f) {
        return BM_ERR_RANGE;
    }
    uint64_t pk_bytes = (uint64_t)p->n_models * p->n_k * sizeof(float);
    uint64_t npairs =
        ((uint64_t)p->n_bins * ((uint64_t)p->n_bins + 1ull)) / 2ull;
    uint64_t cl_bytes =
        (uint64_t)p->n_models * npairs * p->n_ell * sizeof(float);
    uint64_t xi_bytes = (uint64_t)p->n_models * 2ull * p->n_r * sizeof(float);
    if (pk_bytes > (uint64_t)UINT32_MAX || cl_bytes > (uint64_t)UINT32_MAX ||
        xi_bytes > (uint64_t)UINT32_MAX ||
        pk_bytes + cl_bytes + xi_bytes > CS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cosmo_stellar_params_check(const bm_cosmo_stellar_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tau_max)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_COSMO_MAX_THREADS) return BM_ERR_ARG;
    if (p->n_models == 0u || p->n_steps < BM_COSMO_MIN_STELLAR_STEPS ||
        p->n_steps > BM_COSMO_MAX_STELLAR_STEPS ||
        p->n_mu > BM_COSMO_MAX_STELLAR_MU ||
        p->n_tau < BM_COSMO_MIN_STELLAR_TAU ||
        p->n_tau > BM_COSMO_MAX_STELLAR_TAU || !check_pos_f32(p->tau_max)) {
        return BM_ERR_RANGE;
    }
    uint64_t pr_bytes =
        (uint64_t)p->n_models * ((uint64_t)p->n_steps + 1ull) * sizeof(float);
    uint64_t st_bytes = (uint64_t)p->n_models * 8ull * sizeof(float);
    if (pr_bytes > (uint64_t)UINT32_MAX || st_bytes > (uint64_t)UINT32_MAX ||
        pr_bytes + st_bytes > CS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: Batched Curved w0-waCDM FLRW Cosmology & Linear Structure Growth
// ---------------------------------------------------------------------------

static const double k_gl4_x[4] = {
    -0.86113631159405257522, -0.33998104358485626480,
     0.33998104358485626480,  0.86113631159405257522
};
static const double k_gl4_w[4] = {
     0.34785484513745385737,  0.65214515486254614263,
     0.65214515486254614263,  0.34785484513745385737
};

static inline double flrw_e2_u(double u, double om, double ode, double orad,
                               double ok, double w0, double wa,
                               double *dlnh_dlna_out, double *oma_out)
{
    double e1 = exp(u); // 1 + z = 1/a
    double e2 = e1 * e1;
    double e3 = e2 * e1;
    double e4 = e2 * e2;
    double a = 1.0 / e1;
    double de_term = 0.0;
    if (ode != 0.0) {
        double arg = 3.0 * (1.0 + w0 + wa) * u - 3.0 * wa * (1.0 - a);
        if (arg > 700.0) return INFINITY;
        double fde = (arg < -700.0) ? 0.0 : exp(arg);
        de_term = ode * fde;
    }
    double r_term = (orad != 0.0) ? (orad * e4) : 0.0;
    double m_term = (om != 0.0) ? (om * e3) : 0.0;
    double k_term = (ok != 0.0) ? (ok * e2) : 0.0;
    double E2 = r_term + m_term + k_term + de_term;
    if (dlnh_dlna_out != NULL && E2 > 0.0 && isfinite(E2)) {
        double wa_a = w0 + wa * (1.0 - a);
        double dE2_dlna = -4.0 * r_term - 3.0 * m_term - 2.0 * k_term -
                          3.0 * (1.0 + wa_a) * de_term;
        *dlnh_dlna_out = 0.5 * (dE2_dlna / E2);
        if (oma_out != NULL) *oma_out = m_term / E2;
    }
    return E2;
}

static inline int flrw_rk4_step_growth(double x, double dx, double *f,
                                       double *lnD, double om, double ode,
                                       double orad, double ok, double w0,
                                       double wa)
{
    double dl1 = 0.0, om1 = 0.0, dl2 = 0.0, om2 = 0.0, dl4 = 0.0, om4 = 0.0;
    double e2_1 = flrw_e2_u(-x, om, ode, orad, ok, w0, wa, &dl1, &om1);
    double e2_m = flrw_e2_u(-(x + 0.5 * dx), om, ode, orad, ok, w0, wa, &dl2, &om2);
    double e2_4 = flrw_e2_u(-(x + dx), om, ode, orad, ok, w0, wa, &dl4, &om4);
    if (!isfinite(e2_1) || !isfinite(e2_m) || !isfinite(e2_4)) return -1;
    if (!(e2_1 > 1e-30) || !(e2_m > 1e-30) || !(e2_4 > 1e-30)) return 0;

    double f0 = *f;
    double kf1 = 1.5 * om1 - f0 * f0 - (2.0 + dl1) * f0;
    double fm1 = f0 + 0.5 * dx * kf1;
    double kf2 = 1.5 * om2 - fm1 * fm1 - (2.0 + dl2) * fm1;
    double fm2 = f0 + 0.5 * dx * kf2;
    double kf3 = 1.5 * om2 - fm2 * fm2 - (2.0 + dl2) * fm2;
    double fm3 = f0 + dx * kf3;
    double kf4 = 1.5 * om4 - fm3 * fm3 - (2.0 + dl4) * fm3;

    double f_new = f0 + (dx / 6.0) * (kf1 + 2.0 * kf2 + 2.0 * kf3 + kf4);
    double d_new = *lnD + (dx / 6.0) * (f0 + 2.0 * fm1 + 2.0 * fm2 + fm3);
    if (!isfinite(f_new) || !isfinite(d_new)) return -1;
    *f = f_new;
    *lnD = d_new;
    return 1;
}

typedef struct flrw_gl_node {
    float u, oma, e2, e3, e4, w_tl, w_chi;
} flrw_gl_node;

typedef struct flrw_rk_step {
    float h;
    float um, omam, e2m, e3m, e4m;
    float ue, omae, e2e, e3e, e4e;
} flrw_rk_step;

typedef struct flrw_precomp {
    const flrw_gl_node *gl;
    const uint32_t *gl_end; // [nz]
    const flrw_rk_step *rk;
    const uint32_t *rk_end; // [nz + 1]: index j corresponds to z_grid[nz - 1 - j], index nz to z = 0
    float u0, oma0, e2_0, e3_0, e4_0;
    float a_init;
    int valid;
} flrw_precomp;

// Evaluate a 4-model SIMD batch in FP32 NEON using precomputed shared z-grid
// GL4 & RK4 tables (zero scalar expf calls inside the per-model loops!).
static int flrw_4models_neon(const float *models_in, uint32_t m0,
                             const float *z_grid, const float *u_grid,
                             const flrw_precomp *pre, uint32_t nz,
                             float *dist_out, float *growth_rate_out,
                             double *tot_chi, double *tot_dplus,
                             double *sc_out, double *ss_out, double *pk_out,
                             uint32_t *open_cnt, uint32_t *closed_cnt,
                             int want_stats)
{
    if (!pre->valid) return 0;
    float om_a[4], ode_a[4], or_a[4], w0_a[4], wa_a[4], h_a[4], ok_a[4];
    for (int l = 0; l < 4; l++) {
        const float *mp = models_in + (size_t)(m0 + (uint32_t)l) * 6u;
        float om = mp[0], ode = mp[1], orad = mp[2], w0 = mp[3], wa = mp[4], h = mp[5];
        if (!isfinite(om) || !isfinite(ode) || !isfinite(orad) ||
            !isfinite(w0) || !isfinite(wa) || !isfinite(h) || om < 0.0f ||
            orad < 0.0f || !check_pos_f32(h) || om > 10.0f || fabs(ode) > 10.0f ||
            orad > 1.0f || fabs(w0) > 4.0f || fabs(wa) > 4.0f || h < 1e-3f ||
            h > 1e3f || z_grid[nz - 1u] > 20.0f) {
            return 0;
        }
        om_a[l] = om;
        ode_a[l] = ode;
        or_a[l] = orad;
        w0_a[l] = w0;
        wa_a[l] = wa;
        h_a[l] = h;
        ok_a[l] = 1.0f - om - ode - orad;
    }

    float32x4_t vom = vld1q_f32(om_a);
    float32x4_t vode = vld1q_f32(ode_a);
    float32x4_t vor = vld1q_f32(or_a);
    float32x4_t vw0 = vld1q_f32(w0_a);
    float32x4_t vwa = vld1q_f32(wa_a);
    float32x4_t vh = vld1q_f32(h_a);
    float32x4_t vok = vld1q_f32(ok_a);
    float32x4_t vh0 = vmulq_f32(vdupq_n_f32(100.0f), vh);
    float32x4_t vdh = vdivq_f32(vdupq_n_f32((float)CS_DH100), vh);
    float32x4_t vth = vdivq_f32(vdupq_n_f32((float)BM_COSMO_TH100_GYR), vh);
    float32x4_t vcpl = vmulq_f32(vdupq_n_f32(3.0f),
                                 vaddq_f32(vdupq_n_f32(1.0f), vaddq_f32(vw0, vwa)));
    float32x4_t v3wa = vmulq_f32(vdupq_n_f32(3.0f), vwa);
    uint32x4_t ode_nz = vmvnq_u32(vceqq_f32(vode, vdupq_n_f32(0.0f)));
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_eps = vdupq_n_f32(1e-20f);

    float32x4_t vchi = v_zero, vtl = v_zero;
    float lnD_buf[BM_COSMO_MAX_FLRW_Z * 4u];
    float f_buf[BM_COSMO_MAX_FLRW_Z * 4u];
    float dh_a[4];
    vst1q_f32(dh_a, vdh);
    float sqok_a[4], dhs_a[4];
    for (int l = 0; l < 4; l++) {
        float ao = fabsf(ok_a[l]);
        sqok_a[l] = ao > 0.0f ? sqrtf(ao) : 1.0f;
        dhs_a[l] = dh_a[l] / sqok_a[l];
    }

    // 1. Forward distance & lookback pass using precomputed GL4 nodes
    uint32_t gi = 0u;
    for (uint32_t j = 0u; j < nz; j++) {
        uint32_t gend = pre->gl_end[j];
        for (; gi < gend; gi++) {
            const flrw_gl_node *nd = &pre->gl[gi];
            float32x4_t arg = vfmsq_f32(vmulq_f32(vcpl, vdupq_n_f32(nd->u)),
                                        v3wa, vdupq_n_f32(nd->oma));
            float32x4_t de = vbslq_f32(ode_nz, vmulq_f32(vode, neon_exp_f32x4(arg)), v_zero);
            float32x4_t E2 = vfmaq_f32(
                vfmaq_f32(vfmaq_f32(de, vok, vdupq_n_f32(nd->e2)),
                          vom, vdupq_n_f32(nd->e3)),
                vor, vdupq_n_f32(nd->e4));
            if (vminvq_u32(vcgtq_f32(E2, v_eps)) == 0u) return 0;
            float32x4_t invE = vrsqrteq_f32(E2);
            invE = vmulq_f32(invE, vrsqrtsq_f32(vmulq_f32(E2, invE), invE));
            invE = vmulq_f32(invE, vrsqrtsq_f32(vmulq_f32(E2, invE), invE));
            vtl = vfmaq_f32(vtl, vdupq_n_f32(nd->w_tl), invE);
            vchi = vfmaq_f32(vchi, vdupq_n_f32(nd->w_chi), invE);
        }
        float zj = z_grid[j], opz = 1.0f + zj, a = 1.0f / opz;
        float e2 = opz * opz, e3 = e2 * opz, e4 = e2 * e2;
        float32x4_t arg = vfmsq_f32(vmulq_f32(vcpl, vdupq_n_f32(u_grid[j])),
                                    v3wa, vdupq_n_f32(1.0f - a));
        float32x4_t de = vbslq_f32(ode_nz, vmulq_f32(vode, neon_exp_f32x4(arg)), v_zero);
        float32x4_t E2 = vfmaq_f32(
            vfmaq_f32(vfmaq_f32(de, vok, vdupq_n_f32(e2)), vom, vdupq_n_f32(e3)),
            vor, vdupq_n_f32(e4));
        if (vminvq_u32(vcgtq_f32(E2, v_eps)) == 0u) return 0;
        float32x4_t E = vsqrtq_f32(E2);
        float32x4_t Hz = vmulq_f32(vh0, E);
        float32x4_t chi_mpc = vmulq_f32(vdh, vchi);
        float32x4_t tl_gyr = vmulq_f32(vth, vtl);
        float32x4_t xk = vmulq_f32(vok, vmulq_f32(vchi, vchi));
        float32x4_t dm_poly = vmulq_f32(
            chi_mpc,
            vfmaq_f32(v_one, xk,
                      vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), xk,
                                vdupq_n_f32(1.0f / 120.0f))));
        float32x4_t vdm = dm_poly;
        if (vmaxvq_f32(vabsq_f32(xk)) >= 1e-4f) {
            float xk_a[4], uk_a[4], dm_a[4];
            vst1q_f32(xk_a, xk);
            vst1q_f32(uk_a, vchi);
            vst1q_f32(dm_a, dm_poly);
            for (int l = 0; l < 4; l++) {
                if (fabsf(xk_a[l]) >= 1e-4f) {
                    if (ok_a[l] > 0.0f) {
                        float ash = sqok_a[l] * uk_a[l];
                        if (ash > 88.0f) return 0;
                        dm_a[l] = dhs_a[l] * sinhf(ash);
                    } else {
                        dm_a[l] = dhs_a[l] * sinf(sqok_a[l] * uk_a[l]);
                    }
                }
            }
            vdm = vld1q_f32(dm_a);
        }
        float32x4_t vdl = vmulq_n_f32(vdm, opz);
        float32x4_t vda = vmulq_n_f32(vdm, a);
        float32x4_t vdv = vdivq_f32(vmulq_f32(vdh, vmulq_f32(vdm, vdm)), E);
        float hz_a[4], chi_a[4], dm_o[4], dl_o[4], da_o[4], tl_a[4], dv_o[4];
        vst1q_f32(hz_a, Hz); vst1q_f32(chi_a, chi_mpc); vst1q_f32(dm_o, vdm);
        vst1q_f32(dl_o, vdl); vst1q_f32(da_o, vda); vst1q_f32(tl_a, tl_gyr);
        vst1q_f32(dv_o, vdv);
        for (int l = 0; l < 4; l++) {
            if (!isfinite(dm_o[l]) || !isfinite(dl_o[l]) || !isfinite(dv_o[l])) return 0;
            float *dst = dist_out + ((size_t)(m0 + (uint32_t)l) * nz + j) * 8u;
            dst[0] = hz_a[l]; dst[1] = chi_a[l]; dst[2] = dm_o[l];
            dst[3] = dl_o[l]; dst[4] = da_o[l]; dst[5] = tl_a[l]; dst[6] = dv_o[l];
        }
    }

    // 2. Linear growth Riccati RK4 using precomputed shared step nodes!
    float f_init_a[4];
    for (int l = 0; l < 4; l++) {
        f_init_a[l] = (om_a[l] == 0.0f)
                          ? 0.0f
                          : (1.0f / (1.0f + (2.0f * or_a[l]) / (3.0f * om_a[l] * pre->a_init)));
    }
    float32x4_t vf = vld1q_f32(f_init_a);
    float32x4_t vlnD = v_zero;

    #define FLRW_EVAL_PRE(UU, OMA_S, E2S, E3S, E4S, DLH_OUT, OMA_OUT)          \
        do {                                                                    \
            float32x4_t a_arg = vfmsq_f32(vmulq_f32(vcpl, vdupq_n_f32(UU)),     \
                                          v3wa, vdupq_n_f32(OMA_S));            \
            float32x4_t d_t = vbslq_f32(                                        \
                ode_nz, vmulq_f32(vode, neon_exp_f32x4(a_arg)), v_zero);        \
            float32x4_t r_t = vmulq_n_f32(vor, E4S);                            \
            float32x4_t m_t = vmulq_n_f32(vom, E3S);                            \
            float32x4_t k_t = vmulq_n_f32(vok, E2S);                            \
            float32x4_t EE2 = vaddq_f32(vaddq_f32(r_t, m_t), vaddq_f32(k_t, d_t)); \
            if (vminvq_u32(vcgtq_f32(EE2, v_eps)) == 0u) return 0;              \
            float32x4_t w_a = vfmaq_n_f32(vw0, vwa, OMA_S);                     \
            float32x4_t num = vmulq_n_f32(r_t, -4.0f);                          \
            num = vfmsq_n_f32(num, m_t, 3.0f);                                  \
            num = vfmsq_n_f32(num, k_t, 2.0f);                                  \
            num = vfmsq_f32(num, vmulq_n_f32(vaddq_f32(v_one, w_a), 3.0f), d_t);\
            float32x4_t invEE2 = vdivq_f32(v_one, EE2);                         \
            (DLH_OUT) = vmulq_n_f32(vmulq_f32(num, invEE2), 0.5f);              \
            (OMA_OUT) = vmulq_f32(m_t, invEE2);                                 \
        } while (0)

    float32x4_t dl1, om1, dl2, om2, dl4, om4;
    FLRW_EVAL_PRE(pre->u0, pre->oma0, pre->e2_0, pre->e3_0, pre->e4_0, dl1, om1);
    uint32_t ri = 0u;
    for (uint32_t seg = 0u; seg <= nz; seg++) {
        uint32_t rend = pre->rk_end[seg];
        for (; ri < rend; ri++) {
            const flrw_rk_step *st = &pre->rk[ri];
            FLRW_EVAL_PRE(st->um, st->omam, st->e2m, st->e3m, st->e4m, dl2, om2);
            FLRW_EVAL_PRE(st->ue, st->omae, st->e2e, st->e3e, st->e4e, dl4, om4);
            float hs = st->h;
            float32x4_t vh_s = vdupq_n_f32(hs);
            float32x4_t vh_2 = vdupq_n_f32(0.5f * hs);
            float32x4_t vh_6 = vdupq_n_f32(hs * (1.0f / 6.0f));
            float32x4_t kf1 = vfmsq_f32(vfmsq_f32(vmulq_n_f32(om1, 1.5f), vf, vf),
                                        vaddq_f32(vdupq_n_f32(2.0f), dl1), vf);
            float32x4_t fm1 = vfmaq_f32(vf, vh_2, kf1);
            float32x4_t kf2 = vfmsq_f32(vfmsq_f32(vmulq_n_f32(om2, 1.5f), fm1, fm1),
                                        vaddq_f32(vdupq_n_f32(2.0f), dl2), fm1);
            float32x4_t fm2 = vfmaq_f32(vf, vh_2, kf2);
            float32x4_t kf3 = vfmsq_f32(vfmsq_f32(vmulq_n_f32(om2, 1.5f), fm2, fm2),
                                        vaddq_f32(vdupq_n_f32(2.0f), dl2), fm2);
            float32x4_t fm3 = vfmaq_f32(vf, vh_s, kf3);
            float32x4_t kf4 = vfmsq_f32(vfmsq_f32(vmulq_n_f32(om4, 1.5f), fm3, fm3),
                                        vaddq_f32(vdupq_n_f32(2.0f), dl4), fm3);
            float32x4_t fsum = vaddq_f32(vaddq_f32(kf1, kf4),
                                         vmulq_n_f32(vaddq_f32(kf2, kf3), 2.0f));
            float32x4_t dsum = vaddq_f32(vaddq_f32(vf, fm3),
                                         vmulq_n_f32(vaddq_f32(fm1, fm2), 2.0f));
            vf = vfmaq_f32(vf, vh_6, fsum);
            vlnD = vfmaq_f32(vlnD, vh_6, dsum);
            dl1 = dl4;
            om1 = om4;
        }
        if (seg < nz) {
            uint32_t j = (nz - 1u) - seg;
            vst1q_f32(lnD_buf + (size_t)j * 4u, vlnD);
            vst1q_f32(f_buf + (size_t)j * 4u, vf);
        }
    }
    #undef FLRW_EVAL_PRE

    float lnD0[4];
    vst1q_f32(lnD0, vlnD);
    for (int l = 0; l < 4; l++) {
        if (!isfinite(lnD0[l])) return 0;
        if (ok_a[l] > 1e-6f) (*open_cnt)++;
        else if (ok_a[l] < -1e-6f) (*closed_cnt)++;
    }
    for (uint32_t j = 0u; j < nz; j++) {
        float32x4_t ldiff = vsubq_f32(vld1q_f32(lnD_buf + (size_t)j * 4u), vlnD);
        float32x4_t lchk = vsubq_f32(ldiff, ldiff);
        if (vminvq_u32(vceqq_f32(lchk, v_zero)) == 0u ||
            vmaxvq_f32(vabsq_f32(ldiff)) > 85.0f) {
            return 0;
        }
        float32x4_t dpl = neon_exp_f32x4(ldiff);
        float dp_a[4];
        vst1q_f32(dp_a, dpl);
        const float *fa = f_buf + (size_t)j * 4u;
        for (int l = 0; l < 4; l++) {
            if (!isfinite(dp_a[l]) || !isfinite(fa[l])) return 0;
            uint32_t mi = m0 + (uint32_t)l;
            float *dst = dist_out + ((size_t)mi * nz + j) * 8u;
            dst[7] = dp_a[l];
            if (growth_rate_out != NULL) {
                growth_rate_out[(size_t)mi * nz + j] = fa[l];
            }
            if (want_stats) {
                *tot_chi += (double)dst[1];
                *tot_dplus += (double)dp_a[l];
                for (int c = 0; c < 8; c++) {
                    double v = (double)dst[c];
                    ssq_add_d(sc_out, ss_out, v);
                    if (fabs(v) > *pk_out) *pk_out = fabs(v);
                }
            }
        }
    }
    return 1;
}

static uint32_t flrw_scalar_model(const float *mp, const float *z_grid,
                                  const float *u_grid, uint32_t nz,
                                  float *dst_base, float *gr_base,
                                  double *tot_chi, double *tot_dplus,
                                  double *sc_out, double *ss_out,
                                  double *pk_out, uint32_t *open_cnt,
                                  uint32_t *closed_cnt, int want_stats)
{
    for (int i = 0; i < 6; i++) {
        if (!isfinite(mp[i])) return CS_ST_NONFINITE;
    }
    float om_f = mp[0], ode_f = mp[1], or_f = mp[2], w0_f = mp[3], wa_f = mp[4],
          h_f = mp[5];
    if (om_f < 0.0f || or_f < 0.0f || !check_pos_f32(h_f) ||
        !check_prod_pos_f32(100.0f, h_f)) {
        return CS_ST_RANGE;
    }
    double om = (double)om_f, ode = (double)ode_f, orad = (double)or_f;
    double w0 = (double)w0_f, wa = (double)wa_f, h = (double)h_f;
    double ok = 1.0 - om - ode - orad;
    double h0 = 100.0 * h;
    double dh = CS_DH100 / h;
    double th = BM_COSMO_TH100_GYR / h;
    if (!isfinite(dh) || !isfinite(th)) return CS_ST_NONFINITE;

    double chi_dim = 0.0, tl_dim = 0.0, u_prev = 0.0;
    for (uint32_t j = 0u; j < nz; j++) {
        double u_cur = (double)u_grid[j];
        double du = u_cur - u_prev;
        if (du > 0.0) {
            uint32_t nsub = (uint32_t)ceil(du * 4.0);
            if (nsub < 1u) nsub = 1u;
            if (nsub > 64u) nsub = 64u;
            double hsub = du / (double)nsub;
            double s_chi = 0.0, s_tl = 0.0;
            for (uint32_t sb = 0u; sb < nsub; sb++) {
                double umid = u_prev + ((double)sb + 0.5) * hsub;
                for (int q = 0; q < 4; q++) {
                    double uq = umid + 0.5 * hsub * k_gl4_x[q];
                    double E2 = flrw_e2_u(uq, om, ode, orad, ok, w0, wa, NULL, NULL);
                    if (!isfinite(E2)) return CS_ST_NONFINITE;
                    if (!(E2 > 1e-30)) return CS_ST_RANGE;
                    double invE = 1.0 / sqrt(E2);
                    s_tl += k_gl4_w[q] * invE;
                    s_chi += k_gl4_w[q] * exp(uq) * invE;
                }
            }
            chi_dim += 0.5 * hsub * s_chi;
            tl_dim += 0.5 * hsub * s_tl;
            u_prev = u_cur;
        }
        double E2j = flrw_e2_u(u_cur, om, ode, orad, ok, w0, wa, NULL, NULL);
        if (!isfinite(E2j)) return CS_ST_NONFINITE;
        if (!(E2j > 1e-30)) return CS_ST_RANGE;
        double Ej = sqrt(E2j);
        double opz = 1.0 + (double)z_grid[j];
        double chi_mpc = dh * chi_dim;
        double tl_gyr = th * tl_dim;
        double xk = ok * chi_dim * chi_dim;
        double dm;
        if (fabs(xk) < 1e-4) {
            dm = chi_mpc * (1.0 + xk * (1.0 / 6.0 + xk * (1.0 / 120.0 + xk / 5040.0)));
        } else if (ok > 0.0) {
            double s = sqrt(ok);
            double a_sh = s * chi_dim;
            if (a_sh > 88.0) return CS_ST_NONFINITE;
            dm = (dh / s) * sinh(a_sh);
        } else {
            double s = sqrt(-ok);
            dm = (dh / s) * sin(s * chi_dim);
        }
        double Hz = h0 * Ej;
        double dl = opz * dm;
        double da = dm / opz;
        double dv = (dh * dm * dm) / Ej;
        float vals[7] = {(float)Hz, (float)chi_mpc, (float)dm, (float)dl,
                         (float)da, (float)tl_gyr,  (float)dv};
        for (int c = 0; c < 7; c++) {
            if (!isfinite(vals[c])) return CS_ST_NONFINITE;
            dst_base[(size_t)j * 8u + (size_t)c] = vals[c];
        }
    }

    // Linear growth RK4 in x = ln(a)
    double a_init = 0.25 / (1.0 + (double)z_grid[nz - 1u]);
    if (a_init > 1e-3) a_init = 1e-3;
    if (a_init < 1e-5) a_init = 1e-5;
    double x_cur = log(a_init);
    double f = (om == 0.0) ? 0.0
                           : (1.0 / (1.0 + (2.0 * orad) / (3.0 * om * a_init)));
    double lnD = 0.0;
    double lnD_arr[BM_COSMO_MAX_FLRW_Z], f_arr[BM_COSMO_MAX_FLRW_Z];

    for (int j = (int)nz - 1; j >= -1; j--) {
        double x_tgt = (j >= 0) ? -(double)u_grid[j] : 0.0;
        double dx_tot = x_tgt - x_cur;
        if (dx_tot > 0.0) {
            uint32_t ns = (uint32_t)ceil(dx_tot / 0.05);
            if (ns < 1u) ns = 1u;
            if (ns > 512u) ns = 512u;
            double hstep = dx_tot / (double)ns;
            for (uint32_t st = 0u; st < ns; st++) {
                int r = flrw_rk4_step_growth(x_cur + (double)st * hstep, hstep,
                                             &f, &lnD, om, ode, orad, ok, w0, wa);
                if (r < 0) return CS_ST_NONFINITE;
                if (r == 0) return CS_ST_RANGE;
            }
            x_cur = x_tgt;
        }
        if (j >= 0) {
            lnD_arr[j] = lnD;
            f_arr[j] = f;
        }
    }
    if (!isfinite(lnD)) return CS_ST_NONFINITE;
    if (ok > 1e-6) (*open_cnt)++;
    else if (ok < -1e-6) (*closed_cnt)++;

    for (uint32_t j = 0u; j < nz; j++) {
        double dp = exp(lnD_arr[j] - lnD);
        float dpf = (float)dp, ff = (float)f_arr[j];
        if (!isfinite(dpf) || !isfinite(ff)) return CS_ST_NONFINITE;
        dst_base[(size_t)j * 8u + 7u] = dpf;
        if (gr_base != NULL) gr_base[j] = ff;
        if (want_stats) {
            *tot_chi += (double)dst_base[(size_t)j * 8u + 1u];
            *tot_dplus += (double)dpf;
            for (int c = 0; c < 8; c++) {
                double v = (double)dst_base[(size_t)j * 8u + (size_t)c];
                ssq_add_d(sc_out, ss_out, v);
                if (fabs(v) > *pk_out) *pk_out = fabs(v);
            }
        }
    }
    return 0u;
}

typedef struct flrw_job {
    const float *models_in;
    const float *z_grid;
    const float *u_grid;
    const flrw_precomp *pre;
    float *dist_out;
    float *growth_rate_out;
    uint32_t m0, m1, nz;
    int want_stats;
    _Atomic uint32_t status_flags;
    double part_tot[BM_COSMO_MAX_THREADS];
    double part_aux[BM_COSMO_MAX_THREADS];
    double part_sc[BM_COSMO_MAX_THREADS];
    double part_ss[BM_COSMO_MAX_THREADS];
    double part_pk[BM_COSMO_MAX_THREADS];
    uint32_t part_open[BM_COSMO_MAX_THREADS];
    uint32_t part_closed[BM_COSMO_MAX_THREADS];
} flrw_job;

static void flrw_worker(void *raw, uint32_t tid, uint32_t parts)
{
    flrw_job *jb = (flrw_job *)raw;
    uint32_t total = jb->m1 - jb->m0;
    uint32_t lo = jb->m0 + (uint32_t)(((uint64_t)total * tid) / parts);
    uint32_t hi = jb->m0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / parts);
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t n_open = 0u, n_closed = 0u, fl = 0u;

    uint32_t m = lo;
    while (m < hi) {
        if (m + 4u <= hi) {
            if (flrw_4models_neon(jb->models_in, m, jb->z_grid, jb->u_grid,
                                  jb->pre, jb->nz, jb->dist_out,
                                  jb->growth_rate_out, &tot, &aux, &sc, &ss,
                                  &pk, &n_open, &n_closed, jb->want_stats)) {
                m += 4u;
                continue;
            }
        }
        uint32_t f1 = flrw_scalar_model(
            jb->models_in + (size_t)m * 6u, jb->z_grid, jb->u_grid, jb->nz,
            jb->dist_out + (size_t)m * jb->nz * 8u,
            jb->growth_rate_out ? (jb->growth_rate_out + (size_t)m * jb->nz) : NULL,
            &tot, &aux, &sc, &ss, &pk, &n_open, &n_closed, jb->want_stats);
        fl |= f1;
        m++;
    }
    if (fl != 0u) atomic_fetch_or_explicit(&jb->status_flags, fl, memory_order_relaxed);
    jb->part_tot[tid] = tot;
    jb->part_aux[tid] = aux;
    jb->part_sc[tid] = sc;
    jb->part_ss[tid] = ss;
    jb->part_pk[tid] = pk;
    jb->part_open[tid] = n_open;
    jb->part_closed[tid] = n_closed;
}

BM_COSMO_HIDDEN bm_status bm_cosmo_cpu_flrw_range(
    const float *models_in, const float *z_grid_in, float *dist_out,
    float *growth_rate_out, const bm_cosmo_flrw_params *params, uint32_t m0,
    uint32_t m1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out, uint32_t *open_out, uint32_t *closed_out)
{
    const uint32_t nz = params->n_z;
    float u_grid[BM_COSMO_MAX_FLRW_Z];
    uint32_t zfl = 0u;
    for (uint32_t j = 0u; j < nz; j++) {
        float z = z_grid_in[j];
        if (!isfinite(z)) {
            zfl |= CS_ST_NONFINITE;
        } else if (z < 0.0f || (j > 0u && z < z_grid_in[j - 1u])) {
            zfl |= CS_ST_RANGE;
        } else {
            float u = log1pf(z);
            if (!isfinite(u)) zfl |= CS_ST_NONFINITE;
            u_grid[j] = u;
        }
    }
    // Check NONFINITE priority across models even if z_grid had RANGE
    if ((zfl & CS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((zfl & CS_ST_RANGE) != 0u) {
        if (!scan_finite_f32(models_in + (size_t)m0 * 6u, (size_t)(m1 - m0) * 6u)) {
            return BM_ERR_NONFINITE;
        }
        return BM_ERR_RANGE;
    }

    // Precompute shared GL4 & RK4 tables ONCE across all models!
    flrw_precomp pre;
    memset(&pre, 0, sizeof pre);
    uint32_t gl_end[BM_COSMO_MAX_FLRW_Z];
    uint32_t rk_end[BM_COSMO_MAX_FLRW_Z + 1u];
    int s_gl = -1, s_rk = -1;
    flrw_gl_node *gl_nodes = NULL;
    flrw_rk_step *rk_steps = NULL;

    if (m1 - m0 >= 4u && z_grid_in[nz - 1u] <= 20.0f) {
        uint32_t n_gl = 0u;
        float up = 0.0f;
        for (uint32_t j = 0u; j < nz; j++) {
            float uc = u_grid[j], du = uc - up;
            if (du > 0.0f) {
                uint32_t nsub = (uint32_t)ceilf(du * 4.0f);
                if (nsub < 1u) nsub = 1u;
                if (nsub > 64u) nsub = 64u;
                n_gl += nsub * 4u;
                up = uc;
            }
            gl_end[j] = n_gl;
        }
        double a_init = 0.25 / (1.0 + (double)z_grid_in[nz - 1u]);
        if (a_init > 1e-3) a_init = 1e-3;
        if (a_init < 1e-5) a_init = 1e-5;
        float xc = (float)log(a_init);
        uint32_t n_rk = 0u;
        for (uint32_t seg = 0u; seg <= nz; seg++) {
            float xt = (seg < nz) ? -u_grid[(nz - 1u) - seg] : 0.0f;
            float dxt = xt - xc;
            if (dxt > 0.0f) {
                uint32_t ns = (uint32_t)ceilf(dxt / 0.05f);
                if (ns < 1u) ns = 1u;
                if (ns > 512u) ns = 512u;
                n_rk += ns;
                xc = xt;
            }
            rk_end[seg] = n_rk;
        }
        gl_nodes = (flrw_gl_node *)cs_scratch_alloc(
            (size_t)(n_gl > 0u ? n_gl : 1u) * sizeof(flrw_gl_node), &s_gl);
        rk_steps = (flrw_rk_step *)cs_scratch_alloc(
            (size_t)(n_rk > 0u ? n_rk : 1u) * sizeof(flrw_rk_step), &s_rk);
        if (gl_nodes != NULL && rk_steps != NULL) {
            uint32_t gi = 0u;
            up = 0.0f;
            for (uint32_t j = 0u; j < nz; j++) {
                float uc = u_grid[j], du = uc - up;
                if (du > 0.0f) {
                    uint32_t nsub = (uint32_t)ceilf(du * 4.0f);
                    if (nsub < 1u) nsub = 1u;
                    if (nsub > 64u) nsub = 64u;
                    float hs = du / (float)nsub;
                    for (uint32_t sb = 0u; sb < nsub; sb++) {
                        float um = up + ((float)sb + 0.5f) * hs;
                        for (int q = 0; q < 4; q++) {
                            float uq = um + 0.5f * hs * (float)k_gl4_x[q];
                            float e1 = expf(uq), e2 = e1 * e1;
                            flrw_gl_node *nd = &gl_nodes[gi++];
                            nd->u = uq;
                            nd->oma = 1.0f - (1.0f / e1);
                            nd->e2 = e2; nd->e3 = e2 * e1; nd->e4 = e2 * e2;
                            nd->w_tl = 0.5f * hs * (float)k_gl4_w[q];
                            nd->w_chi = nd->w_tl * e1;
                        }
                    }
                    up = uc;
                }
            }
            xc = (float)log(a_init);
            float u0 = -xc, e10 = expf(u0), e20 = e10 * e10;
            pre.u0 = u0; pre.oma0 = 1.0f - (1.0f / e10);
            pre.e2_0 = e20; pre.e3_0 = e20 * e10; pre.e4_0 = e20 * e20;
            pre.a_init = (float)a_init;
            uint32_t ri = 0u;
            for (uint32_t seg = 0u; seg <= nz; seg++) {
                float xt = (seg < nz) ? -u_grid[(nz - 1u) - seg] : 0.0f;
                float dxt = xt - xc;
                if (dxt > 0.0f) {
                    uint32_t ns = (uint32_t)ceilf(dxt / 0.05f);
                    if (ns < 1u) ns = 1u;
                    if (ns > 512u) ns = 512u;
                    float hs = dxt / (float)ns;
                    for (uint32_t st = 0u; st < ns; st++) {
                        float xs = xc + (float)st * hs;
                        float um = -(xs + 0.5f * hs), e1m = expf(um), e2m = e1m * e1m;
                        float ue = -(xs + hs), e1e = expf(ue), e2e = e1e * e1e;
                        flrw_rk_step *rk = &rk_steps[ri++];
                        rk->h = hs;
                        rk->um = um; rk->omam = 1.0f - (1.0f / e1m);
                        rk->e2m = e2m; rk->e3m = e2m * e1m; rk->e4m = e2m * e2m;
                        rk->ue = ue; rk->omae = 1.0f - (1.0f / e1e);
                        rk->e2e = e2e; rk->e3e = e2e * e1e; rk->e4e = e2e * e2e;
                    }
                    xc = xt;
                }
            }
            pre.gl = gl_nodes; pre.gl_end = gl_end;
            pre.rk = rk_steps; pre.rk_end = rk_end;
            pre.valid = 1;
        }
    }

    int want_stats = (tot_out != NULL);
    flrw_job jb;
    memset(&jb, 0, sizeof jb);
    jb.models_in = models_in;
    jb.z_grid = z_grid_in;
    jb.u_grid = u_grid;
    jb.pre = &pre;
    jb.dist_out = dist_out;
    jb.growth_rate_out = growth_rate_out;
    jb.m0 = m0;
    jb.m1 = m1;
    jb.nz = nz;
    jb.want_stats = want_stats;
    atomic_init(&jb.status_flags, 0u);

    uint32_t parts = resolve_threads(params->threads, m1 - m0, 16u);
    cs_pool_run(flrw_worker, &jb, parts);
    cs_scratch_free(gl_nodes, s_gl);
    cs_scratch_free(rk_steps, s_rk);

    uint32_t fl = atomic_load_explicit(&jb.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t n_op = 0u, n_cl = 0u;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += jb.part_tot[t];
            aux += jb.part_aux[t];
            ssq_merge_d(&sc, &ss, jb.part_sc[t], jb.part_ss[t]);
            if (jb.part_pk[t] > pk) pk = jb.part_pk[t];
            n_op += jb.part_open[t];
            n_cl += jb.part_closed[t];
        }
        *tot_out = tot;
        if (aux_out) *aux_out = aux;
        if (sc_out) *sc_out = sc;
        if (ss_out) *ss_out = ss;
        if (pk_out) *pk_out = pk;
        if (open_out) *open_out = n_op;
        if (closed_out) *closed_out = n_cl;
    }
    return BM_OK;
}

bm_status bm_cpu_cosmo_flrw_f32(const float *models_in, const float *z_grid_in,
                                float *dist_out, float *growth_rate_out,
                                const bm_cosmo_flrw_params *params,
                                bm_cosmo_info *info)
{
    bm_status st = bm_cosmo_flrw_params_check(params);
    if (st != BM_OK) return st;
    if (models_in == NULL || z_grid_in == NULL || dist_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nm = params->n_models, nz = params->n_z;
    const cs_ptr_range ins[2] = {
        {models_in, nm * 6u * sizeof(float)},
        {z_grid_in, nz * sizeof(float)},
    };
    const cs_ptr_range outs[2] = {
        {dist_out, nm * nz * 8u * sizeof(float)},
        {growth_rate_out, growth_rate_out ? nm * nz * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t n_op = 0u, n_cl = 0u;
    st = bm_cosmo_cpu_flrw_range(
        models_in, z_grid_in, dist_out, growth_rate_out, params, 0u,
        params->n_models, info ? &tot : NULL, info ? &aux : NULL,
        info ? &sc : NULL, info ? &ss : NULL, info ? &pk : NULL,
        info ? &n_op : NULL, info ? &n_cl : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_models;
        info->iterations = params->n_z;
        info->counts[0] = n_op;
        info->counts[1] = n_cl;
        double denom = (double)nm * (double)nz;
        info->total_value = tot / denom;
        info->aux_value = aux / denom;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / (denom * 8.0)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched Mandel-Agol Quadratic Limb-Darkening Transit & Keplerian RV
// ---------------------------------------------------------------------------

// Carlson R_C(1, 1 + e) for e >= 0
static inline double carlson_rc1(double e)
{
    if (e < 1e-8) {
        return 1.0 - e * (1.0 / 3.0 - e * (1.0 / 5.0 - e / 7.0));
    }
    double se = sqrt(e);
    return atan(se) / se;
}

// Combined Carlson R_F(0, y, 1) and R_D(0, y, 1) for y in (0, 1]
static inline void carlson_rf_rd_0y1(double y0, double *rf_out, double *rd_out)
{
    double x = 0.0, y = y0, z = 1.0;
    double sum_d = 0.0, fac = 1.0;
    for (int it = 0; it < 10; it++) {
        double sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);
        double lam = sx * (sy + sz) + sy * sz;
        sum_d += (3.0 * fac) / (sz * (z + lam));
        fac *= 0.25;
        x = 0.25 * (x + lam);
        y = 0.25 * (y + lam);
        z = 0.25 * (z + lam);
        double A = (x + y + z) * (1.0 / 3.0);
        if (fmax(fabs(x - A), fmax(fabs(y - A), fabs(z - A))) < 1e-7 * A) break;
    }
    // R_F polynomial
    {
        double A = (x + y + z) * (1.0 / 3.0);
        double X = (A - x) / A, Y = (A - y) / A, Z = -(X + Y);
        double E2 = X * Y - Z * Z, E3 = X * Y * Z;
        *rf_out = (1.0 - E2 / 10.0 + E3 / 14.0 + (E2 * E2) / 24.0 -
                   (3.0 / 44.0) * E2 * E3) / sqrt(A);
    }
    // R_D polynomial
    {
        double A = 0.2 * (x + y + 3.0 * z);
        double X = (A - x) / A, Y = (A - y) / A, Z = -(X + Y) * (1.0 / 3.0);
        double E2 = X * Y - 6.0 * Z * Z;
        double E3 = (3.0 * X * Y - 8.0 * Z * Z) * Z;
        double E4 = 3.0 * (X * Y - Z * Z) * Z * Z;
        double E5 = X * Y * Z * Z * Z;
        double poly = 1.0 - (3.0 / 14.0) * E2 + E3 / 6.0 +
                      (9.0 / 88.0) * E2 * E2 - (3.0 / 22.0) * E4 -
                      (9.0 / 52.0) * E2 * E3 + (3.0 / 26.0) * E5;
        *rd_out = sum_d + (fac * poly) / (A * sqrt(A));
    }
}

// Carlson R_J(0, y, 1, p) for y in (0, 1], p >= 1 (delta >= 0 strictly!)
static inline double carlson_rj_0y1p(double y0, double p0)
{
    double x = 0.0, y = y0, z = 1.0, p = p0;
    double delta = p0 * (p0 - y0) * (p0 - 1.0);
    if (delta < 0.0) delta = 0.0;
    double sum = 0.0, fac = 1.0;
    for (int it = 0; it < 12; it++) {
        double sx = sqrt(x), sy = sqrt(y), sz = sqrt(z), sp = sqrt(p);
        double lam = sx * (sy + sz) + sy * sz;
        double d = (sp + sx) * (sp + sy) * (sp + sz);
        double e = delta / (d * d);
        sum += (6.0 * fac / d) * carlson_rc1(e);
        fac *= 0.25;
        delta *= 0.015625;
        x = 0.25 * (x + lam);
        y = 0.25 * (y + lam);
        z = 0.25 * (z + lam);
        p = 0.25 * (p + lam);
        double A = 0.2 * (x + y + z + 2.0 * p);
        double md = fmax(fmax(fabs(x - A), fabs(y - A)),
                         fmax(fabs(z - A), fabs(p - A)));
        if (md < 1e-7 * A) break;
    }
    double A = 0.2 * (x + y + z + 2.0 * p);
    double X = (A - x) / A, Y = (A - y) / A, Z = (A - z) / A;
    double P = (A - p) / A;
    double E2 = X * Y + X * Z + Y * Z - 3.0 * P * P;
    double E3 = X * Y * Z + 2.0 * E2 * P + 4.0 * P * P * P;
    double E4 = (2.0 * X * Y * Z + E2 * P + 3.0 * P * P * P) * P;
    double E5 = X * Y * Z * P * P;
    double poly = 1.0 - (3.0 / 14.0) * E2 + E3 / 6.0 + (9.0 / 88.0) * E2 * E2 -
                  (3.0 / 22.0) * E4 - (9.0 / 52.0) * E2 * E3 +
                  (3.0 / 26.0) * E5;
    return sum + (fac * poly) / (A * sqrt(A));
}

// Exact pole-free Mandel-Agol (2002) quadratic limb-darkening flux F(z, p) / f0
static inline double mandel_agol_quad_d(double z, double p, double c0,
                                        double c2, double c4, double inv_omega)
{
    if (z >= 1.0 + p) return 1.0;
    if (p >= 1.0 && z <= p - 1.0) return 0.0;

    // 1. Uniform circle overlap I0 = lambda^e, and quadratic integral I2 = I0 - eta1
    double I0, I2;
    if (z <= 1.0 - p) {
        double p2 = p * p;
        I0 = p2;
        I2 = p2 * (1.0 - z * z - 0.5 * p2);
    } else {
        double p2 = p * p, z2 = z * z;
        double a = (z - p) * (z - p), b = (z + p) * (z + p);
        double ck0 = (p2 + z2 - 1.0) / (2.0 * p * z);
        double ck1 = (1.0 - p2 + z2) / (2.0 * z);
        if (ck0 < -1.0) ck0 = -1.0;
        if (ck0 > 1.0) ck0 = 1.0;
        if (ck1 < -1.0) ck1 = -1.0;
        if (ck1 > 1.0) ck1 = 1.0;
        double k0 = acos(ck0), k1 = acos(ck1);
        double disc = (1.0 - a) * (b - 1.0);
        double sq = disc > 0.0 ? sqrt(disc) : 0.0;
        I0 = (p2 * k0 + k1 - 0.5 * sq) * CS_INV_PI;
        double eta1 =
            0.5 * CS_INV_PI *
            (k1 + p2 * (p2 + 2.0 * z2) * k0 - 0.25 * (1.0 + 5.0 * p2 + z2) * sq);
        I2 = I0 - eta1;
    }

    // Fast exact uniform-disk path when c2 == 0
    if (c2 == 0.0) {
        double f = 1.0 - (c0 * I0 + c4 * I2) * inv_omega;
        return f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f);
    }

    // 2. Linear-in-mu integral I1 = (1/pi) \iint_D sqrt(1 - r^2) dA
    double I1;
    if (z <= 1e-12) {
        // Central transit z = 0
        double m = 1.0 - p * p;
        I1 = (m > 0.0) ? ((2.0 / 3.0) * (1.0 - m * sqrt(m))) : (2.0 / 3.0);
    } else if (fabs(z - (1.0 - p)) <= 1e-7 && p < 1.0) {
        // Tangent interior contact z = 1 - p (exact closed form)
        double arg = 1.0 - 2.0 * p;
        if (arg < -1.0) arg = -1.0;
        if (arg > 1.0) arg = 1.0;
        I1 = (2.0 / (3.0 * CS_PI)) * acos(arg) -
             (4.0 / (9.0 * CS_PI)) * (3.0 + 2.0 * p - 8.0 * p * p) *
                 sqrt(fmax(0.0, p * (1.0 - p)));
    } else {
        double a = (z - p) * (z - p), b = (z + p) * (z + p);
        double q = p * p - z * z;
        if (b < 1.0) {
            // Interior: 0 < z < 1 - p (pole-free reciprocal Carlson form)
            double oma = 1.0 - a;
            double k2 = (b - a) / oma;
            double kp2 = (1.0 - b) / oma;
            double rf, rd;
            carlson_rf_rd_0y1(kp2, &rf, &rd);
            double Kk = rf;
            double Ek = rf - (k2 / 3.0) * rd;
            double rj_term = 0.0;
            if (fabs(q) > 1e-14) {
                double rj = carlson_rj_0y1p(kp2, 1.0 / oma);
                rj_term = (q / oma) * rj;
            }
            I1 = (1.0 / 3.0) +
                 (2.0 / (9.0 * CS_PI * sqrt(oma))) *
                     ((1.0 - 5.0 * z * z + p * p + q * q) * Kk +
                      oma * (z * z + 7.0 * p * p - 4.0) * Ek - rj_term);
        } else {
            // Partial overlap: |1 - p| < z < 1 + p (pole-free reciprocal form)
            double bma = b - a; // 4 * p * z
            double k1sq = (1.0 - a) / bma;
            double k1psq = (b - 1.0) / bma;
            double rf, rd;
            carlson_rf_rd_0y1(k1psq, &rf, &rd);
            double K1 = rf;
            double E1 = rf - (k1sq / 3.0) * rd;
            double rj_term = 0.0;
            if (fabs(q) > 1e-14) {
                double rj = carlson_rj_0y1p(k1psq, b / bma);
                rj_term = (q / bma) * rj;
            }
            double cK = (1.0 - b) * (2.0 * b + a - 3.0) - 3.0 * q * (b - 2.0);
            double cE = bma * (z * z + 7.0 * p * p - 4.0);
            I1 = (1.0 / 3.0) +
                 (1.0 / (9.0 * CS_PI * sqrt(p * z))) *
                     (cK * K1 + cE * E1 - rj_term);
        }
    }

    double f = 1.0 - (c0 * I0 + c2 * I1 + c4 * I2) * inv_omega;
    if (f < 0.0) f = 0.0;
    if (f > 1.0) f = 1.0;
    return f;
}

// Solve Kepler's equation E - e * sin(E) = M for M in [-pi, pi], e in [0, 0.99]
static inline double kepler_solve_d(double M, double e)
{
    if (e == 0.0) return M;
    double E = M + e * sin(M) + 0.5 * e * e * sin(2.0 * M);
    for (int it = 0; it < 5; it++) {
        double s = sin(E), c = cos(E);
        double f = E - e * s - M;
        double fp = 1.0 - e * c;
        double fpp = e * s;
        double d = -f / (fp - 0.5 * f * fpp / fp);
        E += d;
        if (fabs(d) <= 1e-12) break;
    }
    return E;
}

typedef struct transit_job {
    const float *models_in;
    const float *times_in;
    const float *obs_flux_in;
    const float *obs_sigma_in;
    float *flux_out;
    float *rv_out;
    float *chi2_out;
    uint32_t m0, m1, nt;
    int want_stats;
    _Atomic uint32_t status_flags;
    double part_tot[BM_COSMO_MAX_THREADS];
    double part_aux[BM_COSMO_MAX_THREADS];
    double part_sc[BM_COSMO_MAX_THREADS];
    double part_ss[BM_COSMO_MAX_THREADS];
    double part_pk[BM_COSMO_MAX_THREADS];
    uint32_t part_intr[BM_COSMO_MAX_THREADS];
} transit_job;

static void transit_worker(void *raw, uint32_t tid, uint32_t parts)
{
    transit_job *jb = (transit_job *)raw;
    uint32_t total = jb->m1 - jb->m0;
    uint32_t lo = jb->m0 + (uint32_t)(((uint64_t)total * tid) / parts);
    uint32_t hi = jb->m0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / parts);
    const uint32_t nt = jb->nt;
    const float *times = jb->times_in;
    const float *obs_f = jb->obs_flux_in;
    const float *obs_s = jb->obs_sigma_in;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t n_intr = 0u, fl = 0u;

    for (uint32_t m = lo; m < hi; m++) {
        const float *mp = jb->models_in + (size_t)m * 12u;
        int bad_nf = 0;
        for (int k = 0; k < 12; k++) {
            if (!isfinite(mp[k])) { bad_nf = 1; break; }
        }
        if (bad_nf) { fl |= CS_ST_NONFINITE; continue; }

        float t0_f = mp[0], P_f = mp[1], p_f = mp[2], ars_f = mp[3];
        float inc_f = mp[4], ecc_f = mp[5], om_f = mp[6], u1_f = mp[7];
        float u2_f = mp[8], krv_f = mp[9], grv_f = mp[10], f0_f = mp[11];
        double omega_norm = 1.0 - (double)u1_f / 3.0 - (double)u2_f / 6.0;
        if (!check_pos_f32(P_f) || !check_pos_f32(p_f) ||
            !check_pos_f32(ars_f) || inc_f < 0.0f ||
            inc_f > (float)(CS_PI + 1e-5) || ecc_f < 0.0f || ecc_f > 0.99f ||
            !isfinite(omega_norm) || !(omega_norm >= 1e-6) ||
            !check_pos_f32(f0_f)) {
            fl |= CS_ST_RANGE;
            continue;
        }

        double t0 = (double)t0_f, P = (double)P_f, p = (double)p_f;
        double a_rs = (double)ars_f, inc = (double)inc_f, ecc = (double)ecc_f;
        double om = (double)om_f, u1 = (double)u1_f, u2 = (double)u2_f;
        double krv = (double)krv_f, grv = (double)grv_f, f0 = (double)f0_f;
        double c0 = 1.0 - u1 - u2, c2 = u1 + 2.0 * u2, c4 = -u2;
        double inv_omega = 1.0 / omega_norm;
        double cos_w = cos(om), sin_w = sin(om);
        double cos_i = cos(inc), sin_i = sin(inc);
        double cos_i2 = cos_i * cos_i;
        double sq1me2 = sqrt(1.0 - ecc * ecc);

        // True anomaly at mid-transit: nu_tr = pi/2 - omega
        double half_nu = 0.5 * (0.5 * CS_PI - om);
        double E_tr = 2.0 * atan2(sqrt(1.0 - ecc) * sin(half_nu),
                                  sqrt(1.0 + ecc) * cos(half_nu));
        double M_tr = E_tr - ecc * sin(E_tr);
        double n_mean = CS_TWO_PI / P;
        double p_lim = 1.0 + p;

        float *fout = jb->flux_out + (size_t)m * nt;
        float *rout = jb->rv_out ? (jb->rv_out + (size_t)m * nt) : NULL;
        double chi2_acc = 0.0;

        // 4-wide NEON fast path for circular orbits (ecc == 0) & Kepler pre-screen
        uint32_t j = 0u;
        if (ecc == 0.0 && fabs(n_mean) < 1e4 && fabs(t0) < 1e6) {
            float32x4_t vt0 = vdupq_n_f32((float)t0);
            float32x4_t vnm = vdupq_n_f32((float)n_mean);
            float32x4_t vmtr = vdupq_n_f32((float)(M_tr + om));
            float32x4_t vars = vdupq_n_f32((float)a_rs);
            float32x4_t vci2 = vdupq_n_f32((float)cos_i2);
            float32x4_t vsi = vdupq_n_f32((float)sin_i);
            float32x4_t vkrv = vdupq_n_f32((float)krv);
            float32x4_t vgrv = vdupq_n_f32((float)grv);
            float32x4_t vf0 = vdupq_n_f32((float)f0);
            float32x4_t vplim = vdupq_n_f32((float)p_lim);
            float32x4_t vzero = vdupq_n_f32(0.0f);

            for (; j + 4u <= nt; j += 4u) {
                float32x4_t vt = vld1q_f32(times + j);
                float32x4_t ph = vfmaq_f32(vmtr, vnm, vsubq_f32(vt, vt0));
                if (vmaxvq_f32(vabsq_f32(ph)) > 1e5f) break;
                float32x4_t sp, cp;
                neon_sincos_f32x4(ph, &sp, &cp);
                float32x4_t zv = vmulq_f32(
                    vars, vsqrtq_f32(vfmaq_f32(vmulq_f32(cp, cp),
                                               vmulq_f32(sp, sp), vci2)));
                float32x4_t Zlos = vmulq_f32(sp, vsi);
                uint32x4_t in_tr = vandq_u32(vcgtq_f32(Zlos, vzero),
                                             vcltq_f32(zv, vplim));
                if (rout != NULL) {
                    float32x4_t rv = (krv != 0.0) ? vfmaq_f32(vgrv, vkrv, cp) : vgrv;
                    float32x4_t rvd = vsubq_f32(rv, rv);
                    if (vminvq_u32(vceqq_f32(rvd, vzero)) == 0u) {
                        fl |= CS_ST_NONFINITE;
                    }
                    vst1q_f32(rout + j, rv);
                }
                if (vmaxvq_u32(in_tr) == 0u) {
                    vst1q_f32(fout + j, vf0);
                    if (jb->chi2_out != NULL) {
                        for (uint32_t l = 0u; l < 4u; l++) {
                            double r = ((double)f0_f - (double)obs_f[j + l]) /
                                       (double)obs_s[j + l];
                            chi2_acc += r * r;
                        }
                    }
                    if (jb->want_stats) {
                        for (uint32_t l = 0u; l < 4u; l++) {
                            tot += f0;
                            ssq_add_d(&sc, &ss, f0);
                            if (f0 > pk) pk = f0;
                        }
                    }
                } else {
                    float z_arr[4], zlos_arr[4];
                    vst1q_f32(z_arr, zv);
                    vst1q_f32(zlos_arr, Zlos);
                    for (uint32_t l = 0u; l < 4u; l++) {
                        double flux = f0;
                        if (zlos_arr[l] > 0.0f && (double)z_arr[l] < p_lim) {
                            n_intr++;
                            flux = f0 * mandel_agol_quad_d((double)z_arr[l], p,
                                                           c0, c2, c4, inv_omega);
                        }
                        float ff = (float)flux;
                        if (!isfinite(ff)) fl |= CS_ST_NONFINITE;
                        fout[j + l] = ff;
                        if (jb->chi2_out != NULL) {
                            double r = ((double)ff - (double)obs_f[j + l]) /
                                       (double)obs_s[j + l];
                            chi2_acc += r * r;
                        }
                        if (jb->want_stats) {
                            tot += (double)ff;
                            ssq_add_d(&sc, &ss, (double)ff);
                            if (fabs((double)ff) > pk) pk = fabs((double)ff);
                        }
                    }
                }
            }
        }

        for (; j < nt; j++) {
            double dt = (double)times[j] - t0;
            double M = M_tr + n_mean * dt;
            M = remainder(M, CS_TWO_PI);
            double E = kepler_solve_d(M, ecc);
            double cE = cos(E), sE = sin(E);
            double omec = 1.0 - ecc * cE;
            double cnu = (cE - ecc) / omec;
            double snu = (sq1me2 * sE) / omec;
            double c_nw = cnu * cos_w - snu * sin_w;
            double s_nw = snu * cos_w + cnu * sin_w;
            if (rout != NULL) {
                double rv = grv + ((krv != 0.0) ? (krv * (c_nw + ecc * cos_w)) : 0.0);
                float rvf = (float)rv;
                if (!isfinite(rvf)) fl |= CS_ST_NONFINITE;
                rout[j] = rvf;
            }
            double r_orb = a_rs * omec;
            double Zlos = r_orb * s_nw * sin_i;
            double flux = f0;
            if (Zlos > 0.0) {
                double z = r_orb * sqrt(c_nw * c_nw + s_nw * s_nw * cos_i2);
                if (z < p_lim) {
                    n_intr++;
                    flux = f0 * mandel_agol_quad_d(z, p, c0, c2, c4, inv_omega);
                }
            }
            float ff = (float)flux;
            if (!isfinite(ff)) fl |= CS_ST_NONFINITE;
            fout[j] = ff;
            if (jb->chi2_out != NULL) {
                double r = ((double)ff - (double)obs_f[j]) / (double)obs_s[j];
                chi2_acc += r * r;
            }
            if (jb->want_stats) {
                tot += (double)ff;
                ssq_add_d(&sc, &ss, (double)ff);
                if (fabs((double)ff) > pk) pk = fabs((double)ff);
            }
        }
        if (jb->chi2_out != NULL) {
            float c2f = (float)chi2_acc;
            if (!isfinite(c2f)) fl |= CS_ST_NONFINITE;
            jb->chi2_out[m] = c2f;
            if (jb->want_stats) aux += (double)c2f;
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&jb->status_flags, fl, memory_order_relaxed);
    jb->part_tot[tid] = tot;
    jb->part_aux[tid] = aux;
    jb->part_sc[tid] = sc;
    jb->part_ss[tid] = ss;
    jb->part_pk[tid] = pk;
    jb->part_intr[tid] = n_intr;
}

BM_COSMO_HIDDEN bm_status bm_cosmo_cpu_transit_range(
    const float *models_in, const float *times_in, const float *obs_flux_in,
    const float *obs_sigma_in, float *flux_out, float *rv_out, float *chi2_out,
    const bm_cosmo_transit_params *params, uint32_t m0, uint32_t m1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *intr_out)
{
    const uint32_t nt = params->n_times;
    uint32_t tfl = 0u;
    if (!scan_finite_f32(times_in, nt)) tfl |= CS_ST_NONFINITE;
    if (chi2_out != NULL) {
        if (!scan_finite_f32(obs_flux_in, nt)) tfl |= CS_ST_NONFINITE;
        for (uint32_t j = 0u; j < nt; j++) {
            if (!isfinite(obs_sigma_in[j])) tfl |= CS_ST_NONFINITE;
            else if (!check_pos_f32(obs_sigma_in[j])) tfl |= CS_ST_RANGE;
        }
    }
    if ((tfl & CS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((tfl & CS_ST_RANGE) != 0u) {
        if (!scan_finite_f32(models_in + (size_t)m0 * 12u,
                             (size_t)(m1 - m0) * 12u)) {
            return BM_ERR_NONFINITE;
        }
        return BM_ERR_RANGE;
    }

    int want_stats = (tot_out != NULL);
    transit_job jb;
    memset(&jb, 0, sizeof jb);
    jb.models_in = models_in;
    jb.times_in = times_in;
    jb.obs_flux_in = obs_flux_in;
    jb.obs_sigma_in = obs_sigma_in;
    jb.flux_out = flux_out;
    jb.rv_out = rv_out;
    jb.chi2_out = chi2_out;
    jb.m0 = m0;
    jb.m1 = m1;
    jb.nt = nt;
    jb.want_stats = want_stats;
    atomic_init(&jb.status_flags, 0u);

    uint32_t parts = resolve_threads(params->threads, m1 - m0, 8u);
    cs_pool_run(transit_worker, &jb, parts);

    uint32_t fl = atomic_load_explicit(&jb.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t intr = 0u;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += jb.part_tot[t];
            aux += jb.part_aux[t];
            ssq_merge_d(&sc, &ss, jb.part_sc[t], jb.part_ss[t]);
            if (jb.part_pk[t] > pk) pk = jb.part_pk[t];
            intr += jb.part_intr[t];
        }
        *tot_out = tot;
        if (aux_out) *aux_out = aux;
        if (sc_out) *sc_out = sc;
        if (ss_out) *ss_out = ss;
        if (pk_out) *pk_out = pk;
        if (intr_out) *intr_out = intr;
    }
    return BM_OK;
}

bm_status bm_cpu_cosmo_transit_f32(const float *models_in,
                                   const float *times_in,
                                   const float *obs_flux_in,
                                   const float *obs_sigma_in, float *flux_out,
                                   float *rv_out, float *chi2_out,
                                   const bm_cosmo_transit_params *params,
                                   bm_cosmo_info *info)
{
    bm_status st = bm_cosmo_transit_params_check(params);
    if (st != BM_OK) return st;
    if (models_in == NULL || times_in == NULL || flux_out == NULL) {
        return BM_ERR_ARG;
    }
    if (chi2_out != NULL && (obs_flux_in == NULL || obs_sigma_in == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t nm = params->n_models, nt = params->n_times;
    const cs_ptr_range ins[4] = {
        {models_in, nm * 12u * sizeof(float)},
        {times_in, nt * sizeof(float)},
        {obs_flux_in, chi2_out ? nt * sizeof(float) : 0u},
        {obs_sigma_in, chi2_out ? nt * sizeof(float) : 0u},
    };
    const cs_ptr_range outs[3] = {
        {flux_out, nm * nt * sizeof(float)},
        {rv_out, rv_out ? nm * nt * sizeof(float) : 0u},
        {chi2_out, chi2_out ? nm * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t intr = 0u;
    st = bm_cosmo_cpu_transit_range(
        models_in, times_in, obs_flux_in, obs_sigma_in, flux_out, rv_out,
        chi2_out, params, 0u, params->n_models, info ? &tot : NULL,
        info ? &aux : NULL, info ? &sc : NULL, info ? &ss : NULL,
        info ? &pk : NULL, info ? &intr : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_models;
        info->iterations = params->n_times;
        info->counts[0] = intr;
        double denom = (double)nm * (double)nt;
        info->total_value = tot / denom;
        info->aux_value = chi2_out ? (aux / (double)nm) : 0.0;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / denom) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: 3D Particle-Mesh (PM) Cosmological N-Body Gravity & KDK Leapfrog
// ---------------------------------------------------------------------------

// Shared host helper (used by both CPU and Metal GPU) for exact comoving KDK
// kick/drift weights via 8-point Gauss-Legendre quadrature over each step.
static const double k_gl8_x[8] = {
    -0.96028985649753623168, -0.79666647741362673959,
    -0.52553240991632898582, -0.18343464249564980494,
     0.18343464249564980494,  0.52553240991632898582,
     0.79666647741362673959,  0.96028985649753623168
};
static const double k_gl8_w[8] = {
     0.10122853629037625915,  0.22238103445337447054,
     0.31370664587788728734,  0.36268378337836198297,
     0.36268378337836198297,  0.31370664587788728734,
     0.22238103445337447054,  0.10122853629037625915
};

static double pm3d_h_of_a(double a, double om, double ode, double h0)
{
    double ok = 1.0 - om - ode;
    double e2 = (om / (a * a * a)) + (ok / (a * a)) + ode;
    return h0 * sqrt(e2 > 1e-30 ? e2 : 1e-30);
}

static double pm3d_int_kick(double a0, double a1, double om, double ode,
                            double h0)
{
    double mid = 0.5 * (a0 + a1), half = 0.5 * (a1 - a0);
    double s = 0.0;
    for (int q = 0; q < 8; q++) {
        double a = mid + half * k_gl8_x[q];
        double H = pm3d_h_of_a(a, om, ode, h0);
        s += k_gl8_w[q] / (a * a * H);
    }
    return 1.5 * om * h0 * h0 * half * s;
}

static double pm3d_int_drift(double a0, double a1, double om, double ode,
                             double h0)
{
    double mid = 0.5 * (a0 + a1), half = 0.5 * (a1 - a0);
    double s = 0.0;
    for (int q = 0; q < 8; q++) {
        double a = mid + half * k_gl8_x[q];
        double H = pm3d_h_of_a(a, om, ode, h0);
        s += k_gl8_w[q] / (a * a * a * H);
    }
    return half * s;
}

// Computes fused KDK schedule:
//   kick[0]      = K(a_0, a_{1/2})
//   kick[s]      = K(a_{s-1/2}, a_{s+1/2})  for 1 <= s < n_steps
//   kick[n_steps]= K(a_{n_steps-1/2}, a_{n_steps})
//   drift[s]     = D(a_s, a_{s+1})          for 0 <= s < n_steps
BM_COSMO_HIDDEN void bm_cosmo_pm3d_kdk_schedule(
    const bm_cosmo_pm3d_params *p, float *kick_out, float *drift_out)
{
    const uint32_t ns = p->n_steps;
    const double a0 = (double)p->a_start;
    const double a1 = (double)p->a_end;
    const double da = (a1 - a0) / (double)ns;
    const double om = (double)p->omega_m;
    const double ode = (double)p->omega_de;
    const double h0 = (double)p->h0;

    for (uint32_t s = 0u; s < ns; s++) {
        double as = a0 + (double)s * da;
        double an = (s + 1u == ns) ? a1 : (a0 + (double)(s + 1u) * da);
        drift_out[s] = (float)pm3d_int_drift(as, an, om, ode, h0);
    }
    kick_out[0] = (float)pm3d_int_kick(a0, a0 + 0.5 * da, om, ode, h0);
    for (uint32_t s = 1u; s < ns; s++) {
        double am0 = a0 + ((double)s - 0.5) * da;
        double am1 = a0 + ((double)s + 0.5) * da;
        kick_out[s] = (float)pm3d_int_kick(am0, am1, om, ode, h0);
    }
    kick_out[ns] = (float)pm3d_int_kick(a1 - 0.5 * da, a1, om, ode, h0);
}

// Custom Apple-free 1D in-place radix-2/4 Cooley-Tukey C2C FFT for N <= 128
static void cpu_fft1d_c2c(float *re, float *im, uint32_t n, int inv)
{
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t bit = n >> 1u;
        while ((j & bit) != 0u) {
            j ^= bit;
            bit >>= 1u;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const double sgn = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        double ang = sgn * CS_TWO_PI / (double)len;
        float wr_step = (float)cos(ang), wi_step = (float)sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (uint32_t k = 0u; k < half; k++) {
                uint32_t u = i + k, v = u + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                float nwr = wr * wr_step - wi * wi_step;
                wi = wr * wi_step + wi * wr_step;
                wr = nwr;
            }
        }
    }
}

typedef struct pm3d_fft_job {
    float *rgrid;
    float *cre;
    float *cim;
    const float *k1d;
    uint32_t n;
    uint32_t nh;
    float inv_rho_bar;
    float inv_n3;
    int inv;
} pm3d_fft_job;

static void pm3d_r2c_x_worker(void *raw, uint32_t tid, uint32_t parts)
{
    pm3d_fft_job *jb = (pm3d_fft_job *)raw;
    const uint32_t n = jb->n, nh = jb->nh, m = n >> 1u, mh = m >> 1u;
    const uint32_t total_rows = n * n;
    const uint32_t lo = (uint32_t)(((uint64_t)total_rows * tid) / parts);
    const uint32_t hi = (uint32_t)(((uint64_t)total_rows * (tid + 1u)) / parts);
    float re[64], im[64];
    float tw_r[64], tw_i[64];
    for (uint32_t k = 0u; k < mh; k++) {
        double a = -CS_TWO_PI * (double)k / (double)n;
        tw_r[k] = (float)cos(a);
        tw_i[k] = (float)sin(a);
    }
    for (uint32_t row = lo; row < hi; row++) {
        const float *src = jb->rgrid + (size_t)row * n;
        for (uint32_t j = 0u; j < m; j++) {
            re[j] = src[2u * j] * jb->inv_rho_bar - 1.0f;
            im[j] = src[2u * j + 1u] * jb->inv_rho_bar - 1.0f;
        }
        cpu_fft1d_c2c(re, im, m, 0);
        float *or_p = jb->cre + (size_t)row * nh;
        float *oi_p = jb->cim + (size_t)row * nh;
        or_p[0] = re[0] + im[0]; oi_p[0] = 0.0f;
        or_p[m] = re[0] - im[0]; oi_p[m] = 0.0f;
        if (mh > 0u) { or_p[mh] = re[mh]; oi_p[mh] = -im[mh]; }
        for (uint32_t k = 1u; k < mh; k++) {
            uint32_t mk = m - k;
            float er = 0.5f * (re[k] + re[mk]), ei = 0.5f * (im[k] - im[mk]);
            float or0 = 0.5f * (im[k] + im[mk]), oi0 = 0.5f * (re[mk] - re[k]);
            float wr = tw_r[k] * or0 - tw_i[k] * oi0;
            float wi = tw_r[k] * oi0 + tw_i[k] * or0;
            or_p[k] = er + wr;  oi_p[k] = ei + wi;
            or_p[mk] = er - wr; oi_p[mk] = -(ei - wi);
        }
    }
}

static void pm3d_fft_y_worker(void *raw, uint32_t tid, uint32_t parts)
{
    pm3d_fft_job *jb = (pm3d_fft_job *)raw;
    const uint32_t n = jb->n, nh = jb->nh;
    const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / parts);
    const uint32_t hi = (uint32_t)(((uint64_t)n * (tid + 1u)) / parts);
    float re[128], im[128];
    for (uint32_t z = lo; z < hi; z++) {
        size_t zoff = (size_t)z * n * nh;
        for (uint32_t kx = 0u; kx < nh; kx++) {
            for (uint32_t y = 0u; y < n; y++) {
                size_t idx = zoff + (size_t)y * nh + kx;
                re[y] = jb->cre[idx];
                im[y] = jb->cim[idx];
            }
            cpu_fft1d_c2c(re, im, n, jb->inv);
            for (uint32_t y = 0u; y < n; y++) {
                size_t idx = zoff + (size_t)y * nh + kx;
                jb->cre[idx] = re[y];
                jb->cim[idx] = im[y];
            }
        }
    }
}

static void pm3d_fft_z_poisson_worker(void *raw, uint32_t tid, uint32_t parts)
{
    pm3d_fft_job *jb = (pm3d_fft_job *)raw;
    const uint32_t n = jb->n, nh = jb->nh;
    const uint32_t pens = n * nh;
    const uint32_t lo = (uint32_t)(((uint64_t)pens * tid) / parts);
    const uint32_t hi = (uint32_t)(((uint64_t)pens * (tid + 1u)) / parts);
    const size_t plane = (size_t)n * nh;
    float re[128], im[128];
    for (uint32_t pen = lo; pen < hi; pen++) {
        uint32_t ky = pen / nh, kx = pen - ky * nh;
        float kxy = jb->k1d[kx] + jb->k1d[ky];
        for (uint32_t z = 0u; z < n; z++) {
            size_t idx = (size_t)z * plane + pen;
            re[z] = jb->cre[idx];
            im[z] = jb->cim[idx];
        }
        cpu_fft1d_c2c(re, im, n, 0);
        for (uint32_t kz = 0u; kz < n; kz++) {
            float k2 = kxy + jb->k1d[kz];
            float g = (kx == 0u && ky == 0u && kz == 0u) ? 0.0f : (-1.0f / k2);
            re[kz] *= g;
            im[kz] *= g;
        }
        cpu_fft1d_c2c(re, im, n, 1);
        for (uint32_t z = 0u; z < n; z++) {
            size_t idx = (size_t)z * plane + pen;
            jb->cre[idx] = re[z];
            jb->cim[idx] = im[z];
        }
    }
}

static void pm3d_c2r_x_worker(void *raw, uint32_t tid, uint32_t parts)
{
    pm3d_fft_job *jb = (pm3d_fft_job *)raw;
    const uint32_t n = jb->n, nh = jb->nh, m = n >> 1u, mh = m >> 1u;
    const uint32_t total_rows = n * n;
    const uint32_t lo = (uint32_t)(((uint64_t)total_rows * tid) / parts);
    const uint32_t hi = (uint32_t)(((uint64_t)total_rows * (tid + 1u)) / parts);
    float re[64], im[64];
    float tw_r[64], tw_i[64];
    for (uint32_t k = 0u; k < mh; k++) {
        double a = -CS_TWO_PI * (double)k / (double)n;
        tw_r[k] = (float)cos(a);
        tw_i[k] = (float)sin(a);
    }
    const float sc = jb->inv_n3;
    for (uint32_t row = lo; row < hi; row++) {
        const float *ir_p = jb->cre + (size_t)row * nh;
        const float *ii_p = jb->cim + (size_t)row * nh;
        re[0] = ir_p[0] + ir_p[m];
        im[0] = ir_p[0] - ir_p[m];
        if (mh > 0u) { re[mh] = 2.0f * ir_p[mh]; im[mh] = -2.0f * ii_p[mh]; }
        for (uint32_t k = 1u; k < mh; k++) {
            uint32_t mk = m - k;
            float ar = ir_p[k], ai = ii_p[k], br = ir_p[mk], bi = ii_p[mk];
            float er = ar + br, ei = ai - bi;
            float dr = ar - br, di = ai + bi;
            float or0 = tw_r[k] * dr + tw_i[k] * di;
            float oi0 = tw_r[k] * di - tw_i[k] * dr;
            re[k] = er - oi0;  im[k] = ei + or0;
            re[mk] = er + oi0; im[mk] = -ei + or0;
        }
        cpu_fft1d_c2c(re, im, m, 1);
        float *dst = jb->rgrid + (size_t)row * n;
        for (uint32_t j = 0u; j < m; j++) {
            dst[2u * j] = re[j] * sc;
            dst[2u * j + 1u] = im[j] * sc;
        }
    }
}

typedef struct pm3d_grad_job {
    const float *phi;
    float *force4; // [N^3, 4] {gx, gy, gz, 0}
    uint32_t n;
    uint32_t fd_order;
    float inv_dx;
} pm3d_grad_job;

static void pm3d_grad_worker(void *raw, uint32_t tid, uint32_t parts)
{
    pm3d_grad_job *jb = (pm3d_grad_job *)raw;
    const uint32_t n = jb->n, mask = n - 1u;
    const size_t plane = (size_t)n * n;
    const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / parts);
    const uint32_t hi = (uint32_t)(((uint64_t)n * (tid + 1u)) / parts);
    const float *phi = jb->phi;
    float *f4 = jb->force4;

    if (jb->fd_order == 2u) {
        const float c1 = -0.5f * jb->inv_dx;
        for (uint32_t z = lo; z < hi; z++) {
            uint32_t zm = (z - 1u) & mask, zp = (z + 1u) & mask;
            size_t zb = (size_t)z * plane, zmb = (size_t)zm * plane,
                   zpb = (size_t)zp * plane;
            for (uint32_t y = 0u; y < n; y++) {
                uint32_t ym = (y - 1u) & mask, yp = (y + 1u) & mask;
                size_t yb = zb + (size_t)y * n;
                size_t ymb = zb + (size_t)ym * n, ypb = zb + (size_t)yp * n;
                size_t zmy = zmb + (size_t)y * n, zpy = zpb + (size_t)y * n;
                for (uint32_t x = 0u; x < n; x++) {
                    uint32_t xm = (x - 1u) & mask, xp = (x + 1u) & mask;
                    size_t idx = yb + x;
                    f4[idx * 4u + 0u] = c1 * (phi[yb + xp] - phi[yb + xm]);
                    f4[idx * 4u + 1u] = c1 * (phi[ypb + x] - phi[ymb + x]);
                    f4[idx * 4u + 2u] = c1 * (phi[zpy + x] - phi[zmy + x]);
                    f4[idx * 4u + 3u] = 0.0f;
                }
            }
        }
    } else {
        const float c1 = -(1.0f / 12.0f) * jb->inv_dx;
        for (uint32_t z = lo; z < hi; z++) {
            uint32_t zm2 = (z - 2u) & mask, zm1 = (z - 1u) & mask;
            uint32_t zp1 = (z + 1u) & mask, zp2 = (z + 2u) & mask;
            size_t zb = (size_t)z * plane;
            size_t zm2b = (size_t)zm2 * plane, zm1b = (size_t)zm1 * plane;
            size_t zp1b = (size_t)zp1 * plane, zp2b = (size_t)zp2 * plane;
            for (uint32_t y = 0u; y < n; y++) {
                uint32_t ym2 = (y - 2u) & mask, ym1 = (y - 1u) & mask;
                uint32_t yp1 = (y + 1u) & mask, yp2 = (y + 2u) & mask;
                size_t yb = zb + (size_t)y * n;
                size_t ym2b = zb + (size_t)ym2 * n, ym1b = zb + (size_t)ym1 * n;
                size_t yp1b = zb + (size_t)yp1 * n, yp2b = zb + (size_t)yp2 * n;
                size_t yoff = (size_t)y * n;
                for (uint32_t x = 0u; x < n; x++) {
                    uint32_t xm2 = (x - 2u) & mask, xm1 = (x - 1u) & mask;
                    uint32_t xp1 = (x + 1u) & mask, xp2 = (x + 2u) & mask;
                    size_t idx = yb + x;
                    float gx = -phi[yb + xp2] + 8.0f * phi[yb + xp1] -
                               8.0f * phi[yb + xm1] + phi[yb + xm2];
                    float gy = -phi[yp2b + x] + 8.0f * phi[yp1b + x] -
                               8.0f * phi[ym1b + x] + phi[ym2b + x];
                    float gz = -phi[zp2b + yoff + x] + 8.0f * phi[zp1b + yoff + x] -
                               8.0f * phi[zm1b + yoff + x] + phi[zm2b + yoff + x];
                    f4[idx * 4u + 0u] = c1 * gx;
                    f4[idx * 4u + 1u] = c1 * gy;
                    f4[idx * 4u + 2u] = c1 * gz;
                    f4[idx * 4u + 3u] = 0.0f;
                }
            }
        }
    }
}

typedef struct pm3d_push_job {
    float *pos4;
    float *vel3;
    const float *force4;
    uint32_t n_particles;
    uint32_t n;
    float box_size;
    float inv_dx;
    float kick_w;
    float drift_w;
    int do_drift;
    _Atomic uint32_t status_flags;
} pm3d_push_job;

static inline float wrap_box_f32(float x, float L)
{
    float s = x - L * floorf(x / L);
    if (s < 0.0f) s += L;
    if (s >= L) s = 0.0f;
    return s;
}

static void pm3d_push_worker(void *raw, uint32_t tid, uint32_t parts)
{
    pm3d_push_job *jb = (pm3d_push_job *)raw;
    const uint32_t lo = (uint32_t)(((uint64_t)jb->n_particles * tid) / parts);
    const uint32_t hi = (uint32_t)(((uint64_t)jb->n_particles * (tid + 1u)) / parts);
    const uint32_t n = jb->n, mask = n - 1u;
    const size_t plane = (size_t)n * n;
    const float L = jb->box_size, inv_dx = jb->inv_dx;
    const float kw = jb->kick_w, dw = jb->drift_w;
    const int do_drift = jb->do_drift;
    const float *f4 = jb->force4;
    float *pos = jb->pos4;
    float *vel = jb->vel3;
    uint32_t fl = 0u;

    for (uint32_t i = lo; i < hi; i++) {
        float px = pos[4u * i + 0u];
        float py = pos[4u * i + 1u];
        float pz = pos[4u * i + 2u];
        float gx_c = px * inv_dx;
        float gy_c = py * inv_dx;
        float gz_c = pz * inv_dx;
        int ix0 = (int)floorf(gx_c);
        int iy0 = (int)floorf(gy_c);
        int iz0 = (int)floorf(gz_c);
        float fx = gx_c - (float)ix0;
        float fy = gy_c - (float)iy0;
        float fz = gz_c - (float)iz0;
        float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;
        uint32_t x0 = (uint32_t)ix0 & mask, x1 = (x0 + 1u) & mask;
        uint32_t y0 = (uint32_t)iy0 & mask, y1 = (y0 + 1u) & mask;
        uint32_t z0 = (uint32_t)iz0 & mask, z1 = (z0 + 1u) & mask;

        size_t i000 = (size_t)z0 * plane + (size_t)y0 * n + x0;
        size_t i100 = (size_t)z0 * plane + (size_t)y0 * n + x1;
        size_t i010 = (size_t)z0 * plane + (size_t)y1 * n + x0;
        size_t i110 = (size_t)z0 * plane + (size_t)y1 * n + x1;
        size_t i001 = (size_t)z1 * plane + (size_t)y0 * n + x0;
        size_t i101 = (size_t)z1 * plane + (size_t)y0 * n + x1;
        size_t i011 = (size_t)z1 * plane + (size_t)y1 * n + x0;
        size_t i111 = (size_t)z1 * plane + (size_t)y1 * n + x1;

        float32x4_t acc = vmulq_n_f32(vld1q_f32(f4 + i000 * 4u), wx0 * wy0 * wz0);
        acc = vfmaq_n_f32(acc, vld1q_f32(f4 + i100 * 4u), fx * wy0 * wz0);
        acc = vfmaq_n_f32(acc, vld1q_f32(f4 + i010 * 4u), wx0 * fy * wz0);
        acc = vfmaq_n_f32(acc, vld1q_f32(f4 + i110 * 4u), fx * fy * wz0);
        acc = vfmaq_n_f32(acc, vld1q_f32(f4 + i001 * 4u), wx0 * wy0 * fz);
        acc = vfmaq_n_f32(acc, vld1q_f32(f4 + i101 * 4u), fx * wy0 * fz);
        acc = vfmaq_n_f32(acc, vld1q_f32(f4 + i011 * 4u), wx0 * fy * fz);
        acc = vfmaq_n_f32(acc, vld1q_f32(f4 + i111 * 4u), fx * fy * fz);

        float fv[4];
        vst1q_f32(fv, acc);
        float vx = vel[3u * i + 0u] + kw * fv[0];
        float vy = vel[3u * i + 1u] + kw * fv[1];
        float vz = vel[3u * i + 2u] + kw * fv[2];
        if (!isfinite(vx) || !isfinite(vy) || !isfinite(vz)) fl |= CS_ST_NONFINITE;
        vel[3u * i + 0u] = vx;
        vel[3u * i + 1u] = vy;
        vel[3u * i + 2u] = vz;
        if (do_drift) {
            float nx = px + dw * vx;
            float ny = py + dw * vy;
            float nz = pz + dw * vz;
            if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz)) {
                fl |= CS_ST_NONFINITE;
            } else {
                pos[4u * i + 0u] = wrap_box_f32(nx, L);
                pos[4u * i + 1u] = wrap_box_f32(ny, L);
                pos[4u * i + 2u] = wrap_box_f32(nz, L);
            }
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&jb->status_flags, fl, memory_order_relaxed);
}

static void pm3d_cic_deposit_cpu(const float *pos4, uint32_t np, uint32_t n,
                                 float inv_dx, float inv_cell_vol,
                                 float *rho_grid)
{
    const size_t n3 = (size_t)n * n * n;
    const size_t plane = (size_t)n * n;
    const uint32_t mask = n - 1u;
    memset(rho_grid, 0, n3 * sizeof(float));
    for (uint32_t i = 0u; i < np; i++) {
        float gx = pos4[4u * i + 0u] * inv_dx;
        float gy = pos4[4u * i + 1u] * inv_dx;
        float gz = pos4[4u * i + 2u] * inv_dx;
        float m = pos4[4u * i + 3u] * inv_cell_vol;
        int ix0 = (int)floorf(gx), iy0 = (int)floorf(gy), iz0 = (int)floorf(gz);
        float fx = gx - (float)ix0, fy = gy - (float)iy0, fz = gz - (float)iz0;
        float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;
        uint32_t x0 = (uint32_t)ix0 & mask, x1 = (x0 + 1u) & mask;
        uint32_t y0 = (uint32_t)iy0 & mask, y1 = (y0 + 1u) & mask;
        uint32_t z0 = (uint32_t)iz0 & mask, z1 = (z0 + 1u) & mask;
        size_t z0p = (size_t)z0 * plane, z1p = (size_t)z1 * plane;
        size_t y0n = (size_t)y0 * n, y1n = (size_t)y1 * n;
        rho_grid[z0p + y0n + x0] += m * wx0 * wy0 * wz0;
        rho_grid[z0p + y0n + x1] += m * fx * wy0 * wz0;
        rho_grid[z0p + y1n + x0] += m * wx0 * fy * wz0;
        rho_grid[z0p + y1n + x1] += m * fx * fy * wz0;
        rho_grid[z1p + y0n + x0] += m * wx0 * wy0 * fz;
        rho_grid[z1p + y0n + x1] += m * fx * wy0 * fz;
        rho_grid[z1p + y1n + x0] += m * wx0 * fy * fz;
        rho_grid[z1p + y1n + x1] += m * fx * fy * fz;
    }
}

bm_status bm_cpu_cosmo_pm3d_f32(const float *pos_mass_in, const float *vel_in,
                                float *pos_mass_out, float *vel_out,
                                float *rho_out, float *phi_out,
                                const bm_cosmo_pm3d_params *params,
                                bm_cosmo_info *info)
{
    bm_status st = bm_cosmo_pm3d_params_check(params);
    if (st != BM_OK) return st;
    if (pos_mass_in == NULL || vel_in == NULL || pos_mass_out == NULL ||
        vel_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = params->grid_n;
    const uint32_t nh = (n >> 1u) + 1u;
    const uint32_t np = params->n_particles;
    const size_t n3 = (size_t)n * n * n;
    const cs_ptr_range ins[2] = {
        {pos_mass_in, (size_t)np * 4u * sizeof(float)},
        {vel_in, (size_t)np * 3u * sizeof(float)},
    };
    const cs_ptr_range outs[4] = {
        {pos_mass_out, (size_t)np * 4u * sizeof(float)},
        {vel_out, (size_t)np * 3u * sizeof(float)},
        {rho_out, rho_out ? n3 * sizeof(float) : 0u},
        {phi_out, phi_out ? n3 * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    // Validate all particle positions, masses > 0, and velocities (NONFINITE > RANGE)
    uint32_t vfl = 0u;
    double m_tot = 0.0;
    const float L = params->box_size;
    for (uint32_t i = 0u; i < np; i++) {
        float px = pos_mass_in[4u * i + 0u];
        float py = pos_mass_in[4u * i + 1u];
        float pz = pos_mass_in[4u * i + 2u];
        float pm = pos_mass_in[4u * i + 3u];
        float vx = vel_in[3u * i + 0u];
        float vy = vel_in[3u * i + 1u];
        float vz = vel_in[3u * i + 2u];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(pm) ||
            !isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
            vfl |= CS_ST_NONFINITE;
        } else if (!check_pos_f32(pm)) {
            vfl |= CS_ST_RANGE;
        } else {
            m_tot += (double)pm;
            pos_mass_out[4u * i + 0u] = wrap_box_f32(px, L);
            pos_mass_out[4u * i + 1u] = wrap_box_f32(py, L);
            pos_mass_out[4u * i + 2u] = wrap_box_f32(pz, L);
            pos_mass_out[4u * i + 3u] = pm;
            vel_out[3u * i + 0u] = vx;
            vel_out[3u * i + 1u] = vy;
            vel_out[3u * i + 2u] = vz;
        }
    }
    if (vfl != 0u) return flags_to_status(vfl);
    double dx_d = (double)L / (double)n;
    double vol_box = (double)L * (double)L * (double)L;
    double rho_bar = m_tot / vol_box;
    if (!isfinite(rho_bar) || !(rho_bar >= (double)FLT_MIN) ||
        !isfinite(1.0f / (float)rho_bar)) {
        return BM_ERR_RANGE;
    }

    // Allocate scratch buffers via TLS arena
    const size_t spec_n = (size_t)n * n * nh;
    int s_rho = -1, s_cre = -1, s_cim = -1, s_f4 = -1;
    float *rgrid = (float *)cs_scratch_alloc(n3 * sizeof(float), &s_rho);
    float *cre = (float *)cs_scratch_alloc(spec_n * sizeof(float), &s_cre);
    float *cim = (float *)cs_scratch_alloc(spec_n * sizeof(float), &s_cim);
    float *force4 = (float *)cs_scratch_alloc(n3 * 4u * sizeof(float), &s_f4);
    if (!rgrid || !cre || !cim || !force4) {
        cs_scratch_free(rgrid, s_rho);
        cs_scratch_free(cre, s_cre);
        cs_scratch_free(cim, s_cim);
        cs_scratch_free(force4, s_f4);
        return BM_ERR_MEMORY;
    }

    // Precompute 1D discrete Laplacian eigenvalues matching fd_order
    float k1d[128];
    const double inv_dx2 = 1.0 / (dx_d * dx_d);
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t km = (k <= (n >> 1u)) ? k : (n - k);
        double s = sin(CS_PI * (double)km / (double)n);
        double s2 = s * s;
        if (params->fd_order == 2u) {
            k1d[k] = (float)(4.0 * s2 * inv_dx2);
        } else {
            k1d[k] = (float)((4.0 * s2 + (4.0 / 3.0) * s2 * s2) * inv_dx2);
        }
    }

    float kick_w[BM_COSMO_MAX_PM3D_STEPS + 1u];
    float drift_w[BM_COSMO_MAX_PM3D_STEPS];
    bm_cosmo_pm3d_kdk_schedule(params, kick_w, drift_w);

    const float inv_dx = (float)(1.0 / dx_d);
    const float inv_cell_vol = (float)(1.0 / (dx_d * dx_d * dx_d));
    const float inv_rho_bar = (float)(1.0 / rho_bar);
    const float inv_n3 = 1.0f / (float)n3;
    const uint32_t parts_grid = resolve_threads(params->threads, n, 2u);
    const uint32_t parts_part = resolve_threads(params->threads, np, 256u);

    pm3d_fft_job fjb;
    fjb.rgrid = rgrid;
    fjb.cre = cre;
    fjb.cim = cim;
    fjb.k1d = k1d;
    fjb.n = n;
    fjb.nh = nh;
    fjb.inv_rho_bar = inv_rho_bar;
    fjb.inv_n3 = inv_n3;

    pm3d_grad_job gjb = {rgrid, force4, n, params->fd_order, inv_dx};
    pm3d_push_job pjb;
    pjb.pos4 = pos_mass_out;
    pjb.vel3 = vel_out;
    pjb.force4 = force4;
    pjb.n_particles = np;
    pjb.n = n;
    pjb.box_size = L;
    pjb.inv_dx = inv_dx;
    atomic_init(&pjb.status_flags, 0u);

    const uint32_t n_steps = params->n_steps;
    for (uint32_t s = 0u; s <= n_steps; s++) {
        // 1. CIC deposition of current particle positions -> physical density rho
        pm3d_cic_deposit_cpu(pos_mass_out, np, n, inv_dx, inv_cell_vol, rgrid);
        if (s == n_steps && rho_out != NULL) {
            if (!scan_finite_f32(rgrid, n3)) {
                atomic_fetch_or_explicit(&pjb.status_flags, CS_ST_NONFINITE,
                                         memory_order_relaxed);
            }
            memcpy(rho_out, rgrid, n3 * sizeof(float));
        }
        // 2. 3D R2C/C2R FFT gravitational Poisson solve -> tilde_Phi in rgrid
        cs_pool_run(pm3d_r2c_x_worker, &fjb, parts_grid);
        fjb.inv = 0;
        cs_pool_run(pm3d_fft_y_worker, &fjb, parts_grid);
        cs_pool_run(pm3d_fft_z_poisson_worker, &fjb, parts_grid);
        fjb.inv = 1;
        cs_pool_run(pm3d_fft_y_worker, &fjb, parts_grid);
        cs_pool_run(pm3d_c2r_x_worker, &fjb, parts_grid);

        if (s == n_steps && phi_out != NULL) {
            const float phi_scale =
                (float)((1.5 * (double)params->omega_m * (double)params->h0 *
                         (double)params->h0) /
                        (double)params->a_end);
            int phi_nf = !isfinite(phi_scale);
            for (size_t i = 0u; i < n3; i++) {
                float pv = rgrid[i] * phi_scale;
                if (!isfinite(pv)) phi_nf = 1;
                phi_out[i] = pv;
            }
            if (phi_nf) {
                atomic_fetch_or_explicit(&pjb.status_flags, CS_ST_NONFINITE,
                                         memory_order_relaxed);
            }
        }
        // 3. 2nd/4th-order FD force grid g = -grad(tilde_Phi)
        cs_pool_run(pm3d_grad_worker, &gjb, parts_grid);
        // 4. Symplectic KDK Kick (+ Drift for s < n_steps)
        pjb.kick_w = kick_w[s];
        pjb.drift_w = (s < n_steps) ? drift_w[s] : 0.0f;
        pjb.do_drift = (s < n_steps) ? 1 : 0;
        cs_pool_run(pm3d_push_worker, &pjb, parts_part);
        if (atomic_load_explicit(&pjb.status_flags, memory_order_relaxed) != 0u) {
            break;
        }
    }

    uint32_t fl = atomic_load_explicit(&pjb.status_flags, memory_order_relaxed);
    cs_scratch_free(rgrid, s_rho);
    cs_scratch_free(cre, s_cre);
    cs_scratch_free(cim, s_cim);
    cs_scratch_free(force4, s_f4);
    if (fl != 0u) return flags_to_status(fl);

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = np;
        info->iterations = n_steps;
        info->counts[0] = n;
        double ke = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < np; i++) {
            double pm = (double)pos_mass_out[4u * i + 3u];
            double vx = (double)vel_out[3u * i + 0u];
            double vy = (double)vel_out[3u * i + 1u];
            double vz = (double)vel_out[3u * i + 2u];
            ke += 0.5 * pm * (vx * vx + vy * vy + vz * vz);
            ssq_add_d(&sc, &ss, vx);
            ssq_add_d(&sc, &ss, vy);
            ssq_add_d(&sc, &ss, vz);
            if (fabs(vx) > pk) pk = fabs(vx);
            if (fabs(vy) > pk) pk = fabs(vy);
            if (fabs(vz) > pk) pk = fabs(vz);
        }
        info->total_value = m_tot;
        info->aux_value = ke;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / (3.0 * (double)np)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Gravitational Lensing (POINT / SIE / NFW + External Shear)
// ---------------------------------------------------------------------------

typedef struct cs_lens_pre {
    uint32_t type;
    float x0, y0;
    float strength; // theta_E (POINT/SIE) or kappa_s (NFW)
    float scale;    // r_c (POINT), q (SIE), theta_s (NFW)
    float core;     // s_c (SIE)
    float cphi, sphi, c2phi, s2phi;
    float qprime, b_sie; // SIE precomputed sqrt(1 - q^2) and theta_E * sqrt(q)
} cs_lens_pre;

static inline void nfw_eval_d(double x, double ks, double *g_over_x2,
                              double *kap_out)
{
    if (x < 1e-3) {
        double l2x = log(2.0 / fmax(x, 1e-30));
        double x2 = x * x;
        double g_x2 = 0.5 * (l2x - 0.5) + x2 * (0.375 * l2x - 7.0 / 32.0);
        double F = l2x + x2 * g_x2;
        *g_over_x2 = g_x2;
        *kap_out = 2.0 * ks * (F - 1.0) / (1.0 - x2);
        return;
    }
    double t = x - 1.0;
    if (fabs(t) < 1e-3) {
        double F = 1.0 + t * (-2.0 / 3.0 + t * (7.0 / 15.0 +
                   t * (-12.0 / 35.0 + t * (83.0 / 315.0))));
        double f_kap = (1.0 / 3.0) + t * (-2.0 / 5.0 + t * (13.0 / 35.0 -
                       t * (22.0 / 63.0)));
        double g = log(0.5 * x) + F;
        *g_over_x2 = g / (x * x);
        *kap_out = 2.0 * ks * f_kap;
        return;
    }
    double F;
    if (x < 1.0) {
        double s = sqrt(1.0 - x * x);
        F = log((1.0 + s) / x) / s;
    } else {
        double s = sqrt(x * x - 1.0);
        F = acos(1.0 / x) / s;
    }
    double g = log(0.5 * x) + F;
    *g_over_x2 = g / (x * x);
    *kap_out = 2.0 * ks * (1.0 - F) / (x * x - 1.0);
}

typedef struct lensing_job {
    const float *theta_in;
    const cs_lens_pre *lenses;
    float *alpha_out;
    float *lensing_out;
    float *det_a_out;
    uint32_t n_lenses;
    uint32_t p0, p1;
    float gext1, gext2, kext, eps_reg, crit_thresh;
    int want_stats;
    _Atomic uint32_t status_flags;
    double part_tot[BM_COSMO_MAX_THREADS];
    double part_aux[BM_COSMO_MAX_THREADS];
    double part_sc[BM_COSMO_MAX_THREADS];
    double part_ss[BM_COSMO_MAX_THREADS];
    double part_pk[BM_COSMO_MAX_THREADS];
    uint32_t part_crit[BM_COSMO_MAX_THREADS];
} lensing_job;

static void lensing_worker(void *raw, uint32_t tid, uint32_t parts)
{
    lensing_job *jb = (lensing_job *)raw;
    uint32_t total = jb->p1 - jb->p0;
    uint32_t lo = jb->p0 + (uint32_t)(((uint64_t)total * tid) / parts);
    uint32_t hi = jb->p0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / parts);
    const cs_lens_pre *lenses = jb->lenses;
    const uint32_t nl = jb->n_lenses;
    const double gext1 = (double)jb->gext1;
    const double gext2 = (double)jb->gext2;
    const double kext = (double)jb->kext;
    const double eps = (double)jb->eps_reg;
    const double crit_th = (double)jb->crit_thresh;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t n_crit = 0u, fl = 0u;

    for (uint32_t p = lo; p < hi; p++) {
        float t1f = jb->theta_in[2u * p + 0u];
        float t2f = jb->theta_in[2u * p + 1u];
        if (!isfinite(t1f) || !isfinite(t2f)) {
            fl |= CS_ST_NONFINITE;
            continue;
        }
        double t1 = (double)t1f, t2 = (double)t2f;
        double a1 = (kext != 0.0 ? kext * t1 : 0.0) +
                    (gext1 != 0.0 ? gext1 * t1 : 0.0) +
                    (gext2 != 0.0 ? gext2 * t2 : 0.0);
        double a2 = (kext != 0.0 ? kext * t2 : 0.0) +
                    (gext2 != 0.0 ? gext2 * t1 : 0.0) -
                    (gext1 != 0.0 ? gext1 * t2 : 0.0);
        double kap = kext, gam1 = gext1, gam2 = gext2;

        for (uint32_t l = 0u; l < nl; l++) {
            const cs_lens_pre *L = &lenses[l];
            double dx = t1 - (double)L->x0;
            double dy = t2 - (double)L->y0;
            if (L->type == BM_COSMO_LENS_POINT) {
                double te = (double)L->strength;
                double rc = (double)L->scale;
                double rmax = fmax(fabs(dx), fmax(fabs(dy), rc));
                double R2, invR2, invR4;
                if (rmax > 1e100) {
                    double sx = dx / rmax, sy = dy / rmax, sr = rc / rmax;
                    double s2 = sx * sx + sy * sy + sr * sr;
                    double fac = (te / rmax) * (te / rmax) / s2;
                    a1 += fac * sx * rmax;
                    a2 += fac * sy * rmax;
                    double f2 = (te / rmax) * (te / rmax) / (s2 * s2);
                    kap += f2 * (sr * sr);
                    gam1 -= f2 * (sx * sx - sy * sy);
                    gam2 -= f2 * (2.0 * sx * sy);
                } else {
                    R2 = dx * dx + dy * dy + rc * rc + eps;
                    invR2 = 1.0 / R2;
                    invR4 = invR2 * invR2;
                    double te2 = te * te;
                    a1 += te2 * dx * invR2;
                    a2 += te2 * dy * invR2;
                    kap += te2 * (rc * rc + eps) * invR4;
                    gam1 -= te2 * (dx * dx - dy * dy) * invR4;
                    gam2 -= te2 * (2.0 * dx * dy) * invR4;
                }
            } else if (L->type == BM_COSMO_LENS_SIE) {
                double cp = (double)L->cphi, sp = (double)L->sphi;
                double x = dx * cp + dy * sp;
                double y = -dx * sp + dy * cp;
                double q = (double)L->scale;
                double q2 = q * q;
                double sc_r = (double)L->core;
                double b = (double)L->b_sie;
                double qp = (double)L->qprime;
                double psi2 = q2 * (x * x + sc_r * sc_r) + y * y + eps;
                double psi = sqrt(psi2);
                double D = x * x + y * y + 2.0 * sc_r * psi + (1.0 + q2) * sc_r * sc_r + eps;
                double axp, ayp;
                double u = x / (psi + sc_r);
                double v = y / (psi + q2 * sc_r);
                if (1.0 - q2 < 1e-4) {
                    double omq2 = 1.0 - q2;
                    double u2 = u * u, v2 = v * v;
                    axp = b * u * (1.0 - omq2 * u2 * (1.0 / 3.0 - 0.2 * omq2 * u2));
                    ayp = b * v * (1.0 + omq2 * v2 * (1.0 / 3.0 + 0.2 * omq2 * v2));
                } else {
                    axp = (b / qp) * atan(qp * u);
                    double qv = qp * v;
                    if (qv > 0.999999999) qv = 0.999999999;
                    if (qv < -0.999999999) qv = -0.999999999;
                    ayp = (b / qp) * (0.5 * log((1.0 + qv) / (1.0 - qv)));
                }
                double k_loc = 0.5 * b / psi;
                double dxx = (b / (psi * D)) * (y * y + q2 * sc_r * sc_r + sc_r * psi);
                double dyy = (b / (psi * D)) * (x * x + sc_r * sc_r + sc_r * psi);
                double g1p = 0.5 * (dxx - dyy);
                double g2p = -(b * x * y) / (psi * D);
                a1 += axp * cp - ayp * sp;
                a2 += axp * sp + ayp * cp;
                kap += k_loc;
                gam1 += g1p * (double)L->c2phi - g2p * (double)L->s2phi;
                gam2 += g1p * (double)L->s2phi + g2p * (double)L->c2phi;
            } else {
                // BM_COSMO_LENS_NFW
                double ks = (double)L->strength;
                double ts = (double)L->scale;
                double r = safe_hypot_d(dx, dy);
                double r_reg = sqrt(r * r + eps);
                double x = r_reg / ts;
                double g_x2, k_loc;
                nfw_eval_d(x, ks, &g_x2, &k_loc);
                double kbar = 4.0 * ks * g_x2;
                a1 += kbar * dx;
                a2 += kbar * dy;
                kap += k_loc;
                double gt = kbar - k_loc;
                double inv_r2 = 1.0 / (r_reg * r_reg);
                gam1 -= gt * (dx * dx - dy * dy) * inv_r2;
                gam2 -= gt * (2.0 * dx * dy) * inv_r2;
            }
        }

        double omk = 1.0 - kap;
        double det_a = omk * omk - (gam1 * gam1 + gam2 * gam2);
        double mu_floor = eps > 1e-12 ? eps : 1e-12;
        double det_safe = fabs(det_a) >= mu_floor
                              ? det_a
                              : (det_a < 0.0 ? -mu_floor : mu_floor);
        double mu = 1.0 / det_safe;

        float fa1 = (float)a1, fa2 = (float)a2;
        float fk = (float)kap, fg1 = (float)gam1, fg2 = (float)gam2;
        float fmu = (float)mu, fdet = (float)det_a;
        if (!isfinite(fa1) || !isfinite(fa2) || !isfinite(fk) ||
            !isfinite(fg1) || !isfinite(fg2) || !isfinite(fmu) ||
            !isfinite(fdet)) {
            fl |= CS_ST_NONFINITE;
            continue;
        }
        jb->alpha_out[2u * p + 0u] = fa1;
        jb->alpha_out[2u * p + 1u] = fa2;
        jb->lensing_out[4u * p + 0u] = fk;
        jb->lensing_out[4u * p + 1u] = fg1;
        jb->lensing_out[4u * p + 2u] = fg2;
        jb->lensing_out[4u * p + 3u] = fmu;
        if (jb->det_a_out != NULL) jb->det_a_out[p] = fdet;
        if (fabs(det_a) <= crit_th) n_crit++;
        if (jb->want_stats) {
            tot += (double)fk;
            aux += fabs((double)fmu);
            double v[4] = {(double)fk, (double)fg1, (double)fg2, (double)fmu};
            for (int c = 0; c < 4; c++) {
                ssq_add_d(&sc, &ss, v[c]);
                if (fabs(v[c]) > pk) pk = fabs(v[c]);
            }
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&jb->status_flags, fl, memory_order_relaxed);
    jb->part_tot[tid] = tot;
    jb->part_aux[tid] = aux;
    jb->part_sc[tid] = sc;
    jb->part_ss[tid] = ss;
    jb->part_pk[tid] = pk;
    jb->part_crit[tid] = n_crit;
}

BM_COSMO_HIDDEN bm_status bm_cosmo_cpu_lensing_range(
    const float *theta_in, const float *lenses_in, float *alpha_out,
    float *lensing_out, float *det_a_out,
    const bm_cosmo_lensing_params *params, uint32_t p0, uint32_t p1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *crit_out)
{
    const uint32_t nl = params->n_lenses;
    cs_lens_pre pre[BM_COSMO_MAX_LENSES];
    uint32_t lfl = 0u;
    for (uint32_t l = 0u; l < nl; l++) {
        const float *lp = lenses_in + (size_t)l * 8u;
        int bad_nf = 0;
        for (int k = 0; k < 8; k++) {
            if (!isfinite(lp[k])) { bad_nf = 1; break; }
        }
        if (bad_nf) { lfl |= CS_ST_NONFINITE; continue; }
        float tf = lp[0];
        if (tf != 0.0f && tf != 1.0f && tf != 2.0f) {
            lfl |= CS_ST_RANGE;
            continue;
        }
        uint32_t t = (uint32_t)tf;
        float str = lp[3], sc = lp[4], phi = lp[5], core = lp[6];
        if (!check_pos_f32(str)) { lfl |= CS_ST_RANGE; continue; }
        if (t == BM_COSMO_LENS_POINT) {
            if (sc < 0.0f || core < 0.0f) { lfl |= CS_ST_RANGE; continue; }
        } else if (t == BM_COSMO_LENS_SIE) {
            if (sc < 1e-4f || sc > 1.0f || core < 0.0f) {
                lfl |= CS_ST_RANGE;
                continue;
            }
        } else {
            if (!check_pos_f32(sc) || core < 0.0f) {
                lfl |= CS_ST_RANGE;
                continue;
            }
        }
        pre[l].type = t;
        pre[l].x0 = lp[1];
        pre[l].y0 = lp[2];
        pre[l].strength = str;
        pre[l].scale = sc;
        pre[l].core = core;
        double phid = (double)phi;
        pre[l].cphi = (float)cos(phid);
        pre[l].sphi = (float)sin(phid);
        pre[l].c2phi = (float)cos(2.0 * phid);
        pre[l].s2phi = (float)sin(2.0 * phid);
        if (t == BM_COSMO_LENS_SIE) {
            double qd = (double)sc;
            pre[l].qprime = (float)sqrt(fmax(0.0, 1.0 - qd * qd));
            pre[l].b_sie = (float)((double)str * sqrt(qd));
        } else {
            pre[l].qprime = 0.0f;
            pre[l].b_sie = 0.0f;
        }
    }
    if ((lfl & CS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((lfl & CS_ST_RANGE) != 0u) {
        if (!scan_finite_f32(theta_in + (size_t)p0 * 2u, (size_t)(p1 - p0) * 2u)) {
            return BM_ERR_NONFINITE;
        }
        return BM_ERR_RANGE;
    }

    int want_stats = (tot_out != NULL);
    lensing_job jb;
    memset(&jb, 0, sizeof jb);
    jb.theta_in = theta_in;
    jb.lenses = pre;
    jb.alpha_out = alpha_out;
    jb.lensing_out = lensing_out;
    jb.det_a_out = det_a_out;
    jb.n_lenses = nl;
    jb.p0 = p0;
    jb.p1 = p1;
    jb.gext1 = params->gamma_ext1;
    jb.gext2 = params->gamma_ext2;
    jb.kext = params->kappa_ext;
    jb.eps_reg = params->eps_reg;
    jb.crit_thresh = params->crit_thresh;
    jb.want_stats = want_stats;
    atomic_init(&jb.status_flags, 0u);

    uint32_t parts = resolve_threads(params->threads, p1 - p0, 256u);
    cs_pool_run(lensing_worker, &jb, parts);

    uint32_t fl = atomic_load_explicit(&jb.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t n_cr = 0u;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += jb.part_tot[t];
            aux += jb.part_aux[t];
            ssq_merge_d(&sc, &ss, jb.part_sc[t], jb.part_ss[t]);
            if (jb.part_pk[t] > pk) pk = jb.part_pk[t];
            n_cr += jb.part_crit[t];
        }
        *tot_out = tot;
        if (aux_out) *aux_out = aux;
        if (sc_out) *sc_out = sc;
        if (ss_out) *ss_out = ss;
        if (pk_out) *pk_out = pk;
        if (crit_out) *crit_out = n_cr;
    }
    return BM_OK;
}

bm_status bm_cpu_cosmo_lensing_f32(const float *theta_in,
                                   const float *lenses_in, float *alpha_out,
                                   float *lensing_out, float *det_a_out,
                                   const bm_cosmo_lensing_params *params,
                                   bm_cosmo_info *info)
{
    bm_status st = bm_cosmo_lensing_params_check(params);
    if (st != BM_OK) return st;
    if (theta_in == NULL || lenses_in == NULL || alpha_out == NULL ||
        lensing_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t np = params->n_pixels, nl = params->n_lenses;
    const cs_ptr_range ins[2] = {
        {theta_in, np * 2u * sizeof(float)},
        {lenses_in, nl * 8u * sizeof(float)},
    };
    const cs_ptr_range outs[3] = {
        {alpha_out, np * 2u * sizeof(float)},
        {lensing_out, np * 4u * sizeof(float)},
        {det_a_out, det_a_out ? np * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t n_cr = 0u;
    st = bm_cosmo_cpu_lensing_range(
        theta_in, lenses_in, alpha_out, lensing_out, det_a_out, params, 0u,
        params->n_pixels, info ? &tot : NULL, info ? &aux : NULL,
        info ? &sc : NULL, info ? &ss : NULL, info ? &pk : NULL,
        info ? &n_cr : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_pixels;
        info->iterations = params->n_lenses;
        info->counts[0] = n_cr;
        info->total_value = tot / (double)np;
        info->aux_value = aux / (double)np;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / (4.0 * (double)np)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Batched Eisenstein-Hu BAO P(k), Limber C_ell & Spherical-Bessel xi
// ---------------------------------------------------------------------------

static inline double j0_d(double x)
{
    double ax = fabs(x);
    if (ax < 0.1) {
        double x2 = x * x;
        return 1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 / 5040.0));
    }
    return sin(x) / x;
}

static inline double j2_d(double x)
{
    double ax = fabs(x);
    if (ax < 0.1) {
        double x2 = x * x;
        return (x2 / 15.0) *
               (1.0 - x2 * (1.0 / 14.0 - x2 * (1.0 / 504.0 - x2 / 33264.0)));
    }
    double inv_x = 1.0 / x;
    double inv_x2 = inv_x * inv_x;
    return (3.0 * inv_x2 - 1.0) * inv_x * sin(x) - 3.0 * inv_x2 * cos(x);
}

static inline double w_tophat_d(double x)
{
    double ax = fabs(x);
    if (ax < 0.1) {
        double x2 = x * x;
        return 1.0 - x2 * (0.1 - x2 * (1.0 / 280.0 - x2 / 15120.0));
    }
    return 3.0 * (sin(x) - x * cos(x)) / (x * x * x);
}

typedef struct eh_model_pre {
    double h, om, ob, ode, ns, s8, zeval;
    double fb, fc, keq, s_mpc, ksilk, ac, bc, ab, bnode3, bb3;
} eh_model_pre;

static int eh_prepare_model(const float *mp, eh_model_pre *e)
{
    for (int i = 0; i < 8; i++) {
        if (!isfinite(mp[i])) return -1;
    }
    float om_f = mp[0], ob_f = mp[1], h_f = mp[2], ns_f = mp[3];
    float s8_f = mp[4], tc_f = mp[5], ze_f = mp[6], ode_f = mp[7];
    if (!check_pos_f32(om_f) || !check_pos_f32(ob_f) || !(ob_f < om_f) ||
        !check_pos_f32(h_f) || !check_pos_f32(s8_f) || !check_pos_f32(tc_f) ||
        ze_f < 0.0f || ode_f < 0.0f || ns_f <= -4.0f || ns_f >= 8.0f) {
        return 0;
    }
    double om = (double)om_f, ob = (double)ob_f, h = (double)h_f;
    double tc = (double)tc_f;
    double w0 = om * h * h, wb = ob * h * h;
    if (!(w0 >= 1e-12) || !(wb >= 1e-12) || !(tc >= 0.05) || tc > 1e4) return 0;
    double th27 = tc / 2.7;
    double th27_2 = th27 * th27;
    double th27_4 = th27_2 * th27_2;

    double zeq = 2.50e4 * w0 / th27_4;
    double keq = 7.46e-2 * w0 / th27_2;
    double b1 = 0.313 * pow(w0, -0.419) * (1.0 + 0.607 * pow(w0, 0.674));
    double b2 = 0.238 * pow(w0, 0.223);
    double zd = 1291.0 * pow(w0, 0.251) / (1.0 + 0.659 * pow(w0, 0.828)) *
                (1.0 + b1 * pow(wb, b2));
    double rd = 31.5 * wb / th27_4 * (1000.0 / zd);
    double req = 31.5 * wb / th27_4 * (1000.0 / zeq);
    double s_mpc = (2.0 / (3.0 * keq)) * sqrt(6.0 / req) *
                   log((sqrt(1.0 + rd) + sqrt(rd + req)) / (1.0 + sqrt(req)));
    double ksilk = 1.6 * pow(wb, 0.52) * pow(w0, 0.73) *
                   (1.0 + pow(10.4 * w0, -0.95));

    double fb = ob / om, fc = 1.0 - fb;
    double a1 = pow(46.9 * w0, 0.670) * (1.0 + pow(32.1 * w0, -0.532));
    double a2 = pow(12.0 * w0, 0.424) * (1.0 + pow(45.0 * w0, -0.582));
    double ac = pow(a1, -fb) * pow(a2, -fb * fb * fb);
    double b1c = 0.944 / (1.0 + pow(458.0 * w0, -0.708));
    double b2c = pow(0.395 * w0, -0.0266);
    double bc = 1.0 / (1.0 + b1c * (pow(fc, b2c) - 1.0));

    double y = (1.0 + zeq) / (1.0 + zd);
    double sq1y = sqrt(1.0 + y);
    double Gy = (sq1y > 1.0 + 1e-12)
                    ? (y * (-6.0 * sq1y +
                            (2.0 + 3.0 * y) * log((sq1y + 1.0) / (sq1y - 1.0))))
                    : 0.0;
    double ab = 2.07 * keq * s_mpc * pow(1.0 + rd, -0.75) * Gy;
    double bnode = 8.41 * pow(w0, 0.435);
    double bb = 0.5 + fb + (3.0 - 2.0 * fb) * sqrt((17.2 * w0) * (17.2 * w0) + 1.0);

    if (!isfinite(s_mpc) || !isfinite(ksilk) || !isfinite(ac) || !isfinite(bc) ||
        !isfinite(ab) || !(s_mpc > 0.0) || !(ksilk > 0.0) || !(ac > 0.0)) {
        return 0;
    }
    e->h = h; e->om = om; e->ob = ob; e->ode = (double)ode_f;
    e->ns = (double)ns_f; e->s8 = (double)s8_f; e->zeval = (double)ze_f;
    e->fb = fb; e->fc = fc; e->keq = keq; e->s_mpc = s_mpc; e->ksilk = ksilk;
    e->ac = ac; e->bc = bc; e->ab = ab;
    e->bnode3 = bnode * bnode * bnode;
    e->bb3 = bb * bb * bb;
    return 1;
}

static inline double eh_t0_tilde(double q, double ac, double bc)
{
    double C = (14.2 / ac) + 386.0 / (1.0 + 69.9 * pow(q, 1.08));
    double L = log(2.71828182845904523536 + 1.8 * bc * q);
    return L / (L + C * q * q);
}

static inline double eh_eval_tk(const eh_model_pre *e, double k_hmpc)
{
    double kp = k_hmpc * e->h;
    double q = kp / (13.41 * e->keq);
    double x = kp * e->s_mpc;
    double x2 = x * x, x3 = x2 * x;
    double t0_1_bc = eh_t0_tilde(q, 1.0, e->bc);
    double t0_ac_bc = eh_t0_tilde(q, e->ac, e->bc);
    double t0_1_1 = eh_t0_tilde(q, 1.0, 1.0);
    double x54 = x / 5.4;
    double x54_2 = x54 * x54;
    double f = 1.0 / (1.0 + x54_2 * x54_2);
    double Tc = f * t0_1_bc + (1.0 - f) * t0_ac_bc;

    double ks_tilde = (x > 0.0) ? ((x * x) / cbrt(x3 + e->bnode3)) : 0.0;
    double damp_arg = pow(kp / e->ksilk, 1.4);
    double damp = damp_arg > 700.0 ? 0.0 : exp(-damp_arg);
    double x52 = x / 5.2;
    double Tb = (t0_1_1 / (1.0 + x52 * x52) + (e->ab * x3 / (x3 + e->bb3)) * damp) *
                j0_d(ks_tilde);
    return e->fb * Tb + e->fc * Tc;
}

// Compute D_+(z) for a single model (w0=-1, wa=0, orad=0) at z_arr[0..nz-1]
// and optionally comoving distance chi(z_a) [Mpc/h] and E(z_a).
static int pk_flrw_bg(double om, double ode, const float *z_arr, uint32_t nz,
                      double *chi_hmpc, double *E_arr, double *Dp_arr)
{
    double ok = 1.0 - om - ode;
    if (chi_hmpc != NULL && E_arr != NULL) {
        double chi_dim = 0.0, u_prev = 0.0;
        for (uint32_t j = 0u; j < nz; j++) {
            double u_cur = log1p((double)z_arr[j]);
            double du = u_cur - u_prev;
            if (du > 0.0) {
                uint32_t nsub = (uint32_t)ceil(du * 4.0);
                if (nsub < 1u) nsub = 1u;
                if (nsub > 32u) nsub = 32u;
                double hsub = du / (double)nsub;
                double s_chi = 0.0;
                for (uint32_t sb = 0u; sb < nsub; sb++) {
                    double umid = u_prev + ((double)sb + 0.5) * hsub;
                    for (int q = 0; q < 4; q++) {
                        double uq = umid + 0.5 * hsub * k_gl4_x[q];
                        double e1 = exp(uq), e2 = e1 * e1;
                        double E2 = om * e2 * e1 + ok * e2 + ode;
                        if (!(E2 > 1e-30) || !isfinite(E2)) return 0;
                        s_chi += k_gl4_w[q] * e1 / sqrt(E2);
                    }
                }
                chi_dim += 0.5 * hsub * s_chi;
                u_prev = u_cur;
            }
            double opz = 1.0 + (double)z_arr[j];
            double E2j = om * opz * opz * opz + ok * opz * opz + ode;
            if (!(E2j > 1e-30) || !isfinite(E2j)) return 0;
            E_arr[j] = sqrt(E2j);
            chi_hmpc[j] = CS_DH100 * chi_dim; // in Mpc/h!
        }
    }
    // Growth D_+(z) via Riccati RK4
    double zmax = (double)z_arr[nz - 1u];
    double a_init = 0.25 / (1.0 + zmax);
    if (a_init > 1e-3) a_init = 1e-3;
    if (a_init < 1e-5) a_init = 1e-5;
    double x_cur = log(a_init), f = 1.0, lnD = 0.0;
    double lnD_tmp[BM_COSMO_MAX_PK_Z];
    for (int j = (int)nz - 1; j >= -1; j--) {
        double x_tgt = (j >= 0) ? -log1p((double)z_arr[j]) : 0.0;
        double dx_tot = x_tgt - x_cur;
        if (dx_tot > 0.0) {
            uint32_t ns = (uint32_t)ceil(dx_tot / 0.05);
            if (ns < 1u) ns = 1u;
            if (ns > 256u) ns = 256u;
            double hstep = dx_tot / (double)ns;
            for (uint32_t st = 0u; st < ns; st++) {
                int r = flrw_rk4_step_growth(x_cur + (double)st * hstep, hstep,
                                             &f, &lnD, om, ode, 0.0, ok, -1.0,
                                             0.0);
                if (r <= 0) return 0;
            }
            x_cur = x_tgt;
        }
        if (j >= 0) lnD_tmp[j] = lnD;
    }
    for (uint32_t j = 0u; j < nz; j++) Dp_arr[j] = exp(lnD_tmp[j] - lnD);
    return 1;
}

typedef struct pk_cl_job {
    const float *models_in;
    const float *k_grid;
    const float *lnk_grid;
    const float *w_lnk;
    const float *w_th2;
    const float *ell_grid;
    const float *z_chi;
    const float *w_z;
    const float *w_kern;
    const float *m0_mat; // [n_r, n_k]
    const float *m2_mat; // [n_r, n_k]
    float *pk_out;
    float *tk_out;
    float *cl_out;
    float *xi_out;
    uint32_t m0, m1, nk, nell, nbins, npairs, nz_l, nr;
    int want_stats;
    _Atomic uint32_t status_flags;
    double part_tot[BM_COSMO_MAX_THREADS];
    double part_aux[BM_COSMO_MAX_THREADS];
    double part_sc[BM_COSMO_MAX_THREADS];
    double part_ss[BM_COSMO_MAX_THREADS];
    double part_pk[BM_COSMO_MAX_THREADS];
} pk_cl_job;

static void pk_cl_worker(void *raw, uint32_t tid, uint32_t parts)
{
    pk_cl_job *jb = (pk_cl_job *)raw;
    uint32_t total = jb->m1 - jb->m0;
    uint32_t lo = jb->m0 + (uint32_t)(((uint64_t)total * tid) / parts);
    uint32_t hi = jb->m0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / parts);
    const uint32_t nk = jb->nk, nell = jb->nell, nbins = jb->nbins;
    const uint32_t npairs = jb->npairs, nz_l = jb->nz_l, nr = jb->nr;
    const float *k_g = jb->k_grid, *lnk_g = jb->lnk_grid;
    const float *w_lnk = jb->w_lnk, *w_th2 = jb->w_th2;
    const double inv_2pi2 = 1.0 / (2.0 * CS_PI * CS_PI);
    const double inv_dh = 1.0 / CS_DH100;

    // Thread-local stack buffer (nk <= 4096 -> 16 KiB)
    float pk0_buf[BM_COSMO_MAX_PK_K];
    float logpk0_buf[BM_COSMO_MAX_PK_K];
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk_max = 0.0;
    uint32_t fl = 0u;

    for (uint32_t m = lo; m < hi; m++) {
        eh_model_pre eh;
        int ok_m = eh_prepare_model(jb->models_in + (size_t)m * 8u, &eh);
        if (ok_m < 0) { fl |= CS_ST_NONFINITE; continue; }
        if (ok_m == 0) { fl |= CS_ST_RANGE; continue; }

        // Linear growth at z_eval
        double Dp_eval = 1.0;
        if (eh.zeval > 0.0) {
            float z1[1] = {(float)eh.zeval};
            if (!pk_flrw_bg(eh.om, eh.ode, z1, 1u, NULL, NULL, &Dp_eval)) {
                fl |= CS_ST_RANGE;
                continue;
            }
        }
        double Dp2_eval = Dp_eval * Dp_eval;

        // 1. Evaluate T(k) and unnormalized P_0(k) = k^{n_s} T^2(k), integrate sigma_8^2
        double var8 = 0.0;
        float *tk_dst = jb->tk_out ? (jb->tk_out + (size_t)m * nk) : NULL;
        float *pk_dst = jb->pk_out + (size_t)m * nk;
        for (uint32_t j = 0u; j < nk; j++) {
            double kj = (double)k_g[j];
            double Tk = eh_eval_tk(&eh, kj);
            double p0 = exp(eh.ns * (double)lnk_g[j]) * Tk * Tk;
            float tkf = (float)Tk;
            if (!isfinite(tkf) || !isfinite(p0)) fl |= CS_ST_NONFINITE;
            pk0_buf[j] = (float)p0;
            if (tk_dst != NULL) tk_dst[j] = tkf;
            var8 += inv_2pi2 * (kj * kj * kj) * (double)w_lnk[j] * (double)w_th2[j] * p0;
        }
        if (!isfinite(var8)) { fl |= CS_ST_NONFINITE; continue; }
        if (!(var8 > 1e-35)) { fl |= CS_ST_RANGE; continue; }
        double norm0 = (eh.s8 * eh.s8) / var8;
        double norm_z = norm0 * Dp2_eval;

        for (uint32_t j = 0u; j < nk; j++) {
            double p0 = (double)pk0_buf[j] * norm0;
            double pz = (double)pk0_buf[j] * norm_z;
            float pzf = (float)pz;
            if (!isfinite(pzf) || !isfinite((float)p0)) fl |= CS_ST_NONFINITE;
            pk_dst[j] = pzf;
            pk0_buf[j] = (float)p0;
            if (jb->cl_out != NULL) {
                logpk0_buf[j] = (p0 > 1e-38) ? (float)log(p0) : -88.0f;
            }
            if (jb->want_stats) {
                tot += (double)pzf;
                ssq_add_d(&sc, &ss, (double)pzf);
                if (fabs((double)pzf) > pk_max) pk_max = fabs((double)pzf);
            }
        }
        if (jb->want_stats) aux += eh.s_mpc;

        // 2. Optional Limber angular cross-power spectra C_ell^{ij}
        if (jb->cl_out != NULL) {
            double chi_z[BM_COSMO_MAX_PK_Z], E_z[BM_COSMO_MAX_PK_Z],
                   Dp_z[BM_COSMO_MAX_PK_Z];
            if (!pk_flrw_bg(eh.om, eh.ode, jb->z_chi, nz_l, chi_z, E_z, Dp_z)) {
                fl |= CS_ST_RANGE;
                continue;
            }
            float *cl_base = jb->cl_out + (size_t)m * npairs * nell;
            memset(cl_base, 0, (size_t)npairs * nell * sizeof(float));
            const float lnk0 = lnk_g[0], lnk1 = lnk_g[nk - 1u];

            for (uint32_t a = 0u; a < nz_l; a++) {
                double chi_a = chi_z[a];
                if (!(chi_a > 1e-12)) continue;
                double pref = (double)jb->w_z[a] * (E_z[a] * inv_dh) *
                              (Dp_z[a] * Dp_z[a]) / (chi_a * chi_a);
                // Precompute pair kernel products w_i(z_a) * w_j(z_a) * pref
                double pair_w[36];
                uint32_t pidx = 0u;
                for (uint32_t b1 = 0u; b1 < nbins; b1++) {
                    double wi = (double)jb->w_kern[(size_t)b1 * nz_l + a];
                    for (uint32_t b2 = b1; b2 < nbins; b2++) {
                        double wj = (double)jb->w_kern[(size_t)b2 * nz_l + a];
                        pair_w[pidx++] = pref * wi * wj;
                    }
                }
                for (uint32_t l = 0u; l < nell; l++) {
                    double k_eval = ((double)jb->ell_grid[l] + 0.5) / chi_a;
                    float lk = (float)log(k_eval);
                    double p_val = 0.0;
                    if (lk >= lnk0 && lk <= lnk1) {
                        // Binary search in lnk_g
                        uint32_t l_lo = 0u, l_hi = nk - 1u;
                        while (l_lo + 1u < l_hi) {
                            uint32_t mid = (l_lo + l_hi) >> 1u;
                            if (lnk_g[mid] <= lk) l_lo = mid;
                            else l_hi = mid;
                        }
                        float t = (lk - lnk_g[l_lo]) /
                                  (lnk_g[l_hi] - lnk_g[l_lo]);
                        float lpv = logpk0_buf[l_lo] +
                                    t * (logpk0_buf[l_hi] - logpk0_buf[l_lo]);
                        p_val = exp((double)lpv);
                    }
                    for (uint32_t p = 0u; p < npairs; p++) {
                        float nv = cl_base[(size_t)p * nell + l] +
                                   (float)(pair_w[p] * p_val);
                        if (!isfinite(nv)) fl |= CS_ST_NONFINITE;
                        cl_base[(size_t)p * nell + l] = nv;
                    }
                }
            }
        }

        // 3. Optional Spherical-Bessel correlation xi_0(r), xi_2(r) via NEON dot
        if (jb->xi_out != NULL) {
            float *xi0 = jb->xi_out + ((size_t)m * 2u + 0u) * nr;
            float *xi2 = jb->xi_out + ((size_t)m * 2u + 1u) * nr;
            for (uint32_t r = 0u; r < nr; r++) {
                const float *r0 = jb->m0_mat + (size_t)r * nk;
                const float *r2 = jb->m2_mat + (size_t)r * nk;
                float32x4_t a0 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f);
                uint32_t j = 0u;
                for (; j + 4u <= nk; j += 4u) {
                    float32x4_t pv = vld1q_f32(pk_dst + j);
                    a0 = vfmaq_f32(a0, pv, vld1q_f32(r0 + j));
                    a2 = vfmaq_f32(a2, pv, vld1q_f32(r2 + j));
                }
                float s0 = vaddvq_f32(a0), s2 = vaddvq_f32(a2);
                for (; j < nk; j++) {
                    s0 += pk_dst[j] * r0[j];
                    s2 += pk_dst[j] * r2[j];
                }
                if (!isfinite(s0) || !isfinite(s2)) fl |= CS_ST_NONFINITE;
                xi0[r] = s0;
                xi2[r] = s2;
            }
        }
    }

    if (fl != 0u) atomic_fetch_or_explicit(&jb->status_flags, fl, memory_order_relaxed);
    jb->part_tot[tid] = tot;
    jb->part_aux[tid] = aux;
    jb->part_sc[tid] = sc;
    jb->part_ss[tid] = ss;
    jb->part_pk[tid] = pk_max;
}

BM_COSMO_HIDDEN bm_status bm_cosmo_cpu_pk_cl_range(
    const float *models_in, const float *k_grid_in, const float *ell_grid_in,
    const float *z_chi_in, const float *w_kern_in, const float *r_grid_in,
    float *pk_out, float *tk_out, float *cl_out, float *xi_out,
    const bm_cosmo_pk_cl_params *params, uint32_t m0, uint32_t m1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out_stat)
{
    const uint32_t nk = params->n_k;
    const uint32_t nell = params->n_ell, nbins = params->n_bins;
    const uint32_t nz_l = params->n_z_limber, nr = params->n_r;
    const uint32_t npairs = (nbins * (nbins + 1u)) / 2u;

    uint32_t gfl = 0u;
    float lnk_g[BM_COSMO_MAX_PK_K], w_lnk[BM_COSMO_MAX_PK_K],
          w_th2[BM_COSMO_MAX_PK_K];
    for (uint32_t j = 0u; j < nk; j++) {
        float k = k_grid_in[j];
        if (!isfinite(k)) gfl |= CS_ST_NONFINITE;
        else if (!check_pos_f32(k) || (j > 0u && !(k > k_grid_in[j - 1u]))) {
            gfl |= CS_ST_RANGE;
        } else {
            lnk_g[j] = logf(k);
            double wth = w_tophat_d((double)k * (double)params->r8_mpc_h);
            w_th2[j] = (float)(wth * wth);
        }
    }
    if (cl_out != NULL) {
        if (nell == 0u || nbins == 0u || nz_l < 2u || ell_grid_in == NULL ||
            z_chi_in == NULL || w_kern_in == NULL) {
            return BM_ERR_ARG;
        }
        for (uint32_t l = 0u; l < nell; l++) {
            if (!isfinite(ell_grid_in[l])) gfl |= CS_ST_NONFINITE;
            else if (!check_pos_f32(ell_grid_in[l])) gfl |= CS_ST_RANGE;
        }
        for (uint32_t a = 0u; a < nz_l; a++) {
            if (!isfinite(z_chi_in[a])) gfl |= CS_ST_NONFINITE;
            else if (!check_pos_f32(z_chi_in[a]) ||
                     (a > 0u && !(z_chi_in[a] > z_chi_in[a - 1u]))) {
                gfl |= CS_ST_RANGE;
            }
        }
        if (!scan_finite_f32(w_kern_in, (size_t)nbins * nz_l)) {
            gfl |= CS_ST_NONFINITE;
        }
    }
    if (xi_out != NULL) {
        if (nr == 0u || r_grid_in == NULL) return BM_ERR_ARG;
        for (uint32_t r = 0u; r < nr; r++) {
            if (!isfinite(r_grid_in[r])) gfl |= CS_ST_NONFINITE;
            else if (!check_pos_f32(r_grid_in[r])) gfl |= CS_ST_RANGE;
        }
    }
    if ((gfl & CS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((gfl & CS_ST_RANGE) != 0u) {
        if (!scan_finite_f32(models_in + (size_t)m0 * 8u, (size_t)(m1 - m0) * 8u)) {
            return BM_ERR_NONFINITE;
        }
        return BM_ERR_RANGE;
    }

    for (uint32_t j = 0u; j < nk; j++) {
        if (j == 0u) w_lnk[j] = 0.5f * (lnk_g[1] - lnk_g[0]);
        else if (j + 1u == nk) w_lnk[j] = 0.5f * (lnk_g[nk - 1u] - lnk_g[nk - 2u]);
        else w_lnk[j] = 0.5f * (lnk_g[j + 1u] - lnk_g[j - 1u]);
    }
    float w_z[BM_COSMO_MAX_PK_Z];
    if (cl_out != NULL) {
        for (uint32_t a = 0u; a < nz_l; a++) {
            if (a == 0u) w_z[a] = 0.5f * (z_chi_in[1] - z_chi_in[0]);
            else if (a + 1u == nz_l) w_z[a] = 0.5f * (z_chi_in[nz_l - 1u] - z_chi_in[nz_l - 2u]);
            else w_z[a] = 0.5f * (z_chi_in[a + 1u] - z_chi_in[a - 1u]);
        }
    }

    // Precompute shared spherical-Bessel transform matrices M0, M2 [n_r, n_k]
    int s_m0 = -1, s_m2 = -1;
    float *m0_mat = NULL, *m2_mat = NULL;
    if (xi_out != NULL) {
        size_t mb = (size_t)nr * nk * sizeof(float);
        m0_mat = (float *)cs_scratch_alloc(mb, &s_m0);
        m2_mat = (float *)cs_scratch_alloc(mb, &s_m2);
        if (!m0_mat || !m2_mat) {
            cs_scratch_free(m0_mat, s_m0);
            cs_scratch_free(m2_mat, s_m2);
            return BM_ERR_MEMORY;
        }
        const double inv_2pi2 = 1.0 / (2.0 * CS_PI * CS_PI);
        const double alpha = (double)params->damping_alpha;
        int mat_nf = 0;
        for (uint32_t r = 0u; r < nr; r++) {
            double rv = (double)r_grid_in[r];
            for (uint32_t j = 0u; j < nk; j++) {
                double kj = (double)k_grid_in[j];
                double ak = alpha * kj;
                double base = 0.0;
                if (!(alpha > 0.0 && ak > 700.0)) {
                    double damp = (alpha > 0.0) ? exp(-ak) : 1.0;
                    base = inv_2pi2 * (kj * kj * kj) * (double)w_lnk[j] * damp;
                }
                double kr = kj * rv;
                float m0v = (base != 0.0) ? (float)(base * j0_d(kr)) : 0.0f;
                float m2v = (base != 0.0) ? (float)(base * j2_d(kr)) : 0.0f;
                if (!isfinite(m0v) || !isfinite(m2v)) mat_nf = 1;
                m0_mat[(size_t)r * nk + j] = m0v;
                m2_mat[(size_t)r * nk + j] = m2v;
            }
        }
        if (mat_nf) {
            cs_scratch_free(m0_mat, s_m0);
            cs_scratch_free(m2_mat, s_m2);
            return BM_ERR_NONFINITE;
        }
    }

    int want_stats = (tot_out != NULL);
    pk_cl_job jb;
    memset(&jb, 0, sizeof jb);
    jb.models_in = models_in;
    jb.k_grid = k_grid_in;
    jb.lnk_grid = lnk_g;
    jb.w_lnk = w_lnk;
    jb.w_th2 = w_th2;
    jb.ell_grid = ell_grid_in;
    jb.z_chi = z_chi_in;
    jb.w_z = w_z;
    jb.w_kern = w_kern_in;
    jb.m0_mat = m0_mat;
    jb.m2_mat = m2_mat;
    jb.pk_out = pk_out;
    jb.tk_out = tk_out;
    jb.cl_out = cl_out;
    jb.xi_out = xi_out;
    jb.m0 = m0;
    jb.m1 = m1;
    jb.nk = nk;
    jb.nell = nell;
    jb.nbins = nbins;
    jb.npairs = npairs;
    jb.nz_l = nz_l;
    jb.nr = nr;
    jb.want_stats = want_stats;
    atomic_init(&jb.status_flags, 0u);

    uint32_t parts = resolve_threads(params->threads, m1 - m0, 8u);
    cs_pool_run(pk_cl_worker, &jb, parts);

    cs_scratch_free(m0_mat, s_m0);
    cs_scratch_free(m2_mat, s_m2);

    uint32_t fl = atomic_load_explicit(&jb.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += jb.part_tot[t];
            aux += jb.part_aux[t];
            ssq_merge_d(&sc, &ss, jb.part_sc[t], jb.part_ss[t]);
            if (jb.part_pk[t] > pk) pk = jb.part_pk[t];
        }
        *tot_out = tot;
        if (aux_out) *aux_out = aux;
        if (sc_out) *sc_out = sc;
        if (ss_out) *ss_out = ss;
        if (pk_out_stat) *pk_out_stat = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_cosmo_pk_cl_f32(const float *models_in, const float *k_grid_in,
                                 const float *ell_grid_in,
                                 const float *z_chi_in, const float *w_kern_in,
                                 const float *r_grid_in, float *pk_out,
                                 float *tk_out, float *cl_out, float *xi_out,
                                 const bm_cosmo_pk_cl_params *params,
                                 bm_cosmo_info *info)
{
    bm_status st = bm_cosmo_pk_cl_params_check(params);
    if (st != BM_OK) return st;
    if (models_in == NULL || k_grid_in == NULL || pk_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nm = params->n_models, nk = params->n_k;
    const size_t npairs =
        ((size_t)params->n_bins * ((size_t)params->n_bins + 1u)) / 2u;
    const cs_ptr_range ins[6] = {
        {models_in, nm * 8u * sizeof(float)},
        {k_grid_in, nk * sizeof(float)},
        {ell_grid_in, cl_out ? (size_t)params->n_ell * sizeof(float) : 0u},
        {z_chi_in, cl_out ? (size_t)params->n_z_limber * sizeof(float) : 0u},
        {w_kern_in, cl_out ? (size_t)params->n_bins * params->n_z_limber * sizeof(float) : 0u},
        {r_grid_in, xi_out ? (size_t)params->n_r * sizeof(float) : 0u},
    };
    const cs_ptr_range outs[4] = {
        {pk_out, nm * nk * sizeof(float)},
        {tk_out, tk_out ? nm * nk * sizeof(float) : 0u},
        {cl_out, cl_out ? nm * npairs * params->n_ell * sizeof(float) : 0u},
        {xi_out, xi_out ? nm * 2u * params->n_r * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 6u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_cosmo_cpu_pk_cl_range(
        models_in, k_grid_in, ell_grid_in, z_chi_in, w_kern_in, r_grid_in,
        pk_out, tk_out, cl_out, xi_out, params, 0u, params->n_models,
        info ? &tot : NULL, info ? &aux : NULL, info ? &sc : NULL,
        info ? &ss : NULL, info ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_models;
        info->iterations = params->n_k;
        double denom = (double)nm * (double)nk;
        info->total_value = tot / denom;
        info->aux_value = aux / (double)nm; // mean sound horizon r_s [Mpc]
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / denom) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Batched Emden / Chandrasekhar Polytropes & Gray Atmospheres
// ---------------------------------------------------------------------------

static inline double poly_src_d(int mode, double y, double n_poly, double inv_y02)
{
    if (mode == 0) {
        if (n_poly == 0.0) return 1.0;
        if (y <= 0.0) return 0.0;
        if (n_poly == 1.0) return y;
        if (n_poly == 1.5) return y * sqrt(y);
        if (n_poly == 2.0) return y * y;
        if (n_poly == 3.0) return y * y * y;
        return pow(y, n_poly);
    }
    double d = y * y - inv_y02;
    return (d > 0.0) ? (d * sqrt(d)) : 0.0;
}

static inline void stellar_rk4_step(int mode, double xi, double h, double n_poly,
                                    double inv_y02, double *y1, double *y2,
                                    double *y3)
{
    double u0 = *y1, v0 = *y2, w0 = *y3;
    double r1 = poly_src_d(mode, u0, n_poly, inv_y02);
    double k1u = v0;
    double k1v = (xi > 0.0) ? (-2.0 * v0 / xi - r1) : (-r1 / 3.0);
    double k1w = -xi * xi * xi * v0 * r1;

    double xm = xi + 0.5 * h;
    double u1 = u0 + 0.5 * h * k1u, v1 = v0 + 0.5 * h * k1v;
    double r2 = poly_src_d(mode, u1, n_poly, inv_y02);
    double k2u = v1, k2v = -2.0 * v1 / xm - r2, k2w = -xm * xm * xm * v1 * r2;

    double u2 = u0 + 0.5 * h * k2u, v2 = v0 + 0.5 * h * k2v;
    double r3 = poly_src_d(mode, u2, n_poly, inv_y02);
    double k3u = v2, k3v = -2.0 * v2 / xm - r3, k3w = -xm * xm * xm * v2 * r3;

    double xe = xi + h;
    double u3 = u0 + h * k3u, v3 = v0 + h * k3v;
    double r4 = poly_src_d(mode, u3, n_poly, inv_y02);
    double k4u = v3, k4v = -2.0 * v3 / xe - r4, k4w = -xe * xe * xe * v3 * r4;

    *y1 = u0 + (h / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
    *y2 = v0 + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
    *y3 = w0 + (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w);
}

// Feautrier 2-stream gray radiative atmosphere emergent intensity I(0, mu)
// Solves (1/3) J'' = (1 - w) (J - B) with Marshak BC J'(0)/sqrt(3) = J(0),
// B(tau) = S0 * (1 + beta * tau), then exact linear short-characteristics formal
// integral I(0, mu) = \int_0^\infty S(tau) exp(-tau/mu) dtau/mu.
static void stellar_atmosphere_d(double s0, double albedo, double beta,
                                 uint32_t n_tau, double tau_max,
                                 const float *mu_grid, uint32_t n_mu,
                                 float *int_out)
{
    if (albedo == 0.0) {
        // Pure LTE Milne-Eddington closed form: I(0, mu) = S0 * (1 + beta * mu)
        for (uint32_t j = 0u; j < n_mu; j++) {
            double mu = (double)mu_grid[j];
            int_out[j] = (float)(s0 * (1.0 + beta * mu));
        }
        return;
    }
    const double omw = 1.0 - albedo;
    const double h = tau_max / (double)(n_tau - 1u);
    const double h2 = h * h;
    double dl[BM_COSMO_MAX_STELLAR_TAU], dm[BM_COSMO_MAX_STELLAR_TAU],
           du[BM_COSMO_MAX_STELLAR_TAU], rhs[BM_COSMO_MAX_STELLAR_TAU];
    double J[BM_COSMO_MAX_STELLAR_TAU], S[BM_COSMO_MAX_STELLAR_TAU];
    const double inv_sq3 = 0.57735026918962576451;

    // Row 0: 2nd-order ghost Marshak BC: (J_1 - J_{-1}) / (2h) = sqrt(3) J_0
    // combined with (J_1 - 2 J_0 + J_{-1}) / (3 h^2) = (1 - w)(J_0 - B_0)
    // => (2 / (3 h^2)) (J_1 - (1 + sqrt(3) h) J_0) = (1 - w)(J_0 - B_0)
    const double sq3 = 1.73205080756887729353;
    dl[0] = 0.0;
    dm[0] = (2.0 / (3.0 * h2)) * (1.0 + sq3 * h) + omw;
    du[0] = -2.0 / (3.0 * h2);
    rhs[0] = omw * s0;

    for (uint32_t i = 1u; i + 1u < n_tau; i++) {
        double tau = (double)i * h;
        double B = s0 * (1.0 + beta * tau);
        dl[i] = -1.0 / (3.0 * h2);
        dm[i] = 2.0 / (3.0 * h2) + omw;
        du[i] = -1.0 / (3.0 * h2);
        rhs[i] = omw * B;
    }
    // Deep boundary tau = tau_max: diffusion limit J(tau_max) = B(tau_max)
    dl[n_tau - 1u] = 0.0;
    dm[n_tau - 1u] = 1.0;
    du[n_tau - 1u] = 0.0;
    rhs[n_tau - 1u] = s0 * (1.0 + beta * tau_max);

    // Thomas tridiagonal solve (strictly diagonally dominant!)
    for (uint32_t i = 1u; i < n_tau; i++) {
        double m = dl[i] / dm[i - 1u];
        dm[i] -= m * du[i - 1u];
        rhs[i] -= m * rhs[i - 1u];
    }
    J[n_tau - 1u] = rhs[n_tau - 1u] / dm[n_tau - 1u];
    for (int i = (int)n_tau - 2; i >= 0; i--) {
        J[i] = (rhs[i] - du[i] * J[i + 1]) / dm[i];
    }
    for (uint32_t i = 0u; i < n_tau; i++) {
        double B = s0 * (1.0 + beta * ((double)i * h));
        S[i] = omw * B + albedo * J[i];
    }
    (void)inv_sq3;

    // Exact linear-in-tau short-characteristics formal integral over [0, tau_max]
    // plus exact semi-infinite thermal tail beyond tau_max
    for (uint32_t j = 0u; j < n_mu; j++) {
        double mu = (double)mu_grid[j];
        double dt = h / mu;
        double e_dt, w0, w1;
        if (!isfinite(dt) || dt > 700.0) {
            e_dt = 0.0;
            w0 = 1.0;
            w1 = 0.0;
        } else if (dt < 1e-4) {
            e_dt = exp(-dt);
            w0 = dt * (0.5 - dt * (1.0 / 3.0 - dt * 0.125));
            w1 = dt * (0.5 - dt * (1.0 / 6.0 - dt / 24.0));
        } else {
            e_dt = exp(-dt);
            double om_e = 1.0 - e_dt;
            w0 = om_e - (om_e - dt * e_dt) / dt;
            w1 = (om_e - dt * e_dt) / dt;
        }
        double I0 = 0.0;
        double atten = 1.0;
        for (uint32_t i = 0u; i + 1u < n_tau; i++) {
            I0 += atten * (w0 * S[i] + w1 * S[i + 1u]);
            atten *= e_dt;
        }
        // Semi-infinite tail B(tau_max + u) = S(tau_max) + s0*beta*u
        if (atten > 0.0) {
            I0 += atten * (S[n_tau - 1u] + s0 * beta * mu);
        }
        int_out[j] = (float)I0;
    }
}

typedef struct stellar_job {
    const float *models_in;
    const float *mu_grid;
    float *struct_out;
    float *profile_out;
    float *intensity_out;
    uint32_t m0, m1, n_steps, n_mu, n_tau;
    float tau_max;
    int want_stats;
    _Atomic uint32_t status_flags;
    double part_tot[BM_COSMO_MAX_THREADS];
    double part_aux[BM_COSMO_MAX_THREADS];
    double part_sc[BM_COSMO_MAX_THREADS];
    double part_ss[BM_COSMO_MAX_THREADS];
    double part_pk[BM_COSMO_MAX_THREADS];
    uint32_t part_surf[BM_COSMO_MAX_THREADS];
} stellar_job;

static void stellar_worker(void *raw, uint32_t tid, uint32_t parts)
{
    stellar_job *jb = (stellar_job *)raw;
    uint32_t total = jb->m1 - jb->m0;
    uint32_t lo = jb->m0 + (uint32_t)(((uint64_t)total * tid) / parts);
    uint32_t hi = jb->m0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / parts);
    const uint32_t n_steps = jb->n_steps;
    const uint32_t n_mu = jb->n_mu, n_tau = jb->n_tau;
    const double tau_max = (double)jb->tau_max;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t n_surf = 0u, fl = 0u;

    for (uint32_t m = lo; m < hi; m++) {
        const float *mp = jb->models_in + (size_t)m * 8u;
        int bad_nf = 0;
        for (int k = 0; k < 8; k++) {
            if (!isfinite(mp[k])) { bad_nf = 1; break; }
        }
        if (bad_nf) { fl |= CS_ST_NONFINITE; continue; }

        float mf = mp[0], np_f = mp[1], y0_f = mp[2], mue_f = mp[3];
        float xm_f = mp[4], s0_f = mp[5], alb_f = mp[6], bg_f = mp[7];
        if ((mf != 0.0f && mf != 1.0f) || !check_pos_f32(mue_f) ||
            !check_pos_f32(xm_f) || !check_pos_f32(s0_f) || alb_f < 0.0f ||
            alb_f >= 1.0f || bg_f < 0.0f) {
            fl |= CS_ST_RANGE;
            continue;
        }
        int mode = (int)mf;
        if (mode == 0 && (np_f < 0.0f || np_f > 5.0f)) {
            fl |= CS_ST_RANGE;
            continue;
        }
        if (mode == 1 && !(y0_f > 1.0f)) {
            fl |= CS_ST_RANGE;
            continue;
        }

        double n_poly = (double)np_f;
        double y0 = (double)y0_f;
        double inv_y0 = (mode == 1) ? (1.0 / y0) : 0.0;
        double inv_y02 = inv_y0 * inv_y0;
        double mu_e = (double)mue_f;
        double xi_max = (double)xm_f;
        double h = xi_max / (double)n_steps;
        double y_surf = inv_y0;

        float *prof = jb->profile_out
                          ? (jb->profile_out + (size_t)m * (n_steps + 1u))
                          : NULL;
        if (prof != NULL) prof[0] = 1.0f;

        // Step 0 -> h via exact Taylor expansion at xi = 0 (singularity-free!)
        double y1, y2, y3;
        if (mode == 0) {
            double h2 = h * h, h4 = h2 * h2, h6 = h4 * h2;
            double c6 = n_poly * (8.0 * n_poly - 5.0);
            y1 = 1.0 - h2 / 6.0 + (n_poly / 120.0) * h4 - (c6 / 15120.0) * h6;
            y2 = -h / 3.0 + (n_poly / 30.0) * h2 * h - (c6 / 2520.0) * h4 * h;
            y3 = (h4 * h) / 15.0; // \int_0^h xi * (xi^3 / 3) * 1 dxi = h^5 / 15
        } else {
            double c0 = (1.0 - inv_y02) * sqrt(1.0 - inv_y02);
            double c1 = 3.0 * sqrt(1.0 - inv_y02);
            double h2 = h * h, h4 = h2 * h2;
            y1 = 1.0 - (c0 / 6.0) * h2 + (c0 * c1 / 120.0) * h4;
            y2 = -(c0 / 3.0) * h + (c0 * c1 / 30.0) * h2 * h;
            y3 = (c0 * c0 * h4 * h) / 15.0;
        }
        if (prof != NULL) prof[1] = (y1 > y_surf) ? (float)y1 : (float)y_surf;

        double xi_1 = xi_max, theta_end = y1, dtheta_1 = y2, w_grav = y3;
        int found_surf = 0;
        double max_hydro_res = 0.0;
        double prev_y1 = 1.0, prev_y2 = 0.0, prev_y3 = 0.0, prev_xi = 0.0;
        double prev2_y2 = 0.0;

        if (y1 <= y_surf) {
            found_surf = 1;
            prev_xi = 0.0; prev_y1 = 1.0; prev_y2 = 0.0; prev_y3 = 0.0;
        }

        for (uint32_t k = 1u; k < n_steps; k++) {
            double xi = (double)k * h;
            if (found_surf) {
                if (prof == NULL) break;
                prof[k + 1u] = (float)y_surf;
                continue;
            }
            prev2_y2 = prev_y2;
            prev_xi = xi;
            prev_y1 = y1;
            prev_y2 = y2;
            prev_y3 = y3;
            stellar_rk4_step(mode, xi, h, n_poly, inv_y02, &y1, &y2, &y3);

            // Check interior hydrostatic equilibrium residual at k >= 2
            if (k >= 2u && y1 > y_surf + 1e-4 && prev_y1 > y_surf + 1e-4) {
                double d2_fd = (y2 - prev2_y2) / (2.0 * h);
                double res = fabs(d2_fd + 2.0 * prev_y2 / xi +
                                  poly_src_d(mode, prev_y1, n_poly, inv_y02));
                if (res > max_hydro_res) max_hydro_res = res;
            }

            if (y1 <= y_surf) {
                found_surf = 1;
                // Hermite initial bracket + 3 RK4-Newton shooting polish steps
                double s = h * (prev_y1 - y_surf) / fmax(prev_y1 - y1, 1e-30);
                if (s < 0.0) s = 0.0;
                if (s > h) s = h;
                double ty1 = prev_y1, ty2 = prev_y2, ty3 = prev_y3;
                for (int it = 0; it < 4; it++) {
                    ty1 = prev_y1; ty2 = prev_y2; ty3 = prev_y3;
                    if (s > 0.0) {
                        stellar_rk4_step(mode, prev_xi, s, n_poly, inv_y02,
                                         &ty1, &ty2, &ty3);
                    }
                    double fval = ty1 - y_surf;
                    if (fabs(fval) <= 1e-13 || fabs(ty2) <= 1e-30) break;
                    s -= fval / ty2;
                    if (s < 0.0) s = 0.0;
                    if (s > h) s = h;
                }
                xi_1 = prev_xi + s;
                theta_end = y_surf;
                dtheta_1 = ty2;
                w_grav = ty3;
                if (prof != NULL) prof[k + 1u] = (float)y_surf;
            } else {
                xi_1 = xi + h;
                theta_end = y1;
                dtheta_1 = y2;
                w_grav = y3;
                if (prof != NULL) prof[k + 1u] = (float)y1;
            }
        }
        if (found_surf) n_surf++;

        double mass_dim = -xi_1 * xi_1 * dtheta_1;
        double rho_ratio =
            (fabs(dtheta_1) > 1e-30) ? (-xi_1 / (3.0 * dtheta_1)) : 0.0;
        double bind_coeff =
            (mass_dim > 1e-30) ? ((w_grav * xi_1) / (mass_dim * mass_dim)) : 0.0;
        double mass_phys =
            (mode == 1)
                ? ((BM_COSMO_MCH0_MSUN / (mu_e * mu_e)) *
                   (mass_dim / 2.01823595))
                : (mass_dim / (mu_e * mu_e));

        float out8[8] = {
            (float)xi_1,       (float)theta_end,  (float)dtheta_1,
            (float)mass_dim,   (float)rho_ratio,  (float)bind_coeff,
            (float)mass_phys,  (float)max_hydro_res,
        };
        float *sdst = jb->struct_out + (size_t)m * 8u;
        for (int c = 0; c < 8; c++) {
            if (!isfinite(out8[c])) fl |= CS_ST_NONFINITE;
            sdst[c] = out8[c];
        }
        if (jb->intensity_out != NULL) {
            float *idst = jb->intensity_out + (size_t)m * n_mu;
            stellar_atmosphere_d((double)s0_f, (double)alb_f, (double)bg_f,
                                 n_tau, tau_max, jb->mu_grid, n_mu, idst);
            for (uint32_t j = 0u; j < n_mu; j++) {
                if (!isfinite(idst[j])) fl |= CS_ST_NONFINITE;
            }
        }
        if (jb->want_stats) {
            tot += (double)out8[0];
            aux += (double)out8[3];
            for (int c = 0; c < 8; c++) {
                double v = (double)out8[c];
                ssq_add_d(&sc, &ss, v);
                if (fabs(v) > pk) pk = fabs(v);
            }
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&jb->status_flags, fl, memory_order_relaxed);
    jb->part_tot[tid] = tot;
    jb->part_aux[tid] = aux;
    jb->part_sc[tid] = sc;
    jb->part_ss[tid] = ss;
    jb->part_pk[tid] = pk;
    jb->part_surf[tid] = n_surf;
}

BM_COSMO_HIDDEN bm_status bm_cosmo_cpu_stellar_range(
    const float *models_in, const float *mu_grid_in, float *struct_out,
    float *profile_out, float *intensity_out,
    const bm_cosmo_stellar_params *params, uint32_t m0, uint32_t m1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *surf_out)
{
    uint32_t mfl = 0u;
    if (intensity_out != NULL) {
        if (params->n_mu == 0u || mu_grid_in == NULL) return BM_ERR_ARG;
        for (uint32_t j = 0u; j < params->n_mu; j++) {
            float mu = mu_grid_in[j];
            if (!isfinite(mu)) mfl |= CS_ST_NONFINITE;
            else if (!check_pos_f32(mu) || mu > 1.0f) mfl |= CS_ST_RANGE;
        }
    }
    if ((mfl & CS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((mfl & CS_ST_RANGE) != 0u) {
        if (!scan_finite_f32(models_in + (size_t)m0 * 8u, (size_t)(m1 - m0) * 8u)) {
            return BM_ERR_NONFINITE;
        }
        return BM_ERR_RANGE;
    }

    int want_stats = (tot_out != NULL);
    stellar_job jb;
    memset(&jb, 0, sizeof jb);
    jb.models_in = models_in;
    jb.mu_grid = mu_grid_in;
    jb.struct_out = struct_out;
    jb.profile_out = profile_out;
    jb.intensity_out = intensity_out;
    jb.m0 = m0;
    jb.m1 = m1;
    jb.n_steps = params->n_steps;
    jb.n_mu = params->n_mu;
    jb.n_tau = params->n_tau;
    jb.tau_max = params->tau_max;
    jb.want_stats = want_stats;
    atomic_init(&jb.status_flags, 0u);

    uint32_t parts = resolve_threads(params->threads, m1 - m0, 16u);
    cs_pool_run(stellar_worker, &jb, parts);

    uint32_t fl = atomic_load_explicit(&jb.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t ns = 0u;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += jb.part_tot[t];
            aux += jb.part_aux[t];
            ssq_merge_d(&sc, &ss, jb.part_sc[t], jb.part_ss[t]);
            if (jb.part_pk[t] > pk) pk = jb.part_pk[t];
            ns += jb.part_surf[t];
        }
        *tot_out = tot;
        if (aux_out) *aux_out = aux;
        if (sc_out) *sc_out = sc;
        if (ss_out) *ss_out = ss;
        if (pk_out) *pk_out = pk;
        if (surf_out) *surf_out = ns;
    }
    return BM_OK;
}

bm_status bm_cpu_cosmo_stellar_f32(const float *models_in,
                                   const float *mu_grid_in, float *struct_out,
                                   float *profile_out, float *intensity_out,
                                   const bm_cosmo_stellar_params *params,
                                   bm_cosmo_info *info)
{
    bm_status st = bm_cosmo_stellar_params_check(params);
    if (st != BM_OK) return st;
    if (models_in == NULL || struct_out == NULL) return BM_ERR_ARG;
    const size_t nm = params->n_models;
    const cs_ptr_range ins[2] = {
        {models_in, nm * 8u * sizeof(float)},
        {mu_grid_in, intensity_out ? (size_t)params->n_mu * sizeof(float) : 0u},
    };
    const cs_ptr_range outs[3] = {
        {struct_out, nm * 8u * sizeof(float)},
        {profile_out, profile_out ? nm * ((size_t)params->n_steps + 1u) * sizeof(float) : 0u},
        {intensity_out, intensity_out ? nm * params->n_mu * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t n_surf = 0u;
    st = bm_cosmo_cpu_stellar_range(
        models_in, mu_grid_in, struct_out, profile_out, intensity_out, params,
        0u, params->n_models, info ? &tot : NULL, info ? &aux : NULL,
        info ? &sc : NULL, info ? &ss : NULL, info ? &pk : NULL,
        info ? &n_surf : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_models;
        info->iterations = params->n_steps;
        info->counts[0] = n_surf;
        info->total_value = tot / (double)nm;
        info->aux_value = aux / (double)nm;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / (8.0 * (double)nm)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}
