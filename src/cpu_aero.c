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

#include <baremetal/aero.h>
#include <baremetal/lapack.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Aerodynamics & Aeroelasticity
// engine. Emits zero SVE instructions outside streaming mode and makes zero
// Apple compute framework calls.

#define AERO_HIDDEN __attribute__((visibility("hidden")))
extern AERO_HIDDEN bm_status bm_cpu_lapack_gemm_f32_sub(
    size_t m, size_t n, size_t k, const float *a, size_t lda, int ta,
    const float *b, size_t ldb, int tb, float *c, size_t ldc);
extern AERO_HIDDEN void bm_cpu_lapack_laswp_f32(
    float *a, size_t lda, size_t c0, size_t c1, size_t k1, size_t k2,
    const int32_t *ipiv, int rev);
#define AERO_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define AERO_ST_NONFINITE 1u
#define AERO_ST_RANGE 2u
#define AERO_ST_MEMORY 4u
#define AERO_PI 3.14159265358979323846
#define AERO_PI_F 3.14159265358979323846f
#define AERO_HALF_PI_F 1.57079632679489661923f
#define AERO_INV_2PI_F 0.15915494309189533577f
#define AERO_INV_4PI_F 0.07957747154594766788f

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch
// ---------------------------------------------------------------------------

static pthread_once_t g_aero_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_aero_pcores = 1u;

static void detect_aero_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_AERO_MAX_THREADS) cores = BM_AERO_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_aero_pcores = cores;
}

AERO_HIDDEN uint32_t bm_aero_pcores(void)
{
    pthread_once(&g_aero_pcores_once, detect_aero_pcores);
    return g_aero_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_aero_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define AERO_TLS_SLOTS 16u

typedef struct aero_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} aero_tls_slot;

typedef struct aero_tls_pool {
    aero_tls_slot slots[AERO_TLS_SLOTS];
} aero_tls_pool;

static pthread_once_t g_aero_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_aero_tls_key;

static void aero_tls_destroy(void *p)
{
    aero_tls_pool *tp = (aero_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < AERO_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void aero_tls_key_init(void)
{
    pthread_key_create(&g_aero_tls_key, aero_tls_destroy);
}

static void *aero_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_aero_tls_once, aero_tls_key_init);
        aero_tls_pool *tp = (aero_tls_pool *)pthread_getspecific(g_aero_tls_key);
        if (tp == NULL) {
            tp = (aero_tls_pool *)calloc(1u, sizeof(aero_tls_pool));
            if (tp != NULL) pthread_setspecific(g_aero_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < AERO_TLS_SLOTS; i++) {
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

static void aero_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < AERO_TLS_SLOTS) {
        aero_tls_pool *tp = (aero_tls_pool *)pthread_getspecific(g_aero_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Safe Scaling & Diagnostics Helpers
// ---------------------------------------------------------------------------

typedef struct aero_ptr_range {
    const void *ptr;
    size_t len;
} aero_ptr_range;

static inline int ptr_ranges_overlap(aero_ptr_range a, aero_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const aero_ptr_range *outs, size_t n_outs,
                              const aero_ptr_range *ins, size_t n_ins)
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
    if ((fl & AERO_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & AERO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & AERO_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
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
    } else if (b_sc >= *sc) {
        double r = (*sc) / b_sc;
        *ss = b_ss + (*ss) * (r * r);
        *sc = b_sc;
    } else {
        double r = b_sc / (*sc);
        *ss += b_ss * (r * r);
    }
}

static inline double ssq_rms_d(double sc, double ss, size_t n)
{
    if (n == 0u || sc == 0.0 || !isfinite(sc) || !isfinite(ss)) return 0.0;
    return sc * sqrt(ss / (double)n);
}

// Pure normal-mode ARM64 NEON finiteness check with explicit vceqq_f32 NaN
// detection before any vmaxq_f32 call (fmaxnm silently suppresses NaN).
static inline int check_all_finite_neon(const float *a, size_t n)
{
    size_t i = 0u;
    if (n >= 4u) {
        uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
        uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
        for (; i + 4u <= n; i += 4u) {
            uint32x4_t u = vld1q_u32((const uint32_t *)(a + i));
            uint32x4_t nf = vceqq_u32(vandq_u32(u, exp_mask), exp_mask);
            ok = vbicq_u32(ok, nf);
        }
        if (vminvq_u32(ok) == 0u) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static inline float norm3_safe_f32(float x, float y, float z)
{
    float ax = fabsf(x), ay = fabsf(y), az = fabsf(z);
    float m = ax > ay ? ax : ay;
    if (az > m) m = az;
    if (m == 0.0f) return 0.0f;
    float sx = x / m, sy = y / m, sz = z / m;
    return m * sqrtf(sx * sx + sy * sy + sz * sz);
}

// ---------------------------------------------------------------------------
// Exact Phase-Cancelled Baremetal Theodorsen Function C(k) = F(k) + i*G(k)
// ---------------------------------------------------------------------------

static inline void aero_theodorsen_eval(float k, float *f_out, float *g_out)
{
    if (k <= 1.0e-7f) {
        *f_out = 1.0f;
        *g_out = 0.0f;
        return;
    }
    if (k <= 3.0f) {
        float t = k / 3.0f;
        float t2 = t * t;
        float j0 =
            1.0f +
            t2 * (-2.2499997f +
                  t2 * (1.2656208f +
                        t2 * (-0.3163866f +
                              t2 * (0.0444479f +
                                    t2 * (-0.0039444f + t2 * 0.0002100f)))));
        float j1 =
            k *
            (0.5f +
             t2 * (-0.56249985f +
                   t2 * (0.21093573f +
                         t2 * (-0.03954289f +
                               t2 * (0.00443319f +
                                     t2 * (-0.00031761f +
                                           t2 * 0.00001109f))))));
        float ln = (2.0f / AERO_PI_F) * logf(0.5f * k);
        float y0 =
            ln * j0 + 0.36746691f +
            t2 * (0.60559366f +
                  t2 * (-0.74350384f +
                        t2 * (0.25300117f +
                              t2 * (-0.04261214f +
                                    t2 * (0.00427916f - t2 * 0.00024846f)))));
        // Scale by k to eliminate 1/k overflow near k -> 0+
        float ky1 =
            k * ln * j1 + (-0.6366198f +
                           t2 * (0.2212091f +
                                 t2 * (2.1682709f +
                                       t2 * (-1.3164827f +
                                             t2 * (0.3123951f +
                                                   t2 * (-0.0400976f +
                                                         t2 * 0.0027873f))))));
        float kj1 = k * j1;
        float dr = k * (j1 + y0);
        float di = k * j0 - ky1;
        float m = fabsf(dr) > fabsf(di) ? fabsf(dr) : fabsf(di);
        float sr = dr / m, si = di / m;
        float nr = kj1 / m, ni = -ky1 / m;
        float den = sr * sr + si * si;
        *f_out = (nr * sr + ni * si) / den;
        *g_out = (ni * sr - nr * si) / den;
        return;
    }
    // Exact modulus-phase cancellation for k > 3 (zero trig phase loss)
    float t = 3.0f / k;
    float f0 =
        0.79788456f +
        t * (-0.00000077f +
             t * (-0.00552740f +
                  t * (-0.00009512f +
                       t * (0.00137237f +
                            t * (-0.00072805f + t * 0.00014476f)))));
    float f1 =
        0.79788456f +
        t * (0.00000156f +
             t * (0.01659667f +
                  t * (0.00017105f +
                       t * (-0.00249511f +
                            t * (0.00113653f - t * 0.00020033f)))));
    float p0 =
        t * (-0.04166397f +
             t * (-0.00003954f +
                  t * (0.00262573f +
                       t * (-0.00054125f +
                            t * (-0.00029333f + t * 0.00013558f)))));
    float p1 =
        t * (0.12499612f +
             t * (0.00005650f +
                  t * (-0.00637879f +
                       t * (0.00074348f +
                            t * (0.00079824f - t * 0.00029166f)))));
    float dphi = p1 - p0;
    float r = f1 / f0;
    float a = r * cosf(dphi);
    float b = r * sinf(dphi);
    float op = 1.0f + a;
    float den = op * op + b * b;
    *f_out = (a * op + b * b) / den;
    *g_out = -b / den;
}

bm_status bm_aero_theodorsen_f32(float k, float *f_out, float *g_out)
{
    if (f_out == NULL || g_out == NULL) return BM_ERR_ARG;
    if (!isfinite(k)) return BM_ERR_NONFINITE;
    if (k < 0.0f) return BM_ERR_RANGE;
    aero_theodorsen_eval(k, f_out, g_out);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_aero_vlm_params bm_aero_vlm_params_default(uint32_t n_panels,
                                              uint32_t n_conds, float s_ref,
                                              float b_ref, float c_ref)
{
    bm_aero_vlm_params p;
    memset(&p, 0, sizeof p);
    p.n_panels = n_panels;
    p.n_conds = n_conds;
    p.s_ref = s_ref;
    p.b_ref = b_ref;
    p.c_ref = c_ref;
    p.core_rad = 1.0e-5f;
    return p;
}

bm_aero_panel2d_params bm_aero_panel2d_params_default(
    uint32_t batch, uint32_t n_panels, bm_aero_panel2d_comp comp)
{
    bm_aero_panel2d_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_panels = n_panels;
    p.comp = comp;
    p.x_ref = 0.25f;
    p.y_ref = 0.0f;
    return p;
}

bm_aero_bl_params bm_aero_bl_params_default(uint32_t batch,
                                            uint32_t n_stations)
{
    bm_aero_bl_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_stations = n_stations;
    p.h_sep_turb = 2.4f;
    return p;
}

bm_aero_ll_params bm_aero_ll_params_default(uint32_t batch,
                                            uint32_t n_stations)
{
    bm_aero_ll_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_stations = n_stations;
    p.max_iters = 40u;
    p.tol = 1.0e-5f;
    return p;
}

bm_aero_bemt_params bm_aero_bemt_params_default(uint32_t batch,
                                                uint32_t n_stations,
                                                uint32_t n_blades,
                                                bm_aero_bemt_regime regime,
                                                float r_hub, float r_tip)
{
    bm_aero_bemt_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_stations = n_stations;
    p.n_blades = n_blades;
    p.regime = regime;
    p.r_hub = r_hub;
    p.r_tip = r_tip;
    p.max_iters = 60u;
    p.tol = 1.0e-6f;
    return p;
}

bm_aero_flutter_params bm_aero_flutter_params_default(uint32_t batch,
                                                      uint32_t n_modes)
{
    bm_aero_flutter_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_modes = n_modes;
    p.n_speeds = 1u;
    p.max_iters = 20u;
    p.tol = 1.0e-5f;
    return p;
}

bm_status bm_aero_vlm_params_check(const bm_aero_vlm_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->s_ref) || !isfinite(p->b_ref) || !isfinite(p->c_ref) ||
        !isfinite(p->x_ref) || !isfinite(p->y_ref) || !isfinite(p->z_ref) ||
        !isfinite(p->core_rad)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_panels == 0u || p->n_panels > BM_AERO_MAX_VLM_PANELS ||
        p->n_conds == 0u || p->s_ref <= 0.0f || p->b_ref <= 0.0f ||
        p->c_ref <= 0.0f || p->core_rad < 0.0f ||
        p->threads > BM_AERO_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t n = p->n_panels, c = p->n_conds;
    uint64_t bytes = (n * n * 2ull + c * n * 2ull + c * 14ull + n * 13ull) * 4ull;
    if (bytes > AERO_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    return BM_OK;
}

bm_status bm_aero_panel2d_params_check(const bm_aero_panel2d_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->x_ref) || !isfinite(p->y_ref)) return BM_ERR_NONFINITE;
    if (p->batch == 0u || p->n_panels < 4u ||
        p->n_panels > BM_AERO_MAX_PANEL2D_N ||
        p->comp < BM_AERO_COMP_INCOMP || p->comp > BM_AERO_COMP_KARMAN_TSIEN ||
        p->threads > BM_AERO_MAX_THREADS ||
        (p->flags & ~BM_AERO_PANEL2D_FLAG_SHARED_GEOM) != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t b = p->batch, n = p->n_panels;
    if (b * (n + 1ull) * 8ull > AERO_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    return BM_OK;
}

bm_status bm_aero_bl_params_check(const bm_aero_bl_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->h_sep_turb) || !isfinite(p->x_tr_forced)) {
        return BM_ERR_NONFINITE;
    }
    if (p->batch == 0u || p->n_stations < 2u ||
        p->n_stations > BM_AERO_MAX_BL_STATIONS ||
        (p->h_sep_turb != 0.0f &&
         (p->h_sep_turb < 1.8f || p->h_sep_turb > 4.0f)) ||
        p->x_tr_forced < 0.0f || p->threads > BM_AERO_MAX_THREADS ||
        p->flags != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t b = p->batch, s = p->n_stations;
    if (b * s * 20ull > AERO_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    return BM_OK;
}

bm_status bm_aero_ll_params_check(const bm_aero_ll_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->batch == 0u || p->n_stations < 4u ||
        p->n_stations > BM_AERO_MAX_LL_STATIONS ||
        p->n_polar == 1u || p->n_polar > BM_AERO_MAX_LL_POLAR ||
        p->max_iters > 200u || p->tol < 0.0f || p->tol > 0.1f ||
        p->threads > BM_AERO_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t b = p->batch, m = p->n_stations;
    if (b * m * 24ull > AERO_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    return BM_OK;
}

bm_status bm_aero_bemt_params_check(const bm_aero_bemt_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->r_hub) || !isfinite(p->r_tip) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (p->batch == 0u || p->n_stations < 2u ||
        p->n_stations > BM_AERO_MAX_BEMT_STATIONS || p->n_blades == 0u ||
        p->n_blades > 32u || p->regime < BM_AERO_BEMT_TURBINE ||
        p->regime > BM_AERO_BEMT_PROPELLER || p->r_hub < 0.0f ||
        p->r_tip <= p->r_hub || p->max_iters > 200u || p->tol < 0.0f ||
        p->tol > 1.0e-2f || p->threads > BM_AERO_MAX_THREADS ||
        (p->flags & ~BM_AERO_BEMT_FLAG_NO_TIP_LOSS) != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t b = p->batch, nr = p->n_stations;
    if (b * nr * 24ull > AERO_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    return BM_OK;
}

bm_status bm_aero_flutter_params_check(const bm_aero_flutter_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tol)) return BM_ERR_NONFINITE;
    uint32_t ns = p->n_speeds == 0u ? 1u : p->n_speeds;
    if (p->batch == 0u || p->n_modes == 0u ||
        p->n_modes > BM_AERO_MAX_FLUTTER_MODES || (p->batch % ns) != 0u ||
        p->max_iters > 100u || p->tol < 0.0f || p->tol > 0.1f ||
        p->threads > BM_AERO_MAX_THREADS ||
        (p->flags & ~BM_AERO_FLUTTER_FLAG_SHARED_MATS) != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t b = p->batch, nm = p->n_modes;
    uint64_t mat_b = (p->flags & BM_AERO_FLUTTER_FLAG_SHARED_MATS) ? 1ull : b;
    if (mat_b * nm * nm * 32ull + b * nm * 20ull > AERO_MAX_RAM_BYTES) {
        return BM_ERR_MEMORY;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Small Dense Pivoted LU (Real & Complex) and Francis Double-Shift QR
// ---------------------------------------------------------------------------

// In-place row-major real pivoted LU factorization + single/multi-RHS solve.
// Returns 0 on success, -1 on singular pivot, -2 on non-finite value.
// Pure normal-mode ARM64 NEON blocked LU factorization (NB=16 with 4x8
// register-blocked outer-product trailing update). Zero SVE, zero extra RAM.
static int dense_lu_factor_f32(float *A, uint32_t *piv, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) piv[i] = i;
    const uint32_t NB = 16u;
    for (uint32_t k0 = 0u; k0 < n; k0 += NB) {
        uint32_t kb = (n - k0) < NB ? (n - k0) : NB;
        uint32_t k1 = k0 + kb;
        // 1. Factor panel columns [k0, k1) across rows [k0, n)
        for (uint32_t k = k0; k < k1; k++) {
            uint32_t best = k;
            float mx = fabsf(A[(size_t)k * n + k]);
            if (!isfinite(mx)) return -2;
            for (uint32_t i = k + 1u; i < n; i++) {
                float v = fabsf(A[(size_t)i * n + k]);
                if (!isfinite(v)) return -2;
                if (v > mx) {
                    mx = v;
                    best = i;
                }
            }
            if (mx <= 1.0e-30f) return -1;
            if (best != k) {
                uint32_t tp = piv[k];
                piv[k] = piv[best];
                piv[best] = tp;
                float *rk = A + (size_t)k * n;
                float *rb = A + (size_t)best * n;
                uint32_t j = 0u;
                for (; j + 4u <= n; j += 4u) {
                    float32x4_t vk = vld1q_f32(rk + j);
                    float32x4_t vb = vld1q_f32(rb + j);
                    vst1q_f32(rk + j, vb);
                    vst1q_f32(rb + j, vk);
                }
                for (; j < n; j++) {
                    float t = rk[j];
                    rk[j] = rb[j];
                    rb[j] = t;
                }
            }
            float akk = A[(size_t)k * n + k];
            const float *rk = A + (size_t)k * n;
            for (uint32_t i = k + 1u; i < n; i++) {
                float *ri = A + (size_t)i * n;
                float lik = ri[k] / akk;
                if (!isfinite(lik)) return -2;
                ri[k] = lik;
                for (uint32_t j = k + 1u; j < k1; j++) ri[j] -= lik * rk[j];
            }
        }
        if (k1 >= n) break;
        // 2. Solve U12 in-place: L11 * U12 = A12 (rows [k0, k1), cols [k1, n))
        for (uint32_t i = k0 + 1u; i < k1; i++) {
            float *ri = A + (size_t)i * n;
            for (uint32_t p = k0; p < i; p++) {
                const float *rp = A + (size_t)p * n;
                float32x4_t vlp = vdupq_n_f32(ri[p]);
                uint32_t j = k1;
                for (; j + 8u <= n; j += 8u) {
                    vst1q_f32(ri + j, vfmsq_f32(vld1q_f32(ri + j), vlp, vld1q_f32(rp + j)));
                    vst1q_f32(ri + j + 4u, vfmsq_f32(vld1q_f32(ri + j + 4u), vlp, vld1q_f32(rp + j + 4u)));
                }
                for (; j + 4u <= n; j += 4u) {
                    vst1q_f32(ri + j, vfmsq_f32(vld1q_f32(ri + j), vlp, vld1q_f32(rp + j)));
                }
                for (; j < n; j++) ri[j] -= ri[p] * rp[j];
            }
        }
        // 3. Trailing update A22 -= L21 * U12 with 4x8 NEON register blocking
        uint32_t i = k1;
        for (; i + 4u <= n; i += 4u) {
            float *r0 = A + (size_t)(i + 0u) * n;
            float *r1 = A + (size_t)(i + 1u) * n;
            float *r2 = A + (size_t)(i + 2u) * n;
            float *r3 = A + (size_t)(i + 3u) * n;
            uint32_t j = k1;
            for (; j + 8u <= n; j += 8u) {
                float32x4_t c00 = vld1q_f32(r0 + j), c01 = vld1q_f32(r0 + j + 4u);
                float32x4_t c10 = vld1q_f32(r1 + j), c11 = vld1q_f32(r1 + j + 4u);
                float32x4_t c20 = vld1q_f32(r2 + j), c21 = vld1q_f32(r2 + j + 4u);
                float32x4_t c30 = vld1q_f32(r3 + j), c31 = vld1q_f32(r3 + j + 4u);
                for (uint32_t p = k0; p < k1; p++) {
                    const float *up = A + (size_t)p * n + j;
                    float32x4_t u0 = vld1q_f32(up), u1 = vld1q_f32(up + 4u);
                    float32x4_t l0 = vdupq_n_f32(r0[p]);
                    float32x4_t l1 = vdupq_n_f32(r1[p]);
                    float32x4_t l2 = vdupq_n_f32(r2[p]);
                    float32x4_t l3 = vdupq_n_f32(r3[p]);
                    c00 = vfmsq_f32(c00, l0, u0); c01 = vfmsq_f32(c01, l0, u1);
                    c10 = vfmsq_f32(c10, l1, u0); c11 = vfmsq_f32(c11, l1, u1);
                    c20 = vfmsq_f32(c20, l2, u0); c21 = vfmsq_f32(c21, l2, u1);
                    c30 = vfmsq_f32(c30, l3, u0); c31 = vfmsq_f32(c31, l3, u1);
                }
                vst1q_f32(r0 + j, c00); vst1q_f32(r0 + j + 4u, c01);
                vst1q_f32(r1 + j, c10); vst1q_f32(r1 + j + 4u, c11);
                vst1q_f32(r2 + j, c20); vst1q_f32(r2 + j + 4u, c21);
                vst1q_f32(r3 + j, c30); vst1q_f32(r3 + j + 4u, c31);
            }
            for (; j < n; j++) {
                float s0 = r0[j], s1 = r1[j], s2 = r2[j], s3 = r3[j];
                for (uint32_t p = k0; p < k1; p++) {
                    float up = A[(size_t)p * n + j];
                    s0 -= r0[p] * up; s1 -= r1[p] * up;
                    s2 -= r2[p] * up; s3 -= r3[p] * up;
                }
                r0[j] = s0; r1[j] = s1; r2[j] = s2; r3[j] = s3;
            }
        }
        for (; i < n; i++) {
            float *ri = A + (size_t)i * n;
            uint32_t j = k1;
            for (; j + 4u <= n; j += 4u) {
                float32x4_t c0 = vld1q_f32(ri + j);
                for (uint32_t p = k0; p < k1; p++) {
                    c0 = vfmsq_f32(c0, vdupq_n_f32(ri[p]), vld1q_f32(A + (size_t)p * n + j));
                }
                vst1q_f32(ri + j, c0);
            }
            for (; j < n; j++) {
                float s = ri[j];
                for (uint32_t p = k0; p < k1; p++) s -= ri[p] * A[(size_t)p * n + j];
                ri[j] = s;
            }
        }
    }
    return 0;
}

static void dense_lu_solve_vec_f32(const float *LU, const uint32_t *piv,
                                   const float *b, float *x, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) x[i] = b[piv[i]];
    for (uint32_t i = 1u; i < n; i++) {
        const float *ri = LU + (size_t)i * n;
        float s = x[i];
        uint32_t j = 0u;
        float32x4_t vs = vdupq_n_f32(0.0f);
        for (; j + 4u <= i; j += 4u) {
            vs = vfmaq_f32(vs, vld1q_f32(ri + j), vld1q_f32(x + j));
        }
        s -= vaddvq_f32(vs);
        for (; j < i; j++) s -= ri[j] * x[j];
        x[i] = s;
    }
    for (uint32_t ii = n; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        const float *ri = LU + (size_t)i * n;
        float s = x[i];
        uint32_t j = i + 1u;
        float32x4_t vs = vdupq_n_f32(0.0f);
        for (; j + 4u <= n; j += 4u) {
            vs = vfmaq_f32(vs, vld1q_f32(ri + j), vld1q_f32(x + j));
        }
        s -= vaddvq_f32(vs);
        for (; j < n; j++) s -= ri[j] * x[j];
        x[i] = s / ri[i];
    }
}

// Small complex pivoted LU solve: (Ar + i*Ai) * (xr + i*xi) = (br + i*bi).
// Overwrites Ar, Ai, br, bi in place; writes solution into xr, xi.
static int dense_clu_solve_f32(float *Ar, float *Ai, float *br, float *bi,
                               float *xr, float *xi, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t best = k;
        float mx = 0.0f;
        for (uint32_t i = k; i < n; i++) {
            float r = Ar[(size_t)i * n + k], im = Ai[(size_t)i * n + k];
            if (!isfinite(r) || !isfinite(im)) return -2;
            float mag = fabsf(r) + fabsf(im);
            if (mag > mx) {
                mx = mag;
                best = i;
            }
        }
        if (mx <= 1.0e-30f) return -1;
        if (best != k) {
            for (uint32_t j = k; j < n; j++) {
                float tr = Ar[(size_t)k * n + j];
                float ti = Ai[(size_t)k * n + j];
                Ar[(size_t)k * n + j] = Ar[(size_t)best * n + j];
                Ai[(size_t)k * n + j] = Ai[(size_t)best * n + j];
                Ar[(size_t)best * n + j] = tr;
                Ai[(size_t)best * n + j] = ti;
            }
            float tbr = br[k], tbi = bi[k];
            br[k] = br[best];
            bi[k] = bi[best];
            br[best] = tbr;
            bi[best] = tbi;
        }
        float pr = Ar[(size_t)k * n + k], pi_v = Ai[(size_t)k * n + k];
        float pm = fabsf(pr) > fabsf(pi_v) ? fabsf(pr) : fabsf(pi_v);
        float sr = pr / pm, si = pi_v / pm;
        float sden = sr * sr + si * si;
        for (uint32_t i = k + 1u; i < n; i++) {
            float ar = Ar[(size_t)i * n + k] / pm;
            float ai = Ai[(size_t)i * n + k] / pm;
            float lr = (ar * sr + ai * si) / sden;
            float li = (ai * sr - ar * si) / sden;
            if (!isfinite(lr) || !isfinite(li)) return -2;
            for (uint32_t j = k + 1u; j < n; j++) {
                float kr = Ar[(size_t)k * n + j], ki = Ai[(size_t)k * n + j];
                Ar[(size_t)i * n + j] -= lr * kr - li * ki;
                Ai[(size_t)i * n + j] -= lr * ki + li * kr;
            }
            br[i] -= lr * br[k] - li * bi[k];
            bi[i] -= lr * bi[k] + li * br[k];
        }
    }
    for (uint32_t ii = n; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        float sr = br[i], si = bi[i];
        for (uint32_t j = i + 1u; j < n; j++) {
            float ar = Ar[(size_t)i * n + j], ai = Ai[(size_t)i * n + j];
            sr -= ar * xr[j] - ai * xi[j];
            si -= ar * xi[j] + ai * xr[j];
        }
        float dr = Ar[(size_t)i * n + i], di = Ai[(size_t)i * n + i];
        float dm = fabsf(dr) > fabsf(di) ? fabsf(dr) : fabsf(di);
        if (dm <= 1.0e-30f || !isfinite(dm)) return -1;
        float cr = dr / dm, ci = di / dm;
        float den = cr * cr + ci * ci;
        float nr = sr / dm, ni = si / dm;
        xr[i] = (nr * cr + ni * ci) / den;
        xi[i] = (ni * cr - nr * ci) / den;
        if (!isfinite(xr[i]) || !isfinite(xi[i])) return -2;
    }
    return 0;
}

// In-place Householder reduction to upper Hessenberg form + Francis
// double-shift QR eigenvalue extraction (eigenvalues only, double internal
// accumulation for high accuracy on up to 64x64 real state-space matrices).
static int real_eigvals_qr(const float *A_in, uint32_t n, float *wr_out,
                           float *wi_out)
{
    double H[64 * 64];
    for (uint32_t i = 0u; i < n * n; i++) {
        if (!isfinite(A_in[i])) return -2;
        H[i] = (double)A_in[i];
    }
    // 1. Householder Hessenberg reduction
    for (uint32_t k = 0u; k + 2u < n; k++) {
        double scale = 0.0;
        for (uint32_t i = k + 1u; i < n; i++) {
            double a = fabs(H[i * n + k]);
            if (a > scale) scale = a;
        }
        if (scale == 0.0) continue;
        double sum = 0.0;
        for (uint32_t i = k + 1u; i < n; i++) {
            double v = H[i * n + k] / scale;
            H[i * n + k] = v;
            sum += v * v;
        }
        double g = H[(k + 1u) * n + k] >= 0.0 ? -sqrt(sum) : sqrt(sum);
        double h = sum - H[(k + 1u) * n + k] * g;
        H[(k + 1u) * n + k] -= g;
        // Apply P from left: H[k+1..n-1, k+1..n-1]
        for (uint32_t j = k + 1u; j < n; j++) {
            double f = 0.0;
            for (uint32_t i = k + 1u; i < n; i++) f += H[i * n + k] * H[i * n + j];
            f /= h;
            for (uint32_t i = k + 1u; i < n; i++) H[i * n + j] -= f * H[i * n + k];
        }
        // Apply P from right: H[0..n-1, k+1..n-1]
        for (uint32_t i = 0u; i < n; i++) {
            double f = 0.0;
            for (uint32_t j = k + 1u; j < n; j++) f += H[i * n + j] * H[j * n + k];
            f /= h;
            for (uint32_t j = k + 1u; j < n; j++) H[i * n + j] -= f * H[j * n + k];
        }
        H[(k + 1u) * n + k] = scale * g;
        for (uint32_t i = k + 2u; i < n; i++) H[i * n + k] = 0.0;
    }
    // 2. Francis double-shift QR iteration (EISPACK HQR)
    double norm = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t j0 = i > 0u ? i - 1u : 0u;
        for (uint32_t j = j0; j < n; j++) norm += fabs(H[i * n + j]);
    }
    if (norm == 0.0) {
        for (uint32_t i = 0u; i < n; i++) {
            wr_out[i] = 0.0f;
            wi_out[i] = 0.0f;
        }
        return 0;
    }
    const double eps = 2.220446049250313e-16;
    int nn = (int)n - 1;
    double t = 0.0;
    while (nn >= 0) {
        int iter = 0;
        int l = 0;
        do {
            for (l = nn; l >= 1; l--) {
                double s = fabs(H[(l - 1) * (int)n + (l - 1)]) +
                           fabs(H[l * (int)n + l]);
                if (s == 0.0) s = norm;
                if (fabs(H[l * (int)n + (l - 1)]) <= eps * s) {
                    H[l * (int)n + (l - 1)] = 0.0;
                    break;
                }
            }
            double x = H[nn * (int)n + nn];
            if (l == nn) {
                wr_out[nn] = (float)(x + t);
                wi_out[nn] = 0.0f;
                nn--;
            } else {
                double y = H[(nn - 1) * (int)n + (nn - 1)];
                double w = H[nn * (int)n + (nn - 1)] * H[(nn - 1) * (int)n + nn];
                if (l == nn - 1) {
                    double p = 0.5 * (y - x);
                    double q = p * p + w;
                    double zz = sqrt(fabs(q));
                    x += t;
                    if (q >= 0.0) {
                        zz = p + (p >= 0.0 ? zz : -zz);
                        wr_out[nn - 1] = (float)(x + zz);
                        wr_out[nn] = zz != 0.0 ? (float)(x - w / zz) : (float)(x + zz);
                        wi_out[nn - 1] = 0.0f;
                        wi_out[nn] = 0.0f;
                    } else {
                        wr_out[nn - 1] = (float)(x + p);
                        wr_out[nn] = (float)(x + p);
                        wi_out[nn - 1] = (float)zz;
                        wi_out[nn] = (float)(-zz);
                    }
                    nn -= 2;
                } else {
                    if (iter == 80) return -1;
                    if (iter == 10 || iter == 20 || iter == 40 || iter == 60) {
                        t += x;
                        for (int i = 0; i <= nn; i++) H[i * (int)n + i] -= x;
                        double s = fabs(H[nn * (int)n + (nn - 1)]) +
                                   fabs(H[(nn - 1) * (int)n + (nn - 2)]);
                        x = 0.75 * s;
                        y = 0.75 * s;
                        w = -0.4375 * s * s;
                    }
                    iter++;
                    int m = nn - 2;
                    double p = 0.0, q = 0.0, r = 0.0;
                    for (; m >= l; m--) {
                        double zz = H[m * (int)n + m];
                        double r1 = x - zz;
                        double s1 = y - zz;
                        p = (r1 * s1 - w) / H[(m + 1) * (int)n + m] +
                            H[m * (int)n + (m + 1)];
                        q = H[(m + 1) * (int)n + (m + 1)] - zz - r1 - s1;
                        r = H[(m + 2) * (int)n + (m + 1)];
                        double s = fabs(p) + fabs(q) + fabs(r);
                        p /= s;
                        q /= s;
                        r /= s;
                        if (m == l) break;
                        double u = fabs(H[m * (int)n + (m - 1)]) * (fabs(q) + fabs(r));
                        double v = fabs(p) * (fabs(H[(m - 1) * (int)n + (m - 1)]) +
                                              fabs(zz) +
                                              fabs(H[(m + 1) * (int)n + (m + 1)]));
                        if (u <= eps * v) break;
                    }
                    for (int i = m + 2; i <= nn; i++) {
                        H[i * (int)n + (i - 2)] = 0.0;
                        if (i != m + 2) H[i * (int)n + (i - 3)] = 0.0;
                    }
                    for (int k = m; k <= nn - 1; k++) {
                        if (k != m) {
                            p = H[k * (int)n + (k - 1)];
                            q = H[(k + 1) * (int)n + (k - 1)];
                            r = (k != nn - 1) ? H[(k + 2) * (int)n + (k - 1)] : 0.0;
                            double x1 = fabs(p) + fabs(q) + fabs(r);
                            if (x1 == 0.0) continue;
                            p /= x1;
                            q /= x1;
                            r /= x1;
                        }
                        double s = sqrt(p * p + q * q + r * r);
                        if (p < 0.0) s = -s;
                        if (s != 0.0) {
                            if (k == m) {
                                if (l != m) {
                                    H[k * (int)n + (k - 1)] = -H[k * (int)n + (k - 1)];
                                }
                            } else {
                                double x1 = fabs(H[k * (int)n + (k - 1)]) +
                                            fabs(H[(k + 1) * (int)n + (k - 1)]) +
                                            (k != nn - 1 ? fabs(H[(k + 2) * (int)n + (k - 1)]) : 0.0);
                                H[k * (int)n + (k - 1)] = -s * x1;
                            }
                            p += s;
                            double x1 = p / s, y1 = q / s, z1 = r / s;
                            q /= p;
                            r /= p;
                            for (int j = k; j <= nn; j++) {
                                double pp = H[k * (int)n + j] + q * H[(k + 1) * (int)n + j];
                                if (k != nn - 1) {
                                    pp += r * H[(k + 2) * (int)n + j];
                                    H[(k + 2) * (int)n + j] -= pp * z1;
                                }
                                H[(k + 1) * (int)n + j] -= pp * y1;
                                H[k * (int)n + j] -= pp * x1;
                            }
                            int mmin = nn < k + 3 ? nn : k + 3;
                            for (int i = l; i <= mmin; i++) {
                                double pp = x1 * H[i * (int)n + k] +
                                            y1 * H[i * (int)n + (k + 1)];
                                if (k != nn - 1) {
                                    pp += z1 * H[i * (int)n + (k + 2)];
                                    H[i * (int)n + (k + 2)] -= pp * r;
                                }
                                H[i * (int)n + (k + 1)] -= pp * q;
                                H[i * (int)n + k] -= pp;
                            }
                        }
                    }
                }
            }
        } while (l < nn - 1);
    }
    return 0;
}

// ===========================================================================
// PILLAR 1: 3D Horseshoe Vortex-Lattice Method (VLM)
// ===========================================================================

typedef struct vlm_asm_ctx {
    const float *v1_xyz, *v2_xyz, *cp_xyz, *nrm_xyz;
    const float *x1s, *y1s, *z1s, *x2s, *y2s, *z2s;
    float *A, *LU, *aic_out, *T;
    uint32_t N, r0, r1, parts;
    float eps2;
} vlm_asm_ctx;

static inline float32x4_t aero_fast_sqrt_f32(float32x4_t x)
{
    uint32x4_t pos = vcgtq_f32(x, vdupq_n_f32(0.0f));
    float32x4_t e = vrsqrteq_f32(x);
    e = vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(x, e), e));
    e = vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(x, e), e));
    return vbslq_f32(pos, vmulq_f32(x, e), vdupq_n_f32(0.0f));
}

static inline float32x4_t aero_fast_rcp_f32(float32x4_t x)
{
    float32x4_t e = vrecpeq_f32(x);
    e = vmulq_f32(e, vrecpsq_f32(x, e));
    e = vmulq_f32(e, vrecpsq_f32(x, e));
    return e;
}

static inline void vlm_asm_row_neon(const vlm_asm_ctx *c, uint32_t i)
{
    const uint32_t N = c->N;
    const float eps2 = c->eps2;
    const float inv4pi = AERO_INV_4PI_F;
    const float inv2pi = AERO_INV_2PI_F;
    const float xc = c->cp_xyz[i * 3u + 0u];
    const float yc = c->cp_xyz[i * 3u + 1u];
    const float zc = c->cp_xyz[i * 3u + 2u];
    float nx = c->nrm_xyz[i * 3u + 0u];
    float ny = c->nrm_xyz[i * 3u + 1u];
    float nz = c->nrm_xyz[i * 3u + 2u];
    float nn = norm3_safe_f32(nx, ny, nz);
    nx /= nn; ny /= nn; nz /= nn;

    const float y1i = c->y1s[i], z1i = c->z1s[i];
    const float y2i = c->y2s[i], z2i = c->z2s[i];
    const float ymi = 0.5f * (y1i + y2i), zmi = 0.5f * (z1i + z2i);
    const float dyi = y2i - y1i, dzi = z2i - z1i;

    float *Ai = c->A + (size_t)i * N;
    float *LUi = c->LU != NULL ? c->LU + (size_t)i * N : NULL;
    float *AICi = c->aic_out != NULL ? c->aic_out + (size_t)i * N : NULL;
    float *Ti = c->T != NULL ? c->T + (size_t)i * N : NULL;

    const float32x4_t vxc = vdupq_n_f32(xc), vyc = vdupq_n_f32(yc), vzc = vdupq_n_f32(zc);
    const float32x4_t vnx = vdupq_n_f32(nx), vny = vdupq_n_f32(ny), vnz = vdupq_n_f32(nz);
    const float32x4_t vymi = vdupq_n_f32(ymi), vzmi = vdupq_n_f32(zmi);
    const float32x4_t vdyi = vdupq_n_f32(dyi), vdzi = vdupq_n_f32(dzi);
    const float32x4_t veps2 = vdupq_n_f32(eps2);
    const float32x4_t v4pi = vdupq_n_f32(inv4pi);
    const float32x4_t v2pi = vdupq_n_f32(-inv2pi);
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    uint32_t j = 0u;
    for (; j + 4u <= N; j += 4u) {
        float32x4_t p1x = vld1q_f32(c->x1s + j), p1y = vld1q_f32(c->y1s + j), p1z = vld1q_f32(c->z1s + j);
        float32x4_t p2x = vld1q_f32(c->x2s + j), p2y = vld1q_f32(c->y2s + j), p2z = vld1q_f32(c->z2s + j);
        float32x4_t r1x = vsubq_f32(vxc, p1x), r1y = vsubq_f32(vyc, p1y), r1z = vsubq_f32(vzc, p1z);
        float32x4_t r2x = vsubq_f32(vxc, p2x), r2y = vsubq_f32(vyc, p2y), r2z = vsubq_f32(vzc, p2z);
        float32x4_t nr1 = aero_fast_sqrt_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r1x, r1x), r1y, r1y), r1z, r1z));
        float32x4_t nr2 = aero_fast_sqrt_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r2x, r2x), r2y, r2y), r2z, r2z));
        float32x4_t cx = vfmsq_f32(vmulq_f32(r1y, r2z), r1z, r2y);
        float32x4_t cy = vfmsq_f32(vmulq_f32(r1z, r2x), r1x, r2z);
        float32x4_t cz = vfmsq_f32(vmulq_f32(r1x, r2y), r1y, r2x);
        float32x4_t r12 = vmulq_f32(nr1, nr2), rsum = vaddq_f32(nr1, nr2);
        float32x4_t dot12 = vfmaq_f32(vfmaq_f32(vmulq_f32(r1x, r2x), r1y, r2y), r1z, r2z);
        float32x4_t db = vfmaq_f32(vmulq_f32(r12, vaddq_f32(r12, dot12)), veps2, vmulq_f32(rsum, rsum));
        float32x4_t sb = vbslq_f32(vcgtq_f32(db, vzero),
                                   vmulq_f32(vmulq_f32(v4pi, rsum), aero_fast_rcp_f32(db)), vzero);
        float32x4_t vx = vmulq_f32(sb, cx), vy = vmulq_f32(sb, cy), vz = vmulq_f32(sb, cz);

        // Single-division trailing leg algebra: 1/(nr*a/(nr+rx) + eps2) = (nr+rx)/(nr*a + eps2*(nr+rx))
        float32x4_t a2 = vfmaq_f32(vmulq_f32(r2y, r2y), r2z, r2z);
        float32x4_t p2s = vaddq_f32(nr2, r2x);
        uint32x4_t m2 = vcgtq_f32(r2x, vzero);
        float32x4_t den2 = vbslq_f32(m2, vfmaq_f32(vmulq_f32(nr2, a2), veps2, p2s),
                                         vfmaq_f32(veps2, nr2, vsubq_f32(nr2, r2x)));
        float32x4_t s2 = vmulq_f32(vbslq_f32(m2, vmulq_f32(v4pi, p2s), v4pi),
                                   aero_fast_rcp_f32(den2));
        float32x4_t a1 = vfmaq_f32(vmulq_f32(r1y, r1y), r1z, r1z);
        float32x4_t p1s = vaddq_f32(nr1, r1x);
        uint32x4_t m1 = vcgtq_f32(r1x, vzero);
        float32x4_t den1 = vbslq_f32(m1, vfmaq_f32(vmulq_f32(nr1, a1), veps2, p1s),
                                         vfmaq_f32(veps2, nr1, vsubq_f32(nr1, r1x)));
        float32x4_t s1 = vmulq_f32(vbslq_f32(m1, vmulq_f32(v4pi, p1s), v4pi),
                                   aero_fast_rcp_f32(den1));

        vy = vfmaq_f32(vfmsq_f32(vy, s2, r2z), s1, r1z);
        vz = vfmsq_f32(vfmaq_f32(vz, s2, r2y), s1, r1y);
        float32x4_t vaij = vfmaq_f32(vfmaq_f32(vmulq_f32(vx, vnx), vy, vny), vz, vnz);
        vst1q_f32(Ai + j, vaij);
        if (LUi != NULL) vst1q_f32(LUi + j, vaij);
        if (AICi != NULL) vst1q_f32(AICi + j, vaij);

        if (Ti != NULL) {
            float32x4_t dy2 = vsubq_f32(vymi, p2y), dz2 = vsubq_f32(vzmi, p2z);
            float32x4_t dy1 = vsubq_f32(vymi, p1y), dz1 = vsubq_f32(vzmi, p1z);
            float32x4_t d2t = vfmaq_f32(vfmaq_f32(veps2, dy2, dy2), dz2, dz2);
            float32x4_t d1t = vfmaq_f32(vfmaq_f32(veps2, dy1, dy1), dz1, dz1);
            float32x4_t t2 = vmulq_f32(vfmaq_f32(vmulq_f32(dy2, vdyi), dz2, vdzi),
                                       aero_fast_rcp_f32(d2t));
            float32x4_t t1 = vmulq_f32(vfmaq_f32(vmulq_f32(dy1, vdyi), dz1, vdzi),
                                       aero_fast_rcp_f32(d1t));
            vst1q_f32(Ti + j, vmulq_f32(vsubq_f32(t2, t1), v2pi));
        }
    }
    for (; j < N; j++) {
        const float x1 = c->x1s[j], y1 = c->y1s[j], z1 = c->z1s[j];
        const float x2 = c->x2s[j], y2 = c->y2s[j], z2 = c->z2s[j];
        const float r1x = xc - x1, r1y = yc - y1, r1z = zc - z1;
        const float r2x = xc - x2, r2y = yc - y2, r2z = zc - z2;
        const float nr1 = sqrtf(r1x * r1x + r1y * r1y + r1z * r1z);
        const float nr2 = sqrtf(r2x * r2x + r2y * r2y + r2z * r2z);
        const float cx = r1y * r2z - r1z * r2y, cy = r1z * r2x - r1x * r2z, cz = r1x * r2y - r1y * r2x;
        const float r12 = nr1 * nr2, rsum = nr1 + nr2, dot12 = r1x * r2x + r1y * r2y + r1z * r2z;
        const float db = r12 * (r12 + dot12) + eps2 * (rsum * rsum);
        float vx = 0.0f, vy = 0.0f, vz = 0.0f;
        if (db > 0.0f) { float sb = (inv4pi * rsum) / db; vx = sb * cx; vy = sb * cy; vz = sb * cz; }
        const float a2 = r2y * r2y + r2z * r2z;
        const float s2 = r2x > 0.0f ? (inv4pi * (nr2 + r2x)) / (nr2 * a2 + eps2 * (nr2 + r2x))
                                    : inv4pi / (nr2 * (nr2 - r2x) + eps2);
        vy += s2 * (-r2z); vz += s2 * r2y;
        const float a1 = r1y * r1y + r1z * r1z;
        const float s1 = r1x > 0.0f ? (inv4pi * (nr1 + r1x)) / (nr1 * a1 + eps2 * (nr1 + r1x))
                                    : inv4pi / (nr1 * (nr1 - r1x) + eps2);
        vy -= s1 * (-r1z); vz -= s1 * r1y;
        float aij = vx * nx + vy * ny + vz * nz;
        Ai[j] = aij;
        if (LUi != NULL) LUi[j] = aij;
        if (AICi != NULL) AICi[j] = aij;
        if (Ti != NULL) {
            const float dy2 = ymi - y2, dz2 = zmi - z2;
            const float dy1 = ymi - y1, dz1 = zmi - z1;
            const float t2 = (dy2 * dyi + dz2 * dzi) / (dy2 * dy2 + dz2 * dz2 + eps2);
            const float t1 = (dy1 * dyi + dz1 * dzi) / (dy1 * dy1 + dz1 * dz1 + eps2);
            Ti[j] = -(t2 - t1) * inv2pi;
        }
    }
}

static void vlm_asm_worker(void *vctx, uint32_t part)
{
    const vlm_asm_ctx *c = (const vlm_asm_ctx *)vctx;
    const uint32_t total = c->r1 - c->r0;
    const uint32_t i0 = c->r0 + (uint32_t)(((uint64_t)total * part) / c->parts);
    const uint32_t i1 =
        c->r0 + (uint32_t)(((uint64_t)total * (part + 1u)) / c->parts);
    for (uint32_t i = i0; i < i1; i++) {
        vlm_asm_row_neon(c, i);
    }
}

AERO_HIDDEN bm_status bm_aero_cpu_vlm_asm_range(
    const float *v1_xyz, const float *v2_xyz, const float *cp_xyz,
    const float *nrm_xyz, float *A, float *LU, float *aic_out, float *T,
    uint32_t N, uint32_t r0, uint32_t r1, float eps2, uint32_t threads)
{
    if (r0 >= r1) return BM_OK;
    int sl_s = -1;
    float *soa = (float *)aero_scratch_alloc((size_t)N * 6u * sizeof(float), &sl_s);
    if (soa == NULL) return BM_ERR_MEMORY;
    float *x1s = soa, *y1s = x1s + N, *z1s = y1s + N;
    float *x2s = z1s + N, *y2s = x2s + N, *z2s = y2s + N;
    for (uint32_t j = 0u; j < N; j++) {
        x1s[j] = v1_xyz[j * 3u + 0u]; y1s[j] = v1_xyz[j * 3u + 1u]; z1s[j] = v1_xyz[j * 3u + 2u];
        x2s[j] = v2_xyz[j * 3u + 0u]; y2s[j] = v2_xyz[j * 3u + 1u]; z2s[j] = v2_xyz[j * 3u + 2u];
    }
    uint32_t parts = resolve_threads(threads, r1 - r0, 4u);
    vlm_asm_ctx ctx = {v1_xyz, v2_xyz, cp_xyz, nrm_xyz, x1s, y1s, z1s,
                       x2s,    y2s,    z2s,    A,       LU,  aic_out, T,
                       N,      r0,     r1,     parts,   eps2};
    if (parts <= 1u) {
        vlm_asm_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(vlm_asm_worker, &ctx, parts);
    }
    aero_scratch_free(soa, sl_s);
    return BM_OK;
}

typedef struct vlm_post_ctx {
    const float *v1_xyz, *v2_xyz, *cp_xyz, *nrm_xyz, *area, *cond;
    const float *A_orig, *T, *rhs, *gam_mat, *tgam_mat, *agam_mat;
    float *gamma_out, *dcp_out, *coeffs_out;
    const bm_aero_vlm_params *p;
    uint32_t c0, c1, parts;
    double tot[BM_SME_MAX_THREADS];
    double aux[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
    uint32_t flags[BM_SME_MAX_THREADS];
} vlm_post_ctx;

static void vlm_post_worker(void *vctx, uint32_t part)
{
    vlm_post_ctx *ctx = (vlm_post_ctx *)vctx;
    const uint32_t total = ctx->c1 - ctx->c0;
    const uint32_t s0 = ctx->c0 + (uint32_t)(((uint64_t)total * part) / ctx->parts);
    const uint32_t s1 =
        ctx->c0 + (uint32_t)(((uint64_t)total * (part + 1u)) / ctx->parts);
    const uint32_t N = ctx->p->n_panels;
    const uint32_t C = ctx->p->n_conds;
    const float s_ref = ctx->p->s_ref, b_ref = ctx->p->b_ref,
                c_ref = ctx->p->c_ref;
    const float xr = ctx->p->x_ref, yr = ctx->p->y_ref, zr = ctx->p->z_ref;
    const float ar = (b_ref * b_ref) / s_ref;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t fl = 0u;

    if (ctx->tgam_mat != NULL && ctx->agam_mat != NULL && s1 > s0) {
        // Cache-friendly tiled outer-i loop: reads gam_mat, tgam_mat, agam_mat,
        // rhs contiguously across up to 16 conditions per panel i, eliminating
        // power-of-2 column-stride cache misses and redundant geometry loads.
        for (uint32_t c_blk = s0; c_blk < s1; c_blk += 16u) {
            const uint32_t mc = (s1 - c_blk) < 16u ? (s1 - c_blk) : 16u;
            float ca_a[16], sa_a[16], vx0_a[16], vy0_a[16], vz0_a[16];
            float ox_a[16], oy_a[16], oz_a[16], vinf_a[16];
            double inv_v2_a[16];
            double fx_a[16] = {0}, fy_a[16] = {0}, fz_a[16] = {0};
            double mx_a[16] = {0}, my_a[16] = {0}, mz_a[16] = {0};
            double di_a[16] = {0}, bm_a[16] = {0}, rm_a[16] = {0};
            for (uint32_t u = 0u; u < mc; u++) {
                const uint32_t c = c_blk + u;
                const float al = ctx->cond[c * 6u + 0u], be = ctx->cond[c * 6u + 1u];
                const float ph = ctx->cond[c * 6u + 2u], qh = ctx->cond[c * 6u + 3u],
                            rh = ctx->cond[c * 6u + 4u], vi = ctx->cond[c * 6u + 5u];
                const float ca = cosf(al), sa = sinf(al), cb = cosf(be), sb = sinf(be);
                ca_a[u] = ca; sa_a[u] = sa; vinf_a[u] = vi;
                vx0_a[u] = vi * ca * cb; vy0_a[u] = -vi * sb; vz0_a[u] = vi * sa * cb;
                ox_a[u] = (2.0f * vi * ph) / b_ref;
                oy_a[u] = (2.0f * vi * qh) / c_ref;
                oz_a[u] = (2.0f * vi * rh) / b_ref;
                inv_v2_a[u] = 1.0 / ((double)vi * (double)vi);
            }
            for (uint32_t i = 0u; i < N; i++) {
                const float x1 = ctx->v1_xyz[i * 3u + 0u], y1 = ctx->v1_xyz[i * 3u + 1u], z1 = ctx->v1_xyz[i * 3u + 2u];
                const float x2 = ctx->v2_xyz[i * 3u + 0u], y2 = ctx->v2_xyz[i * 3u + 1u], z2 = ctx->v2_xyz[i * 3u + 2u];
                const float lx = x2 - x1, ly = y2 - y1, lz = z2 - z1;
                const float bx = 0.5f * (x1 + x2) - xr, by = 0.5f * (y1 + y2) - yr, bz = 0.5f * (z1 + z2) - zr;
                float nx = 0.0f, ny = 0.0f, nz = 0.0f, inv_na = 0.0f;
                if (ctx->dcp_out != NULL) {
                    nx = ctx->nrm_xyz[i * 3u + 0u]; ny = ctx->nrm_xyz[i * 3u + 1u]; nz = ctx->nrm_xyz[i * 3u + 2u];
                    float nn = norm3_safe_f32(nx, ny, nz);
                    inv_na = 2.0f / (nn * ctx->area[i]);
                }
                const float *gr = ctx->gam_mat + (size_t)i * C + c_blk;
                const float *tr = ctx->tgam_mat + (size_t)i * C + c_blk;
                const float *ar_p = ctx->agam_mat + (size_t)i * C + c_blk;
                const float *rr = ctx->rhs + (size_t)i * C + c_blk;
                for (uint32_t u = 0u; u < mc; u++) {
                    const uint32_t c = c_blk + u;
                    const float gi = gr[u];
                    if (!isfinite(gi)) fl |= AERO_ST_NONFINITE;
                    ctx->gamma_out[(size_t)c * N + i] = gi;
                    ssq_add_d(&sc, &ss, (double)gi);
                    double agv = fabs((double)gi);
                    if (agv > pk) pk = agv;
                    const float vlx = vx0_a[u] - (oy_a[u] * bz - oz_a[u] * by);
                    const float vly = vy0_a[u] - (oz_a[u] * bx - ox_a[u] * bz);
                    const float vlz = vz0_a[u] - (ox_a[u] * by - oy_a[u] * bx);
                    const double fi_x = (double)gi * (double)(vly * lz - vlz * ly);
                    const double fi_y = (double)gi * (double)(vlz * lx - vlx * lz);
                    const double fi_z = (double)gi * (double)(vlx * ly - vly * lx);
                    fx_a[u] += fi_x; fy_a[u] += fi_y; fz_a[u] += fi_z;
                    mx_a[u] += (double)by * fi_z - (double)bz * fi_y;
                    my_a[u] += (double)bz * fi_x - (double)bx * fi_z;
                    mz_a[u] += (double)bx * fi_y - (double)by * fi_x;
                    if (ctx->dcp_out != NULL) {
                        double fn = fi_x * nx + fi_y * ny + fi_z * nz;
                        ctx->dcp_out[(size_t)c * N + i] = (float)(fn * inv_na * inv_v2_a[u]);
                    }
                    di_a[u] += 0.5 * (double)gi * (double)tr[u];
                    double bi = (double)rr[u], ab = fabs(bi), re = fabs((double)ar_p[u] - bi);
                    if (ab > bm_a[u]) bm_a[u] = ab;
                    if (re > rm_a[u]) rm_a[u] = re;
                }
            }
            for (uint32_t u = 0u; u < mc; u++) {
                const uint32_t c = c_blk + u;
                const double q_s = 0.5 * (double)vinf_a[u] * (double)vinf_a[u] * (double)s_ref;
                const double cl = (-fx_a[u] * (double)sa_a[u] + fz_a[u] * (double)ca_a[u]) / q_s;
                const double cdi = di_a[u] / q_s;
                const double e_osw = (fabs(cdi) > 1.0e-12 && fabs(cl) > 1.0e-8)
                                         ? ((cl * cl) / (AERO_PI * (double)ar * cdi))
                                         : 0.0;
                float *co = ctx->coeffs_out + (size_t)c * 8u;
                co[0] = (float)cl; co[1] = (float)cdi; co[2] = (float)(fy_a[u] / q_s);
                co[3] = (float)(-mx_a[u] / (q_s * (double)b_ref));
                co[4] = (float)(my_a[u] / (q_s * (double)c_ref));
                co[5] = (float)(-mz_a[u] / (q_s * (double)b_ref));
                co[6] = (float)e_osw;
                co[7] = (float)(bm_a[u] > 0.0 ? rm_a[u] / bm_a[u] : rm_a[u]);
                if (!isfinite(co[0]) || !isfinite(co[1]) || !isfinite(co[4])) fl |= AERO_ST_NONFINITE;
                tot += cl; aux += cdi;
            }
        }
        ctx->tot[part] = tot; ctx->aux[part] = aux;
        ctx->sc[part] = sc; ctx->ss[part] = ss; ctx->pk[part] = pk; ctx->flags[part] = fl;
        return;
    }

    for (uint32_t c = s0; c < s1; c++) {
        const float al = ctx->cond[c * 6u + 0u];
        const float be = ctx->cond[c * 6u + 1u];
        const float ph = ctx->cond[c * 6u + 2u];
        const float qh = ctx->cond[c * 6u + 3u];
        const float rh = ctx->cond[c * 6u + 4u];
        const float vinf = ctx->cond[c * 6u + 5u];
        const float ca = cosf(al), sa = sinf(al);
        const float cb = cosf(be), sb = sinf(be);
        const float vx0 = vinf * ca * cb;
        const float vy0 = -vinf * sb;
        const float vz0 = vinf * sa * cb;
        const float ox = (2.0f * vinf * ph) / b_ref;
        const float oy = (2.0f * vinf * qh) / c_ref;
        const float oz = (2.0f * vinf * rh) / b_ref;

        float *gout = ctx->gamma_out + (size_t)c * N;
        float *dout = ctx->dcp_out != NULL ? ctx->dcp_out + (size_t)c * N : NULL;
        for (uint32_t i = 0u; i < N; i++) {
            float gv = ctx->gam_mat[(size_t)i * C + c];
            if (!isfinite(gv)) fl |= AERO_ST_NONFINITE;
            gout[i] = gv;
            ssq_add_d(&sc, &ss, (double)gv);
            double ag = fabs((double)gv);
            if (ag > pk) pk = ag;
        }

        double fx_sum = 0.0, fy_sum = 0.0, fz_sum = 0.0;
        double mx_sum = 0.0, my_sum = 0.0, mz_sum = 0.0;
        double di_sum = 0.0;
        double b_max = 0.0, r_max = 0.0;
        const double inv_v2 = 1.0 / ((double)vinf * (double)vinf);

        for (uint32_t i = 0u; i < N; i++) {
            const float x1 = ctx->v1_xyz[i * 3u + 0u];
            const float y1 = ctx->v1_xyz[i * 3u + 1u];
            const float z1 = ctx->v1_xyz[i * 3u + 2u];
            const float x2 = ctx->v2_xyz[i * 3u + 0u];
            const float y2 = ctx->v2_xyz[i * 3u + 1u];
            const float z2 = ctx->v2_xyz[i * 3u + 2u];
            const float lx = x2 - x1, ly = y2 - y1, lz = z2 - z1;
            const float bx = 0.5f * (x1 + x2) - xr;
            const float by = 0.5f * (y1 + y2) - yr;
            const float bz = 0.5f * (z1 + z2) - zr;
            // Local velocity V_inf - Omega x r_b
            const float vlx = vx0 - (oy * bz - oz * by);
            const float vly = vy0 - (oz * bx - ox * bz);
            const float vlz = vz0 - (ox * by - oy * bx);
            // Force / rho = Gamma * (V_local x l)
            const float gi = gout[i];
            const double fi_x = (double)gi * (double)(vly * lz - vlz * ly);
            const double fi_y = (double)gi * (double)(vlz * lx - vlx * lz);
            const double fi_z = (double)gi * (double)(vlx * ly - vly * lx);
            fx_sum += fi_x;
            fy_sum += fi_y;
            fz_sum += fi_z;
            mx_sum += (double)by * fi_z - (double)bz * fi_y;
            my_sum += (double)bz * fi_x - (double)bx * fi_z;
            mz_sum += (double)bx * fi_y - (double)by * fi_x;

            if (dout != NULL) {
                float nx = ctx->nrm_xyz[i * 3u + 0u];
                float ny = ctx->nrm_xyz[i * 3u + 1u];
                float nz = ctx->nrm_xyz[i * 3u + 2u];
                float nn = norm3_safe_f32(nx, ny, nz);
                double fn = (fi_x * nx + fi_y * ny + fi_z * nz) / (double)nn;
                dout[i] = (float)((2.0 * fn * inv_v2) / (double)ctx->area[i]);
            }

            // Trefftz-plane dot product (T_i . gamma) & linear residual (A_i . gamma - b_i)
            double wt = 0.0, ag = 0.0;
            if (ctx->tgam_mat != NULL && ctx->agam_mat != NULL) {
                wt = (double)ctx->tgam_mat[(size_t)i * C + c];
                ag = (double)ctx->agam_mat[(size_t)i * C + c];
            } else {
                const float *Ti = ctx->T + (size_t)i * N;
                const float *Ai = ctx->A_orig + (size_t)i * N;
                float32x4_t vt = vdupq_n_f32(0.0f);
                float32x4_t va = vdupq_n_f32(0.0f);
                uint32_t j = 0u;
                for (; j + 4u <= N; j += 4u) {
                    float32x4_t vg = vld1q_f32(gout + j);
                    vt = vfmaq_f32(vt, vld1q_f32(Ti + j), vg);
                    va = vfmaq_f32(va, vld1q_f32(Ai + j), vg);
                }
                wt = (double)vaddvq_f32(vt);
                ag = (double)vaddvq_f32(va);
                for (; j < N; j++) {
                    wt += (double)Ti[j] * (double)gout[j];
                    ag += (double)Ai[j] * (double)gout[j];
                }
            }
            di_sum += 0.5 * (double)gi * wt;
            double bi = (double)ctx->rhs[(size_t)i * C + c];
            double ab = fabs(bi);
            double re = fabs(ag - bi);
            if (ab > b_max) b_max = ab;
            if (re > r_max) r_max = re;
        }

        const double q_s = 0.5 * (double)vinf * (double)vinf * (double)s_ref;
        const double lift = (-fx_sum * (double)sa + fz_sum * (double)ca);
        const double cl = lift / q_s;
        const double cdi = di_sum / q_s;
        const double cy = fy_sum / q_s;
        const double cl_roll = -mx_sum / (q_s * (double)b_ref);
        const double cm_pitch = my_sum / (q_s * (double)c_ref);
        const double cn_yaw = -mz_sum / (q_s * (double)b_ref);
        const double e_osw =
            (fabs(cdi) > 1.0e-12 && fabs(cl) > 1.0e-8)
                ? ((cl * cl) / (AERO_PI * (double)ar * cdi))
                : 0.0;
        const double resid = b_max > 0.0 ? r_max / b_max : r_max;

        float *co = ctx->coeffs_out + (size_t)c * 8u;
        co[0] = (float)cl;
        co[1] = (float)cdi;
        co[2] = (float)cy;
        co[3] = (float)cl_roll;
        co[4] = (float)cm_pitch;
        co[5] = (float)cn_yaw;
        co[6] = (float)e_osw;
        co[7] = (float)resid;
        if (!isfinite(co[0]) || !isfinite(co[1]) || !isfinite(co[4])) {
            fl |= AERO_ST_NONFINITE;
        }
        tot += cl;
        aux += cdi;
    }
    ctx->tot[part] = tot;
    ctx->aux[part] = aux;
    ctx->sc[part] = sc;
    ctx->ss[part] = ss;
    ctx->pk[part] = pk;
    ctx->flags[part] = fl;
}

AERO_HIDDEN bm_status bm_aero_cpu_vlm_validate(
    const float *v1_xyz, const float *v2_xyz, const float *cp_xyz,
    const float *nrm_xyz, const float *area, const float *cond, uint32_t N,
    uint32_t C)
{
    uint32_t fl = 0u;
    if (!check_all_finite_neon(v1_xyz, (size_t)N * 3u) ||
        !check_all_finite_neon(v2_xyz, (size_t)N * 3u) ||
        !check_all_finite_neon(cp_xyz, (size_t)N * 3u) ||
        !check_all_finite_neon(nrm_xyz, (size_t)N * 3u) ||
        !check_all_finite_neon(area, (size_t)N) ||
        !check_all_finite_neon(cond, (size_t)C * 6u)) {
        fl |= AERO_ST_NONFINITE;
    }
    if ((fl & AERO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    for (uint32_t i = 0u; i < N; i++) {
        float lx = v2_xyz[i * 3u + 0u] - v1_xyz[i * 3u + 0u];
        float ly = v2_xyz[i * 3u + 1u] - v1_xyz[i * 3u + 1u];
        float lz = v2_xyz[i * 3u + 2u] - v1_xyz[i * 3u + 2u];
        float ln = norm3_safe_f32(lx, ly, lz);
        float nn = norm3_safe_f32(nrm_xyz[i * 3u + 0u], nrm_xyz[i * 3u + 1u],
                                  nrm_xyz[i * 3u + 2u]);
        if (!(area[i] > 0.0f) || !(ln > 0.0f) || !(nn > 0.0f)) {
            fl |= AERO_ST_RANGE;
        }
    }
    for (uint32_t c = 0u; c < C; c++) {
        float al = cond[c * 6u + 0u], be = cond[c * 6u + 1u];
        float vinf = cond[c * 6u + 5u];
        if (fabsf(al) >= AERO_HALF_PI_F || fabsf(be) >= AERO_HALF_PI_F ||
            !(vinf > 0.0f)) {
            fl |= AERO_ST_RANGE;
        }
    }
    return flags_to_status(fl);
}

// Dispatch VLM LU factorization to baremetal SME2 bm_cpu_sgetrf using
// M4 Pro cluster-spanning thread counts (4 for N <= 512, 6 for N <= 1024,
// auto 0 for N > 1024) to saturate both SME2 units without 10-thread spin convoy.
AERO_HIDDEN bm_status bm_aero_cpu_vlm_lu_factor(uint32_t N, float *LU,
                                                int32_t *ipiv, uint32_t threads)
{
    uint32_t lu_th = threads != 0u ? threads : (N <= 512u ? 4u : (N <= 1024u ? 6u : 0u));
    int32_t info = 0;
    bm_status st = bm_cpu_sgetrf(N, N, LU, N, ipiv, &info, lu_th);
    return st != BM_OK ? st : (info != 0 ? BM_ERR_RANGE : BM_OK);
}

typedef struct vlm_rhs_ctx {
    const float *cp_xyz, *nrm_xyz, *cv;
    float *rhs, *xmat;
    uint32_t N, nc, parts;
    float xr, yr, zr;
} vlm_rhs_ctx;

static void vlm_rhs_worker(void *vctx, uint32_t part)
{
    vlm_rhs_ctx *c = (vlm_rhs_ctx *)vctx;
    const uint32_t N = c->N, nc = c->nc;
    const uint32_t i0 = (uint32_t)(((uint64_t)N * part) / c->parts);
    const uint32_t i1 = (uint32_t)(((uint64_t)N * (part + 1u)) / c->parts);
    for (uint32_t i = i0; i < i1; i++) {
        float nx = c->nrm_xyz[i * 3u + 0u];
        float ny = c->nrm_xyz[i * 3u + 1u];
        float nz = c->nrm_xyz[i * 3u + 2u];
        float nn = norm3_safe_f32(nx, ny, nz);
        nx /= nn; ny /= nn; nz /= nn;
        const float rx = c->cp_xyz[i * 3u + 0u] - c->xr;
        const float ry = c->cp_xyz[i * 3u + 1u] - c->yr;
        const float rz = c->cp_xyz[i * 3u + 2u] - c->zr;
        float *ri = c->rhs + (size_t)i * nc;
        float *xi = c->xmat + (size_t)i * nc;
        for (uint32_t cc = 0u; cc < nc; cc++) {
            const float *c6 = c->cv + cc * 6u;
            float vlx = c6[0] - (c6[4] * rz - c6[5] * ry);
            float vly = c6[1] - (c6[5] * rx - c6[3] * rz);
            float vlz = c6[2] - (c6[3] * ry - c6[4] * rx);
            float bval = -(vlx * nx + vly * ny + vlz * nz);
            ri[cc] = bval;
            xi[cc] = bval;
        }
    }
}

// Stack-packed 8 KB L1D-resident 8-wide 2-row NEON4 TRSM leaves (m <= 256).
// Eliminates L1D cache-set conflicts on power-of-2 ldb (64, 128) while keeping
// SME2 recursive calls coarse (2 at N=512, 6 at N=1024, 14 at N=2048).
static void vlm_trsm_lower_leaf(uint32_t m, uint32_t nc, const float *L,
                                uint32_t lda, float *X, uint32_t ldb)
{
    float B[256 * 8];
    for (uint32_t c0 = 0u; c0 < nc; c0 += 8u) {
        const uint32_t w = (nc - c0) < 8u ? (nc - c0) : 8u;
        if (w == 8u) {
            for (uint32_t r = 0u; r < m; r++) {
                const float *src = X + (size_t)r * ldb + c0;
                vst1q_f32(B + r * 8u, vld1q_f32(src));
                vst1q_f32(B + r * 8u + 4u, vld1q_f32(src + 4u));
            }
            uint32_t i = 0u;
            for (; i + 1u < m; i += 2u) {
                const float *L0 = L + (size_t)i * lda;
                const float *L1 = L + (size_t)(i + 1u) * lda;
                float *B0 = B + i * 8u, *B1 = B + (i + 1u) * 8u;
                float32x4_t s00 = vld1q_f32(B0), s01 = vld1q_f32(B0 + 4u);
                float32x4_t s10 = vld1q_f32(B1), s11 = vld1q_f32(B1 + 4u);
                uint32_t k = 0u;
                for (; k + 4u <= i; k += 4u) {
                    float32x4_t l0 = vld1q_f32(L0 + k), l1 = vld1q_f32(L1 + k);
                    const float *bk = B + k * 8u;
                    float32x4_t a0 = vld1q_f32(bk + 0u), a1 = vld1q_f32(bk + 4u);
                    s00 = vfmsq_laneq_f32(s00, a0, l0, 0); s01 = vfmsq_laneq_f32(s01, a1, l0, 0);
                    s10 = vfmsq_laneq_f32(s10, a0, l1, 0); s11 = vfmsq_laneq_f32(s11, a1, l1, 0);
                    a0 = vld1q_f32(bk + 8u); a1 = vld1q_f32(bk + 12u);
                    s00 = vfmsq_laneq_f32(s00, a0, l0, 1); s01 = vfmsq_laneq_f32(s01, a1, l0, 1);
                    s10 = vfmsq_laneq_f32(s10, a0, l1, 1); s11 = vfmsq_laneq_f32(s11, a1, l1, 1);
                    a0 = vld1q_f32(bk + 16u); a1 = vld1q_f32(bk + 20u);
                    s00 = vfmsq_laneq_f32(s00, a0, l0, 2); s01 = vfmsq_laneq_f32(s01, a1, l0, 2);
                    s10 = vfmsq_laneq_f32(s10, a0, l1, 2); s11 = vfmsq_laneq_f32(s11, a1, l1, 2);
                    a0 = vld1q_f32(bk + 24u); a1 = vld1q_f32(bk + 28u);
                    s00 = vfmsq_laneq_f32(s00, a0, l0, 3); s01 = vfmsq_laneq_f32(s01, a1, l0, 3);
                    s10 = vfmsq_laneq_f32(s10, a0, l1, 3); s11 = vfmsq_laneq_f32(s11, a1, l1, 3);
                }
                for (; k < i; k++) {
                    const float *bk = B + k * 8u;
                    float32x4_t a0 = vld1q_f32(bk), a1 = vld1q_f32(bk + 4u);
                    s00 = vfmsq_n_f32(s00, a0, L0[k]); s01 = vfmsq_n_f32(s01, a1, L0[k]);
                    s10 = vfmsq_n_f32(s10, a0, L1[k]); s11 = vfmsq_n_f32(s11, a1, L1[k]);
                }
                vst1q_f32(B0, s00); vst1q_f32(B0 + 4u, s01);
                s10 = vfmsq_n_f32(s10, s00, L1[i]); s11 = vfmsq_n_f32(s11, s01, L1[i]);
                vst1q_f32(B1, s10); vst1q_f32(B1 + 4u, s11);
            }
            if (i < m) {
                const float *L0 = L + (size_t)i * lda;
                float *B0 = B + i * 8u;
                float32x4_t s00 = vld1q_f32(B0), s01 = vld1q_f32(B0 + 4u);
                for (uint32_t k = 0u; k < i; k++) {
                    const float *bk = B + k * 8u;
                    s00 = vfmsq_n_f32(s00, vld1q_f32(bk), L0[k]);
                    s01 = vfmsq_n_f32(s01, vld1q_f32(bk + 4u), L0[k]);
                }
                vst1q_f32(B0, s00); vst1q_f32(B0 + 4u, s01);
            }
            for (uint32_t r = 0u; r < m; r++) {
                float *dst = X + (size_t)r * ldb + c0;
                vst1q_f32(dst, vld1q_f32(B + r * 8u));
                vst1q_f32(dst + 4u, vld1q_f32(B + r * 8u + 4u));
            }
        } else {
            for (uint32_t i = 1u; i < m; i++) {
                const float *Li = L + (size_t)i * lda;
                float *Xi = X + (size_t)i * ldb + c0;
                for (uint32_t k = 0u; k < i; k++) {
                    const float *Xk = X + (size_t)k * ldb + c0;
                    float lik = Li[k];
                    for (uint32_t j = 0u; j < w; j++) Xi[j] -= lik * Xk[j];
                }
            }
        }
    }
}

static void vlm_trsm_upper_leaf(uint32_t m, uint32_t nc, const float *U,
                                uint32_t lda, float *X, uint32_t ldb)
{
    float B[256 * 8];
    for (uint32_t c0 = 0u; c0 < nc; c0 += 8u) {
        const uint32_t w = (nc - c0) < 8u ? (nc - c0) : 8u;
        if (w == 8u) {
            for (uint32_t r = 0u; r < m; r++) {
                const float *src = X + (size_t)r * ldb + c0;
                vst1q_f32(B + r * 8u, vld1q_f32(src));
                vst1q_f32(B + r * 8u + 4u, vld1q_f32(src + 4u));
            }
            uint32_t ii = m;
            for (; ii >= 2u; ii -= 2u) {
                const uint32_t r0 = ii - 1u, r1 = ii - 2u;
                const float *U0 = U + (size_t)r0 * lda;
                const float *U1 = U + (size_t)r1 * lda;
                float *B0 = B + r0 * 8u, *B1 = B + r1 * 8u;
                float32x4_t s00 = vld1q_f32(B0), s01 = vld1q_f32(B0 + 4u);
                float32x4_t s10 = vld1q_f32(B1), s11 = vld1q_f32(B1 + 4u);
                uint32_t k = r0 + 1u;
                for (; k + 4u <= m; k += 4u) {
                    float32x4_t u0 = vld1q_f32(U0 + k), u1 = vld1q_f32(U1 + k);
                    const float *bk = B + k * 8u;
                    float32x4_t a0 = vld1q_f32(bk + 0u), a1 = vld1q_f32(bk + 4u);
                    s00 = vfmsq_laneq_f32(s00, a0, u0, 0); s01 = vfmsq_laneq_f32(s01, a1, u0, 0);
                    s10 = vfmsq_laneq_f32(s10, a0, u1, 0); s11 = vfmsq_laneq_f32(s11, a1, u1, 0);
                    a0 = vld1q_f32(bk + 8u); a1 = vld1q_f32(bk + 12u);
                    s00 = vfmsq_laneq_f32(s00, a0, u0, 1); s01 = vfmsq_laneq_f32(s01, a1, u0, 1);
                    s10 = vfmsq_laneq_f32(s10, a0, u1, 1); s11 = vfmsq_laneq_f32(s11, a1, u1, 1);
                    a0 = vld1q_f32(bk + 16u); a1 = vld1q_f32(bk + 20u);
                    s00 = vfmsq_laneq_f32(s00, a0, u0, 2); s01 = vfmsq_laneq_f32(s01, a1, u0, 2);
                    s10 = vfmsq_laneq_f32(s10, a0, u1, 2); s11 = vfmsq_laneq_f32(s11, a1, u1, 2);
                    a0 = vld1q_f32(bk + 24u); a1 = vld1q_f32(bk + 28u);
                    s00 = vfmsq_laneq_f32(s00, a0, u0, 3); s01 = vfmsq_laneq_f32(s01, a1, u0, 3);
                    s10 = vfmsq_laneq_f32(s10, a0, u1, 3); s11 = vfmsq_laneq_f32(s11, a1, u1, 3);
                }
                for (; k < m; k++) {
                    const float *bk = B + k * 8u;
                    float32x4_t a0 = vld1q_f32(bk), a1 = vld1q_f32(bk + 4u);
                    s00 = vfmsq_n_f32(s00, a0, U0[k]); s01 = vfmsq_n_f32(s01, a1, U0[k]);
                    s10 = vfmsq_n_f32(s10, a0, U1[k]); s11 = vfmsq_n_f32(s11, a1, U1[k]);
                }
                float32x4_t d0 = vdupq_n_f32(U0[r0]);
                s00 = vdivq_f32(s00, d0); s01 = vdivq_f32(s01, d0);
                vst1q_f32(B0, s00); vst1q_f32(B0 + 4u, s01);
                s10 = vfmsq_n_f32(s10, s00, U1[r0]); s11 = vfmsq_n_f32(s11, s01, U1[r0]);
                float32x4_t d1 = vdupq_n_f32(U1[r1]);
                s10 = vdivq_f32(s10, d1); s11 = vdivq_f32(s11, d1);
                vst1q_f32(B1, s10); vst1q_f32(B1 + 4u, s11);
            }
            if (ii == 1u) {
                float32x4_t s00 = vld1q_f32(B), s01 = vld1q_f32(B + 4u);
                for (uint32_t k = 1u; k < m; k++) {
                    const float *bk = B + k * 8u;
                    s00 = vfmsq_n_f32(s00, vld1q_f32(bk), U[k]);
                    s01 = vfmsq_n_f32(s01, vld1q_f32(bk + 4u), U[k]);
                }
                float32x4_t d0 = vdupq_n_f32(U[0]);
                s00 = vdivq_f32(s00, d0); s01 = vdivq_f32(s01, d0);
                vst1q_f32(B, s00); vst1q_f32(B + 4u, s01);
            }
            for (uint32_t r = 0u; r < m; r++) {
                float *dst = X + (size_t)r * ldb + c0;
                vst1q_f32(dst, vld1q_f32(B + r * 8u));
                vst1q_f32(dst + 4u, vld1q_f32(B + r * 8u + 4u));
            }
        } else {
            for (uint32_t ii = m; ii > 0u; ii--) {
                uint32_t i = ii - 1u;
                const float *Ui = U + (size_t)i * lda;
                float *Xi = X + (size_t)i * ldb + c0;
                for (uint32_t k = i + 1u; k < m; k++) {
                    const float *Xk = X + (size_t)k * ldb + c0;
                    float uik = Ui[k];
                    for (uint32_t j = 0u; j < w; j++) Xi[j] -= uik * Xk[j];
                }
                float uii = Ui[i];
                for (uint32_t j = 0u; j < w; j++) Xi[j] /= uii;
            }
        }
    }
}

typedef struct vlm_leaf_ctx {
    const float *A;
    float *X;
    uint32_t m, nc, lda, ldb, n_strips, parts;
    int is_upper;
} vlm_leaf_ctx;

static void vlm_leaf_worker(void *vctx, uint32_t part)
{
    const vlm_leaf_ctx *ctx = (const vlm_leaf_ctx *)vctx;
    const uint32_t s0 = (uint32_t)(((uint64_t)ctx->n_strips * part) / ctx->parts);
    const uint32_t s1 =
        (uint32_t)(((uint64_t)ctx->n_strips * (part + 1u)) / ctx->parts);
    const uint32_t c0 = s0 * 8u;
    const uint32_t c1 = s1 * 8u < ctx->nc ? s1 * 8u : ctx->nc;
    if (c0 >= c1) return;
    if (ctx->is_upper) {
        vlm_trsm_upper_leaf(ctx->m, c1 - c0, ctx->A, ctx->lda, ctx->X + c0,
                            ctx->ldb);
    } else {
        vlm_trsm_lower_leaf(ctx->m, c1 - c0, ctx->A, ctx->lda, ctx->X + c0,
                            ctx->ldb);
    }
}

static void vlm_trsm_leaf_run(uint32_t m, uint32_t nc, const float *A,
                              uint32_t lda, float *X, uint32_t ldb,
                              int is_upper, uint32_t threads)
{
    const uint32_t n_strips = (nc + 7u) / 8u;
    const uint32_t parts =
        (m >= 96u && n_strips >= 4u) ? resolve_threads(threads, n_strips, 2u) : 1u;
    if (parts <= 1u) {
        if (is_upper) vlm_trsm_upper_leaf(m, nc, A, lda, X, ldb);
        else vlm_trsm_lower_leaf(m, nc, A, lda, X, ldb);
    } else {
        vlm_leaf_ctx lctx = {A, X, m, nc, lda, ldb, n_strips, parts, is_upper};
        bm_sme_pool_run(vlm_leaf_worker, &lctx, parts);
    }
}

static bm_status vlm_trsm_lower_rec(uint32_t m, uint32_t nc, const float *L,
                                    uint32_t lda, float *X, uint32_t ldb,
                                    uint32_t threads)
{
    if (m <= 256u) {
        vlm_trsm_leaf_run(m, nc, L, lda, X, ldb, 0, threads);
        return BM_OK;
    }
    uint32_t m1 = (m / 2u) & ~31u;
    if (m1 == 0u) m1 = m / 2u;
    uint32_t m2 = m - m1;
    bm_status st = vlm_trsm_lower_rec(m1, nc, L, lda, X, ldb, threads);
    if (st != BM_OK) return st;
    st = bm_cpu_lapack_gemm_f32_sub(m2, nc, m1, L + (size_t)m1 * lda, lda, 0,
                                    X, ldb, 0, X + (size_t)m1 * ldb, ldb);
    if (st != BM_OK) return st;
    return vlm_trsm_lower_rec(m2, nc, L + (size_t)m1 * lda + m1, lda,
                              X + (size_t)m1 * ldb, ldb, threads);
}

static bm_status vlm_trsm_upper_rec(uint32_t m, uint32_t nc, const float *U,
                                    uint32_t lda, float *X, uint32_t ldb,
                                    uint32_t threads)
{
    if (m <= 256u) {
        vlm_trsm_leaf_run(m, nc, U, lda, X, ldb, 1, threads);
        return BM_OK;
    }
    uint32_t m1 = (m / 2u) & ~31u;
    if (m1 == 0u) m1 = m / 2u;
    uint32_t m2 = m - m1;
    bm_status st = vlm_trsm_upper_rec(m2, nc, U + (size_t)m1 * lda + m1, lda,
                                      X + (size_t)m1 * ldb, ldb, threads);
    if (st != BM_OK) return st;
    st = bm_cpu_lapack_gemm_f32_sub(m1, nc, m2, U + m1, lda, 0,
                                    X + (size_t)m1 * ldb, ldb, 0, X, ldb);
    if (st != BM_OK) return st;
    return vlm_trsm_upper_rec(m1, nc, U, lda, X, ldb, threads);
}

static bm_status vlm_lu_solve_sme_rec(uint32_t N, uint32_t nc, const float *LU,
                                      const int32_t *ipiv, float *xmat,
                                      uint32_t threads)
{
    if (threads == 1u || !bm_sme_present() || N < 128u || nc < 16u) {
        return bm_cpu_sgetrs(BM_LAPACK_NO_TRANS, N, nc, LU, N, ipiv, xmat, nc,
                             threads == 1u ? 1u : 0u);
    }
    for (uint32_t i = 0u; i < N; i++) {
        if (ipiv[i] < 0 || (uint32_t)ipiv[i] >= N) return BM_ERR_ARG;
    }
    bm_cpu_lapack_laswp_f32(xmat, nc, 0u, nc, 0u, N, ipiv, 0);
    bm_status st = vlm_trsm_lower_rec(N, nc, LU, N, xmat, nc, threads);
    if (st == BM_OK) st = vlm_trsm_upper_rec(N, nc, LU, N, xmat, nc, threads);
    return st;
}

AERO_HIDDEN bm_status bm_aero_cpu_vlm_cond_range(
    const float *v1_xyz, const float *v2_xyz, const float *cp_xyz,
    const float *nrm_xyz, const float *area, const float *cond, const float *A,
    const float *T, const float *LU, const int32_t *ipiv, float *gamma_out,
    float *dcp_out, float *coeffs_out, const bm_aero_vlm_params *params,
    uint32_t c0, uint32_t c1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (c0 >= c1) return BM_OK;
    const uint32_t N = params->n_panels;
    const uint32_t nc = c1 - c0;
    const size_t nc_bytes = (size_t)N * nc * sizeof(float);
    int sl_b = -1, sl_x = -1, sl_tg = -1, sl_ag = -1, sl_cv = -1;
    float *rhs = (float *)aero_scratch_alloc(nc_bytes, &sl_b);
    float *xmat = (float *)aero_scratch_alloc(nc_bytes, &sl_x);
    float *cv = (float *)aero_scratch_alloc((size_t)nc * 6u * sizeof(float), &sl_cv);
    if (!rhs || !xmat || !cv) {
        aero_scratch_free(rhs, sl_b);
        aero_scratch_free(xmat, sl_x);
        aero_scratch_free(cv, sl_cv);
        return BM_ERR_MEMORY;
    }
    for (uint32_t cc = 0u; cc < nc; cc++) {
        const uint32_t c = c0 + cc;
        const float al = cond[c * 6u + 0u], be = cond[c * 6u + 1u];
        const float ph = cond[c * 6u + 2u], qh = cond[c * 6u + 3u],
                    rh = cond[c * 6u + 4u], vinf = cond[c * 6u + 5u];
        const float cb = cosf(be);
        cv[cc * 6u + 0u] = vinf * cosf(al) * cb;
        cv[cc * 6u + 1u] = -vinf * sinf(be);
        cv[cc * 6u + 2u] = vinf * sinf(al) * cb;
        cv[cc * 6u + 3u] = (2.0f * vinf * ph) / params->b_ref;
        cv[cc * 6u + 4u] = (2.0f * vinf * qh) / params->c_ref;
        cv[cc * 6u + 5u] = (2.0f * vinf * rh) / params->b_ref;
    }
    uint32_t rparts =
        ((uint64_t)N * nc >= 16384ull) ? resolve_threads(params->threads, N, 64u) : 1u;
    vlm_rhs_ctx rctx = {cp_xyz, nrm_xyz, cv, rhs, xmat, N, nc, rparts,
                        params->x_ref, params->y_ref, params->z_ref};
    if (rparts <= 1u) vlm_rhs_worker(&rctx, 0u);
    else bm_sme_pool_run(vlm_rhs_worker, &rctx, rparts);

    bm_status st = vlm_lu_solve_sme_rec(N, nc, LU, ipiv, xmat, params->threads);
    float *tgam = NULL, *agam = NULL;
    if (st == BM_OK && bm_sme_present() && N >= 64u && nc >= 4u) {
        tgam = (float *)aero_scratch_alloc(nc_bytes, &sl_tg);
        agam = (float *)aero_scratch_alloc(nc_bytes, &sl_ag);
        const uint32_t g_th =
            params->threads != 0u ? params->threads : (N <= 512u ? 1u : 2u);
        if (tgam != NULL && agam != NULL) {
            if (bm_sme_sgemm(N, nc, N, T, xmat, tgam, g_th) != BM_OK ||
                bm_sme_sgemm(N, nc, N, A, xmat, agam, g_th) != BM_OK) {
                aero_scratch_free(tgam, sl_tg); tgam = NULL; sl_tg = -1;
                aero_scratch_free(agam, sl_ag); agam = NULL; sl_ag = -1;
            }
        }
    }
    if (st == BM_OK) {
        bm_aero_vlm_params subp = *params;
        subp.n_conds = nc;
        uint32_t parts = resolve_threads(params->threads, nc, 1u);
        vlm_post_ctx pc;
        memset(&pc, 0, sizeof pc);
        pc.v1_xyz = v1_xyz;
        pc.v2_xyz = v2_xyz;
        pc.cp_xyz = cp_xyz;
        pc.nrm_xyz = nrm_xyz;
        pc.area = area;
        pc.cond = cond + (size_t)c0 * 6u;
        pc.A_orig = A;
        pc.T = T;
        pc.rhs = rhs;
        pc.gam_mat = xmat;
        pc.tgam_mat = tgam;
        pc.agam_mat = agam;
        pc.gamma_out = gamma_out + (size_t)c0 * N;
        pc.dcp_out = dcp_out ? dcp_out + (size_t)c0 * N : NULL;
        pc.coeffs_out = coeffs_out + (size_t)c0 * 8u;
        pc.p = &subp;
        pc.c0 = 0u;
        pc.c1 = nc;
        pc.parts = parts;
        if (parts <= 1u) {
            vlm_post_worker(&pc, 0u);
        } else {
            bm_sme_pool_run(vlm_post_worker, &pc, parts);
        }
        uint32_t fl = 0u;
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t k = 0u; k < parts; k++) {
            fl |= pc.flags[k];
            tot += pc.tot[k];
            aux += pc.aux[k];
            ssq_merge_d(&sc, &ss, pc.sc[k], pc.ss[k]);
            if (pc.pk[k] > pk) pk = pc.pk[k];
        }
        st = flags_to_status(fl);
        if (tot_out) *tot_out = tot;
        if (aux_out) *aux_out = aux;
        if (sc_out) *sc_out = sc;
        if (ss_out) *ss_out = ss;
        if (pk_out) *pk_out = pk;
    }
    aero_scratch_free(tgam, sl_tg);
    aero_scratch_free(agam, sl_ag);
    aero_scratch_free(cv, sl_cv);
    aero_scratch_free(rhs, sl_b);
    aero_scratch_free(xmat, sl_x);
    return st;
}

bm_status bm_cpu_aero_vlm_f32(const float *v1_xyz, const float *v2_xyz,
                              const float *cp_xyz, const float *nrm_xyz,
                              const float *area, const float *cond,
                              float *gamma_out, float *dcp_out,
                              float *coeffs_out, float *aic_out,
                              const bm_aero_vlm_params *params,
                              bm_aero_info *info)
{
    bm_status st = bm_aero_vlm_params_check(params);
    if (st != BM_OK) return st;
    if (v1_xyz == NULL || v2_xyz == NULL || cp_xyz == NULL || nrm_xyz == NULL ||
        area == NULL || cond == NULL || gamma_out == NULL ||
        coeffs_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t N = params->n_panels, C = params->n_conds;
    aero_ptr_range ins[6] = {
        {v1_xyz, (size_t)N * 3u * 4u},  {v2_xyz, (size_t)N * 3u * 4u},
        {cp_xyz, (size_t)N * 3u * 4u},  {nrm_xyz, (size_t)N * 3u * 4u},
        {area, (size_t)N * 4u},         {cond, (size_t)C * 6u * 4u},
    };
    aero_ptr_range outs[4] = {
        {gamma_out, (size_t)C * N * 4u},
        {dcp_out, dcp_out != NULL ? (size_t)C * N * 4u : 0u},
        {coeffs_out, (size_t)C * 8u * 4u},
        {aic_out, aic_out != NULL ? (size_t)N * N * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 6u)) return BM_ERR_ARG;

    st = bm_aero_cpu_vlm_validate(v1_xyz, v2_xyz, cp_xyz, nrm_xyz, area, cond,
                                  N, C);
    if (st != BM_OK) return st;

    const size_t nn_bytes = (size_t)N * N * sizeof(float);
    int sl_a = -1, sl_lu = -1, sl_t = -1, sl_ip = -1;
    float *A = (float *)aero_scratch_alloc(nn_bytes, &sl_a);
    float *LU = (float *)aero_scratch_alloc(nn_bytes, &sl_lu);
    float *T = (float *)aero_scratch_alloc(nn_bytes, &sl_t);
    int32_t *ipiv = (int32_t *)aero_scratch_alloc((size_t)N * sizeof(int32_t), &sl_ip);
    if (!A || !LU || !T || !ipiv) {
        aero_scratch_free(A, sl_a);
        aero_scratch_free(LU, sl_lu);
        aero_scratch_free(T, sl_t);
        aero_scratch_free(ipiv, sl_ip);
        return BM_ERR_MEMORY;
    }

    const float rc = params->core_rad == 0.0f ? 1.0e-5f : params->core_rad;
    const float eps2 = fmaxf(rc * rc, 1.0e-20f);
    st = bm_aero_cpu_vlm_asm_range(v1_xyz, v2_xyz, cp_xyz, nrm_xyz, A, LU,
                                   aic_out, T, N, 0u, N, eps2, params->threads);

    if (st == BM_OK) {
        st = bm_aero_cpu_vlm_lu_factor(N, LU, ipiv, params->threads);
    }
    if (st == BM_OK) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        st = bm_aero_cpu_vlm_cond_range(
            v1_xyz, v2_xyz, cp_xyz, nrm_xyz, area, cond, A, T, LU, ipiv,
            gamma_out, dcp_out, coeffs_out, params, 0u, C, &tot, &aux, &sc, &ss,
            &pk);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = C;
            info->counts[0] = N;
            info->counts[1] = C;
            info->total_value = tot;
            info->aux_value = aux;
            info->output_rms = ssq_rms_d(sc, ss, (size_t)C * N);
            info->output_peak = pk;
        }
    }

    aero_scratch_free(A, sl_a);
    aero_scratch_free(LU, sl_lu);
    aero_scratch_free(T, sl_t);
    aero_scratch_free(ipiv, sl_ip);
    return st;
}

// ===========================================================================
// PILLAR 2: 2D Linear-Strength Airfoil Vortex-Panel Method
// ===========================================================================

static inline float compress_cp_f32(float cp0, float mach,
                                    bm_aero_panel2d_comp comp)
{
    if (comp == BM_AERO_COMP_INCOMP || mach <= 0.0f) return cp0;
    float m2 = mach * mach;
    float beta = sqrtf(1.0f - m2);
    if (comp == BM_AERO_COMP_PRANDTL_GLAUERT) return cp0 / beta;
    float den = beta + (m2 / (1.0f + beta)) * (0.5f * cp0);
    float floor_d = 0.05f * beta;
    if (den < floor_d) den = floor_d;
    return cp0 / den;
}

typedef struct panel2d_ctx {
    const float *nodes_xy, *alpha_rad, *mach;
    float *gamma_out, *vt_out, *cp_out, *coeffs_out;
    const bm_aero_panel2d_params *p;
    uint32_t b0, b1, parts;
    double tot[BM_SME_MAX_THREADS];
    double aux[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
    uint32_t flags[BM_SME_MAX_THREADS];
} panel2d_ctx;

static void panel2d_worker(void *vctx, uint32_t part)
{
    panel2d_ctx *ctx = (panel2d_ctx *)vctx;
    const uint32_t total = ctx->b1 - ctx->b0;
    const uint32_t s0 = ctx->b0 + (uint32_t)(((uint64_t)total * part) / ctx->parts);
    const uint32_t s1 =
        ctx->b0 + (uint32_t)(((uint64_t)total * (part + 1u)) / ctx->parts);
    const uint32_t N = ctx->p->n_panels;
    const uint32_t M = N + 2u; // [gamma_0..gamma_N, slack]
    const int shared_geom =
        (ctx->p->flags & BM_AERO_PANEL2D_FLAG_SHARED_GEOM) != 0u;

    int sl_a = -1, sl_lu = -1, sl_ws = -1, sl_p = -1;
    float *A = (float *)aero_scratch_alloc((size_t)M * M * sizeof(float), &sl_a);
    float *LU =
        (float *)aero_scratch_alloc((size_t)M * M * sizeof(float), &sl_lu);
    float *ws = (float *)aero_scratch_alloc(
        ((size_t)N * 5u + (size_t)(N + 1u) * 5u + (size_t)M * 2u) * sizeof(float),
        &sl_ws);
    uint32_t *piv =
        (uint32_t *)aero_scratch_alloc((size_t)M * sizeof(uint32_t), &sl_p);
    if (!A || !LU || !ws || !piv) {
        aero_scratch_free(A, sl_a);
        aero_scratch_free(LU, sl_lu);
        aero_scratch_free(ws, sl_ws);
        aero_scratch_free(piv, sl_p);
        ctx->flags[part] = AERO_ST_MEMORY;
        return;
    }
    float *dx = ws;
    float *dy = dx + N;
    float *L = dy + N;
    float *ct = L + N;
    float *st = ct + N;
    float *px = st + N;
    float *py = px + (N + 1u);
    float *tx = py + (N + 1u);
    float *ty = tx + (N + 1u);
    float *W = ty + (N + 1u);
    float *rhs = W + (N + 1u);
    float *sol = rhs + M;

    uint32_t fl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    int geom_ready = 0;
    float cached_chord = 1.0f;

    for (uint32_t b = s0; b < s1; b++) {
        const float *xy =
            ctx->nodes_xy + (shared_geom ? 0u : (size_t)b * (N + 1u) * 2u);
        const float al = ctx->alpha_rad[b];
        const float mc = ctx->mach != NULL ? ctx->mach[b] : 0.0f;
        uint32_t cfl = 0u;

        if (!isfinite(al) || !isfinite(mc)) cfl |= AERO_ST_NONFINITE;
        if (!shared_geom || !geom_ready) {
            if (!check_all_finite_neon(xy, (size_t)(N + 1u) * 2u)) {
                cfl |= AERO_ST_NONFINITE;
            }
        }
        if ((cfl & AERO_ST_NONFINITE) != 0u) {
            fl |= cfl;
            continue;
        }
        if (fabsf(al) >= AERO_HALF_PI_F || mc < 0.0f || mc >= 0.7f) {
            cfl |= AERO_ST_RANGE;
        }

        if (!shared_geom || !geom_ready) {
            float xmin = xy[0], xmax = xy[0];
            for (uint32_t j = 0u; j < N; j++) {
                float x0 = xy[j * 2u + 0u], y0 = xy[j * 2u + 1u];
                float x1 = xy[(j + 1u) * 2u + 0u], y1 = xy[(j + 1u) * 2u + 1u];
                if (x1 < xmin) xmin = x1;
                if (x1 > xmax) xmax = x1;
                dx[j] = x1 - x0;
                dy[j] = y1 - y0;
                L[j] = hypotf(dx[j], dy[j]);
                if (!(L[j] > 0.0f) || !isfinite(L[j])) {
                    cfl |= AERO_ST_RANGE;
                    L[j] = 1.0f;
                }
                ct[j] = dx[j] / L[j];
                st[j] = dy[j] / L[j];
            }
            cached_chord = xmax - xmin;
            if (!(cached_chord > 0.0f)) cfl |= AERO_ST_RANGE;
            if ((cfl & AERO_ST_RANGE) != 0u) {
                fl |= cfl;
                continue;
            }
            // Node weights & tangents satisfying sum_i W[i] * t_i = (0, 0)
            for (uint32_t i = 0u; i <= N; i++) {
                float Tx, Ty;
                if (i == 0u) {
                    Tx = 0.5f * dx[0];
                    Ty = 0.5f * dy[0];
                    px[0] = xy[0] + 0.25f * dx[0];
                    py[0] = xy[1] + 0.25f * dy[0];
                } else if (i == N) {
                    Tx = 0.5f * dx[N - 1u];
                    Ty = 0.5f * dy[N - 1u];
                    px[N] = xy[N * 2u + 0u] - 0.25f * dx[N - 1u];
                    py[N] = xy[N * 2u + 1u] - 0.25f * dy[N - 1u];
                } else {
                    Tx = 0.5f * (dx[i - 1u] + dx[i]);
                    Ty = 0.5f * (dy[i - 1u] + dy[i]);
                    px[i] = xy[i * 2u + 0u];
                    py[i] = xy[i * 2u + 1u];
                }
                W[i] = hypotf(Tx, Ty);
                if (!(W[i] > 0.0f)) {
                    cfl |= AERO_ST_RANGE;
                    W[i] = 1.0f;
                }
                tx[i] = Tx / W[i];
                ty[i] = Ty / W[i];
            }
            if ((cfl & AERO_ST_RANGE) != 0u) {
                fl |= cfl;
                continue;
            }
            // Assemble second-kind nodal linear-vortex influence matrix
            memset(A, 0, (size_t)M * M * sizeof(float));
            const float inv2pi = AERO_INV_2PI_F;
            for (uint32_t i = 0u; i <= N; i++) {
                float *Ai = A + (size_t)i * M;
                const float pxi = px[i], pyi = py[i];
                const float txi = tx[i], tyi = ty[i];
                for (uint32_t j = 0u; j < N; j++) {
                    if (i == 0u && j == 0u) {
                        Ai[0] += -0.375f;
                        Ai[1] += -0.125f;
                        continue;
                    }
                    if (i == N && j == N - 1u) {
                        Ai[N - 1u] += -0.125f;
                        Ai[N] += -0.375f;
                        continue;
                    }
                    const float tj_ti = ct[j] * txi + st[j] * tyi;
                    const float nj_ti = (-st[j]) * txi + ct[j] * tyi;
                    if (i >= 1u && i < N && (j == i || j == i - 1u)) {
                        float ua, ub, wa, wb;
                        if (j == i) {
                            ua = -0.25f;
                            ub = 0.0f;
                            wa = (logf(L[j]) - 1.0f) * inv2pi;
                            wb = inv2pi;
                        } else {
                            ua = 0.0f;
                            ub = -0.25f;
                            wa = -inv2pi;
                            wb = -(logf(L[j]) - 1.0f) * inv2pi;
                        }
                        Ai[j] += ua * tj_ti + wa * nj_ti;
                        Ai[j + 1u] += ub * tj_ti + wb * nj_ti;
                        continue;
                    }
                    const float rx = pxi - xy[j * 2u + 0u];
                    const float ry = pyi - xy[j * 2u + 1u];
                    const float xi = rx * ct[j] + ry * st[j];
                    const float eta = -rx * st[j] + ry * ct[j];
                    const float xim = xi - L[j];
                    const float r1sq = xi * xi + eta * eta;
                    float ua, ub, wa, wb;
                    if (r1sq > 9.0f * L[j] * L[j]) {
                        // Cancellation-free 3-point Gauss-Legendre far-field
                        static const float gp[3] = {0.112701665f, 0.5f,
                                                    0.887298335f};
                        static const float gw[3] = {0.277777778f, 0.444444444f,
                                                    0.277777778f};
                        ua = ub = wa = wb = 0.0f;
                        for (int q = 0; q < 3; q++) {
                            float pq = gp[q], wq = gw[q];
                            float xq = xi - L[j] * pq;
                            float ir2 = 1.0f / (xq * xq + eta * eta);
                            float uq = eta * ir2, vq = -xq * ir2;
                            float om = 1.0f - pq;
                            ua += wq * om * uq;
                            ub += wq * pq * uq;
                            wa += wq * om * vq;
                            wb += wq * pq * vq;
                        }
                        float fac = L[j] * inv2pi;
                        ua *= fac;
                        ub *= fac;
                        wa *= fac;
                        wb *= fac;
                    } else {
                        const float r2sq = xim * xim + eta * eta;
                        const float ell = 0.5f * logf(r2sq / r1sq);
                        const float beta =
                            atan2f(eta * L[j], xi * xim + eta * eta);
                        const float inv2piL = inv2pi / L[j];
                        ub = (xi * beta + eta * ell) * inv2piL;
                        wb = (L[j] + xi * ell - eta * beta) * inv2piL;
                        ua = beta * inv2pi - ub;
                        wa = ell * inv2pi - wb;
                    }
                    Ai[j] += ua * tj_ti + wa * nj_ti;
                    Ai[j + 1u] += ub * tj_ti + wb * nj_ti;
                }
                Ai[N + 1u] = 1.0f;
            }
            // Exact Lewis back-diagonal correction enforcing sum_i W[i]*A[i,k]=0
            for (uint32_t k = 0u; k <= N; k++) {
                double soff = 0.0;
                for (uint32_t i = 0u; i <= N; i++) {
                    if (i != k) soff += (double)W[i] * (double)A[(size_t)i * M + k];
                }
                A[(size_t)k * M + k] = (float)(-soff / (double)W[k]);
            }
            // Exact Kutta condition row: gamma_0 + gamma_N = 0
            A[(size_t)(N + 1u) * M + 0u] = 1.0f;
            A[(size_t)(N + 1u) * M + N] = 1.0f;

            memcpy(LU, A, (size_t)M * M * sizeof(float));
            int lrc = dense_lu_factor_f32(LU, piv, M);
            if (lrc == -2) {
                fl |= AERO_ST_NONFINITE;
                continue;
            }
            if (lrc != 0) {
                fl |= AERO_ST_RANGE;
                continue;
            }
            geom_ready = 1;
        }
        if ((cfl & AERO_ST_RANGE) != 0u) {
            fl |= cfl;
            continue;
        }

        const float ca = cosf(al), sa = sinf(al);
        for (uint32_t i = 0u; i <= N; i++) rhs[i] = -(ca * tx[i] + sa * ty[i]);
        rhs[N + 1u] = 0.0f;
        dense_lu_solve_vec_f32(LU, piv, rhs, sol, M);

        float *gout = ctx->gamma_out + (size_t)b * (N + 1u);
        for (uint32_t i = 0u; i <= N; i++) {
            if (!isfinite(sol[i])) fl |= AERO_ST_NONFINITE;
            gout[i] = sol[i];
        }
        // Linear residual ||A*sol - rhs||_inf / ||rhs||_inf
        double r_max = 0.0, b_max = 0.0;
        for (uint32_t i = 0u; i < M; i++) {
            const float *Ai = A + (size_t)i * M;
            double dot = 0.0;
            for (uint32_t j = 0u; j < M; j++) dot += (double)Ai[j] * (double)sol[j];
            double re = fabs(dot - (double)rhs[i]);
            double ab = fabs((double)rhs[i]);
            if (re > r_max) r_max = re;
            if (ab > b_max) b_max = ab;
        }
        const float lin_resid = (float)(b_max > 0.0 ? r_max / b_max : r_max);

        // Surface Vt, Cp, circulation Cl, pressure Cl, pitching moment Cm_ref
        float *vout = ctx->vt_out != NULL ? ctx->vt_out + (size_t)b * N : NULL;
        float *cpout = ctx->cp_out + (size_t)b * N;
        double gamma_int = 0.0, fx_sum = 0.0, fy_sum = 0.0, cm_sum = 0.0;
        for (uint32_t j = 0u; j < N; j++) {
            float vt = 0.5f * (gout[j] + gout[j + 1u]);
            float cp0 = 1.0f - vt * vt;
            float cp = compress_cp_f32(cp0, mc, ctx->p->comp);
            if (vout != NULL) vout[j] = vt;
            cpout[j] = cp;
            if (!isfinite(cp)) fl |= AERO_ST_NONFINITE;
            ssq_add_d(&sc, &ss, (double)cp);
            double ac = fabs((double)cp);
            if (ac > pk) pk = ac;
            gamma_int += (double)vt * (double)L[j];
            double fx = (double)cp * (double)dy[j];
            double fy = -(double)cp * (double)dx[j];
            fx_sum += fx;
            fy_sum += fy;
            double xm = 0.5 * ((double)xy[j * 2u + 0u] + (double)xy[(j + 1u) * 2u + 0u]);
            double ym = 0.5 * ((double)xy[j * 2u + 1u] + (double)xy[(j + 1u) * 2u + 1u]);
            cm_sum += -(xm - (double)ctx->p->x_ref) * fy +
                      (ym - (double)ctx->p->y_ref) * fx;
        }
        const double ch = (double)cached_chord;
        double cl_circ = (2.0 * gamma_int) / ch;
        if (ctx->p->comp != BM_AERO_COMP_INCOMP && mc > 0.0f) {
            cl_circ /= sqrt(1.0 - (double)mc * (double)mc);
        }
        const double cl_cp = (-fx_sum * (double)sa + fy_sum * (double)ca) / ch;
        const double cm_ref = cm_sum / (ch * ch);
        // Stagnation point: sign change of gamma from negative to positive
        float x_stag = xy[0], y_stag = xy[1];
        for (uint32_t j = 0u; j < N; j++) {
            float g0 = gout[j], g1 = gout[j + 1u];
            if (g0 <= 0.0f && g1 >= 0.0f && (g1 - g0) > 1.0e-12f) {
                float frac = (-g0) / (g1 - g0);
                x_stag = xy[j * 2u + 0u] + frac * dx[j];
                y_stag = xy[j * 2u + 1u] + frac * dy[j];
                break;
            }
        }
        float *co = ctx->coeffs_out + (size_t)b * 8u;
        co[0] = (float)cl_circ;
        co[1] = (float)cl_cp;
        co[2] = (float)cm_ref;
        co[3] = x_stag;
        co[4] = y_stag;
        co[5] = fabsf(gout[0] + gout[N]);
        co[6] = lin_resid;
        co[7] = cached_chord;
        if (!isfinite(co[0]) || !isfinite(co[1]) || !isfinite(co[2])) {
            fl |= AERO_ST_NONFINITE;
        }
        tot += cl_circ;
        aux += cm_ref;
    }

    aero_scratch_free(A, sl_a);
    aero_scratch_free(LU, sl_lu);
    aero_scratch_free(ws, sl_ws);
    aero_scratch_free(piv, sl_p);
    ctx->tot[part] = tot;
    ctx->aux[part] = aux;
    ctx->sc[part] = sc;
    ctx->ss[part] = ss;
    ctx->pk[part] = pk;
    ctx->flags[part] = fl;
}

AERO_HIDDEN bm_status bm_aero_cpu_panel2d_range(
    const float *nodes_xy, const float *alpha_rad, const float *mach,
    float *gamma_out, float *vt_out, float *cp_out, float *coeffs_out,
    const bm_aero_panel2d_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (b0 >= b1) return BM_OK;
    uint32_t parts = resolve_threads(params->threads, b1 - b0, 1u);
    panel2d_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.nodes_xy = nodes_xy;
    ctx.alpha_rad = alpha_rad;
    ctx.mach = mach;
    ctx.gamma_out = gamma_out;
    ctx.vt_out = vt_out;
    ctx.cp_out = cp_out;
    ctx.coeffs_out = coeffs_out;
    ctx.p = params;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    if (parts <= 1u) {
        panel2d_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(panel2d_worker, &ctx, parts);
    }
    uint32_t fl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t k = 0u; k < parts; k++) {
        fl |= ctx.flags[k];
        tot += ctx.tot[k];
        aux += ctx.aux[k];
        ssq_merge_d(&sc, &ss, ctx.sc[k], ctx.ss[k]);
        if (ctx.pk[k] > pk) pk = ctx.pk[k];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return flags_to_status(fl);
}

bm_status bm_cpu_aero_panel2d_f32(const float *nodes_xy, const float *alpha_rad,
                                  const float *mach, float *gamma_out,
                                  float *vt_out, float *cp_out,
                                  float *coeffs_out,
                                  const bm_aero_panel2d_params *params,
                                  bm_aero_info *info)
{
    bm_status st = bm_aero_panel2d_params_check(params);
    if (st != BM_OK) return st;
    if (nodes_xy == NULL || alpha_rad == NULL || gamma_out == NULL ||
        cp_out == NULL || coeffs_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, N = params->n_panels;
    const int shared_geom =
        (params->flags & BM_AERO_PANEL2D_FLAG_SHARED_GEOM) != 0u;
    const size_t sz_xy =
        (size_t)(shared_geom ? 1u : B) * (N + 1u) * 2u * sizeof(float);
    aero_ptr_range ins[3] = {
        {nodes_xy, sz_xy},
        {alpha_rad, (size_t)B * 4u},
        {mach, mach != NULL ? (size_t)B * 4u : 0u},
    };
    aero_ptr_range outs[4] = {
        {gamma_out, (size_t)B * (N + 1u) * 4u},
        {vt_out, vt_out != NULL ? (size_t)B * N * 4u : 0u},
        {cp_out, (size_t)B * N * 4u},
        {coeffs_out, (size_t)B * 8u * 4u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_aero_cpu_panel2d_range(nodes_xy, alpha_rad, mach, gamma_out, vt_out,
                                   cp_out, coeffs_out, params, 0u, B, &tot,
                                   &aux, &sc, &ss, &pk);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->counts[0] = B;
        info->counts[1] = N;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)B * N);
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 3: Integral Viscous Boundary Layer (Thwaites + Michel + Head RK4)
// ===========================================================================

static inline float bl_thwaites_H(float lam)
{
    if (lam >= 0.0f) return 2.591f - 3.75f * lam + 5.24f * lam * lam;
    return 0.0731f / (0.14f + lam) + 2.06885714f;
}

static inline float bl_thwaites_l(float lam)
{
    if (lam >= 0.0f) return 0.2205f + 1.57f * lam - 1.8f * lam * lam;
    return 0.2205f + 1.402f * lam + (0.018f * lam) / (0.107f + lam);
}

static inline float bl_head_H1(float h)
{
    float hc = h < 1.12f ? 1.12f : h;
    if (hc <= 1.6f) return 3.3f + 0.8234f * powf(hc - 1.1f, -1.287f);
    return 3.3f + 1.5501f * powf(hc - 0.6778f, -3.064f);
}

static inline float bl_head_H(float h1)
{
    const float h1_mid = 5.3085426f;
    float d = h1 - 3.3f;
    if (d < 0.05f) d = 0.05f;
    if (h1 >= h1_mid) return 1.1f + 0.8598916f * powf(d, -0.77700078f);
    return 0.6778f + 1.1585850f * powf(d, -0.32637076f);
}

static inline float bl_head_F(float h1)
{
    float d = h1 - 3.0f;
    if (d < 0.05f) d = 0.05f;
    return 0.0306f * powf(d, -0.6169f);
}

static inline float bl_lt_cf(float h, float re_th)
{
    float rt = re_th < 10.0f ? 10.0f : re_th;
    return 0.246f * expf(-1.5611525f * h) * powf(rt, -0.268f);
}

typedef struct bl_ctx {
    const float *s_arc, *ue, *re_num;
    float *theta_out, *h_out, *cf_out, *summary_out;
    const bm_aero_bl_params *p;
    uint32_t b0, b1, parts;
    double tot[BM_SME_MAX_THREADS];
    double aux[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
    uint32_t sep_cnt[BM_SME_MAX_THREADS];
    uint32_t turb_cnt[BM_SME_MAX_THREADS];
    uint32_t flags[BM_SME_MAX_THREADS];
} bl_ctx;

static void bl_worker(void *vctx, uint32_t part)
{
    bl_ctx *ctx = (bl_ctx *)vctx;
    const uint32_t total = ctx->b1 - ctx->b0;
    const uint32_t i0 = ctx->b0 + (uint32_t)(((uint64_t)total * part) / ctx->parts);
    const uint32_t i1 =
        ctx->b0 + (uint32_t)(((uint64_t)total * (part + 1u)) / ctx->parts);
    const uint32_t S = ctx->p->n_stations;
    const float h_sep_turb =
        ctx->p->h_sep_turb == 0.0f ? 2.4f : ctx->p->h_sep_turb;
    const float x_tr_forced = ctx->p->x_tr_forced;

    uint32_t fl = 0u, sep_c = 0u, turb_c = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = i0; b < i1; b++) {
        const float *s = ctx->s_arc + (size_t)b * S;
        const float *u = ctx->ue + (size_t)b * S;
        const float Re = ctx->re_num[b];
        uint32_t bfl = 0u;

        if (!isfinite(Re) || !check_all_finite_neon(s, S) ||
            !check_all_finite_neon(u, S)) {
            fl |= AERO_ST_NONFINITE;
            continue;
        }
        if (!(Re > 0.0f) || s[0] < 0.0f || u[0] < 0.0f) bfl |= AERO_ST_RANGE;
        float u_max = u[0];
        for (uint32_t k = 1u; k < S; k++) {
            if (!(s[k] > s[k - 1u]) || !(u[k] > 0.0f)) bfl |= AERO_ST_RANGE;
            if (u[k] > u_max) u_max = u[k];
        }
        if (!(u_max > 0.0f)) bfl |= AERO_ST_RANGE;
        if (bfl != 0u) {
            fl |= bfl;
            continue;
        }

        float *tho = ctx->theta_out + (size_t)b * S;
        float *ho = ctx->h_out + (size_t)b * S;
        float *cfo = ctx->cf_out + (size_t)b * S;

        const float du0 = (u[1] - u[0]) / (s[1] - s[0]);
        float th2 = 0.0f;
        if (u[0] <= 1.0e-7f * u_max) {
            float slope = du0 > 1.0e-6f ? du0 : 1.0e-6f;
            th2 = 0.075f / (Re * slope);
        } else {
            float s_init = s[0] > 1.0e-12f ? s[0] : 1.0e-12f;
            th2 = (0.44105f * s_init) / (Re * u[0]);
        }
        if (th2 < 1.0e-24f) th2 = 1.0e-24f;
        float th = sqrtf(th2);
        float lam0 = Re * th2 * du0;
        float lam0_c = lam0 < -0.09f ? -0.09f : (lam0 > 0.25f ? 0.25f : lam0);
        float h = bl_thwaites_H(lam0_c);
        float re_th0 = Re * u[0] * th;
        float cf = u[0] > 0.0f
                       ? (2.0f * bl_thwaites_l(lam0_c)) /
                             (re_th0 > 1.0e-6f ? re_th0 : 1.0e-6f)
                       : 0.0f;
        tho[0] = th;
        ho[0] = h;
        cfo[0] = cf;
        ssq_add_d(&sc, &ss, (double)th);
        if ((double)th > pk) pk = (double)th;
        if (!isfinite(th) || !isfinite(h) || !isfinite(cf)) {
            fl |= AERO_ST_NONFINITE;
        }

        float u0h = u[0] / u_max;
        float u0h2 = u0h * u0h;
        float u0h6 = u0h2 * u0h2 * u0h2;
        double integ = ((double)th2 * (double)Re * (double)u_max * (double)u0h6) /
                       0.44105;

        int turb = 0;
        int separated = 0;
        int lam_sep = 0;
        float s_tr = s[S - 1u];
        float s_sep = s[S - 1u];
        double cf_int = 0.0;
        float y2 = 0.0f;

        for (uint32_t k = 1u; k < S; k++) {
            const float ds = s[k] - s[k - 1u];
            const float ua = u[k - 1u], ub = u[k];
            const float du = (ub - ua) / ds;
            const float cf_prev = cfo[k - 1u];

            if (!turb) {
                float ha = ua / u_max, hb = ub / u_max;
                float ha2 = ha * ha, hb2 = hb * hb;
                float ha3 = ha2 * ha, hb3 = hb2 * hb;
                float ha4 = ha2 * ha2, hb4 = hb2 * hb2;
                float ha5 = ha4 * ha, hb5 = hb4 * hb;
                integ += ((double)ds *
                          ((double)ha5 + (double)(ha4 * hb) +
                           (double)(ha3 * hb2) + (double)(ha2 * hb3) +
                           (double)(ha * hb4) + (double)hb5)) /
                         6.0;
                float hb6 = hb3 * hb3;
                float hb6_c = hb6 > 1.0e-30f ? hb6 : 1.0e-30f;
                th2 = (float)((0.44105 * integ) /
                              ((double)Re * (double)u_max * (double)hb6_c));
                if (th2 < 1.0e-24f) th2 = 1.0e-24f;
                th = sqrtf(th2);
                float lam = Re * th2 * du;
                if (lam <= -0.09f && !separated) {
                    separated = 1;
                    lam_sep = 1;
                    s_sep = s[k];
                }
                float lam_c = lam < -0.09f ? -0.09f : (lam > 0.25f ? 0.25f : lam);
                h = bl_thwaites_H(lam_c);
                float re_th = Re * ub * th;
                cf = (2.0f * bl_thwaites_l(lam_c)) /
                     (re_th > 1.0e-6f ? re_th : 1.0e-6f);

                float ds_tot = s[k] - s[0];
                float re_s = Re * ub * (ds_tot > 1.0e-12f ? ds_tot : 1.0e-12f);
                float re_th_tr =
                    1.174f * (1.0f + 22400.0f / re_s) * powf(re_s, 0.46f);
                int hit_tr = (x_tr_forced > 0.0f) ? (s[k] >= x_tr_forced)
                                                  : (re_th >= re_th_tr);
                if (hit_tr) {
                    turb = 1;
                    s_tr = s[k];
                    float ht = h - 1.1f;
                    if (ht < 1.25f) ht = 1.25f;
                    if (ht > 1.65f) ht = 1.65f;
                    h = ht;
                    float h1 = bl_head_H1(h);
                    y2 = ub * th * h1;
                    cf = bl_lt_cf(h, re_th);
                }
            } else {
                const float th0 = tho[k - 1u];
                const float y20 = y2;
                const float um = 0.5f * (ua + ub);

                // Stage 1
                float tp = th0 > 1.0e-9f ? th0 : 1.0e-9f;
                float u_c = ua > 1.0e-9f ? ua : 1.0e-9f;
                float h1 = y20 / (u_c * tp);
                float hl = bl_head_H(h1);
                float cfl = bl_lt_cf(hl, Re * u_c * tp);
                float k1a = 0.5f * cfl - (hl + 2.0f) * (tp / u_c) * du;
                float k1b = u_c * bl_head_F(h1);

                // Stage 2
                float t2 = th0 + 0.5f * ds * k1a;
                if (t2 < 1.0e-9f) t2 = 1.0e-9f;
                float y2_2 = y20 + 0.5f * ds * k1b;
                float um_c = um > 1.0e-9f ? um : 1.0e-9f;
                h1 = y2_2 / (um_c * t2);
                hl = bl_head_H(h1);
                cfl = bl_lt_cf(hl, Re * um_c * t2);
                float k2a = 0.5f * cfl - (hl + 2.0f) * (t2 / um_c) * du;
                float k2b = um_c * bl_head_F(h1);

                // Stage 3
                float t3 = th0 + 0.5f * ds * k2a;
                if (t3 < 1.0e-9f) t3 = 1.0e-9f;
                float y2_3 = y20 + 0.5f * ds * k2b;
                h1 = y2_3 / (um_c * t3);
                hl = bl_head_H(h1);
                cfl = bl_lt_cf(hl, Re * um_c * t3);
                float k3a = 0.5f * cfl - (hl + 2.0f) * (t3 / um_c) * du;
                float k3b = um_c * bl_head_F(h1);

                // Stage 4
                float t4 = th0 + ds * k3a;
                if (t4 < 1.0e-9f) t4 = 1.0e-9f;
                float y2_4 = y20 + ds * k3b;
                float ub_c = ub > 1.0e-9f ? ub : 1.0e-9f;
                h1 = y2_4 / (ub_c * t4);
                hl = bl_head_H(h1);
                cfl = bl_lt_cf(hl, Re * ub_c * t4);
                float k4a = 0.5f * cfl - (hl + 2.0f) * (t4 / ub_c) * du;
                float k4b = ub_c * bl_head_F(h1);

                th = th0 + (ds / 6.0f) * (k1a + 2.0f * k2a + 2.0f * k3a + k4a);
                if (th < 1.0e-9f) th = 1.0e-9f;
                y2 = y20 + (ds / 6.0f) * (k1b + 2.0f * k2b + 2.0f * k3b + k4b);
                float y2_min = 3.05f * ub_c * th;
                if (y2 < y2_min) y2 = y2_min;
                h1 = y2 / (ub_c * th);
                h = bl_head_H(h1);
                cf = bl_lt_cf(h, Re * ub_c * th);
                if (h >= h_sep_turb && !separated) {
                    separated = 1;
                    s_sep = s[k];
                }
            }

            tho[k] = th;
            ho[k] = h;
            cfo[k] = cf;
            cf_int += 0.5 * (double)(cf_prev + cf) * (double)ds;
            ssq_add_d(&sc, &ss, (double)th);
            if ((double)th > pk) pk = (double)th;
            if (!isfinite(th) || !isfinite(h) || !isfinite(cf)) {
                fl |= AERO_ST_NONFINITE;
            }
        }

        const float th_te = tho[S - 1u];
        const float h_te = ho[S - 1u];
        const float cd_sy =
            2.0f * th_te * powf(u[S - 1u], 0.5f * (h_te + 5.0f));
        const float regime =
            turb ? (separated ? 3.0f : 2.0f) : (lam_sep ? 1.0f : 0.0f);
        float *so = ctx->summary_out + (size_t)b * 8u;
        so[0] = cd_sy;
        so[1] = s_tr;
        so[2] = s_sep;
        so[3] = (float)cf_int;
        so[4] = th_te;
        so[5] = h_te;
        so[6] = regime;
        so[7] = separated ? 1.0f : 0.0f;
        if (!isfinite(cd_sy)) fl |= AERO_ST_NONFINITE;
        tot += (double)cd_sy;
        aux += cf_int;
        if (separated) sep_c++;
        if (turb) turb_c++;
    }

    ctx->tot[part] = tot;
    ctx->aux[part] = aux;
    ctx->sc[part] = sc;
    ctx->ss[part] = ss;
    ctx->pk[part] = pk;
    ctx->sep_cnt[part] = sep_c;
    ctx->turb_cnt[part] = turb_c;
    ctx->flags[part] = fl;
}

AERO_HIDDEN bm_status bm_aero_cpu_bl_range(
    const float *s_arc, const float *ue, const float *re_num, float *theta_out,
    float *h_out, float *cf_out, float *summary_out,
    const bm_aero_bl_params *params, uint32_t b0, uint32_t b1,
    uint32_t *turb_out, uint32_t *sep_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out)
{
    if (b0 >= b1) return BM_OK;
    uint32_t parts = resolve_threads(params->threads, b1 - b0, 1u);
    bl_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.s_arc = s_arc;
    ctx.ue = ue;
    ctx.re_num = re_num;
    ctx.theta_out = theta_out;
    ctx.h_out = h_out;
    ctx.cf_out = cf_out;
    ctx.summary_out = summary_out;
    ctx.p = params;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    if (parts <= 1u) {
        bl_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(bl_worker, &ctx, parts);
    }
    uint32_t fl = 0u, tc = 0u, scnt = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t k = 0u; k < parts; k++) {
        fl |= ctx.flags[k];
        tc += ctx.turb_cnt[k];
        scnt += ctx.sep_cnt[k];
        tot += ctx.tot[k];
        aux += ctx.aux[k];
        ssq_merge_d(&sc, &ss, ctx.sc[k], ctx.ss[k]);
        if (ctx.pk[k] > pk) pk = ctx.pk[k];
    }
    if (turb_out) *turb_out = tc;
    if (sep_out) *sep_out = scnt;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return flags_to_status(fl);
}

bm_status bm_cpu_aero_bl_f32(const float *s_arc, const float *ue,
                             const float *re_num, float *theta_out,
                             float *h_out, float *cf_out, float *summary_out,
                             const bm_aero_bl_params *params,
                             bm_aero_info *info)
{
    bm_status st = bm_aero_bl_params_check(params);
    if (st != BM_OK) return st;
    if (s_arc == NULL || ue == NULL || re_num == NULL || theta_out == NULL ||
        h_out == NULL || cf_out == NULL || summary_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, S = params->n_stations;
    const size_t sz_bs = (size_t)B * S * sizeof(float);
    aero_ptr_range ins[3] = {
        {s_arc, sz_bs}, {ue, sz_bs}, {re_num, (size_t)B * 4u}};
    aero_ptr_range outs[4] = {
        {theta_out, sz_bs}, {h_out, sz_bs}, {cf_out, sz_bs},
        {summary_out, (size_t)B * 8u * 4u}};
    if (check_cpu_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    uint32_t tc = 0u, scnt = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_aero_cpu_bl_range(s_arc, ue, re_num, theta_out, h_out, cf_out,
                              summary_out, params, 0u, B, &tc, &scnt, &tot,
                              &aux, &sc, &ss, &pk);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->counts[0] = B;
        info->counts[1] = tc;
        info->counts[2] = scnt;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)B * S);
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 4: Nonlinear Prandtl Lifting-Line Wing Aerodynamics
// ===========================================================================

static inline void ll_eval_polar(float alpha_eff, float a0, float alpha_l0,
                                 float stall_k, float cd0, float cd2,
                                 const float *pa, const float *pcl,
                                 const float *pcd, uint32_t np, float *cl_out,
                                 float *dcl_out, float *cd_out)
{
    if (np >= 2u && pa != NULL) {
        if (alpha_eff <= pa[0]) {
            float da = pa[1] - pa[0];
            float sl = (pcl[1] - pcl[0]) / da;
            *cl_out = pcl[0] + sl * (alpha_eff - pa[0]);
            *dcl_out = sl;
            *cd_out = pcd[0];
            return;
        }
        if (alpha_eff >= pa[np - 1u]) {
            float da = pa[np - 1u] - pa[np - 2u];
            float sl = (pcl[np - 1u] - pcl[np - 2u]) / da;
            *cl_out = pcl[np - 1u] + sl * (alpha_eff - pa[np - 1u]);
            *dcl_out = sl;
            *cd_out = pcd[np - 1u];
            return;
        }
        uint32_t lo = 0u, hi = np - 1u;
        while (hi - lo > 1u) {
            uint32_t mid = (lo + hi) >> 1;
            if (pa[mid] <= alpha_eff) lo = mid;
            else hi = mid;
        }
        float da = pa[lo + 1u] - pa[lo];
        float t = (alpha_eff - pa[lo]) / da;
        float sl = (pcl[lo + 1u] - pcl[lo]) / da;
        *cl_out = pcl[lo] + t * (pcl[lo + 1u] - pcl[lo]);
        *dcl_out = sl;
        *cd_out = pcd[lo] + t * (pcd[lo + 1u] - pcd[lo]);
        return;
    }
    const float da = alpha_eff - alpha_l0;
    if (stall_k == 0.0f) {
        float cl = a0 * da;
        *cl_out = cl;
        *dcl_out = a0;
        *cd_out = cd0 + cd2 * cl * cl;
        return;
    }
    // Smooth nonlinear stall polar: cl(da) = a0*da - stall_k * da^3 / (1 + (da/0.22)^2)
    const float inv_s2 = 1.0f / (0.22f * 0.22f);
    const float da2 = da * da;
    const float den = 1.0f + da2 * inv_s2;
    const float cl = a0 * da - stall_k * (da2 * da) / den;
    const float dcl =
        a0 - stall_k * ((3.0f * da2 * den - 2.0f * da2 * da2 * inv_s2) / (den * den));
    *cl_out = cl;
    *dcl_out = dcl;
    *cd_out = cd0 + cd2 * cl * cl;
}

typedef struct ll_ctx {
    const float *chord, *twist, *wing_cfg;
    const float *pa, *pcl, *pcd;
    const float *S_mat, *sin_th;
    float *gamma_out, *alpha_eff_out, *cl_sec_out, *cdi_sec_out, *wing_out;
    const bm_aero_ll_params *p;
    uint32_t b0, b1, parts;
    uint32_t max_it[BM_SME_MAX_THREADS];
    uint32_t conv_cnt[BM_SME_MAX_THREADS];
    double tot[BM_SME_MAX_THREADS];
    double aux[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
    uint32_t flags[BM_SME_MAX_THREADS];
} ll_ctx;

static void ll_worker(void *vctx, uint32_t part)
{
    ll_ctx *ctx = (ll_ctx *)vctx;
    const uint32_t total = ctx->b1 - ctx->b0;
    const uint32_t i0 = ctx->b0 + (uint32_t)(((uint64_t)total * part) / ctx->parts);
    const uint32_t i1 =
        ctx->b0 + (uint32_t)(((uint64_t)total * (part + 1u)) / ctx->parts);
    const uint32_t M = ctx->p->n_stations;
    const uint32_t np = ctx->p->n_polar;
    const uint32_t max_iters =
        ctx->p->max_iters == 0u ? 40u : ctx->p->max_iters;
    const float tol = ctx->p->tol == 0.0f ? 1.0e-5f : ctx->p->tol;

    int sl_j = -1, sl_ws = -1, sl_p = -1;
    float *J = (float *)aero_scratch_alloc((size_t)M * M * sizeof(float), &sl_j);
    float *ws = (float *)aero_scratch_alloc((size_t)M * 9u * sizeof(float), &sl_ws);
    uint32_t *piv =
        (uint32_t *)aero_scratch_alloc((size_t)M * sizeof(uint32_t), &sl_p);
    if (!J || !ws || !piv) {
        aero_scratch_free(J, sl_j);
        aero_scratch_free(ws, sl_ws);
        aero_scratch_free(piv, sl_p);
        ctx->flags[part] = AERO_ST_MEMORY;
        return;
    }
    float *An = ws;
    float *An_try = An + M;
    float *F = An_try + M;
    float *dA = F + M;
    float *aeff = dA + M;
    float *ai = aeff + M;
    float *cl_v = ai + M;
    float *dcl_v = cl_v + M;
    float *cd_v = dcl_v + M;

    uint32_t fl = 0u, mit = 0u, ccnt = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = i0; b < i1; b++) {
        const float *ch = ctx->chord + (size_t)b * M;
        const float *tw = ctx->twist + (size_t)b * M;
        const float *cfg = ctx->wing_cfg + (size_t)b * 8u;
        uint32_t bfl = 0u;

        if (!check_all_finite_neon(ch, M) || !check_all_finite_neon(tw, M) ||
            !check_all_finite_neon(cfg, 8u)) {
            fl |= AERO_ST_NONFINITE;
            continue;
        }
        const float span = cfg[0], vinf = cfg[1], alpha = cfg[2], a0 = cfg[3];
        const float alpha_l0 = cfg[4], stall_k = cfg[5], cd0 = cfg[6],
                    cd2 = cfg[7];
        if (!(span > 0.0f) || !(vinf > 0.0f) || fabsf(alpha) >= AERO_HALF_PI_F ||
            !(a0 > 0.0f) || stall_k < 0.0f || cd0 < 0.0f || cd2 < 0.0f) {
            bfl |= AERO_ST_RANGE;
        }
        double s_quad = 0.0;
        for (uint32_t k = 0u; k < M; k++) {
            if (!(ch[k] > 0.0f)) bfl |= AERO_ST_RANGE;
            s_quad += (double)ch[k] * (double)ctx->sin_th[k];
        }
        if (bfl != 0u) {
            fl |= bfl;
            continue;
        }
        const double s_ref =
            (AERO_PI * (double)span / (2.0 * (double)(M + 1u))) * s_quad;
        const double ar = ((double)span * (double)span) / s_ref;

        // Initial linear Glauert guess for A_n
        memset(An, 0, (size_t)M * sizeof(float));
        An[0] = (float)((a0 * (alpha - alpha_l0)) / (AERO_PI * ar + a0));

        float max_res = 0.0f;
        uint32_t it_used = 0u;
        int failed = 0;

        for (uint32_t it = 0u; it < max_iters; it++) {
            max_res = 0.0f;
            static const float k0123[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            const float32x4_t vstep4 = vdupq_n_f32(4.0f);
            for (uint32_t k = 0u; k < M; k++) {
                const float *Sk = ctx->S_mat + (size_t)k * M;
                const float st_k = ctx->sin_th[k];
                float32x4_t vsg = vdupq_n_f32(0.0f), vsa = vdupq_n_f32(0.0f);
                float32x4_t vn = vld1q_f32(k0123);
                uint32_t n = 0u;
                for (; n + 4u <= M; n += 4u) {
                    float32x4_t vsk = vmulq_f32(vld1q_f32(Sk + n), vld1q_f32(An + n));
                    vsg = vaddq_f32(vsg, vsk);
                    vsa = vfmaq_f32(vsa, vn, vsk);
                    vn = vaddq_f32(vn, vstep4);
                }
                float sum_g = vaddvq_f32(vsg), sum_ai = vaddvq_f32(vsa);
                for (; n < M; n++) {
                    float s_kn = Sk[n] * An[n];
                    sum_g += s_kn;
                    sum_ai += (float)(n + 1u) * s_kn;
                }
                ai[k] = sum_ai / st_k;
                aeff[k] = alpha + tw[k] - ai[k];
                ll_eval_polar(aeff[k], a0, alpha_l0, stall_k, cd0, cd2, ctx->pa,
                              ctx->pcl, ctx->pcd, np, &cl_v[k], &dcl_v[k],
                              &cd_v[k]);
                // Scale equation by sin(theta_k) for O(M) conditioning
                float fk = ((4.0f * span * st_k) / ch[k]) * sum_g - st_k * cl_v[k];
                F[k] = fk;
                float af = fabsf(fk);
                if (af > max_res) max_res = af;
            }
            if (!isfinite(max_res)) {
                fl |= AERO_ST_NONFINITE;
                failed = 1;
                break;
            }
            if (max_res <= tol) {
                it_used = it;
                break;
            }
            // Assemble scaled Jacobian J[k, n] = (4*b*sin(th_k)/c_k + dcl_k*(n+1)) * sin((n+1)*th_k)
            for (uint32_t k = 0u; k < M; k++) {
                const float *Sk = ctx->S_mat + (size_t)k * M;
                float *Jk = J + (size_t)k * M;
                const float mu_k = (4.0f * span * ctx->sin_th[k]) / ch[k];
                const float dk = dcl_v[k];
                float32x4_t vmu = vdupq_n_f32(mu_k), vdk = vdupq_n_f32(dk);
                float32x4_t vn = vld1q_f32(k0123);
                uint32_t n = 0u;
                for (; n + 4u <= M; n += 4u) {
                    vst1q_f32(Jk + n, vmulq_f32(vfmaq_f32(vmu, vdk, vn), vld1q_f32(Sk + n)));
                    vn = vaddq_f32(vn, vstep4);
                }
                for (; n < M; n++) {
                    Jk[n] = (mu_k + dk * (float)(n + 1u)) * Sk[n];
                }
                F[k] = -F[k];
            }
            int lrc = dense_lu_factor_f32(J, piv, M);
            if (lrc == -2) {
                fl |= AERO_ST_NONFINITE;
                failed = 1;
                break;
            }
            if (lrc != 0) {
                fl |= AERO_ST_RANGE;
                failed = 1;
                break;
            }
            dense_lu_solve_vec_f32(J, piv, F, dA, M);

            // Backtracking damped Newton step
            float step = 1.0f;
            int accepted = 0;
            for (uint32_t ls = 0u; ls < 5u; ls++) {
                for (uint32_t n = 0u; n < M; n++) An_try[n] = An[n] + step * dA[n];
                float try_res = 0.0f;
                for (uint32_t k = 0u; k < M; k++) {
                    const float *Sk = ctx->S_mat + (size_t)k * M;
                    const float st_k = ctx->sin_th[k];
                    float32x4_t vsg = vdupq_n_f32(0.0f), vsa = vdupq_n_f32(0.0f);
                    float32x4_t vn = vld1q_f32(k0123);
                    uint32_t n = 0u;
                    for (; n + 4u <= M; n += 4u) {
                        float32x4_t vsk = vmulq_f32(vld1q_f32(Sk + n), vld1q_f32(An_try + n));
                        vsg = vaddq_f32(vsg, vsk);
                        vsa = vfmaq_f32(vsa, vn, vsk);
                        vn = vaddq_f32(vn, vstep4);
                    }
                    float sum_g = vaddvq_f32(vsg), sum_ai = vaddvq_f32(vsa);
                    for (; n < M; n++) {
                        float s_kn = Sk[n] * An_try[n];
                        sum_g += s_kn;
                        sum_ai += (float)(n + 1u) * s_kn;
                    }
                    float cl_t, dcl_t, cd_t;
                    ll_eval_polar(alpha + tw[k] - sum_ai / st_k, a0, alpha_l0,
                                  stall_k, cd0, cd2, ctx->pa, ctx->pcl, ctx->pcd,
                                  np, &cl_t, &dcl_t, &cd_t);
                    float fk =
                        ((4.0f * span * st_k) / ch[k]) * sum_g - st_k * cl_t;
                    float af = fabsf(fk);
                    if (af > try_res) try_res = af;
                }
                if (isfinite(try_res) && (try_res < max_res || ls == 4u)) {
                    memcpy(An, An_try, (size_t)M * sizeof(float));
                    max_res = try_res;
                    accepted = 1;
                    break;
                }
                step *= 0.5f;
            }
            it_used = it + 1u;
            if (!accepted) break;
            if (max_res <= tol) break;
        }
        if (failed) continue;
        if (it_used > mit) mit = it_used;
        if (max_res <= tol) ccnt++;

        // Final outputs
        float *gout = ctx->gamma_out + (size_t)b * M;
        float *aout = ctx->alpha_eff_out ? ctx->alpha_eff_out + (size_t)b * M : NULL;
        float *clout = ctx->cl_sec_out ? ctx->cl_sec_out + (size_t)b * M : NULL;
        float *cdiout = ctx->cdi_sec_out ? ctx->cdi_sec_out + (size_t)b * M : NULL;
        double cdv_quad = 0.0;
        for (uint32_t k = 0u; k < M; k++) {
            const float *Sk = ctx->S_mat + (size_t)k * M;
            const float st_k = ctx->sin_th[k];
            float sum_g = 0.0f, sum_ai = 0.0f;
            for (uint32_t n = 0u; n < M; n++) {
                float s_kn = Sk[n] * An[n];
                sum_g += s_kn;
                sum_ai += (float)(n + 1u) * s_kn;
            }
            float aik = sum_ai / st_k;
            float aek = alpha + tw[k] - aik;
            float clk, dclk, cdk;
            ll_eval_polar(aek, a0, alpha_l0, stall_k, cd0, cd2, ctx->pa,
                          ctx->pcl, ctx->pcd, np, &clk, &dclk, &cdk);
            float gk = 2.0f * span * vinf * sum_g;
            if (!isfinite(gk)) fl |= AERO_ST_NONFINITE;
            gout[k] = gk;
            if (aout) aout[k] = aek;
            if (clout) clout[k] = clk;
            if (cdiout) cdiout[k] = clk * aik;
            cdv_quad += (double)cdk * (double)ch[k] * (double)st_k;
            ssq_add_d(&sc, &ss, (double)gk);
            double ag = fabs((double)gk);
            if (ag > pk) pk = ag;
        }
        double sum_nA2 = 0.0;
        for (uint32_t n = 0u; n < M; n++) {
            sum_nA2 += (double)(n + 1u) * (double)An[n] * (double)An[n];
        }
        const double CL = AERO_PI * ar * (double)An[0];
        const double CDi = AERO_PI * ar * sum_nA2;
        const double CD_visc =
            (AERO_PI * (double)span / (2.0 * (double)(M + 1u) * s_ref)) *
            cdv_quad;
        const double e_osw =
            sum_nA2 > 1.0e-18 ? ((double)An[0] * (double)An[0]) / sum_nA2 : 0.0;

        float *wo = ctx->wing_out + (size_t)b * 8u;
        wo[0] = (float)CL;
        wo[1] = (float)CDi;
        wo[2] = (float)CD_visc;
        wo[3] = (float)e_osw;
        wo[4] = (float)ar;
        wo[5] = (float)s_ref;
        wo[6] = max_res;
        wo[7] = (float)it_used;
        if (!isfinite(wo[0]) || !isfinite(wo[1]) || !isfinite(wo[2])) {
            fl |= AERO_ST_NONFINITE;
        }
        tot += CL;
        aux += CDi;
    }

    aero_scratch_free(J, sl_j);
    aero_scratch_free(ws, sl_ws);
    aero_scratch_free(piv, sl_p);
    ctx->max_it[part] = mit;
    ctx->conv_cnt[part] = ccnt;
    ctx->tot[part] = tot;
    ctx->aux[part] = aux;
    ctx->sc[part] = sc;
    ctx->ss[part] = ss;
    ctx->pk[part] = pk;
    ctx->flags[part] = fl;
}

AERO_HIDDEN bm_status bm_aero_cpu_ll_range(
    const float *chord, const float *twist, const float *wing_cfg,
    const float *polar_alpha, const float *polar_cl, const float *polar_cd,
    float *gamma_out, float *alpha_eff_out, float *cl_sec_out,
    float *cdi_sec_out, float *wing_out, const bm_aero_ll_params *params,
    uint32_t b0, uint32_t b1, uint32_t *max_it_out, uint32_t *conv_out,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t M = params->n_stations;
    const uint32_t np = params->n_polar;
    if (np >= 2u) {
        if (!check_all_finite_neon(polar_alpha, np) ||
            !check_all_finite_neon(polar_cl, np) ||
            !check_all_finite_neon(polar_cd, np)) {
            return BM_ERR_NONFINITE;
        }
        uint32_t pfl = 0u;
        for (uint32_t i = 0u; i < np; i++) {
            if (polar_cd[i] < 0.0f) pfl |= AERO_ST_RANGE;
            if (i > 0u && !(polar_alpha[i] > polar_alpha[i - 1u])) {
                pfl |= AERO_ST_RANGE;
            }
        }
        if (pfl != 0u) {
            const size_t nb = (size_t)(b1 - b0);
            if (!check_all_finite_neon(chord + (size_t)b0 * M, nb * M) ||
                !check_all_finite_neon(twist + (size_t)b0 * M, nb * M) ||
                !check_all_finite_neon(wing_cfg + (size_t)b0 * 8u, nb * 8u)) {
                return BM_ERR_NONFINITE;
            }
            return BM_ERR_RANGE;
        }
    }

    int sl_s = -1, sl_th = -1;
    float *S_mat =
        (float *)aero_scratch_alloc((size_t)M * M * sizeof(float), &sl_s);
    float *sin_th = (float *)aero_scratch_alloc((size_t)M * sizeof(float), &sl_th);
    if (!S_mat || !sin_th) {
        aero_scratch_free(S_mat, sl_s);
        aero_scratch_free(sin_th, sl_th);
        return BM_ERR_MEMORY;
    }
    for (uint32_t k = 0u; k < M; k++) {
        double th = ((double)(k + 1u) * AERO_PI) / (double)(M + 1u);
        sin_th[k] = (float)sin(th);
        for (uint32_t n = 0u; n < M; n++) {
            S_mat[(size_t)k * M + n] = (float)sin((double)(n + 1u) * th);
        }
    }

    uint32_t parts = resolve_threads(params->threads, b1 - b0, 1u);
    ll_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.chord = chord;
    ctx.twist = twist;
    ctx.wing_cfg = wing_cfg;
    ctx.pa = polar_alpha;
    ctx.pcl = polar_cl;
    ctx.pcd = polar_cd;
    ctx.S_mat = S_mat;
    ctx.sin_th = sin_th;
    ctx.gamma_out = gamma_out;
    ctx.alpha_eff_out = alpha_eff_out;
    ctx.cl_sec_out = cl_sec_out;
    ctx.cdi_sec_out = cdi_sec_out;
    ctx.wing_out = wing_out;
    ctx.p = params;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    if (parts <= 1u) {
        ll_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(ll_worker, &ctx, parts);
    }
    aero_scratch_free(S_mat, sl_s);
    aero_scratch_free(sin_th, sl_th);

    uint32_t fl = 0u, mit = 0u, cc = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t k = 0u; k < parts; k++) {
        fl |= ctx.flags[k];
        if (ctx.max_it[k] > mit) mit = ctx.max_it[k];
        cc += ctx.conv_cnt[k];
        tot += ctx.tot[k];
        aux += ctx.aux[k];
        ssq_merge_d(&sc, &ss, ctx.sc[k], ctx.ss[k]);
        if (ctx.pk[k] > pk) pk = ctx.pk[k];
    }
    if (max_it_out) *max_it_out = mit;
    if (conv_out) *conv_out = cc;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return flags_to_status(fl);
}

bm_status bm_cpu_aero_lifting_line_f32(
    const float *chord, const float *twist, const float *wing_cfg,
    const float *polar_alpha, const float *polar_cl, const float *polar_cd,
    float *gamma_out, float *alpha_eff_out, float *cl_sec_out,
    float *cdi_sec_out, float *wing_out, const bm_aero_ll_params *params,
    bm_aero_info *info)
{
    bm_status st = bm_aero_ll_params_check(params);
    if (st != BM_OK) return st;
    if (chord == NULL || twist == NULL || wing_cfg == NULL ||
        gamma_out == NULL || wing_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->n_polar >= 2u &&
        (polar_alpha == NULL || polar_cl == NULL || polar_cd == NULL)) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, M = params->n_stations,
                   P = params->n_polar;
    const size_t sz_bm = (size_t)B * M * sizeof(float);
    aero_ptr_range ins[6] = {
        {chord, sz_bm},
        {twist, sz_bm},
        {wing_cfg, (size_t)B * 8u * 4u},
        {polar_alpha, P >= 2u ? (size_t)P * 4u : 0u},
        {polar_cl, P >= 2u ? (size_t)P * 4u : 0u},
        {polar_cd, P >= 2u ? (size_t)P * 4u : 0u},
    };
    aero_ptr_range outs[5] = {
        {gamma_out, sz_bm},
        {alpha_eff_out, alpha_eff_out ? sz_bm : 0u},
        {cl_sec_out, cl_sec_out ? sz_bm : 0u},
        {cdi_sec_out, cdi_sec_out ? sz_bm : 0u},
        {wing_out, (size_t)B * 8u * 4u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 6u)) return BM_ERR_ARG;

    uint32_t mit = 0u, cc = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_aero_cpu_ll_range(chord, twist, wing_cfg, polar_alpha, polar_cl,
                              polar_cd, gamma_out, alpha_eff_out, cl_sec_out,
                              cdi_sec_out, wing_out, params, 0u, B, &mit, &cc,
                              &tot, &aux, &sc, &ss, &pk);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iterations = mit;
        info->counts[0] = B;
        info->counts[1] = cc;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)B * M);
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 5: Rotor, Propeller & Wind-Turbine BEMT (Ning 2014 + Dekker-Brent)
// ===========================================================================

static inline void bemt_polar_eval(float alpha, float cl0, float cla, float cd0,
                                   float cd2, const float *ps, float *cl_out,
                                   float *cd_out)
{
    float cl_att = cl0 + cla * alpha;
    if (ps == NULL) {
        *cl_out = cl_att;
        float dc = cl_att - cl0;
        *cd_out = cd0 + cd2 * dc * dc;
        return;
    }
    const float a_st = ps[0], w_st = ps[1], cl_p = ps[2], cd_p = ps[3];
    float z = (fabsf(alpha) - a_st) / w_st;
    float w;
    if (z > 30.0f) w = 0.0f;
    else if (z < -30.0f) w = 1.0f;
    else w = 1.0f / (1.0f + expf(z));
    float cl = w * cl_att + (1.0f - w) * (cl_p * sinf(2.0f * alpha));
    float dc = cl - cl0;
    float sa = sinf(alpha);
    float cd = cd0 + cd2 * dc * dc + (1.0f - w) * cd_p * sa * sa;
    *cl_out = cl;
    *cd_out = cd;
}

typedef struct bemt_eval_res {
    float R, a, ap, cn, ct;
} bemt_eval_res;

static inline bemt_eval_res bemt_eval_phi(float phi, float r, float sig,
                                          float theta, float cl0, float cla,
                                          float cd0, float cd2, const float *ps,
                                          float v_inf, float omega, float r_hub,
                                          float r_tip, uint32_t nb,
                                          bm_aero_bemt_regime regime,
                                          int no_tip_loss)
{
    bemt_eval_res out;
    const float sp = sinf(phi), cp = cosf(phi);
    float F = 1.0f;
    if (!no_tip_loss) {
        float ft = (0.5f * (float)nb * (r_tip - r)) / (r * sp);
        if (ft > 50.0f) ft = 50.0f;
        float et = expf(-ft);
        if (et > 1.0f) et = 1.0f;
        float F_tip = (2.0f / AERO_PI_F) * acosf(et);
        float F_hub = 1.0f;
        if (r_hub > 0.0f) {
            float fh = (0.5f * (float)nb * (r - r_hub)) / (r_hub * sp);
            if (fh > 50.0f) fh = 50.0f;
            float eh = expf(-fh);
            if (eh > 1.0f) eh = 1.0f;
            F_hub = (2.0f / AERO_PI_F) * acosf(eh);
        }
        F = F_tip * F_hub;
        if (F < 1.0e-4f) F = 1.0e-4f;
    }

    float cl, cd;
    if (regime == BM_AERO_BEMT_TURBINE) {
        float alpha = phi - theta;
        bemt_polar_eval(alpha, cl0, cla, cd0, cd2, ps, &cl, &cd);
        float cn = cl * cp + cd * sp;
        float ct = cl * sp - cd * cp;
        float kap = (sig * cn) / (4.0f * F * sp * sp);
        float kapp = (sig * ct) / (4.0f * F * sp * cp);
        float a;
        if (kap < 0.0f) {
            a = kap / (1.0f - kap);
        } else if (kap <= (2.0f / 3.0f)) {
            a = kap / (1.0f + kap);
        } else {
            float g1 = 2.0f * F * kap - (10.0f / 9.0f - F);
            float g2 = 2.0f * F * kap - F * (4.0f / 3.0f - F);
            float g3 = 2.0f * F * kap - (25.0f / 9.0f - 2.0f * F);
            float sq = sqrtf(g2 > 0.0f ? g2 : 0.0f);
            if (fabsf(g3) < 1.0e-6f) {
                a = 1.0f - 1.0f / (2.0f * (sq > 1.0e-6f ? sq : 1.0e-6f));
            } else {
                a = (g1 - sq) / g3;
            }
            if (a > 0.999f) a = 0.999f;
        }
        float ap = kapp < 0.95f ? (kapp / (1.0f - kapp)) : 19.0f;
        if (ap < -0.95f) ap = -0.95f;
        float lr = (omega * r) / v_inf;
        out.R = sp / (1.0f - a) - cp / (lr * (1.0f + ap));
        out.a = a;
        out.ap = ap;
        out.cn = cn;
        out.ct = ct;
    } else {
        float alpha = theta - phi;
        bemt_polar_eval(alpha, cl0, cla, cd0, cd2, ps, &cl, &cd);
        float cn = cl * cp - cd * sp;
        float ct = cl * sp + cd * cp;
        float kap = (sig * cn) / (4.0f * F * sp * sp);
        float kapp = (sig * ct) / (4.0f * F * sp * cp);
        float om_R = omega * r_tip;
        out.R = (r / r_tip) * (1.0f - kap) * sp -
                (v_inf / om_R) * (1.0f + kapp) * cp;
        float ap = kapp > -0.95f ? (kapp / (1.0f + kapp)) : -19.0f;
        if (ap > 0.95f) ap = 0.95f;
        float a;
        if (v_inf > 0.0f) {
            a = kap < 0.95f ? (kap / (1.0f - kap)) : 19.0f;
            if (a < -0.95f) a = -0.95f;
        } else {
            // Hover nondimensional induced velocity v_i / (Omega * R)
            a = (r / r_tip) * (1.0f - ap) * (sp / cp);
        }
        out.a = a;
        out.ap = ap;
        out.cn = cn;
        out.ct = ct;
    }
    return out;
}

typedef struct bemt_ctx {
    const float *blade, *polar_stall, *op;
    float *phi_out, *a_out, *ap_out, *dt_out, *dq_out, *perf_out;
    const bm_aero_bemt_params *p;
    uint32_t b0, b1, parts;
    uint32_t conv_cnt[BM_SME_MAX_THREADS];
    double tot[BM_SME_MAX_THREADS];
    double aux[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
    uint32_t flags[BM_SME_MAX_THREADS];
} bemt_ctx;

static void bemt_worker(void *vctx, uint32_t part)
{
    bemt_ctx *ctx = (bemt_ctx *)vctx;
    const uint32_t total = ctx->b1 - ctx->b0;
    const uint32_t i0 = ctx->b0 + (uint32_t)(((uint64_t)total * part) / ctx->parts);
    const uint32_t i1 =
        ctx->b0 + (uint32_t)(((uint64_t)total * (part + 1u)) / ctx->parts);
    const uint32_t Nr = ctx->p->n_stations;
    const uint32_t nb = ctx->p->n_blades;
    const float r_hub = ctx->p->r_hub, r_tip = ctx->p->r_tip;
    const bm_aero_bemt_regime regime = ctx->p->regime;
    const int no_tip = (ctx->p->flags & BM_AERO_BEMT_FLAG_NO_TIP_LOSS) != 0u;
    const uint32_t max_it = ctx->p->max_iters == 0u ? 60u : ctx->p->max_iters;
    const float tol = ctx->p->tol == 0.0f ? 1.0e-6f : ctx->p->tol;
    const float *ps = ctx->polar_stall;

    uint32_t fl = 0u, ccnt = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = i0; b < i1; b++) {
        const float *opb = ctx->op + (size_t)b * 4u;
        if (!check_all_finite_neon(opb, 4u)) {
            fl |= AERO_ST_NONFINITE;
            continue;
        }
        const float v_inf = opb[0], omega = opb[1], pitch = opb[2], rho = opb[3];
        if (!(omega > 0.0f) || !(rho > 0.0f) ||
            (regime == BM_AERO_BEMT_TURBINE ? !(v_inf > 0.0f) : v_inf < 0.0f)) {
            fl |= AERO_ST_RANGE;
            continue;
        }

        float *phio = ctx->phi_out + (size_t)b * Nr;
        float *ao = ctx->a_out ? ctx->a_out + (size_t)b * Nr : NULL;
        float *apo = ctx->ap_out ? ctx->ap_out + (size_t)b * Nr : NULL;
        float *dto = ctx->dt_out ? ctx->dt_out + (size_t)b * Nr : NULL;
        float *dqo = ctx->dq_out ? ctx->dq_out + (size_t)b * Nr : NULL;

        double T_sum = 0.0, Q_sum = 0.0;
        float max_res = 0.0f;
        int all_conv = 1;

        for (uint32_t j = 0u; j < Nr; j++) {
            const float *bl = ctx->blade + (size_t)j * 8u;
            const float r = bl[0], dr = bl[1], ch = bl[2], tw = bl[3];
            const float cl0 = bl[4], cla = bl[5], cd0 = bl[6], cd2 = bl[7];
            const float sig = ((float)nb * ch) / (2.0f * AERO_PI_F * r);
            const float theta = tw + pitch;

            float xa = 1.0e-4f, xb = AERO_HALF_PI_F - 1.0e-4f;
            float fa = bemt_eval_phi(xa, r, sig, theta, cl0, cla, cd0, cd2, ps,
                                     v_inf, omega, r_hub, r_tip, nb, regime,
                                     no_tip)
                           .R;
            float fb = bemt_eval_phi(xb, r, sig, theta, cl0, cla, cd0, cd2, ps,
                                     v_inf, omega, r_hub, r_tip, nb, regime,
                                     no_tip)
                           .R;
            if ((fa < 0.0f && fb < 0.0f) || (fa > 0.0f && fb > 0.0f)) {
                // Scan sub-brackets for sign change
                const uint32_t nsub = 16u;
                float prev_x = xa, prev_f = fa;
                for (uint32_t s = 1u; s <= nsub; s++) {
                    float cur_x =
                        xa + ((xb - xa) * (float)s) / (float)nsub;
                    float cur_f =
                        bemt_eval_phi(cur_x, r, sig, theta, cl0, cla, cd0, cd2,
                                      ps, v_inf, omega, r_hub, r_tip, nb,
                                      regime, no_tip)
                            .R;
                    if ((prev_f <= 0.0f && cur_f >= 0.0f) ||
                        (prev_f >= 0.0f && cur_f <= 0.0f)) {
                        xa = prev_x;
                        fa = prev_f;
                        xb = cur_x;
                        fb = cur_f;
                        break;
                    }
                    prev_x = cur_x;
                    prev_f = cur_f;
                }
            }

            // Safeguarded Dekker-Brent root-finding on [xa, xb]
            float xc = xa, fc = fa, d = xb - xa, e = d;
            for (uint32_t it = 0u; it < max_it; it++) {
                if ((fb > 0.0f && fc > 0.0f) || (fb < 0.0f && fc < 0.0f)) {
                    xc = xa;
                    fc = fa;
                    d = xb - xa;
                    e = d;
                }
                if (fabsf(fc) < fabsf(fb)) {
                    xa = xb;
                    xb = xc;
                    xc = xa;
                    fa = fb;
                    fb = fc;
                    fc = fa;
                }
                float xm = 0.5f * (xc - xb);
                if (fabsf(fb) <= tol || fabsf(xm) <= 1.0e-7f) break;
                if (fabsf(e) >= 1.0e-7f && fabsf(fa) > fabsf(fb)) {
                    float s = fb / fa;
                    float pp, qq;
                    if (xa == xc) {
                        pp = 2.0f * xm * s;
                        qq = 1.0f - s;
                    } else {
                        float q0 = fa / fc, r0 = fb / fc;
                        pp = s * (2.0f * xm * q0 * (q0 - r0) -
                                  (xb - xa) * (r0 - 1.0f));
                        qq = (q0 - 1.0f) * (r0 - 1.0f) * (s - 1.0f);
                    }
                    if (pp > 0.0f) qq = -qq;
                    pp = fabsf(pp);
                    float m1 = 3.0f * xm * qq - fabsf(1.0e-7f * qq);
                    float m2 = fabsf(e * qq);
                    if (2.0f * pp < (m1 < m2 ? m1 : m2)) {
                        e = d;
                        d = pp / qq;
                    } else {
                        d = xm;
                        e = d;
                    }
                } else {
                    d = xm;
                    e = d;
                }
                xa = xb;
                fa = fb;
                if (fabsf(d) > 1.0e-7f) xb += d;
                else xb += (xm > 0.0f ? 1.0e-7f : -1.0e-7f);
                fb = bemt_eval_phi(xb, r, sig, theta, cl0, cla, cd0, cd2, ps,
                                   v_inf, omega, r_hub, r_tip, nb, regime,
                                   no_tip)
                         .R;
            }
            float phi = xb;
            bemt_eval_res er = bemt_eval_phi(phi, r, sig, theta, cl0, cla, cd0,
                                             cd2, ps, v_inf, omega, r_hub,
                                             r_tip, nb, regime, no_tip);
            float ar = fabsf(er.R);
            if (ar > max_res) max_res = ar;
            if (ar > tol * 10.0f) all_conv = 0;

            float W;
            if (regime == BM_AERO_BEMT_TURBINE) {
                float va = v_inf * (1.0f - er.a);
                float vt = omega * r * (1.0f + er.ap);
                W = hypotf(va, vt);
            } else {
                float vt = omega * r * (1.0f - er.ap);
                float cp_v = cosf(phi);
                W = cp_v > 1.0e-6f ? fabsf(vt) / cp_v
                                   : hypotf(v_inf * (1.0f + er.a), vt);
            }
            float q_dyn = 0.5f * rho * W * W * (float)nb * ch * dr;
            float dT = q_dyn * er.cn;
            float dQ = q_dyn * er.ct * r;
            phio[j] = phi;
            if (ao) ao[j] = er.a;
            if (apo) apo[j] = er.ap;
            if (dto) dto[j] = dT;
            if (dqo) dqo[j] = dQ;
            T_sum += (double)dT;
            Q_sum += (double)dQ;
            ssq_add_d(&sc, &ss, (double)phi);
            if ((double)phi > pk) pk = (double)phi;
            if (!isfinite(phi) || !isfinite(dT) || !isfinite(dQ)) {
                fl |= AERO_ST_NONFINITE;
            }
        }

        const double P_val = (double)omega * Q_sum;
        double CT, CQ, CP, eff;
        if (regime == BM_AERO_BEMT_TURBINE) {
            const double area_d = AERO_PI * (double)r_tip * (double)r_tip;
            const double qA = 0.5 * (double)rho * (double)v_inf * (double)v_inf * area_d;
            CT = T_sum / qA;
            CQ = Q_sum / (qA * (double)r_tip);
            CP = P_val / (qA * (double)v_inf);
            eff = CP;
        } else {
            const double n_rev = (double)omega / (2.0 * AERO_PI);
            const double D = 2.0 * (double)r_tip;
            const double D4 = D * D * D * D;
            const double rn2 = (double)rho * n_rev * n_rev;
            CT = T_sum / (rn2 * D4);
            CQ = Q_sum / (rn2 * D4 * D);
            CP = P_val / (rn2 * n_rev * D4 * D);
            if (v_inf > 0.0f) {
                eff = fabs(P_val) > 1.0e-12 ? (T_sum * (double)v_inf) / P_val : 0.0;
            } else {
                double a_ann = AERO_PI * ((double)r_tip * (double)r_tip -
                                          (double)r_hub * (double)r_hub);
                double p_id =
                    T_sum > 0.0
                        ? pow(T_sum, 1.5) / sqrt(2.0 * (double)rho * a_ann)
                        : 0.0;
                eff = P_val > 1.0e-12 ? p_id / P_val : 0.0;
            }
        }
        float *po = ctx->perf_out + (size_t)b * 8u;
        po[0] = (float)T_sum;
        po[1] = (float)Q_sum;
        po[2] = (float)P_val;
        po[3] = (float)CT;
        po[4] = (float)CQ;
        po[5] = (float)CP;
        po[6] = (float)eff;
        po[7] = max_res;
        tot += T_sum;
        aux += P_val;
        if (all_conv) ccnt++;
    }

    ctx->conv_cnt[part] = ccnt;
    ctx->tot[part] = tot;
    ctx->aux[part] = aux;
    ctx->sc[part] = sc;
    ctx->ss[part] = ss;
    ctx->pk[part] = pk;
    ctx->flags[part] = fl;
}

AERO_HIDDEN bm_status bm_aero_cpu_bemt_validate_blade(
    const float *blade, const float *polar_stall,
    const bm_aero_bemt_params *params)
{
    uint32_t fl = 0u;
    const uint32_t Nr = params->n_stations;
    if (!check_all_finite_neon(blade, (size_t)Nr * 8u)) fl |= AERO_ST_NONFINITE;
    if (polar_stall != NULL && !check_all_finite_neon(polar_stall, 4u)) {
        fl |= AERO_ST_NONFINITE;
    }
    if ((fl & AERO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    for (uint32_t j = 0u; j < Nr; j++) {
        const float *bl = blade + (size_t)j * 8u;
        if (!(bl[0] > params->r_hub) || !(bl[0] < params->r_tip) ||
            !(bl[1] > 0.0f) || !(bl[2] > 0.0f) || !(bl[5] > 0.0f) ||
            bl[6] < 0.0f || bl[7] < 0.0f) {
            fl |= AERO_ST_RANGE;
        }
    }
    if (polar_stall != NULL) {
        if (!(polar_stall[0] > 0.0f) || !(polar_stall[1] > 0.0f) ||
            polar_stall[2] < 0.0f || polar_stall[3] < 0.0f) {
            fl |= AERO_ST_RANGE;
        }
    }
    return flags_to_status(fl);
}

AERO_HIDDEN bm_status bm_aero_cpu_bemt_range(
    const float *blade, const float *polar_stall, const float *op,
    float *phi_out, float *a_out, float *ap_out, float *dt_out, float *dq_out,
    float *perf_out, const bm_aero_bemt_params *params, uint32_t b0,
    uint32_t b1, uint32_t *conv_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out)
{
    if (b0 >= b1) return BM_OK;
    bm_status bst = bm_aero_cpu_bemt_validate_blade(blade, polar_stall, params);
    if (bst != BM_OK) {
        if (bst == BM_ERR_RANGE &&
            !check_all_finite_neon(op + (size_t)b0 * 4u,
                                   (size_t)(b1 - b0) * 4u)) {
            return BM_ERR_NONFINITE;
        }
        return bst;
    }

    uint32_t parts = resolve_threads(params->threads, b1 - b0, 1u);
    bemt_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.blade = blade;
    ctx.polar_stall = polar_stall;
    ctx.op = op;
    ctx.phi_out = phi_out;
    ctx.a_out = a_out;
    ctx.ap_out = ap_out;
    ctx.dt_out = dt_out;
    ctx.dq_out = dq_out;
    ctx.perf_out = perf_out;
    ctx.p = params;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    if (parts <= 1u) {
        bemt_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(bemt_worker, &ctx, parts);
    }
    uint32_t fl = 0u, cc = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t k = 0u; k < parts; k++) {
        fl |= ctx.flags[k];
        cc += ctx.conv_cnt[k];
        tot += ctx.tot[k];
        aux += ctx.aux[k];
        ssq_merge_d(&sc, &ss, ctx.sc[k], ctx.ss[k]);
        if (ctx.pk[k] > pk) pk = ctx.pk[k];
    }
    if (conv_out) *conv_out = cc;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return flags_to_status(fl);
}

bm_status bm_cpu_aero_bemt_f32(const float *blade, const float *polar_stall,
                               const float *op, float *phi_out, float *a_out,
                               float *ap_out, float *dt_out, float *dq_out,
                               float *perf_out,
                               const bm_aero_bemt_params *params,
                               bm_aero_info *info)
{
    bm_status st = bm_aero_bemt_params_check(params);
    if (st != BM_OK) return st;
    if (blade == NULL || op == NULL || phi_out == NULL || perf_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, Nr = params->n_stations;
    const size_t sz_bn = (size_t)B * Nr * sizeof(float);
    aero_ptr_range ins[3] = {
        {blade, (size_t)Nr * 8u * 4u},
        {polar_stall, polar_stall ? 16u : 0u},
        {op, (size_t)B * 4u * 4u},
    };
    aero_ptr_range outs[6] = {
        {phi_out, sz_bn},
        {a_out, a_out ? sz_bn : 0u},
        {ap_out, ap_out ? sz_bn : 0u},
        {dt_out, dt_out ? sz_bn : 0u},
        {dq_out, dq_out ? sz_bn : 0u},
        {perf_out, (size_t)B * 8u * 4u},
    };
    if (check_cpu_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

    uint32_t cc = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_aero_cpu_bemt_range(blade, polar_stall, op, phi_out, a_out, ap_out,
                                dt_out, dq_out, perf_out, params, 0u, B, &cc,
                                &tot, &aux, &sc, &ss, &pk);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->counts[0] = B;
        info->counts[1] = cc;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)B * Nr);
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 6: Unsteady Theodorsen & p-k Aeroelastic Flutter Solver
// ===========================================================================

typedef struct flutter_ctx {
    const float *M, *C, *K, *Q0, *Q1, *Q2, *Qc, *Qc1, *flight;
    float *omega_out, *damp_out, *k_out, *ck_out;
    const bm_aero_flutter_params *p;
    uint32_t b0, b1, parts;
    uint32_t max_it[BM_SME_MAX_THREADS];
    uint32_t unst_cnt[BM_SME_MAX_THREADS];
    double tot[BM_SME_MAX_THREADS];
    double aux[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
    uint32_t flags[BM_SME_MAX_THREADS];
} flutter_ctx;

static void flutter_worker(void *vctx, uint32_t part)
{
    flutter_ctx *ctx = (flutter_ctx *)vctx;
    const uint32_t total = ctx->b1 - ctx->b0;
    const uint32_t i0 = ctx->b0 + (uint32_t)(((uint64_t)total * part) / ctx->parts);
    const uint32_t i1 =
        ctx->b0 + (uint32_t)(((uint64_t)total * (part + 1u)) / ctx->parts);
    const uint32_t Nm = ctx->p->n_modes;
    const uint32_t N2 = Nm * 2u;
    const uint32_t NN = Nm * Nm;
    const int shared_mats =
        (ctx->p->flags & BM_AERO_FLUTTER_FLAG_SHARED_MATS) != 0u;
    const uint32_t max_it = ctx->p->max_iters == 0u ? 20u : ctx->p->max_iters;
    const float tol = ctx->p->tol == 0.0f ? 1.0e-5f : ctx->p->tol;

    float Meff[32 * 32], Mlu[32 * 32], Keff[32 * 32], Ceff[32 * 32],
        Ce_cur[32 * 32];
    float Ass[64 * 64], col_b[32], col_x[32];
    float wr[64], wi[64];
    float Dr[32 * 32], Di[32 * 32], rhs_r[32], rhs_i[32], qr[32], qi[32],
        wr_v[32], wi_v[32];
    uint32_t piv[32];

    uint32_t fl = 0u, mit = 0u, ucnt = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = i0; b < i1; b++) {
        const size_t moff = shared_mats ? 0u : (size_t)b * NN;
        const float *Mb = ctx->M + moff;
        const float *Kb = ctx->K + moff;
        const float *Cb = ctx->C ? ctx->C + moff : NULL;
        const float *Q0b = ctx->Q0 ? ctx->Q0 + moff : NULL;
        const float *Q1b = ctx->Q1 ? ctx->Q1 + moff : NULL;
        const float *Q2b = ctx->Q2 ? ctx->Q2 + moff : NULL;
        const float *Qcb = ctx->Qc ? ctx->Qc + moff : NULL;
        const float *Qc1b = ctx->Qc1 ? ctx->Qc1 + moff : NULL;
        const float *flb = ctx->flight + (size_t)b * 4u;

        if (!check_all_finite_neon(flb, 4u) || !check_all_finite_neon(Mb, NN) ||
            !check_all_finite_neon(Kb, NN) ||
            (Cb && !check_all_finite_neon(Cb, NN)) ||
            (Q0b && !check_all_finite_neon(Q0b, NN)) ||
            (Q1b && !check_all_finite_neon(Q1b, NN)) ||
            (Q2b && !check_all_finite_neon(Q2b, NN)) ||
            (Qcb && !check_all_finite_neon(Qcb, NN)) ||
            (Qc1b && !check_all_finite_neon(Qc1b, NN))) {
            fl |= AERO_ST_NONFINITE;
            continue;
        }
        const float U = flb[0], rho = flb[1], b_semi = flb[2];
        if (!(U > 0.0f) || rho < 0.0f || !(b_semi > 0.0f)) {
            fl |= AERO_ST_RANGE;
            continue;
        }

        const float half_rho_b2 = 0.5f * rho * b_semi * b_semi;
        for (uint32_t i = 0u; i < NN; i++) {
            float q2 = Q2b ? Q2b[i] : 0.0f;
            Meff[i] = Mb[i] - half_rho_b2 * q2;
            Mlu[i] = Meff[i];
        }
        int lrc = dense_lu_factor_f32(Mlu, piv, Nm);
        if (lrc == -2) {
            fl |= AERO_ST_NONFINITE;
            continue;
        }
        if (lrc != 0) {
            fl |= AERO_ST_RANGE;
            continue;
        }

        // Compute trace(Meff^-1 * K) for reference vacuum frequency
        float tr_mk = 0.0f;
        for (uint32_t j = 0u; j < Nm; j++) {
            for (uint32_t i = 0u; i < Nm; i++) col_b[i] = Kb[i * Nm + j];
            dense_lu_solve_vec_f32(Mlu, piv, col_b, col_x, Nm);
            tr_mk += col_x[j];
        }
        float w_ref = sqrtf(tr_mk > 1.0e-6f * (float)Nm
                                ? (tr_mk / (float)Nm)
                                : 1.0e-6f);
        float k0 = (w_ref * b_semi) / U;
        float F0 = 1.0f, G0 = 0.0f;
        if (rho > 0.0f) aero_theodorsen_eval(k0, &F0, &G0);

        const float qdyn = 0.5f * rho * U * U;
        const float half_rho_Ub = 0.5f * rho * U * b_semi;
        const float g0_over_k = (rho > 0.0f && k0 > 1.0e-6f) ? (G0 / k0) : 0.0f;
        for (uint32_t i = 0u; i < NN; i++) {
            float q0v = Q0b ? Q0b[i] : 0.0f;
            float q1v = Q1b ? Q1b[i] : 0.0f;
            float qcv = Qcb ? Qcb[i] : 0.0f;
            float qc1v = Qc1b ? Qc1b[i] : 0.0f;
            float cv = Cb ? Cb[i] : 0.0f;
            Keff[i] = Kb[i] - qdyn * (q0v + F0 * qcv - k0 * G0 * qc1v);
            Ceff[i] = cv - half_rho_Ub * (q1v + F0 * qc1v + g0_over_k * qcv);
        }

        // Build w_ref-scaled 2Nm x 2Nm real state-space matrix Ass
        const float inv_w = 1.0f / w_ref;
        const float inv_w2 = inv_w * inv_w;
        memset(Ass, 0, (size_t)N2 * N2 * sizeof(float));
        for (uint32_t i = 0u; i < Nm; i++) Ass[i * N2 + (Nm + i)] = 1.0f;
        for (uint32_t j = 0u; j < Nm; j++) {
            for (uint32_t i = 0u; i < Nm; i++) {
                col_b[i] = -Keff[i * Nm + j] * inv_w2;
            }
            dense_lu_solve_vec_f32(Mlu, piv, col_b, col_x, Nm);
            for (uint32_t i = 0u; i < Nm; i++) Ass[(Nm + i) * N2 + j] = col_x[i];

            for (uint32_t i = 0u; i < Nm; i++) {
                col_b[i] = -Ceff[i * Nm + j] * inv_w;
            }
            dense_lu_solve_vec_f32(Mlu, piv, col_b, col_x, Nm);
            for (uint32_t i = 0u; i < Nm; i++) {
                Ass[(Nm + i) * N2 + (Nm + j)] = col_x[i];
            }
        }

        int qrc = real_eigvals_qr(Ass, N2, wr, wi);
        if (qrc == -2) {
            fl |= AERO_ST_NONFINITE;
            continue;
        }
        if (qrc != 0) {
            fl |= AERO_ST_RANGE;
            continue;
        }

        // Rescale eigenvalues by w_ref and collect Nm upper-half-plane roots
        float mr[32], mi[32];
        uint32_t mcnt = 0u;
        float real_buf[64];
        uint32_t rcnt = 0u;
        int e_bad = 0;
        for (uint32_t i = 0u; i < N2; i++) {
            float er = wr[i] * w_ref;
            float ei = wi[i] * w_ref;
            if (!isfinite(er) || !isfinite(ei)) {
                e_bad = 1;
                break;
            }
            if (ei > 1.0e-7f * w_ref) {
                if (mcnt < Nm) {
                    mr[mcnt] = er;
                    mi[mcnt] = ei;
                    mcnt++;
                }
            } else if (ei >= -1.0e-7f * w_ref) {
                real_buf[rcnt++] = er;
            }
        }
        if (e_bad) {
            fl |= AERO_ST_NONFINITE;
            continue;
        }
        // Sort real roots descending and take pairs if static divergence occurred
        for (uint32_t i = 0u; i < rcnt; i++) {
            for (uint32_t j = i + 1u; j < rcnt; j++) {
                if (real_buf[j] > real_buf[i]) {
                    float t = real_buf[i];
                    real_buf[i] = real_buf[j];
                    real_buf[j] = t;
                }
            }
        }
        for (uint32_t i = 0u; i < rcnt && mcnt < Nm; i += 2u) {
            mr[mcnt] = real_buf[i];
            mi[mcnt] = 0.0f;
            mcnt++;
        }
        while (mcnt < Nm) {
            mr[mcnt] = 0.0f;
            mi[mcnt] = 0.0f;
            mcnt++;
        }
        // Sort Nm modes by ascending omega (mi), tie-break by real part
        for (uint32_t i = 0u; i < Nm; i++) {
            for (uint32_t j = i + 1u; j < Nm; j++) {
                if (mi[j] < mi[i] ||
                    (mi[j] == mi[i] && mr[j] < mr[i])) {
                    float tr = mr[i], ti = mi[i];
                    mr[i] = mr[j];
                    mi[i] = mi[j];
                    mr[j] = tr;
                    mi[j] = ti;
                }
            }
        }

        // Stage 2: Per-mode Hassig p-k fixed-point complex Rayleigh-Newton polish
        const float w_floor = 1.0e-3f * w_ref;
        float *omo = ctx->omega_out + (size_t)b * Nm;
        float *dmo = ctx->damp_out + (size_t)b * Nm;
        float *ko = ctx->k_out ? ctx->k_out + (size_t)b * Nm : NULL;
        float *cko = ctx->ck_out ? ctx->ck_out + (size_t)b * Nm * 2u : NULL;

        int has_unst = 0;
        for (uint32_t m = 0u; m < Nm; m++) {
            float lr = mr[m], li = mi[m];
            float km = (li * b_semi) / U;
            float Fk = 1.0f, Gk = 0.0f;
            if (rho > 0.0f && li > w_floor) {
                // Seed eigenvector via 2 inverse-iteration steps at (lr, li, k0)
                float snrm = 0.0f;
                for (uint32_t j = 0u; j < Nm; j++) {
                    qr[j] = cosf((float)((m + 1u) * (j + 1u)) * 1.137f);
                    qi[j] = sinf((float)((m + 1u) * (j + 2u)) * 0.713f);
                    snrm += qr[j] * qr[j] + qi[j] * qi[j];
                }
                snrm = sqrtf(snrm);
                for (uint32_t j = 0u; j < Nm; j++) {
                    qr[j] /= snrm;
                    qi[j] /= snrm;
                }
                float l2r = lr * lr - li * li;
                float l2i = 2.0f * lr * li;
                for (uint32_t iv = 0u; iv < 2u; iv++) {
                    for (uint32_t i = 0u; i < NN; i++) {
                        Dr[i] = l2r * Meff[i] + lr * Ceff[i] + Keff[i];
                        Di[i] = l2i * Meff[i] + li * Ceff[i];
                    }
                    // Tiny shift to avoid exact zero pivot on converged root
                    float eps_sh = 1.0e-5f * (w_ref * w_ref + 1.0f);
                    for (uint32_t i = 0u; i < Nm; i++) Dr[i * Nm + i] += eps_sh;
                    for (uint32_t i = 0u; i < Nm; i++) {
                        rhs_r[i] = qr[i];
                        rhs_i[i] = qi[i];
                    }
                    if (dense_clu_solve_f32(Dr, Di, rhs_r, rhs_i, wr_v, wi_v, Nm) != 0) {
                        break;
                    }
                    float wn = 0.0f;
                    for (uint32_t j = 0u; j < Nm; j++) {
                        wn += wr_v[j] * wr_v[j] + wi_v[j] * wi_v[j];
                    }
                    wn = sqrtf(wn);
                    if (!(wn > 0.0f) || !isfinite(wn)) break;
                    for (uint32_t j = 0u; j < Nm; j++) {
                        qr[j] = wr_v[j] / wn;
                        qi[j] = wi_v[j] / wn;
                    }
                }

                // Rayleigh-Newton fixed-point matching k = li * b / U
                float best_lr = lr, best_li = li;
                for (uint32_t it = 0u; it < max_it; it++) {
                    km = (li * b_semi) / U;
                    if (km < 1.0e-6f) km = 1.0e-6f;
                    aero_theodorsen_eval(km, &Fk, &Gk);
                    const float gk_over_k = Gk / km;
                    l2r = lr * lr - li * li;
                    l2i = 2.0f * lr * li;
                    for (uint32_t i = 0u; i < NN; i++) {
                        float q0v = Q0b ? Q0b[i] : 0.0f;
                        float q1v = Q1b ? Q1b[i] : 0.0f;
                        float qcv = Qcb ? Qcb[i] : 0.0f;
                        float qc1v = Qc1b ? Qc1b[i] : 0.0f;
                        float cv = Cb ? Cb[i] : 0.0f;
                        float ke = Kb[i] - qdyn * (q0v + Fk * qcv - km * Gk * qc1v);
                        float ce =
                            cv - half_rho_Ub * (q1v + Fk * qc1v + gk_over_k * qcv);
                        Dr[i] = l2r * Meff[i] + lr * ce + ke;
                        Di[i] = l2i * Meff[i] + li * ce;
                        // Store ce in Ce_cur for D' = 2*lam*Meff + Ce_cur
                        Ce_cur[i] = ce;
                    }
                    // Compute rhs = D' * q = (2*lam*Meff + Ce_cur) * q
                    for (uint32_t i = 0u; i < Nm; i++) {
                        float sr = 0.0f, si = 0.0f;
                        for (uint32_t j = 0u; j < Nm; j++) {
                            float dpr = 2.0f * lr * Meff[i * Nm + j] + Ce_cur[i * Nm + j];
                            float dpi = 2.0f * li * Meff[i * Nm + j];
                            sr += dpr * qr[j] - dpi * qi[j];
                            si += dpr * qi[j] + dpi * qr[j];
                        }
                        rhs_r[i] = sr;
                        rhs_i[i] = si;
                    }
                    if (dense_clu_solve_f32(Dr, Di, rhs_r, rhs_i, wr_v, wi_v, Nm) != 0) {
                        break;
                    }
                    // q^H * w
                    float hr = 0.0f, hi = 0.0f;
                    for (uint32_t j = 0u; j < Nm; j++) {
                        hr += qr[j] * wr_v[j] + qi[j] * wi_v[j];
                        hi += qr[j] * wi_v[j] - qi[j] * wr_v[j];
                    }
                    float hm = fabsf(hr) > fabsf(hi) ? fabsf(hr) : fabsf(hi);
                    if (!(hm > 1.0e-20f) || !isfinite(hm)) break;
                    float shr = hr / hm, shi = hi / hm;
                    float den = (shr * shr + shi * shi) * hm;
                    // dl = -1 / (q^H * w)
                    float dlr = -shr / den;
                    float dli = shi / den;
                    float lmag = hypotf(lr, li) + 1.0e-6f;
                    float dmag = hypotf(dlr, dli);
                    if (dmag > 0.35f * lmag) {
                        float sc_d = (0.35f * lmag) / dmag;
                        dlr *= sc_d;
                        dli *= sc_d;
                    }
                    float nlr = lr + dlr;
                    float nli = li + dli;
                    if (!isfinite(nlr) || !isfinite(nli) || nli < w_floor) {
                        break;
                    }
                    lr = nlr;
                    li = nli;
                    best_lr = lr;
                    best_li = li;
                    float wn = 0.0f;
                    for (uint32_t j = 0u; j < Nm; j++) {
                        wn += wr_v[j] * wr_v[j] + wi_v[j] * wi_v[j];
                    }
                    wn = sqrtf(wn);
                    if (wn > 0.0f && isfinite(wn)) {
                        for (uint32_t j = 0u; j < Nm; j++) {
                            qr[j] = wr_v[j] / wn;
                            qi[j] = wi_v[j] / wn;
                        }
                    }
                    if (it + 1u > mit) mit = it + 1u;
                    float kn = (li * b_semi) / U;
                    if (dmag <= tol * (1.0f + lmag) &&
                        fabsf(kn - km) <= tol * (1.0f + km)) {
                        break;
                    }
                }
                lr = best_lr;
                li = best_li;
            }
            km = (li * b_semi) / U;
            aero_theodorsen_eval(km, &Fk, &Gk);
            float gm = (2.0f * lr) / (li > w_floor ? li : w_floor);
            omo[m] = li;
            dmo[m] = gm;
            if (!isfinite(li) || !isfinite(gm)) fl |= AERO_ST_NONFINITE;
            if (ko) ko[m] = km;
            if (cko) {
                cko[m * 2u + 0u] = Fk;
                cko[m * 2u + 1u] = Gk;
            }
            if (gm > 0.0f) has_unst = 1;
            ssq_add_d(&sc, &ss, (double)li);
            if ((double)li > pk) pk = (double)li;
            tot += (double)li;
            aux += (double)gm;
        }
        if (has_unst) ucnt++;
    }

    ctx->max_it[part] = mit;
    ctx->unst_cnt[part] = ucnt;
    ctx->tot[part] = tot;
    ctx->aux[part] = aux;
    ctx->sc[part] = sc;
    ctx->ss[part] = ss;
    ctx->pk[part] = pk;
    ctx->flags[part] = fl;
}

AERO_HIDDEN void bm_aero_cpu_flutter_fill_summary(
    const float *flight, const float *omega_out, const float *damp_out,
    float *flutter_out, uint32_t B, uint32_t Nm, uint32_t n_speeds)
{
    if (flutter_out == NULL) return;
    const uint32_t ns = n_speeds == 0u ? 1u : n_speeds;
    const uint32_t n_sweeps = B / ns;
    if (ns == 1u) {
        for (uint32_t b = 0u; b < B; b++) {
            const float *om = omega_out + (size_t)b * Nm;
            const float *dm = damp_out + (size_t)b * Nm;
            float gmax = dm[0];
            uint32_t cm = 0u;
            for (uint32_t m = 1u; m < Nm; m++) {
                if (dm[m] > gmax) {
                    gmax = dm[m];
                    cm = m;
                }
            }
            const float U = flight[b * 4u + 0u], b_s = flight[b * 4u + 2u];
            float *fo = flutter_out + (size_t)b * 4u;
            fo[0] = gmax;
            fo[1] = om[cm];
            fo[2] = (om[cm] * b_s) / U;
            fo[3] = (float)cm;
        }
        return;
    }
    for (uint32_t s = 0u; s < n_sweeps; s++) {
        float uf = -1.0f, omf = 0.0f, kf = 0.0f, cmf = -1.0f;
        const uint32_t b_base = s * ns;
        for (uint32_t i = 1u; i < ns && uf < 0.0f; i++) {
            const uint32_t b0 = b_base + i - 1u;
            const uint32_t b1 = b_base + i;
            const float u0 = flight[b0 * 4u + 0u], u1 = flight[b1 * 4u + 0u];
            const float bs = flight[b1 * 4u + 2u];
            for (uint32_t m = 0u; m < Nm; m++) {
                float g0 = damp_out[(size_t)b0 * Nm + m];
                float g1 = damp_out[(size_t)b1 * Nm + m];
                if (g0 < 0.0f && g1 >= 0.0f && (g1 - g0) > 1.0e-12f) {
                    float t = (-g0) / (g1 - g0);
                    float cand_u = u0 + t * (u1 - u0);
                    if (uf < 0.0f || cand_u < uf) {
                        uf = cand_u;
                        float o0 = omega_out[(size_t)b0 * Nm + m];
                        float o1 = omega_out[(size_t)b1 * Nm + m];
                        omf = o0 + t * (o1 - o0);
                        kf = (omf * bs) / uf;
                        cmf = (float)m;
                    }
                }
            }
        }
        float *fo = flutter_out + (size_t)s * 4u;
        fo[0] = uf;
        fo[1] = omf;
        fo[2] = kf;
        fo[3] = cmf;
    }
}

AERO_HIDDEN bm_status bm_aero_cpu_flutter_range(
    const float *M, const float *C, const float *K, const float *Q0,
    const float *Q1, const float *Q2, const float *Qc, const float *Qc1,
    const float *flight, float *omega_out, float *damp_out, float *k_out,
    float *ck_out, const bm_aero_flutter_params *params, uint32_t b0,
    uint32_t b1, uint32_t *max_it_out, uint32_t *unst_out, double *tot_out,
    double *aux_out, double *sc_out, double *ss_out, double *pk_out)
{
    if (b0 >= b1) return BM_OK;
    uint32_t parts = resolve_threads(params->threads, b1 - b0, 1u);
    flutter_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.M = M;
    ctx.C = C;
    ctx.K = K;
    ctx.Q0 = Q0;
    ctx.Q1 = Q1;
    ctx.Q2 = Q2;
    ctx.Qc = Qc;
    ctx.Qc1 = Qc1;
    ctx.flight = flight;
    ctx.omega_out = omega_out;
    ctx.damp_out = damp_out;
    ctx.k_out = k_out;
    ctx.ck_out = ck_out;
    ctx.p = params;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    if (parts <= 1u) {
        flutter_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(flutter_worker, &ctx, parts);
    }
    uint32_t fl = 0u, mit = 0u, uc = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t k = 0u; k < parts; k++) {
        fl |= ctx.flags[k];
        if (ctx.max_it[k] > mit) mit = ctx.max_it[k];
        uc += ctx.unst_cnt[k];
        tot += ctx.tot[k];
        aux += ctx.aux[k];
        ssq_merge_d(&sc, &ss, ctx.sc[k], ctx.ss[k]);
        if (ctx.pk[k] > pk) pk = ctx.pk[k];
    }
    if (max_it_out) *max_it_out = mit;
    if (unst_out) *unst_out = uc;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return flags_to_status(fl);
}

bm_status bm_cpu_aero_flutter_pk_f32(
    const float *M, const float *C, const float *K, const float *Q0,
    const float *Q1, const float *Q2, const float *Qc, const float *Qc1,
    const float *flight, float *omega_out, float *damp_out, float *k_out,
    float *ck_out, float *flutter_out, const bm_aero_flutter_params *params,
    bm_aero_info *info)
{
    bm_status st = bm_aero_flutter_params_check(params);
    if (st != BM_OK) return st;
    if (M == NULL || K == NULL || flight == NULL || omega_out == NULL ||
        damp_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, Nm = params->n_modes;
    const uint32_t ns = params->n_speeds == 0u ? 1u : params->n_speeds;
    const uint32_t mat_b =
        (params->flags & BM_AERO_FLUTTER_FLAG_SHARED_MATS) ? 1u : B;
    const size_t sz_m = (size_t)mat_b * Nm * Nm * sizeof(float);
    const size_t sz_bn = (size_t)B * Nm * sizeof(float);
    aero_ptr_range ins[9] = {
        {M, sz_m},
        {C, C ? sz_m : 0u},
        {K, sz_m},
        {Q0, Q0 ? sz_m : 0u},
        {Q1, Q1 ? sz_m : 0u},
        {Q2, Q2 ? sz_m : 0u},
        {Qc, Qc ? sz_m : 0u},
        {Qc1, Qc1 ? sz_m : 0u},
        {flight, (size_t)B * 4u * 4u},
    };
    aero_ptr_range outs[5] = {
        {omega_out, sz_bn},
        {damp_out, sz_bn},
        {k_out, k_out ? sz_bn : 0u},
        {ck_out, ck_out ? sz_bn * 2u : 0u},
        {flutter_out, flutter_out ? (size_t)(B / ns) * 4u * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 9u)) return BM_ERR_ARG;

    uint32_t mit = 0u, uc = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_aero_cpu_flutter_range(M, C, K, Q0, Q1, Q2, Qc, Qc1, flight,
                                   omega_out, damp_out, k_out, ck_out, params,
                                   0u, B, &mit, &uc, &tot, &aux, &sc, &ss, &pk);
    if (st == BM_OK) {
        bm_aero_cpu_flutter_fill_summary(flight, omega_out, damp_out,
                                         flutter_out, B, Nm, ns);
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = B;
            info->iterations = mit;
            info->counts[0] = B;
            info->counts[1] = uc;
            info->total_value = tot;
            info->aux_value = aux;
            info->output_rms = ssq_rms_d(sc, ss, (size_t)B * Nm);
            info->output_peak = pk;
        }
    }
    return st;
}
