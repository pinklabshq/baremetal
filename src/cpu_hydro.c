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

#include <baremetal/hydro.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Hydrology & Open-Channel
// Hydraulics engine. Emits zero SVE instructions outside streaming mode and
// makes zero Apple compute framework calls.

#define HYD_HIDDEN __attribute__((visibility("hidden")))
#define HYD_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define HYD_ST_NONFINITE 1u
#define HYD_ST_RANGE 2u
#define HYD_ST_MEMORY 4u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_hyd_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_hyd_pcores = 1u;

static void detect_hyd_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_HYDRO_MAX_THREADS) cores = BM_HYDRO_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_hyd_pcores = cores;
}

HYD_HIDDEN uint32_t bm_hydro_pcores(void)
{
    pthread_once(&g_hyd_pcores_once, detect_hyd_pcores);
    return g_hyd_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_hydro_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define HYD_TLS_SLOTS 16u

typedef struct hyd_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} hyd_tls_slot;

typedef struct hyd_tls_pool {
    hyd_tls_slot slots[HYD_TLS_SLOTS];
} hyd_tls_pool;

static pthread_once_t g_hyd_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_hyd_tls_key;

static void hyd_tls_destroy(void *p)
{
    hyd_tls_pool *tp = (hyd_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < HYD_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void hyd_tls_key_init(void)
{
    pthread_key_create(&g_hyd_tls_key, hyd_tls_destroy);
}

static void *hyd_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_hyd_tls_once, hyd_tls_key_init);
        hyd_tls_pool *tp = (hyd_tls_pool *)pthread_getspecific(g_hyd_tls_key);
        if (tp == NULL) {
            tp = (hyd_tls_pool *)calloc(1u, sizeof(hyd_tls_pool));
            if (tp != NULL) pthread_setspecific(g_hyd_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < HYD_TLS_SLOTS; i++) {
                if (!tp->slots[i].in_use) {
                    if (tp->slots[i].cap < bytes) {
                        void *np = NULL;
                        size_t alc = (bytes + 63u) & ~(size_t)63u;
                        if (posix_memalign(&np, 64u, alc) != 0) return NULL;
                        free(tp->slots[i].ptr);
                        tp->slots[i].ptr = np;
                        tp->slots[i].cap = alc;
                    }
                    tp->slots[i].in_use = 1;
                    *slot_out = (int)i;
                    return tp->slots[i].ptr;
                }
            }
        }
    }
    void *np = NULL;
    size_t alc = (bytes + 63u) & ~(size_t)63u;
    if (posix_memalign(&np, 64u, alc) != 0) return NULL;
    return np;
}

static void hyd_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && slot < (int)HYD_TLS_SLOTS) {
        hyd_tls_pool *tp = (hyd_tls_pool *)pthread_getspecific(g_hyd_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer Overlap, Overflow-Safe Math, SSQ & NEON Helpers
// ---------------------------------------------------------------------------

typedef struct hyd_ptr_range {
    const void *ptr;
    size_t len;
} hyd_ptr_range;

static inline int ptr_ranges_overlap(hyd_ptr_range a, hyd_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t pa = (uintptr_t)a.ptr, pb = (uintptr_t)b.ptr;
    if (pa < pb) return (pb - pa) < a.len;
    return (pa - pb) < b.len;
}

static int check_ptr_overlaps(const hyd_ptr_range *outs, size_t n_outs,
                              const hyd_ptr_range *ins, size_t n_ins)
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

static inline int f32_pos_derived_ok(float x)
{
    return isfinite(x) && (x >= FLT_MIN) && isfinite(1.0f / x);
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & HYD_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & HYD_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & HYD_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline void ssq_add(double *sc, double *ss, double v)
{
    double av = fabs(v);
    if (av == 0.0) return;
    if (*sc == 0.0) {
        *sc = av;
        *ss = 1.0;
    } else if (av <= *sc) {
        double r = av / *sc;
        *ss += r * r;
    } else {
        double r = *sc / av;
        *ss = 1.0 + (*ss) * (r * r);
        *sc = av;
    }
}

static inline void ssq_merge(double *sc, double *ss, double b_sc, double b_ss)
{
    if (b_sc == 0.0) return;
    if (*sc == 0.0) {
        *sc = b_sc;
        *ss = b_ss;
    } else if (b_sc <= *sc) {
        double r = b_sc / *sc;
        *ss += b_ss * (r * r);
    } else {
        double r = *sc / b_sc;
        *ss = b_ss + (*ss) * (r * r);
        *sc = b_sc;
    }
}

static inline double ssq_rms(double sc, double ss, size_t n)
{
    if (n == 0u || sc == 0.0 || !isfinite(sc) || !isfinite(ss)) return 0.0;
    return sc * sqrt(ss / (double)n);
}

// Fast overflow-safe cbrtf for positive finite float32 (exact Newton step
// using v / (y * y), never y * y * y).
static inline float hyd_cbrt_pos_f32(float v)
{
    if (v <= 0.0f) return 0.0f;
    return cbrtf(v);
}

// Min-scaled harmonic mean of two positive floats (never overflows on wide
// contrasts across [FLT_MIN, FLT_MAX]).
static inline float hyd_harm2(float a, float b)
{
    float mn = a < b ? a : b;
    if (mn <= 0.0f) return 0.0f;
    float denom = (mn / a) + (mn / b);
    return (2.0f * mn) / denom;
}

static inline float hyd_minmod(float a, float b)
{
    if (a * b <= 0.0f) return 0.0f;
    return fabsf(a) < fabsf(b) ? a : b;
}

static inline float hyd_vanleer(float a, float b)
{
    if (a * b <= 0.0f) return 0.0f;
    float denom = a + b;
    if (denom == 0.0f) return 0.0f;
    float num = 2.0f * a * b;
    if (!isfinite(num)) {
        float mn = fabsf(a) < fabsf(b) ? a : b;
        float mx = fabsf(a) < fabsf(b) ? b : a;
        return (2.0f * mn) / (1.0f + mn / mx);
    }
    return num / denom;
}

static inline void neon_transpose4x4(float32x4_t *r0, float32x4_t *r1,
                                     float32x4_t *r2, float32x4_t *r3)
{
    float32x4x2_t t01 = vtrnq_f32(*r0, *r1);
    float32x4x2_t t23 = vtrnq_f32(*r2, *r3);
    *r0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
    *r1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
    *r2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
    *r3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
}

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_hydro_swe2d_params bm_hydro_swe2d_params_default(uint32_t nx, uint32_t ny,
                                                    uint32_t n_steps, float dx,
                                                    float dy, float dt)
{
    bm_hydro_swe2d_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.n_steps = n_steps;
    p.dx = dx;
    p.dy = dy;
    p.dt = dt;
    p.gravity = 9.80665f;
    p.manning_const = 0.03f;
    p.rain_const = 0.0f;
    p.h_dry = 1.0e-6f;
    return p;
}

bm_hydro_saint_venant_params
bm_hydro_saint_venant_params_default(uint32_t n_reaches, uint32_t n_cells,
                                     uint32_t n_steps, float dx, float dt)
{
    bm_hydro_saint_venant_params p;
    memset(&p, 0, sizeof p);
    p.n_reaches = n_reaches;
    p.n_cells = n_cells;
    p.n_steps = n_steps;
    p.dx = dx;
    p.dt = dt;
    p.gravity = 9.80665f;
    p.y_dry = 1.0e-6f;
    p.bc_mode = BM_HYDRO_SV_BC_HYDROGRAPH;
    return p;
}

bm_hydro_richards_params
bm_hydro_richards_params_default(uint32_t n_cols, uint32_t n_layers,
                                 uint32_t n_steps, float dz, float dt)
{
    bm_hydro_richards_params p;
    memset(&p, 0, sizeof p);
    p.n_cols = n_cols;
    p.n_layers = n_layers;
    p.n_steps = n_steps;
    p.max_picard = 8u;
    p.dz = dz;
    p.dt = dt;
    p.tol = 1.0e-5f;
    p.storage_ss = 0.0f;
    p.top_bc = BM_HYDRO_RICHARDS_TOP_DIRICHLET;
    p.bot_bc = BM_HYDRO_RICHARDS_BOT_FREE_DRAINAGE;
    return p;
}

bm_hydro_aquifer_params bm_hydro_aquifer_params_default(uint32_t nx,
                                                        uint32_t ny,
                                                        uint32_t n_iters,
                                                        float dx, float dy,
                                                        float dt)
{
    bm_hydro_aquifer_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.n_steps = 1u;
    p.n_iters = n_iters;
    p.n_picard = 0u;
    p.dx = dx;
    p.dy = dy;
    p.dt = dt;
    p.storage_s = dt > 0.0f ? 1.0e-4f : 0.0f;
    p.h_min_sat = 1.0e-3f;
    p.omega_sor = 1.65f;
    p.tol = 1.0e-6f;
    return p;
}

bm_hydro_runoff_params bm_hydro_runoff_params_default(uint32_t n_basins,
                                                      uint32_t n_steps,
                                                      float dt_hr)
{
    bm_hydro_runoff_params p;
    memset(&p, 0, sizeof p);
    p.n_basins = n_basins;
    p.n_steps = n_steps;
    p.dt_hr = dt_hr;
    return p;
}

bm_hydro_sediment_params bm_hydro_sediment_params_default(uint32_t nx,
                                                          uint32_t ny,
                                                          uint32_t n_steps,
                                                          float dx, float dy,
                                                          float dt)
{
    bm_hydro_sediment_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.n_steps = n_steps;
    p.dx = dx;
    p.dy = dy;
    p.dt = dt;
    p.d_long = 0.05f;
    p.d_trans = 0.01f;
    p.alpha_l = 0.0f;
    p.alpha_t = 0.0f;
    p.k_decay = 0.0f;
    p.gravity = 9.80665f;
    p.rho_w = 1000.0f;
    p.rho_s = 2650.0f;
    p.d50 = 1.0e-3f;
    p.manning_n = 0.03f;
    p.theta_crit = 0.047f;
    p.mpm_coeff = 8.0f;
    p.porosity = 0.40f;
    p.beta_slope = 0.0f;
    p.h_dry = 1.0e-6f;
    return p;
}

bm_status bm_hydro_swe2d_params_check(const bm_hydro_swe2d_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->nx < BM_HYDRO_SWE2D_MIN_DIM || p->nx > BM_HYDRO_SWE2D_MAX_DIM ||
        p->ny < BM_HYDRO_SWE2D_MIN_DIM || p->ny > BM_HYDRO_SWE2D_MAX_DIM ||
        (uint64_t)p->nx * p->ny > BM_HYDRO_SWE2D_MAX_CELLS ||
        p->n_steps == 0u || p->n_steps > BM_HYDRO_SWE2D_MAX_STEPS ||
        p->threads > BM_HYDRO_MAX_THREADS || (p->flags & ~15u) != 0u) {
        return BM_ERR_ARG;
    }
    if ((p->flags & BM_HYDRO_SWE2D_FLAG_OUTFLOW) != 0u &&
        (p->flags & BM_HYDRO_SWE2D_FLAG_PERIODIC) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->dt) ||
        !isfinite(p->gravity) || !isfinite(p->manning_const) ||
        !isfinite(p->rain_const) || !isfinite(p->h_dry)) {
        return BM_ERR_NONFINITE;
    }
    float g = p->gravity == 0.0f ? 9.80665f : p->gravity;
    float h_dry = p->h_dry == 0.0f ? 1.0e-6f : p->h_dry;
    if (p->dx <= 0.0f || p->dy <= 0.0f || p->dt <= 0.0f || g <= 0.0f ||
        p->manning_const < 0.0f || p->h_dry < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!f32_pos_derived_ok(p->dx) || !f32_pos_derived_ok(p->dy) ||
        !f32_pos_derived_ok(p->dt) || !f32_pos_derived_ok(g) ||
        !f32_pos_derived_ok(h_dry) || !f32_pos_derived_ok(p->dx * p->dy) ||
        !isfinite(p->dt / p->dx) || !isfinite(p->dt / p->dy) ||
        !isfinite(p->dt * g) || !isfinite(p->dt * p->rain_const)) {
        return BM_ERR_RANGE;
    }
    if (p->manning_const > 0.0f &&
        (!isfinite(p->manning_const * p->manning_const) ||
         !isfinite((p->dt * g) * (p->manning_const * p->manning_const)))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status
bm_hydro_saint_venant_params_check(const bm_hydro_saint_venant_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_reaches == 0u || p->n_reaches > BM_HYDRO_SV_MAX_REACHES ||
        p->n_cells < BM_HYDRO_SV_MIN_CELLS ||
        p->n_cells > BM_HYDRO_SV_MAX_CELLS ||
        (uint64_t)p->n_reaches * p->n_cells > BM_HYDRO_SV_MAX_TOTAL ||
        p->n_steps == 0u || p->n_steps > BM_HYDRO_SV_MAX_STEPS ||
        p->bc_mode > BM_HYDRO_SV_BC_RATING_CURVE ||
        p->threads > BM_HYDRO_MAX_THREADS || (p->flags & ~3u) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dx) || !isfinite(p->dt) || !isfinite(p->gravity) ||
        !isfinite(p->y_dry)) {
        return BM_ERR_NONFINITE;
    }
    float g = p->gravity == 0.0f ? 9.80665f : p->gravity;
    float y_dry = p->y_dry == 0.0f ? 1.0e-6f : p->y_dry;
    if (p->dx <= 0.0f || p->dt <= 0.0f || g <= 0.0f || p->y_dry < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!f32_pos_derived_ok(p->dx) || !f32_pos_derived_ok(p->dt) ||
        !f32_pos_derived_ok(g) || !f32_pos_derived_ok(y_dry) ||
        !isfinite(p->dt / p->dx) || !isfinite(p->dt * g)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_hydro_richards_params_check(const bm_hydro_richards_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_cols == 0u || p->n_cols > BM_HYDRO_RICHARDS_MAX_COLS ||
        p->n_layers < BM_HYDRO_RICHARDS_MIN_LAYERS ||
        p->n_layers > BM_HYDRO_RICHARDS_MAX_LAYERS ||
        (uint64_t)p->n_cols * p->n_layers > BM_HYDRO_RICHARDS_MAX_TOTAL ||
        p->n_steps == 0u || p->n_steps > BM_HYDRO_RICHARDS_MAX_STEPS ||
        p->max_picard > BM_HYDRO_RICHARDS_MAX_PICARD ||
        p->top_bc > BM_HYDRO_RICHARDS_TOP_FLUX ||
        p->bot_bc > BM_HYDRO_RICHARDS_BOT_ZERO_FLUX ||
        p->threads > BM_HYDRO_MAX_THREADS || (p->flags & ~3u) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dz) || !isfinite(p->dt) || !isfinite(p->tol) ||
        !isfinite(p->storage_ss)) {
        return BM_ERR_NONFINITE;
    }
    if (p->dz <= 0.0f || p->dt <= 0.0f || p->tol < 0.0f ||
        p->storage_ss < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!f32_pos_derived_ok(p->dz) || !f32_pos_derived_ok(p->dt) ||
        !f32_pos_derived_ok(p->dz * p->dz) || !isfinite(p->dt / p->dz) ||
        !isfinite(p->storage_ss / p->dt)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_hydro_aquifer_params_check(const bm_hydro_aquifer_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->nx < BM_HYDRO_AQUIFER_MIN_DIM || p->nx > BM_HYDRO_AQUIFER_MAX_DIM ||
        p->ny < BM_HYDRO_AQUIFER_MIN_DIM || p->ny > BM_HYDRO_AQUIFER_MAX_DIM ||
        (uint64_t)p->nx * p->ny > BM_HYDRO_AQUIFER_MAX_CELLS ||
        p->n_steps == 0u || p->n_steps > BM_HYDRO_AQUIFER_MAX_STEPS ||
        p->n_iters > BM_HYDRO_AQUIFER_MAX_ITERS ||
        p->n_picard > BM_HYDRO_AQUIFER_MAX_PICARD ||
        p->threads > BM_HYDRO_MAX_THREADS || (p->flags & ~15u) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->dt) ||
        !isfinite(p->storage_s) || !isfinite(p->h_min_sat) ||
        !isfinite(p->omega_sor) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    int steady = (p->flags & BM_HYDRO_AQUIFER_FLAG_STEADY) != 0u;
    float omega = p->omega_sor == 0.0f ? 1.65f : p->omega_sor;
    float h_min = p->h_min_sat == 0.0f ? 1.0e-3f : p->h_min_sat;
    if (p->dx <= 0.0f || p->dy <= 0.0f || p->dt < 0.0f ||
        p->storage_s < 0.0f || p->h_min_sat < 0.0f || p->tol < 0.0f ||
        omega <= 0.0f || omega >= 2.0f) {
        return BM_ERR_RANGE;
    }
    if (!steady && p->storage_s > 0.0f && p->dt <= 0.0f) return BM_ERR_RANGE;
    if (!f32_pos_derived_ok(p->dx) || !f32_pos_derived_ok(p->dy) ||
        !f32_pos_derived_ok(p->dx * p->dx) ||
        !f32_pos_derived_ok(p->dy * p->dy) ||
        !isfinite((1.0f / p->dx) / p->dx) ||
        !isfinite((1.0f / p->dy) / p->dy) ||
        !f32_pos_derived_ok(p->dx * p->dy) || !f32_pos_derived_ok(h_min)) {
        return BM_ERR_RANGE;
    }
    if (!steady && p->storage_s > 0.0f &&
        (!f32_pos_derived_ok(p->dt) || !isfinite(p->storage_s / p->dt))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_hydro_runoff_params_check(const bm_hydro_runoff_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_basins == 0u || p->n_basins > BM_HYDRO_RUNOFF_MAX_BASINS ||
        p->n_steps == 0u || p->n_steps > BM_HYDRO_RUNOFF_MAX_STEPS ||
        (uint64_t)p->n_basins * p->n_steps > BM_HYDRO_RUNOFF_MAX_TOTAL ||
        p->threads > BM_HYDRO_MAX_THREADS || (p->flags & ~3u) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt_hr)) return BM_ERR_NONFINITE;
    if (p->dt_hr <= 0.0f || !f32_pos_derived_ok(p->dt_hr) ||
        !f32_pos_derived_ok(p->dt_hr * 3600.0f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_hydro_sediment_params_check(const bm_hydro_sediment_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->nx < BM_HYDRO_SED_MIN_DIM || p->nx > BM_HYDRO_SED_MAX_DIM ||
        p->ny < BM_HYDRO_SED_MIN_DIM || p->ny > BM_HYDRO_SED_MAX_DIM ||
        (uint64_t)p->nx * p->ny > BM_HYDRO_SED_MAX_CELLS ||
        p->n_steps == 0u || p->n_steps > BM_HYDRO_SED_MAX_STEPS ||
        p->threads > BM_HYDRO_MAX_THREADS || (p->flags & ~7u) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->dt) ||
        !isfinite(p->d_long) || !isfinite(p->d_trans) ||
        !isfinite(p->alpha_l) || !isfinite(p->alpha_t) ||
        !isfinite(p->k_decay) || !isfinite(p->gravity) ||
        !isfinite(p->rho_w) || !isfinite(p->rho_s) || !isfinite(p->d50) ||
        !isfinite(p->manning_n) || !isfinite(p->theta_crit) ||
        !isfinite(p->mpm_coeff) || !isfinite(p->porosity) ||
        !isfinite(p->beta_slope) || !isfinite(p->h_dry)) {
        return BM_ERR_NONFINITE;
    }
    float g = p->gravity == 0.0f ? 9.80665f : p->gravity;
    float rw = p->rho_w == 0.0f ? 1000.0f : p->rho_w;
    float rs = p->rho_s == 0.0f ? 2650.0f : p->rho_s;
    float d50 = p->d50 == 0.0f ? 1.0e-3f : p->d50;
    float h_dry = p->h_dry == 0.0f ? 1.0e-6f : p->h_dry;
    if (p->dx <= 0.0f || p->dy <= 0.0f || p->dt <= 0.0f ||
        p->d_long < 0.0f || p->d_trans < 0.0f || p->alpha_l < 0.0f ||
        p->alpha_t < 0.0f || p->k_decay < 0.0f || g <= 0.0f || rw <= 0.0f ||
        rs <= rw || d50 <= 0.0f || p->manning_n < 0.0f ||
        p->theta_crit < 0.0f || p->mpm_coeff < 0.0f || p->porosity < 0.0f ||
        p->porosity >= 1.0f || p->beta_slope < 0.0f || p->h_dry < 0.0f) {
        return BM_ERR_RANGE;
    }
    float s_sub = (rs - rw) / rw;
    float om_por = 1.0f - p->porosity;
    if (!f32_pos_derived_ok(p->dx) || !f32_pos_derived_ok(p->dy) ||
        !f32_pos_derived_ok(p->dt) || !f32_pos_derived_ok(g) ||
        !f32_pos_derived_ok(d50) || !f32_pos_derived_ok(s_sub) ||
        !f32_pos_derived_ok(om_por) || !f32_pos_derived_ok(h_dry) ||
        !f32_pos_derived_ok(p->dx * p->dy) ||
        !isfinite(p->dt / p->dx) || !isfinite(p->dt / p->dy) ||
        !isfinite(p->dt / om_por) ||
        !isfinite((p->dt / p->dx) / om_por) ||
        !isfinite((p->dt / p->dy) / om_por) || !isfinite(s_sub * d50) ||
        !f32_pos_derived_ok(s_sub * d50)) {
        return BM_ERR_RANGE;
    }
    if (p->k_decay > 0.0f && !isfinite(p->k_decay * p->dt)) return BM_ERR_RANGE;
    if (p->manning_n > 0.0f && !isfinite(p->manning_n * p->manning_n)) {
        return BM_ERR_RANGE;
    }
    float d50_3 = (d50 * d50) * d50;
    if (p->mpm_coeff > 0.0f &&
        (!isfinite(s_sub * g) || !isfinite(d50_3) ||
         !isfinite((s_sub * g) * d50_3) ||
         !isfinite(p->mpm_coeff * sqrtf((s_sub * g) * d50_3)))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 1: 2D Well-Balanced Shallow-Water Flood Hydraulics (CPU NEON)
// ===========================================================================

static inline void swe2d_flux_1d(float hL, float uL, float vL, float hR,
                                 float uR, float vR, float g, int use_rusanov,
                                 float *fh, float *fqu, float *fqv)
{
    if (hL <= 0.0f && hR <= 0.0f) {
        *fh = 0.0f;
        *fqu = 0.0f;
        *fqv = 0.0f;
        return;
    }
    float cL = hL > 0.0f ? sqrtf(g * hL) : 0.0f;
    float cR = hR > 0.0f ? sqrtf(g * hR) : 0.0f;
    float qL = hL * uL, qR = hR * uR;
    float fl_h = qL, fr_h = qR;
    float fl_q = qL * uL + 0.5f * g * hL * hL;
    float fr_q = qR * uR + 0.5f * g * hR * hR;

    if (use_rusanov) {
        float smax = fmaxf(fabsf(uL) + cL, fabsf(uR) + cR);
        float fh_v = 0.5f * (fl_h + fr_h) - 0.5f * smax * (hR - hL);
        *fh = fh_v;
        *fqu = 0.5f * (fl_q + fr_q) - 0.5f * smax * (qR - qL);
        *fqv = 0.5f * (qL * vL + qR * vR) - 0.5f * smax * (hR * vR - hL * vL);
        return;
    }

    float sL, sR;
    if (hL <= 0.0f) {
        sL = uR - 2.0f * cR;
        sR = uR + cR;
    } else if (hR <= 0.0f) {
        sL = uL - cL;
        sR = uL + 2.0f * cL;
    } else {
        float us = 0.5f * (uL + uR) + cL - cR;
        float cs = 0.5f * (cL + cR) + 0.25f * (uL - uR);
        sL = fminf(uL - cL, us - cs);
        sR = fmaxf(uR + cR, us + cs);
    }

    float fh_v, fq_v;
    if (sL >= 0.0f) {
        fh_v = fl_h;
        fq_v = fl_q;
    } else if (sR <= 0.0f) {
        fh_v = fr_h;
        fq_v = fr_q;
    } else {
        float ds = sR - sL;
        fh_v = (sR * fl_h - sL * fr_h + sL * sR * (hR - hL)) / ds;
        fq_v = (sR * fl_q - sL * fr_q + sL * sR * (qR - qL)) / ds;
    }
    *fh = fh_v;
    *fqu = fq_v;
    *fqv = fh_v >= 0.0f ? fh_v * vL : fh_v * vR;
}

typedef struct swe2d_stage_ctx {
    const float *h_src, *qx_src, *qy_src;
    const float *h_base, *qx_base, *qy_base;
    const float *zb, *manning, *rain;
    float *h_dst, *qx_dst, *qy_dst;
    uint32_t nx, ny, parts;
    float dx, dy, dt, g, manning_c, rain_c, h_dry;
    int bc_outflow, bc_periodic, use_rusanov, stage_mode;
    // stage_mode: 0 = forward Euler + friction (first-order),
    //             1 = RK2 stage 1 (inviscid + rain),
    //             2 = RK2 stage 2 (0.5*(base + euler(src)) + friction)
    _Atomic uint32_t st_flags;
} swe2d_stage_ctx;

static void swe2d_stage_worker(void *vctx, uint32_t pid)
{
    swe2d_stage_ctx *c = (swe2d_stage_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);
    const float dtdx = c->dt / c->dx, dtdy = c->dt / c->dy;
    const float half_g = 0.5f * c->g;
    const float h_dry = c->h_dry;
    uint32_t lflags = 0u;

    for (uint32_t j = j0; j < j1; j++) {
        const size_t row = (size_t)j * nx;
        const int has_b = (j > 0u) || c->bc_periodic;
        const int has_t = (j + 1u < ny) || c->bc_periodic;
        const size_t row_b =
            (j > 0u) ? (size_t)(j - 1u) * nx : (size_t)(ny - 1u) * nx;
        const size_t row_t = (j + 1u < ny) ? (size_t)(j + 1u) * nx : 0u;

        for (uint32_t i = 0u; i < nx; i++) {
            const size_t idx = row + i;
            const float hC = c->h_src[idx];
            const float qxC = c->qx_src[idx];
            const float qyC = c->qy_src[idx];
            const float zC = c->zb[idx];
            const float uC = hC > h_dry ? qxC / hC : 0.0f;
            const float vC = hC > h_dry ? qyC / hC : 0.0f;

            // Left x-face (i - 1/2): neighbor L, center R
            float hL_n, uL_n, vL_n, zL_n;
            if (i > 0u || c->bc_periodic) {
                size_t li = row + (i > 0u ? i - 1u : nx - 1u);
                hL_n = c->h_src[li];
                uL_n = hL_n > h_dry ? c->qx_src[li] / hL_n : 0.0f;
                vL_n = hL_n > h_dry ? c->qy_src[li] / hL_n : 0.0f;
                zL_n = c->zb[li];
            } else {
                hL_n = hC;
                uL_n = c->bc_outflow ? uC : -uC;
                vL_n = vC;
                zL_n = zC;
            }
            float z_xm = fmaxf(zL_n, zC);
            float hL_xm = fmaxf(0.0f, hL_n + zL_n - z_xm);
            float hC_xm = fmaxf(0.0f, hC + zC - z_xm);
            float fL_h, fL_qx, fL_qy;
            swe2d_flux_1d(hL_xm, uL_n, vL_n, hC_xm, uC, vC, c->g,
                          c->use_rusanov, &fL_h, &fL_qx, &fL_qy);

            // Right x-face (i + 1/2): center L, neighbor R
            float hR_n, uR_n, vR_n, zR_n;
            if (i + 1u < nx || c->bc_periodic) {
                size_t ri = row + (i + 1u < nx ? i + 1u : 0u);
                hR_n = c->h_src[ri];
                uR_n = hR_n > h_dry ? c->qx_src[ri] / hR_n : 0.0f;
                vR_n = hR_n > h_dry ? c->qy_src[ri] / hR_n : 0.0f;
                zR_n = c->zb[ri];
            } else {
                hR_n = hC;
                uR_n = c->bc_outflow ? uC : -uC;
                vR_n = vC;
                zR_n = zC;
            }
            float z_xp = fmaxf(zC, zR_n);
            float hC_xp = fmaxf(0.0f, hC + zC - z_xp);
            float hR_xp = fmaxf(0.0f, hR_n + zR_n - z_xp);
            float fR_h, fR_qx, fR_qy;
            swe2d_flux_1d(hC_xp, uC, vC, hR_xp, uR_n, vR_n, c->g,
                          c->use_rusanov, &fR_h, &fR_qx, &fR_qy);

            // Bottom y-face (j - 1/2): neighbor B, center T (swap u<->v)
            float hB_n, uB_n, vB_n, zB_n;
            if (has_b) {
                size_t bi = row_b + i;
                hB_n = c->h_src[bi];
                uB_n = hB_n > h_dry ? c->qx_src[bi] / hB_n : 0.0f;
                vB_n = hB_n > h_dry ? c->qy_src[bi] / hB_n : 0.0f;
                zB_n = c->zb[bi];
            } else {
                hB_n = hC;
                uB_n = uC;
                vB_n = c->bc_outflow ? vC : -vC;
                zB_n = zC;
            }
            float z_ym = fmaxf(zB_n, zC);
            float hB_ym = fmaxf(0.0f, hB_n + zB_n - z_ym);
            float hC_ym = fmaxf(0.0f, hC + zC - z_ym);
            float gB_h, gB_qy, gB_qx;
            swe2d_flux_1d(hB_ym, vB_n, uB_n, hC_ym, vC, uC, c->g,
                          c->use_rusanov, &gB_h, &gB_qy, &gB_qx);

            // Top y-face (j + 1/2): center B, neighbor T
            float hT_n, uT_n, vT_n, zT_n;
            if (has_t) {
                size_t ti = row_t + i;
                hT_n = c->h_src[ti];
                uT_n = hT_n > h_dry ? c->qx_src[ti] / hT_n : 0.0f;
                vT_n = hT_n > h_dry ? c->qy_src[ti] / hT_n : 0.0f;
                zT_n = c->zb[ti];
            } else {
                hT_n = hC;
                uT_n = uC;
                vT_n = c->bc_outflow ? vC : -vC;
                zT_n = zC;
            }
            float z_yp = fmaxf(zC, zT_n);
            float hC_yp = fmaxf(0.0f, hC + zC - z_yp);
            float hT_yp = fmaxf(0.0f, hT_n + zT_n - z_yp);
            float gT_h, gT_qy, gT_qx;
            swe2d_flux_1d(hC_yp, vC, uC, hT_yp, vT_n, uT_n, c->g,
                          c->use_rusanov, &gT_h, &gT_qy, &gT_qx);

            // Well-balanced Audusse-Bouchut update
            float rain = c->rain != NULL ? c->rain[idx] : c->rain_c;
            float hn = hC - dtdx * (fR_h - fL_h) - dtdy * (gT_h - gB_h) +
                       c->dt * rain;
            float qxn =
                qxC -
                dtdx * ((fR_qx - half_g * hC_xp * hC_xp) -
                        (fL_qx - half_g * hC_xm * hC_xm)) -
                dtdy * (gT_qx - gB_qx);
            float qyn =
                qyC -
                dtdy * ((gT_qy - half_g * hC_yp * hC_yp) -
                        (gB_qy - half_g * hC_ym * hC_ym)) -
                dtdx * (fR_qy - fL_qy);

            if (!isfinite(hn) || !isfinite(qxn) || !isfinite(qyn)) {
                lflags |= HYD_ST_NONFINITE;
                hn = 0.0f;
                qxn = 0.0f;
                qyn = 0.0f;
            } else if (hn <= 0.0f) {
                hn = 0.0f;
                qxn = 0.0f;
                qyn = 0.0f;
            }

            if (c->stage_mode == 2) {
                hn = 0.5f * (c->h_base[idx] + hn);
                qxn = 0.5f * (c->qx_base[idx] + qxn);
                qyn = 0.5f * (c->qy_base[idx] + qyn);
                if (!isfinite(hn) || !isfinite(qxn) || !isfinite(qyn)) {
                    lflags |= HYD_ST_NONFINITE;
                    hn = 0.0f;
                    qxn = 0.0f;
                    qyn = 0.0f;
                } else if (hn <= 0.0f) {
                    hn = 0.0f;
                    qxn = 0.0f;
                    qyn = 0.0f;
                }
            }

            // Semi-implicit Manning bottom friction (on final stage of step)
            if (c->stage_mode == 0 || c->stage_mode == 2) {
                if (hn <= h_dry) {
                    qxn = 0.0f;
                    qyn = 0.0f;
                } else {
                    float nm =
                        c->manning != NULL ? c->manning[idx] : c->manning_c;
                    if (nm > 0.0f) {
                        float sp = hypotf(qxn, qyn) / hn;
                        float h43 = hn * hyd_cbrt_pos_f32(hn);
                        float c_f = (c->dt * c->g) * (nm * nm);
                        float gam = (h43 > 0.0f) ? (c_f * sp) / h43 : INFINITY;
                        if (!isfinite(gam) || gam > 1.0e30f) {
                            qxn = 0.0f;
                            qyn = 0.0f;
                        } else if (gam > 0.0f) {
                            float denom = 1.0f + gam;
                            qxn = qxn / denom;
                            qyn = qyn / denom;
                        }
                    }
                }
            }

            c->h_dst[idx] = hn;
            c->qx_dst[idx] = qxn;
            c->qy_dst[idx] = qyn;
        }
    }
    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
}

bm_status bm_cpu_hydro_swe2d_f32(const float *h_in, const float *qx_in,
                                 const float *qy_in, const float *zb_in,
                                 const float *manning_in, const float *rain_in,
                                 float *h_out, float *qx_out, float *qy_out,
                                 float *swe_summary_out,
                                 const bm_hydro_swe2d_params *params,
                                 bm_hydro_info *info)
{
    bm_status st = bm_hydro_swe2d_params_check(params);
    if (st != BM_OK) return st;
    if (h_in == NULL || qx_in == NULL || qy_in == NULL || zb_in == NULL ||
        h_out == NULL || qx_out == NULL || qy_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t nx = params->nx, ny = params->ny;
    const size_t n = (size_t)nx * ny;
    const size_t nb = n * sizeof(float);
    hyd_ptr_range ins[6] = {
        {h_in, nb},
        {qx_in, nb},
        {qy_in, nb},
        {zb_in, nb},
        {manning_in, manning_in != NULL ? nb : 0u},
        {rain_in, rain_in != NULL ? nb : 0u},
    };
    hyd_ptr_range outs[4] = {
        {h_out, nb},
        {qx_out, nb},
        {qy_out, nb},
        {swe_summary_out,
         swe_summary_out != NULL ? BM_HYDRO_SWE2D_SUM_STRIDE * sizeof(float)
                                 : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 6u)) return BM_ERR_ARG;

    // Strict input validation: NONFINITE > RANGE
    uint32_t vflags = 0u;
    double vol_init = 0.0, rain_sum = 0.0;
    const double cell_area = (double)params->dx * (double)params->dy;
    const float g = params->gravity == 0.0f ? 9.80665f : params->gravity;
    const float h_dry = params->h_dry == 0.0f ? 1.0e-6f : params->h_dry;
    for (size_t i = 0u; i < n; i++) {
        float hv = h_in[i], qxv = qx_in[i], qyv = qy_in[i], zv = zb_in[i];
        if (!isfinite(hv) || !isfinite(qxv) || !isfinite(qyv) ||
            !isfinite(zv)) {
            vflags |= HYD_ST_NONFINITE;
        } else if (hv < 0.0f) {
            vflags |= HYD_ST_RANGE;
        } else {
            vol_init += (double)hv;
        }
        if (manning_in != NULL) {
            float mv = manning_in[i];
            if (!isfinite(mv)) vflags |= HYD_ST_NONFINITE;
            else if (mv < 0.0f || !isfinite(mv * mv)) vflags |= HYD_ST_RANGE;
        }
        if (rain_in != NULL) {
            float rv = rain_in[i];
            if (!isfinite(rv)) vflags |= HYD_ST_NONFINITE;
            else rain_sum += (double)rv;
        } else {
            rain_sum += (double)params->rain_const;
        }
    }
    if (vflags != 0u) return flags_to_status(vflags);
    vol_init *= cell_area;
    double vol_rain = rain_sum * cell_area * (double)params->dt *
                      (double)params->n_steps;

    const int first_order =
        (params->flags & BM_HYDRO_SWE2D_FLAG_FIRST_ORDER) != 0u;
    const size_t n_bufs = first_order ? 3u : 6u;
    if ((uint64_t)n_bufs * nb > HYD_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    int sc_slot = -1;
    float *sc = (float *)hyd_scratch_alloc(n_bufs * nb, &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    float *ha = sc, *qxa = sc + n, *qya = sc + 2u * n;
    float *hb = first_order ? h_out : sc + 3u * n;
    float *qxb = first_order ? qx_out : sc + 4u * n;
    float *qyb = first_order ? qy_out : sc + 5u * n;

    memcpy(ha, h_in, nb);
    memcpy(qxa, qx_in, nb);
    memcpy(qya, qy_in, nb);

    uint32_t parts = resolve_threads(params->threads, ny, 8u);
    swe2d_stage_ctx sctx;
    memset(&sctx, 0, sizeof sctx);
    sctx.zb = zb_in;
    sctx.manning = manning_in;
    sctx.rain = rain_in;
    sctx.nx = nx;
    sctx.ny = ny;
    sctx.parts = parts;
    sctx.dx = params->dx;
    sctx.dy = params->dy;
    sctx.dt = params->dt;
    sctx.g = g;
    sctx.manning_c = params->manning_const;
    sctx.rain_c = params->rain_const;
    sctx.h_dry = h_dry;
    sctx.bc_outflow = (params->flags & BM_HYDRO_SWE2D_FLAG_OUTFLOW) != 0u;
    sctx.bc_periodic = (params->flags & BM_HYDRO_SWE2D_FLAG_PERIODIC) != 0u;
    sctx.use_rusanov = (params->flags & BM_HYDRO_SWE2D_FLAG_RUSANOV) != 0u;
    atomic_init(&sctx.st_flags, 0u);

    float *cur_h = ha, *cur_qx = qxa, *cur_qy = qya;
    float *nxt_h = h_out, *nxt_qx = qx_out, *nxt_qy = qy_out;

    for (uint32_t step = 0u; step < params->n_steps; step++) {
        if (first_order) {
            sctx.h_src = cur_h;
            sctx.qx_src = cur_qx;
            sctx.qy_src = cur_qy;
            sctx.h_dst = nxt_h;
            sctx.qx_dst = nxt_qx;
            sctx.qy_dst = nxt_qy;
            sctx.stage_mode = 0;
            if (parts > 1u) bm_sme_pool_run(swe2d_stage_worker, &sctx, parts);
            else swe2d_stage_worker(&sctx, 0u);
            float *th = cur_h;
            cur_h = nxt_h;
            nxt_h = th;
            float *tqx = cur_qx;
            cur_qx = nxt_qx;
            nxt_qx = tqx;
            float *tqy = cur_qy;
            cur_qy = nxt_qy;
            nxt_qy = tqy;
        } else {
            // Stage 1: cur -> (hb, qxb, qyb)
            sctx.h_src = cur_h;
            sctx.qx_src = cur_qx;
            sctx.qy_src = cur_qy;
            sctx.h_dst = hb;
            sctx.qx_dst = qxb;
            sctx.qy_dst = qyb;
            sctx.stage_mode = 1;
            if (parts > 1u) bm_sme_pool_run(swe2d_stage_worker, &sctx, parts);
            else swe2d_stage_worker(&sctx, 0u);

            // Stage 2: (hb, qxb, qyb) + base cur -> nxt
            sctx.h_src = hb;
            sctx.qx_src = qxb;
            sctx.qy_src = qyb;
            sctx.h_base = cur_h;
            sctx.qx_base = cur_qx;
            sctx.qy_base = cur_qy;
            sctx.h_dst = nxt_h;
            sctx.qx_dst = nxt_qx;
            sctx.qy_dst = nxt_qy;
            sctx.stage_mode = 2;
            if (parts > 1u) bm_sme_pool_run(swe2d_stage_worker, &sctx, parts);
            else swe2d_stage_worker(&sctx, 0u);

            float *th = cur_h;
            cur_h = nxt_h;
            nxt_h = th;
            float *tqx = cur_qx;
            cur_qx = nxt_qx;
            nxt_qx = tqx;
            float *tqy = cur_qy;
            cur_qy = nxt_qy;
            nxt_qy = tqy;
        }
        if (atomic_load_explicit(&sctx.st_flags, memory_order_relaxed) != 0u) {
            break;
        }
    }

    uint32_t rflags =
        atomic_load_explicit(&sctx.st_flags, memory_order_relaxed);
    if (rflags == 0u && cur_h != h_out) {
        memcpy(h_out, cur_h, nb);
        memcpy(qx_out, cur_qx, nb);
        memcpy(qy_out, cur_qy, nb);
    }
    hyd_scratch_free(sc, sc_slot);
    if (rflags != 0u) return flags_to_status(rflags);

    if (swe_summary_out != NULL || info != NULL) {
        double vol_fin = 0.0, h_max = 0.0, sp_max = 0.0, fr_max = 0.0;
        double s_sc = 0.0, s_ss = 0.0;
        uint32_t wet_cnt = 0u;
        for (size_t i = 0u; i < n; i++) {
            double hv = (double)h_out[i];
            vol_fin += hv;
            ssq_add(&s_sc, &s_ss, hv);
            if (hv > h_max) h_max = hv;
            if (hv > (double)h_dry) {
                wet_cnt++;
                double sp = hypot((double)qx_out[i], (double)qy_out[i]) / hv;
                double cc = sqrt((double)g * hv);
                double fr = cc > 0.0 ? sp / cc : 0.0;
                if (sp > sp_max) sp_max = sp;
                if (fr > fr_max) fr_max = fr;
            }
        }
        vol_fin *= cell_area;
        double vol_exp = vol_init + vol_rain;
        double vol_rel = fabs(vol_fin - vol_exp) / (fabs(vol_exp) + 1.0e-12);
        if (swe_summary_out != NULL) {
            swe_summary_out[0] = (float)vol_init;
            swe_summary_out[1] = (float)vol_fin;
            swe_summary_out[2] = (float)vol_rain;
            swe_summary_out[3] = (float)vol_rel;
            swe_summary_out[4] = (float)h_max;
            swe_summary_out[5] = (float)sp_max;
            swe_summary_out[6] = (float)fr_max;
            swe_summary_out[7] = (float)((double)wet_cnt / (double)n);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = (uint32_t)n;
            info->iters_used = params->n_steps;
            info->aux_count = wet_cnt;
            info->total_value = vol_fin;
            info->aux_value = vol_rel;
            info->output_rms = ssq_rms(s_sc, s_ss, n);
            info->output_peak = h_max;
        }
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2: 1D Batched Open-Channel Saint-Venant River Hydraulics (CPU NEON)
// ===========================================================================

static inline float sv_area(float y, float b, float m)
{
    return (b + m * y) * y;
}

static inline float sv_depth_from_area(float area, float b, float m)
{
    if (area <= 0.0f) return 0.0f;
    if (m <= 0.0f) return area / b;
    if (b <= 1.0e18f && m * area <= 1.0e35f) {
        return (2.0f * area) / (b + sqrtf(b * b + 4.0f * m * area));
    }
    float sm = sqrtf(m * area);
    float disc = hypotf(b, 2.0f * sm);
    return (2.0f * area) / (b + disc);
}

static inline float sv_i1(float y, float b, float m)
{
    return y * y * (0.5f * b + (1.0f / 3.0f) * m * y);
}

static inline float sv_celerity(float y, float b, float m, float g)
{
    if (y <= 0.0f) return 0.0f;
    float a = (b + m * y) * y;
    float tw = b + 2.0f * m * y;
    return sqrtf((g * a) / tw);
}

static inline void sv_flux(float yL, float uL, float bL, float yR, float uR,
                           float bR, float m, float g, int use_rusanov,
                           float *fA, float *fQ)
{
    if (yL <= 0.0f && yR <= 0.0f) {
        *fA = 0.0f;
        *fQ = 0.0f;
        return;
    }
    float aL = sv_area(yL, bL, m), aR = sv_area(yR, bR, m);
    float qL = aL * uL, qR = aR * uR;
    float cL = sv_celerity(yL, bL, m, g), cR = sv_celerity(yR, bR, m, g);
    float fl_A = qL, fr_A = qR;
    float fl_Q = qL * uL + g * sv_i1(yL, bL, m);
    float fr_Q = qR * uR + g * sv_i1(yR, bR, m);

    if (use_rusanov) {
        float smax = fmaxf(fabsf(uL) + cL, fabsf(uR) + cR);
        *fA = 0.5f * (fl_A + fr_A) - 0.5f * smax * (aR - aL);
        *fQ = 0.5f * (fl_Q + fr_Q) - 0.5f * smax * (qR - qL);
        return;
    }
    float sL, sR;
    if (yL <= 0.0f) {
        sL = uR - 2.0f * cR;
        sR = uR + cR;
    } else if (yR <= 0.0f) {
        sL = uL - cL;
        sR = uL + 2.0f * cL;
    } else {
        float us = 0.5f * (uL + uR) + cL - cR;
        float cs = 0.5f * (cL + cR) + 0.25f * (uL - uR);
        sL = fminf(uL - cL, us - cs);
        sR = fmaxf(uR + cR, us + cs);
    }
    if (sL >= 0.0f) {
        *fA = fl_A;
        *fQ = fl_Q;
    } else if (sR <= 0.0f) {
        *fA = fr_A;
        *fQ = fr_Q;
    } else {
        float ds = sR - sL;
        *fA = (sR * fl_A - sL * fr_A + sL * sR * (aR - aL)) / ds;
        *fQ = (sR * fl_Q - sL * fr_Q + sL * sR * (qR - qL)) / ds;
    }
}

typedef struct sv_range_ctx {
    const float *y_in, *q_in, *cfg_in;
    const float *s0_in, *manning_in, *b_in, *q_up_in;
    float *y_out, *q_out, *stats_out;
    uint32_t r0, r1, n_cells, n_steps, bc_mode, parts;
    float dx, dt, g, y_dry;
    int first_order, use_rusanov, need_met;
    _Atomic uint32_t st_flags;
    double tot_p[BM_HYDRO_MAX_THREADS];
    double aux_p[BM_HYDRO_MAX_THREADS];
    double sc_p[BM_HYDRO_MAX_THREADS];
    double ss_p[BM_HYDRO_MAX_THREADS];
    double pk_p[BM_HYDRO_MAX_THREADS];
} sv_range_ctx;

static void sv_range_worker(void *vctx, uint32_t pid)
{
    sv_range_ctx *c = (sv_range_ctx *)vctx;
    const uint32_t nr = c->r1 - c->r0;
    const uint32_t lo = c->r0 + (uint32_t)(((uint64_t)nr * pid) / c->parts);
    const uint32_t hi =
        c->r0 + (uint32_t)(((uint64_t)nr * (pid + 1u)) / c->parts);
    const uint32_t N = c->n_cells, Nt = c->n_steps;
    const float dtdx = c->dt / c->dx;
    const float g = c->g, y_dry = c->y_dry;

    int sc_slot = -1;
    // Per-worker workspace: a0[N], q0[N], a1[N], q1[N], y_tmp[N], u_tmp[N],
    //                       fA[N+1], fQ[N+1]
    const size_t ws_floats = (size_t)N * 6u + (size_t)(N + 1u) * 2u;
    float *ws = (float *)hyd_scratch_alloc(ws_floats * sizeof(float), &sc_slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->st_flags, HYD_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    float *a0 = ws;
    float *q0 = a0 + N;
    float *a1 = q0 + N;
    float *q1 = a1 + N;
    float *yv = q1 + N;
    float *uv = yv + N;
    float *fA = uv + N;
    float *fQ = fA + (N + 1u);

    uint32_t lflags = 0u;
    double ltot = 0.0, laux = 0.0, lsc = 0.0, lss = 0.0, lpk = 0.0;

    for (uint32_t r = lo; r < hi; r++) {
        const float *cfg = c->cfg_in + (size_t)r * BM_HYDRO_SV_CFG_STRIDE;
        const float b_def = cfg[0], m_side = cfg[1], s0_def = cfg[2],
                    n_def = cfg[3];
        const float q_up_def = cfg[4], y_down = cfg[5], q_lat = cfg[6],
                    y_up = cfg[7];
        uint32_t rerr = 0u;
        for (uint32_t k = 0u; k < BM_HYDRO_SV_CFG_STRIDE; k++) {
            if (!isfinite(cfg[k])) rerr |= HYD_ST_NONFINITE;
        }
        if (rerr == 0u) {
            if (b_def <= 0.0f || m_side < 0.0f || n_def < 0.0f ||
                y_down < 0.0f || y_up < 0.0f || !f32_pos_derived_ok(b_def) ||
                !isfinite(1.0f + m_side * m_side) ||
                (n_def > 0.0f && !isfinite(n_def * n_def))) {
                rerr |= HYD_ST_RANGE;
            }
        }
        const size_t base = (size_t)r * N;
        const float *yr_in = c->y_in + base;
        const float *qr_in = c->q_in + base;
        const float *s0_r = c->s0_in != NULL ? c->s0_in + base : NULL;
        const float *mn_r = c->manning_in != NULL ? c->manning_in + base : NULL;
        const float *bw_r = c->b_in != NULL ? c->b_in + base : NULL;
        const float *qu_r =
            c->q_up_in != NULL ? c->q_up_in + (size_t)r * Nt : NULL;

        double vol_init = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            float yi = yr_in[i], qi = qr_in[i];
            float bi = bw_r != NULL ? bw_r[i] : b_def;
            if (!isfinite(yi) || !isfinite(qi) || !isfinite(bi)) {
                rerr |= HYD_ST_NONFINITE;
            } else if (yi < 0.0f || bi <= 0.0f || !f32_pos_derived_ok(bi)) {
                rerr |= HYD_ST_RANGE;
            }
            if (s0_r != NULL && !isfinite(s0_r[i])) rerr |= HYD_ST_NONFINITE;
            if (mn_r != NULL) {
                float mi = mn_r[i];
                if (!isfinite(mi)) rerr |= HYD_ST_NONFINITE;
                else if (mi < 0.0f || !isfinite(mi * mi)) rerr |= HYD_ST_RANGE;
            }
            if (rerr == 0u) {
                float ai = sv_area(yi, bi, m_side);
                if (!isfinite(ai)) {
                    rerr |= HYD_ST_NONFINITE;
                } else {
                    a0[i] = ai;
                    q0[i] = qi;
                    vol_init += (double)ai * (double)c->dx;
                }
            }
        }
        if (qu_r != NULL) {
            for (uint32_t s = 0u; s < Nt; s++) {
                if (!isfinite(qu_r[s])) rerr |= HYD_ST_NONFINITE;
            }
        }
        if (rerr != 0u) {
            lflags |= rerr;
            continue;
        }

        const float side_hyp = sqrtf(1.0f + m_side * m_side);
        double net_flux_vol = 0.0;
        float *cur_a = a0, *cur_q = q0, *nxt_a = a1, *nxt_q = q1;

        for (uint32_t step = 0u; step < Nt; step++) {
            float q_up = qu_r != NULL ? qu_r[step] : q_up_def;
            for (uint32_t i = 0u; i < N; i++) {
                float bi = bw_r != NULL ? bw_r[i] : b_def;
                float ai = cur_a[i];
                float yi = sv_depth_from_area(ai, bi, m_side);
                yv[i] = yi;
                uv[i] = (yi > y_dry && ai > 0.0f) ? (cur_q[i] / ai) : 0.0f;
            }

            // Upstream boundary face i = 0
            float b0 = bw_r != NULL ? bw_r[0] : b_def;
            float y_gL, u_gL;
            if (c->bc_mode == BM_HYDRO_SV_BC_WALL) {
                y_gL = yv[0];
                u_gL = -uv[0];
            } else if (c->bc_mode == BM_HYDRO_SV_BC_SUPERCRITICAL) {
                y_gL = y_up > 0.0f ? y_up : yv[0];
                float a_g = sv_area(y_gL, b0, m_side);
                u_gL = (y_gL > y_dry && a_g > 0.0f) ? (q_up / a_g) : 0.0f;
            } else {
                // HYDROGRAPH or RATING_CURVE: specified upstream discharge
                y_gL = yv[0];
                float a_g = sv_area(y_gL, b0, m_side);
                u_gL = (y_gL > y_dry && a_g > 0.0f) ? (q_up / a_g) : 0.0f;
            }
            sv_flux(y_gL, u_gL, b0, yv[0], uv[0], b0, m_side, g, c->use_rusanov,
                    &fA[0], &fQ[0]);

            // Interior faces i = 1 .. N - 1 with MUSCL-minmod reconstruction
            for (uint32_t i = 1u; i < N; i++) {
                float bL = bw_r != NULL ? bw_r[i - 1u] : b_def;
                float bR = bw_r != NULL ? bw_r[i] : b_def;
                float yL = yv[i - 1u], uL = uv[i - 1u];
                float yR = yv[i], uR = uv[i];
                if (!c->first_order) {
                    if (i >= 2u) {
                        float dyL = hyd_minmod(yv[i - 1u] - yv[i - 2u],
                                               yv[i] - yv[i - 1u]);
                        float duL = hyd_minmod(uv[i - 1u] - uv[i - 2u],
                                               uv[i] - uv[i - 1u]);
                        yL = fmaxf(0.0f, yL + 0.5f * dyL);
                        uL = uL + 0.5f * duL;
                    }
                    if (i + 1u < N) {
                        float dyR = hyd_minmod(yv[i] - yv[i - 1u],
                                               yv[i + 1u] - yv[i]);
                        float duR = hyd_minmod(uv[i] - uv[i - 1u],
                                               uv[i + 1u] - uv[i]);
                        yR = fmaxf(0.0f, yR - 0.5f * dyR);
                        uR = uR - 0.5f * duR;
                    }
                }
                sv_flux(yL, uL, bL, yR, uR, bR, m_side, g, c->use_rusanov,
                        &fA[i], &fQ[i]);
            }

            // Downstream boundary face i = N
            float bN = bw_r != NULL ? bw_r[N - 1u] : b_def;
            float y_gR, u_gR;
            if (c->bc_mode == BM_HYDRO_SV_BC_WALL) {
                y_gR = yv[N - 1u];
                u_gR = -uv[N - 1u];
            } else if (c->bc_mode == BM_HYDRO_SV_BC_RATING_CURVE) {
                y_gR = yv[N - 1u];
                float a_e = sv_area(y_gR, bN, m_side);
                float p_e = bN + 2.0f * y_gR * side_hyp;
                float rh_e = p_e > 0.0f ? a_e / p_e : 0.0f;
                float s0_e = s0_r != NULL ? s0_r[N - 1u] : s0_def;
                float nm_e = mn_r != NULL ? mn_r[N - 1u] : n_def;
                if (nm_e > 0.0f && s0_e > 0.0f && rh_e > 0.0f &&
                    y_gR > y_dry) {
                    float rh23 = hyd_cbrt_pos_f32(rh_e * rh_e);
                    u_gR = (rh23 * sqrtf(s0_e)) / nm_e;
                } else {
                    u_gR = uv[N - 1u];
                }
            } else if (y_down > 0.0f) {
                y_gR = y_down;
                float a_g = sv_area(y_gR, bN, m_side);
                u_gR = (y_gR > y_dry && a_g > 0.0f) ? (cur_q[N - 1u] / a_g)
                                                    : 0.0f;
            } else {
                y_gR = yv[N - 1u];
                u_gR = uv[N - 1u];
            }
            sv_flux(yv[N - 1u], uv[N - 1u], bN, y_gR, u_gR, bN, m_side, g,
                    c->use_rusanov, &fA[N], &fQ[N]);

            net_flux_vol += ((double)fA[0] - (double)fA[N] +
                             (double)q_lat * (double)N * (double)c->dx) *
                            (double)c->dt;

            // Cell update with equilibrium-preserving semi-implicit Manning
            for (uint32_t i = 0u; i < N; i++) {
                float bi = bw_r != NULL ? bw_r[i] : b_def;
                float s0i = s0_r != NULL ? s0_r[i] : s0_def;
                float nmi = mn_r != NULL ? mn_r[i] : n_def;
                float an = cur_a[i] - dtdx * (fA[i + 1u] - fA[i]) +
                           c->dt * q_lat;
                // Non-prismatic width-variation pressure term I2
                float i2_src = 0.0f;
                if (bw_r != NULL) {
                    float b_l = i > 0u ? bw_r[i - 1u] : bi;
                    float b_r = i + 1u < N ? bw_r[i + 1u] : bi;
                    float dbdx = (i > 0u && i + 1u < N)
                                     ? (b_r - b_l) / (2.0f * c->dx)
                                     : (b_r - b_l) / c->dx;
                    i2_src = 0.5f * g * yv[i] * yv[i] * dbdx;
                }
                float q_adv = cur_q[i] - dtdx * (fQ[i + 1u] - fQ[i]) +
                              c->dt * (g * cur_a[i] * s0i + i2_src);

                if (!isfinite(an) || !isfinite(q_adv)) {
                    rerr |= HYD_ST_NONFINITE;
                    an = 0.0f;
                    q_adv = 0.0f;
                } else if (an <= 0.0f) {
                    an = 0.0f;
                    q_adv = 0.0f;
                } else {
                    float yn = sv_depth_from_area(an, bi, m_side);
                    if (yn <= y_dry) {
                        q_adv = 0.0f;
                    } else if (nmi > 0.0f) {
                        float pn = bi + 2.0f * yn * side_hyp;
                        float rh = an / pn;
                        float rh43 = rh * hyd_cbrt_pos_f32(rh);
                        float u_abs = fabsf(uv[i]);
                        float gam =
                            rh43 > 0.0f
                                ? ((c->dt * g) * (nmi * nmi) * u_abs) / rh43
                                : INFINITY;
                        if (!isfinite(gam) || gam > 1.0e30f) q_adv = 0.0f;
                        else if (gam > 0.0f) q_adv = q_adv / (1.0f + gam);
                    }
                }
                nxt_a[i] = an;
                nxt_q[i] = q_adv;
            }
            if (rerr != 0u) break;
            float *ta = cur_a;
            cur_a = nxt_a;
            nxt_a = ta;
            float *tq = cur_q;
            cur_q = nxt_q;
            nxt_q = tq;
        }
        if (rerr != 0u) {
            lflags |= rerr;
            continue;
        }

        float *yr_out = c->y_out + base;
        float *qr_out = c->q_out + base;
        double vol_fin = 0.0, ymax = 0.0, frmax = 0.0, cmax = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            float bi = bw_r != NULL ? bw_r[i] : b_def;
            float ai = cur_a[i], qi = cur_q[i];
            float yi = sv_depth_from_area(ai, bi, m_side);
            yr_out[i] = yi;
            qr_out[i] = qi;
            vol_fin += (double)ai * (double)c->dx;
            if ((double)yi > ymax) ymax = (double)yi;
            if (yi > y_dry && ai > 0.0f) {
                float cc = sv_celerity(yi, bi, m_side, g);
                float fr = cc > 0.0f ? fabsf(qi / ai) / cc : 0.0f;
                if ((double)cc > cmax) cmax = (double)cc;
                if ((double)fr > frmax) frmax = (double)fr;
            }
            if (c->need_met) {
                ssq_add(&lsc, &lss, (double)yi);
                if ((double)yi > lpk) lpk = (double)yi;
            }
        }
        double vol_exp = vol_init + net_flux_vol;
        double mrel = fabs(vol_fin - vol_exp) / (fabs(vol_exp) + 1.0e-12);
        if (c->stats_out != NULL) {
            float *so = c->stats_out + (size_t)r * BM_HYDRO_SV_STATS_STRIDE;
            so[0] = (float)vol_init;
            so[1] = (float)vol_fin;
            so[2] = cur_q[N - 1u];
            so[3] = (float)ymax;
            so[4] = (float)frmax;
            so[5] = (float)cmax;
            so[6] = (float)mrel;
            so[7] = 0.0f;
        }
        if (c->need_met) {
            ltot += vol_fin;
            if (mrel > laux) laux = mrel;
        }
    }

    hyd_scratch_free(ws, sc_slot);
    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
    c->tot_p[pid] = ltot;
    c->aux_p[pid] = laux;
    c->sc_p[pid] = lsc;
    c->ss_p[pid] = lss;
    c->pk_p[pid] = lpk;
}

HYD_HIDDEN bm_status bm_hydro_cpu_saint_venant_range(
    const float *y_in, const float *q_in, const float *reach_cfg_in,
    const float *s0_in, const float *manning_in, const float *b_width_in,
    const float *q_up_series_in, float *y_out, float *q_out,
    float *reach_stats_out, const bm_hydro_saint_venant_params *params,
    uint32_t r0, uint32_t r1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (r0 >= r1) return BM_OK;
    const uint32_t nr = r1 - r0;
    const uint32_t parts = resolve_threads(params->threads, nr, 1u);
    sv_range_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.y_in = y_in;
    ctx.q_in = q_in;
    ctx.cfg_in = reach_cfg_in;
    ctx.s0_in = s0_in;
    ctx.manning_in = manning_in;
    ctx.b_in = b_width_in;
    ctx.q_up_in = q_up_series_in;
    ctx.y_out = y_out;
    ctx.q_out = q_out;
    ctx.stats_out = reach_stats_out;
    ctx.r0 = r0;
    ctx.r1 = r1;
    ctx.n_cells = params->n_cells;
    ctx.n_steps = params->n_steps;
    ctx.bc_mode = params->bc_mode;
    ctx.parts = parts;
    ctx.dx = params->dx;
    ctx.dt = params->dt;
    ctx.g = params->gravity == 0.0f ? 9.80665f : params->gravity;
    ctx.y_dry = params->y_dry == 0.0f ? 1.0e-6f : params->y_dry;
    ctx.first_order = (params->flags & BM_HYDRO_SV_FLAG_FIRST_ORDER) != 0u;
    ctx.use_rusanov = (params->flags & BM_HYDRO_SV_FLAG_RUSANOV) != 0u;
    ctx.need_met = (tot_out != NULL);
    atomic_init(&ctx.st_flags, 0u);

    if (parts > 1u) bm_sme_pool_run(sv_range_worker, &ctx, parts);
    else sv_range_worker(&ctx, 0u);

    uint32_t rf = atomic_load_explicit(&ctx.st_flags, memory_order_relaxed);
    if (rf != 0u) return flags_to_status(rf);

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < parts; i++) {
            tot += ctx.tot_p[i];
            if (ctx.aux_p[i] > aux) aux = ctx.aux_p[i];
            ssq_merge(&sc, &ss, ctx.sc_p[i], ctx.ss_p[i]);
            if (ctx.pk_p[i] > pk) pk = ctx.pk_p[i];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_hydro_saint_venant_f32(
    const float *y_in, const float *q_in, const float *reach_cfg_in,
    const float *s0_in, const float *manning_in, const float *b_width_in,
    const float *q_up_series_in, float *y_out, float *q_out,
    float *reach_stats_out, const bm_hydro_saint_venant_params *params,
    bm_hydro_info *info)
{
    bm_status st = bm_hydro_saint_venant_params_check(params);
    if (st != BM_OK) return st;
    if (y_in == NULL || q_in == NULL || reach_cfg_in == NULL ||
        y_out == NULL || q_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nr = params->n_reaches, nc = params->n_cells;
    const size_t nt = params->n_steps;
    const size_t nb = nr * nc * sizeof(float);
    hyd_ptr_range ins[7] = {
        {y_in, nb},
        {q_in, nb},
        {reach_cfg_in, nr * BM_HYDRO_SV_CFG_STRIDE * sizeof(float)},
        {s0_in, s0_in != NULL ? nb : 0u},
        {manning_in, manning_in != NULL ? nb : 0u},
        {b_width_in, b_width_in != NULL ? nb : 0u},
        {q_up_series_in, q_up_series_in != NULL ? nr * nt * sizeof(float) : 0u},
    };
    hyd_ptr_range outs[3] = {
        {y_out, nb},
        {q_out, nb},
        {reach_stats_out,
         reach_stats_out != NULL
             ? nr * BM_HYDRO_SV_STATS_STRIDE * sizeof(float)
             : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 7u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_hydro_cpu_saint_venant_range(
        y_in, q_in, reach_cfg_in, s0_in, manning_in, b_width_in, q_up_series_in,
        y_out, q_out, reach_stats_out, params, 0u, (uint32_t)nr,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nr;
        info->iters_used = params->n_steps;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, nr * nc);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3: Batched 1D Vertical Richards Equation (CPU NEON)
// ===========================================================================

static inline void vgm_eval(float psi, float th_r, float th_s, float alpha,
                            float n_vg, float m_vg, float k_sat, float *th_out,
                            float *cap_out, float *k_out)
{
    if (psi >= 0.0f) {
        *th_out = th_s;
        *cap_out = 0.0f;
        *k_out = k_sat;
        return;
    }
    float a = alpha * (-psi);
    if (a <= 0.0f) {
        *th_out = th_s;
        *cap_out = 0.0f;
        *k_out = k_sat;
        return;
    }
    float lna = logf(a);
    float u_log = n_vg * lna;
    float se, cap, k_rel;
    if (u_log > 60.0f) {
        float se_log = -m_vg * u_log;
        se = se_log < -85.0f ? 0.0f : expf(se_log);
        float c_log = se_log - lna;
        cap = (c_log < -85.0f)
                  ? 0.0f
                  : (th_s - th_r) * alpha * (n_vg - 1.0f) * expf(c_log);
        float v = u_log > 85.0f ? 0.0f : expf(-u_log);
        float br = m_vg * v * (1.0f + 0.5f * (1.0f - m_vg) * v);
        k_rel = sqrtf(se) * br * br;
    } else if (u_log < -30.0f) {
        float u = expf(u_log);
        se = 1.0f - m_vg * u;
        float anm1_log = (n_vg - 1.0f) * lna;
        float anm1 = anm1_log < -85.0f ? 0.0f : expf(anm1_log);
        cap = (th_s - th_r) * alpha * (n_vg - 1.0f) * se * anm1;
        float um = expf(m_vg * u_log);
        float br = 1.0f - um;
        k_rel = sqrtf(se) * br * br;
    } else {
        float u = expf(u_log);
        float opu = 1.0f + u;
        float log_opu = log1pf(u);
        se = expf(-m_vg * log_opu);
        float anm1 = u / a;
        cap = ((th_s - th_r) * alpha * (n_vg - 1.0f) * se * anm1) / opu;
        float br;
        if (u > 1.0e4f) {
            float v = 1.0f / opu;
            br = -expm1f(m_vg * log1pf(-v));
        } else {
            br = 1.0f - expf(m_vg * (u_log - log_opu));
        }
        k_rel = sqrtf(se) * br * br;
    }
    if (se < 0.0f) se = 0.0f;
    if (se > 1.0f) se = 1.0f;
    if (cap < 0.0f) cap = 0.0f;
    if (k_rel < 0.0f) k_rel = 0.0f;
    if (k_rel > 1.0f) k_rel = 1.0f;
    *th_out = th_r + (th_s - th_r) * se;
    *cap_out = cap;
    *k_out = k_sat * k_rel;
}

static inline float richards_face_k(float k0, float k1, int geom_mean)
{
    if (geom_mean) {
        if (k0 <= 0.0f || k1 <= 0.0f) return 0.0f;
        return sqrtf(k0) * sqrtf(k1);
    }
    return 0.5f * (k0 + k1);
}

typedef struct richards_range_ctx {
    const float *psi_in, *cfg_in, *root_in;
    float *psi_out, *theta_out, *bal_out;
    uint32_t c0, c1, n_layers, n_steps, max_picard, top_bc, bot_bc, parts;
    float dz, dt, tol, storage_ss;
    int geom_mean, fixed_picard, need_met;
    _Atomic uint32_t st_flags;
    double tot_p[BM_HYDRO_MAX_THREADS];
    double aux_p[BM_HYDRO_MAX_THREADS];
    double sc_p[BM_HYDRO_MAX_THREADS];
    double ss_p[BM_HYDRO_MAX_THREADS];
    double pk_p[BM_HYDRO_MAX_THREADS];
    uint32_t it_p[BM_HYDRO_MAX_THREADS];
} richards_range_ctx;

static void richards_range_worker(void *vctx, uint32_t pid)
{
    richards_range_ctx *c = (richards_range_ctx *)vctx;
    const uint32_t nc = c->c1 - c->c0;
    const uint32_t lo = c->c0 + (uint32_t)(((uint64_t)nc * pid) / c->parts);
    const uint32_t hi =
        c->c0 + (uint32_t)(((uint64_t)nc * (pid + 1u)) / c->parts);
    const uint32_t N = c->n_layers, Nt = c->n_steps;
    const float dz = c->dz, dt = c->dt, dz2 = dz * dz;

    int sc_slot = -1;
    // Per-worker workspace: psi[N], psi_n[N], th_n[N], th[N], cap[N], kv[N],
    //                       c_prime[N], rhs[N]
    float *ws =
        (float *)hyd_scratch_alloc((size_t)N * 8u * sizeof(float), &sc_slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->st_flags, HYD_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    float *psi = ws;
    float *psi_n = psi + N;
    float *th_n = psi_n + N;
    float *th = th_n + N;
    float *cap = th + N;
    float *kv = cap + N;
    float *cp = kv + N;
    float *rp = cp + N;

    uint32_t lflags = 0u, max_it_used = 0u;
    double ltot = 0.0, laux = 0.0, lsc = 0.0, lss = 0.0, lpk = 0.0;

    for (uint32_t col = lo; col < hi; col++) {
        const float *cfg = c->cfg_in + (size_t)col * BM_HYDRO_RICHARDS_CFG_STRIDE;
        const float th_r = cfg[0], th_s = cfg[1], alpha = cfg[2], n_vg = cfg[3];
        const float k_sat = cfg[4], psi_top = cfg[5], psi_bot = cfg[6],
                    q_top = cfg[7];
        uint32_t cerr = 0u;
        for (uint32_t k = 0u; k < BM_HYDRO_RICHARDS_CFG_STRIDE; k++) {
            if (!isfinite(cfg[k])) cerr |= HYD_ST_NONFINITE;
        }
        if (cerr == 0u) {
            if (th_r < 0.0f || th_s <= th_r || th_s > 1.0f || alpha <= 0.0f ||
                n_vg <= 1.01f || n_vg > 20.0f || k_sat <= 0.0f ||
                !f32_pos_derived_ok(alpha) || !f32_pos_derived_ok(k_sat) ||
                !isfinite(k_sat / dz2)) {
                cerr |= HYD_ST_RANGE;
            }
        }
        const size_t base = (size_t)col * N;
        const float *p_in = c->psi_in + base;
        const float *rt_in = c->root_in != NULL ? c->root_in + base : NULL;
        for (uint32_t k = 0u; k < N; k++) {
            if (!isfinite(p_in[k])) cerr |= HYD_ST_NONFINITE;
            if (rt_in != NULL) {
                if (!isfinite(rt_in[k])) cerr |= HYD_ST_NONFINITE;
                else if (rt_in[k] < 0.0f) cerr |= HYD_ST_RANGE;
            }
        }
        if (cerr != 0u) {
            lflags |= cerr;
            continue;
        }

        const float m_vg = 1.0f - (1.0f / n_vg);
        float th_top_bc = th_s, cap_top_bc = 0.0f, k_top_bc = k_sat;
        float th_bot_bc = th_s, cap_bot_bc = 0.0f, k_bot_bc = k_sat;
        if (c->top_bc == BM_HYDRO_RICHARDS_TOP_DIRICHLET) {
            vgm_eval(psi_top, th_r, th_s, alpha, n_vg, m_vg, k_sat, &th_top_bc,
                     &cap_top_bc, &k_top_bc);
        }
        if (c->bot_bc == BM_HYDRO_RICHARDS_BOT_DIRICHLET) {
            vgm_eval(psi_bot, th_r, th_s, alpha, n_vg, m_vg, k_sat, &th_bot_bc,
                     &cap_bot_bc, &k_bot_bc);
        }

        double stor_init = 0.0;
        for (uint32_t k = 0u; k < N; k++) {
            psi[k] = p_in[k];
            float tk, ck, kk;
            vgm_eval(psi[k], th_r, th_s, alpha, n_vg, m_vg, k_sat, &tk, &ck,
                     &kk);
            th[k] = tk;
            stor_init += (double)tk * (double)dz;
        }

        double cum_infil = 0.0, cum_drain = 0.0, cum_root = 0.0;
        uint32_t col_picard_tot = 0u;

        for (uint32_t step = 0u; step < Nt; step++) {
            for (uint32_t k = 0u; k < N; k++) {
                psi_n[k] = psi[k];
                th_n[k] = th[k];
            }
            uint32_t it_done = 0u;
            for (uint32_t it = 0u; it < c->max_picard; it++) {
                it_done = it + 1u;
                for (uint32_t k = 0u; k < N; k++) {
                    vgm_eval(psi[k], th_r, th_s, alpha, n_vg, m_vg, k_sat,
                             &th[k], &cap[k], &kv[k]);
                }

                // Assemble tridiagonal system & forward Thomas sweep
                float prev_c = 0.0f, prev_r = 0.0f;
                for (uint32_t k = 0u; k < N; k++) {
                    float a_k = 0.0f, c_k = 0.0f, d_k = (cap[k] + c->storage_ss) / dt;
                    float q_bot_f = 0.0f, q_top_f = 0.0f;

                    if (k == 0u) {
                        if (c->bot_bc == BM_HYDRO_RICHARDS_BOT_DIRICHLET) {
                            float kb = richards_face_k(k_bot_bc, kv[0],
                                                       c->geom_mean);
                            q_bot_f = kb * ((psi[0] - psi_bot) / (0.5f * dz) + 1.0f);
                            d_k += (2.0f * kb) / dz2;
                        } else if (c->bot_bc ==
                                   BM_HYDRO_RICHARDS_BOT_FREE_DRAINAGE) {
                            q_bot_f = kv[0];
                        } else {
                            q_bot_f = 0.0f;
                        }
                    } else {
                        float km =
                            richards_face_k(kv[k - 1u], kv[k], c->geom_mean);
                        q_bot_f = km * ((psi[k] - psi[k - 1u]) / dz + 1.0f);
                        a_k = -km / dz2;
                        d_k += km / dz2;
                    }

                    if (k + 1u == N) {
                        if (c->top_bc == BM_HYDRO_RICHARDS_TOP_DIRICHLET) {
                            float kt = richards_face_k(kv[N - 1u], k_top_bc,
                                                       c->geom_mean);
                            q_top_f =
                                kt * ((psi_top - psi[N - 1u]) / (0.5f * dz) + 1.0f);
                            d_k += (2.0f * kt) / dz2;
                        } else {
                            q_top_f = q_top;
                        }
                    } else {
                        float kp =
                            richards_face_k(kv[k], kv[k + 1u], c->geom_mean);
                        q_top_f = kp * ((psi[k + 1u] - psi[k]) / dz + 1.0f);
                        c_k = -kp / dz2;
                        d_k += kp / dz2;
                    }

                    float sink = rt_in != NULL ? rt_in[k] : 0.0f;
                    float res = (q_top_f - q_bot_f) / dz -
                                (th[k] - th_n[k]) / dt -
                                (c->storage_ss * (psi[k] - psi_n[k])) / dt -
                                sink;

                    float denom = d_k - a_k * prev_c;
                    if (denom <= 0.0f) denom = 1.0e-20f;
                    float new_c = c_k / denom;
                    float new_r = (res - a_k * prev_r) / denom;
                    cp[k] = new_c;
                    rp[k] = new_r;
                    prev_c = new_c;
                    prev_r = new_r;
                }

                // Back-substitution
                float max_dpsi = 0.0f;
                float d_next = 0.0f;
                for (int ki = (int)N - 1; ki >= 0; ki--) {
                    uint32_t k = (uint32_t)ki;
                    float dp = rp[k] - cp[k] * d_next;
                    d_next = dp;
                    float np = psi[k] + dp;
                    if (!isfinite(np)) {
                        cerr |= HYD_ST_NONFINITE;
                        break;
                    }
                    psi[k] = np;
                    float adp = fabsf(dp);
                    if (adp > max_dpsi) max_dpsi = adp;
                }
                if (cerr != 0u) break;
                if (!c->fixed_picard && max_dpsi <= c->tol) break;
            }
            if (cerr != 0u) break;
            col_picard_tot += it_done;

            // Update converged theta & accumulate exact boundary fluxes
            for (uint32_t k = 0u; k < N; k++) {
                vgm_eval(psi[k], th_r, th_s, alpha, n_vg, m_vg, k_sat, &th[k],
                         &cap[k], &kv[k]);
                if (rt_in != NULL) {
                    cum_root += (double)rt_in[k] * (double)dz * (double)dt;
                }
            }
            float q_top_end;
            if (c->top_bc == BM_HYDRO_RICHARDS_TOP_DIRICHLET) {
                float kt = richards_face_k(kv[N - 1u], k_top_bc, c->geom_mean);
                q_top_end =
                    kt * ((psi_top - psi[N - 1u]) / (0.5f * dz) + 1.0f);
            } else {
                q_top_end = q_top;
            }
            float q_bot_end;
            if (c->bot_bc == BM_HYDRO_RICHARDS_BOT_DIRICHLET) {
                float kb = richards_face_k(k_bot_bc, kv[0], c->geom_mean);
                q_bot_end = kb * ((psi[0] - psi_bot) / (0.5f * dz) + 1.0f);
            } else if (c->bot_bc == BM_HYDRO_RICHARDS_BOT_FREE_DRAINAGE) {
                q_bot_end = kv[0];
            } else {
                q_bot_end = 0.0f;
            }
            cum_infil += (double)q_top_end * (double)dt;
            cum_drain += (double)q_bot_end * (double)dt;
        }

        if (cerr != 0u) {
            lflags |= cerr;
            continue;
        }
        if (col_picard_tot > max_it_used) max_it_used = col_picard_tot;

        float *po = c->psi_out + base;
        float *to = c->theta_out + base;
        double stor_fin = 0.0;
        for (uint32_t k = 0u; k < N; k++) {
            po[k] = psi[k];
            to[k] = th[k];
            stor_fin += (double)th[k] * (double)dz;
            if (c->need_met) {
                ssq_add(&lsc, &lss, (double)th[k]);
                if ((double)th[k] > lpk) lpk = (double)th[k];
            }
        }
        double d_stor = stor_fin - stor_init;
        double net_flux = cum_infil - cum_drain - cum_root;
        double merr = d_stor - net_flux;
        double mrel = fabs(merr) /
                      (fabs(stor_init) + fabs(cum_infil) + fabs(cum_drain) +
                       1.0e-12);
        if (c->bal_out != NULL) {
            float *bo = c->bal_out + (size_t)col * BM_HYDRO_RICHARDS_BAL_STRIDE;
            bo[0] = (float)stor_init;
            bo[1] = (float)stor_fin;
            bo[2] = (float)cum_infil;
            bo[3] = (float)cum_drain;
            bo[4] = (float)cum_root;
            bo[5] = (float)merr;
            bo[6] = (float)mrel;
            bo[7] = (float)col_picard_tot;
        }
        if (c->need_met) {
            ltot += stor_fin;
            if (mrel > laux) laux = mrel;
        }
    }

    hyd_scratch_free(ws, sc_slot);
    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
    c->tot_p[pid] = ltot;
    c->aux_p[pid] = laux;
    c->sc_p[pid] = lsc;
    c->ss_p[pid] = lss;
    c->pk_p[pid] = lpk;
    c->it_p[pid] = max_it_used;
}

HYD_HIDDEN bm_status bm_hydro_cpu_richards_range(
    const float *psi_in, const float *soil_cfg_in, const float *root_sink_in,
    float *psi_out, float *theta_out, float *col_balance_out,
    const bm_hydro_richards_params *params, uint32_t c0, uint32_t c1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *it_out)
{
    if (c0 >= c1) return BM_OK;
    const uint32_t nc = c1 - c0;
    const uint32_t parts = resolve_threads(params->threads, nc, 1u);
    richards_range_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.psi_in = psi_in;
    ctx.cfg_in = soil_cfg_in;
    ctx.root_in = root_sink_in;
    ctx.psi_out = psi_out;
    ctx.theta_out = theta_out;
    ctx.bal_out = col_balance_out;
    ctx.c0 = c0;
    ctx.c1 = c1;
    ctx.n_layers = params->n_layers;
    ctx.n_steps = params->n_steps;
    ctx.max_picard = params->max_picard == 0u ? 8u : params->max_picard;
    ctx.top_bc = params->top_bc;
    ctx.bot_bc = params->bot_bc;
    ctx.parts = parts;
    ctx.dz = params->dz;
    ctx.dt = params->dt;
    ctx.tol = params->tol == 0.0f ? 1.0e-5f : params->tol;
    ctx.storage_ss = params->storage_ss;
    ctx.geom_mean = (params->flags & BM_HYDRO_RICHARDS_FLAG_GEOM_MEAN) != 0u;
    ctx.fixed_picard =
        (params->flags & BM_HYDRO_RICHARDS_FLAG_FIXED_PICARD) != 0u;
    ctx.need_met = (tot_out != NULL);
    atomic_init(&ctx.st_flags, 0u);

    if (parts > 1u) bm_sme_pool_run(richards_range_worker, &ctx, parts);
    else richards_range_worker(&ctx, 0u);

    uint32_t rf = atomic_load_explicit(&ctx.st_flags, memory_order_relaxed);
    if (rf != 0u) return flags_to_status(rf);

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t mit = 0u;
        for (uint32_t i = 0u; i < parts; i++) {
            tot += ctx.tot_p[i];
            if (ctx.aux_p[i] > aux) aux = ctx.aux_p[i];
            ssq_merge(&sc, &ss, ctx.sc_p[i], ctx.ss_p[i]);
            if (ctx.pk_p[i] > pk) pk = ctx.pk_p[i];
            if (ctx.it_p[i] > mit) mit = ctx.it_p[i];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
        if (it_out != NULL) *it_out = mit;
    }
    return BM_OK;
}

bm_status bm_cpu_hydro_richards_f32(const float *psi_in,
                                    const float *soil_cfg_in,
                                    const float *root_sink_in, float *psi_out,
                                    float *theta_out, float *col_balance_out,
                                    const bm_hydro_richards_params *params,
                                    bm_hydro_info *info)
{
    bm_status st = bm_hydro_richards_params_check(params);
    if (st != BM_OK) return st;
    if (psi_in == NULL || soil_cfg_in == NULL || psi_out == NULL ||
        theta_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nc = params->n_cols, nl = params->n_layers;
    const size_t nb = nc * nl * sizeof(float);
    hyd_ptr_range ins[3] = {
        {psi_in, nb},
        {soil_cfg_in, nc * BM_HYDRO_RICHARDS_CFG_STRIDE * sizeof(float)},
        {root_sink_in, root_sink_in != NULL ? nb : 0u},
    };
    hyd_ptr_range outs[3] = {
        {psi_out, nb},
        {theta_out, nb},
        {col_balance_out,
         col_balance_out != NULL
             ? nc * BM_HYDRO_RICHARDS_BAL_STRIDE * sizeof(float)
             : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t mit = 0u;
    st = bm_hydro_cpu_richards_range(
        psi_in, soil_cfg_in, root_sink_in, psi_out, theta_out, col_balance_out,
        params, 0u, (uint32_t)nc, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL,
        info != NULL ? &mit : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nc;
        info->iters_used = mit;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, nc * nl);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4: 2D Unconfined Dupuit-Boussinesq & Confined Aquifer Solver (CPU)
// ===========================================================================

typedef struct aq_worker_ctx {
    uint32_t nx, ny, parts, color;
    float idx2, idy2, s_dt, omega, h_min_sat;
    int unconfined;
    const float *tk, *zb, *bc, *rc, *rs, *src_w, *h_prev, *h_init;
    const float *tx, *ty, *diag, *inv_diag, *rhs;
    const float *p_vec, *ap_vec;
    float *h, *r_vec, *z_vec, *p_mut, *ap_mut;
    float *tx_mut, *ty_mut, *diag_mut, *inv_diag_mut, *rhs_mut;
    float alpha, beta;
    _Atomic uint32_t nonfin;
    double dot0[BM_HYDRO_MAX_THREADS];
    double dot1[BM_HYDRO_MAX_THREADS];
} aq_worker_ctx;

// Build face transmissivities tx[ny][nx] (east face i+1/2), ty[ny][nx]
// (north face j+1/2), diagonal, inverse diagonal, and RHS for current h.
static void aq_build_mat_worker(void *vctx, uint32_t pid)
{
    aq_worker_ctx *c = (aq_worker_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);
    uint32_t lbad = 0u;
    for (uint32_t j = j0; j < j1; j++) {
        const size_t row = (size_t)j * nx;
        for (uint32_t i = 0u; i < nx; i++) {
            const size_t idx = row + i;
            float kc = c->tk[idx];
            float bc_s = 1.0f;
            if (c->unconfined) {
                float zc = c->zb != NULL ? c->zb[idx] : 0.0f;
                bc_s = fmaxf(c->h[idx] - zc, c->h_min_sat);
            }
            if (i + 1u < nx) {
                float kr = c->tk[idx + 1u];
                float kh = hyd_harm2(kc, kr);
                float br = 1.0f;
                if (c->unconfined) {
                    float zr = c->zb != NULL ? c->zb[idx + 1u] : 0.0f;
                    br = fmaxf(c->h[idx + 1u] - zr, c->h_min_sat);
                }
                float bavg = c->unconfined ? 0.5f * (bc_s + br) : 1.0f;
                float tv = kh * bavg * c->idx2;
                if (!isfinite(tv)) { lbad = 1u; tv = 0.0f; }
                c->tx_mut[idx] = tv;
            } else {
                c->tx_mut[idx] = 0.0f;
            }
            if (j + 1u < ny) {
                size_t tidx = idx + nx;
                float kt = c->tk[tidx];
                float kh = hyd_harm2(kc, kt);
                float bt = 1.0f;
                if (c->unconfined) {
                    float zt = c->zb != NULL ? c->zb[tidx] : 0.0f;
                    bt = fmaxf(c->h[tidx] - zt, c->h_min_sat);
                }
                float bavg = c->unconfined ? 0.5f * (bc_s + bt) : 1.0f;
                float tv = kh * bavg * c->idy2;
                if (!isfinite(tv)) { lbad = 1u; tv = 0.0f; }
                c->ty_mut[idx] = tv;
            } else {
                c->ty_mut[idx] = 0.0f;
            }
        }
    }
    if (lbad != 0u) {
        atomic_fetch_or_explicit(&c->nonfin, 1u, memory_order_relaxed);
    }
}

static void aq_build_diag_rhs_worker(void *vctx, uint32_t pid)
{
    aq_worker_ctx *c = (aq_worker_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);
    uint32_t lbad = 0u;
    for (uint32_t j = j0; j < j1; j++) {
        const size_t row = (size_t)j * nx;
        for (uint32_t i = 0u; i < nx; i++) {
            const size_t idx = row + i;
            if (c->bc != NULL && c->bc[idx] > 0.5f) {
                c->diag_mut[idx] = 1.0f;
                c->inv_diag_mut[idx] = 1.0f;
                c->rhs_mut[idx] = c->h_init[idx];
                continue;
            }
            float tW = i > 0u ? c->tx[idx - 1u] : 0.0f;
            float tE = i + 1u < nx ? c->tx[idx] : 0.0f;
            float tS = j > 0u ? c->ty[idx - nx] : 0.0f;
            float tN = j + 1u < ny ? c->ty[idx] : 0.0f;
            float cr = c->rc != NULL ? c->rc[idx] : 0.0f;
            float d = tW + tE + tS + tN + c->s_dt + cr;
            if (d <= 0.0f) d = 1.0e-20f;
            float inv_d = 1.0f / d;
            if (!isfinite(d) || !(inv_d >= FLT_MIN) || !isfinite(inv_d)) {
                lbad = 1u;
                d = 1.0f;
                inv_d = 1.0f;
            }
            c->diag_mut[idx] = d;
            c->inv_diag_mut[idx] = inv_d;
            float b = (c->src_w != NULL ? c->src_w[idx] : 0.0f) +
                      c->s_dt * c->h_prev[idx] +
                      (cr > 0.0f ? cr * c->rs[idx] : 0.0f);
            // Move Dirichlet neighbors into RHS so matrix A is symmetric SPD!
            if (i > 0u && c->bc != NULL && c->bc[idx - 1u] > 0.5f) {
                b += tW * c->h_init[idx - 1u];
            }
            if (i + 1u < nx && c->bc != NULL && c->bc[idx + 1u] > 0.5f) {
                b += tE * c->h_init[idx + 1u];
            }
            if (j > 0u && c->bc != NULL && c->bc[idx - nx] > 0.5f) {
                b += tS * c->h_init[idx - nx];
            }
            if (j + 1u < ny && c->bc != NULL && c->bc[idx + nx] > 0.5f) {
                b += tN * c->h_init[idx + nx];
            }
            if (!isfinite(b)) { lbad = 1u; b = 0.0f; }
            c->rhs_mut[idx] = b;
        }
    }
    if (lbad != 0u) {
        atomic_fetch_or_explicit(&c->nonfin, 1u, memory_order_relaxed);
    }
}

static void aq_spmv_dot_worker(void *vctx, uint32_t pid)
{
    aq_worker_ctx *c = (aq_worker_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);
    double pap = 0.0;
    for (uint32_t j = j0; j < j1; j++) {
        const size_t row = (size_t)j * nx;
        for (uint32_t i = 0u; i < nx; i++) {
            const size_t idx = row + i;
            if (c->bc != NULL && c->bc[idx] > 0.5f) {
                c->ap_mut[idx] = c->p_vec[idx];
                pap += (double)c->p_vec[idx] * (double)c->p_vec[idx];
                continue;
            }
            float val = c->diag[idx] * c->p_vec[idx];
            if (i > 0u && !(c->bc != NULL && c->bc[idx - 1u] > 0.5f)) {
                val -= c->tx[idx - 1u] * c->p_vec[idx - 1u];
            }
            if (i + 1u < nx && !(c->bc != NULL && c->bc[idx + 1u] > 0.5f)) {
                val -= c->tx[idx] * c->p_vec[idx + 1u];
            }
            if (j > 0u && !(c->bc != NULL && c->bc[idx - nx] > 0.5f)) {
                val -= c->ty[idx - nx] * c->p_vec[idx - nx];
            }
            if (j + 1u < ny && !(c->bc != NULL && c->bc[idx + nx] > 0.5f)) {
                val -= c->ty[idx] * c->p_vec[idx + nx];
            }
            c->ap_mut[idx] = val;
            pap += (double)c->p_vec[idx] * (double)val;
        }
    }
    c->dot0[pid] = pap;
}

static void aq_pcg_init_worker(void *vctx, uint32_t pid)
{
    aq_worker_ctx *c = (aq_worker_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);
    double rz = 0.0, rr = 0.0;
    for (uint32_t j = j0; j < j1; j++) {
        const size_t row = (size_t)j * nx;
        for (uint32_t i = 0u; i < nx; i++) {
            const size_t idx = row + i;
            if (c->bc != NULL && c->bc[idx] > 0.5f) {
                c->h[idx] = c->h_init[idx];
                c->r_vec[idx] = 0.0f;
                c->z_vec[idx] = 0.0f;
                c->p_mut[idx] = 0.0f;
                continue;
            }
            float ah = c->diag[idx] * c->h[idx];
            if (i > 0u && !(c->bc != NULL && c->bc[idx - 1u] > 0.5f)) {
                ah -= c->tx[idx - 1u] * c->h[idx - 1u];
            }
            if (i + 1u < nx && !(c->bc != NULL && c->bc[idx + 1u] > 0.5f)) {
                ah -= c->tx[idx] * c->h[idx + 1u];
            }
            if (j > 0u && !(c->bc != NULL && c->bc[idx - nx] > 0.5f)) {
                ah -= c->ty[idx - nx] * c->h[idx - nx];
            }
            if (j + 1u < ny && !(c->bc != NULL && c->bc[idx + nx] > 0.5f)) {
                ah -= c->ty[idx] * c->h[idx + nx];
            }
            float rv = c->rhs[idx] - ah;
            float zv = rv * c->inv_diag[idx];
            c->r_vec[idx] = rv;
            c->z_vec[idx] = zv;
            c->p_mut[idx] = zv;
            rz += (double)rv * (double)zv;
            rr += (double)rv * (double)rv;
        }
    }
    c->dot0[pid] = rz;
    c->dot1[pid] = rr;
}

static void aq_pcg_upd_worker(void *vctx, uint32_t pid)
{
    aq_worker_ctx *c = (aq_worker_ctx *)vctx;
    const size_t n = (size_t)c->nx * c->ny;
    const size_t i0 = (n * pid) / c->parts;
    const size_t i1 = (n * (pid + 1u)) / c->parts;
    const float al = c->alpha;
    double rz = 0.0, rr = 0.0;
    size_t i = i0;
    float32x4_t val = vdupq_n_f32(al);
    for (; i + 4u <= i1; i += 4u) {
        float32x4_t vh = vld1q_f32(c->h + i);
        float32x4_t vp = vld1q_f32(c->p_vec + i);
        float32x4_t vr = vld1q_f32(c->r_vec + i);
        float32x4_t vap = vld1q_f32(c->ap_vec + i);
        float32x4_t vid = vld1q_f32(c->inv_diag + i);
        vh = vfmaq_f32(vh, val, vp);
        vr = vfmsq_f32(vr, val, vap);
        float32x4_t vz = vmulq_f32(vr, vid);
        vst1q_f32(c->h + i, vh);
        vst1q_f32(c->r_vec + i, vr);
        vst1q_f32(c->z_vec + i, vz);
        float tr[4], tz[4];
        vst1q_f32(tr, vr);
        vst1q_f32(tz, vz);
        for (int k = 0; k < 4; k++) {
            rz += (double)tr[k] * (double)tz[k];
            rr += (double)tr[k] * (double)tr[k];
        }
    }
    for (; i < i1; i++) {
        c->h[i] += al * c->p_vec[i];
        float rv = c->r_vec[i] - al * c->ap_vec[i];
        float zv = rv * c->inv_diag[i];
        c->r_vec[i] = rv;
        c->z_vec[i] = zv;
        rz += (double)rv * (double)zv;
        rr += (double)rv * (double)rv;
    }
    c->dot0[pid] = rz;
    c->dot1[pid] = rr;
}

static void aq_pcg_pupd_worker(void *vctx, uint32_t pid)
{
    aq_worker_ctx *c = (aq_worker_ctx *)vctx;
    const size_t n = (size_t)c->nx * c->ny;
    const size_t i0 = (n * pid) / c->parts;
    const size_t i1 = (n * (pid + 1u)) / c->parts;
    const float be = c->beta;
    size_t i = i0;
    float32x4_t vbe = vdupq_n_f32(be);
    for (; i + 4u <= i1; i += 4u) {
        float32x4_t vz = vld1q_f32(c->z_vec + i);
        float32x4_t vp = vld1q_f32(c->p_mut + i);
        vst1q_f32(c->p_mut + i, vfmaq_f32(vz, vbe, vp));
    }
    for (; i < i1; i++) {
        c->p_mut[i] = c->z_vec[i] + be * c->p_mut[i];
    }
}

static void aq_rbsor_worker(void *vctx, uint32_t pid)
{
    aq_worker_ctx *c = (aq_worker_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);
    const float w = c->omega;
    for (uint32_t j = j0; j < j1; j++) {
        const size_t row = (size_t)j * nx;
        uint32_t i_start = ((j + c->color) & 1u);
        for (uint32_t i = i_start; i < nx; i += 2u) {
            const size_t idx = row + i;
            if (c->bc != NULL && c->bc[idx] > 0.5f) {
                c->h[idx] = c->h_init[idx];
                continue;
            }
            float num = c->rhs[idx];
            if (i > 0u && !(c->bc != NULL && c->bc[idx - 1u] > 0.5f)) {
                num += c->tx[idx - 1u] * c->h[idx - 1u];
            }
            if (i + 1u < nx && !(c->bc != NULL && c->bc[idx + 1u] > 0.5f)) {
                num += c->tx[idx] * c->h[idx + 1u];
            }
            if (j > 0u && !(c->bc != NULL && c->bc[idx - nx] > 0.5f)) {
                num += c->ty[idx - nx] * c->h[idx - nx];
            }
            if (j + 1u < ny && !(c->bc != NULL && c->bc[idx + nx] > 0.5f)) {
                num += c->ty[idx] * c->h[idx + nx];
            }
            float gs = num * c->inv_diag[idx];
            c->h[idx] = c->h[idx] + w * (gs - c->h[idx]);
        }
    }
}

bm_status bm_cpu_hydro_aquifer_f32(
    const float *h_init_in, const float *trans_k_in, const float *zb_in,
    const float *source_w_in, const float *bc_mask_in, const float *riv_cond_in,
    const float *riv_stage_in, float *h_out, float *qx_out, float *qy_out,
    float *aq_summary_out, const bm_hydro_aquifer_params *params,
    bm_hydro_info *info)
{
    bm_status st = bm_hydro_aquifer_params_check(params);
    if (st != BM_OK) return st;
    if (h_init_in == NULL || trans_k_in == NULL || h_out == NULL) {
        return BM_ERR_ARG;
    }
    if (riv_cond_in != NULL && riv_stage_in == NULL) return BM_ERR_ARG;

    const uint32_t nx = params->nx, ny = params->ny;
    const size_t n = (size_t)nx * ny;
    const size_t nb = n * sizeof(float);
    hyd_ptr_range ins[7] = {
        {h_init_in, nb},
        {trans_k_in, nb},
        {zb_in, zb_in != NULL ? nb : 0u},
        {source_w_in, source_w_in != NULL ? nb : 0u},
        {bc_mask_in, bc_mask_in != NULL ? nb : 0u},
        {riv_cond_in, riv_cond_in != NULL ? nb : 0u},
        {riv_stage_in, riv_stage_in != NULL ? nb : 0u},
    };
    hyd_ptr_range outs[4] = {
        {h_out, nb},
        {qx_out, qx_out != NULL ? nb : 0u},
        {qy_out, qy_out != NULL ? nb : 0u},
        {aq_summary_out,
         aq_summary_out != NULL ? BM_HYDRO_AQUIFER_SUM_STRIDE * sizeof(float)
                                : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 7u)) return BM_ERR_ARG;

    // Strict NONFINITE > RANGE validation
    uint32_t vflags = 0u;
    for (size_t i = 0u; i < n; i++) {
        float hv = h_init_in[i], kv = trans_k_in[i];
        if (!isfinite(hv) || !isfinite(kv)) vflags |= HYD_ST_NONFINITE;
        else if (kv <= 0.0f || !f32_pos_derived_ok(kv)) vflags |= HYD_ST_RANGE;
        if (zb_in != NULL && !isfinite(zb_in[i])) vflags |= HYD_ST_NONFINITE;
        if (source_w_in != NULL && !isfinite(source_w_in[i])) {
            vflags |= HYD_ST_NONFINITE;
        }
        if (bc_mask_in != NULL && !isfinite(bc_mask_in[i])) {
            vflags |= HYD_ST_NONFINITE;
        }
        if (riv_cond_in != NULL) {
            float rc = riv_cond_in[i];
            if (!isfinite(rc)) vflags |= HYD_ST_NONFINITE;
            else if (rc < 0.0f) vflags |= HYD_ST_RANGE;
        }
        if (riv_stage_in != NULL && !isfinite(riv_stage_in[i])) {
            vflags |= HYD_ST_NONFINITE;
        }
    }
    if (vflags != 0u) return flags_to_status(vflags);

    const int unconfined = (params->flags & BM_HYDRO_AQUIFER_FLAG_UNCONFINED) != 0u;
    const int steady = (params->flags & BM_HYDRO_AQUIFER_FLAG_STEADY) != 0u ||
                       params->storage_s == 0.0f || params->dt == 0.0f;
    const int use_sor = (params->flags & BM_HYDRO_AQUIFER_FLAG_RB_SOR) != 0u;
    const int fixed_it =
        (params->flags & BM_HYDRO_AQUIFER_FLAG_FIXED_ITERS) != 0u;
    const uint32_t n_steps = steady ? 1u : params->n_steps;
    const uint32_t max_it = params->n_iters == 0u ? 128u : params->n_iters;
    const uint32_t n_pic =
        unconfined ? (params->n_picard == 0u ? 8u : params->n_picard) : 1u;
    const float h_min_sat =
        params->h_min_sat == 0.0f ? 1.0e-3f : params->h_min_sat;
    const float omega = params->omega_sor == 0.0f ? 1.65f : params->omega_sor;
    const float tol = params->tol == 0.0f ? 1.0e-6f : params->tol;
    const float s_dt = steady ? 0.0f : (params->storage_s / params->dt);

    // Scratch: tx, ty, diag, inv_diag, rhs, h_prev, [r, z, p, ap if PCG]
    const size_t n_sc = use_sor ? 6u : 10u;
    if ((uint64_t)n_sc * nb > HYD_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    int sc_slot = -1;
    float *sc = (float *)hyd_scratch_alloc(n_sc * nb, &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    float *tx = sc;
    float *ty = tx + n;
    float *diag = ty + n;
    float *inv_diag = diag + n;
    float *rhs = inv_diag + n;
    float *h_prev = rhs + n;
    float *r_vec = use_sor ? NULL : h_prev + n;
    float *z_vec = use_sor ? NULL : r_vec + n;
    float *p_vec = use_sor ? NULL : z_vec + n;
    float *ap_vec = use_sor ? NULL : p_vec + n;

    memcpy(h_out, h_init_in, nb);
    memcpy(h_prev, h_init_in, nb);

    uint32_t parts = resolve_threads(params->threads, ny, 8u);
    aq_worker_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.nx = nx;
    ctx.ny = ny;
    ctx.parts = parts;
    ctx.idx2 = (1.0f / params->dx) / params->dx;
    ctx.idy2 = (1.0f / params->dy) / params->dy;
    ctx.s_dt = s_dt;
    ctx.omega = omega;
    ctx.h_min_sat = h_min_sat;
    ctx.unconfined = unconfined;
    ctx.tk = trans_k_in;
    ctx.zb = zb_in;
    ctx.bc = bc_mask_in;
    ctx.rc = riv_cond_in;
    ctx.rs = riv_stage_in;
    ctx.src_w = source_w_in;
    ctx.h_prev = h_prev;
    ctx.h_init = h_init_in;
    ctx.tx = tx;
    ctx.ty = ty;
    ctx.diag = diag;
    ctx.inv_diag = inv_diag;
    ctx.rhs = rhs;
    ctx.p_vec = p_vec;
    ctx.ap_vec = ap_vec;
    ctx.h = h_out;
    ctx.r_vec = r_vec;
    ctx.z_vec = z_vec;
    ctx.p_mut = p_vec;
    ctx.ap_mut = ap_vec;
    ctx.tx_mut = tx;
    ctx.ty_mut = ty;
    ctx.diag_mut = diag;
    ctx.inv_diag_mut = inv_diag;
    ctx.rhs_mut = rhs;

    uint32_t total_iters = 0u;
    int nonfin = 0;

    for (uint32_t step = 0u; step < n_steps && !nonfin; step++) {
        if (step > 0u) memcpy(h_prev, h_out, nb);
        for (uint32_t pic = 0u; pic < n_pic && !nonfin; pic++) {
            if (step == 0u || unconfined) {
                if (parts > 1u) bm_sme_pool_run(aq_build_mat_worker, &ctx, parts);
                else aq_build_mat_worker(&ctx, 0u);
            }
            if (parts > 1u) bm_sme_pool_run(aq_build_diag_rhs_worker, &ctx, parts);
            else aq_build_diag_rhs_worker(&ctx, 0u);
            if (atomic_load_explicit(&ctx.nonfin, memory_order_relaxed) != 0u) {
                nonfin = 1;
                break;
            }

            if (use_sor) {
                for (uint32_t it = 0u; it < max_it; it++) {
                    ctx.color = 0u;
                    if (parts > 1u) bm_sme_pool_run(aq_rbsor_worker, &ctx, parts);
                    else aq_rbsor_worker(&ctx, 0u);
                    ctx.color = 1u;
                    if (parts > 1u) bm_sme_pool_run(aq_rbsor_worker, &ctx, parts);
                    else aq_rbsor_worker(&ctx, 0u);
                    total_iters++;
                }
            } else {
                double rhs_norm2 = 0.0;
                for (size_t i = 0u; i < n; i++) {
                    if (!(bc_mask_in != NULL && bc_mask_in[i] > 0.5f)) {
                        rhs_norm2 += (double)rhs[i] * (double)rhs[i];
                    }
                }
                double tol2 = (double)tol * (double)tol * (rhs_norm2 + 1.0e-24);

                if (parts > 1u) bm_sme_pool_run(aq_pcg_init_worker, &ctx, parts);
                else aq_pcg_init_worker(&ctx, 0u);
                double rz_old = 0.0, rr = 0.0;
                for (uint32_t t = 0u; t < parts; t++) {
                    rz_old += ctx.dot0[t];
                    rr += ctx.dot1[t];
                }

                for (uint32_t it = 0u; it < max_it; it++) {
                    if (!fixed_it && (rr <= tol2 || rz_old <= 1.0e-36)) break;
                    if (rz_old <= 0.0 || !isfinite(rz_old)) break;
                    total_iters++;
                    if (parts > 1u) bm_sme_pool_run(aq_spmv_dot_worker, &ctx, parts);
                    else aq_spmv_dot_worker(&ctx, 0u);
                    double pap = 0.0;
                    for (uint32_t t = 0u; t < parts; t++) pap += ctx.dot0[t];
                    if (pap <= 1.0e-38 || !isfinite(pap)) break;
                    double al = rz_old / pap;
                    if (!isfinite(al)) {
                        nonfin = 1;
                        break;
                    }
                    ctx.alpha = (float)al;
                    if (parts > 1u) bm_sme_pool_run(aq_pcg_upd_worker, &ctx, parts);
                    else aq_pcg_upd_worker(&ctx, 0u);
                    double rz_new = 0.0;
                    rr = 0.0;
                    for (uint32_t t = 0u; t < parts; t++) {
                        rz_new += ctx.dot0[t];
                        rr += ctx.dot1[t];
                    }
                    if (!isfinite(rz_new) || !isfinite(rr)) {
                        nonfin = 1;
                        break;
                    }
                    if (!fixed_it && rr <= tol2) break;
                    double be = rz_new / rz_old;
                    if (!isfinite(be)) break;
                    ctx.beta = (float)be;
                    if (parts > 1u) bm_sme_pool_run(aq_pcg_pupd_worker, &ctx, parts);
                    else aq_pcg_pupd_worker(&ctx, 0u);
                    rz_old = rz_new;
                }
            }
        }
    }

    if (!nonfin) {
        // Refresh final face transmissivities for exact post-solve mass budget
        // & Darcy flux outputs
        if (unconfined) {
            if (parts > 1u) bm_sme_pool_run(aq_build_mat_worker, &ctx, parts);
            else aq_build_mat_worker(&ctx, 0u);
            if (parts > 1u) bm_sme_pool_run(aq_build_diag_rhs_worker, &ctx, parts);
            else aq_build_diag_rhs_worker(&ctx, 0u);
            if (atomic_load_explicit(&ctx.nonfin, memory_order_relaxed) != 0u) {
                nonfin = 1;
            }
        }
        for (size_t i = 0u; i < n; i++) {
            if (!isfinite(h_out[i])) {
                nonfin = 1;
                break;
            }
        }
    }

    if (nonfin) {
        hyd_scratch_free(sc, sc_slot);
        return BM_ERR_NONFINITE;
    }

    // Optional Darcy flux outputs qx, qy (m^2/s)
    if (qx_out != NULL || qy_out != NULL) {
        const float dx = params->dx, dy = params->dy;
        for (uint32_t j = 0u; j < ny; j++) {
            size_t row = (size_t)j * nx;
            for (uint32_t i = 0u; i < nx; i++) {
                size_t idx = row + i;
                if (qx_out != NULL) {
                    float qL = i > 0u ? -tx[idx - 1u] * dx *
                                            (h_out[idx] - h_out[idx - 1u])
                                      : 0.0f;
                    float qR = i + 1u < nx ? -tx[idx] * dx *
                                                 (h_out[idx + 1u] - h_out[idx])
                                           : 0.0f;
                    qx_out[idx] = (i > 0u && i + 1u < nx) ? 0.5f * (qL + qR)
                                                          : (i > 0u ? qL : qR);
                }
                if (qy_out != NULL) {
                    float qB = j > 0u ? -ty[idx - nx] * dy *
                                            (h_out[idx] - h_out[idx - nx])
                                      : 0.0f;
                    float qT = j + 1u < ny ? -ty[idx] * dy *
                                                 (h_out[idx + nx] - h_out[idx])
                                           : 0.0f;
                    qy_out[idx] = (j > 0u && j + 1u < ny) ? 0.5f * (qB + qT)
                                                          : (j > 0u ? qB : qT);
                }
            }
        }
    }

    if (aq_summary_out != NULL || info != NULL) {
        double h_min = DBL_MAX, h_max = -DBL_MAX, h_pk = 0.0;
        double s_sc = 0.0, s_ss = 0.0, sum_h = 0.0;
        double res_sq = 0.0, rhs_sq = 0.0, fl_in = 0.0, fl_out = 0.0;
        const double cell_area = (double)params->dx * (double)params->dy;
        for (uint32_t j = 0u; j < ny; j++) {
            size_t row = (size_t)j * nx;
            for (uint32_t i = 0u; i < nx; i++) {
                size_t idx = row + i;
                double hv = (double)h_out[idx];
                if (hv < h_min) h_min = hv;
                if (hv > h_max) h_max = hv;
                if (fabs(hv) > h_pk) h_pk = fabs(hv);
                sum_h += hv;
                ssq_add(&s_sc, &s_ss, hv);
                if (bc_mask_in != NULL && bc_mask_in[idx] > 0.5f) continue;
                double ah = (double)diag[idx] * hv;
                if (i > 0u && !(bc_mask_in != NULL && bc_mask_in[idx - 1u] > 0.5f)) {
                    ah -= (double)tx[idx - 1u] * (double)h_out[idx - 1u];
                }
                if (i + 1u < nx && !(bc_mask_in != NULL && bc_mask_in[idx + 1u] > 0.5f)) {
                    ah -= (double)tx[idx] * (double)h_out[idx + 1u];
                }
                if (j > 0u && !(bc_mask_in != NULL && bc_mask_in[idx - nx] > 0.5f)) {
                    ah -= (double)ty[idx - nx] * (double)h_out[idx - nx];
                }
                if (j + 1u < ny && !(bc_mask_in != NULL && bc_mask_in[idx + nx] > 0.5f)) {
                    ah -= (double)ty[idx] * (double)h_out[idx + nx];
                }
                double rv = (double)rhs[idx] - ah;
                res_sq += rv * rv;
                rhs_sq += (double)rhs[idx] * (double)rhs[idx];
                double wv = source_w_in != NULL ? (double)source_w_in[idx] * cell_area : 0.0;
                if (wv >= 0.0) fl_in += wv;
                else fl_out -= wv;
            }
        }
        double rel_res = sqrt(res_sq) / (sqrt(rhs_sq) + 1.0e-12);
        double rms = ssq_rms(s_sc, s_ss, n);
        if (aq_summary_out != NULL) {
            aq_summary_out[0] = (float)h_min;
            aq_summary_out[1] = (float)h_max;
            aq_summary_out[2] = (float)rms;
            aq_summary_out[3] = (float)fl_in;
            aq_summary_out[4] = (float)fl_out;
            aq_summary_out[5] = (float)rel_res;
            aq_summary_out[6] = (float)total_iters;
            aq_summary_out[7] = 0.0f;
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = (uint32_t)n;
            info->iters_used = total_iters;
            info->total_value = sum_h;
            info->aux_value = rel_res;
            info->output_rms = rms;
            info->output_peak = h_pk;
        }
    }

    hyd_scratch_free(sc, sc_slot);
    return BM_OK;
}

// ===========================================================================
// PILLAR 5: Batched Watershed Rainfall-Runoff, Snowmelt & Muskingum-Cunge
// ===========================================================================

typedef struct runoff_range_ctx {
    const float *precip_in, *temp_in, *cfg_in;
    float *q_out, *runoff_out, *swe_out, *stats_out;
    uint32_t b0, b1, n_steps, parts;
    float dt_hr;
    int var_mc, inst_res, need_met;
    _Atomic uint32_t st_flags;
    double tot_p[BM_HYDRO_MAX_THREADS];
    double aux_p[BM_HYDRO_MAX_THREADS];
    double sc_p[BM_HYDRO_MAX_THREADS];
    double ss_p[BM_HYDRO_MAX_THREADS];
    double pk_p[BM_HYDRO_MAX_THREADS];
} runoff_range_ctx;

static inline float runoff_nonlin_q(float s, float k_res, float beta)
{
    if (s <= 0.0f) return 0.0f;
    float ratio = s / k_res;
    if (beta == 1.0f) return ratio;
    float v = powf(ratio, beta);
    return isfinite(v) ? v : ratio;
}

static void runoff_range_worker(void *vctx, uint32_t pid)
{
    runoff_range_ctx *c = (runoff_range_ctx *)vctx;
    const uint32_t nb = c->b1 - c->b0;
    const uint32_t lo = c->b0 + (uint32_t)(((uint64_t)nb * pid) / c->parts);
    const uint32_t hi =
        c->b0 + (uint32_t)(((uint64_t)nb * (pid + 1u)) / c->parts);
    const uint32_t Nt = c->n_steps;
    const float dt = c->dt_hr;

    uint32_t lflags = 0u;
    double ltot = 0.0, laux = 0.0, lsc = 0.0, lss = 0.0, lpk = 0.0;

    uint32_t b = lo;
    // Fast 4-basin ARM64 NEON path for standard 1-stage linear/bypass basins
    // with !var_mc, !need_met, and no optional outputs (exact parity with scalar).
    if (!c->var_mc && !c->need_met && c->runoff_out == NULL &&
        c->swe_out == NULL && c->stats_out == NULL && Nt >= 4u) {
        for (; b + 4u <= hi; b += 4u) {
            int can_vec = 1;
            float s_max4[4], ia4[4], tsnow4[4], tmelt4[4], ddf4[4], swe4[4];
            float kres4[4], exp4[4], omexp4[4], stg4[4], scale4[4];
            float c0_4[4], c1_4[4], c2_4[4], ip4[4], qp4[4];
            int has_kres = 0, has_mc = 0;
            for (uint32_t j = 0u; j < 4u; j++) {
                const float *cfg =
                    c->cfg_in + (size_t)(b + j) * BM_HYDRO_RUNOFF_CFG_STRIDE;
                for (uint32_t k = 0u; k < BM_HYDRO_RUNOFF_CFG_STRIDE; k++) {
                    if (!isfinite(cfg[k])) { can_vec = 0; break; }
                }
                if (!can_vec) break;
                float cn = cfg[0], ia_r = cfg[1], ddf = cfg[4], swi = cfg[5];
                float kr = cfg[6], nn = cfg[7], re = cfg[8] == 0.0f ? 1.0f : cfg[8];
                float si = cfg[9], mck = cfg[10], mcx = cfg[11], qi = cfg[12];
                float akm = cfg[13], cns = cfg[14] == 0.0f ? 254.0f : cfg[14];
                float qr0 = cfg[15] == 0.0f ? 1.0f : cfg[15];
                uint32_t n_n = nn > 0.0f ? (uint32_t)(nn + 0.5f) : 1u;
                if (cn <= 0.0f || cn > 100.0f || ia_r < 0.0f || ddf < 0.0f ||
                    swi < 0.0f || kr < 0.0f || re != 1.0f || n_n != 1u ||
                    si < 0.0f || mck < 0.0f || mcx < 0.0f || mcx > 0.5f ||
                    qi < 0.0f || akm < 0.0f || cfg[14] < 0.0f || cfg[15] < 0.0f ||
                    !f32_pos_derived_ok(cn) || !f32_pos_derived_ok(cns) ||
                    !f32_pos_derived_ok(qr0) ||
                    (kr > 0.0f && !f32_pos_derived_ok(kr)) ||
                    (mck > 0.0f && !f32_pos_derived_ok(mck))) {
                    can_vec = 0;
                    break;
                }
                if (j == 0u) {
                    has_kres = kr > 0.0f;
                    has_mc = mck > 0.0f;
                } else if ((kr > 0.0f) != has_kres || (mck > 0.0f) != has_mc) {
                    can_vec = 0;
                    break;
                }
                s_max4[j] = cn >= 100.0f ? 0.0f : cns * (100.0f / cn - 1.0f);
                ia4[j] = ia_r * s_max4[j];
                tsnow4[j] = cfg[2];
                tmelt4[j] = cfg[3];
                ddf4[j] = ddf * dt;
                if (!isfinite(s_max4[j]) || !isfinite(ia4[j]) ||
                    !isfinite(ddf4[j])) {
                    can_vec = 0;
                    break;
                }
                swe4[j] = swi;
                kres4[j] = kr;
                if (kr > 0.0f) {
                    float u = dt / kr;
                    float e = u > 80.0f ? 0.0f : expf(-u);
                    exp4[j] = e;
                    omexp4[j] = u < 1.0e-4f ? (u * (1.0f - 0.5f * u)) : (1.0f - e);
                } else {
                    exp4[j] = 0.0f;
                    omexp4[j] = 1.0f;
                }
                stg4[j] = si;
                scale4[j] = akm > 0.0f ? (akm * (1000.0f / 3600.0f)) : 1.0f;
                if (mck > 0.0f) {
                    float km = mck, xe = mcx;
                    if (2.0f * km * xe > dt) xe = dt / (2.0f * km);
                    if (2.0f * km * (1.0f - xe) < dt) km = dt / (2.0f * (1.0f - xe));
                    float den = 2.0f * km * (1.0f - xe) + dt;
                    float c0 = fmaxf(0.0f, (dt - 2.0f * km * xe) / den);
                    float c1 = fmaxf(0.0f, (dt + 2.0f * km * xe) / den);
                    float c2 = fmaxf(0.0f, (2.0f * km * (1.0f - xe) - dt) / den);
                    float cs = c0 + c1 + c2;
                    c0_4[j] = c0 / cs;
                    c1_4[j] = c1 / cs;
                    c2_4[j] = c2 / cs;
                } else {
                    c0_4[j] = 1.0f;
                    c1_4[j] = 0.0f;
                    c2_4[j] = 0.0f;
                }
                ip4[j] = qi;
                qp4[j] = qi;
            }
            if (!can_vec) break;

            const float *p0 = c->precip_in + (size_t)(b + 0u) * Nt;
            const float *p1 = c->precip_in + (size_t)(b + 1u) * Nt;
            const float *p2 = c->precip_in + (size_t)(b + 2u) * Nt;
            const float *p3 = c->precip_in + (size_t)(b + 3u) * Nt;
            const float *t0 = c->temp_in + (size_t)(b + 0u) * Nt;
            const float *t1 = c->temp_in + (size_t)(b + 1u) * Nt;
            const float *t2 = c->temp_in + (size_t)(b + 2u) * Nt;
            const float *t3 = c->temp_in + (size_t)(b + 3u) * Nt;
            float *q0 = c->q_out + (size_t)(b + 0u) * Nt;
            float *q1 = c->q_out + (size_t)(b + 1u) * Nt;
            float *q2 = c->q_out + (size_t)(b + 2u) * Nt;
            float *q3 = c->q_out + (size_t)(b + 3u) * Nt;

            // Validate inputs before writing outputs (NONFINITE > RANGE)
            uint32_t gerr = 0u;
            const float32x4_t vzero = vdupq_n_f32(0.0f);
            uint32x4_t vfin_in = vdupq_n_u32(0xFFFFFFFFu);
            float32x4_t vpmin = vzero;
            for (uint32_t t = 0u; t + 4u <= Nt; t += 4u) {
                float32x4_t vp0 = vld1q_f32(p0 + t), vp1 = vld1q_f32(p1 + t);
                float32x4_t vp2 = vld1q_f32(p2 + t), vp3 = vld1q_f32(p3 + t);
                float32x4_t vt0 = vld1q_f32(t0 + t), vt1 = vld1q_f32(t1 + t);
                float32x4_t vt2 = vld1q_f32(t2 + t), vt3 = vld1q_f32(t3 + t);
                uint32x4_t fp = vandq_u32(
                    vandq_u32(vceqq_f32(vsubq_f32(vp0, vp0), vzero),
                              vceqq_f32(vsubq_f32(vp1, vp1), vzero)),
                    vandq_u32(vceqq_f32(vsubq_f32(vp2, vp2), vzero),
                              vceqq_f32(vsubq_f32(vp3, vp3), vzero)));
                uint32x4_t ft = vandq_u32(
                    vandq_u32(vceqq_f32(vsubq_f32(vt0, vt0), vzero),
                              vceqq_f32(vsubq_f32(vt1, vt1), vzero)),
                    vandq_u32(vceqq_f32(vsubq_f32(vt2, vt2), vzero),
                              vceqq_f32(vsubq_f32(vt3, vt3), vzero)));
                vfin_in = vandq_u32(vfin_in, vandq_u32(fp, ft));
                vpmin = vminq_f32(vpmin, vminq_f32(vminq_f32(vp0, vp1),
                                                   vminq_f32(vp2, vp3)));
            }
            if (vminvq_u32(vfin_in) == 0u) gerr |= HYD_ST_NONFINITE;
            else if (vminvq_f32(vpmin) < 0.0f) gerr |= HYD_ST_RANGE;
            for (uint32_t t = (Nt & ~3u); t < Nt; t++) {
                const float *ps[4] = {p0, p1, p2, p3};
                const float *ts[4] = {t0, t1, t2, t3};
                for (int j = 0; j < 4; j++) {
                    if (!isfinite(ps[j][t]) || !isfinite(ts[j][t])) {
                        gerr |= HYD_ST_NONFINITE;
                    } else if (ps[j][t] < 0.0f) {
                        gerr |= HYD_ST_RANGE;
                    }
                }
            }
            if (gerr != 0u) {
                lflags |= gerr;
                continue;
            }

            float32x4_t vsmax = vld1q_f32(s_max4), via = vld1q_f32(ia4);
            float32x4_t vtsnow = vld1q_f32(tsnow4), vtmelt = vld1q_f32(tmelt4);
            float32x4_t vddf = vld1q_f32(ddf4), vswe = vld1q_f32(swe4);
            float32x4_t vkres = vld1q_f32(kres4), vexp = vld1q_f32(exp4);
            float32x4_t vkom = vmulq_f32(vkres, vld1q_f32(omexp4));
            float32x4_t vstg = vld1q_f32(stg4);
            float32x4_t vscale = vld1q_f32(scale4), vinv_dt = vdupq_n_f32(1.0f / dt);
            float32x4_t vc0 = vld1q_f32(c0_4), vc1 = vld1q_f32(c1_4);
            float32x4_t vc2 = vld1q_f32(c2_4);
            float32x4_t vip = vld1q_f32(ip4), vqp = vld1q_f32(qp4);
            float32x4_t vpcum = vzero, vqcprev = vzero;
            uint32x4_t vsmax_zero = vcleq_f32(vsmax, vzero);
            uint32x4_t vfin_out = vdupq_n_u32(0xFFFFFFFFu);
            int use_inst = c->inst_res && !has_mc;

            for (uint32_t t = 0u; t + 4u <= Nt; t += 4u) {
                float32x4_t rp0 = vld1q_f32(p0 + t), rp1 = vld1q_f32(p1 + t);
                float32x4_t rp2 = vld1q_f32(p2 + t), rp3 = vld1q_f32(p3 + t);
                neon_transpose4x4(&rp0, &rp1, &rp2, &rp3);
                float32x4_t rt0 = vld1q_f32(t0 + t), rt1 = vld1q_f32(t1 + t);
                float32x4_t rt2 = vld1q_f32(t2 + t), rt3 = vld1q_f32(t3 + t);
                neon_transpose4x4(&rt0, &rt1, &rt2, &rt3);
                float32x4_t vp_s[4] = {rp0, rp1, rp2, rp3};
                float32x4_t vt_s[4] = {rt0, rt1, rt2, rt3};
                float32x4_t vq_s[4];
                for (int k = 0; k < 4; k++) {
                    float32x4_t pt = vp_s[k], tt = vt_s[k];
                    uint32x4_t is_snow = vcleq_f32(tt, vtsnow);
                    vswe = vaddq_f32(vswe, vbslq_f32(is_snow, pt, vzero));
                    float32x4_t pliq = vbslq_f32(is_snow, vzero, pt);
                    float32x4_t dT = vmaxq_f32(vsubq_f32(tt, vtmelt), vzero);
                    float32x4_t mpot = vmulq_f32(vddf, dT);
                    float32x4_t melt = vminq_f32(mpot, vswe);
                    vswe = vsubq_f32(vswe, melt);
                    vpcum = vaddq_f32(vpcum, vaddq_f32(pliq, melt));
                    float32x4_t ex = vmaxq_f32(vsubq_f32(vpcum, via), vzero);
                    float32x4_t qcn = vmulq_f32(
                        ex, vdivq_f32(ex, vaddq_f32(ex, vsmax)));
                    qcn = vbslq_f32(vcgtq_f32(vpcum, via), qcn, vzero);
                    float32x4_t qcum = vbslq_f32(vsmax_zero, vpcum, qcn);
                    float32x4_t dq = vmaxq_f32(vsubq_f32(qcum, vqcprev), vzero);
                    vqcprev = qcum;
                    float32x4_t qres = vmulq_f32(dq, vinv_dt);
                    if (has_kres) {
                        float32x4_t snew = vfmaq_f32(
                            vmulq_f32(vstg, vexp), qres, vkom);
                        float32x4_t qavg = vmaxq_f32(
                            vfmaq_f32(qres, vsubq_f32(vstg, snew), vinv_dt),
                            vzero);
                        vstg = snew;
                        qres = use_inst ? vdivq_f32(snew, vkres) : qavg;
                    }
                    float32x4_t infl = vmulq_f32(qres, vscale);
                    float32x4_t qcur = infl;
                    if (has_mc) {
                        qcur = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(vc0, infl), vc1, vip), vc2,
                            vqp);
                        vip = infl;
                        vqp = qcur;
                    }
                    vfin_out = vandq_u32(
                        vfin_out,
                        vandq_u32(vceqq_f32(vsubq_f32(qcur, qcur), vzero),
                                  vceqq_f32(vsubq_f32(vswe, vswe), vzero)));
                    vq_s[k] = qcur;
                }
                neon_transpose4x4(&vq_s[0], &vq_s[1], &vq_s[2], &vq_s[3]);
                vst1q_f32(q0 + t, vq_s[0]);
                vst1q_f32(q1 + t, vq_s[1]);
                vst1q_f32(q2 + t, vq_s[2]);
                vst1q_f32(q3 + t, vq_s[3]);
            }
            // Tail steps < 4
            for (uint32_t t = (Nt & ~3u); t < Nt; t++) {
                float pt_a[4] = {p0[t], p1[t], p2[t], p3[t]};
                float tt_a[4] = {t0[t], t1[t], t2[t], t3[t]};
                float32x4_t pt = vld1q_f32(pt_a), tt = vld1q_f32(tt_a);
                uint32x4_t is_snow = vcleq_f32(tt, vtsnow);
                vswe = vaddq_f32(vswe, vbslq_f32(is_snow, pt, vzero));
                float32x4_t pliq = vbslq_f32(is_snow, vzero, pt);
                float32x4_t dT = vmaxq_f32(vsubq_f32(tt, vtmelt), vzero);
                float32x4_t melt = vminq_f32(vmulq_f32(vddf, dT), vswe);
                vswe = vsubq_f32(vswe, melt);
                vpcum = vaddq_f32(vpcum, vaddq_f32(pliq, melt));
                float32x4_t ex = vmaxq_f32(vsubq_f32(vpcum, via), vzero);
                float32x4_t qcn = vmulq_f32(
                    ex, vdivq_f32(ex, vaddq_f32(ex, vsmax)));
                qcn = vbslq_f32(vcgtq_f32(vpcum, via), qcn, vzero);
                float32x4_t qcum = vbslq_f32(vsmax_zero, vpcum, qcn);
                float32x4_t dq = vmaxq_f32(vsubq_f32(qcum, vqcprev), vzero);
                vqcprev = qcum;
                float32x4_t qres = vmulq_f32(dq, vinv_dt);
                if (has_kres) {
                    float32x4_t snew = vfmaq_f32(
                        vmulq_f32(vstg, vexp), qres, vkom);
                    float32x4_t qavg = vmaxq_f32(
                        vfmaq_f32(qres, vsubq_f32(vstg, snew), vinv_dt), vzero);
                    vstg = snew;
                    qres = use_inst ? vdivq_f32(snew, vkres) : qavg;
                }
                float32x4_t infl = vmulq_f32(qres, vscale);
                float32x4_t qcur = infl;
                if (has_mc) {
                    qcur = vfmaq_f32(
                        vfmaq_f32(vmulq_f32(vc0, infl), vc1, vip), vc2, vqp);
                    vip = infl;
                    vqp = qcur;
                }
                vfin_out = vandq_u32(
                    vfin_out,
                    vandq_u32(vceqq_f32(vsubq_f32(qcur, qcur), vzero),
                              vceqq_f32(vsubq_f32(vswe, vswe), vzero)));
                float qo_a[4];
                vst1q_f32(qo_a, qcur);
                q0[t] = qo_a[0];
                q1[t] = qo_a[1];
                q2[t] = qo_a[2];
                q3[t] = qo_a[3];
            }
            if (vminvq_u32(vfin_out) == 0u) gerr |= HYD_ST_NONFINITE;
            if (gerr != 0u) lflags |= gerr;
        }
    }

    for (; b < hi; b++) {
        const float *cfg = c->cfg_in + (size_t)b * BM_HYDRO_RUNOFF_CFG_STRIDE;
        uint32_t berr = 0u;
        for (uint32_t k = 0u; k < BM_HYDRO_RUNOFF_CFG_STRIDE; k++) {
            if (!isfinite(cfg[k])) berr |= HYD_ST_NONFINITE;
        }
        const float cn = cfg[0], ia_rat = cfg[1], t_snow = cfg[2],
                    t_melt = cfg[3];
        const float ddf = cfg[4], swe_init = cfg[5], k_res = cfg[6],
                    n_nash_f = cfg[7];
        const float res_exp_raw = cfg[8], s_init = cfg[9], mc_k = cfg[10],
                    mc_x = cfg[11];
        const float q_init = cfg[12], area_km2 = cfg[13],
                    cn_scale_raw = cfg[14], q_ref0_raw = cfg[15];
        const float res_exp = res_exp_raw == 0.0f ? 1.0f : res_exp_raw;
        const float cn_scale = cn_scale_raw == 0.0f ? 254.0f : cn_scale_raw;
        const float q_ref0 = q_ref0_raw == 0.0f ? 1.0f : q_ref0_raw;
        uint32_t n_nash = 1u;
        if (berr == 0u) {
            if (n_nash_f < 0.0f || n_nash_f > (float)BM_HYDRO_RUNOFF_MAX_NASH) {
                berr |= HYD_ST_RANGE;
            } else if (n_nash_f > 0.0f) {
                n_nash = (uint32_t)(n_nash_f + 0.5f);
                if (n_nash < 1u) n_nash = 1u;
                if (n_nash > BM_HYDRO_RUNOFF_MAX_NASH) {
                    n_nash = BM_HYDRO_RUNOFF_MAX_NASH;
                }
            }
            if (cn <= 0.0f || cn > 100.0f || ia_rat < 0.0f || ddf < 0.0f ||
                swe_init < 0.0f || k_res < 0.0f || res_exp <= 0.0f ||
                res_exp > 10.0f || s_init < 0.0f || mc_k < 0.0f ||
                mc_x < 0.0f || mc_x > 0.5f || q_init < 0.0f ||
                area_km2 < 0.0f || cn_scale_raw < 0.0f || q_ref0_raw < 0.0f ||
                !f32_pos_derived_ok(cn) || !f32_pos_derived_ok(cn_scale) ||
                !f32_pos_derived_ok(q_ref0) ||
                (k_res > 0.0f && !f32_pos_derived_ok(k_res)) ||
                (mc_k > 0.0f && !f32_pos_derived_ok(mc_k))) {
                berr |= HYD_ST_RANGE;
            }
        }
        const size_t base = (size_t)b * Nt;
        const float *pr = c->precip_in + base;
        const float *tp = c->temp_in + base;
        for (uint32_t t = 0u; t < Nt; t++) {
            float pv = pr[t], tv = tp[t];
            if (!isfinite(pv) || !isfinite(tv)) berr |= HYD_ST_NONFINITE;
            else if (pv < 0.0f) berr |= HYD_ST_RANGE;
        }
        if (berr != 0u) {
            lflags |= berr;
            continue;
        }

        const float s_max = cn >= 100.0f ? 0.0f : cn_scale * (100.0f / cn - 1.0f);
        const float ia = ia_rat * s_max;
        const float ddf_dt = ddf * dt;
        const float area_scale =
            area_km2 > 0.0f ? (area_km2 * (1000.0f / 3600.0f)) : 1.0f;
        const int lin_res = (k_res > 0.0f && res_exp == 1.0f);
        float exp_res = 0.0f, om_exp_res = 1.0f;
        if (lin_res) {
            float u = dt / k_res;
            exp_res = u > 80.0f ? 0.0f : expf(-u);
            om_exp_res = u < 1.0e-4f ? (u * (1.0f - 0.5f * u)) : (1.0f - exp_res);
        }

        float mc_c0 = 1.0f, mc_c1 = 0.0f, mc_c2 = 0.0f;
        if (mc_k > 0.0f && !c->var_mc) {
            float km = mc_k;
            float xe = mc_x;
            if (2.0f * km * xe > dt) xe = dt / (2.0f * km);
            if (2.0f * km * (1.0f - xe) < dt) km = dt / (2.0f * (1.0f - xe));
            float den = 2.0f * km * (1.0f - xe) + dt;
            mc_c0 = fmaxf(0.0f, (dt - 2.0f * km * xe) / den);
            mc_c1 = fmaxf(0.0f, (dt + 2.0f * km * xe) / den);
            mc_c2 = fmaxf(0.0f, (2.0f * km * (1.0f - xe) - dt) / den);
            float cs = mc_c0 + mc_c1 + mc_c2;
            mc_c0 /= cs;
            mc_c1 /= cs;
            mc_c2 /= cs;
        }

        float swe = swe_init;
        float p_cum = 0.0f, q_cum_prev = 0.0f;
        float stg[BM_HYDRO_RUNOFF_MAX_NASH];
        for (uint32_t k = 0u; k < n_nash; k++) stg[k] = s_init;
        float i_prev = q_init, q_prev = q_init;
        float mc_s = 0.0f;
        if (mc_k > 0.0f && c->var_mc && q_init > 0.0f) {
            float km0 = mc_k, xe0 = mc_x;
            if (2.0f * km0 * xe0 > dt) xe0 = dt / (2.0f * km0);
            if (2.0f * km0 * (1.0f - xe0) < dt) {
                km0 = dt / (2.0f * (1.0f - xe0));
            }
            mc_s = km0 * q_init;
        }
        if (!isfinite(s_max) || !isfinite(ia) || !isfinite(ddf_dt) ||
            !isfinite(mc_s)) {
            lflags |= HYD_ST_NONFINITE;
            continue;
        }

        float *qo = c->q_out + base;
        float *ro = c->runoff_out != NULL ? c->runoff_out + base : NULL;
        float *so = c->swe_out != NULL ? c->swe_out + base : NULL;

        double p_tot = 0.0, p_snow_tot = 0.0, melt_tot = 0.0, peff_tot = 0.0;
        double r_tot = 0.0, q_vol = 0.0, q_pk = 0.0;
        uint32_t pk_step = 0u;

        for (uint32_t t = 0u; t < Nt; t++) {
            float pt = pr[t], tt = tp[t];
            p_tot += (double)pt;

            // Degree-day snowpack accumulation and melt
            float p_liq = 0.0f;
            if (tt <= t_snow) {
                swe += pt;
                p_snow_tot += (double)pt;
            } else {
                p_liq = pt;
            }
            float melt = 0.0f;
            if (ddf > 0.0f && tt > t_melt && swe > 0.0f) {
                float m_pot = ddf * (tt - t_melt) * dt;
                melt = m_pot < swe ? m_pot : swe;
                swe -= melt;
                melt_tot += (double)melt;
            }
            float p_eff = p_liq + melt;
            peff_tot += (double)p_eff;

            // Cumulative SCS Curve-Number excess runoff
            p_cum += p_eff;
            float q_cum = 0.0f;
            if (s_max <= 0.0f) {
                q_cum = p_cum;
            } else if (p_cum > ia) {
                float ex = p_cum - ia;
                q_cum = ex * (ex / (ex + s_max));
            }
            float dq = q_cum - q_cum_prev;
            if (dq < 0.0f) dq = 0.0f;
            q_cum_prev = q_cum;
            r_tot += (double)dq;

            // Soil reservoir / Nash cascade (rates in mm/hr)
            float q_res = dq / dt;
            if (k_res > 0.0f) {
                float infl = q_res;
                for (uint32_t k = 0u; k < n_nash; k++) {
                    float s_old = stg[k];
                    float s_new, q_avg, q_inst;
                    if (lin_res) {
                        s_new = s_old * exp_res + infl * k_res * om_exp_res;
                        q_avg = infl + (s_old - s_new) / dt;
                        q_inst = s_new / k_res;
                    } else {
                        float q0 = runoff_nonlin_q(s_old, k_res, res_exp);
                        float s_mid = fmaxf(0.0f, s_old + 0.5f * dt * (infl - q0));
                        float qm = runoff_nonlin_q(s_mid, k_res, res_exp);
                        s_new = fmaxf(0.0f, s_old + dt * (infl - qm));
                        q_avg = infl + (s_old - s_new) / dt;
                        q_inst = runoff_nonlin_q(s_new, k_res, res_exp);
                    }
                    if (q_avg < 0.0f) q_avg = 0.0f;
                    stg[k] = s_new;
                    infl = (k + 1u == n_nash && c->inst_res && mc_k <= 0.0f)
                               ? q_inst
                               : q_avg;
                }
                q_res = infl;
            }

            // Convert to discharge units and apply Muskingum-Cunge routing
            float inflow_q = q_res * area_scale;
            float q_cur = inflow_q;
            if (mc_k > 0.0f) {
                if (c->var_mc) {
                    float q_ref = fmaxf(fmaxf(inflow_q, q_prev), 1.0e-6f);
                    float fac = expf(-0.4f * logf(q_ref / q_ref0));
                    if (!isfinite(fac)) fac = 1.0f;
                    fac = fminf(fmaxf(fac, 0.1f), 10.0f);
                    float km = mc_k * fac;
                    float xe = mc_x;
                    if (2.0f * km * xe > dt) xe = dt / (2.0f * km);
                    if (2.0f * km * (1.0f - xe) < dt) {
                        km = dt / (2.0f * (1.0f - xe));
                    }
                    float den = km * (1.0f - xe) + 0.5f * dt;
                    float num = (0.5f * dt - km * xe) * inflow_q +
                                0.5f * dt * i_prev +
                                (mc_s - 0.5f * dt * q_prev);
                    q_cur = fmaxf(0.0f, num / den);
                    mc_s = fmaxf(0.0f, mc_s + 0.5f * dt *
                                                  (inflow_q + i_prev - q_cur -
                                                   q_prev));
                } else {
                    q_cur = mc_c0 * inflow_q + mc_c1 * i_prev + mc_c2 * q_prev;
                }
                i_prev = inflow_q;
                q_prev = q_cur;
            }

            if (!isfinite(q_cur) || !isfinite(swe)) {
                berr |= HYD_ST_NONFINITE;
                break;
            }
            qo[t] = q_cur;
            if (ro != NULL) ro[t] = dq;
            if (so != NULL) so[t] = swe;
            q_vol += (double)q_cur * (double)dt;
            if ((double)q_cur > q_pk) {
                q_pk = (double)q_cur;
                pk_step = t;
            }
            if (c->need_met) {
                ssq_add(&lsc, &lss, (double)q_cur);
                if ((double)q_cur > lpk) lpk = (double)q_cur;
            }
        }
        if (berr != 0u) {
            lflags |= berr;
            continue;
        }
        double snow_err = fabs(((double)swe - (double)swe_init) -
                               (p_snow_tot - melt_tot));
        double bal_err = fabs((p_tot + (double)swe_init) -
                              (peff_tot + (double)swe));
        if (bal_err > snow_err) snow_err = bal_err;
        if (c->stats_out != NULL) {
            float *st_b = c->stats_out + (size_t)b * BM_HYDRO_RUNOFF_STATS_STRIDE;
            st_b[0] = (float)p_tot;
            st_b[1] = (float)melt_tot;
            st_b[2] = swe;
            st_b[3] = (float)r_tot;
            st_b[4] = (float)q_vol;
            st_b[5] = (float)q_pk;
            st_b[6] = (float)pk_step;
            st_b[7] = (float)snow_err;
        }
        if (c->need_met) {
            ltot += q_vol;
            if (snow_err > laux) laux = snow_err;
        }
    }

    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
    c->tot_p[pid] = ltot;
    c->aux_p[pid] = laux;
    c->sc_p[pid] = lsc;
    c->ss_p[pid] = lss;
    c->pk_p[pid] = lpk;
}

HYD_HIDDEN bm_status bm_hydro_cpu_runoff_range(
    const float *precip_in, const float *temp_in, const float *basin_cfg_in,
    float *q_out, float *runoff_out, float *swe_out, float *basin_stats_out,
    const bm_hydro_runoff_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, nb, 1u);
    runoff_range_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.precip_in = precip_in;
    ctx.temp_in = temp_in;
    ctx.cfg_in = basin_cfg_in;
    ctx.q_out = q_out;
    ctx.runoff_out = runoff_out;
    ctx.swe_out = swe_out;
    ctx.stats_out = basin_stats_out;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.n_steps = params->n_steps;
    ctx.parts = parts;
    ctx.dt_hr = params->dt_hr;
    ctx.var_mc = (params->flags & BM_HYDRO_RUNOFF_FLAG_VAR_MC) != 0u;
    ctx.inst_res = (params->flags & BM_HYDRO_RUNOFF_FLAG_INST_RES) != 0u;
    ctx.need_met = (tot_out != NULL);
    atomic_init(&ctx.st_flags, 0u);

    if (parts > 1u) bm_sme_pool_run(runoff_range_worker, &ctx, parts);
    else runoff_range_worker(&ctx, 0u);

    uint32_t rf = atomic_load_explicit(&ctx.st_flags, memory_order_relaxed);
    if (rf != 0u) return flags_to_status(rf);

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < parts; i++) {
            tot += ctx.tot_p[i];
            if (ctx.aux_p[i] > aux) aux = ctx.aux_p[i];
            ssq_merge(&sc, &ss, ctx.sc_p[i], ctx.ss_p[i]);
            if (ctx.pk_p[i] > pk) pk = ctx.pk_p[i];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_hydro_runoff_f32(const float *precip_in, const float *temp_in,
                                  const float *basin_cfg_in, float *q_out,
                                  float *runoff_out, float *swe_out,
                                  float *basin_stats_out,
                                  const bm_hydro_runoff_params *params,
                                  bm_hydro_info *info)
{
    bm_status st = bm_hydro_runoff_params_check(params);
    if (st != BM_OK) return st;
    if (precip_in == NULL || temp_in == NULL || basin_cfg_in == NULL ||
        q_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nb = params->n_basins, nt = params->n_steps;
    const size_t bytes = nb * nt * sizeof(float);
    hyd_ptr_range ins[3] = {
        {precip_in, bytes},
        {temp_in, bytes},
        {basin_cfg_in, nb * BM_HYDRO_RUNOFF_CFG_STRIDE * sizeof(float)},
    };
    hyd_ptr_range outs[4] = {
        {q_out, bytes},
        {runoff_out, runoff_out != NULL ? bytes : 0u},
        {swe_out, swe_out != NULL ? bytes : 0u},
        {basin_stats_out,
         basin_stats_out != NULL
             ? nb * BM_HYDRO_RUNOFF_STATS_STRIDE * sizeof(float)
             : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_hydro_cpu_runoff_range(
        precip_in, temp_in, basin_cfg_in, q_out, runoff_out, swe_out,
        basin_stats_out, params, 0u, (uint32_t)nb, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nb;
        info->iters_used = (uint32_t)nt;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, nb * nt);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6: 2D Depth-Averaged Solute Advection-Dispersion & Exner Sediment
// ===========================================================================

typedef struct sed_step_ctx {
    const float *h, *u, *v;
    const float *dxx, *dyy, *dxy, *qbx0, *qby0, *qbmag0;
    const float *c_src, *c_base, *zb_src, *zb_base;
    float *c_dst, *zb_dst;
    uint32_t nx, ny, parts;
    float dx, dy, dt, decay_fac, om_por, beta_slope, h_dry;
    int periodic, first_order, van_leer, stage_mode;
    // stage_mode: 0 = forward Euler (first_order),
    //             1 = SSP-RK2 stage 1,
    //             2 = SSP-RK2 stage 2 (0.5*(base + euler(src)) + decay)
    _Atomic uint32_t st_flags;
} sed_step_ctx;

static inline uint32_t sed_idx_x(int x, uint32_t nx, int periodic)
{
    if (periodic) {
        int m = x % (int)nx;
        return (uint32_t)(m < 0 ? m + (int)nx : m);
    }
    if (x < 0) return 0u;
    if (x >= (int)nx) return nx - 1u;
    return (uint32_t)x;
}

static inline uint32_t sed_idx_y(int y, uint32_t ny, int periodic)
{
    if (periodic) {
        int m = y % (int)ny;
        return (uint32_t)(m < 0 ? m + (int)ny : m);
    }
    if (y < 0) return 0u;
    if (y >= (int)ny) return ny - 1u;
    return (uint32_t)y;
}

static inline float sed_limit(float a, float b, int van_leer)
{
    return van_leer ? hyd_vanleer(a, b) : hyd_minmod(a, b);
}

static void sed_stage_worker(void *vctx, uint32_t pid)
{
    sed_step_ctx *c = (sed_step_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);
    const float dx = c->dx, dy = c->dy, dt = c->dt;
    const float dtdx = dt / dx, dtdy = dt / dy;
    const float dtdx_p = dtdx / c->om_por, dtdy_p = dtdy / c->om_por;
    const float h_dry = c->h_dry;
    const int per = c->periodic, fo = c->first_order, vl = c->van_leer;
    uint32_t lflags = 0u;

    for (uint32_t j = j0; j < j1; j++) {
        const size_t row = (size_t)j * nx;
        const size_t row_m1 = (size_t)sed_idx_y((int)j - 1, ny, per) * nx;
        const size_t row_p1 = (size_t)sed_idx_y((int)j + 1, ny, per) * nx;
        const size_t row_m2 = (size_t)sed_idx_y((int)j - 2, ny, per) * nx;
        const size_t row_p2 = (size_t)sed_idx_y((int)j + 2, ny, per) * nx;

        for (uint32_t i = 0u; i < nx; i++) {
            const size_t idx = row + i;
            const uint32_t im1 = sed_idx_x((int)i - 1, nx, per);
            const uint32_t ip1 = sed_idx_x((int)i + 1, nx, per);
            const uint32_t im2 = sed_idx_x((int)i - 2, nx, per);
            const uint32_t ip2 = sed_idx_x((int)i + 2, nx, per);

            const float hC = c->h[idx];
            const float cC = c->c_src[idx];
            const float zC = c->zb_src[idx];

            // --- X-faces: left (i-1/2) and right (i+1/2) ---
            float fC_L = 0.0f, fC_R = 0.0f, fB_L = 0.0f, fB_R = 0.0f;
            if (i > 0u || per) {
                size_t iL = row + im1;
                float hL = c->h[iL];
                if (hL > h_dry && hC > h_dry) {
                    float qx = 0.5f * (hL * c->u[iL] + hC * c->u[idx]);
                    float cf;
                    if (qx >= 0.0f) {
                        float sl = fo ? 0.0f
                                      : sed_limit(c->c_src[iL] - c->c_src[row + im2],
                                                  cC - c->c_src[iL], vl);
                        cf = c->c_src[iL] + 0.5f * sl;
                    } else {
                        float sl = fo ? 0.0f
                                      : sed_limit(cC - c->c_src[iL],
                                                  c->c_src[row + ip1] - cC, vl);
                        cf = cC - 0.5f * sl;
                    }
                    float hf = 0.5f * (hL + hC);
                    float dxx_f = 0.5f * (c->dxx[iL] + c->dxx[idx]);
                    float dxy_f = 0.5f * (c->dxy[iL] + c->dxy[idx]);
                    float dcdx = (cC - c->c_src[iL]) / dx;
                    float dcdy = (dxy_f != 0.0f)
                                     ? ((c->c_src[row_p1 + i] + c->c_src[row_p1 + im1] -
                                         c->c_src[row_m1 + i] - c->c_src[row_m1 + im1]) /
                                        (4.0f * dy))
                                     : 0.0f;
                    fC_L = qx * cf - hf * (dxx_f * dcdx + dxy_f * dcdy);
                }
                float u_avg = 0.5f * (c->u[iL] + c->u[idx]);
                fB_L = u_avg >= 0.0f ? c->qbx0[iL] : c->qbx0[idx];
                if (c->beta_slope > 0.0f) {
                    float qm = 0.5f * (c->qbmag0[iL] + c->qbmag0[idx]);
                    if (qm > 0.0f) {
                        fB_L -= c->beta_slope * qm * ((zC - c->zb_src[iL]) / dx);
                    }
                }
            }
            if (i + 1u < nx || per) {
                size_t iR = row + ip1;
                float hR = c->h[iR];
                if (hC > h_dry && hR > h_dry) {
                    float qx = 0.5f * (hC * c->u[idx] + hR * c->u[iR]);
                    float cf;
                    if (qx >= 0.0f) {
                        float sl = fo ? 0.0f
                                      : sed_limit(cC - c->c_src[row + im1],
                                                  c->c_src[iR] - cC, vl);
                        cf = cC + 0.5f * sl;
                    } else {
                        float sl = fo ? 0.0f
                                      : sed_limit(c->c_src[iR] - cC,
                                                  c->c_src[row + ip2] - c->c_src[iR],
                                                  vl);
                        cf = c->c_src[iR] - 0.5f * sl;
                    }
                    float hf = 0.5f * (hC + hR);
                    float dxx_f = 0.5f * (c->dxx[idx] + c->dxx[iR]);
                    float dxy_f = 0.5f * (c->dxy[idx] + c->dxy[iR]);
                    float dcdx = (c->c_src[iR] - cC) / dx;
                    float dcdy = (dxy_f != 0.0f)
                                     ? ((c->c_src[row_p1 + ip1] + c->c_src[row_p1 + i] -
                                         c->c_src[row_m1 + ip1] - c->c_src[row_m1 + i]) /
                                        (4.0f * dy))
                                     : 0.0f;
                    fC_R = qx * cf - hf * (dxx_f * dcdx + dxy_f * dcdy);
                }
                float u_avg = 0.5f * (c->u[idx] + c->u[iR]);
                fB_R = u_avg >= 0.0f ? c->qbx0[idx] : c->qbx0[iR];
                if (c->beta_slope > 0.0f) {
                    float qm = 0.5f * (c->qbmag0[idx] + c->qbmag0[iR]);
                    if (qm > 0.0f) {
                        fB_R -= c->beta_slope * qm * ((c->zb_src[iR] - zC) / dx);
                    }
                }
            }

            // --- Y-faces: bottom (j-1/2) and top (j+1/2) ---
            float gC_B = 0.0f, gC_T = 0.0f, gB_B = 0.0f, gB_T = 0.0f;
            if (j > 0u || per) {
                size_t iB = row_m1 + i;
                float hB = c->h[iB];
                if (hB > h_dry && hC > h_dry) {
                    float qy = 0.5f * (hB * c->v[iB] + hC * c->v[idx]);
                    float cf;
                    if (qy >= 0.0f) {
                        float sl = fo ? 0.0f
                                      : sed_limit(c->c_src[iB] - c->c_src[row_m2 + i],
                                                  cC - c->c_src[iB], vl);
                        cf = c->c_src[iB] + 0.5f * sl;
                    } else {
                        float sl = fo ? 0.0f
                                      : sed_limit(cC - c->c_src[iB],
                                                  c->c_src[row_p1 + i] - cC, vl);
                        cf = cC - 0.5f * sl;
                    }
                    float hf = 0.5f * (hB + hC);
                    float dyy_f = 0.5f * (c->dyy[iB] + c->dyy[idx]);
                    float dxy_f = 0.5f * (c->dxy[iB] + c->dxy[idx]);
                    float dcdy = (cC - c->c_src[iB]) / dy;
                    float dcdx = (dxy_f != 0.0f)
                                     ? ((c->c_src[row + ip1] + c->c_src[row_m1 + ip1] -
                                         c->c_src[row + im1] - c->c_src[row_m1 + im1]) /
                                        (4.0f * dx))
                                     : 0.0f;
                    gC_B = qy * cf - hf * (dyy_f * dcdy + dxy_f * dcdx);
                }
                float v_avg = 0.5f * (c->v[iB] + c->v[idx]);
                gB_B = v_avg >= 0.0f ? c->qby0[iB] : c->qby0[idx];
                if (c->beta_slope > 0.0f) {
                    float qm = 0.5f * (c->qbmag0[iB] + c->qbmag0[idx]);
                    if (qm > 0.0f) {
                        gB_B -= c->beta_slope * qm * ((zC - c->zb_src[iB]) / dy);
                    }
                }
            }
            if (j + 1u < ny || per) {
                size_t iT = row_p1 + i;
                float hT = c->h[iT];
                if (hC > h_dry && hT > h_dry) {
                    float qy = 0.5f * (hC * c->v[idx] + hT * c->v[iT]);
                    float cf;
                    if (qy >= 0.0f) {
                        float sl = fo ? 0.0f
                                      : sed_limit(cC - c->c_src[row_m1 + i],
                                                  c->c_src[iT] - cC, vl);
                        cf = cC + 0.5f * sl;
                    } else {
                        float sl = fo ? 0.0f
                                      : sed_limit(c->c_src[iT] - cC,
                                                  c->c_src[row_p2 + i] - c->c_src[iT],
                                                  vl);
                        cf = c->c_src[iT] - 0.5f * sl;
                    }
                    float hf = 0.5f * (hC + hT);
                    float dyy_f = 0.5f * (c->dyy[idx] + c->dyy[iT]);
                    float dxy_f = 0.5f * (c->dxy[idx] + c->dxy[iT]);
                    float dcdy = (c->c_src[iT] - cC) / dy;
                    float dcdx = (dxy_f != 0.0f)
                                     ? ((c->c_src[row_p1 + ip1] + c->c_src[row + ip1] -
                                         c->c_src[row_p1 + im1] - c->c_src[row + im1]) /
                                        (4.0f * dx))
                                     : 0.0f;
                    gC_T = qy * cf - hf * (dyy_f * dcdy + dxy_f * dcdx);
                }
                float v_avg = 0.5f * (c->v[idx] + c->v[iT]);
                gB_T = v_avg >= 0.0f ? c->qby0[idx] : c->qby0[iT];
                if (c->beta_slope > 0.0f) {
                    float qm = 0.5f * (c->qbmag0[idx] + c->qbmag0[iT]);
                    if (qm > 0.0f) {
                        gB_T -= c->beta_slope * qm * ((c->zb_src[iT] - zC) / dy);
                    }
                }
            }

            float cn = cC;
            if (hC > h_dry) {
                float hc_n = hC * cC - dtdx * (fC_R - fC_L) - dtdy * (gC_T - gC_B);
                cn = hc_n / hC;
            }
            float zn = zC - dtdx_p * (fB_R - fB_L) - dtdy_p * (gB_T - gB_B);

            if (!isfinite(cn) || !isfinite(zn)) {
                lflags |= HYD_ST_NONFINITE;
                cn = 0.0f;
                zn = zC;
            } else if (c->stage_mode == 2) {
                cn = 0.5f * (c->c_base[idx] + cn);
                zn = 0.5f * (c->zb_base[idx] + zn);
                if (!isfinite(cn) || !isfinite(zn)) {
                    lflags |= HYD_ST_NONFINITE;
                    cn = 0.0f;
                    zn = zC;
                }
            }
            if ((c->stage_mode == 0 || c->stage_mode == 2) &&
                c->decay_fac != 1.0f) {
                cn *= c->decay_fac;
            }
            c->c_dst[idx] = cn;
            c->zb_dst[idx] = zn;
        }
    }
    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
}

bm_status bm_cpu_hydro_sediment_f32(const float *h_in, const float *u_in,
                                    const float *v_in, const float *c_in,
                                    const float *zb_in, float *c_out,
                                    float *zb_out, float *qbx_out,
                                    float *qby_out, float *sed_summary_out,
                                    const bm_hydro_sediment_params *params,
                                    bm_hydro_info *info)
{
    bm_status st = bm_hydro_sediment_params_check(params);
    if (st != BM_OK) return st;
    if (h_in == NULL || u_in == NULL || v_in == NULL || c_in == NULL ||
        zb_in == NULL || c_out == NULL || zb_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t nx = params->nx, ny = params->ny;
    const size_t n = (size_t)nx * ny;
    const size_t nb = n * sizeof(float);
    hyd_ptr_range ins[5] = {
        {h_in, nb}, {u_in, nb}, {v_in, nb}, {c_in, nb}, {zb_in, nb},
    };
    hyd_ptr_range outs[5] = {
        {c_out, nb},
        {zb_out, nb},
        {qbx_out, qbx_out != NULL ? nb : 0u},
        {qby_out, qby_out != NULL ? nb : 0u},
        {sed_summary_out,
         sed_summary_out != NULL ? BM_HYDRO_SED_SUM_STRIDE * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    // Validate inputs strictly: NONFINITE > RANGE
    uint32_t vflags = 0u;
    double sol_init = 0.0, bed_init = 0.0;
    const double cell_area = (double)params->dx * (double)params->dy;
    for (size_t i = 0u; i < n; i++) {
        float hv = h_in[i], uv = u_in[i], vv = v_in[i], cv = c_in[i],
              zv = zb_in[i];
        if (!isfinite(hv) || !isfinite(uv) || !isfinite(vv) || !isfinite(cv) ||
            !isfinite(zv)) {
            vflags |= HYD_ST_NONFINITE;
        } else if (hv < 0.0f || cv < 0.0f) {
            vflags |= HYD_ST_RANGE;
        } else {
            sol_init += (double)hv * (double)cv;
            bed_init += (double)zv;
        }
    }
    if (vflags != 0u) return flags_to_status(vflags);
    sol_init *= cell_area;
    bed_init *= cell_area;

    const int first_order =
        (params->flags & BM_HYDRO_SED_FLAG_FIRST_ORDER) != 0u;
    // Scratch: dxx, dyy, dxy, qbx0, qby0, qbmag0, ca, zba, [cb, zbb if RK2]
    const size_t n_sc = first_order ? 8u : 10u;
    if ((uint64_t)n_sc * nb > HYD_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    int sc_slot = -1;
    float *sc = (float *)hyd_scratch_alloc(n_sc * nb, &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    float *dxx = sc, *dyy = dxx + n, *dxy = dyy + n;
    float *qbx0 = dxy + n, *qby0 = qbx0 + n, *qbmag0 = qby0 + n;
    float *ca = qbmag0 + n, *zba = ca + n;
    float *cb = first_order ? NULL : zba + n;
    float *zbb = first_order ? NULL : cb + n;

    const float g = params->gravity == 0.0f ? 9.80665f : params->gravity;
    const float rw = params->rho_w == 0.0f ? 1000.0f : params->rho_w;
    const float rs = params->rho_s == 0.0f ? 2650.0f : params->rho_s;
    const float d50 = params->d50 == 0.0f ? 1.0e-3f : params->d50;
    const float h_dry = params->h_dry == 0.0f ? 1.0e-6f : params->h_dry;
    const float s_sub = (rs - rw) / rw;
    const float om_por = 1.0f - params->porosity;
    const float n2 = params->manning_n * params->manning_n;
    const float mpm_scale =
        params->mpm_coeff > 0.0f
            ? params->mpm_coeff * sqrtf((s_sub * g) * (d50 * d50 * d50))
            : 0.0f;
    const float sh_den = s_sub * d50;

    // Precompute hydrodynamic dispersion tensor & MPM bedload vector
    double qb_max = 0.0;
    for (size_t i = 0u; i < n; i++) {
        float hv = h_in[i], uv = u_in[i], vv = v_in[i];
        float sp = hypotf(uv, vv);
        float dl = params->d_long + (params->alpha_l > 0.0f ? params->alpha_l * sp : 0.0f);
        float dt_d =
            params->d_trans + (params->alpha_t > 0.0f ? params->alpha_t * sp : 0.0f);
        if (sp > 1.0e-12f) {
            float ex = uv / sp, ey = vv / sp;
            dxx[i] = dl * ex * ex + dt_d * ey * ey;
            dyy[i] = dl * ey * ey + dt_d * ex * ex;
            dxy[i] = (dl - dt_d) * ex * ey;
        } else {
            dxx[i] = dl;
            dyy[i] = dt_d;
            dxy[i] = 0.0f;
        }
        float qx = 0.0f, qy = 0.0f, qm = 0.0f;
        if (hv > h_dry && sp > 1.0e-12f && n2 > 0.0f && mpm_scale > 0.0f) {
            float h13 = hyd_cbrt_pos_f32(hv);
            float th_s = (n2 * (sp * sp)) / (sh_den * h13);
            if (th_s > params->theta_crit) {
                float ex = th_s - params->theta_crit;
                qm = mpm_scale * ex * sqrtf(ex);
                qx = qm * (uv / sp);
                qy = qm * (vv / sp);
            }
        }
        if (!isfinite(dl) || !isfinite(dt_d) || !isfinite(dxx[i]) ||
            !isfinite(dyy[i]) || !isfinite(dxy[i]) || !isfinite(qm) ||
            !isfinite(qx) || !isfinite(qy)) {
            hyd_scratch_free(sc, sc_slot);
            return BM_ERR_NONFINITE;
        }
        qbx0[i] = qx;
        qby0[i] = qy;
        qbmag0[i] = qm;
        if ((double)qm > qb_max) qb_max = (double)qm;
        if (qbx_out != NULL) qbx_out[i] = qx;
        if (qby_out != NULL) qby_out[i] = qy;
    }

    memcpy(ca, c_in, nb);
    memcpy(zba, zb_in, nb);

    const float decay_fac =
        params->k_decay > 0.0f ? expf(-params->k_decay * params->dt) : 1.0f;
    uint32_t parts = resolve_threads(params->threads, ny, 8u);
    sed_step_ctx sctx;
    memset(&sctx, 0, sizeof sctx);
    sctx.h = h_in;
    sctx.u = u_in;
    sctx.v = v_in;
    sctx.dxx = dxx;
    sctx.dyy = dyy;
    sctx.dxy = dxy;
    sctx.qbx0 = qbx0;
    sctx.qby0 = qby0;
    sctx.qbmag0 = qbmag0;
    sctx.nx = nx;
    sctx.ny = ny;
    sctx.parts = parts;
    sctx.dx = params->dx;
    sctx.dy = params->dy;
    sctx.dt = params->dt;
    sctx.decay_fac = decay_fac;
    sctx.om_por = om_por;
    sctx.beta_slope = params->beta_slope;
    sctx.h_dry = h_dry;
    sctx.periodic = (params->flags & BM_HYDRO_SED_FLAG_PERIODIC) != 0u;
    sctx.first_order = first_order;
    sctx.van_leer = (params->flags & BM_HYDRO_SED_FLAG_VAN_LEER) != 0u;
    atomic_init(&sctx.st_flags, 0u);

    float *cur_c = ca, *cur_z = zba, *nxt_c = c_out, *nxt_z = zb_out;
    for (uint32_t step = 0u; step < params->n_steps; step++) {
        if (first_order) {
            sctx.c_src = cur_c;
            sctx.zb_src = cur_z;
            sctx.c_dst = nxt_c;
            sctx.zb_dst = nxt_z;
            sctx.stage_mode = 0;
            if (parts > 1u) bm_sme_pool_run(sed_stage_worker, &sctx, parts);
            else sed_stage_worker(&sctx, 0u);
        } else {
            sctx.c_src = cur_c;
            sctx.zb_src = cur_z;
            sctx.c_dst = cb;
            sctx.zb_dst = zbb;
            sctx.stage_mode = 1;
            if (parts > 1u) bm_sme_pool_run(sed_stage_worker, &sctx, parts);
            else sed_stage_worker(&sctx, 0u);

            sctx.c_src = cb;
            sctx.zb_src = zbb;
            sctx.c_base = cur_c;
            sctx.zb_base = cur_z;
            sctx.c_dst = nxt_c;
            sctx.zb_dst = nxt_z;
            sctx.stage_mode = 2;
            if (parts > 1u) bm_sme_pool_run(sed_stage_worker, &sctx, parts);
            else sed_stage_worker(&sctx, 0u);
        }
        float *tc = cur_c;
        cur_c = nxt_c;
        nxt_c = tc;
        float *tz = cur_z;
        cur_z = nxt_z;
        nxt_z = tz;
        if (atomic_load_explicit(&sctx.st_flags, memory_order_relaxed) != 0u) {
            break;
        }
    }

    uint32_t rf = atomic_load_explicit(&sctx.st_flags, memory_order_relaxed);
    if (rf == 0u && cur_c != c_out) {
        memcpy(c_out, cur_c, nb);
        memcpy(zb_out, cur_z, nb);
    }
    hyd_scratch_free(sc, sc_slot);
    if (rf != 0u) return flags_to_status(rf);

    if (sed_summary_out != NULL || info != NULL) {
        double sol_fin = 0.0, bed_fin = 0.0, c_max = 0.0;
        double s_sc = 0.0, s_ss = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double cv = (double)c_out[i], zv = (double)zb_out[i];
            sol_fin += (double)h_in[i] * cv;
            bed_fin += zv;
            if (cv > c_max) c_max = cv;
            ssq_add(&s_sc, &s_ss, cv);
        }
        sol_fin *= cell_area;
        bed_fin *= cell_area;
        double sol_exp = sol_init * exp(-(double)params->k_decay *
                                        (double)params->dt *
                                        (double)params->n_steps);
        double sol_rel = fabs(sol_fin - sol_exp) / (fabs(sol_exp) + 1.0e-12);
        double bed_rel = fabs(bed_fin - bed_init) / (fabs(bed_init) + 1.0e-12);
        if (sed_summary_out != NULL) {
            sed_summary_out[0] = (float)sol_init;
            sed_summary_out[1] = (float)sol_fin;
            sed_summary_out[2] = (float)sol_rel;
            sed_summary_out[3] = (float)bed_init;
            sed_summary_out[4] = (float)bed_fin;
            sed_summary_out[5] = (float)bed_rel;
            sed_summary_out[6] = (float)c_max;
            sed_summary_out[7] = (float)qb_max;
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = (uint32_t)n;
            info->iters_used = params->n_steps;
            info->total_value = sol_fin;
            info->aux_value = bed_rel;
            info->output_rms = ssq_rms(s_sc, s_ss, n);
            info->output_peak = c_max;
        }
    }
    return BM_OK;
}
