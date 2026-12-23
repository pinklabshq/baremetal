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

#include <baremetal/biomed.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Biomechanics, Cardiac
// Electrophysiology, Hemodynamics, Soft-Tissue HGO, PBPK/PD, Musculoskeletal,
// and Pennes Bio-Heat engine. Zero SVE outside streaming mode; zero Apple
// compute frameworks.

#define BM_BIO_HIDDEN __attribute__((visibility("hidden")))
#define BM_BIO_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define BM_BIO_ST_NONFINITE 1u
#define BM_BIO_ST_RANGE 2u
#define BM_BIO_ST_MEMORY 4u
#define BM_BIO_PI 3.14159265358979323846264338327950288
#define BM_BIO_LN2 0.69314718055994530941723212145817657
#define BM_BIO_LN4 1.38629436111989061883446424291635314
#define BM_BIO_ROS2_GAMMA 0.29289321881345247559915563789515096

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_bio_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_bio_pcores = 1u;

static void detect_bio_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_BIOMED_MAX_THREADS) cores = BM_BIOMED_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_bio_pcores = cores;
}

BM_BIO_HIDDEN uint32_t bm_biomed_pcores(void)
{
    pthread_once(&g_bio_pcores_once, detect_bio_pcores);
    return g_bio_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_biomed_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define BIO_TLS_SLOTS 16u

typedef struct bio_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} bio_tls_slot;

typedef struct bio_tls_pool {
    bio_tls_slot slots[BIO_TLS_SLOTS];
} bio_tls_pool;

static pthread_once_t g_bio_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_bio_tls_key;

static void bio_tls_destroy(void *p)
{
    bio_tls_pool *tp = (bio_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < BIO_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void bio_tls_key_init(void)
{
    pthread_key_create(&g_bio_tls_key, bio_tls_destroy);
}

static void *bio_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_bio_tls_once, bio_tls_key_init);
        bio_tls_pool *tp = (bio_tls_pool *)pthread_getspecific(g_bio_tls_key);
        if (tp == NULL) {
            tp = (bio_tls_pool *)calloc(1u, sizeof(bio_tls_pool));
            if (tp != NULL) pthread_setspecific(g_bio_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < BIO_TLS_SLOTS; i++) {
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

static void bio_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < BIO_TLS_SLOTS) {
        bio_tls_pool *tp = (bio_tls_pool *)pthread_getspecific(g_bio_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Safe Math & Scaled SSQ Helpers
// ---------------------------------------------------------------------------

typedef struct bio_ptr_range {
    const void *ptr;
    size_t len;
} bio_ptr_range;

static inline int ptr_ranges_overlap(bio_ptr_range a, bio_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const bio_ptr_range *outs, size_t n_outs,
                              const bio_ptr_range *ins, size_t n_ins)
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
    if ((fl & BM_BIO_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & BM_BIO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & BM_BIO_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

static inline int neon_all_finite_f32(float32x4_t v)
{
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bits = vreinterpretq_u32_f32(v);
    uint32x4_t inf_nan = vceqq_u32(vandq_u32(bits, exp_mask), exp_mask);
    return vmaxvq_u32(inf_nan) == 0u;
}

static int bio_all_finite_f32(const float *a, size_t n)
{
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        if (!neon_all_finite_f32(vld1q_f32(a + i))) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static inline double one_minus_exp_neg_d(double r)
{
    if (r <= 0.0) return 0.0;
    if (r < 1e-4) {
        return r * (1.0 - r * (0.5 - r * ((1.0 / 6.0) - r * (1.0 / 24.0))));
    }
    return -expm1(-r);
}

static inline double phi1_neg_d(double r)
{
    if (r <= 0.0) return 1.0;
    if (r < 1e-4) {
        return 1.0 - r * (0.5 - r * ((1.0 / 6.0) -
                                     r * ((1.0 / 24.0) - r * (1.0 / 120.0))));
    }
    return (-expm1(-r)) / r;
}

static inline double minmod_d(double a, double b)
{
    if (a * b <= 0.0) return 0.0;
    return fabs(a) < fabs(b) ? a : b;
}

static inline double harmonic_k_d(double k0, double k1)
{
    if (k0 == k1) return k0;
    double half_sum = 0.5 * k0 + 0.5 * k1;
    return k0 * (k1 / half_sum);
}

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Checks (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_biomed_cardiac_params bm_biomed_cardiac_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dx,
    float dt)
{
    bm_biomed_cardiac_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.nz = nz == 0u ? 1u : nz;
    p.n_steps = n_steps;
    p.ionic_model = BM_BIOMED_IONIC_ALIEV_PANFILOV;
    p.dx = dx;
    p.dy = dx;
    p.dz = dx;
    p.dt = dt;
    p.d_par = 0.04f;
    p.d_perp = 0.01f;
    p.k_ap = 8.0f;
    p.a_ap = 0.15f;
    p.eps0 = 0.002f;
    p.mu1 = 0.2f;
    p.mu2 = 0.3f;
    p.tau_in = 0.3f;
    p.tau_out = 6.0f;
    p.tau_open = 120.0f;
    p.tau_close = 150.0f;
    p.v_gate = 0.13f;
    p.stim_start = 0.0f;
    p.stim_end = 1.0f;
    p.v_act_thresh = 0.5f;
    p.v_rep_thresh = 0.1f;
    return p;
}

bm_biomed_hemodyn_params bm_biomed_hemodyn_params_default(
    uint32_t n_vessels, uint32_t n_cells, uint32_t n_steps, float dx, float dt)
{
    bm_biomed_hemodyn_params p;
    memset(&p, 0, sizeof p);
    p.n_vessels = n_vessels;
    p.n_cells = n_cells;
    p.n_steps = n_steps;
    p.dx = dx;
    p.dt = dt;
    p.rho = 1060.0f;
    p.mu = 0.004f;
    p.p_ext = 0.0f;
    p.period = 0.8f;
    p.t_sys = 0.3f;
    return p;
}

bm_biomed_hgo_params bm_biomed_hgo_params_default(uint32_t n_points)
{
    bm_biomed_hgo_params p;
    memset(&p, 0, sizeof p);
    p.n_points = n_points;
    p.mu = 3000.0f;
    p.kappa_bulk = 100000.0f;
    p.k1 = 2363.2f;
    p.k2 = 0.8393f;
    p.dispersion = 0.226f;
    p.a04[0] = 0.86602540f;
    p.a04[1] = 0.5f;
    p.a04[2] = 0.0f;
    p.a06[0] = 0.86602540f;
    p.a06[1] = -0.5f;
    p.a06[2] = 0.0f;
    return p;
}

bm_biomed_pbpk_params bm_biomed_pbpk_params_default(
    uint32_t n_patients, uint32_t n_steps, float dt)
{
    bm_biomed_pbpk_params p;
    memset(&p, 0, sizeof p);
    p.n_patients = n_patients;
    p.n_steps = n_steps;
    p.n_doses = 1u;
    p.dt = dt;
    p.dose_interval = 12.0f;
    p.e0 = 0.0f;
    return p;
}

bm_biomed_muscle_params bm_biomed_muscle_params_default(
    uint32_t n_frames, uint32_t n_muscles, uint32_t n_dofs)
{
    bm_biomed_muscle_params p;
    memset(&p, 0, sizeof p);
    p.n_frames = n_frames;
    p.n_muscles = n_muscles;
    p.n_dofs = n_dofs;
    p.max_iters = 32u;
    p.hill_af = 0.25f;
    p.tol = 1e-5f;
    p.reserve_reg = 0.0f;
    return p;
}

bm_biomed_bioheat_params bm_biomed_bioheat_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dx,
    float dt)
{
    bm_biomed_bioheat_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.nz = nz;
    p.n_steps = n_steps;
    p.bc = BM_BIOMED_BC_NEUMANN;
    p.dx = dx;
    p.dy = dx;
    p.dz = dx;
    p.dt = dt;
    p.rho_c = 3.6e6f;
    p.rho_b_cb = 3.84e6f;
    p.t_arterial = 37.0f;
    p.q_met = 420.0f;
    p.k_uniform = 0.5f;
    p.omega_b0 = 0.005f;
    p.stasis_beta = 1.0f;
    p.arrh_a = 7.39e37f;
    p.arrh_ea = 2.577e5f;
    p.gas_r = 8.3144626f;
    p.temp_kelvin_offset = 273.15f;
    return p;
}

bm_status bm_biomed_cardiac_params_check(const bm_biomed_cardiac_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->dz) ||
        !isfinite(p->dt) || !isfinite(p->d_par) || !isfinite(p->d_perp) ||
        !isfinite(p->k_ap) || !isfinite(p->a_ap) || !isfinite(p->eps0) ||
        !isfinite(p->mu1) || !isfinite(p->mu2) || !isfinite(p->tau_in) ||
        !isfinite(p->tau_out) || !isfinite(p->tau_open) ||
        !isfinite(p->tau_close) || !isfinite(p->v_gate) ||
        !isfinite(p->stim_start) || !isfinite(p->stim_end) ||
        !isfinite(p->v_act_thresh) || !isfinite(p->v_rep_thresh)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_BIOMED_MAX_THREADS ||
        (p->ionic_model != BM_BIOMED_IONIC_ALIEV_PANFILOV &&
         p->ionic_model != BM_BIOMED_IONIC_MITCHELL_SCHAEFFER)) {
        return BM_ERR_ARG;
    }
    if (p->nx < 4u || p->nx > BM_BIOMED_MAX_CARDIAC_XY || p->ny < 4u ||
        p->ny > BM_BIOMED_MAX_CARDIAC_XY || p->nz == 0u ||
        p->nz > BM_BIOMED_MAX_CARDIAC_Z || p->n_steps == 0u ||
        p->n_steps > BM_BIOMED_MAX_CARDIAC_STEPS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || !(p->dz > 0.0f) ||
        !(p->dt > 0.0f) || p->d_par < 0.0f || p->d_perp < 0.0f ||
        p->stim_start < 0.0f || p->stim_end < p->stim_start ||
        !(p->v_rep_thresh > 0.0f) || !(p->v_act_thresh > p->v_rep_thresh) ||
        p->v_act_thresh >= 1.5f) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(1.0f / p->dx) || !isfinite(1.0f / p->dy) ||
        !isfinite(1.0f / p->dz) || !isfinite(p->dx * p->dx) ||
        !isfinite(p->dy * p->dy) || !isfinite(p->dz * p->dz) ||
        !isfinite(1.0f / (p->dx * p->dx)) ||
        !isfinite(1.0f / (p->dy * p->dy)) ||
        !isfinite(1.0f / (p->dz * p->dz)) || !isfinite(p->d_par - p->d_perp)) {
        return BM_ERR_RANGE;
    }
    if (p->ionic_model == BM_BIOMED_IONIC_ALIEV_PANFILOV) {
        if (!(p->k_ap > 0.0f) || !(p->a_ap > 0.0f) || !(p->a_ap < 1.0f) ||
            p->eps0 < 0.0f || p->mu1 < 0.0f || !(p->mu2 > 0.0f) ||
            !isfinite(1.0f / p->mu2)) {
            return BM_ERR_RANGE;
        }
    } else {
        if (!(p->tau_in > 0.0f) || !(p->tau_out > 0.0f) ||
            !(p->tau_open > 0.0f) || !(p->tau_close > 0.0f) ||
            !(p->v_gate > 0.0f) || !(p->v_gate < 1.0f) ||
            !isfinite(1.0f / p->tau_in) || !isfinite(1.0f / p->tau_out) ||
            !isfinite(p->dt / p->tau_open) ||
            !isfinite(p->dt / p->tau_close)) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t n = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (n * 10ull * sizeof(float) > BM_BIO_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_biomed_hemodyn_params_check(const bm_biomed_hemodyn_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dx) || !isfinite(p->dt) || !isfinite(p->rho) ||
        !isfinite(p->mu) || !isfinite(p->p_ext) || !isfinite(p->period) ||
        !isfinite(p->t_sys)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_BIOMED_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_vessels == 0u || p->n_cells < 8u ||
        p->n_cells > BM_BIOMED_MAX_HEMO_CELLS || p->n_steps == 0u ||
        p->n_steps > BM_BIOMED_MAX_HEMO_STEPS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dt > 0.0f) || !(p->rho > 0.0f) ||
        p->mu < 0.0f || !(p->period > 0.0f) || !(p->t_sys > 0.0f) ||
        p->t_sys > p->period) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(p->dt / p->dx) || !isfinite(1.0f / p->rho) ||
        !isfinite(1.0f / p->period) || !isfinite(1.0f / p->t_sys) ||
        !isfinite((float)(8.0 * BM_BIO_PI * (double)p->mu / (double)p->rho))) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes =
        (uint64_t)p->n_vessels * (uint64_t)p->n_cells * 6ull * sizeof(float);
    if (bytes > BM_BIO_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_biomed_hgo_params_check(const bm_biomed_hgo_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->mu) || !isfinite(p->kappa_bulk) || !isfinite(p->k1) ||
        !isfinite(p->k2) || !isfinite(p->dispersion) || !isfinite(p->a04[0]) ||
        !isfinite(p->a04[1]) || !isfinite(p->a04[2]) || !isfinite(p->a06[0]) ||
        !isfinite(p->a06[1]) || !isfinite(p->a06[2])) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_BIOMED_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_points == 0u || p->mu < 0.0f || p->kappa_bulk < 0.0f ||
        p->k1 < 0.0f || !(p->k2 > 0.0f) || p->dispersion < 0.0f ||
        (double)p->dispersion > (1.0 / 3.0) + 1e-6) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(1.0f / p->k2) || !isfinite(p->k1 / (2.0f * p->k2))) {
        return BM_ERR_RANGE;
    }
    double n4 = (double)p->a04[0] * (double)p->a04[0] +
                (double)p->a04[1] * (double)p->a04[1] +
                (double)p->a04[2] * (double)p->a04[2];
    double n6 = (double)p->a06[0] * (double)p->a06[0] +
                (double)p->a06[1] * (double)p->a06[1] +
                (double)p->a06[2] * (double)p->a06[2];
    if (!(n4 > 0.0) || !isfinite(n4) || !(n6 > 0.0) || !isfinite(n6)) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = (uint64_t)p->n_points * 68ull * sizeof(float);
    if (bytes > BM_BIO_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_biomed_pbpk_params_check(const bm_biomed_pbpk_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dt) || !isfinite(p->dose_interval) || !isfinite(p->e0)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_BIOMED_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_patients == 0u || p->n_steps == 0u ||
        p->n_steps > BM_BIOMED_MAX_PBPK_STEPS || p->n_doses == 0u ||
        p->n_doses > BM_BIOMED_MAX_PBPK_DOSES || !(p->dt > 0.0f) ||
        !(p->dose_interval > 0.0f)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(1.0f / p->dt) || !isfinite(1.0f / p->dose_interval) ||
        !isfinite((float)((double)p->n_steps * (double)p->dt))) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = (uint64_t)p->n_patients *
                     (48ull + 2ull * (uint64_t)p->n_steps) * sizeof(float);
    if (bytes > BM_BIO_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_biomed_muscle_params_check(const bm_biomed_muscle_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->hill_af) || !isfinite(p->tol) ||
        !isfinite(p->reserve_reg)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_BIOMED_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_frames == 0u || p->n_muscles < 2u ||
        p->n_muscles > BM_BIOMED_MAX_MUSCLES || p->n_dofs == 0u ||
        p->n_dofs > BM_BIOMED_MAX_DOFS || p->n_dofs > p->n_muscles ||
        p->max_iters == 0u || p->max_iters > BM_BIOMED_MAX_MUSCLE_ITERS ||
        !(p->hill_af > 0.0f) || !(p->tol > 0.0f) || p->reserve_reg < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(1.0f / p->hill_af)) return BM_ERR_RANGE;
    uint64_t per_frame = (uint64_t)p->n_muscles * (8ull + (uint64_t)p->n_dofs) +
                         (uint64_t)p->n_dofs + 1ull;
    if ((uint64_t)p->n_frames * per_frame * sizeof(float) >
        BM_BIO_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_biomed_bioheat_params_check(const bm_biomed_bioheat_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->dz) ||
        !isfinite(p->dt) || !isfinite(p->rho_c) || !isfinite(p->rho_b_cb) ||
        !isfinite(p->t_arterial) || !isfinite(p->q_met) ||
        !isfinite(p->k_uniform) || !isfinite(p->omega_b0) ||
        !isfinite(p->stasis_beta) || !isfinite(p->arrh_a) ||
        !isfinite(p->arrh_ea) || !isfinite(p->gas_r) ||
        !isfinite(p->temp_kelvin_offset)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_BIOMED_MAX_THREADS ||
        (p->bc != BM_BIOMED_BC_NEUMANN && p->bc != BM_BIOMED_BC_DIRICHLET)) {
        return BM_ERR_ARG;
    }
    if (p->nx < 4u || p->nx > BM_BIOMED_MAX_BIOHEAT_DIM || p->ny < 4u ||
        p->ny > BM_BIOMED_MAX_BIOHEAT_DIM || p->nz < 4u ||
        p->nz > BM_BIOMED_MAX_BIOHEAT_DIM || p->n_steps == 0u ||
        p->n_steps > BM_BIOMED_MAX_BIOHEAT_STEPS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || !(p->dz > 0.0f) ||
        !(p->dt > 0.0f) || !(p->rho_c > 0.0f) || !(p->rho_b_cb > 0.0f) ||
        !(p->k_uniform > 0.0f) || p->omega_b0 < 0.0f || p->stasis_beta < 0.0f ||
        p->arrh_a < 0.0f || p->arrh_ea < 0.0f || !(p->gas_r > 0.0f) ||
        !((double)p->t_arterial + (double)p->temp_kelvin_offset > 1.0)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(p->dx * p->dx) || !isfinite(p->dy * p->dy) ||
        !isfinite(p->dz * p->dz) || !isfinite(1.0f / (p->dx * p->dx)) ||
        !isfinite(1.0f / (p->dy * p->dy)) ||
        !isfinite(1.0f / (p->dz * p->dz)) || !isfinite(p->dt / p->rho_c) ||
        !isfinite(p->rho_b_cb / p->rho_c) ||
        !isfinite(p->arrh_ea / p->gas_r)) {
        return BM_ERR_RANGE;
    }
    uint64_t n = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (n * 9ull * sizeof(float) > BM_BIO_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

// ===========================================================================
// PILLAR 1 CPU: 2D/3D Anisotropic Cardiac Electrophysiology Monodomain PDE
// ===========================================================================

static inline double cardiac_i_ion_d(double v, double w,
                                     const bm_biomed_cardiac_params *p)
{
    if (p->ionic_model == BM_BIOMED_IONIC_ALIEV_PANFILOV) {
        return -(double)p->k_ap * v * (v - (double)p->a_ap) * (v - 1.0) -
               v * w;
    }
    return (w * v * v * (1.0 - v)) / (double)p->tau_in - v / (double)p->tau_out;
}

static inline double cardiac_rush_larsen_w_d(double v, double w, double h,
                                             const bm_biomed_cardiac_params *p,
                                             uint32_t *fl)
{
    if (p->ionic_model == BM_BIOMED_IONIC_ALIEV_PANFILOV) {
        double den = (double)p->mu2 + v;
        if (!(den > 1e-5)) {
            *fl |= BM_BIO_ST_RANGE;
            return w;
        }
        double eps = (double)p->eps0 + ((double)p->mu1 * w) / den;
        if (!(eps >= 0.0) || !isfinite(eps)) {
            *fl |= (!isfinite(eps) ? BM_BIO_ST_NONFINITE : BM_BIO_ST_RANGE);
            return w;
        }
        double w_inf = -(double)p->k_ap * v * (v - (double)p->a_ap - 1.0);
        double r = eps * h;
        return w + (w_inf - w) * one_minus_exp_neg_d(r);
    }
    if (v < (double)p->v_gate) {
        double r = h / (double)p->tau_open;
        return w + (1.0 - w) * one_minus_exp_neg_d(r);
    }
    return w * exp(-h / (double)p->tau_close);
}

typedef struct cardiac_step_job {
    const float *v_cur;
    const float *w_cur;
    const float *fib_norm; // NULL or [3, N] normalized
    const float *stim_in;
    float *v_nxt;
    float *w_nxt;
    float *act_buf;
    float *apd_buf;
    const bm_biomed_cardiac_params *p;
    uint32_t step;
    uint32_t nthreads;
    int stim_on;
    _Atomic uint32_t err_flags;
} cardiac_step_job;

static void cardiac_step_worker(void *ctx, uint32_t tid)
{
    cardiac_step_job *j = (cardiac_step_job *)ctx;
    const uint32_t nthreads = j->nthreads;
    const bm_biomed_cardiac_params *p = j->p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t plane = (size_t)nx * (size_t)ny;
    const size_t total = plane * (size_t)nz;
    const uint32_t rows = ny * nz;
    const uint32_t r0 = (uint32_t)(((uint64_t)rows * tid) / nthreads);
    const uint32_t r1 = (uint32_t)(((uint64_t)rows * (tid + 1u)) / nthreads);
    const double dx = (double)p->dx, dy = (double)p->dy, dz = (double)p->dz;
    const double dt = (double)p->dt, hdt = 0.5 * dt;
    const double d_par = (double)p->d_par, d_perp = (double)p->d_perp;
    const double d_diff = d_par - d_perp;
    const double t_prev = (double)j->step * dt;
    const double v_act = (double)p->v_act_thresh;
    const double v_rep = (double)p->v_rep_thresh;
    const float *fx_a = j->fib_norm;
    const float *fy_a = j->fib_norm != NULL ? j->fib_norm + total : NULL;
    const float *fz_a = j->fib_norm != NULL ? j->fib_norm + 2u * total : NULL;
    const float *vc = j->v_cur;
    uint32_t lfl = 0u;

    for (uint32_t row = r0; row < r1; row++) {
        uint32_t z = row / ny;
        uint32_t y = row - z * ny;
        uint32_t ym = y > 0u ? y - 1u : 0u;
        uint32_t yp = y + 1u < ny ? y + 1u : ny - 1u;
        uint32_t zm = z > 0u ? z - 1u : 0u;
        uint32_t zp = z + 1u < nz ? z + 1u : nz - 1u;
        size_t base = (size_t)z * plane + (size_t)y * nx;

        for (uint32_t x = 0u; x < nx; x++) {
            size_t idx = base + x;
            double v0 = (double)vc[idx];
            double w0 = (double)j->w_cur[idx];
            double lap = 0.0;

            if (fx_a == NULL) {
                double fx_p = (x + 1u < nx) ? d_par * ((double)vc[idx + 1u] - v0) / dx : 0.0;
                double fx_m = (x > 0u) ? d_par * (v0 - (double)vc[idx - 1u]) / dx : 0.0;
                double fy_p = (y + 1u < ny)
                                  ? d_perp * ((double)vc[(size_t)z * plane + (size_t)(y + 1u) * nx + x] - v0) / dy
                                  : 0.0;
                double fy_m = (y > 0u)
                                  ? d_perp * (v0 - (double)vc[(size_t)z * plane + (size_t)(y - 1u) * nx + x]) / dy
                                  : 0.0;
                lap = (fx_p - fx_m) / dx + (fy_p - fy_m) / dy;
                if (nz > 1u) {
                    double fz_p = (z + 1u < nz)
                                      ? d_perp * ((double)vc[(size_t)(z + 1u) * plane + (size_t)y * nx + x] - v0) / dz
                                      : 0.0;
                    double fz_m = (z > 0u)
                                      ? d_perp * (v0 - (double)vc[(size_t)(z - 1u) * plane + (size_t)y * nx + x]) / dz
                                      : 0.0;
                    lap += (fz_p - fz_m) / dz;
                }
            } else {
                uint32_t xm = x > 0u ? x - 1u : 0u;
                uint32_t xp = x + 1u < nx ? x + 1u : nx - 1u;
                double fx0 = (double)fx_a[idx], fy0 = (double)fy_a[idx], fz0 = (double)fz_a[idx];
                double dxx0 = d_perp + d_diff * fx0 * fx0;
                double dyy0 = d_perp + d_diff * fy0 * fy0;
                double dzz0 = d_perp + d_diff * fz0 * fz0;
                double dxy0 = d_diff * fx0 * fy0;
                double dxz0 = d_diff * fx0 * fz0;
                double dyz0 = d_diff * fy0 * fz0;

                double gx0 = ((double)vc[base + xp] - (double)vc[base + xm]) / (2.0 * dx);
                double gy0 = ((double)vc[(size_t)z * plane + (size_t)yp * nx + x] -
                              (double)vc[(size_t)z * plane + (size_t)ym * nx + x]) /
                             (2.0 * dy);
                double gz0 = nz > 1u ? ((double)vc[(size_t)zp * plane + (size_t)y * nx + x] -
                                        (double)vc[(size_t)zm * plane + (size_t)y * nx + x]) /
                                           (2.0 * dz)
                                     : 0.0;

                double flux_xp = 0.0, flux_xm = 0.0, flux_yp = 0.0, flux_ym = 0.0;
                double flux_zp = 0.0, flux_zm = 0.0;

                if (x + 1u < nx) {
                    size_t inb = idx + 1u;
                    double fxb = (double)fx_a[inb], fyb = (double)fy_a[inb], fzb = (double)fz_a[inb];
                    double dxx = 0.5 * (dxx0 + (d_perp + d_diff * fxb * fxb));
                    double dxy = 0.5 * (dxy0 + d_diff * fxb * fyb);
                    double gxn = ((double)vc[inb] - v0) / dx;
                    double gyn = 0.5 * (gy0 + ((double)vc[(size_t)z * plane + (size_t)yp * nx + (x + 1u)] -
                                               (double)vc[(size_t)z * plane + (size_t)ym * nx + (x + 1u)]) /
                                                  (2.0 * dy));
                    flux_xp = dxx * gxn + dxy * gyn;
                    if (nz > 1u) {
                        double dxz = 0.5 * (dxz0 + d_diff * fxb * fzb);
                        double gzn = 0.5 * (gz0 + ((double)vc[(size_t)zp * plane + (size_t)y * nx + (x + 1u)] -
                                                   (double)vc[(size_t)zm * plane + (size_t)y * nx + (x + 1u)]) /
                                                      (2.0 * dz));
                        flux_xp += dxz * gzn;
                    }
                }
                if (x > 0u) {
                    size_t inb = idx - 1u;
                    double fxb = (double)fx_a[inb], fyb = (double)fy_a[inb], fzb = (double)fz_a[inb];
                    double dxx = 0.5 * (dxx0 + (d_perp + d_diff * fxb * fxb));
                    double dxy = 0.5 * (dxy0 + d_diff * fxb * fyb);
                    double gxn = (v0 - (double)vc[inb]) / dx;
                    double gyn = 0.5 * (gy0 + ((double)vc[(size_t)z * plane + (size_t)yp * nx + (x - 1u)] -
                                               (double)vc[(size_t)z * plane + (size_t)ym * nx + (x - 1u)]) /
                                                  (2.0 * dy));
                    flux_xm = dxx * gxn + dxy * gyn;
                    if (nz > 1u) {
                        double dxz = 0.5 * (dxz0 + d_diff * fxb * fzb);
                        double gzn = 0.5 * (gz0 + ((double)vc[(size_t)zp * plane + (size_t)y * nx + (x - 1u)] -
                                                   (double)vc[(size_t)zm * plane + (size_t)y * nx + (x - 1u)]) /
                                                      (2.0 * dz));
                        flux_xm += dxz * gzn;
                    }
                }
                if (y + 1u < ny) {
                    size_t rowb = (size_t)z * plane + (size_t)(y + 1u) * nx;
                    size_t inb = rowb + x;
                    double fxb = (double)fx_a[inb], fyb = (double)fy_a[inb], fzb = (double)fz_a[inb];
                    double dyy = 0.5 * (dyy0 + (d_perp + d_diff * fyb * fyb));
                    double dxy = 0.5 * (dxy0 + d_diff * fxb * fyb);
                    double gyn = ((double)vc[inb] - v0) / dy;
                    double gxn = 0.5 * (gx0 + ((double)vc[rowb + xp] - (double)vc[rowb + xm]) / (2.0 * dx));
                    flux_yp = dxy * gxn + dyy * gyn;
                    if (nz > 1u) {
                        double dyz = 0.5 * (dyz0 + d_diff * fyb * fzb);
                        double gzn = 0.5 * (gz0 + ((double)vc[(size_t)zp * plane + (size_t)(y + 1u) * nx + x] -
                                                   (double)vc[(size_t)zm * plane + (size_t)(y + 1u) * nx + x]) /
                                                      (2.0 * dz));
                        flux_yp += dyz * gzn;
                    }
                }
                if (y > 0u) {
                    size_t rowb = (size_t)z * plane + (size_t)(y - 1u) * nx;
                    size_t inb = rowb + x;
                    double fxb = (double)fx_a[inb], fyb = (double)fy_a[inb], fzb = (double)fz_a[inb];
                    double dyy = 0.5 * (dyy0 + (d_perp + d_diff * fyb * fyb));
                    double dxy = 0.5 * (dxy0 + d_diff * fxb * fyb);
                    double gyn = (v0 - (double)vc[inb]) / dy;
                    double gxn = 0.5 * (gx0 + ((double)vc[rowb + xp] - (double)vc[rowb + xm]) / (2.0 * dx));
                    flux_ym = dxy * gxn + dyy * gyn;
                    if (nz > 1u) {
                        double dyz = 0.5 * (dyz0 + d_diff * fyb * fzb);
                        double gzn = 0.5 * (gz0 + ((double)vc[(size_t)zp * plane + (size_t)(y - 1u) * nx + x] -
                                                   (double)vc[(size_t)zm * plane + (size_t)(y - 1u) * nx + x]) /
                                                      (2.0 * dz));
                        flux_ym += dyz * gzn;
                    }
                }
                if (nz > 1u) {
                    if (z + 1u < nz) {
                        size_t plb = (size_t)(z + 1u) * plane;
                        size_t inb = plb + (size_t)y * nx + x;
                        double fxb = (double)fx_a[inb], fyb = (double)fy_a[inb], fzb = (double)fz_a[inb];
                        double dzz = 0.5 * (dzz0 + (d_perp + d_diff * fzb * fzb));
                        double dxz = 0.5 * (dxz0 + d_diff * fxb * fzb);
                        double dyz = 0.5 * (dyz0 + d_diff * fyb * fzb);
                        double gzn = ((double)vc[inb] - v0) / dz;
                        double gxn = 0.5 * (gx0 + ((double)vc[plb + (size_t)y * nx + xp] -
                                                   (double)vc[plb + (size_t)y * nx + xm]) /
                                                      (2.0 * dx));
                        double gyn = 0.5 * (gy0 + ((double)vc[plb + (size_t)yp * nx + x] -
                                                   (double)vc[plb + (size_t)ym * nx + x]) /
                                                      (2.0 * dy));
                        flux_zp = dxz * gxn + dyz * gyn + dzz * gzn;
                    }
                    if (z > 0u) {
                        size_t plb = (size_t)(z - 1u) * plane;
                        size_t inb = plb + (size_t)y * nx + x;
                        double fxb = (double)fx_a[inb], fyb = (double)fy_a[inb], fzb = (double)fz_a[inb];
                        double dzz = 0.5 * (dzz0 + (d_perp + d_diff * fzb * fzb));
                        double dxz = 0.5 * (dxz0 + d_diff * fxb * fzb);
                        double dyz = 0.5 * (dyz0 + d_diff * fyb * fzb);
                        double gzn = (v0 - (double)vc[inb]) / dz;
                        double gxn = 0.5 * (gx0 + ((double)vc[plb + (size_t)y * nx + xp] -
                                                   (double)vc[plb + (size_t)y * nx + xm]) /
                                                      (2.0 * dx));
                        double gyn = 0.5 * (gy0 + ((double)vc[plb + (size_t)yp * nx + x] -
                                                   (double)vc[plb + (size_t)ym * nx + x]) /
                                                      (2.0 * dy));
                        flux_zm = dxz * gxn + dyz * gyn + dzz * gzn;
                    }
                }
                lap = (flux_xp - flux_xm) / dx + (flux_yp - flux_ym) / dy +
                      (nz > 1u ? (flux_zp - flux_zm) / dz : 0.0);
            }

            double istim = (j->stim_on && j->stim_in != NULL)
                               ? (double)j->stim_in[idx]
                               : 0.0;
            double f_ext = lap + istim;
            double i0 = cardiac_i_ion_d(v0, w0, p);
            double v_mid = v0 + hdt * (i0 + f_ext);
            double w_mid = cardiac_rush_larsen_w_d(v0, w0, hdt, p, &lfl);
            double i_mid = cardiac_i_ion_d(v_mid, w_mid, p);
            double v_new = v0 + dt * (i_mid + f_ext);
            double w_new = cardiac_rush_larsen_w_d(v_mid, w0, dt, p, &lfl);

            float vf = (float)v_new;
            float wf = (float)w_new;
            if (!isfinite(vf) || !isfinite(wf)) {
                lfl |= BM_BIO_ST_NONFINITE;
                vf = 0.0f;
                wf = 0.0f;
            }
            j->v_nxt[idx] = vf;
            j->w_nxt[idx] = wf;

            if (j->act_buf != NULL) {
                if (v0 < v_act && v_new >= v_act && j->act_buf[idx] < 0.0f) {
                    double frac = (v_act - v0) / (v_new - v0);
                    j->act_buf[idx] = (float)(t_prev + frac * dt);
                }
                if (j->apd_buf != NULL && v0 > v_rep && v_new <= v_rep &&
                    j->act_buf[idx] >= 0.0f && j->apd_buf[idx] <= 0.0f) {
                    double frac = (v0 - v_rep) / (v0 - v_new);
                    double t_rep = t_prev + frac * dt;
                    double apd = t_rep - (double)j->act_buf[idx];
                    j->apd_buf[idx] = (float)(apd > 1e-6 ? apd : 1e-6);
                }
            }
        }
    }
    if (lfl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, lfl, memory_order_relaxed);
    }
}

bm_status bm_cpu_biomed_cardiac_f32(
    const float *v_in, const float *w_in, const float *fibers_in,
    const float *stim_in, float *v_out, float *w_out, float *act_time_out,
    float *apd90_out, const bm_biomed_cardiac_params *params,
    bm_biomed_info *info)
{
    bm_status st = bm_biomed_cardiac_params_check(params);
    if (st != BM_OK) return st;
    if (v_in == NULL || w_in == NULL || v_out == NULL || w_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t N =
        (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
    const size_t sz1 = N * sizeof(float);
    const size_t sz3 = 3u * sz1;
    bio_ptr_range ins[4] = {
        {v_in, sz1},
        {w_in, sz1},
        {fibers_in, fibers_in != NULL ? sz3 : 0u},
        {stim_in, stim_in != NULL ? sz1 : 0u},
    };
    bio_ptr_range outs[4] = {
        {v_out, sz1},
        {w_out, sz1},
        {act_time_out, act_time_out != NULL ? sz1 : 0u},
        {apd90_out, apd90_out != NULL ? sz1 : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    // Strict NONFINITE > RANGE validation on all inputs
    uint32_t vfl = 0u;
    if (!bio_all_finite_f32(v_in, N) || !bio_all_finite_f32(w_in, N) ||
        (fibers_in != NULL && !bio_all_finite_f32(fibers_in, 3u * N)) ||
        (stim_in != NULL && !bio_all_finite_f32(stim_in, N))) {
        return BM_ERR_NONFINITE;
    }
    for (size_t i = 0u; i < N; i++) {
        if (w_in[i] < 0.0f) vfl |= BM_BIO_ST_RANGE;
        if (params->ionic_model == BM_BIOMED_IONIC_ALIEV_PANFILOV &&
            !((double)params->mu2 + (double)v_in[i] > 1e-5)) {
            vfl |= BM_BIO_ST_RANGE;
        }
    }

    int fib_slot = -1, ping_slot = -1, act_slot = -1;
    float *fib_norm = NULL;
    if (fibers_in != NULL) {
        fib_norm = (float *)bio_scratch_alloc(sz3, &fib_slot);
        if (fib_norm == NULL) return BM_ERR_MEMORY;
        for (size_t i = 0u; i < N; i++) {
            double fx = (double)fibers_in[i];
            double fy = (double)fibers_in[N + i];
            double fz = (double)fibers_in[2u * N + i];
            double m = hypot(hypot(fx, fy), fz);
            if (!(m > 0.0) || !isfinite(m)) {
                vfl |= (!isfinite(m) ? BM_BIO_ST_NONFINITE : BM_BIO_ST_RANGE);
                fib_norm[i] = 1.0f;
                fib_norm[N + i] = 0.0f;
                fib_norm[2u * N + i] = 0.0f;
            } else {
                fib_norm[i] = (float)(fx / m);
                fib_norm[N + i] = (float)(fy / m);
                fib_norm[2u * N + i] = (float)(fz / m);
            }
        }
    }
    if (vfl != 0u) {
        bio_scratch_free(fib_norm, fib_slot);
        return flags_to_status(vfl);
    }

    float *ping = (float *)bio_scratch_alloc(2u * sz1, &ping_slot);
    if (ping == NULL) {
        bio_scratch_free(fib_norm, fib_slot);
        return BM_ERR_MEMORY;
    }
    float *v_tmp = ping;
    float *w_tmp = ping + N;

    int need_act = (act_time_out != NULL || apd90_out != NULL || info != NULL);
    float *act_buf = act_time_out;
    if (need_act && act_buf == NULL) {
        act_buf = (float *)bio_scratch_alloc(sz1, &act_slot);
        if (act_buf == NULL) {
            bio_scratch_free(ping, ping_slot);
            bio_scratch_free(fib_norm, fib_slot);
            return BM_ERR_MEMORY;
        }
    }
    if (act_buf != NULL) {
        for (size_t i = 0u; i < N; i++) act_buf[i] = -1.0f;
    }
    if (apd90_out != NULL) {
        memset(apd90_out, 0, sz1);
    }

    const uint32_t rows = params->ny * params->nz;
    const uint32_t nt = resolve_threads(params->threads, rows, 8u);
    const uint32_t nsteps = params->n_steps;
    uint32_t err_fl = 0u;

    for (uint32_t s = 0u; s < nsteps; s++) {
        // Choose ping-pong destination so the final step writes directly to
        // v_out / w_out without an extra copy.
        int to_out = (((nsteps - 1u - s) & 1u) == 0u);
        const float *vc = (s == 0u) ? v_in : (to_out ? v_tmp : v_out);
        const float *wc = (s == 0u) ? w_in : (to_out ? w_tmp : w_out);
        float *vn = to_out ? v_out : v_tmp;
        float *wn = to_out ? w_out : w_tmp;

        double t_cur = (double)s * (double)params->dt;
        int stim_on = (stim_in != NULL && t_cur >= (double)params->stim_start &&
                       t_cur < (double)params->stim_end);

        cardiac_step_job job;
        job.v_cur = vc;
        job.w_cur = wc;
        job.fib_norm = fib_norm;
        job.stim_in = stim_in;
        job.v_nxt = vn;
        job.w_nxt = wn;
        job.act_buf = act_buf;
        job.apd_buf = apd90_out;
        job.p = params;
        job.step = s;
        job.nthreads = nt;
        job.stim_on = stim_on;
        atomic_init(&job.err_flags, 0u);

        if (nt <= 1u) {
            cardiac_step_worker(&job, 0u);
        } else {
            bm_sme_pool_run(cardiac_step_worker, &job, nt);
        }
        err_fl |= atomic_load_explicit(&job.err_flags, memory_order_relaxed);
        if (err_fl != 0u) break;
    }

    if (err_fl == 0u && info != NULL) {
        double sum_v = 0.0, sum_w = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t n_act = 0u;
        for (size_t i = 0u; i < N; i++) {
            double v = (double)v_out[i];
            sum_v += v;
            sum_w += (double)w_out[i];
            ssq_add_d(&sc, &ss, v);
            double av = fabs(v);
            if (av > pk) pk = av;
            if (act_buf != NULL && act_buf[i] >= 0.0f) n_act++;
        }
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)N;
        info->iterations = nsteps;
        info->counts[0] = params->nx;
        info->counts[1] = params->ny;
        info->counts[2] = params->nz;
        info->counts[3] = n_act;
        info->total_value = sum_v / (double)N;
        info->aux_value = sum_w / (double)N;
        info->output_rms = ssq_rms_d(sc, ss, N);
        info->output_peak = pk;
    }

    if (act_slot >= 0) bio_scratch_free(act_buf, act_slot);
    bio_scratch_free(ping, ping_slot);
    bio_scratch_free(fib_norm, fib_slot);
    return flags_to_status(err_fl);
}

// ===========================================================================
// PILLAR 2 CPU: 1D Nonlinear Arterial Pulse-Wave Hemodynamics & Windkessel
// ===========================================================================

static inline double hemo_wave_c_d(double a, double beta_2rho)
{
    return sqrt(beta_2rho * sqrt(a));
}

static inline double hemo_flux_q_d(double a, double q, double a0,
                                   double sq_a0, double beta_3rho)
{
    double sq_a = sqrt(a);
    double da = a - a0;
    double p_flux = beta_3rho * (da * (a + sq_a * sq_a0 + a0)) / (sq_a + sq_a0);
    return (q * q) / a + p_flux;
}

static inline double hemo_qin_param_d(double t, double q_mean, double q_amp,
                                      double period, double t_sys)
{
    if (q_amp == 0.0) return q_mean;
    double ph = fmod(t, period);
    if (ph < 0.0) ph += period;
    if (ph < t_sys) {
        double s = sin(BM_BIO_PI * ph / t_sys);
        return q_mean + q_amp * s * s;
    }
    return q_mean;
}

static inline void hemo_inflow_bc_d(double q_bc, double a_int, double q_int,
                                    double beta_2rho, double *a_bc_out,
                                    uint32_t *fl)
{
    double u0 = q_int / a_int;
    double c0 = hemo_wave_c_d(a_int, beta_2rho);
    double w2 = u0 - 4.0 * c0;
    double a = a_int;
    for (int it = 0; it < 6; it++) {
        double c = hemo_wave_c_d(a, beta_2rho);
        double u = w2 + 4.0 * c;
        double f = a * u - q_bc;
        double df = u + c;
        if (!(df > 1e-12) || !isfinite(f) || !isfinite(df)) {
            *fl |= (!isfinite(f) || !isfinite(df)) ? BM_BIO_ST_NONFINITE
                                                   : BM_BIO_ST_RANGE;
            break;
        }
        double step = f / df;
        double an = a - step;
        if (an < 0.05 * a_int) an = 0.05 * a_int;
        a = an;
        if (fabs(step) <= 1e-12 * a) break;
    }
    if (!(a > 0.0) || !isfinite(a)) {
        *fl |= (!isfinite(a) ? BM_BIO_ST_NONFINITE : BM_BIO_ST_RANGE);
        a = a_int;
    }
    *a_bc_out = a;
}

static inline void hemo_windkessel_bc_d(double a_int, double q_int, double a0,
                                        double sq_a0, double beta,
                                        double beta_2rho, double p_ext,
                                        double pw, double r1, double *a_out,
                                        double *q_out, uint32_t *fl)
{
    double u_int = q_int / a_int;
    double c_int = hemo_wave_c_d(a_int, beta_2rho);
    double w1 = u_int + 4.0 * c_int;
    double a = a_int;
    for (int it = 0; it < 6; it++) {
        double sq_a = sqrt(a);
        double c = sqrt(beta_2rho * sq_a);
        double u = w1 - 4.0 * c;
        double p = p_ext + beta * ((a - a0) / (sq_a + sq_a0));
        double f = p - pw - r1 * a * u;
        double df = (0.5 * beta) / sq_a + r1 * (c - u);
        if (!(df > 1e-12) || !isfinite(f) || !isfinite(df)) {
            *fl |= (!isfinite(f) || !isfinite(df)) ? BM_BIO_ST_NONFINITE
                                                   : BM_BIO_ST_RANGE;
            break;
        }
        double step = f / df;
        double an = a - step;
        if (an < 0.05 * a0) an = 0.05 * a0;
        a = an;
        if (fabs(step) <= 1e-12 * a) break;
    }
    double c = hemo_wave_c_d(a, beta_2rho);
    double q = a * (w1 - 4.0 * c);
    if (!(a > 0.0) || !isfinite(a) || !isfinite(q)) {
        *fl |= (!isfinite(a) || !isfinite(q)) ? BM_BIO_ST_NONFINITE
                                              : BM_BIO_ST_RANGE;
        a = a_int;
        q = 0.0;
    }
    *a_out = a;
    *q_out = q;
}

typedef struct hemo_range_job {
    const float *vessels_in;
    const float *area_in;
    const float *flow_in;
    const float *pw_in;
    const float *qin_wave_in;
    float *area_out;
    float *flow_out;
    float *pressure_out;
    float *pw_out;
    float *metrics_out;
    const bm_biomed_hemodyn_params *p;
    uint32_t v0;
    uint32_t v1;
    uint32_t nthreads;
    int want_stats;
    double tot_t[BM_BIOMED_MAX_THREADS];
    double aux_t[BM_BIOMED_MAX_THREADS];
    double sc_t[BM_BIOMED_MAX_THREADS];
    double ss_t[BM_BIOMED_MAX_THREADS];
    double pk_t[BM_BIOMED_MAX_THREADS];
    _Atomic uint32_t err_flags;
} hemo_range_job;

static void hemo_range_worker(void *ctx, uint32_t tid)
{
    hemo_range_job *j = (hemo_range_job *)ctx;
    const uint32_t nthreads = j->nthreads;
    const bm_biomed_hemodyn_params *p = j->p;
    const uint32_t nc = p->n_cells;
    const uint32_t ns = p->n_steps;
    const uint32_t cnt = j->v1 - j->v0;
    const uint32_t lv0 = j->v0 + (uint32_t)(((uint64_t)cnt * tid) / nthreads);
    const uint32_t lv1 =
        j->v0 + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / nthreads);
    const double dx = (double)p->dx;
    const double dt = (double)p->dt;
    const double dt_dx = dt / dx;
    const double rho = (double)p->rho;
    const double kr = (8.0 * BM_BIO_PI * (double)p->mu) / rho;
    const double p_ext = (double)p->p_ext;
    const double period = (double)p->period;
    const double t_sys = (double)p->t_sys;

    int w_slot = -1;
    double *ws = (double *)bio_scratch_alloc((size_t)(6u * nc + 4u) *
                                                 sizeof(double),
                                             &w_slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&j->err_flags, BM_BIO_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    double *a_c = ws;
    double *q_c = ws + nc;
    double *a_t = ws + 2u * nc;
    double *q_t = ws + 3u * nc;
    double *sa = ws + 4u * nc;
    double *sq = ws + 5u * nc;

    double ltot = 0.0, laux = 0.0, lsc = 0.0, lss = 0.0, lpk = 0.0;
    uint32_t lfl = 0u;

    for (uint32_t v = lv0; v < lv1; v++) {
        const float *vp = j->vessels_in + (size_t)v * 8u;
        int fin_ok = 1;
        for (int k = 0; k < 8; k++) {
            if (!isfinite(vp[k])) fin_ok = 0;
        }
        if (j->pw_in != NULL && !isfinite(j->pw_in[v])) fin_ok = 0;
        const float *ain = j->area_in + (size_t)v * nc;
        const float *qin = j->flow_in + (size_t)v * nc;
        const float *qwav =
            j->qin_wave_in != NULL ? j->qin_wave_in + (size_t)v * ns : NULL;
        if (!bio_all_finite_f32(ain, nc) || !bio_all_finite_f32(qin, nc) ||
            (qwav != NULL && !bio_all_finite_f32(qwav, ns))) {
            fin_ok = 0;
        }
        if (!fin_ok) {
            lfl |= BM_BIO_ST_NONFINITE;
            continue;
        }

        double a0 = (double)vp[0];
        double beta = (double)vp[1];
        double r1 = (double)vp[2];
        double r2 = (double)vp[3];
        double cw = (double)vp[4];
        double p_out = (double)vp[5];
        double q_mean = (double)vp[6];
        double q_amp = (double)vp[7];
        if (!(a0 > 0.0) || !(beta > 0.0) || r1 < 0.0 || !(r2 > 0.0) ||
            !(cw > 0.0) || !isfinite((float)(beta / (2.0 * rho))) ||
            !isfinite((float)(r2 * cw)) || !((float)(r2 * cw) > 0.0f) ||
            !isfinite((float)(1.0 / (r2 * cw)))) {
            lfl |= BM_BIO_ST_RANGE;
            continue;
        }

        int range_bad = 0;
        double v_init = 0.0;
        for (uint32_t i = 0u; i < nc; i++) {
            double ai = (double)ain[i];
            if (!(ai > 0.0)) range_bad = 1;
            a_c[i] = ai;
            q_c[i] = (double)qin[i];
            v_init += ai * dx;
        }
        if (range_bad) {
            lfl |= BM_BIO_ST_RANGE;
            continue;
        }

        double pw = j->pw_in != NULL ? (double)j->pw_in[v] : p_out;
        double sq_a0 = sqrt(a0);
        double beta_2rho = beta / (2.0 * rho);
        double beta_3rho = beta / (3.0 * rho);
        double net_vol = 0.0;
        double sum_p_out = 0.0;
        uint32_t vfl = 0u;

        for (uint32_t s = 0u; s < ns && vfl == 0u; s++) {
            double q_bc = qwav != NULL
                              ? (double)qwav[s]
                              : hemo_qin_param_d((double)s * dt, q_mean, q_amp,
                                                 period, t_sys);
            double pw_stage = pw;
            double q_in_s[2] = {q_bc, q_bc};
            double q_out_s[2] = {0.0, 0.0};
            double p_out_s = 0.0;

            for (int stg = 0; stg < 2 && vfl == 0u; stg++) {
                const double *ac = (stg == 0) ? a_c : a_t;
                const double *qc = (stg == 0) ? q_c : q_t;
                double *ad = (stg == 0) ? a_t : a_c;
                double *qd = (stg == 0) ? q_t : q_c;
                double pw_cur = (stg == 0) ? pw : pw_stage;

                double a_in_bc = ac[0];
                hemo_inflow_bc_d(q_bc, ac[0], qc[0], beta_2rho, &a_in_bc, &vfl);
                double a_out_bc = ac[nc - 1u], q_out_bc = 0.0;
                hemo_windkessel_bc_d(ac[nc - 1u], qc[nc - 1u], a0, sq_a0, beta,
                                     beta_2rho, p_ext, pw_cur, r1, &a_out_bc,
                                     &q_out_bc, &vfl);
                q_out_s[stg] = q_out_bc;
                if (stg == 1) {
                    p_out_s = pw_cur + r1 * q_out_bc;
                }

                // Limited cell slopes (minmod)
                for (uint32_t i = 0u; i < nc; i++) {
                    double am = (i == 0u) ? a_in_bc : ac[i - 1u];
                    double ap = (i + 1u == nc) ? a_out_bc : ac[i + 1u];
                    double qm = (i == 0u) ? q_bc : qc[i - 1u];
                    double qp = (i + 1u == nc) ? q_out_bc : qc[i + 1u];
                    sa[i] = minmod_d(ac[i] - am, ap - ac[i]);
                    sq[i] = minmod_d(qc[i] - qm, qp - qc[i]);
                }

                double fa_l = q_bc;
                double fq_l =
                    hemo_flux_q_d(a_in_bc, q_bc, a0, sq_a0, beta_3rho);

                for (uint32_t i = 0u; i < nc; i++) {
                    double fa_r, fq_r;
                    if (i + 1u < nc) {
                        double al = ac[i] + 0.5 * sa[i];
                        double ql = qc[i] + 0.5 * sq[i];
                        double ar = ac[i + 1u] - 0.5 * sa[i + 1u];
                        double qr = qc[i + 1u] - 0.5 * sq[i + 1u];
                        double sl = fabs(ql / al) + hemo_wave_c_d(al, beta_2rho);
                        double sr = fabs(qr / ar) + hemo_wave_c_d(ar, beta_2rho);
                        double smax = sl > sr ? sl : sr;
                        double fql =
                            hemo_flux_q_d(al, ql, a0, sq_a0, beta_3rho);
                        double fqr =
                            hemo_flux_q_d(ar, qr, a0, sq_a0, beta_3rho);
                        fa_r = 0.5 * (ql + qr) - 0.5 * smax * (ar - al);
                        fq_r = 0.5 * (fql + fqr) - 0.5 * smax * (qr - ql);
                    } else {
                        fa_r = q_out_bc;
                        fq_r = hemo_flux_q_d(a_out_bc, q_out_bc, a0, sq_a0,
                                             beta_3rho);
                    }

                    double da = -dt_dx * (fa_r - fa_l);
                    double dq = -dt_dx * (fq_r - fq_l) -
                                dt * kr * (qc[i] / ac[i]);
                    double an, qn;
                    if (stg == 0) {
                        an = ac[i] + da;
                        qn = qc[i] + dq;
                    } else {
                        an = 0.5 * (a_c[i] + ac[i] + da);
                        qn = 0.5 * (q_c[i] + qc[i] + dq);
                    }
                    if (!isfinite(an) || !isfinite(qn)) {
                        vfl |= BM_BIO_ST_NONFINITE;
                        an = a0;
                        qn = 0.0;
                    } else if (!(an > 0.0)) {
                        vfl |= BM_BIO_ST_RANGE;
                        an = a0;
                        qn = 0.0;
                    }
                    ad[i] = an;
                    qd[i] = qn;
                    fa_l = fa_r;
                    fq_l = fq_r;
                }

                double dpw = dt * (q_out_bc - (pw_cur - p_out) / r2) / cw;
                if (stg == 0) {
                    pw_stage = pw + dpw;
                } else {
                    pw = 0.5 * (pw + pw_stage + dpw);
                }
                if (!isfinite(pw)) {
                    vfl |= BM_BIO_ST_NONFINITE;
                    pw = p_out;
                }
            }
            net_vol += 0.5 * dt *
                       ((q_in_s[0] - q_out_s[0]) + (q_in_s[1] - q_out_s[1]));
            sum_p_out += p_out_s;
        }

        if (vfl != 0u) {
            lfl |= vfl;
            continue;
        }

        float *ao = j->area_out + (size_t)v * nc;
        float *qo = j->flow_out + (size_t)v * nc;
        float *po = j->pressure_out + (size_t)v * nc;
        double v_final = 0.0;
        for (uint32_t i = 0u; i < nc; i++) {
            double ai = a_c[i], qi = q_c[i];
            double sq_a = sqrt(ai);
            double pr = p_ext + beta * ((ai - a0) / (sq_a + sq_a0));
            ao[i] = (float)ai;
            qo[i] = (float)qi;
            po[i] = (float)pr;
            v_final += ai * dx;
            if (!isfinite(ao[i]) || !isfinite(qo[i]) || !isfinite(po[i])) {
                lfl |= BM_BIO_ST_NONFINITE;
            }
            if (j->want_stats) {
                double pf = (double)po[i];
                ltot += pf;
                laux += (double)qo[i];
                ssq_add_d(&lsc, &lss, pf);
                double ap = fabs(pf);
                if (ap > lpk) lpk = ap;
            }
        }
        if (j->pw_out != NULL) {
            j->pw_out[v] = (float)pw;
            if (!isfinite(j->pw_out[v])) lfl |= BM_BIO_ST_NONFINITE;
        }
        if (j->metrics_out != NULL) {
            float *mo = j->metrics_out + (size_t)v * 4u;
            mo[0] = (float)v_init;
            mo[1] = (float)v_final;
            mo[2] = (float)net_vol;
            mo[3] = (float)(sum_p_out / (double)ns);
            if (!isfinite(mo[0]) || !isfinite(mo[1]) || !isfinite(mo[2]) ||
                !isfinite(mo[3])) {
                lfl |= BM_BIO_ST_NONFINITE;
            }
        }
    }

    j->tot_t[tid] = ltot;
    j->aux_t[tid] = laux;
    j->sc_t[tid] = lsc;
    j->ss_t[tid] = lss;
    j->pk_t[tid] = lpk;
    if (lfl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, lfl, memory_order_relaxed);
    }
    bio_scratch_free(ws, w_slot);
}

BM_BIO_HIDDEN bm_status bm_biomed_cpu_hemodyn_range(
    const float *vessels_in, const float *area_in, const float *flow_in,
    const float *pw_in, const float *qin_wave_in, float *area_out,
    float *flow_out, float *pressure_out, float *pw_out, float *metrics_out,
    const bm_biomed_hemodyn_params *params, uint32_t v0, uint32_t v1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    uint32_t cnt = v1 - v0;
    if (cnt == 0u) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    hemo_range_job job;
    memset(&job, 0, sizeof job);
    job.vessels_in = vessels_in;
    job.area_in = area_in;
    job.flow_in = flow_in;
    job.pw_in = pw_in;
    job.qin_wave_in = qin_wave_in;
    job.area_out = area_out;
    job.flow_out = flow_out;
    job.pressure_out = pressure_out;
    job.pw_out = pw_out;
    job.metrics_out = metrics_out;
    job.p = params;
    job.v0 = v0;
    job.v1 = v1;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.err_flags, 0u);

    uint32_t nt = resolve_threads(params->threads, cnt, 4u);
    job.nthreads = nt;
    if (nt <= 1u) {
        hemo_range_worker(&job, 0u);
    } else {
        bm_sme_pool_run(hemo_range_worker, &job, nt);
    }
    uint32_t fl = atomic_load_explicit(&job.err_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            tot += job.tot_t[t];
            aux += job.aux_t[t];
            ssq_merge_d(&sc, &ss, job.sc_t[t], job.ss_t[t]);
            if (job.pk_t[t] > pk) pk = job.pk_t[t];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_biomed_hemodyn_f32(
    const float *vessels_in, const float *area_in, const float *flow_in,
    const float *pw_in, const float *qin_wave_in, float *area_out,
    float *flow_out, float *pressure_out, float *pw_out, float *metrics_out,
    const bm_biomed_hemodyn_params *params, bm_biomed_info *info)
{
    bm_status st = bm_biomed_hemodyn_params_check(params);
    if (st != BM_OK) return st;
    if (vessels_in == NULL || area_in == NULL || flow_in == NULL ||
        area_out == NULL || flow_out == NULL || pressure_out == NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->n_vessels;
    const uint32_t nc = params->n_cells;
    const size_t sz_v = (size_t)B * 8u * sizeof(float);
    const size_t sz_c = (size_t)B * (size_t)nc * sizeof(float);
    const size_t sz_pw = (size_t)B * sizeof(float);
    const size_t sz_w = (size_t)B * (size_t)params->n_steps * sizeof(float);
    const size_t sz_m = (size_t)B * 4u * sizeof(float);
    bio_ptr_range ins[5] = {
        {vessels_in, sz_v},
        {area_in, sz_c},
        {flow_in, sz_c},
        {pw_in, pw_in != NULL ? sz_pw : 0u},
        {qin_wave_in, qin_wave_in != NULL ? sz_w : 0u},
    };
    bio_ptr_range outs[5] = {
        {area_out, sz_c},
        {flow_out, sz_c},
        {pressure_out, sz_c},
        {pw_out, pw_out != NULL ? sz_pw : 0u},
        {metrics_out, metrics_out != NULL ? sz_m : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_biomed_cpu_hemodyn_range(
        vessels_in, area_in, flow_in, pw_in, qin_wave_in, area_out, flow_out,
        pressure_out, pw_out, metrics_out, params, 0u, B,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        size_t total_cells = (size_t)B * (size_t)nc;
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iterations = params->n_steps;
        info->counts[0] = B;
        info->counts[1] = nc;
        info->counts[2] = params->n_steps;
        info->total_value = tot / (double)total_cells;
        info->aux_value = aux / (double)total_cells;
        info->output_rms = ssq_rms_d(sc, ss, total_cells);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3 CPU: Batched Anisotropic Soft-Tissue HGO Hyperelasticity
// ===========================================================================

static const int g_voigt_i[6] = {0, 1, 2, 0, 0, 1};
static const int g_voigt_j[6] = {0, 1, 2, 1, 2, 2};

typedef struct hgo_range_job {
    const float *f_in;
    const float *fibers_in;
    float *psi_out;
    float *cauchy_out;
    float *pk1_out;
    float *pk2_out;
    float *tangent_out;
    const bm_biomed_hgo_params *p;
    uint32_t i0;
    uint32_t i1;
    uint32_t nthreads;
    int want_stats;
    double tot_t[BM_BIOMED_MAX_THREADS];
    double aux_t[BM_BIOMED_MAX_THREADS];
    double sc_t[BM_BIOMED_MAX_THREADS];
    double ss_t[BM_BIOMED_MAX_THREADS];
    double pk_t[BM_BIOMED_MAX_THREADS];
    uint32_t f4_t[BM_BIOMED_MAX_THREADS];
    uint32_t f6_t[BM_BIOMED_MAX_THREADS];
    _Atomic uint32_t err_flags;
} hgo_range_job;

static void hgo_range_worker(void *ctx, uint32_t tid)
{
    hgo_range_job *j = (hgo_range_job *)ctx;
    const uint32_t nthreads = j->nthreads;
    const bm_biomed_hgo_params *p = j->p;
    const uint32_t cnt = j->i1 - j->i0;
    const uint32_t k0 = j->i0 + (uint32_t)(((uint64_t)cnt * tid) / nthreads);
    const uint32_t k1 =
        j->i0 + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / nthreads);

    const double mu = (double)p->mu;
    const double kb = (double)p->kappa_bulk;
    const double k1p = (double)p->k1;
    const double k2p = (double)p->k2;
    const double kap = (double)p->dispersion;
    const double om3k = 1.0 - 3.0 * kap;

    double g_a4[3], g_a6[3];
    {
        double m4 = hypot(hypot((double)p->a04[0], (double)p->a04[1]),
                          (double)p->a04[2]);
        double m6 = hypot(hypot((double)p->a06[0], (double)p->a06[1]),
                          (double)p->a06[2]);
        for (int c = 0; c < 3; c++) {
            g_a4[c] = (double)p->a04[c] / m4;
            g_a6[c] = (double)p->a06[c] / m6;
        }
    }

    double ltot = 0.0, laux = 0.0, lsc = 0.0, lss = 0.0, lpk = 0.0;
    uint32_t lf4 = 0u, lf6 = 0u, lfl = 0u;

    for (uint32_t idx = k0; idx < k1; idx++) {
        const float *fp = j->f_in + (size_t)idx * 9u;
        int fin_ok = 1;
        for (int c = 0; c < 9; c++) {
            if (!isfinite(fp[c])) fin_ok = 0;
        }
        double a4[3] = {g_a4[0], g_a4[1], g_a4[2]};
        double a6[3] = {g_a6[0], g_a6[1], g_a6[2]};
        if (j->fibers_in != NULL) {
            const float *fb = j->fibers_in + (size_t)idx * 6u;
            for (int c = 0; c < 6; c++) {
                if (!isfinite(fb[c])) fin_ok = 0;
            }
            if (!fin_ok) {
                lfl |= BM_BIO_ST_NONFINITE;
                continue;
            }
            double m4 = hypot(hypot((double)fb[0], (double)fb[1]), (double)fb[2]);
            double m6 = hypot(hypot((double)fb[3], (double)fb[4]), (double)fb[5]);
            if (!(m4 > 0.0) || !(m6 > 0.0) || !isfinite(m4) || !isfinite(m6)) {
                lfl |= (!isfinite(m4) || !isfinite(m6)) ? BM_BIO_ST_NONFINITE
                                                        : BM_BIO_ST_RANGE;
                continue;
            }
            for (int c = 0; c < 3; c++) {
                a4[c] = (double)fb[c] / m4;
                a6[c] = (double)fb[3 + c] / m6;
            }
        } else if (!fin_ok) {
            lfl |= BM_BIO_ST_NONFINITE;
            continue;
        }

        double f00 = fp[0], f01 = fp[1], f02 = fp[2];
        double f10 = fp[3], f11 = fp[4], f12 = fp[5];
        double f20 = fp[6], f21 = fp[7], f22 = fp[8];

        double adj00 = f11 * f22 - f12 * f21;
        double adj01 = f02 * f21 - f01 * f22;
        double adj02 = f01 * f12 - f02 * f11;
        double adj10 = f12 * f20 - f10 * f22;
        double adj11 = f00 * f22 - f02 * f20;
        double adj12 = f02 * f10 - f00 * f12;
        double adj20 = f10 * f21 - f11 * f20;
        double adj21 = f01 * f20 - f00 * f21;
        double adj22 = f00 * f11 - f01 * f10;

        double det = f00 * adj00 + f01 * adj10 + f02 * adj20;
        float det_f = (float)det;
        if (!isfinite(det_f)) {
            lfl |= BM_BIO_ST_NONFINITE;
            continue;
        }
        if (!(det_f > 0.0f)) {
            lfl |= BM_BIO_ST_RANGE;
            continue;
        }

        // Right Cauchy-Green C = F^T F (symmetric 3x3)
        double cxx = f00 * f00 + f10 * f10 + f20 * f20;
        double cyy = f01 * f01 + f11 * f11 + f21 * f21;
        double czz = f02 * f02 + f12 * f12 + f22 * f22;
        double cxy = f00 * f01 + f10 * f11 + f20 * f21;
        double cxz = f00 * f02 + f10 * f12 + f20 * f22;
        double cyz = f01 * f02 + f11 * f12 + f21 * f22;

        // C^{-1} = F^{-1} F^{-T}
        double fi00 = adj00 / det, fi01 = adj01 / det, fi02 = adj02 / det;
        double fi10 = adj10 / det, fi11 = adj11 / det, fi12 = adj12 / det;
        double fi20 = adj20 / det, fi21 = adj21 / det, fi22 = adj22 / det;

        double ci[3][3];
        ci[0][0] = fi00 * fi00 + fi01 * fi01 + fi02 * fi02;
        ci[1][1] = fi10 * fi10 + fi11 * fi11 + fi12 * fi12;
        ci[2][2] = fi20 * fi20 + fi21 * fi21 + fi22 * fi22;
        ci[0][1] = ci[1][0] = fi00 * fi10 + fi01 * fi11 + fi02 * fi12;
        ci[0][2] = ci[2][0] = fi00 * fi20 + fi01 * fi21 + fi02 * fi22;
        ci[1][2] = ci[2][1] = fi10 * fi20 + fi11 * fi21 + fi12 * fi22;

        double i1 = cxx + cyy + czz;
        double jc = cbrt(det);
        double jm23 = 1.0 / (jc * jc);
        double i1_bar = i1 * jm23;

        // Fiber invariants I4 = a4^T C a4, I6 = a6^T C a6
        double i4 = cxx * a4[0] * a4[0] + cyy * a4[1] * a4[1] +
                    czz * a4[2] * a4[2] + 2.0 * cxy * a4[0] * a4[1] +
                    2.0 * cxz * a4[0] * a4[2] + 2.0 * cyz * a4[1] * a4[2];
        double i6 = cxx * a6[0] * a6[0] + cyy * a6[1] * a6[1] +
                    czz * a6[2] * a6[2] + 2.0 * cxy * a6[0] * a6[1] +
                    2.0 * cxz * a6[0] * a6[2] + 2.0 * cyz * a6[1] * a6[2];

        double e4_raw = kap * i1 + om3k * i4 - 1.0;
        double e6_raw = kap * i1 + om3k * i6 - 1.0;
        double e4 = e4_raw > 0.0 ? e4_raw : 0.0;
        double e6 = e6_raw > 0.0 ? e6_raw : 0.0;
        if (e4 > 0.0) lf4++;
        if (e6 > 0.0) lf6++;

        double arg4 = k2p * e4 * e4;
        double arg6 = k2p * e6 * e6;
        int act4 = (k1p > 0.0 && e4 > 0.0);
        int act6 = (k1p > 0.0 && e6 > 0.0);
        double exp4 = act4 ? exp(arg4) : 1.0;
        double exp6 = act6 ? exp(arg6) : 1.0;
        double em1_4 = act4 ? expm1(arg4) : 0.0;
        double em1_6 = act6 ? expm1(arg6) : 0.0;

        double psi_iso = mu > 0.0 ? (0.5 * mu * (i1_bar - 3.0)) : 0.0;
        double psi_vol =
            kb > 0.0 ? (0.5 * kb * (det - 1.0) * (det - 1.0)) : 0.0;
        double psi_fib =
            k1p > 0.0 ? ((k1p / (2.0 * k2p)) * (em1_4 + em1_6)) : 0.0;
        double psi = psi_iso + psi_vol + psi_fib;

        // Structural tensors H4, H6 in Voigt (xx, yy, zz, xy, xz, yz)
        double h4[6] = {
            kap + om3k * a4[0] * a4[0], kap + om3k * a4[1] * a4[1],
            kap + om3k * a4[2] * a4[2], om3k * a4[0] * a4[1],
            om3k * a4[0] * a4[2],       om3k * a4[1] * a4[2],
        };
        double h6[6] = {
            kap + om3k * a6[0] * a6[0], kap + om3k * a6[1] * a6[1],
            kap + om3k * a6[2] * a6[2], om3k * a6[0] * a6[1],
            om3k * a6[0] * a6[2],       om3k * a6[1] * a6[2],
        };
        double ci_v[6] = {ci[0][0], ci[1][1], ci[2][2],
                          ci[0][1], ci[0][2], ci[1][2]};
        double id_v[6] = {1.0, 1.0, 1.0, 0.0, 0.0, 0.0};

        double mu_j = mu * jm23;
        double vol_c = kb > 0.0 ? (kb * det * (det - 1.0)) : 0.0;
        double fib4_s = act4 ? (2.0 * k1p * e4 * exp4) : 0.0;
        double fib6_s = act6 ? (2.0 * k1p * e6 * exp6) : 0.0;

        double pk2[6];
        for (int a = 0; a < 6; a++) {
            pk2[a] = mu_j * (id_v[a] - (i1 / 3.0) * ci_v[a]) +
                     vol_c * ci_v[a] + fib4_s * h4[a] + fib6_s * h6[a];
        }

        // Full symmetric 3x3 PK2
        double m_pk2[3][3] = {
            {pk2[0], pk2[3], pk2[4]},
            {pk2[3], pk2[1], pk2[5]},
            {pk2[4], pk2[5], pk2[2]},
        };
        double F[3][3] = {
            {f00, f01, f02}, {f10, f11, f12}, {f20, f21, f22}};

        // PK1 = F * PK2
        double pk1[3][3];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                pk1[r][c] = F[r][0] * m_pk2[0][c] + F[r][1] * m_pk2[1][c] +
                            F[r][2] * m_pk2[2][c];
            }
        }

        // Cauchy sigma = (1/J) * PK1 * F^T
        double sig[6];
        for (int a = 0; a < 6; a++) {
            int r = g_voigt_i[a], c = g_voigt_j[a];
            sig[a] = (pk1[r][0] * F[c][0] + pk1[r][1] * F[c][1] +
                      pk1[r][2] * F[c][2]) /
                     det;
        }

        float psi_f = (float)psi;
        if (!isfinite(psi_f)) lfl |= BM_BIO_ST_NONFINITE;
        j->psi_out[idx] = psi_f;

        float *co = j->cauchy_out + (size_t)idx * 6u;
        for (int a = 0; a < 6; a++) {
            float sv = (float)sig[a];
            if (!isfinite(sv)) lfl |= BM_BIO_ST_NONFINITE;
            co[a] = sv;
        }
        if (j->pk1_out != NULL) {
            float *po = j->pk1_out + (size_t)idx * 9u;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    float pv = (float)pk1[r][c];
                    if (!isfinite(pv)) lfl |= BM_BIO_ST_NONFINITE;
                    po[r * 3 + c] = pv;
                }
            }
        }
        if (j->pk2_out != NULL) {
            float *so = j->pk2_out + (size_t)idx * 6u;
            for (int a = 0; a < 6; a++) {
                float sv = (float)pk2[a];
                if (!isfinite(sv)) lfl |= BM_BIO_ST_NONFINITE;
                so[a] = sv;
            }
        }
        if (j->tangent_out != NULL) {
            float *to = j->tangent_out + (size_t)idx * 36u;
            double c_ci_ci =
                (kb > 0.0 ? (kb * det * (2.0 * det - 1.0)) : 0.0) +
                (2.0 / 9.0) * mu_j * i1;
            double c_sym =
                (2.0 / 3.0) * mu_j * i1 -
                (kb > 0.0 ? (2.0 * kb * det * (det - 1.0)) : 0.0);
            double c_id_ci = -(2.0 / 3.0) * mu_j;
            double c_f4 = act4 ? (4.0 * k1p * (1.0 + 2.0 * arg4) * exp4) : 0.0;
            double c_f6 = act6 ? (4.0 * k1p * (1.0 + 2.0 * arg6) * exp6) : 0.0;
            for (int a = 0; a < 6; a++) {
                int ia = g_voigt_i[a], ja = g_voigt_j[a];
                for (int b = a; b < 6; b++) {
                    int ib = g_voigt_i[b], jb = g_voigt_j[b];
                    double iinv =
                        0.5 * (ci[ia][ib] * ci[ja][jb] +
                               ci[ia][jb] * ci[ja][ib]);
                    double val = c_ci_ci * ci_v[a] * ci_v[b] + c_sym * iinv +
                                 c_id_ci * (id_v[a] * ci_v[b] +
                                            ci_v[a] * id_v[b]) +
                                 c_f4 * h4[a] * h4[b] + c_f6 * h6[a] * h6[b];
                    float vf = (float)val;
                    if (!isfinite(vf)) lfl |= BM_BIO_ST_NONFINITE;
                    to[a * 6 + b] = vf;
                    to[b * 6 + a] = vf;
                }
            }
        }

        if (j->want_stats) {
            ltot += (double)psi_f;
            laux += ((double)co[0] + (double)co[1] + (double)co[2]) / 3.0;
            for (int a = 0; a < 6; a++) {
                double cv = (double)co[a];
                ssq_add_d(&lsc, &lss, cv);
                double av = fabs(cv);
                if (av > lpk) lpk = av;
            }
        }
    }

    j->tot_t[tid] = ltot;
    j->aux_t[tid] = laux;
    j->sc_t[tid] = lsc;
    j->ss_t[tid] = lss;
    j->pk_t[tid] = lpk;
    j->f4_t[tid] = lf4;
    j->f6_t[tid] = lf6;
    if (lfl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, lfl, memory_order_relaxed);
    }
}

BM_BIO_HIDDEN bm_status bm_biomed_cpu_hgo_range(
    const float *f_in, const float *fibers_in, float *psi_out,
    float *cauchy_out, float *pk1_out, float *pk2_out, float *tangent_out,
    const bm_biomed_hgo_params *params, uint32_t i0, uint32_t i1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *f4_out, uint32_t *f6_out)
{
    uint32_t cnt = i1 - i0;
    if (cnt == 0u) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        if (f4_out) *f4_out = 0u;
        if (f6_out) *f6_out = 0u;
        return BM_OK;
    }
    hgo_range_job job;
    memset(&job, 0, sizeof job);
    job.f_in = f_in;
    job.fibers_in = fibers_in;
    job.psi_out = psi_out;
    job.cauchy_out = cauchy_out;
    job.pk1_out = pk1_out;
    job.pk2_out = pk2_out;
    job.tangent_out = tangent_out;
    job.p = params;
    job.i0 = i0;
    job.i1 = i1;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.err_flags, 0u);

    uint32_t nt = resolve_threads(params->threads, cnt, 256u);
    job.nthreads = nt;
    if (nt <= 1u) {
        hgo_range_worker(&job, 0u);
    } else {
        bm_sme_pool_run(hgo_range_worker, &job, nt);
    }
    uint32_t fl = atomic_load_explicit(&job.err_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t f4 = 0u, f6 = 0u;
        for (uint32_t t = 0u; t < nt; t++) {
            tot += job.tot_t[t];
            aux += job.aux_t[t];
            ssq_merge_d(&sc, &ss, job.sc_t[t], job.ss_t[t]);
            if (job.pk_t[t] > pk) pk = job.pk_t[t];
            f4 += job.f4_t[t];
            f6 += job.f6_t[t];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
        *f4_out = f4;
        *f6_out = f6;
    }
    return BM_OK;
}

bm_status bm_cpu_biomed_hgo_f32(
    const float *f_in, const float *fibers_in, float *psi_out,
    float *cauchy_out, float *pk1_out, float *pk2_out, float *tangent_out,
    const bm_biomed_hgo_params *params, bm_biomed_info *info)
{
    bm_status st = bm_biomed_hgo_params_check(params);
    if (st != BM_OK) return st;
    if (f_in == NULL || psi_out == NULL || cauchy_out == NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t N = params->n_points;
    bio_ptr_range ins[2] = {
        {f_in, (size_t)N * 9u * sizeof(float)},
        {fibers_in, fibers_in != NULL ? (size_t)N * 6u * sizeof(float) : 0u},
    };
    bio_ptr_range outs[5] = {
        {psi_out, (size_t)N * sizeof(float)},
        {cauchy_out, (size_t)N * 6u * sizeof(float)},
        {pk1_out, pk1_out != NULL ? (size_t)N * 9u * sizeof(float) : 0u},
        {pk2_out, pk2_out != NULL ? (size_t)N * 6u * sizeof(float) : 0u},
        {tangent_out, tangent_out != NULL ? (size_t)N * 36u * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t f4 = 0u, f6 = 0u;
    st = bm_biomed_cpu_hgo_range(
        f_in, fibers_in, psi_out, cauchy_out, pk1_out, pk2_out, tangent_out,
        params, 0u, N, info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL, info != NULL ? &f4 : NULL,
        info != NULL ? &f6 : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = N;
        info->iterations = 1u;
        info->counts[0] = N;
        info->counts[1] = f4;
        info->counts[2] = f6;
        info->total_value = tot / (double)N;
        info->aux_value = aux / (double)N;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)N * 6u);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4 CPU: Batched 8-Compartment Multi-Organ PBPK/PD (Sparse ROS2)
// ===========================================================================

typedef struct pbpk_patient_d {
    double v_art, v_ven, v_liv, v_kid, v_lun, v_adi, v_rob;
    double q_liv, q_kid, q_adi, q_rob, q_co;
    double vk_liv, vk_kid, vk_lun, vk_adi, vk_rob;
    double ka, cl_lin, vmax, km, cl_ren;
    double ke0, ec50, hill_g;
    double iv_bolus, oral_dose, iv_rate, e_max;
} pbpk_patient_d;

static inline void pbpk_rhs_d(const pbpk_patient_d *pt, const double y[9],
                              double f[9])
{
    double c_art = y[0] / pt->v_art;
    double c_ven = y[1] / pt->v_ven;
    double a_gut = y[2];
    double c_liv = y[3] / pt->vk_liv;
    double c_kid = y[4] / pt->vk_kid;
    double c_lun = y[5] / pt->vk_lun;
    double c_adi = y[6] / pt->vk_adi;
    double c_rob = y[7] / pt->vk_rob;

    double c_liv_p = c_liv > 0.0 ? c_liv : 0.0;
    double r_mm = pt->vmax * (c_liv_p / (pt->km + c_liv_p));
    double r_hep = pt->cl_lin * c_liv + r_mm;
    double r_ren = pt->cl_ren * c_kid;
    double r_abs = pt->ka * a_gut;

    f[0] = pt->q_co * (c_lun - c_art);
    f[1] = pt->q_liv * c_liv + pt->q_kid * c_kid + pt->q_adi * c_adi +
           pt->q_rob * c_rob - pt->q_co * c_ven + pt->iv_rate;
    f[2] = -r_abs;
    f[3] = pt->q_liv * (c_art - c_liv) + r_abs - r_hep;
    f[4] = pt->q_kid * (c_art - c_kid) - r_ren;
    f[5] = pt->q_co * (c_ven - c_lun);
    f[6] = pt->q_adi * (c_art - c_adi);
    f[7] = pt->q_rob * (c_art - c_rob);
    f[8] = r_hep + r_ren;
}

// Exact O(1) sparse solve for (I - gh * J) * k = r on 8-compartment PBPK + A_cl
static inline void pbpk_solve_ros_d(const pbpk_patient_d *pt, double gh,
                                    double cl_liv_eff, const double r[9],
                                    double k[9])
{
    double k2 = r[2] / (1.0 + gh * pt->ka);

    double d3 = 1.0 + gh * (pt->q_liv + cl_liv_eff) / pt->vk_liv;
    double d4 = 1.0 + gh * (pt->q_kid + pt->cl_ren) / pt->vk_kid;
    double d6 = 1.0 + gh * pt->q_adi / pt->vk_adi;
    double d7 = 1.0 + gh * pt->q_rob / pt->vk_rob;

    double b3 = gh * pt->q_liv / pt->v_art;
    double b4 = gh * pt->q_kid / pt->v_art;
    double b6 = gh * pt->q_adi / pt->v_art;
    double b7 = gh * pt->q_rob / pt->v_art;

    double c3 = gh * pt->q_liv / pt->vk_liv;
    double c4 = gh * pt->q_kid / pt->vk_kid;
    double c6 = gh * pt->q_adi / pt->vk_adi;
    double c7 = gh * pt->q_rob / pt->vk_rob;

    double r3t = r[3] + gh * pt->ka * k2;
    double alpha =
        (c3 * b3) / d3 + (c4 * b4) / d4 + (c6 * b6) / d6 + (c7 * b7) / d7;
    double r1h = r[1] + (c3 * r3t) / d3 + (c4 * r[4]) / d4 +
                 (c6 * r[6]) / d6 + (c7 * r[7]) / d7;

    double d1 = 1.0 + gh * pt->q_co / pt->v_ven;
    double d5 = 1.0 + gh * pt->q_co / pt->vk_lun;
    double d0 = 1.0 + gh * pt->q_co / pt->v_art;
    double b5 = gh * pt->q_co / pt->v_ven;
    double c5 = gh * pt->q_co / pt->vk_lun;

    double fac = (c5 / d5) * (b5 / d1);
    double denom = d0 - fac * alpha;
    double rhs0 = r[0] + (c5 / d5) * r[5] + fac * r1h;
    double k0 = rhs0 / denom;

    double k1 = (r1h + alpha * k0) / d1;
    double k5 = (r[5] + b5 * k1) / d5;
    double k3 = (r3t + b3 * k0) / d3;
    double k4 = (r[4] + b4 * k0) / d4;
    double k6 = (r[6] + b6 * k0) / d6;
    double k7 = (r[7] + b7 * k0) / d7;
    double k8 = r[8] + gh * ((cl_liv_eff / pt->vk_liv) * k3 +
                             (pt->cl_ren / pt->vk_kid) * k4);

    k[0] = k0;
    k[1] = k1;
    k[2] = k2;
    k[3] = k3;
    k[4] = k4;
    k[5] = k5;
    k[6] = k6;
    k[7] = k7;
    k[8] = k8;
}

static inline double hill_effect_d(double ce, double e0, double emax,
                                   double ec50, double gamma)
{
    if (!(ce > 0.0) || emax == 0.0) return e0;
    double ratio = ce / ec50;
    double rg = pow(ratio, gamma);
    if (!isfinite(rg)) return e0 + emax;
    return e0 + emax * (rg / (1.0 + rg));
}

typedef struct pbpk_range_job {
    const float *patients_in;
    const float *doses_in;
    const float *init_state_in;
    float *state_out;
    float *pk_metrics_out;
    float *c_art_traj_out;
    float *effect_traj_out;
    const bm_biomed_pbpk_params *p;
    uint32_t b0;
    uint32_t b1;
    uint32_t nthreads;
    int want_stats;
    double tot_t[BM_BIOMED_MAX_THREADS];
    double aux_t[BM_BIOMED_MAX_THREADS];
    double sc_t[BM_BIOMED_MAX_THREADS];
    double ss_t[BM_BIOMED_MAX_THREADS];
    double pk_t[BM_BIOMED_MAX_THREADS];
    _Atomic uint32_t err_flags;
} pbpk_range_job;

static void pbpk_range_worker(void *ctx, uint32_t tid)
{
    pbpk_range_job *j = (pbpk_range_job *)ctx;
    const uint32_t nthreads = j->nthreads;
    const bm_biomed_pbpk_params *p = j->p;
    const uint32_t cnt = j->b1 - j->b0;
    const uint32_t i0 = j->b0 + (uint32_t)(((uint64_t)cnt * tid) / nthreads);
    const uint32_t i1 =
        j->b0 + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / nthreads);
    const uint32_t ns = p->n_steps;
    const uint32_t nd = p->n_doses;
    const double dt = (double)p->dt;
    const double gh = BM_BIO_ROS2_GAMMA * dt;
    const double d_int = (double)p->dose_interval;
    const double e0 = (double)p->e0;

    double ltot = 0.0, laux = 0.0, lsc = 0.0, lss = 0.0, lpk = 0.0;
    uint32_t lfl = 0u;

    for (uint32_t b = i0; b < i1; b++) {
        const float *pp = j->patients_in + (size_t)b * 24u;
        const float *dp = j->doses_in + (size_t)b * 4u;
        const float *ip =
            j->init_state_in != NULL ? j->init_state_in + (size_t)b * 9u : NULL;

        int fin_ok = 1;
        for (int c = 0; c < 24; c++) {
            if (!isfinite(pp[c])) fin_ok = 0;
        }
        for (int c = 0; c < 4; c++) {
            if (!isfinite(dp[c])) fin_ok = 0;
        }
        if (ip != NULL) {
            for (int c = 0; c < 9; c++) {
                if (!isfinite(ip[c])) fin_ok = 0;
            }
        }
        if (!fin_ok) {
            lfl |= BM_BIO_ST_NONFINITE;
            continue;
        }

        int rng_bad = 0;
        for (int c = 0; c < 7; c++) {
            if (!(pp[c] > 0.0f) || !isfinite(1.0f / pp[c])) rng_bad = 1;
        }
        for (int c = 7; c < 11; c++) {
            if (pp[c] < 0.0f) rng_bad = 1;
        }
        for (int c = 11; c < 16; c++) {
            if (!(pp[c] > 0.0f)) rng_bad = 1;
        }
        if (pp[16] < 0.0f || pp[17] < 0.0f || pp[18] < 0.0f ||
            !(pp[19] > 0.0f) || pp[20] < 0.0f || pp[21] < 0.0f ||
            !(pp[22] > 0.0f) || !(pp[23] > 0.0f) || !isfinite(1.0f / pp[19]) ||
            !isfinite(1.0f / pp[22])) {
            rng_bad = 1;
        }
        for (int c = 0; c < 4; c++) {
            if (dp[c] < 0.0f) rng_bad = 1;
        }
        if (ip != NULL) {
            for (int c = 0; c < 9; c++) {
                if (ip[c] < 0.0f) rng_bad = 1;
            }
        }
        pbpk_patient_d pt;
        pt.v_art = (double)pp[0];
        pt.v_ven = (double)pp[1];
        pt.v_liv = (double)pp[2];
        pt.v_kid = (double)pp[3];
        pt.v_lun = (double)pp[4];
        pt.v_adi = (double)pp[5];
        pt.v_rob = (double)pp[6];
        pt.q_liv = (double)pp[7];
        pt.q_kid = (double)pp[8];
        pt.q_adi = (double)pp[9];
        pt.q_rob = (double)pp[10];
        pt.q_co = pt.q_liv + pt.q_kid + pt.q_adi + pt.q_rob;
        pt.vk_liv = pt.v_liv * (double)pp[11];
        pt.vk_kid = pt.v_kid * (double)pp[12];
        pt.vk_lun = pt.v_lun * (double)pp[13];
        pt.vk_adi = pt.v_adi * (double)pp[14];
        pt.vk_rob = pt.v_rob * (double)pp[15];
        pt.ka = (double)pp[16];
        pt.cl_lin = (double)pp[17];
        pt.vmax = (double)pp[18];
        pt.km = (double)pp[19];
        pt.cl_ren = (double)pp[20];
        pt.ke0 = (double)pp[21];
        pt.ec50 = (double)pp[22];
        pt.hill_g = (double)pp[23];
        pt.iv_bolus = (double)dp[0];
        pt.oral_dose = (double)dp[1];
        pt.iv_rate = (double)dp[2];
        pt.e_max = (double)dp[3];

        if (rng_bad || !isfinite((float)pt.q_co) ||
            !isfinite((float)pt.vk_liv) || !((float)pt.vk_liv > 0.0f) ||
            !isfinite((float)pt.vk_kid) || !((float)pt.vk_kid > 0.0f) ||
            !isfinite((float)pt.vk_lun) || !((float)pt.vk_lun > 0.0f) ||
            !isfinite((float)pt.vk_adi) || !((float)pt.vk_adi > 0.0f) ||
            !isfinite((float)pt.vk_rob) || !((float)pt.vk_rob > 0.0f) ||
            !isfinite((float)(1.0 / pt.vk_liv)) ||
            !isfinite((float)(1.0 / pt.vk_kid)) ||
            !isfinite((float)(1.0 / pt.vk_lun)) ||
            !isfinite((float)(1.0 / pt.vk_adi)) ||
            !isfinite((float)(1.0 / pt.vk_rob))) {
            lfl |= BM_BIO_ST_RANGE;
            continue;
        }

        double y[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double ce = 0.0;
        double a_dosed = 0.0;
        if (ip != NULL) {
            for (int c = 0; c < 8; c++) {
                y[c] = (double)ip[c];
                a_dosed += y[c];
            }
            ce = (double)ip[8];
        }

        // First dose at t = 0
        uint32_t next_dose = 1u;
        y[1] += pt.iv_bolus;
        y[2] += pt.oral_dose;
        a_dosed += pt.iv_bolus + pt.oral_dose;

        double c_art_prev = y[0] / pt.v_art;
        double c_art_max = c_art_prev;
        double t_max = 0.0;
        double auc = 0.0;
        double e_cur = hill_effect_d(ce, e0, pt.e_max, pt.ec50, pt.hill_g);
        double e_peak = e_cur;

        double exp_ke = exp(-pt.ke0 * dt);
        double om_exp_ke = one_minus_exp_neg_d(pt.ke0 * dt);

        float *c_tr = j->c_art_traj_out != NULL
                          ? j->c_art_traj_out + (size_t)b * ns
                          : NULL;
        float *e_tr = j->effect_traj_out != NULL
                          ? j->effect_traj_out + (size_t)b * ns
                          : NULL;

        for (uint32_t s = 0u; s < ns; s++) {
            double t_start = (double)s * dt;
            // Apply any periodic bolus dose due at step start
            while (next_dose < nd &&
                   (double)next_dose * d_int <= t_start + 1e-9 * dt) {
                y[1] += pt.iv_bolus;
                y[2] += pt.oral_dose;
                a_dosed += pt.iv_bolus + pt.oral_dose;
                next_dose++;
            }

            double c_liv0 = y[3] / pt.vk_liv;
            double c_liv_p = c_liv0 > 0.0 ? c_liv0 : 0.0;
            double km_c = pt.km + c_liv_p;
            double d_mm = (pt.vmax / km_c) * (pt.km / km_c);
            double cl_liv_eff = pt.cl_lin + d_mm;

            double f0[9], r1[9], k1v[9], y1[9], f1[9], r2[9], k2v[9];
            pbpk_rhs_d(&pt, y, f0);
            for (int c = 0; c < 9; c++) r1[c] = dt * f0[c];
            pbpk_solve_ros_d(&pt, gh, cl_liv_eff, r1, k1v);

            for (int c = 0; c < 9; c++) {
                y1[c] = y[c] + k1v[c];
            }
            pbpk_rhs_d(&pt, y1, f1);
            for (int c = 0; c < 9; c++) r2[c] = dt * f1[c] - 2.0 * k1v[c];
            pbpk_solve_ros_d(&pt, gh, cl_liv_eff, r2, k2v);

            double y_try[9];
            int need_be = 0;
            for (int c = 0; c < 9; c++) {
                y_try[c] = y[c] + 1.5 * k1v[c] + 0.5 * k2v[c];
                if (y_try[c] < -1e-12 * (a_dosed + 1.0)) need_be = 1;
            }
            if (!need_be) {
                for (int c = 0; c < 9; c++) {
                    y[c] = y_try[c] > 0.0 ? y_try[c] : 0.0;
                }
            } else {
                // Mass-conserving M-matrix implicit Euler (2 half-steps):
                // guarantees y >= 0 and exact mass conservation for any dt.
                double hs = 0.5 * dt;
                for (int sub = 0; sub < 2; sub++) {
                    double cl_cur = y[3] / pt.vk_liv;
                    double cl_p = cl_cur > 0.0 ? cl_cur : 0.0;
                    double cl_sec = pt.cl_lin + pt.vmax / (pt.km + cl_p);
                    double fs[9], rs[9], dys[9];
                    pbpk_rhs_d(&pt, y, fs);
                    for (int c = 0; c < 9; c++) rs[c] = hs * fs[c];
                    pbpk_solve_ros_d(&pt, hs, cl_sec, rs, dys);
                    for (int c = 0; c < 9; c++) {
                        y[c] += dys[c];
                        if (y[c] < 0.0) y[c] = 0.0;
                    }
                }
            }
            a_dosed += pt.iv_rate * dt;

            double c_art_now = y[0] / pt.v_art;
            double t_now = (double)(s + 1u) * dt;
            auc += 0.5 * dt * (c_art_prev + c_art_now);
            if (c_art_now > c_art_max) {
                c_art_max = c_art_now;
                t_max = t_now;
            }

            ce = ce * exp_ke + 0.5 * (c_art_prev + c_art_now) * om_exp_ke;
            if (ce < 0.0) ce = 0.0;
            e_cur = hill_effect_d(ce, e0, pt.e_max, pt.ec50, pt.hill_g);
            if (e_cur > e_peak) e_peak = e_cur;
            c_art_prev = c_art_now;

            if (c_tr != NULL) c_tr[s] = (float)c_art_now;
            if (e_tr != NULL) e_tr[s] = (float)e_cur;
        }

        double a_body =
            y[0] + y[1] + y[2] + y[3] + y[4] + y[5] + y[6] + y[7];
        float *so = j->state_out + (size_t)b * 10u;
        so[0] = (float)(y[0] / pt.v_art);
        so[1] = (float)(y[1] / pt.v_ven);
        so[2] = (float)y[2];
        so[3] = (float)(y[3] / pt.v_liv);
        so[4] = (float)(y[4] / pt.v_kid);
        so[5] = (float)(y[5] / pt.v_lun);
        so[6] = (float)(y[6] / pt.v_adi);
        so[7] = (float)(y[7] / pt.v_rob);
        so[8] = (float)ce;
        so[9] = (float)y[8];

        float *mo = j->pk_metrics_out + (size_t)b * 8u;
        mo[0] = (float)c_art_max;
        mo[1] = (float)t_max;
        mo[2] = (float)auc;
        mo[3] = (float)e_cur;
        mo[4] = (float)e_peak;
        mo[5] = (float)a_body;
        mo[6] = (float)y[8];
        mo[7] = (float)a_dosed;

        for (int c = 0; c < 10; c++) {
            if (!isfinite(so[c])) lfl |= BM_BIO_ST_NONFINITE;
        }
        for (int c = 0; c < 8; c++) {
            if (!isfinite(mo[c])) lfl |= BM_BIO_ST_NONFINITE;
        }

        if (j->want_stats) {
            double af = (double)mo[2];
            double cm = (double)mo[0];
            ltot += af;
            laux += cm;
            ssq_add_d(&lsc, &lss, af);
            double acm = fabs(cm);
            if (acm > lpk) lpk = acm;
        }
    }

    j->tot_t[tid] = ltot;
    j->aux_t[tid] = laux;
    j->sc_t[tid] = lsc;
    j->ss_t[tid] = lss;
    j->pk_t[tid] = lpk;
    if (lfl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, lfl, memory_order_relaxed);
    }
}

BM_BIO_HIDDEN bm_status bm_biomed_cpu_pbpk_range(
    const float *patients_in, const float *doses_in, const float *init_state_in,
    float *state_out, float *pk_metrics_out, float *c_art_traj_out,
    float *effect_traj_out, const bm_biomed_pbpk_params *params, uint32_t b0,
    uint32_t b1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    uint32_t cnt = b1 - b0;
    if (cnt == 0u) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    pbpk_range_job job;
    memset(&job, 0, sizeof job);
    job.patients_in = patients_in;
    job.doses_in = doses_in;
    job.init_state_in = init_state_in;
    job.state_out = state_out;
    job.pk_metrics_out = pk_metrics_out;
    job.c_art_traj_out = c_art_traj_out;
    job.effect_traj_out = effect_traj_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.err_flags, 0u);

    uint32_t nt = resolve_threads(params->threads, cnt, 32u);
    job.nthreads = nt;
    if (nt <= 1u) {
        pbpk_range_worker(&job, 0u);
    } else {
        bm_sme_pool_run(pbpk_range_worker, &job, nt);
    }
    uint32_t fl = atomic_load_explicit(&job.err_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            tot += job.tot_t[t];
            aux += job.aux_t[t];
            ssq_merge_d(&sc, &ss, job.sc_t[t], job.ss_t[t]);
            if (job.pk_t[t] > pk) pk = job.pk_t[t];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_biomed_pbpk_f32(
    const float *patients_in, const float *doses_in, const float *init_state_in,
    float *state_out, float *pk_metrics_out, float *c_art_traj_out,
    float *effect_traj_out, const bm_biomed_pbpk_params *params,
    bm_biomed_info *info)
{
    bm_status st = bm_biomed_pbpk_params_check(params);
    if (st != BM_OK) return st;
    if (patients_in == NULL || doses_in == NULL || state_out == NULL ||
        pk_metrics_out == NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->n_patients;
    const size_t sz_tr = (size_t)B * (size_t)params->n_steps * sizeof(float);
    bio_ptr_range ins[3] = {
        {patients_in, (size_t)B * 24u * sizeof(float)},
        {doses_in, (size_t)B * 4u * sizeof(float)},
        {init_state_in,
         init_state_in != NULL ? (size_t)B * 9u * sizeof(float) : 0u},
    };
    bio_ptr_range outs[4] = {
        {state_out, (size_t)B * 10u * sizeof(float)},
        {pk_metrics_out, (size_t)B * 8u * sizeof(float)},
        {c_art_traj_out, c_art_traj_out != NULL ? sz_tr : 0u},
        {effect_traj_out, effect_traj_out != NULL ? sz_tr : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_biomed_cpu_pbpk_range(
        patients_in, doses_in, init_state_in, state_out, pk_metrics_out,
        c_art_traj_out, effect_traj_out, params, 0u, B,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iterations = params->n_steps;
        info->counts[0] = B;
        info->counts[1] = params->n_steps;
        info->counts[2] = params->n_doses;
        info->total_value = tot / (double)B;
        info->aux_value = aux / (double)B;
        info->output_rms = ssq_rms_d(sc, ss, B);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 5 CPU: Musculoskeletal Hill Dynamics & Dual Semismooth Newton QP
// ===========================================================================

static inline double hill_fv_d(double vt, double af, double f_ecc)
{
    if (vt <= -1.0) return 0.0;
    if (vt <= 0.0) {
        return (1.0 + vt) / (1.0 - vt / af);
    }
    double b_ecc = (f_ecc - 1.0) / (1.0 + 1.0 / af);
    if (vt > 1.0) {
        return 1.0 + (f_ecc - 1.0) / (1.0 + b_ecc / vt);
    }
    return 1.0 + ((f_ecc - 1.0) * vt) / (vt + b_ecc);
}

static inline double hill_fpe_d(double lt, double k_pe, double eps0m)
{
    if (lt <= 1.0) return 0.0;
    double x = (k_pe * (lt - 1.0)) / eps0m;
    if (x > 40.0) x = 40.0;
    return expm1(x) / expm1(k_pe);
}

static inline int chol_solve_spd_d(uint32_t d,
                                   const double h[BM_BIOMED_MAX_DOFS]
                                                 [BM_BIOMED_MAX_DOFS],
                                   double reg, const double rhs[BM_BIOMED_MAX_DOFS],
                                   double x[BM_BIOMED_MAX_DOFS])
{
    double l[BM_BIOMED_MAX_DOFS][BM_BIOMED_MAX_DOFS];
    for (uint32_t r = 0u; r < d; r++) {
        for (uint32_t c = 0u; c <= r; c++) {
            double s = h[r][c] + (r == c ? reg : 0.0);
            for (uint32_t k = 0u; k < c; k++) s -= l[r][k] * l[c][k];
            if (r == c) {
                if (!(s > 1e-18) || !isfinite(s)) return 0;
                l[r][r] = sqrt(s);
            } else {
                l[r][c] = s / l[c][c];
            }
        }
    }
    double y[BM_BIOMED_MAX_DOFS];
    for (uint32_t r = 0u; r < d; r++) {
        double s = rhs[r];
        for (uint32_t k = 0u; k < r; k++) s -= l[r][k] * y[k];
        y[r] = s / l[r][r];
    }
    for (uint32_t rr = d; rr > 0u; rr--) {
        uint32_t r = rr - 1u;
        double s = y[r];
        for (uint32_t k = r + 1u; k < d; k++) s -= l[k][r] * x[k];
        x[r] = s / l[r][r];
    }
    return 1;
}

static inline double muscle_dual_phi_d(
    uint32_t M, uint32_t D,
    const double at[BM_BIOMED_MAX_DOFS][BM_BIOMED_MAX_MUSCLES],
    const double wt[BM_BIOMED_MAX_MUSCLES], const double tau_h[BM_BIOMED_MAX_DOFS],
    const double lam[BM_BIOMED_MAX_DOFS], double eps_reg)
{
    double val = 0.0;
    for (uint32_t m = 0u; m < M; m++) {
        double z = 0.0;
        for (uint32_t d = 0u; d < D; d++) z += at[d][m] * lam[d];
        if (z >= wt[m]) {
            val += z - 0.5 * wt[m];
        } else if (z > 0.0) {
            val += 0.5 * (z * z) / wt[m];
        }
    }
    double reg_t = 0.0;
    for (uint32_t d = 0u; d < D; d++) {
        val -= lam[d] * tau_h[d];
        reg_t += lam[d] * lam[d];
    }
    return val + 0.5 * eps_reg * reg_t;
}

typedef struct muscle_range_job {
    const float *muscles_in;
    const float *weights_in;
    const float *kin_in;
    const float *moment_arms_in;
    const float *torques_in;
    float *act_out;
    float *forces_out;
    float *curves_out;
    float *residual_out;
    const bm_biomed_muscle_params *p;
    uint32_t f0;
    uint32_t f1;
    uint32_t nthreads;
    int want_stats;
    double tot_t[BM_BIOMED_MAX_THREADS];
    double aux_t[BM_BIOMED_MAX_THREADS];
    double sc_t[BM_BIOMED_MAX_THREADS];
    double ss_t[BM_BIOMED_MAX_THREADS];
    double pk_t[BM_BIOMED_MAX_THREADS];
    uint32_t conv_t[BM_BIOMED_MAX_THREADS];
    _Atomic uint32_t err_flags;
} muscle_range_job;

static void muscle_range_worker(void *ctx, uint32_t tid)
{
    muscle_range_job *j = (muscle_range_job *)ctx;
    const uint32_t nthreads = j->nthreads;
    const bm_biomed_muscle_params *p = j->p;
    const uint32_t M = p->n_muscles;
    const uint32_t D = p->n_dofs;
    const uint32_t cnt = j->f1 - j->f0;
    const uint32_t b0 = j->f0 + (uint32_t)(((uint64_t)cnt * tid) / nthreads);
    const uint32_t b1 =
        j->f0 + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / nthreads);
    const double af = (double)p->hill_af;
    const double tol = (double)p->tol;

    double f0_max[BM_BIOMED_MAX_MUSCLES], l_opt[BM_BIOMED_MAX_MUSCLES];
    double v_max[BM_BIOMED_MAX_MUSCLES], sin_a0[BM_BIOMED_MAX_MUSCLES];
    double w_fl[BM_BIOMED_MAX_MUSCLES], f_ecc[BM_BIOMED_MAX_MUSCLES];
    double k_pe[BM_BIOMED_MAX_MUSCLES], eps0m[BM_BIOMED_MAX_MUSCLES];
    double wm[BM_BIOMED_MAX_MUSCLES];
    double s_w = 0.0;
    for (uint32_t m = 0u; m < M; m++) {
        const float *mp = j->muscles_in + (size_t)m * 8u;
        f0_max[m] = (double)mp[0];
        l_opt[m] = (double)mp[1];
        v_max[m] = (double)mp[2];
        sin_a0[m] = sin((double)mp[3]);
        w_fl[m] = (double)mp[4];
        f_ecc[m] = (double)mp[5];
        k_pe[m] = (double)mp[6];
        eps0m[m] = (double)mp[7];
        wm[m] = j->weights_in != NULL ? (double)j->weights_in[m] : 1.0;
        if (wm[m] > s_w) s_w = wm[m];
    }
    double wt[BM_BIOMED_MAX_MUSCLES];
    for (uint32_t m = 0u; m < M; m++) wt[m] = wm[m] / s_w;

    double ltot = 0.0, laux = 0.0, lsc = 0.0, lss = 0.0, lpk = 0.0;
    uint32_t lconv = 0u, lfl = 0u;

    for (uint32_t f = b0; f < b1; f++) {
        const float *kin = j->kin_in + (size_t)f * M * 2u;
        const float *rmat = j->moment_arms_in + (size_t)f * D * M;
        const float *tau = j->torques_in + (size_t)f * D;

        if (!bio_all_finite_f32(kin, 2u * M) ||
            !bio_all_finite_f32(rmat, (size_t)D * M) ||
            !bio_all_finite_f32(tau, D)) {
            lfl |= BM_BIO_ST_NONFINITE;
            continue;
        }

        double f_avail[BM_BIOMED_MAX_MUSCLES], f_pass[BM_BIOMED_MAX_MUSCLES];
        double c_fl[BM_BIOMED_MAX_MUSCLES], c_fv[BM_BIOMED_MAX_MUSCLES];
        double c_fpe[BM_BIOMED_MAX_MUSCLES], c_ca[BM_BIOMED_MAX_MUSCLES];
        int rng_bad = 0;
        for (uint32_t m = 0u; m < M; m++) {
            double lm = (double)kin[2u * m];
            double vm = (double)kin[2u * m + 1u];
            if (!(lm > 0.0)) {
                rng_bad = 1;
                break;
            }
            double lt = lm / l_opt[m];
            double vt = vm / (v_max[m] * l_opt[m]);
            double dl = (lt - 1.0) / w_fl[m];
            double fl = exp(-(dl * dl));
            double fv = hill_fv_d(vt, af, f_ecc[m]);
            double fpe = hill_fpe_d(lt, k_pe[m], eps0m[m]);
            double sa = sin_a0[m] / lt;
            if (sa > 0.99) sa = 0.99;
            double ca = sqrt(1.0 - sa * sa);
            c_fl[m] = fl;
            c_fv[m] = fv;
            c_fpe[m] = fpe;
            c_ca[m] = ca;
            f_avail[m] = f0_max[m] * fl * fv * ca;
            f_pass[m] = f0_max[m] * fpe * ca;
        }
        if (rng_bad) {
            lfl |= BM_BIO_ST_RANGE;
            continue;
        }

        // Build active torque matrix A = R * diag(f_avail) and net demand
        double amat[BM_BIOMED_MAX_DOFS][BM_BIOMED_MAX_MUSCLES];
        double tau_net[BM_BIOMED_MAX_DOFS];
        double s_a = 0.0;
        for (uint32_t d = 0u; d < D; d++) {
            double tp = 0.0;
            const float *rrow = rmat + (size_t)d * M;
            for (uint32_t m = 0u; m < M; m++) {
                double rdm = (double)rrow[m];
                tp += rdm * f_pass[m];
                double adm = rdm * f_avail[m];
                amat[d][m] = adm;
                double aa = fabs(adm);
                if (aa > s_a) s_a = aa;
            }
            tau_net[d] = (double)tau[d] - tp;
        }

        double act[BM_BIOMED_MAX_MUSCLES];
        for (uint32_t m = 0u; m < M; m++) act[m] = 0.0;

        if (s_a > 0.0) {
            double at[BM_BIOMED_MAX_DOFS][BM_BIOMED_MAX_MUSCLES];
            double tau_h[BM_BIOMED_MAX_DOFS];
            double tau_nrm = 0.0, tau_raw2 = 0.0;
            for (uint32_t d = 0u; d < D; d++) {
                tau_h[d] = tau_net[d] / s_a;
                tau_nrm += tau_h[d] * tau_h[d];
                tau_raw2 += (double)tau[d] * (double)tau[d];
                for (uint32_t m = 0u; m < M; m++) at[d][m] = amat[d][m] / s_a;
            }
            tau_nrm = sqrt(tau_nrm);
            double g_stop = (0.1 * tol * (1.0 + sqrt(tau_raw2))) / s_a;
            double g_min = 1e-12 * (1.0 + tau_nrm);
            if (g_stop < g_min) g_stop = g_min;
            double eps_reg = (p->reserve_reg > 0.0f)
                                 ? (((double)p->reserve_reg / s_a) * (s_w / s_a))
                                 : 0.0;
            if (!isfinite(eps_reg)) {
                lfl |= BM_BIO_ST_NONFINITE;
                continue;
            }
            double lam[BM_BIOMED_MAX_DOFS];
            memset(lam, 0, sizeof lam);

            for (uint32_t it = 0u; it < p->max_iters; it++) {
                double z[BM_BIOMED_MAX_MUSCLES];
                double g[BM_BIOMED_MAX_DOFS];
                for (uint32_t d = 0u; d < D; d++) g[d] = -tau_h[d] + eps_reg * lam[d];
                for (uint32_t m = 0u; m < M; m++) {
                    double zm = 0.0;
                    for (uint32_t d = 0u; d < D; d++) zm += at[d][m] * lam[d];
                    z[m] = zm;
                    double am = zm / wt[m];
                    if (am < 0.0) am = 0.0;
                    if (am > 1.0) am = 1.0;
                    act[m] = am;
                    for (uint32_t d = 0u; d < D; d++) g[d] += at[d][m] * am;
                }
                double gnrm = 0.0;
                for (uint32_t d = 0u; d < D; d++) gnrm += g[d] * g[d];
                gnrm = sqrt(gnrm);
                if (gnrm <= g_stop) break;

                double h[BM_BIOMED_MAX_DOFS][BM_BIOMED_MAX_DOFS];
                memset(h, 0, sizeof h);
                uint32_t n_free = 0u;
                for (uint32_t m = 0u; m < M; m++) {
                    int is_free = (it == 0u) || (z[m] > 0.0 && z[m] < wt[m]);
                    if (is_free) {
                        n_free++;
                        double iw = 1.0 / wt[m];
                        for (uint32_t r = 0u; r < D; r++) {
                            double ar = at[r][m] * iw;
                            for (uint32_t c = 0u; c <= r; c++) {
                                h[r][c] += ar * at[c][m];
                            }
                        }
                    }
                }
                if (n_free == 0u) {
                    for (uint32_t m = 0u; m < M; m++) {
                        double dir = 0.0;
                        for (uint32_t d = 0u; d < D; d++) dir -= at[d][m] * g[d];
                        if ((z[m] <= 0.0 && dir > 0.0) ||
                            (z[m] >= wt[m] && dir < 0.0)) {
                            n_free++;
                            double iw = 1.0 / wt[m];
                            for (uint32_t r = 0u; r < D; r++) {
                                double ar = at[r][m] * iw;
                                for (uint32_t c = 0u; c <= r; c++) {
                                    h[r][c] += ar * at[c][m];
                                }
                            }
                        }
                    }
                }
                double neg_g[BM_BIOMED_MAX_DOFS], step[BM_BIOMED_MAX_DOFS];
                for (uint32_t d = 0u; d < D; d++) neg_g[d] = -g[d];
                int solved = 0;
                if (n_free > 0u) {
                    double tr_h = 0.0;
                    for (uint32_t d = 0u; d < D; d++) {
                        h[d][d] += eps_reg;
                        tr_h += h[d][d];
                    }
                    double reg = 1e-11 * (tr_h / (double)D + 1e-6);
                    for (int tries = 0; tries < 10; tries++) {
                        if (chol_solve_spd_d(D, h, reg, neg_g, step)) {
                            solved = 1;
                            break;
                        }
                        reg = reg > 1e-12 ? reg * 100.0 : 1e-8;
                    }
                }
                if (!solved) {
                    for (uint32_t d = 0u; d < D; d++) step[d] = -g[d];
                }

                double gtd = 0.0;
                for (uint32_t d = 0u; d < D; d++) gtd += g[d] * step[d];
                if (!(gtd < 0.0)) {
                    for (uint32_t d = 0u; d < D; d++) step[d] = -g[d];
                    gtd = -(gnrm * gnrm);
                }

                double phi0 = muscle_dual_phi_d(M, D, at, wt, tau_h, lam, eps_reg);
                double alpha = 1.0;
                double lam_try[BM_BIOMED_MAX_DOFS];
                for (int ls = 0; ls < 20; ls++) {
                    for (uint32_t d = 0u; d < D; d++) {
                        lam_try[d] = lam[d] + alpha * step[d];
                    }
                    double phi1 =
                        muscle_dual_phi_d(M, D, at, wt, tau_h, lam_try, eps_reg);
                    if (phi1 <= phi0 + 1e-4 * alpha * gtd) break;
                    alpha *= 0.5;
                }
                for (uint32_t d = 0u; d < D; d++) lam[d] += alpha * step[d];
                double lam_nrm = 0.0;
                for (uint32_t d = 0u; d < D; d++) lam_nrm += lam[d] * lam[d];
                if (!isfinite(lam_nrm) || lam_nrm > 1e18) break;
            }

            // Final primal projection from converged lambda
            for (uint32_t m = 0u; m < M; m++) {
                double zm = 0.0;
                for (uint32_t d = 0u; d < D; d++) zm += at[d][m] * lam[d];
                double am = zm / wt[m];
                if (am < 0.0) am = 0.0;
                if (am > 1.0) am = 1.0;
                act[m] = am;
            }
        }

        // Write outputs and compute true torque residual ||R F - tau||_2
        float *ao = j->act_out + (size_t)f * M;
        float *fo = j->forces_out + (size_t)f * M;
        float *co = j->curves_out != NULL
                        ? j->curves_out + (size_t)f * M * 4u
                        : NULL;
        double f_tot[BM_BIOMED_MAX_MUSCLES];
        for (uint32_t m = 0u; m < M; m++) {
            double ft = f_avail[m] * act[m] + f_pass[m];
            f_tot[m] = ft;
            ao[m] = (float)act[m];
            fo[m] = (float)ft;
            if (!isfinite(ao[m]) || !isfinite(fo[m])) lfl |= BM_BIO_ST_NONFINITE;
            if (co != NULL) {
                co[4u * m + 0u] = (float)c_fl[m];
                co[4u * m + 1u] = (float)c_fv[m];
                co[4u * m + 2u] = (float)c_fpe[m];
                co[4u * m + 3u] = (float)c_ca[m];
            }
            if (j->want_stats) {
                ltot += (double)ao[m];
                laux += (double)fo[m];
                ssq_add_d(&lsc, &lss, (double)fo[m]);
                double afv = fabs((double)fo[m]);
                if (afv > lpk) lpk = afv;
            }
        }

        double res2 = 0.0, tau2 = 0.0;
        for (uint32_t d = 0u; d < D; d++) {
            double tr = 0.0;
            const float *rrow = rmat + (size_t)d * M;
            for (uint32_t m = 0u; m < M; m++) tr += (double)rrow[m] * f_tot[m];
            double diff = tr - (double)tau[d];
            res2 += diff * diff;
            tau2 += (double)tau[d] * (double)tau[d];
        }
        double res = sqrt(res2);
        if (j->residual_out != NULL) {
            j->residual_out[f] = (float)res;
            if (!isfinite(j->residual_out[f])) lfl |= BM_BIO_ST_NONFINITE;
        }
        if (res <= tol * (1.0 + sqrt(tau2))) lconv++;
    }

    j->tot_t[tid] = ltot;
    j->aux_t[tid] = laux;
    j->sc_t[tid] = lsc;
    j->ss_t[tid] = lss;
    j->pk_t[tid] = lpk;
    j->conv_t[tid] = lconv;
    if (lfl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, lfl, memory_order_relaxed);
    }
}

BM_BIO_HIDDEN bm_status bm_biomed_validate_muscle_shared(
    const float *muscles_in, const float *weights_in, uint32_t M)
{
    if (!bio_all_finite_f32(muscles_in, (size_t)M * 8u)) {
        return BM_ERR_NONFINITE;
    }
    if (weights_in != NULL && !bio_all_finite_f32(weights_in, M)) {
        return BM_ERR_NONFINITE;
    }
    for (uint32_t m = 0u; m < M; m++) {
        const float *mp = muscles_in + (size_t)m * 8u;
        if (!(mp[0] > 0.0f) || !(mp[1] > 0.0f) || !(mp[2] > 0.0f) ||
            mp[3] < 0.0f || (double)mp[3] > BM_BIO_PI / 3.0 + 1e-5 ||
            !(mp[4] > 0.0f) || !(mp[5] > 1.0f) || !(mp[6] > 0.0f) ||
            !(mp[7] > 0.0f) || !isfinite(1.0f / mp[1]) ||
            !isfinite(mp[2] * mp[1]) || !(mp[2] * mp[1] > 0.0f) ||
            !isfinite(1.0f / (mp[2] * mp[1])) || !isfinite(1.0f / mp[4]) ||
            !isfinite(1.0f / mp[7]) || !isfinite(expm1f(mp[6]))) {
            return BM_ERR_RANGE;
        }
        if (weights_in != NULL &&
            (!(weights_in[m] > 0.0f) || !isfinite(1.0f / weights_in[m]))) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

BM_BIO_HIDDEN bm_status bm_biomed_cpu_muscle_range(
    const float *muscles_in, const float *weights_in, const float *kin_in,
    const float *moment_arms_in, const float *torques_in, float *act_out,
    float *forces_out, float *curves_out, float *residual_out,
    const bm_biomed_muscle_params *params, uint32_t f0, uint32_t f1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *conv_out)
{
    uint32_t cnt = f1 - f0;
    if (cnt == 0u) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        if (conv_out) *conv_out = 0u;
        return BM_OK;
    }
    muscle_range_job job;
    memset(&job, 0, sizeof job);
    job.muscles_in = muscles_in;
    job.weights_in = weights_in;
    job.kin_in = kin_in;
    job.moment_arms_in = moment_arms_in;
    job.torques_in = torques_in;
    job.act_out = act_out;
    job.forces_out = forces_out;
    job.curves_out = curves_out;
    job.residual_out = residual_out;
    job.p = params;
    job.f0 = f0;
    job.f1 = f1;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.err_flags, 0u);

    uint32_t nt = resolve_threads(params->threads, cnt, 32u);
    job.nthreads = nt;
    if (nt <= 1u) {
        muscle_range_worker(&job, 0u);
    } else {
        bm_sme_pool_run(muscle_range_worker, &job, nt);
    }
    uint32_t fl = atomic_load_explicit(&job.err_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (tot_out != NULL) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t conv = 0u;
        for (uint32_t t = 0u; t < nt; t++) {
            tot += job.tot_t[t];
            aux += job.aux_t[t];
            ssq_merge_d(&sc, &ss, job.sc_t[t], job.ss_t[t]);
            if (job.pk_t[t] > pk) pk = job.pk_t[t];
            conv += job.conv_t[t];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
        *conv_out = conv;
    }
    return BM_OK;
}

bm_status bm_cpu_biomed_muscle_f32(
    const float *muscles_in, const float *weights_in, const float *kin_in,
    const float *moment_arms_in, const float *torques_in, float *act_out,
    float *forces_out, float *curves_out, float *residual_out,
    const bm_biomed_muscle_params *params, bm_biomed_info *info)
{
    bm_status st = bm_biomed_muscle_params_check(params);
    if (st != BM_OK) return st;
    if (muscles_in == NULL || kin_in == NULL || moment_arms_in == NULL ||
        torques_in == NULL || act_out == NULL || forces_out == NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->n_frames;
    const uint32_t M = params->n_muscles;
    const uint32_t D = params->n_dofs;
    bio_ptr_range ins[5] = {
        {muscles_in, (size_t)M * 8u * sizeof(float)},
        {weights_in, weights_in != NULL ? (size_t)M * sizeof(float) : 0u},
        {kin_in, (size_t)B * M * 2u * sizeof(float)},
        {moment_arms_in, (size_t)B * D * M * sizeof(float)},
        {torques_in, (size_t)B * D * sizeof(float)},
    };
    bio_ptr_range outs[4] = {
        {act_out, (size_t)B * M * sizeof(float)},
        {forces_out, (size_t)B * M * sizeof(float)},
        {curves_out, curves_out != NULL ? (size_t)B * M * 4u * sizeof(float) : 0u},
        {residual_out, residual_out != NULL ? (size_t)B * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

    // Check NONFINITE across all inputs first (NONFINITE > RANGE)
    if (!bio_all_finite_f32(muscles_in, (size_t)M * 8u) ||
        (weights_in != NULL && !bio_all_finite_f32(weights_in, M)) ||
        !bio_all_finite_f32(kin_in, (size_t)B * M * 2u) ||
        !bio_all_finite_f32(moment_arms_in, (size_t)B * D * M) ||
        !bio_all_finite_f32(torques_in, (size_t)B * D)) {
        return BM_ERR_NONFINITE;
    }
    st = bm_biomed_validate_muscle_shared(muscles_in, weights_in, M);
    if (st != BM_OK) return st;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t conv = 0u;
    st = bm_biomed_cpu_muscle_range(
        muscles_in, weights_in, kin_in, moment_arms_in, torques_in, act_out,
        forces_out, curves_out, residual_out, params, 0u, B,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL, info != NULL ? &conv : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        size_t bm = (size_t)B * (size_t)M;
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iterations = params->max_iters;
        info->counts[0] = B;
        info->counts[1] = M;
        info->counts[2] = D;
        info->counts[3] = conv;
        info->total_value = tot / (double)bm;
        info->aux_value = aux / (double)bm;
        info->output_rms = ssq_rms_d(sc, ss, bm);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6 CPU: 3D Heterogeneous Pennes Bio-Heat & Arrhenius/CEM43 Ablation
// ===========================================================================

typedef struct bioheat_step_job {
    const float *t_cur;
    const float *k_in;
    const float *omega_in;
    const float *q_ext_in;
    float *t_nxt;
    float *dmg_io;
    float *cem_io;
    const bm_biomed_bioheat_params *p;
    double log_arrh_a;
    uint32_t nthreads;
    int has_arrh;
    _Atomic uint32_t err_flags;
} bioheat_step_job;

static void bioheat_step_worker(void *ctx, uint32_t tid)
{
    bioheat_step_job *j = (bioheat_step_job *)ctx;
    const uint32_t nthreads = j->nthreads;
    const bm_biomed_bioheat_params *p = j->p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t plane = (size_t)nx * (size_t)ny;
    const uint32_t zb = (uint32_t)(((uint64_t)nz * tid) / nthreads);
    const uint32_t ze = (uint32_t)(((uint64_t)nz * (tid + 1u)) / nthreads);

    const double dx = (double)p->dx, dy = (double)p->dy, dz = (double)p->dz;
    const double dx2 = dx * dx, dy2 = dy * dy, dz2 = dz * dz;
    const double dt = (double)p->dt;
    const double rho_c = (double)p->rho_c;
    const double rho_b_cb = (double)p->rho_b_cb;
    const double t_a = (double)p->t_arterial;
    const double q_met = (double)p->q_met;
    const double k_uni = (double)p->k_uniform;
    const double w_uni = (double)p->omega_b0;
    const double beta_s = (double)p->stasis_beta;
    const double ea_r = (double)p->arrh_ea / (double)p->gas_r;
    const double k_off = (double)p->temp_kelvin_offset;
    const int is_dir = (p->bc == BM_BIOMED_BC_DIRICHLET);
    const float *tc = j->t_cur;
    const float *ki = j->k_in;
    uint32_t lfl = 0u;

    for (uint32_t z = zb; z < ze; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            size_t row = (size_t)z * plane + (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                size_t idx = row + x;
                double t0 = (double)tc[idx];
                double omg_dmg = (double)j->dmg_io[idx];
                double t_new;

                if (is_dir && (x == 0u || x + 1u == nx || y == 0u ||
                               y + 1u == ny || z == 0u || z + 1u == nz)) {
                    t_new = t_a;
                } else {
                    double div_k = 0.0;
                    if (ki == NULL) {
                        double txp = (x + 1u < nx) ? ((double)tc[idx + 1u] - t0) : 0.0;
                        double txm = (x > 0u) ? (t0 - (double)tc[idx - 1u]) : 0.0;
                        double typ = (y + 1u < ny) ? ((double)tc[idx + nx] - t0) : 0.0;
                        double tym = (y > 0u) ? (t0 - (double)tc[idx - nx]) : 0.0;
                        double tzp = (z + 1u < nz) ? ((double)tc[idx + plane] - t0) : 0.0;
                        double tzm = (z > 0u) ? (t0 - (double)tc[idx - plane]) : 0.0;
                        div_k = k_uni * ((txp - txm) / dx2 + (typ - tym) / dy2 +
                                         (tzp - tzm) / dz2);
                    } else {
                        double k0 = (double)ki[idx];
                        double fx_p = (x + 1u < nx)
                                          ? harmonic_k_d(k0, (double)ki[idx + 1u]) *
                                                ((double)tc[idx + 1u] - t0)
                                          : 0.0;
                        double fx_m = (x > 0u)
                                          ? harmonic_k_d(k0, (double)ki[idx - 1u]) *
                                                (t0 - (double)tc[idx - 1u])
                                          : 0.0;
                        double fy_p = (y + 1u < ny)
                                          ? harmonic_k_d(k0, (double)ki[idx + nx]) *
                                                ((double)tc[idx + nx] - t0)
                                          : 0.0;
                        double fy_m = (y > 0u)
                                          ? harmonic_k_d(k0, (double)ki[idx - nx]) *
                                                (t0 - (double)tc[idx - nx])
                                          : 0.0;
                        double fz_p = (z + 1u < nz)
                                          ? harmonic_k_d(k0, (double)ki[idx + plane]) *
                                                ((double)tc[idx + plane] - t0)
                                          : 0.0;
                        double fz_m = (z > 0u)
                                          ? harmonic_k_d(k0, (double)ki[idx - plane]) *
                                                (t0 - (double)tc[idx - plane])
                                          : 0.0;
                        div_k = (fx_p - fx_m) / dx2 + (fy_p - fy_m) / dy2 +
                                (fz_p - fz_m) / dz2;
                    }

                    double w0 = j->omega_in != NULL ? (double)j->omega_in[idx]
                                                    : w_uni;
                    double w_eff =
                        beta_s > 0.0 ? w0 * exp(-beta_s * omg_dmg) : w0;
                    double q_ext =
                        j->q_ext_in != NULL ? (double)j->q_ext_in[idx] : 0.0;

                    double gam = (w_eff * rho_b_cb) / rho_c;
                    double s_heat = (div_k + q_met + q_ext) / rho_c;
                    double z_exp = gam * dt;
                    if (z_exp > 0.0) {
                        t_new = t_a + (t0 - t_a) * exp(-z_exp) +
                                s_heat * dt * phi1_neg_d(z_exp);
                    } else {
                        t_new = t0 + s_heat * dt;
                    }
                }

                double t_mid = 0.5 * (t0 + t_new);
                double t_k = t_mid + k_off;
                if (!isfinite(t_new) || !isfinite(t_k)) {
                    lfl |= BM_BIO_ST_NONFINITE;
                    j->t_nxt[idx] = 0.0f;
                    continue;
                }
                if (!(t_k > 1.0)) {
                    lfl |= BM_BIO_ST_RANGE;
                    j->t_nxt[idx] = (float)t_new;
                    continue;
                }

                double d_omg = 0.0;
                if (j->has_arrh) {
                    double ex = j->log_arrh_a - ea_r / t_k;
                    if (ex > -88.0) {
                        d_omg = dt * exp(ex);
                    }
                }
                double dmg_new = omg_dmg + d_omg;
                float tf = (float)t_new;
                float df = (float)dmg_new;
                if (!isfinite(tf) || !isfinite(df)) {
                    lfl |= BM_BIO_ST_NONFINITE;
                    tf = 0.0f;
                    df = 0.0f;
                }
                j->t_nxt[idx] = tf;
                j->dmg_io[idx] = df;

                if (j->cem_io != NULL) {
                    double t_c = t_k - 273.15;
                    double lnr = t_c >= 43.0 ? BM_BIO_LN2 : BM_BIO_LN4;
                    double ce_exp = (t_c - 43.0) * lnr;
                    double d_cem = 0.0;
                    if (ce_exp > -88.0) {
                        d_cem = (dt / 60.0) * exp(ce_exp);
                    }
                    double cem_new = (double)j->cem_io[idx] + d_cem;
                    float cf = (float)cem_new;
                    if (!isfinite(cf)) {
                        lfl |= BM_BIO_ST_NONFINITE;
                        cf = 0.0f;
                    }
                    j->cem_io[idx] = cf;
                }
            }
        }
    }
    if (lfl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, lfl, memory_order_relaxed);
    }
}

bm_status bm_cpu_biomed_bioheat_f32(
    const float *temp_in, const float *k_in, const float *omega_in,
    const float *q_ext_in, const float *damage_in, float *temp_out,
    float *damage_out, float *cem43_out,
    const bm_biomed_bioheat_params *params, bm_biomed_info *info)
{
    bm_status st = bm_biomed_bioheat_params_check(params);
    if (st != BM_OK) return st;
    if (temp_in == NULL || temp_out == NULL || damage_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t N =
        (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
    const size_t sz = N * sizeof(float);
    bio_ptr_range ins[5] = {
        {temp_in, sz},
        {k_in, k_in != NULL ? sz : 0u},
        {omega_in, omega_in != NULL ? sz : 0u},
        {q_ext_in, q_ext_in != NULL ? sz : 0u},
        {damage_in, damage_in != NULL ? sz : 0u},
    };
    bio_ptr_range outs[3] = {
        {temp_out, sz},
        {damage_out, sz},
        {cem43_out, cem43_out != NULL ? sz : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 5u)) return BM_ERR_ARG;

    // Strict NONFINITE > RANGE validation across all active inputs
    if (!bio_all_finite_f32(temp_in, N) ||
        (k_in != NULL && !bio_all_finite_f32(k_in, N)) ||
        (omega_in != NULL && !bio_all_finite_f32(omega_in, N)) ||
        (q_ext_in != NULL && !bio_all_finite_f32(q_ext_in, N)) ||
        (damage_in != NULL && !bio_all_finite_f32(damage_in, N))) {
        return BM_ERR_NONFINITE;
    }
    const double k_off = (double)params->temp_kelvin_offset;
    for (size_t i = 0u; i < N; i++) {
        if (!((double)temp_in[i] + k_off > 1.0)) return BM_ERR_RANGE;
        if (k_in != NULL && !(k_in[i] > 0.0f)) return BM_ERR_RANGE;
        if (omega_in != NULL && omega_in[i] < 0.0f) return BM_ERR_RANGE;
        if (damage_in != NULL && damage_in[i] < 0.0f) return BM_ERR_RANGE;
    }

    int t_slot = -1;
    float *t_tmp = (float *)bio_scratch_alloc(sz, &t_slot);
    if (t_tmp == NULL) return BM_ERR_MEMORY;

    if (damage_in != NULL) {
        memcpy(damage_out, damage_in, sz);
    } else {
        memset(damage_out, 0, sz);
    }
    if (cem43_out != NULL) {
        memset(cem43_out, 0, sz);
    }

    const uint32_t nsteps = params->n_steps;
    const uint32_t nt = resolve_threads(params->threads, params->nz, 2u);
    const int has_arrh = (params->arrh_a > 0.0f);
    const double log_a = has_arrh ? log((double)params->arrh_a) : 0.0;
    uint32_t err_fl = 0u;

    for (uint32_t s = 0u; s < nsteps; s++) {
        int to_out = (((nsteps - 1u - s) & 1u) == 0u);
        const float *tc = (s == 0u) ? temp_in : (to_out ? t_tmp : temp_out);
        float *tn = to_out ? temp_out : t_tmp;

        bioheat_step_job job;
        job.t_cur = tc;
        job.k_in = k_in;
        job.omega_in = omega_in;
        job.q_ext_in = q_ext_in;
        job.t_nxt = tn;
        job.dmg_io = damage_out;
        job.cem_io = cem43_out;
        job.p = params;
        job.log_arrh_a = log_a;
        job.nthreads = nt;
        job.has_arrh = has_arrh;
        atomic_init(&job.err_flags, 0u);

        if (nt <= 1u) {
            bioheat_step_worker(&job, 0u);
        } else {
            bm_sme_pool_run(bioheat_step_worker, &job, nt);
        }
        err_fl |= atomic_load_explicit(&job.err_flags, memory_order_relaxed);
        if (err_fl != 0u) break;
    }

    if (err_fl == 0u && info != NULL) {
        double sum_t = 0.0, sum_d = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t nec = 0u;
        for (size_t i = 0u; i < N; i++) {
            double tv = (double)temp_out[i];
            double dv = (double)damage_out[i];
            sum_t += tv;
            sum_d += dv;
            ssq_add_d(&sc, &ss, tv);
            double at = fabs(tv);
            if (at > pk) pk = at;
            if (dv >= 1.0) nec++;
        }
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)N;
        info->iterations = nsteps;
        info->counts[0] = params->nx;
        info->counts[1] = params->ny;
        info->counts[2] = params->nz;
        info->counts[3] = nec;
        info->total_value = sum_t / (double)N;
        info->aux_value = sum_d / (double)N;
        info->output_rms = ssq_rms_d(sc, ss, N);
        info->output_peak = pk;
    }

    bio_scratch_free(t_tmp, t_slot);
    return flags_to_status(err_fl);
}
