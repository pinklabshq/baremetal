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

#include <baremetal/condmat.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Condensed Matter & Quantum
// Solid-State Physics engine. Zero SVE outside streaming mode; zero Apple
// compute frameworks.

#define BM_CONDMAT_HIDDEN __attribute__((visibility("hidden")))
#define CM_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define CM_ST_NONFINITE 1u
#define CM_ST_RANGE 2u
#define CM_ST_MEMORY 4u
#define CM_PI 3.14159265358979323846264338327950288
#define CM_TWO_PI 6.28318530717958647692528676655900577
#define CM_PHILOX_M0 0xD2511F53u
#define CM_PHILOX_M1 0xCD9E8D57u
#define CM_PHILOX_W0 0x9E3779B9u
#define CM_PHILOX_W1 0xBB67AE85u
#define CM_PHILOX_TAG 0x434D4154u

// ---------------------------------------------------------------------------
// Performance-Core Detection, Pool Wrapper & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_cm_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_cm_pcores = 1u;

static void detect_cm_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_CONDMAT_MAX_THREADS) cores = BM_CONDMAT_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_cm_pcores = cores;
}

BM_CONDMAT_HIDDEN uint32_t bm_condmat_pcores(void)
{
    pthread_once(&g_cm_pcores_once, detect_cm_pcores);
    return g_cm_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_condmat_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct cm_pool_wrap {
    void (*fn)(void *, uint32_t, uint32_t);
    void *ctx;
    uint32_t parts;
} cm_pool_wrap;

static void cm_pool_tramp(void *raw, uint32_t idx)
{
    cm_pool_wrap *w = (cm_pool_wrap *)raw;
    w->fn(w->ctx, idx, w->parts);
}

static void cm_pool_run(void (*fn)(void *, uint32_t, uint32_t), void *ctx,
                        uint32_t parts)
{
    if (parts <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    cm_pool_wrap w = {fn, ctx, parts};
    bm_sme_pool_run(cm_pool_tramp, &w, parts);
}

#define CM_TLS_SLOTS 16u

typedef struct cm_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} cm_tls_slot;

typedef struct cm_tls_pool {
    cm_tls_slot slots[CM_TLS_SLOTS];
} cm_tls_pool;

static pthread_once_t g_cm_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_cm_tls_key;

static void cm_tls_destroy(void *p)
{
    cm_tls_pool *tp = (cm_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < CM_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void cm_tls_key_init(void)
{
    pthread_key_create(&g_cm_tls_key, cm_tls_destroy);
}

static void *cm_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_cm_tls_once, cm_tls_key_init);
        cm_tls_pool *tp = (cm_tls_pool *)pthread_getspecific(g_cm_tls_key);
        if (tp == NULL) {
            tp = (cm_tls_pool *)calloc(1u, sizeof(cm_tls_pool));
            if (tp != NULL) pthread_setspecific(g_cm_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < CM_TLS_SLOTS; i++) {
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

static void cm_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < CM_TLS_SLOTS) {
        cm_tls_pool *tp = (cm_tls_pool *)pthread_getspecific(g_cm_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Range, Finiteness, Scaled SSQ & Philox Helpers
// ---------------------------------------------------------------------------

typedef struct cm_ptr_range {
    const void *ptr;
    size_t len;
} cm_ptr_range;

static inline int ptr_ranges_overlap(cm_ptr_range a, cm_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const cm_ptr_range *outs, size_t n_outs,
                              const cm_ptr_range *ins, size_t n_ins)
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
    if ((fl & CM_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & CM_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & CM_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

// Strictly guards positive float32 parameters against subnormal FTZ disparity
// on G16 AND overflow on reciprocal (1.0f / v).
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

static inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                 uint32_t c3, uint32_t k0, uint32_t k1,
                                 uint32_t out[4])
{
    for (uint32_t step = 0u; step < 10u; step++) {
        uint64_t p0 = (uint64_t)CM_PHILOX_M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)CM_PHILOX_M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += CM_PHILOX_W0;
        k1 += CM_PHILOX_W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline double safe_hypot_d(double a, double b)
{
    double aa = fabs(a), ab = fabs(b);
    double mx = aa > ab ? aa : ab;
    if (mx == 0.0) return 0.0;
    double ra = a / mx, rb = b / mx;
    return mx * sqrt(ra * ra + rb * rb);
}

static inline double safe_copysign_d(double mag, double sgn)
{
    return sgn < 0.0 ? -fabs(mag) : fabs(mag);
}

// ---------------------------------------------------------------------------
// Default Constructors & Strict Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_condmat_bands_params bm_condmat_bands_params_default(
    uint32_t n_kpts, uint32_t n_orb, uint32_t n_rvecs)
{
    bm_condmat_bands_params p;
    memset(&p, 0, sizeof p);
    p.n_kpts = n_kpts;
    p.n_orb = n_orb;
    p.n_rvecs = n_rvecs;
    p.fermi_energy = 0.0f;
    return p;
}

bm_condmat_chern_params bm_condmat_chern_params_default(
    uint32_t n_sweeps, uint32_t nx, uint32_t ny, uint32_t n_orb,
    uint32_t n_rvecs, uint32_t n_occ)
{
    bm_condmat_chern_params p;
    memset(&p, 0, sizeof p);
    p.n_sweeps = n_sweeps;
    p.nx = nx;
    p.ny = ny;
    p.n_orb = n_orb;
    p.n_rvecs = n_rvecs;
    p.band_start = 0u;
    p.n_occ = n_occ;
    return p;
}

bm_condmat_kpm_params bm_condmat_kpm_params_default(
    uint32_t n_sites, uint32_t nnz, uint32_t n_moments, uint32_t n_rand_vecs,
    uint32_t n_energies, float e_scale, float e_center, uint64_t seed)
{
    bm_condmat_kpm_params p;
    memset(&p, 0, sizeof p);
    p.n_sites = n_sites;
    p.nnz = nnz;
    p.n_moments = n_moments;
    p.n_rand_vecs = n_rand_vecs;
    p.n_energies = n_energies;
    p.kernel = BM_CONDMAT_KPM_JACKSON;
    p.seed = seed;
    p.e_scale = e_scale;
    p.e_center = e_center;
    p.lorentz_lambda = 4.0f;
    p.e_fermi = e_center;
    return p;
}

bm_condmat_negf_params bm_condmat_negf_params_default(
    uint32_t n_energies, uint32_t n_ch, uint32_t n_layers, float eta)
{
    bm_condmat_negf_params p;
    memset(&p, 0, sizeof p);
    p.n_energies = n_energies;
    p.n_ch = n_ch;
    p.n_layers = n_layers;
    p.max_sr_iters = 32u;
    p.eta = eta;
    p.sr_tol = 1e-6f;
    return p;
}

bm_condmat_phonon_params bm_condmat_phonon_params_default(
    uint32_t n_qpts, uint32_t n_atoms, uint32_t dof, uint32_t n_rvecs,
    uint32_t n_temps)
{
    bm_condmat_phonon_params p;
    memset(&p, 0, sizeof p);
    p.n_qpts = n_qpts;
    p.n_atoms = n_atoms;
    p.dof = dof;
    p.n_rvecs = n_rvecs;
    p.n_temps = n_temps;
    p.enforce_asr = 1u;
    p.hbar = 1.0f;
    p.k_b = 1.0f;
    return p;
}

bm_condmat_bdg_params bm_condmat_bdg_params_default(
    uint32_t n_sweeps, uint32_t n_sites, uint32_t max_iters)
{
    bm_condmat_bdg_params p;
    memset(&p, 0, sizeof p);
    p.n_sweeps = n_sweeps;
    p.n_sites = n_sites;
    p.max_iters = max_iters;
    p.anderson_m = 4u;
    p.k_b = 1.0f;
    p.mix_beta = 0.7f;
    p.tol = 1e-5f;
    p.delta_init = 0.2f;
    return p;
}

bm_status bm_condmat_bands_params_check(const bm_condmat_bands_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_CONDMAT_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->fermi_energy)) return BM_ERR_NONFINITE;
    if (p->n_kpts == 0u || p->n_orb == 0u ||
        p->n_orb > BM_CONDMAT_MAX_BANDS_ORB || p->n_rvecs == 0u ||
        p->n_rvecs > BM_CONDMAT_MAX_BANDS_RVECS) {
        return BM_ERR_RANGE;
    }
    uint64_t k_evec = (uint64_t)p->n_kpts * p->n_orb * p->n_orb * 2ull *
                      sizeof(float);
    if (k_evec > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_condmat_chern_params_check(const bm_condmat_chern_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_CONDMAT_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_sweeps == 0u || p->nx < 2u || p->nx > BM_CONDMAT_MAX_CHERN_GRID ||
        p->ny < 2u || p->ny > BM_CONDMAT_MAX_CHERN_GRID || p->n_orb < 2u ||
        p->n_orb > BM_CONDMAT_MAX_CHERN_ORB || p->n_rvecs == 0u ||
        p->n_rvecs > BM_CONDMAT_MAX_CHERN_RVECS || p->n_occ == 0u ||
        p->n_occ > BM_CONDMAT_MAX_CHERN_OCC || p->band_start >= p->n_orb ||
        p->band_start + p->n_occ > p->n_orb) {
        return BM_ERR_RANGE;
    }
    uint64_t grid_pts = (uint64_t)p->n_sweeps * p->nx * p->ny;
    if (grid_pts > (uint64_t)UINT32_MAX / ((uint64_t)p->n_occ * p->n_orb * 8ull)) {
        return BM_ERR_RANGE;
    }
    uint64_t hr_bytes = (uint64_t)p->n_sweeps * p->n_rvecs * p->n_orb *
                        p->n_orb * 2ull * sizeof(float);
    if (hr_bytes > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_condmat_kpm_params_check(const bm_condmat_kpm_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_CONDMAT_MAX_THREADS ||
        (p->kernel != BM_CONDMAT_KPM_JACKSON &&
         p->kernel != BM_CONDMAT_KPM_LORENTZ)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->e_scale) || !isfinite(p->e_center) ||
        !isfinite(p->lorentz_lambda) || !isfinite(p->e_fermi)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_sites == 0u || p->n_moments < 2u ||
        p->n_moments > BM_CONDMAT_MAX_KPM_MOMENTS || p->n_rand_vecs == 0u ||
        p->n_rand_vecs > BM_CONDMAT_MAX_KPM_VECS) {
        return BM_ERR_RANGE;
    }
    if (!check_pos_f32(p->e_scale)) return BM_ERR_RANGE;
    if (p->kernel == BM_CONDMAT_KPM_LORENTZ) {
        if (!check_pos_f32(p->lorentz_lambda) || p->lorentz_lambda > 80.0f) {
            return BM_ERR_RANGE;
        }
        float sh = sinhf(p->lorentz_lambda);
        if (!isfinite(sh) || !(sh >= FLT_MIN) || !isfinite(1.0f / sh)) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t vec_bytes = (uint64_t)p->n_sites * p->n_rand_vecs * sizeof(float);
    uint64_t val_bytes = (uint64_t)p->nnz * sizeof(float);
    uint64_t ptr_bytes = ((uint64_t)p->n_sites + 1ull) * sizeof(uint32_t);
    if (vec_bytes > (uint64_t)UINT32_MAX || val_bytes > (uint64_t)UINT32_MAX ||
        ptr_bytes > (uint64_t)UINT32_MAX ||
        4ull * vec_bytes + 2ull * val_bytes > CM_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_condmat_negf_params_check(const bm_condmat_negf_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_CONDMAT_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->eta) || !isfinite(p->sr_tol)) return BM_ERR_NONFINITE;
    if (p->n_energies == 0u || p->n_ch == 0u ||
        p->n_ch > BM_CONDMAT_MAX_NEGF_CH || p->n_layers == 0u ||
        p->n_layers > BM_CONDMAT_MAX_NEGF_LAYERS || p->max_sr_iters == 0u ||
        p->max_sr_iters > BM_CONDMAT_MAX_NEGF_SR_ITERS) {
        return BM_ERR_RANGE;
    }
    if (!check_pos_f32(p->eta) || p->sr_tol < 0.0f) return BM_ERR_RANGE;
    uint64_t dis_bytes = (uint64_t)p->n_energies * p->n_layers * p->n_ch *
                         sizeof(float);
    if (dis_bytes > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_condmat_phonon_params_check(const bm_condmat_phonon_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_CONDMAT_MAX_THREADS ||
        p->enforce_asr > 1u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->hbar) || !isfinite(p->k_b)) return BM_ERR_NONFINITE;
    if (p->n_qpts == 0u || p->n_atoms == 0u || p->dof == 0u || p->dof > 3u ||
        p->n_rvecs == 0u || p->n_rvecs > BM_CONDMAT_MAX_PHONON_RVECS ||
        p->n_temps > BM_CONDMAT_MAX_PHONON_TEMPS) {
        return BM_ERR_RANGE;
    }
    uint64_t n_modes = (uint64_t)p->n_atoms * p->dof;
    if (n_modes == 0u || n_modes > BM_CONDMAT_MAX_PHONON_MODES) {
        return BM_ERR_RANGE;
    }
    if (!check_pos_f32(p->hbar) || !check_pos_f32(p->k_b)) {
        return BM_ERR_RANGE;
    }
    float ratio = p->hbar / p->k_b;
    if (!isfinite(ratio) || !(ratio >= FLT_MIN)) return BM_ERR_RANGE;
    uint64_t pol_bytes = (uint64_t)p->n_qpts * n_modes * n_modes * 2ull *
                         sizeof(float);
    if (pol_bytes > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_condmat_bdg_params_check(const bm_condmat_bdg_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_CONDMAT_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->k_b) || !isfinite(p->mix_beta) || !isfinite(p->tol) ||
        !isfinite(p->delta_init)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_sweeps == 0u || p->n_sites == 0u ||
        p->n_sites > BM_CONDMAT_MAX_BDG_SITES || p->max_iters == 0u ||
        p->max_iters > BM_CONDMAT_MAX_BDG_ITERS ||
        p->anderson_m > BM_CONDMAT_MAX_BDG_ANDERSON) {
        return BM_ERR_RANGE;
    }
    if (!check_pos_f32(p->k_b) || !check_pos_f32(p->mix_beta) ||
        p->mix_beta > 1.0f || p->tol < 0.0f || !check_pos_f32(p->delta_init)) {
        return BM_ERR_RANGE;
    }
    uint64_t n2 = 2ull * p->n_sites;
    uint64_t evec_bytes = (uint64_t)p->n_sweeps * n2 * n2 * sizeof(float);
    if (evec_bytes > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Core Dense Hermitian & Real Symmetric Eigensolvers (M <= 32 / 64, pure FP64)
// ---------------------------------------------------------------------------

// Real symmetric tridiagonal implicit QL (EISPACK tql2) updating complex or
// real eigenvector matrix Q[row, col] (col = eigenstate).
static void tql2_complex_d(uint32_t m, double *d, double *e, double *qr,
                           double *qi, int want_q)
{
    if (m <= 1u) return;
    for (uint32_t i = 1u; i < m; i++) e[i - 1u] = e[i];
    e[m - 1u] = 0.0;

    for (uint32_t l = 0u; l < m; l++) {
        uint32_t iter = 0u;
        for (;;) {
            uint32_t k = l;
            for (; k + 1u < m; k++) {
                double dd = fabs(d[k]) + fabs(d[k + 1u]);
                if (fabs(e[k]) <= 1e-15 * dd) break;
            }
            if (k == l || iter >= 64u) break;
            iter++;
            double g = (d[l + 1u] - d[l]) / (2.0 * e[l]);
            double r = safe_hypot_d(g, 1.0);
            g = d[k] - d[l] + e[l] / (g + safe_copysign_d(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            uint32_t i = k;
            int broken = 0;
            while (i > l) {
                i--;
                double f = s * e[i];
                double b = c * e[i];
                r = safe_hypot_d(f, g);
                e[i + 1u] = r;
                if (r == 0.0) {
                    d[i + 1u] -= p;
                    e[k] = 0.0;
                    broken = 1;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1u] - p;
                double rr = (d[i] - g) * s + 2.0 * c * b;
                p = s * rr;
                d[i + 1u] = g + p;
                g = c * rr - b;
                if (want_q) {
                    for (uint32_t row = 0u; row < m; row++) {
                        size_t o0 = (size_t)row * m + i;
                        size_t o1 = o0 + 1u;
                        double fr = qr[o1], fi = qi[o1];
                        double gr = qr[o0], gi = qi[o0];
                        qr[o1] = s * gr + c * fr;
                        qi[o1] = s * gi + c * fi;
                        qr[o0] = c * gr - s * fr;
                        qi[o0] = c * gi - s * fi;
                    }
                }
            }
            if (!broken) {
                d[l] -= p;
                e[l] = g;
                e[k] = 0.0;
            }
        }
    }
}

static void canonicalize_herm_eigs_d(uint32_t m, double *d, double *qr,
                                     double *qi, int want_q)
{
    // Sort eigenvalues ascending and permute Q columns.
    for (uint32_t i = 0u; i + 1u < m; i++) {
        uint32_t best = i;
        double bv = d[i];
        for (uint32_t j = i + 1u; j < m; j++) {
            if (d[j] < bv) {
                bv = d[j];
                best = j;
            }
        }
        if (best != i) {
            d[best] = d[i];
            d[i] = bv;
            if (want_q) {
                for (uint32_t row = 0u; row < m; row++) {
                    size_t oi = (size_t)row * m + i;
                    size_t ob = (size_t)row * m + best;
                    double tr = qr[oi]; qr[oi] = qr[ob]; qr[ob] = tr;
                    double ti = qi[oi]; qi[oi] = qi[ob]; qi[ob] = ti;
                }
            }
        }
    }
    if (!want_q) return;
    // Rotate each eigenvector so its largest-magnitude component is real > 0.
    for (uint32_t col = 0u; col < m; col++) {
        uint32_t pidx = 0u;
        double pmag2 = -1.0;
        for (uint32_t row = 0u; row < m; row++) {
            double vr = qr[(size_t)row * m + col];
            double vi = qi[(size_t)row * m + col];
            double m2 = vr * vr + vi * vi;
            if (m2 > pmag2) {
                pmag2 = m2;
                pidx = row;
            }
        }
        double pr = qr[(size_t)pidx * m + col];
        double pi = qi[(size_t)pidx * m + col];
        double pm = safe_hypot_d(pr, pi);
        if (pm > 0.0) {
            double cr = pr / pm;
            double ci = -pi / pm; // multiply by conj(p) / |p|
            for (uint32_t row = 0u; row < m; row++) {
                size_t o = (size_t)row * m + col;
                double vr = qr[o], vi = qi[o];
                qr[o] = vr * cr - vi * ci;
                qi[o] = vr * ci + vi * cr;
            }
            qi[(size_t)pidx * m + col] = 0.0;
        }
    }
}

// Hermitian M x M eigensolver (M <= 32). Input ar, ai (row-major Hermitian) is
// overwritten; eigenvalues written to d[0..M-1], eigenvectors written as
// columns of qr, qi (row-major Q[orb, band]).
static void herm_eig_d(uint32_t m, double *ar, double *ai, double *d,
                       double *qr, double *qi, int want_q)
{
    if (m == 1u) {
        d[0] = ar[0];
        if (want_q) {
            qr[0] = 1.0;
            qi[0] = 0.0;
        }
        return;
    }
    if (m == 2u) {
        double a = ar[0], b = ar[3];
        double cr = ar[2], ci = ai[2]; // lower-left H[1, 0] = conj(H[0, 1])
        double off = safe_hypot_d(cr, ci);
        double half_tr = 0.5 * (a + b);
        double half_df = 0.5 * (a - b);
        double rad = safe_hypot_d(half_df, off);
        d[0] = half_tr - rad;
        d[1] = half_tr + rad;
        if (want_q) {
            if (off == 0.0) {
                if (a <= b) {
                    qr[0] = 1.0; qi[0] = 0.0; qr[1] = 0.0; qi[1] = 0.0;
                    qr[2] = 0.0; qi[2] = 0.0; qr[3] = 1.0; qi[3] = 0.0;
                } else {
                    qr[0] = 0.0; qi[0] = 0.0; qr[1] = 1.0; qi[1] = 0.0;
                    qr[2] = 1.0; qi[2] = 0.0; qr[3] = 0.0; qi[3] = 0.0;
                }
            } else {
                // H = half_tr I + [half_df, conj(c); c, -half_df]
                // Eigenvalue d[0] = half_tr - rad: (half_df + rad) u0 + conj(c) u1 = 0
                // Choose branch without cancellation!
                double pr = cr / off, pi = ci / off; // normalized phase of H[1,0]
                double u0r, u0i, u1r, u1i;
                if (half_df >= 0.0) {
                    double t = half_df + rad;
                    double nrm = safe_hypot_d(off, t);
                    u0r = -off / nrm; u0i = 0.0;
                    u1r = (t / nrm) * pr; u1i = (t / nrm) * pi;
                } else {
                    double t = rad - half_df;
                    double nrm = safe_hypot_d(t, off);
                    u0r = t / nrm; u0i = 0.0;
                    u1r = -(off / nrm) * pr; u1i = -(off / nrm) * pi;
                }
                // Orthogonal eigenvector for d[1]: (-u1*, u0*)
                qr[0] = u0r; qi[0] = u0i;
                qr[2] = u1r; qi[2] = u1i;
                qr[1] = -u1r; qi[1] = u1i;
                qr[3] = u0r; qi[3] = -u0i;
                canonicalize_herm_eigs_d(2u, d, qr, qi, 1);
            }
        }
        return;
    }

    double vr[32][32], vi[32][32], betas[32];
    double sub_r[32], sub_i[32], e[32];
    memset(betas, 0, sizeof betas);
    memset(sub_r, 0, sizeof sub_r);
    memset(sub_i, 0, sizeof sub_i);
    memset(e, 0, sizeof e);

    for (uint32_t k = 0u; k + 2u < m; k++) {
        double mx = 0.0;
        for (uint32_t i = k + 1u; i < m; i++) {
            double xr = fabs(ar[(size_t)i * m + k]);
            double xi = fabs(ai[(size_t)i * m + k]);
            if (xr > mx) mx = xr;
            if (xi > mx) mx = xi;
        }
        if (mx == 0.0) {
            betas[k] = 0.0;
            sub_r[k + 1u] = 0.0;
            sub_i[k + 1u] = 0.0;
            continue;
        }
        double norm2 = 0.0;
        for (uint32_t i = k + 1u; i < m; i++) {
            double xr = ar[(size_t)i * m + k] / mx;
            double xi = ai[(size_t)i * m + k] / mx;
            vr[k][i] = xr;
            vi[k][i] = xi;
            norm2 += xr * xr + xi * xi;
        }
        double s = sqrt(norm2);
        double x0r = vr[k][k + 1u], x0i = vi[k][k + 1u];
        double a0 = safe_hypot_d(x0r, x0i);
        double phr = a0 > 0.0 ? x0r / a0 : 1.0;
        double phi = a0 > 0.0 ? x0i / a0 : 0.0;
        double ap = a0 + s;
        vr[k][k + 1u] = ap * phr;
        vi[k][k + 1u] = ap * phi;
        double beta = 1.0 / (s * ap);
        betas[k] = beta;
        sub_r[k + 1u] = -mx * s * phr;
        sub_i[k + 1u] = -mx * s * phi;

        double pr[32], pi[32], wr[32], wi[32];
        const double *vk_r = vr[k], *vk_i = vi[k];
        for (uint32_t i = k + 1u; i < m; i++) {
            const size_t row_off = (size_t)i * m;
            const double *ari = ar + row_off;
            const double *aii = ai + row_off;
            float64x2_t vsr = vdupq_n_f64(0.0);
            float64x2_t vsi = vdupq_n_f64(0.0);
            uint32_t j = k + 1u;
            for (; j + 2u <= m; j += 2u) {
                float64x2_t hr = vld1q_f64(ari + j);
                float64x2_t hi = vld1q_f64(aii + j);
                float64x2_t jr = vld1q_f64(vk_r + j);
                float64x2_t ji = vld1q_f64(vk_i + j);
                vsr = vfmsq_f64(vfmaq_f64(vsr, hr, jr), hi, ji);
                vsi = vfmaq_f64(vfmaq_f64(vsi, hr, ji), hi, jr);
            }
            double sr = vaddvq_f64(vsr), si = vaddvq_f64(vsi);
            for (; j < m; j++) {
                double hr = ari[j], hi = aii[j];
                double vjr = vk_r[j], vji = vk_i[j];
                sr += hr * vjr - hi * vji;
                si += hr * vji + hi * vjr;
            }
            pr[i] = beta * sr;
            pi[i] = beta * si;
        }
        double dot_re = 0.0;
        for (uint32_t i = k + 1u; i < m; i++) {
            dot_re += vk_r[i] * pr[i] + vk_i[i] * pi[i];
        }
        double gam = 0.5 * beta * dot_re;
        for (uint32_t i = k + 1u; i < m; i++) {
            wr[i] = pr[i] - gam * vk_r[i];
            wi[i] = pi[i] - gam * vk_i[i];
        }
        for (uint32_t i = k + 1u; i < m; i++) {
            double vir = vk_r[i], vii = vk_i[i];
            double wir = wr[i], wii = wi[i];
            size_t row_off = (size_t)i * m;
            double *ari = ar + row_off;
            double *aii = ai + row_off;
            float64x2_t v_vir = vdupq_n_f64(vir), v_vii = vdupq_n_f64(vii);
            float64x2_t v_wir = vdupq_n_f64(wir), v_wii = vdupq_n_f64(wii);
            uint32_t j = k + 1u;
            for (; j + 2u <= m; j += 2u) {
                float64x2_t jr = vld1q_f64(vk_r + j), ji = vld1q_f64(vk_i + j);
                float64x2_t qr0 = vld1q_f64(wr + j), qi0 = vld1q_f64(wi + j);
                float64x2_t dr = vfmaq_f64(vfmaq_f64(vmulq_f64(v_vir, qr0), v_vii, qi0),
                                           v_wir, jr);
                dr = vfmaq_f64(dr, v_wii, ji);
                float64x2_t di = vfmaq_f64(vfmsq_f64(vmulq_f64(v_vii, qr0), v_vir, qi0),
                                           v_wii, jr);
                di = vfmsq_f64(di, v_wir, ji);
                vst1q_f64(ari + j, vsubq_f64(vld1q_f64(ari + j), dr));
                vst1q_f64(aii + j, vsubq_f64(vld1q_f64(aii + j), di));
            }
            for (; j < m; j++) {
                double vjr = vk_r[j], vji = vk_i[j];
                double wjr = wr[j], wji = wi[j];
                double dr = (vir * wjr + vii * wji) + (wir * vjr + wii * vji);
                double di = (vii * wjr - vir * wji) + (wii * vjr - wir * vji);
                ari[j] -= dr;
                aii[j] -= di;
            }
            aii[i] = 0.0;
        }
    }
    if (m >= 2u) {
        sub_r[m - 1u] = ar[(size_t)(m - 1u) * m + (m - 2u)];
        sub_i[m - 1u] = ai[(size_t)(m - 1u) * m + (m - 2u)];
    }
    for (uint32_t i = 0u; i < m; i++) d[i] = ar[(size_t)i * m + i];

    double phase_r[32], phase_i[32];
    phase_r[0] = 1.0;
    phase_i[0] = 0.0;
    e[0] = 0.0;
    for (uint32_t k = 1u; k < m; k++) {
        double mag = safe_hypot_d(sub_r[k], sub_i[k]);
        e[k] = mag;
        if (mag > 0.0) {
            double ur = sub_r[k] / mag, ui = sub_i[k] / mag;
            double prev_r = phase_r[k - 1u], prev_i = phase_i[k - 1u];
            phase_r[k] = ur * prev_r - ui * prev_i;
            phase_i[k] = ur * prev_i + ui * prev_r;
        } else {
            phase_r[k] = phase_r[k - 1u];
            phase_i[k] = phase_i[k - 1u];
        }
    }

    if (want_q) {
        memset(qr, 0, (size_t)m * m * sizeof(double));
        memset(qi, 0, (size_t)m * m * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) {
            qr[(size_t)i * m + i] = phase_r[i];
            qi[(size_t)i * m + i] = phase_i[i];
        }
        for (int kk = (int)m - 3; kk >= 0; kk--) {
            uint32_t k = (uint32_t)kk;
            double beta = betas[k];
            if (beta == 0.0) continue;
            for (uint32_t j = k + 1u; j < m; j++) {
                double sr = 0.0, si = 0.0;
                for (uint32_t i = k + 1u; i < m; i++) {
                    double qir = qr[(size_t)i * m + j];
                    double qii = qi[(size_t)i * m + j];
                    double vir = vr[k][i], vii = vi[k][i];
                    // v_i* Q[i, j]
                    sr += vir * qir + vii * qii;
                    si += vir * qii - vii * qir;
                }
                double cr = beta * sr, ci = beta * si;
                for (uint32_t i = k + 1u; i < m; i++) {
                    double vir = vr[k][i], vii = vi[k][i];
                    size_t o = (size_t)i * m + j;
                    qr[o] -= (cr * vir - ci * vii);
                    qi[o] -= (cr * vii + ci * vir);
                }
            }
        }
    }

    tql2_complex_d(m, d, e, qr, qi, want_q);
    canonicalize_herm_eigs_d(m, d, qr, qi, want_q);
}

static void sym_eig_sort_qt_d(uint32_t m, double *qt, double *d)
{
    for (uint32_t i = 0u; i + 1u < m; i++) {
        uint32_t best = i;
        double bv = d[i];
        for (uint32_t j = i + 1u; j < m; j++) {
            if (d[j] < bv) {
                bv = d[j];
                best = j;
            }
        }
        if (best != i) {
            d[best] = d[i];
            d[i] = bv;
            double *qi = qt + (size_t)i * m;
            double *qb = qt + (size_t)best * m;
            for (uint32_t row = 0u; row < m; row++) {
                double t = qi[row]; qi[row] = qb[row]; qb[row] = t;
            }
        }
    }
    for (uint32_t col = 0u; col < m; col++) {
        double *qc = qt + (size_t)col * m;
        uint32_t pidx = 0u;
        double pmag = -1.0;
        for (uint32_t row = 0u; row < m; row++) {
            double v = fabs(qc[row]);
            if (v > pmag) { pmag = v; pidx = row; }
        }
        if (qc[pidx] < 0.0) {
            for (uint32_t row = 0u; row < m; row++) qc[row] = -qc[row];
        }
    }
}

// Real symmetric M x M eigensolver (M <= 64).
// Outputs transposed eigenvectors qt[eigenstate n * m + component row] using
// contiguous stride-1 ARM64 NEON FP64 vector loops in Q-accumulation & tql2.
static void sym_eig_qt_d(uint32_t m, double *a, double *qt, double *d,
                         int do_sort)
{
    if (m == 1u) {
        d[0] = a[0];
        qt[0] = 1.0;
        return;
    }
    double e[64];
    memset(e, 0, sizeof e);

    // Standard EISPACK tred2 tridiagonalization (row-major lower triangle)
    for (uint32_t ii = m - 1u; ii >= 1u; ii--) {
        uint32_t l = ii - 1u;
        double scale = 0.0;
        double *aii = a + (size_t)ii * m;
        if (l > 0u) {
            for (uint32_t k = 0u; k <= l; k++) scale += fabs(aii[k]);
            if (scale == 0.0) {
                e[ii] = aii[l];
                d[ii] = 0.0;
            } else {
                double h = 0.0;
                double inv_s = 1.0 / scale;
                for (uint32_t k = 0u; k <= l; k++) {
                    double v = aii[k] * inv_s;
                    aii[k] = v;
                    h += v * v;
                }
                double f = aii[l];
                double g = f >= 0.0 ? -sqrt(h) : sqrt(h);
                e[ii] = scale * g;
                h -= f * g;
                aii[l] = f - g;
                double inv_h = 1.0 / h;
                memset(e, 0, (size_t)(l + 1u) * sizeof(double));
                // Lower-triangle symmetric matvec e = A * u in 100% stride-1 NEON
                for (uint32_t j = 0u; j <= l; j++) {
                    double uj = aii[j];
                    a[(size_t)j * m + ii] = uj * inv_h;
                    const double *aj = a + (size_t)j * m;
                    float64x2_t vuj = vdupq_n_f64(uj);
                    float64x2_t vg0 = vdupq_n_f64(0.0);
                    float64x2_t vg1 = vdupq_n_f64(0.0);
                    uint32_t k = 0u;
                    for (; k + 4u <= j; k += 4u) {
                        float64x2_t a0 = vld1q_f64(aj + k);
                        float64x2_t a1 = vld1q_f64(aj + k + 2u);
                        vg0 = vfmaq_f64(vg0, a0, vld1q_f64(aii + k));
                        vg1 = vfmaq_f64(vg1, a1, vld1q_f64(aii + k + 2u));
                        vst1q_f64(e + k, vfmaq_f64(vld1q_f64(e + k), vuj, a0));
                        vst1q_f64(e + k + 2u, vfmaq_f64(vld1q_f64(e + k + 2u), vuj, a1));
                    }
                    for (; k + 2u <= j; k += 2u) {
                        float64x2_t a0 = vld1q_f64(aj + k);
                        vg0 = vfmaq_f64(vg0, a0, vld1q_f64(aii + k));
                        vst1q_f64(e + k, vfmaq_f64(vld1q_f64(e + k), vuj, a0));
                    }
                    double gg = vaddvq_f64(vaddq_f64(vg0, vg1));
                    for (; k < j; k++) {
                        double ak = aj[k];
                        gg += ak * aii[k];
                        e[k] += uj * ak;
                    }
                    e[j] += gg + aj[j] * uj;
                }
                double ff = 0.0;
                for (uint32_t j = 0u; j <= l; j++) {
                    e[j] *= inv_h;
                    ff += e[j] * aii[j];
                }
                double hh = ff / (h + h);
                for (uint32_t j = 0u; j <= l; j++) {
                    double fj = aii[j];
                    double gj = e[j] - hh * fj;
                    e[j] = gj;
                    double *aj = a + (size_t)j * m;
                    float64x2_t vfj = vdupq_n_f64(fj);
                    float64x2_t vgj = vdupq_n_f64(gj);
                    uint32_t k = 0u;
                    for (; k + 4u <= j + 1u; k += 4u) {
                        float64x2_t va0 = vld1q_f64(aj + k);
                        float64x2_t va1 = vld1q_f64(aj + k + 2u);
                        va0 = vfmsq_f64(vfmsq_f64(va0, vfj, vld1q_f64(e + k)), vgj, vld1q_f64(aii + k));
                        va1 = vfmsq_f64(vfmsq_f64(va1, vfj, vld1q_f64(e + k + 2u)), vgj, vld1q_f64(aii + k + 2u));
                        vst1q_f64(aj + k, va0);
                        vst1q_f64(aj + k + 2u, va1);
                    }
                    for (; k + 2u <= j + 1u; k += 2u) {
                        float64x2_t va = vld1q_f64(aj + k);
                        va = vfmsq_f64(va, vfj, vld1q_f64(e + k));
                        va = vfmsq_f64(va, vgj, vld1q_f64(aii + k));
                        vst1q_f64(aj + k, va);
                    }
                    for (; k <= j; k++) aj[k] -= fj * e[k] + gj * aii[k];
                }
                d[ii] = h;
            }
        } else {
            e[ii] = aii[l];
            d[ii] = 0.0;
        }
    }

    // Back-accumulate transposed Q directly: qt[col * m + row] = Q[row, col]
    double h_sav[64];
    for (uint32_t i = 0u; i < m; i++) h_sav[i] = d[i];
    for (uint32_t i = 0u; i < m; i++) d[i] = a[(size_t)i * m + i];
    memset(qt, 0, (size_t)m * m * sizeof(double));
    for (uint32_t i = 0u; i < m; i++) qt[(size_t)i * m + i] = 1.0;

    for (uint32_t i = 1u; i < m; i++) {
        if (h_sav[i] == 0.0) continue;
        const double *ui = a + (size_t)i * m;
        double u_div_h[64];
        for (uint32_t k = 0u; k < i; k++) u_div_h[k] = a[(size_t)k * m + i];
        for (uint32_t j = 0u; j < i; j++) {
            double *qj = qt + (size_t)j * m;
            uint32_t k = 0u;
            float64x2_t vg = vdupq_n_f64(0.0);
            for (; k + 2u <= i; k += 2u) {
                vg = vfmaq_f64(vg, vld1q_f64(ui + k), vld1q_f64(qj + k));
            }
            double g = vaddvq_f64(vg);
            for (; k < i; k++) g += ui[k] * qj[k];
            float64x2_t vgv = vdupq_n_f64(g);
            k = 0u;
            for (; k + 2u <= i; k += 2u) {
                float64x2_t vq = vld1q_f64(qj + k);
                vst1q_f64(qj + k, vfmsq_f64(vq, vgv, vld1q_f64(u_div_h + k)));
            }
            for (; k < i; k++) qj[k] -= g * u_div_h[k];
        }
    }

    // Real implicit QL (tql2) with contiguous stride-1 NEON Givens rotations on qt
    for (uint32_t i = 1u; i < m; i++) e[i - 1u] = e[i];
    e[m - 1u] = 0.0;
    for (uint32_t l = 0u; l < m; l++) {
        uint32_t iter = 0u;
        for (;;) {
            uint32_t k = l;
            for (; k + 1u < m; k++) {
                double dd = fabs(d[k]) + fabs(d[k + 1u]);
                if (fabs(e[k]) <= 1e-15 * dd) break;
            }
            if (k == l || iter >= 64u) break;
            iter++;
            double g = (d[l + 1u] - d[l]) / (2.0 * e[l]);
            double r = safe_hypot_d(g, 1.0);
            g = d[k] - d[l] + e[l] / (g + safe_copysign_d(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            uint32_t i = k;
            int broken = 0;
            while (i > l) {
                i--;
                double f = s * e[i];
                double b = c * e[i];
                r = safe_hypot_d(f, g);
                e[i + 1u] = r;
                if (r == 0.0) {
                    d[i + 1u] -= p;
                    e[k] = 0.0;
                    broken = 1;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1u] - p;
                double rr = (d[i] - g) * s + 2.0 * c * b;
                p = s * rr;
                d[i + 1u] = g + p;
                g = c * rr - b;
                double *q0 = qt + (size_t)i * m;
                double *q1 = qt + (size_t)(i + 1u) * m;
                float64x2_t vc = vdupq_n_f64(c);
                float64x2_t vs = vdupq_n_f64(s);
                uint32_t row = 0u;
                for (; row + 4u <= m; row += 4u) {
                    float64x2_t vg0 = vld1q_f64(q0 + row);
                    float64x2_t vf0 = vld1q_f64(q1 + row);
                    float64x2_t vg1 = vld1q_f64(q0 + row + 2u);
                    float64x2_t vf1 = vld1q_f64(q1 + row + 2u);
                    vst1q_f64(q1 + row, vfmaq_f64(vmulq_f64(vc, vf0), vs, vg0));
                    vst1q_f64(q0 + row, vfmsq_f64(vmulq_f64(vc, vg0), vs, vf0));
                    vst1q_f64(q1 + row + 2u, vfmaq_f64(vmulq_f64(vc, vf1), vs, vg1));
                    vst1q_f64(q0 + row + 2u, vfmsq_f64(vmulq_f64(vc, vg1), vs, vf1));
                }
                for (; row + 2u <= m; row += 2u) {
                    float64x2_t vg0 = vld1q_f64(q0 + row);
                    float64x2_t vf0 = vld1q_f64(q1 + row);
                    vst1q_f64(q1 + row, vfmaq_f64(vmulq_f64(vc, vf0), vs, vg0));
                    vst1q_f64(q0 + row, vfmsq_f64(vmulq_f64(vc, vg0), vs, vf0));
                }
                for (; row < m; row++) {
                    double g0 = q0[row], f0 = q1[row];
                    q1[row] = s * g0 + c * f0;
                    q0[row] = c * g0 - s * f0;
                }
            }
            if (!broken) {
                d[l] -= p;
                e[l] = g;
                e[k] = 0.0;
            }
        }
    }

    if (do_sort) sym_eig_sort_qt_d(m, qt, d);
}

// Complex W x W inversion via partial-pivoting LU (W <= 16).
// Returns 1 on success, 0 if singular/nonfinite.
static int cmat_inv_d(uint32_t w, const double *ar_in, const double *ai_in,
                      double *ir_out, double *ii_out)
{
    double ur[16 * 16], ui[16 * 16];
    uint32_t piv[16];
    memcpy(ur, ar_in, (size_t)w * w * sizeof(double));
    memcpy(ui, ai_in, (size_t)w * w * sizeof(double));
    for (uint32_t i = 0u; i < w; i++) piv[i] = i;

    for (uint32_t k = 0u; k < w; k++) {
        uint32_t best = k;
        double bmag = -1.0;
        for (uint32_t i = k; i < w; i++) {
            double m = safe_hypot_d(ur[(size_t)i * w + k], ui[(size_t)i * w + k]);
            if (!isfinite(m)) return 0;
            if (m > bmag) {
                bmag = m;
                best = i;
            }
        }
        if (!(bmag > 0.0)) return 0;
        if (best != k) {
            uint32_t tp = piv[k]; piv[k] = piv[best]; piv[best] = tp;
            for (uint32_t j = 0u; j < w; j++) {
                size_t ok = (size_t)k * w + j;
                size_t ob = (size_t)best * w + j;
                double tr = ur[ok]; ur[ok] = ur[ob]; ur[ob] = tr;
                double ti = ui[ok]; ui[ok] = ui[ob]; ui[ob] = ti;
            }
        }
        double dr = ur[(size_t)k * w + k];
        double di = ui[(size_t)k * w + k];
        double dmx = fabs(dr) > fabs(di) ? fabs(dr) : fabs(di);
        double sdr = dr / dmx, sdi = di / dmx;
        double dden = sdr * sdr + sdi * sdi;
        if (!isfinite(dden) || !(dden > 0.0)) return 0;
        const double *uk_r = ur + (size_t)k * w;
        const double *uk_i = ui + (size_t)k * w;
        for (uint32_t i = k + 1u; i < w; i++) {
            double *ui_r = ur + (size_t)i * w;
            double *ui_i = ui + (size_t)i * w;
            double nr = ui_r[k] / dmx;
            double ni = ui_i[k] / dmx;
            double lr = (nr * sdr + ni * sdi) / dden;
            double li = (ni * sdr - nr * sdi) / dden;
            ui_r[k] = lr;
            ui_i[k] = li;
            float64x2_t vlr = vdupq_n_f64(lr), vli = vdupq_n_f64(li);
            uint32_t j = k + 1u;
            for (; j + 2u <= w; j += 2u) {
                float64x2_t kr = vld1q_f64(uk_r + j), ki = vld1q_f64(uk_i + j);
                float64x2_t rr = vld1q_f64(ui_r + j), ri = vld1q_f64(ui_i + j);
                rr = vfmaq_f64(vfmsq_f64(rr, vlr, kr), vli, ki);
                ri = vfmsq_f64(vfmsq_f64(ri, vlr, ki), vli, kr);
                vst1q_f64(ui_r + j, rr);
                vst1q_f64(ui_i + j, ri);
            }
            for (; j < w; j++) {
                double ukr = uk_r[j], uki = uk_i[j];
                ui_r[j] -= (lr * ukr - li * uki);
                ui_i[j] -= (lr * uki + li * ukr);
            }
        }
    }

    // Solve L * U * X = P * I row-by-row across all w columns simultaneously in NEON FP64
    memset(ir_out, 0, (size_t)w * w * sizeof(double));
    memset(ii_out, 0, (size_t)w * w * sizeof(double));
    for (uint32_t i = 0u; i < w; i++) ir_out[(size_t)i * w + piv[i]] = 1.0;

    for (uint32_t i = 1u; i < w; i++) {
        double *xr = ir_out + (size_t)i * w;
        double *xi = ii_out + (size_t)i * w;
        const double *li_r = ur + (size_t)i * w;
        const double *li_i = ui + (size_t)i * w;
        for (uint32_t j = 0u; j < i; j++) {
            double lr = li_r[j], li = li_i[j];
            if (lr == 0.0 && li == 0.0) continue;
            const double *yr = ir_out + (size_t)j * w;
            const double *yi = ii_out + (size_t)j * w;
            float64x2_t vlr = vdupq_n_f64(lr), vli = vdupq_n_f64(li);
            uint32_t c = 0u;
            for (; c + 2u <= w; c += 2u) {
                float64x2_t br = vld1q_f64(yr + c), bi = vld1q_f64(yi + c);
                float64x2_t ar0 = vld1q_f64(xr + c), ai0 = vld1q_f64(xi + c);
                ar0 = vfmaq_f64(vfmsq_f64(ar0, vlr, br), vli, bi);
                ai0 = vfmsq_f64(vfmsq_f64(ai0, vlr, bi), vli, br);
                vst1q_f64(xr + c, ar0);
                vst1q_f64(xi + c, ai0);
            }
            for (; c < w; c++) {
                double br = yr[c], bi = yi[c];
                xr[c] -= (lr * br - li * bi);
                xi[c] -= (lr * bi + li * br);
            }
        }
    }

    for (int ii = (int)w - 1; ii >= 0; ii--) {
        uint32_t i = (uint32_t)ii;
        double *xr = ir_out + (size_t)i * w;
        double *xi = ii_out + (size_t)i * w;
        const double *ui_r = ur + (size_t)i * w;
        const double *ui_i = ui + (size_t)i * w;
        for (uint32_t j = i + 1u; j < w; j++) {
            double ujr = ui_r[j], uji = ui_i[j];
            const double *yr = ir_out + (size_t)j * w;
            const double *yi = ii_out + (size_t)j * w;
            float64x2_t vur = vdupq_n_f64(ujr), vui = vdupq_n_f64(uji);
            uint32_t c = 0u;
            for (; c + 2u <= w; c += 2u) {
                float64x2_t br = vld1q_f64(yr + c), bi = vld1q_f64(yi + c);
                float64x2_t ar0 = vld1q_f64(xr + c), ai0 = vld1q_f64(xi + c);
                ar0 = vfmaq_f64(vfmsq_f64(ar0, vur, br), vui, bi);
                ai0 = vfmsq_f64(vfmsq_f64(ai0, vur, bi), vui, br);
                vst1q_f64(xr + c, ar0);
                vst1q_f64(xi + c, ai0);
            }
            for (; c < w; c++) {
                double br = yr[c], bi = yi[c];
                xr[c] -= (ujr * br - uji * bi);
                xi[c] -= (ujr * bi + uji * br);
            }
        }
        double dr = ui_r[i], di = ui_i[i];
        double dmx = fabs(dr) > fabs(di) ? fabs(dr) : fabs(di);
        if (!isfinite(dmx) || !(dmx > 0.0)) return 0;
        double sdr = dr / dmx, sdi = di / dmx;
        double dden = sdr * sdr + sdi * sdi;
        double inv_r = (sdr / dden) / dmx;
        double inv_i = (-sdi / dden) / dmx;
        if (!isfinite(inv_r) || !isfinite(inv_i)) return 0;
        float64x2_t vir = vdupq_n_f64(inv_r), vii = vdupq_n_f64(inv_i);
        uint32_t c = 0u;
        for (; c + 2u <= w; c += 2u) {
            float64x2_t sr = vld1q_f64(xr + c), si = vld1q_f64(xi + c);
            float64x2_t nr = vfmsq_f64(vmulq_f64(sr, vir), si, vii);
            float64x2_t ni = vfmaq_f64(vmulq_f64(sr, vii), si, vir);
            vst1q_f64(xr + c, nr);
            vst1q_f64(xi + c, ni);
        }
        for (; c < w; c++) {
            double sr = xr[c], si = xi[c];
            xr[c] = sr * inv_r - si * inv_i;
            xi[c] = sr * inv_i + si * inv_r;
        }
        for (uint32_t c2 = 0u; c2 < w; c2++) {
            if (!isfinite(xr[c2]) || !isfinite(xi[c2])) return 0;
        }
    }
    return 1;
}

static inline void cmat_mul_d(uint32_t w, const double *ar, const double *ai,
                              const double *br, const double *bi, double *cr,
                              double *ci)
{
    for (uint32_t i = 0u; i < w; i++) {
        double *cri = cr + (size_t)i * w;
        double *cii = ci + (size_t)i * w;
        const double *ari = ar + (size_t)i * w;
        const double *aii = ai + (size_t)i * w;
        memset(cri, 0, (size_t)w * sizeof(double));
        memset(cii, 0, (size_t)w * sizeof(double));
        for (uint32_t k = 0u; k < w; k++) {
            double a_r = ari[k], a_i = aii[k];
            if (a_r == 0.0 && a_i == 0.0) continue;
            const double *brk = br + (size_t)k * w;
            const double *bik = bi + (size_t)k * w;
            float64x2_t var = vdupq_n_f64(a_r), vai = vdupq_n_f64(a_i);
            uint32_t j = 0u;
            for (; j + 2u <= w; j += 2u) {
                float64x2_t b_r = vld1q_f64(brk + j), b_i = vld1q_f64(bik + j);
                float64x2_t sr = vld1q_f64(cri + j), si = vld1q_f64(cii + j);
                sr = vfmsq_f64(vfmaq_f64(sr, var, b_r), vai, b_i);
                si = vfmaq_f64(vfmaq_f64(si, var, b_i), vai, b_r);
                vst1q_f64(cri + j, sr);
                vst1q_f64(cii + j, si);
            }
            for (; j < w; j++) {
                cri[j] += a_r * brk[j] - a_i * bik[j];
                cii[j] += a_r * bik[j] + a_i * brk[j];
            }
        }
    }
}

static inline void cmat_mul_dag_b_d(uint32_t w, const double *ar,
                                    const double *ai, const double *br,
                                    const double *bi, double *cr, double *ci)
{
    for (uint32_t i = 0u; i < w; i++) {
        const double *ari = ar + (size_t)i * w;
        const double *aii = ai + (size_t)i * w;
        double *cri = cr + (size_t)i * w;
        double *cii = ci + (size_t)i * w;
        for (uint32_t j = 0u; j < w; j++) {
            const double *brj = br + (size_t)j * w;
            const double *bij = bi + (size_t)j * w;
            float64x2_t vsr = vdupq_n_f64(0.0), vsi = vdupq_n_f64(0.0);
            uint32_t k = 0u;
            for (; k + 2u <= w; k += 2u) {
                float64x2_t a_r = vld1q_f64(ari + k), a_i = vld1q_f64(aii + k);
                float64x2_t b_r = vld1q_f64(brj + k), b_i = vld1q_f64(bij + k);
                // a * conj(b) = (ar*br + ai*bi) + i*(ai*br - ar*bi)
                vsr = vfmaq_f64(vfmaq_f64(vsr, a_r, b_r), a_i, b_i);
                vsi = vfmsq_f64(vfmaq_f64(vsi, a_i, b_r), a_r, b_i);
            }
            double sr = vaddvq_f64(vsr), si = vaddvq_f64(vsi);
            for (; k < w; k++) {
                double a_r = ari[k], a_i = aii[k];
                double b_r = brj[k], b_i = bij[k];
                sr += a_r * b_r + a_i * b_i;
                si += a_i * b_r - a_r * b_i;
            }
            cri[j] = sr;
            cii[j] = si;
        }
    }
}

static inline void cmat_mul_dag_a_d(uint32_t w, const double *ar,
                                    const double *ai, const double *br,
                                    const double *bi, double *cr, double *ci)
{
    for (uint32_t i = 0u; i < w; i++) {
        double *cri = cr + (size_t)i * w;
        double *cii = ci + (size_t)i * w;
        memset(cri, 0, (size_t)w * sizeof(double));
        memset(cii, 0, (size_t)w * sizeof(double));
        for (uint32_t k = 0u; k < w; k++) {
            double a_r = ar[(size_t)k * w + i];
            double a_i = -ai[(size_t)k * w + i];
            if (a_r == 0.0 && a_i == 0.0) continue;
            const double *brk = br + (size_t)k * w;
            const double *bik = bi + (size_t)k * w;
            float64x2_t var = vdupq_n_f64(a_r), vai = vdupq_n_f64(a_i);
            uint32_t j = 0u;
            for (; j + 2u <= w; j += 2u) {
                float64x2_t b_r = vld1q_f64(brk + j), b_i = vld1q_f64(bik + j);
                float64x2_t sr = vld1q_f64(cri + j), si = vld1q_f64(cii + j);
                sr = vfmsq_f64(vfmaq_f64(sr, var, b_r), vai, b_i);
                si = vfmaq_f64(vfmaq_f64(si, var, b_i), vai, b_r);
                vst1q_f64(cri + j, sr);
                vst1q_f64(cii + j, si);
            }
            for (; j < w; j++) {
                cri[j] += a_r * brk[j] - a_i * bik[j];
                cii[j] += a_r * bik[j] + a_i * brk[j];
            }
        }
    }
}

// Complex N x N determinant (N <= 8) via partial-pivoting LU.
static void cdet_d(uint32_t n, const double *mr, const double *mi,
                   double *det_r, double *det_i)
{
    if (n == 1u) {
        *det_r = mr[0];
        *det_i = mi[0];
        return;
    }
    if (n == 2u) {
        double p0r = mr[0] * mr[3] - mi[0] * mi[3];
        double p0i = mr[0] * mi[3] + mi[0] * mr[3];
        double p1r = mr[1] * mr[2] - mi[1] * mi[2];
        double p1i = mr[1] * mi[2] + mi[1] * mr[2];
        *det_r = p0r - p1r;
        *det_i = p0i - p1i;
        return;
    }
    double ur[64], ui[64];
    memcpy(ur, mr, (size_t)n * n * sizeof(double));
    memcpy(ui, mi, (size_t)n * n * sizeof(double));
    double dr = 1.0, di = 0.0;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t best = k;
        double bmag = -1.0;
        for (uint32_t i = k; i < n; i++) {
            double mag = safe_hypot_d(ur[(size_t)i * n + k], ui[(size_t)i * n + k]);
            if (mag > bmag) {
                bmag = mag;
                best = i;
            }
        }
        if (!(bmag > 0.0)) {
            *det_r = 0.0;
            *det_i = 0.0;
            return;
        }
        if (best != k) {
            dr = -dr;
            di = -di;
            for (uint32_t j = k; j < n; j++) {
                size_t ok = (size_t)k * n + j;
                size_t ob = (size_t)best * n + j;
                double tr = ur[ok]; ur[ok] = ur[ob]; ur[ob] = tr;
                double ti = ui[ok]; ui[ok] = ui[ob]; ui[ob] = ti;
            }
        }
        double pr = ur[(size_t)k * n + k];
        double pi = ui[(size_t)k * n + k];
        double ndr = dr * pr - di * pi;
        double ndi = dr * pi + di * pr;
        dr = ndr;
        di = ndi;
        double pmx = fabs(pr) > fabs(pi) ? fabs(pr) : fabs(pi);
        double spr = pr / pmx, spi = pi / pmx;
        double pden = spr * spr + spi * spi;
        for (uint32_t i = k + 1u; i < n; i++) {
            double nr = ur[(size_t)i * n + k] / pmx;
            double ni = ui[(size_t)i * n + k] / pmx;
            double lr = (nr * spr + ni * spi) / pden;
            double li = (ni * spr - nr * spi) / pden;
            for (uint32_t j = k + 1u; j < n; j++) {
                double ukr = ur[(size_t)k * n + j];
                double uki = ui[(size_t)k * n + j];
                ur[(size_t)i * n + j] -= (lr * ukr - li * uki);
                ui[(size_t)i * n + j] -= (lr * uki + li * ukr);
            }
        }
    }
    *det_r = dr;
    *det_i = di;
}

// ---------------------------------------------------------------------------
// Pillar 1: Batched Tight-Binding Bloch Bands & Hellmann-Feynman Velocities
// ---------------------------------------------------------------------------

typedef struct cm_bands_part {
    uint32_t st;
    uint32_t below_ef;
    double tot;
    double aux;
    double sc;
    double ss;
    double pk;
} cm_bands_part;

typedef struct cm_bands_job {
    const float *kpts;
    const float *rvecs;
    const float *h_r;
    float *evals;
    float *vel;
    float *evecs;
    const bm_condmat_bands_params *p;
    uint32_t k0;
    uint32_t k1;
    int want_stats;
    cm_bands_part parts[BM_SME_MAX_THREADS];
} cm_bands_job;

static void bands_worker(void *raw, uint32_t pid, uint32_t nparts)
{
    cm_bands_job *job = (cm_bands_job *)raw;
    const bm_condmat_bands_params *p = job->p;
    const uint32_t m = p->n_orb;
    const uint32_t nr = p->n_rvecs;
    const uint32_t total = job->k1 - job->k0;
    const uint32_t b0 = job->k0 + (uint32_t)(((uint64_t)total * pid) / nparts);
    const uint32_t b1 =
        job->k0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / nparts);

    cm_bands_part st = {0u, 0u, 0.0, 0.0, 0.0, 0.0, 0.0};
    const int want_q = (job->vel != NULL || job->evecs != NULL);
    const double ef = (double)p->fermi_energy;
    const size_t mm = (size_t)m * m;

    double ar[32 * 32], ai[32 * 32], qr[32 * 32], qi[32 * 32];
    double d[32];
    double cos_t[128], sin_t[128];

    for (uint32_t k = b0; k < b1; k++) {
        float kx = job->kpts[(size_t)k * 3u + 0u];
        float ky = job->kpts[(size_t)k * 3u + 1u];
        float kz = job->kpts[(size_t)k * 3u + 2u];
        if (!isfinite(kx) || !isfinite(ky) || !isfinite(kz)) {
            st.st |= CM_ST_NONFINITE;
            continue;
        }
        double dkx = (double)kx, dky = (double)ky, dkz = (double)kz;
        for (uint32_t r = 0u; r < nr; r++) {
            double rx = (double)job->rvecs[(size_t)r * 3u + 0u];
            double ry = (double)job->rvecs[(size_t)r * 3u + 1u];
            double rz = (double)job->rvecs[(size_t)r * 3u + 2u];
            double ang = dkx * rx + dky * ry + dkz * rz;
            cos_t[r] = cos(ang);
            sin_t[r] = sin(ang);
        }
        memset(ar, 0, mm * sizeof(double));
        memset(ai, 0, mm * sizeof(double));
        for (uint32_t r = 0u; r < nr; r++) {
            double ct = cos_t[r], sn = sin_t[r];
            const float *hr = job->h_r + (size_t)r * mm * 2u;
            for (size_t idx = 0u; idx < mm; idx++) {
                double re = (double)hr[2u * idx + 0u];
                double im = (double)hr[2u * idx + 1u];
                ar[idx] += ct * re - sn * im;
                ai[idx] += ct * im + sn * re;
            }
        }
        // Symmetrize H = 0.5 * (A + A^dag)
        for (uint32_t i = 0u; i < m; i++) {
            ai[(size_t)i * m + i] = 0.0;
            for (uint32_t j = i + 1u; j < m; j++) {
                size_t ij = (size_t)i * m + j;
                size_t ji = (size_t)j * m + i;
                double mr = 0.5 * (ar[ij] + ar[ji]);
                double mi = 0.5 * (ai[ij] - ai[ji]);
                ar[ij] = mr; ai[ij] = mi;
                ar[ji] = mr; ai[ji] = -mi;
            }
        }
        herm_eig_d(m, ar, ai, d, qr, qi, want_q);

        float *eo = job->evals + (size_t)k * m;
        for (uint32_t n = 0u; n < m; n++) {
            float ev = (float)d[n];
            if (!isfinite(ev)) st.st |= CM_ST_NONFINITE;
            eo[n] = ev;
            if (job->want_stats) {
                st.tot += (double)ev;
                if ((double)ev <= ef) st.below_ef++;
                double av = fabs((double)ev);
                if (av > st.pk) st.pk = av;
                ssq_add_d(&st.sc, &st.ss, (double)ev);
            }
        }
        if (job->evecs != NULL) {
            float *uo = job->evecs + (size_t)k * mm * 2u;
            // Band-major [k, band n, orb p, {re, im}]
            for (uint32_t n = 0u; n < m; n++) {
                float *un = uo + (size_t)n * m * 2u;
                for (uint32_t orb = 0u; orb < m; orb++) {
                    un[2u * orb + 0u] = (float)qr[(size_t)orb * m + n];
                    un[2u * orb + 1u] = (float)qi[(size_t)orb * m + n];
                }
            }
        }
        if (job->vel != NULL) {
            float *vo = job->vel + (size_t)k * m * 3u;
            for (uint32_t dir = 0u; dir < 3u; dir++) {
                memset(ar, 0, mm * sizeof(double));
                memset(ai, 0, mm * sizeof(double));
                for (uint32_t r = 0u; r < nr; r++) {
                    double ra = (double)job->rvecs[(size_t)r * 3u + dir];
                    if (ra == 0.0) continue;
                    // i * R_alpha * e^{i k.R} = (-R_alpha sin, +R_alpha cos)
                    double cr = -ra * sin_t[r];
                    double ci = ra * cos_t[r];
                    const float *hr = job->h_r + (size_t)r * mm * 2u;
                    for (size_t idx = 0u; idx < mm; idx++) {
                        double re = (double)hr[2u * idx + 0u];
                        double im = (double)hr[2u * idx + 1u];
                        ar[idx] += cr * re - ci * im;
                        ai[idx] += cr * im + ci * re;
                    }
                }
                for (uint32_t i = 0u; i < m; i++) {
                    ai[(size_t)i * m + i] = 0.0;
                    for (uint32_t j = i + 1u; j < m; j++) {
                        size_t ij = (size_t)i * m + j;
                        size_t ji = (size_t)j * m + i;
                        double mr = 0.5 * (ar[ij] + ar[ji]);
                        double mi = 0.5 * (ai[ij] - ai[ji]);
                        ar[ij] = mr; ai[ij] = mi;
                        ar[ji] = mr; ai[ji] = -mi;
                    }
                }
                for (uint32_t n = 0u; n < m; n++) {
                    double sum = 0.0;
                    for (uint32_t p0 = 0u; p0 < m; p0++) {
                        double upr = qr[(size_t)p0 * m + n];
                        double upi = qi[(size_t)p0 * m + n];
                        double tr = 0.0, ti = 0.0;
                        const size_t ro = (size_t)p0 * m;
                        for (uint32_t q0 = 0u; q0 < m; q0++) {
                            double uqr = qr[(size_t)q0 * m + n];
                            double uqi = qi[(size_t)q0 * m + n];
                            double dr = ar[ro + q0], di = ai[ro + q0];
                            tr += dr * uqr - di * uqi;
                            ti += dr * uqi + di * uqr;
                        }
                        sum += upr * tr + upi * ti;
                    }
                    float vf = (float)sum;
                    if (!isfinite(vf)) st.st |= CM_ST_NONFINITE;
                    vo[(size_t)n * 3u + dir] = vf;
                    if (job->want_stats && dir == 0u) st.aux += fabs((double)vf);
                }
            }
        }
    }
    job->parts[pid] = st;
}

BM_CONDMAT_HIDDEN bm_status bm_condmat_cpu_bands_range(
    const float *kpts_in, const float *rvecs_in, const float *h_r_in,
    float *evals_out, float *vel_out, float *evecs_out,
    const bm_condmat_bands_params *params, uint32_t k0, uint32_t k1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *below_ef_out)
{
    if (k0 >= k1) return BM_OK;
    const size_t nr = params->n_rvecs;
    const size_t mm = (size_t)params->n_orb * params->n_orb;
    if (!scan_finite_f32(rvecs_in, nr * 3u) ||
        !scan_finite_f32(h_r_in, nr * mm * 2u)) {
        return BM_ERR_NONFINITE;
    }

    cm_bands_job job;
    memset(&job, 0, sizeof job);
    job.kpts = kpts_in;
    job.rvecs = rvecs_in;
    job.h_r = h_r_in;
    job.evals = evals_out;
    job.vel = vel_out;
    job.evecs = evecs_out;
    job.p = params;
    job.k0 = k0;
    job.k1 = k1;
    job.want_stats = (tot_out != NULL) ? 1 : 0;

    uint32_t nparts = resolve_threads(params->threads, k1 - k0, 16u);
    cm_pool_run(bands_worker, &job, nparts);

    uint32_t fl = 0u, bef = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t i = 0u; i < nparts; i++) {
        fl |= job.parts[i].st;
        bef += job.parts[i].below_ef;
        tot += job.parts[i].tot;
        aux += job.parts[i].aux;
        if (job.parts[i].pk > pk) pk = job.parts[i].pk;
        ssq_merge_d(&sc, &ss, job.parts[i].sc, job.parts[i].ss);
    }
    bm_status res = flags_to_status(fl);
    if (res != BM_OK) return res;
    if (tot_out != NULL) *tot_out = tot;
    if (aux_out != NULL) *aux_out = aux;
    if (sc_out != NULL) *sc_out = sc;
    if (ss_out != NULL) *ss_out = ss;
    if (pk_out != NULL) *pk_out = pk;
    if (below_ef_out != NULL) *below_ef_out = bef;
    return BM_OK;
}

bm_status bm_cpu_condmat_bands_f32(
    const float *kpts_in, const float *rvecs_in, const float *h_r_in,
    float *evals_out, float *vel_out, float *evecs_out,
    const bm_condmat_bands_params *params, bm_condmat_info *info)
{
    bm_status st = bm_condmat_bands_params_check(params);
    if (st != BM_OK) return st;
    if (kpts_in == NULL || rvecs_in == NULL || h_r_in == NULL ||
        evals_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nk = params->n_kpts;
    const size_t m = params->n_orb;
    const size_t nr = params->n_rvecs;
    const cm_ptr_range ins[3] = {
        {kpts_in, nk * 3u * sizeof(float)},
        {rvecs_in, nr * 3u * sizeof(float)},
        {h_r_in, nr * m * m * 2u * sizeof(float)},
    };
    const cm_ptr_range outs[3] = {
        {evals_out, nk * m * sizeof(float)},
        {vel_out, vel_out != NULL ? nk * m * 3u * sizeof(float) : 0u},
        {evecs_out, evecs_out != NULL ? nk * m * m * 2u * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t bef = 0u;
    st = bm_condmat_cpu_bands_range(
        kpts_in, rvecs_in, h_r_in, evals_out, vel_out, evecs_out, params, 0u,
        params->n_kpts, info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL, info != NULL ? &bef : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_kpts;
        info->iterations = params->n_rvecs;
        info->counts[0] = bef;
        info->total_value = tot / (double)(nk * m);
        info->aux_value = vel_out != NULL ? (aux / (double)(nk * m)) : 0.0;
        info->output_rms =
            sc > 0.0 ? sc * sqrt(ss / (double)(nk * m)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched Fukui-Hatsugai-Suzuki Berry Curvature & Chern Number
// ---------------------------------------------------------------------------

typedef struct cm_chern_part {
    uint32_t st;
    uint32_t nontrivial;
    double tot;
    double aux;
    double sc;
    double ss;
    double pk;
} cm_chern_part;

typedef struct cm_chern_job {
    const float *rvecs;
    const float *h_r;
    const float *gauge;
    float *chern;
    float *berry;
    float *wilson;
    const bm_condmat_chern_params *p;
    uint32_t s0;
    uint32_t s1;
    int want_stats;
    cm_chern_part parts[BM_SME_MAX_THREADS];
} cm_chern_job;

static inline void link_norm_d(uint32_t n_orb, uint32_t n_occ,
                               const double *ur_a, const double *ui_a,
                               const double *ur_b, const double *ui_b,
                               double *u_re, double *u_im)
{
    double mr[64], mi[64];
    for (uint32_t a = 0u; a < n_occ; a++) {
        for (uint32_t b = 0u; b < n_occ; b++) {
            double sr = 0.0, si = 0.0;
            for (uint32_t orb = 0u; orb < n_orb; orb++) {
                double ar = ur_a[(size_t)a * n_orb + orb];
                double ai = ui_a[(size_t)a * n_orb + orb];
                double br = ur_b[(size_t)b * n_orb + orb];
                double bi = ui_b[(size_t)b * n_orb + orb];
                // <u_a | u_b> = conj(u_a) * u_b
                sr += ar * br + ai * bi;
                si += ar * bi - ai * br;
            }
            mr[(size_t)a * n_occ + b] = sr;
            mi[(size_t)a * n_occ + b] = si;
        }
    }
    double dr = 0.0, di = 0.0;
    cdet_d(n_occ, mr, mi, &dr, &di);
    double mag = safe_hypot_d(dr, di);
    if (mag >= (double)FLT_MIN) {
        *u_re = dr / mag;
        *u_im = di / mag;
    } else {
        *u_re = 1.0;
        *u_im = 0.0;
    }
}

static void chern_worker(void *raw, uint32_t pid, uint32_t nparts)
{
    cm_chern_job *job = (cm_chern_job *)raw;
    const bm_condmat_chern_params *p = job->p;
    const uint32_t nx = p->nx, ny = p->ny;
    const uint32_t m = p->n_orb, nr = p->n_rvecs;
    const uint32_t bstart = p->band_start, nocc = p->n_occ;
    const size_t mm = (size_t)m * m;
    const size_t occ_stride = (size_t)nocc * m;
    const size_t grid_n = (size_t)nx * ny;

    const uint32_t total = job->s1 - job->s0;
    const uint32_t a0 = job->s0 + (uint32_t)(((uint64_t)total * pid) / nparts);
    const uint32_t a1 =
        job->s0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / nparts);

    cm_chern_part st = {0u, 0u, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (a0 >= a1) {
        job->parts[pid] = st;
        return;
    }

    int slot_u = -1, slot_l = -1, slot_t = -1;
    size_t u_bytes = grid_n * occ_stride * 2u * sizeof(double);
    size_t l_bytes = grid_n * 4u * sizeof(double);
    size_t t_bytes = 2u * (size_t)nr * ((size_t)nx + (size_t)ny) * sizeof(double);
    double *u_buf = (double *)cm_scratch_alloc(u_bytes, &slot_u);
    double *l_buf = (double *)cm_scratch_alloc(l_bytes, &slot_l);
    double *t_buf = (double *)cm_scratch_alloc(t_bytes, &slot_t);
    if (u_buf == NULL || l_buf == NULL || t_buf == NULL) {
        cm_scratch_free(u_buf, slot_u);
        cm_scratch_free(l_buf, slot_l);
        cm_scratch_free(t_buf, slot_t);
        st.st |= CM_ST_MEMORY;
        job->parts[pid] = st;
        return;
    }
    double *ur_grid = u_buf;
    double *ui_grid = u_buf + grid_n * occ_stride;
    double *ux_r = l_buf;
    double *ux_i = l_buf + grid_n;
    double *uy_r = l_buf + 2u * grid_n;
    double *uy_i = l_buf + 3u * grid_n;
    double *cos_x = t_buf;
    double *sin_x = cos_x + (size_t)nr * nx;
    double *cos_y = sin_x + (size_t)nr * nx;
    double *sin_y = cos_y + (size_t)nr * ny;

    double ar[16 * 16], ai[16 * 16], qr[16 * 16], qi[16 * 16], d[16];
    for (uint32_t r = 0u; r < nr; r++) {
        double rx = (double)job->rvecs[(size_t)r * 2u + 0u];
        double ry = (double)job->rvecs[(size_t)r * 2u + 1u];
        for (uint32_t i = 0u; i < nx; i++) {
            double ang = (CM_TWO_PI * (double)i / (double)nx) * rx;
            cos_x[(size_t)r * nx + i] = cos(ang);
            sin_x[(size_t)r * nx + i] = sin(ang);
        }
        for (uint32_t j = 0u; j < ny; j++) {
            double ang = (CM_TWO_PI * (double)j / (double)ny) * ry;
            cos_y[(size_t)r * ny + j] = cos(ang);
            sin_y[(size_t)r * ny + j] = sin(ang);
        }
    }

    for (uint32_t s = a0; s < a1; s++) {
        const float *hs = job->h_r + (size_t)s * nr * mm * 2u;
        if (!scan_finite_f32(hs, (size_t)nr * mm * 2u)) {
            st.st |= CM_ST_NONFINITE;
            continue;
        }
        const float *gs =
            job->gauge != NULL ? (job->gauge + (size_t)s * grid_n * nocc) : NULL;
        if (gs != NULL && !scan_finite_f32(gs, grid_n * nocc)) {
            st.st |= CM_ST_NONFINITE;
            continue;
        }

        // Diagonalize H_s(kx_i, ky_j) across the BZ torus
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                memset(ar, 0, mm * sizeof(double));
                memset(ai, 0, mm * sizeof(double));
                for (uint32_t r = 0u; r < nr; r++) {
                    double cx = cos_x[(size_t)r * nx + i];
                    double sx = sin_x[(size_t)r * nx + i];
                    double cy = cos_y[(size_t)r * ny + j];
                    double sy = sin_y[(size_t)r * ny + j];
                    double ct = cx * cy - sx * sy;
                    double sn = sx * cy + cx * sy;
                    const float *hr = hs + (size_t)r * mm * 2u;
                    for (size_t idx = 0u; idx < mm; idx++) {
                        double re = (double)hr[2u * idx + 0u];
                        double im = (double)hr[2u * idx + 1u];
                        ar[idx] += ct * re - sn * im;
                        ai[idx] += ct * im + sn * re;
                    }
                }
                for (uint32_t r0 = 0u; r0 < m; r0++) {
                    ai[(size_t)r0 * m + r0] = 0.0;
                    for (uint32_t c0 = r0 + 1u; c0 < m; c0++) {
                        size_t ij = (size_t)r0 * m + c0;
                        size_t ji = (size_t)c0 * m + r0;
                        double mr = 0.5 * (ar[ij] + ar[ji]);
                        double mi = 0.5 * (ai[ij] - ai[ji]);
                        ar[ij] = mr; ai[ij] = mi;
                        ar[ji] = mr; ai[ji] = -mi;
                    }
                }
                herm_eig_d(m, ar, ai, d, qr, qi, 1);

                size_t gidx = (size_t)j * nx + i;
                double *dst_r = ur_grid + gidx * occ_stride;
                double *dst_i = ui_grid + gidx * occ_stride;
                for (uint32_t a = 0u; a < nocc; a++) {
                    uint32_t band = bstart + a;
                    double gr = 1.0, gi = 0.0;
                    if (gs != NULL) {
                        double ph = (double)gs[gidx * nocc + a];
                        gr = cos(ph);
                        gi = sin(ph);
                    }
                    for (uint32_t orb = 0u; orb < m; orb++) {
                        double vr = qr[(size_t)orb * m + band];
                        double vi = qi[(size_t)orb * m + band];
                        dst_r[(size_t)a * m + orb] = vr * gr - vi * gi;
                        dst_i[(size_t)a * m + orb] = vr * gi + vi * gr;
                    }
                }
            }
        }

        // Compute U_x and U_y link variables on the torus
        for (uint32_t j = 0u; j < ny; j++) {
            uint32_t jp = (j + 1u < ny) ? (j + 1u) : 0u;
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t ip = (i + 1u < nx) ? (i + 1u) : 0u;
                size_t idx = (size_t)j * nx + i;
                size_t idx_x = (size_t)j * nx + ip;
                size_t idx_y = (size_t)jp * nx + i;
                link_norm_d(m, nocc, ur_grid + idx * occ_stride,
                            ui_grid + idx * occ_stride,
                            ur_grid + idx_x * occ_stride,
                            ui_grid + idx_x * occ_stride, &ux_r[idx],
                            &ux_i[idx]);
                link_norm_d(m, nocc, ur_grid + idx * occ_stride,
                            ui_grid + idx * occ_stride,
                            ur_grid + idx_y * occ_stride,
                            ui_grid + idx_y * occ_stride, &uy_r[idx],
                            &uy_i[idx]);
            }
        }

        // Plaquette Berry flux F_xy, Wilson-loop Zak phase, and Chern sum
        double f_sum = 0.0;
        double f_abs = 0.0;
        float *bo =
            job->berry != NULL ? (job->berry + (size_t)s * grid_n) : NULL;
        float *wo =
            job->wilson != NULL ? (job->wilson + (size_t)s * ny) : NULL;
        for (uint32_t j = 0u; j < ny; j++) {
            uint32_t jp = (j + 1u < ny) ? (j + 1u) : 0u;
            double wr = 1.0, wi = 0.0;
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t ip = (i + 1u < nx) ? (i + 1u) : 0u;
                size_t idx = (size_t)j * nx + i;
                size_t idx_x = (size_t)j * nx + ip;
                size_t idx_y = (size_t)jp * nx + i;

                // Wilson loop along kx: prod_i U_x(i, j)
                if (wo != NULL) {
                    double nwr = wr * ux_r[idx] - wi * ux_i[idx];
                    double nwi = wr * ux_i[idx] + wi * ux_r[idx];
                    double wmag = safe_hypot_d(nwr, nwi);
                    if (wmag > 0.0) {
                        wr = nwr / wmag;
                        wi = nwi / wmag;
                    }
                }

                // P = U_x(i,j) * U_y(i+1,j) * conj(U_x(i,j+1)) * conj(U_y(i,j))
                double a_r = ux_r[idx] * uy_r[idx_x] - ux_i[idx] * uy_i[idx_x];
                double a_i = ux_r[idx] * uy_i[idx_x] + ux_i[idx] * uy_r[idx_x];
                double b_r = ux_r[idx_y] * uy_r[idx] - ux_i[idx_y] * uy_i[idx];
                double b_i = ux_r[idx_y] * uy_i[idx] + ux_i[idx_y] * uy_r[idx];
                // a * conj(b)
                double pr = a_r * b_r + a_i * b_i;
                double pi = a_i * b_r - a_r * b_i;
                if (pi == 0.0) pi = 0.0;
                double fxy = atan2(pi, pr);
                if (bo != NULL) bo[idx] = (float)fxy;
                f_sum += fxy;
                f_abs += fabs(fxy);
            }
            if (wo != NULL) {
                if (wi == 0.0) wi = 0.0;
                wo[j] = (float)atan2(wi, wr);
            }
        }
        double c_val = f_sum / CM_TWO_PI;
        float cf = (float)c_val;
        if (!isfinite(cf)) st.st |= CM_ST_NONFINITE;
        job->chern[s] = cf;
        if (job->want_stats) {
            st.tot += (double)cf;
            st.aux += f_abs / CM_TWO_PI;
            if (fabs((double)cf) > 0.5) st.nontrivial++;
            double ac = fabs((double)cf);
            if (ac > st.pk) st.pk = ac;
            ssq_add_d(&st.sc, &st.ss, (double)cf);
        }
    }

    cm_scratch_free(u_buf, slot_u);
    cm_scratch_free(l_buf, slot_l);
    cm_scratch_free(t_buf, slot_t);
    job->parts[pid] = st;
}

BM_CONDMAT_HIDDEN bm_status bm_condmat_cpu_chern_range(
    const float *rvecs_in, const float *h_r_in, const float *gauge_in,
    float *chern_out, float *berry_out, float *wilson_out,
    const bm_condmat_chern_params *params, uint32_t s0, uint32_t s1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *nontrivial_out)
{
    if (s0 >= s1) return BM_OK;
    if (!scan_finite_f32(rvecs_in, (size_t)params->n_rvecs * 2u)) {
        return BM_ERR_NONFINITE;
    }

    cm_chern_job job;
    memset(&job, 0, sizeof job);
    job.rvecs = rvecs_in;
    job.h_r = h_r_in;
    job.gauge = gauge_in;
    job.chern = chern_out;
    job.berry = berry_out;
    job.wilson = wilson_out;
    job.p = params;
    job.s0 = s0;
    job.s1 = s1;
    job.want_stats = (tot_out != NULL) ? 1 : 0;

    uint32_t nparts = resolve_threads(params->threads, s1 - s0, 1u);
    cm_pool_run(chern_worker, &job, nparts);

    uint32_t fl = 0u, nt = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t i = 0u; i < nparts; i++) {
        fl |= job.parts[i].st;
        nt += job.parts[i].nontrivial;
        tot += job.parts[i].tot;
        aux += job.parts[i].aux;
        if (job.parts[i].pk > pk) pk = job.parts[i].pk;
        ssq_merge_d(&sc, &ss, job.parts[i].sc, job.parts[i].ss);
    }
    bm_status res = flags_to_status(fl);
    if (res != BM_OK) return res;
    if (tot_out != NULL) *tot_out = tot;
    if (aux_out != NULL) *aux_out = aux;
    if (sc_out != NULL) *sc_out = sc;
    if (ss_out != NULL) *ss_out = ss;
    if (pk_out != NULL) *pk_out = pk;
    if (nontrivial_out != NULL) *nontrivial_out = nt;
    return BM_OK;
}

bm_status bm_cpu_condmat_chern_f32(
    const float *rvecs_in, const float *h_r_in, const float *gauge_in,
    float *chern_out, float *berry_out, float *wilson_out,
    const bm_condmat_chern_params *params, bm_condmat_info *info)
{
    bm_status st = bm_condmat_chern_params_check(params);
    if (st != BM_OK) return st;
    if (rvecs_in == NULL || h_r_in == NULL || chern_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ns = params->n_sweeps;
    const size_t grid_n = (size_t)params->nx * params->ny;
    const size_t hr_n =
        ns * params->n_rvecs * params->n_orb * params->n_orb * 2u;
    const cm_ptr_range ins[3] = {
        {rvecs_in, (size_t)params->n_rvecs * 2u * sizeof(float)},
        {h_r_in, hr_n * sizeof(float)},
        {gauge_in,
         gauge_in != NULL ? ns * grid_n * params->n_occ * sizeof(float) : 0u},
    };
    const cm_ptr_range outs[3] = {
        {chern_out, ns * sizeof(float)},
        {berry_out, berry_out != NULL ? ns * grid_n * sizeof(float) : 0u},
        {wilson_out, wilson_out != NULL ? ns * params->ny * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t nt = 0u;
    st = bm_condmat_cpu_chern_range(
        rvecs_in, h_r_in, gauge_in, chern_out, berry_out, wilson_out, params,
        0u, params->n_sweeps, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL,
        info != NULL ? &nt : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_sweeps;
        info->iterations = params->nx * params->ny;
        info->counts[0] = nt;
        info->total_value = tot;
        info->aux_value = aux / (double)ns;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / (double)ns) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: KPM Chebyshev Moments, Electronic DOS & Kubo-Greenwood Conductivity
// ---------------------------------------------------------------------------

BM_CONDMAT_HIDDEN void bm_condmat_kpm_damping(const bm_condmat_kpm_params *p,
                                              double *g_out)
{
    const uint32_t m = p->n_moments;
    if (p->kernel == BM_CONDMAT_KPM_JACKSON) {
        double mp1 = (double)(m + 1u);
        double ang0 = CM_PI / mp1;
        double cot0 = cos(ang0) / sin(ang0);
        for (uint32_t n = 0u; n < m; n++) {
            double ang = (CM_PI * (double)n) / mp1;
            g_out[n] = ((mp1 - (double)n) * cos(ang) + sin(ang) * cot0) / mp1;
        }
    } else {
        double lam = (double)p->lorentz_lambda;
        double sh = sinh(lam);
        for (uint32_t n = 0u; n < m; n++) {
            g_out[n] = sinh(lam * (1.0 - (double)n / (double)m)) / sh;
        }
    }
}

typedef struct cm_kpm_step_job {
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const float *vals;
    const float *in_a; // t_cur (or source)
    float *in_b;       // t_prev (overwritten with t_next) or dest
    const float *aux_v;
    float *phi_acc;
    uint32_t n_sites;
    uint32_t n_vecs;
    float e_scale;
    float b_center;
    float phi_coeff;
    int mode; // 0: t1 = H~ t0; 1: t_next = 2 H~ t_cur - t_prev (+ dots); 2: y = V x; 3: init Philox
    uint32_t k0;
    uint32_t k1;
    float inv_sqrt_n;
    double dot0[BM_SME_MAX_THREADS];
    double dot1[BM_SME_MAX_THREADS];
    uint32_t st[BM_SME_MAX_THREADS];
} cm_kpm_step_job;

static void kpm_step_worker(void *raw, uint32_t pid, uint32_t nparts)
{
    cm_kpm_step_job *job = (cm_kpm_step_job *)raw;
    const uint32_t n = job->n_sites;
    const uint32_t r = job->n_vecs;
    const uint32_t i0 = (uint32_t)(((uint64_t)n * pid) / nparts);
    const uint32_t i1 = (uint32_t)(((uint64_t)n * (pid + 1u)) / nparts);
    double d0 = 0.0, d1 = 0.0;
    uint32_t fl = 0u;

    if (job->mode == 3) {
        // Deterministic Philox-4x32-10 Rademacher initialization
        const float s = job->inv_sqrt_n;
        for (uint32_t i = i0; i < i1; i++) {
            float *dst = job->in_b + (size_t)i * r;
            for (uint32_t rb = 0u; rb < r; rb += 4u) {
                uint32_t pr[4];
                philox4x32_10(i, rb, 0u, CM_PHILOX_TAG, job->k0, job->k1, pr);
                uint32_t lim = (rb + 4u <= r) ? 4u : (r - rb);
                for (uint32_t j = 0u; j < lim; j++) {
                    dst[rb + j] = (pr[j] & 1u) != 0u ? s : -s;
                }
            }
        }
        job->dot0[pid] = 0.0;
        job->dot1[pid] = 0.0;
        job->st[pid] = 0u;
        return;
    }

    const uint32_t *rp = job->row_ptr;
    const uint32_t *ci = job->col_idx;
    const float *vals = job->vals;
    const float e_scale = job->e_scale;
    const float b_cen = job->b_center;
    const float phi_c = job->phi_coeff;

    if (job->mode == 2) {
        // y = V * x (no rescaling)
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t p0 = rp[i], p1 = rp[i + 1u];
            float *dst = job->in_b + (size_t)i * r;
            uint32_t rv = 0u;
            for (; rv + 4u <= r; rv += 4u) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (uint32_t e = p0; e < p1; e++) {
                    float32x4_t x4 = vld1q_f32(job->in_a + (size_t)ci[e] * r + rv);
                    acc = vfmaq_n_f32(acc, x4, vals[e]);
                }
                float32x4_t chk = vsubq_f32(acc, acc);
                if (vminvq_u32(vceqq_f32(chk, vdupq_n_f32(0.0f))) == 0u) {
                    fl |= CM_ST_NONFINITE;
                }
                vst1q_f32(dst + rv, acc);
            }
            for (; rv < r; rv++) {
                float acc = 0.0f;
                for (uint32_t e = p0; e < p1; e++) {
                    acc += vals[e] * job->in_a[(size_t)ci[e] * r + rv];
                }
                if (!isfinite(acc)) fl |= CM_ST_NONFINITE;
                dst[rv] = acc;
            }
        }
        job->dot0[pid] = 0.0;
        job->dot1[pid] = 0.0;
        job->st[pid] = fl;
        return;
    }

    const float32x4_t vscl = vdupq_n_f32(e_scale);

    // mode 0: t1 = (H t0 - b t0) / a, dot0 = <t0, t0>, dot1 = <t1, t0>
    // mode 1: t_next = 2 (H t_cur - b t_cur) / a - t_prev,
    //         dot0 = <t_cur, t_cur>, dot1 = <t_next, t_cur>
    // mode 4: t_next = 2 (H t_cur - b t_cur) / a - t_prev,
    //         dot0 = <aux_v, t_cur>, dot1 = <aux_v, t_next>
    for (uint32_t i = i0; i < i1; i++) {
        uint32_t p0 = rp[i], p1 = rp[i + 1u];
        const float *cur = job->in_a + (size_t)i * r;
        float *dst = job->in_b + (size_t)i * r;
        const float *av = job->aux_v != NULL ? (job->aux_v + (size_t)i * r) : NULL;
        float *pa = job->phi_acc != NULL ? (job->phi_acc + (size_t)i * r) : NULL;

        uint32_t rv = 0u;
        for (; rv + 4u <= r; rv += 4u) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (uint32_t e = p0; e < p1; e++) {
                float32x4_t x4 = vld1q_f32(job->in_a + (size_t)ci[e] * r + rv);
                acc = vfmaq_n_f32(acc, x4, vals[e]);
            }
            float32x4_t c4 = vld1q_f32(cur + rv);
            float32x4_t h4 = vdivq_f32(vsubq_f32(acc, vmulq_n_f32(c4, b_cen)), vscl);
            float32x4_t y4;
            if (job->mode == 0) {
                y4 = h4;
            } else {
                float32x4_t p4 = vld1q_f32(dst + rv);
                y4 = vsubq_f32(vaddq_f32(h4, h4), p4);
            }
            float32x4_t chk = vsubq_f32(y4, y4);
            if (vminvq_u32(vceqq_f32(chk, vdupq_n_f32(0.0f))) == 0u) {
                fl |= CM_ST_NONFINITE;
            }
            vst1q_f32(dst + rv, y4);
            if (pa != NULL && phi_c != 0.0f) {
                float32x4_t ph4 = vld1q_f32(pa + rv);
                vst1q_f32(pa + rv, vfmaq_n_f32(ph4, y4, phi_c));
            }
            float tmp_a[4], tmp_b[4];
            if (job->mode == 4 && av != NULL) {
                float32x4_t av4 = vld1q_f32(av + rv);
                vst1q_f32(tmp_a, vmulq_f32(av4, c4));
                vst1q_f32(tmp_b, vmulq_f32(av4, y4));
            } else {
                vst1q_f32(tmp_a, vmulq_f32(c4, c4));
                vst1q_f32(tmp_b, vmulq_f32(y4, c4));
            }
            d0 += (double)tmp_a[0] + (double)tmp_a[1] + (double)tmp_a[2] +
                  (double)tmp_a[3];
            d1 += (double)tmp_b[0] + (double)tmp_b[1] + (double)tmp_b[2] +
                  (double)tmp_b[3];
        }
        for (; rv < r; rv++) {
            float acc = 0.0f;
            for (uint32_t e = p0; e < p1; e++) {
                acc += vals[e] * job->in_a[(size_t)ci[e] * r + rv];
            }
            float cv = cur[rv];
            float hv = (acc - b_cen * cv) / e_scale;
            float yv = (job->mode == 0) ? hv : (2.0f * hv - dst[rv]);
            if (!isfinite(yv)) fl |= CM_ST_NONFINITE;
            dst[rv] = yv;
            if (pa != NULL && phi_c != 0.0f) pa[rv] += phi_c * yv;
            if (job->mode == 4 && av != NULL) {
                d0 += (double)av[rv] * (double)cv;
                d1 += (double)av[rv] * (double)yv;
            } else {
                d0 += (double)cv * (double)cv;
                d1 += (double)yv * (double)cv;
            }
        }
    }
    job->dot0[pid] = d0;
    job->dot1[pid] = d1;
    job->st[pid] = fl;
}

static bm_status kpm_reconstruct_dos_d(const bm_condmat_kpm_params *p,
                                       const double *g, const double *mu,
                                       const float *energies, float *out,
                                       double prefactor)
{
    const uint32_t m = p->n_moments;
    const double a = (double)p->e_scale;
    const double b = (double)p->e_center;
    for (uint32_t k = 0u; k < p->n_energies; k++) {
        double x = ((double)energies[k] - b) / a;
        double omx2 = 1.0 - x * x;
        if (!isfinite(omx2) || omx2 < (double)FLT_MIN) return BM_ERR_RANGE;
        // Clenshaw recurrence for g[0]*mu[0] + 2 * sum_{n=1}^{m-1} g[n]*mu[n]*T_n(x)
        double b1 = 0.0, b2 = 0.0;
        for (uint32_t n = m - 1u; n >= 1u; n--) {
            double bn = 2.0 * x * b1 - b2 + 2.0 * g[n] * mu[n];
            b2 = b1;
            b1 = bn;
        }
        double val = x * b1 - b2 + g[0] * mu[0];
        double res = prefactor * val / (CM_PI * a * sqrt(omx2));
        float rf = (float)res;
        if (!isfinite(rf)) return BM_ERR_NONFINITE;
        out[k] = rf;
    }
    return BM_OK;
}

bm_status bm_cpu_condmat_kpm_f32(
    const uint32_t *row_ptr_in, const uint32_t *col_idx_in,
    const float *vals_in, const float *v_vals_in, const float *energies_in,
    float *moments_out, float *dos_out, float *cond_out,
    const bm_condmat_kpm_params *params, bm_condmat_info *info)
{
    bm_status st = bm_condmat_kpm_params_check(params);
    if (st != BM_OK) return st;
    if (row_ptr_in == NULL || moments_out == NULL) return BM_ERR_ARG;
    if (params->nnz > 0u && (col_idx_in == NULL || vals_in == NULL)) {
        return BM_ERR_ARG;
    }
    if (cond_out != NULL &&
        (v_vals_in == NULL && params->nnz > 0u)) {
        return BM_ERR_ARG;
    }
    if ((dos_out != NULL || cond_out != NULL) &&
        (energies_in == NULL || params->n_energies == 0u)) {
        return BM_ERR_ARG;
    }
    const size_t n = params->n_sites;
    const size_t nnz = params->nnz;
    const size_t m = params->n_moments;
    const size_t r = params->n_rand_vecs;
    const size_t ne = params->n_energies;

    const cm_ptr_range ins[5] = {
        {row_ptr_in, (n + 1u) * sizeof(uint32_t)},
        {col_idx_in, nnz * sizeof(uint32_t)},
        {vals_in, nnz * sizeof(float)},
        {v_vals_in, v_vals_in != NULL ? nnz * sizeof(float) : 0u},
        {energies_in, energies_in != NULL ? ne * sizeof(float) : 0u},
    };
    const cm_ptr_range outs[3] = {
        {moments_out, m * sizeof(float)},
        {dos_out, dos_out != NULL ? ne * sizeof(float) : 0u},
        {cond_out, cond_out != NULL ? ne * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 5u)) return BM_ERR_ARG;

    // Validate all float inputs FIRST for NONFINITE > RANGE priority
    uint32_t vfl = 0u;
    if (nnz > 0u && !scan_finite_f32(vals_in, nnz)) vfl |= CM_ST_NONFINITE;
    if (cond_out != NULL && nnz > 0u && !scan_finite_f32(v_vals_in, nnz)) {
        vfl |= CM_ST_NONFINITE;
    }
    if ((dos_out != NULL || cond_out != NULL) && ne > 0u) {
        for (size_t k = 0u; k < ne; k++) {
            float ek = energies_in[k];
            if (!isfinite(ek)) {
                vfl |= CM_ST_NONFINITE;
            } else {
                float x = (ek - params->e_center) / params->e_scale;
                float omx2 = 1.0f - x * x;
                if (!isfinite(x) || !isfinite(omx2) || !(omx2 >= FLT_MIN)) {
                    vfl |= CM_ST_RANGE;
                }
            }
        }
    }
    if (cond_out != NULL) {
        float xf = (params->e_fermi - params->e_center) / params->e_scale;
        float omx2 = 1.0f - xf * xf;
        if (!isfinite(xf) || !isfinite(omx2) || !(omx2 >= FLT_MIN)) {
            vfl |= CM_ST_RANGE;
        }
    }
    // Validate CSR structure
    if (row_ptr_in[0] != 0u || row_ptr_in[n] != params->nnz) {
        vfl |= CM_ST_RANGE;
    } else {
        for (size_t i = 0u; i < n; i++) {
            if (row_ptr_in[i] > row_ptr_in[i + 1u]) {
                vfl |= CM_ST_RANGE;
                break;
            }
        }
        for (size_t e = 0u; e < nnz; e++) {
            if (col_idx_in[e] >= params->n_sites) {
                vfl |= CM_ST_RANGE;
                break;
            }
        }
    }
    bm_status vst = flags_to_status(vfl);
    if (vst != BM_OK) return vst;

    const size_t nr_elems = n * r;
    const size_t vec_bytes = nr_elems * sizeof(float);
    const int do_cond = (cond_out != NULL);
    int sl_a = -1, sl_b = -1, sl_phi = -1, sl_z = -1;
    float *buf_a = (float *)cm_scratch_alloc(vec_bytes, &sl_a);
    float *buf_b = (float *)cm_scratch_alloc(vec_bytes, &sl_b);
    float *buf_phi = do_cond ? (float *)cm_scratch_alloc(vec_bytes, &sl_phi) : NULL;
    float *buf_z = do_cond ? (float *)cm_scratch_alloc(vec_bytes, &sl_z) : NULL;
    if (buf_a == NULL || buf_b == NULL || (do_cond && (buf_phi == NULL || buf_z == NULL))) {
        cm_scratch_free(buf_a, sl_a);
        cm_scratch_free(buf_b, sl_b);
        cm_scratch_free(buf_phi, sl_phi);
        cm_scratch_free(buf_z, sl_z);
        return BM_ERR_MEMORY;
    }

    double g_damp[BM_CONDMAT_MAX_KPM_MOMENTS];
    double mu[BM_CONDMAT_MAX_KPM_MOMENTS];
    double kappa[BM_CONDMAT_MAX_KPM_MOMENTS];
    bm_condmat_kpm_damping(params, g_damp);
    memset(mu, 0, m * sizeof(double));
    memset(kappa, 0, m * sizeof(double));

    uint32_t nparts = resolve_threads(params->threads, params->n_sites, 256u);
    cm_kpm_step_job job;
    memset(&job, 0, sizeof job);
    job.row_ptr = row_ptr_in;
    job.col_idx = col_idx_in;
    job.vals = vals_in;
    job.n_sites = params->n_sites;
    job.n_vecs = params->n_rand_vecs;
    job.e_scale = params->e_scale;
    job.b_center = params->e_center;
    job.k0 = (uint32_t)(params->seed & 0xFFFFFFFFull);
    job.k1 = (uint32_t)(params->seed >> 32);
    job.inv_sqrt_n = (float)(1.0 / sqrt((double)n));

    // Step 0: Initialize t0 = v_r into buf_a
    job.mode = 3;
    job.in_b = buf_a;
    cm_pool_run(kpm_step_worker, &job, nparts);

    double xf = (double)(params->e_fermi - params->e_center) / (double)params->e_scale;
    double c_fermi[BM_CONDMAT_MAX_KPM_MOMENTS];
    uint32_t fl = 0u;
    if (do_cond) {
        double pref = 1.0 / (CM_PI * (double)params->e_scale * sqrt(1.0 - xf * xf));
        double tm2 = 1.0, tm1 = xf;
        c_fermi[0] = g_damp[0] * pref;
        if (m > 1u) c_fermi[1] = 2.0 * g_damp[1] * xf * pref;
        for (uint32_t step = 2u; step < m; step++) {
            double tn = 2.0 * xf * tm1 - tm2;
            c_fermi[step] = 2.0 * g_damp[step] * tn * pref;
            tm2 = tm1;
            tm1 = tn;
        }
        // Compute z_r = V * v_r into buf_z before buf_a is overwritten
        job.mode = 2;
        job.vals = v_vals_in;
        job.in_a = buf_a;
        job.in_b = buf_z;
        cm_pool_run(kpm_step_worker, &job, nparts);
        for (uint32_t i = 0u; i < nparts; i++) fl |= job.st[i];
        job.vals = vals_in;
        // Initialize phi_acc = c_fermi[0] * t0
        float c0f = (float)c_fermi[0];
        for (size_t idx = 0u; idx < nr_elems; idx++) buf_phi[idx] = c0f * buf_a[idx];
    }

    // Step 1: t1 = H~ * t0 into buf_b, accumulate <t0, t0> and <t1, t0>
    job.mode = 0;
    job.in_a = buf_a;
    job.in_b = buf_b;
    job.phi_acc = do_cond ? buf_phi : NULL;
    job.phi_coeff = do_cond ? (float)c_fermi[1] : 0.0f;
    cm_pool_run(kpm_step_worker, &job, nparts);

    double d0 = 0.0, d1 = 0.0;
    for (uint32_t i = 0u; i < nparts; i++) {
        fl |= job.st[i];
        d0 += job.dot0[i];
        d1 += job.dot1[i];
    }
    double mu0 = d0 / (double)r;
    double mu1 = d1 / (double)r;
    mu[0] = mu0;
    mu[1] = mu1;

    // Double-step recurrence when DOS-only (M/2 SpMMs!), full M-step when Kubo
    float *t_prev = buf_a;
    float *t_cur = buf_b;
    const uint32_t max_step = do_cond ? (params->n_moments - 1u)
                                      : (params->n_moments / 2u);
    job.mode = 1;
    for (uint32_t step = 1u; step <= max_step; step++) {
        if (!do_cond && 2u * step >= params->n_moments) break;
        if (do_cond && step + 1u >= params->n_moments) break;
        job.in_a = t_cur;
        job.in_b = t_prev; // overwritten in-place with t_{step+1}
        job.phi_acc = do_cond ? buf_phi : NULL;
        job.phi_coeff = do_cond ? (float)c_fermi[step + 1u] : 0.0f;
        cm_pool_run(kpm_step_worker, &job, nparts);

        d0 = 0.0;
        d1 = 0.0;
        for (uint32_t i = 0u; i < nparts; i++) {
            fl |= job.st[i];
            d0 += job.dot0[i];
            d1 += job.dot1[i];
        }
        if (2u * step < params->n_moments) {
            mu[2u * step] = 2.0 * (d0 / (double)r) - mu0;
        }
        if (2u * step + 1u < params->n_moments) {
            mu[2u * step + 1u] = 2.0 * (d1 / (double)r) - mu1;
        }
        float *tmp = t_prev;
        t_prev = t_cur;
        t_cur = tmp;
    }

    if (do_cond && flags_to_status(fl) == BM_OK) {
        // alpha_r = V * phi_r into buf_a; s0 = z_r (buf_z) into buf_b?
        // Reuse: buf_a = alpha_r = V * buf_phi; s_prev = buf_z, s_cur = buf_phi
        job.mode = 2;
        job.vals = v_vals_in;
        job.in_a = buf_phi;
        job.in_b = buf_a; // alpha_r
        job.phi_acc = NULL;
        job.phi_coeff = 0.0f;
        cm_pool_run(kpm_step_worker, &job, nparts);
        for (uint32_t i = 0u; i < nparts; i++) fl |= job.st[i];

        // s0 = buf_z, s1 = H~ * s0 into buf_phi
        job.mode = 0;
        job.vals = vals_in;
        job.in_a = buf_z;
        job.in_b = buf_phi;
        cm_pool_run(kpm_step_worker, &job, nparts);
        // kappa[0] = <alpha_r, s0> / R, kappa[1] = <alpha_r, s1> / R
        double k0 = 0.0, k1 = 0.0;
        for (size_t idx = 0u; idx < nr_elems; idx++) {
            k0 += (double)buf_a[idx] * (double)buf_z[idx];
            k1 += (double)buf_a[idx] * (double)buf_phi[idx];
        }
        kappa[0] = k0 / (double)r;
        kappa[1] = k1 / (double)r;

        float *s_prev = buf_z;
        float *s_cur = buf_phi;
        job.mode = 4;
        job.aux_v = buf_a;
        for (uint32_t step = 1u; step + 1u < params->n_moments; step++) {
            job.in_a = s_cur;
            job.in_b = s_prev; // becomes s_{step+1}
            cm_pool_run(kpm_step_worker, &job, nparts);
            d1 = 0.0;
            for (uint32_t i = 0u; i < nparts; i++) {
                fl |= job.st[i];
                d1 += job.dot1[i];
            }
            kappa[step + 1u] = d1 / (double)r;
            float *tmp = s_prev;
            s_prev = s_cur;
            s_cur = tmp;
        }
    }

    cm_scratch_free(buf_a, sl_a);
    cm_scratch_free(buf_b, sl_b);
    cm_scratch_free(buf_phi, sl_phi);
    cm_scratch_free(buf_z, sl_z);

    bm_status res = flags_to_status(fl);
    if (res != BM_OK) return res;

    double sc = 0.0, ss = 0.0, pk = 0.0, msum = 0.0;
    for (uint32_t idx = 0u; idx < params->n_moments; idx++) {
        float mf = (float)mu[idx];
        if (!isfinite(mf)) return BM_ERR_NONFINITE;
        moments_out[idx] = mf;
        msum += (double)mf;
        double am = fabs((double)mf);
        if (am > pk) pk = am;
        ssq_add_d(&sc, &ss, (double)mf);
    }

    if (dos_out != NULL) {
        res = kpm_reconstruct_dos_d(params, g_damp, mu, energies_in, dos_out, 1.0);
        if (res != BM_OK) return res;
    }
    if (cond_out != NULL) {
        // sigma_xx(E_F, E) = pi * sum c_n(E) kappa_n
        res = kpm_reconstruct_dos_d(params, g_damp, kappa, energies_in,
                                    cond_out, CM_PI);
        if (res != BM_OK) return res;
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_sites;
        info->iterations = params->n_moments;
        info->counts[0] = params->nnz;
        info->counts[1] = params->n_rand_vecs;
        info->total_value = mu[0];
        info->aux_value = msum / (double)m;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / (double)m) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Landauer-Buttiker NEGF & Sancho-Rubio Quantum Transport
// ---------------------------------------------------------------------------

typedef struct cm_negf_part {
    uint32_t st;
    uint32_t max_sr;
    double tot;
    double aux;
    double sc;
    double ss;
    double pk;
} cm_negf_part;

typedef struct cm_negf_job {
    const float *energies;
    const float *h0_l;
    const float *v_l;
    const float *h0_r;
    const float *v_r;
    const float *h_dev;
    const float *v_dev;
    const float *disorder;
    float *trans;
    float *ldos;
    float *refl;
    const bm_condmat_negf_params *p;
    uint32_t e0;
    uint32_t e1;
    int leads_identical;
    int want_stats;
    cm_negf_part parts[BM_SME_MAX_THREADS];
} cm_negf_job;

static int sancho_rubio_d(uint32_t w, double e_re, double eta,
                          const float *h0_in, const float *v_in,
                          uint32_t max_iters, double tol, double *gr_out,
                          double *gi_out, uint32_t *iters_used)
{
    const size_t ww = (size_t)w * w;
    double es_r[256], es_i[256], ep_r[256], ep_i[256];
    double al_r[256], al_i[256], be_r[256], be_i[256];
    double zm_r[256], zm_i[256], g_r[256], g_i[256];
    double t1_r[256], t1_i[256], t2_r[256], t2_i[256];
    double na_r[256], na_i[256], nb_r[256], nb_i[256];

    for (size_t idx = 0u; idx < ww; idx++) {
        double hr = (double)h0_in[2u * idx + 0u];
        double hi = (double)h0_in[2u * idx + 1u];
        es_r[idx] = hr; es_i[idx] = hi;
        ep_r[idx] = hr; ep_i[idx] = hi;
    }
    // Enforce Hermiticity on h0
    for (uint32_t i = 0u; i < w; i++) {
        es_i[(size_t)i * w + i] = 0.0;
        ep_i[(size_t)i * w + i] = 0.0;
        for (uint32_t j = i + 1u; j < w; j++) {
            size_t ij = (size_t)i * w + j, ji = (size_t)j * w + i;
            double mr = 0.5 * (es_r[ij] + es_r[ji]);
            double mi = 0.5 * (es_i[ij] - es_i[ji]);
            es_r[ij] = ep_r[ij] = mr; es_i[ij] = ep_i[ij] = mi;
            es_r[ji] = ep_r[ji] = mr; es_i[ji] = ep_i[ji] = -mi;
        }
    }
    for (uint32_t i = 0u; i < w; i++) {
        for (uint32_t j = 0u; j < w; j++) {
            size_t ij = (size_t)i * w + j;
            size_t ji = (size_t)j * w + i;
            al_r[ij] = (double)v_in[2u * ij + 0u];
            al_i[ij] = (double)v_in[2u * ij + 1u];
            be_r[ij] = (double)v_in[2u * ji + 0u];
            be_i[ij] = -(double)v_in[2u * ji + 1u];
        }
    }

    uint32_t it = 0u;
    for (; it < max_iters; it++) {
        for (uint32_t i = 0u; i < w; i++) {
            for (uint32_t j = 0u; j < w; j++) {
                size_t o = (size_t)i * w + j;
                zm_r[o] = (i == j ? e_re : 0.0) - ep_r[o];
                zm_i[o] = (i == j ? eta : 0.0) - ep_i[o];
            }
        }
        if (!cmat_inv_d(w, zm_r, zm_i, g_r, g_i)) return 0;

        // t1 = alpha * g, t2 = beta * g
        cmat_mul_d(w, al_r, al_i, g_r, g_i, t1_r, t1_i);
        cmat_mul_d(w, be_r, be_i, g_r, g_i, t2_r, t2_i);

        // na = t1 * alpha, nb = t2 * beta
        cmat_mul_d(w, t1_r, t1_i, al_r, al_i, na_r, na_i);
        cmat_mul_d(w, t2_r, t2_i, be_r, be_i, nb_r, nb_i);

        // ab = t1 * beta -> add to es and ep; ba = t2 * alpha -> add to ep
        cmat_mul_d(w, t1_r, t1_i, be_r, be_i, g_r, g_i); // reuse g as ab
        for (size_t idx = 0u; idx < ww; idx++) {
            es_r[idx] += g_r[idx];
            es_i[idx] += g_i[idx];
            ep_r[idx] += g_r[idx];
            ep_i[idx] += g_i[idx];
        }
        cmat_mul_d(w, t2_r, t2_i, al_r, al_i, g_r, g_i); // reuse g as ba
        double mx = 0.0;
        for (size_t idx = 0u; idx < ww; idx++) {
            ep_r[idx] += g_r[idx];
            ep_i[idx] += g_i[idx];
            al_r[idx] = na_r[idx];
            al_i[idx] = na_i[idx];
            be_r[idx] = nb_r[idx];
            be_i[idx] = nb_i[idx];
            double ma = safe_hypot_d(al_r[idx], al_i[idx]);
            double mb = safe_hypot_d(be_r[idx], be_i[idx]);
            if (ma > mx) mx = ma;
            if (mb > mx) mx = mb;
        }
        if (mx <= tol) {
            it++;
            break;
        }
    }
    if (iters_used != NULL) *iters_used = it;

    for (uint32_t i = 0u; i < w; i++) {
        for (uint32_t j = 0u; j < w; j++) {
            size_t o = (size_t)i * w + j;
            zm_r[o] = (i == j ? e_re : 0.0) - es_r[o];
            zm_i[o] = (i == j ? eta : 0.0) - es_i[o];
        }
    }
    if (!cmat_inv_d(w, zm_r, zm_i, gr_out, gi_out)) return 0;

    // Verify retarded Dyson closure g*(z - H0 - V*g*V^dag) == I and Im(g_ii) <= 0.
    // Near an exact subband center with tiny eta (e.g. E = eps_m, eta = 1e-7),
    // iter-0 pivot inversion amplifies 1/eta^2; fall back to warm-start SR + damped Dyson.
    for (size_t idx = 0u; idx < ww; idx++) {
        es_r[idx] = (double)h0_in[2u * idx + 0u];
        es_i[idx] = (double)h0_in[2u * idx + 1u];
        al_r[idx] = (double)v_in[2u * idx + 0u];
        al_i[idx] = (double)v_in[2u * idx + 1u];
    }
    for (uint32_t i = 0u; i < w; i++) {
        es_i[(size_t)i * w + i] = 0.0;
        for (uint32_t j = i + 1u; j < w; j++) {
            size_t ij = (size_t)i * w + j, ji = (size_t)j * w + i;
            double mr = 0.5 * (es_r[ij] + es_r[ji]);
            double mi = 0.5 * (es_i[ij] - es_i[ji]);
            es_r[ij] = mr; es_i[ij] = mi;
            es_r[ji] = mr; es_i[ji] = -mi;
        }
    }
    cmat_mul_d(w, al_r, al_i, gr_out, gi_out, t1_r, t1_i);
    cmat_mul_dag_b_d(w, t1_r, t1_i, al_r, al_i, t2_r, t2_i); // V*g*V^dag
    for (uint32_t i = 0u; i < w; i++) {
        for (uint32_t j = 0u; j < w; j++) {
            size_t o = (size_t)i * w + j;
            zm_r[o] = (i == j ? e_re : 0.0) - es_r[o] - t2_r[o];
            zm_i[o] = (i == j ? eta : 0.0) - es_i[o] - t2_i[o];
        }
    }
    cmat_mul_d(w, gr_out, gi_out, zm_r, zm_i, t1_r, t1_i);
    double dyson_res = 0.0;
    int bad_sign = 0;
    for (uint32_t i = 0u; i < w; i++) {
        if (gi_out[(size_t)i * w + i] > 1e-6) bad_sign = 1;
        for (uint32_t j = 0u; j < w; j++) {
            size_t o = (size_t)i * w + j;
            double dr = t1_r[o] - (i == j ? 1.0 : 0.0);
            double di = t1_i[o];
            double mg = safe_hypot_d(dr, di);
            if (mg > dyson_res) dyson_res = mg;
        }
    }
    if (dyson_res > 1e-5 || bad_sign) {
        double eta_w = eta > 0.05 ? eta : 0.05;
        for (size_t idx = 0u; idx < ww; idx++) {
            ep_r[idx] = es_r[idx]; ep_i[idx] = es_i[idx];
            g_r[idx] = es_r[idx];  g_i[idx] = es_i[idx]; // g holds surface es_w
        }
        for (uint32_t i = 0u; i < w; i++) {
            for (uint32_t j = 0u; j < w; j++) {
                size_t ij = (size_t)i * w + j, ji = (size_t)j * w + i;
                be_r[ij] = al_r[ji]; be_i[ij] = -al_i[ji];
            }
        }
        double wa_r[256], wa_i[256], wb_r[256], wb_i[256];
        memcpy(wa_r, al_r, ww * sizeof(double));
        memcpy(wa_i, al_i, ww * sizeof(double));
        memcpy(wb_r, be_r, ww * sizeof(double));
        memcpy(wb_i, be_i, ww * sizeof(double));
        for (uint32_t kw = 0u; kw < 32u; kw++) {
            for (uint32_t i = 0u; i < w; i++) {
                for (uint32_t j = 0u; j < w; j++) {
                    size_t o = (size_t)i * w + j;
                    zm_r[o] = (i == j ? e_re : 0.0) - ep_r[o];
                    zm_i[o] = (i == j ? eta_w : 0.0) - ep_i[o];
                }
            }
            if (!cmat_inv_d(w, zm_r, zm_i, t2_r, t2_i)) break;
            cmat_mul_d(w, wa_r, wa_i, t2_r, t2_i, t1_r, t1_i);
            cmat_mul_d(w, t1_r, t1_i, wa_r, wa_i, na_r, na_i);
            cmat_mul_d(w, t1_r, t1_i, wb_r, wb_i, zm_r, zm_i);
            for (size_t idx = 0u; idx < ww; idx++) {
                g_r[idx] += zm_r[idx];  g_i[idx] += zm_i[idx];
                ep_r[idx] += zm_r[idx]; ep_i[idx] += zm_i[idx];
            }
            cmat_mul_d(w, wb_r, wb_i, t2_r, t2_i, t1_r, t1_i);
            cmat_mul_d(w, t1_r, t1_i, wb_r, wb_i, nb_r, nb_i);
            cmat_mul_d(w, t1_r, t1_i, wa_r, wa_i, zm_r, zm_i);
            double mx = 0.0;
            for (size_t idx = 0u; idx < ww; idx++) {
                ep_r[idx] += zm_r[idx]; ep_i[idx] += zm_i[idx];
                wa_r[idx] = na_r[idx];  wa_i[idx] = na_i[idx];
                wb_r[idx] = nb_r[idx];  wb_i[idx] = nb_i[idx];
                double ma = safe_hypot_d(wa_r[idx], wa_i[idx]);
                double mb = safe_hypot_d(wb_r[idx], wb_i[idx]);
                if (ma > mx) mx = ma;
                if (mb > mx) mx = mb;
            }
            if (mx <= tol) break;
        }
        for (uint32_t i = 0u; i < w; i++) {
            for (uint32_t j = 0u; j < w; j++) {
                size_t o = (size_t)i * w + j;
                zm_r[o] = (i == j ? e_re : 0.0) - g_r[o];
                zm_i[o] = (i == j ? eta_w : 0.0) - g_i[o];
            }
        }
        if (cmat_inv_d(w, zm_r, zm_i, gr_out, gi_out)) {
            for (uint32_t dp = 0u; dp < 64u; dp++) {
                cmat_mul_d(w, al_r, al_i, gr_out, gi_out, t1_r, t1_i);
                cmat_mul_dag_b_d(w, t1_r, t1_i, al_r, al_i, t2_r, t2_i);
                for (uint32_t i = 0u; i < w; i++) {
                    for (uint32_t j = 0u; j < w; j++) {
                        size_t o = (size_t)i * w + j;
                        zm_r[o] = (i == j ? e_re : 0.0) - es_r[o] - t2_r[o];
                        zm_i[o] = (i == j ? eta : 0.0) - es_i[o] - t2_i[o];
                    }
                }
                if (!cmat_inv_d(w, zm_r, zm_i, t1_r, t1_i)) break;
                double diff = 0.0;
                for (size_t idx = 0u; idx < ww; idx++) {
                    double d0 = safe_hypot_d(t1_r[idx] - gr_out[idx],
                                             t1_i[idx] - gi_out[idx]);
                    if (d0 > diff) diff = d0;
                    gr_out[idx] = 0.5 * (gr_out[idx] + t1_r[idx]);
                    gi_out[idx] = 0.5 * (gi_out[idx] + t1_i[idx]);
                }
                if (diff <= tol) break;
            }
        }
    }
    return 1;
}

static void negf_worker(void *raw, uint32_t pid, uint32_t nparts)
{
    cm_negf_job *job = (cm_negf_job *)raw;
    const bm_condmat_negf_params *p = job->p;
    const uint32_t w = p->n_ch;
    const uint32_t nl = p->n_layers;
    const size_t ww = (size_t)w * w;
    const uint32_t total = job->e1 - job->e0;
    const uint32_t a0 = job->e0 + (uint32_t)(((uint64_t)total * pid) / nparts);
    const uint32_t a1 =
        job->e0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / nparts);

    cm_negf_part st = {0u, 0u, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (a0 >= a1) {
        job->parts[pid] = st;
        return;
    }

    const double eta = (double)p->eta;
    const double tol = (double)p->sr_tol;
    const int need_ldos = (job->ldos != NULL);
    const int need_refl = (job->refl != NULL);

    double vl_r[256], vl_i[256], vr_r[256], vr_i[256];
    for (size_t idx = 0u; idx < ww; idx++) {
        vl_r[idx] = (double)job->v_l[2u * idx + 0u];
        vl_i[idx] = (double)job->v_l[2u * idx + 1u];
        vr_r[idx] = (double)job->v_r[2u * idx + 0u];
        vr_i[idx] = (double)job->v_r[2u * idx + 1u];
    }

    // Optional per-layer left-connected blocks g^L_l when LDOS or reflection needed
    double *gl_all_r = NULL, *gl_all_i = NULL;
    int slot_gl = -1;
    if (need_ldos || need_refl) {
        size_t gbytes = (size_t)nl * ww * 2u * sizeof(double);
        gl_all_r = (double *)cm_scratch_alloc(gbytes, &slot_gl);
        if (gl_all_r == NULL) {
            st.st |= CM_ST_MEMORY;
            job->parts[pid] = st;
            return;
        }
        gl_all_i = gl_all_r + (size_t)nl * ww;
    }

    double gsurf_l_r[256], gsurf_l_i[256], gsurf_r_r[256], gsurf_r_i[256];
    double sig_l_r[256], sig_l_i[256], sig_r_r[256], sig_r_i[256];
    double gam_l_r[256], gam_l_i[256], gam_r_r[256], gam_r_i[256];
    double t1_r[256], t1_i[256], t2_r[256], t2_i[256];
    double gl_cur_r[256], gl_cur_i[256], gprop_r[256], gprop_i[256];
    double vl_d_r[256], vl_d_i[256];

    for (uint32_t e = a0; e < a1; e++) {
        float ef = job->energies[e];
        if (!isfinite(ef)) {
            st.st |= CM_ST_NONFINITE;
            continue;
        }
        const float *dis_e =
            job->disorder != NULL ? (job->disorder + (size_t)e * nl * w) : NULL;
        if (dis_e != NULL && !scan_finite_f32(dis_e, (size_t)nl * w)) {
            st.st |= CM_ST_NONFINITE;
            continue;
        }

        double e_re = (double)ef;
        uint32_t it_l = 0u, it_r = 0u;
        if (!sancho_rubio_d(w, e_re, eta, job->h0_l, job->v_l, p->max_sr_iters,
                            tol, gsurf_l_r, gsurf_l_i, &it_l)) {
            st.st |= CM_ST_RANGE;
            continue;
        }
        if (job->leads_identical) {
            memcpy(gsurf_r_r, gsurf_l_r, ww * sizeof(double));
            memcpy(gsurf_r_i, gsurf_l_i, ww * sizeof(double));
            it_r = it_l;
        } else {
            if (!sancho_rubio_d(w, e_re, eta, job->h0_r, job->v_r,
                                p->max_sr_iters, tol, gsurf_r_r, gsurf_r_i,
                                &it_r)) {
                st.st |= CM_ST_RANGE;
                continue;
            }
        }
        if (it_l > st.max_sr) st.max_sr = it_l;
        if (it_r > st.max_sr) st.max_sr = it_r;

        // Sigma_L = V_L * g_L * V_L^dag; Sigma_R = V_R * g_R * V_R^dag
        cmat_mul_d(w, vl_r, vl_i, gsurf_l_r, gsurf_l_i, t1_r, t1_i);
        cmat_mul_dag_b_d(w, t1_r, t1_i, vl_r, vl_i, sig_l_r, sig_l_i);
        cmat_mul_d(w, vr_r, vr_i, gsurf_r_r, gsurf_r_i, t1_r, t1_i);
        cmat_mul_dag_b_d(w, t1_r, t1_i, vr_r, vr_i, sig_r_r, sig_r_i);

        // Gamma = i * (Sigma - Sigma^dag)
        for (uint32_t i = 0u; i < w; i++) {
            for (uint32_t j = 0u; j < w; j++) {
                size_t ij = (size_t)i * w + j;
                size_t ji = (size_t)j * w + i;
                // (S_ij - conj(S_ji)) = (sr_ij - sr_ji) + i (si_ij + si_ji)
                // multiply by i -> -(si_ij + si_ji) + i (sr_ij - sr_ji)
                gam_l_r[ij] = -(sig_l_i[ij] + sig_l_i[ji]);
                gam_l_i[ij] = (sig_l_r[ij] - sig_l_r[ji]);
                gam_r_r[ij] = -(sig_r_i[ij] + sig_r_i[ji]);
                gam_r_i[ij] = (sig_r_r[ij] - sig_r_r[ji]);
            }
        }

        // Forward RGF sweep l = 0 .. nl - 1
        int ok = 1;
        for (uint32_t l = 0u; l < nl; l++) {
            const float *hl = job->h_dev + (size_t)l * ww * 2u;
            for (uint32_t i = 0u; i < w; i++) {
                for (uint32_t j = 0u; j < w; j++) {
                    size_t ij = (size_t)i * w + j;
                    size_t ji = (size_t)j * w + i;
                    double hr = 0.5 * ((double)hl[2u * ij + 0u] +
                                       (double)hl[2u * ji + 0u]);
                    double hi =
                        i == j ? 0.0
                               : 0.5 * ((double)hl[2u * ij + 1u] -
                                        (double)hl[2u * ji + 1u]);
                    if (i == j && dis_e != NULL) {
                        hr += (double)dis_e[(size_t)l * w + i];
                    }
                    double mr = (i == j ? e_re : 0.0) - hr;
                    double mi = (i == j ? eta : 0.0) - hi;
                    if (l == 0u) {
                        mr -= sig_l_r[ij];
                        mi -= sig_l_i[ij];
                    }
                    if (l + 1u == nl) {
                        mr -= sig_r_r[ij];
                        mi -= sig_r_i[ij];
                    }
                    t1_r[ij] = mr;
                    t1_i[ij] = mi;
                }
            }
            if (l > 0u) {
                const float *vprev = job->v_dev + (size_t)(l - 1u) * ww * 2u;
                for (size_t idx = 0u; idx < ww; idx++) {
                    vl_d_r[idx] = (double)vprev[2u * idx + 0u];
                    vl_d_i[idx] = (double)vprev[2u * idx + 1u];
                }
                // t2 = V_{l-1}^dag * g^L_{l-1}
                cmat_mul_dag_a_d(w, vl_d_r, vl_d_i, gl_cur_r, gl_cur_i, t2_r,
                                 t2_i);
                // gsurf_l reused as self-energy term V^dag * g^L * V
                cmat_mul_d(w, t2_r, t2_i, vl_d_r, vl_d_i, gsurf_l_r, gsurf_l_i);
                for (size_t idx = 0u; idx < ww; idx++) {
                    t1_r[idx] -= gsurf_l_r[idx];
                    t1_i[idx] -= gsurf_l_i[idx];
                }
            }
            if (!cmat_inv_d(w, t1_r, t1_i, gl_cur_r, gl_cur_i)) {
                ok = 0;
                break;
            }
            if (need_ldos || need_refl) {
                memcpy(gl_all_r + (size_t)l * ww, gl_cur_r, ww * sizeof(double));
                memcpy(gl_all_i + (size_t)l * ww, gl_cur_i, ww * sizeof(double));
            }
            if (l == 0u) {
                memcpy(gprop_r, gl_cur_r, ww * sizeof(double));
                memcpy(gprop_i, gl_cur_i, ww * sizeof(double));
            } else {
                // G^L_{l,0} = g^L_l * V_{l-1}^dag * G^L_{l-1,0}
                cmat_mul_dag_a_d(w, vl_d_r, vl_d_i, gprop_r, gprop_i, t1_r,
                                 t1_i);
                cmat_mul_d(w, gl_cur_r, gl_cur_i, t1_r, t1_i, gprop_r, gprop_i);
            }
        }
        if (!ok) {
            st.st |= CM_ST_RANGE;
            continue;
        }

        // Transmission T(E) = Re Tr[Gamma_R * G_{L-1,0} * Gamma_L * G_{L-1,0}^dag]
        cmat_mul_d(w, gam_r_r, gam_r_i, gprop_r, gprop_i, t1_r, t1_i);
        cmat_mul_d(w, t1_r, t1_i, gam_l_r, gam_l_i, t2_r, t2_i);
        double tr_val = 0.0;
        for (uint32_t i = 0u; i < w; i++) {
            for (uint32_t k = 0u; k < w; k++) {
                // (t2 * G^dag)[i, i] = sum_k t2[i, k] * conj(G[i, k])
                double a_r = t2_r[(size_t)i * w + k];
                double a_i = t2_i[(size_t)i * w + k];
                double b_r = gprop_r[(size_t)i * w + k];
                double b_i = gprop_i[(size_t)i * w + k];
                tr_val += a_r * b_r + a_i * b_i;
            }
        }
        float tf = (float)tr_val;
        if (!isfinite(tf)) st.st |= CM_ST_NONFINITE;
        job->trans[e] = tf;

        // Backward RGF sweep for exact diagonal blocks G^r_{l,l} -> LDOS & R(E)
        double ldos_sum = 0.0;
        if (need_ldos || need_refl) {
            // At l = nl - 1, full G^r_{nl-1, nl-1} == gl_cur
            if (need_ldos) {
                double im_tr = 0.0;
                for (uint32_t i = 0u; i < w; i++) {
                    im_tr += gl_cur_i[(size_t)i * w + i];
                }
                double ld = -im_tr / CM_PI;
                float ldf = (float)ld;
                if (!isfinite(ldf)) st.st |= CM_ST_NONFINITE;
                job->ldos[(size_t)e * nl + (nl - 1u)] = ldf;
                ldos_sum += ld;
            }
            for (int ll = (int)nl - 2; ll >= 0; ll--) {
                uint32_t l = (uint32_t)ll;
                const float *vl_f = job->v_dev + (size_t)l * ww * 2u;
                for (size_t idx = 0u; idx < ww; idx++) {
                    vl_d_r[idx] = (double)vl_f[2u * idx + 0u];
                    vl_d_i[idx] = (double)vl_f[2u * idx + 1u];
                }
                const double *gll_r = gl_all_r + (size_t)l * ww;
                const double *gll_i = gl_all_i + (size_t)l * ww;
                // G_{l,l} = g^L_l + g^L_l * V_l * G_{l+1,l+1} * V_l^dag * g^L_l
                cmat_mul_d(w, gll_r, gll_i, vl_d_r, vl_d_i, t1_r, t1_i);
                cmat_mul_d(w, t1_r, t1_i, gl_cur_r, gl_cur_i, t2_r, t2_i);
                cmat_mul_dag_b_d(w, t2_r, t2_i, vl_d_r, vl_d_i, t1_r, t1_i);
                cmat_mul_d(w, t1_r, t1_i, gll_r, gll_i, gl_cur_r, gl_cur_i);
                for (size_t idx = 0u; idx < ww; idx++) {
                    gl_cur_r[idx] += gll_r[idx];
                    gl_cur_i[idx] += gll_i[idx];
                }
                if (need_ldos) {
                    double im_tr = 0.0;
                    for (uint32_t i = 0u; i < w; i++) {
                        im_tr += gl_cur_i[(size_t)i * w + i];
                    }
                    double ld = -im_tr / CM_PI;
                    float ldf = (float)ld;
                    if (!isfinite(ldf)) st.st |= CM_ST_NONFINITE;
                    job->ldos[(size_t)e * nl + l] = ldf;
                    ldos_sum += ld;
                }
            }
            // Now gl_cur == exact G^r_{0, 0}
            if (need_refl) {
                // R(E) = N_ch + 2 Im Tr[Gamma_L G^r_{0,0}] + Re Tr[Gamma_L G^r_{0,0} Gamma_L G^a_{0,0}]
                cmat_mul_d(w, gam_l_r, gam_l_i, gl_cur_r, gl_cur_i, t1_r, t1_i);
                double im_tr = 0.0;
                for (uint32_t i = 0u; i < w; i++) {
                    im_tr += t1_i[(size_t)i * w + i];
                }
                cmat_mul_d(w, t1_r, t1_i, gam_l_r, gam_l_i, t2_r, t2_i);
                double quad_tr = 0.0;
                for (uint32_t i = 0u; i < w; i++) {
                    for (uint32_t k = 0u; k < w; k++) {
                        quad_tr += t2_r[(size_t)i * w + k] *
                                       gl_cur_r[(size_t)i * w + k] +
                                   t2_i[(size_t)i * w + k] *
                                       gl_cur_i[(size_t)i * w + k];
                    }
                }
                double r_val = (double)w + 2.0 * im_tr + quad_tr;
                float rf = (float)r_val;
                if (!isfinite(rf)) st.st |= CM_ST_NONFINITE;
                job->refl[e] = rf;
            }
        }

        if (job->want_stats) {
            st.tot += (double)tf;
            st.aux += ldos_sum;
            double at = fabs((double)tf);
            if (at > st.pk) st.pk = at;
            ssq_add_d(&st.sc, &st.ss, (double)tf);
        }
    }

    if (gl_all_r != NULL) cm_scratch_free(gl_all_r, slot_gl);
    job->parts[pid] = st;
}

BM_CONDMAT_HIDDEN bm_status bm_condmat_cpu_negf_range(
    const float *energies_in, const float *h0_l_in, const float *v_l_in,
    const float *h0_r_in, const float *v_r_in, const float *h_dev_in,
    const float *v_dev_in, const float *disorder_in, float *trans_out,
    float *ldos_out, float *refl_out, const bm_condmat_negf_params *params,
    uint32_t e0, uint32_t e1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out, uint32_t *max_sr_out)
{
    if (e0 >= e1) return BM_OK;
    const size_t ww2 = (size_t)params->n_ch * params->n_ch * 2u;
    if (!scan_finite_f32(h0_l_in, ww2) || !scan_finite_f32(v_l_in, ww2) ||
        !scan_finite_f32(h0_r_in, ww2) || !scan_finite_f32(v_r_in, ww2) ||
        !scan_finite_f32(h_dev_in, (size_t)params->n_layers * ww2) ||
        (params->n_layers > 1u &&
         !scan_finite_f32(v_dev_in, (size_t)(params->n_layers - 1u) * ww2))) {
        return BM_ERR_NONFINITE;
    }

    cm_negf_job job;
    memset(&job, 0, sizeof job);
    job.energies = energies_in;
    job.h0_l = h0_l_in;
    job.v_l = v_l_in;
    job.h0_r = h0_r_in;
    job.v_r = v_r_in;
    job.h_dev = h_dev_in;
    job.v_dev = v_dev_in;
    job.disorder = disorder_in;
    job.trans = trans_out;
    job.ldos = ldos_out;
    job.refl = refl_out;
    job.p = params;
    job.e0 = e0;
    job.e1 = e1;
    job.leads_identical =
        (memcmp(h0_l_in, h0_r_in, ww2 * sizeof(float)) == 0 &&
         memcmp(v_l_in, v_r_in, ww2 * sizeof(float)) == 0);
    job.want_stats = (tot_out != NULL) ? 1 : 0;

    uint32_t nparts = resolve_threads(params->threads, e1 - e0, 4u);
    cm_pool_run(negf_worker, &job, nparts);

    uint32_t fl = 0u, msr = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t i = 0u; i < nparts; i++) {
        fl |= job.parts[i].st;
        if (job.parts[i].max_sr > msr) msr = job.parts[i].max_sr;
        tot += job.parts[i].tot;
        aux += job.parts[i].aux;
        if (job.parts[i].pk > pk) pk = job.parts[i].pk;
        ssq_merge_d(&sc, &ss, job.parts[i].sc, job.parts[i].ss);
    }
    bm_status res = flags_to_status(fl);
    if (res != BM_OK) return res;
    if (tot_out != NULL) *tot_out = tot;
    if (aux_out != NULL) *aux_out = aux;
    if (sc_out != NULL) *sc_out = sc;
    if (ss_out != NULL) *ss_out = ss;
    if (pk_out != NULL) *pk_out = pk;
    if (max_sr_out != NULL) *max_sr_out = msr;
    return BM_OK;
}

bm_status bm_cpu_condmat_negf_f32(
    const float *energies_in, const float *h0_l_in, const float *v_l_in,
    const float *h0_r_in, const float *v_r_in, const float *h_dev_in,
    const float *v_dev_in, const float *disorder_in, float *trans_out,
    float *ldos_out, float *refl_out, const bm_condmat_negf_params *params,
    bm_condmat_info *info)
{
    bm_status st = bm_condmat_negf_params_check(params);
    if (st != BM_OK) return st;
    if (energies_in == NULL || h0_l_in == NULL || v_l_in == NULL ||
        h0_r_in == NULL || v_r_in == NULL || h_dev_in == NULL ||
        trans_out == NULL || (params->n_layers > 1u && v_dev_in == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t ne = params->n_energies;
    const size_t w = params->n_ch;
    const size_t nl = params->n_layers;
    const size_t ww2 = w * w * 2u;
    const cm_ptr_range ins[8] = {
        {energies_in, ne * sizeof(float)},
        {h0_l_in, ww2 * sizeof(float)},
        {v_l_in, ww2 * sizeof(float)},
        {h0_r_in, ww2 * sizeof(float)},
        {v_r_in, ww2 * sizeof(float)},
        {h_dev_in, nl * ww2 * sizeof(float)},
        {v_dev_in, nl > 1u ? (nl - 1u) * ww2 * sizeof(float) : 0u},
        {disorder_in, disorder_in != NULL ? ne * nl * w * sizeof(float) : 0u},
    };
    const cm_ptr_range outs[3] = {
        {trans_out, ne * sizeof(float)},
        {ldos_out, ldos_out != NULL ? ne * nl * sizeof(float) : 0u},
        {refl_out, refl_out != NULL ? ne * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 8u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t msr = 0u;
    st = bm_condmat_cpu_negf_range(
        energies_in, h0_l_in, v_l_in, h0_r_in, v_r_in, h_dev_in, v_dev_in,
        disorder_in, trans_out, ldos_out, refl_out, params, 0u,
        params->n_energies, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL,
        info != NULL ? &msr : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_energies;
        info->iterations = msr;
        info->counts[0] = params->n_ch;
        info->counts[1] = params->n_layers;
        info->total_value = tot / (double)ne;
        info->aux_value = ldos_out != NULL ? (aux / (double)(ne * nl)) : 0.0;
        info->output_rms = sc > 0.0 ? sc * sqrt(ss / (double)ne) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Harmonic Lattice Dynamics, Phonon Dispersion & Bose-Einstein
// ---------------------------------------------------------------------------

BM_CONDMAT_HIDDEN void bm_condmat_phonon_asr_shift(
    const float *fc_in, uint32_t n_atoms, uint32_t dof, uint32_t n_rvecs,
    int enforce_asr, double *asr_out)
{
    const uint32_t nm = n_atoms * dof;
    const size_t mm = (size_t)nm * nm;
    memset(asr_out, 0, mm * sizeof(double));
    if (!enforce_asr) return;

    for (uint32_t a = 0u; a < n_atoms; a++) {
        double sblk[9];
        memset(sblk, 0, sizeof sblk);
        for (uint32_t r = 0u; r < n_rvecs; r++) {
            const float *fr = fc_in + (size_t)r * mm;
            for (uint32_t b = 0u; b < n_atoms; b++) {
                for (uint32_t d1 = 0u; d1 < dof; d1++) {
                    uint32_t row = a * dof + d1;
                    for (uint32_t d2 = 0u; d2 < dof; d2++) {
                        uint32_t col = b * dof + d2;
                        sblk[d1 * dof + d2] += (double)fr[(size_t)row * nm + col];
                    }
                }
            }
        }
        // Symmetrize self-block shift
        for (uint32_t d1 = 0u; d1 < dof; d1++) {
            for (uint32_t d2 = 0u; d2 < dof; d2++) {
                double v = 0.5 * (sblk[d1 * dof + d2] + sblk[d2 * dof + d1]);
                uint32_t row = a * dof + d1;
                uint32_t col = a * dof + d2;
                asr_out[(size_t)row * nm + col] = v;
            }
        }
    }
}

static inline void bose_einstein_mode_d(double w, double hbar, double kb,
                                        double temp, double *f_out,
                                        double *s_out, double *cv_out,
                                        double *u_out)
{
    if (!(w > 0.0)) return;
    double hw = hbar * w;
    double kbt = kb * temp;
    double x = hw / kbt;
    double f_m, s_m, cv_m, u_m;
    if (x >= 750.0) {
        f_m = 0.5 * hw;
        s_m = 0.0;
        cv_m = 0.0;
        u_m = 0.5 * hw;
    } else if (x >= 40.0) {
        double ex = exp(-x);
        f_m = 0.5 * hw - kbt * ex;
        s_m = kb * (x * ex + ex);
        cv_m = kb * (x * x * ex);
        u_m = hw * (0.5 + ex);
    } else if (x < 1e-3) {
        double x2 = x * x;
        double em = -expm1(-x);
        f_m = 0.5 * hw + kbt * log(em);
        double inv_ep = x / expm1(x);
        s_m = kb * (inv_ep - log(em));
        cv_m = kb * (1.0 - x2 / 12.0 + (x2 * x2) / 240.0);
        u_m = 0.5 * hw + kbt * inv_ep;
    } else {
        double ex = exp(-x);
        double log1m = log1p(-ex);
        double n_b = ex / (-expm1(-x));
        f_m = 0.5 * hw + kbt * log1m;
        s_m = kb * (x * n_b - log1m);
        double sh = sinh(0.5 * x);
        double r = (0.5 * x) / sh;
        cv_m = kb * r * r;
        u_m = hw * (0.5 + n_b);
    }
    *f_out += f_m;
    *s_out += s_m;
    *cv_out += cv_m;
    *u_out += u_m;
}

typedef struct cm_phonon_part {
    uint32_t st;
    uint32_t soft_modes;
    double tot;
    double aux;
    double sc;
    double ss;
    double pk;
} cm_phonon_part;

typedef struct cm_phonon_job {
    const float *qpts;
    const float *rvecs;
    const float *fc;
    const double *inv_smass;
    const double *asr_shift;
    const float *temps;
    float *omega;
    float *pol;
    double *part_thermo; // [nparts, n_temps, 4]
    const bm_condmat_phonon_params *p;
    uint32_t q0;
    uint32_t q1;
    int want_stats;
    cm_phonon_part parts[BM_SME_MAX_THREADS];
} cm_phonon_job;

static void phonon_worker(void *raw, uint32_t pid, uint32_t nparts)
{
    cm_phonon_job *job = (cm_phonon_job *)raw;
    const bm_condmat_phonon_params *p = job->p;
    const uint32_t nm = p->n_atoms * p->dof;
    const uint32_t nr = p->n_rvecs;
    const uint32_t nt = p->n_temps;
    const size_t mm = (size_t)nm * nm;
    const uint32_t total = job->q1 - job->q0;
    const uint32_t a0 = job->q0 + (uint32_t)(((uint64_t)total * pid) / nparts);
    const uint32_t a1 =
        job->q0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / nparts);

    cm_phonon_part st = {0u, 0u, 0.0, 0.0, 0.0, 0.0, 0.0};
    double *th =
        job->part_thermo != NULL ? (job->part_thermo + (size_t)pid * nt * 4u)
                                 : NULL;
    if (th != NULL) memset(th, 0, (size_t)nt * 4u * sizeof(double));

    const int want_q = (job->pol != NULL);
    const double hbar = (double)p->hbar;
    const double kb = (double)p->k_b;

    double ar[32 * 32], ai[32 * 32], qr[32 * 32], qi[32 * 32], d[32];
    double cos_t[128], sin_t[128];

    for (uint32_t q = a0; q < a1; q++) {
        float qx = job->qpts[(size_t)q * 3u + 0u];
        float qy = job->qpts[(size_t)q * 3u + 1u];
        float qz = job->qpts[(size_t)q * 3u + 2u];
        if (!isfinite(qx) || !isfinite(qy) || !isfinite(qz)) {
            st.st |= CM_ST_NONFINITE;
            continue;
        }
        double dqx = (double)qx, dqy = (double)qy, dqz = (double)qz;
        for (uint32_t r = 0u; r < nr; r++) {
            double rx = (double)job->rvecs[(size_t)r * 3u + 0u];
            double ry = (double)job->rvecs[(size_t)r * 3u + 1u];
            double rz = (double)job->rvecs[(size_t)r * 3u + 2u];
            double ang = dqx * rx + dqy * ry + dqz * rz;
            cos_t[r] = cos(ang);
            sin_t[r] = sin(ang);
        }
        for (size_t idx = 0u; idx < mm; idx++) {
            ar[idx] = -job->asr_shift[idx];
            ai[idx] = 0.0;
        }
        for (uint32_t r = 0u; r < nr; r++) {
            double ct = cos_t[r], sn = sin_t[r];
            const float *fr = job->fc + (size_t)r * mm;
            for (size_t idx = 0u; idx < mm; idx++) {
                double fval = (double)fr[idx];
                ar[idx] += ct * fval;
                ai[idx] += sn * fval;
            }
        }
        // Mass-weight & Hermitian symmetrize D_ij = (M_i M_j)^(-1/2) Phi_ij
        double dscale = 0.0;
        for (uint32_t i = 0u; i < nm; i++) {
            double wi = job->inv_smass[i];
            size_t ii = (size_t)i * nm + i;
            ar[ii] *= (wi * wi);
            ai[ii] = 0.0;
            if (fabs(ar[ii]) > dscale) dscale = fabs(ar[ii]);
            for (uint32_t j = i + 1u; j < nm; j++) {
                double wij = wi * job->inv_smass[j];
                size_t ij = (size_t)i * nm + j;
                size_t ji = (size_t)j * nm + i;
                double mr = 0.5 * wij * (ar[ij] + ar[ji]);
                double mi = 0.5 * wij * (ai[ij] - ai[ji]);
                ar[ij] = mr; ai[ij] = mi;
                ar[ji] = mr; ai[ji] = -mi;
                double mag = fabs(mr) + fabs(mi);
                if (mag > dscale) dscale = mag;
            }
        }
        herm_eig_d(nm, ar, ai, d, qr, qi, want_q);

        double zero_thr = 1e-11 * (dscale > 1.0 ? dscale : 1.0);
        float *oo = job->omega + (size_t)q * nm;
        for (uint32_t nu = 0u; nu < nm; nu++) {
            double lam = d[nu];
            double wval;
            if (fabs(lam) <= zero_thr) {
                wval = 0.0;
            } else if (lam > 0.0) {
                wval = sqrt(lam);
            } else {
                wval = -sqrt(-lam);
                st.soft_modes++;
            }
            float wf = (float)wval;
            if (!isfinite(wf)) st.st |= CM_ST_NONFINITE;
            oo[nu] = wf;
            if (job->want_stats) {
                st.tot += (double)wf;
                if (wval > st.aux) st.aux = wval;
                double aw = fabs((double)wf);
                if (aw > st.pk) st.pk = aw;
                ssq_add_d(&st.sc, &st.ss, (double)wf);
            }
            if (th != NULL && wval > 0.0) {
                for (uint32_t t = 0u; t < nt; t++) {
                    bose_einstein_mode_d(wval, hbar, kb, (double)job->temps[t],
                                         &th[4u * t + 0u], &th[4u * t + 1u],
                                         &th[4u * t + 2u], &th[4u * t + 3u]);
                }
            }
        }
        if (job->pol != NULL) {
            float *po = job->pol + (size_t)q * mm * 2u;
            for (uint32_t nu = 0u; nu < nm; nu++) {
                float *pn = po + (size_t)nu * nm * 2u;
                for (uint32_t comp = 0u; comp < nm; comp++) {
                    pn[2u * comp + 0u] = (float)qr[(size_t)comp * nm + nu];
                    pn[2u * comp + 1u] = (float)qi[(size_t)comp * nm + nu];
                }
            }
        }
    }
    job->parts[pid] = st;
}

BM_CONDMAT_HIDDEN bm_status bm_condmat_cpu_phonon_range(
    const float *qpts_in, const float *rvecs_in, const float *fc_in,
    const float *masses_in, const float *temps_in, float *omega_out,
    float *pol_out, double *thermo_sum_out,
    const bm_condmat_phonon_params *params, uint32_t q0, uint32_t q1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *soft_out)
{
    if (q0 >= q1) return BM_OK;
    const uint32_t nm = params->n_atoms * params->dof;
    const size_t mm = (size_t)nm * nm;
    uint32_t vfl = 0u;
    if (!scan_finite_f32(qpts_in + (size_t)q0 * 3u, (size_t)(q1 - q0) * 3u) ||
        !scan_finite_f32(rvecs_in, (size_t)params->n_rvecs * 3u) ||
        !scan_finite_f32(fc_in, (size_t)params->n_rvecs * mm)) {
        vfl |= CM_ST_NONFINITE;
    }
    double inv_smass[32];
    for (uint32_t a = 0u; a < params->n_atoms; a++) {
        float ma = masses_in[a];
        if (!isfinite(ma)) {
            vfl |= CM_ST_NONFINITE;
        } else if (!check_pos_f32(ma) || !check_pos_f32(sqrtf(ma))) {
            vfl |= CM_ST_RANGE;
        } else {
            double ism = 1.0 / sqrt((double)ma);
            for (uint32_t d0 = 0u; d0 < params->dof; d0++) {
                inv_smass[a * params->dof + d0] = ism;
            }
        }
    }
    if (thermo_sum_out != NULL && params->n_temps > 0u) {
        for (uint32_t t = 0u; t < params->n_temps; t++) {
            float tk = temps_in[t];
            if (!isfinite(tk)) {
                vfl |= CM_ST_NONFINITE;
            } else if (!check_pos_f32(tk) ||
                       !check_prod_pos_f32(params->k_b, tk) ||
                       !isfinite(params->hbar / (params->k_b * tk))) {
                vfl |= CM_ST_RANGE;
            }
        }
    }
    bm_status vst = flags_to_status(vfl);
    if (vst != BM_OK) return vst;

    double asr_shift[32 * 32];
    bm_condmat_phonon_asr_shift(fc_in, params->n_atoms, params->dof,
                                params->n_rvecs, (int)params->enforce_asr,
                                asr_shift);

    uint32_t nparts = resolve_threads(params->threads, q1 - q0, 16u);
    int sl_th = -1;
    double *part_th = NULL;
    if (thermo_sum_out != NULL && params->n_temps > 0u) {
        size_t tb = (size_t)nparts * params->n_temps * 4u * sizeof(double);
        part_th = (double *)cm_scratch_alloc(tb, &sl_th);
        if (part_th == NULL) return BM_ERR_MEMORY;
    }

    cm_phonon_job job;
    memset(&job, 0, sizeof job);
    job.qpts = qpts_in;
    job.rvecs = rvecs_in;
    job.fc = fc_in;
    job.inv_smass = inv_smass;
    job.asr_shift = asr_shift;
    job.temps = temps_in;
    job.omega = omega_out;
    job.pol = pol_out;
    job.part_thermo = part_th;
    job.p = params;
    job.q0 = q0;
    job.q1 = q1;
    job.want_stats = (tot_out != NULL) ? 1 : 0;

    cm_pool_run(phonon_worker, &job, nparts);

    uint32_t fl = 0u, soft = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t i = 0u; i < nparts; i++) {
        fl |= job.parts[i].st;
        soft += job.parts[i].soft_modes;
        tot += job.parts[i].tot;
        if (job.parts[i].aux > aux) aux = job.parts[i].aux;
        if (job.parts[i].pk > pk) pk = job.parts[i].pk;
        ssq_merge_d(&sc, &ss, job.parts[i].sc, job.parts[i].ss);
    }
    if (part_th != NULL) {
        if (flags_to_status(fl) == BM_OK) {
            for (uint32_t t = 0u; t < params->n_temps * 4u; t++) {
                double s = 0.0;
                for (uint32_t i = 0u; i < nparts; i++) {
                    s += part_th[(size_t)i * params->n_temps * 4u + t];
                }
                thermo_sum_out[t] = s;
            }
        }
        cm_scratch_free(part_th, sl_th);
    }
    bm_status res = flags_to_status(fl);
    if (res != BM_OK) return res;
    if (tot_out != NULL) *tot_out = tot;
    if (aux_out != NULL) *aux_out = aux;
    if (sc_out != NULL) *sc_out = sc;
    if (ss_out != NULL) *ss_out = ss;
    if (pk_out != NULL) *pk_out = pk;
    if (soft_out != NULL) *soft_out = soft;
    return BM_OK;
}

bm_status bm_cpu_condmat_phonon_f32(
    const float *qpts_in, const float *rvecs_in, const float *fc_in,
    const float *masses_in, const float *temps_in, float *omega_out,
    float *pol_out, float *thermo_out, const bm_condmat_phonon_params *params,
    bm_condmat_info *info)
{
    bm_status st = bm_condmat_phonon_params_check(params);
    if (st != BM_OK) return st;
    if (qpts_in == NULL || rvecs_in == NULL || fc_in == NULL ||
        masses_in == NULL || omega_out == NULL) {
        return BM_ERR_ARG;
    }
    if (thermo_out != NULL && (temps_in == NULL || params->n_temps == 0u)) {
        return BM_ERR_ARG;
    }
    const size_t nq = params->n_qpts;
    const size_t nm = (size_t)params->n_atoms * params->dof;
    const size_t nr = params->n_rvecs;
    const size_t nt = params->n_temps;
    const cm_ptr_range ins[5] = {
        {qpts_in, nq * 3u * sizeof(float)},
        {rvecs_in, nr * 3u * sizeof(float)},
        {fc_in, nr * nm * nm * sizeof(float)},
        {masses_in, (size_t)params->n_atoms * sizeof(float)},
        {temps_in, temps_in != NULL ? nt * sizeof(float) : 0u},
    };
    const cm_ptr_range outs[3] = {
        {omega_out, nq * nm * sizeof(float)},
        {pol_out, pol_out != NULL ? nq * nm * nm * 2u * sizeof(float) : 0u},
        {thermo_out, thermo_out != NULL ? nt * 4u * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 5u)) return BM_ERR_ARG;

    double thermo_sum[BM_CONDMAT_MAX_PHONON_TEMPS * 4u];
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t soft = 0u;
    st = bm_condmat_cpu_phonon_range(
        qpts_in, rvecs_in, fc_in, masses_in, temps_in, omega_out, pol_out,
        thermo_out != NULL ? thermo_sum : NULL, params, 0u, params->n_qpts,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL, info != NULL ? &soft : NULL);
    if (st != BM_OK) return st;
    if (thermo_out != NULL) {
        double inv_nq = 1.0 / (double)nq;
        for (size_t i = 0u; i < nt * 4u; i++) {
            float v = (float)(thermo_sum[i] * inv_nq);
            if (!isfinite(v)) return BM_ERR_NONFINITE;
            thermo_out[i] = v;
        }
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_qpts;
        info->iterations = params->n_rvecs;
        info->counts[0] = soft;
        info->total_value = tot / (double)(nq * nm);
        info->aux_value = aux;
        info->output_rms =
            sc > 0.0 ? sc * sqrt(ss / (double)(nq * nm)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Batched Self-Consistent Bogoliubov-de Gennes (BdG) Solver
// ---------------------------------------------------------------------------

// Small real linear system solver (n <= 5) for Anderson / DIIS mixing.
static int solve_small_real_d(uint32_t n, double a[6][6], double b[6],
                              double x[6])
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t best = k;
        double bm = fabs(a[k][k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            double v = fabs(a[i][k]);
            if (v > bm) {
                bm = v;
                best = i;
            }
        }
        if (!(bm > 1e-24)) return 0;
        if (best != k) {
            for (uint32_t j = k; j < n; j++) {
                double t = a[k][j]; a[k][j] = a[best][j]; a[best][j] = t;
            }
            double tb = b[k]; b[k] = b[best]; b[best] = tb;
        }
        double piv = a[k][k];
        for (uint32_t i = k + 1u; i < n; i++) {
            double fac = a[i][k] / piv;
            for (uint32_t j = k + 1u; j < n; j++) a[i][j] -= fac * a[k][j];
            b[i] -= fac * b[k];
        }
    }
    for (int ii = (int)n - 1; ii >= 0; ii--) {
        uint32_t i = (uint32_t)ii;
        double s = b[i];
        for (uint32_t j = i + 1u; j < n; j++) s -= a[i][j] * x[j];
        x[i] = s / a[i][i];
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static inline double bdg_thermal_factor_d(double en, double bz, double two_kbt,
                                          int zero_temp)
{
    double e_up = en - bz;
    double e_dn = en + bz;
    if (zero_temp) {
        double s1 = e_up > 0.0 ? 1.0 : (e_up < 0.0 ? -1.0 : 0.0);
        double s2 = e_dn > 0.0 ? 1.0 : (e_dn < 0.0 ? -1.0 : 0.0);
        return 0.5 * (s1 + s2);
    }
    double x1 = e_up / two_kbt;
    double x2 = e_dn / two_kbt;
    double t1 = fabs(x1) >= 20.0 ? (x1 > 0.0 ? 1.0 : -1.0) : tanh(x1);
    double t2 = fabs(x2) >= 20.0 ? (x2 > 0.0 ? 1.0 : -1.0) : tanh(x2);
    return 0.5 * (t1 + t2);
}

typedef struct cm_bdg_part {
    uint32_t st;
    uint32_t converged;
    uint32_t max_it;
    double tot;
    double aux;
    double sc;
    double ss;
    double pk;
} cm_bdg_part;

typedef struct cm_bdg_job {
    const double *h0_sym;
    const float *sweeps;
    const double *u_site;
    const float *delta_init;
    float *delta_out;
    float *evals_out;
    float *evecs_out;
    float *metrics_out;
    const bm_condmat_bdg_params *p;
    uint32_t s0;
    uint32_t s1;
    int want_stats;
    cm_bdg_part parts[BM_SME_MAX_THREADS];
} cm_bdg_job;

static void bdg_worker(void *raw, uint32_t pid, uint32_t nparts)
{
    cm_bdg_job *job = (cm_bdg_job *)raw;
    const bm_condmat_bdg_params *p = job->p;
    const uint32_t ns = p->n_sites;
    const uint32_t m = 2u * ns;
    const uint32_t total = job->s1 - job->s0;
    const uint32_t a0 = job->s0 + (uint32_t)(((uint64_t)total * pid) / nparts);
    const uint32_t a1 =
        job->s0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / nparts);

    cm_bdg_part st = {0u, 0u, 0u, 0.0, 0.0, 0.0, 0.0, 0.0};
    const double kb = (double)p->k_b;
    const double beta = (double)p->mix_beta;
    const double tol = (double)p->tol;
    const uint32_t max_it = p->max_iters;
    const uint32_t and_m = p->anderson_m;

    int sl_hq = -1;
    double *hq_buf = (double *)cm_scratch_alloc(2u * (size_t)m * m * sizeof(double), &sl_hq);
    if (hq_buf == NULL) {
        st.st |= CM_ST_MEMORY;
        job->parts[pid] = st;
        return;
    }
    double *h_nambu = hq_buf;
    double *qt_nambu = hq_buf + (size_t)m * m;
    double evals[64], th_vec[64];
    double delta[32], f_delta[32], resid[32];
    double hist_x[5][32], hist_f[5][32], hist_r[5][32];

    for (uint32_t s = a0; s < a1; s++) {
        float t_f = job->sweeps[(size_t)s * 4u + 0u];
        float u_f = job->sweeps[(size_t)s * 4u + 1u];
        float mu_f = job->sweeps[(size_t)s * 4u + 2u];
        float b_f = job->sweeps[(size_t)s * 4u + 3u];
        if (!isfinite(t_f) || !isfinite(u_f) || !isfinite(mu_f) ||
            !isfinite(b_f)) {
            st.st |= CM_ST_NONFINITE;
            continue;
        }
        if (job->delta_init != NULL &&
            !scan_finite_f32(job->delta_init + (size_t)s * ns, ns)) {
            st.st |= CM_ST_NONFINITE;
            continue;
        }
        if (t_f < 0.0f || u_f < 0.0f) {
            st.st |= CM_ST_RANGE;
            continue;
        }
        int zero_temp = (t_f == 0.0f);
        float two_kbt_f = 2.0f * p->k_b * t_f;
        if (!zero_temp &&
            (!check_pos_f32(t_f) || !check_pos_f32(two_kbt_f))) {
            st.st |= CM_ST_RANGE;
            continue;
        }
        double two_kbt = 2.0 * kb * (double)t_f;
        double u_pair = (double)u_f;
        double mu = (double)mu_f;
        double bz = (double)b_f;

        if (job->delta_init != NULL) {
            for (uint32_t i = 0u; i < ns; i++) {
                delta[i] = (double)job->delta_init[(size_t)s * ns + i];
            }
        } else {
            for (uint32_t i = 0u; i < ns; i++) delta[i] = (double)p->delta_init;
        }

        uint32_t hist_cnt = 0u;
        uint32_t it_used = 0u;
        int conv = 0;
        double res_inf = 0.0;

        for (uint32_t it = 0u; it < max_it; it++) {
            it_used = it + 1u;
            // Assemble 2N x 2N real symmetric Nambu matrix
            memset(h_nambu, 0, (size_t)m * m * sizeof(double));
            for (uint32_t i = 0u; i < ns; i++) {
                for (uint32_t j = 0u; j < ns; j++) {
                    double v = job->h0_sym[(size_t)i * ns + j];
                    if (i == j) v -= mu;
                    h_nambu[(size_t)i * m + j] = v;
                    h_nambu[(size_t)(i + ns) * m + (j + ns)] = -v;
                }
                h_nambu[(size_t)i * m + (i + ns)] = delta[i];
                h_nambu[(size_t)(i + ns) * m + i] = delta[i];
            }

            sym_eig_qt_d(m, h_nambu, qt_nambu, evals, 0);

            // Fermi-Dirac gap closure (precompute th[n] once -> 32x fewer tanh() + NEON FMA):
            // Delta_i = (U_i / 2) * sum_{n=0}^{2N-1} u_{ni} v_{ni} * th(E_n)
            for (uint32_t n = 0u; n < m; n++) {
                th_vec[n] = bdg_thermal_factor_d(evals[n], bz, two_kbt, zero_temp);
            }
            memset(f_delta, 0, (size_t)ns * sizeof(double));
            for (uint32_t n = 0u; n < m; n++) {
                double tn = th_vec[n];
                if (tn == 0.0) continue;
                const double *un = qt_nambu + (size_t)n * m;
                const double *vn = un + ns;
                float64x2_t vtn = vdupq_n_f64(tn);
                uint32_t i = 0u;
                for (; i + 2u <= ns; i += 2u) {
                    float64x2_t acc = vld1q_f64(f_delta + i);
                    float64x2_t prod = vmulq_f64(vld1q_f64(un + i), vld1q_f64(vn + i));
                    vst1q_f64(f_delta + i, vfmaq_f64(acc, prod, vtn));
                }
                for (; i < ns; i++) f_delta[i] += (un[i] * vn[i]) * tn;
            }
            res_inf = 0.0;
            for (uint32_t i = 0u; i < ns; i++) {
                double ui_eff = 0.5 * u_pair * job->u_site[i];
                f_delta[i] *= ui_eff;
                resid[i] = f_delta[i] - delta[i];
                double ar = fabs(resid[i]);
                if (ar > res_inf) res_inf = ar;
            }
            if (res_inf <= tol) {
                for (uint32_t i = 0u; i < ns; i++) delta[i] = f_delta[i];
                conv = 1;
                break;
            }
            if (it + 1u == max_it) {
                for (uint32_t i = 0u; i < ns; i++) {
                    delta[i] = (1.0 - beta) * delta[i] + beta * f_delta[i];
                }
                break;
            }

            // Anderson / DIIS update
            if (and_m == 0u) {
                for (uint32_t i = 0u; i < ns; i++) {
                    delta[i] = (1.0 - beta) * delta[i] + beta * f_delta[i];
                }
            } else {
                uint32_t cap = and_m + 1u;
                if (hist_cnt < cap) {
                    uint32_t idx = hist_cnt++;
                    memcpy(hist_x[idx], delta, ns * sizeof(double));
                    memcpy(hist_f[idx], f_delta, ns * sizeof(double));
                    memcpy(hist_r[idx], resid, ns * sizeof(double));
                } else {
                    for (uint32_t h = 0u; h + 1u < cap; h++) {
                        memcpy(hist_x[h], hist_x[h + 1u], ns * sizeof(double));
                        memcpy(hist_f[h], hist_f[h + 1u], ns * sizeof(double));
                        memcpy(hist_r[h], hist_r[h + 1u], ns * sizeof(double));
                    }
                    memcpy(hist_x[cap - 1u], delta, ns * sizeof(double));
                    memcpy(hist_f[cap - 1u], f_delta, ns * sizeof(double));
                    memcpy(hist_r[cap - 1u], resid, ns * sizeof(double));
                }
                int used_diis = 0;
                if (hist_cnt >= 2u) {
                    uint32_t md = hist_cnt - 1u;
                    uint32_t last = md;
                    double mat[6][6], rhs[6], gam[6], sol[6];
                    memset(mat, 0, sizeof mat);
                    memset(rhs, 0, sizeof rhs);
                    double tr_b = 0.0;
                    for (uint32_t a = 0u; a < md; a++) {
                        for (uint32_t b = a; b < md; b++) {
                            double dot = 0.0;
                            for (uint32_t i = 0u; i < ns; i++) {
                                double dra = hist_r[last][i] - hist_r[a][i];
                                double drb = hist_r[last][i] - hist_r[b][i];
                                dot += dra * drb;
                            }
                            mat[a][b] = dot;
                            mat[b][a] = dot;
                        }
                        double rd = 0.0;
                        for (uint32_t i = 0u; i < ns; i++) {
                            rd += (hist_r[last][i] - hist_r[a][i]) * hist_r[last][i];
                        }
                        rhs[a] = rd;
                        tr_b += mat[a][a];
                    }
                    double reg = 1e-5 * (tr_b / (double)md) + 1e-16;
                    for (uint32_t a = 0u; a < md; a++) mat[a][a] += reg;
                    if (solve_small_real_d(md, mat, rhs, gam)) {
                        double sum_g = 0.0, sol_l1 = 0.0;
                        for (uint32_t a = 0u; a < md; a++) {
                            sol[a] = gam[a];
                            sum_g += gam[a];
                            sol_l1 += fabs(gam[a]);
                        }
                        sol[last] = 1.0 - sum_g;
                        sol_l1 += fabs(sol[last]);
                        double cand[32];
                        double d_bound = 0.0;
                        int all_pos = 1;
                        for (uint32_t i = 0u; i < ns; i++) {
                            double ax = fabs(delta[i]);
                            double af = fabs(f_delta[i]);
                            if (ax > d_bound) d_bound = ax;
                            if (af > d_bound) d_bound = af;
                            if (!(delta[i] > 0.0 && f_delta[i] > 0.0)) all_pos = 0;
                        }
                        double lim = 10.0 * d_bound + 1.0;
                        int ok = (sol_l1 <= 10.0);
                        for (uint32_t i = 0u; ok && i < ns; i++) {
                            double xbar = hist_x[last][i], fbar = hist_f[last][i];
                            for (uint32_t a = 0u; a < md; a++) {
                                xbar -= gam[a] * (hist_x[last][i] - hist_x[a][i]);
                                fbar -= gam[a] * (hist_f[last][i] - hist_f[a][i]);
                            }
                            cand[i] = (1.0 - beta) * xbar + beta * fbar;
                            if (!isfinite(cand[i]) || fabs(cand[i]) > lim ||
                                (all_pos && cand[i] <= 0.0)) {
                                ok = 0;
                                break;
                            }
                        }
                        if (ok) {
                            memcpy(delta, cand, ns * sizeof(double));
                            used_diis = 1;
                        }
                    }
                }
                if (!used_diis) {
                    for (uint32_t i = 0u; i < ns; i++) {
                        delta[i] = (1.0 - beta) * delta[i] + beta * f_delta[i];
                    }
                }
            }
        }

        // If evals_out or evecs_out requested: re-diagonalize if !conv, or just
        // sort the already-computed eigenpairs once!
        if (job->evals_out != NULL || job->evecs_out != NULL) {
            if (!conv) {
                memset(h_nambu, 0, (size_t)m * m * sizeof(double));
                for (uint32_t i = 0u; i < ns; i++) {
                    for (uint32_t j = 0u; j < ns; j++) {
                        double v = job->h0_sym[(size_t)i * ns + j];
                        if (i == j) v -= mu;
                        h_nambu[(size_t)i * m + j] = v;
                        h_nambu[(size_t)(i + ns) * m + (j + ns)] = -v;
                    }
                    h_nambu[(size_t)i * m + (i + ns)] = delta[i];
                    h_nambu[(size_t)(i + ns) * m + i] = delta[i];
                }
                sym_eig_qt_d(m, h_nambu, qt_nambu, evals, 1);
            } else {
                sym_eig_sort_qt_d(m, qt_nambu, evals);
            }
        }

        float *dout = job->delta_out + (size_t)s * ns;
        double mean_abs = 0.0;
        for (uint32_t i = 0u; i < ns; i++) {
            float df = (float)delta[i];
            if (!isfinite(df)) st.st |= CM_ST_NONFINITE;
            dout[i] = df;
            mean_abs += fabs((double)df);
            if (job->want_stats) {
                double ad = fabs((double)df);
                if (ad > st.pk) st.pk = ad;
                ssq_add_d(&st.sc, &st.ss, (double)df);
            }
        }
        mean_abs /= (double)ns;
        if (job->evals_out != NULL) {
            float *eo = job->evals_out + (size_t)s * m;
            for (uint32_t n = 0u; n < m; n++) {
                float evf = (float)evals[n];
                if (!isfinite(evf)) st.st |= CM_ST_NONFINITE;
                eo[n] = evf;
            }
        }
        if (job->evecs_out != NULL) {
            float *vo = job->evecs_out + (size_t)s * m * m;
            // qt_nambu is already eigenstate-major [eigenstate n, comp row]!
            for (size_t idx = 0u; idx < (size_t)m * m; idx++) {
                float vof = (float)qt_nambu[idx];
                if (!isfinite(vof)) st.st |= CM_ST_NONFINITE;
                vo[idx] = vof;
            }
        }
        if (job->metrics_out != NULL) {
            float *mo = job->metrics_out + (size_t)s * 4u;
            float m0 = (float)mean_abs;
            float m1 = (float)res_inf;
            if (!isfinite(m0) || !isfinite(m1)) st.st |= CM_ST_NONFINITE;
            mo[0] = m0;
            mo[1] = m1;
            mo[2] = (float)it_used;
            mo[3] = conv ? 1.0f : 0.0f;
        }
        if (conv) st.converged++;
        if (it_used > st.max_it) st.max_it = it_used;
        if (job->want_stats) {
            st.tot += mean_abs;
            st.aux += res_inf;
        }
    }
    cm_scratch_free(hq_buf, sl_hq);
    job->parts[pid] = st;
}

BM_CONDMAT_HIDDEN bm_status bm_condmat_cpu_bdg_range(
    const float *h0_in, const float *sweeps_in, const float *u_site_in,
    const float *delta_init_in, float *delta_out, float *evals_out,
    float *evecs_out, float *metrics_out, const bm_condmat_bdg_params *params,
    uint32_t s0, uint32_t s1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out, uint32_t *conv_out, uint32_t *max_it_out)
{
    if (s0 >= s1) return BM_OK;
    const uint32_t ns = params->n_sites;
    uint32_t vfl = 0u;
    if (!scan_finite_f32(h0_in, (size_t)ns * ns) ||
        !scan_finite_f32(sweeps_in + (size_t)s0 * 4u, (size_t)(s1 - s0) * 4u) ||
        (delta_init_in != NULL &&
         !scan_finite_f32(delta_init_in + (size_t)s0 * ns,
                          (size_t)(s1 - s0) * ns))) {
        vfl |= CM_ST_NONFINITE;
    }
    double u_site[32];
    for (uint32_t i = 0u; i < ns; i++) {
        if (u_site_in != NULL) {
            float w = u_site_in[i];
            if (!isfinite(w)) vfl |= CM_ST_NONFINITE;
            else if (w < 0.0f) vfl |= CM_ST_RANGE;
            u_site[i] = (double)w;
        } else {
            u_site[i] = 1.0;
        }
    }
    bm_status vst = flags_to_status(vfl);
    if (vst != BM_OK) return vst;

    double h0_sym[32 * 32];
    for (uint32_t i = 0u; i < ns; i++) {
        h0_sym[(size_t)i * ns + i] = (double)h0_in[(size_t)i * ns + i];
        for (uint32_t j = i + 1u; j < ns; j++) {
            double v = 0.5 * ((double)h0_in[(size_t)i * ns + j] +
                              (double)h0_in[(size_t)j * ns + i]);
            h0_sym[(size_t)i * ns + j] = v;
            h0_sym[(size_t)j * ns + i] = v;
        }
    }

    cm_bdg_job job;
    memset(&job, 0, sizeof job);
    job.h0_sym = h0_sym;
    job.sweeps = sweeps_in;
    job.u_site = u_site;
    job.delta_init = delta_init_in;
    job.delta_out = delta_out;
    job.evals_out = evals_out;
    job.evecs_out = evecs_out;
    job.metrics_out = metrics_out;
    job.p = params;
    job.s0 = s0;
    job.s1 = s1;
    job.want_stats = (tot_out != NULL) ? 1 : 0;

    uint32_t nparts = resolve_threads(params->threads, s1 - s0, 2u);
    cm_pool_run(bdg_worker, &job, nparts);

    uint32_t fl = 0u, conv = 0u, mit = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t i = 0u; i < nparts; i++) {
        fl |= job.parts[i].st;
        conv += job.parts[i].converged;
        if (job.parts[i].max_it > mit) mit = job.parts[i].max_it;
        tot += job.parts[i].tot;
        aux += job.parts[i].aux;
        if (job.parts[i].pk > pk) pk = job.parts[i].pk;
        ssq_merge_d(&sc, &ss, job.parts[i].sc, job.parts[i].ss);
    }
    bm_status res = flags_to_status(fl);
    if (res != BM_OK) return res;
    if (tot_out != NULL) *tot_out = tot;
    if (aux_out != NULL) *aux_out = aux;
    if (sc_out != NULL) *sc_out = sc;
    if (ss_out != NULL) *ss_out = ss;
    if (pk_out != NULL) *pk_out = pk;
    if (conv_out != NULL) *conv_out = conv;
    if (max_it_out != NULL) *max_it_out = mit;
    return BM_OK;
}

bm_status bm_cpu_condmat_bdg_f32(
    const float *h0_in, const float *sweeps_in, const float *u_site_in,
    const float *delta_init_in, float *delta_out, float *evals_out,
    float *evecs_out, float *metrics_out, const bm_condmat_bdg_params *params,
    bm_condmat_info *info)
{
    bm_status st = bm_condmat_bdg_params_check(params);
    if (st != BM_OK) return st;
    if (h0_in == NULL || sweeps_in == NULL || delta_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t b = params->n_sweeps;
    const size_t ns = params->n_sites;
    const size_t m = 2u * ns;
    const cm_ptr_range ins[4] = {
        {h0_in, ns * ns * sizeof(float)},
        {sweeps_in, b * 4u * sizeof(float)},
        {u_site_in, u_site_in != NULL ? ns * sizeof(float) : 0u},
        {delta_init_in, delta_init_in != NULL ? b * ns * sizeof(float) : 0u},
    };
    const cm_ptr_range outs[4] = {
        {delta_out, b * ns * sizeof(float)},
        {evals_out, evals_out != NULL ? b * m * sizeof(float) : 0u},
        {evecs_out, evecs_out != NULL ? b * m * m * sizeof(float) : 0u},
        {metrics_out, metrics_out != NULL ? b * 4u * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t conv = 0u, mit = 0u;
    st = bm_condmat_cpu_bdg_range(
        h0_in, sweeps_in, u_site_in, delta_init_in, delta_out, evals_out,
        evecs_out, metrics_out, params, 0u, params->n_sweeps,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL, info != NULL ? &conv : NULL,
        info != NULL ? &mit : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_sweeps;
        info->iterations = mit;
        info->counts[0] = conv;
        info->total_value = tot / (double)b;
        info->aux_value = aux / (double)b;
        info->output_rms =
            sc > 0.0 ? sc * sqrt(ss / (double)(b * ns)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}
