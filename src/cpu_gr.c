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

#include <baremetal/gr.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Numerical Relativity & Gravitational-Wave
// Astrophysics engine. Emits zero SVE instructions outside streaming mode and
// makes zero Apple compute framework calls.

#define GR_HIDDEN __attribute__((visibility("hidden")))
#define GR_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define GR_ST_NONFINITE 1u
#define GR_ST_RANGE 2u
#define GR_ST_MEMORY 4u
#define GR_PI 3.14159265358979323846264338327950288
#define GR_TWO_PI 6.28318530717958647692528676655900577
#define GR_FOUR_PI 12.56637061435917295385057353311801154
#define GR_EULER_GAMMA 0.57721566490153286060651209008240243

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_gr_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_gr_pcores = 1u;

static void detect_gr_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_GR_MAX_THREADS) cores = BM_GR_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_gr_pcores = cores;
}

GR_HIDDEN uint32_t bm_gr_pcores(void)
{
    pthread_once(&g_gr_pcores_once, detect_gr_pcores);
    return g_gr_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_gr_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define GR_TLS_SLOTS 16u

typedef struct gr_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} gr_tls_slot;

typedef struct gr_tls_pool {
    gr_tls_slot slots[GR_TLS_SLOTS];
} gr_tls_pool;

static pthread_once_t g_gr_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_gr_tls_key;

static void gr_tls_destroy(void *p)
{
    gr_tls_pool *tp = (gr_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < GR_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void gr_tls_key_init(void)
{
    pthread_key_create(&g_gr_tls_key, gr_tls_destroy);
}

static void *gr_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_gr_tls_once, gr_tls_key_init);
        gr_tls_pool *tp = (gr_tls_pool *)pthread_getspecific(g_gr_tls_key);
        if (tp == NULL) {
            tp = (gr_tls_pool *)calloc(1u, sizeof(gr_tls_pool));
            if (tp != NULL) pthread_setspecific(g_gr_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < GR_TLS_SLOTS; i++) {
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

static void gr_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < GR_TLS_SLOTS) {
        gr_tls_pool *tp = (gr_tls_pool *)pthread_getspecific(g_gr_tls_key);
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

typedef struct gr_ptr_range {
    const void *ptr;
    size_t len;
} gr_ptr_range;

static inline int ptr_ranges_overlap(gr_ptr_range a, gr_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const gr_ptr_range *outs, size_t n_outs,
                              const gr_ptr_range *ins, size_t n_ins)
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

static inline int is_pow2_u32(uint32_t n)
{
    return n > 0u && (n & (n - 1u)) == 0u;
}

static inline bm_status flags_to_status(uint32_t fl)
{
    if ((fl & GR_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & GR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & GR_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

static int gr_all_finite_f32(const float *a, size_t n)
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

// ---------------------------------------------------------------------------
// Analytical Helpers, Defaults & Parameter Checks (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

double bm_gr_kerr_isco(double mass, double spin, uint32_t retrograde)
{
    if (!isfinite(mass) || !isfinite(spin) || !(mass > 0.0) || spin < 0.0 ||
        spin > mass) {
        return NAN;
    }
    double chi = spin / mass;
    if (chi > 1.0) chi = 1.0;
    double omc2 = 1.0 - chi * chi;
    double z1 = 1.0 + cbrt(omc2) * (cbrt(1.0 + chi) + cbrt(1.0 - chi));
    double z2 = sqrt(3.0 * chi * chi + z1 * z1);
    double arg = (3.0 - z1) * (3.0 + z1 + 2.0 * z2);
    double root = arg > 0.0 ? sqrt(arg) : 0.0;
    return mass * (3.0 + z2 + (retrograde != 0u ? root : -root));
}

bm_gr_kerr_ray_params bm_gr_kerr_ray_params_default(
    uint32_t n_rays, uint32_t n_steps, float mass, float spin, float r_obs,
    float theta_obs)
{
    bm_gr_kerr_ray_params p;
    memset(&p, 0, sizeof p);
    p.n_rays = n_rays;
    p.n_steps = n_steps;
    p.mass = mass;
    p.spin = spin;
    p.r_obs = r_obs;
    p.theta_obs = theta_obs;
    p.r_disk_in = 0.0f;
    p.r_disk_out = 20.0f * mass;
    p.r_escape = r_obs * 1.05f;
    p.step_size = 0.06f;
    p.retrograde = 0u;
    return p;
}

bm_gr_bssn_params bm_gr_bssn_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dx,
    float dt)
{
    bm_gr_bssn_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.nz = nz;
    p.n_steps = n_steps;
    p.bc = BM_GR_BSSN_BC_PERIODIC;
    p.dx = dx;
    p.dy = dx;
    p.dz = dx;
    p.dt = dt;
    p.eta = 1.0f;
    p.ko_sigma = 0.02f;
    return p;
}

bm_gr_pn_waveform_params bm_gr_pn_waveform_params_default(
    uint32_t n_templates, uint32_t n_samples, float dt)
{
    bm_gr_pn_waveform_params p;
    memset(&p, 0, sizeof p);
    p.n_templates = n_templates;
    p.n_samples = n_samples;
    p.pn_order = BM_GR_MAX_PN_ORDER;
    p.n_substeps = 1u;
    p.dt = dt;
    p.x_isco = 1.0f / 6.0f;
    return p;
}

bm_gr_matched_filter_params bm_gr_matched_filter_params_default(
    uint32_t n_templates, uint32_t n_fft, uint32_t k_min, uint32_t k_max,
    uint32_t n_chisq_bins, float df)
{
    bm_gr_matched_filter_params p;
    memset(&p, 0, sizeof p);
    p.n_templates = n_templates;
    p.n_fft = n_fft;
    p.k_min = k_min;
    p.k_max = k_max;
    p.n_chisq_bins = n_chisq_bins;
    p.df = df;
    return p;
}

bm_gr_tov_params bm_gr_tov_params_default(
    uint32_t n_stars, uint32_t n_steps, float dr, float eos_k, float eos_gamma)
{
    bm_gr_tov_params p;
    memset(&p, 0, sizeof p);
    p.n_stars = n_stars;
    p.n_steps = n_steps;
    p.eos_mode = BM_GR_EOS_POLYTROPE;
    p.n_eos_segs = 1u;
    p.dr = dr;
    p.eos_k[0] = eos_k;
    p.eos_gamma[0] = eos_gamma;
    p.eos_rho_div[0] = 0.0f;
    return p;
}

bm_gr_hydro_params bm_gr_hydro_params_default(
    uint32_t nx, uint32_t ny, uint32_t n_steps, float dx, float dt,
    float gamma_eos)
{
    bm_gr_hydro_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny == 0u ? 1u : ny;
    p.n_steps = n_steps;
    p.op = BM_GR_HYDRO_EVOLVE;
    p.bc = BM_GR_HYDRO_BC_OUTFLOW;
    p.dx = dx;
    p.dy = dx;
    p.dt = dt;
    p.gamma_eos = gamma_eos;
    p.rho_floor = 1e-10f;
    p.p_floor = 1e-10f;
    return p;
}

bm_status bm_gr_kerr_ray_params_check(const bm_gr_kerr_ray_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->mass) || !isfinite(p->spin) || !isfinite(p->r_obs) ||
        !isfinite(p->theta_obs) || !isfinite(p->r_disk_in) ||
        !isfinite(p->r_disk_out) || !isfinite(p->r_escape) ||
        !isfinite(p->step_size)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_GR_MAX_THREADS ||
        p->retrograde > 1u) {
        return BM_ERR_ARG;
    }
    if (p->n_rays == 0u || p->n_steps == 0u ||
        p->n_steps > BM_GR_MAX_KERR_STEPS) {
        return BM_ERR_RANGE;
    }
    if (!(p->mass > 0.0f) || p->spin < 0.0f ||
        (double)p->spin > 0.9980001 * (double)p->mass ||
        !(p->step_size > 0.0f) || p->step_size > 0.5f) {
        return BM_ERR_RANGE;
    }
    double m = (double)p->mass, a = (double)p->spin;
    double rp = m + sqrt(fmax(0.0, m * m - a * a));
    if ((double)p->r_obs <= 1.1 * rp || (double)p->r_escape < (double)p->r_obs ||
        (double)p->theta_obs < 0.01 || (double)p->theta_obs > GR_PI - 0.01) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(1.0f / p->r_obs) || !isfinite(1.0f / p->r_escape) ||
        !isfinite(p->mass * p->mass) || !isfinite(p->spin * p->spin)) {
        return BM_ERR_RANGE;
    }
    if (p->r_disk_in < 0.0f || p->r_disk_out < 0.0f) return BM_ERR_RANGE;
    if (p->r_disk_out > 0.0f) {
        double isco = bm_gr_kerr_isco(m, a, p->retrograde);
        double rin = p->r_disk_in > 0.0f ? (double)p->r_disk_in : isco;
        if (rin < isco * (1.0 - 1e-5) || (double)p->r_disk_out <= rin) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t out_bytes = (uint64_t)p->n_rays * 8ull * sizeof(float);
    if (out_bytes > GR_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_gr_bssn_params_check(const bm_gr_bssn_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->dz) ||
        !isfinite(p->dt) || !isfinite(p->eta) || !isfinite(p->ko_sigma)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_GR_MAX_THREADS ||
        (p->bc != BM_GR_BSSN_BC_PERIODIC &&
         p->bc != BM_GR_BSSN_BC_SOMMERFELD)) {
        return BM_ERR_ARG;
    }
    if (p->nx < 8u || p->nx > BM_GR_MAX_BSSN_DIM || p->ny < 8u ||
        p->ny > BM_GR_MAX_BSSN_DIM || p->nz < 8u ||
        p->nz > BM_GR_MAX_BSSN_DIM || p->n_steps == 0u ||
        p->n_steps > 1000u) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || !(p->dz > 0.0f) ||
        !(p->dt > 0.0f) || p->eta < 0.0f || p->ko_sigma < 0.0f ||
        p->ko_sigma > 1.0f) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(1.0f / (12.0f * p->dx)) ||
        !isfinite(1.0f / (12.0f * p->dy)) ||
        !isfinite(1.0f / (12.0f * p->dz)) ||
        !isfinite(1.0f / (12.0f * p->dx * p->dx)) ||
        !isfinite(1.0f / (12.0f * p->dy * p->dy)) ||
        !isfinite(1.0f / (12.0f * p->dz * p->dz)) ||
        !isfinite(1.0f / (144.0f * p->dx * p->dy)) ||
        !isfinite(1.0f / (144.0f * p->dx * p->dz)) ||
        !isfinite(1.0f / (144.0f * p->dy * p->dz)) ||
        !isfinite(1.0f / (16.0f * p->dx)) ||
        !isfinite(1.0f / (16.0f * p->dy)) ||
        !isfinite(1.0f / (16.0f * p->dz))) {
        return BM_ERR_RANGE;
    }
    uint64_t n = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (n * (uint64_t)BM_GR_BSSN_FIELDS * sizeof(float) > GR_MAX_RAM_BYTES / 4u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gr_pn_waveform_params_check(const bm_gr_pn_waveform_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dt) || !isfinite(p->x_isco)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_GR_MAX_THREADS) return BM_ERR_ARG;
    if (p->n_templates == 0u || p->n_samples < 2u ||
        p->pn_order > BM_GR_MAX_PN_ORDER || p->n_substeps == 0u ||
        p->n_substeps > BM_GR_MAX_PN_SUBSTEPS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dt > 0.0f) || !(p->x_isco > 0.0f) || p->x_isco > 0.5f) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes =
        (uint64_t)p->n_templates * (uint64_t)p->n_samples * sizeof(float);
    if (bytes > GR_MAX_RAM_BYTES / 4u) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_gr_matched_filter_params_check(
    const bm_gr_matched_filter_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->df)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_GR_MAX_THREADS) return BM_ERR_ARG;
    if (p->n_templates == 0u || !is_pow2_u32(p->n_fft) || p->n_fft < 64u ||
        p->n_fft > BM_GR_MAX_MF_NFFT) {
        return BM_ERR_RANGE;
    }
    if (p->k_min < 1u || p->k_max < p->k_min ||
        p->k_max > (p->n_fft >> 1u) - 1u) {
        return BM_ERR_RANGE;
    }
    if (p->n_chisq_bins == 1u || p->n_chisq_bins > BM_GR_MAX_MF_CHISQ_BINS ||
        !(p->df > 0.0f)) {
        return BM_ERR_RANGE;
    }
    uint64_t half_c = (uint64_t)(p->n_fft >> 1u) + 1ull;
    uint64_t in_bytes = (uint64_t)p->n_templates * half_c * 2ull * sizeof(float);
    if (in_bytes > GR_MAX_RAM_BYTES / 2u) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_gr_tov_params_check(const bm_gr_tov_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dr)) return BM_ERR_NONFINITE;
    uint32_t ns = p->n_eos_segs;
    if (ns > BM_GR_MAX_TOV_EOS_SEGS) ns = BM_GR_MAX_TOV_EOS_SEGS;
    for (uint32_t i = 0u; i < ns; i++) {
        if (!isfinite(p->eos_k[i]) || !isfinite(p->eos_gamma[i]) ||
            !isfinite(p->eos_rho_div[i])) {
            return BM_ERR_NONFINITE;
        }
    }
    if (p->flags != 0u || p->threads > BM_GR_MAX_THREADS ||
        (p->eos_mode != BM_GR_EOS_POLYTROPE &&
         p->eos_mode != BM_GR_EOS_INCOMPRESSIBLE)) {
        return BM_ERR_ARG;
    }
    if (p->n_stars == 0u || p->n_steps < 16u ||
        p->n_steps > BM_GR_MAX_TOV_STEPS || !(p->dr > 0.0f) ||
        p->n_eos_segs == 0u || p->n_eos_segs > BM_GR_MAX_TOV_EOS_SEGS) {
        return BM_ERR_RANGE;
    }
    if (p->eos_mode == BM_GR_EOS_INCOMPRESSIBLE) {
        if (p->n_eos_segs != 1u || !(p->eos_k[0] > 0.0f)) return BM_ERR_RANGE;
    } else {
        double a_off_chk = 0.0;
        for (uint32_t i = 0u; i < p->n_eos_segs; i++) {
            if (!(p->eos_k[i] > 0.0f) || !(p->eos_gamma[i] > 1.05f) ||
                p->eos_gamma[i] > 6.0f || p->eos_rho_div[i] < 0.0f) {
                return BM_ERR_RANGE;
            }
            if (i > 0u) {
                if (!(p->eos_rho_div[i] > p->eos_rho_div[i - 1u])) {
                    return BM_ERR_RANGE;
                }
                double rt = (double)p->eos_rho_div[i];
                double kp = (double)p->eos_k[i - 1u];
                double gp = (double)p->eos_gamma[i - 1u];
                double kc = (double)p->eos_k[i];
                double gc = (double)p->eos_gamma[i];
                double pt = kp * pow(rt, gp);
                a_off_chk += (kp / (gp - 1.0)) * pow(rt, gp - 1.0) -
                             (kc / (gc - 1.0)) * pow(rt, gc - 1.0);
                if (!isfinite((float)pt) || !((float)pt > 0.0f) ||
                    !isfinite((float)a_off_chk)) {
                    return BM_ERR_RANGE;
                }
            }
        }
    }
    uint64_t out_bytes = (uint64_t)p->n_stars * 8ull * sizeof(float);
    if (out_bytes > GR_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_gr_hydro_params_check(const bm_gr_hydro_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->dt) ||
        !isfinite(p->gamma_eos) || !isfinite(p->rho_floor) ||
        !isfinite(p->p_floor)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_GR_MAX_THREADS ||
        (p->op != BM_GR_HYDRO_EVOLVE && p->op != BM_GR_HYDRO_C2P_ONLY) ||
        (p->bc != BM_GR_HYDRO_BC_OUTFLOW && p->bc != BM_GR_HYDRO_BC_PERIODIC &&
         p->bc != BM_GR_HYDRO_BC_REFLECT)) {
        return BM_ERR_ARG;
    }
    if (p->nx < 4u || p->nx > BM_GR_MAX_HYDRO_DIM ||
        (p->ny != 1u && (p->ny < 4u || p->ny > BM_GR_MAX_HYDRO_DIM))) {
        return BM_ERR_RANGE;
    }
    if (p->op == BM_GR_HYDRO_EVOLVE) {
        if (p->n_steps == 0u || p->n_steps > 10000u) return BM_ERR_RANGE;
    } else if (p->n_steps > 10000u) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || !(p->dt > 0.0f) ||
        !(p->gamma_eos > 1.0f) || p->gamma_eos > 3.0f ||
        !(p->rho_floor > 0.0f) || !(p->p_floor > 0.0f)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(1.0f / p->dx) || !isfinite(1.0f / p->dy) ||
        !isfinite(p->dx * (p->ny > 1u ? p->dy : 1.0f))) {
        return BM_ERR_RANGE;
    }
    uint64_t n = (uint64_t)p->nx * (uint64_t)p->ny;
    if (n * 9ull * sizeof(float) > GR_MAX_RAM_BYTES / 2u) return BM_ERR_RANGE;
    return BM_OK;
}

// ===========================================================================
// PILLAR 1: Kerr Black-Hole Null Geodesic Ray-Tracing & Disk Imaging
// ===========================================================================

static inline float kerr_dphi_dmino_u(float u, float mu, float m, float a,
                                      float a2, float lz)
{
    float del_u = 1.0f + u * fmaf(a2, u, -2.0f * m);
    float d_safe = del_u > 1e-5f ? del_u : 1e-5f;
    float t1 = (a * u * fmaf(-a * lz, u, 2.0f * m)) / d_safe;
    float s2 = fmaf(-mu, mu, 1.0f);
    float t2 = lz == 0.0f ? 0.0f : (lz / (s2 > 1e-12f ? s2 : 1e-12f));
    return t1 + t2;
}

static inline float hermite_eval(float y0, float m0, float y1, float m1,
                                 float t)
{
    float t2 = t * t;
    float t3 = t2 * t;
    float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
    float h10 = t3 - 2.0f * t2 + t;
    float h01 = -2.0f * t3 + 3.0f * t2;
    float h11 = t3 - t2;
    return h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1;
}

static inline float hermite_deriv(float y0, float m0, float y1, float m1,
                                  float t)
{
    float t2 = t * t;
    return (6.0f * t2 - 6.0f * t) * y0 + (3.0f * t2 - 4.0f * t + 1.0f) * m0 +
           (-6.0f * t2 + 6.0f * t) * y1 + (3.0f * t2 - 2.0f * t) * m1;
}

static inline float hermite_root(float y0, float m0, float y1, float m1,
                                 float target)
{
    float denom = y1 - y0;
    float t = fabsf(denom) > 1e-30f ? (target - y0) / denom : 0.5f;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    for (int it = 0; it < 3; it++) {
        float f = hermite_eval(y0, m0, y1, m1, t) - target;
        float df = hermite_deriv(y0, m0, y1, m1, t);
        if (fabsf(df) > 1e-20f) {
            float nt = t - f / df;
            if (nt >= 0.0f && nt <= 1.0f) t = nt;
        }
    }
    return t;
}

static inline uint32_t kerr_trace_one(float alpha, float beta,
                                      const bm_gr_kerr_ray_params *p,
                                      float sin_th, float cos_th, float r_cap,
                                      float r_isco, float r_din, float r_dout,
                                      float *out8, uint32_t *st_out)
{
    if (!isfinite(alpha) || !isfinite(beta)) return GR_ST_NONFINITE;

    const float m = p->mass;
    const float a = p->spin;
    const float a2 = a * a;
    const float u0 = 1.0f / p->r_obs;
    const float u_esc = 1.0f / p->r_escape;
    const float u_cap = 1.0f / r_cap;
    const float ds = p->step_size;
    const float s_orb = p->retrograde != 0u ? -1.0f : 1.0f;
    const float sqrt_m = sqrtf(m);
    const float m2 = m * m;

    float lz = -alpha * sin_th;
    float q = fmaf(beta, beta, cos_th * cos_th * fmaf(alpha, alpha, -a2));
    float ap = alpha + a * sin_th;
    float K = fmaf(ap, ap, beta * beta);
    float Au = a * (a - lz);
    float p_u0 = fmaf(Au, u0 * u0, 1.0f);
    float del_u0 = 1.0f + u0 * fmaf(a2, u0, -2.0f * m);
    float U0 = fmaf(p_u0, p_u0, -K * u0 * u0 * del_u0);
    if (!isfinite(U0)) return GR_ST_NONFINITE;
    if (U0 < 0.0f) return GR_ST_RANGE;

    float u = u0;
    float vu = sqrtf(U0); // inward ray: dr/dlambda < 0 <=> du/dlambda > 0
    float mu = cos_th;
    float vmu = beta * sin_th;
    float phi = 0.0f;
    float c2 = a2 - q - lz * lz;
    float a2_2 = 2.0f * a2;
    float h_base = ds / sqrtf(K + 4.0f * m2);

    uint32_t status = BM_GR_RAY_MAXSTEPS;
    float redshift = 0.0f;
    float intensity = 0.0f;

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        float u_prev = u, vu_prev = vu, mu_prev = mu, vmu_prev = vmu,
              phi_prev = phi;
        float h = h_base / (1.0f + m * u);
        float h_half = 0.5f * h;

        // Stage 1
        float ku1 = vu;
        float kvu1 = u * (2.0f * Au * fmaf(Au, u * u, 1.0f) - K +
                          u * fmaf(-a2_2 * K, u, 3.0f * m * K));
        float km1 = vmu;
        float kvm1 = mu * fmaf(-a2_2, mu * mu, c2);
        float kp1 = kerr_dphi_dmino_u(u, mu, m, a, a2, lz);

        // Stage 2
        float u2 = fmaf(h_half, ku1, u);
        float vu2 = fmaf(h_half, kvu1, vu);
        float mu2 = fmaf(h_half, km1, mu);
        float vmu2 = fmaf(h_half, kvm1, vmu);
        float ku2 = vu2;
        float kvu2 = u2 * (2.0f * Au * fmaf(Au, u2 * u2, 1.0f) - K +
                           u2 * fmaf(-a2_2 * K, u2, 3.0f * m * K));
        float km2 = vmu2;
        float kvm2 = mu2 * fmaf(-a2_2, mu2 * mu2, c2);
        float kp2 = kerr_dphi_dmino_u(u2, mu2, m, a, a2, lz);

        // Stage 3
        float u3 = fmaf(h_half, ku2, u);
        float vu3 = fmaf(h_half, kvu2, vu);
        float mu3 = fmaf(h_half, km2, mu);
        float vmu3 = fmaf(h_half, kvm2, vmu);
        float ku3 = vu3;
        float kvu3 = u3 * (2.0f * Au * fmaf(Au, u3 * u3, 1.0f) - K +
                           u3 * fmaf(-a2_2 * K, u3, 3.0f * m * K));
        float km3 = vmu3;
        float kvm3 = mu3 * fmaf(-a2_2, mu3 * mu3, c2);
        float kp3 = kerr_dphi_dmino_u(u3, mu3, m, a, a2, lz);

        // Stage 4
        float u4 = fmaf(h, ku3, u);
        float vu4 = fmaf(h, kvu3, vu);
        float mu4 = fmaf(h, km3, mu);
        float vmu4 = fmaf(h, kvm3, vmu);
        float ku4 = vu4;
        float kvu4 = u4 * (2.0f * Au * fmaf(Au, u4 * u4, 1.0f) - K +
                           u4 * fmaf(-a2_2 * K, u4, 3.0f * m * K));
        float km4 = vmu4;
        float kvm4 = mu4 * fmaf(-a2_2, mu4 * mu4, c2);
        float kp4 = kerr_dphi_dmino_u(u4, mu4, m, a, a2, lz);

        float h6 = h * (1.0f / 6.0f);
        u = fmaf(h6, ku1 + 2.0f * (ku2 + ku3) + ku4, u);
        vu = fmaf(h6, kvu1 + 2.0f * (kvu2 + kvu3) + kvu4, vu);
        mu = fmaf(h6, km1 + 2.0f * (km2 + km3) + km4, mu);
        vmu = fmaf(h6, kvm1 + 2.0f * (kvm2 + kvm3) + kvm4, vmu);
        phi = fmaf(h6, kp1 + 2.0f * (kp2 + kp3) + kp4, phi);

        if (!isfinite(u) || !isfinite(vu) || !isfinite(mu) || !isfinite(vmu) ||
            !isfinite(phi)) {
            return GR_ST_NONFINITE;
        }

        // Check equatorial thin-disk crossing before capture/escape
        if (r_dout > 0.0f && ((mu_prev > 0.0f && mu <= 0.0f) ||
                              (mu_prev < 0.0f && mu >= 0.0f))) {
            float tc = hermite_root(mu_prev, h * vmu_prev, mu, h * vmu, 0.0f);
            float uc = hermite_eval(u_prev, h * vu_prev, u, h * vu, tc);
            if (uc > 1e-12f) {
                float rc = 1.0f / uc;
                if (rc >= r_din && rc <= r_dout) {
                    float vuc =
                        hermite_deriv(u_prev, h * vu_prev, u, h * vu, tc) / h;
                    float vmuc =
                        hermite_deriv(mu_prev, h * vmu_prev, mu, h * vmu, tc) /
                        h;
                    float dphi_end = kerr_dphi_dmino_u(u, mu, m, a, a2, lz);
                    float phic =
                        hermite_eval(phi_prev, h * kp1, phi, h * dphi_end, tc);
                    u = uc;
                    vu = vuc;
                    mu = 0.0f;
                    vmu = vmuc;
                    phi = phic;
                    float inv_r = m * uc;
                    float r32 = rc * sqrtf(rc);
                    float num_sq = 1.0f - 3.0f * inv_r +
                                   (2.0f * s_orb * a * sqrt_m) / r32;
                    float den = 1.0f + (s_orb * sqrt_m * (a - lz)) / r32;
                    if (num_sq > 0.0f && den > 1e-6f) {
                        redshift = sqrtf(num_sq) / den;
                        float g2 = redshift * redshift;
                        float g4 = g2 * g2;
                        float f_nt = (inv_r * inv_r * inv_r) *
                                     fmaxf(0.0f, 1.0f - sqrtf(r_isco * uc));
                        intensity = g4 * f_nt;
                    }
                    status = BM_GR_RAY_DISK;
                    break;
                }
            }
        }

        if (u >= u_cap || u2 >= u_cap || u3 >= u_cap) {
            status = BM_GR_RAY_CAPTURED;
            break;
        }
        if (u <= u_esc && vu < 0.0f) {
            float u_new = u, vu_new = vu, mu_new = mu, vmu_new = vmu,
                  phi_new = phi;
            float tc =
                hermite_root(u_prev, h * vu_prev, u_new, h * vu_new, u_esc);
            float dphi_end = kerr_dphi_dmino_u(u_new, mu_new, m, a, a2, lz);
            u = u_esc;
            vu = hermite_deriv(u_prev, h * vu_prev, u_new, h * vu_new, tc) / h;
            mu = hermite_eval(mu_prev, h * vmu_prev, mu_new, h * vmu_new, tc);
            vmu = hermite_deriv(mu_prev, h * vmu_prev, mu_new, h * vmu_new, tc) /
                  h;
            phi = hermite_eval(phi_prev, h * kp1, phi_new, h * dphi_end, tc);
            status = BM_GR_RAY_ESCAPED;
            break;
        }
    }

    // Reconstruct dimensionless Hamiltonian invariant residual and Carter Q
    float p_ue = fmaf(Au, u * u, 1.0f);
    float del_ue = 1.0f + u * fmaf(a2, u, -2.0f * m);
    float U_end = fmaf(p_ue, p_ue, -K * u * u * del_ue);
    float mu2_end = mu * mu;
    float Th_end = q + mu2_end * fmaf(-a2, mu2_end, c2);
    float u_scale = fmaxf(p_ue * p_ue, 1.0f);
    float th_scale = fmaxf(K, m2);
    float ham_err = fabsf(fmaf(vu, vu, -U_end)) / u_scale +
                    fabsf(fmaf(vmu, vmu, -Th_end)) / th_scale;
    float om_mu2 = fmaf(-mu, mu, 1.0f);
    float q_end = om_mu2 > 1e-6f
                      ? ((vmu * vmu + mu2_end * lz * lz) / om_mu2 - a2 * mu2_end)
                      : q;
    float r_end = u > 1e-12f ? (1.0f / u) : p->r_escape;
    if (!isfinite(r_end) || !isfinite(mu) || !isfinite(phi) ||
        !isfinite(redshift) || !isfinite(intensity) || !isfinite(ham_err) ||
        !isfinite(q_end) || !isfinite(lz)) {
        return GR_ST_NONFINITE;
    }

    out8[0] = r_end;
    out8[1] = mu;
    out8[2] = phi;
    out8[3] = redshift;
    out8[4] = intensity;
    out8[5] = ham_err;
    out8[6] = q_end;
    out8[7] = lz;
    if (st_out != NULL) *st_out = status;
    return 0u;
}

typedef struct kerr_job {
    const float *rays_in;
    float *ray_out;
    uint32_t *status_out;
    const bm_gr_kerr_ray_params *p;
    uint32_t r0, r1, parts;
    float sin_th, cos_th, r_cap, r_isco, r_din, r_dout;
    int want_stats;
    _Atomic uint32_t err_flags;
    double part_tot[BM_SME_MAX_THREADS];
    double part_aux[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
    uint32_t part_cnt[BM_SME_MAX_THREADS][4];
} kerr_job;

static void kerr_worker(void *ctx, uint32_t idx)
{
    kerr_job *j = (kerr_job *)ctx;
    uint32_t total = j->r1 - j->r0;
    uint32_t s = j->r0 + (uint32_t)(((uint64_t)total * idx) / j->parts);
    uint32_t e = j->r0 + (uint32_t)(((uint64_t)total * (idx + 1u)) / j->parts);
    uint32_t fl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t cnt[4] = {0u, 0u, 0u, 0u};

    for (uint32_t i = s; i < e; i++) {
        uint32_t rst = 0u;
        uint32_t ef = kerr_trace_one(
            j->rays_in[2u * i], j->rays_in[2u * i + 1u], j->p, j->sin_th,
            j->cos_th, j->r_cap, j->r_isco, j->r_din, j->r_dout,
            j->ray_out + 8u * (size_t)i,
            j->status_out != NULL ? (j->status_out + i) : &rst);
        if (ef != 0u) {
            fl |= ef;
            continue;
        }
        if (j->status_out != NULL) rst = j->status_out[i];
        if (j->want_stats) {
            if (rst < 4u) cnt[rst]++;
            float *o = j->ray_out + 8u * (size_t)i;
            tot += (double)o[4]; // intensity
            aux += (double)o[5]; // ham_err
            double v = fabs((double)o[4]);
            if (v > pk) pk = v;
            ssq_add_d(&sc, &ss, (double)o[4]);
        }
    }
    if (fl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, fl, memory_order_relaxed);
    }
    if (j->want_stats) {
        j->part_tot[idx] = tot;
        j->part_aux[idx] = aux;
        j->part_sc[idx] = sc;
        j->part_ss[idx] = ss;
        j->part_pk[idx] = pk;
        for (int k = 0; k < 4; k++) j->part_cnt[idx][k] = cnt[k];
    }
}

GR_HIDDEN bm_status bm_gr_cpu_kerr_ray_range(
    const float *rays_in, float *ray_out, uint32_t *status_out,
    const bm_gr_kerr_ray_params *params, uint32_t r0, uint32_t r1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t counts_out[4])
{
    if (r0 >= r1) return BM_OK;
    double m = (double)params->mass, a = (double)params->spin;
    double rp = m + sqrt(fmax(0.0, m * m - a * a));
    double isco = bm_gr_kerr_isco(m, a, params->retrograde);
    double rdin = params->r_disk_in > 0.0f ? (double)params->r_disk_in : isco;

    kerr_job job;
    memset(&job, 0, sizeof job);
    job.rays_in = rays_in;
    job.ray_out = ray_out;
    job.status_out = status_out;
    job.p = params;
    job.r0 = r0;
    job.r1 = r1;
    job.parts = resolve_threads(params->threads, r1 - r0, 64u);
    job.sin_th = (float)sin((double)params->theta_obs);
    job.cos_th = (float)cos((double)params->theta_obs);
    job.r_cap = (float)(rp + 0.005 * m);
    job.r_isco = (float)isco;
    job.r_din = (float)rdin;
    job.r_dout = params->r_disk_out;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.err_flags, 0u);

    if (job.parts <= 1u) {
        kerr_worker(&job, 0u);
    } else {
        bm_sme_pool_run(kerr_worker, &job, job.parts);
    }
    uint32_t fl = atomic_load_explicit(&job.err_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (job.want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t cnt[4] = {0u, 0u, 0u, 0u};
        for (uint32_t k = 0u; k < job.parts; k++) {
            tot += job.part_tot[k];
            aux += job.part_aux[k];
            ssq_merge_d(&sc, &ss, job.part_sc[k], job.part_ss[k]);
            if (job.part_pk[k] > pk) pk = job.part_pk[k];
            for (int c = 0; c < 4; c++) cnt[c] += job.part_cnt[k][c];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
        if (counts_out != NULL) {
            for (int c = 0; c < 4; c++) counts_out[c] = cnt[c];
        }
    }
    return BM_OK;
}

bm_status bm_cpu_gr_kerr_ray_f32(
    const float *rays_in, float *ray_out, uint32_t *status_out,
    const bm_gr_kerr_ray_params *params, bm_gr_info *info)
{
    bm_status st = bm_gr_kerr_ray_params_check(params);
    if (st != BM_OK) return st;
    if (rays_in == NULL || ray_out == NULL) return BM_ERR_ARG;

    size_t sz_in = (size_t)params->n_rays * 2u * sizeof(float);
    size_t sz_out = (size_t)params->n_rays * 8u * sizeof(float);
    size_t sz_st = status_out != NULL ? (size_t)params->n_rays * sizeof(uint32_t) : 0u;
    gr_ptr_range ins[1] = {{rays_in, sz_in}};
    gr_ptr_range outs[2] = {{ray_out, sz_out}, {status_out, sz_st}};
    if (check_cpu_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t cnt[4] = {0u, 0u, 0u, 0u};
    st = bm_gr_cpu_kerr_ray_range(
        rays_in, ray_out, status_out, params, 0u, params->n_rays,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL, info != NULL ? cnt : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_rays;
        info->iterations = params->n_steps;
        for (int c = 0; c < 4; c++) info->counts[c] = cnt[c];
        info->total_value = tot;
        info->aux_value = aux / (double)params->n_rays;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)params->n_rays);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2: 3D 3+1 BSSNOK Vacuum Einstein Evolution & Constraints
// ===========================================================================

static const int g_sym_map[3][3] = {
    {0, 1, 2},
    {1, 3, 4},
    {2, 4, 5},
};

static inline int bssn_idx_1d(int i, int n, bm_gr_bssn_bc bc)
{
    if (bc == BM_GR_BSSN_BC_PERIODIC) {
        int r = i % n;
        return r < 0 ? r + n : r;
    }
    if (i < 0) return 0;
    if (i >= n) return n - 1;
    return i;
}

static inline float bssn_at(const float *f, int x, int y, int z, int nx,
                            int ny, int nz, bm_gr_bssn_bc bc)
{
    int xi = bssn_idx_1d(x, nx, bc);
    int yi = bssn_idx_1d(y, ny, bc);
    int zi = bssn_idx_1d(z, nz, bc);
    return f[((size_t)zi * (size_t)ny + (size_t)yi) * (size_t)nx + (size_t)xi];
}

static inline float bssn_d1x(const float *f, int x, int y, int z, int nx,
                             int ny, int nz, float inv12dx, bm_gr_bssn_bc bc)
{
    float fm2 = bssn_at(f, x - 2, y, z, nx, ny, nz, bc);
    float fm1 = bssn_at(f, x - 1, y, z, nx, ny, nz, bc);
    float fp1 = bssn_at(f, x + 1, y, z, nx, ny, nz, bc);
    float fp2 = bssn_at(f, x + 2, y, z, nx, ny, nz, bc);
    return (fm2 - 8.0f * fm1 + 8.0f * fp1 - fp2) * inv12dx;
}

static inline float bssn_d1y(const float *f, int x, int y, int z, int nx,
                             int ny, int nz, float inv12dy, bm_gr_bssn_bc bc)
{
    float fm2 = bssn_at(f, x, y - 2, z, nx, ny, nz, bc);
    float fm1 = bssn_at(f, x, y - 1, z, nx, ny, nz, bc);
    float fp1 = bssn_at(f, x, y + 1, z, nx, ny, nz, bc);
    float fp2 = bssn_at(f, x, y + 2, z, nx, ny, nz, bc);
    return (fm2 - 8.0f * fm1 + 8.0f * fp1 - fp2) * inv12dy;
}

static inline float bssn_d1z(const float *f, int x, int y, int z, int nx,
                             int ny, int nz, float inv12dz, bm_gr_bssn_bc bc)
{
    float fm2 = bssn_at(f, x, y, z - 2, nx, ny, nz, bc);
    float fm1 = bssn_at(f, x, y, z - 1, nx, ny, nz, bc);
    float fp1 = bssn_at(f, x, y, z + 1, nx, ny, nz, bc);
    float fp2 = bssn_at(f, x, y, z + 2, nx, ny, nz, bc);
    return (fm2 - 8.0f * fm1 + 8.0f * fp1 - fp2) * inv12dz;
}

static inline float bssn_d2x(const float *f, int x, int y, int z, int nx,
                             int ny, int nz, float inv12dx2, bm_gr_bssn_bc bc)
{
    float fm2 = bssn_at(f, x - 2, y, z, nx, ny, nz, bc);
    float fm1 = bssn_at(f, x - 1, y, z, nx, ny, nz, bc);
    float f0 = bssn_at(f, x, y, z, nx, ny, nz, bc);
    float fp1 = bssn_at(f, x + 1, y, z, nx, ny, nz, bc);
    float fp2 = bssn_at(f, x + 2, y, z, nx, ny, nz, bc);
    return (-fm2 + 16.0f * fm1 - 30.0f * f0 + 16.0f * fp1 - fp2) * inv12dx2;
}

static inline float bssn_d2y(const float *f, int x, int y, int z, int nx,
                             int ny, int nz, float inv12dy2, bm_gr_bssn_bc bc)
{
    float fm2 = bssn_at(f, x, y - 2, z, nx, ny, nz, bc);
    float fm1 = bssn_at(f, x, y - 1, z, nx, ny, nz, bc);
    float f0 = bssn_at(f, x, y, z, nx, ny, nz, bc);
    float fp1 = bssn_at(f, x, y + 1, z, nx, ny, nz, bc);
    float fp2 = bssn_at(f, x, y + 2, z, nx, ny, nz, bc);
    return (-fm2 + 16.0f * fm1 - 30.0f * f0 + 16.0f * fp1 - fp2) * inv12dy2;
}

static inline float bssn_d2z(const float *f, int x, int y, int z, int nx,
                             int ny, int nz, float inv12dz2, bm_gr_bssn_bc bc)
{
    float fm2 = bssn_at(f, x, y, z - 2, nx, ny, nz, bc);
    float fm1 = bssn_at(f, x, y, z - 1, nx, ny, nz, bc);
    float f0 = bssn_at(f, x, y, z, nx, ny, nz, bc);
    float fp1 = bssn_at(f, x, y, z + 1, nx, ny, nz, bc);
    float fp2 = bssn_at(f, x, y, z + 2, nx, ny, nz, bc);
    return (-fm2 + 16.0f * fm1 - 30.0f * f0 + 16.0f * fp1 - fp2) * inv12dz2;
}

static inline float bssn_d2xy(const float *f, int x, int y, int z, int nx,
                              int ny, int nz, float inv144dxdy,
                              bm_gr_bssn_bc bc)
{
    static const int off[4] = {-2, -1, 1, 2};
    static const float wt[4] = {1.0f, -8.0f, 8.0f, -1.0f};
    float acc = 0.0f;
    for (int j = 0; j < 4; j++) {
        float row = 0.0f;
        for (int i = 0; i < 4; i++) {
            row += wt[i] *
                   bssn_at(f, x + off[i], y + off[j], z, nx, ny, nz, bc);
        }
        acc += wt[j] * row;
    }
    return acc * inv144dxdy;
}

static inline float bssn_d2xz(const float *f, int x, int y, int z, int nx,
                              int ny, int nz, float inv144dxdz,
                              bm_gr_bssn_bc bc)
{
    static const int off[4] = {-2, -1, 1, 2};
    static const float wt[4] = {1.0f, -8.0f, 8.0f, -1.0f};
    float acc = 0.0f;
    for (int k = 0; k < 4; k++) {
        float row = 0.0f;
        for (int i = 0; i < 4; i++) {
            row += wt[i] *
                   bssn_at(f, x + off[i], y, z + off[k], nx, ny, nz, bc);
        }
        acc += wt[k] * row;
    }
    return acc * inv144dxdz;
}

static inline float bssn_d2yz(const float *f, int x, int y, int z, int nx,
                              int ny, int nz, float inv144dydz,
                              bm_gr_bssn_bc bc)
{
    static const int off[4] = {-2, -1, 1, 2};
    static const float wt[4] = {1.0f, -8.0f, 8.0f, -1.0f};
    float acc = 0.0f;
    for (int k = 0; k < 4; k++) {
        float row = 0.0f;
        for (int j = 0; j < 4; j++) {
            row += wt[j] *
                   bssn_at(f, x, y + off[j], z + off[k], nx, ny, nz, bc);
        }
        acc += wt[k] * row;
    }
    return acc * inv144dydz;
}

static inline float bssn_ko(const float *f, int x, int y, int z, int nx,
                            int ny, int nz, float inv16dx, float inv16dy,
                            float inv16dz, float sigma, bm_gr_bssn_bc bc)
{
    if (sigma == 0.0f) return 0.0f;
    float f0 = bssn_at(f, x, y, z, nx, ny, nz, bc);
    float kx = (bssn_at(f, x - 2, y, z, nx, ny, nz, bc) -
                4.0f * bssn_at(f, x - 1, y, z, nx, ny, nz, bc) + 6.0f * f0 -
                4.0f * bssn_at(f, x + 1, y, z, nx, ny, nz, bc) +
                bssn_at(f, x + 2, y, z, nx, ny, nz, bc)) *
               inv16dx;
    float ky = (bssn_at(f, x, y - 2, z, nx, ny, nz, bc) -
                4.0f * bssn_at(f, x, y - 1, z, nx, ny, nz, bc) + 6.0f * f0 -
                4.0f * bssn_at(f, x, y + 1, z, nx, ny, nz, bc) +
                bssn_at(f, x, y + 2, z, nx, ny, nz, bc)) *
               inv16dy;
    float kz = (bssn_at(f, x, y, z - 2, nx, ny, nz, bc) -
                4.0f * bssn_at(f, x, y, z - 1, nx, ny, nz, bc) + 6.0f * f0 -
                4.0f * bssn_at(f, x, y, z + 1, nx, ny, nz, bc) +
                bssn_at(f, x, y, z + 2, nx, ny, nz, bc)) *
               inv16dz;
    return -sigma * (kx + ky + kz);
}

static inline float sym3_det(const float g[6])
{
    return g[0] * (g[3] * g[5] - g[4] * g[4]) -
           g[1] * (g[1] * g[5] - g[4] * g[2]) +
           g[2] * (g[1] * g[4] - g[3] * g[2]);
}

static inline int sym3_inv(const float g[6], float gi[6], float *det_out)
{
    float c00 = g[3] * g[5] - g[4] * g[4];
    float c01 = -(g[1] * g[5] - g[4] * g[2]);
    float c02 = g[1] * g[4] - g[3] * g[2];
    float c11 = g[0] * g[5] - g[2] * g[2];
    float c12 = -(g[0] * g[4] - g[1] * g[2]);
    float c22 = g[0] * g[3] - g[1] * g[1];
    float det = g[0] * c00 + g[1] * c01 + g[2] * c02;
    *det_out = det;
    if (!isfinite(det) || !(det > 1e-30f)) return 0;
    gi[0] = c00 / det;
    gi[1] = c01 / det;
    gi[2] = c02 / det;
    gi[3] = c11 / det;
    gi[4] = c12 / det;
    gi[5] = c22 / det;
    return 1;
}

static inline int bssn_enforce_point(float u[24])
{
    float gt[6] = {u[1], u[2], u[3], u[4], u[5], u[6]};
    float det = sym3_det(gt);
    if (!isfinite(det)) return GR_ST_NONFINITE;
    if (!(det > 1e-20f) || !(gt[0] > 0.0f) ||
        !(gt[0] * gt[3] - gt[1] * gt[1] > 0.0f)) {
        return GR_ST_RANGE;
    }
    float sc = 1.0f / cbrtf(det);
    for (int a = 0; a < 6; a++) {
        gt[a] *= sc;
        u[1 + a] = gt[a];
    }
    float gi[6], d2 = 0.0f;
    if (!sym3_inv(gt, gi, &d2)) return GR_ST_RANGE;
    float trA = gi[0] * u[8] + gi[3] * u[11] + gi[5] * u[13] +
                2.0f * (gi[1] * u[9] + gi[2] * u[10] + gi[4] * u[12]);
    float tr3 = trA * (1.0f / 3.0f);
    for (int a = 0; a < 6; a++) u[8 + a] -= tr3 * gt[a];
    if (!isfinite(u[17]) || !(u[17] > 0.0f)) {
        return !isfinite(u[17]) ? GR_ST_NONFINITE : GR_ST_RANGE;
    }
    return 0;
}

static void bssn_eval_point(const float *u_all, size_t N, int x, int y, int z,
                            const bm_gr_bssn_params *p, float rhs_out[24],
                            float *H_out, float M_out[3], int compute_rhs,
                            uint32_t *err_out)
{
    const int nx = (int)p->nx, ny = (int)p->ny, nz = (int)p->nz;
    const bm_gr_bssn_bc bc = p->bc;
    const size_t idx =
        ((size_t)z * (size_t)ny + (size_t)y) * (size_t)nx + (size_t)x;

    const float inv12dx = 1.0f / (12.0f * p->dx);
    const float inv12dy = 1.0f / (12.0f * p->dy);
    const float inv12dz = 1.0f / (12.0f * p->dz);
    const float inv12dx2 = 1.0f / (12.0f * p->dx * p->dx);
    const float inv12dy2 = 1.0f / (12.0f * p->dy * p->dy);
    const float inv12dz2 = 1.0f / (12.0f * p->dz * p->dz);
    const float inv144xy = 1.0f / (144.0f * p->dx * p->dy);
    const float inv144xz = 1.0f / (144.0f * p->dx * p->dz);
    const float inv144yz = 1.0f / (144.0f * p->dy * p->dz);

    float phi = u_all[0u * N + idx];
    float gt[6], At[6], Gam[3], beta[3], Bv[3];
    for (int a = 0; a < 6; a++) {
        gt[a] = u_all[(size_t)(1 + a) * N + idx];
        At[a] = u_all[(size_t)(8 + a) * N + idx];
    }
    float K = u_all[7u * N + idx];
    for (int i = 0; i < 3; i++) {
        Gam[i] = u_all[(size_t)(14 + i) * N + idx];
        beta[i] = u_all[(size_t)(18 + i) * N + idx];
        Bv[i] = u_all[(size_t)(21 + i) * N + idx];
    }
    float alpha = u_all[17u * N + idx];

    float gi[6], det = 0.0f;
    if (!sym3_inv(gt, gi, &det)) {
        *err_out |= (!isfinite(det) ? GR_ST_NONFINITE : GR_ST_RANGE);
        return;
    }
    if (!isfinite(alpha) || !(alpha > 0.0f)) {
        *err_out |= (!isfinite(alpha) ? GR_ST_NONFINITE : GR_ST_RANGE);
        return;
    }

    // 1st derivatives of phi, gt[6], K, At[6], Gam[3], alpha, beta[3]
    float dphi[3];
    dphi[0] = bssn_d1x(u_all, x, y, z, nx, ny, nz, inv12dx, bc);
    dphi[1] = bssn_d1y(u_all, x, y, z, nx, ny, nz, inv12dy, bc);
    dphi[2] = bssn_d1z(u_all, x, y, z, nx, ny, nz, inv12dz, bc);

    float d2phi[6];
    d2phi[0] = bssn_d2x(u_all, x, y, z, nx, ny, nz, inv12dx2, bc);
    d2phi[1] = bssn_d2xy(u_all, x, y, z, nx, ny, nz, inv144xy, bc);
    d2phi[2] = bssn_d2xz(u_all, x, y, z, nx, ny, nz, inv144xz, bc);
    d2phi[3] = bssn_d2y(u_all, x, y, z, nx, ny, nz, inv12dy2, bc);
    d2phi[4] = bssn_d2yz(u_all, x, y, z, nx, ny, nz, inv144yz, bc);
    d2phi[5] = bssn_d2z(u_all, x, y, z, nx, ny, nz, inv12dz2, bc);

    float dgt[3][6];
    float lap_gt[6];
    for (int a = 0; a < 6; a++) {
        const float *fg = u_all + (size_t)(1 + a) * N;
        dgt[0][a] = bssn_d1x(fg, x, y, z, nx, ny, nz, inv12dx, bc);
        dgt[1][a] = bssn_d1y(fg, x, y, z, nx, ny, nz, inv12dy, bc);
        dgt[2][a] = bssn_d1z(fg, x, y, z, nx, ny, nz, inv12dz, bc);
        float dxx = bssn_d2x(fg, x, y, z, nx, ny, nz, inv12dx2, bc);
        float dyy = bssn_d2y(fg, x, y, z, nx, ny, nz, inv12dy2, bc);
        float dzz = bssn_d2z(fg, x, y, z, nx, ny, nz, inv12dz2, bc);
        float dxy = bssn_d2xy(fg, x, y, z, nx, ny, nz, inv144xy, bc);
        float dxz = bssn_d2xz(fg, x, y, z, nx, ny, nz, inv144xz, bc);
        float dyz = bssn_d2yz(fg, x, y, z, nx, ny, nz, inv144yz, bc);
        lap_gt[a] = gi[0] * dxx + gi[3] * dyy + gi[5] * dzz +
                    2.0f * (gi[1] * dxy + gi[2] * dxz + gi[4] * dyz);
    }

    // Conformal Christoffel symbols: G_low[k][i][j] = 0.5*(d_i gt_jk + d_j gt_ik - d_k gt_ij)
    float G_low[3][3][3];
    float G_up[3][3][3];
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                G_low[k][i][j] = 0.5f * (dgt[i][g_sym_map[j][k]] +
                                         dgt[j][g_sym_map[i][k]] -
                                         dgt[k][g_sym_map[i][j]]);
            }
        }
    }
    for (int m = 0; m < 3; m++) {
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                float s = 0.0f;
                for (int k = 0; k < 3; k++) {
                    s += gi[g_sym_map[m][k]] * G_low[k][i][j];
                }
                G_up[m][i][j] = s;
            }
        }
    }

    // 1st derivatives of Gam[3]
    float dGam[3][3]; // dGam[dir][comp]
    for (int c = 0; c < 3; c++) {
        const float *fG = u_all + (size_t)(14 + c) * N;
        dGam[0][c] = bssn_d1x(fG, x, y, z, nx, ny, nz, inv12dx, bc);
        dGam[1][c] = bssn_d1y(fG, x, y, z, nx, ny, nz, inv12dy, bc);
        dGam[2][c] = bssn_d1z(fG, x, y, z, nx, ny, nz, inv12dz, bc);
    }

    // Conformal Ricci tensor R_tilde_{ij}
    float Rt[6];
    for (int i = 0; i < 3; i++) {
        for (int j = i; j < 3; j++) {
            int a = g_sym_map[i][j];
            float t1 = -0.5f * lap_gt[a];
            float t2 = 0.0f;
            float t3 = 0.0f;
            for (int k = 0; k < 3; k++) {
                t2 += 0.5f * (gt[g_sym_map[k][i]] * dGam[j][k] +
                              gt[g_sym_map[k][j]] * dGam[i][k]);
                t3 += Gam[k] * 0.5f * (G_low[i][j][k] + G_low[j][i][k]);
            }
            float t4 = 0.0f;
            for (int l = 0; l < 3; l++) {
                for (int m = 0; m < 3; m++) {
                    float glm = gi[g_sym_map[l][m]];
                    float inner = 0.0f;
                    for (int k = 0; k < 3; k++) {
                        inner += G_up[k][l][i] * G_low[j][k][m] +
                                 G_up[k][l][j] * G_low[i][k][m] +
                                 G_up[k][i][m] * G_low[k][l][j];
                    }
                    t4 += glm * inner;
                }
            }
            Rt[a] = t1 + t2 + t3 + t4;
        }
    }

    // Conformal-factor Ricci R^phi_{ij}
    float D2phi[6];
    for (int i = 0; i < 3; i++) {
        for (int j = i; j < 3; j++) {
            int a = g_sym_map[i][j];
            float gterm = 0.0f;
            for (int k = 0; k < 3; k++) gterm += G_up[k][i][j] * dphi[k];
            D2phi[a] = d2phi[a] - gterm;
        }
    }
    float tr_D2phi = gi[0] * D2phi[0] + gi[3] * D2phi[3] + gi[5] * D2phi[5] +
                     2.0f * (gi[1] * D2phi[1] + gi[2] * D2phi[2] +
                             gi[4] * D2phi[4]);
    float dphi_sq = 0.0f;
    for (int l = 0; l < 3; l++) {
        for (int m = 0; m < 3; m++) {
            dphi_sq += gi[g_sym_map[l][m]] * dphi[l] * dphi[m];
        }
    }
    float R_phys[6];
    for (int i = 0; i < 3; i++) {
        for (int j = i; j < 3; j++) {
            int a = g_sym_map[i][j];
            float rphi = -2.0f * D2phi[a] - 2.0f * gt[a] * tr_D2phi +
                         4.0f * dphi[i] * dphi[j] - 4.0f * gt[a] * dphi_sq;
            R_phys[a] = Rt[a] + rphi;
        }
    }

    float em4phi = expf(-4.0f * phi);
    float R_scal =
        em4phi * (gi[0] * R_phys[0] + gi[3] * R_phys[3] + gi[5] * R_phys[5] +
                  2.0f * (gi[1] * R_phys[1] + gi[2] * R_phys[2] +
                          gi[4] * R_phys[4]));

    // A_tilde raised indices: At_up[i][j] = gi^{ik} gi^{jl} At_{kl}, At_mix[i][j] = gi^{ik} At_{kj}
    float At_mix[3][3], At_up[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float s = 0.0f;
            for (int k = 0; k < 3; k++) {
                s += gi[g_sym_map[i][k]] * At[g_sym_map[k][j]];
            }
            At_mix[i][j] = s;
        }
    }
    float At_sq = 0.0f;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float s = 0.0f;
            for (int k = 0; k < 3; k++) {
                s += At_mix[i][k] * gi[g_sym_map[k][j]];
            }
            At_up[i][j] = s;
            At_sq += At_mix[i][j] * At_mix[j][i];
        }
    }

    // Derivatives of K
    const float *fK = u_all + 7u * N;
    float dK[3];
    dK[0] = bssn_d1x(fK, x, y, z, nx, ny, nz, inv12dx, bc);
    dK[1] = bssn_d1y(fK, x, y, z, nx, ny, nz, inv12dy, bc);
    dK[2] = bssn_d1z(fK, x, y, z, nx, ny, nz, inv12dz, bc);

    // Constraints if requested
    if (H_out != NULL) {
        *H_out = R_scal + (2.0f / 3.0f) * K * K - At_sq;
    }
    if (M_out != NULL) {
        float dAt[3][6];
        for (int a = 0; a < 6; a++) {
            const float *fA = u_all + (size_t)(8 + a) * N;
            dAt[0][a] = bssn_d1x(fA, x, y, z, nx, ny, nz, inv12dx, bc);
            dAt[1][a] = bssn_d1y(fA, x, y, z, nx, ny, nz, inv12dy, bc);
            dAt[2][a] = bssn_d1z(fA, x, y, z, nx, ny, nz, inv12dz, bc);
        }
        for (int i = 0; i < 3; i++) {
            float divA = 0.0f;
            float phi_term = 0.0f;
            for (int j = 0; j < 3; j++) {
                phi_term += At_mix[j][i] * dphi[j];
                for (int k = 0; k < 3; k++) {
                    float gjk = gi[g_sym_map[j][k]];
                    float cov = dAt[j][g_sym_map[i][k]];
                    for (int l = 0; l < 3; l++) {
                        cov -= G_up[l][j][i] * At[g_sym_map[l][k]] +
                               G_up[l][j][k] * At[g_sym_map[i][l]];
                    }
                    divA += gjk * cov;
                }
            }
            M_out[i] = divA + 6.0f * phi_term - (2.0f / 3.0f) * dK[i];
        }
    }

    if (!compute_rhs) return;

    // Sommerfeld outer boundary condition for non-periodic grids
    if (bc == BM_GR_BSSN_BC_SOMMERFELD &&
        (x < 2 || x >= nx - 2 || y < 2 || y >= ny - 2 || z < 2 ||
         z >= nz - 2)) {
        float cx = ((float)x - 0.5f * (float)(nx - 1)) * p->dx;
        float cy = ((float)y - 0.5f * (float)(ny - 1)) * p->dy;
        float cz = ((float)z - 0.5f * (float)(nz - 1)) * p->dz;
        float rad = sqrtf(cx * cx + cy * cy + cz * cz);
        float inv_r = rad > 1e-6f ? (1.0f / rad) : 0.0f;
        float rx = cx * inv_r, ry = cy * inv_r, rz = cz * inv_r;
        static const float flat[24] = {
            0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int f = 0; f < 24; f++) {
            const float *fp = u_all + (size_t)f * N;
            float fv = fp[idx];
            float dfx = bssn_d1x(fp, x, y, z, nx, ny, nz, inv12dx, bc);
            float dfy = bssn_d1y(fp, x, y, z, nx, ny, nz, inv12dy, bc);
            float dfz = bssn_d1z(fp, x, y, z, nx, ny, nz, inv12dz, bc);
            rhs_out[f] = -(rx * dfx + ry * dfy + rz * dfz) -
                         (fv - flat[f]) * inv_r;
        }
        return;
    }

    // Derivatives of alpha
    const float *fa = u_all + 17u * N;
    float da[3];
    da[0] = bssn_d1x(fa, x, y, z, nx, ny, nz, inv12dx, bc);
    da[1] = bssn_d1y(fa, x, y, z, nx, ny, nz, inv12dy, bc);
    da[2] = bssn_d1z(fa, x, y, z, nx, ny, nz, inv12dz, bc);
    float d2a[6];
    d2a[0] = bssn_d2x(fa, x, y, z, nx, ny, nz, inv12dx2, bc);
    d2a[1] = bssn_d2xy(fa, x, y, z, nx, ny, nz, inv144xy, bc);
    d2a[2] = bssn_d2xz(fa, x, y, z, nx, ny, nz, inv144xz, bc);
    d2a[3] = bssn_d2y(fa, x, y, z, nx, ny, nz, inv12dy2, bc);
    d2a[4] = bssn_d2yz(fa, x, y, z, nx, ny, nz, inv144yz, bc);
    d2a[5] = bssn_d2z(fa, x, y, z, nx, ny, nz, inv12dz2, bc);

    float dphi_da = 0.0f;
    for (int k = 0; k < 3; k++) {
        for (int l = 0; l < 3; l++) {
            dphi_da += gi[g_sym_map[k][l]] * dphi[k] * da[l];
        }
    }
    float D2a[6];
    for (int i = 0; i < 3; i++) {
        for (int j = i; j < 3; j++) {
            int a = g_sym_map[i][j];
            float gterm = 0.0f;
            for (int k = 0; k < 3; k++) gterm += G_up[k][i][j] * da[k];
            D2a[a] = d2a[a] - gterm -
                     2.0f * (dphi[i] * da[j] + dphi[j] * da[i] -
                             gt[a] * dphi_da);
        }
    }
    float lap_a =
        em4phi * (gi[0] * D2a[0] + gi[3] * D2a[3] + gi[5] * D2a[5] +
                  2.0f * (gi[1] * D2a[1] + gi[2] * D2a[2] + gi[4] * D2a[4]));

    // Derivatives of shift beta^i
    float db[3][3]; // db[dir][comp]
    float d2b[3][6]; // d2b[comp][sym2]
    for (int c = 0; c < 3; c++) {
        const float *fb = u_all + (size_t)(18 + c) * N;
        db[0][c] = bssn_d1x(fb, x, y, z, nx, ny, nz, inv12dx, bc);
        db[1][c] = bssn_d1y(fb, x, y, z, nx, ny, nz, inv12dy, bc);
        db[2][c] = bssn_d1z(fb, x, y, z, nx, ny, nz, inv12dz, bc);
        d2b[c][0] = bssn_d2x(fb, x, y, z, nx, ny, nz, inv12dx2, bc);
        d2b[c][1] = bssn_d2xy(fb, x, y, z, nx, ny, nz, inv144xy, bc);
        d2b[c][2] = bssn_d2xz(fb, x, y, z, nx, ny, nz, inv144xz, bc);
        d2b[c][3] = bssn_d2y(fb, x, y, z, nx, ny, nz, inv12dy2, bc);
        d2b[c][4] = bssn_d2yz(fb, x, y, z, nx, ny, nz, inv144yz, bc);
        d2b[c][5] = bssn_d2z(fb, x, y, z, nx, ny, nz, inv12dz2, bc);
    }
    float div_b = db[0][0] + db[1][1] + db[2][2];

    // 1. dt phi
    rhs_out[0] = -(1.0f / 6.0f) * alpha * K +
                 (beta[0] * dphi[0] + beta[1] * dphi[1] + beta[2] * dphi[2]) +
                 (1.0f / 6.0f) * div_b;

    // 2. dt g_tilde_{ij}
    for (int i = 0; i < 3; i++) {
        for (int j = i; j < 3; j++) {
            int a = g_sym_map[i][j];
            float adv = beta[0] * dgt[0][a] + beta[1] * dgt[1][a] +
                        beta[2] * dgt[2][a];
            float lie = 0.0f;
            for (int k = 0; k < 3; k++) {
                lie += gt[g_sym_map[i][k]] * db[j][k] +
                       gt[g_sym_map[j][k]] * db[i][k];
            }
            rhs_out[1 + a] =
                -2.0f * alpha * At[a] + adv + lie - (2.0f / 3.0f) * gt[a] * div_b;
        }
    }

    // 3. dt K
    rhs_out[7] = -lap_a + alpha * (At_sq + (1.0f / 3.0f) * K * K) +
                 (beta[0] * dK[0] + beta[1] * dK[1] + beta[2] * dK[2]);

    // 4. dt A_tilde_{ij}
    float M_tf[6];
    for (int a = 0; a < 6; a++) M_tf[a] = -D2a[a] + alpha * R_phys[a];
    float tr_M = gi[0] * M_tf[0] + gi[3] * M_tf[3] + gi[5] * M_tf[5] +
                 2.0f * (gi[1] * M_tf[1] + gi[2] * M_tf[2] + gi[4] * M_tf[4]);
    float tr_M3 = tr_M * (1.0f / 3.0f);

    float dAt_adv[6];
    for (int a = 0; a < 6; a++) {
        const float *fA = u_all + (size_t)(8 + a) * N;
        dAt_adv[a] =
            beta[0] * bssn_d1x(fA, x, y, z, nx, ny, nz, inv12dx, bc) +
            beta[1] * bssn_d1y(fA, x, y, z, nx, ny, nz, inv12dy, bc) +
            beta[2] * bssn_d1z(fA, x, y, z, nx, ny, nz, inv12dz, bc);
    }
    for (int i = 0; i < 3; i++) {
        for (int j = i; j < 3; j++) {
            int a = g_sym_map[i][j];
            float AA = 0.0f;
            float lie = 0.0f;
            for (int l = 0; l < 3; l++) {
                AA += At[g_sym_map[i][l]] * At_mix[l][j];
                lie += At[g_sym_map[i][l]] * db[j][l] +
                       At[g_sym_map[j][l]] * db[i][l];
            }
            rhs_out[8 + a] = em4phi * (M_tf[a] - tr_M3 * gt[a]) +
                             alpha * (K * At[a] - 2.0f * AA) + dAt_adv[a] +
                             lie - (2.0f / 3.0f) * At[a] * div_b;
        }
    }

    // 5. dt Gamma_tilde^i
    float d_div_b[3] = {
        d2b[0][0] + d2b[1][1] + d2b[2][2],
        d2b[0][1] + d2b[1][3] + d2b[2][4],
        d2b[0][2] + d2b[1][4] + d2b[2][5],
    };
    for (int i = 0; i < 3; i++) {
        float t_da = 0.0f, t_G = 0.0f, t_dK = 0.0f, t_dphi = 0.0f;
        float t_adv = beta[0] * dGam[0][i] + beta[1] * dGam[1][i] +
                      beta[2] * dGam[2][i];
        float t_Gb = 0.0f, t_div = 0.0f, t_lapb = 0.0f;
        for (int j = 0; j < 3; j++) {
            t_da += At_up[i][j] * da[j];
            t_dK += gi[g_sym_map[i][j]] * dK[j];
            t_dphi += At_up[i][j] * dphi[j];
            t_Gb += Gam[j] * db[j][i];
            t_div += gi[g_sym_map[i][j]] * d_div_b[j];
            for (int k = 0; k < 3; k++) {
                t_G += G_up[i][j][k] * At_up[j][k];
                t_lapb += gi[g_sym_map[j][k]] * d2b[i][g_sym_map[j][k]];
            }
        }
        rhs_out[14 + i] = -2.0f * t_da +
                          2.0f * alpha *
                              (t_G - (2.0f / 3.0f) * t_dK + 6.0f * t_dphi) +
                          t_adv - t_Gb + (2.0f / 3.0f) * Gam[i] * div_b +
                          (1.0f / 3.0f) * t_div + t_lapb;
    }

    // 6. 1+log Bona-Masso lapse
    rhs_out[17] = -2.0f * alpha * K +
                  (beta[0] * da[0] + beta[1] * da[1] + beta[2] * da[2]);

    // 7. Hyperbolic Gamma-driver shift & B^i
    for (int i = 0; i < 3; i++) {
        float adv_b = beta[0] * db[0][i] + beta[1] * db[1][i] +
                      beta[2] * db[2][i];
        const float *fB = u_all + (size_t)(21 + i) * N;
        float adv_B =
            beta[0] * bssn_d1x(fB, x, y, z, nx, ny, nz, inv12dx, bc) +
            beta[1] * bssn_d1y(fB, x, y, z, nx, ny, nz, inv12dy, bc) +
            beta[2] * bssn_d1z(fB, x, y, z, nx, ny, nz, inv12dz, bc);
        rhs_out[18 + i] = 0.75f * Bv[i] + adv_b;
        rhs_out[21 + i] = rhs_out[14 + i] - p->eta * Bv[i] + adv_B;
    }

    // 4th-order Kreiss-Oliger artificial dissipation
    if (p->ko_sigma > 0.0f) {
        const float inv16dx = 1.0f / (16.0f * p->dx);
        const float inv16dy = 1.0f / (16.0f * p->dy);
        const float inv16dz = 1.0f / (16.0f * p->dz);
        for (int f = 0; f < 24; f++) {
            rhs_out[f] += bssn_ko(u_all + (size_t)f * N, x, y, z, nx, ny, nz,
                                  inv16dx, inv16dy, inv16dz, p->ko_sigma, bc);
        }
    }
}

typedef struct bssn_stage_job {
    const float *u_base;
    const float *u_in;
    float *u_acc;
    float *u_next;
    const bm_gr_bssn_params *p;
    size_t N;
    uint32_t stage; // 0..3
    uint32_t parts;
    _Atomic uint32_t err_flags;
} bssn_stage_job;

static void bssn_stage_worker(void *ctx, uint32_t idx)
{
    bssn_stage_job *j = (bssn_stage_job *)ctx;
    const uint32_t nx = j->p->nx, ny = j->p->ny, nz = j->p->nz;
    const uint32_t total_z = nz;
    uint32_t z0 = (uint32_t)(((uint64_t)total_z * idx) / j->parts);
    uint32_t z1 = (uint32_t)(((uint64_t)total_z * (idx + 1u)) / j->parts);
    const size_t N = j->N;
    const float dt = j->p->dt;
    const float w_acc = (j->stage == 0u || j->stage == 3u) ? (dt / 6.0f)
                                                           : (dt / 3.0f);
    const float w_stg = (j->stage < 2u) ? (0.5f * dt) : dt;
    uint32_t fl = 0u;

    for (uint32_t z = z0; z < z1; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t pos = ((size_t)z * ny + y) * nx + x;
                float rhs[24];
                uint32_t ef = 0u;
                bssn_eval_point(j->u_in, N, (int)x, (int)y, (int)z, j->p, rhs,
                                NULL, NULL, 1, &ef);
                if (ef != 0u) {
                    fl |= ef;
                    continue;
                }
                float un[24];
                for (int f = 0; f < 24; f++) {
                    if (!isfinite(rhs[f])) fl |= GR_ST_NONFINITE;
                    float base_v = j->u_base[(size_t)f * N + pos];
                    if (j->stage == 0u) {
                        j->u_acc[(size_t)f * N + pos] = base_v + w_acc * rhs[f];
                        un[f] = base_v + w_stg * rhs[f];
                    } else if (j->stage < 3u) {
                        j->u_acc[(size_t)f * N + pos] += w_acc * rhs[f];
                        un[f] = base_v + w_stg * rhs[f];
                    } else {
                        un[f] = j->u_acc[(size_t)f * N + pos] + w_acc * rhs[f];
                    }
                }
                int enf = bssn_enforce_point(un);
                if (enf != 0) fl |= (uint32_t)enf;
                for (int f = 0; f < 24; f++) {
                    j->u_next[(size_t)f * N + pos] = un[f];
                }
            }
        }
    }
    if (fl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, fl, memory_order_relaxed);
    }
}

typedef struct bssn_cons_job {
    const float *u_state;
    float *constraints_out;
    const bm_gr_bssn_params *p;
    size_t N;
    uint32_t parts;
    int want_stats;
    _Atomic uint32_t err_flags;
    double part_h2[BM_SME_MAX_THREADS];
    double part_m2[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
} bssn_cons_job;

static void bssn_cons_worker(void *ctx, uint32_t idx)
{
    bssn_cons_job *j = (bssn_cons_job *)ctx;
    const uint32_t nx = j->p->nx, ny = j->p->ny, nz = j->p->nz;
    uint32_t z0 = (uint32_t)(((uint64_t)nz * idx) / j->parts);
    uint32_t z1 = (uint32_t)(((uint64_t)nz * (idx + 1u)) / j->parts);
    const size_t N = j->N;
    uint32_t fl = 0u;
    double h2 = 0.0, m2 = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t z = z0; z < z1; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t pos = ((size_t)z * ny + y) * nx + x;
                float H = 0.0f, M[3] = {0.0f, 0.0f, 0.0f};
                uint32_t ef = 0u;
                bssn_eval_point(j->u_state, N, (int)x, (int)y, (int)z, j->p,
                                NULL, &H, M, 0, &ef);
                if (ef != 0u) {
                    fl |= ef;
                    continue;
                }
                if (!isfinite(H) || !isfinite(M[0]) || !isfinite(M[1]) ||
                    !isfinite(M[2])) {
                    fl |= GR_ST_NONFINITE;
                    continue;
                }
                if (j->constraints_out != NULL) {
                    j->constraints_out[0u * N + pos] = H;
                    j->constraints_out[1u * N + pos] = M[0];
                    j->constraints_out[2u * N + pos] = M[1];
                    j->constraints_out[3u * N + pos] = M[2];
                }
                if (j->want_stats) {
                    h2 += (double)H * (double)H;
                    m2 += (double)M[0] * (double)M[0] +
                          (double)M[1] * (double)M[1] +
                          (double)M[2] * (double)M[2];
                    for (int f = 0; f < 24; f++) {
                        double v = (double)j->u_state[(size_t)f * N + pos];
                        double av = fabs(v);
                        if (av > pk) pk = av;
                        ssq_add_d(&sc, &ss, v);
                    }
                }
            }
        }
    }
    if (fl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, fl, memory_order_relaxed);
    }
    if (j->want_stats) {
        j->part_h2[idx] = h2;
        j->part_m2[idx] = m2;
        j->part_sc[idx] = sc;
        j->part_ss[idx] = ss;
        j->part_pk[idx] = pk;
    }
}

GR_HIDDEN bm_status bm_gr_cpu_bssn_stats(
    const float *state, float *constraints_out, const bm_gr_bssn_params *params,
    double *h_rms_out, double *m_rms_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    const size_t N = (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
    bssn_cons_job cj;
    memset(&cj, 0, sizeof cj);
    cj.u_state = state;
    cj.constraints_out = constraints_out;
    cj.p = params;
    cj.N = N;
    cj.parts = resolve_threads(params->threads, params->nz, 1u);
    cj.want_stats = (h_rms_out != NULL);
    atomic_init(&cj.err_flags, 0u);
    if (cj.parts <= 1u) {
        bssn_cons_worker(&cj, 0u);
    } else {
        bm_sme_pool_run(bssn_cons_worker, &cj, cj.parts);
    }
    uint32_t fl = atomic_load_explicit(&cj.err_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);
    if (h_rms_out != NULL) {
        double h2 = 0.0, m2 = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t k = 0u; k < cj.parts; k++) {
            h2 += cj.part_h2[k];
            m2 += cj.part_m2[k];
            ssq_merge_d(&sc, &ss, cj.part_sc[k], cj.part_ss[k]);
            if (cj.part_pk[k] > pk) pk = cj.part_pk[k];
        }
        *h_rms_out = sqrt(h2 / (double)N);
        *m_rms_out = sqrt(m2 / (double)N);
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_gr_bssn_f32(
    const float *state_in, float *state_out, float *constraints_out,
    const bm_gr_bssn_params *params, bm_gr_info *info)
{
    bm_status st = bm_gr_bssn_params_check(params);
    if (st != BM_OK) return st;
    if (state_in == NULL || state_out == NULL) return BM_ERR_ARG;

    const size_t N = (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
    const size_t sz_st = (size_t)BM_GR_BSSN_FIELDS * N * sizeof(float);
    const size_t sz_co =
        constraints_out != NULL ? 4u * N * sizeof(float) : 0u;
    gr_ptr_range ins[1] = {{state_in, sz_st}};
    gr_ptr_range outs[2] = {{state_out, sz_st}, {constraints_out, sz_co}};
    if (check_cpu_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

    // Input validation: NONFINITE > RANGE
    if (!gr_all_finite_f32(state_in, (size_t)BM_GR_BSSN_FIELDS * N)) {
        return BM_ERR_NONFINITE;
    }
    for (size_t i = 0u; i < N; i++) {
        float gt[6] = {
            state_in[1u * N + i], state_in[2u * N + i], state_in[3u * N + i],
            state_in[4u * N + i], state_in[5u * N + i], state_in[6u * N + i]};
        float det = sym3_det(gt);
        float alpha = state_in[17u * N + i];
        if (!isfinite(det) || !isfinite(alpha)) return BM_ERR_NONFINITE;
        if (!(det > 1e-20f) || !(gt[0] > 0.0f) ||
            !(gt[0] * gt[3] - gt[1] * gt[1] > 0.0f) || !(alpha > 0.0f)) {
            return BM_ERR_RANGE;
        }
    }

    int sl_acc = -1, sl_t0 = -1, sl_t1 = -1;
    float *u_acc = (float *)gr_scratch_alloc(sz_st, &sl_acc);
    float *u_t0 = (float *)gr_scratch_alloc(sz_st, &sl_t0);
    float *u_t1 = (float *)gr_scratch_alloc(sz_st, &sl_t1);
    if (u_acc == NULL || u_t0 == NULL || u_t1 == NULL) {
        gr_scratch_free(u_acc, sl_acc);
        gr_scratch_free(u_t0, sl_t0);
        gr_scratch_free(u_t1, sl_t1);
        return BM_ERR_MEMORY;
    }

    uint32_t parts = resolve_threads(params->threads, params->nz, 1u);
    const float *cur_base = state_in;
    for (uint32_t step = 0u; step < params->n_steps; step++) {
        for (uint32_t sg = 0u; sg < 4u; sg++) {
            bssn_stage_job sj;
            memset(&sj, 0, sizeof sj);
            sj.u_base = cur_base;
            sj.u_in = (sg == 0u) ? cur_base : ((sg & 1u) ? u_t0 : u_t1);
            sj.u_acc = u_acc;
            sj.u_next = (sg == 3u) ? state_out : ((sg & 1u) ? u_t1 : u_t0);
            sj.p = params;
            sj.N = N;
            sj.stage = sg;
            sj.parts = parts;
            atomic_init(&sj.err_flags, 0u);
            if (parts <= 1u) {
                bssn_stage_worker(&sj, 0u);
            } else {
                bm_sme_pool_run(bssn_stage_worker, &sj, parts);
            }
            uint32_t fl =
                atomic_load_explicit(&sj.err_flags, memory_order_relaxed);
            if (fl != 0u) {
                gr_scratch_free(u_acc, sl_acc);
                gr_scratch_free(u_t0, sl_t0);
                gr_scratch_free(u_t1, sl_t1);
                return flags_to_status(fl);
            }
        }
        cur_base = state_out;
    }

    gr_scratch_free(u_acc, sl_acc);
    gr_scratch_free(u_t0, sl_t0);
    gr_scratch_free(u_t1, sl_t1);

    double h_rms = 0.0, m_rms = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    if (constraints_out != NULL || info != NULL) {
        st = bm_gr_cpu_bssn_stats(
            state_out, constraints_out, params, info != NULL ? &h_rms : NULL,
            info != NULL ? &m_rms : NULL, info != NULL ? &sc : NULL,
            info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
        if (st != BM_OK) return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)N;
        info->iterations = params->n_steps;
        info->counts[0] = params->nx;
        info->counts[1] = params->ny;
        info->counts[2] = params->nz;
        info->counts[3] = BM_GR_BSSN_FIELDS;
        info->total_value = h_rms;
        info->aux_value = m_rms;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)BM_GR_BSSN_FIELDS * N);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3: 3.5PN TaylorT4 Binary Inspiral & GW Strain Template Bank
// ===========================================================================

typedef struct pn_coeffs {
    float pref_x;
    float inv_m;
    float a2;
    float a3;
    float a4;
    float a5;
    float a6;
    float a6l;
    float a7;
    float amp_scale;
    float h0p;
    float h0c;
    float h05p1;
    float h05p3;
    float h05c1;
    float h05c3;
    float h1p2;
    float h1p4;
    float h1c2;
    float h1c4;
    uint32_t pn_order;
} pn_coeffs;

static inline void pn_build_coeffs(float m1, float m2, float chi1, float chi2,
                                   float dist_l, float incl, uint32_t pn_order,
                                   pn_coeffs *c)
{
    double M = (double)m1 + (double)m2;
    double nu = ((double)m1 * (double)m2) / (M * M);
    double delta = ((double)m1 - (double)m2) / M;
    double chi_s = 0.5 * ((double)chi1 + (double)chi2);
    double chi_a = 0.5 * ((double)chi1 - (double)chi2);
    double f1 = (double)m1 / M;
    double f2 = (double)m2 / M;
    double pi = GR_PI;
    double pi2 = pi * pi;

    c->pref_x = (float)((64.0 * nu) / (5.0 * M));
    c->inv_m = (float)(1.0 / M);
    c->a2 = pn_order >= 2u ? (float)(-743.0 / 336.0 - 2.75 * nu) : 0.0f;
    double a3_ns = 4.0 * pi;
    double a3_s = -(1.0 / 12.0) *
                  ((113.0 - 76.0 * nu) * chi_s + 113.0 * delta * chi_a);
    c->a3 = pn_order >= 3u ? (float)(a3_ns + a3_s) : 0.0f;
    double a4_ns = 34103.0 / 18144.0 + (13661.0 / 2016.0) * nu +
                   (59.0 / 18.0) * nu * nu;
    double a4_s = (81.0 / 16.0) * (f1 * f1 * (double)chi1 * (double)chi1 +
                                   f2 * f2 * (double)chi2 * (double)chi2) +
                  (79.0 / 8.0) * nu * (double)chi1 * (double)chi2;
    c->a4 = pn_order >= 4u ? (float)(a4_ns + a4_s) : 0.0f;
    c->a5 = pn_order >= 5u ? (float)(-pi * (4159.0 / 672.0 + (189.0 / 8.0) * nu))
                           : 0.0f;
    double a6_0 = 16447322263.0 / 139708800.0 + (16.0 / 3.0) * pi2 -
                  (1712.0 / 105.0) * GR_EULER_GAMMA -
                  (856.0 / 105.0) * log(16.0);
    double a6_1 = (-56198689.0 / 217728.0 + (451.0 / 48.0) * pi2) * nu +
                  (541.0 / 896.0) * nu * nu - (5605.0 / 2592.0) * nu * nu * nu;
    c->a6 = pn_order >= 6u ? (float)(a6_0 + a6_1) : 0.0f;
    c->a6l = pn_order >= 6u ? (float)(-856.0 / 105.0) : 0.0f;
    c->a7 = pn_order >= 7u
                ? (float)(pi * (-4415.0 / 4032.0 + (358675.0 / 6048.0) * nu +
                                (91495.0 / 1512.0) * nu * nu))
                : 0.0f;

    double ci = cos((double)incl);
    double si = sin((double)incl);
    double ci2 = ci * ci;
    double ci4 = ci2 * ci2;
    double si2 = si * si;

    c->amp_scale = (float)((4.0 * M * nu) / (double)dist_l);
    c->h0p = (float)(-0.5 * (1.0 + ci2));
    c->h0c = (float)(-ci);
    if (pn_order >= 1u) {
        c->h05p1 = (float)(-(si * delta / 8.0) * (5.0 + ci2));
        c->h05p3 = (float)(+(si * delta / 8.0) * 9.0 * (1.0 + ci2));
        c->h05c1 = (float)(-(0.75 * si * ci * delta));
        c->h05c3 = (float)(+(2.25 * si * ci * delta));
    } else {
        c->h05p1 = c->h05p3 = c->h05c1 = c->h05c3 = 0.0f;
    }
    if (pn_order >= 2u) {
        c->h1p2 =
            (float)((19.0 + 9.0 * ci2 - 2.0 * ci4 -
                     nu * (19.0 - 11.0 * ci2 - 6.0 * ci4)) /
                    12.0);
        c->h1p4 = (float)(-(4.0 / 3.0) * si2 * (1.0 + ci2) * (1.0 - 3.0 * nu));
        c->h1c2 = (float)(ci * (17.0 - 4.0 * ci2 - nu * (13.0 - 12.0 * ci2)) /
                          6.0);
        c->h1c4 = (float)(-(8.0 / 3.0) * ci * si2 * (1.0 - 3.0 * nu));
    } else {
        c->h1p2 = c->h1p4 = c->h1c2 = c->h1c4 = 0.0f;
    }
    c->pn_order = pn_order;
}

static inline float pn_dxdt(float x, const pn_coeffs *c)
{
    float v = sqrtf(x);
    float x2 = x * x;
    float x3 = x2 * x;
    float x5 = x3 * x2;
    float poly = 1.0f;
    if (c->pn_order >= 2u) poly = fmaf(c->a2, x, poly);
    if (c->pn_order >= 3u) poly = fmaf(c->a3, x * v, poly);
    if (c->pn_order >= 4u) poly = fmaf(c->a4, x2, poly);
    if (c->pn_order >= 5u) poly = fmaf(c->a5, x2 * v, poly);
    if (c->pn_order >= 6u) {
        poly = fmaf(fmaf(c->a6l, logf(x), c->a6), x3, poly);
    }
    if (c->pn_order >= 7u) poly = fmaf(c->a7, x3 * v, poly);
    return c->pref_x * x5 * poly;
}

static inline void pn_eval_strain(float x, float phi, const pn_coeffs *c,
                                  float *hp_out, float *hc_out)
{
    float c1 = cosf(phi), s1 = sinf(phi);
    float c2 = fmaf(c1, c1, -s1 * s1);
    float s2 = 2.0f * s1 * c1;
    float hp = c->h0p * c2;
    float hc = c->h0c * s2;
    if (c->pn_order >= 1u) {
        float v = sqrtf(x);
        float c3 = fmaf(c2, c1, -s2 * s1);
        float s3 = fmaf(s2, c1, c2 * s1);
        hp = fmaf(v, fmaf(c->h05p1, c1, c->h05p3 * c3), hp);
        hc = fmaf(v, fmaf(c->h05c1, s1, c->h05c3 * s3), hc);
    }
    if (c->pn_order >= 2u) {
        float c4 = fmaf(c2, c2, -s2 * s2);
        float s4 = 2.0f * s2 * c2;
        hp = fmaf(x, fmaf(c->h1p2, c2, c->h1p4 * c4), hp);
        hc = fmaf(x, fmaf(c->h1c2, s2, c->h1c4 * s4), hc);
    }
    float amp = c->amp_scale * x;
    *hp_out = amp * hp;
    *hc_out = amp * hc;
}

typedef struct pn_job {
    const float *binaries_in;
    float *h_plus_out;
    float *h_cross_out;
    float *x_out;
    float *phase_out;
    const bm_gr_pn_waveform_params *p;
    uint32_t b0, b1, parts;
    int want_stats;
    _Atomic uint32_t err_flags;
    double part_tot[BM_SME_MAX_THREADS];
    double part_aux[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
    uint32_t part_isco[BM_SME_MAX_THREADS];
} pn_job;

static void pn_worker(void *ctx, uint32_t idx)
{
    pn_job *j = (pn_job *)ctx;
    uint32_t total = j->b1 - j->b0;
    uint32_t s = j->b0 + (uint32_t)(((uint64_t)total * idx) / j->parts);
    uint32_t e = j->b0 + (uint32_t)(((uint64_t)total * (idx + 1u)) / j->parts);
    const uint32_t T = j->p->n_samples;
    const uint32_t nsub = j->p->n_substeps;
    const float h_sub = j->p->dt / (float)nsub;
    const float h_half = 0.5f * h_sub;
    const float h6 = h_sub * (1.0f / 6.0f);
    const float x_isco = j->p->x_isco;

    uint32_t fl = 0u;
    uint32_t isco_hits = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = s; b < e; b++) {
        const float *bp = j->binaries_in + (size_t)b * 8u;
        int bad_nf = 0;
        for (int k = 0; k < 8; k++) {
            if (!isfinite(bp[k])) bad_nf = 1;
        }
        if (bad_nf) {
            fl |= GR_ST_NONFINITE;
            continue;
        }
        float m1 = bp[0], m2 = bp[1], chi1 = bp[2], chi2 = bp[3];
        float dist_l = bp[4], incl = bp[5], x = bp[6], phi = bp[7];
        if (!(m1 > 0.0f) || !(m2 > 0.0f) || fabsf(chi1) > 1.0f ||
            fabsf(chi2) > 1.0f || !(dist_l > 0.0f) || !(x > 0.0f) ||
            !(x < x_isco)) {
            fl |= GR_ST_RANGE;
            continue;
        }

        pn_coeffs c;
        pn_build_coeffs(m1, m2, chi1, chi2, dist_l, incl, j->p->pn_order, &c);
        if (!isfinite(c.pref_x) || !isfinite(c.inv_m) ||
            !isfinite(c.amp_scale)) {
            fl |= GR_ST_NONFINITE;
            continue;
        }

        float *hp_row = j->h_plus_out + (size_t)b * T;
        float *hc_row = j->h_cross_out + (size_t)b * T;
        float *x_row = j->x_out != NULL ? (j->x_out + (size_t)b * T) : NULL;
        float *ph_row =
            j->phase_out != NULL ? (j->phase_out + (size_t)b * T) : NULL;

        int ended = 0;
        for (uint32_t t = 0u; t < T; t++) {
            float hp = 0.0f, hc = 0.0f;
            if (!ended) {
                pn_eval_strain(x, phi, &c, &hp, &hc);
                if (!isfinite(hp) || !isfinite(hc)) {
                    fl |= GR_ST_NONFINITE;
                    ended = 1;
                    hp = 0.0f;
                    hc = 0.0f;
                }
            }
            hp_row[t] = hp;
            hc_row[t] = hc;
            if (x_row != NULL) x_row[t] = ended ? x_isco : x;
            if (ph_row != NULL) ph_row[t] = phi;

            if (j->want_stats) {
                double dhp = (double)hp, dhc = (double)hc;
                tot += dhp * dhp + dhc * dhc;
                double ah = fabs(dhp);
                if (ah > pk) pk = ah;
                ssq_add_d(&sc, &ss, dhp);
            }

            if (!ended && t + 1u < T) {
                for (uint32_t sub = 0u; sub < nsub; sub++) {
                    float kx1 = pn_dxdt(x, &c);
                    float kp1 = c.inv_m * x * sqrtf(x);
                    if (!isfinite(kx1) || !isfinite(kp1)) {
                        fl |= GR_ST_NONFINITE;
                        ended = 1;
                        break;
                    }
                    if (!(kx1 > 0.0f)) {
                        ended = 1;
                        break;
                    }
                    float x2 = fmaf(h_half, kx1, x);
                    if (!isfinite(x2)) {
                        fl |= GR_ST_NONFINITE;
                        ended = 1;
                        break;
                    }
                    if (x2 >= x_isco || !(x2 > 0.0f)) {
                        x = x_isco;
                        ended = 1;
                        isco_hits++;
                        break;
                    }
                    float kx2 = pn_dxdt(x2, &c);
                    float kp2 = c.inv_m * x2 * sqrtf(x2);
                    float x3 = fmaf(h_half, kx2, x);
                    if (!isfinite(x3)) {
                        fl |= GR_ST_NONFINITE;
                        ended = 1;
                        break;
                    }
                    if (x3 >= x_isco || !(x3 > 0.0f)) {
                        x = x_isco;
                        ended = 1;
                        isco_hits++;
                        break;
                    }
                    float kx3 = pn_dxdt(x3, &c);
                    float kp3 = c.inv_m * x3 * sqrtf(x3);
                    float x4 = fmaf(h_sub, kx3, x);
                    if (!isfinite(x4)) {
                        fl |= GR_ST_NONFINITE;
                        ended = 1;
                        break;
                    }
                    if (x4 >= x_isco || !(x4 > 0.0f)) {
                        x = x_isco;
                        ended = 1;
                        isco_hits++;
                        break;
                    }
                    float kx4 = pn_dxdt(x4, &c);
                    float kp4 = c.inv_m * x4 * sqrtf(x4);

                    x = fmaf(h6, kx1 + 2.0f * (kx2 + kx3) + kx4, x);
                    phi = fmaf(h6, kp1 + 2.0f * (kp2 + kp3) + kp4, phi);
                    if (!isfinite(x) || !isfinite(phi)) {
                        fl |= GR_ST_NONFINITE;
                        ended = 1;
                        break;
                    }
                    if (x >= x_isco) {
                        x = x_isco;
                        ended = 1;
                        isco_hits++;
                        break;
                    }
                }
            }
        }
        if (j->want_stats) aux += (double)x;
    }
    if (fl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, fl, memory_order_relaxed);
    }
    if (j->want_stats) {
        j->part_tot[idx] = tot;
        j->part_aux[idx] = aux;
        j->part_sc[idx] = sc;
        j->part_ss[idx] = ss;
        j->part_pk[idx] = pk;
        j->part_isco[idx] = isco_hits;
    }
}

GR_HIDDEN bm_status bm_gr_cpu_pn_waveform_range(
    const float *binaries_in, float *h_plus_out, float *h_cross_out,
    float *x_out, float *phase_out, const bm_gr_pn_waveform_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out, uint32_t *isco_hits_out)
{
    if (b0 >= b1) return BM_OK;
    pn_job job;
    memset(&job, 0, sizeof job);
    job.binaries_in = binaries_in;
    job.h_plus_out = h_plus_out;
    job.h_cross_out = h_cross_out;
    job.x_out = x_out;
    job.phase_out = phase_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.parts = resolve_threads(params->threads, b1 - b0, 4u);
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.err_flags, 0u);

    if (job.parts <= 1u) {
        pn_worker(&job, 0u);
    } else {
        bm_sme_pool_run(pn_worker, &job, job.parts);
    }
    uint32_t fl = atomic_load_explicit(&job.err_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (job.want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t ih = 0u;
        for (uint32_t k = 0u; k < job.parts; k++) {
            tot += job.part_tot[k];
            aux += job.part_aux[k];
            ssq_merge_d(&sc, &ss, job.part_sc[k], job.part_ss[k]);
            if (job.part_pk[k] > pk) pk = job.part_pk[k];
            ih += job.part_isco[k];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
        if (isco_hits_out != NULL) *isco_hits_out = ih;
    }
    return BM_OK;
}

bm_status bm_cpu_gr_pn_waveform_f32(
    const float *binaries_in, float *h_plus_out, float *h_cross_out,
    float *x_out, float *phase_out, const bm_gr_pn_waveform_params *params,
    bm_gr_info *info)
{
    bm_status st = bm_gr_pn_waveform_params_check(params);
    if (st != BM_OK) return st;
    if (binaries_in == NULL || h_plus_out == NULL || h_cross_out == NULL) {
        return BM_ERR_ARG;
    }

    size_t sz_in = (size_t)params->n_templates * 8u * sizeof(float);
    size_t sz_out =
        (size_t)params->n_templates * (size_t)params->n_samples * sizeof(float);
    gr_ptr_range ins[1] = {{binaries_in, sz_in}};
    gr_ptr_range outs[4] = {
        {h_plus_out, sz_out},
        {h_cross_out, sz_out},
        {x_out, x_out != NULL ? sz_out : 0u},
        {phase_out, phase_out != NULL ? sz_out : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t isco_hits = 0u;
    st = bm_gr_cpu_pn_waveform_range(
        binaries_in, h_plus_out, h_cross_out, x_out, phase_out, params, 0u,
        params->n_templates, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL,
        info != NULL ? &isco_hits : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_templates;
        info->iterations = params->n_samples;
        info->counts[0] = params->n_templates;
        info->counts[1] = params->n_samples;
        info->counts[2] = isco_hits;
        info->counts[3] = params->pn_order;
        info->total_value = tot;
        info->aux_value = aux / (double)params->n_templates;
        info->output_rms =
            ssq_rms_d(sc, ss, (size_t)params->n_templates * params->n_samples);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4: Batched LIGO/Virgo Matched-Filter Complex SNR & Allen Chi^2
// ===========================================================================

typedef struct gr_fft_plan {
    uint32_t n;
    uint32_t *bitrev;
    float *tw_re;
    float *tw_im;
} gr_fft_plan;

static int gr_fft_plan_init(gr_fft_plan *pl, uint32_t n)
{
    memset(pl, 0, sizeof *pl);
    pl->n = n;
    pl->bitrev = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    pl->tw_re = (float *)malloc((size_t)n * sizeof(float));
    pl->tw_im = (float *)malloc((size_t)n * sizeof(float));
    if (pl->bitrev == NULL || pl->tw_re == NULL || pl->tw_im == NULL) {
        free(pl->bitrev);
        free(pl->tw_re);
        free(pl->tw_im);
        memset(pl, 0, sizeof *pl);
        return 0;
    }
    uint32_t lg = 0u;
    while ((1u << lg) < n) lg++;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t r = 0u, v = i;
        for (uint32_t b = 0u; b < lg; b++) {
            r = (r << 1u) | (v & 1u);
            v >>= 1u;
        }
        pl->bitrev[i] = r;
    }
    pl->tw_re[0] = 1.0f;
    pl->tw_im[0] = 0.0f;
    // Unnormalized inverse (+2*pi*i*k/len) twiddles stored directly
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        for (uint32_t k = 0u; k < half; k++) {
            double a = GR_TWO_PI * (double)k / (double)len;
            pl->tw_re[half + k] = (float)cos(a);
            pl->tw_im[half + k] = (float)sin(a);
        }
    }
    return 1;
}

static void gr_fft_plan_free(gr_fft_plan *pl)
{
    free(pl->bitrev);
    free(pl->tw_re);
    free(pl->tw_im);
    memset(pl, 0, sizeof *pl);
}

// Unnormalized positive-exponent DFT: out[j] = sum_{m=0}^{n-1} in[m] e^{+2pi i m j / n}
static void gr_ifft_unnorm_exec(const gr_fft_plan *pl, float *re, float *im)
{
    const uint32_t n = pl->n;
    const uint32_t *br = pl->bitrev;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t j = br[i];
        if (i < j) {
            float tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            float ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }
    for (uint32_t i = 0u; i < n; i += 2u) {
        float ur = re[i], ui = im[i], vr = re[i + 1u], vi = im[i + 1u];
        re[i] = ur + vr;
        im[i] = ui + vi;
        re[i + 1u] = ur - vr;
        im[i + 1u] = ui - vi;
    }
    if (n >= 4u) {
        for (uint32_t i = 0u; i < n; i += 4u) {
            float ur0 = re[i], ui0 = im[i], vr0 = re[i + 2u], vi0 = im[i + 2u];
            float ur1 = re[i + 1u], ui1 = im[i + 1u];
            float vr1 = re[i + 3u], vi1 = im[i + 3u];
            // +i * (vr1 + i vi1) = -vi1 + i vr1
            float tr1 = -vi1, ti1 = vr1;
            re[i] = ur0 + vr0;
            im[i] = ui0 + vi0;
            re[i + 2u] = ur0 - vr0;
            im[i + 2u] = ui0 - vi0;
            re[i + 1u] = ur1 + tr1;
            im[i + 1u] = ui1 + ti1;
            re[i + 3u] = ur1 - tr1;
            im[i + 3u] = ui1 - ti1;
        }
    }
    for (uint32_t len = 8u; len <= n; len <<= 1u) {
        const uint32_t half = len >> 1u;
        const float *twr = pl->tw_re + half;
        const float *twi = pl->tw_im + half;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < half; k += 4u) {
                float32x4_t wr = vld1q_f32(twr + k);
                float32x4_t wi = vld1q_f32(twi + k);
                float32x4_t ur = vld1q_f32(re + i + k);
                float32x4_t ui = vld1q_f32(im + i + k);
                float32x4_t vr = vld1q_f32(re + i + k + half);
                float32x4_t vi = vld1q_f32(im + i + k + half);
                float32x4_t tr = vfmsq_f32(vmulq_f32(vr, wr), vi, wi);
                float32x4_t ti = vfmaq_f32(vmulq_f32(vr, wi), vi, wr);
                vst1q_f32(re + i + k, vaddq_f32(ur, tr));
                vst1q_f32(im + i + k, vaddq_f32(ui, ti));
                vst1q_f32(re + i + k + half, vsubq_f32(ur, tr));
                vst1q_f32(im + i + k + half, vsubq_f32(ui, ti));
            }
        }
    }
}

typedef struct mf_job {
    const float *strain_fd;
    const float *templates_fd;
    const float *psd;
    float *triggers_out;
    uint32_t *peak_idx_out;
    float *snr_ts_out;
    const bm_gr_matched_filter_params *p;
    const gr_fft_plan *half_pl;
    const float *odd_tw_re;
    const float *odd_tw_im;
    uint32_t k0, k1, parts;
    int want_stats;
    _Atomic uint32_t err_flags;
    double part_tot[BM_SME_MAX_THREADS];
    double part_aux[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
} mf_job;

static void mf_worker(void *ctx, uint32_t idx)
{
    mf_job *j = (mf_job *)ctx;
    uint32_t total = j->k1 - j->k0;
    uint32_t ks = j->k0 + (uint32_t)(((uint64_t)total * idx) / j->parts);
    uint32_t ke = j->k0 + (uint32_t)(((uint64_t)total * (idx + 1u)) / j->parts);
    const uint32_t nfft = j->p->n_fft;
    const uint32_t half = nfft >> 1u;
    const uint32_t stride_c = half + 1u;
    const uint32_t kmin = j->p->k_min;
    const uint32_t kmax = j->p->k_max;
    const uint32_t p_bins = j->p->n_chisq_bins;
    const double four_df = 4.0 * (double)j->p->df;

    int sl_buf = -1;
    float *work = (float *)gr_scratch_alloc(4u * (size_t)half * sizeof(float),
                                            &sl_buf);
    if (work == NULL) {
        atomic_fetch_or_explicit(&j->err_flags, GR_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    float *ev_re = work;
    float *ev_im = work + half;
    float *od_re = work + 2u * half;
    float *od_im = work + 3u * half;

    uint32_t fl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t k = ks; k < ke; k++) {
        const float *hk = j->templates_fd + (size_t)k * 2u * stride_c;
        if (!gr_all_finite_f32(hk, 2u * stride_c)) {
            fl |= GR_ST_NONFINITE;
            continue;
        }
        double sig_sq = 0.0;
        for (uint32_t m = kmin; m <= kmax; m++) {
            double hr = (double)hk[2u * m];
            double hi = (double)hk[2u * m + 1u];
            double sn = (double)j->psd[m];
            sig_sq += four_df * (hr * hr + hi * hi) / sn;
        }
        if (!isfinite(sig_sq)) {
            fl |= GR_ST_NONFINITE;
            continue;
        }
        if (!(sig_sq > 0.0)) {
            fl |= GR_ST_RANGE;
            continue;
        }
        double sigma = sqrt(sig_sq);
        double scale = four_df / sigma;

        memset(ev_re, 0, (size_t)half * sizeof(float));
        memset(ev_im, 0, (size_t)half * sizeof(float));
        memset(od_re, 0, (size_t)half * sizeof(float));
        memset(od_im, 0, (size_t)half * sizeof(float));
        for (uint32_t m = kmin; m <= kmax; m++) {
            double sr = (double)j->strain_fd[2u * m];
            double si = (double)j->strain_fd[2u * m + 1u];
            double hr = (double)hk[2u * m];
            double hi = (double)hk[2u * m + 1u];
            double sc_m = scale / (double)j->psd[m];
            // s * conj(h) = (sr*hr + si*hi) + i*(si*hr - sr*hi)
            float qr = (float)(sc_m * (sr * hr + si * hi));
            float qi = (float)(sc_m * (si * hr - sr * hi));
            ev_re[m] = qr;
            ev_im[m] = qi;
            float wr = j->odd_tw_re[m];
            float wi = j->odd_tw_im[m];
            od_re[m] = fmaf(qr, wr, -qi * wi);
            od_im[m] = fmaf(qr, wi, qi * wr);
        }

        gr_ifft_unnorm_exec(j->half_pl, ev_re, ev_im);
        gr_ifft_unnorm_exec(j->half_pl, od_re, od_im);

        float best_sq = -1.0f;
        uint32_t best_j = 0u;
        float best_re = 0.0f, best_im = 0.0f;
        float *ts_row =
            j->snr_ts_out != NULL ? (j->snr_ts_out + (size_t)k * 2u * nfft)
                                  : NULL;

        for (uint32_t r = 0u; r < half; r++) {
            float er = ev_re[r], ei = ev_im[r];
            float or_v = od_re[r], oi = od_im[r];
            if (!isfinite(er) || !isfinite(ei) || !isfinite(or_v) ||
                !isfinite(oi)) {
                fl |= GR_ST_NONFINITE;
                break;
            }
            if (ts_row != NULL) {
                ts_row[4u * r + 0u] = er;
                ts_row[4u * r + 1u] = ei;
                ts_row[4u * r + 2u] = or_v;
                ts_row[4u * r + 3u] = oi;
            }
            float esq = fmaf(er, er, ei * ei);
            if (esq > best_sq) {
                best_sq = esq;
                best_j = 2u * r;
                best_re = er;
                best_im = ei;
            }
            float osq = fmaf(or_v, or_v, oi * oi);
            if (osq > best_sq) {
                best_sq = osq;
                best_j = 2u * r + 1u;
                best_re = or_v;
                best_im = oi;
            }
        }
        if ((fl & GR_ST_NONFINITE) != 0u) continue;

        float peak_snr = sqrtf(best_sq > 0.0f ? best_sq : 0.0f);
        float peak_phase = atan2f(best_im, best_re);

        // Exact p-bin Allen chi^2_r at detected coalescence sample best_j
        float chisq_r = 0.0f;
        if (p_bins >= 2u) {
            double bw[BM_GR_MAX_MF_CHISQ_BINS];
            double bzr[BM_GR_MAX_MF_CHISQ_BINS];
            double bzi[BM_GR_MAX_MF_CHISQ_BINS];
            for (uint32_t b = 0u; b < p_bins; b++) {
                bw[b] = 0.0;
                bzr[b] = 0.0;
                bzi[b] = 0.0;
            }
            double cum = 0.0;
            double inv_sig_sq = 1.0 / sig_sq;
            const uint32_t nmask = nfft - 1u;
            const double ang_step = GR_TWO_PI / (double)nfft;
            for (uint32_t m = kmin; m <= kmax; m++) {
                double sr = (double)j->strain_fd[2u * m];
                double si = (double)j->strain_fd[2u * m + 1u];
                double hr = (double)hk[2u * m];
                double hi = (double)hk[2u * m + 1u];
                double sn = (double)j->psd[m];
                double wm = four_df * (hr * hr + hi * hi) / sn;
                double frac = (cum + 0.5 * wm) * inv_sig_sq;
                cum += wm;
                double bf = floor(frac * (double)p_bins);
                uint32_t b = bf <= 0.0 ? 0u
                                       : (bf >= (double)p_bins ? (p_bins - 1u)
                                                               : (uint32_t)bf);
                bw[b] += wm * inv_sig_sq;
                double sc_m = scale / sn;
                double qr = sc_m * (sr * hr + si * hi);
                double qi = sc_m * (si * hr - sr * hi);
                uint32_t rot =
                    (uint32_t)(((uint64_t)m * (uint64_t)best_j) & nmask);
                double ang = (double)rot * ang_step;
                double ca = cos(ang), sa = sin(ang);
                bzr[b] += qr * ca - qi * sa;
                bzi[b] += qr * sa + qi * ca;
            }
            double chi2 = 0.0;
            for (uint32_t b = 0u; b < p_bins; b++) {
                if (bw[b] > 1e-12) {
                    double dr = bzr[b] - bw[b] * (double)best_re;
                    double di = bzi[b] - bw[b] * (double)best_im;
                    chi2 += (dr * dr + di * di) / bw[b];
                }
            }
            chisq_r = (float)(chi2 / (double)(2u * p_bins - 2u));
        }

        float sigma_f = (float)sigma;
        if (!isfinite(sigma_f) || !isfinite(peak_snr) ||
            !isfinite(peak_phase) || !isfinite(chisq_r)) {
            fl |= GR_ST_NONFINITE;
            continue;
        }

        float *to = j->triggers_out + 4u * (size_t)k;
        to[0] = sigma_f;
        to[1] = peak_snr;
        to[2] = peak_phase;
        to[3] = chisq_r;
        j->peak_idx_out[k] = best_j;

        if (j->want_stats) {
            tot += (double)peak_snr;
            aux += (double)chisq_r;
            if ((double)peak_snr > pk) pk = (double)peak_snr;
            ssq_add_d(&sc, &ss, (double)peak_snr);
        }
    }

    gr_scratch_free(work, sl_buf);
    if (fl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, fl, memory_order_relaxed);
    }
    if (j->want_stats) {
        j->part_tot[idx] = tot;
        j->part_aux[idx] = aux;
        j->part_sc[idx] = sc;
        j->part_ss[idx] = ss;
        j->part_pk[idx] = pk;
    }
}

GR_HIDDEN bm_status bm_gr_cpu_matched_filter_range(
    const float *strain_fd, const float *templates_fd, const float *psd,
    float *triggers_out, uint32_t *peak_idx_out, float *snr_ts_out,
    const bm_gr_matched_filter_params *params, uint32_t k0, uint32_t k1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (k0 >= k1) return BM_OK;
    const uint32_t nfft = params->n_fft;
    const uint32_t half = nfft >> 1u;
    const uint32_t stride_c = half + 1u;

    // Validate finiteness across ALL inputs before range checks (NONFINITE > RANGE)
    if (!gr_all_finite_f32(strain_fd, 2u * stride_c) ||
        !gr_all_finite_f32(psd, stride_c)) {
        return BM_ERR_NONFINITE;
    }
    for (uint32_t k = k0; k < k1; k++) {
        if (!gr_all_finite_f32(templates_fd + (size_t)k * 2u * stride_c,
                               2u * stride_c)) {
            return BM_ERR_NONFINITE;
        }
    }
    for (uint32_t m = params->k_min; m <= params->k_max; m++) {
        if (!(psd[m] > 0.0f)) return BM_ERR_RANGE;
    }

    gr_fft_plan half_pl;
    if (!gr_fft_plan_init(&half_pl, half)) return BM_ERR_MEMORY;
    float *odd_re = (float *)malloc((size_t)half * sizeof(float));
    float *odd_im = (float *)malloc((size_t)half * sizeof(float));
    if (odd_re == NULL || odd_im == NULL) {
        free(odd_re);
        free(odd_im);
        gr_fft_plan_free(&half_pl);
        return BM_ERR_MEMORY;
    }
    for (uint32_t m = 0u; m < half; m++) {
        double a = GR_TWO_PI * (double)m / (double)nfft;
        odd_re[m] = (float)cos(a);
        odd_im[m] = (float)sin(a);
    }

    mf_job job;
    memset(&job, 0, sizeof job);
    job.strain_fd = strain_fd;
    job.templates_fd = templates_fd;
    job.psd = psd;
    job.triggers_out = triggers_out;
    job.peak_idx_out = peak_idx_out;
    job.snr_ts_out = snr_ts_out;
    job.p = params;
    job.half_pl = &half_pl;
    job.odd_tw_re = odd_re;
    job.odd_tw_im = odd_im;
    job.k0 = k0;
    job.k1 = k1;
    job.parts = resolve_threads(params->threads, k1 - k0, 2u);
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.err_flags, 0u);

    if (job.parts <= 1u) {
        mf_worker(&job, 0u);
    } else {
        bm_sme_pool_run(mf_worker, &job, job.parts);
    }

    free(odd_re);
    free(odd_im);
    gr_fft_plan_free(&half_pl);

    uint32_t fl = atomic_load_explicit(&job.err_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (job.want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t k = 0u; k < job.parts; k++) {
            tot += job.part_tot[k];
            aux += job.part_aux[k];
            ssq_merge_d(&sc, &ss, job.part_sc[k], job.part_ss[k]);
            if (job.part_pk[k] > pk) pk = job.part_pk[k];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_gr_matched_filter_f32(
    const float *strain_fd, const float *templates_fd, const float *psd,
    float *triggers_out, uint32_t *peak_idx_out, float *snr_ts_out,
    const bm_gr_matched_filter_params *params, bm_gr_info *info)
{
    bm_status st = bm_gr_matched_filter_params_check(params);
    if (st != BM_OK) return st;
    if (strain_fd == NULL || templates_fd == NULL || psd == NULL ||
        triggers_out == NULL || peak_idx_out == NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t K = params->n_templates;
    const uint32_t nfft = params->n_fft;
    const size_t stride_c = (size_t)(nfft >> 1u) + 1u;
    size_t sz_s = 2u * stride_c * sizeof(float);
    size_t sz_h = (size_t)K * 2u * stride_c * sizeof(float);
    size_t sz_psd = stride_c * sizeof(float);
    size_t sz_tr = (size_t)K * 4u * sizeof(float);
    size_t sz_pi = (size_t)K * sizeof(uint32_t);
    size_t sz_ts =
        snr_ts_out != NULL ? (size_t)K * 2u * (size_t)nfft * sizeof(float) : 0u;
    gr_ptr_range ins[3] = {{strain_fd, sz_s}, {templates_fd, sz_h}, {psd, sz_psd}};
    gr_ptr_range outs[3] = {
        {triggers_out, sz_tr}, {peak_idx_out, sz_pi}, {snr_ts_out, sz_ts}};
    if (check_cpu_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_gr_cpu_matched_filter_range(
        strain_fd, templates_fd, psd, triggers_out, peak_idx_out, snr_ts_out,
        params, 0u, K, info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = K;
        info->iterations = nfft;
        info->counts[0] = K;
        info->counts[1] = nfft;
        info->counts[2] = params->n_chisq_bins;
        info->counts[3] = params->k_max - params->k_min + 1u;
        info->total_value = tot / (double)K;
        info->aux_value = aux / (double)K;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)K);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 5: TOV Relativistic Neutron-Star Structure & Tidal Love k_2 / Lambda
// ===========================================================================

typedef struct tov_eos_tab {
    uint32_t n_segs;
    bm_gr_tov_eos mode;
    double k[BM_GR_MAX_TOV_EOS_SEGS];
    double gam[BM_GR_MAX_TOV_EOS_SEGS];
    double inv_gam[BM_GR_MAX_TOV_EOS_SEGS];
    double inv_gm1[BM_GR_MAX_TOV_EOS_SEGS];
    double p_div[BM_GR_MAX_TOV_EOS_SEGS];
    double a_off[BM_GR_MAX_TOV_EOS_SEGS];
    double rho_div[BM_GR_MAX_TOV_EOS_SEGS];
} tov_eos_tab;

GR_HIDDEN void bm_gr_tov_eos_prep(const bm_gr_tov_params *p, double *p_div_out,
                                  double *a_off_out)
{
    uint32_t ns = p->n_eos_segs;
    p_div_out[0] = 0.0;
    a_off_out[0] = 0.0;
    if (p->eos_mode == BM_GR_EOS_INCOMPRESSIBLE) return;
    for (uint32_t i = 1u; i < ns; i++) {
        double rt = (double)p->eos_rho_div[i];
        double kp = (double)p->eos_k[i - 1u];
        double gp = (double)p->eos_gamma[i - 1u];
        double kc = (double)p->eos_k[i];
        double gc = (double)p->eos_gamma[i];
        double pt = kp * pow(rt, gp);
        p_div_out[i] = pt;
        a_off_out[i] = a_off_out[i - 1u] +
                       (kp / (gp - 1.0)) * pow(rt, gp - 1.0) -
                       (kc / (gc - 1.0)) * pow(rt, gc - 1.0);
    }
}

static inline void tov_eos_build(const bm_gr_tov_params *p, tov_eos_tab *t)
{
    memset(t, 0, sizeof *t);
    t->n_segs = p->n_eos_segs;
    t->mode = p->eos_mode;
    for (uint32_t i = 0u; i < t->n_segs; i++) {
        t->k[i] = (double)p->eos_k[i];
        t->gam[i] = (double)p->eos_gamma[i];
        t->rho_div[i] = (double)p->eos_rho_div[i];
        t->inv_gam[i] = (t->mode == BM_GR_EOS_POLYTROPE) ? (1.0 / t->gam[i]) : 0.0;
        t->inv_gm1[i] =
            (t->mode == BM_GR_EOS_POLYTROPE) ? (1.0 / (t->gam[i] - 1.0)) : 0.0;
    }
    bm_gr_tov_eos_prep(p, t->p_div, t->a_off);
}

static inline void tov_eos_eval(const tov_eos_tab *t, double P, double *eps_out,
                                double *deps_dp_out)
{
    if (t->mode == BM_GR_EOS_INCOMPRESSIBLE) {
        *eps_out = t->k[0];
        *deps_dp_out = 0.0;
        return;
    }
    if (!(P > 0.0)) {
        *eps_out = 0.0;
        *deps_dp_out = 0.0;
        return;
    }
    uint32_t seg = 0u;
    for (uint32_t i = 1u; i < t->n_segs; i++) {
        if (P >= t->p_div[i]) seg = i;
    }
    double q = P / t->k[seg];
    double rho = (t->gam[seg] == 2.0) ? sqrt(q) : pow(q, t->inv_gam[seg]);
    double eps = (1.0 + t->a_off[seg]) * rho + P * t->inv_gm1[seg];
    *eps_out = eps;
    *deps_dp_out = (eps + P) / (t->gam[seg] * P);
}

static inline double tov_central_p(const tov_eos_tab *t, double rho_in)
{
    if (t->mode == BM_GR_EOS_INCOMPRESSIBLE) return rho_in;
    uint32_t seg = 0u;
    for (uint32_t i = 1u; i < t->n_segs; i++) {
        if (rho_in >= t->rho_div[i]) seg = i;
    }
    return t->k[seg] * pow(rho_in, t->gam[seg]);
}

static inline int tov_rhs(const tov_eos_tab *t, double r, double P, double m,
                          double y, double *dP, double *dm, double *dnu,
                          double *dy)
{
    if (!(P > 0.0) || !(r > 0.0)) return 0;
    double metric = r - 2.0 * m;
    if (!(metric > 1e-12 * r)) return 0;
    double eps = 0.0, deps_dp = 0.0;
    tov_eos_eval(t, P, &eps, &deps_dp);
    double r2 = r * r;
    double r3 = r2 * r;
    double fpi_r2 = GR_FOUR_PI * r2;
    double num = m + GR_FOUR_PI * r3 * P;
    double inv_rm = 1.0 / (r * metric);
    double dnu_v = 2.0 * num * inv_rm;
    *dm = fpi_r2 * eps;
    *dP = -(eps + P) * num * inv_rm;
    *dnu = dnu_v;

    double inv_f = r / metric; // 1 / (1 - 2m/r)
    double u = y - 2.0;
    double dy_num = (-u * (5.0 + u) + (2.0 * m / r) * y * y +
                     fpi_r2 * y * (eps - P)) *
                    inv_f / r;
    double dy_src = -GR_FOUR_PI * r *
                        (5.0 * eps + 9.0 * P + (eps + P) * deps_dp) * inv_f +
                    r * dnu_v * dnu_v;
    *dy = dy_num + dy_src;
    return isfinite(*dP) && isfinite(*dm) && isfinite(*dnu) && isfinite(*dy);
}

static inline int tov_rk4_step(const tov_eos_tab *t, double r, double h,
                               double P, double m, double nu, double y,
                               double *Pn, double *mn, double *nun, double *yn)
{
    double kP1, km1, kn1, ky1;
    if (!tov_rhs(t, r, P, m, y, &kP1, &km1, &kn1, &ky1)) return 0;
    double hh = 0.5 * h;
    double P2 = P + hh * kP1, m2 = m + hh * km1, y2 = y + hh * ky1;
    double kP2, km2, kn2, ky2;
    if (!tov_rhs(t, r + hh, P2, m2, y2, &kP2, &km2, &kn2, &ky2)) return 0;
    double P3 = P + hh * kP2, m3 = m + hh * km2, y3 = y + hh * ky2;
    double kP3, km3, kn3, ky3;
    if (!tov_rhs(t, r + hh, P3, m3, y3, &kP3, &km3, &kn3, &ky3)) return 0;
    double P4 = P + h * kP3, m4 = m + h * km3, y4 = y + h * ky3;
    double kP4, km4, kn4, ky4;
    if (!tov_rhs(t, r + h, P4, m4, y4, &kP4, &km4, &kn4, &ky4)) return 0;

    double h6 = h / 6.0;
    *Pn = P + h6 * (kP1 + 2.0 * (kP2 + kP3) + kP4);
    *mn = m + h6 * (km1 + 2.0 * (km2 + km3) + km4);
    *nun = nu + h6 * (kn1 + 2.0 * (kn2 + kn3) + kn4);
    *yn = y + h6 * (ky1 + 2.0 * (ky2 + ky3) + ky4);
    return isfinite(*Pn) && isfinite(*mn) && isfinite(*nun) && isfinite(*yn);
}

// Cancellation-free Hinderer k_2(C, y_R) and Lambda = (2/3) * k_2 * C^-5.
static inline void tov_hinderer_k2_lambda(double C, double yR, double *k2_out,
                                          double *lam_out)
{
    if (!(C > 0.0) || C >= 0.499999 || !isfinite(C) || !isfinite(yR)) {
        *k2_out = 0.0;
        *lam_out = 0.0;
        return;
    }
    double om2c = 1.0 - 2.0 * C;
    double num_f = 1.6 * om2c * om2c * (2.0 - yR + 2.0 * C * (yR - 1.0));
    double den_over_c5 = 0.0;
    if (C <= 0.08) {
        double A = 2.0 - yR;
        double B = 2.0 * (yR - 1.0);
        double c0 = 3.0 * A;
        double c1 = 3.0 * (B - 4.0 * A);
        double c2 = 12.0 * (A - B);
        double c3 = 12.0 * B;
        double sum = 3.2 * (3.0 + yR); // exact k = 5 term
        double pow_c = C;
        double pow2 = 64.0; // 2^6
        for (int k = 6; k <= 16; k++) {
            double Lk = -pow2 / (double)k;
            double Lkm1 = -(pow2 * 0.5) / (double)(k - 1);
            double Lkm2 = -(pow2 * 0.25) / (double)(k - 2);
            double Lkm3 = -(pow2 * 0.125) / (double)(k - 3);
            double dk = c0 * Lk + c1 * Lkm1 + c2 * Lkm2 + c3 * Lkm3;
            sum += dk * pow_c;
            pow_c *= C;
            pow2 *= 2.0;
        }
        den_over_c5 = sum;
    } else {
        double C2 = C * C, C3 = C2 * C, C5 = C3 * C2;
        double D = 2.0 * C * (6.0 - 3.0 * yR + 3.0 * C * (5.0 * yR - 8.0)) +
                   4.0 * C3 *
                       (13.0 - 11.0 * yR + C * (3.0 * yR - 2.0) +
                        2.0 * C2 * (1.0 + yR)) +
                   3.0 * om2c * om2c * (2.0 - yR + 2.0 * C * (yR - 1.0)) *
                       log(om2c);
        den_over_c5 = D / C5;
    }
    if (fabs(den_over_c5) < 1e-30 || !isfinite(den_over_c5)) {
        *k2_out = 0.0;
        *lam_out = 0.0;
        return;
    }
    double k2_val = num_f / den_over_c5;
    double C2 = C * C;
    double C5 = C2 * C2 * C;
    *k2_out = k2_val;
    *lam_out = (2.0 / 3.0) * k2_val / C5;
}

static inline uint32_t tov_integrate_one(float star_in, const tov_eos_tab *eos,
                                         const bm_gr_tov_params *p,
                                         float out8[8])
{
    if (!isfinite(star_in)) return GR_ST_NONFINITE;
    if (!(star_in > 0.0f)) return GR_ST_RANGE;

    const double dr = (double)p->dr;
    double Pc = tov_central_p(eos, (double)star_in);
    if (!isfinite(Pc) || !isfinite((float)Pc)) return GR_ST_NONFINITE;
    if (!(Pc > 0.0)) return GR_ST_RANGE;
    double eps_c = 0.0, deps_c = 0.0;
    tov_eos_eval(eos, Pc, &eps_c, &deps_c);
    if (!isfinite(eps_c) || !isfinite((float)eps_c)) return GR_ST_NONFINITE;
    if (!(eps_c > 0.0)) return GR_ST_RANGE;

    double r0 = 0.02 * dr;
    double r02 = r0 * r0;
    double P = Pc - (2.0 * GR_PI / 3.0) * (eps_c + Pc) * (eps_c + 3.0 * Pc) * r02;
    int do_ramp = 1;
    if (!(P > 0.5 * Pc)) {
        r0 = 1e-4 * dr;
        r02 = r0 * r0;
        P = Pc - (2.0 * GR_PI / 3.0) * (eps_c + Pc) * (eps_c + 3.0 * Pc) * r02;
        do_ramp = 0;
    }
    double r = r0;
    double m = (GR_FOUR_PI / 3.0) * eps_c * r02 * r0;
    double nu = (GR_FOUR_PI / 3.0) * (eps_c + 3.0 * Pc) * r02;
    double y = 2.0 - (GR_FOUR_PI / 7.0) *
                         (eps_c / 3.0 + 11.0 * Pc + (eps_c + Pc) * deps_c) *
                         r02;
    const double P_tol = 1e-10 * Pc;

    // Geometric startup ramp from r0 = 0.02*dr to 1.0*dr so h/r <= 1 across r->0
    if (do_ramp) {
        static const double ramp_f[6] = {0.02, 0.04, 0.08, 0.16, 0.32, 0.36};
        for (int rs = 0; rs < 6; rs++) {
            double hr = ramp_f[rs] * dr;
            double Pn, mn, nun, yn;
            if (!tov_rk4_step(eos, r, hr, P, m, nu, y, &Pn, &mn, &nun, &yn) ||
                Pn <= P_tol) {
                break;
            }
            r += hr;
            P = Pn;
            m = mn;
            nu = nun;
            y = yn;
        }
    }

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        double Pn, mn, nun, yn;
        int ok = tov_rk4_step(eos, r, dr, P, m, nu, y, &Pn, &mn, &nun, &yn);
        if (!ok || Pn <= P_tol) {
            // Bisect final step onto exact surface P(R) = 0
            double lo = 0.0, hi = dr;
            double Pb = P, mb = m, nub = nu, yb = y, rb = r;
            for (int bi = 0; bi < 16; bi++) {
                double mid = 0.5 * (lo + hi);
                double Pt, mt, nut, yt;
                int mok = tov_rk4_step(eos, r, mid, P, m, nu, y, &Pt, &mt, &nut,
                                       &yt);
                if (mok && Pt > P_tol) {
                    lo = mid;
                    rb = r + mid;
                    Pb = Pt;
                    mb = mt;
                    nub = nut;
                    yb = yt;
                } else {
                    hi = mid;
                }
            }
            r = rb;
            P = Pb;
            m = mb;
            nu = nub;
            y = yb;
            // Final surface extrapolation of residual P -> 0
            double kP, km, kn, ky;
            if (tov_rhs(eos, r, P, m, y, &kP, &km, &kn, &ky) && kP < -1e-30) {
                double surf_fac =
                    (eos->mode == BM_GR_EOS_POLYTROPE)
                        ? (eos->gam[0] / (eos->gam[0] - 1.0))
                        : 1.0;
                double dh = surf_fac * (-P / kP);
                if (dh > 0.0 && dh < dr) {
                    r += dh;
                    m += dh * km;
                    nu += dh * kn;
                    y += dh * ky;
                }
            }
            break;
        }
        r += dr;
        P = Pn;
        m = mn;
        nu = nun;
        y = yn;
    }

    double R = r, M = m;
    double C = (R > 0.0) ? (M / R) : 0.0;
    if (!isfinite(M) || !isfinite(R) || !isfinite(C)) {
        return GR_ST_NONFINITE;
    }
    if (!(R > 0.0) || !(M > 0.0) || C >= 0.5) {
        return GR_ST_RANGE;
    }
    double yR = y;
    if (eos->mode == BM_GR_EOS_INCOMPRESSIBLE) {
        yR -= (GR_FOUR_PI * R * R * R * eos->k[0]) / M;
    }
    double k2 = 0.0, lam = 0.0;
    tov_hinderer_k2_lambda(C, yR, &k2, &lam);
    double nu_R = log(1.0 - 2.0 * C);
    double nu_0 = nu_R - nu;

    out8[0] = (float)M;
    out8[1] = (float)R;
    out8[2] = (float)C;
    out8[3] = (float)k2;
    out8[4] = (float)lam;
    out8[5] = (float)nu_R;
    out8[6] = (float)nu_0;
    out8[7] = (float)yR;
    for (int k = 0; k < 8; k++) {
        if (!isfinite(out8[k])) return GR_ST_NONFINITE;
    }
    return 0u;
}

typedef struct tov_job {
    const float *stars_in;
    float *tov_out;
    const bm_gr_tov_params *p;
    tov_eos_tab eos;
    uint32_t s0, s1, parts;
    int want_stats;
    _Atomic uint32_t err_flags;
    double part_tot[BM_SME_MAX_THREADS];
    double part_aux[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
} tov_job;

static void tov_worker(void *ctx, uint32_t idx)
{
    tov_job *j = (tov_job *)ctx;
    uint32_t total = j->s1 - j->s0;
    uint32_t s = j->s0 + (uint32_t)(((uint64_t)total * idx) / j->parts);
    uint32_t e = j->s0 + (uint32_t)(((uint64_t)total * (idx + 1u)) / j->parts);
    uint32_t fl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t i = s; i < e; i++) {
        float *o = j->tov_out + 8u * (size_t)i;
        uint32_t ef = tov_integrate_one(j->stars_in[i], &j->eos, j->p, o);
        if (ef != 0u) {
            fl |= ef;
            continue;
        }
        if (j->want_stats) {
            double M = (double)o[0], R = (double)o[1];
            tot += M;
            aux += R;
            if (M > pk) pk = M;
            ssq_add_d(&sc, &ss, M);
        }
    }
    if (fl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, fl, memory_order_relaxed);
    }
    if (j->want_stats) {
        j->part_tot[idx] = tot;
        j->part_aux[idx] = aux;
        j->part_sc[idx] = sc;
        j->part_ss[idx] = ss;
        j->part_pk[idx] = pk;
    }
}

GR_HIDDEN bm_status bm_gr_cpu_tov_range(
    const float *stars_in, float *tov_out, const bm_gr_tov_params *params,
    uint32_t s0, uint32_t s1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (s0 >= s1) return BM_OK;
    tov_job job;
    memset(&job, 0, sizeof job);
    job.stars_in = stars_in;
    job.tov_out = tov_out;
    job.p = params;
    tov_eos_build(params, &job.eos);
    job.s0 = s0;
    job.s1 = s1;
    job.parts = resolve_threads(params->threads, s1 - s0, 32u);
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.err_flags, 0u);

    if (job.parts <= 1u) {
        tov_worker(&job, 0u);
    } else {
        bm_sme_pool_run(tov_worker, &job, job.parts);
    }
    uint32_t fl = atomic_load_explicit(&job.err_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    if (job.want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t k = 0u; k < job.parts; k++) {
            tot += job.part_tot[k];
            aux += job.part_aux[k];
            ssq_merge_d(&sc, &ss, job.part_sc[k], job.part_ss[k]);
            if (job.part_pk[k] > pk) pk = job.part_pk[k];
        }
        *tot_out = tot;
        *aux_out = aux;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_gr_tov_f32(
    const float *stars_in, float *tov_out, const bm_gr_tov_params *params,
    bm_gr_info *info)
{
    bm_status st = bm_gr_tov_params_check(params);
    if (st != BM_OK) return st;
    if (stars_in == NULL || tov_out == NULL) return BM_ERR_ARG;

    size_t sz_in = (size_t)params->n_stars * sizeof(float);
    size_t sz_out = (size_t)params->n_stars * 8u * sizeof(float);
    gr_ptr_range ins[1] = {{stars_in, sz_in}};
    gr_ptr_range outs[1] = {{tov_out, sz_out}};
    if (check_cpu_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_gr_cpu_tov_range(
        stars_in, tov_out, params, 0u, params->n_stars,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_stars;
        info->iterations = params->n_steps;
        info->counts[0] = params->n_stars;
        info->counts[1] = params->n_steps;
        info->counts[2] = params->n_eos_segs;
        info->counts[3] = (uint32_t)params->eos_mode;
        info->total_value = tot / (double)params->n_stars;
        info->aux_value = aux / (double)params->n_stars;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)params->n_stars);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6: 1D/2D Valencia GRHD Finite-Volume + Bracketed Newton C2P
// ===========================================================================

static inline double grhd_minmod(double a, double b)
{
    if (a * b <= 0.0) return 0.0;
    return fabs(a) < fabs(b) ? a : b;
}

// Safeguarded 1D bracketed Newton-Raphson conservative-to-primitive recovery
// in double precision (exact up to W >= 50, strict causality v^2 < 1, W >= 1).
static inline uint32_t grhd_c2p_cell(
    double D_in, double Sx_in, double Sy_in, double tau_in, double psi4,
    double gamma_eos, double rho_floor, double p_floor, int strict_check,
    float *rho_o, float *vx_o, float *vy_o, float *p_o, float *W_o)
{
    if (!isfinite(D_in) || !isfinite(Sx_in) || !isfinite(Sy_in) ||
        !isfinite(tau_in) || !isfinite(psi4)) {
        return GR_ST_NONFINITE;
    }
    if (!(psi4 > 0.0)) return GR_ST_RANGE;
    double sqrt_g = psi4 * sqrt(psi4); // psi^6
    double inv_sg = 1.0 / sqrt_g;
    double Dt = D_in * inv_sg;
    double Sxt = Sx_in * inv_sg;
    double Syt = Sy_in * inv_sg;
    double taut = tau_in * inv_sg;
    double S2 = (Sxt * Sxt + Syt * Syt) / psi4;
    double S = sqrt(S2);

    if (strict_check) {
        if (!(Dt > 0.0) || !(taut > 0.0)) return GR_ST_RANGE;
        double E = taut + Dt;
        if (E <= S || taut * (taut + 2.0 * Dt) < S2 * (1.0 - 1e-6)) {
            return GR_ST_RANGE;
        }
    }

    if (!(Dt > rho_floor)) Dt = rho_floor;
    double E = taut + Dt;
    double p_min = S - E;
    if (p_min < p_floor) p_min = p_floor;
    double gm1_g = (gamma_eos - 1.0) / gamma_eos;
    double p_lo = p_min;
    double p_hi = (gamma_eos - 1.0) * E;
    if (p_hi <= p_lo) p_hi = p_lo * 2.0 + p_floor;

    // Ensure upper bracket satisfies f(p_hi) <= 0
    for (int ex = 0; ex < 12; ex++) {
        double Z = E + p_hi;
        double dZ = (E - S) + p_hi;
        double Z2_S2 = dZ * (Z + S);
        double inv_W = Z2_S2 > 0.0 ? sqrt(Z2_S2) / Z : 0.0;
        double f = gm1_g * (Z2_S2 / Z - Dt * inv_W) - p_hi;
        if (f <= 0.0) break;
        p_hi *= 2.0;
    }

    double p = 0.5 * (p_lo + p_hi);
    for (int it = 0; it < 28; it++) {
        double Z = E + p;
        double dZ = (E - S) + p;
        if (!(dZ > 0.0)) {
            p_lo = p;
            p = 0.5 * (p_lo + p_hi);
            continue;
        }
        double Z2_S2 = dZ * (Z + S);
        double sqrt_Z2_S2 = sqrt(Z2_S2);
        double inv_W = sqrt_Z2_S2 / Z;
        double f = gm1_g * (Z2_S2 / Z - Dt * inv_W) - p;
        if (f > 0.0) {
            p_lo = p;
        } else {
            p_hi = p;
        }
        if (fabs(f) <= 1e-12 * (p + p_floor) ||
            (p_hi - p_lo) <= 1e-12 * (p + p_floor)) {
            break;
        }
        double v2 = S2 / (Z * Z);
        double rho_t = Dt * inv_W;
        double h_t = 1.0 + (gamma_eos / (gamma_eos - 1.0)) * (p / rho_t);
        double cs2 = (gamma_eos * p) / (rho_t * h_t);
        double df = (v2 * cs2 - 1.0) / gamma_eos;
        double np = (df < -1e-12) ? (p - f / df) : (0.5 * (p_lo + p_hi));
        if (!(np > p_lo && np < p_hi)) np = 0.5 * (p_lo + p_hi);
        p = np;
    }
    if (!(p > p_floor)) p = p_floor;
    double Z = E + p;
    double dZ = (E - S) + p;
    double v2_raw = S2 / (Z * Z);
    double vx = Sxt / (psi4 * Z);
    double vy = Syt / (psi4 * Z);
    double W;
    if (dZ > 0.0 && v2_raw < 1.0 - 1e-12) {
        W = Z / sqrt(dZ * (Z + S));
    } else {
        double vmax = sqrt(1.0 - 1e-12);
        double vmag = sqrt(v2_raw);
        double sc = vmag > 0.0 ? (vmax / vmag) : 0.0;
        vx *= sc;
        vy *= sc;
        W = 1.0 / sqrt(1.0 - vmax * vmax);
    }
    if (W < 1.0) W = 1.0;
    double rho = Dt / W;
    if (!(rho > rho_floor)) rho = rho_floor;

    float rf = (float)rho, vxf = (float)vx, vyf = (float)vy;
    float pf = (float)p, Wf = (float)W;
    if (!isfinite(rf) || !isfinite(vxf) || !isfinite(vyf) || !isfinite(pf) ||
        !isfinite(Wf)) {
        return GR_ST_NONFINITE;
    }
    *rho_o = rf;
    *vx_o = vxf;
    *vy_o = vyf;
    *p_o = pf;
    *W_o = Wf;
    return 0u;
}

static inline void grhd_prim_to_cons_flux(
    double rho, double vx, double vy, double p, double alpha, double psi4,
    double gamma_eos, int dir, double U[4], double F[4], double *lam_m,
    double *lam_p)
{
    double v2 = psi4 * (vx * vx + vy * vy);
    if (v2 > 1.0 - 1e-12) v2 = 1.0 - 1e-12;
    double omv2 = 1.0 - v2;
    double W = 1.0 / sqrt(omv2);
    double sqrt_g = psi4 * sqrt(psi4);
    double h = 1.0 + (gamma_eos / (gamma_eos - 1.0)) * (p / rho);
    double rhW2 = rho * h * W * W;
    double D = sqrt_g * rho * W;
    double Sx = sqrt_g * rhW2 * psi4 * vx;
    double Sy = sqrt_g * rhW2 * psi4 * vy;
    double tau = sqrt_g * (rhW2 - p - rho * W);

    U[0] = D;
    U[1] = Sx;
    U[2] = Sy;
    U[3] = tau;

    double vn = (dir == 0) ? vx : vy;
    F[0] = alpha * D * vn;
    F[1] = alpha * (Sx * vn + (dir == 0 ? sqrt_g * p : 0.0));
    F[2] = alpha * (Sy * vn + (dir == 1 ? sqrt_g * p : 0.0));
    F[3] = alpha * (tau * vn + sqrt_g * p * vn);

    double cs2 = (gamma_eos * p) / (rho * h);
    if (cs2 < 0.0) cs2 = 0.0;
    if (cs2 > 1.0 - 1e-12) cs2 = 1.0 - 1e-12;
    double g_uu = 1.0 / psi4;
    double disc = cs2 * omv2 * (g_uu * (1.0 - v2 * cs2) - vn * vn * (1.0 - cs2));
    double sdisc = disc > 0.0 ? sqrt(disc) : 0.0;
    double inv_den = alpha / (1.0 - v2 * cs2);
    double mid = vn * (1.0 - cs2);
    *lam_m = (mid - sdisc) * inv_den;
    *lam_p = (mid + sdisc) * inv_den;
}

static inline int grhd_bc_idx(int i, int n, bm_gr_hydro_bc bc, int *flip_v)
{
    *flip_v = 0;
    if (n <= 1) return 0;
    if (bc == BM_GR_HYDRO_BC_PERIODIC) {
        int r = i % n;
        return r < 0 ? r + n : r;
    }
    if (bc == BM_GR_HYDRO_BC_REFLECT) {
        if (i < 0) {
            *flip_v = 1;
            int r = -1 - i;
            return r < n ? r : (n - 1);
        }
        if (i >= n) {
            *flip_v = 1;
            int r = 2 * n - 1 - i;
            return r >= 0 ? r : 0;
        }
        return i;
    }
    if (i < 0) return 0;
    if (i >= n) return n - 1;
    return i;
}

static inline void grhd_load_prim_bc(const float *prim, size_t N, int x, int y,
                                     int nx, int ny, bm_gr_hydro_bc bc,
                                     double q[4])
{
    int fx = 0, fy = 0;
    int xi = grhd_bc_idx(x, nx, bc, &fx);
    int yi = grhd_bc_idx(y, ny, bc, &fy);
    size_t pos = (size_t)yi * (size_t)nx + (size_t)xi;
    q[0] = (double)prim[0u * N + pos];
    q[1] = (fx ? -1.0 : 1.0) * (double)prim[1u * N + pos];
    q[2] = (fy ? -1.0 : 1.0) * (double)prim[2u * N + pos];
    q[3] = (double)prim[3u * N + pos];
}

static inline void grhd_hlle_flux_1d(const double qL[4], const double qR[4],
                                     double alpha, double psi4, double gam,
                                     int dir, double F_out[4])
{
    double UL[4], FL[4], UR[4], FR[4];
    double lmL, lpL, lmR, lpR;
    grhd_prim_to_cons_flux(qL[0], qL[1], qL[2], qL[3], alpha, psi4, gam, dir,
                           UL, FL, &lmL, &lpL);
    grhd_prim_to_cons_flux(qR[0], qR[1], qR[2], qR[3], alpha, psi4, gam, dir,
                           UR, FR, &lmR, &lpR);
    double am = fmin(0.0, fmin(lmL, lmR));
    double ap = fmax(0.0, fmax(lpL, lpR));
    double denom = ap - am;
    if (denom <= 1e-30) {
        for (int c = 0; c < 4; c++) F_out[c] = 0.5 * (FL[c] + FR[c]);
    } else {
        double inv_d = 1.0 / denom;
        for (int c = 0; c < 4; c++) {
            F_out[c] = (ap * FL[c] - am * FR[c] + ap * am * (UR[c] - UL[c])) *
                       inv_d;
        }
    }
}

static inline void grhd_reconstruct_pair(const double qm1[4],
                                         const double q0[4], const double q1[4],
                                         const double q2[4], double psi4,
                                         double rho_fl, double p_fl,
                                         double qL[4], double qR[4])
{
    for (int c = 0; c < 4; c++) {
        double s0 = grhd_minmod(q1[c] - q0[c], q0[c] - qm1[c]);
        double s1 = grhd_minmod(q2[c] - q1[c], q1[c] - q0[c]);
        qL[c] = q0[c] + 0.5 * s0;
        qR[c] = q1[c] - 0.5 * s1;
    }
    if (!(qL[0] > rho_fl) || !(qL[3] > p_fl) ||
        psi4 * (qL[1] * qL[1] + qL[2] * qL[2]) >= 1.0 - 1e-6) {
        for (int c = 0; c < 4; c++) qL[c] = q0[c];
    }
    if (!(qR[0] > rho_fl) || !(qR[3] > p_fl) ||
        psi4 * (qR[1] * qR[1] + qR[2] * qR[2]) >= 1.0 - 1e-6) {
        for (int c = 0; c < 4; c++) qR[c] = q1[c];
    }
}

typedef struct hydro_job {
    const float *cons_base;
    const float *cons_cur;
    const float *prim_cur;
    const float *metric_in;
    float *cons_next;
    float *prim_next;
    const bm_gr_hydro_params *p;
    size_t N;
    uint32_t stage; // 0 = Predictor (U1 = U0 + dt*L(U0)), 1 = Corrector (U2 = 0.5*(U0 + U1 + dt*L(U1)))
    uint32_t parts;
    _Atomic uint32_t err_flags;
} hydro_job;

static void hydro_step_worker(void *ctx, uint32_t idx)
{
    hydro_job *j = (hydro_job *)ctx;
    const int nx = (int)j->p->nx, ny = (int)j->p->ny;
    const size_t N = j->N;
    const double dt = (double)j->p->dt;
    const double inv_dx = 1.0 / (double)j->p->dx;
    const double inv_dy = 1.0 / (double)j->p->dy;
    const double gam = (double)j->p->gamma_eos;
    const double rho_fl = (double)j->p->rho_floor;
    const double p_fl = (double)j->p->p_floor;
    const bm_gr_hydro_bc bc = j->p->bc;
    uint32_t fl = 0u;

    uint32_t total_rows = (uint32_t)ny;
    uint32_t y0, y1, x0, x1;
    if (ny == 1) {
        y0 = 0u;
        y1 = 1u;
        x0 = (uint32_t)(((uint64_t)nx * idx) / j->parts);
        x1 = (uint32_t)(((uint64_t)nx * (idx + 1u)) / j->parts);
    } else {
        y0 = (uint32_t)(((uint64_t)total_rows * idx) / j->parts);
        y1 = (uint32_t)(((uint64_t)total_rows * (idx + 1u)) / j->parts);
        x0 = 0u;
        x1 = (uint32_t)nx;
    }

    for (uint32_t y = y0; y < y1; y++) {
        for (uint32_t x = x0; x < x1; x++) {
            size_t pos = (size_t)y * (size_t)nx + (size_t)x;
            double alpha = j->metric_in != NULL ? (double)j->metric_in[pos] : 1.0;
            double psi4 =
                j->metric_in != NULL ? (double)j->metric_in[N + pos] : 1.0;

            // X-direction MUSCL-HLLE fluxes at i-1/2 and i+1/2
            double qm2[4], qm1[4], q0[4], qp1[4], qp2[4];
            grhd_load_prim_bc(j->prim_cur, N, (int)x - 2, (int)y, nx, ny, bc,
                              qm2);
            grhd_load_prim_bc(j->prim_cur, N, (int)x - 1, (int)y, nx, ny, bc,
                              qm1);
            grhd_load_prim_bc(j->prim_cur, N, (int)x, (int)y, nx, ny, bc, q0);
            grhd_load_prim_bc(j->prim_cur, N, (int)x + 1, (int)y, nx, ny, bc,
                              qp1);
            grhd_load_prim_bc(j->prim_cur, N, (int)x + 2, (int)y, nx, ny, bc,
                              qp2);

            double am_x = alpha, pm_x = psi4, ap_x = alpha, pp_x = psi4;
            if (j->metric_in != NULL) {
                int fx = 0;
                size_t pm = (size_t)y * (size_t)nx +
                            (size_t)grhd_bc_idx((int)x - 1, nx, bc, &fx);
                size_t pp = (size_t)y * (size_t)nx +
                            (size_t)grhd_bc_idx((int)x + 1, nx, bc, &fx);
                am_x = 0.5 * (alpha + (double)j->metric_in[pm]);
                pm_x = 0.5 * (psi4 + (double)j->metric_in[N + pm]);
                ap_x = 0.5 * (alpha + (double)j->metric_in[pp]);
                pp_x = 0.5 * (psi4 + (double)j->metric_in[N + pp]);
            }

            double qL[4], qR[4], Fm[4], Fp[4];
            grhd_reconstruct_pair(qm2, qm1, q0, qp1, pm_x, rho_fl, p_fl, qL, qR);
            grhd_hlle_flux_1d(qL, qR, am_x, pm_x, gam, 0, Fm);
            grhd_reconstruct_pair(qm1, q0, qp1, qp2, pp_x, rho_fl, p_fl, qL, qR);
            grhd_hlle_flux_1d(qL, qR, ap_x, pp_x, gam, 0, Fp);

            double L[4];
            for (int c = 0; c < 4; c++) L[c] = -(Fp[c] - Fm[c]) * inv_dx;

            // Y-direction MUSCL-HLLE fluxes if 2D
            if (ny > 1) {
                double ym2[4], ym1[4], yp1[4], yp2[4];
                grhd_load_prim_bc(j->prim_cur, N, (int)x, (int)y - 2, nx, ny,
                                  bc, ym2);
                grhd_load_prim_bc(j->prim_cur, N, (int)x, (int)y - 1, nx, ny,
                                  bc, ym1);
                grhd_load_prim_bc(j->prim_cur, N, (int)x, (int)y + 1, nx, ny,
                                  bc, yp1);
                grhd_load_prim_bc(j->prim_cur, N, (int)x, (int)y + 2, nx, ny,
                                  bc, yp2);
                double am_y = alpha, pm_y = psi4, ap_y = alpha, pp_y = psi4;
                if (j->metric_in != NULL) {
                    int fy = 0;
                    size_t pm = (size_t)grhd_bc_idx((int)y - 1, ny, bc, &fy) *
                                    (size_t)nx +
                                (size_t)x;
                    size_t pp = (size_t)grhd_bc_idx((int)y + 1, ny, bc, &fy) *
                                    (size_t)nx +
                                (size_t)x;
                    am_y = 0.5 * (alpha + (double)j->metric_in[pm]);
                    pm_y = 0.5 * (psi4 + (double)j->metric_in[N + pm]);
                    ap_y = 0.5 * (alpha + (double)j->metric_in[pp]);
                    pp_y = 0.5 * (psi4 + (double)j->metric_in[N + pp]);
                }
                double Gm[4], Gp[4];
                grhd_reconstruct_pair(ym2, ym1, q0, yp1, pm_y, rho_fl, p_fl, qL,
                                      qR);
                grhd_hlle_flux_1d(qL, qR, am_y, pm_y, gam, 1, Gm);
                grhd_reconstruct_pair(ym1, q0, yp1, yp2, pp_y, rho_fl, p_fl, qL,
                                      qR);
                grhd_hlle_flux_1d(qL, qR, ap_y, pp_y, gam, 1, Gp);
                for (int c = 0; c < 4; c++) L[c] -= (Gp[c] - Gm[c]) * inv_dy;
            }

            // Curved background metric source terms (exact zero when metric_in == NULL)
            if (j->metric_in != NULL) {
                int fx = 0, fy = 0;
                size_t xm = (size_t)y * (size_t)nx +
                            (size_t)grhd_bc_idx((int)x - 1, nx, bc, &fx);
                size_t xp = (size_t)y * (size_t)nx +
                            (size_t)grhd_bc_idx((int)x + 1, nx, bc, &fx);
                double dax = 0.5 * ((double)j->metric_in[xp] -
                                    (double)j->metric_in[xm]) *
                             inv_dx;
                double dpx = 0.5 * ((double)j->metric_in[N + xp] -
                                    (double)j->metric_in[N + xm]) *
                             inv_dx;
                double day = 0.0, dpy = 0.0;
                if (ny > 1) {
                    size_t ym = (size_t)grhd_bc_idx((int)y - 1, ny, bc, &fy) *
                                    (size_t)nx +
                                (size_t)x;
                    size_t yp = (size_t)grhd_bc_idx((int)y + 1, ny, bc, &fy) *
                                    (size_t)nx +
                                (size_t)x;
                    day = 0.5 * ((double)j->metric_in[yp] -
                                 (double)j->metric_in[ym]) *
                          inv_dy;
                    dpy = 0.5 * ((double)j->metric_in[N + yp] -
                                 (double)j->metric_in[N + ym]) *
                          inv_dy;
                }
                double rho = q0[0], vx = q0[1], vy = q0[2], pp = q0[3];
                double W = (double)j->prim_cur[4u * N + pos];
                double v2 = psi4 * (vx * vx + vy * vy);
                double h = 1.0 + (gam / (gam - 1.0)) * (pp / rho);
                double rhW2 = rho * h * W * W;
                double sg = psi4 * sqrt(psi4);
                double c_psi = 0.5 * (rhW2 * v2 + 3.0 * pp) / psi4;
                double c_alp = (rhW2 - pp) / alpha;
                L[1] += alpha * sg * (c_psi * dpx - c_alp * dax);
                L[2] += alpha * sg * (c_psi * dpy - c_alp * day);
                L[3] += -sg * rhW2 * (vx * dax + vy * day);
            }

            double Un[4];
            for (int c = 0; c < 4; c++) {
                double u0 = (double)j->cons_base[(size_t)c * N + pos];
                double uc = (double)j->cons_cur[(size_t)c * N + pos];
                if (j->stage == 0u) {
                    Un[c] = u0 + dt * L[c];
                } else {
                    Un[c] = 0.5 * (u0 + uc + dt * L[c]);
                }
                j->cons_next[(size_t)c * N + pos] = (float)Un[c];
            }
            float ro, vxo, vyo, po, Wo;
            uint32_t ef = grhd_c2p_cell(Un[0], Un[1], Un[2], Un[3], psi4, gam,
                                        rho_fl, p_fl, 0, &ro, &vxo, &vyo, &po,
                                        &Wo);
            if (ef != 0u) fl |= ef;
            j->prim_next[0u * N + pos] = ro;
            j->prim_next[1u * N + pos] = vxo;
            j->prim_next[2u * N + pos] = vyo;
            j->prim_next[3u * N + pos] = po;
            j->prim_next[4u * N + pos] = Wo;
        }
    }
    if (fl != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, fl, memory_order_relaxed);
    }
}

GR_HIDDEN void bm_gr_cpu_hydro_stats(
    const float *cons, const float *prim, const bm_gr_hydro_params *params,
    double *mass_out, double *max_w_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    const size_t N = (size_t)params->nx * (size_t)params->ny;
    const double dV =
        (double)params->dx * (params->ny > 1u ? (double)params->dy : 1.0);
    double mass = 0.0, max_w = 1.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (size_t i = 0u; i < N; i++) {
        double D = (double)cons[i];
        double rho = (double)prim[i];
        double W = (double)prim[4u * N + i];
        mass += D * dV;
        if (W > max_w) max_w = W;
        double ar = fabs(rho);
        if (ar > pk) pk = ar;
        ssq_add_d(&sc, &ss, rho);
    }
    *mass_out = mass;
    *max_w_out = max_w;
    *sc_out = sc;
    *ss_out = ss;
    *pk_out = pk;
}

bm_status bm_cpu_gr_hydro_f32(
    const float *cons_in, const float *metric_in, float *cons_out,
    float *prim_out, const bm_gr_hydro_params *params, bm_gr_info *info)
{
    bm_status st = bm_gr_hydro_params_check(params);
    if (st != BM_OK) return st;
    if (cons_in == NULL || cons_out == NULL || prim_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t N = (size_t)params->nx * (size_t)params->ny;
    const size_t sz_c = 4u * N * sizeof(float);
    const size_t sz_p = 5u * N * sizeof(float);
    const size_t sz_m = metric_in != NULL ? 2u * N * sizeof(float) : 0u;
    gr_ptr_range ins[2] = {{cons_in, sz_c}, {metric_in, sz_m}};
    gr_ptr_range outs[2] = {{cons_out, sz_c}, {prim_out, sz_p}};
    if (check_cpu_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    // Input finiteness check FIRST (NONFINITE > RANGE)
    if (!gr_all_finite_f32(cons_in, 4u * N)) return BM_ERR_NONFINITE;
    if (metric_in != NULL && !gr_all_finite_f32(metric_in, 2u * N)) {
        return BM_ERR_NONFINITE;
    }
    if (metric_in != NULL) {
        for (size_t i = 0u; i < N; i++) {
            if (!(metric_in[i] > 0.0f) || !(metric_in[N + i] > 0.0f)) {
                return BM_ERR_RANGE;
            }
        }
    }

    // Initial C2P recovery with strict realizability validation
    uint32_t init_fl = 0u;
    for (size_t i = 0u; i < N; i++) {
        double psi4 = metric_in != NULL ? (double)metric_in[N + i] : 1.0;
        float ro, vxo, vyo, po, Wo;
        uint32_t ef = grhd_c2p_cell(
            (double)cons_in[0u * N + i], (double)cons_in[1u * N + i],
            (double)cons_in[2u * N + i], (double)cons_in[3u * N + i], psi4,
            (double)params->gamma_eos, (double)params->rho_floor,
            (double)params->p_floor, 1, &ro, &vxo, &vyo, &po, &Wo);
        if (ef != 0u) {
            init_fl |= ef;
            continue;
        }
        prim_out[0u * N + i] = ro;
        prim_out[1u * N + i] = vxo;
        prim_out[2u * N + i] = vyo;
        prim_out[3u * N + i] = po;
        prim_out[4u * N + i] = Wo;
    }
    if (init_fl != 0u) return flags_to_status(init_fl);

    if (params->op == BM_GR_HYDRO_C2P_ONLY || params->n_steps == 0u) {
        memcpy(cons_out, cons_in, sz_c);
        if (info != NULL) {
            double mass = 0.0, max_w = 1.0, sc = 0.0, ss = 0.0, pk = 0.0;
            bm_gr_cpu_hydro_stats(cons_out, prim_out, params, &mass, &max_w,
                                  &sc, &ss, &pk);
            memset(info, 0, sizeof *info);
            info->cpu_items = (uint32_t)N;
            info->iterations = 0u;
            info->counts[0] = params->nx;
            info->counts[1] = params->ny;
            info->counts[2] = (uint32_t)params->op;
            info->counts[3] = (uint32_t)params->bc;
            info->total_value = mass;
            info->aux_value = max_w;
            info->output_rms = ssq_rms_d(sc, ss, N);
            info->output_peak = pk;
        }
        return BM_OK;
    }

    int sl_c1 = -1, sl_p1 = -1;
    float *c_tmp = (float *)gr_scratch_alloc(sz_c, &sl_c1);
    float *p_tmp = (float *)gr_scratch_alloc(sz_p, &sl_p1);
    if (c_tmp == NULL || p_tmp == NULL) {
        gr_scratch_free(c_tmp, sl_c1);
        gr_scratch_free(p_tmp, sl_p1);
        return BM_ERR_MEMORY;
    }

    uint32_t work_dim = params->ny > 1u ? params->ny : params->nx;
    uint32_t parts = resolve_threads(params->threads, work_dim, 4u);
    const float *cur_c = cons_in;
    float *cur_p = prim_out;

    for (uint32_t step = 0u; step < params->n_steps; step++) {
        // SSP-RK2 Stage 0: c_tmp, p_tmp from cur_c, cur_p
        hydro_job j0;
        memset(&j0, 0, sizeof j0);
        j0.cons_base = cur_c;
        j0.cons_cur = cur_c;
        j0.prim_cur = cur_p;
        j0.metric_in = metric_in;
        j0.cons_next = c_tmp;
        j0.prim_next = p_tmp;
        j0.p = params;
        j0.N = N;
        j0.stage = 0u;
        j0.parts = parts;
        atomic_init(&j0.err_flags, 0u);
        if (parts <= 1u) {
            hydro_step_worker(&j0, 0u);
        } else {
            bm_sme_pool_run(hydro_step_worker, &j0, parts);
        }
        uint32_t f0 = atomic_load_explicit(&j0.err_flags, memory_order_relaxed);
        if (f0 != 0u) {
            gr_scratch_free(c_tmp, sl_c1);
            gr_scratch_free(p_tmp, sl_p1);
            return flags_to_status(f0);
        }

        // SSP-RK2 Stage 1: cons_out, prim_out from cur_c, c_tmp, p_tmp
        hydro_job j1;
        memset(&j1, 0, sizeof j1);
        j1.cons_base = cur_c;
        j1.cons_cur = c_tmp;
        j1.prim_cur = p_tmp;
        j1.metric_in = metric_in;
        j1.cons_next = cons_out;
        j1.prim_next = prim_out;
        j1.p = params;
        j1.N = N;
        j1.stage = 1u;
        j1.parts = parts;
        atomic_init(&j1.err_flags, 0u);
        if (parts <= 1u) {
            hydro_step_worker(&j1, 0u);
        } else {
            bm_sme_pool_run(hydro_step_worker, &j1, parts);
        }
        uint32_t f1 = atomic_load_explicit(&j1.err_flags, memory_order_relaxed);
        if (f1 != 0u) {
            gr_scratch_free(c_tmp, sl_c1);
            gr_scratch_free(p_tmp, sl_p1);
            return flags_to_status(f1);
        }
        cur_c = cons_out;
        cur_p = prim_out;
    }

    gr_scratch_free(c_tmp, sl_c1);
    gr_scratch_free(p_tmp, sl_p1);

    if (info != NULL) {
        double mass = 0.0, max_w = 1.0, sc = 0.0, ss = 0.0, pk = 0.0;
        bm_gr_cpu_hydro_stats(cons_out, prim_out, params, &mass, &max_w, &sc,
                              &ss, &pk);
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)N;
        info->iterations = params->n_steps;
        info->counts[0] = params->nx;
        info->counts[1] = params->ny;
        info->counts[2] = (uint32_t)params->op;
        info->counts[3] = (uint32_t)params->bc;
        info->total_value = mass;
        info->aux_value = max_w;
        info->output_rms = ssq_rms_d(sc, ss, N);
        info->output_peak = pk;
    }
    return BM_OK;
}
