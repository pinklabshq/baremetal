// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/astro.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define ASTRO_PI 3.14159265358979323846264338327950288
#define ASTRO_TWO_PI 6.28318530717958647692528676655900577
#define ASTRO_ERR_NF 1u
#define ASTRO_ERR_RANGE 2u
#define ASTRO_KEP_MAX_ITERS 64u
#define ASTRO_KEP_ZMAX 5.0e5
#define ASTRO_LAM_MAX_ITERS 40u
#define ASTRO_SCRATCH_CAP ((size_t)1u << 30)
#define ASTRO_CHUNK 64u
#define ASTRO_EVENT_SLOT_CAP ((uint64_t)1u << 28)

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------

static pthread_once_t g_astro_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_astro_pcores = 1u;

static void detect_astro_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_ASTRO_MAX_THREADS) cores = BM_ASTRO_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_astro_pcores = cores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t items,
                                uint64_t min_per_thread)
{
    pthread_once(&g_astro_pcores_once, detect_astro_pcores);
    uint32_t n = requested == 0u ? g_astro_pcores : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    uint64_t cap = min_per_thread > 0u ? items / min_per_thread : items;
    if (cap < 1u) cap = 1u;
    if ((uint64_t)n > cap) n = (uint32_t)cap;
    return n < 1u ? 1u : n;
}

static inline void err_or(_Atomic uint32_t *dst, uint32_t e)
{
    if (e != 0u) atomic_fetch_or_explicit(dst, e, memory_order_relaxed);
}

static inline bm_status err_to_status(uint32_t e)
{
    if ((e & ASTRO_ERR_NF) != 0u) return BM_ERR_NONFINITE;
    if ((e & ASTRO_ERR_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline uint32_t err_rank(uint32_t e)
{
    if ((e & ASTRO_ERR_NF) != 0u) return ASTRO_ERR_NF;
    return e & ASTRO_ERR_RANGE;
}

// Dynamic work claiming over [start, end) in fixed chunks.
typedef struct claim_ctr {
    _Atomic uint64_t next;
    uint64_t end;
    uint64_t chunk;
} claim_ctr;

static inline int claim_next(claim_ctr *c, uint64_t *lo, uint64_t *hi)
{
    uint64_t s = atomic_fetch_add_explicit(&c->next, c->chunk,
                                           memory_order_relaxed);
    if (s >= c->end) return 0;
    *lo = s;
    *hi = (s + c->chunk < c->end) ? s + c->chunk : c->end;
    return 1;
}

static void stat_max_merge(_Atomic uint64_t *slot, double v)
{
    if (!(v > 0.0)) return;
    uint64_t bits;
    memcpy(&bits, &v, sizeof bits);
    uint64_t cur = atomic_load_explicit(slot, memory_order_relaxed);
    while (bits > cur &&
           !atomic_compare_exchange_weak_explicit(slot, &cur, bits,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
    }
}

static double stat_load(_Atomic uint64_t *slot)
{
    uint64_t bits = atomic_load_explicit(slot, memory_order_relaxed);
    double v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static int f32_overlap(const void *a, size_t abytes, const void *b,
                       size_t bbytes)
{
    if (a == NULL || b == NULL || abytes == 0u || bbytes == 0u) return 0;
    uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    return pa < pb + bbytes && pb < pa + abytes;
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

static inline int finite_pos(float v)
{
    return isfinite(v) && v > 0.0f;
}

bm_status bm_astro_params_check(const bm_astro_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_ASTRO_MAX_THREADS) return BM_ERR_RANGE;
    if (params->flags != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_astro_kepler_desc_check(const bm_astro_kepler_desc *desc)
{
    if (desc == NULL || desc->flags != 0u) return BM_ERR_ARG;
    if (desc->n == 0u || desc->n > BM_ASTRO_MAX_ITEMS) return BM_ERR_RANGE;
    if (!finite_pos(desc->mu)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_astro_propagate_desc_check(const bm_astro_propagate_desc *desc)
{
    if (desc == NULL || desc->flags != 0u) return BM_ERR_ARG;
    if (desc->n == 0u || desc->n > BM_ASTRO_MAX_ITEMS || desc->n_steps == 0u ||
        desc->n_steps > BM_ASTRO_MAX_STEPS) {
        return BM_ERR_RANGE;
    }
    if (desc->integrator != BM_ASTRO_INTEG_AUTO &&
        desc->integrator != BM_ASTRO_INTEG_YOSHIDA4 &&
        desc->integrator != BM_ASTRO_INTEG_RK4) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->dt) || desc->dt == 0.0f || !finite_pos(desc->mu) ||
        !finite_pos(desc->r_eq) || !isfinite(desc->j2) ||
        !isfinite(desc->j3) || !isfinite(desc->j4) || !isfinite(desc->c22) ||
        !isfinite(desc->s22) || !isfinite(desc->omega) ||
        !isfinite(desc->theta0) || !isfinite(desc->rho0) ||
        desc->rho0 < 0.0f || !isfinite(desc->h0) ||
        !isfinite(desc->scale_h)) {
        return BM_ERR_ARG;
    }
    if (desc->rho0 > 0.0f) {
        if (!(desc->scale_h > 0.0f)) return BM_ERR_ARG;
        if (desc->integrator == BM_ASTRO_INTEG_YOSHIDA4) return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_astro_lambert_desc_check(const bm_astro_lambert_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~(uint32_t)(BM_ASTRO_LAMBERT_RETROGRADE |
                                   BM_ASTRO_LAMBERT_RIGHT_BRANCH)) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n == 0u || desc->n > BM_ASTRO_MAX_ITEMS ||
        desc->revs > BM_ASTRO_MAX_REVS) {
        return BM_ERR_RANGE;
    }
    if ((desc->flags & BM_ASTRO_LAMBERT_RIGHT_BRANCH) != 0u &&
        desc->revs == 0u) {
        return BM_ERR_ARG;
    }
    if (!finite_pos(desc->mu)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_astro_conjunction_desc_check(const bm_astro_conjunction_desc *desc)
{
    if (desc == NULL || desc->flags != 0u) return BM_ERR_ARG;
    if (desc->n_primary == 0u || desc->n_primary > BM_ASTRO_MAX_OBJECTS ||
        desc->n_catalog == 0u || desc->n_catalog > BM_ASTRO_MAX_OBJECTS ||
        desc->n_intervals == 0u ||
        desc->n_intervals > BM_ASTRO_MAX_INTERVALS ||
        desc->max_events == 0u || desc->max_events > BM_ASTRO_MAX_EVENTS) {
        return BM_ERR_RANGE;
    }
    if (!finite_pos(desc->mu) || !finite_pos(desc->t_window) ||
        !finite_pos(desc->threshold) || !isfinite(desc->hard_body_radius) ||
        desc->hard_body_radius < 0.0f || !finite_pos(desc->sigma)) {
        return BM_ERR_ARG;
    }
    uint64_t objs = (uint64_t)desc->n_primary + desc->n_catalog;
    uint64_t bytes = objs * ((uint64_t)desc->n_intervals + 1u) * 48u;
    if (bytes > ASTRO_SCRATCH_CAP) return BM_ERR_RANGE;
    if ((uint64_t)desc->n_primary * desc->max_events > ASTRO_EVENT_SLOT_CAP) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static uint32_t od_types(uint32_t flags)
{
    return flags == 0u ? (BM_ASTRO_OD_RANGE | BM_ASTRO_OD_RANGE_RATE |
                          BM_ASTRO_OD_ANGLES)
                       : flags;
}

bm_status bm_astro_od_desc_check(const bm_astro_od_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~(uint32_t)(BM_ASTRO_OD_RANGE | BM_ASTRO_OD_RANGE_RATE |
                                   BM_ASTRO_OD_ANGLES)) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_batch == 0u || desc->n_batch > BM_ASTRO_MAX_ITEMS ||
        desc->n_obs < 2u || desc->n_obs > BM_ASTRO_MAX_OBS ||
        desc->n_stations == 0u || desc->n_stations > BM_ASTRO_MAX_STATIONS ||
        desc->max_iter == 0u || desc->max_iter > BM_ASTRO_MAX_OD_ITERS) {
        return BM_ERR_RANGE;
    }
    uint32_t t = od_types(desc->flags);
    uint32_t per = ((t & BM_ASTRO_OD_RANGE) ? 1u : 0u) +
                   ((t & BM_ASTRO_OD_RANGE_RATE) ? 1u : 0u) +
                   ((t & BM_ASTRO_OD_ANGLES) ? 2u : 0u);
    if (per * desc->n_obs < 6u) return BM_ERR_RANGE;
    if (!finite_pos(desc->mu) || !isfinite(desc->omega) ||
        !isfinite(desc->theta0) || !finite_pos(desc->sigma_range) ||
        !finite_pos(desc->sigma_range_rate) ||
        !finite_pos(desc->sigma_angle) || !isfinite(desc->lambda0) ||
        desc->lambda0 < 0.0f || !isfinite(desc->tol) || desc->tol < 0.0f) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Universal-variable two-body solution (double)
// ---------------------------------------------------------------------------

static const double k_c2_series[10] = {
    1.0 / 2.0,         -1.0 / 24.0,          1.0 / 720.0,
    -1.0 / 40320.0,    1.0 / 3628800.0,      -1.0 / 479001600.0,
    1.0 / 87178291200.0, -1.0 / 20922789888000.0,
    1.0 / 6402373705728000.0, -1.0 / 2432902008176640000.0};
static const double k_c3_series[10] = {
    1.0 / 6.0,            -1.0 / 120.0,          1.0 / 5040.0,
    -1.0 / 362880.0,      1.0 / 39916800.0,      -1.0 / 6227020800.0,
    1.0 / 1307674368000.0, -1.0 / 355687428096000.0,
    1.0 / 121645100408832000.0, -1.0 / 51090942171709440000.0};
static const double k_c4_series[10] = {
    1.0 / 24.0,             -1.0 / 720.0,           1.0 / 40320.0,
    -1.0 / 3628800.0,       1.0 / 479001600.0,      -1.0 / 87178291200.0,
    1.0 / 20922789888000.0, -1.0 / 6402373705728000.0,
    1.0 / 2432902008176640000.0, -1.0 / 1.1240007277776077e21};
static const double k_c5_series[10] = {
    1.0 / 120.0,              -1.0 / 5040.0,          1.0 / 362880.0,
    -1.0 / 39916800.0,        1.0 / 6227020800.0,     -1.0 / 1307674368000.0,
    1.0 / 355687428096000.0,  -1.0 / 121645100408832000.0,
    1.0 / 51090942171709440000.0, -1.0 / 2.585201673888498e22};

static inline double horner10(const double *c, double z)
{
    double s = c[9];
    for (int i = 8; i >= 0; i--) s = s * z + c[i];
    return s;
}

// Stumpff c2(z), c3(z).
static inline void stumpff23_d(double z, double *c2, double *c3)
{
    if (fabs(z) < 1.0) {
        *c2 = horner10(k_c2_series, z);
        *c3 = horner10(k_c3_series, z);
    } else if (z > 0.0) {
        double s = sqrt(z);
        double h = sin(0.5 * s);
        *c2 = 2.0 * h * h / z;
        *c3 = (s - sin(s)) / (z * s);
    } else {
        double s = sqrt(-z);
        double h = sinh(0.5 * s);
        *c2 = 2.0 * h * h / (-z);
        *c3 = (sinh(s) - s) / (-z * s);
    }
}

static inline void stumpff45_d(double z, double c2, double c3, double *c4,
                               double *c5)
{
    if (fabs(z) < 1.0) {
        *c4 = horner10(k_c4_series, z);
        *c5 = horner10(k_c5_series, z);
    } else {
        *c4 = (0.5 - c2) / z;
        *c5 = (1.0 / 6.0 - c3) / z;
    }
}

typedef struct kep_sol {
    double r0, sig0, alpha, sqmu, rv;
    double chi;   // solution of the reduced time
    double kper;  // whole periods removed from dt
    double u0, u1, u2, u3, r;
    uint32_t iters;
} kep_sol;

// Solves sqrt(mu) dt = r0 U1 + sig0 U2 + U3 for chi by Laguerre-Conway, with
// whole periods of an elliptic orbit removed from dt first.
static uint32_t kepler_solve_d(const double *x0, double dt, double mu,
                               kep_sol *k)
{
    const double rx = x0[0], ry = x0[1], rz = x0[2];
    const double vx = x0[3], vy = x0[4], vz = x0[5];
    const double r0 = sqrt(rx * rx + ry * ry + rz * rz);
    if (!(r0 > 0.0)) return ASTRO_ERR_RANGE;
    const double v2 = vx * vx + vy * vy + vz * vz;
    const double sqmu = sqrt(mu);
    const double rv = rx * vx + ry * vy + rz * vz;
    const double sig0 = rv / sqmu;
    const double alpha = 2.0 / r0 - v2 / mu;
    double dtr = dt, kper = 0.0;
    if (alpha * r0 > 1e-9) {
        double per = ASTRO_TWO_PI / (sqmu * alpha * sqrt(alpha));
        kper = nearbyint(dt / per);
        dtr = dt - kper * per;
    }
    double chi;
    if (alpha * r0 > 1e-9) {
        chi = sqmu * alpha * dtr;
    } else if (alpha * r0 < -1e-9) {
        double a = 1.0 / alpha;
        double sg = dtr >= 0.0 ? 1.0 : -1.0;
        double den = rv + sg * sqrt(-mu * a) * (1.0 - r0 * alpha);
        double arg = (-2.0 * mu * alpha * dtr) / den;
        chi = (isfinite(arg) && arg > 0.0) ? sg * sqrt(-a) * log(arg)
                                            : sqmu * dtr / r0;
    } else {
        chi = sqmu * dtr / r0;
    }
    const double target = sqmu * dtr;
    const double oma = 1.0 - alpha * r0;
    uint32_t it = 0u;
    int conv = 0;
    double c2 = 0.5, c3 = 1.0 / 6.0;
    for (; it < ASTRO_KEP_MAX_ITERS; it++) {
        double z = alpha * chi * chi;
        if (!(z > -ASTRO_KEP_ZMAX)) return ASTRO_ERR_RANGE;
        stumpff23_d(z, &c2, &c3);
        double u2 = chi * chi * c2, u3 = chi * chi * chi * c3;
        double u1 = chi - alpha * u3, u0 = 1.0 - alpha * u2;
        double F = r0 * u1 + sig0 * u2 + u3 - target;
        double Fp = r0 * u0 + sig0 * u1 + u2;
        double Fpp = sig0 * u0 + oma * u1;
        double disc = fabs(16.0 * Fp * Fp - 20.0 * F * Fpp);
        double den = Fp + copysign(sqrt(disc), Fp);
        if (!isfinite(den) || den == 0.0) return ASTRO_ERR_RANGE;
        double d = 5.0 * F / den;
        chi -= d;
        if (!isfinite(chi)) return ASTRO_ERR_RANGE;
        if (fabs(d) <= 1e-13 * (1.0 + fabs(chi))) {
            conv = 1;
            it++;
            break;
        }
    }
    if (!conv) return ASTRO_ERR_RANGE;
    double z = alpha * chi * chi;
    stumpff23_d(z, &c2, &c3);
    k->u2 = chi * chi * c2;
    k->u3 = chi * chi * chi * c3;
    k->u1 = chi - alpha * k->u3;
    k->u0 = 1.0 - alpha * k->u2;
    k->r = r0 * k->u0 + sig0 * k->u1 + k->u2;
    if (!(k->r > 0.0) || !isfinite(k->r)) return ASTRO_ERR_RANGE;
    k->r0 = r0;
    k->sig0 = sig0;
    k->alpha = alpha;
    k->sqmu = sqmu;
    k->rv = rv;
    k->chi = chi;
    k->kper = kper;
    k->iters = it;
    return 0u;
}

typedef struct kep_fg {
    double f, g, fd, gd;
} kep_fg;

static inline kep_fg kep_coeffs_d(const kep_sol *k)
{
    kep_fg c;
    c.f = 1.0 - k->u2 / k->r0;
    c.g = (k->r0 * k->u1 + k->sig0 * k->u2) / k->sqmu;
    c.fd = -k->sqmu * k->u1 / (k->r * k->r0);
    c.gd = 1.0 - k->u2 / k->r;
    return c;
}

// Gradients of f, g, fdot, gdot with respect to (r0, v0) through the implicit
// function chi(r0, v0); the elliptic chi of the full dt adds whole periods.
typedef struct kep_grad {
    double f[6], g[6], fd[6], gd[6];
} kep_grad;

static void kep_gradients_d(const double *x0, double mu, const kep_sol *k,
                            const kep_fg *c, kep_grad *gr)
{
    const double r0 = k->r0, al = k->alpha, sqmu = k->sqmu, sig0 = k->sig0;
    double chi = k->chi;
    if (k->kper != 0.0) chi += k->kper * ASTRO_TWO_PI / sqrt(al);
    double z = al * chi * chi, c2, c3, c4, c5;
    stumpff23_d(z, &c2, &c3);
    stumpff45_d(z, c2, c3, &c4, &c5);
    const double x2 = chi * chi;
    const double u2 = x2 * c2, u3 = x2 * chi * c3, u4 = x2 * x2 * c4,
                 u5 = x2 * x2 * chi * c5;
    const double u1 = chi - al * u3, u0 = 1.0 - al * u2;
    const double r = r0 * u0 + sig0 * u1 + u2;
    const double du1a = 0.5 * (u3 - chi * u2);
    const double du2a = 0.5 * (2.0 * u4 - chi * u3);
    const double du3a = 0.5 * (3.0 * u5 - chi * u4);
    const double ka = r0 * du1a + sig0 * du2a + du3a;
    double g_r0[6], g_sig[6], g_al[6], g_chi[6], g_u1[6], g_u2[6], g_r[6];
    const double r03 = r0 * r0 * r0;
    for (int i = 0; i < 3; i++) {
        g_r0[i] = x0[i] / r0;
        g_r0[i + 3] = 0.0;
        g_sig[i] = x0[i + 3] / sqmu;
        g_sig[i + 3] = x0[i] / sqmu;
        g_al[i] = -2.0 * x0[i] / r03;
        g_al[i + 3] = -2.0 * x0[i + 3] / mu;
    }
    for (int j = 0; j < 6; j++) {
        g_chi[j] = -(u1 * g_r0[j] + u2 * g_sig[j] + ka * g_al[j]) / r;
        g_u1[j] = u0 * g_chi[j] + du1a * g_al[j];
        g_u2[j] = u1 * g_chi[j] + du2a * g_al[j];
        g_r[j] = g_r0[j] + u1 * g_sig[j] + sig0 * g_u1[j] +
                 (1.0 - al * r0) * g_u2[j] - u2 * (r0 * g_al[j] + al * g_r0[j]);
    }
    for (int j = 0; j < 6; j++) {
        gr->f[j] = -g_u2[j] / r0 + (u2 / (r0 * r0)) * g_r0[j];
        gr->g[j] = (u1 * g_r0[j] + r0 * g_u1[j] + u2 * g_sig[j] +
                    sig0 * g_u2[j]) / sqmu;
        gr->fd[j] = -sqmu / (r * r0) * g_u1[j] -
                    c->fd * (g_r[j] / r + g_r0[j] / r0);
        gr->gd[j] = -g_u2[j] / r + (u2 / (r * r)) * g_r[j];
    }
}

static void kep_stm_d(const double *x0, const kep_fg *c, const kep_grad *gr,
                      double *phi)
{
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 6; j++) {
            double base_r = (j < 3) ? (j == i ? c->f : 0.0)
                                    : (j - 3 == i ? c->g : 0.0);
            double base_v = (j < 3) ? (j == i ? c->fd : 0.0)
                                    : (j - 3 == i ? c->gd : 0.0);
            phi[i * 6 + j] = base_r + x0[i] * gr->f[j] + x0[i + 3] * gr->g[j];
            phi[(i + 3) * 6 + j] =
                base_v + x0[i] * gr->fd[j] + x0[i + 3] * gr->gd[j];
        }
    }
}

// ---------------------------------------------------------------------------
// Kepler
// ---------------------------------------------------------------------------

typedef struct kepler_job {
    const bm_astro_kepler_desc *desc;
    const float *state_in;
    const float *dt;
    float *state_out;
    float *stm_out;
    claim_ctr ctr;
    _Atomic uint32_t err;
    _Atomic uint64_t st[4];
} kepler_job;

static uint32_t kepler_item(const bm_astro_kepler_desc *desc, const float *si,
                            float dtf, float *so, float *stm, double *lag,
                            double *de, double *dh, uint32_t *iters)
{
    double x0[6];
    int nf = !isfinite(dtf);
    for (int i = 0; i < 6; i++) {
        x0[i] = (double)si[i];
        if (!isfinite(si[i])) nf = 1;
    }
    if (nf) return ASTRO_ERR_NF;
    const double mu = (double)desc->mu;
    kep_sol k;
    uint32_t e = kepler_solve_d(x0, (double)dtf, mu, &k);
    if (e != 0u) return e;
    kep_fg c = kep_coeffs_d(&k);
    double out[6];
    for (int i = 0; i < 3; i++) {
        out[i] = c.f * x0[i] + c.g * x0[i + 3];
        out[i + 3] = c.fd * x0[i] + c.gd * x0[i + 3];
    }
    float of[6];
    for (int i = 0; i < 6; i++) {
        of[i] = (float)out[i];
        if (!isfinite(of[i])) return ASTRO_ERR_NF;
    }
    if (stm != NULL) {
        kep_grad gr;
        double phi[36];
        kep_gradients_d(x0, mu, &k, &c, &gr);
        kep_stm_d(x0, &c, &gr, phi);
        for (int i = 0; i < 36; i++) {
            float v = (float)phi[i];
            if (!isfinite(v)) return ASTRO_ERR_NF;
            stm[i] = v;
        }
    }
    memcpy(so, of, sizeof of);
    double o[6];
    for (int i = 0; i < 6; i++) o[i] = (double)of[i];
    double r1 = sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
    double e0 = 0.5 * (x0[3] * x0[3] + x0[4] * x0[4] + x0[5] * x0[5]) -
                mu / k.r0;
    double e1 = 0.5 * (o[3] * o[3] + o[4] * o[4] + o[5] * o[5]) - mu / r1;
    double h0[3] = {x0[1] * x0[5] - x0[2] * x0[4],
                    x0[2] * x0[3] - x0[0] * x0[5],
                    x0[0] * x0[4] - x0[1] * x0[3]};
    double h1[3] = {o[1] * o[5] - o[2] * o[4], o[2] * o[3] - o[0] * o[5],
                    o[0] * o[4] - o[1] * o[3]};
    double hn = sqrt(h0[0] * h0[0] + h0[1] * h0[1] + h0[2] * h0[2]);
    double dhx = h1[0] - h0[0], dhy = h1[1] - h0[1], dhz = h1[2] - h0[2];
    *lag = fabs(c.f * c.gd - c.fd * c.g - 1.0);
    *de = fabs(e1 - e0) / fmax(fabs(e0), DBL_MIN);
    *dh = hn > 0.0 ? sqrt(dhx * dhx + dhy * dhy + dhz * dhz) / hn : 0.0;
    *iters = k.iters;
    return 0u;
}

static void kepler_worker(void *ctx, uint32_t tid)
{
    (void)tid;
    kepler_job *j = (kepler_job *)ctx;
    double m_lag = 0.0, m_e = 0.0, m_h = 0.0, m_it = 0.0;
    uint32_t err = 0u;
    uint64_t lo, hi;
    while (claim_next(&j->ctr, &lo, &hi)) {
        for (uint64_t i = lo; i < hi; i++) {
            double lag = 0.0, de = 0.0, dh = 0.0;
            uint32_t it = 0u;
            float *so = j->state_out + i * 6u;
            float *stm = j->stm_out ? j->stm_out + i * 36u : NULL;
            uint32_t e = kepler_item(j->desc, j->state_in + i * 6u, j->dt[i],
                                     so, stm, &lag, &de, &dh, &it);
            if (e != 0u) {
                err |= e;
                memset(so, 0, 6u * sizeof(float));
                if (stm != NULL) memset(stm, 0, 36u * sizeof(float));
                continue;
            }
            m_lag = fmax(m_lag, lag);
            m_e = fmax(m_e, de);
            m_h = fmax(m_h, dh);
            m_it = fmax(m_it, (double)it);
        }
    }
    err_or(&j->err, err);
    stat_max_merge(&j->st[0], m_lag);
    stat_max_merge(&j->st[1], m_e);
    stat_max_merge(&j->st[2], m_h);
    stat_max_merge(&j->st[3], m_it);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_astro_kepler_range_f32(const bm_astro_kepler_desc *desc,
                              const float *state_in, const float *dt,
                              float *state_out, float *stm_out, uint32_t start,
                              uint32_t end, uint32_t threads, double *stats)
{
    kepler_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.state_in = state_in;
    job.dt = dt;
    job.state_out = state_out;
    job.stm_out = stm_out;
    atomic_init(&job.ctr.next, start);
    job.ctr.end = end;
    job.ctr.chunk = ASTRO_CHUNK;
    uint32_t parts = resolve_threads(threads, end - start, 2u * ASTRO_CHUNK);
    if (parts <= 1u) kepler_worker(&job, 0u);
    else bm_sme_pool_run(kepler_worker, &job, parts);
    for (int i = 0; i < 4; i++) stats[i] = stat_load(&job.st[i]);
    return err_to_status(err_rank(atomic_load(&job.err)));
}

bm_status bm_cpu_astro_kepler_f32(const bm_astro_kepler_desc *desc,
                                  const float *state_in, const float *dt,
                                  float *state_out, float *stm_out,
                                  const bm_astro_params *params,
                                  bm_astro_kepler_info *info)
{
    bm_status st = bm_astro_kepler_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    if (state_in == NULL || dt == NULL || state_out == NULL) return BM_ERR_ARG;
    const size_t n = desc->n;
    const size_t sb = n * 24u, db = n * 4u, mb = n * 144u;
    if (f32_overlap(state_out, sb, state_in, sb) ||
        f32_overlap(state_out, sb, dt, db) ||
        f32_overlap(stm_out, mb, state_in, sb) ||
        f32_overlap(stm_out, mb, dt, db) ||
        f32_overlap(stm_out, mb, state_out, sb)) {
        return BM_ERR_ARG;
    }
    double s[4];
    st = bm_cpu_astro_kepler_range_f32(desc, state_in, dt, state_out, stm_out,
                                       0u, desc->n,
                                       params ? params->threads : 0u, s);
    if (st == BM_OK && info != NULL) {
        info->max_lagrange_residual = s[0];
        info->max_energy_drift = s[1];
        info->max_momentum_drift = s[2];
        info->max_iterations = (uint32_t)s[3];
        info->pad0 = 0u;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Gravity-field propagation (NEON, four satellites per vector)
// ---------------------------------------------------------------------------

#define YOSHIDA_W1 1.3512071919596578
#define YOSHIDA_W0 (-1.7024143839193153)

typedef struct prop_consts {
    float mu, r_eq, j2, j3, j4, c22, s22, omega, theta0, rho0, h0, inv_h;
    float min_r;
    int zonal, tess, drag;
} prop_consts;

static void prop_consts_init(const bm_astro_propagate_desc *d, prop_consts *k)
{
    k->mu = d->mu;
    k->r_eq = d->r_eq;
    k->j2 = d->j2;
    k->j3 = d->j3;
    k->j4 = d->j4;
    k->c22 = d->c22;
    k->s22 = d->s22;
    k->omega = d->omega;
    k->theta0 = d->theta0;
    k->rho0 = d->rho0;
    k->h0 = d->h0;
    k->inv_h = d->rho0 > 0.0f ? 1.0f / d->scale_h : 0.0f;
    k->min_r = 0.5f * d->r_eq;
    k->zonal = (d->j2 != 0.0f || d->j3 != 0.0f || d->j4 != 0.0f);
    k->tess = (d->c22 != 0.0f || d->s22 != 0.0f);
    k->drag = d->rho0 > 0.0f;
}

typedef struct v3 {
    float32x4_t x, y, z;
} v3;

static inline float32x4_t vsplat(float v)
{
    return vdupq_n_f32(v);
}

static inline float32x4_t exp4(float32x4_t x)
{
    float l[4];
    vst1q_f32(l, x);
    for (int i = 0; i < 4; i++) l[i] = expf(l[i]);
    return vld1q_f32(l);
}

static inline v3 accel4(const prop_consts *K, v3 r, v3 v, float cth, float sth,
                        float32x4_t bc, float32x4_t *rmin)
{
    float32x4_t rr = r.x * r.x + r.y * r.y + r.z * r.z;
    float32x4_t rn = vsqrtq_f32(rr);
    float32x4_t ir = vsplat(1.0f) / rn;
    float32x4_t ir2 = ir * ir;
    float32x4_t m = vsplat(K->mu) * ir2;
    float32x4_t c = -(m * ir);
    v3 a = {c * r.x, c * r.y, c * r.z};
    if (K->zonal) {
        float32x4_t u = r.z * ir, u2 = u * u;
        float32x4_t q = vsplat(K->r_eq) * ir, q2 = q * q, q3 = q2 * q,
                    q4 = q2 * q2;
        float32x4_t p2 = vsplat(1.5f) * u2 - vsplat(0.5f);
        float32x4_t dp2 = vsplat(3.0f) * u;
        float32x4_t p3 = u * (vsplat(2.5f) * u2 - vsplat(1.5f));
        float32x4_t dp3 = vsplat(7.5f) * u2 - vsplat(1.5f);
        float32x4_t p4 = (vsplat(4.375f) * u2 - vsplat(3.75f)) * u2 +
                         vsplat(0.375f);
        float32x4_t dp4 = u * (vsplat(17.5f) * u2 - vsplat(7.5f));
        float32x4_t t2 = vsplat(K->j2) * q2, t3 = vsplat(K->j3) * q3,
                    t4 = vsplat(K->j4) * q4;
        float32x4_t A = t2 * (vsplat(3.0f) * p2 + u * dp2) +
                        t3 * (vsplat(4.0f) * p3 + u * dp3) +
                        t4 * (vsplat(5.0f) * p4 + u * dp4);
        float32x4_t B = t2 * dp2 + t3 * dp3 + t4 * dp4;
        float32x4_t mA = m * A * ir;
        a.x = a.x + mA * r.x;
        a.y = a.y + mA * r.y;
        a.z = a.z + mA * r.z - m * B;
    }
    if (K->tess) {
        float32x4_t ct = vsplat(cth), st = vsplat(sth);
        float32x4_t xb = ct * r.x + st * r.y;
        float32x4_t yb = ct * r.y - st * r.x;
        float32x4_t c22 = vsplat(K->c22), s22 = vsplat(K->s22);
        float32x4_t Q = c22 * (xb * xb - yb * yb) +
                        vsplat(2.0f) * s22 * xb * yb;
        float32x4_t gx = vsplat(2.0f) * (c22 * xb + s22 * yb);
        float32x4_t gy = vsplat(2.0f) * (s22 * xb - c22 * yb);
        float32x4_t ir5 = ir2 * ir2 * ir;
        float32x4_t f = vsplat(3.0f * K->mu * K->r_eq * K->r_eq) * ir5;
        float32x4_t f5 = vsplat(5.0f) * f * Q * ir2;
        float32x4_t abx = f * gx - f5 * xb;
        float32x4_t aby = f * gy - f5 * yb;
        a.x = a.x + ct * abx - st * aby;
        a.y = a.y + st * abx + ct * aby;
        a.z = a.z - f5 * r.z;
    }
    if (K->drag) {
        float32x4_t om = vsplat(K->omega);
        float32x4_t wx = v.x + om * r.y, wy = v.y - om * r.x, wz = v.z;
        float32x4_t wn = vsqrtq_f32(wx * wx + wy * wy + wz * wz);
        float32x4_t h = rn - vsplat(K->r_eq) - vsplat(K->h0);
        float32x4_t rho = vsplat(K->rho0) * exp4(-(h * vsplat(K->inv_h)));
        float32x4_t kd = vsplat(-0.5f) * bc * rho * wn;
        a.x = a.x + kd * wx;
        a.y = a.y + kd * wy;
        a.z = a.z + kd * wz;
    }
    *rmin = vminq_f32(*rmin, rn);
    return a;
}

// hi + lo accumulation of an increment (TwoSum then renormalise).
static inline void cadd4(float32x4_t *hi, float32x4_t *lo, float32x4_t inc)
{
    float32x4_t s = *hi + inc;
    float32x4_t bp = s - *hi;
    float32x4_t e = (*hi - (s - bp)) + (inc - bp);
    float32x4_t t = *lo + e;
    float32x4_t nh = s + t;
    *lo = t - (nh - s);
    *hi = nh;
}

static double prop_energy_d(const prop_consts *K, const double *x, double t)
{
    double rr = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    double r = sqrt(rr);
    double u = x[2] / r, u2 = u * u, q = (double)K->r_eq / r;
    double p2 = 1.5 * u2 - 0.5, p3 = u * (2.5 * u2 - 1.5);
    double p4 = (4.375 * u2 - 3.75) * u2 + 0.375;
    double zon = (double)K->j2 * q * q * p2 + (double)K->j3 * q * q * q * p3 +
                 (double)K->j4 * q * q * q * q * p4;
    double phi = (double)K->mu / r * (1.0 - zon);
    if (K->tess) {
        double th = (double)K->theta0 + (double)K->omega * t;
        double c = cos(th), s = sin(th);
        double xb = c * x[0] + s * x[1], yb = c * x[1] - s * x[0];
        double Q = (double)K->c22 * (xb * xb - yb * yb) +
                   2.0 * (double)K->s22 * xb * yb;
        phi += 3.0 * (double)K->mu * (double)K->r_eq * (double)K->r_eq * Q /
               (rr * rr * r);
    }
    double hz = x[0] * x[4] - x[1] * x[3];
    double v2 = x[3] * x[3] + x[4] * x[4] + x[5] * x[5];
    return 0.5 * v2 - phi - (double)K->omega * hz;
}

typedef struct prop_job {
    const bm_astro_propagate_desc *desc;
    prop_consts K;
    int rk4;
    const float *state_in;
    const float *bc;
    float *state_out;
    uint32_t start, end;
    claim_ctr ctr;
    _Atomic uint32_t err;
    _Atomic uint64_t st[2];
    _Atomic uint64_t min_r_neg;
} prop_job;

static void prop_group(prop_job *j, uint64_t g0, double *m_e, double *m_h,
                       double *m_rmin, uint32_t *err)
{
    const bm_astro_propagate_desc *d = j->desc;
    const prop_consts *K = &j->K;
    float lx[6][4], lb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t cnt = 0u;
    for (uint32_t l = 0u; l < 4u; l++) {
        uint64_t i = g0 + l;
        if (i >= j->end) i = j->end - 1u;
        else cnt++;
        for (int c = 0; c < 6; c++) lx[c][l] = j->state_in[i * 6u + c];
        if (K->drag) lb[l] = j->bc[i];
    }
    v3 rh = {vld1q_f32(lx[0]), vld1q_f32(lx[1]), vld1q_f32(lx[2])};
    v3 vh = {vld1q_f32(lx[3]), vld1q_f32(lx[4]), vld1q_f32(lx[5])};
    float32x4_t zero = vsplat(0.0f);
    v3 rl = {zero, zero, zero}, vl = {zero, zero, zero};
    float32x4_t bc = vld1q_f32(lb);
    float32x4_t rmin = vsplat(INFINITY);
    const float dt = d->dt;
    const uint32_t ns = d->n_steps;
    if (!j->rk4) {
        const float cs[4] = {(float)(0.5 * YOSHIDA_W1),
                             (float)(0.5 * (YOSHIDA_W0 + YOSHIDA_W1)),
                             (float)(0.5 * (YOSHIDA_W0 + YOSHIDA_W1)),
                             (float)(0.5 * YOSHIDA_W1)};
        const float ds[3] = {(float)YOSHIDA_W1, (float)YOSHIDA_W0,
                             (float)YOSHIDA_W1};
        const double tc[3] = {0.5 * YOSHIDA_W1, 0.5,
                              1.0 - 0.5 * YOSHIDA_W1};
        for (uint32_t s = 0u; s < ns; s++) {
            for (int sub = 0; sub < 4; sub++) {
                float32x4_t cdt = vsplat(cs[sub] * dt);
                cadd4(&rh.x, &rl.x, cdt * vh.x);
                cadd4(&rh.y, &rl.y, cdt * vh.y);
                cadd4(&rh.z, &rl.z, cdt * vh.z);
                rl.x = vfmaq_f32(rl.x, cdt, vl.x);
                rl.y = vfmaq_f32(rl.y, cdt, vl.y);
                rl.z = vfmaq_f32(rl.z, cdt, vl.z);
                if (sub == 3) break;
                float cth = 1.0f, sth = 0.0f;
                if (K->tess) {
                    double th = (double)K->theta0 +
                                (double)K->omega * (double)dt *
                                    ((double)s + tc[sub]);
                    cth = (float)cos(th);
                    sth = (float)sin(th);
                }
                v3 a = accel4(K, rh, vh, cth, sth, bc, &rmin);
                float32x4_t ddt = vsplat(ds[sub] * dt);
                cadd4(&vh.x, &vl.x, ddt * a.x);
                cadd4(&vh.y, &vl.y, ddt * a.y);
                cadd4(&vh.z, &vl.z, ddt * a.z);
            }
        }
    } else {
        const float32x4_t hdt = vsplat(0.5f * dt), fdt = vsplat(dt),
                          sdt = vsplat(dt / 6.0f), two = vsplat(2.0f);
        for (uint32_t s = 0u; s < ns; s++) {
            float cth[3] = {1.0f, 1.0f, 1.0f}, sth[3] = {0.0f, 0.0f, 0.0f};
            if (K->tess) {
                for (int q = 0; q < 3; q++) {
                    double th = (double)K->theta0 +
                                (double)K->omega * (double)dt *
                                    ((double)s + 0.5 * (double)q);
                    cth[q] = (float)cos(th);
                    sth[q] = (float)sin(th);
                }
            }
            v3 k1v = accel4(K, rh, vh, cth[0], sth[0], bc, &rmin);
            v3 r2 = {rh.x + hdt * vh.x, rh.y + hdt * vh.y, rh.z + hdt * vh.z};
            v3 v2 = {vh.x + hdt * k1v.x, vh.y + hdt * k1v.y,
                     vh.z + hdt * k1v.z};
            v3 k2v = accel4(K, r2, v2, cth[1], sth[1], bc, &rmin);
            v3 r3 = {rh.x + hdt * v2.x, rh.y + hdt * v2.y, rh.z + hdt * v2.z};
            v3 v3s = {vh.x + hdt * k2v.x, vh.y + hdt * k2v.y,
                      vh.z + hdt * k2v.z};
            v3 k3v = accel4(K, r3, v3s, cth[1], sth[1], bc, &rmin);
            v3 r4 = {rh.x + fdt * v3s.x, rh.y + fdt * v3s.y,
                     rh.z + fdt * v3s.z};
            v3 v4 = {vh.x + fdt * k3v.x, vh.y + fdt * k3v.y,
                     vh.z + fdt * k3v.z};
            v3 k4v = accel4(K, r4, v4, cth[2], sth[2], bc, &rmin);
            cadd4(&rh.x, &rl.x,
                  sdt * (vh.x + two * (v2.x + v3s.x) + v4.x));
            cadd4(&rh.y, &rl.y,
                  sdt * (vh.y + two * (v2.y + v3s.y) + v4.y));
            cadd4(&rh.z, &rl.z,
                  sdt * (vh.z + two * (v2.z + v3s.z) + v4.z));
            rl.x = vfmaq_f32(rl.x, fdt, vl.x);
            rl.y = vfmaq_f32(rl.y, fdt, vl.y);
            rl.z = vfmaq_f32(rl.z, fdt, vl.z);
            cadd4(&vh.x, &vl.x,
                  sdt * (k1v.x + two * (k2v.x + k3v.x) + k4v.x));
            cadd4(&vh.y, &vl.y,
                  sdt * (k1v.y + two * (k2v.y + k3v.y) + k4v.y));
            cadd4(&vh.z, &vl.z,
                  sdt * (k1v.z + two * (k2v.z + k3v.z) + k4v.z));
        }
    }
    float ox[6][4], om[4];
    vst1q_f32(ox[0], rh.x + rl.x);
    vst1q_f32(ox[1], rh.y + rl.y);
    vst1q_f32(ox[2], rh.z + rl.z);
    vst1q_f32(ox[3], vh.x + vl.x);
    vst1q_f32(ox[4], vh.y + vl.y);
    vst1q_f32(ox[5], vh.z + vl.z);
    vst1q_f32(om, rmin);
    const double tend = (double)d->dt * (double)d->n_steps;
    for (uint32_t l = 0u; l < cnt; l++) {
        uint64_t i = g0 + l;
        double x0[6], x1[6];
        uint32_t e = 0u;
        for (int c = 0; c < 6; c++) {
            x0[c] = (double)lx[c][l];
            x1[c] = (double)ox[c][l];
            if (!isfinite(lx[c][l]) || !isfinite(ox[c][l])) e = ASTRO_ERR_NF;
        }
        if (K->drag && !isfinite(lb[l])) e = ASTRO_ERR_NF;
        else if (e == 0u && K->drag && lb[l] < 0.0f) e = ASTRO_ERR_RANGE;
        if (e == 0u && !(om[l] >= K->min_r)) {
            e = isfinite(om[l]) ? ASTRO_ERR_RANGE : ASTRO_ERR_NF;
        }
        float *dst = j->state_out + i * 6u;
        if (e != 0u) {
            *err |= e;
            memset(dst, 0, 6u * sizeof(float));
            continue;
        }
        for (int c = 0; c < 6; c++) dst[c] = ox[c][l];
        double e0 = prop_energy_d(K, x0, 0.0), e1 = prop_energy_d(K, x1, tend);
        double h0x = x0[1] * x0[5] - x0[2] * x0[4];
        double h0y = x0[2] * x0[3] - x0[0] * x0[5];
        double h0z = x0[0] * x0[4] - x0[1] * x0[3];
        double hz1 = x1[0] * x1[4] - x1[1] * x1[3];
        double hn = sqrt(h0x * h0x + h0y * h0y + h0z * h0z);
        *m_e = fmax(*m_e, fabs(e1 - e0) / fmax(fabs(e0), DBL_MIN));
        *m_h = fmax(*m_h, hn > 0.0 ? fabs(hz1 - h0z) / hn : 0.0);
        *m_rmin = fmin(*m_rmin, (double)om[l]);
    }
}

static void prop_worker(void *ctx, uint32_t tid)
{
    (void)tid;
    prop_job *j = (prop_job *)ctx;
    double m_e = 0.0, m_h = 0.0, m_r = INFINITY;
    uint32_t err = 0u;
    uint64_t lo, hi;
    while (claim_next(&j->ctr, &lo, &hi)) {
        for (uint64_t g = lo; g < hi; g++) {
            prop_group(j, (uint64_t)j->start + g * 4u, &m_e, &m_h, &m_r, &err);
        }
    }
    err_or(&j->err, err);
    stat_max_merge(&j->st[0], m_e);
    stat_max_merge(&j->st[1], m_h);
    if (isfinite(m_r)) {
        // Larger bits of the reciprocal track the smallest radius.
        stat_max_merge(&j->min_r_neg, 1.0 / fmax(m_r, DBL_MIN));
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_astro_propagate_range_f32(const bm_astro_propagate_desc *desc,
                                 const float *state_in, const float *bc,
                                 float *state_out, uint32_t start,
                                 uint32_t end, uint32_t threads,
                                 double *stats)
{
    prop_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    prop_consts_init(desc, &job.K);
    job.rk4 = desc->integrator == BM_ASTRO_INTEG_RK4 || desc->rho0 > 0.0f;
    job.state_in = state_in;
    job.bc = bc;
    job.state_out = state_out;
    job.start = start;
    job.end = end;
    uint64_t groups = ((uint64_t)(end - start) + 3u) / 4u;
    atomic_init(&job.ctr.next, 0u);
    job.ctr.end = groups;
    uint64_t work = (uint64_t)desc->n_steps;
    job.ctr.chunk = work >= 1024u ? 1u : (work >= 64u ? 4u : 16u);
    uint32_t parts = resolve_threads(threads, groups, job.ctr.chunk);
    if (parts <= 1u) prop_worker(&job, 0u);
    else bm_sme_pool_run(prop_worker, &job, parts);
    stats[0] = stat_load(&job.st[0]);
    stats[1] = stat_load(&job.st[1]);
    double inv = stat_load(&job.min_r_neg);
    stats[2] = inv > 0.0 ? 1.0 / inv : INFINITY;
    stats[3] = 0.0;
    return err_to_status(err_rank(atomic_load(&job.err)));
}

bm_status bm_cpu_astro_propagate_f32(const bm_astro_propagate_desc *desc,
                                     const float *state_in, const float *bc,
                                     float *state_out,
                                     const bm_astro_params *params,
                                     bm_astro_propagate_info *info)
{
    bm_status st = bm_astro_propagate_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    if (state_in == NULL || state_out == NULL) return BM_ERR_ARG;
    if (desc->rho0 > 0.0f && bc == NULL) return BM_ERR_ARG;
    const size_t sb = (size_t)desc->n * 24u, bb = (size_t)desc->n * 4u;
    if (f32_overlap(state_out, sb, state_in, sb) ||
        (desc->rho0 > 0.0f && f32_overlap(state_out, sb, bc, bb))) {
        return BM_ERR_ARG;
    }
    double s[4];
    st = bm_cpu_astro_propagate_range_f32(desc, state_in, bc, state_out, 0u,
                                          desc->n,
                                          params ? params->threads : 0u, s);
    if (st == BM_OK && info != NULL) {
        info->max_energy_drift = s[0];
        info->max_hz_drift = s[1];
        info->min_radius = s[2];
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Izzo (2015) Lambert solver (double)
// ---------------------------------------------------------------------------

// t - sin t and sinh t - t without cancellation near 0.
static inline double t_minus_sin_d(double t)
{
    if (fabs(t) < 1.0) {
        double t2 = t * t;
        double s = 1.0 / 6.0 -
                   t2 * (1.0 / 120.0 -
                         t2 * (1.0 / 5040.0 -
                               t2 * (1.0 / 362880.0 -
                                     t2 * (1.0 / 39916800.0 -
                                           t2 * (1.0 / 6227020800.0 -
                                                 t2 / 1307674368000.0)))));
        return t * t2 * s;
    }
    return t - sin(t);
}

static inline double sinh_minus_t_d(double t)
{
    if (fabs(t) < 1.0) {
        double t2 = t * t;
        double s = 1.0 / 6.0 +
                   t2 * (1.0 / 120.0 +
                         t2 * (1.0 / 5040.0 +
                               t2 * (1.0 / 362880.0 +
                                     t2 * (1.0 / 39916800.0 +
                                           t2 * (1.0 / 6227020800.0 +
                                                 t2 / 1307674368000.0)))));
        return t * t2 * s;
    }
    return sinh(t) - t;
}

typedef struct lam_d {
    double lam, lam2, lam3, lam5;
    double M;
} lam_d;

// Non-dimensional time of flight T(x) for M revolutions.
static double lam_tof_d(const lam_d *g, double x)
{
    const double lam = g->lam, l2 = g->lam2;
    const double dist = fabs(x - 1.0);
    const double omx2 = 1.0 - x * x;
    if (dist < 0.01) {
        double y = sqrt(1.0 - l2 * omx2);
        double eta = y - lam * x;
        double s1 = 0.5 * (1.0 - lam - x * eta);
        double sum = 1.0, term = 1.0;
        for (int j = 0; j < 64; j++) {
            term *= (3.0 + j) / (2.5 + j) * s1;
            sum += term;
            if (fabs(term) < 1e-16 * fabs(sum)) break;
        }
        double q = 4.0 / 3.0 * sum;
        double t = 0.5 * (eta * eta * eta * q + 4.0 * lam * eta);
        if (g->M > 0.0) t += g->M * ASTRO_PI / pow(fabs(omx2), 1.5);
        return t;
    }
    if (dist < 0.2) {
        if (x < 1.0) {
            double a = 1.0 / omx2;
            double al = 2.0 * acos(x);
            double be = 2.0 * asin(sqrt(l2 * omx2));
            if (lam < 0.0) be = -be;
            return 0.5 * a * sqrt(a) *
                   (t_minus_sin_d(al) - t_minus_sin_d(be) +
                    2.0 * ASTRO_PI * g->M);
        }
        double ma = -1.0 / omx2;
        double al = 2.0 * acosh(x);
        double be = 2.0 * asinh(sqrt(-l2 * omx2));
        if (lam < 0.0) be = -be;
        return 0.5 * ma * sqrt(ma) * (sinh_minus_t_d(al) - sinh_minus_t_d(be));
    }
    double E = x * x - 1.0;
    double rho = fabs(E);
    double z = sqrt(1.0 + l2 * E);
    double y = sqrt(rho);
    double gg = x * z - lam * E;
    double d;
    if (E < 0.0) {
        if (gg > 1.0) gg = 1.0;
        if (gg < -1.0) gg = -1.0;
        d = g->M * ASTRO_PI + acos(gg);
    } else {
        d = log(y * (z - lam * x) + gg);
    }
    return (x - lam * z - d / y) / E;
}

static void lam_derivs_d(const lam_d *g, double x, double T, double *d1,
                         double *d2, double *d3)
{
    const double l2 = g->lam2, l3 = g->lam3, l5 = g->lam5;
    double umx2 = 1.0 - x * x;
    double y = sqrt(1.0 - l2 * umx2);
    double y3 = y * y * y, y5 = y3 * y * y;
    *d1 = (3.0 * T * x - 2.0 + 2.0 * l3 * x / y) / umx2;
    *d2 = (3.0 * T + 5.0 * x * (*d1) + 2.0 * (1.0 - l2) * l3 / y3) / umx2;
    *d3 = (7.0 * x * (*d2) + 8.0 * (*d1) - 6.0 * (1.0 - l2) * l5 * x / y5) /
          umx2;
}

static uint32_t lam_householder_d(const lam_d *g, double T, double *x,
                                  uint32_t *iters)
{
    double xc = *x;
    for (uint32_t it = 0u; it < ASTRO_LAM_MAX_ITERS; it++) {
        if (fabs(1.0 - xc * xc) < 1e-12) xc = (xc > 0.0) ? xc - 1e-6 : xc + 1e-6;
        double t = lam_tof_d(g, xc);
        double d1, d2, d3;
        lam_derivs_d(g, xc, t, &d1, &d2, &d3);
        double dl = t - T;
        double d12 = d1 * d1;
        double den = d1 * (d12 - dl * d2) + d3 * dl * dl / 6.0;
        if (!isfinite(den) || den == 0.0) return ASTRO_ERR_RANGE;
        double xn = xc - dl * (d12 - dl * d2 * 0.5) / den;
        if (!isfinite(xn)) return ASTRO_ERR_RANGE;
        if (xn <= -1.0) xn = 0.5 * (xc - 1.0);
        double dx = fabs(xn - xc);
        xc = xn;
        if (dx <= 1e-13 * (1.0 + fabs(xc))) {
            *x = xc;
            *iters = it + 1u;
            return 0u;
        }
    }
    double t = lam_tof_d(g, xc);
    *x = xc;
    *iters = ASTRO_LAM_MAX_ITERS;
    return fabs(t - T) <= 1e-10 * T ? 0u : ASTRO_ERR_RANGE;
}

static uint32_t lambert_item_d(const double *r1, const double *r2, double tof,
                               double mu, uint32_t revs, uint32_t flags,
                               double *v1, double *v2, uint32_t *iters)
{
    *iters = 0u;
    if (!(tof > 0.0)) return ASTRO_ERR_RANGE;
    double cx = r2[0] - r1[0], cy = r2[1] - r1[1], cz = r2[2] - r1[2];
    double c = sqrt(cx * cx + cy * cy + cz * cz);
    double r1n = sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]);
    double r2n = sqrt(r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]);
    if (!(r1n > 0.0) || !(r2n > 0.0) || !(c > 0.0)) return ASTRO_ERR_RANGE;
    double s = 0.5 * (r1n + r2n + c);
    double i1[3] = {r1[0] / r1n, r1[1] / r1n, r1[2] / r1n};
    double i2[3] = {r2[0] / r2n, r2[1] / r2n, r2[2] / r2n};
    double h[3] = {i1[1] * i2[2] - i1[2] * i2[1], i1[2] * i2[0] - i1[0] * i2[2],
                   i1[0] * i2[1] - i1[1] * i2[0]};
    double hn = sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
    if (!(hn > 1e-12)) return ASTRO_ERR_RANGE;
    for (int i = 0; i < 3; i++) h[i] /= hn;
    double lam2 = 1.0 - c / s;
    if (lam2 < 0.0) lam2 = 0.0;
    double lam = sqrt(lam2);
    double t1[3], t2[3];
    if (h[2] < 0.0) {
        lam = -lam;
        t1[0] = i1[1] * h[2] - i1[2] * h[1];
        t1[1] = i1[2] * h[0] - i1[0] * h[2];
        t1[2] = i1[0] * h[1] - i1[1] * h[0];
        t2[0] = i2[1] * h[2] - i2[2] * h[1];
        t2[1] = i2[2] * h[0] - i2[0] * h[2];
        t2[2] = i2[0] * h[1] - i2[1] * h[0];
    } else {
        t1[0] = h[1] * i1[2] - h[2] * i1[1];
        t1[1] = h[2] * i1[0] - h[0] * i1[2];
        t1[2] = h[0] * i1[1] - h[1] * i1[0];
        t2[0] = h[1] * i2[2] - h[2] * i2[1];
        t2[1] = h[2] * i2[0] - h[0] * i2[2];
        t2[2] = h[0] * i2[1] - h[1] * i2[0];
    }
    if ((flags & BM_ASTRO_LAMBERT_RETROGRADE) != 0u) {
        lam = -lam;
        for (int i = 0; i < 3; i++) {
            t1[i] = -t1[i];
            t2[i] = -t2[i];
        }
    }
    lam_d g;
    g.lam = lam;
    g.lam2 = lam * lam;
    g.lam3 = g.lam2 * lam;
    g.lam5 = g.lam3 * g.lam2;
    g.M = (double)revs;
    const double T = sqrt(2.0 * mu / (s * s * s)) * tof;
    double x;
    if (revs == 0u) {
        double t00 = acos(lam) + lam * sqrt(1.0 - g.lam2);
        double t1v = 2.0 / 3.0 * (1.0 - g.lam3);
        if (T >= t00) {
            x = pow(t00 / T, 2.0 / 3.0) - 1.0;
        } else if (T <= t1v) {
            x = 2.5 * t1v * (t1v - T) / (T * (1.0 - g.lam5)) + 1.0;
        } else {
            x = exp(log(2.0) * log(T / t00) / log(t1v / t00)) - 1.0;
        }
    } else {
        double xm = 0.0;
        for (int it = 0; it < 30; it++) {
            double tm = lam_tof_d(&g, xm);
            double d1, d2, d3;
            lam_derivs_d(&g, xm, tm, &d1, &d2, &d3);
            double den = 2.0 * d2 * d2 - d1 * d3;
            if (!isfinite(den) || den == 0.0) break;
            double xn = xm - 2.0 * d1 * d2 / den;
            if (!isfinite(xn) || xn <= -1.0 || xn >= 1.0) break;
            double dx = fabs(xn - xm);
            xm = xn;
            if (dx < 1e-14) break;
        }
        double tmin = lam_tof_d(&g, xm);
        if (!(T >= tmin)) return ASTRO_ERR_RANGE;
        double Mp = (double)revs * ASTRO_PI;
        if ((flags & BM_ASTRO_LAMBERT_RIGHT_BRANCH) != 0u) {
            double t = pow(8.0 * T / Mp, 2.0 / 3.0);
            x = (t - 1.0) / (t + 1.0);
        } else {
            double t = pow((Mp + ASTRO_PI) / (8.0 * T), 2.0 / 3.0);
            x = (t - 1.0) / (t + 1.0);
        }
    }
    uint32_t e = lam_householder_d(&g, T, &x, iters);
    if (e != 0u) return e;
    if (revs > 0u && !(x > -1.0 && x < 1.0)) return ASTRO_ERR_RANGE;
    double gam = sqrt(mu * s / 2.0);
    double rho = (r1n - r2n) / c;
    double sig = sqrt(fmax(0.0, 1.0 - rho * rho));
    double y = sqrt(1.0 - g.lam2 + g.lam2 * x * x);
    double vr1 = gam * ((lam * y - x) - rho * (lam * y + x)) / r1n;
    double vr2 = -gam * ((lam * y - x) + rho * (lam * y + x)) / r2n;
    double vt = gam * sig * (y + lam * x);
    double vt1 = vt / r1n, vt2 = vt / r2n;
    for (int i = 0; i < 3; i++) {
        v1[i] = vr1 * i1[i] + vt1 * t1[i];
        v2[i] = vr2 * i2[i] + vt2 * t2[i];
    }
    return 0u;
}

typedef struct lambert_job {
    const bm_astro_lambert_desc *desc;
    const float *r1, *r2, *tof;
    float *v1, *v2;
    claim_ctr ctr;
    _Atomic uint32_t err;
    _Atomic uint64_t failed;
    _Atomic uint64_t st[3];
} lambert_job;

static void lambert_worker(void *ctx, uint32_t tid)
{
    (void)tid;
    lambert_job *j = (lambert_job *)ctx;
    const double mu = (double)j->desc->mu;
    double m_it = 0.0, m_v1 = 0.0, m_v2 = 0.0;
    uint32_t err = 0u;
    uint64_t failed = 0u, lo, hi;
    while (claim_next(&j->ctr, &lo, &hi)) {
        for (uint64_t i = lo; i < hi; i++) {
            double a[3], b[3], v1[3], v2[3];
            double t = (double)j->tof[i];
            uint32_t e = isfinite(j->tof[i]) ? 0u : ASTRO_ERR_NF;
            for (int c = 0; c < 3; c++) {
                a[c] = (double)j->r1[i * 3u + c];
                b[c] = (double)j->r2[i * 3u + c];
                if (!isfinite(j->r1[i * 3u + c]) ||
                    !isfinite(j->r2[i * 3u + c])) {
                    e = ASTRO_ERR_NF;
                }
            }
            uint32_t it = 0u;
            if (e == 0u) {
                e = lambert_item_d(a, b, t, mu, j->desc->revs, j->desc->flags,
                                   v1, v2, &it);
            }
            float o1[3], o2[3];
            if (e == 0u) {
                for (int c = 0; c < 3; c++) {
                    o1[c] = (float)v1[c];
                    o2[c] = (float)v2[c];
                    if (!isfinite(o1[c]) || !isfinite(o2[c])) e = ASTRO_ERR_NF;
                }
            }
            if (e != 0u) {
                err |= e;
                failed++;
                memset(j->v1 + i * 3u, 0, 3u * sizeof(float));
                memset(j->v2 + i * 3u, 0, 3u * sizeof(float));
                continue;
            }
            memcpy(j->v1 + i * 3u, o1, sizeof o1);
            memcpy(j->v2 + i * 3u, o2, sizeof o2);
            m_it = fmax(m_it, (double)it);
            m_v1 = fmax(m_v1, sqrt(v1[0] * v1[0] + v1[1] * v1[1] +
                                   v1[2] * v1[2]));
            m_v2 = fmax(m_v2, sqrt(v2[0] * v2[0] + v2[1] * v2[1] +
                                   v2[2] * v2[2]));
        }
    }
    err_or(&j->err, err);
    atomic_fetch_add_explicit(&j->failed, failed, memory_order_relaxed);
    stat_max_merge(&j->st[0], m_it);
    stat_max_merge(&j->st[1], m_v1);
    stat_max_merge(&j->st[2], m_v2);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_astro_lambert_range_f32(const bm_astro_lambert_desc *desc,
                               const float *r1, const float *r2,
                               const float *tof, float *v1_out, float *v2_out,
                               uint32_t start, uint32_t end, uint32_t threads,
                               double *stats)
{
    lambert_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.r1 = r1;
    job.r2 = r2;
    job.tof = tof;
    job.v1 = v1_out;
    job.v2 = v2_out;
    atomic_init(&job.ctr.next, start);
    job.ctr.end = end;
    job.ctr.chunk = ASTRO_CHUNK;
    uint32_t parts = resolve_threads(threads, end - start, 2u * ASTRO_CHUNK);
    if (parts <= 1u) lambert_worker(&job, 0u);
    else bm_sme_pool_run(lambert_worker, &job, parts);
    stats[0] = stat_load(&job.st[0]);
    stats[1] = stat_load(&job.st[1]);
    stats[2] = stat_load(&job.st[2]);
    stats[3] = (double)atomic_load(&job.failed);
    return err_to_status(err_rank(atomic_load(&job.err)));
}

bm_status bm_cpu_astro_lambert_f32(const bm_astro_lambert_desc *desc,
                                   const float *r1, const float *r2,
                                   const float *tof, float *v1_out,
                                   float *v2_out,
                                   const bm_astro_params *params,
                                   bm_astro_lambert_info *info)
{
    bm_status st = bm_astro_lambert_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    if (r1 == NULL || r2 == NULL || tof == NULL || v1_out == NULL ||
        v2_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t pb = (size_t)desc->n * 12u, tb = (size_t)desc->n * 4u;
    if (f32_overlap(v1_out, pb, v2_out, pb) ||
        f32_overlap(v1_out, pb, r1, pb) || f32_overlap(v1_out, pb, r2, pb) ||
        f32_overlap(v1_out, pb, tof, tb) || f32_overlap(v2_out, pb, r1, pb) ||
        f32_overlap(v2_out, pb, r2, pb) || f32_overlap(v2_out, pb, tof, tb)) {
        return BM_ERR_ARG;
    }
    double s[4];
    st = bm_cpu_astro_lambert_range_f32(desc, r1, r2, tof, v1_out, v2_out, 0u,
                                        desc->n,
                                        params ? params->threads : 0u, s);
    if (info != NULL && (st == BM_OK || st == BM_ERR_RANGE)) {
        info->max_iterations = (uint32_t)s[0];
        info->failed = (uint32_t)s[3];
        info->max_v1 = s[1];
        info->max_v2 = s[2];
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Conjunction screening (double)
// ---------------------------------------------------------------------------

// 64-point Gauss-Legendre rule on [-1, 1] by Newton on P64, shared with the
// GPU collision probability.
static double g_gl_x[64], g_gl_w[64];
static pthread_once_t g_gl_once = PTHREAD_ONCE_INIT;

static void build_gauss_legendre64(void)
{
    const int n = 64;
    for (int i = 0; i < n / 2; i++) {
        double x = cos(ASTRO_PI * ((double)i + 0.75) / ((double)n + 0.5));
        double dp = 1.0;
        for (int it = 0; it < 100; it++) {
            double p0 = 1.0, p1 = x;
            for (int k = 2; k <= n; k++) {
                double p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            dp = n * (x * p1 - p0) / (x * x - 1.0);
            double dx = p1 / dp;
            x -= dx;
            if (fabs(dx) < 1e-16) break;
        }
        double w = 2.0 / ((1.0 - x * x) * dp * dp);
        g_gl_x[i] = -x;
        g_gl_w[i] = w;
        g_gl_x[n - 1 - i] = x;
        g_gl_w[n - 1 - i] = w;
    }
}

__attribute__((visibility("hidden"))) void
bm_astro_gauss_legendre64(const double **nodes, const double **weights)
{
    pthread_once(&g_gl_once, build_gauss_legendre64);
    *nodes = g_gl_x;
    *weights = g_gl_w;
}

// exp(-x) I0(x) for x >= 0.
static double i0e_d(double x)
{
    if (x < 30.0) {
        double q = 0.25 * x * x, t = 1.0, s = 1.0;
        for (int k = 1; k < 200; k++) {
            t *= q / ((double)k * (double)k);
            s += t;
            if (t < 1e-17 * s) break;
        }
        return s * exp(-x);
    }
    double ix = 1.0 / x, t = 1.0, s = 1.0;
    for (int k = 1; k <= 20; k++) {
        double a = 2.0 * k - 1.0;
        t *= a * a / (8.0 * k) * ix;
        s += t;
    }
    return s / sqrt(ASTRO_TWO_PI * x);
}

// Foster: probability that an isotropic 2D Gaussian (sigma) centred at miss
// distance d falls inside a disk of radius R, reduced to the radial integral
// int_0^R rho / sigma^2 exp(-(rho - d)^2 / 2 sigma^2) I0e(rho d / sigma^2).
// The exponent is taken relative to its smallest value on [0, R], at
// c = min(d, R), and the 64-point Gauss-Legendre window keeps every radius
// where it rises by at most 50, so tiny probabilities keep full relative
// accuracy.
static double pc_foster_d(double d, double R, double sigma)
{
    if (!(R > 0.0)) return 0.0;
    double c = fmin(d, R);
    double reach = sqrt((d - c) * (d - c) + 100.0 * sigma * sigma);
    double lo = fmax(0.0, d - reach), hi = fmin(R, d + 10.0 * sigma);
    if (!(hi > lo)) return 0.0;
    const double *gx, *gw;
    bm_astro_gauss_legendre64(&gx, &gw);
    double half = 0.5 * (hi - lo), mid = 0.5 * (hi + lo);
    double is2 = 1.0 / (sigma * sigma);
    double acc = 0.0;
    for (int i = 0; i < 64; i++) {
        double rho = mid + half * gx[i];
        double e2 = (rho - c) * (rho + c - 2.0 * d);
        acc += gw[i] * rho * exp(-0.5 * e2 * is2) * i0e_d(rho * d * is2);
    }
    double base = exp(-0.5 * (d - c) * (d - c) * is2);
    return fmin(1.0, base * acc * half * is2);
}

typedef struct conj_obj {
    double rp, ra;
} conj_obj;

typedef struct conj_job {
    const bm_astro_conjunction_desc *desc;
    const float *prim, *cat, *psig, *csig;
    uint32_t *count, *index;
    float *data;
    double *eph;     // [obj][k][6]
    double *sph;     // [obj][k][4]
    conj_obj *orb;   // [obj]
    uint32_t n_obj;
    double dtk;
    claim_ctr ctr;
    _Atomic uint32_t err;
    _Atomic uint64_t events;
    _Atomic uint64_t overflow;
    _Atomic uint64_t st_min_inv;
    _Atomic uint64_t st_pc;
} conj_job;

static const float *conj_state(const conj_job *j, uint32_t o)
{
    return o < j->desc->n_primary ? j->prim + (size_t)o * 6u
                                  : j->cat + (size_t)(o - j->desc->n_primary) *
                                                 6u;
}

static void conj_ephem_worker(void *ctx, uint32_t tid)
{
    (void)tid;
    conj_job *j = (conj_job *)ctx;
    const uint32_t K = j->desc->n_intervals;
    const double mu = (double)j->desc->mu;
    uint32_t err = 0u;
    uint64_t lo, hi;
    while (claim_next(&j->ctr, &lo, &hi)) {
        for (uint64_t o = lo; o < hi; o++) {
            const float *s = conj_state(j, (uint32_t)o);
            double x0[6];
            uint32_t e = 0u;
            for (int c = 0; c < 6; c++) {
                x0[c] = (double)s[c];
                if (!isfinite(s[c])) e = ASTRO_ERR_NF;
            }
            double *eo = j->eph + (size_t)o * (K + 1u) * 6u;
            const float *sgp = o < j->desc->n_primary ? j->psig : j->csig;
            const float sg = sgp == NULL ? j->desc->sigma
                             : sgp[o < j->desc->n_primary
                                       ? o
                                       : o - j->desc->n_primary];
            uint32_t es = !isfinite(sg) ? ASTRO_ERR_NF
                          : (sg > 0.0f ? 0u : ASTRO_ERR_RANGE);
            err |= es;
            if (e == 0u) {
                double r = sqrt(x0[0] * x0[0] + x0[1] * x0[1] + x0[2] * x0[2]);
                double v2 = x0[3] * x0[3] + x0[4] * x0[4] + x0[5] * x0[5];
                if (!(r > 0.0)) e = ASTRO_ERR_RANGE;
                else {
                    double al = 2.0 / r - v2 / mu;
                    double hx = x0[1] * x0[5] - x0[2] * x0[4];
                    double hy = x0[2] * x0[3] - x0[0] * x0[5];
                    double hz = x0[0] * x0[4] - x0[1] * x0[3];
                    double p = (hx * hx + hy * hy + hz * hz) / mu;
                    double ec = sqrt(fmax(0.0, 1.0 - p * al));
                    j->orb[o].rp = p / (1.0 + ec);
                    j->orb[o].ra = (al > 0.0 && ec < 1.0) ? p / (1.0 - ec)
                                                          : INFINITY;
                }
            }
            for (uint32_t k = 0u; k <= K && e == 0u; k++) {
                double *dst = eo + (size_t)k * 6u;
                if (k == 0u) {
                    memcpy(dst, x0, sizeof x0);
                    continue;
                }
                kep_sol ks;
                e = kepler_solve_d(x0, j->dtk * (double)k, mu, &ks);
                if (e != 0u) break;
                kep_fg c = kep_coeffs_d(&ks);
                for (int q = 0; q < 3; q++) {
                    dst[q] = c.f * x0[q] + c.g * x0[q + 3];
                    dst[q + 3] = c.fd * x0[q] + c.gd * x0[q + 3];
                }
            }
            if (e != 0u) {
                err |= e;
                j->orb[o].rp = INFINITY;
                j->orb[o].ra = -INFINITY;
                continue;
            }
            double *so = j->sph + (size_t)o * K * 4u;
            for (uint32_t k = 0u; k < K; k++) {
                const double *p0 = eo + (size_t)k * 6u, *p1 = p0 + 6u;
                double b[4][3];
                for (int q = 0; q < 3; q++) {
                    b[0][q] = p0[q];
                    b[1][q] = p0[q] + p0[q + 3] * j->dtk / 3.0;
                    b[2][q] = p1[q] - p1[q + 3] * j->dtk / 3.0;
                    b[3][q] = p1[q];
                }
                double cen[3], rad = 0.0;
                for (int q = 0; q < 3; q++) {
                    cen[q] = 0.25 * (b[0][q] + b[1][q] + b[2][q] + b[3][q]);
                }
                for (int i = 0; i < 4; i++) {
                    double dx = b[i][0] - cen[0], dy = b[i][1] - cen[1],
                           dz = b[i][2] - cen[2];
                    rad = fmax(rad, sqrt(dx * dx + dy * dy + dz * dz));
                }
                so[k * 4u + 0u] = cen[0];
                so[k * 4u + 1u] = cen[1];
                so[k * 4u + 2u] = cen[2];
                so[k * 4u + 3u] = rad;
            }
        }
    }
    err_or(&j->err, err);
}

// Closest approach of the cubic Hermite relative segment over s in [0, 1]:
// five samples, then Newton on d/ds |P(s)|^2 from the best one.
static double hermite_min_d(const double *p0, const double *v0, const double *p1,
                       const double *v1, double dtk, double *s_out,
                       double *speed_out)
{
    double A[3], B[3], C[3], D[3];
    for (int q = 0; q < 3; q++) {
        A[q] = p0[q];
        B[q] = dtk * v0[q];
        C[q] = 3.0 * (p1[q] - p0[q]) - dtk * (2.0 * v0[q] + v1[q]);
        D[q] = 2.0 * (p0[q] - p1[q]) + dtk * (v0[q] + v1[q]);
    }
    double best_s = 0.0, best_f = INFINITY;
    for (int i = 0; i <= 4; i++) {
        double s = 0.25 * (double)i, f = 0.0;
        for (int q = 0; q < 3; q++) {
            double p = A[q] + s * (B[q] + s * (C[q] + s * D[q]));
            f += p * p;
        }
        if (f < best_f) {
            best_f = f;
            best_s = s;
        }
    }
    double s = best_s;
    for (int it = 0; it < 8; it++) {
        double g = 0.0, gp = 0.0;
        for (int q = 0; q < 3; q++) {
            double p = A[q] + s * (B[q] + s * (C[q] + s * D[q]));
            double dp = B[q] + s * (2.0 * C[q] + 3.0 * s * D[q]);
            double ddp = 2.0 * C[q] + 6.0 * s * D[q];
            g += p * dp;
            gp += dp * dp + p * ddp;
        }
        if (!(gp > 0.0)) break;
        double sn = s - g / gp;
        if (sn < 0.0) sn = 0.0;
        if (sn > 1.0) sn = 1.0;
        double ds = fabs(sn - s);
        s = sn;
        if (ds < 1e-12) break;
    }
    double f = 0.0;
    for (int q = 0; q < 3; q++) {
        double p = A[q] + s * (B[q] + s * (C[q] + s * D[q]));
        f += p * p;
    }
    if (!(f <= best_f)) {
        s = best_s;
        f = best_f;
    }
    double sp = 0.0;
    for (int q = 0; q < 3; q++) {
        double dp = B[q] + s * (2.0 * C[q] + 3.0 * s * D[q]);
        sp += dp * dp;
    }
    *s_out = s;
    *speed_out = sqrt(sp) / dtk;
    return sqrt(f);
}

static void conj_screen_worker(void *ctx, uint32_t tid)
{
    (void)tid;
    conj_job *j = (conj_job *)ctx;
    const bm_astro_conjunction_desc *d = j->desc;
    const uint32_t K = d->n_intervals, cap = d->max_events, np = d->n_primary;
    const double thr = (double)d->threshold;
    uint64_t events = 0u, overflow = 0u, lo, hi;
    uint32_t err = 0u;
    double m_min = INFINITY, m_pc = 0.0;
    while (claim_next(&j->ctr, &lo, &hi)) {
        for (uint64_t p = lo; p < hi; p++) {
            uint32_t cnt = 0u;
            const conj_obj *op = &j->orb[p];
            const double *ep = j->eph + (size_t)p * (K + 1u) * 6u;
            const double *sp = j->sph + (size_t)p * K * 4u;
            const double sig_p =
                j->psig ? (double)j->psig[p] : (double)d->sigma;
            for (uint32_t c = 0u; c < d->n_catalog; c++) {
                const uint32_t o = np + c;
                const conj_obj *oc = &j->orb[o];
                if (fmax(op->rp, oc->rp) - fmin(op->ra, oc->ra) > thr) continue;
                const double *ec = j->eph + (size_t)o * (K + 1u) * 6u;
                const double *sc = j->sph + (size_t)o * K * 4u;
                double bd = INFINITY, bs = 0.0, bspd = 0.0;
                uint32_t bk = 0u;
                for (uint32_t k = 0u; k < K; k++) {
                    double dx = sp[k * 4u] - sc[k * 4u],
                           dy = sp[k * 4u + 1u] - sc[k * 4u + 1u],
                           dz = sp[k * 4u + 2u] - sc[k * 4u + 2u];
                    double lim = sp[k * 4u + 3u] + sc[k * 4u + 3u] + thr;
                    if (dx * dx + dy * dy + dz * dz > lim * lim) continue;
                    const double *a0 = ep + (size_t)k * 6u, *a1 = a0 + 6u;
                    const double *b0 = ec + (size_t)k * 6u, *b1 = b0 + 6u;
                    double p0[3], v0[3], p1[3], v1[3];
                    for (int q = 0; q < 3; q++) {
                        p0[q] = a0[q] - b0[q];
                        v0[q] = a0[q + 3] - b0[q + 3];
                        p1[q] = a1[q] - b1[q];
                        v1[q] = a1[q + 3] - b1[q + 3];
                    }
                    double s, spd;
                    double dm = hermite_min_d(p0, v0, p1, v1, j->dtk,
                                                       &s, &spd);
                    if (dm < bd) {
                        bd = dm;
                        bs = s;
                        bk = k;
                        bspd = spd;
                    }
                }
                if (!(bd < thr)) continue;
                double sig_c = j->csig ? (double)j->csig[c] : (double)d->sigma;
                if (!(isfinite(sig_p) && sig_p > 0.0 && isfinite(sig_c) &&
                      sig_c > 0.0)) {
                    err |= (isfinite(sig_p) && isfinite(sig_c))
                               ? ASTRO_ERR_RANGE
                               : ASTRO_ERR_NF;
                    continue;
                }
                double sg = sqrt(sig_p * sig_p + sig_c * sig_c);
                double pc =
                    pc_foster_d(bd, (double)d->hard_body_radius, sg);
                events++;
                m_min = fmin(m_min, bd);
                m_pc = fmax(m_pc, pc);
                if (cnt < cap) {
                    size_t slot = (size_t)p * cap + cnt;
                    j->index[slot] = c;
                    j->data[slot * 4u + 0u] =
                        (float)(((double)bk + bs) * j->dtk);
                    j->data[slot * 4u + 1u] = (float)bd;
                    j->data[slot * 4u + 2u] = (float)pc;
                    j->data[slot * 4u + 3u] = (float)bspd;
                }
                cnt++;
            }
            j->count[p] = cnt;
            if (cnt > cap) overflow++;
            for (uint32_t s = cnt; s < cap; s++) {
                size_t slot = (size_t)p * cap + s;
                j->index[slot] = 0xFFFFFFFFu;
                memset(j->data + slot * 4u, 0, 4u * sizeof(float));
            }
        }
    }
    err_or(&j->err, err);
    atomic_fetch_add_explicit(&j->events, events, memory_order_relaxed);
    atomic_fetch_add_explicit(&j->overflow, overflow, memory_order_relaxed);
    if (isfinite(m_min)) {
        stat_max_merge(&j->st_min_inv, m_min > 0.0 ? 1.0 / m_min : DBL_MAX);
    }
    stat_max_merge(&j->st_pc, m_pc);
}

bm_status bm_cpu_astro_conjunction_f32(
    const bm_astro_conjunction_desc *desc, const float *primary,
    const float *catalog, const float *primary_sigma,
    const float *catalog_sigma, uint32_t *event_count, uint32_t *event_index,
    float *event_data, const bm_astro_params *params,
    bm_astro_conjunction_info *info)
{
    bm_status st = bm_astro_conjunction_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    if (primary == NULL || catalog == NULL || event_count == NULL ||
        event_index == NULL || event_data == NULL) {
        return BM_ERR_ARG;
    }
    const size_t np = desc->n_primary, nc = desc->n_catalog;
    const size_t slots = np * desc->max_events;
    const void *outs[3] = {event_count, event_index, event_data};
    const size_t ob[3] = {np * 4u, slots * 4u, slots * 16u};
    const void *ins[4] = {primary, catalog, primary_sigma, catalog_sigma};
    const size_t ib[4] = {np * 24u, nc * 24u, np * 4u, nc * 4u};
    for (int a = 0; a < 3; a++) {
        for (int b = a + 1; b < 3; b++) {
            if (f32_overlap(outs[a], ob[a], outs[b], ob[b])) return BM_ERR_ARG;
        }
        for (int b = 0; b < 4; b++) {
            if (f32_overlap(outs[a], ob[a], ins[b], ib[b])) return BM_ERR_ARG;
        }
    }
    const uint32_t K = desc->n_intervals;
    const size_t n_obj = np + nc;
    double *eph = (double *)malloc(n_obj * (K + 1u) * 6u * sizeof(double));
    double *sph = (double *)malloc(n_obj * K * 4u * sizeof(double));
    conj_obj *orb = (conj_obj *)malloc(n_obj * sizeof(conj_obj));
    if (eph == NULL || sph == NULL || orb == NULL) {
        free(eph);
        free(sph);
        free(orb);
        return BM_ERR_MEMORY;
    }
    conj_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.prim = primary;
    job.cat = catalog;
    job.psig = primary_sigma;
    job.csig = catalog_sigma;
    job.count = event_count;
    job.index = event_index;
    job.data = event_data;
    job.eph = eph;
    job.sph = sph;
    job.orb = orb;
    job.n_obj = (uint32_t)n_obj;
    job.dtk = (double)desc->t_window / (double)K;
    const uint32_t threads = params ? params->threads : 0u;
    atomic_init(&job.ctr.next, 0u);
    job.ctr.end = n_obj;
    job.ctr.chunk = 16u;
    uint32_t parts = resolve_threads(threads, n_obj, 32u);
    if (parts <= 1u) conj_ephem_worker(&job, 0u);
    else bm_sme_pool_run(conj_ephem_worker, &job, parts);
    atomic_store(&job.ctr.next, 0u);
    job.ctr.end = np;
    job.ctr.chunk = 1u;
    parts = resolve_threads(threads, np, 1u);
    if (parts <= 1u) conj_screen_worker(&job, 0u);
    else bm_sme_pool_run(conj_screen_worker, &job, parts);
    free(eph);
    free(sph);
    free(orb);
    uint32_t e = atomic_load(&job.err);
    uint64_t ovf = atomic_load(&job.overflow);
    if (ovf > 0u) e |= ASTRO_ERR_RANGE;
    st = err_to_status(err_rank(e));
    if (info != NULL && (st == BM_OK || st == BM_ERR_RANGE)) {
        double inv = stat_load(&job.st_min_inv);
        info->events = atomic_load(&job.events);
        info->overflow = (uint32_t)ovf;
        info->pad0 = 0u;
        info->min_miss = inv > 0.0 ? (inv >= DBL_MAX ? 0.0 : 1.0 / inv)
                                   : INFINITY;
        info->max_pc = stat_load(&job.st_pc);
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Batch orbit determination (double, scaled per satellite)
// ---------------------------------------------------------------------------

typedef struct od_scale {
    double du, tu, vu;
    double om, th0;
    double sig[4];
    uint32_t types;
    uint32_t n_st;
} od_scale;

// Accumulates the normal equations J^T J, J^T r and the cost sum r^2 of one
// satellite at epoch state x (scaled by od_scale).
static uint32_t od_normal_d(const od_scale *S, const double *x,
                            const float *obs, uint32_t n_obs,
                            const float *stations, double *N, double *b,
                            double *cost)
{
    memset(N, 0, 36u * sizeof(double));
    memset(b, 0, 6u * sizeof(double));
    double cs = 0.0;
    uint32_t err = 0u;
    for (uint32_t k = 0u; k < n_obs; k++) {
        const float *ob = obs + (size_t)k * 6u;
        double t = (double)ob[0] / S->tu;
        if (!(ob[1] >= 0.0f && ob[1] < (float)S->n_st)) {
            err |= ASTRO_ERR_RANGE;
            continue;
        }
        uint32_t si = (uint32_t)ob[1];
        if ((float)si != ob[1]) {
            err |= ASTRO_ERR_RANGE;
            continue;
        }
        const float *se = stations + (size_t)si * 3u;
        if (!isfinite(se[0]) || !isfinite(se[1]) || !isfinite(se[2])) {
            return ASTRO_ERR_NF;
        }
        kep_sol ks;
        uint32_t e = kepler_solve_d(x, t, 1.0, &ks);
        if (e != 0u) {
            if ((e & ASTRO_ERR_NF) != 0u) return ASTRO_ERR_NF;
            err |= e;
            continue;
        }
        kep_fg c = kep_coeffs_d(&ks);
        kep_grad gr;
        kep_gradients_d(x, 1.0, &ks, &c, &gr);
        double r[3], v[3];
        for (int q = 0; q < 3; q++) {
            r[q] = c.f * x[q] + c.g * x[q + 3];
            v[q] = c.fd * x[q] + c.gd * x[q + 3];
        }
        double th = S->th0 + S->om * t;
        double ct = cos(th), st = sin(th);
        double ex = (double)se[0] / S->du, ey = (double)se[1] / S->du,
               ez = (double)se[2] / S->du;
        double rs[3] = {ct * ex - st * ey, st * ex + ct * ey, ez};
        double vs[3] = {-S->om * rs[1], S->om * rs[0], 0.0};
        double rsn = sqrt(rs[0] * rs[0] + rs[1] * rs[1] + rs[2] * rs[2]);
        if (!isfinite(rsn)) return ASTRO_ERR_NF;
        if (!(rsn > 0.0)) {
            err |= ASTRO_ERR_RANGE;
            continue;
        }
        double up[3] = {rs[0] / rsn, rs[1] / rsn, rs[2] / rsn};
        double hxy = sqrt(up[0] * up[0] + up[1] * up[1]);
        if (!(hxy > 0.0)) {
            err |= ASTRO_ERR_RANGE;
            continue;
        }
        double ea[3] = {-up[1] / hxy, up[0] / hxy, 0.0};
        double no[3] = {up[1] * ea[2] - up[2] * ea[1],
                        up[2] * ea[0] - up[0] * ea[2],
                        up[0] * ea[1] - up[1] * ea[0]};
        double rho[3], w[3];
        for (int q = 0; q < 3; q++) {
            rho[q] = r[q] - rs[q];
            w[q] = v[q] - vs[q];
        }
        double rn = sqrt(rho[0] * rho[0] + rho[1] * rho[1] + rho[2] * rho[2]);
        if (!isfinite(rn)) return ASTRO_ERR_NF;
        if (!(rn > 0.0)) {
            err |= ASTRO_ERR_RANGE;
            continue;
        }
        double u[3] = {rho[0] / rn, rho[1] / rn, rho[2] / rn};
        double rr = (rho[0] * w[0] + rho[1] * w[1] + rho[2] * w[2]) / rn;
        double pe = rho[0] * ea[0] + rho[1] * ea[1] + rho[2] * ea[2];
        double pn = rho[0] * no[0] + rho[1] * no[1] + rho[2] * no[2];
        double pu = rho[0] * up[0] + rho[1] * up[1] + rho[2] * up[2];
        double hz2 = pe * pe + pn * pn;
        double hz = sqrt(hz2);
        if ((S->types & BM_ASTRO_OD_ANGLES) != 0u && !(hz > 0.0)) {
            err |= ASTRO_ERR_RANGE;
            continue;
        }
        double az = atan2(pe, pn), el = atan2(pu, hz);
        double pred[4] = {rn, rr, az, el};
        double meas[4] = {(double)ob[2] / S->du, (double)ob[3] / S->vu,
                          (double)ob[4], (double)ob[5]};
        double hr[4][3], hv[4][3];
        for (int q = 0; q < 3; q++) {
            hr[0][q] = u[q];
            hv[0][q] = 0.0;
            hr[1][q] = (w[q] - rr * u[q]) / rn;
            hv[1][q] = u[q];
            hr[2][q] = hz2 > 0.0 ? (pn * ea[q] - pe * no[q]) / hz2 : 0.0;
            hv[2][q] = 0.0;
            hr[3][q] = hz > 0.0 ? (up[q] - (pu / rn) * u[q]) / hz : 0.0;
            hv[3][q] = 0.0;
        }
        for (int m = 0; m < 4; m++) {
            uint32_t bit = (m == 0) ? BM_ASTRO_OD_RANGE
                           : (m == 1) ? BM_ASTRO_OD_RANGE_RATE
                                      : BM_ASTRO_OD_ANGLES;
            if ((S->types & bit) == 0u) continue;
            double res = meas[m] - pred[m];
            if (m == 2) res -= ASTRO_TWO_PI * nearbyint(res / ASTRO_TWO_PI);
            double ws = 1.0 / S->sig[m];
            res *= ws;
            double a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0;
            for (int q = 0; q < 3; q++) {
                a1 += hr[m][q] * x[q];
                a2 += hr[m][q] * x[q + 3];
                a3 += hv[m][q] * x[q];
                a4 += hv[m][q] * x[q + 3];
            }
            double J[6];
            for (int q = 0; q < 3; q++) {
                J[q] = c.f * hr[m][q] + c.fd * hv[m][q];
                J[q + 3] = c.g * hr[m][q] + c.gd * hv[m][q];
            }
            for (int q = 0; q < 6; q++) {
                J[q] = ws * (J[q] + a1 * gr.f[q] + a2 * gr.g[q] +
                             a3 * gr.fd[q] + a4 * gr.gd[q]);
            }
            for (int p = 0; p < 6; p++) {
                b[p] += J[p] * res;
                for (int q = 0; q <= p; q++) N[p * 6 + q] += J[p] * J[q];
            }
            cs += res * res;
        }
    }
    if (err != 0u) return err_rank(err);
    for (int p = 0; p < 6; p++) {
        for (int q = p + 1; q < 6; q++) N[p * 6 + q] = N[q * 6 + p];
    }
    *cost = cs;
    return isfinite(cs) ? 0u : ASTRO_ERR_NF;
}

static int chol6_d(const double *A, double *L)
{
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i * 6 + j];
            for (int k = 0; k < j; k++) s -= L[i * 6 + k] * L[j * 6 + k];
            if (i == j) {
                if (!(s > 0.0)) return 0;
                L[i * 6 + i] = sqrt(s);
            } else {
                L[i * 6 + j] = s / L[j * 6 + j];
            }
        }
        for (int j = i + 1; j < 6; j++) L[i * 6 + j] = 0.0;
    }
    return 1;
}

static void chol6_solve_d(const double *L, const double *b, double *x)
{
    double y[6];
    for (int i = 0; i < 6; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i * 6 + k] * y[k];
        y[i] = s / L[i * 6 + i];
    }
    for (int i = 5; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < 6; k++) s -= L[k * 6 + i] * x[k];
        x[i] = s / L[i * 6 + i];
    }
}

typedef struct od_job {
    const bm_astro_od_desc *desc;
    const float *guess, *obs, *stations;
    float *x_out, *cov_out, *stats_out;
    claim_ctr ctr;
    _Atomic uint32_t err;
    _Atomic uint64_t not_conv;
    _Atomic uint64_t st[3];
} od_job;

static uint32_t od_item_d(const bm_astro_od_desc *d, const float *guess,
                          const float *obs, const float *stations, float *xo,
                          float *co, float *so, double *c0_out,
                          double *c1_out, uint32_t *it_out, int *conv_out)
{
    double x[6];
    for (int q = 0; q < 6; q++) {
        if (!isfinite(guess[q])) return ASTRO_ERR_NF;
        x[q] = (double)guess[q];
    }
    for (uint32_t k = 0u; k < d->n_obs * 6u; k++) {
        if (!isfinite(obs[k])) return ASTRO_ERR_NF;
    }
    od_scale S;
    S.du = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    if (!(S.du > 0.0)) return ASTRO_ERR_RANGE;
    S.tu = sqrt(S.du * S.du * S.du / (double)d->mu);
    S.vu = S.du / S.tu;
    S.om = (double)d->omega * S.tu;
    S.th0 = (double)d->theta0;
    S.sig[0] = (double)d->sigma_range / S.du;
    S.sig[1] = (double)d->sigma_range_rate / S.vu;
    S.sig[2] = (double)d->sigma_angle;
    S.sig[3] = (double)d->sigma_angle;
    S.types = od_types(d->flags);
    S.n_st = d->n_stations;
    for (int q = 0; q < 3; q++) {
        x[q] /= S.du;
        x[q + 3] /= S.vu;
    }
    double N[36], b[6], cost;
    uint32_t e = od_normal_d(&S, x, obs, d->n_obs, stations, N, b, &cost);
    if (e != 0u) return e;
    const double c0 = cost;
    double lam = d->lambda0 > 0.0f ? (double)d->lambda0 : 1e-3;
    const double tol = (double)d->tol;
    uint32_t it = 0u;
    int conv = 0;
    while (it < d->max_iter) {
        it++;
        double A[36], L[36], dx[6];
        memcpy(A, N, sizeof A);
        for (int q = 0; q < 6; q++) A[q * 6 + q] += lam * N[q * 6 + q];
        if (!chol6_d(A, L)) {
            lam *= 10.0;
            if (lam > 1e12) break;
            continue;
        }
        chol6_solve_d(L, b, dx);
        double xn[6], Nn[36], bn[6], cn;
        for (int q = 0; q < 6; q++) xn[q] = x[q] + dx[q];
        uint32_t en = od_normal_d(&S, xn, obs, d->n_obs, stations, Nn, bn, &cn);
        if (en == 0u && cn < cost) {
            double drop = cost - cn;
            memcpy(x, xn, sizeof x);
            memcpy(N, Nn, sizeof N);
            memcpy(b, bn, sizeof b);
            cost = cn;
            lam = fmax(lam * 0.1, 1e-12);
            if (drop <= tol * (cost + drop) || cost <= 1e-30) {
                conv = 1;
                break;
            }
        } else if (en == 0u && cn <= cost * (1.0 + 1e-12)) {
            conv = 1;
            break;
        } else {
            lam *= 10.0;
            if (lam > 1e12) break;
        }
    }
    double L[36];
    if (!chol6_d(N, L)) return ASTRO_ERR_RANGE;
    double P[36];
    for (int col = 0; col < 6; col++) {
        double ecol[6] = {0, 0, 0, 0, 0, 0}, sol[6];
        ecol[col] = 1.0;
        chol6_solve_d(L, ecol, sol);
        for (int r = 0; r < 6; r++) P[r * 6 + col] = sol[r];
    }
    const double sc[6] = {S.du, S.du, S.du, S.vu, S.vu, S.vu};
    float xf[6];
    for (int q = 0; q < 6; q++) {
        xf[q] = (float)(x[q] * sc[q]);
        if (!isfinite(xf[q])) return ASTRO_ERR_NF;
    }
    if (co != NULL) {
        for (int r = 0; r < 6; r++) {
            for (int q = 0; q < 6; q++) {
                float v = (float)(P[r * 6 + q] * sc[r] * sc[q]);
                if (!isfinite(v)) return ASTRO_ERR_NF;
                co[r * 6 + q] = v;
            }
        }
    }
    memcpy(xo, xf, sizeof xf);
    if (so != NULL) {
        so[0] = (float)c0;
        so[1] = (float)cost;
        so[2] = (float)it;
        so[3] = conv ? 1.0f : 0.0f;
    }
    *c0_out = c0;
    *c1_out = cost;
    *it_out = it;
    *conv_out = conv;
    return 0u;
}

static void od_worker(void *ctx, uint32_t tid)
{
    (void)tid;
    od_job *j = (od_job *)ctx;
    const bm_astro_od_desc *d = j->desc;
    double m_c0 = 0.0, m_c1 = 0.0, m_it = 0.0;
    uint64_t nc = 0u, lo, hi;
    uint32_t err = 0u;
    while (claim_next(&j->ctr, &lo, &hi)) {
        for (uint64_t i = lo; i < hi; i++) {
            double c0 = 0.0, c1 = 0.0;
            uint32_t it = 0u;
            int conv = 0;
            float *xo = j->x_out + i * 6u;
            float *co = j->cov_out ? j->cov_out + i * 36u : NULL;
            float *so = j->stats_out ? j->stats_out + i * 4u : NULL;
            uint32_t e = od_item_d(d, j->guess + i * 6u,
                                   j->obs + i * (size_t)d->n_obs * 6u,
                                   j->stations, xo, co, so, &c0, &c1, &it,
                                   &conv);
            if (e != 0u) {
                err |= e;
                memset(xo, 0, 6u * sizeof(float));
                if (co) memset(co, 0, 36u * sizeof(float));
                if (so) memset(so, 0, 4u * sizeof(float));
                continue;
            }
            m_c0 = fmax(m_c0, c0);
            m_c1 = fmax(m_c1, c1);
            m_it = fmax(m_it, (double)it);
            if (!conv) nc++;
        }
    }
    err_or(&j->err, err);
    atomic_fetch_add_explicit(&j->not_conv, nc, memory_order_relaxed);
    stat_max_merge(&j->st[0], m_c0);
    stat_max_merge(&j->st[1], m_c1);
    stat_max_merge(&j->st[2], m_it);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_astro_batch_od_range_f32(const bm_astro_od_desc *desc,
                                const float *x0_guess, const float *obs,
                                const float *stations, float *x0_out,
                                float *cov_out, float *stats_out,
                                uint32_t start, uint32_t end, uint32_t threads,
                                double *stats)
{
    od_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.guess = x0_guess;
    job.obs = obs;
    job.stations = stations;
    job.x_out = x0_out;
    job.cov_out = cov_out;
    job.stats_out = stats_out;
    atomic_init(&job.ctr.next, start);
    job.ctr.end = end;
    job.ctr.chunk = 2u;
    uint32_t parts = resolve_threads(threads, end - start, 2u);
    if (parts <= 1u) od_worker(&job, 0u);
    else bm_sme_pool_run(od_worker, &job, parts);
    stats[0] = stat_load(&job.st[0]);
    stats[1] = stat_load(&job.st[1]);
    stats[2] = stat_load(&job.st[2]);
    stats[3] = (double)atomic_load(&job.not_conv);
    return err_to_status(err_rank(atomic_load(&job.err)));
}

bm_status bm_cpu_astro_batch_od_f32(const bm_astro_od_desc *desc,
                                    const float *x0_guess, const float *obs,
                                    const float *stations, float *x0_out,
                                    float *cov_out, float *stats_out,
                                    const bm_astro_params *params,
                                    bm_astro_od_info *info)
{
    bm_status st = bm_astro_od_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    if (x0_guess == NULL || obs == NULL || stations == NULL || x0_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nb = desc->n_batch;
    const void *outs[3] = {x0_out, cov_out, stats_out};
    const size_t ob[3] = {nb * 24u, nb * 144u, nb * 16u};
    const void *ins[3] = {x0_guess, obs, stations};
    const size_t ib[3] = {nb * 24u, nb * (size_t)desc->n_obs * 24u,
                          (size_t)desc->n_stations * 12u};
    for (int a = 0; a < 3; a++) {
        for (int b = a + 1; b < 3; b++) {
            if (f32_overlap(outs[a], ob[a], outs[b], ob[b])) return BM_ERR_ARG;
        }
        for (int b = 0; b < 3; b++) {
            if (f32_overlap(outs[a], ob[a], ins[b], ib[b])) return BM_ERR_ARG;
        }
    }
    double s[4];
    st = bm_cpu_astro_batch_od_range_f32(desc, x0_guess, obs, stations, x0_out,
                                         cov_out, stats_out, 0u, desc->n_batch,
                                         params ? params->threads : 0u, s);
    if (st == BM_OK && info != NULL) {
        info->max_initial_cost = s[0];
        info->max_final_cost = s[1];
        info->max_iterations = (uint32_t)s[2];
        info->not_converged = (uint32_t)s[3];
        info->gpu_ns = 0.0;
    }
    return st;
}
