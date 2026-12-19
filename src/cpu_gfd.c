// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/gfd.h>

#define GFD_PI 3.14159265358979323846264338327950288
#define GFD_TWO_PI 6.28318530717958647692528676655900577
#define GFD_INV_SQRT_4PI 0.28209479177387814347403972578038629
#define GFD_SCALE_F 1.8446744073709551616e19f    // 2^64
#define GFD_INV_SCALE_F 5.4210108624275221700e-20f // 2^-64
#define GFD_SCALE_D 1.8446744073709551616e19
#define GFD_INV_SCALE_D 5.4210108624275221700e-20

static inline int is_pow2_u32(uint32_t v)
{
    return v != 0u && (v & (v - 1u)) == 0u;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptr_overlap(const void *a, size_t alen, const void *b,
                              size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a;
    const uintptr_t ub = (uintptr_t)b;
    if (ua < ub) return (ub - ua) < alen;
    return (ua - ub) < blen;
}

static inline uint32_t resolve_threads(const bm_gfd_params *params,
                                       uint32_t default_cap)
{
    if (params != NULL && params->threads > 0u) {
        return params->threads;
    }
    uint32_t nt = bm_linalg_parts_for((size_t)1u << 24);
    if (nt == 0u) nt = 1u;
    if (nt > default_cap) nt = default_cap;
    return nt;
}

// ---------------------------------------------------------------------------
// Public Validators & Pure Mathematical Helpers
// ---------------------------------------------------------------------------

uint64_t bm_gfd_sht_n_spec(uint32_t l_max)
{
    uint64_t n = (uint64_t)l_max + 1ull;
    return (n * (n + 1ull)) >> 1;
}

uint64_t bm_gfd_sht_idx(uint32_t l_max, uint32_t l, uint32_t m)
{
    if (m > l || l > l_max) return UINT64_MAX;
    uint64_t M = (uint64_t)m;
    uint64_t L1 = (uint64_t)l_max + 1ull;
    return M * L1 - ((M * (M > 0ull ? (M - 1ull) : 0ull)) >> 1) +
           (uint64_t)(l - m);
}

bm_status bm_gfd_params_check(const bm_gfd_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_GFD_MAX_THREADS) return BM_ERR_ARG;
    if (params->flags != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_gfd_sht_desc_check(const bm_gfd_sht_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch < 1u || desc->batch > BM_GFD_MAX_BATCH) return BM_ERR_ARG;
    if (desc->l_max < BM_GFD_MIN_LMAX || desc->l_max > BM_GFD_MAX_LMAX) {
        return BM_ERR_ARG;
    }
    if (desc->n_lat < desc->l_max + 1u || desc->n_lat > BM_GFD_MAX_NLAT) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->n_lon) || desc->n_lon < BM_GFD_MIN_NLON ||
        desc->n_lon > BM_GFD_MAX_NLON ||
        desc->n_lon < 2u * desc->l_max + 1u) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) return BM_ERR_ARG;
    size_t g_el = 0u, g_bytes = 0u, s_el = 0u, s_bytes = 0u;
    if (mul_sz_ovf((size_t)desc->batch, (size_t)desc->n_lat, &g_el) ||
        mul_sz_ovf(g_el, (size_t)desc->n_lon, &g_el) ||
        mul_sz_ovf(g_el, sizeof(float), &g_bytes)) {
        return BM_ERR_RANGE;
    }
    uint64_t nspec = bm_gfd_sht_n_spec(desc->l_max);
    if (mul_sz_ovf((size_t)desc->batch, (size_t)nspec, &s_el) ||
        mul_sz_ovf(s_el, 2u * sizeof(float), &s_bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gfd_swe_desc_check(const bm_gfd_swe_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->l_max < BM_GFD_MIN_LMAX || desc->l_max > BM_GFD_MAX_LMAX) {
        return BM_ERR_ARG;
    }
    if (desc->n_lat < desc->l_max + 1u || desc->n_lat > BM_GFD_MAX_NLAT) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->n_lon) || desc->n_lon < BM_GFD_MIN_NLON ||
        desc->n_lon > BM_GFD_MAX_NLON ||
        desc->n_lon < 2u * desc->l_max + 1u) {
        return BM_ERR_ARG;
    }
    if (desc->n_steps < 1u || desc->n_steps > BM_GFD_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if (desc->scheme != BM_GFD_SWE_RK4 &&
        desc->scheme != BM_GFD_SWE_SEMI_IMPLICIT) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->dt) || desc->dt <= 0.0f) return BM_ERR_ARG;
    if (!isfinite(desc->radius) || desc->radius <= 0.0f) return BM_ERR_ARG;
    if (!isfinite(desc->omega)) return BM_ERR_ARG;
    if (!isfinite(desc->phi_bar) || desc->phi_bar <= 0.0f) return BM_ERR_ARG;
    if (!isfinite(desc->hyperdiff_nu) || desc->hyperdiff_nu < 0.0f) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_gfd_semilag_desc_check(const bm_gfd_semilag_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->nz < BM_GFD_MIN_DIM3D || desc->nz > BM_GFD_MAX_DIM3D ||
        desc->ny < BM_GFD_MIN_DIM3D || desc->ny > BM_GFD_MAX_DIM3D ||
        desc->nx < BM_GFD_MIN_DIM3D || desc->nx > BM_GFD_MAX_DIM3D) {
        return BM_ERR_ARG;
    }
    uint64_t cells =
        (uint64_t)desc->nz * (uint64_t)desc->ny * (uint64_t)desc->nx;
    if (cells > (uint64_t)BM_GFD_MAX_CELLS) return BM_ERR_RANGE;
    if (desc->n_steps < 1u || desc->n_steps > BM_GFD_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->dt) || desc->dt <= 0.0f || !isfinite(desc->dx) ||
        desc->dx <= 0.0f || !isfinite(desc->dy) || desc->dy <= 0.0f ||
        !isfinite(desc->dz) || desc->dz <= 0.0f) {
        return BM_ERR_ARG;
    }
    if ((desc->bc_x != BM_GFD_BC_PERIODIC && desc->bc_x != BM_GFD_BC_CLAMP) ||
        (desc->bc_y != BM_GFD_BC_PERIODIC && desc->bc_y != BM_GFD_BC_CLAMP) ||
        (desc->bc_z != BM_GFD_BC_PERIODIC && desc->bc_z != BM_GFD_BC_CLAMP)) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_GFD_FLAG_QUASIMONOTONE) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_gfd_baroclinic_desc_check(const bm_gfd_baroclinic_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->nz < BM_GFD_MIN_BARO_NZ || desc->nz > BM_GFD_MAX_BARO_NZ ||
        desc->ny < BM_GFD_MIN_DIM3D || desc->ny > BM_GFD_MAX_DIM3D ||
        desc->nx < BM_GFD_MIN_DIM3D || desc->nx > BM_GFD_MAX_DIM3D) {
        return BM_ERR_ARG;
    }
    uint64_t cells =
        (uint64_t)desc->nz * (uint64_t)desc->ny * (uint64_t)desc->nx;
    if (cells > (uint64_t)BM_GFD_MAX_CELLS) return BM_ERR_RANGE;
    if (desc->n_steps < 1u || desc->n_steps > BM_GFD_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->dt) || desc->dt <= 0.0f || !isfinite(desc->dx) ||
        desc->dx <= 0.0f || !isfinite(desc->dy) || desc->dy <= 0.0f ||
        !isfinite(desc->dz) || desc->dz <= 0.0f || !isfinite(desc->gravity) ||
        desc->gravity <= 0.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->f0) || !isfinite(desc->beta) ||
        !isfinite(desc->alpha_t) || desc->alpha_t < 0.0f ||
        !isfinite(desc->nu_h) || desc->nu_h < 0.0f || !isfinite(desc->nu_v) ||
        desc->nu_v < 0.0f || !isfinite(desc->kappa_v) ||
        desc->kappa_v < 0.0f) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_GFD_FLAG_BARO_LINEAR) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_gfd_letkf_desc_check(const bm_gfd_letkf_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->n_grid < 1u || desc->n_grid > BM_GFD_MAX_LETKF_GRID) {
        return BM_ERR_ARG;
    }
    if (desc->n_state < 1u || desc->n_state > BM_GFD_MAX_LETKF_STATE) {
        return BM_ERR_ARG;
    }
    if (desc->k_ens < BM_GFD_MIN_LETKF_K || desc->k_ens > BM_GFD_MAX_LETKF_K) {
        return BM_ERR_ARG;
    }
    if (desc->n_obs < 1u || desc->n_obs > BM_GFD_MAX_LETKF_OBS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->inflation) || desc->inflation < 1.0f) return BM_ERR_ARG;
    if (!isfinite(desc->loc_radius) || desc->loc_radius < 0.0f) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) return BM_ERR_ARG;
    size_t yb_el = 0u, yb_bytes = 0u, xb_el = 0u, xb_bytes = 0u;
    if (mul_sz_ovf((size_t)desc->n_grid, (size_t)desc->n_obs, &yb_el) ||
        mul_sz_ovf(yb_el, (size_t)desc->k_ens, &yb_el) ||
        mul_sz_ovf(yb_el, sizeof(float), &yb_bytes) ||
        mul_sz_ovf((size_t)desc->n_grid, (size_t)desc->n_state, &xb_el) ||
        mul_sz_ovf(xb_el, (size_t)desc->k_ens, &xb_el) ||
        mul_sz_ovf(xb_el, sizeof(float), &xb_bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

double bm_gfd_gaspari_cohn_f64(double r)
{
    if (!isfinite(r)) return NAN;
    double a = fabs(r);
    if (a >= 2.0) return 0.0;
    if (a <= 1.0) {
        double a2 = a * a;
        double a3 = a2 * a;
        double a4 = a2 * a2;
        double a5 = a4 * a;
        double v = 1.0 - (5.0 / 3.0) * a2 + (5.0 / 8.0) * a3 + 0.5 * a4 -
                   0.25 * a5;
        return v > 0.0 ? v : 0.0;
    }
    double a2 = a * a;
    double a3 = a2 * a;
    double a4 = a2 * a2;
    double a5 = a4 * a;
    double v = 4.0 - 5.0 * a + (5.0 / 3.0) * a2 + (5.0 / 8.0) * a3 - 0.5 * a4 +
               (1.0 / 12.0) * a5 - (2.0 / 3.0) / a;
    return v > 0.0 ? v : 0.0;
}

float bm_gfd_gaspari_cohn_f32(float r)
{
    if (!isfinite(r)) return NAN;
    float a = fabsf(r);
    if (a >= 2.0f) return 0.0f;
    if (a <= 1.0f) {
        float a2 = a * a;
        float a3 = a2 * a;
        float a4 = a2 * a2;
        float a5 = a4 * a;
        float v = 1.0f - (5.0f / 3.0f) * a2 + 0.625f * a3 + 0.5f * a4 -
                  0.25f * a5;
        return v > 0.0f ? v : 0.0f;
    }
    float a2 = a * a;
    float a3 = a2 * a;
    float a4 = a2 * a2;
    float a5 = a4 * a;
    float v = 4.0f - 5.0f * a + (5.0f / 3.0f) * a2 + 0.625f * a3 - 0.5f * a4 +
              (1.0f / 12.0f) * a5 - (2.0f / 3.0f) / a;
    return v > 0.0f ? v : 0.0f;
}

// ---------------------------------------------------------------------------
// Exact Gauss-Legendre Quadrature (Full IEEE-754 double Precision) + Cache
// ---------------------------------------------------------------------------

static void compute_gauss_legendre_raw(uint32_t n, double *mu, double *w)
{
    const uint32_t nh = n / 2u;
    const double nd = (double)n;
    for (uint32_t i = 0u; i < nh; i++) {
        // Tricomi asymptotic guess for i-th largest positive root of P_n(x).
        double th = GFD_PI * ((double)i + 0.75) / (nd + 0.5);
        double x = cos(th);
        double x_adj =
            (1.0 - (nd - 1.0) / (8.0 * nd * nd * nd) -
             (1.0 / (384.0 * nd * nd * nd * nd)) *
                 (39.0 - 28.0 / (sin(th) * sin(th)))) *
            x;
        if (isfinite(x_adj) && fabs(x_adj) < 1.0) x = x_adj;

        double dp = 1.0;
        for (int it = 0; it < 20; it++) {
            double p0 = 1.0;
            double p1 = x;
            for (uint32_t k = 2u; k <= n; k++) {
                double kd = (double)k;
                double p2 = ((2.0 * kd - 1.0) * x * p1 - (kd - 1.0) * p0) / kd;
                p0 = p1;
                p1 = p2;
            }
            dp = nd * (x * p1 - p0) / (x * x - 1.0);
            double dx = p1 / dp;
            x -= dx;
            if (fabs(dx) <= 1e-16 * (1.0 + fabs(x))) break;
        }
        // Final derivative evaluation at converged root.
        double p0 = 1.0, p1 = x;
        for (uint32_t k = 2u; k <= n; k++) {
            double kd = (double)k;
            double p2 = ((2.0 * kd - 1.0) * x * p1 - (kd - 1.0) * p0) / kd;
            p0 = p1;
            p1 = p2;
        }
        dp = nd * (x * p1 - p0) / (x * x - 1.0);
        double wt = 2.0 / ((1.0 - x * x) * dp * dp);
        mu[i] = x;
        w[i] = wt;
        mu[n - 1u - i] = -x;
        w[n - 1u - i] = wt;
    }
    if ((n & 1u) != 0u) {
        double p0 = 1.0, p1 = 0.0;
        for (uint32_t k = 2u; k <= n; k++) {
            double kd = (double)k;
            double p2 = (-(kd - 1.0) * p0) / kd;
            p0 = p1;
            p1 = p2;
        }
        double dp = nd * p0;
        mu[nh] = 0.0;
        w[nh] = 2.0 / (dp * dp);
    }
}

typedef struct gfd_gl_entry {
    uint32_t n_lat;
    double mu[BM_GFD_MAX_NLAT];
    double w[BM_GFD_MAX_NLAT];
    double sin_t[BM_GFD_MAX_NLAT];
    double log2_sin[BM_GFD_MAX_NLAT];
    float mu_f[BM_GFD_MAX_NLAT];
    float w_f[BM_GFD_MAX_NLAT];
    float inv_sin2_f[BM_GFD_MAX_NLAT];
} gfd_gl_entry;

#define GFD_GL_CACHE_CAP 32u
static pthread_mutex_t g_gl_lock = PTHREAD_MUTEX_INITIALIZER;
static gfd_gl_entry *g_gl_cache[GFD_GL_CACHE_CAP];
static uint32_t g_gl_count = 0u;

static const gfd_gl_entry *get_gl_entry(uint32_t n_lat)
{
    pthread_mutex_lock(&g_gl_lock);
    for (uint32_t i = 0u; i < g_gl_count; i++) {
        if (g_gl_cache[i]->n_lat == n_lat) {
            const gfd_gl_entry *e = g_gl_cache[i];
            pthread_mutex_unlock(&g_gl_lock);
            return e;
        }
    }
    pthread_mutex_unlock(&g_gl_lock);

    gfd_gl_entry *ne = (gfd_gl_entry *)calloc(1u, sizeof *ne);
    if (ne == NULL) return NULL;
    ne->n_lat = n_lat;
    compute_gauss_legendre_raw(n_lat, ne->mu, ne->w);
    for (uint32_t j = 0u; j < n_lat; j++) {
        double s2 = 1.0 - ne->mu[j] * ne->mu[j];
        if (s2 < 1e-300) s2 = 1e-300;
        ne->sin_t[j] = sqrt(s2);
        ne->log2_sin[j] = log2(ne->sin_t[j]);
        ne->mu_f[j] = (float)ne->mu[j];
        ne->w_f[j] = (float)ne->w[j];
        ne->inv_sin2_f[j] = (float)(1.0 / s2);
    }

    pthread_mutex_lock(&g_gl_lock);
    for (uint32_t i = 0u; i < g_gl_count; i++) {
        if (g_gl_cache[i]->n_lat == n_lat) {
            const gfd_gl_entry *e = g_gl_cache[i];
            pthread_mutex_unlock(&g_gl_lock);
            free(ne);
            return e;
        }
    }
    if (g_gl_count < GFD_GL_CACHE_CAP) {
        g_gl_cache[g_gl_count++] = ne;
        pthread_mutex_unlock(&g_gl_lock);
        return ne;
    }
    pthread_mutex_unlock(&g_gl_lock);
    // Rare cache overflow (>32 distinct n_lat in one process): should not happen
    // in practice, return NULL so caller falls back to local computation.
    free(ne);
    return NULL;
}

// Precomputed log2(c_m) for sectorial seed P_m^m(mu) = c_m * sin^m(theta),
// c_0 = 1/sqrt(4*pi), c_m = c_{m-1} * sqrt((2m + 1) / (2m)).
static pthread_once_t g_log2_cm_once = PTHREAD_ONCE_INIT;
static double g_log2_cm[BM_GFD_MAX_LMAX + 2u];

static void init_log2_cm(void)
{
    g_log2_cm[0] = log2(GFD_INV_SQRT_4PI);
    for (uint32_t m = 1u; m <= BM_GFD_MAX_LMAX + 1u; m++) {
        double md = (double)m;
        g_log2_cm[m] = g_log2_cm[m - 1u] + 0.5 * log2((2.0 * md + 1.0) / (2.0 * md));
    }
}

static inline const double *get_log2_cm(void)
{
    pthread_once(&g_log2_cm_once, init_log2_cm);
    return g_log2_cm;
}

bm_status bm_gfd_gauss_legendre_f64(uint32_t n_lat, double *mu_out,
                                    double *weights_out)
{
    if (n_lat < 1u || n_lat > BM_GFD_MAX_NLAT || mu_out == NULL ||
        weights_out == NULL) {
        return BM_ERR_ARG;
    }
    if (ptr_overlap(mu_out, (size_t)n_lat * sizeof(double), weights_out,
                    (size_t)n_lat * sizeof(double))) {
        return BM_ERR_ARG;
    }
    const gfd_gl_entry *e = get_gl_entry(n_lat);
    if (e != NULL) {
        memcpy(mu_out, e->mu, (size_t)n_lat * sizeof(double));
        memcpy(weights_out, e->w, (size_t)n_lat * sizeof(double));
    } else {
        compute_gauss_legendre_raw(n_lat, mu_out, weights_out);
    }
    return BM_OK;
}

bm_status bm_gfd_gauss_legendre_f32(uint32_t n_lat, float *mu_out,
                                    float *weights_out)
{
    if (n_lat < 1u || n_lat > BM_GFD_MAX_NLAT || mu_out == NULL ||
        weights_out == NULL) {
        return BM_ERR_ARG;
    }
    if (ptr_overlap(mu_out, (size_t)n_lat * sizeof(float), weights_out,
                    (size_t)n_lat * sizeof(float))) {
        return BM_ERR_ARG;
    }
    const gfd_gl_entry *e = get_gl_entry(n_lat);
    if (e != NULL) {
        memcpy(mu_out, e->mu_f, (size_t)n_lat * sizeof(float));
        memcpy(weights_out, e->w_f, (size_t)n_lat * sizeof(float));
    } else {
        double mu_tmp[BM_GFD_MAX_NLAT];
        double w_tmp[BM_GFD_MAX_NLAT];
        compute_gauss_legendre_raw(n_lat, mu_tmp, w_tmp);
        for (uint32_t j = 0u; j < n_lat; j++) {
            mu_out[j] = (float)mu_tmp[j];
            weights_out[j] = (float)w_tmp[j];
        }
    }
    return BM_OK;
}

// Hidden helper for src/gpu_gfd.m: populates exact Gauss-Legendre double-float
// tables and log2_cm double-float table so GPU & CPU share identical quadrature.
__attribute__((visibility("hidden"))) bm_status
bm_gfd_build_sht_gpu_tables(uint32_t n_lat, uint32_t l_max, float *mu_out,
                            float *mu_df_out, float *w_out,
                            float *inv_sin2_out, float *log2_sin_df_out,
                            float *log2_cm_df_out)
{
    if (n_lat < 1u || n_lat > BM_GFD_MAX_NLAT || l_max > BM_GFD_MAX_LMAX) {
        return BM_ERR_ARG;
    }
    const gfd_gl_entry *e = get_gl_entry(n_lat);
    double mu_loc[BM_GFD_MAX_NLAT];
    double w_loc[BM_GFD_MAX_NLAT];
    const double *mu_p = e != NULL ? e->mu : mu_loc;
    const double *w_p = e != NULL ? e->w : w_loc;
    if (e == NULL) compute_gauss_legendre_raw(n_lat, mu_loc, w_loc);

    for (uint32_t j = 0u; j < n_lat; j++) {
        double mj = mu_p[j];
        float mhi = (float)mj;
        float mlo = (float)(mj - (double)mhi);
        double s2 = 1.0 - mj * mj;
        if (s2 < 1e-300) s2 = 1e-300;
        double ls = log2(sqrt(s2));
        float hi = (float)ls;
        float lo = (float)(ls - (double)hi);
        mu_out[j] = mhi;
        mu_df_out[2u * j + 0u] = mhi;
        mu_df_out[2u * j + 1u] = mlo;
        w_out[j] = (float)w_p[j];
        inv_sin2_out[j] = (float)(1.0 / s2);
        log2_sin_df_out[2u * j + 0u] = hi;
        log2_sin_df_out[2u * j + 1u] = lo;
    }
    const double *lcm = get_log2_cm();
    for (uint32_t m = 0u; m <= l_max + 1u; m++) {
        float hi = (float)lcm[m];
        float lo = (float)(lcm[m] - (double)hi);
        log2_cm_df_out[2u * m + 0u] = hi;
        log2_cm_df_out[2u * m + 1u] = lo;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Baremetal Normal-Mode NEON Stockham Radix-4 / Radix-2 1D C2C FFT (16..4096)
// ---------------------------------------------------------------------------

typedef struct gfd_fft_tw {
    uint32_t n;
    float *wr;
    float *wi;
} gfd_fft_tw;

static pthread_mutex_t g_tw_lock = PTHREAD_MUTEX_INITIALIZER;
static gfd_fft_tw g_tw_cache[13]; // p = 4..12 (n = 16..4096)

static const gfd_fft_tw *get_fft_tw(uint32_t n)
{
    uint32_t p = (uint32_t)__builtin_ctz(n);
    if (p < 4u || p > 12u) return NULL;
    pthread_mutex_lock(&g_tw_lock);
    if (g_tw_cache[p].n == n) {
        const gfd_fft_tw *t = &g_tw_cache[p];
        pthread_mutex_unlock(&g_tw_lock);
        return t;
    }
    float *wr = (float *)malloc((size_t)n * sizeof(float));
    float *wi = (float *)malloc((size_t)n * sizeof(float));
    if (wr == NULL || wi == NULL) {
        free(wr);
        free(wi);
        pthread_mutex_unlock(&g_tw_lock);
        return NULL;
    }
    // Precompute W_N^k = cos(-2*pi*k/N) + i sin(-2*pi*k/N) for k = 0..n-1
    for (uint32_t k = 0u; k < n; k++) {
        double ang = -GFD_TWO_PI * (double)k / (double)n;
        wr[k] = (float)cos(ang);
        wi[k] = (float)sin(ang);
    }
    g_tw_cache[p].n = n;
    g_tw_cache[p].wr = wr;
    g_tw_cache[p].wi = wi;
    const gfd_fft_tw *t = &g_tw_cache[p];
    pthread_mutex_unlock(&g_tw_lock);
    return t;
}

// 4-wide NEON Stockham C2C FFT: transforms 4 independent complex vectors
// packed in SoA [n][4] layout (ar[k*4 + v], ai[k*4 + v] for v=0..3).
// dir = +1 for forward (exp(-i 2pi k m / N)), dir = -1 for inverse (exp(+i...)).
static void fft_c2c_4x_neon(uint32_t n, int dir, const gfd_fft_tw *tw,
                            float *ar, float *ai, float *br, float *bi)
{
    const float *twr = tw->wr;
    const float *twi = tw->wi;
    const float32x4_t sign_v = vdupq_n_f32((float)dir);

    float *sr = ar, *si = ai, *dr = br, *di = bi;
    uint32_t m = 1u;
    uint32_t q = n;

    while (q >= 4u) {
        const uint32_t q4 = q >> 2;
        const uint32_t step = n / q; // = m, wait: twiddle stride = q4
        (void)step;
        for (uint32_t j = 0u; j < q4; j++) {
            const uint32_t s_base = j * m;
            const uint32_t d_base = j * (m << 2);
            for (uint32_t k = 0u; k < m; k++) {
                const uint32_t i0 = (s_base + k) << 2;
                const uint32_t i1 = (s_base + q4 * m + k) << 2;
                const uint32_t i2 = (s_base + 2u * q4 * m + k) << 2;
                const uint32_t i3 = (s_base + 3u * q4 * m + k) << 2;

                float32x4_t x0r = vld1q_f32(sr + i0);
                float32x4_t x0i = vld1q_f32(si + i0);
                float32x4_t x1r = vld1q_f32(sr + i1);
                float32x4_t x1i = vld1q_f32(si + i1);
                float32x4_t x2r = vld1q_f32(sr + i2);
                float32x4_t x2i = vld1q_f32(si + i2);
                float32x4_t x3r = vld1q_f32(sr + i3);
                float32x4_t x3i = vld1q_f32(si + i3);

                if (k != 0u) {
                    const uint32_t idx1 = (k * q4) & (n - 1u);
                    const uint32_t idx2 = (idx1 << 1) & (n - 1u);
                    const uint32_t idx3 = (idx1 + idx2) & (n - 1u);

                    float32x4_t w1r = vdupq_n_f32(twr[idx1]);
                    float32x4_t w1i = vmulq_f32(vdupq_n_f32(twi[idx1]), sign_v);
                    float32x4_t t1r = vfmsq_f32(vmulq_f32(x1r, w1r), x1i, w1i);
                    float32x4_t t1i = vfmaq_f32(vmulq_f32(x1r, w1i), x1i, w1r);
                    x1r = t1r;
                    x1i = t1i;

                    float32x4_t w2r = vdupq_n_f32(twr[idx2]);
                    float32x4_t w2i = vmulq_f32(vdupq_n_f32(twi[idx2]), sign_v);
                    float32x4_t t2r = vfmsq_f32(vmulq_f32(x2r, w2r), x2i, w2i);
                    float32x4_t t2i = vfmaq_f32(vmulq_f32(x2r, w2i), x2i, w2r);
                    x2r = t2r;
                    x2i = t2i;

                    float32x4_t w3r = vdupq_n_f32(twr[idx3]);
                    float32x4_t w3i = vmulq_f32(vdupq_n_f32(twi[idx3]), sign_v);
                    float32x4_t t3r = vfmsq_f32(vmulq_f32(x3r, w3r), x3i, w3i);
                    float32x4_t t3i = vfmaq_f32(vmulq_f32(x3r, w3i), x3i, w3r);
                    x3r = t3r;
                    x3i = t3i;
                }

                float32x4_t a0r = vaddq_f32(x0r, x2r);
                float32x4_t a0i = vaddq_f32(x0i, x2i);
                float32x4_t a1r = vsubq_f32(x0r, x2r);
                float32x4_t a1i = vsubq_f32(x0i, x2i);
                float32x4_t a2r = vaddq_f32(x1r, x3r);
                float32x4_t a2i = vaddq_f32(x1i, x3i);
                float32x4_t a3r = vsubq_f32(x1r, x3r);
                float32x4_t a3i = vsubq_f32(x1i, x3i);

                // Multiply a3 by (-i * dir): (-i*dir)*(r + i*im) = dir*im - i*dir*r
                float32x4_t b3r = vmulq_f32(a3i, sign_v);
                float32x4_t b3i = vnegq_f32(vmulq_f32(a3r, sign_v));

                const uint32_t o0 = (d_base + k) << 2;
                const uint32_t o1 = (d_base + m + k) << 2;
                const uint32_t o2 = (d_base + 2u * m + k) << 2;
                const uint32_t o3 = (d_base + 3u * m + k) << 2;

                vst1q_f32(dr + o0, vaddq_f32(a0r, a2r));
                vst1q_f32(di + o0, vaddq_f32(a0i, a2i));
                vst1q_f32(dr + o1, vaddq_f32(a1r, b3r));
                vst1q_f32(di + o1, vaddq_f32(a1i, b3i));
                vst1q_f32(dr + o2, vsubq_f32(a0r, a2r));
                vst1q_f32(di + o2, vsubq_f32(a0i, a2i));
                vst1q_f32(dr + o3, vsubq_f32(a1r, b3r));
                vst1q_f32(di + o3, vsubq_f32(a1i, b3i));
            }
        }
        float *tr = sr;
        sr = dr;
        dr = tr;
        float *ti = si;
        si = di;
        di = ti;
        m <<= 2;
        q = q4;
    }

    if (q == 2u) {
        for (uint32_t k = 0u; k < m; k++) {
            const uint32_t i0 = k << 2;
            const uint32_t i1 = (m + k) << 2;
            float32x4_t x0r = vld1q_f32(sr + i0);
            float32x4_t x0i = vld1q_f32(si + i0);
            float32x4_t x1r = vld1q_f32(sr + i1);
            float32x4_t x1i = vld1q_f32(si + i1);
            if (k != 0u) {
                float32x4_t wr = vdupq_n_f32(twr[k]);
                float32x4_t wi = vmulq_f32(vdupq_n_f32(twi[k]), sign_v);
                float32x4_t tr = vfmsq_f32(vmulq_f32(x1r, wr), x1i, wi);
                float32x4_t ti = vfmaq_f32(vmulq_f32(x1r, wi), x1i, wr);
                x1r = tr;
                x1i = ti;
            }
            vst1q_f32(dr + i0, vaddq_f32(x0r, x1r));
            vst1q_f32(di + i0, vaddq_f32(x0i, x1i));
            vst1q_f32(dr + i1, vsubq_f32(x0r, x1r));
            vst1q_f32(di + i1, vsubq_f32(x0i, x1i));
        }
        float *tr = sr;
        sr = dr;
        dr = tr;
        float *ti = si;
        si = di;
        di = ti;
    }

    if (sr != ar) {
        memcpy(ar, sr, (size_t)n * 4u * sizeof(float));
        memcpy(ai, si, (size_t)n * 4u * sizeof(float));
    }
}

// ---------------------------------------------------------------------------
// Exponent-Rescaled Normalized Associated-Legendre Recurrence (Zero Underflow)
// ---------------------------------------------------------------------------

// Computes exact normalized P_m^m(mu_j) in exponent-rescaled double form:
// value = mant * 2^(64 * exp), with mant in [2^-32, 2^32).
static inline void legendre_seed_pmm_d(uint32_t m, double log2_sin_j,
                                       const double *log2_cm, double *mant_out,
                                       int32_t *exp_out)
{
    double lg = log2_cm[m] + (double)m * log2_sin_j;
    int32_t e = (int32_t)floor((lg + 32.0) * (1.0 / 64.0));
    double frac = lg - 64.0 * (double)e;
    *mant_out = exp2(frac);
    *exp_out = e;
}

static inline float legendre_unscale_d(double v, int32_t e)
{
    if (e == 0) return (float)v;
    if (e == -1) return (float)(v * GFD_INV_SCALE_D);
    if (e == 1) return (float)(v * GFD_SCALE_D);
    return 0.0f;
}

// Precomputes exact double recurrence coefficients a_l^m, b_l^m, and eps_l^m
// for a given m and l = m..l_max+1.
static void build_m_recurrence_d(uint32_t m, uint32_t l_max, double *a_lm,
                                 double *b_lm, double *eps_lm)
{
    double md = (double)m;
    double m2 = md * md;
    for (uint32_t l = m; l <= l_max + 1u; l++) {
        double ld = (double)l;
        double l2 = ld * ld;
        uint32_t k = l - m;
        if (l == m) {
            eps_lm[k] = 0.0;
            a_lm[k] = 0.0;
            b_lm[k] = 0.0;
        } else {
            double num = l2 - m2;
            double den = 4.0 * l2 - 1.0;
            eps_lm[k] = sqrt(num / den);
            a_lm[k] = sqrt(den / num);
            if (l >= m + 2u) {
                double lm1 = ld - 1.0;
                double b2 = ((2.0 * ld + 1.0) * (lm1 * lm1 - m2)) /
                            ((2.0 * ld - 3.0) * num);
                b_lm[k] = sqrt(b2);
            } else {
                b_lm[k] = 0.0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pillar 1: Normalized Associated-Legendre Spherical-Harmonic Transforms
// ---------------------------------------------------------------------------

typedef struct sht_fwd_ctx {
    const bm_gfd_sht_desc *desc;
    const gfd_gl_entry *gl;
    const gfd_fft_tw *tw;
    const double *log2_cm;
    const float *grid_in;
    float *alm_out;
    // Transposed weighted equatorial-parity Fourier scratch:
    // fe[((m * cols) + col) * n_half + j], contiguous along latitude j for
    // full 4-wide NEON even when b_cnt == 1!
    float *fe;
    float *fo;
    uint32_t b_start;
    uint32_t b_cnt;
    uint32_t n_half;
    int has_eq;
    _Atomic int nonfinite;
    double *energy_parts;
    double *maxabs_parts;
} sht_fwd_ctx;

// Stage 1: Fused North/South equatorial parity split + packed C2C longitude FFT
// + weighted transpose into [m, 2*b_cnt, n_half].
static void sht_fwd_fft_part(void *vctx, uint32_t c, uint32_t chunks)
{
    sht_fwd_ctx *ctx = (sht_fwd_ctx *)vctx;
    const bm_gfd_sht_desc *d = ctx->desc;
    const uint32_t n_lat = d->n_lat;
    const uint32_t n_lon = d->n_lon;
    const uint32_t l_max = d->l_max;
    const uint32_t n_half = ctx->n_half;
    const uint32_t b_cnt = ctx->b_cnt;
    const uint32_t cols = b_cnt * 2u;
    const uint32_t total_jobs = b_cnt * n_half;
    const uint32_t j0 = (uint32_t)(((uint64_t)total_jobs * c) / chunks);
    const uint32_t j1 = (uint32_t)(((uint64_t)total_jobs * (c + 1u)) / chunks);
    if (j0 >= j1) return;

    const float scale_lon = (float)(GFD_TWO_PI / (double)n_lon);
    const float *w_f = ctx->gl->w_f;

    float *buf = (float *)malloc((size_t)n_lon * 16u * sizeof(float));
    if (buf == NULL) {
        atomic_store_explicit(&ctx->nonfinite, 2, memory_order_relaxed);
        return;
    }
    float *ar = buf;
    float *ai = ar + (size_t)n_lon * 4u;
    float *br = ai + (size_t)n_lon * 4u;
    float *bi = br + (size_t)n_lon * 4u;

    int bad_nf = 0;
    uint32_t job = j0;
    while (job < j1) {
        uint32_t take = j1 - job;
        if (take > 4u) take = 4u;
        uint32_t b_arr[4], lat_arr[4];
        for (uint32_t v = 0u; v < take; v++) {
            uint32_t id = job + v;
            b_arr[v] = id / n_half;
            lat_arr[v] = id % n_half;
        }
        for (uint32_t v = 0u; v < take; v++) {
            uint32_t b_abs = ctx->b_start + b_arr[v];
            uint32_t lat = lat_arr[v];
            const float *north =
                ctx->grid_in +
                ((size_t)b_abs * n_lat + (size_t)lat) * (size_t)n_lon;
            const int is_eq = (ctx->has_eq && lat == n_half - 1u);
            const float *south =
                is_eq ? NULL
                      : (ctx->grid_in +
                         ((size_t)b_abs * n_lat + (size_t)(n_lat - 1u - lat)) *
                             (size_t)n_lon);
            const float wt = w_f[lat] * scale_lon;
            for (uint32_t k = 0u; k < n_lon; k++) {
                float fn = north[k];
                float fs = is_eq ? 0.0f : south[k];
                if (!isfinite(fn) || !isfinite(fs)) bad_nf = 1;
                ar[(size_t)k * 4u + v] = wt * (fn + fs);
                ai[(size_t)k * 4u + v] = is_eq ? 0.0f : (wt * (fn - fs));
            }
        }
        for (uint32_t v = take; v < 4u; v++) {
            for (uint32_t k = 0u; k < n_lon; k++) {
                ar[(size_t)k * 4u + v] = 0.0f;
                ai[(size_t)k * 4u + v] = 0.0f;
            }
        }

        if (!bad_nf) {
            fft_c2c_4x_neon(n_lon, +1, ctx->tw, ar, ai, br, bi);
            const size_t stride_m = (size_t)cols * (size_t)n_half;
            for (uint32_t v = 0u; v < take; v++) {
                uint32_t bv = b_arr[v];
                uint32_t lat = lat_arr[v];
                const size_t c_re = (size_t)(2u * bv + 0u) * n_half + lat;
                const size_t c_im = (size_t)(2u * bv + 1u) * n_half + lat;
                // m = 0: Z[0] = X[0] + i * Y[0], both purely real.
                ctx->fe[c_re] = ar[v];
                ctx->fe[c_im] = 0.0f;
                ctx->fo[c_re] = ai[v];
                ctx->fo[c_im] = 0.0f;
                // m = 1..l_max: unpack Z[m] and Z[n_lon - m]
                for (uint32_t m = 1u; m <= l_max; m++) {
                    const size_t p = (size_t)m * 4u + v;
                    const size_t q = (size_t)(n_lon - m) * 4u + v;
                    float zmr = ar[p], zmi = ai[p];
                    float zqr = ar[q], zqi = ai[q];
                    float xr = 0.5f * (zmr + zqr);
                    float xi = 0.5f * (zmi - zqi);
                    float yr = 0.5f * (zmi + zqi);
                    float yi = 0.5f * (zqr - zmr);
                    size_t base = (size_t)m * stride_m;
                    ctx->fe[base + c_re] = xr;
                    ctx->fe[base + c_im] = xi;
                    ctx->fo[base + c_re] = yr;
                    ctx->fo[base + c_im] = yi;
                }
            }
        }
        job += take;
    }
    free(buf);
    if (bad_nf) atomic_store_explicit(&ctx->nonfinite, 1, memory_order_relaxed);
}

// Stage 2: Forward Legendre transform across orders m with exact 53-bit double
// recurrence (2-wide float64x2_t NEON) and 4x2 register-blocked 4-wide NEON
// contractions along latitude j (full NEON even for b_cnt == 1!).
static void sht_fwd_leg_part(void *vctx, uint32_t c, uint32_t chunks)
{
    sht_fwd_ctx *ctx = (sht_fwd_ctx *)vctx;
    if (atomic_load_explicit(&ctx->nonfinite, memory_order_relaxed) != 0) {
        return;
    }
    const bm_gfd_sht_desc *d = ctx->desc;
    const uint32_t l_max = d->l_max;
    const uint32_t n_half = ctx->n_half;
    const uint32_t b_cnt = ctx->b_cnt;
    const uint32_t cols = b_cnt * 2u;
    const uint64_t n_spec = bm_gfd_sht_n_spec(l_max);
    const size_t stride_m = (size_t)cols * (size_t)n_half;

    double a_lm[BM_GFD_MAX_LMAX + 2u];
    double b_lm[BM_GFD_MAX_LMAX + 2u];
    double eps_lm[BM_GFD_MAX_LMAX + 2u];
    double s_p0[BM_GFD_MAX_NLAT];
    double s_p1[BM_GFD_MAX_NLAT];
    int32_t s_exp[BM_GFD_MAX_NLAT];
    // 4 even + 4 odd degrees x n_half floats (max 4 * 512 * 4 = 8 KiB each -> L1!)
    float pe_blk[4][BM_GFD_MAX_NLAT];
    float po_blk[4][BM_GFD_MAX_NLAT];

    double loc_en = 0.0;
    double loc_ma = 0.0;
    int bad_nf = 0;

    for (uint32_t m = c; m <= l_max; m += chunks) {
        build_m_recurrence_d(m, l_max, a_lm, b_lm, eps_lm);
        const float *fe_m = ctx->fe + (size_t)m * stride_m;
        const float *fo_m = ctx->fo + (size_t)m * stride_m;
        const uint64_t m_base = bm_gfd_sht_idx(l_max, m, m);
        const double *mu_d = ctx->gl->mu;

        // Seed P_m^m(mu_j) and P_{m+1}^m(mu_j) in double for all j in [0, n_half).
        // Because sin(theta_j) increases monotonically with j, once s_exp[j] == 0
        // all larger j also have s_exp == 0 -> branchless NEON tail [j_un, n_half)!
        const double s_m1 = sqrt((double)(2u * m + 3u));
        uint32_t j_un = 0u;
        for (uint32_t j = 0u; j < n_half; j++) {
            double pm = 0.0;
            int32_t ex = 0;
            legendre_seed_pmm_d(m, ctx->gl->log2_sin[j], ctx->log2_cm, &pm, &ex);
            double p1 = s_m1 * mu_d[j] * pm;
            if (ex < 0 && (fabs(pm) >= 4.294967296e9 || fabs(p1) >= 4.294967296e9)) {
                pm *= GFD_INV_SCALE_D;
                p1 *= GFD_INV_SCALE_D;
                ex += 1;
            }
            s_p0[j] = pm;
            s_p1[j] = p1;
            s_exp[j] = ex;
            if (ex != 0) j_un = j + 1u;
        }

        // Sweep l in tiles of 8 (4 even + 4 odd degrees).
        const double m_wt = (m == 0u) ? 1.0 : 2.0;
        for (uint32_t l0 = m; l0 <= l_max; l0 += 8u) {
            uint32_t n_pairs = 0u;
            uint32_t has_o[4] = {0u, 0u, 0u, 0u};
            for (uint32_t p = 0u; p < 4u; p++) {
                uint32_t le = l0 + 2u * p;
                if (le > l_max) break;
                n_pairs++;
                has_o[p] = (le + 1u <= l_max) ? 1u : 0u;
                const uint32_t k0 = le - m;
                float *pe_p = pe_blk[p];
                float *po_p = po_blk[p];
                if (k0 == 0u) {
                    for (uint32_t j = 0u; j < n_half; j++) {
                        pe_p[j] = legendre_unscale_d(s_p0[j], s_exp[j]);
                        po_p[j] = has_o[p] ? legendre_unscale_d(s_p1[j], s_exp[j]) : 0.0f;
                    }
                } else {
                    const double ae = a_lm[k0], be = b_lm[k0];
                    const double ao = has_o[p] ? a_lm[k0 + 1u] : 0.0;
                    const double bo = has_o[p] ? b_lm[k0 + 1u] : 0.0;
                    uint32_t new_jun = 0u;
                    for (uint32_t j = 0u; j < j_un; j++) {
                        double mu = mu_d[j];
                        double q0 = s_p0[j], q1 = s_p1[j];
                        int32_t ex = s_exp[j];
                        double qe = fma(ae * mu, q1, -be * q0);
                        double qo = has_o[p] ? fma(ao * mu, qe, -bo * q1) : 0.0;
                        if (ex < 0 && (fabs(qe) >= 4.294967296e9 ||
                                       fabs(qo) >= 4.294967296e9)) {
                            qe *= GFD_INV_SCALE_D;
                            qo *= GFD_INV_SCALE_D;
                            ex += 1;
                        }
                        s_p0[j] = qe;
                        s_p1[j] = qo;
                        s_exp[j] = ex;
                        if (ex != 0) new_jun = j + 1u;
                        pe_p[j] = legendre_unscale_d(qe, ex);
                        po_p[j] = has_o[p] ? legendre_unscale_d(qo, ex) : 0.0f;
                    }
                    // Branchless 2-wide float64x2_t NEON fast path for [j_un, n_half)!
                    const float64x2_t vae = vdupq_n_f64(ae);
                    const float64x2_t vbe = vdupq_n_f64(be);
                    const float64x2_t vao = vdupq_n_f64(ao);
                    const float64x2_t vbo = vdupq_n_f64(bo);
                    uint32_t j = j_un;
                    for (; j + 2u <= n_half; j += 2u) {
                        float64x2_t vmu = vld1q_f64(mu_d + j);
                        float64x2_t q0 = vld1q_f64(s_p0 + j);
                        float64x2_t q1 = vld1q_f64(s_p1 + j);
                        float64x2_t qe = vfmsq_f64(vmulq_f64(vmulq_f64(vae, vmu), q1), vbe, q0);
                        float64x2_t qo = has_o[p]
                                             ? vfmsq_f64(vmulq_f64(vmulq_f64(vao, vmu), qe), vbo, q1)
                                             : vdupq_n_f64(0.0);
                        vst1q_f64(s_p0 + j, qe);
                        vst1q_f64(s_p1 + j, qo);
                        vst1_f32(pe_p + j, vcvt_f32_f64(qe));
                        vst1_f32(po_p + j, vcvt_f32_f64(qo));
                    }
                    for (; j < n_half; j++) {
                        double mu = mu_d[j];
                        double qe = fma(ae * mu, s_p1[j], -be * s_p0[j]);
                        double qo = has_o[p] ? fma(ao * mu, qe, -bo * s_p1[j]) : 0.0;
                        s_p0[j] = qe;
                        s_p1[j] = qo;
                        pe_p[j] = (float)qe;
                        po_p[j] = (float)qo;
                    }
                    j_un = new_jun;
                }
            }

            // Contract 4 even + 4 odd Legendre rows against every field (re, im)
            // with 4-wide NEON across latitudes j (8 independent FMA chains!).
            for (uint32_t bi = 0u; bi < b_cnt; bi++) {
                const uint32_t b_abs = ctx->b_start + bi;
                const float *fer = fe_m + (size_t)(2u * bi + 0u) * n_half;
                const float *fei = fe_m + (size_t)(2u * bi + 1u) * n_half;
                const float *for_ = fo_m + (size_t)(2u * bi + 0u) * n_half;
                const float *foi = fo_m + (size_t)(2u * bi + 1u) * n_half;

                float er_out[4] = {0}, ei_out[4] = {0};
                float or_out[4] = {0}, oi_out[4] = {0};

                if (n_pairs == 4u && has_o[3]) {
                    float32x4_t er0 = vdupq_n_f32(0.0f), er1 = vdupq_n_f32(0.0f);
                    float32x4_t er2 = vdupq_n_f32(0.0f), er3 = vdupq_n_f32(0.0f);
                    float32x4_t ei0 = vdupq_n_f32(0.0f), ei1 = vdupq_n_f32(0.0f);
                    float32x4_t ei2 = vdupq_n_f32(0.0f), ei3 = vdupq_n_f32(0.0f);
                    float32x4_t or0 = vdupq_n_f32(0.0f), or1 = vdupq_n_f32(0.0f);
                    float32x4_t or2 = vdupq_n_f32(0.0f), or3 = vdupq_n_f32(0.0f);
                    float32x4_t oi0 = vdupq_n_f32(0.0f), oi1 = vdupq_n_f32(0.0f);
                    float32x4_t oi2 = vdupq_n_f32(0.0f), oi3 = vdupq_n_f32(0.0f);
                    uint32_t j = 0u;
                    if (m == 0u) {
                        for (; j + 4u <= n_half; j += 4u) {
                            float32x4_t f_e = vld1q_f32(fer + j);
                            float32x4_t f_o = vld1q_f32(for_ + j);
                            er0 = vfmaq_f32(er0, vld1q_f32(pe_blk[0] + j), f_e);
                            er1 = vfmaq_f32(er1, vld1q_f32(pe_blk[1] + j), f_e);
                            er2 = vfmaq_f32(er2, vld1q_f32(pe_blk[2] + j), f_e);
                            er3 = vfmaq_f32(er3, vld1q_f32(pe_blk[3] + j), f_e);
                            or0 = vfmaq_f32(or0, vld1q_f32(po_blk[0] + j), f_o);
                            or1 = vfmaq_f32(or1, vld1q_f32(po_blk[1] + j), f_o);
                            or2 = vfmaq_f32(or2, vld1q_f32(po_blk[2] + j), f_o);
                            or3 = vfmaq_f32(or3, vld1q_f32(po_blk[3] + j), f_o);
                        }
                        er_out[0] = vaddvq_f32(er0); er_out[1] = vaddvq_f32(er1);
                        er_out[2] = vaddvq_f32(er2); er_out[3] = vaddvq_f32(er3);
                        or_out[0] = vaddvq_f32(or0); or_out[1] = vaddvq_f32(or1);
                        or_out[2] = vaddvq_f32(or2); or_out[3] = vaddvq_f32(or3);
                        for (; j < n_half; j++) {
                            float f_e = fer[j], f_o = for_[j];
                            for (uint32_t p = 0u; p < 4u; p++) {
                                er_out[p] = fmaf(pe_blk[p][j], f_e, er_out[p]);
                                or_out[p] = fmaf(po_blk[p][j], f_o, or_out[p]);
                            }
                        }
                    } else {
                        for (; j + 4u <= n_half; j += 4u) {
                            float32x4_t vr_e = vld1q_f32(fer + j);
                            float32x4_t vi_e = vld1q_f32(fei + j);
                            float32x4_t vr_o = vld1q_f32(for_ + j);
                            float32x4_t vi_o = vld1q_f32(foi + j);
                            float32x4_t pe0 = vld1q_f32(pe_blk[0] + j);
                            float32x4_t pe1 = vld1q_f32(pe_blk[1] + j);
                            float32x4_t pe2 = vld1q_f32(pe_blk[2] + j);
                            float32x4_t pe3 = vld1q_f32(pe_blk[3] + j);
                            float32x4_t po0 = vld1q_f32(po_blk[0] + j);
                            float32x4_t po1 = vld1q_f32(po_blk[1] + j);
                            float32x4_t po2 = vld1q_f32(po_blk[2] + j);
                            float32x4_t po3 = vld1q_f32(po_blk[3] + j);
                            er0 = vfmaq_f32(er0, pe0, vr_e); ei0 = vfmaq_f32(ei0, pe0, vi_e);
                            er1 = vfmaq_f32(er1, pe1, vr_e); ei1 = vfmaq_f32(ei1, pe1, vi_e);
                            er2 = vfmaq_f32(er2, pe2, vr_e); ei2 = vfmaq_f32(ei2, pe2, vi_e);
                            er3 = vfmaq_f32(er3, pe3, vr_e); ei3 = vfmaq_f32(ei3, pe3, vi_e);
                            or0 = vfmaq_f32(or0, po0, vr_o); oi0 = vfmaq_f32(oi0, po0, vi_o);
                            or1 = vfmaq_f32(or1, po1, vr_o); oi1 = vfmaq_f32(oi1, po1, vi_o);
                            or2 = vfmaq_f32(or2, po2, vr_o); oi2 = vfmaq_f32(oi2, po2, vi_o);
                            or3 = vfmaq_f32(or3, po3, vr_o); oi3 = vfmaq_f32(oi3, po3, vi_o);
                        }
                        er_out[0] = vaddvq_f32(er0); ei_out[0] = vaddvq_f32(ei0);
                        er_out[1] = vaddvq_f32(er1); ei_out[1] = vaddvq_f32(ei1);
                        er_out[2] = vaddvq_f32(er2); ei_out[2] = vaddvq_f32(ei2);
                        er_out[3] = vaddvq_f32(er3); ei_out[3] = vaddvq_f32(ei3);
                        or_out[0] = vaddvq_f32(or0); oi_out[0] = vaddvq_f32(oi0);
                        or_out[1] = vaddvq_f32(or1); oi_out[1] = vaddvq_f32(oi1);
                        or_out[2] = vaddvq_f32(or2); oi_out[2] = vaddvq_f32(oi2);
                        or_out[3] = vaddvq_f32(or3); oi_out[3] = vaddvq_f32(oi3);
                        for (; j < n_half; j++) {
                            float re = fer[j], ie = fei[j], ro = for_[j], io = foi[j];
                            for (uint32_t p = 0u; p < 4u; p++) {
                                er_out[p] = fmaf(pe_blk[p][j], re, er_out[p]);
                                ei_out[p] = fmaf(pe_blk[p][j], ie, ei_out[p]);
                                or_out[p] = fmaf(po_blk[p][j], ro, or_out[p]);
                                oi_out[p] = fmaf(po_blk[p][j], io, oi_out[p]);
                            }
                        }
                    }
                } else {
                    for (uint32_t p = 0u; p < n_pairs; p++) {
                        float32x4_t vr = vdupq_n_f32(0.0f), vi = vdupq_n_f32(0.0f);
                        float32x4_t wr = vdupq_n_f32(0.0f), wi = vdupq_n_f32(0.0f);
                        uint32_t j = 0u;
                        for (; j + 4u <= n_half; j += 4u) {
                            float32x4_t pe = vld1q_f32(pe_blk[p] + j);
                            vr = vfmaq_f32(vr, pe, vld1q_f32(fer + j));
                            if (m > 0u) vi = vfmaq_f32(vi, pe, vld1q_f32(fei + j));
                            if (has_o[p]) {
                                float32x4_t po = vld1q_f32(po_blk[p] + j);
                                wr = vfmaq_f32(wr, po, vld1q_f32(for_ + j));
                                if (m > 0u) wi = vfmaq_f32(wi, po, vld1q_f32(foi + j));
                            }
                        }
                        float s_er = vaddvq_f32(vr), s_ei = vaddvq_f32(vi);
                        float s_or = vaddvq_f32(wr), s_oi = vaddvq_f32(wi);
                        for (; j < n_half; j++) {
                            s_er = fmaf(pe_blk[p][j], fer[j], s_er);
                            if (m > 0u) s_ei = fmaf(pe_blk[p][j], fei[j], s_ei);
                            if (has_o[p]) {
                                s_or = fmaf(po_blk[p][j], for_[j], s_or);
                                if (m > 0u) s_oi = fmaf(po_blk[p][j], foi[j], s_oi);
                            }
                        }
                        er_out[p] = s_er; ei_out[p] = s_ei;
                        or_out[p] = s_or; oi_out[p] = s_oi;
                    }
                }

                for (uint32_t p = 0u; p < n_pairs; p++) {
                    const uint32_t k0 = (l0 + 2u * p) - m;
                    float er = er_out[p];
                    float ei = (m == 0u) ? 0.0f : ei_out[p];
                    if (!isfinite(er) || !isfinite(ei)) bad_nf = 1;
                    size_t dst_e = ((size_t)b_abs * (size_t)n_spec +
                                    (size_t)(m_base + k0)) *
                                   2u;
                    ctx->alm_out[dst_e + 0u] = er;
                    ctx->alm_out[dst_e + 1u] = ei;
                    if (ctx->energy_parts != NULL) {
                        double dr = (double)er, di = (double)ei;
                        double mag = hypot(dr, di);
                        loc_en += m_wt * (dr * dr + di * di);
                        if (mag > loc_ma) loc_ma = mag;
                    }
                    if (has_o[p]) {
                        float or_ = or_out[p];
                        float oi_ = (m == 0u) ? 0.0f : oi_out[p];
                        if (!isfinite(or_) || !isfinite(oi_)) bad_nf = 1;
                        size_t dst_o = ((size_t)b_abs * (size_t)n_spec +
                                        (size_t)(m_base + k0 + 1u)) *
                                       2u;
                        ctx->alm_out[dst_o + 0u] = or_;
                        ctx->alm_out[dst_o + 1u] = oi_;
                        if (ctx->energy_parts != NULL) {
                            double dr = (double)or_, di = (double)oi_;
                            double mag = hypot(dr, di);
                            loc_en += m_wt * (dr * dr + di * di);
                            if (mag > loc_ma) loc_ma = mag;
                        }
                    }
                }
            }
        }
    }

    if (bad_nf) atomic_store_explicit(&ctx->nonfinite, 1, memory_order_relaxed);
    if (ctx->energy_parts != NULL) {
        ctx->energy_parts[c] = loc_en;
        ctx->maxabs_parts[c] = loc_ma;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_sht_fwd_range_f32(const bm_gfd_sht_desc *desc, const float *grid_in,
                             float *alm_out, uint32_t b_start, uint32_t b_end,
                             double *energy_sum_out, double *max_abs_out,
                             uint32_t threads)
{
    if (b_start >= b_end || b_end > desc->batch) return BM_OK;
    const gfd_gl_entry *gl = get_gl_entry(desc->n_lat);
    const gfd_fft_tw *tw = get_fft_tw(desc->n_lon);
    if (gl == NULL || tw == NULL) return BM_ERR_MEMORY;

    const uint32_t b_cnt = b_end - b_start;
    const uint32_t n_half = (desc->n_lat + 1u) / 2u;
    const size_t f_elems =
        (size_t)(desc->l_max + 1u) * (size_t)n_half * (size_t)b_cnt * 2u;
    float *fe = (float *)malloc(f_elems * sizeof(float));
    float *fo = (float *)malloc(f_elems * sizeof(float));
    if (fe == NULL || fo == NULL) {
        free(fe);
        free(fo);
        return BM_ERR_MEMORY;
    }

    uint32_t nt = threads;
    if (nt == 0u) nt = bm_linalg_parts_for(f_elems * 8u);
    if (nt == 0u) nt = 1u;
    if (nt > BM_GFD_MAX_THREADS) nt = BM_GFD_MAX_THREADS;
    uint32_t chunks_fft = nt * 2u;
    if (chunks_fft > BM_POOL_MAX_CHUNKS) chunks_fft = BM_POOL_MAX_CHUNKS;
    if (chunks_fft > b_cnt * n_half) chunks_fft = b_cnt * n_half;
    if (chunks_fft < 1u) chunks_fft = 1u;

    uint32_t chunks_leg = nt * 2u;
    if (chunks_leg > BM_POOL_MAX_CHUNKS) chunks_leg = BM_POOL_MAX_CHUNKS;
    if (chunks_leg > desc->l_max + 1u) chunks_leg = desc->l_max + 1u;
    if (chunks_leg < 1u) chunks_leg = 1u;

    double en_parts[BM_POOL_MAX_CHUNKS];
    double ma_parts[BM_POOL_MAX_CHUNKS];
    memset(en_parts, 0, sizeof en_parts);
    memset(ma_parts, 0, sizeof ma_parts);

    sht_fwd_ctx ctx = {
        .desc = desc,
        .gl = gl,
        .tw = tw,
        .log2_cm = get_log2_cm(),
        .grid_in = grid_in,
        .alm_out = alm_out,
        .fe = fe,
        .fo = fo,
        .b_start = b_start,
        .b_cnt = b_cnt,
        .n_half = n_half,
        .has_eq = (desc->n_lat & 1u) != 0u,
        .energy_parts = (energy_sum_out != NULL) ? en_parts : NULL,
        .maxabs_parts = (max_abs_out != NULL) ? ma_parts : NULL,
    };
    atomic_init(&ctx.nonfinite, 0);

    bm_pool_run(sht_fwd_fft_part, &ctx, nt, chunks_fft);
    int st_nf = atomic_load_explicit(&ctx.nonfinite, memory_order_relaxed);
    if (st_nf == 0) {
        bm_pool_run(sht_fwd_leg_part, &ctx, nt, chunks_leg);
        st_nf = atomic_load_explicit(&ctx.nonfinite, memory_order_relaxed);
    }

    free(fe);
    free(fo);

    if (st_nf == 2) return BM_ERR_MEMORY;
    if (st_nf == 1) return BM_ERR_NONFINITE;
    if (energy_sum_out != NULL || max_abs_out != NULL) {
        double en = 0.0, ma = 0.0;
        for (uint32_t i = 0u; i < chunks_leg; i++) {
            en += en_parts[i];
            if (ma_parts[i] > ma) ma = ma_parts[i];
        }
        if (!isfinite(en) || !isfinite(ma)) return BM_ERR_NONFINITE;
        if (energy_sum_out != NULL) *energy_sum_out = en;
        if (max_abs_out != NULL) *max_abs_out = ma;
    }
    return BM_OK;
}

bm_status bm_cpu_gfd_sht_fwd_f32(const bm_gfd_sht_desc *desc,
                                 const float *grid_in, float *alm_out,
                                 const bm_gfd_params *params,
                                 bm_gfd_sht_info *info)
{
    bm_status st = bm_gfd_sht_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;
    if (grid_in == NULL || alm_out == NULL) return BM_ERR_ARG;

    const size_t g_bytes = (size_t)desc->batch * (size_t)desc->n_lat *
                           (size_t)desc->n_lon * sizeof(float);
    const size_t s_bytes = (size_t)desc->batch *
                           (size_t)bm_gfd_sht_n_spec(desc->l_max) * 2u *
                           sizeof(float);
    if (ptr_overlap(grid_in, g_bytes, alm_out, s_bytes)) return BM_ERR_ARG;

    uint32_t nt = resolve_threads(params, BM_GFD_MAX_THREADS);
    double en_sum = 0.0, ma = 0.0;
    st = bm_cpu_gfd_sht_fwd_range_f32(desc, grid_in, alm_out, 0u, desc->batch,
                                      info != NULL ? &en_sum : NULL,
                                      info != NULL ? &ma : NULL, nt);
    if (st == BM_OK && info != NULL) {
        info->energy_s2 = en_sum / (double)desc->batch;
        info->max_abs = ma;
        info->gpu_ns = 0.0;
    }
    return st;
}

// --- Inverse SHT ---

typedef struct sht_inv_ctx {
    const bm_gfd_sht_desc *desc;
    const gfd_gl_entry *gl;
    const gfd_fft_tw *tw;
    const double *log2_cm;
    const float *alm_in;
    float *grid_out;
    float *fe;
    float *fo;
    uint32_t b_start;
    uint32_t b_cnt;
    uint32_t n_half;
    int has_eq;
    _Atomic int nonfinite;
    double *energy_parts;
    double *maxabs_parts;
} sht_inv_ctx;

// Stage 1: Inverse Legendre transform across orders m into [m, 2*b_cnt, n_half]
// using 53-bit double recurrence (float64x2_t NEON) + 4-wide NEON across j!
static void sht_inv_leg_part(void *vctx, uint32_t c, uint32_t chunks)
{
    sht_inv_ctx *ctx = (sht_inv_ctx *)vctx;
    const bm_gfd_sht_desc *d = ctx->desc;
    const uint32_t l_max = d->l_max;
    const uint32_t n_half = ctx->n_half;
    const uint32_t b_cnt = ctx->b_cnt;
    const uint32_t cols = b_cnt * 2u;
    const uint64_t n_spec = bm_gfd_sht_n_spec(l_max);
    const size_t stride_m = (size_t)cols * (size_t)n_half;

    double a_lm[BM_GFD_MAX_LMAX + 2u];
    double b_lm[BM_GFD_MAX_LMAX + 2u];
    double eps_lm[BM_GFD_MAX_LMAX + 2u];
    double s_p0[BM_GFD_MAX_NLAT];
    double s_p1[BM_GFD_MAX_NLAT];
    int32_t s_exp[BM_GFD_MAX_NLAT];
    float pe_blk[4][BM_GFD_MAX_NLAT];
    float po_blk[4][BM_GFD_MAX_NLAT];

    int bad_nf = 0;
    for (uint32_t m = c; m <= l_max; m += chunks) {
        build_m_recurrence_d(m, l_max, a_lm, b_lm, eps_lm);
        float *fe_m = ctx->fe + (size_t)m * stride_m;
        float *fo_m = ctx->fo + (size_t)m * stride_m;
        memset(fe_m, 0, stride_m * sizeof(float));
        memset(fo_m, 0, stride_m * sizeof(float));
        const uint64_t m_base = bm_gfd_sht_idx(l_max, m, m);
        const double *mu_d = ctx->gl->mu;

        const double s_m1 = sqrt((double)(2u * m + 3u));
        uint32_t j_un = 0u;
        for (uint32_t j = 0u; j < n_half; j++) {
            double pm = 0.0;
            int32_t ex = 0;
            legendre_seed_pmm_d(m, ctx->gl->log2_sin[j], ctx->log2_cm, &pm, &ex);
            double p1 = s_m1 * mu_d[j] * pm;
            if (ex < 0 && (fabs(pm) >= 4.294967296e9 || fabs(p1) >= 4.294967296e9)) {
                pm *= GFD_INV_SCALE_D;
                p1 *= GFD_INV_SCALE_D;
                ex += 1;
            }
            s_p0[j] = pm;
            s_p1[j] = p1;
            s_exp[j] = ex;
            if (ex != 0) j_un = j + 1u;
        }

        for (uint32_t l0 = m; l0 <= l_max; l0 += 8u) {
            uint32_t n_pairs = 0u;
            uint32_t has_o[4] = {0u, 0u, 0u, 0u};
            for (uint32_t p = 0u; p < 4u; p++) {
                uint32_t le = l0 + 2u * p;
                if (le > l_max) break;
                n_pairs++;
                has_o[p] = (le + 1u <= l_max) ? 1u : 0u;
                const uint32_t k0 = le - m;
                float *pe_p = pe_blk[p];
                float *po_p = po_blk[p];
                if (k0 == 0u) {
                    for (uint32_t j = 0u; j < n_half; j++) {
                        pe_p[j] = legendre_unscale_d(s_p0[j], s_exp[j]);
                        po_p[j] = has_o[p] ? legendre_unscale_d(s_p1[j], s_exp[j]) : 0.0f;
                    }
                } else {
                    const double ae = a_lm[k0], be = b_lm[k0];
                    const double ao = has_o[p] ? a_lm[k0 + 1u] : 0.0;
                    const double bo = has_o[p] ? b_lm[k0 + 1u] : 0.0;
                    uint32_t new_jun = 0u;
                    for (uint32_t j = 0u; j < j_un; j++) {
                        double mu = mu_d[j];
                        double q0 = s_p0[j], q1 = s_p1[j];
                        int32_t ex = s_exp[j];
                        double qe = fma(ae * mu, q1, -be * q0);
                        double qo = has_o[p] ? fma(ao * mu, qe, -bo * q1) : 0.0;
                        if (ex < 0 && (fabs(qe) >= 4.294967296e9 ||
                                       fabs(qo) >= 4.294967296e9)) {
                            qe *= GFD_INV_SCALE_D;
                            qo *= GFD_INV_SCALE_D;
                            ex += 1;
                        }
                        s_p0[j] = qe;
                        s_p1[j] = qo;
                        s_exp[j] = ex;
                        if (ex != 0) new_jun = j + 1u;
                        pe_p[j] = legendre_unscale_d(qe, ex);
                        po_p[j] = has_o[p] ? legendre_unscale_d(qo, ex) : 0.0f;
                    }
                    const float64x2_t vae = vdupq_n_f64(ae);
                    const float64x2_t vbe = vdupq_n_f64(be);
                    const float64x2_t vao = vdupq_n_f64(ao);
                    const float64x2_t vbo = vdupq_n_f64(bo);
                    uint32_t j = j_un;
                    for (; j + 2u <= n_half; j += 2u) {
                        float64x2_t vmu = vld1q_f64(mu_d + j);
                        float64x2_t q0 = vld1q_f64(s_p0 + j);
                        float64x2_t q1 = vld1q_f64(s_p1 + j);
                        float64x2_t qe = vfmsq_f64(vmulq_f64(vmulq_f64(vae, vmu), q1), vbe, q0);
                        float64x2_t qo = has_o[p]
                                             ? vfmsq_f64(vmulq_f64(vmulq_f64(vao, vmu), qe), vbo, q1)
                                             : vdupq_n_f64(0.0);
                        vst1q_f64(s_p0 + j, qe);
                        vst1q_f64(s_p1 + j, qo);
                        vst1_f32(pe_p + j, vcvt_f32_f64(qe));
                        vst1_f32(po_p + j, vcvt_f32_f64(qo));
                    }
                    for (; j < n_half; j++) {
                        double mu = mu_d[j];
                        double qe = fma(ae * mu, s_p1[j], -be * s_p0[j]);
                        double qo = has_o[p] ? fma(ao * mu, qe, -bo * s_p1[j]) : 0.0;
                        s_p0[j] = qe;
                        s_p1[j] = qo;
                        pe_p[j] = (float)qe;
                        po_p[j] = (float)qo;
                    }
                    j_un = new_jun;
                }
            }

            // Accumulate 4 even + 4 odd degrees into fe_m[col][0..n_half-1] and
            // fo_m[col][0..n_half-1] with 4-wide NEON along j!
            for (uint32_t bi = 0u; bi < b_cnt; bi++) {
                const uint32_t b_abs = ctx->b_start + bi;
                float aer[4] = {0}, aei[4] = {0}, aor[4] = {0}, aoi[4] = {0};
                for (uint32_t p = 0u; p < n_pairs; p++) {
                    const uint32_t k0 = (l0 + 2u * p) - m;
                    size_t src_e = ((size_t)b_abs * (size_t)n_spec +
                                    (size_t)(m_base + k0)) *
                                   2u;
                    float er = ctx->alm_in[src_e + 0u];
                    float ei = ctx->alm_in[src_e + 1u];
                    if (!isfinite(er) || !isfinite(ei)) bad_nf = 1;
                    aer[p] = er;
                    aei[p] = (m == 0u) ? 0.0f : ei;
                    if (has_o[p]) {
                        size_t src_o = ((size_t)b_abs * (size_t)n_spec +
                                        (size_t)(m_base + k0 + 1u)) *
                                       2u;
                        float or_ = ctx->alm_in[src_o + 0u];
                        float oi_ = ctx->alm_in[src_o + 1u];
                        if (!isfinite(or_) || !isfinite(oi_)) bad_nf = 1;
                        aor[p] = or_;
                        aoi[p] = (m == 0u) ? 0.0f : oi_;
                    }
                }
                if (bad_nf) continue;

                float *fer = fe_m + (size_t)(2u * bi + 0u) * n_half;
                float *fei = fe_m + (size_t)(2u * bi + 1u) * n_half;
                float *for_ = fo_m + (size_t)(2u * bi + 0u) * n_half;
                float *foi = fo_m + (size_t)(2u * bi + 1u) * n_half;

                if (n_pairs == 4u && has_o[3]) {
                    const float32x4_t er0 = vdupq_n_f32(aer[0]), er1 = vdupq_n_f32(aer[1]);
                    const float32x4_t er2 = vdupq_n_f32(aer[2]), er3 = vdupq_n_f32(aer[3]);
                    const float32x4_t or0 = vdupq_n_f32(aor[0]), or1 = vdupq_n_f32(aor[1]);
                    const float32x4_t or2 = vdupq_n_f32(aor[2]), or3 = vdupq_n_f32(aor[3]);
                    uint32_t j = 0u;
                    if (m == 0u) {
                        for (; j + 4u <= n_half; j += 4u) {
                            float32x4_t fev = vld1q_f32(fer + j);
                            float32x4_t fov = vld1q_f32(for_ + j);
                            fev = vfmaq_f32(fev, vld1q_f32(pe_blk[0] + j), er0);
                            fev = vfmaq_f32(fev, vld1q_f32(pe_blk[1] + j), er1);
                            fev = vfmaq_f32(fev, vld1q_f32(pe_blk[2] + j), er2);
                            fev = vfmaq_f32(fev, vld1q_f32(pe_blk[3] + j), er3);
                            fov = vfmaq_f32(fov, vld1q_f32(po_blk[0] + j), or0);
                            fov = vfmaq_f32(fov, vld1q_f32(po_blk[1] + j), or1);
                            fov = vfmaq_f32(fov, vld1q_f32(po_blk[2] + j), or2);
                            fov = vfmaq_f32(fov, vld1q_f32(po_blk[3] + j), or3);
                            vst1q_f32(fer + j, fev);
                            vst1q_f32(for_ + j, fov);
                        }
                        for (; j < n_half; j++) {
                            float ev = fer[j], ov = for_[j];
                            for (uint32_t p = 0u; p < 4u; p++) {
                                ev = fmaf(pe_blk[p][j], aer[p], ev);
                                ov = fmaf(po_blk[p][j], aor[p], ov);
                            }
                            fer[j] = ev;
                            for_[j] = ov;
                        }
                    } else {
                        const float32x4_t ei0 = vdupq_n_f32(aei[0]), ei1 = vdupq_n_f32(aei[1]);
                        const float32x4_t ei2 = vdupq_n_f32(aei[2]), ei3 = vdupq_n_f32(aei[3]);
                        const float32x4_t oi0 = vdupq_n_f32(aoi[0]), oi1 = vdupq_n_f32(aoi[1]);
                        const float32x4_t oi2 = vdupq_n_f32(aoi[2]), oi3 = vdupq_n_f32(aoi[3]);
                        for (; j + 4u <= n_half; j += 4u) {
                            float32x4_t pe0 = vld1q_f32(pe_blk[0] + j);
                            float32x4_t pe1 = vld1q_f32(pe_blk[1] + j);
                            float32x4_t pe2 = vld1q_f32(pe_blk[2] + j);
                            float32x4_t pe3 = vld1q_f32(pe_blk[3] + j);
                            float32x4_t po0 = vld1q_f32(po_blk[0] + j);
                            float32x4_t po1 = vld1q_f32(po_blk[1] + j);
                            float32x4_t po2 = vld1q_f32(po_blk[2] + j);
                            float32x4_t po3 = vld1q_f32(po_blk[3] + j);
                            float32x4_t vr_e = vld1q_f32(fer + j);
                            float32x4_t vi_e = vld1q_f32(fei + j);
                            float32x4_t vr_o = vld1q_f32(for_ + j);
                            float32x4_t vi_o = vld1q_f32(foi + j);
                            vr_e = vfmaq_f32(vr_e, pe0, er0); vi_e = vfmaq_f32(vi_e, pe0, ei0);
                            vr_e = vfmaq_f32(vr_e, pe1, er1); vi_e = vfmaq_f32(vi_e, pe1, ei1);
                            vr_e = vfmaq_f32(vr_e, pe2, er2); vi_e = vfmaq_f32(vi_e, pe2, ei2);
                            vr_e = vfmaq_f32(vr_e, pe3, er3); vi_e = vfmaq_f32(vi_e, pe3, ei3);
                            vr_o = vfmaq_f32(vr_o, po0, or0); vi_o = vfmaq_f32(vi_o, po0, oi0);
                            vr_o = vfmaq_f32(vr_o, po1, or1); vi_o = vfmaq_f32(vi_o, po1, oi1);
                            vr_o = vfmaq_f32(vr_o, po2, or2); vi_o = vfmaq_f32(vi_o, po2, oi2);
                            vr_o = vfmaq_f32(vr_o, po3, or3); vi_o = vfmaq_f32(vi_o, po3, oi3);
                            vst1q_f32(fer + j, vr_e); vst1q_f32(fei + j, vi_e);
                            vst1q_f32(for_ + j, vr_o); vst1q_f32(foi + j, vi_o);
                        }
                        for (; j < n_half; j++) {
                            float re = fer[j], ie = fei[j], ro = for_[j], io = foi[j];
                            for (uint32_t p = 0u; p < 4u; p++) {
                                re = fmaf(pe_blk[p][j], aer[p], re);
                                ie = fmaf(pe_blk[p][j], aei[p], ie);
                                ro = fmaf(po_blk[p][j], aor[p], ro);
                                io = fmaf(po_blk[p][j], aoi[p], io);
                            }
                            fer[j] = re; fei[j] = ie;
                            for_[j] = ro; foi[j] = io;
                        }
                    }
                } else {
                    for (uint32_t p = 0u; p < n_pairs; p++) {
                        const float32x4_t ver = vdupq_n_f32(aer[p]);
                        const float32x4_t vei = vdupq_n_f32(aei[p]);
                        const float32x4_t vor = vdupq_n_f32(aor[p]);
                        const float32x4_t voi = vdupq_n_f32(aoi[p]);
                        uint32_t j = 0u;
                        for (; j + 4u <= n_half; j += 4u) {
                            float32x4_t pe = vld1q_f32(pe_blk[p] + j);
                            vst1q_f32(fer + j, vfmaq_f32(vld1q_f32(fer + j), pe, ver));
                            if (m > 0u) vst1q_f32(fei + j, vfmaq_f32(vld1q_f32(fei + j), pe, vei));
                            if (has_o[p]) {
                                float32x4_t po = vld1q_f32(po_blk[p] + j);
                                vst1q_f32(for_ + j, vfmaq_f32(vld1q_f32(for_ + j), po, vor));
                                if (m > 0u) vst1q_f32(foi + j, vfmaq_f32(vld1q_f32(foi + j), po, voi));
                            }
                        }
                        for (; j < n_half; j++) {
                            fer[j] = fmaf(pe_blk[p][j], aer[p], fer[j]);
                            if (m > 0u) fei[j] = fmaf(pe_blk[p][j], aei[p], fei[j]);
                            if (has_o[p]) {
                                for_[j] = fmaf(po_blk[p][j], aor[p], for_[j]);
                                if (m > 0u) foi[j] = fmaf(po_blk[p][j], aoi[p], foi[j]);
                            }
                        }
                    }
                }
            }
        }
    }

    if (bad_nf) atomic_store_explicit(&ctx->nonfinite, 1, memory_order_relaxed);
}

// Stage 2: Packed equatorial C2R longitude IFFT + North/South reconstruction.
static void sht_inv_fft_part(void *vctx, uint32_t c, uint32_t chunks)
{
    sht_inv_ctx *ctx = (sht_inv_ctx *)vctx;
    if (atomic_load_explicit(&ctx->nonfinite, memory_order_relaxed) != 0) {
        return;
    }
    const bm_gfd_sht_desc *d = ctx->desc;
    const uint32_t n_lat = d->n_lat;
    const uint32_t n_lon = d->n_lon;
    const uint32_t l_max = d->l_max;
    const uint32_t n_half = ctx->n_half;
    const uint32_t b_cnt = ctx->b_cnt;
    const uint32_t cols = b_cnt * 2u;
    const uint32_t total_jobs = b_cnt * n_half;
    const uint32_t j0 = (uint32_t)(((uint64_t)total_jobs * c) / chunks);
    const uint32_t j1 = (uint32_t)(((uint64_t)total_jobs * (c + 1u)) / chunks);
    if (j0 >= j1) return;

    float *buf = (float *)malloc((size_t)n_lon * 16u * sizeof(float));
    if (buf == NULL) {
        atomic_store_explicit(&ctx->nonfinite, 2, memory_order_relaxed);
        return;
    }
    float *ar = buf;
    float *ai = ar + (size_t)n_lon * 4u;
    float *br = ai + (size_t)n_lon * 4u;
    float *bi = br + (size_t)n_lon * 4u;

    const size_t stride_m = (size_t)cols * (size_t)n_half;
    const double dphi = GFD_TWO_PI / (double)n_lon;
    double loc_en = 0.0, loc_ma = 0.0;
    int bad_nf = 0;

    uint32_t job = j0;
    while (job < j1) {
        uint32_t take = j1 - job;
        if (take > 4u) take = 4u;
        uint32_t b_arr[4], lat_arr[4];
        memset(ar, 0, (size_t)n_lon * 4u * sizeof(float));
        memset(ai, 0, (size_t)n_lon * 4u * sizeof(float));

        for (uint32_t v = 0u; v < take; v++) {
            uint32_t id = job + v;
            uint32_t bv = id / n_half;
            uint32_t lat = id % n_half;
            b_arr[v] = bv;
            lat_arr[v] = lat;
            const size_t c_re = (size_t)(2u * bv + 0u) * n_half + lat;
            const size_t c_im = (size_t)(2u * bv + 1u) * n_half + lat;
            // m = 0: Z[0] = X[0] + i * Y[0]
            ar[v] = ctx->fe[c_re];
            ai[v] = ctx->fo[c_re];
            for (uint32_t m = 1u; m <= l_max; m++) {
                size_t base = (size_t)m * stride_m;
                float xr = ctx->fe[base + c_re], xi = ctx->fe[base + c_im];
                float yr = ctx->fo[base + c_re], yi = ctx->fo[base + c_im];
                ar[(size_t)m * 4u + v] = xr - yi;
                ai[(size_t)m * 4u + v] = xi + yr;
                ar[(size_t)(n_lon - m) * 4u + v] = xr + yi;
                ai[(size_t)(n_lon - m) * 4u + v] = -xi + yr;
            }
        }

        fft_c2c_4x_neon(n_lon, -1, ctx->tw, ar, ai, br, bi);

        for (uint32_t v = 0u; v < take; v++) {
            uint32_t b_abs = ctx->b_start + b_arr[v];
            uint32_t lat = lat_arr[v];
            const int is_eq = (ctx->has_eq && lat == n_half - 1u);
            float *north =
                ctx->grid_out +
                ((size_t)b_abs * n_lat + (size_t)lat) * (size_t)n_lon;
            float *south =
                is_eq ? NULL
                      : (ctx->grid_out +
                         ((size_t)b_abs * n_lat + (size_t)(n_lat - 1u - lat)) *
                             (size_t)n_lon);
            const double wj = ctx->gl->w[lat] * dphi;
            double row_s2 = 0.0;
            for (uint32_t k = 0u; k < n_lon; k++) {
                float fev = ar[(size_t)k * 4u + v];
                float fod = ai[(size_t)k * 4u + v];
                float fn = fev + fod;
                if (!isfinite(fn)) bad_nf = 1;
                north[k] = fn;
                if (ctx->energy_parts != NULL) {
                    double dn = (double)fn;
                    row_s2 += dn * dn;
                    if (fabs(dn) > loc_ma) loc_ma = fabs(dn);
                }
                if (!is_eq) {
                    float fs = fev - fod;
                    if (!isfinite(fs)) bad_nf = 1;
                    south[k] = fs;
                    if (ctx->energy_parts != NULL) {
                        double ds = (double)fs;
                        row_s2 += ds * ds;
                        if (fabs(ds) > loc_ma) loc_ma = fabs(ds);
                    }
                }
            }
            if (ctx->energy_parts != NULL) loc_en += wj * row_s2;
        }
        job += take;
    }

    free(buf);
    if (bad_nf) atomic_store_explicit(&ctx->nonfinite, 1, memory_order_relaxed);
    if (ctx->energy_parts != NULL) {
        ctx->energy_parts[c] = loc_en;
        ctx->maxabs_parts[c] = loc_ma;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_sht_inv_range_f32(const bm_gfd_sht_desc *desc, const float *alm_in,
                             float *grid_out, uint32_t b_start, uint32_t b_end,
                             double *energy_sum_out, double *max_abs_out,
                             uint32_t threads)
{
    if (b_start >= b_end || b_end > desc->batch) return BM_OK;
    const gfd_gl_entry *gl = get_gl_entry(desc->n_lat);
    const gfd_fft_tw *tw = get_fft_tw(desc->n_lon);
    if (gl == NULL || tw == NULL) return BM_ERR_MEMORY;

    const uint32_t b_cnt = b_end - b_start;
    const uint32_t n_half = (desc->n_lat + 1u) / 2u;
    const size_t f_elems =
        (size_t)(desc->l_max + 1u) * (size_t)n_half * (size_t)b_cnt * 2u;
    float *fe = (float *)malloc(f_elems * sizeof(float));
    float *fo = (float *)malloc(f_elems * sizeof(float));
    if (fe == NULL || fo == NULL) {
        free(fe);
        free(fo);
        return BM_ERR_MEMORY;
    }

    uint32_t nt = threads;
    if (nt == 0u) nt = bm_linalg_parts_for(f_elems * 8u);
    if (nt == 0u) nt = 1u;
    if (nt > BM_GFD_MAX_THREADS) nt = BM_GFD_MAX_THREADS;

    uint32_t chunks_leg = nt * 2u;
    if (chunks_leg > BM_POOL_MAX_CHUNKS) chunks_leg = BM_POOL_MAX_CHUNKS;
    if (chunks_leg > desc->l_max + 1u) chunks_leg = desc->l_max + 1u;
    if (chunks_leg < 1u) chunks_leg = 1u;

    uint32_t chunks_fft = nt * 2u;
    if (chunks_fft > BM_POOL_MAX_CHUNKS) chunks_fft = BM_POOL_MAX_CHUNKS;
    if (chunks_fft > b_cnt * n_half) chunks_fft = b_cnt * n_half;
    if (chunks_fft < 1u) chunks_fft = 1u;

    double en_parts[BM_POOL_MAX_CHUNKS];
    double ma_parts[BM_POOL_MAX_CHUNKS];
    memset(en_parts, 0, sizeof en_parts);
    memset(ma_parts, 0, sizeof ma_parts);

    sht_inv_ctx ctx = {
        .desc = desc,
        .gl = gl,
        .tw = tw,
        .log2_cm = get_log2_cm(),
        .alm_in = alm_in,
        .grid_out = grid_out,
        .fe = fe,
        .fo = fo,
        .b_start = b_start,
        .b_cnt = b_cnt,
        .n_half = n_half,
        .has_eq = (desc->n_lat & 1u) != 0u,
        .energy_parts = (energy_sum_out != NULL) ? en_parts : NULL,
        .maxabs_parts = (max_abs_out != NULL) ? ma_parts : NULL,
    };
    atomic_init(&ctx.nonfinite, 0);

    bm_pool_run(sht_inv_leg_part, &ctx, nt, chunks_leg);
    int st_nf = atomic_load_explicit(&ctx.nonfinite, memory_order_relaxed);
    if (st_nf == 0) {
        bm_pool_run(sht_inv_fft_part, &ctx, nt, chunks_fft);
        st_nf = atomic_load_explicit(&ctx.nonfinite, memory_order_relaxed);
    }

    free(fe);
    free(fo);

    if (st_nf == 2) return BM_ERR_MEMORY;
    if (st_nf == 1) return BM_ERR_NONFINITE;
    if (energy_sum_out != NULL || max_abs_out != NULL) {
        double en = 0.0, ma = 0.0;
        for (uint32_t i = 0u; i < chunks_fft; i++) {
            en += en_parts[i];
            if (ma_parts[i] > ma) ma = ma_parts[i];
        }
        if (!isfinite(en) || !isfinite(ma)) return BM_ERR_NONFINITE;
        if (energy_sum_out != NULL) *energy_sum_out = en;
        if (max_abs_out != NULL) *max_abs_out = ma;
    }
    return BM_OK;
}

bm_status bm_cpu_gfd_sht_inv_f32(const bm_gfd_sht_desc *desc,
                                 const float *alm_in, float *grid_out,
                                 const bm_gfd_params *params,
                                 bm_gfd_sht_info *info)
{
    bm_status st = bm_gfd_sht_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;
    if (alm_in == NULL || grid_out == NULL) return BM_ERR_ARG;

    const size_t s_bytes = (size_t)desc->batch *
                           (size_t)bm_gfd_sht_n_spec(desc->l_max) * 2u *
                           sizeof(float);
    const size_t g_bytes = (size_t)desc->batch * (size_t)desc->n_lat *
                           (size_t)desc->n_lon * sizeof(float);
    if (ptr_overlap(alm_in, s_bytes, grid_out, g_bytes)) return BM_ERR_ARG;

    uint32_t nt = resolve_threads(params, BM_GFD_MAX_THREADS);
    double en_sum = 0.0, ma = 0.0;
    st = bm_cpu_gfd_sht_inv_range_f32(desc, alm_in, grid_out, 0u, desc->batch,
                                      info != NULL ? &en_sum : NULL,
                                      info != NULL ? &ma : NULL, nt);
    if (st == BM_OK && info != NULL) {
        info->energy_s2 = en_sum / (double)desc->batch;
        info->max_abs = ma;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 2: Pseudospectral Rotating-Sphere Shallow-Water Equations (SWE)
// ---------------------------------------------------------------------------

typedef struct swe_cpu_ws {
    const bm_gfd_swe_desc *desc;
    const gfd_gl_entry *gl;
    const gfd_fft_tw *tw;
    const double *log2_cm;
    uint32_t n_half;
    uint64_t n_spec;
    int has_eq;
    uint32_t nt;
    // Spectral state (3 fields: zeta, div, phi_prime), each [n_spec * 2]
    float *z_cur, *d_cur, *p_cur;
    float *z_tmp, *d_tmp, *p_tmp;
    float *kz1, *kd1, *kp1;
    float *kz2, *kd2, *kp2;
    float *kz3, *kd3, *kp3;
    float *kz4, *kd4, *kp4;
    // Physical fields [n_lat * n_lon]
    float *phys_z, *phys_p, *phys_U, *phys_V;
    float *flux_al, *flux_ap, *flux_bl, *flux_bp, *flux_ke;
    // Fourier equatorial parity scratch: max 5 fields -> 10 floats per (m, j)
    float *fe;
    float *fo;
    _Atomic int nonfinite;
} swe_cpu_ws;

// Inverse vector SHT: (z_s, d_s, p_s) -> physical (zeta, phi_p, U, V)
// Uses exact H_l^m(mu) = (l+1)*eps_l^m*P_{l-1}^m - l*eps_{l+1}^m*P_{l+1}^m
// inside a single fused Legendre sweep across all 4 fields (8 real columns)!
typedef struct swe_inv_job {
    swe_cpu_ws *ws;
    const float *zs;
    const float *ds;
    const float *ps;
} swe_inv_job;

static void swe_inv_leg_part(void *vctx, uint32_t c, uint32_t chunks)
{
    swe_inv_job *job = (swe_inv_job *)vctx;
    swe_cpu_ws *ws = job->ws;
    const bm_gfd_swe_desc *d = ws->desc;
    const uint32_t l_max = d->l_max;
    const uint32_t n_half = ws->n_half;
    const float R = d->radius;
    const float inv_R = 1.0f / R;
    // 4 fields * 2 (re,im) = 8 floats per (m, j):
    // [0..1] = zeta, [2..3] = phi_p, [4..5] = U = u*cos(phi), [6..7] = V = v*cos(phi)
    const size_t stride_m = (size_t)n_half * 8u;

    double a_lm[BM_GFD_MAX_LMAX + 2u];
    double b_lm[BM_GFD_MAX_LMAX + 2u];
    double eps_lm[BM_GFD_MAX_LMAX + 2u];
    double p_prev[BM_GFD_MAX_NLAT];
    double p_curr[BM_GFD_MAX_NLAT];
    int32_t s_exp[BM_GFD_MAX_NLAT];

    for (uint32_t m = c; m <= l_max; m += chunks) {
        build_m_recurrence_d(m, l_max, a_lm, b_lm, eps_lm);
        float *fe_m = ws->fe + (size_t)m * stride_m;
        float *fo_m = ws->fo + (size_t)m * stride_m;
        memset(fe_m, 0, stride_m * sizeof(float));
        memset(fo_m, 0, stride_m * sizeof(float));
        const uint64_t m_base = bm_gfd_sht_idx(l_max, m, m);
        const double sm1 = sqrt((double)(2u * m + 3u));

        for (uint32_t j = 0u; j < n_half; j++) {
            double pm = 0.0;
            int32_t ex = 0;
            legendre_seed_pmm_d(m, ws->gl->log2_sin[j], ws->log2_cm, &pm, &ex);
            p_prev[j] = 0.0;
            p_curr[j] = pm;
            s_exp[j] = ex;
        }

        for (uint32_t l = m; l <= l_max; l++) {
            const uint32_t k = l - m;
            const size_t idx = (size_t)(m_base + k) * 2u;
            const float zr = job->zs[idx + 0u];
            const float zi = (m == 0u) ? 0.0f : job->zs[idx + 1u];
            const float dr = job->ds[idx + 0u];
            const float di = (m == 0u) ? 0.0f : job->ds[idx + 1u];
            const float pr = job->ps[idx + 0u];
            const float pi = (m == 0u) ? 0.0f : job->ps[idx + 1u];

            const float inv_lap =
                (l == 0u) ? 0.0f : (-(R * R) / (float)((uint64_t)l * (l + 1u)));
            const float psir = inv_lap * zr, psii = inv_lap * zi;
            const float chir = inv_lap * dr, chii = inv_lap * di;

            const float mf = (float)m * inv_R;
            const float u_p_r = -mf * chii, u_p_i = mf * chir;
            const float v_p_r = -mf * psii, v_p_i = mf * psir;
            const float u_h_r = -inv_R * psir, u_h_i = -inv_R * psii;
            const float v_h_r = inv_R * chir, v_h_i = inv_R * chii;

            const double a_next = a_lm[k + 1u];
            const double b_next = b_lm[k + 1u];
            const double ld = (double)l;
            const double c_prev = (2.0 * ld + 1.0) * eps_lm[k];

            float *fp_dst = ((k & 1u) == 0u) ? fe_m : fo_m;
            float *fh_dst = ((k & 1u) == 0u) ? fo_m : fe_m;

            const float32x4_t vp0 = {zr, zi, pr, pi};
            const float32x4_t vp1 = {u_p_r, u_p_i, v_p_r, v_p_i};
            const float32x4_t vh1 = {u_h_r, u_h_i, v_h_r, v_h_i};

            for (uint32_t j = 0u; j < n_half; j++) {
                const double mu = ws->gl->mu[j];
                double pp = p_prev[j];
                double pc = p_curr[j];
                int32_t ex = s_exp[j];

                double hc = fma(-ld * mu, pc, c_prev * pp);
                float p_val = legendre_unscale_d(pc, ex);
                float h_val = legendre_unscale_d(hc, ex);

                if (p_val != 0.0f) {
                    float *dst = fp_dst + (size_t)j * 8u;
                    float32x4_t vp = vdupq_n_f32(p_val);
                    vst1q_f32(dst + 0u, vfmaq_f32(vld1q_f32(dst + 0u), vp, vp0));
                    vst1q_f32(dst + 4u, vfmaq_f32(vld1q_f32(dst + 4u), vp, vp1));
                }
                if (h_val != 0.0f) {
                    float *dst = fh_dst + (size_t)j * 8u + 4u;
                    float32x4_t vh = vdupq_n_f32(h_val);
                    vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), vh, vh1));
                }

                if (l < l_max) {
                    double pn = (k == 0u) ? (sm1 * mu * pc)
                                          : fma(a_next * mu, pc, -b_next * pp);
                    if (ex < 0 && (fabs(pc) >= 4.294967296e9 ||
                                   fabs(pn) >= 4.294967296e9)) {
                        pc *= GFD_INV_SCALE_D;
                        pn *= GFD_INV_SCALE_D;
                        ex += 1;
                    }
                    p_prev[j] = pc;
                    p_curr[j] = pn;
                    s_exp[j] = ex;
                }
            }
        }
    }
}

static void swe_inv_fft_and_flux_part(void *vctx, uint32_t c, uint32_t chunks)
{
    swe_cpu_ws *ws = (swe_cpu_ws *)vctx;
    const bm_gfd_swe_desc *d = ws->desc;
    const uint32_t n_lat = d->n_lat;
    const uint32_t n_lon = d->n_lon;
    const uint32_t l_max = d->l_max;
    const uint32_t n_half = ws->n_half;
    const uint32_t j0 = (uint32_t)(((uint64_t)n_half * c) / chunks);
    const uint32_t j1 = (uint32_t)(((uint64_t)n_half * (c + 1u)) / chunks);
    if (j0 >= j1) return;

    float *buf = (float *)malloc((size_t)n_lon * 16u * sizeof(float));
    if (buf == NULL) {
        atomic_store_explicit(&ws->nonfinite, 2, memory_order_relaxed);
        return;
    }
    float *ar = buf;
    float *ai = ar + (size_t)n_lon * 4u;
    float *br = ai + (size_t)n_lon * 4u;
    float *bi = br + (size_t)n_lon * 4u;

    const size_t stride_m = (size_t)n_half * 8u;
    const float two_omega = 2.0f * d->omega;
    int bad_nf = 0;

    // For each latitude pair j, pack all 4 fields into one 4-wide NEON IFFT!
    for (uint32_t lat = j0; lat < j1; lat++) {
        memset(ar, 0, (size_t)n_lon * 4u * sizeof(float));
        memset(ai, 0, (size_t)n_lon * 4u * sizeof(float));
        const size_t j_off = (size_t)lat * 8u;
        for (uint32_t f = 0u; f < 4u; f++) {
            ar[f] = ws->fe[j_off + 2u * f];
            ai[f] = ws->fo[j_off + 2u * f];
        }
        for (uint32_t m = 1u; m <= l_max; m++) {
            const size_t src = (size_t)m * stride_m + j_off;
            for (uint32_t f = 0u; f < 4u; f++) {
                float xr = ws->fe[src + 2u * f + 0u];
                float xi = ws->fe[src + 2u * f + 1u];
                float yr = ws->fo[src + 2u * f + 0u];
                float yi = ws->fo[src + 2u * f + 1u];
                ar[(size_t)m * 4u + f] = xr - yi;
                ai[(size_t)m * 4u + f] = xi + yr;
                ar[(size_t)(n_lon - m) * 4u + f] = xr + yi;
                ai[(size_t)(n_lon - m) * 4u + f] = -xi + yr;
            }
        }
        fft_c2c_4x_neon(n_lon, -1, ws->tw, ar, ai, br, bi);

        const int is_eq = (ws->has_eq && lat == n_half - 1u);
        const uint32_t slat = n_lat - 1u - lat;
        const float f_n = two_omega * ws->gl->mu_f[lat];
        const float f_s = -f_n;
        const float inv_s2 = ws->gl->inv_sin2_f[lat];

        const size_t row_n = (size_t)lat * n_lon;
        const size_t row_s = (size_t)slat * n_lon;
        for (uint32_t k = 0u; k < n_lon; k++) {
            const size_t p = (size_t)k * 4u;
            float zn = ar[p + 0u] + ai[p + 0u];
            float pn = ar[p + 1u] + ai[p + 1u];
            float Un = ar[p + 2u] + ai[p + 2u];
            float Vn = ar[p + 3u] + ai[p + 3u];
            if (!isfinite(zn) || !isfinite(pn) || !isfinite(Un) ||
                !isfinite(Vn)) {
                bad_nf = 1;
            }
            ws->phys_z[row_n + k] = zn;
            ws->phys_p[row_n + k] = pn;
            ws->phys_U[row_n + k] = Un;
            ws->phys_V[row_n + k] = Vn;

            float etan = zn + f_n;
            ws->flux_al[row_n + k] = Un * etan;
            ws->flux_ap[row_n + k] = Vn * etan;
            ws->flux_bl[row_n + k] = Un * pn;
            ws->flux_bp[row_n + k] = Vn * pn;
            ws->flux_ke[row_n + k] = 0.5f * (Un * Un + Vn * Vn) * inv_s2;

            if (!is_eq) {
                float zs = ar[p + 0u] - ai[p + 0u];
                float ps = ar[p + 1u] - ai[p + 1u];
                float Us = ar[p + 2u] - ai[p + 2u];
                float Vs = ar[p + 3u] - ai[p + 3u];
                if (!isfinite(zs) || !isfinite(ps) || !isfinite(Us) ||
                    !isfinite(Vs)) {
                    bad_nf = 1;
                }
                ws->phys_z[row_s + k] = zs;
                ws->phys_p[row_s + k] = ps;
                ws->phys_U[row_s + k] = Us;
                ws->phys_V[row_s + k] = Vs;

                float etas = zs + f_s;
                ws->flux_al[row_s + k] = Us * etas;
                ws->flux_ap[row_s + k] = Vs * etas;
                ws->flux_bl[row_s + k] = Us * ps;
                ws->flux_bp[row_s + k] = Vs * ps;
                ws->flux_ke[row_s + k] = 0.5f * (Us * Us + Vs * Vs) * inv_s2;
            }
        }
    }
    free(buf);
    if (bad_nf) atomic_store_explicit(&ws->nonfinite, 1, memory_order_relaxed);
}

// Forward FFT of the 5 flux fields (A_lam, A_phi, B_lam, B_phi, KE) ->
// ws->fe, ws->fo with 10 floats per (m, j) (5 complex pairs), weighted by
// w_j * (2*pi/N_lon) * (1/(1-mu^2)) for fluxes 0..3 and w_j * (2*pi/N_lon) for KE!
static void swe_fwd_flux_fft_part(void *vctx, uint32_t c, uint32_t chunks)
{
    swe_cpu_ws *ws = (swe_cpu_ws *)vctx;
    if (atomic_load_explicit(&ws->nonfinite, memory_order_relaxed) != 0) return;
    const bm_gfd_swe_desc *d = ws->desc;
    const uint32_t n_lat = d->n_lat;
    const uint32_t n_lon = d->n_lon;
    const uint32_t l_max = d->l_max;
    const uint32_t n_half = ws->n_half;
    const uint32_t j0 = (uint32_t)(((uint64_t)n_half * c) / chunks);
    const uint32_t j1 = (uint32_t)(((uint64_t)n_half * (c + 1u)) / chunks);
    if (j0 >= j1) return;

    float *buf = (float *)malloc((size_t)n_lon * 16u * sizeof(float));
    if (buf == NULL) {
        atomic_store_explicit(&ws->nonfinite, 2, memory_order_relaxed);
        return;
    }
    float *ar = buf;
    float *ai = ar + (size_t)n_lon * 4u;
    float *br = ai + (size_t)n_lon * 4u;
    float *bi = br + (size_t)n_lon * 4u;

    const float scale_lon = (float)(GFD_TWO_PI / (double)n_lon);
    const size_t stride_m = (size_t)n_half * 10u;
    const float *fl[5] = {ws->flux_al, ws->flux_ap, ws->flux_bl, ws->flux_bp,
                          ws->flux_ke};

    for (uint32_t lat = j0; lat < j1; lat++) {
        const int is_eq = (ws->has_eq && lat == n_half - 1u);
        const uint32_t slat = n_lat - 1u - lat;
        const size_t row_n = (size_t)lat * n_lon;
        const size_t row_s = (size_t)slat * n_lon;
        const float w_ke = ws->gl->w_f[lat] * scale_lon;
        const float w_fl = w_ke * ws->gl->inv_sin2_f[lat];

        // Batch 1: fields 0..3 (A_lam, A_phi, B_lam, B_phi)
        for (uint32_t k = 0u; k < n_lon; k++) {
            for (uint32_t f = 0u; f < 4u; f++) {
                float fn = fl[f][row_n + k];
                float fs = is_eq ? 0.0f : fl[f][row_s + k];
                ar[(size_t)k * 4u + f] = w_fl * (fn + fs);
                ai[(size_t)k * 4u + f] = is_eq ? 0.0f : (w_fl * (fn - fs));
            }
        }
        fft_c2c_4x_neon(n_lon, +1, ws->tw, ar, ai, br, bi);
        const size_t j_off = (size_t)lat * 10u;
        for (uint32_t f = 0u; f < 4u; f++) {
            ws->fe[j_off + 2u * f + 0u] = ar[f];
            ws->fe[j_off + 2u * f + 1u] = 0.0f;
            ws->fo[j_off + 2u * f + 0u] = ai[f];
            ws->fo[j_off + 2u * f + 1u] = 0.0f;
        }
        for (uint32_t m = 1u; m <= l_max; m++) {
            const size_t dst = (size_t)m * stride_m + j_off;
            for (uint32_t f = 0u; f < 4u; f++) {
                float zmr = ar[(size_t)m * 4u + f];
                float zmi = ai[(size_t)m * 4u + f];
                float zqr = ar[(size_t)(n_lon - m) * 4u + f];
                float zqi = ai[(size_t)(n_lon - m) * 4u + f];
                ws->fe[dst + 2u * f + 0u] = 0.5f * (zmr + zqr);
                ws->fe[dst + 2u * f + 1u] = 0.5f * (zmi - zqi);
                ws->fo[dst + 2u * f + 0u] = 0.5f * (zmi + zqi);
                ws->fo[dst + 2u * f + 1u] = 0.5f * (zqr - zmr);
            }
        }

        // Batch 2: field 4 (KE)
        memset(ar, 0, (size_t)n_lon * 4u * sizeof(float));
        memset(ai, 0, (size_t)n_lon * 4u * sizeof(float));
        for (uint32_t k = 0u; k < n_lon; k++) {
            float fn = fl[4][row_n + k];
            float fs = is_eq ? 0.0f : fl[4][row_s + k];
            ar[(size_t)k * 4u + 0u] = w_ke * (fn + fs);
            ai[(size_t)k * 4u + 0u] = is_eq ? 0.0f : (w_ke * (fn - fs));
        }
        fft_c2c_4x_neon(n_lon, +1, ws->tw, ar, ai, br, bi);
        ws->fe[j_off + 8u] = ar[0];
        ws->fe[j_off + 9u] = 0.0f;
        ws->fo[j_off + 8u] = ai[0];
        ws->fo[j_off + 9u] = 0.0f;
        for (uint32_t m = 1u; m <= l_max; m++) {
            const size_t dst = (size_t)m * stride_m + j_off + 8u;
            float zmr = ar[(size_t)m * 4u];
            float zmi = ai[(size_t)m * 4u];
            float zqr = ar[(size_t)(n_lon - m) * 4u];
            float zqi = ai[(size_t)(n_lon - m) * 4u];
            ws->fe[dst + 0u] = 0.5f * (zmr + zqr);
            ws->fe[dst + 1u] = 0.5f * (zmi - zqi);
            ws->fo[dst + 0u] = 0.5f * (zmi + zqi);
            ws->fo[dst + 1u] = 0.5f * (zqr - zmr);
        }
    }
    free(buf);
}

typedef struct swe_fwd_job {
    swe_cpu_ws *ws;
    const float *ds_in; // current div_s (for -phi_bar * div_s)
    const float *ps_in; // current phi_p_s (for +l(l+1)/R^2 * phi_p_s)
    float *dz_out;
    float *dd_out;
    float *dp_out;
    int include_linear; // 1 for RK4 full RHS, 0 for semi-implicit nonlinear-only
} swe_fwd_job;

static void swe_fwd_leg_part(void *vctx, uint32_t c, uint32_t chunks)
{
    swe_fwd_job *job = (swe_fwd_job *)vctx;
    swe_cpu_ws *ws = job->ws;
    if (atomic_load_explicit(&ws->nonfinite, memory_order_relaxed) != 0) return;
    const bm_gfd_swe_desc *d = ws->desc;
    const uint32_t l_max = d->l_max;
    const uint32_t n_half = ws->n_half;
    const float inv_R = 1.0f / d->radius;
    const float inv_R2 = inv_R * inv_R;
    const float phi_bar = d->phi_bar;
    const size_t stride_m = (size_t)n_half * 10u;

    double a_lm[BM_GFD_MAX_LMAX + 2u];
    double b_lm[BM_GFD_MAX_LMAX + 2u];
    double eps_lm[BM_GFD_MAX_LMAX + 2u];
    double p_prev[BM_GFD_MAX_NLAT];
    double p_curr[BM_GFD_MAX_NLAT];
    int32_t s_exp[BM_GFD_MAX_NLAT];
    int bad_nf = 0;

    for (uint32_t m = c; m <= l_max; m += chunks) {
        build_m_recurrence_d(m, l_max, a_lm, b_lm, eps_lm);
        const float *fe_m = ws->fe + (size_t)m * stride_m;
        const float *fo_m = ws->fo + (size_t)m * stride_m;
        const uint64_t m_base = bm_gfd_sht_idx(l_max, m, m);
        const double sm1 = sqrt((double)(2u * m + 3u));

        for (uint32_t j = 0u; j < n_half; j++) {
            double pm = 0.0;
            int32_t ex = 0;
            legendre_seed_pmm_d(m, ws->gl->log2_sin[j], ws->log2_cm, &pm, &ex);
            p_prev[j] = 0.0;
            p_curr[j] = pm;
            s_exp[j] = ex;
        }

        const float mf = (float)m;
        for (uint32_t l = m; l <= l_max; l++) {
            const uint32_t k = l - m;
            const double ld = (double)l;
            const double c_prev = (2.0 * ld + 1.0) * eps_lm[k];
            const double a_next = a_lm[k + 1u];
            const double b_next = b_lm[k + 1u];

            // P_l^m parity is (k & 1); H_l^m parity is ((k + 1) & 1).
            const float *fp_src = ((k & 1u) == 0u) ? fe_m : fo_m;
            const float *fh_src = ((k & 1u) == 0u) ? fo_m : fe_m;

            float32x4_t p_acc0 = vdupq_n_f32(0.0f); // Al, Ap
            float32x4_t p_acc1 = vdupq_n_f32(0.0f); // Bl, Bp
            float p_ke_r = 0.0f, p_ke_i = 0.0f;
            float32x4_t h_acc0 = vdupq_n_f32(0.0f); // Al, Ap
            float32x4_t h_acc1 = vdupq_n_f32(0.0f); // Bl, Bp

            for (uint32_t j = 0u; j < n_half; j++) {
                const double mu = ws->gl->mu[j];
                double pp = p_prev[j];
                double pc = p_curr[j];
                int32_t ex = s_exp[j];
                double hc = fma(-ld * mu, pc, c_prev * pp);
                float p_val = legendre_unscale_d(pc, ex);
                float h_val = legendre_unscale_d(hc, ex);

                if (p_val != 0.0f) {
                    const float *src = fp_src + (size_t)j * 10u;
                    float32x4_t vp = vdupq_n_f32(p_val);
                    p_acc0 = vfmaq_f32(p_acc0, vp, vld1q_f32(src + 0u));
                    p_acc1 = vfmaq_f32(p_acc1, vp, vld1q_f32(src + 4u));
                    p_ke_r = fmaf(p_val, src[8u], p_ke_r);
                    p_ke_i = fmaf(p_val, src[9u], p_ke_i);
                }
                if (h_val != 0.0f) {
                    const float *src = fh_src + (size_t)j * 10u;
                    float32x4_t vh = vdupq_n_f32(h_val);
                    h_acc0 = vfmaq_f32(h_acc0, vh, vld1q_f32(src + 0u));
                    h_acc1 = vfmaq_f32(h_acc1, vh, vld1q_f32(src + 4u));
                }

                if (l < l_max) {
                    double pn = (k == 0u) ? (sm1 * mu * pc)
                                          : fma(a_next * mu, pc, -b_next * pp);
                    if (ex < 0 && (fabs(pc) >= 4.294967296e9 ||
                                   fabs(pn) >= 4.294967296e9)) {
                        pc *= GFD_INV_SCALE_D;
                        pn *= GFD_INV_SCALE_D;
                        ex += 1;
                    }
                    p_prev[j] = pc;
                    p_curr[j] = pn;
                    s_exp[j] = ex;
                }
            }

            float p0[4], p1[4], h0[4], h1[4];
            vst1q_f32(p0, p_acc0);
            vst1q_f32(p1, p_acc1);
            vst1q_f32(h0, h_acc0);
            vst1q_f32(h1, h_acc1);
            // p0 = [Al_r, Al_i, Ap_r, Ap_i], p1 = [Bl_r, Bl_i, Bp_r, Bp_i]
            // h0 = [HAl_r, HAl_i, HAp_r, HAp_i], h1 = [HBl_r, HBl_i, HBp_r, HBp_i]
            // -i*m * (r + i*im) = (m*im) + i*(-m*r)
            // +i*m * (r + i*im) = (-m*im) + i*(m*r)
            float dzr = inv_R * (mf * p0[1] + h0[2]);
            float dzi = (m == 0u) ? 0.0f : (inv_R * (-mf * p0[0] + h0[3]));

            const float lap = (float)((uint64_t)l * (l + 1u)) * inv_R2;
            const size_t idx = (size_t)(m_base + k) * 2u;
            float ddr = inv_R * (-mf * p0[3] + h0[0]) + lap * p_ke_r;
            float ddi = (m == 0u)
                            ? 0.0f
                            : (inv_R * (mf * p0[2] + h0[1]) + lap * p_ke_i);
            float dpr = inv_R * (mf * p1[1] + h1[2]);
            float dpi = (m == 0u) ? 0.0f : (inv_R * (-mf * p1[0] + h1[3]));

            if (job->include_linear) {
                ddr += lap * job->ps_in[idx + 0u];
                if (m > 0u) ddi += lap * job->ps_in[idx + 1u];
                dpr -= phi_bar * job->ds_in[idx + 0u];
                if (m > 0u) dpi -= phi_bar * job->ds_in[idx + 1u];
            }
            if (l == 0u) {
                dzr = dzi = ddr = ddi = 0.0f;
            }
            if (!isfinite(dzr) || !isfinite(dzi) || !isfinite(ddr) ||
                !isfinite(ddi) || !isfinite(dpr) || !isfinite(dpi)) {
                bad_nf = 1;
            }
            job->dz_out[idx + 0u] = dzr;
            job->dz_out[idx + 1u] = dzi;
            job->dd_out[idx + 0u] = ddr;
            job->dd_out[idx + 1u] = ddi;
            job->dp_out[idx + 0u] = dpr;
            job->dp_out[idx + 1u] = dpi;
        }
    }
    if (bad_nf) atomic_store_explicit(&ws->nonfinite, 1, memory_order_relaxed);
}

static bm_status swe_eval_rhs(swe_cpu_ws *ws, const float *zs, const float *ds,
                              const float *ps, float *dz, float *dd, float *dp,
                              int include_linear)
{
    uint32_t c_leg = ws->nt * 2u;
    if (c_leg > BM_POOL_MAX_CHUNKS) c_leg = BM_POOL_MAX_CHUNKS;
    if (c_leg > ws->desc->l_max + 1u) c_leg = ws->desc->l_max + 1u;
    if (c_leg < 1u) c_leg = 1u;

    uint32_t c_lat = ws->nt * 2u;
    if (c_lat > BM_POOL_MAX_CHUNKS) c_lat = BM_POOL_MAX_CHUNKS;
    if (c_lat > ws->n_half) c_lat = ws->n_half;
    if (c_lat < 1u) c_lat = 1u;

    swe_inv_job ij = {.ws = ws, .zs = zs, .ds = ds, .ps = ps};
    bm_pool_run(swe_inv_leg_part, &ij, ws->nt, c_leg);
    bm_pool_run(swe_inv_fft_and_flux_part, ws, ws->nt, c_lat);
    bm_pool_run(swe_fwd_flux_fft_part, ws, ws->nt, c_lat);
    swe_fwd_job fj = {.ws = ws,
                      .ds_in = ds,
                      .ps_in = ps,
                      .dz_out = dz,
                      .dd_out = dd,
                      .dp_out = dp,
                      .include_linear = include_linear};
    bm_pool_run(swe_fwd_leg_part, &fj, ws->nt, c_leg);

    int nf = atomic_load_explicit(&ws->nonfinite, memory_order_relaxed);
    if (nf == 2) return BM_ERR_MEMORY;
    if (nf == 1) return BM_ERR_NONFINITE;
    return BM_OK;
}

bm_status bm_cpu_gfd_swe_step_f32(const bm_gfd_swe_desc *desc,
                                  const float *zeta_in, const float *div_in,
                                  const float *phi_in, float *zeta_out,
                                  float *div_out, float *phi_out, float *u_out,
                                  float *v_out, const bm_gfd_params *params,
                                  bm_gfd_swe_info *info)
{
    bm_status st = bm_gfd_swe_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;
    if (zeta_in == NULL || div_in == NULL || phi_in == NULL ||
        zeta_out == NULL || div_out == NULL || phi_out == NULL) {
        return BM_ERR_ARG;
    }
    if ((u_out == NULL) != (v_out == NULL)) return BM_ERR_ARG;

    const size_t n_pts = (size_t)desc->n_lat * (size_t)desc->n_lon;
    const size_t g_bytes = n_pts * sizeof(float);
    const void *ins[3] = {zeta_in, div_in, phi_in};
    void *outs[5] = {zeta_out, div_out, phi_out, u_out, v_out};
    for (int i = 0; i < 5; i++) {
        if (outs[i] == NULL) continue;
        for (int j = i + 1; j < 5; j++) {
            if (outs[j] != NULL && ptr_overlap(outs[i], g_bytes, outs[j], g_bytes)) {
                return BM_ERR_ARG;
            }
        }
        for (int j = 0; j < 3; j++) {
            if (ptr_overlap(outs[i], g_bytes, ins[j], g_bytes)) return BM_ERR_ARG;
        }
    }

    // Strict NONFINITE > RANGE validation across all three input fields.
    int range_err = 0;
    for (size_t i = 0u; i < n_pts; i++) {
        float z = zeta_in[i], dv = div_in[i], ph = phi_in[i];
        if (!isfinite(z) || !isfinite(dv) || !isfinite(ph)) {
            return BM_ERR_NONFINITE;
        }
        if (ph <= 0.0f) range_err = 1;
    }
    if (range_err) return BM_ERR_RANGE;

    const gfd_gl_entry *gl = get_gl_entry(desc->n_lat);
    const gfd_fft_tw *tw = get_fft_tw(desc->n_lon);
    if (gl == NULL || tw == NULL) return BM_ERR_MEMORY;

    const uint32_t n_half = (desc->n_lat + 1u) / 2u;
    const uint64_t n_spec = bm_gfd_sht_n_spec(desc->l_max);
    const size_t s2 = (size_t)n_spec * 2u;
    const size_t fe_sz = (size_t)(desc->l_max + 1u) * (size_t)n_half * 10u;

    // Single contiguous allocation for spectral + physical workspace.
    const size_t total_f =
        18u * s2 + 9u * n_pts + 2u * fe_sz + 3u * n_pts;
    float *mem = (float *)malloc(total_f * sizeof(float));
    if (mem == NULL) return BM_ERR_MEMORY;

    float *p = mem;
    swe_cpu_ws ws = {0};
    ws.desc = desc;
    ws.gl = gl;
    ws.tw = tw;
    ws.log2_cm = get_log2_cm();
    ws.n_half = n_half;
    ws.n_spec = n_spec;
    ws.has_eq = (desc->n_lat & 1u) != 0u;
    ws.nt = resolve_threads(params, BM_GFD_MAX_THREADS);
    atomic_init(&ws.nonfinite, 0);

    ws.z_cur = p; p += s2;
    ws.d_cur = p; p += s2;
    ws.p_cur = p; p += s2;
    ws.z_tmp = p; p += s2;
    ws.d_tmp = p; p += s2;
    ws.p_tmp = p; p += s2;
    ws.kz1 = p; p += s2;
    ws.kd1 = p; p += s2;
    ws.kp1 = p; p += s2;
    ws.kz2 = p; p += s2;
    ws.kd2 = p; p += s2;
    ws.kp2 = p; p += s2;
    ws.kz3 = p; p += s2;
    ws.kd3 = p; p += s2;
    ws.kp3 = p; p += s2;
    ws.kz4 = p; p += s2;
    ws.kd4 = p; p += s2;
    ws.kp4 = p; p += s2;
    ws.phys_z = p; p += n_pts;
    ws.phys_p = p; p += n_pts;
    ws.phys_U = p; p += n_pts;
    ws.phys_V = p; p += n_pts;
    ws.flux_al = p; p += n_pts;
    ws.flux_ap = p; p += n_pts;
    ws.flux_bl = p; p += n_pts;
    ws.flux_bp = p; p += n_pts;
    ws.flux_ke = p; p += n_pts;
    ws.fe = p; p += fe_sz;
    ws.fo = p; p += fe_sz;
    float *init_pack = p; // 3 * n_pts for batched initial forward SHT

    // Forward SHT of initial (zeta_in, div_in, phi_in - phi_bar).
    memcpy(init_pack, zeta_in, g_bytes);
    memcpy(init_pack + n_pts, div_in, g_bytes);
    for (size_t i = 0u; i < n_pts; i++) {
        init_pack[2u * n_pts + i] = phi_in[i] - desc->phi_bar;
    }
    bm_gfd_sht_desc sd3 = {.batch = 3u,
                           .l_max = desc->l_max,
                           .n_lat = desc->n_lat,
                           .n_lon = desc->n_lon,
                           .flags = 0u};
    st = bm_cpu_gfd_sht_fwd_range_f32(&sd3, init_pack, ws.z_cur, 0u, 3u, NULL,
                                      NULL, ws.nt);
    if (st != BM_OK) {
        free(mem);
        return st;
    }
    // Enforce zero global mean on zeta and div (exact on S^2).
    ws.z_cur[0] = ws.z_cur[1] = 0.0f;
    ws.d_cur[0] = ws.d_cur[1] = 0.0f;

    // Precompute per-degree hyperdiffusion / semi-implicit factors.
    float damp_half[BM_GFD_MAX_LMAX + 1u];
    float damp_full[BM_GFD_MAX_LMAX + 1u];
    float lap_l[BM_GFD_MAX_LMAX + 1u];
    float si_inv[BM_GFD_MAX_LMAX + 1u];
    const double R = (double)desc->radius;
    const double dt = (double)desc->dt;
    const double nu = (double)desc->hyperdiff_nu;
    const double pbar = (double)desc->phi_bar;
    for (uint32_t l = 0u; l <= desc->l_max; l++) {
        double lap = (double)l * (double)(l + 1u) / (R * R);
        lap_l[l] = (float)lap;
        double hyp = nu * lap * lap;
        damp_half[l] = (nu > 0.0) ? (float)exp(-0.5 * dt * hyp) : 1.0f;
        damp_full[l] = (nu > 0.0) ? (float)exp(-dt * hyp) : 1.0f;
        si_inv[l] = (float)(1.0 / (1.0 + 0.25 * dt * dt * pbar * lap));
    }

    const float dt_f = desc->dt;
    const float hdt = 0.5f * dt_f;
    const float dt6 = dt_f * (1.0f / 6.0f);

    for (uint32_t step = 0u; step < desc->n_steps && st == BM_OK; step++) {
        if (desc->scheme == BM_GFD_SWE_RK4) {
            st = swe_eval_rhs(&ws, ws.z_cur, ws.d_cur, ws.p_cur, ws.kz1, ws.kd1,
                              ws.kp1, 1);
            if (st != BM_OK) break;
            for (uint32_t m = 0u; m <= desc->l_max; m++) {
                uint64_t base = bm_gfd_sht_idx(desc->l_max, m, m);
                for (uint32_t l = m; l <= desc->l_max; l++) {
                    size_t i = (size_t)(base + (l - m)) * 2u;
                    float eh = damp_half[l];
                    for (int q = 0; q < 2; q++) {
                        ws.z_tmp[i + q] = eh * (ws.z_cur[i + q] + hdt * ws.kz1[i + q]);
                        ws.d_tmp[i + q] = eh * (ws.d_cur[i + q] + hdt * ws.kd1[i + q]);
                        ws.p_tmp[i + q] = eh * (ws.p_cur[i + q] + hdt * ws.kp1[i + q]);
                    }
                }
            }
            st = swe_eval_rhs(&ws, ws.z_tmp, ws.d_tmp, ws.p_tmp, ws.kz2, ws.kd2,
                              ws.kp2, 1);
            if (st != BM_OK) break;
            for (uint32_t m = 0u; m <= desc->l_max; m++) {
                uint64_t base = bm_gfd_sht_idx(desc->l_max, m, m);
                for (uint32_t l = m; l <= desc->l_max; l++) {
                    size_t i = (size_t)(base + (l - m)) * 2u;
                    float eh = damp_half[l];
                    for (int q = 0; q < 2; q++) {
                        ws.z_tmp[i + q] = eh * ws.z_cur[i + q] + hdt * ws.kz2[i + q];
                        ws.d_tmp[i + q] = eh * ws.d_cur[i + q] + hdt * ws.kd2[i + q];
                        ws.p_tmp[i + q] = eh * ws.p_cur[i + q] + hdt * ws.kp2[i + q];
                    }
                }
            }
            st = swe_eval_rhs(&ws, ws.z_tmp, ws.d_tmp, ws.p_tmp, ws.kz3, ws.kd3,
                              ws.kp3, 1);
            if (st != BM_OK) break;
            for (uint32_t m = 0u; m <= desc->l_max; m++) {
                uint64_t base = bm_gfd_sht_idx(desc->l_max, m, m);
                for (uint32_t l = m; l <= desc->l_max; l++) {
                    size_t i = (size_t)(base + (l - m)) * 2u;
                    float eh = damp_half[l], ef = damp_full[l];
                    for (int q = 0; q < 2; q++) {
                        ws.z_tmp[i + q] = ef * ws.z_cur[i + q] + dt_f * eh * ws.kz3[i + q];
                        ws.d_tmp[i + q] = ef * ws.d_cur[i + q] + dt_f * eh * ws.kd3[i + q];
                        ws.p_tmp[i + q] = ef * ws.p_cur[i + q] + dt_f * eh * ws.kp3[i + q];
                    }
                }
            }
            st = swe_eval_rhs(&ws, ws.z_tmp, ws.d_tmp, ws.p_tmp, ws.kz4, ws.kd4,
                              ws.kp4, 1);
            if (st != BM_OK) break;
            for (uint32_t m = 0u; m <= desc->l_max; m++) {
                uint64_t base = bm_gfd_sht_idx(desc->l_max, m, m);
                for (uint32_t l = m; l <= desc->l_max; l++) {
                    size_t i = (size_t)(base + (l - m)) * 2u;
                    float eh = damp_half[l], ef = damp_full[l];
                    for (int q = 0; q < 2; q++) {
                        float zn = ef * ws.z_cur[i + q] +
                                   dt6 * (ef * ws.kz1[i + q] +
                                          2.0f * eh * (ws.kz2[i + q] + ws.kz3[i + q]) +
                                          ws.kz4[i + q]);
                        float dn = ef * ws.d_cur[i + q] +
                                   dt6 * (ef * ws.kd1[i + q] +
                                          2.0f * eh * (ws.kd2[i + q] + ws.kd3[i + q]) +
                                          ws.kd4[i + q]);
                        float pn = ef * ws.p_cur[i + q] +
                                   dt6 * (ef * ws.kp1[i + q] +
                                          2.0f * eh * (ws.kp2[i + q] + ws.kp3[i + q]) +
                                          ws.kp4[i + q]);
                        if (!isfinite(zn) || !isfinite(dn) || !isfinite(pn)) {
                            st = BM_ERR_NONFINITE;
                        }
                        ws.z_cur[i + q] = zn;
                        ws.d_cur[i + q] = dn;
                        ws.p_cur[i + q] = pn;
                    }
                }
            }
        } else {
            // Semi-implicit Crank-Nicolson Helmholtz for linear gravity waves
            // + 2-stage Heun predictor-corrector for nonlinear advection.
            st = swe_eval_rhs(&ws, ws.z_cur, ws.d_cur, ws.p_cur, ws.kz1, ws.kd1,
                              ws.kp1, 0);
            if (st != BM_OK) break;
            for (uint32_t m = 0u; m <= desc->l_max; m++) {
                uint64_t base = bm_gfd_sht_idx(desc->l_max, m, m);
                for (uint32_t l = m; l <= desc->l_max; l++) {
                    size_t i = (size_t)(base + (l - m)) * 2u;
                    float lap = lap_l[l];
                    float inv_h = si_inv[l];
                    float ef = damp_full[l];
                    for (int q = 0; q < 2; q++) {
                        float z0 = ws.z_cur[i + q];
                        float d0 = ws.d_cur[i + q];
                        float p0 = ws.p_cur[i + q];
                        float rhs_d =
                            d0 + dt_f * ws.kd1[i + q] +
                            hdt * lap * (2.0f * p0 + dt_f * ws.kp1[i + q] -
                                         hdt * desc->phi_bar * d0);
                        float d1 = rhs_d * inv_h;
                        float p1 =
                            p0 + dt_f * ws.kp1[i + q] - hdt * desc->phi_bar * (d0 + d1);
                        float z1 = z0 + dt_f * ws.kz1[i + q];
                        ws.z_tmp[i + q] = ef * z1;
                        ws.d_tmp[i + q] = ef * d1;
                        ws.p_tmp[i + q] = ef * p1;
                    }
                }
            }
            st = swe_eval_rhs(&ws, ws.z_tmp, ws.d_tmp, ws.p_tmp, ws.kz2, ws.kd2,
                              ws.kp2, 0);
            if (st != BM_OK) break;
            for (uint32_t m = 0u; m <= desc->l_max; m++) {
                uint64_t base = bm_gfd_sht_idx(desc->l_max, m, m);
                for (uint32_t l = m; l <= desc->l_max; l++) {
                    size_t i = (size_t)(base + (l - m)) * 2u;
                    float lap = lap_l[l];
                    float inv_h = si_inv[l];
                    float ef = damp_full[l];
                    for (int q = 0; q < 2; q++) {
                        float z0 = ws.z_cur[i + q];
                        float d0 = ws.d_cur[i + q];
                        float p0 = ws.p_cur[i + q];
                        float nz = 0.5f * (ws.kz1[i + q] + ws.kz2[i + q]);
                        float nd = 0.5f * (ws.kd1[i + q] + ws.kd2[i + q]);
                        float np = 0.5f * (ws.kp1[i + q] + ws.kp2[i + q]);
                        float rhs_d =
                            d0 + dt_f * nd +
                            hdt * lap * (2.0f * p0 + dt_f * np -
                                         hdt * desc->phi_bar * d0);
                        float d_raw = rhs_d * inv_h;
                        float p_raw =
                            p0 + dt_f * np - hdt * desc->phi_bar * (d0 + d_raw);
                        float z_raw = z0 + dt_f * nz;
                        float d1 = ef * d_raw;
                        float p1 = ef * p_raw;
                        float z1 = ef * z_raw;
                        if (!isfinite(z1) || !isfinite(d1) || !isfinite(p1)) {
                            st = BM_ERR_NONFINITE;
                        }
                        ws.z_cur[i + q] = z1;
                        ws.d_cur[i + q] = d1;
                        ws.p_cur[i + q] = p1;
                    }
                }
            }
        }
        ws.z_cur[0] = ws.z_cur[1] = 0.0f;
        ws.d_cur[0] = ws.d_cur[1] = 0.0f;
    }

    if (st == BM_OK) {
        // Transform final (z_cur, d_cur, p_cur) back to physical space.
        st = bm_cpu_gfd_sht_inv_range_f32(&sd3, ws.z_cur, init_pack, 0u, 3u,
                                          NULL, NULL, ws.nt);
    }
    if (st == BM_OK) {
        memcpy(zeta_out, init_pack, g_bytes);
        memcpy(div_out, init_pack + n_pts, g_bytes);
        for (size_t i = 0u; i < n_pts; i++) {
            float ptot = init_pack[2u * n_pts + i] + desc->phi_bar;
            if (!isfinite(ptot)) st = BM_ERR_NONFINITE;
            phi_out[i] = ptot;
        }
    }

    // Reconstruct final physical (u, v) if requested or needed for info.
    if (st == BM_OK && (u_out != NULL || info != NULL)) {
        uint32_t c_leg = ws.nt * 2u;
        if (c_leg > BM_POOL_MAX_CHUNKS) c_leg = BM_POOL_MAX_CHUNKS;
        if (c_leg > desc->l_max + 1u) c_leg = desc->l_max + 1u;
        uint32_t c_lat = ws.nt * 2u;
        if (c_lat > BM_POOL_MAX_CHUNKS) c_lat = BM_POOL_MAX_CHUNKS;
        if (c_lat > n_half) c_lat = n_half;

        swe_inv_job ij = {
            .ws = &ws, .zs = ws.z_cur, .ds = ws.d_cur, .ps = ws.p_cur};
        bm_pool_run(swe_inv_leg_part, &ij, ws.nt, c_leg);
        bm_pool_run(swe_inv_fft_and_flux_part, &ws, ws.nt, c_lat);
        int nf = atomic_load_explicit(&ws.nonfinite, memory_order_relaxed);
        if (nf == 2) st = BM_ERR_MEMORY;
        else if (nf == 1) st = BM_ERR_NONFINITE;

        if (st == BM_OK) {
            const double dphi = GFD_TWO_PI / (double)desc->n_lon;
            double mass = 0.0, energy = 0.0, enst = 0.0, max_spd = 0.0;
            for (uint32_t j = 0u; j < desc->n_lat; j++) {
                const float inv_c = (float)(1.0 / gl->sin_t[j]);
                const double wj = gl->w[j] * dphi;
                const size_t row = (size_t)j * desc->n_lon;
                double rm = 0.0, re = 0.0, rz = 0.0;
                for (uint32_t k = 0u; k < desc->n_lon; k++) {
                    float u = ws.phys_U[row + k] * inv_c;
                    float v = ws.phys_V[row + k] * inv_c;
                    if (!isfinite(u) || !isfinite(v)) st = BM_ERR_NONFINITE;
                    if (u_out != NULL) {
                        u_out[row + k] = u;
                        v_out[row + k] = v;
                    }
                    if (info != NULL) {
                        double ph = (double)phi_out[row + k];
                        double z = (double)zeta_out[row + k];
                        double spd = hypot((double)u, (double)v);
                        if (spd > max_spd) max_spd = spd;
                        rm += ph;
                        re += 0.5 * ph * (spd * spd) + 0.5 * ph * ph;
                        rz += 0.5 * z * z;
                    }
                }
                if (info != NULL) {
                    mass += wj * rm;
                    energy += wj * re;
                    enst += wj * rz;
                }
            }
            if (st == BM_OK && info != NULL) {
                if (!isfinite(mass) || !isfinite(energy) || !isfinite(enst) ||
                    !isfinite(max_spd)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->total_mass = mass;
                    info->total_energy = energy;
                    info->enstrophy = enst;
                    info->max_speed = max_spd;
                    info->gpu_ns = 0.0;
                }
            }
        }
    }

    free(mem);
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 3: 3D Semi-Lagrangian Tricubic Advection (Catmull-Rom + QM Clip)
// ---------------------------------------------------------------------------

static inline int semilag_axis_coord(float x, uint32_t n, bm_gfd_bc bc,
                                     int idx[4], float *t_out)
{
    if (!isfinite(x)) return 0;
    const float nf = (float)n;
    if (bc == BM_GFD_BC_PERIODIC) {
        float r = x - floorf(x / nf) * nf;
        if (!isfinite(r)) return 0;
        if (r < 0.0f) r += nf;
        if (r >= nf) r = 0.0f;
        int i0 = (int)floorf(r);
        if (i0 < 0) i0 = 0;
        if (i0 >= (int)n) i0 = (int)n - 1;
        *t_out = r - (float)i0;
        int im1 = i0 - 1;
        if (im1 < 0) im1 += (int)n;
        int ip1 = i0 + 1;
        if (ip1 >= (int)n) ip1 -= (int)n;
        int ip2 = ip1 + 1;
        if (ip2 >= (int)n) ip2 -= (int)n;
        idx[0] = im1;
        idx[1] = i0;
        idx[2] = ip1;
        idx[3] = ip2;
        return 1;
    }
    float r = x;
    if (r < 0.0f) r = 0.0f;
    if (r > nf - 1.0f) r = nf - 1.0f;
    int i0 = (int)floorf(r);
    if (i0 > (int)n - 2) i0 = (int)n - 2;
    if (i0 < 0) i0 = 0;
    *t_out = r - (float)i0;
    idx[0] = i0 > 0 ? i0 - 1 : 0;
    idx[1] = i0;
    idx[2] = i0 + 1;
    idx[3] = (i0 + 2 < (int)n) ? (i0 + 2) : ((int)n - 1);
    return 1;
}

static inline int trilerp_vel(const float *u, const float *v, const float *w,
                              uint32_t nz, uint32_t ny, uint32_t nx,
                              bm_gfd_bc bc_x, bm_gfd_bc bc_y, bm_gfd_bc bc_z,
                              float x, float y, float z, float *uo, float *vo,
                              float *wo)
{
    int ix[4], iy[4], iz[4];
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    if (!semilag_axis_coord(x, nx, bc_x, ix, &tx) ||
        !semilag_axis_coord(y, ny, bc_y, iy, &ty) ||
        !semilag_axis_coord(z, nz, bc_z, iz, &tz)) {
        return 0;
    }
    const float ox = 1.0f - tx, oy = 1.0f - ty, oz = 1.0f - tz;
    const size_t yx = (size_t)ny * (size_t)nx;
    const size_t z0 = (size_t)iz[1] * yx, z1 = (size_t)iz[2] * yx;
    const size_t y0 = (size_t)iy[1] * nx, y1 = (size_t)iy[2] * nx;
    const size_t x0 = (size_t)ix[1], x1 = (size_t)ix[2];

    const size_t o000 = z0 + y0 + x0, o001 = z0 + y0 + x1;
    const size_t o010 = z0 + y1 + x0, o011 = z0 + y1 + x1;
    const size_t o100 = z1 + y0 + x0, o101 = z1 + y0 + x1;
    const size_t o110 = z1 + y1 + x0, o111 = z1 + y1 + x1;

    const float w000 = oz * oy * ox, w001 = oz * oy * tx;
    const float w010 = oz * ty * ox, w011 = oz * ty * tx;
    const float w100 = tz * oy * ox, w101 = tz * oy * tx;
    const float w110 = tz * ty * ox, w111 = tz * ty * tx;

    float uu = w000 * u[o000] + w001 * u[o001] + w010 * u[o010] +
               w011 * u[o011] + w100 * u[o100] + w101 * u[o101] +
               w110 * u[o110] + w111 * u[o111];
    float vv = w000 * v[o000] + w001 * v[o001] + w010 * v[o010] +
               w011 * v[o011] + w100 * v[o100] + w101 * v[o101] +
               w110 * v[o110] + w111 * v[o111];
    float ww = w000 * w[o000] + w001 * w[o001] + w010 * w[o010] +
               w011 * w[o011] + w100 * w[o100] + w101 * w[o101] +
               w110 * w[o110] + w111 * w[o111];
    if (!isfinite(uu) || !isfinite(vv) || !isfinite(ww)) return 0;
    *uo = uu;
    *vo = vv;
    *wo = ww;
    return 1;
}

static inline void catmull_rom_w(float t, float w[4])
{
    float t2 = t * t;
    float t3 = t2 * t;
    w[0] = -0.5f * t + t2 - 0.5f * t3;
    w[1] = 1.0f - 2.5f * t2 + 1.5f * t3;
    w[2] = 0.5f * t + 2.0f * t2 - 1.5f * t3;
    w[3] = -0.5f * t2 + 0.5f * t3;
}

typedef struct semilag_step_ctx {
    const bm_gfd_semilag_desc *desc;
    const float *q_cur;
    const float *u;
    const float *v;
    const float *w;
    float *q_nxt;
    uint32_t z_start;
    uint32_t z_end;
    int want_stats;
    _Atomic int nonfinite;
    double *min_parts;
    double *max_parts;
    double *sum_parts;
    double *sq_parts;
} semilag_step_ctx;

static void semilag_step_part(void *vctx, uint32_t c, uint32_t chunks)
{
    semilag_step_ctx *ctx = (semilag_step_ctx *)vctx;
    const bm_gfd_semilag_desc *d = ctx->desc;
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const uint32_t z_cnt = ctx->z_end - ctx->z_start;
    const uint32_t rows = z_cnt * ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)rows * c) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)rows * (c + 1u)) / chunks);
    if (r0 >= r1) return;

    const float inv_dx = 1.0f / d->dx;
    const float inv_dy = 1.0f / d->dy;
    const float inv_dz = 1.0f / d->dz;
    const float dt = d->dt;
    const float hdt = 0.5f * dt;
    const int qm = (d->flags & BM_GFD_FLAG_QUASIMONOTONE) != 0u;
    const size_t yx = (size_t)ny * (size_t)nx;

    int bad_nf = 0;
    double lmin = DBL_MAX, lmax = -DBL_MAX, lsum = 0.0, lsq = 0.0;

    for (uint32_t r = r0; r < r1; r++) {
        const uint32_t k = ctx->z_start + r / ny;
        const uint32_t j = r % ny;
        const size_t row_off = (size_t)k * yx + (size_t)j * nx;
        const float *u_row = ctx->u + row_off;
        const float *v_row = ctx->v + row_off;
        const float *w_row = ctx->w + row_off;
        float *out_row = ctx->q_nxt + row_off;

        for (uint32_t i = 0u; i < nx; i++) {
            const float u0 = u_row[i], v0 = v_row[i], w0 = w_row[i];
            if (!isfinite(u0) || !isfinite(v0) || !isfinite(w0)) {
                bad_nf = 1;
                continue;
            }
            const float xa = (float)i, ya = (float)j, za = (float)k;
            // 2-iteration midpoint departure point
            float xm = xa - hdt * u0 * inv_dx;
            float ym = ya - hdt * v0 * inv_dy;
            float zm = za - hdt * w0 * inv_dz;
            float um = 0.0f, vm = 0.0f, wm = 0.0f;
            if (!trilerp_vel(ctx->u, ctx->v, ctx->w, nz, ny, nx, d->bc_x,
                             d->bc_y, d->bc_z, xm, ym, zm, &um, &vm, &wm)) {
                bad_nf = 1;
                continue;
            }
            xm = xa - hdt * um * inv_dx;
            ym = ya - hdt * vm * inv_dy;
            zm = za - hdt * wm * inv_dz;
            if (!trilerp_vel(ctx->u, ctx->v, ctx->w, nz, ny, nx, d->bc_x,
                             d->bc_y, d->bc_z, xm, ym, zm, &um, &vm, &wm)) {
                bad_nf = 1;
                continue;
            }
            float xd = xa - dt * um * inv_dx;
            float yd = ya - dt * vm * inv_dy;
            float zd = za - dt * wm * inv_dz;

            int ix[4], iy[4], iz[4];
            float tx = 0.0f, ty = 0.0f, tz = 0.0f;
            if (!semilag_axis_coord(xd, nx, d->bc_x, ix, &tx) ||
                !semilag_axis_coord(yd, ny, d->bc_y, iy, &ty) ||
                !semilag_axis_coord(zd, nz, d->bc_z, iz, &tz)) {
                bad_nf = 1;
                continue;
            }
            float wx[4], wy[4], wz[4];
            catmull_rom_w(tx, wx);
            catmull_rom_w(ty, wy);
            catmull_rom_w(tz, wz);
            const float32x4_t vwx = vld1q_f32(wx);
            const int contig_x =
                (ix[1] == ix[0] + 1 && ix[2] == ix[1] + 1 && ix[3] == ix[2] + 1);

            float val_z = 0.0f;
            float cmin = FLT_MAX, cmax = -FLT_MAX;
            for (int dz = 0; dz < 4; dz++) {
                const size_t z_off = (size_t)iz[dz] * yx;
                float val_y = 0.0f;
                for (int dy = 0; dy < 4; dy++) {
                    const float *qr = ctx->q_cur + z_off + (size_t)iy[dy] * nx;
                    float32x4_t vq;
                    if (contig_x) {
                        vq = vld1q_f32(qr + ix[0]);
                    } else {
                        float tmp[4] = {qr[ix[0]], qr[ix[1]], qr[ix[2]],
                                        qr[ix[3]]};
                        vq = vld1q_f32(tmp);
                    }
                    float vx = vaddvq_f32(vmulq_f32(vwx, vq));
                    val_y = fmaf(wy[dy], vx, val_y);
                    if (qm && (dz == 1 || dz == 2) && (dy == 1 || dy == 2)) {
                        float q1 = qr[ix[1]], q2 = qr[ix[2]];
                        if (!isfinite(q1) || !isfinite(q2)) bad_nf = 1;
                        if (q1 < cmin) cmin = q1;
                        if (q1 > cmax) cmax = q1;
                        if (q2 < cmin) cmin = q2;
                        if (q2 > cmax) cmax = q2;
                    }
                }
                val_z = fmaf(wz[dz], val_y, val_z);
            }
            // Check finiteness BEFORE Bermejo-Staniforth clamping!
            if (!isfinite(val_z)) {
                bad_nf = 1;
                continue;
            }
            if (qm) {
                if (val_z < cmin) val_z = cmin;
                if (val_z > cmax) val_z = cmax;
            }
            out_row[i] = val_z;
            if (ctx->want_stats) {
                double dv = (double)val_z;
                if (dv < lmin) lmin = dv;
                if (dv > lmax) lmax = dv;
                lsum += dv;
                lsq += dv * dv;
            }
        }
    }

    if (bad_nf) atomic_store_explicit(&ctx->nonfinite, 1, memory_order_relaxed);
    if (ctx->want_stats) {
        ctx->min_parts[c] = lmin;
        ctx->max_parts[c] = lmax;
        ctx->sum_parts[c] = lsum;
        ctx->sq_parts[c] = lsq;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_semilag_step_range_f32(const bm_gfd_semilag_desc *desc,
                                  const float *q_cur, const float *u,
                                  const float *v, const float *w, float *q_nxt,
                                  uint32_t z_start, uint32_t z_end,
                                  int validate_q_slice, double *min_out,
                                  double *max_out, double *sum_out,
                                  double *sq_out, uint32_t threads)
{
    if (z_start >= z_end || z_end > desc->nz) return BM_OK;
    const size_t yx = (size_t)desc->ny * (size_t)desc->nx;
    if (validate_q_slice) {
        const size_t start_i = (size_t)z_start * yx;
        const size_t end_i = (size_t)z_end * yx;
        for (size_t i = start_i; i < end_i; i++) {
            if (!isfinite(q_cur[i]) || !isfinite(u[i]) || !isfinite(v[i]) ||
                !isfinite(w[i])) {
                return BM_ERR_NONFINITE;
            }
        }
    }

    uint32_t nt = threads;
    if (nt == 0u) nt = bm_linalg_parts_for((size_t)(z_end - z_start) * yx * 16u);
    if (nt == 0u) nt = 1u;
    if (nt > BM_GFD_MAX_THREADS) nt = BM_GFD_MAX_THREADS;

    uint32_t rows = (z_end - z_start) * desc->ny;
    uint32_t chunks = nt * 2u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > rows) chunks = rows;
    if (chunks < 1u) chunks = 1u;

    double min_p[BM_POOL_MAX_CHUNKS], max_p[BM_POOL_MAX_CHUNKS];
    double sum_p[BM_POOL_MAX_CHUNKS], sq_p[BM_POOL_MAX_CHUNKS];
    for (uint32_t i = 0u; i < chunks; i++) {
        min_p[i] = DBL_MAX;
        max_p[i] = -DBL_MAX;
        sum_p[i] = 0.0;
        sq_p[i] = 0.0;
    }

    const int want_s = (min_out != NULL);
    semilag_step_ctx ctx = {
        .desc = desc,
        .q_cur = q_cur,
        .u = u,
        .v = v,
        .w = w,
        .q_nxt = q_nxt,
        .z_start = z_start,
        .z_end = z_end,
        .want_stats = want_s,
        .min_parts = min_p,
        .max_parts = max_p,
        .sum_parts = sum_p,
        .sq_parts = sq_p,
    };
    atomic_init(&ctx.nonfinite, 0);
    bm_pool_run(semilag_step_part, &ctx, nt, chunks);
    if (atomic_load_explicit(&ctx.nonfinite, memory_order_relaxed) != 0) {
        return BM_ERR_NONFINITE;
    }
    if (want_s) {
        double mn = DBL_MAX, mx = -DBL_MAX, sm = 0.0, sq = 0.0;
        for (uint32_t i = 0u; i < chunks; i++) {
            if (min_p[i] < mn) mn = min_p[i];
            if (max_p[i] > mx) mx = max_p[i];
            sm += sum_p[i];
            sq += sq_p[i];
        }
        if (!isfinite(mn) || !isfinite(mx) || !isfinite(sm) || !isfinite(sq)) {
            return BM_ERR_NONFINITE;
        }
        *min_out = mn;
        *max_out = mx;
        *sum_out = sm;
        *sq_out = sq;
    }
    return BM_OK;
}

bm_status bm_cpu_gfd_semilag_f32(const bm_gfd_semilag_desc *desc,
                                 const float *q_in, const float *u,
                                 const float *v, const float *w, float *q_out,
                                 const bm_gfd_params *params,
                                 bm_gfd_semilag_info *info)
{
    bm_status st = bm_gfd_semilag_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;
    if (q_in == NULL || u == NULL || v == NULL || w == NULL || q_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = (size_t)desc->nz * (size_t)desc->ny * (size_t)desc->nx;
    const size_t bytes = n * sizeof(float);
    if (ptr_overlap(q_out, bytes, q_in, bytes) ||
        ptr_overlap(q_out, bytes, u, bytes) ||
        ptr_overlap(q_out, bytes, v, bytes) ||
        ptr_overlap(q_out, bytes, w, bytes)) {
        return BM_ERR_ARG;
    }

    // Validate all inputs up front for deterministic NONFINITE detection
    // (including unvisited cells if velocity leaves corners unsampled).
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(q_in[i]) || !isfinite(u[i]) || !isfinite(v[i]) ||
            !isfinite(w[i])) {
            return BM_ERR_NONFINITE;
        }
    }

    uint32_t nt = resolve_threads(params, BM_GFD_MAX_THREADS);
    float *scratch = NULL;
    if (desc->n_steps > 1u) {
        scratch = (float *)malloc(bytes);
        if (scratch == NULL) return BM_ERR_MEMORY;
    }

    double mn = 0.0, mx = 0.0, sm = 0.0, sq = 0.0;
    const float *cur = q_in;
    for (uint32_t s = 0u; s < desc->n_steps; s++) {
        const int is_last = (s + 1u == desc->n_steps);
        float *nxt = is_last ? q_out : (((desc->n_steps - 1u - s) & 1u) ? scratch : q_out);
        st = bm_cpu_gfd_semilag_step_range_f32(
            desc, cur, u, v, w, nxt, 0u, desc->nz, 0,
            (is_last && info != NULL) ? &mn : NULL,
            (is_last && info != NULL) ? &mx : NULL,
            (is_last && info != NULL) ? &sm : NULL,
            (is_last && info != NULL) ? &sq : NULL, nt);
        if (st != BM_OK) break;
        cur = nxt;
    }

    free(scratch);
    if (st == BM_OK && info != NULL) {
        double l2 = sqrt(sq);
        if (!isfinite(l2)) return BM_ERR_NONFINITE;
        info->min_val = mn;
        info->max_val = mx;
        info->sum_val = sm;
        info->l2_norm = l2;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4: 3D Hydrostatic Baroclinic Primitive-Equation Stepper (C-Grid)
// ---------------------------------------------------------------------------

// Precomputes exact Thomas elimination pivots for M = I + r * L_Neumann
// (zero-flux top/bottom BCs):
//   row 0:     (1 + r) x_0 - r x_1 = b_0
//   row k:     -r x_{k-1} + (1 + 2r) x_k - r x_{k+1} = b_k
//   row Nz-1:  -r x_{Nz-2} + (1 + r) x_{Nz-1} = b_{Nz-1}
// Forward sweep: y_0 = b_0 * inv_d[0]; y_k = (b_k + r * y_{k-1}) * inv_d[k]
// Back sweep:    x_{Nz-1} = y_{Nz-1};  x_k = y_k + c_up[k] * x_{k+1}
__attribute__((visibility("hidden"))) void
bm_gfd_baro_thomas_coeffs(uint32_t nz, float r, float *inv_d_out,
                          float *c_up_out)
{
    double rd = (double)r;
    double d0 = 1.0 + rd;
    double id0 = 1.0 / d0;
    inv_d_out[0] = (float)id0;
    double c_prev = rd * id0;
    c_up_out[0] = (float)c_prev;
    for (uint32_t k = 1u; k < nz; k++) {
        double diag = (k + 1u == nz) ? (1.0 + rd) : (1.0 + 2.0 * rd);
        double dk = diag - rd * c_prev;
        double idk = 1.0 / dk;
        inv_d_out[k] = (float)idk;
        c_prev = (k + 1u == nz) ? 0.0 : (rd * idk);
        c_up_out[k] = (float)c_prev;
    }
}

typedef struct baro_hydro_ctx {
    const bm_gfd_baroclinic_desc *desc;
    const float *u;
    const float *v;
    const float *t;
    const float *eta_cur;
    float *eta_nxt;
    float *phi;
    float *w;
    uint32_t y_start;
    uint32_t y_end;
    _Atomic int nonfinite;
} baro_hydro_ctx;

static void baro_hydro_part(void *vctx, uint32_t c, uint32_t chunks)
{
    baro_hydro_ctx *ctx = (baro_hydro_ctx *)vctx;
    const bm_gfd_baroclinic_desc *d = ctx->desc;
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const uint32_t y_cnt = ctx->y_end - ctx->y_start;
    const uint32_t y0 = ctx->y_start + (uint32_t)(((uint64_t)y_cnt * c) / chunks);
    const uint32_t y1 =
        ctx->y_start + (uint32_t)(((uint64_t)y_cnt * (c + 1u)) / chunks);
    if (y0 >= y1) return;

    const size_t yx = (size_t)ny * (size_t)nx;
    const float inv_dx = 1.0f / d->dx;
    const float inv_dy = 1.0f / d->dy;
    const float dz = d->dz;
    const float dt = d->dt;
    const float g = d->gravity;
    const float half_g_a_dz = 0.5f * g * d->alpha_t * dz;
    int bad_nf = 0;

    for (uint32_t j = y0; j < y1; j++) {
        const uint32_t jm = (j == 0u) ? (ny - 1u) : (j - 1u);
        const size_t row = (size_t)j * nx;
        const size_t row_m = (size_t)jm * nx;
        for (uint32_t i = 0u; i < nx; i++) {
            const uint32_t im = (i == 0u) ? (nx - 1u) : (i - 1u);
            // Integrate vertical velocity upward from flat bottom w[nz] = 0.
            // Store interior interface w[k, j, i] = w_{k + 1/2} (so w[nz-1] = 0).
            float w_up = 0.0f;
            for (int kk = (int)nz - 1; kk >= 0; kk--) {
                const size_t z_off = (size_t)kk * yx;
                ctx->w[z_off + row + i] = w_up;
                float div_h =
                    (ctx->u[z_off + row + i] - ctx->u[z_off + row + im]) *
                        inv_dx +
                    (ctx->v[z_off + row + i] - ctx->v[z_off + row_m + i]) *
                        inv_dy;
                w_up = fmaf(-dz, div_h, w_up);
            }
            // Exact forward-backward free surface update: d(eta)/dt = w_{-1/2}
            float en = fmaf(dt, w_up, ctx->eta_cur[row + i]);
            if (!isfinite(en)) bad_nf = 1;
            ctx->eta_nxt[row + i] = en;

            // Downward hydrostatic geopotential using updated eta_nxt:
            // phi[0] = g*eta_nxt - 0.5*g*alpha_t*dz * T[0]
            // phi[k] = phi[k-1] - 0.5*g*alpha_t*dz * (T[k-1] + T[k])
            float t_prev = ctx->t[row + i];
            float p_cur = fmaf(-half_g_a_dz, t_prev, g * en);
            if (!isfinite(p_cur)) bad_nf = 1;
            ctx->phi[row + i] = p_cur;
            for (uint32_t k = 1u; k < nz; k++) {
                const size_t z_off = (size_t)k * yx;
                float tk = ctx->t[z_off + row + i];
                p_cur = fmaf(-half_g_a_dz, t_prev + tk, p_cur);
                if (!isfinite(p_cur)) bad_nf = 1;
                ctx->phi[z_off + row + i] = p_cur;
                t_prev = tk;
            }
        }
    }
    if (bad_nf) atomic_store_explicit(&ctx->nonfinite, 1, memory_order_relaxed);
}

typedef struct baro_adv_ctx {
    const bm_gfd_baroclinic_desc *desc;
    const float *u;
    const float *v;
    const float *t;
    const float *phi;
    const float *w;
    const float *eta_nxt;
    float *u_nxt;
    float *v_nxt;
    float *t_nxt;
    const float *inv_du, *c_up_u;
    const float *inv_dt, *c_up_t;
    float r_u, r_t;
    uint32_t y_start;
    uint32_t y_end;
    int want_stats;
    _Atomic int nonfinite;
    double *ke_parts;
    double *tsum_parts;
    double *mspd_parts;
    double *meta_parts;
} baro_adv_ctx;

static void baro_adv_thomas_part(void *vctx, uint32_t c, uint32_t chunks)
{
    baro_adv_ctx *ctx = (baro_adv_ctx *)vctx;
    const bm_gfd_baroclinic_desc *d = ctx->desc;
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const uint32_t y_cnt = ctx->y_end - ctx->y_start;
    const uint32_t y0 = ctx->y_start + (uint32_t)(((uint64_t)y_cnt * c) / chunks);
    const uint32_t y1 =
        ctx->y_start + (uint32_t)(((uint64_t)y_cnt * (c + 1u)) / chunks);
    if (y0 >= y1) return;

    const size_t yx = (size_t)ny * (size_t)nx;
    const float dt = d->dt;
    const float inv_dx = 1.0f / d->dx;
    const float inv_dy = 1.0f / d->dy;
    const float inv_dz = 1.0f / d->dz;
    const float inv_dx2 = inv_dx * inv_dx;
    const float inv_dy2 = inv_dy * inv_dy;
    const float nu_h = d->nu_h;
    const int linear = (d->flags & BM_GFD_FLAG_BARO_LINEAR) != 0u;
    const int do_th_u = (ctx->r_u > 0.0f);
    const int do_th_t = (ctx->r_t > 0.0f);
    const float y_mid = 0.5f * (float)(ny - 1u);

    float col_u[BM_GFD_MAX_BARO_NZ];
    float col_v[BM_GFD_MAX_BARO_NZ];
    float col_t[BM_GFD_MAX_BARO_NZ];

    int bad_nf = 0;
    double l_ke = 0.0, l_tsum = 0.0, l_mspd = 0.0, l_meta = 0.0;

    for (uint32_t j = y0; j < y1; j++) {
        const uint32_t jm = (j == 0u) ? (ny - 1u) : (j - 1u);
        const uint32_t jp = (j + 1u == ny) ? 0u : (j + 1u);
        const size_t rj = (size_t)j * nx;
        const size_t rjm = (size_t)jm * nx;
        const size_t rjp = (size_t)jp * nx;
        const float f_u = d->f0 + d->beta * ((float)j - y_mid) * d->dy;
        const float f_v = d->f0 + d->beta * ((float)j + 0.5f - y_mid) * d->dy;

        for (uint32_t i = 0u; i < nx; i++) {
            const uint32_t im = (i == 0u) ? (nx - 1u) : (i - 1u);
            const uint32_t ip = (i + 1u == nx) ? 0u : (i + 1u);
            if (ctx->want_stats) {
                double ae = fabs((double)ctx->eta_nxt[rj + i]);
                if (ae > l_meta) l_meta = ae;
            }

            float yu = 0.0f, yv = 0.0f, yt = 0.0f;
            for (uint32_t k = 0u; k < nz; k++) {
                const size_t zk = (size_t)k * yx;
                const float uc = ctx->u[zk + rj + i];
                const float ul = ctx->u[zk + rj + im];
                const float ur = ctx->u[zk + rj + ip];
                const float ud = ctx->u[zk + rjm + i];
                const float uu = ctx->u[zk + rjp + i];

                const float vc = ctx->v[zk + rj + i];
                const float vl = ctx->v[zk + rj + im];
                const float vr = ctx->v[zk + rj + ip];
                const float vd = ctx->v[zk + rjm + i];
                const float vu = ctx->v[zk + rjp + i];

                const float tc = ctx->t[zk + rj + i];
                const float tl = ctx->t[zk + rj + im];
                const float tr = ctx->t[zk + rj + ip];
                const float td = ctx->t[zk + rjm + i];
                const float tu = ctx->t[zk + rjp + i];

                const float pc = ctx->phi[zk + rj + i];
                const float pr = ctx->phi[zk + rj + ip];
                const float pu = ctx->phi[zk + rjp + i];

                // C-grid Coriolis averages (scaled per term to avoid 4x sum overflow):
                // v_bar at u(i+1/2, j) = 0.25 * (v(i, j-1/2) + v(i+1, j-1/2) + v(i, j+1/2) + v(i+1, j+1/2))
                const float v_at_u = 0.25f * vd +
                                     0.25f * ctx->v[zk + rjm + ip] +
                                     0.25f * vc + 0.25f * vr;
                // u_bar at v(i, j+1/2) = 0.25 * (u(i-1/2, j) + u(i+1/2, j) + u(i-1/2, j+1) + u(i+1/2, j+1))
                const float u_at_v = 0.25f * ul + 0.25f * uc +
                                     0.25f * ctx->u[zk + rjp + im] +
                                     0.25f * uu;

                // Pressure gradient + Coriolis + horizontal Laplacian diffusion
                float du = f_u * v_at_u - (pr - pc) * inv_dx;
                float dv = -f_v * u_at_v - (pu - pc) * inv_dy;
                if (nu_h > 0.0f) {
                    du += nu_h * (((ur - uc) + (ul - uc)) * inv_dx2 +
                                  ((uu - uc) + (ud - uc)) * inv_dy2);
                    dv += nu_h * (((vr - vc) + (vl - vc)) * inv_dx2 +
                                  ((vu - vc) + (vd - vc)) * inv_dy2);
                }

                if (!linear) {
                    du -= uc * (ur - ul) * (0.5f * inv_dx) +
                          v_at_u * (uu - ud) * (0.5f * inv_dy);
                    dv -= u_at_v * (vr - vl) * (0.5f * inv_dx) +
                          vc * (vu - vd) * (0.5f * inv_dy);
                }

                // Conservative flux-form tracer update (exact telescopic sum!)
                float fx_r = -nu_h * (tr - tc) * inv_dx;
                float fx_l = -nu_h * (tc - tl) * inv_dx;
                float fy_u = -nu_h * (tu - tc) * inv_dy;
                float fy_d = -nu_h * (tc - td) * inv_dy;
                float fz_top = 0.0f, fz_bot = 0.0f;
                if (!linear) {
                    fx_r += uc * 0.5f * (tc + tr);
                    fx_l += ul * 0.5f * (tl + tc);
                    fy_u += vc * 0.5f * (tc + tu);
                    fy_d += vd * 0.5f * (td + tc);
                    if (k > 0u) {
                        const size_t zkm = (size_t)(k - 1u) * yx;
                        float w_top = ctx->w[zkm + rj + i];
                        fz_top = w_top * 0.5f * (ctx->t[zkm + rj + i] + tc);
                    }
                    if (k + 1u < nz) {
                        const size_t zkp = (size_t)(k + 1u) * yx;
                        float w_bot = ctx->w[zk + rj + i];
                        fz_bot = w_bot * 0.5f * (tc + ctx->t[zkp + rj + i]);
                    }
                }
                float dt_rhs = -(fx_r - fx_l) * inv_dx -
                               (fy_u - fy_d) * inv_dy +
                               (fz_bot - fz_top) * inv_dz;

                float u_exp = fmaf(dt, du, uc);
                float v_exp = fmaf(dt, dv, vc);
                float t_exp = fmaf(dt, dt_rhs, tc);

                if (do_th_u) {
                    yu = (u_exp + ctx->r_u * yu) * ctx->inv_du[k];
                    yv = (v_exp + ctx->r_u * yv) * ctx->inv_du[k];
                    col_u[k] = yu;
                    col_v[k] = yv;
                } else {
                    col_u[k] = u_exp;
                    col_v[k] = v_exp;
                }
                if (do_th_t) {
                    yt = (t_exp + ctx->r_t * yt) * ctx->inv_dt[k];
                    col_t[k] = yt;
                } else {
                    col_t[k] = t_exp;
                }
            }

            // Thomas backward substitution + write out to 3D arrays.
            if (do_th_u) {
                for (int kk = (int)nz - 2; kk >= 0; kk--) {
                    col_u[kk] = fmaf(ctx->c_up_u[kk], col_u[kk + 1], col_u[kk]);
                    col_v[kk] = fmaf(ctx->c_up_u[kk], col_v[kk + 1], col_v[kk]);
                }
            }
            if (do_th_t) {
                for (int kk = (int)nz - 2; kk >= 0; kk--) {
                    col_t[kk] = fmaf(ctx->c_up_t[kk], col_t[kk + 1], col_t[kk]);
                }
            }

            for (uint32_t k = 0u; k < nz; k++) {
                const size_t idx = (size_t)k * yx + rj + i;
                float uo = col_u[k], vo = col_v[k], to = col_t[k];
                if (!isfinite(uo) || !isfinite(vo) || !isfinite(to)) bad_nf = 1;
                ctx->u_nxt[idx] = uo;
                ctx->v_nxt[idx] = vo;
                ctx->t_nxt[idx] = to;
                if (ctx->want_stats) {
                    double du = (double)uo, dv = (double)vo;
                    double sp = hypot(du, dv);
                    if (sp > l_mspd) l_mspd = sp;
                    l_ke += 0.5 * (du * du + dv * dv);
                    l_tsum += (double)to;
                }
            }
        }
    }

    if (bad_nf) atomic_store_explicit(&ctx->nonfinite, 1, memory_order_relaxed);
    if (ctx->want_stats) {
        ctx->ke_parts[c] = l_ke;
        ctx->tsum_parts[c] = l_tsum;
        ctx->mspd_parts[c] = l_mspd;
        ctx->meta_parts[c] = l_meta;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_baro_hydro_range_f32(const bm_gfd_baroclinic_desc *desc,
                                const float *u, const float *v, const float *t,
                                const float *eta_cur, float *eta_nxt,
                                float *phi, float *w, uint32_t y_start,
                                uint32_t y_end, uint32_t threads)
{
    if (y_start >= y_end || y_end > desc->ny) return BM_OK;
    uint32_t nt = threads;
    if (nt == 0u) {
        nt = bm_linalg_parts_for((size_t)desc->nz * (size_t)(y_end - y_start) *
                                 (size_t)desc->nx * 16u);
    }
    if (nt == 0u) nt = 1u;
    if (nt > BM_GFD_MAX_THREADS) nt = BM_GFD_MAX_THREADS;
    uint32_t chunks = nt * 2u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > y_end - y_start) chunks = y_end - y_start;
    if (chunks < 1u) chunks = 1u;

    baro_hydro_ctx ctx = {.desc = desc,
                          .u = u,
                          .v = v,
                          .t = t,
                          .eta_cur = eta_cur,
                          .eta_nxt = eta_nxt,
                          .phi = phi,
                          .w = w,
                          .y_start = y_start,
                          .y_end = y_end};
    atomic_init(&ctx.nonfinite, 0);
    bm_pool_run(baro_hydro_part, &ctx, nt, chunks);
    return atomic_load_explicit(&ctx.nonfinite, memory_order_relaxed)
               ? BM_ERR_NONFINITE
               : BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_baro_adv_thomas_range_f32(
    const bm_gfd_baroclinic_desc *desc, const float *u, const float *v,
    const float *t, const float *phi, const float *w, const float *eta_nxt,
    float *u_nxt, float *v_nxt, float *t_nxt, uint32_t y_start, uint32_t y_end,
    double *ke_out, double *tsum_out, double *mspd_out, double *meta_out,
    uint32_t threads)
{
    if (y_start >= y_end || y_end > desc->ny) return BM_OK;
    float inv_du[BM_GFD_MAX_BARO_NZ], c_up_u[BM_GFD_MAX_BARO_NZ];
    float inv_dt[BM_GFD_MAX_BARO_NZ], c_up_t[BM_GFD_MAX_BARO_NZ];
    const double dz_d = (double)desc->dz;
    const float r_u =
        (desc->nu_v > 0.0f)
            ? (float)(((double)desc->dt * (double)desc->nu_v) / (dz_d * dz_d))
            : 0.0f;
    const float r_t =
        (desc->kappa_v > 0.0f)
            ? (float)(((double)desc->dt * (double)desc->kappa_v) /
                      (dz_d * dz_d))
            : 0.0f;
    if (!isfinite(r_u) || !isfinite(r_t)) return BM_ERR_NONFINITE;
    if (r_u > 0.0f) bm_gfd_baro_thomas_coeffs(desc->nz, r_u, inv_du, c_up_u);
    if (r_t > 0.0f) bm_gfd_baro_thomas_coeffs(desc->nz, r_t, inv_dt, c_up_t);

    uint32_t nt = threads;
    if (nt == 0u) {
        nt = bm_linalg_parts_for((size_t)desc->nz * (size_t)(y_end - y_start) *
                                 (size_t)desc->nx * 24u);
    }
    if (nt == 0u) nt = 1u;
    if (nt > BM_GFD_MAX_THREADS) nt = BM_GFD_MAX_THREADS;
    uint32_t chunks = nt * 2u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > y_end - y_start) chunks = y_end - y_start;
    if (chunks < 1u) chunks = 1u;

    double ke_p[BM_POOL_MAX_CHUNKS], ts_p[BM_POOL_MAX_CHUNKS];
    double ms_p[BM_POOL_MAX_CHUNKS], me_p[BM_POOL_MAX_CHUNKS];
    memset(ke_p, 0, sizeof ke_p);
    memset(ts_p, 0, sizeof ts_p);
    memset(ms_p, 0, sizeof ms_p);
    memset(me_p, 0, sizeof me_p);

    const int want_s = (ke_out != NULL);
    baro_adv_ctx ctx = {.desc = desc,
                        .u = u,
                        .v = v,
                        .t = t,
                        .phi = phi,
                        .w = w,
                        .eta_nxt = eta_nxt,
                        .u_nxt = u_nxt,
                        .v_nxt = v_nxt,
                        .t_nxt = t_nxt,
                        .inv_du = inv_du,
                        .c_up_u = c_up_u,
                        .inv_dt = inv_dt,
                        .c_up_t = c_up_t,
                        .r_u = r_u,
                        .r_t = r_t,
                        .y_start = y_start,
                        .y_end = y_end,
                        .want_stats = want_s,
                        .ke_parts = ke_p,
                        .tsum_parts = ts_p,
                        .mspd_parts = ms_p,
                        .meta_parts = me_p};
    atomic_init(&ctx.nonfinite, 0);
    bm_pool_run(baro_adv_thomas_part, &ctx, nt, chunks);
    if (atomic_load_explicit(&ctx.nonfinite, memory_order_relaxed) != 0) {
        return BM_ERR_NONFINITE;
    }
    if (want_s) {
        double ke = 0.0, ts = 0.0, ms = 0.0, me = 0.0;
        for (uint32_t i = 0u; i < chunks; i++) {
            ke += ke_p[i];
            ts += ts_p[i];
            if (ms_p[i] > ms) ms = ms_p[i];
            if (me_p[i] > me) me = me_p[i];
        }
        if (!isfinite(ke) || !isfinite(ts) || !isfinite(ms) || !isfinite(me)) {
            return BM_ERR_NONFINITE;
        }
        *ke_out = ke;
        *tsum_out = ts;
        *mspd_out = ms;
        *meta_out = me;
    }
    return BM_OK;
}

bm_status bm_cpu_gfd_baroclinic_step_f32(
    const bm_gfd_baroclinic_desc *desc, const float *u_in, const float *v_in,
    const float *t_in, const float *eta_in, float *u_out, float *v_out,
    float *t_out, float *eta_out, const bm_gfd_params *params,
    bm_gfd_baroclinic_info *info)
{
    bm_status st = bm_gfd_baroclinic_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;
    if (u_in == NULL || v_in == NULL || t_in == NULL || eta_in == NULL ||
        u_out == NULL || v_out == NULL || t_out == NULL || eta_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n2 = (size_t)desc->ny * (size_t)desc->nx;
    const size_t n3 = (size_t)desc->nz * n2;
    const size_t b3 = n3 * sizeof(float);
    const size_t b2 = n2 * sizeof(float);

    const void *ins[4] = {u_in, v_in, t_in, eta_in};
    const size_t ib[4] = {b3, b3, b3, b2};
    void *outs[4] = {u_out, v_out, t_out, eta_out};
    const size_t ob[4] = {b3, b3, b3, b2};
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (ptr_overlap(outs[i], ob[i], outs[j], ob[j])) return BM_ERR_ARG;
        }
        for (int j = 0; j < 4; j++) {
            if (ptr_overlap(outs[i], ob[i], ins[j], ib[j])) return BM_ERR_ARG;
        }
    }

    for (size_t i = 0u; i < n3; i++) {
        if (!isfinite(u_in[i]) || !isfinite(v_in[i]) || !isfinite(t_in[i])) {
            return BM_ERR_NONFINITE;
        }
    }
    for (size_t i = 0u; i < n2; i++) {
        if (!isfinite(eta_in[i])) return BM_ERR_NONFINITE;
    }

    const size_t ws_f =
        2u * n3 + (desc->n_steps > 1u ? (3u * n3 + n2) : 0u);
    float *mem = (float *)malloc(ws_f * sizeof(float));
    if (mem == NULL) return BM_ERR_MEMORY;

    float *phi = mem;
    float *w = phi + n3;
    float *u_sc = (desc->n_steps > 1u) ? (w + n3) : NULL;
    float *v_sc = (desc->n_steps > 1u) ? (u_sc + n3) : NULL;
    float *t_sc = (desc->n_steps > 1u) ? (v_sc + n3) : NULL;
    float *e_sc = (desc->n_steps > 1u) ? (t_sc + n3) : NULL;

    uint32_t nt = resolve_threads(params, BM_GFD_MAX_THREADS);
    const float *uc = u_in, *vc = v_in, *tc = t_in, *ec = eta_in;
    double ke = 0.0, tsum = 0.0, mspd = 0.0, meta = 0.0;

    for (uint32_t s = 0u; s < desc->n_steps; s++) {
        const int is_last = (s + 1u == desc->n_steps);
        const int use_sc = (!is_last && (((desc->n_steps - 1u - s) & 1u) != 0u));
        float *un = use_sc ? u_sc : u_out;
        float *vn = use_sc ? v_sc : v_out;
        float *tn = use_sc ? t_sc : t_out;
        float *en = use_sc ? e_sc : eta_out;

        st = bm_cpu_gfd_baro_hydro_range_f32(desc, uc, vc, tc, ec, en, phi, w,
                                             0u, desc->ny, nt);
        if (st != BM_OK) break;
        st = bm_cpu_gfd_baro_adv_thomas_range_f32(
            desc, uc, vc, tc, phi, w, en, un, vn, tn, 0u, desc->ny,
            (is_last && info != NULL) ? &ke : NULL,
            (is_last && info != NULL) ? &tsum : NULL,
            (is_last && info != NULL) ? &mspd : NULL,
            (is_last && info != NULL) ? &meta : NULL, nt);
        if (st != BM_OK) break;
        uc = un;
        vc = vn;
        tc = tn;
        ec = en;
    }

    free(mem);
    if (st == BM_OK && info != NULL) {
        const double dvol =
            (double)desc->dx * (double)desc->dy * (double)desc->dz;
        double ke_v = ke * dvol;
        if (!isfinite(ke_v) || !isfinite(tsum) || !isfinite(mspd) ||
            !isfinite(meta)) {
            return BM_ERR_NONFINITE;
        }
        info->kinetic_energy = ke_v;
        info->tracer_sum = tsum;
        info->max_speed = mspd;
        info->max_abs_eta = meta;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 5: Massive Parallel Local Ensemble Transform Kalman Filter (LETKF)
// ---------------------------------------------------------------------------

static inline float gfd_hypot_f32(float a, float b)
{
    float aa = fabsf(a), bb = fabsf(b);
    if (aa < bb) {
        float t = aa;
        aa = bb;
        bb = t;
    }
    if (aa == 0.0f) return 0.0f;
    float r = bb / aa;
    return aa * sqrtf(1.0f + r * r);
}

// Pure baremetal NEON symmetric eigensolver for K x K (K <= 64) in float32:
// scaled Householder tridiagonalization (tred2) + implicit QL with Wilkinson
// shift (tql2). Overwrites A's diagonal with eigenvalues lam and Ut with
// orthonormal eigenvectors stored row-major (row j = eigenvector u_j).
static void sym_eig_tred2_tql2_f32(uint32_t K, float *A, float *Ut)
{
    float d[BM_GFD_MAX_LETKF_K];
    float e[BM_GFD_MAX_LETKF_K];
    float p_vec[BM_GFD_MAX_LETKF_K];
    float beta[BM_GFD_MAX_LETKF_K];
    float Q[BM_GFD_MAX_LETKF_K * BM_GFD_MAX_LETKF_K];

    // 1. Scale A by max_abs to prevent overflow/underflow across [1e-35, 1e18].
    float scale = 0.0f;
    for (uint32_t i = 0u; i < K * K; i++) {
        float av = fabsf(A[i]);
        if (av > scale) scale = av;
    }
    if (scale == 0.0f) {
        for (uint32_t i = 0u; i < K; i++) {
            memset(Ut + (size_t)i * K, 0, (size_t)K * sizeof(float));
            Ut[(size_t)i * K + i] = 1.0f;
            A[(size_t)i * K + i] = 0.0f;
        }
        return;
    }
    {
        const float32x4_t vs = vdupq_n_f32(scale);
        uint32_t n2 = K * K, idx = 0u;
        for (; idx + 4u <= n2; idx += 4u) {
            vst1q_f32(A + idx, vdivq_f32(vld1q_f32(A + idx), vs));
        }
        for (; idx < n2; idx++) A[idx] /= scale;
    }

    // 2. Householder tridiagonalization: A -> T = (d, e), vectors in lower A.
    memset(beta, 0, (size_t)K * sizeof(float));
    e[0] = 0.0f;
    for (uint32_t i = K - 1u; i >= 1u; i--) {
        const uint32_t l = i - 1u;
        float *Ai = A + (size_t)i * K;
        if (l == 0u) {
            e[1] = Ai[0];
            beta[1] = 0.0f;
            break;
        }
        float h = 0.0f;
        {
            float32x4_t vh = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= i; j += 4u) {
                float32x4_t x = vld1q_f32(Ai + j);
                vh = vfmaq_f32(vh, x, x);
            }
            h = vaddvq_f32(vh);
            for (; j < i; j++) h = fmaf(Ai[j], Ai[j], h);
        }
        if (h <= 1e-30f) {
            e[i] = Ai[l];
            beta[i] = 0.0f;
            continue;
        }
        const float f = Ai[l];
        const float g = (f >= 0.0f) ? -sqrtf(h) : sqrtf(h);
        e[i] = g;
        h -= f * g;
        Ai[l] = f - g;
        const float inv_h = 1.0f / h;
        beta[i] = inv_h;

        // p_vec[0..l] = inv_h * A[0..l, 0..l] * v[0..l]
        for (uint32_t r = 0u; r < i; r++) {
            const float *Ar = A + (size_t)r * K;
            float32x4_t vs = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= i; j += 4u) {
                vs = vfmaq_f32(vs, vld1q_f32(Ar + j), vld1q_f32(Ai + j));
            }
            float s = vaddvq_f32(vs);
            for (; j < i; j++) s = fmaf(Ar[j], Ai[j], s);
            p_vec[r] = s * inv_h;
        }

        // k_sc = 0.5 * inv_h * dot(v, p_vec); p_vec -= k_sc * v
        float vp = 0.0f;
        {
            float32x4_t vs = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= i; j += 4u) {
                vs = vfmaq_f32(vs, vld1q_f32(Ai + j), vld1q_f32(p_vec + j));
            }
            vp = vaddvq_f32(vs);
            for (; j < i; j++) vp = fmaf(Ai[j], p_vec[j], vp);
        }
        const float k_sc = 0.5f * inv_h * vp;
        {
            const float32x4_t vk = vdupq_n_f32(k_sc);
            uint32_t j = 0u;
            for (; j + 4u <= i; j += 4u) {
                vst1q_f32(p_vec + j,
                          vfmsq_f32(vld1q_f32(p_vec + j), vk, vld1q_f32(Ai + j)));
            }
            for (; j < i; j++) p_vec[j] = fmaf(-k_sc, Ai[j], p_vec[j]);
        }

        // Symmetric rank-2 update A[r, c] -= v[r]*q[c] + q[r]*v[c]
        for (uint32_t r = 0u; r < i; r++) {
            const float vr = Ai[r], qr = p_vec[r];
            float *Ar = A + (size_t)r * K;
            const float32x4_t vvr = vdupq_n_f32(vr);
            const float32x4_t vqr = vdupq_n_f32(qr);
            uint32_t j = 0u;
            for (; j + 4u <= i; j += 4u) {
                float32x4_t a = vld1q_f32(Ar + j);
                a = vfmsq_f32(a, vvr, vld1q_f32(p_vec + j));
                a = vfmsq_f32(a, vqr, vld1q_f32(Ai + j));
                vst1q_f32(Ar + j, a);
            }
            for (; j < i; j++) Ar[j] -= vr * p_vec[j] + qr * Ai[j];
        }
    }
    for (uint32_t r = 0u; r < K; r++) d[r] = A[(size_t)r * K + r];

    // 3. Accumulate Q_h = H_{K-1} * ... * H_2 into Q[K][K] (row-major).
    memset(Q, 0, (size_t)K * K * sizeof(float));
    for (uint32_t r = 0u; r < K; r++) Q[(size_t)r * K + r] = 1.0f;
    for (uint32_t i = 2u; i < K; i++) {
        const float inv_h = beta[i];
        if (inv_h == 0.0f) continue;
        const float *vi = A + (size_t)i * K;
        // w[c] = inv_h * sum_{r=0..i-1} vi[r] * Q[r, c] for c = 0..i-1
        memset(p_vec, 0, (size_t)i * sizeof(float));
        for (uint32_t r = 0u; r < i; r++) {
            const float vr = vi[r] * inv_h;
            const float *Qr = Q + (size_t)r * K;
            const float32x4_t vvr = vdupq_n_f32(vr);
            uint32_t j = 0u;
            for (; j + 4u <= i; j += 4u) {
                vst1q_f32(p_vec + j,
                          vfmaq_f32(vld1q_f32(p_vec + j), vvr, vld1q_f32(Qr + j)));
            }
            for (; j < i; j++) p_vec[j] = fmaf(vr, Qr[j], p_vec[j]);
        }
        // Q[r, c] -= vi[r] * w[c]
        for (uint32_t r = 0u; r < i; r++) {
            const float vr = vi[r];
            float *Qr = Q + (size_t)r * K;
            const float32x4_t vvr = vdupq_n_f32(vr);
            uint32_t j = 0u;
            for (; j + 4u <= i; j += 4u) {
                vst1q_f32(Qr + j,
                          vfmsq_f32(vld1q_f32(Qr + j), vvr, vld1q_f32(p_vec + j)));
            }
            for (; j < i; j++) Qr[j] = fmaf(-vr, p_vec[j], Qr[j]);
        }
    }

    // Transpose Q -> Ut so each eigenvector is a contiguous row of Ut
    // (stride-1 4-wide NEON Givens rotations in tql2!).
    for (uint32_t r = 0u; r < K; r++) {
        for (uint32_t c = 0u; c < K; c++) {
            Ut[(size_t)c * K + r] = Q[(size_t)r * K + c];
        }
    }

    // 4. Implicit QL with Wilkinson shift on tridiagonal (d, e).
    for (uint32_t i = 1u; i < K; i++) e[i - 1u] = e[i];
    e[K - 1u] = 0.0f;

    for (uint32_t l = 0u; l < K; l++) {
        uint32_t iter = 0u;
        for (;;) {
            uint32_t m = l;
            while (m + 1u < K) {
                float dd = fabsf(d[m]) + fabsf(d[m + 1u]);
                if (fabsf(e[m]) <= 1.1920929e-7f * dd) break;
                m++;
            }
            if (m == l) break;
            if (++iter > 50u) break;

            float g = (d[l + 1u] - d[l]) / (2.0f * e[l]);
            float r = gfd_hypot_f32(g, 1.0f);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0f) ? r : -r));
            float s = 1.0f, c = 1.0f, p = 0.0f;
            int broke = 0;
            for (int ii = (int)m - 1; ii >= (int)l; ii--) {
                const uint32_t i = (uint32_t)ii;
                float f = s * e[i];
                float b = c * e[i];
                r = gfd_hypot_f32(f, g);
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

                // Contiguous 4-wide NEON Givens rotation on rows i and i+1 of Ut
                float *U0 = Ut + (size_t)i * K;
                float *U1 = Ut + (size_t)(i + 1u) * K;
                const float32x4_t vc = vdupq_n_f32(c);
                const float32x4_t vs = vdupq_n_f32(s);
                uint32_t j = 0u;
                for (; j + 4u <= K; j += 4u) {
                    float32x4_t u0 = vld1q_f32(U0 + j);
                    float32x4_t u1 = vld1q_f32(U1 + j);
                    vst1q_f32(U1 + j, vfmaq_f32(vmulq_f32(vc, u1), vs, u0));
                    vst1q_f32(U0 + j, vfmsq_f32(vmulq_f32(vc, u0), vs, u1));
                }
                for (; j < K; j++) {
                    float u0 = U0[j], u1 = U1[j];
                    U1[j] = s * u0 + c * u1;
                    U0[j] = c * u0 - s * u1;
                }
            }
            if (broke) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0f;
        }
    }

    for (uint32_t i = 0u; i < K; i++) A[(size_t)i * K + i] = d[i] * scale;
}

typedef struct letkf_ctx {
    const bm_gfd_letkf_desc *desc;
    const float *xb_in;
    const float *yb_in;
    const float *y_obs;
    const float *r_var;
    const float *obs_dist;
    float *xa_out;
    float *xa_mean_out;
    uint32_t g_start;
    uint32_t g_end;
    int want_stats;
    _Atomic int err_flags; // bit0 = NONFINITE, bit1 = RANGE
    double *bg_var_parts;
    double *an_var_parts;
    double *maxabs_parts;
} letkf_ctx;

static void letkf_part(void *vctx, uint32_t c, uint32_t chunks)
{
    letkf_ctx *ctx = (letkf_ctx *)vctx;
    const bm_gfd_letkf_desc *d = ctx->desc;
    const uint32_t K = d->k_ens;
    const uint32_t S = d->n_state;
    const uint32_t O = d->n_obs;
    const uint32_t g_cnt = ctx->g_end - ctx->g_start;
    const uint32_t g0 =
        ctx->g_start + (uint32_t)(((uint64_t)g_cnt * c) / chunks);
    const uint32_t g1 =
        ctx->g_start + (uint32_t)(((uint64_t)g_cnt * (c + 1u)) / chunks);
    if (g0 >= g1) return;

    const float inv_K = 1.0f / (float)K;
    const float km1 = (float)(K - 1u);
    const float diag_reg = km1 / d->inflation;
    const float inv_loc =
        (ctx->obs_dist != NULL && d->loc_radius > 0.0f) ? (1.0f / d->loc_radius)
                                                        : 0.0f;

    float A[BM_GFD_MAX_LETKF_K * BM_GFD_MAX_LETKF_K];
    float Ut[BM_GFD_MAX_LETKF_K * BM_GFD_MAX_LETKF_K]; // rows are eigenvectors u_j
    float Wa[BM_GFD_MAX_LETKF_K * BM_GFD_MAX_LETKF_K];
    float yp[BM_GFD_MAX_LETKF_K];
    float c_inn[BM_GFD_MAX_LETKF_K];
    float w_mean[BM_GFD_MAX_LETKF_K];
    float inv_lam[BM_GFD_MAX_LETKF_K];
    float sqrt_lam[BM_GFD_MAX_LETKF_K];
    float xp[BM_GFD_MAX_LETKF_K];

    int loc_ef = 0;
    double l_bg = 0.0, l_an = 0.0, l_ma = 0.0;

    for (uint32_t g = g0; g < g1; g++) {
        // Strict NONFINITE > RANGE validation for column g across all inputs.
        int col_ef = 0;
        const float *xb_g = ctx->xb_in + (size_t)g * S * K;
        const float *yb_g = ctx->yb_in + (size_t)g * O * K;
        const float *yo_g = ctx->y_obs + (size_t)g * O;
        const float *rv_g = ctx->r_var + (size_t)g * O;
        const float *od_g =
            (ctx->obs_dist != NULL) ? (ctx->obs_dist + (size_t)g * O) : NULL;

        for (size_t i = 0u; i < (size_t)S * K; i++) {
            if (!isfinite(xb_g[i])) col_ef |= 1;
        }
        for (uint32_t o = 0u; o < O; o++) {
            float yo = yo_g[o], rv = rv_g[o];
            if (!isfinite(yo) || !isfinite(rv)) {
                col_ef |= 1;
            } else if (rv <= 0.0f) {
                col_ef |= 2;
            }
            if (od_g != NULL) {
                float dd = od_g[o];
                if (!isfinite(dd)) col_ef |= 1;
                else if (dd < 0.0f) col_ef |= 2;
            }
            const float *ybo = yb_g + (size_t)o * K;
            for (uint32_t k = 0u; k < K; k++) {
                if (!isfinite(ybo[k])) col_ef |= 1;
            }
        }
        if (col_ef != 0) {
            loc_ef |= col_ef;
            if ((loc_ef & 1) != 0) break;
            continue;
        }

        // Form A = ((K - 1) / inflation) * I + Y_b'^T R_loc^{-1} Y_b'
        // and c_inn = Y_b'^T R_loc^{-1} (y_o - y_b_mean)
        memset(A, 0, (size_t)K * K * sizeof(float));
        memset(c_inn, 0, (size_t)K * sizeof(float));
        for (uint32_t k = 0u; k < K; k++) A[(size_t)k * K + k] = diag_reg;

        for (uint32_t o = 0u; o < O; o++) {
            float rho = 1.0f;
            if (od_g != NULL) {
                rho = bm_gfd_gaspari_cohn_f32(od_g[o] * inv_loc);
                if (rho == 0.0f) continue;
            }
            const float r_inv = rho / rv_g[o];
            if (!isfinite(r_inv)) {
                loc_ef |= 1;
                break;
            }
            const float *ybo = yb_g + (size_t)o * K;
            float ymean = 0.0f;
            for (uint32_t k = 0u; k < K; k++) ymean += ybo[k];
            ymean *= inv_K;
            const float innov = (yo_g[o] - ymean) * r_inv;
            for (uint32_t k = 0u; k < K; k++) {
                yp[k] = ybo[k] - ymean;
                c_inn[k] = fmaf(yp[k], innov, c_inn[k]);
            }
            // Upper-triangle 4-row-blocked NEON rank-1 symmetric update
            uint32_t p = 0u;
            for (; p + 4u <= K; p += 4u) {
                const float32x4_t w0 = vdupq_n_f32(r_inv * yp[p + 0u]);
                const float32x4_t w1 = vdupq_n_f32(r_inv * yp[p + 1u]);
                const float32x4_t w2 = vdupq_n_f32(r_inv * yp[p + 2u]);
                const float32x4_t w3 = vdupq_n_f32(r_inv * yp[p + 3u]);
                float *A0 = A + (size_t)(p + 0u) * K;
                float *A1 = A + (size_t)(p + 1u) * K;
                float *A2 = A + (size_t)(p + 2u) * K;
                float *A3 = A + (size_t)(p + 3u) * K;
                uint32_t q = p;
                for (; q + 4u <= K; q += 4u) {
                    float32x4_t yv = vld1q_f32(yp + q);
                    vst1q_f32(A0 + q, vfmaq_f32(vld1q_f32(A0 + q), w0, yv));
                    vst1q_f32(A1 + q, vfmaq_f32(vld1q_f32(A1 + q), w1, yv));
                    vst1q_f32(A2 + q, vfmaq_f32(vld1q_f32(A2 + q), w2, yv));
                    vst1q_f32(A3 + q, vfmaq_f32(vld1q_f32(A3 + q), w3, yv));
                }
                for (; q < K; q++) {
                    float yq = yp[q];
                    A0[q] = fmaf(r_inv * yp[p + 0u], yq, A0[q]);
                    A1[q] = fmaf(r_inv * yp[p + 1u], yq, A1[q]);
                    A2[q] = fmaf(r_inv * yp[p + 2u], yq, A2[q]);
                    A3[q] = fmaf(r_inv * yp[p + 3u], yq, A3[q]);
                }
            }
            for (; p < K; p++) {
                const float wp = r_inv * yp[p];
                float *Ap = A + (size_t)p * K;
                for (uint32_t q = p; q < K; q++) Ap[q] = fmaf(wp, yp[q], Ap[q]);
            }
        }
        if ((loc_ef & 1) != 0) break;

        // Mirror strict upper triangle of A to lower triangle once.
        for (uint32_t p = 0u; p < K; p++) {
            for (uint32_t q = p + 1u; q < K; q++) {
                A[(size_t)q * K + p] = A[(size_t)p * K + q];
            }
        }

        // Check A and c_inn finiteness before eigensolve
        int bad_a = 0;
        for (size_t i = 0u; i < (size_t)K * K; i++) {
            if (!isfinite(A[i])) {
                bad_a = 1;
                break;
            }
        }
        for (uint32_t k = 0u; k < K && !bad_a; k++) {
            if (!isfinite(c_inn[k])) bad_a = 1;
        }
        if (bad_a) {
            loc_ef |= 1;
            break;
        }

        // Exact symmetric Householder tred2 + implicit QL tql2 eigensolver:
        // A = U * diag(lam) * U^T, Ut rows are eigenvectors u_j.
        sym_eig_tred2_tql2_f32(K, A, Ut);

        for (uint32_t j = 0u; j < K; j++) {
            float lam = A[(size_t)j * K + j];
            if (!isfinite(lam) || lam <= 0.0f) {
                bad_a = 1;
                break;
            }
            float sl = sqrtf(km1 / lam);
            if (!isfinite(sl)) {
                bad_a = 1;
                break;
            }
            inv_lam[j] = lam;
            sqrt_lam[j] = sl;
        }
        if (bad_a) {
            loc_ef |= 1;
            break;
        }

        // w_mean = U * diag(1/lam) * (U^T * c_inn)
        float tmp_c[BM_GFD_MAX_LETKF_K];
        for (uint32_t j = 0u; j < K; j++) {
            const float *uj = Ut + (size_t)j * K;
            float32x4_t vd = vdupq_n_f32(0.0f);
            uint32_t i = 0u;
            for (; i + 4u <= K; i += 4u) {
                vd = vfmaq_f32(vd, vld1q_f32(uj + i), vld1q_f32(c_inn + i));
            }
            float dot = vaddvq_f32(vd);
            for (; i < K; i++) dot = fmaf(uj[i], c_inn[i], dot);
            tmp_c[j] = dot / inv_lam[j];
            if (!isfinite(tmp_c[j])) {
                bad_a = 1;
                break;
            }
        }
        if (bad_a) {
            loc_ef |= 1;
            break;
        }
        memset(w_mean, 0, (size_t)K * sizeof(float));
        for (uint32_t j = 0u; j < K; j++) {
            const float *uj = Ut + (size_t)j * K;
            const float tc = tmp_c[j];
            const float32x4_t vtc = vdupq_n_f32(tc);
            uint32_t i = 0u;
            for (; i + 4u <= K; i += 4u) {
                vst1q_f32(w_mean + i,
                          vfmaq_f32(vld1q_f32(w_mean + i), vtc, vld1q_f32(uj + i)));
            }
            for (; i < K; i++) w_mean[i] = fmaf(tc, uj[i], w_mean[i]);
        }

        // Wa = U * diag(sqrt((K-1)/lam)) * U^T (upper triangle 4-row NEON + mirror)
        memset(Wa, 0, (size_t)K * K * sizeof(float));
        for (uint32_t j = 0u; j < K; j++) {
            const float *uj = Ut + (size_t)j * K;
            const float sl = sqrt_lam[j];
            uint32_t p = 0u;
            for (; p + 4u <= K; p += 4u) {
                const float32x4_t w0 = vdupq_n_f32(sl * uj[p + 0u]);
                const float32x4_t w1 = vdupq_n_f32(sl * uj[p + 1u]);
                const float32x4_t w2 = vdupq_n_f32(sl * uj[p + 2u]);
                const float32x4_t w3 = vdupq_n_f32(sl * uj[p + 3u]);
                float *W0 = Wa + (size_t)(p + 0u) * K;
                float *W1 = Wa + (size_t)(p + 1u) * K;
                float *W2 = Wa + (size_t)(p + 2u) * K;
                float *W3 = Wa + (size_t)(p + 3u) * K;
                uint32_t q = p;
                for (; q + 4u <= K; q += 4u) {
                    float32x4_t uv = vld1q_f32(uj + q);
                    vst1q_f32(W0 + q, vfmaq_f32(vld1q_f32(W0 + q), w0, uv));
                    vst1q_f32(W1 + q, vfmaq_f32(vld1q_f32(W1 + q), w1, uv));
                    vst1q_f32(W2 + q, vfmaq_f32(vld1q_f32(W2 + q), w2, uv));
                    vst1q_f32(W3 + q, vfmaq_f32(vld1q_f32(W3 + q), w3, uv));
                }
                for (; q < K; q++) {
                    float uq = uj[q];
                    W0[q] = fmaf(sl * uj[p + 0u], uq, W0[q]);
                    W1[q] = fmaf(sl * uj[p + 1u], uq, W1[q]);
                    W2[q] = fmaf(sl * uj[p + 2u], uq, W2[q]);
                    W3[q] = fmaf(sl * uj[p + 3u], uq, W3[q]);
                }
            }
            for (; p < K; p++) {
                const float wp = sl * uj[p];
                float *Wp = Wa + (size_t)p * K;
                for (uint32_t q = p; q < K; q++) Wp[q] = fmaf(wp, uj[q], Wp[q]);
            }
        }
        for (uint32_t p = 0u; p < K; p++) {
            for (uint32_t q = p + 1u; q < K; q++) {
                Wa[(size_t)q * K + p] = Wa[(size_t)p * K + q];
            }
        }
        // Project Wa rows to exact zero-sum (Wa * 1 = 0) so X_a' * 1 = 0
        // holds identically to machine precision.
        for (uint32_t p = 0u; p < K; p++) {
            float *Wp = Wa + (size_t)p * K;
            float rm = 0.0f;
            for (uint32_t q = 0u; q < K; q++) rm += Wp[q];
            rm *= inv_K;
            for (uint32_t q = 0u; q < K; q++) Wp[q] -= rm;
        }

        // Update ensemble: Xa = xb_mean + Xb' * (w_mean * 1^T + Wa)
        float *xa_g = ctx->xa_out + (size_t)g * S * K;
        float *xam_g =
            (ctx->xa_mean_out != NULL) ? (ctx->xa_mean_out + (size_t)g * S)
                                       : NULL;
        double col_bg = 0.0, col_an = 0.0;
        for (uint32_t s = 0u; s < S; s++) {
            const float *xbs = xb_g + (size_t)s * K;
            float *xas = xa_g + (size_t)s * K;
            float xm = 0.0f;
            for (uint32_t k = 0u; k < K; k++) xm += xbs[k];
            xm *= inv_K;
            double bg_s2 = 0.0;
            float xa_m = xm;
            for (uint32_t k = 0u; k < K; k++) {
                float dx = xbs[k] - xm;
                xp[k] = dx;
                xa_m = fmaf(dx, w_mean[k], xa_m);
                if (ctx->want_stats) bg_s2 += (double)dx * (double)dx;
            }
            if (!isfinite(xa_m)) bad_a = 1;
            if (xam_g != NULL) xam_g[s] = xa_m;
            if (ctx->want_stats) col_bg += bg_s2 / (double)(K - 1u);

            // xas[q] = xa_m + sum_p xp[p] * Wa[p, q]
            for (uint32_t q = 0u; q < K; q++) xas[q] = xa_m;
            for (uint32_t p = 0u; p < K; p++) {
                const float xpp = xp[p];
                const float *Wp = Wa + (size_t)p * K;
                const float32x4_t vxp = vdupq_n_f32(xpp);
                uint32_t q = 0u;
                for (; q + 4u <= K; q += 4u) {
                    vst1q_f32(xas + q,
                              vfmaq_f32(vld1q_f32(xas + q), vxp, vld1q_f32(Wp + q)));
                }
                for (; q < K; q++) xas[q] = fmaf(xpp, Wp[q], xas[q]);
            }
            double an_s2 = 0.0;
            for (uint32_t q = 0u; q < K; q++) {
                float v = xas[q];
                if (!isfinite(v)) bad_a = 1;
                if (ctx->want_stats) {
                    double dv = (double)v - (double)xa_m;
                    an_s2 += dv * dv;
                    if (fabs((double)v) > l_ma) l_ma = fabs((double)v);
                }
            }
            if (ctx->want_stats) col_an += an_s2 / (double)(K - 1u);
        }
        if (bad_a) {
            loc_ef |= 1;
            break;
        }
        if (ctx->want_stats) {
            l_bg += col_bg;
            l_an += col_an;
        }
    }

    if (loc_ef != 0) {
        atomic_fetch_or_explicit(&ctx->err_flags, loc_ef, memory_order_relaxed);
    }
    if (ctx->want_stats) {
        ctx->bg_var_parts[c] = l_bg;
        ctx->an_var_parts[c] = l_an;
        ctx->maxabs_parts[c] = l_ma;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_letkf_range_f32(const bm_gfd_letkf_desc *desc, const float *xb_in,
                           const float *yb_in, const float *y_obs,
                           const float *r_var, const float *obs_dist,
                           float *xa_out, float *xa_mean_out, uint32_t g_start,
                           uint32_t g_end, double *bg_var_sum_out,
                           double *an_var_sum_out, double *max_abs_out,
                           uint32_t threads)
{
    if (g_start >= g_end || g_end > desc->n_grid) return BM_OK;
    if (obs_dist != NULL && desc->loc_radius <= 0.0f) return BM_ERR_ARG;

    const uint32_t g_cnt = g_end - g_start;
    uint32_t nt = threads;
    if (nt == 0u) {
        nt = bm_linalg_parts_for((size_t)g_cnt * (size_t)desc->n_obs *
                                 (size_t)desc->k_ens * 8u);
    }
    if (nt == 0u) nt = 1u;
    if (nt > BM_GFD_MAX_THREADS) nt = BM_GFD_MAX_THREADS;
    uint32_t chunks = nt * 4u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > g_cnt) chunks = g_cnt;
    if (chunks < 1u) chunks = 1u;

    double bg_p[BM_POOL_MAX_CHUNKS], an_p[BM_POOL_MAX_CHUNKS];
    double ma_p[BM_POOL_MAX_CHUNKS];
    memset(bg_p, 0, sizeof bg_p);
    memset(an_p, 0, sizeof an_p);
    memset(ma_p, 0, sizeof ma_p);

    const int want_s = (bg_var_sum_out != NULL);
    letkf_ctx ctx = {.desc = desc,
                     .xb_in = xb_in,
                     .yb_in = yb_in,
                     .y_obs = y_obs,
                     .r_var = r_var,
                     .obs_dist = obs_dist,
                     .xa_out = xa_out,
                     .xa_mean_out = xa_mean_out,
                     .g_start = g_start,
                     .g_end = g_end,
                     .want_stats = want_s,
                     .bg_var_parts = bg_p,
                     .an_var_parts = an_p,
                     .maxabs_parts = ma_p};
    atomic_init(&ctx.err_flags, 0);
    bm_pool_run(letkf_part, &ctx, nt, chunks);

    int ef = atomic_load_explicit(&ctx.err_flags, memory_order_relaxed);
    if ((ef & 1) != 0) return BM_ERR_NONFINITE;
    if ((ef & 2) != 0) return BM_ERR_RANGE;

    if (want_s) {
        double bg = 0.0, an = 0.0, ma = 0.0;
        for (uint32_t i = 0u; i < chunks; i++) {
            bg += bg_p[i];
            an += an_p[i];
            if (ma_p[i] > ma) ma = ma_p[i];
        }
        if (!isfinite(bg) || !isfinite(an) || !isfinite(ma)) {
            return BM_ERR_NONFINITE;
        }
        *bg_var_sum_out = bg;
        *an_var_sum_out = an;
        *max_abs_out = ma;
    }
    return BM_OK;
}

bm_status bm_cpu_gfd_letkf_f32(const bm_gfd_letkf_desc *desc,
                               const float *xb_in, const float *yb_in,
                               const float *y_obs, const float *r_var,
                               const float *obs_dist, float *xa_out,
                               float *xa_mean_out, const bm_gfd_params *params,
                               bm_gfd_letkf_info *info)
{
    bm_status st = bm_gfd_letkf_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;
    if (xb_in == NULL || yb_in == NULL || y_obs == NULL || r_var == NULL ||
        xa_out == NULL) {
        return BM_ERR_ARG;
    }
    if (obs_dist != NULL && desc->loc_radius <= 0.0f) return BM_ERR_ARG;

    const size_t xb_b = (size_t)desc->n_grid * (size_t)desc->n_state *
                        (size_t)desc->k_ens * sizeof(float);
    const size_t yb_b = (size_t)desc->n_grid * (size_t)desc->n_obs *
                        (size_t)desc->k_ens * sizeof(float);
    const size_t yo_b =
        (size_t)desc->n_grid * (size_t)desc->n_obs * sizeof(float);
    const size_t xm_b =
        (size_t)desc->n_grid * (size_t)desc->n_state * sizeof(float);

    const void *ins[5] = {xb_in, yb_in, y_obs, r_var, obs_dist};
    const size_t ib[5] = {xb_b, yb_b, yo_b, yo_b, obs_dist != NULL ? yo_b : 0u};
    void *outs[2] = {xa_out, xa_mean_out};
    const size_t ob[2] = {xb_b, xa_mean_out != NULL ? xm_b : 0u};
    for (int i = 0; i < 2; i++) {
        if (outs[i] == NULL) continue;
        for (int j = i + 1; j < 2; j++) {
            if (outs[j] != NULL && ptr_overlap(outs[i], ob[i], outs[j], ob[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int j = 0; j < 5; j++) {
            if (ins[j] != NULL && ptr_overlap(outs[i], ob[i], ins[j], ib[j])) {
                return BM_ERR_ARG;
            }
        }
    }

    uint32_t nt = resolve_threads(params, BM_GFD_MAX_THREADS);
    double bg = 0.0, an = 0.0, ma = 0.0;
    st = bm_cpu_gfd_letkf_range_f32(desc, xb_in, yb_in, y_obs, r_var, obs_dist,
                                    xa_out, xa_mean_out, 0u, desc->n_grid,
                                    info != NULL ? &bg : NULL,
                                    info != NULL ? &an : NULL,
                                    info != NULL ? &ma : NULL, nt);
    if (st == BM_OK && info != NULL) {
        info->mean_bg_var = bg / (double)desc->n_grid;
        info->mean_an_var = an / (double)desc->n_grid;
        info->max_abs_state = ma;
        info->gpu_ns = 0.0;
    }
    return st;
}
