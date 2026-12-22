// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/terrain.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON geospatial terrain and DEM hydrology engine.
// Emits zero SVE instructions outside streaming mode and makes zero Apple
// compute framework calls.

#define TER_HIDDEN __attribute__((visibility("hidden")))
#define TER_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define TER_ST_NONFINITE 1u
#define TER_ST_RANGE 2u
#define TER_PI 3.14159265358979323846264338327950288
#define TER_TWO_PI 6.28318530717958647692528676655900577
#define TER_HALF_PI 1.57079632679489661923132169163975144
#define TER_DEG2RAD (TER_PI / 180.0)
#define TER_RAD2DEG (180.0 / TER_PI)
#define TER_PI_F 3.14159265358979323846f
#define TER_TWO_PI_F 6.28318530717958647692f
#define TER_HALF_PI_F 1.57079632679489661923f
#define TER_DEG2RAD_F 0.01745329251994329577f
#define TER_RAD2DEG_F 57.2957795130823208768f

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch (pthread_key_t cleanup)
// ---------------------------------------------------------------------------

static pthread_once_t g_ter_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_ter_pcores = 1u;

static void detect_ter_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_TERRAIN_MAX_THREADS) cores = BM_TERRAIN_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_ter_pcores = cores;
}

TER_HIDDEN uint32_t bm_terrain_pcores(void)
{
    pthread_once(&g_ter_pcores_once, detect_ter_pcores);
    return g_ter_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_terrain_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define TER_TLS_SLOTS 12u

typedef struct ter_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} ter_tls_slot;

typedef struct ter_tls_pool {
    ter_tls_slot slots[TER_TLS_SLOTS];
} ter_tls_pool;

static pthread_once_t g_ter_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_ter_tls_key;

static void ter_tls_destroy(void *p)
{
    ter_tls_pool *tp = (ter_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < TER_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void ter_tls_key_init(void)
{
    pthread_key_create(&g_ter_tls_key, ter_tls_destroy);
}

static void *ter_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_ter_tls_once, ter_tls_key_init);
        ter_tls_pool *tp = (ter_tls_pool *)pthread_getspecific(g_ter_tls_key);
        if (tp == NULL) {
            tp = (ter_tls_pool *)calloc(1u, sizeof(ter_tls_pool));
            if (tp != NULL) pthread_setspecific(g_ter_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < TER_TLS_SLOTS; i++) {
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

static void ter_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < TER_TLS_SLOTS) {
        ter_tls_pool *tp = (ter_tls_pool *)pthread_getspecific(g_ter_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap & Overflow/FTZ-Safe Arithmetic Helpers
// ---------------------------------------------------------------------------

typedef struct ter_ptr_range {
    const void *ptr;
    size_t len;
} ter_ptr_range;

static inline int ptr_ranges_overlap(ter_ptr_range a, ter_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const ter_ptr_range *outs, size_t n_outs,
                              const ter_ptr_range *ins, size_t n_ins)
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
    if ((fl & TER_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & TER_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline float hypot_safe_f(float a, float b)
{
    float aa = fabsf(a), bb = fabsf(b);
    float m = aa > bb ? aa : bb;
    if (m == 0.0f) return 0.0f;
    if (!isfinite(m)) return m;
    float ra = a / m, rb = b / m;
    return m * sqrtf(ra * ra + rb * rb);
}

typedef struct ter_ssq {
    double sc;
    double ss;
} ter_ssq;

static inline ter_ssq ssq_add_d(ter_ssq q, double x)
{
    double ax = fabs(x);
    if (ax == 0.0 || !isfinite(ax)) return q;
    if (q.sc == 0.0) {
        q.sc = ax;
        q.ss = 1.0;
        return q;
    }
    if (ax <= q.sc) {
        double r = ax / q.sc;
        q.ss += r * r;
    } else {
        double r = q.sc / ax;
        q.ss = q.ss * (r * r) + 1.0;
        q.sc = ax;
    }
    return q;
}

static inline ter_ssq ssq_merge_d(ter_ssq a, ter_ssq b)
{
    if (a.sc == 0.0) return b;
    if (b.sc == 0.0) return a;
    if (a.sc >= b.sc) {
        double r = b.sc / a.sc;
        a.ss += b.ss * (r * r);
        return a;
    }
    double r = a.sc / b.sc;
    b.ss += a.ss * (r * r);
    return b;
}

static inline double ssq_rms_d(ter_ssq q, size_t n)
{
    if (n == 0u || q.sc == 0.0) return 0.0;
    return q.sc * sqrt(q.ss / (double)n);
}

// ---------------------------------------------------------------------------
// Default Parameter Constructors & Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_terrain_geodesic_params bm_terrain_geodesic_params_default(uint32_t m,
                                                              uint32_t n)
{
    bm_terrain_geodesic_params p;
    memset(&p, 0, sizeof p);
    p.m = m;
    p.n = n;
    p.kind = BM_TERRAIN_GEOD_WGS84;
    p.semi_major = BM_TERRAIN_WGS84_A;
    p.flattening = BM_TERRAIN_WGS84_F;
    p.max_iters = 64u;
    return p;
}

bm_terrain_morph_params bm_terrain_morph_params_default(uint32_t height,
                                                        uint32_t width,
                                                        float cell_x,
                                                        float cell_y)
{
    bm_terrain_morph_params p;
    memset(&p, 0, sizeof p);
    p.height = height;
    p.width = width;
    p.cell_x = cell_x;
    p.cell_y = cell_y;
    p.z_factor = 1.0f;
    p.sun_azimuth_deg = 315.0f;
    p.sun_altitude_deg = 45.0f;
    p.multidir_hillshade = 0u;
    return p;
}

bm_terrain_fill_params bm_terrain_fill_params_default(uint32_t height,
                                                      uint32_t width)
{
    bm_terrain_fill_params p;
    memset(&p, 0, sizeof p);
    p.height = height;
    p.width = width;
    p.epsilon = 0.0f;
    p.max_sweeps = 0u;
    return p;
}

bm_terrain_flow_params bm_terrain_flow_params_default(uint32_t height,
                                                      uint32_t width,
                                                      float cell_x,
                                                      float cell_y)
{
    bm_terrain_flow_params p;
    memset(&p, 0, sizeof p);
    p.height = height;
    p.width = width;
    p.cell_x = cell_x;
    p.cell_y = cell_y;
    p.kind = BM_TERRAIN_FLOW_D8;
    p.min_slope = 1.0e-4f;
    return p;
}

bm_terrain_viewshed_params bm_terrain_viewshed_params_default(
    uint32_t height, uint32_t width, uint32_t n_observers, float cell_x,
    float cell_y)
{
    bm_terrain_viewshed_params p;
    memset(&p, 0, sizeof p);
    p.height = height;
    p.width = width;
    p.n_observers = n_observers;
    p.cell_x = cell_x;
    p.cell_y = cell_y;
    p.target_height_agl = 0.0f;
    p.earth_radius = (float)BM_TERRAIN_WGS84_R_MEAN;
    p.refraction_coeff = 0.13f;
    p.use_curvature = 1u;
    p.view_mode = BM_TERRAIN_VIEW_CUMULATIVE;
    return p;
}

bm_terrain_pip_params bm_terrain_pip_params_default(uint32_t n_points,
                                                    uint32_t n_polys,
                                                    uint32_t n_rings,
                                                    uint32_t n_verts)
{
    bm_terrain_pip_params p;
    memset(&p, 0, sizeof p);
    p.n_points = n_points;
    p.n_polys = n_polys;
    p.n_rings = n_rings;
    p.n_verts = n_verts;
    p.rule = BM_TERRAIN_PIP_NONZERO;
    p.boundary_inside = 1u;
    return p;
}

bm_status bm_terrain_geodesic_params_check(const bm_terrain_geodesic_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->semi_major) || !isfinite(p->flattening)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u ||
        (p->kind != BM_TERRAIN_GEOD_WGS84 &&
         p->kind != BM_TERRAIN_GEOD_HAVERSINE)) {
        return BM_ERR_ARG;
    }
    if (p->m == 0u || p->n == 0u || p->threads > BM_TERRAIN_MAX_THREADS ||
        p->max_iters > 256u) {
        return BM_ERR_RANGE;
    }
    if (p->semi_major <= 0.0 || p->flattening < 0.0 || p->flattening >= 0.5) {
        return BM_ERR_RANGE;
    }
    uint64_t pairs = (uint64_t)p->m * (uint64_t)p->n;
    if (pairs > ((uint64_t)UINT32_MAX / 4ull)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_terrain_morph_params_check(const bm_terrain_morph_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->cell_x) || !isfinite(p->cell_y) ||
        !isfinite(p->z_factor) || !isfinite(p->sun_azimuth_deg) ||
        !isfinite(p->sun_altitude_deg)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->multidir_hillshade > 1u) return BM_ERR_ARG;
    if (p->height < 3u || p->width < 3u ||
        p->height > BM_TERRAIN_MAX_DEM_AXIS ||
        p->width > BM_TERRAIN_MAX_DEM_AXIS ||
        p->threads > BM_TERRAIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->cell_x <= 0.0f || p->cell_y <= 0.0f || p->z_factor <= 0.0f ||
        p->sun_altitude_deg < 0.0f || p->sun_altitude_deg > 90.0f) {
        return BM_ERR_RANGE;
    }
    uint64_t cells = (uint64_t)p->height * (uint64_t)p->width;
    if (cells > ((uint64_t)UINT32_MAX / 4ull)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_terrain_fill_params_check(const bm_terrain_fill_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->epsilon)) return BM_ERR_NONFINITE;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->height < 3u || p->width < 3u ||
        p->height > BM_TERRAIN_MAX_DEM_AXIS ||
        p->width > BM_TERRAIN_MAX_DEM_AXIS || p->epsilon < 0.0f ||
        p->max_sweeps > 1000000u || p->threads > BM_TERRAIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint64_t cells = (uint64_t)p->height * (uint64_t)p->width;
    if (cells > ((uint64_t)UINT32_MAX / 4ull)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_terrain_flow_params_check(const bm_terrain_flow_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->cell_x) || !isfinite(p->cell_y) ||
        !isfinite(p->min_slope)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u ||
        (p->kind != BM_TERRAIN_FLOW_D8 && p->kind != BM_TERRAIN_FLOW_DINF)) {
        return BM_ERR_ARG;
    }
    if (p->height < 3u || p->width < 3u ||
        p->height > BM_TERRAIN_MAX_DEM_AXIS ||
        p->width > BM_TERRAIN_MAX_DEM_AXIS || p->cell_x <= 0.0f ||
        p->cell_y <= 0.0f || p->min_slope <= 0.0f ||
        p->threads > BM_TERRAIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint64_t cells = (uint64_t)p->height * (uint64_t)p->width;
    if (cells > ((uint64_t)UINT32_MAX / 4ull)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_terrain_viewshed_params_check(const bm_terrain_viewshed_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->cell_x) || !isfinite(p->cell_y) ||
        !isfinite(p->target_height_agl) || !isfinite(p->earth_radius) ||
        !isfinite(p->refraction_coeff)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->use_curvature > 1u ||
        (p->view_mode != BM_TERRAIN_VIEW_CUMULATIVE &&
         p->view_mode != BM_TERRAIN_VIEW_PER_OBSERVER)) {
        return BM_ERR_ARG;
    }
    if (p->height < 2u || p->width < 2u ||
        p->height > BM_TERRAIN_MAX_DEM_AXIS ||
        p->width > BM_TERRAIN_MAX_DEM_AXIS || p->n_observers == 0u ||
        p->n_observers > BM_TERRAIN_MAX_VIEWSHED_OBS || p->cell_x <= 0.0f ||
        p->cell_y <= 0.0f || p->target_height_agl < 0.0f ||
        p->refraction_coeff < -1.0f || p->refraction_coeff > 1.0f ||
        p->threads > BM_TERRAIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->use_curvature != 0u ? (p->earth_radius <= 0.0f)
                               : (p->earth_radius < 0.0f)) {
        return BM_ERR_RANGE;
    }
    uint64_t layers =
        p->view_mode == BM_TERRAIN_VIEW_PER_OBSERVER ? p->n_observers : 1ull;
    uint64_t out_cells = layers * (uint64_t)p->height * (uint64_t)p->width;
    if (out_cells > ((uint64_t)UINT32_MAX / 4ull)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_terrain_pip_params_check(const bm_terrain_pip_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->boundary_inside > 1u ||
        (p->rule != BM_TERRAIN_PIP_NONZERO &&
         p->rule != BM_TERRAIN_PIP_EVEN_ODD)) {
        return BM_ERR_ARG;
    }
    if (p->n_points == 0u || p->n_polys == 0u || p->n_rings < p->n_polys ||
        (uint64_t)p->n_verts < 3ull * (uint64_t)p->n_rings ||
        p->threads > BM_TERRAIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)p->n_points > ((uint64_t)UINT32_MAX / 8ull) ||
        (uint64_t)p->n_verts > ((uint64_t)UINT32_MAX / 8ull)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. Exact WGS84 Ellipsoidal Geodesic Inverse Distance & Azimuth Matrix
// ---------------------------------------------------------------------------

typedef struct ter_geod_pt {
    double lat_deg;
    double lon_deg;
    double U;
    double sinU;
    double cosU;
    float lat_rad_f;
    float lon_rad_f;
    float U_f;
    float sinU_f;
    float cosU_f;
} ter_geod_pt;

static inline double wrap_deg_180(double d)
{
    double r = remainder(d, 360.0);
    if (r <= -180.0) r += 360.0;
    if (r > 180.0) r -= 360.0;
    return r;
}

static inline double wrap_az_360(double deg)
{
    double r = fmod(deg, 360.0);
    if (r < 0.0) r += 360.0;
    if (r >= 360.0) r = 0.0;
    return r;
}

static inline double karney_A1(double eps)
{
    double e2 = eps * eps;
    return (1.0 + e2 * (0.25 + e2 * (1.0 / 64.0 + e2 * (1.0 / 256.0)))) /
           (1.0 - eps);
}

static inline double karney_delta_I1(double eps, double sig12, double sig_sum)
{
    double e2 = eps * eps, e3 = e2 * eps, e4 = e2 * e2, e5 = e4 * eps;
    double c1 = -0.5 * eps + (3.0 / 16.0) * e3 - (1.0 / 32.0) * e5;
    double c2 = -(1.0 / 16.0) * e2 + (1.0 / 32.0) * e4;
    double c3 = -(1.0 / 48.0) * e3 + (3.0 / 256.0) * e5;
    double c4 = -(5.0 / 512.0) * e4;
    return 2.0 * (c1 * sin(sig12) * cos(sig_sum) +
                  c2 * sin(2.0 * sig12) * cos(2.0 * sig_sum) +
                  c3 * sin(3.0 * sig12) * cos(3.0 * sig_sum) +
                  c4 * sin(4.0 * sig12) * cos(4.0 * sig_sum));
}

static inline double karney_I3(double eps, double n3, double sig12,
                               double sig_sum)
{
    double e2 = eps * eps, e3 = e2 * eps;
    double n2 = n3 * n3;
    double A3 = 1.0 - (0.5 - 0.5 * n3) * eps -
                (0.25 + 0.125 * n3 - 0.375 * n2) * e2 -
                ((1.0 / 16.0) + (3.0 / 16.0) * n3 + (1.0 / 16.0) * n2) * e3;
    double c1 = (0.25 - 0.25 * n3) * eps + (0.125 - 0.125 * n2) * e2 +
                ((3.0 / 64.0) + (3.0 / 64.0) * n3 - (1.0 / 64.0) * n2) * e3;
    double c2 = ((1.0 / 16.0) - (3.0 / 32.0) * n3 + (1.0 / 32.0) * n2) * e2 +
                ((3.0 / 64.0) - (1.0 / 32.0) * n3 - (3.0 / 64.0) * n2) * e3;
    double c3 = ((5.0 / 192.0) - (3.0 / 64.0) * n3 + (5.0 / 192.0) * n2) * e3;
    return A3 * sig12 +
           2.0 * (c1 * sin(sig12) * cos(sig_sum) +
                  c2 * sin(2.0 * sig12) * cos(2.0 * sig_sum) +
                  c3 * sin(3.0 * sig12) * cos(3.0 * sig_sum));
}

// Evaluates exact canonical longitude difference Lambda(alpha1) for
// U1 <= 0, U1 <= U2 <= -U1, alpha1 in (0, PI).
static double karney_lambda_eval(double sU1, double cU1, double sU2, double cU2,
                                 double f, double ep2, double n3, double a1,
                                 double *sig12_out, double *sig_sum_out,
                                 double *eps_out, double *sa2_out,
                                 double *ca2_out)
{
    double sa1 = sin(a1), ca1 = cos(a1);
    double sa0 = cU1 * sa1;
    double ca0 = hypot(ca1, sa1 * sU1);
    double c12_sq = (cU2 - cU1) * (cU2 + cU1) + (cU1 * ca1) * (cU1 * ca1);
    double cU2_ca2 = c12_sq > 0.0 ? sqrt(c12_sq) : 0.0;
    double sig1 = atan2(sU1, cU1 * ca1);
    double sig2 = atan2(sU2, cU2_ca2);
    double sig12 = sig2 - sig1;
    double sig_sum = sig2 + sig1;
    double omg1 = atan2(sa0 * sU1, cU1 * ca1);
    double omg2 = atan2(sa0 * sU2, cU2_ca2);
    double omg12 = omg2 - omg1;
    double k2 = ep2 * ca0 * ca0;
    double sq = sqrt(1.0 + k2);
    double eps = k2 / ((sq + 1.0) * (sq + 1.0));
    double I3 = karney_I3(eps, n3, sig12, sig_sum);
    if (sig12_out != NULL) *sig12_out = sig12;
    if (sig_sum_out != NULL) *sig_sum_out = sig_sum;
    if (eps_out != NULL) *eps_out = eps;
    if (sa2_out != NULL) *sa2_out = sa0;
    if (ca2_out != NULL) *ca2_out = cU2_ca2;
    return omg12 - f * sa0 * I3;
}

static void geod_wgs84_exact_d(const ter_geod_pt *pa, const ter_geod_pt *pb,
                               double a, double f, double b, double ep2,
                               double n3, uint32_t max_iters, double *dist_out,
                               double *fwd_az_out, double *back_az_out)
{
    double p1 = pa->lat_deg, p2 = pb->lat_deg;
    double U1 = pa->U, sU1 = pa->sinU, cU1 = pa->cosU;
    double U2 = pb->U, sU2 = pb->sinU, cU2 = pb->cosU;
    double dl_deg = wrap_deg_180(pb->lon_deg - pa->lon_deg);

    if ((p1 == p2 && dl_deg == 0.0) || (fabs(p1) == 90.0 && p1 == p2)) {
        *dist_out = 0.0;
        if (fwd_az_out != NULL) *fwd_az_out = 0.0;
        if (back_az_out != NULL) *back_az_out = 0.0;
        return;
    }

    int swapped = 0, lat_flip = 0, lon_flip = 0;
    if (fabs(p1) < fabs(p2) || (fabs(p1) == fabs(p2) && p1 > p2)) {
        double tp = p1; p1 = p2; p2 = tp;
        double tU = U1; U1 = U2; U2 = tU;
        double ts = sU1; sU1 = sU2; sU2 = ts;
        double tc = cU1; cU1 = cU2; cU2 = tc;
        dl_deg = -dl_deg;
        swapped = 1;
    }
    if (dl_deg < 0.0) {
        dl_deg = -dl_deg;
        lon_flip = 1;
    }
    if (p1 > 0.0) {
        p1 = -p1; p2 = -p2;
        U1 = -U1; U2 = -U2;
        sU1 = -sU1; sU2 = -sU2;
        lat_flip = 1;
    }

    double L = dl_deg * TER_DEG2RAD;
    double dist = 0.0;
    double salp1 = 0.0, calp1 = 1.0, salp2 = 0.0, calp2 = 1.0;

    if (dl_deg == 0.0 || p1 == -90.0) {
        double sig1 = U1, sig2 = U2;
        double sig12 = sig2 - sig1;
        double k2 = ep2;
        double sq = sqrt(1.0 + k2);
        double eps = k2 / ((sq + 1.0) * (sq + 1.0));
        dist = b * karney_A1(eps) *
               (sig12 + karney_delta_I1(eps, sig12, sig2 + sig1));
        salp1 = 0.0; calp1 = 1.0;
        salp2 = 0.0; calp2 = 1.0;
        if (p1 == -90.0 && dl_deg > 0.0) {
            salp1 = sin(L);
            calp1 = cos(L);
        }
    } else if (dl_deg == 180.0) {
        double sig1 = -TER_PI - U1, sig2 = U2;
        double sig12 = sig2 - sig1;
        double k2 = ep2;
        double sq = sqrt(1.0 + k2);
        double eps = k2 / ((sq + 1.0) * (sq + 1.0));
        dist = b * karney_A1(eps) *
               (sig12 + karney_delta_I1(eps, sig12, sig2 + sig1));
        salp1 = 0.0; calp1 = -1.0;
        salp2 = 0.0; calp2 = 1.0;
    } else if (p1 == 0.0 && p2 == 0.0) {
        if (L <= TER_PI * (1.0 - f)) {
            dist = a * L;
            salp1 = 1.0; calp1 = 0.0;
            salp2 = 1.0; calp2 = 0.0;
        } else {
            double lo = 0.0, hi = 1.0;
            for (uint32_t it = 0u; it < 48u; it++) {
                double mid = 0.5 * (lo + hi);
                double ca0_sq = 1.0 - mid * mid;
                double k2 = ep2 * ca0_sq;
                double sq = sqrt(1.0 + k2);
                double eps = k2 / ((sq + 1.0) * (sq + 1.0));
                double lam = TER_PI - f * mid * karney_I3(eps, n3, TER_PI, TER_PI);
                if (lam > L) lo = mid;
                else hi = mid;
                if (hi - lo < 1e-13) break;
            }
            double sa0 = 0.5 * (lo + hi);
            double ca0_sq = fmax(0.0, 1.0 - sa0 * sa0);
            double ca0 = sqrt(ca0_sq);
            double k2 = ep2 * ca0_sq;
            double sq = sqrt(1.0 + k2);
            double eps = k2 / ((sq + 1.0) * (sq + 1.0));
            dist = b * karney_A1(eps) * TER_PI;
            salp1 = sa0; calp1 = ca0;
            salp2 = sa0; calp2 = -ca0;
        }
    } else {
        int converged = 0;
        double dU = U2 - U1;
        double sin_dU = sin(dU);
        if (dl_deg < 170.0 || f == 0.0) {
            double lam = L;
            double sinSig = 0.0, cosSig = 1.0, sig = 0.0;
            double sinAlp = 0.0, cos2Alp = 1.0, cos2SigM = 0.0;
            double sinL = 0.0, cosL = 1.0;
            uint32_t v_iters = max_iters < 16u ? max_iters : 16u;
            for (uint32_t it = 0u; it < v_iters; it++) {
                sinL = sin(lam);
                cosL = cos(lam);
                double s_hl = sin(0.5 * lam);
                double t1 = cU2 * sinL;
                double t2 = sin_dU + 2.0 * sU1 * cU2 * (s_hl * s_hl);
                sinSig = hypot(t1, t2);
                if (sinSig == 0.0) {
                    converged = 1;
                    break;
                }
                cosSig = sU1 * sU2 + cU1 * cU2 * cosL;
                sig = atan2(sinSig, cosSig);
                sinAlp = (cU1 * cU2 * sinL) / sinSig;
                cos2Alp = fmax(0.0, 1.0 - sinAlp * sinAlp);
                cos2SigM = cos2Alp > 1e-18 ? (cosSig - 2.0 * sU1 * sU2 / cos2Alp)
                                           : 0.0;
                double C = (f / 16.0) * cos2Alp * (4.0 + f * (4.0 - 3.0 * cos2Alp));
                double lam_prev = lam;
                lam = L + (1.0 - C) * f * sinAlp *
                              (sig + C * sinSig *
                                         (cos2SigM +
                                          C * cosSig *
                                              (-1.0 + 2.0 * cos2SigM * cos2SigM)));
                if (fabs(lam - lam_prev) <= 1e-12) {
                    converged = 1;
                    break;
                }
            }
            if (converged && sig < 3.05) {
                if (sinSig == 0.0) {
                    dist = 0.0;
                } else {
                    double k2 = ep2 * cos2Alp;
                    double sq = sqrt(1.0 + k2);
                    double eps = k2 / ((sq + 1.0) * (sq + 1.0));
                    double A = karney_A1(eps);
                    double c2 = cos2SigM;
                    double e2 = eps * eps, e3 = e2 * eps, e4 = e2 * e2;
                    double B = eps * (1.0 - 0.375 * e2);
                    double dsig =
                        B * sinSig *
                        (c2 + 0.25 * B *
                                  (cosSig * (-1.0 + 2.0 * c2 * c2) -
                                   (B / 6.0) * c2 * (-3.0 + 4.0 * sinSig * sinSig) *
                                       (-3.0 + 4.0 * c2 * c2)));
                    (void)e3; (void)e4;
                    dist = b * A * (sig - dsig);
                    double s_hl = sin(0.5 * lam);
                    salp1 = cU2 * sinL;
                    calp1 = sin_dU + 2.0 * sU1 * cU2 * (s_hl * s_hl);
                    salp2 = cU1 * sinL;
                    calp2 = sin_dU - 2.0 * cU1 * sU2 * (s_hl * s_hl);
                }
            } else {
                converged = 0;
            }
        }
        if (!converged) {
            double lo = 0.0, hi = TER_PI;
            double flo = -L, fhi = TER_PI - L;
            double a1 = atan2(cU2 * sin(L), sin_dU + 2.0 * sU1 * cU2 * sin(0.5 * L) * sin(0.5 * L));
            if (!(a1 > lo && a1 < hi)) a1 = 0.5 * (lo + hi);
            double sig12 = 0.0, sig_sum = 0.0, eps = 0.0, sa2 = 0.0, ca2 = 0.0;
            uint32_t k_iters = max_iters > 64u ? max_iters : 64u;
            for (uint32_t it = 0u; it < k_iters; it++) {
                double fl = karney_lambda_eval(sU1, cU1, sU2, cU2, f, ep2, n3,
                                               a1, &sig12, &sig_sum, &eps,
                                               &sa2, &ca2) -
                            L;
                if (fabs(fl) <= 1e-13 || (hi - lo) <= 1e-13) break;
                if (fl < 0.0) {
                    lo = a1; flo = fl;
                } else {
                    hi = a1; fhi = fl;
                }
                double next_a = 0.5 * (lo + hi);
                if (it > 0u && (it & 1u) == 0u && fhi > flo) {
                    double sec = lo - flo * ((hi - lo) / (fhi - flo));
                    if (sec > lo + 0.05 * (hi - lo) && sec < hi - 0.05 * (hi - lo)) {
                        next_a = sec;
                    }
                }
                a1 = next_a;
            }
            karney_lambda_eval(sU1, cU1, sU2, cU2, f, ep2, n3, a1, &sig12,
                               &sig_sum, &eps, &sa2, &ca2);
            dist = b * karney_A1(eps) *
                   (sig12 + karney_delta_I1(eps, sig12, sig_sum));
            salp1 = sin(a1);
            calp1 = cos(a1);
            salp2 = sa2;
            calp2 = ca2;
        }
    }

    *dist_out = dist;
    if (fwd_az_out != NULL || back_az_out != NULL) {
        if (lat_flip) {
            calp1 = -calp1;
            calp2 = -calp2;
        }
        if (lon_flip) {
            salp1 = -salp1;
            salp2 = -salp2;
        }
        if (swapped) {
            double ts = salp1, tc = calp1;
            salp1 = -salp2; calp1 = -calp2;
            salp2 = -ts;    calp2 = -tc;
        }
        if (fwd_az_out != NULL) {
            *fwd_az_out = wrap_az_360(atan2(salp1, calp1) * TER_RAD2DEG);
        }
        if (back_az_out != NULL) {
            // Reverse bearing at B looking back toward A == fwd_az(B, A).
            *back_az_out = wrap_az_360(atan2(-salp2, -calp2) * TER_RAD2DEG);
        }
    }
}

static void geod_haversine_d(const ter_geod_pt *pa, const ter_geod_pt *pb,
                             double R, double *dist_out, double *fwd_az_out,
                             double *back_az_out)
{
    double dl_deg = wrap_deg_180(pb->lon_deg - pa->lon_deg);
    if ((pa->lat_deg == pb->lat_deg && dl_deg == 0.0) ||
        (fabs(pa->lat_deg) == 90.0 && pa->lat_deg == pb->lat_deg)) {
        *dist_out = 0.0;
        if (fwd_az_out != NULL) *fwd_az_out = 0.0;
        if (back_az_out != NULL) *back_az_out = 0.0;
        return;
    }
    double p1 = pa->lat_deg * TER_DEG2RAD, p2 = pb->lat_deg * TER_DEG2RAD;
    double dl = dl_deg * TER_DEG2RAD;
    double sp = sin(0.5 * (p2 - p1));
    double sl = sin(0.5 * dl);
    double h = sp * sp + cos(p1) * cos(p2) * sl * sl;
    double sh = sqrt(h < 0.0 ? 0.0 : (h > 1.0 ? 1.0 : h));
    double ch = sqrt(1.0 - sh * sh);
    *dist_out = 2.0 * R * atan2(sh, ch);
    if (fwd_az_out != NULL) {
        double y = sin(dl) * cos(p2);
        double x = cos(p1) * sin(p2) - sin(p1) * cos(p2) * cos(dl);
        *fwd_az_out = wrap_az_360(atan2(y, x) * TER_RAD2DEG);
    }
    if (back_az_out != NULL) {
        double y = -sin(dl) * cos(p1);
        double x = cos(p2) * sin(p1) - sin(p2) * cos(p1) * cos(dl);
        *back_az_out = wrap_az_360(atan2(y, x) * TER_RAD2DEG);
    }
}

// Fast 4-wide NEON float32 sincos + atan2 for interior non-antipodal Vincenty
static inline void neon_sincos_f32x4(float32x4_t x, float32x4_t *s_out,
                                     float32x4_t *c_out)
{
    const float32x4_t inv_hpi = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t hpi_hi = vdupq_n_f32(1.57079625129699707031f);
    const float32x4_t hpi_lo = vdupq_n_f32(7.54978941586159635335e-8f);
    float32x4_t kf = vrndnq_f32(vmulq_f32(x, inv_hpi));
    int32x4_t q = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, hpi_hi), kf, hpi_lo);
    float32x4_t r2 = vmulq_f32(r, r);
    // Degree-7 sin(r) and degree-8 cos(r) on [-pi/4, pi/4] (< 3e-7 max error)
    float32x4_t sp = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), r2,
                               vdupq_n_f32(-1.98412698e-4f));
    sp = vfmaq_f32(vdupq_n_f32(-1.66666667e-1f), r2, sp);
    float32x4_t sin_r = vfmaq_f32(r, vmulq_f32(r, r2), sp);

    float32x4_t cp = vfmaq_f32(vdupq_n_f32(-1.38888889e-3f), r2,
                               vdupq_n_f32(2.48015873e-5f));
    cp = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), r2, cp);
    cp = vfmaq_f32(vdupq_n_f32(-0.5f), r2, cp);
    float32x4_t cos_r = vfmaq_f32(vdupq_n_f32(1.0f), r2, cp);

    uint32x4_t swap = vtstq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(1u));
    float32x4_t sv = vbslq_f32(swap, cos_r, sin_r);
    float32x4_t cv = vbslq_f32(swap, sin_r, cos_r);

    uint32x4_t sneg = vtstq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(2u));
    uint32x4_t cneg =
        vtstq_u32(vreinterpretq_u32_s32(vaddq_s32(q, vdupq_n_s32(1))),
                  vdupq_n_u32(2u));
    *s_out = vbslq_f32(sneg, vnegq_f32(sv), sv);
    *c_out = vbslq_f32(cneg, vnegq_f32(cv), cv);
}

static inline float32x4_t neon_atan2_pos_f32x4(float32x4_t y, float32x4_t x)
{
    // Exact (< 1.5e-7 rad) for y >= 0, x arbitrary (sigma in [0, pi])
    const float32x4_t v1 = vdupq_n_f32(1.0f);
    float32x4_t ax = vabsq_f32(x);
    uint32x4_t gt = vcgtq_f32(y, ax);
    float32x4_t num = vbslq_f32(gt, ax, y);
    float32x4_t den = vbslq_f32(gt, y, ax);
    float32x4_t z = vdivq_f32(num, den);
    // Reduce z in (tan(pi/8), 1] via atan(z) = pi/4 + atan((z-1)/(z+1))
    uint32x4_t mid = vcgtq_f32(z, vdupq_n_f32(0.41421356237309505f));
    float32x4_t u = vbslq_f32(mid, vdivq_f32(vsubq_f32(z, v1), vaddq_f32(z, v1)), z);
    float32x4_t u2 = vmulq_f32(u, u);
    // |u| <= 0.41421356 -> degree-13 odd Taylor has max error |u|^15/15 < 1.3e-7
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.0f / 11.0f), u2,
                              vdupq_n_f32(1.0f / 13.0f));
    p = vfmaq_f32(vdupq_n_f32(1.0f / 9.0f), u2, p);
    p = vfmaq_f32(vdupq_n_f32(-1.0f / 7.0f), u2, p);
    p = vfmaq_f32(vdupq_n_f32(0.2f), u2, p);
    p = vfmaq_f32(vdupq_n_f32(-1.0f / 3.0f), u2, p);
    float32x4_t a = vfmaq_f32(u, vmulq_f32(u, u2), p);
    a = vbslq_f32(mid, vaddq_f32(a, vdupq_n_f32(0.7853981633974483f)), a);
    a = vbslq_f32(gt, vsubq_f32(vdupq_n_f32(TER_HALF_PI_F), a), a);
    uint32x4_t xneg = vcltq_f32(x, vdupq_n_f32(0.0f));
    return vbslq_f32(xneg, vsubq_f32(vdupq_n_f32(TER_PI_F), a), a);
}

static uint32_t validate_geod_pts(const float *pts, uint32_t count)
{
    uint32_t fl = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        float lat = pts[2u * i + 0u];
        float lon = pts[2u * i + 1u];
        if (!isfinite(lat) || !isfinite(lon)) fl |= TER_ST_NONFINITE;
        else if (fabsf(lat) > 90.0f || fabsf(lon) > 360.0f) fl |= TER_ST_RANGE;
    }
    return fl;
}

static void build_geod_table(const float *pts, uint32_t count, double omf,
                             ter_geod_pt *out)
{
    for (uint32_t i = 0u; i < count; i++) {
        double lat_d = (double)pts[2u * i + 0u];
        double lon_d = (double)pts[2u * i + 1u];
        double U;
        if (lat_d == 90.0) U = TER_HALF_PI;
        else if (lat_d == -90.0) U = -TER_HALF_PI;
        else U = atan(omf * tan(lat_d * TER_DEG2RAD));
        out[i].lat_deg = lat_d;
        out[i].lon_deg = lon_d;
        out[i].U = U;
        out[i].sinU = sin(U);
        out[i].cosU = cos(U);
        out[i].lat_rad_f = (float)(lat_d * TER_DEG2RAD);
        out[i].lon_rad_f = (float)(lon_d * TER_DEG2RAD);
        out[i].U_f = (float)U;
        out[i].sinU_f = (float)out[i].sinU;
        out[i].cosU_f = (float)out[i].cosU;
    }
}

typedef struct ter_geod_job {
    const ter_geod_pt *ta;
    const ter_geod_pt *tb;
    float *dist_out;
    float *fwd_out;
    float *back_out;
    uint32_t r0, r1, n;
    bm_terrain_geodesic_kind kind;
    double a, f, b, ep2, n3;
    uint32_t max_iters;
    uint32_t n_threads;
    _Atomic uint32_t status_flags;
    double t_sum[BM_SME_MAX_THREADS];
    ter_ssq t_ssq[BM_SME_MAX_THREADS];
    double t_peak[BM_SME_MAX_THREADS];
} ter_geod_job;

static void geod_worker(void *vctx, uint32_t tid)
{
    ter_geod_job *job = (ter_geod_job *)vctx;
    uint32_t total = job->r1 - job->r0;
    uint32_t s0 = job->r0 + (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t s1 = job->r0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    const uint32_t N = job->n;
    const double a = job->a, f = job->f, b = job->b, ep2 = job->ep2, n3 = job->n3;
    const float f_f = (float)f, ep2_f = (float)ep2;
    const int want_az = (job->fwd_out != NULL || job->back_out != NULL);
    const int fast_wgs = (job->kind == BM_TERRAIN_GEOD_WGS84 && !want_az &&
                          a > 1e-25 && a < 1e25);
    uint32_t lfl = 0u;
    double lsum = 0.0, lpeak = 0.0;
    ter_ssq lssq = {0.0, 0.0};

    for (uint32_t i = s0; i < s1; i++) {
        const ter_geod_pt *pa = &job->ta[i];
        float *drow = job->dist_out + (size_t)i * N;
        float *frow = job->fwd_out != NULL ? (job->fwd_out + (size_t)i * N) : NULL;
        float *brow = job->back_out != NULL ? (job->back_out + (size_t)i * N) : NULL;
        uint32_t j = 0u;

        if (fast_wgs && fabs(pa->lat_deg) < 89.5) {
            for (; j + 4u <= N; j += 4u) {
                // Canonicalize each of 4 pairs in double so d(A,B)==d(B,A) bit-exact
                float sU1_a[4], cU1_a[4], sU2_a[4], cU2_a[4], dU_a[4], L_a[4];
                int ok = 1;
                for (uint32_t k = 0u; k < 4u; k++) {
                    const ter_geod_pt *pb = &job->tb[j + k];
                    if (fabs(pb->lat_deg) >= 89.5) { ok = 0; break; }
                    double dl = fabs(wrap_deg_180(pb->lon_deg - pa->lon_deg));
                    if (dl < 1e-3 || dl > 165.0) { ok = 0; break; }
                    double p1 = pa->lat_deg, p2 = pb->lat_deg;
                    double U1 = pa->U, s1 = pa->sinU, c1 = pa->cosU;
                    double U2 = pb->U, s2 = pb->sinU, c2 = pb->cosU;
                    if (fabs(p1) < fabs(p2) || (fabs(p1) == fabs(p2) && p1 > p2)) {
                        double tp = p1; p1 = p2; p2 = tp;
                        double tU = U1; U1 = U2; U2 = tU;
                        double ts = s1; s1 = s2; s2 = ts;
                        double tc = c1; c1 = c2; c2 = tc;
                    }
                    if (p1 > 0.0) {
                        p1 = -p1; p2 = -p2;
                        U1 = -U1; U2 = -U2;
                        s1 = -s1; s2 = -s2;
                    }
                    if (p1 == 0.0 && p2 == 0.0) { ok = 0; break; }
                    sU1_a[k] = (float)s1; cU1_a[k] = (float)c1;
                    sU2_a[k] = (float)s2; cU2_a[k] = (float)c2;
                    dU_a[k] = (float)(U2 - U1);
                    L_a[k] = (float)(dl * TER_DEG2RAD);
                }
                if (!ok) {
                    for (uint32_t k = 0u; k < 4u; k++) {
                        double d = 0.0;
                        geod_wgs84_exact_d(pa, &job->tb[j + k], a, f, b, ep2, n3,
                                           job->max_iters, &d, NULL, NULL);
                        float df = (float)d;
                        if (!isfinite(df)) lfl |= TER_ST_RANGE;
                        drow[j + k] = df;
                        lsum += (double)df;
                        if ((double)df > lpeak) lpeak = (double)df;
                        lssq = ssq_add_d(lssq, (double)df);
                    }
                    continue;
                }
                float32x4_t vsU1 = vld1q_f32(sU1_a), vcU1 = vld1q_f32(cU1_a);
                float32x4_t vsU2 = vld1q_f32(sU2_a), vcU2 = vld1q_f32(cU2_a);
                float32x4_t vL = vld1q_f32(L_a);
                float32x4_t vsin_dU, vcos_dU_unused;
                neon_sincos_f32x4(vld1q_f32(dU_a), &vsin_dU, &vcos_dU_unused);
                float32x4_t vlam = vL;
                float32x4_t v2s1c2 = vmulq_f32(vdupq_n_f32(2.0f), vmulq_f32(vsU1, vcU2));
                float32x4_t vs1s2 = vmulq_f32(vsU1, vsU2);
                float32x4_t vc1c2 = vmulq_f32(vcU1, vcU2);
                float32x4_t vsig = vdupq_n_f32(0.0f);
                float32x4_t vsinS = vdupq_n_f32(0.0f), vcosS = vdupq_n_f32(1.0f);
                float32x4_t vc2a = vdupq_n_f32(1.0f), vc2m = vdupq_n_f32(0.0f);
                const float32x4_t vf = vdupq_n_f32(f_f);
                const float32x4_t v1 = vdupq_n_f32(1.0f);
                const float32x4_t v0 = vdupq_n_f32(0.0f);
                for (int it = 0; it < 5; it++) {
                    float32x4_t vsl, vcl, vshl, vchl;
                    neon_sincos_f32x4(vlam, &vsl, &vcl);
                    neon_sincos_f32x4(vmulq_f32(vlam, vdupq_n_f32(0.5f)), &vshl, &vchl);
                    float32x4_t t1 = vmulq_f32(vcU2, vsl);
                    float32x4_t t2 = vfmaq_f32(vsin_dU, v2s1c2, vmulq_f32(vshl, vshl));
                    vsinS = vsqrtq_f32(vfmaq_f32(vmulq_f32(t1, t1), t2, t2));
                    vcosS = vfmaq_f32(vs1s2, vc1c2, vcl);
                    vsig = neon_atan2_pos_f32x4(vsinS, vcosS);
                    float32x4_t vsa = vdivq_f32(vmulq_f32(vc1c2, vsl), vsinS);
                    vc2a = vmaxq_f32(v0, vfmsq_f32(v1, vsa, vsa));
                    uint32x4_t gt = vcgtq_f32(vc2a, vdupq_n_f32(1e-12f));
                    float32x4_t div_m = vdivq_f32(vmulq_f32(vdupq_n_f32(2.0f), vs1s2),
                                                  vbslq_f32(gt, vc2a, v1));
                    vc2m = vbslq_f32(gt, vsubq_f32(vcosS, div_m), v0);
                    float32x4_t vC = vmulq_f32(
                        vmulq_f32(vdupq_n_f32(f_f * 0.0625f), vc2a),
                        vfmaq_f32(vdupq_n_f32(4.0f), vf,
                                  vfmsq_f32(vdupq_n_f32(4.0f), vdupq_n_f32(3.0f), vc2a)));
                    float32x4_t c2m2 = vmulq_f32(vc2m, vc2m);
                    float32x4_t inner = vfmaq_f32(
                        vc2m, vmulq_f32(vC, vcosS),
                        vfmaq_f32(vdupq_n_f32(-1.0f), vdupq_n_f32(2.0f), c2m2));
                    float32x4_t term = vfmaq_f32(vsig, vmulq_f32(vC, vsinS), inner);
                    vlam = vfmaq_f32(vL, vmulq_f32(vmulq_f32(vsubq_f32(v1, vC), vf), vsa), term);
                }
                // Check convergence / non-antipodal; finish in double scalar if tight
                float sig_a[4], sinS_a[4], cosS_a[4], c2a_a[4], c2m_a[4];
                vst1q_f32(sig_a, vsig);
                vst1q_f32(sinS_a, vsinS);
                vst1q_f32(cosS_a, vcosS);
                vst1q_f32(c2a_a, vc2a);
                vst1q_f32(c2m_a, vc2m);
                for (uint32_t k = 0u; k < 4u; k++) {
                    double d;
                    if (!isfinite(sig_a[k]) || sig_a[k] > 2.95f || sig_a[k] < 1e-4f) {
                        geod_wgs84_exact_d(pa, &job->tb[j + k], a, f, b, ep2, n3,
                                           job->max_iters, &d, NULL, NULL);
                    } else {
                        double k2 = (double)ep2_f * (double)c2a_a[k];
                        double sq = sqrt(1.0 + k2);
                        double eps = k2 / ((sq + 1.0) * (sq + 1.0));
                        double A = karney_A1(eps);
                        double c2 = (double)c2m_a[k];
                        double ss = (double)sinS_a[k];
                        double cs = (double)cosS_a[k];
                        double B = eps * (1.0 - 0.375 * eps * eps);
                        double dsig =
                            B * ss *
                            (c2 + 0.25 * B *
                                      (cs * (-1.0 + 2.0 * c2 * c2) -
                                       (B / 6.0) * c2 * (-3.0 + 4.0 * ss * ss) *
                                           (-3.0 + 4.0 * c2 * c2)));
                        d = b * A * ((double)sig_a[k] - dsig);
                    }
                    float df = (float)d;
                    if (!isfinite(df)) lfl |= TER_ST_RANGE;
                    drow[j + k] = df;
                    lsum += (double)df;
                    if ((double)df > lpeak) lpeak = (double)df;
                    lssq = ssq_add_d(lssq, (double)df);
                }
            }
        }

        for (; j < N; j++) {
            double d = 0.0, faz = 0.0, baz = 0.0;
            if (job->kind == BM_TERRAIN_GEOD_WGS84) {
                geod_wgs84_exact_d(pa, &job->tb[j], a, f, b, ep2, n3,
                                   job->max_iters, &d, frow ? &faz : NULL,
                                   brow ? &baz : NULL);
            } else {
                geod_haversine_d(pa, &job->tb[j], a, &d, frow ? &faz : NULL,
                                 brow ? &baz : NULL);
            }
            float df = (float)d;
            if (!isfinite(df)) lfl |= TER_ST_RANGE;
            drow[j] = df;
            if (frow != NULL) frow[j] = (float)faz;
            if (brow != NULL) brow[j] = (float)baz;
            lsum += (double)df;
            if ((double)df > lpeak) lpeak = (double)df;
            lssq = ssq_add_d(lssq, (double)df);
        }
    }

    if (lfl != 0u) atomic_fetch_or_explicit(&job->status_flags, lfl, memory_order_relaxed);
    job->t_sum[tid] = lsum;
    job->t_ssq[tid] = lssq;
    job->t_peak[tid] = lpeak;
}

TER_HIDDEN bm_status bm_terrain_cpu_geodesic_range(
    const float *pts_a, const float *pts_b, float *dist_out, float *fwd_az_out,
    float *back_az_out, const bm_terrain_geodesic_params *params, uint32_t r0,
    uint32_t r1, double *sum_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    uint32_t fl = validate_geod_pts(pts_a + (size_t)r0 * 2u, r1 - r0) |
                  validate_geod_pts(pts_b, params->n);
    if (fl != 0u) return flags_to_status(fl);
    if (r1 <= r0) {
        if (sum_out) *sum_out = 0.0;
        if (ssq_sc_out) *ssq_sc_out = 0.0;
        if (ssq_ss_out) *ssq_ss_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }

    int sl_a = -1, sl_b = -1;
    ter_geod_pt *ta = (ter_geod_pt *)ter_scratch_alloc(
        (size_t)params->m * sizeof(ter_geod_pt), &sl_a);
    ter_geod_pt *tb = (ter_geod_pt *)ter_scratch_alloc(
        (size_t)params->n * sizeof(ter_geod_pt), &sl_b);
    if (ta == NULL || tb == NULL) {
        ter_scratch_free(tb, sl_b);
        ter_scratch_free(ta, sl_a);
        return BM_ERR_MEMORY;
    }

    const double f = params->kind == BM_TERRAIN_GEOD_WGS84 ? params->flattening : 0.0;
    const double omf = 1.0 - f;
    build_geod_table(pts_a + (size_t)r0 * 2u, r1 - r0, omf, ta + r0);
    build_geod_table(pts_b, params->n, omf, tb);

    ter_geod_job job;
    memset(&job, 0, sizeof job);
    job.ta = ta;
    job.tb = tb;
    job.dist_out = dist_out;
    job.fwd_out = fwd_az_out;
    job.back_out = back_az_out;
    job.r0 = r0;
    job.r1 = r1;
    job.n = params->n;
    job.kind = params->kind;
    job.a = params->semi_major;
    job.f = f;
    job.b = params->semi_major * omf;
    job.ep2 = (f * (2.0 - f)) / (omf * omf);
    job.n3 = f / (2.0 - f);
    job.max_iters = params->max_iters == 0u ? 64u : params->max_iters;
    job.n_threads = resolve_threads(params->threads, r1 - r0, 1u);
    atomic_init(&job.status_flags, 0u);

    if (job.n_threads == 1u) geod_worker(&job, 0u);
    else bm_sme_pool_run(geod_worker, &job, job.n_threads);

    ter_scratch_free(tb, sl_b);
    ter_scratch_free(ta, sl_a);

    uint32_t jfl = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (jfl != 0u) return flags_to_status(jfl);

    double s = 0.0, pk = 0.0;
    ter_ssq q = {0.0, 0.0};
    for (uint32_t t = 0u; t < job.n_threads; t++) {
        s += job.t_sum[t];
        if (job.t_peak[t] > pk) pk = job.t_peak[t];
        q = ssq_merge_d(q, job.t_ssq[t]);
    }
    if (sum_out) *sum_out = s;
    if (ssq_sc_out) *ssq_sc_out = q.sc;
    if (ssq_ss_out) *ssq_ss_out = q.ss;
    if (peak_out) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_terrain_geodesic_f32(
    const float *pts_a, const float *pts_b, float *dist_out, float *fwd_az_out,
    float *back_az_out, const bm_terrain_geodesic_params *params,
    bm_terrain_info *info)
{
    bm_status st = bm_terrain_geodesic_params_check(params);
    if (st != BM_OK) return st;
    if (pts_a == NULL || pts_b == NULL || dist_out == NULL) return BM_ERR_ARG;

    const size_t mn = (size_t)params->m * params->n;
    ter_ptr_range outs[3] = {
        {dist_out, mn * 4u},
        {fwd_az_out, fwd_az_out != NULL ? mn * 4u : 0u},
        {back_az_out, back_az_out != NULL ? mn * 4u : 0u},
    };
    ter_ptr_range ins[2] = {
        {pts_a, (size_t)params->m * 8u},
        {pts_b, (size_t)params->n * 8u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    double s = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_terrain_cpu_geodesic_range(pts_a, pts_b, dist_out, fwd_az_out,
                                       back_az_out, params, 0u, params->m, &s,
                                       &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->m;
        info->counts[0] = (uint32_t)mn;
        info->total_value = s;
        info->aux_value = pk;
        info->output_rms = ssq_rms_d((ter_ssq){sc, ss}, mn);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Topographic Morphometry (Horn 3x3, Zevenbergen-Thorne, Hillshade, TRI)
// ---------------------------------------------------------------------------

static uint32_t validate_f32_finite(const float *arr, size_t n)
{
    size_t i = 0u;
    uint32x4_t bad = vdupq_n_u32(0u);
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(arr + i));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(u, exp_mask), exp_mask));
    }
    if (vmaxvq_u32(bad) != 0u) return TER_ST_NONFINITE;
    for (; i < n; i++) {
        if (!isfinite(arr[i])) return TER_ST_NONFINITE;
    }
    return 0u;
}

typedef struct ter_morph_job {
    const float *dem;
    float *slope_out;
    float *aspect_out;
    float *plan_out;
    float *prof_out;
    float *mean_out;
    float *shade_out;
    float *tri_out;
    uint32_t H, W, y0, y1;
    float cx, cy, zf;
    float sun_e, sun_n, sun_u;
    float m_se[4], m_sn[4], m_su[4], m_az[4];
    uint32_t multidir;
    uint32_t n_threads;
    _Atomic uint32_t status_flags;
    double t_sum[BM_SME_MAX_THREADS];
    ter_ssq t_ssq[BM_SME_MAX_THREADS];
    double t_peak[BM_SME_MAX_THREADS];
} ter_morph_job;

static void morph_worker(void *vctx, uint32_t tid)
{
    ter_morph_job *job = (ter_morph_job *)vctx;
    const uint32_t H = job->H, W = job->W;
    const uint32_t total = job->y1 - job->y0;
    const uint32_t s0 = job->y0 + (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    const uint32_t s1 = job->y0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    const float cx = job->cx, cy = job->cy, zf = job->zf;
    const int need_horn = (job->slope_out != NULL || job->aspect_out != NULL ||
                           job->shade_out != NULL);
    const int need_zt = (job->plan_out != NULL || job->prof_out != NULL ||
                         job->mean_out != NULL);
    const int need_tri = (job->tri_out != NULL);
    const float se = job->sun_e, sn = job->sun_n, su = job->sun_u;
    uint32_t lfl = 0u;
    double lsum = 0.0, lpeak = 0.0;
    ter_ssq lssq = {0.0, 0.0};

    // Primary diagnostic output priority for info summary
    const int prim = job->slope_out != NULL   ? 0
                     : job->shade_out != NULL ? 5
                     : job->aspect_out != NULL ? 1
                     : job->plan_out != NULL  ? 2
                     : job->prof_out != NULL  ? 3
                     : job->mean_out != NULL  ? 4
                                              : 6;

    for (uint32_t y = s0; y < s1; y++) {
        uint32_t ym = y > 0u ? y - 1u : 0u;
        uint32_t yp = y + 1u < H ? y + 1u : H - 1u;
        const float *r0 = job->dem + (size_t)ym * W;
        const float *r1 = job->dem + (size_t)y * W;
        const float *r2 = job->dem + (size_t)yp * W;
        const size_t row_off = (size_t)y * W;

        for (uint32_t x = 0u; x < W; x++) {
            uint32_t xm = x > 0u ? x - 1u : 0u;
            uint32_t xp = x + 1u < W ? x + 1u : W - 1u;
            float z0 = r0[xm], z1 = r0[x], z2 = r0[xp];
            float z3 = r1[xm], z4 = r1[x], z5 = r1[xp];
            float z6 = r2[xm], z7 = r2[x], z8 = r2[xp];
            float pval = 0.0f;

            if (need_horn) {
                float p = (((0.125f * z2 - 0.125f * z0) / cx) +
                           ((0.125f * z8 - 0.125f * z6) / cx) +
                           ((0.25f * z5 - 0.25f * z3) / cx)) * zf;
                float q = (((0.125f * z6 - 0.125f * z0) / cy) +
                           ((0.125f * z8 - 0.125f * z2) / cy) +
                           ((0.25f * z7 - 0.25f * z1) / cy)) * zf;
                if (!isfinite(p) || !isfinite(q)) {
                    lfl |= TER_ST_RANGE;
                    p = 0.0f; q = 0.0f;
                }
                float g = hypot_safe_f(p, q);
                float sl = atanf(g);
                float asp = 0.0f;
                if (g > 0.0f) {
                    asp = atan2f(-p, q);
                    if (asp < 0.0f) asp += TER_TWO_PI_F;
                    if (asp >= TER_TWO_PI_F) asp = 0.0f;
                }
                if (job->slope_out != NULL) job->slope_out[row_off + x] = sl;
                if (job->aspect_out != NULL) job->aspect_out[row_off + x] = asp;
                if (job->shade_out != NULL) {
                    float s_nrm = hypot_safe_f(g, 1.0f);
                    float nx = -p / s_nrm;
                    float ny = q / s_nrm;
                    float nz = 1.0f / s_nrm;
                    float sh;
                    if (job->multidir == 0u) {
                        sh = nx * se + ny * sn + nz * su;
                        if (!isfinite(sh)) lfl |= TER_ST_RANGE;
                        sh = sh < 0.0f ? 0.0f : (sh > 1.0f ? 1.0f : sh);
                    } else {
                        float wsum = 0.0f, acc = 0.0f;
                        for (int k = 0; k < 4; k++) {
                            float dk = nx * job->m_se[k] + ny * job->m_sn[k] +
                                       nz * job->m_su[k];
                            dk = dk < 0.0f ? 0.0f : (dk > 1.0f ? 1.0f : dk);
                            float wk = g > 0.0f ? sinf(asp - job->m_az[k]) : 0.5f;
                            wk = wk * wk + 0.0625f;
                            acc += wk * dk;
                            wsum += wk;
                        }
                        sh = wsum > 0.0f ? acc / wsum : 0.0f;
                        if (!isfinite(sh)) lfl |= TER_ST_RANGE;
                        sh = sh < 0.0f ? 0.0f : (sh > 1.0f ? 1.0f : sh);
                    }
                    job->shade_out[row_off + x] = sh;
                    if (prim == 5) pval = sh;
                }
                if (prim == 0) pval = sl;
                else if (prim == 1) pval = asp;
            }

            if (need_zt) {
                float d_num = ((0.5f * z3 - 0.5f * z4) / cx) +
                              ((0.5f * z5 - 0.5f * z4) / cx);
                float e_num = ((0.5f * z1 - 0.5f * z4) / cy) +
                              ((0.5f * z7 - 0.5f * z4) / cy);
                float f_num = ((0.25f * z8 - 0.25f * z6) / cx) -
                              ((0.25f * z2 - 0.25f * z0) / cx);
                float D = (d_num / cx) * zf;
                float E = (e_num / cy) * zf;
                float F = (f_num / cy) * zf;
                float G = ((0.5f * z5 - 0.5f * z3) / cx) * zf;
                float Hc = ((0.5f * z7 - 0.5f * z1) / cy) * zf;
                float mc = -(D + E);
                float pc = 0.0f, plc = 0.0f;
                float gm = fmaxf(fabsf(G), fabsf(Hc));
                if (gm > 0.0f && isfinite(gm)) {
                    float gu = G / gm, hu = Hc / gm;
                    float den = gu * gu + hu * hu;
                    pc = -2.0f * (D * gu * gu + E * hu * hu + F * gu * hu) / den;
                    plc = 2.0f * (D * hu * hu + E * gu * gu - F * gu * hu) / den;
                }
                if ((job->plan_out != NULL && !isfinite(plc)) ||
                    (job->prof_out != NULL && !isfinite(pc)) ||
                    (job->mean_out != NULL && !isfinite(mc))) {
                    lfl |= TER_ST_RANGE;
                }
                if (job->plan_out != NULL) job->plan_out[row_off + x] = plc;
                if (job->prof_out != NULL) job->prof_out[row_off + x] = pc;
                if (job->mean_out != NULL) job->mean_out[row_off + x] = mc;
                if (prim == 2) pval = plc;
                else if (prim == 3) pval = pc;
                else if (prim == 4) pval = mc;
            }

            if (need_tri) {
                float d[8] = {z0 - z4, z1 - z4, z2 - z4, z3 - z4,
                              z5 - z4, z6 - z4, z7 - z4, z8 - z4};
                float dm = 0.0f;
                for (int k = 0; k < 8; k++) {
                    float ad = fabsf(d[k]);
                    if (ad > dm) dm = ad;
                }
                float tri = 0.0f;
                if (dm > 0.0f) {
                    if (!isfinite(dm)) {
                        lfl |= TER_ST_RANGE;
                    } else {
                        float sq = 0.0f;
                        for (int k = 0; k < 8; k++) {
                            float r = d[k] / dm;
                            sq += r * r;
                        }
                        tri = dm * sqrtf(sq) * zf;
                        if (!isfinite(tri)) lfl |= TER_ST_RANGE;
                    }
                }
                job->tri_out[row_off + x] = tri;
                if (prim == 6) pval = tri;
            }

            double pv = (double)pval;
            lsum += pv;
            double apv = fabs(pv);
            if (apv > lpeak) lpeak = apv;
            lssq = ssq_add_d(lssq, pv);
        }
    }

    if (lfl != 0u) atomic_fetch_or_explicit(&job->status_flags, lfl, memory_order_relaxed);
    job->t_sum[tid] = lsum;
    job->t_ssq[tid] = lssq;
    job->t_peak[tid] = lpeak;
}

TER_HIDDEN bm_status bm_terrain_cpu_morph_range(
    const float *dem, float *slope_out, float *aspect_out, float *plan_curv_out,
    float *prof_curv_out, float *mean_curv_out, float *hillshade_out,
    float *tri_out, const bm_terrain_morph_params *params, uint32_t y0,
    uint32_t y1, double *sum_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    const uint32_t H = params->height, W = params->width;
    if (y1 <= y0) {
        if (sum_out) *sum_out = 0.0;
        if (ssq_sc_out) *ssq_sc_out = 0.0;
        if (ssq_ss_out) *ssq_ss_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }
    uint32_t vy0 = y0 > 0u ? y0 - 1u : 0u;
    uint32_t vy1 = y1 < H ? y1 + 1u : H;
    if (validate_f32_finite(dem + (size_t)vy0 * W, (size_t)(vy1 - vy0) * W) != 0u) {
        return BM_ERR_NONFINITE;
    }

    ter_morph_job job;
    memset(&job, 0, sizeof job);
    job.dem = dem;
    job.slope_out = slope_out;
    job.aspect_out = aspect_out;
    job.plan_out = plan_curv_out;
    job.prof_out = prof_curv_out;
    job.mean_out = mean_curv_out;
    job.shade_out = hillshade_out;
    job.tri_out = tri_out;
    job.H = H;
    job.W = W;
    job.y0 = y0;
    job.y1 = y1;
    job.cx = params->cell_x;
    job.cy = params->cell_y;
    job.zf = params->z_factor;
    double alt = (double)params->sun_altitude_deg * TER_DEG2RAD;
    double az = (double)params->sun_azimuth_deg * TER_DEG2RAD;
    job.sun_e = (float)(cos(alt) * sin(az));
    job.sun_n = (float)(cos(alt) * cos(az));
    job.sun_u = (float)sin(alt);
    static const double k_maz[4] = {225.0, 270.0, 315.0, 360.0};
    for (int k = 0; k < 4; k++) {
        double a = k_maz[k] * TER_DEG2RAD;
        job.m_az[k] = (float)a;
        job.m_se[k] = (float)(cos(alt) * sin(a));
        job.m_sn[k] = (float)(cos(alt) * cos(a));
        job.m_su[k] = (float)sin(alt);
    }
    job.multidir = params->multidir_hillshade;
    job.n_threads = resolve_threads(params->threads, y1 - y0, 4u);
    atomic_init(&job.status_flags, 0u);

    if (job.n_threads == 1u) morph_worker(&job, 0u);
    else bm_sme_pool_run(morph_worker, &job, job.n_threads);

    uint32_t fl = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    double s = 0.0, pk = 0.0;
    ter_ssq q = {0.0, 0.0};
    for (uint32_t t = 0u; t < job.n_threads; t++) {
        s += job.t_sum[t];
        if (job.t_peak[t] > pk) pk = job.t_peak[t];
        q = ssq_merge_d(q, job.t_ssq[t]);
    }
    if (sum_out) *sum_out = s;
    if (ssq_sc_out) *ssq_sc_out = q.sc;
    if (ssq_ss_out) *ssq_ss_out = q.ss;
    if (peak_out) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_terrain_morphometry_f32(
    const float *dem, float *slope_out, float *aspect_out, float *plan_curv_out,
    float *prof_curv_out, float *mean_curv_out, float *hillshade_out,
    float *tri_out, const bm_terrain_morph_params *params,
    bm_terrain_info *info)
{
    bm_status st = bm_terrain_morph_params_check(params);
    if (st != BM_OK) return st;
    if (dem == NULL ||
        (slope_out == NULL && aspect_out == NULL && plan_curv_out == NULL &&
         prof_curv_out == NULL && mean_curv_out == NULL &&
         hillshade_out == NULL && tri_out == NULL)) {
        return BM_ERR_ARG;
    }

    const size_t n = (size_t)params->height * params->width;
    const size_t nb = n * 4u;
    ter_ptr_range outs[7] = {
        {slope_out, slope_out ? nb : 0u},
        {aspect_out, aspect_out ? nb : 0u},
        {plan_curv_out, plan_curv_out ? nb : 0u},
        {prof_curv_out, prof_curv_out ? nb : 0u},
        {mean_curv_out, mean_curv_out ? nb : 0u},
        {hillshade_out, hillshade_out ? nb : 0u},
        {tri_out, tri_out ? nb : 0u},
    };
    ter_ptr_range ins[1] = {{dem, nb}};
    if (check_cpu_overlaps(outs, 7u, ins, 1u)) return BM_ERR_ARG;

    double s = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_terrain_cpu_morph_range(dem, slope_out, aspect_out, plan_curv_out,
                                    prof_curv_out, mean_curv_out, hillshade_out,
                                    tri_out, params, 0u, params->height, &s,
                                    &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->height;
        info->counts[0] = (uint32_t)n;
        info->total_value = s;
        info->aux_value = pk;
        info->output_rms = ssq_rms_d((ter_ssq){sc, ss}, n);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Barnes Priority-Flood & 10-Core Parallel Planchon-Darboux Sink Filling
// ---------------------------------------------------------------------------

typedef struct ter_pf_node {
    float w;
    uint32_t idx;
} ter_pf_node;

static inline int pf_lt(ter_pf_node a, ter_pf_node b)
{
    return (a.w != b.w) ? (a.w < b.w) : (a.idx < b.idx);
}

static bm_status fill_sinks_priority_flood(const float *dem, float *W,
                                           uint32_t H, uint32_t Wd, float eps,
                                           uint32_t *iters_out)
{
    const size_t N = (size_t)H * Wd;
    int sl_h = -1, sl_v = -1, sl_q = -1;
    ter_pf_node *heap = (ter_pf_node *)ter_scratch_alloc(N * sizeof(ter_pf_node), &sl_h);
    uint8_t *vis = (uint8_t *)ter_scratch_alloc(N, &sl_v);
    uint32_t *pitq = (uint32_t *)ter_scratch_alloc(N * sizeof(uint32_t), &sl_q);
    if (heap == NULL || vis == NULL || pitq == NULL) {
        ter_scratch_free(pitq, sl_q);
        ter_scratch_free(vis, sl_v);
        ter_scratch_free(heap, sl_h);
        return BM_ERR_MEMORY;
    }
    memset(vis, 0, N);
    size_t hsz = 0u, qh = 0u, qt = 0u;
    static const int dx8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    static const int dy8[8] = {0, -1, -1, -1, 0, 1, 1, 1};

    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < Wd; x++) {
            if (y == 0u || y == H - 1u || x == 0u || x == Wd - 1u) {
                uint32_t idx = y * Wd + x;
                vis[idx] = 1u;
                W[idx] = dem[idx];
                size_t k = hsz++;
                heap[k] = (ter_pf_node){dem[idx], idx};
                while (k > 0u) {
                    size_t p = (k - 1u) >> 1;
                    if (!pf_lt(heap[k], heap[p])) break;
                    ter_pf_node tmp = heap[k]; heap[k] = heap[p]; heap[p] = tmp;
                    k = p;
                }
            }
        }
    }

    int ovf = 0;
    while (qh < qt || hsz > 0u) {
        uint32_t cur;
        float cw;
        if (eps == 0.0f && qh < qt) {
            cur = pitq[qh++];
            cw = W[cur];
        } else {
            ter_pf_node top = heap[0];
            hsz--;
            if (hsz > 0u) {
                heap[0] = heap[hsz];
                size_t k = 0u;
                for (;;) {
                    size_t l = (k << 1) + 1u, r = l + 1u, bst = k;
                    if (l < hsz && pf_lt(heap[l], heap[bst])) bst = l;
                    if (r < hsz && pf_lt(heap[r], heap[bst])) bst = r;
                    if (bst == k) break;
                    ter_pf_node tmp = heap[k]; heap[k] = heap[bst]; heap[bst] = tmp;
                    k = bst;
                }
            }
            cur = top.idx;
            cw = top.w;
        }
        uint32_t cy = cur / Wd, cx = cur - cy * Wd;
        for (int k = 0; k < 8; k++) {
            int nx = (int)cx + dx8[k], ny = (int)cy + dy8[k];
            if (nx < 0 || ny < 0 || (uint32_t)nx >= Wd || (uint32_t)ny >= H) {
                continue;
            }
            uint32_t nidx = (uint32_t)ny * Wd + (uint32_t)nx;
            if (vis[nidx] != 0u) continue;
            vis[nidx] = 1u;
            float zn = dem[nidx];
            float cand = cw + eps;
            if (!isfinite(cand)) { ovf = 1; cand = zn; }
            if (eps == 0.0f && zn <= cw) {
                W[nidx] = cw;
                pitq[qt++] = nidx;
            } else {
                float nw = zn >= cand ? zn : cand;
                W[nidx] = nw;
                size_t pos = hsz++;
                heap[pos] = (ter_pf_node){nw, nidx};
                while (pos > 0u) {
                    size_t p = (pos - 1u) >> 1;
                    if (!pf_lt(heap[pos], heap[p])) break;
                    ter_pf_node tmp = heap[pos]; heap[pos] = heap[p]; heap[p] = tmp;
                    pos = p;
                }
            }
        }
    }
    ter_scratch_free(pitq, sl_q);
    ter_scratch_free(vis, sl_v);
    ter_scratch_free(heap, sl_h);
    if (iters_out != NULL) *iters_out = 1u;
    return ovf ? BM_ERR_RANGE : BM_OK;
}

#define TER_CPU_FILL_TILE 64u

typedef struct ter_pd_job {
    const float *dem;
    float *W;
    uint8_t *active_cur;
    _Atomic uint8_t *active_next;
    uint32_t H, Wd, ntx, nty;
    float eps;
    uint32_t color;
    uint32_t n_threads;
    _Atomic uint32_t changed;
    _Atomic uint32_t ovf;
} ter_pd_job;

static void pd_init_row_sweep_worker(void *vctx, uint32_t tid)
{
    ter_pd_job *job = (ter_pd_job *)vctx;
    const uint32_t H = job->H, Wd = job->Wd;
    const float eps = job->eps;
    uint32_t y0 = (uint32_t)(((uint64_t)H * tid) / job->n_threads);
    uint32_t y1 = (uint32_t)(((uint64_t)H * (tid + 1u)) / job->n_threads);
    for (uint32_t y = y0; y < y1; y++) {
        const float *zr = job->dem + (size_t)y * Wd;
        float *wr = job->W + (size_t)y * Wd;
        if (y == 0u || y == H - 1u) {
            memcpy(wr, zr, (size_t)Wd * sizeof(float));
        } else {
            wr[0] = zr[0];
            wr[Wd - 1u] = zr[Wd - 1u];
            float cur = zr[0];
            for (uint32_t x = 1u; x + 1u < Wd; x++) {
                float c = cur + eps;
                float z = zr[x];
                cur = z >= c ? z : c;
                wr[x] = cur;
            }
            cur = zr[Wd - 1u];
            for (uint32_t x = Wd - 2u; x >= 1u; x--) {
                float c = cur + eps;
                float z = zr[x];
                float nw = z >= c ? z : c;
                if (nw < wr[x]) wr[x] = nw;
                cur = wr[x];
            }
        }
    }
}

static void pd_init_col_sweep_worker(void *vctx, uint32_t tid)
{
    ter_pd_job *job = (ter_pd_job *)vctx;
    const uint32_t H = job->H, Wd = job->Wd;
    const float eps = job->eps;
    uint32_t x0 = 1u + (uint32_t)(((uint64_t)(Wd - 2u) * tid) / job->n_threads);
    uint32_t x1 = 1u + (uint32_t)(((uint64_t)(Wd - 2u) * (tid + 1u)) / job->n_threads);
    for (uint32_t x = x0; x < x1; x++) {
        float cur = job->W[x];
        for (uint32_t y = 1u; y + 1u < H; y++) {
            size_t idx = (size_t)y * Wd + x;
            float c = cur + eps;
            float z = job->dem[idx];
            float nw = z >= c ? z : c;
            if (nw < job->W[idx]) job->W[idx] = nw;
            cur = job->W[idx];
        }
        cur = job->W[(size_t)(H - 1u) * Wd + x];
        for (uint32_t y = H - 2u; y >= 1u; y--) {
            size_t idx = (size_t)y * Wd + x;
            float c = cur + eps;
            float z = job->dem[idx];
            float nw = z >= c ? z : c;
            if (nw < job->W[idx]) job->W[idx] = nw;
            cur = job->W[idx];
        }
    }
}

static inline float min8_nb(const float *W, uint32_t Wd, uint32_t y, uint32_t x)
{
    const float *r0 = W + (size_t)(y - 1u) * Wd;
    const float *r1 = W + (size_t)y * Wd;
    const float *r2 = W + (size_t)(y + 1u) * Wd;
    float a = fminf(fminf(r0[x - 1u], r0[x]), fminf(r0[x + 1u], r1[x - 1u]));
    float b = fminf(fminf(r1[x + 1u], r2[x - 1u]), fminf(r2[x], r2[x + 1u]));
    return fminf(a, b);
}

static void pd_tile_color_worker(void *vctx, uint32_t tid)
{
    ter_pd_job *job = (ter_pd_job *)vctx;
    const uint32_t H = job->H, Wd = job->Wd;
    const uint32_t ntx = job->ntx, nty = job->nty;
    const uint32_t cy = job->color >> 1, cx = job->color & 1u;
    const uint32_t n_ty = (nty > cy) ? ((nty - cy + 1u) >> 1) : 0u;
    const uint32_t n_tx = (ntx > cx) ? ((ntx - cx + 1u) >> 1) : 0u;
    const uint32_t total = n_ty * n_tx;
    if (total == 0u) return;
    uint32_t t0 = (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t t1 = (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    const float eps = job->eps;
    uint32_t any_chg = 0u, any_ovf = 0u;

    for (uint32_t ti = t0; ti < t1; ti++) {
        uint32_t ty = cy + 2u * (ti / n_tx);
        uint32_t tx = cx + 2u * (ti % n_tx);
        uint32_t tile_id = ty * ntx + tx;
        if (job->active_cur[tile_id] == 0u) continue;
        job->active_cur[tile_id] = 0u;

        uint32_t y_lo = ty * TER_CPU_FILL_TILE;
        uint32_t y_hi = y_lo + TER_CPU_FILL_TILE;
        if (y_lo == 0u) y_lo = 1u;
        if (y_hi >= H) y_hi = H - 1u;
        uint32_t x_lo = tx * TER_CPU_FILL_TILE;
        uint32_t x_hi = x_lo + TER_CPU_FILL_TILE;
        if (x_lo == 0u) x_lo = 1u;
        if (x_hi >= Wd) x_hi = Wd - 1u;
        if (y_lo >= y_hi || x_lo >= x_hi) continue;

        int tile_chg = 0;
        for (int loc = 0; loc < 64; loc++) {
            int sub = 0;
            // Forward scan (T->B, L->R)
            for (uint32_t y = y_lo; y < y_hi; y++) {
                const float *zr = job->dem + (size_t)y * Wd;
                float *wr = job->W + (size_t)y * Wd;
                for (uint32_t x = x_lo; x < x_hi; x++) {
                    float w = wr[x], z = zr[x];
                    if (w <= z) continue;
                    float mn = min8_nb(job->W, Wd, y, x);
                    float cand = mn + eps;
                    if (!isfinite(cand)) { any_ovf = 1u; continue; }
                    float nw = z >= cand ? z : cand;
                    if (nw < w) { wr[x] = nw; sub = 1; }
                }
            }
            // Backward scan (B->T, R->L)
            for (uint32_t y = y_hi; y-- > y_lo;) {
                const float *zr = job->dem + (size_t)y * Wd;
                float *wr = job->W + (size_t)y * Wd;
                for (uint32_t x = x_hi; x-- > x_lo;) {
                    float w = wr[x], z = zr[x];
                    if (w <= z) continue;
                    float mn = min8_nb(job->W, Wd, y, x);
                    float cand = mn + eps;
                    if (!isfinite(cand)) { any_ovf = 1u; continue; }
                    float nw = z >= cand ? z : cand;
                    if (nw < w) { wr[x] = nw; sub = 1; }
                }
            }
            if (!sub) break;
            tile_chg = 1;
        }
        if (tile_chg) {
            any_chg = 1u;
            // Mark self + 8 neighbor tiles for next sweep (benign idempotent byte store = 1)
            for (int dy = -1; dy <= 1; dy++) {
                int ny = (int)ty + dy;
                if (ny < 0 || (uint32_t)ny >= nty) continue;
                for (int dx = -1; dx <= 1; dx++) {
                    int nx = (int)tx + dx;
                    if (nx < 0 || (uint32_t)nx >= ntx) continue;
                    atomic_store_explicit(
                        &job->active_next[(uint32_t)ny * ntx + (uint32_t)nx],
                        1u, memory_order_relaxed);
                }
            }
        }
    }

    if (any_chg != 0u) atomic_store_explicit(&job->changed, 1u, memory_order_relaxed);
    if (any_ovf != 0u) atomic_store_explicit(&job->ovf, 1u, memory_order_relaxed);
}

bm_status bm_cpu_terrain_fill_sinks_f32(
    const float *dem, float *filled_out, const bm_terrain_fill_params *params,
    bm_terrain_info *info)
{
    bm_status st = bm_terrain_fill_params_check(params);
    if (st != BM_OK) return st;
    if (dem == NULL || filled_out == NULL) return BM_ERR_ARG;

    const uint32_t H = params->height, Wd = params->width;
    const size_t N = (size_t)H * Wd;
    ter_ptr_range outs[1] = {{filled_out, N * 4u}};
    ter_ptr_range ins[1] = {{dem, N * 4u}};
    if (check_cpu_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

    if (validate_f32_finite(dem, N) != 0u) return BM_ERR_NONFINITE;

    uint32_t nt = resolve_threads(params->threads, H, 16u);
    uint32_t iters = 0u;
    if (nt == 1u || N <= 65536u) {
        st = fill_sinks_priority_flood(dem, filled_out, H, Wd, params->epsilon,
                                       &iters);
        if (st != BM_OK) return st;
    } else {
        uint32_t ntx = (Wd + TER_CPU_FILL_TILE - 1u) / TER_CPU_FILL_TILE;
        uint32_t nty = (H + TER_CPU_FILL_TILE - 1u) / TER_CPU_FILL_TILE;
        size_t ntiles = (size_t)ntx * nty;
        int sl_a = -1, sl_b = -1;
        uint8_t *act_cur = (uint8_t *)ter_scratch_alloc(ntiles, &sl_a);
        _Atomic uint8_t *act_nxt =
            (_Atomic uint8_t *)ter_scratch_alloc(ntiles, &sl_b);
        if (act_cur == NULL || act_nxt == NULL) {
            ter_scratch_free(act_nxt, sl_b);
            ter_scratch_free(act_cur, sl_a);
            return BM_ERR_MEMORY;
        }
        memset(act_cur, 1, ntiles);
        for (size_t i = 0u; i < ntiles; i++) {
            atomic_init(&act_nxt[i], 0u);
        }

        ter_pd_job job;
        memset(&job, 0, sizeof job);
        job.dem = dem;
        job.W = filled_out;
        job.active_cur = act_cur;
        job.active_next = act_nxt;
        job.H = H;
        job.Wd = Wd;
        job.ntx = ntx;
        job.nty = nty;
        job.eps = params->epsilon;
        job.n_threads = nt;
        atomic_init(&job.changed, 0u);
        atomic_init(&job.ovf, 0u);

        bm_sme_pool_run(pd_init_row_sweep_worker, &job, nt);
        bm_sme_pool_run(pd_init_col_sweep_worker, &job, nt);

        uint32_t lim = params->max_sweeps > 0u ? params->max_sweeps
                                               : (4u * (ntx + nty) + 64u);
        for (uint32_t sw = 0u; sw < lim; sw++) {
            iters++;
            atomic_store_explicit(&job.changed, 0u, memory_order_relaxed);
            for (uint32_t col = 0u; col < 4u; col++) {
                job.color = col;
                bm_sme_pool_run(pd_tile_color_worker, &job, nt);
            }
            if (atomic_load_explicit(&job.ovf, memory_order_relaxed) != 0u) {
                ter_scratch_free(act_nxt, sl_b);
                ter_scratch_free(act_cur, sl_a);
                return BM_ERR_RANGE;
            }
            if (atomic_load_explicit(&job.changed, memory_order_relaxed) == 0u) {
                break;
            }
            for (size_t i = 0u; i < ntiles; i++) {
                if (atomic_load_explicit(&act_nxt[i], memory_order_relaxed) != 0u) {
                    act_cur[i] = 1u;
                    atomic_store_explicit(&act_nxt[i], 0u, memory_order_relaxed);
                }
            }
        }
        // If parallel sweeps didn't finish (adversarial spiral), finish via exact Priority-Flood
        if (params->max_sweeps == 0u &&
            atomic_load_explicit(&job.changed, memory_order_relaxed) != 0u) {
            st = fill_sinks_priority_flood(dem, filled_out, H, Wd,
                                           params->epsilon, &iters);
            ter_scratch_free(act_nxt, sl_b);
            ter_scratch_free(act_cur, sl_a);
            if (st != BM_OK) return st;
        } else {
            ter_scratch_free(act_nxt, sl_b);
            ter_scratch_free(act_cur, sl_a);
        }
    }

    uint32_t filled_cnt = 0u;
    double sum_w = 0.0, max_depth = 0.0, pk = 0.0;
    ter_ssq q = {0.0, 0.0};
    for (size_t i = 0u; i < N; i++) {
        float w = filled_out[i];
        if (!isfinite(w)) return BM_ERR_RANGE;
        if (w > dem[i]) {
            double diff = (double)w - (double)dem[i];
            filled_cnt++;
            if (diff > max_depth) max_depth = diff;
        }
        sum_w += (double)w;
        double aw = fabs((double)w);
        if (aw > pk) pk = aw;
        q = ssq_add_d(q, (double)w);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)N;
        info->iterations = iters;
        info->counts[0] = (uint32_t)N;
        info->counts[1] = filled_cnt;
        info->total_value = sum_w;
        info->aux_value = max_depth;
        info->output_rms = ssq_rms_d(q, N);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. D8 & Tarboton D-Infinity Flow Direction, Upstream Accumulation & TWI
// ---------------------------------------------------------------------------

static const int k_d8_dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
static const int k_d8_dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};

// Tarboton 1997 facet table: cardinal dir (0..7), diagonal dir (0..7),
// base angle quadrant & sign.
static const uint8_t k_dinf_card[8] = {0, 2, 2, 4, 4, 6, 6, 0};
static const uint8_t k_dinf_diag[8] = {1, 1, 3, 3, 5, 5, 7, 7};
static const uint8_t k_dinf_card_x[8] = {1, 0, 0, 1, 1, 0, 0, 1}; // 1 => d1=cx, d2=cy
static const float k_dinf_af[8] = {0.0f, 1.0f, 1.0f, 2.0f, 2.0f, 3.0f, 3.0f, 4.0f};
static const float k_dinf_ac[8] = {1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f};

// Packed outflow descriptor for one cell:
//   dir_pack = (d1_plus1) | (d2_plus1 << 8)  (0 = none, 1..8 = neighbor k+1)
//   w1 in [0, 1] (for D8, w1 = 1.0f if d1 > 0, d2 = 0)
typedef struct ter_flow_dir_job {
    const float *dem;
    uint16_t *dir_pack;
    float *w1_arr;
    float *tan_b;
    uint32_t *dir_d8_out;
    float *dir_dinf_out;
    uint32_t H, Wd;
    float cx, cy, dmax;
    bm_terrain_flow_kind kind;
    uint32_t n_threads;
} ter_flow_dir_job;

static void flow_dir_worker(void *vctx, uint32_t tid)
{
    ter_flow_dir_job *job = (ter_flow_dir_job *)vctx;
    const uint32_t H = job->H, Wd = job->Wd;
    const float rx = job->cx / job->dmax;
    const float ry = job->cy / job->dmax;
    const float rdiag = hypot_safe_f(rx, ry);
    const float rdist[8] = {rx, rdiag, ry, rdiag, rx, rdiag, ry, rdiag};
    const float ang_xy = atan2f(ry, rx);
    const float ang_yx = atan2f(rx, ry);
    uint32_t y0 = (uint32_t)(((uint64_t)H * tid) / job->n_threads);
    uint32_t y1 = (uint32_t)(((uint64_t)H * (tid + 1u)) / job->n_threads);

    for (uint32_t y = y0; y < y1; y++) {
        for (uint32_t x = 0u; x < Wd; x++) {
            size_t idx = (size_t)y * Wd + x;
            if (y == 0u || y == H - 1u || x == 0u || x == Wd - 1u) {
                job->dir_pack[idx] = 0u;
                if (job->w1_arr) job->w1_arr[idx] = 0.0f;
                if (job->tan_b) job->tan_b[idx] = 0.0f;
                if (job->dir_d8_out) job->dir_d8_out[idx] = BM_TERRAIN_D8_OUTLET;
                if (job->dir_dinf_out) job->dir_dinf_out[idx] = -1.0f;
                continue;
            }
            float zc = job->dem[idx];
            if (job->kind == BM_TERRAIN_FLOW_D8) {
                float best_s = 0.0f;
                uint32_t best_d = 0u;
                int ovf_dz = 0;
                for (uint32_t k = 0u; k < 8u; k++) {
                    float zn = job->dem[(size_t)((int)y + k_d8_dy[k]) * Wd +
                                        (size_t)((int)x + k_d8_dx[k])];
                    if (zc > zn && !isfinite(zc - zn)) {
                        ovf_dz = 1;
                        break;
                    }
                }
                for (uint32_t k = 0u; k < 8u; k++) {
                    float zn = job->dem[(size_t)((int)y + k_d8_dy[k]) * Wd +
                                        (size_t)((int)x + k_d8_dx[k])];
                    float dz = ovf_dz ? (0.5f * zc - 0.5f * zn) : (zc - zn);
                    if (dz > 0.0f) {
                        float s = dz / rdist[k];
                        if (s > best_s) {
                            best_s = s;
                            best_d = k + 1u;
                        }
                    }
                }
                job->dir_pack[idx] = (uint16_t)best_d;
                if (job->tan_b) {
                    float tb = ovf_dz ? (best_s / (0.5f * job->dmax))
                                      : (best_s / job->dmax);
                    job->tan_b[idx] = isfinite(tb) ? tb : FLT_MAX;
                }
                if (job->dir_d8_out) job->dir_d8_out[idx] = best_d;
            } else {
                float best_s = 0.0f;
                uint32_t best_d1 = 0u, best_d2 = 0u;
                float best_w1 = 0.0f, best_ang = -1.0f;
                int ovf_dinf = 0;
                for (uint32_t k = 0u; k < 8u; k++) {
                    float zn = job->dem[(size_t)((int)y + k_d8_dy[k]) * Wd +
                                        (size_t)((int)x + k_d8_dx[k])];
                    if (!isfinite(zc - zn) ||
                        !isfinite(zn - job->dem[(size_t)((int)y + k_d8_dy[(k + 1u) & 7u]) * Wd +
                                                (size_t)((int)x + k_d8_dx[(k + 1u) & 7u])])) {
                        ovf_dinf = 1;
                        break;
                    }
                }
                for (uint32_t f = 0u; f < 8u; f++) {
                    uint32_t kc = k_dinf_card[f], kd = k_dinf_diag[f];
                    float e1 = job->dem[(size_t)((int)y + k_d8_dy[kc]) * Wd +
                                        (size_t)((int)x + k_d8_dx[kc])];
                    float e2 = job->dem[(size_t)((int)y + k_d8_dy[kd]) * Wd +
                                        (size_t)((int)x + k_d8_dx[kd])];
                    float d1 = k_dinf_card_x[f] ? rx : ry;
                    float d2 = k_dinf_card_x[f] ? ry : rx;
                    float amax = k_dinf_card_x[f] ? ang_xy : ang_yx;
                    float dz1 = ovf_dinf ? (0.5f * zc - 0.5f * e1) : (zc - e1);
                    float dz2 = ovf_dinf ? (0.5f * e1 - 0.5f * e2) : (e1 - e2);
                    float dze = ovf_dinf ? (0.5f * zc - 0.5f * e2) : (zc - e2);
                    float s1 = dz1 / d1;
                    float s2 = dz2 / d2;
                    float fs = 0.0f, fr = 0.0f, fw1 = 0.0f;
                    uint32_t fd1 = 0u, fd2 = 0u;
                    if (s1 > 0.0f && s2 > 0.0f) {
                        float r = atan2f(s2, s1);
                        if (r >= amax) {
                            fs = dze / rdiag;
                            fr = amax;
                            fd1 = kd + 1u;
                            fw1 = 1.0f;
                        } else {
                            fs = hypot_safe_f(s1, s2);
                            fr = r;
                            float wd = r / amax;
                            if (wd <= 0.0f) {
                                fd1 = kc + 1u; fw1 = 1.0f;
                            } else if (wd >= 1.0f) {
                                fd1 = kd + 1u; fw1 = 1.0f;
                            } else {
                                fd1 = kc + 1u;
                                fd2 = kd + 1u;
                                fw1 = 1.0f - wd;
                            }
                        }
                    } else {
                        float sc = (zc > e1) ? (dz1 / d1) : 0.0f;
                        float sd = (zc > e2) ? (dze / rdiag) : 0.0f;
                        if (sc >= sd && sc > 0.0f) {
                            fs = sc; fr = 0.0f; fd1 = kc + 1u; fw1 = 1.0f;
                        } else if (sd > 0.0f) {
                            fs = sd; fr = amax; fd1 = kd + 1u; fw1 = 1.0f;
                        }
                    }
                    if (fs > best_s) {
                        best_s = fs;
                        best_d1 = fd1;
                        best_d2 = fd2;
                        best_w1 = fw1;
                        float ang = k_dinf_af[f] * TER_HALF_PI_F + k_dinf_ac[f] * fr;
                        if (ang < 0.0f) ang += TER_TWO_PI_F;
                        if (ang >= TER_TWO_PI_F) ang = 0.0f;
                        best_ang = ang;
                    }
                }
                job->dir_pack[idx] = (uint16_t)(best_d1 | (best_d2 << 8));
                job->w1_arr[idx] = best_w1;
                if (job->tan_b) {
                    float tb = ovf_dinf ? (best_s / (0.5f * job->dmax))
                                        : (best_s / job->dmax);
                    job->tan_b[idx] = isfinite(tb) ? tb : FLT_MAX;
                }
                if (job->dir_dinf_out) job->dir_dinf_out[idx] = best_ang;
            }
        }
    }
}

typedef struct ter_flow_indeg_job {
    const uint16_t *dir_pack;
    uint32_t *indeg;
    uint32_t *acc_u32;
    float *acc_f32;
    uint32_t H, Wd;
    int is_d8;
    uint32_t n_threads;
} ter_flow_indeg_job;

static void flow_indeg_worker(void *vctx, uint32_t tid)
{
    ter_flow_indeg_job *job = (ter_flow_indeg_job *)vctx;
    const uint32_t H = job->H, Wd = job->Wd;
    uint32_t y0 = (uint32_t)(((uint64_t)H * tid) / job->n_threads);
    uint32_t y1 = (uint32_t)(((uint64_t)H * (tid + 1u)) / job->n_threads);
    for (uint32_t y = y0; y < y1; y++) {
        for (uint32_t x = 0u; x < Wd; x++) {
            uint32_t deg = 0u;
            for (uint32_t k = 0u; k < 8u; k++) {
                int nx = (int)x + k_d8_dx[k], ny = (int)y + k_d8_dy[k];
                if (nx < 0 || ny < 0 || (uint32_t)nx >= Wd || (uint32_t)ny >= H) {
                    continue;
                }
                uint32_t opp = ((k + 4u) & 7u) + 1u;
                uint16_t pk = job->dir_pack[(size_t)ny * Wd + (size_t)nx];
                if ((pk & 0xFFu) == opp || (pk >> 8) == opp) deg++;
            }
            size_t idx = (size_t)y * Wd + x;
            job->indeg[idx] = deg;
            if (job->is_d8) job->acc_u32[idx] = 1u;
            else job->acc_f32[idx] = 1.0f;
        }
    }
}

#define TER_CPU_FLOW_TILE 64u

typedef struct ter_flow_kahn_job {
    const uint16_t *dir_pack;
    const float *w1_arr;
    uint32_t *indeg;
    uint32_t *acc_u32;
    float *acc_f32;
    uint8_t *active_cur;
    _Atomic uint8_t *active_next;
    uint32_t H, Wd, ntx, nty;
    uint32_t color;
    int is_d8;
    uint32_t n_threads;
    _Atomic uint32_t any_peeled;
} ter_flow_kahn_job;

static void flow_kahn_color_worker(void *vctx, uint32_t tid)
{
    ter_flow_kahn_job *job = (ter_flow_kahn_job *)vctx;
    const uint32_t H = job->H, Wd = job->Wd;
    const uint32_t ntx = job->ntx, nty = job->nty;
    const uint32_t cy = job->color >> 1, cx = job->color & 1u;
    const uint32_t n_ty = (nty > cy) ? ((nty - cy + 1u) >> 1) : 0u;
    const uint32_t n_tx = (ntx > cx) ? ((ntx - cx + 1u) >> 1) : 0u;
    const uint32_t total = n_ty * n_tx;
    if (total == 0u) return;
    uint32_t t0 = (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t t1 = (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    uint32_t local_peeled = 0u;
    uint32_t lq[TER_CPU_FLOW_TILE * TER_CPU_FLOW_TILE];

    for (uint32_t ti = t0; ti < t1; ti++) {
        uint32_t ty = cy + 2u * (ti / n_tx);
        uint32_t tx = cx + 2u * (ti % n_tx);
        uint32_t tile_id = ty * ntx + tx;
        if (job->active_cur[tile_id] == 0u) continue;
        job->active_cur[tile_id] = 0u;

        uint32_t y_lo = ty * TER_CPU_FLOW_TILE;
        uint32_t y_hi = y_lo + TER_CPU_FLOW_TILE;
        if (y_hi > H) y_hi = H;
        uint32_t x_lo = tx * TER_CPU_FLOW_TILE;
        uint32_t x_hi = x_lo + TER_CPU_FLOW_TILE;
        if (x_hi > Wd) x_hi = Wd;

        uint32_t qh = 0u, qt = 0u;
        for (uint32_t y = y_lo; y < y_hi; y++) {
            for (uint32_t x = x_lo; x < x_hi; x++) {
                uint32_t idx = y * Wd + x;
                if (job->indeg[idx] == 0u) {
                    job->indeg[idx] = UINT32_MAX;
                    lq[qt++] = idx;
                }
            }
        }
        if (qt == 0u) continue;
        local_peeled = 1u;

        while (qh < qt) {
            uint32_t u = lq[qh++];
            uint16_t pk = job->dir_pack[u];
            if (pk == 0u) continue;
            uint32_t uy = u / Wd, ux = u - uy * Wd;
            uint32_t d1 = pk & 0xFFu;
            uint32_t d2 = pk >> 8;
            if (job->is_d8) {
                uint32_t k = d1 - 1u;
                uint32_t vx = (uint32_t)((int)ux + k_d8_dx[k]);
                uint32_t vy = (uint32_t)((int)uy + k_d8_dy[k]);
                uint32_t v = vy * Wd + vx;
                job->acc_u32[v] += job->acc_u32[u];
                uint32_t nd = --job->indeg[v];
                if (nd == 0u) {
                    if (vx >= x_lo && vx < x_hi && vy >= y_lo && vy < y_hi) {
                        job->indeg[v] = UINT32_MAX;
                        lq[qt++] = v;
                    } else {
                        uint32_t vtid = (vy / TER_CPU_FLOW_TILE) * ntx +
                                        (vx / TER_CPU_FLOW_TILE);
                        atomic_store_explicit(&job->active_next[vtid], 1u,
                                              memory_order_relaxed);
                    }
                }
            } else {
                float au = job->acc_f32[u];
                float w1 = job->w1_arr[u];
                uint32_t ds[2] = {d1, d2};
                float ws[2] = {w1, 1.0f - w1};
                uint32_t cnt = d2 != 0u ? 2u : 1u;
                for (uint32_t s = 0u; s < cnt; s++) {
                    uint32_t k = ds[s] - 1u;
                    uint32_t vx = (uint32_t)((int)ux + k_d8_dx[k]);
                    uint32_t vy = (uint32_t)((int)uy + k_d8_dy[k]);
                    uint32_t v = vy * Wd + vx;
                    job->acc_f32[v] += ws[s] * au;
                    uint32_t nd = --job->indeg[v];
                    if (nd == 0u) {
                        if (vx >= x_lo && vx < x_hi && vy >= y_lo && vy < y_hi) {
                            job->indeg[v] = UINT32_MAX;
                            lq[qt++] = v;
                        } else {
                            uint32_t vtid = (vy / TER_CPU_FLOW_TILE) * ntx +
                                            (vx / TER_CPU_FLOW_TILE);
                            atomic_store_explicit(&job->active_next[vtid], 1u,
                                              memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }
    if (local_peeled != 0u) {
        atomic_store_explicit(&job->any_peeled, 1u, memory_order_relaxed);
    }
}

bm_status bm_cpu_terrain_flow_accum_f32(
    const float *dem, float *accum_out, uint32_t *dir_d8_out,
    float *dir_dinf_out, float *twi_out, const bm_terrain_flow_params *params,
    bm_terrain_info *info)
{
    bm_status st = bm_terrain_flow_params_check(params);
    if (st != BM_OK) return st;
    if (dem == NULL || accum_out == NULL) return BM_ERR_ARG;
    if (params->kind == BM_TERRAIN_FLOW_D8 && dir_dinf_out != NULL) {
        return BM_ERR_ARG;
    }
    if (params->kind == BM_TERRAIN_FLOW_DINF && dir_d8_out != NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t H = params->height, Wd = params->width;
    const size_t N = (size_t)H * Wd;
    const size_t nb = N * 4u;
    ter_ptr_range outs[4] = {
        {accum_out, nb},
        {dir_d8_out, dir_d8_out ? nb : 0u},
        {dir_dinf_out, dir_dinf_out ? nb : 0u},
        {twi_out, twi_out ? nb : 0u},
    };
    ter_ptr_range ins[1] = {{dem, nb}};
    if (check_cpu_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

    if (validate_f32_finite(dem, N) != 0u) return BM_ERR_NONFINITE;

    const int is_d8 = (params->kind == BM_TERRAIN_FLOW_D8);
    int sl_dp = -1, sl_w1 = -1, sl_tb = -1, sl_id = -1, sl_au = -1, sl_ac = -1,
        sl_an = -1;
    uint16_t *dir_pack =
        (uint16_t *)ter_scratch_alloc(N * sizeof(uint16_t), &sl_dp);
    float *w1_arr =
        !is_d8 ? (float *)ter_scratch_alloc(N * sizeof(float), &sl_w1) : NULL;
    float *tan_b =
        twi_out != NULL ? (float *)ter_scratch_alloc(N * sizeof(float), &sl_tb)
                        : NULL;
    uint32_t *indeg =
        (uint32_t *)ter_scratch_alloc(N * sizeof(uint32_t), &sl_id);
    uint32_t *acc_u32 =
        is_d8 ? (uint32_t *)ter_scratch_alloc(N * sizeof(uint32_t), &sl_au)
              : NULL;

    uint32_t ntx = (Wd + TER_CPU_FLOW_TILE - 1u) / TER_CPU_FLOW_TILE;
    uint32_t nty = (H + TER_CPU_FLOW_TILE - 1u) / TER_CPU_FLOW_TILE;
    size_t ntiles = (size_t)ntx * nty;
    uint8_t *act_cur = (uint8_t *)ter_scratch_alloc(ntiles, &sl_ac);
    _Atomic uint8_t *act_nxt =
        (_Atomic uint8_t *)ter_scratch_alloc(ntiles, &sl_an);

    if (dir_pack == NULL || (!is_d8 && w1_arr == NULL) ||
        (twi_out != NULL && tan_b == NULL) || indeg == NULL ||
        (is_d8 && acc_u32 == NULL) || act_cur == NULL || act_nxt == NULL) {
        ter_scratch_free(act_nxt, sl_an);
        ter_scratch_free(act_cur, sl_ac);
        ter_scratch_free(acc_u32, sl_au);
        ter_scratch_free(indeg, sl_id);
        ter_scratch_free(tan_b, sl_tb);
        ter_scratch_free(w1_arr, sl_w1);
        ter_scratch_free(dir_pack, sl_dp);
        return BM_ERR_MEMORY;
    }

    uint32_t nt = resolve_threads(params->threads, H, 16u);
    ter_flow_dir_job djob = {
        dem, dir_pack, w1_arr, tan_b, dir_d8_out, dir_dinf_out, H, Wd,
        params->cell_x, params->cell_y, fmaxf(params->cell_x, params->cell_y),
        params->kind, nt};
    if (nt == 1u) flow_dir_worker(&djob, 0u);
    else bm_sme_pool_run(flow_dir_worker, &djob, nt);

    ter_flow_indeg_job ijob = {dir_pack, indeg, acc_u32, accum_out, H, Wd, is_d8, nt};
    if (nt == 1u) flow_indeg_worker(&ijob, 0u);
    else bm_sme_pool_run(flow_indeg_worker, &ijob, nt);

    memset(act_cur, 1, ntiles);
    for (size_t i = 0u; i < ntiles; i++) atomic_init(&act_nxt[i], 0u);
    ter_flow_kahn_job kjob;
    memset(&kjob, 0, sizeof kjob);
    kjob.dir_pack = dir_pack;
    kjob.w1_arr = w1_arr;
    kjob.indeg = indeg;
    kjob.acc_u32 = acc_u32;
    kjob.acc_f32 = accum_out;
    kjob.active_cur = act_cur;
    kjob.active_next = act_nxt;
    kjob.H = H;
    kjob.Wd = Wd;
    kjob.ntx = ntx;
    kjob.nty = nty;
    kjob.is_d8 = is_d8;
    kjob.n_threads = nt;
    atomic_init(&kjob.any_peeled, 0u);

    uint32_t levels = 0u;
    for (;;) {
        atomic_store_explicit(&kjob.any_peeled, 0u, memory_order_relaxed);
        for (uint32_t col = 0u; col < 4u; col++) {
            kjob.color = col;
            if (nt == 1u) flow_kahn_color_worker(&kjob, 0u);
            else bm_sme_pool_run(flow_kahn_color_worker, &kjob, nt);
        }
        if (atomic_load_explicit(&kjob.any_peeled, memory_order_relaxed) == 0u) {
            break;
        }
        levels++;
        for (size_t i = 0u; i < ntiles; i++) {
            if (act_nxt[i] != 0u) {
                act_cur[i] = 1u;
                act_nxt[i] = 0u;
            }
        }
    }

    const double log_cell_len =
        0.5 * log((double)params->cell_x) + 0.5 * log((double)params->cell_y);
    uint32_t outlet_cnt = 0u;
    double outlet_mass = 0.0, sum_a = 0.0, pk = 0.0;
    ter_ssq q = {0.0, 0.0};
    for (size_t i = 0u; i < N; i++) {
        float a = is_d8 ? (float)acc_u32[i] : accum_out[i];
        if (is_d8) accum_out[i] = a;
        if (dir_pack[i] == 0u) {
            outlet_cnt++;
            outlet_mass += is_d8 ? (double)acc_u32[i] : (double)a;
        }
        if (twi_out != NULL) {
            double tb = (double)tan_b[i];
            if (!isfinite(tb) || tb < (double)params->min_slope) {
                tb = (double)params->min_slope;
            }
            double twi = log((double)a) + log_cell_len - log(tb);
            twi_out[i] = (float)twi;
        }
        sum_a += (double)a;
        if ((double)a > pk) pk = (double)a;
        q = ssq_add_d(q, (double)a);
    }

    ter_scratch_free(act_nxt, sl_an);
    ter_scratch_free(act_cur, sl_ac);
    ter_scratch_free(acc_u32, sl_au);
    ter_scratch_free(indeg, sl_id);
    ter_scratch_free(tan_b, sl_tb);
    ter_scratch_free(w1_arr, sl_w1);
    ter_scratch_free(dir_pack, sl_dp);

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)N;
        info->iterations = levels;
        info->counts[0] = (uint32_t)N;
        info->counts[1] = outlet_cnt;
        info->total_value = sum_a;
        info->aux_value = outlet_mass;
        info->output_rms = ssq_rms_d(q, N);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. Whole-Machine 3D Viewshed & Horizon-Angle Line-of-Sight (Exact Hi-Z)
// ---------------------------------------------------------------------------

static uint32_t validate_observers(const float *obs, uint32_t K, uint32_t H,
                                   uint32_t Wd)
{
    uint32_t fl = 0u;
    for (uint32_t k = 0u; k < K; k++) {
        float ox = obs[4u * k + 0u];
        float oy = obs[4u * k + 1u];
        float oh = obs[4u * k + 2u];
        float mr = obs[4u * k + 3u];
        if (!isfinite(ox) || !isfinite(oy) || !isfinite(oh) || !isfinite(mr)) {
            fl |= TER_ST_NONFINITE;
        } else if (ox < 0.0f || ox > (float)(Wd - 1u) || oy < 0.0f ||
                   oy > (float)(H - 1u) || oh < 0.0f || mr < 0.0f) {
            fl |= TER_ST_RANGE;
        }
    }
    return fl;
}

static inline float sample_bilinear_dem(const float *dem, uint32_t H,
                                        uint32_t Wd, float x, float y)
{
    uint32_t x0 = (uint32_t)x;
    uint32_t y0 = (uint32_t)y;
    if (x0 >= Wd) x0 = Wd - 1u;
    if (y0 >= H) y0 = H - 1u;
    uint32_t x1 = x0 + 1u < Wd ? x0 + 1u : x0;
    uint32_t y1 = y0 + 1u < H ? y0 + 1u : y0;
    float fx = x - (float)x0;
    float fy = y - (float)y0;
    if (fx < 0.0f) fx = 0.0f;
    if (fx > 1.0f) fx = 1.0f;
    if (fy < 0.0f) fy = 0.0f;
    if (fy > 1.0f) fy = 1.0f;
    float z00 = dem[(size_t)y0 * Wd + x0];
    float z10 = dem[(size_t)y0 * Wd + x1];
    float z01 = dem[(size_t)y1 * Wd + x0];
    float z11 = dem[(size_t)y1 * Wd + x1];
    float a = (1.0f - fx) * z00 + fx * z10;
    float b = (1.0f - fx) * z01 + fx * z11;
    return (1.0f - fy) * a + fy * b;
}

static inline float curv_drop_f(float dist_m, uint32_t use_curv, float R,
                                float ref_k)
{
    if (use_curv == 0u || R <= 0.0f) return 0.0f;
    return 0.5f * (1.0f - ref_k) * (dist_m / R) * dist_m;
}

typedef struct ter_hiz_pyr {
    float *lvl[4]; // lvl[0]=2x2, lvl[1]=4x4, lvl[2]=8x8, lvl[3]=16x16
    uint32_t h[4], w[4];
    int slot;
    void *base;
} ter_hiz_pyr;

static int build_hiz_pyramid(const float *dem, uint32_t H, uint32_t Wd,
                             ter_hiz_pyr *pyr)
{
    memset(pyr, 0, sizeof *pyr);
    pyr->slot = -1;
    size_t tot = 0u;
    uint32_t ph = H, pw = Wd;
    for (int l = 0; l < 4; l++) {
        ph = (ph + 1u) >> 1;
        pw = (pw + 1u) >> 1;
        pyr->h[l] = ph;
        pyr->w[l] = pw;
        tot += (size_t)ph * pw;
    }
    float *buf = (float *)ter_scratch_alloc(tot * sizeof(float), &pyr->slot);
    if (buf == NULL) return 0;
    pyr->base = buf;
    size_t off = 0u;
    for (int l = 0; l < 4; l++) {
        pyr->lvl[l] = buf + off;
        off += (size_t)pyr->h[l] * pyr->w[l];
    }
    const float *src = dem;
    uint32_t sh = H, sw = Wd;
    for (int l = 0; l < 4; l++) {
        float *dst = pyr->lvl[l];
        uint32_t dh = pyr->h[l], dw = pyr->w[l];
        for (uint32_t y = 0u; y < dh; y++) {
            uint32_t sy0 = y << 1;
            uint32_t sy1 = sy0 + 1u < sh ? sy0 + 1u : sy0;
            const float *r0 = src + (size_t)sy0 * sw;
            const float *r1 = src + (size_t)sy1 * sw;
            float *dr = dst + (size_t)y * dw;
            for (uint32_t x = 0u; x < dw; x++) {
                uint32_t sx0 = x << 1;
                uint32_t sx1 = sx0 + 1u < sw ? sx0 + 1u : sx0;
                float m0 = fmaxf(r0[sx0], r0[sx1]);
                float m1 = fmaxf(r1[sx0], r1[sx1]);
                dr[x] = fmaxf(m0, m1);
            }
        }
        src = dst;
        sh = dh;
        sw = dw;
    }
    return 1;
}

static inline float hiz_box_max(const float *lvl, uint32_t lh, uint32_t lw,
                                uint32_t shift, uint32_t x0, uint32_t x1,
                                uint32_t y0, uint32_t y1)
{
    uint32_t bx0 = x0 >> shift, bx1 = x1 >> shift;
    uint32_t by0 = y0 >> shift, by1 = y1 >> shift;
    if (bx1 >= lw) bx1 = lw - 1u;
    if (by1 >= lh) by1 = lh - 1u;
    float mx = -FLT_MAX;
    for (uint32_t by = by0; by <= by1; by++) {
        const float *r = lvl + (size_t)by * lw;
        for (uint32_t bx = bx0; bx <= bx1; bx++) {
            if (r[bx] > mx) mx = r[bx];
        }
    }
    return mx;
}

static inline int viewshed_ray_exact(
    const float *dem, const ter_hiz_pyr *pyr, uint32_t H, uint32_t Wd,
    float ox, float oy, uint32_t oix, uint32_t oiy, float z_obs,
    float max_rad_m, uint32_t tx, uint32_t ty, float cx, float cy,
    float tgt_agl, uint32_t use_curv, float R, float ref_k, int want_clr,
    float *clr_out, uint32_t *fl_out)
{
    float dx_c = (float)tx - ox;
    float dy_c = (float)ty - oy;
    float dist_m = hypot_safe_f(dx_c * cx, dy_c * cy);
    if (!isfinite(dist_m)) {
        *fl_out |= TER_ST_RANGE;
        if (clr_out) *clr_out = 0.0f;
        return 0;
    }
    if (max_rad_m > 0.0f && dist_m > max_rad_m) {
        if (clr_out) *clr_out = 0.0f;
        return 0;
    }
    float z_tgt = dem[(size_t)ty * Wd + tx] + tgt_agl -
                  curv_drop_f(dist_m, use_curv, R, ref_k);
    if (!isfinite(z_tgt)) {
        *fl_out |= TER_ST_RANGE;
        if (clr_out) *clr_out = 0.0f;
        return 0;
    }
    float span_c = fmaxf(fabsf(dx_c), fabsf(dy_c));
    uint32_t n_steps = (uint32_t)ceilf(span_c);
    if (n_steps <= 1u) {
        if (clr_out) *clr_out = z_tgt - z_obs;
        return 1;
    }

    const float dz_tgt = z_tgt - z_obs;
    if (!isfinite(dz_tgt)) {
        *fl_out |= TER_ST_RANGE;
        if (clr_out) *clr_out = 0.0f;
        return 0;
    }
    const float inv_n = 1.0f / (float)n_steps;
    const float curv_sign = (use_curv != 0u && R > 0.0f) ? (1.0f - ref_k) : 0.0f;
    float max_ratio = -FLT_MAX;
    int vis = 1;

    uint32_t s = 1u;
    while (s < n_steps) {
        // 16-step Hi-Z chunk rejection (exact)
        uint32_t s_end = s + 15u;
        if (s_end >= n_steps) s_end = n_steps - 1u;
        if (s_end - s >= 7u) {
            float t0 = (float)s * inv_n, t1 = (float)s_end * inv_n;
            float px0 = fmaf(t0, dx_c, ox), py0 = fmaf(t0, dy_c, oy);
            float px1 = fmaf(t1, dx_c, ox), py1 = fmaf(t1, dy_c, oy);
            uint32_t ix0 = (uint32_t)floorf(fminf(px0, px1) + 0.5f);
            uint32_t ix1 = (uint32_t)floorf(fmaxf(px0, px1) + 0.5f);
            uint32_t iy0 = (uint32_t)floorf(fminf(py0, py1) + 0.5f);
            uint32_t iy1 = (uint32_t)floorf(fmaxf(py0, py1) + 0.5f);
            if (ix1 >= Wd) ix1 = Wd - 1u;
            if (iy1 >= H) iy1 = H - 1u;
            float bmax = hiz_box_max(pyr->lvl[3], pyr->h[3], pyr->w[3], 4u,
                                     ix0, ix1, iy0, iy1);
            float d0 = t0 * dist_m, d1 = t1 * dist_m;
            float cmin = curv_sign >= 0.0f
                             ? curv_drop_f(d0, use_curv, R, ref_k)
                             : curv_drop_f(d1, use_curv, R, ref_k);
            float z_eff_hi = bmax - cmin;
            if (!want_clr) {
                float los_lo = z_obs + fminf(t0 * dz_tgt, t1 * dz_tgt);
                if (z_eff_hi <= los_lo) {
                    s = s_end + 1u;
                    continue;
                }
            } else if (max_ratio > -0.5f * FLT_MAX) {
                float dz_hi = z_eff_hi - z_obs;
                float r_upper = dz_hi >= 0.0f ? (dz_hi / t0) : (dz_hi / t1);
                if (r_upper <= max_ratio) {
                    s = s_end + 1u;
                    continue;
                }
            }
        }

        // Exact step-by-step evaluation over [s, s_end]
        for (uint32_t k = s; k <= s_end; k++) {
            float t = (float)k * inv_n;
            float px = fmaf(t, dx_c, ox);
            float py = fmaf(t, dy_c, oy);
            uint32_t ix = (uint32_t)floorf(px + 0.5f);
            uint32_t iy = (uint32_t)floorf(py + 0.5f);
            if (ix >= Wd) ix = Wd - 1u;
            if (iy >= H) iy = H - 1u;
            if ((ix == oix && iy == oiy) || (ix == tx && iy == ty)) continue;
            float d_s = t * dist_m;
            float z_s = dem[(size_t)iy * Wd + ix] -
                        curv_drop_f(d_s, use_curv, R, ref_k);
            float dz_s = z_s - z_obs;
            if (!isfinite(dz_s)) {
                *fl_out |= TER_ST_RANGE;
                vis = 0;
                break;
            }
            if (!want_clr) {
                if (dz_s > t * dz_tgt) {
                    vis = 0;
                    break;
                }
            } else {
                float rat = dz_s / t;
                if (rat > max_ratio) max_ratio = rat;
                if (dz_s > t * dz_tgt) vis = 0;
            }
        }
        if (!want_clr && vis == 0) break;
        s = s_end + 1u;
    }

    if (want_clr && clr_out != NULL) {
        float clr = (max_ratio <= -0.5f * FLT_MAX) ? dz_tgt : (dz_tgt - max_ratio);
        if (!isfinite(clr)) { *fl_out |= TER_ST_RANGE; clr = 0.0f; }
        *clr_out = clr;
    }
    return vis;
}

typedef struct ter_view_job {
    const float *dem;
    const ter_hiz_pyr *pyr;
    const float *observers;
    float obs_z[BM_TERRAIN_MAX_VIEWSHED_OBS];
    uint32_t obs_ix[BM_TERRAIN_MAX_VIEWSHED_OBS];
    uint32_t obs_iy[BM_TERRAIN_MAX_VIEWSHED_OBS];
    float *vis_out;
    float *clr_out;
    uint32_t H, Wd, K;
    uint32_t y0, y1;
    uint32_t k0, k1;
    float cx, cy, tgt_agl, R, ref_k;
    uint32_t use_curv;
    bm_terrain_viewshed_mode mode;
    uint32_t n_threads;
    _Atomic uint32_t status_flags;
    uint32_t t_vis_cnt[BM_SME_MAX_THREADS];
    double t_sum[BM_SME_MAX_THREADS];
    ter_ssq t_ssq[BM_SME_MAX_THREADS];
    double t_peak[BM_SME_MAX_THREADS];
} ter_view_job;

static void view_worker(void *vctx, uint32_t tid)
{
    ter_view_job *job = (ter_view_job *)vctx;
    const uint32_t H = job->H, Wd = job->Wd;
    const int want_clr = (job->clr_out != NULL);
    const uint32_t n_rows = job->y1 - job->y0;
    const uint32_t n_obs = job->k1 - job->k0;
    const uint32_t total = (job->mode == BM_TERRAIN_VIEW_CUMULATIVE)
                               ? n_rows
                               : (n_obs * n_rows);
    uint32_t s0 = (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t s1 = (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    uint32_t lfl = 0u, lvis = 0u;
    double lsum = 0.0, lpeak = 0.0;
    ter_ssq lssq = {0.0, 0.0};

    if (job->mode == BM_TERRAIN_VIEW_CUMULATIVE) {
        for (uint32_t r = s0; r < s1; r++) {
            uint32_t y = job->y0 + r;
            size_t roff = (size_t)y * Wd;
            for (uint32_t x = 0u; x < Wd; x++) {
                uint32_t cnt = 0u;
                float best_clr = -FLT_MAX;
                for (uint32_t k = 0u; k < job->K; k++) {
                    float clr = 0.0f;
                    int v = viewshed_ray_exact(
                        job->dem, job->pyr, H, Wd, job->observers[4u * k + 0u],
                        job->observers[4u * k + 1u], job->obs_ix[k],
                        job->obs_iy[k], job->obs_z[k],
                        job->observers[4u * k + 3u], x, y, job->cx, job->cy,
                        job->tgt_agl, job->use_curv, job->R, job->ref_k,
                        want_clr, want_clr ? &clr : NULL, &lfl);
                    cnt += (uint32_t)v;
                    if (want_clr && clr > best_clr) best_clr = clr;
                }
                float vf = (float)cnt;
                job->vis_out[roff + x] = vf;
                if (want_clr) job->clr_out[roff + x] = best_clr;
                if (cnt > 0u) lvis++;
                lsum += (double)vf;
                if ((double)vf > lpeak) lpeak = (double)vf;
                lssq = ssq_add_d(lssq, (double)vf);
            }
        }
    } else {
        const size_t plane = (size_t)H * Wd;
        for (uint32_t item = s0; item < s1; item++) {
            uint32_t k = job->k0 + item / n_rows;
            uint32_t y = job->y0 + item % n_rows;
            size_t roff = (size_t)k * plane + (size_t)y * Wd;
            float ox = job->observers[4u * k + 0u];
            float oy = job->observers[4u * k + 1u];
            float mr = job->observers[4u * k + 3u];
            for (uint32_t x = 0u; x < Wd; x++) {
                float clr = 0.0f;
                int v = viewshed_ray_exact(
                    job->dem, job->pyr, H, Wd, ox, oy, job->obs_ix[k],
                    job->obs_iy[k], job->obs_z[k], mr, x, y, job->cx, job->cy,
                    job->tgt_agl, job->use_curv, job->R, job->ref_k, want_clr,
                    want_clr ? &clr : NULL, &lfl);
                float vf = (float)v;
                job->vis_out[roff + x] = vf;
                if (want_clr) job->clr_out[roff + x] = clr;
                if (v != 0) lvis++;
                lsum += (double)vf;
                if ((double)vf > lpeak) lpeak = (double)vf;
                lssq = ssq_add_d(lssq, (double)vf);
            }
        }
    }
    if (lfl != 0u) atomic_fetch_or_explicit(&job->status_flags, lfl, memory_order_relaxed);
    job->t_vis_cnt[tid] = lvis;
    job->t_sum[tid] = lsum;
    job->t_ssq[tid] = lssq;
    job->t_peak[tid] = lpeak;
}

TER_HIDDEN bm_status bm_terrain_cpu_viewshed_range(
    const float *dem, const float *observers, float *vis_out,
    float *clearance_out, const bm_terrain_viewshed_params *params, uint32_t y0,
    uint32_t y1, uint32_t k0, uint32_t k1, uint32_t *vis_cnt_out,
    double *sum_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    const uint32_t H = params->height, Wd = params->width, K = params->n_observers;
    uint32_t fl = validate_f32_finite(dem, (size_t)H * Wd) |
                  validate_observers(observers, K, H, Wd);
    if (fl != 0u) return flags_to_status(fl);
    if (y1 <= y0 || k1 <= k0) {
        if (vis_cnt_out) *vis_cnt_out = 0u;
        if (sum_out) *sum_out = 0.0;
        if (ssq_sc_out) *ssq_sc_out = 0.0;
        if (ssq_ss_out) *ssq_ss_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }

    ter_hiz_pyr pyr;
    if (!build_hiz_pyramid(dem, H, Wd, &pyr)) return BM_ERR_MEMORY;

    ter_view_job job;
    memset(&job, 0, sizeof job);
    job.dem = dem;
    job.pyr = &pyr;
    job.observers = observers;
    job.vis_out = vis_out;
    job.clr_out = clearance_out;
    job.H = H;
    job.Wd = Wd;
    job.K = K;
    job.y0 = y0;
    job.y1 = y1;
    job.k0 = k0;
    job.k1 = k1;
    job.cx = params->cell_x;
    job.cy = params->cell_y;
    job.tgt_agl = params->target_height_agl;
    job.R = params->earth_radius;
    job.ref_k = params->refraction_coeff;
    job.use_curv = params->use_curvature;
    job.mode = params->view_mode;
    for (uint32_t k = 0u; k < K; k++) {
        float ox = observers[4u * k + 0u];
        float oy = observers[4u * k + 1u];
        float oh = observers[4u * k + 2u];
        float zg = sample_bilinear_dem(dem, H, Wd, ox, oy);
        float zo = zg + oh;
        if (!isfinite(zo)) {
            ter_scratch_free(pyr.base, pyr.slot);
            return BM_ERR_RANGE;
        }
        job.obs_z[k] = zo;
        uint32_t ix = (uint32_t)floorf(ox + 0.5f);
        uint32_t iy = (uint32_t)floorf(oy + 0.5f);
        job.obs_ix[k] = ix < Wd ? ix : Wd - 1u;
        job.obs_iy[k] = iy < H ? iy : H - 1u;
    }
    uint32_t work = (params->view_mode == BM_TERRAIN_VIEW_CUMULATIVE)
                        ? (y1 - y0)
                        : ((k1 - k0) * (y1 - y0));
    job.n_threads = resolve_threads(params->threads, work, 2u);
    atomic_init(&job.status_flags, 0u);

    if (job.n_threads == 1u) view_worker(&job, 0u);
    else bm_sme_pool_run(view_worker, &job, job.n_threads);

    ter_scratch_free(pyr.base, pyr.slot);

    uint32_t jfl = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (jfl != 0u) return flags_to_status(jfl);

    uint32_t vc = 0u;
    double s = 0.0, pk = 0.0;
    ter_ssq q = {0.0, 0.0};
    for (uint32_t t = 0u; t < job.n_threads; t++) {
        vc += job.t_vis_cnt[t];
        s += job.t_sum[t];
        if (job.t_peak[t] > pk) pk = job.t_peak[t];
        q = ssq_merge_d(q, job.t_ssq[t]);
    }
    if (vis_cnt_out) *vis_cnt_out = vc;
    if (sum_out) *sum_out = s;
    if (ssq_sc_out) *ssq_sc_out = q.sc;
    if (ssq_ss_out) *ssq_ss_out = q.ss;
    if (peak_out) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_terrain_viewshed_f32(
    const float *dem, const float *observers, float *vis_out,
    float *clearance_out, const bm_terrain_viewshed_params *params,
    bm_terrain_info *info)
{
    bm_status st = bm_terrain_viewshed_params_check(params);
    if (st != BM_OK) return st;
    if (dem == NULL || observers == NULL || vis_out == NULL) return BM_ERR_ARG;

    const size_t dem_n = (size_t)params->height * params->width;
    const size_t layers =
        params->view_mode == BM_TERRAIN_VIEW_PER_OBSERVER ? params->n_observers : 1u;
    const size_t out_n = layers * dem_n;
    ter_ptr_range outs[2] = {
        {vis_out, out_n * 4u},
        {clearance_out, clearance_out ? out_n * 4u : 0u},
    };
    ter_ptr_range ins[2] = {
        {dem, dem_n * 4u},
        {observers, (size_t)params->n_observers * 16u},
    };
    if (check_cpu_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    uint32_t vc = 0u;
    double s = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_terrain_cpu_viewshed_range(
        dem, observers, vis_out, clearance_out, params, 0u, params->height, 0u,
        params->n_observers, &vc, &s, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->height;
        info->counts[0] = (uint32_t)out_n;
        info->counts[1] = vc;
        info->total_value = s;
        info->aux_value = (double)vc;
        info->output_rms = ssq_rms_d((ter_ssq){sc, ss}, out_n);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 6. Batched Point-in-Polygon (PIP) & Spatial BBox Join (Balanced 2D BVH)
// ---------------------------------------------------------------------------

typedef struct ter_bbox2 {
    float x0, y0, x1, y1;
} ter_bbox2;

typedef struct ter_bvh2_node {
    ter_bbox2 box;
    uint32_t left;
    uint32_t right;
    uint32_t leaf_start;
    uint32_t leaf_count;
} ter_bvh2_node;

typedef struct ter_morton_item {
    uint32_t code;
    uint32_t poly_id;
} ter_morton_item;

static inline uint32_t part1by1_u16(uint32_t x)
{
    x &= 0x0000FFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    x = (x | (x << 2)) & 0x33333333u;
    x = (x | (x << 1)) & 0x55555555u;
    return x;
}

static int cmp_morton_item(const void *a, const void *b)
{
    const ter_morton_item *pa = (const ter_morton_item *)a;
    const ter_morton_item *pb = (const ter_morton_item *)b;
    if (pa->code != pb->code) return pa->code < pb->code ? -1 : 1;
    return pa->poly_id < pb->poly_id ? -1 : (pa->poly_id > pb->poly_id ? 1 : 0);
}

static uint32_t bvh2_build_rec(ter_bvh2_node *nodes, uint32_t *n_nodes,
                               const ter_morton_item *items,
                               const ter_bbox2 *pbox, uint32_t lo, uint32_t hi)
{
    uint32_t idx = (*n_nodes)++;
    ter_bbox2 bb = pbox[items[lo].poly_id];
    for (uint32_t i = lo + 1u; i < hi; i++) {
        const ter_bbox2 b = pbox[items[i].poly_id];
        if (b.x0 < bb.x0) bb.x0 = b.x0;
        if (b.y0 < bb.y0) bb.y0 = b.y0;
        if (b.x1 > bb.x1) bb.x1 = b.x1;
        if (b.y1 > bb.y1) bb.y1 = b.y1;
    }
    nodes[idx].box = bb;
    uint32_t cnt = hi - lo;
    if (cnt <= 4u) {
        nodes[idx].left = UINT32_MAX;
        nodes[idx].right = UINT32_MAX;
        nodes[idx].leaf_start = lo;
        nodes[idx].leaf_count = cnt;
        return idx;
    }
    uint32_t mid = lo + (cnt >> 1);
    uint32_t c_lo = items[lo].code, c_hi = items[hi - 1u].code;
    if (c_lo != c_hi) {
        uint32_t diff = c_lo ^ c_hi;
        uint32_t bit = 1u << (31u - (uint32_t)__builtin_clz(diff));
        uint32_t l = lo, r = hi;
        while (l < r) {
            uint32_t m = l + ((r - l) >> 1);
            if ((items[m].code & bit) == 0u) l = m + 1u;
            else r = m;
        }
        // Balanced-split fallback so degenerate/coincident polygons stay shallow
        if (l > lo && l < hi && (l - lo) >= (cnt >> 2) && (hi - l) >= (cnt >> 2)) {
            mid = l;
        }
    }
    nodes[idx].leaf_start = 0u;
    nodes[idx].leaf_count = 0u;
    nodes[idx].left = bvh2_build_rec(nodes, n_nodes, items, pbox, lo, mid);
    nodes[idx].right = bvh2_build_rec(nodes, n_nodes, items, pbox, mid, hi);
    return idx;
}

// Exact 48-bit orientation sign of (A->B) x (A->P) = (bx-ax)*(py-ay) - (by-ay)*(px-ax)
// Safe across [1e-35f, 1e35f] with zero overflow or FTZ.
static inline int exact_cross_sign(float ax, float ay, float bx, float by,
                                   float px, float py)
{
    double ux = (double)bx - (double)ax;
    double uy = (double)by - (double)ay;
    double vx = (double)px - (double)ax;
    double vy = (double)py - (double)ay;
    double d = ux * vy - uy * vx;
    if (d > 0.0) return 1;
    if (d < 0.0) return -1;
    return 0;
}

static inline int point_in_poly_exact(
    float px, float py, uint32_t poly_id, const float *verts,
    const uint32_t *ring_off, const uint32_t *poly_ring_off,
    const ter_bbox2 *rbox, bm_terrain_pip_rule rule, uint32_t bdy_in)
{
    uint32_t r0 = poly_ring_off != NULL ? poly_ring_off[poly_id] : poly_id;
    uint32_t r1 = poly_ring_off != NULL ? poly_ring_off[poly_id + 1u] : (poly_id + 1u);
    int wn = 0;
    for (uint32_t r = r0; r < r1; r++) {
        ter_bbox2 rb = rbox[r];
        if (px < rb.x0 || px > rb.x1 || py < rb.y0 || py > rb.y1) continue;
        uint32_t v0 = ring_off[r], v1 = ring_off[r + 1u];
        float ax = verts[2u * (v1 - 1u) + 0u];
        float ay = verts[2u * (v1 - 1u) + 1u];
        for (uint32_t vi = v0; vi < v1; vi++) {
            float bx = verts[2u * vi + 0u];
            float by = verts[2u * vi + 1u];
            // Exact boundary check when point lies inside edge bbox
            float ex0 = ax < bx ? ax : bx, ex1 = ax > bx ? ax : bx;
            float ey0 = ay < by ? ay : by, ey1 = ay > by ? ay : by;
            if (px >= ex0 && px <= ex1 && py >= ey0 && py <= ey1) {
                int s = exact_cross_sign(ax, ay, bx, by, px, py);
                if (s == 0) return bdy_in != 0u ? 1 : 0;
                if (ay <= py) {
                    if (by > py && s > 0) wn++;
                } else {
                    if (by <= py && s < 0) wn--;
                }
            } else if ((ay <= py) != (by <= py)) {
                int s = exact_cross_sign(ax, ay, bx, by, px, py);
                if (ay <= py) {
                    if (by > py && s > 0) wn++;
                } else {
                    if (by <= py && s < 0) wn--;
                }
            }
            ax = bx;
            ay = by;
        }
    }
    if (rule == BM_TERRAIN_PIP_NONZERO) return wn != 0;
    return (wn & 1) != 0;
}

TER_HIDDEN bm_status bm_terrain_validate_pip_cpu(
    const float *points, const float *poly_verts, const uint32_t *ring_offsets,
    const uint32_t *poly_ring_offsets, const bm_terrain_pip_params *params,
    uint32_t p0, uint32_t p1)
{
    uint32_t fl = validate_f32_finite(poly_verts, (size_t)params->n_verts * 2u) |
                  validate_f32_finite(points + (size_t)p0 * 2u,
                                      (size_t)(p1 - p0) * 2u);
    if (ring_offsets[0] != 0u || ring_offsets[params->n_rings] != params->n_verts) {
        fl |= TER_ST_RANGE;
    } else {
        for (uint32_t r = 0u; r < params->n_rings; r++) {
            uint32_t a = ring_offsets[r], b = ring_offsets[r + 1u];
            if (b < a || b - a < 3u || b > params->n_verts) {
                fl |= TER_ST_RANGE;
                break;
            }
        }
    }
    if (poly_ring_offsets != NULL) {
        if (poly_ring_offsets[0] != 0u ||
            poly_ring_offsets[params->n_polys] != params->n_rings) {
            fl |= TER_ST_RANGE;
        } else {
            for (uint32_t p = 0u; p < params->n_polys; p++) {
                uint32_t a = poly_ring_offsets[p], b = poly_ring_offsets[p + 1u];
                if (b <= a || b > params->n_rings) {
                    fl |= TER_ST_RANGE;
                    break;
                }
            }
        }
    } else if (params->n_rings != params->n_polys) {
        fl |= TER_ST_RANGE;
    }
    return flags_to_status(fl);
}

typedef struct ter_pip_job {
    const float *points;
    const float *verts;
    const uint32_t *ring_off;
    const uint32_t *poly_ring_off;
    const ter_bbox2 *rbox;
    const ter_bbox2 *pbox;
    const ter_bvh2_node *nodes;
    const ter_morton_item *items;
    int32_t *poly_id_out;
    uint32_t *hit_cnt_out;
    uint32_t *bbox_cnt_out;
    uint32_t p0, p1;
    bm_terrain_pip_rule rule;
    uint32_t bdy_in;
    uint32_t n_threads;
    uint32_t t_inside[BM_SME_MAX_THREADS];
    uint32_t t_hits[BM_SME_MAX_THREADS];
    uint32_t t_bbhits[BM_SME_MAX_THREADS];
} ter_pip_job;

static void pip_worker(void *vctx, uint32_t tid)
{
    ter_pip_job *job = (ter_pip_job *)vctx;
    uint32_t total = job->p1 - job->p0;
    uint32_t s0 = job->p0 + (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t s1 = job->p0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    uint32_t l_in = 0u, l_hits = 0u, l_bb = 0u;

    for (uint32_t i = s0; i < s1; i++) {
        float px = job->points[2u * i + 0u];
        float py = job->points[2u * i + 1u];
        int32_t best_id = -1;
        uint32_t hits = 0u, bbh = 0u;

        uint32_t stack[64];
        uint32_t sp = 0u;
        stack[sp++] = 0u;
        while (sp > 0u) {
            const ter_bvh2_node *nd = &job->nodes[stack[--sp]];
            if (px < nd->box.x0 || px > nd->box.x1 || py < nd->box.y0 ||
                py > nd->box.y1) {
                continue;
            }
            if (nd->leaf_count > 0u) {
                for (uint32_t k = 0u; k < nd->leaf_count; k++) {
                    uint32_t pid = job->items[nd->leaf_start + k].poly_id;
                    ter_bbox2 pb = job->pbox[pid];
                    if (px < pb.x0 || px > pb.x1 || py < pb.y0 || py > pb.y1) {
                        continue;
                    }
                    bbh++;
                    if (point_in_poly_exact(px, py, pid, job->verts,
                                            job->ring_off, job->poly_ring_off,
                                            job->rbox, job->rule, job->bdy_in)) {
                        hits++;
                        if (best_id < 0 || (int32_t)pid < best_id) {
                            best_id = (int32_t)pid;
                        }
                    }
                }
            } else {
                if (sp + 2u <= 64u) {
                    stack[sp++] = nd->right;
                    stack[sp++] = nd->left;
                }
            }
        }
        job->poly_id_out[i] = best_id;
        if (job->hit_cnt_out != NULL) job->hit_cnt_out[i] = hits;
        if (job->bbox_cnt_out != NULL) job->bbox_cnt_out[i] = bbh;
        if (best_id >= 0) l_in++;
        l_hits += hits;
        l_bb += bbh;
    }
    job->t_inside[tid] = l_in;
    job->t_hits[tid] = l_hits;
    job->t_bbhits[tid] = l_bb;
}

TER_HIDDEN bm_status bm_terrain_cpu_pip_range(
    const float *points, const float *poly_verts, const uint32_t *ring_offsets,
    const uint32_t *poly_ring_offsets, int32_t *poly_id_out,
    uint32_t *hit_count_out, uint32_t *bbox_hit_count_out,
    const bm_terrain_pip_params *params, uint32_t p0, uint32_t p1,
    uint32_t *inside_out, uint32_t *hits_out, uint32_t *bbhits_out)
{
    bm_status st = bm_terrain_validate_pip_cpu(
        points, poly_verts, ring_offsets, poly_ring_offsets, params, p0, p1);
    if (st != BM_OK) return st;
    if (p1 <= p0) {
        if (inside_out) *inside_out = 0u;
        if (hits_out) *hits_out = 0u;
        if (bbhits_out) *bbhits_out = 0u;
        return BM_OK;
    }

    const uint32_t NR = params->n_rings, NP = params->n_polys;
    int sl_rb = -1, sl_pb = -1, sl_it = -1, sl_nd = -1;
    ter_bbox2 *rbox = (ter_bbox2 *)ter_scratch_alloc(NR * sizeof(ter_bbox2), &sl_rb);
    ter_bbox2 *pbox = (ter_bbox2 *)ter_scratch_alloc(NP * sizeof(ter_bbox2), &sl_pb);
    ter_morton_item *items =
        (ter_morton_item *)ter_scratch_alloc(NP * sizeof(ter_morton_item), &sl_it);
    ter_bvh2_node *nodes =
        (ter_bvh2_node *)ter_scratch_alloc((2u * NP + 1u) * sizeof(ter_bvh2_node), &sl_nd);
    if (rbox == NULL || pbox == NULL || items == NULL || nodes == NULL) {
        ter_scratch_free(nodes, sl_nd);
        ter_scratch_free(items, sl_it);
        ter_scratch_free(pbox, sl_pb);
        ter_scratch_free(rbox, sl_rb);
        return BM_ERR_MEMORY;
    }

    for (uint32_t r = 0u; r < NR; r++) {
        uint32_t v0 = ring_offsets[r], v1 = ring_offsets[r + 1u];
        float x0 = poly_verts[2u * v0 + 0u], x1 = x0;
        float y0 = poly_verts[2u * v0 + 1u], y1 = y0;
        for (uint32_t v = v0 + 1u; v < v1; v++) {
            float vx = poly_verts[2u * v + 0u], vy = poly_verts[2u * v + 1u];
            if (vx < x0) x0 = vx;
            if (vx > x1) x1 = vx;
            if (vy < y0) y0 = vy;
            if (vy > y1) y1 = vy;
        }
        rbox[r] = (ter_bbox2){x0, y0, x1, y1};
    }

    float gx0 = FLT_MAX, gy0 = FLT_MAX, gx1 = -FLT_MAX, gy1 = -FLT_MAX;
    for (uint32_t p = 0u; p < NP; p++) {
        uint32_t r0 = poly_ring_offsets ? poly_ring_offsets[p] : p;
        uint32_t r1 = poly_ring_offsets ? poly_ring_offsets[p + 1u] : (p + 1u);
        ter_bbox2 b = rbox[r0];
        for (uint32_t r = r0 + 1u; r < r1; r++) {
            if (rbox[r].x0 < b.x0) b.x0 = rbox[r].x0;
            if (rbox[r].y0 < b.y0) b.y0 = rbox[r].y0;
            if (rbox[r].x1 > b.x1) b.x1 = rbox[r].x1;
            if (rbox[r].y1 > b.y1) b.y1 = rbox[r].y1;
        }
        pbox[p] = b;
        float cx = 0.5f * b.x0 + 0.5f * b.x1;
        float cy = 0.5f * b.y0 + 0.5f * b.y1;
        if (cx < gx0) gx0 = cx;
        if (cx > gx1) gx1 = cx;
        if (cy < gy0) gy0 = cy;
        if (cy > gy1) gy1 = cy;
    }

    float hsx = 0.5f * gx1 - 0.5f * gx0;
    float hsy = 0.5f * gy1 - 0.5f * gy0;
    for (uint32_t p = 0u; p < NP; p++) {
        float cx = 0.5f * pbox[p].x0 + 0.5f * pbox[p].x1;
        float cy = 0.5f * pbox[p].y0 + 0.5f * pbox[p].y1;
        float tx = hsx > 0.0f ? ((0.5f * cx - 0.5f * gx0) / hsx) : 0.0f;
        float ty = hsy > 0.0f ? ((0.5f * cy - 0.5f * gy0) / hsy) : 0.0f;
        if (!(tx >= 0.0f)) tx = 0.0f;
        if (tx > 1.0f) tx = 1.0f;
        if (!(ty >= 0.0f)) ty = 0.0f;
        if (ty > 1.0f) ty = 1.0f;
        uint32_t qx = (uint32_t)(tx * 65535.0f);
        uint32_t qy = (uint32_t)(ty * 65535.0f);
        items[p] = (ter_morton_item){
            (part1by1_u16(qy) << 1) | part1by1_u16(qx), p};
    }
    qsort(items, NP, sizeof(ter_morton_item), cmp_morton_item);
    uint32_t n_nodes = 0u;
    bvh2_build_rec(nodes, &n_nodes, items, pbox, 0u, NP);

    ter_pip_job job;
    memset(&job, 0, sizeof job);
    job.points = points;
    job.verts = poly_verts;
    job.ring_off = ring_offsets;
    job.poly_ring_off = poly_ring_offsets;
    job.rbox = rbox;
    job.pbox = pbox;
    job.nodes = nodes;
    job.items = items;
    job.poly_id_out = poly_id_out;
    job.hit_cnt_out = hit_count_out;
    job.bbox_cnt_out = bbox_hit_count_out;
    job.p0 = p0;
    job.p1 = p1;
    job.rule = params->rule;
    job.bdy_in = params->boundary_inside;
    job.n_threads = resolve_threads(params->threads, p1 - p0, 256u);

    if (job.n_threads == 1u) pip_worker(&job, 0u);
    else bm_sme_pool_run(pip_worker, &job, job.n_threads);

    ter_scratch_free(nodes, sl_nd);
    ter_scratch_free(items, sl_it);
    ter_scratch_free(pbox, sl_pb);
    ter_scratch_free(rbox, sl_rb);

    uint32_t ins = 0u, hts = 0u, bbs = 0u;
    for (uint32_t t = 0u; t < job.n_threads; t++) {
        ins += job.t_inside[t];
        hts += job.t_hits[t];
        bbs += job.t_bbhits[t];
    }
    if (inside_out) *inside_out = ins;
    if (hits_out) *hits_out = hts;
    if (bbhits_out) *bbhits_out = bbs;
    return BM_OK;
}

bm_status bm_cpu_terrain_pip_join_f32(
    const float *points, const float *poly_verts, const uint32_t *ring_offsets,
    const uint32_t *poly_ring_offsets, int32_t *poly_id_out,
    uint32_t *hit_count_out, uint32_t *bbox_hit_count_out,
    const bm_terrain_pip_params *params, bm_terrain_info *info)
{
    bm_status st = bm_terrain_pip_params_check(params);
    if (st != BM_OK) return st;
    if (points == NULL || poly_verts == NULL || ring_offsets == NULL ||
        poly_id_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t np = params->n_points;
    ter_ptr_range outs[3] = {
        {poly_id_out, np * 4u},
        {hit_count_out, hit_count_out ? np * 4u : 0u},
        {bbox_hit_count_out, bbox_hit_count_out ? np * 4u : 0u},
    };
    ter_ptr_range ins[4] = {
        {points, np * 8u},
        {poly_verts, (size_t)params->n_verts * 8u},
        {ring_offsets, ((size_t)params->n_rings + 1u) * 4u},
        {poly_ring_offsets,
         poly_ring_offsets ? ((size_t)params->n_polys + 1u) * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    uint32_t inside = 0u, hits = 0u, bbh = 0u;
    st = bm_terrain_cpu_pip_range(
        points, poly_verts, ring_offsets, poly_ring_offsets, poly_id_out,
        hit_count_out, bbox_hit_count_out, params, 0u, params->n_points,
        &inside, &hits, &bbh);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_points;
        info->counts[0] = params->n_points;
        info->counts[1] = inside;
        info->counts[2] = hits;
        info->counts[3] = bbh;
        info->total_value = (double)hits;
        info->aux_value = (double)bbh;
    }
    return BM_OK;
}
