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

#include <baremetal/dem.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Discrete Element Method (DEM) granular physics,
// Hertz-Mindlin-Tsuji frictional contact, persistent tangential history, and
// multi-sphere rigid clump engine. Emits zero SVE instructions outside
// streaming mode and contains zero Apple compute framework calls.

#define DEM_HIDDEN __attribute__((visibility("hidden")))
#define DEM_PI 3.14159265358979323846264338327950288
#define DEM_SQRT_5_6 0.91287092917527685576161630466800355
#define DEM_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define DEM_ST_NONFINITE 1u
#define DEM_ST_RANGE 2u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch (pthread_key_t cleanup)
// ---------------------------------------------------------------------------

static pthread_once_t g_dem_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_dem_pcores = 1u;

static void detect_dem_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_DEM_MAX_THREADS) cores = BM_DEM_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_dem_pcores = cores;
}

DEM_HIDDEN uint32_t bm_dem_pcores(void)
{
    pthread_once(&g_dem_pcores_once, detect_dem_pcores);
    return g_dem_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_dem_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

// Per-thread reusable scratch buffers freed automatically on thread exit via
// pthread_key_t destructor (zero memory leaks for short-lived user pthreads).
#define DEM_TLS_SLOTS 4u

typedef struct dem_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} dem_tls_slot;

typedef struct dem_tls_pool {
    dem_tls_slot slots[DEM_TLS_SLOTS];
} dem_tls_pool;

static pthread_once_t g_dem_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_dem_tls_key;

static void dem_tls_destroy(void *p)
{
    dem_tls_pool *tp = (dem_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < DEM_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void dem_tls_key_init(void)
{
    pthread_key_create(&g_dem_tls_key, dem_tls_destroy);
}

static void *dem_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_dem_tls_once, dem_tls_key_init);
        dem_tls_pool *tp = (dem_tls_pool *)pthread_getspecific(g_dem_tls_key);
        if (tp == NULL) {
            tp = (dem_tls_pool *)calloc(1u, sizeof(dem_tls_pool));
            if (tp != NULL) pthread_setspecific(g_dem_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < DEM_TLS_SLOTS; i++) {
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

static void dem_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < DEM_TLS_SLOTS) {
        dem_tls_pool *tp = (dem_tls_pool *)pthread_getspecific(g_dem_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

static inline size_t align_up_64(size_t x)
{
    return (x + 63u) & ~(size_t)63u;
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & DEM_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & DEM_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline bm_status merge_status(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

// ---------------------------------------------------------------------------
// Precomputed Material Pair Properties (Shared Layout With GPU Constant Table)
// ---------------------------------------------------------------------------

typedef struct dem_pair_mat {
    float e_star;
    float g_star;
    float damp_coeff; // -2 * sqrt(5/6) * beta >= 0
    float mu_s;
    float mu_r;
    float coh;
    uint32_t rolling_model;
    uint32_t cohesion_model;
} dem_pair_mat;

_Static_assert(sizeof(dem_pair_mat) == 32u, "dem_pair_mat size mismatch");

// ---------------------------------------------------------------------------
// Pure Helpers & Parameter Validators
// ---------------------------------------------------------------------------

bm_dem_material bm_dem_material_default(float youngs_modulus,
                                        float poisson_ratio, float restitution,
                                        float friction_s, float friction_r)
{
    bm_dem_material m;
    memset(&m, 0, sizeof m);
    m.youngs_modulus = youngs_modulus;
    m.poisson_ratio = poisson_ratio;
    m.restitution = restitution;
    m.friction_s = friction_s;
    m.friction_r = friction_r;
    m.cohesion = 0.0f;
    m.rolling_model = friction_r > 0.0f ? BM_DEM_ROLL_CDT : BM_DEM_ROLL_NONE;
    m.cohesion_model = BM_DEM_COH_NONE;
    return m;
}

bm_dem_wall bm_dem_wall_plane(float px, float py, float pz, float nx, float ny,
                              float nz, float vx, float vy, float vz,
                              uint32_t mat_id)
{
    bm_dem_wall w;
    memset(&w, 0, sizeof w);
    w.type = BM_DEM_WALL_PLANE;
    w.mat_id = mat_id;
    w.a[0] = px;
    w.a[1] = py;
    w.a[2] = pz;
    double nlen =
        sqrt((double)nx * nx + (double)ny * ny + (double)nz * nz);
    if (nlen > 0.0 && isfinite(nlen)) {
        w.b[0] = (float)((double)nx / nlen);
        w.b[1] = (float)((double)ny / nlen);
        w.b[2] = (float)((double)nz / nlen);
    } else {
        w.b[0] = nx;
        w.b[1] = ny;
        w.b[2] = nz;
    }
    w.c[0] = vx;
    w.c[1] = vy;
    w.c[2] = vz;
    return w;
}

bm_dem_wall bm_dem_wall_cylinder(float px, float py, float pz, float ax,
                                 float ay, float az, float radius,
                                 float half_len, float omega_axis,
                                 uint32_t mat_id)
{
    bm_dem_wall w;
    memset(&w, 0, sizeof w);
    w.type = BM_DEM_WALL_CYLINDER;
    w.mat_id = mat_id;
    w.a[0] = px;
    w.a[1] = py;
    w.a[2] = pz;
    double alen =
        sqrt((double)ax * ax + (double)ay * ay + (double)az * az);
    if (alen > 0.0 && isfinite(alen)) {
        w.b[0] = (float)((double)ax / alen);
        w.b[1] = (float)((double)ay / alen);
        w.b[2] = (float)((double)az / alen);
    } else {
        w.b[0] = ax;
        w.b[1] = ay;
        w.b[2] = az;
    }
    w.d[0] = radius;
    w.d[1] = half_len;
    w.d[2] = omega_axis;
    return w;
}

bm_dem_wall bm_dem_wall_cone(float px, float py, float pz, float ax, float ay,
                             float az, float r0, float r1, float z_min,
                             float z_max, float omega_axis, uint32_t mat_id)
{
    bm_dem_wall w;
    memset(&w, 0, sizeof w);
    w.type = BM_DEM_WALL_CONE;
    w.mat_id = mat_id;
    w.a[0] = px;
    w.a[1] = py;
    w.a[2] = pz;
    double alen =
        sqrt((double)ax * ax + (double)ay * ay + (double)az * az);
    if (alen > 0.0 && isfinite(alen)) {
        w.b[0] = (float)((double)ax / alen);
        w.b[1] = (float)((double)ay / alen);
        w.b[2] = (float)((double)az / alen);
    } else {
        w.b[0] = ax;
        w.b[1] = ay;
        w.b[2] = az;
    }
    w.d[0] = r0;
    w.d[1] = r1;
    w.d[2] = z_min;
    w.e[0] = z_max;
    w.e[1] = omega_axis;
    return w;
}

bm_dem_wall bm_dem_wall_triangle(const float v0[3], const float v1[3],
                                 const float v2[3], const float vel[3],
                                 uint32_t mat_id)
{
    bm_dem_wall w;
    memset(&w, 0, sizeof w);
    w.type = BM_DEM_WALL_TRIANGLE;
    w.mat_id = mat_id;
    if (v0 != NULL) {
        w.a[0] = v0[0];
        w.a[1] = v0[1];
        w.a[2] = v0[2];
    }
    if (v1 != NULL) {
        w.b[0] = v1[0];
        w.b[1] = v1[1];
        w.b[2] = v1[2];
    }
    if (v2 != NULL) {
        w.c[0] = v2[0];
        w.c[1] = v2[1];
        w.c[2] = v2[2];
    }
    if (vel != NULL) {
        w.d[0] = vel[0];
        w.d[1] = vel[1];
        w.d[2] = vel[2];
    }
    return w;
}

float bm_dem_hertz_beta(float restitution)
{
    if (!isfinite(restitution) || restitution <= 0.0f) return -1.0f;
    if (restitution >= 1.0f) return 0.0f;
    double lne = log((double)restitution);
    return (float)(lne / sqrt(lne * lne + DEM_PI * DEM_PI));
}

bm_status bm_dem_material_check(const bm_dem_material *mat)
{
    if (mat == NULL) return BM_ERR_ARG;
    if (!isfinite(mat->youngs_modulus) || !isfinite(mat->poisson_ratio) ||
        !isfinite(mat->restitution) || !isfinite(mat->friction_s) ||
        !isfinite(mat->friction_r) || !isfinite(mat->cohesion)) {
        return BM_ERR_NONFINITE;
    }
    if (mat->youngs_modulus <= 0.0f) return BM_ERR_RANGE;
    if (mat->poisson_ratio <= -1.0f || mat->poisson_ratio >= 0.5f) {
        return BM_ERR_RANGE;
    }
    if (mat->restitution <= 0.0f || mat->restitution > 1.0f) {
        return BM_ERR_RANGE;
    }
    if (mat->friction_s < 0.0f || mat->friction_r < 0.0f ||
        mat->cohesion < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (mat->rolling_model > BM_DEM_ROLL_EPSD) return BM_ERR_RANGE;
    if (mat->cohesion_model > BM_DEM_COH_JKR) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_dem_pair_params(const bm_dem_material *a, const bm_dem_material *b,
                             float *e_star, float *g_star, float *beta)
{
    if (a == NULL || b == NULL) return BM_ERR_ARG;
    bm_status sa = bm_dem_material_check(a);
    bm_status sb = bm_dem_material_check(b);
    bm_status st = merge_status(sa, sb);
    if (st != BM_OK) return st;

    double ea = (double)a->youngs_modulus, eb = (double)b->youngs_modulus;
    double nua = (double)a->poisson_ratio, nub = (double)b->poisson_ratio;
    double ga = ea / (2.0 * (1.0 + nua));
    double gb = eb / (2.0 * (1.0 + nub));
    double es = 1.0 / ((1.0 - nua * nua) / ea + (1.0 - nub * nub) / eb);
    double gs = 1.0 / ((2.0 - nua) / ga + (2.0 - nub) / gb);
    double ep = sqrt((double)a->restitution * (double)b->restitution);
    double bt = 0.0;
    if (ep < 1.0) {
        double lne = log(ep);
        bt = lne / sqrt(lne * lne + DEM_PI * DEM_PI);
    }
    if (!isfinite((float)es) || !isfinite((float)gs) || !isfinite((float)bt)) {
        return BM_ERR_NONFINITE;
    }
    if (e_star != NULL) *e_star = (float)es;
    if (g_star != NULL) *g_star = (float)gs;
    if (beta != NULL) *beta = (float)bt;
    return BM_OK;
}

DEM_HIDDEN bm_status bm_dem_build_pair_table(
    const bm_dem_material *mats, uint32_t n_materials,
    dem_pair_mat out[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS])
{
    bm_status st = BM_OK;
    for (uint32_t i = 0u; i < n_materials; i++) {
        st = merge_status(st, bm_dem_material_check(&mats[i]));
    }
    if (st != BM_OK) return st;
    memset(out, 0, sizeof(dem_pair_mat) * BM_DEM_MAX_MATERIALS *
                       BM_DEM_MAX_MATERIALS);
    for (uint32_t i = 0u; i < n_materials; i++) {
        for (uint32_t j = 0u; j < n_materials; j++) {
            float es = 0.0f, gs = 0.0f, bt = 0.0f;
            bm_status ps = bm_dem_pair_params(&mats[i], &mats[j], &es, &gs, &bt);
            if (ps != BM_OK) return ps;
            dem_pair_mat *pm = &out[i * BM_DEM_MAX_MATERIALS + j];
            pm->e_star = es;
            pm->g_star = gs;
            pm->damp_coeff = (float)(-2.0 * DEM_SQRT_5_6 * (double)bt);
            pm->mu_s = (float)sqrt((double)mats[i].friction_s *
                                   (double)mats[j].friction_s);
            pm->mu_r = (float)sqrt((double)mats[i].friction_r *
                                   (double)mats[j].friction_r);
            pm->coh = (float)sqrt((double)mats[i].cohesion *
                                  (double)mats[j].cohesion);
            if (mats[i].rolling_model == BM_DEM_ROLL_NONE ||
                mats[j].rolling_model == BM_DEM_ROLL_NONE) {
                pm->rolling_model = BM_DEM_ROLL_NONE;
            } else {
                pm->rolling_model =
                    mats[i].rolling_model > mats[j].rolling_model
                        ? mats[i].rolling_model
                        : mats[j].rolling_model;
            }
            if (mats[i].cohesion_model == BM_DEM_COH_NONE ||
                mats[j].cohesion_model == BM_DEM_COH_NONE) {
                pm->cohesion_model = BM_DEM_COH_NONE;
            } else {
                pm->cohesion_model =
                    mats[i].cohesion_model > mats[j].cohesion_model
                        ? mats[i].cohesion_model
                        : mats[j].cohesion_model;
            }
        }
    }
    return BM_OK;
}

bm_status bm_dem_grid_desc_check(const bm_dem_grid_desc *grid)
{
    if (grid == NULL) return BM_ERR_ARG;
    if (!isfinite(grid->origin_x) || !isfinite(grid->origin_y) ||
        !isfinite(grid->origin_z) || !isfinite(grid->cell_size)) {
        return BM_ERR_NONFINITE;
    }
    if (grid->cell_size <= 0.0f) return BM_ERR_RANGE;
    if (grid->nx == 0u || grid->ny == 0u || grid->nz == 0u ||
        grid->nx > BM_DEM_MAX_GRID_AXIS || grid->ny > BM_DEM_MAX_GRID_AXIS ||
        grid->nz > BM_DEM_MAX_GRID_AXIS) {
        return BM_ERR_RANGE;
    }
    uint64_t cells = (uint64_t)grid->nx * (uint64_t)grid->ny * (uint64_t)grid->nz;
    if (cells == 0ull || cells > (uint64_t)BM_DEM_MAX_CELLS) {
        return BM_ERR_RANGE;
    }
    if ((grid->periodic & ~BM_DEM_PERIODIC_ALL) != 0u) return BM_ERR_ARG;
    double lx = (double)grid->nx * (double)grid->cell_size;
    double ly = (double)grid->ny * (double)grid->cell_size;
    double lz = (double)grid->nz * (double)grid->cell_size;
    if (!isfinite((float)lx) || !isfinite((float)ly) || !isfinite((float)lz)) {
        return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

bm_status bm_dem_wall_check(const bm_dem_wall *wall, uint32_t n_materials)
{
    if (wall == NULL) return BM_ERR_ARG;
    for (int k = 0; k < 3; k++) {
        if (!isfinite(wall->a[k]) || !isfinite(wall->b[k]) ||
            !isfinite(wall->c[k]) || !isfinite(wall->d[k])) {
            return BM_ERR_NONFINITE;
        }
    }
    if (!isfinite(wall->e[0]) || !isfinite(wall->e[1])) return BM_ERR_NONFINITE;
    if (wall->type > BM_DEM_WALL_TRIANGLE) return BM_ERR_RANGE;
    if (wall->mat_id >= n_materials) return BM_ERR_RANGE;
    if (wall->type == BM_DEM_WALL_PLANE) {
        double n2 = (double)wall->b[0] * wall->b[0] +
                    (double)wall->b[1] * wall->b[1] +
                    (double)wall->b[2] * wall->b[2];
        if (n2 <= 0.0 || fabs(sqrt(n2) - 1.0) > 1e-2) return BM_ERR_RANGE;
    } else if (wall->type == BM_DEM_WALL_CYLINDER) {
        double a2 = (double)wall->b[0] * wall->b[0] +
                    (double)wall->b[1] * wall->b[1] +
                    (double)wall->b[2] * wall->b[2];
        if (a2 <= 0.0 || fabs(sqrt(a2) - 1.0) > 1e-2) return BM_ERR_RANGE;
        if (wall->d[0] <= 0.0f || wall->d[1] < 0.0f) return BM_ERR_RANGE;
    } else if (wall->type == BM_DEM_WALL_CONE) {
        double a2 = (double)wall->b[0] * wall->b[0] +
                    (double)wall->b[1] * wall->b[1] +
                    (double)wall->b[2] * wall->b[2];
        if (a2 <= 0.0 || fabs(sqrt(a2) - 1.0) > 1e-2) return BM_ERR_RANGE;
        if (wall->d[0] < 0.0f || wall->d[1] <= 0.0f) return BM_ERR_RANGE;
        if (!(wall->e[0] > wall->d[2])) return BM_ERR_RANGE;
    } else if (wall->type == BM_DEM_WALL_TRIANGLE) {
        double e1x = (double)wall->b[0] - wall->a[0];
        double e1y = (double)wall->b[1] - wall->a[1];
        double e1z = (double)wall->b[2] - wall->a[2];
        double e2x = (double)wall->c[0] - wall->a[0];
        double e2y = (double)wall->c[1] - wall->a[1];
        double e2z = (double)wall->c[2] - wall->a[2];
        double cx = e1y * e2z - e1z * e2y;
        double cy = e1z * e2x - e1x * e2z;
        double cz = e1x * e2y - e1y * e2x;
        if (!isfinite(cx) || !isfinite(cy) || !isfinite(cz)) {
            return BM_ERR_NONFINITE;
        }
        if (cx * cx + cy * cy + cz * cz <= 0.0) return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status check_walls_and_mats(const bm_dem_material *mats,
                                      uint32_t n_materials,
                                      const bm_dem_wall *walls,
                                      uint32_t n_walls)
{
    if (n_materials == 0u || n_materials > BM_DEM_MAX_MATERIALS) {
        return BM_ERR_RANGE;
    }
    if (n_walls > BM_DEM_MAX_WALLS) return BM_ERR_RANGE;
    if (n_walls > 0u && walls == NULL) return BM_ERR_ARG;
    bm_status st = BM_OK;
    for (uint32_t i = 0u; i < n_materials; i++) {
        st = merge_status(st, bm_dem_material_check(&mats[i]));
    }
    for (uint32_t i = 0u; i < n_walls; i++) {
        st = merge_status(st, bm_dem_wall_check(&walls[i], n_materials));
    }
    return st;
}

bm_status bm_dem_broadphase_params_check(const bm_dem_broadphase_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != BM_DEM_FLAG_NONE) return BM_ERR_ARG;
    bm_status st = bm_dem_grid_desc_check(&p->grid);
    if (!isfinite(p->skin)) st = merge_status(st, BM_ERR_NONFINITE);
    if (st != BM_OK) return st;
    if (p->n == 0u || p->threads > BM_DEM_MAX_THREADS) return BM_ERR_RANGE;
    if (p->skin < 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_dem_forces_params_check(const bm_dem_forces_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != BM_DEM_FLAG_NONE) return BM_ERR_ARG;
    if (p->n_walls > 0u && p->walls == NULL) return BM_ERR_ARG;
    bm_status st = bm_dem_grid_desc_check(&p->grid);
    if (!isfinite(p->dt) || !isfinite(p->gx) || !isfinite(p->gy) ||
        !isfinite(p->gz) || !isfinite(p->skin)) {
        st = merge_status(st, BM_ERR_NONFINITE);
    }
    st = merge_status(st, check_walls_and_mats(p->materials, p->n_materials,
                                               p->walls, p->n_walls));
    if (st != BM_OK) return st;
    if (p->n == 0u || p->threads > BM_DEM_MAX_THREADS ||
        p->hist_slots > BM_DEM_MAX_HIST_SLOTS) {
        return BM_ERR_RANGE;
    }
    if (p->dt < 0.0f || p->skin < 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_dem_step_params_check(const bm_dem_step_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_DEM_FLAG_NO_WALL_MOVE) != 0u) return BM_ERR_ARG;
    if (p->n_walls > 0u && p->walls == NULL) return BM_ERR_ARG;
    bm_status st = bm_dem_grid_desc_check(&p->grid);
    if (!isfinite(p->dt) || !isfinite(p->gx) || !isfinite(p->gy) ||
        !isfinite(p->gz) || !isfinite(p->skin) || !isfinite(p->linear_damp) ||
        !isfinite(p->angular_damp)) {
        st = merge_status(st, BM_ERR_NONFINITE);
    }
    st = merge_status(st, check_walls_and_mats(p->materials, p->n_materials,
                                               p->walls, p->n_walls));
    if (st != BM_OK) return st;
    uint32_t batch = p->batch == 0u ? 1u : p->batch;
    uint64_t total = 0ull;
    if (p->n == 0u || p->n_substeps == 0u ||
        p->n_substeps > BM_DEM_MAX_SUBSTEPS ||
        p->threads > BM_DEM_MAX_THREADS ||
        p->hist_slots > BM_DEM_MAX_HIST_SLOTS ||
        mul_u64_ovf(p->n, batch, &total) || total > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (p->dt <= 0.0f || p->skin < 0.0f || p->linear_damp < 0.0f ||
        p->angular_damp < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_dem_clump_step_params_check(const bm_dem_clump_step_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_DEM_FLAG_NO_WALL_MOVE) != 0u) return BM_ERR_ARG;
    if (p->n_walls > 0u && p->walls == NULL) return BM_ERR_ARG;
    bm_status st = bm_dem_grid_desc_check(&p->grid);
    if (!isfinite(p->dt) || !isfinite(p->gx) || !isfinite(p->gy) ||
        !isfinite(p->gz) || !isfinite(p->skin) || !isfinite(p->linear_damp) ||
        !isfinite(p->angular_damp)) {
        st = merge_status(st, BM_ERR_NONFINITE);
    }
    st = merge_status(st, check_walls_and_mats(p->materials, p->n_materials,
                                               p->walls, p->n_walls));
    if (st != BM_OK) return st;
    uint32_t batch = p->batch == 0u ? 1u : p->batch;
    uint64_t sph_b = 0ull, total_sph = 0ull;
    if (p->n_clumps == 0u || p->spheres_per_clump == 0u ||
        p->spheres_per_clump > BM_DEM_MAX_CLUMP_SPHERES ||
        p->n_substeps == 0u || p->n_substeps > BM_DEM_MAX_SUBSTEPS ||
        p->threads > BM_DEM_MAX_THREADS ||
        p->hist_slots > BM_DEM_MAX_HIST_SLOTS ||
        mul_u64_ovf(p->n_clumps, p->spheres_per_clump, &sph_b) ||
        mul_u64_ovf(sph_b, batch, &total_sph) ||
        total_sph > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (p->dt <= 0.0f || p->skin < 0.0f || p->linear_damp < 0.0f ||
        p->angular_damp < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_dem_diagnostics_params_check(const bm_dem_diagnostics_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != BM_DEM_FLAG_NONE) return BM_ERR_ARG;
    bm_status st = bm_dem_grid_desc_check(&p->grid);
    if (!isfinite(p->dt) || !isfinite(p->volume) || !isfinite(p->skin)) {
        st = merge_status(st, BM_ERR_NONFINITE);
    }
    st = merge_status(st, check_walls_and_mats(p->materials, p->n_materials,
                                               NULL, 0u));
    if (st != BM_OK) return st;
    if (p->n == 0u || p->threads > BM_DEM_MAX_THREADS ||
        p->hist_slots > BM_DEM_MAX_HIST_SLOTS) {
        return BM_ERR_RANGE;
    }
    if (p->dt < 0.0f || p->volume < 0.0f || p->skin < 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Spatial Grid & Periodic Geometry Helpers
// ---------------------------------------------------------------------------

static inline int ptr_ranges_overlap(const void *a, size_t alen, const void *b,
                                     size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    uintptr_t ua = (uintptr_t)a, ub = (uintptr_t)b;
    return ua < ub + blen && ub < ua + alen;
}

static inline float dem_wrap_axis(float x, float origin, float len)
{
    float rel = x - origin;
    float q = floorf(rel / len);
    float w = rel - q * len;
    if (w < 0.0f) w += len;
    if (w >= len) w = 0.0f;
    return origin + w;
}

static inline uint32_t dem_cell_coord(float x, float origin, float h,
                                      uint32_t naxis, uint32_t is_periodic,
                                      uint32_t *flags)
{
    if (!isfinite(x)) {
        *flags |= DEM_ST_NONFINITE;
        return 0u;
    }
    if (is_periodic) {
        float len = (float)naxis * h;
        float rel = x - origin;
        float q = floorf(rel / len);
        if (!isfinite(q)) {
            *flags |= DEM_ST_NONFINITE;
            return 0u;
        }
        float w = rel - q * len;
        if (w < 0.0f) w += len;
        if (w >= len) w = 0.0f;
        float fc = floorf(w / h);
        if (!isfinite(fc)) {
            *flags |= DEM_ST_NONFINITE;
            return 0u;
        }
        int ic = (int)fc;
        if (ic < 0) ic = 0;
        else if ((uint32_t)ic >= naxis) ic = (int)(naxis - 1u);
        return (uint32_t)ic;
    }
    float fc = floorf((x - origin) / h);
    if (!isfinite(fc)) {
        *flags |= DEM_ST_NONFINITE;
        return 0u;
    }
    if (fc < 0.0f) return 0u;
    if (fc >= (float)naxis) return naxis - 1u;
    return (uint32_t)fc;
}

static inline uint32_t dem_validate_pos_rad(const float *pr,
                                            const bm_dem_grid_desc *g,
                                            float skin, uint32_t *cx_out,
                                            uint32_t *cy_out, uint32_t *cz_out)
{
    uint32_t f = 0u;
    float x = pr[0], y = pr[1], z = pr[2], r = pr[3];
    if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(r)) {
        return DEM_ST_NONFINITE;
    }
    if (r <= 0.0f) f |= DEM_ST_RANGE;
    // Ensure 27-cell stencil recall: 2 * r + skin <= cell_size (with 1e-4 tol)
    double diam_skin = 2.0 * (double)r + (double)skin;
    if (diam_skin > (double)g->cell_size * (1.0 + 1.0e-4)) f |= DEM_ST_RANGE;
    uint32_t cx =
        dem_cell_coord(x, g->origin_x, g->cell_size, g->nx,
                       (g->periodic & BM_DEM_PERIODIC_X) != 0u, &f);
    uint32_t cy =
        dem_cell_coord(y, g->origin_y, g->cell_size, g->ny,
                       (g->periodic & BM_DEM_PERIODIC_Y) != 0u, &f);
    uint32_t cz =
        dem_cell_coord(z, g->origin_z, g->cell_size, g->nz,
                       (g->periodic & BM_DEM_PERIODIC_Z) != 0u, &f);
    *cx_out = cx;
    *cy_out = cy;
    *cz_out = cz;
    return f;
}

// Overflow/underflow-safe Euclidean distance test: works cleanly from 1e-35f
// to 1e35f using direct / m division without G16/CPU FTZ or cut^2 overflow.
static inline int dem_dist_within(float dx, float dy, float dz, float cut,
                                  float *dist_out)
{
    float ax = fabsf(dx), ay = fabsf(dy), az = fabsf(dz);
    float m = ax > ay ? ax : ay;
    if (az > m) m = az;
    if (m > cut) return 0;
    if (m == 0.0f) {
        if (dist_out != NULL) *dist_out = 0.0f;
        return 1;
    }
    if (cut >= 1.0e-18f && cut <= 1.0e18f) {
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > cut * cut) return 0;
        if (dist_out != NULL) *dist_out = sqrtf(d2);
        return 1;
    }
    float sx = dx / m, sy = dy / m, sz = dz / m;
    float d = m * sqrtf(sx * sx + sy * sy + sz * sz);
    if (d > cut) return 0;
    if (dist_out != NULL) *dist_out = d;
    return 1;
}

static inline float dem_norm3_safe(float x, float y, float z)
{
    float ax = fabsf(x), ay = fabsf(y), az = fabsf(z);
    float m = ax > ay ? ax : ay;
    if (az > m) m = az;
    if (m == 0.0f) return 0.0f;
    if (m >= 1.0e-18f && m <= 1.0e18f) return sqrtf(x * x + y * y + z * z);
    float sx = x / m, sy = y / m, sz = z / m;
    return m * sqrtf(sx * sx + sy * sy + sz * sz);
}

static inline void dem_axis_neighbors(uint32_t c, uint32_t naxis,
                                      uint32_t periodic, uint32_t out[3],
                                      uint32_t *cnt)
{
    uint32_t k = 0u;
    if (naxis == 1u) {
        out[0] = 0u;
        *cnt = 1u;
        return;
    }
    if (periodic) {
        if (naxis == 2u) {
            out[0] = 0u;
            out[1] = 1u;
            *cnt = 2u;
            return;
        }
        out[0] = (c == 0u) ? (naxis - 1u) : (c - 1u);
        out[1] = c;
        out[2] = (c + 1u == naxis) ? 0u : (c + 1u);
        *cnt = 3u;
        return;
    }
    if (c > 0u) out[k++] = c - 1u;
    out[k++] = c;
    if (c + 1u < naxis) out[k++] = c + 1u;
    *cnt = k;
}

// Contiguous X-row ranges for cell coordinate cx along X axis (1 or 2 ranges).
static inline void dem_x_ranges(uint32_t cx, uint32_t nx, uint32_t periodic,
                                uint32_t r_start[2], uint32_t r_end[2],
                                uint32_t *n_ranges)
{
    if (nx <= 2u) {
        r_start[0] = 0u;
        r_end[0] = nx;
        *n_ranges = 1u;
        return;
    }
    if (cx > 0u && cx + 1u < nx) {
        r_start[0] = cx - 1u;
        r_end[0] = cx + 2u;
        *n_ranges = 1u;
        return;
    }
    if (!periodic) {
        if (cx == 0u) {
            r_start[0] = 0u;
            r_end[0] = 2u;
        } else {
            r_start[0] = nx - 2u;
            r_end[0] = nx;
        }
        *n_ranges = 1u;
        return;
    }
    if (cx == 0u) {
        r_start[0] = 0u;
        r_end[0] = 2u;
        r_start[1] = nx - 1u;
        r_end[1] = nx;
        *n_ranges = 2u;
    } else {
        r_start[0] = nx - 2u;
        r_end[0] = nx;
        r_start[1] = 0u;
        r_end[1] = 1u;
        *n_ranges = 2u;
    }
}

static inline float dem_min_image_fast(float d, float len)
{
    if (fabsf(d) > len) d -= floorf(d / len + 0.5f) * len;
    float half_l = 0.5f * len;
    if (d > half_l) d -= len;
    else if (d < -half_l) d += len;
    return d;
}

static inline void dem_disp_periodic(const float *pi, const float *pj,
                                     const bm_dem_grid_desc *g, float lx,
                                     float ly, float lz, float *dx, float *dy,
                                     float *dz)
{
    float x = pj[0] - pi[0];
    float y = pj[1] - pi[1];
    float z = pj[2] - pi[2];
    if ((g->periodic & BM_DEM_PERIODIC_X) != 0u) x = dem_min_image_fast(x, lx);
    if ((g->periodic & BM_DEM_PERIODIC_Y) != 0u) y = dem_min_image_fast(y, ly);
    if ((g->periodic & BM_DEM_PERIODIC_Z) != 0u) z = dem_min_image_fast(z, lz);
    *dx = x;
    *dy = y;
    *dz = z;
}

static void dem_sort_u32_small(uint32_t *arr, uint32_t len)
{
    if (len <= 1u) return;
    if (len <= 32u) {
        for (uint32_t i = 1u; i < len; i++) {
            uint32_t key = arr[i];
            uint32_t j = i;
            while (j > 0u && arr[j - 1u] > key) {
                arr[j] = arr[j - 1u];
                j--;
            }
            arr[j] = key;
        }
        return;
    }
    // Shell sort (Ciura gaps) for large dense cells: O(n log n), zero heap/stack
    static const uint32_t gaps[] = {1750u, 701u, 301u, 132u, 57u,
                                    23u,   10u,  4u,   1u};
    for (uint32_t gi = 0u; gi < sizeof(gaps) / sizeof(gaps[0]); gi++) {
        uint32_t gap = gaps[gi];
        for (uint32_t i = gap; i < len; i++) {
            uint32_t key = arr[i];
            uint32_t j = i;
            while (j >= gap && arr[j - gap] > key) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = key;
        }
    }
}

// Validate caller-supplied CSR spatial hash cell_offsets and cell_particles.
static uint32_t dem_validate_cell_grid(const uint32_t *cell_offsets,
                                       const uint32_t *cell_particles,
                                       uint32_t n_cells, uint32_t n)
{
    if (cell_offsets[0] != 0u || cell_offsets[n_cells] != n) {
        return DEM_ST_RANGE;
    }
    for (uint32_t c = 0u; c < n_cells; c++) {
        if (cell_offsets[c] > cell_offsets[c + 1u]) return DEM_ST_RANGE;
    }
    for (uint32_t k = 0u; k < n; k++) {
        if (cell_particles[k] >= n) return DEM_ST_RANGE;
    }
    return 0u;
}

// ---------------------------------------------------------------------------
// Pillar 1: Deterministic 3D Spatial-Hash Broad-Phase & Contact Pair List
// ---------------------------------------------------------------------------

typedef struct bp_bin_ctx {
    const float *pos_rad;
    bm_dem_grid_desc grid;
    float skin;
    uint32_t n;
    uint32_t n_cells;
    uint32_t *p_cid;
    _Atomic uint32_t *status;
    uint32_t parts;
} bp_bin_ctx;

static void bp_bin_part(void *vctx, uint32_t part)
{
    bp_bin_ctx *ctx = (bp_bin_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)ctx->n * part) / ctx->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)ctx->n * (part + 1u)) / ctx->parts);
    const bm_dem_grid_desc *g = &ctx->grid;
    uint32_t nx = g->nx, ny = g->ny;
    uint32_t lf = 0u;
    for (uint32_t i = i0; i < i1; i++) {
        uint32_t cx = 0u, cy = 0u, cz = 0u;
        uint32_t pf = dem_validate_pos_rad(&ctx->pos_rad[(size_t)i * 4u], g,
                                           ctx->skin, &cx, &cy, &cz);
        lf |= pf;
        ctx->p_cid[i] = (cz * ny + cy) * nx + cx;
    }
    if (lf != 0u) {
        atomic_fetch_or_explicit(ctx->status, lf, memory_order_relaxed);
    }
}

// Deterministic cell binning: cell_offsets[0..n_cells], cell_particles[0..n-1]
// with strictly ascending particle IDs inside every cell!
static bm_status dem_build_cells_cpu(const float *pos_rad, uint32_t n,
                                     const bm_dem_grid_desc *g, float skin,
                                     uint32_t *p_cid, uint32_t *cell_offsets,
                                     uint32_t *cell_particles,
                                     uint32_t threads)
{
    uint32_t n_cells = g->nx * g->ny * g->nz;
    uint32_t parts = resolve_threads(threads, n, 4096u);
    _Atomic uint32_t st_flags = 0u;
    bp_bin_ctx bctx = {pos_rad, *g, skin, n, n_cells, p_cid, &st_flags, parts};
    if (parts == 1u) {
        bp_bin_part(&bctx, 0u);
    } else {
        bm_sme_pool_run(bp_bin_part, &bctx, parts);
    }
    uint32_t f = atomic_load_explicit(&st_flags, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);

    memset(cell_offsets, 0, (size_t)(n_cells + 1u) * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) cell_offsets[p_cid[i] + 1u]++;
    uint32_t acc = 0u;
    for (uint32_t c = 0u; c <= n_cells; c++) {
        acc += cell_offsets[c];
        cell_offsets[c] = acc;
    }
    // Stable scatter in ascending i = 0..n-1 order guarantees cell_particles is
    // strictly ascending within every cell without needing any per-cell sort!
    int heap_cur = 0;
    uint32_t *cursor =
        (uint32_t *)dem_scratch_alloc((size_t)n_cells * sizeof(uint32_t),
                                      &heap_cur);
    if (cursor == NULL) return BM_ERR_MEMORY;
    memcpy(cursor, cell_offsets, (size_t)n_cells * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t c = p_cid[i];
        cell_particles[cursor[c]++] = i;
    }
    dem_scratch_free(cursor, heap_cur);
    return BM_OK;
}

typedef struct bp_pair_ctx {
    const float *pos_rad;
    const uint32_t *p_cid;
    const uint32_t *cell_offsets;
    const uint32_t *cell_particles;
    const uint32_t *pair_off;
    uint32_t *deg_out;
    uint32_t *pairs_out;
    bm_dem_grid_desc grid;
    float skin;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t parts;
    int emit;
    _Atomic uint32_t *oom;
} bp_pair_ctx;

static void bp_pair_part(void *vctx, uint32_t part)
{
    bp_pair_ctx *ctx = (bp_pair_ctx *)vctx;
    uint32_t span = ctx->i_end - ctx->i_start;
    uint32_t i0 = ctx->i_start + (uint32_t)(((uint64_t)span * part) / ctx->parts);
    uint32_t i1 =
        ctx->i_start + (uint32_t)(((uint64_t)span * (part + 1u)) / ctx->parts);
    const bm_dem_grid_desc *g = &ctx->grid;
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const float lx = (float)nx * g->cell_size;
    const float ly = (float)ny * g->cell_size;
    const float lz = (float)nz * g->cell_size;
    const uint32_t px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const uint32_t py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const uint32_t pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;

    for (uint32_t i = i0; i < i1; i++) {
        uint32_t cid = ctx->p_cid[i];
        uint32_t cx = cid % nx;
        uint32_t tmp = cid / nx;
        uint32_t cy = tmp % ny;
        uint32_t cz = tmp / ny;
        uint32_t yn[3], zn[3], nyc = 0u, nzc = 0u;
        uint32_t xr0[2], xr1[2], nxr = 0u;
        dem_axis_neighbors(cy, ny, py, yn, &nyc);
        dem_axis_neighbors(cz, nz, pz, zn, &nzc);
        dem_x_ranges(cx, nx, px, xr0, xr1, &nxr);

        const float *pi = &ctx->pos_rad[(size_t)i * 4u];
        float ri_skin = pi[3] + ctx->skin;

        if (!ctx->emit) {
            uint32_t cnt = 0u;
            for (uint32_t iz = 0u; iz < nzc; iz++) {
                uint32_t zbase = zn[iz] * ny;
                for (uint32_t iy = 0u; iy < nyc; iy++) {
                    uint32_t rbase = (zbase + yn[iy]) * nx;
                    for (uint32_t ir = 0u; ir < nxr; ir++) {
                        uint32_t s = ctx->cell_offsets[rbase + xr0[ir]];
                        uint32_t e = ctx->cell_offsets[rbase + xr1[ir]];
                        for (uint32_t k = s; k < e; k++) {
                            uint32_t j = ctx->cell_particles[k];
                            if (j <= i) continue;
                            const float *pj = &ctx->pos_rad[(size_t)j * 4u];
                            float dx, dy, dz;
                            dem_disp_periodic(pi, pj, g, lx, ly, lz, &dx, &dy,
                                              &dz);
                            float cut = ri_skin + pj[3];
                            if (dem_dist_within(dx, dy, dz, cut, NULL)) cnt++;
                        }
                    }
                }
            }
            ctx->deg_out[i] = cnt;
        } else {
            uint32_t base = ctx->pair_off[i];
            uint32_t expected = ctx->pair_off[i + 1u] - base;
            if (expected == 0u) continue;
            uint32_t local_js[32];
            uint32_t *dst_js = local_js;
            int heap_js = 0;
            if (expected > 32u) {
                dst_js = (uint32_t *)malloc((size_t)expected * sizeof(uint32_t));
                if (dst_js == NULL) {
                    if (ctx->oom != NULL) {
                        atomic_store_explicit(ctx->oom, 1u,
                                              memory_order_relaxed);
                    }
                    return;
                }
                heap_js = 1;
            }
            uint32_t cnt = 0u;
            for (uint32_t iz = 0u; iz < nzc; iz++) {
                uint32_t zbase = zn[iz] * ny;
                for (uint32_t iy = 0u; iy < nyc; iy++) {
                    uint32_t rbase = (zbase + yn[iy]) * nx;
                    for (uint32_t ir = 0u; ir < nxr; ir++) {
                        uint32_t s = ctx->cell_offsets[rbase + xr0[ir]];
                        uint32_t e = ctx->cell_offsets[rbase + xr1[ir]];
                        for (uint32_t k = s; k < e; k++) {
                            uint32_t j = ctx->cell_particles[k];
                            if (j <= i) continue;
                            const float *pj = &ctx->pos_rad[(size_t)j * 4u];
                            float dx, dy, dz;
                            dem_disp_periodic(pi, pj, g, lx, ly, lz, &dx, &dy,
                                              &dz);
                            float cut = ri_skin + pj[3];
                            if (dem_dist_within(dx, dy, dz, cut, NULL)) {
                                if (cnt < expected) dst_js[cnt++] = j;
                            }
                        }
                    }
                }
            }
            dem_sort_u32_small(dst_js, cnt);
            for (uint32_t t = 0u; t < cnt; t++) {
                ctx->pairs_out[(size_t)(base + t) * 2u + 0u] = i;
                ctx->pairs_out[(size_t)(base + t) * 2u + 1u] = dst_js[t];
            }
            if (heap_js) free(dst_js);
        }
    }
}

// Hidden HETERO helpers for broadphase pair counting & emission.
DEM_HIDDEN bm_status bm_dem_cpu_bp_count_range(
    const float *pos_rad, const uint32_t *p_cid, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, uint32_t *deg_out,
    const bm_dem_broadphase_params *params, uint32_t i0, uint32_t i1,
    uint32_t threads)
{
    if (i1 <= i0) return BM_OK;
    uint32_t parts = resolve_threads(threads, i1 - i0, 2048u);
    bp_pair_ctx pctx = {pos_rad,      p_cid,   cell_offsets, cell_particles,
                        NULL,         deg_out, NULL,         params->grid,
                        params->skin, i0,      i1,           parts,
                        0,            NULL};
    if (parts == 1u) bp_pair_part(&pctx, 0u);
    else bm_sme_pool_run(bp_pair_part, &pctx, parts);
    return BM_OK;
}

DEM_HIDDEN bm_status bm_dem_cpu_bp_emit_range(
    const float *pos_rad, const uint32_t *p_cid, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const uint32_t *pair_off,
    uint32_t *pairs_out, const bm_dem_broadphase_params *params, uint32_t i0,
    uint32_t i1, uint32_t threads)
{
    if (i1 <= i0) return BM_OK;
    uint32_t parts = resolve_threads(threads, i1 - i0, 2048u);
    _Atomic uint32_t oom = 0u;
    bp_pair_ctx pctx = {pos_rad,   p_cid,   cell_offsets, cell_particles,
                        pair_off,  NULL,    pairs_out,    params->grid,
                        params->skin, i0,   i1,           parts,
                        1,         &oom};
    if (parts == 1u) bp_pair_part(&pctx, 0u);
    else bm_sme_pool_run(bp_pair_part, &pctx, parts);
    return atomic_load_explicit(&oom, memory_order_relaxed) != 0u
               ? BM_ERR_MEMORY
               : BM_OK;
}

bm_status bm_cpu_dem_broadphase_f32(const float *pos_rad,
                                    uint32_t *cell_offsets_out,
                                    uint32_t *cell_particles_out,
                                    uint32_t *pairs_out,
                                    uint32_t *pair_count_out,
                                    const bm_dem_broadphase_params *params,
                                    bm_dem_info *info)
{
    if (pos_rad == NULL || cell_offsets_out == NULL ||
        cell_particles_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_dem_broadphase_params_check(params);
    if (st != BM_OK) return st;
    if (params->max_pairs > 0u && pairs_out == NULL) return BM_ERR_ARG;

    const uint32_t n = params->n;
    const uint32_t n_cells =
        params->grid.nx * params->grid.ny * params->grid.nz;
    const size_t pos_b = (size_t)n * 4u * sizeof(float);
    const size_t off_b = (size_t)(n_cells + 1u) * sizeof(uint32_t);
    const size_t cp_b = (size_t)n * sizeof(uint32_t);
    const size_t pr_b = (size_t)params->max_pairs * 2u * sizeof(uint32_t);
    if (ptr_ranges_overlap(cell_offsets_out, off_b, cell_particles_out, cp_b) ||
        ptr_ranges_overlap(cell_offsets_out, off_b, pairs_out, pr_b) ||
        ptr_ranges_overlap(cell_particles_out, cp_b, pairs_out, pr_b) ||
        ptr_ranges_overlap(cell_offsets_out, off_b, pos_rad, pos_b) ||
        ptr_ranges_overlap(cell_particles_out, cp_b, pos_rad, pos_b) ||
        ptr_ranges_overlap(pairs_out, pr_b, pos_rad, pos_b) ||
        ptr_ranges_overlap(pair_count_out, sizeof(uint32_t), pos_rad, pos_b) ||
        ptr_ranges_overlap(pair_count_out, sizeof(uint32_t), cell_offsets_out,
                           off_b) ||
        ptr_ranges_overlap(pair_count_out, sizeof(uint32_t), cell_particles_out,
                           cp_b) ||
        ptr_ranges_overlap(pair_count_out, sizeof(uint32_t), pairs_out, pr_b)) {
        return BM_ERR_ARG;
    }

    size_t sz_cid = align_up_64((size_t)n * sizeof(uint32_t));
    size_t sz_deg = align_up_64((size_t)(n + 1u) * sizeof(uint32_t));
    int heap_sc = 0;
    uint8_t *sc = (uint8_t *)dem_scratch_alloc(sz_cid + sz_deg, &heap_sc);
    if (sc == NULL) return BM_ERR_MEMORY;
    uint32_t *p_cid = (uint32_t *)sc;
    uint32_t *pair_off = (uint32_t *)(sc + sz_cid);

    st = dem_build_cells_cpu(pos_rad, n, &params->grid, params->skin, p_cid,
                             cell_offsets_out, cell_particles_out,
                             params->threads);
    if (st != BM_OK) {
        dem_scratch_free(sc, heap_sc);
        return st;
    }

    bm_dem_cpu_bp_count_range(pos_rad, p_cid, cell_offsets_out,
                              cell_particles_out, pair_off, params, 0u, n,
                              params->threads);

    uint64_t total_pairs = 0ull;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t d = pair_off[i];
        pair_off[i] = (uint32_t)total_pairs;
        total_pairs += (uint64_t)d;
    }
    pair_off[n] = (uint32_t)total_pairs;

    if (total_pairs > (uint64_t)UINT32_MAX ||
        total_pairs > (uint64_t)params->max_pairs) {
        if (pair_count_out != NULL) {
            *pair_count_out =
                total_pairs > (uint64_t)UINT32_MAX ? UINT32_MAX
                                                   : (uint32_t)total_pairs;
        }
        dem_scratch_free(sc, heap_sc);
        return BM_ERR_RANGE;
    }

    if (total_pairs > 0ull) {
        st = bm_dem_cpu_bp_emit_range(pos_rad, p_cid, cell_offsets_out,
                                      cell_particles_out, pair_off, pairs_out,
                                      params, 0u, n, params->threads);
        if (st != BM_OK) {
            dem_scratch_free(sc, heap_sc);
            return st;
        }
    }

    if (pair_count_out != NULL) *pair_count_out = (uint32_t)total_pairs;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = n;
        info->pair_count = (uint32_t)total_pairs;
    }
    dem_scratch_free(sc, heap_sc);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Core Hertz-Mindlin-Tsuji + Coulomb History + Rolling + Wall Contact Physics
// ---------------------------------------------------------------------------

static inline void dem_closest_pt_triangle(float px, float py, float pz,
                                           const float a[3], const float b[3],
                                           const float c[3], float q[3])
{
    float abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
    float acx = c[0] - a[0], acy = c[1] - a[1], acz = c[2] - a[2];
    float apx = px - a[0], apy = py - a[1], apz = pz - a[2];
    float d1 = abx * apx + aby * apy + abz * apz;
    float d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0.0f && d2 <= 0.0f) {
        q[0] = a[0];
        q[1] = a[1];
        q[2] = a[2];
        return;
    }
    float bpx = px - b[0], bpy = py - b[1], bpz = pz - b[2];
    float d3 = abx * bpx + aby * bpy + abz * bpz;
    float d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0.0f && d4 <= d3) {
        q[0] = b[0];
        q[1] = b[1];
        q[2] = b[2];
        return;
    }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        q[0] = a[0] + v * abx;
        q[1] = a[1] + v * aby;
        q[2] = a[2] + v * abz;
        return;
    }
    float cpx = px - c[0], cpy = py - c[1], cpz = pz - c[2];
    float d5 = abx * cpx + aby * cpy + abz * cpz;
    float d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0.0f && d5 <= d6) {
        q[0] = c[0];
        q[1] = c[1];
        q[2] = c[2];
        return;
    }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        q[0] = a[0] + w * acx;
        q[1] = a[1] + w * acy;
        q[2] = a[2] + w * acz;
        return;
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        q[0] = b[0] + w * (c[0] - b[0]);
        q[1] = b[1] + w * (c[1] - b[1]);
        q[2] = b[2] + w * (c[2] - b[2]);
        return;
    }
    float denom = va + vb + vc;
    float v = vb / denom;
    float w = vc / denom;
    q[0] = a[0] + abx * v + acx * w;
    q[1] = a[1] + aby * v + acy * w;
    q[2] = a[2] + abz * v + acz * w;
}

static inline void dem_hist_lookup(const bm_dem_contact_slot *hist_row,
                                   uint32_t hist_slots, uint32_t partner_id,
                                   float dt_old[3])
{
    dt_old[0] = 0.0f;
    dt_old[1] = 0.0f;
    dt_old[2] = 0.0f;
    if (hist_row == NULL || hist_slots == 0u) return;
    for (uint32_t s = 0u; s < hist_slots; s++) {
        uint32_t pid = hist_row[s].partner_id;
        if (pid == partner_id) {
            dt_old[0] = hist_row[s].dt_x;
            dt_old[1] = hist_row[s].dt_y;
            dt_old[2] = hist_row[s].dt_z;
            return;
        }
        if (pid == BM_DEM_HIST_EMPTY) return;
    }
}

// Evaluates exact Hertz-Mindlin-Tsuji normal + Mindlin-Deresiewicz tangential
// + Coulomb slip + CDT/EPSD rolling resistance for a single contact where
// normal n = (nx, ny, nz) points FROM particle i TOWARD partner j (or wall).
static inline void dem_eval_hmt_contact(
    float nx, float ny, float nz, float dn, float ell_i, float ell_j,
    float r_star, float m_star, const float vi[3], const float wi[3],
    const float vj[3], const float wj[3], const dem_pair_mat *pm, float dt,
    const float dt_old[3], float f_out[3], float t_out[3], float dt_new[3])
{
    // Relative velocity at contact point: (vi - vj) + (ell_i*wi + ell_j*wj) x n
    float ax = ell_i * wi[0] + ell_j * wj[0];
    float ay = ell_i * wi[1] + ell_j * wj[1];
    float az = ell_i * wi[2] + ell_j * wj[2];
    float vrx = (vi[0] - vj[0]) + (ay * nz - az * ny);
    float vry = (vi[1] - vj[1]) + (az * nx - ax * nz);
    float vrz = (vi[2] - vj[2]) + (ax * ny - ay * nx);

    float vn = vrx * nx + vry * ny + vrz * nz;
    float vtx = vrx - vn * nx;
    float vty = vry - vn * ny;
    float vtz = vrz - vn * nz;

    float sqrt_rdn =
        (r_star < 1.0e-15f || dn < 1.0e-15f || r_star > 1.0e15f || dn > 1.0e15f)
            ? (sqrtf(r_star) * sqrtf(dn))
            : sqrtf(r_star * dn);
    float sn = 2.0f * pm->e_star * sqrt_rdn;
    float fn_el = (4.0f / 3.0f) * pm->e_star * sqrt_rdn * dn;
    float fn_damp = pm->damp_coeff * sqrtf(sn * m_star) * vn;
    float fn_hmt = fn_el + fn_damp;
    float fn = 0.0f;
    float fn_fric = 0.0f;
    if (pm->cohesion_model == BM_DEM_COH_NONE) {
        fn = fn_hmt > 0.0f ? fn_hmt : 0.0f;
        fn_fric = fn;
    } else if (pm->cohesion_model == BM_DEM_COH_LINEAR) {
        float fcoh = (float)DEM_PI * pm->coh * r_star * dn;
        fn = fn_hmt - fcoh;
        fn_fric = fn_hmt > 0.0f ? fn_hmt : 0.0f;
    } else {
        float a0 = sqrt_rdn;
        float fcoh = sqrtf(8.0f * (float)DEM_PI * pm->coh * pm->e_star * a0 *
                           a0 * a0);
        fn = fn_hmt - fcoh;
        fn_fric = fn_hmt > 0.0f ? fn_hmt : 0.0f;
    }

    // Tangential Mindlin-Deresiewicz spring + damping with rotated shear history
    float st = 8.0f * pm->g_star * sqrt_rdn;
    float gt = pm->damp_coeff * sqrtf(st * m_star);
    float dot_dn = dt_old[0] * nx + dt_old[1] * ny + dt_old[2] * nz;
    float dtx = (dt_old[0] - dot_dn * nx) + vtx * dt;
    float dty = (dt_old[1] - dot_dn * ny) + vty * dt;
    float dtz = (dt_old[2] - dot_dn * nz) + vtz * dt;

    float ftx = -st * dtx - gt * vtx;
    float fty = -st * dty - gt * vty;
    float ftz = -st * dtz - gt * vtz;

    float ft_lim = pm->mu_s * fn_fric;
    float ft_mag = dem_norm3_safe(ftx, fty, ftz);
    if (ft_mag > ft_lim) {
        if (ft_lim > 0.0f && ft_mag > 0.0f) {
            float sc = ft_lim / ft_mag;
            ftx *= sc;
            fty *= sc;
            ftz *= sc;
            dtx *= sc;
            dty *= sc;
            dtz *= sc;
        } else {
            ftx = 0.0f;
            fty = 0.0f;
            ftz = 0.0f;
            dtx = 0.0f;
            dty = 0.0f;
            dtz = 0.0f;
        }
    }

    dt_new[0] = dtx;
    dt_new[1] = dty;
    dt_new[2] = dtz;

    f_out[0] = -fn * nx + ftx;
    f_out[1] = -fn * ny + fty;
    f_out[2] = -fn * nz + ftz;

    // Lever-arm torque (ell_i * n) x ft
    float tx = ell_i * (ny * ftz - nz * fty);
    float ty = ell_i * (nz * ftx - nx * ftz);
    float tz = ell_i * (nx * fty - ny * ftx);

    // Rolling resistance torque (antisymmetric between pairs)
    if (pm->rolling_model != BM_DEM_ROLL_NONE && pm->mu_r > 0.0f &&
        fn_fric > 0.0f) {
        float wrx = wi[0] - wj[0];
        float wry = wi[1] - wj[1];
        float wrz = wi[2] - wj[2];
        float tr_lim = pm->mu_r * r_star * fn_fric;
        if (pm->rolling_model == BM_DEM_ROLL_CDT) {
            float wm = dem_norm3_safe(wrx, wry, wrz);
            if (wm > 0.0f) {
                tx -= (wrx / wm) * tr_lim;
                ty -= (wry / wm) * tr_lim;
                tz -= (wrz / wm) * tr_lim;
            }
        } else {
            float r2 = r_star * r_star;
            float kr = st * r2;
            float eta_r = pm->damp_coeff * sqrtf(0.4f * st * m_star) * r2;
            float coeff = eta_r + kr * dt;
            float rtx = -coeff * wrx;
            float rty = -coeff * wry;
            float rtz = -coeff * wrz;
            float tr_mag = dem_norm3_safe(rtx, rty, rtz);
            if (tr_mag > tr_lim && tr_mag > 0.0f) {
                rtx = (rtx / tr_mag) * tr_lim;
                rty = (rty / tr_mag) * tr_lim;
                rtz = (rtz / tr_mag) * tr_lim;
            }
            tx += rtx;
            ty += rty;
            tz += rtz;
        }
    }

    t_out[0] = tx;
    t_out[1] = ty;
    t_out[2] = tz;
}

// Evaluates particle-wall contact geometry; returns 1 if overlapping.
static inline int dem_eval_wall_geom(const bm_dem_wall *w, const float pi[4],
                                     float t_elapsed, uint32_t flags,
                                     float *nx_o, float *ny_o, float *nz_o,
                                     float *dn_o, float *ell_o, float vw_o[3],
                                     float ww_o[3])
{
    const float px = pi[0], py = pi[1], pz = pi[2], ri = pi[3];
    if (w->type == BM_DEM_WALL_PLANE) {
        float bx = w->b[0], by = w->b[1], bz = w->b[2];
        float p0x = w->a[0], p0y = w->a[1], p0z = w->a[2];
        if (t_elapsed != 0.0f && (flags & BM_DEM_FLAG_NO_WALL_MOVE) == 0u) {
            float vn_w = w->c[0] * bx + w->c[1] * by + w->c[2] * bz;
            float sh = vn_w * t_elapsed;
            p0x += sh * bx;
            p0y += sh * by;
            p0z += sh * bz;
        }
        float dist = (px - p0x) * bx + (py - p0y) * by + (pz - p0z) * bz;
        float dn = ri - dist;
        if (dn <= 0.0f) return 0;
        *nx_o = -bx;
        *ny_o = -by;
        *nz_o = -bz;
        *dn_o = dn;
        *ell_o = dist > 0.0f ? dist : 0.0f;
        float rcx = (px - dist * bx) - p0x;
        float rcy = (py - dist * by) - p0y;
        float rcz = (pz - dist * bz) - p0z;
        ww_o[0] = w->d[0];
        ww_o[1] = w->d[1];
        ww_o[2] = w->d[2];
        vw_o[0] = w->c[0] + (ww_o[1] * rcz - ww_o[2] * rcy);
        vw_o[1] = w->c[1] + (ww_o[2] * rcx - ww_o[0] * rcz);
        vw_o[2] = w->c[2] + (ww_o[0] * rcy - ww_o[1] * rcx);
        return 1;
    }
    if (w->type == BM_DEM_WALL_CYLINDER) {
        float ax = w->b[0], ay = w->b[1], az = w->b[2];
        float rx = px - w->a[0], ry = py - w->a[1], rz = pz - w->a[2];
        float s = rx * ax + ry * ay + rz * az;
        float hlen = w->d[1];
        if (hlen > 0.0f && fabsf(s) > hlen) return 0;
        float rvx = rx - s * ax, rvy = ry - s * ay, rvz = rz - s * az;
        float rho = dem_norm3_safe(rvx, rvy, rvz);
        float R = w->d[0];
        float dn = rho + ri - R;
        if (dn <= 0.0f) return 0;
        float nx, ny, nz;
        if (rho > 0.0f) {
            nx = rvx / rho;
            ny = rvy / rho;
            nz = rvz / rho;
        } else {
            nx = 1.0f;
            ny = 0.0f;
            nz = 0.0f;
        }
        *nx_o = nx;
        *ny_o = ny;
        *nz_o = nz;
        *dn_o = dn;
        float rem = R - rho;
        *ell_o = rem > 0.0f ? rem : 0.0f;
        float wa = w->d[2];
        ww_o[0] = wa * ax;
        ww_o[1] = wa * ay;
        ww_o[2] = wa * az;
        float rcx = R * nx, rcy = R * ny, rcz = R * nz;
        vw_o[0] = w->c[0] + (ww_o[1] * rcz - ww_o[2] * rcy);
        vw_o[1] = w->c[1] + (ww_o[2] * rcx - ww_o[0] * rcz);
        vw_o[2] = w->c[2] + (ww_o[0] * rcy - ww_o[1] * rcx);
        return 1;
    }
    if (w->type == BM_DEM_WALL_CONE) {
        float ax = w->b[0], ay = w->b[1], az = w->b[2];
        float rx = px - w->a[0], ry = py - w->a[1], rz = pz - w->a[2];
        float s = rx * ax + ry * ay + rz * az;
        float r0 = w->d[0], r1 = w->d[1], zmin = w->d[2], zmax = w->e[0];
        if (s < zmin - ri || s > zmax + ri) return 0;
        float rvx = rx - s * ax, rvy = ry - s * ay, rvz = rz - s * az;
        float rho = dem_norm3_safe(rvx, rvy, rvz);
        float rhx, rhy, rhz;
        if (rho > 0.0f) {
            rhx = rvx / rho;
            rhy = rvy / rho;
            rhz = rvz / rho;
        } else {
            // Pick deterministic vector orthogonal to axis
            if (fabsf(ax) < 0.9f) {
                float cx = 0.0f, cy = -az, cz = ay;
                float cn = dem_norm3_safe(cx, cy, cz);
                rhx = cx / cn;
                rhy = cy / cn;
                rhz = cz / cn;
            } else {
                float cx = az, cy = 0.0f, cz = -ax;
                float cn = dem_norm3_safe(cx, cy, cz);
                rhx = cx / cn;
                rhy = cy / cn;
                rhz = cz / cn;
            }
        }
        float ds = zmax - zmin, dr = r1 - r0;
        float ab_len = dem_norm3_safe(ds, dr, 0.0f);
        float t =
            ((s - zmin) * (ds / ab_len) + (rho - r0) * (dr / ab_len)) / ab_len;
        if (t < 0.0f) t = 0.0f;
        else if (t > 1.0f) t = 1.0f;
        float sq = zmin + t * ds, rq = r0 + t * dr;
        float dn = 0.0f, nx = 0.0f, ny = 0.0f, nz = 0.0f, ell = 0.0f;
        float r_at_s = r0 + ((s - zmin) / ds) * dr;
        if (t > 0.0f && t < 1.0f && rho > r_at_s) {
            float ns = -dr / ab_len, nr = ds / ab_len;
            float d_pen = (rho - r_at_s) * nr;
            dn = ri + d_pen;
            nx = ns * ax + nr * rhx;
            ny = ns * ay + nr * rhy;
            nz = ns * az + nr * rhz;
            ell = 0.0f;
        } else {
            float ms = sq - s, mr = rq - rho;
            float md = hypotf(ms, mr);
            dn = ri - md;
            if (dn <= 0.0f) return 0;
            if (md > 0.0f) {
                float ns = ms / md, nr = mr / md;
                nx = ns * ax + nr * rhx;
                ny = ns * ay + nr * rhy;
                nz = ns * az + nr * rhz;
            } else {
                float ns = -dr / ab_len, nr = ds / ab_len;
                nx = ns * ax + nr * rhx;
                ny = ns * ay + nr * rhy;
                nz = ns * az + nr * rhz;
            }
            ell = md;
        }
        *nx_o = nx;
        *ny_o = ny;
        *nz_o = nz;
        *dn_o = dn;
        *ell_o = ell;
        float wa = w->e[1];
        ww_o[0] = wa * ax;
        ww_o[1] = wa * ay;
        ww_o[2] = wa * az;
        float rcx = rq * rhx, rcy = rq * rhy, rcz = rq * rhz;
        vw_o[0] = w->c[0] + (ww_o[1] * rcz - ww_o[2] * rcy);
        vw_o[1] = w->c[1] + (ww_o[2] * rcx - ww_o[0] * rcz);
        vw_o[2] = w->c[2] + (ww_o[0] * rcy - ww_o[1] * rcx);
        return 1;
    }
    // BM_DEM_WALL_TRIANGLE
    float q[3];
    dem_closest_pt_triangle(px, py, pz, w->a, w->b, w->c, q);
    float ux = q[0] - px, uy = q[1] - py, uz = q[2] - pz;
    float d = 0.0f;
    if (!dem_dist_within(ux, uy, uz, ri, &d)) return 0;
    float dn = ri - d;
    if (dn <= 0.0f) return 0;
    if (d > 0.0f) {
        *nx_o = ux / d;
        *ny_o = uy / d;
        *nz_o = uz / d;
    } else {
        float e1x = w->b[0] - w->a[0], e1y = w->b[1] - w->a[1],
              e1z = w->b[2] - w->a[2];
        float e2x = w->c[0] - w->a[0], e2y = w->c[1] - w->a[1],
              e2z = w->c[2] - w->a[2];
        float cx = e1y * e2z - e1z * e2y;
        float cy = e1z * e2x - e1x * e2z;
        float cz = e1x * e2y - e1y * e2x;
        float cn = dem_norm3_safe(cx, cy, cz);
        *nx_o = -cx / cn;
        *ny_o = -cy / cn;
        *nz_o = -cz / cn;
    }
    *dn_o = dn;
    *ell_o = d;
    vw_o[0] = w->d[0];
    vw_o[1] = w->d[1];
    vw_o[2] = w->d[2];
    ww_o[0] = 0.0f;
    ww_o[1] = 0.0f;
    ww_o[2] = 0.0f;
    return 1;
}

static inline uint32_t dem_validate_particle_kinematics(
    const float *vm, const float *om, const uint32_t *mat_ids, uint32_t idx,
    uint32_t n_materials, const bm_dem_contact_slot *hist_row,
    uint32_t hist_slots)
{
    uint32_t f = 0u;
    if (!isfinite(vm[0]) || !isfinite(vm[1]) || !isfinite(vm[2]) ||
        !isfinite(vm[3]) || !isfinite(om[0]) || !isfinite(om[1]) ||
        !isfinite(om[2])) {
        f |= DEM_ST_NONFINITE;
    }
    if (vm[3] <= 0.0f) f |= DEM_ST_RANGE;
    if (mat_ids != NULL && mat_ids[idx] >= n_materials) f |= DEM_ST_RANGE;
    if (hist_row != NULL && hist_slots > 0u) {
        for (uint32_t s = 0u; s < hist_slots; s++) {
            if (hist_row[s].partner_id == BM_DEM_HIST_EMPTY) break;
            if (!isfinite(hist_row[s].dt_x) || !isfinite(hist_row[s].dt_y) ||
                !isfinite(hist_row[s].dt_z)) {
                f |= DEM_ST_NONFINITE;
            }
        }
    }
    return f;
}

// Evaluates forces, torques, and updated contact history for a single sphere i.
static inline uint32_t dem_eval_sphere_forces_one(
    uint32_t i, const float *pos_rad, const float *vel_mass, const float *omega,
    const uint32_t *mat_ids, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const bm_dem_contact_slot *hist_in,
    bm_dem_contact_slot *hist_out, uint32_t hist_slots,
    const bm_dem_grid_desc *g, float lx, float ly, float lz,
    const dem_pair_mat *pm_tab, uint32_t n_materials, const bm_dem_wall *walls,
    uint32_t n_walls, float dt, float t_elapsed, float gx, float gy, float gz,
    float skin, uint32_t flags, uint32_t exclude_clump_div, float f_out[3],
    float t_out[3], uint32_t *contacts_out)
{
    const float *pi = &pos_rad[(size_t)i * 4u];
    const float *vi = &vel_mass[(size_t)i * 4u];
    const float *wi = &omega[(size_t)i * 4u];
    const bm_dem_contact_slot *h_in =
        (hist_in != NULL && hist_slots > 0u)
            ? &hist_in[(size_t)i * hist_slots]
            : NULL;
    bm_dem_contact_slot *h_out =
        (hist_out != NULL && hist_slots > 0u)
            ? &hist_out[(size_t)i * hist_slots]
            : NULL;

    uint32_t cx = 0u, cy = 0u, cz = 0u;
    uint32_t lf = dem_validate_pos_rad(pi, g, skin, &cx, &cy, &cz);
    lf |= dem_validate_particle_kinematics(vi, wi, mat_ids, i, n_materials,
                                           h_in, hist_slots);
    if (lf != 0u) return lf;

    uint32_t mi_id = mat_ids != NULL ? mat_ids[i] : 0u;
    float ri = pi[3], mi = vi[3];
    float fx = mi * gx, fy = mi * gy, fz = mi * gz;
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    uint32_t h_cnt = 0u;
    uint32_t c_cnt = 0u;
    uint32_t my_clump = exclude_clump_div > 0u ? (i / exclude_clump_div) : 0u;

    uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    uint32_t px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    uint32_t py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    uint32_t pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    uint32_t yn[3], zn[3], nyc = 0u, nzc = 0u;
    uint32_t xr0[2], xr1[2], nxr = 0u;
    dem_axis_neighbors(cy, ny, py, yn, &nyc);
    dem_axis_neighbors(cz, nz, pz, zn, &nzc);
    dem_x_ranges(cx, nx, px, xr0, xr1, &nxr);

    for (uint32_t iz = 0u; iz < nzc; iz++) {
        uint32_t zbase = zn[iz] * ny;
        for (uint32_t iy = 0u; iy < nyc; iy++) {
            uint32_t rbase = (zbase + yn[iy]) * nx;
            for (uint32_t ir = 0u; ir < nxr; ir++) {
                uint32_t s = cell_offsets[rbase + xr0[ir]];
                uint32_t e = cell_offsets[rbase + xr1[ir]];
                for (uint32_t k = s; k < e; k++) {
                    uint32_t j = cell_particles[k];
                    if (j == i) continue;
                    if (exclude_clump_div > 0u &&
                        (j / exclude_clump_div) == my_clump) {
                        continue;
                    }
                    const float *pj = &pos_rad[(size_t)j * 4u];
                    float dx, dy, dz;
                    dem_disp_periodic(pi, pj, g, lx, ly, lz, &dx, &dy, &dz);
                    float rj = pj[3];
                    float cut = ri + rj;
                    float d = 0.0f;
                    if (!dem_dist_within(dx, dy, dz, cut, &d)) continue;
                    float dn = cut - d;
                    if (dn <= 0.0f) continue;

                    const float *vj = &vel_mass[(size_t)j * 4u];
                    const float *wj = &omega[(size_t)j * 4u];
                    if (!isfinite(vj[0]) || !isfinite(vj[1]) ||
                        !isfinite(vj[2]) || !isfinite(vj[3]) ||
                        !isfinite(wj[0]) || !isfinite(wj[1]) ||
                        !isfinite(wj[2]) || !isfinite(rj)) {
                        return DEM_ST_NONFINITE;
                    }
                    uint32_t mj_id = mat_ids != NULL ? mat_ids[j] : 0u;
                    if (vj[3] <= 0.0f || rj <= 0.0f || mj_id >= n_materials) {
                        lf |= DEM_ST_RANGE;
                        continue;
                    }

                    float nx_c, ny_c, nz_c;
                    if (d > 0.0f) {
                        nx_c = dx / d;
                        ny_c = dy / d;
                        nz_c = dz / d;
                    } else {
                        nx_c = 0.0f;
                        ny_c = 0.0f;
                        nz_c = (i < j) ? 1.0f : -1.0f;
                    }
                    float r_sum = ri + rj;
                    float r_star = ri * (rj / r_sum);
                    float mj = vj[3];
                    float m_star = mi * (mj / (mi + mj));
                    float ell_i = d * (ri / r_sum);
                    float ell_j = d * (rj / r_sum);
                    const dem_pair_mat *pm =
                        &pm_tab[mi_id * BM_DEM_MAX_MATERIALS + mj_id];
                    float dt_old[3], dt_new[3], fc[3], tc[3];
                    dem_hist_lookup(h_in, hist_slots, j, dt_old);
                    dem_eval_hmt_contact(nx_c, ny_c, nz_c, dn, ell_i, ell_j,
                                         r_star, m_star, vi, wi, vj, wj, pm, dt,
                                         dt_old, fc, tc, dt_new);
                    fx += fc[0];
                    fy += fc[1];
                    fz += fc[2];
                    tx += tc[0];
                    ty += tc[1];
                    tz += tc[2];
                    c_cnt++;
                    if (h_out != NULL && h_cnt < hist_slots) {
                        h_out[h_cnt].partner_id = j;
                        h_out[h_cnt].dt_x = dt_new[0];
                        h_out[h_cnt].dt_y = dt_new[1];
                        h_out[h_cnt].dt_z = dt_new[2];
                        h_cnt++;
                    }
                }
            }
        }
    }

    // Particle-wall contacts
    for (uint32_t w = 0u; w < n_walls; w++) {
        float nx_w = 0.0f, ny_w = 0.0f, nz_w = 0.0f, dn_w = 0.0f, ell_w = 0.0f;
        float vw[3], ww[3];
        if (!dem_eval_wall_geom(&walls[w], pi, t_elapsed, flags, &nx_w, &ny_w,
                                &nz_w, &dn_w, &ell_w, vw, ww)) {
            continue;
        }
        uint32_t mw_id = walls[w].mat_id;
        const dem_pair_mat *pm = &pm_tab[mi_id * BM_DEM_MAX_MATERIALS + mw_id];
        uint32_t wid = BM_DEM_HIST_WALL_BASE | w;
        float dt_old[3], dt_new[3], fc[3], tc[3];
        dem_hist_lookup(h_in, hist_slots, wid, dt_old);
        dem_eval_hmt_contact(nx_w, ny_w, nz_w, dn_w, ell_w, 0.0f, ri, mi, vi,
                             wi, vw, ww, pm, dt, dt_old, fc, tc, dt_new);
        fx += fc[0];
        fy += fc[1];
        fz += fc[2];
        tx += tc[0];
        ty += tc[1];
        tz += tc[2];
        if (h_out != NULL && h_cnt < hist_slots) {
            h_out[h_cnt].partner_id = wid;
            h_out[h_cnt].dt_x = dt_new[0];
            h_out[h_cnt].dt_y = dt_new[1];
            h_out[h_cnt].dt_z = dt_new[2];
            h_cnt++;
        }
    }

    if (h_out != NULL) {
        for (uint32_t s = h_cnt; s < hist_slots; s++) {
            h_out[s].partner_id = BM_DEM_HIST_EMPTY;
            h_out[s].dt_x = 0.0f;
            h_out[s].dt_y = 0.0f;
            h_out[s].dt_z = 0.0f;
        }
    }

    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) || !isfinite(tx) ||
        !isfinite(ty) || !isfinite(tz)) {
        lf |= DEM_ST_NONFINITE;
    }
    f_out[0] = fx;
    f_out[1] = fy;
    f_out[2] = fz;
    t_out[0] = tx;
    t_out[1] = ty;
    t_out[2] = tz;
    if (contacts_out != NULL) *contacts_out = c_cnt;
    return lf;
}

// ---------------------------------------------------------------------------
// Pillar 2: Hertz-Mindlin-Tsuji Contact Forces & Torques Kernel
// ---------------------------------------------------------------------------

typedef struct forces_part_ctx {
    const float *pos_rad;
    const float *vel_mass;
    const float *omega;
    const uint32_t *mat_ids;
    const uint32_t *cell_offsets;
    const uint32_t *cell_particles;
    const bm_dem_contact_slot *hist_in;
    float *force_out;
    float *torque_out;
    bm_dem_contact_slot *hist_out;
    const bm_dem_forces_params *params;
    const dem_pair_mat *pm_tab;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t parts;
    _Atomic uint32_t *status;
    _Atomic uint64_t *contacts;
    double part_ssq[BM_SME_MAX_THREADS];
    double part_peak[BM_SME_MAX_THREADS];
    int want_stats;
} forces_part_ctx;

static void forces_worker(void *vctx, uint32_t part)
{
    forces_part_ctx *ctx = (forces_part_ctx *)vctx;
    uint32_t span = ctx->i_end - ctx->i_start;
    uint32_t i0 = ctx->i_start + (uint32_t)(((uint64_t)span * part) / ctx->parts);
    uint32_t i1 =
        ctx->i_start + (uint32_t)(((uint64_t)span * (part + 1u)) / ctx->parts);
    const bm_dem_forces_params *p = ctx->params;
    const bm_dem_grid_desc *g = &p->grid;
    const float lx = (float)g->nx * g->cell_size;
    const float ly = (float)g->ny * g->cell_size;
    const float lz = (float)g->nz * g->cell_size;

    uint32_t lf = 0u;
    uint64_t lc = 0ull;
    double lssq = 0.0, lpeak = 0.0;
    for (uint32_t i = i0; i < i1; i++) {
        float fc[3], tc[3];
        uint32_t nc = 0u;
        uint32_t pf = dem_eval_sphere_forces_one(
            i, ctx->pos_rad, ctx->vel_mass, ctx->omega, ctx->mat_ids,
            ctx->cell_offsets, ctx->cell_particles, ctx->hist_in, ctx->hist_out,
            p->hist_slots, g, lx, ly, lz, ctx->pm_tab, p->n_materials, p->walls,
            p->n_walls, p->dt, 0.0f, p->gx, p->gy, p->gz, p->skin, p->flags, 0u,
            fc, tc, &nc);
        lf |= pf;
        if (pf == 0u) {
            float *fo = &ctx->force_out[(size_t)i * 4u];
            float *to = &ctx->torque_out[(size_t)i * 4u];
            fo[0] = fc[0];
            fo[1] = fc[1];
            fo[2] = fc[2];
            fo[3] = 0.0f;
            to[0] = tc[0];
            to[1] = tc[1];
            to[2] = tc[2];
            to[3] = 0.0f;
            lc += (uint64_t)nc;
            if (ctx->want_stats) {
                double fx = (double)fc[0], fy = (double)fc[1],
                       fz = (double)fc[2];
                double f2 = fx * fx + fy * fy + fz * fz;
                lssq += f2;
                double fm = sqrt(f2);
                if (fm > lpeak) lpeak = fm;
            }
        }
    }
    if (lf != 0u) {
        atomic_fetch_or_explicit(ctx->status, lf, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(ctx->contacts, lc, memory_order_relaxed);
    ctx->part_ssq[part] = lssq;
    ctx->part_peak[part] = lpeak;
}

DEM_HIDDEN bm_status bm_dem_cpu_forces_range(
    const float *pos_rad, const float *vel_mass, const float *omega,
    const uint32_t *mat_ids, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const bm_dem_contact_slot *hist_in,
    float *force_out, float *torque_out, bm_dem_contact_slot *hist_out,
    const bm_dem_forces_params *params, const dem_pair_mat *pm_tab,
    uint32_t i0, uint32_t i1, uint32_t threads, int validate_grid,
    int want_stats, uint64_t *contacts_out, double *ssq_out, double *peak_out)
{
    uint32_t n_cells = params->grid.nx * params->grid.ny * params->grid.nz;
    uint32_t gf = 0u;
    if (validate_grid) {
        gf = dem_validate_cell_grid(cell_offsets, cell_particles, n_cells,
                                    params->n);
    }
    if (gf != 0u) {
        // Still scan particle inputs in [i0, i1) so NONFINITE outranks RANGE!
        uint32_t scan_f = gf;
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t cx, cy, cz;
            scan_f |= dem_validate_pos_rad(&pos_rad[(size_t)i * 4u],
                                           &params->grid, params->skin, &cx,
                                           &cy, &cz);
            const bm_dem_contact_slot *hr =
                (hist_in != NULL && params->hist_slots > 0u)
                    ? &hist_in[(size_t)i * params->hist_slots]
                    : NULL;
            scan_f |= dem_validate_particle_kinematics(
                &vel_mass[(size_t)i * 4u], &omega[(size_t)i * 4u], mat_ids, i,
                params->n_materials, hr, params->hist_slots);
            if ((scan_f & DEM_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
        }
        return BM_ERR_RANGE;
    }
    if (i1 <= i0) {
        if (contacts_out != NULL) *contacts_out = 0ull;
        if (ssq_out != NULL) *ssq_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    uint32_t parts = resolve_threads(threads, i1 - i0, 1024u);
    _Atomic uint32_t st_flags = 0u;
    _Atomic uint64_t contacts = 0ull;
    forces_part_ctx fctx;
    memset(&fctx, 0, sizeof fctx);
    fctx.pos_rad = pos_rad;
    fctx.vel_mass = vel_mass;
    fctx.omega = omega;
    fctx.mat_ids = mat_ids;
    fctx.cell_offsets = cell_offsets;
    fctx.cell_particles = cell_particles;
    fctx.hist_in = hist_in;
    fctx.force_out = force_out;
    fctx.torque_out = torque_out;
    fctx.hist_out = hist_out;
    fctx.params = params;
    fctx.pm_tab = pm_tab;
    fctx.i_start = i0;
    fctx.i_end = i1;
    fctx.parts = parts;
    fctx.status = &st_flags;
    fctx.contacts = &contacts;
    fctx.want_stats = want_stats;
    if (parts == 1u) forces_worker(&fctx, 0u);
    else bm_sme_pool_run(forces_worker, &fctx, parts);

    uint32_t f = atomic_load_explicit(&st_flags, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);
    if (contacts_out != NULL) {
        *contacts_out = atomic_load_explicit(&contacts, memory_order_relaxed);
    }
    if (want_stats) {
        double ssq = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            ssq += fctx.part_ssq[t];
            if (fctx.part_peak[t] > pk) pk = fctx.part_peak[t];
        }
        if (ssq_out != NULL) *ssq_out = ssq;
        if (peak_out != NULL) *peak_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_dem_forces_f32(const float *pos_rad, const float *vel_mass,
                                const float *omega, const uint32_t *mat_ids,
                                const uint32_t *cell_offsets,
                                const uint32_t *cell_particles,
                                const bm_dem_contact_slot *hist_in,
                                float *force_out, float *torque_out,
                                bm_dem_contact_slot *hist_out,
                                const bm_dem_forces_params *params,
                                bm_dem_info *info)
{
    if (pos_rad == NULL || vel_mass == NULL || omega == NULL ||
        cell_offsets == NULL || cell_particles == NULL || force_out == NULL ||
        torque_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_dem_forces_params_check(params);
    if (st != BM_OK) return st;

    const uint32_t n = params->n;
    const uint32_t n_cells =
        params->grid.nx * params->grid.ny * params->grid.nz;
    const size_t f4_b = (size_t)n * 4u * sizeof(float);
    const size_t co_b = (size_t)(n_cells + 1u) * sizeof(uint32_t);
    const size_t cp_b = (size_t)n * sizeof(uint32_t);
    const size_t mi_b = mat_ids != NULL ? (size_t)n * sizeof(uint32_t) : 0u;
    const size_t hb =
        params->hist_slots > 0u
            ? (size_t)n * params->hist_slots * sizeof(bm_dem_contact_slot)
            : 0u;
    if (ptr_ranges_overlap(force_out, f4_b, torque_out, f4_b) ||
        ptr_ranges_overlap(force_out, f4_b, pos_rad, f4_b) ||
        ptr_ranges_overlap(force_out, f4_b, vel_mass, f4_b) ||
        ptr_ranges_overlap(force_out, f4_b, omega, f4_b) ||
        ptr_ranges_overlap(force_out, f4_b, cell_offsets, co_b) ||
        ptr_ranges_overlap(force_out, f4_b, cell_particles, cp_b) ||
        ptr_ranges_overlap(force_out, f4_b, mat_ids, mi_b) ||
        ptr_ranges_overlap(torque_out, f4_b, pos_rad, f4_b) ||
        ptr_ranges_overlap(torque_out, f4_b, vel_mass, f4_b) ||
        ptr_ranges_overlap(torque_out, f4_b, omega, f4_b) ||
        ptr_ranges_overlap(torque_out, f4_b, cell_offsets, co_b) ||
        ptr_ranges_overlap(torque_out, f4_b, cell_particles, cp_b) ||
        ptr_ranges_overlap(torque_out, f4_b, mat_ids, mi_b)) {
        return BM_ERR_ARG;
    }
    if (hist_out != NULL && hb > 0u) {
        if (ptr_ranges_overlap(hist_out, hb, force_out, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, torque_out, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, pos_rad, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, vel_mass, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, omega, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, cell_offsets, co_b) ||
            ptr_ranges_overlap(hist_out, hb, cell_particles, cp_b) ||
            ptr_ranges_overlap(hist_out, hb, mat_ids, mi_b) ||
            ptr_ranges_overlap(hist_out, hb, hist_in, hb)) {
            return BM_ERR_ARG;
        }
    }

    dem_pair_mat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    st = bm_dem_build_pair_table(params->materials, params->n_materials,
                                 pm_tab);
    if (st != BM_OK) return st;

    uint64_t c_doubled = 0ull;
    double ssq = 0.0, peak = 0.0;
    st = bm_dem_cpu_forces_range(
        pos_rad, vel_mass, omega, mat_ids, cell_offsets, cell_particles,
        hist_in, force_out, torque_out, hist_out, params, pm_tab, 0u, n,
        params->threads, 1, info != NULL, &c_doubled, &ssq, &peak);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = n;
        info->contact_count = (uint32_t)(c_doubled / 2ull);
        info->output_rms = sqrt(ssq / (double)n);
        info->output_peak = peak;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Multi-Substep Granular Velocity-Verlet + Persistent History
// ---------------------------------------------------------------------------

typedef struct step_worker_ctx {
    const float *pos_cur;
    const float *vel_cur;
    const float *omg_cur;
    float *pos_nxt;
    float *vel_nxt;
    float *omg_nxt;
    const uint32_t *mat_ids;
    const uint32_t *cell_offsets;
    const uint32_t *cell_particles;
    const bm_dem_contact_slot *hist_cur;
    bm_dem_contact_slot *hist_nxt;
    const bm_dem_step_params *p;
    const dem_pair_mat *pm_tab;
    uint32_t n;
    uint32_t parts;
    int stage; // 0 = initial half-kick+drift, 1 = middle full-kick+drift, 2 = final half-kick
    float t_elapsed;
    _Atomic uint32_t *status;
} step_worker_ctx;

static void step_substep_part(void *vctx, uint32_t part)
{
    step_worker_ctx *ctx = (step_worker_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)ctx->n * part) / ctx->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)ctx->n * (part + 1u)) / ctx->parts);
    const bm_dem_step_params *p = ctx->p;
    const bm_dem_grid_desc *g = &p->grid;
    const float lx = (float)g->nx * g->cell_size;
    const float ly = (float)g->ny * g->cell_size;
    const float lz = (float)g->nz * g->cell_size;
    const uint32_t px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const uint32_t py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const uint32_t pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const float dt = p->dt;
    const float hdt = 0.5f * dt;
    const float dt_hist = (ctx->stage == 0) ? 0.0f : dt;
    const float ldf = p->linear_damp > 0.0f ? expf(-p->linear_damp * dt) : 1.0f;
    const float adf =
        p->angular_damp > 0.0f ? expf(-p->angular_damp * dt) : 1.0f;
    uint32_t lf = 0u;

    for (uint32_t i = i0; i < i1; i++) {
        float fc[3], tc[3];
        uint32_t pf = dem_eval_sphere_forces_one(
            i, ctx->pos_cur, ctx->vel_cur, ctx->omg_cur, ctx->mat_ids,
            ctx->cell_offsets, ctx->cell_particles, ctx->hist_cur,
            ctx->stage == 0 ? NULL : ctx->hist_nxt, p->hist_slots, g, lx, ly,
            lz, ctx->pm_tab, p->n_materials, p->walls, p->n_walls, dt_hist,
            ctx->t_elapsed, p->gx, p->gy, p->gz, p->skin, p->flags, 0u, fc, tc,
            NULL);
        lf |= pf;
        if (pf != 0u) continue;

        const float *pi = &ctx->pos_cur[(size_t)i * 4u];
        const float *vi = &ctx->vel_cur[(size_t)i * 4u];
        const float *wi = &ctx->omg_cur[(size_t)i * 4u];
        float ri = pi[3], mi = vi[3];
        float ax = fc[0] / mi, ay = fc[1] / mi, az = fc[2] / mi;
        float alx =
            (tc[0] == 0.0f) ? 0.0f : (2.5f * ((tc[0] / mi) / ri) / ri);
        float aly =
            (tc[1] == 0.0f) ? 0.0f : (2.5f * ((tc[1] / mi) / ri) / ri);
        float alz =
            (tc[2] == 0.0f) ? 0.0f : (2.5f * ((tc[2] / mi) / ri) / ri);

        float vx = vi[0], vy = vi[1], vz = vi[2];
        float wx = wi[0], wy = wi[1], wz = wi[2];
        float nx = pi[0], ny = pi[1], nz = pi[2];

        if (ctx->stage == 0) {
            vx += hdt * ax;
            vy += hdt * ay;
            vz += hdt * az;
            wx += hdt * alx;
            wy += hdt * aly;
            wz += hdt * alz;
            nx += dt * vx;
            ny += dt * vy;
            nz += dt * vz;
        } else if (ctx->stage == 1) {
            // End of substep k half-kick + damping + start of substep k+1 kick
            vx = (vx + hdt * ax) * ldf + hdt * ax;
            vy = (vy + hdt * ay) * ldf + hdt * ay;
            vz = (vz + hdt * az) * ldf + hdt * az;
            wx = (wx + hdt * alx) * adf + hdt * alx;
            wy = (wy + hdt * aly) * adf + hdt * aly;
            wz = (wz + hdt * alz) * adf + hdt * alz;
            nx += dt * vx;
            ny += dt * vy;
            nz += dt * vz;
        } else {
            // Final half-kick + damping (no drift)
            vx = (vx + hdt * ax) * ldf;
            vy = (vy + hdt * ay) * ldf;
            vz = (vz + hdt * az) * ldf;
            wx = (wx + hdt * alx) * adf;
            wy = (wy + hdt * aly) * adf;
            wz = (wz + hdt * alz) * adf;
        }

        if (ctx->stage != 2) {
            if (px) nx = dem_wrap_axis(nx, g->origin_x, lx);
            if (py) ny = dem_wrap_axis(ny, g->origin_y, ly);
            if (pz) nz = dem_wrap_axis(nz, g->origin_z, lz);
        }
        if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz) || !isfinite(vx) ||
            !isfinite(vy) || !isfinite(vz) || !isfinite(wx) || !isfinite(wy) ||
            !isfinite(wz)) {
            lf |= DEM_ST_NONFINITE;
            continue;
        }
        float *po = &ctx->pos_nxt[(size_t)i * 4u];
        float *vo = &ctx->vel_nxt[(size_t)i * 4u];
        float *wo = &ctx->omg_nxt[(size_t)i * 4u];
        po[0] = nx;
        po[1] = ny;
        po[2] = nz;
        po[3] = ri;
        vo[0] = vx;
        vo[1] = vy;
        vo[2] = vz;
        vo[3] = mi;
        wo[0] = wx;
        wo[1] = wy;
        wo[2] = wz;
        wo[3] = 0.0f;
    }
    if (lf != 0u) {
        atomic_fetch_or_explicit(ctx->status, lf, memory_order_relaxed);
    }
}

static bm_status dem_step_one_ensemble(
    const float *pos_in, const float *vel_in, const float *omg_in,
    const uint32_t *mat_ids, const bm_dem_contact_slot *hist_in, float *pos_out,
    float *vel_out, float *omg_out, bm_dem_contact_slot *hist_out,
    const bm_dem_step_params *p, const dem_pair_mat *pm_tab, uint32_t threads)
{
    const uint32_t n = p->n;
    const uint32_t n_cells = p->grid.nx * p->grid.ny * p->grid.nz;
    const uint32_t hs = p->hist_slots;
    const size_t f4_b = align_up_64((size_t)n * 4u * sizeof(float));
    const size_t cid_b = align_up_64((size_t)n * sizeof(uint32_t));
    const size_t co_b = align_up_64((size_t)(n_cells + 1u) * sizeof(uint32_t));
    const size_t hb =
        hs > 0u ? align_up_64((size_t)n * hs * sizeof(bm_dem_contact_slot)) : 0u;

    const size_t total_sc = 3u * f4_b + 2u * cid_b + co_b + 2u * hb;
    int sc_slot = -1;
    uint8_t *sc = (uint8_t *)dem_scratch_alloc(total_sc, &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    size_t off = 0u;
    float *pos_tmp = (float *)(sc + off);
    off += f4_b;
    float *vel_tmp = (float *)(sc + off);
    off += f4_b;
    float *omg_tmp = (float *)(sc + off);
    off += f4_b;
    uint32_t *p_cid = (uint32_t *)(sc + off);
    off += cid_b;
    uint32_t *cell_particles = (uint32_t *)(sc + off);
    off += cid_b;
    uint32_t *cell_offsets = (uint32_t *)(sc + off);
    off += co_b;
    bm_dem_contact_slot *h_a =
        hb > 0u ? (bm_dem_contact_slot *)(sc + off) : NULL;
    off += hb;
    bm_dem_contact_slot *h_b =
        hb > 0u ? (bm_dem_contact_slot *)(sc + off) : NULL;

    // Initialize persistent history buffer a
    if (hb > 0u) {
        if (hist_in != NULL) {
            memcpy(h_a, hist_in, (size_t)n * hs * sizeof(bm_dem_contact_slot));
        } else {
            size_t total_slots = (size_t)n * hs;
            for (size_t s = 0u; s < total_slots; s++) {
                h_a[s].partner_id = BM_DEM_HIST_EMPTY;
                h_a[s].dt_x = 0.0f;
                h_a[s].dt_y = 0.0f;
                h_a[s].dt_z = 0.0f;
            }
        }
    }

    uint32_t parts = resolve_threads(threads, n, 1024u);
    const float *cur_p = pos_in;
    const float *cur_v = vel_in;
    const float *cur_w = omg_in;
    float *nxt_p = (p->n_substeps & 1u) ? pos_tmp : pos_out;
    float *nxt_v = (p->n_substeps & 1u) ? vel_tmp : vel_out;
    float *nxt_w = (p->n_substeps & 1u) ? omg_tmp : omg_out;

    bm_status st = BM_OK;
    // Stage 0: initial force evaluation (dt_hist = 0), half-kick, and drift to x^1
    st = dem_build_cells_cpu(cur_p, n, &p->grid, p->skin, p_cid, cell_offsets,
                             cell_particles, threads);
    if (st != BM_OK) {
        dem_scratch_free(sc, sc_slot);
        return st;
    }
    _Atomic uint32_t st_flags = 0u;
    step_worker_ctx wctx = {cur_p,        cur_v,        cur_w,       nxt_p,
                            nxt_v,        nxt_w,        mat_ids,     cell_offsets,
                            cell_particles, h_a,        h_b,         p,
                            pm_tab,       n,            parts,       0,
                            0.0f,         &st_flags};
    if (parts == 1u) step_substep_part(&wctx, 0u);
    else bm_sme_pool_run(step_substep_part, &wctx, parts);
    uint32_t f = atomic_load_explicit(&st_flags, memory_order_relaxed);
    if (f != 0u) {
        dem_scratch_free(sc, sc_slot);
        return flags_to_status(f);
    }

    bm_dem_contact_slot *h_cur = h_a;
    bm_dem_contact_slot *h_nxt = h_b;
    cur_p = nxt_p;
    cur_v = nxt_v;
    cur_w = nxt_w;

    for (uint32_t k = 0u; k < p->n_substeps; k++) {
        int is_last = (k + 1u == p->n_substeps);
        if (is_last) {
            nxt_p = pos_out;
            nxt_v = vel_out;
            nxt_w = omg_out;
        } else {
            nxt_p = (cur_p == pos_out) ? pos_tmp : pos_out;
            nxt_v = (cur_v == vel_out) ? vel_tmp : vel_out;
            nxt_w = (cur_w == omg_out) ? omg_tmp : omg_out;
        }
        st = dem_build_cells_cpu(cur_p, n, &p->grid, p->skin, p_cid,
                                 cell_offsets, cell_particles, threads);
        if (st != BM_OK) {
            dem_scratch_free(sc, sc_slot);
            return st;
        }
        atomic_store_explicit(&st_flags, 0u, memory_order_relaxed);
        wctx.pos_cur = cur_p;
        wctx.vel_cur = cur_v;
        wctx.omg_cur = cur_w;
        wctx.pos_nxt = nxt_p;
        wctx.vel_nxt = nxt_v;
        wctx.omg_nxt = nxt_w;
        wctx.hist_cur = h_cur;
        wctx.hist_nxt = (is_last && hist_out != NULL) ? hist_out : h_nxt;
        wctx.stage = is_last ? 2 : 1;
        wctx.t_elapsed = (float)(k + 1u) * p->dt;
        if (parts == 1u) step_substep_part(&wctx, 0u);
        else bm_sme_pool_run(step_substep_part, &wctx, parts);
        f = atomic_load_explicit(&st_flags, memory_order_relaxed);
        if (f != 0u) {
            dem_scratch_free(sc, sc_slot);
            return flags_to_status(f);
        }
        bm_dem_contact_slot *ht = h_cur;
        h_cur = h_nxt;
        h_nxt = ht;
        cur_p = nxt_p;
        cur_v = nxt_v;
        cur_w = nxt_w;
    }

    dem_scratch_free(sc, sc_slot);
    return BM_OK;
}

typedef struct step_batch_ctx {
    const float *pos_in;
    const float *vel_in;
    const float *omg_in;
    const uint32_t *mat_ids;
    const bm_dem_contact_slot *hist_in;
    float *pos_out;
    float *vel_out;
    float *omg_out;
    bm_dem_contact_slot *hist_out;
    const bm_dem_step_params *p;
    const dem_pair_mat *pm_tab;
    uint32_t b0;
    uint32_t b1;
    uint32_t parts;
    _Atomic uint32_t *status;
} step_batch_ctx;

static void step_batch_part(void *vctx, uint32_t part)
{
    step_batch_ctx *ctx = (step_batch_ctx *)vctx;
    uint32_t span = ctx->b1 - ctx->b0;
    uint32_t i0 = ctx->b0 + (uint32_t)(((uint64_t)span * part) / ctx->parts);
    uint32_t i1 =
        ctx->b0 + (uint32_t)(((uint64_t)span * (part + 1u)) / ctx->parts);
    const uint32_t n = ctx->p->n;
    const uint32_t hs = ctx->p->hist_slots;
    uint32_t lf = 0u;
    for (uint32_t b = i0; b < i1; b++) {
        size_t o4 = (size_t)b * n * 4u;
        size_t oh = (size_t)b * n * hs;
        bm_status st = dem_step_one_ensemble(
            ctx->pos_in + o4, ctx->vel_in + o4, ctx->omg_in + o4,
            ctx->mat_ids != NULL ? (ctx->mat_ids + (size_t)b * n) : NULL,
            (ctx->hist_in != NULL && hs > 0u) ? (ctx->hist_in + oh) : NULL,
            ctx->pos_out + o4, ctx->vel_out + o4, ctx->omg_out + o4,
            (ctx->hist_out != NULL && hs > 0u) ? (ctx->hist_out + oh) : NULL,
            ctx->p, ctx->pm_tab, 1u);
        if (st == BM_ERR_NONFINITE) lf |= DEM_ST_NONFINITE;
        else if (st == BM_ERR_RANGE) lf |= DEM_ST_RANGE;
        else if (st == BM_ERR_MEMORY) lf |= 4u;
    }
    if (lf != 0u) {
        atomic_fetch_or_explicit(ctx->status, lf, memory_order_relaxed);
    }
}

DEM_HIDDEN bm_status bm_dem_cpu_step_batch_range(
    const float *pos_in, const float *vel_in, const float *omg_in,
    const uint32_t *mat_ids, const bm_dem_contact_slot *hist_in, float *pos_out,
    float *vel_out, float *omg_out, bm_dem_contact_slot *hist_out,
    const bm_dem_step_params *p, const dem_pair_mat *pm_tab, uint32_t b0,
    uint32_t b1, uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    uint32_t span = b1 - b0;
    uint32_t n = p->n;
    uint32_t hs = p->hist_slots;
    uint32_t inner_t = resolve_threads(threads, n, 256u);
    if (span == 1u || (span < inner_t && inner_t > 1u)) {
        bm_status worst = BM_OK;
        for (uint32_t b = b0; b < b1; b++) {
            size_t o4 = (size_t)b * n * 4u;
            size_t oh = (size_t)b * n * hs;
            bm_status st = dem_step_one_ensemble(
                pos_in + o4, vel_in + o4, omg_in + o4,
                mat_ids != NULL ? (mat_ids + (size_t)b * n) : NULL,
                (hist_in != NULL && hs > 0u) ? (hist_in + oh) : NULL,
                pos_out + o4, vel_out + o4, omg_out + o4,
                (hist_out != NULL && hs > 0u) ? (hist_out + oh) : NULL, p,
                pm_tab, threads);
            worst = merge_status(worst, st);
        }
        return worst;
    }
    uint32_t parts = resolve_threads(threads, span, 1u);
    if (parts == 1u) {
        bm_status worst = BM_OK;
        for (uint32_t b = b0; b < b1; b++) {
            size_t o4 = (size_t)b * n * 4u;
            size_t oh = (size_t)b * n * hs;
            bm_status st = dem_step_one_ensemble(
                pos_in + o4, vel_in + o4, omg_in + o4,
                mat_ids != NULL ? (mat_ids + (size_t)b * n) : NULL,
                (hist_in != NULL && hs > 0u) ? (hist_in + oh) : NULL,
                pos_out + o4, vel_out + o4, omg_out + o4,
                (hist_out != NULL && hs > 0u) ? (hist_out + oh) : NULL, p,
                pm_tab, 1u);
            worst = merge_status(worst, st);
        }
        return worst;
    }
    _Atomic uint32_t st_flags = 0u;
    step_batch_ctx bctx = {pos_in,  vel_in,  omg_in,  mat_ids,  hist_in,
                           pos_out, vel_out, omg_out, hist_out, p,
                           pm_tab,  b0,      b1,      parts,    &st_flags};
    bm_sme_pool_run(step_batch_part, &bctx, parts);
    uint32_t f = atomic_load_explicit(&st_flags, memory_order_relaxed);
    if ((f & 4u) != 0u) return BM_ERR_MEMORY;
    return flags_to_status(f);
}

bm_status bm_cpu_dem_step_f32(const float *pos_rad_in, const float *vel_mass_in,
                              const float *omega_in, const uint32_t *mat_ids,
                              const bm_dem_contact_slot *hist_in,
                              float *pos_rad_out, float *vel_mass_out,
                              float *omega_out, bm_dem_contact_slot *hist_out,
                              const bm_dem_step_params *params,
                              bm_dem_info *info)
{
    if (pos_rad_in == NULL || vel_mass_in == NULL || omega_in == NULL ||
        pos_rad_out == NULL || vel_mass_out == NULL || omega_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_dem_step_params_check(params);
    if (st != BM_OK) return st;

    uint32_t batch = params->batch == 0u ? 1u : params->batch;
    size_t total_n = (size_t)params->n * batch;
    size_t f4_b = total_n * 4u * sizeof(float);
    size_t mi_b = mat_ids != NULL ? total_n * sizeof(uint32_t) : 0u;
    size_t hb = params->hist_slots > 0u
                    ? total_n * params->hist_slots * sizeof(bm_dem_contact_slot)
                    : 0u;
    // Output-output and output-input overlap checks
    if (ptr_ranges_overlap(pos_rad_out, f4_b, vel_mass_out, f4_b) ||
        ptr_ranges_overlap(pos_rad_out, f4_b, omega_out, f4_b) ||
        ptr_ranges_overlap(vel_mass_out, f4_b, omega_out, f4_b) ||
        ptr_ranges_overlap(pos_rad_out, f4_b, pos_rad_in, f4_b) ||
        ptr_ranges_overlap(pos_rad_out, f4_b, vel_mass_in, f4_b) ||
        ptr_ranges_overlap(pos_rad_out, f4_b, omega_in, f4_b) ||
        ptr_ranges_overlap(pos_rad_out, f4_b, mat_ids, mi_b) ||
        ptr_ranges_overlap(vel_mass_out, f4_b, pos_rad_in, f4_b) ||
        ptr_ranges_overlap(vel_mass_out, f4_b, vel_mass_in, f4_b) ||
        ptr_ranges_overlap(vel_mass_out, f4_b, omega_in, f4_b) ||
        ptr_ranges_overlap(vel_mass_out, f4_b, mat_ids, mi_b) ||
        ptr_ranges_overlap(omega_out, f4_b, pos_rad_in, f4_b) ||
        ptr_ranges_overlap(omega_out, f4_b, vel_mass_in, f4_b) ||
        ptr_ranges_overlap(omega_out, f4_b, omega_in, f4_b) ||
        ptr_ranges_overlap(omega_out, f4_b, mat_ids, mi_b)) {
        return BM_ERR_ARG;
    }
    if (hist_out != NULL && hb > 0u) {
        if (ptr_ranges_overlap(hist_out, hb, pos_rad_out, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, vel_mass_out, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, omega_out, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, pos_rad_in, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, vel_mass_in, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, omega_in, f4_b) ||
            ptr_ranges_overlap(hist_out, hb, mat_ids, mi_b) ||
            ptr_ranges_overlap(hist_out, hb, hist_in, hb)) {
            return BM_ERR_ARG;
        }
    }

    dem_pair_mat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    st = bm_dem_build_pair_table(params->materials, params->n_materials,
                                 pm_tab);
    if (st != BM_OK) return st;

    st = bm_dem_cpu_step_batch_range(pos_rad_in, vel_mass_in, omega_in, mat_ids,
                                     hist_in, pos_rad_out, vel_mass_out,
                                     omega_out, hist_out, params, pm_tab, 0u,
                                     batch, params->threads);
    if (st != BM_OK) return st;

    if (info != NULL) {
        double ssq = 0.0, peak = 0.0;
        for (size_t i = 0u; i < total_n; i++) {
            const float *v = &vel_mass_out[i * 4u];
            double v2 = (double)v[0] * v[0] + (double)v[1] * v[1] +
                        (double)v[2] * v[2];
            ssq += v2;
            double vm = sqrt(v2);
            if (vm > peak) peak = vm;
        }
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)total_n;
        info->output_rms = sqrt(ssq / (double)total_n);
        info->output_peak = peak;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Multi-Sphere Rigid Clump Assembly & Symplectic DLM Quaternion Engine
// ---------------------------------------------------------------------------

static inline void dem_quat_rot(const float q[4], const float v[3], float o[3])
{
    // Scalar-first versor q = (w, x, y, z): R(q) v = v + 2 w (qv x v) + 2 qv x (qv x v)
    float w = q[0], qx = q[1], qy = q[2], qz = q[3];
    float tx = 2.0f * (qy * v[2] - qz * v[1]);
    float ty = 2.0f * (qz * v[0] - qx * v[2]);
    float tz = 2.0f * (qx * v[1] - qy * v[0]);
    o[0] = v[0] + w * tx + (qy * tz - qz * ty);
    o[1] = v[1] + w * ty + (qz * tx - qx * tz);
    o[2] = v[2] + w * tz + (qx * ty - qy * tx);
}

static inline void dem_quat_rot_inv(const float q[4], const float v[3],
                                    float o[3])
{
    // R(q)^T v = R(conj(q)) v
    float qc[4] = {q[0], -q[1], -q[2], -q[3]};
    dem_quat_rot(qc, v, o);
}

// One exact 1-axis symplectic Dullweber-Leimkuhler-McLachlan sub-rotation
// around principal body axis `axis` (0=X, 1=Y, 2=Z) over time step `tau`.
static inline void dem_dlm_axis(float q[4], float pi[3], float I_axis,
                                float tau, int axis)
{
    float theta = (pi[axis] / I_axis) * tau;
    float half_th = 0.5f * theta;
    float ch = cosf(half_th);
    float sh = sinf(half_th);
    // Double-angle cos(theta), sin(theta) preserving ct^2 + st^2 == 1
    float ct = ch * ch - sh * sh;
    float st = 2.0f * sh * ch;
    float w = q[0], x = q[1], y = q[2], z = q[3];
    if (axis == 0) {
        q[0] = w * ch - x * sh;
        q[1] = w * sh + x * ch;
        q[2] = y * ch + z * sh;
        q[3] = z * ch - y * sh;
        float p1 = pi[1], p2 = pi[2];
        pi[1] = ct * p1 + st * p2;
        pi[2] = -st * p1 + ct * p2;
    } else if (axis == 1) {
        q[0] = w * ch - y * sh;
        q[1] = x * ch - z * sh;
        q[2] = w * sh + y * ch;
        q[3] = z * ch + x * sh;
        float p2 = pi[2], p0 = pi[0];
        pi[2] = ct * p2 + st * p0;
        pi[0] = -st * p2 + ct * p0;
    } else {
        q[0] = w * ch - z * sh;
        q[1] = x * ch + y * sh;
        q[2] = y * ch - x * sh;
        q[3] = w * sh + z * ch;
        float p0 = pi[0], p1 = pi[1];
        pi[0] = ct * p0 + st * p1;
        pi[1] = -st * p0 + ct * p1;
    }
}

// 2nd-order symmetric Strang DLM free-rigid-body step over dt:
//   Phi_1(dt/2) o Phi_2(dt/2) o Phi_3(dt) o Phi_2(dt/2) o Phi_1(dt/2)
static inline void dem_dlm_free_step(float q[4], float pi[3],
                                     const float I[3], float dt)
{
    float hdt = 0.5f * dt;
    dem_dlm_axis(q, pi, I[0], hdt, 0);
    dem_dlm_axis(q, pi, I[1], hdt, 1);
    dem_dlm_axis(q, pi, I[2], dt, 2);
    dem_dlm_axis(q, pi, I[1], hdt, 1);
    dem_dlm_axis(q, pi, I[0], hdt, 0);
    float qn = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (qn > 0.0f) {
        q[0] /= qn;
        q[1] /= qn;
        q[2] /= qn;
        q[3] /= qn;
    }
}

typedef struct clump_pose_ctx {
    const float *c_pos_mass;
    const float *c_quat;
    const float *c_vel;
    const float *c_omg_b;
    const float *c_inertia;
    const float *local_spheres;
    const uint32_t *c_mat_ids;
    float *s_pos_rad;
    float *s_vel_mass;
    float *s_omg;
    uint32_t *s_mat_ids;
    uint32_t n_clumps;
    uint32_t sc;
    uint32_t n_materials;
    uint32_t parts;
    _Atomic uint32_t *status;
} clump_pose_ctx;

static void clump_pose_part(void *vctx, uint32_t part)
{
    clump_pose_ctx *ctx = (clump_pose_ctx *)vctx;
    uint32_t c0 = (uint32_t)(((uint64_t)ctx->n_clumps * part) / ctx->parts);
    uint32_t c1 =
        (uint32_t)(((uint64_t)ctx->n_clumps * (part + 1u)) / ctx->parts);
    uint32_t sc = ctx->sc;
    uint32_t lf = 0u;
    for (uint32_t c = c0; c < c1; c++) {
        const float *pm = &ctx->c_pos_mass[(size_t)c * 4u];
        const float *q = &ctx->c_quat[(size_t)c * 4u];
        const float *v = &ctx->c_vel[(size_t)c * 4u];
        const float *wb = &ctx->c_omg_b[(size_t)c * 4u];
        const float *I = &ctx->c_inertia[(size_t)c * 4u];
        if (!isfinite(pm[0]) || !isfinite(pm[1]) || !isfinite(pm[2]) ||
            !isfinite(pm[3]) || !isfinite(q[0]) || !isfinite(q[1]) ||
            !isfinite(q[2]) || !isfinite(q[3]) || !isfinite(v[0]) ||
            !isfinite(v[1]) || !isfinite(v[2]) || !isfinite(wb[0]) ||
            !isfinite(wb[1]) || !isfinite(wb[2]) || !isfinite(I[0]) ||
            !isfinite(I[1]) || !isfinite(I[2])) {
            lf |= DEM_ST_NONFINITE;
            continue;
        }
        float qn2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        if (!isfinite(qn2)) {
            lf |= DEM_ST_NONFINITE;
            continue;
        }
        if (pm[3] <= 0.0f || I[0] <= 0.0f || I[1] <= 0.0f || I[2] <= 0.0f ||
            qn2 <= 0.0f || fabsf(sqrtf(qn2) - 1.0f) > 1.0e-2f) {
            lf |= DEM_ST_RANGE;
        }
        uint32_t mid = ctx->c_mat_ids != NULL ? ctx->c_mat_ids[c] : 0u;
        if (mid >= ctx->n_materials) lf |= DEM_ST_RANGE;

        float qnorm[4];
        float inv_qn = qn2 > 0.0f ? (1.0f / sqrtf(qn2)) : 1.0f;
        qnorm[0] = q[0] * inv_qn;
        qnorm[1] = q[1] * inv_qn;
        qnorm[2] = q[2] * inv_qn;
        qnorm[3] = q[3] * inv_qn;
        float ww[3];
        dem_quat_rot(qnorm, wb, ww);

        for (uint32_t s = 0u; s < sc; s++) {
            size_t si = (size_t)c * sc + s;
            const float *ls = &ctx->local_spheres[si * 4u];
            if (!isfinite(ls[0]) || !isfinite(ls[1]) || !isfinite(ls[2]) ||
                !isfinite(ls[3])) {
                lf |= DEM_ST_NONFINITE;
                continue;
            }
            if (ls[3] <= 0.0f) lf |= DEM_ST_RANGE;
            float r_w[3];
            dem_quat_rot(qnorm, ls, r_w);
            float *sp = &ctx->s_pos_rad[si * 4u];
            float *sv = &ctx->s_vel_mass[si * 4u];
            float *sw = &ctx->s_omg[si * 4u];
            sp[0] = pm[0] + r_w[0];
            sp[1] = pm[1] + r_w[1];
            sp[2] = pm[2] + r_w[2];
            sp[3] = ls[3];
            sv[0] = v[0] + (ww[1] * r_w[2] - ww[2] * r_w[1]);
            sv[1] = v[1] + (ww[2] * r_w[0] - ww[0] * r_w[2]);
            sv[2] = v[2] + (ww[0] * r_w[1] - ww[1] * r_w[0]);
            sv[3] = pm[3];
            sw[0] = ww[0];
            sw[1] = ww[1];
            sw[2] = ww[2];
            sw[3] = 0.0f;
            if (ctx->s_mat_ids != NULL) ctx->s_mat_ids[si] = mid;
        }
    }
    if (lf != 0u) {
        atomic_fetch_or_explicit(ctx->status, lf, memory_order_relaxed);
    }
}

typedef struct clump_step_part_ctx {
    const float *c_pos_cur;
    const float *c_quat_cur;
    const float *c_vel_cur;
    const float *c_omg_cur;
    const float *c_inertia;
    const float *local_spheres;
    const float *s_pos_rad;
    const float *s_vel_mass;
    const float *s_omg;
    const uint32_t *s_mat_ids;
    const uint32_t *cell_offsets;
    const uint32_t *cell_particles;
    const bm_dem_contact_slot *hist_cur;
    bm_dem_contact_slot *hist_nxt;
    float *c_pos_nxt;
    float *c_quat_nxt;
    float *c_vel_nxt;
    float *c_omg_nxt;
    const bm_dem_clump_step_params *p;
    const dem_pair_mat *pm_tab;
    uint32_t c_start;
    uint32_t c_end;
    uint32_t parts;
    int stage;
    float t_elapsed;
    _Atomic uint32_t *status;
} clump_step_part_ctx;

static void clump_substep_worker(void *vctx, uint32_t part)
{
    clump_step_part_ctx *ctx = (clump_step_part_ctx *)vctx;
    uint32_t span = ctx->c_end - ctx->c_start;
    uint32_t c0 = ctx->c_start + (uint32_t)(((uint64_t)span * part) / ctx->parts);
    uint32_t c1 =
        ctx->c_start + (uint32_t)(((uint64_t)span * (part + 1u)) / ctx->parts);
    const bm_dem_clump_step_params *p = ctx->p;
    const bm_dem_grid_desc *g = &p->grid;
    const float lx = (float)g->nx * g->cell_size;
    const float ly = (float)g->ny * g->cell_size;
    const float lz = (float)g->nz * g->cell_size;
    const uint32_t px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const uint32_t py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const uint32_t pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const uint32_t sc = p->spheres_per_clump;
    const float dt = p->dt;
    const float hdt = 0.5f * dt;
    const float dt_hist = (ctx->stage == 0) ? 0.0f : dt;
    const float ldf = p->linear_damp > 0.0f ? expf(-p->linear_damp * dt) : 1.0f;
    const float adf =
        p->angular_damp > 0.0f ? expf(-p->angular_damp * dt) : 1.0f;
    uint32_t lf = 0u;

    for (uint32_t c = c0; c < c1; c++) {
        const float *pm = &ctx->c_pos_cur[(size_t)c * 4u];
        const float *qin = &ctx->c_quat_cur[(size_t)c * 4u];
        const float *vin = &ctx->c_vel_cur[(size_t)c * 4u];
        const float *win = &ctx->c_omg_cur[(size_t)c * 4u];
        const float *I = &ctx->c_inertia[(size_t)c * 4u];
        float M = pm[3];
        float q[4] = {qin[0], qin[1], qin[2], qin[3]};
        float qn = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        if (qn > 0.0f) {
            q[0] /= qn;
            q[1] /= qn;
            q[2] /= qn;
            q[3] /= qn;
        }

        // Accumulate contact forces and lever-arm torques from constituent spheres
        float F[3] = {M * p->gx, M * p->gy, M * p->gz};
        float Tw[3] = {0.0f, 0.0f, 0.0f};
        uint32_t cf = 0u;
        for (uint32_t s = 0u; s < sc; s++) {
            uint32_t si = c * sc + s;
            float fs[3], ts[3];
            uint32_t pf = dem_eval_sphere_forces_one(
                si, ctx->s_pos_rad, ctx->s_vel_mass, ctx->s_omg, ctx->s_mat_ids,
                ctx->cell_offsets, ctx->cell_particles, ctx->hist_cur,
                ctx->stage == 0 ? NULL : ctx->hist_nxt, p->hist_slots, g, lx,
                ly, lz, ctx->pm_tab, p->n_materials, p->walls, p->n_walls,
                dt_hist, ctx->t_elapsed, 0.0f, 0.0f, 0.0f, p->skin, p->flags,
                sc, fs, ts, NULL);
            cf |= pf;
            if (pf != 0u) continue;
            float r_w[3];
            dem_quat_rot(q, &ctx->local_spheres[(size_t)si * 4u], r_w);
            F[0] += fs[0];
            F[1] += fs[1];
            F[2] += fs[2];
            Tw[0] += (r_w[1] * fs[2] - r_w[2] * fs[1]) + ts[0];
            Tw[1] += (r_w[2] * fs[0] - r_w[0] * fs[2]) + ts[1];
            Tw[2] += (r_w[0] * fs[1] - r_w[1] * fs[0]) + ts[2];
        }
        lf |= cf;
        if (cf != 0u) continue;

        float Tb[3];
        dem_quat_rot_inv(q, Tw, Tb);
        float ax = F[0] / M, ay = F[1] / M, az = F[2] / M;
        float vx = vin[0], vy = vin[1], vz = vin[2];
        float pi_b[3] = {I[0] * win[0], I[1] * win[1], I[2] * win[2]};
        float nx = pm[0], ny = pm[1], nz = pm[2];

        if (ctx->stage == 0) {
            vx += hdt * ax;
            vy += hdt * ay;
            vz += hdt * az;
            pi_b[0] += hdt * Tb[0];
            pi_b[1] += hdt * Tb[1];
            pi_b[2] += hdt * Tb[2];
            nx += dt * vx;
            ny += dt * vy;
            nz += dt * vz;
            dem_dlm_free_step(q, pi_b, I, dt);
        } else if (ctx->stage == 1) {
            vx = (vx + hdt * ax) * ldf + hdt * ax;
            vy = (vy + hdt * ay) * ldf + hdt * ay;
            vz = (vz + hdt * az) * ldf + hdt * az;
            pi_b[0] = (pi_b[0] + hdt * Tb[0]) * adf + hdt * Tb[0];
            pi_b[1] = (pi_b[1] + hdt * Tb[1]) * adf + hdt * Tb[1];
            pi_b[2] = (pi_b[2] + hdt * Tb[2]) * adf + hdt * Tb[2];
            nx += dt * vx;
            ny += dt * vy;
            nz += dt * vz;
            dem_dlm_free_step(q, pi_b, I, dt);
        } else {
            vx = (vx + hdt * ax) * ldf;
            vy = (vy + hdt * ay) * ldf;
            vz = (vz + hdt * az) * ldf;
            pi_b[0] = (pi_b[0] + hdt * Tb[0]) * adf;
            pi_b[1] = (pi_b[1] + hdt * Tb[1]) * adf;
            pi_b[2] = (pi_b[2] + hdt * Tb[2]) * adf;
        }

        if (ctx->stage != 2) {
            if (px) nx = dem_wrap_axis(nx, g->origin_x, lx);
            if (py) ny = dem_wrap_axis(ny, g->origin_y, ly);
            if (pz) nz = dem_wrap_axis(nz, g->origin_z, lz);
        }
        float wx = pi_b[0] / I[0];
        float wy = pi_b[1] / I[1];
        float wz = pi_b[2] / I[2];
        if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz) || !isfinite(vx) ||
            !isfinite(vy) || !isfinite(vz) || !isfinite(wx) || !isfinite(wy) ||
            !isfinite(wz) || !isfinite(q[0]) || !isfinite(q[1]) ||
            !isfinite(q[2]) || !isfinite(q[3])) {
            lf |= DEM_ST_NONFINITE;
            continue;
        }
        float *po = &ctx->c_pos_nxt[(size_t)c * 4u];
        float *qo = &ctx->c_quat_nxt[(size_t)c * 4u];
        float *vo = &ctx->c_vel_nxt[(size_t)c * 4u];
        float *wo = &ctx->c_omg_nxt[(size_t)c * 4u];
        po[0] = nx;
        po[1] = ny;
        po[2] = nz;
        po[3] = M;
        qo[0] = q[0];
        qo[1] = q[1];
        qo[2] = q[2];
        qo[3] = q[3];
        vo[0] = vx;
        vo[1] = vy;
        vo[2] = vz;
        vo[3] = 0.0f;
        wo[0] = wx;
        wo[1] = wy;
        wo[2] = wz;
        wo[3] = 0.0f;
    }
    if (lf != 0u) {
        atomic_fetch_or_explicit(ctx->status, lf, memory_order_relaxed);
    }
}

// Hidden HETERO helper: executes one clump substep on clumps [c0, c1) given
// already-mapped constituent spheres and cell hash.
DEM_HIDDEN bm_status bm_dem_cpu_clump_substep_range(
    const float *c_pos_cur, const float *c_quat_cur, const float *c_vel_cur,
    const float *c_omg_cur, const float *c_inertia, const float *local_spheres,
    const float *s_pos_rad, const float *s_vel_mass, const float *s_omg,
    const uint32_t *s_mat_ids, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const bm_dem_contact_slot *hist_cur,
    bm_dem_contact_slot *hist_nxt, float *c_pos_nxt, float *c_quat_nxt,
    float *c_vel_nxt, float *c_omg_nxt, const bm_dem_clump_step_params *p,
    const dem_pair_mat *pm_tab, uint32_t c0, uint32_t c1, int stage,
    float t_elapsed, uint32_t threads)
{
    if (c1 <= c0) return BM_OK;
    uint32_t parts = resolve_threads(threads, c1 - c0, 256u);
    _Atomic uint32_t st_flags = 0u;
    clump_step_part_ctx cctx = {c_pos_cur,   c_quat_cur,   c_vel_cur,
                                c_omg_cur,   c_inertia,    local_spheres,
                                s_pos_rad,   s_vel_mass,   s_omg,
                                s_mat_ids,   cell_offsets, cell_particles,
                                hist_cur,    hist_nxt,     c_pos_nxt,
                                c_quat_nxt,  c_vel_nxt,    c_omg_nxt,
                                p,           pm_tab,       c0,
                                c1,          parts,        stage,
                                t_elapsed,   &st_flags};
    if (parts == 1u) clump_substep_worker(&cctx, 0u);
    else bm_sme_pool_run(clump_substep_worker, &cctx, parts);
    uint32_t f = atomic_load_explicit(&st_flags, memory_order_relaxed);
    return flags_to_status(f);
}

static bm_status dem_clump_step_one_ensemble(
    const float *c_pos_in, const float *c_quat_in, const float *c_vel_in,
    const float *c_omg_in, const float *c_inertia, const float *local_spheres,
    const uint32_t *c_mat_ids, const bm_dem_contact_slot *hist_in,
    float *c_pos_out, float *c_quat_out, float *c_vel_out, float *c_omg_out,
    bm_dem_contact_slot *hist_out, const bm_dem_clump_step_params *p,
    const dem_pair_mat *pm_tab, uint32_t threads)
{
    const uint32_t nc = p->n_clumps;
    const uint32_t sc_cnt = p->spheres_per_clump;
    const uint32_t ns = nc * sc_cnt;
    const uint32_t n_cells = p->grid.nx * p->grid.ny * p->grid.nz;
    const uint32_t hs = p->hist_slots;

    const size_t c4_b = align_up_64((size_t)nc * 4u * sizeof(float));
    const size_t s4_b = align_up_64((size_t)ns * 4u * sizeof(float));
    const size_t su_b = align_up_64((size_t)ns * sizeof(uint32_t));
    const size_t co_b = align_up_64((size_t)(n_cells + 1u) * sizeof(uint32_t));
    const size_t hb =
        hs > 0u ? align_up_64((size_t)ns * hs * sizeof(bm_dem_contact_slot)) : 0u;
    const size_t sm_b = c_mat_ids != NULL ? su_b : 0u;

    const size_t total_sc =
        4u * c4_b + 3u * s4_b + 2u * su_b + sm_b + co_b + 2u * hb;
    int sc_slot = -1;
    uint8_t *sc = (uint8_t *)dem_scratch_alloc(total_sc, &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    size_t off = 0u;
    float *cp_tmp = (float *)(sc + off);
    off += c4_b;
    float *cq_tmp = (float *)(sc + off);
    off += c4_b;
    float *cv_tmp = (float *)(sc + off);
    off += c4_b;
    float *cw_tmp = (float *)(sc + off);
    off += c4_b;
    float *s_pos = (float *)(sc + off);
    off += s4_b;
    float *s_vel = (float *)(sc + off);
    off += s4_b;
    float *s_omg = (float *)(sc + off);
    off += s4_b;
    uint32_t *p_cid = (uint32_t *)(sc + off);
    off += su_b;
    uint32_t *cell_particles = (uint32_t *)(sc + off);
    off += su_b;
    uint32_t *s_mat = sm_b > 0u ? (uint32_t *)(sc + off) : NULL;
    off += sm_b;
    uint32_t *cell_offsets = (uint32_t *)(sc + off);
    off += co_b;
    bm_dem_contact_slot *h_a =
        hb > 0u ? (bm_dem_contact_slot *)(sc + off) : NULL;
    off += hb;
    bm_dem_contact_slot *h_b =
        hb > 0u ? (bm_dem_contact_slot *)(sc + off) : NULL;

    if (hb > 0u) {
        if (hist_in != NULL) {
            memcpy(h_a, hist_in, (size_t)ns * hs * sizeof(bm_dem_contact_slot));
        } else {
            size_t total_slots = (size_t)ns * hs;
            for (size_t s = 0u; s < total_slots; s++) {
                h_a[s].partner_id = BM_DEM_HIST_EMPTY;
                h_a[s].dt_x = 0.0f;
                h_a[s].dt_y = 0.0f;
                h_a[s].dt_z = 0.0f;
            }
        }
    }

    const float *cur_p = c_pos_in;
    const float *cur_q = c_quat_in;
    const float *cur_v = c_vel_in;
    const float *cur_w = c_omg_in;
    float *nxt_p = (p->n_substeps & 1u) ? cp_tmp : c_pos_out;
    float *nxt_q = (p->n_substeps & 1u) ? cq_tmp : c_quat_out;
    float *nxt_v = (p->n_substeps & 1u) ? cv_tmp : c_vel_out;
    float *nxt_w = (p->n_substeps & 1u) ? cw_tmp : c_omg_out;

    uint32_t pose_parts = resolve_threads(threads, nc, 512u);
    _Atomic uint32_t st_flags = 0u;
    clump_pose_ctx pctx = {cur_p, cur_q,   cur_v,   cur_w,       c_inertia,
                           local_spheres,  c_mat_ids, s_pos,     s_vel,
                           s_omg, s_mat,   nc,      sc_cnt,      p->n_materials,
                           pose_parts,     &st_flags};
    if (pose_parts == 1u) clump_pose_part(&pctx, 0u);
    else bm_sme_pool_run(clump_pose_part, &pctx, pose_parts);
    uint32_t f = atomic_load_explicit(&st_flags, memory_order_relaxed);
    if (f != 0u) {
        dem_scratch_free(sc, sc_slot);
        return flags_to_status(f);
    }

    bm_status st = dem_build_cells_cpu(s_pos, ns, &p->grid, p->skin, p_cid,
                                       cell_offsets, cell_particles, threads);
    if (st != BM_OK) {
        dem_scratch_free(sc, sc_slot);
        return st;
    }

    st = bm_dem_cpu_clump_substep_range(
        cur_p, cur_q, cur_v, cur_w, c_inertia, local_spheres, s_pos, s_vel,
        s_omg, s_mat, cell_offsets, cell_particles, h_a, h_b, nxt_p, nxt_q,
        nxt_v, nxt_w, p, pm_tab, 0u, nc, 0, 0.0f, threads);
    if (st != BM_OK) {
        dem_scratch_free(sc, sc_slot);
        return st;
    }

    bm_dem_contact_slot *h_cur = h_a;
    bm_dem_contact_slot *h_nxt = h_b;
    cur_p = nxt_p;
    cur_q = nxt_q;
    cur_v = nxt_v;
    cur_w = nxt_w;

    for (uint32_t k = 0u; k < p->n_substeps; k++) {
        int is_last = (k + 1u == p->n_substeps);
        if (is_last) {
            nxt_p = c_pos_out;
            nxt_q = c_quat_out;
            nxt_v = c_vel_out;
            nxt_w = c_omg_out;
        } else {
            nxt_p = (cur_p == c_pos_out) ? cp_tmp : c_pos_out;
            nxt_q = (cur_q == c_quat_out) ? cq_tmp : c_quat_out;
            nxt_v = (cur_v == c_vel_out) ? cv_tmp : c_vel_out;
            nxt_w = (cur_w == c_omg_out) ? cw_tmp : c_omg_out;
        }
        atomic_store_explicit(&st_flags, 0u, memory_order_relaxed);
        pctx.c_pos_mass = cur_p;
        pctx.c_quat = cur_q;
        pctx.c_vel = cur_v;
        pctx.c_omg_b = cur_w;
        if (pose_parts == 1u) clump_pose_part(&pctx, 0u);
        else bm_sme_pool_run(clump_pose_part, &pctx, pose_parts);
        f = atomic_load_explicit(&st_flags, memory_order_relaxed);
        if (f != 0u) {
            dem_scratch_free(sc, sc_slot);
            return flags_to_status(f);
        }
        st = dem_build_cells_cpu(s_pos, ns, &p->grid, p->skin, p_cid,
                                 cell_offsets, cell_particles, threads);
        if (st != BM_OK) {
            dem_scratch_free(sc, sc_slot);
            return st;
        }
        bm_dem_contact_slot *h_dst =
            (is_last && hist_out != NULL) ? hist_out : h_nxt;
        st = bm_dem_cpu_clump_substep_range(
            cur_p, cur_q, cur_v, cur_w, c_inertia, local_spheres, s_pos, s_vel,
            s_omg, s_mat, cell_offsets, cell_particles, h_cur, h_dst, nxt_p,
            nxt_q, nxt_v, nxt_w, p, pm_tab, 0u, nc, is_last ? 2 : 1,
            (float)(k + 1u) * p->dt, threads);
        if (st != BM_OK) {
            dem_scratch_free(sc, sc_slot);
            return st;
        }
        bm_dem_contact_slot *ht = h_cur;
        h_cur = h_nxt;
        h_nxt = ht;
        cur_p = nxt_p;
        cur_q = nxt_q;
        cur_v = nxt_v;
        cur_w = nxt_w;
    }

    dem_scratch_free(sc, sc_slot);
    return BM_OK;
}

typedef struct clump_batch_ctx {
    const float *c_pos_in;
    const float *c_quat_in;
    const float *c_vel_in;
    const float *c_omg_in;
    const float *c_inertia;
    const float *local_spheres;
    const uint32_t *c_mat_ids;
    const bm_dem_contact_slot *hist_in;
    float *c_pos_out;
    float *c_quat_out;
    float *c_vel_out;
    float *c_omg_out;
    bm_dem_contact_slot *hist_out;
    const bm_dem_clump_step_params *p;
    const dem_pair_mat *pm_tab;
    uint32_t b0;
    uint32_t b1;
    uint32_t parts;
    _Atomic uint32_t *status;
} clump_batch_ctx;

static void clump_batch_part(void *vctx, uint32_t part)
{
    clump_batch_ctx *ctx = (clump_batch_ctx *)vctx;
    uint32_t span = ctx->b1 - ctx->b0;
    uint32_t i0 = ctx->b0 + (uint32_t)(((uint64_t)span * part) / ctx->parts);
    uint32_t i1 =
        ctx->b0 + (uint32_t)(((uint64_t)span * (part + 1u)) / ctx->parts);
    const uint32_t nc = ctx->p->n_clumps;
    const uint32_t ns = nc * ctx->p->spheres_per_clump;
    const uint32_t hs = ctx->p->hist_slots;
    uint32_t lf = 0u;
    for (uint32_t b = i0; b < i1; b++) {
        size_t oc = (size_t)b * nc * 4u;
        size_t os = (size_t)b * ns * 4u;
        size_t oh = (size_t)b * ns * hs;
        bm_status st = dem_clump_step_one_ensemble(
            ctx->c_pos_in + oc, ctx->c_quat_in + oc, ctx->c_vel_in + oc,
            ctx->c_omg_in + oc, ctx->c_inertia + oc, ctx->local_spheres + os,
            ctx->c_mat_ids != NULL ? (ctx->c_mat_ids + (size_t)b * nc) : NULL,
            (ctx->hist_in != NULL && hs > 0u) ? (ctx->hist_in + oh) : NULL,
            ctx->c_pos_out + oc, ctx->c_quat_out + oc, ctx->c_vel_out + oc,
            ctx->c_omg_out + oc,
            (ctx->hist_out != NULL && hs > 0u) ? (ctx->hist_out + oh) : NULL,
            ctx->p, ctx->pm_tab, 1u);
        if (st == BM_ERR_NONFINITE) lf |= DEM_ST_NONFINITE;
        else if (st == BM_ERR_RANGE) lf |= DEM_ST_RANGE;
        else if (st == BM_ERR_MEMORY) lf |= 4u;
    }
    if (lf != 0u) {
        atomic_fetch_or_explicit(ctx->status, lf, memory_order_relaxed);
    }
}

DEM_HIDDEN bm_status bm_dem_cpu_clump_step_batch_range(
    const float *c_pos_in, const float *c_quat_in, const float *c_vel_in,
    const float *c_omg_in, const float *c_inertia, const float *local_spheres,
    const uint32_t *c_mat_ids, const bm_dem_contact_slot *hist_in,
    float *c_pos_out, float *c_quat_out, float *c_vel_out, float *c_omg_out,
    bm_dem_contact_slot *hist_out, const bm_dem_clump_step_params *p,
    const dem_pair_mat *pm_tab, uint32_t b0, uint32_t b1, uint32_t threads)
{
    if (b1 <= b0) return BM_OK;
    uint32_t span = b1 - b0;
    uint32_t nc = p->n_clumps;
    uint32_t ns = nc * p->spheres_per_clump;
    uint32_t hs = p->hist_slots;
    uint32_t inner_t = resolve_threads(threads, nc, 64u);
    if (span == 1u || (span < inner_t && inner_t > 1u)) {
        bm_status worst = BM_OK;
        for (uint32_t b = b0; b < b1; b++) {
            size_t oc = (size_t)b * nc * 4u;
            size_t os = (size_t)b * ns * 4u;
            size_t oh = (size_t)b * ns * hs;
            bm_status st = dem_clump_step_one_ensemble(
                c_pos_in + oc, c_quat_in + oc, c_vel_in + oc, c_omg_in + oc,
                c_inertia + oc, local_spheres + os,
                c_mat_ids != NULL ? (c_mat_ids + (size_t)b * nc) : NULL,
                (hist_in != NULL && hs > 0u) ? (hist_in + oh) : NULL,
                c_pos_out + oc, c_quat_out + oc, c_vel_out + oc, c_omg_out + oc,
                (hist_out != NULL && hs > 0u) ? (hist_out + oh) : NULL, p,
                pm_tab, threads);
            worst = merge_status(worst, st);
        }
        return worst;
    }
    uint32_t parts = resolve_threads(threads, span, 1u);
    if (parts == 1u) {
        bm_status worst = BM_OK;
        for (uint32_t b = b0; b < b1; b++) {
            size_t oc = (size_t)b * nc * 4u;
            size_t os = (size_t)b * ns * 4u;
            size_t oh = (size_t)b * ns * hs;
            bm_status st = dem_clump_step_one_ensemble(
                c_pos_in + oc, c_quat_in + oc, c_vel_in + oc, c_omg_in + oc,
                c_inertia + oc, local_spheres + os,
                c_mat_ids != NULL ? (c_mat_ids + (size_t)b * nc) : NULL,
                (hist_in != NULL && hs > 0u) ? (hist_in + oh) : NULL,
                c_pos_out + oc, c_quat_out + oc, c_vel_out + oc, c_omg_out + oc,
                (hist_out != NULL && hs > 0u) ? (hist_out + oh) : NULL, p,
                pm_tab, 1u);
            worst = merge_status(worst, st);
        }
        return worst;
    }
    _Atomic uint32_t st_flags = 0u;
    clump_batch_ctx bctx = {c_pos_in,      c_quat_in, c_vel_in, c_omg_in,
                            c_inertia,     local_spheres, c_mat_ids, hist_in,
                            c_pos_out,     c_quat_out, c_vel_out, c_omg_out,
                            hist_out,      p,         pm_tab,   b0,
                            b1,            parts,     &st_flags};
    bm_sme_pool_run(clump_batch_part, &bctx, parts);
    uint32_t f = atomic_load_explicit(&st_flags, memory_order_relaxed);
    if ((f & 4u) != 0u) return BM_ERR_MEMORY;
    return flags_to_status(f);
}

bm_status bm_cpu_dem_clump_step_f32(
    const float *clump_pos_mass_in, const float *clump_quat_in,
    const float *clump_vel_in, const float *clump_omega_body_in,
    const float *clump_inertia, const float *local_spheres,
    const uint32_t *clump_mat_ids, const bm_dem_contact_slot *hist_in,
    float *clump_pos_mass_out, float *clump_quat_out, float *clump_vel_out,
    float *clump_omega_body_out, bm_dem_contact_slot *hist_out,
    const bm_dem_clump_step_params *params, bm_dem_info *info)
{
    if (clump_pos_mass_in == NULL || clump_quat_in == NULL ||
        clump_vel_in == NULL || clump_omega_body_in == NULL ||
        clump_inertia == NULL || local_spheres == NULL ||
        clump_pos_mass_out == NULL || clump_quat_out == NULL ||
        clump_vel_out == NULL || clump_omega_body_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_dem_clump_step_params_check(params);
    if (st != BM_OK) return st;

    uint32_t batch = params->batch == 0u ? 1u : params->batch;
    size_t total_c = (size_t)params->n_clumps * batch;
    size_t total_s = total_c * params->spheres_per_clump;
    size_t c4_b = total_c * 4u * sizeof(float);
    size_t ls_b = total_s * 4u * sizeof(float);
    size_t mi_b = clump_mat_ids != NULL ? total_c * sizeof(uint32_t) : 0u;
    size_t hb = params->hist_slots > 0u
                    ? total_s * params->hist_slots * sizeof(bm_dem_contact_slot)
                    : 0u;

    const void *outs[5] = {clump_pos_mass_out, clump_quat_out, clump_vel_out,
                           clump_omega_body_out, hist_out};
    size_t out_len[5] = {c4_b, c4_b, c4_b, c4_b,
                         (hist_out != NULL ? hb : 0u)};
    const void *ins[8] = {clump_pos_mass_in, clump_quat_in, clump_vel_in,
                          clump_omega_body_in, clump_inertia, local_spheres,
                          clump_mat_ids, hist_in};
    size_t in_len[8] = {c4_b, c4_b, c4_b, c4_b, c4_b, ls_b, mi_b,
                        (hist_in != NULL ? hb : 0u)};
    for (int i = 0; i < 5; i++) {
        if (outs[i] == NULL || out_len[i] == 0u) continue;
        for (int j = i + 1; j < 5; j++) {
            if (ptr_ranges_overlap(outs[i], out_len[i], outs[j], out_len[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int j = 0; j < 8; j++) {
            if (ptr_ranges_overlap(outs[i], out_len[i], ins[j], in_len[j])) {
                return BM_ERR_ARG;
            }
        }
    }

    dem_pair_mat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    st = bm_dem_build_pair_table(params->materials, params->n_materials,
                                 pm_tab);
    if (st != BM_OK) return st;

    st = bm_dem_cpu_clump_step_batch_range(
        clump_pos_mass_in, clump_quat_in, clump_vel_in, clump_omega_body_in,
        clump_inertia, local_spheres, clump_mat_ids, hist_in,
        clump_pos_mass_out, clump_quat_out, clump_vel_out, clump_omega_body_out,
        hist_out, params, pm_tab, 0u, batch, params->threads);
    if (st != BM_OK) return st;

    if (info != NULL) {
        double ssq = 0.0, peak = 0.0;
        for (size_t i = 0u; i < total_c; i++) {
            const float *v = &clump_vel_out[i * 4u];
            double v2 = (double)v[0] * v[0] + (double)v[1] * v[1] +
                        (double)v[2] * v[2];
            ssq += v2;
            double vm = sqrt(v2);
            if (vm > peak) peak = vm;
        }
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)total_c;
        info->output_rms = sqrt(ssq / (double)total_c);
        info->output_peak = peak;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Micro-Macro Granular Continuum Diagnostics (Compensated Double)
// ---------------------------------------------------------------------------

typedef struct dem_diag_partial {
    double virial[9]; // sum (0.5 l_ij x (-F_ij) + m_i v'_i x v'_i)
    double fabric[9]; // sum (0.5 n_ij x n_ij)
    double vol_sum;
    double ke_sum;
    double kin_tr; // sum m_i |v'_i|^2
    uint64_t contact_doubled;
} dem_diag_partial;

typedef struct diag_mean_ctx {
    const float *vel_mass;
    uint32_t i0;
    uint32_t i1;
    uint32_t parts;
    double p_mass[BM_SME_MAX_THREADS];
    double p_mv[BM_SME_MAX_THREADS][3];
    _Atomic uint32_t *status;
} diag_mean_ctx;

static void diag_mean_worker(void *vctx, uint32_t part)
{
    diag_mean_ctx *ctx = (diag_mean_ctx *)vctx;
    uint32_t span = ctx->i1 - ctx->i0;
    uint32_t a = ctx->i0 + (uint32_t)(((uint64_t)span * part) / ctx->parts);
    uint32_t b =
        ctx->i0 + (uint32_t)(((uint64_t)span * (part + 1u)) / ctx->parts);
    double ms = 0.0, mvx = 0.0, mvy = 0.0, mvz = 0.0;
    uint32_t lf = 0u;
    for (uint32_t i = a; i < b; i++) {
        const float *v = &ctx->vel_mass[(size_t)i * 4u];
        if (!isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2]) ||
            !isfinite(v[3])) {
            lf |= DEM_ST_NONFINITE;
            continue;
        }
        if (v[3] <= 0.0f) {
            lf |= DEM_ST_RANGE;
            continue;
        }
        double m = (double)v[3];
        ms += m;
        mvx += m * (double)v[0];
        mvy += m * (double)v[1];
        mvz += m * (double)v[2];
    }
    ctx->p_mass[part] = ms;
    ctx->p_mv[part][0] = mvx;
    ctx->p_mv[part][1] = mvy;
    ctx->p_mv[part][2] = mvz;
    if (lf != 0u) {
        atomic_fetch_or_explicit(ctx->status, lf, memory_order_relaxed);
    }
}

DEM_HIDDEN bm_status bm_dem_cpu_diag_mean_range(const float *vel_mass,
                                                uint32_t i0, uint32_t i1,
                                                uint32_t threads,
                                                double *mass_out,
                                                double mv_out[3])
{
    if (i1 <= i0) {
        *mass_out = 0.0;
        mv_out[0] = mv_out[1] = mv_out[2] = 0.0;
        return BM_OK;
    }
    uint32_t parts = resolve_threads(threads, i1 - i0, 4096u);
    _Atomic uint32_t st_flags = 0u;
    diag_mean_ctx mctx;
    memset(&mctx, 0, sizeof mctx);
    mctx.vel_mass = vel_mass;
    mctx.i0 = i0;
    mctx.i1 = i1;
    mctx.parts = parts;
    mctx.status = &st_flags;
    if (parts == 1u) diag_mean_worker(&mctx, 0u);
    else bm_sme_pool_run(diag_mean_worker, &mctx, parts);
    uint32_t f = atomic_load_explicit(&st_flags, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);
    double ms = 0.0, mvx = 0.0, mvy = 0.0, mvz = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        ms += mctx.p_mass[t];
        mvx += mctx.p_mv[t][0];
        mvy += mctx.p_mv[t][1];
        mvz += mctx.p_mv[t][2];
    }
    *mass_out = ms;
    mv_out[0] = mvx;
    mv_out[1] = mvy;
    mv_out[2] = mvz;
    return BM_OK;
}

typedef struct diag_accum_ctx {
    const float *pos_rad;
    const float *vel_mass;
    const float *omega;
    const uint32_t *mat_ids;
    const uint32_t *cell_offsets;
    const uint32_t *cell_particles;
    const bm_dem_contact_slot *hist_in;
    float *p_stress_out;
    uint32_t *p_coord_out;
    const bm_dem_diagnostics_params *p;
    const dem_pair_mat *pm_tab;
    double mean_vel[3];
    uint32_t i0;
    uint32_t i1;
    uint32_t parts;
    dem_diag_partial partials[BM_SME_MAX_THREADS];
    _Atomic uint32_t *status;
} diag_accum_ctx;

static void diag_accum_worker(void *vctx, uint32_t part)
{
    diag_accum_ctx *ctx = (diag_accum_ctx *)vctx;
    uint32_t span = ctx->i1 - ctx->i0;
    uint32_t a = ctx->i0 + (uint32_t)(((uint64_t)span * part) / ctx->parts);
    uint32_t b =
        ctx->i0 + (uint32_t)(((uint64_t)span * (part + 1u)) / ctx->parts);
    const bm_dem_diagnostics_params *p = ctx->p;
    const bm_dem_grid_desc *g = &p->grid;
    const float lx = (float)g->nx * g->cell_size;
    const float ly = (float)g->ny * g->cell_size;
    const float lz = (float)g->nz * g->cell_size;
    const uint32_t px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const uint32_t py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const uint32_t pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const double mvx = ctx->mean_vel[0];
    const double mvy = ctx->mean_vel[1];
    const double mvz = ctx->mean_vel[2];

    dem_diag_partial acc;
    memset(&acc, 0, sizeof acc);
    uint32_t lf = 0u;

    for (uint32_t i = a; i < b; i++) {
        const float *pi = &ctx->pos_rad[(size_t)i * 4u];
        const float *vi = &ctx->vel_mass[(size_t)i * 4u];
        const float *wi = &ctx->omega[(size_t)i * 4u];
        const bm_dem_contact_slot *h_in =
            (ctx->hist_in != NULL && p->hist_slots > 0u)
                ? &ctx->hist_in[(size_t)i * p->hist_slots]
                : NULL;
        uint32_t cx = 0u, cy = 0u, cz = 0u;
        uint32_t pf = dem_validate_pos_rad(pi, g, p->skin, &cx, &cy, &cz);
        pf |= dem_validate_particle_kinematics(vi, wi, ctx->mat_ids, i,
                                               p->n_materials, h_in,
                                               p->hist_slots);
        lf |= pf;
        if (pf != 0u) continue;

        double ri = (double)pi[3];
        double mi = (double)vi[3];
        double dvx = (double)vi[0] - mvx;
        double dvy = (double)vi[1] - mvy;
        double dvz = (double)vi[2] - mvz;
        double ps[9];
        ps[0] = mi * dvx * dvx;
        ps[1] = mi * dvx * dvy;
        ps[2] = mi * dvx * dvz;
        ps[3] = mi * dvy * dvx;
        ps[4] = mi * dvy * dvy;
        ps[5] = mi * dvy * dvz;
        ps[6] = mi * dvz * dvx;
        ps[7] = mi * dvz * dvy;
        ps[8] = mi * dvz * dvz;

        acc.vol_sum += (4.0 / 3.0) * DEM_PI * ri * ri * ri;
        double v2 = (double)vi[0] * vi[0] + (double)vi[1] * vi[1] +
                    (double)vi[2] * vi[2];
        double w2 = (double)wi[0] * wi[0] + (double)wi[1] * wi[1] +
                    (double)wi[2] * wi[2];
        acc.ke_sum += 0.5 * mi * (v2 + 0.4 * ri * ri * w2);
        acc.kin_tr += mi * (dvx * dvx + dvy * dvy + dvz * dvz);

        uint32_t mi_id = ctx->mat_ids != NULL ? ctx->mat_ids[i] : 0u;
        uint32_t yn[3], zn[3], nyc = 0u, nzc = 0u;
        uint32_t xr0[2], xr1[2], nxr = 0u;
        dem_axis_neighbors(cy, g->ny, py, yn, &nyc);
        dem_axis_neighbors(cz, g->nz, pz, zn, &nzc);
        dem_x_ranges(cx, g->nx, px, xr0, xr1, &nxr);

        uint32_t coord_i = 0u;
        for (uint32_t iz = 0u; iz < nzc; iz++) {
            uint32_t zbase = zn[iz] * g->ny;
            for (uint32_t iy = 0u; iy < nyc; iy++) {
                uint32_t rbase = (zbase + yn[iy]) * g->nx;
                for (uint32_t ir = 0u; ir < nxr; ir++) {
                    uint32_t s = ctx->cell_offsets[rbase + xr0[ir]];
                    uint32_t e = ctx->cell_offsets[rbase + xr1[ir]];
                    for (uint32_t k = s; k < e; k++) {
                        uint32_t j = ctx->cell_particles[k];
                        if (j == i) continue;
                        const float *pj = &ctx->pos_rad[(size_t)j * 4u];
                        float dx, dy, dz;
                        dem_disp_periodic(pi, pj, g, lx, ly, lz, &dx, &dy, &dz);
                        float rj = pj[3];
                        float cut = pi[3] + rj;
                        float d = 0.0f;
                        if (!dem_dist_within(dx, dy, dz, cut, &d)) continue;
                        float dn = cut - d;
                        if (dn <= 0.0f) continue;

                        const float *vj = &ctx->vel_mass[(size_t)j * 4u];
                        const float *wj = &ctx->omega[(size_t)j * 4u];
                        if (!isfinite(vj[0]) || !isfinite(vj[1]) ||
                            !isfinite(vj[2]) || !isfinite(vj[3]) ||
                            !isfinite(wj[0]) || !isfinite(wj[1]) ||
                            !isfinite(wj[2]) || !isfinite(rj)) {
                            lf |= DEM_ST_NONFINITE;
                            continue;
                        }
                        uint32_t mj_id =
                            ctx->mat_ids != NULL ? ctx->mat_ids[j] : 0u;
                        if (vj[3] <= 0.0f || rj <= 0.0f ||
                            mj_id >= p->n_materials) {
                            lf |= DEM_ST_RANGE;
                            continue;
                        }
                        float nx_c, ny_c, nz_c;
                        if (d > 0.0f) {
                            nx_c = dx / d;
                            ny_c = dy / d;
                            nz_c = dz / d;
                        } else {
                            nx_c = 0.0f;
                            ny_c = 0.0f;
                            nz_c = (i < j) ? 1.0f : -1.0f;
                        }
                        float r_sum = pi[3] + rj;
                        float r_star = pi[3] * (rj / r_sum);
                        float m_star = vi[3] * (vj[3] / (vi[3] + vj[3]));
                        float ell_i = d * (pi[3] / r_sum);
                        float ell_j = d * (rj / r_sum);
                        const dem_pair_mat *pm =
                            &ctx->pm_tab[mi_id * BM_DEM_MAX_MATERIALS + mj_id];
                        float dt_old[3], dt_new[3], fc[3], tc[3];
                        dem_hist_lookup(h_in, p->hist_slots, j, dt_old);
                        dem_eval_hmt_contact(nx_c, ny_c, nz_c, dn, ell_i, ell_j,
                                             r_star, m_star, vi, wi, vj, wj, pm,
                                             p->dt, dt_old, fc, tc, dt_new);
                        // Force exerted BY i ON j is -fc; branch vector i->j is (dx, dy, dz)
                        double lvec[3] = {(double)dx, (double)dy, (double)dz};
                        double fji[3] = {-(double)fc[0], -(double)fc[1],
                                         -(double)fc[2]};
                        double nvec[3] = {(double)nx_c, (double)ny_c,
                                          (double)nz_c};
                        for (int r = 0; r < 3; r++) {
                            for (int c = 0; c < 3; c++) {
                                ps[r * 3 + c] += 0.5 * lvec[r] * fji[c];
                                acc.fabric[r * 3 + c] +=
                                    0.5 * nvec[r] * nvec[c];
                            }
                        }
                        coord_i++;
                    }
                }
            }
        }
        acc.contact_doubled += (uint64_t)coord_i;
        for (int q = 0; q < 9; q++) {
            if (!isfinite(ps[q])) lf |= DEM_ST_NONFINITE;
            acc.virial[q] += ps[q];
        }
        if (ctx->p_stress_out != NULL) {
            float *so = &ctx->p_stress_out[(size_t)i * 9u];
            for (int q = 0; q < 9; q++) {
                float sv = (float)ps[q];
                if (!isfinite(sv)) lf |= DEM_ST_NONFINITE;
                so[q] = sv;
            }
        }
        if (ctx->p_coord_out != NULL) ctx->p_coord_out[i] = coord_i;
    }
    ctx->partials[part] = acc;
    if (lf != 0u) {
        atomic_fetch_or_explicit(ctx->status, lf, memory_order_relaxed);
    }
}

DEM_HIDDEN bm_status bm_dem_cpu_diag_accum_range(
    const float *pos_rad, const float *vel_mass, const float *omega,
    const uint32_t *mat_ids, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const bm_dem_contact_slot *hist_in,
    float *particle_stress_out, uint32_t *particle_coord_out,
    const bm_dem_diagnostics_params *params, const dem_pair_mat *pm_tab,
    const double mean_vel[3], uint32_t i0, uint32_t i1, uint32_t threads,
    int validate_grid, dem_diag_partial *out_partial)
{
    memset(out_partial, 0, sizeof *out_partial);
    uint32_t n_cells = params->grid.nx * params->grid.ny * params->grid.nz;
    uint32_t gf = 0u;
    if (validate_grid) {
        gf = dem_validate_cell_grid(cell_offsets, cell_particles, n_cells,
                                    params->n);
    }
    if (gf != 0u) {
        uint32_t scan_f = gf;
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t cx, cy, cz;
            scan_f |= dem_validate_pos_rad(&pos_rad[(size_t)i * 4u],
                                           &params->grid, params->skin, &cx,
                                           &cy, &cz);
            const bm_dem_contact_slot *hr =
                (hist_in != NULL && params->hist_slots > 0u)
                    ? &hist_in[(size_t)i * params->hist_slots]
                    : NULL;
            scan_f |= dem_validate_particle_kinematics(
                &vel_mass[(size_t)i * 4u], &omega[(size_t)i * 4u], mat_ids, i,
                params->n_materials, hr, params->hist_slots);
            if ((scan_f & DEM_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
        }
        return BM_ERR_RANGE;
    }
    if (i1 <= i0) return BM_OK;
    uint32_t parts = resolve_threads(threads, i1 - i0, 1024u);
    _Atomic uint32_t st_flags = 0u;
    diag_accum_ctx actx;
    memset(&actx, 0, sizeof actx);
    actx.pos_rad = pos_rad;
    actx.vel_mass = vel_mass;
    actx.omega = omega;
    actx.mat_ids = mat_ids;
    actx.cell_offsets = cell_offsets;
    actx.cell_particles = cell_particles;
    actx.hist_in = hist_in;
    actx.p_stress_out = particle_stress_out;
    actx.p_coord_out = particle_coord_out;
    actx.p = params;
    actx.pm_tab = pm_tab;
    actx.mean_vel[0] = mean_vel[0];
    actx.mean_vel[1] = mean_vel[1];
    actx.mean_vel[2] = mean_vel[2];
    actx.i0 = i0;
    actx.i1 = i1;
    actx.parts = parts;
    actx.status = &st_flags;
    if (parts == 1u) diag_accum_worker(&actx, 0u);
    else bm_sme_pool_run(diag_accum_worker, &actx, parts);

    uint32_t f = atomic_load_explicit(&st_flags, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);
    for (uint32_t t = 0u; t < parts; t++) {
        for (int q = 0; q < 9; q++) {
            out_partial->virial[q] += actx.partials[t].virial[q];
            out_partial->fabric[q] += actx.partials[t].fabric[q];
        }
        out_partial->vol_sum += actx.partials[t].vol_sum;
        out_partial->ke_sum += actx.partials[t].ke_sum;
        out_partial->kin_tr += actx.partials[t].kin_tr;
        out_partial->contact_doubled += actx.partials[t].contact_doubled;
    }
    return BM_OK;
}

DEM_HIDDEN void bm_dem_finalize_diag(const dem_diag_partial *acc,
                                     double total_mass,
                                     const double mean_vel[3], uint32_t n,
                                     double vol, bm_dem_diagnostics_out *out)
{
    memset(out, 0, sizeof *out);
    uint64_t nc = acc->contact_doubled / 2ull;
    out->contact_count = nc;
    out->total_mass = total_mass;
    out->mean_vel[0] = mean_vel[0];
    out->mean_vel[1] = mean_vel[1];
    out->mean_vel[2] = mean_vel[2];
    for (int q = 0; q < 9; q++) {
        out->stress[q] = acc->virial[q] / vol;
        out->fabric[q] = nc > 0ull ? (acc->fabric[q] / (double)nc) : 0.0;
    }
    out->pressure = (out->stress[0] + out->stress[4] + out->stress[8]) / 3.0;
    out->coordination_number = (2.0 * (double)nc) / (double)n;
    out->packing_fraction = acc->vol_sum / vol;
    out->granular_temp =
        total_mass > 0.0 ? (acc->kin_tr / (3.0 * total_mass)) : 0.0;
    out->kinetic_energy = acc->ke_sum;
}

bm_status bm_cpu_dem_diagnostics_f32(
    const float *pos_rad, const float *vel_mass, const float *omega,
    const uint32_t *mat_ids, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const bm_dem_contact_slot *hist_in,
    float *particle_stress_out, uint32_t *particle_coord_out,
    bm_dem_diagnostics_out *diag_out, const bm_dem_diagnostics_params *params,
    bm_dem_info *info)
{
    if (pos_rad == NULL || vel_mass == NULL || omega == NULL ||
        cell_offsets == NULL || cell_particles == NULL || diag_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_dem_diagnostics_params_check(params);
    if (st != BM_OK) return st;

    const uint32_t n = params->n;
    const uint32_t n_cells =
        params->grid.nx * params->grid.ny * params->grid.nz;
    const size_t f4_b = (size_t)n * 4u * sizeof(float);
    const size_t co_b = (size_t)(n_cells + 1u) * sizeof(uint32_t);
    const size_t cp_b = (size_t)n * sizeof(uint32_t);
    const size_t mi_b = mat_ids != NULL ? (size_t)n * sizeof(uint32_t) : 0u;
    const size_t hb =
        (hist_in != NULL && params->hist_slots > 0u)
            ? (size_t)n * params->hist_slots * sizeof(bm_dem_contact_slot)
            : 0u;
    const size_t ps_b =
        particle_stress_out != NULL ? (size_t)n * 9u * sizeof(float) : 0u;
    const size_t pc_b =
        particle_coord_out != NULL ? (size_t)n * sizeof(uint32_t) : 0u;

    const void *outs[3] = {particle_stress_out, particle_coord_out, diag_out};
    size_t out_len[3] = {ps_b, pc_b, sizeof(*diag_out)};
    const void *ins[7] = {pos_rad,      vel_mass,       omega, mat_ids,
                          cell_offsets, cell_particles, hist_in};
    size_t in_len[7] = {f4_b, f4_b, f4_b, mi_b, co_b, cp_b, hb};
    for (int i = 0; i < 3; i++) {
        if (outs[i] == NULL || out_len[i] == 0u) continue;
        for (int j = i + 1; j < 3; j++) {
            if (ptr_ranges_overlap(outs[i], out_len[i], outs[j], out_len[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int j = 0; j < 7; j++) {
            if (ptr_ranges_overlap(outs[i], out_len[i], ins[j], in_len[j])) {
                return BM_ERR_ARG;
            }
        }
    }

    dem_pair_mat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    st = bm_dem_build_pair_table(params->materials, params->n_materials,
                                 pm_tab);
    if (st != BM_OK) return st;

    double total_mass = 0.0, mv[3] = {0.0, 0.0, 0.0};
    bm_status ms = bm_dem_cpu_diag_mean_range(vel_mass, 0u, n, params->threads,
                                              &total_mass, mv);
    if (ms != BM_OK) {
        // If mean pass saw RANGE, ensure NONFINITE in pos/omega/hist still wins!
        if (ms == BM_ERR_RANGE) {
            for (uint32_t i = 0u; i < n; i++) {
                uint32_t cx, cy, cz;
                uint32_t pf = dem_validate_pos_rad(&pos_rad[(size_t)i * 4u],
                                                   &params->grid, params->skin,
                                                   &cx, &cy, &cz);
                const bm_dem_contact_slot *hr =
                    (hist_in != NULL && params->hist_slots > 0u)
                        ? &hist_in[(size_t)i * params->hist_slots]
                        : NULL;
                pf |= dem_validate_particle_kinematics(
                    &vel_mass[(size_t)i * 4u], &omega[(size_t)i * 4u], mat_ids,
                    i, params->n_materials, hr, params->hist_slots);
                if ((pf & DEM_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
            }
        }
        return ms;
    }
    double mean_vel[3] = {0.0, 0.0, 0.0};
    if (total_mass > 0.0) {
        mean_vel[0] = mv[0] / total_mass;
        mean_vel[1] = mv[1] / total_mass;
        mean_vel[2] = mv[2] / total_mass;
    }

    dem_diag_partial acc;
    st = bm_dem_cpu_diag_accum_range(
        pos_rad, vel_mass, omega, mat_ids, cell_offsets, cell_particles,
        hist_in, particle_stress_out, particle_coord_out, params, pm_tab,
        mean_vel, 0u, n, params->threads, 1, &acc);
    if (st != BM_OK) return st;

    double vol =
        params->volume > 0.0f
            ? (double)params->volume
            : ((double)params->grid.nx * (double)params->grid.ny *
               (double)params->grid.nz * (double)params->grid.cell_size *
               (double)params->grid.cell_size * (double)params->grid.cell_size);
    if (!isfinite(vol) || vol <= 0.0) return BM_ERR_NONFINITE;
    bm_dem_finalize_diag(&acc, total_mass, mean_vel, n, vol, diag_out);

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = n;
        info->contact_count = (uint32_t)diag_out->contact_count;
        info->output_rms = fabs(diag_out->pressure);
        info->output_peak = diag_out->kinetic_energy;
    }
    return BM_OK;
}
