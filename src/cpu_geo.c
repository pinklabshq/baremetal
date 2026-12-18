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

#include <baremetal/geo.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define GEO_PI 3.14159265358979323846264338327950288
#define GEO_ERR_NF 1u
#define GEO_ERR_RANGE 2u
#define GEO_EIK_INF 1.0e30f
#define GEO_MAX_SCRATCH_BYTES ((size_t)2u << 30)

// 8th-order central second-derivative weights (exact Taylor coefficients).
#define GEO_FD8_C0 (-205.0f / 72.0f)
#define GEO_FD8_C1 (8.0f / 5.0f)
#define GEO_FD8_C2 (-1.0f / 5.0f)
#define GEO_FD8_C3 (8.0f / 315.0f)
#define GEO_FD8_C4 (-1.0f / 560.0f)

// 4th-order Levander staggered first-derivative weights.
#define GEO_STAG4_D1 (9.0f / 8.0f)
#define GEO_STAG4_D2 (-1.0f / 24.0f)

// ---------------------------------------------------------------------------
// Internal shared layout & helper structs (linked by src/gpu_geo.m)
// ---------------------------------------------------------------------------

typedef struct bm_geo_cpml_layout {
    size_t x_off;
    size_t y_off;
    size_t z_off;
    size_t x_plane;
    size_t y_plane;
    size_t z_plane;
    uint32_t planes_per_face;
    size_t shot_floats;
    size_t total_bytes;
} bm_geo_cpml_layout;

typedef struct bm_geo_cpml_1d {
    uint32_t pml_x;
    uint32_t pml_y;
    uint32_t pml_z;
    // Packed as [4 * 2 * pml] per axis: b_h, c_h, b_e, c_e (each 2 * pml).
    float *cx;
    float *cy;
    float *cz;
    float *storage;
    size_t total_floats;
} bm_geo_cpml_1d;

typedef struct bm_geo_rtm_bnd_layout {
    uint32_t px, py, pz;
    uint32_t nx_i, ny_i, nz_i;
    uint32_t hx, hy, hz;
    size_t x_off, y_off, z_off;
    size_t x_face, y_face, z_face;
    size_t step_floats;
    size_t total_bytes;
} bm_geo_rtm_bnd_layout;

// ---------------------------------------------------------------------------
// Threading, overflow, overlap, and error-priority helpers
// ---------------------------------------------------------------------------

static pthread_once_t g_geo_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_geo_pcores = 1u;

static void detect_geo_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_GEO_MAX_THREADS) cores = BM_GEO_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_geo_pcores = cores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t items,
                                uint64_t min_per_thread)
{
    pthread_once(&g_geo_pcores_once, detect_geo_pcores);
    uint32_t n = requested == 0u ? g_geo_pcores : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    uint64_t cap = min_per_thread > 0u ? items / min_per_thread : items;
    if (cap < 1u) cap = 1u;
    if ((uint64_t)n > cap) n = (uint32_t)cap;
    return n < 1u ? 1u : n;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int add_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (b > SIZE_MAX - a) return 1;
    *out = a + b;
    return 0;
}

static inline size_t align128_floats(size_t floats)
{
    return (floats + 31u) & ~(size_t)31u;
}

static inline bm_status err_to_status(uint32_t e)
{
    if ((e & GEO_ERR_NF) != 0u) return BM_ERR_NONFINITE;
    if ((e & GEO_ERR_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

typedef struct ptr_range {
    const void *ptr;
    size_t bytes;
} ptr_range;

static inline int ptr_ranges_overlap(ptr_range a, ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.bytes == 0u || b.bytes == 0u) {
        return 0;
    }
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (size_t)(b0 - a0) < a.bytes;
    return (size_t)(a0 - b0) < b.bytes;
}

static int check_ptr_overlaps(const ptr_range *outs, size_t n_outs,
                              const ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].bytes == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline int valid_pos_spacing(float h)
{
    if (!isfinite(h) || h <= 0.0f) return 0;
    float inv = 1.0f / h;
    if (!isfinite(inv)) return 0;
    float inv2 = inv * inv;
    return isfinite(inv2) ? 1 : 0;
}

static inline int valid_grid_dims(uint32_t nx, uint32_t ny, uint32_t nz,
                                  size_t *ncells_out)
{
    if (nx == 0u || ny == 0u || nz == 0u || nx > BM_GEO_MAX_DIM ||
        ny > BM_GEO_MAX_DIM || nz > BM_GEO_MAX_DIM) {
        return 0;
    }
    size_t xy = (size_t)nx * (size_t)ny;
    size_t n = xy * (size_t)nz;
    if (n > (size_t)BM_GEO_MAX_CELLS) return 0;
    if (ncells_out != NULL) *ncells_out = n;
    return 1;
}

static inline int valid_pml_params(uint32_t nx, uint32_t ny, uint32_t nz,
                                   uint32_t px, uint32_t py, uint32_t pz,
                                   float dx, float dy, float dz, float dt,
                                   float vp_ref, float r0, float alpha_max,
                                   float poly_m)
{
    if (px > 0u && ((uint64_t)2u * px + 2u > nx)) return 0;
    if (py > 0u && ((uint64_t)2u * py + 2u > ny)) return 0;
    if (pz > 0u && ((uint64_t)2u * pz + 2u > nz)) return 0;
    if (!isfinite(vp_ref) || !isfinite(r0) || !isfinite(alpha_max) ||
        !isfinite(poly_m)) {
        return 0;
    }
    if (px == 0u && py == 0u && pz == 0u) return 1;
    if (vp_ref <= 0.0f) return 0;
    if (r0 != 0.0f && (r0 <= 0.0f || r0 >= 1.0f)) return 0;
    if (alpha_max < 0.0f) return 0;
    if (poly_m != 0.0f && (poly_m < 1.0f || poly_m > 6.0f)) return 0;
    double eff_r0 = r0 == 0.0f ? 1.0e-6 : (double)r0;
    double eff_m = poly_m == 0.0f ? 2.0 : (double)poly_m;
    double ln_r0 = -log(eff_r0);
    if (!isfinite(ln_r0)) return 0;
    const uint32_t ps[3] = {px, py, pz};
    const float ds[3] = {dx, dy, dz};
    for (int a = 0; a < 3; a++) {
        if (ps[a] == 0u) continue;
        double dmax = (eff_m + 1.0) * (double)vp_ref * ln_r0 /
                      (2.0 * (double)ps[a] * (double)ds[a]);
        if (!isfinite(dmax) || !isfinite((float)dmax)) return 0;
        double arg = (dmax + (double)alpha_max) * (double)dt;
        if (!isfinite(arg)) return 0;
    }
    return 1;
}

// Overflow-proof scaled max-abs and L2 norm of float32 arrays.
static uint32_t scan_f32_stats(const float *arr, size_t n, double *max_abs_out,
                               double *l2_out)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        float v = arr[i];
        if (!isfinite(v)) return GEO_ERR_NF;
        double av = fabs((double)v);
        if (av > mx) mx = av;
    }
    double l2 = 0.0;
    if (mx > 0.0) {
        double inv = 1.0 / mx;
        double sum = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double s = (double)arr[i] * inv;
            sum += s * s;
        }
        l2 = mx * sqrt(sum);
    }
    if (max_abs_out != NULL) *max_abs_out = mx;
    if (l2_out != NULL) *l2_out = l2;
    return 0u;
}

// ---------------------------------------------------------------------------
// Public Validators, Sizing, and Physics Helpers
// ---------------------------------------------------------------------------

bm_status bm_geo_params_check(const bm_geo_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->flags != 0u) return BM_ERR_ARG;
    if (params->threads > BM_GEO_MAX_THREADS) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_geo_acoustic_desc_check(const bm_geo_acoustic_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    size_t ncells = 0u;
    if (!valid_grid_dims(desc->nx, desc->ny, desc->nz, &ncells)) {
        return BM_ERR_RANGE;
    }
    if (desc->n_steps == 0u || desc->n_steps > BM_GEO_MAX_STEPS ||
        desc->n_shots == 0u || desc->n_shots > BM_GEO_MAX_SHOTS ||
        desc->n_rec > BM_GEO_MAX_REC) {
        return BM_ERR_RANGE;
    }
    if (!valid_pos_spacing(desc->dx) || !valid_pos_spacing(desc->dy) ||
        !valid_pos_spacing(desc->dz)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->dt) || desc->dt <= 0.0f ||
        !isfinite(1.0f / desc->dt) || !isfinite(desc->dt * desc->dt)) {
        return BM_ERR_RANGE;
    }
    float vol = desc->dx * desc->dy * desc->dz;
    if (!isfinite(vol) || vol <= 0.0f ||
        !isfinite((desc->dt * desc->dt) / vol)) {
        return BM_ERR_RANGE;
    }
    if (!valid_pml_params(desc->nx, desc->ny, desc->nz, desc->pml_x,
                          desc->pml_y, desc->pml_z, desc->dx, desc->dy,
                          desc->dz, desc->dt, desc->vp_ref, desc->pml_r0,
                          desc->pml_alpha_max, desc->pml_poly_m)) {
        return BM_ERR_RANGE;
    }
    size_t tot_cells = 0u, tot_bytes = 0u;
    if (mul_sz_ovf((size_t)desc->n_shots, ncells, &tot_cells) ||
        mul_sz_ovf(tot_cells, sizeof(float), &tot_bytes) ||
        tot_bytes > GEO_MAX_SCRATCH_BYTES) {
        return BM_ERR_RANGE;
    }
    if (desc->n_rec > 0u) {
        size_t tr = 0u, tr_b = 0u;
        if (mul_sz_ovf((size_t)desc->n_shots, (size_t)desc->n_rec, &tr) ||
            mul_sz_ovf(tr, (size_t)desc->n_steps, &tr) ||
            mul_sz_ovf(tr, sizeof(float), &tr_b) ||
            tr_b > GEO_MAX_SCRATCH_BYTES) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_geo_elastic_desc_check(const bm_geo_elastic_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_GEO_ELASTIC_FREE_SURFACE_TOP) != 0u) {
        return BM_ERR_ARG;
    }
    if ((int)desc->src_kind < BM_GEO_SRC_EXPLOSIVE ||
        (int)desc->src_kind > BM_GEO_SRC_FORCE_Z) {
        return BM_ERR_ARG;
    }
    size_t ncells = 0u;
    if (!valid_grid_dims(desc->nx, desc->ny, desc->nz, &ncells)) {
        return BM_ERR_RANGE;
    }
    if (desc->n_steps == 0u || desc->n_steps > BM_GEO_MAX_STEPS ||
        desc->n_rec > BM_GEO_MAX_REC) {
        return BM_ERR_RANGE;
    }
    if (!valid_pos_spacing(desc->dx) || !valid_pos_spacing(desc->dy) ||
        !valid_pos_spacing(desc->dz)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->dt) || desc->dt <= 0.0f ||
        !isfinite(1.0f / desc->dt)) {
        return BM_ERR_RANGE;
    }
    float vol = desc->dx * desc->dy * desc->dz;
    if (!isfinite(vol) || vol <= 0.0f || !isfinite(desc->dt / vol)) {
        return BM_ERR_RANGE;
    }
    if (!valid_pml_params(desc->nx, desc->ny, desc->nz, desc->pml_x,
                          desc->pml_y, desc->pml_z, desc->dx, desc->dy,
                          desc->dz, desc->dt, desc->vp_ref, desc->pml_r0,
                          desc->pml_alpha_max, desc->pml_poly_m)) {
        return BM_ERR_RANGE;
    }
    size_t stress_bytes = 0u;
    if (mul_sz_ovf(ncells, 6u * sizeof(float), &stress_bytes) ||
        stress_bytes > GEO_MAX_SCRATCH_BYTES) {
        return BM_ERR_RANGE;
    }
    if (desc->n_rec > 0u) {
        size_t tr = 0u, tr_b = 0u;
        if (mul_sz_ovf((size_t)desc->n_rec, (size_t)desc->n_steps, &tr) ||
            mul_sz_ovf(tr, 3u * sizeof(float), &tr_b) ||
            tr_b > GEO_MAX_SCRATCH_BYTES) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_geo_rtm_desc_check(const bm_geo_rtm_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    const uint32_t ok_flags = BM_GEO_RTM_UNNORMALIZED | BM_GEO_RTM_FWI_GRAD;
    if ((desc->flags & ~ok_flags) != 0u) return BM_ERR_ARG;
    size_t ncells = 0u;
    if (!valid_grid_dims(desc->nx, desc->ny, desc->nz, &ncells)) {
        return BM_ERR_RANGE;
    }
    if (desc->n_steps == 0u || desc->n_steps > BM_GEO_MAX_STEPS ||
        desc->n_rec == 0u || desc->n_rec > BM_GEO_MAX_REC) {
        return BM_ERR_RANGE;
    }
    if (desc->src_x >= desc->nx || desc->src_y >= desc->ny ||
        desc->src_z >= desc->nz) {
        return BM_ERR_RANGE;
    }
    if (!valid_pos_spacing(desc->dx) || !valid_pos_spacing(desc->dy) ||
        !valid_pos_spacing(desc->dz)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->dt) || desc->dt <= 0.0f ||
        !isfinite(1.0f / desc->dt) || !isfinite(desc->dt * desc->dt) ||
        !isfinite(1.0f / (desc->dt * desc->dt))) {
        return BM_ERR_RANGE;
    }
    float vol = desc->dx * desc->dy * desc->dz;
    if (!isfinite(vol) || vol <= 0.0f ||
        !isfinite((desc->dt * desc->dt) / vol)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->illum_eps) || desc->illum_eps < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!valid_pml_params(desc->nx, desc->ny, desc->nz, desc->pml_x,
                          desc->pml_y, desc->pml_z, desc->dx, desc->dy,
                          desc->dz, desc->dt, desc->vp_ref, desc->pml_r0,
                          desc->pml_alpha_max, desc->pml_poly_m)) {
        return BM_ERR_RANGE;
    }
    size_t tr = 0u, tr_b = 0u;
    if (mul_sz_ovf((size_t)desc->n_rec, (size_t)desc->n_steps, &tr) ||
        mul_sz_ovf(tr, sizeof(float), &tr_b) || tr_b > GEO_MAX_SCRATCH_BYTES) {
        return BM_ERR_RANGE;
    }
    size_t bnd_b = bm_geo_rtm_boundary_bytes(desc);
    if (bnd_b > GEO_MAX_SCRATCH_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_geo_eikonal_desc_check(const bm_geo_eikonal_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_GEO_EIKONAL_INIT_NEIGHBORHOOD) != 0u) {
        return BM_ERR_ARG;
    }
    size_t ncells = 0u;
    if (!valid_grid_dims(desc->nx, desc->ny, desc->nz, &ncells)) {
        return BM_ERR_RANGE;
    }
    if (desc->n_src == 0u || desc->n_src > BM_GEO_MAX_REC ||
        desc->max_iters > BM_GEO_MAX_EIKONAL_ITERS) {
        return BM_ERR_RANGE;
    }
    if (!valid_pos_spacing(desc->dx) || !valid_pos_spacing(desc->dy) ||
        !valid_pos_spacing(desc->dz)) {
        return BM_ERR_RANGE;
    }
    float wx = 1.0f / (desc->dx * desc->dx);
    float wy = 1.0f / (desc->dy * desc->dy);
    float wz = 1.0f / (desc->dz * desc->dz);
    if (!isfinite(wx + wy + wz) || !isfinite(wx * wy) || !isfinite(wx * wz) ||
        !isfinite(wy * wz)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->tol) || desc->tol < 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_geo_kirchhoff_desc_check(const bm_geo_kirchhoff_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_GEO_KIRCHHOFF_NO_WEIGHTS) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->tt_mode != BM_GEO_TT_STRAIGHT_RAY &&
        desc->tt_mode != BM_GEO_TT_TABLES) {
        return BM_ERR_ARG;
    }
    if (desc->interp != BM_GEO_INTERP_LINEAR &&
        desc->interp != BM_GEO_INTERP_CUBIC) {
        return BM_ERR_ARG;
    }
    size_t ncells = 0u;
    if (!valid_grid_dims(desc->nx, desc->ny, desc->nz, &ncells)) {
        return BM_ERR_RANGE;
    }
    if (desc->n_traces == 0u || desc->n_traces > BM_GEO_MAX_TRACES ||
        desc->n_samples < 2u || desc->n_samples > BM_GEO_MAX_SAMPLES) {
        return BM_ERR_RANGE;
    }
    if (desc->tt_mode == BM_GEO_TT_TABLES) {
        if (desc->n_tt_tables == 0u ||
            desc->n_tt_tables > BM_GEO_MAX_TT_TABLES) {
            return BM_ERR_RANGE;
        }
        size_t tt_f = 0u, tt_b = 0u;
        if (mul_sz_ovf((size_t)desc->n_tt_tables, ncells, &tt_f) ||
            mul_sz_ovf(tt_f, sizeof(float), &tt_b) ||
            tt_b > GEO_MAX_SCRATCH_BYTES) {
            return BM_ERR_RANGE;
        }
    } else if (desc->n_tt_tables != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->ox) || !isfinite(desc->oy) || !isfinite(desc->oz) ||
        !isfinite(desc->t0) || !isfinite(desc->dt) || desc->dt <= 0.0f ||
        !isfinite(1.0f / desc->dt)) {
        return BM_ERR_RANGE;
    }
    if (!valid_pos_spacing(desc->dx) || !valid_pos_spacing(desc->dy) ||
        !valid_pos_spacing(desc->dz)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->ox + (float)desc->nx * desc->dx) ||
        !isfinite(desc->oy + (float)desc->ny * desc->dy) ||
        !isfinite(desc->oz + (float)desc->nz * desc->dz)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->v_const) || !isfinite(desc->r_min) ||
        desc->r_min < 0.0f || !isfinite(desc->aperture_max) ||
        desc->aperture_max < 0.0f || !isfinite(desc->aperture_taper) ||
        desc->aperture_taper < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (desc->aperture_max > 0.0f && desc->aperture_taper > desc->aperture_max) {
        return BM_ERR_RANGE;
    }
    if (desc->tt_mode == BM_GEO_TT_STRAIGHT_RAY && desc->v_const < 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t tr_f = 0u, tr_b = 0u;
    if (mul_sz_ovf((size_t)desc->n_traces, (size_t)desc->n_samples, &tr_f) ||
        mul_sz_ovf(tr_f, sizeof(float), &tr_b) || tr_b > GEO_MAX_SCRATCH_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) int
bm_geo_cpml_compute_layout(uint32_t nx, uint32_t ny, uint32_t nz,
                           uint32_t pml_x, uint32_t pml_y, uint32_t pml_z,
                           uint32_t planes_per_face, uint32_t n_shots,
                           bm_geo_cpml_layout *L)
{
    memset(L, 0, sizeof *L);
    if (pml_x == 0u && pml_y == 0u && pml_z == 0u) return 1;
    L->planes_per_face = planes_per_face;
    size_t xp = (size_t)2u * pml_x * (size_t)ny * (size_t)nz;
    size_t yp = (size_t)nx * (size_t)(2u * pml_y) * (size_t)nz;
    size_t zp = (size_t)nx * (size_t)ny * (size_t)(2u * pml_z);
    L->x_plane = xp;
    L->y_plane = yp;
    L->z_plane = zp;
    size_t cur = 0u;
    L->x_off = cur;
    if (xp > 0u) {
        size_t bx = 0u;
        if (mul_sz_ovf(xp, (size_t)planes_per_face, &bx)) return 0;
        if (add_sz_ovf(cur, align128_floats(bx), &cur)) return 0;
    }
    L->y_off = cur;
    if (yp > 0u) {
        size_t by = 0u;
        if (mul_sz_ovf(yp, (size_t)planes_per_face, &by)) return 0;
        if (add_sz_ovf(cur, align128_floats(by), &cur)) return 0;
    }
    L->z_off = cur;
    if (zp > 0u) {
        size_t bz = 0u;
        if (mul_sz_ovf(zp, (size_t)planes_per_face, &bz)) return 0;
        if (add_sz_ovf(cur, align128_floats(bz), &cur)) return 0;
    }
    L->shot_floats = align128_floats(cur);
    size_t tot_f = 0u;
    if (mul_sz_ovf(L->shot_floats, (size_t)n_shots, &tot_f) ||
        mul_sz_ovf(tot_f, sizeof(float), &L->total_bytes)) {
        return 0;
    }
    return 1;
}

size_t bm_geo_acoustic_cpml_bytes(const bm_geo_acoustic_desc *desc)
{
    if (bm_geo_acoustic_desc_check(desc) != BM_OK) return 0u;
    bm_geo_cpml_layout L;
    if (!bm_geo_cpml_compute_layout(desc->nx, desc->ny, desc->nz, desc->pml_x,
                                    desc->pml_y, desc->pml_z, 2u, desc->n_shots,
                                    &L)) {
        return 0u;
    }
    return L.total_bytes;
}

size_t bm_geo_elastic_cpml_bytes(const bm_geo_elastic_desc *desc)
{
    if (bm_geo_elastic_desc_check(desc) != BM_OK) return 0u;
    bm_geo_cpml_layout L;
    if (!bm_geo_cpml_compute_layout(desc->nx, desc->ny, desc->nz, desc->pml_x,
                                    desc->pml_y, desc->pml_z, 6u, 1u, &L)) {
        return 0u;
    }
    return L.total_bytes;
}

__attribute__((visibility("hidden"))) int
bm_geo_rtm_compute_bnd_layout(const bm_geo_rtm_desc *desc,
                              bm_geo_rtm_bnd_layout *B)
{
    memset(B, 0, sizeof *B);
    if (desc->pml_x == 0u && desc->pml_y == 0u && desc->pml_z == 0u) return 1;
    B->px = desc->pml_x;
    B->py = desc->pml_y;
    B->pz = desc->pml_z;
    B->nx_i = desc->nx - 2u * B->px;
    B->ny_i = desc->ny - 2u * B->py;
    B->nz_i = desc->nz - 2u * B->pz;
    B->hx = B->px < 4u ? B->px : 4u;
    B->hy = B->py < 4u ? B->py : 4u;
    B->hz = B->pz < 4u ? B->pz : 4u;
    B->x_face = (size_t)2u * B->hx * (size_t)B->ny_i * (size_t)B->nz_i;
    B->y_face = (size_t)2u * B->hy * (size_t)B->nx_i * (size_t)B->nz_i;
    B->z_face = (size_t)2u * B->hz * (size_t)B->nx_i * (size_t)B->ny_i;
    B->x_off = 0u;
    B->y_off = B->x_face;
    B->z_off = B->x_face + B->y_face;
    B->step_floats = B->x_face + B->y_face + B->z_face;
    size_t tot_f = 0u;
    if (mul_sz_ovf(B->step_floats, (size_t)desc->n_steps, &tot_f) ||
        mul_sz_ovf(tot_f, sizeof(float), &B->total_bytes)) {
        return 0;
    }
    return 1;
}

size_t bm_geo_rtm_boundary_bytes(const bm_geo_rtm_desc *desc)
{
    if (desc == NULL) return 0u;
    if (desc->pml_x == 0u && desc->pml_y == 0u && desc->pml_z == 0u) return 0u;
    if (desc->nx == 0u || desc->ny == 0u || desc->nz == 0u ||
        desc->n_steps == 0u || (uint64_t)2u * desc->pml_x + 2u > desc->nx ||
        (uint64_t)2u * desc->pml_y + 2u > desc->ny ||
        (uint64_t)2u * desc->pml_z + 2u > desc->nz) {
        return 0u;
    }
    bm_geo_rtm_bnd_layout B;
    if (!bm_geo_rtm_compute_bnd_layout(desc, &B)) return 0u;
    return B.total_bytes;
}

float bm_geo_acoustic_cfl_dt(float dx, float dy, float dz, float vp_max)
{
    if (!valid_pos_spacing(dx) || !valid_pos_spacing(dy) ||
        !valid_pos_spacing(dz) || !isfinite(vp_max) || vp_max <= 0.0f) {
        return 0.0f;
    }
    double inv2 = 1.0 / ((double)dx * (double)dx) +
                  1.0 / ((double)dy * (double)dy) +
                  1.0 / ((double)dz * (double)dz);
    double cfl = sqrt(315.0 / 512.0) / ((double)vp_max * sqrt(inv2));
    float out = (float)cfl;
    return (isfinite(out) && out > 0.0f) ? out : 0.0f;
}

float bm_geo_elastic_cfl_dt(float dx, float dy, float dz, float vp_max)
{
    if (!valid_pos_spacing(dx) || !valid_pos_spacing(dy) ||
        !valid_pos_spacing(dz) || !isfinite(vp_max) || vp_max <= 0.0f) {
        return 0.0f;
    }
    double inv2 = 1.0 / ((double)dx * (double)dx) +
                  1.0 / ((double)dy * (double)dy) +
                  1.0 / ((double)dz * (double)dz);
    double cfl = (6.0 / 7.0) / ((double)vp_max * sqrt(inv2));
    float out = (float)cfl;
    return (isfinite(out) && out > 0.0f) ? out : 0.0f;
}

float bm_geo_ricker_sample(float t, float f0, float t0)
{
    if (!isfinite(t) || !isfinite(f0) || !isfinite(t0) || f0 <= 0.0f) {
        return 0.0f;
    }
    double u = GEO_PI * (double)f0 * ((double)t - (double)t0);
    double u2 = u * u;
    return (float)((1.0 - 2.0 * u2) * exp(-u2));
}

// ---------------------------------------------------------------------------
// CPML 1D Coefficient Precomputation (shared with src/gpu_geo.m)
// ---------------------------------------------------------------------------

static void fill_cpml_axis(uint32_t pml, float da, float dt, float vp_ref,
                           float r0, float alpha_max, float poly_m,
                           int acoustic_zero_edge, float *out)
{
    if (pml == 0u) return;
    double eff_r0 = r0 == 0.0f ? 1.0e-6 : (double)r0;
    double eff_m = poly_m == 0.0f ? 2.0 : (double)poly_m;
    double dmax = -(eff_m + 1.0) * (double)vp_ref * log(eff_r0) /
                  (2.0 * (double)pml * (double)da);
    const size_t n2 = (size_t)2u * pml;
    float *bh = out;
    float *ch = out + n2;
    float *be = out + 2u * n2;
    float *ce = out + 3u * n2;
    for (uint32_t k = 0u; k < pml; k++) {
        // Low face slot k, high face slot pml + k.
        double xi_e_lo = ((double)pml - 0.5 - (double)k) / (double)pml;
        double xi_e_hi = ((double)k + 0.5) / (double)pml;
        double xi_h_lo = acoustic_zero_edge
                             ? ((double)(pml - 1u - k) / (double)pml)
                             : ((double)pml - 1.0 - (double)k + 0.25) /
                                   (double)pml;
        double xi_h_hi = acoustic_zero_edge
                             ? ((double)k / (double)pml)
                             : ((double)k + 0.25) / (double)pml;
        if (xi_h_lo < 0.0) xi_h_lo = 0.0;
        if (xi_h_lo > 1.0) xi_h_lo = 1.0;
        if (xi_h_hi < 0.0) xi_h_hi = 0.0;
        if (xi_h_hi > 1.0) xi_h_hi = 1.0;
        const double xis[4] = {xi_h_lo, xi_h_hi, xi_e_lo, xi_e_hi};
        float *bs[4] = {&bh[k], &bh[pml + k], &be[k], &be[pml + k]};
        float *cs[4] = {&ch[k], &ch[pml + k], &ce[k], &ce[pml + k]};
        for (int t = 0; t < 4; t++) {
            double xi = xis[t];
            double d = xi > 0.0 ? dmax * pow(xi, eff_m) : 0.0;
            double a = (double)alpha_max * (1.0 - xi);
            double b = exp(-(d + a) * (double)dt);
            double c = (d > 0.0 && (d + a) > 0.0)
                           ? (d / (d + a)) * (b - 1.0)
                           : 0.0;
            *bs[t] = (float)b;
            *cs[t] = (float)c;
        }
    }
}

__attribute__((visibility("hidden"))) int
bm_geo_cpml_build_1d(uint32_t pml_x, uint32_t pml_y, uint32_t pml_z, float dx,
                     float dy, float dz, float dt, float vp_ref, float r0,
                     float alpha_max, float poly_m, int acoustic_zero_edge,
                     bm_geo_cpml_1d *C)
{
    memset(C, 0, sizeof *C);
    C->pml_x = pml_x;
    C->pml_y = pml_y;
    C->pml_z = pml_z;
    size_t fx = (size_t)8u * pml_x;
    size_t fy = (size_t)8u * pml_y;
    size_t fz = (size_t)8u * pml_z;
    size_t tot = fx + fy + fz;
    if (tot == 0u) return 1;
    C->storage = (float *)calloc(tot, sizeof(float));
    if (C->storage == NULL) return 0;
    C->total_floats = tot;
    C->cx = fx > 0u ? C->storage : NULL;
    C->cy = fy > 0u ? C->storage + fx : NULL;
    C->cz = fz > 0u ? C->storage + fx + fy : NULL;
    fill_cpml_axis(pml_x, dx, dt, vp_ref, r0, alpha_max, poly_m,
                   acoustic_zero_edge, C->cx);
    fill_cpml_axis(pml_y, dy, dt, vp_ref, r0, alpha_max, poly_m,
                   acoustic_zero_edge, C->cy);
    fill_cpml_axis(pml_z, dz, dt, vp_ref, r0, alpha_max, poly_m,
                   acoustic_zero_edge, C->cz);
    return 1;
}

__attribute__((visibility("hidden"))) void
bm_geo_cpml_free_1d(bm_geo_cpml_1d *C)
{
    if (C == NULL) return;
    free(C->storage);
    memset(C, 0, sizeof *C);
}

// ---------------------------------------------------------------------------
// Pillar 1: 8th-Order 3D Acoustic Wave FDTD with CFS-CPML (CPU 10-Core NEON)
// ---------------------------------------------------------------------------

static uint32_t validate_vp(const float *vp, size_t ncells, float dt2)
{
    uint32_t err = 0u;
    for (size_t i = 0u; i < ncells; i++) {
        float v = vp[i];
        if (!isfinite(v)) return GEO_ERR_NF;
        if (v <= 0.0f || !isfinite(v * v * dt2)) err |= GEO_ERR_RANGE;
    }
    return err;
}

static uint32_t validate_f32_finite(const float *arr, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(arr[i])) return GEO_ERR_NF;
    }
    return 0u;
}

static uint32_t validate_xyz_u32(const uint32_t *xyz, size_t count, uint32_t nx,
                                 uint32_t ny, uint32_t nz)
{
    uint32_t err = 0u;
    for (size_t i = 0u; i < count; i++) {
        if (xyz[3u * i] >= nx || xyz[3u * i + 1u] >= ny ||
            xyz[3u * i + 2u] >= nz) {
            err |= GEO_ERR_RANGE;
        }
    }
    return err;
}

static void ac_cpml_update_psi_shot(uint32_t nx, uint32_t ny, uint32_t nz,
                                    const bm_geo_cpml_layout *L,
                                    const bm_geo_cpml_1d *C, float inv_dx,
                                    float inv_dy, float inv_dz, const float *u,
                                    float *psi_shot, uint32_t z0, uint32_t z1)
{
    const size_t stride_y = (size_t)nx;
    const size_t stride_z = (size_t)nx * (size_t)ny;
    if (C->pml_x > 0u) {
        const uint32_t px = C->pml_x;
        const size_t w = (size_t)2u * px;
        float *psix = psi_shot + L->x_off;
        const float *bh = C->cx;
        const float *ch = C->cx + w;
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                const float *ur = u + (size_t)z * stride_z + (size_t)y * stride_y;
                float *pr = psix + ((size_t)z * ny + y) * w;
                for (uint32_t k = 0u; k < px; k++) {
                    float du = (ur[k + 1u] - ur[k]) * inv_dx;
                    pr[k] = bh[k] * pr[k] + ch[k] * du;
                }
                const uint32_t hi_base = nx - px;
                for (uint32_t k = 0u; k < px; k++) {
                    uint32_t i = hi_base + k;
                    float du = (ur[i] - ur[i - 1u]) * inv_dx;
                    pr[px + k] = bh[px + k] * pr[px + k] + ch[px + k] * du;
                }
            }
        }
    }
    if (C->pml_y > 0u) {
        const uint32_t py = C->pml_y;
        const size_t h2 = (size_t)2u * py;
        float *psiy = psi_shot + L->y_off;
        const float *bh = C->cy;
        const float *ch = C->cy + h2;
        for (uint32_t z = z0; z < z1; z++) {
            const float *uz = u + (size_t)z * stride_z;
            float *pz = psiy + (size_t)z * h2 * stride_y;
            for (uint32_t k = 0u; k < py; k++) {
                const float *u0 = uz + (size_t)k * stride_y;
                const float *u1 = uz + (size_t)(k + 1u) * stride_y;
                float *pr = pz + (size_t)k * stride_y;
                const float b = bh[k], c = ch[k];
                uint32_t x = 0u;
                float32x4_t vb = vdupq_n_f32(b);
                float32x4_t vc = vdupq_n_f32(c * inv_dy);
                for (; x + 4u <= nx; x += 4u) {
                    float32x4_t du = vsubq_f32(vld1q_f32(u1 + x), vld1q_f32(u0 + x));
                    float32x4_t pv = vld1q_f32(pr + x);
                    vst1q_f32(pr + x, vfmaq_f32(vmulq_f32(vb, pv), vc, du));
                }
                for (; x < nx; x++) {
                    pr[x] = b * pr[x] + c * ((u1[x] - u0[x]) * inv_dy);
                }
            }
            const uint32_t hi_base = ny - py;
            for (uint32_t k = 0u; k < py; k++) {
                uint32_t y = hi_base + k;
                const float *u0 = uz + (size_t)(y - 1u) * stride_y;
                const float *u1 = uz + (size_t)y * stride_y;
                float *pr = pz + (size_t)(py + k) * stride_y;
                const float b = bh[py + k], c = ch[py + k];
                uint32_t x = 0u;
                float32x4_t vb = vdupq_n_f32(b);
                float32x4_t vc = vdupq_n_f32(c * inv_dy);
                for (; x + 4u <= nx; x += 4u) {
                    float32x4_t du = vsubq_f32(vld1q_f32(u1 + x), vld1q_f32(u0 + x));
                    float32x4_t pv = vld1q_f32(pr + x);
                    vst1q_f32(pr + x, vfmaq_f32(vmulq_f32(vb, pv), vc, du));
                }
                for (; x < nx; x++) {
                    pr[x] = b * pr[x] + c * ((u1[x] - u0[x]) * inv_dy);
                }
            }
        }
    }
    if (C->pml_z > 0u) {
        const uint32_t pz = C->pml_z;
        const size_t d2 = (size_t)2u * pz;
        float *psiz = psi_shot + L->z_off;
        const float *bh = C->cz;
        const float *ch = C->cz + d2;
        const uint32_t hi_base = nz - pz;
        for (uint32_t z = z0; z < z1; z++) {
            int is_lo = z < pz;
            int is_hi = z >= hi_base;
            if (!is_lo && !is_hi) continue;
            uint32_t slot = is_lo ? z : (pz + (z - hi_base));
            const float *u0 = u + (size_t)(is_lo ? z : (z - 1u)) * stride_z;
            const float *u1 = u + (size_t)(is_lo ? (z + 1u) : z) * stride_z;
            float *pr = psiz + (size_t)slot * stride_z;
            const float b = bh[slot], c = ch[slot];
            float32x4_t vb = vdupq_n_f32(b);
            float32x4_t vc = vdupq_n_f32(c * inv_dz);
            size_t i = 0u;
            for (; i + 4u <= stride_z; i += 4u) {
                float32x4_t du = vsubq_f32(vld1q_f32(u1 + i), vld1q_f32(u0 + i));
                float32x4_t pv = vld1q_f32(pr + i);
                vst1q_f32(pr + i, vfmaq_f32(vmulq_f32(vb, pv), vc, du));
            }
            for (; i < stride_z; i++) {
                pr[i] = b * pr[i] + c * ((u1[i] - u0[i]) * inv_dz);
            }
        }
    }
}

static inline float fd8_1d_safe(const float *base, ptrdiff_t stride,
                                int32_t idx, int32_t n)
{
    float v0 = base[(ptrdiff_t)idx * stride];
    float xm1 = (idx >= 1) ? base[(ptrdiff_t)(idx - 1) * stride] : 0.0f;
    float xp1 = (idx + 1 < n) ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0f;
    float xm2 = (idx >= 2) ? base[(ptrdiff_t)(idx - 2) * stride] : 0.0f;
    float xp2 = (idx + 2 < n) ? base[(ptrdiff_t)(idx + 2) * stride] : 0.0f;
    float xm3 = (idx >= 3) ? base[(ptrdiff_t)(idx - 3) * stride] : 0.0f;
    float xp3 = (idx + 3 < n) ? base[(ptrdiff_t)(idx + 3) * stride] : 0.0f;
    float xm4 = (idx >= 4) ? base[(ptrdiff_t)(idx - 4) * stride] : 0.0f;
    float xp4 = (idx + 4 < n) ? base[(ptrdiff_t)(idx + 4) * stride] : 0.0f;
    return GEO_FD8_C0 * v0 + GEO_FD8_C1 * (xm1 + xp1) +
           GEO_FD8_C2 * (xm2 + xp2) + GEO_FD8_C3 * (xm3 + xp3) +
           GEO_FD8_C4 * (xm4 + xp4);
}

// Advances one shot across z in [z0, z1), writing u_next into u_prev_io.
static void ac_step_zrange_shot(uint32_t nx, uint32_t ny, uint32_t nz,
                                float inv_dx, float inv_dy, float inv_dz,
                                float dt2, const float *vp, const float *u_curr,
                                float *u_prev_dst, const bm_geo_cpml_layout *L,
                                const bm_geo_cpml_1d *C, float *cpml_shot,
                                uint32_t z0, uint32_t z1)
{
    const float inv_dx2 = inv_dx * inv_dx;
    const float inv_dy2 = inv_dy * inv_dy;
    const float inv_dz2 = inv_dz * inv_dz;
    const size_t sy = (size_t)nx;
    const size_t sz = (size_t)nx * (size_t)ny;
    const uint32_t px = C != NULL ? C->pml_x : 0u;
    const uint32_t py = C != NULL ? C->pml_y : 0u;
    const uint32_t pz = C != NULL ? C->pml_z : 0u;
    const int has_cpml = (cpml_shot != NULL && (px > 0u || py > 0u || pz > 0u));

    const float32x4_t vc0 = vdupq_n_f32(GEO_FD8_C0);
    const float32x4_t vc1 = vdupq_n_f32(GEO_FD8_C1);
    const float32x4_t vc2 = vdupq_n_f32(GEO_FD8_C2);
    const float32x4_t vc3 = vdupq_n_f32(GEO_FD8_C3);
    const float32x4_t vc4 = vdupq_n_f32(GEO_FD8_C4);
    const float32x4_t vix2 = vdupq_n_f32(inv_dx2);
    const float32x4_t viy2 = vdupq_n_f32(inv_dy2);
    const float32x4_t viz2 = vdupq_n_f32(inv_dz2);
    const float32x4_t vdt2 = vdupq_n_f32(dt2);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);

    const uint32_t x_fast0 = (px > 4u) ? px : 4u;
    const uint32_t x_fast1 =
        (nx > 4u + px) ? (nx - ((px > 4u) ? px : 4u)) : x_fast0;

    for (uint32_t z = z0; z < z1; z++) {
        const int z_int = (z >= 4u && z + 4u < nz);
        const int z_pml = (pz > 0u && (z < pz || z >= nz - pz));
        for (uint32_t y = 0u; y < ny; y++) {
            const int y_int = (y >= 4u && y + 4u < ny);
            const int y_pml = (py > 0u && (y < py || y >= ny - py));
            const size_t row = (size_t)z * sz + (size_t)y * sy;
            const float *uc = u_curr + row;
            const float *vpr = vp + row;
            float *up = u_prev_dst + row;

            const int use_fast =
                (z_int && y_int && !z_pml && !y_pml && x_fast0 < x_fast1);
            const uint32_t x_pre = use_fast ? x_fast0 : nx;

            // Prefix / general scalar loop (handles boundary & CPML).
            for (uint32_t x = 0u; x < x_pre; x++) {
                float dxx =
                    fd8_1d_safe(u_curr + (size_t)z * sz + (size_t)y * sy, 1,
                                (int32_t)x, (int32_t)nx) *
                    inv_dx2;
                float dyy =
                    fd8_1d_safe(u_curr + (size_t)z * sz + x, (ptrdiff_t)sy,
                                (int32_t)y, (int32_t)ny) *
                    inv_dy2;
                float dzz =
                    fd8_1d_safe(u_curr + (size_t)y * sy + x, (ptrdiff_t)sz,
                                (int32_t)z, (int32_t)nz) *
                    inv_dz2;
                if (has_cpml) {
                    if (px > 0u && (x < px || x >= nx - px)) {
                        const size_t w = (size_t)2u * px;
                        float *psix =
                            cpml_shot + L->x_off + ((size_t)z * ny + y) * w;
                        float *zetax = cpml_shot + L->x_off + L->x_plane +
                                       ((size_t)z * ny + y) * w;
                        const float *be = C->cx + 2u * w;
                        const float *ce = C->cx + 3u * w;
                        float dpsi = 0.0f;
                        uint32_t slot = 0u;
                        if (x < px) {
                            slot = x;
                            float p_r = psix[x];
                            float p_l = x > 0u ? psix[x - 1u] : 0.0f;
                            dpsi = (p_r - p_l) * inv_dx;
                        } else {
                            uint32_t k = x - (nx - px);
                            slot = px + k;
                            float p_l = psix[slot];
                            float p_r = (k + 1u < px) ? psix[slot + 1u] : 0.0f;
                            dpsi = (p_r - p_l) * inv_dx;
                        }
                        float wx = dxx + dpsi;
                        float zt = be[slot] * zetax[slot] + ce[slot] * wx;
                        zetax[slot] = zt;
                        dxx = wx + zt;
                    }
                    if (y_pml) {
                        const size_t h2 = (size_t)2u * py;
                        float *psiy = cpml_shot + L->y_off + (size_t)z * h2 * sy;
                        float *zetay = cpml_shot + L->y_off + L->y_plane +
                                       (size_t)z * h2 * sy;
                        const float *be = C->cy + 2u * h2;
                        const float *ce = C->cy + 3u * h2;
                        float dpsi = 0.0f;
                        uint32_t slot = 0u;
                        if (y < py) {
                            slot = y;
                            float p_r = psiy[(size_t)y * sy + x];
                            float p_l =
                                y > 0u ? psiy[(size_t)(y - 1u) * sy + x] : 0.0f;
                            dpsi = (p_r - p_l) * inv_dy;
                        } else {
                            uint32_t k = y - (ny - py);
                            slot = py + k;
                            float p_l = psiy[(size_t)slot * sy + x];
                            float p_r = (k + 1u < py)
                                            ? psiy[(size_t)(slot + 1u) * sy + x]
                                            : 0.0f;
                            dpsi = (p_r - p_l) * inv_dy;
                        }
                        float wy = dyy + dpsi;
                        float zt = be[slot] * zetay[(size_t)slot * sy + x] +
                                   ce[slot] * wy;
                        zetay[(size_t)slot * sy + x] = zt;
                        dyy = wy + zt;
                    }
                    if (z_pml) {
                        const size_t d2 = (size_t)2u * pz;
                        float *psiz = cpml_shot + L->z_off;
                        float *zetaz = cpml_shot + L->z_off + L->z_plane;
                        const float *be = C->cz + 2u * d2;
                        const float *ce = C->cz + 3u * d2;
                        const size_t xy = (size_t)y * sy + x;
                        float dpsi = 0.0f;
                        uint32_t slot = 0u;
                        if (z < pz) {
                            slot = z;
                            float p_r = psiz[(size_t)z * sz + xy];
                            float p_l =
                                z > 0u ? psiz[(size_t)(z - 1u) * sz + xy] : 0.0f;
                            dpsi = (p_r - p_l) * inv_dz;
                        } else {
                            uint32_t k = z - (nz - pz);
                            slot = pz + k;
                            float p_l = psiz[(size_t)slot * sz + xy];
                            float p_r = (k + 1u < pz)
                                            ? psiz[(size_t)(slot + 1u) * sz + xy]
                                            : 0.0f;
                            dpsi = (p_r - p_l) * inv_dz;
                        }
                        float wz = dzz + dpsi;
                        float zt = be[slot] * zetaz[(size_t)slot * sz + xy] +
                                   ce[slot] * wz;
                        zetaz[(size_t)slot * sz + xy] = zt;
                        dzz = wz + zt;
                    }
                }
                float v = vpr[x];
                up[x] = 2.0f * uc[x] - up[x] + (dt2 * v * v) * (dxx + dyy + dzz);
            }

            if (!use_fast) continue;

            // Fast interior 4-wide NEON loop (branch-free, zero CPML reads).
            uint32_t x = x_fast0;
            for (; x + 4u <= x_fast1; x += 4u) {
                float32x4_t u0 = vld1q_f32(uc + x);
                float32x4_t dxv = vmulq_f32(vc0, u0);
                dxv = vfmaq_f32(dxv, vc1,
                                vaddq_f32(vld1q_f32(uc + x - 1u),
                                          vld1q_f32(uc + x + 1u)));
                dxv = vfmaq_f32(dxv, vc2,
                                vaddq_f32(vld1q_f32(uc + x - 2u),
                                          vld1q_f32(uc + x + 2u)));
                dxv = vfmaq_f32(dxv, vc3,
                                vaddq_f32(vld1q_f32(uc + x - 3u),
                                          vld1q_f32(uc + x + 3u)));
                dxv = vfmaq_f32(dxv, vc4,
                                vaddq_f32(vld1q_f32(uc + x - 4u),
                                          vld1q_f32(uc + x + 4u)));

                float32x4_t dyv = vmulq_f32(vc0, u0);
                dyv = vfmaq_f32(dyv, vc1,
                                vaddq_f32(vld1q_f32(uc + x - sy),
                                          vld1q_f32(uc + x + sy)));
                dyv = vfmaq_f32(dyv, vc2,
                                vaddq_f32(vld1q_f32(uc + x - 2u * sy),
                                          vld1q_f32(uc + x + 2u * sy)));
                dyv = vfmaq_f32(dyv, vc3,
                                vaddq_f32(vld1q_f32(uc + x - 3u * sy),
                                          vld1q_f32(uc + x + 3u * sy)));
                dyv = vfmaq_f32(dyv, vc4,
                                vaddq_f32(vld1q_f32(uc + x - 4u * sy),
                                          vld1q_f32(uc + x + 4u * sy)));

                float32x4_t dzv = vmulq_f32(vc0, u0);
                dzv = vfmaq_f32(dzv, vc1,
                                vaddq_f32(vld1q_f32(uc + x - sz),
                                          vld1q_f32(uc + x + sz)));
                dzv = vfmaq_f32(dzv, vc2,
                                vaddq_f32(vld1q_f32(uc + x - 2u * sz),
                                          vld1q_f32(uc + x + 2u * sz)));
                dzv = vfmaq_f32(dzv, vc3,
                                vaddq_f32(vld1q_f32(uc + x - 3u * sz),
                                          vld1q_f32(uc + x + 3u * sz)));
                dzv = vfmaq_f32(dzv, vc4,
                                vaddq_f32(vld1q_f32(uc + x - 4u * sz),
                                          vld1q_f32(uc + x + 4u * sz)));

                float32x4_t lap = vfmaq_f32(
                    vfmaq_f32(vmulq_f32(dxv, vix2), dyv, viy2), dzv, viz2);
                float32x4_t vv = vld1q_f32(vpr + x);
                float32x4_t c2 = vmulq_f32(vdt2, vmulq_f32(vv, vv));
                float32x4_t un =
                    vfmaq_f32(vsubq_f32(vmulq_f32(vtwo, u0), vld1q_f32(up + x)),
                              c2, lap);
                vst1q_f32(up + x, un);
            }

            // Suffix scalar loop.
            for (; x < nx; x++) {
                float dxx =
                    fd8_1d_safe(u_curr + (size_t)z * sz + (size_t)y * sy, 1,
                                (int32_t)x, (int32_t)nx) *
                    inv_dx2;
                float dyy =
                    fd8_1d_safe(u_curr + (size_t)z * sz + x, (ptrdiff_t)sy,
                                (int32_t)y, (int32_t)ny) *
                    inv_dy2;
                float dzz =
                    fd8_1d_safe(u_curr + (size_t)y * sy + x, (ptrdiff_t)sz,
                                (int32_t)z, (int32_t)nz) *
                    inv_dz2;
                if (has_cpml && px > 0u && x >= nx - px) {
                    const size_t w = (size_t)2u * px;
                    float *psix =
                        cpml_shot + L->x_off + ((size_t)z * ny + y) * w;
                    float *zetax = cpml_shot + L->x_off + L->x_plane +
                                   ((size_t)z * ny + y) * w;
                    const float *be = C->cx + 2u * w;
                    const float *ce = C->cx + 3u * w;
                    uint32_t k = x - (nx - px);
                    uint32_t slot = px + k;
                    float p_l = psix[slot];
                    float p_r = (k + 1u < px) ? psix[slot + 1u] : 0.0f;
                    float wx = dxx + (p_r - p_l) * inv_dx;
                    float zt = be[slot] * zetax[slot] + ce[slot] * wx;
                    zetax[slot] = zt;
                    dxx = wx + zt;
                }
                float v = vpr[x];
                up[x] = 2.0f * uc[x] - up[x] + (dt2 * v * v) * (dxx + dyy + dzz);
            }
        }
    }
}

typedef struct ac_zjob {
    uint32_t nx, ny, nz;
    float inv_dx, inv_dy, inv_dz, dt2;
    const float *vp;
    const float *u_curr;
    float *u_prev_dst;
    const bm_geo_cpml_layout *L;
    const bm_geo_cpml_1d *C;
    float *cpml_shot;
    uint32_t z_start, z_end;
    uint32_t parts;
    int pass_psi;
} ac_zjob;

static void ac_zjob_worker(void *ctx, uint32_t idx)
{
    const ac_zjob *J = (const ac_zjob *)ctx;
    uint32_t span = J->z_end - J->z_start;
    uint32_t z0 = J->z_start + (uint32_t)((uint64_t)span * idx / J->parts);
    uint32_t z1 =
        J->z_start + (uint32_t)((uint64_t)span * (idx + 1u) / J->parts);
    if (z0 >= z1) return;
    if (J->pass_psi) {
        ac_cpml_update_psi_shot(J->nx, J->ny, J->nz, J->L, J->C, J->inv_dx,
                                J->inv_dy, J->inv_dz, J->u_curr, J->cpml_shot,
                                z0, z1);
    } else {
        ac_step_zrange_shot(J->nx, J->ny, J->nz, J->inv_dx, J->inv_dy,
                            J->inv_dz, J->dt2, J->vp, J->u_curr, J->u_prev_dst,
                            J->L, J->C, J->cpml_shot, z0, z1);
    }
}

typedef struct ac_shots_job {
    const bm_geo_acoustic_desc *desc;
    const float *vp;
    float *u_prev_io;
    float *u_curr_io;
    const uint32_t *src_xyz;
    const float *src_wavelet;
    const uint32_t *rec_xyz;
    float *traces_out;
    float *cpml_base;
    uint32_t cpml_shot_base;
    const bm_geo_cpml_layout *L;
    const bm_geo_cpml_1d *C;
    uint32_t s_start, s_end;
    uint32_t parts;
    uint32_t threads_per_shot;
} ac_shots_job;

static void run_acoustic_single_shot(const bm_geo_acoustic_desc *desc,
                                     const float *vp, float *up_io,
                                     float *uc_io, const uint32_t *src_xyz_s,
                                     const float *src_wav_s,
                                     const uint32_t *rec_xyz, float *tr_s,
                                     float *cpml_s, const bm_geo_cpml_layout *L,
                                     const bm_geo_cpml_1d *C, uint32_t threads)
{
    const size_t ncells = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t sy = (size_t)desc->nx;
    const size_t sz = (size_t)desc->nx * desc->ny;
    const float inv_dx = 1.0f / desc->dx;
    const float inv_dy = 1.0f / desc->dy;
    const float inv_dz = 1.0f / desc->dz;
    const float dt2 = desc->dt * desc->dt;
    const float src_scale = dt2 / (desc->dx * desc->dy * desc->dz);
    const int has_cpml =
        (cpml_s != NULL && (desc->pml_x > 0u || desc->pml_y > 0u ||
                            desc->pml_z > 0u));
    const size_t s_idx =
        src_xyz_s != NULL
            ? ((size_t)src_xyz_s[2] * sz + (size_t)src_xyz_s[1] * sy +
               (size_t)src_xyz_s[0])
            : 0u;
    float *cur = uc_io;
    float *prv = up_io;
    uint32_t z_parts = resolve_threads(threads, desc->nz, 2u);
    if (ncells < 4096u) z_parts = 1u;

    for (uint32_t t = 0u; t < desc->n_steps; t++) {
        if (has_cpml) {
            if (z_parts > 1u) {
                ac_zjob J = {desc->nx, desc->ny, desc->nz, inv_dx,  inv_dy,
                             inv_dz,   dt2,      vp,       cur,     prv,
                             L,        C,        cpml_s,   0u,      desc->nz,
                             z_parts,  1};
                bm_sme_pool_run(ac_zjob_worker, &J, z_parts);
            } else {
                ac_cpml_update_psi_shot(desc->nx, desc->ny, desc->nz, L, C,
                                        inv_dx, inv_dy, inv_dz, cur, cpml_s, 0u,
                                        desc->nz);
            }
        }
        if (z_parts > 1u) {
            ac_zjob J = {desc->nx, desc->ny, desc->nz, inv_dx,  inv_dy,
                         inv_dz,   dt2,      vp,       cur,     prv,
                         L,        C,        cpml_s,   0u,      desc->nz,
                         z_parts,  0};
            bm_sme_pool_run(ac_zjob_worker, &J, z_parts);
        } else {
            ac_step_zrange_shot(desc->nx, desc->ny, desc->nz, inv_dx, inv_dy,
                                inv_dz, dt2, vp, cur, prv, L, C, cpml_s, 0u,
                                desc->nz);
        }
        if (src_xyz_s != NULL && src_wav_s != NULL) {
            prv[s_idx] += src_scale * src_wav_s[t];
        }
        if (desc->n_rec > 0u && rec_xyz != NULL && tr_s != NULL) {
            for (uint32_t r = 0u; r < desc->n_rec; r++) {
                size_t ri = (size_t)rec_xyz[3u * r + 2u] * sz +
                            (size_t)rec_xyz[3u * r + 1u] * sy +
                            (size_t)rec_xyz[3u * r];
                tr_s[(size_t)r * desc->n_steps + t] = prv[ri];
            }
        }
        float *tmp = cur;
        cur = prv;
        prv = tmp;
    }
    if ((desc->n_steps & 1u) != 0u) {
        // After odd steps, cur == up_io (u^{n_steps}), prv == uc_io (u^{n_steps-1}).
        for (size_t i = 0u; i < ncells; i++) {
            float a = up_io[i];
            up_io[i] = uc_io[i];
            uc_io[i] = a;
        }
    }
}

static void ac_shots_worker(void *ctx, uint32_t idx)
{
    const ac_shots_job *J = (const ac_shots_job *)ctx;
    const bm_geo_acoustic_desc *d = J->desc;
    const size_t ncells = (size_t)d->nx * d->ny * d->nz;
    const size_t span = (size_t)(J->s_end - J->s_start);
    uint32_t s0 = J->s_start + (uint32_t)((uint64_t)span * idx / J->parts);
    uint32_t s1 =
        J->s_start + (uint32_t)((uint64_t)span * (idx + 1u) / J->parts);
    for (uint32_t s = s0; s < s1; s++) {
        float *up = J->u_prev_io + (size_t)s * ncells;
        float *uc = J->u_curr_io + (size_t)s * ncells;
        const uint32_t *sxyz = J->src_xyz ? (J->src_xyz + (size_t)s * 3u) : NULL;
        const float *swav =
            J->src_wavelet ? (J->src_wavelet + (size_t)s * d->n_steps) : NULL;
        float *tr =
            J->traces_out
                ? (J->traces_out + (size_t)s * d->n_rec * d->n_steps)
                : NULL;
        float *cs =
            J->cpml_base
                ? (J->cpml_base +
                   (size_t)(s - J->cpml_shot_base) * J->L->shot_floats)
                : NULL;
        run_acoustic_single_shot(d, J->vp, up, uc, sxyz, swav, J->rec_xyz, tr,
                                 cs, J->L, J->C, J->threads_per_shot);
    }
}

// Hidden shot-range entry for BM_GEO_HETERO (shots [s_start, s_end)).
__attribute__((visibility("hidden"))) bm_status
bm_cpu_geo_acoustic_shots_range_f32(
    const bm_geo_acoustic_desc *desc, const float *vp, float *u_prev_io,
    float *u_curr_io, const uint32_t *src_xyz, const float *src_wavelet,
    const uint32_t *rec_xyz, float *traces_out, float *cpml_state_io,
    uint32_t s_start, uint32_t s_end, uint32_t threads, int validate_vp_flag,
    double *max_abs_out, double *l2_out)
{
    if (s_start >= s_end) {
        if (max_abs_out) *max_abs_out = 0.0;
        if (l2_out) *l2_out = 0.0;
        return BM_OK;
    }
    const size_t ncells = (size_t)desc->nx * desc->ny * desc->nz;
    const uint32_t ns = s_end - s_start;
    const size_t shot_cells = (size_t)ns * ncells;
    const float dt2 = desc->dt * desc->dt;

    // Validate all inputs in this shot range (NONFINITE strictly outranks RANGE).
    uint32_t err = 0u;
    if (validate_vp_flag) err |= validate_vp(vp, ncells, dt2);
    err |= validate_f32_finite(u_prev_io + (size_t)s_start * ncells, shot_cells);
    err |= validate_f32_finite(u_curr_io + (size_t)s_start * ncells, shot_cells);
    if (src_xyz != NULL && src_wavelet != NULL) {
        err |= validate_f32_finite(
            src_wavelet + (size_t)s_start * desc->n_steps,
            (size_t)ns * desc->n_steps);
        err |= validate_xyz_u32(src_xyz + (size_t)s_start * 3u, ns, desc->nx,
                                desc->ny, desc->nz);
    }
    if (desc->n_rec > 0u && rec_xyz != NULL) {
        err |= validate_xyz_u32(rec_xyz, desc->n_rec, desc->nx, desc->ny,
                                desc->nz);
    }
    const int has_pml =
        (desc->pml_x > 0u || desc->pml_y > 0u || desc->pml_z > 0u);
    bm_geo_cpml_layout L;
    bm_geo_cpml_compute_layout(desc->nx, desc->ny, desc->nz, desc->pml_x,
                               desc->pml_y, desc->pml_z, 2u, desc->n_shots, &L);
    if (has_pml && cpml_state_io != NULL) {
        err |= validate_f32_finite(
            cpml_state_io + (size_t)s_start * L.shot_floats,
            (size_t)ns * L.shot_floats);
    }
    if (err != 0u) return err_to_status(err);

    bm_geo_cpml_1d C;
    memset(&C, 0, sizeof C);
    float *tmp_cpml = NULL;
    float *cpml_base = cpml_state_io;
    uint32_t cpml_shot_base = 0u;
    if (has_pml) {
        if (!bm_geo_cpml_build_1d(desc->pml_x, desc->pml_y, desc->pml_z,
                                  desc->dx, desc->dy, desc->dz, desc->dt,
                                  desc->vp_ref, desc->pml_r0,
                                  desc->pml_alpha_max, desc->pml_poly_m, 1,
                                  &C)) {
            return BM_ERR_MEMORY;
        }
        if (cpml_base == NULL) {
            tmp_cpml = (float *)calloc((size_t)ns * L.shot_floats, sizeof(float));
            if (tmp_cpml == NULL) {
                bm_geo_cpml_free_1d(&C);
                return BM_ERR_MEMORY;
            }
            cpml_base = tmp_cpml;
            cpml_shot_base = s_start;
        }
    }

    uint32_t max_t = resolve_threads(threads, (uint64_t)ns * desc->nz, 1u);
    if (ns >= 4u && max_t > 1u) {
        uint32_t s_parts = ns < max_t ? ns : max_t;
        ac_shots_job J = {desc,       vp,        u_prev_io,      u_curr_io,
                          src_xyz,    src_wavelet, rec_xyz,      traces_out,
                          cpml_base,  cpml_shot_base, &L,        &C,
                          s_start,    s_end,     s_parts,        1u};
        bm_sme_pool_run(ac_shots_worker, &J, s_parts);
    } else {
        for (uint32_t s = s_start; s < s_end; s++) {
            float *up = u_prev_io + (size_t)s * ncells;
            float *uc = u_curr_io + (size_t)s * ncells;
            const uint32_t *sxyz = src_xyz ? (src_xyz + (size_t)s * 3u) : NULL;
            const float *swav =
                src_wavelet ? (src_wavelet + (size_t)s * desc->n_steps) : NULL;
            float *tr =
                traces_out
                    ? (traces_out + (size_t)s * desc->n_rec * desc->n_steps)
                    : NULL;
            float *cs = has_pml
                            ? (tmp_cpml != NULL
                                   ? (tmp_cpml + (size_t)(s - s_start) *
                                                     L.shot_floats)
                                   : (cpml_state_io + (size_t)s * L.shot_floats))
                            : NULL;
            run_acoustic_single_shot(desc, vp, up, uc, sxyz, swav, rec_xyz, tr,
                                     cs, &L, &C, max_t);
        }
    }

    free(tmp_cpml);
    bm_geo_cpml_free_1d(&C);

    double mx = 0.0, l2 = 0.0;
    uint32_t out_err =
        scan_f32_stats(u_curr_io + (size_t)s_start * ncells, shot_cells, &mx, &l2);
    out_err |= validate_f32_finite(u_prev_io + (size_t)s_start * ncells,
                                   shot_cells);
    if (desc->n_rec > 0u && traces_out != NULL) {
        out_err |= validate_f32_finite(
            traces_out + (size_t)s_start * desc->n_rec * desc->n_steps,
            (size_t)ns * desc->n_rec * desc->n_steps);
    }
    if (has_pml && cpml_state_io != NULL) {
        out_err |= validate_f32_finite(
            cpml_state_io + (size_t)s_start * L.shot_floats,
            (size_t)ns * L.shot_floats);
    }
    if (out_err != 0u) return err_to_status(out_err);
    if (max_abs_out) *max_abs_out = mx;
    if (l2_out) *l2_out = l2;
    return BM_OK;
}

bm_status bm_cpu_geo_acoustic_fdtd_f32(const bm_geo_acoustic_desc *desc,
                                       const float *vp, float *u_prev_io,
                                       float *u_curr_io,
                                       const uint32_t *src_xyz,
                                       const float *src_wavelet,
                                       const uint32_t *rec_xyz,
                                       float *traces_out, float *cpml_state_io,
                                       const bm_geo_params *params,
                                       bm_geo_acoustic_info *info)
{
    bm_status st = bm_geo_acoustic_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_geo_params_check(params);
    if (st != BM_OK) return st;
    if (vp == NULL || u_prev_io == NULL || u_curr_io == NULL) return BM_ERR_ARG;
    if ((src_xyz == NULL) != (src_wavelet == NULL)) return BM_ERR_ARG;
    if (desc->n_rec > 0u && (rec_xyz == NULL || traces_out == NULL)) {
        return BM_ERR_ARG;
    }
    if (desc->n_rec == 0u && (rec_xyz != NULL || traces_out != NULL)) {
        return BM_ERR_ARG;
    }
    const int has_pml =
        (desc->pml_x > 0u || desc->pml_y > 0u || desc->pml_z > 0u);
    if (!has_pml && cpml_state_io != NULL) return BM_ERR_ARG;

    const size_t ncells = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t wf_bytes = (size_t)desc->n_shots * ncells * sizeof(float);
    const size_t tr_bytes = (size_t)desc->n_shots * desc->n_rec *
                            desc->n_steps * sizeof(float);
    const size_t cpml_bytes =
        cpml_state_io != NULL ? bm_geo_acoustic_cpml_bytes(desc) : 0u;
    ptr_range outs[4] = {
        {u_prev_io, wf_bytes},
        {u_curr_io, wf_bytes},
        {traces_out, tr_bytes},
        {cpml_state_io, cpml_bytes},
    };
    ptr_range ins[4] = {
        {vp, ncells * sizeof(float)},
        {src_xyz, src_xyz ? (size_t)desc->n_shots * 3u * sizeof(uint32_t) : 0u},
        {src_wavelet,
         src_wavelet ? (size_t)desc->n_shots * desc->n_steps * sizeof(float)
                     : 0u},
        {rec_xyz, rec_xyz ? (size_t)desc->n_rec * 3u * sizeof(uint32_t) : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    double mx = 0.0, l2 = 0.0;
    st = bm_cpu_geo_acoustic_shots_range_f32(
        desc, vp, u_prev_io, u_curr_io, src_xyz, src_wavelet, rec_xyz,
        traces_out, cpml_state_io, 0u, desc->n_shots,
        params ? params->threads : 0u, 1, &mx, &l2);
    if (st == BM_OK && info != NULL) {
        info->max_abs_u = mx;
        info->l2_energy = l2;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 2: 3D Virieux Staggered-Grid Elastic Velocity-Stress FDTD (CPU)
// ---------------------------------------------------------------------------

static inline float harmonic4_safe(float a, float b, float c, float d)
{
    float mn = a;
    if (b < mn) mn = b;
    if (c < mn) mn = c;
    if (d < mn) mn = d;
    if (mn <= 0.0f) return 0.0f;
    float denom = (mn / a) + (mn / b) + (mn / c) + (mn / d);
    return (4.0f * mn) / denom;
}

static inline float stag4_fwd_1d(const float *base, ptrdiff_t stride,
                                 int32_t idx, int32_t n)
{
    float f0 = base[(ptrdiff_t)idx * stride];
    float f1 = (idx + 1 < n) ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0f;
    float f2 = (idx + 2 < n) ? base[(ptrdiff_t)(idx + 2) * stride] : 0.0f;
    float fm1 = (idx >= 1) ? base[(ptrdiff_t)(idx - 1) * stride] : 0.0f;
    return GEO_STAG4_D1 * (f1 - f0) + GEO_STAG4_D2 * (f2 - fm1);
}

static inline float stag4_bwd_1d(const float *base, ptrdiff_t stride,
                                 int32_t idx, int32_t n)
{
    float f0 = base[(ptrdiff_t)idx * stride];
    float fm1 = (idx >= 1) ? base[(ptrdiff_t)(idx - 1) * stride] : 0.0f;
    float f1 = (idx + 1 < n) ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0f;
    float fm2 = (idx >= 2) ? base[(ptrdiff_t)(idx - 2) * stride] : 0.0f;
    return GEO_STAG4_D1 * (f0 - fm1) + GEO_STAG4_D2 * (f1 - fm2);
}

static inline float stag4_bwd_z_fs(const float *base, ptrdiff_t stride,
                                   int32_t idx, int32_t n, int antisym_top)
{
    float f0 = base[(ptrdiff_t)idx * stride];
    float f1 = (idx + 1 < n) ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0f;
    float fm1 = 0.0f;
    float fm2 = 0.0f;
    if (idx >= 1) {
        fm1 = base[(ptrdiff_t)(idx - 1) * stride];
    } else if (antisym_top) {
        fm1 = -base[0];
    }
    if (idx >= 2) {
        fm2 = base[(ptrdiff_t)(idx - 2) * stride];
    } else if (antisym_top) {
        int32_t mirror = 1 - idx;
        fm2 = (mirror < n) ? -base[(ptrdiff_t)mirror * stride] : 0.0f;
    }
    return GEO_STAG4_D1 * (f0 - fm1) + GEO_STAG4_D2 * (f1 - fm2);
}

static inline float stag4_fwd_z_fs(const float *base, ptrdiff_t stride,
                                   int32_t idx, int32_t n, int antisym_top)
{
    float f0 = base[(ptrdiff_t)idx * stride];
    float f1 = (idx + 1 < n) ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0f;
    float f2 = (idx + 2 < n) ? base[(ptrdiff_t)(idx + 2) * stride] : 0.0f;
    float fm1 = 0.0f;
    if (idx >= 1) {
        fm1 = base[(ptrdiff_t)(idx - 1) * stride];
    } else if (antisym_top && n > 1) {
        fm1 = -base[stride];
    }
    return GEO_STAG4_D1 * (f1 - f0) + GEO_STAG4_D2 * (f2 - fm1);
}

typedef struct el_zjob {
    const bm_geo_elastic_desc *desc;
    const float *media;
    float *vel;
    float *stress;
    float *cpml;
    const bm_geo_cpml_layout *L;
    const bm_geo_cpml_1d *C;
    uint32_t parts;
    int is_stress;
} el_zjob;

static void el_vel_zrange(const bm_geo_elastic_desc *desc, const float *media,
                          float *vel, const float *stress, float *cpml,
                          const bm_geo_cpml_layout *L, const bm_geo_cpml_1d *C,
                          uint32_t z0, uint32_t z1)
{
    const uint32_t nx = desc->nx, ny = desc->ny, nz = desc->nz;
    const size_t ncells = (size_t)nx * ny * nz;
    const size_t sy = (size_t)nx;
    const size_t sz = (size_t)nx * ny;
    const float inv_dx = 1.0f / desc->dx;
    const float inv_dy = 1.0f / desc->dy;
    const float inv_dz = 1.0f / desc->dz;
    const float dt = desc->dt;
    const float *buoy = media + 2u * ncells;
    float *vx = vel;
    float *vy = vel + ncells;
    float *vz = vel + 2u * ncells;
    const float *sxx = stress;
    const float *syy = stress + ncells;
    const float *szz = stress + 2u * ncells;
    const float *sxy = stress + 3u * ncells;
    const float *sxz = stress + 4u * ncells;
    const float *syz = stress + 5u * ncells;

    const int fs_top = (desc->flags & BM_GEO_ELASTIC_FREE_SURFACE_TOP) != 0u;
    const uint32_t px = C != NULL ? C->pml_x : 0u;
    const uint32_t py = C != NULL ? C->pml_y : 0u;
    const uint32_t pz = C != NULL ? C->pml_z : 0u;
    const int has_cpml = (cpml != NULL && (px > 0u || py > 0u || pz > 0u));

    const float32x4_t vd1 = vdupq_n_f32(GEO_STAG4_D1);
    const float32x4_t vd2 = vdupq_n_f32(GEO_STAG4_D2);
    const float32x4_t vidx = vdupq_n_f32(inv_dx);
    const float32x4_t vidy = vdupq_n_f32(inv_dy);
    const float32x4_t vidz = vdupq_n_f32(inv_dz);
    const float32x4_t vhalf_dt = vdupq_n_f32(0.5f * dt);

    const uint32_t xf0 = (px > 2u) ? px : 2u;
    const uint32_t xf1 = (nx > 2u + px) ? (nx - ((px > 2u) ? px : 2u)) : xf0;

    for (uint32_t z = z0; z < z1; z++) {
        const int z_int = (z >= 2u && z + 2u < nz);
        const int z_pml = (pz > 0u && ((!fs_top && z < pz) || z >= nz - pz));
        for (uint32_t y = 0u; y < ny; y++) {
            const int y_int = (y >= 2u && y + 2u < ny);
            const int y_pml = (py > 0u && (y < py || y >= ny - py));
            const size_t row = (size_t)z * sz + (size_t)y * sy;
            const int use_fast =
                (z_int && y_int && !z_pml && !y_pml && xf0 < xf1);
            const uint32_t x_pre = use_fast ? xf0 : nx;

            for (uint32_t x = 0u; x < x_pre; x++) {
                size_t id = row + x;
                float dsxx_dx =
                    stag4_fwd_1d(sxx + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;
                float dsxy_dx =
                    stag4_bwd_1d(sxy + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;
                float dsxz_dx =
                    stag4_bwd_1d(sxz + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;

                float dsxy_dy =
                    stag4_bwd_1d(sxy + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;
                float dsyy_dy =
                    stag4_fwd_1d(syy + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;
                float dsyz_dy =
                    stag4_bwd_1d(syz + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;

                float dsxz_dz =
                    stag4_bwd_z_fs(sxz + (size_t)y * sy + x, (ptrdiff_t)sz,
                                   (int32_t)z, (int32_t)nz, fs_top) *
                    inv_dz;
                float dsyz_dz =
                    stag4_bwd_z_fs(syz + (size_t)y * sy + x, (ptrdiff_t)sz,
                                   (int32_t)z, (int32_t)nz, fs_top) *
                    inv_dz;
                float dszz_dz =
                    stag4_fwd_z_fs(szz + (size_t)y * sy + x, (ptrdiff_t)sz,
                                   (int32_t)z, (int32_t)nz, fs_top) *
                    inv_dz;

                if (has_cpml) {
                    if (px > 0u && (x < px || x >= nx - px)) {
                        const size_t w = (size_t)2u * px;
                        uint32_t slot = x < px ? x : (px + (x - (nx - px)));
                        size_t off = ((size_t)z * ny + y) * w + slot;
                        float *p0 = cpml + L->x_off + off;
                        float *p1 = p0 + L->x_plane;
                        float *p2 = p1 + L->x_plane;
                        const float *bh = C->cx, *ch = C->cx + w;
                        const float *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                        *p0 = bh[slot] * (*p0) + ch[slot] * dsxx_dx;
                        *p1 = be[slot] * (*p1) + ce[slot] * dsxy_dx;
                        *p2 = be[slot] * (*p2) + ce[slot] * dsxz_dx;
                        dsxx_dx += *p0;
                        dsxy_dx += *p1;
                        dsxz_dx += *p2;
                    }
                    if (y_pml) {
                        const size_t h2 = (size_t)2u * py;
                        uint32_t slot = y < py ? y : (py + (y - (ny - py)));
                        size_t off = ((size_t)z * h2 + slot) * sy + x;
                        float *p0 = cpml + L->y_off + off;
                        float *p1 = p0 + L->y_plane;
                        float *p2 = p1 + L->y_plane;
                        const float *bh = C->cy, *ch = C->cy + h2;
                        const float *be = C->cy + 2u * h2, *ce = C->cy + 3u * h2;
                        *p0 = be[slot] * (*p0) + ce[slot] * dsxy_dy;
                        *p1 = bh[slot] * (*p1) + ch[slot] * dsyy_dy;
                        *p2 = be[slot] * (*p2) + ce[slot] * dsyz_dy;
                        dsxy_dy += *p0;
                        dsyy_dy += *p1;
                        dsyz_dy += *p2;
                    }
                    if (z_pml) {
                        const size_t d2 = (size_t)2u * pz;
                        uint32_t slot = z < pz ? z : (pz + (z - (nz - pz)));
                        size_t off = (size_t)slot * sz + (size_t)y * sy + x;
                        float *p0 = cpml + L->z_off + off;
                        float *p1 = p0 + L->z_plane;
                        float *p2 = p1 + L->z_plane;
                        const float *bh = C->cz, *ch = C->cz + d2;
                        const float *be = C->cz + 2u * d2, *ce = C->cz + 3u * d2;
                        *p0 = be[slot] * (*p0) + ce[slot] * dsxz_dz;
                        *p1 = be[slot] * (*p1) + ce[slot] * dsyz_dz;
                        *p2 = bh[slot] * (*p2) + ch[slot] * dszz_dz;
                        dsxz_dz += *p0;
                        dsyz_dz += *p1;
                        dszz_dz += *p2;
                    }
                }
                float b0 = buoy[id];
                float bx = 0.5f * (b0 + (x + 1u < nx ? buoy[id + 1u] : b0));
                float by = 0.5f * (b0 + (y + 1u < ny ? buoy[id + sy] : b0));
                float bz = 0.5f * (b0 + (z + 1u < nz ? buoy[id + sz] : b0));
                vx[id] += dt * bx * (dsxx_dx + dsxy_dy + dsxz_dz);
                vy[id] += dt * by * (dsxy_dx + dsyy_dy + dsyz_dz);
                vz[id] += dt * bz * (dsxz_dx + dsyz_dy + dszz_dz);
            }

            if (!use_fast) continue;

            uint32_t x = xf0;
            for (; x + 4u <= xf1; x += 4u) {
                size_t id = row + x;
                float32x4_t sxx0 = vld1q_f32(sxx + id);
                float32x4_t dsxx_dx = vmulq_f32(
                    vidx,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vld1q_f32(sxx + id + 1u), sxx0)),
                        vd2,
                        vsubq_f32(vld1q_f32(sxx + id + 2u),
                                  vld1q_f32(sxx + id - 1u))));

                float32x4_t sxy0 = vld1q_f32(sxy + id);
                float32x4_t dsxy_dx = vmulq_f32(
                    vidx,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(sxy0, vld1q_f32(sxy + id - 1u))),
                        vd2,
                        vsubq_f32(vld1q_f32(sxy + id + 1u),
                                  vld1q_f32(sxy + id - 2u))));
                float32x4_t dsxy_dy = vmulq_f32(
                    vidy,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(sxy0, vld1q_f32(sxy + id - sy))),
                        vd2,
                        vsubq_f32(vld1q_f32(sxy + id + sy),
                                  vld1q_f32(sxy + id - 2u * sy))));

                float32x4_t sxz0 = vld1q_f32(sxz + id);
                float32x4_t dsxz_dx = vmulq_f32(
                    vidx,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(sxz0, vld1q_f32(sxz + id - 1u))),
                        vd2,
                        vsubq_f32(vld1q_f32(sxz + id + 1u),
                                  vld1q_f32(sxz + id - 2u))));
                float32x4_t dsxz_dz = vmulq_f32(
                    vidz,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(sxz0, vld1q_f32(sxz + id - sz))),
                        vd2,
                        vsubq_f32(vld1q_f32(sxz + id + sz),
                                  vld1q_f32(sxz + id - 2u * sz))));

                float32x4_t syy0 = vld1q_f32(syy + id);
                float32x4_t dsyy_dy = vmulq_f32(
                    vidy,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vld1q_f32(syy + id + sy), syy0)),
                        vd2,
                        vsubq_f32(vld1q_f32(syy + id + 2u * sy),
                                  vld1q_f32(syy + id - sy))));

                float32x4_t syz0 = vld1q_f32(syz + id);
                float32x4_t dsyz_dy = vmulq_f32(
                    vidy,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(syz0, vld1q_f32(syz + id - sy))),
                        vd2,
                        vsubq_f32(vld1q_f32(syz + id + sy),
                                  vld1q_f32(syz + id - 2u * sy))));
                float32x4_t dsyz_dz = vmulq_f32(
                    vidz,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(syz0, vld1q_f32(syz + id - sz))),
                        vd2,
                        vsubq_f32(vld1q_f32(syz + id + sz),
                                  vld1q_f32(syz + id - 2u * sz))));

                float32x4_t szz0 = vld1q_f32(szz + id);
                float32x4_t dszz_dz = vmulq_f32(
                    vidz,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vld1q_f32(szz + id + sz), szz0)),
                        vd2,
                        vsubq_f32(vld1q_f32(szz + id + 2u * sz),
                                  vld1q_f32(szz + id - sz))));

                float32x4_t b0 = vld1q_f32(buoy + id);
                float32x4_t bx =
                    vmulq_f32(vhalf_dt, vaddq_f32(b0, vld1q_f32(buoy + id + 1u)));
                float32x4_t by =
                    vmulq_f32(vhalf_dt, vaddq_f32(b0, vld1q_f32(buoy + id + sy)));
                float32x4_t bz =
                    vmulq_f32(vhalf_dt, vaddq_f32(b0, vld1q_f32(buoy + id + sz)));

                vst1q_f32(vx + id,
                          vfmaq_f32(vld1q_f32(vx + id), bx,
                                    vaddq_f32(vaddq_f32(dsxx_dx, dsxy_dy),
                                              dsxz_dz)));
                vst1q_f32(vy + id,
                          vfmaq_f32(vld1q_f32(vy + id), by,
                                    vaddq_f32(vaddq_f32(dsxy_dx, dsyy_dy),
                                              dsyz_dz)));
                vst1q_f32(vz + id,
                          vfmaq_f32(vld1q_f32(vz + id), bz,
                                    vaddq_f32(vaddq_f32(dsxz_dx, dsyz_dy),
                                              dszz_dz)));
            }

            for (; x < nx; x++) {
                size_t id = row + x;
                float dsxx_dx =
                    stag4_fwd_1d(sxx + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;
                float dsxy_dx =
                    stag4_bwd_1d(sxy + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;
                float dsxz_dx =
                    stag4_bwd_1d(sxz + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;
                float dsxy_dy =
                    stag4_bwd_1d(sxy + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;
                float dsyy_dy =
                    stag4_fwd_1d(syy + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;
                float dsyz_dy =
                    stag4_bwd_1d(syz + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;
                float dsxz_dz =
                    stag4_bwd_z_fs(sxz + (size_t)y * sy + x, (ptrdiff_t)sz,
                                   (int32_t)z, (int32_t)nz, fs_top) *
                    inv_dz;
                float dsyz_dz =
                    stag4_bwd_z_fs(syz + (size_t)y * sy + x, (ptrdiff_t)sz,
                                   (int32_t)z, (int32_t)nz, fs_top) *
                    inv_dz;
                float dszz_dz =
                    stag4_fwd_z_fs(szz + (size_t)y * sy + x, (ptrdiff_t)sz,
                                   (int32_t)z, (int32_t)nz, fs_top) *
                    inv_dz;
                if (has_cpml && px > 0u && x >= nx - px) {
                    const size_t w = (size_t)2u * px;
                    uint32_t slot = px + (x - (nx - px));
                    size_t off = ((size_t)z * ny + y) * w + slot;
                    float *p0 = cpml + L->x_off + off;
                    float *p1 = p0 + L->x_plane;
                    float *p2 = p1 + L->x_plane;
                    const float *bh = C->cx, *ch = C->cx + w;
                    const float *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                    *p0 = bh[slot] * (*p0) + ch[slot] * dsxx_dx;
                    *p1 = be[slot] * (*p1) + ce[slot] * dsxy_dx;
                    *p2 = be[slot] * (*p2) + ce[slot] * dsxz_dx;
                    dsxx_dx += *p0;
                    dsxy_dx += *p1;
                    dsxz_dx += *p2;
                }
                float b0 = buoy[id];
                float bx = 0.5f * (b0 + (x + 1u < nx ? buoy[id + 1u] : b0));
                float by = 0.5f * (b0 + (y + 1u < ny ? buoy[id + sy] : b0));
                float bz = 0.5f * (b0 + (z + 1u < nz ? buoy[id + sz] : b0));
                vx[id] += dt * bx * (dsxx_dx + dsxy_dy + dsxz_dz);
                vy[id] += dt * by * (dsxy_dx + dsyy_dy + dsyz_dz);
                vz[id] += dt * bz * (dsxz_dx + dsyz_dy + dszz_dz);
            }
        }
    }
}

static void el_stress_zrange(const bm_geo_elastic_desc *desc,
                             const float *media, const float *vel,
                             float *stress, float *cpml,
                             const bm_geo_cpml_layout *L,
                             const bm_geo_cpml_1d *C, uint32_t z0, uint32_t z1)
{
    const uint32_t nx = desc->nx, ny = desc->ny, nz = desc->nz;
    const size_t ncells = (size_t)nx * ny * nz;
    const size_t sy = (size_t)nx;
    const size_t sz = (size_t)nx * ny;
    const float inv_dx = 1.0f / desc->dx;
    const float inv_dy = 1.0f / desc->dy;
    const float inv_dz = 1.0f / desc->dz;
    const float dt = desc->dt;
    const float *lam = media;
    const float *mu = media + ncells;
    const float *vx = vel;
    const float *vy = vel + ncells;
    const float *vz = vel + 2u * ncells;
    float *sxx = stress;
    float *syy = stress + ncells;
    float *szz = stress + 2u * ncells;
    float *sxy = stress + 3u * ncells;
    float *sxz = stress + 4u * ncells;
    float *syz = stress + 5u * ncells;

    const int fs_top = (desc->flags & BM_GEO_ELASTIC_FREE_SURFACE_TOP) != 0u;
    const uint32_t px = C != NULL ? C->pml_x : 0u;
    const uint32_t py = C != NULL ? C->pml_y : 0u;
    const uint32_t pz = C != NULL ? C->pml_z : 0u;
    const int has_cpml = (cpml != NULL && (px > 0u || py > 0u || pz > 0u));

    const float32x4_t vd1 = vdupq_n_f32(GEO_STAG4_D1);
    const float32x4_t vd2 = vdupq_n_f32(GEO_STAG4_D2);
    const float32x4_t vidx = vdupq_n_f32(inv_dx);
    const float32x4_t vidy = vdupq_n_f32(inv_dy);
    const float32x4_t vidz = vdupq_n_f32(inv_dz);
    const float32x4_t vdt = vdupq_n_f32(dt);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);

    const uint32_t xf0 = (px > 2u) ? px : 2u;
    const uint32_t xf1 = (nx > 2u + px) ? (nx - ((px > 2u) ? px : 2u)) : xf0;

    for (uint32_t z = z0; z < z1; z++) {
        const int z_int = (z >= 2u && z + 2u < nz);
        const int z_pml = (pz > 0u && ((!fs_top && z < pz) || z >= nz - pz));
        for (uint32_t y = 0u; y < ny; y++) {
            const int y_int = (y >= 2u && y + 2u < ny);
            const int y_pml = (py > 0u && (y < py || y >= ny - py));
            const size_t row = (size_t)z * sz + (size_t)y * sy;
            const int use_fast =
                (z_int && y_int && !z_pml && !y_pml && xf0 < xf1);
            const uint32_t x_pre = use_fast ? xf0 : nx;

            for (uint32_t x = 0u; x < x_pre; x++) {
                size_t id = row + x;
                float dvx_dx =
                    stag4_bwd_1d(vx + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;
                float dvy_dx =
                    stag4_fwd_1d(vy + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;
                float dvz_dx =
                    stag4_fwd_1d(vz + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;

                float dvx_dy =
                    stag4_fwd_1d(vx + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;
                float dvy_dy =
                    stag4_bwd_1d(vy + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;
                float dvz_dy =
                    stag4_fwd_1d(vz + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;

                float dvx_dz =
                    stag4_fwd_1d(vx + (size_t)y * sy + x, (ptrdiff_t)sz,
                                 (int32_t)z, (int32_t)nz) *
                    inv_dz;
                float dvy_dz =
                    stag4_fwd_1d(vy + (size_t)y * sy + x, (ptrdiff_t)sz,
                                 (int32_t)z, (int32_t)nz) *
                    inv_dz;
                float dvz_dz =
                    stag4_bwd_1d(vz + (size_t)y * sy + x, (ptrdiff_t)sz,
                                 (int32_t)z, (int32_t)nz) *
                    inv_dz;

                if (has_cpml) {
                    if (px > 0u && (x < px || x >= nx - px)) {
                        const size_t w = (size_t)2u * px;
                        uint32_t slot = x < px ? x : (px + (x - (nx - px)));
                        size_t off = ((size_t)z * ny + y) * w + slot;
                        float *p3 = cpml + L->x_off + 3u * L->x_plane + off;
                        float *p4 = p3 + L->x_plane;
                        float *p5 = p4 + L->x_plane;
                        const float *bh = C->cx, *ch = C->cx + w;
                        const float *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                        *p3 = be[slot] * (*p3) + ce[slot] * dvx_dx;
                        *p4 = bh[slot] * (*p4) + ch[slot] * dvy_dx;
                        *p5 = bh[slot] * (*p5) + ch[slot] * dvz_dx;
                        dvx_dx += *p3;
                        dvy_dx += *p4;
                        dvz_dx += *p5;
                    }
                    if (y_pml) {
                        const size_t h2 = (size_t)2u * py;
                        uint32_t slot = y < py ? y : (py + (y - (ny - py)));
                        size_t off = ((size_t)z * h2 + slot) * sy + x;
                        float *p3 = cpml + L->y_off + 3u * L->y_plane + off;
                        float *p4 = p3 + L->y_plane;
                        float *p5 = p4 + L->y_plane;
                        const float *bh = C->cy, *ch = C->cy + h2;
                        const float *be = C->cy + 2u * h2, *ce = C->cy + 3u * h2;
                        *p3 = bh[slot] * (*p3) + ch[slot] * dvx_dy;
                        *p4 = be[slot] * (*p4) + ce[slot] * dvy_dy;
                        *p5 = bh[slot] * (*p5) + ch[slot] * dvz_dy;
                        dvx_dy += *p3;
                        dvy_dy += *p4;
                        dvz_dy += *p5;
                    }
                    if (z_pml) {
                        const size_t d2 = (size_t)2u * pz;
                        uint32_t slot = z < pz ? z : (pz + (z - (nz - pz)));
                        size_t off = (size_t)slot * sz + (size_t)y * sy + x;
                        float *p3 = cpml + L->z_off + 3u * L->z_plane + off;
                        float *p4 = p3 + L->z_plane;
                        float *p5 = p4 + L->z_plane;
                        const float *bh = C->cz, *ch = C->cz + d2;
                        const float *be = C->cz + 2u * d2, *ce = C->cz + 3u * d2;
                        *p3 = bh[slot] * (*p3) + ch[slot] * dvx_dz;
                        *p4 = bh[slot] * (*p4) + ch[slot] * dvy_dz;
                        *p5 = be[slot] * (*p5) + ce[slot] * dvz_dz;
                        dvx_dz += *p3;
                        dvy_dz += *p4;
                        dvz_dz += *p5;
                    }
                }
                float l0 = lam[id];
                float m0 = mu[id];
                float l2m = l0 + 2.0f * m0;
                if (fs_top && z == 0u) {
                    // Enforce szz == 0 via free-surface plane-stress relation.
                    float c_surf = (l2m > 0.0f) ? (l0 / l2m) : 0.0f;
                    dvz_dz = -c_surf * (dvx_dx + dvy_dy);
                    sxx[id] += dt * (l2m * dvx_dx + l0 * (dvy_dy + dvz_dz));
                    syy[id] += dt * (l2m * dvy_dy + l0 * (dvx_dx + dvz_dz));
                    szz[id] = 0.0f;
                } else {
                    sxx[id] += dt * (l2m * dvx_dx + l0 * (dvy_dy + dvz_dz));
                    syy[id] += dt * (l2m * dvy_dy + l0 * (dvx_dx + dvz_dz));
                    szz[id] += dt * (l2m * dvz_dz + l0 * (dvx_dx + dvy_dy));
                }
                uint32_t xp = (x + 1u < nx) ? (x + 1u) : x;
                uint32_t yp = (y + 1u < ny) ? (y + 1u) : y;
                uint32_t zp = (z + 1u < nz) ? (z + 1u) : z;
                float m_x = mu[(size_t)z * sz + (size_t)y * sy + xp];
                float m_y = mu[(size_t)z * sz + (size_t)yp * sy + x];
                float m_xy = mu[(size_t)z * sz + (size_t)yp * sy + xp];
                float m_z = mu[(size_t)zp * sz + (size_t)y * sy + x];
                float m_xz = mu[(size_t)zp * sz + (size_t)y * sy + xp];
                float m_yz = mu[(size_t)zp * sz + (size_t)yp * sy + x];
                sxy[id] += dt * harmonic4_safe(m0, m_x, m_y, m_xy) *
                           (dvx_dy + dvy_dx);
                sxz[id] += dt * harmonic4_safe(m0, m_x, m_z, m_xz) *
                           (dvx_dz + dvz_dx);
                syz[id] += dt * harmonic4_safe(m0, m_y, m_z, m_yz) *
                           (dvy_dz + dvz_dy);
            }

            if (!use_fast) continue;

            uint32_t x = xf0;
            for (; x + 4u <= xf1; x += 4u) {
                size_t id = row + x;
                float32x4_t vx0 = vld1q_f32(vx + id);
                float32x4_t dvx_dx = vmulq_f32(
                    vidx,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vx0, vld1q_f32(vx + id - 1u))),
                        vd2,
                        vsubq_f32(vld1q_f32(vx + id + 1u),
                                  vld1q_f32(vx + id - 2u))));
                float32x4_t dvx_dy = vmulq_f32(
                    vidy,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vld1q_f32(vx + id + sy), vx0)),
                        vd2,
                        vsubq_f32(vld1q_f32(vx + id + 2u * sy),
                                  vld1q_f32(vx + id - sy))));
                float32x4_t dvx_dz = vmulq_f32(
                    vidz,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vld1q_f32(vx + id + sz), vx0)),
                        vd2,
                        vsubq_f32(vld1q_f32(vx + id + 2u * sz),
                                  vld1q_f32(vx + id - sz))));

                float32x4_t vy0 = vld1q_f32(vy + id);
                float32x4_t dvy_dx = vmulq_f32(
                    vidx,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vld1q_f32(vy + id + 1u), vy0)),
                        vd2,
                        vsubq_f32(vld1q_f32(vy + id + 2u),
                                  vld1q_f32(vy + id - 1u))));
                float32x4_t dvy_dy = vmulq_f32(
                    vidy,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vy0, vld1q_f32(vy + id - sy))),
                        vd2,
                        vsubq_f32(vld1q_f32(vy + id + sy),
                                  vld1q_f32(vy + id - 2u * sy))));
                float32x4_t dvy_dz = vmulq_f32(
                    vidz,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vld1q_f32(vy + id + sz), vy0)),
                        vd2,
                        vsubq_f32(vld1q_f32(vy + id + 2u * sz),
                                  vld1q_f32(vy + id - sz))));

                float32x4_t vz0 = vld1q_f32(vz + id);
                float32x4_t dvz_dx = vmulq_f32(
                    vidx,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vld1q_f32(vz + id + 1u), vz0)),
                        vd2,
                        vsubq_f32(vld1q_f32(vz + id + 2u),
                                  vld1q_f32(vz + id - 1u))));
                float32x4_t dvz_dy = vmulq_f32(
                    vidy,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vld1q_f32(vz + id + sy), vz0)),
                        vd2,
                        vsubq_f32(vld1q_f32(vz + id + 2u * sy),
                                  vld1q_f32(vz + id - sy))));
                float32x4_t dvz_dz = vmulq_f32(
                    vidz,
                    vfmaq_f32(
                        vmulq_f32(vd1, vsubq_f32(vz0, vld1q_f32(vz + id - sz))),
                        vd2,
                        vsubq_f32(vld1q_f32(vz + id + sz),
                                  vld1q_f32(vz + id - 2u * sz))));

                float32x4_t l0 = vld1q_f32(lam + id);
                float32x4_t m0 = vld1q_f32(mu + id);
                float32x4_t l2m = vfmaq_f32(l0, vtwo, m0);
                vst1q_f32(sxx + id,
                          vfmaq_f32(vld1q_f32(sxx + id), vdt,
                                    vfmaq_f32(vmulq_f32(l2m, dvx_dx), l0,
                                              vaddq_f32(dvy_dy, dvz_dz))));
                vst1q_f32(syy + id,
                          vfmaq_f32(vld1q_f32(syy + id), vdt,
                                    vfmaq_f32(vmulq_f32(l2m, dvy_dy), l0,
                                              vaddq_f32(dvx_dx, dvz_dz))));
                vst1q_f32(szz + id,
                          vfmaq_f32(vld1q_f32(szz + id), vdt,
                                    vfmaq_f32(vmulq_f32(l2m, dvz_dz), l0,
                                              vaddq_f32(dvx_dx, dvy_dy))));

                float gxy[4], gxz[4], gyz[4];
                vst1q_f32(gxy, vaddq_f32(dvx_dy, dvy_dx));
                vst1q_f32(gxz, vaddq_f32(dvx_dz, dvz_dx));
                vst1q_f32(gyz, vaddq_f32(dvy_dz, dvz_dy));
                for (uint32_t k = 0u; k < 4u; k++) {
                    size_t i = id + k;
                    float ma = mu[i], mx = mu[i + 1u], my = mu[i + sy],
                          mxy = mu[i + sy + 1u], mz = mu[i + sz],
                          mxz = mu[i + sz + 1u], myz = mu[i + sz + sy];
                    sxy[i] += dt * harmonic4_safe(ma, mx, my, mxy) * gxy[k];
                    sxz[i] += dt * harmonic4_safe(ma, mx, mz, mxz) * gxz[k];
                    syz[i] += dt * harmonic4_safe(ma, my, mz, myz) * gyz[k];
                }
            }

            for (; x < nx; x++) {
                size_t id = row + x;
                float dvx_dx =
                    stag4_bwd_1d(vx + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;
                float dvy_dx =
                    stag4_fwd_1d(vy + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;
                float dvz_dx =
                    stag4_fwd_1d(vz + row, 1, (int32_t)x, (int32_t)nx) * inv_dx;
                float dvx_dy =
                    stag4_fwd_1d(vx + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;
                float dvy_dy =
                    stag4_bwd_1d(vy + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;
                float dvz_dy =
                    stag4_fwd_1d(vz + (size_t)z * sz + x, (ptrdiff_t)sy,
                                 (int32_t)y, (int32_t)ny) *
                    inv_dy;
                float dvx_dz =
                    stag4_fwd_1d(vx + (size_t)y * sy + x, (ptrdiff_t)sz,
                                 (int32_t)z, (int32_t)nz) *
                    inv_dz;
                float dvy_dz =
                    stag4_fwd_1d(vy + (size_t)y * sy + x, (ptrdiff_t)sz,
                                 (int32_t)z, (int32_t)nz) *
                    inv_dz;
                float dvz_dz =
                    stag4_bwd_1d(vz + (size_t)y * sy + x, (ptrdiff_t)sz,
                                 (int32_t)z, (int32_t)nz) *
                    inv_dz;
                if (has_cpml && px > 0u && x >= nx - px) {
                    const size_t w = (size_t)2u * px;
                    uint32_t slot = px + (x - (nx - px));
                    size_t off = ((size_t)z * ny + y) * w + slot;
                    float *p3 = cpml + L->x_off + 3u * L->x_plane + off;
                    float *p4 = p3 + L->x_plane;
                    float *p5 = p4 + L->x_plane;
                    const float *bh = C->cx, *ch = C->cx + w;
                    const float *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                    *p3 = be[slot] * (*p3) + ce[slot] * dvx_dx;
                    *p4 = bh[slot] * (*p4) + ch[slot] * dvy_dx;
                    *p5 = bh[slot] * (*p5) + ch[slot] * dvz_dx;
                    dvx_dx += *p3;
                    dvy_dx += *p4;
                    dvz_dx += *p5;
                }
                float l0 = lam[id], m0 = mu[id], l2m = l0 + 2.0f * m0;
                sxx[id] += dt * (l2m * dvx_dx + l0 * (dvy_dy + dvz_dz));
                syy[id] += dt * (l2m * dvy_dy + l0 * (dvx_dx + dvz_dz));
                szz[id] += dt * (l2m * dvz_dz + l0 * (dvx_dx + dvy_dy));
                uint32_t xp = (x + 1u < nx) ? (x + 1u) : x;
                uint32_t yp = (y + 1u < ny) ? (y + 1u) : y;
                uint32_t zp = (z + 1u < nz) ? (z + 1u) : z;
                float m_x = mu[(size_t)z * sz + (size_t)y * sy + xp];
                float m_y = mu[(size_t)z * sz + (size_t)yp * sy + x];
                float m_xy = mu[(size_t)z * sz + (size_t)yp * sy + xp];
                float m_z = mu[(size_t)zp * sz + (size_t)y * sy + x];
                float m_xz = mu[(size_t)zp * sz + (size_t)y * sy + xp];
                float m_yz = mu[(size_t)zp * sz + (size_t)yp * sy + x];
                sxy[id] += dt * harmonic4_safe(m0, m_x, m_y, m_xy) *
                           (dvx_dy + dvy_dx);
                sxz[id] += dt * harmonic4_safe(m0, m_x, m_z, m_xz) *
                           (dvx_dz + dvz_dx);
                syz[id] += dt * harmonic4_safe(m0, m_y, m_z, m_yz) *
                           (dvy_dz + dvz_dy);
            }
        }
    }
}

static void el_zjob_worker(void *ctx, uint32_t idx)
{
    const el_zjob *J = (const el_zjob *)ctx;
    uint32_t nz = J->desc->nz;
    uint32_t z0 = (uint32_t)((uint64_t)nz * idx / J->parts);
    uint32_t z1 = (uint32_t)((uint64_t)nz * (idx + 1u) / J->parts);
    if (z0 >= z1) return;
    if (J->is_stress) {
        el_stress_zrange(J->desc, J->media, J->vel, J->stress, J->cpml, J->L,
                         J->C, z0, z1);
    } else {
        el_vel_zrange(J->desc, J->media, J->vel, J->stress, J->cpml, J->L, J->C,
                      z0, z1);
    }
}

bm_status bm_cpu_geo_elastic_fdtd_f32(const bm_geo_elastic_desc *desc,
                                      const float *media, float *vel_io,
                                      float *stress_io,
                                      const float *src_wavelet,
                                      const uint32_t *rec_xyz,
                                      float *traces_out, float *cpml_state_io,
                                      const bm_geo_params *params,
                                      bm_geo_elastic_info *info)
{
    bm_status st = bm_geo_elastic_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_geo_params_check(params);
    if (st != BM_OK) return st;
    if (media == NULL || vel_io == NULL || stress_io == NULL) return BM_ERR_ARG;
    if (desc->n_rec > 0u && (rec_xyz == NULL || traces_out == NULL)) {
        return BM_ERR_ARG;
    }
    if (desc->n_rec == 0u && (rec_xyz != NULL || traces_out != NULL)) {
        return BM_ERR_ARG;
    }
    const int has_pml =
        (desc->pml_x > 0u || desc->pml_y > 0u || desc->pml_z > 0u);
    if (!has_pml && cpml_state_io != NULL) return BM_ERR_ARG;

    const size_t ncells = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t tr_bytes =
        (size_t)3u * desc->n_rec * desc->n_steps * sizeof(float);
    const size_t cpml_bytes =
        cpml_state_io != NULL ? bm_geo_elastic_cpml_bytes(desc) : 0u;
    ptr_range outs[4] = {
        {vel_io, 3u * ncells * sizeof(float)},
        {stress_io, 6u * ncells * sizeof(float)},
        {traces_out, tr_bytes},
        {cpml_state_io, cpml_bytes},
    };
    ptr_range ins[3] = {
        {media, 3u * ncells * sizeof(float)},
        {src_wavelet,
         src_wavelet ? (size_t)desc->n_steps * sizeof(float) : 0u},
        {rec_xyz, rec_xyz ? (size_t)desc->n_rec * 3u * sizeof(uint32_t) : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    // Validate all inputs (NONFINITE strictly outranks RANGE).
    uint32_t err = 0u;
    const float *lam = media;
    const float *mu = media + ncells;
    const float *buoy = media + 2u * ncells;
    for (size_t i = 0u; i < ncells; i++) {
        float l = lam[i], m = mu[i], b = buoy[i];
        if (!isfinite(l) || !isfinite(m) || !isfinite(b)) {
            err |= GEO_ERR_NF;
            break;
        }
        float l2m = l + 2.0f * m;
        if (l < 0.0f || m < 0.0f || b <= 0.0f || l2m <= 0.0f ||
            !isfinite(l2m)) {
            err |= GEO_ERR_RANGE;
        }
    }
    err |= validate_f32_finite(vel_io, 3u * ncells);
    err |= validate_f32_finite(stress_io, 6u * ncells);
    if (src_wavelet != NULL) {
        err |= validate_f32_finite(src_wavelet, desc->n_steps);
        if (desc->src_x >= desc->nx || desc->src_y >= desc->ny ||
            desc->src_z >= desc->nz) {
            err |= GEO_ERR_RANGE;
        }
    }
    if (desc->n_rec > 0u) {
        err |= validate_xyz_u32(rec_xyz, desc->n_rec, desc->nx, desc->ny,
                                desc->nz);
    }
    bm_geo_cpml_layout L;
    bm_geo_cpml_compute_layout(desc->nx, desc->ny, desc->nz, desc->pml_x,
                               desc->pml_y, desc->pml_z, 6u, 1u, &L);
    if (has_pml && cpml_state_io != NULL) {
        err |= validate_f32_finite(cpml_state_io, L.shot_floats);
    }
    if (err != 0u) return err_to_status(err);

    bm_geo_cpml_1d C;
    memset(&C, 0, sizeof C);
    float *tmp_cpml = NULL;
    float *cpml = cpml_state_io;
    if (has_pml) {
        if (!bm_geo_cpml_build_1d(desc->pml_x, desc->pml_y, desc->pml_z,
                                  desc->dx, desc->dy, desc->dz, desc->dt,
                                  desc->vp_ref, desc->pml_r0,
                                  desc->pml_alpha_max, desc->pml_poly_m, 0,
                                  &C)) {
            return BM_ERR_MEMORY;
        }
        if (cpml == NULL) {
            tmp_cpml = (float *)calloc(L.shot_floats, sizeof(float));
            if (tmp_cpml == NULL) {
                bm_geo_cpml_free_1d(&C);
                return BM_ERR_MEMORY;
            }
            cpml = tmp_cpml;
        }
    }

    const size_t sy = (size_t)desc->nx;
    const size_t sz = (size_t)desc->nx * desc->ny;
    const float src_scale = desc->dt / (desc->dx * desc->dy * desc->dz);
    const size_t s_id =
        (size_t)desc->src_z * sz + (size_t)desc->src_y * sy + desc->src_x;
    uint32_t parts =
        resolve_threads(params ? params->threads : 0u, desc->nz, 2u);
    if (ncells < 4096u) parts = 1u;

    for (uint32_t t = 0u; t < desc->n_steps; t++) {
        if (parts > 1u) {
            el_zjob J = {desc, media, vel_io, stress_io, cpml, &L, &C, parts, 0};
            bm_sme_pool_run(el_zjob_worker, &J, parts);
        } else {
            el_vel_zrange(desc, media, vel_io, stress_io, cpml, &L, &C, 0u,
                          desc->nz);
        }
        if (src_wavelet != NULL && desc->src_kind != BM_GEO_SRC_EXPLOSIVE) {
            float b0 = buoy[s_id];
            float f = src_scale * src_wavelet[t];
            if (desc->src_kind == BM_GEO_SRC_FORCE_X) {
                float bx = 0.5f * (b0 + (desc->src_x + 1u < desc->nx
                                             ? buoy[s_id + 1u]
                                             : b0));
                vel_io[s_id] += bx * f;
            } else if (desc->src_kind == BM_GEO_SRC_FORCE_Y) {
                float by = 0.5f * (b0 + (desc->src_y + 1u < desc->ny
                                             ? buoy[s_id + sy]
                                             : b0));
                vel_io[ncells + s_id] += by * f;
            } else {
                float bz = 0.5f * (b0 + (desc->src_z + 1u < desc->nz
                                             ? buoy[s_id + sz]
                                             : b0));
                vel_io[2u * ncells + s_id] += bz * f;
            }
        }
        if (desc->n_rec > 0u) {
            const size_t tr_plane = (size_t)desc->n_rec * desc->n_steps;
            for (uint32_t r = 0u; r < desc->n_rec; r++) {
                size_t ri = (size_t)rec_xyz[3u * r + 2u] * sz +
                            (size_t)rec_xyz[3u * r + 1u] * sy +
                            (size_t)rec_xyz[3u * r];
                traces_out[(size_t)r * desc->n_steps + t] = vel_io[ri];
                traces_out[tr_plane + (size_t)r * desc->n_steps + t] =
                    vel_io[ncells + ri];
                traces_out[2u * tr_plane + (size_t)r * desc->n_steps + t] =
                    vel_io[2u * ncells + ri];
            }
        }
        if (parts > 1u) {
            el_zjob J = {desc, media, vel_io, stress_io, cpml, &L, &C, parts, 1};
            bm_sme_pool_run(el_zjob_worker, &J, parts);
        } else {
            el_stress_zrange(desc, media, vel_io, stress_io, cpml, &L, &C, 0u,
                             desc->nz);
        }
        if (src_wavelet != NULL && desc->src_kind == BM_GEO_SRC_EXPLOSIVE) {
            float m = src_scale * src_wavelet[t];
            stress_io[s_id] += m;
            stress_io[ncells + s_id] += m;
            if (!((desc->flags & BM_GEO_ELASTIC_FREE_SURFACE_TOP) != 0u &&
                  desc->src_z == 0u)) {
                stress_io[2u * ncells + s_id] += m;
            }
        }
    }

    free(tmp_cpml);
    bm_geo_cpml_free_1d(&C);

    double mv = 0.0, l2v = 0.0, ms = 0.0, l2s = 0.0;
    uint32_t out_err = scan_f32_stats(vel_io, 3u * ncells, &mv, &l2v);
    out_err |= scan_f32_stats(stress_io, 6u * ncells, &ms, &l2s);
    if (desc->n_rec > 0u) {
        out_err |= validate_f32_finite(traces_out,
                                       (size_t)3u * desc->n_rec * desc->n_steps);
    }
    if (has_pml && cpml_state_io != NULL) {
        out_err |= validate_f32_finite(cpml_state_io, L.shot_floats);
    }
    if (out_err != 0u) return err_to_status(out_err);
    if (info != NULL) {
        info->max_abs_vel = mv;
        info->max_abs_stress = ms;
        info->l2_energy = hypot(l2v, l2s);
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Boundary-Reconstructed Reverse-Time Migration (RTM) & FWI (CPU)
// ---------------------------------------------------------------------------

static void rtm_save_bnd(const bm_geo_rtm_desc *d,
                         const bm_geo_rtm_bnd_layout *B, const float *u,
                         float *bnd_step)
{
    if (B->step_floats == 0u) return;
    const size_t sy = (size_t)d->nx;
    const size_t sz = (size_t)d->nx * d->ny;
    if (B->hx > 0u) {
        float *dst = bnd_step + B->x_off;
        const size_t w = (size_t)2u * B->hx;
        for (uint32_t zi = 0u; zi < B->nz_i; zi++) {
            uint32_t z = B->pz + zi;
            for (uint32_t yi = 0u; yi < B->ny_i; yi++) {
                uint32_t y = B->py + yi;
                const float *row = u + (size_t)z * sz + (size_t)y * sy;
                float *dr = dst + ((size_t)zi * B->ny_i + yi) * w;
                for (uint32_t h = 0u; h < B->hx; h++) {
                    dr[h] = row[B->px - B->hx + h];
                    dr[B->hx + h] = row[d->nx - B->px + h];
                }
            }
        }
    }
    if (B->hy > 0u) {
        float *dst = bnd_step + B->y_off;
        const size_t h2 = (size_t)2u * B->hy;
        for (uint32_t zi = 0u; zi < B->nz_i; zi++) {
            uint32_t z = B->pz + zi;
            const float *uz = u + (size_t)z * sz;
            float *dz = dst + (size_t)zi * h2 * B->nx_i;
            for (uint32_t h = 0u; h < B->hy; h++) {
                memcpy(dz + (size_t)h * B->nx_i,
                       uz + (size_t)(B->py - B->hy + h) * sy + B->px,
                       (size_t)B->nx_i * sizeof(float));
                memcpy(dz + (size_t)(B->hy + h) * B->nx_i,
                       uz + (size_t)(d->ny - B->py + h) * sy + B->px,
                       (size_t)B->nx_i * sizeof(float));
            }
        }
    }
    if (B->hz > 0u) {
        float *dst = bnd_step + B->z_off;
        const size_t plane = (size_t)B->nx_i * B->ny_i;
        for (uint32_t h = 0u; h < B->hz; h++) {
            uint32_t zlo = B->pz - B->hz + h;
            uint32_t zhi = d->nz - B->pz + h;
            for (uint32_t yi = 0u; yi < B->ny_i; yi++) {
                uint32_t y = B->py + yi;
                memcpy(dst + (size_t)h * plane + (size_t)yi * B->nx_i,
                       u + (size_t)zlo * sz + (size_t)y * sy + B->px,
                       (size_t)B->nx_i * sizeof(float));
                memcpy(dst + (size_t)(B->hz + h) * plane + (size_t)yi * B->nx_i,
                       u + (size_t)zhi * sz + (size_t)y * sy + B->px,
                       (size_t)B->nx_i * sizeof(float));
            }
        }
    }
}

static void rtm_restore_bnd(const bm_geo_rtm_desc *d,
                            const bm_geo_rtm_bnd_layout *B,
                            const float *bnd_step, float *u)
{
    if (B->step_floats == 0u) return;
    const size_t sy = (size_t)d->nx;
    const size_t sz = (size_t)d->nx * d->ny;
    if (B->hx > 0u) {
        const float *src = bnd_step + B->x_off;
        const size_t w = (size_t)2u * B->hx;
        for (uint32_t zi = 0u; zi < B->nz_i; zi++) {
            uint32_t z = B->pz + zi;
            for (uint32_t yi = 0u; yi < B->ny_i; yi++) {
                uint32_t y = B->py + yi;
                float *row = u + (size_t)z * sz + (size_t)y * sy;
                const float *sr = src + ((size_t)zi * B->ny_i + yi) * w;
                for (uint32_t h = 0u; h < B->hx; h++) {
                    row[B->px - B->hx + h] = sr[h];
                    row[d->nx - B->px + h] = sr[B->hx + h];
                }
            }
        }
    }
    if (B->hy > 0u) {
        const float *src = bnd_step + B->y_off;
        const size_t h2 = (size_t)2u * B->hy;
        for (uint32_t zi = 0u; zi < B->nz_i; zi++) {
            uint32_t z = B->pz + zi;
            float *uz = u + (size_t)z * sz;
            const float *szp = src + (size_t)zi * h2 * B->nx_i;
            for (uint32_t h = 0u; h < B->hy; h++) {
                memcpy(uz + (size_t)(B->py - B->hy + h) * sy + B->px,
                       szp + (size_t)h * B->nx_i,
                       (size_t)B->nx_i * sizeof(float));
                memcpy(uz + (size_t)(d->ny - B->py + h) * sy + B->px,
                       szp + (size_t)(B->hy + h) * B->nx_i,
                       (size_t)B->nx_i * sizeof(float));
            }
        }
    }
    if (B->hz > 0u) {
        const float *src = bnd_step + B->z_off;
        const size_t plane = (size_t)B->nx_i * B->ny_i;
        for (uint32_t h = 0u; h < B->hz; h++) {
            uint32_t zlo = B->pz - B->hz + h;
            uint32_t zhi = d->nz - B->pz + h;
            for (uint32_t yi = 0u; yi < B->ny_i; yi++) {
                uint32_t y = B->py + yi;
                memcpy(u + (size_t)zlo * sz + (size_t)y * sy + B->px,
                       src + (size_t)h * plane + (size_t)yi * B->nx_i,
                       (size_t)B->nx_i * sizeof(float));
                memcpy(u + (size_t)zhi * sz + (size_t)y * sy + B->px,
                       src + (size_t)(B->hz + h) * plane +
                           (size_t)yi * B->nx_i,
                       (size_t)B->nx_i * sizeof(float));
            }
        }
    }
}

typedef struct rtm_corr_job {
    const bm_geo_rtm_desc *d;
    const float *vp;
    float *s_hi;
    const float *s_mid;
    const float *rec;
    float *img;
    float *illum;
    uint32_t parts;
    int do_reconstruct;
    int fwi_grad;
    float src_term;
    size_t src_id;
} rtm_corr_job;

static void rtm_corr_reconstruct_worker(void *ctx, uint32_t idx)
{
    const rtm_corr_job *J = (const rtm_corr_job *)ctx;
    const bm_geo_rtm_desc *d = J->d;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const uint32_t x0 = px, x1 = d->nx - px;
    const uint32_t y0 = py, y1 = d->ny - py;
    const uint32_t z_span = (d->nz - pz) - pz;
    const uint32_t z0 = pz + (uint32_t)((uint64_t)z_span * idx / J->parts);
    const uint32_t z1 =
        pz + (uint32_t)((uint64_t)z_span * (idx + 1u) / J->parts);
    if (z0 >= z1) return;

    const size_t sy = (size_t)d->nx;
    const size_t sz = (size_t)d->nx * d->ny;
    const float inv_dx2 = 1.0f / (d->dx * d->dx);
    const float inv_dy2 = 1.0f / (d->dy * d->dy);
    const float inv_dz2 = 1.0f / (d->dz * d->dz);
    const float dt2 = d->dt * d->dt;
    const float inv_dt2 = 1.0f / dt2;

    for (uint32_t z = z0; z < z1; z++) {
        for (uint32_t y = y0; y < y1; y++) {
            const size_t row = (size_t)z * sz + (size_t)y * sy;
            for (uint32_t x = x0; x < x1; x++) {
                size_t id = row + x;
                float sh = J->s_hi[id];
                float sm = J->s_mid[id];
                float rv = J->rec[id];
                float sl = 0.0f;
                if (J->do_reconstruct) {
                    float dxx = fd8_1d_safe(J->s_mid + row, 1, (int32_t)x,
                                            (int32_t)d->nx) *
                                inv_dx2;
                    float dyy = fd8_1d_safe(J->s_mid + (size_t)z * sz + x,
                                            (ptrdiff_t)sy, (int32_t)y,
                                            (int32_t)d->ny) *
                                inv_dy2;
                    float dzz = fd8_1d_safe(J->s_mid + (size_t)y * sy + x,
                                            (ptrdiff_t)sz, (int32_t)z,
                                            (int32_t)d->nz) *
                                inv_dz2;
                    float v = J->vp[id];
                    sl = 2.0f * sm - sh + (dt2 * v * v) * (dxx + dyy + dzz);
                    if (id == J->src_id) sl += J->src_term;
                }
                if (J->fwi_grad) {
                    float d2s = (sh - 2.0f * sm + sl) * inv_dt2;
                    J->img[id] -= d2s * rv;
                    if (J->illum != NULL) J->illum[id] += d2s * d2s;
                } else {
                    J->img[id] += sh * rv;
                    if (J->illum != NULL) J->illum[id] += sh * sh;
                }
                if (J->do_reconstruct) J->s_hi[id] = sl;
            }
        }
    }
}

bm_status bm_cpu_geo_rtm_f32(const bm_geo_rtm_desc *desc, const float *vp,
                             const float *src_wavelet, const uint32_t *rec_xyz,
                             const float *rec_data, float *image_out,
                             float *illum_out, const bm_geo_params *params,
                             bm_geo_rtm_info *info)
{
    bm_status st = bm_geo_rtm_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_geo_params_check(params);
    if (st != BM_OK) return st;
    if (vp == NULL || src_wavelet == NULL || rec_xyz == NULL ||
        rec_data == NULL || image_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ncells = (size_t)desc->nx * desc->ny * desc->nz;
    ptr_range outs[2] = {
        {image_out, ncells * sizeof(float)},
        {illum_out, illum_out ? ncells * sizeof(float) : 0u},
    };
    ptr_range ins[4] = {
        {vp, ncells * sizeof(float)},
        {src_wavelet, (size_t)desc->n_steps * sizeof(float)},
        {rec_xyz, (size_t)desc->n_rec * 3u * sizeof(uint32_t)},
        {rec_data, (size_t)desc->n_rec * desc->n_steps * sizeof(float)},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

    const float dt2 = desc->dt * desc->dt;
    uint32_t err = validate_vp(vp, ncells, dt2);
    err |= validate_f32_finite(src_wavelet, desc->n_steps);
    err |= validate_f32_finite(rec_data, (size_t)desc->n_rec * desc->n_steps);
    err |= validate_xyz_u32(rec_xyz, desc->n_rec, desc->nx, desc->ny, desc->nz);
    if (err != 0u) return err_to_status(err);

    const int has_pml =
        (desc->pml_x > 0u || desc->pml_y > 0u || desc->pml_z > 0u);
    bm_geo_cpml_layout L;
    bm_geo_cpml_compute_layout(desc->nx, desc->ny, desc->nz, desc->pml_x,
                               desc->pml_y, desc->pml_z, 2u, 1u, &L);
    bm_geo_rtm_bnd_layout B;
    bm_geo_rtm_compute_bnd_layout(desc, &B);
    bm_geo_cpml_1d C;
    memset(&C, 0, sizeof C);
    if (has_pml) {
        if (!bm_geo_cpml_build_1d(desc->pml_x, desc->pml_y, desc->pml_z,
                                  desc->dx, desc->dy, desc->dz, desc->dt,
                                  desc->vp_ref, desc->pml_r0,
                                  desc->pml_alpha_max, desc->pml_poly_m, 1,
                                  &C)) {
            return BM_ERR_MEMORY;
        }
    }

    float *s_prev = (float *)calloc(ncells, sizeof(float));
    float *s_curr = (float *)calloc(ncells, sizeof(float));
    float *r_prev = (float *)calloc(ncells, sizeof(float));
    float *r_curr = (float *)calloc(ncells, sizeof(float));
    float *cpml_buf =
        has_pml ? (float *)calloc(L.shot_floats, sizeof(float)) : NULL;
    float *bnd_buf =
        (has_pml && B.total_bytes > 0u)
            ? (float *)calloc(B.step_floats * desc->n_steps, sizeof(float))
            : NULL;
    const int need_illum =
        ((desc->flags & BM_GEO_RTM_UNNORMALIZED) == 0u || illum_out != NULL ||
         info != NULL);
    float *illum_tmp =
        (need_illum && illum_out == NULL)
            ? (float *)calloc(ncells, sizeof(float))
            : NULL;
    float *illum_ptr = illum_out != NULL ? illum_out : illum_tmp;

    if (s_prev == NULL || s_curr == NULL || r_prev == NULL || r_curr == NULL ||
        (has_pml && cpml_buf == NULL) ||
        (has_pml && B.total_bytes > 0u && bnd_buf == NULL) ||
        (need_illum && illum_ptr == NULL)) {
        free(s_prev);
        free(s_curr);
        free(r_prev);
        free(r_curr);
        free(cpml_buf);
        free(bnd_buf);
        free(illum_tmp);
        bm_geo_cpml_free_1d(&C);
        return BM_ERR_MEMORY;
    }

    memset(image_out, 0, ncells * sizeof(float));
    if (illum_out != NULL) memset(illum_out, 0, ncells * sizeof(float));

    const size_t sy = (size_t)desc->nx;
    const size_t sz = (size_t)desc->nx * desc->ny;
    const float inv_dx = 1.0f / desc->dx;
    const float inv_dy = 1.0f / desc->dy;
    const float inv_dz = 1.0f / desc->dz;
    const float src_scale = dt2 / (desc->dx * desc->dy * desc->dz);
    const size_t src_id =
        (size_t)desc->src_z * sz + (size_t)desc->src_y * sy + desc->src_x;
    uint32_t parts =
        resolve_threads(params ? params->threads : 0u, desc->nz, 2u);
    if (ncells < 4096u) parts = 1u;

    // 1. Forward source propagation saving compact 4-cell boundary strips.
    float *sc = s_curr, *sp = s_prev;
    for (uint32_t k = 0u; k < desc->n_steps; k++) {
        if (has_pml && bnd_buf != NULL && k > 0u) {
            rtm_save_bnd(desc, &B, sc, bnd_buf + (size_t)k * B.step_floats);
        }
        if (has_pml) {
            if (parts > 1u) {
                ac_zjob J = {desc->nx, desc->ny, desc->nz, inv_dx,   inv_dy,
                             inv_dz,   dt2,      vp,       sc,       sp,
                             &L,       &C,       cpml_buf, 0u,       desc->nz,
                             parts,    1};
                bm_sme_pool_run(ac_zjob_worker, &J, parts);
            } else {
                ac_cpml_update_psi_shot(desc->nx, desc->ny, desc->nz, &L, &C,
                                        inv_dx, inv_dy, inv_dz, sc, cpml_buf,
                                        0u, desc->nz);
            }
        }
        if (parts > 1u) {
            ac_zjob J = {desc->nx, desc->ny, desc->nz, inv_dx,   inv_dy,
                         inv_dz,   dt2,      vp,       sc,       sp,
                         &L,       &C,       cpml_buf, 0u,       desc->nz,
                         parts,    0};
            bm_sme_pool_run(ac_zjob_worker, &J, parts);
        } else {
            ac_step_zrange_shot(desc->nx, desc->ny, desc->nz, inv_dx, inv_dy,
                                inv_dz, dt2, vp, sc, sp, &L, &C, cpml_buf, 0u,
                                desc->nz);
        }
        sp[src_id] += src_scale * src_wavelet[k];
        float *tmp = sc;
        sc = sp;
        sp = tmp;
    }

    // 2. Backward receiver adjoint propagation + reverse source reconstruction.
    if (has_pml) memset(cpml_buf, 0, L.shot_floats * sizeof(float));
    float *rc = r_curr, *rp = r_prev;
    float *s_hi = sc, *s_mid = sp;
    const int fwi_grad = (desc->flags & BM_GEO_RTM_FWI_GRAD) != 0u;
    const uint32_t z_int_span = desc->nz - 2u * desc->pml_z;
    uint32_t corr_parts =
        resolve_threads(params ? params->threads : 0u, z_int_span, 2u);
    if (ncells < 4096u) corr_parts = 1u;

    for (uint32_t rev = 0u; rev < desc->n_steps; rev++) {
        uint32_t k = desc->n_steps - 1u - rev;
        if (has_pml) {
            if (parts > 1u) {
                ac_zjob J = {desc->nx, desc->ny, desc->nz, inv_dx,   inv_dy,
                             inv_dz,   dt2,      vp,       rc,       rp,
                             &L,       &C,       cpml_buf, 0u,       desc->nz,
                             parts,    1};
                bm_sme_pool_run(ac_zjob_worker, &J, parts);
            } else {
                ac_cpml_update_psi_shot(desc->nx, desc->ny, desc->nz, &L, &C,
                                        inv_dx, inv_dy, inv_dz, rc, cpml_buf,
                                        0u, desc->nz);
            }
        }
        if (parts > 1u) {
            ac_zjob J = {desc->nx, desc->ny, desc->nz, inv_dx,   inv_dy,
                         inv_dz,   dt2,      vp,       rc,       rp,
                         &L,       &C,       cpml_buf, 0u,       desc->nz,
                         parts,    0};
            bm_sme_pool_run(ac_zjob_worker, &J, parts);
        } else {
            ac_step_zrange_shot(desc->nx, desc->ny, desc->nz, inv_dx, inv_dy,
                                inv_dz, dt2, vp, rc, rp, &L, &C, cpml_buf, 0u,
                                desc->nz);
        }
        for (uint32_t r = 0u; r < desc->n_rec; r++) {
            size_t ri = (size_t)rec_xyz[3u * r + 2u] * sz +
                        (size_t)rec_xyz[3u * r + 1u] * sy +
                        (size_t)rec_xyz[3u * r];
            float v = vp[ri];
            rp[ri] += (dt2 * v * v) * rec_data[(size_t)r * desc->n_steps + k];
        }

        const int do_rec = (k > 0u);
        if (do_rec && has_pml && bnd_buf != NULL) {
            rtm_restore_bnd(desc, &B, bnd_buf + (size_t)k * B.step_floats,
                            s_mid);
        }
        rtm_corr_job CJ = {desc,
                           vp,
                           s_hi,
                           s_mid,
                           rp,
                           image_out,
                           illum_ptr,
                           corr_parts,
                           do_rec,
                           fwi_grad,
                           src_scale * src_wavelet[k],
                           src_id};
        if (corr_parts > 1u) {
            bm_sme_pool_run(rtm_corr_reconstruct_worker, &CJ, corr_parts);
        } else {
            rtm_corr_reconstruct_worker(&CJ, 0u);
        }

        float *rtmp = rc;
        rc = rp;
        rp = rtmp;
        if (do_rec) {
            float *stmp = s_hi;
            s_hi = s_mid;
            s_mid = stmp;
        }
    }

    if ((desc->flags & BM_GEO_RTM_UNNORMALIZED) == 0u) {
        const float eps = desc->illum_eps > 0.0f ? desc->illum_eps : 1.0e-6f;
        const uint32_t px = desc->pml_x, py = desc->pml_y, pz = desc->pml_z;
        for (uint32_t z = pz; z < desc->nz - pz; z++) {
            for (uint32_t y = py; y < desc->ny - py; y++) {
                size_t row = (size_t)z * sz + (size_t)y * sy;
                for (uint32_t x = px; x < desc->nx - px; x++) {
                    size_t id = row + x;
                    image_out[id] /= (illum_ptr[id] + eps);
                }
            }
        }
    }

    double mx_i = 0.0, l2_i = 0.0, mx_il = 0.0;
    uint32_t out_err = scan_f32_stats(image_out, ncells, &mx_i, &l2_i);
    if (illum_ptr != NULL) {
        out_err |= scan_f32_stats(illum_ptr, ncells, &mx_il, NULL);
    }

    free(s_prev);
    free(s_curr);
    free(r_prev);
    free(r_curr);
    free(cpml_buf);
    free(bnd_buf);
    free(illum_tmp);
    bm_geo_cpml_free_1d(&C);

    if (out_err != 0u) return err_to_status(out_err);
    if (info != NULL) {
        info->max_abs_image = mx_i;
        info->l2_image = l2_i;
        info->max_illum = mx_il;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: 3D Upwind Godunov Eikonal Fast-Sweeping Solver (CPU)
// ---------------------------------------------------------------------------

static inline float eikonal_godunov_update(float ax, float ay, float az,
                                           float dx, float dy, float dz,
                                           float wx, float wy, float wz,
                                           float s)
{
    float a0 = ax, a1 = ay, a2 = az;
    float h0 = dx, h1 = dy, h2 = dz;
    float w0 = wx, w1 = wy, w2 = wz;
    if (a0 > a1) {
        float t = a0; a0 = a1; a1 = t;
        t = h0; h0 = h1; h1 = t;
        t = w0; w0 = w1; w1 = t;
    }
    if (a1 > a2) {
        float t = a1; a1 = a2; a2 = t;
        t = h1; h1 = h2; h2 = t;
        t = w1; w1 = w2; w2 = t;
    }
    if (a0 > a1) {
        float t = a0; a0 = a1; a1 = t;
        t = h0; h0 = h1; h1 = t;
        t = w0; w0 = w1; w1 = t;
    }
    if (a0 >= GEO_EIK_INF * 0.5f) return GEO_EIK_INF;

    // 1D candidate.
    float t_bar = a0 + s * h0;
    if (t_bar <= a1) return t_bar;

    // 2D candidate (shifted by a0 for cancellation-free discriminant).
    float d1 = a1 - a0;
    float s2 = s * s;
    float A2 = w0 + w1;
    float disc2 = A2 * s2 - w0 * w1 * d1 * d1;
    if (disc2 < 0.0f) disc2 = 0.0f;
    t_bar = a0 + (w1 * d1 + sqrtf(disc2)) / A2;
    if (t_bar <= a2) return t_bar;

    // 3D candidate.
    float d2 = a2 - a0;
    float d21 = d2 - d1;
    float A3 = A2 + w2;
    float B3 = w1 * d1 + w2 * d2;
    float disc3 = A3 * s2 - w0 * w1 * d1 * d1 - w0 * w2 * d2 * d2 -
                  w1 * w2 * d21 * d21;
    if (disc3 < 0.0f) disc3 = 0.0f;
    return a0 + (B3 + sqrtf(disc3)) / A3;
}

typedef struct eik_block {
    uint32_t bx, by, bz;
} eik_block;

typedef struct eik_plane_job {
    const bm_geo_eikonal_desc *d;
    const float *slowness;
    const uint8_t *pinned;
    float *T;
    const eik_block *blocks;
    uint32_t n_blocks;
    uint32_t blk_sz;
    int sx, sy_dir, sz_dir;
    float wx, wy, wz;
    uint32_t parts;
    _Atomic uint32_t max_delta_bits;
} eik_plane_job;

static inline void atomic_max_f32_nonneg(_Atomic uint32_t *dst, float v)
{
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof bits);
    uint32_t cur = atomic_load_explicit(dst, memory_order_relaxed);
    while (bits > cur &&
           !atomic_compare_exchange_weak_explicit(
               dst, &cur, bits, memory_order_relaxed, memory_order_relaxed)) {
    }
}

static void eik_sweep_block(const bm_geo_eikonal_desc *d, const float *slow,
                            const uint8_t *pinned, float *T, uint32_t bx,
                            uint32_t by, uint32_t bz, uint32_t blk_sz, int sx,
                            int sy_dir, int sz_dir, float wx, float wy,
                            float wz, float *max_delta_out)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t sy = (size_t)nx;
    const size_t sz = (size_t)nx * ny;
    uint32_t x0 = bx * blk_sz, x1 = x0 + blk_sz;
    uint32_t y0 = by * blk_sz, y1 = y0 + blk_sz;
    uint32_t z0 = bz * blk_sz, z1 = z0 + blk_sz;
    if (x1 > nx) x1 = nx;
    if (y1 > ny) y1 = ny;
    if (z1 > nz) z1 = nz;

    int32_t zs = sz_dir > 0 ? (int32_t)z0 : (int32_t)z1 - 1;
    int32_t ze = sz_dir > 0 ? (int32_t)z1 : (int32_t)z0 - 1;
    int32_t ys = sy_dir > 0 ? (int32_t)y0 : (int32_t)y1 - 1;
    int32_t ye = sy_dir > 0 ? (int32_t)y1 : (int32_t)y0 - 1;
    int32_t xs = sx > 0 ? (int32_t)x0 : (int32_t)x1 - 1;
    int32_t xe = sx > 0 ? (int32_t)x1 : (int32_t)x0 - 1;

    float md = 0.0f;
    for (int32_t z = zs; z != ze; z += sz_dir) {
        for (int32_t y = ys; y != ye; y += sy_dir) {
            size_t row = (size_t)z * sz + (size_t)y * sy;
            for (int32_t x = xs; x != xe; x += sx) {
                size_t id = row + (size_t)x;
                if (pinned[id]) continue;
                float tx0 = (x > 0) ? T[id - 1u] : GEO_EIK_INF;
                float tx1 = ((uint32_t)x + 1u < nx) ? T[id + 1u] : GEO_EIK_INF;
                float ty0 = (y > 0) ? T[id - sy] : GEO_EIK_INF;
                float ty1 = ((uint32_t)y + 1u < ny) ? T[id + sy] : GEO_EIK_INF;
                float tz0 = (z > 0) ? T[id - sz] : GEO_EIK_INF;
                float tz1 = ((uint32_t)z + 1u < nz) ? T[id + sz] : GEO_EIK_INF;
                float ax = tx0 < tx1 ? tx0 : tx1;
                float ay = ty0 < ty1 ? ty0 : ty1;
                float az = tz0 < tz1 ? tz0 : tz1;
                float t_new = eikonal_godunov_update(ax, ay, az, d->dx, d->dy,
                                                     d->dz, wx, wy, wz, slow[id]);
                float t_old = T[id];
                if (t_new < t_old) {
                    float diff = t_old - t_new;
                    T[id] = t_new;
                    if (t_old < GEO_EIK_INF * 0.5f) {
                        if (diff > md) md = diff;
                    } else {
                        md = GEO_EIK_INF;
                    }
                }
            }
        }
    }
    if (md > *max_delta_out) *max_delta_out = md;
}

static void eik_plane_worker(void *ctx, uint32_t idx)
{
    eik_plane_job *J = (eik_plane_job *)ctx;
    uint32_t b0 = (uint32_t)((uint64_t)J->n_blocks * idx / J->parts);
    uint32_t b1 = (uint32_t)((uint64_t)J->n_blocks * (idx + 1u) / J->parts);
    float md = 0.0f;
    for (uint32_t i = b0; i < b1; i++) {
        eik_sweep_block(J->d, J->slowness, J->pinned, J->T, J->blocks[i].bx,
                        J->blocks[i].by, J->blocks[i].bz, J->blk_sz, J->sx,
                        J->sy_dir, J->sz_dir, J->wx, J->wy, J->wz, &md);
    }
    if (md > 0.0f) atomic_max_f32_nonneg(&J->max_delta_bits, md);
}

bm_status bm_cpu_geo_eikonal3d_f32(const bm_geo_eikonal_desc *desc,
                                   const float *slowness,
                                   const uint32_t *src_xyz,
                                   const float *src_t0, float *time_out,
                                   const bm_geo_params *params,
                                   bm_geo_eikonal_info *info)
{
    bm_status st = bm_geo_eikonal_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_geo_params_check(params);
    if (st != BM_OK) return st;
    if (slowness == NULL || src_xyz == NULL || time_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ncells = (size_t)desc->nx * desc->ny * desc->nz;
    ptr_range outs[1] = {{time_out, ncells * sizeof(float)}};
    ptr_range ins[3] = {
        {slowness, ncells * sizeof(float)},
        {src_xyz, (size_t)desc->n_src * 3u * sizeof(uint32_t)},
        {src_t0, src_t0 ? (size_t)desc->n_src * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 1u, ins, 3u)) return BM_ERR_ARG;

    // Validate slowness, sources, and src_t0 (NONFINITE strictly outranks RANGE).
    uint32_t err = 0u;
    for (size_t i = 0u; i < ncells; i++) {
        float s = slowness[i];
        if (!isfinite(s)) {
            err |= GEO_ERR_NF;
            break;
        }
        if (s <= 0.0f || !isfinite(s * s)) err |= GEO_ERR_RANGE;
    }
    err |= validate_xyz_u32(src_xyz, desc->n_src, desc->nx, desc->ny, desc->nz);
    if (src_t0 != NULL) {
        for (uint32_t i = 0u; i < desc->n_src; i++) {
            float t0 = src_t0[i];
            if (!isfinite(t0)) {
                err |= GEO_ERR_NF;
                break;
            }
            if (t0 < 0.0f) err |= GEO_ERR_RANGE;
        }
    }
    if (err != 0u) return err_to_status(err);

    uint8_t *pinned = (uint8_t *)calloc(ncells, sizeof(uint8_t));
    if (pinned == NULL) return BM_ERR_MEMORY;
    for (size_t i = 0u; i < ncells; i++) time_out[i] = GEO_EIK_INF;

    const size_t sy = (size_t)desc->nx;
    const size_t sz = (size_t)desc->nx * desc->ny;
    const int init_nb = (desc->flags & BM_GEO_EIKONAL_INIT_NEIGHBORHOOD) != 0u;
    for (uint32_t s = 0u; s < desc->n_src; s++) {
        uint32_t sx = src_xyz[3u * s];
        uint32_t sy_c = src_xyz[3u * s + 1u];
        uint32_t sz_c = src_xyz[3u * s + 2u];
        float t0 = src_t0 != NULL ? src_t0[s] : 0.0f;
        size_t sid = (size_t)sz_c * sz + (size_t)sy_c * sy + sx;
        if (t0 < time_out[sid]) time_out[sid] = t0;
        pinned[sid] = 1u;
        if (init_nb) {
            float s_src = slowness[sid];
            int32_t z0 = sz_c > 0u ? (int32_t)sz_c - 1 : 0;
            int32_t z1 = sz_c + 1u < desc->nz ? (int32_t)sz_c + 1 : (int32_t)sz_c;
            int32_t y0 = sy_c > 0u ? (int32_t)sy_c - 1 : 0;
            int32_t y1 = sy_c + 1u < desc->ny ? (int32_t)sy_c + 1 : (int32_t)sy_c;
            int32_t x0 = sx > 0u ? (int32_t)sx - 1 : 0;
            int32_t x1 = sx + 1u < desc->nx ? (int32_t)sx + 1 : (int32_t)sx;
            for (int32_t z = z0; z <= z1; z++) {
                float dz_v = (float)(z - (int32_t)sz_c) * desc->dz;
                for (int32_t y = y0; y <= y1; y++) {
                    float dy_v = (float)(y - (int32_t)sy_c) * desc->dy;
                    for (int32_t x = x0; x <= x1; x++) {
                        if (x == (int32_t)sx && y == (int32_t)sy_c &&
                            z == (int32_t)sz_c) {
                            continue;
                        }
                        float dx_v = (float)(x - (int32_t)sx) * desc->dx;
                        float r = sqrtf(dx_v * dx_v + dy_v * dy_v + dz_v * dz_v);
                        size_t nid = (size_t)z * sz + (size_t)y * sy + (size_t)x;
                        float tn = t0 + r * 0.5f * (s_src + slowness[nid]);
                        if (tn < time_out[nid]) time_out[nid] = tn;
                        pinned[nid] = 1u;
                    }
                }
            }
        }
    }

    const float wx = 1.0f / (desc->dx * desc->dx);
    const float wy = 1.0f / (desc->dy * desc->dy);
    const float wz = 1.0f / (desc->dz * desc->dz);
    const float tol = desc->tol > 0.0f ? desc->tol : 1.0e-5f;
    const uint32_t max_it = desc->max_iters > 0u ? desc->max_iters : 16u;
    const uint32_t max_t =
        resolve_threads(params ? params->threads : 0u, ncells, 4096u);

    const uint32_t blk_sz = 16u;
    const uint32_t nbx = (desc->nx + blk_sz - 1u) / blk_sz;
    const uint32_t nby = (desc->ny + blk_sz - 1u) / blk_sz;
    const uint32_t nbz = (desc->nz + blk_sz - 1u) / blk_sz;
    const size_t nblk_tot = (size_t)nbx * nby * nbz;
    eik_block *blks = NULL;
    const int use_par = (max_t > 1u && ncells >= 32768u && nblk_tot >= 8u);
    if (use_par) {
        blks = (eik_block *)malloc(nblk_tot * sizeof(eik_block));
        if (blks == NULL) {
            free(pinned);
            return BM_ERR_MEMORY;
        }
    }

    static const int octs[8][3] = {
        {1, 1, 1},  {-1, 1, 1},  {1, -1, 1},  {-1, -1, 1},
        {1, 1, -1}, {-1, 1, -1}, {1, -1, -1}, {-1, -1, -1},
    };

    uint32_t iters = 0u;
    uint32_t converged = 0u;
    float final_delta = 0.0f;
    for (uint32_t it = 0u; it < max_it; it++) {
        float iter_delta = 0.0f;
        for (int o = 0; o < 8; o++) {
            int sx = octs[o][0], sy_d = octs[o][1], sz_d = octs[o][2];
            if (!use_par) {
                float md = 0.0f;
                uint32_t big = desc->nx;
                if (desc->ny > big) big = desc->ny;
                if (desc->nz > big) big = desc->nz;
                eik_sweep_block(desc, slowness, pinned, time_out, 0u, 0u, 0u,
                                big, sx, sy_d, sz_d, wx, wy, wz, &md);
                if (md > iter_delta) iter_delta = md;
            } else {
                uint32_t max_p = nbx + nby + nbz - 3u;
                for (uint32_t p = 0u; p <= max_p; p++) {
                    uint32_t cnt = 0u;
                    for (uint32_t bz_i = 0u; bz_i < nbz && bz_i <= p; bz_i++) {
                        uint32_t rem = p - bz_i;
                        uint32_t by_lo = rem >= nbx ? (rem - (nbx - 1u)) : 0u;
                        uint32_t by_hi = rem < nby ? rem : (nby - 1u);
                        for (uint32_t by_i = by_lo; by_i <= by_hi; by_i++) {
                            uint32_t bx_i = rem - by_i;
                            uint32_t bx = sx > 0 ? bx_i : (nbx - 1u - bx_i);
                            uint32_t by = sy_d > 0 ? by_i : (nby - 1u - by_i);
                            uint32_t bz = sz_d > 0 ? bz_i : (nbz - 1u - bz_i);
                            blks[cnt++] = (eik_block){bx, by, bz};
                        }
                    }
                    if (cnt == 0u) continue;
                    uint32_t parts = cnt < max_t ? cnt : max_t;
                    eik_plane_job J = {desc,   slowness, pinned, time_out,
                                       blks,   cnt,      blk_sz, sx,
                                       sy_d,   sz_d,     wx,     wy,
                                       wz,     parts,    0u};
                    if (parts > 1u) {
                        bm_sme_pool_run(eik_plane_worker, &J, parts);
                    } else {
                        eik_plane_worker(&J, 0u);
                    }
                    uint32_t bits = atomic_load_explicit(&J.max_delta_bits,
                                                         memory_order_relaxed);
                    float md = 0.0f;
                    memcpy(&md, &bits, sizeof md);
                    if (md > iter_delta) iter_delta = md;
                }
            }
        }
        iters = it + 1u;
        final_delta = iter_delta;
        if (iter_delta <= tol) {
            converged = 1u;
            break;
        }
    }

    free(blks);
    free(pinned);

    double mx_t = 0.0;
    uint32_t out_err = scan_f32_stats(time_out, ncells, &mx_t, NULL);
    if (out_err != 0u) return err_to_status(out_err);
    if (info != NULL) {
        info->max_time = mx_t;
        info->final_delta = (double)final_delta;
        info->iterations = iters;
        info->converged = converged;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: 3D Kirchhoff Pre-Stack Depth Migration (CPU 10-Core NEON)
// ---------------------------------------------------------------------------

static inline float kirchhoff_interp_scalar(const float *tr, uint32_t n_samp,
                                            float u, bm_geo_interp interp)
{
    uint32_t k = (uint32_t)floorf(u);
    if (k >= n_samp - 1u) k = n_samp - 2u;
    float f = u - (float)k;
    if (interp == BM_GEO_INTERP_LINEAR) {
        return (1.0f - f) * tr[k] + f * tr[k + 1u];
    }
    uint32_t km1 = k > 0u ? (k - 1u) : 0u;
    uint32_t kp1 = k + 1u;
    uint32_t kp2 = (k + 2u < n_samp) ? (k + 2u) : (n_samp - 1u);
    float f2 = f * f;
    float f3 = f2 * f;
    float w0 = -0.5f * f + f2 - 0.5f * f3;
    float w1 = 1.0f - 2.5f * f2 + 1.5f * f3;
    float w2 = 0.5f * f + 2.0f * f2 - 1.5f * f3;
    float w3 = -0.5f * f2 + 0.5f * f3;
    return w0 * tr[km1] + w1 * tr[k] + w2 * tr[kp1] + w3 * tr[kp2];
}

typedef struct kirch_zjob {
    const bm_geo_kirchhoff_desc *d;
    const float *traces;
    const float *src_pos;
    const float *rec_pos;
    const float *v_rms;
    const float *tt_tables;
    const uint32_t *trace_tt_idx;
    float *image_out;
    uint32_t z_start, z_end;
    uint32_t parts;
} kirch_zjob;

static void kirchhoff_zrange_worker(void *ctx, uint32_t idx)
{
    const kirch_zjob *J = (const kirch_zjob *)ctx;
    const bm_geo_kirchhoff_desc *d = J->d;
    const uint32_t span = J->z_end - J->z_start;
    const uint32_t z0 = J->z_start + (uint32_t)((uint64_t)span * idx / J->parts);
    const uint32_t z1 =
        J->z_start + (uint32_t)((uint64_t)span * (idx + 1u) / J->parts);
    if (z0 >= z1) return;

    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t ncells = (size_t)nx * ny * nz;
    const size_t sy = (size_t)nx;
    const size_t sz = (size_t)nx * ny;
    const uint32_t nt = d->n_traces;
    const uint32_t ns = d->n_samples;
    const float u_max = (float)(ns - 1u);
    const float inv_dt = 1.0f / d->dt;
    const float t0 = d->t0;
    const float r_min =
        d->r_min > 0.0f ? d->r_min
                        : fminf(d->dx, fminf(d->dy, d->dz));
    const float ap_max = d->aperture_max;
    const float ap_max2 = ap_max * ap_max;
    const float ap_tap = d->aperture_taper;
    const float ap_tap2 = ap_tap * ap_tap;
    const float inv_ap_span =
        (ap_max > ap_tap) ? ((float)GEO_PI / (ap_max - ap_tap)) : 0.0f;
    const int no_w = (d->flags & BM_GEO_KIRCHHOFF_NO_WEIGHTS) != 0u;
    const int use_tables = (d->tt_mode == BM_GEO_TT_TABLES);
    const float inv_v_const = (!use_tables && J->v_rms == NULL)
                                  ? (1.0f / d->v_const)
                                  : 0.0f;
    const float32x4_t v_rmin = vdupq_n_f32(r_min);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    const float32x4_t v_t0 = vdupq_n_f32(t0);
    const float32x4_t v_inv_dt = vdupq_n_f32(inv_dt);
    const float32x4_t v_dx_off = {0.0f, d->dx, 2.0f * d->dx, 3.0f * d->dx};

    for (uint32_t z = z0; z < z1; z++) {
        const float pz = d->oz + (float)z * d->dz;
        for (uint32_t y = 0u; y < ny; y++) {
            const float py = d->oy + (float)y * d->dy;
            const size_t row = (size_t)z * sz + (size_t)y * sy;
            uint32_t x = 0u;
            for (; x + 4u <= nx; x += 4u) {
                const size_t id = row + x;
                const float px0 = d->ox + (float)x * d->dx;
                const float32x4_t vpx = vaddq_f32(vdupq_n_f32(px0), v_dx_off);
                const float32x4_t vinv =
                    use_tables
                        ? v_zero
                        : (J->v_rms != NULL
                               ? vdivq_f32(vdupq_n_f32(1.0f),
                                           vld1q_f32(J->v_rms + id))
                               : vdupq_n_f32(inv_v_const));
                float32x4_t acc = v_zero;
                for (uint32_t m = 0u; m < nt; m++) {
                    const float sx = J->src_pos[3u * m];
                    const float sy_p = J->src_pos[3u * m + 1u];
                    const float sz_p = J->src_pos[3u * m + 2u];
                    const float rx = J->rec_pos[3u * m];
                    const float ry = J->rec_pos[3u * m + 1u];
                    const float rz = J->rec_pos[3u * m + 2u];

                    float32x4_t vtaper = vdupq_n_f32(1.0f);
                    if (ap_max > 0.0f) {
                        float mx = 0.5f * (sx + rx);
                        float my = 0.5f * (sy_p + ry);
                        float dmy = py - my;
                        float32x4_t dmx = vsubq_f32(vpx, vdupq_n_f32(mx));
                        float32x4_t h2 =
                            vfmaq_f32(vdupq_n_f32(dmy * dmy), dmx, dmx);
                        uint32x4_t in_ap = vcltq_f32(h2, vdupq_n_f32(ap_max2));
                        if (vmaxvq_u32(in_ap) == 0u) continue;
                        if (vminvq_u32(in_ap) == 0u ||
                            vmaxvq_u32(vcgtq_f32(h2, vdupq_n_f32(ap_tap2))) !=
                                0u) {
                            float h2a[4], ta[4];
                            vst1q_f32(h2a, h2);
                            for (int k = 0; k < 4; k++) {
                                if (!(h2a[k] < ap_max2)) {
                                    ta[k] = 0.0f;
                                } else if (h2a[k] <= ap_tap2) {
                                    ta[k] = 1.0f;
                                } else {
                                    float hm = sqrtf(h2a[k]);
                                    ta[k] = 0.5f *
                                            (1.0f + cosf((hm - ap_tap) *
                                                         inv_ap_span));
                                }
                            }
                            vtaper = vld1q_f32(ta);
                        }
                    }

                    float dys = py - sy_p, dzs = pz - sz_p;
                    float dyr = py - ry, dzr = pz - rz;
                    float32x4_t dxs = vsubq_f32(vpx, vdupq_n_f32(sx));
                    float32x4_t dxr = vsubq_f32(vpx, vdupq_n_f32(rx));
                    float32x4_t rs = vsqrtq_f32(
                        vfmaq_f32(vdupq_n_f32(dys * dys + dzs * dzs), dxs, dxs));
                    float32x4_t rr = vsqrtq_f32(
                        vfmaq_f32(vdupq_n_f32(dyr * dyr + dzr * dzr), dxr, dxr));

                    float32x4_t t_tot;
                    if (use_tables) {
                        size_t si = J->trace_tt_idx[2u * m];
                        size_t ri = J->trace_tt_idx[2u * m + 1u];
                        t_tot = vaddq_f32(vld1q_f32(J->tt_tables +
                                                    si * ncells + id),
                                          vld1q_f32(J->tt_tables +
                                                    ri * ncells + id));
                    } else {
                        t_tot = vmulq_f32(vaddq_f32(rs, rr), vinv);
                    }
                    float32x4_t vu = vmulq_f32(vsubq_f32(t_tot, v_t0), v_inv_dt);
                    uint32x4_t ok =
                        vandq_u32(vcgeq_f32(vu, v_zero),
                                  vcleq_f32(vu, vdupq_n_f32(u_max)));
                    if (vmaxvq_u32(ok) == 0u) continue;

                    float32x4_t vw = vtaper;
                    if (!no_w) {
                        float32x4_t rsc = vmaxq_f32(rs, v_rmin);
                        float32x4_t rrc = vmaxq_f32(rr, v_rmin);
                        float32x4_t dzsv = vdupq_n_f32(dzs > 0.0f ? dzs : 0.0f);
                        float32x4_t dzrv = vdupq_n_f32(dzr > 0.0f ? dzr : 0.0f);
                        float32x4_t obliq = vmulq_f32(
                            v_half,
                            vaddq_f32(vdivq_f32(dzsv, rsc),
                                      vdivq_f32(dzrv, rrc)));
                        vw = vdivq_f32(vmulq_f32(vtaper, obliq),
                                       vmulq_f32(rsc, rrc));
                    }
                    float ua[4], va[4];
                    vst1q_f32(ua, vu);
                    const float *tr = J->traces + (size_t)m * ns;
                    for (int k = 0; k < 4; k++) {
                        if (ua[k] >= 0.0f && ua[k] <= u_max) {
                            va[k] = kirchhoff_interp_scalar(tr, ns, ua[k],
                                                            d->interp);
                        } else {
                            va[k] = 0.0f;
                        }
                    }
                    acc = vfmaq_f32(acc, vw, vld1q_f32(va));
                }
                vst1q_f32(J->image_out + id, acc);
            }
            for (; x < nx; x++) {
                const size_t id = row + x;
                const float px = d->ox + (float)x * d->dx;
                const float inv_v =
                    use_tables
                        ? 0.0f
                        : (J->v_rms != NULL ? (1.0f / J->v_rms[id])
                                            : inv_v_const);
                float acc = 0.0f;
                for (uint32_t m = 0u; m < nt; m++) {
                    const float sx = J->src_pos[3u * m];
                    const float sy_p = J->src_pos[3u * m + 1u];
                    const float sz_p = J->src_pos[3u * m + 2u];
                    const float rx = J->rec_pos[3u * m];
                    const float ry = J->rec_pos[3u * m + 1u];
                    const float rz = J->rec_pos[3u * m + 2u];
                    float taper = 1.0f;
                    if (ap_max > 0.0f) {
                        float dmx = px - 0.5f * (sx + rx);
                        float dmy = py - 0.5f * (sy_p + ry);
                        float h2 = dmx * dmx + dmy * dmy;
                        if (!(h2 < ap_max2)) continue;
                        if (h2 > ap_tap2) {
                            float hm = sqrtf(h2);
                            taper = 0.5f *
                                    (1.0f + cosf((hm - ap_tap) * inv_ap_span));
                        }
                    }
                    float dxs = px - sx, dys = py - sy_p, dzs = pz - sz_p;
                    float dxr = px - rx, dyr = py - ry, dzr = pz - rz;
                    float rs = sqrtf(dxs * dxs + dys * dys + dzs * dzs);
                    float rr = sqrtf(dxr * dxr + dyr * dyr + dzr * dzr);
                    float t_tot;
                    if (use_tables) {
                        size_t si = J->trace_tt_idx[2u * m];
                        size_t ri = J->trace_tt_idx[2u * m + 1u];
                        t_tot = J->tt_tables[si * ncells + id] +
                                J->tt_tables[ri * ncells + id];
                    } else {
                        t_tot = (rs + rr) * inv_v;
                    }
                    float u = (t_tot - t0) * inv_dt;
                    if (!(u >= 0.0f && u <= u_max)) continue;
                    float w = taper;
                    if (!no_w) {
                        float rsc = rs > r_min ? rs : r_min;
                        float rrc = rr > r_min ? rr : r_min;
                        float obliq = 0.5f * ((dzs > 0.0f ? dzs : 0.0f) / rsc +
                                              (dzr > 0.0f ? dzr : 0.0f) / rrc);
                        w = taper * obliq / (rsc * rrc);
                    }
                    acc += w * kirchhoff_interp_scalar(
                                   J->traces + (size_t)m * ns, ns, u,
                                   d->interp);
                }
                J->image_out[id] = acc;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geo_kirchhoff_zrange_f32(const bm_geo_kirchhoff_desc *desc,
                                const float *traces, const float *src_pos,
                                const float *rec_pos, const float *v_rms,
                                const float *tt_tables,
                                const uint32_t *trace_tt_idx, float *image_out,
                                uint32_t z_start, uint32_t z_end,
                                uint32_t threads, int validate_shared,
                                double *max_abs_out, double *l2_out)
{
    if (z_start >= z_end) {
        if (max_abs_out) *max_abs_out = 0.0;
        if (l2_out) *l2_out = 0.0;
        return BM_OK;
    }
    const size_t ncells = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t plane = (size_t)desc->nx * desc->ny;
    const size_t z_off = (size_t)z_start * plane;
    const size_t z_cnt = (size_t)(z_end - z_start) * plane;

    // Validate all inputs (NONFINITE strictly outranks RANGE).
    uint32_t err = 0u;
    if (validate_shared) {
        err |= validate_f32_finite(traces,
                                   (size_t)desc->n_traces * desc->n_samples);
        err |= validate_f32_finite(src_pos, (size_t)desc->n_traces * 3u);
        err |= validate_f32_finite(rec_pos, (size_t)desc->n_traces * 3u);
    }
    if (desc->tt_mode == BM_GEO_TT_TABLES) {
        for (uint32_t m = 0u; m < desc->n_traces; m++) {
            if (trace_tt_idx[2u * m] >= desc->n_tt_tables ||
                trace_tt_idx[2u * m + 1u] >= desc->n_tt_tables) {
                err |= GEO_ERR_RANGE;
            }
        }
    }
    if (desc->tt_mode == BM_GEO_TT_STRAIGHT_RAY) {
        if (v_rms != NULL) {
            for (size_t i = 0u; i < z_cnt; i++) {
                float v = v_rms[z_off + i];
                if (!isfinite(v)) {
                    err |= GEO_ERR_NF;
                    break;
                }
                if (v <= 0.0f || !isfinite(1.0f / v)) err |= GEO_ERR_RANGE;
            }
        } else if (desc->v_const <= 0.0f || !isfinite(1.0f / desc->v_const)) {
            err |= GEO_ERR_RANGE;
        }
    } else {
        for (uint32_t t = 0u; t < desc->n_tt_tables; t++) {
            const float *tab = tt_tables + (size_t)t * ncells + z_off;
            for (size_t i = 0u; i < z_cnt; i++) {
                float v = tab[i];
                if (!isfinite(v)) {
                    err |= GEO_ERR_NF;
                    break;
                }
                if (v < 0.0f) err |= GEO_ERR_RANGE;
            }
            if ((err & GEO_ERR_NF) != 0u) break;
        }
    }
    if (err != 0u) return err_to_status(err);

    uint32_t parts = resolve_threads(threads, z_end - z_start, 1u);
    if ((size_t)(z_end - z_start) * plane * desc->n_traces < 16384u) parts = 1u;
    kirch_zjob J = {desc,     traces,       src_pos, rec_pos, v_rms, tt_tables,
                    trace_tt_idx, image_out, z_start, z_end,  parts};
    if (parts > 1u) {
        bm_sme_pool_run(kirchhoff_zrange_worker, &J, parts);
    } else {
        kirchhoff_zrange_worker(&J, 0u);
    }

    double mx = 0.0, l2 = 0.0;
    uint32_t out_err = scan_f32_stats(image_out + z_off, z_cnt, &mx, &l2);
    if (out_err != 0u) return err_to_status(out_err);
    if (max_abs_out) *max_abs_out = mx;
    if (l2_out) *l2_out = l2;
    return BM_OK;
}

bm_status bm_cpu_geo_kirchhoff_f32(const bm_geo_kirchhoff_desc *desc,
                                   const float *traces, const float *src_pos,
                                   const float *rec_pos, const float *v_rms,
                                   const float *tt_tables,
                                   const uint32_t *trace_tt_idx,
                                   float *image_out,
                                   const bm_geo_params *params,
                                   bm_geo_kirchhoff_info *info)
{
    bm_status st = bm_geo_kirchhoff_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_geo_params_check(params);
    if (st != BM_OK) return st;
    if (traces == NULL || src_pos == NULL || rec_pos == NULL ||
        image_out == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->tt_mode == BM_GEO_TT_STRAIGHT_RAY) {
        if (tt_tables != NULL || trace_tt_idx != NULL) return BM_ERR_ARG;
        if (v_rms == NULL &&
            (desc->v_const <= 0.0f || !isfinite(1.0f / desc->v_const))) {
            return BM_ERR_RANGE;
        }
    } else {
        if (v_rms != NULL || tt_tables == NULL || trace_tt_idx == NULL) {
            return BM_ERR_ARG;
        }
    }
    const size_t ncells = (size_t)desc->nx * desc->ny * desc->nz;
    ptr_range outs[1] = {{image_out, ncells * sizeof(float)}};
    ptr_range ins[6] = {
        {traces, (size_t)desc->n_traces * desc->n_samples * sizeof(float)},
        {src_pos, (size_t)desc->n_traces * 3u * sizeof(float)},
        {rec_pos, (size_t)desc->n_traces * 3u * sizeof(float)},
        {v_rms, v_rms ? ncells * sizeof(float) : 0u},
        {tt_tables,
         tt_tables ? (size_t)desc->n_tt_tables * ncells * sizeof(float) : 0u},
        {trace_tt_idx,
         trace_tt_idx ? (size_t)desc->n_traces * 2u * sizeof(uint32_t) : 0u},
    };
    if (check_ptr_overlaps(outs, 1u, ins, 6u)) return BM_ERR_ARG;

    double mx = 0.0, l2 = 0.0;
    st = bm_cpu_geo_kirchhoff_zrange_f32(
        desc, traces, src_pos, rec_pos, v_rms, tt_tables, trace_tt_idx,
        image_out, 0u, desc->nz, params ? params->threads : 0u, 1, &mx, &l2);
    if (st == BM_OK && info != NULL) {
        info->max_abs_image = mx;
        info->l2_image = l2;
        info->gpu_ns = 0.0;
    }
    return st;
}
