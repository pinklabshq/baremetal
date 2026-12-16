// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/em.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON 3D Yee Maxwell FDTD, Uniaxial CPML,
// Drude-Lorentz ADE dispersion, running DFT monitor, and Poynting flux engine.

#define EM_PI 3.14159265358979323846264338327950288
#define EM_MAX_BYTES ((size_t)4u << 30)
#define EM_CPU_SCRATCH_SLOTS 4u
#define EM_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)

static pthread_once_t g_em_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_em_pcores = 1u;

static void detect_em_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_EM_MAX_THREADS) {
        cores = BM_EM_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_em_pcores = cores;
}

static uint32_t em_pcores(void)
{
    pthread_once(&g_em_pcores_once, detect_em_pcores);
    return g_em_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? em_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
    }
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) {
            cap = 1u;
        }
        if ((uint64_t)n > cap) {
            n = (uint32_t)cap;
        }
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

// ---------------------------------------------------------------------------
// Bounded CPU Scratch Cache (<= 32 MiB Total, __attribute__((destructor)))
// ---------------------------------------------------------------------------

typedef struct em_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} em_scratch_slot;

static pthread_mutex_t g_em_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static em_scratch_slot g_em_scratch[EM_CPU_SCRATCH_SLOTS];
static size_t g_em_scratch_total_cap = 0u;

static void *em_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= EM_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_em_scratch_lock);
        for (uint32_t i = 0u; i < EM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_em_scratch[i].in_use && g_em_scratch[i].cap >= bytes) {
                g_em_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_em_scratch[i].ptr;
                pthread_mutex_unlock(&g_em_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < EM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_em_scratch[i].in_use) {
                size_t new_cap = bytes < 65536u ? 65536u : bytes;
                size_t cur_cap = g_em_scratch[i].cap;
                if (g_em_scratch_total_cap - cur_cap + new_cap <=
                    EM_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_em_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_em_scratch_lock);
                        return NULL;
                    }
                    g_em_scratch_total_cap =
                        g_em_scratch_total_cap - cur_cap + new_cap;
                    g_em_scratch[i].ptr = np;
                    g_em_scratch[i].cap = new_cap;
                    g_em_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_em_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_em_scratch_lock);
    }
    return malloc(bytes);
}

static void em_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_em_scratch_lock);
        g_em_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_em_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_em_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_em_scratch_lock);
    for (uint32_t i = 0u; i < EM_CPU_SCRATCH_SLOTS; i++) {
        free(g_em_scratch[i].ptr);
        g_em_scratch[i].ptr = NULL;
        g_em_scratch[i].cap = 0u;
        g_em_scratch[i].in_use = 0;
    }
    g_em_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_em_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, Layout, & Descriptor Validation
// ---------------------------------------------------------------------------

static inline int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int add_size_ovf(size_t a, size_t b, size_t *out)
{
    if (b > SIZE_MAX - a) {
        return 1;
    }
    *out = a + b;
    return 0;
}

static inline size_t align128_sz(size_t v)
{
    return (v + 127u) & ~(size_t)127u;
}

static inline int ranges_overlap(const void *a, size_t a_bytes, const void *b,
                                 size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) {
        return (ub - ua) < a_bytes;
    }
    return (ua - ub) < b_bytes;
}

static inline int valid_mat_mode(bm_em_mat_mode m)
{
    return m == BM_EM_MAT_UNIFORM || m == BM_EM_MAT_ISOTROPIC ||
           m == BM_EM_MAT_ANISOTROPIC;
}

static inline int valid_src_mode(bm_em_src_mode m)
{
    return m == BM_EM_SRC_SOFT || m == BM_EM_SRC_HARD;
}

static inline int valid_axis(bm_em_axis a)
{
    return a == BM_EM_AXIS_X || a == BM_EM_AXIS_Y || a == BM_EM_AXIS_Z;
}

// Shared hidden CPML psi byte-offset layout (used by both cpu_em.c & gpu_em.m).
typedef struct bm_em_cpml_layout {
    size_t x_off_floats;
    size_t y_off_floats;
    size_t z_off_floats;
    size_t x_comp_floats;
    size_t y_comp_floats;
    size_t z_comp_floats;
    size_t total_bytes;
} bm_em_cpml_layout;

__attribute__((visibility("hidden"))) int
bm_em_cpml_compute_layout(const bm_em_cpml_desc *desc, bm_em_cpml_layout *L)
{
    memset(L, 0, sizeof *L);
    const uint32_t nx = desc->fdtd.nx;
    const uint32_t ny = desc->fdtd.ny;
    const uint32_t nz = desc->fdtd.nz;
    size_t off = 0u;

    if (desc->pml_x > 0u) {
        size_t p2 = 0u, row = 0u, comp = 0u, bytes = 0u;
        if (mul_size_ovf(2u, (size_t)desc->pml_x, &p2) ||
            mul_size_ovf((size_t)ny, p2, &row) ||
            mul_size_ovf((size_t)nz, row, &comp) ||
            mul_size_ovf(comp, 4u * sizeof(float), &bytes) ||
            bytes > EM_MAX_BYTES) {
            return 0;
        }
        L->x_off_floats = 0u;
        L->x_comp_floats = comp;
        off = bytes;
    }

    if (desc->pml_y > 0u) {
        size_t p2 = 0u, row = 0u, comp = 0u, bytes = 0u;
        if (off > SIZE_MAX - 127u) {
            return 0;
        }
        off = align128_sz(off);
        if (mul_size_ovf(2u, (size_t)desc->pml_y, &p2) ||
            mul_size_ovf((size_t)nx, p2, &row) ||
            mul_size_ovf((size_t)nz, row, &comp) ||
            mul_size_ovf(comp, 4u * sizeof(float), &bytes) ||
            add_size_ovf(off, bytes, &bytes) || bytes > EM_MAX_BYTES) {
            return 0;
        }
        L->y_off_floats = off / sizeof(float);
        L->y_comp_floats = comp;
        off = bytes;
    }

    if (desc->pml_z > 0u) {
        size_t p2 = 0u, pl = 0u, comp = 0u, bytes = 0u;
        if (off > SIZE_MAX - 127u) {
            return 0;
        }
        off = align128_sz(off);
        if (mul_size_ovf(2u, (size_t)desc->pml_z, &p2) ||
            mul_size_ovf((size_t)nx, (size_t)ny, &pl) ||
            mul_size_ovf(pl, p2, &comp) ||
            mul_size_ovf(comp, 4u * sizeof(float), &bytes) ||
            add_size_ovf(off, bytes, &bytes) || bytes > EM_MAX_BYTES) {
            return 0;
        }
        L->z_off_floats = off / sizeof(float);
        L->z_comp_floats = comp;
        off = bytes;
    }

    L->total_bytes = off;
    return 1;
}

// Shared hidden ADE precomputed coefficients.
typedef struct bm_em_ade_coeffs {
    float ca_ade;
    float cb_ade;
    float dt_half;
    uint32_t n_poles;
    uint32_t total_planes;
    uint32_t is_lorentz[BM_EM_ADE_MAX_POLES];
    uint32_t plane_off[BM_EM_ADE_MAX_POLES];
    float kp[BM_EM_ADE_MAX_POLES];
    float gp[BM_EM_ADE_MAX_POLES];
    float bp[BM_EM_ADE_MAX_POLES];
} bm_em_ade_coeffs;

__attribute__((visibility("hidden"))) void
bm_em_ade_precompute(const bm_em_ade_desc *desc, bm_em_ade_coeffs *C)
{
    memset(C, 0, sizeof *C);
    const double dt = (double)desc->fdtd.dt;
    const double eps0 = (double)desc->eps0;
    C->dt_half = (float)(0.5 * dt);
    C->n_poles = desc->n_poles;

    double sum_bp = 0.0;
    uint32_t cur_plane = 0u;
    for (uint32_t p = 0u; p < desc->n_poles; p++) {
        const bm_em_ade_pole *pole = &desc->poles[p];
        const double gamma = (double)pole->gamma;
        C->plane_off[p] = cur_plane;
        if (pole->kind == BM_EM_POLE_DRUDE) {
            const double wp = (double)pole->omega_p;
            const double beta = eps0 * wp * wp;
            const double dp = 1.0 + 0.5 * gamma * dt;
            const double kp = (1.0 - 0.5 * gamma * dt) / dp;
            const double bp = (0.5 * beta * dt) / dp;
            C->is_lorentz[p] = 0u;
            C->kp[p] = (float)kp;
            C->gp[p] = 0.0f;
            C->bp[p] = (float)bp;
            sum_bp += bp;
            cur_plane += 3u;
        } else {
            const double w0 = (double)pole->omega_0;
            const double w0sq = w0 * w0;
            const double beta = eps0 * (double)pole->delta_eps * w0sq;
            const double dp =
                1.0 + 0.5 * gamma * dt + 0.25 * w0sq * dt * dt;
            const double kp =
                (1.0 - 0.5 * gamma * dt - 0.25 * w0sq * dt * dt) / dp;
            const double gp = -(w0sq * dt) / dp;
            const double bp = (0.5 * beta * dt) / dp;
            C->is_lorentz[p] = 1u;
            C->kp[p] = (float)kp;
            C->gp[p] = (float)gp;
            C->bp[p] = (float)bp;
            sum_bp += bp;
            cur_plane += 6u;
        }
    }
    C->total_planes = cur_plane;
    const double c_eps = (eps0 * (double)desc->eps_inf) / dt;
    const double denom = c_eps + 0.5 * (double)desc->sigma_e + 0.5 * sum_bp;
    C->ca_ade =
        (float)((c_eps - 0.5 * (double)desc->sigma_e - 0.5 * sum_bp) / denom);
    C->cb_ade = (float)(1.0 / denom);
}

static bm_status check_fdtd_common(const bm_em_fdtd_desc *desc, int allow_cpml)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->nx == 0u || desc->ny == 0u || desc->nz == 0u ||
        desc->n_steps == 0u) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->dx) || desc->dx <= 0.0f || !isfinite(desc->dy) ||
        desc->dy <= 0.0f || !isfinite(desc->dz) || desc->dz <= 0.0f ||
        !isfinite(desc->dt) || desc->dt <= 0.0f ||
        !isfinite(1.0f / desc->dx) || !isfinite(1.0f / desc->dy) ||
        !isfinite(1.0f / desc->dz)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->ca) || !isfinite(desc->cb) || !isfinite(desc->da) ||
        !isfinite(desc->db)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_mat_mode(desc->e_mat_mode) ||
        !valid_mat_mode(desc->h_mat_mode) ||
        !valid_src_mode(desc->src_mode)) {
        return BM_ERR_ARG;
    }
    if (allow_cpml) {
        if (desc->bc != BM_EM_BC_CPML) {
            return BM_ERR_ARG;
        }
    } else {
        if (desc->bc != BM_EM_BC_PEC && desc->bc != BM_EM_BC_PERIODIC) {
            return BM_ERR_ARG;
        }
    }
    size_t xy = 0u, n = 0u, fb = 0u;
    if (mul_size_ovf((size_t)desc->nx, (size_t)desc->ny, &xy) ||
        mul_size_ovf(xy, (size_t)desc->nz, &n) ||
        mul_size_ovf(n, 3u * sizeof(float), &fb) || fb > EM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (desc->e_mat_mode == BM_EM_MAT_ANISOTROPIC ||
        desc->h_mat_mode == BM_EM_MAT_ANISOTROPIC) {
        size_t mb = 0u;
        if (mul_size_ovf(n, 6u * sizeof(float), &mb) || mb > EM_MAX_BYTES) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_em_params_check(const bm_em_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_EM_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_em_fdtd_desc_check(const bm_em_fdtd_desc *desc)
{
    return check_fdtd_common(desc, 0);
}

bm_status bm_em_cpml_desc_check(const bm_em_cpml_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = check_fdtd_common(&desc->fdtd, 1);
    if (st != BM_OK) {
        return st;
    }
    if (desc->pml_x == 0u && desc->pml_y == 0u && desc->pml_z == 0u) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)desc->pml_x * 2ull > (uint64_t)desc->fdtd.nx ||
        (uint64_t)desc->pml_y * 2ull > (uint64_t)desc->fdtd.ny ||
        (uint64_t)desc->pml_z * 2ull > (uint64_t)desc->fdtd.nz) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->poly_m) || desc->poly_m <= 0.0f ||
        !isfinite(desc->poly_ma) || desc->poly_ma < 0.0f ||
        !isfinite(desc->kappa_max) || desc->kappa_max < 1.0f ||
        !isfinite(desc->sigma_max_x) || desc->sigma_max_x < 0.0f ||
        !isfinite(desc->sigma_max_y) || desc->sigma_max_y < 0.0f ||
        !isfinite(desc->sigma_max_z) || desc->sigma_max_z < 0.0f ||
        !isfinite(desc->alpha_max) || desc->alpha_max < 0.0f ||
        !isfinite(desc->eps0) || desc->eps0 <= 0.0f ||
        !isfinite((double)desc->fdtd.dt / (double)desc->eps0)) {
        return BM_ERR_RANGE;
    }
    bm_em_cpml_layout L;
    if (!bm_em_cpml_compute_layout(desc, &L) || L.total_bytes == 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_em_ade_desc_check(const bm_em_ade_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = check_fdtd_common(&desc->fdtd, 0);
    if (st != BM_OK) {
        return st;
    }
    if (!isfinite(desc->eps0) || desc->eps0 <= 0.0f ||
        !isfinite(desc->eps_inf) || desc->eps_inf <= 0.0f ||
        !isfinite(desc->sigma_e) || desc->sigma_e < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (desc->n_poles == 0u || desc->n_poles > BM_EM_ADE_MAX_POLES) {
        return BM_ERR_RANGE;
    }
    if (desc->x0 >= desc->x1 || desc->x1 > desc->fdtd.nx ||
        desc->y0 >= desc->y1 || desc->y1 > desc->fdtd.ny ||
        desc->z0 >= desc->z1 || desc->z1 > desc->fdtd.nz) {
        return BM_ERR_RANGE;
    }
    uint32_t planes = 0u;
    for (uint32_t p = 0u; p < desc->n_poles; p++) {
        const bm_em_ade_pole *pole = &desc->poles[p];
        if (pole->kind != BM_EM_POLE_DRUDE &&
            pole->kind != BM_EM_POLE_LORENTZ) {
            return BM_ERR_ARG;
        }
        if (!isfinite(pole->gamma) || pole->gamma < 0.0f) {
            return BM_ERR_RANGE;
        }
        if (pole->kind == BM_EM_POLE_DRUDE) {
            if (!isfinite(pole->omega_p) || pole->omega_p < 0.0f) {
                return BM_ERR_RANGE;
            }
            planes += 3u;
        } else {
            if (!isfinite(pole->delta_eps) || pole->delta_eps < 0.0f ||
                !isfinite(pole->omega_0) || pole->omega_0 <= 0.0f) {
                return BM_ERR_RANGE;
            }
            planes += 6u;
        }
    }
    const size_t bx = (size_t)(desc->x1 - desc->x0);
    const size_t by = (size_t)(desc->y1 - desc->y0);
    const size_t bz = (size_t)(desc->z1 - desc->z0);
    size_t bxy = 0u, bvol = 0u, sb = 0u;
    if (mul_size_ovf(bx, by, &bxy) || mul_size_ovf(bxy, bz, &bvol) ||
        mul_size_ovf(bvol, (size_t)planes * sizeof(float), &sb) ||
        sb > EM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    bm_em_ade_coeffs C;
    bm_em_ade_precompute(desc, &C);
    if (!isfinite(C.ca_ade) || !isfinite(C.cb_ade) || !isfinite(C.dt_half)) {
        return BM_ERR_RANGE;
    }
    for (uint32_t p = 0u; p < desc->n_poles; p++) {
        if (!isfinite(C.kp[p]) || !isfinite(C.gp[p]) || !isfinite(C.bp[p])) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_em_dft_desc_check(const bm_em_dft_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->nx == 0u || desc->ny == 0u || desc->nz == 0u ||
        desc->width == 0u || desc->height == 0u || desc->n_freqs == 0u ||
        desc->n_freqs > BM_EM_MAX_FREQS || desc->n_steps == 0u ||
        (uint64_t)desc->step_start + (uint64_t)(desc->n_steps - 1u) >
            (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (!valid_axis(desc->normal_axis)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->dt) || desc->dt <= 0.0f ||
        !isfinite(desc->h_time_shift)) {
        return BM_ERR_RANGE;
    }
    if (desc->n_steps > 1u && desc->normal_axis != BM_EM_AXIS_Z) {
        return BM_ERR_ARG;
    }
    uint32_t dim_u = 0u, dim_v = 0u, dim_n = 0u;
    if (desc->normal_axis == BM_EM_AXIS_Z) {
        dim_u = desc->nx;
        dim_v = desc->ny;
        dim_n = desc->nz;
    } else if (desc->normal_axis == BM_EM_AXIS_Y) {
        dim_u = desc->nx;
        dim_v = desc->nz;
        dim_n = desc->ny;
    } else {
        dim_u = desc->ny;
        dim_v = desc->nz;
        dim_n = desc->nx;
    }
    if ((uint64_t)desc->slice_idx + (uint64_t)desc->n_steps > (uint64_t)dim_n ||
        (uint64_t)desc->u0 + (uint64_t)desc->width > (uint64_t)dim_u ||
        (uint64_t)desc->v0 + (uint64_t)desc->height > (uint64_t)dim_v) {
        return BM_ERR_RANGE;
    }
    size_t xy = 0u, vol = 0u, fb = 0u;
    if (mul_size_ovf((size_t)desc->nx, (size_t)desc->ny, &xy) ||
        mul_size_ovf(xy, (size_t)desc->nz, &vol) ||
        mul_size_ovf(vol, 3u * sizeof(float), &fb) || fb > EM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    size_t pix = 0u, fp = 0u, db = 0u;
    if (mul_size_ovf((size_t)desc->width, (size_t)desc->height, &pix) ||
        mul_size_ovf(pix, (size_t)desc->n_freqs, &fp) ||
        mul_size_ovf(fp, 6u * sizeof(float), &db) || db > EM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_em_poynting_desc_check(const bm_em_poynting_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->width == 0u || desc->height == 0u || desc->n_freqs == 0u ||
        desc->n_freqs > BM_EM_MAX_FREQS) {
        return BM_ERR_RANGE;
    }
    if (!valid_axis(desc->normal_axis)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->normal_sign) || desc->normal_sign == 0.0f ||
        !isfinite(desc->cell_area) || desc->cell_area <= 0.0f ||
        !isfinite(desc->normal_sign * desc->cell_area)) {
        return BM_ERR_RANGE;
    }
    size_t pix = 0u, fp = 0u, db = 0u;
    if (mul_size_ovf((size_t)desc->width, (size_t)desc->height, &pix) ||
        mul_size_ovf(pix, (size_t)desc->n_freqs, &fp) ||
        mul_size_ovf(fp, 6u * sizeof(float), &db) || db > EM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

size_t bm_em_field_bytes(uint32_t nx, uint32_t ny, uint32_t nz)
{
    if (nx == 0u || ny == 0u || nz == 0u) {
        return 0u;
    }
    size_t xy = 0u, n = 0u, b = 0u;
    if (mul_size_ovf((size_t)nx, (size_t)ny, &xy) ||
        mul_size_ovf(xy, (size_t)nz, &n) ||
        mul_size_ovf(n, 3u * sizeof(float), &b) || b > EM_MAX_BYTES) {
        return 0u;
    }
    return b;
}

size_t bm_em_mat_bytes(uint32_t nx, uint32_t ny, uint32_t nz,
                       bm_em_mat_mode mode)
{
    if (nx == 0u || ny == 0u || nz == 0u || mode == BM_EM_MAT_UNIFORM) {
        return 0u;
    }
    size_t comps = 0u;
    if (mode == BM_EM_MAT_ISOTROPIC) {
        comps = 2u;
    } else if (mode == BM_EM_MAT_ANISOTROPIC) {
        comps = 6u;
    } else {
        return 0u;
    }
    size_t xy = 0u, n = 0u, b = 0u;
    if (mul_size_ovf((size_t)nx, (size_t)ny, &xy) ||
        mul_size_ovf(xy, (size_t)nz, &n) ||
        mul_size_ovf(n, comps * sizeof(float), &b) || b > EM_MAX_BYTES) {
        return 0u;
    }
    return b;
}

size_t bm_em_cpml_psi_bytes(const bm_em_cpml_desc *desc)
{
    if (bm_em_cpml_desc_check(desc) != BM_OK) {
        return 0u;
    }
    bm_em_cpml_layout L;
    if (!bm_em_cpml_compute_layout(desc, &L)) {
        return 0u;
    }
    return L.total_bytes;
}

size_t bm_em_cpml_coeffs_bytes(const bm_em_cpml_desc *desc)
{
    if (bm_em_cpml_desc_check(desc) != BM_OK) {
        return 0u;
    }
    size_t sum_l =
        (size_t)desc->pml_x + (size_t)desc->pml_y + (size_t)desc->pml_z;
    size_t bytes = 0u;
    if (mul_size_ovf(sum_l, 12u * sizeof(float), &bytes)) {
        return 0u;
    }
    return bytes;
}

static void fill_cpml_axis_coeffs(uint32_t L, float poly_m, float poly_ma,
                                  float kappa_max, float sigma_max,
                                  float alpha_max, float dt, float eps0,
                                  float *out)
{
    if (L == 0u) {
        return;
    }
    const uint32_t n2 = 2u * L;
    float *b_e = out + (size_t)0u * n2;
    float *c_e = out + (size_t)1u * n2;
    float *ik_e = out + (size_t)2u * n2;
    float *b_h = out + (size_t)3u * n2;
    float *c_h = out + (size_t)4u * n2;
    float *ik_h = out + (size_t)5u * n2;
    const double dt_eps = (double)dt / (double)eps0;

    for (uint32_t k = 0u; k < n2; k++) {
        // Low face: k in [0, L), High face: k in [L, 2*L).
        double d_e = (k < L) ? ((double)(L - k) / (double)L)
                             : ((double)(k - L) / (double)L);
        double d_h = (k < L) ? (((double)(L - k) - 0.5) / (double)L)
                             : (((double)(k - L) + 0.5) / (double)L);

        // E coefficients
        {
            double sig = (double)sigma_max * pow(d_e, (double)poly_m);
            double kap =
                1.0 + ((double)kappa_max - 1.0) * pow(d_e, (double)poly_m);
            double alp =
                (double)alpha_max * pow(1.0 - d_e, (double)poly_ma);
            double b = exp(-((sig / kap) + alp) * dt_eps);
            double denom = sig * kap + kap * kap * alp;
            double c =
                (denom > 0.0 && sig > 0.0) ? (sig / denom) * (b - 1.0) : 0.0;
            b_e[k] = (float)b;
            c_e[k] = (float)c;
            ik_e[k] = (float)(1.0 / kap);
        }

        // H coefficients
        {
            double sig = (double)sigma_max * pow(d_h, (double)poly_m);
            double kap =
                1.0 + ((double)kappa_max - 1.0) * pow(d_h, (double)poly_m);
            double alp =
                (double)alpha_max * pow(1.0 - d_h, (double)poly_ma);
            double b = exp(-((sig / kap) + alp) * dt_eps);
            double denom = sig * kap + kap * kap * alp;
            double c =
                (denom > 0.0 && sig > 0.0) ? (sig / denom) * (b - 1.0) : 0.0;
            b_h[k] = (float)b;
            c_h[k] = (float)c;
            ik_h[k] = (float)(1.0 / kap);
        }
    }
}

bm_status bm_em_cpml_init_coeffs_f32(const bm_em_cpml_desc *desc,
                                     float *coeffs_out)
{
    bm_status st = bm_em_cpml_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (coeffs_out == NULL) {
        return BM_ERR_ARG;
    }
    float *ptr = coeffs_out;
    fill_cpml_axis_coeffs(desc->pml_x, desc->poly_m, desc->poly_ma,
                          desc->kappa_max, desc->sigma_max_x, desc->alpha_max,
                          desc->fdtd.dt, desc->eps0, ptr);
    ptr += (size_t)12u * desc->pml_x;
    fill_cpml_axis_coeffs(desc->pml_y, desc->poly_m, desc->poly_ma,
                          desc->kappa_max, desc->sigma_max_y, desc->alpha_max,
                          desc->fdtd.dt, desc->eps0, ptr);
    ptr += (size_t)12u * desc->pml_y;
    fill_cpml_axis_coeffs(desc->pml_z, desc->poly_m, desc->poly_ma,
                          desc->kappa_max, desc->sigma_max_z, desc->alpha_max,
                          desc->fdtd.dt, desc->eps0, ptr);
    return BM_OK;
}

uint32_t bm_em_ade_state_planes(const bm_em_ade_desc *desc)
{
    if (bm_em_ade_desc_check(desc) != BM_OK) {
        return 0u;
    }
    uint32_t planes = 0u;
    for (uint32_t p = 0u; p < desc->n_poles; p++) {
        planes += (desc->poles[p].kind == BM_EM_POLE_DRUDE) ? 3u : 6u;
    }
    return planes;
}

size_t bm_em_ade_state_bytes(const bm_em_ade_desc *desc)
{
    if (bm_em_ade_desc_check(desc) != BM_OK) {
        return 0u;
    }
    const size_t bx = (size_t)(desc->x1 - desc->x0);
    const size_t by = (size_t)(desc->y1 - desc->y0);
    const size_t bz = (size_t)(desc->z1 - desc->z0);
    const uint32_t planes = bm_em_ade_state_planes(desc);
    return bx * by * bz * (size_t)planes * sizeof(float);
}

size_t bm_em_dft_bytes(const bm_em_dft_desc *desc)
{
    if (bm_em_dft_desc_check(desc) != BM_OK) {
        return 0u;
    }
    return (size_t)desc->width * (size_t)desc->height * (size_t)desc->n_freqs *
           6u * sizeof(float);
}

size_t bm_em_poynting_vec_bytes(const bm_em_poynting_desc *desc)
{
    if (bm_em_poynting_desc_check(desc) != BM_OK) {
        return 0u;
    }
    return (size_t)desc->width * (size_t)desc->height * (size_t)desc->n_freqs *
           3u * sizeof(float);
}

float bm_em_cfl_dt(float dx, float dy, float dz, float c_max)
{
    if (!isfinite(dx) || dx <= 0.0f || !isfinite(dy) || dy <= 0.0f ||
        !isfinite(dz) || dz <= 0.0f || !isfinite(c_max) || c_max <= 0.0f) {
        return 0.0f;
    }
    const double ix = 1.0 / (double)dx;
    const double iy = 1.0 / (double)dy;
    const double iz = 1.0 / (double)dz;
    const float dt =
        (float)(1.0 / ((double)c_max * sqrt(ix * ix + iy * iy + iz * iz)));
    return isfinite(dt) ? dt : 0.0f;
}

bm_status bm_em_material_e_coeffs(float eps, float sigma_e, float dt,
                                  float *ca_out, float *cb_out)
{
    if (ca_out == NULL || cb_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(eps) || eps <= 0.0f || !isfinite(sigma_e) ||
        sigma_e < 0.0f || !isfinite(dt) || dt <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const double g = ((double)sigma_e * (double)dt) / (2.0 * (double)eps);
    const double inv = 1.0 / (1.0 + g);
    const float ca = (float)((1.0 - g) * inv);
    const float cb = (float)(((double)dt / (double)eps) * inv);
    if (!isfinite(g) || !isfinite(ca) || !isfinite(cb)) {
        return BM_ERR_RANGE;
    }
    *ca_out = ca;
    *cb_out = cb;
    return BM_OK;
}

bm_status bm_em_material_h_coeffs(float mu, float sigma_m, float dt,
                                  float *da_out, float *db_out)
{
    if (da_out == NULL || db_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(mu) || mu <= 0.0f || !isfinite(sigma_m) ||
        sigma_m < 0.0f || !isfinite(dt) || dt <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const double g = ((double)sigma_m * (double)dt) / (2.0 * (double)mu);
    const double inv = 1.0 / (1.0 + g);
    const float da = (float)((1.0 - g) * inv);
    const float db = (float)(((double)dt / (double)mu) * inv);
    if (!isfinite(g) || !isfinite(da) || !isfinite(db)) {
        return BM_ERR_RANGE;
    }
    *da_out = da;
    *db_out = db;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. 3D Yee Maxwell Curl Leapfrog (H & E Updates, 10-Core NEON)
// ---------------------------------------------------------------------------

static inline void load_mat_scalar(bm_em_mat_mode mode, const float *mat,
                                   size_t n, size_t idx, float a_def,
                                   float b_def, float *ax, float *ay, float *az,
                                   float *bx, float *by, float *bz)
{
    if (mode == BM_EM_MAT_UNIFORM) {
        *ax = *ay = *az = a_def;
        *bx = *by = *bz = b_def;
    } else if (mode == BM_EM_MAT_ISOTROPIC) {
        float a = mat[idx];
        float b = mat[n + idx];
        *ax = *ay = *az = a;
        *bx = *by = *bz = b;
    } else {
        *ax = mat[idx];
        *ay = mat[n + idx];
        *az = mat[2u * n + idx];
        *bx = mat[3u * n + idx];
        *by = mat[4u * n + idx];
        *bz = mat[5u * n + idx];
    }
}

typedef struct yee_h_job {
    const bm_em_fdtd_desc *desc;
    const float *e;
    float *h;
    const float *mat_h;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} yee_h_job;

static void yee_h_worker(void *vctx, uint32_t part)
{
    const yee_h_job *J = (const yee_h_job *)vctx;
    const bm_em_fdtd_desc *D = J->desc;
    const uint32_t nx = D->nx;
    const uint32_t ny = D->ny;
    const uint32_t nz = D->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t n = plane * nz;
    const float inv_dx = 1.0f / D->dx;
    const float inv_dy = 1.0f / D->dy;
    const float inv_dz = 1.0f / D->dz;
    const int periodic = (D->bc == BM_EM_BC_PERIODIC);
    const bm_em_mat_mode mm = D->h_mat_mode;

    const float *ex_b = J->e;
    const float *ey_b = J->e + n;
    const float *ez_b = J->e + 2u * n;
    float *hx_b = J->h;
    float *hy_b = J->h + n;
    float *hz_b = J->h + 2u * n;
    const float *mh = J->mat_h;

    const uint64_t total_rows = (uint64_t)(J->z_end - J->z_start) * ny;
    const uint64_t r0 = (total_rows * part) / J->parts;
    const uint64_t r1 = (total_rows * (part + 1u)) / J->parts;

    const float32x4_t v_idx = vdupq_n_f32(inv_dx);
    const float32x4_t v_idy = vdupq_n_f32(inv_dy);
    const float32x4_t v_idz = vdupq_n_f32(inv_dz);
    const float32x4_t v_da_u = vdupq_n_f32(D->da);
    const float32x4_t v_db_u = vdupq_n_f32(D->db);

    for (uint64_t r = r0; r < r1; r++) {
        const uint32_t z = J->z_start + (uint32_t)(r / ny);
        const uint32_t y = (uint32_t)(r % ny);
        const size_t row_off = (size_t)z * plane + (size_t)y * nx;
        const int has_yp = (y + 1u < ny) || periodic;
        const int has_zp = (z + 1u < nz) || periodic;
        const uint32_t yp = (y + 1u < ny) ? (y + 1u) : 0u;
        const uint32_t zp = (z + 1u < nz) ? (z + 1u) : 0u;
        const size_t yp_off = (size_t)z * plane + (size_t)yp * nx;
        const size_t zp_off = (size_t)zp * plane + (size_t)y * nx;

        const float *ex_r = ex_b + row_off;
        const float *ey_r = ey_b + row_off;
        const float *ez_r = ez_b + row_off;
        const float *ex_yp = has_yp ? (ex_b + yp_off) : NULL;
        const float *ez_yp = has_yp ? (ez_b + yp_off) : NULL;
        const float *ex_zp = has_zp ? (ex_b + zp_off) : NULL;
        const float *ey_zp = has_zp ? (ey_b + zp_off) : NULL;
        float *hx_r = hx_b + row_off;
        float *hy_r = hy_b + row_off;
        float *hz_r = hz_b + row_off;

        uint32_t x = 0u;
        if (has_yp && has_zp && nx >= 5u) {
            const uint32_t x_vec_end = nx - 1u;
            for (; x + 4u <= x_vec_end; x += 4u) {
                const size_t idx = row_off + x;
                float32x4_t ex0 = vld1q_f32(ex_r + x);
                float32x4_t ey0 = vld1q_f32(ey_r + x);
                float32x4_t ez0 = vld1q_f32(ez_r + x);
                float32x4_t exy = vld1q_f32(ex_yp + x);
                float32x4_t ezy = vld1q_f32(ez_yp + x);
                float32x4_t exz = vld1q_f32(ex_zp + x);
                float32x4_t eyz = vld1q_f32(ey_zp + x);
                float32x4_t eyx = vld1q_f32(ey_r + x + 1u);
                float32x4_t ezx = vld1q_f32(ez_r + x + 1u);

                float32x4_t curl_x =
                    vfmsq_f32(vmulq_f32(vsubq_f32(ezy, ez0), v_idy),
                              vsubq_f32(eyz, ey0), v_idz);
                float32x4_t curl_y =
                    vfmsq_f32(vmulq_f32(vsubq_f32(exz, ex0), v_idz),
                              vsubq_f32(ezx, ez0), v_idx);
                float32x4_t curl_z =
                    vfmsq_f32(vmulq_f32(vsubq_f32(eyx, ey0), v_idx),
                              vsubq_f32(exy, ex0), v_idy);

                float32x4_t dax, day, daz, dbx, dby, dbz;
                if (mm == BM_EM_MAT_UNIFORM) {
                    dax = day = daz = v_da_u;
                    dbx = dby = dbz = v_db_u;
                } else if (mm == BM_EM_MAT_ISOTROPIC) {
                    dax = day = daz = vld1q_f32(mh + idx);
                    dbx = dby = dbz = vld1q_f32(mh + n + idx);
                } else {
                    dax = vld1q_f32(mh + idx);
                    day = vld1q_f32(mh + n + idx);
                    daz = vld1q_f32(mh + 2u * n + idx);
                    dbx = vld1q_f32(mh + 3u * n + idx);
                    dby = vld1q_f32(mh + 4u * n + idx);
                    dbz = vld1q_f32(mh + 5u * n + idx);
                }

                float32x4_t hx = vld1q_f32(hx_r + x);
                float32x4_t hy = vld1q_f32(hy_r + x);
                float32x4_t hz = vld1q_f32(hz_r + x);
                vst1q_f32(hx_r + x, vfmsq_f32(vmulq_f32(dax, hx), dbx, curl_x));
                vst1q_f32(hy_r + x, vfmsq_f32(vmulq_f32(day, hy), dby, curl_y));
                vst1q_f32(hz_r + x, vfmsq_f32(vmulq_f32(daz, hz), dbz, curl_z));
            }
        }
        for (; x < nx; x++) {
            const size_t idx = row_off + x;
            const int has_xp = (x + 1u < nx) || periodic;
            const uint32_t xp = (x + 1u < nx) ? (x + 1u) : 0u;
            const float ex0 = ex_r[x];
            const float ey0 = ey_r[x];
            const float ez0 = ez_r[x];
            const float exy = has_yp ? ex_yp[x] : 0.0f;
            const float ezy = has_yp ? ez_yp[x] : 0.0f;
            const float exz = has_zp ? ex_zp[x] : 0.0f;
            const float eyz = has_zp ? ey_zp[x] : 0.0f;
            const float eyx = has_xp ? ey_r[xp] : 0.0f;
            const float ezx = has_xp ? ez_r[xp] : 0.0f;

            const float curl_x =
                fmaf(ezy - ez0, inv_dy, -(eyz - ey0) * inv_dz);
            const float curl_y =
                fmaf(exz - ex0, inv_dz, -(ezx - ez0) * inv_dx);
            const float curl_z =
                fmaf(eyx - ey0, inv_dx, -(exy - ex0) * inv_dy);

            float dax, day, daz, dbx, dby, dbz;
            load_mat_scalar(mm, mh, n, idx, D->da, D->db, &dax, &day, &daz,
                            &dbx, &dby, &dbz);
            hx_r[x] = fmaf(dax, hx_r[x], -dbx * curl_x);
            hy_r[x] = fmaf(day, hy_r[x], -dby * curl_y);
            hz_r[x] = fmaf(daz, hz_r[x], -dbz * curl_z);
        }
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_em_h_step_zrange(const bm_em_fdtd_desc *desc, const float *e, float *h,
                        const float *mat_h, uint32_t z_start, uint32_t z_end,
                        uint32_t threads)
{
    if (z_start >= z_end) {
        return;
    }
    const uint64_t rows = (uint64_t)(z_end - z_start) * desc->ny;
    const uint64_t cells = rows * desc->nx;
    const uint32_t parts =
        cells < 8192u ? 1u : resolve_threads(threads, rows, 4u);
    yee_h_job job = {desc, e, h, mat_h, z_start, z_end, parts};
    if (parts <= 1u) {
        yee_h_worker(&job, 0u);
    } else {
        bm_sme_pool_run(yee_h_worker, &job, parts);
    }
}

typedef struct yee_e_job {
    const bm_em_fdtd_desc *desc;
    float *e;
    const float *h;
    const float *mat_e;
    const float *j_src;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} yee_e_job;

static void yee_e_worker(void *vctx, uint32_t part)
{
    const yee_e_job *J = (const yee_e_job *)vctx;
    const bm_em_fdtd_desc *D = J->desc;
    const uint32_t nx = D->nx;
    const uint32_t ny = D->ny;
    const uint32_t nz = D->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t n = plane * nz;
    const float inv_dx = 1.0f / D->dx;
    const float inv_dy = 1.0f / D->dy;
    const float inv_dz = 1.0f / D->dz;
    const int periodic = (D->bc == BM_EM_BC_PERIODIC);
    const bm_em_mat_mode mm = D->e_mat_mode;
    const int has_j = (J->j_src != NULL);
    const int hard_j = has_j && (D->src_mode == BM_EM_SRC_HARD);

    float *ex_b = J->e;
    float *ey_b = J->e + n;
    float *ez_b = J->e + 2u * n;
    const float *hx_b = J->h;
    const float *hy_b = J->h + n;
    const float *hz_b = J->h + 2u * n;
    const float *me = J->mat_e;
    const float *jx_b = has_j ? J->j_src : NULL;
    const float *jy_b = has_j ? (J->j_src + n) : NULL;
    const float *jz_b = has_j ? (J->j_src + 2u * n) : NULL;

    const uint64_t total_rows = (uint64_t)(J->z_end - J->z_start) * ny;
    const uint64_t r0 = (total_rows * part) / J->parts;
    const uint64_t r1 = (total_rows * (part + 1u)) / J->parts;

    const float32x4_t v_idx = vdupq_n_f32(inv_dx);
    const float32x4_t v_idy = vdupq_n_f32(inv_dy);
    const float32x4_t v_idz = vdupq_n_f32(inv_dz);
    const float32x4_t v_ca_u = vdupq_n_f32(D->ca);
    const float32x4_t v_cb_u = vdupq_n_f32(D->cb);

    for (uint64_t r = r0; r < r1; r++) {
        const uint32_t z = J->z_start + (uint32_t)(r / ny);
        const uint32_t y = (uint32_t)(r % ny);
        const size_t row_off = (size_t)z * plane + (size_t)y * nx;
        const uint32_t ym = (y > 0u) ? (y - 1u) : (ny - 1u);
        const uint32_t zm = (z > 0u) ? (z - 1u) : (nz - 1u);
        const size_t ym_off = (size_t)z * plane + (size_t)ym * nx;
        const size_t zm_off = (size_t)zm * plane + (size_t)y * nx;

        const int interior_yz = periodic || (y > 0u && z > 0u);
        float *ex_r = ex_b + row_off;
        float *ey_r = ey_b + row_off;
        float *ez_r = ez_b + row_off;
        const float *hx_r = hx_b + row_off;
        const float *hy_r = hy_b + row_off;
        const float *hz_r = hz_b + row_off;
        const float *hx_ym = hx_b + ym_off;
        const float *hz_ym = hz_b + ym_off;
        const float *hx_zm = hx_b + zm_off;
        const float *hy_zm = hy_b + zm_off;

        uint32_t x = 0u;
        // Handle x == 0 scalar (PEC boundary or periodic wrap xm = nx - 1).
        if (nx > 0u) {
            const size_t idx = row_off;
            const uint32_t xm = nx - 1u;
            float cax, cay, caz, cbx, cby, cbz;
            load_mat_scalar(mm, me, n, idx, D->ca, D->cb, &cax, &cay, &caz,
                            &cbx, &cby, &cbz);
            const float jx = has_j ? jx_b[idx] : 0.0f;
            const float jy = has_j ? jy_b[idx] : 0.0f;
            const float jz = has_j ? jz_b[idx] : 0.0f;

            if (!periodic && (y == 0u || z == 0u)) {
                ex_r[0] = 0.0f;
            } else if (hard_j && jx != 0.0f) {
                ex_r[0] = jx;
            } else {
                const float cx = fmaf(hz_r[0] - hz_ym[0], inv_dy,
                                      -(hy_r[0] - hy_zm[0]) * inv_dz) -
                                 (hard_j ? 0.0f : jx);
                ex_r[0] = fmaf(cax, ex_r[0], cbx * cx);
            }
            if (!periodic) {
                ey_r[0] = 0.0f;
                ez_r[0] = 0.0f;
            } else {
                if (hard_j && jy != 0.0f) {
                    ey_r[0] = jy;
                } else {
                    const float cy = fmaf(hx_r[0] - hx_zm[0], inv_dz,
                                          -(hz_r[0] - hz_r[xm]) * inv_dx) -
                                     (hard_j ? 0.0f : jy);
                    ey_r[0] = fmaf(cay, ey_r[0], cby * cy);
                }
                if (hard_j && jz != 0.0f) {
                    ez_r[0] = jz;
                } else {
                    const float cz = fmaf(hy_r[0] - hy_r[xm], inv_dx,
                                          -(hx_r[0] - hx_ym[0]) * inv_dy) -
                                     (hard_j ? 0.0f : jz);
                    ez_r[0] = fmaf(caz, ez_r[0], cbz * cz);
                }
            }
            x = 1u;
        }

        // Branch-free NEON fast path for interior rows with x in [1, nx).
        if (interior_yz && !hard_j && nx >= 5u) {
            for (; x + 4u <= nx; x += 4u) {
                const size_t idx = row_off + x;
                float32x4_t hx0 = vld1q_f32(hx_r + x);
                float32x4_t hy0 = vld1q_f32(hy_r + x);
                float32x4_t hz0 = vld1q_f32(hz_r + x);
                float32x4_t hxy = vld1q_f32(hx_ym + x);
                float32x4_t hzy = vld1q_f32(hz_ym + x);
                float32x4_t hxz = vld1q_f32(hx_zm + x);
                float32x4_t hyz = vld1q_f32(hy_zm + x);
                float32x4_t hyx = vld1q_f32(hy_r + x - 1u);
                float32x4_t hzx = vld1q_f32(hz_r + x - 1u);

                float32x4_t cx =
                    vfmsq_f32(vmulq_f32(vsubq_f32(hz0, hzy), v_idy),
                              vsubq_f32(hy0, hyz), v_idz);
                float32x4_t cy =
                    vfmsq_f32(vmulq_f32(vsubq_f32(hx0, hxz), v_idz),
                              vsubq_f32(hz0, hzx), v_idx);
                float32x4_t cz =
                    vfmsq_f32(vmulq_f32(vsubq_f32(hy0, hyx), v_idx),
                              vsubq_f32(hx0, hxy), v_idy);
                if (has_j) {
                    cx = vsubq_f32(cx, vld1q_f32(jx_b + idx));
                    cy = vsubq_f32(cy, vld1q_f32(jy_b + idx));
                    cz = vsubq_f32(cz, vld1q_f32(jz_b + idx));
                }

                float32x4_t cax, cay, caz, cbx, cby, cbz;
                if (mm == BM_EM_MAT_UNIFORM) {
                    cax = cay = caz = v_ca_u;
                    cbx = cby = cbz = v_cb_u;
                } else if (mm == BM_EM_MAT_ISOTROPIC) {
                    cax = cay = caz = vld1q_f32(me + idx);
                    cbx = cby = cbz = vld1q_f32(me + n + idx);
                } else {
                    cax = vld1q_f32(me + idx);
                    cay = vld1q_f32(me + n + idx);
                    caz = vld1q_f32(me + 2u * n + idx);
                    cbx = vld1q_f32(me + 3u * n + idx);
                    cby = vld1q_f32(me + 4u * n + idx);
                    cbz = vld1q_f32(me + 5u * n + idx);
                }

                vst1q_f32(ex_r + x,
                          vfmaq_f32(vmulq_f32(cax, vld1q_f32(ex_r + x)), cbx,
                                    cx));
                vst1q_f32(ey_r + x,
                          vfmaq_f32(vmulq_f32(cay, vld1q_f32(ey_r + x)), cby,
                                    cy));
                vst1q_f32(ez_r + x,
                          vfmaq_f32(vmulq_f32(caz, vld1q_f32(ez_r + x)), cbz,
                                    cz));
            }
        }

        for (; x < nx; x++) {
            const size_t idx = row_off + x;
            float cax, cay, caz, cbx, cby, cbz;
            load_mat_scalar(mm, me, n, idx, D->ca, D->cb, &cax, &cay, &caz,
                            &cbx, &cby, &cbz);
            const float jx = has_j ? jx_b[idx] : 0.0f;
            const float jy = has_j ? jy_b[idx] : 0.0f;
            const float jz = has_j ? jz_b[idx] : 0.0f;

            if (!periodic && (y == 0u || z == 0u)) {
                ex_r[x] = 0.0f;
            } else if (hard_j && jx != 0.0f) {
                ex_r[x] = jx;
            } else {
                const float cx = fmaf(hz_r[x] - hz_ym[x], inv_dy,
                                      -(hy_r[x] - hy_zm[x]) * inv_dz) -
                                 (hard_j ? 0.0f : jx);
                ex_r[x] = fmaf(cax, ex_r[x], cbx * cx);
            }
            if (!periodic && z == 0u) {
                ey_r[x] = 0.0f;
            } else if (hard_j && jy != 0.0f) {
                ey_r[x] = jy;
            } else {
                const float cy = fmaf(hx_r[x] - hx_zm[x], inv_dz,
                                      -(hz_r[x] - hz_r[x - 1u]) * inv_dx) -
                                 (hard_j ? 0.0f : jy);
                ey_r[x] = fmaf(cay, ey_r[x], cby * cy);
            }
            if (!periodic && y == 0u) {
                ez_r[x] = 0.0f;
            } else if (hard_j && jz != 0.0f) {
                ez_r[x] = jz;
            } else {
                const float cz = fmaf(hy_r[x] - hy_r[x - 1u], inv_dx,
                                      -(hx_r[x] - hx_ym[x]) * inv_dy) -
                                 (hard_j ? 0.0f : jz);
                ez_r[x] = fmaf(caz, ez_r[x], cbz * cz);
            }
        }
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_em_e_step_zrange(const bm_em_fdtd_desc *desc, float *e, const float *h,
                        const float *mat_e, const float *j_src,
                        uint32_t z_start, uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return;
    }
    const uint64_t rows = (uint64_t)(z_end - z_start) * desc->ny;
    const uint64_t cells = rows * desc->nx;
    const uint32_t parts =
        cells < 8192u ? 1u : resolve_threads(threads, rows, 4u);
    yee_e_job job = {desc, e, h, mat_e, j_src, z_start, z_end, parts};
    if (parts <= 1u) {
        yee_e_worker(&job, 0u);
    } else {
        bm_sme_pool_run(yee_e_worker, &job, parts);
    }
}

bm_status bm_cpu_em_fdtd_step_f32(const bm_em_fdtd_desc *desc, float *e_io,
                                  float *h_io, const float *mat_e,
                                  const float *mat_h, const float *j_src,
                                  const bm_em_params *params)
{
    bm_status st = bm_em_fdtd_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_em_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (e_io == NULL || h_io == NULL) {
        return BM_ERR_ARG;
    }
    if ((desc->e_mat_mode == BM_EM_MAT_UNIFORM && mat_e != NULL) ||
        (desc->e_mat_mode != BM_EM_MAT_UNIFORM && mat_e == NULL) ||
        (desc->h_mat_mode == BM_EM_MAT_UNIFORM && mat_h != NULL) ||
        (desc->h_mat_mode != BM_EM_MAT_UNIFORM && mat_h == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t f_bytes = bm_em_field_bytes(desc->nx, desc->ny, desc->nz);
    const size_t me_bytes =
        bm_em_mat_bytes(desc->nx, desc->ny, desc->nz, desc->e_mat_mode);
    const size_t mh_bytes =
        bm_em_mat_bytes(desc->nx, desc->ny, desc->nz, desc->h_mat_mode);
    if (ranges_overlap(e_io, f_bytes, h_io, f_bytes) ||
        ranges_overlap(e_io, f_bytes, mat_e, me_bytes) ||
        ranges_overlap(e_io, f_bytes, mat_h, mh_bytes) ||
        ranges_overlap(h_io, f_bytes, mat_e, me_bytes) ||
        ranges_overlap(h_io, f_bytes, mat_h, mh_bytes) ||
        (j_src != NULL &&
         (ranges_overlap(e_io, f_bytes, j_src, f_bytes) ||
          ranges_overlap(h_io, f_bytes, j_src, f_bytes)))) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params ? params->threads : 0u;
    for (uint32_t s = 0u; s < desc->n_steps; s++) {
        bm_cpu_em_h_step_zrange(desc, e_io, h_io, mat_h, 0u, desc->nz, threads);
        bm_cpu_em_e_step_zrange(desc, e_io, h_io, mat_e, j_src, 0u, desc->nz,
                                threads);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Uniaxial CPML Absorbing Boundaries (Fused H & E Passes, 10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct cpml_h_job {
    const bm_em_cpml_desc *desc;
    bm_em_cpml_layout L;
    const float *e;
    float *h;
    const float *mat_h;
    float *psi;
    const float *coeffs;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} cpml_h_job;

static void cpml_h_worker(void *vctx, uint32_t part)
{
    const cpml_h_job *J = (const cpml_h_job *)vctx;
    const bm_em_cpml_desc *C = J->desc;
    const bm_em_fdtd_desc *D = &C->fdtd;
    const uint32_t nx = D->nx;
    const uint32_t ny = D->ny;
    const uint32_t nz = D->nz;
    const uint32_t lx = C->pml_x;
    const uint32_t ly = C->pml_y;
    const uint32_t lz = C->pml_z;
    const size_t plane = (size_t)nx * ny;
    const size_t n = plane * nz;
    const float inv_dx = 1.0f / D->dx;
    const float inv_dy = 1.0f / D->dy;
    const float inv_dz = 1.0f / D->dz;
    const bm_em_mat_mode mm = D->h_mat_mode;

    const float *ex_b = J->e;
    const float *ey_b = J->e + n;
    const float *ez_b = J->e + 2u * n;
    float *hx_b = J->h;
    float *hy_b = J->h + n;
    float *hz_b = J->h + 2u * n;
    const float *mh = J->mat_h;

    const float *cx_base = J->coeffs;
    const float *cy_base = cx_base + (size_t)12u * lx;
    const float *cz_base = cy_base + (size_t)12u * ly;

    const float *bx_h = lx > 0u ? (cx_base + (size_t)6u * lx) : NULL;
    const float *cx_h = lx > 0u ? (cx_base + (size_t)8u * lx) : NULL;
    const float *ikx_h = lx > 0u ? (cx_base + (size_t)10u * lx) : NULL;

    const float *by_h = ly > 0u ? (cy_base + (size_t)6u * ly) : NULL;
    const float *cy_h = ly > 0u ? (cy_base + (size_t)8u * ly) : NULL;
    const float *iky_h = ly > 0u ? (cy_base + (size_t)10u * ly) : NULL;

    const float *bz_h = lz > 0u ? (cz_base + (size_t)6u * lz) : NULL;
    const float *cz_h = lz > 0u ? (cz_base + (size_t)8u * lz) : NULL;
    const float *ikz_h = lz > 0u ? (cz_base + (size_t)10u * lz) : NULL;

    float *psi_hy_x = J->psi + J->L.x_off_floats;
    float *psi_hz_x = psi_hy_x + J->L.x_comp_floats;
    float *psi_hx_y = J->psi + J->L.y_off_floats;
    float *psi_hz_y = psi_hx_y + J->L.y_comp_floats;
    float *psi_hx_z = J->psi + J->L.z_off_floats;
    float *psi_hy_z = psi_hx_z + J->L.z_comp_floats;

    const uint64_t total_rows = (uint64_t)(J->z_end - J->z_start) * ny;
    const uint64_t r0 = (total_rows * part) / J->parts;
    const uint64_t r1 = (total_rows * (part + 1u)) / J->parts;

    const float32x4_t v_idx = vdupq_n_f32(inv_dx);
    const float32x4_t v_idy = vdupq_n_f32(inv_dy);
    const float32x4_t v_idz = vdupq_n_f32(inv_dz);
    const float32x4_t v_da_u = vdupq_n_f32(D->da);
    const float32x4_t v_db_u = vdupq_n_f32(D->db);

    for (uint64_t r = r0; r < r1; r++) {
        const uint32_t z = J->z_start + (uint32_t)(r / ny);
        const uint32_t y = (uint32_t)(r % ny);
        const size_t row_off = (size_t)z * plane + (size_t)y * nx;
        const int has_yp = (y + 1u < ny);
        const int has_zp = (z + 1u < nz);
        const size_t yp_off =
            has_yp ? ((size_t)z * plane + (size_t)(y + 1u) * nx) : 0u;
        const size_t zp_off =
            has_zp ? ((size_t)(z + 1u) * plane + (size_t)y * nx) : 0u;

        const int in_py = (ly > 0u) && (y < ly || y >= ny - ly);
        const int in_pz = (lz > 0u) && (z < lz || z >= nz - lz);
        const uint32_t iy = in_py ? (y < ly ? y : (ly + y - (ny - ly))) : 0u;
        const uint32_t iz = in_pz ? (z < lz ? z : (lz + z - (nz - lz))) : 0u;
        const size_t y_slab_row =
            in_py ? (((size_t)z * (2u * ly) + iy) * nx) : 0u;
        const size_t z_slab_row = in_pz ? (((size_t)iz * ny + y) * nx) : 0u;
        const size_t x_slab_row =
            lx > 0u ? (((size_t)z * ny + y) * (2u * lx)) : 0u;

        const float *ex_r = ex_b + row_off;
        const float *ey_r = ey_b + row_off;
        const float *ez_r = ez_b + row_off;
        const float *ex_yp = has_yp ? (ex_b + yp_off) : NULL;
        const float *ez_yp = has_yp ? (ez_b + yp_off) : NULL;
        const float *ex_zp = has_zp ? (ex_b + zp_off) : NULL;
        const float *ey_zp = has_zp ? (ey_b + zp_off) : NULL;
        float *hx_r = hx_b + row_off;
        float *hy_r = hy_b + row_off;
        float *hz_r = hz_b + row_off;

        // Pure interior fast path when neither Y nor Z is in PML.
        if (!in_py && !in_pz && has_yp && has_zp) {
            const uint32_t x_int_lo = lx;
            const uint32_t x_int_hi =
                (lx > 0u) ? (nx - lx) : (nx > 0u ? nx - 1u : 0u);

            // Low X PML
            for (uint32_t x = 0u; x < x_int_lo; x++) {
                const size_t idx = row_off + x;
                const int has_xp = (x + 1u < nx);
                const float dey_dx =
                    ((has_xp ? ey_r[x + 1u] : 0.0f) - ey_r[x]) * inv_dx;
                const float dez_dx =
                    ((has_xp ? ez_r[x + 1u] : 0.0f) - ez_r[x]) * inv_dx;
                const float dex_dy = (ex_yp[x] - ex_r[x]) * inv_dy;
                const float dez_dy = (ez_yp[x] - ez_r[x]) * inv_dy;
                const float dex_dz = (ex_zp[x] - ex_r[x]) * inv_dz;
                const float dey_dz = (ey_zp[x] - ey_r[x]) * inv_dz;

                const size_t xi = x_slab_row + x;
                const float phy =
                    fmaf(bx_h[x], psi_hy_x[xi], cx_h[x] * dez_dx);
                const float phz =
                    fmaf(bx_h[x], psi_hz_x[xi], cx_h[x] * dey_dx);
                psi_hy_x[xi] = phy;
                psi_hz_x[xi] = phz;

                const float d_ez_dx = fmaf(ikx_h[x], dez_dx, phy);
                const float d_ey_dx = fmaf(ikx_h[x], dey_dx, phz);
                float dax, day, daz, dbx, dby, dbz;
                load_mat_scalar(mm, mh, n, idx, D->da, D->db, &dax, &day, &daz,
                                &dbx, &dby, &dbz);
                hx_r[x] = fmaf(dax, hx_r[x], -dbx * (dez_dy - dey_dz));
                hy_r[x] = fmaf(day, hy_r[x], -dby * (dex_dz - d_ez_dx));
                hz_r[x] = fmaf(daz, hz_r[x], -dbz * (d_ey_dx - dex_dy));
            }

            // Interior branch-free NEON segment
            uint32_t x = x_int_lo;
            const uint32_t x_vec_lim =
                (x_int_hi < nx ? x_int_hi : (nx > 0u ? nx - 1u : 0u));
            for (; x + 4u <= x_vec_lim; x += 4u) {
                const size_t idx = row_off + x;
                float32x4_t ex0 = vld1q_f32(ex_r + x);
                float32x4_t ey0 = vld1q_f32(ey_r + x);
                float32x4_t ez0 = vld1q_f32(ez_r + x);
                float32x4_t exy = vld1q_f32(ex_yp + x);
                float32x4_t ezy = vld1q_f32(ez_yp + x);
                float32x4_t exz = vld1q_f32(ex_zp + x);
                float32x4_t eyz = vld1q_f32(ey_zp + x);
                float32x4_t eyx = vld1q_f32(ey_r + x + 1u);
                float32x4_t ezx = vld1q_f32(ez_r + x + 1u);

                float32x4_t curl_x =
                    vfmsq_f32(vmulq_f32(vsubq_f32(ezy, ez0), v_idy),
                              vsubq_f32(eyz, ey0), v_idz);
                float32x4_t curl_y =
                    vfmsq_f32(vmulq_f32(vsubq_f32(exz, ex0), v_idz),
                              vsubq_f32(ezx, ez0), v_idx);
                float32x4_t curl_z =
                    vfmsq_f32(vmulq_f32(vsubq_f32(eyx, ey0), v_idx),
                              vsubq_f32(exy, ex0), v_idy);

                float32x4_t dax, day, daz, dbx, dby, dbz;
                if (mm == BM_EM_MAT_UNIFORM) {
                    dax = day = daz = v_da_u;
                    dbx = dby = dbz = v_db_u;
                } else if (mm == BM_EM_MAT_ISOTROPIC) {
                    dax = day = daz = vld1q_f32(mh + idx);
                    dbx = dby = dbz = vld1q_f32(mh + n + idx);
                } else {
                    dax = vld1q_f32(mh + idx);
                    day = vld1q_f32(mh + n + idx);
                    daz = vld1q_f32(mh + 2u * n + idx);
                    dbx = vld1q_f32(mh + 3u * n + idx);
                    dby = vld1q_f32(mh + 4u * n + idx);
                    dbz = vld1q_f32(mh + 5u * n + idx);
                }
                vst1q_f32(hx_r + x,
                          vfmsq_f32(vmulq_f32(dax, vld1q_f32(hx_r + x)), dbx,
                                    curl_x));
                vst1q_f32(hy_r + x,
                          vfmsq_f32(vmulq_f32(day, vld1q_f32(hy_r + x)), dby,
                                    curl_y));
                vst1q_f32(hz_r + x,
                          vfmsq_f32(vmulq_f32(daz, vld1q_f32(hz_r + x)), dbz,
                                    curl_z));
            }
            // Remaining interior + high X PML
            for (; x < nx; x++) {
                const size_t idx = row_off + x;
                const int has_xp = (x + 1u < nx);
                const float dey_dx =
                    ((has_xp ? ey_r[x + 1u] : 0.0f) - ey_r[x]) * inv_dx;
                const float dez_dx =
                    ((has_xp ? ez_r[x + 1u] : 0.0f) - ez_r[x]) * inv_dx;
                const float dex_dy = (ex_yp[x] - ex_r[x]) * inv_dy;
                const float dez_dy = (ez_yp[x] - ez_r[x]) * inv_dy;
                const float dex_dz = (ex_zp[x] - ex_r[x]) * inv_dz;
                const float dey_dz = (ey_zp[x] - ey_r[x]) * inv_dz;

                float d_ez_dx = dez_dx;
                float d_ey_dx = dey_dx;
                if (lx > 0u && x >= nx - lx) {
                    const uint32_t ix = lx + x - (nx - lx);
                    const size_t xi = x_slab_row + ix;
                    const float phy =
                        fmaf(bx_h[ix], psi_hy_x[xi], cx_h[ix] * dez_dx);
                    const float phz =
                        fmaf(bx_h[ix], psi_hz_x[xi], cx_h[ix] * dey_dx);
                    psi_hy_x[xi] = phy;
                    psi_hz_x[xi] = phz;
                    d_ez_dx = fmaf(ikx_h[ix], dez_dx, phy);
                    d_ey_dx = fmaf(ikx_h[ix], dey_dx, phz);
                }
                float dax, day, daz, dbx, dby, dbz;
                load_mat_scalar(mm, mh, n, idx, D->da, D->db, &dax, &day, &daz,
                                &dbx, &dby, &dbz);
                hx_r[x] = fmaf(dax, hx_r[x], -dbx * (dez_dy - dey_dz));
                hy_r[x] = fmaf(day, hy_r[x], -dby * (dex_dz - d_ez_dx));
                hz_r[x] = fmaf(daz, hz_r[x], -dbz * (d_ey_dx - dex_dy));
            }
            continue;
        }

        // General PML row (in Y-PML, Z-PML, or boundary row).
        for (uint32_t x = 0u; x < nx; x++) {
            const size_t idx = row_off + x;
            const int has_xp = (x + 1u < nx);
            const float dey_dx =
                ((has_xp ? ey_r[x + 1u] : 0.0f) - ey_r[x]) * inv_dx;
            const float dez_dx =
                ((has_xp ? ez_r[x + 1u] : 0.0f) - ez_r[x]) * inv_dx;
            const float dex_dy =
                ((has_yp ? ex_yp[x] : 0.0f) - ex_r[x]) * inv_dy;
            const float dez_dy =
                ((has_yp ? ez_yp[x] : 0.0f) - ez_r[x]) * inv_dy;
            const float dex_dz =
                ((has_zp ? ex_zp[x] : 0.0f) - ex_r[x]) * inv_dz;
            const float dey_dz =
                ((has_zp ? ey_zp[x] : 0.0f) - ey_r[x]) * inv_dz;

            float d_ez_dx = dez_dx, d_ey_dx = dey_dx;
            if (lx > 0u && (x < lx || x >= nx - lx)) {
                const uint32_t ix = (x < lx) ? x : (lx + x - (nx - lx));
                const size_t xi = x_slab_row + ix;
                const float phy =
                    fmaf(bx_h[ix], psi_hy_x[xi], cx_h[ix] * dez_dx);
                const float phz =
                    fmaf(bx_h[ix], psi_hz_x[xi], cx_h[ix] * dey_dx);
                psi_hy_x[xi] = phy;
                psi_hz_x[xi] = phz;
                d_ez_dx = fmaf(ikx_h[ix], dez_dx, phy);
                d_ey_dx = fmaf(ikx_h[ix], dey_dx, phz);
            }

            float d_ez_dy = dez_dy, d_ex_dy = dex_dy;
            if (in_py) {
                const size_t yi = y_slab_row + x;
                const float phx =
                    fmaf(by_h[iy], psi_hx_y[yi], cy_h[iy] * dez_dy);
                const float phz =
                    fmaf(by_h[iy], psi_hz_y[yi], cy_h[iy] * dex_dy);
                psi_hx_y[yi] = phx;
                psi_hz_y[yi] = phz;
                d_ez_dy = fmaf(iky_h[iy], dez_dy, phx);
                d_ex_dy = fmaf(iky_h[iy], dex_dy, phz);
            }

            float d_ey_dz = dey_dz, d_ex_dz = dex_dz;
            if (in_pz) {
                const size_t zi = z_slab_row + x;
                const float phx =
                    fmaf(bz_h[iz], psi_hx_z[zi], cz_h[iz] * dey_dz);
                const float phy =
                    fmaf(bz_h[iz], psi_hy_z[zi], cz_h[iz] * dex_dz);
                psi_hx_z[zi] = phx;
                psi_hy_z[zi] = phy;
                d_ey_dz = fmaf(ikz_h[iz], dey_dz, phx);
                d_ex_dz = fmaf(ikz_h[iz], dex_dz, phy);
            }

            float dax, day, daz, dbx, dby, dbz;
            load_mat_scalar(mm, mh, n, idx, D->da, D->db, &dax, &day, &daz,
                            &dbx, &dby, &dbz);
            hx_r[x] = fmaf(dax, hx_r[x], -dbx * (d_ez_dy - d_ey_dz));
            hy_r[x] = fmaf(day, hy_r[x], -dby * (d_ex_dz - d_ez_dx));
            hz_r[x] = fmaf(daz, hz_r[x], -dbz * (d_ey_dx - d_ex_dy));
        }
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_em_cpml_h_step_zrange(const bm_em_cpml_desc *desc, const float *e,
                             float *h, const float *mat_h, float *psi,
                             const float *coeffs, uint32_t z_start,
                             uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return;
    }
    bm_em_cpml_layout L;
    bm_em_cpml_compute_layout(desc, &L);
    const uint64_t rows = (uint64_t)(z_end - z_start) * desc->fdtd.ny;
    const uint64_t cells = rows * desc->fdtd.nx;
    const uint32_t parts =
        cells < 8192u ? 1u : resolve_threads(threads, rows, 4u);
    cpml_h_job job = {desc, L,       e,       h,     mat_h,
                      psi,  coeffs,  z_start, z_end, parts};
    if (parts <= 1u) {
        cpml_h_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpml_h_worker, &job, parts);
    }
}

typedef struct cpml_e_job {
    const bm_em_cpml_desc *desc;
    bm_em_cpml_layout L;
    float *e;
    const float *h;
    const float *mat_e;
    const float *j_src;
    float *psi;
    const float *coeffs;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} cpml_e_job;

static void cpml_e_worker(void *vctx, uint32_t part)
{
    const cpml_e_job *J = (const cpml_e_job *)vctx;
    const bm_em_cpml_desc *C = J->desc;
    const bm_em_fdtd_desc *D = &C->fdtd;
    const uint32_t nx = D->nx;
    const uint32_t ny = D->ny;
    const uint32_t nz = D->nz;
    const uint32_t lx = C->pml_x;
    const uint32_t ly = C->pml_y;
    const uint32_t lz = C->pml_z;
    const size_t plane = (size_t)nx * ny;
    const size_t n = plane * nz;
    const float inv_dx = 1.0f / D->dx;
    const float inv_dy = 1.0f / D->dy;
    const float inv_dz = 1.0f / D->dz;
    const bm_em_mat_mode mm = D->e_mat_mode;
    const int has_j = (J->j_src != NULL);
    const int hard_j = has_j && (D->src_mode == BM_EM_SRC_HARD);

    float *ex_b = J->e;
    float *ey_b = J->e + n;
    float *ez_b = J->e + 2u * n;
    const float *hx_b = J->h;
    const float *hy_b = J->h + n;
    const float *hz_b = J->h + 2u * n;
    const float *me = J->mat_e;
    const float *jx_b = has_j ? J->j_src : NULL;
    const float *jy_b = has_j ? (J->j_src + n) : NULL;
    const float *jz_b = has_j ? (J->j_src + 2u * n) : NULL;

    const float *cx_base = J->coeffs;
    const float *cy_base = cx_base + (size_t)12u * lx;
    const float *cz_base = cy_base + (size_t)12u * ly;

    const float *bx_e = lx > 0u ? cx_base : NULL;
    const float *cx_e = lx > 0u ? (cx_base + (size_t)2u * lx) : NULL;
    const float *ikx_e = lx > 0u ? (cx_base + (size_t)4u * lx) : NULL;

    const float *by_e = ly > 0u ? cy_base : NULL;
    const float *cy_e = ly > 0u ? (cy_base + (size_t)2u * ly) : NULL;
    const float *iky_e = ly > 0u ? (cy_base + (size_t)4u * ly) : NULL;

    const float *bz_e = lz > 0u ? cz_base : NULL;
    const float *cz_e = lz > 0u ? (cz_base + (size_t)2u * lz) : NULL;
    const float *ikz_e = lz > 0u ? (cz_base + (size_t)4u * lz) : NULL;

    float *psi_ey_x = J->psi + J->L.x_off_floats + 2u * J->L.x_comp_floats;
    float *psi_ez_x = psi_ey_x + J->L.x_comp_floats;
    float *psi_ex_y = J->psi + J->L.y_off_floats + 2u * J->L.y_comp_floats;
    float *psi_ez_y = psi_ex_y + J->L.y_comp_floats;
    float *psi_ex_z = J->psi + J->L.z_off_floats + 2u * J->L.z_comp_floats;
    float *psi_ey_z = psi_ex_z + J->L.z_comp_floats;

    const uint64_t total_rows = (uint64_t)(J->z_end - J->z_start) * ny;
    const uint64_t r0 = (total_rows * part) / J->parts;
    const uint64_t r1 = (total_rows * (part + 1u)) / J->parts;

    const float32x4_t v_idx = vdupq_n_f32(inv_dx);
    const float32x4_t v_idy = vdupq_n_f32(inv_dy);
    const float32x4_t v_idz = vdupq_n_f32(inv_dz);
    const float32x4_t v_ca_u = vdupq_n_f32(D->ca);
    const float32x4_t v_cb_u = vdupq_n_f32(D->cb);

    for (uint64_t r = r0; r < r1; r++) {
        const uint32_t z = J->z_start + (uint32_t)(r / ny);
        const uint32_t y = (uint32_t)(r % ny);
        const size_t row_off = (size_t)z * plane + (size_t)y * nx;
        const size_t ym_off =
            (y > 0u) ? ((size_t)z * plane + (size_t)(y - 1u) * nx) : 0u;
        const size_t zm_off =
            (z > 0u) ? ((size_t)(z - 1u) * plane + (size_t)y * nx) : 0u;

        const int in_py = (ly > 0u) && (y < ly || y >= ny - ly);
        const int in_pz = (lz > 0u) && (z < lz || z >= nz - lz);
        const uint32_t iy = in_py ? (y < ly ? y : (ly + y - (ny - ly))) : 0u;
        const uint32_t iz = in_pz ? (z < lz ? z : (lz + z - (nz - lz))) : 0u;
        const size_t y_slab_row =
            in_py ? (((size_t)z * (2u * ly) + iy) * nx) : 0u;
        const size_t z_slab_row = in_pz ? (((size_t)iz * ny + y) * nx) : 0u;
        const size_t x_slab_row =
            lx > 0u ? (((size_t)z * ny + y) * (2u * lx)) : 0u;

        float *ex_r = ex_b + row_off;
        float *ey_r = ey_b + row_off;
        float *ez_r = ez_b + row_off;
        const float *hx_r = hx_b + row_off;
        const float *hy_r = hy_b + row_off;
        const float *hz_r = hz_b + row_off;
        const float *hx_ym = (y > 0u) ? (hx_b + ym_off) : NULL;
        const float *hz_ym = (y > 0u) ? (hz_b + ym_off) : NULL;
        const float *hx_zm = (z > 0u) ? (hx_b + zm_off) : NULL;
        const float *hy_zm = (z > 0u) ? (hy_b + zm_off) : NULL;

        // Interior fast path: outside Y-PML, outside Z-PML, y > 0, z > 0.
        if (!in_py && !in_pz && y > 0u && z > 0u && !hard_j) {
            const uint32_t x_int_lo = lx > 0u ? lx : 1u;
            const uint32_t x_int_hi = (lx > 0u) ? (nx - lx) : nx;

            for (uint32_t x = 0u; x < x_int_lo && x < nx; x++) {
                const size_t idx = row_off + x;
                float cax, cay, caz, cbx, cby, cbz;
                load_mat_scalar(mm, me, n, idx, D->ca, D->cb, &cax, &cay, &caz,
                                &cbx, &cby, &cbz);
                const float jx = has_j ? jx_b[idx] : 0.0f;
                const float jy = has_j ? jy_b[idx] : 0.0f;
                const float jz = has_j ? jz_b[idx] : 0.0f;
                const float dhz_dy = (hz_r[x] - hz_ym[x]) * inv_dy;
                const float dhy_dz = (hy_r[x] - hy_zm[x]) * inv_dz;
                ex_r[x] = fmaf(cax, ex_r[x], cbx * (dhz_dy - dhy_dz - jx));
                if (x == 0u) {
                    ey_r[0] = 0.0f;
                    ez_r[0] = 0.0f;
                } else {
                    const float dhz_dx = (hz_r[x] - hz_r[x - 1u]) * inv_dx;
                    const float dhy_dx = (hy_r[x] - hy_r[x - 1u]) * inv_dx;
                    const float dhx_dz = (hx_r[x] - hx_zm[x]) * inv_dz;
                    const float dhx_dy = (hx_r[x] - hx_ym[x]) * inv_dy;
                    const size_t xi = x_slab_row + x;
                    const float pey =
                        fmaf(bx_e[x], psi_ey_x[xi], cx_e[x] * dhz_dx);
                    const float pez =
                        fmaf(bx_e[x], psi_ez_x[xi], cx_e[x] * dhy_dx);
                    psi_ey_x[xi] = pey;
                    psi_ez_x[xi] = pez;
                    const float d_hz_dx = fmaf(ikx_e[x], dhz_dx, pey);
                    const float d_hy_dx = fmaf(ikx_e[x], dhy_dx, pez);
                    ey_r[x] = fmaf(cay, ey_r[x], cby * (dhx_dz - d_hz_dx - jy));
                    ez_r[x] = fmaf(caz, ez_r[x], cbz * (d_hy_dx - dhx_dy - jz));
                }
            }

            uint32_t x = x_int_lo;
            for (; x + 4u <= x_int_hi; x += 4u) {
                const size_t idx = row_off + x;
                float32x4_t hx0 = vld1q_f32(hx_r + x);
                float32x4_t hy0 = vld1q_f32(hy_r + x);
                float32x4_t hz0 = vld1q_f32(hz_r + x);
                float32x4_t hxy = vld1q_f32(hx_ym + x);
                float32x4_t hzy = vld1q_f32(hz_ym + x);
                float32x4_t hxz = vld1q_f32(hx_zm + x);
                float32x4_t hyz = vld1q_f32(hy_zm + x);
                float32x4_t hyx = vld1q_f32(hy_r + x - 1u);
                float32x4_t hzx = vld1q_f32(hz_r + x - 1u);

                float32x4_t cx =
                    vfmsq_f32(vmulq_f32(vsubq_f32(hz0, hzy), v_idy),
                              vsubq_f32(hy0, hyz), v_idz);
                float32x4_t cy =
                    vfmsq_f32(vmulq_f32(vsubq_f32(hx0, hxz), v_idz),
                              vsubq_f32(hz0, hzx), v_idx);
                float32x4_t cz =
                    vfmsq_f32(vmulq_f32(vsubq_f32(hy0, hyx), v_idx),
                              vsubq_f32(hx0, hxy), v_idy);
                if (has_j) {
                    cx = vsubq_f32(cx, vld1q_f32(jx_b + idx));
                    cy = vsubq_f32(cy, vld1q_f32(jy_b + idx));
                    cz = vsubq_f32(cz, vld1q_f32(jz_b + idx));
                }
                float32x4_t cax, cay, caz, cbx, cby, cbz;
                if (mm == BM_EM_MAT_UNIFORM) {
                    cax = cay = caz = v_ca_u;
                    cbx = cby = cbz = v_cb_u;
                } else if (mm == BM_EM_MAT_ISOTROPIC) {
                    cax = cay = caz = vld1q_f32(me + idx);
                    cbx = cby = cbz = vld1q_f32(me + n + idx);
                } else {
                    cax = vld1q_f32(me + idx);
                    cay = vld1q_f32(me + n + idx);
                    caz = vld1q_f32(me + 2u * n + idx);
                    cbx = vld1q_f32(me + 3u * n + idx);
                    cby = vld1q_f32(me + 4u * n + idx);
                    cbz = vld1q_f32(me + 5u * n + idx);
                }
                vst1q_f32(ex_r + x,
                          vfmaq_f32(vmulq_f32(cax, vld1q_f32(ex_r + x)), cbx,
                                    cx));
                vst1q_f32(ey_r + x,
                          vfmaq_f32(vmulq_f32(cay, vld1q_f32(ey_r + x)), cby,
                                    cy));
                vst1q_f32(ez_r + x,
                          vfmaq_f32(vmulq_f32(caz, vld1q_f32(ez_r + x)), cbz,
                                    cz));
            }

            for (; x < nx; x++) {
                const size_t idx = row_off + x;
                float cax, cay, caz, cbx, cby, cbz;
                load_mat_scalar(mm, me, n, idx, D->ca, D->cb, &cax, &cay, &caz,
                                &cbx, &cby, &cbz);
                const float jx = has_j ? jx_b[idx] : 0.0f;
                const float jy = has_j ? jy_b[idx] : 0.0f;
                const float jz = has_j ? jz_b[idx] : 0.0f;
                const float dhz_dy = (hz_r[x] - hz_ym[x]) * inv_dy;
                const float dhy_dz = (hy_r[x] - hy_zm[x]) * inv_dz;
                const float dhx_dz = (hx_r[x] - hx_zm[x]) * inv_dz;
                const float dhx_dy = (hx_r[x] - hx_ym[x]) * inv_dy;
                const float dhz_dx = (hz_r[x] - hz_r[x - 1u]) * inv_dx;
                const float dhy_dx = (hy_r[x] - hy_r[x - 1u]) * inv_dx;
                float d_hz_dx = dhz_dx, d_hy_dx = dhy_dx;
                if (lx > 0u && x >= nx - lx) {
                    const uint32_t ix = lx + x - (nx - lx);
                    const size_t xi = x_slab_row + ix;
                    const float pey =
                        fmaf(bx_e[ix], psi_ey_x[xi], cx_e[ix] * dhz_dx);
                    const float pez =
                        fmaf(bx_e[ix], psi_ez_x[xi], cx_e[ix] * dhy_dx);
                    psi_ey_x[xi] = pey;
                    psi_ez_x[xi] = pez;
                    d_hz_dx = fmaf(ikx_e[ix], dhz_dx, pey);
                    d_hy_dx = fmaf(ikx_e[ix], dhy_dx, pez);
                }
                ex_r[x] = fmaf(cax, ex_r[x], cbx * (dhz_dy - dhy_dz - jx));
                ey_r[x] = fmaf(cay, ey_r[x], cby * (dhx_dz - d_hz_dx - jy));
                ez_r[x] = fmaf(caz, ez_r[x], cbz * (d_hy_dx - dhx_dy - jz));
            }
            continue;
        }

        // General CPML row (Y-PML, Z-PML, boundary row, or hard source).
        for (uint32_t x = 0u; x < nx; x++) {
            const size_t idx = row_off + x;
            float cax, cay, caz, cbx, cby, cbz;
            load_mat_scalar(mm, me, n, idx, D->ca, D->cb, &cax, &cay, &caz,
                            &cbx, &cby, &cbz);
            const float jx = has_j ? jx_b[idx] : 0.0f;
            const float jy = has_j ? jy_b[idx] : 0.0f;
            const float jz = has_j ? jz_b[idx] : 0.0f;

            const int in_px = (lx > 0u) && (x < lx || x >= nx - lx);
            const uint32_t ix =
                in_px ? (x < lx ? x : (lx + x - (nx - lx))) : 0u;

            // Ex: active when y > 0 && z > 0
            if (y == 0u || z == 0u) {
                ex_r[x] = 0.0f;
            } else {
                const float dhz_dy = (hz_r[x] - hz_ym[x]) * inv_dy;
                const float dhy_dz = (hy_r[x] - hy_zm[x]) * inv_dz;
                float d_hz_dy = dhz_dy, d_hy_dz = dhy_dz;
                if (in_py) {
                    const size_t yi = y_slab_row + x;
                    const float pex =
                        fmaf(by_e[iy], psi_ex_y[yi], cy_e[iy] * dhz_dy);
                    psi_ex_y[yi] = pex;
                    d_hz_dy = fmaf(iky_e[iy], dhz_dy, pex);
                }
                if (in_pz) {
                    const size_t zi = z_slab_row + x;
                    const float pex =
                        fmaf(bz_e[iz], psi_ex_z[zi], cz_e[iz] * dhy_dz);
                    psi_ex_z[zi] = pex;
                    d_hy_dz = fmaf(ikz_e[iz], dhy_dz, pex);
                }
                if (hard_j && jx != 0.0f) {
                    ex_r[x] = jx;
                } else {
                    ex_r[x] = fmaf(cax, ex_r[x],
                                   cbx * (d_hz_dy - d_hy_dz -
                                          (hard_j ? 0.0f : jx)));
                }
            }

            // Ey: active when x > 0 && z > 0
            if (x == 0u || z == 0u) {
                ey_r[x] = 0.0f;
            } else {
                const float dhx_dz = (hx_r[x] - hx_zm[x]) * inv_dz;
                const float dhz_dx = (hz_r[x] - hz_r[x - 1u]) * inv_dx;
                float d_hx_dz = dhx_dz, d_hz_dx = dhz_dx;
                if (in_pz) {
                    const size_t zi = z_slab_row + x;
                    const float pey =
                        fmaf(bz_e[iz], psi_ey_z[zi], cz_e[iz] * dhx_dz);
                    psi_ey_z[zi] = pey;
                    d_hx_dz = fmaf(ikz_e[iz], dhx_dz, pey);
                }
                if (in_px) {
                    const size_t xi = x_slab_row + ix;
                    const float pey =
                        fmaf(bx_e[ix], psi_ey_x[xi], cx_e[ix] * dhz_dx);
                    psi_ey_x[xi] = pey;
                    d_hz_dx = fmaf(ikx_e[ix], dhz_dx, pey);
                }
                if (hard_j && jy != 0.0f) {
                    ey_r[x] = jy;
                } else {
                    ey_r[x] = fmaf(cay, ey_r[x],
                                   cby * (d_hx_dz - d_hz_dx -
                                          (hard_j ? 0.0f : jy)));
                }
            }

            // Ez: active when x > 0 && y > 0
            if (x == 0u || y == 0u) {
                ez_r[x] = 0.0f;
            } else {
                const float dhy_dx = (hy_r[x] - hy_r[x - 1u]) * inv_dx;
                const float dhx_dy = (hx_r[x] - hx_ym[x]) * inv_dy;
                float d_hy_dx = dhy_dx, d_hx_dy = dhx_dy;
                if (in_px) {
                    const size_t xi = x_slab_row + ix;
                    const float pez =
                        fmaf(bx_e[ix], psi_ez_x[xi], cx_e[ix] * dhy_dx);
                    psi_ez_x[xi] = pez;
                    d_hy_dx = fmaf(ikx_e[ix], dhy_dx, pez);
                }
                if (in_py) {
                    const size_t yi = y_slab_row + x;
                    const float pez =
                        fmaf(by_e[iy], psi_ez_y[yi], cy_e[iy] * dhx_dy);
                    psi_ez_y[yi] = pez;
                    d_hx_dy = fmaf(iky_e[iy], dhx_dy, pez);
                }
                if (hard_j && jz != 0.0f) {
                    ez_r[x] = jz;
                } else {
                    ez_r[x] = fmaf(caz, ez_r[x],
                                   cbz * (d_hy_dx - d_hx_dy -
                                          (hard_j ? 0.0f : jz)));
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_em_cpml_e_step_zrange(const bm_em_cpml_desc *desc, float *e,
                             const float *h, const float *mat_e,
                             const float *j_src, float *psi,
                             const float *coeffs, uint32_t z_start,
                             uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return;
    }
    bm_em_cpml_layout L;
    bm_em_cpml_compute_layout(desc, &L);
    const uint64_t rows = (uint64_t)(z_end - z_start) * desc->fdtd.ny;
    const uint64_t cells = rows * desc->fdtd.nx;
    const uint32_t parts =
        cells < 8192u ? 1u : resolve_threads(threads, rows, 4u);
    cpml_e_job job = {desc,  L,      e,       h,     mat_e, j_src,
                      psi,   coeffs, z_start, z_end, parts};
    if (parts <= 1u) {
        cpml_e_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpml_e_worker, &job, parts);
    }
}

bm_status bm_cpu_em_cpml_step_f32(const bm_em_cpml_desc *desc, float *e_io,
                                  float *h_io, const float *mat_e,
                                  const float *mat_h, const float *j_src,
                                  float *cpml_psi_io, const float *cpml_coeffs,
                                  const bm_em_params *params)
{
    bm_status st = bm_em_cpml_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_em_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (e_io == NULL || h_io == NULL || cpml_psi_io == NULL ||
        cpml_coeffs == NULL) {
        return BM_ERR_ARG;
    }
    const bm_em_fdtd_desc *D = &desc->fdtd;
    if ((D->e_mat_mode == BM_EM_MAT_UNIFORM && mat_e != NULL) ||
        (D->e_mat_mode != BM_EM_MAT_UNIFORM && mat_e == NULL) ||
        (D->h_mat_mode == BM_EM_MAT_UNIFORM && mat_h != NULL) ||
        (D->h_mat_mode != BM_EM_MAT_UNIFORM && mat_h == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t f_bytes = bm_em_field_bytes(D->nx, D->ny, D->nz);
    const size_t me_bytes =
        bm_em_mat_bytes(D->nx, D->ny, D->nz, D->e_mat_mode);
    const size_t mh_bytes =
        bm_em_mat_bytes(D->nx, D->ny, D->nz, D->h_mat_mode);
    const size_t psi_bytes = bm_em_cpml_psi_bytes(desc);
    const size_t cf_bytes = bm_em_cpml_coeffs_bytes(desc);

    const void *outs[3] = {e_io, h_io, cpml_psi_io};
    const size_t out_sz[3] = {f_bytes, f_bytes, psi_bytes};
    for (int i = 0; i < 3; i++) {
        for (int k = i + 1; k < 3; k++) {
            if (ranges_overlap(outs[i], out_sz[i], outs[k], out_sz[k])) {
                return BM_ERR_ARG;
            }
        }
        if (ranges_overlap(outs[i], out_sz[i], mat_e, me_bytes) ||
            ranges_overlap(outs[i], out_sz[i], mat_h, mh_bytes) ||
            (j_src != NULL &&
             ranges_overlap(outs[i], out_sz[i], j_src, f_bytes)) ||
            ranges_overlap(outs[i], out_sz[i], cpml_coeffs, cf_bytes)) {
            return BM_ERR_ARG;
        }
    }
    const uint32_t threads = params ? params->threads : 0u;
    for (uint32_t s = 0u; s < D->n_steps; s++) {
        bm_cpu_em_cpml_h_step_zrange(desc, e_io, h_io, mat_h, cpml_psi_io,
                                     cpml_coeffs, 0u, D->nz, threads);
        bm_cpu_em_cpml_e_step_zrange(desc, e_io, h_io, mat_e, j_src,
                                     cpml_psi_io, cpml_coeffs, 0u, D->nz,
                                     threads);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Multi-Pole Drude-Lorentz ADE Dispersive E Update (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct ade_e_job {
    const bm_em_ade_desc *desc;
    bm_em_ade_coeffs C;
    float *e;
    const float *h;
    const float *mat_e;
    const float *j_src;
    float *ade_state;
    const uint8_t *disp_mask;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} ade_e_job;

static void ade_e_worker(void *vctx, uint32_t part)
{
    const ade_e_job *J = (const ade_e_job *)vctx;
    const bm_em_ade_desc *A = J->desc;
    const bm_em_fdtd_desc *D = &A->fdtd;
    const bm_em_ade_coeffs *C = &J->C;
    const uint32_t nx = D->nx;
    const uint32_t ny = D->ny;
    const uint32_t nz = D->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t n = plane * nz;
    const uint32_t bx = A->x1 - A->x0;
    const uint32_t by = A->y1 - A->y0;
    const uint32_t bz = A->z1 - A->z0;
    const size_t b_plane = (size_t)bx * by;
    const size_t b_vol = b_plane * bz;

    const float inv_dx = 1.0f / D->dx;
    const float inv_dy = 1.0f / D->dy;
    const float inv_dz = 1.0f / D->dz;
    const int periodic = (D->bc == BM_EM_BC_PERIODIC);
    const bm_em_mat_mode mm = D->e_mat_mode;
    const int has_j = (J->j_src != NULL);
    const int hard_j = has_j && (D->src_mode == BM_EM_SRC_HARD);
    const uint8_t *mask = J->disp_mask;

    float *ex_b = J->e;
    float *ey_b = J->e + n;
    float *ez_b = J->e + 2u * n;
    const float *hx_b = J->h;
    const float *hy_b = J->h + n;
    const float *hz_b = J->h + 2u * n;
    const float *me = J->mat_e;
    const float *jx_b = has_j ? J->j_src : NULL;
    const float *jy_b = has_j ? (J->j_src + n) : NULL;
    const float *jz_b = has_j ? (J->j_src + 2u * n) : NULL;
    float *st_b = J->ade_state;

    const uint64_t total_rows = (uint64_t)(J->z_end - J->z_start) * ny;
    const uint64_t r0 = (total_rows * part) / J->parts;
    const uint64_t r1 = (total_rows * (part + 1u)) / J->parts;

    const float32x4_t v_idx = vdupq_n_f32(inv_dx);
    const float32x4_t v_idy = vdupq_n_f32(inv_dy);
    const float32x4_t v_idz = vdupq_n_f32(inv_dz);
    const float32x4_t v_ca_ade = vdupq_n_f32(C->ca_ade);
    const float32x4_t v_cb_ade = vdupq_n_f32(C->cb_ade);
    const float32x4_t v_dth = vdupq_n_f32(C->dt_half);
    const float32x4_t v_half = vdupq_n_f32(0.5f);

    for (uint64_t r = r0; r < r1; r++) {
        const uint32_t z = J->z_start + (uint32_t)(r / ny);
        const uint32_t y = (uint32_t)(r % ny);
        const size_t row_off = (size_t)z * plane + (size_t)y * nx;
        const uint32_t ym = (y > 0u) ? (y - 1u) : (ny - 1u);
        const uint32_t zm = (z > 0u) ? (z - 1u) : (nz - 1u);
        const size_t ym_off = (size_t)z * plane + (size_t)ym * nx;
        const size_t zm_off = (size_t)zm * plane + (size_t)y * nx;

        const int in_box_yz =
            (z >= A->z0 && z < A->z1 && y >= A->y0 && y < A->y1);
        const size_t b_row_off =
            in_box_yz
                ? ((size_t)(z - A->z0) * b_plane + (size_t)(y - A->y0) * bx)
                : 0u;

        float *ex_r = ex_b + row_off;
        float *ey_r = ey_b + row_off;
        float *ez_r = ez_b + row_off;
        const float *hx_r = hx_b + row_off;
        const float *hy_r = hy_b + row_off;
        const float *hz_r = hz_b + row_off;
        const float *hx_ym = hx_b + ym_off;
        const float *hz_ym = hz_b + ym_off;
        const float *hx_zm = hx_b + zm_off;
        const float *hy_zm = hy_b + zm_off;

        // NEON fast path inside unmasked dispersive subregion on interior rows.
        const int can_vec_disp = in_box_yz && (mask == NULL) && !hard_j &&
                                 (periodic || (y > 0u && z > 0u));

        for (uint32_t x = 0u; x < nx;) {
            if (can_vec_disp && x >= A->x0 && x >= 1u && x + 4u <= A->x1) {
                const size_t idx = row_off + x;
                const size_t bidx = b_row_off + (x - A->x0);
                float32x4_t hx0 = vld1q_f32(hx_r + x);
                float32x4_t hy0 = vld1q_f32(hy_r + x);
                float32x4_t hz0 = vld1q_f32(hz_r + x);
                float32x4_t hxy = vld1q_f32(hx_ym + x);
                float32x4_t hzy = vld1q_f32(hz_ym + x);
                float32x4_t hxz = vld1q_f32(hx_zm + x);
                float32x4_t hyz = vld1q_f32(hy_zm + x);
                float32x4_t hyx = vld1q_f32(hy_r + x - 1u);
                float32x4_t hzx = vld1q_f32(hz_r + x - 1u);

                float32x4_t cx =
                    vfmsq_f32(vmulq_f32(vsubq_f32(hz0, hzy), v_idy),
                              vsubq_f32(hy0, hyz), v_idz);
                float32x4_t cy =
                    vfmsq_f32(vmulq_f32(vsubq_f32(hx0, hxz), v_idz),
                              vsubq_f32(hz0, hzx), v_idx);
                float32x4_t cz =
                    vfmsq_f32(vmulq_f32(vsubq_f32(hy0, hyx), v_idx),
                              vsubq_f32(hx0, hxy), v_idy);
                if (has_j) {
                    cx = vsubq_f32(cx, vld1q_f32(jx_b + idx));
                    cy = vsubq_f32(cy, vld1q_f32(jy_b + idx));
                    cz = vsubq_f32(cz, vld1q_f32(jz_b + idx));
                }

                float32x4_t sum_jx = vdupq_n_f32(0.0f);
                float32x4_t sum_jy = vdupq_n_f32(0.0f);
                float32x4_t sum_jz = vdupq_n_f32(0.0f);
                for (uint32_t p = 0u; p < C->n_poles; p++) {
                    const size_t base = (size_t)C->plane_off[p] * b_vol + bidx;
                    const float32x4_t v_1pk = vdupq_n_f32(1.0f + C->kp[p]);
                    float32x4_t jpx = vld1q_f32(st_b + base);
                    float32x4_t jpy = vld1q_f32(st_b + base + b_vol);
                    float32x4_t jpz = vld1q_f32(st_b + base + 2u * b_vol);
                    float32x4_t tx = vmulq_f32(v_1pk, jpx);
                    float32x4_t ty = vmulq_f32(v_1pk, jpy);
                    float32x4_t tz = vmulq_f32(v_1pk, jpz);
                    if (C->is_lorentz[p]) {
                        const float32x4_t v_gp = vdupq_n_f32(C->gp[p]);
                        tx = vfmaq_f32(tx, v_gp,
                                       vld1q_f32(st_b + base + 3u * b_vol));
                        ty = vfmaq_f32(ty, v_gp,
                                       vld1q_f32(st_b + base + 4u * b_vol));
                        tz = vfmaq_f32(tz, v_gp,
                                       vld1q_f32(st_b + base + 5u * b_vol));
                    }
                    sum_jx = vfmaq_f32(sum_jx, v_half, tx);
                    sum_jy = vfmaq_f32(sum_jy, v_half, ty);
                    sum_jz = vfmaq_f32(sum_jz, v_half, tz);
                }

                float32x4_t ex_old = vld1q_f32(ex_r + x);
                float32x4_t ey_old = vld1q_f32(ey_r + x);
                float32x4_t ez_old = vld1q_f32(ez_r + x);
                float32x4_t ex_new = vfmaq_f32(vmulq_f32(v_ca_ade, ex_old),
                                               v_cb_ade, vsubq_f32(cx, sum_jx));
                float32x4_t ey_new = vfmaq_f32(vmulq_f32(v_ca_ade, ey_old),
                                               v_cb_ade, vsubq_f32(cy, sum_jy));
                float32x4_t ez_new = vfmaq_f32(vmulq_f32(v_ca_ade, ez_old),
                                               v_cb_ade, vsubq_f32(cz, sum_jz));
                vst1q_f32(ex_r + x, ex_new);
                vst1q_f32(ey_r + x, ey_new);
                vst1q_f32(ez_r + x, ez_new);

                float32x4_t esx = vaddq_f32(ex_new, ex_old);
                float32x4_t esy = vaddq_f32(ey_new, ey_old);
                float32x4_t esz = vaddq_f32(ez_new, ez_old);
                for (uint32_t p = 0u; p < C->n_poles; p++) {
                    const size_t base = (size_t)C->plane_off[p] * b_vol + bidx;
                    const float32x4_t v_kp = vdupq_n_f32(C->kp[p]);
                    const float32x4_t v_bp = vdupq_n_f32(C->bp[p]);
                    float32x4_t jpx = vld1q_f32(st_b + base);
                    float32x4_t jpy = vld1q_f32(st_b + base + b_vol);
                    float32x4_t jpz = vld1q_f32(st_b + base + 2u * b_vol);
                    float32x4_t jnx =
                        vfmaq_f32(vmulq_f32(v_kp, jpx), v_bp, esx);
                    float32x4_t jny =
                        vfmaq_f32(vmulq_f32(v_kp, jpy), v_bp, esy);
                    float32x4_t jnz =
                        vfmaq_f32(vmulq_f32(v_kp, jpz), v_bp, esz);
                    if (C->is_lorentz[p]) {
                        const float32x4_t v_gp = vdupq_n_f32(C->gp[p]);
                        float32x4_t ppx = vld1q_f32(st_b + base + 3u * b_vol);
                        float32x4_t ppy = vld1q_f32(st_b + base + 4u * b_vol);
                        float32x4_t ppz = vld1q_f32(st_b + base + 5u * b_vol);
                        jnx = vfmaq_f32(jnx, v_gp, ppx);
                        jny = vfmaq_f32(jny, v_gp, ppy);
                        jnz = vfmaq_f32(jnz, v_gp, ppz);
                        vst1q_f32(st_b + base + 3u * b_vol,
                                  vfmaq_f32(ppx, v_dth, vaddq_f32(jnx, jpx)));
                        vst1q_f32(st_b + base + 4u * b_vol,
                                  vfmaq_f32(ppy, v_dth, vaddq_f32(jny, jpy)));
                        vst1q_f32(st_b + base + 5u * b_vol,
                                  vfmaq_f32(ppz, v_dth, vaddq_f32(jnz, jpz)));
                    }
                    vst1q_f32(st_b + base, jnx);
                    vst1q_f32(st_b + base + b_vol, jny);
                    vst1q_f32(st_b + base + 2u * b_vol, jnz);
                }
                x += 4u;
                continue;
            }

            // Scalar fallback (outside box, boundary, masked, or tail).
            const size_t idx = row_off + x;
            const uint32_t xm = (x > 0u) ? (x - 1u) : (nx - 1u);
            const int in_box = in_box_yz && (x >= A->x0 && x < A->x1);
            const size_t bidx = in_box ? (b_row_off + (x - A->x0)) : 0u;
            const int is_disp = in_box && (mask == NULL || mask[bidx] != 0u);

            const float jx = has_j ? jx_b[idx] : 0.0f;
            const float jy = has_j ? jy_b[idx] : 0.0f;
            const float jz = has_j ? jz_b[idx] : 0.0f;

            if (!is_disp) {
                float cax, cay, caz, cbx, cby, cbz;
                load_mat_scalar(mm, me, n, idx, D->ca, D->cb, &cax, &cay, &caz,
                                &cbx, &cby, &cbz);
                if (!periodic && (y == 0u || z == 0u)) {
                    ex_r[x] = 0.0f;
                } else if (hard_j && jx != 0.0f) {
                    ex_r[x] = jx;
                } else {
                    const float cx = fmaf(hz_r[x] - hz_ym[x], inv_dy,
                                          -(hy_r[x] - hy_zm[x]) * inv_dz) -
                                     (hard_j ? 0.0f : jx);
                    ex_r[x] = fmaf(cax, ex_r[x], cbx * cx);
                }
                if (!periodic && (x == 0u || z == 0u)) {
                    ey_r[x] = 0.0f;
                } else if (hard_j && jy != 0.0f) {
                    ey_r[x] = jy;
                } else {
                    const float cy = fmaf(hx_r[x] - hx_zm[x], inv_dz,
                                          -(hz_r[x] - hz_r[xm]) * inv_dx) -
                                     (hard_j ? 0.0f : jy);
                    ey_r[x] = fmaf(cay, ey_r[x], cby * cy);
                }
                if (!periodic && (x == 0u || y == 0u)) {
                    ez_r[x] = 0.0f;
                } else if (hard_j && jz != 0.0f) {
                    ez_r[x] = jz;
                } else {
                    const float cz = fmaf(hy_r[x] - hy_r[xm], inv_dx,
                                          -(hx_r[x] - hx_ym[x]) * inv_dy) -
                                     (hard_j ? 0.0f : jz);
                    ez_r[x] = fmaf(caz, ez_r[x], cbz * cz);
                }
            } else {
                const float ex_old = ex_r[x];
                const float ey_old = ey_r[x];
                const float ez_old = ez_r[x];
                float sum_j[3] = {0.0f, 0.0f, 0.0f};
                for (uint32_t p = 0u; p < C->n_poles; p++) {
                    const size_t base = (size_t)C->plane_off[p] * b_vol + bidx;
                    const float o_kp = 1.0f + C->kp[p];
                    for (uint32_t c = 0u; c < 3u; c++) {
                        float term = o_kp * st_b[base + c * b_vol];
                        if (C->is_lorentz[p]) {
                            term = fmaf(C->gp[p],
                                        st_b[base + (3u + c) * b_vol], term);
                        }
                        sum_j[c] = fmaf(0.5f, term, sum_j[c]);
                    }
                }
                float e_new[3];
                const float e_old[3] = {ex_old, ey_old, ez_old};
                const int pec_z[3] = {
                    (!periodic && (y == 0u || z == 0u)),
                    (!periodic && (x == 0u || z == 0u)),
                    (!periodic && (x == 0u || y == 0u)),
                };

                if (pec_z[0]) {
                    e_new[0] = 0.0f;
                } else if (hard_j && jx != 0.0f) {
                    e_new[0] = jx;
                } else {
                    const float cx = fmaf(hz_r[x] - hz_ym[x], inv_dy,
                                          -(hy_r[x] - hy_zm[x]) * inv_dz) -
                                     (hard_j ? 0.0f : jx) - sum_j[0];
                    e_new[0] = fmaf(C->ca_ade, ex_old, C->cb_ade * cx);
                }
                if (pec_z[1]) {
                    e_new[1] = 0.0f;
                } else if (hard_j && jy != 0.0f) {
                    e_new[1] = jy;
                } else {
                    const float cy = fmaf(hx_r[x] - hx_zm[x], inv_dz,
                                          -(hz_r[x] - hz_r[xm]) * inv_dx) -
                                     (hard_j ? 0.0f : jy) - sum_j[1];
                    e_new[1] = fmaf(C->ca_ade, ey_old, C->cb_ade * cy);
                }
                if (pec_z[2]) {
                    e_new[2] = 0.0f;
                } else if (hard_j && jz != 0.0f) {
                    e_new[2] = jz;
                } else {
                    const float cz = fmaf(hy_r[x] - hy_r[xm], inv_dx,
                                          -(hx_r[x] - hx_ym[x]) * inv_dy) -
                                     (hard_j ? 0.0f : jz) - sum_j[2];
                    e_new[2] = fmaf(C->ca_ade, ez_old, C->cb_ade * cz);
                }

                ex_r[x] = e_new[0];
                ey_r[x] = e_new[1];
                ez_r[x] = e_new[2];

                for (uint32_t p = 0u; p < C->n_poles; p++) {
                    const size_t base = (size_t)C->plane_off[p] * b_vol + bidx;
                    for (uint32_t c = 0u; c < 3u; c++) {
                        if (pec_z[c]) {
                            st_b[base + c * b_vol] = 0.0f;
                            if (C->is_lorentz[p]) {
                                st_b[base + (3u + c) * b_vol] = 0.0f;
                            }
                            continue;
                        }
                        const float j_old = st_b[base + c * b_vol];
                        float j_new = fmaf(C->kp[p], j_old,
                                           C->bp[p] * (e_new[c] + e_old[c]));
                        if (C->is_lorentz[p]) {
                            const float p_old = st_b[base + (3u + c) * b_vol];
                            j_new = fmaf(C->gp[p], p_old, j_new);
                            st_b[base + (3u + c) * b_vol] =
                                fmaf(C->dt_half, j_new + j_old, p_old);
                        }
                        st_b[base + c * b_vol] = j_new;
                    }
                }
            }
            x++;
        }
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_em_ade_e_step_zrange(const bm_em_ade_desc *desc, float *e,
                            const float *h, const float *mat_e,
                            const float *j_src, float *ade_state,
                            const uint8_t *disp_mask, uint32_t z_start,
                            uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return;
    }
    bm_em_ade_coeffs C;
    bm_em_ade_precompute(desc, &C);
    const uint64_t rows = (uint64_t)(z_end - z_start) * desc->fdtd.ny;
    const uint64_t cells = rows * desc->fdtd.nx;
    const uint32_t parts =
        cells < 8192u ? 1u : resolve_threads(threads, rows, 4u);
    ade_e_job job = {desc,      C,         e,       h,     mat_e, j_src,
                     ade_state, disp_mask, z_start, z_end, parts};
    if (parts <= 1u) {
        ade_e_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ade_e_worker, &job, parts);
    }
}

bm_status bm_cpu_em_ade_step_f32(const bm_em_ade_desc *desc, float *e_io,
                                 float *h_io, const float *mat_e,
                                 const float *mat_h, const float *j_src,
                                 float *ade_state_io, const uint8_t *disp_mask,
                                 const bm_em_params *params)
{
    bm_status st = bm_em_ade_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_em_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (e_io == NULL || h_io == NULL || ade_state_io == NULL) {
        return BM_ERR_ARG;
    }
    const bm_em_fdtd_desc *D = &desc->fdtd;
    if ((D->e_mat_mode == BM_EM_MAT_UNIFORM && mat_e != NULL) ||
        (D->e_mat_mode != BM_EM_MAT_UNIFORM && mat_e == NULL) ||
        (D->h_mat_mode == BM_EM_MAT_UNIFORM && mat_h != NULL) ||
        (D->h_mat_mode != BM_EM_MAT_UNIFORM && mat_h == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t f_bytes = bm_em_field_bytes(D->nx, D->ny, D->nz);
    const size_t me_bytes =
        bm_em_mat_bytes(D->nx, D->ny, D->nz, D->e_mat_mode);
    const size_t mh_bytes =
        bm_em_mat_bytes(D->nx, D->ny, D->nz, D->h_mat_mode);
    const size_t st_bytes = bm_em_ade_state_bytes(desc);
    const size_t mask_bytes = (size_t)(desc->x1 - desc->x0) *
                              (size_t)(desc->y1 - desc->y0) *
                              (size_t)(desc->z1 - desc->z0);

    const void *outs[3] = {e_io, h_io, ade_state_io};
    const size_t out_sz[3] = {f_bytes, f_bytes, st_bytes};
    for (int i = 0; i < 3; i++) {
        for (int k = i + 1; k < 3; k++) {
            if (ranges_overlap(outs[i], out_sz[i], outs[k], out_sz[k])) {
                return BM_ERR_ARG;
            }
        }
        if (ranges_overlap(outs[i], out_sz[i], mat_e, me_bytes) ||
            ranges_overlap(outs[i], out_sz[i], mat_h, mh_bytes) ||
            (j_src != NULL &&
             ranges_overlap(outs[i], out_sz[i], j_src, f_bytes)) ||
            (disp_mask != NULL &&
             ranges_overlap(outs[i], out_sz[i], disp_mask, mask_bytes))) {
            return BM_ERR_ARG;
        }
    }
    const uint32_t threads = params ? params->threads : 0u;
    for (uint32_t s = 0u; s < D->n_steps; s++) {
        bm_cpu_em_h_step_zrange(D, e_io, h_io, mat_h, 0u, D->nz, threads);
        bm_cpu_em_ade_e_step_zrange(desc, e_io, h_io, mat_e, j_src,
                                    ade_state_io, disp_mask, 0u, D->nz,
                                    threads);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. On-the-Fly Running DFT Accumulation (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct dft_accum_job {
    const bm_em_dft_desc *desc;
    const float *e;
    const float *h;
    const float *phasors; // [4, f_count, n_steps]: cos_e, sin_e, cos_h, sin_h
    float *dft_re;
    float *dft_im;
    uint32_t f_start;
    uint32_t f_end;
    uint32_t parts;
} dft_accum_job;

static void dft_accum_worker(void *vctx, uint32_t part)
{
    const dft_accum_job *J = (const dft_accum_job *)vctx;
    const bm_em_dft_desc *D = J->desc;
    const uint32_t nx = D->nx;
    const uint32_t ny = D->ny;
    const uint32_t nz = D->nz;
    const uint32_t W = D->width;
    const uint32_t H = D->height;
    const uint32_t F = D->n_freqs;
    const uint32_t S = D->n_steps;
    const uint32_t f_cnt = J->f_end - J->f_start;
    const size_t plane = (size_t)nx * ny;
    const size_t vol = plane * nz;
    const size_t mon_plane = (size_t)W * H;
    const size_t comp_stride = mon_plane * F;
    const size_t ph_blk = (size_t)f_cnt * S;
    const float *cos_e_b = J->phasors;
    const float *sin_e_b = cos_e_b + ph_blk;
    const float *cos_h_b = sin_e_b + ph_blk;
    const float *sin_h_b = cos_h_b + ph_blk;

    const uint64_t total_rows = (uint64_t)f_cnt * H;
    const uint64_t r0 = (total_rows * part) / J->parts;
    const uint64_t r1 = (total_rows * (part + 1u)) / J->parts;

    for (uint64_t r = r0; r < r1; r++) {
        const uint32_t fl = (uint32_t)(r / H);
        const uint32_t f = J->f_start + fl;
        const uint32_t v = (uint32_t)(r % H);
        const float *ce = cos_e_b + (size_t)fl * S;
        const float *se = sin_e_b + (size_t)fl * S;
        const float *ch = cos_h_b + (size_t)fl * S;
        const float *sh = sin_h_b + (size_t)fl * S;

        for (uint32_t comp = 0u; comp < 6u; comp++) {
            const float *src_base =
                (comp < 3u) ? (J->e + (size_t)comp * vol)
                            : (J->h + (size_t)(comp - 3u) * vol);
            const float *pc = (comp < 3u) ? ce : ch;
            const float *ps = (comp < 3u) ? se : sh;
            float *dre = J->dft_re + (size_t)comp * comp_stride +
                         (size_t)f * mon_plane + (size_t)v * W;
            float *dim = J->dft_im + (size_t)comp * comp_stride +
                         (size_t)f * mon_plane + (size_t)v * W;

            if (D->normal_axis == BM_EM_AXIS_Z) {
                const size_t base_off = (size_t)D->slice_idx * plane +
                                        (size_t)(D->v0 + v) * nx + D->u0;
                uint32_t u = 0u;
                for (; u + 4u <= W; u += 4u) {
                    float32x4_t acc_r = D->zero_init ? vdupq_n_f32(0.0f)
                                                     : vld1q_f32(dre + u);
                    float32x4_t acc_i = D->zero_init ? vdupq_n_f32(0.0f)
                                                     : vld1q_f32(dim + u);
                    for (uint32_t s = 0u; s < S; s++) {
                        float32x4_t val =
                            vld1q_f32(src_base + base_off + (size_t)s * plane +
                                      u);
                        acc_r = vfmaq_n_f32(acc_r, val, pc[s]);
                        acc_i = vfmaq_n_f32(acc_i, val, ps[s]);
                    }
                    vst1q_f32(dre + u, acc_r);
                    vst1q_f32(dim + u, acc_i);
                }
                for (; u < W; u++) {
                    float ar = D->zero_init ? 0.0f : dre[u];
                    float ai = D->zero_init ? 0.0f : dim[u];
                    for (uint32_t s = 0u; s < S; s++) {
                        float val =
                            src_base[base_off + (size_t)s * plane + u];
                        ar = fmaf(val, pc[s], ar);
                        ai = fmaf(val, ps[s], ai);
                    }
                    dre[u] = ar;
                    dim[u] = ai;
                }
            } else if (D->normal_axis == BM_EM_AXIS_Y) {
                const size_t row_off = (size_t)(D->v0 + v) * plane +
                                       (size_t)D->slice_idx * nx + D->u0;
                const float c0 = pc[0];
                const float s0 = ps[0];
                uint32_t u = 0u;
                for (; u + 4u <= W; u += 4u) {
                    float32x4_t val = vld1q_f32(src_base + row_off + u);
                    float32x4_t ar = D->zero_init ? vmulq_n_f32(val, c0)
                                                  : vfmaq_n_f32(
                                                        vld1q_f32(dre + u), val,
                                                        c0);
                    float32x4_t ai = D->zero_init ? vmulq_n_f32(val, s0)
                                                  : vfmaq_n_f32(
                                                        vld1q_f32(dim + u), val,
                                                        s0);
                    vst1q_f32(dre + u, ar);
                    vst1q_f32(dim + u, ai);
                }
                for (; u < W; u++) {
                    float val = src_base[row_off + u];
                    dre[u] =
                        D->zero_init ? (val * c0) : fmaf(val, c0, dre[u]);
                    dim[u] =
                        D->zero_init ? (val * s0) : fmaf(val, s0, dim[u]);
                }
            } else {
                // BM_EM_AXIS_X: u = y (stride nx), v = z
                const size_t z_off =
                    (size_t)(D->v0 + v) * plane + D->slice_idx;
                const float c0 = pc[0];
                const float s0 = ps[0];
                for (uint32_t u = 0u; u < W; u++) {
                    float val = src_base[z_off + (size_t)(D->u0 + u) * nx];
                    dre[u] =
                        D->zero_init ? (val * c0) : fmaf(val, c0, dre[u]);
                    dim[u] =
                        D->zero_init ? (val * s0) : fmaf(val, s0, dim[u]);
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_em_dft_accum_frange(const bm_em_dft_desc *desc, const float *e,
                           const float *h, const float *freqs, float *dft_re_io,
                           float *dft_im_io, uint32_t f_start, uint32_t f_end,
                           uint32_t threads)
{
    if (f_start >= f_end) {
        return BM_OK;
    }
    const uint32_t f_cnt = f_end - f_start;
    const uint32_t S = desc->n_steps;
    size_t ph_elems = 0u, ph_bytes = 0u;
    if (mul_size_ovf((size_t)f_cnt, (size_t)S, &ph_elems) ||
        mul_size_ovf(ph_elems, 4u * sizeof(float), &ph_bytes)) {
        return BM_ERR_RANGE;
    }
    int sc_slot = -1;
    float *phasors = (float *)em_scratch_borrow(ph_bytes, &sc_slot);
    if (phasors == NULL) {
        return BM_ERR_MEMORY;
    }
    float *ce = phasors;
    float *se = ce + ph_elems;
    float *ch = se + ph_elems;
    float *sh = ch + ph_elems;
    const double dt = (double)desc->dt;
    const double shift = (double)desc->h_time_shift;
    const double neg_2pi = -2.0 * EM_PI;

    for (uint32_t fl = 0u; fl < f_cnt; fl++) {
        const double freq = (double)freqs[f_start + fl];
        if (!isfinite(freq)) {
            em_scratch_release(sc_slot, phasors);
            return BM_ERR_NONFINITE;
        }
        for (uint32_t s = 0u; s < S; s++) {
            const size_t idx = (size_t)fl * S + s;
            const double t_e = (double)(desc->step_start + s) * dt;
            const double t_h = ((double)(desc->step_start + s) + shift) * dt;
            const double ang_e = neg_2pi * freq * t_e;
            const double ang_h = neg_2pi * freq * t_h;
            ce[idx] = (float)(dt * cos(ang_e));
            se[idx] = (float)(dt * sin(ang_e));
            ch[idx] = (float)(dt * cos(ang_h));
            sh[idx] = (float)(dt * sin(ang_h));
        }
    }

    const uint64_t rows = (uint64_t)f_cnt * desc->height;
    const uint64_t work = rows * desc->width * S;
    const uint32_t parts =
        work < 8192u ? 1u : resolve_threads(threads, rows, 1u);
    dft_accum_job job = {desc,     e,         h,       phasors, dft_re_io,
                         dft_im_io, f_start, f_end,   parts};
    if (parts <= 1u) {
        dft_accum_worker(&job, 0u);
    } else {
        bm_sme_pool_run(dft_accum_worker, &job, parts);
    }
    em_scratch_release(sc_slot, phasors);
    return BM_OK;
}

bm_status bm_cpu_em_dft_accum_f32(const bm_em_dft_desc *desc, const float *e,
                                  const float *h, const float *freqs,
                                  float *dft_re_io, float *dft_im_io,
                                  const bm_em_params *params)
{
    bm_status st = bm_em_dft_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_em_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (e == NULL || h == NULL || freqs == NULL || dft_re_io == NULL ||
        dft_im_io == NULL) {
        return BM_ERR_ARG;
    }
    const size_t f_bytes = bm_em_field_bytes(desc->nx, desc->ny, desc->nz);
    const size_t d_bytes = bm_em_dft_bytes(desc);
    const size_t fr_bytes = (size_t)desc->n_freqs * sizeof(float);
    if (ranges_overlap(dft_re_io, d_bytes, dft_im_io, d_bytes) ||
        ranges_overlap(dft_re_io, d_bytes, e, f_bytes) ||
        ranges_overlap(dft_re_io, d_bytes, h, f_bytes) ||
        ranges_overlap(dft_re_io, d_bytes, freqs, fr_bytes) ||
        ranges_overlap(dft_im_io, d_bytes, e, f_bytes) ||
        ranges_overlap(dft_im_io, d_bytes, h, f_bytes) ||
        ranges_overlap(dft_im_io, d_bytes, freqs, fr_bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params ? params->threads : 0u;
    return bm_cpu_em_dft_accum_frange(desc, e, h, freqs, dft_re_io, dft_im_io,
                                      0u, desc->n_freqs, threads);
}

// ---------------------------------------------------------------------------
// 5. Complex Poynting Vector & Integrated Power Flux (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct poynting_job {
    const bm_em_poynting_desc *desc;
    const float *dft_re;
    const float *dft_im;
    float *s_out;
    float *flux_out; // writes to flux_out[f - f_out_base]
    uint32_t f_start;
    uint32_t f_end;
    uint32_t f_out_base;
    uint32_t parts;
} poynting_job;

static void poynting_worker(void *vctx, uint32_t part)
{
    const poynting_job *J = (const poynting_job *)vctx;
    const bm_em_poynting_desc *D = J->desc;
    const size_t pix = (size_t)D->width * D->height;
    const size_t c_stride = pix * D->n_freqs;
    const uint32_t f_cnt = J->f_end - J->f_start;
    const uint32_t f0 = J->f_start + (uint32_t)(((uint64_t)f_cnt * part) / J->parts);
    const uint32_t f1 =
        J->f_start + (uint32_t)(((uint64_t)f_cnt * (part + 1u)) / J->parts);
    const double scale = (double)D->normal_sign * (double)D->cell_area;
    const float32x4_t v_half = vdupq_n_f32(0.5f);

    for (uint32_t f = f0; f < f1; f++) {
        const size_t foff = (size_t)f * pix;
        const float *ex_r = J->dft_re + (size_t)0u * c_stride + foff;
        const float *ey_r = J->dft_re + (size_t)1u * c_stride + foff;
        const float *ez_r = J->dft_re + (size_t)2u * c_stride + foff;
        const float *hx_r = J->dft_re + (size_t)3u * c_stride + foff;
        const float *hy_r = J->dft_re + (size_t)4u * c_stride + foff;
        const float *hz_r = J->dft_re + (size_t)5u * c_stride + foff;

        const float *ex_i = J->dft_im + (size_t)0u * c_stride + foff;
        const float *ey_i = J->dft_im + (size_t)1u * c_stride + foff;
        const float *ez_i = J->dft_im + (size_t)2u * c_stride + foff;
        const float *hx_i = J->dft_im + (size_t)3u * c_stride + foff;
        const float *hy_i = J->dft_im + (size_t)4u * c_stride + foff;
        const float *hz_i = J->dft_im + (size_t)5u * c_stride + foff;

        float *sx_o = J->s_out + (size_t)0u * c_stride + foff;
        float *sy_o = J->s_out + (size_t)1u * c_stride + foff;
        float *sz_o = J->s_out + (size_t)2u * c_stride + foff;

        float64x2_t acc0 = vdupq_n_f64(0.0);
        float64x2_t acc1 = vdupq_n_f64(0.0);
        size_t i = 0u;
        for (; i + 4u <= pix; i += 4u) {
            float32x4_t exr = vld1q_f32(ex_r + i), exi = vld1q_f32(ex_i + i);
            float32x4_t eyr = vld1q_f32(ey_r + i), eyi = vld1q_f32(ey_i + i);
            float32x4_t ezr = vld1q_f32(ez_r + i), ezi = vld1q_f32(ez_i + i);
            float32x4_t hxr = vld1q_f32(hx_r + i), hxi = vld1q_f32(hx_i + i);
            float32x4_t hyr = vld1q_f32(hy_r + i), hyi = vld1q_f32(hy_i + i);
            float32x4_t hzr = vld1q_f32(hz_r + i), hzi = vld1q_f32(hz_i + i);

            float32x4_t sx = vmulq_f32(
                v_half,
                vsubq_f32(vfmaq_f32(vmulq_f32(eyr, hzr), eyi, hzi),
                          vfmaq_f32(vmulq_f32(ezr, hyr), ezi, hyi)));
            float32x4_t sy = vmulq_f32(
                v_half,
                vsubq_f32(vfmaq_f32(vmulq_f32(ezr, hxr), ezi, hxi),
                          vfmaq_f32(vmulq_f32(exr, hzr), exi, hzi)));
            float32x4_t sz = vmulq_f32(
                v_half,
                vsubq_f32(vfmaq_f32(vmulq_f32(exr, hyr), exi, hyi),
                          vfmaq_f32(vmulq_f32(eyr, hxr), eyi, hxi)));

            vst1q_f32(sx_o + i, sx);
            vst1q_f32(sy_o + i, sy);
            vst1q_f32(sz_o + i, sz);

            float32x4_t sn = (D->normal_axis == BM_EM_AXIS_X)
                                 ? sx
                                 : ((D->normal_axis == BM_EM_AXIS_Y) ? sy : sz);
            acc0 = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(sn)));
            acc1 = vaddq_f64(acc1, vcvt_f64_f32(vget_high_f32(sn)));
        }
        double sum = vaddvq_f64(vaddq_f64(acc0, acc1));
        for (; i < pix; i++) {
            float sx = 0.5f * (fmaf(ey_r[i], hz_r[i], ey_i[i] * hz_i[i]) -
                               fmaf(ez_r[i], hy_r[i], ez_i[i] * hy_i[i]));
            float sy = 0.5f * (fmaf(ez_r[i], hx_r[i], ez_i[i] * hx_i[i]) -
                               fmaf(ex_r[i], hz_r[i], ex_i[i] * hz_i[i]));
            float sz = 0.5f * (fmaf(ex_r[i], hy_r[i], ex_i[i] * hy_i[i]) -
                               fmaf(ey_r[i], hx_r[i], ey_i[i] * hx_i[i]));
            sx_o[i] = sx;
            sy_o[i] = sy;
            sz_o[i] = sz;
            float sn = (D->normal_axis == BM_EM_AXIS_X)
                           ? sx
                           : ((D->normal_axis == BM_EM_AXIS_Y) ? sy : sz);
            sum += (double)sn;
        }
        J->flux_out[f - J->f_out_base] = (float)(scale * sum);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_em_poynting_frange(const bm_em_poynting_desc *desc, const float *dft_re,
                          const float *dft_im, float *s_out, float *flux_out,
                          uint32_t f_start, uint32_t f_end, uint32_t f_out_base,
                          uint32_t threads)
{
    if (f_start >= f_end) {
        return;
    }
    const uint32_t f_cnt = f_end - f_start;
    const uint64_t total = (uint64_t)f_cnt * desc->width * desc->height;
    const uint32_t parts =
        total < 4096u ? 1u : resolve_threads(threads, f_cnt, 1u);
    poynting_job job = {desc,    dft_re,     dft_im, s_out, flux_out,
                        f_start, f_end,      f_out_base, parts};
    if (parts <= 1u) {
        poynting_worker(&job, 0u);
    } else {
        bm_sme_pool_run(poynting_worker, &job, parts);
    }
}

bm_status bm_cpu_em_poynting_f32(const bm_em_poynting_desc *desc,
                                 const float *dft_re, const float *dft_im,
                                 float *s_out, float *flux_out,
                                 const bm_em_params *params)
{
    bm_status st = bm_em_poynting_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_em_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (dft_re == NULL || dft_im == NULL || s_out == NULL || flux_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t pix = (size_t)desc->width * desc->height;
    const size_t d_bytes = pix * desc->n_freqs * 6u * sizeof(float);
    const size_t s_bytes = pix * desc->n_freqs * 3u * sizeof(float);
    const size_t fl_bytes = (size_t)desc->n_freqs * sizeof(float);
    if (ranges_overlap(s_out, s_bytes, flux_out, fl_bytes) ||
        ranges_overlap(s_out, s_bytes, dft_re, d_bytes) ||
        ranges_overlap(s_out, s_bytes, dft_im, d_bytes) ||
        ranges_overlap(flux_out, fl_bytes, dft_re, d_bytes) ||
        ranges_overlap(flux_out, fl_bytes, dft_im, d_bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params ? params->threads : 0u;
    bm_cpu_em_poynting_frange(desc, dft_re, dft_im, s_out, flux_out, 0u,
                              desc->n_freqs, 0u, threads);
    return BM_OK;
}
