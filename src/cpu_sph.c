// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/sph.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Smoothed Particle Hydrodynamics (WCSPH & DFSPH)
// fluid simulation engine. Emits zero SVE instructions outside streaming mode
// and contains zero Apple compute framework calls.

#define SPH_PI 3.14159265358979323846264338327950288
#define SPH_CPU_SCRATCH_SLOTS 4u
#define SPH_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define SPH_MAX_BUFFER_BYTES ((size_t)4u << 30)
#define SPH_DEFAULT_GAMMA 7.0f
#define SPH_DEFAULT_OMEGA 0.5f
#define SPH_DEFAULT_ETA 1.0e-3f
#define SPH_DEFAULT_DENS_ITERS 20u
#define SPH_DEFAULT_DIV_ITERS 15u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Bounded Global CPU Scratch Pool (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_sph_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_sph_pcores = 1u;

static void detect_sph_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_SPH_MAX_THREADS) cores = BM_SPH_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_sph_pcores = cores;
}

static uint32_t sph_pcores(void)
{
    pthread_once(&g_sph_pcores_once, detect_sph_pcores);
    return g_sph_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? sph_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct sph_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} sph_scratch_slot;

static pthread_mutex_t g_sph_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static sph_scratch_slot g_sph_scratch[SPH_CPU_SCRATCH_SLOTS];
static size_t g_sph_scratch_total = 0u;

static void *sph_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= SPH_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_sph_scratch_lock);
        for (uint32_t i = 0u; i < SPH_CPU_SCRATCH_SLOTS; i++) {
            if (!g_sph_scratch[i].in_use && g_sph_scratch[i].cap >= bytes) {
                g_sph_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_sph_scratch[i].ptr;
                pthread_mutex_unlock(&g_sph_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < SPH_CPU_SCRATCH_SLOTS; i++) {
            if (!g_sph_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_sph_scratch[i].cap;
                if (g_sph_scratch_total - cur_cap + new_cap <=
                    SPH_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_sph_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_sph_scratch_lock);
                        return NULL;
                    }
                    g_sph_scratch_total =
                        g_sph_scratch_total - cur_cap + new_cap;
                    g_sph_scratch[i].ptr = np;
                    g_sph_scratch[i].cap = new_cap;
                    g_sph_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_sph_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_sph_scratch_lock);
    }
    return malloc(bytes);
}

static void sph_scratch_return(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && slot < (int)SPH_CPU_SCRATCH_SLOTS) {
        pthread_mutex_lock(&g_sph_scratch_lock);
        g_sph_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_sph_scratch_lock);
    } else {
        free(ptr);
    }
}

__attribute__((destructor)) static void sph_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_sph_scratch_lock);
    for (uint32_t i = 0u; i < SPH_CPU_SCRATCH_SLOTS; i++) {
        free(g_sph_scratch[i].ptr);
        g_sph_scratch[i].ptr = NULL;
        g_sph_scratch[i].cap = 0u;
        g_sph_scratch[i].in_use = 0;
    }
    g_sph_scratch_total = 0u;
    pthread_mutex_unlock(&g_sph_scratch_lock);
}

// ---------------------------------------------------------------------------
// Utility Helpers, Error Merging, Overlap & Overflow Guards
// ---------------------------------------------------------------------------

static inline size_t align_up_64(size_t x) { return (x + 63u) & ~(size_t)63u; }

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptrs_overlap(const void *a, size_t alen, const void *b,
                               size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    uintptr_t aa = (uintptr_t)a;
    uintptr_t bb = (uintptr_t)b;
    if (aa > UINTPTR_MAX - alen || bb > UINTPTR_MAX - blen) return 1;
    return aa < bb + blen && bb < aa + alen;
}

static inline int ptrs_partial_overlap(const void *a, size_t alen,
                                       const void *b, size_t blen)
{
    if (a == b && alen == blen) return 0;
    return ptrs_overlap(a, alen, b, blen);
}

// Priority: MEMORY (3) > NONFINITE (1) > RANGE (2) > OK (0).
static inline void atomic_record_err(int *slot, int code)
{
    if (code == 0) return;
    int cur = __atomic_load_n(slot, __ATOMIC_RELAXED);
    for (;;) {
        int nxt = cur;
        if (code == 3 || cur == 3) nxt = 3;
        else if (code == 1 || cur == 1) nxt = 1;
        else if (cur == 0) nxt = code;
        if (nxt == cur) break;
        if (__atomic_compare_exchange_n(slot, &cur, nxt, 1, __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED)) {
            break;
        }
    }
}

static inline bm_status err_code_to_status(int code)
{
    if (code == 3) return BM_ERR_MEMORY;
    if (code == 1) return BM_ERR_NONFINITE;
    if (code == 2) return BM_ERR_RANGE;
    return BM_OK;
}

static inline uint32_t split_by_3(uint32_t x)
{
    x &= 0x3FFu;
    x = (x | (x << 16u)) & 0x030000FFu;
    x = (x | (x << 8u)) & 0x0300F00Fu;
    x = (x | (x << 4u)) & 0x030C30C3u;
    x = (x | (x << 2u)) & 0x09249249u;
    return x;
}

static inline uint32_t compact_by_3(uint32_t x)
{
    x &= 0x09249249u;
    x = (x | (x >> 2u)) & 0x030C30C3u;
    x = (x | (x >> 4u)) & 0x0300F00Fu;
    x = (x | (x >> 8u)) & 0x030000FFu;
    x = (x | (x >> 16u)) & 0x000003FFu;
    return x;
}

uint32_t bm_sph_morton3d_encode(uint32_t x, uint32_t y, uint32_t z)
{
    return split_by_3(x) | (split_by_3(y) << 1u) | (split_by_3(z) << 2u);
}

void bm_sph_morton3d_decode(uint32_t code, uint32_t *x, uint32_t *y,
                            uint32_t *z)
{
    if (x != NULL) *x = compact_by_3(code);
    if (y != NULL) *y = compact_by_3(code >> 1u);
    if (z != NULL) *z = compact_by_3(code >> 2u);
}

static inline uint32_t grid_radix_passes(uint32_t nx, uint32_t ny, uint32_t nz)
{
    uint32_t mx = nx;
    if (ny > mx) mx = ny;
    if (nz > mx) mx = nz;
    if (mx <= 1u) return 1u;
    uint32_t v = mx - 1u;
    uint32_t bits = 0u;
    while (v > 0u) {
        bits++;
        v >>= 1u;
    }
    uint32_t passes = (bits * 3u + 7u) / 8u;
    return passes < 1u ? 1u : passes;
}

// ---------------------------------------------------------------------------
// Exact 3D Compact-Support Kernels (q = r / h in [0, 1])
// ---------------------------------------------------------------------------

static inline float kernel_w_sigma(float h, bm_sph_kernel k)
{
    double h3 = (double)h * (double)h * (double)h;
    if (k == BM_SPH_KERNEL_CUBIC_SPLINE) {
        return (float)(8.0 / (SPH_PI * h3));
    }
    return (float)(21.0 / (2.0 * SPH_PI * h3));
}

static inline float kernel_grad_sigma(float h, bm_sph_kernel k)
{
    double h2 = (double)h * (double)h;
    double h5 = h2 * h2 * (double)h;
    if (k == BM_SPH_KERNEL_CUBIC_SPLINE) {
        return (float)(48.0 / (SPH_PI * h5));
    }
    return (float)(-210.0 / (SPH_PI * h5));
}

static inline float akinci_coh_sigma(float h)
{
    double h3 = (double)h * (double)h * (double)h;
    return (float)(32.0 / (SPH_PI * h3));
}

float bm_sph_kernel_w_f32(float r, float h, bm_sph_kernel kernel)
{
    if (!isfinite(r) || !isfinite(h) || r < 0.0f || h <= 0.0f) return 0.0f;
    if (kernel != BM_SPH_KERNEL_WENDLAND_C2 &&
        kernel != BM_SPH_KERNEL_CUBIC_SPLINE) {
        return 0.0f;
    }
    float q = r / h;
    if (q >= 1.0f) return 0.0f;
    float s = kernel_w_sigma(h, kernel);
    if (kernel == BM_SPH_KERNEL_WENDLAND_C2) {
        float omq = 1.0f - q;
        float omq2 = omq * omq;
        return s * (omq2 * omq2) * (4.0f * q + 1.0f);
    }
    if (q <= 0.5f) {
        return s * (6.0f * q * q * (q - 1.0f) + 1.0f);
    }
    float omq = 1.0f - q;
    return s * (2.0f * omq * omq * omq);
}

float bm_sph_kernel_dw_dr_over_r_f32(float r, float h, bm_sph_kernel kernel)
{
    if (!isfinite(r) || !isfinite(h) || r < 0.0f || h <= 0.0f) return 0.0f;
    if (kernel != BM_SPH_KERNEL_WENDLAND_C2 &&
        kernel != BM_SPH_KERNEL_CUBIC_SPLINE) {
        return 0.0f;
    }
    float q = r / h;
    if (q >= 1.0f) return 0.0f;
    float gs = kernel_grad_sigma(h, kernel);
    if (kernel == BM_SPH_KERNEL_WENDLAND_C2) {
        float omq = 1.0f - q;
        return gs * (omq * omq * omq);
    }
    if (q <= 0.5f) {
        return gs * (3.0f * q - 2.0f);
    }
    float omq = 1.0f - q;
    return -gs * ((omq * omq) / q);
}

static inline float eval_w_unscaled(float q, bm_sph_kernel k)
{
    if (k == BM_SPH_KERNEL_WENDLAND_C2) {
        float omq = 1.0f - q;
        float omq2 = omq * omq;
        return (omq2 * omq2) * (4.0f * q + 1.0f);
    }
    if (q <= 0.5f) {
        return 6.0f * q * q * (q - 1.0f) + 1.0f;
    }
    float omq = 1.0f - q;
    return 2.0f * omq * omq * omq;
}

static inline float eval_dw_over_r_scaled(float q, float gs, bm_sph_kernel k)
{
    if (k == BM_SPH_KERNEL_WENDLAND_C2) {
        float omq = 1.0f - q;
        return gs * (omq * omq * omq);
    }
    if (q <= 0.5f) {
        return gs * (3.0f * q - 2.0f);
    }
    float omq = 1.0f - q;
    return -gs * ((omq * omq) / q);
}

static inline float eval_akinci_c(float q, float coh_sigma)
{
    float omq = 1.0f - q;
    float t = (omq * omq * omq) * (q * q * q);
    if (q <= 0.5f) {
        return coh_sigma * (2.0f * t - (1.0f / 64.0f));
    }
    return coh_sigma * t;
}

static inline float eval_tait_pressure(float rho, float inv_rho0, float B,
                                       float gamma, int allow_neg)
{
    if (B == 0.0f) return 0.0f;
    float ratio = rho * inv_rho0;
    if (ratio < 0.0f) ratio = 0.0f;
    float p = 0.0f;
    if (gamma == 1.0f) {
        p = B * (ratio - 1.0f);
    } else if (gamma == 7.0f) {
        float r2 = ratio * ratio;
        float r4 = r2 * r2;
        float r7 = r4 * r2 * ratio;
        p = B * (r7 - 1.0f);
    } else {
        p = B * (powf(ratio, gamma) - 1.0f);
    }
    if (!allow_neg && p < 0.0f) p = 0.0f;
    return p;
}

// ---------------------------------------------------------------------------
// Parameter Validators
// ---------------------------------------------------------------------------

static inline int valid_kernel(bm_sph_kernel k)
{
    return k == BM_SPH_KERNEL_WENDLAND_C2 || k == BM_SPH_KERNEL_CUBIC_SPLINE;
}

static inline int valid_query_mode(bm_sph_query_mode m)
{
    return m == BM_SPH_QUERY_INTERP || m == BM_SPH_QUERY_SHEPARD ||
           m == BM_SPH_QUERY_XSPH;
}

static bm_status check_grid_with_h(const bm_sph_grid_desc *g, float h,
                                   float *eff_cs_out)
{
    if (g == NULL) return BM_ERR_ARG;
    if (!isfinite(g->origin_x) || !isfinite(g->origin_y) ||
        !isfinite(g->origin_z) || !isfinite(g->cell_size)) {
        return BM_ERR_NONFINITE;
    }
    if (g->nx == 0u || g->ny == 0u || g->nz == 0u ||
        g->nx > BM_SPH_MAX_GRID_AXIS || g->ny > BM_SPH_MAX_GRID_AXIS ||
        g->nz > BM_SPH_MAX_GRID_AXIS) {
        return BM_ERR_RANGE;
    }
    uint64_t nc = (uint64_t)g->nx * (uint64_t)g->ny * (uint64_t)g->nz;
    if (nc == 0ull || nc > (uint64_t)BM_SPH_MAX_CELLS) return BM_ERR_RANGE;
    float cs = (g->cell_size == 0.0f && h > 0.0f) ? h : g->cell_size;
    if (!(cs > 0.0f)) return BM_ERR_RANGE;
    if (h > 0.0f && cs < h * (1.0f - 1.0e-6f)) return BM_ERR_RANGE;
    float inv_cs = 1.0f / cs;
    if (!isfinite(inv_cs) || inv_cs <= 0.0f) return BM_ERR_RANGE;
    if (eff_cs_out != NULL) *eff_cs_out = cs;
    return BM_OK;
}

static bm_status check_h_kernel(float h, bm_sph_kernel k)
{
    if (!valid_kernel(k)) return BM_ERR_ARG;
    if (!isfinite(h)) return BM_ERR_NONFINITE;
    if (!(h > 0.0f)) return BM_ERR_RANGE;
    float inv_h = 1.0f / h;
    float h2 = h * h;
    float ws = kernel_w_sigma(h, k);
    float gs = kernel_grad_sigma(h, k);
    float cs = akinci_coh_sigma(h);
    if (!isfinite(inv_h) || !isfinite(h2) || !(h2 > 0.0f) || !isfinite(ws) ||
        !(ws > 0.0f) || !isfinite(gs) || gs == 0.0f || !isfinite(cs) ||
        !(cs > 0.0f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_sph_grid_desc_check(const bm_sph_grid_desc *grid)
{
    return check_grid_with_h(grid, 0.0f, NULL);
}

bm_status bm_sph_bounds_check(const bm_sph_bounds *b)
{
    if (b == NULL) return BM_ERR_ARG;
    if (!isfinite(b->min_x) || !isfinite(b->min_y) || !isfinite(b->min_z) ||
        !isfinite(b->max_x) || !isfinite(b->max_y) || !isfinite(b->max_z) ||
        !isfinite(b->restitution) || !isfinite(b->wall_friction) ||
        !isfinite(b->sphere_x) || !isfinite(b->sphere_y) ||
        !isfinite(b->sphere_z) || !isfinite(b->sphere_radius) ||
        !isfinite(b->plane_nx) || !isfinite(b->plane_ny) ||
        !isfinite(b->plane_nz) || !isfinite(b->plane_d)) {
        return BM_ERR_NONFINITE;
    }
    if (!(b->max_x > b->min_x) || !(b->max_y > b->min_y) ||
        !(b->max_z > b->min_z)) {
        return BM_ERR_RANGE;
    }
    if (b->restitution < 0.0f || b->restitution > 1.0f ||
        b->wall_friction < 0.0f || b->wall_friction > 1.0f) {
        return BM_ERR_RANGE;
    }
    if (b->sphere_radius < 0.0f) return BM_ERR_RANGE;
    float pn2 = b->plane_nx * b->plane_nx + b->plane_ny * b->plane_ny +
                b->plane_nz * b->plane_nz;
    if (!isfinite(pn2)) return BM_ERR_RANGE;
    if (pn2 > 0.0f) {
        float inv_pn = 1.0f / sqrtf(pn2);
        if (!isfinite(inv_pn)) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_sph_build_grid_params_check(const bm_sph_build_grid_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->n == 0u || p->threads > BM_SPH_MAX_THREADS) return BM_ERR_RANGE;
    size_t pos_b = 0u;
    if (mul_ovf_sz((size_t)p->n, 16u, &pos_b) || pos_b > SPH_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return bm_sph_grid_desc_check(&p->grid);
}

bm_status bm_sph_density_params_check(const bm_sph_density_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_SPH_FLAG_ALLOW_NEG_PRESSURE) != 0u) return BM_ERR_ARG;
    if (p->n == 0u || p->threads > BM_SPH_MAX_THREADS) return BM_ERR_RANGE;
    size_t pos_b = 0u;
    if (mul_ovf_sz((size_t)p->n, 16u, &pos_b) || pos_b > SPH_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    bm_status hst = check_h_kernel(p->h, p->kernel);
    if (hst != BM_OK) return hst;
    bm_status gst = check_grid_with_h(&p->grid, p->h, NULL);
    if (gst != BM_OK) return gst;
    if (!isfinite(p->rest_density) || !isfinite(p->sound_speed) ||
        !isfinite(p->gamma)) {
        return BM_ERR_NONFINITE;
    }
    if (!(p->rest_density > 0.0f) || p->sound_speed < 0.0f) return BM_ERR_RANGE;
    float gamma = p->gamma == 0.0f ? SPH_DEFAULT_GAMMA : p->gamma;
    if (gamma < 1.0f) return BM_ERR_RANGE;
    float inv_rho0 = 1.0f / p->rest_density;
    float B = (p->rest_density * p->sound_speed * p->sound_speed) / gamma;
    if (!isfinite(inv_rho0) || !isfinite(B)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_sph_forces_params_check(const bm_sph_forces_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->n == 0u || p->threads > BM_SPH_MAX_THREADS) return BM_ERR_RANGE;
    size_t pos_b = 0u;
    if (mul_ovf_sz((size_t)p->n, 16u, &pos_b) || pos_b > SPH_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    bm_status hst = check_h_kernel(p->h, p->kernel);
    if (hst != BM_OK) return hst;
    bm_status gst = check_grid_with_h(&p->grid, p->h, NULL);
    if (gst != BM_OK) return gst;
    if (!isfinite(p->rest_density) || !isfinite(p->sound_speed) ||
        !isfinite(p->viscosity) || !isfinite(p->alpha_visc) ||
        !isfinite(p->surface_tension) || !isfinite(p->gx) || !isfinite(p->gy) ||
        !isfinite(p->gz)) {
        return BM_ERR_NONFINITE;
    }
    if (!(p->rest_density > 0.0f) || p->sound_speed < 0.0f ||
        p->viscosity < 0.0f || p->alpha_visc < 0.0f ||
        p->surface_tension < 0.0f) {
        return BM_ERR_RANGE;
    }
    float eps_v = 0.01f * p->h * p->h;
    if (!isfinite(eps_v) || !(eps_v > 0.0f)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_sph_wcsph_params_check(const bm_sph_wcsph_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    const uint32_t allowed =
        BM_SPH_FLAG_ALLOW_NEG_PRESSURE | BM_SPH_FLAG_KEEP_SORTED;
    if ((p->flags & ~allowed) != 0u) return BM_ERR_ARG;
    if (p->n == 0u || p->n_substeps == 0u ||
        p->n_substeps > BM_SPH_MAX_SUBSTEPS ||
        p->threads > BM_SPH_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    size_t pos_b = 0u;
    if (mul_ovf_sz((size_t)p->n, 16u, &pos_b) || pos_b > SPH_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    bm_status hst = check_h_kernel(p->h, p->kernel);
    if (hst != BM_OK) return hst;
    bm_status gst = check_grid_with_h(&p->grid, p->h, NULL);
    if (gst != BM_OK) return gst;
    bm_status bst = bm_sph_bounds_check(&p->bounds);
    if (bst != BM_OK) return bst;
    if (!isfinite(p->dt) || !isfinite(p->rest_density) ||
        !isfinite(p->sound_speed) || !isfinite(p->gamma) ||
        !isfinite(p->viscosity) || !isfinite(p->alpha_visc) ||
        !isfinite(p->surface_tension) || !isfinite(p->gx) || !isfinite(p->gy) ||
        !isfinite(p->gz)) {
        return BM_ERR_NONFINITE;
    }
    if (!(p->dt > 0.0f) || !(p->rest_density > 0.0f) || p->sound_speed < 0.0f ||
        p->viscosity < 0.0f || p->alpha_visc < 0.0f ||
        p->surface_tension < 0.0f) {
        return BM_ERR_RANGE;
    }
    float gamma = p->gamma == 0.0f ? SPH_DEFAULT_GAMMA : p->gamma;
    if (gamma < 1.0f) return BM_ERR_RANGE;
    float inv_rho0 = 1.0f / p->rest_density;
    float B = (p->rest_density * p->sound_speed * p->sound_speed) / gamma;
    float eps_v = 0.01f * p->h * p->h;
    if (!isfinite(inv_rho0) || !isfinite(B) || !isfinite(eps_v) ||
        !(eps_v > 0.0f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_sph_dfsph_params_check(const bm_sph_dfsph_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    const uint32_t allowed =
        BM_SPH_FLAG_KEEP_SORTED | BM_SPH_FLAG_DFSPH_FIXED_ITERS;
    if ((p->flags & ~allowed) != 0u) return BM_ERR_ARG;
    if (p->n == 0u || p->n_substeps == 0u ||
        p->n_substeps > BM_SPH_MAX_SUBSTEPS ||
        p->threads > BM_SPH_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->max_dens_iters > BM_SPH_MAX_DFSPH_ITERS ||
        p->max_div_iters > BM_SPH_MAX_DFSPH_ITERS) {
        return BM_ERR_RANGE;
    }
    size_t pos_b = 0u;
    if (mul_ovf_sz((size_t)p->n, 16u, &pos_b) || pos_b > SPH_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    bm_status hst = check_h_kernel(p->h, p->kernel);
    if (hst != BM_OK) return hst;
    bm_status gst = check_grid_with_h(&p->grid, p->h, NULL);
    if (gst != BM_OK) return gst;
    bm_status bst = bm_sph_bounds_check(&p->bounds);
    if (bst != BM_OK) return bst;
    if (!isfinite(p->dt) || !isfinite(p->rest_density) ||
        !isfinite(p->viscosity) || !isfinite(p->surface_tension) ||
        !isfinite(p->gx) || !isfinite(p->gy) || !isfinite(p->gz) ||
        !isfinite(p->omega) || !isfinite(p->eta_density) ||
        !isfinite(p->eta_div)) {
        return BM_ERR_NONFINITE;
    }
    if (!(p->dt > 0.0f) || !(p->rest_density > 0.0f) || p->viscosity < 0.0f ||
        p->surface_tension < 0.0f) {
        return BM_ERR_RANGE;
    }
    float omega = p->omega == 0.0f ? SPH_DEFAULT_OMEGA : p->omega;
    float eta_d = p->eta_density == 0.0f ? SPH_DEFAULT_ETA : p->eta_density;
    float eta_v = p->eta_div == 0.0f ? SPH_DEFAULT_ETA : p->eta_div;
    if (!(omega > 0.0f) || omega > 1.0f || !(eta_d > 0.0f) || !(eta_v > 0.0f)) {
        return BM_ERR_RANGE;
    }
    float inv_dt = 1.0f / p->dt;
    float inv_dt2 = inv_dt * inv_dt;
    float inv_rho0 = 1.0f / p->rest_density;
    float rh = p->rest_density / p->h;
    float eps_alpha = 1.0e-6f * rh * rh;
    float eps_v = 0.01f * p->h * p->h;
    if (!isfinite(inv_dt) || !isfinite(inv_dt2) || !isfinite(inv_rho0) ||
        !isfinite(rh) || !isfinite(eps_alpha) || !(eps_alpha > 0.0f) ||
        !isfinite(eps_v) || !(eps_v > 0.0f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_sph_query_params_check(const bm_sph_query_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || !valid_query_mode(p->mode)) return BM_ERR_ARG;
    if (p->n == 0u || p->n_channels == 0u ||
        p->n_channels > BM_SPH_MAX_QUERY_CHANNELS ||
        p->threads > BM_SPH_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    size_t attr_b = 0u;
    if (mul_ovf_sz((size_t)p->n, (size_t)p->n_channels, &attr_b) ||
        mul_ovf_sz(attr_b, 4u, &attr_b) || attr_b > SPH_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    bm_status hst = check_h_kernel(p->h, p->kernel);
    if (hst != BM_OK) return hst;
    bm_status gst = check_grid_with_h(&p->grid, p->h, NULL);
    if (gst != BM_OK) return gst;
    if (!isfinite(p->xsph_eps)) return BM_ERR_NONFINITE;
    if (p->xsph_eps < 0.0f || p->xsph_eps > 1.0f) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Cell Coordinate Calculation (Bit-Identical to Metal GPU MTLMathModeSafe)
// ---------------------------------------------------------------------------

static inline void particle_cell_coords(float px, float py, float pz, float ox,
                                        float oy, float oz, float inv_cs,
                                        uint32_t nx, uint32_t ny, uint32_t nz,
                                        uint32_t *cx_out, uint32_t *cy_out,
                                        uint32_t *cz_out)
{
    float fx = floorf((px - ox) * inv_cs);
    float fy = floorf((py - oy) * inv_cs);
    float fz = floorf((pz - oz) * inv_cs);
    *cx_out = (uint32_t)fmaxf(0.0f, fminf((float)(nx - 1u), fx));
    *cy_out = (uint32_t)fmaxf(0.0f, fminf((float)(ny - 1u), fy));
    *cz_out = (uint32_t)fmaxf(0.0f, fminf((float)(nz - 1u), fz));
}

typedef struct cell_check_ctx {
    const uint32_t *cell_ranges;
    uint32_t ncells;
    uint32_t n;
    uint32_t n_parts;
    int err;
} cell_check_ctx;

static void cell_check_worker(void *vctx, uint32_t pid)
{
    cell_check_ctx *c = (cell_check_ctx *)vctx;
    uint32_t lo = (uint32_t)(((uint64_t)c->ncells * pid) / c->n_parts);
    uint32_t hi = (uint32_t)(((uint64_t)c->ncells * (pid + 1u)) / c->n_parts);
    for (uint32_t cid = lo; cid < hi; cid++) {
        uint32_t s = c->cell_ranges[2u * cid];
        uint32_t e = c->cell_ranges[2u * cid + 1u];
        if (s > e || e > c->n) {
            atomic_record_err(&c->err, 2);
            return;
        }
    }
}

static bm_status validate_cell_ranges_cpu(const uint32_t *cell_ranges,
                                          uint32_t ncells, uint32_t n,
                                          uint32_t req_threads)
{
    uint32_t n_parts = resolve_threads(req_threads, ncells, 4096u);
    cell_check_ctx ctx = {cell_ranges, ncells, n, n_parts, 0};
    if (n_parts <= 1u) {
        cell_check_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(cell_check_worker, &ctx, n_parts);
    }
    return err_code_to_status(ctx.err);
}

// ---------------------------------------------------------------------------
// 1. Spatial Grid Hash, Parallel LSD Radix Sort, & Morton Reorder
// ---------------------------------------------------------------------------

typedef struct grid_hash_ctx {
    const float *pos_mass_in;
    const float *vel_in;
    uint32_t *keys_out;
    uint32_t *vals_out;
    uint32_t n;
    float ox, oy, oz, inv_cs;
    uint32_t nx, ny, nz;
    uint32_t n_parts;
    int err;
} grid_hash_ctx;

static void grid_hash_worker(void *vctx, uint32_t pid)
{
    grid_hash_ctx *c = (grid_hash_ctx *)vctx;
    uint32_t lo = (uint32_t)(((uint64_t)c->n * pid) / c->n_parts);
    uint32_t hi = (uint32_t)(((uint64_t)c->n * (pid + 1u)) / c->n_parts);
    int lerr = 0;
    for (uint32_t i = lo; i < hi; i++) {
        float px = c->pos_mass_in[4u * i + 0u];
        float py = c->pos_mass_in[4u * i + 1u];
        float pz = c->pos_mass_in[4u * i + 2u];
        float pm = c->pos_mass_in[4u * i + 3u];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(pm)) {
            lerr = 1;
            c->keys_out[i] = 0u;
            c->vals_out[i] = i;
            continue;
        }
        if (!(pm > 0.0f) && lerr == 0) lerr = 2;
        if (c->vel_in != NULL) {
            float vx = c->vel_in[4u * i + 0u];
            float vy = c->vel_in[4u * i + 1u];
            float vz = c->vel_in[4u * i + 2u];
            if (!isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
                lerr = 1;
            }
        }
        uint32_t cx, cy, cz;
        particle_cell_coords(px, py, pz, c->ox, c->oy, c->oz, c->inv_cs, c->nx,
                             c->ny, c->nz, &cx, &cy, &cz);
        c->keys_out[i] = bm_sph_morton3d_encode(cx, cy, cz);
        c->vals_out[i] = i;
    }
    if (lerr != 0) atomic_record_err(&c->err, lerr);
}

typedef struct radix_pass_ctx {
    const uint32_t *k_in;
    const uint32_t *v_in;
    uint32_t *k_out;
    uint32_t *v_out;
    uint32_t *hist; // [n_parts * 256]
    uint32_t n;
    uint32_t shift;
    uint32_t n_parts;
} radix_pass_ctx;

static void radix_hist_worker(void *vctx, uint32_t pid)
{
    radix_pass_ctx *c = (radix_pass_ctx *)vctx;
    uint32_t lo = (uint32_t)(((uint64_t)c->n * pid) / c->n_parts);
    uint32_t hi = (uint32_t)(((uint64_t)c->n * (pid + 1u)) / c->n_parts);
    uint32_t *h = c->hist + (size_t)pid * 256u;
    memset(h, 0, 256u * sizeof(uint32_t));
    uint32_t sh = c->shift;
    const uint32_t *kin = c->k_in;
    for (uint32_t i = lo; i < hi; i++) {
        h[(kin[i] >> sh) & 0xFFu]++;
    }
}

static void radix_scatter_worker(void *vctx, uint32_t pid)
{
    radix_pass_ctx *c = (radix_pass_ctx *)vctx;
    uint32_t lo = (uint32_t)(((uint64_t)c->n * pid) / c->n_parts);
    uint32_t hi = (uint32_t)(((uint64_t)c->n * (pid + 1u)) / c->n_parts);
    uint32_t off[256];
    memcpy(off, c->hist + (size_t)pid * 256u, 256u * sizeof(uint32_t));
    uint32_t sh = c->shift;
    const uint32_t *kin = c->k_in;
    const uint32_t *vin = c->v_in;
    uint32_t *kout = c->k_out;
    uint32_t *vout = c->v_out;
    for (uint32_t i = lo; i < hi; i++) {
        uint32_t k = kin[i];
        uint32_t d = (k >> sh) & 0xFFu;
        uint32_t pos = off[d]++;
        kout[pos] = k;
        vout[pos] = vin[i];
    }
}

typedef struct grid_reorder_ctx {
    const uint32_t *keys;
    const uint32_t *vals;
    const float *pos_in;
    const float *vel_in;
    const uint32_t *orig_in;
    float *pos_out;
    float *vel_out;
    uint32_t *orig_out;
    uint32_t *cell_ranges;
    uint32_t n;
    uint32_t nx, ny;
    uint32_t n_parts;
} grid_reorder_ctx;

static void grid_reorder_worker(void *vctx, uint32_t pid)
{
    grid_reorder_ctx *c = (grid_reorder_ctx *)vctx;
    uint32_t lo = (uint32_t)(((uint64_t)c->n * pid) / c->n_parts);
    uint32_t hi = (uint32_t)(((uint64_t)c->n * (pid + 1u)) / c->n_parts);
    const uint32_t *ks = c->keys;
    const uint32_t *vs = c->vals;
    for (uint32_t s = lo; s < hi; s++) {
        uint32_t idx = vs[s];
        const float *ps = c->pos_in + (size_t)idx * 4u;
        float *pd = c->pos_out + (size_t)s * 4u;
        pd[0] = ps[0];
        pd[1] = ps[1];
        pd[2] = ps[2];
        pd[3] = ps[3];
        if (c->vel_in != NULL && c->vel_out != NULL) {
            const float *vsrc = c->vel_in + (size_t)idx * 4u;
            float *vdst = c->vel_out + (size_t)s * 4u;
            vdst[0] = vsrc[0];
            vdst[1] = vsrc[1];
            vdst[2] = vsrc[2];
            vdst[3] = 0.0f;
        }
        if (c->orig_out != NULL) {
            c->orig_out[s] = c->orig_in != NULL ? c->orig_in[idx] : idx;
        }
        uint32_t k = ks[s];
        if (s == 0u || ks[s - 1u] != k) {
            uint32_t cx = compact_by_3(k);
            uint32_t cy = compact_by_3(k >> 1u);
            uint32_t cz = compact_by_3(k >> 2u);
            uint32_t cid = (cz * c->ny + cy) * c->nx + cx;
            c->cell_ranges[2u * cid + 0u] = s;
        }
        if (s + 1u == c->n || ks[s + 1u] != k) {
            uint32_t cx = compact_by_3(k);
            uint32_t cy = compact_by_3(k >> 1u);
            uint32_t cz = compact_by_3(k >> 2u);
            uint32_t cid = (cz * c->ny + cy) * c->nx + cx;
            c->cell_ranges[2u * cid + 1u] = s + 1u;
        }
    }
}

static bm_status build_grid_internal(
    const float *pos_mass_in, const float *vel_in, const uint32_t *orig_id_in,
    float *pos_mass_out, float *vel_out, uint32_t *orig_id_out,
    uint32_t *cell_ranges_out, uint32_t n, const bm_sph_grid_desc *grid,
    float eff_cs, uint32_t req_threads, void *ext_scratch)
{
    const uint32_t nx = grid->nx, ny = grid->ny, nz = grid->nz;
    const uint32_t ncells = nx * ny * nz;
    const uint32_t n_parts = resolve_threads(req_threads, n, 2048u);
    const size_t kv_bytes = align_up_64((size_t)n * sizeof(uint32_t));
    const size_t hist_bytes =
        align_up_64((size_t)n_parts * 256u * sizeof(uint32_t));
    const size_t total_sc = 4u * kv_bytes + hist_bytes;

    int sc_slot = -1;
    uint8_t *sc = (uint8_t *)ext_scratch;
    if (sc == NULL) {
        sc = (uint8_t *)sph_scratch_borrow(total_sc, &sc_slot);
        if (sc == NULL) return BM_ERR_MEMORY;
    }

    uint32_t *k0 = (uint32_t *)(sc + 0u * kv_bytes);
    uint32_t *v0 = (uint32_t *)(sc + 1u * kv_bytes);
    uint32_t *k1 = (uint32_t *)(sc + 2u * kv_bytes);
    uint32_t *v1 = (uint32_t *)(sc + 3u * kv_bytes);
    uint32_t *hist = (uint32_t *)(sc + 4u * kv_bytes);

    grid_hash_ctx hctx = {
        pos_mass_in, vel_in, k0, v0, n, grid->origin_x, grid->origin_y,
        grid->origin_z, 1.0f / eff_cs, nx, ny, nz, n_parts, 0};
    if (n_parts <= 1u) {
        grid_hash_worker(&hctx, 0u);
    } else {
        bm_sme_pool_run(grid_hash_worker, &hctx, n_parts);
    }
    bm_status st = err_code_to_status(hctx.err);
    if (st != BM_OK) {
        if (ext_scratch == NULL) sph_scratch_return(sc, sc_slot);
        return st;
    }

    const uint32_t n_passes = grid_radix_passes(nx, ny, nz);
    uint32_t *cur_k = k0, *cur_v = v0, *nxt_k = k1, *nxt_v = v1;
    for (uint32_t pass = 0u; pass < n_passes; pass++) {
        radix_pass_ctx rctx = {cur_k, cur_v, nxt_k, nxt_v,
                               hist,  n,     pass * 8u, n_parts};
        if (n_parts <= 1u) {
            radix_hist_worker(&rctx, 0u);
        } else {
            bm_sme_pool_run(radix_hist_worker, &rctx, n_parts);
        }
        uint32_t sum = 0u;
        for (uint32_t bin = 0u; bin < 256u; bin++) {
            for (uint32_t p = 0u; p < n_parts; p++) {
                uint32_t cnt = hist[(size_t)p * 256u + bin];
                hist[(size_t)p * 256u + bin] = sum;
                sum += cnt;
            }
        }
        if (n_parts <= 1u) {
            radix_scatter_worker(&rctx, 0u);
        } else {
            bm_sme_pool_run(radix_scatter_worker, &rctx, n_parts);
        }
        uint32_t *tk = cur_k;
        cur_k = nxt_k;
        nxt_k = tk;
        uint32_t *tv = cur_v;
        cur_v = nxt_v;
        nxt_v = tv;
    }

    memset(cell_ranges_out, 0, (size_t)ncells * 2u * sizeof(uint32_t));
    grid_reorder_ctx rctx = {
        cur_k,       cur_v,       pos_mass_in, vel_in, orig_id_in,
        pos_mass_out, vel_out,    orig_id_out, cell_ranges_out,
        n,           nx,          ny,          n_parts};
    if (n_parts <= 1u) {
        grid_reorder_worker(&rctx, 0u);
    } else {
        bm_sme_pool_run(grid_reorder_worker, &rctx, n_parts);
    }

    if (ext_scratch == NULL) sph_scratch_return(sc, sc_slot);
    return BM_OK;
}

bm_status bm_cpu_sph_build_grid_f32(const float *pos_mass_in,
                                    const float *vel_in,
                                    const uint32_t *orig_id_in,
                                    float *pos_mass_out, float *vel_out,
                                    uint32_t *orig_id_out,
                                    uint32_t *cell_ranges_out,
                                    const bm_sph_build_grid_params *params,
                                    bm_sph_info *info)
{
    bm_status pst = bm_sph_build_grid_params_check(params);
    if (pst != BM_OK) return pst;
    if (pos_mass_in == NULL || pos_mass_out == NULL || orig_id_out == NULL ||
        cell_ranges_out == NULL) {
        return BM_ERR_ARG;
    }
    if ((vel_in == NULL) != (vel_out == NULL)) return BM_ERR_ARG;

    const size_t n = params->n;
    const size_t pos_b = n * 16u;
    const size_t vel_b = vel_in != NULL ? n * 16u : 0u;
    const size_t id_b = n * 4u;
    const size_t cr_b = (size_t)params->grid.nx * (size_t)params->grid.ny *
                        (size_t)params->grid.nz * 8u;

    const void *outs[4] = {pos_mass_out, vel_out, orig_id_out, cell_ranges_out};
    const size_t ol[4] = {pos_b, vel_b, id_b, cr_b};
    const void *ins[3] = {pos_mass_in, vel_in, orig_id_in};
    const size_t il[3] = {pos_b, vel_b, orig_id_in != NULL ? id_b : 0u};
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (ptrs_overlap(outs[i], ol[i], outs[j], ol[j])) return BM_ERR_ARG;
        }
        for (int k = 0; k < 3; k++) {
            if (ptrs_overlap(outs[i], ol[i], ins[k], il[k])) return BM_ERR_ARG;
        }
    }

    bm_status st = build_grid_internal(
        pos_mass_in, vel_in, orig_id_in, pos_mass_out, vel_out, orig_id_out,
        cell_ranges_out, params->n, &params->grid, params->grid.cell_size,
        params->threads, NULL);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 2. 27-Neighbor Density & Tait EOS Pressure (4-Wide NEON vld4q_f32)
// ---------------------------------------------------------------------------

typedef struct density_ctx {
    const float *pos_mass;
    const uint32_t *cell_ranges;
    float *rho_out;
    float *pressure_out;
    uint32_t n;
    uint32_t p_start;
    uint32_t p_end;
    uint32_t nx, ny, nz;
    float ox, oy, oz, inv_cs;
    float h, h2, inv_h, sigma3;
    float inv_rho0, B, gamma;
    bm_sph_kernel kernel;
    int allow_neg;
    uint32_t n_parts;
    int err;
} density_ctx;

static void density_worker(void *vctx, uint32_t pid)
{
    density_ctx *c = (density_ctx *)vctx;
    const uint32_t total = c->p_end - c->p_start;
    const uint32_t lo =
        c->p_start + (uint32_t)(((uint64_t)total * pid) / c->n_parts);
    const uint32_t hi =
        c->p_start + (uint32_t)(((uint64_t)total * (pid + 1u)) / c->n_parts);

    const float *pm = c->pos_mass;
    const uint32_t *cr = c->cell_ranges;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const float h2 = c->h2, inv_h = c->inv_h, sigma3 = c->sigma3;
    const float32x4_t vh2 = vdupq_n_f32(h2);
    const float32x4_t vinv_h = vdupq_n_f32(inv_h);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vfour = vdupq_n_f32(4.0f);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vsix = vdupq_n_f32(6.0f);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const int is_wend = (c->kernel == BM_SPH_KERNEL_WENDLAND_C2);

    int lerr = 0;
    for (uint32_t i = lo; i < hi; i++) {
        float px = pm[4u * i + 0u];
        float py = pm[4u * i + 1u];
        float pz = pm[4u * i + 2u];
        float mi = pm[4u * i + 3u];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(mi)) {
            lerr = 1;
            c->rho_out[i] = NAN;
            if (c->pressure_out != NULL) c->pressure_out[i] = NAN;
            continue;
        }
        if (!(mi > 0.0f) && lerr == 0) lerr = 2;

        uint32_t cx, cy, cz;
        particle_cell_coords(px, py, pz, c->ox, c->oy, c->oz, c->inv_cs, nx, ny,
                             nz, &cx, &cy, &cz);
        uint32_t x0 = cx > 0u ? cx - 1u : 0u;
        uint32_t x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
        uint32_t y0 = cy > 0u ? cy - 1u : 0u;
        uint32_t y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
        uint32_t z0 = cz > 0u ? cz - 1u : 0u;
        uint32_t z1 = cz + 1u < nz ? cz + 1u : nz - 1u;

        float32x4_t vpx = vdupq_n_f32(px);
        float32x4_t vpy = vdupq_n_f32(py);
        float32x4_t vpz = vdupq_n_f32(pz);
        float32x4_t vrho = vzero;
        float rho_s = 0.0f;

        for (uint32_t gz = z0; gz <= z1; gz++) {
            uint32_t zbase = gz * ny;
            for (uint32_t gy = y0; gy <= y1; gy++) {
                uint32_t ybase = (zbase + gy) * nx;
                for (uint32_t gx = x0; gx <= x1; gx++) {
                    uint32_t cid = ybase + gx;
                    uint32_t s = cr[2u * cid + 0u];
                    uint32_t e = cr[2u * cid + 1u];
                    if (s > e || e > c->n) {
                        if (lerr == 0) lerr = 2;
                        continue;
                    }
                    uint32_t j = s;
                    for (; j + 4u <= e; j += 4u) {
                        float32x4x4_t pj = vld4q_f32(pm + (size_t)j * 4u);
                        float32x4_t dx = vsubq_f32(vpx, pj.val[0]);
                        float32x4_t dy = vsubq_f32(vpy, pj.val[1]);
                        float32x4_t dz = vsubq_f32(vpz, pj.val[2]);
                        float32x4_t r2 = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                        uint32x4_t msk = vcltq_f32(r2, vh2);
                        if (vmaxvq_u32(msk) == 0u) continue;
                        float32x4_t r2_safe = vbslq_f32(msk, r2, vzero);
                        float32x4_t q = vmulq_f32(vsqrtq_f32(r2_safe), vinv_h);
                        float32x4_t w;
                        if (is_wend) {
                            float32x4_t omq = vsubq_f32(vone, q);
                            float32x4_t omq2 = vmulq_f32(omq, omq);
                            float32x4_t omq4 = vmulq_f32(omq2, omq2);
                            w = vmulq_f32(omq4, vfmaq_f32(vone, vfour, q));
                        } else {
                            uint32x4_t le_half = vcleq_f32(q, vhalf);
                            float32x4_t q2 = vmulq_f32(q, q);
                            float32x4_t w_lo = vfmaq_f32(
                                vone, vmulq_f32(vsix, q2), vsubq_f32(q, vone));
                            float32x4_t omq = vsubq_f32(vone, q);
                            float32x4_t w_hi =
                                vmulq_f32(vtwo, vmulq_f32(vmulq_f32(omq, omq), omq));
                            w = vbslq_f32(le_half, w_lo, w_hi);
                        }
                        w = vbslq_f32(msk, w, vzero);
                        vrho = vfmaq_f32(vrho, pj.val[3], w);
                    }
                    for (; j < e; j++) {
                        float dx = px - pm[4u * j + 0u];
                        float dy = py - pm[4u * j + 1u];
                        float dz = pz - pm[4u * j + 2u];
                        float r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < h2) {
                            float q = sqrtf(r2) * inv_h;
                            rho_s += pm[4u * j + 3u] *
                                     eval_w_unscaled(q, c->kernel);
                        }
                    }
                }
            }
        }
        float rho = (vaddvq_f32(vrho) + rho_s) * sigma3;
        if (!isfinite(rho)) {
            lerr = 1;
            c->rho_out[i] = NAN;
            if (c->pressure_out != NULL) c->pressure_out[i] = NAN;
            continue;
        }
        c->rho_out[i] = rho;
        if (c->pressure_out != NULL) {
            float p = eval_tait_pressure(rho, c->inv_rho0, c->B, c->gamma,
                                         c->allow_neg);
            if (!isfinite(p)) {
                lerr = 1;
                c->pressure_out[i] = NAN;
            } else {
                c->pressure_out[i] = p;
            }
        }
    }
    if (lerr != 0) atomic_record_err(&c->err, lerr);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_sph_density_pressure_range(
    const float *pos_mass, const uint32_t *cell_ranges, float *rho_out,
    float *pressure_out, const bm_sph_density_params *params, uint32_t p_start,
    uint32_t p_end)
{
    if (p_start >= p_end) return BM_OK;
    float eff_cs = 0.0f;
    bm_status gst = check_grid_with_h(&params->grid, params->h, &eff_cs);
    if (gst != BM_OK) return gst;
    const float gamma =
        params->gamma == 0.0f ? SPH_DEFAULT_GAMMA : params->gamma;
    const float B = (params->rest_density * params->sound_speed *
                     params->sound_speed) /
                    gamma;
    const uint32_t count = p_end - p_start;
    const uint32_t n_parts = resolve_threads(params->threads, count, 128u);
    density_ctx ctx = {
        pos_mass,
        cell_ranges,
        rho_out,
        pressure_out,
        params->n,
        p_start,
        p_end,
        params->grid.nx,
        params->grid.ny,
        params->grid.nz,
        params->grid.origin_x,
        params->grid.origin_y,
        params->grid.origin_z,
        1.0f / eff_cs,
        params->h,
        params->h * params->h,
        1.0f / params->h,
        kernel_w_sigma(params->h, params->kernel),
        1.0f / params->rest_density,
        B,
        gamma,
        params->kernel,
        (params->flags & BM_SPH_FLAG_ALLOW_NEG_PRESSURE) != 0u ? 1 : 0,
        n_parts,
        0};
    if (n_parts <= 1u) {
        density_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(density_worker, &ctx, n_parts);
    }
    return err_code_to_status(ctx.err);
}

bm_status bm_cpu_sph_density_pressure_f32(
    const float *pos_mass, const uint32_t *cell_ranges, float *rho_out,
    float *pressure_out, const bm_sph_density_params *params,
    bm_sph_info *info)
{
    bm_status pst = bm_sph_density_params_check(params);
    if (pst != BM_OK) return pst;
    if (pos_mass == NULL || cell_ranges == NULL || rho_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = params->n;
    const size_t pos_b = n * 16u;
    const size_t sc_b = n * 4u;
    const uint32_t ncells = params->grid.nx * params->grid.ny * params->grid.nz;
    const size_t cr_b = (size_t)ncells * 8u;
    if (ptrs_overlap(rho_out, sc_b, pos_mass, pos_b) ||
        ptrs_overlap(rho_out, sc_b, cell_ranges, cr_b)) {
        return BM_ERR_ARG;
    }
    if (pressure_out != NULL) {
        if (ptrs_overlap(pressure_out, sc_b, rho_out, sc_b) ||
            ptrs_overlap(pressure_out, sc_b, pos_mass, pos_b) ||
            ptrs_overlap(pressure_out, sc_b, cell_ranges, cr_b)) {
            return BM_ERR_ARG;
        }
    }
    bm_status cst =
        validate_cell_ranges_cpu(cell_ranges, ncells, params->n, params->threads);
    if (cst != BM_OK) return cst;
    bm_status st = bm_cpu_sph_density_pressure_range(
        pos_mass, cell_ranges, rho_out, pressure_out, params, 0u, params->n);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 3. Akinci Color-Field Normals & Symmetric SPH Forces (4-Wide NEON)
// ---------------------------------------------------------------------------

typedef struct normals_ctx {
    const float *pos_mass;
    const float *rho;
    const uint32_t *cell_ranges;
    float *normals_out; // [n * 4]
    uint32_t n;
    uint32_t p_start;
    uint32_t p_end;
    uint32_t nx, ny, nz;
    float ox, oy, oz, inv_cs;
    float h, h2, inv_h, grad_sigma;
    bm_sph_kernel kernel;
    uint32_t n_parts;
    int err;
} normals_ctx;

static void normals_worker(void *vctx, uint32_t pid)
{
    normals_ctx *c = (normals_ctx *)vctx;
    const uint32_t total = c->p_end - c->p_start;
    const uint32_t lo =
        c->p_start + (uint32_t)(((uint64_t)total * pid) / c->n_parts);
    const uint32_t hi =
        c->p_start + (uint32_t)(((uint64_t)total * (pid + 1u)) / c->n_parts);

    const float *pm = c->pos_mass;
    const float *rho = c->rho;
    const uint32_t *cr = c->cell_ranges;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const float h = c->h, h2 = c->h2, inv_h = c->inv_h, gs = c->grad_sigma;
    const int is_wend = (c->kernel == BM_SPH_KERNEL_WENDLAND_C2);
    const float32x4_t vh2 = vdupq_n_f32(h2);
    const float32x4_t vinv_h = vdupq_n_f32(inv_h);
    const float32x4_t vgs = vdupq_n_f32(gs);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vthree = vdupq_n_f32(3.0f);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    int lerr = 0;
    for (uint32_t i = lo; i < hi; i++) {
        float px = pm[4u * i + 0u];
        float py = pm[4u * i + 1u];
        float pz = pm[4u * i + 2u];
        float mi = pm[4u * i + 3u];
        float ri = rho[i];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(mi) ||
            !isfinite(ri)) {
            lerr = 1;
            c->normals_out[4u * i + 0u] = NAN;
            c->normals_out[4u * i + 1u] = NAN;
            c->normals_out[4u * i + 2u] = NAN;
            c->normals_out[4u * i + 3u] = 0.0f;
            continue;
        }
        if ((!(mi > 0.0f) || !(ri > 0.0f)) && lerr == 0) lerr = 2;

        uint32_t cx, cy, cz;
        particle_cell_coords(px, py, pz, c->ox, c->oy, c->oz, c->inv_cs, nx, ny,
                             nz, &cx, &cy, &cz);
        uint32_t x0 = cx > 0u ? cx - 1u : 0u;
        uint32_t x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
        uint32_t y0 = cy > 0u ? cy - 1u : 0u;
        uint32_t y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
        uint32_t z0 = cz > 0u ? cz - 1u : 0u;
        uint32_t z1 = cz + 1u < nz ? cz + 1u : nz - 1u;

        float32x4_t vpx = vdupq_n_f32(px);
        float32x4_t vpy = vdupq_n_f32(py);
        float32x4_t vpz = vdupq_n_f32(pz);
        float32x4_t vnx = vzero, vny = vzero, vnz = vzero;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;

        for (uint32_t gz = z0; gz <= z1; gz++) {
            uint32_t zbase = gz * ny;
            for (uint32_t gy = y0; gy <= y1; gy++) {
                uint32_t ybase = (zbase + gy) * nx;
                for (uint32_t gx = x0; gx <= x1; gx++) {
                    uint32_t cid = ybase + gx;
                    uint32_t s = cr[2u * cid + 0u];
                    uint32_t e = cr[2u * cid + 1u];
                    if (s > e || e > c->n) {
                        if (lerr == 0) lerr = 2;
                        continue;
                    }
                    uint32_t j = s;
                    for (; j + 4u <= e; j += 4u) {
                        float32x4x4_t pj = vld4q_f32(pm + (size_t)j * 4u);
                        float32x4_t dx = vsubq_f32(vpx, pj.val[0]);
                        float32x4_t dy = vsubq_f32(vpy, pj.val[1]);
                        float32x4_t dz = vsubq_f32(vpz, pj.val[2]);
                        float32x4_t r2 = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                        uint32x4_t msk =
                            vandq_u32(vcgtq_f32(r2, vzero), vcltq_f32(r2, vh2));
                        if (vmaxvq_u32(msk) == 0u) continue;
                        float32x4_t rj = vld1q_f32(rho + j);
                        float32x4_t rj_safe = vbslq_f32(
                            vcgtq_f32(rj, vzero), rj, vone);
                        float32x4_t r2_safe = vbslq_f32(msk, r2, vzero);
                        float32x4_t q = vmulq_f32(vsqrtq_f32(r2_safe), vinv_h);
                        float32x4_t dw;
                        if (is_wend) {
                            float32x4_t omq = vsubq_f32(vone, q);
                            dw = vmulq_f32(
                                vgs, vmulq_f32(vmulq_f32(omq, omq), omq));
                        } else {
                            uint32x4_t le_h = vcleq_f32(q, vhalf);
                            float32x4_t dw_lo = vmulq_f32(
                                vgs, vsubq_f32(vmulq_f32(vthree, q), vtwo));
                            float32x4_t omq = vsubq_f32(vone, q);
                            float32x4_t q_safe = vbslq_f32(le_h, vone, q);
                            float32x4_t dw_hi = vnegq_f32(vmulq_f32(
                                vgs, vdivq_f32(vmulq_f32(omq, omq), q_safe)));
                            dw = vbslq_f32(le_h, dw_lo, dw_hi);
                        }
                        float32x4_t fac =
                            vmulq_f32(vdivq_f32(pj.val[3], rj_safe), dw);
                        fac = vbslq_f32(msk, fac, vzero);
                        vnx = vfmaq_f32(vnx, fac, dx);
                        vny = vfmaq_f32(vny, fac, dy);
                        vnz = vfmaq_f32(vnz, fac, dz);
                    }
                    for (; j < e; j++) {
                        float dx = px - pm[4u * j + 0u];
                        float dy = py - pm[4u * j + 1u];
                        float dz = pz - pm[4u * j + 2u];
                        float r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > 0.0f && r2 < h2) {
                            float rj = rho[j];
                            if (!(rj > 0.0f)) continue;
                            float q = sqrtf(r2) * inv_h;
                            float dw = eval_dw_over_r_scaled(q, gs, c->kernel);
                            float fac = (pm[4u * j + 3u] / rj) * dw;
                            sx += fac * dx;
                            sy += fac * dy;
                            sz += fac * dz;
                        }
                    }
                }
            }
        }
        float ox = h * (vaddvq_f32(vnx) + sx);
        float oy = h * (vaddvq_f32(vny) + sy);
        float oz = h * (vaddvq_f32(vnz) + sz);
        if (!isfinite(ox) || !isfinite(oy) || !isfinite(oz)) lerr = 1;
        c->normals_out[4u * i + 0u] = ox;
        c->normals_out[4u * i + 1u] = oy;
        c->normals_out[4u * i + 2u] = oz;
        c->normals_out[4u * i + 3u] = 0.0f;
    }
    if (lerr != 0) atomic_record_err(&c->err, lerr);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_sph_normals_range(
    const float *pos_mass, const float *rho, const uint32_t *cell_ranges,
    float *normals_out, const bm_sph_forces_params *params, uint32_t p_start,
    uint32_t p_end)
{
    if (p_start >= p_end) return BM_OK;
    float eff_cs = 0.0f;
    bm_status gst = check_grid_with_h(&params->grid, params->h, &eff_cs);
    if (gst != BM_OK) return gst;
    const uint32_t count = p_end - p_start;
    const uint32_t n_parts = resolve_threads(params->threads, count, 128u);
    normals_ctx ctx = {pos_mass,
                       rho,
                       cell_ranges,
                       normals_out,
                       params->n,
                       p_start,
                       p_end,
                       params->grid.nx,
                       params->grid.ny,
                       params->grid.nz,
                       params->grid.origin_x,
                       params->grid.origin_y,
                       params->grid.origin_z,
                       1.0f / eff_cs,
                       params->h,
                       params->h * params->h,
                       1.0f / params->h,
                       kernel_grad_sigma(params->h, params->kernel),
                       params->kernel,
                       n_parts,
                       0};
    if (n_parts <= 1u) {
        normals_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(normals_worker, &ctx, n_parts);
    }
    return err_code_to_status(ctx.err);
}

typedef struct forces_ctx {
    const float *pos_mass;
    const float *vel;
    const float *rho;
    const float *pressure; // NULL allowed internally for DFSPH non-pressure pass
    const float *normals;  // NULL when surface_tension == 0
    const uint32_t *cell_ranges;
    float *acc_out;
    uint32_t n;
    uint32_t p_start;
    uint32_t p_end;
    uint32_t nx, ny, nz;
    float ox, oy, oz, inv_cs;
    float h, h2, inv_h, grad_sigma, coh_sigma, eps_v;
    float rho0, cs, visc, alpha_visc, st;
    float gx, gy, gz;
    bm_sph_kernel kernel;
    uint32_t n_parts;
    int err;
} forces_ctx;

static void forces_worker(void *vctx, uint32_t pid)
{
    forces_ctx *c = (forces_ctx *)vctx;
    const uint32_t total = c->p_end - c->p_start;
    const uint32_t lo =
        c->p_start + (uint32_t)(((uint64_t)total * pid) / c->n_parts);
    const uint32_t hi =
        c->p_start + (uint32_t)(((uint64_t)total * (pid + 1u)) / c->n_parts);

    const float *pm = c->pos_mass;
    const float *vel = c->vel;
    const float *rho = c->rho;
    const float *pres = c->pressure;
    const float *nrm = c->normals;
    const uint32_t *cr = c->cell_ranges;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const float h = c->h, h2 = c->h2, inv_h = c->inv_h;
    const float gs = c->grad_sigma, coh_s = c->coh_sigma, eps_v = c->eps_v;
    const float visc = c->visc, alpha_ch = c->alpha_visc * c->cs * h;
    const float st_g = c->st, two_rho0 = 2.0f * c->rho0;
    const int is_wend = (c->kernel == BM_SPH_KERNEL_WENDLAND_C2);
    const int do_pres = (pres != NULL);
    const int do_visc = (visc > 0.0f);
    const int do_art = (alpha_ch > 0.0f);
    const int do_st = (st_g > 0.0f && nrm != NULL);

    const float32x4_t vh2 = vdupq_n_f32(h2);
    const float32x4_t vinv_h = vdupq_n_f32(inv_h);
    const float32x4_t vgs = vdupq_n_f32(gs);
    const float32x4_t veps_v = vdupq_n_f32(eps_v);
    const float32x4_t vvisc = vdupq_n_f32(visc);
    const float32x4_t valpha_ch = vdupq_n_f32(alpha_ch);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t vthree = vdupq_n_f32(3.0f);
    const float32x4_t vcoh_s = vdupq_n_f32(coh_s);
    const float32x4_t vst_g = vdupq_n_f32(st_g);
    const float32x4_t v2rho0 = vdupq_n_f32(two_rho0);
    const float32x4_t v1_64 = vdupq_n_f32(1.0f / 64.0f);

    int lerr = 0;
    for (uint32_t i = lo; i < hi; i++) {
        float px = pm[4u * i + 0u];
        float py = pm[4u * i + 1u];
        float pz = pm[4u * i + 2u];
        float mi = pm[4u * i + 3u];
        float vx = vel[4u * i + 0u];
        float vy = vel[4u * i + 1u];
        float vz = vel[4u * i + 2u];
        float ri = rho[i];
        float pi = do_pres ? pres[i] : 0.0f;
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(mi) ||
            !isfinite(vx) || !isfinite(vy) || !isfinite(vz) || !isfinite(ri) ||
            !isfinite(pi)) {
            lerr = 1;
            c->acc_out[4u * i + 0u] = NAN;
            c->acc_out[4u * i + 1u] = NAN;
            c->acc_out[4u * i + 2u] = NAN;
            c->acc_out[4u * i + 3u] = 0.0f;
            continue;
        }
        if (!(mi > 0.0f) || !(ri > 0.0f)) {
            if (lerr == 0) lerr = 2;
            c->acc_out[4u * i + 0u] = 0.0f;
            c->acc_out[4u * i + 1u] = 0.0f;
            c->acc_out[4u * i + 2u] = 0.0f;
            c->acc_out[4u * i + 3u] = 0.0f;
            continue;
        }

        float inv_ri = 1.0f / ri;
        float pr2_i = do_pres ? (pi * inv_ri * inv_ri) : 0.0f;
        float nix = do_st ? nrm[4u * i + 0u] : 0.0f;
        float niy = do_st ? nrm[4u * i + 1u] : 0.0f;
        float niz = do_st ? nrm[4u * i + 2u] : 0.0f;

        uint32_t cx, cy, cz;
        particle_cell_coords(px, py, pz, c->ox, c->oy, c->oz, c->inv_cs, nx, ny,
                             nz, &cx, &cy, &cz);
        uint32_t x0 = cx > 0u ? cx - 1u : 0u;
        uint32_t x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
        uint32_t y0 = cy > 0u ? cy - 1u : 0u;
        uint32_t y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
        uint32_t z0 = cz > 0u ? cz - 1u : 0u;
        uint32_t z1 = cz + 1u < nz ? cz + 1u : nz - 1u;

        float32x4_t vpx = vdupq_n_f32(px);
        float32x4_t vpy = vdupq_n_f32(py);
        float32x4_t vpz = vdupq_n_f32(pz);
        float32x4_t vmi = vdupq_n_f32(mi);
        float32x4_t vvx = vdupq_n_f32(vx);
        float32x4_t vvy = vdupq_n_f32(vy);
        float32x4_t vvz = vdupq_n_f32(vz);
        float32x4_t vri = vdupq_n_f32(ri);
        float32x4_t vinv_ri = vdupq_n_f32(inv_ri);
        float32x4_t vpr2_i = vdupq_n_f32(pr2_i);
        float32x4_t vnix = vdupq_n_f32(nix);
        float32x4_t vniy = vdupq_n_f32(niy);
        float32x4_t vniz = vdupq_n_f32(niz);

        float32x4_t vax = vzero, vay = vzero, vaz = vzero;
        float sax = 0.0f, say = 0.0f, saz = 0.0f;

        for (uint32_t gz = z0; gz <= z1; gz++) {
            uint32_t zbase = gz * ny;
            for (uint32_t gy = y0; gy <= y1; gy++) {
                uint32_t ybase = (zbase + gy) * nx;
                for (uint32_t gx = x0; gx <= x1; gx++) {
                    uint32_t cid = ybase + gx;
                    uint32_t s = cr[2u * cid + 0u];
                    uint32_t e = cr[2u * cid + 1u];
                    if (s > e || e > c->n) {
                        if (lerr == 0) lerr = 2;
                        continue;
                    }
                    uint32_t j = s;
                    for (; j + 4u <= e; j += 4u) {
                        float32x4x4_t pj = vld4q_f32(pm + (size_t)j * 4u);
                        float32x4_t dx = vsubq_f32(vpx, pj.val[0]);
                        float32x4_t dy = vsubq_f32(vpy, pj.val[1]);
                        float32x4_t dz = vsubq_f32(vpz, pj.val[2]);
                        float32x4_t r2 = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                        uint32x4_t msk =
                            vandq_u32(vcgtq_f32(r2, vzero), vcltq_f32(r2, vh2));
                        if (vmaxvq_u32(msk) == 0u) continue;

                        float32x4_t rj = vld1q_f32(rho + j);
                        float32x4_t mj_raw = pj.val[3];
                        uint32x4_t rj_ok = vcgtq_f32(rj, vzero);
                        uint32x4_t mj_ok = vcgtq_f32(mj_raw, vzero);
                        float32x4_t rj_safe = vbslq_f32(rj_ok, rj, vone);
                        float32x4_t mj = vbslq_f32(mj_ok, mj_raw, vone);
                        uint32x4_t active =
                            vandq_u32(msk, vandq_u32(rj_ok, mj_ok));
                        if (vmaxvq_u32(active) == 0u) continue;
                        float32x4_t r2_safe = vbslq_f32(active, r2, vone);
                        float32x4_t r = vsqrtq_f32(r2_safe);
                        float32x4_t q = vmulq_f32(r, vinv_h);

                        float32x4_t dw;
                        if (is_wend) {
                            float32x4_t omq = vsubq_f32(vone, q);
                            dw = vmulq_f32(
                                vgs, vmulq_f32(vmulq_f32(omq, omq), omq));
                        } else {
                            uint32x4_t le_h = vcleq_f32(q, vhalf);
                            float32x4_t dw_lo = vmulq_f32(
                                vgs, vsubq_f32(vmulq_f32(vthree, q), vtwo));
                            float32x4_t omq = vsubq_f32(vone, q);
                            float32x4_t q_safe = vbslq_f32(le_h, vone, q);
                            float32x4_t dw_hi = vnegq_f32(vmulq_f32(
                                vgs, vdivq_f32(vmulq_f32(omq, omq), q_safe)));
                            dw = vbslq_f32(le_h, dw_lo, dw_hi);
                        }

                        float32x4_t inv_rj = vdivq_f32(vone, rj_safe);
                        float32x4_t radial = vzero;

                        if (do_pres) {
                            float32x4_t prj = vld1q_f32(pres + j);
                            float32x4_t pr2_j =
                                vmulq_f32(prj, vmulq_f32(inv_rj, inv_rj));
                            radial = vsubq_f32(
                                radial,
                                vmulq_f32(mj, vmulq_f32(vaddq_f32(vpr2_i, pr2_j),
                                                        dw)));
                        }

                        if (do_visc || do_art) {
                            float32x4x4_t vj = vld4q_f32(vel + (size_t)j * 4u);
                            float32x4_t dvx = vsubq_f32(vvx, vj.val[0]);
                            float32x4_t dvy = vsubq_f32(vvy, vj.val[1]);
                            float32x4_t dvz = vsubq_f32(vvz, vj.val[2]);
                            float32x4_t inv_r2e =
                                vdivq_f32(vone, vaddq_f32(r2_safe, veps_v));

                            if (do_visc) {
                                // nu * m_j * (rho_i + rho_j)/(rho_i * rho_j)
                                // * (r2 * dw / (r2 + eps_v)) * v_ij
                                float32x4_t sym_r = vaddq_f32(vinv_ri, inv_rj);
                                float32x4_t vf = vmulq_f32(
                                    vvisc,
                                    vmulq_f32(
                                        mj,
                                        vmulq_f32(sym_r,
                                                  vmulq_f32(vmulq_f32(r2_safe,
                                                                      dw),
                                                            inv_r2e))));
                                vf = vbslq_f32(active, vf, vzero);
                                vax = vfmaq_f32(vax, vf, dvx);
                                vay = vfmaq_f32(vay, vf, dvy);
                                vaz = vfmaq_f32(vaz, vf, dvz);
                            }

                            if (do_art) {
                                float32x4_t vr = vfmaq_f32(
                                    vfmaq_f32(vmulq_f32(dvx, dx), dvy, dy), dvz,
                                    dz);
                                uint32x4_t app = vcltq_f32(vr, vzero);
                                float32x4_t rho_bar =
                                    vmulq_f32(vhalf, vaddq_f32(vri, rj_safe));
                                float32x4_t pi_ij = vnegq_f32(vdivq_f32(
                                    vmulq_f32(valpha_ch, vr),
                                    vmulq_f32(rho_bar,
                                              vaddq_f32(r2_safe, veps_v))));
                                pi_ij = vbslq_f32(app, pi_ij, vzero);
                                radial = vsubq_f32(
                                    radial,
                                    vmulq_f32(mj, vmulq_f32(pi_ij, dw)));
                            }
                        }

                        if (do_st) {
                            float32x4_t kij =
                                vdivq_f32(v2rho0, vaddq_f32(vri, rj_safe));
                            float32x4_t omq = vsubq_f32(vone, q);
                            float32x4_t t = vmulq_f32(
                                vmulq_f32(vmulq_f32(omq, omq), omq),
                                vmulq_f32(vmulq_f32(q, q), q));
                            uint32x4_t le_h = vcleq_f32(q, vhalf);
                            float32x4_t c_lo =
                                vsubq_f32(vmulq_f32(vtwo, t), v1_64);
                            float32x4_t c_val =
                                vmulq_f32(vcoh_s, vbslq_f32(le_h, c_lo, t));
                            float32x4_t coh = vnegq_f32(vmulq_f32(
                                kij, vmulq_f32(vst_g, vmulq_f32(mj, c_val))));
                            radial = vaddq_f32(radial, vdivq_f32(coh, r));

                            float32x4x4_t nj = vld4q_f32(nrm + (size_t)j * 4u);
                            float32x4_t mfac = vdivq_f32(
                                vmulq_f32(vtwo, mj), vaddq_f32(vmi, mj));
                            float32x4_t cf = vnegq_f32(
                                vmulq_f32(kij, vmulq_f32(vst_g, mfac)));
                            cf = vbslq_f32(active, cf, vzero);
                            vax = vfmaq_f32(vax, cf, vsubq_f32(vnix, nj.val[0]));
                            vay = vfmaq_f32(vay, cf, vsubq_f32(vniy, nj.val[1]));
                            vaz = vfmaq_f32(vaz, cf, vsubq_f32(vniz, nj.val[2]));
                        }

                        radial = vbslq_f32(active, radial, vzero);
                        vax = vfmaq_f32(vax, radial, dx);
                        vay = vfmaq_f32(vay, radial, dy);
                        vaz = vfmaq_f32(vaz, radial, dz);
                    }

                    for (; j < e; j++) {
                        float dx = px - pm[4u * j + 0u];
                        float dy = py - pm[4u * j + 1u];
                        float dz = pz - pm[4u * j + 2u];
                        float r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > 0.0f && r2 < h2) {
                            float rj = rho[j];
                            float mj = pm[4u * j + 3u];
                            if (!(rj > 0.0f) || !(mj > 0.0f)) continue;
                            float r = sqrtf(r2);
                            float q = r * inv_h;
                            float dw = eval_dw_over_r_scaled(q, gs, c->kernel);
                            float inv_rj = 1.0f / rj;
                            float radial = 0.0f;
                            if (do_pres) {
                                float pr2_j = pres[j] * inv_rj * inv_rj;
                                radial -= mj * (pr2_i + pr2_j) * dw;
                            }
                            if (do_visc || do_art) {
                                float dvx = vx - vel[4u * j + 0u];
                                float dvy = vy - vel[4u * j + 1u];
                                float dvz = vz - vel[4u * j + 2u];
                                if (do_visc) {
                                    float vf = visc * mj * (inv_ri + inv_rj) *
                                               ((r2 * dw) / (r2 + eps_v));
                                    sax += vf * dvx;
                                    say += vf * dvy;
                                    saz += vf * dvz;
                                }
                                if (do_art) {
                                    float vr = dvx * dx + dvy * dy + dvz * dz;
                                    if (vr < 0.0f) {
                                        float rho_bar = 0.5f * (ri + rj);
                                        float pi_ij = -(alpha_ch * vr) /
                                                      (rho_bar * (r2 + eps_v));
                                        radial -= mj * pi_ij * dw;
                                    }
                                }
                            }
                            if (do_st) {
                                float kij = two_rho0 / (ri + rj);
                                float c_val = eval_akinci_c(q, coh_s);
                                radial -= (kij * st_g * mj * c_val) / r;
                                float mfac = (2.0f * mj) / (mi + mj);
                                float cf = -kij * st_g * mfac;
                                sax += cf * (nix - nrm[4u * j + 0u]);
                                say += cf * (niy - nrm[4u * j + 1u]);
                                saz += cf * (niz - nrm[4u * j + 2u]);
                            }
                            sax += radial * dx;
                            say += radial * dy;
                            saz += radial * dz;
                        }
                    }
                }
            }
        }

        float ax = vaddvq_f32(vax) + sax + c->gx;
        float ay = vaddvq_f32(vay) + say + c->gy;
        float az = vaddvq_f32(vaz) + saz + c->gz;
        if (!isfinite(ax) || !isfinite(ay) || !isfinite(az)) lerr = 1;
        c->acc_out[4u * i + 0u] = ax;
        c->acc_out[4u * i + 1u] = ay;
        c->acc_out[4u * i + 2u] = az;
        c->acc_out[4u * i + 3u] = 0.0f;
    }
    if (lerr != 0) atomic_record_err(&c->err, lerr);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_sph_forces_range(
    const float *pos_mass, const float *vel, const float *rho,
    const float *pressure, const float *normals_opt,
    const uint32_t *cell_ranges, float *acc_out,
    const bm_sph_forces_params *params, uint32_t p_start, uint32_t p_end)
{
    if (p_start >= p_end) return BM_OK;
    float eff_cs = 0.0f;
    bm_status gst = check_grid_with_h(&params->grid, params->h, &eff_cs);
    if (gst != BM_OK) return gst;
    const uint32_t count = p_end - p_start;
    const uint32_t n_parts = resolve_threads(params->threads, count, 128u);
    forces_ctx ctx = {pos_mass,
                      vel,
                      rho,
                      pressure,
                      normals_opt,
                      cell_ranges,
                      acc_out,
                      params->n,
                      p_start,
                      p_end,
                      params->grid.nx,
                      params->grid.ny,
                      params->grid.nz,
                      params->grid.origin_x,
                      params->grid.origin_y,
                      params->grid.origin_z,
                      1.0f / eff_cs,
                      params->h,
                      params->h * params->h,
                      1.0f / params->h,
                      kernel_grad_sigma(params->h, params->kernel),
                      akinci_coh_sigma(params->h),
                      0.01f * params->h * params->h,
                      params->rest_density,
                      params->sound_speed,
                      params->viscosity,
                      params->alpha_visc,
                      params->surface_tension,
                      params->gx,
                      params->gy,
                      params->gz,
                      params->kernel,
                      n_parts,
                      0};
    if (n_parts <= 1u) {
        forces_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(forces_worker, &ctx, n_parts);
    }
    return err_code_to_status(ctx.err);
}

bm_status bm_cpu_sph_forces_f32(const float *pos_mass, const float *vel,
                                const float *rho, const float *pressure,
                                const uint32_t *cell_ranges, float *acc_out,
                                const bm_sph_forces_params *params,
                                bm_sph_info *info)
{
    bm_status pst = bm_sph_forces_params_check(params);
    if (pst != BM_OK) return pst;
    if (pos_mass == NULL || vel == NULL || rho == NULL || pressure == NULL ||
        cell_ranges == NULL || acc_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = params->n;
    const size_t vec_b = n * 16u;
    const size_t sc_b = n * 4u;
    const uint32_t ncells = params->grid.nx * params->grid.ny * params->grid.nz;
    const size_t cr_b = (size_t)ncells * 8u;
    if (ptrs_overlap(acc_out, vec_b, pos_mass, vec_b) ||
        ptrs_overlap(acc_out, vec_b, vel, vec_b) ||
        ptrs_overlap(acc_out, vec_b, rho, sc_b) ||
        ptrs_overlap(acc_out, vec_b, pressure, sc_b) ||
        ptrs_overlap(acc_out, vec_b, cell_ranges, cr_b)) {
        return BM_ERR_ARG;
    }
    bm_status cst =
        validate_cell_ranges_cpu(cell_ranges, ncells, params->n, params->threads);
    if (cst != BM_OK) return cst;

    float *normals = NULL;
    int n_slot = -1;
    if (params->surface_tension > 0.0f) {
        normals = (float *)sph_scratch_borrow(vec_b, &n_slot);
        if (normals == NULL) return BM_ERR_MEMORY;
        bm_status nst = bm_cpu_sph_normals_range(pos_mass, rho, cell_ranges,
                                                 normals, params, 0u, params->n);
        if (nst != BM_OK) {
            sph_scratch_return(normals, n_slot);
            return nst;
        }
    }
    bm_status st = bm_cpu_sph_forces_range(pos_mass, vel, rho, pressure,
                                           normals, cell_ranges, acc_out,
                                           params, 0u, params->n);
    if (normals != NULL) sph_scratch_return(normals, n_slot);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Boundary Collisions & Symplectic Euler Integration
// ---------------------------------------------------------------------------

static inline void apply_boundary_collision(float *px, float *py, float *pz,
                                            float *vx, float *vy, float *vz,
                                            const bm_sph_bounds *b,
                                            int has_plane, float pnx, float pny,
                                            float pnz, float pd)
{
    const float e = b->restitution;
    const float damp = 1.0f - b->wall_friction;

    if (*px < b->min_x) {
        *px = b->min_x;
        if (*vx < 0.0f) *vx = -e * (*vx);
        *vy *= damp;
        *vz *= damp;
    } else if (*px > b->max_x) {
        *px = b->max_x;
        if (*vx > 0.0f) *vx = -e * (*vx);
        *vy *= damp;
        *vz *= damp;
    }
    if (*py < b->min_y) {
        *py = b->min_y;
        if (*vy < 0.0f) *vy = -e * (*vy);
        *vx *= damp;
        *vz *= damp;
    } else if (*py > b->max_y) {
        *py = b->max_y;
        if (*vy > 0.0f) *vy = -e * (*vy);
        *vx *= damp;
        *vz *= damp;
    }
    if (*pz < b->min_z) {
        *pz = b->min_z;
        if (*vz < 0.0f) *vz = -e * (*vz);
        *vx *= damp;
        *vy *= damp;
    } else if (*pz > b->max_z) {
        *pz = b->max_z;
        if (*vz > 0.0f) *vz = -e * (*vz);
        *vx *= damp;
        *vy *= damp;
    }

    if (b->sphere_radius > 0.0f) {
        float dx = *px - b->sphere_x;
        float dy = *py - b->sphere_y;
        float dz = *pz - b->sphere_z;
        float d2 = dx * dx + dy * dy + dz * dz;
        float r2 = b->sphere_radius * b->sphere_radius;
        if (d2 < r2) {
            float nx = 0.0f, ny = 1.0f, nz = 0.0f;
            if (d2 > 1.0e-20f) {
                float inv_d = 1.0f / sqrtf(d2);
                nx = dx * inv_d;
                ny = dy * inv_d;
                nz = dz * inv_d;
            }
            *px = b->sphere_x + b->sphere_radius * nx;
            *py = b->sphere_y + b->sphere_radius * ny;
            *pz = b->sphere_z + b->sphere_radius * nz;
            float vn = (*vx) * nx + (*vy) * ny + (*vz) * nz;
            if (vn < 0.0f) {
                float vtx = (*vx) - vn * nx;
                float vty = (*vy) - vn * ny;
                float vtz = (*vz) - vn * nz;
                float vnew = -e * vn;
                *vx = vnew * nx + damp * vtx;
                *vy = vnew * ny + damp * vty;
                *vz = vnew * nz + damp * vtz;
            }
        }
    }

    if (has_plane) {
        float dist = pnx * (*px) + pny * (*py) + pnz * (*pz) + pd;
        if (dist < 0.0f) {
            *px -= dist * pnx;
            *py -= dist * pny;
            *pz -= dist * pnz;
            float vn = (*vx) * pnx + (*vy) * pny + (*vz) * pnz;
            if (vn < 0.0f) {
                float vtx = (*vx) - vn * pnx;
                float vty = (*vy) - vn * pny;
                float vtz = (*vz) - vn * pnz;
                float vnew = -e * vn;
                *vx = vnew * pnx + damp * vtx;
                *vy = vnew * pny + damp * vty;
                *vz = vnew * pnz + damp * vtz;
            }
        }
    }
}

typedef struct integrate_ctx {
    float *pos_mass;
    float *vel;
    const float *acc; // NULL for pure position advection (DFSPH)
    bm_sph_bounds bounds;
    float dt;
    int has_plane;
    float pnx, pny, pnz, pd;
    uint32_t n;
    uint32_t n_parts;
    int err;
} integrate_ctx;

static void integrate_worker(void *vctx, uint32_t pid)
{
    integrate_ctx *c = (integrate_ctx *)vctx;
    uint32_t lo = (uint32_t)(((uint64_t)c->n * pid) / c->n_parts);
    uint32_t hi = (uint32_t)(((uint64_t)c->n * (pid + 1u)) / c->n_parts);
    int lerr = 0;
    for (uint32_t i = lo; i < hi; i++) {
        float px = c->pos_mass[4u * i + 0u];
        float py = c->pos_mass[4u * i + 1u];
        float pz = c->pos_mass[4u * i + 2u];
        float vx = c->vel[4u * i + 0u];
        float vy = c->vel[4u * i + 1u];
        float vz = c->vel[4u * i + 2u];
        if (c->acc != NULL) {
            vx += c->dt * c->acc[4u * i + 0u];
            vy += c->dt * c->acc[4u * i + 1u];
            vz += c->dt * c->acc[4u * i + 2u];
        }
        px += c->dt * vx;
        py += c->dt * vy;
        pz += c->dt * vz;
        apply_boundary_collision(&px, &py, &pz, &vx, &vy, &vz, &c->bounds,
                                 c->has_plane, c->pnx, c->pny, c->pnz, c->pd);
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(vx) ||
            !isfinite(vy) || !isfinite(vz)) {
            lerr = 1;
        }
        c->pos_mass[4u * i + 0u] = px;
        c->pos_mass[4u * i + 1u] = py;
        c->pos_mass[4u * i + 2u] = pz;
        c->vel[4u * i + 0u] = vx;
        c->vel[4u * i + 1u] = vy;
        c->vel[4u * i + 2u] = vz;
        c->vel[4u * i + 3u] = 0.0f;
    }
    if (lerr != 0) atomic_record_err(&c->err, lerr);
}

typedef struct scatter_out_ctx {
    const float *pos_s;
    const float *vel_s;
    const float *rho_s;
    const uint32_t *orig_s;
    float *pos_out;
    float *vel_out;
    float *rho_out;
    uint32_t *orig_out;
    uint32_t n;
    int keep_sorted;
    uint32_t n_parts;
} scatter_out_ctx;

static void scatter_out_worker(void *vctx, uint32_t pid)
{
    scatter_out_ctx *c = (scatter_out_ctx *)vctx;
    uint32_t lo = (uint32_t)(((uint64_t)c->n * pid) / c->n_parts);
    uint32_t hi = (uint32_t)(((uint64_t)c->n * (pid + 1u)) / c->n_parts);
    for (uint32_t s = lo; s < hi; s++) {
        uint32_t dst = c->keep_sorted ? s : c->orig_s[s];
        c->pos_out[4u * dst + 0u] = c->pos_s[4u * s + 0u];
        c->pos_out[4u * dst + 1u] = c->pos_s[4u * s + 1u];
        c->pos_out[4u * dst + 2u] = c->pos_s[4u * s + 2u];
        c->pos_out[4u * dst + 3u] = c->pos_s[4u * s + 3u];
        c->vel_out[4u * dst + 0u] = c->vel_s[4u * s + 0u];
        c->vel_out[4u * dst + 1u] = c->vel_s[4u * s + 1u];
        c->vel_out[4u * dst + 2u] = c->vel_s[4u * s + 2u];
        c->vel_out[4u * dst + 3u] = 0.0f;
        if (c->rho_out != NULL && c->rho_s != NULL) {
            c->rho_out[dst] = c->rho_s[s];
        }
        if (c->orig_out != NULL) {
            c->orig_out[dst] = c->keep_sorted ? c->orig_s[s] : dst;
        }
    }
}

static void extract_plane_params(const bm_sph_bounds *b, int *has_plane,
                                 float *pnx, float *pny, float *pnz, float *pd)
{
    float pn2 = b->plane_nx * b->plane_nx + b->plane_ny * b->plane_ny +
                b->plane_nz * b->plane_nz;
    if (pn2 > 0.0f) {
        float inv_pn = 1.0f / sqrtf(pn2);
        *has_plane = 1;
        *pnx = b->plane_nx * inv_pn;
        *pny = b->plane_ny * inv_pn;
        *pnz = b->plane_nz * inv_pn;
        *pd = b->plane_d * inv_pn;
    } else {
        *has_plane = 0;
        *pnx = *pny = *pnz = *pd = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 4. Multi-Substep WCSPH Symplectic Integrator
// ---------------------------------------------------------------------------

bm_status bm_cpu_sph_wcsph_step_f32(const float *pos_mass_in,
                                    const float *vel_in, float *pos_mass_out,
                                    float *vel_out, float *rho_out,
                                    uint32_t *orig_id_out,
                                    const bm_sph_wcsph_params *params,
                                    bm_sph_info *info)
{
    bm_status pst = bm_sph_wcsph_params_check(params);
    if (pst != BM_OK) return pst;
    if (pos_mass_in == NULL || vel_in == NULL || pos_mass_out == NULL ||
        vel_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = params->n;
    const size_t vec_b = (size_t)n * 16u;
    const size_t sc_b = (size_t)n * 4u;
    if (ptrs_partial_overlap(pos_mass_out, vec_b, pos_mass_in, vec_b) ||
        ptrs_partial_overlap(vel_out, vec_b, vel_in, vec_b) ||
        ptrs_overlap(pos_mass_out, vec_b, vel_in, vec_b) ||
        ptrs_overlap(vel_out, vec_b, pos_mass_in, vec_b) ||
        ptrs_overlap(pos_mass_out, vec_b, vel_out, vec_b)) {
        return BM_ERR_ARG;
    }
    if (rho_out != NULL) {
        if (ptrs_overlap(rho_out, sc_b, pos_mass_in, vec_b) ||
            ptrs_overlap(rho_out, sc_b, vel_in, vec_b) ||
            ptrs_overlap(rho_out, sc_b, pos_mass_out, vec_b) ||
            ptrs_overlap(rho_out, sc_b, vel_out, vec_b)) {
            return BM_ERR_ARG;
        }
    }
    if (orig_id_out != NULL) {
        if (ptrs_overlap(orig_id_out, sc_b, pos_mass_in, vec_b) ||
            ptrs_overlap(orig_id_out, sc_b, vel_in, vec_b) ||
            ptrs_overlap(orig_id_out, sc_b, pos_mass_out, vec_b) ||
            ptrs_overlap(orig_id_out, sc_b, vel_out, vec_b) ||
            (rho_out != NULL && ptrs_overlap(orig_id_out, sc_b, rho_out, sc_b))) {
            return BM_ERR_ARG;
        }
    }

    float eff_cs = 0.0f;
    bm_status gst = check_grid_with_h(&params->grid, params->h, &eff_cs);
    if (gst != BM_OK) return gst;
    const uint32_t ncells = params->grid.nx * params->grid.ny * params->grid.nz;
    const uint32_t n_parts = resolve_threads(params->threads, n, 2048u);

    const size_t vec_a = align_up_64(vec_b);
    const size_t sc_a = align_up_64(sc_b);
    const size_t cr_a = align_up_64((size_t)ncells * 8u);
    const size_t hist_a =
        align_up_64((size_t)n_parts * 256u * sizeof(uint32_t));
    const size_t grid_sc_a = 4u * sc_a + hist_a;
    // Scratch layout:
    //   pos_a, pos_b, vel_a, vel_b, acc, normals(opt): 6 * vec_a
    //   rho, pres, id_a, id_b: 4 * sc_a
    //   cell_ranges: cr_a
    //   grid_sc: grid_sc_a
    const int need_nrm = (params->surface_tension > 0.0f);
    const size_t total_sc = (need_nrm ? 6u : 5u) * vec_a + 4u * sc_a + cr_a +
                            grid_sc_a;

    int sc_slot = -1;
    uint8_t *sc = (uint8_t *)sph_scratch_borrow(total_sc, &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    size_t off = 0u;
    float *pos_a = (float *)(sc + off);
    off += vec_a;
    float *pos_b = (float *)(sc + off);
    off += vec_a;
    float *vel_a = (float *)(sc + off);
    off += vec_a;
    float *vel_b = (float *)(sc + off);
    off += vec_a;
    float *acc = (float *)(sc + off);
    off += vec_a;
    float *nrm = NULL;
    if (need_nrm) {
        nrm = (float *)(sc + off);
        off += vec_a;
    }
    float *rho = (float *)(sc + off);
    off += sc_a;
    float *pres = (float *)(sc + off);
    off += sc_a;
    uint32_t *id_a = (uint32_t *)(sc + off);
    off += sc_a;
    uint32_t *id_b = (uint32_t *)(sc + off);
    off += sc_a;
    uint32_t *cell_ranges = (uint32_t *)(sc + off);
    off += cr_a;
    void *grid_sc = (void *)(sc + off);

    bm_sph_density_params dp = {
        n,
        params->grid,
        params->kernel,
        params->h,
        params->rest_density,
        params->sound_speed,
        params->gamma,
        params->threads,
        params->flags & BM_SPH_FLAG_ALLOW_NEG_PRESSURE};
    dp.grid.cell_size = eff_cs;

    bm_sph_forces_params fp = {n,
                               params->grid,
                               params->kernel,
                               params->h,
                               params->rest_density,
                               params->sound_speed,
                               params->viscosity,
                               params->alpha_visc,
                               params->surface_tension,
                               params->gx,
                               params->gy,
                               params->gz,
                               params->threads,
                               0u};
    fp.grid.cell_size = eff_cs;

    int has_plane = 0;
    float pnx = 0.0f, pny = 0.0f, pnz = 0.0f, pd = 0.0f;
    extract_plane_params(&params->bounds, &has_plane, &pnx, &pny, &pnz, &pd);

    const float *cur_pos = pos_mass_in;
    const float *cur_vel = vel_in;
    const uint32_t *cur_id = NULL;
    float *dst_pos = pos_a;
    float *dst_vel = vel_a;
    uint32_t *dst_id = id_a;

    bm_status st = BM_OK;
    for (uint32_t sub = 0u; sub < params->n_substeps; sub++) {
        st = build_grid_internal(cur_pos, cur_vel, cur_id, dst_pos, dst_vel,
                                 dst_id, cell_ranges, n, &dp.grid, eff_cs,
                                 params->threads, grid_sc);
        if (st != BM_OK) break;

        st = bm_cpu_sph_density_pressure_range(dst_pos, cell_ranges, rho, pres,
                                               &dp, 0u, n);
        if (st != BM_OK) break;

        if (need_nrm) {
            st = bm_cpu_sph_normals_range(dst_pos, rho, cell_ranges, nrm, &fp,
                                          0u, n);
            if (st != BM_OK) break;
        }

        st = bm_cpu_sph_forces_range(dst_pos, dst_vel, rho, pres, nrm,
                                     cell_ranges, acc, &fp, 0u, n);
        if (st != BM_OK) break;

        uint32_t iparts = resolve_threads(params->threads, n, 2048u);
        integrate_ctx ictx = {dst_pos,   dst_vel, acc, params->bounds,
                              params->dt, has_plane, pnx, pny, pnz, pd,
                              n,         iparts,  0};
        if (iparts <= 1u) {
            integrate_worker(&ictx, 0u);
        } else {
            bm_sme_pool_run(integrate_worker, &ictx, iparts);
        }
        st = err_code_to_status(ictx.err);
        if (st != BM_OK) break;

        cur_pos = dst_pos;
        cur_vel = dst_vel;
        cur_id = dst_id;
        dst_pos = (dst_pos == pos_a) ? pos_b : pos_a;
        dst_vel = (dst_vel == vel_a) ? vel_b : vel_a;
        dst_id = (dst_id == id_a) ? id_b : id_a;
    }

    if (st == BM_OK) {
        const int keep_sorted = (params->flags & BM_SPH_FLAG_KEEP_SORTED) != 0u;
        uint32_t sparts = resolve_threads(params->threads, n, 2048u);
        scatter_out_ctx sctx = {cur_pos, cur_vel, rho,      cur_id,
                                pos_mass_out, vel_out, rho_out, orig_id_out,
                                n,       keep_sorted, sparts};
        if (sparts <= 1u) {
            scatter_out_worker(&sctx, 0u);
        } else {
            bm_sme_pool_run(scatter_out_worker, &sctx, sparts);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = n;
        }
    }

    sph_scratch_return(sc, sc_slot);
    return st;
}

// ---------------------------------------------------------------------------
// 5. Divergence-Free Incompressible SPH (DFSPH — Bender & Koschier)
// ---------------------------------------------------------------------------

typedef struct dfsph_da_ctx {
    const float *pos_mass;
    const uint32_t *cell_ranges;
    float *rho_out;
    float *inv_d_out; // 1 / D_i (0 when D_i <= eps_alpha)
    uint32_t n;
    uint32_t nx, ny, nz;
    float ox, oy, oz, inv_cs;
    float h, h2, inv_h, sigma3, grad_sigma, eps_alpha;
    bm_sph_kernel kernel;
    uint32_t n_parts;
    int err;
} dfsph_da_ctx;

static void dfsph_density_alpha_worker(void *vctx, uint32_t pid)
{
    dfsph_da_ctx *c = (dfsph_da_ctx *)vctx;
    const uint32_t lo = (uint32_t)(((uint64_t)c->n * pid) / c->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)c->n * (pid + 1u)) / c->n_parts);
    const float *pm = c->pos_mass;
    const uint32_t *cr = c->cell_ranges;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const float h2 = c->h2, inv_h = c->inv_h, sig3 = c->sigma3,
                gs = c->grad_sigma, eps_a = c->eps_alpha;
    const int is_wend = (c->kernel == BM_SPH_KERNEL_WENDLAND_C2);

    const float32x4_t vh2 = vdupq_n_f32(h2);
    const float32x4_t vinv_h = vdupq_n_f32(inv_h);
    const float32x4_t vgs = vdupq_n_f32(gs);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t vthree = vdupq_n_f32(3.0f);
    const float32x4_t vfour = vdupq_n_f32(4.0f);
    const float32x4_t vsix = vdupq_n_f32(6.0f);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    int lerr = 0;
    for (uint32_t i = lo; i < hi; i++) {
        float px = pm[4u * i + 0u];
        float py = pm[4u * i + 1u];
        float pz = pm[4u * i + 2u];
        float mi = pm[4u * i + 3u];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(mi)) {
            lerr = 1;
            c->rho_out[i] = NAN;
            c->inv_d_out[i] = 0.0f;
            continue;
        }
        if (!(mi > 0.0f) && lerr == 0) lerr = 2;

        uint32_t cx, cy, cz;
        particle_cell_coords(px, py, pz, c->ox, c->oy, c->oz, c->inv_cs, nx, ny,
                             nz, &cx, &cy, &cz);
        uint32_t x0 = cx > 0u ? cx - 1u : 0u;
        uint32_t x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
        uint32_t y0 = cy > 0u ? cy - 1u : 0u;
        uint32_t y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
        uint32_t z0 = cz > 0u ? cz - 1u : 0u;
        uint32_t z1 = cz + 1u < nz ? cz + 1u : nz - 1u;

        float32x4_t vpx = vdupq_n_f32(px);
        float32x4_t vpy = vdupq_n_f32(py);
        float32x4_t vpz = vdupq_n_f32(pz);
        float32x4_t vmi = vdupq_n_f32(mi);

        float32x4_t vrho = vzero, vgx = vzero, vgy = vzero, vgz = vzero,
                    vsum2 = vzero;
        float srho = 0.0f, sgx = 0.0f, sgy = 0.0f, sgz = 0.0f, ssum2 = 0.0f;

        for (uint32_t gz = z0; gz <= z1; gz++) {
            uint32_t zbase = gz * ny;
            for (uint32_t gy = y0; gy <= y1; gy++) {
                uint32_t ybase = (zbase + gy) * nx;
                for (uint32_t gx = x0; gx <= x1; gx++) {
                    uint32_t cid = ybase + gx;
                    uint32_t s = cr[2u * cid + 0u];
                    uint32_t e = cr[2u * cid + 1u];
                    if (s > e || e > c->n) {
                        if (lerr == 0) lerr = 2;
                        continue;
                    }
                    uint32_t j = s;
                    for (; j + 4u <= e; j += 4u) {
                        float32x4x4_t pj = vld4q_f32(pm + (size_t)j * 4u);
                        float32x4_t dx = vsubq_f32(vpx, pj.val[0]);
                        float32x4_t dy = vsubq_f32(vpy, pj.val[1]);
                        float32x4_t dz = vsubq_f32(vpz, pj.val[2]);
                        float32x4_t r2 = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                        uint32x4_t msk = vcltq_f32(r2, vh2);
                        if (vmaxvq_u32(msk) == 0u) continue;

                        float32x4_t r2_safe = vbslq_f32(msk, r2, vzero);
                        float32x4_t q = vmulq_f32(vsqrtq_f32(r2_safe), vinv_h);
                        float32x4_t w, dw;
                        if (is_wend) {
                            float32x4_t omq = vsubq_f32(vone, q);
                            float32x4_t omq2 = vmulq_f32(omq, omq);
                            float32x4_t omq3 = vmulq_f32(omq2, omq);
                            w = vmulq_f32(vmulq_f32(omq3, omq),
                                          vfmaq_f32(vone, vfour, q));
                            dw = vmulq_f32(vgs, omq3);
                        } else {
                            uint32x4_t le_h = vcleq_f32(q, vhalf);
                            float32x4_t q2 = vmulq_f32(q, q);
                            float32x4_t w_lo = vfmaq_f32(
                                vone, vmulq_f32(vsix, q2), vsubq_f32(q, vone));
                            float32x4_t omq = vsubq_f32(vone, q);
                            float32x4_t omq2 = vmulq_f32(omq, omq);
                            float32x4_t w_hi =
                                vmulq_f32(vtwo, vmulq_f32(omq2, omq));
                            w = vbslq_f32(le_h, w_lo, w_hi);
                            float32x4_t dw_lo = vmulq_f32(
                                vgs, vsubq_f32(vmulq_f32(vthree, q), vtwo));
                            float32x4_t q_safe = vbslq_f32(le_h, vone, q);
                            float32x4_t dw_hi = vnegq_f32(
                                vmulq_f32(vgs, vdivq_f32(omq2, q_safe)));
                            dw = vbslq_f32(le_h, dw_lo, dw_hi);
                        }
                        w = vbslq_f32(msk, w, vzero);
                        vrho = vfmaq_f32(vrho, pj.val[3], w);

                        uint32x4_t gmsk = vandq_u32(msk, vcgtq_f32(r2, vzero));
                        float32x4_t mdw =
                            vbslq_f32(gmsk, vmulq_f32(pj.val[3], dw), vzero);
                        vgx = vfmaq_f32(vgx, mdw, dx);
                        vgy = vfmaq_f32(vgy, mdw, dy);
                        vgz = vfmaq_f32(vgz, mdw, dz);
                        // m_i * m_j * ||grad W||^2 = m_i * m_j * (dw^2 * r2)
                        float32x4_t dw2r2 =
                            vmulq_f32(vmulq_f32(dw, dw), r2_safe);
                        float32x4_t t2 = vbslq_f32(
                            gmsk,
                            vmulq_f32(vmulq_f32(vmi, pj.val[3]), dw2r2), vzero);
                        vsum2 = vaddq_f32(vsum2, t2);
                    }
                    for (; j < e; j++) {
                        float dx = px - pm[4u * j + 0u];
                        float dy = py - pm[4u * j + 1u];
                        float dz = pz - pm[4u * j + 2u];
                        float r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < h2) {
                            float mj = pm[4u * j + 3u];
                            float q = sqrtf(r2) * inv_h;
                            srho += mj * eval_w_unscaled(q, c->kernel);
                            if (r2 > 0.0f) {
                                float dw =
                                    eval_dw_over_r_scaled(q, gs, c->kernel);
                                float mdw = mj * dw;
                                sgx += mdw * dx;
                                sgy += mdw * dy;
                                sgz += mdw * dz;
                                ssum2 += mi * mj * (dw * dw * r2);
                            }
                        }
                    }
                }
            }
        }
        float rho = (vaddvq_f32(vrho) + srho) * sig3;
        float gx = vaddvq_f32(vgx) + sgx;
        float gy = vaddvq_f32(vgy) + sgy;
        float gz = vaddvq_f32(vgz) + sgz;
        float sum2 = vaddvq_f32(vsum2) + ssum2;
        float D = (gx * gx + gy * gy + gz * gz) + sum2;
        if (!isfinite(rho) || !isfinite(D)) {
            lerr = 1;
            c->rho_out[i] = NAN;
            c->inv_d_out[i] = 0.0f;
            continue;
        }
        c->rho_out[i] = rho;
        c->inv_d_out[i] = (D > eps_a) ? (1.0f / D) : 0.0f;
    }
    if (lerr != 0) atomic_record_err(&c->err, lerr);
}

typedef struct dfsph_k_ctx {
    const float *pos_mass;
    const float *vel;
    const float *rho;
    const float *inv_d;
    const uint32_t *cell_ranges;
    float *k_out;
    float part_max[BM_SPH_MAX_THREADS];
    uint32_t n;
    uint32_t nx, ny, nz;
    float ox, oy, oz, inv_cs;
    float h2, inv_h, grad_sigma;
    float dt, inv_dt, inv_dt2, rho0, inv_rho0, omega;
    bm_sph_kernel kernel;
    int is_div_mode; // 0 = constant density, 1 = divergence free
    uint32_t n_parts;
    int err;
} dfsph_k_ctx;

static void dfsph_compute_k_worker(void *vctx, uint32_t pid)
{
    dfsph_k_ctx *c = (dfsph_k_ctx *)vctx;
    const uint32_t lo = (uint32_t)(((uint64_t)c->n * pid) / c->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)c->n * (pid + 1u)) / c->n_parts);
    const float *pm = c->pos_mass;
    const float *vel = c->vel;
    const float *rho = c->rho;
    const float *inv_d = c->inv_d;
    const uint32_t *cr = c->cell_ranges;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const float h2 = c->h2, inv_h = c->inv_h, gs = c->grad_sigma;
    const int is_wend = (c->kernel == BM_SPH_KERNEL_WENDLAND_C2);

    const float32x4_t vh2 = vdupq_n_f32(h2);
    const float32x4_t vinv_h = vdupq_n_f32(inv_h);
    const float32x4_t vgs = vdupq_n_f32(gs);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t vthree = vdupq_n_f32(3.0f);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    float local_max = 0.0f;
    int lerr = 0;

    for (uint32_t i = lo; i < hi; i++) {
        float px = pm[4u * i + 0u];
        float py = pm[4u * i + 1u];
        float pz = pm[4u * i + 2u];
        float vx = vel[4u * i + 0u];
        float vy = vel[4u * i + 1u];
        float vz = vel[4u * i + 2u];
        uint32_t cx, cy, cz;
        particle_cell_coords(px, py, pz, c->ox, c->oy, c->oz, c->inv_cs, nx, ny,
                             nz, &cx, &cy, &cz);
        uint32_t x0 = cx > 0u ? cx - 1u : 0u;
        uint32_t x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
        uint32_t y0 = cy > 0u ? cy - 1u : 0u;
        uint32_t y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
        uint32_t z0 = cz > 0u ? cz - 1u : 0u;
        uint32_t z1 = cz + 1u < nz ? cz + 1u : nz - 1u;

        float32x4_t vpx = vdupq_n_f32(px);
        float32x4_t vpy = vdupq_n_f32(py);
        float32x4_t vpz = vdupq_n_f32(pz);
        float32x4_t vvx = vdupq_n_f32(vx);
        float32x4_t vvy = vdupq_n_f32(vy);
        float32x4_t vvz = vdupq_n_f32(vz);
        float32x4_t vdr = vzero;
        float sdr = 0.0f;

        for (uint32_t gz = z0; gz <= z1; gz++) {
            uint32_t zbase = gz * ny;
            for (uint32_t gy = y0; gy <= y1; gy++) {
                uint32_t ybase = (zbase + gy) * nx;
                for (uint32_t gx = x0; gx <= x1; gx++) {
                    uint32_t cid = ybase + gx;
                    uint32_t s = cr[2u * cid + 0u];
                    uint32_t e = cr[2u * cid + 1u];
                    uint32_t j = s;
                    for (; j + 4u <= e; j += 4u) {
                        float32x4x4_t pj = vld4q_f32(pm + (size_t)j * 4u);
                        float32x4_t dx = vsubq_f32(vpx, pj.val[0]);
                        float32x4_t dy = vsubq_f32(vpy, pj.val[1]);
                        float32x4_t dz = vsubq_f32(vpz, pj.val[2]);
                        float32x4_t r2 = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                        uint32x4_t msk =
                            vandq_u32(vcgtq_f32(r2, vzero), vcltq_f32(r2, vh2));
                        if (vmaxvq_u32(msk) == 0u) continue;
                        float32x4x4_t vj = vld4q_f32(vel + (size_t)j * 4u);
                        float32x4_t dvx = vsubq_f32(vvx, vj.val[0]);
                        float32x4_t dvy = vsubq_f32(vvy, vj.val[1]);
                        float32x4_t dvz = vsubq_f32(vvz, vj.val[2]);
                        float32x4_t vdot = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(dvx, dx), dvy, dy), dvz, dz);
                        float32x4_t r2_safe = vbslq_f32(msk, r2, vone);
                        float32x4_t q = vmulq_f32(vsqrtq_f32(r2_safe), vinv_h);
                        float32x4_t dw;
                        if (is_wend) {
                            float32x4_t omq = vsubq_f32(vone, q);
                            dw = vmulq_f32(
                                vgs, vmulq_f32(vmulq_f32(omq, omq), omq));
                        } else {
                            uint32x4_t le_h = vcleq_f32(q, vhalf);
                            float32x4_t dw_lo = vmulq_f32(
                                vgs, vsubq_f32(vmulq_f32(vthree, q), vtwo));
                            float32x4_t omq = vsubq_f32(vone, q);
                            float32x4_t q_safe = vbslq_f32(le_h, vone, q);
                            float32x4_t dw_hi = vnegq_f32(vmulq_f32(
                                vgs, vdivq_f32(vmulq_f32(omq, omq), q_safe)));
                            dw = vbslq_f32(le_h, dw_lo, dw_hi);
                        }
                        float32x4_t term =
                            vmulq_f32(pj.val[3], vmulq_f32(dw, vdot));
                        vdr = vaddq_f32(vdr, vbslq_f32(msk, term, vzero));
                    }
                    for (; j < e; j++) {
                        float dx = px - pm[4u * j + 0u];
                        float dy = py - pm[4u * j + 1u];
                        float dz = pz - pm[4u * j + 2u];
                        float r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > 0.0f && r2 < h2) {
                            float q = sqrtf(r2) * inv_h;
                            float dw = eval_dw_over_r_scaled(q, gs, c->kernel);
                            float dvx = vx - vel[4u * j + 0u];
                            float dvy = vy - vel[4u * j + 1u];
                            float dvz = vz - vel[4u * j + 2u];
                            sdr += pm[4u * j + 3u] * dw *
                                   (dvx * dx + dvy * dy + dvz * dz);
                        }
                    }
                }
            }
        }
        float drho_dt = vaddvq_f32(vdr) + sdr;
        float rel_err = 0.0f;
        float ki = 0.0f;
        if (!c->is_div_mode) {
            float rho_star = rho[i] + c->dt * drho_dt;
            float err_rho = rho_star - c->rho0;
            if (err_rho < 0.0f) err_rho = 0.0f;
            rel_err = err_rho * c->inv_rho0;
            ki = c->omega * err_rho * c->inv_dt2 * inv_d[i];
        } else {
            float err_div = drho_dt > 0.0f ? drho_dt : 0.0f;
            rel_err = (c->dt * err_div) * c->inv_rho0;
            ki = c->omega * err_div * c->inv_dt * inv_d[i];
        }
        if (!isfinite(drho_dt) || !isfinite(rel_err) || !isfinite(ki)) {
            lerr = 1;
            if (c->k_out != NULL) c->k_out[i] = 0.0f;
            continue;
        }
        if (rel_err > local_max) local_max = rel_err;
        if (c->k_out != NULL) c->k_out[i] = ki;
    }
    c->part_max[pid] = local_max;
    if (lerr != 0) atomic_record_err(&c->err, lerr);
}

typedef struct dfsph_apply_ctx {
    const float *pos_mass;
    const float *k_in;
    const uint32_t *cell_ranges;
    float *vel_io;
    uint32_t n;
    uint32_t nx, ny, nz;
    float ox, oy, oz, inv_cs;
    float h2, inv_h, grad_sigma, dt;
    bm_sph_kernel kernel;
    uint32_t n_parts;
    int err;
} dfsph_apply_ctx;

static void dfsph_apply_k_worker(void *vctx, uint32_t pid)
{
    dfsph_apply_ctx *c = (dfsph_apply_ctx *)vctx;
    const uint32_t lo = (uint32_t)(((uint64_t)c->n * pid) / c->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)c->n * (pid + 1u)) / c->n_parts);
    const float *pm = c->pos_mass;
    const float *kin = c->k_in;
    const uint32_t *cr = c->cell_ranges;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const float h2 = c->h2, inv_h = c->inv_h, gs = c->grad_sigma, dt = c->dt;
    const int is_wend = (c->kernel == BM_SPH_KERNEL_WENDLAND_C2);

    const float32x4_t vh2 = vdupq_n_f32(h2);
    const float32x4_t vinv_h = vdupq_n_f32(inv_h);
    const float32x4_t vgs = vdupq_n_f32(gs);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t vthree = vdupq_n_f32(3.0f);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    int lerr = 0;
    for (uint32_t i = lo; i < hi; i++) {
        float px = pm[4u * i + 0u];
        float py = pm[4u * i + 1u];
        float pz = pm[4u * i + 2u];
        float ki = kin[i];
        uint32_t cx, cy, cz;
        particle_cell_coords(px, py, pz, c->ox, c->oy, c->oz, c->inv_cs, nx, ny,
                             nz, &cx, &cy, &cz);
        uint32_t x0 = cx > 0u ? cx - 1u : 0u;
        uint32_t x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
        uint32_t y0 = cy > 0u ? cy - 1u : 0u;
        uint32_t y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
        uint32_t z0 = cz > 0u ? cz - 1u : 0u;
        uint32_t z1 = cz + 1u < nz ? cz + 1u : nz - 1u;

        float32x4_t vpx = vdupq_n_f32(px);
        float32x4_t vpy = vdupq_n_f32(py);
        float32x4_t vpz = vdupq_n_f32(pz);
        float32x4_t vki = vdupq_n_f32(ki);
        float32x4_t vax = vzero, vay = vzero, vaz = vzero;
        float sax = 0.0f, say = 0.0f, saz = 0.0f;

        for (uint32_t gz = z0; gz <= z1; gz++) {
            uint32_t zbase = gz * ny;
            for (uint32_t gy = y0; gy <= y1; gy++) {
                uint32_t ybase = (zbase + gy) * nx;
                for (uint32_t gx = x0; gx <= x1; gx++) {
                    uint32_t cid = ybase + gx;
                    uint32_t s = cr[2u * cid + 0u];
                    uint32_t e = cr[2u * cid + 1u];
                    uint32_t j = s;
                    for (; j + 4u <= e; j += 4u) {
                        float32x4x4_t pj = vld4q_f32(pm + (size_t)j * 4u);
                        float32x4_t dx = vsubq_f32(vpx, pj.val[0]);
                        float32x4_t dy = vsubq_f32(vpy, pj.val[1]);
                        float32x4_t dz = vsubq_f32(vpz, pj.val[2]);
                        float32x4_t r2 = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                        uint32x4_t msk =
                            vandq_u32(vcgtq_f32(r2, vzero), vcltq_f32(r2, vh2));
                        if (vmaxvq_u32(msk) == 0u) continue;
                        float32x4_t kj = vld1q_f32(kin + j);
                        float32x4_t ksum = vaddq_f32(vki, kj);
                        if (vmaxvq_u32(vcgtq_f32(ksum, vzero)) == 0u) continue;
                        float32x4_t r2_safe = vbslq_f32(msk, r2, vone);
                        float32x4_t q = vmulq_f32(vsqrtq_f32(r2_safe), vinv_h);
                        float32x4_t dw;
                        if (is_wend) {
                            float32x4_t omq = vsubq_f32(vone, q);
                            dw = vmulq_f32(
                                vgs, vmulq_f32(vmulq_f32(omq, omq), omq));
                        } else {
                            uint32x4_t le_h = vcleq_f32(q, vhalf);
                            float32x4_t dw_lo = vmulq_f32(
                                vgs, vsubq_f32(vmulq_f32(vthree, q), vtwo));
                            float32x4_t omq = vsubq_f32(vone, q);
                            float32x4_t q_safe = vbslq_f32(le_h, vone, q);
                            float32x4_t dw_hi = vnegq_f32(vmulq_f32(
                                vgs, vdivq_f32(vmulq_f32(omq, omq), q_safe)));
                            dw = vbslq_f32(le_h, dw_lo, dw_hi);
                        }
                        float32x4_t fac = vbslq_f32(
                            msk, vmulq_f32(pj.val[3], vmulq_f32(ksum, dw)),
                            vzero);
                        vax = vfmaq_f32(vax, fac, dx);
                        vay = vfmaq_f32(vay, fac, dy);
                        vaz = vfmaq_f32(vaz, fac, dz);
                    }
                    for (; j < e; j++) {
                        float ksum = ki + kin[j];
                        if (ksum == 0.0f) continue;
                        float dx = px - pm[4u * j + 0u];
                        float dy = py - pm[4u * j + 1u];
                        float dz = pz - pm[4u * j + 2u];
                        float r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > 0.0f && r2 < h2) {
                            float q = sqrtf(r2) * inv_h;
                            float dw = eval_dw_over_r_scaled(q, gs, c->kernel);
                            float fac = pm[4u * j + 3u] * ksum * dw;
                            sax += fac * dx;
                            say += fac * dy;
                            saz += fac * dz;
                        }
                    }
                }
            }
        }
        float nvx = c->vel_io[4u * i + 0u] - dt * (vaddvq_f32(vax) + sax);
        float nvy = c->vel_io[4u * i + 1u] - dt * (vaddvq_f32(vay) + say);
        float nvz = c->vel_io[4u * i + 2u] - dt * (vaddvq_f32(vaz) + saz);
        if (!isfinite(nvx) || !isfinite(nvy) || !isfinite(nvz)) lerr = 1;
        c->vel_io[4u * i + 0u] = nvx;
        c->vel_io[4u * i + 1u] = nvy;
        c->vel_io[4u * i + 2u] = nvz;
    }
    if (lerr != 0) atomic_record_err(&c->err, lerr);
}

typedef struct vel_add_ctx {
    float *vel_io;
    const float *acc;
    float dt;
    uint32_t n;
    uint32_t n_parts;
} vel_add_ctx;

static void vel_add_worker(void *vctx, uint32_t pid)
{
    vel_add_ctx *c = (vel_add_ctx *)vctx;
    uint32_t lo = (uint32_t)(((uint64_t)c->n * pid) / c->n_parts);
    uint32_t hi = (uint32_t)(((uint64_t)c->n * (pid + 1u)) / c->n_parts);
    for (uint32_t i = lo; i < hi; i++) {
        c->vel_io[4u * i + 0u] += c->dt * c->acc[4u * i + 0u];
        c->vel_io[4u * i + 1u] += c->dt * c->acc[4u * i + 1u];
        c->vel_io[4u * i + 2u] += c->dt * c->acc[4u * i + 2u];
        c->vel_io[4u * i + 3u] = 0.0f;
    }
}

static bm_status run_dfsph_jacobi_cpu(
    const float *pos_mass, float *vel_io, const float *rho, const float *inv_d,
    const uint32_t *cell_ranges, float *k_buf, uint32_t n,
    const bm_sph_grid_desc *grid, float eff_cs, float h, bm_sph_kernel kernel,
    float dt, float rho0, float omega, float eta, uint32_t max_iters,
    int is_div_mode, int fixed_iters, uint32_t req_threads, uint32_t *iters_out,
    int *conv_out, double *err_out)
{
    const uint32_t n_parts = resolve_threads(req_threads, n, 128u);
    const float inv_dt = 1.0f / dt;
    const float gs = kernel_grad_sigma(h, kernel);
    uint32_t iters_done = 0u;
    int converged = 0;
    double final_err = 0.0;

    dfsph_k_ctx kctx;
    memset(&kctx, 0, sizeof kctx);
    kctx.pos_mass = pos_mass;
    kctx.vel = vel_io;
    kctx.rho = rho;
    kctx.inv_d = inv_d;
    kctx.cell_ranges = cell_ranges;
    kctx.k_out = k_buf;
    kctx.n = n;
    kctx.nx = grid->nx;
    kctx.ny = grid->ny;
    kctx.nz = grid->nz;
    kctx.ox = grid->origin_x;
    kctx.oy = grid->origin_y;
    kctx.oz = grid->origin_z;
    kctx.inv_cs = 1.0f / eff_cs;
    kctx.h2 = h * h;
    kctx.inv_h = 1.0f / h;
    kctx.grad_sigma = gs;
    kctx.dt = dt;
    kctx.inv_dt = inv_dt;
    kctx.inv_dt2 = inv_dt * inv_dt;
    kctx.rho0 = rho0;
    kctx.inv_rho0 = 1.0f / rho0;
    kctx.omega = omega;
    kctx.kernel = kernel;
    kctx.is_div_mode = is_div_mode;
    kctx.n_parts = n_parts;

    dfsph_apply_ctx actx = {pos_mass,     k_buf,          cell_ranges,
                            vel_io,       n,              grid->nx,
                            grid->ny,     grid->nz,       grid->origin_x,
                            grid->origin_y, grid->origin_z, 1.0f / eff_cs,
                            h * h,        1.0f / h,       gs,
                            dt,           kernel,         n_parts,
                            0};

    for (uint32_t it = 0u; it < max_iters; it++) {
        kctx.err = 0;
        kctx.k_out = k_buf;
        if (n_parts <= 1u) {
            dfsph_compute_k_worker(&kctx, 0u);
        } else {
            bm_sme_pool_run(dfsph_compute_k_worker, &kctx, n_parts);
        }
        bm_status st = err_code_to_status(kctx.err);
        if (st != BM_OK) return st;

        float max_e = 0.0f;
        for (uint32_t p = 0u; p < n_parts; p++) {
            if (kctx.part_max[p] > max_e) max_e = kctx.part_max[p];
        }
        final_err = (double)max_e;
        if (!fixed_iters && max_e <= eta) {
            converged = 1;
            break;
        }

        actx.err = 0;
        if (n_parts <= 1u) {
            dfsph_apply_k_worker(&actx, 0u);
        } else {
            bm_sme_pool_run(dfsph_apply_k_worker, &actx, n_parts);
        }
        st = err_code_to_status(actx.err);
        if (st != BM_OK) return st;
        iters_done++;
    }

    if (!converged) {
        kctx.err = 0;
        kctx.k_out = NULL;
        if (n_parts <= 1u) {
            dfsph_compute_k_worker(&kctx, 0u);
        } else {
            bm_sme_pool_run(dfsph_compute_k_worker, &kctx, n_parts);
        }
        bm_status st = err_code_to_status(kctx.err);
        if (st != BM_OK) return st;
        float max_e = 0.0f;
        for (uint32_t p = 0u; p < n_parts; p++) {
            if (kctx.part_max[p] > max_e) max_e = kctx.part_max[p];
        }
        final_err = (double)max_e;
        if (max_e <= eta) converged = 1;
    }

    *iters_out = iters_done;
    *conv_out = converged;
    *err_out = final_err;
    return BM_OK;
}

bm_status bm_cpu_sph_dfsph_step_f32(const float *pos_mass_in,
                                    const float *vel_in, float *pos_mass_out,
                                    float *vel_out, float *rho_out,
                                    uint32_t *orig_id_out,
                                    const bm_sph_dfsph_params *params,
                                    bm_sph_info *info)
{
    bm_status pst = bm_sph_dfsph_params_check(params);
    if (pst != BM_OK) return pst;
    if (pos_mass_in == NULL || vel_in == NULL || pos_mass_out == NULL ||
        vel_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = params->n;
    const size_t vec_b = (size_t)n * 16u;
    const size_t sc_b = (size_t)n * 4u;
    if (ptrs_partial_overlap(pos_mass_out, vec_b, pos_mass_in, vec_b) ||
        ptrs_partial_overlap(vel_out, vec_b, vel_in, vec_b) ||
        ptrs_overlap(pos_mass_out, vec_b, vel_in, vec_b) ||
        ptrs_overlap(vel_out, vec_b, pos_mass_in, vec_b) ||
        ptrs_overlap(pos_mass_out, vec_b, vel_out, vec_b)) {
        return BM_ERR_ARG;
    }
    if (rho_out != NULL) {
        if (ptrs_overlap(rho_out, sc_b, pos_mass_in, vec_b) ||
            ptrs_overlap(rho_out, sc_b, vel_in, vec_b) ||
            ptrs_overlap(rho_out, sc_b, pos_mass_out, vec_b) ||
            ptrs_overlap(rho_out, sc_b, vel_out, vec_b)) {
            return BM_ERR_ARG;
        }
    }
    if (orig_id_out != NULL) {
        if (ptrs_overlap(orig_id_out, sc_b, pos_mass_in, vec_b) ||
            ptrs_overlap(orig_id_out, sc_b, vel_in, vec_b) ||
            ptrs_overlap(orig_id_out, sc_b, pos_mass_out, vec_b) ||
            ptrs_overlap(orig_id_out, sc_b, vel_out, vec_b) ||
            (rho_out != NULL && ptrs_overlap(orig_id_out, sc_b, rho_out, sc_b))) {
            return BM_ERR_ARG;
        }
    }

    float eff_cs = 0.0f;
    bm_status gst = check_grid_with_h(&params->grid, params->h, &eff_cs);
    if (gst != BM_OK) return gst;
    const uint32_t ncells = params->grid.nx * params->grid.ny * params->grid.nz;
    const uint32_t n_parts = resolve_threads(params->threads, n, 2048u);

    const float omega = params->omega == 0.0f ? SPH_DEFAULT_OMEGA : params->omega;
    const float eta_d =
        params->eta_density == 0.0f ? SPH_DEFAULT_ETA : params->eta_density;
    const float eta_v =
        params->eta_div == 0.0f ? SPH_DEFAULT_ETA : params->eta_div;
    const uint32_t max_di = params->max_dens_iters == 0u
                                ? SPH_DEFAULT_DENS_ITERS
                                : params->max_dens_iters;
    const uint32_t max_vi = params->max_div_iters == 0u ? SPH_DEFAULT_DIV_ITERS
                                                        : params->max_div_iters;
    const int fixed_it =
        (params->flags & BM_SPH_FLAG_DFSPH_FIXED_ITERS) != 0u ? 1 : 0;

    const size_t vec_a = align_up_64(vec_b);
    const size_t sc_a = align_up_64(sc_b);
    const size_t cr_a = align_up_64((size_t)ncells * 8u);
    const size_t hist_a =
        align_up_64((size_t)n_parts * 256u * sizeof(uint32_t));
    const size_t grid_sc_a = 4u * sc_a + hist_a;
    const int need_nrm = (params->surface_tension > 0.0f);
    // pos_a, pos_b, vel_a, vel_b, acc, nrm(opt) + rho, inv_d, k_buf, id_a, id_b
    const size_t total_sc =
        (need_nrm ? 6u : 5u) * vec_a + 5u * sc_a + cr_a + grid_sc_a;

    int sc_slot = -1;
    uint8_t *sc = (uint8_t *)sph_scratch_borrow(total_sc, &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    size_t off = 0u;
    float *pos_a = (float *)(sc + off);
    off += vec_a;
    float *pos_b = (float *)(sc + off);
    off += vec_a;
    float *vel_a = (float *)(sc + off);
    off += vec_a;
    float *vel_b = (float *)(sc + off);
    off += vec_a;
    float *acc = (float *)(sc + off);
    off += vec_a;
    float *nrm = NULL;
    if (need_nrm) {
        nrm = (float *)(sc + off);
        off += vec_a;
    }
    float *rho = (float *)(sc + off);
    off += sc_a;
    float *inv_d = (float *)(sc + off);
    off += sc_a;
    float *k_buf = (float *)(sc + off);
    off += sc_a;
    uint32_t *id_a = (uint32_t *)(sc + off);
    off += sc_a;
    uint32_t *id_b = (uint32_t *)(sc + off);
    off += sc_a;
    uint32_t *cell_ranges = (uint32_t *)(sc + off);
    off += cr_a;
    void *grid_sc = (void *)(sc + off);

    bm_sph_grid_desc gdesc = params->grid;
    gdesc.cell_size = eff_cs;

    bm_sph_forces_params fp = {n,
                               gdesc,
                               params->kernel,
                               params->h,
                               params->rest_density,
                               0.0f,
                               params->viscosity,
                               0.0f,
                               params->surface_tension,
                               params->gx,
                               params->gy,
                               params->gz,
                               params->threads,
                               0u};

    int has_plane = 0;
    float pnx = 0.0f, pny = 0.0f, pnz = 0.0f, pd = 0.0f;
    extract_plane_params(&params->bounds, &has_plane, &pnx, &pny, &pnz, &pd);

    const float rh = params->rest_density / params->h;
    const float eps_alpha = 1.0e-6f * rh * rh;
    const float sig3 = kernel_w_sigma(params->h, params->kernel);
    const float gs = kernel_grad_sigma(params->h, params->kernel);

    const float *cur_pos = pos_mass_in;
    const float *cur_vel = vel_in;
    const uint32_t *cur_id = NULL;
    float *dst_pos = pos_a;
    float *dst_vel = vel_a;
    uint32_t *dst_id = id_a;

    uint32_t total_dens_iters = 0u, total_div_iters = 0u;
    int all_dens_conv = 1, all_div_conv = 1;
    double last_dens_err = 0.0, last_div_err = 0.0;

    bm_status st = BM_OK;
    for (uint32_t sub = 0u; sub < params->n_substeps; sub++) {
        // 1. Build spatial grid at current positions
        st = build_grid_internal(cur_pos, cur_vel, cur_id, dst_pos, dst_vel,
                                 dst_id, cell_ranges, n, &gdesc, eff_cs,
                                 params->threads, grid_sc);
        if (st != BM_OK) break;

        // 2. Compute density rho_i and DFSPH stiffness factor inv_D_i
        uint32_t dparts = resolve_threads(params->threads, n, 128u);
        dfsph_da_ctx dactx = {dst_pos,       cell_ranges,    rho,
                              inv_d,         n,              gdesc.nx,
                              gdesc.ny,      gdesc.nz,       gdesc.origin_x,
                              gdesc.origin_y, gdesc.origin_z, 1.0f / eff_cs,
                              params->h,     params->h * params->h,
                              1.0f / params->h, sig3, gs,      eps_alpha,
                              params->kernel, dparts,        0};
        if (dparts <= 1u) {
            dfsph_density_alpha_worker(&dactx, 0u);
        } else {
            bm_sme_pool_run(dfsph_density_alpha_worker, &dactx, dparts);
        }
        st = err_code_to_status(dactx.err);
        if (st != BM_OK) break;

        // 3. Non-pressure forces (viscosity + optional surface tension + gravity)
        if (need_nrm) {
            st = bm_cpu_sph_normals_range(dst_pos, rho, cell_ranges, nrm, &fp,
                                          0u, n);
            if (st != BM_OK) break;
        }
        st = bm_cpu_sph_forces_range(dst_pos, dst_vel, rho, NULL, nrm,
                                     cell_ranges, acc, &fp, 0u, n);
        if (st != BM_OK) break;

        uint32_t vparts = resolve_threads(params->threads, n, 2048u);
        vel_add_ctx vctx = {dst_vel, acc, params->dt, n, vparts};
        if (vparts <= 1u) {
            vel_add_worker(&vctx, 0u);
        } else {
            bm_sme_pool_run(vel_add_worker, &vctx, vparts);
        }

        // 4. Constant-density Jacobi pressure solver
        uint32_t d_it = 0u;
        int d_cv = 0;
        double d_er = 0.0;
        st = run_dfsph_jacobi_cpu(dst_pos, dst_vel, rho, inv_d, cell_ranges,
                                  k_buf, n, &gdesc, eff_cs, params->h,
                                  params->kernel, params->dt,
                                  params->rest_density, omega, eta_d, max_di, 0,
                                  fixed_it, params->threads, &d_it, &d_cv,
                                  &d_er);
        if (st != BM_OK) break;
        total_dens_iters += d_it;
        if (!d_cv) all_dens_conv = 0;
        last_dens_err = d_er;

        // 5. Position advection + boundary collisions
        integrate_ctx ictx = {dst_pos,    dst_vel, NULL, params->bounds,
                              params->dt, has_plane, pnx, pny, pnz, pd,
                              n,          vparts,  0};
        if (vparts <= 1u) {
            integrate_worker(&ictx, 0u);
        } else {
            bm_sme_pool_run(integrate_worker, &ictx, vparts);
        }
        st = err_code_to_status(ictx.err);
        if (st != BM_OK) break;

        // 6. Rebuild grid at updated positions and recompute rho_i, inv_D_i
        cur_pos = dst_pos;
        cur_vel = dst_vel;
        cur_id = dst_id;
        dst_pos = (dst_pos == pos_a) ? pos_b : pos_a;
        dst_vel = (dst_vel == vel_a) ? vel_b : vel_a;
        dst_id = (dst_id == id_a) ? id_b : id_a;

        st = build_grid_internal(cur_pos, cur_vel, cur_id, dst_pos, dst_vel,
                                 dst_id, cell_ranges, n, &gdesc, eff_cs,
                                 params->threads, grid_sc);
        if (st != BM_OK) break;

        dactx.pos_mass = dst_pos;
        dactx.err = 0;
        if (dparts <= 1u) {
            dfsph_density_alpha_worker(&dactx, 0u);
        } else {
            bm_sme_pool_run(dfsph_density_alpha_worker, &dactx, dparts);
        }
        st = err_code_to_status(dactx.err);
        if (st != BM_OK) break;

        // 7. Divergence-free velocity solver
        uint32_t v_it = 0u;
        int v_cv = 0;
        double v_er = 0.0;
        st = run_dfsph_jacobi_cpu(dst_pos, dst_vel, rho, inv_d, cell_ranges,
                                  k_buf, n, &gdesc, eff_cs, params->h,
                                  params->kernel, params->dt,
                                  params->rest_density, omega, eta_v, max_vi, 1,
                                  fixed_it, params->threads, &v_it, &v_cv,
                                  &v_er);
        if (st != BM_OK) break;
        total_div_iters += v_it;
        if (!v_cv) all_div_conv = 0;
        last_div_err = v_er;

        cur_pos = dst_pos;
        cur_vel = dst_vel;
        cur_id = dst_id;
        dst_pos = (dst_pos == pos_a) ? pos_b : pos_a;
        dst_vel = (dst_vel == vel_a) ? vel_b : vel_a;
        dst_id = (dst_id == id_a) ? id_b : id_a;
    }

    if (st == BM_OK) {
        const int keep_sorted = (params->flags & BM_SPH_FLAG_KEEP_SORTED) != 0u;
        uint32_t sparts = resolve_threads(params->threads, n, 2048u);
        scatter_out_ctx sctx = {cur_pos,      cur_vel, rho,     cur_id,
                                pos_mass_out, vel_out, rho_out, orig_id_out,
                                n,            keep_sorted, sparts};
        if (sparts <= 1u) {
            scatter_out_worker(&sctx, 0u);
        } else {
            bm_sme_pool_run(scatter_out_worker, &sctx, sparts);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = n;
            info->dens_iters = total_dens_iters;
            info->div_iters = total_div_iters;
            info->dens_converged = all_dens_conv;
            info->div_converged = all_div_conv;
            info->max_dens_err = last_dens_err;
            info->max_div_err = last_div_err;
        }
    }

    sph_scratch_return(sc, sc_slot);
    return st;
}

// ---------------------------------------------------------------------------
// 6. Fixed-Radius Multi-Channel SPH Neighbor Query / XSPH Smoothing (NEON)
// ---------------------------------------------------------------------------

typedef struct query_ctx {
    const float *pos_mass;
    const float *rho;
    const float *attr_in;
    const uint32_t *cell_ranges;
    float *attr_out;
    uint32_t *ncnt_out;
    uint32_t n;
    uint32_t k;
    uint32_t p_start;
    uint32_t p_end;
    uint32_t nx, ny, nz;
    float ox, oy, oz, inv_cs;
    float h2, inv_h, sigma3, xsph_eps;
    bm_sph_kernel kernel;
    bm_sph_query_mode mode;
    uint32_t n_parts;
    int err;
} query_ctx;

static void query_worker(void *vctx, uint32_t pid)
{
    query_ctx *c = (query_ctx *)vctx;
    const uint32_t total = c->p_end - c->p_start;
    const uint32_t lo =
        c->p_start + (uint32_t)(((uint64_t)total * pid) / c->n_parts);
    const uint32_t hi =
        c->p_start + (uint32_t)(((uint64_t)total * (pid + 1u)) / c->n_parts);

    const float *pm = c->pos_mass;
    const float *rho = c->rho;
    const float *ain = c->attr_in;
    const uint32_t *cr = c->cell_ranges;
    const uint32_t K = c->k;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const float h2 = c->h2, inv_h = c->inv_h, sig3 = c->sigma3;
    const float xeps = c->xsph_eps;
    const bm_sph_query_mode mode = c->mode;

    float acc_buf[BM_SPH_MAX_QUERY_CHANNELS];
    float acc_b1[BM_SPH_MAX_QUERY_CHANNELS];
    float acc_b2[BM_SPH_MAX_QUERY_CHANNELS];
    float acc_b3[BM_SPH_MAX_QUERY_CHANNELS];
    int lerr = 0;

    for (uint32_t i = lo; i < hi; i++) {
        // Fast 4-particle same-cell NEON path: streams each neighbor's attr_in
        // once across 4 particles sharing the exact same 27-cell stencil.
        if (i + 4u <= hi && K >= 4u) {
            float p0x = pm[4u * (i + 0u) + 0u], p0y = pm[4u * (i + 0u) + 1u],
                  p0z = pm[4u * (i + 0u) + 2u], m0 = pm[4u * (i + 0u) + 3u];
            float p1x = pm[4u * (i + 1u) + 0u], p1y = pm[4u * (i + 1u) + 1u],
                  p1z = pm[4u * (i + 1u) + 2u], m1 = pm[4u * (i + 1u) + 3u];
            float p2x = pm[4u * (i + 2u) + 0u], p2y = pm[4u * (i + 2u) + 1u],
                  p2z = pm[4u * (i + 2u) + 2u], m2 = pm[4u * (i + 2u) + 3u];
            float p3x = pm[4u * (i + 3u) + 0u], p3y = pm[4u * (i + 3u) + 1u],
                  p3z = pm[4u * (i + 3u) + 2u], m3 = pm[4u * (i + 3u) + 3u];
            float r0 = rho[i + 0u], r1 = rho[i + 1u], r2v = rho[i + 2u],
                  r3 = rho[i + 3u];
            int ok4 = isfinite(p0x) && isfinite(p0y) && isfinite(p0z) &&
                      isfinite(m0) && isfinite(r0) && (m0 > 0.0f) &&
                      (r0 > 0.0f) && isfinite(p1x) && isfinite(p1y) &&
                      isfinite(p1z) && isfinite(m1) && isfinite(r1) &&
                      (m1 > 0.0f) && (r1 > 0.0f) && isfinite(p2x) &&
                      isfinite(p2y) && isfinite(p2z) && isfinite(m2) &&
                      isfinite(r2v) && (m2 > 0.0f) && (r2v > 0.0f) &&
                      isfinite(p3x) && isfinite(p3y) && isfinite(p3z) &&
                      isfinite(m3) && isfinite(r3) && (m3 > 0.0f) &&
                      (r3 > 0.0f);
            uint32_t cx0 = 0u, cy0 = 0u, cz0 = 0u;
            if (ok4) {
                uint32_t cx1, cy1, cz1, cx2, cy2, cz2, cx3, cy3, cz3;
                particle_cell_coords(p0x, p0y, p0z, c->ox, c->oy, c->oz,
                                     c->inv_cs, nx, ny, nz, &cx0, &cy0, &cz0);
                particle_cell_coords(p1x, p1y, p1z, c->ox, c->oy, c->oz,
                                     c->inv_cs, nx, ny, nz, &cx1, &cy1, &cz1);
                particle_cell_coords(p2x, p2y, p2z, c->ox, c->oy, c->oz,
                                     c->inv_cs, nx, ny, nz, &cx2, &cy2, &cz2);
                particle_cell_coords(p3x, p3y, p3z, c->ox, c->oy, c->oz,
                                     c->inv_cs, nx, ny, nz, &cx3, &cy3, &cz3);
                ok4 = (cx1 == cx0 && cy1 == cy0 && cz1 == cz0 && cx2 == cx0 &&
                       cy2 == cy0 && cz2 == cz0 && cx3 == cx0 && cy3 == cy0 &&
                       cz3 == cz0);
            }
            if (ok4) {
                const float *ai0 = ain + (size_t)(i + 0u) * K;
                const float *ai1 = ain + (size_t)(i + 1u) * K;
                const float *ai2 = ain + (size_t)(i + 2u) * K;
                const float *ai3 = ain + (size_t)(i + 3u) * K;
                for (uint32_t ch = 0u; ch < K; ch++) {
                    if (!isfinite(ai0[ch]) || !isfinite(ai1[ch]) ||
                        !isfinite(ai2[ch]) || !isfinite(ai3[ch])) {
                        ok4 = 0;
                        break;
                    }
                }
                if (ok4) {
                    memset(acc_buf, 0, (size_t)K * sizeof(float));
                    memset(acc_b1, 0, (size_t)K * sizeof(float));
                    memset(acc_b2, 0, (size_t)K * sizeof(float));
                    memset(acc_b3, 0, (size_t)K * sizeof(float));
                    float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                    uint32_t nc0 = 0u, nc1 = 0u, nc2 = 0u, nc3 = 0u;
                    uint32_t x0 = cx0 > 0u ? cx0 - 1u : 0u;
                    uint32_t x1 = cx0 + 1u < nx ? cx0 + 1u : nx - 1u;
                    uint32_t y0 = cy0 > 0u ? cy0 - 1u : 0u;
                    uint32_t y1 = cy0 + 1u < ny ? cy0 + 1u : ny - 1u;
                    uint32_t z0 = cz0 > 0u ? cz0 - 1u : 0u;
                    uint32_t z1 = cz0 + 1u < nz ? cz0 + 1u : nz - 1u;

                    for (uint32_t gz = z0; gz <= z1; gz++) {
                        uint32_t zbase = gz * ny;
                        for (uint32_t gy = y0; gy <= y1; gy++) {
                            uint32_t ybase = (zbase + gy) * nx;
                            for (uint32_t gx = x0; gx <= x1; gx++) {
                                uint32_t cid = ybase + gx;
                                uint32_t s = cr[2u * cid + 0u];
                                uint32_t e = cr[2u * cid + 1u];
                                if (s > e || e > c->n) {
                                    if (lerr == 0) lerr = 2;
                                    continue;
                                }
                                for (uint32_t j = s; j < e; j++) {
                                    float jx = pm[4u * j + 0u];
                                    float jy = pm[4u * j + 1u];
                                    float jz = pm[4u * j + 2u];
                                    float d0x = p0x - jx, d0y = p0y - jy,
                                          d0z = p0z - jz;
                                    float d1x = p1x - jx, d1y = p1y - jy,
                                          d1z = p1z - jz;
                                    float d2x = p2x - jx, d2y = p2y - jy,
                                          d2z = p2z - jz;
                                    float d3x = p3x - jx, d3y = p3y - jy,
                                          d3z = p3z - jz;
                                    float q0 = d0x * d0x + d0y * d0y + d0z * d0z;
                                    float q1 = d1x * d1x + d1y * d1y + d1z * d1z;
                                    float q2 = d2x * d2x + d2y * d2y + d2z * d2z;
                                    float q3 = d3x * d3x + d3y * d3y + d3z * d3z;
                                    int h0 = (q0 < h2), h1 = (q1 < h2),
                                        h2h = (q2 < h2), h3 = (q3 < h2);
                                    if (!(h0 | h1 | h2h | h3)) continue;
                                    nc0 += (uint32_t)h0;
                                    nc1 += (uint32_t)h1;
                                    nc2 += (uint32_t)h2h;
                                    nc3 += (uint32_t)h3;
                                    float rj = rho[j], mj = pm[4u * j + 3u];
                                    if (!(rj > 0.0f) || !(mj > 0.0f)) continue;
                                    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f,
                                          f3 = 0.0f;
                                    float vol = (mode == BM_SPH_QUERY_XSPH)
                                                    ? (xeps * 2.0f * mj)
                                                    : (mj / rj);
                                    if (h0 && (mode != BM_SPH_QUERY_XSPH ||
                                               j != i + 0u)) {
                                        float w = eval_w_unscaled(
                                                      sqrtf(q0) * inv_h,
                                                      c->kernel) *
                                                  sig3;
                                        f0 = (mode == BM_SPH_QUERY_XSPH)
                                                 ? ((vol / (r0 + rj)) * w)
                                                 : (vol * w);
                                    }
                                    if (h1 && (mode != BM_SPH_QUERY_XSPH ||
                                               j != i + 1u)) {
                                        float w = eval_w_unscaled(
                                                      sqrtf(q1) * inv_h,
                                                      c->kernel) *
                                                  sig3;
                                        f1 = (mode == BM_SPH_QUERY_XSPH)
                                                 ? ((vol / (r1 + rj)) * w)
                                                 : (vol * w);
                                    }
                                    if (h2h && (mode != BM_SPH_QUERY_XSPH ||
                                                j != i + 2u)) {
                                        float w = eval_w_unscaled(
                                                      sqrtf(q2) * inv_h,
                                                      c->kernel) *
                                                  sig3;
                                        f2 = (mode == BM_SPH_QUERY_XSPH)
                                                 ? ((vol / (r2v + rj)) * w)
                                                 : (vol * w);
                                    }
                                    if (h3 && (mode != BM_SPH_QUERY_XSPH ||
                                               j != i + 3u)) {
                                        float w = eval_w_unscaled(
                                                      sqrtf(q3) * inv_h,
                                                      c->kernel) *
                                                  sig3;
                                        f3 = (mode == BM_SPH_QUERY_XSPH)
                                                 ? ((vol / (r3 + rj)) * w)
                                                 : (vol * w);
                                    }
                                    ws0 += f0; ws1 += f1; ws2 += f2; ws3 += f3;
                                    const float *aj = ain + (size_t)j * K;
                                    float32x4_t vf0 = vdupq_n_f32(f0);
                                    float32x4_t vf1 = vdupq_n_f32(f1);
                                    float32x4_t vf2 = vdupq_n_f32(f2);
                                    float32x4_t vf3 = vdupq_n_f32(f3);
                                    uint32_t ch = 0u;
                                    if (mode == BM_SPH_QUERY_XSPH) {
                                        for (; ch + 4u <= K; ch += 4u) {
                                            float32x4_t vj = vld1q_f32(aj + ch);
                                            vst1q_f32(acc_buf + ch,
                                                      vfmaq_f32(vld1q_f32(acc_buf + ch), vf0,
                                                                vsubq_f32(vj, vld1q_f32(ai0 + ch))));
                                            vst1q_f32(acc_b1 + ch,
                                                      vfmaq_f32(vld1q_f32(acc_b1 + ch), vf1,
                                                                vsubq_f32(vj, vld1q_f32(ai1 + ch))));
                                            vst1q_f32(acc_b2 + ch,
                                                      vfmaq_f32(vld1q_f32(acc_b2 + ch), vf2,
                                                                vsubq_f32(vj, vld1q_f32(ai2 + ch))));
                                            vst1q_f32(acc_b3 + ch,
                                                      vfmaq_f32(vld1q_f32(acc_b3 + ch), vf3,
                                                                vsubq_f32(vj, vld1q_f32(ai3 + ch))));
                                        }
                                        for (; ch < K; ch++) {
                                            float xj = aj[ch];
                                            acc_buf[ch] += f0 * (xj - ai0[ch]);
                                            acc_b1[ch] += f1 * (xj - ai1[ch]);
                                            acc_b2[ch] += f2 * (xj - ai2[ch]);
                                            acc_b3[ch] += f3 * (xj - ai3[ch]);
                                        }
                                    } else {
                                        for (; ch + 8u <= K; ch += 8u) {
                                            float32x4_t vja = vld1q_f32(aj + ch);
                                            float32x4_t vjb = vld1q_f32(aj + ch + 4u);
                                            vst1q_f32(acc_buf + ch,
                                                      vfmaq_f32(vld1q_f32(acc_buf + ch), vf0, vja));
                                            vst1q_f32(acc_buf + ch + 4u,
                                                      vfmaq_f32(vld1q_f32(acc_buf + ch + 4u), vf0, vjb));
                                            vst1q_f32(acc_b1 + ch,
                                                      vfmaq_f32(vld1q_f32(acc_b1 + ch), vf1, vja));
                                            vst1q_f32(acc_b1 + ch + 4u,
                                                      vfmaq_f32(vld1q_f32(acc_b1 + ch + 4u), vf1, vjb));
                                            vst1q_f32(acc_b2 + ch,
                                                      vfmaq_f32(vld1q_f32(acc_b2 + ch), vf2, vja));
                                            vst1q_f32(acc_b2 + ch + 4u,
                                                      vfmaq_f32(vld1q_f32(acc_b2 + ch + 4u), vf2, vjb));
                                            vst1q_f32(acc_b3 + ch,
                                                      vfmaq_f32(vld1q_f32(acc_b3 + ch), vf3, vja));
                                            vst1q_f32(acc_b3 + ch + 4u,
                                                      vfmaq_f32(vld1q_f32(acc_b3 + ch + 4u), vf3, vjb));
                                        }
                                        for (; ch + 4u <= K; ch += 4u) {
                                            float32x4_t vja = vld1q_f32(aj + ch);
                                            vst1q_f32(acc_buf + ch,
                                                      vfmaq_f32(vld1q_f32(acc_buf + ch), vf0, vja));
                                            vst1q_f32(acc_b1 + ch,
                                                      vfmaq_f32(vld1q_f32(acc_b1 + ch), vf1, vja));
                                            vst1q_f32(acc_b2 + ch,
                                                      vfmaq_f32(vld1q_f32(acc_b2 + ch), vf2, vja));
                                            vst1q_f32(acc_b3 + ch,
                                                      vfmaq_f32(vld1q_f32(acc_b3 + ch), vf3, vja));
                                        }
                                        for (; ch < K; ch++) {
                                            float xj = aj[ch];
                                            acc_buf[ch] += f0 * xj;
                                            acc_b1[ch] += f1 * xj;
                                            acc_b2[ch] += f2 * xj;
                                            acc_b3[ch] += f3 * xj;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    float *ao_arr[4] = {c->attr_out + (size_t)(i + 0u) * K,
                                        c->attr_out + (size_t)(i + 1u) * K,
                                        c->attr_out + (size_t)(i + 2u) * K,
                                        c->attr_out + (size_t)(i + 3u) * K};
                    const float *ai_arr[4] = {ai0, ai1, ai2, ai3};
                    float *ab_arr[4] = {acc_buf, acc_b1, acc_b2, acc_b3};
                    float ws_arr[4] = {ws0, ws1, ws2, ws3};
                    uint32_t nc_arr[4] = {nc0, nc1, nc2, nc3};
                    for (uint32_t m = 0u; m < 4u; m++) {
                        float *aom = ao_arr[m];
                        const float *aim = ai_arr[m];
                        const float *abm = ab_arr[m];
                        if (mode == BM_SPH_QUERY_XSPH) {
                            for (uint32_t ch = 0u; ch < K; ch++) {
                                float v = aim[ch] + abm[ch];
                                if (!isfinite(v)) lerr = 1;
                                aom[ch] = v;
                            }
                        } else if (mode == BM_SPH_QUERY_SHEPARD) {
                            float iw = ws_arr[m] > 0.0f ? (1.0f / ws_arr[m]) : 0.0f;
                            for (uint32_t ch = 0u; ch < K; ch++) {
                                float v = abm[ch] * iw;
                                if (!isfinite(v)) lerr = 1;
                                aom[ch] = v;
                            }
                        } else {
                            for (uint32_t ch = 0u; ch < K; ch++) {
                                float v = abm[ch];
                                if (!isfinite(v)) lerr = 1;
                                aom[ch] = v;
                            }
                        }
                        if (c->ncnt_out != NULL) c->ncnt_out[i + m] = nc_arr[m];
                    }
                    i += 3u;
                    continue;
                }
            }
        }
        float px = pm[4u * i + 0u];
        float py = pm[4u * i + 1u];
        float pz = pm[4u * i + 2u];
        float mi = pm[4u * i + 3u];
        float ri = rho[i];
        const float *ai = ain + (size_t)i * K;
        float *ao = c->attr_out + (size_t)i * K;

        int bad_nf = !isfinite(px) || !isfinite(py) || !isfinite(pz) ||
                     !isfinite(mi) || !isfinite(ri);
        if (!bad_nf) {
            for (uint32_t ch = 0u; ch < K; ch++) {
                if (!isfinite(ai[ch])) {
                    bad_nf = 1;
                    break;
                }
            }
        }
        if (bad_nf) {
            lerr = 1;
            for (uint32_t ch = 0u; ch < K; ch++) ao[ch] = NAN;
            if (c->ncnt_out != NULL) c->ncnt_out[i] = 0u;
            continue;
        }
        if (!(mi > 0.0f) || !(ri > 0.0f)) {
            if (lerr == 0) lerr = 2;
            for (uint32_t ch = 0u; ch < K; ch++) ao[ch] = 0.0f;
            if (c->ncnt_out != NULL) c->ncnt_out[i] = 0u;
            continue;
        }

        memset(acc_buf, 0, (size_t)K * sizeof(float));
        float w_sum = 0.0f;
        uint32_t ncnt = 0u;

        uint32_t cx, cy, cz;
        particle_cell_coords(px, py, pz, c->ox, c->oy, c->oz, c->inv_cs, nx, ny,
                             nz, &cx, &cy, &cz);
        uint32_t x0 = cx > 0u ? cx - 1u : 0u;
        uint32_t x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
        uint32_t y0 = cy > 0u ? cy - 1u : 0u;
        uint32_t y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
        uint32_t z0 = cz > 0u ? cz - 1u : 0u;
        uint32_t z1 = cz + 1u < nz ? cz + 1u : nz - 1u;

        for (uint32_t gz = z0; gz <= z1; gz++) {
            uint32_t zbase = gz * ny;
            for (uint32_t gy = y0; gy <= y1; gy++) {
                uint32_t ybase = (zbase + gy) * nx;
                for (uint32_t gx = x0; gx <= x1; gx++) {
                    uint32_t cid = ybase + gx;
                    uint32_t s = cr[2u * cid + 0u];
                    uint32_t e = cr[2u * cid + 1u];
                    if (s > e || e > c->n) {
                        if (lerr == 0) lerr = 2;
                        continue;
                    }
                    for (uint32_t j = s; j < e; j++) {
                        float dx = px - pm[4u * j + 0u];
                        float dy = py - pm[4u * j + 1u];
                        float dz = pz - pm[4u * j + 2u];
                        float r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 >= h2) continue;
                        ncnt++;
                        if (mode == BM_SPH_QUERY_XSPH && j == i) continue;
                        float rj = rho[j];
                        float mj = pm[4u * j + 3u];
                        if (!(rj > 0.0f) || !(mj > 0.0f)) continue;
                        float q = sqrtf(r2) * inv_h;
                        float w = eval_w_unscaled(q, c->kernel) * sig3;
                        const float *aj = ain + (size_t)j * K;

                        if (mode == BM_SPH_QUERY_XSPH) {
                            float fac = xeps * ((2.0f * mj) / (ri + rj)) * w;
                            float32x4_t vf = vdupq_n_f32(fac);
                            uint32_t ch = 0u;
                            for (; ch + 16u <= K; ch += 16u) {
                                float32x4_t d0 = vsubq_f32(vld1q_f32(aj + ch),
                                                           vld1q_f32(ai + ch));
                                float32x4_t d1 = vsubq_f32(
                                    vld1q_f32(aj + ch + 4u),
                                    vld1q_f32(ai + ch + 4u));
                                float32x4_t d2 = vsubq_f32(
                                    vld1q_f32(aj + ch + 8u),
                                    vld1q_f32(ai + ch + 8u));
                                float32x4_t d3 = vsubq_f32(
                                    vld1q_f32(aj + ch + 12u),
                                    vld1q_f32(ai + ch + 12u));
                                vst1q_f32(acc_buf + ch,
                                          vfmaq_f32(vld1q_f32(acc_buf + ch), vf,
                                                    d0));
                                vst1q_f32(
                                    acc_buf + ch + 4u,
                                    vfmaq_f32(vld1q_f32(acc_buf + ch + 4u), vf,
                                              d1));
                                vst1q_f32(
                                    acc_buf + ch + 8u,
                                    vfmaq_f32(vld1q_f32(acc_buf + ch + 8u), vf,
                                              d2));
                                vst1q_f32(
                                    acc_buf + ch + 12u,
                                    vfmaq_f32(vld1q_f32(acc_buf + ch + 12u), vf,
                                              d3));
                            }
                            for (; ch + 4u <= K; ch += 4u) {
                                float32x4_t d0 = vsubq_f32(vld1q_f32(aj + ch),
                                                           vld1q_f32(ai + ch));
                                vst1q_f32(acc_buf + ch,
                                          vfmaq_f32(vld1q_f32(acc_buf + ch), vf,
                                                    d0));
                            }
                            for (; ch < K; ch++) {
                                acc_buf[ch] += fac * (aj[ch] - ai[ch]);
                            }
                        } else {
                            float fac = (mj / rj) * w;
                            w_sum += fac;
                            float32x4_t vf = vdupq_n_f32(fac);
                            uint32_t ch = 0u;
                            for (; ch + 16u <= K; ch += 16u) {
                                vst1q_f32(acc_buf + ch,
                                          vfmaq_f32(vld1q_f32(acc_buf + ch), vf,
                                                    vld1q_f32(aj + ch)));
                                vst1q_f32(
                                    acc_buf + ch + 4u,
                                    vfmaq_f32(vld1q_f32(acc_buf + ch + 4u), vf,
                                              vld1q_f32(aj + ch + 4u)));
                                vst1q_f32(
                                    acc_buf + ch + 8u,
                                    vfmaq_f32(vld1q_f32(acc_buf + ch + 8u), vf,
                                              vld1q_f32(aj + ch + 8u)));
                                vst1q_f32(
                                    acc_buf + ch + 12u,
                                    vfmaq_f32(vld1q_f32(acc_buf + ch + 12u), vf,
                                              vld1q_f32(aj + ch + 12u)));
                            }
                            for (; ch + 4u <= K; ch += 4u) {
                                vst1q_f32(acc_buf + ch,
                                          vfmaq_f32(vld1q_f32(acc_buf + ch), vf,
                                                    vld1q_f32(aj + ch)));
                            }
                            for (; ch < K; ch++) {
                                acc_buf[ch] += fac * aj[ch];
                            }
                        }
                    }
                }
            }
        }

        if (mode == BM_SPH_QUERY_XSPH) {
            for (uint32_t ch = 0u; ch < K; ch++) {
                float v = ai[ch] + acc_buf[ch];
                if (!isfinite(v)) lerr = 1;
                ao[ch] = v;
            }
        } else if (mode == BM_SPH_QUERY_SHEPARD) {
            float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
            for (uint32_t ch = 0u; ch < K; ch++) {
                float v = acc_buf[ch] * inv_w;
                if (!isfinite(v)) lerr = 1;
                ao[ch] = v;
            }
        } else {
            for (uint32_t ch = 0u; ch < K; ch++) {
                float v = acc_buf[ch];
                if (!isfinite(v)) lerr = 1;
                ao[ch] = v;
            }
        }
        if (c->ncnt_out != NULL) c->ncnt_out[i] = ncnt;
    }
    if (lerr != 0) atomic_record_err(&c->err, lerr);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_sph_neighbor_query_range(
    const float *pos_mass, const float *rho, const float *attr_in,
    const uint32_t *cell_ranges, float *attr_out, uint32_t *neighbor_count_out,
    const bm_sph_query_params *params, uint32_t p_start, uint32_t p_end)
{
    if (p_start >= p_end) return BM_OK;
    float eff_cs = 0.0f;
    bm_status gst = check_grid_with_h(&params->grid, params->h, &eff_cs);
    if (gst != BM_OK) return gst;
    const uint32_t count = p_end - p_start;
    const uint32_t n_parts = resolve_threads(params->threads, count, 64u);
    query_ctx ctx = {pos_mass,
                     rho,
                     attr_in,
                     cell_ranges,
                     attr_out,
                     neighbor_count_out,
                     params->n,
                     params->n_channels,
                     p_start,
                     p_end,
                     params->grid.nx,
                     params->grid.ny,
                     params->grid.nz,
                     params->grid.origin_x,
                     params->grid.origin_y,
                     params->grid.origin_z,
                     1.0f / eff_cs,
                     params->h * params->h,
                     1.0f / params->h,
                     kernel_w_sigma(params->h, params->kernel),
                     params->xsph_eps,
                     params->kernel,
                     params->mode,
                     n_parts,
                     0};
    if (n_parts <= 1u) {
        query_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(query_worker, &ctx, n_parts);
    }
    return err_code_to_status(ctx.err);
}

bm_status bm_cpu_sph_neighbor_query_f32(
    const float *pos_mass, const float *rho, const float *attr_in,
    const uint32_t *cell_ranges, float *attr_out, uint32_t *neighbor_count_out,
    const bm_sph_query_params *params, bm_sph_info *info)
{
    bm_status pst = bm_sph_query_params_check(params);
    if (pst != BM_OK) return pst;
    if (pos_mass == NULL || rho == NULL || attr_in == NULL ||
        cell_ranges == NULL || attr_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = params->n;
    const size_t pos_b = n * 16u;
    const size_t sc_b = n * 4u;
    const size_t attr_b = n * (size_t)params->n_channels * 4u;
    const uint32_t ncells = params->grid.nx * params->grid.ny * params->grid.nz;
    const size_t cr_b = (size_t)ncells * 8u;

    if (ptrs_overlap(attr_out, attr_b, pos_mass, pos_b) ||
        ptrs_overlap(attr_out, attr_b, rho, sc_b) ||
        ptrs_overlap(attr_out, attr_b, attr_in, attr_b) ||
        ptrs_overlap(attr_out, attr_b, cell_ranges, cr_b)) {
        return BM_ERR_ARG;
    }
    if (neighbor_count_out != NULL) {
        if (ptrs_overlap(neighbor_count_out, sc_b, attr_out, attr_b) ||
            ptrs_overlap(neighbor_count_out, sc_b, pos_mass, pos_b) ||
            ptrs_overlap(neighbor_count_out, sc_b, rho, sc_b) ||
            ptrs_overlap(neighbor_count_out, sc_b, attr_in, attr_b) ||
            ptrs_overlap(neighbor_count_out, sc_b, cell_ranges, cr_b)) {
            return BM_ERR_ARG;
        }
    }
    bm_status cst =
        validate_cell_ranges_cpu(cell_ranges, ncells, params->n, params->threads);
    if (cst != BM_OK) return cst;
    bm_status st = bm_cpu_sph_neighbor_query_range(
        pos_mass, rho, attr_in, cell_ranges, attr_out, neighbor_count_out,
        params, 0u, params->n);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n;
    }
    return st;
}
