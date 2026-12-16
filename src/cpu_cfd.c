// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/cfd.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON 3D CFD engine:
//   - D3Q19 Lattice-Boltzmann BGK fused pull-collide-stream (L1D-alias-free
//     X-strip NEON, half-way bounce-back, periodic wrap, constant body force)
//   - 3D Semi-Lagrangian and bounded MacCormack advection (C = 1 or C = 3 SoA)
//   - 3D Geometric Multigrid V-Cycle Poisson solver (NEON RBGS, cell-centered
//     full-weighting restriction, trilinear prolongation)
//   - 3D Chorin Navier-Stokes projection (divergence, gradient projection,
//     optional implicit viscous diffusion)

#define CFD_MAX_BYTES ((size_t)4u << 30)
#define CFD_CPU_SCRATCH_SLOTS 4u
#define CFD_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define CFD_LBM_STRIP_X 128u

static const int kCx[19] = {0, 1, -1, 0,  0, 0,  0, 1, -1, 1,
                            -1, 1, -1, 1, -1, 0,  0, 0,  0};
static const int kCy[19] = {0, 0,  0, 1, -1, 0,  0, 1, -1, -1,
                            1, 0,  0, 0,  0, 1, -1, 1, -1};
static const int kCz[19] = {0, 0,  0, 0,  0, 1, -1, 0,  0, 0,
                            0, 1, -1, -1, 1, 1, -1, -1, 1};
static const uint32_t kOpp[19] = {0u,  2u,  1u,  4u,  3u,  6u,  5u,
                                  8u,  7u,  10u, 9u,  12u, 11u, 14u,
                                  13u, 16u, 15u, 18u, 17u};
static const float kW[19] = {
    1.0f / 3.0f,  1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
    1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f};

static pthread_once_t g_cfd_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_cfd_pcores = 1u;

static void detect_cfd_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_CFD_MAX_THREADS) {
        cores = BM_CFD_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_cfd_pcores = cores;
}

static uint32_t cfd_pcores(void)
{
    pthread_once(&g_cfd_pcores_once, detect_cfd_pcores);
    return g_cfd_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? cfd_pcores() : requested;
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

typedef struct cfd_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} cfd_scratch_slot;

static pthread_mutex_t g_cfd_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static cfd_scratch_slot g_cfd_scratch[CFD_CPU_SCRATCH_SLOTS];
static size_t g_cfd_scratch_total_cap = 0u;

static void *cfd_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= CFD_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_cfd_scratch_lock);
        for (uint32_t i = 0u; i < CFD_CPU_SCRATCH_SLOTS; i++) {
            if (!g_cfd_scratch[i].in_use && g_cfd_scratch[i].cap >= bytes) {
                g_cfd_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_cfd_scratch[i].ptr;
                pthread_mutex_unlock(&g_cfd_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < CFD_CPU_SCRATCH_SLOTS; i++) {
            if (!g_cfd_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_cfd_scratch[i].cap;
                if (g_cfd_scratch_total_cap - cur_cap + new_cap <=
                    CFD_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_cfd_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_cfd_scratch_lock);
                        return NULL;
                    }
                    g_cfd_scratch_total_cap =
                        g_cfd_scratch_total_cap - cur_cap + new_cap;
                    g_cfd_scratch[i].ptr = np;
                    g_cfd_scratch[i].cap = new_cap;
                    g_cfd_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_cfd_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_cfd_scratch_lock);
    }
    return malloc(bytes);
}

static void cfd_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_cfd_scratch_lock);
        g_cfd_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_cfd_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_cfd_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_cfd_scratch_lock);
    for (uint32_t i = 0u; i < CFD_CPU_SCRATCH_SLOTS; i++) {
        free(g_cfd_scratch[i].ptr);
        g_cfd_scratch[i].ptr = NULL;
        g_cfd_scratch[i].cap = 0u;
        g_cfd_scratch[i].in_use = 0;
    }
    g_cfd_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_cfd_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, & Descriptor Validation
// ---------------------------------------------------------------------------

static inline int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int valid_bc(bm_cfd_bc bc)
{
    return bc == BM_CFD_BC_DIRICHLET || bc == BM_CFD_BC_NEUMANN ||
           bc == BM_CFD_BC_PERIODIC;
}

static inline int valid_advect_method(bm_cfd_advect_method m)
{
    return m == BM_CFD_ADVECT_SEMI_LAGRANGIAN || m == BM_CFD_ADVECT_MACCORMACK;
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

static inline int ranges_partial_overlap(const void *a, size_t a_bytes,
                                         const void *b, size_t b_bytes)
{
    if (a == b) {
        return 0;
    }
    return ranges_overlap(a, a_bytes, b, b_bytes);
}

static inline uint32_t wrap_dec(uint32_t i, uint32_t n)
{
    return i == 0u ? (n - 1u) : (i - 1u);
}

static inline uint32_t wrap_inc(uint32_t i, uint32_t n)
{
    return (i + 1u == n) ? 0u : (i + 1u);
}

bm_status bm_cfd_params_check(const bm_cfd_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_CFD_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_cfd_lbm_desc_check(const bm_cfd_lbm_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->nx == 0u || desc->ny == 0u || desc->nz == 0u ||
        desc->n_steps == 0u) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->omega) || desc->omega <= 0.0f || desc->omega >= 2.0f ||
        !isfinite(desc->fx) || !isfinite(desc->fy) || !isfinite(desc->fz)) {
        return BM_ERR_ARG;
    }
    size_t xy = 0u, n = 0u, qn = 0u, bytes = 0u;
    if (mul_size_ovf(desc->nx, desc->ny, &xy) ||
        mul_size_ovf(xy, desc->nz, &n) ||
        mul_size_ovf(n, BM_CFD_LBM_Q, &qn) ||
        mul_size_ovf(qn, sizeof(float), &bytes) || bytes > CFD_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cfd_advect_desc_check(const bm_cfd_advect_desc *desc)
{
    if (desc == NULL || !valid_advect_method(desc->method) ||
        !valid_bc(desc->bc)) {
        return BM_ERR_ARG;
    }
    if (desc->channels != 1u && desc->channels != 3u) {
        return BM_ERR_ARG;
    }
    if (desc->nx == 0u || desc->ny == 0u || desc->nz == 0u ||
        !isfinite(desc->dt) || !isfinite(desc->h) || desc->h <= 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t xy = 0u, n = 0u, cn = 0u, bytes = 0u;
    if (mul_size_ovf(desc->nx, desc->ny, &xy) ||
        mul_size_ovf(xy, desc->nz, &n) || mul_size_ovf(n, 3u, &cn) ||
        mul_size_ovf(cn, sizeof(float), &bytes) || bytes > CFD_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cfd_poisson_desc_check(const bm_cfd_poisson_desc *desc)
{
    if (desc == NULL || !valid_bc(desc->bc)) {
        return BM_ERR_ARG;
    }
    if (desc->nx < 2u || desc->ny < 2u || desc->nz < 2u ||
        desc->n_vcycles == 0u || desc->nu_pre > 32u || desc->nu_post > 32u ||
        desc->coarse_iters == 0u || desc->coarse_iters > 256u ||
        !isfinite(desc->h) || desc->h <= 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t xy = 0u, n = 0u, bytes = 0u;
    if (mul_size_ovf(desc->nx, desc->ny, &xy) ||
        mul_size_ovf(xy, desc->nz, &n) ||
        mul_size_ovf(n, sizeof(float), &bytes) || bytes > CFD_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cfd_proj_desc_check(const bm_cfd_proj_desc *desc)
{
    if (desc == NULL || !valid_bc(desc->bc)) {
        return BM_ERR_ARG;
    }
    if (desc->nx == 0u || desc->ny == 0u || desc->nz == 0u ||
        !isfinite(desc->h) || desc->h <= 0.0f || !isfinite(desc->scale)) {
        return BM_ERR_RANGE;
    }
    size_t xy = 0u, n = 0u, cn = 0u, bytes = 0u;
    if (mul_size_ovf(desc->nx, desc->ny, &xy) ||
        mul_size_ovf(xy, desc->nz, &n) || mul_size_ovf(n, 3u, &cn) ||
        mul_size_ovf(cn, sizeof(float), &bytes) || bytes > CFD_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cfd_ns_desc_check(const bm_cfd_ns_desc *desc)
{
    if (desc == NULL || !valid_advect_method(desc->advect_method) ||
        !valid_bc(desc->bc)) {
        return BM_ERR_ARG;
    }
    if (desc->nx < 2u || desc->ny < 2u || desc->nz < 2u ||
        desc->n_vcycles == 0u || desc->nu_pre > 32u || desc->nu_post > 32u ||
        desc->coarse_iters == 0u || desc->coarse_iters > 256u ||
        desc->diffuse_iters > 64u || !isfinite(desc->dt) || desc->dt <= 0.0f ||
        !isfinite(desc->h) || desc->h <= 0.0f || !isfinite(desc->nu) ||
        desc->nu < 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t xy = 0u, n = 0u, cn = 0u, bytes = 0u;
    if (mul_size_ovf(desc->nx, desc->ny, &xy) ||
        mul_size_ovf(xy, desc->nz, &n) || mul_size_ovf(n, 3u, &cn) ||
        mul_size_ovf(cn, sizeof(float), &bytes) || bytes > CFD_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

size_t bm_cfd_lbm_pop_bytes(const bm_cfd_lbm_desc *desc)
{
    if (bm_cfd_lbm_desc_check(desc) != BM_OK) {
        return 0u;
    }
    return (size_t)BM_CFD_LBM_Q * desc->nx * desc->ny * desc->nz *
           sizeof(float);
}

size_t bm_cfd_field_bytes(uint32_t nx, uint32_t ny, uint32_t nz,
                          uint32_t channels)
{
    if (nx == 0u || ny == 0u || nz == 0u || channels == 0u) {
        return 0u;
    }
    size_t xy = 0u, n = 0u, cn = 0u, bytes = 0u;
    if (mul_size_ovf(nx, ny, &xy) || mul_size_ovf(xy, nz, &n) ||
        mul_size_ovf(n, channels, &cn) ||
        mul_size_ovf(cn, sizeof(float), &bytes) || bytes > CFD_MAX_BYTES) {
        return 0u;
    }
    return bytes;
}

uint32_t bm_cfd_mg_level_count(uint32_t nx, uint32_t ny, uint32_t nz)
{
    if (nx < 2u || ny < 2u || nz < 2u) {
        return 0u;
    }
    uint32_t levels = 1u;
    while (levels < BM_CFD_MG_MAX_LEVELS && (nx & 1u) == 0u &&
           (ny & 1u) == 0u && (nz & 1u) == 0u && nx >= 8u && ny >= 8u &&
           nz >= 8u) {
        nx >>= 1;
        ny >>= 1;
        nz >>= 1;
        levels++;
    }
    return levels;
}

int bm_cfd_lbm_result_is_b(uint32_t n_steps)
{
    return (n_steps & 1u) != 0u ? 1 : 0;
}

// ===========================================================================
// 1. 3D D3Q19 Lattice-Boltzmann BGK (10-Core NEON)
// ===========================================================================

typedef struct lbm_init_ctx {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end;
    uint32_t parts;
    const float *rho;
    const float *u;
    const uint8_t *solid;
    float *f_out;
} lbm_init_ctx;

static void lbm_init_worker(void *vctx, uint32_t part)
{
    const lbm_init_ctx *c = (const lbm_init_ctx *)vctx;
    const uint32_t nz_span = c->z_end - c->z_start;
    const uint32_t z0 = c->z_start + (uint32_t)(((uint64_t)nz_span * part) /
                                                c->parts);
    const uint32_t z1 = c->z_start + (uint32_t)(((uint64_t)nz_span *
                                                 (part + 1u)) /
                                                c->parts);
    const uint32_t nx = c->nx, ny = c->ny;
    const size_t plane = (size_t)nx * ny;
    const size_t n_cells = plane * c->nz;
    const float *ux_all = c->u;
    const float *uy_all = c->u + n_cells;
    const float *uz_all = c->u + 2u * n_cells;
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_m15 = vdupq_n_f32(-1.5f);
    const float32x4_t v_3 = vdupq_n_f32(3.0f);
    const float32x4_t v_45 = vdupq_n_f32(4.5f);
    const float32x4_t v_w0 = vdupq_n_f32(1.0f / 3.0f);

    float rho_s[CFD_LBM_STRIP_X];
    float ux_s[CFD_LBM_STRIP_X];
    float uy_s[CFD_LBM_STRIP_X];
    float uz_s[CFD_LBM_STRIP_X];
    float u2_s[CFD_LBM_STRIP_X];

    for (uint32_t z = z0; z < z1; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t row_base = (size_t)z * plane + (size_t)y * nx;
            for (uint32_t x0 = 0u; x0 < nx; x0 += CFD_LBM_STRIP_X) {
                const uint32_t len = (nx - x0 < CFD_LBM_STRIP_X)
                                         ? (nx - x0)
                                         : CFD_LBM_STRIP_X;
                const size_t base = row_base + x0;
                uint32_t k = 0u;
                for (; k + 4u <= len; k += 4u) {
                    float32x4_t vr = vld1q_f32(c->rho + base + k);
                    float32x4_t vx = vld1q_f32(ux_all + base + k);
                    float32x4_t vy = vld1q_f32(uy_all + base + k);
                    float32x4_t vz = vld1q_f32(uz_all + base + k);
                    if (c->solid != NULL) {
                        uint32_t m0 = c->solid[base + k + 0u] ? 0u : 0xFFFFFFFFu;
                        uint32_t m1 = c->solid[base + k + 1u] ? 0u : 0xFFFFFFFFu;
                        uint32_t m2 = c->solid[base + k + 2u] ? 0u : 0xFFFFFFFFu;
                        uint32_t m3 = c->solid[base + k + 3u] ? 0u : 0xFFFFFFFFu;
                        uint32_t ma[4] = {m0, m1, m2, m3};
                        uint32x4_t vm = vld1q_u32(ma);
                        vr = vreinterpretq_f32_u32(
                            vandq_u32(vreinterpretq_u32_f32(vr), vm));
                        vx = vreinterpretq_f32_u32(
                            vandq_u32(vreinterpretq_u32_f32(vx), vm));
                        vy = vreinterpretq_f32_u32(
                            vandq_u32(vreinterpretq_u32_f32(vy), vm));
                        vz = vreinterpretq_f32_u32(
                            vandq_u32(vreinterpretq_u32_f32(vz), vm));
                    }
                    float32x4_t vsq = vfmaq_f32(
                        vfmaq_f32(vmulq_f32(vx, vx), vy, vy), vz, vz);
                    float32x4_t vu2 = vfmaq_f32(v_one, v_m15, vsq);
                    vst1q_f32(rho_s + k, vr);
                    vst1q_f32(ux_s + k, vx);
                    vst1q_f32(uy_s + k, vy);
                    vst1q_f32(uz_s + k, vz);
                    vst1q_f32(u2_s + k, vu2);
                    vst1q_f32(c->f_out + base + k,
                              vmulq_f32(vmulq_f32(v_w0, vr), vu2));
                }
                for (; k < len; k++) {
                    if (c->solid != NULL && c->solid[base + k] != 0u) {
                        rho_s[k] = 0.0f;
                        ux_s[k] = 0.0f;
                        uy_s[k] = 0.0f;
                        uz_s[k] = 0.0f;
                        u2_s[k] = 0.0f;
                        c->f_out[base + k] = 0.0f;
                    } else {
                        float r = c->rho[base + k];
                        float vx = ux_all[base + k];
                        float vy = uy_all[base + k];
                        float vz = uz_all[base + k];
                        float u2 = 1.0f - 1.5f * (vx * vx + vy * vy + vz * vz);
                        rho_s[k] = r;
                        ux_s[k] = vx;
                        uy_s[k] = vy;
                        uz_s[k] = vz;
                        u2_s[k] = u2;
                        c->f_out[base + k] = (1.0f / 3.0f) * r * u2;
                    }
                }
                for (uint32_t q = 1u; q < 19u; q++) {
                    const float w = kW[q];
                    const float32x4_t vw = vdupq_n_f32(w);
                    const int cx = kCx[q], cy = kCy[q], cz = kCz[q];
                    float *dst = c->f_out + (size_t)q * n_cells + base;
                    k = 0u;
                    for (; k + 4u <= len; k += 4u) {
                        float32x4_t vr = vld1q_f32(rho_s + k);
                        float32x4_t vu2 = vld1q_f32(u2_s + k);
                        float32x4_t cu = vdupq_n_f32(0.0f);
                        if (cx > 0) {
                            cu = vaddq_f32(cu, vld1q_f32(ux_s + k));
                        } else if (cx < 0) {
                            cu = vsubq_f32(cu, vld1q_f32(ux_s + k));
                        }
                        if (cy > 0) {
                            cu = vaddq_f32(cu, vld1q_f32(uy_s + k));
                        } else if (cy < 0) {
                            cu = vsubq_f32(cu, vld1q_f32(uy_s + k));
                        }
                        if (cz > 0) {
                            cu = vaddq_f32(cu, vld1q_f32(uz_s + k));
                        } else if (cz < 0) {
                            cu = vsubq_f32(cu, vld1q_f32(uz_s + k));
                        }
                        float32x4_t poly =
                            vfmaq_f32(vu2, cu, vfmaq_f32(v_3, v_45, cu));
                        vst1q_f32(dst + k,
                                  vmulq_f32(vmulq_f32(vw, vr), poly));
                    }
                    for (; k < len; k++) {
                        float cu = (float)cx * ux_s[k] + (float)cy * uy_s[k] +
                                   (float)cz * uz_s[k];
                        float poly =
                            fmaf(cu, fmaf(4.5f, cu, 3.0f), u2_s[k]);
                        dst[k] = w * rho_s[k] * poly;
                    }
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_lbm_init_zrange(const bm_cfd_lbm_desc *desc, const float *rho,
                           const float *u, const uint8_t *solid, float *f_out,
                           uint32_t z_start, uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    const uint32_t nz_span = z_end - z_start;
    const uint64_t cells = (uint64_t)desc->nx * desc->ny * nz_span;
    const uint32_t parts = resolve_threads(threads, nz_span, 1u);
    const uint32_t eff = cells < 4096u ? 1u : parts;
    lbm_init_ctx ctx = {desc->nx, desc->ny, desc->nz, z_start, z_end,
                        eff,      rho,      u,        solid,   f_out};
    if (eff <= 1u) {
        lbm_init_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(lbm_init_worker, &ctx, eff);
    }
    return BM_OK;
}

bm_status bm_cpu_cfd_lbm_d3q19_init_f32(const bm_cfd_lbm_desc *desc,
                                        const float *rho, const float *u,
                                        const uint8_t *solid, float *f_out,
                                        const bm_cfd_params *params)
{
    bm_status st = bm_cfd_lbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (rho == NULL || u == NULL || f_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n_cells = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t f_bytes = n_cells * BM_CFD_LBM_Q * sizeof(float);
    if (ranges_overlap(f_out, f_bytes, rho, n_cells * sizeof(float)) ||
        ranges_overlap(f_out, f_bytes, u, n_cells * 3u * sizeof(float)) ||
        (solid != NULL && ranges_overlap(f_out, f_bytes, solid, n_cells))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_cfd_lbm_init_zrange(desc, rho, u, solid, f_out, 0u, desc->nz,
                                      params ? params->threads : 0u);
}

static inline int strip_has_solid(const uint8_t *solid, uint32_t nx,
                                  size_t plane, uint32_t zm, uint32_t z,
                                  uint32_t zp, uint32_t ym, uint32_t y,
                                  uint32_t yp, uint32_t x0, uint32_t len)
{
    const uint32_t zs[3] = {zm, z, zp};
    const uint32_t ys[3] = {ym, y, yp};
    const uint32_t xs0 = x0 - 1u;
    const uint32_t slen = len + 2u;
    uint8x16_t acc = vdupq_n_u8(0u);
    uint8_t sc = 0u;
    for (int iz = 0; iz < 3; iz++) {
        const size_t zb = (size_t)zs[iz] * plane;
        for (int iy = 0; iy < 3; iy++) {
            const uint8_t *p = solid + zb + (size_t)ys[iy] * nx + xs0;
            uint32_t k = 0u;
            for (; k + 16u <= slen; k += 16u) {
                acc = vorrq_u8(acc, vld1q_u8(p + k));
            }
            for (; k < slen; k++) {
                sc |= p[k];
            }
        }
    }
    return (sc != 0u) || (vmaxvq_u8(acc) != 0u);
}

static inline void lbm_step_cell_scalar(const float *f_src, float *f_dst,
                                        const uint8_t *solid, uint32_t nx,
                                        uint32_t ny, uint32_t nz,
                                        size_t plane, size_t n_cells,
                                        uint32_t x, uint32_t y, uint32_t z,
                                        float om, float om1,
                                        const float force_q[19])
{
    const size_t idx = (size_t)z * plane + (size_t)y * nx + x;
    if (solid != NULL && solid[idx] != 0u) {
        for (uint32_t q = 0u; q < 19u; q++) {
            f_dst[(size_t)q * n_cells + idx] = 0.0f;
        }
        return;
    }
    const uint32_t xm = wrap_dec(x, nx), xp = wrap_inc(x, nx);
    const uint32_t ym = wrap_dec(y, ny), yp = wrap_inc(y, ny);
    const uint32_t zm = wrap_dec(z, nz), zp = wrap_inc(z, nz);
    const uint32_t xs_tbl[3] = {xm, x, xp};
    const uint32_t ys_tbl[3] = {ym, y, yp};
    const uint32_t zs_tbl[3] = {zm, z, zp};

    float fi[19];
    for (uint32_t q = 0u; q < 19u; q++) {
        const uint32_t sx = xs_tbl[1 - kCx[q]];
        const uint32_t sy = ys_tbl[1 - kCy[q]];
        const uint32_t sz = zs_tbl[1 - kCz[q]];
        const size_t sidx = (size_t)sz * plane + (size_t)sy * nx + sx;
        if (solid != NULL && solid[sidx] != 0u) {
            fi[q] = f_src[(size_t)kOpp[q] * n_cells + idx];
        } else {
            fi[q] = f_src[(size_t)q * n_cells + sidx];
        }
    }

    float rho = fi[0];
    for (uint32_t q = 1u; q < 19u; q++) {
        rho += fi[q];
    }
    const float mx = (fi[1] - fi[2]) + (fi[7] - fi[8]) + (fi[9] - fi[10]) +
                     (fi[11] - fi[12]) + (fi[13] - fi[14]);
    const float my = (fi[3] - fi[4]) + (fi[7] - fi[8]) - (fi[9] - fi[10]) +
                     (fi[15] - fi[16]) + (fi[17] - fi[18]);
    const float mz = (fi[5] - fi[6]) + (fi[11] - fi[12]) - (fi[13] - fi[14]) +
                     (fi[15] - fi[16]) - (fi[17] - fi[18]);
    const float inv_rho = rho > 0.0f ? (1.0f / rho) : 0.0f;
    const float ux = mx * inv_rho;
    const float uy = my * inv_rho;
    const float uz = mz * inv_rho;
    const float u2 = 1.0f - 1.5f * (ux * ux + uy * uy + uz * uz);

    f_dst[idx] = fmaf(om, (1.0f / 3.0f) * rho * u2, om1 * fi[0]);
    for (uint32_t q = 1u; q < 19u; q++) {
        const float cu =
            (float)kCx[q] * ux + (float)kCy[q] * uy + (float)kCz[q] * uz;
        const float feq = kW[q] * rho * fmaf(cu, fmaf(4.5f, cu, 3.0f), u2);
        f_dst[(size_t)q * n_cells + idx] =
            fmaf(om, feq, om1 * fi[q]) + force_q[q];
    }
}

typedef struct lbm_step_ctx {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end;
    uint32_t parts;
    float om, om1;
    float force_q[19];
    const float *f_src;
    float *f_dst;
    const uint8_t *solid;
} lbm_step_ctx;

static void lbm_step_worker(void *vctx, uint32_t part)
{
    const lbm_step_ctx *c = (const lbm_step_ctx *)vctx;
    const uint32_t nz_span = c->z_end - c->z_start;
    const uint32_t z0 = c->z_start + (uint32_t)(((uint64_t)nz_span * part) /
                                                c->parts);
    const uint32_t z1 = c->z_start + (uint32_t)(((uint64_t)nz_span *
                                                 (part + 1u)) /
                                                c->parts);
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t n_cells = plane * nz;
    const float om = c->om, om1 = c->om1;
    const float32x4_t v_om = vdupq_n_f32(om);
    const float32x4_t v_om1 = vdupq_n_f32(om1);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_m15 = vdupq_n_f32(-1.5f);
    const float32x4_t v_3 = vdupq_n_f32(3.0f);
    const float32x4_t v_45 = vdupq_n_f32(4.5f);
    const float32x4_t v_w0 = vdupq_n_f32(1.0f / 3.0f);

    __attribute__((aligned(64))) float fp[19][CFD_LBM_STRIP_X];
    __attribute__((aligned(64))) float rho_s[CFD_LBM_STRIP_X];
    __attribute__((aligned(64))) float ux_s[CFD_LBM_STRIP_X];
    __attribute__((aligned(64))) float uy_s[CFD_LBM_STRIP_X];
    __attribute__((aligned(64))) float uz_s[CFD_LBM_STRIP_X];
    __attribute__((aligned(64))) float u2_s[CFD_LBM_STRIP_X];

    for (uint32_t z = z0; z < z1; z++) {
        const uint32_t zm = wrap_dec(z, nz);
        const uint32_t zp = wrap_inc(z, nz);
        const size_t zb_tbl[3] = {(size_t)zm * plane, (size_t)z * plane,
                                  (size_t)zp * plane};
        for (uint32_t y = 0u; y < ny; y++) {
            const uint32_t ym = wrap_dec(y, ny);
            const uint32_t yp = wrap_inc(y, ny);
            const size_t yb_tbl[3] = {(size_t)ym * nx, (size_t)y * nx,
                                      (size_t)yp * nx};
            const size_t dst_row = zb_tbl[1] + yb_tbl[1];

            if (nx < 3u) {
                for (uint32_t x = 0u; x < nx; x++) {
                    lbm_step_cell_scalar(c->f_src, c->f_dst, c->solid, nx, ny,
                                         nz, plane, n_cells, x, y, z, om, om1,
                                         c->force_q);
                }
                continue;
            }

            // Left boundary cell x = 0
            lbm_step_cell_scalar(c->f_src, c->f_dst, c->solid, nx, ny, nz,
                                 plane, n_cells, 0u, y, z, om, om1, c->force_q);

            // Interior X-strips x in [1, nx - 1)
            for (uint32_t x0 = 1u; x0 < nx - 1u; x0 += CFD_LBM_STRIP_X) {
                const uint32_t rem = (nx - 1u) - x0;
                const uint32_t len =
                    rem < CFD_LBM_STRIP_X ? rem : CFD_LBM_STRIP_X;

                if (c->solid != NULL &&
                    strip_has_solid(c->solid, nx, plane, zm, z, zp, ym, y, yp,
                                    x0, len)) {
                    for (uint32_t k = 0u; k < len; k++) {
                        lbm_step_cell_scalar(c->f_src, c->f_dst, c->solid, nx,
                                             ny, nz, plane, n_cells, x0 + k, y,
                                             z, om, om1, c->force_q);
                    }
                    continue;
                }

                // Phase 1: Pull one SoA plane at a time (defeats L1D set aliasing)
                {
                    const float *sp0 = c->f_src + dst_row + x0;
                    uint32_t k = 0u;
                    for (; k + 4u <= len; k += 4u) {
                        float32x4_t v = vld1q_f32(sp0 + k);
                        vst1q_f32(fp[0] + k, v);
                        vst1q_f32(rho_s + k, v);
                        vst1q_f32(ux_s + k, v_zero);
                        vst1q_f32(uy_s + k, v_zero);
                        vst1q_f32(uz_s + k, v_zero);
                    }
                    for (; k < len; k++) {
                        float v = sp0[k];
                        fp[0][k] = v;
                        rho_s[k] = v;
                        ux_s[k] = 0.0f;
                        uy_s[k] = 0.0f;
                        uz_s[k] = 0.0f;
                    }
                }
                for (uint32_t q = 1u; q < 19u; q++) {
                    const int cx = kCx[q], cy = kCy[q], cz = kCz[q];
                    const size_t srow =
                        zb_tbl[1 - cz] + yb_tbl[1 - cy] + (size_t)((int)x0 - cx);
                    const float *sp = c->f_src + (size_t)q * n_cells + srow;
                    float *dq = fp[q];
                    uint32_t k = 0u;
                    for (; k + 4u <= len; k += 4u) {
                        float32x4_t v = vld1q_f32(sp + k);
                        vst1q_f32(dq + k, v);
                        vst1q_f32(rho_s + k, vaddq_f32(vld1q_f32(rho_s + k), v));
                        if (cx > 0) {
                            vst1q_f32(ux_s + k,
                                      vaddq_f32(vld1q_f32(ux_s + k), v));
                        } else if (cx < 0) {
                            vst1q_f32(ux_s + k,
                                      vsubq_f32(vld1q_f32(ux_s + k), v));
                        }
                        if (cy > 0) {
                            vst1q_f32(uy_s + k,
                                      vaddq_f32(vld1q_f32(uy_s + k), v));
                        } else if (cy < 0) {
                            vst1q_f32(uy_s + k,
                                      vsubq_f32(vld1q_f32(uy_s + k), v));
                        }
                        if (cz > 0) {
                            vst1q_f32(uz_s + k,
                                      vaddq_f32(vld1q_f32(uz_s + k), v));
                        } else if (cz < 0) {
                            vst1q_f32(uz_s + k,
                                      vsubq_f32(vld1q_f32(uz_s + k), v));
                        }
                    }
                    for (; k < len; k++) {
                        float v = sp[k];
                        dq[k] = v;
                        rho_s[k] += v;
                        if (cx > 0) {
                            ux_s[k] += v;
                        } else if (cx < 0) {
                            ux_s[k] -= v;
                        }
                        if (cy > 0) {
                            uy_s[k] += v;
                        } else if (cy < 0) {
                            uy_s[k] -= v;
                        }
                        if (cz > 0) {
                            uz_s[k] += v;
                        } else if (cz < 0) {
                            uz_s[k] -= v;
                        }
                    }
                }

                // Phase 2: Normalize velocity & write rest plane q = 0
                {
                    float *dp0 = c->f_dst + dst_row + x0;
                    uint32_t k = 0u;
                    for (; k + 4u <= len; k += 4u) {
                        float32x4_t vr = vld1q_f32(rho_s + k);
                        uint32x4_t pos = vcgtq_f32(vr, v_zero);
                        float32x4_t invr = vbslq_f32(
                            pos, vdivq_f32(v_one, vbslq_f32(pos, vr, v_one)),
                            v_zero);
                        float32x4_t vx = vmulq_f32(vld1q_f32(ux_s + k), invr);
                        float32x4_t vy = vmulq_f32(vld1q_f32(uy_s + k), invr);
                        float32x4_t vz = vmulq_f32(vld1q_f32(uz_s + k), invr);
                        float32x4_t vsq = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(vx, vx), vy, vy), vz, vz);
                        float32x4_t vu2 = vfmaq_f32(v_one, v_m15, vsq);
                        vst1q_f32(ux_s + k, vx);
                        vst1q_f32(uy_s + k, vy);
                        vst1q_f32(uz_s + k, vz);
                        vst1q_f32(u2_s + k, vu2);
                        float32x4_t feq0 = vmulq_f32(vmulq_f32(v_w0, vr), vu2);
                        vst1q_f32(dp0 + k,
                                  vfmaq_f32(vmulq_f32(v_om1, vld1q_f32(fp[0] + k)),
                                            v_om, feq0));
                    }
                    for (; k < len; k++) {
                        float r = rho_s[k];
                        float invr = r > 0.0f ? (1.0f / r) : 0.0f;
                        float vx = ux_s[k] * invr;
                        float vy = uy_s[k] * invr;
                        float vz = uz_s[k] * invr;
                        float u2 = 1.0f - 1.5f * (vx * vx + vy * vy + vz * vz);
                        ux_s[k] = vx;
                        uy_s[k] = vy;
                        uz_s[k] = vz;
                        u2_s[k] = u2;
                        dp0[k] =
                            fmaf(om, (1.0f / 3.0f) * r * u2, om1 * fp[0][k]);
                    }
                }

                // Phase 3: Collide & stream out one plane at a time
                for (uint32_t q = 1u; q < 19u; q++) {
                    const float w = kW[q];
                    const float fq = c->force_q[q];
                    const float32x4_t vw = vdupq_n_f32(w);
                    const float32x4_t vfq = vdupq_n_f32(fq);
                    const int cx = kCx[q], cy = kCy[q], cz = kCz[q];
                    const float *sq = fp[q];
                    float *dp = c->f_dst + (size_t)q * n_cells + dst_row + x0;
                    uint32_t k = 0u;
                    for (; k + 4u <= len; k += 4u) {
                        float32x4_t vr = vld1q_f32(rho_s + k);
                        float32x4_t vu2 = vld1q_f32(u2_s + k);
                        float32x4_t cu = v_zero;
                        if (cx > 0) {
                            cu = vaddq_f32(cu, vld1q_f32(ux_s + k));
                        } else if (cx < 0) {
                            cu = vsubq_f32(cu, vld1q_f32(ux_s + k));
                        }
                        if (cy > 0) {
                            cu = vaddq_f32(cu, vld1q_f32(uy_s + k));
                        } else if (cy < 0) {
                            cu = vsubq_f32(cu, vld1q_f32(uy_s + k));
                        }
                        if (cz > 0) {
                            cu = vaddq_f32(cu, vld1q_f32(uz_s + k));
                        } else if (cz < 0) {
                            cu = vsubq_f32(cu, vld1q_f32(uz_s + k));
                        }
                        float32x4_t poly =
                            vfmaq_f32(vu2, cu, vfmaq_f32(v_3, v_45, cu));
                        float32x4_t feq = vmulq_f32(vmulq_f32(vw, vr), poly);
                        float32x4_t out = vaddq_f32(
                            vfmaq_f32(vmulq_f32(v_om1, vld1q_f32(sq + k)),
                                      v_om, feq),
                            vfq);
                        vst1q_f32(dp + k, out);
                    }
                    for (; k < len; k++) {
                        float cu = (float)cx * ux_s[k] + (float)cy * uy_s[k] +
                                   (float)cz * uz_s[k];
                        float feq =
                            w * rho_s[k] * fmaf(cu, fmaf(4.5f, cu, 3.0f), u2_s[k]);
                        dp[k] = fmaf(om, feq, om1 * sq[k]) + fq;
                    }
                }
            }

            // Right boundary cell x = nx - 1
            lbm_step_cell_scalar(c->f_src, c->f_dst, c->solid, nx, ny, nz,
                                 plane, n_cells, nx - 1u, y, z, om, om1,
                                 c->force_q);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_lbm_step_zrange(const bm_cfd_lbm_desc *desc, const float *f_src,
                           float *f_dst, const uint8_t *solid, uint32_t z_start,
                           uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    const uint32_t nz_span = z_end - z_start;
    const uint64_t cells = (uint64_t)desc->nx * desc->ny * nz_span;
    const uint32_t parts = resolve_threads(threads, nz_span, 1u);
    const uint32_t eff = cells < 2048u ? 1u : parts;
    lbm_step_ctx ctx;
    ctx.nx = desc->nx;
    ctx.ny = desc->ny;
    ctx.nz = desc->nz;
    ctx.z_start = z_start;
    ctx.z_end = z_end;
    ctx.parts = eff;
    ctx.om = desc->omega;
    ctx.om1 = 1.0f - desc->omega;
    for (uint32_t q = 0u; q < 19u; q++) {
        ctx.force_q[q] =
            3.0f * kW[q] *
            ((float)kCx[q] * desc->fx + (float)kCy[q] * desc->fy +
             (float)kCz[q] * desc->fz);
    }
    ctx.f_src = f_src;
    ctx.f_dst = f_dst;
    ctx.solid = solid;
    if (eff <= 1u) {
        lbm_step_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(lbm_step_worker, &ctx, eff);
    }
    return BM_OK;
}

bm_status bm_cpu_cfd_lbm_d3q19_step_f32(const bm_cfd_lbm_desc *desc, float *f_a,
                                        float *f_b, const uint8_t *solid,
                                        const bm_cfd_params *params)
{
    bm_status st = bm_cfd_lbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (f_a == NULL || f_b == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n_cells = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t f_bytes = n_cells * BM_CFD_LBM_Q * sizeof(float);
    if (ranges_overlap(f_a, f_bytes, f_b, f_bytes) ||
        (solid != NULL && (ranges_overlap(f_a, f_bytes, solid, n_cells) ||
                           ranges_overlap(f_b, f_bytes, solid, n_cells)))) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params ? params->threads : 0u;
    for (uint32_t s = 0u; s < desc->n_steps; s++) {
        const float *src = (s & 1u) == 0u ? f_a : f_b;
        float *dst = (s & 1u) == 0u ? f_b : f_a;
        st = bm_cpu_cfd_lbm_step_zrange(desc, src, dst, solid, 0u, desc->nz,
                                        threads);
        if (st != BM_OK) {
            return st;
        }
    }
    return BM_OK;
}

typedef struct lbm_macro_ctx {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end;
    uint32_t parts;
    const float *f;
    const uint8_t *solid;
    float *rho_out;
    float *u_out;
} lbm_macro_ctx;

static void lbm_macro_worker(void *vctx, uint32_t part)
{
    const lbm_macro_ctx *c = (const lbm_macro_ctx *)vctx;
    const uint32_t nz_span = c->z_end - c->z_start;
    const uint32_t z0 = c->z_start + (uint32_t)(((uint64_t)nz_span * part) /
                                                c->parts);
    const uint32_t z1 = c->z_start + (uint32_t)(((uint64_t)nz_span *
                                                 (part + 1u)) /
                                                c->parts);
    const uint32_t nx = c->nx, ny = c->ny;
    const size_t plane = (size_t)nx * ny;
    const size_t n_cells = plane * c->nz;
    float *ux_out = c->u_out;
    float *uy_out = c->u_out + n_cells;
    float *uz_out = c->u_out + 2u * n_cells;
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);

    float rho_s[CFD_LBM_STRIP_X];
    float mx_s[CFD_LBM_STRIP_X];
    float my_s[CFD_LBM_STRIP_X];
    float mz_s[CFD_LBM_STRIP_X];

    for (uint32_t z = z0; z < z1; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t row_base = (size_t)z * plane + (size_t)y * nx;
            for (uint32_t x0 = 0u; x0 < nx; x0 += CFD_LBM_STRIP_X) {
                const uint32_t len = (nx - x0 < CFD_LBM_STRIP_X)
                                         ? (nx - x0)
                                         : CFD_LBM_STRIP_X;
                const size_t base = row_base + x0;
                uint32_t k = 0u;
                for (; k + 4u <= len; k += 4u) {
                    vst1q_f32(rho_s + k, vld1q_f32(c->f + base + k));
                    vst1q_f32(mx_s + k, v_zero);
                    vst1q_f32(my_s + k, v_zero);
                    vst1q_f32(mz_s + k, v_zero);
                }
                for (; k < len; k++) {
                    rho_s[k] = c->f[base + k];
                    mx_s[k] = 0.0f;
                    my_s[k] = 0.0f;
                    mz_s[k] = 0.0f;
                }
                for (uint32_t q = 1u; q < 19u; q++) {
                    const int cx = kCx[q], cy = kCy[q], cz = kCz[q];
                    const float *sp = c->f + (size_t)q * n_cells + base;
                    k = 0u;
                    for (; k + 4u <= len; k += 4u) {
                        float32x4_t v = vld1q_f32(sp + k);
                        vst1q_f32(rho_s + k, vaddq_f32(vld1q_f32(rho_s + k), v));
                        if (cx > 0) {
                            vst1q_f32(mx_s + k,
                                      vaddq_f32(vld1q_f32(mx_s + k), v));
                        } else if (cx < 0) {
                            vst1q_f32(mx_s + k,
                                      vsubq_f32(vld1q_f32(mx_s + k), v));
                        }
                        if (cy > 0) {
                            vst1q_f32(my_s + k,
                                      vaddq_f32(vld1q_f32(my_s + k), v));
                        } else if (cy < 0) {
                            vst1q_f32(my_s + k,
                                      vsubq_f32(vld1q_f32(my_s + k), v));
                        }
                        if (cz > 0) {
                            vst1q_f32(mz_s + k,
                                      vaddq_f32(vld1q_f32(mz_s + k), v));
                        } else if (cz < 0) {
                            vst1q_f32(mz_s + k,
                                      vsubq_f32(vld1q_f32(mz_s + k), v));
                        }
                    }
                    for (; k < len; k++) {
                        float v = sp[k];
                        rho_s[k] += v;
                        if (cx > 0) {
                            mx_s[k] += v;
                        } else if (cx < 0) {
                            mx_s[k] -= v;
                        }
                        if (cy > 0) {
                            my_s[k] += v;
                        } else if (cy < 0) {
                            my_s[k] -= v;
                        }
                        if (cz > 0) {
                            mz_s[k] += v;
                        } else if (cz < 0) {
                            mz_s[k] -= v;
                        }
                    }
                }
                k = 0u;
                for (; k + 4u <= len; k += 4u) {
                    float32x4_t vr = vld1q_f32(rho_s + k);
                    uint32x4_t pos = vcgtq_f32(vr, v_zero);
                    float32x4_t invr = vbslq_f32(
                        pos, vdivq_f32(v_one, vbslq_f32(pos, vr, v_one)),
                        v_zero);
                    float32x4_t vx = vmulq_f32(vld1q_f32(mx_s + k), invr);
                    float32x4_t vy = vmulq_f32(vld1q_f32(my_s + k), invr);
                    float32x4_t vz = vmulq_f32(vld1q_f32(mz_s + k), invr);
                    if (c->solid != NULL) {
                        uint32_t m0 = c->solid[base + k + 0u] ? 0u : 0xFFFFFFFFu;
                        uint32_t m1 = c->solid[base + k + 1u] ? 0u : 0xFFFFFFFFu;
                        uint32_t m2 = c->solid[base + k + 2u] ? 0u : 0xFFFFFFFFu;
                        uint32_t m3 = c->solid[base + k + 3u] ? 0u : 0xFFFFFFFFu;
                        uint32_t ma[4] = {m0, m1, m2, m3};
                        uint32x4_t vm = vld1q_u32(ma);
                        vr = vreinterpretq_f32_u32(
                            vandq_u32(vreinterpretq_u32_f32(vr), vm));
                        vx = vreinterpretq_f32_u32(
                            vandq_u32(vreinterpretq_u32_f32(vx), vm));
                        vy = vreinterpretq_f32_u32(
                            vandq_u32(vreinterpretq_u32_f32(vy), vm));
                        vz = vreinterpretq_f32_u32(
                            vandq_u32(vreinterpretq_u32_f32(vz), vm));
                    }
                    vst1q_f32(c->rho_out + base + k, vr);
                    vst1q_f32(ux_out + base + k, vx);
                    vst1q_f32(uy_out + base + k, vy);
                    vst1q_f32(uz_out + base + k, vz);
                }
                for (; k < len; k++) {
                    if (c->solid != NULL && c->solid[base + k] != 0u) {
                        c->rho_out[base + k] = 0.0f;
                        ux_out[base + k] = 0.0f;
                        uy_out[base + k] = 0.0f;
                        uz_out[base + k] = 0.0f;
                    } else {
                        float r = rho_s[k];
                        float invr = r > 0.0f ? (1.0f / r) : 0.0f;
                        c->rho_out[base + k] = r;
                        ux_out[base + k] = mx_s[k] * invr;
                        uy_out[base + k] = my_s[k] * invr;
                        uz_out[base + k] = mz_s[k] * invr;
                    }
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_lbm_macro_zrange(const bm_cfd_lbm_desc *desc, const float *f,
                            const uint8_t *solid, float *rho_out, float *u_out,
                            uint32_t z_start, uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    const uint32_t nz_span = z_end - z_start;
    const uint64_t cells = (uint64_t)desc->nx * desc->ny * nz_span;
    const uint32_t parts = resolve_threads(threads, nz_span, 1u);
    const uint32_t eff = cells < 4096u ? 1u : parts;
    lbm_macro_ctx ctx = {desc->nx, desc->ny, desc->nz, z_start, z_end,
                         eff,      f,        solid,    rho_out, u_out};
    if (eff <= 1u) {
        lbm_macro_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(lbm_macro_worker, &ctx, eff);
    }
    return BM_OK;
}

bm_status bm_cpu_cfd_lbm_d3q19_macro_f32(const bm_cfd_lbm_desc *desc,
                                         const float *f, const uint8_t *solid,
                                         float *rho_out, float *u_out,
                                         const bm_cfd_params *params)
{
    bm_status st = bm_cfd_lbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (f == NULL || rho_out == NULL || u_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n_cells = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t f_bytes = n_cells * BM_CFD_LBM_Q * sizeof(float);
    const size_t r_bytes = n_cells * sizeof(float);
    const size_t u_bytes = n_cells * 3u * sizeof(float);
    if (ranges_overlap(rho_out, r_bytes, u_out, u_bytes) ||
        ranges_overlap(rho_out, r_bytes, f, f_bytes) ||
        ranges_overlap(u_out, u_bytes, f, f_bytes) ||
        (solid != NULL && (ranges_overlap(rho_out, r_bytes, solid, n_cells) ||
                           ranges_overlap(u_out, u_bytes, solid, n_cells)))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_cfd_lbm_macro_zrange(desc, f, solid, rho_out, u_out, 0u,
                                       desc->nz, params ? params->threads : 0u);
}

// ===========================================================================
// 2. 3D Semi-Lagrangian & Bounded MacCormack Advection (10-Core NEON)
// ===========================================================================

static inline uint32_t exact_large_f32_mod(float p, uint32_t dim)
{
    uint32_t bits = 0u;
    memcpy(&bits, &p, sizeof bits);
    const uint32_t sign = bits >> 31;
    const uint32_t exp = (bits >> 23) & 0xffu;
    uint32_t s = exp - 150u;
    uint32_t r = ((bits & 0x7fffffu) | 0x800000u) % dim;
    uint32_t base = 2u % dim;
    while (s > 0u) {
        if ((s & 1u) != 0u) {
            r = (r * base) % dim;
        }
        base = (base * base) % dim;
        s >>= 1;
    }
    if (sign != 0u && r != 0u) {
        r = dim - r;
    }
    return r;
}

static inline void sample_axis(float p, uint32_t dim, bm_cfd_bc bc, int *i0_out,
                               int *i1_out, float *f_out)
{
    if (!isfinite(p)) {
        const int oob = (bc == BM_CFD_BC_DIRICHLET) ? -1 : 0;
        *i0_out = oob;
        *i1_out = oob;
        *f_out = 0.0f;
        return;
    }
    if (bc == BM_CFD_BC_PERIODIC) {
        if (!(p >= -8388608.0f && p <= 8388608.0f)) {
            const uint32_t r = exact_large_f32_mod(p, dim);
            *i0_out = (int)r;
            *i1_out = (r + 1u < dim) ? (int)(r + 1u) : 0;
            *f_out = 0.0f;
            return;
        }
        if ((dim & (dim - 1u)) == 0u) {
            const float fl = floorf(p);
            const int k0 = (int)fl;
            const uint32_t mask = dim - 1u;
            *i0_out = (int)((uint32_t)k0 & mask);
            *i1_out = (int)(((uint32_t)k0 + 1u) & mask);
            *f_out = p - fl;
            return;
        }
        const float fd = (float)dim;
        float w = p - floorf(p / fd) * fd;
        if (w < 0.0f) {
            w += fd;
        }
        if (!(w >= 0.0f && w < fd)) {
            w = 0.0f;
        }
        int i0 = (int)floorf(w);
        if (i0 < 0) {
            i0 = 0;
        }
        if (i0 >= (int)dim) {
            i0 = (int)dim - 1;
        }
        int i1 = (i0 + 1 < (int)dim) ? (i0 + 1) : 0;
        *i0_out = i0;
        *i1_out = i1;
        *f_out = w - (float)i0;
    } else if (bc == BM_CFD_BC_NEUMANN) {
        const float hi = (float)(dim - 1u);
        float w = p < 0.0f ? 0.0f : (p > hi ? hi : p);
        int i0 = (int)floorf(w);
        if (i0 >= (int)dim - 1) {
            *i0_out = (int)dim - 1;
            *i1_out = (int)dim - 1;
            *f_out = 0.0f;
        } else {
            *i0_out = i0;
            *i1_out = i0 + 1;
            *f_out = w - (float)i0;
        }
    } else {
        // DIRICHLET: zero outside [0, dim - 1]; pre-clamp avoids float->int UB.
        if (!(p >= -1.0f && p < (float)dim)) {
            *i0_out = -1;
            *i1_out = -1;
            *f_out = 0.0f;
            return;
        }
        int i0 = (int)floorf(p);
        *f_out = p - (float)i0;
        *i0_out = (i0 >= 0 && i0 < (int)dim) ? i0 : -1;
        *i1_out = (i0 + 1 >= 0 && i0 + 1 < (int)dim) ? (i0 + 1) : -1;
    }
}

static inline float load_dirichlet(const float *arr, size_t plane, uint32_t nx,
                                   int ix, int iy, int iz)
{
    if (ix < 0 || iy < 0 || iz < 0) {
        return 0.0f;
    }
    return arr[(size_t)iz * plane + (size_t)iy * nx + (size_t)ix];
}

static inline float trilinear_sample_ch(const float *src, size_t plane,
                                        uint32_t nx, int ix0, int ix1, int iy0,
                                        int iy1, int iz0, int iz1, float fx,
                                        float fy, float fz, bm_cfd_bc bc,
                                        float *lo_out, float *hi_out)
{
    float v000, v100, v010, v110, v001, v101, v011, v111;
    if (bc == BM_CFD_BC_DIRICHLET &&
        (ix0 < 0 || ix1 < 0 || iy0 < 0 || iy1 < 0 || iz0 < 0 || iz1 < 0)) {
        v000 = load_dirichlet(src, plane, nx, ix0, iy0, iz0);
        v100 = load_dirichlet(src, plane, nx, ix1, iy0, iz0);
        v010 = load_dirichlet(src, plane, nx, ix0, iy1, iz0);
        v110 = load_dirichlet(src, plane, nx, ix1, iy1, iz0);
        v001 = load_dirichlet(src, plane, nx, ix0, iy0, iz1);
        v101 = load_dirichlet(src, plane, nx, ix1, iy0, iz1);
        v011 = load_dirichlet(src, plane, nx, ix0, iy1, iz1);
        v111 = load_dirichlet(src, plane, nx, ix1, iy1, iz1);
    } else {
        const size_t z0b = (size_t)iz0 * plane;
        const size_t z1b = (size_t)iz1 * plane;
        const size_t y0b = (size_t)iy0 * nx;
        const size_t y1b = (size_t)iy1 * nx;
        const float *r00 = src + z0b + y0b;
        const float *r10 = src + z0b + y1b;
        const float *r01 = src + z1b + y0b;
        const float *r11 = src + z1b + y1b;
        v000 = r00[ix0];
        v100 = r00[ix1];
        v010 = r10[ix0];
        v110 = r10[ix1];
        v001 = r01[ix0];
        v101 = r01[ix1];
        v011 = r11[ix0];
        v111 = r11[ix1];
    }
    if (lo_out != NULL) {
        float lo = fminf(fminf(fminf(v000, v100), fminf(v010, v110)),
                         fminf(fminf(v001, v101), fminf(v011, v111)));
        float hi = fmaxf(fmaxf(fmaxf(v000, v100), fmaxf(v010, v110)),
                         fmaxf(fmaxf(v001, v101), fmaxf(v011, v111)));
        *lo_out = lo;
        *hi_out = hi;
        return 0.0f;
    }
    float c00 = fmaf(fx, v100 - v000, v000);
    float c10 = fmaf(fx, v110 - v010, v010);
    float c01 = fmaf(fx, v101 - v001, v001);
    float c11 = fmaf(fx, v111 - v011, v011);
    float c0 = fmaf(fy, c10 - c00, c00);
    float c1 = fmaf(fy, c11 - c01, c01);
    return fmaf(fz, c1 - c0, c0);
}

typedef struct advect_sl_ctx {
    uint32_t nx, ny, nz, channels;
    uint32_t z_start, z_end, parts;
    float dt_over_h;
    bm_cfd_bc bc;
    const float *phi_in;
    const float *u;
    float *phi_out;
} advect_sl_ctx;

static void advect_sl_worker(void *vctx, uint32_t part)
{
    const advect_sl_ctx *c = (const advect_sl_ctx *)vctx;
    const uint32_t nz_span = c->z_end - c->z_start;
    const uint32_t z0 = c->z_start + (uint32_t)(((uint64_t)nz_span * part) /
                                                c->parts);
    const uint32_t z1 = c->z_start + (uint32_t)(((uint64_t)nz_span *
                                                 (part + 1u)) /
                                                c->parts);
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz, ch = c->channels;
    const size_t plane = (size_t)nx * ny;
    const size_t n_cells = plane * nz;
    const float *ux = c->u;
    const float *uy = c->u + n_cells;
    const float *uz = c->u + 2u * n_cells;
    const float s = c->dt_over_h;
    const bm_cfd_bc bc = c->bc;

    for (uint32_t z = z0; z < z1; z++) {
        const float fz_coord = (float)z;
        for (uint32_t y = 0u; y < ny; y++) {
            const float fy_coord = (float)y;
            const size_t row = (size_t)z * plane + (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                const size_t idx = row + x;
                const float px = (float)x - s * ux[idx];
                const float py = fy_coord - s * uy[idx];
                const float pz = fz_coord - s * uz[idx];
                int ix0, ix1, iy0, iy1, iz0, iz1;
                float fx, fy, fz;
                sample_axis(px, nx, bc, &ix0, &ix1, &fx);
                sample_axis(py, ny, bc, &iy0, &iy1, &fy);
                sample_axis(pz, nz, bc, &iz0, &iz1, &fz);
                for (uint32_t k = 0u; k < ch; k++) {
                    const float *src = c->phi_in + (size_t)k * n_cells;
                    float *dst = c->phi_out + (size_t)k * n_cells;
                    dst[idx] = trilinear_sample_ch(src, plane, nx, ix0, ix1,
                                                   iy0, iy1, iz0, iz1, fx, fy,
                                                   fz, bc, NULL, NULL);
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_advect_sl_zrange(uint32_t nx, uint32_t ny, uint32_t nz,
                            uint32_t channels, float dt_over_h, bm_cfd_bc bc,
                            const float *phi_in, const float *u, float *phi_out,
                            uint32_t z_start, uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    const uint32_t nz_span = z_end - z_start;
    const uint64_t cells = (uint64_t)nx * ny * nz_span;
    const uint32_t parts = resolve_threads(threads, nz_span, 1u);
    const uint32_t eff = cells < 2048u ? 1u : parts;
    advect_sl_ctx ctx = {nx,  ny,     nz, channels, z_start, z_end,
                         eff, dt_over_h, bc, phi_in,   u,    phi_out};
    if (eff <= 1u) {
        advect_sl_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(advect_sl_worker, &ctx, eff);
    }
    return BM_OK;
}

typedef struct advect_mc_ctx {
    uint32_t nx, ny, nz, channels;
    uint32_t z_start, z_end, parts;
    float dt_over_h;
    bm_cfd_bc bc;
    const float *phi_in;
    const float *phi_hat;
    const float *u;
    float *phi_out;
} advect_mc_ctx;

static void advect_mc_worker(void *vctx, uint32_t part)
{
    const advect_mc_ctx *c = (const advect_mc_ctx *)vctx;
    const uint32_t nz_span = c->z_end - c->z_start;
    const uint32_t z0 = c->z_start + (uint32_t)(((uint64_t)nz_span * part) /
                                                c->parts);
    const uint32_t z1 = c->z_start + (uint32_t)(((uint64_t)nz_span *
                                                 (part + 1u)) /
                                                c->parts);
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz, ch = c->channels;
    const size_t plane = (size_t)nx * ny;
    const size_t n_cells = plane * nz;
    const float *ux = c->u;
    const float *uy = c->u + n_cells;
    const float *uz = c->u + 2u * n_cells;
    const float s = c->dt_over_h;
    const bm_cfd_bc bc = c->bc;

    for (uint32_t z = z0; z < z1; z++) {
        const float fz_coord = (float)z;
        for (uint32_t y = 0u; y < ny; y++) {
            const float fy_coord = (float)y;
            const size_t row = (size_t)z * plane + (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                const size_t idx = row + x;
                const float du_x = s * ux[idx];
                const float du_y = s * uy[idx];
                const float du_z = s * uz[idx];
                // Reverse backtrace p_rev = (x, y, z) + s * u
                int rx0, rx1, ry0, ry1, rz0, rz1;
                float rfx, rfy, rfz;
                sample_axis((float)x + du_x, nx, bc, &rx0, &rx1, &rfx);
                sample_axis(fy_coord + du_y, ny, bc, &ry0, &ry1, &rfy);
                sample_axis(fz_coord + du_z, nz, bc, &rz0, &rz1, &rfz);
                // Forward backtrace p_fwd = (x, y, z) - s * u for 8-corner bounds
                int fx0, fx1, fy0, fy1, fz0, fz1;
                float ffx, ffy, ffz;
                sample_axis((float)x - du_x, nx, bc, &fx0, &fx1, &ffx);
                sample_axis(fy_coord - du_y, ny, bc, &fy0, &fy1, &ffy);
                sample_axis(fz_coord - du_z, nz, bc, &fz0, &fz1, &ffz);
                for (uint32_t k = 0u; k < ch; k++) {
                    const float *src = c->phi_in + (size_t)k * n_cells;
                    const float *hat = c->phi_hat + (size_t)k * n_cells;
                    float *dst = c->phi_out + (size_t)k * n_cells;
                    float rev = trilinear_sample_ch(hat, plane, nx, rx0, rx1,
                                                    ry0, ry1, rz0, rz1, rfx,
                                                    rfy, rfz, bc, NULL, NULL);
                    float lo = 0.0f, hi = 0.0f;
                    (void)trilinear_sample_ch(src, plane, nx, fx0, fx1, fy0,
                                              fy1, fz0, fz1, ffx, ffy, ffz, bc,
                                              &lo, &hi);
                    float corr =
                        fmaf(0.5f, src[idx] - rev, hat[idx]);
                    if (corr < lo) {
                        corr = lo;
                    } else if (corr > hi) {
                        corr = hi;
                    }
                    dst[idx] = corr;
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_advect_mc_corr_zrange(uint32_t nx, uint32_t ny, uint32_t nz,
                                 uint32_t channels, float dt_over_h,
                                 bm_cfd_bc bc, const float *phi_in,
                                 const float *phi_hat, const float *u,
                                 float *phi_out, uint32_t z_start,
                                 uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    const uint32_t nz_span = z_end - z_start;
    const uint64_t cells = (uint64_t)nx * ny * nz_span;
    const uint32_t parts = resolve_threads(threads, nz_span, 1u);
    const uint32_t eff = cells < 2048u ? 1u : parts;
    advect_mc_ctx ctx = {nx,     ny,        nz,     channels, z_start,
                         z_end,  eff,       dt_over_h, bc,    phi_in,
                         phi_hat, u,        phi_out};
    if (eff <= 1u) {
        advect_mc_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(advect_mc_worker, &ctx, eff);
    }
    return BM_OK;
}

bm_status bm_cpu_cfd_advect_f32(const bm_cfd_advect_desc *desc,
                                const float *phi_in, const float *u,
                                float *phi_out, const bm_cfd_params *params)
{
    bm_status st = bm_cfd_advect_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (phi_in == NULL || u == NULL || phi_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n_cells = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t p_bytes = n_cells * desc->channels * sizeof(float);
    const size_t u_bytes = n_cells * 3u * sizeof(float);
    if (ranges_overlap(phi_out, p_bytes, phi_in, p_bytes) ||
        ranges_overlap(phi_out, p_bytes, u, u_bytes)) {
        return BM_ERR_ARG;
    }
    const float dt_over_h = desc->dt / desc->h;
    const uint32_t threads = params ? params->threads : 0u;
    if (desc->method == BM_CFD_ADVECT_SEMI_LAGRANGIAN) {
        return bm_cpu_cfd_advect_sl_zrange(desc->nx, desc->ny, desc->nz,
                                           desc->channels, dt_over_h, desc->bc,
                                           phi_in, u, phi_out, 0u, desc->nz,
                                           threads);
    }
    int slot = -1;
    float *phi_hat = (float *)cfd_scratch_borrow(p_bytes, &slot);
    if (phi_hat == NULL) {
        return BM_ERR_MEMORY;
    }
    st = bm_cpu_cfd_advect_sl_zrange(desc->nx, desc->ny, desc->nz,
                                     desc->channels, dt_over_h, desc->bc,
                                     phi_in, u, phi_hat, 0u, desc->nz, threads);
    if (st == BM_OK) {
        st = bm_cpu_cfd_advect_mc_corr_zrange(
            desc->nx, desc->ny, desc->nz, desc->channels, dt_over_h, desc->bc,
            phi_in, phi_hat, u, phi_out, 0u, desc->nz, threads);
    }
    cfd_scratch_release(slot, phi_hat);
    return st;
}

// ===========================================================================
// 3. 3D Geometric Multigrid V-Cycle Pressure Poisson Solver (10-Core NEON)
// ===========================================================================

static inline float mg_dir_ghost(bm_cfd_bc bc, uint32_t level)
{
    if (bc != BM_CFD_BC_DIRICHLET || level == 0u) {
        return 0.0f;
    }
    const float s = (float)(1u << level);
    return (s - 1.0f) / (s + 1.0f);
}

static inline float nbr_load_mg(const float *p, size_t plane, uint32_t nx,
                                uint32_t ny, uint32_t nz, int x, int y, int z,
                                bm_cfd_bc bc, float dir_ghost)
{
    float scale = 1.0f;
    if (bc == BM_CFD_BC_DIRICHLET) {
        if (dir_ghost == 0.0f) {
            if (x < 0 || x >= (int)nx || y < 0 || y >= (int)ny || z < 0 ||
                z >= (int)nz) {
                return 0.0f;
            }
        } else {
            if (x < 0) { x = 0; scale *= -dir_ghost; }
            else if (x >= (int)nx) { x = (int)nx - 1; scale *= -dir_ghost; }
            if (y < 0) { y = 0; scale *= -dir_ghost; }
            else if (y >= (int)ny) { y = (int)ny - 1; scale *= -dir_ghost; }
            if (z < 0) { z = 0; scale *= -dir_ghost; }
            else if (z >= (int)nz) { z = (int)nz - 1; scale *= -dir_ghost; }
        }
    } else if (bc == BM_CFD_BC_NEUMANN) {
        if (x < 0) x = 0;
        if (x >= (int)nx) x = (int)nx - 1;
        if (y < 0) y = 0;
        if (y >= (int)ny) y = (int)ny - 1;
        if (z < 0) z = 0;
        if (z >= (int)nz) z = (int)nz - 1;
    } else {
        if (x < 0) x += (int)nx;
        if (x >= (int)nx) x -= (int)nx;
        if (y < 0) y += (int)ny;
        if (y >= (int)ny) y -= (int)ny;
        if (z < 0) z += (int)nz;
        if (z >= (int)nz) z -= (int)nz;
    }
    return scale * p[(size_t)z * plane + (size_t)y * nx + (size_t)x];
}

static inline uint32_t torus_3color(uint32_t x, uint32_t y, uint32_t z,
                                    uint32_t nx, uint32_t ny, uint32_t nz)
{
    uint32_t cx = ((nx & 1u) && x + 1u == nx) ? 2u : (x & 1u);
    uint32_t cy = ((ny & 1u) && y + 1u == ny) ? 2u : (y & 1u);
    uint32_t cz = ((nz & 1u) && z + 1u == nz) ? 2u : (z & 1u);
    return (cx + cy + cz) % 3u;
}

typedef struct mg_rbgs_ctx {
    uint32_t nx, ny, nz;
    uint32_t color;
    uint32_t n_colors;
    uint32_t parts;
    float dir_ghost;
    float h2;
    float helmholtz_a; // 0 for Poisson (-Delta p = rhs); >0 for (I - a*h^2*Delta)u = rhs
    bm_cfd_bc bc;
    const float *rhs;
    float *p;
} mg_rbgs_ctx;

static void mg_rbgs_cell_scalar(const mg_rbgs_ctx *c, uint32_t x, uint32_t y,
                                uint32_t z, size_t plane)
{
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const size_t idx = (size_t)z * plane + (size_t)y * nx + x;
    const bm_cfd_bc bc = c->bc;
    float sum = 0.0f;
    float deg = 6.0f;
    if (bc == BM_CFD_BC_NEUMANN) {
        int d = 0;
        if (x > 0u)      { sum += c->p[idx - 1u]; d++; }
        if (x + 1u < nx) { sum += c->p[idx + 1u]; d++; }
        if (y > 0u)      { sum += c->p[idx - nx]; d++; }
        if (y + 1u < ny) { sum += c->p[idx + nx]; d++; }
        if (z > 0u)      { sum += c->p[idx - plane]; d++; }
        if (z + 1u < nz) { sum += c->p[idx + plane]; d++; }
        deg = (float)d;
    } else if (bc == BM_CFD_BC_DIRICHLET && c->dir_ghost > 0.0f) {
        int oob = 0;
        if (x > 0u)      { sum += c->p[idx - 1u]; }    else { oob++; }
        if (x + 1u < nx) { sum += c->p[idx + 1u]; }    else { oob++; }
        if (y > 0u)      { sum += c->p[idx - nx]; }    else { oob++; }
        if (y + 1u < ny) { sum += c->p[idx + nx]; }    else { oob++; }
        if (z > 0u)      { sum += c->p[idx - plane]; } else { oob++; }
        if (z + 1u < nz) { sum += c->p[idx + plane]; } else { oob++; }
        deg = 6.0f + c->dir_ghost * (float)oob;
    } else {
        sum = nbr_load_mg(c->p, plane, nx, ny, nz, (int)x - 1, (int)y, (int)z, bc, 0.0f) +
              nbr_load_mg(c->p, plane, nx, ny, nz, (int)x + 1, (int)y, (int)z, bc, 0.0f) +
              nbr_load_mg(c->p, plane, nx, ny, nz, (int)x, (int)y - 1, (int)z, bc, 0.0f) +
              nbr_load_mg(c->p, plane, nx, ny, nz, (int)x, (int)y + 1, (int)z, bc, 0.0f) +
              nbr_load_mg(c->p, plane, nx, ny, nz, (int)x, (int)y, (int)z - 1, bc, 0.0f) +
              nbr_load_mg(c->p, plane, nx, ny, nz, (int)x, (int)y, (int)z + 1, bc, 0.0f);
    }
    if (c->helmholtz_a > 0.0f) {
        c->p[idx] = (c->rhs[idx] + c->helmholtz_a * sum) /
                    (1.0f + c->helmholtz_a * deg);
    } else {
        c->p[idx] = deg > 0.0f ? (sum + c->h2 * c->rhs[idx]) / deg : 0.0f;
    }
}

static void mg_rbgs_worker(void *vctx, uint32_t part)
{
    const mg_rbgs_ctx *c = (const mg_rbgs_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const uint32_t z0 = (uint32_t)(((uint64_t)nz * part) / c->parts);
    const uint32_t z1 = (uint32_t)(((uint64_t)nz * (part + 1u)) / c->parts);
    const size_t plane = (size_t)nx * ny;
    const float h2 = c->h2;
    const float ha = c->helmholtz_a;
    const float inv6 = 1.0f / 6.0f;
    const float inv_h6 = ha > 0.0f ? (1.0f / (1.0f + 6.0f * ha)) : inv6;
    const float32x4_t v_h2 = vdupq_n_f32(h2);
    const float32x4_t v_ha = vdupq_n_f32(ha);
    const float32x4_t v_inv = vdupq_n_f32(inv_h6);

    if (c->n_colors == 3u) {
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    if (torus_3color(x, y, z, nx, ny, nz) == c->color) {
                        mg_rbgs_cell_scalar(c, x, y, z, plane);
                    }
                }
            }
        }
        return;
    }

    for (uint32_t z = z0; z < z1; z++) {
        const int z_interior = (z > 0u && z + 1u < nz);
        const int z_safe_vst2 =
            (c->parts <= 1u) || (z > z0 && z + 1u < z1);
        for (uint32_t y = 0u; y < ny; y++) {
            const uint32_t x_start = (y + z + c->color) & 1u;
            const int y_interior = (y > 0u && y + 1u < ny);
            if (!z_interior || !y_interior || nx < 12u) {
                for (uint32_t x = x_start; x < nx; x += 2u) {
                    mg_rbgs_cell_scalar(c, x, y, z, plane);
                }
                continue;
            }
            const size_t row = (size_t)z * plane + (size_t)y * nx;
            float *pr = c->p + row;
            const float *p_ym = pr - nx;
            const float *p_yp = pr + nx;
            const float *p_zm = pr - plane;
            const float *p_zp = pr + plane;
            const float *rr = c->rhs + row;

            uint32_t x = x_start;
            if (x == 0u) {
                mg_rbgs_cell_scalar(c, 0u, y, z, plane);
                x += 2u;
            }
            // Interior NEON loop: processes 4 cells of our color (8 floats) per step.
            // Starts at x >= 1, needs x + 7 < nx -> x + 8 <= nx - 1.
            for (; x + 8u <= nx - 1u; x += 8u) {
                // pr + x - 1: val[0] = {p[x-1], p[x+1], p[x+3], p[x+5]} (left nbrs)
                //             val[1] = {p[x],   p[x+2], p[x+4], p[x+6]} (our cells)
                // pr + x + 1: val[0] = {p[x+1], p[x+3], p[x+5], p[x+7]} (right nbrs)
                float32x4x2_t xm_pair = vld2q_f32(pr + x - 1u);
                float32x4x2_t xp_pair = vld2q_f32(pr + x + 1u);
                float32x4x2_t ym_pair = vld2q_f32(p_ym + x);
                float32x4x2_t yp_pair = vld2q_f32(p_yp + x);
                float32x4x2_t zm_pair = vld2q_f32(p_zm + x);
                float32x4x2_t zp_pair = vld2q_f32(p_zp + x);
                float32x4x2_t r_pair = vld2q_f32(rr + x);
                float32x4_t sum =
                    vaddq_f32(vaddq_f32(xm_pair.val[0], xp_pair.val[0]),
                              vaddq_f32(vaddq_f32(ym_pair.val[0], yp_pair.val[0]),
                                        vaddq_f32(zm_pair.val[0], zp_pair.val[0])));
                float32x4_t res;
                if (ha > 0.0f) {
                    res = vmulq_f32(vfmaq_f32(r_pair.val[0], v_ha, sum), v_inv);
                } else {
                    res = vmulq_f32(vfmaq_f32(sum, v_h2, r_pair.val[0]), v_inv);
                }
                if (z_safe_vst2) {
                    float32x4x2_t out_pair;
                    out_pair.val[0] = res;
                    out_pair.val[1] = xp_pair.val[0];
                    vst2q_f32(pr + x, out_pair);
                } else {
                    float vals[4];
                    vst1q_f32(vals, res);
                    pr[x + 0u] = vals[0];
                    pr[x + 2u] = vals[1];
                    pr[x + 4u] = vals[2];
                    pr[x + 6u] = vals[3];
                }
            }
            for (; x < nx; x += 2u) {
                mg_rbgs_cell_scalar(c, x, y, z, plane);
            }
        }
    }
}

static void mg_rbgs_sweep(float *p, const float *rhs, uint32_t nx, uint32_t ny,
                          uint32_t nz, float h, float helmholtz_a,
                          bm_cfd_bc bc, float dir_ghost, uint32_t iters,
                          uint32_t threads)
{
    const uint64_t cells = (uint64_t)nx * ny * nz;
    const uint32_t parts = cells < 4096u ? 1u : resolve_threads(threads, nz, 1u);
    const uint32_t n_colors =
        (bc == BM_CFD_BC_PERIODIC && ((nx | ny | nz) & 1u) != 0u) ? 3u : 2u;
    mg_rbgs_ctx ctx = {nx,    ny,          nz, 0u,  n_colors, parts,
                       dir_ghost, h * h,   helmholtz_a, bc,  rhs,   p};
    for (uint32_t it = 0u; it < iters; it++) {
        for (uint32_t col = 0u; col < n_colors; col++) {
            ctx.color = col;
            if (parts <= 1u) {
                mg_rbgs_worker(&ctx, 0u);
            } else {
                bm_sme_pool_run(mg_rbgs_worker, &ctx, parts);
            }
        }
    }
}

typedef struct mg_resid_ctx {
    uint32_t nx, ny, nz, parts;
    float dir_ghost;
    float inv_h2;
    bm_cfd_bc bc;
    const float *p;
    const float *rhs;
    float *r;
} mg_resid_ctx;

static void mg_resid_worker(void *vctx, uint32_t part)
{
    const mg_resid_ctx *c = (const mg_resid_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const uint32_t z0 = (uint32_t)(((uint64_t)nz * part) / c->parts);
    const uint32_t z1 = (uint32_t)(((uint64_t)nz * (part + 1u)) / c->parts);
    const size_t plane = (size_t)nx * ny;
    const float inv_h2 = c->inv_h2;
    const float32x4_t v_six = vdupq_n_f32(6.0f);
    const float32x4_t v_ih2 = vdupq_n_f32(inv_h2);

    for (uint32_t z = z0; z < z1; z++) {
        const int z_int = (z > 0u && z + 1u < nz);
        for (uint32_t y = 0u; y < ny; y++) {
            const int y_int = (y > 0u && y + 1u < ny);
            const size_t row = (size_t)z * plane + (size_t)y * nx;
            if (z_int && y_int && nx >= 6u) {
                const float *pr = c->p + row;
                const float *p_ym = pr - nx;
                const float *p_yp = pr + nx;
                const float *p_zm = pr - plane;
                const float *p_zp = pr + plane;
                const float *rr = c->rhs + row;
                float *ro = c->r + row;
                {
                    float s =
                        nbr_load_mg(c->p, plane, nx, ny, nz, -1, (int)y, (int)z,
                                    c->bc, c->dir_ghost) +
                        pr[1] + p_ym[0] + p_yp[0] + p_zm[0] + p_zp[0];
                    ro[0] = rr[0] - (6.0f * pr[0] - s) * inv_h2;
                }
                uint32_t x = 1u;
                for (; x + 4u <= nx - 1u; x += 4u) {
                    float32x4_t pc = vld1q_f32(pr + x);
                    float32x4_t s = vaddq_f32(
                        vaddq_f32(vld1q_f32(pr + x - 1u), vld1q_f32(pr + x + 1u)),
                        vaddq_f32(vaddq_f32(vld1q_f32(p_ym + x),
                                            vld1q_f32(p_yp + x)),
                                  vaddq_f32(vld1q_f32(p_zm + x),
                                            vld1q_f32(p_zp + x))));
                    float32x4_t ap =
                        vmulq_f32(vsubq_f32(vmulq_f32(v_six, pc), s), v_ih2);
                    vst1q_f32(ro + x, vsubq_f32(vld1q_f32(rr + x), ap));
                }
                for (; x < nx; x++) {
                    float s =
                        nbr_load_mg(c->p, plane, nx, ny, nz, (int)x - 1, (int)y,
                                    (int)z, c->bc, c->dir_ghost) +
                        nbr_load_mg(c->p, plane, nx, ny, nz, (int)x + 1, (int)y,
                                    (int)z, c->bc, c->dir_ghost) +
                        p_ym[x] + p_yp[x] + p_zm[x] + p_zp[x];
                    ro[x] = rr[x] - (6.0f * pr[x] - s) * inv_h2;
                }
            } else {
                for (uint32_t x = 0u; x < nx; x++) {
                    const size_t idx = row + x;
                    float s =
                        nbr_load_mg(c->p, plane, nx, ny, nz, (int)x - 1, (int)y,
                                    (int)z, c->bc, c->dir_ghost) +
                        nbr_load_mg(c->p, plane, nx, ny, nz, (int)x + 1, (int)y,
                                    (int)z, c->bc, c->dir_ghost) +
                        nbr_load_mg(c->p, plane, nx, ny, nz, (int)x, (int)y - 1,
                                    (int)z, c->bc, c->dir_ghost) +
                        nbr_load_mg(c->p, plane, nx, ny, nz, (int)x, (int)y + 1,
                                    (int)z, c->bc, c->dir_ghost) +
                        nbr_load_mg(c->p, plane, nx, ny, nz, (int)x, (int)y,
                                    (int)z - 1, c->bc, c->dir_ghost) +
                        nbr_load_mg(c->p, plane, nx, ny, nz, (int)x, (int)y,
                                    (int)z + 1, c->bc, c->dir_ghost);
                    c->r[idx] = c->rhs[idx] - (6.0f * c->p[idx] - s) * inv_h2;
                }
            }
        }
    }
}

typedef struct mg_restrict_ctx {
    uint32_t fnx, fny, fnz;
    uint32_t cnx, cny, cnz, parts;
    const float *r_fine;
    float *rhs_coarse;
} mg_restrict_ctx;

static void mg_restrict_worker(void *vctx, uint32_t part)
{
    const mg_restrict_ctx *c = (const mg_restrict_ctx *)vctx;
    const uint32_t cz0 = (uint32_t)(((uint64_t)c->cnz * part) / c->parts);
    const uint32_t cz1 = (uint32_t)(((uint64_t)c->cnz * (part + 1u)) / c->parts);
    const uint32_t fnx = c->fnx, fny = c->fny;
    const uint32_t cnx = c->cnx, cny = c->cny;
    const size_t fplane = (size_t)fnx * fny;
    const size_t cplane = (size_t)cnx * cny;
    const float32x4_t v_eighth = vdupq_n_f32(0.125f);

    for (uint32_t cz = cz0; cz < cz1; cz++) {
        const size_t fz0 = (size_t)(2u * cz) * fplane;
        const size_t fz1 = fz0 + fplane;
        for (uint32_t cy = 0u; cy < cny; cy++) {
            const size_t fy0 = (size_t)(2u * cy) * fnx;
            const size_t fy1 = fy0 + fnx;
            const float *r00 = c->r_fine + fz0 + fy0;
            const float *r10 = c->r_fine + fz0 + fy1;
            const float *r01 = c->r_fine + fz1 + fy0;
            const float *r11 = c->r_fine + fz1 + fy1;
            float *dst = c->rhs_coarse + (size_t)cz * cplane + (size_t)cy * cnx;
            uint32_t cx = 0u;
            for (; cx + 4u <= cnx; cx += 4u) {
                const uint32_t fx = 2u * cx;
                float32x4x2_t a0 = vld2q_f32(r00 + fx);
                float32x4x2_t a1 = vld2q_f32(r10 + fx);
                float32x4x2_t a2 = vld2q_f32(r01 + fx);
                float32x4x2_t a3 = vld2q_f32(r11 + fx);
                float32x4_t s0 = vaddq_f32(vaddq_f32(a0.val[0], a0.val[1]),
                                           vaddq_f32(a1.val[0], a1.val[1]));
                float32x4_t s1 = vaddq_f32(vaddq_f32(a2.val[0], a2.val[1]),
                                           vaddq_f32(a3.val[0], a3.val[1]));
                vst1q_f32(dst + cx, vmulq_f32(vaddq_f32(s0, s1), v_eighth));
            }
            for (; cx < cnx; cx++) {
                const uint32_t fx = 2u * cx;
                dst[cx] = 0.125f *
                          ((r00[fx] + r00[fx + 1u] + r10[fx] + r10[fx + 1u]) +
                           (r01[fx] + r01[fx + 1u] + r11[fx] + r11[fx + 1u]));
            }
        }
    }
}

typedef struct mg_prolong_ctx {
    uint32_t fnx, fny, fnz;
    uint32_t cnx, cny, cnz, parts;
    float dir_ghost;
    bm_cfd_bc bc;
    const float *e_coarse;
    float *p_fine;
} mg_prolong_ctx;

static void mg_prolong_worker(void *vctx, uint32_t part)
{
    const mg_prolong_ctx *c = (const mg_prolong_ctx *)vctx;
    const uint32_t fz0 = (uint32_t)(((uint64_t)c->fnz * part) / c->parts);
    const uint32_t fz1 = (uint32_t)(((uint64_t)c->fnz * (part + 1u)) / c->parts);
    const uint32_t fnx = c->fnx, fny = c->fny;
    const uint32_t cnx = c->cnx, cny = c->cny, cnz = c->cnz;
    const size_t fplane = (size_t)fnx * fny;
    const size_t cplane = (size_t)cnx * cny;
    const bm_cfd_bc bc = c->bc;
    const float dg = c->dir_ghost;

    for (uint32_t fz = fz0; fz < fz1; fz++) {
        const int cz0 = (int)(fz >> 1);
        const int cz1 = cz0 + ((fz & 1u) ? 1 : -1);
        const int z_in = (cz1 >= 0 && cz1 < (int)cnz);
        for (uint32_t fy = 0u; fy < fny; fy++) {
            const int cy0 = (int)(fy >> 1);
            const int cy1 = cy0 + ((fy & 1u) ? 1 : -1);
            const int y_in = (cy1 >= 0 && cy1 < (int)cny);
            float *prow = c->p_fine + (size_t)fz * fplane + (size_t)fy * fnx;
            for (uint32_t fx = 0u; fx < fnx; fx++) {
                const int cx0 = (int)(fx >> 1);
                const int cx1 = cx0 + ((fx & 1u) ? 1 : -1);
                float v000, v100, v010, v110, v001, v101, v011, v111;
                if (z_in && y_in && cx1 >= 0 && cx1 < (int)cnx) {
                    const size_t z0b = (size_t)cz0 * cplane;
                    const size_t z1b = (size_t)cz1 * cplane;
                    const size_t y0b = (size_t)cy0 * cnx;
                    const size_t y1b = (size_t)cy1 * cnx;
                    v000 = c->e_coarse[z0b + y0b + (size_t)cx0];
                    v100 = c->e_coarse[z0b + y0b + (size_t)cx1];
                    v010 = c->e_coarse[z0b + y1b + (size_t)cx0];
                    v110 = c->e_coarse[z0b + y1b + (size_t)cx1];
                    v001 = c->e_coarse[z1b + y0b + (size_t)cx0];
                    v101 = c->e_coarse[z1b + y0b + (size_t)cx1];
                    v011 = c->e_coarse[z1b + y1b + (size_t)cx0];
                    v111 = c->e_coarse[z1b + y1b + (size_t)cx1];
                } else {
                    v000 = nbr_load_mg(c->e_coarse, cplane, cnx, cny, cnz, cx0, cy0, cz0, bc, dg);
                    v100 = nbr_load_mg(c->e_coarse, cplane, cnx, cny, cnz, cx1, cy0, cz0, bc, dg);
                    v010 = nbr_load_mg(c->e_coarse, cplane, cnx, cny, cnz, cx0, cy1, cz0, bc, dg);
                    v110 = nbr_load_mg(c->e_coarse, cplane, cnx, cny, cnz, cx1, cy1, cz0, bc, dg);
                    v001 = nbr_load_mg(c->e_coarse, cplane, cnx, cny, cnz, cx0, cy0, cz1, bc, dg);
                    v101 = nbr_load_mg(c->e_coarse, cplane, cnx, cny, cnz, cx1, cy0, cz1, bc, dg);
                    v011 = nbr_load_mg(c->e_coarse, cplane, cnx, cny, cnz, cx0, cy1, cz1, bc, dg);
                    v111 = nbr_load_mg(c->e_coarse, cplane, cnx, cny, cnz, cx1, cy1, cz1, bc, dg);
                }
                const float c00 = 0.75f * v000 + 0.25f * v100;
                const float c10 = 0.75f * v010 + 0.25f * v110;
                const float c01 = 0.75f * v001 + 0.25f * v101;
                const float c11 = 0.75f * v011 + 0.25f * v111;
                const float c0 = 0.75f * c00 + 0.25f * c10;
                const float c1 = 0.75f * c01 + 0.25f * c11;
                prow[fx] += 0.75f * c0 + 0.25f * c1;
            }
        }
    }
}

bm_status bm_cpu_cfd_poisson_mg_f32(const bm_cfd_poisson_desc *desc,
                                    const float *rhs, float *p_io,
                                    const bm_cfd_params *params)
{
    bm_status st = bm_cfd_poisson_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (rhs == NULL || p_io == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n0 = (size_t)desc->nx * desc->ny * desc->nz;
    if (ranges_overlap(p_io, n0 * sizeof(float), rhs, n0 * sizeof(float))) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params ? params->threads : 0u;
    const uint32_t n_levels = bm_cfd_mg_level_count(desc->nx, desc->ny, desc->nz);

    uint32_t lnx[BM_CFD_MG_MAX_LEVELS];
    uint32_t lny[BM_CFD_MG_MAX_LEVELS];
    uint32_t lnz[BM_CFD_MG_MAX_LEVELS];
    float lh[BM_CFD_MG_MAX_LEVELS];
    size_t ln[BM_CFD_MG_MAX_LEVELS];

    lnx[0] = desc->nx;
    lny[0] = desc->ny;
    lnz[0] = desc->nz;
    lh[0] = desc->h;
    ln[0] = n0;
    size_t coarse_floats = 0u;
    for (uint32_t l = 1u; l < n_levels; l++) {
        lnx[l] = lnx[l - 1u] >> 1;
        lny[l] = lny[l - 1u] >> 1;
        lnz[l] = lnz[l - 1u] >> 1;
        lh[l] = lh[l - 1u] * 2.0f;
        ln[l] = (size_t)lnx[l] * lny[l] * lnz[l];
        coarse_floats += 2u * ln[l];
    }

    if (n_levels == 1u) {
        for (uint32_t v = 0u; v < desc->n_vcycles; v++) {
            mg_rbgs_sweep(p_io, rhs, lnx[0], lny[0], lnz[0], lh[0], 0.0f,
                          desc->bc, 0.0f, desc->coarse_iters, threads);
        }
        return BM_OK;
    }

    const size_t total_bytes = (n0 + coarse_floats) * sizeof(float);
    int slot = -1;
    float *scratch = (float *)cfd_scratch_borrow(total_bytes, &slot);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }

    float *r_tmp = scratch;
    float *lp[BM_CFD_MG_MAX_LEVELS];
    const float *lrhs[BM_CFD_MG_MAX_LEVELS];
    float *lrhs_mut[BM_CFD_MG_MAX_LEVELS];
    lp[0] = p_io;
    lrhs[0] = rhs;
    lrhs_mut[0] = NULL;
    float *cur = scratch + n0;
    for (uint32_t l = 1u; l < n_levels; l++) {
        lp[l] = cur;
        cur += ln[l];
        lrhs_mut[l] = cur;
        lrhs[l] = cur;
        cur += ln[l];
    }

    for (uint32_t v = 0u; v < desc->n_vcycles; v++) {
        for (uint32_t l = 0u; l + 1u < n_levels; l++) {
            const float dg = mg_dir_ghost(desc->bc, l);
            if (desc->nu_pre > 0u) {
                mg_rbgs_sweep(lp[l], lrhs[l], lnx[l], lny[l], lnz[l], lh[l],
                              0.0f, desc->bc, dg, desc->nu_pre, threads);
            }
            {
                const uint32_t rparts =
                    ln[l] < 4096u ? 1u : resolve_threads(threads, lnz[l], 1u);
                mg_resid_ctx rc = {lnx[l],
                                   lny[l],
                                   lnz[l],
                                   rparts,
                                   dg,
                                   1.0f / (lh[l] * lh[l]),
                                   desc->bc,
                                   lp[l],
                                   lrhs[l],
                                   r_tmp};
                if (rparts <= 1u) {
                    mg_resid_worker(&rc, 0u);
                } else {
                    bm_sme_pool_run(mg_resid_worker, &rc, rparts);
                }
            }
            {
                const uint32_t cparts =
                    ln[l + 1u] < 2048u
                        ? 1u
                        : resolve_threads(threads, lnz[l + 1u], 1u);
                mg_restrict_ctx rsc = {lnx[l],      lny[l],      lnz[l],
                                       lnx[l + 1u], lny[l + 1u], lnz[l + 1u],
                                       cparts,      r_tmp,       lrhs_mut[l + 1u]};
                if (cparts <= 1u) {
                    mg_restrict_worker(&rsc, 0u);
                } else {
                    bm_sme_pool_run(mg_restrict_worker, &rsc, cparts);
                }
            }
            memset(lp[l + 1u], 0, ln[l + 1u] * sizeof(float));
        }

        const uint32_t bot = n_levels - 1u;
        const float bot_dg = mg_dir_ghost(desc->bc, bot);
        mg_rbgs_sweep(lp[bot], lrhs[bot], lnx[bot], lny[bot], lnz[bot], lh[bot],
                      0.0f, desc->bc, bot_dg, desc->coarse_iters, threads);

        for (uint32_t l = n_levels - 1u; l > 0u; l--) {
            const uint32_t f = l - 1u;
            const float l_dg = mg_dir_ghost(desc->bc, l);
            const float f_dg = mg_dir_ghost(desc->bc, f);
            {
                const uint32_t pparts =
                    ln[f] < 4096u ? 1u : resolve_threads(threads, lnz[f], 1u);
                mg_prolong_ctx pc = {lnx[f], lny[f], lnz[f], lnx[l], lny[l],
                                     lnz[l], pparts, l_dg,   desc->bc, lp[l],
                                     lp[f]};
                if (pparts <= 1u) {
                    mg_prolong_worker(&pc, 0u);
                } else {
                    bm_sme_pool_run(mg_prolong_worker, &pc, pparts);
                }
            }
            if (desc->nu_post > 0u) {
                mg_rbgs_sweep(lp[f], lrhs[f], lnx[f], lny[f], lnz[f], lh[f],
                              0.0f, desc->bc, f_dg, desc->nu_post, threads);
            }
        }
    }

    cfd_scratch_release(slot, scratch);
    return BM_OK;
}

// ===========================================================================
// 4. 3D Divergence, Pressure-Gradient Projection, & Full Navier-Stokes Step
// ===========================================================================

static inline int bc_axis_idx(int idx, uint32_t dim, bm_cfd_bc bc)
{
    if (idx >= 0 && idx < (int)dim) {
        return idx;
    }
    if (bc == BM_CFD_BC_DIRICHLET) {
        return -1;
    }
    if (bc == BM_CFD_BC_NEUMANN) {
        return idx < 0 ? 0 : (int)dim - 1;
    }
    return idx < 0 ? (idx + (int)dim) : (idx - (int)dim);
}

typedef struct div_ctx {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end, parts;
    float coef;
    bm_cfd_bc bc;
    const float *u;
    float *div_out;
} div_ctx;

static void divergence_worker(void *vctx, uint32_t part)
{
    const div_ctx *c = (const div_ctx *)vctx;
    const uint32_t nz_span = c->z_end - c->z_start;
    const uint32_t z0 = c->z_start + (uint32_t)(((uint64_t)nz_span * part) /
                                                c->parts);
    const uint32_t z1 = c->z_start + (uint32_t)(((uint64_t)nz_span *
                                                 (part + 1u)) /
                                                c->parts);
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t n_cells = plane * nz;
    const float *ux = c->u;
    const float *uy = c->u + n_cells;
    const float *uz = c->u + 2u * n_cells;
    const float coef = c->coef;
    const float32x4_t v_coef = vdupq_n_f32(coef);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const bm_cfd_bc bc = c->bc;

    for (uint32_t z = z0; z < z1; z++) {
        const int zm = bc_axis_idx((int)z - 1, nz, bc);
        const int zp = bc_axis_idx((int)z + 1, nz, bc);
        const size_t zb = (size_t)z * plane;
        for (uint32_t y = 0u; y < ny; y++) {
            const int ym = bc_axis_idx((int)y - 1, ny, bc);
            const int yp = bc_axis_idx((int)y + 1, ny, bc);
            const size_t row = zb + (size_t)y * nx;
            const float *ux_r = ux + row;
            const float *uy_m = ym >= 0 ? (uy + zb + (size_t)ym * nx) : NULL;
            const float *uy_p = yp >= 0 ? (uy + zb + (size_t)yp * nx) : NULL;
            const float *uz_m =
                zm >= 0 ? (uz + (size_t)zm * plane + (size_t)y * nx) : NULL;
            const float *uz_p =
                zp >= 0 ? (uz + (size_t)zp * plane + (size_t)y * nx) : NULL;
            float *out = c->div_out + row;

            // x = 0
            {
                const int xm = bc_axis_idx(-1, nx, bc);
                const int xp = bc_axis_idx(1, nx, bc);
                float dx = (xp >= 0 ? ux_r[xp] : 0.0f) -
                           (xm >= 0 ? ux_r[xm] : 0.0f);
                float dy = (uy_p ? uy_p[0] : 0.0f) - (uy_m ? uy_m[0] : 0.0f);
                float dz = (uz_p ? uz_p[0] : 0.0f) - (uz_m ? uz_m[0] : 0.0f);
                out[0] = coef * (dx + dy + dz);
            }
            if (nx == 1u) {
                continue;
            }
            uint32_t x = 1u;
            if (uy_p != NULL && uy_m != NULL && uz_p != NULL && uz_m != NULL) {
                for (; x + 8u <= nx - 1u; x += 8u) {
                    float32x4_t dx0 = vsubq_f32(vld1q_f32(ux_r + x + 1u),
                                                vld1q_f32(ux_r + x - 1u));
                    float32x4_t dy0 = vsubq_f32(vld1q_f32(uy_p + x),
                                                vld1q_f32(uy_m + x));
                    float32x4_t dz0 = vsubq_f32(vld1q_f32(uz_p + x),
                                                vld1q_f32(uz_m + x));
                    vst1q_f32(out + x,
                              vmulq_f32(v_coef,
                                        vaddq_f32(vaddq_f32(dx0, dy0), dz0)));

                    float32x4_t dx1 = vsubq_f32(vld1q_f32(ux_r + x + 5u),
                                                vld1q_f32(ux_r + x + 3u));
                    float32x4_t dy1 = vsubq_f32(vld1q_f32(uy_p + x + 4u),
                                                vld1q_f32(uy_m + x + 4u));
                    float32x4_t dz1 = vsubq_f32(vld1q_f32(uz_p + x + 4u),
                                                vld1q_f32(uz_m + x + 4u));
                    vst1q_f32(out + x + 4u,
                              vmulq_f32(v_coef,
                                        vaddq_f32(vaddq_f32(dx1, dy1), dz1)));
                }
            }
            for (; x + 4u <= nx - 1u; x += 4u) {
                float32x4_t dx =
                    vsubq_f32(vld1q_f32(ux_r + x + 1u), vld1q_f32(ux_r + x - 1u));
                float32x4_t dy = vsubq_f32(uy_p ? vld1q_f32(uy_p + x) : v_zero,
                                           uy_m ? vld1q_f32(uy_m + x) : v_zero);
                float32x4_t dz = vsubq_f32(uz_p ? vld1q_f32(uz_p + x) : v_zero,
                                           uz_m ? vld1q_f32(uz_m + x) : v_zero);
                vst1q_f32(out + x,
                          vmulq_f32(v_coef, vaddq_f32(vaddq_f32(dx, dy), dz)));
            }
            for (; x < nx - 1u; x++) {
                float dx = ux_r[x + 1u] - ux_r[x - 1u];
                float dy = (uy_p ? uy_p[x] : 0.0f) - (uy_m ? uy_m[x] : 0.0f);
                float dz = (uz_p ? uz_p[x] : 0.0f) - (uz_m ? uz_m[x] : 0.0f);
                out[x] = coef * (dx + dy + dz);
            }
            // x = nx - 1
            {
                const uint32_t xl = nx - 1u;
                const int xm = bc_axis_idx((int)xl - 1, nx, bc);
                const int xp = bc_axis_idx((int)xl + 1, nx, bc);
                float dx = (xp >= 0 ? ux_r[xp] : 0.0f) -
                           (xm >= 0 ? ux_r[xm] : 0.0f);
                float dy = (uy_p ? uy_p[xl] : 0.0f) - (uy_m ? uy_m[xl] : 0.0f);
                float dz = (uz_p ? uz_p[xl] : 0.0f) - (uz_m ? uz_m[xl] : 0.0f);
                out[xl] = coef * (dx + dy + dz);
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_divergence_zrange(const bm_cfd_proj_desc *desc, const float *u,
                             float *div_out, uint32_t z_start, uint32_t z_end,
                             uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    const uint32_t nz_span = z_end - z_start;
    const uint64_t cells = (uint64_t)desc->nx * desc->ny * nz_span;
    const uint32_t parts = resolve_threads(threads, nz_span, 1u);
    const uint32_t eff = cells < 4096u ? 1u : parts;
    div_ctx ctx = {desc->nx,
                   desc->ny,
                   desc->nz,
                   z_start,
                   z_end,
                   eff,
                   desc->scale / (2.0f * desc->h),
                   desc->bc,
                   u,
                   div_out};
    if (eff <= 1u) {
        divergence_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(divergence_worker, &ctx, eff);
    }
    return BM_OK;
}

bm_status bm_cpu_cfd_divergence_f32(const bm_cfd_proj_desc *desc,
                                    const float *u, float *div_out,
                                    const bm_cfd_params *params)
{
    bm_status st = bm_cfd_proj_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (u == NULL || div_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n_cells = (size_t)desc->nx * desc->ny * desc->nz;
    if (ranges_overlap(div_out, n_cells * sizeof(float), u,
                       n_cells * 3u * sizeof(float))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_cfd_divergence_zrange(desc, u, div_out, 0u, desc->nz,
                                        params ? params->threads : 0u);
}

typedef struct project_ctx {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end, parts;
    float coef;
    bm_cfd_bc bc;
    const float *u_in;
    const float *p;
    float *u_out;
} project_ctx;

static void project_worker(void *vctx, uint32_t part)
{
    const project_ctx *c = (const project_ctx *)vctx;
    const uint32_t nz_span = c->z_end - c->z_start;
    const uint32_t z0 = c->z_start + (uint32_t)(((uint64_t)nz_span * part) /
                                                c->parts);
    const uint32_t z1 = c->z_start + (uint32_t)(((uint64_t)nz_span *
                                                 (part + 1u)) /
                                                c->parts);
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t n_cells = plane * nz;
    const float *ux_i = c->u_in;
    const float *uy_i = c->u_in + n_cells;
    const float *uz_i = c->u_in + 2u * n_cells;
    float *ux_o = c->u_out;
    float *uy_o = c->u_out + n_cells;
    float *uz_o = c->u_out + 2u * n_cells;
    const float coef = c->coef;
    const float32x4_t v_coef = vdupq_n_f32(coef);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const bm_cfd_bc bc = c->bc;

    for (uint32_t z = z0; z < z1; z++) {
        const int zm = bc_axis_idx((int)z - 1, nz, bc);
        const int zp = bc_axis_idx((int)z + 1, nz, bc);
        const size_t zb = (size_t)z * plane;
        for (uint32_t y = 0u; y < ny; y++) {
            const int ym = bc_axis_idx((int)y - 1, ny, bc);
            const int yp = bc_axis_idx((int)y + 1, ny, bc);
            const size_t row = zb + (size_t)y * nx;
            const float *pr = c->p + row;
            const float *p_ym = ym >= 0 ? (c->p + zb + (size_t)ym * nx) : NULL;
            const float *p_yp = yp >= 0 ? (c->p + zb + (size_t)yp * nx) : NULL;
            const float *p_zm =
                zm >= 0 ? (c->p + (size_t)zm * plane + (size_t)y * nx) : NULL;
            const float *p_zp =
                zp >= 0 ? (c->p + (size_t)zp * plane + (size_t)y * nx) : NULL;
            const float *ix = ux_i + row, *iy = uy_i + row, *iz = uz_i + row;
            float *ox = ux_o + row, *oy = uy_o + row, *oz = uz_o + row;

            // x = 0
            {
                const int xm = bc_axis_idx(-1, nx, bc);
                const int xp = bc_axis_idx(1, nx, bc);
                float gx = (xp >= 0 ? pr[xp] : 0.0f) -
                           (xm >= 0 ? pr[xm] : 0.0f);
                float gy = (p_yp ? p_yp[0] : 0.0f) - (p_ym ? p_ym[0] : 0.0f);
                float gz = (p_zp ? p_zp[0] : 0.0f) - (p_zm ? p_zm[0] : 0.0f);
                ox[0] = fmaf(-coef, gx, ix[0]);
                oy[0] = fmaf(-coef, gy, iy[0]);
                oz[0] = fmaf(-coef, gz, iz[0]);
            }
            if (nx == 1u) {
                continue;
            }
            uint32_t x = 1u;
            if (p_yp != NULL && p_ym != NULL && p_zp != NULL && p_zm != NULL) {
                for (; x + 8u <= nx - 1u; x += 8u) {
                    float32x4_t gx0 = vsubq_f32(vld1q_f32(pr + x + 1u),
                                                vld1q_f32(pr + x - 1u));
                    float32x4_t gy0 = vsubq_f32(vld1q_f32(p_yp + x),
                                                vld1q_f32(p_ym + x));
                    float32x4_t gz0 = vsubq_f32(vld1q_f32(p_zp + x),
                                                vld1q_f32(p_zm + x));
                    vst1q_f32(ox + x, vfmsq_f32(vld1q_f32(ix + x), v_coef, gx0));
                    vst1q_f32(oy + x, vfmsq_f32(vld1q_f32(iy + x), v_coef, gy0));
                    vst1q_f32(oz + x, vfmsq_f32(vld1q_f32(iz + x), v_coef, gz0));

                    float32x4_t gx1 = vsubq_f32(vld1q_f32(pr + x + 5u),
                                                vld1q_f32(pr + x + 3u));
                    float32x4_t gy1 = vsubq_f32(vld1q_f32(p_yp + x + 4u),
                                                vld1q_f32(p_ym + x + 4u));
                    float32x4_t gz1 = vsubq_f32(vld1q_f32(p_zp + x + 4u),
                                                vld1q_f32(p_zm + x + 4u));
                    vst1q_f32(ox + x + 4u,
                              vfmsq_f32(vld1q_f32(ix + x + 4u), v_coef, gx1));
                    vst1q_f32(oy + x + 4u,
                              vfmsq_f32(vld1q_f32(iy + x + 4u), v_coef, gy1));
                    vst1q_f32(oz + x + 4u,
                              vfmsq_f32(vld1q_f32(iz + x + 4u), v_coef, gz1));
                }
            }
            for (; x + 4u <= nx - 1u; x += 4u) {
                float32x4_t gx =
                    vsubq_f32(vld1q_f32(pr + x + 1u), vld1q_f32(pr + x - 1u));
                float32x4_t gy = vsubq_f32(p_yp ? vld1q_f32(p_yp + x) : v_zero,
                                           p_ym ? vld1q_f32(p_ym + x) : v_zero);
                float32x4_t gz = vsubq_f32(p_zp ? vld1q_f32(p_zp + x) : v_zero,
                                           p_zm ? vld1q_f32(p_zm + x) : v_zero);
                vst1q_f32(ox + x, vfmsq_f32(vld1q_f32(ix + x), v_coef, gx));
                vst1q_f32(oy + x, vfmsq_f32(vld1q_f32(iy + x), v_coef, gy));
                vst1q_f32(oz + x, vfmsq_f32(vld1q_f32(iz + x), v_coef, gz));
            }
            for (; x < nx - 1u; x++) {
                float gx = pr[x + 1u] - pr[x - 1u];
                float gy = (p_yp ? p_yp[x] : 0.0f) - (p_ym ? p_ym[x] : 0.0f);
                float gz = (p_zp ? p_zp[x] : 0.0f) - (p_zm ? p_zm[x] : 0.0f);
                ox[x] = fmaf(-coef, gx, ix[x]);
                oy[x] = fmaf(-coef, gy, iy[x]);
                oz[x] = fmaf(-coef, gz, iz[x]);
            }
            // x = nx - 1
            {
                const uint32_t xl = nx - 1u;
                const int xm = bc_axis_idx((int)xl - 1, nx, bc);
                const int xp = bc_axis_idx((int)xl + 1, nx, bc);
                float gx = (xp >= 0 ? pr[xp] : 0.0f) -
                           (xm >= 0 ? pr[xm] : 0.0f);
                float gy = (p_yp ? p_yp[xl] : 0.0f) - (p_ym ? p_ym[xl] : 0.0f);
                float gz = (p_zp ? p_zp[xl] : 0.0f) - (p_zm ? p_zm[xl] : 0.0f);
                ox[xl] = fmaf(-coef, gx, ix[xl]);
                oy[xl] = fmaf(-coef, gy, iy[xl]);
                oz[xl] = fmaf(-coef, gz, iz[xl]);
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_project_zrange(const bm_cfd_proj_desc *desc, const float *u_in,
                          const float *p, float *u_out, uint32_t z_start,
                          uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    const uint32_t nz_span = z_end - z_start;
    const uint64_t cells = (uint64_t)desc->nx * desc->ny * nz_span;
    const uint32_t parts = resolve_threads(threads, nz_span, 1u);
    const uint32_t eff = cells < 4096u ? 1u : parts;
    project_ctx ctx = {desc->nx,
                       desc->ny,
                       desc->nz,
                       z_start,
                       z_end,
                       eff,
                       desc->scale / (2.0f * desc->h),
                       desc->bc,
                       u_in,
                       p,
                       u_out};
    if (eff <= 1u) {
        project_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(project_worker, &ctx, eff);
    }
    return BM_OK;
}

bm_status bm_cpu_cfd_project_f32(const bm_cfd_proj_desc *desc,
                                 const float *u_in, const float *p,
                                 float *u_out, const bm_cfd_params *params)
{
    bm_status st = bm_cfd_proj_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (u_in == NULL || p == NULL || u_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n_cells = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t u_bytes = n_cells * 3u * sizeof(float);
    const size_t p_bytes = n_cells * sizeof(float);
    if (ranges_partial_overlap(u_out, u_bytes, u_in, u_bytes) ||
        ranges_overlap(u_out, u_bytes, p, p_bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_cfd_project_zrange(desc, u_in, p, u_out, 0u, desc->nz,
                                     params ? params->threads : 0u);
}

bm_status bm_cpu_cfd_ns_step_f32(const bm_cfd_ns_desc *desc, const float *u_in,
                                 float *u_out, float *p_io,
                                 const bm_cfd_params *params)
{
    bm_status st = bm_cfd_ns_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (u_in == NULL || u_out == NULL || p_io == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n_cells = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t u_bytes = n_cells * 3u * sizeof(float);
    const size_t p_bytes = n_cells * sizeof(float);
    if (ranges_partial_overlap(u_out, u_bytes, u_in, u_bytes) ||
        ranges_overlap(p_io, p_bytes, u_in, u_bytes) ||
        ranges_overlap(p_io, p_bytes, u_out, u_bytes)) {
        return BM_ERR_ARG;
    }

    const int do_diff = (desc->nu > 0.0f && desc->diffuse_iters > 0u);
    // Scratch: u_star[3*N] + rhs[N] + optional diff_rhs[N]
    const size_t need_floats = n_cells * (do_diff ? 5u : 4u);
    int slot = -1;
    float *scratch = (float *)cfd_scratch_borrow(need_floats * sizeof(float), &slot);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }
    float *u_star = scratch;
    float *rhs = scratch + 3u * n_cells;
    float *diff_rhs = do_diff ? (scratch + 4u * n_cells) : NULL;

    // 1. Velocity self-advection u_in -> u_star
    bm_cfd_advect_desc ad = {desc->nx, desc->ny, desc->nz, 3u,
                             desc->dt, desc->h,  desc->advect_method, desc->bc};
    st = bm_cpu_cfd_advect_f32(&ad, u_in, u_in, u_star, params);
    if (st != BM_OK) {
        cfd_scratch_release(slot, scratch);
        return st;
    }

    // 2. Optional implicit backward-Euler viscous diffusion
    if (do_diff) {
        const float ha = (desc->dt * desc->nu) / (desc->h * desc->h);
        const uint32_t threads = params ? params->threads : 0u;
        for (uint32_t ch = 0u; ch < 3u; ch++) {
            float *uc = u_star + (size_t)ch * n_cells;
            memcpy(diff_rhs, uc, n_cells * sizeof(float));
            mg_rbgs_sweep(uc, diff_rhs, desc->nx, desc->ny, desc->nz, desc->h,
                          ha, desc->bc, 0.0f, desc->diffuse_iters, threads);
        }
    }

    // 3. Divergence RHS = (-1 / dt) * div(u_star)
    bm_cfd_proj_desc dd = {desc->nx, desc->ny, desc->nz,
                           desc->h,  -1.0f / desc->dt, desc->bc};
    st = bm_cpu_cfd_divergence_f32(&dd, u_star, rhs, params);
    if (st != BM_OK) {
        cfd_scratch_release(slot, scratch);
        return st;
    }

    // 4. Multigrid V-Cycle Pressure Poisson (-Delta_h p = rhs)
    if (desc->warm_start == 0u) {
        memset(p_io, 0, p_bytes);
    }
    bm_cfd_poisson_desc pd = {desc->nx,          desc->ny,     desc->nz,
                              desc->h,           desc->bc,     desc->n_vcycles,
                              desc->nu_pre,      desc->nu_post,
                              desc->coarse_iters};
    st = bm_cpu_cfd_poisson_mg_f32(&pd, rhs, p_io, params);
    if (st != BM_OK) {
        cfd_scratch_release(slot, scratch);
        return st;
    }

    // 5. Pressure gradient projection u_out = u_star - dt * grad(p)
    bm_cfd_proj_desc prd = {desc->nx, desc->ny, desc->nz,
                            desc->h,  desc->dt, desc->bc};
    st = bm_cpu_cfd_project_f32(&prd, u_star, p_io, u_out, params);
    cfd_scratch_release(slot, scratch);
    return st;
}
