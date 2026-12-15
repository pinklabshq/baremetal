// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/nbody.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define NBODY_PI 3.14159265358979323846264338327950288
#define NBODY_MAX_BYTES ((size_t)4u << 30)
#define NBODY_CPU_SCRATCH_SLOTS 4u
#define NBODY_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define NBODY_MAX_CELLS 524288u

static pthread_once_t g_p_cores_once = PTHREAD_ONCE_INIT;
static uint32_t g_cached_p_cores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_NBODY_MAX_THREADS) {
        cores = BM_NBODY_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_cached_p_cores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&g_p_cores_once, detect_p_cores);
    return g_cached_p_cores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? get_p_cores() : requested;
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
// 4-slot mutex-protected CPU scratch cache (<= 32 MiB/slot, destructor cleanup)
// ---------------------------------------------------------------------------

typedef struct nbody_cpu_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} nbody_cpu_scratch_slot;

static pthread_mutex_t g_nbody_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static nbody_cpu_scratch_slot g_nbody_scratch[NBODY_CPU_SCRATCH_SLOTS];

static void *cpu_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= NBODY_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_nbody_scratch_lock);
        for (uint32_t i = 0u; i < NBODY_CPU_SCRATCH_SLOTS; i++) {
            if (!g_nbody_scratch[i].in_use) {
                if (g_nbody_scratch[i].cap < bytes) {
                    size_t new_cap = bytes < 262144u ? 262144u : bytes;
                    void *np = realloc(g_nbody_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_nbody_scratch_lock);
                        return NULL;
                    }
                    g_nbody_scratch[i].ptr = np;
                    g_nbody_scratch[i].cap = new_cap;
                }
                g_nbody_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_nbody_scratch[i].ptr;
                pthread_mutex_unlock(&g_nbody_scratch_lock);
                return res;
            }
        }
        pthread_mutex_unlock(&g_nbody_scratch_lock);
    }
    return malloc(bytes);
}

static void cpu_scratch_release(int slot, void *ptr)
{
    if (slot >= 0 && (uint32_t)slot < NBODY_CPU_SCRATCH_SLOTS) {
        pthread_mutex_lock(&g_nbody_scratch_lock);
        g_nbody_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_nbody_scratch_lock);
        return;
    }
    free(ptr);
}

__attribute__((destructor)) static void nbody_cpu_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_nbody_scratch_lock);
    for (uint32_t i = 0u; i < NBODY_CPU_SCRATCH_SLOTS; i++) {
        free(g_nbody_scratch[i].ptr);
        g_nbody_scratch[i].ptr = NULL;
        g_nbody_scratch[i].cap = 0u;
        g_nbody_scratch[i].in_use = 0;
    }
    pthread_mutex_unlock(&g_nbody_scratch_lock);
}

static inline size_t align64(size_t v)
{
    return (v + 63u) & ~(size_t)63u;
}

static int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                        size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    return ua < ub + b_bytes && ub < ua + a_bytes;
}

static int ptrs_partial_overlap(const void *a, size_t a_bytes, const void *b,
                                size_t b_bytes)
{
    if (a == b) {
        return 0;
    }
    return ptrs_overlap(a, a_bytes, b, b_bytes);
}

// ---------------------------------------------------------------------------
// Shared Cell-Grid Dimension & Descriptor Validation Helpers
// ---------------------------------------------------------------------------

__attribute__((visibility("hidden"))) void
bm_nbody_lj_grid_dims(float lx, float ly, float lz, float min_h, uint32_t n,
                      uint32_t *nx_out, uint32_t *ny_out, uint32_t *nz_out)
{
    double h = (double)min_h;
    uint32_t nx = (h > 0.0 && (double)lx >= h)
                      ? (uint32_t)floor((double)lx / h)
                      : 1u;
    uint32_t ny = (h > 0.0 && (double)ly >= h)
                      ? (uint32_t)floor((double)ly / h)
                      : 1u;
    uint32_t nz = (h > 0.0 && (double)lz >= h)
                      ? (uint32_t)floor((double)lz / h)
                      : 1u;
    if (nx < 1u) nx = 1u;
    if (ny < 1u) ny = 1u;
    if (nz < 1u) nz = 1u;

    uint64_t cap = (uint64_t)n * 4u;
    if (cap < 4096u) cap = 4096u;
    if (cap > NBODY_MAX_CELLS) cap = NBODY_MAX_CELLS;

    while ((uint64_t)nx * (uint64_t)ny * (uint64_t)nz > cap) {
        if (nx >= ny && nx >= nz && nx > 1u) {
            nx = (nx + 1u) / 2u;
        } else if (ny >= nz && ny > 1u) {
            ny = (ny + 1u) / 2u;
        } else if (nz > 1u) {
            nz = (nz + 1u) / 2u;
        } else {
            break;
        }
    }
    *nx_out = nx;
    *ny_out = ny;
    *nz_out = nz;
}

static inline float effective_lj_rcut(const bm_nbody_lj_desc *d)
{
    return d->r_cut == 0.0f ? (2.5f * d->sigma) : d->r_cut;
}

static inline float wrap_coord_f32(float x, float L)
{
    float w = x - L * floorf(x / L);
    if (w >= L || w < 0.0f) {
        w = 0.0f;
    }
    return w;
}

static inline uint32_t coord_to_cell(float w, float inv_L, uint32_t nc)
{
    int c = (int)floorf(w * inv_L * (float)nc);
    if (c < 0) return 0u;
    if ((uint32_t)c >= nc) return nc - 1u;
    return (uint32_t)c;
}

bm_status bm_nbody_direct_desc_check(const bm_nbody_direct_desc *desc)
{
    if (desc == NULL || desc->n == 0u || !isfinite(desc->G) ||
        !isfinite(desc->eps) || desc->eps <= 0.0 ||
        desc->compute_potential > 1u) {
        return BM_ERR_ARG;
    }
    if ((size_t)desc->n > NBODY_MAX_BYTES / sizeof(bm_nbody_vec4d)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_nbody_verlet_desc_check(const bm_nbody_verlet_desc *desc)
{
    if (desc == NULL || desc->n == 0u || desc->n_steps == 0u ||
        !isfinite(desc->G) || !isfinite(desc->eps) || desc->eps <= 0.0 ||
        !isfinite(desc->dt) || desc->dt == 0.0 ||
        desc->compute_potential > 1u) {
        return BM_ERR_ARG;
    }
    if ((size_t)desc->n > NBODY_MAX_BYTES / sizeof(bm_nbody_vec4d)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_nbody_lj_desc_check(const bm_nbody_lj_desc *desc)
{
    if (desc == NULL || desc->n == 0u || !isfinite(desc->lx) ||
        !isfinite(desc->ly) || !isfinite(desc->lz) || desc->lx <= 0.0f ||
        desc->ly <= 0.0f || desc->lz <= 0.0f || !isfinite(desc->sigma) ||
        desc->sigma <= 0.0f || !isfinite(desc->eps) || desc->eps < 0.0f ||
        !isfinite(desc->r_cut) || desc->r_cut < 0.0f ||
        desc->shift_mode < BM_NBODY_LJ_SHIFT_NONE ||
        desc->shift_mode > BM_NBODY_LJ_SHIFT_FORCE) {
        return BM_ERR_ARG;
    }
    float rc = effective_lj_rcut(desc);
    if (!isfinite(rc) || rc <= 0.0f) {
        return BM_ERR_ARG;
    }
    if (desc->lx < 2.0f * rc || desc->ly < 2.0f * rc || desc->lz < 2.0f * rc) {
        return BM_ERR_ARG;
    }
    if ((size_t)desc->n > NBODY_MAX_BYTES / sizeof(bm_nbody_vec4f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_nbody_lj_verlet_desc_check(const bm_nbody_lj_verlet_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_lj_desc_check(&desc->lj);
    if (st != BM_OK) {
        return st;
    }
    if (desc->n_steps == 0u || !isfinite(desc->dt) || desc->dt == 0.0f ||
        !isfinite(desc->skin) || desc->skin < 0.0f) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_nbody_kde_desc_check(const bm_nbody_kde_desc *desc)
{
    if (desc == NULL || desc->n == 0u || !isfinite(desc->h) ||
        desc->h <= 0.0f || desc->kernel < BM_NBODY_KDE_GAUSSIAN ||
        desc->kernel > BM_NBODY_KDE_SPH_CUBIC || !isfinite(desc->lx) ||
        !isfinite(desc->ly) || !isfinite(desc->lz) || desc->lx < 0.0f ||
        desc->ly < 0.0f || desc->lz < 0.0f) {
        return BM_ERR_ARG;
    }
    int any_l = (desc->lx > 0.0f || desc->ly > 0.0f || desc->lz > 0.0f);
    int all_l = (desc->lx > 0.0f && desc->ly > 0.0f && desc->lz > 0.0f);
    if (any_l && !all_l) {
        return BM_ERR_ARG;
    }
    if (all_l) {
        if (desc->kernel == BM_NBODY_KDE_GAUSSIAN) {
            return BM_ERR_ARG;
        }
        float rc = (desc->kernel == BM_NBODY_KDE_EPANECHNIKOV)
                       ? desc->h
                       : (2.0f * desc->h);
        if (desc->lx < 2.0f * rc || desc->ly < 2.0f * rc ||
            desc->lz < 2.0f * rc) {
            return BM_ERR_ARG;
        }
    }
    if ((size_t)desc->n > NBODY_MAX_BYTES / sizeof(bm_nbody_vec4f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Normal-Mode ARM64 NEON Math Helpers (<= 1-2 ULP, Zero Streaming SVE)
// ---------------------------------------------------------------------------

static inline float32x4_t neon_rsqrt_f32(float32x4_t x)
{
    float32x4_t r = vrsqrteq_f32(x);
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x, r), r));
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x, r), r));
    return r;
}

static inline float64x2_t neon_rsqrt_f64(float64x2_t x)
{
    float64x2_t r = vrsqrteq_f64(x);
    r = vmulq_f64(r, vrsqrtsq_f64(vmulq_f64(x, r), r));
    r = vmulq_f64(r, vrsqrtsq_f64(vmulq_f64(x, r), r));
    r = vmulq_f64(r, vrsqrtsq_f64(vmulq_f64(x, r), r));
    return r;
}

static inline float32x4_t neon_and_f32(float32x4_t x, uint32x4_t m)
{
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(x), m));
}

static inline float32x4_t neon_bic_f32(float32x4_t x, uint32x4_t m)
{
    return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(x), m));
}

// 38-bit Cody-Waite degree-6 expf for x <= 0 (Gaussian RBF argument -0.5*q^2).
static inline float32x4_t neon_expf4_neg(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-88.0f);
    uint32x4_t under = vcltq_f32(x, lo);
    float32x4_t xc = vmaxq_f32(x, lo);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.42860676533018705e-6f);

    float32x4_t kf = vrndnq_f32(vmulq_f32(xc, inv_ln2));
    int32x4_t ki = vcvtnq_s32_f32(kf);

    float32x4_t r = vfmsq_f32(xc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.38888887e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.33333377e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.16666679e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.66666672e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.00000000e-1f), p, r);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t poly = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0f), r), p, r2);

    int32x4_t pow2_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(poly, vreinterpretq_f32_s32(pow2_bits));
    return neon_bic_f32(res, under);
}

// ---------------------------------------------------------------------------
// 1. Direct All-Pairs O(N^2) Plummer-Softened N-Body (FP32 & FP64 NEON)
// ---------------------------------------------------------------------------

typedef struct direct_f32_ctx {
    const float *sx;
    const float *sy;
    const float *sz;
    const float *sm;
    bm_nbody_vec4f *out;
    uint32_t n;
    uint32_t n_pad;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t parts;
    float G;
    float eps2;
    uint32_t compute_pot;
} direct_f32_ctx;

static void direct_f32_tile_nopot(const float *sx, const float *sy,
                                  const float *sz, const float *sm,
                                  bm_nbody_vec4f *out, uint32_t n_pad,
                                  uint32_t i0, uint32_t i1, float G, float eps2)
{
    const float32x4_t veps2 = vdupq_n_f32(eps2);
    uint32_t i = i0;
    for (; i + 4u <= i1; i += 4u) {
        float32x4_t tx0 = vdupq_n_f32(sx[i + 0u]);
        float32x4_t ty0 = vdupq_n_f32(sy[i + 0u]);
        float32x4_t tz0 = vdupq_n_f32(sz[i + 0u]);
        float32x4_t tx1 = vdupq_n_f32(sx[i + 1u]);
        float32x4_t ty1 = vdupq_n_f32(sy[i + 1u]);
        float32x4_t tz1 = vdupq_n_f32(sz[i + 1u]);
        float32x4_t tx2 = vdupq_n_f32(sx[i + 2u]);
        float32x4_t ty2 = vdupq_n_f32(sy[i + 2u]);
        float32x4_t tz2 = vdupq_n_f32(sz[i + 2u]);
        float32x4_t tx3 = vdupq_n_f32(sx[i + 3u]);
        float32x4_t ty3 = vdupq_n_f32(sy[i + 3u]);
        float32x4_t tz3 = vdupq_n_f32(sz[i + 3u]);

        float32x4_t ax0 = vdupq_n_f32(0.0f), ay0 = vdupq_n_f32(0.0f),
                    az0 = vdupq_n_f32(0.0f);
        float32x4_t ax1 = vdupq_n_f32(0.0f), ay1 = vdupq_n_f32(0.0f),
                    az1 = vdupq_n_f32(0.0f);
        float32x4_t ax2 = vdupq_n_f32(0.0f), ay2 = vdupq_n_f32(0.0f),
                    az2 = vdupq_n_f32(0.0f);
        float32x4_t ax3 = vdupq_n_f32(0.0f), ay3 = vdupq_n_f32(0.0f),
                    az3 = vdupq_n_f32(0.0f);

        for (uint32_t j = 0u; j < n_pad; j += 4u) {
            float32x4_t jx = vld1q_f32(sx + j);
            float32x4_t jy = vld1q_f32(sy + j);
            float32x4_t jz = vld1q_f32(sz + j);
            float32x4_t jm = vld1q_f32(sm + j);

            float32x4_t dx0 = vsubq_f32(jx, tx0);
            float32x4_t dy0 = vsubq_f32(jy, ty0);
            float32x4_t dz0 = vsubq_f32(jz, tz0);
            float32x4_t r20 =
                vfmaq_f32(vfmaq_f32(vfmaq_f32(veps2, dx0, dx0), dy0, dy0), dz0,
                          dz0);
            float32x4_t inv0 = neon_rsqrt_f32(r20);
            float32x4_t s0 =
                vmulq_f32(vmulq_f32(jm, inv0), vmulq_f32(inv0, inv0));
            ax0 = vfmaq_f32(ax0, dx0, s0);
            ay0 = vfmaq_f32(ay0, dy0, s0);
            az0 = vfmaq_f32(az0, dz0, s0);

            float32x4_t dx1 = vsubq_f32(jx, tx1);
            float32x4_t dy1 = vsubq_f32(jy, ty1);
            float32x4_t dz1 = vsubq_f32(jz, tz1);
            float32x4_t r21 =
                vfmaq_f32(vfmaq_f32(vfmaq_f32(veps2, dx1, dx1), dy1, dy1), dz1,
                          dz1);
            float32x4_t inv1 = neon_rsqrt_f32(r21);
            float32x4_t s1 =
                vmulq_f32(vmulq_f32(jm, inv1), vmulq_f32(inv1, inv1));
            ax1 = vfmaq_f32(ax1, dx1, s1);
            ay1 = vfmaq_f32(ay1, dy1, s1);
            az1 = vfmaq_f32(az1, dz1, s1);

            float32x4_t dx2 = vsubq_f32(jx, tx2);
            float32x4_t dy2 = vsubq_f32(jy, ty2);
            float32x4_t dz2 = vsubq_f32(jz, tz2);
            float32x4_t r22 =
                vfmaq_f32(vfmaq_f32(vfmaq_f32(veps2, dx2, dx2), dy2, dy2), dz2,
                          dz2);
            float32x4_t inv2 = neon_rsqrt_f32(r22);
            float32x4_t s2 =
                vmulq_f32(vmulq_f32(jm, inv2), vmulq_f32(inv2, inv2));
            ax2 = vfmaq_f32(ax2, dx2, s2);
            ay2 = vfmaq_f32(ay2, dy2, s2);
            az2 = vfmaq_f32(az2, dz2, s2);

            float32x4_t dx3 = vsubq_f32(jx, tx3);
            float32x4_t dy3 = vsubq_f32(jy, ty3);
            float32x4_t dz3 = vsubq_f32(jz, tz3);
            float32x4_t r23 =
                vfmaq_f32(vfmaq_f32(vfmaq_f32(veps2, dx3, dx3), dy3, dy3), dz3,
                          dz3);
            float32x4_t inv3 = neon_rsqrt_f32(r23);
            float32x4_t s3 =
                vmulq_f32(vmulq_f32(jm, inv3), vmulq_f32(inv3, inv3));
            ax3 = vfmaq_f32(ax3, dx3, s3);
            ay3 = vfmaq_f32(ay3, dy3, s3);
            az3 = vfmaq_f32(az3, dz3, s3);
        }

        out[i + 0u] = (bm_nbody_vec4f){G * vaddvq_f32(ax0), G * vaddvq_f32(ay0),
                                       G * vaddvq_f32(az0), 0.0f};
        out[i + 1u] = (bm_nbody_vec4f){G * vaddvq_f32(ax1), G * vaddvq_f32(ay1),
                                       G * vaddvq_f32(az1), 0.0f};
        out[i + 2u] = (bm_nbody_vec4f){G * vaddvq_f32(ax2), G * vaddvq_f32(ay2),
                                       G * vaddvq_f32(az2), 0.0f};
        out[i + 3u] = (bm_nbody_vec4f){G * vaddvq_f32(ax3), G * vaddvq_f32(ay3),
                                       G * vaddvq_f32(az3), 0.0f};
    }

    for (; i < i1; i++) {
        float32x4_t tx = vdupq_n_f32(sx[i]);
        float32x4_t ty = vdupq_n_f32(sy[i]);
        float32x4_t tz = vdupq_n_f32(sz[i]);
        float32x4_t ax = vdupq_n_f32(0.0f), ay = vdupq_n_f32(0.0f),
                    az = vdupq_n_f32(0.0f);
        for (uint32_t j = 0u; j < n_pad; j += 4u) {
            float32x4_t dx = vsubq_f32(vld1q_f32(sx + j), tx);
            float32x4_t dy = vsubq_f32(vld1q_f32(sy + j), ty);
            float32x4_t dz = vsubq_f32(vld1q_f32(sz + j), tz);
            float32x4_t jm = vld1q_f32(sm + j);
            float32x4_t r2 =
                vfmaq_f32(vfmaq_f32(vfmaq_f32(veps2, dx, dx), dy, dy), dz, dz);
            float32x4_t inv = neon_rsqrt_f32(r2);
            float32x4_t s = vmulq_f32(vmulq_f32(jm, inv), vmulq_f32(inv, inv));
            ax = vfmaq_f32(ax, dx, s);
            ay = vfmaq_f32(ay, dy, s);
            az = vfmaq_f32(az, dz, s);
        }
        out[i] = (bm_nbody_vec4f){G * vaddvq_f32(ax), G * vaddvq_f32(ay),
                                  G * vaddvq_f32(az), 0.0f};
    }
}

static void direct_f32_tile_pot(const float *sx, const float *sy,
                                const float *sz, const float *sm,
                                bm_nbody_vec4f *out, uint32_t n_pad,
                                uint32_t i0, uint32_t i1, float G, float eps2)
{
    const float32x4_t veps2 = vdupq_n_f32(eps2);
    static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
    const uint32x4_t vlanes = vld1q_u32(k_lanes);

    for (uint32_t i = i0; i < i1; i++) {
        float32x4_t tx = vdupq_n_f32(sx[i]);
        float32x4_t ty = vdupq_n_f32(sy[i]);
        float32x4_t tz = vdupq_n_f32(sz[i]);
        float32x4_t ax = vdupq_n_f32(0.0f), ay = vdupq_n_f32(0.0f),
                    az = vdupq_n_f32(0.0f), pot = vdupq_n_f32(0.0f);
        uint32_t self_blk = i & ~3u;
        for (uint32_t j = 0u; j < self_blk; j += 4u) {
            float32x4_t dx = vsubq_f32(vld1q_f32(sx + j), tx);
            float32x4_t dy = vsubq_f32(vld1q_f32(sy + j), ty);
            float32x4_t dz = vsubq_f32(vld1q_f32(sz + j), tz);
            float32x4_t jm = vld1q_f32(sm + j);
            float32x4_t r2 =
                vfmaq_f32(vfmaq_f32(vfmaq_f32(veps2, dx, dx), dy, dy), dz, dz);
            float32x4_t inv = neon_rsqrt_f32(r2);
            float32x4_t m_inv = vmulq_f32(jm, inv);
            float32x4_t s = vmulq_f32(m_inv, vmulq_f32(inv, inv));
            ax = vfmaq_f32(ax, dx, s);
            ay = vfmaq_f32(ay, dy, s);
            az = vfmaq_f32(az, dz, s);
            pot = vaddq_f32(pot, m_inv);
        }
        {
            uint32_t j = self_blk;
            float32x4_t dx = vsubq_f32(vld1q_f32(sx + j), tx);
            float32x4_t dy = vsubq_f32(vld1q_f32(sy + j), ty);
            float32x4_t dz = vsubq_f32(vld1q_f32(sz + j), tz);
            float32x4_t jm = vld1q_f32(sm + j);
            float32x4_t r2 =
                vfmaq_f32(vfmaq_f32(vfmaq_f32(veps2, dx, dx), dy, dy), dz, dz);
            float32x4_t inv = neon_rsqrt_f32(r2);
            float32x4_t m_inv = vmulq_f32(jm, inv);
            float32x4_t s = vmulq_f32(m_inv, vmulq_f32(inv, inv));
            uint32x4_t is_self =
                vceqq_u32(vaddq_u32(vdupq_n_u32(j), vlanes), vdupq_n_u32(i));
            ax = vfmaq_f32(ax, dx, s);
            ay = vfmaq_f32(ay, dy, s);
            az = vfmaq_f32(az, dz, s);
            pot = vaddq_f32(pot, neon_bic_f32(m_inv, is_self));
        }
        for (uint32_t j = self_blk + 4u; j < n_pad; j += 4u) {
            float32x4_t dx = vsubq_f32(vld1q_f32(sx + j), tx);
            float32x4_t dy = vsubq_f32(vld1q_f32(sy + j), ty);
            float32x4_t dz = vsubq_f32(vld1q_f32(sz + j), tz);
            float32x4_t jm = vld1q_f32(sm + j);
            float32x4_t r2 =
                vfmaq_f32(vfmaq_f32(vfmaq_f32(veps2, dx, dx), dy, dy), dz, dz);
            float32x4_t inv = neon_rsqrt_f32(r2);
            float32x4_t m_inv = vmulq_f32(jm, inv);
            float32x4_t s = vmulq_f32(m_inv, vmulq_f32(inv, inv));
            ax = vfmaq_f32(ax, dx, s);
            ay = vfmaq_f32(ay, dy, s);
            az = vfmaq_f32(az, dz, s);
            pot = vaddq_f32(pot, m_inv);
        }
        out[i] = (bm_nbody_vec4f){G * vaddvq_f32(ax), G * vaddvq_f32(ay),
                                  G * vaddvq_f32(az), -G * vaddvq_f32(pot)};
    }
}

static void direct_f32_worker(void *vctx, uint32_t idx)
{
    direct_f32_ctx *c = (direct_f32_ctx *)vctx;
    uint32_t total = c->i_end - c->i_start;
    uint32_t i0 = c->i_start + (uint32_t)(((uint64_t)total * idx) / c->parts);
    uint32_t i1 =
        c->i_start + (uint32_t)(((uint64_t)total * (idx + 1u)) / c->parts);
    if (i0 >= i1) {
        return;
    }
    if (c->compute_pot) {
        direct_f32_tile_pot(c->sx, c->sy, c->sz, c->sm, c->out, c->n_pad, i0,
                            i1, c->G, c->eps2);
    } else {
        direct_f32_tile_nopot(c->sx, c->sy, c->sz, c->sm, c->out, c->n_pad, i0,
                              i1, c->G, c->eps2);
    }
}

static void pack_soa_f32(const bm_nbody_vec4f *src, uint32_t n, uint32_t n_pad,
                         float *sx, float *sy, float *sz, float *sm)
{
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4x4_t v = vld4q_f32(&src[i].x);
        vst1q_f32(sx + i, v.val[0]);
        vst1q_f32(sy + i, v.val[1]);
        vst1q_f32(sz + i, v.val[2]);
        vst1q_f32(sm + i, v.val[3]);
    }
    for (; i < n; i++) {
        sx[i] = src[i].x;
        sy[i] = src[i].y;
        sz[i] = src[i].z;
        sm[i] = src[i].w;
    }
    float lx = src[n - 1u].x, ly = src[n - 1u].y, lz = src[n - 1u].z;
    for (; i < n_pad; i++) {
        sx[i] = lx;
        sy[i] = ly;
        sz[i] = lz;
        sm[i] = 0.0f;
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_nbody_direct_range(
    const bm_nbody_direct_desc *desc, const bm_nbody_vec4f *pos_mass,
    bm_nbody_vec4f *acc_pot, uint32_t i_start, uint32_t i_end, uint32_t threads)
{
    if (i_start >= i_end) {
        return BM_OK;
    }
    uint32_t n = desc->n;
    uint32_t n_pad = (n + 3u) & ~3u;
    size_t arr_bytes = align64((size_t)n_pad * sizeof(float));
    int slot = -1;
    uint8_t *buf = (uint8_t *)cpu_scratch_borrow(4u * arr_bytes, &slot);
    if (buf == NULL) {
        return BM_ERR_MEMORY;
    }
    float *sx = (float *)(buf + 0u * arr_bytes);
    float *sy = (float *)(buf + 1u * arr_bytes);
    float *sz = (float *)(buf + 2u * arr_bytes);
    float *sm = (float *)(buf + 3u * arr_bytes);
    pack_soa_f32(pos_mass, n, n_pad, sx, sy, sz, sm);

    uint64_t pairs = (uint64_t)(i_end - i_start) * (uint64_t)n;
    uint32_t parts = resolve_threads(threads, pairs, 16384u);
    if (parts > i_end - i_start) {
        parts = i_end - i_start;
    }

    float eps_f = (float)desc->eps;
    direct_f32_ctx ctx = {
        .sx = sx,
        .sy = sy,
        .sz = sz,
        .sm = sm,
        .out = acc_pot,
        .n = n,
        .n_pad = n_pad,
        .i_start = i_start,
        .i_end = i_end,
        .parts = parts,
        .G = (float)desc->G,
        .eps2 = eps_f * eps_f,
        .compute_pot = desc->compute_potential,
    };
    if (parts <= 1u) {
        direct_f32_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(direct_f32_worker, &ctx, parts);
    }

    cpu_scratch_release(slot, buf);
    return BM_OK;
}

bm_status bm_cpu_nbody_direct(const bm_nbody_direct_desc *desc,
                              const bm_nbody_vec4f *pos_mass,
                              bm_nbody_vec4f *acc_pot, uint32_t threads)
{
    bm_status st = bm_nbody_direct_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_NBODY_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (pos_mass == NULL || acc_pot == NULL) {
        return BM_ERR_ARG;
    }
    float eps_f = (float)desc->eps;
    if (!isfinite((float)desc->G) || !isfinite(eps_f) || eps_f <= 0.0f ||
        !isfinite(eps_f * eps_f) || eps_f * eps_f <= 0.0f) {
        return BM_ERR_ARG;
    }
    size_t bytes = (size_t)desc->n * sizeof(bm_nbody_vec4f);
    if (ptrs_overlap(pos_mass, bytes, acc_pot, bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_nbody_direct_range(desc, pos_mass, acc_pot, 0u, desc->n,
                                     threads);
}

// ---------------------------------------------------------------------------
// Direct All-Pairs FP64 NEON (4x2 Register-Blocked, 10-Core P-Core Saturated)
// ---------------------------------------------------------------------------

typedef struct direct_f64_ctx {
    const double *sx;
    const double *sy;
    const double *sz;
    const double *sm;
    bm_nbody_vec4d *out;
    uint32_t n;
    uint32_t n_pad;
    uint32_t parts;
    double G;
    double eps2;
    uint32_t compute_pot;
} direct_f64_ctx;

static void direct_f64_tile_nopot(const double *sx, const double *sy,
                                  const double *sz, const double *sm,
                                  bm_nbody_vec4d *out, uint32_t n_pad,
                                  uint32_t i0, uint32_t i1, double G,
                                  double eps2)
{
    const float64x2_t veps2 = vdupq_n_f64(eps2);
    uint32_t i = i0;
    for (; i + 4u <= i1; i += 4u) {
        float64x2_t tx0 = vdupq_n_f64(sx[i + 0u]);
        float64x2_t ty0 = vdupq_n_f64(sy[i + 0u]);
        float64x2_t tz0 = vdupq_n_f64(sz[i + 0u]);
        float64x2_t tx1 = vdupq_n_f64(sx[i + 1u]);
        float64x2_t ty1 = vdupq_n_f64(sy[i + 1u]);
        float64x2_t tz1 = vdupq_n_f64(sz[i + 1u]);
        float64x2_t tx2 = vdupq_n_f64(sx[i + 2u]);
        float64x2_t ty2 = vdupq_n_f64(sy[i + 2u]);
        float64x2_t tz2 = vdupq_n_f64(sz[i + 2u]);
        float64x2_t tx3 = vdupq_n_f64(sx[i + 3u]);
        float64x2_t ty3 = vdupq_n_f64(sy[i + 3u]);
        float64x2_t tz3 = vdupq_n_f64(sz[i + 3u]);

        float64x2_t ax0 = vdupq_n_f64(0.0), ay0 = vdupq_n_f64(0.0),
                    az0 = vdupq_n_f64(0.0);
        float64x2_t ax1 = vdupq_n_f64(0.0), ay1 = vdupq_n_f64(0.0),
                    az1 = vdupq_n_f64(0.0);
        float64x2_t ax2 = vdupq_n_f64(0.0), ay2 = vdupq_n_f64(0.0),
                    az2 = vdupq_n_f64(0.0);
        float64x2_t ax3 = vdupq_n_f64(0.0), ay3 = vdupq_n_f64(0.0),
                    az3 = vdupq_n_f64(0.0);

        for (uint32_t j = 0u; j < n_pad; j += 2u) {
            float64x2_t jx = vld1q_f64(sx + j);
            float64x2_t jy = vld1q_f64(sy + j);
            float64x2_t jz = vld1q_f64(sz + j);
            float64x2_t jm = vld1q_f64(sm + j);

            float64x2_t dx0 = vsubq_f64(jx, tx0);
            float64x2_t dy0 = vsubq_f64(jy, ty0);
            float64x2_t dz0 = vsubq_f64(jz, tz0);
            float64x2_t r20 =
                vfmaq_f64(vfmaq_f64(vfmaq_f64(veps2, dx0, dx0), dy0, dy0), dz0,
                          dz0);
            float64x2_t inv0 = neon_rsqrt_f64(r20);
            float64x2_t s0 =
                vmulq_f64(vmulq_f64(jm, inv0), vmulq_f64(inv0, inv0));
            ax0 = vfmaq_f64(ax0, dx0, s0);
            ay0 = vfmaq_f64(ay0, dy0, s0);
            az0 = vfmaq_f64(az0, dz0, s0);

            float64x2_t dx1 = vsubq_f64(jx, tx1);
            float64x2_t dy1 = vsubq_f64(jy, ty1);
            float64x2_t dz1 = vsubq_f64(jz, tz1);
            float64x2_t r21 =
                vfmaq_f64(vfmaq_f64(vfmaq_f64(veps2, dx1, dx1), dy1, dy1), dz1,
                          dz1);
            float64x2_t inv1 = neon_rsqrt_f64(r21);
            float64x2_t s1 =
                vmulq_f64(vmulq_f64(jm, inv1), vmulq_f64(inv1, inv1));
            ax1 = vfmaq_f64(ax1, dx1, s1);
            ay1 = vfmaq_f64(ay1, dy1, s1);
            az1 = vfmaq_f64(az1, dz1, s1);

            float64x2_t dx2 = vsubq_f64(jx, tx2);
            float64x2_t dy2 = vsubq_f64(jy, ty2);
            float64x2_t dz2 = vsubq_f64(jz, tz2);
            float64x2_t r22 =
                vfmaq_f64(vfmaq_f64(vfmaq_f64(veps2, dx2, dx2), dy2, dy2), dz2,
                          dz2);
            float64x2_t inv2 = neon_rsqrt_f64(r22);
            float64x2_t s2 =
                vmulq_f64(vmulq_f64(jm, inv2), vmulq_f64(inv2, inv2));
            ax2 = vfmaq_f64(ax2, dx2, s2);
            ay2 = vfmaq_f64(ay2, dy2, s2);
            az2 = vfmaq_f64(az2, dz2, s2);

            float64x2_t dx3 = vsubq_f64(jx, tx3);
            float64x2_t dy3 = vsubq_f64(jy, ty3);
            float64x2_t dz3 = vsubq_f64(jz, tz3);
            float64x2_t r23 =
                vfmaq_f64(vfmaq_f64(vfmaq_f64(veps2, dx3, dx3), dy3, dy3), dz3,
                          dz3);
            float64x2_t inv3 = neon_rsqrt_f64(r23);
            float64x2_t s3 =
                vmulq_f64(vmulq_f64(jm, inv3), vmulq_f64(inv3, inv3));
            ax3 = vfmaq_f64(ax3, dx3, s3);
            ay3 = vfmaq_f64(ay3, dy3, s3);
            az3 = vfmaq_f64(az3, dz3, s3);
        }

        out[i + 0u] = (bm_nbody_vec4d){G * vaddvq_f64(ax0), G * vaddvq_f64(ay0),
                                       G * vaddvq_f64(az0), 0.0};
        out[i + 1u] = (bm_nbody_vec4d){G * vaddvq_f64(ax1), G * vaddvq_f64(ay1),
                                       G * vaddvq_f64(az1), 0.0};
        out[i + 2u] = (bm_nbody_vec4d){G * vaddvq_f64(ax2), G * vaddvq_f64(ay2),
                                       G * vaddvq_f64(az2), 0.0};
        out[i + 3u] = (bm_nbody_vec4d){G * vaddvq_f64(ax3), G * vaddvq_f64(ay3),
                                       G * vaddvq_f64(az3), 0.0};
    }

    for (; i < i1; i++) {
        float64x2_t tx = vdupq_n_f64(sx[i]);
        float64x2_t ty = vdupq_n_f64(sy[i]);
        float64x2_t tz = vdupq_n_f64(sz[i]);
        float64x2_t ax = vdupq_n_f64(0.0), ay = vdupq_n_f64(0.0),
                    az = vdupq_n_f64(0.0);
        for (uint32_t j = 0u; j < n_pad; j += 2u) {
            float64x2_t dx = vsubq_f64(vld1q_f64(sx + j), tx);
            float64x2_t dy = vsubq_f64(vld1q_f64(sy + j), ty);
            float64x2_t dz = vsubq_f64(vld1q_f64(sz + j), tz);
            float64x2_t jm = vld1q_f64(sm + j);
            float64x2_t r2 =
                vfmaq_f64(vfmaq_f64(vfmaq_f64(veps2, dx, dx), dy, dy), dz, dz);
            float64x2_t inv = neon_rsqrt_f64(r2);
            float64x2_t s = vmulq_f64(vmulq_f64(jm, inv), vmulq_f64(inv, inv));
            ax = vfmaq_f64(ax, dx, s);
            ay = vfmaq_f64(ay, dy, s);
            az = vfmaq_f64(az, dz, s);
        }
        out[i] = (bm_nbody_vec4d){G * vaddvq_f64(ax), G * vaddvq_f64(ay),
                                  G * vaddvq_f64(az), 0.0};
    }
}

static void direct_f64_tile_pot(const double *sx, const double *sy,
                                const double *sz, const double *sm,
                                bm_nbody_vec4d *out, uint32_t n_pad,
                                uint32_t i0, uint32_t i1, double G, double eps2)
{
    const float64x2_t veps2 = vdupq_n_f64(eps2);
    static const uint64_t k_lanes[2] = {0u, 1u};
    const uint64x2_t vlanes = vld1q_u64(k_lanes);

    for (uint32_t i = i0; i < i1; i++) {
        float64x2_t tx = vdupq_n_f64(sx[i]);
        float64x2_t ty = vdupq_n_f64(sy[i]);
        float64x2_t tz = vdupq_n_f64(sz[i]);
        float64x2_t ax = vdupq_n_f64(0.0), ay = vdupq_n_f64(0.0),
                    az = vdupq_n_f64(0.0), pot = vdupq_n_f64(0.0);
        uint32_t self_blk = i & ~1u;
        for (uint32_t j = 0u; j < self_blk; j += 2u) {
            float64x2_t dx = vsubq_f64(vld1q_f64(sx + j), tx);
            float64x2_t dy = vsubq_f64(vld1q_f64(sy + j), ty);
            float64x2_t dz = vsubq_f64(vld1q_f64(sz + j), tz);
            float64x2_t jm = vld1q_f64(sm + j);
            float64x2_t r2 =
                vfmaq_f64(vfmaq_f64(vfmaq_f64(veps2, dx, dx), dy, dy), dz, dz);
            float64x2_t inv = neon_rsqrt_f64(r2);
            float64x2_t m_inv = vmulq_f64(jm, inv);
            float64x2_t s = vmulq_f64(m_inv, vmulq_f64(inv, inv));
            ax = vfmaq_f64(ax, dx, s);
            ay = vfmaq_f64(ay, dy, s);
            az = vfmaq_f64(az, dz, s);
            pot = vaddq_f64(pot, m_inv);
        }
        {
            uint32_t j = self_blk;
            float64x2_t dx = vsubq_f64(vld1q_f64(sx + j), tx);
            float64x2_t dy = vsubq_f64(vld1q_f64(sy + j), ty);
            float64x2_t dz = vsubq_f64(vld1q_f64(sz + j), tz);
            float64x2_t jm = vld1q_f64(sm + j);
            float64x2_t r2 =
                vfmaq_f64(vfmaq_f64(vfmaq_f64(veps2, dx, dx), dy, dy), dz, dz);
            float64x2_t inv = neon_rsqrt_f64(r2);
            float64x2_t m_inv = vmulq_f64(jm, inv);
            float64x2_t s = vmulq_f64(m_inv, vmulq_f64(inv, inv));
            uint64x2_t is_self =
                vceqq_u64(vaddq_u64(vdupq_n_u64(j), vlanes), vdupq_n_u64(i));
            ax = vfmaq_f64(ax, dx, s);
            ay = vfmaq_f64(ay, dy, s);
            az = vfmaq_f64(az, dz, s);
            pot = vaddq_f64(
                pot, vreinterpretq_f64_u64(
                         vbicq_u64(vreinterpretq_u64_f64(m_inv), is_self)));
        }
        for (uint32_t j = self_blk + 2u; j < n_pad; j += 2u) {
            float64x2_t dx = vsubq_f64(vld1q_f64(sx + j), tx);
            float64x2_t dy = vsubq_f64(vld1q_f64(sy + j), ty);
            float64x2_t dz = vsubq_f64(vld1q_f64(sz + j), tz);
            float64x2_t jm = vld1q_f64(sm + j);
            float64x2_t r2 =
                vfmaq_f64(vfmaq_f64(vfmaq_f64(veps2, dx, dx), dy, dy), dz, dz);
            float64x2_t inv = neon_rsqrt_f64(r2);
            float64x2_t m_inv = vmulq_f64(jm, inv);
            float64x2_t s = vmulq_f64(m_inv, vmulq_f64(inv, inv));
            ax = vfmaq_f64(ax, dx, s);
            ay = vfmaq_f64(ay, dy, s);
            az = vfmaq_f64(az, dz, s);
            pot = vaddq_f64(pot, m_inv);
        }
        out[i] = (bm_nbody_vec4d){G * vaddvq_f64(ax), G * vaddvq_f64(ay),
                                  G * vaddvq_f64(az), -G * vaddvq_f64(pot)};
    }
}

static void direct_f64_worker(void *vctx, uint32_t idx)
{
    direct_f64_ctx *c = (direct_f64_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * idx) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (idx + 1u)) / c->parts);
    if (i0 >= i1) {
        return;
    }
    if (c->compute_pot) {
        direct_f64_tile_pot(c->sx, c->sy, c->sz, c->sm, c->out, c->n_pad, i0,
                            i1, c->G, c->eps2);
    } else {
        direct_f64_tile_nopot(c->sx, c->sy, c->sz, c->sm, c->out, c->n_pad, i0,
                              i1, c->G, c->eps2);
    }
}

static void pack_soa_f64(const bm_nbody_vec4d *src, uint32_t n, uint32_t n_pad,
                         double *sx, double *sy, double *sz, double *sm)
{
    for (uint32_t i = 0u; i < n; i++) {
        sx[i] = src[i].x;
        sy[i] = src[i].y;
        sz[i] = src[i].z;
        sm[i] = src[i].w;
    }
    double lx = src[n - 1u].x, ly = src[n - 1u].y, lz = src[n - 1u].z;
    for (uint32_t i = n; i < n_pad; i++) {
        sx[i] = lx;
        sy[i] = ly;
        sz[i] = lz;
        sm[i] = 0.0;
    }
}

bm_status bm_cpu_nbody_direct_f64(const bm_nbody_direct_desc *desc,
                                  const bm_nbody_vec4d *pos_mass,
                                  bm_nbody_vec4d *acc_pot, uint32_t threads)
{
    bm_status st = bm_nbody_direct_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_NBODY_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (pos_mass == NULL || acc_pot == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->eps * desc->eps) || desc->eps * desc->eps <= 0.0) {
        return BM_ERR_ARG;
    }
    size_t bytes = (size_t)desc->n * sizeof(bm_nbody_vec4d);
    if (ptrs_overlap(pos_mass, bytes, acc_pot, bytes)) {
        return BM_ERR_ARG;
    }

    uint32_t n = desc->n;
    uint32_t n_pad = (n + 1u) & ~1u;
    size_t arr_bytes = align64((size_t)n_pad * sizeof(double));
    int slot = -1;
    uint8_t *buf = (uint8_t *)cpu_scratch_borrow(4u * arr_bytes, &slot);
    if (buf == NULL) {
        return BM_ERR_MEMORY;
    }
    double *sx = (double *)(buf + 0u * arr_bytes);
    double *sy = (double *)(buf + 1u * arr_bytes);
    double *sz = (double *)(buf + 2u * arr_bytes);
    double *sm = (double *)(buf + 3u * arr_bytes);
    pack_soa_f64(pos_mass, n, n_pad, sx, sy, sz, sm);

    uint64_t pairs = (uint64_t)n * (uint64_t)n;
    uint32_t parts = resolve_threads(threads, pairs, 8192u);
    if (parts > n) {
        parts = n;
    }

    direct_f64_ctx ctx = {
        .sx = sx,
        .sy = sy,
        .sz = sz,
        .sm = sm,
        .out = acc_pot,
        .n = n,
        .n_pad = n_pad,
        .parts = parts,
        .G = desc->G,
        .eps2 = desc->eps * desc->eps,
        .compute_pot = desc->compute_potential,
    };
    if (parts <= 1u) {
        direct_f64_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(direct_f64_worker, &ctx, parts);
    }

    cpu_scratch_release(slot, buf);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Multi-Step Symplectic Velocity-Verlet N-Body (Single Persistent Epoch)
// ---------------------------------------------------------------------------

typedef struct verlet_f32_ctx {
    float *sx;
    float *sy;
    float *sz;
    float *sm;
    bm_nbody_vec4f *pos;
    bm_nbody_vec4f *vel;
    bm_nbody_vec4f *acc;
    uint32_t n;
    uint32_t n_pad;
    uint32_t n_steps;
    uint32_t parts;
    uint32_t at_once;
    int need_init_acc;
    uint32_t compute_pot;
    float G;
    float eps2;
    float dt;
    bm_sme_barrier bar;
} verlet_f32_ctx;

static void verlet_f32_epoch_worker(void *vctx, uint32_t idx)
{
    verlet_f32_ctx *c = (verlet_f32_ctx *)vctx;
    if (c->at_once < c->parts) {
        return;
    }
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * idx) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (idx + 1u)) / c->parts);
    const float hdt = 0.5f * c->dt;
    const float dt = c->dt;

    if (c->need_init_acc) {
        if (i0 < i1) {
            direct_f32_tile_nopot(c->sx, c->sy, c->sz, c->sm, c->acc, c->n_pad,
                                  i0, i1, c->G, c->eps2);
        }
        bm_sme_barrier_wait(&c->bar);
    }

    for (uint32_t step = 0u; step < c->n_steps; step++) {
        for (uint32_t i = i0; i < i1; i++) {
            float vx = fmaf(hdt, c->acc[i].x, c->vel[i].x);
            float vy = fmaf(hdt, c->acc[i].y, c->vel[i].y);
            float vz = fmaf(hdt, c->acc[i].z, c->vel[i].z);
            c->vel[i] = (bm_nbody_vec4f){vx, vy, vz, 0.0f};
            float px = fmaf(dt, vx, c->pos[i].x);
            float py = fmaf(dt, vy, c->pos[i].y);
            float pz = fmaf(dt, vz, c->pos[i].z);
            c->pos[i].x = px;
            c->pos[i].y = py;
            c->pos[i].z = pz;
            c->sx[i] = px;
            c->sy[i] = py;
            c->sz[i] = pz;
        }
        if (idx + 1u == c->parts) {
            float lx = c->pos[c->n - 1u].x;
            float ly = c->pos[c->n - 1u].y;
            float lz = c->pos[c->n - 1u].z;
            for (uint32_t j = c->n; j < c->n_pad; j++) {
                c->sx[j] = lx;
                c->sy[j] = ly;
                c->sz[j] = lz;
            }
        }
        bm_sme_barrier_wait(&c->bar);

        if (i0 < i1) {
            if (c->compute_pot && step + 1u == c->n_steps) {
                direct_f32_tile_pot(c->sx, c->sy, c->sz, c->sm, c->acc,
                                    c->n_pad, i0, i1, c->G, c->eps2);
            } else {
                direct_f32_tile_nopot(c->sx, c->sy, c->sz, c->sm, c->acc,
                                      c->n_pad, i0, i1, c->G, c->eps2);
            }
            for (uint32_t i = i0; i < i1; i++) {
                c->vel[i].x = fmaf(hdt, c->acc[i].x, c->vel[i].x);
                c->vel[i].y = fmaf(hdt, c->acc[i].y, c->vel[i].y);
                c->vel[i].z = fmaf(hdt, c->acc[i].z, c->vel[i].z);
                c->vel[i].w = 0.0f;
            }
        }
        if (step + 1u < c->n_steps) {
            bm_sme_barrier_wait(&c->bar);
        }
    }
}

bm_status bm_cpu_nbody_verlet_steps(const bm_nbody_verlet_desc *desc,
                                    const bm_nbody_vec4f *pos_mass_in,
                                    const bm_nbody_vec4f *vel_in,
                                    const bm_nbody_vec4f *acc_in,
                                    bm_nbody_vec4f *pos_mass_out,
                                    bm_nbody_vec4f *vel_out,
                                    bm_nbody_vec4f *acc_out, uint32_t threads)
{
    bm_status st = bm_nbody_verlet_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_NBODY_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (pos_mass_in == NULL || vel_in == NULL || pos_mass_out == NULL ||
        vel_out == NULL) {
        return BM_ERR_ARG;
    }
    float eps_f = (float)desc->eps;
    if (!isfinite((float)desc->G) || !isfinite(eps_f) || eps_f <= 0.0f ||
        !isfinite(eps_f * eps_f) || eps_f * eps_f <= 0.0f ||
        !isfinite((float)desc->dt) || (float)desc->dt == 0.0f) {
        return BM_ERR_ARG;
    }

    size_t n = desc->n;
    size_t bytes = n * sizeof(bm_nbody_vec4f);
    if (ptrs_overlap(pos_mass_out, bytes, vel_out, bytes) ||
        ptrs_overlap(pos_mass_out, bytes, acc_out, bytes) ||
        ptrs_overlap(vel_out, bytes, acc_out, bytes) ||
        ptrs_partial_overlap(pos_mass_in, bytes, pos_mass_out, bytes) ||
        ptrs_overlap(pos_mass_in, bytes, vel_out, bytes) ||
        ptrs_overlap(pos_mass_in, bytes, acc_out, bytes) ||
        ptrs_partial_overlap(vel_in, bytes, vel_out, bytes) ||
        ptrs_overlap(vel_in, bytes, pos_mass_out, bytes) ||
        ptrs_overlap(vel_in, bytes, acc_out, bytes) ||
        ptrs_partial_overlap(acc_in, bytes, acc_out, bytes) ||
        ptrs_overlap(acc_in, bytes, pos_mass_out, bytes) ||
        ptrs_overlap(acc_in, bytes, vel_out, bytes)) {
        return BM_ERR_ARG;
    }

    uint32_t n_pad = (desc->n + 3u) & ~3u;
    size_t soa_bytes = align64((size_t)n_pad * sizeof(float));
    size_t acc_bytes = (acc_out == NULL) ? align64(bytes) : 0u;
    int slot = -1;
    uint8_t *buf =
        (uint8_t *)cpu_scratch_borrow(4u * soa_bytes + acc_bytes, &slot);
    if (buf == NULL) {
        return BM_ERR_MEMORY;
    }

    float *sx = (float *)(buf + 0u * soa_bytes);
    float *sy = (float *)(buf + 1u * soa_bytes);
    float *sz = (float *)(buf + 2u * soa_bytes);
    float *sm = (float *)(buf + 3u * soa_bytes);
    bm_nbody_vec4f *acc_work =
        (acc_out != NULL) ? acc_out : (bm_nbody_vec4f *)(buf + 4u * soa_bytes);

    if (pos_mass_out != pos_mass_in) {
        memcpy(pos_mass_out, pos_mass_in, bytes);
    }
    if (vel_out != vel_in) {
        memcpy(vel_out, vel_in, bytes);
    }
    if (acc_in != NULL && acc_work != acc_in) {
        memcpy(acc_work, acc_in, bytes);
    }
    pack_soa_f32(pos_mass_out, desc->n, n_pad, sx, sy, sz, sm);

    uint64_t pairs = (uint64_t)desc->n * (uint64_t)desc->n;
    uint32_t parts = resolve_threads(threads, pairs, 16384u);
    if (parts > desc->n) {
        parts = desc->n;
    }

    verlet_f32_ctx ctx = {
        .sx = sx,
        .sy = sy,
        .sz = sz,
        .sm = sm,
        .pos = pos_mass_out,
        .vel = vel_out,
        .acc = acc_work,
        .n = desc->n,
        .n_pad = n_pad,
        .n_steps = desc->n_steps,
        .parts = parts,
        .at_once = 1u,
        .need_init_acc = (acc_in == NULL),
        .compute_pot = desc->compute_potential,
        .G = (float)desc->G,
        .eps2 = eps_f * eps_f,
        .dt = (float)desc->dt,
    };

    if (parts > 1u) {
        bm_sme_barrier_init(&ctx.bar, parts);
        bm_sme_pool_run_report(verlet_f32_epoch_worker, &ctx, parts,
                               &ctx.at_once);
    }
    if (parts <= 1u || ctx.at_once < parts) {
        ctx.parts = 1u;
        ctx.at_once = 1u;
        bm_sme_barrier_init(&ctx.bar, 1u);
        verlet_f32_epoch_worker(&ctx, 0u);
    }

    cpu_scratch_release(slot, buf);
    return BM_OK;
}

typedef struct verlet_f64_ctx {
    double *sx;
    double *sy;
    double *sz;
    double *sm;
    bm_nbody_vec4d *pos;
    bm_nbody_vec4d *vel;
    bm_nbody_vec4d *acc;
    uint32_t n;
    uint32_t n_pad;
    uint32_t n_steps;
    uint32_t parts;
    uint32_t at_once;
    int need_init_acc;
    uint32_t compute_pot;
    double G;
    double eps2;
    double dt;
    bm_sme_barrier bar;
} verlet_f64_ctx;

static void verlet_f64_epoch_worker(void *vctx, uint32_t idx)
{
    verlet_f64_ctx *c = (verlet_f64_ctx *)vctx;
    if (c->at_once < c->parts) {
        return;
    }
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * idx) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (idx + 1u)) / c->parts);
    const double hdt = 0.5 * c->dt;
    const double dt = c->dt;

    if (c->need_init_acc) {
        if (i0 < i1) {
            direct_f64_tile_nopot(c->sx, c->sy, c->sz, c->sm, c->acc, c->n_pad,
                                  i0, i1, c->G, c->eps2);
        }
        bm_sme_barrier_wait(&c->bar);
    }

    for (uint32_t step = 0u; step < c->n_steps; step++) {
        for (uint32_t i = i0; i < i1; i++) {
            double vx = fma(hdt, c->acc[i].x, c->vel[i].x);
            double vy = fma(hdt, c->acc[i].y, c->vel[i].y);
            double vz = fma(hdt, c->acc[i].z, c->vel[i].z);
            c->vel[i] = (bm_nbody_vec4d){vx, vy, vz, 0.0};
            double px = fma(dt, vx, c->pos[i].x);
            double py = fma(dt, vy, c->pos[i].y);
            double pz = fma(dt, vz, c->pos[i].z);
            c->pos[i].x = px;
            c->pos[i].y = py;
            c->pos[i].z = pz;
            c->sx[i] = px;
            c->sy[i] = py;
            c->sz[i] = pz;
        }
        if (idx + 1u == c->parts) {
            double lx = c->pos[c->n - 1u].x;
            double ly = c->pos[c->n - 1u].y;
            double lz = c->pos[c->n - 1u].z;
            for (uint32_t j = c->n; j < c->n_pad; j++) {
                c->sx[j] = lx;
                c->sy[j] = ly;
                c->sz[j] = lz;
            }
        }
        bm_sme_barrier_wait(&c->bar);

        if (i0 < i1) {
            if (c->compute_pot && step + 1u == c->n_steps) {
                direct_f64_tile_pot(c->sx, c->sy, c->sz, c->sm, c->acc,
                                    c->n_pad, i0, i1, c->G, c->eps2);
            } else {
                direct_f64_tile_nopot(c->sx, c->sy, c->sz, c->sm, c->acc,
                                      c->n_pad, i0, i1, c->G, c->eps2);
            }
            for (uint32_t i = i0; i < i1; i++) {
                c->vel[i].x = fma(hdt, c->acc[i].x, c->vel[i].x);
                c->vel[i].y = fma(hdt, c->acc[i].y, c->vel[i].y);
                c->vel[i].z = fma(hdt, c->acc[i].z, c->vel[i].z);
                c->vel[i].w = 0.0;
            }
        }
        if (step + 1u < c->n_steps) {
            bm_sme_barrier_wait(&c->bar);
        }
    }
}

bm_status bm_cpu_nbody_verlet_steps_f64(const bm_nbody_verlet_desc *desc,
                                        const bm_nbody_vec4d *pos_mass_in,
                                        const bm_nbody_vec4d *vel_in,
                                        const bm_nbody_vec4d *acc_in,
                                        bm_nbody_vec4d *pos_mass_out,
                                        bm_nbody_vec4d *vel_out,
                                        bm_nbody_vec4d *acc_out,
                                        uint32_t threads)
{
    bm_status st = bm_nbody_verlet_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_NBODY_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (pos_mass_in == NULL || vel_in == NULL || pos_mass_out == NULL ||
        vel_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->eps * desc->eps) || desc->eps * desc->eps <= 0.0) {
        return BM_ERR_ARG;
    }

    size_t n = desc->n;
    size_t bytes = n * sizeof(bm_nbody_vec4d);
    if (ptrs_overlap(pos_mass_out, bytes, vel_out, bytes) ||
        ptrs_overlap(pos_mass_out, bytes, acc_out, bytes) ||
        ptrs_overlap(vel_out, bytes, acc_out, bytes) ||
        ptrs_partial_overlap(pos_mass_in, bytes, pos_mass_out, bytes) ||
        ptrs_overlap(pos_mass_in, bytes, vel_out, bytes) ||
        ptrs_overlap(pos_mass_in, bytes, acc_out, bytes) ||
        ptrs_partial_overlap(vel_in, bytes, vel_out, bytes) ||
        ptrs_overlap(vel_in, bytes, pos_mass_out, bytes) ||
        ptrs_overlap(vel_in, bytes, acc_out, bytes) ||
        ptrs_partial_overlap(acc_in, bytes, acc_out, bytes) ||
        ptrs_overlap(acc_in, bytes, pos_mass_out, bytes) ||
        ptrs_overlap(acc_in, bytes, vel_out, bytes)) {
        return BM_ERR_ARG;
    }

    uint32_t n_pad = (desc->n + 1u) & ~1u;
    size_t soa_bytes = align64((size_t)n_pad * sizeof(double));
    size_t acc_bytes = (acc_out == NULL) ? align64(bytes) : 0u;
    int slot = -1;
    uint8_t *buf =
        (uint8_t *)cpu_scratch_borrow(4u * soa_bytes + acc_bytes, &slot);
    if (buf == NULL) {
        return BM_ERR_MEMORY;
    }

    double *sx = (double *)(buf + 0u * soa_bytes);
    double *sy = (double *)(buf + 1u * soa_bytes);
    double *sz = (double *)(buf + 2u * soa_bytes);
    double *sm = (double *)(buf + 3u * soa_bytes);
    bm_nbody_vec4d *acc_work =
        (acc_out != NULL) ? acc_out : (bm_nbody_vec4d *)(buf + 4u * soa_bytes);

    if (pos_mass_out != pos_mass_in) {
        memcpy(pos_mass_out, pos_mass_in, bytes);
    }
    if (vel_out != vel_in) {
        memcpy(vel_out, vel_in, bytes);
    }
    if (acc_in != NULL && acc_work != acc_in) {
        memcpy(acc_work, acc_in, bytes);
    }
    pack_soa_f64(pos_mass_out, desc->n, n_pad, sx, sy, sz, sm);

    uint64_t pairs = (uint64_t)desc->n * (uint64_t)desc->n;
    uint32_t parts = resolve_threads(threads, pairs, 8192u);
    if (parts > desc->n) {
        parts = desc->n;
    }

    verlet_f64_ctx ctx = {
        .sx = sx,
        .sy = sy,
        .sz = sz,
        .sm = sm,
        .pos = pos_mass_out,
        .vel = vel_out,
        .acc = acc_work,
        .n = desc->n,
        .n_pad = n_pad,
        .n_steps = desc->n_steps,
        .parts = parts,
        .at_once = 1u,
        .need_init_acc = (acc_in == NULL),
        .compute_pot = desc->compute_potential,
        .G = desc->G,
        .eps2 = desc->eps * desc->eps,
        .dt = desc->dt,
    };

    if (parts > 1u) {
        bm_sme_barrier_init(&ctx.bar, parts);
        bm_sme_pool_run_report(verlet_f64_epoch_worker, &ctx, parts,
                               &ctx.at_once);
    }
    if (parts <= 1u || ctx.at_once < parts) {
        ctx.parts = 1u;
        ctx.at_once = 1u;
        bm_sme_barrier_init(&ctx.bar, 1u);
        verlet_f64_epoch_worker(&ctx, 0u);
    }

    cpu_scratch_release(slot, buf);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. O(N) Periodic 3D Cell-List Lennard-Jones 12-6 Molecular Dynamics
// ---------------------------------------------------------------------------

typedef struct lj_build_ctx {
    const bm_nbody_vec4f *pos_in;
    bm_nbody_vec4f *sorted_pos;
    uint32_t *sorted_orig;
    uint32_t *part_cell;
    uint32_t *cell_start;
    uint32_t *hist;
    uint32_t n;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t ncells;
    uint32_t parts;
    float lx;
    float ly;
    float lz;
    float inv_lx;
    float inv_ly;
    float inv_lz;
} lj_build_ctx;

static void lj_hist_worker(void *vctx, uint32_t idx)
{
    lj_build_ctx *c = (lj_build_ctx *)vctx;
    uint32_t *h = c->hist + (size_t)idx * c->ncells;
    memset(h, 0, (size_t)c->ncells * sizeof(uint32_t));
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * idx) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (idx + 1u)) / c->parts);
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const uint32_t nxy = nx * ny;
    for (uint32_t i = i0; i < i1; i++) {
        float wx = wrap_coord_f32(c->pos_in[i].x, c->lx);
        float wy = wrap_coord_f32(c->pos_in[i].y, c->ly);
        float wz = wrap_coord_f32(c->pos_in[i].z, c->lz);
        uint32_t cx = coord_to_cell(wx, c->inv_lx, nx);
        uint32_t cy = coord_to_cell(wy, c->inv_ly, ny);
        uint32_t cz = coord_to_cell(wz, c->inv_lz, nz);
        uint32_t cid = cz * nxy + cy * nx + cx;
        c->part_cell[i] = cid;
        h[cid]++;
    }
}

static void lj_scatter_worker(void *vctx, uint32_t idx)
{
    lj_build_ctx *c = (lj_build_ctx *)vctx;
    uint32_t *off = c->hist + (size_t)idx * c->ncells;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * idx) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (idx + 1u)) / c->parts);
    for (uint32_t i = i0; i < i1; i++) {
        uint32_t cid = c->part_cell[i];
        uint32_t dst = off[cid]++;
        c->sorted_pos[dst] = (bm_nbody_vec4f){
            wrap_coord_f32(c->pos_in[i].x, c->lx),
            wrap_coord_f32(c->pos_in[i].y, c->ly),
            wrap_coord_f32(c->pos_in[i].z, c->lz),
            c->pos_in[i].w,
        };
        c->sorted_orig[dst] = i;
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_nbody_lj_build_cells(
    const bm_nbody_vec4f *pos_in, uint32_t n, float lx, float ly, float lz,
    uint32_t nx, uint32_t ny, uint32_t nz, bm_nbody_vec4f *sorted_pos,
    uint32_t *sorted_orig, uint32_t *cell_start, uint32_t threads)
{
    uint32_t ncells = nx * ny * nz;
    float inv_lx = 1.0f / lx, inv_ly = 1.0f / ly, inv_lz = 1.0f / lz;
    uint32_t parts = resolve_threads(threads, n, 8192u);
    if ((size_t)ncells * parts * sizeof(uint32_t) > (8u << 20)) {
        parts = 1u;
    }

    if (parts <= 1u) {
        size_t need = align64((size_t)n * sizeof(uint32_t)) +
                      align64((size_t)ncells * sizeof(uint32_t));
        int slot = -1;
        uint8_t *tmp = (uint8_t *)cpu_scratch_borrow(need, &slot);
        if (tmp == NULL) {
            return BM_ERR_MEMORY;
        }
        uint32_t *pcell = (uint32_t *)tmp;
        uint32_t *cursor =
            (uint32_t *)(tmp + align64((size_t)n * sizeof(uint32_t)));
        memset(cursor, 0, (size_t)ncells * sizeof(uint32_t));
        uint32_t nxy = nx * ny;
        for (uint32_t i = 0u; i < n; i++) {
            float wx = wrap_coord_f32(pos_in[i].x, lx);
            float wy = wrap_coord_f32(pos_in[i].y, ly);
            float wz = wrap_coord_f32(pos_in[i].z, lz);
            uint32_t cid = coord_to_cell(wz, inv_lz, nz) * nxy +
                           coord_to_cell(wy, inv_ly, ny) * nx +
                           coord_to_cell(wx, inv_lx, nx);
            pcell[i] = cid;
            cursor[cid]++;
        }
        uint32_t acc = 0u;
        for (uint32_t c = 0u; c < ncells; c++) {
            cell_start[c] = acc;
            uint32_t cnt = cursor[c];
            cursor[c] = acc;
            acc += cnt;
        }
        cell_start[ncells] = acc;
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t dst = cursor[pcell[i]]++;
            sorted_pos[dst] = (bm_nbody_vec4f){
                wrap_coord_f32(pos_in[i].x, lx),
                wrap_coord_f32(pos_in[i].y, ly),
                wrap_coord_f32(pos_in[i].z, lz),
                pos_in[i].w,
            };
            sorted_orig[dst] = i;
        }
        cpu_scratch_release(slot, tmp);
        return BM_OK;
    }

    size_t pcell_b = align64((size_t)n * sizeof(uint32_t));
    size_t hist_b = align64((size_t)parts * ncells * sizeof(uint32_t));
    int slot = -1;
    uint8_t *tmp = (uint8_t *)cpu_scratch_borrow(pcell_b + hist_b, &slot);
    if (tmp == NULL) {
        return BM_ERR_MEMORY;
    }
    uint32_t *pcell = (uint32_t *)tmp;
    uint32_t *hist = (uint32_t *)(tmp + pcell_b);

    lj_build_ctx ctx = {
        .pos_in = pos_in,
        .sorted_pos = sorted_pos,
        .sorted_orig = sorted_orig,
        .part_cell = pcell,
        .cell_start = cell_start,
        .hist = hist,
        .n = n,
        .nx = nx,
        .ny = ny,
        .nz = nz,
        .ncells = ncells,
        .parts = parts,
        .lx = lx,
        .ly = ly,
        .lz = lz,
        .inv_lx = inv_lx,
        .inv_ly = inv_ly,
        .inv_lz = inv_lz,
    };

    bm_sme_pool_run(lj_hist_worker, &ctx, parts);

    uint32_t acc = 0u;
    for (uint32_t c = 0u; c < ncells; c++) {
        cell_start[c] = acc;
        for (uint32_t p = 0u; p < parts; p++) {
            uint32_t cnt = hist[(size_t)p * ncells + c];
            hist[(size_t)p * ncells + c] = acc;
            acc += cnt;
        }
    }
    cell_start[ncells] = acc;

    bm_sme_pool_run(lj_scatter_worker, &ctx, parts);
    cpu_scratch_release(slot, tmp);
    return BM_OK;
}

typedef struct lj_strip_range {
    uint32_t j0;
    uint32_t j1;
} lj_strip_range;

// Collects up to 18 disjoint contiguous sorted-particle ranges covering all
// unique periodic neighbor cells of (cx, cy, cz). Interior X cells merge
// (cx-1, cx, cx+1) into a single contiguous range (9 strips total).
static uint32_t lj_cell_strips(uint32_t cx, uint32_t cy, uint32_t cz,
                               uint32_t nx, uint32_t ny, uint32_t nz,
                               const uint32_t *cell_start,
                               lj_strip_range out[18])
{
    int dz_lo = (nz >= 3u) ? -1 : 0;
    int dz_hi = (nz >= 3u) ? 1 : (int)nz - 1;
    int dy_lo = (ny >= 3u) ? -1 : 0;
    int dy_hi = (ny >= 3u) ? 1 : (int)ny - 1;
    uint32_t nxy = nx * ny;
    uint32_t nr = 0u;

    for (int dz = dz_lo; dz <= dz_hi; dz++) {
        uint32_t ncz = (uint32_t)(((int)cz + dz + (int)nz) % (int)nz);
        uint32_t zbase = ncz * nxy;
        for (int dy = dy_lo; dy <= dy_hi; dy++) {
            uint32_t ncy = (uint32_t)(((int)cy + dy + (int)ny) % (int)ny);
            uint32_t ybase = zbase + ncy * nx;
            if (nx <= 3u) {
                uint32_t a = cell_start[ybase];
                uint32_t b = cell_start[ybase + nx];
                if (a < b) {
                    out[nr++] = (lj_strip_range){a, b};
                }
            } else if (cx > 0u && cx + 1u < nx) {
                uint32_t a = cell_start[ybase + cx - 1u];
                uint32_t b = cell_start[ybase + cx + 2u];
                if (a < b) {
                    out[nr++] = (lj_strip_range){a, b};
                }
            } else if (cx == 0u) {
                uint32_t a0 = cell_start[ybase];
                uint32_t b0 = cell_start[ybase + 2u];
                if (a0 < b0) {
                    out[nr++] = (lj_strip_range){a0, b0};
                }
                uint32_t a1 = cell_start[ybase + nx - 1u];
                uint32_t b1 = cell_start[ybase + nx];
                if (a1 < b1) {
                    out[nr++] = (lj_strip_range){a1, b1};
                }
            } else {
                uint32_t a0 = cell_start[ybase];
                uint32_t b0 = cell_start[ybase + 1u];
                if (a0 < b0) {
                    out[nr++] = (lj_strip_range){a0, b0};
                }
                uint32_t a1 = cell_start[ybase + nx - 2u];
                uint32_t b1 = cell_start[ybase + nx];
                if (a1 < b1) {
                    out[nr++] = (lj_strip_range){a1, b1};
                }
            }
        }
    }
    return nr;
}

typedef struct lj_force_ctx {
    const bm_nbody_vec4f *sorted_pos;
    const uint32_t *sorted_orig;
    const uint32_t *cell_start;
    bm_nbody_vec4f *force_out;
    bm_nbody_lj_thermo part_thermo[BM_SME_MAX_THREADS];
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t ncells;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t parts;
    int write_sorted_order;
    int want_thermo;
    float lx;
    float ly;
    float lz;
    float hlx;
    float hly;
    float hlz;
    float sigma2;
    float eps4;
    float eps24;
    float rc;
    float rc2;
    float v_cut;
    float f_cut;
    bm_nbody_lj_shift shift_mode;
} lj_force_ctx;

// Binary search for the cell containing sorted index s.
static uint32_t find_cell_for_sorted(const uint32_t *cell_start,
                                     uint32_t ncells, uint32_t s)
{
    uint32_t lo = 0u, hi = ncells;
    while (lo + 1u < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (cell_start[mid] <= s) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static inline float32x4_t neon_min_image_f32(float32x4_t d, float32x4_t L,
                                             float32x4_t hL, float32x4_t nhL)
{
    uint32x4_t gt = vcgtq_f32(d, hL);
    uint32x4_t lt = vcltq_f32(d, nhL);
    d = vsubq_f32(d, neon_and_f32(L, gt));
    d = vaddq_f32(d, neon_and_f32(L, lt));
    return d;
}

static inline float scalar_min_image_f32(float d, float L, float hL)
{
    if (d > hL) d -= L;
    else if (d < -hL) d += L;
    return d;
}

static void lj_force_worker(void *vctx, uint32_t idx)
{
    lj_force_ctx *c = (lj_force_ctx *)vctx;
    uint32_t total = c->s_end - c->s_start;
    uint32_t s0 = c->s_start + (uint32_t)(((uint64_t)total * idx) / c->parts);
    uint32_t s1 =
        c->s_start + (uint32_t)(((uint64_t)total * (idx + 1u)) / c->parts);
    if (s0 >= s1) {
        memset(&c->part_thermo[idx], 0, sizeof(bm_nbody_lj_thermo));
        return;
    }

    const float32x4_t vLx = vdupq_n_f32(c->lx);
    const float32x4_t vLy = vdupq_n_f32(c->ly);
    const float32x4_t vLz = vdupq_n_f32(c->lz);
    const float32x4_t vhLx = vdupq_n_f32(c->hlx);
    const float32x4_t vhLy = vdupq_n_f32(c->hly);
    const float32x4_t vhLz = vdupq_n_f32(c->hlz);
    const float32x4_t vnhLx = vdupq_n_f32(-c->hlx);
    const float32x4_t vnhLy = vdupq_n_f32(-c->hly);
    const float32x4_t vnhLz = vdupq_n_f32(-c->hlz);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t vrc2 = vdupq_n_f32(c->rc2);
    const float32x4_t vrc = vdupq_n_f32(c->rc);
    const float32x4_t vsig2 = vdupq_n_f32(c->sigma2);
    const float32x4_t veps4 = vdupq_n_f32(c->eps4);
    const float32x4_t veps24 = vdupq_n_f32(c->eps24);
    const float32x4_t vvcut = vdupq_n_f32(c->v_cut);
    const float32x4_t vfcut = vdupq_n_f32(c->f_cut);
    const int do_force_shift = (c->shift_mode == BM_NBODY_LJ_SHIFT_FORCE);
    const int do_pot_shift = (c->shift_mode != BM_NBODY_LJ_SHIFT_NONE);
    const int want_thermo = c->want_thermo;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const uint32_t nxy = nx * ny;
    const bm_nbody_vec4f *spos = c->sorted_pos;

    double u_tot = 0.0;
    double w_xx = 0.0, w_yy = 0.0, w_zz = 0.0;
    double w_xy = 0.0, w_xz = 0.0, w_yz = 0.0;

    uint32_t cid = find_cell_for_sorted(c->cell_start, c->ncells, s0);
    while (cid < c->ncells && c->cell_start[cid + 1u] <= s0) {
        cid++;
    }

    lj_strip_range strips[18];
    for (; cid < c->ncells; cid++) {
        uint32_t cs = c->cell_start[cid];
        uint32_t ce = c->cell_start[cid + 1u];
        if (cs >= s1) {
            break;
        }
        uint32_t a = cs > s0 ? cs : s0;
        uint32_t b = ce < s1 ? ce : s1;
        if (a >= b) {
            continue;
        }

        uint32_t cz = cid / nxy;
        uint32_t rem = cid - cz * nxy;
        uint32_t cy = rem / nx;
        uint32_t cx = rem - cy * nx;
        uint32_t nstrips = lj_cell_strips(cx, cy, cz, nx, ny, nz, c->cell_start,
                                          strips);

        for (uint32_t s = a; s < b; s++) {
            float px = spos[s].x, py = spos[s].y, pz = spos[s].z;
            float32x4_t vpx = vdupq_n_f32(px);
            float32x4_t vpy = vdupq_n_f32(py);
            float32x4_t vpz = vdupq_n_f32(pz);

            float32x4_t vfx = vzero, vfy = vzero, vfz = vzero, vu = vzero;
            float32x4_t vwxx = vzero, vwyy = vzero, vwzz = vzero;
            float32x4_t vwxy = vzero, vwxz = vzero, vwyz = vzero;

            for (uint32_t r = 0u; r < nstrips; r++) {
                uint32_t j = strips[r].j0;
                uint32_t j_end = strips[r].j1;

                for (; j + 4u <= j_end; j += 4u) {
                    float32x4x4_t jp = vld4q_f32(&spos[j].x);
                    float32x4_t dx = neon_min_image_f32(
                        vsubq_f32(vpx, jp.val[0]), vLx, vhLx, vnhLx);
                    float32x4_t dy = neon_min_image_f32(
                        vsubq_f32(vpy, jp.val[1]), vLy, vhLy, vnhLy);
                    float32x4_t dz = neon_min_image_f32(
                        vsubq_f32(vpz, jp.val[2]), vLz, vhLz, vnhLz);
                    float32x4_t r2 = vfmaq_f32(
                        vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    uint32x4_t mask =
                        vandq_u32(vcgtq_f32(r2, vzero), vcltq_f32(r2, vrc2));
                    if (vmaxvq_u32(mask) == 0u) {
                        continue;
                    }
                    float32x4_t r2s = vbslq_f32(mask, r2, vone);
                    float32x4_t inv_r = neon_rsqrt_f32(r2s);
                    float32x4_t inv_r2 = vmulq_f32(inv_r, inv_r);
                    float32x4_t sr2 = vmulq_f32(vsig2, inv_r2);
                    float32x4_t sr6 = vmulq_f32(vmulq_f32(sr2, sr2), sr2);
                    float32x4_t two_sr6_m1 = vfmaq_f32(vnegq_f32(vone), vtwo, sr6);
                    float32x4_t fs = vmulq_f32(
                        vmulq_f32(veps24, vmulq_f32(sr6, two_sr6_m1)), inv_r2);
                    float32x4_t pot =
                        vmulq_f32(veps4, vmulq_f32(sr6, vsubq_f32(sr6, vone)));
                    if (do_pot_shift) {
                        pot = vsubq_f32(pot, vvcut);
                    }
                    if (do_force_shift) {
                        fs = vfmsq_f32(fs, vfcut, inv_r);
                        float32x4_t dist = vmulq_f32(r2s, inv_r);
                        pot = vfmaq_f32(pot, vfcut, vsubq_f32(dist, vrc));
                    }
                    fs = neon_and_f32(fs, mask);
                    pot = neon_and_f32(pot, mask);

                    float32x4_t fx = vmulq_f32(fs, dx);
                    float32x4_t fy = vmulq_f32(fs, dy);
                    float32x4_t fz = vmulq_f32(fs, dz);
                    vfx = vaddq_f32(vfx, fx);
                    vfy = vaddq_f32(vfy, fy);
                    vfz = vaddq_f32(vfz, fz);
                    vu = vaddq_f32(vu, pot);

                    if (want_thermo) {
                        vwxx = vfmaq_f32(vwxx, dx, fx);
                        vwyy = vfmaq_f32(vwyy, dy, fy);
                        vwzz = vfmaq_f32(vwzz, dz, fz);
                        vwxy = vfmaq_f32(vwxy, dx, fy);
                        vwxz = vfmaq_f32(vwxz, dx, fz);
                        vwyz = vfmaq_f32(vwyz, dy, fz);
                    }
                }

                float sfx = 0.0f, sfy = 0.0f, sfz = 0.0f, su = 0.0f;
                for (; j < j_end; j++) {
                    if (j == s) {
                        continue;
                    }
                    float dx = scalar_min_image_f32(px - spos[j].x, c->lx, c->hlx);
                    float dy = scalar_min_image_f32(py - spos[j].y, c->ly, c->hly);
                    float dz = scalar_min_image_f32(pz - spos[j].z, c->lz, c->hlz);
                    float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 > 0.0f && r2 < c->rc2) {
                        float inv_r = 1.0f / sqrtf(r2);
                        float inv_r2 = inv_r * inv_r;
                        float sr2 = c->sigma2 * inv_r2;
                        float sr6 = sr2 * sr2 * sr2;
                        float fs = c->eps24 * sr6 * (2.0f * sr6 - 1.0f) * inv_r2;
                        float pot = c->eps4 * sr6 * (sr6 - 1.0f);
                        if (do_pot_shift) {
                            pot -= c->v_cut;
                        }
                        if (do_force_shift) {
                            fs -= c->f_cut * inv_r;
                            pot += c->f_cut * (r2 * inv_r - c->rc);
                        }
                        float fx = fs * dx, fy = fs * dy, fz = fs * dz;
                        sfx += fx;
                        sfy += fy;
                        sfz += fz;
                        su += pot;
                        if (want_thermo) {
                            w_xx += 0.5 * (double)(dx * fx);
                            w_yy += 0.5 * (double)(dy * fy);
                            w_zz += 0.5 * (double)(dz * fz);
                            w_xy += 0.5 * (double)(dx * fy);
                            w_xz += 0.5 * (double)(dx * fz);
                            w_yz += 0.5 * (double)(dy * fz);
                        }
                    }
                }
                vfx = vaddq_f32(vfx, vsetq_lane_f32(sfx, vzero, 0));
                vfy = vaddq_f32(vfy, vsetq_lane_f32(sfy, vzero, 0));
                vfz = vaddq_f32(vfz, vsetq_lane_f32(sfz, vzero, 0));
                vu = vaddq_f32(vu, vsetq_lane_f32(su, vzero, 0));
            }

            float fx_tot = vaddvq_f32(vfx);
            float fy_tot = vaddvq_f32(vfy);
            float fz_tot = vaddvq_f32(vfz);
            float u_half = 0.5f * vaddvq_f32(vu);
            uint32_t out_idx =
                c->write_sorted_order ? s : c->sorted_orig[s];
            c->force_out[out_idx] =
                (bm_nbody_vec4f){fx_tot, fy_tot, fz_tot, u_half};
            if (want_thermo) {
                u_tot += (double)u_half;
                w_xx += 0.5 * (double)vaddvq_f32(vwxx);
                w_yy += 0.5 * (double)vaddvq_f32(vwyy);
                w_zz += 0.5 * (double)vaddvq_f32(vwzz);
                w_xy += 0.5 * (double)vaddvq_f32(vwxy);
                w_xz += 0.5 * (double)vaddvq_f32(vwxz);
                w_yz += 0.5 * (double)vaddvq_f32(vwyz);
            }
        }
    }

    c->part_thermo[idx].potential_energy = u_tot;
    c->part_thermo[idx].virial[0] = w_xx;
    c->part_thermo[idx].virial[1] = w_yy;
    c->part_thermo[idx].virial[2] = w_zz;
    c->part_thermo[idx].virial[3] = w_xy;
    c->part_thermo[idx].virial[4] = w_xz;
    c->part_thermo[idx].virial[5] = w_yz;
}

static void lj_shift_constants(const bm_nbody_lj_desc *d, float *rc_out,
                               float *v_cut_out, float *f_cut_out)
{
    float rc = effective_lj_rcut(d);
    double sr = (double)d->sigma / (double)rc;
    double sr2 = sr * sr;
    double sr6 = sr2 * sr2 * sr2;
    double sr12 = sr6 * sr6;
    double vc = 4.0 * (double)d->eps * (sr12 - sr6);
    double fc = 24.0 * (double)d->eps * (2.0 * sr12 - sr6) / (double)rc;
    *rc_out = rc;
    *v_cut_out = (d->shift_mode == BM_NBODY_LJ_SHIFT_NONE) ? 0.0f : (float)vc;
    *f_cut_out = (d->shift_mode == BM_NBODY_LJ_SHIFT_FORCE) ? (float)fc : 0.0f;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_nbody_lj_forces_sorted_range(
    const bm_nbody_lj_desc *desc, const bm_nbody_vec4f *sorted_pos,
    const uint32_t *sorted_orig, const uint32_t *cell_start, uint32_t nx,
    uint32_t ny, uint32_t nz, uint32_t s_start, uint32_t s_end,
    bm_nbody_vec4f *force_out, int write_sorted_order,
    bm_nbody_lj_thermo *thermo_out, uint32_t threads)
{
    if (thermo_out != NULL) {
        memset(thermo_out, 0, sizeof *thermo_out);
    }
    if (s_start >= s_end) {
        return BM_OK;
    }

    float rc = 0.0f, v_cut = 0.0f, f_cut = 0.0f;
    lj_shift_constants(desc, &rc, &v_cut, &f_cut);

    uint32_t count = s_end - s_start;
    uint32_t parts = resolve_threads(threads, count, 128u);
    if (parts > count) {
        parts = count;
    }

    lj_force_ctx ctx = {
        .sorted_pos = sorted_pos,
        .sorted_orig = sorted_orig,
        .cell_start = cell_start,
        .force_out = force_out,
        .nx = nx,
        .ny = ny,
        .nz = nz,
        .ncells = nx * ny * nz,
        .s_start = s_start,
        .s_end = s_end,
        .parts = parts,
        .write_sorted_order = write_sorted_order,
        .want_thermo = (thermo_out != NULL),
        .lx = desc->lx,
        .ly = desc->ly,
        .lz = desc->lz,
        .hlx = 0.5f * desc->lx,
        .hly = 0.5f * desc->ly,
        .hlz = 0.5f * desc->lz,
        .sigma2 = desc->sigma * desc->sigma,
        .eps4 = 4.0f * desc->eps,
        .eps24 = 24.0f * desc->eps,
        .rc = rc,
        .rc2 = rc * rc,
        .v_cut = v_cut,
        .f_cut = f_cut,
        .shift_mode = desc->shift_mode,
    };

    if (parts <= 1u) {
        lj_force_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(lj_force_worker, &ctx, parts);
    }

    if (thermo_out != NULL) {
        for (uint32_t p = 0u; p < parts; p++) {
            thermo_out->potential_energy += ctx.part_thermo[p].potential_energy;
            for (int k = 0; k < 6; k++) {
                thermo_out->virial[k] += ctx.part_thermo[p].virial[k];
            }
        }
    }
    return BM_OK;
}

typedef struct lj_scatter_force_ctx {
    const bm_nbody_vec4f *src;
    const uint32_t *orig;
    bm_nbody_vec4f *dst;
    uint32_t count;
    uint32_t parts;
} lj_scatter_force_ctx;

static void lj_scatter_force_worker(void *vctx, uint32_t idx)
{
    lj_scatter_force_ctx *c = (lj_scatter_force_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->count * idx) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->count * (idx + 1u)) / c->parts);
    for (uint32_t s = i0; s < i1; s++) {
        c->dst[c->orig[s]] = c->src[s];
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_nbody_lj_scatter_forces(const bm_nbody_vec4f *sorted_force,
                               const uint32_t *sorted_orig,
                               bm_nbody_vec4f *force_out, uint32_t count,
                               uint32_t threads)
{
    if (count == 0u) {
        return;
    }
    uint32_t parts = resolve_threads(threads, count, 16384u);
    lj_scatter_force_ctx ctx = {
        .src = sorted_force,
        .orig = sorted_orig,
        .dst = force_out,
        .count = count,
        .parts = parts,
    };
    if (parts <= 1u) {
        lj_scatter_force_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(lj_scatter_force_worker, &ctx, parts);
    }
}

bm_status bm_cpu_nbody_lj_forces(const bm_nbody_lj_desc *desc,
                                 const bm_nbody_vec4f *pos_mass,
                                 bm_nbody_vec4f *force_pot,
                                 bm_nbody_lj_thermo *thermo_out,
                                 uint32_t threads)
{
    bm_status st = bm_nbody_lj_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_NBODY_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (pos_mass == NULL || force_pot == NULL) {
        return BM_ERR_ARG;
    }
    size_t bytes = (size_t)desc->n * sizeof(bm_nbody_vec4f);
    if (ptrs_overlap(pos_mass, bytes, force_pot, bytes)) {
        return BM_ERR_ARG;
    }

    float rc = effective_lj_rcut(desc);
    uint32_t nx = 1u, ny = 1u, nz = 1u;
    bm_nbody_lj_grid_dims(desc->lx, desc->ly, desc->lz, rc, desc->n, &nx, &ny,
                          &nz);
    uint32_t ncells = nx * ny * nz;

    size_t spos_b = align64(bytes);
    size_t sorig_b = align64((size_t)desc->n * sizeof(uint32_t));
    size_t cstart_b = align64((size_t)(ncells + 1u) * sizeof(uint32_t));
    int slot = -1;
    uint8_t *buf =
        (uint8_t *)cpu_scratch_borrow(spos_b + sorig_b + cstart_b, &slot);
    if (buf == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_nbody_vec4f *spos = (bm_nbody_vec4f *)buf;
    uint32_t *sorig = (uint32_t *)(buf + spos_b);
    uint32_t *cstart = (uint32_t *)(buf + spos_b + sorig_b);

    st = bm_cpu_nbody_lj_build_cells(pos_mass, desc->n, desc->lx, desc->ly,
                                     desc->lz, nx, ny, nz, spos, sorig, cstart,
                                     threads);
    if (st == BM_OK) {
        st = bm_cpu_nbody_lj_forces_sorted_range(
            desc, spos, sorig, cstart, nx, ny, nz, 0u, desc->n, force_pot, 0,
            thermo_out, threads);
    }

    cpu_scratch_release(slot, buf);
    return st;
}

// ---------------------------------------------------------------------------
// Multi-Step Periodic LJ 12-6 Velocity-Verlet with Neighbor-Skin Rebuild
// ---------------------------------------------------------------------------

typedef struct lj_verlet_kick_ctx {
    bm_nbody_vec4f *spos;
    bm_nbody_vec4f *svel;
    const bm_nbody_vec4f *sforce;
    const bm_nbody_vec4f *ref_pos;
    uint32_t n;
    uint32_t parts;
    float lx;
    float ly;
    float lz;
    float hlx;
    float hly;
    float hlz;
    float dt;
    float hdt;
    float max_disp2;
    _Atomic uint32_t need_rebuild;
} lj_verlet_kick_ctx;

static void lj_kick_drift_worker(void *vctx, uint32_t idx)
{
    lj_verlet_kick_ctx *c = (lj_verlet_kick_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * idx) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (idx + 1u)) / c->parts);
    uint32_t local_reb = 0u;
    for (uint32_t s = i0; s < i1; s++) {
        float m = c->spos[s].w;
        float inv_m = (m > 0.0f) ? (1.0f / m) : 0.0f;
        float hdt_m = c->hdt * inv_m;
        float vx = fmaf(hdt_m, c->sforce[s].x, c->svel[s].x);
        float vy = fmaf(hdt_m, c->sforce[s].y, c->svel[s].y);
        float vz = fmaf(hdt_m, c->sforce[s].z, c->svel[s].z);
        c->svel[s] = (bm_nbody_vec4f){vx, vy, vz, 0.0f};
        float px = wrap_coord_f32(fmaf(c->dt, vx, c->spos[s].x), c->lx);
        float py = wrap_coord_f32(fmaf(c->dt, vy, c->spos[s].y), c->ly);
        float pz = wrap_coord_f32(fmaf(c->dt, vz, c->spos[s].z), c->lz);
        c->spos[s] = (bm_nbody_vec4f){px, py, pz, m};
        if (!local_reb) {
            float dx = scalar_min_image_f32(px - c->ref_pos[s].x, c->lx, c->hlx);
            float dy = scalar_min_image_f32(py - c->ref_pos[s].y, c->ly, c->hly);
            float dz = scalar_min_image_f32(pz - c->ref_pos[s].z, c->lz, c->hlz);
            if (dx * dx + dy * dy + dz * dz > c->max_disp2) {
                local_reb = 1u;
            }
        }
    }
    if (local_reb) {
        atomic_store_explicit(&c->need_rebuild, 1u, memory_order_relaxed);
    }
}

static void lj_kick2_worker(void *vctx, uint32_t idx)
{
    lj_verlet_kick_ctx *c = (lj_verlet_kick_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * idx) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (idx + 1u)) / c->parts);
    for (uint32_t s = i0; s < i1; s++) {
        float m = c->spos[s].w;
        float inv_m = (m > 0.0f) ? (1.0f / m) : 0.0f;
        float hdt_m = c->hdt * inv_m;
        c->svel[s].x = fmaf(hdt_m, c->sforce[s].x, c->svel[s].x);
        c->svel[s].y = fmaf(hdt_m, c->sforce[s].y, c->svel[s].y);
        c->svel[s].z = fmaf(hdt_m, c->sforce[s].z, c->svel[s].z);
        c->svel[s].w = 0.0f;
    }
}

bm_status bm_cpu_nbody_lj_verlet_steps(const bm_nbody_lj_verlet_desc *desc,
                                       const bm_nbody_vec4f *pos_mass_in,
                                       const bm_nbody_vec4f *vel_in,
                                       const bm_nbody_vec4f *force_in,
                                       bm_nbody_vec4f *pos_mass_out,
                                       bm_nbody_vec4f *vel_out,
                                       bm_nbody_vec4f *force_out,
                                       bm_nbody_lj_thermo *thermo_out,
                                       uint32_t threads)
{
    bm_status st = bm_nbody_lj_verlet_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_NBODY_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (pos_mass_in == NULL || vel_in == NULL || pos_mass_out == NULL ||
        vel_out == NULL) {
        return BM_ERR_ARG;
    }

    size_t n = desc->lj.n;
    size_t bytes = n * sizeof(bm_nbody_vec4f);
    if (ptrs_overlap(pos_mass_out, bytes, vel_out, bytes) ||
        ptrs_overlap(pos_mass_out, bytes, force_out, bytes) ||
        ptrs_overlap(vel_out, bytes, force_out, bytes) ||
        ptrs_partial_overlap(pos_mass_in, bytes, pos_mass_out, bytes) ||
        ptrs_overlap(pos_mass_in, bytes, vel_out, bytes) ||
        ptrs_overlap(pos_mass_in, bytes, force_out, bytes) ||
        ptrs_partial_overlap(vel_in, bytes, vel_out, bytes) ||
        ptrs_overlap(vel_in, bytes, pos_mass_out, bytes) ||
        ptrs_overlap(vel_in, bytes, force_out, bytes) ||
        ptrs_partial_overlap(force_in, bytes, force_out, bytes) ||
        ptrs_overlap(force_in, bytes, pos_mass_out, bytes) ||
        ptrs_overlap(force_in, bytes, vel_out, bytes)) {
        return BM_ERR_ARG;
    }

    float rc = effective_lj_rcut(&desc->lj);
    float min_h = rc + desc->skin;
    uint32_t nx = 1u, ny = 1u, nz = 1u;
    bm_nbody_lj_grid_dims(desc->lj.lx, desc->lj.ly, desc->lj.lz, min_h,
                          desc->lj.n, &nx, &ny, &nz);
    uint32_t ncells = nx * ny * nz;

    size_t v4_b = align64(bytes);
    size_t u32_b = align64(n * sizeof(uint32_t));
    size_t cs_b = align64((size_t)(ncells + 1u) * sizeof(uint32_t));
    size_t total_b = 6u * v4_b + 2u * u32_b + cs_b;
    int slot = -1;
    uint8_t *buf = (uint8_t *)cpu_scratch_borrow(total_b, &slot);
    if (buf == NULL) {
        return BM_ERR_MEMORY;
    }

    bm_nbody_vec4f *spos = (bm_nbody_vec4f *)(buf + 0u * v4_b);
    bm_nbody_vec4f *svel = (bm_nbody_vec4f *)(buf + 1u * v4_b);
    bm_nbody_vec4f *sforce = (bm_nbody_vec4f *)(buf + 2u * v4_b);
    bm_nbody_vec4f *ref_pos = (bm_nbody_vec4f *)(buf + 3u * v4_b);
    bm_nbody_vec4f *tmp_pos = (bm_nbody_vec4f *)(buf + 4u * v4_b);
    bm_nbody_vec4f *tmp_vel = (bm_nbody_vec4f *)(buf + 5u * v4_b);
    uint32_t *sorig = (uint32_t *)(buf + 6u * v4_b);
    uint32_t *tmp_orig = (uint32_t *)(buf + 6u * v4_b + u32_b);
    uint32_t *cstart = (uint32_t *)(buf + 6u * v4_b + 2u * u32_b);

    st = bm_cpu_nbody_lj_build_cells(pos_mass_in, desc->lj.n, desc->lj.lx,
                                     desc->lj.ly, desc->lj.lz, nx, ny, nz, spos,
                                     sorig, cstart, threads);
    if (st != BM_OK) {
        cpu_scratch_release(slot, buf);
        return st;
    }
    memcpy(ref_pos, spos, bytes);
    for (uint32_t s = 0u; s < desc->lj.n; s++) {
        uint32_t oi = sorig[s];
        svel[s] = (bm_nbody_vec4f){vel_in[oi].x, vel_in[oi].y, vel_in[oi].z,
                                   0.0f};
        if (force_in != NULL) {
            sforce[s] = force_in[oi];
        }
    }

    if (force_in == NULL) {
        st = bm_cpu_nbody_lj_forces_sorted_range(
            &desc->lj, spos, sorig, cstart, nx, ny, nz, 0u, desc->lj.n, sforce,
            1, NULL, threads);
        if (st != BM_OK) {
            cpu_scratch_release(slot, buf);
            return st;
        }
    }

    float half_skin = 0.5f * desc->skin;
    float max_disp2 = half_skin * half_skin;
    uint32_t kparts = resolve_threads(threads, desc->lj.n, 8192u);

    for (uint32_t step = 0u; step < desc->n_steps; step++) {
        lj_verlet_kick_ctx kctx = {
            .spos = spos,
            .svel = svel,
            .sforce = sforce,
            .ref_pos = ref_pos,
            .n = desc->lj.n,
            .parts = kparts,
            .lx = desc->lj.lx,
            .ly = desc->lj.ly,
            .lz = desc->lj.lz,
            .hlx = 0.5f * desc->lj.lx,
            .hly = 0.5f * desc->lj.ly,
            .hlz = 0.5f * desc->lj.lz,
            .dt = desc->dt,
            .hdt = 0.5f * desc->dt,
            .max_disp2 = max_disp2,
        };
        atomic_init(&kctx.need_rebuild, desc->skin == 0.0f ? 1u : 0u);
        if (kparts <= 1u) {
            lj_kick_drift_worker(&kctx, 0u);
        } else {
            bm_sme_pool_run(lj_kick_drift_worker, &kctx, kparts);
        }

        if (atomic_load_explicit(&kctx.need_rebuild, memory_order_relaxed) !=
            0u) {
            memcpy(tmp_pos, spos, bytes);
            memcpy(tmp_vel, svel, bytes);
            memcpy(tmp_orig, sorig, n * sizeof(uint32_t));
            st = bm_cpu_nbody_lj_build_cells(tmp_pos, desc->lj.n, desc->lj.lx,
                                             desc->lj.ly, desc->lj.lz, nx, ny,
                                             nz, spos, sorig, cstart, threads);
            if (st != BM_OK) {
                cpu_scratch_release(slot, buf);
                return st;
            }
            for (uint32_t s = 0u; s < desc->lj.n; s++) {
                uint32_t prev_s = sorig[s];
                svel[s] = tmp_vel[prev_s];
                sorig[s] = tmp_orig[prev_s];
            }
            memcpy(ref_pos, spos, bytes);
        }

        bm_nbody_lj_thermo *th =
            (step + 1u == desc->n_steps) ? thermo_out : NULL;
        st = bm_cpu_nbody_lj_forces_sorted_range(
            &desc->lj, spos, sorig, cstart, nx, ny, nz, 0u, desc->lj.n, sforce,
            1, th, threads);
        if (st != BM_OK) {
            cpu_scratch_release(slot, buf);
            return st;
        }

        if (kparts <= 1u) {
            lj_kick2_worker(&kctx, 0u);
        } else {
            bm_sme_pool_run(lj_kick2_worker, &kctx, kparts);
        }
    }

    for (uint32_t s = 0u; s < desc->lj.n; s++) {
        uint32_t oi = sorig[s];
        pos_mass_out[oi] = spos[s];
        vel_out[oi] = svel[s];
        if (force_out != NULL) {
            force_out[oi] = sforce[s];
        }
    }

    cpu_scratch_release(slot, buf);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. Fused 3D Pairwise Kernel Density Estimation & SPH Cubic-Spline Density
// ---------------------------------------------------------------------------

static double kde_norm_factor(bm_nbody_kde_kernel k, double h)
{
    double h3 = h * h * h;
    if (k == BM_NBODY_KDE_GAUSSIAN) {
        double s = h * sqrt(2.0 * NBODY_PI);
        return 1.0 / (s * s * s);
    }
    if (k == BM_NBODY_KDE_EPANECHNIKOV) {
        return 15.0 / (8.0 * NBODY_PI * h3);
    }
    return 1.0 / (NBODY_PI * h3);
}

typedef struct kde_direct_ctx {
    const float *sx;
    const float *sy;
    const float *sz;
    const float *sm;
    float *rho;
    uint32_t n_pad;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t parts;
    float inv_h;
    float inv_h2;
    float norm;
    bm_nbody_kde_kernel kernel;
} kde_direct_ctx;

static void kde_direct_worker(void *vctx, uint32_t idx)
{
    kde_direct_ctx *c = (kde_direct_ctx *)vctx;
    uint32_t total = c->i_end - c->i_start;
    uint32_t i0 = c->i_start + (uint32_t)(((uint64_t)total * idx) / c->parts);
    uint32_t i1 =
        c->i_start + (uint32_t)(((uint64_t)total * (idx + 1u)) / c->parts);
    if (i0 >= i1) {
        return;
    }

    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t vfour = vdupq_n_f32(4.0f);
    const float32x4_t vnhalf_invh2 = vdupq_n_f32(-0.5f * c->inv_h2);
    const float32x4_t vinvh2 = vdupq_n_f32(c->inv_h2);

    for (uint32_t i = i0; i < i1; i++) {
        float32x4_t tx = vdupq_n_f32(c->sx[i]);
        float32x4_t ty = vdupq_n_f32(c->sy[i]);
        float32x4_t tz = vdupq_n_f32(c->sz[i]);
        float32x4_t acc = vzero;

        if (c->kernel == BM_NBODY_KDE_GAUSSIAN) {
            for (uint32_t j = 0u; j < c->n_pad; j += 4u) {
                float32x4_t dx = vsubq_f32(vld1q_f32(c->sx + j), tx);
                float32x4_t dy = vsubq_f32(vld1q_f32(c->sy + j), ty);
                float32x4_t dz = vsubq_f32(vld1q_f32(c->sz + j), tz);
                float32x4_t jm = vld1q_f32(c->sm + j);
                float32x4_t r2 =
                    vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                float32x4_t w = neon_expf4_neg(vmulq_f32(r2, vnhalf_invh2));
                acc = vfmaq_f32(acc, jm, w);
            }
        } else if (c->kernel == BM_NBODY_KDE_EPANECHNIKOV) {
            for (uint32_t j = 0u; j < c->n_pad; j += 4u) {
                float32x4_t dx = vsubq_f32(vld1q_f32(c->sx + j), tx);
                float32x4_t dy = vsubq_f32(vld1q_f32(c->sy + j), ty);
                float32x4_t dz = vsubq_f32(vld1q_f32(c->sz + j), tz);
                float32x4_t r2 =
                    vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                float32x4_t q2 = vmulq_f32(r2, vinvh2);
                float32x4_t w = vmaxq_f32(vzero, vsubq_f32(vone, q2));
                acc = vfmaq_f32(acc, vld1q_f32(c->sm + j), w);
            }
        } else {
            const float32x4_t v15 = vdupq_n_f32(1.5f);
            const float32x4_t v075 = vdupq_n_f32(0.75f);
            const float32x4_t v025 = vdupq_n_f32(0.25f);
            for (uint32_t j = 0u; j < c->n_pad; j += 4u) {
                float32x4_t dx = vsubq_f32(vld1q_f32(c->sx + j), tx);
                float32x4_t dy = vsubq_f32(vld1q_f32(c->sy + j), ty);
                float32x4_t dz = vsubq_f32(vld1q_f32(c->sz + j), tz);
                float32x4_t r2 =
                    vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                float32x4_t q2 = vmulq_f32(r2, vinvh2);
                uint32x4_t in2 = vcltq_f32(q2, vfour);
                if (vmaxvq_u32(in2) == 0u) {
                    continue;
                }
                float32x4_t q = vsqrtq_f32(q2);
                float32x4_t q3 = vmulq_f32(q2, q);
                float32x4_t w_lo = vfmaq_f32(vfmsq_f32(vone, v15, q2), v075, q3);
                float32x4_t t = vsubq_f32(vtwo, q);
                float32x4_t w_hi =
                    vmulq_f32(v025, vmulq_f32(vmulq_f32(t, t), t));
                uint32x4_t in1 = vcltq_f32(q, vone);
                float32x4_t w = vbslq_f32(in1, w_lo, w_hi);
                w = neon_and_f32(w, in2);
                acc = vfmaq_f32(acc, vld1q_f32(c->sm + j), w);
            }
        }
        c->rho[i] = c->norm * vaddvq_f32(acc);
    }
}

typedef struct kde_cell_ctx {
    const bm_nbody_vec4f *spos;
    const uint32_t *sorig;
    const uint32_t *cstart;
    float *rho_out;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t ncells;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t parts;
    int write_sorted_order;
    float lx;
    float ly;
    float lz;
    float hlx;
    float hly;
    float hlz;
    float inv_h2;
    float norm;
    bm_nbody_kde_kernel kernel;
} kde_cell_ctx;

static void kde_cell_worker(void *vctx, uint32_t idx)
{
    kde_cell_ctx *c = (kde_cell_ctx *)vctx;
    uint32_t total = c->s_end - c->s_start;
    uint32_t s0 = c->s_start + (uint32_t)(((uint64_t)total * idx) / c->parts);
    uint32_t s1 =
        c->s_start + (uint32_t)(((uint64_t)total * (idx + 1u)) / c->parts);
    if (s0 >= s1) {
        return;
    }

    const float32x4_t vLx = vdupq_n_f32(c->lx);
    const float32x4_t vLy = vdupq_n_f32(c->ly);
    const float32x4_t vLz = vdupq_n_f32(c->lz);
    const float32x4_t vhLx = vdupq_n_f32(c->hlx);
    const float32x4_t vhLy = vdupq_n_f32(c->hly);
    const float32x4_t vhLz = vdupq_n_f32(c->hlz);
    const float32x4_t vnhLx = vdupq_n_f32(-c->hlx);
    const float32x4_t vnhLy = vdupq_n_f32(-c->hly);
    const float32x4_t vnhLz = vdupq_n_f32(-c->hlz);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t vfour = vdupq_n_f32(4.0f);
    const float32x4_t vinvh2 = vdupq_n_f32(c->inv_h2);
    const float32x4_t v15 = vdupq_n_f32(1.5f);
    const float32x4_t v075 = vdupq_n_f32(0.75f);
    const float32x4_t v025 = vdupq_n_f32(0.25f);
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const uint32_t nxy = nx * ny;
    const bm_nbody_vec4f *spos = c->spos;

    uint32_t cid = find_cell_for_sorted(c->cstart, c->ncells, s0);
    while (cid < c->ncells && c->cstart[cid + 1u] <= s0) {
        cid++;
    }
    lj_strip_range strips[18];

    for (; cid < c->ncells; cid++) {
        uint32_t cs = c->cstart[cid];
        uint32_t ce = c->cstart[cid + 1u];
        if (cs >= s1) {
            break;
        }
        uint32_t a = cs > s0 ? cs : s0;
        uint32_t b = ce < s1 ? ce : s1;
        if (a >= b) {
            continue;
        }

        uint32_t cz = cid / nxy;
        uint32_t rem = cid - cz * nxy;
        uint32_t cy = rem / nx;
        uint32_t cx = rem - cy * nx;
        uint32_t nstrips =
            lj_cell_strips(cx, cy, cz, nx, ny, nz, c->cstart, strips);

        for (uint32_t s = a; s < b; s++) {
            float px = spos[s].x, py = spos[s].y, pz = spos[s].z;
            float32x4_t vpx = vdupq_n_f32(px);
            float32x4_t vpy = vdupq_n_f32(py);
            float32x4_t vpz = vdupq_n_f32(pz);
            float32x4_t vacc = vzero;
            float sacc = 0.0f;

            for (uint32_t r = 0u; r < nstrips; r++) {
                uint32_t j = strips[r].j0;
                uint32_t j_end = strips[r].j1;
                for (; j + 4u <= j_end; j += 4u) {
                    float32x4x4_t jp = vld4q_f32(&spos[j].x);
                    float32x4_t dx = neon_min_image_f32(
                        vsubq_f32(vpx, jp.val[0]), vLx, vhLx, vnhLx);
                    float32x4_t dy = neon_min_image_f32(
                        vsubq_f32(vpy, jp.val[1]), vLy, vhLy, vnhLy);
                    float32x4_t dz = neon_min_image_f32(
                        vsubq_f32(vpz, jp.val[2]), vLz, vhLz, vnhLz);
                    float32x4_t r2 = vfmaq_f32(
                        vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    float32x4_t q2 = vmulq_f32(r2, vinvh2);
                    if (c->kernel == BM_NBODY_KDE_EPANECHNIKOV) {
                        float32x4_t w = vmaxq_f32(vzero, vsubq_f32(vone, q2));
                        vacc = vfmaq_f32(vacc, jp.val[3], w);
                    } else {
                        uint32x4_t in2 = vcltq_f32(q2, vfour);
                        if (vmaxvq_u32(in2) == 0u) {
                            continue;
                        }
                        float32x4_t q = vsqrtq_f32(q2);
                        float32x4_t q3 = vmulq_f32(q2, q);
                        float32x4_t w_lo =
                            vfmaq_f32(vfmsq_f32(vone, v15, q2), v075, q3);
                        float32x4_t t = vsubq_f32(vtwo, q);
                        float32x4_t w_hi =
                            vmulq_f32(v025, vmulq_f32(vmulq_f32(t, t), t));
                        uint32x4_t in1 = vcltq_f32(q, vone);
                        float32x4_t w = vbslq_f32(in1, w_lo, w_hi);
                        w = neon_and_f32(w, in2);
                        vacc = vfmaq_f32(vacc, jp.val[3], w);
                    }
                }
                for (; j < j_end; j++) {
                    float dx =
                        scalar_min_image_f32(px - spos[j].x, c->lx, c->hlx);
                    float dy =
                        scalar_min_image_f32(py - spos[j].y, c->ly, c->hly);
                    float dz =
                        scalar_min_image_f32(pz - spos[j].z, c->lz, c->hlz);
                    float q2 = (dx * dx + dy * dy + dz * dz) * c->inv_h2;
                    if (c->kernel == BM_NBODY_KDE_EPANECHNIKOV) {
                        if (q2 < 1.0f) {
                            sacc += spos[j].w * (1.0f - q2);
                        }
                    } else if (q2 < 4.0f) {
                        float q = sqrtf(q2);
                        float w;
                        if (q < 1.0f) {
                            w = 1.0f - 1.5f * q2 + 0.75f * q2 * q;
                        } else {
                            float t = 2.0f - q;
                            w = 0.25f * t * t * t;
                        }
                        sacc += spos[j].w * w;
                    }
                }
            }
            uint32_t out_i = c->write_sorted_order ? s : c->sorig[s];
            c->rho_out[out_i] = c->norm * (vaddvq_f32(vacc) + sacc);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_nbody_kde_direct_range(
    const bm_nbody_kde_desc *desc, const bm_nbody_vec4f *pos_mass,
    float *rho_out, uint32_t i_start, uint32_t i_end, uint32_t threads)
{
    if (i_start >= i_end) {
        return BM_OK;
    }
    uint32_t n = desc->n;
    uint32_t n_pad = (n + 3u) & ~3u;
    size_t arr_b = align64((size_t)n_pad * sizeof(float));
    int slot = -1;
    uint8_t *buf = (uint8_t *)cpu_scratch_borrow(4u * arr_b, &slot);
    if (buf == NULL) {
        return BM_ERR_MEMORY;
    }
    float *sx = (float *)(buf + 0u * arr_b);
    float *sy = (float *)(buf + 1u * arr_b);
    float *sz = (float *)(buf + 2u * arr_b);
    float *sm = (float *)(buf + 3u * arr_b);
    pack_soa_f32(pos_mass, n, n_pad, sx, sy, sz, sm);

    uint64_t pairs = (uint64_t)(i_end - i_start) * (uint64_t)n;
    uint32_t parts = resolve_threads(threads, pairs, 16384u);
    if (parts > i_end - i_start) {
        parts = i_end - i_start;
    }

    float inv_h = 1.0f / desc->h;
    kde_direct_ctx ctx = {
        .sx = sx,
        .sy = sy,
        .sz = sz,
        .sm = sm,
        .rho = rho_out,
        .n_pad = n_pad,
        .i_start = i_start,
        .i_end = i_end,
        .parts = parts,
        .inv_h = inv_h,
        .inv_h2 = inv_h * inv_h,
        .norm = (float)kde_norm_factor(desc->kernel, (double)desc->h),
        .kernel = desc->kernel,
    };
    if (parts <= 1u) {
        kde_direct_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(kde_direct_worker, &ctx, parts);
    }

    cpu_scratch_release(slot, buf);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_nbody_kde_cell_sorted_range(const bm_nbody_kde_desc *desc,
                                   const bm_nbody_vec4f *spos,
                                   const uint32_t *sorig,
                                   const uint32_t *cstart, uint32_t nx,
                                   uint32_t ny, uint32_t nz, uint32_t s_start,
                                   uint32_t s_end, float *rho_out,
                                   int write_sorted_order, uint32_t threads)
{
    if (s_start >= s_end) {
        return BM_OK;
    }
    uint32_t count = s_end - s_start;
    uint32_t parts = resolve_threads(threads, count, 256u);
    if (parts > count) {
        parts = count;
    }
    float inv_h = 1.0f / desc->h;
    kde_cell_ctx ctx = {
        .spos = spos,
        .sorig = sorig,
        .cstart = cstart,
        .rho_out = rho_out,
        .nx = nx,
        .ny = ny,
        .nz = nz,
        .ncells = nx * ny * nz,
        .s_start = s_start,
        .s_end = s_end,
        .parts = parts,
        .write_sorted_order = write_sorted_order,
        .lx = desc->lx,
        .ly = desc->ly,
        .lz = desc->lz,
        .hlx = 0.5f * desc->lx,
        .hly = 0.5f * desc->ly,
        .hlz = 0.5f * desc->lz,
        .inv_h2 = inv_h * inv_h,
        .norm = (float)kde_norm_factor(desc->kernel, (double)desc->h),
        .kernel = desc->kernel,
    };
    if (parts <= 1u) {
        kde_cell_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(kde_cell_worker, &ctx, parts);
    }
    return BM_OK;
}

typedef struct kde_scatter_ctx {
    const float *src;
    const uint32_t *orig;
    float *dst;
    uint32_t count;
    uint32_t parts;
} kde_scatter_ctx;

static void kde_scatter_worker(void *vctx, uint32_t idx)
{
    kde_scatter_ctx *c = (kde_scatter_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->count * idx) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->count * (idx + 1u)) / c->parts);
    for (uint32_t s = i0; s < i1; s++) {
        c->dst[c->orig[s]] = c->src[s];
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_nbody_kde_scatter_rho(const float *sorted_rho,
                             const uint32_t *sorted_orig, float *rho_out,
                             uint32_t count, uint32_t threads)
{
    if (count == 0u) {
        return;
    }
    uint32_t parts = resolve_threads(threads, count, 16384u);
    kde_scatter_ctx ctx = {
        .src = sorted_rho,
        .orig = sorted_orig,
        .dst = rho_out,
        .count = count,
        .parts = parts,
    };
    if (parts <= 1u) {
        kde_scatter_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(kde_scatter_worker, &ctx, parts);
    }
}

bm_status bm_cpu_nbody_kde(const bm_nbody_kde_desc *desc,
                           const bm_nbody_vec4f *pos_mass, float *rho_out,
                           uint32_t threads)
{
    bm_status st = bm_nbody_kde_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_NBODY_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (pos_mass == NULL || rho_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t in_b = (size_t)desc->n * sizeof(bm_nbody_vec4f);
    size_t out_b = (size_t)desc->n * sizeof(float);
    if (ptrs_overlap(pos_mass, in_b, rho_out, out_b)) {
        return BM_ERR_ARG;
    }

    if (desc->lx == 0.0f) {
        return bm_cpu_nbody_kde_direct_range(desc, pos_mass, rho_out, 0u,
                                             desc->n, threads);
    }

    float rc = (desc->kernel == BM_NBODY_KDE_EPANECHNIKOV) ? desc->h
                                                           : (2.0f * desc->h);
    uint32_t nx = 1u, ny = 1u, nz = 1u;
    bm_nbody_lj_grid_dims(desc->lx, desc->ly, desc->lz, rc, desc->n, &nx, &ny,
                          &nz);
    uint32_t ncells = nx * ny * nz;

    size_t spos_b = align64(in_b);
    size_t sorig_b = align64((size_t)desc->n * sizeof(uint32_t));
    size_t cs_b = align64((size_t)(ncells + 1u) * sizeof(uint32_t));
    int slot = -1;
    uint8_t *buf =
        (uint8_t *)cpu_scratch_borrow(spos_b + sorig_b + cs_b, &slot);
    if (buf == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_nbody_vec4f *spos = (bm_nbody_vec4f *)buf;
    uint32_t *sorig = (uint32_t *)(buf + spos_b);
    uint32_t *cstart = (uint32_t *)(buf + spos_b + sorig_b);

    st = bm_cpu_nbody_lj_build_cells(pos_mass, desc->n, desc->lx, desc->ly,
                                     desc->lz, nx, ny, nz, spos, sorig, cstart,
                                     threads);
    if (st == BM_OK) {
        st = bm_cpu_nbody_kde_cell_sorted_range(
            desc, spos, sorig, cstart, nx, ny, nz, 0u, desc->n, rho_out, 0,
            threads);
    }

    cpu_scratch_release(slot, buf);
    return st;
}
