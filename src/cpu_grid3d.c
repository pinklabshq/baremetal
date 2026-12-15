// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/grid3d.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON 3D volumetric compute engine:
//   - Power-of-two 3D C2C/R2C/C2R FFT (Stockham radix-4/2, 4-wide NEON Y/Z)
//   - 7-point & 27-point 3D finite-difference stencils (FP32 and FP64)
//   - Multi-step 3D Heat Diffusion & 2nd/4th/8th-order Acoustic Wave FDTD
//   - 3D Separable volumetric filtering & 3x3x3 / 5x5x5 Depthwise Conv3D

#define GRID3D_PI 3.14159265358979323846264338327950288
#define GRID3D_MAX_BYTES ((size_t)4u << 30)
#define GRID3D_CPU_SCRATCH_SLOTS 4u
#define GRID3D_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)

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
    if (cores > BM_GRID3D_MAX_THREADS) {
        cores = BM_GRID3D_MAX_THREADS;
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
// 4-slot mutex-protected CPU scratch cache (<= 32 MiB cap, destructor cleanup)
// ---------------------------------------------------------------------------

typedef struct grid3d_cpu_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} grid3d_cpu_scratch_slot;

static pthread_mutex_t g_grid3d_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static grid3d_cpu_scratch_slot g_grid3d_scratch[GRID3D_CPU_SCRATCH_SLOTS];

static void *cpu_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= GRID3D_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_grid3d_scratch_lock);
        for (uint32_t i = 0u; i < GRID3D_CPU_SCRATCH_SLOTS; i++) {
            if (!g_grid3d_scratch[i].in_use) {
                if (g_grid3d_scratch[i].cap < bytes) {
                    size_t new_cap = bytes < 262144u ? 262144u : bytes;
                    void *np = realloc(g_grid3d_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_grid3d_scratch_lock);
                        return NULL;
                    }
                    g_grid3d_scratch[i].ptr = np;
                    g_grid3d_scratch[i].cap = new_cap;
                }
                g_grid3d_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_grid3d_scratch[i].ptr;
                pthread_mutex_unlock(&g_grid3d_scratch_lock);
                return res;
            }
        }
        pthread_mutex_unlock(&g_grid3d_scratch_lock);
    }
    return malloc(bytes);
}

static void cpu_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_grid3d_scratch_lock);
        g_grid3d_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_grid3d_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_grid3d_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_grid3d_scratch_lock);
    for (uint32_t i = 0u; i < GRID3D_CPU_SCRATCH_SLOTS; i++) {
        free(g_grid3d_scratch[i].ptr);
        g_grid3d_scratch[i].ptr = NULL;
        g_grid3d_scratch[i].cap = 0u;
        g_grid3d_scratch[i].in_use = 0;
    }
    pthread_mutex_unlock(&g_grid3d_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, and Descriptor Validation Helpers
// ---------------------------------------------------------------------------

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline int valid_bc(bm_grid3d_bc bc)
{
    return bc == BM_GRID3D_BC_ZERO || bc == BM_GRID3D_BC_CLAMP ||
           bc == BM_GRID3D_BC_PERIODIC;
}

static inline int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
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

static inline int bc_map(int idx, uint32_t dim, bm_grid3d_bc bc)
{
    int d = (int)dim;
    if (idx >= 0 && idx < d) {
        return idx;
    }
    if (bc == BM_GRID3D_BC_ZERO) {
        return -1;
    }
    if (bc == BM_GRID3D_BC_CLAMP) {
        return idx < 0 ? 0 : (d - 1);
    }
    int r = idx % d;
    return r < 0 ? (r + d) : r;
}

bm_status bm_grid3d_fft_desc_check(const bm_grid3d_fft_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->dz) || !is_pow2_u32(desc->dy) ||
        !is_pow2_u32(desc->dx) || desc->dz < BM_GRID3D_FFT_MIN_DIM ||
        desc->dz > BM_GRID3D_FFT_MAX_DIM || desc->dy < BM_GRID3D_FFT_MIN_DIM ||
        desc->dy > BM_GRID3D_FFT_MAX_DIM || desc->dx < BM_GRID3D_FFT_MIN_DIM ||
        desc->dx > BM_GRID3D_FFT_MAX_DIM) {
        return BM_ERR_ARG;
    }
    if (desc->dir != BM_GRID3D_FFT_FORWARD &&
        desc->dir != BM_GRID3D_FFT_INVERSE) {
        return BM_ERR_ARG;
    }
    if (desc->scale != BM_GRID3D_FFT_SCALE_NONE &&
        desc->scale != BM_GRID3D_FFT_SCALE_INV_N) {
        return BM_ERR_ARG;
    }
    size_t zy = 0u, v = 0u, bytes = 0u;
    if (mul_size_ovf(desc->dz, desc->dy, &zy) ||
        mul_size_ovf(zy, desc->dx, &v) ||
        mul_size_ovf(v, sizeof(bm_cfloat), &bytes) || bytes > GRID3D_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

size_t bm_grid3d_fft_c2c_bytes(const bm_grid3d_fft_desc *desc)
{
    if (bm_grid3d_fft_desc_check(desc) != BM_OK) {
        return 0u;
    }
    return (size_t)desc->dz * desc->dy * desc->dx * sizeof(bm_cfloat);
}

size_t bm_grid3d_fft_real_bytes(const bm_grid3d_fft_desc *desc)
{
    if (bm_grid3d_fft_desc_check(desc) != BM_OK) {
        return 0u;
    }
    return (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
}

size_t bm_grid3d_fft_r2c_bytes(const bm_grid3d_fft_desc *desc)
{
    if (bm_grid3d_fft_desc_check(desc) != BM_OK) {
        return 0u;
    }
    return (size_t)desc->dz * desc->dy * ((size_t)(desc->dx / 2u) + 1u) *
           sizeof(bm_cfloat);
}

bm_status bm_grid3d_stencil_desc_check(const bm_grid3d_stencil_desc *desc)
{
    if (desc == NULL || !valid_bc(desc->bc)) {
        return BM_ERR_ARG;
    }
    if (desc->dz == 0u || desc->dy == 0u || desc->dx == 0u) {
        return BM_ERR_RANGE;
    }
    size_t zy = 0u, v = 0u, bytes = 0u;
    if (mul_size_ovf(desc->dz, desc->dy, &zy) ||
        mul_size_ovf(zy, desc->dx, &v) ||
        mul_size_ovf(v, sizeof(float), &bytes) || bytes > GRID3D_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_grid3d_heat_desc_check(const bm_grid3d_heat_desc *desc)
{
    if (desc == NULL || !valid_bc(desc->bc)) {
        return BM_ERR_ARG;
    }
    if (desc->dz == 0u || desc->dy == 0u || desc->dx == 0u ||
        desc->n_steps == 0u || !isfinite(desc->alpha)) {
        return BM_ERR_RANGE;
    }
    size_t zy = 0u, v = 0u, bytes = 0u;
    if (mul_size_ovf(desc->dz, desc->dy, &zy) ||
        mul_size_ovf(zy, desc->dx, &v) ||
        mul_size_ovf(v, sizeof(float), &bytes) || bytes > GRID3D_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_grid3d_wave_desc_check(const bm_grid3d_wave_desc *desc)
{
    if (desc == NULL || !valid_bc(desc->bc)) {
        return BM_ERR_ARG;
    }
    if (desc->order != BM_GRID3D_WAVE_ORDER2 &&
        desc->order != BM_GRID3D_WAVE_ORDER4 &&
        desc->order != BM_GRID3D_WAVE_ORDER8) {
        return BM_ERR_ARG;
    }
    if (desc->dz == 0u || desc->dy == 0u || desc->dx == 0u ||
        desc->n_steps == 0u || !isfinite(desc->c2) ||
        !isfinite(desc->damping) || desc->damping < 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t zy = 0u, v = 0u, bytes = 0u;
    if (mul_size_ovf(desc->dz, desc->dy, &zy) ||
        mul_size_ovf(zy, desc->dx, &v) ||
        mul_size_ovf(v, sizeof(float), &bytes) || bytes > GRID3D_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_grid3d_sep_conv_desc_check(const bm_grid3d_sep_conv_desc *desc)
{
    if (desc == NULL || !valid_bc(desc->bc)) {
        return BM_ERR_ARG;
    }
    if (desc->channels == 0u || desc->dz == 0u || desc->dy == 0u ||
        desc->dx == 0u || desc->rx > BM_GRID3D_SEP_MAX_RADIUS ||
        desc->ry > BM_GRID3D_SEP_MAX_RADIUS ||
        desc->rz > BM_GRID3D_SEP_MAX_RADIUS) {
        return BM_ERR_RANGE;
    }
    size_t c = desc->channels, z = desc->dz, y = desc->dy, x = desc->dx;
    size_t t0 = 0u, t1 = 0u, t2 = 0u, bytes = 0u;
    if (mul_size_ovf(c, z, &t0) || mul_size_ovf(t0, y, &t1) ||
        mul_size_ovf(t1, x, &t2) || mul_size_ovf(t2, sizeof(float), &bytes) ||
        bytes > GRID3D_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_grid3d_dw_conv_desc_check(const bm_grid3d_dw_conv_desc *desc)
{
    if (desc == NULL || !valid_bc(desc->bc)) {
        return BM_ERR_ARG;
    }
    if (desc->act != BM_GRID3D_ACT_NONE && desc->act != BM_GRID3D_ACT_RELU &&
        desc->act != BM_GRID3D_ACT_SILU) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->channels == 0u || desc->dz == 0u ||
        desc->dy == 0u || desc->dx == 0u ||
        (desc->ksize != 3u && desc->ksize != 5u)) {
        return BM_ERR_RANGE;
    }
    size_t t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u, bytes = 0u;
    if (mul_size_ovf(desc->batch, desc->channels, &t0) ||
        mul_size_ovf(t0, desc->dz, &t1) || mul_size_ovf(t1, desc->dy, &t2) ||
        mul_size_ovf(t2, desc->dx, &t3) ||
        mul_size_ovf(t3, sizeof(float), &bytes) || bytes > GRID3D_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ===========================================================================
// 1. 10-Core NEON 3D FFT (C2C, R2C, C2R)
// ===========================================================================

// Static precomputed twiddle LUTs for N = 2^lg (lg = 1..9 -> N = 2..512).
// g_fft_tw_re/im[inv][lg][k] = cos/sin((inv ? +1 : -1) * 2*pi * k / N).
static pthread_once_t g_fft_tw_once = PTHREAD_ONCE_INIT;
static float g_fft_tw_re[2][10][512];
static float g_fft_tw_im[2][10][512];

static void init_fft_twiddles(void)
{
    for (int inv = 0; inv < 2; inv++) {
        double sign = inv ? 1.0 : -1.0;
        for (uint32_t lg = 1u; lg <= 9u; lg++) {
            uint32_t n = 1u << lg;
            double step = sign * (2.0 * GRID3D_PI) / (double)n;
            for (uint32_t k = 0u; k < n; k++) {
                double ang = step * (double)k;
                g_fft_tw_re[inv][lg][k] = (float)cos(ang);
                g_fft_tw_im[inv][lg][k] = (float)sin(ang);
            }
        }
    }
}

static inline void ensure_fft_twiddles(void)
{
    pthread_once(&g_fft_tw_once, init_fft_twiddles);
}

// Stockham 1D radix-4/2 FFT on split buffers (re_a[n], im_a[n]) using scratch
// (re_b[n], im_b[n]). Writes result back to (re_a, im_a).
static void fft1d_split_neon(float *re_a, float *im_a, float *re_b, float *im_b,
                             uint32_t n, int inv)
{
    if (n == 1u) {
        return;
    }
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    const float *twr = g_fft_tw_re[inv][lg];
    const float *twi = g_fft_tw_im[inv][lg];
    const uint32_t mask = n - 1u;

    float *sr = re_a, *si = im_a;
    float *dr = re_b, *di = im_b;
    uint32_t m = 1u;
    uint32_t s = n;

    while (s >= 4u) {
        s >>= 2;
        if (m == 1u) {
            for (uint32_t j = 0u; j < s; j++) {
                float r0 = sr[j], i0 = si[j];
                float r1 = sr[j + s], i1 = si[j + s];
                float r2 = sr[j + 2u * s], i2 = si[j + 2u * s];
                float r3 = sr[j + 3u * s], i3 = si[j + 3u * s];
                float a0r = r0 + r2, a0i = i0 + i2;
                float a1r = r0 - r2, a1i = i0 - i2;
                float a2r = r1 + r3, a2i = i1 + i3;
                float a3r = r1 - r3, a3i = i1 - i3;
                uint32_t o = 4u * j;
                dr[o] = a0r + a2r;
                di[o] = a0i + a2i;
                dr[o + 2u] = a0r - a2r;
                di[o + 2u] = a0i - a2i;
                if (!inv) {
                    dr[o + 1u] = a1r + a3i;
                    di[o + 1u] = a1i - a3r;
                    dr[o + 3u] = a1r - a3i;
                    di[o + 3u] = a1i + a3r;
                } else {
                    dr[o + 1u] = a1r - a3i;
                    di[o + 1u] = a1i + a3r;
                    dr[o + 3u] = a1r + a3i;
                    di[o + 3u] = a1i - a3r;
                }
            }
        } else if (m >= 4u) {
            for (uint32_t j = 0u; j < s; j++) {
                const float *p0r = sr + (j + 0u * s) * m;
                const float *p0i = si + (j + 0u * s) * m;
                const float *p1r = sr + (j + 1u * s) * m;
                const float *p1i = si + (j + 1u * s) * m;
                const float *p2r = sr + (j + 2u * s) * m;
                const float *p2i = si + (j + 2u * s) * m;
                const float *p3r = sr + (j + 3u * s) * m;
                const float *p3i = si + (j + 3u * s) * m;
                float *q0r = dr + (4u * j + 0u) * m;
                float *q0i = di + (4u * j + 0u) * m;
                float *q1r = dr + (4u * j + 1u) * m;
                float *q1i = di + (4u * j + 1u) * m;
                float *q2r = dr + (4u * j + 2u) * m;
                float *q2i = di + (4u * j + 2u) * m;
                float *q3r = dr + (4u * j + 3u) * m;
                float *q3i = di + (4u * j + 3u) * m;
                for (uint32_t r = 0u; r < m; r += 4u) {
                    float32x4_t x0r = vld1q_f32(p0r + r);
                    float32x4_t x0i = vld1q_f32(p0i + r);
                    float32x4_t t1r = vld1q_f32(p1r + r);
                    float32x4_t t1i = vld1q_f32(p1i + r);
                    float32x4_t t2r = vld1q_f32(p2r + r);
                    float32x4_t t2i = vld1q_f32(p2i + r);
                    float32x4_t t3r = vld1q_f32(p3r + r);
                    float32x4_t t3i = vld1q_f32(p3i + r);

                    uint32_t k0 = (r + 0u) * s;
                    uint32_t k1 = (r + 1u) * s;
                    uint32_t k2 = (r + 2u) * s;
                    uint32_t k3 = (r + 3u) * s;

                    float wr1_a[4] = {twr[k0 & mask], twr[k1 & mask],
                                      twr[k2 & mask], twr[k3 & mask]};
                    float wi1_a[4] = {twi[k0 & mask], twi[k1 & mask],
                                      twi[k2 & mask], twi[k3 & mask]};
                    float wr2_a[4] = {twr[(2u * k0) & mask],
                                      twr[(2u * k1) & mask],
                                      twr[(2u * k2) & mask],
                                      twr[(2u * k3) & mask]};
                    float wi2_a[4] = {twi[(2u * k0) & mask],
                                      twi[(2u * k1) & mask],
                                      twi[(2u * k2) & mask],
                                      twi[(2u * k3) & mask]};
                    float wr3_a[4] = {twr[(3u * k0) & mask],
                                      twr[(3u * k1) & mask],
                                      twr[(3u * k2) & mask],
                                      twr[(3u * k3) & mask]};
                    float wi3_a[4] = {twi[(3u * k0) & mask],
                                      twi[(3u * k1) & mask],
                                      twi[(3u * k2) & mask],
                                      twi[(3u * k3) & mask]};

                    float32x4_t w1r = vld1q_f32(wr1_a), w1i = vld1q_f32(wi1_a);
                    float32x4_t w2r = vld1q_f32(wr2_a), w2i = vld1q_f32(wi2_a);
                    float32x4_t w3r = vld1q_f32(wr3_a), w3i = vld1q_f32(wi3_a);

                    float32x4_t x1r =
                        vfmsq_f32(vmulq_f32(t1r, w1r), t1i, w1i);
                    float32x4_t x1i =
                        vfmaq_f32(vmulq_f32(t1r, w1i), t1i, w1r);
                    float32x4_t x2r =
                        vfmsq_f32(vmulq_f32(t2r, w2r), t2i, w2i);
                    float32x4_t x2i =
                        vfmaq_f32(vmulq_f32(t2r, w2i), t2i, w2r);
                    float32x4_t x3r =
                        vfmsq_f32(vmulq_f32(t3r, w3r), t3i, w3i);
                    float32x4_t x3i =
                        vfmaq_f32(vmulq_f32(t3r, w3i), t3i, w3r);

                    float32x4_t a0r = vaddq_f32(x0r, x2r);
                    float32x4_t a0i = vaddq_f32(x0i, x2i);
                    float32x4_t a1r = vsubq_f32(x0r, x2r);
                    float32x4_t a1i = vsubq_f32(x0i, x2i);
                    float32x4_t a2r = vaddq_f32(x1r, x3r);
                    float32x4_t a2i = vaddq_f32(x1i, x3i);
                    float32x4_t a3r = vsubq_f32(x1r, x3r);
                    float32x4_t a3i = vsubq_f32(x1i, x3i);

                    vst1q_f32(q0r + r, vaddq_f32(a0r, a2r));
                    vst1q_f32(q0i + r, vaddq_f32(a0i, a2i));
                    vst1q_f32(q2r + r, vsubq_f32(a0r, a2r));
                    vst1q_f32(q2i + r, vsubq_f32(a0i, a2i));
                    if (!inv) {
                        vst1q_f32(q1r + r, vaddq_f32(a1r, a3i));
                        vst1q_f32(q1i + r, vsubq_f32(a1i, a3r));
                        vst1q_f32(q3r + r, vsubq_f32(a1r, a3i));
                        vst1q_f32(q3i + r, vaddq_f32(a1i, a3r));
                    } else {
                        vst1q_f32(q1r + r, vsubq_f32(a1r, a3i));
                        vst1q_f32(q1i + r, vaddq_f32(a1i, a3r));
                        vst1q_f32(q3r + r, vaddq_f32(a1r, a3i));
                        vst1q_f32(q3i + r, vsubq_f32(a1i, a3r));
                    }
                }
            }
        } else {
            // m == 2
            for (uint32_t j = 0u; j < s; j++) {
                for (uint32_t r = 0u; r < m; r++) {
                    uint32_t k = r * s;
                    float r0 = sr[(j + 0u * s) * m + r];
                    float i0 = si[(j + 0u * s) * m + r];
                    float t1r = sr[(j + 1u * s) * m + r];
                    float t1i = si[(j + 1u * s) * m + r];
                    float t2r = sr[(j + 2u * s) * m + r];
                    float t2i = si[(j + 2u * s) * m + r];
                    float t3r = sr[(j + 3u * s) * m + r];
                    float t3i = si[(j + 3u * s) * m + r];

                    float w1r = twr[k & mask], w1i = twi[k & mask];
                    float w2r = twr[(2u * k) & mask],
                          w2i = twi[(2u * k) & mask];
                    float w3r = twr[(3u * k) & mask],
                          w3i = twi[(3u * k) & mask];
                    float r1 = fmaf(t1r, w1r, -t1i * w1i);
                    float i1 = fmaf(t1r, w1i, t1i * w1r);
                    float r2 = fmaf(t2r, w2r, -t2i * w2i);
                    float i2 = fmaf(t2r, w2i, t2i * w2r);
                    float r3 = fmaf(t3r, w3r, -t3i * w3i);
                    float i3 = fmaf(t3r, w3i, t3i * w3r);

                    float a0r = r0 + r2, a0i = i0 + i2;
                    float a1r = r0 - r2, a1i = i0 - i2;
                    float a2r = r1 + r3, a2i = i1 + i3;
                    float a3r = r1 - r3, a3i = i1 - i3;
                    uint32_t ob = 4u * j * m + r;
                    dr[ob + 0u * m] = a0r + a2r;
                    di[ob + 0u * m] = a0i + a2i;
                    dr[ob + 2u * m] = a0r - a2r;
                    di[ob + 2u * m] = a0i - a2i;
                    if (!inv) {
                        dr[ob + 1u * m] = a1r + a3i;
                        di[ob + 1u * m] = a1i - a3r;
                        dr[ob + 3u * m] = a1r - a3i;
                        di[ob + 3u * m] = a1i + a3r;
                    } else {
                        dr[ob + 1u * m] = a1r - a3i;
                        di[ob + 1u * m] = a1i + a3r;
                        dr[ob + 3u * m] = a1r + a3i;
                        di[ob + 3u * m] = a1i - a3r;
                    }
                }
            }
        }
        m <<= 2;
        float *tr = sr;
        sr = dr;
        dr = tr;
        float *ti = si;
        si = di;
        di = ti;
    }

    if (s == 2u) {
        // Final radix-2 stage (s becomes 1, m = n / 2)
        for (uint32_t r = 0u; r < m; r++) {
            float r0 = sr[r], i0 = si[r];
            float t1r = sr[m + r], t1i = si[m + r];
            float wr = twr[r], wi = twi[r];
            float r1 = fmaf(t1r, wr, -t1i * wi);
            float i1 = fmaf(t1r, wi, t1i * wr);
            dr[r] = r0 + r1;
            di[r] = i0 + i1;
            dr[m + r] = r0 - r1;
            di[m + r] = i0 - i1;
        }
        float *tr = sr;
        sr = dr;
        dr = tr;
        float *ti = si;
        si = di;
        di = ti;
    }

    if (sr != re_a) {
        memcpy(re_a, sr, n * sizeof(float));
        memcpy(im_a, si, n * sizeof(float));
    }
}

// 4-wide NEON Stockham 1D FFT operating on 4 adjacent pencils simultaneously.
// re_a[n], im_a[n], re_b[n], im_b[n] are float32x4_t arrays in L1 stack.
static void fft1d_vec4_neon(float32x4_t *re_a, float32x4_t *im_a,
                            float32x4_t *re_b, float32x4_t *im_b, uint32_t n,
                            int inv)
{
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    const float *twr = g_fft_tw_re[inv][lg];
    const float *twi = g_fft_tw_im[inv][lg];
    const uint32_t mask = n - 1u;

    float32x4_t *sr = re_a, *si = im_a;
    float32x4_t *dr = re_b, *di = im_b;
    uint32_t m = 1u;
    uint32_t s = n;

    while (s >= 4u) {
        s >>= 2;
        if (m == 1u) {
            for (uint32_t j = 0u; j < s; j++) {
                float32x4_t r0 = sr[j], i0 = si[j];
                float32x4_t r1 = sr[j + s], i1 = si[j + s];
                float32x4_t r2 = sr[j + 2u * s], i2 = si[j + 2u * s];
                float32x4_t r3 = sr[j + 3u * s], i3 = si[j + 3u * s];
                float32x4_t a0r = vaddq_f32(r0, r2), a0i = vaddq_f32(i0, i2);
                float32x4_t a1r = vsubq_f32(r0, r2), a1i = vsubq_f32(i0, i2);
                float32x4_t a2r = vaddq_f32(r1, r3), a2i = vaddq_f32(i1, i3);
                float32x4_t a3r = vsubq_f32(r1, r3), a3i = vsubq_f32(i1, i3);
                uint32_t o = 4u * j;
                dr[o] = vaddq_f32(a0r, a2r);
                di[o] = vaddq_f32(a0i, a2i);
                dr[o + 2u] = vsubq_f32(a0r, a2r);
                di[o + 2u] = vsubq_f32(a0i, a2i);
                if (!inv) {
                    dr[o + 1u] = vaddq_f32(a1r, a3i);
                    di[o + 1u] = vsubq_f32(a1i, a3r);
                    dr[o + 3u] = vsubq_f32(a1r, a3i);
                    di[o + 3u] = vaddq_f32(a1i, a3r);
                } else {
                    dr[o + 1u] = vsubq_f32(a1r, a3i);
                    di[o + 1u] = vaddq_f32(a1i, a3r);
                    dr[o + 3u] = vaddq_f32(a1r, a3i);
                    di[o + 3u] = vsubq_f32(a1i, a3r);
                }
            }
        } else {
            for (uint32_t r = 0u; r < m; r++) {
                uint32_t k = r * s;
                float32x4_t w1r = vdupq_n_f32(twr[k & mask]);
                float32x4_t w1i = vdupq_n_f32(twi[k & mask]);
                float32x4_t w2r = vdupq_n_f32(twr[(2u * k) & mask]);
                float32x4_t w2i = vdupq_n_f32(twi[(2u * k) & mask]);
                float32x4_t w3r = vdupq_n_f32(twr[(3u * k) & mask]);
                float32x4_t w3i = vdupq_n_f32(twi[(3u * k) & mask]);
                for (uint32_t j = 0u; j < s; j++) {
                    float32x4_t r0 = sr[(j + 0u * s) * m + r];
                    float32x4_t i0 = si[(j + 0u * s) * m + r];
                    float32x4_t t1r = sr[(j + 1u * s) * m + r];
                    float32x4_t t1i = si[(j + 1u * s) * m + r];
                    float32x4_t t2r = sr[(j + 2u * s) * m + r];
                    float32x4_t t2i = si[(j + 2u * s) * m + r];
                    float32x4_t t3r = sr[(j + 3u * s) * m + r];
                    float32x4_t t3i = si[(j + 3u * s) * m + r];

                    float32x4_t r1 = vfmsq_f32(vmulq_f32(t1r, w1r), t1i, w1i);
                    float32x4_t i1 = vfmaq_f32(vmulq_f32(t1r, w1i), t1i, w1r);
                    float32x4_t r2 = vfmsq_f32(vmulq_f32(t2r, w2r), t2i, w2i);
                    float32x4_t i2 = vfmaq_f32(vmulq_f32(t2r, w2i), t2i, w2r);
                    float32x4_t r3 = vfmsq_f32(vmulq_f32(t3r, w3r), t3i, w3i);
                    float32x4_t i3 = vfmaq_f32(vmulq_f32(t3r, w3i), t3i, w3r);

                    float32x4_t a0r = vaddq_f32(r0, r2);
                    float32x4_t a0i = vaddq_f32(i0, i2);
                    float32x4_t a1r = vsubq_f32(r0, r2);
                    float32x4_t a1i = vsubq_f32(i0, i2);
                    float32x4_t a2r = vaddq_f32(r1, r3);
                    float32x4_t a2i = vaddq_f32(i1, i3);
                    float32x4_t a3r = vsubq_f32(r1, r3);
                    float32x4_t a3i = vsubq_f32(i1, i3);
                    uint32_t ob = 4u * j * m + r;
                    dr[ob + 0u * m] = vaddq_f32(a0r, a2r);
                    di[ob + 0u * m] = vaddq_f32(a0i, a2i);
                    dr[ob + 2u * m] = vsubq_f32(a0r, a2r);
                    di[ob + 2u * m] = vsubq_f32(a0i, a2i);
                    if (!inv) {
                        dr[ob + 1u * m] = vaddq_f32(a1r, a3i);
                        di[ob + 1u * m] = vsubq_f32(a1i, a3r);
                        dr[ob + 3u * m] = vsubq_f32(a1r, a3i);
                        di[ob + 3u * m] = vaddq_f32(a1i, a3r);
                    } else {
                        dr[ob + 1u * m] = vsubq_f32(a1r, a3i);
                        di[ob + 1u * m] = vaddq_f32(a1i, a3r);
                        dr[ob + 3u * m] = vaddq_f32(a1r, a3i);
                        di[ob + 3u * m] = vsubq_f32(a1i, a3r);
                    }
                }
            }
        }
        m <<= 2;
        float32x4_t *tr = sr;
        sr = dr;
        dr = tr;
        float32x4_t *ti = si;
        si = di;
        di = ti;
    }

    if (s == 2u) {
        for (uint32_t r = 0u; r < m; r++) {
            float32x4_t r0 = sr[r], i0 = si[r];
            float32x4_t t1r = sr[m + r], t1i = si[m + r];
            float32x4_t wr = vdupq_n_f32(twr[r]);
            float32x4_t wi = vdupq_n_f32(twi[r]);
            float32x4_t r1 = vfmsq_f32(vmulq_f32(t1r, wr), t1i, wi);
            float32x4_t i1 = vfmaq_f32(vmulq_f32(t1r, wi), t1i, wr);
            dr[r] = vaddq_f32(r0, r1);
            di[r] = vaddq_f32(i0, i1);
            dr[m + r] = vsubq_f32(r0, r1);
            di[m + r] = vsubq_f32(i0, i1);
        }
        float32x4_t *tr = sr;
        sr = dr;
        dr = tr;
        float32x4_t *ti = si;
        si = di;
        di = ti;
    }

    if (sr != re_a) {
        memcpy(re_a, sr, n * sizeof(float32x4_t));
        memcpy(im_a, si, n * sizeof(float32x4_t));
    }
}

static void fft_load_cfloat_split(const bm_cfloat *src, float *re, float *im,
                                  uint32_t n)
{
    uint32_t x = 0u;
    for (; x + 4u <= n; x += 4u) {
        float32x4x2_t v = vld2q_f32((const float *)(src + x));
        vst1q_f32(re + x, v.val[0]);
        vst1q_f32(im + x, v.val[1]);
    }
    for (; x < n; x++) {
        re[x] = src[x].re;
        im[x] = src[x].im;
    }
}

static void fft_store_cfloat_split(bm_cfloat *dst, const float *re,
                                   const float *im, uint32_t n, float scale)
{
    uint32_t x = 0u;
    if (scale == 1.0f) {
        for (; x + 4u <= n; x += 4u) {
            float32x4x2_t v;
            v.val[0] = vld1q_f32(re + x);
            v.val[1] = vld1q_f32(im + x);
            vst2q_f32((float *)(dst + x), v);
        }
        for (; x < n; x++) {
            dst[x].re = re[x];
            dst[x].im = im[x];
        }
    } else {
        float32x4_t vs = vdupq_n_f32(scale);
        for (; x + 4u <= n; x += 4u) {
            float32x4x2_t v;
            v.val[0] = vmulq_f32(vld1q_f32(re + x), vs);
            v.val[1] = vmulq_f32(vld1q_f32(im + x), vs);
            vst2q_f32((float *)(dst + x), v);
        }
        for (; x < n; x++) {
            dst[x].re = re[x] * scale;
            dst[x].im = im[x] * scale;
        }
    }
}

// Run Y-axis FFT on one Z-slab buf[dy, stride_x] in-place.
static void fft_y_slab_inplace(bm_cfloat *slab, uint32_t dy, uint32_t stride_x,
                               int inv)
{
    float32x4_t vre_a[512], vim_a[512], vre_b[512], vim_b[512];
    uint32_t x = 0u;
    for (; x + 4u <= stride_x; x += 4u) {
        for (uint32_t y = 0u; y < dy; y++) {
            float32x4x2_t v =
                vld2q_f32((const float *)(slab + (size_t)y * stride_x + x));
            vre_a[y] = v.val[0];
            vim_a[y] = v.val[1];
        }
        fft1d_vec4_neon(vre_a, vim_a, vre_b, vim_b, dy, inv);
        for (uint32_t y = 0u; y < dy; y++) {
            float32x4x2_t v;
            v.val[0] = vre_a[y];
            v.val[1] = vim_a[y];
            vst2q_f32((float *)(slab + (size_t)y * stride_x + x), v);
        }
    }
    if (x < stride_x) {
        float sre_a[512], sim_a[512], sre_b[512], sim_b[512];
        for (; x < stride_x; x++) {
            for (uint32_t y = 0u; y < dy; y++) {
                bm_cfloat c = slab[(size_t)y * stride_x + x];
                sre_a[y] = c.re;
                sim_a[y] = c.im;
            }
            fft1d_split_neon(sre_a, sim_a, sre_b, sim_b, dy, inv);
            for (uint32_t y = 0u; y < dy; y++) {
                slab[(size_t)y * stride_x + x].re = sre_a[y];
                slab[(size_t)y * stride_x + x].im = sim_a[y];
            }
        }
    }
}

// Hidden whole-machine helpers:
// kind: 0 = C2C (in: cfloat -> out: cfloat, X then Y)
//       1 = R2C (in: float  -> out: cfloat [dx/2+1], R2C-X then Y)
//       2 = C2R (in: cfloat [dx/2+1] -> out: float [dx], Y then C2R-X with scale)
typedef struct fft_xy_ctx {
    const bm_grid3d_fft_desc *desc;
    const void *in;
    void *out;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
    int kind;
    float scale;
} fft_xy_ctx;

static void fft_xy_part(void *vctx, uint32_t idx)
{
    const fft_xy_ctx *c = (const fft_xy_ctx *)vctx;
    const uint32_t dz_cnt = c->z_end - c->z_start;
    const uint32_t z0 = c->z_start + (uint32_t)(((uint64_t)dz_cnt * idx) / c->parts);
    const uint32_t z1 =
        c->z_start + (uint32_t)(((uint64_t)dz_cnt * (idx + 1u)) / c->parts);
    if (z0 >= z1) {
        return;
    }
    const uint32_t dy = c->desc->dy;
    const uint32_t dx = c->desc->dx;
    const int inv = (c->desc->dir == BM_GRID3D_FFT_INVERSE);
    float re_a[512], im_a[512], re_b[512], im_b[512];

    if (c->kind == 0) {
        // C2C: X-FFT then Y-FFT on Z-slabs [z0, z1)
        const bm_cfloat *in_c = (const bm_cfloat *)c->in;
        bm_cfloat *out_c = (bm_cfloat *)c->out;
        const size_t plane = (size_t)dy * dx;
        for (uint32_t z = z0; z < z1; z++) {
            const bm_cfloat *src_p = in_c + (size_t)z * plane;
            bm_cfloat *dst_p = out_c + (size_t)z * plane;
            for (uint32_t y = 0u; y < dy; y++) {
                fft_load_cfloat_split(src_p + (size_t)y * dx, re_a, im_a, dx);
                fft1d_split_neon(re_a, im_a, re_b, im_b, dx, inv);
                fft_store_cfloat_split(dst_p + (size_t)y * dx, re_a, im_a, dx,
                                       1.0f);
            }
            fft_y_slab_inplace(dst_p, dy, dx, inv);
        }
    } else if (c->kind == 1) {
        // R2C: real X-FFT -> [dx/2 + 1] complex, then Y-FFT
        const float *in_r = (const float *)c->in;
        bm_cfloat *out_c = (bm_cfloat *)c->out;
        const uint32_t m = dx >> 1;
        const uint32_t hx = m + 1u;
        const size_t plane_in = (size_t)dy * dx;
        const size_t plane_out = (size_t)dy * hx;
        const uint32_t lg_dx = (uint32_t)__builtin_ctz(dx);
        const float *twr = g_fft_tw_re[0][lg_dx];
        const float *twi = g_fft_tw_im[0][lg_dx];

        for (uint32_t z = z0; z < z1; z++) {
            const float *src_p = in_r + (size_t)z * plane_in;
            bm_cfloat *dst_p = out_c + (size_t)z * plane_out;
            for (uint32_t y = 0u; y < dy; y++) {
                const float *row = src_p + (size_t)y * dx;
                bm_cfloat *orow = dst_p + (size_t)y * hx;
                if (dx == 2u) {
                    orow[0].re = row[0] + row[1];
                    orow[0].im = 0.0f;
                    orow[1].re = row[0] - row[1];
                    orow[1].im = 0.0f;
                } else {
                    for (uint32_t k = 0u; k < m; k++) {
                        re_a[k] = row[2u * k];
                        im_a[k] = row[2u * k + 1u];
                    }
                    fft1d_split_neon(re_a, im_a, re_b, im_b, m, 0);
                    orow[0].re = re_a[0] + im_a[0];
                    orow[0].im = 0.0f;
                    orow[m].re = re_a[0] - im_a[0];
                    orow[m].im = 0.0f;
                    for (uint32_t k = 1u; k < m; k++) {
                        uint32_t mk = m - k;
                        float er = 0.5f * (re_a[k] + re_a[mk]);
                        float ei = 0.5f * (im_a[k] - im_a[mk]);
                        float or_ = 0.5f * (im_a[k] + im_a[mk]);
                        float oi = -0.5f * (re_a[k] - re_a[mk]);
                        float wr = twr[k], wi = twi[k];
                        float tr = fmaf(or_, wr, -oi * wi);
                        float ti = fmaf(or_, wi, oi * wr);
                        orow[k].re = er + tr;
                        orow[k].im = ei + ti;
                    }
                }
            }
            fft_y_slab_inplace(dst_p, dy, hx, 0);
        }
    } else {
        // C2R: Y-FFT (inverse) on [dx/2+1] then C2R X-FFT -> [dx] real (scaled)
        // in_buf is modified in-place if in == scratch, else we copy row by row
        // via a local slab? Here caller passes tmp_c2r[dz, dy, hx] which is
        // disjoint from float *out and can be modified in-place along Y!
        bm_cfloat *tmp_c = (bm_cfloat *)c->in;
        float *out_r = (float *)c->out;
        const uint32_t m = dx >> 1;
        const uint32_t hx = m + 1u;
        const size_t plane_in = (size_t)dy * hx;
        const size_t plane_out = (size_t)dy * dx;
        const uint32_t lg_dx = (uint32_t)__builtin_ctz(dx);
        const float *twr = g_fft_tw_re[1][lg_dx];
        const float *twi = g_fft_tw_im[1][lg_dx];
        const float sc = c->scale;

        for (uint32_t z = z0; z < z1; z++) {
            bm_cfloat *src_p = tmp_c + (size_t)z * plane_in;
            float *dst_p = out_r + (size_t)z * plane_out;
            fft_y_slab_inplace(src_p, dy, hx, 1);
            for (uint32_t y = 0u; y < dy; y++) {
                const bm_cfloat *irow = src_p + (size_t)y * hx;
                float *orow = dst_p + (size_t)y * dx;
                if (dx == 2u) {
                    orow[0] = (irow[0].re + irow[1].re) * sc;
                    orow[1] = (irow[0].re - irow[1].re) * sc;
                } else {
                    for (uint32_t k = 0u; k < m; k++) {
                        uint32_t mk = m - k;
                        float er = irow[k].re + irow[mk].re;
                        float ei = irow[k].im - irow[mk].im;
                        float dr = irow[k].re - irow[mk].re;
                        float di = irow[k].im + irow[mk].im;
                        float wr = twr[k], wi = twi[k];
                        float or_ = fmaf(dr, wr, -di * wi);
                        float oi = fmaf(dr, wi, di * wr);
                        re_a[k] = er - oi;
                        im_a[k] = ei + or_;
                    }
                    fft1d_split_neon(re_a, im_a, re_b, im_b, m, 1);
                    if (sc == 1.0f) {
                        for (uint32_t k = 0u; k < m; k++) {
                            orow[2u * k] = re_a[k];
                            orow[2u * k + 1u] = im_a[k];
                        }
                    } else {
                        for (uint32_t k = 0u; k < m; k++) {
                            orow[2u * k] = re_a[k] * sc;
                            orow[2u * k + 1u] = im_a[k] * sc;
                        }
                    }
                }
            }
        }
    }
}

typedef struct fft_z_ctx {
    const bm_cfloat *in;
    bm_cfloat *out;
    uint32_t dz;
    uint32_t dy;
    uint32_t stride_x;
    uint32_t x_start;
    uint32_t x_end;
    uint32_t parts;
    int inv;
    float scale;
} fft_z_ctx;

static void fft_z_part(void *vctx, uint32_t idx)
{
    const fft_z_ctx *c = (const fft_z_ctx *)vctx;
    const uint32_t y0 = (uint32_t)(((uint64_t)c->dy * idx) / c->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)c->dy * (idx + 1u)) / c->parts);
    if (y0 >= y1 || c->x_start >= c->x_end) {
        return;
    }
    const uint32_t dz = c->dz;
    const size_t plane = (size_t)c->dy * c->stride_x;
    const float sc = c->scale;
    const float32x4_t vsc = vdupq_n_f32(sc);

    float32x4_t vre_a[512], vim_a[512], vre_b[512], vim_b[512];
    float sre_a[512], sim_a[512], sre_b[512], sim_b[512];

    for (uint32_t y = y0; y < y1; y++) {
        const size_t yoff = (size_t)y * c->stride_x;
        uint32_t x = c->x_start;
        for (; x + 4u <= c->x_end; x += 4u) {
            for (uint32_t z = 0u; z < dz; z++) {
                float32x4x2_t v = vld2q_f32(
                    (const float *)(c->in + (size_t)z * plane + yoff + x));
                vre_a[z] = v.val[0];
                vim_a[z] = v.val[1];
            }
            fft1d_vec4_neon(vre_a, vim_a, vre_b, vim_b, dz, c->inv);
            if (sc == 1.0f) {
                for (uint32_t z = 0u; z < dz; z++) {
                    float32x4x2_t v;
                    v.val[0] = vre_a[z];
                    v.val[1] = vim_a[z];
                    vst2q_f32((float *)(c->out + (size_t)z * plane + yoff + x),
                              v);
                }
            } else {
                for (uint32_t z = 0u; z < dz; z++) {
                    float32x4x2_t v;
                    v.val[0] = vmulq_f32(vre_a[z], vsc);
                    v.val[1] = vmulq_f32(vim_a[z], vsc);
                    vst2q_f32((float *)(c->out + (size_t)z * plane + yoff + x),
                              v);
                }
            }
        }
        for (; x < c->x_end; x++) {
            for (uint32_t z = 0u; z < dz; z++) {
                bm_cfloat v = c->in[(size_t)z * plane + yoff + x];
                sre_a[z] = v.re;
                sim_a[z] = v.im;
            }
            fft1d_split_neon(sre_a, sim_a, sre_b, sim_b, dz, c->inv);
            for (uint32_t z = 0u; z < dz; z++) {
                c->out[(size_t)z * plane + yoff + x].re = sre_a[z] * sc;
                c->out[(size_t)z * plane + yoff + x].im = sim_a[z] * sc;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_fft_xy_slabs(
    const bm_grid3d_fft_desc *desc, const void *in, void *out, int kind,
    float scale, uint32_t z_start, uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    ensure_fft_twiddles();
    uint32_t zcnt = z_end - z_start;
    uint32_t parts = resolve_threads(threads, zcnt, 1u);
    fft_xy_ctx ctx = {desc, in, out, z_start, z_end, parts, kind, scale};
    if (parts <= 1u) {
        fft_xy_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(fft_xy_part, &ctx, parts);
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_fft_z_cols(
    const bm_cfloat *in, bm_cfloat *out, uint32_t dz, uint32_t dy,
    uint32_t stride_x, int inv, float scale, uint32_t x_start, uint32_t x_end,
    uint32_t threads)
{
    if (x_start >= x_end) {
        return BM_OK;
    }
    ensure_fft_twiddles();
    uint32_t parts = resolve_threads(threads, dy, 1u);
    fft_z_ctx ctx = {in,      out,   dz,  dy,    stride_x,
                     x_start, x_end, parts, inv, scale};
    if (parts <= 1u) {
        fft_z_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(fft_z_part, &ctx, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_grid3d_fft_c2c(const bm_grid3d_fft_desc *desc,
                                const bm_cfloat *in, bm_cfloat *out,
                                uint32_t threads)
{
    bm_status st = bm_grid3d_fft_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    size_t bytes = bm_grid3d_fft_c2c_bytes(desc);
    if (ranges_partial_overlap(in, bytes, out, bytes)) {
        return BM_ERR_ARG;
    }
    float scale =
        desc->scale == BM_GRID3D_FFT_SCALE_INV_N
            ? (float)(1.0 / ((double)desc->dz * desc->dy * desc->dx))
            : 1.0f;
    bm_cpu_grid3d_fft_xy_slabs(desc, in, out, 0, 1.0f, 0u, desc->dz, threads);
    bm_cpu_grid3d_fft_z_cols(out, out, desc->dz, desc->dy, desc->dx,
                             desc->dir == BM_GRID3D_FFT_INVERSE, scale, 0u,
                             desc->dx, threads);
    return BM_OK;
}

bm_status bm_cpu_grid3d_fft_r2c(const bm_grid3d_fft_desc *desc, const float *in,
                                bm_cfloat *out, uint32_t threads)
{
    bm_status st = bm_grid3d_fft_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->dir != BM_GRID3D_FFT_FORWARD || in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    size_t in_b = bm_grid3d_fft_real_bytes(desc);
    size_t out_b = bm_grid3d_fft_r2c_bytes(desc);
    if (ranges_overlap(in, in_b, out, out_b)) {
        return BM_ERR_ARG;
    }
    uint32_t hx = desc->dx / 2u + 1u;
    float scale =
        desc->scale == BM_GRID3D_FFT_SCALE_INV_N
            ? (float)(1.0 / ((double)desc->dz * desc->dy * desc->dx))
            : 1.0f;
    bm_cpu_grid3d_fft_xy_slabs(desc, in, out, 1, 1.0f, 0u, desc->dz, threads);
    bm_cpu_grid3d_fft_z_cols(out, out, desc->dz, desc->dy, hx, 0, scale, 0u, hx,
                             threads);
    return BM_OK;
}

bm_status bm_cpu_grid3d_fft_c2r(const bm_grid3d_fft_desc *desc,
                                const bm_cfloat *in, float *out,
                                uint32_t threads)
{
    bm_status st = bm_grid3d_fft_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->dir != BM_GRID3D_FFT_INVERSE || in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    size_t in_b = bm_grid3d_fft_r2c_bytes(desc);
    size_t out_b = bm_grid3d_fft_real_bytes(desc);
    if (ranges_overlap(in, in_b, out, out_b)) {
        return BM_ERR_ARG;
    }
    int slot = -1;
    bm_cfloat *tmp = (bm_cfloat *)cpu_scratch_borrow(in_b, &slot);
    if (tmp == NULL) {
        return BM_ERR_MEMORY;
    }
    uint32_t hx = desc->dx / 2u + 1u;
    float scale =
        desc->scale == BM_GRID3D_FFT_SCALE_INV_N
            ? (float)(1.0 / ((double)desc->dz * desc->dy * desc->dx))
            : 1.0f;
    bm_cpu_grid3d_fft_z_cols(in, tmp, desc->dz, desc->dy, hx, 1, 1.0f, 0u, hx,
                             threads);
    bm_cpu_grid3d_fft_xy_slabs(desc, tmp, out, 2, scale, 0u, desc->dz, threads);
    cpu_scratch_release(slot, tmp);
    return BM_OK;
}

// ===========================================================================
// 2. 7-Point & 27-Point 3D Finite-Difference Stencils (FP32 & FP64)
// ===========================================================================

typedef struct stencil7_f32_ctx {
    const bm_grid3d_stencil_desc *desc;
    const float *in;
    float *out;
    float w[7];
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} stencil7_f32_ctx;

static void stencil7_f32_part(void *vctx, uint32_t idx)
{
    const stencil7_f32_ctx *c = (const stencil7_f32_ctx *)vctx;
    const uint32_t dz_cnt = c->z_end - c->z_start;
    const uint32_t z0 =
        c->z_start + (uint32_t)(((uint64_t)dz_cnt * idx) / c->parts);
    const uint32_t z1 =
        c->z_start + (uint32_t)(((uint64_t)dz_cnt * (idx + 1u)) / c->parts);
    if (z0 >= z1) {
        return;
    }
    const uint32_t dz = c->desc->dz;
    const uint32_t dy = c->desc->dy;
    const uint32_t dx = c->desc->dx;
    const bm_grid3d_bc bc = c->desc->bc;
    const size_t plane = (size_t)dy * dx;

    const float w0 = c->w[0], w1 = c->w[1], w2 = c->w[2], w3 = c->w[3];
    const float w4 = c->w[4], w5 = c->w[5], w6 = c->w[6];
    const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1);
    const float32x4_t vw2 = vdupq_n_f32(w2), vw3 = vdupq_n_f32(w3);
    const float32x4_t vw4 = vdupq_n_f32(w4), vw5 = vdupq_n_f32(w5);
    const float32x4_t vw6 = vdupq_n_f32(w6);

    for (uint32_t z = z0; z < z1; z++) {
        int zm_i = bc_map((int)z - 1, dz, bc);
        int zp_i = bc_map((int)z + 1, dz, bc);
        const float *pz_c = c->in + (size_t)z * plane;
        const float *pz_m = zm_i >= 0 ? (c->in + (size_t)zm_i * plane) : NULL;
        const float *pz_p = zp_i >= 0 ? (c->in + (size_t)zp_i * plane) : NULL;
        float *po_z = c->out + (size_t)z * plane;

        for (uint32_t y = 0u; y < dy; y++) {
            int ym_i = bc_map((int)y - 1, dy, bc);
            int yp_i = bc_map((int)y + 1, dy, bc);
            const float *rc = pz_c + (size_t)y * dx;
            const float *rym = ym_i >= 0 ? (pz_c + (size_t)ym_i * dx) : NULL;
            const float *ryp = yp_i >= 0 ? (pz_c + (size_t)yp_i * dx) : NULL;
            const float *rzm = pz_m != NULL ? (pz_m + (size_t)y * dx) : NULL;
            const float *rzp = pz_p != NULL ? (pz_p + (size_t)y * dx) : NULL;
            float *dst = po_z + (size_t)y * dx;

            // x = 0
            {
                int xm_i = bc_map(-1, dx, bc);
                int xp_i = bc_map(1, dx, bc);
                float acc = w0 * rc[0];
                if (xm_i >= 0) acc = fmaf(w1, rc[xm_i], acc);
                if (xp_i >= 0) acc = fmaf(w2, rc[xp_i], acc);
                if (rym != NULL) acc = fmaf(w3, rym[0], acc);
                if (ryp != NULL) acc = fmaf(w4, ryp[0], acc);
                if (rzm != NULL) acc = fmaf(w5, rzm[0], acc);
                if (rzp != NULL) acc = fmaf(w6, rzp[0], acc);
                dst[0] = acc;
            }
            if (dx == 1u) {
                continue;
            }

            uint32_t x = 1u;
            uint32_t x_lim = dx - 1u;
            if (rym != NULL && ryp != NULL && rzm != NULL && rzp != NULL) {
                for (; x + 8u <= x_lim; x += 8u) {
                    float32x4_t a0 = vmulq_f32(vw0, vld1q_f32(rc + x));
                    float32x4_t a1 = vmulq_f32(vw0, vld1q_f32(rc + x + 4u));
                    a0 = vfmaq_f32(a0, vw1, vld1q_f32(rc + x - 1u));
                    a1 = vfmaq_f32(a1, vw1, vld1q_f32(rc + x + 3u));
                    a0 = vfmaq_f32(a0, vw2, vld1q_f32(rc + x + 1u));
                    a1 = vfmaq_f32(a1, vw2, vld1q_f32(rc + x + 5u));
                    a0 = vfmaq_f32(a0, vw3, vld1q_f32(rym + x));
                    a1 = vfmaq_f32(a1, vw3, vld1q_f32(rym + x + 4u));
                    a0 = vfmaq_f32(a0, vw4, vld1q_f32(ryp + x));
                    a1 = vfmaq_f32(a1, vw4, vld1q_f32(ryp + x + 4u));
                    a0 = vfmaq_f32(a0, vw5, vld1q_f32(rzm + x));
                    a1 = vfmaq_f32(a1, vw5, vld1q_f32(rzm + x + 4u));
                    a0 = vfmaq_f32(a0, vw6, vld1q_f32(rzp + x));
                    a1 = vfmaq_f32(a1, vw6, vld1q_f32(rzp + x + 4u));
                    vst1q_f32(dst + x, a0);
                    vst1q_f32(dst + x + 4u, a1);
                }
                for (; x + 4u <= x_lim; x += 4u) {
                    float32x4_t a0 = vmulq_f32(vw0, vld1q_f32(rc + x));
                    a0 = vfmaq_f32(a0, vw1, vld1q_f32(rc + x - 1u));
                    a0 = vfmaq_f32(a0, vw2, vld1q_f32(rc + x + 1u));
                    a0 = vfmaq_f32(a0, vw3, vld1q_f32(rym + x));
                    a0 = vfmaq_f32(a0, vw4, vld1q_f32(ryp + x));
                    a0 = vfmaq_f32(a0, vw5, vld1q_f32(rzm + x));
                    a0 = vfmaq_f32(a0, vw6, vld1q_f32(rzp + x));
                    vst1q_f32(dst + x, a0);
                }
            } else {
                for (; x + 4u <= x_lim; x += 4u) {
                    float32x4_t a0 = vmulq_f32(vw0, vld1q_f32(rc + x));
                    a0 = vfmaq_f32(a0, vw1, vld1q_f32(rc + x - 1u));
                    a0 = vfmaq_f32(a0, vw2, vld1q_f32(rc + x + 1u));
                    if (rym != NULL)
                        a0 = vfmaq_f32(a0, vw3, vld1q_f32(rym + x));
                    if (ryp != NULL)
                        a0 = vfmaq_f32(a0, vw4, vld1q_f32(ryp + x));
                    if (rzm != NULL)
                        a0 = vfmaq_f32(a0, vw5, vld1q_f32(rzm + x));
                    if (rzp != NULL)
                        a0 = vfmaq_f32(a0, vw6, vld1q_f32(rzp + x));
                    vst1q_f32(dst + x, a0);
                }
            }
            for (; x < x_lim; x++) {
                float acc = w0 * rc[x];
                acc = fmaf(w1, rc[x - 1u], acc);
                acc = fmaf(w2, rc[x + 1u], acc);
                if (rym != NULL) acc = fmaf(w3, rym[x], acc);
                if (ryp != NULL) acc = fmaf(w4, ryp[x], acc);
                if (rzm != NULL) acc = fmaf(w5, rzm[x], acc);
                if (rzp != NULL) acc = fmaf(w6, rzp[x], acc);
                dst[x] = acc;
            }
            // x = dx - 1
            {
                uint32_t xl = dx - 1u;
                int xm_i = bc_map((int)xl - 1, dx, bc);
                int xp_i = bc_map((int)xl + 1, dx, bc);
                float acc = w0 * rc[xl];
                if (xm_i >= 0) acc = fmaf(w1, rc[xm_i], acc);
                if (xp_i >= 0) acc = fmaf(w2, rc[xp_i], acc);
                if (rym != NULL) acc = fmaf(w3, rym[xl], acc);
                if (ryp != NULL) acc = fmaf(w4, ryp[xl], acc);
                if (rzm != NULL) acc = fmaf(w5, rzm[xl], acc);
                if (rzp != NULL) acc = fmaf(w6, rzp[xl], acc);
                dst[xl] = acc;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_stencil7_zrange(
    const bm_grid3d_stencil_desc *desc, const float *in, float *out,
    const float weights[7], uint32_t z_start, uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    uint32_t zcnt = z_end - z_start;
    uint32_t parts = resolve_threads(threads, zcnt, 1u);
    stencil7_f32_ctx ctx;
    ctx.desc = desc;
    ctx.in = in;
    ctx.out = out;
    memcpy(ctx.w, weights, 7u * sizeof(float));
    ctx.z_start = z_start;
    ctx.z_end = z_end;
    ctx.parts = parts;
    if (parts <= 1u) {
        stencil7_f32_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(stencil7_f32_part, &ctx, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_grid3d_stencil7(const bm_grid3d_stencil_desc *desc,
                                 const float *in, float *out,
                                 const float weights[7], uint32_t threads)
{
    bm_status st = bm_grid3d_stencil_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (in == NULL || out == NULL || weights == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    for (int i = 0; i < 7; i++) {
        if (!isfinite(weights[i])) {
            return BM_ERR_RANGE;
        }
    }
    size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
    if (ranges_overlap(in, bytes, out, bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_grid3d_stencil7_zrange(desc, in, out, weights, 0u, desc->dz,
                                         threads);
}

// --- FP64 7-point stencil ---

typedef struct stencil7_f64_ctx {
    const bm_grid3d_stencil_desc *desc;
    const double *in;
    double *out;
    double w[7];
    uint32_t parts;
} stencil7_f64_ctx;

static void stencil7_f64_part(void *vctx, uint32_t idx)
{
    const stencil7_f64_ctx *c = (const stencil7_f64_ctx *)vctx;
    const uint32_t dz = c->desc->dz, dy = c->desc->dy, dx = c->desc->dx;
    const bm_grid3d_bc bc = c->desc->bc;
    const uint32_t z0 = (uint32_t)(((uint64_t)dz * idx) / c->parts);
    const uint32_t z1 = (uint32_t)(((uint64_t)dz * (idx + 1u)) / c->parts);
    const size_t plane = (size_t)dy * dx;
    const double w0 = c->w[0], w1 = c->w[1], w2 = c->w[2], w3 = c->w[3];
    const double w4 = c->w[4], w5 = c->w[5], w6 = c->w[6];
    const float64x2_t vw0 = vdupq_n_f64(w0), vw1 = vdupq_n_f64(w1);
    const float64x2_t vw2 = vdupq_n_f64(w2), vw3 = vdupq_n_f64(w3);
    const float64x2_t vw4 = vdupq_n_f64(w4), vw5 = vdupq_n_f64(w5);
    const float64x2_t vw6 = vdupq_n_f64(w6);

    for (uint32_t z = z0; z < z1; z++) {
        int zm_i = bc_map((int)z - 1, dz, bc);
        int zp_i = bc_map((int)z + 1, dz, bc);
        const double *pz_c = c->in + (size_t)z * plane;
        const double *pz_m = zm_i >= 0 ? (c->in + (size_t)zm_i * plane) : NULL;
        const double *pz_p = zp_i >= 0 ? (c->in + (size_t)zp_i * plane) : NULL;
        double *po_z = c->out + (size_t)z * plane;

        for (uint32_t y = 0u; y < dy; y++) {
            int ym_i = bc_map((int)y - 1, dy, bc);
            int yp_i = bc_map((int)y + 1, dy, bc);
            const double *rc = pz_c + (size_t)y * dx;
            const double *rym = ym_i >= 0 ? (pz_c + (size_t)ym_i * dx) : NULL;
            const double *ryp = yp_i >= 0 ? (pz_c + (size_t)yp_i * dx) : NULL;
            const double *rzm = pz_m != NULL ? (pz_m + (size_t)y * dx) : NULL;
            const double *rzp = pz_p != NULL ? (pz_p + (size_t)y * dx) : NULL;
            double *dst = po_z + (size_t)y * dx;

            int xm0 = bc_map(-1, dx, bc), xp0 = bc_map(1, dx, bc);
            double a = w0 * rc[0];
            if (xm0 >= 0) a = fma(w1, rc[xm0], a);
            if (xp0 >= 0) a = fma(w2, rc[xp0], a);
            if (rym != NULL) a = fma(w3, rym[0], a);
            if (ryp != NULL) a = fma(w4, ryp[0], a);
            if (rzm != NULL) a = fma(w5, rzm[0], a);
            if (rzp != NULL) a = fma(w6, rzp[0], a);
            dst[0] = a;
            if (dx == 1u) {
                continue;
            }
            uint32_t x = 1u, x_lim = dx - 1u;
            for (; x + 2u <= x_lim; x += 2u) {
                float64x2_t v = vmulq_f64(vw0, vld1q_f64(rc + x));
                v = vfmaq_f64(v, vw1, vld1q_f64(rc + x - 1u));
                v = vfmaq_f64(v, vw2, vld1q_f64(rc + x + 1u));
                if (rym != NULL) v = vfmaq_f64(v, vw3, vld1q_f64(rym + x));
                if (ryp != NULL) v = vfmaq_f64(v, vw4, vld1q_f64(ryp + x));
                if (rzm != NULL) v = vfmaq_f64(v, vw5, vld1q_f64(rzm + x));
                if (rzp != NULL) v = vfmaq_f64(v, vw6, vld1q_f64(rzp + x));
                vst1q_f64(dst + x, v);
            }
            for (; x < x_lim; x++) {
                double acc = fma(w2, rc[x + 1u], fma(w1, rc[x - 1u], w0 * rc[x]));
                if (rym != NULL) acc = fma(w3, rym[x], acc);
                if (ryp != NULL) acc = fma(w4, ryp[x], acc);
                if (rzm != NULL) acc = fma(w5, rzm[x], acc);
                if (rzp != NULL) acc = fma(w6, rzp[x], acc);
                dst[x] = acc;
            }
            uint32_t xl = dx - 1u;
            int xml = bc_map((int)xl - 1, dx, bc);
            int xpl = bc_map((int)xl + 1, dx, bc);
            double al = w0 * rc[xl];
            if (xml >= 0) al = fma(w1, rc[xml], al);
            if (xpl >= 0) al = fma(w2, rc[xpl], al);
            if (rym != NULL) al = fma(w3, rym[xl], al);
            if (ryp != NULL) al = fma(w4, ryp[xl], al);
            if (rzm != NULL) al = fma(w5, rzm[xl], al);
            if (rzp != NULL) al = fma(w6, rzp[xl], al);
            dst[xl] = al;
        }
    }
}

bm_status bm_cpu_grid3d_stencil7_f64(const bm_grid3d_stencil_desc *desc,
                                     const double *in, double *out,
                                     const double weights[7], uint32_t threads)
{
    bm_status st = bm_grid3d_stencil_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (in == NULL || out == NULL || weights == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    for (int i = 0; i < 7; i++) {
        if (!isfinite(weights[i])) {
            return BM_ERR_RANGE;
        }
    }
    size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(double);
    if (ranges_overlap(in, bytes, out, bytes)) {
        return BM_ERR_ARG;
    }
    uint32_t parts = resolve_threads(threads, desc->dz, 1u);
    stencil7_f64_ctx ctx;
    ctx.desc = desc;
    ctx.in = in;
    ctx.out = out;
    memcpy(ctx.w, weights, 7u * sizeof(double));
    ctx.parts = parts;
    if (parts <= 1u) {
        stencil7_f64_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(stencil7_f64_part, &ctx, parts);
    }
    return BM_OK;
}

// --- FP32 27-point stencil ---

typedef struct stencil27_f32_ctx {
    const bm_grid3d_stencil_desc *desc;
    const float *in;
    float *out;
    float w[27];
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} stencil27_f32_ctx;

static void stencil27_f32_part(void *vctx, uint32_t idx)
{
    const stencil27_f32_ctx *c = (const stencil27_f32_ctx *)vctx;
    const uint32_t dz_cnt = c->z_end - c->z_start;
    const uint32_t z0 =
        c->z_start + (uint32_t)(((uint64_t)dz_cnt * idx) / c->parts);
    const uint32_t z1 =
        c->z_start + (uint32_t)(((uint64_t)dz_cnt * (idx + 1u)) / c->parts);
    if (z0 >= z1) {
        return;
    }
    const uint32_t dz = c->desc->dz, dy = c->desc->dy, dx = c->desc->dx;
    const bm_grid3d_bc bc = c->desc->bc;
    const size_t plane = (size_t)dy * dx;

    float32x4_t vw[27];
    for (int i = 0; i < 27; i++) {
        vw[i] = vdupq_n_f32(c->w[i]);
    }

    for (uint32_t z = z0; z < z1; z++) {
        const float *pz[3];
        for (int kz = 0; kz < 3; kz++) {
            int zi = bc_map((int)z + kz - 1, dz, bc);
            pz[kz] = zi >= 0 ? (c->in + (size_t)zi * plane) : NULL;
        }
        float *po_z = c->out + (size_t)z * plane;

        for (uint32_t y = 0u; y < dy; y++) {
            int yi[3];
            for (int ky = 0; ky < 3; ky++) {
                yi[ky] = bc_map((int)y + ky - 1, dy, bc);
            }
            const float *rows[9];
            for (int kz = 0; kz < 3; kz++) {
                for (int ky = 0; ky < 3; ky++) {
                    rows[kz * 3 + ky] = (pz[kz] != NULL && yi[ky] >= 0)
                                            ? (pz[kz] + (size_t)yi[ky] * dx)
                                            : NULL;
                }
            }
            float *dst = po_z + (size_t)y * dx;

            // x = 0
            {
                int xi[3] = {bc_map(-1, dx, bc), 0, bc_map(1, dx, bc)};
                float acc = 0.0f;
                for (int r = 0; r < 9; r++) {
                    if (rows[r] == NULL) continue;
                    const float *rp = rows[r];
                    const float *wr = c->w + r * 3;
                    for (int kx = 0; kx < 3; kx++) {
                        if (xi[kx] >= 0) {
                            acc = fmaf(wr[kx], rp[xi[kx]], acc);
                        }
                    }
                }
                dst[0] = acc;
            }
            if (dx == 1u) {
                continue;
            }

            uint32_t x = 1u, x_lim = dx - 1u;
            for (; x + 4u <= x_lim; x += 4u) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int r = 0; r < 9; r++) {
                    const float *rp = rows[r];
                    if (rp == NULL) continue;
                    acc = vfmaq_f32(acc, vw[r * 3 + 0], vld1q_f32(rp + x - 1u));
                    acc = vfmaq_f32(acc, vw[r * 3 + 1], vld1q_f32(rp + x));
                    acc = vfmaq_f32(acc, vw[r * 3 + 2], vld1q_f32(rp + x + 1u));
                }
                vst1q_f32(dst + x, acc);
            }
            for (; x < x_lim; x++) {
                float acc = 0.0f;
                for (int r = 0; r < 9; r++) {
                    const float *rp = rows[r];
                    if (rp == NULL) continue;
                    const float *wr = c->w + r * 3;
                    acc = fmaf(wr[0], rp[x - 1u], acc);
                    acc = fmaf(wr[1], rp[x], acc);
                    acc = fmaf(wr[2], rp[x + 1u], acc);
                }
                dst[x] = acc;
            }
            // x = dx - 1
            {
                uint32_t xl = dx - 1u;
                int xi[3] = {bc_map((int)xl - 1, dx, bc), (int)xl,
                             bc_map((int)xl + 1, dx, bc)};
                float acc = 0.0f;
                for (int r = 0; r < 9; r++) {
                    const float *rp = rows[r];
                    if (rp == NULL) continue;
                    const float *wr = c->w + r * 3;
                    for (int kx = 0; kx < 3; kx++) {
                        if (xi[kx] >= 0) {
                            acc = fmaf(wr[kx], rp[xi[kx]], acc);
                        }
                    }
                }
                dst[xl] = acc;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_stencil27_zrange(
    const bm_grid3d_stencil_desc *desc, const float *in, float *out,
    const float weights[27], uint32_t z_start, uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    uint32_t zcnt = z_end - z_start;
    uint32_t parts = resolve_threads(threads, zcnt, 1u);
    stencil27_f32_ctx ctx;
    ctx.desc = desc;
    ctx.in = in;
    ctx.out = out;
    memcpy(ctx.w, weights, 27u * sizeof(float));
    ctx.z_start = z_start;
    ctx.z_end = z_end;
    ctx.parts = parts;
    if (parts <= 1u) {
        stencil27_f32_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(stencil27_f32_part, &ctx, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_grid3d_stencil27(const bm_grid3d_stencil_desc *desc,
                                  const float *in, float *out,
                                  const float weights[27], uint32_t threads)
{
    bm_status st = bm_grid3d_stencil_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (in == NULL || out == NULL || weights == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    for (int i = 0; i < 27; i++) {
        if (!isfinite(weights[i])) {
            return BM_ERR_RANGE;
        }
    }
    size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
    if (ranges_overlap(in, bytes, out, bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_grid3d_stencil27_zrange(desc, in, out, weights, 0u, desc->dz,
                                          threads);
}

// --- FP64 27-point stencil ---

typedef struct stencil27_f64_ctx {
    const bm_grid3d_stencil_desc *desc;
    const double *in;
    double *out;
    double w[27];
    uint32_t parts;
} stencil27_f64_ctx;

static void stencil27_f64_part(void *vctx, uint32_t idx)
{
    const stencil27_f64_ctx *c = (const stencil27_f64_ctx *)vctx;
    const uint32_t dz = c->desc->dz, dy = c->desc->dy, dx = c->desc->dx;
    const bm_grid3d_bc bc = c->desc->bc;
    const uint32_t z0 = (uint32_t)(((uint64_t)dz * idx) / c->parts);
    const uint32_t z1 = (uint32_t)(((uint64_t)dz * (idx + 1u)) / c->parts);
    const size_t plane = (size_t)dy * dx;
    float64x2_t vw[27];
    for (int i = 0; i < 27; i++) {
        vw[i] = vdupq_n_f64(c->w[i]);
    }

    for (uint32_t z = z0; z < z1; z++) {
        const double *pz[3];
        for (int kz = 0; kz < 3; kz++) {
            int zi = bc_map((int)z + kz - 1, dz, bc);
            pz[kz] = zi >= 0 ? (c->in + (size_t)zi * plane) : NULL;
        }
        double *po_z = c->out + (size_t)z * plane;

        for (uint32_t y = 0u; y < dy; y++) {
            const double *rows[9];
            for (int kz = 0; kz < 3; kz++) {
                for (int ky = 0; ky < 3; ky++) {
                    int yi = bc_map((int)y + ky - 1, dy, bc);
                    rows[kz * 3 + ky] = (pz[kz] != NULL && yi >= 0)
                                            ? (pz[kz] + (size_t)yi * dx)
                                            : NULL;
                }
            }
            double *dst = po_z + (size_t)y * dx;
            int xi0[3] = {bc_map(-1, dx, bc), 0, bc_map(1, dx, bc)};
            double a0 = 0.0;
            for (int r = 0; r < 9; r++) {
                if (rows[r] == NULL) continue;
                for (int kx = 0; kx < 3; kx++) {
                    if (xi0[kx] >= 0) {
                        a0 = fma(c->w[r * 3 + kx], rows[r][xi0[kx]], a0);
                    }
                }
            }
            dst[0] = a0;
            if (dx == 1u) {
                continue;
            }
            uint32_t x = 1u, x_lim = dx - 1u;
            for (; x + 2u <= x_lim; x += 2u) {
                float64x2_t acc = vdupq_n_f64(0.0);
                for (int r = 0; r < 9; r++) {
                    const double *rp = rows[r];
                    if (rp == NULL) continue;
                    acc = vfmaq_f64(acc, vw[r * 3 + 0], vld1q_f64(rp + x - 1u));
                    acc = vfmaq_f64(acc, vw[r * 3 + 1], vld1q_f64(rp + x));
                    acc = vfmaq_f64(acc, vw[r * 3 + 2], vld1q_f64(rp + x + 1u));
                }
                vst1q_f64(dst + x, acc);
            }
            for (; x < x_lim; x++) {
                double acc = 0.0;
                for (int r = 0; r < 9; r++) {
                    const double *rp = rows[r];
                    if (rp == NULL) continue;
                    acc = fma(c->w[r * 3 + 0], rp[x - 1u], acc);
                    acc = fma(c->w[r * 3 + 1], rp[x], acc);
                    acc = fma(c->w[r * 3 + 2], rp[x + 1u], acc);
                }
                dst[x] = acc;
            }
            uint32_t xl = dx - 1u;
            int xil[3] = {bc_map((int)xl - 1, dx, bc), (int)xl,
                          bc_map((int)xl + 1, dx, bc)};
            double al = 0.0;
            for (int r = 0; r < 9; r++) {
                if (rows[r] == NULL) continue;
                for (int kx = 0; kx < 3; kx++) {
                    if (xil[kx] >= 0) {
                        al = fma(c->w[r * 3 + kx], rows[r][xil[kx]], al);
                    }
                }
            }
            dst[xl] = al;
        }
    }
}

bm_status bm_cpu_grid3d_stencil27_f64(const bm_grid3d_stencil_desc *desc,
                                      const double *in, double *out,
                                      const double weights[27],
                                      uint32_t threads)
{
    bm_status st = bm_grid3d_stencil_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (in == NULL || out == NULL || weights == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    for (int i = 0; i < 27; i++) {
        if (!isfinite(weights[i])) {
            return BM_ERR_RANGE;
        }
    }
    size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(double);
    if (ranges_overlap(in, bytes, out, bytes)) {
        return BM_ERR_ARG;
    }
    uint32_t parts = resolve_threads(threads, desc->dz, 1u);
    stencil27_f64_ctx ctx;
    ctx.desc = desc;
    ctx.in = in;
    ctx.out = out;
    memcpy(ctx.w, weights, 27u * sizeof(double));
    ctx.parts = parts;
    if (parts <= 1u) {
        stencil27_f64_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(stencil27_f64_part, &ctx, parts);
    }
    return BM_OK;
}

// ===========================================================================
// 3. Multi-Step 3D Heat Diffusion & 3D Acoustic Wave FDTD
// ===========================================================================

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_heat_step_zrange(
    uint32_t dz, uint32_t dy, uint32_t dx, bm_grid3d_bc bc, float alpha,
    const float *in, float *out, uint32_t z_start, uint32_t z_end,
    uint32_t threads)
{
    bm_grid3d_stencil_desc sd = {dz, dy, dx, bc};
    float w[7] = {1.0f - 6.0f * alpha, alpha, alpha, alpha,
                  alpha,               alpha, alpha};
    return bm_cpu_grid3d_stencil7_zrange(&sd, in, out, w, z_start, z_end,
                                         threads);
}

bm_status bm_cpu_grid3d_heat_steps(const bm_grid3d_heat_desc *desc,
                                   const float *in, float *out,
                                   uint32_t threads)
{
    bm_status st = bm_grid3d_heat_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
    if (ranges_overlap(in, bytes, out, bytes)) {
        return BM_ERR_ARG;
    }
    if (desc->n_steps == 1u) {
        return bm_cpu_grid3d_heat_step_zrange(desc->dz, desc->dy, desc->dx,
                                              desc->bc, desc->alpha, in, out,
                                              0u, desc->dz, threads);
    }
    int slot = -1;
    float *tmp = (float *)cpu_scratch_borrow(bytes, &slot);
    if (tmp == NULL) {
        return BM_ERR_MEMORY;
    }
    // Step 0: in -> (odd n_steps ? out : tmp), then ping-pong tmp <-> out.
    const float *cur_in = in;
    float *cur_out = (desc->n_steps & 1u) ? out : tmp;
    for (uint32_t s = 0u; s < desc->n_steps; s++) {
        bm_cpu_grid3d_heat_step_zrange(desc->dz, desc->dy, desc->dx, desc->bc,
                                       desc->alpha, cur_in, cur_out, 0u,
                                       desc->dz, threads);
        cur_in = cur_out;
        cur_out = (cur_out == out) ? tmp : out;
    }
    cpu_scratch_release(slot, tmp);
    return BM_OK;
}

// --- Acoustic Wave FDTD (Orders 2, 4, 8 + Optional Damping / PML) ---

static inline float pml_damp_at(uint32_t z, uint32_t y, uint32_t x, uint32_t dz,
                                uint32_t dy, uint32_t dx, float damping,
                                uint32_t pml_width)
{
    if (damping == 0.0f) {
        return 0.0f;
    }
    if (pml_width == 0u) {
        return damping;
    }
    uint32_t dz_b = z < (dz - 1u - z) ? z : (dz - 1u - z);
    uint32_t dy_b = y < (dy - 1u - y) ? y : (dy - 1u - y);
    uint32_t dx_b = x < (dx - 1u - x) ? x : (dx - 1u - x);
    uint32_t md = dz_b < dy_b ? dz_b : dy_b;
    if (dx_b < md) {
        md = dx_b;
    }
    if (md >= pml_width) {
        return 0.0f;
    }
    float s = (float)(pml_width - md) / (float)pml_width;
    return damping * s * s;
}

typedef struct wave_step_ctx {
    const bm_grid3d_wave_desc *desc;
    const float *u_prev;
    const float *u_curr;
    float *u_next;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} wave_step_ctx;

static void wave_step_part(void *vctx, uint32_t idx)
{
    const wave_step_ctx *c = (const wave_step_ctx *)vctx;
    const uint32_t dz_cnt = c->z_end - c->z_start;
    const uint32_t z0 =
        c->z_start + (uint32_t)(((uint64_t)dz_cnt * idx) / c->parts);
    const uint32_t z1 =
        c->z_start + (uint32_t)(((uint64_t)dz_cnt * (idx + 1u)) / c->parts);
    if (z0 >= z1) {
        return;
    }
    const uint32_t dz = c->desc->dz, dy = c->desc->dy, dx = c->desc->dx;
    const bm_grid3d_bc bc = c->desc->bc;
    const float c2 = c->desc->c2;
    const float damp = c->desc->damping;
    const uint32_t pml = c->desc->pml_width;
    const size_t plane = (size_t)dy * dx;

    // 1D second-derivative coefficients
    uint32_t rad = 1u;
    float fd0 = -6.0f;
    float fd[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (c->desc->order == BM_GRID3D_WAVE_ORDER4) {
        rad = 2u;
        fd0 = -7.5f; // 3 * (-5/2)
        fd[0] = (float)(4.0 / 3.0);
        fd[1] = (float)(-1.0 / 12.0);
    } else if (c->desc->order == BM_GRID3D_WAVE_ORDER8) {
        rad = 4u;
        fd0 = (float)(-205.0 / 24.0); // 3 * (-205/72)
        fd[0] = (float)(8.0 / 5.0);
        fd[1] = (float)(-1.0 / 5.0);
        fd[2] = (float)(8.0 / 315.0);
        fd[3] = (float)(-1.0 / 560.0);
    }

    const int uniform_g = (damp == 0.0f || pml == 0u);
    const float inv_1pg = uniform_g ? (1.0f / (1.0f + damp)) : 1.0f;
    const float om_g = uniform_g ? (1.0f - damp) : 1.0f;
    const float32x4_t vc2 = vdupq_n_f32(c2);
    const float32x4_t vfd0 = vdupq_n_f32(fd0);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t vom_g = vdupq_n_f32(om_g);
    const float32x4_t vinv_1pg = vdupq_n_f32(inv_1pg);
    float32x4_t vfd[4];
    for (uint32_t m = 0u; m < rad; m++) {
        vfd[m] = vdupq_n_f32(fd[m]);
    }

    for (uint32_t z = z0; z < z1; z++) {
        const float *pzc = c->u_curr + (size_t)z * plane;
        const float *pzp = c->u_prev + (size_t)z * plane;
        float *pzn = c->u_next + (size_t)z * plane;
        const float *pzm[4], *pzpl[4];
        for (uint32_t m = 0u; m < rad; m++) {
            int im = bc_map((int)z - (int)(m + 1u), dz, bc);
            int ip = bc_map((int)z + (int)(m + 1u), dz, bc);
            pzm[m] = im >= 0 ? (c->u_curr + (size_t)im * plane) : NULL;
            pzpl[m] = ip >= 0 ? (c->u_curr + (size_t)ip * plane) : NULL;
        }
        int z_in_pml = (!uniform_g) && (z < pml || z + pml >= dz);

        for (uint32_t y = 0u; y < dy; y++) {
            const float *rc = pzc + (size_t)y * dx;
            const float *rp = pzp + (size_t)y * dx;
            float *rn = pzn + (size_t)y * dx;
            const float *rym[4], *ryp[4], *rzm[4], *rzp[4];
            for (uint32_t m = 0u; m < rad; m++) {
                int im = bc_map((int)y - (int)(m + 1u), dy, bc);
                int ip = bc_map((int)y + (int)(m + 1u), dy, bc);
                rym[m] = im >= 0 ? (pzc + (size_t)im * dx) : NULL;
                ryp[m] = ip >= 0 ? (pzc + (size_t)ip * dx) : NULL;
                rzm[m] = pzm[m] != NULL ? (pzm[m] + (size_t)y * dx) : NULL;
                rzp[m] = pzpl[m] != NULL ? (pzpl[m] + (size_t)y * dx) : NULL;
            }
            int zy_in_pml = z_in_pml || ((!uniform_g) && (y < pml || y + pml >= dy));
            uint32_t x_lo = rad;
            uint32_t x_hi = dx > rad ? (dx - rad) : 0u;
            if (!uniform_g && !zy_in_pml) {
                if (pml > x_lo) x_lo = pml;
                if (dx > pml && dx - pml < x_hi) x_hi = dx - pml;
            }
            if (zy_in_pml || x_lo >= x_hi) {
                // Scalar path covering PML border rows or tiny dx
                for (uint32_t x = 0u; x < dx; x++) {
                    float uc = rc[x];
                    float lap = fd0 * uc;
                    for (uint32_t m = 0u; m < rad; m++) {
                        int xm = bc_map((int)x - (int)(m + 1u), dx, bc);
                        int xp = bc_map((int)x + (int)(m + 1u), dx, bc);
                        float sum = 0.0f;
                        if (xm >= 0) sum += rc[xm];
                        if (xp >= 0) sum += rc[xp];
                        if (rym[m] != NULL) sum += rym[m][x];
                        if (ryp[m] != NULL) sum += ryp[m][x];
                        if (rzm[m] != NULL) sum += rzm[m][x];
                        if (rzp[m] != NULL) sum += rzp[m][x];
                        lap = fmaf(fd[m], sum, lap);
                    }
                    float g = pml_damp_at(z, y, x, dz, dy, dx, damp, pml);
                    if (g == 0.0f) {
                        rn[x] = fmaf(c2, lap, 2.0f * uc - rp[x]);
                    } else {
                        rn[x] = fmaf(c2, lap, 2.0f * uc - (1.0f - g) * rp[x]) /
                                (1.0f + g);
                    }
                }
                continue;
            }

            // Left scalar border [0, x_lo)
            for (uint32_t x = 0u; x < x_lo; x++) {
                float uc = rc[x];
                float lap = fd0 * uc;
                for (uint32_t m = 0u; m < rad; m++) {
                    int xm = bc_map((int)x - (int)(m + 1u), dx, bc);
                    int xp = bc_map((int)x + (int)(m + 1u), dx, bc);
                    float sum = 0.0f;
                    if (xm >= 0) sum += rc[xm];
                    if (xp >= 0) sum += rc[xp];
                    if (rym[m] != NULL) sum += rym[m][x];
                    if (ryp[m] != NULL) sum += ryp[m][x];
                    if (rzm[m] != NULL) sum += rzm[m][x];
                    if (rzp[m] != NULL) sum += rzp[m][x];
                    lap = fmaf(fd[m], sum, lap);
                }
                float g = pml_damp_at(z, y, x, dz, dy, dx, damp, pml);
                rn[x] = g == 0.0f
                            ? fmaf(c2, lap, 2.0f * uc - rp[x])
                            : fmaf(c2, lap, 2.0f * uc - (1.0f - g) * rp[x]) /
                                  (1.0f + g);
            }

            // Interior NEON vector loop [x_lo, x_hi) (g == 0 or uniform damp)
            uint32_t x = x_lo;
            int interior_g0 = (damp == 0.0f || pml > 0u);
            for (; x + 4u <= x_hi; x += 4u) {
                float32x4_t uc = vld1q_f32(rc + x);
                float32x4_t up = vld1q_f32(rp + x);
                float32x4_t lap = vmulq_f32(vfd0, uc);
                for (uint32_t m = 0u; m < rad; m++) {
                    uint32_t off = m + 1u;
                    float32x4_t sum = vaddq_f32(vld1q_f32(rc + x - off),
                                                vld1q_f32(rc + x + off));
                    if (rym[m] != NULL) sum = vaddq_f32(sum, vld1q_f32(rym[m] + x));
                    if (ryp[m] != NULL) sum = vaddq_f32(sum, vld1q_f32(ryp[m] + x));
                    if (rzm[m] != NULL) sum = vaddq_f32(sum, vld1q_f32(rzm[m] + x));
                    if (rzp[m] != NULL) sum = vaddq_f32(sum, vld1q_f32(rzp[m] + x));
                    lap = vfmaq_f32(lap, vfd[m], sum);
                }
                float32x4_t un;
                if (interior_g0) {
                    un = vfmaq_f32(vsubq_f32(vmulq_f32(vtwo, uc), up), vc2, lap);
                } else {
                    float32x4_t num = vfmaq_f32(
                        vfmsq_f32(vmulq_f32(vtwo, uc), vom_g, up), vc2, lap);
                    un = vmulq_f32(num, vinv_1pg);
                }
                vst1q_f32(rn + x, un);
            }
            // Tail + right scalar border [x, dx)
            for (; x < dx; x++) {
                float uc = rc[x];
                float lap = fd0 * uc;
                for (uint32_t m = 0u; m < rad; m++) {
                    int xm = bc_map((int)x - (int)(m + 1u), dx, bc);
                    int xp = bc_map((int)x + (int)(m + 1u), dx, bc);
                    float sum = 0.0f;
                    if (xm >= 0) sum += rc[xm];
                    if (xp >= 0) sum += rc[xp];
                    if (rym[m] != NULL) sum += rym[m][x];
                    if (ryp[m] != NULL) sum += ryp[m][x];
                    if (rzm[m] != NULL) sum += rzm[m][x];
                    if (rzp[m] != NULL) sum += rzp[m][x];
                    lap = fmaf(fd[m], sum, lap);
                }
                float g = pml_damp_at(z, y, x, dz, dy, dx, damp, pml);
                rn[x] = g == 0.0f
                            ? fmaf(c2, lap, 2.0f * uc - rp[x])
                            : fmaf(c2, lap, 2.0f * uc - (1.0f - g) * rp[x]) /
                                  (1.0f + g);
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_wave_step_zrange(
    const bm_grid3d_wave_desc *desc, const float *u_prev, const float *u_curr,
    float *u_next, uint32_t z_start, uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    uint32_t zcnt = z_end - z_start;
    uint32_t parts = resolve_threads(threads, zcnt, 1u);
    wave_step_ctx ctx = {desc, u_prev, u_curr, u_next, z_start, z_end, parts};
    if (parts <= 1u) {
        wave_step_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(wave_step_part, &ctx, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_grid3d_wave_steps(const bm_grid3d_wave_desc *desc,
                                   const float *u_prev, const float *u_curr,
                                   float *u_out_curr, float *u_out_prev,
                                   uint32_t threads)
{
    bm_status st = bm_grid3d_wave_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (u_prev == NULL || u_curr == NULL || u_out_curr == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
    if (ranges_overlap(u_prev, bytes, u_out_curr, bytes) ||
        ranges_overlap(u_curr, bytes, u_out_curr, bytes)) {
        return BM_ERR_ARG;
    }
    if (u_out_prev != NULL &&
        (ranges_overlap(u_prev, bytes, u_out_prev, bytes) ||
         ranges_overlap(u_curr, bytes, u_out_prev, bytes) ||
         ranges_overlap(u_out_curr, bytes, u_out_prev, bytes))) {
        return BM_ERR_ARG;
    }

    if (desc->n_steps == 1u) {
        bm_cpu_grid3d_wave_step_zrange(desc, u_prev, u_curr, u_out_curr, 0u,
                                       desc->dz, threads);
        if (u_out_prev != NULL) {
            memcpy(u_out_prev, u_curr, bytes);
        }
        return BM_OK;
    }

    int slot0 = -1, slot1 = -1, slot2 = -1;
    float *buf0 = NULL, *buf1 = NULL, *buf2 = NULL;
    if (desc->n_steps >= 3u || u_out_prev == NULL) {
        buf0 = (float *)cpu_scratch_borrow(bytes, &slot0);
        if (buf0 == NULL) return BM_ERR_MEMORY;
    }
    if (desc->n_steps >= 4u || (desc->n_steps == 3u && u_out_prev == NULL)) {
        buf1 = (float *)cpu_scratch_borrow(bytes, &slot1);
        if (buf1 == NULL) {
            cpu_scratch_release(slot0, buf0);
            return BM_ERR_MEMORY;
        }
    }
    if (desc->n_steps >= 5u || (desc->n_steps == 4u && u_out_prev == NULL)) {
        buf2 = (float *)cpu_scratch_borrow(bytes, &slot2);
        if (buf2 == NULL) {
            cpu_scratch_release(slot1, buf1);
            cpu_scratch_release(slot0, buf0);
            return BM_ERR_MEMORY;
        }
    }

    const float *p_prev = u_prev;
    const float *p_curr = u_curr;
    float *ring[3] = {buf0, buf1, buf2};

    for (uint32_t s = 0u; s < desc->n_steps; s++) {
        float *dst;
        if (s + 1u == desc->n_steps) {
            dst = u_out_curr;
        } else if (s + 2u == desc->n_steps && u_out_prev != NULL) {
            dst = u_out_prev;
        } else {
            dst = ring[s % 3u];
        }
        bm_cpu_grid3d_wave_step_zrange(desc, p_prev, p_curr, dst, 0u, desc->dz,
                                       threads);
        p_prev = p_curr;
        p_curr = dst;
    }

    if (buf2 != NULL) cpu_scratch_release(slot2, buf2);
    if (buf1 != NULL) cpu_scratch_release(slot1, buf1);
    if (buf0 != NULL) cpu_scratch_release(slot0, buf0);
    return BM_OK;
}

// ===========================================================================
// 4. 3D Separable Volumetric Filtering & 3D Depthwise Convolution
// ===========================================================================

typedef struct sep_xy_ctx {
    const bm_grid3d_sep_conv_desc *desc;
    const float *in;
    float *out;
    float *row_scratch;
    const float *kx;
    const float *ky;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} sep_xy_ctx;

static void sep_xy_part(void *vctx, uint32_t idx)
{
    const sep_xy_ctx *c = (const sep_xy_ctx *)vctx;
    const uint32_t C = c->desc->channels;
    const uint32_t dz = c->desc->dz, dy = c->desc->dy, dx = c->desc->dx;
    const uint32_t rx = c->desc->rx, ry = c->desc->ry;
    const bm_grid3d_bc bc = c->desc->bc;
    const uint32_t zcnt = c->z_end - c->z_start;
    const uint64_t total_planes = (uint64_t)C * zcnt;
    const uint64_t p0 = (total_planes * idx) / c->parts;
    const uint64_t p1 = (total_planes * (idx + 1u)) / c->parts;
    if (p0 >= p1) {
        return;
    }

    const size_t plane = (size_t)dy * dx;
    const size_t vol = (size_t)dz * plane;
    float *row_tmp = c->row_scratch != NULL ? (c->row_scratch + (size_t)idx * plane) : NULL;

    for (uint64_t pi = p0; pi < p1; pi++) {
        uint32_t ch = (uint32_t)(pi / zcnt);
        uint32_t z = c->z_start + (uint32_t)(pi % zcnt);
        const float *src_p = c->in + (size_t)ch * vol + (size_t)z * plane;
        float *dst_p = c->out + (size_t)ch * vol + (size_t)z * plane;

        // X pass: src_p -> row_tmp (or directly dst_p if ry == 0)
        float *x_dst = (ry == 0u) ? dst_p : row_tmp;
        if (rx == 0u) {
            float kx0 = c->kx[0];
            float32x4_t vkx = vdupq_n_f32(kx0);
            size_t i = 0u;
            for (; i + 4u <= plane; i += 4u) {
                vst1q_f32(x_dst + i, vmulq_f32(vkx, vld1q_f32(src_p + i)));
            }
            for (; i < plane; i++) {
                x_dst[i] = kx0 * src_p[i];
            }
        } else {
            uint32_t klen = 2u * rx + 1u;
            float32x4_t vkx[15];
            for (uint32_t k = 0u; k < klen; k++) {
                vkx[k] = vdupq_n_f32(c->kx[k]);
            }
            for (uint32_t y = 0u; y < dy; y++) {
                const float *sr = src_p + (size_t)y * dx;
                float *dr = x_dst + (size_t)y * dx;
                uint32_t x_lo = rx < dx ? rx : dx;
                uint32_t x_hi = dx > rx ? (dx - rx) : 0u;
                for (uint32_t x = 0u; x < x_lo; x++) {
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < klen; k++) {
                        int xi = bc_map((int)x + (int)k - (int)rx, dx, bc);
                        if (xi >= 0) acc = fmaf(c->kx[k], sr[xi], acc);
                    }
                    dr[x] = acc;
                }
                uint32_t x = x_lo;
                for (; x + 4u <= x_hi; x += 4u) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (uint32_t k = 0u; k < klen; k++) {
                        acc = vfmaq_f32(
                            acc, vkx[k],
                            vld1q_f32(sr + (int)x + (int)k - (int)rx));
                    }
                    vst1q_f32(dr + x, acc);
                }
                for (; x < dx; x++) {
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < klen; k++) {
                        int xi = bc_map((int)x + (int)k - (int)rx, dx, bc);
                        if (xi >= 0) acc = fmaf(c->kx[k], sr[xi], acc);
                    }
                    dr[x] = acc;
                }
            }
        }

        // Y pass: row_tmp -> dst_p
        if (ry > 0u) {
            uint32_t klen = 2u * ry + 1u;
            float32x4_t vky[15];
            for (uint32_t k = 0u; k < klen; k++) {
                vky[k] = vdupq_n_f32(c->ky[k]);
            }
            for (uint32_t y = 0u; y < dy; y++) {
                const float *yrows[15];
                for (uint32_t k = 0u; k < klen; k++) {
                    int yi = bc_map((int)y + (int)k - (int)ry, dy, bc);
                    yrows[k] = yi >= 0 ? (row_tmp + (size_t)yi * dx) : NULL;
                }
                float *dr = dst_p + (size_t)y * dx;
                uint32_t x = 0u;
                for (; x + 4u <= dx; x += 4u) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (uint32_t k = 0u; k < klen; k++) {
                        if (yrows[k] != NULL) {
                            acc = vfmaq_f32(acc, vky[k], vld1q_f32(yrows[k] + x));
                        }
                    }
                    vst1q_f32(dr + x, acc);
                }
                for (; x < dx; x++) {
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < klen; k++) {
                        if (yrows[k] != NULL) {
                            acc = fmaf(c->ky[k], yrows[k][x], acc);
                        }
                    }
                    dr[x] = acc;
                }
            }
        } else if (c->ky[0] != 1.0f) {
            float ky0 = c->ky[0];
            float32x4_t vky = vdupq_n_f32(ky0);
            size_t i = 0u;
            for (; i + 4u <= plane; i += 4u) {
                vst1q_f32(dst_p + i, vmulq_f32(vky, vld1q_f32(dst_p + i)));
            }
            for (; i < plane; i++) {
                dst_p[i] *= ky0;
            }
        }
    }
}

typedef struct sep_z_ctx {
    const bm_grid3d_sep_conv_desc *desc;
    const float *in;
    float *out;
    const float *kz;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} sep_z_ctx;

static void sep_z_part(void *vctx, uint32_t idx)
{
    const sep_z_ctx *c = (const sep_z_ctx *)vctx;
    const uint32_t C = c->desc->channels;
    const uint32_t dz = c->desc->dz, dy = c->desc->dy, dx = c->desc->dx;
    const uint32_t rz = c->desc->rz;
    const bm_grid3d_bc bc = c->desc->bc;
    const uint32_t zcnt = c->z_end - c->z_start;
    const uint64_t total_planes = (uint64_t)C * zcnt;
    const uint64_t p0 = (total_planes * idx) / c->parts;
    const uint64_t p1 = (total_planes * (idx + 1u)) / c->parts;
    if (p0 >= p1) {
        return;
    }

    const size_t plane = (size_t)dy * dx;
    const size_t vol = (size_t)dz * plane;
    const uint32_t klen = 2u * rz + 1u;
    float32x4_t vkz[15];
    for (uint32_t k = 0u; k < klen; k++) {
        vkz[k] = vdupq_n_f32(c->kz[k]);
    }

    for (uint64_t pi = p0; pi < p1; pi++) {
        uint32_t ch = (uint32_t)(pi / zcnt);
        uint32_t z = c->z_start + (uint32_t)(pi % zcnt);
        const float *ch_in = c->in + (size_t)ch * vol;
        float *dst_p = c->out + (size_t)ch * vol + (size_t)z * plane;
        const float *zp[15];
        for (uint32_t k = 0u; k < klen; k++) {
            int zi = bc_map((int)z + (int)k - (int)rz, dz, bc);
            zp[k] = zi >= 0 ? (ch_in + (size_t)zi * plane) : NULL;
        }
        size_t i = 0u;
        for (; i + 4u <= plane; i += 4u) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < klen; k++) {
                if (zp[k] != NULL) {
                    acc = vfmaq_f32(acc, vkz[k], vld1q_f32(zp[k] + i));
                }
            }
            vst1q_f32(dst_p + i, acc);
        }
        for (; i < plane; i++) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < klen; k++) {
                if (zp[k] != NULL) {
                    acc = fmaf(c->kz[k], zp[k][i], acc);
                }
            }
            dst_p[i] = acc;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_sep_conv_xy_zrange(
    const bm_grid3d_sep_conv_desc *desc, const float *in, float *out,
    const float *ky, const float *kx, uint32_t z_start, uint32_t z_end,
    uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    uint64_t work = (uint64_t)desc->channels * (z_end - z_start);
    uint32_t parts = resolve_threads(threads, work, 1u);
    int rslot = -1;
    float *rscratch = NULL;
    if (desc->ry > 0u) {
        size_t need = (size_t)parts * desc->dy * desc->dx * sizeof(float);
        rscratch = (float *)cpu_scratch_borrow(need, &rslot);
        if (rscratch == NULL) {
            return BM_ERR_MEMORY;
        }
    }
    sep_xy_ctx ctx = {desc, in, out, rscratch, kx, ky, z_start, z_end, parts};
    if (parts <= 1u) {
        sep_xy_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(sep_xy_part, &ctx, parts);
    }
    if (rscratch != NULL) {
        cpu_scratch_release(rslot, rscratch);
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_sep_conv_z_zrange(
    const bm_grid3d_sep_conv_desc *desc, const float *in, float *out,
    const float *kz, uint32_t z_start, uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    uint64_t work = (uint64_t)desc->channels * (z_end - z_start);
    uint32_t parts = resolve_threads(threads, work, 1u);
    sep_z_ctx ctx = {desc, in, out, kz, z_start, z_end, parts};
    if (parts <= 1u) {
        sep_z_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(sep_z_part, &ctx, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_grid3d_sep_conv(const bm_grid3d_sep_conv_desc *desc,
                                 const float *in, float *out, const float *kz,
                                 const float *ky, const float *kx,
                                 uint32_t threads)
{
    bm_status st = bm_grid3d_sep_conv_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (in == NULL || out == NULL || kz == NULL || ky == NULL || kx == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    for (uint32_t i = 0u; i < 2u * desc->rz + 1u; i++) {
        if (!isfinite(kz[i])) return BM_ERR_RANGE;
    }
    for (uint32_t i = 0u; i < 2u * desc->ry + 1u; i++) {
        if (!isfinite(ky[i])) return BM_ERR_RANGE;
    }
    for (uint32_t i = 0u; i < 2u * desc->rx + 1u; i++) {
        if (!isfinite(kx[i])) return BM_ERR_RANGE;
    }
    size_t bytes = (size_t)desc->channels * desc->dz * desc->dy * desc->dx *
                   sizeof(float);
    if (ranges_overlap(in, bytes, out, bytes)) {
        return BM_ERR_ARG;
    }
    if (desc->rz == 0u) {
        st = bm_cpu_grid3d_sep_conv_xy_zrange(desc, in, out, ky, kx, 0u,
                                              desc->dz, threads);
        if (st == BM_OK && kz[0] != 1.0f) {
            st = bm_cpu_grid3d_sep_conv_z_zrange(desc, out, out, kz, 0u,
                                                 desc->dz, threads);
        }
        return st;
    }
    int slot = -1;
    float *tmp = (float *)cpu_scratch_borrow(bytes, &slot);
    if (tmp == NULL) {
        return BM_ERR_MEMORY;
    }
    st = bm_cpu_grid3d_sep_conv_xy_zrange(desc, in, tmp, ky, kx, 0u, desc->dz,
                                          threads);
    if (st == BM_OK) {
        st = bm_cpu_grid3d_sep_conv_z_zrange(desc, tmp, out, kz, 0u, desc->dz,
                                             threads);
    }
    cpu_scratch_release(slot, tmp);
    return st;
}

// --- 3D Depthwise Convolution (3x3x3 and 5x5x5 + Bias + ReLU/SiLU) ---

static inline float apply_act_scalar(float v, bm_grid3d_act act)
{
    if (act == BM_GRID3D_ACT_RELU) {
        return v > 0.0f ? v : 0.0f;
    }
    if (act == BM_GRID3D_ACT_SILU) {
        return v / (1.0f + expf(-v));
    }
    return v;
}

typedef struct dw_conv3d_ctx {
    const bm_grid3d_dw_conv_desc *desc;
    const float *in;
    const float *weights;
    const float *bias;
    float *out;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t parts;
} dw_conv3d_ctx;

static void dw_conv3d_part(void *vctx, uint32_t idx)
{
    const dw_conv3d_ctx *c = (const dw_conv3d_ctx *)vctx;
    const uint32_t B = c->desc->batch, C = c->desc->channels;
    const uint32_t dz = c->desc->dz, dy = c->desc->dy, dx = c->desc->dx;
    const uint32_t ks = c->desc->ksize;
    const uint32_t rad = ks >> 1;
    const bm_grid3d_bc bc = c->desc->bc;
    const bm_grid3d_act act = c->desc->act;
    const uint32_t zcnt = c->z_end - c->z_start;
    const uint64_t total_planes = (uint64_t)B * C * zcnt;
    const uint64_t p0 = (total_planes * idx) / c->parts;
    const uint64_t p1 = (total_planes * (idx + 1u)) / c->parts;
    if (p0 >= p1) {
        return;
    }

    const size_t plane = (size_t)dy * dx;
    const size_t vol = (size_t)dz * plane;
    const size_t kvol = (size_t)ks * ks * ks;
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    for (uint64_t pi = p0; pi < p1; pi++) {
        uint32_t bc_idx = (uint32_t)(pi / zcnt);
        uint32_t z = c->z_start + (uint32_t)(pi % zcnt);
        uint32_t ch = bc_idx % C;
        const float *ch_in = c->in + (size_t)bc_idx * vol;
        float *dst_p = c->out + (size_t)bc_idx * vol + (size_t)z * plane;
        const float *w = c->weights + (size_t)ch * kvol;
        const float bval = c->bias != NULL ? c->bias[ch] : 0.0f;
        const float32x4_t vb = vdupq_n_f32(bval);

        const float *pz[5];
        for (uint32_t kz = 0u; kz < ks; kz++) {
            int zi = bc_map((int)z + (int)kz - (int)rad, dz, bc);
            pz[kz] = zi >= 0 ? (ch_in + (size_t)zi * plane) : NULL;
        }

        for (uint32_t y = 0u; y < dy; y++) {
            const float *rows[25];
            for (uint32_t kz = 0u; kz < ks; kz++) {
                for (uint32_t ky = 0u; ky < ks; ky++) {
                    int yi = bc_map((int)y + (int)ky - (int)rad, dy, bc);
                    rows[kz * ks + ky] = (pz[kz] != NULL && yi >= 0)
                                             ? (pz[kz] + (size_t)yi * dx)
                                             : NULL;
                }
            }
            float *dst = dst_p + (size_t)y * dx;
            uint32_t x_lo = rad < dx ? rad : dx;
            uint32_t x_hi = dx > rad ? (dx - rad) : 0u;

            for (uint32_t x = 0u; x < x_lo; x++) {
                float acc = bval;
                for (uint32_t r = 0u; r < ks * ks; r++) {
                    const float *rp = rows[r];
                    if (rp == NULL) continue;
                    const float *wr = w + r * ks;
                    for (uint32_t kx = 0u; kx < ks; kx++) {
                        int xi = bc_map((int)x + (int)kx - (int)rad, dx, bc);
                        if (xi >= 0) acc = fmaf(wr[kx], rp[xi], acc);
                    }
                }
                dst[x] = apply_act_scalar(acc, act);
            }

            uint32_t x = x_lo;
            for (; x + 4u <= x_hi; x += 4u) {
                float32x4_t acc = vb;
                for (uint32_t r = 0u; r < ks * ks; r++) {
                    const float *rp = rows[r];
                    if (rp == NULL) continue;
                    const float *wr = w + r * ks;
                    for (uint32_t kx = 0u; kx < ks; kx++) {
                        acc = vfmaq_f32(
                            acc, vdupq_n_f32(wr[kx]),
                            vld1q_f32(rp + (int)x + (int)kx - (int)rad));
                    }
                }
                if (act == BM_GRID3D_ACT_RELU) {
                    acc = vmaxq_f32(acc, vzero);
                    vst1q_f32(dst + x, acc);
                } else if (act == BM_GRID3D_ACT_SILU) {
                    float tmp4[4];
                    vst1q_f32(tmp4, acc);
                    for (int t = 0; t < 4; t++) {
                        dst[x + (uint32_t)t] =
                            tmp4[t] / (1.0f + expf(-tmp4[t]));
                    }
                } else {
                    vst1q_f32(dst + x, acc);
                }
            }

            for (; x < dx; x++) {
                float acc = bval;
                for (uint32_t r = 0u; r < ks * ks; r++) {
                    const float *rp = rows[r];
                    if (rp == NULL) continue;
                    const float *wr = w + r * ks;
                    for (uint32_t kx = 0u; kx < ks; kx++) {
                        int xi = bc_map((int)x + (int)kx - (int)rad, dx, bc);
                        if (xi >= 0) acc = fmaf(wr[kx], rp[xi], acc);
                    }
                }
                dst[x] = apply_act_scalar(acc, act);
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_dw_conv3d_zrange(
    const bm_grid3d_dw_conv_desc *desc, const float *in, const float *weights,
    const float *bias, float *out, uint32_t z_start, uint32_t z_end,
    uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    uint64_t work = (uint64_t)desc->batch * desc->channels * (z_end - z_start);
    uint32_t parts = resolve_threads(threads, work, 1u);
    dw_conv3d_ctx ctx = {desc,    in,    weights, bias,
                         out,     z_start, z_end, parts};
    if (parts <= 1u) {
        dw_conv3d_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(dw_conv3d_part, &ctx, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_grid3d_dw_conv3d(const bm_grid3d_dw_conv_desc *desc,
                                  const float *in, const float *weights,
                                  const float *bias, float *out,
                                  uint32_t threads)
{
    bm_status st = bm_grid3d_dw_conv_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (in == NULL || weights == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRID3D_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    size_t io_bytes = (size_t)desc->batch * desc->channels * desc->dz *
                      desc->dy * desc->dx * sizeof(float);
    size_t w_bytes = (size_t)desc->channels * desc->ksize * desc->ksize *
                     desc->ksize * sizeof(float);
    size_t b_bytes = (size_t)desc->channels * sizeof(float);
    if (ranges_overlap(in, io_bytes, out, io_bytes) ||
        ranges_overlap(weights, w_bytes, out, io_bytes) ||
        (bias != NULL && ranges_overlap(bias, b_bytes, out, io_bytes))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_grid3d_dw_conv3d_zrange(desc, in, weights, bias, out, 0u,
                                          desc->dz, threads);
}
