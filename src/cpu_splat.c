// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/splat.h>

#include "sme_pool.h"

_Static_assert(sizeof(bm_splat_tile_bbox) == BM_SPLAT_TILE_BBOX_BYTES,
               "bm_splat_tile_bbox must be 16 bytes");
_Static_assert(sizeof(bm_splat_tile_range) == BM_SPLAT_TILE_RANGE_BYTES,
               "bm_splat_tile_range must be 8 bytes");

#define SPLAT_MAX_BYTES ((size_t)4u << 30)
#define SPLAT_SCRATCH_SLOTS 4u
#define SPLAT_SCRATCH_TOTAL_CAP (32u * 1024u * 1024u)
#define SPLAT_BWD_LOCK_COUNT 4096u
#define SPLAT_BWD_LOCK_MASK (SPLAT_BWD_LOCK_COUNT - 1u)
#define SPLAT_BWD_PER_THREAD_MAX_N 32768u

// Exact real Spherical Harmonics basis constants (degrees 0..3).
#define SH_C0 0.28209479177387814f
#define SH_C1 0.4886025119029199f
#define SH_C2_0 1.0925484305920792f
#define SH_C2_1 (-1.0925484305920792f)
#define SH_C2_2 0.31539156525252005f
#define SH_C2_3 (-1.0925484305920792f)
#define SH_C2_4 0.5462742152960396f
#define SH_C3_0 (-0.5900435899266435f)
#define SH_C3_1 2.890611442640554f
#define SH_C3_2 (-0.4570457994644658f)
#define SH_C3_3 0.3731763325901154f
#define SH_C3_4 (-0.4570457994644658f)
#define SH_C3_5 1.445305721320277f
#define SH_C3_6 (-0.5900435899266435f)

// ---------------------------------------------------------------------------
// Core Count & Bounded <= 32 MiB CPU Scratch Pool with Destructor
// ---------------------------------------------------------------------------

static pthread_once_t g_splat_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_splat_pcores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_SPLAT_MAX_THREADS) {
        cores = BM_SPLAT_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_splat_pcores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&g_splat_pcores_once, detect_p_cores);
    return g_splat_pcores;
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

static inline size_t align128(size_t v)
{
    return (v + 127u) & ~(size_t)127u;
}

static inline int mul_overflow_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int check_bytes(size_t elems, size_t elem_sz, size_t *bytes_out)
{
    size_t b = 0u;
    if (mul_overflow_sz(elems, elem_sz, &b) || b > SPLAT_MAX_BYTES) {
        return 0;
    }
    if (bytes_out != NULL) {
        *bytes_out = b;
    }
    return 1;
}

static inline int ptrs_overlap(const void *a, size_t alen, const void *b,
                               size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    return ua < ub + blen && ub < ua + alen;
}

typedef struct splat_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} splat_scratch_slot;

static pthread_mutex_t g_splat_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static splat_scratch_slot g_splat_scratch[SPLAT_SCRATCH_SLOTS];
static size_t g_splat_scratch_total = 0u;

static void *splat_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 128u;
    }
    bytes = align128(bytes);
    *slot_out = -1;
    if (bytes <= SPLAT_SCRATCH_TOTAL_CAP) {
        pthread_mutex_lock(&g_splat_scratch_lock);
        int best = -1;
        for (uint32_t i = 0u; i < SPLAT_SCRATCH_SLOTS; i++) {
            if (!g_splat_scratch[i].in_use && g_splat_scratch[i].ptr != NULL &&
                g_splat_scratch[i].cap >= bytes) {
                if (best < 0 ||
                    g_splat_scratch[i].cap < g_splat_scratch[best].cap) {
                    best = (int)i;
                }
            }
        }
        if (best >= 0) {
            g_splat_scratch[best].in_use = 1;
            *slot_out = best;
            void *p = g_splat_scratch[best].ptr;
            pthread_mutex_unlock(&g_splat_scratch_lock);
            return p;
        }
        int target = -1;
        for (uint32_t i = 0u; i < SPLAT_SCRATCH_SLOTS; i++) {
            if (!g_splat_scratch[i].in_use) {
                target = (int)i;
                break;
            }
        }
        if (target >= 0) {
            size_t want = bytes < 262144u ? 262144u : bytes;
            if (want > SPLAT_SCRATCH_TOTAL_CAP) {
                want = bytes;
            }
            if (g_splat_scratch[target].ptr != NULL) {
                g_splat_scratch_total -= g_splat_scratch[target].cap;
                free(g_splat_scratch[target].ptr);
                g_splat_scratch[target].ptr = NULL;
                g_splat_scratch[target].cap = 0u;
            }
            for (uint32_t i = 0u;
                 i < SPLAT_SCRATCH_SLOTS &&
                 g_splat_scratch_total + want > SPLAT_SCRATCH_TOTAL_CAP;
                 i++) {
                if ((int)i != target && !g_splat_scratch[i].in_use &&
                    g_splat_scratch[i].ptr != NULL) {
                    g_splat_scratch_total -= g_splat_scratch[i].cap;
                    free(g_splat_scratch[i].ptr);
                    g_splat_scratch[i].ptr = NULL;
                    g_splat_scratch[i].cap = 0u;
                }
            }
            if (g_splat_scratch_total + want <= SPLAT_SCRATCH_TOTAL_CAP) {
                void *p = NULL;
                if (posix_memalign(&p, 128u, want) == 0 && p != NULL) {
                    g_splat_scratch[target].ptr = p;
                    g_splat_scratch[target].cap = want;
                    g_splat_scratch[target].in_use = 1;
                    g_splat_scratch_total += want;
                    *slot_out = target;
                    pthread_mutex_unlock(&g_splat_scratch_lock);
                    return p;
                }
            }
        }
        pthread_mutex_unlock(&g_splat_scratch_lock);
    }
    void *p = NULL;
    if (posix_memalign(&p, 128u, bytes) != 0) {
        return NULL;
    }
    return p;
}

static void splat_scratch_return(void *ptr, int slot)
{
    if (ptr == NULL) {
        return;
    }
    if (slot >= 0 && (uint32_t)slot < SPLAT_SCRATCH_SLOTS) {
        pthread_mutex_lock(&g_splat_scratch_lock);
        g_splat_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_splat_scratch_lock);
        return;
    }
    free(ptr);
}

__attribute__((destructor)) static void splat_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_splat_scratch_lock);
    for (uint32_t i = 0u; i < SPLAT_SCRATCH_SLOTS; i++) {
        if (g_splat_scratch[i].ptr != NULL) {
            free(g_splat_scratch[i].ptr);
            g_splat_scratch[i].ptr = NULL;
            g_splat_scratch[i].cap = 0u;
            g_splat_scratch[i].in_use = 0;
        }
    }
    g_splat_scratch_total = 0u;
    pthread_mutex_unlock(&g_splat_scratch_lock);
}

// ---------------------------------------------------------------------------
// Public Helpers & Descriptor Validators
// ---------------------------------------------------------------------------

uint32_t bm_splat_sh_basis_count(uint32_t sh_degree)
{
    if (sh_degree > BM_SPLAT_MAX_SH_DEGREE) {
        return 0u;
    }
    uint32_t d = sh_degree + 1u;
    return d * d;
}

uint32_t bm_splat_grid_x(uint32_t width)
{
    if (width == 0u || width > BM_SPLAT_MAX_DIM) {
        return 0u;
    }
    return (width + BM_SPLAT_TILE_SIZE - 1u) / BM_SPLAT_TILE_SIZE;
}

uint32_t bm_splat_grid_y(uint32_t height)
{
    if (height == 0u || height > BM_SPLAT_MAX_DIM) {
        return 0u;
    }
    return (height + BM_SPLAT_TILE_SIZE - 1u) / BM_SPLAT_TILE_SIZE;
}

uint32_t bm_splat_num_tiles(uint32_t width, uint32_t height)
{
    uint32_t gx = bm_splat_grid_x(width);
    uint32_t gy = bm_splat_grid_y(height);
    if (gx == 0u || gy == 0u) {
        return 0u;
    }
    return gx * gy;
}

uint32_t bm_splat_depth_to_ordered_u32(float depth)
{
    uint32_t bits = 0u;
    memcpy(&bits, &depth, sizeof bits);
    uint32_t mask = (0u - (bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

bm_status bm_splat_camera_check(const bm_splat_camera *cam)
{
    if (cam == NULL) {
        return BM_ERR_ARG;
    }
    if (cam->width == 0u || cam->width > BM_SPLAT_MAX_DIM ||
        cam->height == 0u || cam->height > BM_SPLAT_MAX_DIM) {
        return BM_ERR_ARG;
    }
    if (cam->tile_size != 0u && cam->tile_size != BM_SPLAT_TILE_SIZE) {
        return BM_ERR_ARG;
    }
    if (!isfinite(cam->fx) || cam->fx <= 0.0f || !isfinite(cam->fy) ||
        cam->fy <= 0.0f || !isfinite(cam->cx) || !isfinite(cam->cy) ||
        !isfinite(cam->near_z) || cam->near_z <= 0.0f) {
        return BM_ERR_ARG;
    }
    for (int i = 0; i < 16; i++) {
        if (!isfinite(cam->view[i])) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

bm_status bm_splat_project_desc_check(const bm_splat_project_desc *desc)
{
    if (desc == NULL || desc->n_gaussians == 0u ||
        desc->sh_degree > BM_SPLAT_MAX_SH_DEGREE) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_splat_camera_check(&desc->cam);
    if (st != BM_OK) {
        return st;
    }
    uint32_t K = bm_splat_sh_basis_count(desc->sh_degree);
    size_t tmp = 0u;
    if (!check_bytes((size_t)desc->n_gaussians * (size_t)K, 12u, &tmp) ||
        !check_bytes((size_t)desc->n_gaussians, 16u, &tmp)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_splat_bin_sort_desc_check(const bm_splat_bin_sort_desc *desc)
{
    if (desc == NULL || desc->n_gaussians == 0u || desc->width == 0u ||
        desc->width > BM_SPLAT_MAX_DIM || desc->height == 0u ||
        desc->height > BM_SPLAT_MAX_DIM) {
        return BM_ERR_ARG;
    }
    if (desc->tile_size != 0u && desc->tile_size != BM_SPLAT_TILE_SIZE) {
        return BM_ERR_ARG;
    }
    size_t tmp = 0u;
    if (!check_bytes((size_t)desc->n_gaussians, sizeof(bm_splat_tile_bbox),
                     &tmp) ||
        !check_bytes((size_t)desc->max_isects, sizeof(uint64_t), &tmp)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_splat_raster_desc_check(const bm_splat_raster_desc *desc)
{
    if (desc == NULL || desc->n_gaussians == 0u || desc->width == 0u ||
        desc->width > BM_SPLAT_MAX_DIM || desc->height == 0u ||
        desc->height > BM_SPLAT_MAX_DIM) {
        return BM_ERR_ARG;
    }
    if (desc->tile_size != 0u && desc->tile_size != BM_SPLAT_TILE_SIZE) {
        return BM_ERR_ARG;
    }
    for (int c = 0; c < 3; c++) {
        if (!isfinite(desc->bg_rgb[c])) {
            return BM_ERR_ARG;
        }
    }
    size_t pixels = (size_t)desc->width * (size_t)desc->height;
    size_t tmp = 0u;
    if (!check_bytes(pixels, 12u, &tmp) ||
        !check_bytes((size_t)desc->n_gaussians, 12u, &tmp) ||
        !check_bytes((size_t)desc->n_isects, sizeof(uint32_t), &tmp)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_splat_render_desc_check(const bm_splat_render_desc *desc)
{
    if (desc == NULL || desc->n_gaussians == 0u ||
        desc->sh_degree > BM_SPLAT_MAX_SH_DEGREE) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_splat_camera_check(&desc->cam);
    if (st != BM_OK) {
        return st;
    }
    for (int c = 0; c < 3; c++) {
        if (!isfinite(desc->bg_rgb[c])) {
            return BM_ERR_ARG;
        }
    }
    uint32_t K = bm_splat_sh_basis_count(desc->sh_degree);
    size_t pixels = (size_t)desc->cam.width * (size_t)desc->cam.height;
    size_t tmp = 0u;
    if (!check_bytes((size_t)desc->n_gaussians * (size_t)K, 12u, &tmp) ||
        !check_bytes(pixels, 12u, &tmp) ||
        !check_bytes((size_t)desc->max_isects, sizeof(uint64_t), &tmp)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Fast-Exact Normal-Mode ARM64 NEON exp_f32x4 (<= 1 ULP on [-87.3, 0])
// ---------------------------------------------------------------------------

static inline float32x4_t neon_exp_neg_f32x4(float32x4_t x)
{
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);
    const float32x4_t k_min = vdupq_n_f32(-126.0f);
    const float32x4_t k_max = vdupq_n_f32(127.0f);

    float32x4_t kf = vrndnq_f32(vmulq_f32(x, log2e));
    kf = vmaxq_f32(vminq_f32(kf, k_max), k_min);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, ln2_hi), kf, ln2_lo);
    float32x4_t r2 = vmulq_f32(r, r);

    float32x4_t p = vfmaq_f32(vdupq_n_f32(8.33333377e-3f),
                              vdupq_n_f32(1.38888892e-3f), r);
    p = vfmaq_f32(vdupq_n_f32(4.16666679e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.66666672e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0f), r), p, r2);

    int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t scale =
        vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23));
    float32x4_t res = vmulq_f32(p, scale);
    uint32x4_t under = vcltq_f32(x, vdupq_n_f32(-87.3f));
    return vbslq_f32(under, vdupq_n_f32(0.0f), res);
}

// ---------------------------------------------------------------------------
// Stage 1: 10-Core NEON 3D Gaussian EWA Projection & Degree-0..3 SH
// ---------------------------------------------------------------------------

static inline void eval_sh_one_neon(const float *sh, uint32_t deg, float dx,
                                    float dy, float dz, float *rgb_out)
{
    float b[16];
    b[0] = SH_C0;
    if (deg >= 1u) {
        b[1] = -SH_C1 * dy;
        b[2] = SH_C1 * dz;
        b[3] = -SH_C1 * dx;
    }
    if (deg >= 2u) {
        float xx = dx * dx, yy = dy * dy, zz = dz * dz;
        float xy = dx * dy, yz = dy * dz, xz = dx * dz;
        b[4] = SH_C2_0 * xy;
        b[5] = SH_C2_1 * yz;
        b[6] = SH_C2_2 * (2.0f * zz - xx - yy);
        b[7] = SH_C2_3 * xz;
        b[8] = SH_C2_4 * (xx - yy);
        if (deg >= 3u) {
            b[9] = SH_C3_0 * dy * (3.0f * xx - yy);
            b[10] = SH_C3_1 * xy * dz;
            b[11] = SH_C3_2 * dy * (4.0f * zz - xx - yy);
            b[12] = SH_C3_3 * dz * (2.0f * zz - 3.0f * xx - 3.0f * yy);
            b[13] = SH_C3_4 * dx * (4.0f * zz - xx - yy);
            b[14] = SH_C3_5 * dz * (xx - yy);
            b[15] = SH_C3_6 * dx * (xx - 3.0f * yy);
        }
    }

    float r = 0.5f, g = 0.5f, bl = 0.5f;
    if (deg == 0u) {
        r += b[0] * sh[0];
        g += b[0] * sh[1];
        bl += b[0] * sh[2];
    } else if (deg == 1u) {
        float32x4_t bv = vld1q_f32(b);
        float32x4x3_t s0 = vld3q_f32(sh);
        r += vaddvq_f32(vmulq_f32(s0.val[0], bv));
        g += vaddvq_f32(vmulq_f32(s0.val[1], bv));
        bl += vaddvq_f32(vmulq_f32(s0.val[2], bv));
    } else if (deg == 2u) {
        float32x4_t bv0 = vld1q_f32(b);
        float32x4_t bv1 = vld1q_f32(b + 4);
        float32x4x3_t s0 = vld3q_f32(sh);
        float32x4x3_t s1 = vld3q_f32(sh + 12);
        float32x4_t ar = vfmaq_f32(vmulq_f32(s0.val[0], bv0), s1.val[0], bv1);
        float32x4_t ag = vfmaq_f32(vmulq_f32(s0.val[1], bv0), s1.val[1], bv1);
        float32x4_t ab = vfmaq_f32(vmulq_f32(s0.val[2], bv0), s1.val[2], bv1);
        r += vaddvq_f32(ar) + b[8] * sh[24];
        g += vaddvq_f32(ag) + b[8] * sh[25];
        bl += vaddvq_f32(ab) + b[8] * sh[26];
    } else {
        float32x4_t bv0 = vld1q_f32(b);
        float32x4_t bv1 = vld1q_f32(b + 4);
        float32x4_t bv2 = vld1q_f32(b + 8);
        float32x4_t bv3 = vld1q_f32(b + 12);
        float32x4x3_t s0 = vld3q_f32(sh);
        float32x4x3_t s1 = vld3q_f32(sh + 12);
        float32x4x3_t s2 = vld3q_f32(sh + 24);
        float32x4x3_t s3 = vld3q_f32(sh + 36);
        float32x4_t ar = vfmaq_f32(vmulq_f32(s0.val[0], bv0), s1.val[0], bv1);
        float32x4_t ag = vfmaq_f32(vmulq_f32(s0.val[1], bv0), s1.val[1], bv1);
        float32x4_t ab = vfmaq_f32(vmulq_f32(s0.val[2], bv0), s1.val[2], bv1);
        ar = vfmaq_f32(ar, s2.val[0], bv2);
        ag = vfmaq_f32(ag, s2.val[1], bv2);
        ab = vfmaq_f32(ab, s2.val[2], bv2);
        ar = vfmaq_f32(ar, s3.val[0], bv3);
        ag = vfmaq_f32(ag, s3.val[1], bv3);
        ab = vfmaq_f32(ab, s3.val[2], bv3);
        r += vaddvq_f32(ar);
        g += vaddvq_f32(ag);
        bl += vaddvq_f32(ab);
    }
    rgb_out[0] = r > 0.0f ? r : 0.0f;
    rgb_out[1] = g > 0.0f ? g : 0.0f;
    rgb_out[2] = bl > 0.0f ? bl : 0.0f;
}

static inline void project_scalar_one(const bm_splat_project_desc *desc,
                                      const bm_splat_project_cpu_in *in,
                                      const bm_splat_project_cpu_out *out,
                                      float cam_x, float cam_y, float cam_z,
                                      float lim_x_tan, float lim_y_tan,
                                      uint32_t gx, uint32_t gy, uint32_t K,
                                      uint32_t i)
{
    const float *V = desc->cam.view;
    const float px = in->means3d[3u * i + 0u];
    const float py = in->means3d[3u * i + 1u];
    const float pz = in->means3d[3u * i + 2u];
    const float op = in->opacities[i];

    const float tx = fmaf(V[2], pz, fmaf(V[1], py, fmaf(V[0], px, V[3])));
    const float ty = fmaf(V[6], pz, fmaf(V[5], py, fmaf(V[4], px, V[7])));
    const float tz = fmaf(V[10], pz, fmaf(V[9], py, fmaf(V[8], px, V[11])));

    if (!(tz > desc->cam.near_z) || !(op >= BM_SPLAT_ALPHA_MIN)) {
        out->mean2d[2u * i + 0u] = 0.0f;
        out->mean2d[2u * i + 1u] = 0.0f;
        out->conic[3u * i + 0u] = 0.0f;
        out->conic[3u * i + 1u] = 0.0f;
        out->conic[3u * i + 2u] = 0.0f;
        out->rgb[3u * i + 0u] = 0.0f;
        out->rgb[3u * i + 1u] = 0.0f;
        out->rgb[3u * i + 2u] = 0.0f;
        out->depths[i] = 0.0f;
        out->radii[i] = 0u;
        out->tile_bboxes[i] = (bm_splat_tile_bbox){0u, 0u, 0u, 0u};
        out->tiles_touched[i] = 0u;
        return;
    }

    float qw = in->quats[4u * i + 0u];
    float qx = in->quats[4u * i + 1u];
    float qy = in->quats[4u * i + 2u];
    float qz = in->quats[4u * i + 3u];
    float n2 = qw * qw + qx * qx + qy * qy + qz * qz;
    if (n2 > 1e-24f) {
        float inv_n = 1.0f / sqrtf(n2);
        qw *= inv_n;
        qx *= inv_n;
        qy *= inv_n;
        qz *= inv_n;
    } else {
        qw = 1.0f;
        qx = 0.0f;
        qy = 0.0f;
        qz = 0.0f;
    }

    const float sx = in->scales[3u * i + 0u];
    const float sy = in->scales[3u * i + 1u];
    const float sz = in->scales[3u * i + 2u];

    const float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
    const float r01 = 2.0f * (qx * qy - qw * qz);
    const float r02 = 2.0f * (qx * qz + qw * qy);
    const float r10 = 2.0f * (qx * qy + qw * qz);
    const float r11 = 1.0f - 2.0f * (qx * qx + qz * qz);
    const float r12 = 2.0f * (qy * qz - qw * qx);
    const float r20 = 2.0f * (qx * qz - qw * qy);
    const float r21 = 2.0f * (qy * qz + qw * qx);
    const float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);

    const float m00 = r00 * sx, m01 = r01 * sy, m02 = r02 * sz;
    const float m10 = r10 * sx, m11 = r11 * sy, m12 = r12 * sz;
    const float m20 = r20 * sx, m21 = r21 * sy, m22 = r22 * sz;

    const float inv_z = 1.0f / tz;
    const float inv_z2 = inv_z * inv_z;
    const float limx = lim_x_tan * tz;
    const float limy = lim_y_tan * tz;
    float txc = tx;
    if (txc < -limx) txc = -limx;
    if (txc > limx) txc = limx;
    float tyc = ty;
    if (tyc < -limy) tyc = -limy;
    if (tyc > limy) tyc = limy;

    const float j00 = desc->cam.fx * inv_z;
    const float j02 = -desc->cam.fx * txc * inv_z2;
    const float j11 = desc->cam.fy * inv_z;
    const float j12 = -desc->cam.fy * tyc * inv_z2;

    const float t00 = j00 * V[0] + j02 * V[8];
    const float t01 = j00 * V[1] + j02 * V[9];
    const float t02 = j00 * V[2] + j02 * V[10];
    const float t10 = j11 * V[4] + j12 * V[8];
    const float t11 = j11 * V[5] + j12 * V[9];
    const float t12 = j11 * V[6] + j12 * V[10];

    const float a00 = t00 * m00 + t01 * m10 + t02 * m20;
    const float a01 = t00 * m01 + t01 * m11 + t02 * m21;
    const float a02 = t00 * m02 + t01 * m12 + t02 * m22;
    const float a10 = t10 * m00 + t11 * m10 + t12 * m20;
    const float a11 = t10 * m01 + t11 * m11 + t12 * m21;
    const float a12 = t10 * m02 + t11 * m12 + t12 * m22;

    const float c00 = a00 * a00 + a01 * a01 + a02 * a02 + BM_SPLAT_COV2D_EPS;
    const float c01 = a00 * a10 + a01 * a11 + a02 * a12;
    const float c11 = a10 * a10 + a11 * a11 + a12 * a12 + BM_SPLAT_COV2D_EPS;

    const float det = c00 * c11 - c01 * c01;
    if (!(det > 0.0f) || !isfinite(det)) {
        out->mean2d[2u * i + 0u] = 0.0f;
        out->mean2d[2u * i + 1u] = 0.0f;
        out->conic[3u * i + 0u] = 0.0f;
        out->conic[3u * i + 1u] = 0.0f;
        out->conic[3u * i + 2u] = 0.0f;
        out->rgb[3u * i + 0u] = 0.0f;
        out->rgb[3u * i + 1u] = 0.0f;
        out->rgb[3u * i + 2u] = 0.0f;
        out->depths[i] = 0.0f;
        out->radii[i] = 0u;
        out->tile_bboxes[i] = (bm_splat_tile_bbox){0u, 0u, 0u, 0u};
        out->tiles_touched[i] = 0u;
        return;
    }

    const float u = fmaf(desc->cam.fx * tx, inv_z, desc->cam.cx);
    const float v = fmaf(desc->cam.fy * ty, inv_z, desc->cam.cy);
    const float mid = 0.5f * (c00 + c11);
    const float hd = 0.5f * (c00 - c11);
    const float lmax = mid + sqrtf(hd * hd + c01 * c01);
    const float max_r = (float)(desc->cam.width + desc->cam.height);
    float rad_f = ceilf(3.0f * sqrtf(lmax));
    if (rad_f > max_r) rad_f = max_r;

    const float gxf = (float)gx;
    const float gyf = (float)gy;
    int tx_min = (int)fmaxf(0.0f, fminf(gxf, floorf((u - rad_f) * 0.0625f)));
    int ty_min = (int)fmaxf(0.0f, fminf(gyf, floorf((v - rad_f) * 0.0625f)));
    int tx_max = (int)fmaxf(0.0f, fminf(gxf, ceilf((u + rad_f) * 0.0625f)));
    int ty_max = (int)fmaxf(0.0f, fminf(gyf, ceilf((v + rad_f) * 0.0625f)));

    if (!isfinite(u) || !isfinite(v) || tx_min >= tx_max || ty_min >= ty_max) {
        out->mean2d[2u * i + 0u] = 0.0f;
        out->mean2d[2u * i + 1u] = 0.0f;
        out->conic[3u * i + 0u] = 0.0f;
        out->conic[3u * i + 1u] = 0.0f;
        out->conic[3u * i + 2u] = 0.0f;
        out->rgb[3u * i + 0u] = 0.0f;
        out->rgb[3u * i + 1u] = 0.0f;
        out->rgb[3u * i + 2u] = 0.0f;
        out->depths[i] = 0.0f;
        out->radii[i] = 0u;
        out->tile_bboxes[i] = (bm_splat_tile_bbox){0u, 0u, 0u, 0u};
        out->tiles_touched[i] = 0u;
        return;
    }

    const float inv_det = 1.0f / det;
    out->mean2d[2u * i + 0u] = u;
    out->mean2d[2u * i + 1u] = v;
    out->conic[3u * i + 0u] = c11 * inv_det;
    out->conic[3u * i + 1u] = -c01 * inv_det;
    out->conic[3u * i + 2u] = c00 * inv_det;
    out->depths[i] = tz;
    out->radii[i] = (uint32_t)rad_f;
    out->tile_bboxes[i] = (bm_splat_tile_bbox){
        (uint32_t)tx_min, (uint32_t)ty_min, (uint32_t)tx_max, (uint32_t)ty_max};
    out->tiles_touched[i] =
        (uint32_t)(tx_max - tx_min) * (uint32_t)(ty_max - ty_min);

    float dx = px - cam_x, dy = py - cam_y, dz = pz - cam_z;
    float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > 1e-24f) {
        float inv_d = 1.0f / sqrtf(d2);
        dx *= inv_d;
        dy *= inv_d;
        dz *= inv_d;
    } else {
        dx = 0.0f;
        dy = 0.0f;
        dz = 1.0f;
    }
    eval_sh_one_neon(in->sh_coeffs + (size_t)i * K * 3u, desc->sh_degree, dx,
                     dy, dz, out->rgb + (size_t)i * 3u);
}

typedef struct proj_worker_ctx {
    const bm_splat_project_desc *desc;
    const bm_splat_project_cpu_in *in;
    const bm_splat_project_cpu_out *out;
    uint32_t g_start;
    uint32_t g_end;
    uint32_t parts;
    uint32_t gx;
    uint32_t gy;
    uint32_t K;
    float cam_x, cam_y, cam_z;
    float lim_x_tan, lim_y_tan;
} proj_worker_ctx;

static void project_worker(void *vctx, uint32_t part)
{
    const proj_worker_ctx *c = (const proj_worker_ctx *)vctx;
    const uint32_t count = c->g_end - c->g_start;
    const uint32_t s0 =
        c->g_start + (uint32_t)(((uint64_t)count * part) / c->parts);
    const uint32_t s1 =
        c->g_start + (uint32_t)(((uint64_t)count * (part + 1u)) / c->parts);

    const bm_splat_project_desc *desc = c->desc;
    const bm_splat_project_cpu_in *in = c->in;
    const bm_splat_project_cpu_out *out = c->out;
    const float *V = desc->cam.view;
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_two = vdupq_n_f32(2.0f);
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    const float32x4_t v_three = vdupq_n_f32(3.0f);
    const float32x4_t v_inv16 = vdupq_n_f32(0.0625f);
    const float32x4_t v_eps = vdupq_n_f32(BM_SPLAT_COV2D_EPS);
    const float32x4_t v_near = vdupq_n_f32(desc->cam.near_z);
    const float32x4_t v_amin = vdupq_n_f32(BM_SPLAT_ALPHA_MIN);
    const float32x4_t v_tiny = vdupq_n_f32(1e-24f);
    const float32x4_t v_fx = vdupq_n_f32(desc->cam.fx);
    const float32x4_t v_fy = vdupq_n_f32(desc->cam.fy);
    const float32x4_t v_cx = vdupq_n_f32(desc->cam.cx);
    const float32x4_t v_cy = vdupq_n_f32(desc->cam.cy);
    const float32x4_t v_limxt = vdupq_n_f32(c->lim_x_tan);
    const float32x4_t v_limyt = vdupq_n_f32(c->lim_y_tan);
    const float32x4_t v_maxr =
        vdupq_n_f32((float)(desc->cam.width + desc->cam.height));
    const int32x4_t i_zero = vdupq_n_s32(0);
    const int32x4_t i_gx = vdupq_n_s32((int32_t)c->gx);
    const int32x4_t i_gy = vdupq_n_s32((int32_t)c->gy);
    const float32x4_t v_camx = vdupq_n_f32(c->cam_x);
    const float32x4_t v_camy = vdupq_n_f32(c->cam_y);
    const float32x4_t v_camz = vdupq_n_f32(c->cam_z);

    uint32_t i = s0;
    for (; i + 4u <= s1; i += 4u) {
        float32x4x3_t pm = vld3q_f32(in->means3d + (size_t)i * 3u);
        float32x4_t px = pm.val[0], py = pm.val[1], pz = pm.val[2];
        float32x4_t op = vld1q_f32(in->opacities + i);

        float32x4_t tx = vfmaq_n_f32(
            vfmaq_n_f32(vfmaq_n_f32(vdupq_n_f32(V[3]), px, V[0]), py, V[1]), pz,
            V[2]);
        float32x4_t ty = vfmaq_n_f32(
            vfmaq_n_f32(vfmaq_n_f32(vdupq_n_f32(V[7]), px, V[4]), py, V[5]), pz,
            V[6]);
        float32x4_t tz = vfmaq_n_f32(
            vfmaq_n_f32(vfmaq_n_f32(vdupq_n_f32(V[11]), px, V[8]), py, V[9]),
            pz, V[10]);

        uint32x4_t valid =
            vandq_u32(vcgtq_f32(tz, v_near), vcgeq_f32(op, v_amin));
        if (vmaxvq_u32(valid) == 0u) {
            memset(out->mean2d + (size_t)i * 2u, 0, 8u * sizeof(float));
            memset(out->conic + (size_t)i * 3u, 0, 12u * sizeof(float));
            memset(out->rgb + (size_t)i * 3u, 0, 12u * sizeof(float));
            memset(out->depths + i, 0, 4u * sizeof(float));
            memset(out->radii + i, 0, 4u * sizeof(uint32_t));
            memset(out->tile_bboxes + i, 0, 4u * sizeof(bm_splat_tile_bbox));
            memset(out->tiles_touched + i, 0, 4u * sizeof(uint32_t));
            continue;
        }

        float32x4x4_t qv = vld4q_f32(in->quats + (size_t)i * 4u);
        float32x4_t qw = qv.val[0], qx = qv.val[1], qy = qv.val[2],
                    qz = qv.val[3];
        float32x4_t n2 = vfmaq_f32(
            vfmaq_f32(vfmaq_f32(vmulq_f32(qw, qw), qx, qx), qy, qy), qz, qz);
        uint32x4_t q_ok = vcgtq_f32(n2, v_tiny);
        float32x4_t safe_n2 = vbslq_f32(q_ok, n2, v_one);
        float32x4_t inv_n = vdivq_f32(v_one, vsqrtq_f32(safe_n2));
        qw = vbslq_f32(q_ok, vmulq_f32(qw, inv_n), v_one);
        qx = vbslq_f32(q_ok, vmulq_f32(qx, inv_n), v_zero);
        qy = vbslq_f32(q_ok, vmulq_f32(qy, inv_n), v_zero);
        qz = vbslq_f32(q_ok, vmulq_f32(qz, inv_n), v_zero);

        float32x4x3_t sv = vld3q_f32(in->scales + (size_t)i * 3u);
        float32x4_t sx = sv.val[0], sy = sv.val[1], sz = sv.val[2];

        float32x4_t qxx = vmulq_f32(qx, qx), qyy = vmulq_f32(qy, qy),
                    qzz = vmulq_f32(qz, qz);
        float32x4_t qxy = vmulq_f32(qx, qy), qxz = vmulq_f32(qx, qz),
                    qyz = vmulq_f32(qy, qz);
        float32x4_t qwx = vmulq_f32(qw, qx), qwy = vmulq_f32(qw, qy),
                    qwz = vmulq_f32(qw, qz);

        float32x4_t m00 = vmulq_f32(vfmsq_f32(v_one, v_two, vaddq_f32(qyy, qzz)), sx);
        float32x4_t m01 = vmulq_f32(vmulq_f32(v_two, vsubq_f32(qxy, qwz)), sy);
        float32x4_t m02 = vmulq_f32(vmulq_f32(v_two, vaddq_f32(qxz, qwy)), sz);
        float32x4_t m10 = vmulq_f32(vmulq_f32(v_two, vaddq_f32(qxy, qwz)), sx);
        float32x4_t m11 = vmulq_f32(vfmsq_f32(v_one, v_two, vaddq_f32(qxx, qzz)), sy);
        float32x4_t m12 = vmulq_f32(vmulq_f32(v_two, vsubq_f32(qyz, qwx)), sz);
        float32x4_t m20 = vmulq_f32(vmulq_f32(v_two, vsubq_f32(qxz, qwy)), sx);
        float32x4_t m21 = vmulq_f32(vmulq_f32(v_two, vaddq_f32(qyz, qwx)), sy);
        float32x4_t m22 = vmulq_f32(vfmsq_f32(v_one, v_two, vaddq_f32(qxx, qyy)), sz);

        float32x4_t safe_tz = vbslq_f32(valid, tz, v_one);
        float32x4_t inv_z = vdivq_f32(v_one, safe_tz);
        float32x4_t inv_z2 = vmulq_f32(inv_z, inv_z);
        float32x4_t limx = vmulq_f32(v_limxt, safe_tz);
        float32x4_t limy = vmulq_f32(v_limyt, safe_tz);
        float32x4_t txc = vmaxq_f32(vminq_f32(tx, limx), vnegq_f32(limx));
        float32x4_t tyc = vmaxq_f32(vminq_f32(ty, limy), vnegq_f32(limy));

        float32x4_t j00 = vmulq_f32(v_fx, inv_z);
        float32x4_t j02 = vnegq_f32(vmulq_f32(vmulq_f32(v_fx, txc), inv_z2));
        float32x4_t j11 = vmulq_f32(v_fy, inv_z);
        float32x4_t j12 = vnegq_f32(vmulq_f32(vmulq_f32(v_fy, tyc), inv_z2));

        float32x4_t t00 = vfmaq_n_f32(vmulq_n_f32(j00, V[0]), j02, V[8]);
        float32x4_t t01 = vfmaq_n_f32(vmulq_n_f32(j00, V[1]), j02, V[9]);
        float32x4_t t02 = vfmaq_n_f32(vmulq_n_f32(j00, V[2]), j02, V[10]);
        float32x4_t t10 = vfmaq_n_f32(vmulq_n_f32(j11, V[4]), j12, V[8]);
        float32x4_t t11 = vfmaq_n_f32(vmulq_n_f32(j11, V[5]), j12, V[9]);
        float32x4_t t12 = vfmaq_n_f32(vmulq_n_f32(j11, V[6]), j12, V[10]);

        float32x4_t a00 = vfmaq_f32(vfmaq_f32(vmulq_f32(t00, m00), t01, m10), t02, m20);
        float32x4_t a01 = vfmaq_f32(vfmaq_f32(vmulq_f32(t00, m01), t01, m11), t02, m21);
        float32x4_t a02 = vfmaq_f32(vfmaq_f32(vmulq_f32(t00, m02), t01, m12), t02, m22);
        float32x4_t a10 = vfmaq_f32(vfmaq_f32(vmulq_f32(t10, m00), t11, m10), t12, m20);
        float32x4_t a11 = vfmaq_f32(vfmaq_f32(vmulq_f32(t10, m01), t11, m11), t12, m21);
        float32x4_t a12 = vfmaq_f32(vfmaq_f32(vmulq_f32(t10, m02), t11, m12), t12, m22);

        float32x4_t c00 = vfmaq_f32(vfmaq_f32(vfmaq_f32(v_eps, a00, a00), a01, a01), a02, a02);
        float32x4_t c01 = vfmaq_f32(vfmaq_f32(vmulq_f32(a00, a10), a01, a11), a02, a12);
        float32x4_t c11 = vfmaq_f32(vfmaq_f32(vfmaq_f32(v_eps, a10, a10), a11, a11), a12, a12);

        float32x4_t det = vfmsq_f32(vmulq_f32(c00, c11), c01, c01);
        valid = vandq_u32(
            valid, vandq_u32(vcgtq_f32(det, v_zero),
                             vcltq_f32(det, vdupq_n_f32(3.4e38f))));
        float32x4_t safe_det = vbslq_f32(valid, det, v_one);
        float32x4_t inv_det = vdivq_f32(v_one, safe_det);

        float32x4_t u = vfmaq_f32(v_cx, vmulq_f32(v_fx, tx), inv_z);
        float32x4_t v = vfmaq_f32(v_cy, vmulq_f32(v_fy, ty), inv_z);

        float32x4_t mid = vmulq_f32(v_half, vaddq_f32(c00, c11));
        float32x4_t hd = vmulq_f32(v_half, vsubq_f32(c00, c11));
        float32x4_t disc = vfmaq_f32(vmulq_f32(hd, hd), c01, c01);
        float32x4_t lmax = vmaxq_f32(vaddq_f32(mid, vsqrtq_f32(disc)), v_zero);
        float32x4_t rad_f =
            vminq_f32(vrndpq_f32(vmulq_f32(v_three, vsqrtq_f32(lmax))), v_maxr);

        int32x4_t txmin = vcvtq_s32_f32(
            vrndmq_f32(vmulq_f32(vsubq_f32(u, rad_f), v_inv16)));
        int32x4_t tymin = vcvtq_s32_f32(
            vrndmq_f32(vmulq_f32(vsubq_f32(v, rad_f), v_inv16)));
        int32x4_t txmax = vcvtq_s32_f32(
            vrndpq_f32(vmulq_f32(vaddq_f32(u, rad_f), v_inv16)));
        int32x4_t tymax = vcvtq_s32_f32(
            vrndpq_f32(vmulq_f32(vaddq_f32(v, rad_f), v_inv16)));

        txmin = vminq_s32(vmaxq_s32(txmin, i_zero), i_gx);
        tymin = vminq_s32(vmaxq_s32(tymin, i_zero), i_gy);
        txmax = vminq_s32(vmaxq_s32(txmax, i_zero), i_gx);
        tymax = vminq_s32(vmaxq_s32(tymax, i_zero), i_gy);

        valid = vandq_u32(valid, vcgtq_s32(txmax, txmin));
        valid = vandq_u32(valid, vcgtq_s32(tymax, tymin));

        // Mask culled elements to exact 0.
        float32x4x2_t m2_out;
        m2_out.val[0] = vbslq_f32(valid, u, v_zero);
        m2_out.val[1] = vbslq_f32(valid, v, v_zero);
        vst2q_f32(out->mean2d + (size_t)i * 2u, m2_out);

        float32x4x3_t con_out;
        con_out.val[0] = vbslq_f32(valid, vmulq_f32(c11, inv_det), v_zero);
        con_out.val[1] =
            vbslq_f32(valid, vnegq_f32(vmulq_f32(c01, inv_det)), v_zero);
        con_out.val[2] = vbslq_f32(valid, vmulq_f32(c00, inv_det), v_zero);
        vst3q_f32(out->conic + (size_t)i * 3u, con_out);

        vst1q_f32(out->depths + i, vbslq_f32(valid, tz, v_zero));
        uint32x4_t rad_u =
            vandq_u32(valid, vcvtq_u32_f32(vmaxq_f32(rad_f, v_zero)));
        vst1q_u32(out->radii + i, rad_u);

        uint32x4x4_t bb_out;
        bb_out.val[0] = vandq_u32(valid, vreinterpretq_u32_s32(txmin));
        bb_out.val[1] = vandq_u32(valid, vreinterpretq_u32_s32(tymin));
        bb_out.val[2] = vandq_u32(valid, vreinterpretq_u32_s32(txmax));
        bb_out.val[3] = vandq_u32(valid, vreinterpretq_u32_s32(tymax));
        vst4q_u32((uint32_t *)(out->tile_bboxes + i), bb_out);

        uint32x4_t tt = vandq_u32(
            valid, vmulq_u32(vreinterpretq_u32_s32(vsubq_s32(txmax, txmin)),
                             vreinterpretq_u32_s32(vsubq_s32(tymax, tymin))));
        vst1q_u32(out->tiles_touched + i, tt);

        uint32_t vmask[4];
        vst1q_u32(vmask, valid);
        if ((vmask[0] | vmask[1] | vmask[2] | vmask[3]) == 0u) {
            memset(out->rgb + (size_t)i * 3u, 0, 12u * sizeof(float));
            continue;
        }

        // Normalized view direction in 4-wide NEON, then fast vld3q SH eval.
        float32x4_t vx = vsubq_f32(px, v_camx);
        float32x4_t vy = vsubq_f32(py, v_camy);
        float32x4_t vz = vsubq_f32(pz, v_camz);
        float32x4_t d2 =
            vfmaq_f32(vfmaq_f32(vmulq_f32(vx, vx), vy, vy), vz, vz);
        uint32x4_t d_ok = vcgtq_f32(d2, v_tiny);
        float32x4_t inv_d =
            vdivq_f32(v_one, vsqrtq_f32(vbslq_f32(d_ok, d2, v_one)));
        float dx4[4], dy4[4], dz4[4];
        vst1q_f32(dx4, vbslq_f32(d_ok, vmulq_f32(vx, inv_d), v_zero));
        vst1q_f32(dy4, vbslq_f32(d_ok, vmulq_f32(vy, inv_d), v_zero));
        vst1q_f32(dz4, vbslq_f32(d_ok, vmulq_f32(vz, inv_d), v_one));

        for (uint32_t k = 0u; k < 4u; k++) {
            float *dst = out->rgb + (size_t)(i + k) * 3u;
            if (vmask[k] != 0u) {
                eval_sh_one_neon(in->sh_coeffs + (size_t)(i + k) * c->K * 3u,
                                 desc->sh_degree, dx4[k], dy4[k], dz4[k], dst);
            } else {
                dst[0] = 0.0f;
                dst[1] = 0.0f;
                dst[2] = 0.0f;
            }
        }
    }

    for (; i < s1; i++) {
        project_scalar_one(desc, in, out, c->cam_x, c->cam_y, c->cam_z,
                           c->lim_x_tan, c->lim_y_tan, c->gx, c->gy, c->K, i);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_splat_project_range_f32(
    const bm_splat_project_desc *desc, const bm_splat_project_cpu_in *in,
    const bm_splat_project_cpu_out *out, uint32_t g_start, uint32_t g_end,
    uint32_t threads)
{
    if (g_start >= g_end) {
        return BM_OK;
    }
    const float *V = desc->cam.view;
    proj_worker_ctx ctx;
    ctx.desc = desc;
    ctx.in = in;
    ctx.out = out;
    ctx.g_start = g_start;
    ctx.g_end = g_end;
    ctx.gx = bm_splat_grid_x(desc->cam.width);
    ctx.gy = bm_splat_grid_y(desc->cam.height);
    ctx.K = bm_splat_sh_basis_count(desc->sh_degree);
    ctx.cam_x = -(V[0] * V[3] + V[4] * V[7] + V[8] * V[11]);
    ctx.cam_y = -(V[1] * V[3] + V[5] * V[7] + V[9] * V[11]);
    ctx.cam_z = -(V[2] * V[3] + V[6] * V[7] + V[10] * V[11]);
    ctx.lim_x_tan = 1.3f * (0.5f * (float)desc->cam.width / desc->cam.fx);
    ctx.lim_y_tan = 1.3f * (0.5f * (float)desc->cam.height / desc->cam.fy);
    ctx.parts = resolve_threads(threads, (uint64_t)(g_end - g_start), 256u);
    if (ctx.parts <= 1u) {
        project_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(project_worker, &ctx, ctx.parts);
    }
    return BM_OK;
}

bm_status bm_cpu_splat_project_f32(const bm_splat_project_desc *desc,
                                   const bm_splat_project_cpu_in *in,
                                   const bm_splat_project_cpu_out *out,
                                   uint32_t threads)
{
    if (threads > BM_SPLAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_splat_project_desc_check(desc);
    if (st != BM_OK || in == NULL || out == NULL) {
        return st != BM_OK ? st : BM_ERR_ARG;
    }
    if (in->means3d == NULL || in->quats == NULL || in->scales == NULL ||
        in->opacities == NULL || in->sh_coeffs == NULL || out->mean2d == NULL ||
        out->conic == NULL || out->rgb == NULL || out->depths == NULL ||
        out->radii == NULL || out->tile_bboxes == NULL ||
        out->tiles_touched == NULL) {
        return BM_ERR_ARG;
    }

    const size_t N = desc->n_gaussians;
    const size_t K = bm_splat_sh_basis_count(desc->sh_degree);
    const void *in_ptrs[5] = {in->means3d, in->quats, in->scales, in->opacities,
                              in->sh_coeffs};
    const size_t in_lens[5] = {N * 12u, N * 16u, N * 12u, N * 4u,
                               N * K * 12u};
    const void *out_ptrs[7] = {out->mean2d,      out->conic,
                               out->rgb,         out->depths,
                               out->radii,       out->tile_bboxes,
                               out->tiles_touched};
    const size_t out_lens[7] = {N * 8u,  N * 12u, N * 12u, N * 4u,
                                N * 4u,  N * 16u, N * 4u};
    for (int o = 0; o < 7; o++) {
        for (int a = 0; a < 5; a++) {
            if (ptrs_overlap(out_ptrs[o], out_lens[o], in_ptrs[a],
                             in_lens[a])) {
                return BM_ERR_ARG;
            }
        }
        for (int o2 = o + 1; o2 < 7; o2++) {
            if (ptrs_overlap(out_ptrs[o], out_lens[o], out_ptrs[o2],
                             out_lens[o2])) {
                return BM_ERR_ARG;
            }
        }
    }

    return bm_cpu_splat_project_range_f32(desc, in, out, 0u, desc->n_gaussians,
                                          threads);
}

// ---------------------------------------------------------------------------
// Stage 2: 10-Core Parallel Prefix Scan, 64-Bit Radix Sort, & Tile Ranges
// ---------------------------------------------------------------------------

typedef struct scan_ctx {
    const uint32_t *in;
    uint32_t *offsets;
    uint32_t n;
    uint32_t parts;
    uint64_t part_sums[BM_SPLAT_MAX_THREADS];
    uint64_t part_base[BM_SPLAT_MAX_THREADS];
} scan_ctx;

static void scan_sum_worker(void *vctx, uint32_t part)
{
    scan_ctx *c = (scan_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * part) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (part + 1u)) / c->parts);
    uint64_t s = 0ull;
    for (uint32_t i = i0; i < i1; i++) {
        s += c->in[i];
    }
    c->part_sums[part] = s;
}

static void scan_write_worker(void *vctx, uint32_t part)
{
    scan_ctx *c = (scan_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * part) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (part + 1u)) / c->parts);
    uint32_t acc = (uint32_t)c->part_base[part];
    for (uint32_t i = i0; i < i1; i++) {
        c->offsets[i] = acc;
        acc += c->in[i];
    }
}

typedef struct emit_ctx {
    const float *depths;
    const bm_splat_tile_bbox *bboxes;
    const uint32_t *touched;
    const uint32_t *offsets;
    uint64_t *keys;
    uint32_t *vals;
    uint32_t n;
    uint32_t gx;
    uint32_t gy;
    uint32_t total_M;
    uint32_t parts;
} emit_ctx;

static void emit_worker(void *vctx, uint32_t part)
{
    const emit_ctx *c = (const emit_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * part) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (part + 1u)) / c->parts);
    for (uint32_t i = i0; i < i1; i++) {
        uint32_t tt = c->touched[i];
        if (tt == 0u) {
            continue;
        }
        uint32_t pos = c->offsets[i];
        uint32_t limit = pos + tt;
        if (limit > c->total_M) {
            limit = c->total_M;
        }
        bm_splat_tile_bbox bb = c->bboxes[i];
        if (bb.tx_max > c->gx) bb.tx_max = c->gx;
        if (bb.ty_max > c->gy) bb.ty_max = c->gy;
        uint64_t ord_d = (uint64_t)bm_splat_depth_to_ordered_u32(c->depths[i]);
        for (uint32_t ty = bb.ty_min; ty < bb.ty_max && pos < limit; ty++) {
            uint32_t row = ty * c->gx;
            for (uint32_t tx = bb.tx_min; tx < bb.tx_max && pos < limit; tx++) {
                uint64_t tid = (uint64_t)(row + tx);
                c->keys[pos] = (tid << 32) | ord_d;
                c->vals[pos] = i;
                pos++;
            }
        }
        // Defensive zero-fill if caller supplied inconsistent touched > bbox.
        while (pos < limit) {
            c->keys[pos] = ord_d;
            c->vals[pos] = i;
            pos++;
        }
    }
}

typedef struct radix64_ctx {
    const uint64_t *src_k;
    const uint32_t *src_v;
    uint64_t *dst_k;
    uint32_t *dst_v;
    uint32_t n;
    uint32_t shift;
    uint32_t parts;
    int write_keys;
    uint32_t hist[BM_SPLAT_MAX_THREADS][256];
} radix64_ctx;

static void radix64_hist_worker(void *vctx, uint32_t part)
{
    radix64_ctx *c = (radix64_ctx *)vctx;
    uint32_t *h = c->hist[part];
    memset(h, 0, 256u * sizeof(uint32_t));
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * part) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (part + 1u)) / c->parts);
    const uint64_t *sk = c->src_k;
    const uint32_t sh = c->shift;
    for (uint32_t i = i0; i < i1; i++) {
        h[(sk[i] >> sh) & 0xFFu]++;
    }
}

static void radix64_scatter_worker(void *vctx, uint32_t part)
{
    radix64_ctx *c = (radix64_ctx *)vctx;
    uint32_t off[256];
    memcpy(off, c->hist[part], sizeof off);
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * part) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (part + 1u)) / c->parts);
    const uint64_t *sk = c->src_k;
    const uint32_t *sv = c->src_v;
    uint64_t *dk = c->dst_k;
    uint32_t *dv = c->dst_v;
    const uint32_t sh = c->shift;
    if (c->write_keys) {
        for (uint32_t i = i0; i < i1; i++) {
            uint64_t k = sk[i];
            uint32_t d = (uint32_t)((k >> sh) & 0xFFu);
            uint32_t p = off[d]++;
            dk[p] = k;
            dv[p] = sv[i];
        }
    } else {
        for (uint32_t i = i0; i < i1; i++) {
            uint64_t k = sk[i];
            uint32_t d = (uint32_t)((k >> sh) & 0xFFu);
            uint32_t p = off[d]++;
            dv[p] = sv[i];
        }
    }
}

typedef struct range_ctx {
    const uint64_t *keys;
    bm_splat_tile_range *ranges;
    uint32_t M;
    uint32_t num_tiles;
    uint32_t parts;
} range_ctx;

static void range_worker(void *vctx, uint32_t part)
{
    const range_ctx *c = (const range_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->M * part) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->M * (part + 1u)) / c->parts);
    const uint64_t *k = c->keys;
    bm_splat_tile_range *r = c->ranges;
    const uint32_t nt = c->num_tiles;
    for (uint32_t i = i0; i < i1; i++) {
        uint32_t cur = (uint32_t)(k[i] >> 32);
        if (i == 0u) {
            if (cur < nt) r[cur].start = 0u;
        } else {
            uint32_t prev = (uint32_t)(k[i - 1u] >> 32);
            if (cur != prev) {
                if (prev < nt) r[prev].end = i;
                if (cur < nt) r[cur].start = i;
            }
        }
        if (i + 1u == c->M) {
            if (cur < nt) r[cur].end = c->M;
        }
    }
}

static uint32_t high_radix_passes(uint32_t num_tiles)
{
    if (num_tiles <= 256u) {
        return 1u;
    }
    if (num_tiles <= 65536u) {
        return 2u;
    }
    return 3u;
}

bm_status bm_cpu_splat_bin_sort(const bm_splat_bin_sort_desc *desc,
                                const bm_splat_bin_sort_cpu_in *in,
                                const bm_splat_bin_sort_cpu_out *out,
                                uint32_t *out_isect_count, uint32_t threads)
{
    if (threads > BM_SPLAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_splat_bin_sort_desc_check(desc);
    if (st != BM_OK || in == NULL || out == NULL) {
        return st != BM_OK ? st : BM_ERR_ARG;
    }
    if (in->depths == NULL || in->tile_bboxes == NULL ||
        in->tiles_touched == NULL || out->tile_ranges == NULL ||
        (desc->max_isects > 0u && out->sorted_vals == NULL)) {
        return BM_ERR_ARG;
    }

    const uint32_t N = desc->n_gaussians;
    const uint32_t gx = bm_splat_grid_x(desc->width);
    const uint32_t gy = bm_splat_grid_y(desc->height);
    const uint32_t num_tiles = gx * gy;

    const size_t dep_b = (size_t)N * sizeof(float);
    const size_t bb_b = (size_t)N * sizeof(bm_splat_tile_bbox);
    const size_t tt_b = (size_t)N * sizeof(uint32_t);
    const size_t sk_b = (size_t)desc->max_isects * sizeof(uint64_t);
    const size_t sv_b = (size_t)desc->max_isects * sizeof(uint32_t);
    const size_t tr_b = (size_t)num_tiles * sizeof(bm_splat_tile_range);

    const void *in_ptrs[3] = {in->depths, in->tile_bboxes, in->tiles_touched};
    const size_t in_lens[3] = {dep_b, bb_b, tt_b};
    const void *out_ptrs[3] = {out->sorted_keys, out->sorted_vals,
                               out->tile_ranges};
    const size_t out_lens[3] = {out->sorted_keys != NULL ? sk_b : 0u,
                                desc->max_isects > 0u ? sv_b : 0u, tr_b};
    for (int o = 0; o < 3; o++) {
        for (int a = 0; a < 3; a++) {
            if (ptrs_overlap(out_ptrs[o], out_lens[o], in_ptrs[a],
                             in_lens[a])) {
                return BM_ERR_ARG;
            }
        }
        for (int o2 = o + 1; o2 < 3; o2++) {
            if (ptrs_overlap(out_ptrs[o], out_lens[o], out_ptrs[o2],
                             out_lens[o2])) {
                return BM_ERR_ARG;
            }
        }
    }

    // Pass 1: Exclusive prefix sum of tiles_touched -> exact total M.
    scan_ctx sc;
    memset(&sc, 0, sizeof sc);
    sc.in = in->tiles_touched;
    sc.n = N;
    sc.parts = resolve_threads(threads, N, 4096u);
    if (sc.parts <= 1u) {
        scan_sum_worker(&sc, 0u);
    } else {
        bm_sme_pool_run(scan_sum_worker, &sc, sc.parts);
    }
    uint64_t total64 = 0ull;
    for (uint32_t p = 0u; p < sc.parts; p++) {
        sc.part_base[p] = total64;
        total64 += sc.part_sums[p];
    }
    if (total64 > (uint64_t)UINT32_MAX) {
        if (out_isect_count != NULL) {
            *out_isect_count = UINT32_MAX;
        }
        return BM_ERR_RANGE;
    }
    const uint32_t M = (uint32_t)total64;
    if (out_isect_count != NULL) {
        *out_isect_count = M;
    }
    if (M > desc->max_isects) {
        return BM_ERR_RANGE;
    }

    memset(out->tile_ranges, 0, tr_b);
    if (M == 0u) {
        return BM_OK;
    }

    // Borrow scratch: offsets[N] + ping-pong keys/vals [M].
    const uint32_t n_passes = 4u + high_radix_passes(num_tiles);
    size_t off_bytes = align128((size_t)N * sizeof(uint32_t));
    size_t k_bytes = align128((size_t)M * sizeof(uint64_t));
    size_t v_bytes = align128((size_t)M * sizeof(uint32_t));
    size_t need = off_bytes + 2u * k_bytes + v_bytes;
    int slot = -1;
    uint8_t *buf = (uint8_t *)splat_scratch_borrow(need, &slot);
    if (buf == NULL) {
        return BM_ERR_MEMORY;
    }

    uint32_t *offsets = (uint32_t *)buf;
    uint64_t *k_a = (uint64_t *)(buf + off_bytes);
    uint64_t *k_b = (uint64_t *)(buf + off_bytes + k_bytes);
    uint32_t *v_tmp = (uint32_t *)(buf + off_bytes + 2u * k_bytes);

    sc.offsets = offsets;
    if (sc.parts <= 1u) {
        scan_write_worker(&sc, 0u);
    } else {
        bm_sme_pool_run(scan_write_worker, &sc, sc.parts);
    }

    // Choose initial emit buffers so the final pass lands directly in caller's
    // out->sorted_vals (and out->sorted_keys if non-NULL) with zero extra copy.
    uint64_t *cur_k = (n_passes & 1u) ? k_a : (out->sorted_keys != NULL ? out->sorted_keys : k_a);
    uint64_t *nxt_k = (cur_k == k_a) ? k_b : k_a;
    uint32_t *cur_v = (n_passes & 1u) ? v_tmp : out->sorted_vals;
    uint32_t *nxt_v = (cur_v == v_tmp) ? out->sorted_vals : v_tmp;

    // Wait: if n_passes is even and out->sorted_keys != NULL, cur_k starts as
    // out->sorted_keys (pass 0 writes nxt_k, ..., last pass writes out->sorted_keys).
    // If n_passes is odd, pass 0 writes nxt_k = out->sorted_keys on last pass!
    if ((n_passes & 1u) != 0u && out->sorted_keys != NULL) {
        cur_k = k_a;
        nxt_k = out->sorted_keys;
    }

    emit_ctx ec = {
        .depths = in->depths,
        .bboxes = in->tile_bboxes,
        .touched = in->tiles_touched,
        .offsets = offsets,
        .keys = cur_k,
        .vals = cur_v,
        .n = N,
        .gx = gx,
        .gy = gy,
        .total_M = M,
        .parts = resolve_threads(threads, N, 1024u),
    };
    if (ec.parts <= 1u) {
        emit_worker(&ec, 0u);
    } else {
        bm_sme_pool_run(emit_worker, &ec, ec.parts);
    }

    uint32_t sort_parts = resolve_threads(threads, M, 8192u);
    radix64_ctx rc;
    rc.n = M;
    rc.parts = sort_parts;

    for (uint32_t pass = 0u; pass < n_passes; pass++) {
        rc.src_k = cur_k;
        rc.src_v = cur_v;
        rc.dst_k = nxt_k;
        rc.dst_v = nxt_v;
        rc.shift = pass * 8u;
        rc.write_keys = 1; // keep keys for range extraction even if caller passed NULL

        if (sort_parts <= 1u) {
            radix64_hist_worker(&rc, 0u);
        } else {
            bm_sme_pool_run(radix64_hist_worker, &rc, sort_parts);
        }

        uint32_t sum = 0u;
        for (uint32_t d = 0u; d < 256u; d++) {
            for (uint32_t p = 0u; p < sort_parts; p++) {
                uint32_t cnt = rc.hist[p][d];
                rc.hist[p][d] = sum;
                sum += cnt;
            }
        }

        if (sort_parts <= 1u) {
            radix64_scatter_worker(&rc, 0u);
        } else {
            bm_sme_pool_run(radix64_scatter_worker, &rc, sort_parts);
        }

        uint64_t *tk = cur_k;
        cur_k = nxt_k;
        nxt_k = tk;
        uint32_t *tv = cur_v;
        cur_v = nxt_v;
        nxt_v = tv;
    }

    // Ensure sorted_keys / sorted_vals hold final output (already placed directly
    // by parity selection above, defensive guard if out->sorted_keys != cur_k).
    if (out->sorted_keys != NULL && cur_k != out->sorted_keys) {
        memcpy(out->sorted_keys, cur_k, (size_t)M * sizeof(uint64_t));
    }
    if (cur_v != out->sorted_vals) {
        memcpy(out->sorted_vals, cur_v, (size_t)M * sizeof(uint32_t));
    }

    range_ctx rg = {
        .keys = cur_k,
        .ranges = out->tile_ranges,
        .M = M,
        .num_tiles = num_tiles,
        .parts = resolve_threads(threads, M, 8192u),
    };
    if (rg.parts <= 1u) {
        range_worker(&rg, 0u);
    } else {
        bm_sme_pool_run(range_worker, &rg, rg.parts);
    }

    splat_scratch_return(buf, slot);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Stage 3: 10-Core Work-Stealing NEON Front-to-Back 16x16 Forward Rasterizer
// ---------------------------------------------------------------------------

typedef struct rfwd_worker_ctx {
    const bm_splat_raster_desc *desc;
    const bm_splat_raster_fwd_cpu_in *in;
    const bm_splat_raster_fwd_cpu_out *out;
    uint32_t gx;
    uint32_t ty_start;
    uint32_t ty_end;
    uint32_t total_tiles;
    _Atomic uint32_t next_tile;
} rfwd_worker_ctx;

static void raster_fwd_tile(const rfwd_worker_ctx *c, uint32_t tx, uint32_t ty)
{
    const bm_splat_raster_desc *desc = c->desc;
    const bm_splat_raster_fwd_cpu_in *in = c->in;
    const bm_splat_raster_fwd_cpu_out *out = c->out;
    const uint32_t W = desc->width;
    const uint32_t H = desc->height;
    const uint32_t px0 = tx * 16u;
    const uint32_t py0 = ty * 16u;
    const uint32_t tw = (W - px0) < 16u ? (W - px0) : 16u;
    const uint32_t th = (H - py0) < 16u ? (H - py0) : 16u;

    const uint32_t tile_id = ty * c->gx + tx;
    bm_splat_tile_range rng = in->tile_ranges[tile_id];
    uint32_t r_start = rng.start < desc->n_isects ? rng.start : desc->n_isects;
    uint32_t r_end = rng.end < desc->n_isects ? rng.end : desc->n_isects;
    if (r_end < r_start) r_end = r_start;

    const float bg_r = desc->bg_rgb[0];
    const float bg_g = desc->bg_rgb[1];
    const float bg_b = desc->bg_rgb[2];

    if (r_start == r_end) {
        for (uint32_t ly = 0u; ly < th; ly++) {
            size_t row = (size_t)(py0 + ly) * W + px0;
            float *rgb_p = out->out_rgb + row * 3u;
            for (uint32_t lx = 0u; lx < tw; lx++) {
                rgb_p[3u * lx + 0u] = bg_r;
                rgb_p[3u * lx + 1u] = bg_g;
                rgb_p[3u * lx + 2u] = bg_b;
            }
            if (out->final_T != NULL) {
                float *tp = out->final_T + row;
                for (uint32_t lx = 0u; lx < tw; lx++) tp[lx] = 1.0f;
            }
            if (out->n_contrib != NULL) {
                memset(out->n_contrib + row, 0, (size_t)tw * sizeof(uint32_t));
            }
        }
        return;
    }

    float Cr[256], Cg[256], Cb[256], Tv[256];
    uint32_t lc[256];
    uint16_t row_alive[16];
    uint32_t alive_total = tw * th;
    memset(Cr, 0, sizeof Cr);
    memset(Cg, 0, sizeof Cg);
    memset(Cb, 0, sizeof Cb);
    memset(lc, 0, sizeof lc);
    for (uint32_t ly = 0u; ly < 16u; ly++) {
        row_alive[ly] = (ly < th) ? (uint16_t)tw : 0u;
        for (uint32_t lx = 0u; lx < 16u; lx++) {
            Tv[ly * 16u + lx] = (ly < th && lx < tw) ? 1.0f : 0.0f;
        }
    }

    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_mhalf = vdupq_n_f32(-0.5f);
    const float32x4_t v_amax = vdupq_n_f32(BM_SPLAT_ALPHA_MAX);
    const float32x4_t v_amin = vdupq_n_f32(BM_SPLAT_ALPHA_MIN);
    const float32x4_t v_tmin = vdupq_n_f32(BM_SPLAT_T_MIN);
    const float32x4_t v_ramp = {0.5f, 1.5f, 2.5f, 3.5f};

    const uint32_t n_splats = r_end - r_start;
    const uint32_t N = desc->n_gaussians;
    for (uint32_t k = 0u; k < n_splats && alive_total > 0u; k++) {
        uint32_t gid = in->sorted_vals[r_start + k];
        if (gid >= N) {
            continue;
        }
        const float mx = in->mean2d[2u * gid + 0u];
        const float my = in->mean2d[2u * gid + 1u];
        const float ca = in->conic[3u * gid + 0u];
        const float cb = in->conic[3u * gid + 1u];
        const float cc = in->conic[3u * gid + 2u];
        const float op = in->opacities[gid];
        if (op < BM_SPLAT_ALPHA_MIN) {
            continue;
        }
        const float sr = in->rgb[3u * gid + 0u];
        const float sg = in->rgb[3u * gid + 1u];
        const float sb = in->rgb[3u * gid + 2u];
        const float32x4_t v_ca = vdupq_n_f32(ca);
        const float32x4_t v_op = vdupq_n_f32(op);
        const float32x4_t v_sr = vdupq_n_f32(sr);
        const float32x4_t v_sg = vdupq_n_f32(sg);
        const float32x4_t v_sb = vdupq_n_f32(sb);
        const uint32x4_t v_k1 = vdupq_n_u32(k + 1u);
        const int op_le_1 = (op <= 1.0f);
        const float min_pwr =
            op_le_1 ? (logf(BM_SPLAT_ALPHA_MIN / op) - 0.05f) : -1e30f;
        const float det_c = ca * cc - cb * cb;
        const float row_k =
            (op_le_1 && ca > 1e-6f && det_c > 0.0f) ? (-0.5f * det_c / ca)
                                                    : 0.0f;

        for (uint32_t ly = 0u; ly < th; ly++) {
            if (row_alive[ly] == 0u) {
                continue;
            }
            const float dy = (float)(py0 + ly) + 0.5f - my;
            if (row_k < 0.0f && row_k * dy * dy < min_pwr) {
                continue;
            }
            const float c_dy2 = cc * dy * dy;
            const float b_dy = cb * dy;
            const float32x4_t v_cdy2 = vdupq_n_f32(c_dy2);
            const float32x4_t v_bdy = vdupq_n_f32(b_dy);
            const uint32_t row_off = ly * 16u;

            for (uint32_t lx = 0u; lx < tw; lx += 4u) {
                const uint32_t idx = row_off + lx;
                float32x4_t tv = vld1q_f32(Tv + idx);
                uint32x4_t alive = vcgeq_f32(tv, v_tmin);
                if (vmaxvq_u32(alive) == 0u) {
                    continue;
                }
                float32x4_t dx =
                    vaddq_f32(vdupq_n_f32((float)(px0 + lx) - mx), v_ramp);
                float32x4_t pwr =
                    vfmsq_f32(vmulq_f32(v_mhalf, vfmaq_f32(v_cdy2, v_ca, vmulq_f32(dx, dx))),
                              v_bdy, dx);
                // Fast cull: skip exp if all 4 pixels are below alpha threshold.
                if (op_le_1 && vmaxvq_f32(pwr) < min_pwr) {
                    continue;
                }
                uint32x4_t p_ok = vcleq_f32(pwr, v_zero);
                if (vmaxvq_u32(vandq_u32(alive, p_ok)) == 0u) {
                    continue;
                }
                float32x4_t alpha =
                    vminq_f32(v_amax, vmulq_f32(v_op, neon_exp_neg_f32x4(pwr)));
                uint32x4_t act =
                    vandq_u32(vandq_u32(alive, p_ok), vcgeq_f32(alpha, v_amin));
                if (vmaxvq_u32(act) == 0u) {
                    continue;
                }

                float32x4_t a_m = vbslq_f32(act, alpha, v_zero);
                float32x4_t w = vmulq_f32(a_m, tv);
                vst1q_f32(Cr + idx, vfmaq_f32(vld1q_f32(Cr + idx), v_sr, w));
                vst1q_f32(Cg + idx, vfmaq_f32(vld1q_f32(Cg + idx), v_sg, w));
                vst1q_f32(Cb + idx, vfmaq_f32(vld1q_f32(Cb + idx), v_sb, w));

                float32x4_t next_t = vmulq_f32(tv, vsubq_f32(v_one, a_m));
                vst1q_f32(Tv + idx, next_t);
                vst1q_u32(lc + idx, vbslq_u32(act, v_k1, vld1q_u32(lc + idx)));

                uint32x4_t died =
                    vandq_u32(act, vcltq_f32(next_t, v_tmin));
                if (vmaxvq_u32(died) != 0u) {
                    uint32_t nd =
                        vaddvq_u32(vshrq_n_u32(died, 31));
                    row_alive[ly] = (uint16_t)(row_alive[ly] - nd);
                    alive_total -= nd;
                }
            }
        }
    }

    for (uint32_t ly = 0u; ly < th; ly++) {
        size_t row = (size_t)(py0 + ly) * W + px0;
        float *rgb_p = out->out_rgb + row * 3u;
        const uint32_t ro = ly * 16u;
        for (uint32_t lx = 0u; lx < tw; lx++) {
            float t = Tv[ro + lx];
            rgb_p[3u * lx + 0u] = fmaf(t, bg_r, Cr[ro + lx]);
            rgb_p[3u * lx + 1u] = fmaf(t, bg_g, Cg[ro + lx]);
            rgb_p[3u * lx + 2u] = fmaf(t, bg_b, Cb[ro + lx]);
        }
        if (out->final_T != NULL) {
            memcpy(out->final_T + row, Tv + ro, (size_t)tw * sizeof(float));
        }
        if (out->n_contrib != NULL) {
            memcpy(out->n_contrib + row, lc + ro,
                   (size_t)tw * sizeof(uint32_t));
        }
    }
}

static void raster_fwd_worker(void *vctx, uint32_t part)
{
    (void)part;
    rfwd_worker_ctx *c = (rfwd_worker_ctx *)vctx;
    const uint32_t total = c->total_tiles;
    const uint32_t gx = c->gx;
    for (;;) {
        uint32_t t0 =
            atomic_fetch_add_explicit(&c->next_tile, 4u, memory_order_relaxed);
        if (t0 >= total) {
            break;
        }
        uint32_t t1 = t0 + 4u;
        if (t1 > total) t1 = total;
        for (uint32_t t = t0; t < t1; t++) {
            uint32_t ty = c->ty_start + (t / gx);
            uint32_t tx = t % gx;
            raster_fwd_tile(c, tx, ty);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_splat_raster_fwd_range_f32(const bm_splat_raster_desc *desc,
                                  const bm_splat_raster_fwd_cpu_in *in,
                                  const bm_splat_raster_fwd_cpu_out *out,
                                  uint32_t ty_start, uint32_t ty_end,
                                  uint32_t threads)
{
    if (ty_start >= ty_end) {
        return BM_OK;
    }
    const uint32_t gx = bm_splat_grid_x(desc->width);
    const uint32_t total = (ty_end - ty_start) * gx;
    rfwd_worker_ctx ctx;
    ctx.desc = desc;
    ctx.in = in;
    ctx.out = out;
    ctx.gx = gx;
    ctx.ty_start = ty_start;
    ctx.ty_end = ty_end;
    ctx.total_tiles = total;
    atomic_init(&ctx.next_tile, 0u);

    uint32_t parts = resolve_threads(threads, total, 2u);
    if (parts <= 1u) {
        raster_fwd_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(raster_fwd_worker, &ctx, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_splat_raster_fwd_f32(const bm_splat_raster_desc *desc,
                                      const bm_splat_raster_fwd_cpu_in *in,
                                      const bm_splat_raster_fwd_cpu_out *out,
                                      uint32_t threads)
{
    if (threads > BM_SPLAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_splat_raster_desc_check(desc);
    if (st != BM_OK || in == NULL || out == NULL) {
        return st != BM_OK ? st : BM_ERR_ARG;
    }
    if (in->mean2d == NULL || in->conic == NULL || in->rgb == NULL ||
        in->opacities == NULL || in->tile_ranges == NULL ||
        (desc->n_isects > 0u && in->sorted_vals == NULL) ||
        out->out_rgb == NULL) {
        return BM_ERR_ARG;
    }

    const size_t N = desc->n_gaussians;
    const size_t pix = (size_t)desc->width * (size_t)desc->height;
    const size_t nt = bm_splat_num_tiles(desc->width, desc->height);
    const void *in_ptrs[6] = {in->mean2d,    in->conic,
                              in->rgb,       in->opacities,
                              in->sorted_vals, in->tile_ranges};
    const size_t in_lens[6] = {
        N * 8u, N * 12u, N * 12u, N * 4u,
        desc->n_isects > 0u ? (size_t)desc->n_isects * 4u : 0u,
        nt * sizeof(bm_splat_tile_range)};
    const void *out_ptrs[3] = {out->out_rgb, out->final_T, out->n_contrib};
    const size_t out_lens[3] = {pix * 12u, out->final_T != NULL ? pix * 4u : 0u,
                                out->n_contrib != NULL ? pix * 4u : 0u};
    for (int o = 0; o < 3; o++) {
        for (int a = 0; a < 6; a++) {
            if (ptrs_overlap(out_ptrs[o], out_lens[o], in_ptrs[a],
                             in_lens[a])) {
                return BM_ERR_ARG;
            }
        }
        for (int o2 = o + 1; o2 < 3; o2++) {
            if (ptrs_overlap(out_ptrs[o], out_lens[o], out_ptrs[o2],
                             out_lens[o2])) {
                return BM_ERR_ARG;
            }
        }
    }

    return bm_cpu_splat_raster_fwd_range_f32(
        desc, in, out, 0u, bm_splat_grid_y(desc->height), threads);
}

// ---------------------------------------------------------------------------
// Stage 4: 10-Core Differentiable Back-to-Front Tile Rasterizer Backward
// ---------------------------------------------------------------------------

typedef struct rbwd_worker_ctx {
    const bm_splat_raster_desc *desc;
    const bm_splat_raster_bwd_cpu_in *in;
    const bm_splat_raster_bwd_cpu_out *out;
    uint32_t gx;
    uint32_t ty_start;
    uint32_t ty_end;
    uint32_t total_tiles;
    uint32_t parts;
    int use_per_thread;
    float *pt_buf; // per-thread [parts][N * 9] when use_per_thread != 0
    _Atomic uint32_t *locks; // [SPLAT_BWD_LOCK_COUNT] when use_per_thread == 0
    _Atomic uint32_t next_tile;
} rbwd_worker_ctx;

static inline void bwd_accum_splat(rbwd_worker_ctx *c, uint32_t part,
                                   uint32_t gid, float gr, float gg, float gb,
                                   float gop, float gu, float gv, float ga,
                                   float gbc, float gc)
{
    if (c->use_per_thread) {
        size_t stride = (size_t)c->desc->n_gaussians * 9u;
        float *dst = c->pt_buf + (size_t)part * stride + (size_t)gid * 9u;
        dst[0] += gr;
        dst[1] += gg;
        dst[2] += gb;
        dst[3] += gop;
        dst[4] += gu;
        dst[5] += gv;
        dst[6] += ga;
        dst[7] += gbc;
        dst[8] += gc;
        return;
    }
    if (c->parts <= 1u) {
        c->out->d_rgb[3u * gid + 0u] += gr;
        c->out->d_rgb[3u * gid + 1u] += gg;
        c->out->d_rgb[3u * gid + 2u] += gb;
        c->out->d_opacity[gid] += gop;
        c->out->d_mean2d[2u * gid + 0u] += gu;
        c->out->d_mean2d[2u * gid + 1u] += gv;
        c->out->d_conic[3u * gid + 0u] += ga;
        c->out->d_conic[3u * gid + 1u] += gbc;
        c->out->d_conic[3u * gid + 2u] += gc;
        return;
    }
    _Atomic uint32_t *lk = &c->locks[gid & SPLAT_BWD_LOCK_MASK];
    while (atomic_exchange_explicit(lk, 1u, memory_order_acquire) != 0u) {
        __asm__ volatile("yield");
    }
    c->out->d_rgb[3u * gid + 0u] += gr;
    c->out->d_rgb[3u * gid + 1u] += gg;
    c->out->d_rgb[3u * gid + 2u] += gb;
    c->out->d_opacity[gid] += gop;
    c->out->d_mean2d[2u * gid + 0u] += gu;
    c->out->d_mean2d[2u * gid + 1u] += gv;
    c->out->d_conic[3u * gid + 0u] += ga;
    c->out->d_conic[3u * gid + 1u] += gbc;
    c->out->d_conic[3u * gid + 2u] += gc;
    atomic_store_explicit(lk, 0u, memory_order_release);
}

static void raster_bwd_tile(rbwd_worker_ctx *c, uint32_t part, uint32_t tx,
                            uint32_t ty)
{
    const bm_splat_raster_desc *desc = c->desc;
    const bm_splat_raster_bwd_cpu_in *in = c->in;
    const uint32_t W = desc->width;
    const uint32_t H = desc->height;
    const uint32_t px0 = tx * 16u;
    const uint32_t py0 = ty * 16u;
    const uint32_t tw = (W - px0) < 16u ? (W - px0) : 16u;
    const uint32_t th = (H - py0) < 16u ? (H - py0) : 16u;

    const uint32_t tile_id = ty * c->gx + tx;
    bm_splat_tile_range rng = in->tile_ranges[tile_id];
    uint32_t r_start = rng.start < desc->n_isects ? rng.start : desc->n_isects;
    uint32_t r_end = rng.end < desc->n_isects ? rng.end : desc->n_isects;
    if (r_end <= r_start) {
        return;
    }
    const uint32_t n_splats = r_end - r_start;

    float Tv[256], Sr[256], Sg[256], Sb[256], dR[256], dG[256], dB[256];
    uint32_t nc[256];
    uint32_t max_c = 0u;
    const float bg_r = desc->bg_rgb[0];
    const float bg_g = desc->bg_rgb[1];
    const float bg_b = desc->bg_rgb[2];

    for (uint32_t ly = 0u; ly < 16u; ly++) {
        for (uint32_t lx = 0u; lx < 16u; lx++) {
            uint32_t idx = ly * 16u + lx;
            if (ly < th && lx < tw) {
                size_t pidx = (size_t)(py0 + ly) * W + (px0 + lx);
                uint32_t c_val = in->n_contrib[pidx];
                if (c_val > n_splats) c_val = n_splats;
                nc[idx] = c_val;
                if (c_val > max_c) max_c = c_val;
                Tv[idx] = in->final_T[pidx];
                Sr[idx] = bg_r;
                Sg[idx] = bg_g;
                Sb[idx] = bg_b;
                dR[idx] = in->dL_dout[3u * pidx + 0u];
                dG[idx] = in->dL_dout[3u * pidx + 1u];
                dB[idx] = in->dL_dout[3u * pidx + 2u];
            } else {
                nc[idx] = 0u;
                Tv[idx] = 1.0f;
                Sr[idx] = 0.0f;
                Sg[idx] = 0.0f;
                Sb[idx] = 0.0f;
                dR[idx] = 0.0f;
                dG[idx] = 0.0f;
                dB[idx] = 0.0f;
            }
        }
    }
    if (max_c == 0u) {
        return;
    }

    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_mhalf = vdupq_n_f32(-0.5f);
    const float32x4_t v_amax = vdupq_n_f32(BM_SPLAT_ALPHA_MAX);
    const float32x4_t v_amin = vdupq_n_f32(BM_SPLAT_ALPHA_MIN);
    const float32x4_t v_ramp = {0.5f, 1.5f, 2.5f, 3.5f};
    const uint32_t N = desc->n_gaussians;

    for (uint32_t step = max_c; step > 0u; step--) {
        const uint32_t k = step - 1u;
        const uint32_t gid = in->sorted_vals[r_start + k];
        if (gid >= N) {
            continue;
        }
        const float mx = in->mean2d[2u * gid + 0u];
        const float my = in->mean2d[2u * gid + 1u];
        const float ca = in->conic[3u * gid + 0u];
        const float cb = in->conic[3u * gid + 1u];
        const float cc = in->conic[3u * gid + 2u];
        const float op = in->opacities[gid];
        if (op < BM_SPLAT_ALPHA_MIN) {
            continue;
        }
        const float sr = in->rgb[3u * gid + 0u];
        const float sg = in->rgb[3u * gid + 1u];
        const float sb = in->rgb[3u * gid + 2u];

        const float32x4_t v_ca = vdupq_n_f32(ca);
        const float32x4_t v_cb = vdupq_n_f32(cb);
        const float32x4_t v_op = vdupq_n_f32(op);
        const float32x4_t v_sr = vdupq_n_f32(sr);
        const float32x4_t v_sg = vdupq_n_f32(sg);
        const float32x4_t v_sb = vdupq_n_f32(sb);
        const uint32x4_t v_k = vdupq_n_u32(k);
        const int op_le_1 = (op <= 1.0f);

        float32x4_t acc_r = v_zero, acc_g = v_zero, acc_b = v_zero;
        float32x4_t acc_op = v_zero, acc_u = v_zero, acc_v = v_zero;
        float32x4_t acc_a = v_zero, acc_bc = v_zero, acc_c = v_zero;
        int any_hit = 0;

        for (uint32_t ly = 0u; ly < th; ly++) {
            const float dy = (float)(py0 + ly) + 0.5f - my;
            const float32x4_t v_dy = vdupq_n_f32(dy);
            const float32x4_t v_dy2 = vdupq_n_f32(dy * dy);
            const float32x4_t v_cdy2 = vdupq_n_f32(cc * dy * dy);
            const float32x4_t v_bdy = vdupq_n_f32(cb * dy);
            const float32x4_t v_cdy = vdupq_n_f32(cc * dy);
            const uint32_t ro = ly * 16u;

            for (uint32_t lx = 0u; lx < tw; lx += 4u) {
                const uint32_t idx = ro + lx;
                uint32x4_t elig = vcgtq_u32(vld1q_u32(nc + idx), v_k);
                if (vmaxvq_u32(elig) == 0u) {
                    continue;
                }
                float32x4_t dx =
                    vaddq_f32(vdupq_n_f32((float)(px0 + lx) - mx), v_ramp);
                float32x4_t dx2 = vmulq_f32(dx, dx);
                float32x4_t pwr = vfmsq_f32(
                    vmulq_f32(v_mhalf, vfmaq_f32(v_cdy2, v_ca, dx2)), v_bdy,
                    dx);
                if (op_le_1 && vmaxvq_f32(pwr) < -5.56f) {
                    continue;
                }
                uint32x4_t p_ok = vcleq_f32(pwr, v_zero);
                if (vmaxvq_u32(vandq_u32(elig, p_ok)) == 0u) {
                    continue;
                }
                float32x4_t G = neon_exp_neg_f32x4(pwr);
                float32x4_t raw_a = vmulq_f32(v_op, G);
                float32x4_t alpha = vminq_f32(v_amax, raw_a);
                uint32x4_t act =
                    vandq_u32(vandq_u32(elig, p_ok), vcgeq_f32(alpha, v_amin));
                if (vmaxvq_u32(act) == 0u) {
                    continue;
                }
                any_hit = 1;

                float32x4_t a_m = vbslq_f32(act, alpha, v_zero);
                float32x4_t t_after = vld1q_f32(Tv + idx);
                float32x4_t t_before =
                    vdivq_f32(t_after, vsubq_f32(v_one, a_m));
                vst1q_f32(Tv + idx, t_before);

                float32x4_t dr = vld1q_f32(dR + idx);
                float32x4_t dg = vld1q_f32(dG + idx);
                float32x4_t db = vld1q_f32(dB + idx);
                float32x4_t sr_s = vld1q_f32(Sr + idx);
                float32x4_t sg_s = vld1q_f32(Sg + idx);
                float32x4_t sb_s = vld1q_f32(Sb + idx);

                float32x4_t w = vmulq_f32(t_before, a_m);
                acc_r = vfmaq_f32(acc_r, w, dr);
                acc_g = vfmaq_f32(acc_g, w, dg);
                acc_b = vfmaq_f32(acc_b, w, db);

                float32x4_t dot_c = vfmaq_f32(
                    vfmaq_f32(vmulq_f32(dr, vsubq_f32(v_sr, sr_s)), dg,
                              vsubq_f32(v_sg, sg_s)),
                    db, vsubq_f32(v_sb, sb_s));
                uint32x4_t unclamped =
                    vandq_u32(act, vcltq_f32(raw_a, v_amax));
                float32x4_t dL_da =
                    vbslq_f32(unclamped, vmulq_f32(t_before, dot_c), v_zero);
                acc_op = vfmaq_f32(acc_op, dL_da, G);

                float32x4_t dL_dp = vmulq_f32(dL_da, a_m);
                acc_u = vfmaq_f32(acc_u, dL_dp, vfmaq_f32(v_bdy, v_ca, dx));
                acc_v = vfmaq_f32(acc_v, dL_dp, vfmaq_f32(v_cdy, v_cb, dx));
                float32x4_t mhalf_dp = vmulq_f32(v_mhalf, dL_dp);
                acc_a = vfmaq_f32(acc_a, mhalf_dp, dx2);
                acc_bc = vfmsq_f32(acc_bc, dL_dp, vmulq_f32(dx, v_dy));
                acc_c = vfmaq_f32(acc_c, mhalf_dp, v_dy2);

                // S_i = alpha * c_i + (1 - alpha) * S_{i+1}
                vst1q_f32(Sr + idx,
                          vfmaq_f32(sr_s, a_m, vsubq_f32(v_sr, sr_s)));
                vst1q_f32(Sg + idx,
                          vfmaq_f32(sg_s, a_m, vsubq_f32(v_sg, sg_s)));
                vst1q_f32(Sb + idx,
                          vfmaq_f32(sb_s, a_m, vsubq_f32(v_sb, sb_s)));
            }
        }

        if (any_hit) {
            bwd_accum_splat(c, part, gid, vaddvq_f32(acc_r), vaddvq_f32(acc_g),
                            vaddvq_f32(acc_b), vaddvq_f32(acc_op),
                            vaddvq_f32(acc_u), vaddvq_f32(acc_v),
                            vaddvq_f32(acc_a), vaddvq_f32(acc_bc),
                            vaddvq_f32(acc_c));
        }
    }
}

static void raster_bwd_worker(void *vctx, uint32_t part)
{
    rbwd_worker_ctx *c = (rbwd_worker_ctx *)vctx;
    const uint32_t total = c->total_tiles;
    const uint32_t gx = c->gx;
    for (;;) {
        uint32_t t0 =
            atomic_fetch_add_explicit(&c->next_tile, 2u, memory_order_relaxed);
        if (t0 >= total) {
            break;
        }
        uint32_t t1 = t0 + 2u;
        if (t1 > total) t1 = total;
        for (uint32_t t = t0; t < t1; t++) {
            uint32_t ty = c->ty_start + (t / gx);
            uint32_t tx = t % gx;
            raster_bwd_tile(c, part, tx, ty);
        }
    }
}

typedef struct bwd_reduce_ctx {
    const float *pt_buf;
    const bm_splat_raster_bwd_cpu_out *out;
    uint32_t N;
    uint32_t src_parts;
    uint32_t parts;
} bwd_reduce_ctx;

static void bwd_reduce_worker(void *vctx, uint32_t part)
{
    const bwd_reduce_ctx *c = (const bwd_reduce_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->N * part) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->N * (part + 1u)) / c->parts);
    size_t stride = (size_t)c->N * 9u;
    for (uint32_t i = i0; i < i1; i++) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f,
              a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
        for (uint32_t p = 0u; p < c->src_parts; p++) {
            const float *s = c->pt_buf + (size_t)p * stride + (size_t)i * 9u;
            a0 += s[0];
            a1 += s[1];
            a2 += s[2];
            a3 += s[3];
            a4 += s[4];
            a5 += s[5];
            a6 += s[6];
            a7 += s[7];
            a8 += s[8];
        }
        c->out->d_rgb[3u * i + 0u] = a0;
        c->out->d_rgb[3u * i + 1u] = a1;
        c->out->d_rgb[3u * i + 2u] = a2;
        c->out->d_opacity[i] = a3;
        c->out->d_mean2d[2u * i + 0u] = a4;
        c->out->d_mean2d[2u * i + 1u] = a5;
        c->out->d_conic[3u * i + 0u] = a6;
        c->out->d_conic[3u * i + 1u] = a7;
        c->out->d_conic[3u * i + 2u] = a8;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_splat_raster_bwd_range_f32(const bm_splat_raster_desc *desc,
                                  const bm_splat_raster_bwd_cpu_in *in,
                                  const bm_splat_raster_bwd_cpu_out *out,
                                  uint32_t ty_start, uint32_t ty_end,
                                  uint32_t threads)
{
    const size_t N = desc->n_gaussians;
    // Always zero gradient output buffers internally.
    memset(out->d_rgb, 0, N * 3u * sizeof(float));
    memset(out->d_opacity, 0, N * sizeof(float));
    memset(out->d_mean2d, 0, N * 2u * sizeof(float));
    memset(out->d_conic, 0, N * 3u * sizeof(float));

    if (ty_start >= ty_end || desc->n_isects == 0u) {
        return BM_OK;
    }

    const uint32_t gx = bm_splat_grid_x(desc->width);
    const uint32_t total = (ty_end - ty_start) * gx;
    const uint32_t parts = resolve_threads(threads, total, 2u);

    rbwd_worker_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.desc = desc;
    ctx.in = in;
    ctx.out = out;
    ctx.gx = gx;
    ctx.ty_start = ty_start;
    ctx.ty_end = ty_end;
    ctx.total_tiles = total;
    ctx.parts = parts;
    atomic_init(&ctx.next_tile, 0u);

    int slot = -1;
    void *scratch = NULL;
    if (parts > 1u) {
        if (N <= SPLAT_BWD_PER_THREAD_MAX_N) {
            size_t pt_bytes = (size_t)parts * N * 9u * sizeof(float);
            scratch = splat_scratch_borrow(pt_bytes, &slot);
            if (scratch == NULL) {
                return BM_ERR_MEMORY;
            }
            memset(scratch, 0, pt_bytes);
            ctx.use_per_thread = 1;
            ctx.pt_buf = (float *)scratch;
        } else {
            size_t lk_bytes = SPLAT_BWD_LOCK_COUNT * sizeof(_Atomic uint32_t);
            scratch = splat_scratch_borrow(lk_bytes, &slot);
            if (scratch == NULL) {
                return BM_ERR_MEMORY;
            }
            ctx.locks = (_Atomic uint32_t *)scratch;
            for (uint32_t l = 0u; l < SPLAT_BWD_LOCK_COUNT; l++) {
                atomic_init(&ctx.locks[l], 0u);
            }
        }
    }

    if (parts <= 1u) {
        raster_bwd_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(raster_bwd_worker, &ctx, parts);
    }

    if (ctx.use_per_thread) {
        bwd_reduce_ctx rc = {
            .pt_buf = ctx.pt_buf,
            .out = out,
            .N = desc->n_gaussians,
            .src_parts = parts,
            .parts = resolve_threads(threads, N, 1024u),
        };
        if (rc.parts <= 1u) {
            bwd_reduce_worker(&rc, 0u);
        } else {
            bm_sme_pool_run(bwd_reduce_worker, &rc, rc.parts);
        }
    }

    splat_scratch_return(scratch, slot);
    return BM_OK;
}

bm_status bm_cpu_splat_raster_bwd_f32(const bm_splat_raster_desc *desc,
                                      const bm_splat_raster_bwd_cpu_in *in,
                                      const bm_splat_raster_bwd_cpu_out *out,
                                      uint32_t threads)
{
    if (threads > BM_SPLAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_splat_raster_desc_check(desc);
    if (st != BM_OK || in == NULL || out == NULL) {
        return st != BM_OK ? st : BM_ERR_ARG;
    }
    if (in->mean2d == NULL || in->conic == NULL || in->rgb == NULL ||
        in->opacities == NULL || in->tile_ranges == NULL ||
        (desc->n_isects > 0u && in->sorted_vals == NULL) ||
        in->final_T == NULL || in->n_contrib == NULL || in->dL_dout == NULL ||
        out->d_rgb == NULL || out->d_opacity == NULL || out->d_mean2d == NULL ||
        out->d_conic == NULL) {
        return BM_ERR_ARG;
    }

    const size_t N = desc->n_gaussians;
    const size_t pix = (size_t)desc->width * (size_t)desc->height;
    const size_t nt = bm_splat_num_tiles(desc->width, desc->height);
    const void *in_ptrs[9] = {in->mean2d,      in->conic,     in->rgb,
                              in->opacities,   in->sorted_vals, in->tile_ranges,
                              in->final_T,     in->n_contrib, in->dL_dout};
    const size_t in_lens[9] = {
        N * 8u, N * 12u, N * 12u, N * 4u,
        desc->n_isects > 0u ? (size_t)desc->n_isects * 4u : 0u,
        nt * sizeof(bm_splat_tile_range), pix * 4u, pix * 4u, pix * 12u};
    const void *out_ptrs[4] = {out->d_rgb, out->d_opacity, out->d_mean2d,
                               out->d_conic};
    const size_t out_lens[4] = {N * 12u, N * 4u, N * 8u, N * 12u};
    for (int o = 0; o < 4; o++) {
        for (int a = 0; a < 9; a++) {
            if (ptrs_overlap(out_ptrs[o], out_lens[o], in_ptrs[a],
                             in_lens[a])) {
                return BM_ERR_ARG;
            }
        }
        for (int o2 = o + 1; o2 < 4; o2++) {
            if (ptrs_overlap(out_ptrs[o], out_lens[o], out_ptrs[o2],
                             out_lens[o2])) {
                return BM_ERR_ARG;
            }
        }
    }

    return bm_cpu_splat_raster_bwd_range_f32(
        desc, in, out, 0u, bm_splat_grid_y(desc->height), threads);
}

// ---------------------------------------------------------------------------
// End-to-End CPU Render Pipeline (project -> bin_sort -> raster_fwd)
// ---------------------------------------------------------------------------

bm_status bm_cpu_splat_render_f32(const bm_splat_render_desc *desc,
                                  const bm_splat_project_cpu_in *in,
                                  const bm_splat_raster_fwd_cpu_out *out,
                                  uint32_t *out_isect_count, uint32_t threads)
{
    if (threads > BM_SPLAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_splat_render_desc_check(desc);
    if (st != BM_OK || in == NULL || out == NULL) {
        return st != BM_OK ? st : BM_ERR_ARG;
    }
    if (in->means3d == NULL || in->quats == NULL || in->scales == NULL ||
        in->opacities == NULL || in->sh_coeffs == NULL ||
        out->out_rgb == NULL) {
        return BM_ERR_ARG;
    }

    const size_t N = desc->n_gaussians;
    const size_t K = bm_splat_sh_basis_count(desc->sh_degree);
    const size_t pix = (size_t)desc->cam.width * (size_t)desc->cam.height;
    const void *in_ptrs[5] = {in->means3d, in->quats, in->scales, in->opacities,
                              in->sh_coeffs};
    const size_t in_lens[5] = {N * 12u, N * 16u, N * 12u, N * 4u,
                               N * K * 12u};
    const void *out_ptrs[3] = {out->out_rgb, out->final_T, out->n_contrib};
    const size_t out_lens[3] = {pix * 12u, out->final_T != NULL ? pix * 4u : 0u,
                                out->n_contrib != NULL ? pix * 4u : 0u};
    for (int o = 0; o < 3; o++) {
        for (int a = 0; a < 5; a++) {
            if (ptrs_overlap(out_ptrs[o], out_lens[o], in_ptrs[a],
                             in_lens[a])) {
                return BM_ERR_ARG;
            }
        }
        for (int o2 = o + 1; o2 < 3; o2++) {
            if (ptrs_overlap(out_ptrs[o], out_lens[o], out_ptrs[o2],
                             out_lens[o2])) {
                return BM_ERR_ARG;
            }
        }
    }

    const uint32_t num_tiles =
        bm_splat_num_tiles(desc->cam.width, desc->cam.height);
    size_t off_m2d = 0u;
    size_t off_con = off_m2d + align128(N * 8u);
    size_t off_rgb = off_con + align128(N * 12u);
    size_t off_dep = off_rgb + align128(N * 12u);
    size_t off_rad = off_dep + align128(N * 4u);
    size_t off_bb = off_rad + align128(N * 4u);
    size_t off_tt = off_bb + align128(N * sizeof(bm_splat_tile_bbox));
    size_t off_tr = off_tt + align128(N * 4u);
    size_t proj_total =
        off_tr + align128((size_t)num_tiles * sizeof(bm_splat_tile_range));

    int p_slot = -1;
    uint8_t *pbuf = (uint8_t *)splat_scratch_borrow(proj_total, &p_slot);
    if (pbuf == NULL) {
        return BM_ERR_MEMORY;
    }

    bm_splat_project_desc pdesc = {
        .n_gaussians = desc->n_gaussians,
        .sh_degree = desc->sh_degree,
        .cam = desc->cam,
    };
    bm_splat_project_cpu_out pout = {
        .mean2d = (float *)(pbuf + off_m2d),
        .conic = (float *)(pbuf + off_con),
        .rgb = (float *)(pbuf + off_rgb),
        .depths = (float *)(pbuf + off_dep),
        .radii = (uint32_t *)(pbuf + off_rad),
        .tile_bboxes = (bm_splat_tile_bbox *)(pbuf + off_bb),
        .tiles_touched = (uint32_t *)(pbuf + off_tt),
    };
    bm_splat_tile_range *tile_ranges = (bm_splat_tile_range *)(pbuf + off_tr);

    st = bm_cpu_splat_project_range_f32(&pdesc, in, &pout, 0u,
                                        desc->n_gaussians, threads);
    if (st != BM_OK) {
        splat_scratch_return(pbuf, p_slot);
        return st;
    }

    uint64_t total64 = 0ull;
    for (uint32_t i = 0u; i < desc->n_gaussians; i++) {
        total64 += pout.tiles_touched[i];
    }
    if (total64 > (uint64_t)UINT32_MAX) {
        if (out_isect_count != NULL) *out_isect_count = UINT32_MAX;
        splat_scratch_return(pbuf, p_slot);
        return BM_ERR_RANGE;
    }
    uint32_t M = (uint32_t)total64;
    if (out_isect_count != NULL) {
        *out_isect_count = M;
    }
    if (desc->max_isects > 0u && M > desc->max_isects) {
        splat_scratch_return(pbuf, p_slot);
        return BM_ERR_RANGE;
    }

    uint32_t *sorted_vals = NULL;
    int v_slot = -1;
    if (M > 0u) {
        sorted_vals = (uint32_t *)splat_scratch_borrow(
            (size_t)M * sizeof(uint32_t), &v_slot);
        if (sorted_vals == NULL) {
            splat_scratch_return(pbuf, p_slot);
            return BM_ERR_MEMORY;
        }
    }

    bm_splat_bin_sort_desc bdesc = {
        .n_gaussians = desc->n_gaussians,
        .width = desc->cam.width,
        .height = desc->cam.height,
        .tile_size = desc->cam.tile_size,
        .max_isects = M,
    };
    bm_splat_bin_sort_cpu_in bin_in = {
        .depths = pout.depths,
        .tile_bboxes = pout.tile_bboxes,
        .tiles_touched = pout.tiles_touched,
    };
    bm_splat_bin_sort_cpu_out bin_out = {
        .sorted_keys = NULL,
        .sorted_vals = sorted_vals,
        .tile_ranges = tile_ranges,
    };
    uint32_t M_check = 0u;
    st = bm_cpu_splat_bin_sort(&bdesc, &bin_in, &bin_out, &M_check, threads);
    if (st != BM_OK) {
        splat_scratch_return(sorted_vals, v_slot);
        splat_scratch_return(pbuf, p_slot);
        return st;
    }

    bm_splat_raster_desc rdesc = {
        .n_gaussians = desc->n_gaussians,
        .n_isects = M_check,
        .width = desc->cam.width,
        .height = desc->cam.height,
        .tile_size = desc->cam.tile_size,
        .bg_rgb = {desc->bg_rgb[0], desc->bg_rgb[1], desc->bg_rgb[2]},
    };
    bm_splat_raster_fwd_cpu_in rin = {
        .mean2d = pout.mean2d,
        .conic = pout.conic,
        .rgb = pout.rgb,
        .opacities = in->opacities,
        .sorted_vals = sorted_vals,
        .tile_ranges = tile_ranges,
    };
    st = bm_cpu_splat_raster_fwd_range_f32(
        &rdesc, &rin, out, 0u, bm_splat_grid_y(desc->cam.height), threads);

    splat_scratch_return(sorted_vals, v_slot);
    splat_scratch_return(pbuf, p_slot);
    return st;
}
