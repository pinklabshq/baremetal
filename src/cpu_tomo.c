// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/tomo.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computed Tomography and Inverse Radon
// Reconstruction engine (zero SVE instructions, zero Apple compute frameworks):
//   - Baremetal power-of-2 zero-padded 4-row NEON Stockham radix-4/2 real FFT
//     ramp filtering (Ram-Lak, Shepp-Logan, Cosine, Hamming, Hann)
//   - 2D parallel-beam ray-driven bilinear Radon forward projection
//   - 2D exact algebraic pixel-driven adjoint backprojection R^T and FBP
//   - 2D SIRT / ordered-subset OS-SART iterative reconstruction
//   - 3D circular cone-beam Feldkamp-Davis-Kress (FDK) reconstruction
//   - 2D/3D isotropic Total-Variation (TV) Chambolle-Pock primal-dual denoising

#define TOMO_PI 3.14159265358979323846264338327950288
#define TOMO_MAX_BYTES ((size_t)4u << 30)
#define TOMO_SCRATCH_SLOTS 4u
#define TOMO_SCRATCH_TOTAL_CAP (32u * 1024u * 1024u)
#define TOMO_MAX_RAY_STEPS 131072.0

// ---------------------------------------------------------------------------
// Core Count, Overflow Helpers, & Bounded <= 32 MiB CPU Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_tomo_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_tomo_pcores = 1u;

static void detect_tomo_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_TOMO_MAX_THREADS) {
        cores = BM_TOMO_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_tomo_pcores = cores;
}

static uint32_t tomo_pcores(void)
{
    pthread_once(&g_tomo_pcores_once, detect_tomo_pcores);
    return g_tomo_pcores;
}

static uint32_t tomo_resolve_threads(uint32_t requested, uint64_t work_items)
{
    uint32_t n = requested == 0u ? tomo_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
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

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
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
    if (mul_sz_ovf(elems, elem_sz, &b) || b > TOMO_MAX_BYTES) {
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

static inline int clamp_floor_i32(float v, int lo, int hi)
{
    if (!isfinite(v)) {
        return lo;
    }
    float fl = floorf(v);
    if (fl <= (float)lo) {
        return lo;
    }
    if (fl >= (float)hi) {
        return hi;
    }
    return (int)fl;
}

static inline int clamp_ceil_i32(float v, int lo, int hi)
{
    if (!isfinite(v)) {
        return hi;
    }
    float cl = ceilf(v);
    if (cl <= (float)lo) {
        return lo;
    }
    if (cl >= (float)hi) {
        return hi;
    }
    return (int)cl;
}

typedef struct tomo_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} tomo_scratch_slot;

static pthread_mutex_t g_tomo_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static tomo_scratch_slot g_tomo_scratch[TOMO_SCRATCH_SLOTS];
static size_t g_tomo_scratch_total = 0u;

static void *tomo_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 128u;
    }
    bytes = align128(bytes);
    *slot_out = -1;
    if (bytes <= TOMO_SCRATCH_TOTAL_CAP) {
        pthread_mutex_lock(&g_tomo_scratch_lock);
        int best = -1;
        for (uint32_t i = 0u; i < TOMO_SCRATCH_SLOTS; i++) {
            if (!g_tomo_scratch[i].in_use && g_tomo_scratch[i].ptr != NULL &&
                g_tomo_scratch[i].cap >= bytes) {
                if (best < 0 ||
                    g_tomo_scratch[i].cap < g_tomo_scratch[best].cap) {
                    best = (int)i;
                }
            }
        }
        if (best >= 0) {
            g_tomo_scratch[best].in_use = 1;
            *slot_out = best;
            void *p = g_tomo_scratch[best].ptr;
            pthread_mutex_unlock(&g_tomo_scratch_lock);
            return p;
        }
        int target = -1;
        for (uint32_t i = 0u; i < TOMO_SCRATCH_SLOTS; i++) {
            if (!g_tomo_scratch[i].in_use) {
                target = (int)i;
                break;
            }
        }
        if (target >= 0) {
            size_t want = bytes < 262144u ? 262144u : bytes;
            if (want > TOMO_SCRATCH_TOTAL_CAP) {
                want = bytes;
            }
            if (g_tomo_scratch[target].ptr != NULL) {
                g_tomo_scratch_total -= g_tomo_scratch[target].cap;
                free(g_tomo_scratch[target].ptr);
                g_tomo_scratch[target].ptr = NULL;
                g_tomo_scratch[target].cap = 0u;
            }
            for (uint32_t i = 0u;
                 i < TOMO_SCRATCH_SLOTS &&
                 g_tomo_scratch_total + want > TOMO_SCRATCH_TOTAL_CAP;
                 i++) {
                if ((int)i != target && !g_tomo_scratch[i].in_use &&
                    g_tomo_scratch[i].ptr != NULL) {
                    g_tomo_scratch_total -= g_tomo_scratch[i].cap;
                    free(g_tomo_scratch[i].ptr);
                    g_tomo_scratch[i].ptr = NULL;
                    g_tomo_scratch[i].cap = 0u;
                }
            }
            if (g_tomo_scratch_total + want <= TOMO_SCRATCH_TOTAL_CAP) {
                void *p = NULL;
                if (posix_memalign(&p, 128u, want) == 0 && p != NULL) {
                    g_tomo_scratch[target].ptr = p;
                    g_tomo_scratch[target].cap = want;
                    g_tomo_scratch[target].in_use = 1;
                    g_tomo_scratch_total += want;
                    *slot_out = target;
                    pthread_mutex_unlock(&g_tomo_scratch_lock);
                    return p;
                }
            }
        }
        pthread_mutex_unlock(&g_tomo_scratch_lock);
    }
    void *p = NULL;
    if (posix_memalign(&p, 128u, bytes) != 0) {
        return NULL;
    }
    return p;
}

static void tomo_scratch_return(void *ptr, int slot)
{
    if (ptr == NULL) {
        return;
    }
    if (slot >= 0 && (uint32_t)slot < TOMO_SCRATCH_SLOTS) {
        pthread_mutex_lock(&g_tomo_scratch_lock);
        g_tomo_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_tomo_scratch_lock);
        return;
    }
    free(ptr);
}

__attribute__((destructor)) static void tomo_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_tomo_scratch_lock);
    for (uint32_t i = 0u; i < TOMO_SCRATCH_SLOTS; i++) {
        free(g_tomo_scratch[i].ptr);
        g_tomo_scratch[i].ptr = NULL;
        g_tomo_scratch[i].cap = 0u;
        g_tomo_scratch[i].in_use = 0;
    }
    g_tomo_scratch_total = 0u;
    pthread_mutex_unlock(&g_tomo_scratch_lock);
}

// ---------------------------------------------------------------------------
// Public Descriptor Validation & Sizing Helpers
// ---------------------------------------------------------------------------

static inline int valid_filter(bm_tomo_filter f)
{
    return f >= BM_TOMO_FILTER_NONE && f <= BM_TOMO_FILTER_HANN;
}

uint32_t bm_tomo_filter_fft_len(uint32_t n_det)
{
    if (n_det == 0u || n_det > BM_TOMO_MAX_DET) {
        return 0u;
    }
    uint32_t n = 64u;
    uint32_t need = n_det * 2u;
    while (n < need) {
        n <<= 1u;
    }
    return n;
}

bm_status bm_tomo_radon2d_desc_check(const bm_tomo_radon2d_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->height == 0u || desc->width == 0u ||
        desc->n_angles == 0u || desc->n_det == 0u ||
        desc->n_det > BM_TOMO_MAX_DET) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->pix_size) || desc->pix_size <= 0.0f ||
        !isfinite(desc->det_pitch) || desc->det_pitch <= 0.0f ||
        !isfinite(desc->det_offset) || !isfinite(desc->ds) ||
        desc->ds <= 0.0f) {
        return BM_ERR_ARG;
    }
    double ds_p = (double)desc->ds / (double)desc->pix_size;
    double diag = hypot((double)desc->width, (double)desc->height);
    float ds_p_f = (float)ds_p;
    float inv_ds_p_f = (ds_p_f > 0.0f) ? (1.0f / ds_p_f) : 0.0f;
    float pitch_p_f = desc->det_pitch / desc->pix_size;
    float inv_pitch_p_f = desc->pix_size / desc->det_pitch;
    if (!isfinite(ds_p) || ds_p <= 0.0 || !isfinite(ds_p_f) || ds_p_f <= 0.0f ||
        !isfinite(inv_ds_p_f) || inv_ds_p_f <= 0.0f || !isfinite(pitch_p_f) ||
        pitch_p_f <= 0.0f || !isfinite(inv_pitch_p_f) ||
        inv_pitch_p_f <= 0.0f || diag / ds_p > TOMO_MAX_RAY_STEPS) {
        return BM_ERR_RANGE;
    }
    size_t hw = 0u, img_el = 0u, ad = 0u, sino_el = 0u;
    if (mul_sz_ovf((size_t)desc->height, (size_t)desc->width, &hw) ||
        mul_sz_ovf((size_t)desc->batch, hw, &img_el) ||
        !check_bytes(img_el, sizeof(float), NULL)) {
        return BM_ERR_RANGE;
    }
    if (mul_sz_ovf((size_t)desc->n_angles, (size_t)desc->n_det, &ad) ||
        mul_sz_ovf((size_t)desc->batch, ad, &sino_el) ||
        !check_bytes(sino_el, sizeof(float), NULL)) {
        return BM_ERR_RANGE;
    }
    if (!check_bytes((size_t)desc->n_angles, sizeof(float), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_tomo_backproj2d_desc_check(const bm_tomo_backproj2d_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_tomo_radon2d_desc_check(&desc->geom);
    if (st != BM_OK) {
        return st;
    }
    if (!valid_filter(desc->filter) || !isfinite(desc->cutoff) ||
        desc->cutoff < 0.0f || desc->cutoff > 1.0f) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_tomo_fbp2d_desc_check(const bm_tomo_fbp2d_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_tomo_radon2d_desc_check(&desc->geom);
    if (st != BM_OK) {
        return st;
    }
    if (!valid_filter(desc->filter) || !isfinite(desc->cutoff) ||
        desc->cutoff < 0.0f || desc->cutoff > 1.0f ||
        !isfinite(desc->bp_scale) || desc->bp_scale < 0.0f) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_tomo_sirt2d_desc_check(const bm_tomo_sirt2d_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_tomo_radon2d_desc_check(&desc->geom);
    if (st != BM_OK) {
        return st;
    }
    if (desc->n_iters == 0u || desc->n_subsets == 0u ||
        desc->n_subsets > BM_TOMO_MAX_SUBSETS ||
        desc->n_subsets > desc->geom.n_angles) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->omega) || desc->omega <= 0.0f ||
        isnan(desc->box_lo) || isnan(desc->box_hi) ||
        desc->box_lo > desc->box_hi) {
        return BM_ERR_ARG;
    }
    size_t hw = (size_t)desc->geom.height * (size_t)desc->geom.width;
    size_t dcol_el = 0u;
    if (mul_sz_ovf((size_t)desc->n_subsets, hw, &dcol_el) ||
        !check_bytes(dcol_el, sizeof(float), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_tomo_fdk3d_desc_check(const bm_tomo_fdk3d_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->nx == 0u || desc->ny == 0u || desc->nz == 0u ||
        desc->n_angles == 0u || desc->det_u == 0u || desc->det_v == 0u ||
        desc->det_u > BM_TOMO_MAX_DET) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->sid) || desc->sid <= 0.0f || !isfinite(desc->sdd) ||
        desc->sdd <= 0.0f || !isfinite(desc->det_u_pitch) ||
        desc->det_u_pitch <= 0.0f || !isfinite(desc->det_v_pitch) ||
        desc->det_v_pitch <= 0.0f || !isfinite(desc->det_u_offset) ||
        !isfinite(desc->det_v_offset) || !isfinite(desc->vox_x) ||
        desc->vox_x <= 0.0f || !isfinite(desc->vox_y) || desc->vox_y <= 0.0f ||
        !isfinite(desc->vox_z) || desc->vox_z <= 0.0f) {
        return BM_ERR_ARG;
    }
    if (!valid_filter(desc->filter) || !isfinite(desc->cutoff) ||
        desc->cutoff < 0.0f || desc->cutoff > 1.0f ||
        !isfinite(desc->bp_scale) || desc->bp_scale < 0.0f) {
        return BM_ERR_ARG;
    }
    float inv_sid_f = 1.0f / desc->sid;
    float mag_u_f = (desc->sdd / desc->sid) / desc->det_u_pitch;
    float mag_v_f = (desc->sdd / desc->sid) / desc->det_v_pitch;
    double eff_pitch =
        (double)desc->det_u_pitch * ((double)desc->sid / (double)desc->sdd);
    if (!isfinite(inv_sid_f) || inv_sid_f <= 0.0f || !isfinite(mag_u_f) ||
        mag_u_f <= 0.0f || !isfinite(mag_v_f) || mag_v_f <= 0.0f ||
        !isfinite(eff_pitch) || eff_pitch <= 0.0) {
        return BM_ERR_RANGE;
    }
    size_t xy = 0u, vox = 0u, uv = 0u, proj_el = 0u;
    if (mul_sz_ovf((size_t)desc->nx, (size_t)desc->ny, &xy) ||
        mul_sz_ovf(xy, (size_t)desc->nz, &vox) ||
        !check_bytes(vox, sizeof(float), NULL)) {
        return BM_ERR_RANGE;
    }
    if (mul_sz_ovf((size_t)desc->det_u, (size_t)desc->det_v, &uv) ||
        mul_sz_ovf(uv, (size_t)desc->n_angles, &proj_el) ||
        !check_bytes(proj_el, sizeof(float), NULL)) {
        return BM_ERR_RANGE;
    }
    if (!check_bytes((size_t)desc->n_angles, sizeof(float), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_tomo_tv_desc_check(const bm_tomo_tv_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->nz == 0u || desc->ny == 0u ||
        desc->nx == 0u || desc->n_iters == 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->lambda) || desc->lambda < 0.0f ||
        !isfinite(desc->tau) || desc->tau < 0.0f || !isfinite(desc->sigma) ||
        desc->sigma < 0.0f || !isfinite(desc->theta) || desc->theta < 0.0f ||
        desc->theta > 1.0f) {
        return BM_ERR_ARG;
    }
    if ((desc->tau > 0.0f) != (desc->sigma > 0.0f)) {
        return BM_ERR_ARG;
    }
    size_t xy = 0u, vol = 0u, tot = 0u;
    if (mul_sz_ovf((size_t)desc->nx, (size_t)desc->ny, &xy) ||
        mul_sz_ovf(xy, (size_t)desc->nz, &vol) ||
        mul_sz_ovf(vol, (size_t)desc->batch, &tot) ||
        !check_bytes(tot, sizeof(float), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Baremetal Power-of-2 Zero-Padded 4-Row NEON Real FFT Ramp Filter
// (Zero vDSP / Zero Accelerate / Zero SVE)
// ---------------------------------------------------------------------------

typedef struct tomo_fft_plan {
    uint32_t n_det;
    uint32_t n_fft; // power of 2 >= 64, >= 2 * n_det
    uint32_t m;     // n_fft / 2
    uint32_t n_stages;
    uint32_t rad[16];
    uint32_t stage_s[16];
    uint32_t tw_off[16];
    float *tw_re; // stage twiddles (forward: exp(-i 2pi a j / (r*s)))
    float *tw_im;
    float *rp_re; // real-pack twiddles cos(-2pi k / n_fft), k = 0 .. m/2
    float *rp_im; // sin(-2pi k / n_fft)
    float *filt;  // real symmetric frequency response H[0 .. m]
} tomo_fft_plan;

static void tomo_fft_plan_free(tomo_fft_plan *p)
{
    free(p->tw_re);
    free(p->tw_im);
    free(p->rp_re);
    free(p->rp_im);
    free(p->filt);
    memset(p, 0, sizeof *p);
}

static double tomo_ramp_weight_f64(bm_tomo_filter filter, uint32_t k,
                                   uint32_t n_fft, double eff_pitch,
                                   double cutoff)
{
    if (filter == BM_TOMO_FILTER_NONE) {
        return 1.0;
    }
    if (k == 0u) {
        return 0.0;
    }
    double u = (2.0 * (double)k) / (double)n_fft;
    if (u > cutoff) {
        return 0.0;
    }
    double ramp = (double)k / ((double)n_fft * eff_pitch);
    double v = u / cutoff;
    double w = 1.0;
    switch (filter) {
    case BM_TOMO_FILTER_RAM_LAK:
        w = 1.0;
        break;
    case BM_TOMO_FILTER_SHEPP_LOGAN: {
        double x = 0.5 * TOMO_PI * v;
        w = x > 1e-12 ? sin(x) / x : 1.0;
        break;
    }
    case BM_TOMO_FILTER_COSINE:
        w = cos(0.5 * TOMO_PI * v);
        break;
    case BM_TOMO_FILTER_HAMMING:
        w = 0.54 + 0.46 * cos(TOMO_PI * v);
        break;
    case BM_TOMO_FILTER_HANN:
        w = 0.5 * (1.0 + cos(TOMO_PI * v));
        break;
    case BM_TOMO_FILTER_NONE:
    default:
        w = 1.0;
        break;
    }
    return ramp * w;
}

static bm_status tomo_fft_plan_init(tomo_fft_plan *p, uint32_t n_det,
                                    bm_tomo_filter filter, double eff_pitch,
                                    float cutoff_in)
{
    memset(p, 0, sizeof *p);
    p->n_det = n_det;
    p->n_fft = bm_tomo_filter_fft_len(n_det);
    if (p->n_fft == 0u) {
        return BM_ERR_ARG;
    }
    p->m = p->n_fft >> 1u;

    uint32_t rem = p->m;
    uint32_t s = 1u;
    size_t tw_total = 0u;
    while (rem > 1u) {
        uint32_t r = (rem >= 4u) ? 4u : 2u;
        p->rad[p->n_stages] = r;
        p->stage_s[p->n_stages] = s;
        p->tw_off[p->n_stages] = (uint32_t)tw_total;
        tw_total += (size_t)(r - 1u) * (size_t)s;
        s *= r;
        rem /= r;
        p->n_stages++;
    }

    p->tw_re = (float *)malloc((tw_total > 0u ? tw_total : 1u) * sizeof(float));
    p->tw_im = (float *)malloc((tw_total > 0u ? tw_total : 1u) * sizeof(float));
    p->rp_re = (float *)malloc(((size_t)(p->m >> 1u) + 1u) * sizeof(float));
    p->rp_im = (float *)malloc(((size_t)(p->m >> 1u) + 1u) * sizeof(float));
    p->filt = (float *)malloc(((size_t)p->m + 1u) * sizeof(float));
    if (p->tw_re == NULL || p->tw_im == NULL || p->rp_re == NULL ||
        p->rp_im == NULL || p->filt == NULL) {
        tomo_fft_plan_free(p);
        return BM_ERR_MEMORY;
    }

    for (uint32_t st = 0u; st < p->n_stages; st++) {
        uint32_t r = p->rad[st];
        uint32_t ss = p->stage_s[st];
        uint32_t rs = r * ss;
        uint32_t base = p->tw_off[st];
        for (uint32_t j = 0u; j < ss; j++) {
            for (uint32_t a = 1u; a < r; a++) {
                double ang =
                    -2.0 * TOMO_PI * (double)(a * j) / (double)rs;
                size_t idx = (size_t)base + (size_t)(a - 1u) * (size_t)ss + j;
                p->tw_re[idx] = (float)cos(ang);
                p->tw_im[idx] = (float)sin(ang);
            }
        }
    }

    for (uint32_t k = 0u; k <= (p->m >> 1u); k++) {
        double ang = -2.0 * TOMO_PI * (double)k / (double)p->n_fft;
        p->rp_re[k] = (float)cos(ang);
        p->rp_im[k] = (float)sin(ang);
    }

    double cutoff = cutoff_in == 0.0f ? 1.0 : (double)cutoff_in;
    for (uint32_t k = 0u; k <= p->m; k++) {
        p->filt[k] =
            (float)tomo_ramp_weight_f64(filter, k, p->n_fft, eff_pitch, cutoff);
    }
    return BM_OK;
}

// 4-row parallel NEON Stockham DIT complex FFT on float32x4_t split arrays.
// dir == -1 (forward) uses tw_im directly; dir == +1 (inverse) conjugates tw_im.
static void tomo_fft_c2c_4row_neon(const tomo_fft_plan *plan,
                                   float32x4_t *re_a, float32x4_t *im_a,
                                   float32x4_t *re_b, float32x4_t *im_b,
                                   int inverse, float32x4_t **out_re,
                                   float32x4_t **out_im)
{
    const uint32_t M = plan->m;
    float32x4_t *src_r = re_a;
    float32x4_t *src_i = im_a;
    float32x4_t *dst_r = re_b;
    float32x4_t *dst_i = im_b;

    for (uint32_t st = 0u; st < plan->n_stages; st++) {
        const uint32_t r = plan->rad[st];
        const uint32_t s = plan->stage_s[st];
        const uint32_t m = M / (r * s);
        const float *twr = plan->tw_re + plan->tw_off[st];
        const float *twi = plan->tw_im + plan->tw_off[st];

        if (r == 4u) {
            const float *twr1 = twr;
            const float *twi1 = twi;
            const float *twr2 = twr + s;
            const float *twi2 = twi + s;
            const float *twr3 = twr + 2u * s;
            const float *twi3 = twi + 2u * s;

            for (uint32_t p = 0u; p < m; p++) {
                const uint32_t i0_base = p * s;
                const uint32_t i1_base = (p + m) * s;
                const uint32_t i2_base = (p + 2u * m) * s;
                const uint32_t i3_base = (p + 3u * m) * s;
                const uint32_t o0_base = (4u * p) * s;
                const uint32_t o1_base = (4u * p + 1u) * s;
                const uint32_t o2_base = (4u * p + 2u) * s;
                const uint32_t o3_base = (4u * p + 3u) * s;

                for (uint32_t j = 0u; j < s; j++) {
                    float32x4_t x0r = src_r[i0_base + j];
                    float32x4_t x0i = src_i[i0_base + j];
                    float32x4_t x1r = src_r[i1_base + j];
                    float32x4_t x1i = src_i[i1_base + j];
                    float32x4_t x2r = src_r[i2_base + j];
                    float32x4_t x2i = src_i[i2_base + j];
                    float32x4_t x3r = src_r[i3_base + j];
                    float32x4_t x3i = src_i[i3_base + j];

                    if (j > 0u) {
                        float32x4_t c1 = vdupq_n_f32(twr1[j]);
                        float32x4_t s1 =
                            vdupq_n_f32(inverse ? -twi1[j] : twi1[j]);
                        float32x4_t c2 = vdupq_n_f32(twr2[j]);
                        float32x4_t s2 =
                            vdupq_n_f32(inverse ? -twi2[j] : twi2[j]);
                        float32x4_t c3 = vdupq_n_f32(twr3[j]);
                        float32x4_t s3 =
                            vdupq_n_f32(inverse ? -twi3[j] : twi3[j]);

                        float32x4_t t1r =
                            vfmsq_f32(vmulq_f32(x1r, c1), x1i, s1);
                        float32x4_t t1i =
                            vfmaq_f32(vmulq_f32(x1r, s1), x1i, c1);
                        float32x4_t t2r =
                            vfmsq_f32(vmulq_f32(x2r, c2), x2i, s2);
                        float32x4_t t2i =
                            vfmaq_f32(vmulq_f32(x2r, s2), x2i, c2);
                        float32x4_t t3r =
                            vfmsq_f32(vmulq_f32(x3r, c3), x3i, s3);
                        float32x4_t t3i =
                            vfmaq_f32(vmulq_f32(x3r, s3), x3i, c3);
                        x1r = t1r;
                        x1i = t1i;
                        x2r = t2r;
                        x2i = t2i;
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

                    dst_r[o0_base + j] = vaddq_f32(a0r, a2r);
                    dst_i[o0_base + j] = vaddq_f32(a0i, a2i);
                    dst_r[o2_base + j] = vsubq_f32(a0r, a2r);
                    dst_i[o2_base + j] = vsubq_f32(a0i, a2i);
                    if (!inverse) {
                        dst_r[o1_base + j] = vaddq_f32(a1r, a3i);
                        dst_i[o1_base + j] = vsubq_f32(a1i, a3r);
                        dst_r[o3_base + j] = vsubq_f32(a1r, a3i);
                        dst_i[o3_base + j] = vaddq_f32(a1i, a3r);
                    } else {
                        dst_r[o1_base + j] = vsubq_f32(a1r, a3i);
                        dst_i[o1_base + j] = vaddq_f32(a1i, a3r);
                        dst_r[o3_base + j] = vaddq_f32(a1r, a3i);
                        dst_i[o3_base + j] = vsubq_f32(a1i, a3r);
                    }
                }
            }
        } else {
            for (uint32_t p = 0u; p < m; p++) {
                const uint32_t i0_base = p * s;
                const uint32_t i1_base = (p + m) * s;
                const uint32_t o0_base = (2u * p) * s;
                const uint32_t o1_base = (2u * p + 1u) * s;

                for (uint32_t j = 0u; j < s; j++) {
                    float32x4_t x0r = src_r[i0_base + j];
                    float32x4_t x0i = src_i[i0_base + j];
                    float32x4_t x1r = src_r[i1_base + j];
                    float32x4_t x1i = src_i[i1_base + j];

                    if (j > 0u) {
                        float32x4_t c1 = vdupq_n_f32(twr[j]);
                        float32x4_t s1 =
                            vdupq_n_f32(inverse ? -twi[j] : twi[j]);
                        float32x4_t t1r =
                            vfmsq_f32(vmulq_f32(x1r, c1), x1i, s1);
                        float32x4_t t1i =
                            vfmaq_f32(vmulq_f32(x1r, s1), x1i, c1);
                        x1r = t1r;
                        x1i = t1i;
                    }
                    dst_r[o0_base + j] = vaddq_f32(x0r, x1r);
                    dst_i[o0_base + j] = vaddq_f32(x0i, x1i);
                    dst_r[o1_base + j] = vsubq_f32(x0r, x1r);
                    dst_i[o1_base + j] = vsubq_f32(x0i, x1i);
                }
            }
        }
        float32x4_t *tr = src_r;
        src_r = dst_r;
        dst_r = tr;
        float32x4_t *ti = src_i;
        src_i = dst_i;
        dst_i = ti;
    }

    *out_re = src_r;
    *out_im = src_i;
}

// Filters up to 4 real rows of length n_det (with optional per-row weighting
// factors for 3D FDK cosine cone-weighting).
static void tomo_filter_4rows_neon(const tomo_fft_plan *plan,
                                   const float *in_rows[4],
                                   float *out_rows[4], uint32_t count,
                                   const float *cos_w_rows[4],
                                   float32x4_t *buf_ra, float32x4_t *buf_ia,
                                   float32x4_t *buf_rb, float32x4_t *buf_ib)
{
    const uint32_t n_det = plan->n_det;
    const uint32_t M = plan->m;
    const uint32_t pairs = (n_det + 1u) >> 1u;

    for (uint32_t idx = 0u; idx < pairs; idx++) {
        uint32_t e = idx << 1u;
        uint32_t o = e + 1u;
        float ev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float od[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t r = 0u; r < count; r++) {
            float we = cos_w_rows != NULL ? cos_w_rows[r][e] : 1.0f;
            ev[r] = in_rows[r][e] * we;
            if (o < n_det) {
                float wo = cos_w_rows != NULL ? cos_w_rows[r][o] : 1.0f;
                od[r] = in_rows[r][o] * wo;
            }
        }
        buf_ra[idx] = vld1q_f32(ev);
        buf_ia[idx] = vld1q_f32(od);
    }
    const float32x4_t z4 = vdupq_n_f32(0.0f);
    for (uint32_t idx = pairs; idx < M; idx++) {
        buf_ra[idx] = z4;
        buf_ia[idx] = z4;
    }

    float32x4_t *zr = NULL;
    float32x4_t *zi = NULL;
    tomo_fft_c2c_4row_neon(plan, buf_ra, buf_ia, buf_rb, buf_ib, 0, &zr, &zi);

    // Unpack real spectrum -> multiply by real symmetric H[k] -> repack.
    const float32x4_t half4 = vdupq_n_f32(0.5f);
    {
        float32x4_t x0 = vaddq_f32(zr[0], zi[0]);
        float32x4_t xm = vsubq_f32(zr[0], zi[0]);
        float32x4_t y0 = vmulq_f32(x0, vdupq_n_f32(plan->filt[0]));
        float32x4_t ym = vmulq_f32(xm, vdupq_n_f32(plan->filt[M]));
        zr[0] = vmulq_f32(vaddq_f32(y0, ym), half4);
        zi[0] = vmulq_f32(vsubq_f32(y0, ym), half4);
    }
    const uint32_t half_m = M >> 1u;
    {
        float32x4_t hm = vdupq_n_f32(plan->filt[half_m]);
        zr[half_m] = vmulq_f32(zr[half_m], hm);
        zi[half_m] = vmulq_f32(zi[half_m], hm);
    }
    for (uint32_t k = 1u; k < half_m; k++) {
        uint32_t mk = M - k;
        float32x4_t ar = zr[k];
        float32x4_t ai = zi[k];
        float32x4_t br = zr[mk];
        float32x4_t bi = vnegq_f32(zi[mk]); // conj(Z[M - k])

        float32x4_t er = vmulq_f32(vaddq_f32(ar, br), half4);
        float32x4_t ei = vmulq_f32(vaddq_f32(ai, bi), half4);
        // O = -0.5i * (a - b) = (0.5*(ai - bi), -0.5*(ar - br))
        float32x4_t or_ = vmulq_f32(vsubq_f32(ai, bi), half4);
        float32x4_t oi = vmulq_f32(vsubq_f32(br, ar), half4);

        float32x4_t wr = vdupq_n_f32(plan->rp_re[k]);
        float32x4_t wi = vdupq_n_f32(plan->rp_im[k]);
        // W_N^k * O
        float32x4_t wor = vfmsq_f32(vmulq_f32(wr, or_), wi, oi);
        float32x4_t woi = vfmaq_f32(vmulq_f32(wr, oi), wi, or_);

        float32x4_t xkr = vaddq_f32(er, wor);
        float32x4_t xki = vaddq_f32(ei, woi);
        float32x4_t xmkr = vsubq_f32(er, wor);
        float32x4_t xmki = vsubq_f32(ei, woi);

        float32x4_t hk = vdupq_n_f32(plan->filt[k]);
        float32x4_t hmk = vdupq_n_f32(plan->filt[mk]);
        float32x4_t ykr = vmulq_f32(xkr, hk);
        float32x4_t yki = vmulq_f32(xki, hk);
        float32x4_t ymkr = vmulq_f32(xmkr, hmk);
        float32x4_t ymki = vmulq_f32(xmki, hmk);

        float32x4_t eyr = vmulq_f32(vaddq_f32(ykr, ymkr), half4);
        float32x4_t eyi = vmulq_f32(vaddq_f32(yki, ymki), half4);
        float32x4_t dr = vmulq_f32(vsubq_f32(ykr, ymkr), half4);
        float32x4_t di = vmulq_f32(vsubq_f32(yki, ymki), half4);
        // Oy = conj(W_N^k) * d = (wr*dr + wi*di, wr*di - wi*dr)
        float32x4_t oyr = vfmaq_f32(vmulq_f32(wr, dr), wi, di);
        float32x4_t oyi = vfmsq_f32(vmulq_f32(wr, di), wi, dr);

        // Z_filt[k] = Ey + i*Oy = (eyr - oyi, eyi + oyr)
        zr[k] = vsubq_f32(eyr, oyi);
        zi[k] = vaddq_f32(eyi, oyr);
        // Z_filt[M-k] = conj(Ey - i*Oy) = (eyr + oyi, -(eyi - oyr))
        zr[mk] = vaddq_f32(eyr, oyi);
        zi[mk] = vsubq_f32(oyr, eyi);
    }

    float32x4_t *yr = NULL;
    float32x4_t *yi = NULL;
    float32x4_t *alt_r = (zr == buf_ra) ? buf_rb : buf_ra;
    float32x4_t *alt_i = (zi == buf_ia) ? buf_ib : buf_ia;
    tomo_fft_c2c_4row_neon(plan, zr, zi, alt_r, alt_i, 1, &yr, &yi);

    const float32x4_t inv_m = vdupq_n_f32(1.0f / (float)M);
    for (uint32_t idx = 0u; idx < pairs; idx++) {
        uint32_t e = idx << 1u;
        uint32_t o = e + 1u;
        float ev[4], od[4];
        vst1q_f32(ev, vmulq_f32(yr[idx], inv_m));
        vst1q_f32(od, vmulq_f32(yi[idx], inv_m));
        for (uint32_t r = 0u; r < count; r++) {
            out_rows[r][e] = ev[r];
            if (o < n_det) {
                out_rows[r][o] = od[r];
            }
        }
    }
}

typedef struct tomo_filter_rows_ctx {
    const tomo_fft_plan *plan;
    const float *in;
    float *out;
    uint32_t n_rows;
    uint32_t row_stride;
    uint32_t n_parts;
    int fdk_cos;
    uint32_t det_v;
    float sdd;
    float du_pitch;
    float dv_pitch;
    float cu;
    float cv;
    int err;
} tomo_filter_rows_ctx;

static void tomo_filter_rows_worker(void *vctx, uint32_t tid)
{
    tomo_filter_rows_ctx *ctx = (tomo_filter_rows_ctx *)vctx;
    const uint32_t n_rows = ctx->n_rows;
    const uint32_t r0 =
        (uint32_t)(((uint64_t)tid * (uint64_t)n_rows) / ctx->n_parts);
    const uint32_t r1 =
        (uint32_t)(((uint64_t)(tid + 1u) * (uint64_t)n_rows) / ctx->n_parts);
    if (r0 >= r1) {
        return;
    }

    const uint32_t M = ctx->plan->m;
    const uint32_t n_det = ctx->plan->n_det;
    size_t work_bytes = (size_t)M * 4u * sizeof(float32x4_t);
    size_t cos_bytes = ctx->fdk_cos ? (size_t)n_det * 4u * sizeof(float) : 0u;
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, work_bytes + cos_bytes + 64u) != 0 ||
        mem == NULL) {
        __atomic_store_n(&ctx->err, (int)BM_ERR_MEMORY, __ATOMIC_RELAXED);
        return;
    }
    float32x4_t *ra = (float32x4_t *)mem;
    float32x4_t *ia = ra + M;
    float32x4_t *rb = ia + M;
    float32x4_t *ib = rb + M;
    float *cw_base = ctx->fdk_cos ? (float *)(ib + M) : NULL;

    for (uint32_t r = r0; r < r1; r += 4u) {
        uint32_t cnt = (r + 4u <= r1) ? 4u : (r1 - r);
        const float *in_p[4];
        float *out_p[4];
        const float *cw_p[4];
        for (uint32_t k = 0u; k < cnt; k++) {
            size_t off = (size_t)(r + k) * (size_t)ctx->row_stride;
            in_p[k] = ctx->in + off;
            out_p[k] = ctx->out + off;
            if (ctx->fdk_cos) {
                float *cw = cw_base + (size_t)k * (size_t)n_det;
                uint32_t iv = (r + k) % ctx->det_v;
                float vp = ((float)iv - ctx->cv) * ctx->dv_pitch;
                float base2 = fmaf(ctx->sdd, ctx->sdd, vp * vp);
                for (uint32_t iu = 0u; iu < n_det; iu++) {
                    float up = ((float)iu - ctx->cu) * ctx->du_pitch;
                    cw[iu] = ctx->sdd / sqrtf(fmaf(up, up, base2));
                }
                cw_p[k] = cw;
            }
        }
        tomo_filter_4rows_neon(ctx->plan, in_p, out_p, cnt,
                               ctx->fdk_cos ? cw_p : NULL, ra, ia, rb, ib);
    }
    free(mem);
}

static bm_status tomo_cpu_filter_sinograms(
    const float *in, float *out, uint32_t n_rows, uint32_t n_det,
    bm_tomo_filter filter, double eff_pitch, float cutoff, int fdk_cos,
    uint32_t det_v, float sdd, float du_pitch, float dv_pitch, float cu,
    float cv, uint32_t threads)
{
    if (filter == BM_TOMO_FILTER_NONE) {
        if (!fdk_cos) {
            if (in != out) {
                memcpy(out, in,
                       (size_t)n_rows * (size_t)n_det * sizeof(float));
            }
            return BM_OK;
        }
        for (uint32_t r = 0u; r < n_rows; r++) {
            const float *sr = in + (size_t)r * (size_t)n_det;
            float *dr = out + (size_t)r * (size_t)n_det;
            uint32_t iv = r % det_v;
            float vp = ((float)iv - cv) * dv_pitch;
            float base2 = fmaf(sdd, sdd, vp * vp);
            for (uint32_t iu = 0u; iu < n_det; iu++) {
                float up = ((float)iu - cu) * du_pitch;
                dr[iu] = sr[iu] * (sdd / sqrtf(fmaf(up, up, base2)));
            }
        }
        return BM_OK;
    }
    tomo_fft_plan plan;
    bm_status st = tomo_fft_plan_init(&plan, n_det, filter, eff_pitch, cutoff);
    if (st != BM_OK) {
        return st;
    }
    uint32_t parts = tomo_resolve_threads(threads, (uint64_t)((n_rows + 3u) / 4u));
    tomo_filter_rows_ctx ctx = {
        .plan = &plan,
        .in = in,
        .out = out,
        .n_rows = n_rows,
        .row_stride = n_det,
        .n_parts = parts,
        .fdk_cos = fdk_cos,
        .det_v = det_v,
        .sdd = sdd,
        .du_pitch = du_pitch,
        .dv_pitch = dv_pitch,
        .cu = cu,
        .cv = cv,
        .err = (int)BM_OK,
    };
    if (parts == 1u) {
        tomo_filter_rows_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(tomo_filter_rows_worker, &ctx, parts);
    }
    tomo_fft_plan_free(&plan);
    int e = __atomic_load_n(&ctx.err, __ATOMIC_RELAXED);
    return (bm_status)e;
}

// ---------------------------------------------------------------------------
// 1. 2D Parallel-Beam Radon Forward Projection (Ray-Driven Bilinear)
// ---------------------------------------------------------------------------

static inline int clip_ray_box(float px0, float py0, float dx, float dy,
                               float lo_x, float hi_x, float lo_y, float hi_y,
                               float *s_lo_out, float *s_hi_out)
{
    float lo = -1e30f;
    float hi = 1e30f;

    if (fabsf(dx) > 1e-12f) {
        float inv = 1.0f / dx;
        float t0 = (lo_x - px0) * inv;
        float t1 = (hi_x - px0) * inv;
        if (t0 > t1) {
            float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        if (t0 > lo) {
            lo = t0;
        }
        if (t1 < hi) {
            hi = t1;
        }
    } else if (px0 <= lo_x || px0 >= hi_x) {
        return 0;
    }

    if (fabsf(dy) > 1e-12f) {
        float inv = 1.0f / dy;
        float t0 = (lo_y - py0) * inv;
        float t1 = (hi_y - py0) * inv;
        if (t0 > t1) {
            float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        if (t0 > lo) {
            lo = t0;
        }
        if (t1 < hi) {
            hi = t1;
        }
    } else if (py0 <= lo_y || py0 >= hi_y) {
        return 0;
    }

    if (lo > hi) {
        return 0;
    }
    *s_lo_out = lo;
    *s_hi_out = hi;
    return 1;
}

static inline float bilinear_2d_zero(const float *img, uint32_t W, uint32_t H,
                                     float px, float py, int ones_only)
{
    if (px <= -1.0f || px >= (float)W || py <= -1.0f || py >= (float)H) {
        return 0.0f;
    }
    int x0 = clamp_floor_i32(px, -1, (int)W - 1);
    int y0 = clamp_floor_i32(py, -1, (int)H - 1);
    float fx = px - (float)x0;
    float fy = py - (float)y0;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    int x0_ok = (x0 >= 0 && x0 < (int)W);
    int x1_ok = (x1 >= 0 && x1 < (int)W);
    int y0_ok = (y0 >= 0 && y0 < (int)H);
    int y1_ok = (y1 >= 0 && y1 < (int)H);
    if (ones_only) {
        float wx = (x0_ok ? (1.0f - fx) : 0.0f) + (x1_ok ? fx : 0.0f);
        float wy = (y0_ok ? (1.0f - fy) : 0.0f) + (y1_ok ? fy : 0.0f);
        return wx * wy;
    }
    float v0 = 0.0f;
    if (y0_ok) {
        const float *r0 = img + (size_t)y0 * (size_t)W;
        float p00 = x0_ok ? r0[x0] : 0.0f;
        float p10 = x1_ok ? r0[x1] : 0.0f;
        v0 = fmaf(fx, p10 - p00, p00);
    }
    float v1 = 0.0f;
    if (y1_ok) {
        const float *r1 = img + (size_t)y1 * (size_t)W;
        float p01 = x0_ok ? r1[x0] : 0.0f;
        float p11 = x1_ok ? r1[x1] : 0.0f;
        v1 = fmaf(fx, p11 - p01, p01);
    }
    return fmaf(fy, v1 - v0, v0);
}

static float radon_ray_eval(const float *img, uint32_t W, uint32_t H,
                            float cx, float cy, float c, float sn, float t,
                            float ds_p, float ds, int ones_only)
{
    const float max_x = (float)(W - 1u);
    const float max_y = (float)(H - 1u);
    const float px0 = fmaf(t, c, cx);
    const float py0 = fmaf(t, sn, cy);
    const float dx = -sn;
    const float dy = c;

    float s_lo = 0.0f, s_hi = 0.0f;
    if (!clip_ray_box(px0, py0, dx, dy, -1.0f, (float)W, -1.0f, (float)H,
                      &s_lo, &s_hi)) {
        return 0.0f;
    }

    const int k_lo = clamp_floor_i32(s_lo / ds_p, -262144, 262144) - 1;
    const int k_hi = clamp_ceil_i32(s_hi / ds_p, -262144, 262144) + 1;
    float acc = 0.0f;

    if (ones_only) {
        for (int k = k_lo; k <= k_hi; k++) {
            float s = (float)k * ds_p;
            float px = fmaf(s, dx, px0);
            float py = fmaf(s, dy, py0);
            acc += bilinear_2d_zero(NULL, W, H, px, py, 1);
        }
        return ds * acc;
    }

    // Fast NEON interior loop over strictly interior [0, W-1) x [0, H-1).
    int k = k_lo;
    float in_lo = 0.0f, in_hi = 0.0f;
    if (W >= 2u && H >= 2u &&
        clip_ray_box(px0, py0, dx, dy, 0.0f, max_x, 0.0f, max_y, &in_lo,
                     &in_hi)) {
        int ki_lo = clamp_ceil_i32(in_lo / ds_p, -262144, 262144) + 1;
        int ki_hi = clamp_floor_i32(in_hi / ds_p, -262144, 262144) - 1;
        if (ki_lo < k_lo) {
            ki_lo = k_lo;
        }
        if (ki_hi > k_hi) {
            ki_hi = k_hi;
        }
        if (ki_lo + 3 <= ki_hi) {
            float px_a = fmaf((float)ki_lo * ds_p, dx, px0);
            float py_a = fmaf((float)ki_lo * ds_p, dy, py0);
            float px_b = fmaf((float)ki_hi * ds_p, dx, px0);
            float py_b = fmaf((float)ki_hi * ds_p, dy, py0);
            if (px_a >= 0.0f && px_a < max_x && py_a >= 0.0f && py_a < max_y &&
                px_b >= 0.0f && px_b < max_x && py_b >= 0.0f && py_b < max_y) {
                for (; k < ki_lo; k++) {
                    float s = (float)k * ds_p;
                    acc += bilinear_2d_zero(img, W, H, fmaf(s, dx, px0),
                                            fmaf(s, dy, py0), 0);
                }
                float32x4_t v_acc = vdupq_n_f32(0.0f);
                const float32x4_t v_px0 = vdupq_n_f32(px0);
                const float32x4_t v_py0 = vdupq_n_f32(py0);
                const float32x4_t v_dx = vdupq_n_f32(dx);
                const float32x4_t v_dy = vdupq_n_f32(dy);
                const float32x4_t v_dsp = vdupq_n_f32(ds_p);
                const float32x4_t v_kinc = {0.0f, 1.0f, 2.0f, 3.0f};
                const float32x4_t v_zero = vdupq_n_f32(0.0f);
                const float32x4_t v_mx0 = vdupq_n_f32((float)(W - 2u));
                const float32x4_t v_my0 = vdupq_n_f32((float)(H - 2u));
                for (; k + 3 <= ki_hi; k += 4) {
                    float32x4_t vk = vaddq_f32(vdupq_n_f32((float)k), v_kinc);
                    float32x4_t vs = vmulq_f32(vk, v_dsp);
                    float32x4_t vpx = vfmaq_f32(v_px0, vs, v_dx);
                    float32x4_t vpy = vfmaq_f32(v_py0, vs, v_dy);
                    float32x4_t vfx0 =
                        vminq_f32(vmaxq_f32(v_zero, vrndmq_f32(vpx)), v_mx0);
                    float32x4_t vfy0 =
                        vminq_f32(vmaxq_f32(v_zero, vrndmq_f32(vpy)), v_my0);
                    float32x4_t vfx = vsubq_f32(vpx, vfx0);
                    float32x4_t vfy = vsubq_f32(vpy, vfy0);
                    int32_t ax[4], ay[4];
                    vst1q_s32(ax, vcvtq_s32_f32(vfx0));
                    vst1q_s32(ay, vcvtq_s32_f32(vfy0));
                    float p00[4], p10[4], p01[4], p11[4];
                    for (int li = 0; li < 4; li++) {
                        size_t row0 =
                            (size_t)ay[li] * (size_t)W + (size_t)ax[li];
                        p00[li] = img[row0];
                        p10[li] = img[row0 + 1u];
                        p01[li] = img[row0 + W];
                        p11[li] = img[row0 + W + 1u];
                    }
                    float32x4_t q00 = vld1q_f32(p00);
                    float32x4_t q10 = vld1q_f32(p10);
                    float32x4_t q01 = vld1q_f32(p01);
                    float32x4_t q11 = vld1q_f32(p11);
                    float32x4_t v0 = vfmaq_f32(q00, vfx, vsubq_f32(q10, q00));
                    float32x4_t v1 = vfmaq_f32(q01, vfx, vsubq_f32(q11, q01));
                    v_acc =
                        vaddq_f32(v_acc, vfmaq_f32(v0, vfy, vsubq_f32(v1, v0)));
                }
                acc += vaddvq_f32(v_acc);
            }
        }
    }
    for (; k <= k_hi; k++) {
        float s = (float)k * ds_p;
        acc += bilinear_2d_zero(img, W, H, fmaf(s, dx, px0), fmaf(s, dy, py0),
                                0);
    }
    return ds * acc;
}

typedef struct radon2d_job {
    const bm_tomo_radon2d_desc *desc;
    const float *img;
    const float *cos_t;
    const float *sin_t;
    float *sino;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t a_start;
    uint32_t a_end;
    uint32_t n_parts;
} radon2d_job;

static void radon2d_worker(void *vctx, uint32_t tid)
{
    const radon2d_job *job = (const radon2d_job *)vctx;
    const bm_tomo_radon2d_desc *d = job->desc;
    const uint32_t W = d->width;
    const uint32_t H = d->height;
    const uint32_t n_det = d->n_det;
    const uint32_t n_ang_sub = job->a_end - job->a_start;
    const uint32_t b_cnt = job->b_end - job->b_start;
    const uint64_t total = (uint64_t)b_cnt * (uint64_t)n_ang_sub;
    const uint64_t t0 = (tid * total) / job->n_parts;
    const uint64_t t1 = ((tid + 1u) * total) / job->n_parts;

    const float cx = 0.5f * (float)(W - 1u);
    const float cy = 0.5f * (float)(H - 1u);
    const float cd = 0.5f * (float)(n_det - 1u) + d->det_offset;
    const float pitch_p = d->det_pitch / d->pix_size;
    const float ds_p = d->ds / d->pix_size;
    const size_t img_stride = (size_t)H * (size_t)W;
    const size_t sino_b_stride = (size_t)d->n_angles * (size_t)n_det;

    for (uint64_t task = t0; task < t1; task++) {
        uint32_t b_loc = (uint32_t)(task / n_ang_sub);
        uint32_t a_loc = (uint32_t)(task - (uint64_t)b_loc * n_ang_sub);
        uint32_t b = job->b_start + b_loc;
        uint32_t a = job->a_start + a_loc;
        const float *im = job->img + (size_t)b * img_stride;
        float *row = job->sino + (size_t)b * sino_b_stride +
                     (size_t)a * (size_t)n_det;
        const float c = job->cos_t[a];
        const float sn = job->sin_t[a];
        for (uint32_t u = 0u; u < n_det; u++) {
            float t = ((float)u - cd) * pitch_p;
            row[u] = radon_ray_eval(im, W, H, cx, cy, c, sn, t, ds_p, d->ds, 0);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_radon2d_f32_range(const bm_tomo_radon2d_desc *desc,
                              const float *img, const float *theta,
                              float *sino_out, uint32_t b_start, uint32_t b_end,
                              uint32_t a_start, uint32_t a_end,
                              uint32_t threads)
{
    if (b_start >= b_end || a_start >= a_end) {
        return BM_OK;
    }
    int sc_slot = -1;
    size_t trig_bytes = (size_t)desc->n_angles * 2u * sizeof(float);
    float *trig = (float *)tomo_scratch_borrow(trig_bytes, &sc_slot);
    if (trig == NULL) {
        return BM_ERR_MEMORY;
    }
    float *cos_t = trig;
    float *sin_t = trig + desc->n_angles;
    for (uint32_t a = a_start; a < a_end; a++) {
        if (!isfinite(theta[a])) {
            tomo_scratch_return(trig, sc_slot);
            return BM_ERR_NONFINITE;
        }
        cos_t[a] = cosf(theta[a]);
        sin_t[a] = sinf(theta[a]);
    }
    uint64_t work = (uint64_t)(b_end - b_start) * (uint64_t)(a_end - a_start);
    uint32_t parts = tomo_resolve_threads(threads, work);
    radon2d_job job = {
        .desc = desc,
        .img = img,
        .cos_t = cos_t,
        .sin_t = sin_t,
        .sino = sino_out,
        .b_start = b_start,
        .b_end = b_end,
        .a_start = a_start,
        .a_end = a_end,
        .n_parts = parts,
    };
    if (parts == 1u) {
        radon2d_worker(&job, 0u);
    } else {
        bm_sme_pool_run(radon2d_worker, &job, parts);
    }
    tomo_scratch_return(trig, sc_slot);
    return BM_OK;
}

bm_status bm_cpu_tomo_radon2d_f32(const bm_tomo_radon2d_desc *desc,
                                  const float *img, const float *theta,
                                  float *sino_out, uint32_t threads)
{
    bm_status st = bm_tomo_radon2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_TOMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (img == NULL || theta == NULL || sino_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t img_b = (size_t)desc->batch * (size_t)desc->height *
                   (size_t)desc->width * sizeof(float);
    size_t th_b = (size_t)desc->n_angles * sizeof(float);
    size_t sino_b = (size_t)desc->batch * (size_t)desc->n_angles *
                    (size_t)desc->n_det * sizeof(float);
    if (ptrs_overlap(img, img_b, sino_out, sino_b) ||
        ptrs_overlap(theta, th_b, sino_out, sino_b)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_tomo_radon2d_f32_range(desc, img, theta, sino_out, 0u,
                                         desc->batch, 0u, desc->n_angles,
                                         threads);
}

// ---------------------------------------------------------------------------
// 2A. 2D Parallel-Beam Exact Pixel-Driven Adjoint Backprojection R^T
// ---------------------------------------------------------------------------

static inline float adjoint_pixel_ray_weight(float fx, float fy, float cx,
                                             float cy, float max_x, float max_y,
                                             uint32_t W, uint32_t H, float c,
                                             float sn, float t, float ds_p)
{
    (void)max_x;
    (void)max_y;
    (void)W;
    (void)H;
    const float dx_c = fx - cx;
    const float dy_c = fy - cy;
    const float s_xy = fmaf(-dx_c, sn, dy_c * c);
    const float r_pad = fabsf(c) + fabsf(sn) + 1e-3f;
    const float inv_ds_p = 1.0f / ds_p;
    int k_lo = clamp_floor_i32((s_xy - r_pad) * inv_ds_p, -262144, 262144);
    int k_hi = clamp_ceil_i32((s_xy + r_pad) * inv_ds_p, -262144, 262144);
    const float px0_rel = fmaf(t, c, -dx_c);
    const float py0_rel = fmaf(t, sn, -dy_c);
    const float step_x = -sn * ds_p;
    const float step_y = c * ds_p;
    float w_sum = 0.0f;
    for (int k = k_lo; k <= k_hi; k++) {
        float fk = (float)k;
        float wx = 1.0f - fabsf(fmaf(fk, step_x, px0_rel));
        float wy = 1.0f - fabsf(fmaf(fk, step_y, py0_rel));
        if (wx > 0.0f && wy > 0.0f) {
            w_sum = fmaf(wx, wy, w_sum);
        }
    }
    return w_sum;
}

typedef struct bp2d_adjoint_job {
    const bm_tomo_radon2d_desc *desc;
    const float *sino;
    const float *cos_t;
    const float *sin_t;
    float *img;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t y_start;
    uint32_t y_end;
    uint32_t a_offset;
    uint32_t a_stride;
    uint32_t n_parts;
    int ones_only;
} bp2d_adjoint_job;

static void bp2d_adjoint_worker(void *vctx, uint32_t tid)
{
    const bp2d_adjoint_job *job = (const bp2d_adjoint_job *)vctx;
    const bm_tomo_radon2d_desc *d = job->desc;
    const uint32_t W = d->width;
    const uint32_t H = d->height;
    const uint32_t n_det = d->n_det;
    const uint32_t n_ang = d->n_angles;
    const uint32_t y_cnt = job->y_end - job->y_start;
    const uint32_t b_cnt = job->b_end - job->b_start;
    const uint64_t total = (uint64_t)b_cnt * (uint64_t)y_cnt;
    const uint64_t t0 = (tid * total) / job->n_parts;
    const uint64_t t1 = ((tid + 1u) * total) / job->n_parts;

    const float cx = 0.5f * (float)(W - 1u);
    const float cy = 0.5f * (float)(H - 1u);
    const float max_x = (float)(W - 1u);
    const float max_y = (float)(H - 1u);
    const float cd = 0.5f * (float)(n_det - 1u) + d->det_offset;
    const float pitch_p = d->det_pitch / d->pix_size;
    const float inv_pitch_p = 1.0f / pitch_p;
    const float ds_p = d->ds / d->pix_size;
    const size_t img_stride = (size_t)H * (size_t)W;
    const size_t sino_b_stride = (size_t)n_ang * (size_t)n_det;

    for (uint64_t task = t0; task < t1; task++) {
        uint32_t b_loc = (uint32_t)(task / y_cnt);
        uint32_t y_loc = (uint32_t)(task - (uint64_t)b_loc * y_cnt);
        uint32_t b = job->b_start + b_loc;
        uint32_t y = job->y_start + y_loc;
        const float *sb =
            job->ones_only ? NULL : (job->sino + (size_t)b * sino_b_stride);
        float *out_row =
            job->img + (size_t)b * img_stride + (size_t)y * (size_t)W;
        const float fy = (float)y;
        const float dy_c = fy - cy;

        for (uint32_t x = 0u; x < W; x++) {
            const float fx = (float)x;
            const float dx_c = fx - cx;
            float acc = 0.0f;

            for (uint32_t a = job->a_offset; a < n_ang; a += job->a_stride) {
                const float c = job->cos_t[a];
                const float sn = job->sin_t[a];
                const float t_xy = fmaf(dx_c, c, dy_c * sn);
                const float r_th = fabsf(c) + fabsf(sn);
                const float uf_lo = fmaf(t_xy - r_th, inv_pitch_p, cd);
                const float uf_hi = fmaf(t_xy + r_th, inv_pitch_p, cd);
                int u0 = clamp_floor_i32(uf_lo, -1, (int)n_det);
                int u1 = clamp_ceil_i32(uf_hi, -1, (int)n_det);
                if (u0 < 0) {
                    u0 = 0;
                }
                if (u1 >= (int)n_det) {
                    u1 = (int)n_det - 1;
                }
                const float *srow =
                    job->ones_only ? NULL : (sb + (size_t)a * (size_t)n_det);
                for (int u = u0; u <= u1; u++) {
                    float t_u = ((float)u - cd) * pitch_p;
                    float w = adjoint_pixel_ray_weight(
                        fx, fy, cx, cy, max_x, max_y, W, H, c, sn, t_u, ds_p);
                    if (w > 0.0f) {
                        acc = fmaf(w, job->ones_only ? 1.0f : srow[u], acc);
                    }
                }
            }
            out_row[x] = d->ds * acc;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_backproj2d_f32_row_range(const bm_tomo_radon2d_desc *desc,
                                     const float *sino_ready,
                                     const float *theta, float *img_out,
                                     uint32_t b_start, uint32_t b_end,
                                     uint32_t y_start, uint32_t y_end,
                                     uint32_t threads)
{
    if (b_start >= b_end || y_start >= y_end) {
        return BM_OK;
    }
    int sc_slot = -1;
    size_t trig_bytes = (size_t)desc->n_angles * 2u * sizeof(float);
    float *trig = (float *)tomo_scratch_borrow(trig_bytes, &sc_slot);
    if (trig == NULL) {
        return BM_ERR_MEMORY;
    }
    float *cos_t = trig;
    float *sin_t = trig + desc->n_angles;
    for (uint32_t a = 0u; a < desc->n_angles; a++) {
        if (!isfinite(theta[a])) {
            tomo_scratch_return(trig, sc_slot);
            return BM_ERR_NONFINITE;
        }
        cos_t[a] = cosf(theta[a]);
        sin_t[a] = sinf(theta[a]);
    }
    uint64_t work = (uint64_t)(b_end - b_start) * (uint64_t)(y_end - y_start);
    uint32_t parts = tomo_resolve_threads(threads, work);
    bp2d_adjoint_job job = {
        .desc = desc,
        .sino = sino_ready,
        .cos_t = cos_t,
        .sin_t = sin_t,
        .img = img_out,
        .b_start = b_start,
        .b_end = b_end,
        .y_start = y_start,
        .y_end = y_end,
        .a_offset = 0u,
        .a_stride = 1u,
        .n_parts = parts,
        .ones_only = 0,
    };
    if (parts == 1u) {
        bp2d_adjoint_worker(&job, 0u);
    } else {
        bm_sme_pool_run(bp2d_adjoint_worker, &job, parts);
    }
    tomo_scratch_return(trig, sc_slot);
    return BM_OK;
}

bm_status bm_cpu_tomo_backproj2d_f32(const bm_tomo_backproj2d_desc *desc,
                                     const float *sino, const float *theta,
                                     float *img_out, uint32_t threads)
{
    bm_status st = bm_tomo_backproj2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_TOMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (sino == NULL || theta == NULL || img_out == NULL) {
        return BM_ERR_ARG;
    }
    const bm_tomo_radon2d_desc *g = &desc->geom;
    size_t img_b =
        (size_t)g->batch * (size_t)g->height * (size_t)g->width * sizeof(float);
    size_t th_b = (size_t)g->n_angles * sizeof(float);
    size_t sino_b = (size_t)g->batch * (size_t)g->n_angles * (size_t)g->n_det *
                    sizeof(float);
    if (ptrs_overlap(sino, sino_b, img_out, img_b) ||
        ptrs_overlap(theta, th_b, img_out, img_b)) {
        return BM_ERR_ARG;
    }

    const float *sino_use = sino;
    float *filt_buf = NULL;
    int filt_slot = -1;
    if (desc->filter != BM_TOMO_FILTER_NONE) {
        filt_buf = (float *)tomo_scratch_borrow(sino_b, &filt_slot);
        if (filt_buf == NULL) {
            return BM_ERR_MEMORY;
        }
        st = tomo_cpu_filter_sinograms(
            sino, filt_buf, g->batch * g->n_angles, g->n_det, desc->filter,
            (double)g->det_pitch, desc->cutoff, 0, 1u, 1.0f, 1.0f, 1.0f, 0.0f,
            0.0f, threads);
        if (st != BM_OK) {
            tomo_scratch_return(filt_buf, filt_slot);
            return st;
        }
        sino_use = filt_buf;
    }

    st = bm_cpu_tomo_backproj2d_f32_row_range(g, sino_use, theta, img_out, 0u,
                                              g->batch, 0u, g->height, threads);
    if (filt_buf != NULL) {
        tomo_scratch_return(filt_buf, filt_slot);
    }
    return st;
}

// ---------------------------------------------------------------------------
// 2B. 2D Filtered Back-Projection (FBP: Baremetal FFT + Pixel-Driven Linear)
// ---------------------------------------------------------------------------

typedef struct fbp2d_bp_job {
    const bm_tomo_radon2d_desc *desc;
    const float *sino_filt;
    const float *cos_sc; // cos(theta) * (pix_size / det_pitch)
    const float *sin_sc; // sin(theta) * (pix_size / det_pitch)
    float *img;
    float bp_scale;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t y_start;
    uint32_t y_end;
    uint32_t n_parts;
} fbp2d_bp_job;

static void fbp2d_bp_worker(void *vctx, uint32_t tid)
{
    const fbp2d_bp_job *job = (const fbp2d_bp_job *)vctx;
    const bm_tomo_radon2d_desc *d = job->desc;
    const uint32_t W = d->width;
    const uint32_t H = d->height;
    const uint32_t n_det = d->n_det;
    const uint32_t n_ang = d->n_angles;
    const uint32_t y_cnt = job->y_end - job->y_start;
    const uint32_t b_cnt = job->b_end - job->b_start;
    const uint64_t total = (uint64_t)b_cnt * (uint64_t)y_cnt;
    const uint64_t t0 = (tid * total) / job->n_parts;
    const uint64_t t1 = ((tid + 1u) * total) / job->n_parts;

    const float cx = 0.5f * (float)(W - 1u);
    const float cy = 0.5f * (float)(H - 1u);
    const float cd = 0.5f * (float)(n_det - 1u) + d->det_offset;
    const float max_u = (float)(n_det - 1u);
    const float scale = job->bp_scale;
    const size_t img_stride = (size_t)H * (size_t)W;
    const size_t sino_b_stride = (size_t)n_ang * (size_t)n_det;

    const float32x4_t v_0123 = {0.0f, 1.0f, 2.0f, 3.0f};
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_maxu = vdupq_n_f32(max_u);
    const float32x4_t v_scale = vdupq_n_f32(scale);

    for (uint64_t task = t0; task < t1; task++) {
        uint32_t b_loc = (uint32_t)(task / y_cnt);
        uint32_t y_loc = (uint32_t)(task - (uint64_t)b_loc * y_cnt);
        uint32_t b = job->b_start + b_loc;
        uint32_t y = job->y_start + y_loc;
        const float *sb = job->sino_filt + (size_t)b * sino_b_stride;
        float *out_row =
            job->img + (size_t)b * img_stride + (size_t)y * (size_t)W;
        const float dy_c = (float)y - cy;

        uint32_t x = 0u;
        if (n_det >= 2u) {
            const float32x4_t v_max_u0 = vdupq_n_f32((float)(n_det - 2u));
            for (; x + 4u <= W; x += 4u) {
                float32x4_t v_dx =
                    vsubq_f32(vaddq_f32(vdupq_n_f32((float)x), v_0123),
                              vdupq_n_f32(cx));
                float32x4_t acc = v_zero;
                for (uint32_t a = 0u; a < n_ang; a++) {
                    const float c_s = job->cos_sc[a];
                    const float base = fmaf(dy_c, job->sin_sc[a], cd);
                    float32x4_t uf =
                        vfmaq_f32(vdupq_n_f32(base), v_dx, vdupq_n_f32(c_s));
                    uint32x4_t inb =
                        vandq_u32(vcgeq_f32(uf, v_zero), vcleq_f32(uf, v_maxu));
                    if (vmaxvq_u32(inb) == 0u) {
                        continue;
                    }
                    float32x4_t uf_cl =
                        vmaxq_f32(v_zero, vminq_f32(v_maxu, uf));
                    float32x4_t u0f = vminq_f32(vrndmq_f32(uf_cl), v_max_u0);
                    float32x4_t fu = vsubq_f32(uf_cl, u0f);
                    int32_t ui[4];
                    vst1q_s32(ui, vcvtq_s32_f32(u0f));
                    const float *sr = sb + (size_t)a * (size_t)n_det;
                    float s0[4], s1[4];
                    s0[0] = sr[ui[0]];
                    s1[0] = sr[ui[0] + 1];
                    s0[1] = sr[ui[1]];
                    s1[1] = sr[ui[1] + 1];
                    s0[2] = sr[ui[2]];
                    s1[2] = sr[ui[2] + 1];
                    s0[3] = sr[ui[3]];
                    s1[3] = sr[ui[3] + 1];
                    float32x4_t vs0 = vld1q_f32(s0);
                    float32x4_t vs1 = vld1q_f32(s1);
                    float32x4_t val = vfmaq_f32(vs0, fu, vsubq_f32(vs1, vs0));
                    acc = vaddq_f32(acc, vbslq_f32(inb, val, v_zero));
                }
                vst1q_f32(out_row + x, vmulq_f32(acc, v_scale));
            }
        }
        for (; x < W; x++) {
            float dx_c = (float)x - cx;
            float acc = 0.0f;
            for (uint32_t a = 0u; a < n_ang; a++) {
                float uf = fmaf(dx_c, job->cos_sc[a],
                                fmaf(dy_c, job->sin_sc[a], cd));
                if (uf >= 0.0f && uf <= max_u) {
                    const float *sr = sb + (size_t)a * (size_t)n_det;
                    if (n_det == 1u) {
                        acc += sr[0];
                    } else {
                        uint32_t u0 = (uint32_t)clamp_floor_i32(
                            uf, 0, (int)(n_det - 2u));
                        float fu = uf - (float)u0;
                        acc += fmaf(fu, sr[u0 + 1u] - sr[u0], sr[u0]);
                    }
                }
            }
            out_row[x] = acc * scale;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_fbp2d_bp_f32_row_range(const bm_tomo_fbp2d_desc *desc,
                                   const float *sino_filt, const float *theta,
                                   float *img_out, uint32_t b_start,
                                   uint32_t b_end, uint32_t y_start,
                                   uint32_t y_end, uint32_t threads)
{
    if (b_start >= b_end || y_start >= y_end) {
        return BM_OK;
    }
    const bm_tomo_radon2d_desc *g = &desc->geom;
    int sc_slot = -1;
    size_t trig_bytes = (size_t)g->n_angles * 2u * sizeof(float);
    float *trig = (float *)tomo_scratch_borrow(trig_bytes, &sc_slot);
    if (trig == NULL) {
        return BM_ERR_MEMORY;
    }
    float *cos_sc = trig;
    float *sin_sc = trig + g->n_angles;
    const float inv_pitch_p = g->pix_size / g->det_pitch;
    for (uint32_t a = 0u; a < g->n_angles; a++) {
        if (!isfinite(theta[a])) {
            tomo_scratch_return(trig, sc_slot);
            return BM_ERR_NONFINITE;
        }
        cos_sc[a] = cosf(theta[a]) * inv_pitch_p;
        sin_sc[a] = sinf(theta[a]) * inv_pitch_p;
    }
    const float scale = desc->bp_scale > 0.0f
                            ? desc->bp_scale
                            : (float)(TOMO_PI / (double)g->n_angles);
    uint64_t work = (uint64_t)(b_end - b_start) * (uint64_t)(y_end - y_start);
    uint32_t parts = tomo_resolve_threads(threads, work);
    fbp2d_bp_job job = {
        .desc = g,
        .sino_filt = sino_filt,
        .cos_sc = cos_sc,
        .sin_sc = sin_sc,
        .img = img_out,
        .bp_scale = scale,
        .b_start = b_start,
        .b_end = b_end,
        .y_start = y_start,
        .y_end = y_end,
        .n_parts = parts,
    };
    if (parts == 1u) {
        fbp2d_bp_worker(&job, 0u);
    } else {
        bm_sme_pool_run(fbp2d_bp_worker, &job, parts);
    }
    tomo_scratch_return(trig, sc_slot);
    return BM_OK;
}

bm_status bm_cpu_tomo_fbp2d_f32(const bm_tomo_fbp2d_desc *desc,
                                const float *sino, const float *theta,
                                float *img_out, uint32_t threads)
{
    bm_status st = bm_tomo_fbp2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_TOMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (sino == NULL || theta == NULL || img_out == NULL) {
        return BM_ERR_ARG;
    }
    const bm_tomo_radon2d_desc *g = &desc->geom;
    size_t img_b =
        (size_t)g->batch * (size_t)g->height * (size_t)g->width * sizeof(float);
    size_t th_b = (size_t)g->n_angles * sizeof(float);
    size_t sino_b = (size_t)g->batch * (size_t)g->n_angles * (size_t)g->n_det *
                    sizeof(float);
    if (ptrs_overlap(sino, sino_b, img_out, img_b) ||
        ptrs_overlap(theta, th_b, img_out, img_b)) {
        return BM_ERR_ARG;
    }

    const float *sino_use = sino;
    float *filt_buf = NULL;
    int filt_slot = -1;
    if (desc->filter != BM_TOMO_FILTER_NONE) {
        filt_buf = (float *)tomo_scratch_borrow(sino_b, &filt_slot);
        if (filt_buf == NULL) {
            return BM_ERR_MEMORY;
        }
        st = tomo_cpu_filter_sinograms(
            sino, filt_buf, g->batch * g->n_angles, g->n_det, desc->filter,
            (double)g->det_pitch, desc->cutoff, 0, 1u, 1.0f, 1.0f, 1.0f, 0.0f,
            0.0f, threads);
        if (st != BM_OK) {
            tomo_scratch_return(filt_buf, filt_slot);
            return st;
        }
        sino_use = filt_buf;
    }

    st = bm_cpu_tomo_fbp2d_bp_f32_row_range(desc, sino_use, theta, img_out, 0u,
                                            g->batch, 0u, g->height, threads);
    if (filt_buf != NULL) {
        tomo_scratch_return(filt_buf, filt_slot);
    }
    return st;
}

// ---------------------------------------------------------------------------
// 3. 2D Iterative Algebraic Reconstruction (SIRT / OS-SART)
// ---------------------------------------------------------------------------

typedef struct sirt_drow_job {
    const bm_tomo_radon2d_desc *desc;
    const float *cos_t;
    const float *sin_t;
    float *d_row;
    uint32_t n_parts;
} sirt_drow_job;

static void sirt_drow_worker(void *vctx, uint32_t tid)
{
    const sirt_drow_job *job = (const sirt_drow_job *)vctx;
    const bm_tomo_radon2d_desc *d = job->desc;
    const uint32_t a0 =
        (uint32_t)(((uint64_t)tid * d->n_angles) / job->n_parts);
    const uint32_t a1 =
        (uint32_t)(((uint64_t)(tid + 1u) * d->n_angles) / job->n_parts);
    const float cx = 0.5f * (float)(d->width - 1u);
    const float cy = 0.5f * (float)(d->height - 1u);
    const float cd = 0.5f * (float)(d->n_det - 1u) + d->det_offset;
    const float pitch_p = d->det_pitch / d->pix_size;
    const float ds_p = d->ds / d->pix_size;

    for (uint32_t a = a0; a < a1; a++) {
        float *row = job->d_row + (size_t)a * (size_t)d->n_det;
        float c = job->cos_t[a];
        float sn = job->sin_t[a];
        for (uint32_t u = 0u; u < d->n_det; u++) {
            float t = ((float)u - cd) * pitch_p;
            float r1 = radon_ray_eval(NULL, d->width, d->height, cx, cy, c, sn,
                                      t, ds_p, d->ds, 1);
            float floor_d = 0.05f * d->ds;
            row[u] = 1.0f / (r1 > floor_d ? r1 : floor_d);
        }
    }
}

typedef struct sirt_res_job {
    const bm_tomo_radon2d_desc *desc;
    const float *img;
    const float *sino;
    const float *d_row;
    const float *cos_t;
    const float *sin_t;
    float *res;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t subset;
    uint32_t n_subsets;
    uint32_t n_parts;
} sirt_res_job;

static void sirt_res_worker(void *vctx, uint32_t tid)
{
    const sirt_res_job *job = (const sirt_res_job *)vctx;
    const bm_tomo_radon2d_desc *d = job->desc;
    const uint32_t n_sub_ang =
        (d->n_angles - 1u - job->subset) / job->n_subsets + 1u;
    const uint32_t b_cnt = job->b_end - job->b_start;
    const uint64_t total = (uint64_t)b_cnt * (uint64_t)n_sub_ang;
    const uint64_t t0 = (tid * total) / job->n_parts;
    const uint64_t t1 = ((tid + 1u) * total) / job->n_parts;

    const float cx = 0.5f * (float)(d->width - 1u);
    const float cy = 0.5f * (float)(d->height - 1u);
    const float cd = 0.5f * (float)(d->n_det - 1u) + d->det_offset;
    const float pitch_p = d->det_pitch / d->pix_size;
    const float ds_p = d->ds / d->pix_size;
    const size_t img_stride = (size_t)d->height * (size_t)d->width;
    const size_t sino_b_stride = (size_t)d->n_angles * (size_t)d->n_det;

    for (uint64_t task = t0; task < t1; task++) {
        uint32_t b_loc = (uint32_t)(task / n_sub_ang);
        uint32_t a_idx = (uint32_t)(task - (uint64_t)b_loc * n_sub_ang);
        uint32_t b = job->b_start + b_loc;
        uint32_t a = job->subset + a_idx * job->n_subsets;
        const float *im = job->img + (size_t)b * img_stride;
        const float *srow =
            job->sino + (size_t)b * sino_b_stride + (size_t)a * (size_t)d->n_det;
        const float *dr = job->d_row + (size_t)a * (size_t)d->n_det;
        float *rrow = job->res + (size_t)b_loc * sino_b_stride +
                      (size_t)a * (size_t)d->n_det;
        const float c = job->cos_t[a];
        const float sn = job->sin_t[a];

        for (uint32_t u = 0u; u < d->n_det; u++) {
            float t = ((float)u - cd) * pitch_p;
            float rx = radon_ray_eval(im, d->width, d->height, cx, cy, c, sn, t,
                                      ds_p, d->ds, 0);
            rrow[u] = dr[u] * (srow[u] - rx);
        }
    }
}

typedef struct sirt_upd_job {
    const bm_tomo_sirt2d_desc *desc;
    const float *res;
    const float *d_col;
    const float *cos_t;
    const float *sin_t;
    float *img;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t subset;
    uint32_t n_parts;
} sirt_upd_job;

static void sirt_upd_worker(void *vctx, uint32_t tid)
{
    const sirt_upd_job *job = (const sirt_upd_job *)vctx;
    const bm_tomo_sirt2d_desc *sd = job->desc;
    const bm_tomo_radon2d_desc *d = &sd->geom;
    const uint32_t W = d->width;
    const uint32_t H = d->height;
    const uint32_t n_det = d->n_det;
    const uint32_t n_ang = d->n_angles;
    const uint32_t b_cnt = job->b_end - job->b_start;
    const uint64_t total = (uint64_t)b_cnt * (uint64_t)H;
    const uint64_t t0 = (tid * total) / job->n_parts;
    const uint64_t t1 = ((tid + 1u) * total) / job->n_parts;

    const float cx = 0.5f * (float)(W - 1u);
    const float cy = 0.5f * (float)(H - 1u);
    const float max_x = (float)(W - 1u);
    const float max_y = (float)(H - 1u);
    const float cd = 0.5f * (float)(n_det - 1u) + d->det_offset;
    const float pitch_p = d->det_pitch / d->pix_size;
    const float inv_pitch_p = 1.0f / pitch_p;
    const float ds_p = d->ds / d->pix_size;
    const size_t img_stride = (size_t)H * (size_t)W;
    const size_t sino_b_stride = (size_t)n_ang * (size_t)n_det;

    for (uint64_t task = t0; task < t1; task++) {
        uint32_t b_loc = (uint32_t)(task / H);
        uint32_t y = (uint32_t)(task - (uint64_t)b_loc * H);
        uint32_t b = job->b_start + b_loc;
        const float *rb = job->res + (size_t)b_loc * sino_b_stride;
        const float *dc_row = job->d_col + (size_t)y * (size_t)W;
        float *im_row =
            job->img + (size_t)b * img_stride + (size_t)y * (size_t)W;
        const float fy = (float)y;
        const float dy_c = fy - cy;

        for (uint32_t x = 0u; x < W; x++) {
            const float fx = (float)x;
            const float dx_c = fx - cx;
            float acc = 0.0f;

            for (uint32_t a = job->subset; a < n_ang; a += sd->n_subsets) {
                const float c = job->cos_t[a];
                const float sn = job->sin_t[a];
                const float t_xy = fmaf(dx_c, c, dy_c * sn);
                const float r_th = fabsf(c) + fabsf(sn);
                const float uf_lo = fmaf(t_xy - r_th, inv_pitch_p, cd);
                const float uf_hi = fmaf(t_xy + r_th, inv_pitch_p, cd);
                int u0 = clamp_floor_i32(uf_lo, -1, (int)n_det);
                int u1 = clamp_ceil_i32(uf_hi, -1, (int)n_det);
                if (u0 < 0) {
                    u0 = 0;
                }
                if (u1 >= (int)n_det) {
                    u1 = (int)n_det - 1;
                }
                const float *rrow = rb + (size_t)a * (size_t)n_det;
                for (int u = u0; u <= u1; u++) {
                    float t_u = ((float)u - cd) * pitch_p;
                    float w = adjoint_pixel_ray_weight(
                        fx, fy, cx, cy, max_x, max_y, W, H, c, sn, t_u, ds_p);
                    if (w > 0.0f) {
                        acc = fmaf(w, rrow[u], acc);
                    }
                }
            }
            float upd = fmaf(sd->omega * dc_row[x], d->ds * acc, im_row[x]);
            if (upd < sd->box_lo) {
                upd = sd->box_lo;
            }
            if (upd > sd->box_hi) {
                upd = sd->box_hi;
            }
            im_row[x] = upd;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_sirt2d_f32_batch_range(const bm_tomo_sirt2d_desc *desc,
                                   const float *sino, const float *theta,
                                   float *img_io, uint32_t b_start,
                                   uint32_t b_end, uint32_t threads)
{
    if (b_start >= b_end) {
        return BM_OK;
    }
    const bm_tomo_radon2d_desc *g = &desc->geom;
    const uint32_t b_cnt = b_end - b_start;
    const size_t hw = (size_t)g->height * (size_t)g->width;
    const size_t ad = (size_t)g->n_angles * (size_t)g->n_det;

    const size_t trig_b = align128((size_t)g->n_angles * 2u * sizeof(float));
    const size_t drow_b = align128(ad * sizeof(float));
    const size_t dcol_b =
        align128((size_t)desc->n_subsets * hw * sizeof(float));
    const size_t res_b = align128((size_t)b_cnt * ad * sizeof(float));
    int sc_slot = -1;
    uint8_t *ws = (uint8_t *)tomo_scratch_borrow(
        trig_b + drow_b + dcol_b + res_b, &sc_slot);
    if (ws == NULL) {
        return BM_ERR_MEMORY;
    }
    float *cos_t = (float *)ws;
    float *sin_t = cos_t + g->n_angles;
    float *d_row = (float *)(ws + trig_b);
    float *d_col = (float *)(ws + trig_b + drow_b);
    float *res = (float *)(ws + trig_b + drow_b + dcol_b);

    for (uint32_t a = 0u; a < g->n_angles; a++) {
        if (!isfinite(theta[a])) {
            tomo_scratch_return(ws, sc_slot);
            return BM_ERR_NONFINITE;
        }
        cos_t[a] = cosf(theta[a]);
        sin_t[a] = sinf(theta[a]);
    }

    if (desc->init_zero != 0u) {
        float x0 = 0.0f;
        if (x0 < desc->box_lo) {
            x0 = desc->box_lo;
        }
        if (x0 > desc->box_hi) {
            x0 = desc->box_hi;
        }
        float *dst = img_io + (size_t)b_start * hw;
        size_t n_el = (size_t)b_cnt * hw;
        for (size_t i = 0u; i < n_el; i++) {
            dst[i] = x0;
        }
    }

    // Precompute D_row = 1 / (R * 1).
    uint32_t dr_parts = tomo_resolve_threads(threads, (uint64_t)g->n_angles);
    sirt_drow_job dr_job = {
        .desc = g,
        .cos_t = cos_t,
        .sin_t = sin_t,
        .d_row = d_row,
        .n_parts = dr_parts,
    };
    if (dr_parts == 1u) {
        sirt_drow_worker(&dr_job, 0u);
    } else {
        bm_sme_pool_run(sirt_drow_worker, &dr_job, dr_parts);
    }

    // Precompute D_col[s] = 1 / (R_s^T * 1) for each subset s.
    uint32_t dc_parts = tomo_resolve_threads(threads, (uint64_t)g->height);
    for (uint32_t s = 0u; s < desc->n_subsets; s++) {
        float *dc_s = d_col + (size_t)s * hw;
        bp2d_adjoint_job dc_job = {
            .desc = g,
            .sino = NULL,
            .cos_t = cos_t,
            .sin_t = sin_t,
            .img = dc_s,
            .b_start = 0u,
            .b_end = 1u,
            .y_start = 0u,
            .y_end = g->height,
            .a_offset = s,
            .a_stride = desc->n_subsets,
            .n_parts = dc_parts,
            .ones_only = 1,
        };
        if (dc_parts == 1u) {
            bp2d_adjoint_worker(&dc_job, 0u);
        } else {
            bm_sme_pool_run(bp2d_adjoint_worker, &dc_job, dc_parts);
        }
        float floor_d = 0.05f * g->ds;
        for (size_t i = 0u; i < hw; i++) {
            float c1 = dc_s[i];
            dc_s[i] = 1.0f / (c1 > floor_d ? c1 : floor_d);
        }
    }

    // Run n_iters x n_subsets sweeps.
    uint32_t upd_parts =
        tomo_resolve_threads(threads, (uint64_t)b_cnt * (uint64_t)g->height);
    for (uint32_t it = 0u; it < desc->n_iters; it++) {
        for (uint32_t s = 0u; s < desc->n_subsets; s++) {
            uint32_t n_sub_ang =
                (g->n_angles - 1u - s) / desc->n_subsets + 1u;
            uint32_t res_parts = tomo_resolve_threads(
                threads, (uint64_t)b_cnt * (uint64_t)n_sub_ang);
            sirt_res_job rj = {
                .desc = g,
                .img = img_io,
                .sino = sino,
                .d_row = d_row,
                .cos_t = cos_t,
                .sin_t = sin_t,
                .res = res,
                .b_start = b_start,
                .b_end = b_end,
                .subset = s,
                .n_subsets = desc->n_subsets,
                .n_parts = res_parts,
            };
            if (res_parts == 1u) {
                sirt_res_worker(&rj, 0u);
            } else {
                bm_sme_pool_run(sirt_res_worker, &rj, res_parts);
            }

            sirt_upd_job uj = {
                .desc = desc,
                .res = res,
                .d_col = d_col + (size_t)s * hw,
                .cos_t = cos_t,
                .sin_t = sin_t,
                .img = img_io,
                .b_start = b_start,
                .b_end = b_end,
                .subset = s,
                .n_parts = upd_parts,
            };
            if (upd_parts == 1u) {
                sirt_upd_worker(&uj, 0u);
            } else {
                bm_sme_pool_run(sirt_upd_worker, &uj, upd_parts);
            }
        }
    }

    tomo_scratch_return(ws, sc_slot);
    return BM_OK;
}

bm_status bm_cpu_tomo_sirt2d_f32(const bm_tomo_sirt2d_desc *desc,
                                 const float *sino, const float *theta,
                                 float *img_io, uint32_t threads)
{
    bm_status st = bm_tomo_sirt2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_TOMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (sino == NULL || theta == NULL || img_io == NULL) {
        return BM_ERR_ARG;
    }
    const bm_tomo_radon2d_desc *g = &desc->geom;
    size_t img_b =
        (size_t)g->batch * (size_t)g->height * (size_t)g->width * sizeof(float);
    size_t th_b = (size_t)g->n_angles * sizeof(float);
    size_t sino_b = (size_t)g->batch * (size_t)g->n_angles * (size_t)g->n_det *
                    sizeof(float);
    if (ptrs_overlap(sino, sino_b, img_io, img_b) ||
        ptrs_overlap(theta, th_b, img_io, img_b)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_tomo_sirt2d_f32_batch_range(desc, sino, theta, img_io, 0u,
                                              g->batch, threads);
}

// ---------------------------------------------------------------------------
// 4. 3D Circular Cone-Beam Feldkamp-Davis-Kress (FDK) Reconstruction
// ---------------------------------------------------------------------------

typedef struct fdk3d_bp_job {
    const bm_tomo_fdk3d_desc *desc;
    const float *proj_filt;
    const float *cos_t;
    const float *sin_t;
    float *vol;
    float bp_scale;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t n_parts;
} fdk3d_bp_job;

static void fdk3d_bp_worker(void *vctx, uint32_t tid)
{
    const fdk3d_bp_job *job = (const fdk3d_bp_job *)vctx;
    const bm_tomo_fdk3d_desc *d = job->desc;
    const uint32_t nx = d->nx;
    const uint32_t ny = d->ny;
    const uint32_t nz_sub = job->z_end - job->z_start;
    const uint32_t n_ang = d->n_angles;
    const uint32_t du = d->det_u;
    const uint32_t dv = d->det_v;

    // Tile Z in slabs of 4 to amortize (U, 1/U^2, u_f) across 4 Z slices.
    const uint32_t z_tiles = (nz_sub + 3u) >> 2u;
    const uint64_t total = (uint64_t)z_tiles * (uint64_t)ny;
    const uint64_t t0 = (tid * total) / job->n_parts;
    const uint64_t t1 = ((tid + 1u) * total) / job->n_parts;

    const float cx = 0.5f * (float)(nx - 1u);
    const float cy = 0.5f * (float)(ny - 1u);
    const float cz = 0.5f * (float)(d->nz - 1u);
    const float cu = 0.5f * (float)(du - 1u) + d->det_u_offset;
    const float cv = 0.5f * (float)(dv - 1u) + d->det_v_offset;
    const float max_u = (float)(du - 1u);
    const float max_v = (float)(dv - 1u);
    const float inv_sid = 1.0f / d->sid;
    const float mag_u = (d->sdd / d->sid) / d->det_u_pitch;
    const float mag_v = (d->sdd / d->sid) / d->det_v_pitch;
    const float scale = job->bp_scale;
    const size_t plane = (size_t)nx * (size_t)ny;
    const size_t proj_plane = (size_t)du * (size_t)dv;

    const float32x4_t v_0123 = {0.0f, 1.0f, 2.0f, 3.0f};
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_eps = vdupq_n_f32(1e-6f);
    const float32x4_t v_maxu = vdupq_n_f32(max_u);
    const float32x4_t v_maxv = vdupq_n_f32(max_v);
    const float32x4_t v_max_u0 = vdupq_n_f32(du > 1u ? (float)(du - 2u) : 0.0f);
    const float32x4_t v_max_v0 = vdupq_n_f32(dv > 1u ? (float)(dv - 2u) : 0.0f);
    const float32x4_t v_cu = vdupq_n_f32(cu);
    const float32x4_t v_cv = vdupq_n_f32(cv);
    const float32x4_t v_scale = vdupq_n_f32(scale);

    for (uint64_t task = t0; task < t1; task++) {
        uint32_t zt = (uint32_t)(task / ny);
        uint32_t iy = (uint32_t)(task - (uint64_t)zt * ny);
        uint32_t iz0 = job->z_start + (zt << 2u);
        uint32_t zc = (iz0 + 4u <= job->z_end) ? 4u : (job->z_end - iz0);

        const float Y = ((float)iy - cy) * d->vox_y;
        float Zv[4];
        for (uint32_t k = 0u; k < zc; k++) {
            Zv[k] = ((float)(iz0 + k) - cz) * d->vox_z;
        }

        uint32_t ix = 0u;
        if (du >= 2u && dv >= 2u) {
            for (; ix + 4u <= nx; ix += 4u) {
                float32x4_t v_X = vmulq_f32(
                    vsubq_f32(vaddq_f32(vdupq_n_f32((float)ix), v_0123),
                              vdupq_n_f32(cx)),
                    vdupq_n_f32(d->vox_x));
                float32x4_t acc0 = v_zero;
                float32x4_t acc1 = v_zero;
                float32x4_t acc2 = v_zero;
                float32x4_t acc3 = v_zero;

                for (uint32_t a = 0u; a < n_ang; a++) {
                    const float c = job->cos_t[a];
                    const float sn = job->sin_t[a];
                    // U = 1 - (X*c + Y*sn)/sid
                    float32x4_t dot =
                        vfmaq_f32(vdupq_n_f32(Y * sn), v_X, vdupq_n_f32(c));
                    float32x4_t U =
                        vfmsq_f32(v_one, dot, vdupq_n_f32(inv_sid));
                    uint32x4_t ok_u = vcgtq_f32(U, v_eps);
                    if (vmaxvq_u32(ok_u) == 0u) {
                        continue;
                    }
                    float32x4_t U_safe = vbslq_f32(ok_u, U, v_one);
                    float32x4_t invU = vdivq_f32(v_one, U_safe);
                    float32x4_t su =
                        vfmaq_f32(vdupq_n_f32(Y * c), v_X, vdupq_n_f32(-sn));
                    float32x4_t uf = vfmaq_f32(
                        v_cu, vmulq_f32(su, invU), vdupq_n_f32(mag_u));
                    uint32x4_t in_u = vandq_u32(
                        ok_u,
                        vandq_u32(vcgeq_f32(uf, v_zero), vcleq_f32(uf, v_maxu)));
                    if (vmaxvq_u32(in_u) == 0u) {
                        continue;
                    }
                    float32x4_t uf_cl =
                        vmaxq_f32(v_zero, vminq_f32(v_maxu, uf));
                    float32x4_t u0f = vminq_f32(vrndmq_f32(uf_cl), v_max_u0);
                    float32x4_t fu = vsubq_f32(uf_cl, u0f);
                    int32_t ui[4];
                    vst1q_s32(ui, vcvtq_s32_f32(u0f));

                    float32x4_t w_u = vmulq_f32(invU, invU);
                    float32x4_t mv_invU = vmulq_f32(invU, vdupq_n_f32(mag_v));
                    const float *pa = job->proj_filt + (size_t)a * proj_plane;

                    for (uint32_t k = 0u; k < zc; k++) {
                        float32x4_t vf =
                            vfmaq_f32(v_cv, mv_invU, vdupq_n_f32(Zv[k]));
                        uint32x4_t in_uv = vandq_u32(
                            in_u, vandq_u32(vcgeq_f32(vf, v_zero),
                                            vcleq_f32(vf, v_maxv)));
                        if (vmaxvq_u32(in_uv) == 0u) {
                            continue;
                        }
                        float32x4_t vf_cl =
                            vmaxq_f32(v_zero, vminq_f32(v_maxv, vf));
                        float32x4_t v0f =
                            vminq_f32(vrndmq_f32(vf_cl), v_max_v0);
                        float32x4_t fv = vsubq_f32(vf_cl, v0f);
                        int32_t vi[4];
                        vst1q_s32(vi, vcvtq_s32_f32(v0f));

                        float p00[4], p10[4], p01[4], p11[4];
                        for (int m = 0; m < 4; m++) {
                            size_t off0 =
                                (size_t)vi[m] * (size_t)du + (size_t)ui[m];
                            p00[m] = pa[off0];
                            p10[m] = pa[off0 + 1u];
                            p01[m] = pa[off0 + du];
                            p11[m] = pa[off0 + du + 1u];
                        }
                        float32x4_t q00 = vld1q_f32(p00);
                        float32x4_t q10 = vld1q_f32(p10);
                        float32x4_t q01 = vld1q_f32(p01);
                        float32x4_t q11 = vld1q_f32(p11);
                        float32x4_t r0 =
                            vfmaq_f32(q00, fu, vsubq_f32(q10, q00));
                        float32x4_t r1 =
                            vfmaq_f32(q01, fu, vsubq_f32(q11, q01));
                        float32x4_t val =
                            vmulq_f32(w_u, vfmaq_f32(r0, fv, vsubq_f32(r1, r0)));
                        float32x4_t mval = vbslq_f32(in_uv, val, v_zero);
                        if (k == 0u) {
                            acc0 = vaddq_f32(acc0, mval);
                        } else if (k == 1u) {
                            acc1 = vaddq_f32(acc1, mval);
                        } else if (k == 2u) {
                            acc2 = vaddq_f32(acc2, mval);
                        } else {
                            acc3 = vaddq_f32(acc3, mval);
                        }
                    }
                }
                size_t yx = (size_t)iy * (size_t)nx + (size_t)ix;
                if (zc >= 1u) {
                    vst1q_f32(job->vol + (size_t)(iz0 + 0u) * plane + yx,
                              vmulq_f32(acc0, v_scale));
                }
                if (zc >= 2u) {
                    vst1q_f32(job->vol + (size_t)(iz0 + 1u) * plane + yx,
                              vmulq_f32(acc1, v_scale));
                }
                if (zc >= 3u) {
                    vst1q_f32(job->vol + (size_t)(iz0 + 2u) * plane + yx,
                              vmulq_f32(acc2, v_scale));
                }
                if (zc >= 4u) {
                    vst1q_f32(job->vol + (size_t)(iz0 + 3u) * plane + yx,
                              vmulq_f32(acc3, v_scale));
                }
            }
        }
        for (; ix < nx; ix++) {
            float X = ((float)ix - cx) * d->vox_x;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t a = 0u; a < n_ang; a++) {
                float c = job->cos_t[a];
                float sn = job->sin_t[a];
                float U = 1.0f - fmaf(X, c, Y * sn) * inv_sid;
                if (U <= 1e-6f) {
                    continue;
                }
                float invU = 1.0f / U;
                float su = fmaf(-X, sn, Y * c);
                float uf = fmaf(su * invU, mag_u, cu);
                if (uf < 0.0f || uf > max_u) {
                    continue;
                }
                float w_u = invU * invU;
                uint32_t u0 = (du > 1u) ? (uint32_t)clamp_floor_i32(
                                              uf, 0, (int)(du - 2u))
                                        : 0u;
                uint32_t u1 = (du > 1u) ? (u0 + 1u) : 0u;
                float fu = (du > 1u) ? (uf - (float)u0) : 0.0f;
                const float *pa = job->proj_filt + (size_t)a * proj_plane;
                float mv_invU = invU * mag_v;

                for (uint32_t k = 0u; k < zc; k++) {
                    float vf = fmaf(Zv[k], mv_invU, cv);
                    if (vf < 0.0f || vf > max_v) {
                        continue;
                    }
                    uint32_t v0 = (dv > 1u) ? (uint32_t)clamp_floor_i32(
                                                  vf, 0, (int)(dv - 2u))
                                            : 0u;
                    uint32_t v1 = (dv > 1u) ? (v0 + 1u) : 0u;
                    float fv = (dv > 1u) ? (vf - (float)v0) : 0.0f;
                    const float *r0 = pa + (size_t)v0 * (size_t)du;
                    const float *r1 = pa + (size_t)v1 * (size_t)du;
                    float s0 = fmaf(fu, r0[u1] - r0[u0], r0[u0]);
                    float s1 = fmaf(fu, r1[u1] - r1[u0], r1[u0]);
                    acc[k] = fmaf(w_u, fmaf(fv, s1 - s0, s0), acc[k]);
                }
            }
            size_t yx = (size_t)iy * (size_t)nx + (size_t)ix;
            for (uint32_t k = 0u; k < zc; k++) {
                job->vol[(size_t)(iz0 + k) * plane + yx] = acc[k] * scale;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_fdk3d_bp_f32_z_range(const bm_tomo_fdk3d_desc *desc,
                                 const float *proj_filt, const float *theta,
                                 float *vol_out, uint32_t z_start,
                                 uint32_t z_end, uint32_t threads)
{
    if (z_start >= z_end) {
        return BM_OK;
    }
    int sc_slot = -1;
    size_t trig_bytes = (size_t)desc->n_angles * 2u * sizeof(float);
    float *trig = (float *)tomo_scratch_borrow(trig_bytes, &sc_slot);
    if (trig == NULL) {
        return BM_ERR_MEMORY;
    }
    float *cos_t = trig;
    float *sin_t = trig + desc->n_angles;
    for (uint32_t a = 0u; a < desc->n_angles; a++) {
        if (!isfinite(theta[a])) {
            tomo_scratch_return(trig, sc_slot);
            return BM_ERR_NONFINITE;
        }
        cos_t[a] = cosf(theta[a]);
        sin_t[a] = sinf(theta[a]);
    }
    const float scale = desc->bp_scale > 0.0f
                            ? desc->bp_scale
                            : (float)(TOMO_PI / (double)desc->n_angles);
    uint32_t z_tiles = ((z_end - z_start) + 3u) >> 2u;
    uint32_t parts =
        tomo_resolve_threads(threads, (uint64_t)z_tiles * (uint64_t)desc->ny);
    fdk3d_bp_job job = {
        .desc = desc,
        .proj_filt = proj_filt,
        .cos_t = cos_t,
        .sin_t = sin_t,
        .vol = vol_out,
        .bp_scale = scale,
        .z_start = z_start,
        .z_end = z_end,
        .n_parts = parts,
    };
    if (parts == 1u) {
        fdk3d_bp_worker(&job, 0u);
    } else {
        bm_sme_pool_run(fdk3d_bp_worker, &job, parts);
    }
    tomo_scratch_return(trig, sc_slot);
    return BM_OK;
}

bm_status bm_cpu_tomo_fdk3d_f32(const bm_tomo_fdk3d_desc *desc,
                                const float *proj, const float *theta,
                                float *vol_out, uint32_t threads)
{
    bm_status st = bm_tomo_fdk3d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_TOMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (proj == NULL || theta == NULL || vol_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t proj_b = (size_t)desc->n_angles * (size_t)desc->det_v *
                    (size_t)desc->det_u * sizeof(float);
    size_t th_b = (size_t)desc->n_angles * sizeof(float);
    size_t vol_b =
        (size_t)desc->nz * (size_t)desc->ny * (size_t)desc->nx * sizeof(float);
    if (ptrs_overlap(proj, proj_b, vol_out, vol_b) ||
        ptrs_overlap(theta, th_b, vol_out, vol_b)) {
        return BM_ERR_ARG;
    }

    int filt_slot = -1;
    float *proj_filt = (float *)tomo_scratch_borrow(proj_b, &filt_slot);
    if (proj_filt == NULL) {
        return BM_ERR_MEMORY;
    }
    const double eff_pitch =
        (double)desc->det_u_pitch * ((double)desc->sid / (double)desc->sdd);
    const float cu = 0.5f * (float)(desc->det_u - 1u) + desc->det_u_offset;
    const float cv = 0.5f * (float)(desc->det_v - 1u) + desc->det_v_offset;

    st = tomo_cpu_filter_sinograms(
        proj, proj_filt, desc->n_angles * desc->det_v, desc->det_u,
        desc->filter, eff_pitch, desc->cutoff, 1, desc->det_v, desc->sdd,
        desc->det_u_pitch, desc->det_v_pitch, cu, cv, threads);
    if (st != BM_OK) {
        tomo_scratch_return(proj_filt, filt_slot);
        return st;
    }

    st = bm_cpu_tomo_fdk3d_bp_f32_z_range(desc, proj_filt, theta, vol_out, 0u,
                                          desc->nz, threads);
    tomo_scratch_return(proj_filt, filt_slot);
    return st;
}

// ---------------------------------------------------------------------------
// 5. 2D/3D Isotropic Total-Variation (TV) Chambolle-Pock Primal-Dual Denoising
// ---------------------------------------------------------------------------

__attribute__((visibility("hidden"))) void
bm_tomo_tv_resolve_steps(const bm_tomo_tv_desc *desc, float *tau0_out,
                         float *sigma0_out, float *theta0_out)
{
    uint32_t d_act = (desc->nx > 1u ? 1u : 0u) + (desc->ny > 1u ? 1u : 0u) +
                     (desc->nz > 1u ? 1u : 0u);
    if (d_act == 0u) {
        *tau0_out = 0.0f;
        *sigma0_out = 0.0f;
        *theta0_out = 0.0f;
        return;
    }
    double L = sqrt(4.0 * (double)d_act);
    float tau0 = desc->tau > 0.0f ? desc->tau : (float)(0.99 / L);
    float sigma0 = desc->sigma > 0.0f ? desc->sigma : (float)(0.99 / L);
    float theta0 = desc->theta > 0.0f ? desc->theta : 1.0f;
    *tau0_out = tau0;
    *sigma0_out = sigma0;
    *theta0_out = theta0;
}

typedef struct tv_dual_job {
    const float *u_bar;
    float *px;
    float *py;
    float *pz;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    float sigma;
    float lambda;
    int first_iter;
    uint32_t n_parts;
} tv_dual_job;

static void tv_dual_worker(void *vctx, uint32_t tid)
{
    const tv_dual_job *job = (const tv_dual_job *)vctx;
    const uint32_t nx = job->nx;
    const uint32_t ny = job->ny;
    const uint32_t nz = job->nz;
    const uint64_t total_rows = (uint64_t)nz * (uint64_t)ny;
    const uint64_t r0 = (tid * total_rows) / job->n_parts;
    const uint64_t r1 = ((tid + 1u) * total_rows) / job->n_parts;
    const size_t plane = (size_t)nx * (size_t)ny;

    const float sigma = job->sigma;
    const float lam = job->lambda;
    const int is_3d = (nz > 1u);
    const float32x4_t v_sig = vdupq_n_f32(sigma);
    const float32x4_t v_lam = vdupq_n_f32(lam);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);

    for (uint64_t r = r0; r < r1; r++) {
        uint32_t z = (uint32_t)(r / ny);
        uint32_t y = (uint32_t)(r - (uint64_t)z * ny);
        size_t base = (size_t)z * plane + (size_t)y * (size_t)nx;
        const float *u = job->u_bar + base;
        const float *u_yn = (y + 1u < ny) ? (u + nx) : NULL;
        const float *u_zn = (is_3d && z + 1u < nz) ? (u + plane) : NULL;
        float *px = job->px + base;
        float *py = job->py + base;
        float *pz = is_3d ? (job->pz + base) : NULL;

        uint32_t x = 0u;
        for (; x + 4u < nx; x += 4u) {
            float32x4_t uc = vld1q_f32(u + x);
            float32x4_t ux = vld1q_f32(u + x + 1u);
            float32x4_t gx = vsubq_f32(ux, uc);
            float32x4_t gy =
                u_yn != NULL ? vsubq_f32(vld1q_f32(u_yn + x), uc) : v_zero;
            float32x4_t gz =
                u_zn != NULL ? vsubq_f32(vld1q_f32(u_zn + x), uc) : v_zero;

            float32x4_t qx = job->first_iter
                                 ? vmulq_f32(v_sig, gx)
                                 : vfmaq_f32(vld1q_f32(px + x), v_sig, gx);
            float32x4_t qy = job->first_iter
                                 ? vmulq_f32(v_sig, gy)
                                 : vfmaq_f32(vld1q_f32(py + x), v_sig, gy);
            float32x4_t qz = v_zero;
            float32x4_t n2 = vfmaq_f32(vmulq_f32(qx, qx), qy, qy);
            if (is_3d) {
                qz = job->first_iter
                         ? vmulq_f32(v_sig, gz)
                         : vfmaq_f32(vld1q_f32(pz + x), v_sig, gz);
                n2 = vfmaq_f32(n2, qz, qz);
            }
            float32x4_t norm = vsqrtq_f32(n2);
            uint32x4_t gt = vcgtq_f32(norm, v_lam);
            float32x4_t safe_n = vbslq_f32(gt, norm, v_one);
            float32x4_t sc = vbslq_f32(gt, vdivq_f32(v_lam, safe_n), v_one);
            vst1q_f32(px + x, vmulq_f32(qx, sc));
            vst1q_f32(py + x, vmulq_f32(qy, sc));
            if (is_3d) {
                vst1q_f32(pz + x, vmulq_f32(qz, sc));
            }
        }
        for (; x < nx; x++) {
            float uc = u[x];
            float gx = (x + 1u < nx) ? (u[x + 1u] - uc) : 0.0f;
            float gy = (u_yn != NULL) ? (u_yn[x] - uc) : 0.0f;
            float gz = (u_zn != NULL) ? (u_zn[x] - uc) : 0.0f;
            float qx = job->first_iter ? (sigma * gx) : fmaf(sigma, gx, px[x]);
            float qy = job->first_iter ? (sigma * gy) : fmaf(sigma, gy, py[x]);
            float qz = 0.0f;
            float n2 = fmaf(qx, qx, qy * qy);
            if (is_3d) {
                qz = job->first_iter ? (sigma * gz) : fmaf(sigma, gz, pz[x]);
                n2 = fmaf(qz, qz, n2);
            }
            float norm = sqrtf(n2);
            float sc = norm > lam ? (lam / norm) : 1.0f;
            px[x] = qx * sc;
            py[x] = qy * sc;
            if (is_3d) {
                pz[x] = qz * sc;
            }
        }
    }
}

typedef struct tv_primal_job {
    const float *f;
    const float *px;
    const float *py;
    const float *pz;
    float *u;
    float *u_bar;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    float tau;
    float inv_1pt;
    float theta;
    int first_iter;
    int last_iter;
    uint32_t n_parts;
} tv_primal_job;

static void tv_primal_worker(void *vctx, uint32_t tid)
{
    const tv_primal_job *job = (const tv_primal_job *)vctx;
    const uint32_t nx = job->nx;
    const uint32_t ny = job->ny;
    const uint32_t nz = job->nz;
    const uint64_t total_rows = (uint64_t)nz * (uint64_t)ny;
    const uint64_t r0 = (tid * total_rows) / job->n_parts;
    const uint64_t r1 = ((tid + 1u) * total_rows) / job->n_parts;
    const size_t plane = (size_t)nx * (size_t)ny;

    const float tau = job->tau;
    const float inv_1pt = job->inv_1pt;
    const float theta = job->theta;
    const int is_3d = (nz > 1u);
    const float32x4_t v_tau = vdupq_n_f32(tau);
    const float32x4_t v_inv = vdupq_n_f32(inv_1pt);
    const float32x4_t v_th = vdupq_n_f32(theta);

    for (uint64_t r = r0; r < r1; r++) {
        uint32_t z = (uint32_t)(r / ny);
        uint32_t y = (uint32_t)(r - (uint64_t)z * ny);
        size_t base = (size_t)z * plane + (size_t)y * (size_t)nx;
        const float *f = job->f + base;
        const float *px = job->px + base;
        const float *py = job->py + base;
        const float *py_prev = (y > 0u) ? (py - nx) : NULL;
        const float *pz = is_3d ? (job->pz + base) : NULL;
        const float *pz_prev = (is_3d && z > 0u) ? (pz - plane) : NULL;
        float *u = job->u + base;
        float *ub = job->u_bar + base;

        // x == 0 scalar (left boundary).
        {
            float dx = (nx > 1u) ? px[0] : 0.0f;
            float dy = (ny == 1u)
                           ? 0.0f
                           : ((y == 0u) ? py[0]
                                        : ((y + 1u < ny) ? (py[0] - py_prev[0])
                                                         : (-py_prev[0])));
            float dz = 0.0f;
            if (is_3d) {
                dz = (z == 0u)
                         ? pz[0]
                         : ((z + 1u < nz) ? (pz[0] - pz_prev[0])
                                          : (-pz_prev[0]));
            }
            float uo = job->first_iter ? f[0] : u[0];
            float un = fmaf(tau, dx + dy + dz + f[0], uo) * inv_1pt;
            u[0] = un;
            if (!job->last_iter) {
                ub[0] = fmaf(theta, un - uo, un);
            }
        }

        // Interior x in [1, nx - 1): vectorized 4-wide NEON.
        uint32_t x = 1u;
        for (; x + 4u < nx; x += 4u) {
            float32x4_t div =
                vsubq_f32(vld1q_f32(px + x), vld1q_f32(px + x - 1u));
            if (ny > 1u) {
                float32x4_t dy;
                if (y == 0u) {
                    dy = vld1q_f32(py + x);
                } else if (y + 1u < ny) {
                    dy = vsubq_f32(vld1q_f32(py + x), vld1q_f32(py_prev + x));
                } else {
                    dy = vnegq_f32(vld1q_f32(py_prev + x));
                }
                div = vaddq_f32(div, dy);
            }
            if (is_3d) {
                float32x4_t dz;
                if (z == 0u) {
                    dz = vld1q_f32(pz + x);
                } else if (z + 1u < nz) {
                    dz = vsubq_f32(vld1q_f32(pz + x), vld1q_f32(pz_prev + x));
                } else {
                    dz = vnegq_f32(vld1q_f32(pz_prev + x));
                }
                div = vaddq_f32(div, dz);
            }
            float32x4_t vf = vld1q_f32(f + x);
            float32x4_t uo = job->first_iter ? vf : vld1q_f32(u + x);
            float32x4_t un =
                vmulq_f32(vfmaq_f32(uo, v_tau, vaddq_f32(div, vf)), v_inv);
            vst1q_f32(u + x, un);
            if (!job->last_iter) {
                vst1q_f32(ub + x, vfmaq_f32(un, v_th, vsubq_f32(un, uo)));
            }
        }
        // Tail x up to nx - 1 (including right boundary x == nx - 1).
        for (; x < nx; x++) {
            float dx = (x + 1u < nx) ? (px[x] - px[x - 1u]) : (-px[x - 1u]);
            float dy = (ny == 1u)
                           ? 0.0f
                           : ((y == 0u) ? py[x]
                                        : ((y + 1u < ny) ? (py[x] - py_prev[x])
                                                         : (-py_prev[x])));
            float dz = 0.0f;
            if (is_3d) {
                dz = (z == 0u)
                         ? pz[x]
                         : ((z + 1u < nz) ? (pz[x] - pz_prev[x])
                                          : (-pz_prev[x]));
            }
            float uo = job->first_iter ? f[x] : u[x];
            float un = fmaf(tau, dx + dy + dz + f[x], uo) * inv_1pt;
            u[x] = un;
            if (!job->last_iter) {
                ub[x] = fmaf(theta, un - uo, un);
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_tv_denoise_f32_batch_range(const bm_tomo_tv_desc *desc,
                                       const float *f_in, float *u_out,
                                       uint32_t b_start, uint32_t b_end,
                                       uint32_t threads)
{
    if (b_start >= b_end) {
        return BM_OK;
    }
    const size_t vol = (size_t)desc->nz * (size_t)desc->ny * (size_t)desc->nx;
    const uint32_t d_act = (desc->nx > 1u ? 1u : 0u) +
                           (desc->ny > 1u ? 1u : 0u) +
                           (desc->nz > 1u ? 1u : 0u);
    if (desc->lambda == 0.0f || d_act == 0u) {
        size_t b_cnt = (size_t)(b_end - b_start);
        memcpy(u_out + (size_t)b_start * vol, f_in + (size_t)b_start * vol,
               b_cnt * vol * sizeof(float));
        return BM_OK;
    }

    const int is_3d = (desc->nz > 1u);
    const size_t vol_b = align128(vol * sizeof(float));
    const size_t ws_bytes = vol_b * (is_3d ? 4u : 3u);
    int sc_slot = -1;
    uint8_t *ws = (uint8_t *)tomo_scratch_borrow(ws_bytes, &sc_slot);
    if (ws == NULL) {
        return BM_ERR_MEMORY;
    }
    float *u_bar = (float *)ws;
    float *px = (float *)(ws + vol_b);
    float *py = (float *)(ws + 2u * vol_b);
    float *pz = is_3d ? (float *)(ws + 3u * vol_b) : NULL;

    float tau0 = 0.0f, sigma0 = 0.0f, theta0 = 0.0f;
    bm_tomo_tv_resolve_steps(desc, &tau0, &sigma0, &theta0);
    const uint32_t parts =
        tomo_resolve_threads(threads, (uint64_t)desc->nz * (uint64_t)desc->ny);

    for (uint32_t b = b_start; b < b_end; b++) {
        const float *fb = f_in + (size_t)b * vol;
        float *ub_out = u_out + (size_t)b * vol;
        float tau = tau0;
        float sigma = sigma0;
        float theta = theta0;

        for (uint32_t k = 0u; k < desc->n_iters; k++) {
            float th_k = theta;
            if (desc->accelerated != 0u) {
                th_k = 1.0f / sqrtf(1.0f + 2.0f * tau);
            }
            tv_dual_job dj = {
                .u_bar = (k == 0u) ? fb : u_bar,
                .px = px,
                .py = py,
                .pz = pz,
                .nx = desc->nx,
                .ny = desc->ny,
                .nz = desc->nz,
                .sigma = sigma,
                .lambda = desc->lambda,
                .first_iter = (k == 0u),
                .n_parts = parts,
            };
            if (parts == 1u) {
                tv_dual_worker(&dj, 0u);
            } else {
                bm_sme_pool_run(tv_dual_worker, &dj, parts);
            }

            tv_primal_job pj = {
                .f = fb,
                .px = px,
                .py = py,
                .pz = pz,
                .u = ub_out,
                .u_bar = u_bar,
                .nx = desc->nx,
                .ny = desc->ny,
                .nz = desc->nz,
                .tau = tau,
                .inv_1pt = 1.0f / (1.0f + tau),
                .theta = th_k,
                .first_iter = (k == 0u),
                .last_iter = (k + 1u == desc->n_iters),
                .n_parts = parts,
            };
            if (parts == 1u) {
                tv_primal_worker(&pj, 0u);
            } else {
                bm_sme_pool_run(tv_primal_worker, &pj, parts);
            }

            if (desc->accelerated != 0u) {
                tau = th_k * tau;
                sigma = sigma / th_k;
            }
        }
    }

    tomo_scratch_return(ws, sc_slot);
    return BM_OK;
}

bm_status bm_cpu_tomo_tv_denoise_f32(const bm_tomo_tv_desc *desc,
                                     const float *f_in, float *u_out,
                                     uint32_t threads)
{
    bm_status st = bm_tomo_tv_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_TOMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (f_in == NULL || u_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t tot_b = (size_t)desc->batch * (size_t)desc->nz * (size_t)desc->ny *
                   (size_t)desc->nx * sizeof(float);
    if (ptrs_overlap(f_in, tot_b, u_out, tot_b)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_tomo_tv_denoise_f32_batch_range(desc, f_in, u_out, 0u,
                                                  desc->batch, threads);
}
