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

#include <baremetal/optics.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define OPTICS_PI 3.14159265358979323846264338327950288
#define OPTICS_TWO_PI 6.28318530717958647692528676655900577
#define OPTICS_MAX_BYTES ((size_t)1u << 30)
#define OPTICS_CPU_SCRATCH_SLOTS 4u
#define OPTICS_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define OPTICS_AMP_FLOOR 1e-30f

_Static_assert(sizeof(bm_optics_surface) == 48u,
               "bm_optics_surface must be 48 bytes");

// ---------------------------------------------------------------------------
// Thread Count Detection & Bounded CPU Scratch Cache (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_optics_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_optics_pcores = 1u;

static void detect_optics_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_OPTICS_MAX_THREADS) cores = BM_OPTICS_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_optics_pcores = cores;
}

static uint32_t optics_pcores(void)
{
    pthread_once(&g_optics_pcores_once, detect_optics_pcores);
    return g_optics_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? optics_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if ((uint64_t)n > cap) n = (uint32_t)cap;
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

typedef struct optics_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} optics_scratch_slot;

static pthread_mutex_t g_optics_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static optics_scratch_slot g_optics_scratch[OPTICS_CPU_SCRATCH_SLOTS];
static size_t g_optics_scratch_total_cap = 0u;

static void *optics_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= OPTICS_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_optics_scratch_lock);
        for (uint32_t i = 0u; i < OPTICS_CPU_SCRATCH_SLOTS; i++) {
            if (!g_optics_scratch[i].in_use &&
                g_optics_scratch[i].cap >= bytes) {
                g_optics_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_optics_scratch[i].ptr;
                pthread_mutex_unlock(&g_optics_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < OPTICS_CPU_SCRATCH_SLOTS; i++) {
            if (!g_optics_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_optics_scratch[i].cap;
                if (g_optics_scratch_total_cap - cur_cap + new_cap <=
                    OPTICS_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_optics_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_optics_scratch_lock);
                        return NULL;
                    }
                    g_optics_scratch_total_cap =
                        g_optics_scratch_total_cap - cur_cap + new_cap;
                    g_optics_scratch[i].ptr = np;
                    g_optics_scratch[i].cap = new_cap;
                    g_optics_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_optics_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_optics_scratch_lock);
    }
    return malloc(bytes);
}

static void optics_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_optics_scratch_lock);
        g_optics_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_optics_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_optics_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_optics_scratch_lock);
    for (uint32_t i = 0u; i < OPTICS_CPU_SCRATCH_SLOTS; i++) {
        free(g_optics_scratch[i].ptr);
        g_optics_scratch[i].ptr = NULL;
        g_optics_scratch[i].cap = 0u;
        g_optics_scratch[i].in_use = 0;
    }
    g_optics_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_optics_scratch_lock);
}

// ---------------------------------------------------------------------------
// Utility Helpers, Error Merging & Pure Validators
// ---------------------------------------------------------------------------

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptr_ranges_overlap(const void *a, size_t na, const void *b,
                                     size_t nb)
{
    if (a == NULL || b == NULL || na == 0u || nb == 0u) return 0;
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) return (size_t)(ub - ua) < na;
    return (size_t)(ua - ub) < nb;
}

static inline int merge_err_code(int cur, int add)
{
    if (cur == 1 || add == 1) return 1; // BM_ERR_NONFINITE wins
    if (cur == 2 || add == 2) return 2; // BM_ERR_RANGE
    return 0;
}

static inline bm_status err_code_to_status(int e)
{
    if (e == 1) return BM_ERR_NONFINITE;
    if (e == 2) return BM_ERR_RANGE;
    return BM_OK;
}

static inline float safe_hypot2_f32(float a, float b)
{
    float aa = fabsf(a), ab = fabsf(b);
    float mx = aa > ab ? aa : ab;
    if (mx == 0.0f) return 0.0f;
    float ra = aa / mx, rb = ab / mx;
    return mx * sqrtf(fmaf(ra, ra, rb * rb));
}

static inline float safe_hypot3_f32(float a, float b, float c)
{
    float aa = fabsf(a), ab = fabsf(b), ac = fabsf(c);
    float mx = aa > ab ? aa : ab;
    if (ac > mx) mx = ac;
    if (mx == 0.0f) return 0.0f;
    float ra = aa / mx, rb = ab / mx, rc = ac / mx;
    return mx * sqrtf(fmaf(ra, ra, fmaf(rb, rb, rc * rc)));
}

static int check_finite_f32_slice(const float *p, size_t n)
{
    size_t i = 0u;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(p + i));
        uint32x4_t bad = vceqq_u32(vandq_u32(u, exp_m), exp_m);
        if (vmaxvq_u32(bad) != 0u) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(p[i])) return 0;
    }
    return 1;
}

// Returns 0 = OK, 1 = NONFINITE, 2 = RANGE (negative value).
// Always scans to end on RANGE so a later NONFINITE wins.
static int check_nonneg_f32_slice(const float *p, size_t n)
{
    int err = 0;
    size_t i = 0u;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v = vld1q_f32(p + i);
        uint32x4_t u = vreinterpretq_u32_f32(v);
        if (vmaxvq_u32(vceqq_u32(vandq_u32(u, exp_m), exp_m)) != 0u) {
            return 1;
        }
        if (err == 0 && vmaxvq_u32(vcltq_f32(v, zero)) != 0u) {
            err = 2;
        }
    }
    for (; i < n; i++) {
        float v = p[i];
        if (!isfinite(v)) return 1;
        if (err == 0 && v < 0.0f) err = 2;
    }
    return err;
}

static uint32_t gcd_u32(uint32_t a, uint32_t b)
{
    while (b != 0u) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

__attribute__((visibility("hidden"))) uint32_t
bm_optics_epie_shuffle_stride(uint32_t n_pos)
{
    if (n_pos <= 2u) return 1u;
    uint32_t s = n_pos / 3u + 1u;
    if ((s & 1u) == 0u) s++;
    while (s < n_pos && gcd_u32(s, n_pos) != 1u) s += 2u;
    if (s >= n_pos) {
        s = 1u;
        while (s < n_pos && gcd_u32(s, n_pos) != 1u) s++;
    }
    return s;
}

bm_status bm_optics_params_check(const bm_optics_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_OPTICS_MAX_THREADS) return BM_ERR_ARG;
    if (params->flags != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_optics_propagate_desc_check(const bm_optics_propagate_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_OPTICS_MAX_BATCH) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->ny) || desc->ny < BM_OPTICS_MIN_FFT ||
        desc->ny > BM_OPTICS_MAX_FFT_2D || !is_pow2_u32(desc->nx) ||
        desc->nx < BM_OPTICS_MIN_FFT || desc->nx > BM_OPTICS_MAX_FFT_2D) {
        return BM_ERR_ARG;
    }
    if (desc->method != BM_OPTICS_PROP_ASM &&
        desc->method != BM_OPTICS_PROP_FRESNEL_TF &&
        desc->method != BM_OPTICS_PROP_FRESNEL_SINGLE) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_OPTICS_PROP_NO_BANDLIMIT) != 0u) return BM_ERR_ARG;
    if ((desc->flags & BM_OPTICS_PROP_NO_BANDLIMIT) != 0u &&
        desc->method != BM_OPTICS_PROP_ASM) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->dx) || desc->dx <= 0.0f || !isfinite(desc->dy) ||
        desc->dy <= 0.0f || !isfinite(desc->lambda) || desc->lambda <= 0.0f ||
        !isfinite(desc->z)) {
        return BM_ERR_ARG;
    }
    if (desc->method == BM_OPTICS_PROP_FRESNEL_SINGLE && desc->z == 0.0f) {
        return BM_ERR_ARG;
    }
    const double lx = (double)desc->nx * (double)desc->dx;
    const double ly = (double)desc->ny * (double)desc->dy;
    const double darea = (double)desc->dx * (double)desc->dy;
    const double inv_lam = 1.0 / (double)desc->lambda;
    const float inv_lam_f = 1.0f / desc->lambda;
    const float dfx_f = 1.0f / ((float)desc->nx * desc->dx);
    const float dfy_f = 1.0f / ((float)desc->ny * desc->dy);
    if (!isfinite(lx) || lx <= 0.0 || !isfinite(ly) || ly <= 0.0 ||
        !isfinite(darea) || darea <= 0.0 || !isfinite(inv_lam) ||
        !isfinite(inv_lam * inv_lam) || !isfinite(inv_lam_f) ||
        !isfinite(inv_lam_f * inv_lam_f) || !isfinite(dfx_f) ||
        !isfinite(dfy_f)) {
        return BM_ERR_RANGE;
    }
    if (desc->method == BM_OPTICS_PROP_FRESNEL_SINGLE) {
        const double lam_z = (double)desc->lambda * (double)desc->z;
        const double dxp = fabs(lam_z) / lx;
        const double dyp = fabs(lam_z) / ly;
        if (!isfinite(lam_z) || lam_z == 0.0 || !isfinite(1.0 / lam_z) ||
            !isfinite(dxp) || dxp <= 0.0 || !isfinite(dyp) || dyp <= 0.0 ||
            !isfinite((float)(darea / lam_z))) {
            return BM_ERR_RANGE;
        }
    }
    size_t hw = 0u, tot = 0u, bytes = 0u;
    if (mul_ovf_sz(desc->ny, desc->nx, &hw) ||
        mul_ovf_sz(desc->batch, hw, &tot) ||
        mul_ovf_sz(tot, 2u * sizeof(float), &bytes) ||
        bytes > OPTICS_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_optics_phase_retrieve_desc_check(
    const bm_optics_phase_retrieve_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_OPTICS_MAX_BATCH) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->ny) || desc->ny < BM_OPTICS_MIN_FFT ||
        desc->ny > BM_OPTICS_MAX_FFT_2D || !is_pow2_u32(desc->nx) ||
        desc->nx < BM_OPTICS_MIN_FFT || desc->nx > BM_OPTICS_MAX_FFT_2D) {
        return BM_ERR_ARG;
    }
    if (desc->n_iters == 0u || desc->n_iters > BM_OPTICS_MAX_ITERS) {
        return BM_ERR_ARG;
    }
    if (desc->method != BM_OPTICS_PR_GS && desc->method != BM_OPTICS_PR_HIO &&
        desc->method != BM_OPTICS_PR_WIRTINGER) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_OPTICS_PR_REAL_NONNEG | BM_OPTICS_PR_FRESNEL;
    if ((desc->flags & ~allowed) != 0u) return BM_ERR_ARG;
    if (desc->method == BM_OPTICS_PR_GS &&
        (desc->flags & BM_OPTICS_PR_REAL_NONNEG) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->beta) || desc->beta < 0.0f || desc->beta > 2.0f) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & BM_OPTICS_PR_FRESNEL) != 0u) {
        if (!isfinite(desc->dx) || desc->dx <= 0.0f || !isfinite(desc->dy) ||
            desc->dy <= 0.0f || !isfinite(desc->lambda) ||
            desc->lambda <= 0.0f || !isfinite(desc->z)) {
            return BM_ERR_ARG;
        }
        const double lx = (double)desc->nx * (double)desc->dx;
        const double ly = (double)desc->ny * (double)desc->dy;
        if (!isfinite(lx) || lx <= 0.0 || !isfinite(ly) || ly <= 0.0) {
            return BM_ERR_RANGE;
        }
    } else {
        if (!isfinite(desc->dx) || desc->dx < 0.0f || !isfinite(desc->dy) ||
            desc->dy < 0.0f || !isfinite(desc->lambda) || desc->lambda < 0.0f ||
            !isfinite(desc->z)) {
            return BM_ERR_ARG;
        }
    }
    size_t hw = 0u, tot = 0u, bytes = 0u;
    if (mul_ovf_sz(desc->ny, desc->nx, &hw) ||
        mul_ovf_sz(desc->batch, hw, &tot) ||
        mul_ovf_sz(tot, 2u * sizeof(float), &bytes) ||
        bytes > OPTICS_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_optics_epie_desc_check(const bm_optics_epie_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (!is_pow2_u32(desc->probe_ny) || desc->probe_ny < BM_OPTICS_MIN_FFT ||
        desc->probe_ny > BM_OPTICS_MAX_EPIE_PROBE ||
        !is_pow2_u32(desc->probe_nx) || desc->probe_nx < BM_OPTICS_MIN_FFT ||
        desc->probe_nx > BM_OPTICS_MAX_EPIE_PROBE) {
        return BM_ERR_ARG;
    }
    if (desc->obj_ny < desc->probe_ny || desc->obj_ny > BM_OPTICS_MAX_EPIE_OBJ ||
        desc->obj_nx < desc->probe_nx || desc->obj_nx > BM_OPTICS_MAX_EPIE_OBJ) {
        return BM_ERR_ARG;
    }
    if (desc->n_pos == 0u || desc->n_pos > BM_OPTICS_MAX_POSITIONS) {
        return BM_ERR_ARG;
    }
    if (desc->n_epochs == 0u || desc->n_epochs > BM_OPTICS_MAX_EPOCHS) {
        return BM_ERR_ARG;
    }
    if (desc->mini_batch > desc->n_pos) return BM_ERR_ARG;
    const uint32_t allowed =
        BM_OPTICS_EPIE_NO_PROBE_UPDATE | BM_OPTICS_EPIE_SHUFFLE;
    if ((desc->flags & ~allowed) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->alpha) || desc->alpha < 0.0f || desc->alpha > 2.0f ||
        !isfinite(desc->beta) || desc->beta < 0.0f || desc->beta > 2.0f ||
        !isfinite(desc->reg_obj) || desc->reg_obj < 0.0f ||
        desc->reg_obj > 1.0f || !isfinite(desc->reg_probe) ||
        desc->reg_probe < 0.0f || desc->reg_probe > 1.0f ||
        !isfinite(desc->eps) || desc->eps < 0.0f) {
        return BM_ERR_ARG;
    }
    size_t phw = 0u, diff_tot = 0u, diff_bytes = 0u;
    size_t ohw = 0u, obj_bytes = 0u;
    if (mul_ovf_sz(desc->probe_ny, desc->probe_nx, &phw) ||
        mul_ovf_sz(desc->n_pos, phw, &diff_tot) ||
        mul_ovf_sz(diff_tot, sizeof(float), &diff_bytes) ||
        diff_bytes > OPTICS_MAX_BYTES ||
        mul_ovf_sz(desc->obj_ny, desc->obj_nx, &ohw) ||
        mul_ovf_sz(ohw, 2u * sizeof(float), &obj_bytes) ||
        obj_bytes > OPTICS_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_optics_surface_check(const bm_optics_surface *surf)
{
    if (surf == NULL) return BM_ERR_ARG;
    if (!isfinite(surf->curvature) || !isfinite(surf->conic) ||
        !isfinite(surf->a4) || !isfinite(surf->a6) || !isfinite(surf->a8) ||
        !isfinite(surf->a10) || !isfinite(surf->thickness) ||
        !isfinite(surf->n_after) || !isfinite(surf->semi_ap) ||
        !isfinite(surf->pad0)) {
        return BM_ERR_NONFINITE;
    }
    if (surf->type > BM_OPTICS_SURF_STOP || surf->flags != 0u ||
        surf->n_after <= 0.0f || surf->semi_ap < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_optics_raytrace_desc_check(const bm_optics_raytrace_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->n_rays == 0u || desc->n_rays > BM_OPTICS_MAX_RAYS) {
        return BM_ERR_ARG;
    }
    if (desc->n_surfaces == 0u || desc->n_surfaces > BM_OPTICS_MAX_SURFACES) {
        return BM_ERR_ARG;
    }
    if (desc->chief_ray_idx != BM_OPTICS_CHIEF_NONE &&
        desc->chief_ray_idx >= desc->n_rays) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->n_init) || desc->n_init <= 0.0f) return BM_ERR_ARG;
    if (!isfinite(desc->lambda) || desc->lambda < 0.0f) return BM_ERR_ARG;
    if (desc->lambda > 0.0f && !isfinite(1.0f / desc->lambda)) {
        return BM_ERR_RANGE;
    }
    if (desc->flags != 0u) return BM_ERR_ARG;
    size_t out_bytes = 0u;
    if (mul_ovf_sz(desc->n_rays, 8u * sizeof(float), &out_bytes) ||
        out_bytes > OPTICS_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_optics_zernike_desc_check(const bm_optics_zernike_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_OPTICS_MAX_BATCH) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->ny) || desc->ny < BM_OPTICS_MIN_FFT ||
        desc->ny > BM_OPTICS_MAX_FFT_2D || !is_pow2_u32(desc->nx) ||
        desc->nx < BM_OPTICS_MIN_FFT || desc->nx > BM_OPTICS_MAX_FFT_2D) {
        return BM_ERR_ARG;
    }
    if (desc->n_modes == 0u || desc->n_modes > BM_OPTICS_MAX_ZERNIKE) {
        return BM_ERR_ARG;
    }
    if (desc->mode != BM_OPTICS_ZERNIKE_SYNTH_PSF &&
        desc->mode != BM_OPTICS_ZERNIKE_FIT &&
        desc->mode != BM_OPTICS_ZERNIKE_SYNTH_ONLY) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->pupil_radius) || desc->pupil_radius < 0.0f ||
        desc->pupil_radius > 1.0f) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_OPTICS_ZERNIKE_UNCENTERED_PSF) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->mode == BM_OPTICS_ZERNIKE_SYNTH_ONLY && desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    size_t hw = 0u, tot = 0u, bytes = 0u;
    if (mul_ovf_sz(desc->ny, desc->nx, &hw) ||
        mul_ovf_sz(desc->batch, hw, &tot) ||
        mul_ovf_sz(tot, sizeof(float), &bytes) || bytes > OPTICS_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Immutable Precomputed Stockham Twiddle Table (M = 4 .. 2048)
// ---------------------------------------------------------------------------

// Sum_{p=2..11} 2^p = 4092
#define OPT_TW_C2C_TOTAL 4092u

static pthread_once_t g_opt_tw_once = PTHREAD_ONCE_INIT;
static uint32_t g_opt_tw_off[12];
static float g_opt_tw_re[OPT_TW_C2C_TOTAL];
static float g_opt_tw_im[OPT_TW_C2C_TOTAL];

static void init_opt_twiddles(void)
{
    uint32_t off = 0u;
    for (uint32_t p = 2u; p <= 11u; p++) {
        uint32_t m = 1u << p;
        g_opt_tw_off[p] = off;
        for (uint32_t k = 0u; k < m; k++) {
            double ang = -OPTICS_TWO_PI * (double)k / (double)m;
            g_opt_tw_re[off + k] = (float)cos(ang);
            g_opt_tw_im[off + k] = (float)sin(ang);
        }
        off += m;
    }
}

static inline void ensure_opt_twiddles(void)
{
    pthread_once(&g_opt_tw_once, init_opt_twiddles);
}

// ---------------------------------------------------------------------------
// Immutable Noll Zernike Table (J = 1 .. 66, n = 0 .. 10) & Kintner Constants
// ---------------------------------------------------------------------------

typedef struct noll_entry {
    uint32_t n;
    int32_t m;
    uint32_t abs_m;
    uint32_t is_sin;
    double norm_d;
    float norm_f;
} noll_entry;

static pthread_once_t g_noll_once = PTHREAD_ONCE_INIT;
static noll_entry g_noll[BM_OPTICS_MAX_ZERNIKE + 1u]; // 1-based [1..66]
// For each azimuthal order m in [0..10] and k = (n - m) / 2 in [0..5]:
// mode_cos[m][k] = 0-based Noll index (or -1), mode_sin[m][k] = 0-based (or -1)
static int32_t g_noll_cos[11][6];
static int32_t g_noll_sin[11][6];
static float g_kint_k1_f[11][6];
static float g_kint_k2_f[11][6];
static float g_kint_k3_f[11][6];
static double g_kint_k1_d[11][6];
static double g_kint_k2_d[11][6];
static double g_kint_k3_d[11][6];

static void init_noll_table(void)
{
    for (uint32_t m = 0u; m <= 10u; m++) {
        for (uint32_t k = 0u; k < 6u; k++) {
            g_noll_cos[m][k] = -1;
            g_noll_sin[m][k] = -1;
            g_kint_k1_f[m][k] = 0.0f;
            g_kint_k2_f[m][k] = 0.0f;
            g_kint_k3_f[m][k] = 0.0f;
            g_kint_k1_d[m][k] = 0.0;
            g_kint_k2_d[m][k] = 0.0;
            g_kint_k3_d[m][k] = 0.0;
            uint32_t n = m + 2u * k;
            if (k >= 2u && n <= 10u) {
                double nd = (double)n;
                double md = (double)m;
                double den = (nd - 2.0) * (nd + md) * (nd - md);
                double k1 = (4.0 * nd * (nd - 1.0) * (nd - 2.0)) / den;
                double k2 =
                    (-2.0 * (nd - 1.0) * (nd * (nd - 2.0) + md * md)) / den;
                double k3 = (-nd * (nd + md - 2.0) * (nd - md - 2.0)) / den;
                g_kint_k1_d[m][k] = k1;
                g_kint_k2_d[m][k] = k2;
                g_kint_k3_d[m][k] = k3;
                g_kint_k1_f[m][k] = (float)k1;
                g_kint_k2_f[m][k] = (float)k2;
                g_kint_k3_f[m][k] = (float)k3;
            }
        }
    }
    uint32_t j = 1u;
    for (uint32_t n = 0u; n <= 10u; n++) {
        for (uint32_t m = (n & 1u); m <= n; m += 2u) {
            uint32_t k = (n - m) >> 1u;
            if (m == 0u) {
                double norm = sqrt((double)(n + 1u));
                g_noll[j].n = n;
                g_noll[j].m = 0;
                g_noll[j].abs_m = 0u;
                g_noll[j].is_sin = 0u;
                g_noll[j].norm_d = norm;
                g_noll[j].norm_f = (float)norm;
                g_noll_cos[0u][k] = (int32_t)(j - 1u);
                j++;
            } else {
                double norm = sqrt(2.0 * (double)(n + 1u));
                for (uint32_t t = 0u; t < 2u; t++) {
                    uint32_t is_sin = (j & 1u);
                    g_noll[j].n = n;
                    g_noll[j].m = is_sin ? -(int32_t)m : (int32_t)m;
                    g_noll[j].abs_m = m;
                    g_noll[j].is_sin = is_sin;
                    g_noll[j].norm_d = norm;
                    g_noll[j].norm_f = (float)norm;
                    if (is_sin) {
                        g_noll_sin[m][k] = (int32_t)(j - 1u);
                    } else {
                        g_noll_cos[m][k] = (int32_t)(j - 1u);
                    }
                    j++;
                }
            }
        }
    }
}

static inline void ensure_noll_table(void)
{
    pthread_once(&g_noll_once, init_noll_table);
}

bm_status bm_optics_noll_to_nm(uint32_t j, uint32_t *n_out, int32_t *m_out)
{
    if (j == 0u || j > BM_OPTICS_MAX_ZERNIKE || n_out == NULL ||
        m_out == NULL) {
        return BM_ERR_ARG;
    }
    ensure_noll_table();
    *n_out = g_noll[j].n;
    *m_out = g_noll[j].m;
    return BM_OK;
}

double bm_optics_zernike_eval_f64(uint32_t j, double x, double y)
{
    if (j == 0u || j > BM_OPTICS_MAX_ZERNIKE || !isfinite(x) || !isfinite(y)) {
        return 0.0;
    }
    const double r2 = x * x + y * y;
    if (r2 > 1.0) return 0.0;
    ensure_noll_table();
    const noll_entry *e = &g_noll[j];
    const uint32_t m = e->abs_m;
    const uint32_t k_tgt = (e->n - m) >> 1u;

    double cm = 1.0, sm = 0.0;
    for (uint32_t q = 0u; q < m; q++) {
        double nc = x * cm - y * sm;
        double ns = y * cm + x * sm;
        cm = nc;
        sm = ns;
    }
    double p0 = 1.0;
    double p1 = (double)(m + 2u) * r2 - (double)(m + 1u);
    double pk = (k_tgt == 0u) ? p0 : p1;
    for (uint32_t k = 2u; k <= k_tgt; k++) {
        pk = (g_kint_k1_d[m][k] * r2 + g_kint_k2_d[m][k]) * p1 +
             g_kint_k3_d[m][k] * p0;
        p0 = p1;
        p1 = pk;
    }
    const double ang = e->is_sin ? sm : cm;
    return e->norm_d * pk * ang;
}

float bm_optics_zernike_eval_f32(uint32_t j, float x, float y)
{
    return (float)bm_optics_zernike_eval_f64(j, (double)x, (double)y);
}

// Evaluates all modes Z_0 .. Z_{J-1} at (x, y) (r2 <= 1) in float32 using
// Kintner polynomial recurrence with zero trig or sqrt.
static void zernike_eval_all_f32(uint32_t n_modes, float x, float y,
                                 float *z_out)
{
    const float r2 = fmaf(x, x, y * y);
    const uint32_t n_max = g_noll[n_modes].n;
    float cm = 1.0f, sm = 0.0f;
    for (uint32_t m = 0u; m <= n_max; m++) {
        const uint32_t k_max = (n_max - m) >> 1u;
        float p0 = 1.0f;
        float p1 = fmaf((float)(m + 2u), r2, -(float)(m + 1u));
        for (uint32_t k = 0u; k <= k_max; k++) {
            float pk;
            if (k == 0u) {
                pk = p0;
            } else if (k == 1u) {
                pk = p1;
            } else {
                pk = fmaf(fmaf(g_kint_k1_f[m][k], r2, g_kint_k2_f[m][k]), p1,
                          g_kint_k3_f[m][k] * p0);
                p0 = p1;
                p1 = pk;
            }
            int32_t ic = g_noll_cos[m][k];
            if (ic >= 0 && (uint32_t)ic < n_modes) {
                z_out[ic] = g_noll[ic + 1].norm_f * pk * cm;
            }
            int32_t is = g_noll_sin[m][k];
            if (is >= 0 && (uint32_t)is < n_modes) {
                z_out[is] = g_noll[is + 1].norm_f * pk * sm;
            }
        }
        float nc = fmaf(x, cm, -y * sm);
        float ns = fmaf(y, cm, x * sm);
        cm = nc;
        sm = ns;
    }
}

// 4-wide NEON Zernike wavefront synthesis W(x, y) = sum_{j=0..J-1} c[j] Z_j(x,y)
// for 4 pixels simultaneously (x, y are 4-element vectors; scaled coeffs
// sc[j] = coeffs[j] * norm[j+1]).
static inline float32x4_t zernike_synth_4x_neon(uint32_t n_modes,
                                                uint32_t n_max,
                                                const float *sc,
                                                float32x4_t xv, float32x4_t yv)
{
    const float32x4_t r2 = vfmaq_f32(vmulq_f32(xv, xv), yv, yv);
    float32x4_t acc = vdupq_n_f32(0.0f);
    float32x4_t cm = vdupq_n_f32(1.0f);
    float32x4_t sm = vdupq_n_f32(0.0f);
    for (uint32_t m = 0u; m <= n_max; m++) {
        const uint32_t k_max = (n_max - m) >> 1u;
        float32x4_t p0 = vdupq_n_f32(1.0f);
        float32x4_t p1 =
            vfmaq_n_f32(vdupq_n_f32(-(float)(m + 1u)), r2, (float)(m + 2u));
        float32x4_t rc = vdupq_n_f32(0.0f);
        float32x4_t rs = vdupq_n_f32(0.0f);
        for (uint32_t k = 0u; k <= k_max; k++) {
            float32x4_t pk;
            if (k == 0u) {
                pk = p0;
            } else if (k == 1u) {
                pk = p1;
            } else {
                float32x4_t a =
                    vfmaq_n_f32(vdupq_n_f32(g_kint_k2_f[m][k]), r2,
                                g_kint_k1_f[m][k]);
                pk = vfmaq_n_f32(vmulq_f32(a, p1), p0, g_kint_k3_f[m][k]);
                p0 = p1;
                p1 = pk;
            }
            int32_t ic = g_noll_cos[m][k];
            if (ic >= 0 && (uint32_t)ic < n_modes) {
                rc = vfmaq_n_f32(rc, pk, sc[ic]);
            }
            int32_t is = g_noll_sin[m][k];
            if (is >= 0 && (uint32_t)is < n_modes) {
                rs = vfmaq_n_f32(rs, pk, sc[is]);
            }
        }
        acc = vfmaq_f32(acc, rc, cm);
        if (m > 0u) acc = vfmaq_f32(acc, rs, sm);
        float32x4_t nc = vfmsq_f32(vmulq_f32(xv, cm), yv, sm);
        float32x4_t ns = vfmaq_f32(vmulq_f32(yv, cm), xv, sm);
        cm = nc;
        sm = ns;
    }
    return acc;
}

// ---------------------------------------------------------------------------
// 4-Wide NEON Split-Complex Stockham C2C FFT (M = 16 .. 2048)
// ---------------------------------------------------------------------------

static int fft_c2c_4x_neon(float *ar, float *ai, float *br, float *bi,
                           uint32_t m, int inv)
{
    const uint32_t p = (uint32_t)__builtin_ctz(m);
    const float *twr = g_opt_tw_re + g_opt_tw_off[p];
    const float *twi = g_opt_tw_im + g_opt_tw_off[p];
    const float sgn = inv ? -1.0f : 1.0f;
    const uint32_t mask = m - 1u;

    float *sr = ar, *si = ai, *dr = br, *di = bi;
    uint32_t cur_m = 1u;
    uint32_t cur_s = m;
    int parity = 0;

    while (cur_s >= 4u) {
        const uint32_t s4 = cur_s >> 2u;
        const uint32_t om = cur_m << 2u;
        for (uint32_t j = 0u; j < s4; j++) {
            const uint32_t i0 = (j + 0u * s4) * cur_m;
            const uint32_t i1 = (j + 1u * s4) * cur_m;
            const uint32_t i2 = (j + 2u * s4) * cur_m;
            const uint32_t i3 = (j + 3u * s4) * cur_m;
            const uint32_t ob = j * om;
            for (uint32_t k = 0u; k < cur_m; k++) {
                float32x4_t x0r = vld1q_f32(sr + (i0 + k) * 4u);
                float32x4_t x0i = vld1q_f32(si + (i0 + k) * 4u);
                float32x4_t x1r = vld1q_f32(sr + (i1 + k) * 4u);
                float32x4_t x1i = vld1q_f32(si + (i1 + k) * 4u);
                float32x4_t x2r = vld1q_f32(sr + (i2 + k) * 4u);
                float32x4_t x2i = vld1q_f32(si + (i2 + k) * 4u);
                float32x4_t x3r = vld1q_f32(sr + (i3 + k) * 4u);
                float32x4_t x3i = vld1q_f32(si + (i3 + k) * 4u);
                if (cur_m > 1u && k > 0u) {
                    uint32_t step = k * s4;
                    uint32_t t1 = step & mask;
                    uint32_t t2 = (2u * step) & mask;
                    uint32_t t3 = (3u * step) & mask;
                    float w1r = twr[t1], w1i = sgn * twi[t1];
                    float w2r = twr[t2], w2i = sgn * twi[t2];
                    float w3r = twr[t3], w3i = sgn * twi[t3];
                    float32x4_t tr, ti;
                    tr = vfmsq_n_f32(vmulq_n_f32(x1r, w1r), x1i, w1i);
                    ti = vfmaq_n_f32(vmulq_n_f32(x1r, w1i), x1i, w1r);
                    x1r = tr;
                    x1i = ti;
                    tr = vfmsq_n_f32(vmulq_n_f32(x2r, w2r), x2i, w2i);
                    ti = vfmaq_n_f32(vmulq_n_f32(x2r, w2i), x2i, w2r);
                    x2r = tr;
                    x2i = ti;
                    tr = vfmsq_n_f32(vmulq_n_f32(x3r, w3r), x3i, w3i);
                    ti = vfmaq_n_f32(vmulq_n_f32(x3r, w3i), x3i, w3r);
                    x3r = tr;
                    x3i = ti;
                }
                float32x4_t a0r = vaddq_f32(x0r, x2r);
                float32x4_t a0i = vaddq_f32(x0i, x2i);
                float32x4_t a1r = vsubq_f32(x0r, x2r);
                float32x4_t a1i = vsubq_f32(x0i, x2i);
                float32x4_t a2r = vaddq_f32(x1r, x3r);
                float32x4_t a2i = vaddq_f32(x1i, x3i);
                float32x4_t a3r = vsubq_f32(x1r, x3r);
                float32x4_t a3i = vsubq_f32(x1i, x3i);
                vst1q_f32(dr + (ob + k) * 4u, vaddq_f32(a0r, a2r));
                vst1q_f32(di + (ob + k) * 4u, vaddq_f32(a0i, a2i));
                vst1q_f32(dr + (ob + 2u * cur_m + k) * 4u,
                          vsubq_f32(a0r, a2r));
                vst1q_f32(di + (ob + 2u * cur_m + k) * 4u,
                          vsubq_f32(a0i, a2i));
                if (!inv) {
                    vst1q_f32(dr + (ob + cur_m + k) * 4u, vaddq_f32(a1r, a3i));
                    vst1q_f32(di + (ob + cur_m + k) * 4u, vsubq_f32(a1i, a3r));
                    vst1q_f32(dr + (ob + 3u * cur_m + k) * 4u,
                              vsubq_f32(a1r, a3i));
                    vst1q_f32(di + (ob + 3u * cur_m + k) * 4u,
                              vaddq_f32(a1i, a3r));
                } else {
                    vst1q_f32(dr + (ob + cur_m + k) * 4u, vsubq_f32(a1r, a3i));
                    vst1q_f32(di + (ob + cur_m + k) * 4u, vaddq_f32(a1i, a3r));
                    vst1q_f32(dr + (ob + 3u * cur_m + k) * 4u,
                              vaddq_f32(a1r, a3i));
                    vst1q_f32(di + (ob + 3u * cur_m + k) * 4u,
                              vsubq_f32(a1i, a3r));
                }
            }
        }
        cur_m = om;
        cur_s = s4;
        float *tr = sr;
        sr = dr;
        dr = tr;
        float *ti = si;
        si = di;
        di = ti;
        parity ^= 1;
    }

    if (cur_s == 2u) {
        const uint32_t half = cur_m;
        for (uint32_t k = 0u; k < half; k++) {
            float32x4_t x0r = vld1q_f32(sr + k * 4u);
            float32x4_t x0i = vld1q_f32(si + k * 4u);
            float32x4_t x1r = vld1q_f32(sr + (half + k) * 4u);
            float32x4_t x1i = vld1q_f32(si + (half + k) * 4u);
            if (k > 0u) {
                float wr = twr[k], wi = sgn * twi[k];
                float32x4_t tr = vfmsq_n_f32(vmulq_n_f32(x1r, wr), x1i, wi);
                float32x4_t ti = vfmaq_n_f32(vmulq_n_f32(x1r, wi), x1i, wr);
                x1r = tr;
                x1i = ti;
            }
            vst1q_f32(dr + k * 4u, vaddq_f32(x0r, x1r));
            vst1q_f32(di + k * 4u, vaddq_f32(x0i, x1i));
            vst1q_f32(dr + (half + k) * 4u, vsubq_f32(x0r, x1r));
            vst1q_f32(di + (half + k) * 4u, vsubq_f32(x0i, x1i));
        }
        parity ^= 1;
    }
    return parity;
}

// Exact (< 0.5 ULP) 4-wide NEON cos(2*pi*cyc) and sin(2*pi*cyc).
static inline void sincos_cycles_4x_neon(float32x4_t cyc, float32x4_t *co,
                                         float32x4_t *so)
{
    const float32x4_t f = vsubq_f32(cyc, vrndnq_f32(cyc));
    const float32x4_t q = vrndnq_f32(vmulq_n_f32(f, 4.0f));
    const float32x4_t r =
        vmulq_n_f32(vfmsq_n_f32(f, q, 0.25f), (float)OPTICS_TWO_PI);
    const float32x4_t r2 = vmulq_f32(r, r);

    // Degree-9 Taylor/minimax for sin(r) and degree-8 for cos(r) on [-pi/4, pi/4]
    float32x4_t sp = vdupq_n_f32(2.755731922e-6f);
    sp = vfmaq_f32(vdupq_n_f32(-1.984126984e-4f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(8.333333333e-3f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.666666667e-1f), sp, r2);
    const float32x4_t s = vfmaq_f32(r, vmulq_f32(r, r2), sp);

    float32x4_t cp = vdupq_n_f32(2.480158730e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.388888889e-3f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(4.166666667e-2f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(-0.5f), cp, r2);
    const float32x4_t c = vfmaq_f32(vdupq_n_f32(1.0f), r2, cp);

    const int32x4_t qi = vcvtq_s32_f32(q);
    const uint32x4_t swap = vtstq_s32(qi, vdupq_n_s32(1));
    const uint32x4_t s_neg = vtstq_s32(qi, vdupq_n_s32(2));
    const uint32x4_t c_neg =
        vtstq_s32(vaddq_s32(qi, vdupq_n_s32(1)), vdupq_n_s32(2));
    const uint32x4_t sign_bit = vdupq_n_u32(0x80000000u);

    const float32x4_t s_raw = vbslq_f32(swap, c, s);
    const float32x4_t c_raw = vbslq_f32(swap, s, c);
    *so = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(s_raw), vandq_u32(s_neg, sign_bit)));
    *co = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(c_raw), vandq_u32(c_neg, sign_bit)));
}

// 4-row in-place row FFT on split-complex plane rows [y0, y1) (multiples of 4).
// ws needs 16 * nx floats.
static void fft2d_rows_4x_range(float *re, float *im, uint32_t y0, uint32_t y1,
                                uint32_t nx, int inv, float scale, float *ws)
{
    float *ar = ws;
    float *ai = ws + 4u * nx;
    float *br = ws + 8u * nx;
    float *bi = ws + 12u * nx;
    const float32x4_t vsc = vdupq_n_f32(scale);
    for (uint32_t y = y0; y < y1; y += 4u) {
        float *r0 = re + (size_t)(y + 0u) * nx;
        float *r1 = re + (size_t)(y + 1u) * nx;
        float *r2 = re + (size_t)(y + 2u) * nx;
        float *r3 = re + (size_t)(y + 3u) * nx;
        float *i0 = im + (size_t)(y + 0u) * nx;
        float *i1 = im + (size_t)(y + 1u) * nx;
        float *i2 = im + (size_t)(y + 2u) * nx;
        float *i3 = im + (size_t)(y + 3u) * nx;
        for (uint32_t x = 0u; x < nx; x += 4u) {
            // 4x4 transpose of real and imag into 4-wide row lanes
            float32x4_t vr0 = vld1q_f32(r0 + x);
            float32x4_t vr1 = vld1q_f32(r1 + x);
            float32x4_t vr2 = vld1q_f32(r2 + x);
            float32x4_t vr3 = vld1q_f32(r3 + x);
            float32x4_t tr0 = vtrn1q_f32(vr0, vr1);
            float32x4_t tr1 = vtrn2q_f32(vr0, vr1);
            float32x4_t tr2 = vtrn1q_f32(vr2, vr3);
            float32x4_t tr3 = vtrn2q_f32(vr2, vr3);
            vst1q_f32(ar + (x + 0u) * 4u,
                      vcombine_f32(vget_low_f32(tr0), vget_low_f32(tr2)));
            vst1q_f32(ar + (x + 1u) * 4u,
                      vcombine_f32(vget_low_f32(tr1), vget_low_f32(tr3)));
            vst1q_f32(ar + (x + 2u) * 4u,
                      vcombine_f32(vget_high_f32(tr0), vget_high_f32(tr2)));
            vst1q_f32(ar + (x + 3u) * 4u,
                      vcombine_f32(vget_high_f32(tr1), vget_high_f32(tr3)));

            float32x4_t vi0 = vld1q_f32(i0 + x);
            float32x4_t vi1 = vld1q_f32(i1 + x);
            float32x4_t vi2 = vld1q_f32(i2 + x);
            float32x4_t vi3 = vld1q_f32(i3 + x);
            float32x4_t ti0 = vtrn1q_f32(vi0, vi1);
            float32x4_t ti1 = vtrn2q_f32(vi0, vi1);
            float32x4_t ti2 = vtrn1q_f32(vi2, vi3);
            float32x4_t ti3 = vtrn2q_f32(vi2, vi3);
            vst1q_f32(ai + (x + 0u) * 4u,
                      vcombine_f32(vget_low_f32(ti0), vget_low_f32(ti2)));
            vst1q_f32(ai + (x + 1u) * 4u,
                      vcombine_f32(vget_low_f32(ti1), vget_low_f32(ti3)));
            vst1q_f32(ai + (x + 2u) * 4u,
                      vcombine_f32(vget_high_f32(ti0), vget_high_f32(ti2)));
            vst1q_f32(ai + (x + 3u) * 4u,
                      vcombine_f32(vget_high_f32(ti1), vget_high_f32(ti3)));
        }
        int par = fft_c2c_4x_neon(ar, ai, br, bi, nx, inv);
        const float *sr = par ? br : ar;
        const float *si = par ? bi : ai;
        for (uint32_t x = 0u; x < nx; x += 4u) {
            float32x4_t vr0 = vld1q_f32(sr + (x + 0u) * 4u);
            float32x4_t vr1 = vld1q_f32(sr + (x + 1u) * 4u);
            float32x4_t vr2 = vld1q_f32(sr + (x + 2u) * 4u);
            float32x4_t vr3 = vld1q_f32(sr + (x + 3u) * 4u);
            if (scale != 1.0f) {
                vr0 = vmulq_f32(vr0, vsc);
                vr1 = vmulq_f32(vr1, vsc);
                vr2 = vmulq_f32(vr2, vsc);
                vr3 = vmulq_f32(vr3, vsc);
            }
            float32x4_t tr0 = vtrn1q_f32(vr0, vr1);
            float32x4_t tr1 = vtrn2q_f32(vr0, vr1);
            float32x4_t tr2 = vtrn1q_f32(vr2, vr3);
            float32x4_t tr3 = vtrn2q_f32(vr2, vr3);
            vst1q_f32(r0 + x, vcombine_f32(vget_low_f32(tr0), vget_low_f32(tr2)));
            vst1q_f32(r1 + x, vcombine_f32(vget_low_f32(tr1), vget_low_f32(tr3)));
            vst1q_f32(r2 + x, vcombine_f32(vget_high_f32(tr0), vget_high_f32(tr2)));
            vst1q_f32(r3 + x, vcombine_f32(vget_high_f32(tr1), vget_high_f32(tr3)));

            float32x4_t vi0 = vld1q_f32(si + (x + 0u) * 4u);
            float32x4_t vi1 = vld1q_f32(si + (x + 1u) * 4u);
            float32x4_t vi2 = vld1q_f32(si + (x + 2u) * 4u);
            float32x4_t vi3 = vld1q_f32(si + (x + 3u) * 4u);
            if (scale != 1.0f) {
                vi0 = vmulq_f32(vi0, vsc);
                vi1 = vmulq_f32(vi1, vsc);
                vi2 = vmulq_f32(vi2, vsc);
                vi3 = vmulq_f32(vi3, vsc);
            }
            float32x4_t ti0 = vtrn1q_f32(vi0, vi1);
            float32x4_t ti1 = vtrn2q_f32(vi0, vi1);
            float32x4_t ti2 = vtrn1q_f32(vi2, vi3);
            float32x4_t ti3 = vtrn2q_f32(vi2, vi3);
            vst1q_f32(i0 + x, vcombine_f32(vget_low_f32(ti0), vget_low_f32(ti2)));
            vst1q_f32(i1 + x, vcombine_f32(vget_low_f32(ti1), vget_low_f32(ti3)));
            vst1q_f32(i2 + x, vcombine_f32(vget_high_f32(ti0), vget_high_f32(ti2)));
            vst1q_f32(i3 + x, vcombine_f32(vget_high_f32(ti1), vget_high_f32(ti3)));
        }
    }
}

static inline void fft2d_rows_4x(float *re, float *im, uint32_t ny, uint32_t nx,
                                 int inv, float scale, float *ws)
{
    fft2d_rows_4x_range(re, im, 0u, ny, nx, inv, scale, ws);
}

// 4-column in-place column FFT on split-complex plane columns [x0, x1).
// ws needs 16 * ny floats.
static void fft2d_cols_4x_range(float *re, float *im, uint32_t ny, uint32_t nx,
                                uint32_t x0, uint32_t x1, int inv, float scale,
                                float *ws)
{
    float *ar = ws;
    float *ai = ws + 4u * ny;
    float *br = ws + 8u * ny;
    float *bi = ws + 12u * ny;
    const float32x4_t vsc = vdupq_n_f32(scale);
    for (uint32_t x = x0; x < x1; x += 4u) {
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t off = (size_t)y * nx + x;
            vst1q_f32(ar + y * 4u, vld1q_f32(re + off));
            vst1q_f32(ai + y * 4u, vld1q_f32(im + off));
        }
        int par = fft_c2c_4x_neon(ar, ai, br, bi, ny, inv);
        const float *sr = par ? br : ar;
        const float *si = par ? bi : ai;
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t off = (size_t)y * nx + x;
            float32x4_t vr = vld1q_f32(sr + y * 4u);
            float32x4_t vi = vld1q_f32(si + y * 4u);
            if (scale != 1.0f) {
                vr = vmulq_f32(vr, vsc);
                vi = vmulq_f32(vi, vsc);
            }
            vst1q_f32(re + off, vr);
            vst1q_f32(im + off, vi);
        }
    }
}

static inline void fft2d_cols_4x(float *re, float *im, uint32_t ny, uint32_t nx,
                                 int inv, float scale, float *ws)
{
    fft2d_cols_4x_range(re, im, ny, nx, 0u, nx, inv, scale, ws);
}

static void deinterleave_cpx(const float *in, float *re, float *im, size_t n)
{
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4x2_t v = vld2q_f32(in + 2u * i);
        vst1q_f32(re + i, v.val[0]);
        vst1q_f32(im + i, v.val[1]);
    }
    for (; i < n; i++) {
        re[i] = in[2u * i];
        im[i] = in[2u * i + 1u];
    }
}

// ---------------------------------------------------------------------------
// Pillar 1: Band-Limited Angular Spectrum & Fresnel Scalar Diffraction
// ---------------------------------------------------------------------------

static void compute_fresnel_chirps(uint32_t n, double d, double lam_z,
                                   int checker, float *cr, float *ci)
{
    const double half = 0.5 * (double)n;
    const double inv_2lam_z = 0.5 / lam_z; // cycles = x^2 / (2 * lam * z)
    for (uint32_t i = 0u; i < n; i++) {
        double x = ((double)i - half) * d;
        double cyc = (x * x) * inv_2lam_z;
        cyc -= rint(cyc);
        double ang = OPTICS_TWO_PI * cyc;
        double sgn = (checker && (i & 1u) != 0u) ? -1.0 : 1.0;
        cr[i] = (float)(sgn * cos(ang));
        ci[i] = (float)(sgn * sin(ang));
    }
}

static void compute_fresnel_tf_axis(uint32_t n, double d, double lam_z,
                                    float *hr, float *hi)
{
    const double inv_l = 1.0 / ((double)n * d);
    const uint32_t nh = n >> 1u;
    for (uint32_t k = 0u; k < n; k++) {
        int32_t ks = (k < nh) ? (int32_t)k : ((int32_t)k - (int32_t)n);
        double f = (double)ks * inv_l;
        double cyc = -0.5 * lam_z * f * f;
        cyc -= rint(cyc);
        double ang = OPTICS_TWO_PI * cyc;
        hr[k] = (float)cos(ang);
        hi[k] = (float)sin(ang);
    }
}

static void prop_asm_cols_4x_range(const bm_optics_propagate_desc *desc,
                                   double lam, double c0, double s0,
                                   float *plane_re, float *plane_im,
                                   uint32_t x0, uint32_t x1, float *ws)
{
    const uint32_t ny = desc->ny, nx = desc->nx;
    const uint32_t nxh = nx >> 1u, nyh = ny >> 1u;
    const double dx = (double)desc->dx, dy = (double)desc->dy;
    const double z = (double)desc->z;
    const double lam_z = lam * z;
    const double lam2 = lam * lam;
    const double inv_lam2 = 1.0 / lam2;
    const double dfx = 1.0 / ((double)nx * dx);
    const double dfy = 1.0 / ((double)ny * dy);
    const double dfx_z = dfx * z;
    const double dfy_z = dfy * z;
    const int use_bl = (desc->flags & BM_OPTICS_PROP_NO_BANDLIMIT) == 0u;
    const double fx_lim2 =
        use_bl ? (inv_lam2 / (4.0 * dfx_z * dfx_z + 1.0)) : inv_lam2;
    const double fy_lim2 =
        use_bl ? (inv_lam2 / (4.0 * dfy_z * dfy_z + 1.0)) : inv_lam2;
    const double fmax2 =
        ((double)nxh * dfx) * ((double)nxh * dfx) +
        ((double)nyh * dfy) * ((double)nyh * dfy);
    const int use_fast_neon =
        (fabs(lam_z) * fmax2 < 128.0 && inv_lam2 <= 1e30 && fmax2 <= 1e30 &&
         lam2 >= 1e-30 && fx_lim2 <= 1e30 && fy_lim2 <= 1e30);

    float *ar = ws;
    float *ai = ws + 4u * ny;
    float *br = ws + 8u * ny;
    float *bi = ws + 12u * ny;

    const float32x4_t vc0 = vdupq_n_f32((float)c0);
    const float32x4_t vs0 = vdupq_n_f32((float)s0);
    const float32x4_t vlam2 = vdupq_n_f32((float)lam2);
    const float32x4_t vneg_lz = vdupq_n_f32((float)(-lam_z));
    const float32x4_t vinv_lam2 = vdupq_n_f32((float)inv_lam2);
    const float32x4_t vfx_lim2 = vdupq_n_f32((float)fx_lim2);
    const float32x4_t vones = vdupq_n_f32(1.0f);
    const float32x4_t vzeros = vdupq_n_f32(0.0f);

    for (uint32_t x = x0; x < x1; x += 4u) {
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t off = (size_t)y * nx + x;
            vst1q_f32(ar + y * 4u, vld1q_f32(plane_re + off));
            vst1q_f32(ai + y * 4u, vld1q_f32(plane_im + off));
        }
        int par = fft_c2c_4x_neon(ar, ai, br, bi, ny, 0);
        float *sr = par ? br : ar;
        float *si = par ? bi : ai;

        if (use_fast_neon) {
            float fx2_a[4];
            for (uint32_t c = 0u; c < 4u; c++) {
                uint32_t p = x + c;
                int32_t ps =
                    (p < nxh) ? (int32_t)p : ((int32_t)p - (int32_t)nx);
                float f = (float)((double)ps * dfx);
                fx2_a[c] = f * f;
            }
            const float32x4_t vfx2 = vld1q_f32(fx2_a);
            const uint32x4_t fx_ok = vcleq_f32(vfx2, vfx_lim2);
            for (uint32_t q = 0u; q < ny; q++) {
                int32_t qs =
                    (q < nyh) ? (int32_t)q : ((int32_t)q - (int32_t)ny);
                double fy = (double)qs * dfy;
                double fy2 = fy * fy;
                if (fy2 > fy_lim2) {
                    vst1q_f32(sr + q * 4u, vzeros);
                    vst1q_f32(si + q * 4u, vzeros);
                    continue;
                }
                const float32x4_t vf2 =
                    vaddq_f32(vfx2, vdupq_n_f32((float)fy2));
                const uint32x4_t ok =
                    vandq_u32(fx_ok, vcleq_f32(vf2, vinv_lam2));
                if (vmaxvq_u32(ok) == 0u) {
                    vst1q_f32(sr + q * 4u, vzeros);
                    vst1q_f32(si + q * 4u, vzeros);
                    continue;
                }
                const float32x4_t vu = vmulq_f32(vlam2, vf2);
                const float32x4_t vs =
                    vsqrtq_f32(vmaxq_f32(vsubq_f32(vones, vu), vzeros));
                const float32x4_t vcyc =
                    vdivq_f32(vmulq_f32(vneg_lz, vf2), vaddq_f32(vones, vs));
                float32x4_t dc, ds;
                sincos_cycles_4x_neon(vcyc, &dc, &ds);
                const float32x4_t hr = vfmsq_f32(vmulq_f32(vc0, dc), vs0, ds);
                const float32x4_t hi = vfmaq_f32(vmulq_f32(vc0, ds), vs0, dc);
                const float32x4_t vr = vld1q_f32(sr + q * 4u);
                const float32x4_t vi = vld1q_f32(si + q * 4u);
                const float32x4_t or_ =
                    vbslq_f32(ok, vfmsq_f32(vmulq_f32(vr, hr), vi, hi), vzeros);
                const float32x4_t oi_ =
                    vbslq_f32(ok, vfmaq_f32(vmulq_f32(vr, hi), vi, hr), vzeros);
                vst1q_f32(sr + q * 4u, or_);
                vst1q_f32(si + q * 4u, oi_);
            }
        } else {
            double fx2[4];
            int fx_ok[4];
            for (uint32_t c = 0u; c < 4u; c++) {
                uint32_t p = x + c;
                int32_t ps =
                    (p < nxh) ? (int32_t)p : ((int32_t)p - (int32_t)nx);
                double f = (double)ps * dfx;
                fx2[c] = f * f;
                fx_ok[c] = (fx2[c] <= fx_lim2) ? 1 : 0;
            }
            for (uint32_t q = 0u; q < ny; q++) {
                int32_t qs =
                    (q < nyh) ? (int32_t)q : ((int32_t)q - (int32_t)ny);
                double fy = (double)qs * dfy;
                double fy2 = fy * fy;
                int fy_ok = (fy2 <= fy_lim2) ? 1 : 0;
                for (uint32_t c = 0u; c < 4u; c++) {
                    double f2 = fx2[c] + fy2;
                    if (!fy_ok || !fx_ok[c] || f2 > inv_lam2) {
                        sr[q * 4u + c] = 0.0f;
                        si[q * 4u + c] = 0.0f;
                    } else {
                        double u = lam2 * f2;
                        double s = sqrt(u < 1.0 ? (1.0 - u) : 0.0);
                        double cyc = -lam_z * (f2 / (1.0 + s));
                        cyc -= rint(cyc);
                        double dphi = OPTICS_TWO_PI * cyc;
                        double dc = cos(dphi), ds = sin(dphi);
                        float hr = (float)(c0 * dc - s0 * ds);
                        float hi = (float)(c0 * ds + s0 * dc);
                        float vr = sr[q * 4u + c], vi = si[q * 4u + c];
                        sr[q * 4u + c] = fmaf(vr, hr, -vi * hi);
                        si[q * 4u + c] = fmaf(vr, hi, vi * hr);
                    }
                }
            }
        }
        int par2 = fft_c2c_4x_neon(sr, si, par ? ar : br, par ? ai : bi, ny, 1);
        const float *or_ = par2 ? (par ? ar : br) : sr;
        const float *oi_ = par2 ? (par ? ai : bi) : si;
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t off = (size_t)y * nx + x;
            vst1q_f32(plane_re + off, vld1q_f32(or_ + y * 4u));
            vst1q_f32(plane_im + off, vld1q_f32(oi_ + y * 4u));
        }
    }
}

static void propagate_one_field(const bm_optics_propagate_desc *desc,
                                double lam, const float *in, float *out,
                                float *plane_re, float *plane_im, float *ws,
                                double *pin_out, double *pout_out,
                                double *max_out, int *err_out)
{
    const uint32_t ny = desc->ny, nx = desc->nx;
    const size_t hw = (size_t)ny * (size_t)nx;
    const double dx = (double)desc->dx, dy = (double)desc->dy;
    const double z = (double)desc->z;
    const double darea = dx * dy;
    const double inv_lam = 1.0 / lam;
    const double inv_lam2 = inv_lam * inv_lam;
    const float inv_lam_f = 1.0f / (float)lam;
    const double lam_z = lam * z;

    if (!isfinite(inv_lam) || !isfinite(inv_lam2) || !isfinite(inv_lam_f) ||
        !isfinite(inv_lam_f * inv_lam_f)) {
        *err_out = merge_err_code(*err_out, 2);
        return;
    }

    double pin_sq = 0.0;
    for (size_t i = 0u; i < hw; i++) {
        float vr = in[2u * i], vi = in[2u * i + 1u];
        if (!isfinite(vr) || !isfinite(vi)) {
            *err_out = merge_err_code(*err_out, 1);
            return;
        }
        plane_re[i] = vr;
        plane_im[i] = vi;
        pin_sq += (double)vr * (double)vr + (double)vi * (double)vi;
    }
    const double pin = pin_sq * darea;

    // Global carrier phase exp(i * 2*pi * z / lambda) computed in double.
    double cyc0 = z * inv_lam;
    cyc0 -= rint(cyc0);
    const double phi0 = OPTICS_TWO_PI * cyc0;
    const double c0 = cos(phi0), s0 = sin(phi0);

    double darea_out = darea;

    if (desc->method == BM_OPTICS_PROP_FRESNEL_SINGLE) {
        const double lx = (double)nx * dx;
        const double ly = (double)ny * dy;
        const double dxp = fabs(lam_z) / lx;
        const double dyp = fabs(lam_z) / ly;
        if (!isfinite(lam_z) || lam_z == 0.0 || !isfinite(1.0 / lam_z) ||
            !isfinite(dxp) || dxp <= 0.0 || !isfinite(dyp) || dyp <= 0.0 ||
            !isfinite((float)(darea / lam_z))) {
            *err_out = merge_err_code(*err_out, 2);
            return;
        }
        darea_out = dxp * dyp;

        float *cxr = ws + 16u * (nx > ny ? nx : ny);
        float *cxi = cxr + nx;
        float *cyr = cxi + nx;
        float *cyi = cyr + ny;
        compute_fresnel_chirps(nx, dx, lam_z, 1, cxr, cxi);
        compute_fresnel_chirps(ny, dy, lam_z, 1, cyr, cyi);

        for (uint32_t y = 0u; y < ny; y++) {
            float yr = cyr[y], yi = cyi[y];
            float *rr = plane_re + (size_t)y * nx;
            float *ri = plane_im + (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                float cr = fmaf(cxr[x], yr, -cxi[x] * yi);
                float ci = fmaf(cxr[x], yi, cxi[x] * yr);
                float vr = rr[x], vi = ri[x];
                rr[x] = fmaf(vr, cr, -vi * ci);
                ri[x] = fmaf(vr, ci, vi * cr);
            }
        }

        const int inv_fft = (z < 0.0) ? 1 : 0;
        fft2d_rows_4x(plane_re, plane_im, ny, nx, inv_fft, 1.0f, ws);
        fft2d_cols_4x(plane_re, plane_im, ny, nx, inv_fft, 1.0f, ws);

        compute_fresnel_chirps(nx, dxp, lam_z, 1, cxr, cxi);
        compute_fresnel_chirps(ny, dyp, lam_z, 1, cyr, cyi);
        // Prefactor = (dx*dy / (i * lam * z)) * exp(i * phi0)
        //           = (dx*dy / (lam * z)) * (sin(phi0) - i * cos(phi0))
        const double pf_scale = darea / lam_z;
        const double pfr = pf_scale * s0;
        const double pfi = -pf_scale * c0;
        for (uint32_t y = 0u; y < ny; y++) {
            double yr = (double)cyr[y] * pfr - (double)cyi[y] * pfi;
            double yi = (double)cyr[y] * pfi + (double)cyi[y] * pfr;
            float fyr = (float)yr, fyi = (float)yi;
            float *rr = plane_re + (size_t)y * nx;
            float *ri = plane_im + (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                float cr = fmaf(cxr[x], fyr, -cxi[x] * fyi);
                float ci = fmaf(cxr[x], fyi, cxi[x] * fyr);
                float vr = rr[x], vi = ri[x];
                rr[x] = fmaf(vr, cr, -vi * ci);
                ri[x] = fmaf(vr, ci, vi * cr);
            }
        }
    } else if (desc->method == BM_OPTICS_PROP_FRESNEL_TF) {
        float *hxr = ws + 16u * (nx > ny ? nx : ny);
        float *hxi = hxr + nx;
        float *hyr = hxi + nx;
        float *hyi = hyr + ny;
        compute_fresnel_tf_axis(nx, dx, lam_z, hxr, hxi);
        compute_fresnel_tf_axis(ny, dy, lam_z, hyr, hyi);
        // Fold global carrier exp(i * phi0) into y-axis phase table
        for (uint32_t q = 0u; q < ny; q++) {
            double tr = (double)hyr[q] * c0 - (double)hyi[q] * s0;
            double ti = (double)hyr[q] * s0 + (double)hyi[q] * c0;
            hyr[q] = (float)tr;
            hyi[q] = (float)ti;
        }
        fft2d_rows_4x(plane_re, plane_im, ny, nx, 0, 1.0f, ws);
        // Fused column forward FFT -> transfer multiply -> inverse column FFT
        float *ar = ws;
        float *ai = ws + 4u * ny;
        float *br = ws + 8u * ny;
        float *bi = ws + 12u * ny;
        for (uint32_t x = 0u; x < nx; x += 4u) {
            for (uint32_t y = 0u; y < ny; y++) {
                const size_t off = (size_t)y * nx + x;
                vst1q_f32(ar + y * 4u, vld1q_f32(plane_re + off));
                vst1q_f32(ai + y * 4u, vld1q_f32(plane_im + off));
            }
            int par = fft_c2c_4x_neon(ar, ai, br, bi, ny, 0);
            float *sr = par ? br : ar;
            float *si = par ? bi : ai;
            float32x4_t vxr = vld1q_f32(hxr + x);
            float32x4_t vxi = vld1q_f32(hxi + x);
            for (uint32_t q = 0u; q < ny; q++) {
                float32x4_t vr = vld1q_f32(sr + q * 4u);
                float32x4_t vi = vld1q_f32(si + q * 4u);
                float32x4_t hr = vfmsq_n_f32(vmulq_n_f32(vxr, hyr[q]), vxi,
                                             hyi[q]);
                float32x4_t hi = vfmaq_n_f32(vmulq_n_f32(vxr, hyi[q]), vxi,
                                             hyr[q]);
                vst1q_f32(sr + q * 4u, vfmsq_f32(vmulq_f32(vr, hr), vi, hi));
                vst1q_f32(si + q * 4u, vfmaq_f32(vmulq_f32(vr, hi), vi, hr));
            }
            int par2 = fft_c2c_4x_neon(sr, si, par ? ar : br, par ? ai : bi, ny,
                                       1);
            const float *or_ = par2 ? (par ? ar : br) : sr;
            const float *oi_ = par2 ? (par ? ai : bi) : si;
            for (uint32_t y = 0u; y < ny; y++) {
                const size_t off = (size_t)y * nx + x;
                vst1q_f32(plane_re + off, vld1q_f32(or_ + y * 4u));
                vst1q_f32(plane_im + off, vld1q_f32(oi_ + y * 4u));
            }
        }
        const float inv_hw = 1.0f / (float)hw;
        fft2d_rows_4x(plane_re, plane_im, ny, nx, 1, inv_hw, ws);
    } else {
        fft2d_rows_4x(plane_re, plane_im, ny, nx, 0, 1.0f, ws);
        prop_asm_cols_4x_range(desc, lam, c0, s0, plane_re, plane_im, 0u, nx,
                               ws);
        const float inv_hw = 1.0f / (float)hw;
        fft2d_rows_4x(plane_re, plane_im, ny, nx, 1, inv_hw, ws);
    }

    double pout_sq = 0.0;
    double ma = 0.0;
    for (size_t i = 0u; i < hw; i++) {
        float vr = plane_re[i], vi = plane_im[i];
        if (!isfinite(vr) || !isfinite(vi)) {
            *err_out = merge_err_code(*err_out, 1);
            return;
        }
        out[2u * i] = vr;
        out[2u * i + 1u] = vi;
        double d2 = (double)vr * (double)vr + (double)vi * (double)vi;
        pout_sq += d2;
        double m = sqrt(d2);
        if (m > ma) ma = m;
    }
    *pin_out = pin;
    *pout_out = pout_sq * darea_out;
    *max_out = ma;
}

typedef struct prop_cpu_job {
    const bm_optics_propagate_desc *desc;
    const float *u_in;
    const float *lambdas;
    float *u_out;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t threads;
    int want_info;
    float *scratch;
    size_t per_thread_floats;
    double pin_sum[BM_SME_MAX_THREADS];
    double pout_sum[BM_SME_MAX_THREADS];
    double max_abs[BM_SME_MAX_THREADS];
    int err[BM_SME_MAX_THREADS];
} prop_cpu_job;

static void prop_cpu_worker(void *vctx, uint32_t tid)
{
    prop_cpu_job *J = (prop_cpu_job *)vctx;
    const uint32_t b0 = (uint32_t)(((uint64_t)J->b_count * tid) / J->threads);
    const uint32_t b1 =
        (uint32_t)(((uint64_t)J->b_count * (tid + 1u)) / J->threads);
    const size_t hw = (size_t)J->desc->ny * (size_t)J->desc->nx;
    float *tbuf = J->scratch + (size_t)tid * J->per_thread_floats;
    float *pre = tbuf;
    float *pim = tbuf + hw;
    float *ws = pim + hw;

    double pin_s = 0.0, pout_s = 0.0, ma = 0.0;
    int err = 0;
    for (uint32_t bi = b0; bi < b1; bi++) {
        uint32_t b = J->b_start + bi;
        const float *in_b = J->u_in + (size_t)b * hw * 2u;
        float *out_b = J->u_out + (size_t)b * hw * 2u;
        float lam_f = (J->lambdas != NULL) ? J->lambdas[b] : J->desc->lambda;
        if (!isfinite(lam_f)) {
            err = 1;
            break;
        }
        if (lam_f <= 0.0f) {
            err = merge_err_code(err, 2);
            if (!check_finite_f32_slice(in_b, hw * 2u)) {
                err = 1;
                break;
            }
            continue;
        }
        if (err == 2) {
            if (!check_finite_f32_slice(in_b, hw * 2u)) {
                err = 1;
                break;
            }
            continue;
        }
        double pin = 0.0, pout = 0.0, m = 0.0;
        int berr = 0;
        propagate_one_field(J->desc, (double)lam_f, in_b, out_b, pre, pim, ws,
                            &pin, &pout, &m, &berr);
        err = merge_err_code(err, berr);
        if (err == 1) break;
        if (berr == 0) {
            pin_s += pin;
            pout_s += pout;
            if (m > ma) ma = m;
        }
    }
    J->pin_sum[tid] = pin_s;
    J->pout_sum[tid] = pout_s;
    J->max_abs[tid] = ma;
    J->err[tid] = err;
}

typedef struct prop_slice_job {
    const bm_optics_propagate_desc *desc;
    const float *in_b;
    float *out_b;
    float *pre;
    float *pim;
    float *ws_all;
    size_t ws_stride;
    double lam, c0, s0;
    uint32_t threads;
    int err[BM_SME_MAX_THREADS];
} prop_slice_job;

static void prop_slice_pass1(void *vctx, uint32_t tid)
{
    prop_slice_job *J = (prop_slice_job *)vctx;
    const uint32_t ny = J->desc->ny, nx = J->desc->nx;
    const uint32_t ng = ny >> 2u;
    const uint32_t y0 = (uint32_t)(((uint64_t)ng * tid) / J->threads) << 2u;
    const uint32_t y1 =
        (uint32_t)(((uint64_t)ng * (tid + 1u)) / J->threads) << 2u;
    if (y0 >= y1) return;
    const size_t off0 = (size_t)y0 * nx;
    const size_t cnt = (size_t)(y1 - y0) * nx;
    if (!check_finite_f32_slice(J->in_b + off0 * 2u, cnt * 2u)) {
        J->err[tid] = 1;
        return;
    }
    deinterleave_cpx(J->in_b + off0 * 2u, J->pre + off0, J->pim + off0, cnt);
    fft2d_rows_4x_range(J->pre, J->pim, y0, y1, nx, 0, 1.0f,
                        J->ws_all + (size_t)tid * J->ws_stride);
}

static void prop_slice_pass2(void *vctx, uint32_t tid)
{
    prop_slice_job *J = (prop_slice_job *)vctx;
    const uint32_t nx = J->desc->nx;
    const uint32_t ng = nx >> 2u;
    const uint32_t x0 = (uint32_t)(((uint64_t)ng * tid) / J->threads) << 2u;
    const uint32_t x1 =
        (uint32_t)(((uint64_t)ng * (tid + 1u)) / J->threads) << 2u;
    if (x0 >= x1) return;
    prop_asm_cols_4x_range(J->desc, J->lam, J->c0, J->s0, J->pre, J->pim, x0,
                           x1, J->ws_all + (size_t)tid * J->ws_stride);
}

static void prop_slice_pass3(void *vctx, uint32_t tid)
{
    prop_slice_job *J = (prop_slice_job *)vctx;
    const uint32_t ny = J->desc->ny, nx = J->desc->nx;
    const uint32_t ng = ny >> 2u;
    const uint32_t y0 = (uint32_t)(((uint64_t)ng * tid) / J->threads) << 2u;
    const uint32_t y1 =
        (uint32_t)(((uint64_t)ng * (tid + 1u)) / J->threads) << 2u;
    if (y0 >= y1) return;
    const float inv_hw = 1.0f / (float)((size_t)ny * (size_t)nx);
    fft2d_rows_4x_range(J->pre, J->pim, y0, y1, nx, 1, inv_hw,
                        J->ws_all + (size_t)tid * J->ws_stride);
    const size_t off0 = (size_t)y0 * nx;
    const size_t cnt = (size_t)(y1 - y0) * nx;
    const float *pr = J->pre + off0;
    const float *pi = J->pim + off0;
    float *out = J->out_b + off0 * 2u;
    if (!check_finite_f32_slice(pr, cnt) || !check_finite_f32_slice(pi, cnt)) {
        J->err[tid] = 1;
        return;
    }
    size_t i = 0u;
    for (; i + 4u <= cnt; i += 4u) {
        float32x4x2_t v;
        v.val[0] = vld1q_f32(pr + i);
        v.val[1] = vld1q_f32(pi + i);
        vst2q_f32(out + 2u * i, v);
    }
    for (; i < cnt; i++) {
        out[2u * i] = pr[i];
        out[2u * i + 1u] = pi[i];
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_optics_propagate_range_f32(const bm_optics_propagate_desc *desc,
                                  const float *u_in, const float *lambdas,
                                  float *u_out, uint32_t b_start,
                                  uint32_t b_end, double *pin_sum_out,
                                  double *pout_sum_out, double *max_abs_out,
                                  uint32_t threads)
{
    if (b_start >= b_end) {
        if (pin_sum_out) *pin_sum_out = 0.0;
        if (pout_sum_out) *pout_sum_out = 0.0;
        if (max_abs_out) *max_abs_out = 0.0;
        return BM_OK;
    }
    ensure_opt_twiddles();
    const uint32_t b_count = b_end - b_start;
    const size_t hw = (size_t)desc->ny * (size_t)desc->nx;
    const size_t dim_max = desc->nx > desc->ny ? desc->nx : desc->ny;
    const uint32_t nt_pool = resolve_threads(threads, desc->ny >> 2u, 1u);

    // Within-slice 10-core parallel fast path for ASM when b_count < nt_pool
    if (desc->method == BM_OPTICS_PROP_ASM && b_count < nt_pool &&
        nt_pool > 1u && hw >= 16384u && pin_sum_out == NULL &&
        pout_sum_out == NULL && max_abs_out == NULL) {
        const size_t ws_stride = 16u * dim_max;
        const size_t tot_floats = 2u * hw + (size_t)nt_pool * ws_stride;
        int slot = -1;
        float *sc = (float *)optics_scratch_borrow(tot_floats * sizeof(float),
                                                   &slot);
        if (sc == NULL) return BM_ERR_MEMORY;
        float *pre = sc;
        float *pim = sc + hw;
        float *ws_all = pim + hw;
        int err = 0;
        for (uint32_t bi = 0u; bi < b_count; bi++) {
            const uint32_t b = b_start + bi;
            const float *in_b = u_in + (size_t)b * hw * 2u;
            float *out_b = u_out + (size_t)b * hw * 2u;
            float lam_f = (lambdas != NULL) ? lambdas[b] : desc->lambda;
            if (!isfinite(lam_f)) {
                err = 1;
                break;
            }
            if (lam_f <= 0.0f) {
                err = merge_err_code(err, 2);
                if (!check_finite_f32_slice(in_b, hw * 2u)) {
                    err = 1;
                    break;
                }
                continue;
            }
            if (err == 2) {
                if (!check_finite_f32_slice(in_b, hw * 2u)) {
                    err = 1;
                    break;
                }
                continue;
            }
            double lam = (double)lam_f;
            double inv_lam = 1.0 / lam;
            if (!isfinite(inv_lam) || !isfinite(inv_lam * inv_lam)) {
                err = merge_err_code(err, 2);
                if (!check_finite_f32_slice(in_b, hw * 2u)) {
                    err = 1;
                    break;
                }
                continue;
            }
            double cyc0 = (double)desc->z * inv_lam;
            cyc0 -= rint(cyc0);
            double phi0 = OPTICS_TWO_PI * cyc0;
            prop_slice_job sj;
            memset(&sj, 0, sizeof sj);
            sj.desc = desc;
            sj.in_b = in_b;
            sj.out_b = out_b;
            sj.pre = pre;
            sj.pim = pim;
            sj.ws_all = ws_all;
            sj.ws_stride = ws_stride;
            sj.lam = lam;
            sj.c0 = cos(phi0);
            sj.s0 = sin(phi0);
            sj.threads = nt_pool;
            bm_sme_pool_run(prop_slice_pass1, &sj, nt_pool);
            for (uint32_t t = 0u; t < nt_pool; t++) {
                err = merge_err_code(err, sj.err[t]);
            }
            if (err != 0) break;
            bm_sme_pool_run(prop_slice_pass2, &sj, nt_pool);
            bm_sme_pool_run(prop_slice_pass3, &sj, nt_pool);
            for (uint32_t t = 0u; t < nt_pool; t++) {
                err = merge_err_code(err, sj.err[t]);
            }
            if (err != 0) break;
        }
        optics_scratch_release(slot, sc);
        return err != 0 ? err_code_to_status(err) : BM_OK;
    }

    const uint32_t nt = resolve_threads(threads, b_count, 1u);
    const size_t per_t = 2u * hw + 16u * dim_max + 2u * desc->nx + 2u * desc->ny;

    int slot = -1;
    float *sc = (float *)optics_scratch_borrow(
        (size_t)nt * per_t * sizeof(float), &slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    prop_cpu_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.u_in = u_in;
    job.lambdas = lambdas;
    job.u_out = u_out;
    job.b_start = b_start;
    job.b_count = b_count;
    job.threads = nt;
    job.scratch = sc;
    job.per_thread_floats = per_t;

    if (nt == 1u) {
        prop_cpu_worker(&job, 0u);
    } else {
        bm_sme_pool_run(prop_cpu_worker, &job, nt);
    }
    optics_scratch_release(slot, sc);

    int err = 0;
    double pin_s = 0.0, pout_s = 0.0, ma = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        err = merge_err_code(err, job.err[t]);
        pin_s += job.pin_sum[t];
        pout_s += job.pout_sum[t];
        if (job.max_abs[t] > ma) ma = job.max_abs[t];
    }
    if (err != 0) return err_code_to_status(err);
    if (!isfinite(pin_s) || !isfinite(pout_s) || !isfinite(ma)) {
        return BM_ERR_NONFINITE;
    }
    if (pin_sum_out) *pin_sum_out = pin_s;
    if (pout_sum_out) *pout_sum_out = pout_s;
    if (max_abs_out) *max_abs_out = ma;
    return BM_OK;
}

bm_status bm_cpu_optics_propagate_f32(const bm_optics_propagate_desc *desc,
                                      const float *u_in, const float *lambdas,
                                      float *u_out,
                                      const bm_optics_params *params,
                                      bm_optics_propagate_info *info)
{
    bm_status st = bm_optics_propagate_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;
    if (u_in == NULL || u_out == NULL) return BM_ERR_ARG;

    const size_t field_bytes = (size_t)desc->batch * (size_t)desc->ny *
                               (size_t)desc->nx * 2u * sizeof(float);
    const size_t lam_bytes = (size_t)desc->batch * sizeof(float);
    if (ptr_ranges_overlap(u_out, field_bytes, u_in, field_bytes) ||
        (lambdas != NULL &&
         ptr_ranges_overlap(u_out, field_bytes, lambdas, lam_bytes))) {
        return BM_ERR_ARG;
    }

    const uint32_t threads = params != NULL ? params->threads : 0u;
    double pin_s = 0.0, pout_s = 0.0, ma = 0.0;
    st = bm_cpu_optics_propagate_range_f32(
        desc, u_in, lambdas, u_out, 0u, desc->batch,
        info != NULL ? &pin_s : NULL, info != NULL ? &pout_s : NULL,
        info != NULL ? &ma : NULL, threads);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->power_in = pin_s / (double)desc->batch;
        info->power_out = pout_s / (double)desc->batch;
        info->max_abs = ma;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Iterative Holographic Phase Retrieval (GS / HIO / Wirtinger-Flow)
// ---------------------------------------------------------------------------

static void pr_one_field(const bm_optics_phase_retrieve_desc *desc,
                         const float *u_init, const float *target_amp,
                         const float *obj_con, float *u_out, float *res_out,
                         const float *hxr, const float *hxi, const float *hyr,
                         const float *hyi, float *pre, float *pim, float *prev_re,
                         float *prev_im, float *ws, double *r0_out,
                         double *rf_out, double *ma_out, int *err_out)
{
    const uint32_t ny = desc->ny, nx = desc->nx;
    const size_t hw = (size_t)ny * (size_t)nx;
    const float inv_sqrt_hw = (float)(1.0 / sqrt((double)hw));
    const float inv_hw = 1.0f / (float)hw;
    const int use_fresnel = (desc->flags & BM_OPTICS_PR_FRESNEL) != 0u;
    const int real_nonneg = (desc->flags & BM_OPTICS_PR_REAL_NONNEG) != 0u;
    const float beta =
        (desc->beta > 0.0f)
            ? desc->beta
            : (desc->method == BM_OPTICS_PR_HIO ? 0.7f : 0.5f);

    // Validate all inputs with strict NONFINITE > RANGE priority.
    int err = 0;
    if (!check_finite_f32_slice(u_init, hw * 2u)) {
        *err_out = 1;
        return;
    }
    err = merge_err_code(err, check_nonneg_f32_slice(target_amp, hw));
    if (err == 1) {
        *err_out = 1;
        return;
    }
    if (obj_con != NULL) {
        err = merge_err_code(err, check_nonneg_f32_slice(obj_con, hw));
    }
    if (err != 0) {
        *err_out = merge_err_code(*err_out, err);
        return;
    }

    deinterleave_cpx(u_init, pre, pim, hw);

    // GS projects U^(0) onto the exact object amplitude constraint before k=0
    // so Fienup's monotonic error-reduction inequality holds from k=0 onward.
    if (desc->method == BM_OPTICS_PR_GS) {
        for (size_t i = 0u; i < hw; i++) {
            float a = (obj_con != NULL) ? obj_con[i] : 1.0f;
            float amp = safe_hypot2_f32(pre[i], pim[i]);
            if (amp > OPTICS_AMP_FLOOR) {
                float sc = a / amp;
                pre[i] *= sc;
                pim[i] *= sc;
            } else {
                pre[i] = a;
                pim[i] = 0.0f;
            }
        }
    } else {
        memcpy(prev_re, pre, hw * sizeof(float));
        memcpy(prev_im, pim, hw * sizeof(float));
    }

    double r_init = 0.0, r_final = 0.0;
    // Initial forward row FFT
    fft2d_rows_4x(pre, pim, ny, nx, 0, 1.0f, ws);

    float *ar = ws;
    float *ai = ws + 4u * ny;
    float *br = ws + 8u * ny;
    float *bi = ws + 12u * ny;

    for (uint32_t k = 0u; k < desc->n_iters; k++) {
        double res_sq = 0.0;
        // Fused column forward FFT -> Fourier amplitude projection -> column IFFT
        for (uint32_t x = 0u; x < nx; x += 4u) {
            for (uint32_t y = 0u; y < ny; y++) {
                const size_t off = (size_t)y * nx + x;
                vst1q_f32(ar + y * 4u, vld1q_f32(pre + off));
                vst1q_f32(ai + y * 4u, vld1q_f32(pim + off));
            }
            int par = fft_c2c_4x_neon(ar, ai, br, bi, ny, 0);
            float *sr = par ? br : ar;
            float *si = par ? bi : ai;
            for (uint32_t q = 0u; q < ny; q++) {
                const float *mrow = target_amp + (size_t)q * nx + x;
                for (uint32_t c = 0u; c < 4u; c++) {
                    float ur = sr[q * 4u + c] * inv_sqrt_hw;
                    float ui = si[q * 4u + c] * inv_sqrt_hw;
                    float hr = 1.0f, hi = 0.0f;
                    if (use_fresnel) {
                        hr = fmaf(hxr[x + c], hyr[q], -hxi[x + c] * hyi[q]);
                        hi = fmaf(hxr[x + c], hyi[q], hxi[x + c] * hyr[q]);
                        float tr = fmaf(ur, hr, -ui * hi);
                        float ti = fmaf(ur, hi, ui * hr);
                        ur = tr;
                        ui = ti;
                    }
                    float m = mrow[c];
                    float amp = safe_hypot2_f32(ur, ui);
                    double diff = (double)amp - (double)m;
                    res_sq += diff * diff;
                    float gr, gi;
                    if (amp > OPTICS_AMP_FLOOR) {
                        float sc = m / amp;
                        gr = ur * sc;
                        gi = ui * sc;
                    } else {
                        gr = m;
                        gi = 0.0f;
                    }
                    if (use_fresnel) {
                        // Multiply by conj(H)
                        float tr = fmaf(gr, hr, gi * hi);
                        float ti = fmaf(-gr, hi, gi * hr);
                        gr = tr;
                        gi = ti;
                    }
                    sr[q * 4u + c] = gr;
                    si[q * 4u + c] = gi;
                }
            }
            int par2 = fft_c2c_4x_neon(sr, si, par ? ar : br, par ? ai : bi, ny,
                                       1);
            const float *or_ = par2 ? (par ? ar : br) : sr;
            const float *oi_ = par2 ? (par ? ai : bi) : si;
            for (uint32_t y = 0u; y < ny; y++) {
                const size_t off = (size_t)y * nx + x;
                vst1q_f32(pre + off, vld1q_f32(or_ + y * 4u));
                vst1q_f32(pim + off, vld1q_f32(oi_ + y * 4u));
            }
        }
        double rk = sqrt(res_sq);
        if (!isfinite(rk)) {
            *err_out = 1;
            return;
        }
        if (k == 0u) r_init = rk;
        r_final = rk;
        if (res_out != NULL) res_out[k] = (float)rk;

        // Inverse row FFT (unitary back-scale = 1/sqrt(HW), since forward had
        // 1/sqrt(HW) already applied before Fourier projection).
        fft2d_rows_4x(pre, pim, ny, nx, 1, inv_sqrt_hw, ws);
        (void)inv_hw;

        // Object-domain constraint
        if (desc->method == BM_OPTICS_PR_GS) {
            for (size_t i = 0u; i < hw; i++) {
                float gr = pre[i], gi = pim[i];
                if (!isfinite(gr) || !isfinite(gi)) {
                    *err_out = 1;
                    return;
                }
                float a = (obj_con != NULL) ? obj_con[i] : 1.0f;
                float amp = safe_hypot2_f32(gr, gi);
                if (amp > OPTICS_AMP_FLOOR) {
                    float sc = a / amp;
                    pre[i] = gr * sc;
                    pim[i] = gi * sc;
                } else {
                    pre[i] = a;
                    pim[i] = 0.0f;
                }
            }
        } else if (desc->method == BM_OPTICS_PR_HIO) {
            for (size_t i = 0u; i < hw; i++) {
                float gr = pre[i], gi = pim[i];
                if (!isfinite(gr) || !isfinite(gi)) {
                    *err_out = 1;
                    return;
                }
                int in_sup = (obj_con == NULL || obj_con[i] > 0.5f);
                float nr, ni;
                if (real_nonneg) {
                    if (in_sup && gr >= 0.0f) {
                        nr = gr;
                    } else {
                        nr = fmaf(-beta, gr, prev_re[i]);
                    }
                    ni = 0.0f;
                } else {
                    if (in_sup) {
                        nr = gr;
                        ni = gi;
                    } else {
                        nr = fmaf(-beta, gr, prev_re[i]);
                        ni = fmaf(-beta, gi, prev_im[i]);
                    }
                }
                prev_re[i] = nr;
                prev_im[i] = ni;
                pre[i] = nr;
                pim[i] = ni;
            }
        } else {
            // Amplitude Wirtinger Flow: U <- U - beta * (U - G)
            for (size_t i = 0u; i < hw; i++) {
                float gr = pre[i], gi = pim[i];
                if (!isfinite(gr) || !isfinite(gi)) {
                    *err_out = 1;
                    return;
                }
                float ur = prev_re[i], ui = prev_im[i];
                float nr = fmaf(-beta, ur - gr, ur);
                float ni = fmaf(-beta, ui - gi, ui);
                if (!isfinite(nr) || !isfinite(ni)) {
                    *err_out = 1;
                    return;
                }
                if (obj_con != NULL && obj_con[i] <= 0.5f) {
                    nr = 0.0f;
                    ni = 0.0f;
                } else if (real_nonneg) {
                    nr = (nr > 0.0f) ? nr : 0.0f;
                    ni = 0.0f;
                }
                prev_re[i] = nr;
                prev_im[i] = ni;
                pre[i] = nr;
                pim[i] = ni;
            }
        }

        if (k + 1u < desc->n_iters) {
            fft2d_rows_4x(pre, pim, ny, nx, 0, 1.0f, ws);
        }
    }

    double ma = 0.0;
    for (size_t i = 0u; i < hw; i++) {
        float vr = pre[i], vi = pim[i];
        if (!isfinite(vr) || !isfinite(vi)) {
            *err_out = 1;
            return;
        }
        u_out[2u * i] = vr;
        u_out[2u * i + 1u] = vi;
        double m = (double)safe_hypot2_f32(vr, vi);
        if (m > ma) ma = m;
    }
    *r0_out = r_init;
    *rf_out = r_final;
    *ma_out = ma;
}

typedef struct pr_cpu_job {
    const bm_optics_phase_retrieve_desc *desc;
    const float *u_init;
    const float *target_amp;
    const float *obj_con;
    float *u_out;
    float *res_out;
    const float *hxr;
    const float *hxi;
    const float *hyr;
    const float *hyi;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t threads;
    int want_info;
    float *scratch;
    size_t per_thread_floats;
    double r0_sum[BM_SME_MAX_THREADS];
    double rf_sum[BM_SME_MAX_THREADS];
    double max_abs[BM_SME_MAX_THREADS];
    int err[BM_SME_MAX_THREADS];
} pr_cpu_job;

static void pr_cpu_worker(void *vctx, uint32_t tid)
{
    pr_cpu_job *J = (pr_cpu_job *)vctx;
    const uint32_t b0 = (uint32_t)(((uint64_t)J->b_count * tid) / J->threads);
    const uint32_t b1 =
        (uint32_t)(((uint64_t)J->b_count * (tid + 1u)) / J->threads);
    const size_t hw = (size_t)J->desc->ny * (size_t)J->desc->nx;
    float *tbuf = J->scratch + (size_t)tid * J->per_thread_floats;
    float *pre = tbuf;
    float *pim = pre + hw;
    float *prev_re = (J->desc->method == BM_OPTICS_PR_GS) ? NULL : (pim + hw);
    float *prev_im =
        (J->desc->method == BM_OPTICS_PR_GS) ? NULL : (prev_re + hw);
    float *ws = (J->desc->method == BM_OPTICS_PR_GS) ? (pim + hw)
                                                     : (prev_im + hw);

    double r0_s = 0.0, rf_s = 0.0, ma = 0.0;
    int err = 0;
    for (uint32_t bi = b0; bi < b1; bi++) {
        uint32_t b = J->b_start + bi;
        const float *ui_b = J->u_init + (size_t)b * hw * 2u;
        const float *ta_b = J->target_amp + (size_t)b * hw;
        const float *oc_b =
            J->obj_con != NULL ? (J->obj_con + (size_t)b * hw) : NULL;
        float *uo_b = J->u_out + (size_t)b * hw * 2u;
        float *ro_b =
            J->res_out != NULL ? (J->res_out + (size_t)b * J->desc->n_iters)
                               : NULL;
        if (err == 2) {
            if (!check_finite_f32_slice(ui_b, hw * 2u) ||
                !check_finite_f32_slice(ta_b, hw) ||
                (oc_b != NULL && !check_finite_f32_slice(oc_b, hw))) {
                err = 1;
                break;
            }
            continue;
        }
        double r0 = 0.0, rf = 0.0, m = 0.0;
        int berr = 0;
        pr_one_field(J->desc, ui_b, ta_b, oc_b, uo_b, ro_b, J->hxr, J->hxi,
                     J->hyr, J->hyi, pre, pim, prev_re, prev_im, ws, &r0, &rf,
                     &m, &berr);
        err = merge_err_code(err, berr);
        if (err == 1) break;
        if (berr == 0) {
            r0_s += r0;
            rf_s += rf;
            if (m > ma) ma = m;
        }
    }
    J->r0_sum[tid] = r0_s;
    J->rf_sum[tid] = rf_s;
    J->max_abs[tid] = ma;
    J->err[tid] = err;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_optics_phase_retrieve_range_f32(
    const bm_optics_phase_retrieve_desc *desc, const float *u_init,
    const float *target_amp, const float *object_constraint, float *u_out,
    float *residuals_out, uint32_t b_start, uint32_t b_end, double *r0_sum_out,
    double *rf_sum_out, double *max_abs_out, uint32_t threads)
{
    if (b_start >= b_end) {
        if (r0_sum_out) *r0_sum_out = 0.0;
        if (rf_sum_out) *rf_sum_out = 0.0;
        if (max_abs_out) *max_abs_out = 0.0;
        return BM_OK;
    }
    ensure_opt_twiddles();
    const uint32_t b_count = b_end - b_start;
    const uint32_t nt = resolve_threads(threads, b_count, 1u);
    const size_t hw = (size_t)desc->ny * (size_t)desc->nx;
    const size_t dim_max = desc->nx > desc->ny ? desc->nx : desc->ny;
    const size_t planes = (desc->method == BM_OPTICS_PR_GS) ? 2u : 4u;
    const size_t per_t = planes * hw + 16u * dim_max;
    const size_t fres_floats =
        (desc->flags & BM_OPTICS_PR_FRESNEL) != 0u
            ? (2u * desc->nx + 2u * desc->ny)
            : 0u;

    int slot = -1;
    float *sc = (float *)optics_scratch_borrow(
        ((size_t)nt * per_t + fres_floats) * sizeof(float), &slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    float *hxr = NULL, *hxi = NULL, *hyr = NULL, *hyi = NULL;
    if ((desc->flags & BM_OPTICS_PR_FRESNEL) != 0u) {
        hxr = sc + (size_t)nt * per_t;
        hxi = hxr + desc->nx;
        hyr = hxi + desc->nx;
        hyi = hyr + desc->ny;
        const double lam_z = (double)desc->lambda * (double)desc->z;
        compute_fresnel_tf_axis(desc->nx, (double)desc->dx, lam_z, hxr, hxi);
        compute_fresnel_tf_axis(desc->ny, (double)desc->dy, lam_z, hyr, hyi);
    }

    pr_cpu_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.u_init = u_init;
    job.target_amp = target_amp;
    job.obj_con = object_constraint;
    job.u_out = u_out;
    job.res_out = residuals_out;
    job.hxr = hxr;
    job.hxi = hxi;
    job.hyr = hyr;
    job.hyi = hyi;
    job.b_start = b_start;
    job.b_count = b_count;
    job.threads = nt;
    job.scratch = sc;
    job.per_thread_floats = per_t;

    if (nt == 1u) {
        pr_cpu_worker(&job, 0u);
    } else {
        bm_sme_pool_run(pr_cpu_worker, &job, nt);
    }
    optics_scratch_release(slot, sc);

    int err = 0;
    double r0_s = 0.0, rf_s = 0.0, ma = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        err = merge_err_code(err, job.err[t]);
        r0_s += job.r0_sum[t];
        rf_s += job.rf_sum[t];
        if (job.max_abs[t] > ma) ma = job.max_abs[t];
    }
    if (err != 0) return err_code_to_status(err);
    if (!isfinite(r0_s) || !isfinite(rf_s) || !isfinite(ma)) {
        return BM_ERR_NONFINITE;
    }
    if (r0_sum_out) *r0_sum_out = r0_s;
    if (rf_sum_out) *rf_sum_out = rf_s;
    if (max_abs_out) *max_abs_out = ma;
    return BM_OK;
}

bm_status bm_cpu_optics_phase_retrieve_f32(
    const bm_optics_phase_retrieve_desc *desc, const float *u_init,
    const float *target_amp, const float *object_constraint, float *u_out,
    float *residuals_out, const bm_optics_params *params,
    bm_optics_phase_retrieve_info *info)
{
    bm_status st = bm_optics_phase_retrieve_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;
    if (u_init == NULL || target_amp == NULL || u_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t hw = (size_t)desc->ny * (size_t)desc->nx;
    const size_t c_bytes = (size_t)desc->batch * hw * 2u * sizeof(float);
    const size_t r_bytes = (size_t)desc->batch * hw * sizeof(float);
    const size_t res_bytes =
        (size_t)desc->batch * (size_t)desc->n_iters * sizeof(float);
    if (ptr_ranges_overlap(u_out, c_bytes, u_init, c_bytes) ||
        ptr_ranges_overlap(u_out, c_bytes, target_amp, r_bytes) ||
        (object_constraint != NULL &&
         ptr_ranges_overlap(u_out, c_bytes, object_constraint, r_bytes))) {
        return BM_ERR_ARG;
    }
    if (residuals_out != NULL) {
        if (ptr_ranges_overlap(residuals_out, res_bytes, u_out, c_bytes) ||
            ptr_ranges_overlap(residuals_out, res_bytes, u_init, c_bytes) ||
            ptr_ranges_overlap(residuals_out, res_bytes, target_amp, r_bytes) ||
            (object_constraint != NULL &&
             ptr_ranges_overlap(residuals_out, res_bytes, object_constraint,
                                r_bytes))) {
            return BM_ERR_ARG;
        }
    }

    const uint32_t threads = params != NULL ? params->threads : 0u;
    double r0_s = 0.0, rf_s = 0.0, ma = 0.0;
    st = bm_cpu_optics_phase_retrieve_range_f32(
        desc, u_init, target_amp, object_constraint, u_out, residuals_out, 0u,
        desc->batch, &r0_s, &rf_s, &ma, threads);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->initial_residual = r0_s / (double)desc->batch;
        info->final_residual = rf_s / (double)desc->batch;
        info->max_abs = ma;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Extended Ptychographic Iterative Engine (ePIE)
// ---------------------------------------------------------------------------

typedef struct epie_patch_job {
    const bm_optics_epie_desc *desc;
    const float *diff_int;
    const uint32_t *pos_xy;
    const uint32_t *order;
    const float *obj_re;
    const float *obj_im;
    const float *prb_re;
    const float *prb_im;
    float *dpsi_re;
    float *dpsi_im;
    uint32_t b0;
    uint32_t b_cnt;
    uint32_t threads;
    float *ws_all;
    size_t per_t_ws;
    double res_sq[BM_SME_MAX_THREADS];
    int err[BM_SME_MAX_THREADS];
} epie_patch_job;

static void epie_patch_worker(void *vctx, uint32_t tid)
{
    epie_patch_job *J = (epie_patch_job *)vctx;
    const uint32_t m0 = (uint32_t)(((uint64_t)J->b_cnt * tid) / J->threads);
    const uint32_t m1 =
        (uint32_t)(((uint64_t)J->b_cnt * (tid + 1u)) / J->threads);
    const uint32_t py = J->desc->probe_ny, px = J->desc->probe_nx;
    const uint32_t ox = J->desc->obj_nx;
    const size_t phw = (size_t)py * (size_t)px;
    const float inv_sqrt = (float)(1.0 / sqrt((double)phw));
    float *ws = J->ws_all + (size_t)tid * J->per_t_ws;
    float *ar = ws;
    float *ai = ws + 4u * py;
    float *br = ws + 8u * py;
    float *bi = ws + 12u * py;

    double rsq = 0.0;
    int err = 0;
    for (uint32_t m = m0; m < m1; m++) {
        const uint32_t k = J->order[J->b0 + m];
        const uint32_t xk = J->pos_xy[2u * k];
        const uint32_t yk = J->pos_xy[2u * k + 1u];
        const float *ik_buf = J->diff_int + (size_t)k * phw;
        float *dre = J->dpsi_re + (size_t)m * phw;
        float *dim = J->dpsi_im + (size_t)m * phw;

        // Form exit wave psi = P * O_k
        for (uint32_t ry = 0u; ry < py; ry++) {
            const size_t o_row = (size_t)(yk + ry) * ox + xk;
            const size_t p_row = (size_t)ry * px;
            for (uint32_t rx = 0u; rx < px; rx++) {
                float or_ = J->obj_re[o_row + rx], oi_ = J->obj_im[o_row + rx];
                float pr_ = J->prb_re[p_row + rx], pi_ = J->prb_im[p_row + rx];
                dre[p_row + rx] = fmaf(pr_, or_, -pi_ * oi_);
                dim[p_row + rx] = fmaf(pr_, oi_, pi_ * or_);
            }
        }
        fft2d_rows_4x(dre, dim, py, px, 0, 1.0f, ws);

        for (uint32_t x = 0u; x < px; x += 4u) {
            for (uint32_t y = 0u; y < py; y++) {
                const size_t off = (size_t)y * px + x;
                vst1q_f32(ar + y * 4u, vld1q_f32(dre + off));
                vst1q_f32(ai + y * 4u, vld1q_f32(dim + off));
            }
            int par = fft_c2c_4x_neon(ar, ai, br, bi, py, 0);
            float *sr = par ? br : ar;
            float *si = par ? bi : ai;
            for (uint32_t q = 0u; q < py; q++) {
                const float *irow = ik_buf + (size_t)q * px + x;
                for (uint32_t c = 0u; c < 4u; c++) {
                    float ur = sr[q * 4u + c] * inv_sqrt;
                    float ui = si[q * 4u + c] * inv_sqrt;
                    float amp = safe_hypot2_f32(ur, ui);
                    float tgt = sqrtf(irow[c]);
                    double d = (double)amp - (double)tgt;
                    rsq += d * d;
                    if (amp > OPTICS_AMP_FLOOR) {
                        float sc = tgt / amp;
                        sr[q * 4u + c] = ur * sc;
                        si[q * 4u + c] = ui * sc;
                    } else {
                        sr[q * 4u + c] = tgt;
                        si[q * 4u + c] = 0.0f;
                    }
                }
            }
            int par2 = fft_c2c_4x_neon(sr, si, par ? ar : br, par ? ai : bi, py,
                                       1);
            const float *or_ = par2 ? (par ? ar : br) : sr;
            const float *oi_ = par2 ? (par ? ai : bi) : si;
            for (uint32_t y = 0u; y < py; y++) {
                const size_t off = (size_t)y * px + x;
                vst1q_f32(dre + off, vld1q_f32(or_ + y * 4u));
                vst1q_f32(dim + off, vld1q_f32(oi_ + y * 4u));
            }
        }
        fft2d_rows_4x(dre, dim, py, px, 1, inv_sqrt, ws);

        // dpsi = psi' - P * O_k
        for (uint32_t ry = 0u; ry < py; ry++) {
            const size_t o_row = (size_t)(yk + ry) * ox + xk;
            const size_t p_row = (size_t)ry * px;
            for (uint32_t rx = 0u; rx < px; rx++) {
                float or_ = J->obj_re[o_row + rx], oi_ = J->obj_im[o_row + rx];
                float pr_ = J->prb_re[p_row + rx], pi_ = J->prb_im[p_row + rx];
                float psr = fmaf(pr_, or_, -pi_ * oi_);
                float psi = fmaf(pr_, oi_, pi_ * or_);
                float dr = dre[p_row + rx] - psr;
                float di = dim[p_row + rx] - psi;
                if (!isfinite(dr) || !isfinite(di)) err = 1;
                dre[p_row + rx] = dr;
                dim[p_row + rx] = di;
            }
        }
    }
    J->res_sq[tid] = rsq;
    J->err[tid] = err;
}

typedef struct epie_obj_upd_job {
    const bm_optics_epie_desc *desc;
    const uint32_t *pos_xy;
    const uint32_t *order;
    const float *prb_re;
    const float *prb_im;
    const float *dpsi_re;
    const float *dpsi_im;
    float *num_re;
    float *num_im;
    float *den_o;
    uint32_t b0;
    uint32_t b_cnt;
    uint32_t threads;
    float max_den[BM_SME_MAX_THREADS];
    int err[BM_SME_MAX_THREADS];
} epie_obj_upd_job;

static void epie_obj_gather_worker(void *vctx, uint32_t tid)
{
    epie_obj_upd_job *J = (epie_obj_upd_job *)vctx;
    const uint32_t oy = J->desc->obj_ny, ox = J->desc->obj_nx;
    const uint32_t py = J->desc->probe_ny, px = J->desc->probe_nx;
    const size_t phw = (size_t)py * (size_t)px;
    const uint32_t y0 = (uint32_t)(((uint64_t)oy * tid) / J->threads);
    const uint32_t y1 = (uint32_t)(((uint64_t)oy * (tid + 1u)) / J->threads);
    float dmax = 0.0f;
    int bad = 0;

    for (uint32_t y = y0; y < y1; y++) {
        float *nr_row = J->num_re + (size_t)y * ox;
        float *ni_row = J->num_im + (size_t)y * ox;
        float *dn_row = J->den_o + (size_t)y * ox;
        memset(nr_row, 0, ox * sizeof(float));
        memset(ni_row, 0, ox * sizeof(float));
        memset(dn_row, 0, ox * sizeof(float));
        for (uint32_t m = 0u; m < J->b_cnt; m++) {
            const uint32_t k = J->order[J->b0 + m];
            const uint32_t yk = J->pos_xy[2u * k + 1u];
            if (y < yk || y >= yk + py) continue;
            const uint32_t xk = J->pos_xy[2u * k];
            const uint32_t ry = y - yk;
            const float *pr = J->prb_re + (size_t)ry * px;
            const float *pi = J->prb_im + (size_t)ry * px;
            const float *dr = J->dpsi_re + (size_t)m * phw + (size_t)ry * px;
            const float *di = J->dpsi_im + (size_t)m * phw + (size_t)ry * px;
            for (uint32_t rx = 0u; rx < px; rx++) {
                float p_r = pr[rx], p_i = pi[rx];
                float d_r = dr[rx], d_i = di[rx];
                // conj(P) * dpsi = (p_r*d_r + p_i*d_i, p_r*d_i - p_i*d_r)
                nr_row[xk + rx] += fmaf(p_r, d_r, p_i * d_i);
                ni_row[xk + rx] += fmaf(p_r, d_i, -p_i * d_r);
                dn_row[xk + rx] += fmaf(p_r, p_r, p_i * p_i);
            }
        }
        for (uint32_t x = 0u; x < ox; x++) {
            float dv = dn_row[x];
            if (!isfinite(dv) || !isfinite(nr_row[x]) || !isfinite(ni_row[x])) {
                bad = 1;
            } else if (dv > dmax) {
                dmax = dv;
            }
        }
    }
    J->max_den[tid] = dmax;
    J->err[tid] = bad;
}

typedef struct epie_prb_upd_job {
    const bm_optics_epie_desc *desc;
    const uint32_t *pos_xy;
    const uint32_t *order;
    const float *obj_re;
    const float *obj_im;
    const float *dpsi_re;
    const float *dpsi_im;
    float *num_re;
    float *num_im;
    float *den_p;
    uint32_t b0;
    uint32_t b_cnt;
    uint32_t threads;
    float max_den[BM_SME_MAX_THREADS];
    int err[BM_SME_MAX_THREADS];
} epie_prb_upd_job;

static void epie_prb_gather_worker(void *vctx, uint32_t tid)
{
    epie_prb_upd_job *J = (epie_prb_upd_job *)vctx;
    const uint32_t py = J->desc->probe_ny, px = J->desc->probe_nx;
    const uint32_t ox = J->desc->obj_nx;
    const size_t phw = (size_t)py * (size_t)px;
    const uint32_t y0 = (uint32_t)(((uint64_t)py * tid) / J->threads);
    const uint32_t y1 = (uint32_t)(((uint64_t)py * (tid + 1u)) / J->threads);
    float dmax = 0.0f;
    int bad = 0;

    for (uint32_t ry = y0; ry < y1; ry++) {
        float *nr_row = J->num_re + (size_t)ry * px;
        float *ni_row = J->num_im + (size_t)ry * px;
        float *dn_row = J->den_p + (size_t)ry * px;
        memset(nr_row, 0, px * sizeof(float));
        memset(ni_row, 0, px * sizeof(float));
        memset(dn_row, 0, px * sizeof(float));
        for (uint32_t m = 0u; m < J->b_cnt; m++) {
            const uint32_t k = J->order[J->b0 + m];
            const uint32_t xk = J->pos_xy[2u * k];
            const uint32_t yk = J->pos_xy[2u * k + 1u];
            const float *or_ = J->obj_re + (size_t)(yk + ry) * ox + xk;
            const float *oi_ = J->obj_im + (size_t)(yk + ry) * ox + xk;
            const float *dr = J->dpsi_re + (size_t)m * phw + (size_t)ry * px;
            const float *di = J->dpsi_im + (size_t)m * phw + (size_t)ry * px;
            for (uint32_t rx = 0u; rx < px; rx++) {
                float o_r = or_[rx], o_i = oi_[rx];
                float d_r = dr[rx], d_i = di[rx];
                nr_row[rx] += fmaf(o_r, d_r, o_i * d_i);
                ni_row[rx] += fmaf(o_r, d_i, -o_i * d_r);
                dn_row[rx] += fmaf(o_r, o_r, o_i * o_i);
            }
        }
        for (uint32_t rx = 0u; rx < px; rx++) {
            float dv = dn_row[rx];
            if (!isfinite(dv) || !isfinite(nr_row[rx]) || !isfinite(ni_row[rx])) {
                bad = 1;
            } else if (dv > dmax) {
                dmax = dv;
            }
        }
    }
    J->max_den[tid] = dmax;
    J->err[tid] = bad;
}

bm_status bm_cpu_optics_epie_f32(const bm_optics_epie_desc *desc,
                                 const float *diff_intensity,
                                 const uint32_t *pos_xy, const float *obj_init,
                                 const float *probe_init, float *obj_out,
                                 float *probe_out, float *residuals_out,
                                 const bm_optics_params *params,
                                 bm_optics_epie_info *info)
{
    bm_status st = bm_optics_epie_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;
    if (diff_intensity == NULL || pos_xy == NULL || obj_init == NULL ||
        probe_init == NULL || obj_out == NULL || probe_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t ohw = (size_t)desc->obj_ny * (size_t)desc->obj_nx;
    const size_t phw = (size_t)desc->probe_ny * (size_t)desc->probe_nx;
    const size_t diff_bytes = (size_t)desc->n_pos * phw * sizeof(float);
    const size_t pos_bytes = (size_t)desc->n_pos * 2u * sizeof(uint32_t);
    const size_t obj_bytes = ohw * 2u * sizeof(float);
    const size_t prb_bytes = phw * 2u * sizeof(float);
    const size_t res_bytes = (size_t)desc->n_epochs * sizeof(float);

    if (ptr_ranges_overlap(obj_out, obj_bytes, probe_out, prb_bytes) ||
        ptr_ranges_overlap(obj_out, obj_bytes, obj_init, obj_bytes) ||
        ptr_ranges_overlap(obj_out, obj_bytes, probe_init, prb_bytes) ||
        ptr_ranges_overlap(obj_out, obj_bytes, diff_intensity, diff_bytes) ||
        ptr_ranges_overlap(obj_out, obj_bytes, pos_xy, pos_bytes) ||
        ptr_ranges_overlap(probe_out, prb_bytes, obj_init, obj_bytes) ||
        ptr_ranges_overlap(probe_out, prb_bytes, probe_init, prb_bytes) ||
        ptr_ranges_overlap(probe_out, prb_bytes, diff_intensity, diff_bytes) ||
        ptr_ranges_overlap(probe_out, prb_bytes, pos_xy, pos_bytes)) {
        return BM_ERR_ARG;
    }
    if (residuals_out != NULL) {
        if (ptr_ranges_overlap(residuals_out, res_bytes, obj_out, obj_bytes) ||
            ptr_ranges_overlap(residuals_out, res_bytes, probe_out, prb_bytes) ||
            ptr_ranges_overlap(residuals_out, res_bytes, obj_init, obj_bytes) ||
            ptr_ranges_overlap(residuals_out, res_bytes, probe_init,
                               prb_bytes) ||
            ptr_ranges_overlap(residuals_out, res_bytes, diff_intensity,
                               diff_bytes) ||
            ptr_ranges_overlap(residuals_out, res_bytes, pos_xy, pos_bytes)) {
            return BM_ERR_ARG;
        }
    }

    // Strict NONFINITE > RANGE validation over ALL inputs before running.
    int err = 0;
    if (!check_finite_f32_slice(obj_init, ohw * 2u) ||
        !check_finite_f32_slice(probe_init, phw * 2u)) {
        return BM_ERR_NONFINITE;
    }
    err = merge_err_code(
        err, check_nonneg_f32_slice(diff_intensity, (size_t)desc->n_pos * phw));
    if (err == 1) return BM_ERR_NONFINITE;

    const uint32_t max_x = desc->obj_nx - desc->probe_nx;
    const uint32_t max_y = desc->obj_ny - desc->probe_ny;
    for (uint32_t k = 0u; k < desc->n_pos; k++) {
        if (pos_xy[2u * k] > max_x || pos_xy[2u * k + 1u] > max_y) {
            err = merge_err_code(err, 2);
        }
    }
    if (err != 0) return err_code_to_status(err);

    ensure_opt_twiddles();

    double diff_sum = 0.0;
    const size_t diff_cnt = (size_t)desc->n_pos * phw;
    for (size_t i = 0u; i < diff_cnt; i++) {
        diff_sum += (double)diff_intensity[i];
    }
    const double diff_norm = sqrt(diff_sum) + 1e-12;

    const uint32_t mb =
        (desc->mini_batch == 0u) ? desc->n_pos : desc->mini_batch;
    const float alpha = (desc->alpha > 0.0f) ? desc->alpha : 1.0f;
    const int upd_probe =
        (desc->flags & BM_OPTICS_EPIE_NO_PROBE_UPDATE) == 0u;
    const float beta =
        upd_probe ? ((desc->beta > 0.0f) ? desc->beta : 1.0f) : 0.0f;
    const float reg_o = (desc->reg_obj > 0.0f) ? desc->reg_obj : 0.15f;
    const float reg_p = (desc->reg_probe > 0.0f) ? desc->reg_probe : 0.15f;
    const float eps = (desc->eps > 0.0f) ? desc->eps : 1e-6f;
    const int do_shuffle = (desc->flags & BM_OPTICS_EPIE_SHUFFLE) != 0u;
    const uint32_t stride = bm_optics_epie_shuffle_stride(desc->n_pos);

    const uint32_t req_t = params != NULL ? params->threads : 0u;
    const uint32_t nt_max = resolve_threads(req_t, BM_SME_MAX_THREADS, 1u);
    const size_t dim_max =
        desc->probe_nx > desc->probe_ny ? desc->probe_nx : desc->probe_ny;
    const size_t per_t_ws = 16u * dim_max;
    const size_t total_floats = 2u * ohw + 2u * phw + 2u * (size_t)mb * phw +
                                3u * ohw + 3u * phw +
                                (size_t)nt_max * per_t_ws +
                                (size_t)desc->n_pos;

    int slot = -1;
    float *sc = (float *)optics_scratch_borrow(total_floats * sizeof(float),
                                               &slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    float *obj_re = sc;
    float *obj_im = obj_re + ohw;
    float *prb_re = obj_im + ohw;
    float *prb_im = prb_re + phw;
    float *dpsi_re = prb_im + phw;
    float *dpsi_im = dpsi_re + (size_t)mb * phw;
    float *on_re = dpsi_im + (size_t)mb * phw;
    float *on_im = on_re + ohw;
    float *od_buf = on_im + ohw;
    float *pn_re = od_buf + ohw;
    float *pn_im = pn_re + phw;
    float *pd_buf = pn_im + phw;
    float *ws_all = pd_buf + phw;
    uint32_t *order = (uint32_t *)(ws_all + (size_t)nt_max * per_t_ws);

    deinterleave_cpx(obj_init, obj_re, obj_im, ohw);
    deinterleave_cpx(probe_init, prb_re, prb_im, phw);

    double r_init = 0.0, r_final = 0.0;
    for (uint32_t ep = 0u; ep < desc->n_epochs; ep++) {
        for (uint32_t i = 0u; i < desc->n_pos; i++) {
            order[i] = do_shuffle
                           ? (uint32_t)(((uint64_t)i * stride +
                                         (uint64_t)ep * 7ull) %
                                        desc->n_pos)
                           : i;
        }

        double ep_rsq = 0.0;
        for (uint32_t b0 = 0u; b0 < desc->n_pos; b0 += mb) {
            const uint32_t b_cnt =
                (desc->n_pos - b0 < mb) ? (desc->n_pos - b0) : mb;
            const uint32_t nt_p = resolve_threads(req_t, b_cnt, 1u);

            epie_patch_job pj;
            memset(&pj, 0, sizeof pj);
            pj.desc = desc;
            pj.diff_int = diff_intensity;
            pj.pos_xy = pos_xy;
            pj.order = order;
            pj.obj_re = obj_re;
            pj.obj_im = obj_im;
            pj.prb_re = prb_re;
            pj.prb_im = prb_im;
            pj.dpsi_re = dpsi_re;
            pj.dpsi_im = dpsi_im;
            pj.b0 = b0;
            pj.b_cnt = b_cnt;
            pj.threads = nt_p;
            pj.ws_all = ws_all;
            pj.per_t_ws = per_t_ws;
            if (nt_p == 1u) {
                epie_patch_worker(&pj, 0u);
            } else {
                bm_sme_pool_run(epie_patch_worker, &pj, nt_p);
            }
            for (uint32_t t = 0u; t < nt_p; t++) {
                ep_rsq += pj.res_sq[t];
                if (pj.err[t] != 0) err = 1;
            }
            if (err != 0) break;

            // Gather object numerator/denominator
            const uint32_t nt_o = resolve_threads(req_t, desc->obj_ny, 8u);
            epie_obj_upd_job oj;
            memset(&oj, 0, sizeof oj);
            oj.desc = desc;
            oj.pos_xy = pos_xy;
            oj.order = order;
            oj.prb_re = prb_re;
            oj.prb_im = prb_im;
            oj.dpsi_re = dpsi_re;
            oj.dpsi_im = dpsi_im;
            oj.num_re = on_re;
            oj.num_im = on_im;
            oj.den_o = od_buf;
            oj.b0 = b0;
            oj.b_cnt = b_cnt;
            oj.threads = nt_o;
            if (nt_o == 1u) {
                epie_obj_gather_worker(&oj, 0u);
            } else {
                bm_sme_pool_run(epie_obj_gather_worker, &oj, nt_o);
            }
            float do_max = 0.0f;
            for (uint32_t t = 0u; t < nt_o; t++) {
                if (oj.err[t] != 0) err = 1;
                if (oj.max_den[t] > do_max) do_max = oj.max_den[t];
            }
            if (err != 0) break;

            // Gather probe numerator/denominator using pre-update O
            float dp_max = 0.0f;
            if (upd_probe) {
                const uint32_t nt_pr =
                    resolve_threads(req_t, desc->probe_ny, 8u);
                epie_prb_upd_job prj;
                memset(&prj, 0, sizeof prj);
                prj.desc = desc;
                prj.pos_xy = pos_xy;
                prj.order = order;
                prj.obj_re = obj_re;
                prj.obj_im = obj_im;
                prj.dpsi_re = dpsi_re;
                prj.dpsi_im = dpsi_im;
                prj.num_re = pn_re;
                prj.num_im = pn_im;
                prj.den_p = pd_buf;
                prj.b0 = b0;
                prj.b_cnt = b_cnt;
                prj.threads = nt_pr;
                if (nt_pr == 1u) {
                    epie_prb_gather_worker(&prj, 0u);
                } else {
                    bm_sme_pool_run(epie_prb_gather_worker, &prj, nt_pr);
                }
                for (uint32_t t = 0u; t < nt_pr; t++) {
                    if (prj.err[t] != 0) err = 1;
                    if (prj.max_den[t] > dp_max) dp_max = prj.max_den[t];
                }
                if (err != 0) break;
            }

            // Apply stabilized rPIE object update
            const float o_bias = fmaf(reg_o, do_max, eps);
            const float o_w = 1.0f - reg_o;
            for (size_t i = 0u; i < ohw; i++) {
                float d = od_buf[i];
                if (d > 0.0f) {
                    float inv_den = alpha / fmaf(o_w, d, o_bias);
                    obj_re[i] = fmaf(on_re[i], inv_den, obj_re[i]);
                    obj_im[i] = fmaf(on_im[i], inv_den, obj_im[i]);
                }
            }

            // Apply stabilized rPIE probe update
            if (upd_probe) {
                const float p_bias = fmaf(reg_p, dp_max, eps);
                const float p_w = 1.0f - reg_p;
                for (size_t i = 0u; i < phw; i++) {
                    float d = pd_buf[i];
                    if (d > 0.0f) {
                        float inv_den = beta / fmaf(p_w, d, p_bias);
                        prb_re[i] = fmaf(pn_re[i], inv_den, prb_re[i]);
                        prb_im[i] = fmaf(pn_im[i], inv_den, prb_im[i]);
                    }
                }
            }
        }
        if (err != 0) break;

        double ep_res = sqrt(ep_rsq) / diff_norm;
        if (!isfinite(ep_res)) {
            err = 1;
            break;
        }
        if (ep == 0u) r_init = ep_res;
        r_final = ep_res;
        if (residuals_out != NULL) residuals_out[ep] = (float)ep_res;
    }

    if (err == 0) {
        double oma = 0.0, pma = 0.0;
        for (size_t i = 0u; i < ohw; i++) {
            float vr = obj_re[i], vi = obj_im[i];
            if (!isfinite(vr) || !isfinite(vi)) {
                err = 1;
                break;
            }
            obj_out[2u * i] = vr;
            obj_out[2u * i + 1u] = vi;
            double m = (double)safe_hypot2_f32(vr, vi);
            if (m > oma) oma = m;
        }
        if (err == 0) {
            for (size_t i = 0u; i < phw; i++) {
                float vr = prb_re[i], vi = prb_im[i];
                if (!isfinite(vr) || !isfinite(vi)) {
                    err = 1;
                    break;
                }
                probe_out[2u * i] = vr;
                probe_out[2u * i + 1u] = vi;
                double m = (double)safe_hypot2_f32(vr, vi);
                if (m > pma) pma = m;
            }
        }
        if (err == 0 && info != NULL) {
            info->initial_residual = r_init;
            info->final_residual = r_final;
            info->obj_max_abs = oma;
            info->probe_max_abs = pma;
            info->gpu_ns = 0.0;
        }
    }

    optics_scratch_release(slot, sc);
    return err_code_to_status(err);
}

// ---------------------------------------------------------------------------
// Pillar 4: Sequential Multi-Surface Aspheric Ray-Tracing & OPD
// ---------------------------------------------------------------------------

// Traces a single ray through surfaces[0..n_surfaces-1].
// Returns: 0 = OK, 1 = NONFINITE, 2 = RANGE (zero direction vector).
__attribute__((visibility("hidden"))) int
bm_optics_raytrace_single_f32(const bm_optics_surface *surfaces,
                              uint32_t n_surfaces, float n_init,
                              const float *ray_in, float *out7,
                              double *opl_d_out, uint32_t *status_out)
{
    float x = ray_in[0], y = ray_in[1], z = ray_in[2];
    float dx = ray_in[3], dy = ray_in[4], dz = ray_in[5];
    if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(dx) ||
        !isfinite(dy) || !isfinite(dz)) {
        return 1;
    }
    const float dlen = safe_hypot3_f32(dx, dy, dz);
    if (!isfinite(dlen)) return 1;
    if (dlen <= OPTICS_AMP_FLOOR) return 2;
    const float inv_d = 1.0f / dlen;
    dx *= inv_d;
    dy *= inv_d;
    dz *= inv_d;

    float n_cur = n_init;
    double opl = 0.0;
    uint32_t status = BM_OPTICS_RAY_VALID;

    for (uint32_t j = 0u; j < n_surfaces; j++) {
        const bm_optics_surface *s = &surfaces[j];
        const float c = s->curvature;
        const float k = s->conic;
        const float a4 = s->a4, a6 = s->a6, a8 = s->a8, a10 = s->a10;
        const int has_asph =
            (a4 != 0.0f || a6 != 0.0f || a8 != 0.0f || a10 != 0.0f);
        const float kp1 = 1.0f + k;

        // Initial intersection: exact plane or exact conic quadratic root.
        float t = 0.0f;
        if (c == 0.0f && !has_asph) {
            if (fabsf(dz) <= 1e-12f) {
                status = BM_OPTICS_RAY_MISSED;
                break;
            }
            t = -z / dz;
        } else {
            const float Aq = c * (dx * dx + dy * dy + kp1 * dz * dz);
            const float Bq = dz - c * (x * dx + y * dy + kp1 * z * dz);
            const float Cq = c * (x * x + y * y + kp1 * z * z) - 2.0f * z;
            const float disc = fmaf(Bq, Bq, -Aq * Cq);
            if (disc < 0.0f) {
                if (!has_asph || fabsf(dz) <= 1e-12f) {
                    status = BM_OPTICS_RAY_MISSED;
                    break;
                }
                t = -z / dz;
            } else {
                const float sd = sqrtf(disc);
                const float den = Bq + (Bq >= 0.0f ? sd : -sd);
                if (fabsf(den) <= 1e-12f) {
                    if (!has_asph || fabsf(dz) <= 1e-12f) {
                        status = BM_OPTICS_RAY_MISSED;
                        break;
                    }
                    t = -z / dz;
                } else {
                    t = Cq / den;
                }
            }
        }

        if (has_asph) {
            int ok = 0;
            for (int it = 0; it < 16; it++) {
                const float px = fmaf(t, dx, x);
                const float py = fmaf(t, dy, y);
                const float pz = fmaf(t, dz, z);
                const float r2 = fmaf(px, px, py * py);
                const float g = 1.0f - kp1 * c * c * r2;
                if (g <= 1e-12f) {
                    ok = 0;
                    break;
                }
                const float sg = sqrtf(g);
                const float r4 = r2 * r2;
                const float zs =
                    (c * r2) / (1.0f + sg) +
                    r4 * fmaf(r2, fmaf(r2, fmaf(r2, a10, a8), a6), a4);
                const float f = pz - zs;
                const float dzs_dr2 =
                    (0.5f * c) / sg +
                    r2 * fmaf(r2,
                              fmaf(r2, fmaf(r2, 5.0f * a10, 4.0f * a8),
                                   3.0f * a6),
                              2.0f * a4);
                const float fp =
                    dz - 2.0f * dzs_dr2 * fmaf(px, dx, py * dy);
                if (fabsf(fp) <= 1e-12f) {
                    ok = 0;
                    break;
                }
                const float dt = -f / fp;
                t += dt;
                if (fabsf(f) <= 1e-6f &&
                    fabsf(dt) <= 1e-6f * fmaxf(1.0f, fabsf(t))) {
                    ok = 1;
                    break;
                }
            }
            if (!ok) {
                // Verify residual even if max iters reached
                const float px = fmaf(t, dx, x);
                const float py = fmaf(t, dy, y);
                const float pz = fmaf(t, dz, z);
                const float r2 = fmaf(px, px, py * py);
                const float g = 1.0f - kp1 * c * c * r2;
                if (g <= 1e-12f) {
                    status = BM_OPTICS_RAY_MISSED;
                    break;
                }
                const float sg = sqrtf(g);
                const float r4 = r2 * r2;
                const float zs =
                    (c * r2) / (1.0f + sg) +
                    r4 * fmaf(r2, fmaf(r2, fmaf(r2, a10, a8), a6), a4);
                if (fabsf(pz - zs) > 1e-4f) {
                    status = BM_OPTICS_RAY_MISSED;
                    break;
                }
            }
        }

        const float px = fmaf(t, dx, x);
        const float py = fmaf(t, dy, y);
        const float pz = fmaf(t, dz, z);
        const float r2 = fmaf(px, px, py * py);
        const float g = 1.0f - kp1 * c * c * r2;
        if (g <= 1e-12f) {
            status = BM_OPTICS_RAY_MISSED;
            break;
        }
        if (s->semi_ap > 0.0f && r2 > s->semi_ap * s->semi_ap) {
            x = px;
            y = py;
            z = pz;
            opl += (double)n_cur * (double)t;
            status = BM_OPTICS_RAY_VIGNETTED;
            break;
        }

        x = px;
        y = py;
        z = pz;
        opl += (double)n_cur * (double)t;

        // Compute exact surface normal N = (-2*x*z'_s, -2*y*z'_s, 1) / norm
        if (s->type != BM_OPTICS_SURF_STOP) {
            const float sg = sqrtf(g);
            const float dzs_dr2 =
                (0.5f * c) / sg +
                (has_asph
                     ? r2 * fmaf(r2,
                                 fmaf(r2, fmaf(r2, 5.0f * a10, 4.0f * a8),
                                      3.0f * a6),
                                 2.0f * a4)
                     : 0.0f);
            float nx_s = -2.0f * x * dzs_dr2;
            float ny_s = -2.0f * y * dzs_dr2;
            float nz_s = 1.0f;
            const float nlen = safe_hypot3_f32(nx_s, ny_s, nz_s);
            const float inv_n = 1.0f / nlen;
            nx_s *= inv_n;
            ny_s *= inv_n;
            nz_s *= inv_n;

            float c1 = -(dx * nx_s + dy * ny_s + dz * nz_s);
            if (c1 < 0.0f) {
                nx_s = -nx_s;
                ny_s = -ny_s;
                nz_s = -nz_s;
                c1 = -c1;
            }
            if (s->type == BM_OPTICS_SURF_REFLECT) {
                dx = fmaf(2.0f * c1, nx_s, dx);
                dy = fmaf(2.0f * c1, ny_s, dy);
                dz = fmaf(2.0f * c1, nz_s, dz);
                const float dl = safe_hypot3_f32(dx, dy, dz);
                const float idl = 1.0f / dl;
                dx *= idl;
                dy *= idl;
                dz *= idl;
                n_cur = s->n_after;
            } else {
                const float eta = n_cur / s->n_after;
                // sin^2(theta1) = |d x N|^2 avoids cancellation at small angles
                const float cx = dy * nz_s - dz * ny_s;
                const float cy = dz * nx_s - dx * nz_s;
                const float cz = dx * ny_s - dy * nx_s;
                const float sin2_t1 = cx * cx + cy * cy + cz * cz;
                const float sin2_t2 = eta * eta * sin2_t1;
                if (sin2_t2 > 1.0f) {
                    status = BM_OPTICS_RAY_TIR;
                    break;
                }
                const float c2 =
                    sqrtf(sin2_t2 < 1.0f ? (1.0f - sin2_t2) : 0.0f);
                const float coef = fmaf(eta, c1, -c2);
                dx = fmaf(eta, dx, coef * nx_s);
                dy = fmaf(eta, dy, coef * ny_s);
                dz = fmaf(eta, dz, coef * nz_s);
                const float dl = safe_hypot3_f32(dx, dy, dz);
                const float idl = 1.0f / dl;
                dx *= idl;
                dy *= idl;
                dz *= idl;
                n_cur = s->n_after;
            }
        } else {
            n_cur = s->n_after;
        }

        if (j + 1u < n_surfaces) {
            z -= s->thickness;
        }
    }

    if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(dx) ||
        !isfinite(dy) || !isfinite(dz) || !isfinite(opl) ||
        !isfinite((float)opl)) {
        return 1;
    }
    out7[0] = x;
    out7[1] = y;
    out7[2] = z;
    out7[3] = dx;
    out7[4] = dy;
    out7[5] = dz;
    out7[6] = (float)opl;
    if (opl_d_out != NULL) *opl_d_out = opl;
    *status_out = status;
    return 0;
}

typedef struct rt_cpu_job {
    const bm_optics_raytrace_desc *desc;
    const bm_optics_surface *surfaces;
    const float *rays_in;
    float *rays_out;
    uint32_t *status_out;
    uint32_t r_start;
    uint32_t r_count;
    double ref_opl;
    int has_ref_opl;
    double inv_lam;
    uint32_t threads;
    uint32_t n_valid[BM_SME_MAX_THREADS];
    uint32_t n_vig[BM_SME_MAX_THREADS];
    uint32_t n_tir[BM_SME_MAX_THREADS];
    uint32_t n_miss[BM_SME_MAX_THREADS];
    double sum_x[BM_SME_MAX_THREADS];
    double sum_y[BM_SME_MAX_THREADS];
    double m2_xy[BM_SME_MAX_THREADS];
    double sum_opd2[BM_SME_MAX_THREADS];
    int err[BM_SME_MAX_THREADS];
} rt_cpu_job;

static void rt_cpu_worker(void *vctx, uint32_t tid)
{
    rt_cpu_job *J = (rt_cpu_job *)vctx;
    const uint32_t i0 = (uint32_t)(((uint64_t)J->r_count * tid) / J->threads);
    const uint32_t i1 =
        (uint32_t)(((uint64_t)J->r_count * (tid + 1u)) / J->threads);

    uint32_t nv = 0u, nvig = 0u, ntir = 0u, nmiss = 0u;
    double mean_x = 0.0, mean_y = 0.0, m2 = 0.0, opd2 = 0.0;
    int err = 0;

    for (uint32_t ri = i0; ri < i1; ri++) {
        const uint32_t r = J->r_start + ri;
        const float *in = J->rays_in + (size_t)r * 6u;
        float *out = J->rays_out + (size_t)r * 8u;
        if (err == 2) {
            if (!check_finite_f32_slice(in, 6u)) {
                err = 1;
                break;
            }
            continue;
        }
        float tmp7[7];
        double opl_d = 0.0;
        uint32_t st = BM_OPTICS_RAY_VALID;
        int e = bm_optics_raytrace_single_f32(
            J->surfaces, J->desc->n_surfaces, J->desc->n_init, in, tmp7,
            &opl_d, &st);
        if (e != 0) {
            err = merge_err_code(err, e);
            if (err == 1) break;
            continue;
        }
        float opd = 0.0f;
        if (st == BM_OPTICS_RAY_VALID) {
            if (J->has_ref_opl) {
                opd = (float)((opl_d - J->ref_opl) * J->inv_lam);
            } else if (J->desc->chief_ray_idx == BM_OPTICS_CHIEF_NONE) {
                opd = (float)(opl_d * J->inv_lam);
            }
            if (!isfinite(opd)) {
                err = 1;
                break;
            }
        }
        for (int c = 0; c < 7; c++) out[c] = tmp7[c];
        out[7] = opd;
        J->status_out[r] = st;

        if (st == BM_OPTICS_RAY_VALID) {
            nv++;
            double dx = (double)tmp7[0] - mean_x;
            double dy = (double)tmp7[1] - mean_y;
            mean_x += dx / (double)nv;
            mean_y += dy / (double)nv;
            double dx2 = (double)tmp7[0] - mean_x;
            double dy2 = (double)tmp7[1] - mean_y;
            m2 += dx * dx2 + dy * dy2;
            opd2 += (double)opd * (double)opd;
        } else if (st == BM_OPTICS_RAY_VIGNETTED) {
            nvig++;
        } else if (st == BM_OPTICS_RAY_TIR) {
            ntir++;
        } else {
            nmiss++;
        }
    }
    J->n_valid[tid] = nv;
    J->n_vig[tid] = nvig;
    J->n_tir[tid] = ntir;
    J->n_miss[tid] = nmiss;
    J->sum_x[tid] = mean_x * (double)nv;
    J->sum_y[tid] = mean_y * (double)nv;
    J->m2_xy[tid] = m2;
    J->sum_opd2[tid] = opd2;
    J->err[tid] = err;
}

typedef struct optics_rt_stats {
    uint32_t n_valid;
    uint32_t n_vignetted;
    uint32_t n_tir;
    uint32_t n_missed;
    double mean_x;
    double mean_y;
    double m2_xy;
    double sum_opd2;
} optics_rt_stats;

static void merge_rt_stats(optics_rt_stats *dst, uint32_t nv, uint32_t nvig,
                           uint32_t ntir, uint32_t nmiss, double mx, double my,
                           double m2, double opd2)
{
    dst->n_vignetted += nvig;
    dst->n_tir += ntir;
    dst->n_missed += nmiss;
    dst->sum_opd2 += opd2;
    if (nv == 0u) return;
    if (dst->n_valid == 0u) {
        dst->n_valid = nv;
        dst->mean_x = mx;
        dst->mean_y = my;
        dst->m2_xy = m2;
        return;
    }
    const double na = (double)dst->n_valid;
    const double nb = (double)nv;
    const double nt = na + nb;
    const double dx = mx - dst->mean_x;
    const double dy = my - dst->mean_y;
    dst->mean_x = (na * dst->mean_x + nb * mx) / nt;
    dst->mean_y = (na * dst->mean_y + nb * my) / nt;
    dst->m2_xy += m2 + (dx * dx + dy * dy) * (na * nb / nt);
    dst->n_valid += nv;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_optics_raytrace_range_f32(const bm_optics_raytrace_desc *desc,
                                 const bm_optics_surface *surfaces,
                                 const float *rays_in, float *rays_out,
                                 uint32_t *status_out, uint32_t r_start,
                                 uint32_t r_end, double ref_opl,
                                 int has_ref_opl, int validate_surfaces,
                                 uint32_t *n_valid_out, uint32_t *n_vig_out,
                                 uint32_t *n_tir_out, uint32_t *n_miss_out,
                                 double *mean_x_out, double *mean_y_out,
                                 double *m2_xy_out, double *sum_opd2_out,
                                 uint32_t threads)
{
    int serr = 0;
    if (validate_surfaces) {
        for (uint32_t j = 0u; j < desc->n_surfaces; j++) {
            bm_status sst = bm_optics_surface_check(&surfaces[j]);
            if (sst == BM_ERR_NONFINITE) {
                return BM_ERR_NONFINITE;
            }
            if (sst != BM_OK) serr = 2;
        }
    }
    if (r_start >= r_end) {
        if (serr != 0) return err_code_to_status(serr);
        if (n_valid_out) *n_valid_out = 0u;
        if (n_vig_out) *n_vig_out = 0u;
        if (n_tir_out) *n_tir_out = 0u;
        if (n_miss_out) *n_miss_out = 0u;
        if (mean_x_out) *mean_x_out = 0.0;
        if (mean_y_out) *mean_y_out = 0.0;
        if (m2_xy_out) *m2_xy_out = 0.0;
        if (sum_opd2_out) *sum_opd2_out = 0.0;
        return BM_OK;
    }

    if (serr == 2) {
        // Must still scan rays_in for NONFINITE so NONFINITE > RANGE holds.
        if (!check_finite_f32_slice(rays_in + (size_t)r_start * 6u,
                                    (size_t)(r_end - r_start) * 6u)) {
            return BM_ERR_NONFINITE;
        }
        return BM_ERR_RANGE;
    }

    const uint32_t r_count = r_end - r_start;
    const uint32_t nt = resolve_threads(threads, r_count, 2048u);
    const double inv_lam =
        (desc->lambda > 0.0f) ? (1.0 / (double)desc->lambda) : 1.0;

    rt_cpu_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.surfaces = surfaces;
    job.rays_in = rays_in;
    job.rays_out = rays_out;
    job.status_out = status_out;
    job.r_start = r_start;
    job.r_count = r_count;
    job.ref_opl = ref_opl;
    job.has_ref_opl = has_ref_opl;
    job.inv_lam = inv_lam;
    job.threads = nt;

    if (nt == 1u) {
        rt_cpu_worker(&job, 0u);
    } else {
        bm_sme_pool_run(rt_cpu_worker, &job, nt);
    }

    int err = 0;
    optics_rt_stats acc;
    memset(&acc, 0, sizeof acc);
    for (uint32_t t = 0u; t < nt; t++) {
        err = merge_err_code(err, job.err[t]);
        double mx =
            job.n_valid[t] > 0u ? (job.sum_x[t] / (double)job.n_valid[t]) : 0.0;
        double my =
            job.n_valid[t] > 0u ? (job.sum_y[t] / (double)job.n_valid[t]) : 0.0;
        merge_rt_stats(&acc, job.n_valid[t], job.n_vig[t], job.n_tir[t],
                       job.n_miss[t], mx, my, job.m2_xy[t], job.sum_opd2[t]);
    }
    if (err != 0) return err_code_to_status(err);
    if (!isfinite(acc.mean_x) || !isfinite(acc.mean_y) || !isfinite(acc.m2_xy) ||
        !isfinite(acc.sum_opd2)) {
        return BM_ERR_NONFINITE;
    }
    if (n_valid_out) *n_valid_out = acc.n_valid;
    if (n_vig_out) *n_vig_out = acc.n_vignetted;
    if (n_tir_out) *n_tir_out = acc.n_tir;
    if (n_miss_out) *n_miss_out = acc.n_missed;
    if (mean_x_out) *mean_x_out = acc.mean_x;
    if (mean_y_out) *mean_y_out = acc.mean_y;
    if (m2_xy_out) *m2_xy_out = acc.m2_xy;
    if (sum_opd2_out) *sum_opd2_out = acc.sum_opd2;
    return BM_OK;
}

bm_status bm_cpu_optics_raytrace_f32(const bm_optics_raytrace_desc *desc,
                                     const bm_optics_surface *surfaces,
                                     const float *rays_in, float *rays_out,
                                     uint32_t *status_out,
                                     const bm_optics_params *params,
                                     bm_optics_raytrace_info *info)
{
    bm_status st = bm_optics_raytrace_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;
    if (surfaces == NULL || rays_in == NULL || rays_out == NULL ||
        status_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t surf_bytes =
        (size_t)desc->n_surfaces * sizeof(bm_optics_surface);
    const size_t in_bytes = (size_t)desc->n_rays * 6u * sizeof(float);
    const size_t out_bytes = (size_t)desc->n_rays * 8u * sizeof(float);
    const size_t st_bytes = (size_t)desc->n_rays * sizeof(uint32_t);
    if (ptr_ranges_overlap(rays_out, out_bytes, status_out, st_bytes) ||
        ptr_ranges_overlap(rays_out, out_bytes, rays_in, in_bytes) ||
        ptr_ranges_overlap(rays_out, out_bytes, surfaces, surf_bytes) ||
        ptr_ranges_overlap(status_out, st_bytes, rays_in, in_bytes) ||
        ptr_ranges_overlap(status_out, st_bytes, surfaces, surf_bytes)) {
        return BM_ERR_ARG;
    }

    // Validate surfaces first, keeping NONFINITE > RANGE across surfaces + rays.
    int serr = 0;
    for (uint32_t j = 0u; j < desc->n_surfaces; j++) {
        bm_status sst = bm_optics_surface_check(&surfaces[j]);
        if (sst == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
        if (sst != BM_OK) serr = 2;
    }
    if (serr == 2) {
        if (!check_finite_f32_slice(rays_in, (size_t)desc->n_rays * 6u)) {
            return BM_ERR_NONFINITE;
        }
        return BM_ERR_RANGE;
    }

    // Trace chief ray once for exact OPD reference.
    double ref_opl = 0.0;
    int has_ref_opl = 0;
    if (desc->chief_ray_idx != BM_OPTICS_CHIEF_NONE) {
        float c7[7];
        double copl_d = 0.0;
        uint32_t cst = BM_OPTICS_RAY_VALID;
        int ce = bm_optics_raytrace_single_f32(
            surfaces, desc->n_surfaces, desc->n_init,
            rays_in + (size_t)desc->chief_ray_idx * 6u, c7, &copl_d, &cst);
        if (ce == 1) return BM_ERR_NONFINITE;
        if (ce == 2) {
            if (!check_finite_f32_slice(rays_in, (size_t)desc->n_rays * 6u)) {
                return BM_ERR_NONFINITE;
            }
            return BM_ERR_RANGE;
        }
        if (cst == BM_OPTICS_RAY_VALID) {
            ref_opl = copl_d;
            has_ref_opl = 1;
        }
    }

    const uint32_t threads = params != NULL ? params->threads : 0u;
    uint32_t nv = 0u, nvig = 0u, ntir = 0u, nmiss = 0u;
    double mx = 0.0, my = 0.0, m2 = 0.0, opd2 = 0.0;
    st = bm_cpu_optics_raytrace_range_f32(
        desc, surfaces, rays_in, rays_out, status_out, 0u, desc->n_rays,
        ref_opl, has_ref_opl, 0, &nv, &nvig, &ntir, &nmiss, &mx, &my, &m2,
        &opd2, threads);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->n_valid = nv;
        info->n_vignetted = nvig;
        info->n_tir = ntir;
        info->n_missed = nmiss;
        info->centroid_x = nv > 0u ? mx : 0.0;
        info->centroid_y = nv > 0u ? my : 0.0;
        info->rms_spot_radius = nv > 0u ? sqrt(m2 / (double)nv) : 0.0;
        info->rms_opd = nv > 0u ? sqrt(opd2 / (double)nv) : 0.0;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Noll-Ordered Zernike Wavefront, Fraunhofer PSF & 2D MTF
// ---------------------------------------------------------------------------

// Cholesky factorization of symmetric positive-definite JxJ Gram matrix G
// in-place (lower triangle L). Returns 1 on success, 0 if singular.
static int cholesky_f64(double *L, uint32_t J)
{
    double dmax = 0.0;
    for (uint32_t i = 0u; i < J; i++) {
        double d = L[(size_t)i * J + i];
        if (!isfinite(d) || d <= 0.0) return 0;
        if (d > dmax) dmax = d;
    }
    const double tol = 1e-12 * dmax;
    for (uint32_t i = 0u; i < J; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = L[(size_t)i * J + j];
            for (uint32_t k = 0u; k < j; k++) {
                s -= L[(size_t)i * J + k] * L[(size_t)j * J + k];
            }
            if (i == j) {
                if (!isfinite(s) || s <= tol) return 0;
                L[(size_t)i * J + i] = sqrt(s);
            } else {
                L[(size_t)i * J + j] = s / L[(size_t)j * J + j];
            }
        }
    }
    return 1;
}

static void cholesky_solve_f64(const double *L, const double *b, double *x,
                               uint32_t J)
{
    for (uint32_t i = 0u; i < J; i++) {
        double s = b[i];
        for (uint32_t k = 0u; k < i; k++) s -= L[(size_t)i * J + k] * x[k];
        x[i] = s / L[(size_t)i * J + i];
    }
    for (int32_t i = (int32_t)J - 1; i >= 0; i--) {
        double s = x[i];
        for (uint32_t k = (uint32_t)i + 1u; k < J; k++) {
            s -= L[(size_t)k * J + (uint32_t)i] * x[k];
        }
        x[i] = s / L[(size_t)i * J + (uint32_t)i];
    }
}

static void zernike_psf_mtf_from_w(const bm_optics_zernike_desc *desc,
                                   const float *w_plane, const float *pupil_amp,
                                   float inv_r, double inv_ideal, double inv_dc,
                                   float *psf_out, float *mtf_out, float *pre,
                                   float *pim, float *ws, double *strehl_out,
                                   double *psf_sum_out, int *err_out)
{
    const uint32_t ny = desc->ny, nx = desc->nx;
    const size_t hw = (size_t)ny * (size_t)nx;
    const float hx = 0.5f * (float)nx - 0.5f;
    const float hy = 0.5f * (float)ny - 0.5f;
    const int center_psf =
        (desc->flags & BM_OPTICS_ZERNIKE_UNCENTERED_PSF) == 0u;

    const float32x4_t xstep = {0.0f, 1.0f, 2.0f, 3.0f};
    const float32x4_t ones = vdupq_n_f32(1.0f);
    const float32x4_t zeros = vdupq_n_f32(0.0f);
    const float32x4_t alt_even = {1.0f, -1.0f, 1.0f, -1.0f};
    const float32x4_t alt_odd = {-1.0f, 1.0f, -1.0f, 1.0f};

    for (uint32_t y = 0u; y < ny; y++) {
        const float yc = ((float)y - hy) * inv_r;
        const float32x4_t yv = vdupq_n_f32(yc);
        const float32x4_t y2v = vmulq_f32(yv, yv);
        const float *wrow = w_plane + (size_t)y * nx;
        const float *arow =
            pupil_amp != NULL ? (pupil_amp + (size_t)y * nx) : NULL;
        float *rr = pre + (size_t)y * nx;
        float *ri = pim + (size_t)y * nx;
        const float32x4_t sgn =
            center_psf ? (((y & 1u) == 0u) ? alt_even : alt_odd) : ones;
        for (uint32_t x = 0u; x < nx; x += 4u) {
            float32x4_t xv = vmulq_n_f32(
                vsubq_f32(vaddq_f32(vdupq_n_f32((float)x), xstep),
                          vdupq_n_f32(hx)),
                inv_r);
            uint32x4_t mask =
                vcleq_f32(vfmaq_f32(y2v, xv, xv), ones);
            if (vmaxvq_u32(mask) == 0u) {
                vst1q_f32(rr + x, zeros);
                vst1q_f32(ri + x, zeros);
                continue;
            }
            float32x4_t a = (arow != NULL) ? vld1q_f32(arow + x) : ones;
            a = vbslq_f32(mask, vmulq_f32(a, sgn), zeros);
            float32x4_t wv = vld1q_f32(wrow + x);
            float32x4_t cv, sv;
            sincos_cycles_4x_neon(wv, &cv, &sv);
            vst1q_f32(rr + x, vmulq_f32(a, cv));
            vst1q_f32(ri + x, vmulq_f32(a, sv));
        }
    }

    fft2d_rows_4x(pre, pim, ny, nx, 0, 1.0f, ws);
    fft2d_cols_4x(pre, pim, ny, nx, 0, 1.0f, ws);

    double pk = 0.0, psum = 0.0;
    for (size_t i = 0u; i < hw; i++) {
        float vr = pre[i], vi = pim[i];
        if (!isfinite(vr) || !isfinite(vi)) {
            *err_out = 1;
            return;
        }
        double val = ((double)vr * (double)vr + (double)vi * (double)vi) *
                     inv_ideal;
        if (!isfinite(val)) {
            *err_out = 1;
            return;
        }
        float fval = (float)val;
        if (psf_out != NULL) psf_out[i] = fval;
        pre[i] = fval;
        pim[i] = 0.0f;
        if (val > pk) pk = val;
        psum += val;
    }

    if (mtf_out != NULL) {
        fft2d_rows_4x(pre, pim, ny, nx, 0, 1.0f, ws);
        fft2d_cols_4x(pre, pim, ny, nx, 0, 1.0f, ws);
        for (size_t i = 0u; i < hw; i++) {
            float vr = pre[i], vi = pim[i];
            if (!isfinite(vr) || !isfinite(vi)) {
                *err_out = 1;
                return;
            }
            double mag =
                sqrt((double)vr * (double)vr + (double)vi * (double)vi) *
                inv_dc;
            if (!isfinite(mag)) {
                *err_out = 1;
                return;
            }
            mtf_out[i] = (float)mag;
        }
    }
    *strehl_out = pk;
    *psf_sum_out = psum;
}

typedef struct zern_cpu_job {
    const bm_optics_zernike_desc *desc;
    const float *coeffs_in;
    const float *wf_in;
    const float *pupil_amp;
    float *coeffs_out;
    float *wf_out;
    float *psf_out;
    float *mtf_out;
    const double *gram_L;
    float inv_r;
    double inv_ideal;
    double inv_dc;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t threads;
    int want_info;
    float *scratch;
    size_t per_thread_floats;
    double strehl_sum[BM_SME_MAX_THREADS];
    double rms_sum[BM_SME_MAX_THREADS];
    double psf_sum[BM_SME_MAX_THREADS];
    int err[BM_SME_MAX_THREADS];
} zern_cpu_job;

static void zern_cpu_worker(void *vctx, uint32_t tid)
{
    zern_cpu_job *J = (zern_cpu_job *)vctx;
    const uint32_t b0 = (uint32_t)(((uint64_t)J->b_count * tid) / J->threads);
    const uint32_t b1 =
        (uint32_t)(((uint64_t)J->b_count * (tid + 1u)) / J->threads);
    const uint32_t ny = J->desc->ny, nx = J->desc->nx;
    const uint32_t n_modes = J->desc->n_modes;
    const uint32_t n_max = g_noll[n_modes].n;
    const size_t hw = (size_t)ny * (size_t)nx;
    const float hx = 0.5f * (float)nx - 0.5f;
    const float hy = 0.5f * (float)ny - 0.5f;
    const float inv_r = J->inv_r;

    float *tbuf = J->scratch + (size_t)tid * J->per_thread_floats;
    float *w_tmp = tbuf;
    float *pre = w_tmp + hw;
    float *pim = pre + hw;
    float *ws = pim + hw;

    double st_s = 0.0, rms_s = 0.0, ps_s = 0.0;
    int err = 0;

    for (uint32_t bi = b0; bi < b1; bi++) {
        const uint32_t b = J->b_start + bi;
        float *psf_b =
            J->psf_out != NULL ? (J->psf_out + (size_t)b * hw) : NULL;
        float *mtf_b =
            J->mtf_out != NULL ? (J->mtf_out + (size_t)b * hw) : NULL;
        const float *w_use = NULL;

        if (J->desc->mode == BM_OPTICS_ZERNIKE_FIT) {
            const float *wi_b = J->wf_in + (size_t)b * hw;
            float *co_b = J->coeffs_out + (size_t)b * n_modes;
            if (!check_finite_f32_slice(wi_b, hw)) {
                err = 1;
                break;
            }
            double rhs[BM_OPTICS_MAX_ZERNIKE];
            double sol[BM_OPTICS_MAX_ZERNIKE];
            memset(rhs, 0, sizeof rhs);
            float zval[BM_OPTICS_MAX_ZERNIKE];
            for (uint32_t y = 0u; y < ny; y++) {
                const float yc = ((float)y - hy) * inv_r;
                const float y2 = yc * yc;
                const float *wrow = wi_b + (size_t)y * nx;
                const float *arow =
                    J->pupil_amp != NULL ? (J->pupil_amp + (size_t)y * nx)
                                         : NULL;
                for (uint32_t x = 0u; x < nx; x++) {
                    const float xc = ((float)x - hx) * inv_r;
                    if (fmaf(xc, xc, y2) <= 1.0f &&
                        (arow == NULL || arow[x] > 0.0f)) {
                        zernike_eval_all_f32(n_modes, xc, yc, zval);
                        const double wv = (double)wrow[x];
                        for (uint32_t j = 0u; j < n_modes; j++) {
                            rhs[j] += (double)zval[j] * wv;
                        }
                    }
                }
            }
            cholesky_solve_f64(J->gram_L, rhs, sol, n_modes);
            for (uint32_t j = 0u; j < n_modes; j++) {
                if (!isfinite(sol[j])) {
                    err = 1;
                    break;
                }
                co_b[j] = (float)sol[j];
            }
            if (err != 0) break;
            w_use = wi_b;
        } else {
            const float *ci_b = J->coeffs_in + (size_t)b * n_modes;
            if (!check_finite_f32_slice(ci_b, n_modes)) {
                err = 1;
                break;
            }
            float sc[BM_OPTICS_MAX_ZERNIKE];
            for (uint32_t j = 0u; j < n_modes; j++) {
                sc[j] = ci_b[j] * g_noll[j + 1u].norm_f;
            }
            float *wo_b =
                J->wf_out != NULL ? (J->wf_out + (size_t)b * hw) : w_tmp;
            const float32x4_t xstep = {0.0f, 1.0f, 2.0f, 3.0f};
            const float32x4_t ones = vdupq_n_f32(1.0f);
            const float32x4_t zeros = vdupq_n_f32(0.0f);
            for (uint32_t y = 0u; y < ny; y++) {
                const float yc = ((float)y - hy) * inv_r;
                const float32x4_t yv = vdupq_n_f32(yc);
                float *wrow = wo_b + (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x += 4u) {
                    float32x4_t xv = vmulq_n_f32(
                        vsubq_f32(vaddq_f32(vdupq_n_f32((float)x), xstep),
                                  vdupq_n_f32(hx)),
                        inv_r);
                    float32x4_t r2 = vfmaq_f32(vmulq_f32(xv, xv), yv, yv);
                    uint32x4_t mask = vcleq_f32(r2, ones);
                    float32x4_t wv = zeros;
                    if (vmaxvq_u32(mask) != 0u) {
                        wv = zernike_synth_4x_neon(n_modes, n_max, sc, xv, yv);
                        wv = vbslq_f32(mask, wv, zeros);
                    }
                    vst1q_f32(wrow + x, wv);
                }
            }
            if (!check_finite_f32_slice(wo_b, hw)) {
                err = 1;
                break;
            }
            w_use = wo_b;
        }

        // Compute A-weighted piston-removed RMS WFE over pupil only if info requested
        if (J->want_info) {
            double wsum = 0.0, asum = 0.0;
            for (uint32_t y = 0u; y < ny; y++) {
                const float yc = ((float)y - hy) * inv_r;
                const float y2 = yc * yc;
                const float *wrow = w_use + (size_t)y * nx;
                const float *arow = J->pupil_amp != NULL
                                        ? (J->pupil_amp + (size_t)y * nx)
                                        : NULL;
                for (uint32_t x = 0u; x < nx; x++) {
                    const float xc = ((float)x - hx) * inv_r;
                    if (fmaf(xc, xc, y2) <= 1.0f) {
                        double a = (arow != NULL) ? (double)arow[x] : 1.0;
                        if (a > 0.0) {
                            asum += a;
                            wsum += a * (double)wrow[x];
                        }
                    }
                }
            }
            double wmean = asum > 0.0 ? (wsum / asum) : 0.0;
            double wvar = 0.0;
            for (uint32_t y = 0u; y < ny; y++) {
                const float yc = ((float)y - hy) * inv_r;
                const float y2 = yc * yc;
                const float *wrow = w_use + (size_t)y * nx;
                const float *arow = J->pupil_amp != NULL
                                        ? (J->pupil_amp + (size_t)y * nx)
                                        : NULL;
                for (uint32_t x = 0u; x < nx; x++) {
                    const float xc = ((float)x - hx) * inv_r;
                    if (fmaf(xc, xc, y2) <= 1.0f) {
                        double a = (arow != NULL) ? (double)arow[x] : 1.0;
                        if (a > 0.0) {
                            double d = (double)wrow[x] - wmean;
                            wvar += a * d * d;
                        }
                    }
                }
            }
            rms_s += (asum > 0.0 ? sqrt(wvar / asum) : 0.0);
        }

        if (psf_b != NULL || mtf_b != NULL) {
            double st_v = 0.0, ps_v = 0.0;
            int berr = 0;
            zernike_psf_mtf_from_w(J->desc, w_use, J->pupil_amp, inv_r,
                                   J->inv_ideal, J->inv_dc, psf_b, mtf_b, pre,
                                   pim, ws, &st_v, &ps_v, &berr);
            if (berr != 0) {
                err = 1;
                break;
            }
            st_s += st_v;
            ps_s += ps_v;
        }
    }
    J->strehl_sum[tid] = st_s;
    J->rms_sum[tid] = rms_s;
    J->psf_sum[tid] = ps_s;
    J->err[tid] = err;
}

typedef struct zern_slice_job {
    const bm_optics_zernike_desc *desc;
    const float *pupil_amp;
    const float *sc_modes;
    float *psf_b;
    float *mtf_b;
    float *pre;
    float *pim;
    float *ws_all;
    size_t ws_stride;
    float inv_r;
    float inv_ideal_f;
    float inv_dc_f;
    uint32_t n_max;
    uint32_t threads;
    int err[BM_SME_MAX_THREADS];
} zern_slice_job;

static void zern_slice_pass1(void *vctx, uint32_t tid)
{
    zern_slice_job *J = (zern_slice_job *)vctx;
    const uint32_t ny = J->desc->ny, nx = J->desc->nx;
    const uint32_t ng = ny >> 2u;
    const uint32_t y0 = (uint32_t)(((uint64_t)ng * tid) / J->threads) << 2u;
    const uint32_t y1 =
        (uint32_t)(((uint64_t)ng * (tid + 1u)) / J->threads) << 2u;
    if (y0 >= y1) return;
    const float hx = 0.5f * (float)nx - 0.5f;
    const float hy = 0.5f * (float)ny - 0.5f;
    const float inv_r = J->inv_r;
    const int center_psf =
        (J->desc->flags & BM_OPTICS_ZERNIKE_UNCENTERED_PSF) == 0u;
    const float32x4_t xstep = {0.0f, 1.0f, 2.0f, 3.0f};
    const float32x4_t ones = vdupq_n_f32(1.0f);
    const float32x4_t zeros = vdupq_n_f32(0.0f);
    const float32x4_t alt_even = {1.0f, -1.0f, 1.0f, -1.0f};
    const float32x4_t alt_odd = {-1.0f, 1.0f, -1.0f, 1.0f};
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    int bad = 0;

    for (uint32_t y = y0; y < y1; y++) {
        const float yc = ((float)y - hy) * inv_r;
        const float32x4_t yv = vdupq_n_f32(yc);
        const float32x4_t y2v = vmulq_f32(yv, yv);
        const float *arow =
            J->pupil_amp != NULL ? (J->pupil_amp + (size_t)y * nx) : NULL;
        float *rr = J->pre + (size_t)y * nx;
        float *ri = J->pim + (size_t)y * nx;
        const float32x4_t sgn =
            center_psf ? (((y & 1u) == 0u) ? alt_even : alt_odd) : ones;
        for (uint32_t x = 0u; x < nx; x += 4u) {
            float32x4_t xv = vmulq_n_f32(
                vsubq_f32(vaddq_f32(vdupq_n_f32((float)x), xstep),
                          vdupq_n_f32(hx)),
                inv_r);
            uint32x4_t mask = vcleq_f32(vfmaq_f32(y2v, xv, xv), ones);
            if (vmaxvq_u32(mask) == 0u) {
                vst1q_f32(rr + x, zeros);
                vst1q_f32(ri + x, zeros);
                continue;
            }
            float32x4_t wv = zernike_synth_4x_neon(
                J->desc->n_modes, J->n_max, J->sc_modes, xv, yv);
            uint32x4_t wv_nf = vandq_u32(
                mask,
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(wv), exp_m), exp_m));
            if (vmaxvq_u32(wv_nf) != 0u) bad = 1;
            float32x4_t a = (arow != NULL) ? vld1q_f32(arow + x) : ones;
            a = vbslq_f32(mask, vmulq_f32(a, sgn), zeros);
            float32x4_t cv, sv;
            sincos_cycles_4x_neon(wv, &cv, &sv);
            vst1q_f32(rr + x, vmulq_f32(a, cv));
            vst1q_f32(ri + x, vmulq_f32(a, sv));
        }
    }
    J->err[tid] = bad;
    if (bad) return;
    fft2d_rows_4x_range(J->pre, J->pim, y0, y1, nx, 0, 1.0f,
                        J->ws_all + (size_t)tid * J->ws_stride);
}

static void zern_slice_pass2(void *vctx, uint32_t tid)
{
    zern_slice_job *J = (zern_slice_job *)vctx;
    const uint32_t ny = J->desc->ny, nx = J->desc->nx;
    const uint32_t ng = nx >> 2u;
    const uint32_t x0 = (uint32_t)(((uint64_t)ng * tid) / J->threads) << 2u;
    const uint32_t x1 =
        (uint32_t)(((uint64_t)ng * (tid + 1u)) / J->threads) << 2u;
    if (x0 >= x1) return;
    float *ws = J->ws_all + (size_t)tid * J->ws_stride;
    fft2d_cols_4x_range(J->pre, J->pim, ny, nx, x0, x1, 0, 1.0f, ws);
    const float32x4_t vinv = vdupq_n_f32(J->inv_ideal_f);
    const float32x4_t zeros = vdupq_n_f32(0.0f);
    for (uint32_t y = 0u; y < ny; y++) {
        float *rr = J->pre + (size_t)y * nx;
        float *ri = J->pim + (size_t)y * nx;
        float *po = J->psf_b ? (J->psf_b + (size_t)y * nx) : NULL;
        for (uint32_t x = x0; x < x1; x += 4u) {
            float32x4_t vr = vld1q_f32(rr + x);
            float32x4_t vi = vld1q_f32(ri + x);
            float32x4_t pv =
                vmulq_f32(vfmaq_f32(vmulq_f32(vr, vr), vi, vi), vinv);
            if (po) vst1q_f32(po + x, pv);
            if (J->mtf_b != NULL) {
                vst1q_f32(rr + x, pv);
                vst1q_f32(ri + x, zeros);
            }
        }
    }
    if (J->mtf_b != NULL) {
        fft2d_cols_4x_range(J->pre, J->pim, ny, nx, x0, x1, 0, 1.0f, ws);
    }
}

static void zern_slice_pass3(void *vctx, uint32_t tid)
{
    zern_slice_job *J = (zern_slice_job *)vctx;
    const uint32_t ny = J->desc->ny, nx = J->desc->nx;
    const uint32_t ng = ny >> 2u;
    const uint32_t y0 = (uint32_t)(((uint64_t)ng * tid) / J->threads) << 2u;
    const uint32_t y1 =
        (uint32_t)(((uint64_t)ng * (tid + 1u)) / J->threads) << 2u;
    if (y0 >= y1) return;
    fft2d_rows_4x_range(J->pre, J->pim, y0, y1, nx, 0, 1.0f,
                        J->ws_all + (size_t)tid * J->ws_stride);
    const float32x4_t vdc = vdupq_n_f32(J->inv_dc_f);
    for (uint32_t y = y0; y < y1; y++) {
        const float *rr = J->pre + (size_t)y * nx;
        const float *ri = J->pim + (size_t)y * nx;
        float *mo = J->mtf_b + (size_t)y * nx;
        for (uint32_t x = 0u; x < nx; x += 4u) {
            float32x4_t vr = vld1q_f32(rr + x);
            float32x4_t vi = vld1q_f32(ri + x);
            float32x4_t mv =
                vmulq_f32(vsqrtq_f32(vfmaq_f32(vmulq_f32(vr, vr), vi, vi)), vdc);
            vst1q_f32(mo + x, mv);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_optics_zernike_psf_range_f32(
    const bm_optics_zernike_desc *desc, const float *coeffs_in,
    const float *wavefront_in, const float *pupil_amp, float *coeffs_out,
    float *wavefront_out, float *psf_out, float *mtf_out, uint32_t b_start,
    uint32_t b_end, double *strehl_sum_out, double *rms_sum_out,
    double *psf_sum_out, uint32_t threads)
{
    if (b_start >= b_end) {
        if (strehl_sum_out) *strehl_sum_out = 0.0;
        if (rms_sum_out) *rms_sum_out = 0.0;
        if (psf_sum_out) *psf_sum_out = 0.0;
        return BM_OK;
    }
    ensure_noll_table();
    ensure_opt_twiddles();

    const uint32_t ny = desc->ny, nx = desc->nx;
    const size_t hw = (size_t)ny * (size_t)nx;
    const uint32_t b_count = b_end - b_start;

    // Validate pupil_amp and compute pupil aperture totals (sum_A, sum_A2, N_pup).
    int err = 0;
    if (pupil_amp != NULL) {
        err = merge_err_code(err, check_nonneg_f32_slice(pupil_amp, hw));
        if (err == 1) return BM_ERR_NONFINITE;
    }
    // Check primary inputs for NONFINITE before returning any RANGE error.
    if (desc->mode == BM_OPTICS_ZERNIKE_FIT) {
        if (!check_finite_f32_slice(wavefront_in + (size_t)b_start * hw,
                                    (size_t)b_count * hw)) {
            return BM_ERR_NONFINITE;
        }
    } else {
        if (!check_finite_f32_slice(
                coeffs_in + (size_t)b_start * desc->n_modes,
                (size_t)b_count * desc->n_modes)) {
            return BM_ERR_NONFINITE;
        }
    }
    if (err != 0) return err_code_to_status(err);

    const float prad =
        (desc->pupil_radius > 0.0f) ? desc->pupil_radius : 0.5f;
    const uint32_t mindim = ny < nx ? ny : nx;
    const float r_pix = 0.5f * prad * (float)mindim;
    const float inv_r = 1.0f / r_pix;
    const float hx = 0.5f * (float)nx - 0.5f;
    const float hy = 0.5f * (float)ny - 0.5f;

    double sum_a = 0.0, sum_a2 = 0.0;
    uint32_t n_pup = 0u;
    if (pupil_amp == NULL) {
        for (uint32_t y = 0u; y < ny; y++) {
            const float yc = ((float)y - hy) * inv_r;
            const float y2 = yc * yc;
            if (y2 > 1.0f) continue;
            const float dx = sqrtf(fmaxf(1.0f - y2, 0.0f)) * r_pix;
            int32_t x0 = (int32_t)floorf(hx - dx) - 1;
            int32_t x1 = (int32_t)ceilf(hx + dx) + 1;
            if (x0 < 0) x0 = 0;
            if (x1 >= (int32_t)nx) x1 = (int32_t)nx - 1;
            while (x0 <= x1) {
                const float xc = ((float)x0 - hx) * inv_r;
                if (fmaf(xc, xc, y2) <= 1.0f) break;
                x0++;
            }
            while (x1 >= x0) {
                const float xc = ((float)x1 - hx) * inv_r;
                if (fmaf(xc, xc, y2) <= 1.0f) break;
                x1--;
            }
            if (x1 >= x0) n_pup += (uint32_t)(x1 - x0 + 1);
        }
        sum_a = (double)n_pup;
        sum_a2 = (double)n_pup;
    } else {
        for (uint32_t y = 0u; y < ny; y++) {
            const float yc = ((float)y - hy) * inv_r;
            const float y2 = yc * yc;
            const float *arow = pupil_amp + (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                const float xc = ((float)x - hx) * inv_r;
                if (fmaf(xc, xc, y2) <= 1.0f) {
                    double a = (double)arow[x];
                    if (a > 0.0) {
                        n_pup++;
                        sum_a += a;
                        sum_a2 += a * a;
                    }
                }
            }
        }
    }
    if ((psf_out != NULL || mtf_out != NULL) &&
        (sum_a <= 0.0 || sum_a2 <= 0.0 || !isfinite(sum_a) ||
         !isfinite(sum_a2))) {
        return BM_ERR_RANGE;
    }

    double gram_L[BM_OPTICS_MAX_ZERNIKE * BM_OPTICS_MAX_ZERNIKE];
    if (desc->mode == BM_OPTICS_ZERNIKE_FIT) {
        if (n_pup < desc->n_modes) return BM_ERR_RANGE;
        const uint32_t J = desc->n_modes;
        memset(gram_L, 0, (size_t)J * J * sizeof(double));
        float zval[BM_OPTICS_MAX_ZERNIKE];
        for (uint32_t y = 0u; y < ny; y++) {
            const float yc = ((float)y - hy) * inv_r;
            const float y2 = yc * yc;
            const float *arow =
                pupil_amp != NULL ? (pupil_amp + (size_t)y * nx) : NULL;
            for (uint32_t x = 0u; x < nx; x++) {
                const float xc = ((float)x - hx) * inv_r;
                if (fmaf(xc, xc, y2) <= 1.0f &&
                    (arow == NULL || arow[x] > 0.0f)) {
                    zernike_eval_all_f32(J, xc, yc, zval);
                    for (uint32_t r = 0u; r < J; r++) {
                        double zr = (double)zval[r];
                        double *grow = gram_L + (size_t)r * J;
                        for (uint32_t c = 0u; c <= r; c++) {
                            grow[c] += zr * (double)zval[c];
                        }
                    }
                }
            }
        }
        if (!cholesky_f64(gram_L, J)) return BM_ERR_RANGE;
    }

    const double ideal_pk = sum_a * sum_a;
    const double inv_ideal = ideal_pk > 0.0 ? (1.0 / ideal_pk) : 0.0;
    const double dc =
        ideal_pk > 0.0 ? ((double)hw * sum_a2 / ideal_pk) : 0.0;
    const double inv_dc = dc > 0.0 ? (1.0 / dc) : 0.0;

    const int want_info =
        (strehl_sum_out != NULL || rms_sum_out != NULL || psf_sum_out != NULL);
    const size_t dim_max = nx > ny ? nx : ny;
    const uint32_t nt_pool = resolve_threads(threads, ny >> 2u, 1u);

    // Within-slice 10-core parallel fast path for SYNTH_PSF when b_count < nt_pool
    if (desc->mode == BM_OPTICS_ZERNIKE_SYNTH_PSF && !want_info &&
        wavefront_out == NULL && b_count < nt_pool && nt_pool > 1u &&
        hw >= 16384u && sum_a > 1e-12 && sum_a < 1e14 && inv_ideal > 1e-30 &&
        inv_ideal < 1e30 && inv_dc > 1e-30 && inv_dc < 1e30) {
        const size_t ws_stride = 16u * dim_max;
        const size_t tot_floats = 2u * hw + (size_t)nt_pool * ws_stride;
        int slot = -1;
        float *sc = (float *)optics_scratch_borrow(tot_floats * sizeof(float),
                                                   &slot);
        if (sc == NULL) return BM_ERR_MEMORY;
        float *pre = sc;
        float *pim = sc + hw;
        float *ws_all = pim + hw;
        const uint32_t n_max = g_noll[desc->n_modes].n;
        float sc_modes[BM_OPTICS_MAX_ZERNIKE];
        for (uint32_t bi = 0u; bi < b_count; bi++) {
            const uint32_t b = b_start + bi;
            const float *ci_b = coeffs_in + (size_t)b * desc->n_modes;
            for (uint32_t j = 0u; j < desc->n_modes; j++) {
                sc_modes[j] = ci_b[j] * g_noll[j + 1u].norm_f;
            }
            zern_slice_job sj;
            memset(&sj, 0, sizeof sj);
            sj.desc = desc;
            sj.pupil_amp = pupil_amp;
            sj.sc_modes = sc_modes;
            sj.psf_b = psf_out != NULL ? (psf_out + (size_t)b * hw) : NULL;
            sj.mtf_b = mtf_out != NULL ? (mtf_out + (size_t)b * hw) : NULL;
            sj.pre = pre;
            sj.pim = pim;
            sj.ws_all = ws_all;
            sj.ws_stride = ws_stride;
            sj.inv_r = inv_r;
            sj.inv_ideal_f = (float)inv_ideal;
            sj.inv_dc_f = (float)inv_dc;
            sj.n_max = n_max;
            sj.threads = nt_pool;
            bm_sme_pool_run(zern_slice_pass1, &sj, nt_pool);
            for (uint32_t t = 0u; t < nt_pool; t++) {
                if (sj.err[t] != 0) {
                    optics_scratch_release(slot, sc);
                    return BM_ERR_NONFINITE;
                }
            }
            bm_sme_pool_run(zern_slice_pass2, &sj, nt_pool);
            if (sj.psf_b && !check_finite_f32_slice(sj.psf_b, hw)) {
                optics_scratch_release(slot, sc);
                return BM_ERR_NONFINITE;
            }
            if (sj.mtf_b != NULL) {
                bm_sme_pool_run(zern_slice_pass3, &sj, nt_pool);
                if (!check_finite_f32_slice(sj.mtf_b, hw)) {
                    optics_scratch_release(slot, sc);
                    return BM_ERR_NONFINITE;
                }
            }
        }
        optics_scratch_release(slot, sc);
        return BM_OK;
    }

    const uint32_t nt = resolve_threads(threads, b_count, 1u);
    const size_t per_t = 3u * hw + 16u * dim_max;
    int slot = -1;
    float *sc = (float *)optics_scratch_borrow(
        (size_t)nt * per_t * sizeof(float), &slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    zern_cpu_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.coeffs_in = coeffs_in;
    job.wf_in = wavefront_in;
    job.pupil_amp = pupil_amp;
    job.coeffs_out = coeffs_out;
    job.wf_out = wavefront_out;
    job.psf_out = psf_out;
    job.mtf_out = mtf_out;
    job.gram_L = gram_L;
    job.inv_r = inv_r;
    job.inv_ideal = inv_ideal;
    job.inv_dc = inv_dc;
    job.b_start = b_start;
    job.b_count = b_count;
    job.threads = nt;
    job.want_info = want_info;
    job.scratch = sc;
    job.per_thread_floats = per_t;

    if (nt == 1u) {
        zern_cpu_worker(&job, 0u);
    } else {
        bm_sme_pool_run(zern_cpu_worker, &job, nt);
    }
    optics_scratch_release(slot, sc);

    double st_s = 0.0, rms_s = 0.0, ps_s = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        err = merge_err_code(err, job.err[t]);
        st_s += job.strehl_sum[t];
        rms_s += job.rms_sum[t];
        ps_s += job.psf_sum[t];
    }
    if (err != 0) return err_code_to_status(err);
    if (!isfinite(st_s) || !isfinite(rms_s) || !isfinite(ps_s)) {
        return BM_ERR_NONFINITE;
    }
    if (strehl_sum_out) *strehl_sum_out = st_s;
    if (rms_sum_out) *rms_sum_out = rms_s;
    if (psf_sum_out) *psf_sum_out = ps_s;
    return BM_OK;
}

bm_status bm_cpu_optics_zernike_psf_f32(
    const bm_optics_zernike_desc *desc, const float *coeffs_in,
    const float *wavefront_in, const float *pupil_amp, float *coeffs_out,
    float *wavefront_out, float *psf_out, float *mtf_out,
    const bm_optics_params *params, bm_optics_zernike_info *info)
{
    bm_status st = bm_optics_zernike_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    // Mode-specific required / forbidden pointer checks.
    if (desc->mode == BM_OPTICS_ZERNIKE_SYNTH_PSF) {
        if (coeffs_in == NULL || psf_out == NULL || wavefront_in != NULL ||
            coeffs_out != NULL) {
            return BM_ERR_ARG;
        }
    } else if (desc->mode == BM_OPTICS_ZERNIKE_FIT) {
        if (wavefront_in == NULL || coeffs_out == NULL || coeffs_in != NULL ||
            wavefront_out != NULL) {
            return BM_ERR_ARG;
        }
    } else {
        if (coeffs_in == NULL || wavefront_out == NULL ||
            wavefront_in != NULL || coeffs_out != NULL || psf_out != NULL ||
            mtf_out != NULL) {
            return BM_ERR_ARG;
        }
    }

    const size_t hw = (size_t)desc->ny * (size_t)desc->nx;
    const size_t c_bytes =
        (size_t)desc->batch * (size_t)desc->n_modes * sizeof(float);
    const size_t f_bytes = (size_t)desc->batch * hw * sizeof(float);
    const size_t a_bytes = hw * sizeof(float);

    const void *outs[4] = {coeffs_out, wavefront_out, psf_out, mtf_out};
    const size_t olen[4] = {c_bytes, f_bytes, f_bytes, f_bytes};
    const void *ins[3] = {coeffs_in, wavefront_in, pupil_amp};
    const size_t ilen[3] = {c_bytes, f_bytes, a_bytes};
    for (int i = 0; i < 4; i++) {
        if (outs[i] == NULL) continue;
        for (int j = i + 1; j < 4; j++) {
            if (outs[j] != NULL &&
                ptr_ranges_overlap(outs[i], olen[i], outs[j], olen[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int j = 0; j < 3; j++) {
            if (ins[j] != NULL &&
                ptr_ranges_overlap(outs[i], olen[i], ins[j], ilen[j])) {
                return BM_ERR_ARG;
            }
        }
    }

    const uint32_t threads = params != NULL ? params->threads : 0u;
    double st_s = 0.0, rms_s = 0.0, ps_s = 0.0;
    st = bm_cpu_optics_zernike_psf_range_f32(
        desc, coeffs_in, wavefront_in, pupil_amp, coeffs_out, wavefront_out,
        psf_out, mtf_out, 0u, desc->batch, info != NULL ? &st_s : NULL,
        info != NULL ? &rms_s : NULL, info != NULL ? &ps_s : NULL, threads);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->strehl_ratio = st_s / (double)desc->batch;
        info->rms_wfe = rms_s / (double)desc->batch;
        info->psf_sum = ps_s / (double)desc->batch;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}
