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

#include <baremetal/bem.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON boundary element engine. Emits zero SVE/SME
// instructions and links zero Apple compute frameworks. Every kernel integral
// here leaves out the 1/(4 pi) factor, which is applied once per output.

#define BEM_PI 3.14159265358979323846
#define BEM_INV_4PI 0.0795774715459476678844f
#define BEM_NM 35u
#define BEM_BLOCK 256u
#define BEM_CHUNK 8u
#define BEM_SCRATCH_SLOTS 6u
#define BEM_SCRATCH_CAP_BYTES ((size_t)1u << 30)

#define BEM_TWO_OVER_PI 0.636619772367581343f
#define BEM_PIO2_1 1.5703125f
#define BEM_PIO2_2 4.837512969970703125e-4f
#define BEM_PIO2_3 7.54978995489188216e-8f
#define BEM_SIN1 (-1.6666654611e-1f)
#define BEM_SIN2 8.3321608736e-3f
#define BEM_SIN3 (-1.9515295891e-4f)
#define BEM_COS1 4.166664568298827e-2f
#define BEM_COS2 (-1.388731625493765e-3f)
#define BEM_COS3 2.443315711809948e-5f

// ---------------------------------------------------------------------------
// Performance-Core Detection, Thread Resolution & Bounded Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_bem_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_bem_pcores = 1u;

static void detect_bem_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_BEM_MAX_THREADS) cores = BM_BEM_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_bem_pcores = cores;
}

static uint32_t bem_pcores(void)
{
    pthread_once(&g_bem_pcores_once, detect_bem_pcores);
    return g_bem_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint64_t n = requested == 0u ? bem_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : (uint32_t)n;
}

typedef struct bem_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} bem_scratch_slot;

static pthread_mutex_t g_bem_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static bem_scratch_slot g_bem_scratch[BEM_SCRATCH_SLOTS];
static size_t g_bem_scratch_total = 0u;

// Hands out a 64-byte aligned block. Blocks up to the pool cap are kept
// between calls so repeated operator applications do not fault fresh pages.
static void *bem_scratch_get(size_t bytes, int *slot_out)
{
    *slot_out = -1;
    if (bytes == 0u) bytes = 64u;
    if (bytes > SIZE_MAX - 64u) return NULL;
    bytes = (bytes + 63u) & ~(size_t)63u;
    if (bytes <= BEM_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_bem_scratch_lock);
        for (uint32_t i = 0u; i < BEM_SCRATCH_SLOTS; i++) {
            if (!g_bem_scratch[i].in_use && g_bem_scratch[i].cap >= bytes) {
                g_bem_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_bem_scratch[i].ptr;
                pthread_mutex_unlock(&g_bem_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < BEM_SCRATCH_SLOTS; i++) {
            if (g_bem_scratch[i].in_use) continue;
            size_t new_cap = bytes < 262144u ? 262144u : bytes;
            size_t cur_cap = g_bem_scratch[i].cap;
            if (g_bem_scratch_total - cur_cap + new_cap > BEM_SCRATCH_CAP_BYTES) {
                continue;
            }
            void *np = NULL;
            if (posix_memalign(&np, 64u, new_cap) != 0) np = NULL;
            if (np == NULL) break;
            free(g_bem_scratch[i].ptr);
            g_bem_scratch_total = g_bem_scratch_total - cur_cap + new_cap;
            g_bem_scratch[i].ptr = np;
            g_bem_scratch[i].cap = new_cap;
            g_bem_scratch[i].in_use = 1;
            *slot_out = (int)i;
            pthread_mutex_unlock(&g_bem_scratch_lock);
            return np;
        }
        pthread_mutex_unlock(&g_bem_scratch_lock);
    }
    void *p = NULL;
    if (posix_memalign(&p, 64u, bytes) != 0) return NULL;
    return p;
}

static void bem_scratch_put(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_bem_scratch_lock);
        g_bem_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_bem_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_bem_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_bem_scratch_lock);
    for (uint32_t i = 0u; i < BEM_SCRATCH_SLOTS; i++) {
        free(g_bem_scratch[i].ptr);
        g_bem_scratch[i].ptr = NULL;
        g_bem_scratch[i].cap = 0u;
        g_bem_scratch[i].in_use = 0;
    }
    g_bem_scratch_total = 0u;
    pthread_mutex_unlock(&g_bem_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Aliasing, Error Merging & Pure Validators
// ---------------------------------------------------------------------------

static inline int mul_ov_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a;
    const uintptr_t ub = (uintptr_t)b;
    const uintptr_t ea =
        (ua <= UINTPTR_MAX - a_bytes) ? (ua + a_bytes) : UINTPTR_MAX;
    const uintptr_t eb =
        (ub <= UINTPTR_MAX - b_bytes) ? (ub + b_bytes) : UINTPTR_MAX;
    return ua < eb && ub < ea;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline float resolve_near(float near_ratio)
{
    return near_ratio == 0.0f ? BM_BEM_DEFAULT_NEAR_RATIO : near_ratio;
}

static inline float resolve_far(float far_ratio)
{
    return far_ratio == 0.0f ? BM_BEM_DEFAULT_FAR_RATIO : far_ratio;
}

// Shared structural checks (BM_ERR_ARG), then non-finite parameters
// (BM_ERR_NONFINITE), then value domains (BM_ERR_RANGE).
static bm_status check_kernel_arg(bm_bem_kernel kernel, uint32_t n_panels,
                                  uint32_t threads)
{
    if (n_panels == 0u) return BM_ERR_ARG;
    if (kernel != BM_BEM_LAPLACE && kernel != BM_BEM_HELMHOLTZ) {
        return BM_ERR_ARG;
    }
    if (threads > BM_BEM_MAX_THREADS) return BM_ERR_ARG;
    return BM_OK;
}

static bm_status check_coefs_finite(const float *c, uint32_t count)
{
    for (uint32_t i = 0u; i < count; i++) {
        if (!isfinite(c[i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

static bm_status check_kernel_range(bm_bem_kernel kernel, uint32_t n_panels,
                                    float k, float near_ratio, float far_ratio,
                                    const float *coefs, uint32_t n_coefs)
{
    if (n_panels > BM_BEM_MAX_PANELS) return BM_ERR_RANGE;
    if (kernel == BM_BEM_LAPLACE) {
        if (k != 0.0f) return BM_ERR_RANGE;
        for (uint32_t i = 1u; i < n_coefs; i += 2u) {
            if (coefs[i] != 0.0f) return BM_ERR_RANGE;
        }
    } else if (!(k > 0.0f) || k > BM_BEM_MAX_WAVENUMBER) {
        return BM_ERR_RANGE;
    }
    const float nr = resolve_near(near_ratio);
    const float fr = resolve_far(far_ratio);
    if (!(nr >= 1.0f) || nr > 64.0f) return BM_ERR_RANGE;
    if (!(fr >= nr) || fr > 1000.0f) return BM_ERR_RANGE;
    return BM_OK;
}

static inline size_t elem_bytes(bm_bem_kernel kernel)
{
    return kernel == BM_BEM_HELMHOLTZ ? 8u : 4u;
}

bm_status bm_bem_assemble_params_check(const bm_bem_assemble_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    bm_status st = check_kernel_arg(p->kernel, p->n_panels, p->threads);
    if (st != BM_OK) return st;
    if (p->flags != 0u) return BM_ERR_ARG;
    const float f[3] = {p->wavenumber, p->near_ratio, p->far_ratio};
    if ((st = check_coefs_finite(f, 3u)) != BM_OK) return st;
    st = check_kernel_range(p->kernel, p->n_panels, p->wavenumber,
                            p->near_ratio, p->far_ratio, NULL, 0u);
    if (st != BM_OK) return st;
    size_t nn = 0u, bytes = 0u;
    if (mul_ov_sz((size_t)p->n_panels, (size_t)p->n_panels, &nn) ||
        mul_ov_sz(nn, elem_bytes(p->kernel), &bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_bem_matvec_params_check(const bm_bem_matvec_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    bm_status st = check_kernel_arg(p->kernel, p->n_panels, p->threads);
    if (st != BM_OK) return st;
    if (p->flags != 0u) return BM_ERR_ARG;
    const float c[6] = {p->alpha[0], p->alpha[1], p->beta[0],
                        p->beta[1],  p->gamma[0], p->gamma[1]};
    const float f[3] = {p->wavenumber, p->near_ratio, p->far_ratio};
    if ((st = check_coefs_finite(f, 3u)) != BM_OK) return st;
    if ((st = check_coefs_finite(c, 6u)) != BM_OK) return st;
    return check_kernel_range(p->kernel, p->n_panels, p->wavenumber,
                              p->near_ratio, p->far_ratio, c, 6u);
}

bm_status bm_bem_fmm_params_check(const bm_bem_fmm_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    bm_status st = check_kernel_arg(p->kernel, p->n_panels, p->threads);
    if (st != BM_OK) return st;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->leaf_size != 0u &&
        (p->leaf_size < BM_BEM_MIN_LEAF || p->leaf_size > BM_BEM_MAX_LEAF)) {
        return BM_ERR_ARG;
    }
    const float c[6] = {p->alpha[0], p->alpha[1], p->beta[0],
                        p->beta[1],  p->gamma[0], p->gamma[1]};
    const float f[4] = {p->wavenumber, p->near_ratio, p->far_ratio, p->theta};
    if ((st = check_coefs_finite(f, 4u)) != BM_OK) return st;
    if ((st = check_coefs_finite(c, 6u)) != BM_OK) return st;
    st = check_kernel_range(p->kernel, p->n_panels, p->wavenumber,
                            p->near_ratio, p->far_ratio, c, 6u);
    if (st != BM_OK) return st;
    if (p->theta != 0.0f && (!(p->theta > 0.0f) || p->theta > 0.95f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_bem_solve_params_check(const bm_bem_solve_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    bm_status st = check_kernel_arg(p->kernel, p->n_panels, p->threads);
    if (st != BM_OK) return st;
    const uint32_t allowed = BM_BEM_FLAG_NO_PRECOND | BM_BEM_FLAG_FIXED_ITERS;
    if ((p->flags & ~allowed) != 0u) return BM_ERR_ARG;
    if (p->restart > BM_BEM_MAX_RESTART) return BM_ERR_ARG;
    if (p->max_iters == 0u || p->max_iters > BM_BEM_MAX_ITERS) {
        return BM_ERR_ARG;
    }
    const float c[6] = {p->alpha[0], p->alpha[1], p->beta[0],
                        p->beta[1],  p->gamma[0], p->gamma[1]};
    const float f[4] = {p->wavenumber, p->near_ratio, p->far_ratio, p->rtol};
    if ((st = check_coefs_finite(f, 4u)) != BM_OK) return st;
    if ((st = check_coefs_finite(c, 6u)) != BM_OK) return st;
    st = check_kernel_range(p->kernel, p->n_panels, p->wavenumber,
                            p->near_ratio, p->far_ratio, c, 6u);
    if (st != BM_OK) return st;
    if (p->rtol != 0.0f && (!(p->rtol > 0.0f) || !(p->rtol < 1.0f))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_bem_eval_params_check(const bm_bem_eval_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    bm_status st = check_kernel_arg(p->kernel, p->n_panels, p->threads);
    if (st != BM_OK) return st;
    if (p->n_targets == 0u) return BM_ERR_ARG;
    const uint32_t allowed = BM_BEM_FLAG_FIELD | BM_BEM_FLAG_FAR_FIELD;
    if ((p->flags & ~allowed) != 0u) return BM_ERR_ARG;
    if ((p->flags & BM_BEM_FLAG_FIELD) != 0u && p->kernel != BM_BEM_LAPLACE) {
        return BM_ERR_ARG;
    }
    if ((p->flags & BM_BEM_FLAG_FAR_FIELD) != 0u &&
        p->kernel != BM_BEM_HELMHOLTZ) {
        return BM_ERR_ARG;
    }
    const float c[4] = {p->beta[0], p->beta[1], p->gamma[0], p->gamma[1]};
    const float f[3] = {p->wavenumber, p->near_ratio, p->far_ratio};
    if ((st = check_coefs_finite(f, 3u)) != BM_OK) return st;
    if ((st = check_coefs_finite(c, 4u)) != BM_OK) return st;
    st = check_kernel_range(p->kernel, p->n_panels, p->wavenumber,
                            p->near_ratio, p->far_ratio, c, 4u);
    if (st != BM_OK) return st;
    if (p->n_targets > BM_BEM_MAX_TARGETS) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Mesh Generators
// ---------------------------------------------------------------------------

uint32_t bm_bem_icosphere_count(uint32_t level)
{
    if (level > 8u) return 0u;
    return 20u << (2u * level);
}

static void ico_emit(float **out, const double *a, const double *b,
                     const double *c, uint32_t depth, double radius)
{
    if (depth == 0u) {
        float *o = *out;
        for (int i = 0; i < 3; i++) {
            o[i] = (float)(a[i] * radius);
            o[3 + i] = (float)(b[i] * radius);
            o[6 + i] = (float)(c[i] * radius);
        }
        *out = o + 9;
        return;
    }
    double ab[3], bc[3], ca[3];
    double lab = 0.0, lbc = 0.0, lca = 0.0;
    for (int i = 0; i < 3; i++) {
        ab[i] = a[i] + b[i];
        bc[i] = b[i] + c[i];
        ca[i] = c[i] + a[i];
        lab += ab[i] * ab[i];
        lbc += bc[i] * bc[i];
        lca += ca[i] * ca[i];
    }
    lab = 1.0 / sqrt(lab);
    lbc = 1.0 / sqrt(lbc);
    lca = 1.0 / sqrt(lca);
    for (int i = 0; i < 3; i++) {
        ab[i] *= lab;
        bc[i] *= lbc;
        ca[i] *= lca;
    }
    ico_emit(out, a, ab, ca, depth - 1u, radius);
    ico_emit(out, b, bc, ab, depth - 1u, radius);
    ico_emit(out, c, ca, bc, depth - 1u, radius);
    ico_emit(out, ab, bc, ca, depth - 1u, radius);
}

bm_status bm_bem_gen_icosphere_f32(float *panels_out, uint32_t level,
                                   float radius)
{
    if (panels_out == NULL || level > 8u) return BM_ERR_ARG;
    if (!isfinite(radius)) return BM_ERR_NONFINITE;
    if (!(radius > 0.0f) || radius > BM_BEM_MAX_COORD) return BM_ERR_RANGE;
    const double t = (1.0 + sqrt(5.0)) * 0.5;
    double v[12][3] = {{-1, t, 0}, {1, t, 0},  {-1, -t, 0}, {1, -t, 0},
                       {0, -1, t}, {0, 1, t},  {0, -1, -t}, {0, 1, -t},
                       {t, 0, -1}, {t, 0, 1},  {-t, 0, -1}, {-t, 0, 1}};
    static const uint8_t f[20][3] = {
        {0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
        {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
        {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1}};
    for (int i = 0; i < 12; i++) {
        const double l =
            1.0 / sqrt(v[i][0] * v[i][0] + v[i][1] * v[i][1] + v[i][2] * v[i][2]);
        v[i][0] *= l;
        v[i][1] *= l;
        v[i][2] *= l;
    }
    float *out = panels_out;
    for (int i = 0; i < 20; i++) {
        ico_emit(&out, v[f[i][0]], v[f[i][1]], v[f[i][2]], level,
                 (double)radius);
    }
    return BM_OK;
}

bm_status bm_bem_gen_torus_f32(float *panels_out, uint32_t n_u, uint32_t n_v,
                               float major_radius, float minor_radius)
{
    if (panels_out == NULL || n_u < 3u || n_v < 3u || n_u > 65535u ||
        n_v > 65535u) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)n_u * (uint64_t)n_v * 2u > (uint64_t)BM_BEM_MAX_PANELS) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(major_radius) || !isfinite(minor_radius)) {
        return BM_ERR_NONFINITE;
    }
    if (!(minor_radius > 0.0f) || !(major_radius > minor_radius) ||
        major_radius + minor_radius > BM_BEM_MAX_COORD) {
        return BM_ERR_RANGE;
    }
    const double R = major_radius, r = minor_radius;
    float *out = panels_out;
    for (uint32_t i = 0u; i < n_u; i++) {
        const uint32_t i1 = i + 1u == n_u ? 0u : i + 1u;
        const double p0 = 2.0 * BEM_PI * (double)i / (double)n_u;
        const double p1 = 2.0 * BEM_PI * (double)i1 / (double)n_u;
        const double cp[2] = {cos(p0), cos(p1)}, sp[2] = {sin(p0), sin(p1)};
        for (uint32_t j = 0u; j < n_v; j++) {
            const uint32_t j1 = j + 1u == n_v ? 0u : j + 1u;
            const double q0 = 2.0 * BEM_PI * (double)j / (double)n_v;
            const double q1 = 2.0 * BEM_PI * (double)j1 / (double)n_v;
            const double cq[2] = {cos(q0), cos(q1)}, sq[2] = {sin(q0), sin(q1)};
            float c[4][3];
            static const int iu[4] = {0, 1, 1, 0}, iv[4] = {0, 0, 1, 1};
            for (int k = 0; k < 4; k++) {
                const double w = R + r * cq[iv[k]];
                c[k][0] = (float)(w * cp[iu[k]]);
                c[k][1] = (float)(w * sp[iu[k]]);
                c[k][2] = (float)(r * sq[iv[k]]);
            }
            static const int tri[2][3] = {{0, 1, 2}, {0, 2, 3}};
            for (int t = 0; t < 2; t++) {
                for (int k = 0; k < 3; k++) {
                    out[3 * k] = c[tri[t][k]][0];
                    out[3 * k + 1] = c[tri[t][k]][1];
                    out[3 * k + 2] = c[tri[t][k]][2];
                }
                out += 9;
            }
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Scalar & NEON Math (identical operation order in both forms)
// ---------------------------------------------------------------------------

// sin and cos of x by reduction modulo pi/2 in three parts and degree-7/8
// minimax polynomials. The reduced argument is clamped so that arguments far
// past float phase resolution still produce bounded values.
static inline void bem_sincos(float x, float *s_out, float *c_out)
{
    const float j = rintf(x * BEM_TWO_OVER_PI);
    float y = ((x - j * BEM_PIO2_1) - j * BEM_PIO2_2) - j * BEM_PIO2_3;
    y = fminf(fmaxf(y, -0.8f), 0.8f);
    const float z = y * y;
    const float ps = y + y * z * (BEM_SIN1 + z * (BEM_SIN2 + z * BEM_SIN3));
    const float pc =
        (1.0f - 0.5f * z) + z * z * (BEM_COS1 + z * (BEM_COS2 + z * BEM_COS3));
    const float jq = fminf(fmaxf(j - 4.0f * floorf(j * 0.25f), 0.0f), 3.0f);
    const int q = (int)jq;
    const float s0 = (q & 1) ? pc : ps;
    const float c0 = (q & 1) ? ps : pc;
    *s_out = (q & 2) ? -s0 : s0;
    *c_out = ((q + 1) & 2) ? -c0 : c0;
}

static inline void bem_sincos4(float32x4_t x, float32x4_t *s_out,
                               float32x4_t *c_out)
{
    const float32x4_t j = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(BEM_TWO_OVER_PI)));
    float32x4_t y = vsubq_f32(x, vmulq_f32(j, vdupq_n_f32(BEM_PIO2_1)));
    y = vsubq_f32(y, vmulq_f32(j, vdupq_n_f32(BEM_PIO2_2)));
    y = vsubq_f32(y, vmulq_f32(j, vdupq_n_f32(BEM_PIO2_3)));
    y = vminq_f32(vmaxq_f32(y, vdupq_n_f32(-0.8f)), vdupq_n_f32(0.8f));
    const float32x4_t z = vmulq_f32(y, y);
    float32x4_t ps = vmulq_f32(z, vdupq_n_f32(BEM_SIN3));
    ps = vaddq_f32(vdupq_n_f32(BEM_SIN2), ps);
    ps = vmulq_f32(z, ps);
    ps = vaddq_f32(vdupq_n_f32(BEM_SIN1), ps);
    ps = vaddq_f32(y, vmulq_f32(vmulq_f32(y, z), ps));
    float32x4_t pc = vmulq_f32(z, vdupq_n_f32(BEM_COS3));
    pc = vaddq_f32(vdupq_n_f32(BEM_COS2), pc);
    pc = vmulq_f32(z, pc);
    pc = vaddq_f32(vdupq_n_f32(BEM_COS1), pc);
    pc = vaddq_f32(vsubq_f32(vdupq_n_f32(1.0f), vmulq_f32(vdupq_n_f32(0.5f), z)),
                   vmulq_f32(vmulq_f32(z, z), pc));
    float32x4_t jq = vsubq_f32(
        j, vmulq_f32(vdupq_n_f32(4.0f),
                     vrndmq_f32(vmulq_f32(j, vdupq_n_f32(0.25f)))));
    jq = vminq_f32(vmaxq_f32(jq, vdupq_n_f32(0.0f)), vdupq_n_f32(3.0f));
    const int32x4_t q = vcvtq_s32_f32(jq);
    const uint32x4_t swap = vtstq_s32(q, vdupq_n_s32(1));
    const uint32x4_t neg_s = vtstq_s32(q, vdupq_n_s32(2));
    const uint32x4_t neg_c =
        vtstq_s32(vaddq_s32(q, vdupq_n_s32(1)), vdupq_n_s32(2));
    const float32x4_t s0 = vbslq_f32(swap, pc, ps);
    const float32x4_t c0 = vbslq_f32(swap, ps, pc);
    *s_out = vbslq_f32(neg_s, vnegq_f32(s0), s0);
    *c_out = vbslq_f32(neg_c, vnegq_f32(c0), c0);
}

// x - sin(x) free of cancellation: sin(x) - x.
static inline float sin_minus_x(float x, float s)
{
    if (fabsf(x) < 0.5f) {
        const float z = x * x;
        return x * z *
               (-1.0f / 6.0f +
                z * (1.0f / 120.0f + z * (-1.0f / 5040.0f + z * (1.0f / 362880.0f))));
    }
    return s - x;
}

// sin(x) - x cos(x) free of cancellation.
static inline float sin_minus_xcos(float x, float s, float c)
{
    if (fabsf(x) < 0.5f) {
        const float z = x * x;
        return x * z *
               (1.0f / 3.0f +
                z * (-1.0f / 30.0f + z * (1.0f / 840.0f + z * (-1.0f / 45360.0f))));
    }
    return s - x * c;
}

static inline float dot3(const float *a, const float *b)
{
    return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
}

static inline void cross3(const float *a, const float *b, float *o)
{
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

static inline void cmul(float ar, float ai, float br, float bi, float *or_,
                        float *oi)
{
    *or_ = ar * br - ai * bi;
    *oi = ar * bi + ai * br;
}

// ---------------------------------------------------------------------------
// Panel Geometry (identical formula on the GPU)
// ---------------------------------------------------------------------------

// Structure-of-arrays panel data: centroid, normal, area, longest edge,
// and squared near / far tier radii.
typedef struct bem_geo {
    uint32_t n;
    float *cx, *cy, *cz;
    float *nx, *ny, *nz;
    float *area, *edge, *near2, *far2;
} bem_geo;

#define BEM_GEO_FLOATS 10u

typedef struct bem_kc {
    int helm;
    float k;
    float near_ratio;
    float far_ratio;
} bem_kc;

// Returns 0 for a usable panel, 1 for a non-finite vertex, 2 for a range
// failure (coordinate past BM_BEM_MAX_COORD or area below BM_BEM_MIN_AREA).
static int panel_prep(const float *v, const bem_kc *kc, float *c, float *n,
                      float *area, float *edge, float *near2, float *far2)
{
    for (int i = 0; i < 9; i++) {
        if (!isfinite(v[i])) return 1;
    }
    for (int i = 0; i < 9; i++) {
        if (fabsf(v[i]) > BM_BEM_MAX_COORD) return 2;
    }
    const float e1[3] = {v[3] - v[0], v[4] - v[1], v[5] - v[2]};
    const float e2[3] = {v[6] - v[0], v[7] - v[1], v[8] - v[2]};
    const float e3[3] = {v[6] - v[3], v[7] - v[4], v[8] - v[5]};
    float cr[3];
    cross3(e1, e2, cr);
    const float mx = fmaxf(fmaxf(fabsf(cr[0]), fabsf(cr[1])), fabsf(cr[2]));
    if (!(mx > 0.0f)) return 2;
    const float u[3] = {cr[0] / mx, cr[1] / mx, cr[2] / mx};
    const float ul = sqrtf(dot3(u, u));
    const float a = 0.5f * mx * ul;
    if (!isfinite(a) || !(a >= BM_BEM_MIN_AREA)) return 2;
    n[0] = u[0] / ul;
    n[1] = u[1] / ul;
    n[2] = u[2] / ul;
    const float third = 1.0f / 3.0f;
    c[0] = ((v[0] + v[3]) + v[6]) * third;
    c[1] = ((v[1] + v[4]) + v[7]) * third;
    c[2] = ((v[2] + v[5]) + v[8]) * third;
    const float l2 = fmaxf(fmaxf(dot3(e1, e1), dot3(e2, e2)), dot3(e3, e3));
    const float h = sqrtf(l2);
    *area = a;
    *edge = h;
    const float tn = kc->near_ratio * h, tf = kc->far_ratio * h;
    *near2 = tn * tn;
    *far2 = tf * tf;
    return 0;
}

typedef struct geo_job {
    const float *panels;
    bem_geo *g;
    const bem_kc *kc;
    uint32_t parts;
    _Atomic int bad;
} geo_job;

static void geo_part(void *ctx, uint32_t idx)
{
    geo_job *job = (geo_job *)ctx;
    bem_geo *g = job->g;
    const uint32_t n = g->n;
    const uint32_t lo = (uint32_t)(((uint64_t)n * idx) / job->parts);
    const uint32_t hi = (uint32_t)(((uint64_t)n * (idx + 1u)) / job->parts);
    int bad = 0;
    for (uint32_t j = lo; j < hi; j++) {
        float c[3], nn[3];
        const int r = panel_prep(job->panels + (size_t)9u * j, job->kc, c, nn,
                                 &g->area[j], &g->edge[j], &g->near2[j],
                                 &g->far2[j]);
        if (r != 0) {
            bad |= r;
            g->cx[j] = g->cy[j] = g->cz[j] = 0.0f;
            g->nx[j] = g->ny[j] = g->nz[j] = 0.0f;
            g->area[j] = g->edge[j] = g->near2[j] = g->far2[j] = 0.0f;
            continue;
        }
        g->cx[j] = c[0];
        g->cy[j] = c[1];
        g->cz[j] = c[2];
        g->nx[j] = nn[0];
        g->ny[j] = nn[1];
        g->nz[j] = nn[2];
    }
    if (bad != 0) atomic_fetch_or_explicit(&job->bad, bad, memory_order_relaxed);
}

static void geo_bind(bem_geo *g, float *block, uint32_t n)
{
    g->n = n;
    g->cx = block;
    g->cy = block + (size_t)n;
    g->cz = block + (size_t)2u * n;
    g->nx = block + (size_t)3u * n;
    g->ny = block + (size_t)4u * n;
    g->nz = block + (size_t)5u * n;
    g->area = block + (size_t)6u * n;
    g->edge = block + (size_t)7u * n;
    g->near2 = block + (size_t)8u * n;
    g->far2 = block + (size_t)9u * n;
}

// Fills g (bound to caller storage) and reports NONFINITE before RANGE.
static bm_status geo_build(const float *panels, bem_geo *g, const bem_kc *kc,
                           uint32_t threads)
{
    geo_job job;
    job.panels = panels;
    job.g = g;
    job.kc = kc;
    job.parts = resolve_threads(threads, g->n, 4096u);
    atomic_init(&job.bad, 0);
    if (job.parts <= 1u) {
        geo_part(&job, 0u);
    } else {
        bm_sme_pool_run(geo_part, &job, job.parts);
    }
    const int bad = atomic_load(&job.bad);
    if (bad & 1) return BM_ERR_NONFINITE;
    if (bad & 2) return BM_ERR_RANGE;
    return BM_OK;
}

static bm_status values_finite(const float *v, size_t count)
{
    uint32x4_t ok = vdupq_n_u32(0xffffffffu);
    const float32x4_t inf = vdupq_n_f32(INFINITY);
    size_t i = 0u;
    for (; i + 4u <= count; i += 4u) {
        ok = vandq_u32(ok, vcltq_f32(vabsq_f32(vld1q_f32(v + i)), inf));
    }
    int good = vminvq_u32(ok) != 0u;
    for (; i < count; i++) good &= isfinite(v[i]) ? 1 : 0;
    return good ? BM_OK : BM_ERR_NONFINITE;
}

static int all_finite(const float *v, size_t count)
{
    return values_finite(v, count) == BM_OK;
}

// ---------------------------------------------------------------------------
// Exact Flat-Triangle Laplace Integrals (scaled local coordinates)
// ---------------------------------------------------------------------------

// p[k] holds vertex k relative to the observation point, divided by the
// panel's longest edge; n is the length-1 normal. Returns int 1/r dS in the
// same units and the signed solid angle omega (the double-layer integral is
// -omega).
static void lap_exact(const float p[3][3], const float *n, float *iv,
                      float *om)
{
    const float hh = -dot3(p[0], n);
    const float ah = fabsf(hh);
    float acc = 0.0f;
    for (int e = 0; e < 3; e++) {
        const float *pa = p[e];
        const float *pb = p[e == 2 ? 0 : e + 1];
        float s[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        const float L = sqrtf(dot3(s, s));
        if (!(L > 0.0f)) continue;
        s[0] /= L;
        s[1] /= L;
        s[2] /= L;
        float m[3];
        cross3(s, n, m);
        const float lp = dot3(pb, s), lm = dot3(pa, s), t0 = dot3(pa, m);
        const float r02 = t0 * t0 + hh * hh;
        if (!(r02 > 1.0e-30f)) continue;
        const float r0 = sqrtf(r02);
        const float rp = sqrtf(lp * lp + r02), rm = sqrtf(lm * lm + r02);
        const float f = asinhf(lp / r0) - asinhf(lm / r0);
        const float be = atanf(t0 * lp / (r02 + ah * rp)) -
                         atanf(t0 * lm / (r02 + ah * rm));
        acc += t0 * f - ah * be;
    }
    *iv = acc;
    const float la = sqrtf(dot3(p[0], p[0]));
    const float lb = sqrtf(dot3(p[1], p[1]));
    const float lc = sqrtf(dot3(p[2], p[2]));
    float bc[3];
    cross3(p[1], p[2], bc);
    const float num = dot3(p[0], bc);
    const float den = ((la * lb * lc + dot3(p[0], p[1]) * lc) +
                       dot3(p[0], p[2]) * lb) +
                      dot3(p[1], p[2]) * la;
    *om = 2.0f * atan2f(num, den);
}

// Gradients (with respect to the observation point, scaled units) of the
// 1/r integral and of the solid angle; same inputs as lap_exact.
static void lap_exact_grad(const float p[3][3], const float *n, float *gi,
                           float *go)
{
    const float hh = -dot3(p[0], n);
    const float ah = fabsf(hh);
    float g[3] = {0.0f, 0.0f, 0.0f};
    float bsum = 0.0f;
    float o[3] = {0.0f, 0.0f, 0.0f};
    for (int e = 0; e < 3; e++) {
        const float *pa = p[e];
        const float *pb = p[e == 2 ? 0 : e + 1];
        float s[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        const float L = sqrtf(dot3(s, s));
        if (L > 0.0f) {
            s[0] /= L;
            s[1] /= L;
            s[2] /= L;
            float m[3];
            cross3(s, n, m);
            const float lp = dot3(pb, s), lm = dot3(pa, s), t0 = dot3(pa, m);
            const float r02 = t0 * t0 + hh * hh;
            if (r02 > 1.0e-30f) {
                const float r0 = sqrtf(r02);
                const float rp = sqrtf(lp * lp + r02), rm = sqrtf(lm * lm + r02);
                const float f = asinhf(lp / r0) - asinhf(lm / r0);
                const float be = atanf(t0 * lp / (r02 + ah * rp)) -
                                 atanf(t0 * lm / (r02 + ah * rm));
                g[0] -= m[0] * f;
                g[1] -= m[1] * f;
                g[2] -= m[2] * f;
                bsum += be;
            }
        }
        const float la = sqrtf(dot3(pa, pa)), lb = sqrtf(dot3(pb, pb));
        float ab[3];
        cross3(pa, pb, ab);
        const float den = la * lb * (la * lb + dot3(pa, pb));
        if (den != 0.0f) {
            const float sc = (la + lb) / den;
            o[0] += ab[0] * sc;
            o[1] += ab[1] * sc;
            o[2] += ab[2] * sc;
        }
    }
    const float sg = hh > 0.0f ? 1.0f : (hh < 0.0f ? -1.0f : 0.0f);
    gi[0] = g[0] - n[0] * (sg * bsum);
    gi[1] = g[1] - n[1] * (sg * bsum);
    gi[2] = g[2] - n[2] * (sg * bsum);
    go[0] = o[0];
    go[1] = o[1];
    go[2] = o[2];
}

// ---------------------------------------------------------------------------
// Tiered Panel Integration
// ---------------------------------------------------------------------------

static const float k_dun_b[7][3] = {
    {0.333333333333333f, 0.333333333333333f, 0.333333333333333f},
    {0.059715871789770f, 0.470142064105115f, 0.470142064105115f},
    {0.470142064105115f, 0.059715871789770f, 0.470142064105115f},
    {0.470142064105115f, 0.470142064105115f, 0.059715871789770f},
    {0.797426985353087f, 0.101286507323456f, 0.101286507323456f},
    {0.101286507323456f, 0.797426985353087f, 0.101286507323456f},
    {0.101286507323456f, 0.101286507323456f, 0.797426985353087f}};
static const float k_dun_w[7] = {0.225f,
                                 0.132394152788506f,
                                 0.132394152788506f,
                                 0.132394152788506f,
                                 0.125939180544827f,
                                 0.125939180544827f,
                                 0.125939180544827f};
static const float k_tri3_b[3][3] = {{0.666666666666667f, 0.166666666666667f,
                                      0.166666666666667f},
                                     {0.166666666666667f, 0.666666666666667f,
                                      0.166666666666667f},
                                     {0.166666666666667f, 0.166666666666667f,
                                      0.666666666666667f}};
static const float k_gl8_x[8] = {-0.960289856497536f, -0.796666477413627f,
                                 -0.525532409916329f, -0.183434642495650f,
                                 0.183434642495650f,  0.525532409916329f,
                                 0.796666477413627f,  0.960289856497536f};
static const float k_gl8_w[8] = {0.101228536290376f, 0.222381034453374f,
                                 0.313706645877887f, 0.362683783378362f,
                                 0.362683783378362f, 0.313706645877887f,
                                 0.222381034453374f, 0.101228536290376f};

// Single- and double-layer integrals of one panel seen from x, without the
// 1/(4 pi) factor: s = int G dS, d = int dG/dn_y dS with G = exp(ikr)/r.
typedef struct bem_pair {
    float sr, si, dr, di;
} bem_pair;

// Vertices of panel v relative to the observation point, in units of the
// panel's longest edge. When the observation point is the centroid of panel
// xv, the offsets are summed from vertex-to-vertex differences, whose
// rounding error scales with the panels rather than with the coordinates, so
// the height of the point above a nearly coplanar neighbour keeps its
// precision.
static void scaled_local(const float *v, const float *x, const float *xv,
                         float inv_h, float p[3][3])
{
    if (xv != NULL) {
        const float s = inv_h * (1.0f / 3.0f);
        for (int k = 0; k < 3; k++) {
            for (int a = 0; a < 3; a++) {
                const float t = v[3 * k + a];
                p[k][a] = (((t - xv[a]) + (t - xv[3 + a])) + (t - xv[6 + a])) * s;
            }
        }
        return;
    }
    for (int k = 0; k < 3; k++) {
        p[k][0] = (v[3 * k] - x[0]) * inv_h;
        p[k][1] = (v[3 * k + 1] - x[1]) * inv_h;
        p[k][2] = (v[3 * k + 2] - x[2]) * inv_h;
    }
}

static bem_pair pair_self(const bem_geo *g, const float *panels, uint32_t j,
                          const bem_kc *kc)
{
    bem_pair out = {0.0f, 0.0f, 0.0f, 0.0f};
    const float h = g->edge[j];
    const float inv_h = 1.0f / h;
    const float x[3] = {g->cx[j], g->cy[j], g->cz[j]};
    const float n[3] = {g->nx[j], g->ny[j], g->nz[j]};
    float p[3][3];
    scaled_local(panels + (size_t)9u * j, x, panels + (size_t)9u * j, inv_h, p);
    float iv = 0.0f, om = 0.0f;
    lap_exact(p, n, &iv, &om);
    out.sr = iv * h;
    if (!kc->helm) return out;
    const float k = kc->k;
    const float kh = k * h;
    const float inv_k = 1.0f / k;
    float accr = 0.0f, acci = 0.0f;
    for (int e = 0; e < 3; e++) {
        const float *pa = p[e];
        const float *pb = p[e == 2 ? 0 : e + 1];
        float s[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        const float L = sqrtf(dot3(s, s));
        if (!(L > 0.0f)) continue;
        s[0] /= L;
        s[1] /= L;
        s[2] /= L;
        float m[3];
        cross3(s, n, m);
        const float lp = dot3(pb, s), lm = dot3(pa, s), t0 = dot3(pa, m);
        if (!(t0 > 0.0f)) continue;
        const float fp = atan2f(lp, t0), fm = atan2f(lm, t0);
        const float half = 0.5f * (fp - fm), mid = 0.5f * (fp + fm);
        for (int q = 0; q < 8; q++) {
            const float ph = mid + half * k_gl8_x[q];
            const float xk = kh * (t0 / cosf(ph));
            float sh, ch;
            bem_sincos(0.5f * xk, &sh, &ch);
            const float sx = 2.0f * sh * ch;
            const float wq = half * k_gl8_w[q];
            accr += wq * (sin_minus_x(xk, sx) * inv_k);
            acci += wq * ((2.0f * sh * sh) * inv_k);
        }
    }
    out.sr += accr;
    out.si = acci;
    return out;
}

static bem_pair pair_near(const bem_geo *g, const float *panels, uint32_t j,
                          const float *x, const float *xv, const bem_kc *kc)
{
    bem_pair out = {0.0f, 0.0f, 0.0f, 0.0f};
    const float h = g->edge[j];
    const float inv_h = 1.0f / h;
    const float n[3] = {g->nx[j], g->ny[j], g->nz[j]};
    float p[3][3];
    scaled_local(panels + (size_t)9u * j, x, xv, inv_h, p);
    float iv = 0.0f, om = 0.0f;
    lap_exact(p, n, &iv, &om);
    out.sr = iv * h;
    out.dr = -om;
    if (!kc->helm) return out;
    const float kh = kc->k * h;
    float ssr = 0.0f, ssi = 0.0f, sdr = 0.0f, sdi = 0.0f;
    for (int q = 0; q < 7; q++) {
        float pq[3];
        for (int a = 0; a < 3; a++) {
            pq[a] = (k_dun_b[q][0] * p[0][a] + k_dun_b[q][1] * p[1][a]) +
                    k_dun_b[q][2] * p[2][a];
        }
        const float rs = sqrtf(dot3(pq, pq));
        if (!(rs > 0.0f)) continue;
        const float inv_rs = 1.0f / rs;
        const float xk = kh * rs;
        float sh, ch;
        bem_sincos(0.5f * xk, &sh, &ch);
        const float sx = 2.0f * sh * ch;
        const float omc = 2.0f * sh * sh;
        const float cx = 1.0f - omc;
        const float w = k_dun_w[q];
        ssr += w * (-omc * inv_rs);
        ssi += w * (sx * inv_rs);
        const float cosv = -dot3(pq, n) * inv_rs;
        const float u = (cosv * inv_rs) * inv_rs;
        sdr += w * (u * (xk * sx - omc));
        sdi += w * (u * sin_minus_xcos(xk, sx, cx));
    }
    const float a = g->area[j];
    const float a1 = a * inv_h;
    const float a2 = a1 * inv_h;
    out.sr += ssr * a1;
    out.si = ssi * a1;
    out.dr += sdr * a2;
    out.di = sdi * a2;
    return out;
}

static inline void point_kernel(const float *R, const float *n, float w,
                                const bem_kc *kc, bem_pair *acc)
{
    const float r2 = dot3(R, R);
    const float inv_r = 1.0f / sqrtf(r2);
    const float a = w * inv_r;
    const float u = (dot3(R, n) * inv_r) * inv_r;
    if (!kc->helm) {
        acc->sr += a;
        acc->dr += u * a;
        return;
    }
    const float kr = kc->k * (r2 * inv_r);
    float sn, cs;
    bem_sincos(kr, &sn, &cs);
    acc->sr += a * cs;
    acc->si += a * sn;
    const float ua = u * a;
    acc->dr += ua * (cs + kr * sn);
    acc->di += ua * (sn - kr * cs);
}

static bem_pair pair_mid3(const bem_geo *g, const float *panels, uint32_t j,
                          const float *x, const bem_kc *kc)
{
    bem_pair out = {0.0f, 0.0f, 0.0f, 0.0f};
    const float *v = panels + (size_t)9u * j;
    const float n[3] = {g->nx[j], g->ny[j], g->nz[j]};
    const float w = g->area[j] * (1.0f / 3.0f);
    for (int q = 0; q < 3; q++) {
        float R[3];
        for (int a = 0; a < 3; a++) {
            const float y = (k_tri3_b[q][0] * v[a] + k_tri3_b[q][1] * v[3 + a]) +
                            k_tri3_b[q][2] * v[6 + a];
            R[a] = x[a] - y;
        }
        point_kernel(R, n, w, kc, &out);
    }
    return out;
}

static inline bem_pair pair_mid1(const bem_geo *g, uint32_t j, const float *x,
                                 const bem_kc *kc)
{
    bem_pair out = {0.0f, 0.0f, 0.0f, 0.0f};
    const float R[3] = {x[0] - g->cx[j], x[1] - g->cy[j], x[2] - g->cz[j]};
    const float n[3] = {g->nx[j], g->ny[j], g->nz[j]};
    point_kernel(R, n, g->area[j], kc, &out);
    return out;
}

// Full tier selection for panel j seen from x; self marks x as panel j's own
// collocation point, and xv (or NULL) holds the vertices of the panel whose
// centroid x is.
static bem_pair pair_eval(const bem_geo *g, const float *panels, uint32_t j,
                          const float *x, const float *xv, int self,
                          const bem_kc *kc)
{
    if (self) return pair_self(g, panels, j, kc);
    const float dx = x[0] - g->cx[j], dy = x[1] - g->cy[j],
                dz = x[2] - g->cz[j];
    const float d2 = (dx * dx + dy * dy) + dz * dz;
    if (d2 < g->near2[j]) return pair_near(g, panels, j, x, xv, kc);
    if (d2 < g->far2[j]) return pair_mid3(g, panels, j, x, kc);
    return pair_mid1(g, j, x, kc);
}

// Gradient (with respect to x) of the Laplace single- and double-layer
// integrals of panel j: gs = grad int 1/r dS, gd = grad int (R.n)/r^3 dS.
static void pair_grad_lap(const bem_geo *g, const float *panels, uint32_t j,
                          const float *x, float *gs, float *gd)
{
    const float n[3] = {g->nx[j], g->ny[j], g->nz[j]};
    const float dx = x[0] - g->cx[j], dy = x[1] - g->cy[j],
                dz = x[2] - g->cz[j];
    const float d2 = (dx * dx + dy * dy) + dz * dz;
    gs[0] = gs[1] = gs[2] = 0.0f;
    gd[0] = gd[1] = gd[2] = 0.0f;
    if (d2 < g->near2[j]) {
        const float h = g->edge[j];
        const float inv_h = 1.0f / h;
        float p[3][3];
        scaled_local(panels + (size_t)9u * j, x, NULL, inv_h, p);
        float gi[3], go[3];
        lap_exact_grad(p, n, gi, go);
        for (int a = 0; a < 3; a++) {
            gs[a] = gi[a];
            gd[a] = -go[a] * inv_h;
        }
        return;
    }
    const float *v = panels + (size_t)9u * j;
    const int nq = d2 < g->far2[j] ? 3 : 1;
    const float w = nq == 3 ? g->area[j] * (1.0f / 3.0f) : g->area[j];
    for (int q = 0; q < nq; q++) {
        float R[3];
        for (int a = 0; a < 3; a++) {
            const float y =
                nq == 3 ? (k_tri3_b[q][0] * v[a] + k_tri3_b[q][1] * v[3 + a]) +
                              k_tri3_b[q][2] * v[6 + a]
                        : (a == 0 ? g->cx[j] : (a == 1 ? g->cy[j] : g->cz[j]));
            R[a] = x[a] - y;
        }
        const float r2 = dot3(R, R);
        const float inv_r = 1.0f / sqrtf(r2);
        const float rh[3] = {R[0] * inv_r, R[1] * inv_r, R[2] * inv_r};
        const float a = (w * inv_r) * inv_r;
        const float cosv = dot3(rh, n);
        for (int c = 0; c < 3; c++) {
            gs[c] -= a * rh[c];
            gd[c] += (a * inv_r) * (n[c] - 3.0f * cosv * rh[c]);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Call Workspace: Geometry + Density Weights
// ---------------------------------------------------------------------------

// Density weights per source panel j (planar complex; imaginary halves stay
// zero for Laplace): bs = beta sigma_j, gd = gamma mu_j, and the area-scaled
// sw = A_j bs, dw = A_j gd used by the centroid tier.
typedef struct bem_ws {
    bem_geo g;
    float *bsr, *bsi, *gdr, *gdi;
    float *swr, *swi, *dwr, *dwi;
    float *extra;
    void *block;
    int slot;
} bem_ws;

#define BEM_WS_FLOATS (BEM_GEO_FLOATS + 8u)

static bm_status ws_open(bem_ws *ws, const float *panels, uint32_t n,
                         const bem_kc *kc, uint32_t threads,
                         size_t extra_floats)
{
    memset(ws, 0, sizeof *ws);
    ws->slot = -1;
    size_t floats = 0u, bytes = 0u;
    if (mul_ov_sz((size_t)n, BEM_WS_FLOATS, &floats) ||
        floats > SIZE_MAX - extra_floats ||
        mul_ov_sz(floats + extra_floats, sizeof(float), &bytes)) {
        return BM_ERR_RANGE;
    }
    float *block = (float *)bem_scratch_get(bytes, &ws->slot);
    if (block == NULL) return BM_ERR_MEMORY;
    ws->block = block;
    geo_bind(&ws->g, block, n);
    float *w = block + (size_t)BEM_GEO_FLOATS * n;
    ws->bsr = w;
    ws->bsi = w + (size_t)n;
    ws->gdr = w + (size_t)2u * n;
    ws->gdi = w + (size_t)3u * n;
    ws->swr = w + (size_t)4u * n;
    ws->swi = w + (size_t)5u * n;
    ws->dwr = w + (size_t)6u * n;
    ws->dwi = w + (size_t)7u * n;
    ws->extra = extra_floats > 0u ? w + (size_t)8u * n : NULL;
    return geo_build(panels, &ws->g, kc, threads);
}

static void ws_close(bem_ws *ws)
{
    if (ws->block != NULL) bem_scratch_put(ws->slot, ws->block);
    ws->block = NULL;
}

static void ws_weights(bem_ws *ws, const float *sigma, const float *mu,
                       const float beta[2], const float gamma[2], int helm)
{
    const uint32_t n = ws->g.n;
    const int use_s = sigma != NULL && (beta[0] != 0.0f || beta[1] != 0.0f);
    const int use_d = mu != NULL && (gamma[0] != 0.0f || gamma[1] != 0.0f);
    for (uint32_t j = 0u; j < n; j++) {
        float br = 0.0f, bi = 0.0f, gr = 0.0f, gi = 0.0f;
        if (helm) {
            if (use_s) cmul(beta[0], beta[1], sigma[2u * j], sigma[2u * j + 1u], &br, &bi);
            if (use_d) cmul(gamma[0], gamma[1], mu[2u * j], mu[2u * j + 1u], &gr, &gi);
        } else {
            if (use_s) br = beta[0] * sigma[j];
            if (use_d) gr = gamma[0] * mu[j];
        }
        const float a = ws->g.area[j];
        ws->bsr[j] = br;
        ws->bsi[j] = bi;
        ws->gdr[j] = gr;
        ws->gdi[j] = gi;
        ws->swr[j] = a * br;
        ws->swi[j] = a * bi;
        ws->dwr[j] = a * gr;
        ws->dwi[j] = a * gi;
    }
}

// ---------------------------------------------------------------------------
// Row Sums: one observation point against every source panel
// ---------------------------------------------------------------------------

static inline void slow_add(const bem_ws *ws, const float *panels, uint32_t j,
                            const float *x, uint32_t self, const bem_kc *kc,
                            double *ar, double *ai)
{
    const float *xv = self != UINT32_MAX ? panels + (size_t)9u * self : NULL;
    const bem_pair p = pair_eval(&ws->g, panels, j, x, xv, j == self, kc);
    float tr, ti, ur, ui;
    cmul(p.sr, p.si, ws->bsr[j], ws->bsi[j], &tr, &ti);
    cmul(p.dr, p.di, ws->gdr[j], ws->gdi[j], &ur, &ui);
    *ar += (double)tr + (double)ur;
    *ai += (double)ti + (double)ui;
}

static inline double hsum4(float32x4_t v)
{
    return ((double)vgetq_lane_f32(v, 0) + (double)vgetq_lane_f32(v, 1)) +
           ((double)vgetq_lane_f32(v, 2) + (double)vgetq_lane_f32(v, 3));
}

static inline uint32x4_t self_lane_mask(uint32_t j, uint32_t self)
{
    static const uint32_t lanes[4] = {0u, 1u, 2u, 3u};
    return vceqq_u32(vld1q_u32(lanes), vdupq_n_u32(self - j));
}

// Returns int over all panels of (bs G + gd dG/dn) at x, 1/(4 pi) excluded.
// self is the collocation index of x or UINT32_MAX.
static void row_sum(const bem_ws *ws, const float *panels, const bem_kc *kc,
                    const float *x, uint32_t self, double *out_r,
                    double *out_i)
{
    const bem_geo *g = &ws->g;
    const uint32_t n = g->n;
    const uint32_t n4 = n & ~3u;
    const float32x4_t xx = vdupq_n_f32(x[0]), xy = vdupq_n_f32(x[1]),
                      xz = vdupq_n_f32(x[2]);
    const float32x4_t one = vdupq_n_f32(1.0f), zero = vdupq_n_f32(0.0f);
    const float32x4_t kk = vdupq_n_f32(kc->k);
    double accr = 0.0, acci = 0.0;
    uint32_t j = 0u;
    while (j < n4) {
        const uint32_t jend = j + BEM_BLOCK < n4 ? j + BEM_BLOCK : n4;
        float32x4_t vr = zero, vi = zero;
        for (; j < jend; j += 4u) {
            const float32x4_t dx = vsubq_f32(xx, vld1q_f32(g->cx + j));
            const float32x4_t dy = vsubq_f32(xy, vld1q_f32(g->cy + j));
            const float32x4_t dz = vsubq_f32(xz, vld1q_f32(g->cz + j));
            const float32x4_t d2 = vaddq_f32(
                vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)), vmulq_f32(dz, dz));
            uint32x4_t far = vcgeq_f32(d2, vld1q_f32(g->far2 + j));
            if (self - j < 4u) far = vbicq_u32(far, self_lane_mask(j, self));
            const float32x4_t inv_r = vdivq_f32(one, vsqrtq_f32(d2));
            const float32x4_t rn = vaddq_f32(
                vaddq_f32(vmulq_f32(dx, vld1q_f32(g->nx + j)),
                          vmulq_f32(dy, vld1q_f32(g->ny + j))),
                vmulq_f32(dz, vld1q_f32(g->nz + j)));
            const float32x4_t u = vmulq_f32(vmulq_f32(rn, inv_r), inv_r);
            if (!kc->helm) {
                const float32x4_t t = vmulq_f32(
                    inv_r, vaddq_f32(vld1q_f32(ws->swr + j),
                                     vmulq_f32(u, vld1q_f32(ws->dwr + j))));
                vr = vaddq_f32(vr, vbslq_f32(far, t, zero));
            } else {
                const float32x4_t kr = vmulq_f32(kk, vmulq_f32(d2, inv_r));
                float32x4_t sn, cs;
                bem_sincos4(kr, &sn, &cs);
                const float32x4_t swr = vld1q_f32(ws->swr + j);
                const float32x4_t swi = vld1q_f32(ws->swi + j);
                const float32x4_t wdr = vmulq_f32(u, vld1q_f32(ws->dwr + j));
                const float32x4_t wdi = vmulq_f32(u, vld1q_f32(ws->dwi + j));
                const float32x4_t esr = vsubq_f32(vmulq_f32(cs, swr), vmulq_f32(sn, swi));
                const float32x4_t esi = vaddq_f32(vmulq_f32(cs, swi), vmulq_f32(sn, swr));
                const float32x4_t qr = vaddq_f32(cs, vmulq_f32(kr, sn));
                const float32x4_t qi = vsubq_f32(sn, vmulq_f32(kr, cs));
                const float32x4_t tdr = vsubq_f32(vmulq_f32(qr, wdr), vmulq_f32(qi, wdi));
                const float32x4_t tdi = vaddq_f32(vmulq_f32(qr, wdi), vmulq_f32(qi, wdr));
                const float32x4_t tr = vmulq_f32(inv_r, vaddq_f32(esr, tdr));
                const float32x4_t ti = vmulq_f32(inv_r, vaddq_f32(esi, tdi));
                vr = vaddq_f32(vr, vbslq_f32(far, tr, zero));
                vi = vaddq_f32(vi, vbslq_f32(far, ti, zero));
            }
            if (vminvq_u32(far) == 0u) {
                uint32_t lanes[4];
                vst1q_u32(lanes, far);
                for (uint32_t l = 0u; l < 4u; l++) {
                    if (lanes[l] == 0u) {
                        slow_add(ws, panels, j + l, x, self, kc, &accr, &acci);
                    }
                }
            }
        }
        accr += hsum4(vr);
        acci += hsum4(vi);
    }
    for (; j < n; j++) {
        const float dx = x[0] - g->cx[j], dy = x[1] - g->cy[j],
                    dz = x[2] - g->cz[j];
        const float d2 = (dx * dx + dy * dy) + dz * dz;
        if (j == self || !(d2 >= g->far2[j])) {
            slow_add(ws, panels, j, x, self, kc, &accr, &acci);
            continue;
        }
        const float inv_r = 1.0f / sqrtf(d2);
        const float rn = (dx * g->nx[j] + dy * g->ny[j]) + dz * g->nz[j];
        const float u = (rn * inv_r) * inv_r;
        if (!kc->helm) {
            accr += (double)(inv_r * (ws->swr[j] + u * ws->dwr[j]));
            continue;
        }
        const float kr = kc->k * (d2 * inv_r);
        float sn, cs;
        bem_sincos(kr, &sn, &cs);
        const float wdr = u * ws->dwr[j], wdi = u * ws->dwi[j];
        const float esr = cs * ws->swr[j] - sn * ws->swi[j];
        const float esi = cs * ws->swi[j] + sn * ws->swr[j];
        const float qr = cs + kr * sn, qi = sn - kr * cs;
        accr += (double)(inv_r * (esr + (qr * wdr - qi * wdi)));
        acci += (double)(inv_r * (esi + (qr * wdi + qi * wdr)));
    }
    *out_r = accr;
    *out_i = acci;
}

// Laplace potential and field E = -grad u at an arbitrary point.
static void row_field_lap(const bem_ws *ws, const float *panels,
                          const bem_kc *kc, const float *x, double *val,
                          double *e)
{
    const bem_geo *g = &ws->g;
    const uint32_t n = g->n;
    const uint32_t n4 = n & ~3u;
    const float32x4_t xx = vdupq_n_f32(x[0]), xy = vdupq_n_f32(x[1]),
                      xz = vdupq_n_f32(x[2]);
    const float32x4_t one = vdupq_n_f32(1.0f), zero = vdupq_n_f32(0.0f);
    const float32x4_t three = vdupq_n_f32(3.0f);
    double acc = 0.0, ex = 0.0, ey = 0.0, ez = 0.0;
    uint32_t j = 0u;
    while (j < n4) {
        const uint32_t jend = j + BEM_BLOCK < n4 ? j + BEM_BLOCK : n4;
        float32x4_t vv = zero, vx = zero, vy = zero, vz = zero;
        for (; j < jend; j += 4u) {
            const float32x4_t dx = vsubq_f32(xx, vld1q_f32(g->cx + j));
            const float32x4_t dy = vsubq_f32(xy, vld1q_f32(g->cy + j));
            const float32x4_t dz = vsubq_f32(xz, vld1q_f32(g->cz + j));
            const float32x4_t d2 = vaddq_f32(
                vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)), vmulq_f32(dz, dz));
            const uint32x4_t far = vcgeq_f32(d2, vld1q_f32(g->far2 + j));
            const float32x4_t inv_r = vdivq_f32(one, vsqrtq_f32(d2));
            const float32x4_t nx = vld1q_f32(g->nx + j);
            const float32x4_t ny = vld1q_f32(g->ny + j);
            const float32x4_t nz = vld1q_f32(g->nz + j);
            const float32x4_t rx = vmulq_f32(dx, inv_r), ry = vmulq_f32(dy, inv_r),
                              rz = vmulq_f32(dz, inv_r);
            const float32x4_t cosv = vaddq_f32(
                vaddq_f32(vmulq_f32(rx, nx), vmulq_f32(ry, ny)), vmulq_f32(rz, nz));
            const float32x4_t sw = vld1q_f32(ws->swr + j);
            const float32x4_t dw = vld1q_f32(ws->dwr + j);
            const float32x4_t u = vmulq_f32(cosv, inv_r);
            const float32x4_t t = vmulq_f32(inv_r, vaddq_f32(sw, vmulq_f32(u, dw)));
            const float32x4_t a1 = vmulq_f32(vmulq_f32(sw, inv_r), inv_r);
            const float32x4_t b1 =
                vmulq_f32(vmulq_f32(vmulq_f32(dw, inv_r), inv_r), inv_r);
            const float32x4_t c3 = vmulq_f32(three, cosv);
            const float32x4_t fx = vsubq_f32(vmulq_f32(a1, rx),
                                             vmulq_f32(b1, vsubq_f32(nx, vmulq_f32(c3, rx))));
            const float32x4_t fy = vsubq_f32(vmulq_f32(a1, ry),
                                             vmulq_f32(b1, vsubq_f32(ny, vmulq_f32(c3, ry))));
            const float32x4_t fz = vsubq_f32(vmulq_f32(a1, rz),
                                             vmulq_f32(b1, vsubq_f32(nz, vmulq_f32(c3, rz))));
            vv = vaddq_f32(vv, vbslq_f32(far, t, zero));
            vx = vaddq_f32(vx, vbslq_f32(far, fx, zero));
            vy = vaddq_f32(vy, vbslq_f32(far, fy, zero));
            vz = vaddq_f32(vz, vbslq_f32(far, fz, zero));
            if (vminvq_u32(far) == 0u) {
                uint32_t lanes[4];
                vst1q_u32(lanes, far);
                for (uint32_t l = 0u; l < 4u; l++) {
                    if (lanes[l] != 0u) continue;
                    const uint32_t jj = j + l;
                    const bem_pair p = pair_eval(g, panels, jj, x, NULL, 0, kc);
                    acc += (double)(p.sr * ws->bsr[jj]) + (double)(p.dr * ws->gdr[jj]);
                    float gs[3], gdd[3];
                    pair_grad_lap(g, panels, jj, x, gs, gdd);
                    ex -= (double)(gs[0] * ws->bsr[jj]) + (double)(gdd[0] * ws->gdr[jj]);
                    ey -= (double)(gs[1] * ws->bsr[jj]) + (double)(gdd[1] * ws->gdr[jj]);
                    ez -= (double)(gs[2] * ws->bsr[jj]) + (double)(gdd[2] * ws->gdr[jj]);
                }
            }
        }
        acc += hsum4(vv);
        ex += hsum4(vx);
        ey += hsum4(vy);
        ez += hsum4(vz);
    }
    for (; j < n; j++) {
        const bem_pair p = pair_eval(g, panels, j, x, NULL, 0, kc);
        acc += (double)(p.sr * ws->bsr[j]) + (double)(p.dr * ws->gdr[j]);
        float gs[3], gdd[3];
        pair_grad_lap(g, panels, j, x, gs, gdd);
        ex -= (double)(gs[0] * ws->bsr[j]) + (double)(gdd[0] * ws->gdr[j]);
        ey -= (double)(gs[1] * ws->bsr[j]) + (double)(gdd[1] * ws->gdr[j]);
        ez -= (double)(gs[2] * ws->bsr[j]) + (double)(gdd[2] * ws->gdr[j]);
    }
    *val = acc;
    e[0] = ex;
    e[1] = ey;
    e[2] = ez;
}

// Far-field amplitude sum (1/(4 pi) excluded) for a normalized direction d, by
// the 3-point rule on every panel.
static void row_far_field(const bem_ws *ws, const float *panels,
                          const bem_kc *kc, const float *d, double *out_r,
                          double *out_i)
{
    const bem_geo *g = &ws->g;
    const float k = kc->k;
    double ar = 0.0, ai = 0.0;
    for (uint32_t j = 0u; j < g->n; j++) {
        const float *v = panels + (size_t)9u * j;
        const float dn = (d[0] * g->nx[j] + d[1] * g->ny[j]) + d[2] * g->nz[j];
        // beta sigma - i k gamma (d.n) mu
        const float wr = ws->bsr[j] + k * dn * ws->gdi[j];
        const float wi = ws->bsi[j] - k * dn * ws->gdr[j];
        float er = 0.0f, ei = 0.0f;
        for (int q = 0; q < 3; q++) {
            float y[3];
            for (int a = 0; a < 3; a++) {
                y[a] = (k_tri3_b[q][0] * v[a] + k_tri3_b[q][1] * v[3 + a]) +
                       k_tri3_b[q][2] * v[6 + a];
            }
            float sn, cs;
            bem_sincos(-k * dot3(d, y), &sn, &cs);
            er += cs;
            ei += sn;
        }
        const float a = g->area[j] * (1.0f / 3.0f);
        float tr, ti;
        cmul(er * a, ei * a, wr, wi, &tr, &ti);
        ar += (double)tr;
        ai += (double)ti;
    }
    *out_r = ar;
    *out_i = ai;
}

// ---------------------------------------------------------------------------
// Row-Parallel Drivers: matvec, eval, assembly
// ---------------------------------------------------------------------------

enum { ROW_MATVEC = 0, ROW_EVAL = 1, ROW_FIELD = 2, ROW_FAR = 3 };

typedef struct row_job {
    const bem_ws *ws;
    const float *panels;
    bem_kc kc;
    int mode;
    const float *x;
    float *y;
    float *field;
    const float *targets;
    float alpha[2];
    uint32_t r0, r1;
    _Atomic uint32_t next;
    _Atomic int bad;
} row_job;

static const double k_inv4pi_d = 0.0795774715459476678844418816862571810;

static void row_one(row_job *job, uint32_t i, int *bad)
{
    const bem_ws *ws = job->ws;
    const int helm = job->kc.helm;
    double ar = 0.0, ai = 0.0;
    if (job->mode == ROW_MATVEC) {
        const float x[3] = {ws->g.cx[i], ws->g.cy[i], ws->g.cz[i]};
        row_sum(ws, job->panels, &job->kc, x, i, &ar, &ai);
        if (helm) {
            const double xr = job->x[2u * i], xi = job->x[2u * i + 1u];
            const double yr = ((double)job->alpha[0] * xr - (double)job->alpha[1] * xi) +
                              ar * k_inv4pi_d;
            const double yi = ((double)job->alpha[0] * xi + (double)job->alpha[1] * xr) +
                              ai * k_inv4pi_d;
            job->y[2u * i] = (float)yr;
            job->y[2u * i + 1u] = (float)yi;
            if (!isfinite(job->y[2u * i]) || !isfinite(job->y[2u * i + 1u])) *bad = 1;
        } else {
            const double yr = (double)job->alpha[0] * (double)job->x[i] + ar * k_inv4pi_d;
            job->y[i] = (float)yr;
            if (!isfinite(job->y[i])) *bad = 1;
        }
        return;
    }
    const float *t = job->targets + (size_t)3u * i;
    if (job->mode == ROW_FIELD) {
        double e[3];
        row_field_lap(ws, job->panels, &job->kc, t, &ar, e);
        job->y[i] = (float)(ar * k_inv4pi_d);
        if (!isfinite(job->y[i])) *bad = 1;
        if (job->field != NULL) {
            for (int a = 0; a < 3; a++) {
                job->field[(size_t)3u * i + (size_t)a] = (float)(e[a] * k_inv4pi_d);
                if (!isfinite(job->field[(size_t)3u * i + (size_t)a])) *bad = 1;
            }
        }
        return;
    }
    if (job->mode == ROW_FAR) {
        const float l = sqrtf(dot3(t, t));
        const float d[3] = {t[0] / l, t[1] / l, t[2] / l};
        row_far_field(ws, job->panels, &job->kc, d, &ar, &ai);
    } else {
        row_sum(ws, job->panels, &job->kc, t, UINT32_MAX, &ar, &ai);
    }
    if (helm) {
        job->y[2u * i] = (float)(ar * k_inv4pi_d);
        job->y[2u * i + 1u] = (float)(ai * k_inv4pi_d);
        if (!isfinite(job->y[2u * i]) || !isfinite(job->y[2u * i + 1u])) *bad = 1;
    } else {
        job->y[i] = (float)(ar * k_inv4pi_d);
        if (!isfinite(job->y[i])) *bad = 1;
    }
}

static void row_part(void *ctx, uint32_t idx)
{
    (void)idx;
    row_job *job = (row_job *)ctx;
    int bad = 0;
    for (;;) {
        const uint32_t c = atomic_fetch_add_explicit(&job->next, BEM_CHUNK,
                                                     memory_order_relaxed);
        if (c >= job->r1 - job->r0) break;
        const uint32_t lo = job->r0 + c;
        const uint32_t hi = job->r1 - lo < BEM_CHUNK ? job->r1 : lo + BEM_CHUNK;
        for (uint32_t i = lo; i < hi; i++) row_one(job, i, &bad);
    }
    if (bad) atomic_store_explicit(&job->bad, 1, memory_order_relaxed);
}

static bm_status row_run(row_job *job, uint32_t threads)
{
    atomic_init(&job->next, 0u);
    atomic_init(&job->bad, 0);
    if (job->r1 <= job->r0) return BM_OK;
    const uint32_t parts = resolve_threads(threads, job->r1 - job->r0, BEM_CHUNK);
    if (parts <= 1u) {
        row_part(job, 0u);
    } else {
        bm_sme_pool_run(row_part, job, parts);
    }
    return atomic_load(&job->bad) ? BM_ERR_RANGE : BM_OK;
}

typedef struct asm_job {
    const bem_geo *g;
    const float *panels;
    bem_kc kc;
    float *s_out;
    float *d_out;
    uint32_t r0, r1;
    _Atomic uint32_t next;
    _Atomic int bad;
} asm_job;

static void asm_row(asm_job *job, uint32_t i, int *bad)
{
    const bem_geo *g = job->g;
    const uint32_t n = g->n;
    const uint32_t n4 = n & ~3u;
    const int helm = job->kc.helm;
    const size_t e = helm ? 2u : 1u;
    float *srow = job->s_out != NULL ? job->s_out + (size_t)i * n * e : NULL;
    float *drow = job->d_out != NULL ? job->d_out + (size_t)i * n * e : NULL;
    const float x[3] = {g->cx[i], g->cy[i], g->cz[i]};
    const float *xv = job->panels + (size_t)9u * i;
    const float32x4_t xx = vdupq_n_f32(x[0]), xy = vdupq_n_f32(x[1]),
                      xz = vdupq_n_f32(x[2]);
    const float32x4_t one = vdupq_n_f32(1.0f), kk = vdupq_n_f32(job->kc.k);
    const float32x4_t s4pi = vdupq_n_f32(BEM_INV_4PI);
    const float32x4_t inf = vdupq_n_f32(INFINITY);
    uint32x4_t ok = vdupq_n_u32(0xffffffffu);
    for (uint32_t j = 0u; j < n4; j += 4u) {
        const float32x4_t dx = vsubq_f32(xx, vld1q_f32(g->cx + j));
        const float32x4_t dy = vsubq_f32(xy, vld1q_f32(g->cy + j));
        const float32x4_t dz = vsubq_f32(xz, vld1q_f32(g->cz + j));
        const float32x4_t d2 = vaddq_f32(
            vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)), vmulq_f32(dz, dz));
        uint32x4_t far = vcgeq_f32(d2, vld1q_f32(g->far2 + j));
        if (i - j < 4u) far = vbicq_u32(far, self_lane_mask(j, i));
        const float32x4_t inv_r = vdivq_f32(one, vsqrtq_f32(d2));
        const float32x4_t rn = vaddq_f32(
            vaddq_f32(vmulq_f32(dx, vld1q_f32(g->nx + j)),
                      vmulq_f32(dy, vld1q_f32(g->ny + j))),
            vmulq_f32(dz, vld1q_f32(g->nz + j)));
        const float32x4_t a = vmulq_f32(vld1q_f32(g->area + j), inv_r);
        const float32x4_t u = vmulq_f32(vmulq_f32(rn, inv_r), inv_r);
        const float32x4_t ua = vmulq_f32(u, a);
        if (!helm) {
            const float32x4_t sv = vmulq_f32(a, s4pi);
            const float32x4_t dv = vmulq_f32(ua, s4pi);
            ok = vandq_u32(ok, vorrq_u32(vmvnq_u32(far),
                                         vandq_u32(vcltq_f32(vabsq_f32(sv), inf),
                                                   vcltq_f32(vabsq_f32(dv), inf))));
            if (srow != NULL) vst1q_f32(srow + j, sv);
            if (drow != NULL) vst1q_f32(drow + j, dv);
        } else {
            const float32x4_t kr = vmulq_f32(kk, vmulq_f32(d2, inv_r));
            float32x4_t sn, cs;
            bem_sincos4(kr, &sn, &cs);
            float32x4x2_t sv, dv;
            sv.val[0] = vmulq_f32(vmulq_f32(a, cs), s4pi);
            sv.val[1] = vmulq_f32(vmulq_f32(a, sn), s4pi);
            dv.val[0] = vmulq_f32(vmulq_f32(ua, vaddq_f32(cs, vmulq_f32(kr, sn))), s4pi);
            dv.val[1] = vmulq_f32(vmulq_f32(ua, vsubq_f32(sn, vmulq_f32(kr, cs))), s4pi);
            const uint32x4_t fin = vandq_u32(
                vandq_u32(vcltq_f32(vabsq_f32(sv.val[0]), inf),
                          vcltq_f32(vabsq_f32(sv.val[1]), inf)),
                vandq_u32(vcltq_f32(vabsq_f32(dv.val[0]), inf),
                          vcltq_f32(vabsq_f32(dv.val[1]), inf)));
            ok = vandq_u32(ok, vorrq_u32(vmvnq_u32(far), fin));
            if (srow != NULL) vst2q_f32(srow + 2u * j, sv);
            if (drow != NULL) vst2q_f32(drow + 2u * j, dv);
        }
        if (vminvq_u32(far) == 0u) {
            uint32_t lanes[4];
            vst1q_u32(lanes, far);
            for (uint32_t l = 0u; l < 4u; l++) {
                if (lanes[l] != 0u) continue;
                const uint32_t jj = j + l;
                const bem_pair p = pair_eval(g, job->panels, jj, x, xv, jj == i, &job->kc);
                const float v[4] = {p.sr * BEM_INV_4PI, p.si * BEM_INV_4PI,
                                    p.dr * BEM_INV_4PI, p.di * BEM_INV_4PI};
                for (int q = 0; q < 4; q++) {
                    if (!isfinite(v[q])) *bad = 1;
                }
                if (helm) {
                    if (srow != NULL) {
                        srow[2u * jj] = v[0];
                        srow[2u * jj + 1u] = v[1];
                    }
                    if (drow != NULL) {
                        drow[2u * jj] = v[2];
                        drow[2u * jj + 1u] = v[3];
                    }
                } else {
                    if (srow != NULL) srow[jj] = v[0];
                    if (drow != NULL) drow[jj] = v[2];
                }
            }
        }
    }
    if (vminvq_u32(ok) == 0u) *bad = 1;
    for (uint32_t j = n4; j < n; j++) {
        const bem_pair p = pair_eval(g, job->panels, j, x, xv, j == i, &job->kc);
        const float v[4] = {p.sr * BEM_INV_4PI, p.si * BEM_INV_4PI,
                            p.dr * BEM_INV_4PI, p.di * BEM_INV_4PI};
        for (int q = 0; q < 4; q++) {
            if (!isfinite(v[q])) *bad = 1;
        }
        if (helm) {
            if (srow != NULL) {
                srow[2u * j] = v[0];
                srow[2u * j + 1u] = v[1];
            }
            if (drow != NULL) {
                drow[2u * j] = v[2];
                drow[2u * j + 1u] = v[3];
            }
        } else {
            if (srow != NULL) srow[j] = v[0];
            if (drow != NULL) drow[j] = v[2];
        }
    }
}

static void asm_part(void *ctx, uint32_t idx)
{
    (void)idx;
    asm_job *job = (asm_job *)ctx;
    int bad = 0;
    for (;;) {
        const uint32_t c = atomic_fetch_add_explicit(&job->next, BEM_CHUNK,
                                                     memory_order_relaxed);
        if (c >= job->r1 - job->r0) break;
        const uint32_t lo = job->r0 + c;
        const uint32_t hi = job->r1 - lo < BEM_CHUNK ? job->r1 : lo + BEM_CHUNK;
        for (uint32_t i = lo; i < hi; i++) asm_row(job, i, &bad);
    }
    if (bad) atomic_store_explicit(&job->bad, 1, memory_order_relaxed);
}

static bm_status asm_run(asm_job *job, uint32_t threads)
{
    atomic_init(&job->next, 0u);
    atomic_init(&job->bad, 0);
    if (job->r1 <= job->r0) return BM_OK;
    const uint32_t parts = resolve_threads(threads, job->r1 - job->r0, BEM_CHUNK);
    if (parts <= 1u) {
        asm_part(job, 0u);
    } else {
        bm_sme_pool_run(asm_part, job, parts);
    }
    return atomic_load(&job->bad) ? BM_ERR_RANGE : BM_OK;
}

// ---------------------------------------------------------------------------
// Morton-Ordered Treecode (order-4 Cartesian Taylor moments)
// ---------------------------------------------------------------------------
//
// Panels sort by the 30-bit Morton code of their centroid in a power-of-two
// cube, ties broken by index. Leaves are runs of leaf_size consecutive sorted
// panels; a complete binary heap over P = 2^ceil(log2(leaves)) leaf slots
// holds the internal nodes (node 1 is the root, leaf b is node P + b).
// Moments are normalized by the node radius r: C_b = sum_j w_j (delta/r)^b/b!
// for the single layer plus the normal-derivative terms of the double layer,
// so every stored value and every evaluation factor (r/|R|)^o is bounded.

typedef struct bem_node {
    float cx, cy, cz, r;
    float hmax;
    uint32_t first, count, pad;
} bem_node;

__attribute__((visibility("hidden"))) uint32_t
bm_bem_fmm_slots(uint32_t n, uint32_t leaf);

uint32_t bm_bem_fmm_slots(uint32_t n, uint32_t leaf)
{
    if (leaf == 0u) leaf = BM_BEM_DEFAULT_LEAF;
    const uint32_t nl = (uint32_t)(((uint64_t)n + leaf - 1u) / leaf);
    uint32_t p = 1u;
    while (p < nl) p <<= 1u;
    return p;
}

static inline uint32_t spread10(uint32_t v)
{
    v &= 1023u;
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v << 8)) & 0x0300F00Fu;
    v = (v | (v << 4)) & 0x030C30C3u;
    v = (v | (v << 2)) & 0x09249249u;
    return v;
}

struct bm_bem_cpu_fmm_state {
    bem_ws ws;
    bem_kc kc;
    const float *panels;
    const float *x;
    float alpha[2];
    float theta;
    uint32_t n, leaf, nl, P, levels, threads;
    uint32_t *perm;
    bem_node *nodes;
    float *mom;
    void *own;
    int own_slot;
};

typedef struct bm_bem_cpu_fmm_state bm_bem_cpu_fmm_state;

static void m2p_lap(const float *C, float rc, const float *R, double *acc)
{
    const float r2 = dot3(R, R);
    const float rinv = 1.0f / sqrtf(r2);
    const float rx = R[0] * rinv, ry = R[1] * rinv, rz = R[2] * rinv;
    const float ro1 = rc * rinv;
    const float ro2 = ro1 * ro1;
    const float ro3 = ro2 * ro1;
    const float ro4 = ro2 * ro2;
    const float m010 = ry;
    const float m001 = rz;
    const float m100 = rx;
    const float m101 = m001 * rx;
    const float m110 = m010 * rx;
    const float m020 = m010 * ry;
    const float m200 = m100 * rx;
    const float m011 = m001 * ry;
    const float m002 = m001 * rz;
    const float m210 = m110 * rx;
    const float m030 = m020 * ry;
    const float m021 = m011 * ry;
    const float m300 = m200 * rx;
    const float m201 = m101 * rx;
    const float m012 = m002 * ry;
    const float m003 = m002 * rz;
    const float m120 = m020 * rx;
    const float m102 = m002 * rx;
    const float m111 = m011 * rx;
    const float m202 = m102 * rx;
    const float m013 = m003 * ry;
    const float m130 = m030 * rx;
    const float m004 = m003 * rz;
    const float m022 = m012 * ry;
    const float m400 = m300 * rx;
    const float m121 = m021 * rx;
    const float m040 = m030 * ry;
    const float m112 = m012 * rx;
    const float m103 = m003 * rx;
    const float m220 = m120 * rx;
    const float m211 = m111 * rx;
    const float m031 = m021 * ry;
    const float m310 = m210 * rx;
    const float m301 = m201 * rx;
    const float w0 = C[0];
    const float w1 = ro1 * (m100 * (-C[1]) + m010 * (-C[2]) + m001 * (-C[3])) + ro2 * ((C[4] + C[7] + C[9]));
    const float w2 = ro2 * (m200 * C[4] + m110 * C[5] + m101 * C[6] + m020 * C[7] + m011 * C[8] + m002 * C[9]) + ro3 * (m100 * (-3.0f * C[10] - C[13] - C[15]) + m010 * (-C[11] - 3.0f * C[16] - C[18]) + m001 * (-C[12] - C[17] - 3.0f * C[19])) + ro4 * ((3.0f * C[20] + C[23] + C[25] + 3.0f * C[30] + C[32] + 3.0f * C[34]));
    const float w3 = ro3 * (m300 * (-C[10]) + m210 * (-C[11]) + m201 * (-C[12]) + m120 * (-C[13]) + m111 * (-C[14]) + m102 * (-C[15]) + m030 * (-C[16]) + m021 * (-C[17]) + m012 * (-C[18]) + m003 * (-C[19])) + ro4 * (m200 * (6.0f * C[20] + C[23] + C[25]) + m110 * (3.0f * C[21] + 3.0f * C[26] + C[28]) + m101 * (3.0f * C[22] + C[27] + 3.0f * C[29]) + m020 * (C[23] + 6.0f * C[30] + C[32]) + m011 * (C[24] + 3.0f * C[31] + 3.0f * C[33]) + m002 * (C[25] + C[32] + 6.0f * C[34]));
    const float w4 = ro4 * (m400 * C[20] + m310 * C[21] + m301 * C[22] + m220 * C[23] + m211 * C[24] + m202 * C[25] + m130 * C[26] + m121 * C[27] + m112 * C[28] + m103 * C[29] + m040 * C[30] + m031 * C[31] + m022 * C[32] + m013 * C[33] + m004 * C[34]);
    *acc += (double)(rinv * ((((w0 - w1) + 3.0f * w2) - 15.0f * w3) + 105.0f * w4));
}

static void m2p_helm(const float *C, float rc, float k, const float *R,
                     double *acc_r, double *acc_i)
{
    const float r2 = dot3(R, R);
    const float rinv = 1.0f / sqrtf(r2);
    const float rx = R[0] * rinv, ry = R[1] * rinv, rz = R[2] * rinv;
    const float ro1 = rc * rinv;
    const float ro2 = ro1 * ro1;
    const float ro3 = ro2 * ro1;
    const float ro4 = ro2 * ro2;
    const float m010 = ry;
    const float m001 = rz;
    const float m100 = rx;
    const float m101 = m001 * rx;
    const float m110 = m010 * rx;
    const float m020 = m010 * ry;
    const float m200 = m100 * rx;
    const float m011 = m001 * ry;
    const float m002 = m001 * rz;
    const float m210 = m110 * rx;
    const float m030 = m020 * ry;
    const float m021 = m011 * ry;
    const float m300 = m200 * rx;
    const float m201 = m101 * rx;
    const float m012 = m002 * ry;
    const float m003 = m002 * rz;
    const float m120 = m020 * rx;
    const float m102 = m002 * rx;
    const float m111 = m011 * rx;
    const float m202 = m102 * rx;
    const float m013 = m003 * ry;
    const float m130 = m030 * rx;
    const float m004 = m003 * rz;
    const float m022 = m012 * ry;
    const float m400 = m300 * rx;
    const float m121 = m021 * rx;
    const float m040 = m030 * ry;
    const float m112 = m012 * rx;
    const float m103 = m003 * rx;
    const float m220 = m120 * rx;
    const float m211 = m111 * rx;
    const float m031 = m021 * ry;
    const float m310 = m210 * rx;
    const float m301 = m201 * rx;
    const float w0r = C[0];
    const float w0i = C[1];
    const float w1r = ro1 * (m100 * (-C[2]) + m010 * (-C[4]) + m001 * (-C[6])) + ro2 * ((C[8] + C[14] + C[18]));
    const float w1i = ro1 * (m100 * (-C[3]) + m010 * (-C[5]) + m001 * (-C[7])) + ro2 * ((C[9] + C[15] + C[19]));
    const float w2r = ro2 * (m200 * C[8] + m110 * C[10] + m101 * C[12] + m020 * C[14] + m011 * C[16] + m002 * C[18]) + ro3 * (m100 * (-3.0f * C[20] - C[26] - C[30]) + m010 * (-C[22] - 3.0f * C[32] - C[36]) + m001 * (-C[24] - C[34] - 3.0f * C[38])) + ro4 * ((3.0f * C[40] + C[46] + C[50] + 3.0f * C[60] + C[64] + 3.0f * C[68]));
    const float w2i = ro2 * (m200 * C[9] + m110 * C[11] + m101 * C[13] + m020 * C[15] + m011 * C[17] + m002 * C[19]) + ro3 * (m100 * (-3.0f * C[21] - C[27] - C[31]) + m010 * (-C[23] - 3.0f * C[33] - C[37]) + m001 * (-C[25] - C[35] - 3.0f * C[39])) + ro4 * ((3.0f * C[41] + C[47] + C[51] + 3.0f * C[61] + C[65] + 3.0f * C[69]));
    const float w3r = ro3 * (m300 * (-C[20]) + m210 * (-C[22]) + m201 * (-C[24]) + m120 * (-C[26]) + m111 * (-C[28]) + m102 * (-C[30]) + m030 * (-C[32]) + m021 * (-C[34]) + m012 * (-C[36]) + m003 * (-C[38])) + ro4 * (m200 * (6.0f * C[40] + C[46] + C[50]) + m110 * (3.0f * C[42] + 3.0f * C[52] + C[56]) + m101 * (3.0f * C[44] + C[54] + 3.0f * C[58]) + m020 * (C[46] + 6.0f * C[60] + C[64]) + m011 * (C[48] + 3.0f * C[62] + 3.0f * C[66]) + m002 * (C[50] + C[64] + 6.0f * C[68]));
    const float w3i = ro3 * (m300 * (-C[21]) + m210 * (-C[23]) + m201 * (-C[25]) + m120 * (-C[27]) + m111 * (-C[29]) + m102 * (-C[31]) + m030 * (-C[33]) + m021 * (-C[35]) + m012 * (-C[37]) + m003 * (-C[39])) + ro4 * (m200 * (6.0f * C[41] + C[47] + C[51]) + m110 * (3.0f * C[43] + 3.0f * C[53] + C[57]) + m101 * (3.0f * C[45] + C[55] + 3.0f * C[59]) + m020 * (C[47] + 6.0f * C[61] + C[65]) + m011 * (C[49] + 3.0f * C[63] + 3.0f * C[67]) + m002 * (C[51] + C[65] + 6.0f * C[69]));
    const float w4r = ro4 * (m400 * C[40] + m310 * C[42] + m301 * C[44] + m220 * C[46] + m211 * C[48] + m202 * C[50] + m130 * C[52] + m121 * C[54] + m112 * C[56] + m103 * C[58] + m040 * C[60] + m031 * C[62] + m022 * C[64] + m013 * C[66] + m004 * C[68]);
    const float w4i = ro4 * (m400 * C[41] + m310 * C[43] + m301 * C[45] + m220 * C[47] + m211 * C[49] + m202 * C[51] + m130 * C[53] + m121 * C[55] + m112 * C[57] + m103 * C[59] + m040 * C[61] + m031 * C[63] + m022 * C[65] + m013 * C[67] + m004 * C[69]);
    const float x = k * (r2 * rinv);
    const float x2 = x * x;
    const float p1r = -1.0f, p1i = x;
    const float p2r = 3.0f - x2, p2i = -3.0f * x;
    const float p3r = -15.0f + 6.0f * x2, p3i = x * (15.0f - x2);
    const float p4r = (105.0f - 45.0f * x2) + x2 * x2, p4i = x * (-105.0f + 10.0f * x2);
    float sr = w0r, si = w0i;
    sr += p1r * w1r - p1i * w1i;
    si += p1r * w1i + p1i * w1r;
    sr += p2r * w2r - p2i * w2i;
    si += p2r * w2i + p2i * w2r;
    sr += p3r * w3r - p3i * w3i;
    si += p3r * w3i + p3i * w3r;
    sr += p4r * w4r - p4i * w4i;
    si += p4r * w4i + p4i * w4r;
    float sn, cs;
    bem_sincos(x, &sn, &cs);
    *acc_r += (double)(rinv * (cs * sr - sn * si));
    *acc_i += (double)(rinv * (cs * si + sn * sr));
}

static void p2m_lap(float *C, float dx, float dy, float dz, float nx, float ny,
                    float nz, float s, float d)
{
    const float t100 = dx;
    const float t010 = dy;
    const float t001 = dz;
    const float t200 = t100 * dx * 0.5f;
    const float t110 = t010 * dx;
    const float t101 = t001 * dx;
    const float t020 = t010 * dy * 0.5f;
    const float t011 = t001 * dy;
    const float t002 = t001 * dz * 0.5f;
    const float t300 = t200 * dx * 0.3333333333333333f;
    const float t210 = t110 * dx * 0.5f;
    const float t201 = t101 * dx * 0.5f;
    const float t120 = t020 * dx;
    const float t111 = t011 * dx;
    const float t102 = t002 * dx;
    const float t030 = t020 * dy * 0.3333333333333333f;
    const float t021 = t011 * dy * 0.5f;
    const float t012 = t002 * dy;
    const float t003 = t002 * dz * 0.3333333333333333f;
    const float t400 = t300 * dx * 0.25f;
    const float t310 = t210 * dx * 0.3333333333333333f;
    const float t301 = t201 * dx * 0.3333333333333333f;
    const float t220 = t120 * dx * 0.5f;
    const float t211 = t111 * dx * 0.5f;
    const float t202 = t102 * dx * 0.5f;
    const float t130 = t030 * dx;
    const float t121 = t021 * dx;
    const float t112 = t012 * dx;
    const float t103 = t003 * dx;
    const float t040 = t030 * dy * 0.25f;
    const float t031 = t021 * dy * 0.3333333333333333f;
    const float t022 = t012 * dy * 0.5f;
    const float t013 = t003 * dy;
    const float t004 = t003 * dz * 0.25f;
    C[0] += s;
    C[1] += s * t100 + d * (nx);
    C[2] += s * t010 + d * (ny);
    C[3] += s * t001 + d * (nz);
    C[4] += s * t200 + d * (nx * t100);
    C[5] += s * t110 + d * (nx * t010 + ny * t100);
    C[6] += s * t101 + d * (nx * t001 + nz * t100);
    C[7] += s * t020 + d * (ny * t010);
    C[8] += s * t011 + d * (ny * t001 + nz * t010);
    C[9] += s * t002 + d * (nz * t001);
    C[10] += s * t300 + d * (nx * t200);
    C[11] += s * t210 + d * (nx * t110 + ny * t200);
    C[12] += s * t201 + d * (nx * t101 + nz * t200);
    C[13] += s * t120 + d * (nx * t020 + ny * t110);
    C[14] += s * t111 + d * (nx * t011 + ny * t101 + nz * t110);
    C[15] += s * t102 + d * (nx * t002 + nz * t101);
    C[16] += s * t030 + d * (ny * t020);
    C[17] += s * t021 + d * (ny * t011 + nz * t020);
    C[18] += s * t012 + d * (ny * t002 + nz * t011);
    C[19] += s * t003 + d * (nz * t002);
    C[20] += s * t400 + d * (nx * t300);
    C[21] += s * t310 + d * (nx * t210 + ny * t300);
    C[22] += s * t301 + d * (nx * t201 + nz * t300);
    C[23] += s * t220 + d * (nx * t120 + ny * t210);
    C[24] += s * t211 + d * (nx * t111 + ny * t201 + nz * t210);
    C[25] += s * t202 + d * (nx * t102 + nz * t201);
    C[26] += s * t130 + d * (nx * t030 + ny * t120);
    C[27] += s * t121 + d * (nx * t021 + ny * t111 + nz * t120);
    C[28] += s * t112 + d * (nx * t012 + ny * t102 + nz * t111);
    C[29] += s * t103 + d * (nx * t003 + nz * t102);
    C[30] += s * t040 + d * (ny * t030);
    C[31] += s * t031 + d * (ny * t021 + nz * t030);
    C[32] += s * t022 + d * (ny * t012 + nz * t021);
    C[33] += s * t013 + d * (ny * t003 + nz * t012);
    C[34] += s * t004 + d * (nz * t003);
}

static void p2m_helm(float *C, float dx, float dy, float dz, float nx,
                     float ny, float nz, float sr, float si, float dr, float di)
{
    const float t100 = dx;
    const float t010 = dy;
    const float t001 = dz;
    const float t200 = t100 * dx * 0.5f;
    const float t110 = t010 * dx;
    const float t101 = t001 * dx;
    const float t020 = t010 * dy * 0.5f;
    const float t011 = t001 * dy;
    const float t002 = t001 * dz * 0.5f;
    const float t300 = t200 * dx * 0.3333333333333333f;
    const float t210 = t110 * dx * 0.5f;
    const float t201 = t101 * dx * 0.5f;
    const float t120 = t020 * dx;
    const float t111 = t011 * dx;
    const float t102 = t002 * dx;
    const float t030 = t020 * dy * 0.3333333333333333f;
    const float t021 = t011 * dy * 0.5f;
    const float t012 = t002 * dy;
    const float t003 = t002 * dz * 0.3333333333333333f;
    const float t400 = t300 * dx * 0.25f;
    const float t310 = t210 * dx * 0.3333333333333333f;
    const float t301 = t201 * dx * 0.3333333333333333f;
    const float t220 = t120 * dx * 0.5f;
    const float t211 = t111 * dx * 0.5f;
    const float t202 = t102 * dx * 0.5f;
    const float t130 = t030 * dx;
    const float t121 = t021 * dx;
    const float t112 = t012 * dx;
    const float t103 = t003 * dx;
    const float t040 = t030 * dy * 0.25f;
    const float t031 = t021 * dy * 0.3333333333333333f;
    const float t022 = t012 * dy * 0.5f;
    const float t013 = t003 * dy;
    const float t004 = t003 * dz * 0.25f;
    C[0] += sr; C[1] += si;
    { float u = nx; C[2] += sr * t100 + dr * u; C[3] += si * t100 + di * u; }
    { float u = ny; C[4] += sr * t010 + dr * u; C[5] += si * t010 + di * u; }
    { float u = nz; C[6] += sr * t001 + dr * u; C[7] += si * t001 + di * u; }
    { float u = nx * t100; C[8] += sr * t200 + dr * u; C[9] += si * t200 + di * u; }
    { float u = nx * t010 + ny * t100; C[10] += sr * t110 + dr * u; C[11] += si * t110 + di * u; }
    { float u = nx * t001 + nz * t100; C[12] += sr * t101 + dr * u; C[13] += si * t101 + di * u; }
    { float u = ny * t010; C[14] += sr * t020 + dr * u; C[15] += si * t020 + di * u; }
    { float u = ny * t001 + nz * t010; C[16] += sr * t011 + dr * u; C[17] += si * t011 + di * u; }
    { float u = nz * t001; C[18] += sr * t002 + dr * u; C[19] += si * t002 + di * u; }
    { float u = nx * t200; C[20] += sr * t300 + dr * u; C[21] += si * t300 + di * u; }
    { float u = nx * t110 + ny * t200; C[22] += sr * t210 + dr * u; C[23] += si * t210 + di * u; }
    { float u = nx * t101 + nz * t200; C[24] += sr * t201 + dr * u; C[25] += si * t201 + di * u; }
    { float u = nx * t020 + ny * t110; C[26] += sr * t120 + dr * u; C[27] += si * t120 + di * u; }
    { float u = nx * t011 + ny * t101 + nz * t110; C[28] += sr * t111 + dr * u; C[29] += si * t111 + di * u; }
    { float u = nx * t002 + nz * t101; C[30] += sr * t102 + dr * u; C[31] += si * t102 + di * u; }
    { float u = ny * t020; C[32] += sr * t030 + dr * u; C[33] += si * t030 + di * u; }
    { float u = ny * t011 + nz * t020; C[34] += sr * t021 + dr * u; C[35] += si * t021 + di * u; }
    { float u = ny * t002 + nz * t011; C[36] += sr * t012 + dr * u; C[37] += si * t012 + di * u; }
    { float u = nz * t002; C[38] += sr * t003 + dr * u; C[39] += si * t003 + di * u; }
    { float u = nx * t300; C[40] += sr * t400 + dr * u; C[41] += si * t400 + di * u; }
    { float u = nx * t210 + ny * t300; C[42] += sr * t310 + dr * u; C[43] += si * t310 + di * u; }
    { float u = nx * t201 + nz * t300; C[44] += sr * t301 + dr * u; C[45] += si * t301 + di * u; }
    { float u = nx * t120 + ny * t210; C[46] += sr * t220 + dr * u; C[47] += si * t220 + di * u; }
    { float u = nx * t111 + ny * t201 + nz * t210; C[48] += sr * t211 + dr * u; C[49] += si * t211 + di * u; }
    { float u = nx * t102 + nz * t201; C[50] += sr * t202 + dr * u; C[51] += si * t202 + di * u; }
    { float u = nx * t030 + ny * t120; C[52] += sr * t130 + dr * u; C[53] += si * t130 + di * u; }
    { float u = nx * t021 + ny * t111 + nz * t120; C[54] += sr * t121 + dr * u; C[55] += si * t121 + di * u; }
    { float u = nx * t012 + ny * t102 + nz * t111; C[56] += sr * t112 + dr * u; C[57] += si * t112 + di * u; }
    { float u = nx * t003 + nz * t102; C[58] += sr * t103 + dr * u; C[59] += si * t103 + di * u; }
    { float u = ny * t030; C[60] += sr * t040 + dr * u; C[61] += si * t040 + di * u; }
    { float u = ny * t021 + nz * t030; C[62] += sr * t031 + dr * u; C[63] += si * t031 + di * u; }
    { float u = ny * t012 + nz * t021; C[64] += sr * t022 + dr * u; C[65] += si * t022 + di * u; }
    { float u = ny * t003 + nz * t012; C[66] += sr * t013 + dr * u; C[67] += si * t013 + di * u; }
    { float u = nz * t003; C[68] += sr * t004 + dr * u; C[69] += si * t004 + di * u; }
}

static void m2m_lap(float *C, const float *Q, float tx, float ty, float tz)
{
    const float t100 = tx;
    const float t010 = ty;
    const float t001 = tz;
    const float t200 = t100 * tx * 0.5f;
    const float t110 = t010 * tx;
    const float t101 = t001 * tx;
    const float t020 = t010 * ty * 0.5f;
    const float t011 = t001 * ty;
    const float t002 = t001 * tz * 0.5f;
    const float t300 = t200 * tx * 0.3333333333333333f;
    const float t210 = t110 * tx * 0.5f;
    const float t201 = t101 * tx * 0.5f;
    const float t120 = t020 * tx;
    const float t111 = t011 * tx;
    const float t102 = t002 * tx;
    const float t030 = t020 * ty * 0.3333333333333333f;
    const float t021 = t011 * ty * 0.5f;
    const float t012 = t002 * ty;
    const float t003 = t002 * tz * 0.3333333333333333f;
    const float t400 = t300 * tx * 0.25f;
    const float t310 = t210 * tx * 0.3333333333333333f;
    const float t301 = t201 * tx * 0.3333333333333333f;
    const float t220 = t120 * tx * 0.5f;
    const float t211 = t111 * tx * 0.5f;
    const float t202 = t102 * tx * 0.5f;
    const float t130 = t030 * tx;
    const float t121 = t021 * tx;
    const float t112 = t012 * tx;
    const float t103 = t003 * tx;
    const float t040 = t030 * ty * 0.25f;
    const float t031 = t021 * ty * 0.3333333333333333f;
    const float t022 = t012 * ty * 0.5f;
    const float t013 = t003 * ty;
    const float t004 = t003 * tz * 0.25f;
    C[0] += Q[0];
    C[1] += Q[0] * t100 + Q[1];
    C[2] += Q[0] * t010 + Q[2];
    C[3] += Q[0] * t001 + Q[3];
    C[4] += Q[0] * t200 + Q[1] * t100 + Q[4];
    C[5] += Q[0] * t110 + Q[1] * t010 + Q[2] * t100 + Q[5];
    C[6] += Q[0] * t101 + Q[1] * t001 + Q[3] * t100 + Q[6];
    C[7] += Q[0] * t020 + Q[2] * t010 + Q[7];
    C[8] += Q[0] * t011 + Q[2] * t001 + Q[3] * t010 + Q[8];
    C[9] += Q[0] * t002 + Q[3] * t001 + Q[9];
    C[10] += Q[0] * t300 + Q[1] * t200 + Q[4] * t100 + Q[10];
    C[11] += Q[0] * t210 + Q[1] * t110 + Q[2] * t200 + Q[4] * t010 + Q[5] * t100 + Q[11];
    C[12] += Q[0] * t201 + Q[1] * t101 + Q[3] * t200 + Q[4] * t001 + Q[6] * t100 + Q[12];
    C[13] += Q[0] * t120 + Q[1] * t020 + Q[2] * t110 + Q[5] * t010 + Q[7] * t100 + Q[13];
    C[14] += Q[0] * t111 + Q[1] * t011 + Q[2] * t101 + Q[3] * t110 + Q[5] * t001 + Q[6] * t010 + Q[8] * t100 + Q[14];
    C[15] += Q[0] * t102 + Q[1] * t002 + Q[3] * t101 + Q[6] * t001 + Q[9] * t100 + Q[15];
    C[16] += Q[0] * t030 + Q[2] * t020 + Q[7] * t010 + Q[16];
    C[17] += Q[0] * t021 + Q[2] * t011 + Q[3] * t020 + Q[7] * t001 + Q[8] * t010 + Q[17];
    C[18] += Q[0] * t012 + Q[2] * t002 + Q[3] * t011 + Q[8] * t001 + Q[9] * t010 + Q[18];
    C[19] += Q[0] * t003 + Q[3] * t002 + Q[9] * t001 + Q[19];
    C[20] += Q[0] * t400 + Q[1] * t300 + Q[4] * t200 + Q[10] * t100 + Q[20];
    C[21] += Q[0] * t310 + Q[1] * t210 + Q[2] * t300 + Q[4] * t110 + Q[5] * t200 + Q[10] * t010 + Q[11] * t100 + Q[21];
    C[22] += Q[0] * t301 + Q[1] * t201 + Q[3] * t300 + Q[4] * t101 + Q[6] * t200 + Q[10] * t001 + Q[12] * t100 + Q[22];
    C[23] += Q[0] * t220 + Q[1] * t120 + Q[2] * t210 + Q[4] * t020 + Q[5] * t110 + Q[7] * t200 + Q[11] * t010 + Q[13] * t100 + Q[23];
    C[24] += Q[0] * t211 + Q[1] * t111 + Q[2] * t201 + Q[3] * t210 + Q[4] * t011 + Q[5] * t101 + Q[6] * t110 + Q[8] * t200 + Q[11] * t001 + Q[12] * t010 + Q[14] * t100 + Q[24];
    C[25] += Q[0] * t202 + Q[1] * t102 + Q[3] * t201 + Q[4] * t002 + Q[6] * t101 + Q[9] * t200 + Q[12] * t001 + Q[15] * t100 + Q[25];
    C[26] += Q[0] * t130 + Q[1] * t030 + Q[2] * t120 + Q[5] * t020 + Q[7] * t110 + Q[13] * t010 + Q[16] * t100 + Q[26];
    C[27] += Q[0] * t121 + Q[1] * t021 + Q[2] * t111 + Q[3] * t120 + Q[5] * t011 + Q[6] * t020 + Q[7] * t101 + Q[8] * t110 + Q[13] * t001 + Q[14] * t010 + Q[17] * t100 + Q[27];
    C[28] += Q[0] * t112 + Q[1] * t012 + Q[2] * t102 + Q[3] * t111 + Q[5] * t002 + Q[6] * t011 + Q[8] * t101 + Q[9] * t110 + Q[14] * t001 + Q[15] * t010 + Q[18] * t100 + Q[28];
    C[29] += Q[0] * t103 + Q[1] * t003 + Q[3] * t102 + Q[6] * t002 + Q[9] * t101 + Q[15] * t001 + Q[19] * t100 + Q[29];
    C[30] += Q[0] * t040 + Q[2] * t030 + Q[7] * t020 + Q[16] * t010 + Q[30];
    C[31] += Q[0] * t031 + Q[2] * t021 + Q[3] * t030 + Q[7] * t011 + Q[8] * t020 + Q[16] * t001 + Q[17] * t010 + Q[31];
    C[32] += Q[0] * t022 + Q[2] * t012 + Q[3] * t021 + Q[7] * t002 + Q[8] * t011 + Q[9] * t020 + Q[17] * t001 + Q[18] * t010 + Q[32];
    C[33] += Q[0] * t013 + Q[2] * t003 + Q[3] * t012 + Q[8] * t002 + Q[9] * t011 + Q[18] * t001 + Q[19] * t010 + Q[33];
    C[34] += Q[0] * t004 + Q[3] * t003 + Q[9] * t002 + Q[19] * t001 + Q[34];
}

static void m2m_helm(float *C, const float *Q, float tx, float ty, float tz)
{
    const float t100 = tx;
    const float t010 = ty;
    const float t001 = tz;
    const float t200 = t100 * tx * 0.5f;
    const float t110 = t010 * tx;
    const float t101 = t001 * tx;
    const float t020 = t010 * ty * 0.5f;
    const float t011 = t001 * ty;
    const float t002 = t001 * tz * 0.5f;
    const float t300 = t200 * tx * 0.3333333333333333f;
    const float t210 = t110 * tx * 0.5f;
    const float t201 = t101 * tx * 0.5f;
    const float t120 = t020 * tx;
    const float t111 = t011 * tx;
    const float t102 = t002 * tx;
    const float t030 = t020 * ty * 0.3333333333333333f;
    const float t021 = t011 * ty * 0.5f;
    const float t012 = t002 * ty;
    const float t003 = t002 * tz * 0.3333333333333333f;
    const float t400 = t300 * tx * 0.25f;
    const float t310 = t210 * tx * 0.3333333333333333f;
    const float t301 = t201 * tx * 0.3333333333333333f;
    const float t220 = t120 * tx * 0.5f;
    const float t211 = t111 * tx * 0.5f;
    const float t202 = t102 * tx * 0.5f;
    const float t130 = t030 * tx;
    const float t121 = t021 * tx;
    const float t112 = t012 * tx;
    const float t103 = t003 * tx;
    const float t040 = t030 * ty * 0.25f;
    const float t031 = t021 * ty * 0.3333333333333333f;
    const float t022 = t012 * ty * 0.5f;
    const float t013 = t003 * ty;
    const float t004 = t003 * tz * 0.25f;
    C[0] += Q[0];
    C[1] += Q[1];
    C[2] += Q[0] * t100 + Q[2];
    C[3] += Q[1] * t100 + Q[3];
    C[4] += Q[0] * t010 + Q[4];
    C[5] += Q[1] * t010 + Q[5];
    C[6] += Q[0] * t001 + Q[6];
    C[7] += Q[1] * t001 + Q[7];
    C[8] += Q[0] * t200 + Q[2] * t100 + Q[8];
    C[9] += Q[1] * t200 + Q[3] * t100 + Q[9];
    C[10] += Q[0] * t110 + Q[2] * t010 + Q[4] * t100 + Q[10];
    C[11] += Q[1] * t110 + Q[3] * t010 + Q[5] * t100 + Q[11];
    C[12] += Q[0] * t101 + Q[2] * t001 + Q[6] * t100 + Q[12];
    C[13] += Q[1] * t101 + Q[3] * t001 + Q[7] * t100 + Q[13];
    C[14] += Q[0] * t020 + Q[4] * t010 + Q[14];
    C[15] += Q[1] * t020 + Q[5] * t010 + Q[15];
    C[16] += Q[0] * t011 + Q[4] * t001 + Q[6] * t010 + Q[16];
    C[17] += Q[1] * t011 + Q[5] * t001 + Q[7] * t010 + Q[17];
    C[18] += Q[0] * t002 + Q[6] * t001 + Q[18];
    C[19] += Q[1] * t002 + Q[7] * t001 + Q[19];
    C[20] += Q[0] * t300 + Q[2] * t200 + Q[8] * t100 + Q[20];
    C[21] += Q[1] * t300 + Q[3] * t200 + Q[9] * t100 + Q[21];
    C[22] += Q[0] * t210 + Q[2] * t110 + Q[4] * t200 + Q[8] * t010 + Q[10] * t100 + Q[22];
    C[23] += Q[1] * t210 + Q[3] * t110 + Q[5] * t200 + Q[9] * t010 + Q[11] * t100 + Q[23];
    C[24] += Q[0] * t201 + Q[2] * t101 + Q[6] * t200 + Q[8] * t001 + Q[12] * t100 + Q[24];
    C[25] += Q[1] * t201 + Q[3] * t101 + Q[7] * t200 + Q[9] * t001 + Q[13] * t100 + Q[25];
    C[26] += Q[0] * t120 + Q[2] * t020 + Q[4] * t110 + Q[10] * t010 + Q[14] * t100 + Q[26];
    C[27] += Q[1] * t120 + Q[3] * t020 + Q[5] * t110 + Q[11] * t010 + Q[15] * t100 + Q[27];
    C[28] += Q[0] * t111 + Q[2] * t011 + Q[4] * t101 + Q[6] * t110 + Q[10] * t001 + Q[12] * t010 + Q[16] * t100 + Q[28];
    C[29] += Q[1] * t111 + Q[3] * t011 + Q[5] * t101 + Q[7] * t110 + Q[11] * t001 + Q[13] * t010 + Q[17] * t100 + Q[29];
    C[30] += Q[0] * t102 + Q[2] * t002 + Q[6] * t101 + Q[12] * t001 + Q[18] * t100 + Q[30];
    C[31] += Q[1] * t102 + Q[3] * t002 + Q[7] * t101 + Q[13] * t001 + Q[19] * t100 + Q[31];
    C[32] += Q[0] * t030 + Q[4] * t020 + Q[14] * t010 + Q[32];
    C[33] += Q[1] * t030 + Q[5] * t020 + Q[15] * t010 + Q[33];
    C[34] += Q[0] * t021 + Q[4] * t011 + Q[6] * t020 + Q[14] * t001 + Q[16] * t010 + Q[34];
    C[35] += Q[1] * t021 + Q[5] * t011 + Q[7] * t020 + Q[15] * t001 + Q[17] * t010 + Q[35];
    C[36] += Q[0] * t012 + Q[4] * t002 + Q[6] * t011 + Q[16] * t001 + Q[18] * t010 + Q[36];
    C[37] += Q[1] * t012 + Q[5] * t002 + Q[7] * t011 + Q[17] * t001 + Q[19] * t010 + Q[37];
    C[38] += Q[0] * t003 + Q[6] * t002 + Q[18] * t001 + Q[38];
    C[39] += Q[1] * t003 + Q[7] * t002 + Q[19] * t001 + Q[39];
    C[40] += Q[0] * t400 + Q[2] * t300 + Q[8] * t200 + Q[20] * t100 + Q[40];
    C[41] += Q[1] * t400 + Q[3] * t300 + Q[9] * t200 + Q[21] * t100 + Q[41];
    C[42] += Q[0] * t310 + Q[2] * t210 + Q[4] * t300 + Q[8] * t110 + Q[10] * t200 + Q[20] * t010 + Q[22] * t100 + Q[42];
    C[43] += Q[1] * t310 + Q[3] * t210 + Q[5] * t300 + Q[9] * t110 + Q[11] * t200 + Q[21] * t010 + Q[23] * t100 + Q[43];
    C[44] += Q[0] * t301 + Q[2] * t201 + Q[6] * t300 + Q[8] * t101 + Q[12] * t200 + Q[20] * t001 + Q[24] * t100 + Q[44];
    C[45] += Q[1] * t301 + Q[3] * t201 + Q[7] * t300 + Q[9] * t101 + Q[13] * t200 + Q[21] * t001 + Q[25] * t100 + Q[45];
    C[46] += Q[0] * t220 + Q[2] * t120 + Q[4] * t210 + Q[8] * t020 + Q[10] * t110 + Q[14] * t200 + Q[22] * t010 + Q[26] * t100 + Q[46];
    C[47] += Q[1] * t220 + Q[3] * t120 + Q[5] * t210 + Q[9] * t020 + Q[11] * t110 + Q[15] * t200 + Q[23] * t010 + Q[27] * t100 + Q[47];
    C[48] += Q[0] * t211 + Q[2] * t111 + Q[4] * t201 + Q[6] * t210 + Q[8] * t011 + Q[10] * t101 + Q[12] * t110 + Q[16] * t200 + Q[22] * t001 + Q[24] * t010 + Q[28] * t100 + Q[48];
    C[49] += Q[1] * t211 + Q[3] * t111 + Q[5] * t201 + Q[7] * t210 + Q[9] * t011 + Q[11] * t101 + Q[13] * t110 + Q[17] * t200 + Q[23] * t001 + Q[25] * t010 + Q[29] * t100 + Q[49];
    C[50] += Q[0] * t202 + Q[2] * t102 + Q[6] * t201 + Q[8] * t002 + Q[12] * t101 + Q[18] * t200 + Q[24] * t001 + Q[30] * t100 + Q[50];
    C[51] += Q[1] * t202 + Q[3] * t102 + Q[7] * t201 + Q[9] * t002 + Q[13] * t101 + Q[19] * t200 + Q[25] * t001 + Q[31] * t100 + Q[51];
    C[52] += Q[0] * t130 + Q[2] * t030 + Q[4] * t120 + Q[10] * t020 + Q[14] * t110 + Q[26] * t010 + Q[32] * t100 + Q[52];
    C[53] += Q[1] * t130 + Q[3] * t030 + Q[5] * t120 + Q[11] * t020 + Q[15] * t110 + Q[27] * t010 + Q[33] * t100 + Q[53];
    C[54] += Q[0] * t121 + Q[2] * t021 + Q[4] * t111 + Q[6] * t120 + Q[10] * t011 + Q[12] * t020 + Q[14] * t101 + Q[16] * t110 + Q[26] * t001 + Q[28] * t010 + Q[34] * t100 + Q[54];
    C[55] += Q[1] * t121 + Q[3] * t021 + Q[5] * t111 + Q[7] * t120 + Q[11] * t011 + Q[13] * t020 + Q[15] * t101 + Q[17] * t110 + Q[27] * t001 + Q[29] * t010 + Q[35] * t100 + Q[55];
    C[56] += Q[0] * t112 + Q[2] * t012 + Q[4] * t102 + Q[6] * t111 + Q[10] * t002 + Q[12] * t011 + Q[16] * t101 + Q[18] * t110 + Q[28] * t001 + Q[30] * t010 + Q[36] * t100 + Q[56];
    C[57] += Q[1] * t112 + Q[3] * t012 + Q[5] * t102 + Q[7] * t111 + Q[11] * t002 + Q[13] * t011 + Q[17] * t101 + Q[19] * t110 + Q[29] * t001 + Q[31] * t010 + Q[37] * t100 + Q[57];
    C[58] += Q[0] * t103 + Q[2] * t003 + Q[6] * t102 + Q[12] * t002 + Q[18] * t101 + Q[30] * t001 + Q[38] * t100 + Q[58];
    C[59] += Q[1] * t103 + Q[3] * t003 + Q[7] * t102 + Q[13] * t002 + Q[19] * t101 + Q[31] * t001 + Q[39] * t100 + Q[59];
    C[60] += Q[0] * t040 + Q[4] * t030 + Q[14] * t020 + Q[32] * t010 + Q[60];
    C[61] += Q[1] * t040 + Q[5] * t030 + Q[15] * t020 + Q[33] * t010 + Q[61];
    C[62] += Q[0] * t031 + Q[4] * t021 + Q[6] * t030 + Q[14] * t011 + Q[16] * t020 + Q[32] * t001 + Q[34] * t010 + Q[62];
    C[63] += Q[1] * t031 + Q[5] * t021 + Q[7] * t030 + Q[15] * t011 + Q[17] * t020 + Q[33] * t001 + Q[35] * t010 + Q[63];
    C[64] += Q[0] * t022 + Q[4] * t012 + Q[6] * t021 + Q[14] * t002 + Q[16] * t011 + Q[18] * t020 + Q[34] * t001 + Q[36] * t010 + Q[64];
    C[65] += Q[1] * t022 + Q[5] * t012 + Q[7] * t021 + Q[15] * t002 + Q[17] * t011 + Q[19] * t020 + Q[35] * t001 + Q[37] * t010 + Q[65];
    C[66] += Q[0] * t013 + Q[4] * t003 + Q[6] * t012 + Q[16] * t002 + Q[18] * t011 + Q[36] * t001 + Q[38] * t010 + Q[66];
    C[67] += Q[1] * t013 + Q[5] * t003 + Q[7] * t012 + Q[17] * t002 + Q[19] * t011 + Q[37] * t001 + Q[39] * t010 + Q[67];
    C[68] += Q[0] * t004 + Q[6] * t003 + Q[18] * t002 + Q[38] * t001 + Q[68];
    C[69] += Q[1] * t004 + Q[7] * t003 + Q[19] * t002 + Q[39] * t001 + Q[69];
}

static inline uint32_t mi_order(uint32_t i)
{
    return i == 0u ? 0u : (i < 4u ? 1u : (i < 10u ? 2u : (i < 20u ? 3u : 4u)));
}

typedef struct leaf_job {
    bm_bem_cpu_fmm_state *s;
    float *bbox;
    uint32_t parts;
} leaf_job;

static void leaf_part(void *ctx, uint32_t idx)
{
    leaf_job *job = (leaf_job *)ctx;
    bm_bem_cpu_fmm_state *s = job->s;
    const bem_geo *g = &s->ws.g;
    const uint32_t lo = (uint32_t)(((uint64_t)s->P * idx) / job->parts);
    const uint32_t hi = (uint32_t)(((uint64_t)s->P * (idx + 1u)) / job->parts);
    const uint32_t mc = s->kc.helm ? 2u * BEM_NM : BEM_NM;
    for (uint32_t b = lo; b < hi; b++) {
        bem_node *nd = &s->nodes[s->P + b];
        float *C = s->mom + (size_t)(s->P + b) * mc;
        float *bb = job->bbox + (size_t)(s->P + b) * 6u;
        memset(C, 0, sizeof(float) * mc);
        memset(nd, 0, sizeof *nd);
        memset(bb, 0, sizeof(float) * 6u);
        const uint64_t f0 = (uint64_t)b * s->leaf;
        nd->first = f0 < s->n ? (uint32_t)f0 : s->n;
        nd->count = b < s->nl ? (uint32_t)((s->n - f0) < s->leaf ? s->n - f0 : s->leaf) : 0u;
        if (nd->count == 0u) continue;
        float mn[3] = {INFINITY, INFINITY, INFINITY};
        float mx[3] = {-INFINITY, -INFINITY, -INFINITY};
        float hmax = 0.0f;
        for (uint32_t q = 0u; q < nd->count; q++) {
            const uint32_t j = s->perm[nd->first + q];
            const float *v = s->panels + (size_t)9u * j;
            for (int k = 0; k < 9; k++) {
                mn[k % 3] = fminf(mn[k % 3], v[k]);
                mx[k % 3] = fmaxf(mx[k % 3], v[k]);
            }
            hmax = fmaxf(hmax, g->edge[j]);
        }
        nd->cx = (mn[0] + mx[0]) * 0.5f;
        nd->cy = (mn[1] + mx[1]) * 0.5f;
        nd->cz = (mn[2] + mx[2]) * 0.5f;
        float r2 = 0.0f;
        for (uint32_t q = 0u; q < nd->count; q++) {
            const float *v = s->panels + (size_t)9u * s->perm[nd->first + q];
            for (int k = 0; k < 3; k++) {
                const float dx = v[3 * k] - nd->cx, dy = v[3 * k + 1] - nd->cy,
                            dz = v[3 * k + 2] - nd->cz;
                r2 = fmaxf(r2, (dx * dx + dy * dy) + dz * dz);
            }
        }
        nd->r = sqrtf(r2);
        nd->hmax = hmax;
        for (int k = 0; k < 3; k++) {
            bb[k] = mn[k];
            bb[3 + k] = mx[k];
        }
        const float inv_rc = 1.0f / nd->r;
        for (uint32_t q = 0u; q < nd->count; q++) {
            const uint32_t j = s->perm[nd->first + q];
            const float dx = (g->cx[j] - nd->cx) * inv_rc;
            const float dy = (g->cy[j] - nd->cy) * inv_rc;
            const float dz = (g->cz[j] - nd->cz) * inv_rc;
            if (s->kc.helm) {
                p2m_helm(C, dx, dy, dz, g->nx[j], g->ny[j], g->nz[j],
                         s->ws.swr[j], s->ws.swi[j], s->ws.dwr[j] * inv_rc,
                         s->ws.dwi[j] * inv_rc);
            } else {
                p2m_lap(C, dx, dy, dz, g->nx[j], g->ny[j], g->nz[j],
                        s->ws.swr[j], s->ws.dwr[j] * inv_rc);
            }
        }
    }
}

static void upward_node(bm_bem_cpu_fmm_state *s, float *bbox, uint32_t n)
{
    const uint32_t mc = s->kc.helm ? 2u * BEM_NM : BEM_NM;
    bem_node *nd = &s->nodes[n];
    float *C = s->mom + (size_t)n * mc;
    float *bb = bbox + (size_t)n * 6u;
    const bem_node *ch[2] = {&s->nodes[2u * n], &s->nodes[2u * n + 1u]};
    const float *cb[2] = {bbox + (size_t)(2u * n) * 6u,
                          bbox + (size_t)(2u * n + 1u) * 6u};
    memset(C, 0, sizeof(float) * mc);
    memset(nd, 0, sizeof *nd);
    memset(bb, 0, sizeof(float) * 6u);
    nd->first = ch[0]->first;
    nd->count = ch[0]->count + ch[1]->count;
    if (nd->count == 0u) return;
    float mn[3] = {INFINITY, INFINITY, INFINITY};
    float mx[3] = {-INFINITY, -INFINITY, -INFINITY};
    float hmax = 0.0f;
    for (int c = 0; c < 2; c++) {
        if (ch[c]->count == 0u) continue;
        for (int k = 0; k < 3; k++) {
            mn[k] = fminf(mn[k], cb[c][k]);
            mx[k] = fmaxf(mx[k], cb[c][3 + k]);
        }
        hmax = fmaxf(hmax, ch[c]->hmax);
    }
    nd->cx = (mn[0] + mx[0]) * 0.5f;
    nd->cy = (mn[1] + mx[1]) * 0.5f;
    nd->cz = (mn[2] + mx[2]) * 0.5f;
    float r = 0.0f;
    for (int c = 0; c < 2; c++) {
        if (ch[c]->count == 0u) continue;
        const float dx = ch[c]->cx - nd->cx, dy = ch[c]->cy - nd->cy,
                    dz = ch[c]->cz - nd->cz;
        r = fmaxf(r, sqrtf((dx * dx + dy * dy) + dz * dz) + ch[c]->r);
    }
    nd->r = r;
    nd->hmax = hmax;
    for (int k = 0; k < 3; k++) {
        bb[k] = mn[k];
        bb[3 + k] = mx[k];
    }
    const float inv_r = 1.0f / r;
    for (int c = 0; c < 2; c++) {
        if (ch[c]->count == 0u) continue;
        const uint32_t cn = 2u * n + (uint32_t)c;
        const float *Cc = s->mom + (size_t)cn * mc;
        const float sg = ch[c]->r * inv_r;
        float pw[5];
        pw[0] = 1.0f;
        for (int o = 1; o < 5; o++) pw[o] = pw[o - 1] * sg;
        float Q[2u * BEM_NM];
        const float tx = (ch[c]->cx - nd->cx) * inv_r;
        const float ty = (ch[c]->cy - nd->cy) * inv_r;
        const float tz = (ch[c]->cz - nd->cz) * inv_r;
        if (s->kc.helm) {
            for (uint32_t i = 0u; i < BEM_NM; i++) {
                Q[2u * i] = Cc[2u * i] * pw[mi_order(i)];
                Q[2u * i + 1u] = Cc[2u * i + 1u] * pw[mi_order(i)];
            }
            m2m_helm(C, Q, tx, ty, tz);
        } else {
            for (uint32_t i = 0u; i < BEM_NM; i++) Q[i] = Cc[i] * pw[mi_order(i)];
            m2m_lap(C, Q, tx, ty, tz);
        }
    }
}

// Builds the sorted order, nodes, and moments for densities x.
static bm_status fmm_build(bm_bem_cpu_fmm_state *s)
{
    const bem_geo *g = &s->ws.g;
    const uint32_t n = s->n;
    float mn[3] = {INFINITY, INFINITY, INFINITY};
    float mx[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (uint32_t j = 0u; j < n; j++) {
        mn[0] = fminf(mn[0], g->cx[j]);
        mn[1] = fminf(mn[1], g->cy[j]);
        mn[2] = fminf(mn[2], g->cz[j]);
        mx[0] = fmaxf(mx[0], g->cx[j]);
        mx[1] = fmaxf(mx[1], g->cy[j]);
        mx[2] = fmaxf(mx[2], g->cz[j]);
    }
    const float ext = fmaxf(fmaxf(mx[0] - mn[0], mx[1] - mn[1]), mx[2] - mn[2]);
    float sc = 0.0f;
    if (ext >= 1.0e-30f) {
        int e = 0;
        (void)frexpf(ext, &e);
        sc = ldexpf(1.0f, 10 - e);
    }
    size_t bytes = 0u;
    if (mul_ov_sz((size_t)n, 4u * sizeof(uint32_t), &bytes)) return BM_ERR_RANGE;
    int slot = -1;
    uint32_t *tmp = (uint32_t *)bem_scratch_get(bytes + 1024u * sizeof(uint32_t), &slot);
    if (tmp == NULL) return BM_ERR_MEMORY;
    uint32_t *code_a = tmp, *idx_a = tmp + n, *code_b = tmp + 2u * (size_t)n,
             *idx_b = tmp + 3u * (size_t)n, *hist = tmp + 4u * (size_t)n;
    for (uint32_t j = 0u; j < n; j++) {
        const float c[3] = {g->cx[j], g->cy[j], g->cz[j]};
        uint32_t q[3];
        for (int a = 0; a < 3; a++) {
            const float t = fminf(floorf((c[a] - mn[a]) * sc), 1023.0f);
            q[a] = (uint32_t)fmaxf(t, 0.0f);
        }
        code_a[j] = (spread10(q[0]) << 2) | (spread10(q[1]) << 1) | spread10(q[2]);
        idx_a[j] = j;
    }
    for (uint32_t pass = 0u; pass < 3u; pass++) {
        const uint32_t sh = 10u * pass;
        memset(hist, 0, 1024u * sizeof(uint32_t));
        for (uint32_t j = 0u; j < n; j++) hist[(code_a[j] >> sh) & 1023u]++;
        uint32_t sum = 0u;
        for (uint32_t b = 0u; b < 1024u; b++) {
            const uint32_t c = hist[b];
            hist[b] = sum;
            sum += c;
        }
        for (uint32_t j = 0u; j < n; j++) {
            const uint32_t d = hist[(code_a[j] >> sh) & 1023u]++;
            code_b[d] = code_a[j];
            idx_b[d] = idx_a[j];
        }
        uint32_t *t = code_a;
        code_a = code_b;
        code_b = t;
        t = idx_a;
        idx_a = idx_b;
        idx_b = t;
    }
    memcpy(s->perm, idx_a, sizeof(uint32_t) * n);
    bem_scratch_put(slot, tmp);

    float *bbox = NULL;
    int bslot = -1;
    bbox = (float *)bem_scratch_get(sizeof(float) * 12u * (size_t)s->P, &bslot);
    if (bbox == NULL) return BM_ERR_MEMORY;
    memset(&s->nodes[0], 0, sizeof(bem_node));
    leaf_job lj;
    lj.s = s;
    lj.bbox = bbox;
    lj.parts = resolve_threads(s->threads, s->P, 64u);
    if (lj.parts <= 1u) {
        leaf_part(&lj, 0u);
    } else {
        bm_sme_pool_run(leaf_part, &lj, lj.parts);
    }
    for (uint32_t nd = s->P - 1u; nd >= 1u; nd--) upward_node(s, bbox, nd);
    bem_scratch_put(bslot, bbox);
    const uint32_t mc = s->kc.helm ? 2u * BEM_NM : BEM_NM;
    memset(s->mom, 0, sizeof(float) * mc);
    uint32_t levels = 1u;
    for (uint32_t p = s->P; p > 1u; p >>= 1u) levels++;
    s->levels = levels;
    return BM_OK;
}

static void fmm_group(const bm_bem_cpu_fmm_state *s, uint32_t b, float *ys,
                      uint64_t *pairs, uint64_t *exps)
{
    const bem_geo *g = &s->ws.g;
    const bem_node *gn = &s->nodes[s->P + b];
    const uint32_t t0 = gn->first, cnt = gn->count;
    if (cnt == 0u) return;
    const int helm = s->kc.helm;
    const uint32_t mc = helm ? 2u * BEM_NM : BEM_NM;
    double ar[BM_BEM_MAX_LEAF], ai[BM_BEM_MAX_LEAF];
    float xs[BM_BEM_MAX_LEAF][3];
    uint32_t self[BM_BEM_MAX_LEAF];
    for (uint32_t q = 0u; q < cnt; q++) {
        const uint32_t i = s->perm[t0 + q];
        self[q] = i;
        xs[q][0] = g->cx[i];
        xs[q][1] = g->cy[i];
        xs[q][2] = g->cz[i];
        ar[q] = 0.0;
        ai[q] = 0.0;
    }
    const float theta = s->theta;
    const float two_theta = 2.0f * theta;
    uint64_t np = 0u, ne = 0u;
    uint32_t nidx = 1u;
    while (nidx != 0u) {
        const bem_node *nd = &s->nodes[nidx];
        int descend = 0;
        if (nd->count > 0u) {
            const float dx = gn->cx - nd->cx, dy = gn->cy - nd->cy,
                        dz = gn->cz - nd->cz;
            const float dmin = sqrtf((dx * dx + dy * dy) + dz * dz) - gn->r;
            const int accept = dmin > 0.0f && nd->r < theta * dmin &&
                               (dmin - nd->r) >= s->kc.far_ratio * nd->hmax &&
                               (!helm || s->kc.k * nd->r < two_theta);
            if (accept) {
                const float *C = s->mom + (size_t)nidx * mc;
                for (uint32_t q = 0u; q < cnt; q++) {
                    const float R[3] = {xs[q][0] - nd->cx, xs[q][1] - nd->cy,
                                        xs[q][2] - nd->cz};
                    if (helm) {
                        m2p_helm(C, nd->r, s->kc.k, R, &ar[q], &ai[q]);
                    } else {
                        m2p_lap(C, nd->r, R, &ar[q]);
                    }
                }
                ne += cnt;
            } else if (nidx >= s->P) {
                for (uint32_t q = 0u; q < cnt; q++) {
                    for (uint32_t u = 0u; u < nd->count; u++) {
                        const uint32_t j = s->perm[nd->first + u];
                        slow_add(&s->ws, s->panels, j, xs[q], self[q], &s->kc,
                                 &ar[q], &ai[q]);
                    }
                }
                np += (uint64_t)cnt * nd->count;
            } else {
                descend = 1;
            }
        }
        if (descend) {
            nidx <<= 1u;
        } else {
            while (nidx & 1u) nidx >>= 1u;
            if (nidx != 0u) nidx++;
        }
    }
    for (uint32_t q = 0u; q < cnt; q++) {
        if (helm) {
            ys[2u * (t0 + q)] = (float)(ar[q] * k_inv4pi_d);
            ys[2u * (t0 + q) + 1u] = (float)(ai[q] * k_inv4pi_d);
        } else {
            ys[t0 + q] = (float)(ar[q] * k_inv4pi_d);
        }
    }
    *pairs += np;
    *exps += ne;
}

typedef struct group_job {
    const bm_bem_cpu_fmm_state *s;
    float *ys;
    uint32_t g0, g1;
    _Atomic uint32_t next;
    _Atomic uint64_t pairs, exps;
} group_job;

static void group_part(void *ctx, uint32_t idx)
{
    (void)idx;
    group_job *job = (group_job *)ctx;
    uint64_t np = 0u, ne = 0u;
    for (;;) {
        const uint32_t c = atomic_fetch_add_explicit(&job->next, 1u,
                                                     memory_order_relaxed);
        if (c >= job->g1 - job->g0) break;
        fmm_group(job->s, job->g0 + c, job->ys, &np, &ne);
    }
    atomic_fetch_add_explicit(&job->pairs, np, memory_order_relaxed);
    atomic_fetch_add_explicit(&job->exps, ne, memory_order_relaxed);
}

__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_fmm_begin(const float *panels, const float *x,
                     const bm_bem_fmm_params *p, uint32_t *perm, void *nodes,
                     float *moments, bm_bem_cpu_fmm_state **out);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_fmm_groups(bm_bem_cpu_fmm_state *s, float *y_sorted, uint32_t g0,
                      uint32_t g1, uint64_t *pairs, uint64_t *exps);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_fmm_end(bm_bem_cpu_fmm_state *s, const float *y_sorted, float *y);
__attribute__((visibility("hidden"))) void
bm_bem_cpu_fmm_shape(const bm_bem_cpu_fmm_state *s, uint32_t *leaves,
                     uint32_t *levels);

// Validates panels and x, then builds the tree into the caller's perm
// ([n] u32), nodes ([2P] 32-byte records) and moments ([2P][35] real or
// complex); NULL storage is allocated internally.
bm_status bm_bem_cpu_fmm_begin(const float *panels, const float *x,
                               const bm_bem_fmm_params *p, uint32_t *perm,
                               void *nodes, float *moments,
                               bm_bem_cpu_fmm_state **out)
{
    *out = NULL;
    bm_bem_cpu_fmm_state *s = (bm_bem_cpu_fmm_state *)calloc(1u, sizeof *s);
    if (s == NULL) return BM_ERR_MEMORY;
    s->own_slot = -1;
    s->ws.slot = -1;
    s->kc.helm = p->kernel == BM_BEM_HELMHOLTZ;
    s->kc.k = p->wavenumber;
    s->kc.near_ratio = resolve_near(p->near_ratio);
    s->kc.far_ratio = resolve_far(p->far_ratio);
    s->panels = panels;
    s->x = x;
    s->alpha[0] = p->alpha[0];
    s->alpha[1] = p->alpha[1];
    s->theta = p->theta == 0.0f ? BM_BEM_DEFAULT_THETA : p->theta;
    s->n = p->n_panels;
    s->leaf = p->leaf_size == 0u ? BM_BEM_DEFAULT_LEAF : p->leaf_size;
    s->nl = (uint32_t)(((uint64_t)s->n + s->leaf - 1u) / s->leaf);
    s->P = bm_bem_fmm_slots(s->n, s->leaf);
    s->threads = p->threads;
    bm_status st = ws_open(&s->ws, panels, s->n, &s->kc, p->threads, 0u);
    if (st == BM_OK) {
        st = values_finite(x, (size_t)s->n * (s->kc.helm ? 2u : 1u));
    }
    if (st != BM_OK) {
        bm_bem_cpu_fmm_end(s, NULL, NULL);
        return st;
    }
    const size_t mc = s->kc.helm ? 2u * BEM_NM : BEM_NM;
    if (perm == NULL || nodes == NULL || moments == NULL) {
        const size_t bytes = sizeof(uint32_t) * (size_t)s->n +
                             sizeof(bem_node) * 2u * (size_t)s->P +
                             sizeof(float) * mc * 2u * (size_t)s->P;
        char *blk = (char *)bem_scratch_get(bytes, &s->own_slot);
        if (blk == NULL) {
            bm_bem_cpu_fmm_end(s, NULL, NULL);
            return BM_ERR_MEMORY;
        }
        s->own = blk;
        nodes = blk;
        moments = (float *)(blk + sizeof(bem_node) * 2u * (size_t)s->P);
        perm = (uint32_t *)(blk + sizeof(bem_node) * 2u * (size_t)s->P +
                            sizeof(float) * mc * 2u * (size_t)s->P);
    }
    s->perm = perm;
    s->nodes = (bem_node *)nodes;
    s->mom = moments;
    ws_weights(&s->ws, x, x, p->beta, p->gamma, s->kc.helm);
    st = fmm_build(s);
    if (st != BM_OK) {
        bm_bem_cpu_fmm_end(s, NULL, NULL);
        return st;
    }
    *out = s;
    return BM_OK;
}

void bm_bem_cpu_fmm_shape(const bm_bem_cpu_fmm_state *s, uint32_t *leaves,
                          uint32_t *levels)
{
    *leaves = s->nl;
    *levels = s->levels;
}

// Evaluates target groups [g0, g1) into y_sorted (sorted order, scaled by
// 1/(4 pi), alpha term excluded).
bm_status bm_bem_cpu_fmm_groups(bm_bem_cpu_fmm_state *s, float *y_sorted,
                                uint32_t g0, uint32_t g1, uint64_t *pairs,
                                uint64_t *exps)
{
    if (g1 > s->nl) g1 = s->nl;
    group_job job;
    job.s = s;
    job.ys = y_sorted;
    job.g0 = g0;
    job.g1 = g1;
    atomic_init(&job.next, 0u);
    atomic_init(&job.pairs, 0u);
    atomic_init(&job.exps, 0u);
    if (g1 > g0) {
        const uint32_t parts = resolve_threads(s->threads, g1 - g0, 2u);
        if (parts <= 1u) {
            group_part(&job, 0u);
        } else {
            bm_sme_pool_run(group_part, &job, parts);
        }
    }
    if (pairs != NULL) *pairs = atomic_load(&job.pairs);
    if (exps != NULL) *exps = atomic_load(&job.exps);
    return BM_OK;
}

// Writes y[perm[t]] = alpha x[perm[t]] + y_sorted[t] and releases s. Either
// array may be NULL to release only.
bm_status bm_bem_cpu_fmm_end(bm_bem_cpu_fmm_state *s, const float *y_sorted,
                             float *y)
{
    bm_status st = BM_OK;
    if (s == NULL) return BM_OK;
    if (y_sorted != NULL && y != NULL) {
        const float ar = s->alpha[0], aim = s->alpha[1];
        int bad = 0;
        for (uint32_t t = 0u; t < s->n; t++) {
            const uint32_t i = s->perm[t];
            if (s->kc.helm) {
                float tr, ti;
                cmul(ar, aim, s->x[2u * i], s->x[2u * i + 1u], &tr, &ti);
                y[2u * i] = tr + y_sorted[2u * t];
                y[2u * i + 1u] = ti + y_sorted[2u * t + 1u];
                if (!isfinite(y[2u * i]) || !isfinite(y[2u * i + 1u])) bad = 1;
            } else {
                y[i] = ar * s->x[i] + y_sorted[t];
                if (!isfinite(y[i])) bad = 1;
            }
        }
        if (bad) st = BM_ERR_RANGE;
    }
    ws_close(&s->ws);
    if (s->own != NULL) bem_scratch_put(s->own_slot, s->own);
    free(s);
    return st;
}

// ---------------------------------------------------------------------------
// Input Checks & Output Statistics
// ---------------------------------------------------------------------------

__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_check_panels(const float *panels, uint32_t n);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_check_values(const float *v, size_t count);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_check_targets(const float *t, uint32_t m, int directions);

bm_status bm_bem_cpu_check_panels(const float *panels, uint32_t n)
{
    const bem_kc kc = {0, 0.0f, 1.0f, 1.0f};
    int bad = 0;
    for (uint32_t j = 0u; j < n; j++) {
        float c[3], nn[3], a, h, n2, f2;
        bad |= panel_prep(panels + (size_t)9u * j, &kc, c, nn, &a, &h, &n2, &f2);
        if (bad & 1) break;
    }
    if (bad & 1) return BM_ERR_NONFINITE;
    return (bad & 2) ? BM_ERR_RANGE : BM_OK;
}

bm_status bm_bem_cpu_check_values(const float *v, size_t count)
{
    return values_finite(v, count);
}

bm_status bm_bem_cpu_check_targets(const float *t, uint32_t m, int directions)
{
    if (values_finite(t, (size_t)m * 3u) != BM_OK) return BM_ERR_NONFINITE;
    for (uint32_t i = 0u; i < m; i++) {
        const float *p = t + (size_t)3u * i;
        if (fabsf(p[0]) > BM_BEM_MAX_COORD || fabsf(p[1]) > BM_BEM_MAX_COORD ||
            fabsf(p[2]) > BM_BEM_MAX_COORD) {
            return BM_ERR_RANGE;
        }
        if (directions && !(dot3(p, p) > 0.0f)) return BM_ERR_RANGE;
    }
    return BM_OK;
}

static void output_stats(const float *v, size_t count, int cpx, double *rms,
                         double *peak)
{
    double s = 0.0, pk = 0.0;
    for (size_t i = 0u; i < count; i++) {
        double m2 = (double)v[cpx ? 2u * i : i] * (double)v[cpx ? 2u * i : i];
        if (cpx) m2 += (double)v[2u * i + 1u] * (double)v[2u * i + 1u];
        s += m2;
        if (m2 > pk) pk = m2;
    }
    *rms = count > 0u ? sqrt(s / (double)count) : 0.0;
    *peak = sqrt(pk);
}

static bem_kc make_kc(bm_bem_kernel kernel, float k, float near_ratio,
                      float far_ratio)
{
    bem_kc kc;
    kc.helm = kernel == BM_BEM_HELMHOLTZ;
    kc.k = k;
    kc.near_ratio = resolve_near(near_ratio);
    kc.far_ratio = resolve_far(far_ratio);
    return kc;
}

// ---------------------------------------------------------------------------
// Restarted GMRES(m) with Diagonal Right Preconditioning
// ---------------------------------------------------------------------------

typedef struct cplx_d {
    double re, im;
} cplx_d;

static inline cplx_d cd(double re, double im)
{
    cplx_d c = {re, im};
    return c;
}

static inline cplx_d cd_mul(cplx_d a, cplx_d b)
{
    return cd(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

static inline cplx_d cd_conj(cplx_d a) { return cd(a.re, -a.im); }

static inline double cd_abs(cplx_d a) { return hypot(a.re, a.im); }

// sum conj(a_i) b_i over n entries (interleaved complex when cpx).
static cplx_d vdot(const float *a, const float *b, uint32_t n, int cpx)
{
    double sr = 0.0, si = 0.0;
    if (!cpx) {
        for (uint32_t i = 0u; i < n; i++) sr += (double)a[i] * (double)b[i];
        return cd(sr, 0.0);
    }
    for (uint32_t i = 0u; i < n; i++) {
        const double ar = a[2u * i], ai = a[2u * i + 1u];
        const double br = b[2u * i], bi = b[2u * i + 1u];
        sr += ar * br + ai * bi;
        si += ar * bi - ai * br;
    }
    return cd(sr, si);
}

static double vnorm(const float *a, uint32_t n, int cpx)
{
    return sqrt(vdot(a, a, n, cpx).re);
}

// y += c x
static void vaxpy(float *y, cplx_d c, const float *x, uint32_t n, int cpx)
{
    if (!cpx) {
        for (uint32_t i = 0u; i < n; i++) y[i] = (float)((double)y[i] + c.re * (double)x[i]);
        return;
    }
    for (uint32_t i = 0u; i < n; i++) {
        const double xr = x[2u * i], xi = x[2u * i + 1u];
        y[2u * i] = (float)((double)y[2u * i] + (c.re * xr - c.im * xi));
        y[2u * i + 1u] = (float)((double)y[2u * i + 1u] + (c.re * xi + c.im * xr));
    }
}

static void vscale(float *y, double s, uint32_t n, int cpx)
{
    const size_t m = (size_t)n * (cpx ? 2u : 1u);
    for (size_t i = 0u; i < m; i++) y[i] = (float)((double)y[i] * s);
}

// out = d .* v (elementwise complex when cpx)
static void vdiag(float *out, const float *d, const float *v, uint32_t n,
                  int cpx)
{
    if (!cpx) {
        for (uint32_t i = 0u; i < n; i++) out[i] = d[i] * v[i];
        return;
    }
    for (uint32_t i = 0u; i < n; i++) {
        cmul(d[2u * i], d[2u * i + 1u], v[2u * i], v[2u * i + 1u], &out[2u * i],
             &out[2u * i + 1u]);
    }
}

typedef struct bem_op {
    bem_ws ws;
    const float *panels;
    bem_kc kc;
    float alpha[2], beta[2], gamma[2];
    uint32_t threads;
} bem_op;

static bm_status op_apply(bem_op *op, const float *in, float *out)
{
    ws_weights(&op->ws, in, in, op->beta, op->gamma, op->kc.helm);
    row_job job;
    memset(&job, 0, sizeof job);
    job.ws = &op->ws;
    job.panels = op->panels;
    job.kc = op->kc;
    job.mode = ROW_MATVEC;
    job.x = in;
    job.y = out;
    job.alpha[0] = op->alpha[0];
    job.alpha[1] = op->alpha[1];
    job.r0 = 0u;
    job.r1 = op->ws.g.n;
    return row_run(&job, op->threads);
}

// Diagonal right preconditioner: minv_i = 1 / (alpha + beta S_ii), or 1 when
// disabled or when that diagonal is 0 or its reciprocal overflows.
static void build_minv(bem_op *op, float *minv, int enabled)
{
    const uint32_t n = op->ws.g.n;
    const int cpx = op->kc.helm;
    for (uint32_t i = 0u; i < n; i++) {
        double dr = 1.0, di = 0.0;
        if (enabled) {
            const bem_pair p = pair_self(&op->ws.g, op->panels, i, &op->kc);
            const double sr = (double)p.sr * k_inv4pi_d, si = (double)p.si * k_inv4pi_d;
            const double ar = (double)op->alpha[0] + ((double)op->beta[0] * sr - (double)op->beta[1] * si);
            const double ai = (double)op->alpha[1] + ((double)op->beta[0] * si + (double)op->beta[1] * sr);
            const double m2 = ar * ar + ai * ai;
            if (m2 > 0.0) {
                const double ir = ar / m2, ii = -ai / m2;
                if (isfinite((float)ir) && isfinite((float)ii)) {
                    dr = ir;
                    di = ii;
                }
            }
        }
        if (cpx) {
            minv[2u * i] = (float)dr;
            minv[2u * i + 1u] = (float)di;
        } else {
            minv[i] = (float)dr;
        }
    }
}

typedef struct gmres_out {
    uint32_t iters, restarts, converged;
    double rel_res;
} gmres_out;

static bm_status gmres_run(bem_op *op, const float *b, float *x, uint32_t m,
                           uint32_t max_iters, float rtol, uint32_t flags,
                           gmres_out *res)
{
    const uint32_t n = op->ws.g.n;
    const int cpx = op->kc.helm;
    const size_t vl = (size_t)n * (cpx ? 2u : 1u);
    const int fixed = (flags & BM_BEM_FLAG_FIXED_ITERS) != 0u;
    memset(res, 0, sizeof *res);
    size_t floats = 0u, bytes = 0u;
    if (mul_ov_sz(vl, (size_t)m + 4u, &floats) ||
        mul_ov_sz(floats, sizeof(float), &bytes)) {
        return BM_ERR_RANGE;
    }
    int slot = -1;
    float *blk = (float *)bem_scratch_get(bytes, &slot);
    if (blk == NULL) return BM_ERR_MEMORY;
    float *V = blk;
    float *z = blk + vl * ((size_t)m + 1u);
    float *r = z + vl;
    float *minv = r + vl;
    build_minv(op, minv, (flags & BM_BEM_FLAG_NO_PRECOND) == 0u);
    memset(x, 0, vl * sizeof(float));
    const double bnorm = vnorm(b, n, cpx);
    if (bnorm == 0.0) {
        res->converged = 1u;
        bem_scratch_put(slot, blk);
        return BM_OK;
    }
    const double tol = (double)rtol * bnorm;
    memcpy(r, b, vl * sizeof(float));
    double rnorm = bnorm;
    cplx_d H[BM_BEM_MAX_RESTART + 1u][BM_BEM_MAX_RESTART];
    cplx_d g[BM_BEM_MAX_RESTART + 1u];
    double cs[BM_BEM_MAX_RESTART];
    cplx_d sn[BM_BEM_MAX_RESTART];
    uint32_t total = 0u, cycles = 0u;
    int conv = 0, brk = 0;
    double last_est = rnorm;
    bm_status st = BM_OK;
    for (;;) {
        if (!fixed && rnorm <= tol) {
            conv = 1;
            break;
        }
        if (total >= max_iters || rnorm == 0.0) break;
        cycles++;
        memcpy(V, r, vl * sizeof(float));
        vscale(V, 1.0 / rnorm, n, cpx);
        for (uint32_t i = 0u; i <= m; i++) g[i] = cd(0.0, 0.0);
        g[0] = cd(rnorm, 0.0);
        uint32_t k = 0u;
        int stop = 0;
        while (k < m && total < max_iters) {
            float *w = V + vl * ((size_t)k + 1u);
            vdiag(z, minv, V + vl * (size_t)k, n, cpx);
            st = op_apply(op, z, w);
            if (st != BM_OK) break;
            for (uint32_t l = 0u; l <= k; l++) H[l][k] = cd(0.0, 0.0);
            for (int pass = 0; pass < 2; pass++) {
                cplx_d h[BM_BEM_MAX_RESTART];
                for (uint32_t l = 0u; l <= k; l++) h[l] = vdot(V + vl * l, w, n, cpx);
                for (uint32_t l = 0u; l <= k; l++) {
                    vaxpy(w, cd(-h[l].re, -h[l].im), V + vl * l, n, cpx);
                    H[l][k].re += h[l].re;
                    H[l][k].im += h[l].im;
                }
            }
            const double hn = vnorm(w, n, cpx);
            for (uint32_t l = 0u; l < k; l++) {
                const cplx_d a = H[l][k], bb = H[l + 1u][k];
                const cplx_d t0 = cd_mul(sn[l], bb);
                H[l][k] = cd(cs[l] * a.re + t0.re, cs[l] * a.im + t0.im);
                const cplx_d t1 = cd_mul(cd_conj(sn[l]), a);
                H[l + 1u][k] = cd(cs[l] * bb.re - t1.re, cs[l] * bb.im - t1.im);
            }
            const cplx_d a = H[k][k];
            const double aa = cd_abs(a);
            const double t = hypot(aa, hn);
            if (aa == 0.0) {
                cs[k] = 0.0;
                sn[k] = cd(1.0, 0.0);
            } else {
                cs[k] = aa / t;
                sn[k] = cd(a.re / aa * hn / t, a.im / aa * hn / t);
            }
            H[k][k] = aa == 0.0 ? cd(hn, 0.0) : cd(a.re / aa * t, a.im / aa * t);
            const cplx_d gk = g[k];
            const cplx_d ng = cd_mul(cd_conj(sn[k]), gk);
            g[k + 1u] = cd(-ng.re, -ng.im);
            g[k] = cd(cs[k] * gk.re, cs[k] * gk.im);
            total++;
            k++;
            last_est = cd_abs(g[k]);
            if (!(hn > 0.0)) {
                brk = 1;
                stop = 1;
                break;
            }
            if (!fixed && last_est <= tol) {
                stop = 1;
                break;
            }
            vscale(w, 1.0 / hn, n, cpx);
        }
        if (st != BM_OK) break;
        cplx_d y[BM_BEM_MAX_RESTART];
        for (int i = (int)k - 1; i >= 0; i--) {
            cplx_d s = g[i];
            for (uint32_t l = (uint32_t)i + 1u; l < k; l++) {
                const cplx_d t = cd_mul(H[i][l], y[l]);
                s.re -= t.re;
                s.im -= t.im;
            }
            const cplx_d d = H[i][i];
            const double m2 = d.re * d.re + d.im * d.im;
            y[i] = m2 > 0.0 ? cd((s.re * d.re + s.im * d.im) / m2,
                                 (s.im * d.re - s.re * d.im) / m2)
                            : cd(0.0, 0.0);
        }
        memset(z, 0, vl * sizeof(float));
        for (uint32_t l = 0u; l < k; l++) vaxpy(z, y[l], V + vl * l, n, cpx);
        vdiag(r, minv, z, n, cpx);
        vaxpy(x, cd(1.0, 0.0), r, n, cpx);
        st = op_apply(op, x, r);
        if (st != BM_OK) break;
        for (size_t i = 0u; i < vl; i++) r[i] = b[i] - r[i];
        rnorm = vnorm(r, n, cpx);
        if (stop) {
            if (!brk || rnorm <= tol) conv = 1;
            break;
        }
    }
    (void)brk;
    if (st == BM_OK && !conv && last_est <= tol) conv = 1;
    if (st == BM_OK && !all_finite(x, vl)) st = BM_ERR_RANGE;
    res->iters = total;
    res->restarts = cycles > 0u ? cycles - 1u : 0u;
    res->converged = conv ? 1u : 0u;
    res->rel_res = rnorm / bnorm;
    bem_scratch_put(slot, blk);
    return st;
}

// ---------------------------------------------------------------------------
// Row-Range Workers (shared with the whole-machine engine)
// ---------------------------------------------------------------------------

__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_assemble_rows(const float *panels, float *s_out, float *d_out,
                         const bm_bem_assemble_params *p, uint32_t r0,
                         uint32_t r1);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_matvec_rows(const float *panels, const float *x, float *y,
                       const bm_bem_matvec_params *p, uint32_t r0,
                       uint32_t r1);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_eval_rows(const float *panels, const float *sigma, const float *mu,
                     const float *targets, float *value_out, float *field_out,
                     const bm_bem_eval_params *p, uint32_t t0, uint32_t t1);

bm_status bm_bem_cpu_assemble_rows(const float *panels, float *s_out,
                                   float *d_out,
                                   const bm_bem_assemble_params *p,
                                   uint32_t r0, uint32_t r1)
{
    const bem_kc kc = make_kc(p->kernel, p->wavenumber, p->near_ratio, p->far_ratio);
    bem_ws ws;
    bm_status st = ws_open(&ws, panels, p->n_panels, &kc, p->threads, 0u);
    if (st == BM_OK) {
        asm_job job;
        memset(&job, 0, sizeof job);
        job.g = &ws.g;
        job.panels = panels;
        job.kc = kc;
        job.s_out = s_out;
        job.d_out = d_out;
        job.r0 = r0;
        job.r1 = r1;
        st = asm_run(&job, p->threads);
    }
    ws_close(&ws);
    return st;
}

bm_status bm_bem_cpu_matvec_rows(const float *panels, const float *x, float *y,
                                 const bm_bem_matvec_params *p, uint32_t r0,
                                 uint32_t r1)
{
    const bem_kc kc = make_kc(p->kernel, p->wavenumber, p->near_ratio, p->far_ratio);
    bem_ws ws;
    bm_status st = ws_open(&ws, panels, p->n_panels, &kc, p->threads, 0u);
    if (st == BM_OK) {
        ws_weights(&ws, x, x, p->beta, p->gamma, kc.helm);
        row_job job;
        memset(&job, 0, sizeof job);
        job.ws = &ws;
        job.panels = panels;
        job.kc = kc;
        job.mode = ROW_MATVEC;
        job.x = x;
        job.y = y;
        job.alpha[0] = p->alpha[0];
        job.alpha[1] = p->alpha[1];
        job.r0 = r0;
        job.r1 = r1;
        st = row_run(&job, p->threads);
    }
    ws_close(&ws);
    return st;
}

bm_status bm_bem_cpu_eval_rows(const float *panels, const float *sigma,
                               const float *mu, const float *targets,
                               float *value_out, float *field_out,
                               const bm_bem_eval_params *p, uint32_t t0,
                               uint32_t t1)
{
    const bem_kc kc = make_kc(p->kernel, p->wavenumber, p->near_ratio, p->far_ratio);
    bem_ws ws;
    bm_status st = ws_open(&ws, panels, p->n_panels, &kc, p->threads, 0u);
    if (st == BM_OK) {
        ws_weights(&ws, sigma, mu, p->beta, p->gamma, kc.helm);
        row_job job;
        memset(&job, 0, sizeof job);
        job.ws = &ws;
        job.panels = panels;
        job.kc = kc;
        job.mode = (p->flags & BM_BEM_FLAG_FIELD) != 0u
                       ? ROW_FIELD
                       : ((p->flags & BM_BEM_FLAG_FAR_FIELD) != 0u ? ROW_FAR : ROW_EVAL);
        job.y = value_out;
        job.field = field_out;
        job.targets = targets;
        job.r0 = t0;
        job.r1 = t1;
        st = row_run(&job, p->threads);
    }
    ws_close(&ws);
    return st;
}

// ---------------------------------------------------------------------------
// Direct CPU C11 API
// ---------------------------------------------------------------------------

static void info_reset(bm_bem_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
}

bm_status bm_cpu_bem_assemble_f32(const float *panels, float *s_out,
                                  float *d_out,
                                  const bm_bem_assemble_params *params,
                                  bm_bem_info *info)
{
    info_reset(info);
    bm_status st = bm_bem_assemble_params_check(params);
    if (st != BM_OK) return st;
    if (panels == NULL || (s_out == NULL && d_out == NULL)) return BM_ERR_ARG;
    const size_t n = params->n_panels;
    const size_t e = elem_bytes(params->kernel);
    const size_t pb = n * 36u, ob = n * n * e;
    if (ptrs_overlap(s_out, ob, d_out, ob) || ptrs_overlap(s_out, ob, panels, pb) ||
        ptrs_overlap(d_out, ob, panels, pb)) {
        return BM_ERR_ARG;
    }
    st = bm_bem_cpu_assemble_rows(panels, s_out, d_out, params, 0u, params->n_panels);
    if (info != NULL && (st == BM_OK || st == BM_ERR_RANGE)) {
        info->cpu_items = params->n_panels;
        info->mean_direct_pairs = (double)n;
        output_stats(s_out != NULL ? s_out : d_out, n * n, e == 8u,
                     &info->output_norm, &info->output_peak);
    }
    return st;
}

bm_status bm_cpu_bem_matvec_f32(const float *panels, const float *x, float *y,
                                const bm_bem_matvec_params *params,
                                bm_bem_info *info)
{
    info_reset(info);
    bm_status st = bm_bem_matvec_params_check(params);
    if (st != BM_OK) return st;
    if (panels == NULL || x == NULL || y == NULL) return BM_ERR_ARG;
    const size_t n = params->n_panels;
    const size_t e = elem_bytes(params->kernel);
    if (ptrs_overlap(y, n * e, x, n * e) || ptrs_overlap(y, n * e, panels, n * 36u)) {
        return BM_ERR_ARG;
    }
    const bm_status sv = values_finite(x, n * (e / 4u));
    const bm_status sp = bm_bem_cpu_check_panels(panels, params->n_panels);
    st = merge_err(sp, sv);
    if (st != BM_OK) return st;
    st = bm_bem_cpu_matvec_rows(panels, x, y, params, 0u, params->n_panels);
    if (info != NULL && (st == BM_OK || st == BM_ERR_RANGE)) {
        info->cpu_items = params->n_panels;
        info->mean_direct_pairs = (double)n;
        output_stats(y, n, e == 8u, &info->output_norm, &info->output_peak);
    }
    return st;
}

bm_status bm_cpu_bem_fmm_f32(const float *panels, const float *x, float *y,
                             const bm_bem_fmm_params *params,
                             bm_bem_info *info)
{
    info_reset(info);
    bm_status st = bm_bem_fmm_params_check(params);
    if (st != BM_OK) return st;
    if (panels == NULL || x == NULL || y == NULL) return BM_ERR_ARG;
    const size_t n = params->n_panels;
    const size_t e = elem_bytes(params->kernel);
    if (ptrs_overlap(y, n * e, x, n * e) || ptrs_overlap(y, n * e, panels, n * 36u)) {
        return BM_ERR_ARG;
    }
    const bm_status sv = values_finite(x, n * (e / 4u));
    const bm_status sp = bm_bem_cpu_check_panels(panels, params->n_panels);
    st = merge_err(sp, sv);
    if (st != BM_OK) return st;
    bm_bem_cpu_fmm_state *s = NULL;
    st = bm_bem_cpu_fmm_begin(panels, x, params, NULL, NULL, NULL, &s);
    if (st != BM_OK) return st;
    int slot = -1;
    float *ys = (float *)bem_scratch_get(n * e, &slot);
    if (ys == NULL) {
        bm_bem_cpu_fmm_end(s, NULL, NULL);
        return BM_ERR_MEMORY;
    }
    uint64_t pairs = 0u, exps = 0u;
    bm_bem_cpu_fmm_groups(s, ys, 0u, s->nl, &pairs, &exps);
    uint32_t leaves = 0u, levels = 0u;
    bm_bem_cpu_fmm_shape(s, &leaves, &levels);
    st = bm_bem_cpu_fmm_end(s, ys, y);
    bem_scratch_put(slot, ys);
    if (info != NULL && (st == BM_OK || st == BM_ERR_RANGE)) {
        info->cpu_items = leaves;
        info->tree_leaves = leaves;
        info->tree_levels = levels;
        info->mean_direct_pairs = (double)pairs / (double)n;
        info->mean_expansions = (double)exps / (double)n;
        output_stats(y, n, e == 8u, &info->output_norm, &info->output_peak);
    }
    return st;
}

bm_status bm_cpu_bem_solve_f32(const float *panels, const float *b, float *x,
                               const bm_bem_solve_params *params,
                               bm_bem_info *info)
{
    info_reset(info);
    bm_status st = bm_bem_solve_params_check(params);
    if (st != BM_OK) return st;
    if (panels == NULL || b == NULL || x == NULL) return BM_ERR_ARG;
    const size_t n = params->n_panels;
    const size_t e = elem_bytes(params->kernel);
    if (ptrs_overlap(x, n * e, b, n * e) || ptrs_overlap(x, n * e, panels, n * 36u)) {
        return BM_ERR_ARG;
    }
    const bm_status sv = values_finite(b, n * (e / 4u));
    const bm_status sp = bm_bem_cpu_check_panels(panels, params->n_panels);
    st = merge_err(sp, sv);
    if (st != BM_OK) return st;
    bem_op op;
    memset(&op, 0, sizeof op);
    op.kc = make_kc(params->kernel, params->wavenumber, params->near_ratio,
                    params->far_ratio);
    op.panels = panels;
    memcpy(op.alpha, params->alpha, sizeof op.alpha);
    memcpy(op.beta, params->beta, sizeof op.beta);
    memcpy(op.gamma, params->gamma, sizeof op.gamma);
    op.threads = params->threads;
    st = ws_open(&op.ws, panels, params->n_panels, &op.kc, params->threads, 0u);
    if (st != BM_OK) {
        ws_close(&op.ws);
        return st;
    }
    const uint32_t m = params->restart == 0u ? BM_BEM_DEFAULT_RESTART : params->restart;
    const float rtol = params->rtol == 0.0f ? BM_BEM_DEFAULT_RTOL : params->rtol;
    gmres_out go;
    st = gmres_run(&op, b, x, m, params->max_iters, rtol, params->flags, &go);
    ws_close(&op.ws);
    if (info != NULL && (st == BM_OK || st == BM_ERR_RANGE)) {
        info->cpu_items = params->n_panels;
        info->iters_used = go.iters;
        info->restarts = go.restarts;
        info->converged = go.converged;
        info->final_rel_res = go.rel_res;
        info->mean_direct_pairs = (double)n;
        output_stats(x, n, e == 8u, &info->output_norm, &info->output_peak);
    }
    return st;
}

bm_status bm_cpu_bem_eval_field_f32(const float *panels, const float *sigma,
                                    const float *mu, const float *targets,
                                    float *value_out, float *field_out,
                                    const bm_bem_eval_params *params,
                                    bm_bem_info *info)
{
    info_reset(info);
    bm_status st = bm_bem_eval_params_check(params);
    if (st != BM_OK) return st;
    if (panels == NULL || targets == NULL || value_out == NULL) return BM_ERR_ARG;
    const int want_s = params->beta[0] != 0.0f || params->beta[1] != 0.0f;
    const int want_d = params->gamma[0] != 0.0f || params->gamma[1] != 0.0f;
    if ((want_s && sigma == NULL) || (want_d && mu == NULL)) return BM_ERR_ARG;
    const int field = (params->flags & BM_BEM_FLAG_FIELD) != 0u;
    if (field != (field_out != NULL)) return BM_ERR_ARG;
    const size_t n = params->n_panels, m = params->n_targets;
    const size_t e = elem_bytes(params->kernel);
    const size_t vb = m * e, fb = m * 12u, db = n * e;
    if (ptrs_overlap(value_out, vb, field_out, fb) ||
        ptrs_overlap(value_out, vb, panels, n * 36u) ||
        ptrs_overlap(value_out, vb, targets, m * 12u) ||
        ptrs_overlap(value_out, vb, want_s ? sigma : NULL, db) ||
        ptrs_overlap(value_out, vb, want_d ? mu : NULL, db) ||
        ptrs_overlap(field_out, fb, panels, n * 36u) ||
        ptrs_overlap(field_out, fb, targets, m * 12u) ||
        ptrs_overlap(field_out, fb, want_s ? sigma : NULL, db) ||
        ptrs_overlap(field_out, fb, want_d ? mu : NULL, db)) {
        return BM_ERR_ARG;
    }
    st = bm_bem_cpu_check_panels(panels, params->n_panels);
    if (want_s) st = merge_err(st, values_finite(sigma, n * (e / 4u)));
    if (want_d) st = merge_err(st, values_finite(mu, n * (e / 4u)));
    st = merge_err(st, bm_bem_cpu_check_targets(
                           targets, params->n_targets,
                           (params->flags & BM_BEM_FLAG_FAR_FIELD) != 0u));
    if (st != BM_OK) return st;
    st = bm_bem_cpu_eval_rows(panels, want_s ? sigma : NULL, want_d ? mu : NULL,
                              targets, value_out, field_out, params, 0u,
                              params->n_targets);
    if (info != NULL && (st == BM_OK || st == BM_ERR_RANGE)) {
        info->cpu_items = params->n_targets;
        info->mean_direct_pairs = (double)n;
        output_stats(value_out, m, e == 8u, &info->output_norm, &info->output_peak);
    }
    return st;
}
