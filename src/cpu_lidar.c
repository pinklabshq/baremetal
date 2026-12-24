// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/lidar.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON LiDAR perception engine. Emits zero SVE
// instructions outside streaming mode and makes zero Apple compute framework
// calls. Every floating-point expression that the Metal kernels in
// src/gpu_lidar.m mirror is written with explicit fmaf so both sides produce
// identical bits.

#define LIDAR_HIDDEN __attribute__((visibility("hidden")))
#define LIDAR_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define LIDAR_ST_NONFINITE 1u
#define LIDAR_ST_RANGE 2u
#define LIDAR_ST_MEMORY 4u
#define LIDAR_DROP 0xFFFFFFFFu
#define LIDAR_PI_F 3.14159265358979323846f
#define LIDAR_PI_2_F 1.57079632679489661923f
#define LIDAR_PI_4_F 0.78539816339744830962f
#define LIDAR_SQRT_2PI 2.50662827463100050242

typedef struct bm_lidar_met {
    double tot, aux, sc, ss, pk;
    uint32_t it, cnt;
} bm_lidar_met;

// ---------------------------------------------------------------------------
// Performance-Core Detection & Dynamic Work Distribution
// ---------------------------------------------------------------------------

static pthread_once_t g_lidar_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_lidar_pcores = 1u;

static void detect_lidar_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_LIDAR_MAX_THREADS) cores = BM_LIDAR_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_lidar_pcores = cores;
}

LIDAR_HIDDEN uint32_t bm_lidar_pcores(void)
{
    pthread_once(&g_lidar_pcores_once, detect_lidar_pcores);
    return g_lidar_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items)
{
    uint32_t n = requested == 0u ? bm_lidar_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (n > BM_LIDAR_MAX_THREADS) n = BM_LIDAR_MAX_THREADS;
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct lidar_acc {
    double tot, aux, sc, ss, pk;
    uint32_t it, cnt, flags, pad;
} lidar_acc;

typedef void (*lidar_item_fn)(void *ctx, uint32_t item, void *scratch,
                              lidar_acc *acc);

typedef struct lidar_run {
    lidar_item_fn fn;
    void *ctx;
    uint32_t i0, n, chunk;
    size_t scratch_bytes;
    _Atomic uint32_t next;
    _Atomic uint32_t flags;
    lidar_acc part[BM_LIDAR_MAX_THREADS];
} lidar_run;

static inline void ssq_add(double *sc, double *ss, double v)
{
    double av = fabs(v);
    if (av == 0.0) return;
    if (*sc == 0.0) {
        *sc = av;
        *ss = 1.0;
    } else if (av <= *sc) {
        double r = av / *sc;
        *ss += r * r;
    } else {
        double r = *sc / av;
        *ss = 1.0 + (*ss) * (r * r);
        *sc = av;
    }
}

static inline void ssq_merge(double *sc, double *ss, double b_sc, double b_ss)
{
    if (b_sc == 0.0) return;
    if (*sc == 0.0) {
        *sc = b_sc;
        *ss = b_ss;
    } else if (b_sc <= *sc) {
        double r = b_sc / *sc;
        *ss += b_ss * (r * r);
    } else {
        double r = *sc / b_sc;
        *ss = b_ss + (*ss) * (r * r);
        *sc = b_sc;
    }
}

static inline double ssq_rms(double sc, double ss, size_t n)
{
    if (n == 0u || sc == 0.0 || !isfinite(sc) || !isfinite(ss)) return 0.0;
    return sc * sqrt(ss / (double)n);
}

static inline void acc_value(lidar_acc *a, float v)
{
    ssq_add(&a->sc, &a->ss, (double)v);
    double av = fabs((double)v);
    if (av > a->pk) a->pk = av;
}

static void lidar_run_part(void *arg, uint32_t tid)
{
    lidar_run *r = (lidar_run *)arg;
    lidar_acc acc;
    memset(&acc, 0, sizeof acc);
    void *scr = NULL;
    if (r->scratch_bytes > 0u) {
        scr = malloc(r->scratch_bytes);
        if (scr == NULL) {
            atomic_fetch_or_explicit(&r->flags, LIDAR_ST_MEMORY,
                                     memory_order_relaxed);
            r->part[tid] = acc;
            return;
        }
        memset(scr, 0, r->scratch_bytes);
    }
    for (;;) {
        uint32_t i = atomic_fetch_add_explicit(&r->next, r->chunk,
                                               memory_order_relaxed);
        if (i >= r->n) break;
        uint32_t e = r->n - i < r->chunk ? r->n : i + r->chunk;
        for (uint32_t k = i; k < e; k++) r->fn(r->ctx, r->i0 + k, scr, &acc);
    }
    free(scr);
    if (acc.flags != 0u) {
        atomic_fetch_or_explicit(&r->flags, acc.flags, memory_order_relaxed);
    }
    r->part[tid] = acc;
}

// Runs fn over items [i0, i1) on up to `threads` pool workers, each with its
// own zeroed scratch, and merges the partial metrics. Returns status flags.
static uint32_t lidar_run_items(lidar_item_fn fn, void *ctx, uint32_t i0,
                                uint32_t i1, uint32_t threads,
                                size_t scratch_bytes, lidar_acc *out)
{
    lidar_run r;
    memset(&r, 0, sizeof r);
    r.fn = fn;
    r.ctx = ctx;
    r.i0 = i0;
    r.n = i1 > i0 ? i1 - i0 : 0u;
    r.scratch_bytes = scratch_bytes;
    atomic_init(&r.next, 0u);
    atomic_init(&r.flags, 0u);
    memset(out, 0, sizeof *out);
    if (r.n == 0u) return 0u;
    uint32_t nt = resolve_threads(threads, r.n);
    uint32_t chunk = r.n / (nt * 8u);
    r.chunk = chunk < 1u ? 1u : chunk;
    if (nt <= 1u) {
        lidar_run_part(&r, 0u);
    } else {
        bm_sme_pool_run(lidar_run_part, &r, nt);
    }
    for (uint32_t t = 0u; t < nt; t++) {
        const lidar_acc *p = &r.part[t];
        out->tot += p->tot;
        if (p->aux > out->aux) out->aux = p->aux;
        ssq_merge(&out->sc, &out->ss, p->sc, p->ss);
        if (p->pk > out->pk) out->pk = p->pk;
        if (p->it > out->it) out->it = p->it;
        out->cnt += p->cnt;
    }
    return atomic_load_explicit(&r.flags, memory_order_relaxed);
}

static inline void acc_to_met(const lidar_acc *a, bm_lidar_met *m)
{
    if (m == NULL) return;
    m->tot = a->tot;
    m->aux = a->aux;
    m->sc = a->sc;
    m->ss = a->ss;
    m->pk = a->pk;
    m->it = a->it;
    m->cnt = a->cnt;
}

static inline void acc_to_info(const lidar_acc *a, size_t rms_n,
                               uint32_t items, bm_lidar_info *info)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->cpu_items = items;
    info->iters_used = a->it;
    info->aux_count = a->cnt;
    info->total_value = a->tot;
    info->aux_value = a->aux;
    info->output_rms = ssq_rms(a->sc, a->ss, rms_n);
    info->output_peak = a->pk;
}

// ---------------------------------------------------------------------------
// Pointer Overlap, Finite-Range, Hash & Shared Float Math Helpers
// ---------------------------------------------------------------------------

typedef struct lidar_ptr_range {
    const void *ptr;
    size_t len;
} lidar_ptr_range;

static inline int ptr_ranges_overlap(lidar_ptr_range a, lidar_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t pa = (uintptr_t)a.ptr, pb = (uintptr_t)b.ptr;
    if (pa < pb) return (pb - pa) < a.len;
    return (pa - pb) < b.len;
}

static int check_ptr_overlaps(const lidar_ptr_range *outs, size_t n_outs,
                              const lidar_ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline int f32_pos_ok(float x)
{
    return isfinite(x) && (x >= FLT_MIN) && isfinite(1.0f / x);
}

static inline int f32_nonneg_opt_ok(float x)
{
    if (!isfinite(x)) return 0;
    if (x == 0.0f) return 1;
    return (x >= FLT_MIN) && isfinite(1.0f / x);
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & LIDAR_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & LIDAR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & LIDAR_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static int all_finite_f32(const float *v, size_t n)
{
    size_t i = 0u;
    uint32x4_t okv = vdupq_n_u32(0xFFFFFFFFu);
    const uint32x4_t lim = vdupq_n_u32(0x7F800000u);
    const uint32x4_t msk = vdupq_n_u32(0x7FFFFFFFu);
    for (; i + 16u <= n; i += 16u) {
        uint32x4_t a = vandq_u32(vld1q_u32((const uint32_t *)(v + i)), msk);
        uint32x4_t b = vandq_u32(vld1q_u32((const uint32_t *)(v + i + 4u)), msk);
        uint32x4_t c = vandq_u32(vld1q_u32((const uint32_t *)(v + i + 8u)), msk);
        uint32x4_t d = vandq_u32(vld1q_u32((const uint32_t *)(v + i + 12u)), msk);
        okv = vandq_u32(okv, vcltq_u32(a, lim));
        okv = vandq_u32(okv, vcltq_u32(b, lim));
        okv = vandq_u32(okv, vcltq_u32(c, lim));
        okv = vandq_u32(okv, vcltq_u32(d, lim));
    }
    if (vminvq_u32(okv) == 0u) return 0;
    for (; i < n; i++) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

// Pure normal-mode ARM64 NEON expf preserving IEEE NaN and +/-Inf. Inputs
// beyond the representable range are clamped before range reduction so the
// integer exponent never overflows.
static inline float32x4_t neon_exp_f32(float32x4_t x)
{
    const float32x4_t hi = vdupq_n_f32(88.722839f);
    const float32x4_t lo = vdupq_n_f32(-87.336544f);
    uint32x4_t is_nan = vmvnq_u32(vceqq_f32(x, x));
    uint32x4_t under = vcltq_f32(x, lo);
    uint32x4_t over = vcgtq_f32(x, hi);
    float32x4_t xc = vminq_f32(vmaxq_f32(x, lo), hi);
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);

    float32x4_t fn = vrndnq_f32(vmulq_f32(xc, log2e));
    float32x4_t r = vmlsq_f32(xc, fn, ln2_hi);
    r = vmlsq_f32(r, fn, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vmlaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vmlaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vmlaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);

    int32x4_t ni = vcvtq_s32_f32(fn);
    int32x4_t n1 = vshrq_n_s32(ni, 1);
    int32x4_t n2 = vsubq_s32(ni, n1);
    float32x4_t s1 =
        vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
    float32x4_t s2 =
        vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
    float32x4_t res = vmulq_f32(vmulq_f32(p, s1), s2);
    res = vbslq_f32(under, vdupq_n_f32(0.0f), res);
    res = vbslq_f32(over, vdupq_n_f32(INFINITY), res);
    return vbslq_f32(is_nan, x, res);
}

static inline uint32_t lidar_hash32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

static inline float dot3f(float ax, float ay, float az, float bx, float by,
                          float bz)
{
    return fmaf(ax, bx, fmaf(ay, by, az * bz));
}

// One cyclic Jacobi rotation zeroing a_pq of a symmetric 3x3 matrix (r is the
// remaining index); vp/vq are the eigenvector columns p and q.
static inline void jac_rot(float *app, float *aqq, float *apq, float *apr,
                           float *aqr, float *vp0, float *vp1, float *vp2,
                           float *vq0, float *vq1, float *vq2)
{
    float a = *apq;
    if (a == 0.0f) return;
    float theta = (*aqq - *app) / (2.0f * a);
    float t;
    if (fabsf(theta) > 1.0e18f) {
        t = 0.5f / theta;
    } else {
        t = 1.0f / (fabsf(theta) + sqrtf(fmaf(theta, theta, 1.0f)));
        if (theta < 0.0f) t = -t;
    }
    float c = 1.0f / sqrtf(fmaf(t, t, 1.0f));
    float s = t * c;
    *app = fmaf(-t, a, *app);
    *aqq = fmaf(t, a, *aqq);
    *apq = 0.0f;
    float pr = *apr, qr = *aqr;
    *apr = fmaf(c, pr, -(s * qr));
    *aqr = fmaf(s, pr, c * qr);
    float p0 = *vp0, p1 = *vp1, p2 = *vp2, q0 = *vq0, q1 = *vq1, q2 = *vq2;
    *vp0 = fmaf(c, p0, -(s * q0));
    *vp1 = fmaf(c, p1, -(s * q1));
    *vp2 = fmaf(c, p2, -(s * q2));
    *vq0 = fmaf(s, p0, c * q0);
    *vq1 = fmaf(s, p1, c * q1);
    *vq2 = fmaf(s, p2, c * q2);
}

// Eigen-decomposition of a symmetric 3x3 matrix by six cyclic Jacobi sweeps.
// Returns ascending eigenvalues w[0..2] and the normalized eigenvector of w[0].
static void sym3_eig_min(float a00, float a01, float a02, float a11, float a12,
                         float a22, float *w, float *nv)
{
    float v00 = 1.0f, v01 = 0.0f, v02 = 0.0f;
    float v10 = 0.0f, v11 = 1.0f, v12 = 0.0f;
    float v20 = 0.0f, v21 = 0.0f, v22 = 1.0f;
    for (int sweep = 0; sweep < 6; sweep++) {
        jac_rot(&a00, &a11, &a01, &a02, &a12, &v00, &v10, &v20, &v01, &v11,
                &v21);
        jac_rot(&a00, &a22, &a02, &a01, &a12, &v00, &v10, &v20, &v02, &v12,
                &v22);
        jac_rot(&a11, &a22, &a12, &a01, &a02, &v01, &v11, &v21, &v02, &v12,
                &v22);
    }
    float l0 = a00, l1 = a11, l2 = a22;
    float x = v00, y = v10, z = v20;
    if (l1 < l0) {
        l0 = a11;
        l1 = a00;
        x = v01;
        y = v11;
        z = v21;
    }
    if (l2 < l0) {
        float tmp = l0;
        l0 = l2;
        l2 = tmp;
        x = v02;
        y = v12;
        z = v22;
    }
    if (l2 < l1) {
        float tmp = l1;
        l1 = l2;
        l2 = tmp;
    }
    float len = sqrtf(dot3f(x, y, z, x, y, z));
    if (len > 0.0f) {
        x = x / len;
        y = y / len;
        z = z / len;
    }
    w[0] = l0;
    w[1] = l1;
    w[2] = l2;
    nv[0] = x;
    nv[1] = y;
    nv[2] = z;
}

// atan on [0, inf) with Cephes range reduction; every step is rounded the
// same way as the Metal mirror.
static inline float atan_pos_f(float x)
{
    float y0 = 0.0f, xr = x;
    if (x > 2.414213562373095f) {
        y0 = LIDAR_PI_2_F;
        xr = -1.0f / x;
    } else if (x > 0.4142135623730950f) {
        y0 = LIDAR_PI_4_F;
        xr = (x - 1.0f) / (x + 1.0f);
    }
    float z = xr * xr;
    float p = fmaf(fmaf(fmaf(8.05374449538e-2f, z, -1.38776856032e-1f), z,
                        1.99777106478e-1f),
                   z, -3.33329491539e-1f);
    return y0 + fmaf(p * z, xr, xr);
}

static inline float atan2_det_f(float y, float x)
{
    float ax = fabsf(x), ay = fabsf(y);
    if (ax == 0.0f && ay == 0.0f) return 0.0f;
    float r;
    if (ax >= ay) {
        r = atan_pos_f(ay / ax);
    } else {
        r = LIDAR_PI_2_F - atan_pos_f(ax / ay);
    }
    if (x < 0.0f) r = LIDAR_PI_F - r;
    if (y < 0.0f) r = -r;
    return r;
}

// ---------------------------------------------------------------------------
// SE(3) Exponential, Orthonormalization & Small Dense Solvers (double)
// ---------------------------------------------------------------------------

// Rodrigues / SE(3) left-Jacobian coefficients A = sin t / t,
// B = (1 - cos t) / t^2, C = (t - sin t) / t^3 without cancellation.
static void so3_coeffs(double th2, double *A, double *B, double *C)
{
    if (th2 < 1.0e-2) {
        *A = 1.0 - th2 / 6.0 + th2 * th2 / 120.0;
        *B = 0.5 - th2 / 24.0 + th2 * th2 / 720.0;
        *C = 1.0 / 6.0 - th2 / 120.0 + th2 * th2 / 5040.0;
    } else {
        double th = sqrt(th2);
        double s = sin(th), hs = sin(0.5 * th);
        *A = s / th;
        *B = 2.0 * (hs * hs) / th2;
        *C = (th - s) / (th2 * th);
    }
}

// M = I + a [w]x + b [w]x^2.
static void so3_mat(const double *w, double a, double b, double *M)
{
    double wx = w[0], wy = w[1], wz = w[2];
    double th2 = wx * wx + wy * wy + wz * wz;
    double K[9] = {0.0, -wz, wy, wz, 0.0, -wx, -wy, wx, 0.0};
    double K2[9] = {wx * wx - th2, wx * wy,       wx * wz,
                    wx * wy,       wy * wy - th2, wy * wz,
                    wx * wz,       wy * wz,       wz * wz - th2};
    for (int i = 0; i < 9; i++) {
        M[i] = a * K[i] + b * K2[i] + ((i % 4) == 0 ? 1.0 : 0.0);
    }
}

static void orthonormalize_rows(double *R)
{
    double n0 = sqrt(R[0] * R[0] + R[1] * R[1] + R[2] * R[2]);
    if (n0 > 0.0) {
        R[0] /= n0;
        R[1] /= n0;
        R[2] /= n0;
    }
    double d = R[0] * R[3] + R[1] * R[4] + R[2] * R[5];
    R[3] -= d * R[0];
    R[4] -= d * R[1];
    R[5] -= d * R[2];
    double n1 = sqrt(R[3] * R[3] + R[4] * R[4] + R[5] * R[5]);
    if (n1 > 0.0) {
        R[3] /= n1;
        R[4] /= n1;
        R[5] /= n1;
    }
    R[6] = R[1] * R[5] - R[2] * R[4];
    R[7] = R[2] * R[3] - R[0] * R[5];
    R[8] = R[0] * R[4] - R[1] * R[3];
}

// Pose as R (row-major 3x3) and t; T <- exp(xi) T with xi = (omega, nu).
static void se3_left_update(double *R, double *t, const double *xi)
{
    double th2 = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
    double A, B, C;
    so3_coeffs(th2, &A, &B, &C);
    double E[9], V[9];
    so3_mat(xi, A, B, E);
    so3_mat(xi, B, C, V);
    double Rn[9], tn[3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            Rn[i * 3 + j] = E[i * 3 + 0] * R[0 * 3 + j] +
                            E[i * 3 + 1] * R[1 * 3 + j] +
                            E[i * 3 + 2] * R[2 * 3 + j];
        }
        tn[i] = E[i * 3 + 0] * t[0] + E[i * 3 + 1] * t[1] +
                E[i * 3 + 2] * t[2] + V[i * 3 + 0] * xi[3] +
                V[i * 3 + 1] * xi[4] + V[i * 3 + 2] * xi[5];
    }
    memcpy(R, Rn, sizeof Rn);
    memcpy(t, tn, sizeof tn);
    orthonormalize_rows(R);
}

static void twist_to_pose(const float *tw, double *R, double *t)
{
    double w[3] = {(double)tw[0], (double)tw[1], (double)tw[2]};
    double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double A, B, C;
    so3_coeffs(th2, &A, &B, &C);
    so3_mat(w, A, B, R);
    orthonormalize_rows(R);
    t[0] = (double)tw[3];
    t[1] = (double)tw[4];
    t[2] = (double)tw[5];
}

// Solves (H + lambda * diag(H)) x = -g for symmetric positive definite n x n
// H (row-major) by Cholesky. Returns 0 when a pivot is not positive.
static int chol_solve_damped(const double *H, const double *g, double lambda,
                             uint32_t n, double *x, double *work)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) work[i * n + j] = H[i * n + j];
        work[i * n + i] = H[i * n + i] * (1.0 + lambda);
    }
    for (uint32_t j = 0u; j < n; j++) {
        double d = work[j * n + j];
        for (uint32_t k = 0u; k < j; k++) d -= work[j * n + k] * work[j * n + k];
        if (!(d > 0.0) || !isfinite(d)) return 0;
        double ljj = sqrt(d);
        work[j * n + j] = ljj;
        for (uint32_t i = j + 1u; i < n; i++) {
            double s = work[i * n + j];
            for (uint32_t k = 0u; k < j; k++) s -= work[i * n + k] * work[j * n + k];
            work[i * n + j] = s / ljj;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        double s = -g[i];
        for (uint32_t k = 0u; k < i; k++) s -= work[i * n + k] * x[k];
        x[i] = s / work[i * n + i];
    }
    for (uint32_t ii = n; ii-- > 0u;) {
        double s = x[ii];
        for (uint32_t k = ii + 1u; k < n; k++) s -= work[k * n + ii] * x[k];
        x[ii] = s / work[ii * n + ii];
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static inline int f64_fits_f32(double v)
{
    return isfinite(v) && fabs(v) <= (double)FLT_MAX;
}

static int write_pose_f32(const double *R, const double *t, float *out)
{
    int ok = 1;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double v = R[i * 3 + j];
            ok &= f64_fits_f32(v);
            out[i * 4 + j] = (float)v;
        }
        ok &= f64_fits_f32(t[i]);
        out[i * 4 + 3] = (float)t[i];
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Default Constructors & Two-Stage Validators (ARG, then NONFINITE / RANGE)
// ---------------------------------------------------------------------------

bm_lidar_ground_params bm_lidar_ground_params_default(uint32_t n_scans,
                                                      uint32_t n_points,
                                                      uint32_t n_hyps)
{
    bm_lidar_ground_params p;
    memset(&p, 0, sizeof p);
    p.n_scans = n_scans;
    p.n_points = n_points;
    p.n_hyps = n_hyps;
    p.n_refine = 2u;
    p.dist_thresh = 0.15f;
    p.min_nz = 0.8f;
    p.seed = 0x5EED2040u;
    return p;
}

bm_lidar_fpfh_params bm_lidar_fpfh_params_default(uint32_t n_points,
                                                  uint32_t k)
{
    bm_lidar_fpfh_params p;
    memset(&p, 0, sizeof p);
    p.n_points = n_points;
    p.k = k;
    return p;
}

bm_lidar_ndt_params bm_lidar_ndt_params_default(uint32_t n_scans,
                                                uint32_t n_points,
                                                uint32_t n_iters)
{
    bm_lidar_ndt_params p;
    memset(&p, 0, sizeof p);
    p.n_scans = n_scans;
    p.n_points = n_points;
    p.n_iters = n_iters;
    p.grid_x = 64u;
    p.grid_y = 64u;
    p.grid_z = 16u;
    p.voxel_size = 1.0f;
    p.origin_x = -32.0f;
    p.origin_y = -32.0f;
    p.origin_z = -8.0f;
    p.d1 = 1.0f;
    p.d2 = 1.0f;
    return p;
}

bm_lidar_gicp_params bm_lidar_gicp_params_default(uint32_t n_scans,
                                                  uint32_t n_pairs,
                                                  uint32_t n_iters)
{
    bm_lidar_gicp_params p;
    memset(&p, 0, sizeof p);
    p.n_scans = n_scans;
    p.n_pairs = n_pairs;
    p.n_iters = n_iters;
    p.robust = BM_LIDAR_ROBUST_NONE;
    p.cov_eps = 1.0e-6f;
    return p;
}

bm_lidar_pillar_params bm_lidar_pillar_params_default(uint32_t n_scans,
                                                      uint32_t n_points,
                                                      uint32_t n_channels)
{
    bm_lidar_pillar_params p;
    memset(&p, 0, sizeof p);
    p.n_scans = n_scans;
    p.n_points = n_points;
    p.n_channels = n_channels;
    p.grid_w = 128u;
    p.grid_h = 128u;
    p.max_per_pillar = 32u;
    p.x_min = -40.0f;
    p.y_min = -40.0f;
    p.pillar_size = 0.625f;
    p.z_min = -3.0f;
    p.z_max = 3.0f;
    p.bn_eps = 1.0e-3f;
    return p;
}

bm_lidar_waveform_params bm_lidar_waveform_params_default(uint32_t n_pulses,
                                                          uint32_t n_samples,
                                                          uint32_t n_echoes)
{
    bm_lidar_waveform_params p;
    memset(&p, 0, sizeof p);
    p.n_pulses = n_pulses;
    p.n_samples = n_samples;
    p.n_echoes = n_echoes;
    p.n_iters = 30u;
    p.sigma_init = 2.0f;
    p.sigma_min = 0.25f;
    p.lambda0 = 1.0e-3f;
    return p;
}

LIDAR_HIDDEN bm_status bm_lidar_ground_check_struct(const bm_lidar_ground_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_scans == 0u || p->n_scans > BM_LIDAR_GROUND_MAX_SCANS ||
        p->n_points < BM_LIDAR_GROUND_MIN_POINTS ||
        p->n_points > BM_LIDAR_GROUND_MAX_POINTS || p->n_hyps == 0u ||
        p->n_hyps > BM_LIDAR_GROUND_MAX_HYPS ||
        p->n_refine > BM_LIDAR_GROUND_MAX_REFINE ||
        p->threads > BM_LIDAR_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

LIDAR_HIDDEN bm_status bm_lidar_ground_check_vals(const bm_lidar_ground_params *p)
{
    if (!isfinite(p->dist_thresh) || !isfinite(p->min_nz)) {
        return BM_ERR_NONFINITE;
    }
    if (!f32_pos_ok(p->dist_thresh) || p->min_nz < 0.0f || p->min_nz > 1.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_lidar_ground_params_check(const bm_lidar_ground_params *p)
{
    bm_status st = bm_lidar_ground_check_struct(p);
    return st != BM_OK ? st : bm_lidar_ground_check_vals(p);
}

LIDAR_HIDDEN bm_status bm_lidar_fpfh_check_struct(const bm_lidar_fpfh_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_points < BM_LIDAR_FPFH_MIN_POINTS ||
        p->n_points > BM_LIDAR_FPFH_MAX_POINTS || p->k < BM_LIDAR_FPFH_MIN_K ||
        p->k > BM_LIDAR_FPFH_MAX_K || p->threads > BM_LIDAR_MAX_THREADS ||
        p->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

LIDAR_HIDDEN bm_status bm_lidar_fpfh_check_vals(const bm_lidar_fpfh_params *p)
{
    if (!isfinite(p->view_x) || !isfinite(p->view_y) || !isfinite(p->view_z)) {
        return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

bm_status bm_lidar_fpfh_params_check(const bm_lidar_fpfh_params *p)
{
    bm_status st = bm_lidar_fpfh_check_struct(p);
    return st != BM_OK ? st : bm_lidar_fpfh_check_vals(p);
}

LIDAR_HIDDEN bm_status bm_lidar_ndt_check_struct(const bm_lidar_ndt_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_scans == 0u || p->n_scans > BM_LIDAR_NDT_MAX_SCANS ||
        p->n_points < BM_LIDAR_NDT_MIN_POINTS ||
        p->n_points > BM_LIDAR_NDT_MAX_POINTS || p->n_iters == 0u ||
        p->n_iters > BM_LIDAR_NDT_MAX_ITERS || p->grid_x == 0u ||
        p->grid_y == 0u || p->grid_z == 0u ||
        p->grid_x > BM_LIDAR_NDT_MAX_GRID || p->grid_y > BM_LIDAR_NDT_MAX_GRID ||
        p->grid_z > BM_LIDAR_NDT_MAX_GRID ||
        (uint64_t)p->grid_x * p->grid_y * p->grid_z >
            (uint64_t)BM_LIDAR_NDT_MAX_VOXELS ||
        p->threads > BM_LIDAR_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

LIDAR_HIDDEN bm_status bm_lidar_ndt_check_vals(const bm_lidar_ndt_params *p)
{
    if (!isfinite(p->voxel_size) || !isfinite(p->origin_x) ||
        !isfinite(p->origin_y) || !isfinite(p->origin_z) ||
        !isfinite(p->d1) || !isfinite(p->d2) || !isfinite(p->damping) ||
        !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (!f32_pos_ok(p->voxel_size) || !f32_nonneg_opt_ok(p->d1) ||
        !f32_nonneg_opt_ok(p->d2) || !f32_nonneg_opt_ok(p->damping) ||
        !f32_nonneg_opt_ok(p->tol) || p->d1 > 1.0e6f || p->d2 > 1.0e6f ||
        p->damping > 1.0e6f) {
        return BM_ERR_RANGE;
    }
    float ex = p->origin_x + p->voxel_size * (float)p->grid_x;
    float ey = p->origin_y + p->voxel_size * (float)p->grid_y;
    float ez = p->origin_z + p->voxel_size * (float)p->grid_z;
    if (!isfinite(ex) || !isfinite(ey) || !isfinite(ez)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_lidar_ndt_params_check(const bm_lidar_ndt_params *p)
{
    bm_status st = bm_lidar_ndt_check_struct(p);
    return st != BM_OK ? st : bm_lidar_ndt_check_vals(p);
}

LIDAR_HIDDEN bm_status bm_lidar_gicp_check_struct(const bm_lidar_gicp_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_scans == 0u || p->n_scans > BM_LIDAR_GICP_MAX_SCANS ||
        p->n_pairs < BM_LIDAR_GICP_MIN_PAIRS ||
        p->n_pairs > BM_LIDAR_GICP_MAX_PAIRS || p->n_iters == 0u ||
        p->n_iters > BM_LIDAR_GICP_MAX_ITERS ||
        p->robust > BM_LIDAR_ROBUST_TUKEY ||
        p->threads > BM_LIDAR_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

LIDAR_HIDDEN bm_status bm_lidar_gicp_check_vals(const bm_lidar_gicp_params *p)
{
    if (!isfinite(p->robust_k) || !isfinite(p->cov_eps) ||
        !isfinite(p->lambda0) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (!f32_nonneg_opt_ok(p->robust_k) || !f32_nonneg_opt_ok(p->cov_eps) ||
        !f32_nonneg_opt_ok(p->lambda0) || !f32_nonneg_opt_ok(p->tol) ||
        p->lambda0 > 1.0e6f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_lidar_gicp_params_check(const bm_lidar_gicp_params *p)
{
    bm_status st = bm_lidar_gicp_check_struct(p);
    return st != BM_OK ? st : bm_lidar_gicp_check_vals(p);
}

LIDAR_HIDDEN bm_status bm_lidar_pillar_check_struct(const bm_lidar_pillar_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_scans == 0u || p->n_scans > BM_LIDAR_PILLAR_MAX_SCANS ||
        p->n_points == 0u || p->n_points > BM_LIDAR_PILLAR_MAX_POINTS ||
        (uint64_t)p->n_scans * p->n_points >
            (uint64_t)BM_LIDAR_PILLAR_MAX_TOTAL_POINTS ||
        p->n_channels == 0u || p->n_channels > BM_LIDAR_PILLAR_MAX_CHANNELS ||
        p->grid_w == 0u || p->grid_h == 0u ||
        p->grid_w > BM_LIDAR_PILLAR_MAX_GRID ||
        p->grid_h > BM_LIDAR_PILLAR_MAX_GRID ||
        (uint64_t)p->grid_w * p->grid_h > (uint64_t)BM_LIDAR_PILLAR_MAX_CELLS ||
        p->max_per_pillar == 0u ||
        p->max_per_pillar > BM_LIDAR_PILLAR_MAX_PER_PILLAR ||
        p->threads > BM_LIDAR_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

LIDAR_HIDDEN bm_status bm_lidar_pillar_check_vals(const bm_lidar_pillar_params *p)
{
    if (!isfinite(p->x_min) || !isfinite(p->y_min) ||
        !isfinite(p->pillar_size) || !isfinite(p->z_min) ||
        !isfinite(p->z_max) || !isfinite(p->bn_eps)) {
        return BM_ERR_NONFINITE;
    }
    if (!f32_pos_ok(p->pillar_size) || p->z_max < p->z_min ||
        !f32_nonneg_opt_ok(p->bn_eps)) {
        return BM_ERR_RANGE;
    }
    float ex = p->x_min + p->pillar_size * (float)p->grid_w;
    float ey = p->y_min + p->pillar_size * (float)p->grid_h;
    if (!isfinite(ex) || !isfinite(ey)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_lidar_pillar_params_check(const bm_lidar_pillar_params *p)
{
    bm_status st = bm_lidar_pillar_check_struct(p);
    return st != BM_OK ? st : bm_lidar_pillar_check_vals(p);
}

LIDAR_HIDDEN bm_status bm_lidar_waveform_check_struct(const bm_lidar_waveform_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_pulses == 0u || p->n_pulses > BM_LIDAR_WAVE_MAX_PULSES ||
        p->n_samples < BM_LIDAR_WAVE_MIN_SAMPLES ||
        p->n_samples > BM_LIDAR_WAVE_MAX_SAMPLES || p->n_echoes == 0u ||
        p->n_echoes > BM_LIDAR_WAVE_MAX_ECHOES || p->n_iters == 0u ||
        p->n_iters > BM_LIDAR_WAVE_MAX_ITERS ||
        p->threads > BM_LIDAR_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

LIDAR_HIDDEN bm_status bm_lidar_waveform_check_vals(const bm_lidar_waveform_params *p)
{
    if (!isfinite(p->sigma_init) || !isfinite(p->sigma_min) ||
        !isfinite(p->lambda0) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (!f32_nonneg_opt_ok(p->sigma_init) || !f32_nonneg_opt_ok(p->sigma_min) ||
        !f32_nonneg_opt_ok(p->lambda0) || !f32_nonneg_opt_ok(p->tol) ||
        p->lambda0 > 1.0e6f) {
        return BM_ERR_RANGE;
    }
    float si = p->sigma_init == 0.0f ? 2.0f : p->sigma_init;
    float sm = p->sigma_min == 0.0f ? 0.25f : p->sigma_min;
    if (si < sm || si > (float)p->n_samples || sm > (float)p->n_samples) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_lidar_waveform_params_check(const bm_lidar_waveform_params *p)
{
    bm_status st = bm_lidar_waveform_check_struct(p);
    return st != BM_OK ? st : bm_lidar_waveform_check_vals(p);
}

// ===========================================================================
// PILLAR 1: Ground-Plane RANSAC + PCA Refinement (NEON 4-point tiles)
// ===========================================================================

#define GROUND_HYP_CHUNK 64u
#define GROUND_TILE 1024u

// Hypothesis h of scan s: plane through three hashed, distinct points.
// Returns 0 for degenerate triples or normals failing |n_z| >= min_nz.
static int ground_hyp(const float *P, uint32_t n, uint32_t seed, uint32_t s,
                      uint32_t h, float min_nz, float *pl)
{
    uint32_t base = seed ^ (s * 0x9E3779B1u) ^ (h * 0x85EBCA77u);
    uint32_t i0 = lidar_hash32(base ^ 0x27D4EB2Fu) % n;
    uint32_t i1 = lidar_hash32(base ^ 0x165667B1u) % n;
    uint32_t i2 = lidar_hash32(base ^ 0xD3A2646Cu) % n;
    if (i1 == i0) i1 = (i1 + 1u) % n;
    while (i2 == i0 || i2 == i1) i2 = (i2 + 1u) % n;
    const float *a = P + (size_t)i0 * 4u, *b = P + (size_t)i1 * 4u,
                *c = P + (size_t)i2 * 4u;
    float ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    float vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    float nx = fmaf(uy, vz, -(uz * vy));
    float ny = fmaf(uz, vx, -(ux * vz));
    float nz = fmaf(ux, vy, -(uy * vx));
    float len = sqrtf(dot3f(nx, ny, nz, nx, ny, nz));
    if (!isfinite(len) || !(len >= FLT_MIN)) return 0;
    nx = nx / len;
    ny = ny / len;
    nz = nz / len;
    if (!(fabsf(nz) >= min_nz)) return 0;
    if (nz < 0.0f || (nz == 0.0f && (ny < 0.0f || (ny == 0.0f && nx < 0.0f)))) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }
    float d = -dot3f(nx, ny, nz, a[0], a[1], a[2]);
    if (!isfinite(d)) return 0;
    pl[0] = nx;
    pl[1] = ny;
    pl[2] = nz;
    pl[3] = d;
    return 1;
}

static inline float ground_res(const float *pl, const float *q)
{
    return fmaf(pl[0], q[0], fmaf(pl[1], q[1], fmaf(pl[2], q[2], pl[3])));
}

typedef struct ground_ctx {
    const float *pts;
    float *plane, *height, *diag;
    uint32_t *label;
    const bm_lidar_ground_params *p;
    uint32_t s0;
    uint32_t n_chunks;
    uint32_t *counts;
    int want_met;
} ground_ctx;

static void ground_validate_item(void *vctx, uint32_t s, void *scr,
                                 lidar_acc *acc)
{
    (void)scr;
    ground_ctx *c = (ground_ctx *)vctx;
    const size_t n4 = (size_t)c->p->n_points * 4u;
    if (!all_finite_f32(c->pts + (size_t)s * n4, n4)) {
        acc->flags |= LIDAR_ST_NONFINITE;
    }
}

static void ground_score_item(void *vctx, uint32_t item, void *scr,
                              lidar_acc *acc)
{
    (void)scr;
    ground_ctx *c = (ground_ctx *)vctx;
    const bm_lidar_ground_params *p = c->p;
    const uint32_t s = c->s0 + item / c->n_chunks;
    const uint32_t h0 = (item % c->n_chunks) * GROUND_HYP_CHUNK;
    const uint32_t h1 = h0 + GROUND_HYP_CHUNK < p->n_hyps
                            ? h0 + GROUND_HYP_CHUNK
                            : p->n_hyps;
    const uint32_t n = p->n_points;
    const float *P = c->pts + (size_t)s * n * 4u;
    float pl[GROUND_HYP_CHUNK * 4u];
    uint32_t ok[GROUND_HYP_CHUNK];
    uint32_t cnt[GROUND_HYP_CHUNK];
    memset(pl, 0, sizeof pl);
    memset(ok, 0, sizeof ok);
    memset(cnt, 0, sizeof cnt);
    const uint32_t nh = h1 - h0;
    for (uint32_t h = 0u; h < nh; h++) {
        ok[h] = (uint32_t)ground_hyp(P, n, p->seed, s, h0 + h, p->min_nz,
                                     pl + h * 4u);
        if (!ok[h]) acc->cnt++;
    }
    const float32x4_t tau = vdupq_n_f32(p->dist_thresh);
    for (uint32_t t0 = 0u; t0 < n; t0 += GROUND_TILE) {
        uint32_t t1 = t0 + GROUND_TILE < n ? t0 + GROUND_TILE : n;
        uint32_t tv = t0 + ((t1 - t0) & ~3u);
        for (uint32_t h = 0u; h < nh; h++) {
            if (!ok[h]) continue;
            const float32x4_t vnx = vdupq_n_f32(pl[h * 4u + 0u]);
            const float32x4_t vny = vdupq_n_f32(pl[h * 4u + 1u]);
            const float32x4_t vnz = vdupq_n_f32(pl[h * 4u + 2u]);
            const float32x4_t vd = vdupq_n_f32(pl[h * 4u + 3u]);
            uint32x4_t cv = vdupq_n_u32(0u);
            for (uint32_t i = t0; i < tv; i += 4u) {
                float32x4x4_t q = vld4q_f32(P + (size_t)i * 4u);
                float32x4_t r = vfmaq_f32(vd, vnz, q.val[2]);
                r = vfmaq_f32(r, vny, q.val[1]);
                r = vfmaq_f32(r, vnx, q.val[0]);
                cv = vsubq_u32(cv, vcaleq_f32(r, tau));
            }
            uint32_t tc = vaddvq_u32(cv);
            for (uint32_t i = tv; i < t1; i++) {
                if (fabsf(ground_res(pl + h * 4u, P + (size_t)i * 4u)) <=
                    p->dist_thresh) {
                    tc++;
                }
            }
            cnt[h] += tc;
        }
    }
    uint32_t *dst = c->counts + (size_t)(s - c->s0) * p->n_hyps + h0;
    for (uint32_t h = 0u; h < nh; h++) dst[h] = ok[h] ? cnt[h] : 0u;
}

static void ground_refine_item(void *vctx, uint32_t s, void *scr,
                               lidar_acc *acc)
{
    (void)scr;
    ground_ctx *c = (ground_ctx *)vctx;
    const bm_lidar_ground_params *p = c->p;
    const uint32_t n = p->n_points;
    const float tau = p->dist_thresh;
    const float *P = c->pts + (size_t)s * n * 4u;
    const uint32_t *cn = c->counts + (size_t)(s - c->s0) * p->n_hyps;
    uint32_t best = 0u, best_cnt = 0u;
    for (uint32_t h = 0u; h < p->n_hyps; h++) {
        if (cn[h] > best_cnt) {
            best_cnt = cn[h];
            best = h;
        }
    }
    if (best_cnt == 0u) {
        acc->flags |= LIDAR_ST_RANGE;
        return;
    }
    float pl[4] = {0.0f, 0.0f, 1.0f, 0.0f};
    (void)ground_hyp(P, n, p->seed, s, best, p->min_nz, pl);
    float curv = 0.0f;
    for (uint32_t it = 0u; it < p->n_refine; it++) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        uint32_t m = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            const float *q = P + (size_t)i * 4u;
            if (fabsf(ground_res(pl, q)) <= tau) {
                sx += (double)q[0];
                sy += (double)q[1];
                sz += (double)q[2];
                m++;
            }
        }
        if (m < 3u) break;
        double mx = sx / (double)m, my = sy / (double)m, mz = sz / (double)m;
        double cxx = 0.0, cxy = 0.0, cxz = 0.0, cyy = 0.0, cyz = 0.0, czz = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            const float *q = P + (size_t)i * 4u;
            if (fabsf(ground_res(pl, q)) <= tau) {
                double dx = (double)q[0] - mx, dy = (double)q[1] - my,
                       dz = (double)q[2] - mz;
                cxx += dx * dx;
                cxy += dx * dy;
                cxz += dx * dz;
                cyy += dy * dy;
                cyz += dy * dz;
                czz += dz * dz;
            }
        }
        const double md = (double)m;
        float a00 = (float)(cxx / md), a01 = (float)(cxy / md),
              a02 = (float)(cxz / md), a11 = (float)(cyy / md),
              a12 = (float)(cyz / md), a22 = (float)(czz / md);
        if (!isfinite(a00) || !isfinite(a01) || !isfinite(a02) ||
            !isfinite(a11) || !isfinite(a12) || !isfinite(a22)) {
            acc->flags |= LIDAR_ST_RANGE;
            return;
        }
        float w[3], nv[3];
        sym3_eig_min(a00, a01, a02, a11, a12, a22, w, nv);
        float nx = nv[0], ny = nv[1], nz = nv[2];
        if (nz < 0.0f || (nz == 0.0f && (ny < 0.0f || (ny == 0.0f && nx < 0.0f)))) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }
        double d = -((double)nx * mx + (double)ny * my + (double)nz * mz);
        if (!f64_fits_f32(d)) {
            acc->flags |= LIDAR_ST_RANGE;
            return;
        }
        pl[0] = nx;
        pl[1] = ny;
        pl[2] = nz;
        pl[3] = (float)d;
        float l0 = w[0] > 0.0f ? w[0] : 0.0f;
        float l1 = w[1] > 0.0f ? w[1] : 0.0f;
        float l2 = w[2] > 0.0f ? w[2] : 0.0f;
        float lmax = fmaxf(l0, fmaxf(l1, l2));
        curv = lmax > 0.0f
                   ? (l0 / lmax) / ((l0 / lmax) + (l1 / lmax) + (l2 / lmax))
                   : 0.0f;
    }
    float *hgt = c->height ? c->height + (size_t)s * n : NULL;
    uint32_t *lab = c->label ? c->label + (size_t)s * n : NULL;
    uint32_t inl = 0u;
    double e2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        float hv = ground_res(pl, P + (size_t)i * 4u);
        if (!isfinite(hv)) {
            acc->flags |= LIDAR_ST_RANGE;
            return;
        }
        uint32_t g = fabsf(hv) <= tau ? 1u : 0u;
        if (g) {
            inl++;
            e2 += (double)hv * (double)hv;
        }
        if (hgt) hgt[i] = hv;
        if (lab) lab[i] = g;
        if (c->want_met) acc_value(acc, hv);
    }
    memcpy(c->plane + (size_t)s * 4u, pl, sizeof pl);
    double rms = inl > 0u ? sqrt(e2 / (double)inl) : 0.0;
    if (c->diag) {
        float *dg = c->diag + (size_t)s * BM_LIDAR_DIAG_STRIDE;
        dg[0] = (float)inl;
        dg[1] = (float)((double)inl / (double)n);
        dg[2] = (float)rms;
        dg[3] = curv;
    }
    acc->tot += (double)inl;
    if (rms > acc->aux) acc->aux = rms;
    acc->it = p->n_refine;
}

LIDAR_HIDDEN bm_status bm_lidar_cpu_ground_range(
    const float *points, float *plane, float *height, uint32_t *label,
    float *diag, const bm_lidar_ground_params *p, uint32_t s0, uint32_t s1,
    bm_lidar_met *met)
{
    lidar_acc a0, a1, a2;
    memset(&a0, 0, sizeof a0);
    memset(&a1, 0, sizeof a1);
    memset(&a2, 0, sizeof a2);
    if (met) memset(met, 0, sizeof *met);
    if (s1 <= s0) return BM_OK;
    ground_ctx c;
    memset(&c, 0, sizeof c);
    c.pts = points;
    c.plane = plane;
    c.height = height;
    c.label = label;
    c.diag = diag;
    c.p = p;
    c.s0 = s0;
    c.want_met = met != NULL;
    uint32_t fl = lidar_run_items(ground_validate_item, &c, s0, s1, p->threads,
                                  0u, &a0);
    if (fl != 0u) return flags_to_status(fl);
    uint64_t cbytes = (uint64_t)(s1 - s0) * p->n_hyps * 4ull;
    if (cbytes > LIDAR_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    c.counts = (uint32_t *)calloc((size_t)(s1 - s0) * p->n_hyps, 4u);
    if (c.counts == NULL) return BM_ERR_MEMORY;
    c.n_chunks = (p->n_hyps + GROUND_HYP_CHUNK - 1u) / GROUND_HYP_CHUNK;
    uint64_t items = (uint64_t)(s1 - s0) * c.n_chunks;
    fl = lidar_run_items(ground_score_item, &c, 0u, (uint32_t)items,
                         p->threads, 0u, &a1);
    if (fl == 0u) {
        fl = lidar_run_items(ground_refine_item, &c, s0, s1, p->threads, 0u,
                             &a2);
    }
    free(c.counts);
    if (fl != 0u) return flags_to_status(fl);
    a2.cnt += a1.cnt;
    acc_to_met(&a2, met);
    return BM_OK;
}

bm_status bm_cpu_lidar_ground_f32(const float *points_in, float *plane_out,
                                  float *height_out, uint32_t *label_out,
                                  float *diag_out,
                                  const bm_lidar_ground_params *params,
                                  bm_lidar_info *info)
{
    bm_status st = bm_lidar_ground_check_struct(params);
    if (st != BM_OK) return st;
    if (points_in == NULL || plane_out == NULL) return BM_ERR_ARG;
    const size_t ns = params->n_scans, np = params->n_points;
    lidar_ptr_range ins[1] = {{points_in, ns * np * 16u}};
    lidar_ptr_range outs[4] = {
        {plane_out, ns * 16u},
        {height_out, height_out ? ns * np * 4u : 0u},
        {label_out, label_out ? ns * np * 4u : 0u},
        {diag_out, diag_out ? ns * BM_LIDAR_DIAG_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;
    st = bm_lidar_ground_check_vals(params);
    if (st != BM_OK) return st;
    bm_lidar_met m;
    st = bm_lidar_cpu_ground_range(points_in, plane_out, height_out, label_out,
                                   diag_out, params, 0u, params->n_scans,
                                   info ? &m : NULL);
    if (st != BM_OK) return st;
    if (info) {
        lidar_acc a;
        memset(&a, 0, sizeof a);
        a.tot = m.tot;
        a.aux = m.aux;
        a.sc = m.sc;
        a.ss = m.ss;
        a.pk = m.pk;
        a.it = m.it;
        a.cnt = m.cnt;
        acc_to_info(&a, ns * np, params->n_scans, info);
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2: PCA Normals, Darboux SPFH & Distance-Weighted FPFH
// ===========================================================================

typedef struct fpfh_ctx {
    const float *pts;
    const uint32_t *nbr;
    float *normal, *spfh, *fpfh, *diag;
    const bm_lidar_fpfh_params *p;
    int want_met;
} fpfh_ctx;

static void fpfh_validate_item(void *vctx, uint32_t i, void *scr,
                               lidar_acc *acc)
{
    (void)scr;
    fpfh_ctx *c = (fpfh_ctx *)vctx;
    const float *q = c->pts + (size_t)i * 4u;
    if (!isfinite(q[0]) || !isfinite(q[1]) || !isfinite(q[2]) ||
        !isfinite(q[3])) {
        acc->flags |= LIDAR_ST_NONFINITE;
    }
    const uint32_t *nb = c->nbr + (size_t)i * c->p->k;
    for (uint32_t k = 0u; k < c->p->k; k++) {
        if (nb[k] >= c->p->n_points) acc->flags |= LIDAR_ST_RANGE;
    }
}

static void fpfh_normal_item(void *vctx, uint32_t i, void *scr,
                             lidar_acc *acc)
{
    (void)scr;
    fpfh_ctx *c = (fpfh_ctx *)vctx;
    const uint32_t K = c->p->k;
    const float *P = c->pts;
    const float *pi = P + (size_t)i * 4u;
    const uint32_t *nb = c->nbr + (size_t)i * K;
    // The neighbourhood is summed in ascending index order so the normal is a
    // function of the neighbour set, not of the list order.
    uint32_t idx[BM_LIDAR_FPFH_MAX_K + 1u];
    memset(idx, 0, sizeof idx);
    idx[0] = i;
    for (uint32_t k = 0u; k < K; k++) {
        uint32_t v = nb[k], m = k + 1u;
        while (m > 0u && idx[m - 1u] > v) {
            idx[m] = idx[m - 1u];
            m--;
        }
        idx[m] = v;
    }
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (uint32_t k = 0u; k <= K; k++) {
        const float *q = P + (size_t)idx[k] * 4u;
        sx = sx + q[0];
        sy = sy + q[1];
        sz = sz + q[2];
    }
    const float cntf = (float)(K + 1u);
    const float mx = sx / cntf, my = sy / cntf, mz = sz / cntf;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
    float a11 = 0.0f, a12 = 0.0f, a22 = 0.0f;
    for (uint32_t k = 0u; k <= K; k++) {
        const float *q = P + (size_t)idx[k] * 4u;
        float dx = q[0] - mx, dy = q[1] - my, dz = q[2] - mz;
        a00 = fmaf(dx, dx, a00);
        a01 = fmaf(dx, dy, a01);
        a02 = fmaf(dx, dz, a02);
        a11 = fmaf(dy, dy, a11);
        a12 = fmaf(dy, dz, a12);
        a22 = fmaf(dz, dz, a22);
    }
    a00 = a00 / cntf;
    a01 = a01 / cntf;
    a02 = a02 / cntf;
    a11 = a11 / cntf;
    a12 = a12 / cntf;
    a22 = a22 / cntf;
    if (!isfinite(a00) || !isfinite(a01) || !isfinite(a02) || !isfinite(a11) ||
        !isfinite(a12) || !isfinite(a22)) {
        acc->flags |= LIDAR_ST_RANGE;
        return;
    }
    float w[3], nv[3];
    sym3_eig_min(a00, a01, a02, a11, a12, a22, w, nv);
    float vd = dot3f(nv[0], nv[1], nv[2], c->p->view_x - pi[0],
                     c->p->view_y - pi[1], c->p->view_z - pi[2]);
    if (vd < 0.0f) {
        nv[0] = -nv[0];
        nv[1] = -nv[1];
        nv[2] = -nv[2];
    }
    float l0 = w[0] > 0.0f ? w[0] : 0.0f;
    float l1 = w[1] > 0.0f ? w[1] : 0.0f;
    float l2 = w[2] > 0.0f ? w[2] : 0.0f;
    float lmax = fmaxf(l0, fmaxf(l1, l2));
    float curv = lmax > 0.0f
                     ? (l0 / lmax) / ((l0 / lmax) + (l1 / lmax) + (l2 / lmax))
                     : 0.0f;
    float *no = c->normal + (size_t)i * 4u;
    no[0] = nv[0];
    no[1] = nv[1];
    no[2] = nv[2];
    no[3] = curv;
    if (c->diag) {
        float *dg = c->diag + (size_t)i * 4u;
        dg[0] = w[0];
        dg[1] = w[1];
        dg[2] = w[2];
    }
}

// Darboux pair features of (p1, n1) -> (p2, n2) following the source-choice
// rule of Rusu et al.; returns 0 for coincident points or d parallel to n.
static int pair_bins(const float *p1, const float *n1, const float *p2,
                     const float *n2, uint32_t *b1, uint32_t *b2,
                     uint32_t *b3)
{
    float dx = p2[0] - p1[0], dy = p2[1] - p1[1], dz = p2[2] - p1[2];
    float f4 = sqrtf(dot3f(dx, dy, dz, dx, dy, dz));
    if (!(f4 > 0.0f)) return 0;
    float a1 = dot3f(n1[0], n1[1], n1[2], dx, dy, dz) / f4;
    float a2 = dot3f(n2[0], n2[1], n2[2], dx, dy, dz) / f4;
    float sx = n1[0], sy = n1[1], sz = n1[2];
    float tx = n2[0], ty = n2[1], tz = n2[2];
    float f3;
    if (fabsf(a1) < fabsf(a2)) {
        sx = n2[0];
        sy = n2[1];
        sz = n2[2];
        tx = n1[0];
        ty = n1[1];
        tz = n1[2];
        dx = -dx;
        dy = -dy;
        dz = -dz;
        f3 = -a2;
    } else {
        f3 = a1;
    }
    float vx = fmaf(dy, sz, -(dz * sy));
    float vy = fmaf(dz, sx, -(dx * sz));
    float vz = fmaf(dx, sy, -(dy * sx));
    float vn = sqrtf(dot3f(vx, vy, vz, vx, vy, vz));
    if (!(vn > 0.0f)) return 0;
    vx = vx / vn;
    vy = vy / vn;
    vz = vz / vn;
    float wx = fmaf(sy, vz, -(sz * vy));
    float wy = fmaf(sz, vx, -(sx * vz));
    float wz = fmaf(sx, vy, -(sy * vx));
    float f2 = dot3f(vx, vy, vz, tx, ty, tz);
    float f1 = atan2_det_f(dot3f(wx, wy, wz, tx, ty, tz),
                           dot3f(sx, sy, sz, tx, ty, tz));
    float t1 = ((f1 + LIDAR_PI_F) / (2.0f * LIDAR_PI_F)) * 11.0f;
    float t2 = ((f2 + 1.0f) * 0.5f) * 11.0f;
    float t3 = ((f3 + 1.0f) * 0.5f) * 11.0f;
    int i1 = (int)floorf(t1), i2 = (int)floorf(t2), i3 = (int)floorf(t3);
    i1 = i1 < 0 ? 0 : (i1 > 10 ? 10 : i1);
    i2 = i2 < 0 ? 0 : (i2 > 10 ? 10 : i2);
    i3 = i3 < 0 ? 0 : (i3 > 10 ? 10 : i3);
    *b1 = (uint32_t)i1;
    *b2 = (uint32_t)i2 + 11u;
    *b3 = (uint32_t)i3 + 22u;
    return 1;
}

static void fpfh_spfh_item(void *vctx, uint32_t i, void *scr, lidar_acc *acc)
{
    (void)scr;
    fpfh_ctx *c = (fpfh_ctx *)vctx;
    const uint32_t K = c->p->k;
    const float *pi = c->pts + (size_t)i * 4u;
    const float *ni = c->normal + (size_t)i * 4u;
    const uint32_t *nb = c->nbr + (size_t)i * K;
    uint32_t hist[BM_LIDAR_FPFH_DIM];
    memset(hist, 0, sizeof hist);
    uint32_t valid = 0u;
    for (uint32_t k = 0u; k < K; k++) {
        uint32_t j = nb[k];
        uint32_t b1 = 0u, b2 = 0u, b3 = 0u;
        if (j == i || !pair_bins(pi, ni, c->pts + (size_t)j * 4u,
                                 c->normal + (size_t)j * 4u, &b1, &b2, &b3)) {
            acc->cnt++;
            continue;
        }
        hist[b1]++;
        hist[b2]++;
        hist[b3]++;
        valid++;
    }
    float *so = c->spfh + (size_t)i * BM_LIDAR_FPFH_DIM;
    float inc = valid > 0u ? 100.0f / (float)valid : 0.0f;
    for (uint32_t b = 0u; b < BM_LIDAR_FPFH_DIM; b++) {
        so[b] = (float)hist[b] * inc;
    }
    if (c->diag) c->diag[(size_t)i * 4u + 3u] = (float)valid;
}

static void fpfh_final_item(void *vctx, uint32_t i, void *scr, lidar_acc *acc)
{
    (void)scr;
    fpfh_ctx *c = (fpfh_ctx *)vctx;
    const uint32_t K = c->p->k;
    const float *pi = c->pts + (size_t)i * 4u;
    const uint32_t *nb = c->nbr + (size_t)i * K;
    float h[BM_LIDAR_FPFH_DIM];
    memset(h, 0, sizeof h);
    uint32_t valid = 0u;
    for (uint32_t k = 0u; k < K; k++) {
        uint32_t j = nb[k];
        if (j == i) continue;
        const float *q = c->pts + (size_t)j * 4u;
        float dx = q[0] - pi[0], dy = q[1] - pi[1], dz = q[2] - pi[2];
        float d = sqrtf(dot3f(dx, dy, dz, dx, dy, dz));
        if (!(d > 0.0f)) continue;
        const float *sj = c->spfh + (size_t)j * BM_LIDAR_FPFH_DIM;
        for (uint32_t b = 0u; b < BM_LIDAR_FPFH_DIM; b++) h[b] = h[b] + sj[b] / d;
        valid++;
    }
    const float *si = c->spfh + (size_t)i * BM_LIDAR_FPFH_DIM;
    const float vf = (float)valid;
    for (uint32_t b = 0u; b < BM_LIDAR_FPFH_DIM; b++) {
        h[b] = valid > 0u ? si[b] + h[b] / vf : si[b];
    }
    for (uint32_t g = 0u; g < 3u; g++) {
        float s = 0.0f;
        for (uint32_t b = 0u; b < BM_LIDAR_FPFH_BINS; b++) s = s + h[g * 11u + b];
        if (s > 0.0f) {
            for (uint32_t b = 0u; b < BM_LIDAR_FPFH_BINS; b++) {
                h[g * 11u + b] = (h[g * 11u + b] / s) * 100.0f;
            }
        }
    }
    float *fo = c->fpfh + (size_t)i * BM_LIDAR_FPFH_DIM;
    for (uint32_t b = 0u; b < BM_LIDAR_FPFH_DIM; b++) {
        if (!isfinite(h[b])) {
            acc->flags |= LIDAR_ST_RANGE;
            return;
        }
        fo[b] = h[b];
        if (c->want_met) acc_value(acc, h[b]);
    }
    float curv = c->normal[(size_t)i * 4u + 3u];
    acc->tot += (double)curv;
    if ((double)curv > acc->aux) acc->aux = (double)curv;
}

LIDAR_HIDDEN bm_status bm_lidar_cpu_fpfh_validate_range(
    const float *points, const uint32_t *nbr, const bm_lidar_fpfh_params *p,
    uint32_t i0, uint32_t i1)
{
    fpfh_ctx c;
    memset(&c, 0, sizeof c);
    c.pts = points;
    c.nbr = nbr;
    c.p = p;
    lidar_acc a;
    return flags_to_status(
        lidar_run_items(fpfh_validate_item, &c, i0, i1, p->threads, 0u, &a));
}

LIDAR_HIDDEN bm_status bm_lidar_cpu_fpfh_normals_range(
    const float *points, const uint32_t *nbr, float *normal, float *diag,
    const bm_lidar_fpfh_params *p, uint32_t i0, uint32_t i1)
{
    fpfh_ctx c;
    memset(&c, 0, sizeof c);
    c.pts = points;
    c.nbr = nbr;
    c.normal = normal;
    c.diag = diag;
    c.p = p;
    lidar_acc a;
    return flags_to_status(
        lidar_run_items(fpfh_normal_item, &c, i0, i1, p->threads, 0u, &a));
}

LIDAR_HIDDEN bm_status bm_lidar_cpu_fpfh_spfh_range(
    const float *points, const uint32_t *nbr, const float *normal, float *spfh,
    float *diag, const bm_lidar_fpfh_params *p, uint32_t i0, uint32_t i1,
    uint32_t *skipped)
{
    fpfh_ctx c;
    memset(&c, 0, sizeof c);
    c.pts = points;
    c.nbr = nbr;
    c.normal = (float *)(uintptr_t)normal;
    c.spfh = spfh;
    c.diag = diag;
    c.p = p;
    lidar_acc a;
    uint32_t fl =
        lidar_run_items(fpfh_spfh_item, &c, i0, i1, p->threads, 0u, &a);
    if (skipped) *skipped = a.cnt;
    return flags_to_status(fl);
}

LIDAR_HIDDEN bm_status bm_lidar_cpu_fpfh_final_range(
    const float *points, const uint32_t *nbr, const float *normal,
    const float *spfh, float *fpfh, const bm_lidar_fpfh_params *p,
    uint32_t i0, uint32_t i1, bm_lidar_met *met)
{
    fpfh_ctx c;
    memset(&c, 0, sizeof c);
    c.pts = points;
    c.nbr = nbr;
    c.normal = (float *)(uintptr_t)normal;
    c.spfh = (float *)(uintptr_t)spfh;
    c.fpfh = fpfh;
    c.p = p;
    c.want_met = met != NULL;
    lidar_acc a;
    uint32_t fl =
        lidar_run_items(fpfh_final_item, &c, i0, i1, p->threads, 0u, &a);
    acc_to_met(&a, met);
    return flags_to_status(fl);
}

bm_status bm_cpu_lidar_fpfh_f32(const float *points_in, const uint32_t *nbr_in,
                                float *normal_out, float *fpfh_out,
                                float *diag_out,
                                const bm_lidar_fpfh_params *params,
                                bm_lidar_info *info)
{
    bm_status st = bm_lidar_fpfh_check_struct(params);
    if (st != BM_OK) return st;
    if (points_in == NULL || nbr_in == NULL || normal_out == NULL ||
        fpfh_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = params->n_points, K = params->k;
    lidar_ptr_range ins[2] = {{points_in, n * 16u}, {nbr_in, n * K * 4u}};
    lidar_ptr_range outs[3] = {
        {normal_out, n * 16u},
        {fpfh_out, n * BM_LIDAR_FPFH_DIM * 4u},
        {diag_out, diag_out ? n * 16u : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;
    st = bm_lidar_fpfh_check_vals(params);
    if (st != BM_OK) return st;
    const uint32_t np = params->n_points;
    st = bm_lidar_cpu_fpfh_validate_range(points_in, nbr_in, params, 0u, np);
    if (st != BM_OK) return st;
    if ((uint64_t)n * BM_LIDAR_FPFH_DIM * 4ull > LIDAR_MAX_RAM_BYTES) {
        return BM_ERR_MEMORY;
    }
    float *spfh = (float *)malloc(n * BM_LIDAR_FPFH_DIM * 4u);
    if (spfh == NULL) return BM_ERR_MEMORY;
    uint32_t skipped = 0u;
    bm_lidar_met m;
    memset(&m, 0, sizeof m);
    st = bm_lidar_cpu_fpfh_normals_range(points_in, nbr_in, normal_out,
                                         diag_out, params, 0u, np);
    if (st == BM_OK) {
        st = bm_lidar_cpu_fpfh_spfh_range(points_in, nbr_in, normal_out, spfh,
                                          diag_out, params, 0u, np, &skipped);
    }
    if (st == BM_OK) {
        st = bm_lidar_cpu_fpfh_final_range(points_in, nbr_in, normal_out, spfh,
                                           fpfh_out, params, 0u, np,
                                           info ? &m : NULL);
    }
    free(spfh);
    if (st != BM_OK) return st;
    if (info) {
        lidar_acc a;
        memset(&a, 0, sizeof a);
        a.tot = m.tot;
        a.aux = m.aux;
        a.sc = m.sc;
        a.ss = m.ss;
        a.pk = m.pk;
        a.cnt = skipped;
        acc_to_info(&a, n * BM_LIDAR_FPFH_DIM, np, info);
    }
    return BM_OK;
}

// ===========================================================================
// PILLARS 3 & 4: NDT and GICP SE(3) Registration (double accumulation)
// ===========================================================================

typedef struct reg_eval {
    double cost;
    double cost_dec;
    double g[6];
    double H[36];
    double e2;
    uint32_t used;
    uint32_t flags;
} reg_eval;

// Accumulates c * J^T S J and c * J^T S r for J = [-[q]x | I], with u = S r.
static inline void reg_accum(reg_eval *o, double c, const double *q,
                             const double *S, const double *u)
{
    double gr0 = q[1] * u[2] - q[2] * u[1];
    double gr1 = q[2] * u[0] - q[0] * u[2];
    double gr2 = q[0] * u[1] - q[1] * u[0];
    o->g[0] += c * gr0;
    o->g[1] += c * gr1;
    o->g[2] += c * gr2;
    o->g[3] += c * u[0];
    o->g[4] += c * u[1];
    o->g[5] += c * u[2];
    // a_k = e_k x q
    const double a[3][3] = {
        {0.0, -q[2], q[1]},
        {q[2], 0.0, -q[0]},
        {-q[1], q[0], 0.0},
    };
    double sa[3][3];
    for (int k = 0; k < 3; k++) {
        for (int r = 0; r < 3; r++) {
            sa[k][r] = S[r * 3 + 0] * a[k][0] + S[r * 3 + 1] * a[k][1] +
                       S[r * 3 + 2] * a[k][2];
        }
    }
    for (int k = 0; k < 3; k++) {
        for (int l = 0; l < 3; l++) {
            double hrr = a[k][0] * sa[l][0] + a[k][1] * sa[l][1] +
                         a[k][2] * sa[l][2];
            o->H[k * 6 + l] += c * hrr;
            o->H[k * 6 + 3 + l] += c * sa[k][l];
            o->H[(3 + l) * 6 + k] += c * sa[k][l];
            o->H[(3 + k) * 6 + 3 + l] += c * S[k * 3 + l];
        }
    }
}

static inline void sym_unpack(const float *v, double *S)
{
    S[0] = v[0];
    S[1] = v[1];
    S[2] = v[2];
    S[3] = v[1];
    S[4] = v[3];
    S[5] = v[4];
    S[6] = v[2];
    S[7] = v[4];
    S[8] = v[5];
}

static void ndt_eval_scan(const float *P, const float *vox,
                          const bm_lidar_ndt_params *p, const double *R,
                          const double *t, int want_h, reg_eval *o)
{
    memset(o, 0, sizeof *o);
    const double d1 = p->d1 == 0.0f ? 1.0 : (double)p->d1;
    const double d2 = p->d2 == 0.0f ? 1.0 : (double)p->d2;
    const double vs = (double)p->voxel_size;
    const double ox = p->origin_x, oy = p->origin_y, oz = p->origin_z;
    const double gx = p->grid_x, gy = p->grid_y, gz = p->grid_z;
    for (uint32_t i = 0u; i < p->n_points; i++) {
        const float *pp = P + (size_t)i * 4u;
        double px = pp[0], py = pp[1], pz = pp[2];
        double q[3] = {R[0] * px + R[1] * py + R[2] * pz + t[0],
                       R[3] * px + R[4] * py + R[5] * pz + t[1],
                       R[6] * px + R[7] * py + R[8] * pz + t[2]};
        double fx = (q[0] - ox) / vs, fy = (q[1] - oy) / vs,
               fz = (q[2] - oz) / vs;
        if (!(fx >= 0.0 && fx < gx && fy >= 0.0 && fy < gy && fz >= 0.0 &&
              fz < gz)) {
            continue;
        }
        size_t idx = ((size_t)(uint32_t)fz * p->grid_y + (uint32_t)fy) *
                         p->grid_x +
                     (uint32_t)fx;
        const float *v = vox + idx * BM_LIDAR_NDT_VOXEL_STRIDE;
        if (v[3] == 0.0f) continue;
        double S[9];
        sym_unpack(v + 4, S);
        double r[3] = {q[0] - v[0], q[1] - v[1], q[2] - v[2]};
        double u[3] = {S[0] * r[0] + S[1] * r[1] + S[2] * r[2],
                       S[3] * r[0] + S[4] * r[1] + S[5] * r[2],
                       S[6] * r[0] + S[7] * r[1] + S[8] * r[2]};
        double m = r[0] * u[0] + r[1] * u[1] + r[2] * u[2];
        if (!isfinite(m)) continue;
        double ex = -0.5 * d2 * m;
        if (ex > 80.0) {
            o->flags |= LIDAR_ST_RANGE;
            continue;
        }
        if (ex < -87.0) continue;
        double e = exp(ex);
        o->cost -= d1 * e;
        o->used++;
        if (want_h) reg_accum(o, d1 * d2 * e, q, S, u);
    }
}

typedef struct reg_ctx {
    const float *pts, *tgt, *cov_a, *cov_b, *vox, *init;
    float *pose, *diag;
    const void *p;
    int want_met;
} reg_ctx;

static void ndt_validate_item(void *vctx, uint32_t s, void *scr,
                              lidar_acc *acc)
{
    (void)scr;
    reg_ctx *c = (reg_ctx *)vctx;
    const bm_lidar_ndt_params *p = (const bm_lidar_ndt_params *)c->p;
    const size_t n4 = (size_t)p->n_points * 4u;
    if (!all_finite_f32(c->pts + (size_t)s * n4, n4)) {
        acc->flags |= LIDAR_ST_NONFINITE;
    }
    if (c->init && !all_finite_f32(c->init + (size_t)s * 6u, 6u)) {
        acc->flags |= LIDAR_ST_NONFINITE;
    }
}

#define NDT_VOX_BLOCK 4096u

static void ndt_validate_vox_item(void *vctx, uint32_t blk, void *scr,
                                  lidar_acc *acc)
{
    (void)scr;
    reg_ctx *c = (reg_ctx *)vctx;
    const bm_lidar_ndt_params *p = (const bm_lidar_ndt_params *)c->p;
    const size_t nv = (size_t)p->grid_x * p->grid_y * p->grid_z;
    size_t v0 = (size_t)blk * NDT_VOX_BLOCK;
    size_t v1 = v0 + NDT_VOX_BLOCK < nv ? v0 + NDT_VOX_BLOCK : nv;
    const float *v = c->vox + v0 * BM_LIDAR_NDT_VOXEL_STRIDE;
    if (!all_finite_f32(v, (v1 - v0) * BM_LIDAR_NDT_VOXEL_STRIDE)) {
        acc->flags |= LIDAR_ST_NONFINITE;
        return;
    }
    for (size_t k = 0u; k < v1 - v0; k++) {
        float f = v[k * BM_LIDAR_NDT_VOXEL_STRIDE + 3u];
        if (f != 0.0f && f != 1.0f) acc->flags |= LIDAR_ST_RANGE;
    }
}

static void pose_init(const float *init, uint32_t s, double *R, double *t)
{
    if (init) {
        twist_to_pose(init + (size_t)s * 6u, R, t);
    } else {
        memset(R, 0, 9u * sizeof(double));
        R[0] = R[4] = R[8] = 1.0;
        t[0] = t[1] = t[2] = 0.0;
    }
}

static void ndt_solve_item(void *vctx, uint32_t s, void *scr, lidar_acc *acc)
{
    (void)scr;
    reg_ctx *c = (reg_ctx *)vctx;
    const bm_lidar_ndt_params *p = (const bm_lidar_ndt_params *)c->p;
    const float *P = c->pts + (size_t)s * p->n_points * 4u;
    const double lam = p->damping == 0.0f ? 1.0e-4 : (double)p->damping;
    double R[9], t[3];
    pose_init(c->init, s, R, t);
    reg_eval ev;
    memset(&ev, 0, sizeof ev);
    double step = 0.0, work[36];
    memset(work, 0, sizeof work);
    uint32_t iters = 0u;
    for (uint32_t it = 0u; it < p->n_iters; it++) {
        ndt_eval_scan(P, c->vox, p, R, t, 1, &ev);
        acc->flags |= ev.flags;
        iters = it + 1u;
        if (ev.used < 6u) break;
        double xi[6];
        if (!chol_solve_damped(ev.H, ev.g, lam, 6u, xi, work)) break;
        step = sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2] +
                    xi[3] * xi[3] + xi[4] * xi[4] + xi[5] * xi[5]);
        se3_left_update(R, t, xi);
        if (p->tol > 0.0f && step < (double)p->tol) {
            acc->cnt++;
            break;
        }
    }
    float *po = c->pose + (size_t)s * BM_LIDAR_POSE_STRIDE;
    if (!write_pose_f32(R, t, po) || !f64_fits_f32(ev.cost) ||
        !f64_fits_f32(step)) {
        acc->flags |= LIDAR_ST_RANGE;
        return;
    }
    if (c->diag) {
        float *dg = c->diag + (size_t)s * 4u;
        dg[0] = (float)ev.cost;
        dg[1] = (float)ev.used;
        dg[2] = (float)iters;
        dg[3] = (float)step;
    }
    if (c->want_met) {
        for (uint32_t k = 0u; k < BM_LIDAR_POSE_STRIDE; k++) acc_value(acc, po[k]);
    }
    acc->tot += ev.cost;
    if (step > acc->aux) acc->aux = step;
    if (iters > acc->it) acc->it = iters;
}

LIDAR_HIDDEN bm_status bm_lidar_cpu_ndt_range(
    const float *points, const float *voxels, const float *init, float *pose,
    float *diag, const bm_lidar_ndt_params *p, uint32_t s0, uint32_t s1,
    bm_lidar_met *met, int check_map)
{
    if (met) memset(met, 0, sizeof *met);
    if (s1 <= s0) return BM_OK;
    reg_ctx c;
    memset(&c, 0, sizeof c);
    c.pts = points;
    c.vox = voxels;
    c.init = init;
    c.pose = pose;
    c.diag = diag;
    c.p = p;
    c.want_met = met != NULL;
    lidar_acc a;
    uint32_t fl = lidar_run_items(ndt_validate_item, &c, s0, s1, p->threads,
                                  0u, &a);
    if (check_map) {
        const size_t nv = (size_t)p->grid_x * p->grid_y * p->grid_z;
        uint32_t nb = (uint32_t)((nv + NDT_VOX_BLOCK - 1u) / NDT_VOX_BLOCK);
        fl |= lidar_run_items(ndt_validate_vox_item, &c, 0u, nb, p->threads,
                              0u, &a);
    }
    if (fl != 0u) return flags_to_status(fl);
    fl = lidar_run_items(ndt_solve_item, &c, s0, s1, p->threads, 0u, &a);
    if (fl != 0u) return flags_to_status(fl);
    acc_to_met(&a, met);
    return BM_OK;
}

static void met_to_info(const bm_lidar_met *m, size_t rms_n, uint32_t items,
                        bm_lidar_info *info)
{
    lidar_acc a;
    memset(&a, 0, sizeof a);
    a.tot = m->tot;
    a.aux = m->aux;
    a.sc = m->sc;
    a.ss = m->ss;
    a.pk = m->pk;
    a.it = m->it;
    a.cnt = m->cnt;
    acc_to_info(&a, rms_n, items, info);
}

bm_status bm_cpu_lidar_ndt_f32(const float *points_in, const float *voxels_in,
                               const float *init_in, float *pose_out,
                               float *diag_out,
                               const bm_lidar_ndt_params *params,
                               bm_lidar_info *info)
{
    bm_status st = bm_lidar_ndt_check_struct(params);
    if (st != BM_OK) return st;
    if (points_in == NULL || voxels_in == NULL || pose_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ns = params->n_scans, np = params->n_points;
    const size_t nv = (size_t)params->grid_x * params->grid_y * params->grid_z;
    lidar_ptr_range ins[3] = {
        {points_in, ns * np * 16u},
        {voxels_in, nv * BM_LIDAR_NDT_VOXEL_STRIDE * 4u},
        {init_in, init_in ? ns * 24u : 0u},
    };
    lidar_ptr_range outs[2] = {
        {pose_out, ns * BM_LIDAR_POSE_STRIDE * 4u},
        {diag_out, diag_out ? ns * 16u : 0u},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;
    st = bm_lidar_ndt_check_vals(params);
    if (st != BM_OK) return st;
    bm_lidar_met m;
    st = bm_lidar_cpu_ndt_range(points_in, voxels_in, init_in, pose_out,
                                diag_out, params, 0u, params->n_scans,
                                info ? &m : NULL, 1);
    if (st != BM_OK) return st;
    if (info) met_to_info(&m, ns * BM_LIDAR_POSE_STRIDE, params->n_scans, info);
    return BM_OK;
}

bm_status bm_cpu_lidar_ndt_build_map_f32(const float *points_in,
                                         uint32_t n_points,
                                         const bm_lidar_ndt_params *params,
                                         uint32_t min_points, float reg,
                                         float *voxels_out)
{
    bm_status st = bm_lidar_ndt_check_struct(params);
    if (st != BM_OK) return st;
    if (points_in == NULL || voxels_out == NULL || n_points == 0u ||
        n_points > BM_LIDAR_NDT_MAX_POINTS * 16u || min_points < 3u) {
        return BM_ERR_ARG;
    }
    const size_t nv = (size_t)params->grid_x * params->grid_y * params->grid_z;
    lidar_ptr_range ins[1] = {{points_in, (size_t)n_points * 16u}};
    lidar_ptr_range outs[1] = {{voxels_out, nv * BM_LIDAR_NDT_VOXEL_STRIDE * 4u}};
    if (check_ptr_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;
    st = bm_lidar_ndt_check_vals(params);
    if (st != BM_OK) return st;
    if (!isfinite(reg)) return BM_ERR_NONFINITE;
    if (reg < 0.0f || reg > 1.0f) return BM_ERR_RANGE;
    if (!all_finite_f32(points_in, (size_t)n_points * 4u)) {
        return BM_ERR_NONFINITE;
    }
    if ((uint64_t)nv * 10ull * 8ull > LIDAR_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    double *acc = (double *)calloc(nv * 10u, sizeof(double));
    if (acc == NULL) return BM_ERR_MEMORY;
    const double vs = params->voxel_size;
    for (uint32_t i = 0u; i < n_points; i++) {
        const float *q = points_in + (size_t)i * 4u;
        double fx = ((double)q[0] - params->origin_x) / vs;
        double fy = ((double)q[1] - params->origin_y) / vs;
        double fz = ((double)q[2] - params->origin_z) / vs;
        if (!(fx >= 0.0 && fx < params->grid_x && fy >= 0.0 &&
              fy < params->grid_y && fz >= 0.0 && fz < params->grid_z)) {
            continue;
        }
        size_t idx = ((size_t)(uint32_t)fz * params->grid_y + (uint32_t)fy) *
                         params->grid_x +
                     (uint32_t)fx;
        double *a = acc + idx * 10u;
        double x = q[0], y = q[1], z = q[2];
        a[0] += 1.0;
        a[1] += x;
        a[2] += y;
        a[3] += z;
        a[4] += x * x;
        a[5] += x * y;
        a[6] += x * z;
        a[7] += y * y;
        a[8] += y * z;
        a[9] += z * z;
    }
    uint32_t bad = 0u;
    for (size_t v = 0u; v < nv; v++) {
        double *a = acc + v * 10u;
        float *o = voxels_out + v * BM_LIDAR_NDT_VOXEL_STRIDE;
        memset(o, 0, BM_LIDAR_NDT_VOXEL_STRIDE * sizeof(float));
        if (a[0] < (double)min_points) continue;
        double n = a[0];
        double mx = a[1] / n, my = a[2] / n, mz = a[3] / n;
        double c00 = a[4] / n - mx * mx, c01 = a[5] / n - mx * my,
               c02 = a[6] / n - mx * mz, c11 = a[7] / n - my * my,
               c12 = a[8] / n - my * mz, c22 = a[9] / n - mz * mz;
        double tr = c00 + c11 + c22;
        double lam = (double)reg * (tr > 0.0 ? tr : 0.0) + 1.0e-9 * vs * vs;
        c00 += lam;
        c11 += lam;
        c22 += lam;
        double i00 = c11 * c22 - c12 * c12, i01 = c02 * c12 - c01 * c22,
               i02 = c01 * c12 - c02 * c11, i11 = c00 * c22 - c02 * c02,
               i12 = c01 * c02 - c00 * c12, i22 = c00 * c11 - c01 * c01;
        double det = c00 * i00 + c01 * i01 + c02 * i02;
        if (!(det > 0.0) || !isfinite(det)) continue;
        double iv[6] = {i00 / det, i01 / det, i02 / det,
                        i11 / det, i12 / det, i22 / det};
        int ok = f64_fits_f32(mx) && f64_fits_f32(my) && f64_fits_f32(mz);
        for (int k = 0; k < 6; k++) ok &= f64_fits_f32(iv[k]);
        if (!ok) {
            bad++;
            continue;
        }
        o[0] = (float)mx;
        o[1] = (float)my;
        o[2] = (float)mz;
        o[3] = 1.0f;
        for (int k = 0; k < 6; k++) o[4 + k] = (float)iv[k];
    }
    free(acc);
    return bad ? BM_ERR_RANGE : BM_OK;
}

bm_status bm_cpu_lidar_ndt_eval_f32(const float *points_in,
                                    const float *voxels_in,
                                    const float *pose_in,
                                    const bm_lidar_ndt_params *params,
                                    double *score_out, double *grad_out,
                                    double *hess_out, uint32_t *matched_out)
{
    bm_status st = bm_lidar_ndt_check_struct(params);
    if (st != BM_OK) return st;
    if (points_in == NULL || voxels_in == NULL || pose_in == NULL ||
        score_out == NULL || grad_out == NULL) {
        return BM_ERR_ARG;
    }
    st = bm_lidar_ndt_check_vals(params);
    if (st != BM_OK) return st;
    const size_t nv = (size_t)params->grid_x * params->grid_y * params->grid_z;
    if (!all_finite_f32(points_in, (size_t)params->n_points * 4u) ||
        !all_finite_f32(voxels_in, nv * BM_LIDAR_NDT_VOXEL_STRIDE) ||
        !all_finite_f32(pose_in, BM_LIDAR_POSE_STRIDE)) {
        return BM_ERR_NONFINITE;
    }
    for (size_t v = 0u; v < nv; v++) {
        float f = voxels_in[v * BM_LIDAR_NDT_VOXEL_STRIDE + 3u];
        if (f != 0.0f && f != 1.0f) return BM_ERR_RANGE;
    }
    double R[9], t[3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) R[i * 3 + j] = pose_in[i * 4 + j];
        t[i] = pose_in[i * 4 + 3];
    }
    reg_eval ev;
    ndt_eval_scan(points_in, voxels_in, params, R, t, 1, &ev);
    if (ev.flags) return flags_to_status(ev.flags);
    *score_out = ev.cost;
    memcpy(grad_out, ev.g, sizeof ev.g);
    if (hess_out) memcpy(hess_out, ev.H, sizeof ev.H);
    if (matched_out) *matched_out = ev.used;
    return BM_OK;
}

// Combined covariance M = C_B + R C_A R^T + eps I of one pair, inverted.
// Returns 0 when M is not positive definite.
static int gicp_weight(const reg_ctx *c, size_t j, const double *R, double eps,
                       double *W)
{
    double M[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    if (c->cov_b) sym_unpack(c->cov_b + j * 6u, M);
    if (c->cov_a) {
        double CA[9], T[9];
        sym_unpack(c->cov_a + j * 6u, CA);
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                T[a * 3 + b] = R[a * 3 + 0] * CA[0 * 3 + b] +
                               R[a * 3 + 1] * CA[1 * 3 + b] +
                               R[a * 3 + 2] * CA[2 * 3 + b];
            }
        }
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                M[a * 3 + b] += T[a * 3 + 0] * R[b * 3 + 0] +
                                T[a * 3 + 1] * R[b * 3 + 1] +
                                T[a * 3 + 2] * R[b * 3 + 2];
            }
        }
    }
    M[0] += eps;
    M[4] += eps;
    M[8] += eps;
    double m00 = M[0], m01 = 0.5 * (M[1] + M[3]), m02 = 0.5 * (M[2] + M[6]);
    double m11 = M[4], m12 = 0.5 * (M[5] + M[7]), m22 = M[8];
    double c00 = m11 * m22 - m12 * m12, c01 = m02 * m12 - m01 * m22,
           c02 = m01 * m12 - m02 * m11, c11 = m00 * m22 - m02 * m02,
           c12 = m01 * m02 - m00 * m12, c22 = m00 * m11 - m01 * m01;
    double det = m00 * c00 + m01 * c01 + m02 * c02;
    if (!(det > 0.0) || !isfinite(det)) return 0;
    W[0] = c00 / det;
    W[1] = c01 / det;
    W[2] = c02 / det;
    W[3] = c01 / det;
    W[4] = c11 / det;
    W[5] = c12 / det;
    W[6] = c02 / det;
    W[7] = c12 / det;
    W[8] = c22 / det;
    return 1;
}

static double gicp_rho(uint32_t robust, double e2, double kk, double *w)
{
    double e = sqrt(e2);
    if (robust == BM_LIDAR_ROBUST_HUBER) {
        if (e <= kk) {
            *w = 1.0;
            return 0.5 * e2;
        }
        *w = kk / e;
        return kk * (e - 0.5 * kk);
    }
    if (robust == BM_LIDAR_ROBUST_TUKEY) {
        double k6 = kk * kk / 6.0;
        if (e <= kk) {
            double z = 1.0 - e2 / (kk * kk);
            *w = z * z;
            return k6 * (1.0 - z * z * z);
        }
        *w = 0.0;
        return k6;
    }
    *w = 1.0;
    return 0.5 * e2;
}

// Evaluates the GICP objective at (R, t) with covariances rotated by R
// (cost, gradient, Gauss-Newton Hessian) and, when Rb is given, the cost at
// (R, t) with covariances frozen at the best rotation Rb (cost_dec), so the
// Levenberg-Marquardt accept test compares like with like.
static void gicp_eval_scan(const reg_ctx *c, const bm_lidar_gicp_params *p,
                           uint32_t s, const double *R, const double *t,
                           const double *Rb, reg_eval *o)
{
    memset(o, 0, sizeof *o);
    const size_t base = (size_t)s * p->n_pairs;
    const double kk = p->robust_k == 0.0f ? 1.0 : (double)p->robust_k;
    const double eps = p->cov_eps;
    for (uint32_t i = 0u; i < p->n_pairs; i++) {
        const float *ps = c->pts + (base + i) * 4u;
        const float *qt = c->tgt + (base + i) * 4u;
        double px = ps[0], py = ps[1], pz = ps[2];
        double q[3] = {R[0] * px + R[1] * py + R[2] * pz + t[0],
                       R[3] * px + R[4] * py + R[5] * pz + t[1],
                       R[6] * px + R[7] * py + R[8] * pz + t[2]};
        double r[3] = {q[0] - qt[0], q[1] - qt[1], q[2] - qt[2]};
        double W[9];
        if (!gicp_weight(c, base + i, R, eps, W)) continue;
        double u[3] = {W[0] * r[0] + W[1] * r[1] + W[2] * r[2],
                       W[3] * r[0] + W[4] * r[1] + W[5] * r[2],
                       W[6] * r[0] + W[7] * r[1] + W[8] * r[2]};
        double e2 = r[0] * u[0] + r[1] * u[1] + r[2] * u[2];
        if (!isfinite(e2)) continue;
        if (e2 < 0.0) e2 = 0.0;
        double w;
        double rho = gicp_rho(p->robust, e2, kk, &w);
        if (Rb != NULL && c->cov_a != NULL) {
            double Wb[9], wb;
            if (gicp_weight(c, base + i, Rb, eps, Wb)) {
                double ub[3] = {Wb[0] * r[0] + Wb[1] * r[1] + Wb[2] * r[2],
                                Wb[3] * r[0] + Wb[4] * r[1] + Wb[5] * r[2],
                                Wb[6] * r[0] + Wb[7] * r[1] + Wb[8] * r[2]};
                double eb = r[0] * ub[0] + r[1] * ub[1] + r[2] * ub[2];
                if (isfinite(eb)) o->cost_dec += gicp_rho(p->robust, eb < 0.0 ? 0.0 : eb, kk, &wb);
            }
        } else {
            o->cost_dec += rho;
        }
        o->cost += rho;
        o->e2 += e2;
        o->used++;
        if (w > 0.0) reg_accum(o, w, q, W, u);
    }
}

static void gicp_validate_item(void *vctx, uint32_t s, void *scr,
                               lidar_acc *acc)
{
    (void)scr;
    reg_ctx *c = (reg_ctx *)vctx;
    const bm_lidar_gicp_params *p = (const bm_lidar_gicp_params *)c->p;
    const size_t n = p->n_pairs;
    if (!all_finite_f32(c->pts + (size_t)s * n * 4u, n * 4u) ||
        !all_finite_f32(c->tgt + (size_t)s * n * 4u, n * 4u) ||
        (c->cov_a && !all_finite_f32(c->cov_a + (size_t)s * n * 6u, n * 6u)) ||
        (c->cov_b && !all_finite_f32(c->cov_b + (size_t)s * n * 6u, n * 6u)) ||
        (c->init && !all_finite_f32(c->init + (size_t)s * 6u, 6u))) {
        acc->flags |= LIDAR_ST_NONFINITE;
    }
}

static void gicp_solve_item(void *vctx, uint32_t s, void *scr, lidar_acc *acc)
{
    (void)scr;
    reg_ctx *c = (reg_ctx *)vctx;
    const bm_lidar_gicp_params *p = (const bm_lidar_gicp_params *)c->p;
    double lam = p->lambda0 == 0.0f ? 1.0e-4 : (double)p->lambda0;
    double R[9], t[3], Rb[9], tb[3];
    pose_init(c->init, s, R, t);
    memcpy(Rb, R, sizeof Rb);
    memcpy(tb, t, sizeof tb);
    reg_eval ev, best;
    memset(&best, 0, sizeof best);
    double work[36], step = 0.0;
    memset(work, 0, sizeof work);
    uint32_t iters = 0u, accepted = 0u;
    int have = 0;
    for (uint32_t it = 0u; it < p->n_iters; it++) {
        gicp_eval_scan(c, p, s, R, t, have ? Rb : NULL, &ev);
        iters = it + 1u;
        if (!have || ev.cost_dec <= best.cost) {
            best = ev;
            memcpy(Rb, R, sizeof Rb);
            memcpy(tb, t, sizeof tb);
            have = 1;
            accepted++;
            lam = lam / 3.0 > 1.0e-12 ? lam / 3.0 : 1.0e-12;
            if (it > 0u && p->tol > 0.0f && step < (double)p->tol) {
                acc->cnt++;
                break;
            }
        } else {
            lam = lam * 4.0 < 1.0e12 ? lam * 4.0 : 1.0e12;
        }
        if (it + 1u == p->n_iters || best.used < 3u) break;
        double xi[6];
        if (!chol_solve_damped(best.H, best.g, lam, 6u, xi, work)) break;
        step = sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2] +
                    xi[3] * xi[3] + xi[4] * xi[4] + xi[5] * xi[5]);
        memcpy(R, Rb, sizeof R);
        memcpy(t, tb, sizeof t);
        se3_left_update(R, t, xi);
    }
    float *po = c->pose + (size_t)s * BM_LIDAR_POSE_STRIDE;
    double rms = best.used > 0u ? sqrt(best.e2 / (double)best.used) : 0.0;
    if (!write_pose_f32(Rb, tb, po) || !f64_fits_f32(best.cost) ||
        !f64_fits_f32(rms)) {
        acc->flags |= LIDAR_ST_RANGE;
        return;
    }
    if (c->diag) {
        float *dg = c->diag + (size_t)s * 4u;
        dg[0] = (float)best.cost;
        dg[1] = (float)rms;
        dg[2] = (float)iters;
        dg[3] = (float)accepted;
    }
    if (c->want_met) {
        for (uint32_t k = 0u; k < BM_LIDAR_POSE_STRIDE; k++) acc_value(acc, po[k]);
    }
    acc->tot += best.cost;
    if (rms > acc->aux) acc->aux = rms;
    if (iters > acc->it) acc->it = iters;
}

LIDAR_HIDDEN bm_status bm_lidar_cpu_gicp_range(
    const float *src, const float *tgt, const float *cov_a, const float *cov_b,
    const float *init, float *pose, float *diag, const bm_lidar_gicp_params *p,
    uint32_t s0, uint32_t s1, bm_lidar_met *met)
{
    if (met) memset(met, 0, sizeof *met);
    if (s1 <= s0) return BM_OK;
    reg_ctx c;
    memset(&c, 0, sizeof c);
    c.pts = src;
    c.tgt = tgt;
    c.cov_a = cov_a;
    c.cov_b = cov_b;
    c.init = init;
    c.pose = pose;
    c.diag = diag;
    c.p = p;
    c.want_met = met != NULL;
    lidar_acc a;
    uint32_t fl = lidar_run_items(gicp_validate_item, &c, s0, s1, p->threads,
                                  0u, &a);
    if (fl != 0u) return flags_to_status(fl);
    fl = lidar_run_items(gicp_solve_item, &c, s0, s1, p->threads, 0u, &a);
    if (fl != 0u) return flags_to_status(fl);
    acc_to_met(&a, met);
    return BM_OK;
}

bm_status bm_cpu_lidar_gicp_f32(const float *src_in, const float *tgt_in,
                                const float *cov_src_in,
                                const float *cov_tgt_in, const float *init_in,
                                float *pose_out, float *diag_out,
                                const bm_lidar_gicp_params *params,
                                bm_lidar_info *info)
{
    bm_status st = bm_lidar_gicp_check_struct(params);
    if (st != BM_OK) return st;
    if (src_in == NULL || tgt_in == NULL || pose_out == NULL) return BM_ERR_ARG;
    const size_t ns = params->n_scans, np = params->n_pairs;
    lidar_ptr_range ins[5] = {
        {src_in, ns * np * 16u},
        {tgt_in, ns * np * 16u},
        {cov_src_in, cov_src_in ? ns * np * 24u : 0u},
        {cov_tgt_in, cov_tgt_in ? ns * np * 24u : 0u},
        {init_in, init_in ? ns * 24u : 0u},
    };
    lidar_ptr_range outs[2] = {
        {pose_out, ns * BM_LIDAR_POSE_STRIDE * 4u},
        {diag_out, diag_out ? ns * 16u : 0u},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 5u)) return BM_ERR_ARG;
    st = bm_lidar_gicp_check_vals(params);
    if (st != BM_OK) return st;
    bm_lidar_met m;
    st = bm_lidar_cpu_gicp_range(src_in, tgt_in, cov_src_in, cov_tgt_in,
                                 init_in, pose_out, diag_out, params, 0u,
                                 params->n_scans, info ? &m : NULL);
    if (st != BM_OK) return st;
    if (info) met_to_info(&m, ns * BM_LIDAR_POSE_STRIDE, params->n_scans, info);
    return BM_OK;
}

// ===========================================================================
// PILLAR 5: PointPillars BEV Scatter-Encode (index-ordered pillar cap)
// ===========================================================================

typedef struct pillar_ctx {
    const float *pts;
    const float *wf; // folded [C][9]
    const float *bf; // folded [C]
    float *bev, *feat;
    uint32_t *count;
    const bm_lidar_pillar_params *p;
    int want_met;
} pillar_ctx;

LIDAR_HIDDEN void bm_lidar_pillar_fold(const float *weight, const float *bn,
                                       const bm_lidar_pillar_params *p,
                                       float *wf, float *bf)
{
    const float eps = p->bn_eps == 0.0f ? 1.0e-3f : p->bn_eps;
    for (uint32_t c = 0u; c < p->n_channels; c++) {
        const float *b = bn + (size_t)c * BM_LIDAR_PILLAR_BN_STRIDE;
        float s = b[1] / sqrtf(b[4] + eps);
        for (uint32_t j = 0u; j < BM_LIDAR_PILLAR_FEATS; j++) {
            wf[c * 9u + j] = weight[c * 9u + j] * s;
        }
        bf[c] = fmaf(b[0] - b[3], s, b[2]);
    }
}

// Pillar cell of a point, or LIDAR_DROP outside the grid or z band.
static inline uint32_t pillar_cell(const bm_lidar_pillar_params *p,
                                   const float *q)
{
    if (!(q[2] >= p->z_min && q[2] <= p->z_max)) return LIDAR_DROP;
    float fx = (q[0] - p->x_min) / p->pillar_size;
    float fy = (q[1] - p->y_min) / p->pillar_size;
    if (!(fx >= 0.0f && fx < (float)p->grid_w && fy >= 0.0f &&
          fy < (float)p->grid_h)) {
        return LIDAR_DROP;
    }
    uint32_t cx = (uint32_t)fx, cy = (uint32_t)fy;
    if (cx >= p->grid_w) cx = p->grid_w - 1u;
    if (cy >= p->grid_h) cy = p->grid_h - 1u;
    return cy * p->grid_w + cx;
}

static void pillar_validate_item(void *vctx, uint32_t s, void *scr,
                                 lidar_acc *acc)
{
    (void)scr;
    pillar_ctx *c = (pillar_ctx *)vctx;
    const size_t n4 = (size_t)c->p->n_points * 4u;
    if (!all_finite_f32(c->pts + (size_t)s * n4, n4)) {
        acc->flags |= LIDAR_ST_NONFINITE;
    }
}

static void pillar_scan_item(void *vctx, uint32_t s, void *scr, lidar_acc *acc)
{
    pillar_ctx *c = (pillar_ctx *)vctx;
    const bm_lidar_pillar_params *p = c->p;
    const uint32_t N = p->n_points, C = p->n_channels;
    const uint32_t HW = p->grid_w * p->grid_h, cap = p->max_per_pillar;
    uint32_t *cnt = (uint32_t *)scr;
    float *sums = (float *)(cnt + HW);
    uint32_t *pid = (uint32_t *)(sums + (size_t)HW * 3u);
    memset(cnt, 0, (size_t)HW * 4u);
    memset(sums, 0, (size_t)HW * 12u);
    const float *P = c->pts + (size_t)s * N * 4u;
    uint32_t dropped = 0u, kept = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        const float *q = P + (size_t)i * 4u;
        uint32_t cell = pillar_cell(p, q);
        pid[i] = LIDAR_DROP;
        if (cell == LIDAR_DROP) {
            dropped++;
            continue;
        }
        uint32_t r = cnt[cell]++;
        if (r >= cap) {
            dropped++;
            continue;
        }
        sums[cell * 3u + 0u] = sums[cell * 3u + 0u] + q[0];
        sums[cell * 3u + 1u] = sums[cell * 3u + 1u] + q[1];
        sums[cell * 3u + 2u] = sums[cell * 3u + 2u] + q[2];
        pid[i] = cell;
        kept++;
    }
    float *bev = c->bev + (size_t)s * C * HW;
    memset(bev, 0, (size_t)C * HW * 4u);
    float *feat = c->feat ? c->feat + (size_t)s * N * 9u : NULL;
    if (feat) memset(feat, 0, (size_t)N * 36u);
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t cell = pid[i];
        if (cell == LIDAR_DROP) continue;
        const float *q = P + (size_t)i * 4u;
        uint32_t nk = cnt[cell] < cap ? cnt[cell] : cap;
        float nf = (float)nk;
        float cxm = sums[cell * 3u + 0u] / nf;
        float cym = sums[cell * 3u + 1u] / nf;
        float czm = sums[cell * 3u + 2u] / nf;
        float xp = fmaf((float)(cell % p->grid_w) + 0.5f, p->pillar_size,
                        p->x_min);
        float yp = fmaf((float)(cell / p->grid_w) + 0.5f, p->pillar_size,
                        p->y_min);
        float f[9] = {q[0], q[1], q[2], q[3], q[0] - cxm, q[1] - cym,
                      q[2] - czm, q[0] - xp, q[1] - yp};
        if (feat) memcpy(feat + (size_t)i * 9u, f, sizeof f);
        for (uint32_t ch = 0u; ch < C; ch++) {
            const float *w = c->wf + (size_t)ch * 9u;
            float v = c->bf[ch];
            for (uint32_t j = 0u; j < 9u; j++) v = fmaf(w[j], f[j], v);
            if (!isfinite(v)) {
                acc->flags |= LIDAR_ST_RANGE;
                return;
            }
            v = v > 0.0f ? v : 0.0f;
            float *o = bev + (size_t)ch * HW + cell;
            if (v > *o) *o = v;
        }
    }
    uint32_t mx = 0u;
    uint32_t *co = c->count ? c->count + (size_t)s * HW : NULL;
    for (uint32_t h = 0u; h < HW; h++) {
        uint32_t nk = cnt[h] < cap ? cnt[h] : cap;
        if (nk > mx) mx = nk;
        if (co) co[h] = nk;
    }
    if (c->want_met) {
        for (size_t k = 0u; k < (size_t)C * HW; k++) {
            float v = bev[k];
            if (v != 0.0f) acc_value(acc, v);
        }
    }
    acc->tot += (double)kept;
    if ((double)mx > acc->aux) acc->aux = (double)mx;
    acc->cnt += dropped;
}

LIDAR_HIDDEN bm_status bm_lidar_cpu_pillar_range(
    const float *points, const float *wf, const float *bf, float *bev,
    uint32_t *count, float *feat, const bm_lidar_pillar_params *p, uint32_t s0,
    uint32_t s1, bm_lidar_met *met)
{
    if (met) memset(met, 0, sizeof *met);
    if (s1 <= s0) return BM_OK;
    pillar_ctx c;
    memset(&c, 0, sizeof c);
    c.pts = points;
    c.wf = wf;
    c.bf = bf;
    c.bev = bev;
    c.count = count;
    c.feat = feat;
    c.p = p;
    c.want_met = met != NULL;
    lidar_acc a;
    uint32_t fl = lidar_run_items(pillar_validate_item, &c, s0, s1, p->threads,
                                  0u, &a);
    if (fl != 0u) return flags_to_status(fl);
    const size_t HW = (size_t)p->grid_w * p->grid_h;
    size_t scr = HW * 16u + (size_t)p->n_points * 4u;
    uint32_t nt = resolve_threads(p->threads, s1 - s0);
    if ((uint64_t)scr * nt > LIDAR_MAX_RAM_BYTES) return BM_ERR_MEMORY;
    fl = lidar_run_items(pillar_scan_item, &c, s0, s1, p->threads, scr, &a);
    if (fl != 0u) return flags_to_status(fl);
    acc_to_met(&a, met);
    return BM_OK;
}

// Folded weights must be finite; BatchNorm variances must keep var + eps >=
// FLT_MIN.
LIDAR_HIDDEN bm_status bm_lidar_pillar_check_weights(
    const float *weight, const float *bn, const bm_lidar_pillar_params *p)
{
    const size_t C = p->n_channels;
    if (!all_finite_f32(weight, C * 9u) ||
        !all_finite_f32(bn, C * BM_LIDAR_PILLAR_BN_STRIDE)) {
        return BM_ERR_NONFINITE;
    }
    const float eps = p->bn_eps == 0.0f ? 1.0e-3f : p->bn_eps;
    for (size_t c = 0u; c < C; c++) {
        float v = bn[c * BM_LIDAR_PILLAR_BN_STRIDE + 4u];
        if (v < 0.0f || !(v + eps >= FLT_MIN)) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cpu_lidar_pillar_f32(const float *points_in,
                                  const float *weight_in, const float *bn_in,
                                  float *bev_out, uint32_t *count_out,
                                  float *feat_out,
                                  const bm_lidar_pillar_params *params,
                                  bm_lidar_info *info)
{
    bm_status st = bm_lidar_pillar_check_struct(params);
    if (st != BM_OK) return st;
    if (points_in == NULL || weight_in == NULL || bn_in == NULL ||
        bev_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ns = params->n_scans, np = params->n_points;
    const size_t C = params->n_channels;
    const size_t HW = (size_t)params->grid_w * params->grid_h;
    lidar_ptr_range ins[3] = {
        {points_in, ns * np * 16u},
        {weight_in, C * 36u},
        {bn_in, C * BM_LIDAR_PILLAR_BN_STRIDE * 4u},
    };
    lidar_ptr_range outs[3] = {
        {bev_out, ns * C * HW * 4u},
        {count_out, count_out ? ns * HW * 4u : 0u},
        {feat_out, feat_out ? ns * np * 36u : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;
    st = bm_lidar_pillar_check_vals(params);
    if (st != BM_OK) return st;
    st = bm_lidar_pillar_check_weights(weight_in, bn_in, params);
    if (st == BM_ERR_RANGE) {
        if (!all_finite_f32(points_in, ns * np * 4u)) return BM_ERR_NONFINITE;
        return st;
    }
    if (st != BM_OK) return st;
    float *wf = (float *)malloc(C * 10u * sizeof(float));
    if (wf == NULL) return BM_ERR_MEMORY;
    bm_lidar_pillar_fold(weight_in, bn_in, params, wf, wf + C * 9u);
    bm_lidar_met m;
    st = bm_lidar_cpu_pillar_range(points_in, wf, wf + C * 9u, bev_out,
                                   count_out, feat_out, params, 0u,
                                   params->n_scans, info ? &m : NULL);
    free(wf);
    if (st != BM_OK) return st;
    if (info) met_to_info(&m, ns * C * HW, params->n_scans, info);
    return BM_OK;
}

// ===========================================================================
// PILLAR 6: Full-Waveform Multi-Echo Gaussian Levenberg-Marquardt
// ===========================================================================

#define WAVE_NP_MAX (1u + 3u * BM_LIDAR_WAVE_MAX_ECHOES)

typedef struct wave_ctx {
    const float *wave, *init;
    float *out, *diag;
    const bm_lidar_waveform_params *p;
    int want_met;
} wave_ctx;

// Fills cols[c * S + t] with d model / d theta_c (when jac) and
// cols[np * S + t] with the residual model - y; returns sum r^2.
static double wave_eval(const float *y, uint32_t S, uint32_t K,
                        const float *th, float *cols, int jac)
{
    const uint32_t np = 1u + 3u * K;
    float *res = cols + (size_t)np * S;
    const float32x4_t lim = vdupq_n_f32(200.0f);
    const float32x4_t mhalf = vdupq_n_f32(-0.5f);
    const uint32_t Sv = S & ~3u;
    for (uint32_t t = 0u; t < Sv; t += 4u) {
        const float tv_a[4] = {(float)t, (float)(t + 1u), (float)(t + 2u),
                               (float)(t + 3u)};
        float32x4_t tv = vld1q_f32(tv_a);
        float32x4_t m = vdupq_n_f32(th[0]);
        if (jac) vst1q_f32(cols + t, vdupq_n_f32(1.0f));
        for (uint32_t k = 0u; k < K; k++) {
            float32x4_t A = vdupq_n_f32(th[1u + 3u * k]);
            float32x4_t mu = vdupq_n_f32(th[2u + 3u * k]);
            float32x4_t sg = vdupq_n_f32(th[3u + 3u * k]);
            float32x4_t u = vdivq_f32(vsubq_f32(tv, mu), sg);
            float32x4_t q = vmulq_f32(u, u);
            float32x4_t e = neon_exp_f32(vmulq_f32(mhalf, q));
            e = vbslq_f32(vcgtq_f32(q, lim), vdupq_n_f32(0.0f), e);
            float32x4_t ae = vmulq_f32(A, e);
            m = vfmaq_f32(m, A, e);
            if (jac) {
                vst1q_f32(cols + (size_t)(1u + 3u * k) * S + t, e);
                vst1q_f32(cols + (size_t)(2u + 3u * k) * S + t,
                          vdivq_f32(vmulq_f32(ae, u), sg));
                vst1q_f32(cols + (size_t)(3u + 3u * k) * S + t,
                          vdivq_f32(vmulq_f32(ae, q), sg));
            }
        }
        vst1q_f32(res + t, vsubq_f32(m, vld1q_f32(y + t)));
    }
    for (uint32_t t = Sv; t < S; t++) {
        float tf = (float)t;
        float m = th[0];
        if (jac) cols[t] = 1.0f;
        for (uint32_t k = 0u; k < K; k++) {
            float A = th[1u + 3u * k], mu = th[2u + 3u * k],
                  sg = th[3u + 3u * k];
            float u = (tf - mu) / sg;
            float q = u * u;
            float e = q > 200.0f ? 0.0f : expf(-0.5f * q);
            float ae = A * e;
            m = fmaf(A, e, m);
            if (jac) {
                cols[(size_t)(1u + 3u * k) * S + t] = e;
                cols[(size_t)(2u + 3u * k) * S + t] = (ae * u) / sg;
                cols[(size_t)(3u + 3u * k) * S + t] = (ae * q) / sg;
            }
        }
        res[t] = m - y[t];
    }
    double cost = 0.0;
    float32x4_t ca = vdupq_n_f32(0.0f);
    for (uint32_t t = 0u; t < Sv; t += 4u) {
        float32x4_t r = vld1q_f32(res + t);
        ca = vfmaq_f32(ca, r, r);
    }
    cost = (double)vaddvq_f32(ca);
    for (uint32_t t = Sv; t < S; t++) cost += (double)res[t] * (double)res[t];
    return cost;
}

static inline double dot_f32(const float *a, const float *b, uint32_t n)
{
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    double s = (double)vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) s += (double)a[i] * (double)b[i];
    return s;
}

static int wave_valid(const float *th, uint32_t K, float sig_min)
{
    if (!isfinite(th[0])) return 0;
    for (uint32_t k = 0u; k < K; k++) {
        float A = th[1u + 3u * k], mu = th[2u + 3u * k], sg = th[3u + 3u * k];
        if (!isfinite(A) || !isfinite(mu) || !isfinite(sg)) return 0;
        if (!(A > 0.0f) || !(sg >= sig_min)) return 0;
    }
    return 1;
}

static inline float wave_smooth(const float *y, uint32_t S, uint32_t t)
{
    uint32_t a = t > 0u ? t - 1u : 0u, c = t + 1u < S ? t + 1u : S - 1u;
    return 0.25f * y[a] + 0.5f * y[t] + 0.25f * y[c];
}

// Baseline from the window ends, then echoes at the largest untaken local
// maxima of the [1 2 1]/4-smoothed pulse (residual argmax once maxima run
// out), each with width sig0 and its residual height.
static void wave_init(const float *y, uint32_t S, uint32_t K, float sig0,
                      float *res, float *th)
{
    float h = 0.25f * y[0] + 0.25f * y[1] + 0.25f * y[2] + 0.25f * y[3];
    float tl = 0.25f * y[S - 4u] + 0.25f * y[S - 3u] + 0.25f * y[S - 2u] +
               0.25f * y[S - 1u];
    float b = h < tl ? h : tl;
    th[0] = b;
    for (uint32_t t = 0u; t < S; t++) res[t] = y[t] - b;
    for (uint32_t k = 0u; k < K; k++) {
        uint32_t bi = UINT32_MAX;
        float bv = -INFINITY;
        for (uint32_t t = 1u; t + 1u < S; t++) {
            float sm = wave_smooth(y, S, t);
            if (!(sm > wave_smooth(y, S, t - 1u) && sm >= wave_smooth(y, S, t + 1u))) {
                continue;
            }
            int taken = 0;
            for (uint32_t q = 0u; q < k; q++) taken |= th[2u + 3u * q] == (float)t;
            if (taken) continue;
            float cv = sm - b;
            if (cv > bv) {
                bv = cv;
                bi = t;
            }
        }
        if (bi == UINT32_MAX) {
            bi = 0u;
            bv = res[0];
            for (uint32_t t = 1u; t < S; t++) {
                if (res[t] > bv) {
                    bv = res[t];
                    bi = t;
                }
            }
        }
        float A = res[bi] > 1.0e-6f ? res[bi] : 1.0e-6f;
        float mu = (float)bi;
        th[1u + 3u * k] = A;
        th[2u + 3u * k] = mu;
        th[3u + 3u * k] = sig0;
        for (uint32_t t = 0u; t < S; t++) {
            float u = ((float)t - mu) / sig0;
            float q = u * u;
            float e = q > 200.0f ? 0.0f : expf(-0.5f * q);
            res[t] = fmaf(-A, e, res[t]);
        }
    }
}

static void wave_validate_item(void *vctx, uint32_t i, void *scr,
                               lidar_acc *acc)
{
    (void)scr;
    wave_ctx *c = (wave_ctx *)vctx;
    const bm_lidar_waveform_params *p = c->p;
    if (!all_finite_f32(c->wave + (size_t)i * p->n_samples, p->n_samples)) {
        acc->flags |= LIDAR_ST_NONFINITE;
        return;
    }
    if (c->init) {
        const uint32_t np = 1u + 3u * p->n_echoes;
        const float *th = c->init + (size_t)i * np;
        if (!all_finite_f32(th, np)) {
            acc->flags |= LIDAR_ST_NONFINITE;
            return;
        }
        for (uint32_t k = 0u; k < p->n_echoes; k++) {
            if (!(th[1u + 3u * k] > 0.0f) || !(th[3u + 3u * k] > 0.0f)) {
                acc->flags |= LIDAR_ST_RANGE;
            }
        }
    }
}

static void wave_solve_item(void *vctx, uint32_t i, void *scr, lidar_acc *acc)
{
    wave_ctx *c = (wave_ctx *)vctx;
    const bm_lidar_waveform_params *p = c->p;
    const uint32_t S = p->n_samples, K = p->n_echoes, np = 1u + 3u * K;
    const float sig_min = p->sigma_min == 0.0f ? 0.25f : p->sigma_min;
    const float sig0 = p->sigma_init == 0.0f ? 2.0f : p->sigma_init;
    double lam = p->lambda0 == 0.0f ? 1.0e-3 : (double)p->lambda0;
    const float *y = c->wave + (size_t)i * S;
    float *cols = (float *)scr;
    double *Hb =
        (double *)(void *)(cols + (((size_t)(np + 1u) * S + 7u) & ~(size_t)7u));
    double *gb = Hb + WAVE_NP_MAX * WAVE_NP_MAX;
    double *work = gb + WAVE_NP_MAX;
    float tb[WAVE_NP_MAX], tt[WAVE_NP_MAX];
    memset(tb, 0, sizeof tb);
    memset(tt, 0, sizeof tt);
    if (c->init) {
        memcpy(tt, c->init + (size_t)i * np, np * sizeof(float));
        for (uint32_t k = 0u; k < K; k++) {
            if (tt[3u + 3u * k] < sig_min) tt[3u + 3u * k] = sig_min;
        }
    } else {
        wave_init(y, S, K, sig0, cols, tt);
    }
    double cost_b = INFINITY;
    int have = 0, conv = 0;
    uint32_t iters = 0u;
    for (uint32_t it = 0u; it < p->n_iters; it++) {
        iters = it + 1u;
        double cost = INFINITY;
        int ok = wave_valid(tt, K, sig_min);
        if (ok) cost = wave_eval(y, S, K, tt, cols, 1);
        if (ok && isfinite(cost) && (!have || cost <= cost_b)) {
            double prev = cost_b;
            cost_b = cost;
            memcpy(tb, tt, sizeof tb);
            const float *res = cols + (size_t)np * S;
            for (uint32_t a = 0u; a < np; a++) {
                const float *ca = cols + (size_t)a * S;
                for (uint32_t b = a; b < np; b++) {
                    double v = dot_f32(ca, cols + (size_t)b * S, S);
                    Hb[a * np + b] = v;
                    Hb[b * np + a] = v;
                }
                gb[a] = dot_f32(ca, res, S);
            }
            lam = lam / 3.0 > 1.0e-12 ? lam / 3.0 : 1.0e-12;
            if (have && p->tol > 0.0f &&
                (cost_b == 0.0 || (prev - cost_b) < (double)p->tol * prev)) {
                conv = 1;
                have = 1;
                break;
            }
            have = 1;
        } else {
            lam = lam * 4.0 < 1.0e12 ? lam * 4.0 : 1.0e12;
        }
        if (it + 1u == p->n_iters || !have) break;
        double dx[WAVE_NP_MAX];
        memset(dx, 0, sizeof dx);
        if (!chol_solve_damped(Hb, gb, lam, np, dx, work)) break;
        for (uint32_t a = 0u; a < np; a++) tt[a] = (float)((double)tb[a] + dx[a]);
    }
    if (!have) {
        acc->flags |= LIDAR_ST_RANGE;
        return;
    }
    for (uint32_t a = 1u; a < K; a++) {
        for (uint32_t b = a; b > 0u; b--) {
            float *e1 = tb + 1u + 3u * (b - 1u), *e2 = tb + 1u + 3u * b;
            if (e2[1] < e1[1]) {
                float tmp[3] = {e1[0], e1[1], e1[2]};
                memcpy(e1, e2, sizeof tmp);
                memcpy(e2, tmp, sizeof tmp);
            }
        }
    }
    float *o = c->out + (size_t)i * np;
    double area = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        area += (double)tb[1u + 3u * k] * (double)tb[3u + 3u * k] * LIDAR_SQRT_2PI;
    }
    double rms = sqrt(cost_b / (double)S);
    if (!f64_fits_f32(area) || !f64_fits_f32(rms)) {
        acc->flags |= LIDAR_ST_RANGE;
        return;
    }
    memcpy(o, tb, np * sizeof(float));
    if (c->diag) {
        double darea = 0.0;
        for (uint32_t t = 0u; t < S; t++) darea += (double)y[t] - (double)tb[0];
        if (!f64_fits_f32(darea)) {
            acc->flags |= LIDAR_ST_RANGE;
            return;
        }
        float *dg = c->diag + (size_t)i * 4u;
        dg[0] = (float)rms;
        dg[1] = (float)iters;
        dg[2] = (float)area;
        dg[3] = (float)darea;
    }
    if (c->want_met) {
        for (uint32_t a = 0u; a < np; a++) acc_value(acc, o[a]);
    }
    acc->tot += area;
    if (rms > acc->aux) acc->aux = rms;
    if (iters > acc->it) acc->it = iters;
    if (conv) acc->cnt++;
}

static size_t wave_scratch_bytes(const bm_lidar_waveform_params *p)
{
    const size_t np = 1u + 3u * p->n_echoes;
    return ((np + 1u) * p->n_samples + 8u) * sizeof(float) +
           (WAVE_NP_MAX * WAVE_NP_MAX * 2u + WAVE_NP_MAX) * sizeof(double) +
           64u;
}

LIDAR_HIDDEN bm_status bm_lidar_cpu_waveform_range(
    const float *wave, const float *init, float *out, float *diag,
    const bm_lidar_waveform_params *p, uint32_t i0, uint32_t i1,
    bm_lidar_met *met)
{
    if (met) memset(met, 0, sizeof *met);
    if (i1 <= i0) return BM_OK;
    wave_ctx c;
    memset(&c, 0, sizeof c);
    c.wave = wave;
    c.init = init;
    c.out = out;
    c.diag = diag;
    c.p = p;
    c.want_met = met != NULL;
    lidar_acc a;
    uint32_t fl = lidar_run_items(wave_validate_item, &c, i0, i1, p->threads,
                                  0u, &a);
    if (fl != 0u) return flags_to_status(fl);
    fl = lidar_run_items(wave_solve_item, &c, i0, i1, p->threads,
                         wave_scratch_bytes(p), &a);
    if (fl != 0u) return flags_to_status(fl);
    acc_to_met(&a, met);
    return BM_OK;
}

bm_status bm_cpu_lidar_waveform_f32(const float *wave_in, const float *init_in,
                                    float *params_out, float *diag_out,
                                    const bm_lidar_waveform_params *params,
                                    bm_lidar_info *info)
{
    bm_status st = bm_lidar_waveform_check_struct(params);
    if (st != BM_OK) return st;
    if (wave_in == NULL || params_out == NULL) return BM_ERR_ARG;
    const size_t n = params->n_pulses, S = params->n_samples;
    const size_t np = 1u + 3u * params->n_echoes;
    lidar_ptr_range ins[2] = {
        {wave_in, n * S * 4u},
        {init_in, init_in ? n * np * 4u : 0u},
    };
    lidar_ptr_range outs[2] = {
        {params_out, n * np * 4u},
        {diag_out, diag_out ? n * 16u : 0u},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;
    st = bm_lidar_waveform_check_vals(params);
    if (st != BM_OK) return st;
    bm_lidar_met m;
    st = bm_lidar_cpu_waveform_range(wave_in, init_in, params_out, diag_out,
                                     params, 0u, params->n_pulses,
                                     info ? &m : NULL);
    if (st != BM_OK) return st;
    if (info) met_to_info(&m, n * np, params->n_pulses, info);
    return BM_OK;
}

bm_status bm_cpu_lidar_waveform_eval_f32(const float *params_in,
                                         uint32_t n_samples, uint32_t n_echoes,
                                         float *model_out, float *jac_out)
{
    if (params_in == NULL || model_out == NULL || n_samples == 0u ||
        n_samples > BM_LIDAR_WAVE_MAX_SAMPLES || n_echoes == 0u ||
        n_echoes > BM_LIDAR_WAVE_MAX_ECHOES) {
        return BM_ERR_ARG;
    }
    const uint32_t np = 1u + 3u * n_echoes;
    if (!all_finite_f32(params_in, np)) return BM_ERR_NONFINITE;
    for (uint32_t k = 0u; k < n_echoes; k++) {
        if (!(params_in[3u + 3u * k] >= FLT_MIN)) return BM_ERR_RANGE;
    }
    for (uint32_t t = 0u; t < n_samples; t++) {
        float tf = (float)t;
        float m = params_in[0];
        if (jac_out) jac_out[(size_t)t * np] = 1.0f;
        for (uint32_t k = 0u; k < n_echoes; k++) {
            float A = params_in[1u + 3u * k], mu = params_in[2u + 3u * k],
                  sg = params_in[3u + 3u * k];
            float u = (tf - mu) / sg;
            float q = u * u;
            float e = q > 200.0f ? 0.0f : expf(-0.5f * q);
            float ae = A * e;
            m = fmaf(A, e, m);
            if (jac_out) {
                float *jr = jac_out + (size_t)t * np;
                jr[1u + 3u * k] = e;
                jr[2u + 3u * k] = (ae * u) / sg;
                jr[3u + 3u * k] = (ae * q) / sg;
            }
        }
        if (!isfinite(m)) return BM_ERR_RANGE;
        model_out[t] = m;
    }
    return BM_OK;
}
