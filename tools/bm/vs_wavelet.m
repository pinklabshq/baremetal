// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/wavelet.h>

#define WAVVS_CPU_THREADS 10u
#define WAVVS_TRIAL_SAMPLES 3
#define WAVVS_TRIAL_WARM_NS 15000000ull
#define WAVVS_SPIN_TIMEOUT_NS 60000000000ull
#define WAVVS_MAX_CANDS 5
#define WAVVS_MAX_RAM_BYTES (6ull << 30)

// Exact double-precision lifting constants (match wavelet.h / cpu_wavelet.c)
#define WD_CDF53_A (-0.5)
#define WD_CDF53_B (0.25)
#define WD_CDF97_A (-1.586134342059924)
#define WD_CDF97_B (-0.052980118572961)
#define WD_CDF97_G (0.882911075530934)
#define WD_CDF97_D (0.443506852043971)
#define WD_CDF97_KL (1.1496043988602418)
#define WD_CDF97_KH (0.8698644516247808)
#define WD_MAD_SCALE (0.6745)

#define WF_CDF53_A (-0.5f)
#define WF_CDF53_B (0.25f)
#define WF_CDF97_A (-1.586134342059924f)
#define WF_CDF97_B (-0.052980118572961f)
#define WF_CDF97_G (0.882911075530934f)
#define WF_CDF97_D (0.443506852043971f)
#define WF_CDF97_KL (1.1496043988602418f)
#define WF_CDF97_KH (0.8698644516247808f)
#define WF_MAD_SCALE (0.6745f)

typedef enum wavvs_kind {
    WVS_HETERO_1D = 0,
    WVS_GPU_2D = 1,
    WVS_HETERO_2D_BATCH = 2,
    WVS_HETERO_3D = 3,
    WVS_GPU_DENOISE = 4,
    WVS_GPU_CS_MRI = 5,
} wavvs_kind;

typedef enum wavvs_cand {
    WC_VDSP_GCD_10C = 0,
    WC_MPSG_L1 = 1,
    WC_MPSG_L0 = 2,
    WC_MPSG_EX_L1 = 3,
    WC_MPSG_EX_L0 = 4,
} wavvs_cand;

static id<MTLDevice> g_wvs_dev;
static id<MTLCommandQueue> g_wvs_q;
static id<MTLSharedEvent> g_wvs_ev;
static uint64_t g_wvs_sig;

static bm_status wvs_open_metal(char *message, size_t message_size)
{
    if (g_wvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_wvs_dev = dev;
    g_wvs_q = q;
    g_wvs_ev = ev;
    return BM_OK;
}

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_f01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static inline double rng_sym(uint64_t *s, double mag)
{
    return (2.0 * rng_f01(s) - 1.0) * mag;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_wvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    uint64_t sig = ++g_wvs_sig;
    [mcb encodeSignalEvent:g_wvs_ev value:sig];
    [mcb commit];
    uint64_t t0 = bm_cpu_now_ns();
    while (g_wvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > WAVVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static void check_vec_strict(const float *got, const double *ref, size_t n,
                             double tol_rel, double tol_abs, int *pass_out,
                             double *rel_out, double *mabs_out)
{
    double num = 0.0, den = 0.0, ma = 0.0, mref = 0.0;
    int nf = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            nf = 1;
            break;
        }
        double d = (double)got[i] - ref[i];
        double ad = fabs(d);
        double ar = fabs(ref[i]);
        if (ad > ma) ma = ad;
        if (ar > mref) mref = ar;
        num += d * d;
        den += ref[i] * ref[i];
    }
    double rl = nf ? INFINITY : (sqrt(num) / (sqrt(den) + 1e-12));
    if (nf) ma = INFINITY;
    *rel_out = rl;
    *mabs_out = ma;
    *pass_out = (!nf && rl < tol_rel && ma < tol_abs + tol_rel * mref);
}

// ---------------------------------------------------------------------------
// Pure-double Independent Reference Helpers (Parallel + Atomic ref_oom)
// ---------------------------------------------------------------------------

static void d_lift1d_fwd_sym(double *x, double *tmp, uint32_t n, int is_cdf97)
{
    if (n < 2u) return;
    const uint32_t nL = (n + 1u) / 2u, nH = n / 2u;
    double *s = tmp;
    double *d = tmp + nL;
    for (uint32_t k = 0u; k < nH; k++) {
        s[k] = x[2u * k];
        d[k] = x[2u * k + 1u];
    }
    if (nL > nH) s[nH] = x[2u * nH];
    const double a = is_cdf97 ? WD_CDF97_A : WD_CDF53_A;
    const double b = is_cdf97 ? WD_CDF97_B : WD_CDF53_B;
    for (uint32_t k = 0u; k < nH; k++) {
        double sr = (k + 1u < nL) ? s[k + 1u] : s[nL - 1u];
        d[k] += a * (s[k] + sr);
    }
    for (uint32_t k = 0u; k < nL; k++) {
        double dl = (k > 0u) ? d[k - 1u] : d[0u];
        double dr = (k < nH) ? d[k] : d[nH - 1u];
        s[k] += b * (dl + dr);
    }
    if (is_cdf97) {
        for (uint32_t k = 0u; k < nH; k++) {
            double sr = (k + 1u < nL) ? s[k + 1u] : s[nL - 1u];
            d[k] += WD_CDF97_G * (s[k] + sr);
        }
        for (uint32_t k = 0u; k < nL; k++) {
            double dl = (k > 0u) ? d[k - 1u] : d[0u];
            double dr = (k < nH) ? d[k] : d[nH - 1u];
            s[k] = (s[k] + WD_CDF97_D * (dl + dr)) * WD_CDF97_KL;
        }
        for (uint32_t k = 0u; k < nH; k++) d[k] *= WD_CDF97_KH;
    }
    memcpy(x, tmp, (size_t)n * sizeof(double));
}

static void d_lift1d_inv_sym(double *x, double *tmp, uint32_t n, int is_cdf97)
{
    if (n < 2u) return;
    const uint32_t nL = (n + 1u) / 2u, nH = n / 2u;
    double *s = tmp;
    double *d = tmp + nL;
    memcpy(s, x, (size_t)n * sizeof(double));
    if (is_cdf97) {
        for (uint32_t k = 0u; k < nL; k++) s[k] *= WD_CDF97_KH;
        for (uint32_t k = 0u; k < nH; k++) d[k] *= WD_CDF97_KL;
        for (uint32_t k = 0u; k < nL; k++) {
            double dl = (k > 0u) ? d[k - 1u] : d[0u];
            double dr = (k < nH) ? d[k] : d[nH - 1u];
            s[k] -= WD_CDF97_D * (dl + dr);
        }
        for (uint32_t k = 0u; k < nH; k++) {
            double sr = (k + 1u < nL) ? s[k + 1u] : s[nL - 1u];
            d[k] -= WD_CDF97_G * (s[k] + sr);
        }
    }
    const double a = is_cdf97 ? WD_CDF97_A : WD_CDF53_A;
    const double b = is_cdf97 ? WD_CDF97_B : WD_CDF53_B;
    for (uint32_t k = 0u; k < nL; k++) {
        double dl = (k > 0u) ? d[k - 1u] : d[0u];
        double dr = (k < nH) ? d[k] : d[nH - 1u];
        s[k] -= b * (dl + dr);
    }
    for (uint32_t k = 0u; k < nH; k++) {
        double sr = (k + 1u < nL) ? s[k + 1u] : s[nL - 1u];
        d[k] -= a * (s[k] + sr);
    }
    for (uint32_t k = 0u; k < nH; k++) {
        x[2u * k] = s[k];
        x[2u * k + 1u] = d[k];
    }
    if (nL > nH) x[2u * nH] = s[nH];
}

static int ref_dwt1d_parallel(const float *in, double *out, uint32_t B,
                              uint32_t N, uint32_t levels, int is_cdf97)
{
    _Atomic int ref_oom = 0;
    _Atomic int *oom_p = &ref_oom;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / WAVVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / WAVVS_CPU_THREADS);
        if (b0 >= b1) return;
        double *tmp = (double *)malloc((size_t)N * sizeof(double));
        if (!tmp) {
            atomic_store(oom_p, 1);
            return;
        }
        for (uint32_t b = b0; b < b1; b++) {
            const float *src = in + (size_t)b * N;
            double *dst = out + (size_t)b * N;
            for (uint32_t i = 0u; i < N; i++) dst[i] = (double)src[i];
            uint32_t cur = N;
            for (uint32_t l = 0u; l < levels; l++) {
                d_lift1d_fwd_sym(dst, tmp, cur, is_cdf97);
                cur = (cur + 1u) / 2u;
            }
        }
        free(tmp);
    });
    return atomic_load(&ref_oom) == 0;
}

static int ref_dwt2d_plane_parallel(double *p, uint32_t H, uint32_t W,
                                    uint32_t levels, int is_cdf97)
{
    _Atomic int ref_oom = 0;
    _Atomic int *oom_p = &ref_oom;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    uint32_t ch = H, cw = W;
    for (uint32_t l = 0u; l < levels; l++) {
        uint32_t lh = ch, lw = cw;
        dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t r0 = (uint32_t)(((uint64_t)lh * tid) / WAVVS_CPU_THREADS);
            uint32_t r1 = (uint32_t)(((uint64_t)lh * (tid + 1u)) / WAVVS_CPU_THREADS);
            if (r0 >= r1) return;
            double *tmp = (double *)malloc((size_t)lw * sizeof(double));
            if (!tmp) { atomic_store(oom_p, 1); return; }
            for (uint32_t r = r0; r < r1; r++)
                d_lift1d_fwd_sym(p + (size_t)r * W, tmp, lw, is_cdf97);
            free(tmp);
        });
        if (atomic_load(&ref_oom)) return 0;
        dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t c0 = (uint32_t)(((uint64_t)lw * tid) / WAVVS_CPU_THREADS);
            uint32_t c1 = (uint32_t)(((uint64_t)lw * (tid + 1u)) / WAVVS_CPU_THREADS);
            if (c0 >= c1) return;
            double *col = (double *)malloc((size_t)lh * 2u * sizeof(double));
            if (!col) { atomic_store(oom_p, 1); return; }
            double *tmp = col + lh;
            for (uint32_t c = c0; c < c1; c++) {
                for (uint32_t r = 0u; r < lh; r++) col[r] = p[(size_t)r * W + c];
                d_lift1d_fwd_sym(col, tmp, lh, is_cdf97);
                for (uint32_t r = 0u; r < lh; r++) p[(size_t)r * W + c] = col[r];
            }
            free(col);
        });
        if (atomic_load(&ref_oom)) return 0;
        ch = (ch + 1u) / 2u;
        cw = (cw + 1u) / 2u;
    }
    return 1;
}

static int ref_idwt2d_plane_parallel(double *p, uint32_t H, uint32_t W,
                                     uint32_t levels, int is_cdf97)
{
    uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
    uint32_t ch = H, cw = W;
    for (uint32_t l = 0u; l < levels; l++) {
        hs[l] = ch; ws[l] = cw;
        ch = (ch + 1u) / 2u; cw = (cw + 1u) / 2u;
    }
    _Atomic int ref_oom = 0;
    _Atomic int *oom_p = &ref_oom;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint32_t step = 0u; step < levels; step++) {
        uint32_t l = levels - 1u - step;
        uint32_t lh = hs[l], lw = ws[l];
        dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t c0 = (uint32_t)(((uint64_t)lw * tid) / WAVVS_CPU_THREADS);
            uint32_t c1 = (uint32_t)(((uint64_t)lw * (tid + 1u)) / WAVVS_CPU_THREADS);
            if (c0 >= c1) return;
            double *col = (double *)malloc((size_t)lh * 2u * sizeof(double));
            if (!col) { atomic_store(oom_p, 1); return; }
            double *tmp = col + lh;
            for (uint32_t c = c0; c < c1; c++) {
                for (uint32_t r = 0u; r < lh; r++) col[r] = p[(size_t)r * W + c];
                d_lift1d_inv_sym(col, tmp, lh, is_cdf97);
                for (uint32_t r = 0u; r < lh; r++) p[(size_t)r * W + c] = col[r];
            }
            free(col);
        });
        if (atomic_load(&ref_oom)) return 0;
        dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t r0 = (uint32_t)(((uint64_t)lh * tid) / WAVVS_CPU_THREADS);
            uint32_t r1 = (uint32_t)(((uint64_t)lh * (tid + 1u)) / WAVVS_CPU_THREADS);
            if (r0 >= r1) return;
            double *tmp = (double *)malloc((size_t)lw * sizeof(double));
            if (!tmp) { atomic_store(oom_p, 1); return; }
            for (uint32_t r = r0; r < r1; r++)
                d_lift1d_inv_sym(p + (size_t)r * W, tmp, lw, is_cdf97);
            free(tmp);
        });
        if (atomic_load(&ref_oom)) return 0;
    }
    return 1;
}

static int ref_dwt2d_batch_parallel(const float *in, double *out, uint32_t B,
                                    uint32_t H, uint32_t W, uint32_t levels,
                                    int is_cdf97)
{
    const size_t HW = (size_t)H * W;
    if (B == 1u) {
        for (size_t i = 0u; i < HW; i++) out[i] = (double)in[i];
        return ref_dwt2d_plane_parallel(out, H, W, levels, is_cdf97);
    }
    _Atomic int ref_oom = 0;
    _Atomic int *oom_p = &ref_oom;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / WAVVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / WAVVS_CPU_THREADS);
        if (b0 >= b1) return;
        uint32_t mx = H > W ? H : W;
        double *buf = (double *)malloc((size_t)mx * 2u * sizeof(double));
        if (!buf) { atomic_store(oom_p, 1); return; }
        double *tmp = buf + mx;
        for (uint32_t b = b0; b < b1; b++) {
            const float *src = in + (size_t)b * HW;
            double *p = out + (size_t)b * HW;
            for (size_t i = 0u; i < HW; i++) p[i] = (double)src[i];
            uint32_t ch = H, cw = W;
            for (uint32_t l = 0u; l < levels; l++) {
                for (uint32_t r = 0u; r < ch; r++)
                    d_lift1d_fwd_sym(p + (size_t)r * W, tmp, cw, is_cdf97);
                for (uint32_t c = 0u; c < cw; c++) {
                    for (uint32_t r = 0u; r < ch; r++) buf[r] = p[(size_t)r * W + c];
                    d_lift1d_fwd_sym(buf, tmp, ch, is_cdf97);
                    for (uint32_t r = 0u; r < ch; r++) p[(size_t)r * W + c] = buf[r];
                }
                ch = (ch + 1u) / 2u;
                cw = (cw + 1u) / 2u;
            }
        }
        free(buf);
    });
    return atomic_load(&ref_oom) == 0;
}

static int ref_dwt3d_parallel(const float *in, double *out, uint32_t D,
                              uint32_t H, uint32_t W, uint32_t levels,
                              int is_cdf97)
{
    const size_t HW = (size_t)H * W;
    const size_t DHW = (size_t)D * HW;
    for (size_t i = 0u; i < DHW; i++) out[i] = (double)in[i];
    _Atomic int ref_oom = 0;
    _Atomic int *oom_p = &ref_oom;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    uint32_t cd = D, ch = H, cw = W;
    for (uint32_t l = 0u; l < levels; l++) {
        uint32_t ld = cd, lh = ch, lw = cw;
        // XY slices in parallel over z = 0..ld-1
        dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t z0 = (uint32_t)(((uint64_t)ld * tid) / WAVVS_CPU_THREADS);
            uint32_t z1 = (uint32_t)(((uint64_t)ld * (tid + 1u)) / WAVVS_CPU_THREADS);
            if (z0 >= z1) return;
            uint32_t mx = lh > lw ? lh : lw;
            double *buf = (double *)malloc((size_t)mx * 2u * sizeof(double));
            if (!buf) { atomic_store(oom_p, 1); return; }
            double *tmp = buf + mx;
            for (uint32_t z = z0; z < z1; z++) {
                double *p = out + (size_t)z * HW;
                for (uint32_t r = 0u; r < lh; r++)
                    d_lift1d_fwd_sym(p + (size_t)r * W, tmp, lw, is_cdf97);
                for (uint32_t c = 0u; c < lw; c++) {
                    for (uint32_t r = 0u; r < lh; r++) buf[r] = p[(size_t)r * W + c];
                    d_lift1d_fwd_sym(buf, tmp, lh, is_cdf97);
                    for (uint32_t r = 0u; r < lh; r++) p[(size_t)r * W + c] = buf[r];
                }
            }
            free(buf);
        });
        if (atomic_load(&ref_oom)) return 0;
        // Z pencils in parallel over y = 0..lh-1
        dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)lh * tid) / WAVVS_CPU_THREADS);
            uint32_t y1 = (uint32_t)(((uint64_t)lh * (tid + 1u)) / WAVVS_CPU_THREADS);
            if (y0 >= y1) return;
            double *col = (double *)malloc((size_t)ld * 2u * sizeof(double));
            if (!col) { atomic_store(oom_p, 1); return; }
            double *tmp = col + ld;
            for (uint32_t y = y0; y < y1; y++) {
                for (uint32_t x = 0u; x < lw; x++) {
                    for (uint32_t z = 0u; z < ld; z++)
                        col[z] = out[(size_t)z * HW + (size_t)y * W + x];
                    d_lift1d_fwd_sym(col, tmp, ld, is_cdf97);
                    for (uint32_t z = 0u; z < ld; z++)
                        out[(size_t)z * HW + (size_t)y * W + x] = col[z];
                }
            }
            free(col);
        });
        if (atomic_load(&ref_oom)) return 0;
        cd = (cd + 1u) / 2u;
        ch = (ch + 1u) / 2u;
        cw = (cw + 1u) / 2u;
    }
    return 1;
}

static int ref_denoise2d_parallel(const float *in, double *out, uint32_t H,
                                  uint32_t W, uint32_t levels)
{
    const size_t HW = (size_t)H * W;
    for (size_t i = 0u; i < HW; i++) out[i] = (double)in[i];
    if (!ref_dwt2d_plane_parallel(out, H, W, levels, 1)) return 0;
    // Exact MAD on HH1
    const uint32_t r0 = (H + 1u) / 2u, c0 = (W + 1u) / 2u;
    const uint32_t hh = H / 2u, hw = W / 2u;
    const size_t hn = (size_t)hh * hw;
    double *ab = (double *)malloc(hn * sizeof(double));
    if (!ab) return 0;
    size_t k = 0u;
    for (uint32_t r = 0u; r < hh; r++)
        for (uint32_t c = 0u; c < hw; c++)
            ab[k++] = fabs(out[(size_t)(r0 + r) * W + c0 + c]);
    qsort(ab, hn, sizeof(double), cmp_double);
    double med = 0.5 * (ab[(hn - 1u) / 2u] + ab[hn / 2u]);
    free(ab);
    double sigma = med / WD_MAD_SCALE;
    double thr = sigma * sqrt(2.0 * log((double)HW));
    // Soft-threshold all detail coeffs, leave LL_levels untouched
    uint32_t ll_h = H, ll_w = W;
    for (uint32_t l = 0u; l < levels; l++) {
        ll_h = (ll_h + 1u) / 2u;
        ll_w = (ll_w + 1u) / 2u;
    }
    for (uint32_t r = 0u; r < H; r++) {
        for (uint32_t c = 0u; c < W; c++) {
            if (r < ll_h && c < ll_w) continue;
            double v = out[(size_t)r * W + c];
            double av = fabs(v);
            out[(size_t)r * W + c] =
                (av <= thr) ? 0.0 : copysign(av - thr, v);
        }
    }
    return ref_idwt2d_plane_parallel(out, H, W, levels, 1);
}

static void ref_fft1d_d(double *re, double *im, uint32_t n, int dir)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; (j & bit) != 0u; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        double ang = (double)dir * 2.0 * M_PI / (double)len;
        double wlr = cos(ang), wli = sin(ang);
        uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr; wr = nwr;
            }
        }
    }
    double sc = 1.0 / sqrt((double)n);
    for (uint32_t i = 0u; i < n; i++) { re[i] *= sc; im[i] *= sc; }
}

static void ref_fft2d_d(double *re, double *im, double *cr, double *ci,
                        uint32_t H, uint32_t W, int dir)
{
    for (uint32_t r = 0u; r < H; r++)
        ref_fft1d_d(re + (size_t)r * W, im + (size_t)r * W, W, dir);
    for (uint32_t c = 0u; c < W; c++) {
        for (uint32_t r = 0u; r < H; r++) {
            cr[r] = re[(size_t)r * W + c];
            ci[r] = im[(size_t)r * W + c];
        }
        ref_fft1d_d(cr, ci, H, dir);
        for (uint32_t r = 0u; r < H; r++) {
            re[(size_t)r * W + c] = cr[r];
            im[(size_t)r * W + c] = ci[r];
        }
    }
}

static int ref_csmri_parallel(const bm_wavelet_cs_mri_desc *desc,
                              const float *ksp, const float *mask, double *out)
{
    const uint32_t B = desc->batch, H = desc->height, W = desc->width;
    const size_t HW = (size_t)H * W;
    const uint32_t lv = desc->levels, iters = desc->max_iters;
    const double step = (double)desc->step_size;
    const double thr_w = step * (double)desc->lambda_w;
    uint32_t ll_h = H, ll_w = W;
    for (uint32_t l = 0u; l < lv; l++) {
        ll_h = (ll_h + 1u) / 2u; ll_w = (ll_w + 1u) / 2u;
    }
    _Atomic int ref_oom = 0;
    _Atomic int *oom_p = &ref_oom;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    uint32_t nt = B < WAVVS_CPU_THREADS ? B : WAVVS_CPU_THREADS;
    dispatch_apply(nt, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / nt);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / nt);
        if (b0 >= b1) return;
        uint32_t mx = H > W ? H : W;
        double *xr = (double *)malloc(HW * sizeof(double));
        double *zr = (double *)malloc(HW * sizeof(double));
        double *ur = (double *)malloc(HW * sizeof(double));
        double *kr = (double *)malloc(HW * sizeof(double));
        double *ki = (double *)malloc(HW * sizeof(double));
        double *cr = (double *)malloc((size_t)mx * 2u * sizeof(double));
        double *ci = (double *)malloc((size_t)mx * 2u * sizeof(double));
        if (!xr || !zr || !ur || !kr || !ki || !cr || !ci) {
            free(xr); free(zr); free(ur); free(kr); free(ki); free(cr); free(ci);
            atomic_store(oom_p, 1);
            return;
        }
        double *tmp = cr + mx;
        for (uint32_t b = b0; b < b1; b++) {
            const float *yb = ksp + (size_t)b * HW * 2u;
            // Zero-filled init x_0 = Re(F^*(M * y))
            for (size_t i = 0u; i < HW; i++) {
                kr[i] = (double)mask[i] * (double)yb[2u * i];
                ki[i] = (double)mask[i] * (double)yb[2u * i + 1u];
            }
            ref_fft2d_d(kr, ki, cr, ci, H, W, +1);
            memcpy(xr, kr, HW * sizeof(double));
            memcpy(zr, kr, HW * sizeof(double));
            double tk = 1.0;
            for (uint32_t it = 0u; it < iters; it++) {
                memcpy(kr, zr, HW * sizeof(double));
                memset(ki, 0, HW * sizeof(double));
                ref_fft2d_d(kr, ki, cr, ci, H, W, -1);
                for (size_t i = 0u; i < HW; i++) {
                    double m = (double)mask[i];
                    kr[i] = m * (m * kr[i] - (double)yb[2u * i]);
                    ki[i] = m * (m * ki[i] - (double)yb[2u * i + 1u]);
                }
                ref_fft2d_d(kr, ki, cr, ci, H, W, +1);
                for (size_t i = 0u; i < HW; i++) ur[i] = zr[i] - step * kr[i];
                // 3-level CDF97 DWT
                uint32_t ch = H, cw = W;
                uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
                for (uint32_t l = 0u; l < lv; l++) {
                    hs[l] = ch; ws[l] = cw;
                    for (uint32_t r = 0u; r < ch; r++)
                        d_lift1d_fwd_sym(ur + (size_t)r * W, tmp, cw, 1);
                    for (uint32_t c = 0u; c < cw; c++) {
                        for (uint32_t r = 0u; r < ch; r++) cr[r] = ur[(size_t)r * W + c];
                        d_lift1d_fwd_sym(cr, tmp, ch, 1);
                        for (uint32_t r = 0u; r < ch; r++) ur[(size_t)r * W + c] = cr[r];
                    }
                    ch = (ch + 1u) / 2u; cw = (cw + 1u) / 2u;
                }
                for (uint32_t r = 0u; r < H; r++) {
                    for (uint32_t c = 0u; c < W; c++) {
                        if (r < ll_h && c < ll_w) continue;
                        double v = ur[(size_t)r * W + c], av = fabs(v);
                        ur[(size_t)r * W + c] =
                            (av <= thr_w) ? 0.0 : copysign(av - thr_w, v);
                    }
                }
                for (uint32_t st = 0u; st < lv; st++) {
                    uint32_t l = lv - 1u - st;
                    uint32_t lh = hs[l], lw = ws[l];
                    for (uint32_t c = 0u; c < lw; c++) {
                        for (uint32_t r = 0u; r < lh; r++) cr[r] = ur[(size_t)r * W + c];
                        d_lift1d_inv_sym(cr, tmp, lh, 1);
                        for (uint32_t r = 0u; r < lh; r++) ur[(size_t)r * W + c] = cr[r];
                    }
                    for (uint32_t r = 0u; r < lh; r++)
                        d_lift1d_inv_sym(ur + (size_t)r * W, tmp, lw, 1);
                }
                double tn = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk * tk));
                double beta = (tk - 1.0) / tn;
                tk = tn;
                for (size_t i = 0u; i < HW; i++) {
                    zr[i] = ur[i] + beta * (ur[i] - xr[i]);
                    xr[i] = ur[i];
                }
            }
            double *ob = out + (size_t)b * HW * 2u;
            for (size_t i = 0u; i < HW; i++) {
                ob[2u * i] = xr[i];
                ob[2u * i + 1u] = 0.0;
            }
        }
        free(xr); free(zr); free(ur); free(kr); free(ki); free(cr); free(ci);
    });
    return atomic_load(&ref_oom) == 0;
}

// ---------------------------------------------------------------------------
// Pre-Allocated Zero-Malloc 10-Core Accelerate vDSP + GCD Baselines
// ---------------------------------------------------------------------------

// Pre-allocated per-thread vDSP/GCD scratch (ZERO malloc/free inside timing!)
typedef struct vdsp_base_ctx {
    float *t_scr[WAVVS_CPU_THREADS]; // per-thread 1D/col scratch
    size_t t_scr_len;
    float *hh1_buf;                  // for vDSP_vsort MAD in denoise
    size_t hh1_len;
    // CS-MRI pre-allocated workspace (per-thread or planar)
    FFTSetup fft_setup;
    vDSP_Length log2_h, log2_w;
    float *cs_xr, *cs_zr, *cs_ur, *cs_kr, *cs_ki;
    float *cs_fft_tr[WAVVS_CPU_THREADS];
    float *cs_fft_ti[WAVVS_CPU_THREADS];
    size_t cs_fft_len;
} vdsp_base_ctx;

static void vdsp_base_free(vdsp_base_ctx *v)
{
    for (uint32_t t = 0u; t < WAVVS_CPU_THREADS; t++) {
        free(v->t_scr[t]); v->t_scr[t] = NULL;
        free(v->cs_fft_tr[t]); v->cs_fft_tr[t] = NULL;
        free(v->cs_fft_ti[t]); v->cs_fft_ti[t] = NULL;
    }
    free(v->hh1_buf); v->hh1_buf = NULL;
    free(v->cs_xr); v->cs_xr = NULL;
    free(v->cs_zr); v->cs_zr = NULL;
    free(v->cs_ur); v->cs_ur = NULL;
    free(v->cs_kr); v->cs_kr = NULL;
    free(v->cs_ki); v->cs_ki = NULL;
    if (v->fft_setup) {
        vDSP_destroy_fftsetup(v->fft_setup);
        v->fft_setup = NULL;
    }
}

static inline void vdsp_lift1d_fwd_sym(float *x, float *tmp, uint32_t n,
                                       int is_cdf97)
{
    if (n < 2u) return;
    const uint32_t nL = (n + 1u) / 2u, nH = n / 2u;
    float *s = tmp, *d = tmp + nL, *sum = tmp + n;
    for (uint32_t k = 0u; k < nH; k++) {
        s[k] = x[2u * k];
        d[k] = x[2u * k + 1u];
    }
    if (nL > nH) s[nH] = x[2u * nH];
    const float a = is_cdf97 ? WF_CDF97_A : WF_CDF53_A;
    const float b = is_cdf97 ? WF_CDF97_B : WF_CDF53_B;
    // Predict 1: d[k] += a * (s[k] + s[k+1])
    if (nH > 1u) {
        uint32_t m = (nL > nH) ? nH : (nH - 1u);
        vDSP_vadd(s, 1, s + 1u, 1, sum, 1, m);
        vDSP_vsma(sum, 1, &a, d, 1, d, 1, m);
    }
    if (nL == nH) {
        d[nH - 1u] += a * (s[nH - 1u] + s[nL - 1u]);
    } else if (nH == 1u) {
        d[0] += a * (s[0] + s[1]);
    }
    // Update 1: s[k] += b * (d[k-1] + d[k])
    s[0] += b * (d[0] + d[0]);
    if (nH > 1u) {
        vDSP_vadd(d, 1, d + 1u, 1, sum, 1, nH - 1u);
        vDSP_vsma(sum, 1, &b, s + 1u, 1, s + 1u, 1, nH - 1u);
    }
    if (nL > nH) s[nH] += b * (d[nH - 1u] + d[nH - 1u]);
    if (is_cdf97) {
        const float g = WF_CDF97_G, dl = WF_CDF97_D;
        const float kl = WF_CDF97_KL, kh = WF_CDF97_KH;
        if (nH > 1u) {
            uint32_t m = (nL > nH) ? nH : (nH - 1u);
            vDSP_vadd(s, 1, s + 1u, 1, sum, 1, m);
            vDSP_vsma(sum, 1, &g, d, 1, d, 1, m);
        }
        if (nL == nH) {
            d[nH - 1u] += g * (s[nH - 1u] + s[nL - 1u]);
        } else if (nH == 1u) {
            d[0] += g * (s[0] + s[1]);
        }
        s[0] += dl * (d[0] + d[0]);
        if (nH > 1u) {
            vDSP_vadd(d, 1, d + 1u, 1, sum, 1, nH - 1u);
            vDSP_vsma(sum, 1, &dl, s + 1u, 1, s + 1u, 1, nH - 1u);
        }
        if (nL > nH) s[nH] += dl * (d[nH - 1u] + d[nH - 1u]);
        vDSP_vsmul(s, 1, &kl, s, 1, nL);
        vDSP_vsmul(d, 1, &kh, d, 1, nH);
    }
    memcpy(x, tmp, (size_t)n * sizeof(float));
}

static inline void vdsp_lift1d_inv_sym(float *x, float *tmp, uint32_t n,
                                       int is_cdf97)
{
    if (n < 2u) return;
    const uint32_t nL = (n + 1u) / 2u, nH = n / 2u;
    float *s = tmp, *d = tmp + nL, *sum = tmp + n;
    memcpy(s, x, (size_t)n * sizeof(float));
    if (is_cdf97) {
        const float kh = WF_CDF97_KH, kl = WF_CDF97_KL;
        const float nd = -WF_CDF97_D, ng = -WF_CDF97_G;
        vDSP_vsmul(s, 1, &kh, s, 1, nL);
        vDSP_vsmul(d, 1, &kl, d, 1, nH);
        s[0] += nd * (d[0] + d[0]);
        if (nH > 1u) {
            vDSP_vadd(d, 1, d + 1u, 1, sum, 1, nH - 1u);
            vDSP_vsma(sum, 1, &nd, s + 1u, 1, s + 1u, 1, nH - 1u);
        }
        if (nL > nH) s[nH] += nd * (d[nH - 1u] + d[nH - 1u]);
        if (nH > 1u) {
            uint32_t m = (nL > nH) ? nH : (nH - 1u);
            vDSP_vadd(s, 1, s + 1u, 1, sum, 1, m);
            vDSP_vsma(sum, 1, &ng, d, 1, d, 1, m);
        }
        if (nL == nH) {
            d[nH - 1u] += ng * (s[nH - 1u] + s[nL - 1u]);
        } else if (nH == 1u) {
            d[0] += ng * (s[0] + s[1]);
        }
    }
    const float nb = -(is_cdf97 ? WF_CDF97_B : WF_CDF53_B);
    const float na = -(is_cdf97 ? WF_CDF97_A : WF_CDF53_A);
    s[0] += nb * (d[0] + d[0]);
    if (nH > 1u) {
        vDSP_vadd(d, 1, d + 1u, 1, sum, 1, nH - 1u);
        vDSP_vsma(sum, 1, &nb, s + 1u, 1, s + 1u, 1, nH - 1u);
    }
    if (nL > nH) s[nH] += nb * (d[nH - 1u] + d[nH - 1u]);
    if (nH > 1u) {
        uint32_t m = (nL > nH) ? nH : (nH - 1u);
        vDSP_vadd(s, 1, s + 1u, 1, sum, 1, m);
        vDSP_vsma(sum, 1, &na, d, 1, d, 1, m);
    }
    if (nL == nH) {
        d[nH - 1u] += na * (s[nH - 1u] + s[nL - 1u]);
    } else if (nH == 1u) {
        d[0] += na * (s[0] + s[1]);
    }
    for (uint32_t k = 0u; k < nH; k++) {
        x[2u * k] = s[k];
        x[2u * k + 1u] = d[k];
    }
    if (nL > nH) x[2u * nH] = s[nH];
}

static void vdsp_run_1d(vdsp_base_ctx *v, const float *in, float *out,
                        uint32_t B, uint32_t N, uint32_t levels, int is_cdf97)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / WAVVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / WAVVS_CPU_THREADS);
        float *tmp = v->t_scr[tid];
        for (uint32_t b = b0; b < b1; b++) {
            float *dst = out + (size_t)b * N;
            memcpy(dst, in + (size_t)b * N, (size_t)N * sizeof(float));
            uint32_t cur = N;
            for (uint32_t l = 0u; l < levels; l++) {
                vdsp_lift1d_fwd_sym(dst, tmp, cur, is_cdf97);
                cur = (cur + 1u) / 2u;
            }
        }
    });
}

static void vdsp_run_2d_single(vdsp_base_ctx *v, float *p, uint32_t H,
                               uint32_t W, uint32_t levels, int is_cdf97,
                               int inverse)
{
    uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
    uint32_t ch = H, cw = W;
    for (uint32_t l = 0u; l < levels; l++) {
        hs[l] = ch; ws[l] = cw;
        ch = (ch + 1u) / 2u; cw = (cw + 1u) / 2u;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint32_t step = 0u; step < levels; step++) {
        uint32_t l = inverse ? (levels - 1u - step) : step;
        uint32_t lh = hs[l], lw = ws[l];
        if (!inverse) {
            dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
                uint32_t r0 = (uint32_t)(((uint64_t)lh * tid) / WAVVS_CPU_THREADS);
                uint32_t r1 = (uint32_t)(((uint64_t)lh * (tid + 1u)) / WAVVS_CPU_THREADS);
                float *tmp = v->t_scr[tid];
                for (uint32_t r = r0; r < r1; r++)
                    vdsp_lift1d_fwd_sym(p + (size_t)r * W, tmp, lw, is_cdf97);
            });
            dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
                uint32_t c0 = (uint32_t)(((uint64_t)lw * tid) / WAVVS_CPU_THREADS);
                uint32_t c1 = (uint32_t)(((uint64_t)lw * (tid + 1u)) / WAVVS_CPU_THREADS);
                float *col = v->t_scr[tid];
                float *tmp = col + lh;
                for (uint32_t c = c0; c < c1; c++) {
                    for (uint32_t r = 0u; r < lh; r++) col[r] = p[(size_t)r * W + c];
                    vdsp_lift1d_fwd_sym(col, tmp, lh, is_cdf97);
                    for (uint32_t r = 0u; r < lh; r++) p[(size_t)r * W + c] = col[r];
                }
            });
        } else {
            dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
                uint32_t c0 = (uint32_t)(((uint64_t)lw * tid) / WAVVS_CPU_THREADS);
                uint32_t c1 = (uint32_t)(((uint64_t)lw * (tid + 1u)) / WAVVS_CPU_THREADS);
                float *col = v->t_scr[tid];
                float *tmp = col + lh;
                for (uint32_t c = c0; c < c1; c++) {
                    for (uint32_t r = 0u; r < lh; r++) col[r] = p[(size_t)r * W + c];
                    vdsp_lift1d_inv_sym(col, tmp, lh, is_cdf97);
                    for (uint32_t r = 0u; r < lh; r++) p[(size_t)r * W + c] = col[r];
                }
            });
            dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
                uint32_t r0 = (uint32_t)(((uint64_t)lh * tid) / WAVVS_CPU_THREADS);
                uint32_t r1 = (uint32_t)(((uint64_t)lh * (tid + 1u)) / WAVVS_CPU_THREADS);
                float *tmp = v->t_scr[tid];
                for (uint32_t r = r0; r < r1; r++)
                    vdsp_lift1d_inv_sym(p + (size_t)r * W, tmp, lw, is_cdf97);
            });
        }
    }
}

static void vdsp_run_2d_batch(vdsp_base_ctx *v, const float *in, float *out,
                              uint32_t B, uint32_t H, uint32_t W,
                              uint32_t levels, int is_cdf97)
{
    const size_t HW = (size_t)H * W;
    if (B == 1u) {
        memcpy(out, in, HW * sizeof(float));
        vdsp_run_2d_single(v, out, H, W, levels, is_cdf97, 0);
        return;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / WAVVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / WAVVS_CPU_THREADS);
        float *col = v->t_scr[tid];
        uint32_t mx = H > W ? H : W;
        float *tmp = col + mx;
        for (uint32_t b = b0; b < b1; b++) {
            float *p = out + (size_t)b * HW;
            memcpy(p, in + (size_t)b * HW, HW * sizeof(float));
            uint32_t ch = H, cw = W;
            for (uint32_t l = 0u; l < levels; l++) {
                for (uint32_t r = 0u; r < ch; r++)
                    vdsp_lift1d_fwd_sym(p + (size_t)r * W, tmp, cw, is_cdf97);
                for (uint32_t c = 0u; c < cw; c++) {
                    for (uint32_t r = 0u; r < ch; r++) col[r] = p[(size_t)r * W + c];
                    vdsp_lift1d_fwd_sym(col, tmp, ch, is_cdf97);
                    for (uint32_t r = 0u; r < ch; r++) p[(size_t)r * W + c] = col[r];
                }
                ch = (ch + 1u) / 2u; cw = (cw + 1u) / 2u;
            }
        }
    });
}

static void vdsp_run_3d(vdsp_base_ctx *v, const float *in, float *out,
                        uint32_t D, uint32_t H, uint32_t W, uint32_t levels,
                        int is_cdf97)
{
    const size_t HW = (size_t)H * W;
    memcpy(out, in, (size_t)D * HW * sizeof(float));
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    uint32_t cd = D, ch = H, cw = W;
    for (uint32_t l = 0u; l < levels; l++) {
        uint32_t ld = cd, lh = ch, lw = cw;
        dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t z0 = (uint32_t)(((uint64_t)ld * tid) / WAVVS_CPU_THREADS);
            uint32_t z1 = (uint32_t)(((uint64_t)ld * (tid + 1u)) / WAVVS_CPU_THREADS);
            float *col = v->t_scr[tid];
            uint32_t mx = lh > lw ? lh : lw;
            float *tmp = col + mx;
            for (uint32_t z = z0; z < z1; z++) {
                float *p = out + (size_t)z * HW;
                for (uint32_t r = 0u; r < lh; r++)
                    vdsp_lift1d_fwd_sym(p + (size_t)r * W, tmp, lw, is_cdf97);
                for (uint32_t c = 0u; c < lw; c++) {
                    for (uint32_t r = 0u; r < lh; r++) col[r] = p[(size_t)r * W + c];
                    vdsp_lift1d_fwd_sym(col, tmp, lh, is_cdf97);
                    for (uint32_t r = 0u; r < lh; r++) p[(size_t)r * W + c] = col[r];
                }
            }
        });
        dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)lh * tid) / WAVVS_CPU_THREADS);
            uint32_t y1 = (uint32_t)(((uint64_t)lh * (tid + 1u)) / WAVVS_CPU_THREADS);
            float *col = v->t_scr[tid];
            float *tmp = col + ld;
            for (uint32_t y = y0; y < y1; y++) {
                for (uint32_t x = 0u; x < lw; x++) {
                    for (uint32_t z = 0u; z < ld; z++)
                        col[z] = out[(size_t)z * HW + (size_t)y * W + x];
                    vdsp_lift1d_fwd_sym(col, tmp, ld, is_cdf97);
                    for (uint32_t z = 0u; z < ld; z++)
                        out[(size_t)z * HW + (size_t)y * W + x] = col[z];
                }
            }
        });
        cd = (cd + 1u) / 2u; ch = (ch + 1u) / 2u; cw = (cw + 1u) / 2u;
    }
}

static void vdsp_run_denoise2d(vdsp_base_ctx *v, const float *in, float *out,
                               uint32_t H, uint32_t W, uint32_t levels)
{
    const size_t HW = (size_t)H * W;
    memcpy(out, in, HW * sizeof(float));
    vdsp_run_2d_single(v, out, H, W, levels, 1, 0);
    const uint32_t r0 = (H + 1u) / 2u, c0 = (W + 1u) / 2u;
    const uint32_t hh = H / 2u, hw = W / 2u;
    const size_t hn = (size_t)hh * hw;
    float *ab = v->hh1_buf;
    for (uint32_t r = 0u; r < hh; r++) {
        vDSP_vabs(out + (size_t)(r0 + r) * W + c0, 1, ab + (size_t)r * hw, 1, hw);
    }
    vDSP_vsort(ab, hn, 1);
    float med = 0.5f * (ab[(hn - 1u) / 2u] + ab[hn / 2u]);
    float sigma = med / WF_MAD_SCALE;
    float thr = sigma * sqrtf(2.0f * logf((float)HW));
    uint32_t ll_h = H, ll_w = W;
    for (uint32_t l = 0u; l < levels; l++) {
        ll_h = (ll_h + 1u) / 2u; ll_w = (ll_w + 1u) / 2u;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t y0 = (uint32_t)(((uint64_t)H * tid) / WAVVS_CPU_THREADS);
        uint32_t y1 = (uint32_t)(((uint64_t)H * (tid + 1u)) / WAVVS_CPU_THREADS);
        for (uint32_t r = y0; r < y1; r++) {
            uint32_t c_start = (r < ll_h) ? ll_w : 0u;
            float *row = out + (size_t)r * W;
            for (uint32_t c = c_start; c < W; c++) {
                float w = row[c], aw = fabsf(w);
                row[c] = (aw <= thr) ? 0.0f : copysignf(aw - thr, w);
            }
        }
    });
    vdsp_run_2d_single(v, out, H, W, levels, 1, 1);
}

static void vdsp_fft2d_unitary(vdsp_base_ctx *v, float *re, float *im,
                               uint32_t H, uint32_t W, FFTDirection dir)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const vDSP_Length l2w = v->log2_w, l2h = v->log2_h;
    const FFTSetup setup = v->fft_setup;
    dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t r0 = (uint32_t)(((uint64_t)H * tid) / WAVVS_CPU_THREADS);
        uint32_t r1 = (uint32_t)(((uint64_t)H * (tid + 1u)) / WAVVS_CPU_THREADS);
        DSPSplitComplex buf = {v->cs_fft_tr[tid], v->cs_fft_ti[tid]};
        for (uint32_t r = r0; r < r1; r++) {
            DSPSplitComplex row = {re + (size_t)r * W, im + (size_t)r * W};
            vDSP_fft_zipt(setup, &row, 1, &buf, l2w, dir);
        }
    });
    dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t c0 = (uint32_t)(((uint64_t)W * tid) / WAVVS_CPU_THREADS);
        uint32_t c1 = (uint32_t)(((uint64_t)W * (tid + 1u)) / WAVVS_CPU_THREADS);
        DSPSplitComplex buf = {v->cs_fft_tr[tid], v->cs_fft_ti[tid]};
        for (uint32_t c = c0; c < c1; c++) {
            DSPSplitComplex col = {re + c, im + c};
            vDSP_fft_zipt(setup, &col, (vDSP_Stride)W, &buf, l2h, dir);
        }
    });
    const float sc = 1.0f / sqrtf((float)((size_t)H * W));
    vDSP_vsmul(re, 1, &sc, re, 1, (size_t)H * W);
    vDSP_vsmul(im, 1, &sc, im, 1, (size_t)H * W);
}

static void vdsp_run_csmri(vdsp_base_ctx *v, const bm_wavelet_cs_mri_desc *desc,
                           const float *ksp, const float *mask, float *out)
{
    const uint32_t B = desc->batch, H = desc->height, W = desc->width;
    const size_t HW = (size_t)H * W;
    const uint32_t lv = desc->levels, iters = desc->max_iters;
    const float step = desc->step_size;
    const float thr_w = step * desc->lambda_w;
    uint32_t ll_h = H, ll_w = W;
    for (uint32_t l = 0u; l < lv; l++) {
        ll_h = (ll_h + 1u) / 2u; ll_w = (ll_w + 1u) / 2u;
    }
    if (B >= 4u) {
        // Parallel across batch slices!
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        const vDSP_Length l2w = v->log2_w, l2h = v->log2_h;
        const FFTSetup setup = v->fft_setup;
        const float sc = 1.0f / sqrtf((float)HW);
        dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / WAVVS_CPU_THREADS);
            uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / WAVVS_CPU_THREADS);
            float *xr = v->cs_xr + tid * HW;
            float *zr = v->cs_zr + tid * HW;
            float *ur = v->cs_ur + tid * HW;
            float *kr = v->cs_kr + tid * HW;
            float *ki = v->cs_ki + tid * HW;
            float *col = v->t_scr[tid];
            uint32_t mx = H > W ? H : W;
            float *tmp = col + mx;
            DSPSplitComplex buf = {v->cs_fft_tr[tid], v->cs_fft_ti[tid]};
            for (uint32_t b = b0; b < b1; b++) {
                const float *yb = ksp + (size_t)b * HW * 2u;
                for (size_t i = 0u; i < HW; i++) {
                    kr[i] = mask[i] * yb[2u * i];
                    ki[i] = mask[i] * yb[2u * i + 1u];
                }
                for (uint32_t r = 0u; r < H; r++) {
                    DSPSplitComplex rw = {kr + (size_t)r * W, ki + (size_t)r * W};
                    vDSP_fft_zipt(setup, &rw, 1, &buf, l2w, kFFTDirection_Inverse);
                }
                for (uint32_t c = 0u; c < W; c++) {
                    DSPSplitComplex cl = {kr + c, ki + c};
                    vDSP_fft_zipt(setup, &cl, (vDSP_Stride)W, &buf, l2h, kFFTDirection_Inverse);
                }
                vDSP_vsmul(kr, 1, &sc, xr, 1, HW);
                memcpy(zr, xr, HW * sizeof(float));
                float tk = 1.0f;
                for (uint32_t it = 0u; it < iters; it++) {
                    memcpy(kr, zr, HW * sizeof(float));
                    memset(ki, 0, HW * sizeof(float));
                    for (uint32_t r = 0u; r < H; r++) {
                        DSPSplitComplex rw = {kr + (size_t)r * W, ki + (size_t)r * W};
                        vDSP_fft_zipt(setup, &rw, 1, &buf, l2w, kFFTDirection_Forward);
                    }
                    for (uint32_t c = 0u; c < W; c++) {
                        DSPSplitComplex cl = {kr + c, ki + c};
                        vDSP_fft_zipt(setup, &cl, (vDSP_Stride)W, &buf, l2h, kFFTDirection_Forward);
                    }
                    vDSP_vsmul(kr, 1, &sc, kr, 1, HW);
                    vDSP_vsmul(ki, 1, &sc, ki, 1, HW);
                    for (size_t i = 0u; i < HW; i++) {
                        float m = mask[i];
                        kr[i] = m * (m * kr[i] - yb[2u * i]);
                        ki[i] = m * (m * ki[i] - yb[2u * i + 1u]);
                    }
                    for (uint32_t r = 0u; r < H; r++) {
                        DSPSplitComplex rw = {kr + (size_t)r * W, ki + (size_t)r * W};
                        vDSP_fft_zipt(setup, &rw, 1, &buf, l2w, kFFTDirection_Inverse);
                    }
                    for (uint32_t c = 0u; c < W; c++) {
                        DSPSplitComplex cl = {kr + c, ki + c};
                        vDSP_fft_zipt(setup, &cl, (vDSP_Stride)W, &buf, l2h, kFFTDirection_Inverse);
                    }
                    const float nstep = -step * sc;
                    vDSP_vsma(kr, 1, &nstep, zr, 1, ur, 1, HW);
                    uint32_t ch = H, cw = W;
                    uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
                    for (uint32_t l = 0u; l < lv; l++) {
                        hs[l] = ch; ws[l] = cw;
                        for (uint32_t r = 0u; r < ch; r++)
                            vdsp_lift1d_fwd_sym(ur + (size_t)r * W, tmp, cw, 1);
                        for (uint32_t c = 0u; c < cw; c++) {
                            for (uint32_t r = 0u; r < ch; r++) col[r] = ur[(size_t)r * W + c];
                            vdsp_lift1d_fwd_sym(col, tmp, ch, 1);
                            for (uint32_t r = 0u; r < ch; r++) ur[(size_t)r * W + c] = col[r];
                        }
                        ch = (ch + 1u) / 2u; cw = (cw + 1u) / 2u;
                    }
                    for (uint32_t r = 0u; r < H; r++) {
                        uint32_t cs = (r < ll_h) ? ll_w : 0u;
                        float *row = ur + (size_t)r * W;
                        for (uint32_t c = cs; c < W; c++) {
                            float wv = row[c], aw = fabsf(wv);
                            row[c] = (aw <= thr_w) ? 0.0f : copysignf(aw - thr_w, wv);
                        }
                    }
                    for (uint32_t st = 0u; st < lv; st++) {
                        uint32_t l = lv - 1u - st;
                        uint32_t lh = hs[l], lw = ws[l];
                        for (uint32_t c = 0u; c < lw; c++) {
                            for (uint32_t r = 0u; r < lh; r++) col[r] = ur[(size_t)r * W + c];
                            vdsp_lift1d_inv_sym(col, tmp, lh, 1);
                            for (uint32_t r = 0u; r < lh; r++) ur[(size_t)r * W + c] = col[r];
                        }
                        for (uint32_t r = 0u; r < lh; r++)
                            vdsp_lift1d_inv_sym(ur + (size_t)r * W, tmp, lw, 1);
                    }
                    float tn = 0.5f * (1.0f + sqrtf(1.0f + 4.0f * tk * tk));
                    float beta = (tk - 1.0f) / tn;
                    tk = tn;
                    for (size_t i = 0u; i < HW; i++) {
                        zr[i] = ur[i] + beta * (ur[i] - xr[i]);
                        xr[i] = ur[i];
                    }
                }
                float *ob = out + (size_t)b * HW * 2u;
                for (size_t i = 0u; i < HW; i++) {
                    ob[2u * i] = xr[i];
                    ob[2u * i + 1u] = 0.0f;
                }
            }
        });
        return;
    }
    // Single-slice B < 4: parallelize every FFT + DWT + IDWT across all 10 cores!
    float *xr = v->cs_xr, *zr = v->cs_zr, *ur = v->cs_ur;
    float *kr = v->cs_kr, *ki = v->cs_ki;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint32_t b = 0u; b < B; b++) {
        const float *yb = ksp + (size_t)b * HW * 2u;
        for (size_t i = 0u; i < HW; i++) {
            kr[i] = mask[i] * yb[2u * i];
            ki[i] = mask[i] * yb[2u * i + 1u];
        }
        vdsp_fft2d_unitary(v, kr, ki, H, W, kFFTDirection_Inverse);
        memcpy(xr, kr, HW * sizeof(float));
        memcpy(zr, kr, HW * sizeof(float));
        float tk = 1.0f;
        for (uint32_t it = 0u; it < iters; it++) {
            memcpy(kr, zr, HW * sizeof(float));
            memset(ki, 0, HW * sizeof(float));
            vdsp_fft2d_unitary(v, kr, ki, H, W, kFFTDirection_Forward);
            for (size_t i = 0u; i < HW; i++) {
                float m = mask[i];
                kr[i] = m * (m * kr[i] - yb[2u * i]);
                ki[i] = m * (m * ki[i] - yb[2u * i + 1u]);
            }
            vdsp_fft2d_unitary(v, kr, ki, H, W, kFFTDirection_Inverse);
            const float nstep = -step;
            vDSP_vsma(kr, 1, &nstep, zr, 1, ur, 1, HW);
            vdsp_run_2d_single(v, ur, H, W, lv, 1, 0);
            dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
                uint32_t y0 = (uint32_t)(((uint64_t)H * tid) / WAVVS_CPU_THREADS);
                uint32_t y1 = (uint32_t)(((uint64_t)H * (tid + 1u)) / WAVVS_CPU_THREADS);
                for (uint32_t r = y0; r < y1; r++) {
                    uint32_t cs = (r < ll_h) ? ll_w : 0u;
                    float *row = ur + (size_t)r * W;
                    for (uint32_t c = cs; c < W; c++) {
                        float wv = row[c], aw = fabsf(wv);
                        row[c] = (aw <= thr_w) ? 0.0f : copysignf(aw - thr_w, wv);
                    }
                }
            });
            vdsp_run_2d_single(v, ur, H, W, lv, 1, 1);
            float tn = 0.5f * (1.0f + sqrtf(1.0f + 4.0f * tk * tk));
            float beta = (tk - 1.0f) / tn;
            tk = tn;
            for (size_t i = 0u; i < HW; i++) {
                zr[i] = ur[i] + beta * (ur[i] - xr[i]);
                xr[i] = ur[i];
            }
        }
        float *ob = out + (size_t)b * HW * 2u;
        for (size_t i = 0u; i < HW; i++) {
            ob[2u * i] = xr[i];
            ob[2u * i + 1u] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// MPSGraph Baselines (L1 / L0 / exL1 / exL0 + Shared-Event .ev Spin Wait)
// ---------------------------------------------------------------------------

typedef struct mpsg_wav_ctx {
    MPSGraph *graph;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    MPSGraphTensor *t_in0, *t_in1;
    MPSGraphTensor *t_out;
    id<MTLBuffer> b_in0, b_in1, b_out;
    MPSGraphTensorData *td_in0, *td_in1, *td_out;
    NSArray<MPSGraphTensorData *> *ex1_in, *ex1_out, *ex0_in, *ex0_out;
    // Multi-iteration single-CB FISTA CS-MRI (avoids MPSGraph forLoop MLIR crash)
    int is_csmri;
    uint32_t cs_iters;
    MPSGraph *cs_init_g, *cs_pack_g;
    MPSGraphExecutable *cs_init_ex1, *cs_init_ex0;
    MPSGraphExecutable *cs_pack_ex1, *cs_pack_ex0;
    MPSGraphTensor *cs_iy, *cs_im, *cs_ix0;
    MPSGraphTensor *cs_sy, *cs_sm, *cs_sx, *cs_sz, *cs_sbeta, *cs_su, *cs_szn;
    MPSGraphTensor *cs_px, *cs_pout;
    id<MTLBuffer> cs_bx[2], cs_bz[2];
    MPSGraphTensorData *cs_tdx[2], *cs_tdz[2];
    NSMutableArray<id<MTLBuffer>> *cs_bbeta;
    NSMutableArray<MPSGraphTensorData *> *cs_tdbeta;
    NSArray<MPSGraphTensorData *> *cs_i1_in, *cs_i1_out, *cs_i0_in, *cs_i0_out;
    NSArray<MPSGraphTensorData *> *cs_p1_in, *cs_p1_out, *cs_p0_in, *cs_p0_out;
    NSMutableArray<NSArray<MPSGraphTensorData *> *> *cs_s1_in, *cs_s1_out;
    NSMutableArray<NSArray<MPSGraphTensorData *> *> *cs_s0_in, *cs_s0_out;
} mpsg_wav_ctx;

static void mpsg_wav_free(mpsg_wav_ctx *m)
{
    m->graph = nil; m->ex_l1 = nil; m->ex_l0 = nil;
    m->t_in0 = nil; m->t_in1 = nil; m->t_out = nil;
    m->b_in0 = nil; m->b_in1 = nil; m->b_out = nil;
    m->td_in0 = nil; m->td_in1 = nil; m->td_out = nil;
    m->ex1_in = nil; m->ex1_out = nil; m->ex0_in = nil; m->ex0_out = nil;
    m->is_csmri = 0; m->cs_iters = 0u;
    m->cs_init_g = nil; m->cs_pack_g = nil;
    m->cs_init_ex1 = nil; m->cs_init_ex0 = nil;
    m->cs_pack_ex1 = nil; m->cs_pack_ex0 = nil;
    m->cs_iy = nil; m->cs_im = nil; m->cs_ix0 = nil;
    m->cs_sy = nil; m->cs_sm = nil; m->cs_sx = nil; m->cs_sz = nil;
    m->cs_sbeta = nil; m->cs_su = nil; m->cs_szn = nil;
    m->cs_px = nil; m->cs_pout = nil;
    m->cs_bx[0] = nil; m->cs_bx[1] = nil; m->cs_bz[0] = nil; m->cs_bz[1] = nil;
    m->cs_tdx[0] = nil; m->cs_tdx[1] = nil; m->cs_tdz[0] = nil; m->cs_tdz[1] = nil;
    m->cs_bbeta = nil; m->cs_tdbeta = nil;
    m->cs_i1_in = nil; m->cs_i1_out = nil; m->cs_i0_in = nil; m->cs_i0_out = nil;
    m->cs_p1_in = nil; m->cs_p1_out = nil; m->cs_p0_in = nil; m->cs_p0_out = nil;
    m->cs_s1_in = nil; m->cs_s1_out = nil; m->cs_s0_in = nil; m->cs_s0_out = nil;
}

static NSArray<MPSGraphTensorData *> *map_ex_tensors(
    NSArray<MPSGraphTensor *> *ordered,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *dict)
{
    NSMutableArray<MPSGraphTensorData *> *arr =
        [NSMutableArray arrayWithCapacity:ordered.count];
    for (MPSGraphTensor *t in ordered) {
        MPSGraphTensorData *td = dict[t];
        if (td == nil) return nil;
        [arr addObject:td];
    }
    return arr;
}

static NSArray<NSNumber *> *shape_replace(NSArray<NSNumber *> *sh, NSUInteger axis,
                                          NSInteger val)
{
    NSMutableArray<NSNumber *> *out = [sh mutableCopy];
    out[axis] = @(val);
    return out;
}

static NSArray<NSNumber *> *shape_split_k(NSArray<NSNumber *> *sh, NSUInteger axis,
                                          NSInteger m, NSInteger k)
{
    NSMutableArray<NSNumber *> *out = [NSMutableArray arrayWithCapacity:sh.count + 1u];
    for (NSUInteger i = 0u; i < sh.count; i++) {
        if (i == axis) {
            [out addObject:@(m)];
            [out addObject:@(k)];
        } else {
            [out addObject:sh[i]];
        }
    }
    return out;
}

// Exact single-level symmetric lifting along `axis` in MPSGraph (CDF-9/7 or CDF-5/3).
static MPSGraphTensor *mps_lift1d_axis(MPSGraph *g, MPSGraphTensor *x,
                                       NSArray<NSNumber *> *sh, NSUInteger axis,
                                       int is_cdf97, int inverse)
{
    const NSInteger n = sh[axis].integerValue;
    if (n < 2) return x;
    const NSInteger nL = (n + 1) / 2;
    const NSInteger nH = n / 2;
    NSArray<NSNumber *> *shH = shape_replace(sh, axis, nH);
    NSArray<NSNumber *> *shPair = shape_split_k(sh, axis, nH, 2);
    NSArray<NSNumber *> *shSingle = shape_split_k(sh, axis, nH, 1);

    MPSGraphTensor *s = nil, *d = nil;
    if (!inverse) {
        MPSGraphTensor *x_ev = (nL == nH)
            ? x
            : [g sliceTensor:x dimension:axis start:0 length:2 * nH name:nil];
        MPSGraphTensor *xr = [g reshapeTensor:x_ev withShape:shPair name:nil];
        MPSGraphTensor *s0 = [g reshapeTensor:[g sliceTensor:xr dimension:axis + 1u start:0 length:1 name:nil]
                                    withShape:shH name:nil];
        d = [g reshapeTensor:[g sliceTensor:xr dimension:axis + 1u start:1 length:1 name:nil]
                   withShape:shH name:nil];
        if (nL > nH) {
            MPSGraphTensor *sl = [g sliceTensor:x dimension:axis start:2 * nH length:1 name:nil];
            s = [g concatTensors:@[ s0, sl ] dimension:(NSInteger)axis name:nil];
        } else {
            s = s0;
        }
    } else {
        s = [g sliceTensor:x dimension:axis start:0 length:nL name:nil];
        d = [g sliceTensor:x dimension:axis start:nL length:nH name:nil];
    }

    MPSGraphTensor *(^do_pred)(MPSGraphTensor *, MPSGraphTensor *, double) =
        ^MPSGraphTensor *(MPSGraphTensor *sv, MPSGraphTensor *dv, double c) {
            MPSGraphTensor *s0 = (nL == nH)
                ? sv
                : [g sliceTensor:sv dimension:axis start:0 length:nH name:nil];
            MPSGraphTensor *sr = nil;
            if (nL > nH) {
                sr = [g sliceTensor:sv dimension:axis start:1 length:nH name:nil];
            } else if (nH > 1) {
                sr = [g concatTensors:@[
                    [g sliceTensor:sv dimension:axis start:1 length:nH - 1 name:nil],
                    [g sliceTensor:sv dimension:axis start:nH - 1 length:1 name:nil]
                ] dimension:(NSInteger)axis name:nil];
            } else {
                sr = sv;
            }
            MPSGraphTensor *cc = [g constantWithScalar:c dataType:MPSDataTypeFloat32];
            MPSGraphTensor *sm = [g additionWithPrimaryTensor:s0 secondaryTensor:sr name:nil];
            return [g additionWithPrimaryTensor:dv
                                secondaryTensor:[g multiplicationWithPrimaryTensor:cc secondaryTensor:sm name:nil]
                                           name:nil];
        };

    MPSGraphTensor *(^do_upd)(MPSGraphTensor *, MPSGraphTensor *, double) =
        ^MPSGraphTensor *(MPSGraphTensor *sv, MPSGraphTensor *dv, double c) {
            MPSGraphTensor *dl = nil;
            if (nL > 1) {
                dl = [g concatTensors:@[
                    [g sliceTensor:dv dimension:axis start:0 length:1 name:nil],
                    [g sliceTensor:dv dimension:axis start:0 length:nL - 1 name:nil]
                ] dimension:(NSInteger)axis name:nil];
            } else {
                dl = dv;
            }
            MPSGraphTensor *dr = (nL == nH)
                ? dv
                : [g concatTensors:@[
                      dv,
                      [g sliceTensor:dv dimension:axis start:nH - 1 length:1 name:nil]
                  ] dimension:(NSInteger)axis name:nil];
            MPSGraphTensor *cc = [g constantWithScalar:c dataType:MPSDataTypeFloat32];
            MPSGraphTensor *sm = [g additionWithPrimaryTensor:dl secondaryTensor:dr name:nil];
            return [g additionWithPrimaryTensor:sv
                                secondaryTensor:[g multiplicationWithPrimaryTensor:cc secondaryTensor:sm name:nil]
                                           name:nil];
        };

    if (!inverse) {
        d = do_pred(s, d, is_cdf97 ? WD_CDF97_A : WD_CDF53_A);
        s = do_upd(s, d, is_cdf97 ? WD_CDF97_B : WD_CDF53_B);
        if (is_cdf97) {
            d = do_pred(s, d, WD_CDF97_G);
            s = do_upd(s, d, WD_CDF97_D);
            MPSGraphTensor *ckl = [g constantWithScalar:WD_CDF97_KL dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ckh = [g constantWithScalar:WD_CDF97_KH dataType:MPSDataTypeFloat32];
            s = [g multiplicationWithPrimaryTensor:s secondaryTensor:ckl name:nil];
            d = [g multiplicationWithPrimaryTensor:d secondaryTensor:ckh name:nil];
        }
        return [g concatTensors:@[ s, d ] dimension:(NSInteger)axis name:nil];
    } else {
        if (is_cdf97) {
            MPSGraphTensor *ckh = [g constantWithScalar:WD_CDF97_KH dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ckl = [g constantWithScalar:WD_CDF97_KL dataType:MPSDataTypeFloat32];
            s = [g multiplicationWithPrimaryTensor:s secondaryTensor:ckh name:nil];
            d = [g multiplicationWithPrimaryTensor:d secondaryTensor:ckl name:nil];
            s = do_upd(s, d, -WD_CDF97_D);
            d = do_pred(s, d, -WD_CDF97_G);
        }
        s = do_upd(s, d, -(is_cdf97 ? WD_CDF97_B : WD_CDF53_B));
        d = do_pred(s, d, -(is_cdf97 ? WD_CDF97_A : WD_CDF53_A));
        MPSGraphTensor *s0 = (nL == nH)
            ? s
            : [g sliceTensor:s dimension:axis start:0 length:nH name:nil];
        MPSGraphTensor *s0r = [g reshapeTensor:s0 withShape:shSingle name:nil];
        MPSGraphTensor *dr = [g reshapeTensor:d withShape:shSingle name:nil];
        MPSGraphTensor *st = [g concatTensors:@[ s0r, dr ] dimension:(NSInteger)(axis + 1u) name:nil];
        MPSGraphTensor *ev = [g reshapeTensor:st withShape:shape_replace(sh, axis, 2 * nH) name:nil];
        if (nL > nH) {
            MPSGraphTensor *sl = [g sliceTensor:s dimension:axis start:nH length:1 name:nil];
            return [g concatTensors:@[ ev, sl ] dimension:(NSInteger)axis name:nil];
        }
        return ev;
    }
}

// Multi-level 1D DWT on [B, N] (axis 1)
static MPSGraphTensor *mps_dwt1d_multi(MPSGraph *g, MPSGraphTensor *x,
                                       NSInteger B, NSInteger N,
                                       uint32_t levels, int is_cdf97)
{
    if (levels == 0u || N < 2) return x;
    MPSGraphTensor *t = mps_lift1d_axis(g, x, @[ @(B), @(N) ], 1u, is_cdf97, 0);
    if (levels == 1u) return t;
    const NSInteger nL = (N + 1) / 2, nH = N / 2;
    MPSGraphTensor *s = [g sliceTensor:t dimension:1u start:0 length:nL name:nil];
    MPSGraphTensor *d = [g sliceTensor:t dimension:1u start:nL length:nH name:nil];
    MPSGraphTensor *s_sub = mps_dwt1d_multi(g, s, B, nL, levels - 1u, is_cdf97);
    return [g concatTensors:@[ s_sub, d ] dimension:1 name:nil];
}

// Multi-level 2D DWT on [B, H, W] (axis 2 then axis 1)
static MPSGraphTensor *mps_dwt2d_multi(MPSGraph *g, MPSGraphTensor *x,
                                       NSInteger B, NSInteger H, NSInteger W,
                                       uint32_t levels, int is_cdf97)
{
    if (levels == 0u || H < 2 || W < 2) return x;
    NSArray<NSNumber *> *sh = @[ @(B), @(H), @(W) ];
    MPSGraphTensor *r = mps_lift1d_axis(g, x, sh, 2u, is_cdf97, 0);
    MPSGraphTensor *t = mps_lift1d_axis(g, r, sh, 1u, is_cdf97, 0);
    if (levels == 1u) return t;
    const NSInteger nLh = (H + 1) / 2, nHh = H / 2;
    const NSInteger nLw = (W + 1) / 2, nHw = W / 2;
    MPSGraphTensor *top = [g sliceTensor:t dimension:1u start:0 length:nLh name:nil];
    MPSGraphTensor *bot = [g sliceTensor:t dimension:1u start:nLh length:nHh name:nil];
    MPSGraphTensor *ll = [g sliceTensor:top dimension:2u start:0 length:nLw name:nil];
    MPSGraphTensor *lh = [g sliceTensor:top dimension:2u start:nLw length:nHw name:nil];
    MPSGraphTensor *ll_sub = mps_dwt2d_multi(g, ll, B, nLh, nLw, levels - 1u, is_cdf97);
    MPSGraphTensor *top2 = [g concatTensors:@[ ll_sub, lh ] dimension:2 name:nil];
    return [g concatTensors:@[ top2, bot ] dimension:1 name:nil];
}

// Multi-level 2D IDWT on [B, H, W] (axis 1 then axis 2)
static MPSGraphTensor *mps_idwt2d_multi(MPSGraph *g, MPSGraphTensor *x,
                                        NSInteger B, NSInteger H, NSInteger W,
                                        uint32_t levels, int is_cdf97)
{
    if (levels == 0u || H < 2 || W < 2) return x;
    MPSGraphTensor *cur = x;
    if (levels > 1u) {
        const NSInteger nLh = (H + 1) / 2, nHh = H / 2;
        const NSInteger nLw = (W + 1) / 2, nHw = W / 2;
        MPSGraphTensor *top = [g sliceTensor:x dimension:1u start:0 length:nLh name:nil];
        MPSGraphTensor *bot = [g sliceTensor:x dimension:1u start:nLh length:nHh name:nil];
        MPSGraphTensor *ll = [g sliceTensor:top dimension:2u start:0 length:nLw name:nil];
        MPSGraphTensor *lh = [g sliceTensor:top dimension:2u start:nLw length:nHw name:nil];
        MPSGraphTensor *ll_rec = mps_idwt2d_multi(g, ll, B, nLh, nLw, levels - 1u, is_cdf97);
        MPSGraphTensor *top2 = [g concatTensors:@[ ll_rec, lh ] dimension:2 name:nil];
        cur = [g concatTensors:@[ top2, bot ] dimension:1 name:nil];
    }
    NSArray<NSNumber *> *sh = @[ @(B), @(H), @(W) ];
    MPSGraphTensor *c = mps_lift1d_axis(g, cur, sh, 1u, is_cdf97, 1);
    return mps_lift1d_axis(g, c, sh, 2u, is_cdf97, 1);
}

// Multi-level 3D DWT on [D, H, W] (axis 2, axis 1, axis 0)
static MPSGraphTensor *mps_dwt3d_multi(MPSGraph *g, MPSGraphTensor *x,
                                       NSInteger D, NSInteger H, NSInteger W,
                                       uint32_t levels, int is_cdf97)
{
    if (levels == 0u || D < 2 || H < 2 || W < 2) return x;
    NSArray<NSNumber *> *sh = @[ @(D), @(H), @(W) ];
    MPSGraphTensor *tx = mps_lift1d_axis(g, x, sh, 2u, is_cdf97, 0);
    MPSGraphTensor *ty = mps_lift1d_axis(g, tx, sh, 1u, is_cdf97, 0);
    MPSGraphTensor *tz = mps_lift1d_axis(g, ty, sh, 0u, is_cdf97, 0);
    if (levels == 1u) return tz;
    const NSInteger nLd = (D + 1) / 2, nHd = D / 2;
    const NSInteger nLh = (H + 1) / 2, nHh = H / 2;
    const NSInteger nLw = (W + 1) / 2, nHw = W / 2;
    MPSGraphTensor *front = [g sliceTensor:tz dimension:0u start:0 length:nLd name:nil];
    MPSGraphTensor *back = [g sliceTensor:tz dimension:0u start:nLd length:nHd name:nil];
    MPSGraphTensor *top = [g sliceTensor:front dimension:1u start:0 length:nLh name:nil];
    MPSGraphTensor *bot = [g sliceTensor:front dimension:1u start:nLh length:nHh name:nil];
    MPSGraphTensor *lll = [g sliceTensor:top dimension:2u start:0 length:nLw name:nil];
    MPSGraphTensor *llh = [g sliceTensor:top dimension:2u start:nLw length:nHw name:nil];
    MPSGraphTensor *lll_sub = mps_dwt3d_multi(g, lll, nLd, nLh, nLw, levels - 1u, is_cdf97);
    MPSGraphTensor *top2 = [g concatTensors:@[ lll_sub, llh ] dimension:2 name:nil];
    MPSGraphTensor *front2 = [g concatTensors:@[ top2, bot ] dimension:1 name:nil];
    return [g concatTensors:@[ front2, back ] dimension:0 name:nil];
}

// Soft-threshold all detail subbands of [B, H, W], leaving LL [0..ll_h, 0..ll_w] untouched!
static MPSGraphTensor *mps_soft_thresh_details(MPSGraph *g, MPSGraphTensor *w,
                                               NSInteger H, NSInteger W,
                                               NSInteger ll_h, NSInteger ll_w,
                                               MPSGraphTensor *thr)
{
    MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *aw = [g absoluteWithTensor:w name:nil];
    MPSGraphTensor *sh = [g multiplicationWithPrimaryTensor:[g signWithTensor:w name:nil]
                                            secondaryTensor:[g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:aw secondaryTensor:thr name:nil]
                                                                        secondaryTensor:zero name:nil]
                                                       name:nil];
    if (ll_h <= 0 || ll_w <= 0) return sh;
    MPSGraphTensor *top_w = [g sliceTensor:w dimension:1u start:0 length:ll_h name:nil];
    MPSGraphTensor *ll_orig = [g sliceTensor:top_w dimension:2u start:0 length:ll_w name:nil];
    MPSGraphTensor *top_sh = [g sliceTensor:sh dimension:1u start:0 length:ll_h name:nil];
    MPSGraphTensor *top_r = [g sliceTensor:top_sh dimension:2u start:ll_w length:W - ll_w name:nil];
    MPSGraphTensor *bot_sh = [g sliceTensor:sh dimension:1u start:ll_h length:H - ll_h name:nil];
    MPSGraphTensor *top2 = [g concatTensors:@[ ll_orig, top_r ] dimension:2 name:nil];
    return [g concatTensors:@[ top2, bot_sh ] dimension:1 name:nil];
}

static int mpsg_compile_1in_1out(mpsg_wav_ctx *m, MPSGraph *g,
                                 MPSGraphTensor *tin, MPSGraphTensor *tout,
                                 NSArray<NSNumber *> *sh_in,
                                 NSArray<NSNumber *> *sh_out,
                                 const float *in_data, size_t in_bytes,
                                 size_t out_bytes)
{
    m->b_in0 = alloc_shared(in_bytes);
    m->b_out = alloc_shared(out_bytes);
    if (!m->b_in0 || !m->b_out) return 0;
    memcpy(m->b_in0.contents, in_data, in_bytes);
    m->td_in0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->b_in0 shape:sh_in dataType:MPSDataTypeFloat32];
    m->td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->b_out shape:sh_out dataType:MPSDataTypeFloat32];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_wvs_dev];
    NSDictionary *fdict = @{
        tin : [[MPSGraphShapedType alloc] initWithShape:sh_in dataType:MPSDataTypeFloat32],
    };
    NSArray *targs = @[ tout ];
    NSDictionary *in_map = @{tin : m->td_in0};
    NSDictionary *out_map = @{tout : m->td_out};

    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    m->ex_l1 = [g compileWithDevice:mdev feeds:fdict targetTensors:targs targetOperations:nil compilationDescriptor:cd1];
    if (m->ex_l1) {
        m->ex1_in = map_ex_tensors(m->ex_l1.feedTensors, in_map);
        m->ex1_out = map_ex_tensors(m->ex_l1.targetTensors, out_map);
    }
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    m->ex_l0 = [g compileWithDevice:mdev feeds:fdict targetTensors:targs targetOperations:nil compilationDescriptor:cd0];
    if (m->ex_l0) {
        m->ex0_in = map_ex_tensors(m->ex_l0.feedTensors, in_map);
        m->ex0_out = map_ex_tensors(m->ex_l0.targetTensors, out_map);
    }
    m->graph = g; m->t_in0 = tin; m->t_out = tout;
    return 1;
}

static int mpsg_build_case(mpsg_wav_ctx *m, wavvs_kind kind, uint32_t B,
                           uint32_t D, uint32_t H, uint32_t W, uint32_t levels,
                           uint32_t iters, float lambda_w, float step,
                           const float *in0, const float *in1)
{
    mpsg_wav_free(m);
    @autoreleasepool {
        @try {
            MPSGraph *g = [[MPSGraph alloc] init];
            if (kind == WVS_HETERO_1D) {
                NSArray<NSNumber *> *sh = @[ @(B), @(W) ];
                MPSGraphTensor *tx = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"x"];
                MPSGraphTensor *ty = mps_dwt1d_multi(g, tx, (NSInteger)B, (NSInteger)W, levels, 1);
                size_t bytes = (size_t)B * W * sizeof(float);
                if (!mpsg_compile_1in_1out(m, g, tx, ty, sh, sh, in0, bytes, bytes)) {
                    mpsg_wav_free(m); return 0;
                }
                return 1;
            }
            if (kind == WVS_GPU_2D || kind == WVS_HETERO_2D_BATCH) {
                NSArray<NSNumber *> *sh = @[ @(B), @(H), @(W) ];
                MPSGraphTensor *tx = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"x"];
                MPSGraphTensor *ty = mps_dwt2d_multi(g, tx, (NSInteger)B, (NSInteger)H, (NSInteger)W, levels, 1);
                size_t bytes = (size_t)B * H * W * sizeof(float);
                if (!mpsg_compile_1in_1out(m, g, tx, ty, sh, sh, in0, bytes, bytes)) {
                    mpsg_wav_free(m); return 0;
                }
                return 1;
            }
            if (kind == WVS_HETERO_3D) {
                NSArray<NSNumber *> *sh = @[ @(D), @(H), @(W) ];
                MPSGraphTensor *tx = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"x"];
                MPSGraphTensor *ty = mps_dwt3d_multi(g, tx, (NSInteger)D, (NSInteger)H, (NSInteger)W, levels, 0);
                size_t bytes = (size_t)D * H * W * sizeof(float);
                if (!mpsg_compile_1in_1out(m, g, tx, ty, sh, sh, in0, bytes, bytes)) {
                    mpsg_wav_free(m); return 0;
                }
                return 1;
            }
            if (kind == WVS_GPU_DENOISE) {
                NSArray<NSNumber *> *sh = @[ @1, @(H), @(W) ];
                MPSGraphTensor *tx = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"x"];
                MPSGraphTensor *w = mps_dwt2d_multi(g, tx, 1, (NSInteger)H, (NSInteger)W, levels, 1);
                const NSInteger r0 = ((NSInteger)H + 1) / 2, c0 = ((NSInteger)W + 1) / 2;
                const NSInteger hh = (NSInteger)H / 2, hw = (NSInteger)W / 2;
                const NSInteger hn = hh * hw;
                MPSGraphTensor *hh1_r = [g sliceTensor:w dimension:1u start:r0 length:hh name:nil];
                MPSGraphTensor *hh1 = [g sliceTensor:hh1_r dimension:2u start:c0 length:hw name:nil];
                MPSGraphTensor *ah = [g reshapeTensor:[g absoluteWithTensor:hh1 name:nil]
                                            withShape:@[ @(hn) ] name:nil];
                MPSGraphTensor *srt = [g sortWithTensor:ah axis:0 descending:NO name:nil];
                MPSGraphTensor *m0 = [g sliceTensor:srt dimension:0u start:(hn - 1) / 2 length:1 name:nil];
                MPSGraphTensor *m1 = [g sliceTensor:srt dimension:0u start:hn / 2 length:1 name:nil];
                const double scale_k = (0.5 / WD_MAD_SCALE) * sqrt(2.0 * log((double)((size_t)H * W)));
                MPSGraphTensor *ck = [g constantWithScalar:scale_k dataType:MPSDataTypeFloat32];
                MPSGraphTensor *thr = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:m0 secondaryTensor:m1 name:nil]
                                                         secondaryTensor:ck name:nil];
                NSInteger ll_h = (NSInteger)H, ll_w = (NSInteger)W;
                for (uint32_t l = 0u; l < levels; l++) {
                    ll_h = (ll_h + 1) / 2; ll_w = (ll_w + 1) / 2;
                }
                MPSGraphTensor *ws = mps_soft_thresh_details(g, w, (NSInteger)H, (NSInteger)W, ll_h, ll_w, thr);
                MPSGraphTensor *ty = mps_idwt2d_multi(g, ws, 1, (NSInteger)H, (NSInteger)W, levels, 1);
                size_t bytes = (size_t)H * W * sizeof(float);
                if (!mpsg_compile_1in_1out(m, g, tx, ty, sh, sh, in0, bytes, bytes)) {
                    mpsg_wav_free(m); return 0;
                }
                return 1;
            }
            // WVS_GPU_CS_MRI: single-CB FISTA using native MPSGraph unitary 2D FFT
            // (init + iters * single-step + pack encoded into one MPSCommandBuffer,
            // avoiding MPSGraph's MLIR MPSMemrefDeallocation crash inside forLoop).
            m->is_csmri = 1;
            m->cs_iters = iters;
            NSArray<NSNumber *> *sh_y = @[ @(B), @(H), @(W), @2 ];
            NSArray<NSNumber *> *sh_m = @[ @1, @(H), @(W) ];
            NSArray<NSNumber *> *sh_x = @[ @(B), @(H), @(W) ];
            NSArray<NSNumber *> *sh_x1 = @[ @(B), @(H), @(W), @1 ];
            NSArray<NSNumber *> *sh_sc = @[ @1 ];
            MPSGraphFFTDescriptor *fwd_d = [MPSGraphFFTDescriptor descriptor];
            fwd_d.inverse = NO;
            fwd_d.scalingMode = MPSGraphFFTScalingModeUnitary;
            MPSGraphFFTDescriptor *inv_d = [MPSGraphFFTDescriptor descriptor];
            inv_d.inverse = YES;
            inv_d.scalingMode = MPSGraphFFTScalingModeUnitary;

            // Graph 1 (Init): (y, m) -> x0 = Re(F^*(M * y))
            MPSGraph *gi = [[MPSGraph alloc] init];
            MPSGraphTensor *iy = [gi placeholderWithShape:sh_y dataType:MPSDataTypeFloat32 name:@"y"];
            MPSGraphTensor *im = [gi placeholderWithShape:sh_m dataType:MPSDataTypeFloat32 name:@"m"];
            MPSGraphTensor *iy_re = [gi reshapeTensor:[gi sliceTensor:iy dimension:3u start:0 length:1 name:nil] withShape:sh_x name:nil];
            MPSGraphTensor *iy_im = [gi reshapeTensor:[gi sliceTensor:iy dimension:3u start:1 length:1 name:nil] withShape:sh_x name:nil];
            MPSGraphTensor *imy_c = [gi complexTensorWithRealTensor:[gi multiplicationWithPrimaryTensor:im secondaryTensor:iy_re name:nil]
                                                    imaginaryTensor:[gi multiplicationWithPrimaryTensor:im secondaryTensor:iy_im name:nil] name:nil];
            MPSGraphTensor *ix0 = [gi realPartOfTensor:[gi fastFourierTransformWithTensor:imy_c axes:@[ @1, @2 ] descriptor:inv_d name:nil] name:@"x0"];

            // Graph 2 (Step): (y, m, xk, zk, beta) -> (uk, zn)
            MPSGraphTensor *sy = [g placeholderWithShape:sh_y dataType:MPSDataTypeFloat32 name:@"y"];
            MPSGraphTensor *sm = [g placeholderWithShape:sh_m dataType:MPSDataTypeFloat32 name:@"m"];
            MPSGraphTensor *sx = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"xk"];
            MPSGraphTensor *sz = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"zk"];
            MPSGraphTensor *sbeta = [g placeholderWithShape:sh_sc dataType:MPSDataTypeFloat32 name:@"beta"];
            MPSGraphTensor *sy_re = [g reshapeTensor:[g sliceTensor:sy dimension:3u start:0 length:1 name:nil] withShape:sh_x name:nil];
            MPSGraphTensor *sy_im = [g reshapeTensor:[g sliceTensor:sy dimension:3u start:1 length:1 name:nil] withShape:sh_x name:nil];
            MPSGraphTensor *zero_im = [g constantWithScalar:0.0 shape:sh_x dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_step = [g constantWithScalar:(double)step dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_thr = [g constantWithScalar:(double)step * (double)lambda_w dataType:MPSDataTypeFloat32];
            NSInteger ll_h = (NSInteger)H, ll_w = (NSInteger)W;
            for (uint32_t l = 0u; l < levels; l++) {
                ll_h = (ll_h + 1) / 2; ll_w = (ll_w + 1) / 2;
            }
            MPSGraphTensor *zc = [g complexTensorWithRealTensor:sz imaginaryTensor:zero_im name:nil];
            MPSGraphTensor *fz = [g fastFourierTransformWithTensor:zc axes:@[ @1, @2 ] descriptor:fwd_d name:nil];
            MPSGraphTensor *fr = [g realPartOfTensor:fz name:nil];
            MPSGraphTensor *fi = [g imaginaryPartOfTensor:fz name:nil];
            MPSGraphTensor *rr = [g multiplicationWithPrimaryTensor:sm
                                                    secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sm secondaryTensor:fr name:nil]
                                                                                    secondaryTensor:sy_re name:nil] name:nil];
            MPSGraphTensor *ri = [g multiplicationWithPrimaryTensor:sm
                                                    secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sm secondaryTensor:fi name:nil]
                                                                                    secondaryTensor:sy_im name:nil] name:nil];
            MPSGraphTensor *rc = [g complexTensorWithRealTensor:rr imaginaryTensor:ri name:nil];
            MPSGraphTensor *grad = [g realPartOfTensor:[g fastFourierTransformWithTensor:rc axes:@[ @1, @2 ] descriptor:inv_d name:nil] name:nil];
            MPSGraphTensor *v = [g subtractionWithPrimaryTensor:sz
                                                secondaryTensor:[g multiplicationWithPrimaryTensor:c_step secondaryTensor:grad name:nil] name:nil];
            MPSGraphTensor *wv = mps_dwt2d_multi(g, v, (NSInteger)B, (NSInteger)H, (NSInteger)W, levels, 1);
            MPSGraphTensor *ws = mps_soft_thresh_details(g, wv, (NSInteger)H, (NSInteger)W, ll_h, ll_w, c_thr);
            MPSGraphTensor *su = mps_idwt2d_multi(g, ws, (NSInteger)B, (NSInteger)H, (NSInteger)W, levels, 1);
            MPSGraphTensor *szn = [g additionWithPrimaryTensor:su
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:sbeta
                                                                                  secondaryTensor:[g subtractionWithPrimaryTensor:su secondaryTensor:sx name:nil] name:nil] name:@"zn"];

            // Graph 3 (Pack): (xf) -> [B, H, W, 2]
            MPSGraph *gp = [[MPSGraph alloc] init];
            MPSGraphTensor *px = [gp placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"xf"];
            MPSGraphTensor *pzi = [gp constantWithScalar:0.0 shape:sh_x1 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *pout = [gp concatTensors:@[ [gp reshapeTensor:px withShape:sh_x1 name:nil], pzi ] dimension:3 name:@"x_out"];

            const size_t y_bytes = (size_t)B * H * W * 2u * sizeof(float);
            const size_t x_bytes = (size_t)B * H * W * sizeof(float);
            const size_t m_bytes = (size_t)H * W * sizeof(float);
            m->b_in0 = alloc_shared(y_bytes);
            m->b_in1 = alloc_shared(m_bytes);
            m->b_out = alloc_shared(y_bytes);
            m->cs_bx[0] = alloc_shared(x_bytes);
            m->cs_bx[1] = alloc_shared(x_bytes);
            m->cs_bz[0] = alloc_shared(x_bytes);
            m->cs_bz[1] = alloc_shared(x_bytes);
            if (!m->b_in0 || !m->b_in1 || !m->b_out || !m->cs_bx[0] ||
                !m->cs_bx[1] || !m->cs_bz[0] || !m->cs_bz[1]) {
                mpsg_wav_free(m); return 0;
            }
            memcpy(m->b_in0.contents, in0, y_bytes);
            memcpy(m->b_in1.contents, in1, m_bytes);
            m->td_in0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->b_in0 shape:sh_y dataType:MPSDataTypeFloat32];
            m->td_in1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->b_in1 shape:sh_m dataType:MPSDataTypeFloat32];
            m->td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->b_out shape:sh_y dataType:MPSDataTypeFloat32];
            for (int p = 0; p < 2; p++) {
                m->cs_tdx[p] = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->cs_bx[p] shape:sh_x dataType:MPSDataTypeFloat32];
                m->cs_tdz[p] = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->cs_bz[p] shape:sh_x dataType:MPSDataTypeFloat32];
            }
            m->cs_bbeta = [NSMutableArray arrayWithCapacity:iters];
            m->cs_tdbeta = [NSMutableArray arrayWithCapacity:iters];
            double tk = 1.0;
            for (uint32_t k = 0u; k < iters; k++) {
                double tn = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk * tk));
                float bv = (float)((tk - 1.0) / tn);
                tk = tn;
                id<MTLBuffer> bb = alloc_shared(64u);
                if (!bb) { mpsg_wav_free(m); return 0; }
                *(float *)bb.contents = bv;
                [m->cs_bbeta addObject:bb];
                [m->cs_tdbeta addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:bb shape:sh_sc dataType:MPSDataTypeFloat32]];
            }

            MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_wvs_dev];
            MPSGraphShapedType *sty = [[MPSGraphShapedType alloc] initWithShape:sh_y dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stm = [[MPSGraphShapedType alloc] initWithShape:sh_m dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stx = [[MPSGraphShapedType alloc] initWithShape:sh_x dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stsc = [[MPSGraphShapedType alloc] initWithShape:sh_sc dataType:MPSDataTypeFloat32];
            NSDictionary *ifd = @{iy : sty, im : stm};
            NSDictionary *sfd = @{sy : sty, sm : stm, sx : stx, sz : stx, sbeta : stsc};
            NSDictionary *pfd = @{px : stx};
            MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
            cd1.optimizationLevel = MPSGraphOptimizationLevel1;
            MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
            cd0.optimizationLevel = MPSGraphOptimizationLevel0;

            m->cs_init_ex1 = [gi compileWithDevice:mdev feeds:ifd targetTensors:@[ ix0 ] targetOperations:nil compilationDescriptor:cd1];
            m->cs_init_ex0 = [gi compileWithDevice:mdev feeds:ifd targetTensors:@[ ix0 ] targetOperations:nil compilationDescriptor:cd0];
            m->ex_l1 = [g compileWithDevice:mdev feeds:sfd targetTensors:@[ su, szn ] targetOperations:nil compilationDescriptor:cd1];
            m->ex_l0 = [g compileWithDevice:mdev feeds:sfd targetTensors:@[ su, szn ] targetOperations:nil compilationDescriptor:cd0];
            m->cs_pack_ex1 = [gp compileWithDevice:mdev feeds:pfd targetTensors:@[ pout ] targetOperations:nil compilationDescriptor:cd1];
            m->cs_pack_ex0 = [gp compileWithDevice:mdev feeds:pfd targetTensors:@[ pout ] targetOperations:nil compilationDescriptor:cd0];

            NSDictionary *i_in = @{iy : m->td_in0, im : m->td_in1};
            NSDictionary *i_out = @{ix0 : m->cs_tdx[0]};
            NSDictionary *p_in = @{px : m->cs_tdx[iters & 1u]};
            NSDictionary *p_out = @{pout : m->td_out};
            if (m->cs_init_ex1 && m->ex_l1 && m->cs_pack_ex1) {
                m->cs_i1_in = map_ex_tensors(m->cs_init_ex1.feedTensors, i_in);
                m->cs_i1_out = map_ex_tensors(m->cs_init_ex1.targetTensors, i_out);
                m->cs_p1_in = map_ex_tensors(m->cs_pack_ex1.feedTensors, p_in);
                m->cs_p1_out = map_ex_tensors(m->cs_pack_ex1.targetTensors, p_out);
                m->cs_s1_in = [NSMutableArray arrayWithCapacity:iters];
                m->cs_s1_out = [NSMutableArray arrayWithCapacity:iters];
                for (uint32_t k = 0u; k < iters; k++) {
                    uint32_t p = k & 1u, q = p ^ 1u;
                    MPSGraphTensorData *tz = (k == 0u) ? m->cs_tdx[0] : m->cs_tdz[p];
                    NSDictionary *sm_in = @{sy : m->td_in0, sm : m->td_in1, sx : m->cs_tdx[p], sz : tz, sbeta : m->cs_tdbeta[k]};
                    NSDictionary *sm_out = @{su : m->cs_tdx[q], szn : m->cs_tdz[q]};
                    [m->cs_s1_in addObject:map_ex_tensors(m->ex_l1.feedTensors, sm_in)];
                    [m->cs_s1_out addObject:map_ex_tensors(m->ex_l1.targetTensors, sm_out)];
                }
            }
            if (m->cs_init_ex0 && m->ex_l0 && m->cs_pack_ex0) {
                m->cs_i0_in = map_ex_tensors(m->cs_init_ex0.feedTensors, i_in);
                m->cs_i0_out = map_ex_tensors(m->cs_init_ex0.targetTensors, i_out);
                m->cs_p0_in = map_ex_tensors(m->cs_pack_ex0.feedTensors, p_in);
                m->cs_p0_out = map_ex_tensors(m->cs_pack_ex0.targetTensors, p_out);
                m->cs_s0_in = [NSMutableArray arrayWithCapacity:iters];
                m->cs_s0_out = [NSMutableArray arrayWithCapacity:iters];
                for (uint32_t k = 0u; k < iters; k++) {
                    uint32_t p = k & 1u, q = p ^ 1u;
                    MPSGraphTensorData *tz = (k == 0u) ? m->cs_tdx[0] : m->cs_tdz[p];
                    NSDictionary *sm_in = @{sy : m->td_in0, sm : m->td_in1, sx : m->cs_tdx[p], sz : tz, sbeta : m->cs_tdbeta[k]};
                    NSDictionary *sm_out = @{su : m->cs_tdx[q], szn : m->cs_tdz[q]};
                    [m->cs_s0_in addObject:map_ex_tensors(m->ex_l0.feedTensors, sm_in)];
                    [m->cs_s0_out addObject:map_ex_tensors(m->ex_l0.targetTensors, sm_out)];
                }
            }
            m->cs_init_g = gi; m->graph = g; m->cs_pack_g = gp;
            m->cs_iy = iy; m->cs_im = im; m->cs_ix0 = ix0;
            m->cs_sy = sy; m->cs_sm = sm; m->cs_sx = sx; m->cs_sz = sz;
            m->cs_sbeta = sbeta; m->cs_su = su; m->cs_szn = szn;
            m->cs_px = px; m->cs_pout = pout;
            return 1;
        } @catch (NSException *ex) {
            (void)ex;
            mpsg_wav_free(m);
            return 0;
        }
    }
}

static bm_status mpsg_wav_run(mpsg_wav_ctx *m, wavvs_cand cand)
{
    @autoreleasepool {
        @try {
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_wvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            if (m->is_csmri) {
                if (cand == WC_MPSG_EX_L1 || cand == WC_MPSG_EX_L0) {
                    int l1 = (cand == WC_MPSG_EX_L1);
                    MPSGraphExecutable *ei = l1 ? m->cs_init_ex1 : m->cs_init_ex0;
                    MPSGraphExecutable *es = l1 ? m->ex_l1 : m->ex_l0;
                    MPSGraphExecutable *ep = l1 ? m->cs_pack_ex1 : m->cs_pack_ex0;
                    NSArray *ii = l1 ? m->cs_i1_in : m->cs_i0_in;
                    NSArray *io = l1 ? m->cs_i1_out : m->cs_i0_out;
                    NSArray *pi = l1 ? m->cs_p1_in : m->cs_p0_in;
                    NSArray *po = l1 ? m->cs_p1_out : m->cs_p0_out;
                    NSArray *si = l1 ? m->cs_s1_in : m->cs_s0_in;
                    NSArray *so = l1 ? m->cs_s1_out : m->cs_s0_out;
                    if (!ei || !es || !ep || !ii || !io || !pi || !po || !si || !so)
                        return BM_ERR_UNSUPPORTED;
                    MPSGraphExecutableExecutionDescriptor *ed = [[MPSGraphExecutableExecutionDescriptor alloc] init];
                    [ei encodeToCommandBuffer:mcb inputsArray:ii resultsArray:io executionDescriptor:ed];
                    for (uint32_t k = 0u; k < m->cs_iters; k++) {
                        [es encodeToCommandBuffer:mcb inputsArray:si[k] resultsArray:so[k] executionDescriptor:ed];
                    }
                    [ep encodeToCommandBuffer:mcb inputsArray:pi resultsArray:po executionDescriptor:ed];
                } else {
                    MPSGraphExecutionDescriptor *ed = [[MPSGraphExecutionDescriptor alloc] init];
                    MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
                    cd.optimizationLevel = (cand == WC_MPSG_L1) ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
                    ed.compilationDescriptor = cd;
                    [m->cs_init_g encodeToCommandBuffer:mcb
                                                  feeds:@{m->cs_iy : m->td_in0, m->cs_im : m->td_in1}
                                       targetOperations:nil
                                      resultsDictionary:@{m->cs_ix0 : m->cs_tdx[0]}
                                    executionDescriptor:ed];
                    for (uint32_t k = 0u; k < m->cs_iters; k++) {
                        uint32_t p = k & 1u, q = p ^ 1u;
                        MPSGraphTensorData *tz = (k == 0u) ? m->cs_tdx[0] : m->cs_tdz[p];
                        [m->graph encodeToCommandBuffer:mcb
                                                  feeds:@{
                                                      m->cs_sy : m->td_in0, m->cs_sm : m->td_in1,
                                                      m->cs_sx : m->cs_tdx[p], m->cs_sz : tz,
                                                      m->cs_sbeta : m->cs_tdbeta[k]
                                                  }
                                       targetOperations:nil
                                      resultsDictionary:@{
                                          m->cs_su : m->cs_tdx[q], m->cs_szn : m->cs_tdz[q]
                                      }
                                    executionDescriptor:ed];
                    }
                    [m->cs_pack_g encodeToCommandBuffer:mcb
                                                  feeds:@{m->cs_px : m->cs_tdx[m->cs_iters & 1u]}
                                       targetOperations:nil
                                      resultsDictionary:@{m->cs_pout : m->td_out}
                                    executionDescriptor:ed];
                }
                return wait_mps_cb(mcb);
            }
            if (cand == WC_MPSG_EX_L1 || cand == WC_MPSG_EX_L0) {
                MPSGraphExecutable *ex = (cand == WC_MPSG_EX_L1) ? m->ex_l1 : m->ex_l0;
                NSArray *inA = (cand == WC_MPSG_EX_L1) ? m->ex1_in : m->ex0_in;
                NSArray *outA = (cand == WC_MPSG_EX_L1) ? m->ex1_out : m->ex0_out;
                if (!ex || !inA || !outA) return BM_ERR_UNSUPPORTED;
                MPSGraphExecutableExecutionDescriptor *ed = [[MPSGraphExecutableExecutionDescriptor alloc] init];
                [ex encodeToCommandBuffer:mcb inputsArray:inA resultsArray:outA executionDescriptor:ed];
            } else {
                MPSGraphExecutionDescriptor *ed = [[MPSGraphExecutionDescriptor alloc] init];
                MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
                cd.optimizationLevel = (cand == WC_MPSG_L1) ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
                ed.compilationDescriptor = cd;
                NSDictionary *feeds = (m->t_in1 != nil)
                    ? @{m->t_in0 : m->td_in0, m->t_in1 : m->td_in1}
                    : @{m->t_in0 : m->td_in0};
                [m->graph encodeToCommandBuffer:mcb
                                          feeds:feeds
                               targetOperations:nil
                              resultsDictionary:@{m->t_out : m->td_out}
                            executionDescriptor:ed];
            }
            return wait_mps_cb(mcb);
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_GPU;
        }
    }
}

// ---------------------------------------------------------------------------
// Synthetic Phantom & k-space Generators (for Denoise & CS-MRI)
// ---------------------------------------------------------------------------

static void gen_mri_phantom(float *img, uint32_t H, uint32_t W)
{
    static const double ell[6][6] = {
        { 0.00,  0.00, 0.69, 0.92,  0.0,  1.00},
        { 0.00, -0.02, 0.62, 0.84,  0.0, -0.60},
        { 0.22,  0.00, 0.11, 0.31, -0.3, -0.25},
        {-0.22,  0.00, 0.16, 0.41,  0.3, -0.25},
        { 0.00,  0.35, 0.21, 0.25,  0.0,  0.30},
        { 0.00, -0.20, 0.12, 0.12,  0.0,  0.40},
    };
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t r0 = (uint32_t)(((uint64_t)H * tid) / WAVVS_CPU_THREADS);
        uint32_t r1 = (uint32_t)(((uint64_t)H * (tid + 1u)) / WAVVS_CPU_THREADS);
        for (uint32_t r = r0; r < r1; r++) {
            double y = (2.0 * ((double)r + 0.5) / (double)H) - 1.0;
            for (uint32_t c = 0u; c < W; c++) {
                double x = (2.0 * ((double)c + 0.5) / (double)W) - 1.0;
                double v = 0.0;
                for (int e = 0; e < 6; e++) {
                    double dx = x - ell[e][0], dy = y - ell[e][1];
                    double ca = cos(ell[e][4]), sa = sin(ell[e][4]);
                    double u = (dx * ca + dy * sa) / ell[e][2];
                    double w = (-dx * sa + dy * ca) / ell[e][3];
                    if (u * u + w * w <= 1.0) v += ell[e][5];
                }
                if (v < 0.0) v = 0.0;
                img[(size_t)r * W + c] = (float)v;
            }
        }
    });
}

static void gen_vd_mask_4x(float *mask, uint32_t H, uint32_t W, uint64_t seed)
{
    memset(mask, 0, (size_t)H * W * sizeof(float));
    uint64_t rng = seed;
    const uint32_t target = (H * W) / 4u;
    uint32_t kept = 0u;
    const uint32_t rh = H / 8u > 2u ? H / 8u : 2u;
    const uint32_t rw = W / 8u > 2u ? W / 8u : 2u;
    for (uint32_t r = 0u; r < H; r++) {
        uint32_t dr = r <= H / 2u ? r : (H - r);
        for (uint32_t c = 0u; c < W; c++) {
            uint32_t dc = c <= W / 2u ? c : (W - c);
            if (dr < rh && dc < rw) {
                mask[(size_t)r * W + c] = 1.0f;
                kept++;
            }
        }
    }
    while (kept < target) {
        uint32_t r = (uint32_t)(sm64(&rng) % H);
        uint32_t c = (uint32_t)(sm64(&rng) % W);
        double dr = (double)(r <= H / 2u ? r : (H - r)) / (double)(H / 2u);
        double dc = (double)(c <= W / 2u ? c : (W - c)) / (double)(W / 2u);
        double p = exp(-2.5 * (dr * dr + dc * dc));
        if (mask[(size_t)r * W + c] == 0.0f && rng_f01(&rng) < p + 0.08) {
            mask[(size_t)r * W + c] = 1.0f;
            kept++;
        }
    }
}

// ---------------------------------------------------------------------------
// Case State, Sample, Release, & Prepare
// ---------------------------------------------------------------------------

typedef struct wavvs_state {
    wavvs_kind kind;
    wavvs_cand base_cand;
    bm_gpu_wavelet *ours;
    bm_wavelet_1d_desc d1;
    bm_wavelet_2d_desc d2;
    bm_wavelet_3d_desc d3;
    bm_wavelet_denoise_2d_desc dd;
    bm_wavelet_cs_mri_desc dm;
    size_t out_count;
    // Ours Metal buffers
    id<MTLBuffer> b_in0, b_in1, b_out;
    // Base CPU buffers + pre-allocated scratch
    float *h_in0, *h_in1, *h_out;
    vdsp_base_ctx vdsp;
    // Base MPSGraph
    mpsg_wav_ctx mpsg;
    int has_mpsg;
} wavvs_state;

static void wavvs_release(void *vp)
{
    wavvs_state *st = (wavvs_state *)vp;
    if (!st) return;
    bm_gpu_wavelet_free(st->ours);
    st->b_in0 = nil; st->b_in1 = nil; st->b_out = nil;
    free(st->h_in0); free(st->h_in1); free(st->h_out);
    vdsp_base_free(&st->vdsp);
    mpsg_wav_free(&st->mpsg);
    free(st);
}

static bm_status run_ours_once(wavvs_state *st)
{
    switch (st->kind) {
    case WVS_HETERO_1D:
        return bm_gpu_wavelet_dwt_1d_f32(st->ours, &st->d1,
                                         (__bridge void *)st->b_in0,
                                         (__bridge void *)st->b_out, NULL, NULL);
    case WVS_GPU_2D:
    case WVS_HETERO_2D_BATCH:
        return bm_gpu_wavelet_dwt_2d_f32(st->ours, &st->d2,
                                         (__bridge void *)st->b_in0,
                                         (__bridge void *)st->b_out, NULL, NULL);
    case WVS_HETERO_3D:
        return bm_gpu_wavelet_dwt_3d_f32(st->ours, &st->d3,
                                         (__bridge void *)st->b_in0,
                                         (__bridge void *)st->b_out, NULL, NULL);
    case WVS_GPU_DENOISE:
        return bm_gpu_wavelet_denoise_2d_f32(
            st->ours, &st->dd, (__bridge void *)st->b_in0,
            (__bridge void *)st->b_out, NULL, NULL);
    case WVS_GPU_CS_MRI:
        return bm_gpu_wavelet_cs_mri_f32(
            st->ours, &st->dm, (__bridge void *)st->b_in0,
            (__bridge void *)st->b_in1, NULL, (__bridge void *)st->b_out, NULL,
            NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(wavvs_state *st, wavvs_cand c)
{
    if (c >= WC_MPSG_L1 && c <= WC_MPSG_EX_L0) {
        if (!st->has_mpsg) return BM_ERR_UNSUPPORTED;
        return mpsg_wav_run(&st->mpsg, c);
    }
    switch (st->kind) {
    case WVS_HETERO_1D:
        vdsp_run_1d(&st->vdsp, st->h_in0, st->h_out, st->d1.batch, st->d1.n,
                    st->d1.levels, 1);
        return BM_OK;
    case WVS_GPU_2D:
    case WVS_HETERO_2D_BATCH:
        vdsp_run_2d_batch(&st->vdsp, st->h_in0, st->h_out, st->d2.batch,
                          st->d2.height, st->d2.width, st->d2.levels, 1);
        return BM_OK;
    case WVS_HETERO_3D:
        vdsp_run_3d(&st->vdsp, st->h_in0, st->h_out, st->d3.depth,
                    st->d3.height, st->d3.width, st->d3.levels, 0);
        return BM_OK;
    case WVS_GPU_DENOISE:
        vdsp_run_denoise2d(&st->vdsp, st->h_in0, st->h_out, st->dd.height,
                           st->dd.width, st->dd.levels);
        return BM_OK;
    case WVS_GPU_CS_MRI:
        vdsp_run_csmri(&st->vdsp, &st->dm, st->h_in0, st->h_in1, st->h_out);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static const char *cand_name(wavvs_kind kind, wavvs_cand c)
{
    switch (c) {
    case WC_VDSP_GCD_10C:
        return kind == WVS_GPU_CS_MRI ? "10c.vDSP_fft" : "10c.vDSP";
    case WC_MPSG_L1: return "MPSG.L1.ev";
    case WC_MPSG_L0: return "MPSG.L0.ev";
    case WC_MPSG_EX_L1: return "MPSG.exL1.ev";
    case WC_MPSG_EX_L0: return "MPSG.exL0.ev";
    }
    return "unknown";
}

static bm_status wavvs_sample(void *vp, int side, uint32_t calls, uint64_t *ns)
{
    wavvs_state *st = (wavvs_state *)vp;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static int parse_kind(const char *name, wavvs_kind *out)
{
    if (strcmp(name, "wavelet.hetero.dwt1d_cdf97.f32") == 0) {
        *out = WVS_HETERO_1D; return 1;
    }
    if (strcmp(name, "gpu.wavelet.dwt2d_cdf97.f32") == 0) {
        *out = WVS_GPU_2D; return 1;
    }
    if (strcmp(name, "wavelet.hetero.dwt2d_batch.f32") == 0) {
        *out = WVS_HETERO_2D_BATCH; return 1;
    }
    if (strcmp(name, "wavelet.hetero.dwt3d_cdf53.f32") == 0) {
        *out = WVS_HETERO_3D; return 1;
    }
    if (strcmp(name, "gpu.wavelet.denoise2d.f32") == 0) {
        *out = WVS_GPU_DENOISE; return 1;
    }
    if (strcmp(name, "gpu.wavelet.cs_mri.f32") == 0) {
        *out = WVS_GPU_CS_MRI; return 1;
    }
    return 0;
}

static uint32_t log2_u32(uint32_t v)
{
    uint32_t r = 0u;
    while (v > 1u) { v >>= 1u; r++; }
    return r;
}

bm_status vs_wavelet_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    wavvs_kind kind;
    if (!parse_kind(request->name, &kind)) {
        snprintf(message, message_size, "unknown wavelet case %s", request->name);
        return BM_ERR_ARG;
    }
    bm_status ms = wvs_open_metal(message, message_size);
    if (ms != BM_OK) return ms;

    wavvs_state *st = (wavvs_state *)calloc(1u, sizeof(wavvs_state));
    if (!st) {
        snprintf(message, message_size, "OOM allocating wavelet state");
        return BM_ERR_MEMORY;
    }
    st->kind = kind;

    bm_wavelet_mode mode = (kind == WVS_HETERO_1D || kind == WVS_HETERO_2D_BATCH ||
                            kind == WVS_HETERO_3D)
                               ? BM_WAVELET_HETERO
                               : BM_WAVELET_GPU;
    char cmsg[256] = {0};
    bm_status cs = bm_gpu_wavelet_create((__bridge void *)g_wvs_dev,
                                         (__bridge void *)g_wvs_q, mode,
                                         &st->ours, cmsg, sizeof cmsg);
    if (cs != BM_OK) {
        snprintf(message, message_size, "bm_gpu_wavelet_create failed: %s", cmsg);
        wavvs_release(st);
        return cs;
    }

    uint32_t B = 1u, D = 1u, H = 1u, W = 1u, levels = 4u, iters = 0u;
    size_t in0_elems = 0u, in1_elems = 0u, out_elems = 0u;
    double tol_rel = 1e-4, tol_abs = 1e-3;

    if (kind == WVS_HETERO_1D) {
        if (request->dim_count != 2 || request->dims[0] < 1u || request->dims[1] < 16u) {
            snprintf(message, message_size, "expect BxN (N>=16)");
            wavvs_release(st); return BM_ERR_ARG;
        }
        B = (uint32_t)request->dims[0];
        W = (uint32_t)request->dims[1];
        uint32_t ml = bm_wavelet_max_levels(W);
        levels = ml < 4u ? ml : 4u;
        st->d1 = (bm_wavelet_1d_desc){B, W, levels, BM_WAVELET_CDF97,
                                      BM_WAVELET_SYMMETRIC, 0u};
        in0_elems = out_elems = (size_t)B * W;
        pair->bytes = 2.0 * (double)in0_elems * 4.0;
        double fl = 0.0;
        uint32_t cn = W;
        for (uint32_t l = 0u; l < levels; l++) { fl += 6.0 * (double)cn; cn = (cn + 1u) / 2u; }
        pair->flops = (double)B * fl;
    } else if (kind == WVS_GPU_2D || kind == WVS_HETERO_2D_BATCH) {
        if (kind == WVS_GPU_2D) {
            if (request->dim_count != 2 || request->dims[0] < 16u || request->dims[1] < 16u) {
                snprintf(message, message_size, "expect HxW (H,W>=16)");
                wavvs_release(st); return BM_ERR_ARG;
            }
            B = 1u; H = (uint32_t)request->dims[0]; W = (uint32_t)request->dims[1];
        } else {
            if (request->dim_count != 3 || request->dims[0] < 1u ||
                request->dims[1] < 16u || request->dims[2] < 16u) {
                snprintf(message, message_size, "expect BxHxW (H,W>=16)");
                wavvs_release(st); return BM_ERR_ARG;
            }
            B = (uint32_t)request->dims[0];
            H = (uint32_t)request->dims[1];
            W = (uint32_t)request->dims[2];
        }
        uint32_t ml = bm_wavelet_max_levels(H < W ? H : W);
        levels = ml < 4u ? ml : 4u;
        st->d2 = (bm_wavelet_2d_desc){B, H, W, levels, BM_WAVELET_CDF97,
                                      BM_WAVELET_SYMMETRIC, 0u};
        in0_elems = out_elems = (size_t)B * H * W;
        pair->bytes = 2.0 * (double)in0_elems * 4.0;
        double fl = 0.0;
        uint32_t ch = H, cw = W;
        for (uint32_t l = 0u; l < levels; l++) {
            fl += 12.0 * (double)ch * (double)cw;
            ch = (ch + 1u) / 2u; cw = (cw + 1u) / 2u;
        }
        pair->flops = (double)B * fl;
    } else if (kind == WVS_HETERO_3D) {
        if (request->dim_count != 3 || request->dims[0] < 8u ||
            request->dims[1] < 8u || request->dims[2] < 8u) {
            snprintf(message, message_size, "expect DxHxW (D,H,W>=8)");
            wavvs_release(st); return BM_ERR_ARG;
        }
        B = 1u;
        D = (uint32_t)request->dims[0];
        H = (uint32_t)request->dims[1];
        W = (uint32_t)request->dims[2];
        uint32_t mn = D < H ? D : H; if (W < mn) mn = W;
        uint32_t ml = bm_wavelet_max_levels(mn);
        levels = ml < 3u ? ml : 3u;
        st->d3 = (bm_wavelet_3d_desc){1u, D, H, W, levels, BM_WAVELET_CDF53,
                                      BM_WAVELET_SYMMETRIC, 0u};
        in0_elems = out_elems = (size_t)D * H * W;
        pair->bytes = 2.0 * (double)in0_elems * 4.0;
        double fl = 0.0;
        uint32_t cd = D, ch = H, cw = W;
        for (uint32_t l = 0u; l < levels; l++) {
            fl += 9.0 * (double)cd * (double)ch * (double)cw;
            cd = (cd + 1u) / 2u; ch = (ch + 1u) / 2u; cw = (cw + 1u) / 2u;
        }
        pair->flops = fl;
    } else if (kind == WVS_GPU_DENOISE) {
        if (request->dim_count != 2 || request->dims[0] < 16u || request->dims[1] < 16u) {
            snprintf(message, message_size, "expect HxW (H,W>=16)");
            wavvs_release(st); return BM_ERR_ARG;
        }
        B = 1u; H = (uint32_t)request->dims[0]; W = (uint32_t)request->dims[1];
        uint32_t ml = bm_wavelet_max_levels(H < W ? H : W);
        levels = ml < 4u ? ml : 4u;
        st->dd = (bm_wavelet_denoise_2d_desc){
            1u, H, W, levels, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
            BM_WAVELET_THRESH_SOFT, BM_WAVELET_SHRINK_VISUSHRINK, 0.0f, 0.0f, 0u};
        in0_elems = out_elems = (size_t)H * W;
        tol_rel = 1e-3; tol_abs = 2e-3;
        pair->bytes = 2.0 * (double)in0_elems * 4.0;
        double fl = 0.0;
        uint32_t ch = H, cw = W;
        for (uint32_t l = 0u; l < levels; l++) {
            fl += 24.0 * (double)ch * (double)cw;
            ch = (ch + 1u) / 2u; cw = (cw + 1u) / 2u;
        }
        pair->flops = fl + 4.0 * (double)in0_elems;
    } else {
        // WVS_GPU_CS_MRI: HxWxIters or BxHxWxIters
        if (request->dim_count == 3) {
            B = 1u;
            H = (uint32_t)request->dims[0];
            W = (uint32_t)request->dims[1];
            iters = (uint32_t)request->dims[2];
        } else if (request->dim_count == 4) {
            B = (uint32_t)request->dims[0];
            H = (uint32_t)request->dims[1];
            W = (uint32_t)request->dims[2];
            iters = (uint32_t)request->dims[3];
        } else {
            snprintf(message, message_size, "expect HxWxIters or BxHxWxIters");
            wavvs_release(st); return BM_ERR_ARG;
        }
        if (B < 1u || H < 16u || W < 16u || (H & (H - 1u)) != 0u ||
            (W & (W - 1u)) != 0u || iters < 1u) {
            snprintf(message, message_size, "CS-MRI needs power-of-2 H,W>=16 and iters>=1");
            wavvs_release(st); return BM_ERR_ARG;
        }
        uint32_t ml = bm_wavelet_max_levels(H < W ? H : W);
        levels = ml < 3u ? ml : 3u;
        st->dm = (bm_wavelet_cs_mri_desc){
            B, H, W, levels, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC, iters,
            0u, 0.005f, 0.0f, 1.0f, BM_WAVELET_CS_MRI_REAL_PROJ};
        in0_elems = out_elems = (size_t)B * H * W * 2u;
        in1_elems = (size_t)H * W;
        tol_rel = 2e-3; tol_abs = 2e-3;
        const double hw = (double)H * (double)W;
        const double fft_fl = 5.0 * hw * (log2((double)H) + log2((double)W));
        pair->bytes = (double)B * (double)iters * hw * 24.0;
        pair->flops = (double)B * (double)iters * (2.0 * fft_fl + 32.0 * hw);
    }
    st->out_count = out_elems;

    // Enforce strict <= 6 GiB RAM cap before allocating!
    uint64_t est_ram = (uint64_t)in0_elems * 4ull * 7ull +
                       (uint64_t)out_elems * 8ull +
                       (uint64_t)in1_elems * 4ull * 4ull;
    if (est_ram > WAVVS_MAX_RAM_BYTES) {
        snprintf(message, message_size, "requested shape exceeds 6 GiB RAM cap");
        wavvs_release(st);
        return BM_ERR_MEMORY;
    }

    st->b_in0 = alloc_shared(in0_elems * sizeof(float));
    st->b_out = alloc_shared(out_elems * sizeof(float));
    st->h_in0 = (float *)malloc(in0_elems * sizeof(float));
    st->h_out = (float *)malloc(out_elems * sizeof(float));
    if (in1_elems > 0u) {
        st->b_in1 = alloc_shared(in1_elems * sizeof(float));
        st->h_in1 = (float *)malloc(in1_elems * sizeof(float));
    }
    if (!st->b_in0 || !st->b_out || !st->h_in0 || !st->h_out ||
        (in1_elems > 0u && (!st->b_in1 || !st->h_in1))) {
        snprintf(message, message_size, "OOM allocating wavelet buffers");
        wavvs_release(st);
        return BM_ERR_MEMORY;
    }

    // Populate deterministic inputs
    if (kind == WVS_GPU_DENOISE) {
        gen_mri_phantom(st->h_in0, H, W);
        uint64_t rng = 0xD3A0127ULL ^ ((uint64_t)H << 16) ^ W;
        for (size_t i = 0u; i < in0_elems; i++) {
            double g = 0.0;
            for (int k = 0; k < 4; k++) g += rng_sym(&rng, 1.0);
            st->h_in0[i] += (float)(g * 0.06);
        }
    } else if (kind == WVS_GPU_CS_MRI) {
        gen_vd_mask_4x(st->h_in1, H, W, 0xC5127ULL ^ ((uint64_t)H << 12) ^ W);
        const size_t HW = (size_t)H * W;
        float *ph = (float *)malloc(HW * sizeof(float));
        double *kr = (double *)malloc(HW * sizeof(double));
        double *ki = (double *)calloc(HW, sizeof(double));
        double *cr = (double *)malloc((size_t)(H > W ? H : W) * sizeof(double));
        double *ci = (double *)malloc((size_t)(H > W ? H : W) * sizeof(double));
        if (!ph || !kr || !ki || !cr || !ci) {
            free(ph); free(kr); free(ki); free(cr); free(ci);
            snprintf(message, message_size, "OOM generating CS-MRI k-space");
            wavvs_release(st); return BM_ERR_MEMORY;
        }
        gen_mri_phantom(ph, H, W);
        for (size_t i = 0u; i < HW; i++) kr[i] = (double)ph[i];
        ref_fft2d_d(kr, ki, cr, ci, H, W, -1);
        for (uint32_t b = 0u; b < B; b++) {
            float sc = 1.0f + 0.05f * (float)(b % 5u);
            float *yb = st->h_in0 + (size_t)b * HW * 2u;
            for (size_t i = 0u; i < HW; i++) {
                yb[2u * i] = (float)(st->h_in1[i] * kr[i] * sc);
                yb[2u * i + 1u] = (float)(st->h_in1[i] * ki[i] * sc);
            }
        }
        free(ph); free(kr); free(ki); free(cr); free(ci);
        memcpy(st->b_in1.contents, st->h_in1, in1_elems * sizeof(float));
    } else {
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        size_t tot = in0_elems;
        float *dst = st->h_in0;
        dispatch_apply(WAVVS_CPU_THREADS, dq, ^(size_t tid) {
            size_t i0 = (tot * tid) / WAVVS_CPU_THREADS;
            size_t i1 = (tot * (tid + 1u)) / WAVVS_CPU_THREADS;
            uint64_t rng = 0x57A0127ULL + (uint64_t)tid * 0x9E3779B97F4A7C15ULL;
            for (size_t i = i0; i < i1; i++) dst[i] = (float)rng_sym(&rng, 2.0);
        });
    }
    memcpy(st->b_in0.contents, st->h_in0, in0_elems * sizeof(float));

    // Pre-allocate ALL vDSP/GCD scratch strictly outside timing!
    {
        uint32_t mx = W;
        if (H > mx) mx = H;
        if (D > mx) mx = D;
        st->vdsp.t_scr_len = (size_t)mx * 3u + 16u;
        for (uint32_t t = 0u; t < WAVVS_CPU_THREADS; t++) {
            st->vdsp.t_scr[t] = (float *)malloc(st->vdsp.t_scr_len * sizeof(float));
            if (!st->vdsp.t_scr[t]) {
                snprintf(message, message_size, "OOM allocating vDSP thread scratch");
                wavvs_release(st); return BM_ERR_MEMORY;
            }
        }
        if (kind == WVS_GPU_DENOISE) {
            st->vdsp.hh1_len = (size_t)(H / 2u) * (W / 2u);
            st->vdsp.hh1_buf = (float *)malloc(st->vdsp.hh1_len * sizeof(float));
            if (!st->vdsp.hh1_buf) {
                snprintf(message, message_size, "OOM allocating HH1 sort scratch");
                wavvs_release(st); return BM_ERR_MEMORY;
            }
        }
        if (kind == WVS_GPU_CS_MRI) {
            const size_t HW = (size_t)H * W;
            const size_t mult = (B >= 4u) ? WAVVS_CPU_THREADS : 1u;
            st->vdsp.log2_h = log2_u32(H);
            st->vdsp.log2_w = log2_u32(W);
            vDSP_Length lmx = st->vdsp.log2_h > st->vdsp.log2_w ? st->vdsp.log2_h
                                                                 : st->vdsp.log2_w;
            st->vdsp.fft_setup = vDSP_create_fftsetup(lmx, kFFTRadix2);
            st->vdsp.cs_xr = (float *)malloc(mult * HW * sizeof(float));
            st->vdsp.cs_zr = (float *)malloc(mult * HW * sizeof(float));
            st->vdsp.cs_ur = (float *)malloc(mult * HW * sizeof(float));
            st->vdsp.cs_kr = (float *)malloc(mult * HW * sizeof(float));
            st->vdsp.cs_ki = (float *)malloc(mult * HW * sizeof(float));
            st->vdsp.cs_fft_len = mx > 16u ? mx : 16u;
            int ok = (st->vdsp.fft_setup && st->vdsp.cs_xr && st->vdsp.cs_zr &&
                      st->vdsp.cs_ur && st->vdsp.cs_kr && st->vdsp.cs_ki);
            for (uint32_t t = 0u; t < WAVVS_CPU_THREADS && ok; t++) {
                st->vdsp.cs_fft_tr[t] = (float *)malloc(st->vdsp.cs_fft_len * sizeof(float));
                st->vdsp.cs_fft_ti[t] = (float *)malloc(st->vdsp.cs_fft_len * sizeof(float));
                if (!st->vdsp.cs_fft_tr[t] || !st->vdsp.cs_fft_ti[t]) ok = 0;
            }
            if (!ok) {
                snprintf(message, message_size, "OOM allocating vDSP CS-MRI workspace");
                wavvs_release(st); return BM_ERR_MEMORY;
            }
        }
    }

    // Build MPSGraph baseline candidates (L1 / L0 / exL1 / exL0 + .ev)
    st->has_mpsg = mpsg_build_case(&st->mpsg, kind, B, D, H, W, levels, iters,
                                   st->dm.lambda_w, st->dm.step_size, st->h_in0,
                                   st->h_in1);

    // Compute 100%-element pure-double reference (parallel + atomic ref_oom)
    double *ref = (double *)malloc(out_elems * sizeof(double));
    if (!ref) {
        snprintf(message, message_size, "OOM allocating pure-double reference");
        wavvs_release(st); return BM_ERR_MEMORY;
    }
    int ref_ok = 0;
    switch (kind) {
    case WVS_HETERO_1D:
        ref_ok = ref_dwt1d_parallel(st->h_in0, ref, B, W, levels, 1);
        break;
    case WVS_GPU_2D:
    case WVS_HETERO_2D_BATCH:
        ref_ok = ref_dwt2d_batch_parallel(st->h_in0, ref, B, H, W, levels, 1);
        break;
    case WVS_HETERO_3D:
        ref_ok = ref_dwt3d_parallel(st->h_in0, ref, D, H, W, levels, 0);
        break;
    case WVS_GPU_DENOISE:
        ref_ok = ref_denoise2d_parallel(st->h_in0, ref, H, W, levels);
        break;
    case WVS_GPU_CS_MRI:
        ref_ok = ref_csmri_parallel(&st->dm, st->h_in0, st->h_in1, ref);
        break;
    }
    if (!ref_ok) {
        free(ref);
        snprintf(message, message_size, "OOM building pure-double reference");
        wavvs_release(st); return BM_ERR_MEMORY;
    }

    // Verify Ours (100%-element strict && check + --corrupt ours)
    bm_status os = run_ours_once(st);
    if (os != BM_OK) {
        free(ref);
        snprintf(message, message_size, "ours failed (%s)", bm_status_str(os));
        wavvs_release(st); return os;
    }
    {
        float *op = (float *)st->b_out.contents;
        if (request->corrupt == VS_OURS) op[0] = NAN;
        int pass = 0;
        double rl = 0.0, ma = 0.0;
        check_vec_strict(op, ref, out_elems, tol_rel, tol_abs, &pass, &rl, &ma);
        pair->check_pass[VS_OURS] = pass;
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "rel=%.2e max=%.2e", rl, ma);
    }

    // Trial & verify all base candidates; pick fastest passing baseline!
    wavvs_cand cands[WAVVS_MAX_CANDS];
    int ncands = 0;
    cands[ncands++] = WC_VDSP_GCD_10C;
    if (st->has_mpsg) {
        cands[ncands++] = WC_MPSG_L1;
        cands[ncands++] = WC_MPSG_L0;
        const int has_ex1 = st->mpsg.is_csmri
            ? (st->mpsg.cs_init_ex1 && st->mpsg.ex_l1 && st->mpsg.cs_pack_ex1 &&
               st->mpsg.cs_s1_in && st->mpsg.cs_s1_out)
            : (st->mpsg.ex_l1 && st->mpsg.ex1_in && st->mpsg.ex1_out);
        const int has_ex0 = st->mpsg.is_csmri
            ? (st->mpsg.cs_init_ex0 && st->mpsg.ex_l0 && st->mpsg.cs_pack_ex0 &&
               st->mpsg.cs_s0_in && st->mpsg.cs_s0_out)
            : (st->mpsg.ex_l0 && st->mpsg.ex0_in && st->mpsg.ex0_out);
        if (has_ex1) cands[ncands++] = WC_MPSG_EX_L1;
        if (has_ex0) cands[ncands++] = WC_MPSG_EX_L0;
    }

    double best_shown = INFINITY;
    int best_idx = -1, best_pass = 0;
    char best_chk[160] = "no passing baseline";
    size_t tpos = 0u;
    pair->trials[0] = '\0';

    for (int ci = 0; ci < ncands; ci++) {
        wavvs_cand c = cands[ci];
        bm_status bs = run_base_cand(st, c);
        int c_pass = 0;
        char c_chk[160] = "failed";
        if (bs == BM_OK) {
            int is_m = (c >= WC_MPSG_L1 && c <= WC_MPSG_EX_L0);
            float *bp = is_m ? (float *)st->mpsg.b_out.contents : st->h_out;
            if (request->corrupt == VS_BASE) bp[0] = NAN;
            double rl = 0.0, ma = 0.0;
            check_vec_strict(bp, ref, out_elems, tol_rel, tol_abs, &c_pass, &rl, &ma);
            snprintf(c_chk, sizeof c_chk, "rel=%.2e max=%.2e", rl, ma);
        }
        double med_ns = INFINITY;
        if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
            uint64_t w0 = bm_cpu_now_ns();
            int w_runs = 0;
            while (w_runs < 1 ||
                   (bm_cpu_now_ns() - w0 < WAVVS_TRIAL_WARM_NS && w_runs < 3)) {
                if (run_base_cand(st, c) != BM_OK) break;
                w_runs++;
            }
            double samples[WAVVS_TRIAL_SAMPLES];
            int ok_s = 1;
            for (int r = 0; r < WAVVS_TRIAL_SAMPLES; r++) {
                uint64_t t0 = bm_cpu_now_ns();
                if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                uint64_t t1 = bm_cpu_now_ns();
                samples[r] = (double)(t1 - t0);
            }
            if (ok_s) {
                qsort(samples, WAVVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                med_ns = samples[WAVVS_TRIAL_SAMPLES / 2];
            }
        }
        const char *cname = cand_name(kind, c);
        if (tpos + 32u < sizeof pair->trials) {
            int nwr = snprintf(pair->trials + tpos, sizeof pair->trials - tpos,
                               "%s%s=%.4g", tpos > 0u ? " " : "", cname,
                               isfinite(med_ns) ? med_ns : INFINITY);
            if (nwr > 0) tpos += (size_t)nwr;
        }
        double sh = isfinite(med_ns) ? shown_4g(med_ns) : INFINITY;
        if ((c_pass && (!best_pass || sh < best_shown)) ||
            (best_idx < 0) ||
            (request->corrupt == VS_BASE && sh < best_shown)) {
            best_shown = sh;
            best_idx = ci;
            best_pass = c_pass;
            snprintf(best_chk, sizeof best_chk, "%s", c_chk);
        }
    }

    free(ref);

    if (best_idx < 0) {
        snprintf(message, message_size, "no baseline candidate succeeded");
        wavvs_release(st);
        return BM_ERR_UNSUPPORTED;
    }
    st->base_cand = cands[best_idx];
    // Free unused MPSGraph buffers if CPU baseline won to keep RAM minimal
    if (st->base_cand == WC_VDSP_GCD_10C) {
        mpsg_wav_free(&st->mpsg);
        st->has_mpsg = 0;
    }
    snprintf(pair->base_call, sizeof pair->base_call, "%s",
             cand_name(kind, st->base_cand));
    pair->check_pass[VS_BASE] = best_pass;
    snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);
    pair->calls = 1u;
    pair->state = st;
    pair->sample = wavvs_sample;
    pair->release = wavvs_release;
    return BM_OK;
}
