// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/nufft.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define NUFFT_VS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define NUFFT_VS_PARTS 10u
#define NUFFT_VS_TRIAL_SAMPLES 3
#define NUFFT_VS_TRIAL_WARM_NS 8000000ull
#define NUFFT_VS_SPIN_TIMEOUT_NS 15000000000ull
#define NUFFT_VS_SETTLE_CALLS 8
#define NUFFT_VS_WIDTH 8u
#define NUFFT_VS_PM_ITERS 8u
#define NUFFT_VS_RECON_LAMBDA 1e-3f

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

typedef enum nufft_vs_case {
    NV_TYPE1_2D = 0,
    NV_TYPE2_2D = 1,
    NV_TYPE1_3D = 2,
    NV_TYPE3_2D = 3,
    NV_CZT = 4,
    NV_RECON_2D = 5,
} nufft_vs_case;

typedef enum nufft_vs_cand {
    NVC_VDSP_GCD = 0,
    NVC_MPSG_EX_L1 = 1,
    NVC_MPSG_EX_L0 = 2,
} nufft_vs_cand;

static id<MTLDevice> g_nvs_dev;
static id<MTLCommandQueue> g_nvs_queue;
static id<MTLSharedEvent> g_nvs_ev;
static uint64_t g_nvs_sig;

static bm_status open_nufft_metal(char *message, size_t message_size)
{
    if (g_nvs_dev != nil) return BM_OK;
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
    g_nvs_dev = dev;
    g_nvs_queue = q;
    g_nvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_nvs_shared(uint64_t bytes)
{
    return [g_nvs_dev newBufferWithLength:(NSUInteger)(bytes > 0u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_nvs_cb(id<MTLCommandBuffer> cb)
{
    uint64_t sig = ++g_nvs_sig;
    [cb encodeSignalEvent:g_nvs_ev value:sig];
    [cb commit];
    uint64_t t0 = bm_cpu_now_ns();
    while (g_nvs_ev.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - t0 > NUFFT_VS_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static inline float rng_f(uint64_t *s, double lo, double hi)
{
    return (float)(lo + (hi - lo) * rng_u01(s));
}

static inline uint32_t next_pow2_u32(uint32_t n)
{
    if (n <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < n) p <<= 1;
    return p;
}

static inline uint32_t log2_u32(uint32_t n)
{
    uint32_t k = 0u;
    while ((1u << k) < n) k++;
    return k;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_double(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

// ---------------------------------------------------------------------------
// Independent Baseline ES Kernel, Gauss-Legendre Deconv, & Phantom Helpers
// (Zero shared code with libbaremetal; uses Apple Accelerate vDSP + GCD!)
// ---------------------------------------------------------------------------

static inline double base_wrap_grid(float x, uint32_t nf)
{
    const double inv_2pi = 0.15915494309189533577;
    double t = (double)x * inv_2pi;
    t -= floor(t);
    double p = t * (double)nf;
    if (p >= (double)nf || p < 0.0) p = 0.0;
    return p;
}

static inline void base_es_weights(float u, uint32_t w, float beta, float *out)
{
    const float inv_hw = 2.0f / (float)w;
    const float shift = 0.5f * (float)w - 1.0f + u;
    for (uint32_t r = 0u; r < w; r++) {
        float z = ((float)r - shift) * inv_hw;
        float t = 1.0f - z * z;
        out[r] = t > 0.0f ? expf(beta * (sqrtf(t) - 1.0f)) : 0.0f;
    }
}

// 32-point composite midpoint / Gauss-Chebyshev-like quadrature in theta=[0,pi/2]
// for independent baseline phi_hat(k) = (w/2) * int_{-1}^1 psi(z) cos(k*z*pi*w/nf) dz
static double base_es_phi_hat(double xi, uint32_t w, double beta)
{
    const int nq = 64;
    const double h = (0.5 * M_PI) / (double)nq;
    double sum = 0.0;
    for (int i = 0; i < nq; i++) {
        double th = ((double)i + 0.5) * h;
        double z = cos(th);
        double s = sin(th);
        double psi = exp(beta * (s - 1.0));
        sum += psi * cos(xi * z) * s;
    }
    return (double)w * sum * h;
}

static void base_build_deconv(uint32_t n, uint32_t nf, uint32_t w, float *out)
{
    const double beta = bm_nufft_es_beta(w);
    const double scale = (double)w * M_PI / (double)nf;
    for (uint32_t m = 0u; m < n; m++) {
        int32_t k = (int32_t)m - (int32_t)(n >> 1);
        double ph = base_es_phi_hat(fabs((double)k) * scale, w, beta);
        out[m] = (float)(1.0 / ph);
    }
}

static void base_build_phantom_2d(uint32_t nx, uint32_t ny, float *img)
{
    static const double ell[][6] = {
        {0.0, 0.0, 0.69, 0.92, 0.0, 1.0},
        {0.0, -0.0184, 0.6624, 0.874, 0.0, -0.8},
        {0.22, 0.0, 0.11, 0.31, -0.314159, -0.2},
        {-0.22, 0.0, 0.16, 0.41, 0.314159, -0.2},
        {0.0, 0.35, 0.21, 0.25, 0.0, 0.15},
        {0.0, 0.1, 0.06, 0.06, 0.0, 0.25},
    };
    for (uint32_t iy = 0u; iy < ny; iy++) {
        double py = 2.0 * ((double)iy + 0.5) / (double)ny - 1.0;
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double px = 2.0 * ((double)ix + 0.5) / (double)nx - 1.0;
            double v = 0.0;
            for (size_t e = 0u; e < 6u; e++) {
                double dx = px - ell[e][0], dy = py - ell[e][1];
                double cs = cos(ell[e][4]), sn = sin(ell[e][4]);
                double u = (dx * cs + dy * sn) / ell[e][2];
                double w = (-dx * sn + dy * cs) / ell[e][3];
                double r2 = u * u + w * w;
                if (r2 < 1.0) {
                    double t = 1.0 - r2;
                    v += ell[e][5] * t * t;
                }
            }
            size_t idx = (size_t)iy * nx + ix;
            img[2u * idx] = (float)v;
            img[2u * idx + 1u] = (float)(0.12 * v * sin(2.0 * px + 1.5 * py));
        }
    }
}

static void base_build_radial_traj(uint32_t m, float *x, float *y)
{
    const uint32_t n_spokes = (uint32_t)sqrt((double)m);
    const uint32_t n_read = (m + n_spokes - 1u) / n_spokes;
    const double ga = 2.39996322972865332;
    uint32_t idx = 0u;
    for (uint32_t s = 0u; s < n_spokes && idx < m; s++) {
        double th = (double)s * ga;
        double cs = cos(th), sn = sin(th);
        double mc = fabs(cs) > fabs(sn) ? fabs(cs) : fabs(sn);
        double rmax = M_PI / (mc > 1e-12 ? mc : 1.0);
        for (uint32_t r = 0u; r < n_read && idx < m; r++) {
            double kr = rmax * (2.0 * ((double)r + 0.5) / (double)n_read - 1.0);
            x[idx] = (float)(kr * cs);
            y[idx] = (float)(kr * sn);
            idx++;
        }
    }
}

// ---------------------------------------------------------------------------
// State Structure for All 6 NUFFT Benchmark Cases
// ---------------------------------------------------------------------------

typedef struct nufft_vs_state {
    nufft_vs_case which;
    nufft_vs_cand base_cand;
    int corrupt;

    uint32_t n;       // N (grid dim or CZT length)
    uint32_t m;       // M (points or Type-3 source count)
    uint32_t k;       // K (Type-3 target count)
    uint32_t batch;   // B
    uint32_t cg_iters;
    uint32_t nf;      // fine FFT dim (or CZT L)
    uint32_t lg_nf;
    uint32_t px;      // recon Toeplitz 2N padded dim
    uint32_t lg_px;

    float czt_a_re, czt_a_im, czt_w_re, czt_w_im;

    bm_gpu_nufft *eng;

    // Shared Metal buffers: [VS_BASE = 0, VS_OURS = 1]
    id<MTLBuffer> bx[2];
    id<MTLBuffer> by[2];
    id<MTLBuffer> bz[2];
    id<MTLBuffer> bsx[2];
    id<MTLBuffer> bsy[2];
    id<MTLBuffer> bin[2];
    id<MTLBuffer> bout[2];

    // Golden reference (full CPU output + exact direct spot-checks)
    float *ref_out;
    size_t ref_cpx;
    double *spot_ref;
    uint32_t *spot_idx;
    uint32_t spot_cnt;

    // Pre-allocated zero-malloc vDSP + GCD baseline workspaces
    FFTSetup vdsp_setup;
    FFTSetup vdsp_setup_2n;
    float *b_deconv;
    float *b_t3_deconv;
    float *b_re; // split-complex real workspace
    float *b_im; // split-complex imag workspace
    float *b_re2;
    float *b_im2;
    float *b_pm_grid;
    float *b_w;
    float *b_hat_t;
    float *b_rhs;
    float *b_r;
    float *b_p;
    float *b_q;
    float *b_pre_r;
    float *b_pre_i;
    float *b_post_r;
    float *b_post_i;
    float *b_h_r;
    float *b_h_i;
    // Per-thread scratch for 10-core GCD (zero mallocs inside timed loop!)
    float *b_th_re;
    float *b_th_im;
    uint32_t *b_bin_cnt;
    uint32_t *b_bin_off;
    uint32_t *b_sorted;

    // Apple MPSGraph executables (for CZT and Recon 2D Toeplitz CG)
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
    id<MTLBuffer> mps_h_buf;
    id<MTLBuffer> mps_pre_buf;
    id<MTLBuffer> mps_post_buf;
    id<MTLBuffer> mps_hat_t_buf;
    id<MTLBuffer> mps_rhs_buf;
    id<MTLBuffer> mps_xout_buf;
} nufft_vs_state;

static void nufft_vs_release(void *ptr)
{
    nufft_vs_state *st = (nufft_vs_state *)ptr;
    if (st == NULL) return;
    bm_gpu_nufft_free(st->eng);
    for (int s = 0; s < 2; s++) {
        st->bx[s] = nil;
        st->by[s] = nil;
        st->bz[s] = nil;
        st->bsx[s] = nil;
        st->bsy[s] = nil;
        st->bin[s] = nil;
        st->bout[s] = nil;
    }
    free(st->ref_out);
    free(st->spot_ref);
    free(st->spot_idx);
    if (st->vdsp_setup != NULL) vDSP_destroy_fftsetup(st->vdsp_setup);
    if (st->vdsp_setup_2n != NULL) vDSP_destroy_fftsetup(st->vdsp_setup_2n);
    free(st->b_deconv);
    free(st->b_t3_deconv);
    free(st->b_re);
    free(st->b_im);
    free(st->b_re2);
    free(st->b_im2);
    free(st->b_pm_grid);
    free(st->b_w);
    free(st->b_hat_t);
    free(st->b_rhs);
    free(st->b_r);
    free(st->b_p);
    free(st->b_q);
    free(st->b_pre_r);
    free(st->b_pre_i);
    free(st->b_post_r);
    free(st->b_post_i);
    free(st->b_h_r);
    free(st->b_h_i);
    free(st->b_th_re);
    free(st->b_th_im);
    free(st->b_bin_cnt);
    free(st->b_bin_off);
    free(st->b_sorted);
    st->ex_l1 = nil;
    st->ex_l0 = nil;
    st->ex_l1_in = nil;
    st->ex_l1_out = nil;
    st->ex_l0_in = nil;
    st->ex_l0_out = nil;
    st->mps_h_buf = nil;
    st->mps_pre_buf = nil;
    st->mps_post_buf = nil;
    st->mps_hat_t_buf = nil;
    st->mps_rhs_buf = nil;
    st->mps_xout_buf = nil;
    free(st);
}

static bm_status nufft_vs_fail(nufft_vs_state *st, bm_status err, char *msg,
                               size_t msz, const char *name, const char *why)
{
    snprintf(msg, msz, "%s: %s", name, why);
    nufft_vs_release(st);
    return err;
}

// ---------------------------------------------------------------------------
// Zero-Malloc 10-Core Apple GCD + Accelerate vDSP Baselines
// ---------------------------------------------------------------------------

static inline void base_slab_plan(uint32_t nf, uint32_t w,
                                  uint32_t *n_slabs_out, uint32_t *slab_h_out)
{
    uint32_t ns = nf / (w > 0u ? w : 1u);
    if (ns > NUFFT_VS_PARTS) ns = NUFFT_VS_PARTS;
    if (ns >= 2u) ns &= ~1u;
    if (ns == 0u) ns = 1u;
    *n_slabs_out = ns;
    *slab_h_out = nf / ns;
}

// 2D Type-1 baseline: bin-sorted Y-slab parallel spread + vDSP_fft2d_zip + deconv
static void base_vdsp_type1_2d_slice(const float *x, const float *y,
                                     const float *c, uint32_t m, uint32_t n,
                                     uint32_t nf, uint32_t lg_nf,
                                     FFTSetup setup, const float *deconv,
                                     float *gr, float *gi, uint32_t *bin_cnt,
                                     uint32_t *bin_off, uint32_t *sorted,
                                     float *f_out, int isign)
{
    const uint32_t w = NUFFT_VS_WIDTH;
    const float beta = (float)bm_nufft_es_beta(w);
    const int hw = (int)(w >> 1);
    const uint32_t mask = nf - 1u;
    const size_t n2 = (size_t)nf * nf;
    uint32_t n_slabs = 1u, slab_h = nf;
    base_slab_plan(nf, w, &n_slabs, &slab_h);

    memset(gr, 0, n2 * sizeof(float));
    memset(gi, 0, n2 * sizeof(float));
    memset(bin_cnt, 0, (size_t)n_slabs * sizeof(uint32_t));
    for (uint32_t j = 0u; j < m; j++) {
        double py = base_wrap_grid(y[j], nf);
        int fy = (int)floor(py);
        uint32_t i0y = (uint32_t)((fy - hw + 1) & (int)mask);
        uint32_t sl = i0y / slab_h;
        if (sl >= n_slabs) sl = n_slabs - 1u;
        bin_cnt[sl]++;
    }
    uint32_t sum = 0u;
    for (uint32_t s = 0u; s < n_slabs; s++) {
        bin_off[s] = sum;
        sum += bin_cnt[s];
        bin_cnt[s] = bin_off[s];
    }
    for (uint32_t j = 0u; j < m; j++) {
        double py = base_wrap_grid(y[j], nf);
        int fy = (int)floor(py);
        uint32_t i0y = (uint32_t)((fy - hw + 1) & (int)mask);
        uint32_t sl = i0y / slab_h;
        if (sl >= n_slabs) sl = n_slabs - 1u;
        sorted[bin_cnt[sl]++] = j;
    }

    // Two-color even/odd slab pass guarantees zero overlap on w-row halos!
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (uint32_t color = 0u; color < 2u; color++) {
        uint32_t cnt_c = (n_slabs - color + 1u) / 2u;
        dispatch_apply(cnt_c, q, ^(size_t ci) {
            uint32_t sl = (uint32_t)ci * 2u + color;
            uint32_t beg = bin_off[sl];
            uint32_t end = bin_cnt[sl];
            float wx[12], wy[12];
            for (uint32_t p = beg; p < end; p++) {
                uint32_t j = sorted[p];
                double px = base_wrap_grid(x[j], nf);
                double py = base_wrap_grid(y[j], nf);
                int fx = (int)floor(px), fy = (int)floor(py);
                base_es_weights((float)(px - fx), w, beta, wx);
                base_es_weights((float)(py - fy), w, beta, wy);
                uint32_t i0x = (uint32_t)((fx - hw + 1) & (int)mask);
                uint32_t i0y = (uint32_t)((fy - hw + 1) & (int)mask);
                float cr = c[2u * j], ci_ = c[2u * j + 1u];
                for (uint32_t ry = 0u; ry < w; ry++) {
                    size_t row = (size_t)((i0y + ry) & mask) * nf;
                    float wyr = wy[ry] * cr, wyi = wy[ry] * ci_;
                    for (uint32_t rx = 0u; rx < w; rx++) {
                        size_t idx = row + ((i0x + rx) & mask);
                        gr[idx] += wx[rx] * wyr;
                        gi[idx] += wx[rx] * wyi;
                    }
                }
            }
        });
    }

    DSPSplitComplex sc = {gr, gi};
    FFTDirection dir = (isign > 0) ? kFFTDirection_Inverse : kFFTDirection_Forward;
    vDSP_fft2d_zip(setup, &sc, 1, 0, lg_nf, lg_nf, dir);

    const uint32_t half = n >> 1;
    dispatch_apply(n, q, ^(size_t iy) {
        int32_t ky = (int32_t)iy - (int32_t)half;
        uint32_t by = (uint32_t)(ky < 0 ? ky + (int32_t)nf : ky);
        float dy = deconv[iy];
        const float *rr = gr + (size_t)by * nf;
        const float *ri = gi + (size_t)by * nf;
        float *dst = f_out + (size_t)iy * n * 2u;
        for (uint32_t ix = 0u; ix < n; ix++) {
            int32_t kx = (int32_t)ix - (int32_t)half;
            uint32_t bx = (uint32_t)(kx < 0 ? kx + (int32_t)nf : kx);
            float d = dy * deconv[ix];
            dst[2u * ix] = rr[bx] * d;
            dst[2u * ix + 1u] = ri[bx] * d;
        }
    });
}

static void base_vdsp_type1_2d(nufft_vs_state *st)
{
    const float *x = (const float *)st->bx[VS_BASE].contents;
    const float *y = (const float *)st->by[VS_BASE].contents;
    const float *c = (const float *)st->bin[VS_BASE].contents;
    float *out = (float *)st->bout[VS_BASE].contents;
    const size_t ng = (size_t)st->n * st->n;
    for (uint32_t b = 0u; b < st->batch; b++) {
        base_vdsp_type1_2d_slice(
            x, y, c + (size_t)b * st->m * 2u, st->m, st->n, st->nf, st->lg_nf,
            st->vdsp_setup, st->b_deconv, st->b_re, st->b_im, st->b_bin_cnt,
            st->b_bin_off, st->b_sorted, out + (size_t)b * ng * 2u, 1);
    }
}

static void base_vdsp_type2_2d(nufft_vs_state *st)
{
    const float *x = (const float *)st->bx[VS_BASE].contents;
    const float *y = (const float *)st->by[VS_BASE].contents;
    const float *f = (const float *)st->bin[VS_BASE].contents;
    float *out = (float *)st->bout[VS_BASE].contents;
    const uint32_t n = st->n, nf = st->nf, m = st->m, w = NUFFT_VS_WIDTH;
    const float beta = (float)bm_nufft_es_beta(w);
    const int hw = (int)(w >> 1);
    const uint32_t mask = nf - 1u;
    const uint32_t half = n >> 1;
    const size_t ng = (size_t)n * n;
    const size_t n2 = (size_t)nf * nf;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t b = 0u; b < st->batch; b++) {
        memset(st->b_re, 0, n2 * sizeof(float));
        memset(st->b_im, 0, n2 * sizeof(float));
        const float *fb = f + (size_t)b * ng * 2u;
        float *gr = st->b_re, *gi = st->b_im;
        const float *dec = st->b_deconv;
        dispatch_apply(n, q, ^(size_t iy) {
            int32_t ky = (int32_t)iy - (int32_t)half;
            uint32_t by = (uint32_t)(ky < 0 ? ky + (int32_t)nf : ky);
            float dy = dec[iy];
            float *rr = gr + (size_t)by * nf;
            float *ri = gi + (size_t)by * nf;
            const float *src = fb + (size_t)iy * n * 2u;
            for (uint32_t ix = 0u; ix < n; ix++) {
                int32_t kx = (int32_t)ix - (int32_t)half;
                uint32_t bx = (uint32_t)(kx < 0 ? kx + (int32_t)nf : kx);
                float d = dy * dec[ix];
                rr[bx] = src[2u * ix] * d;
                ri[bx] = src[2u * ix + 1u] * d;
            }
        });
        DSPSplitComplex sc = {gr, gi};
        vDSP_fft2d_zip(st->vdsp_setup, &sc, 1, 0, st->lg_nf, st->lg_nf,
                       kFFTDirection_Forward);
        float *cb = out + (size_t)b * m * 2u;
        const uint32_t chunk = (m + NUFFT_VS_PARTS - 1u) / NUFFT_VS_PARTS;
        dispatch_apply(NUFFT_VS_PARTS, q, ^(size_t ti) {
            uint32_t j0 = (uint32_t)ti * chunk;
            uint32_t j1 = j0 + chunk;
            if (j1 > m) j1 = m;
            float wx[12], wy[12];
            for (uint32_t j = j0; j < j1; j++) {
                double px = base_wrap_grid(x[j], nf);
                double py = base_wrap_grid(y[j], nf);
                int fx = (int)floor(px), fy = (int)floor(py);
                base_es_weights((float)(px - fx), w, beta, wx);
                base_es_weights((float)(py - fy), w, beta, wy);
                uint32_t i0x = (uint32_t)((fx - hw + 1) & (int)mask);
                uint32_t i0y = (uint32_t)((fy - hw + 1) & (int)mask);
                float ar = 0.0f, ai = 0.0f;
                for (uint32_t ry = 0u; ry < w; ry++) {
                    size_t row = (size_t)((i0y + ry) & mask) * nf;
                    float sr = 0.0f, si = 0.0f;
                    for (uint32_t rx = 0u; rx < w; rx++) {
                        size_t idx = row + ((i0x + rx) & mask);
                        sr += wx[rx] * gr[idx];
                        si += wx[rx] * gi[idx];
                    }
                    ar += wy[ry] * sr;
                    ai += wy[ry] * si;
                }
                cb[2u * j] = ar;
                cb[2u * j + 1u] = ai;
            }
        });
    }
}

// 3D Type-1 baseline: Z-slab two-color GCD spread + 10-core separable vDSP 3D FFT
static void base_vdsp_type1_3d(nufft_vs_state *st)
{
    const float *x = (const float *)st->bx[VS_BASE].contents;
    const float *y = (const float *)st->by[VS_BASE].contents;
    const float *z = (const float *)st->bz[VS_BASE].contents;
    const float *c = (const float *)st->bin[VS_BASE].contents;
    float *out = (float *)st->bout[VS_BASE].contents;
    const uint32_t n = st->n, nf = st->nf, m = st->m, w = NUFFT_VS_WIDTH;
    const float beta = (float)bm_nufft_es_beta(w);
    const int hw = (int)(w >> 1);
    const uint32_t mask = nf - 1u;
    const size_t n2 = (size_t)nf * nf;
    const size_t n3 = n2 * nf;
    uint32_t n_slabs = 1u, slab_h = nf;
    base_slab_plan(nf, w, &n_slabs, &slab_h);
    float *gr = st->b_re, *gi = st->b_im;

    memset(gr, 0, n3 * sizeof(float));
    memset(gi, 0, n3 * sizeof(float));
    memset(st->b_bin_cnt, 0, (size_t)n_slabs * sizeof(uint32_t));
    for (uint32_t j = 0u; j < m; j++) {
        double pz = base_wrap_grid(z[j], nf);
        int fz = (int)floor(pz);
        uint32_t i0z = (uint32_t)((fz - hw + 1) & (int)mask);
        uint32_t sl = i0z / slab_h;
        if (sl >= n_slabs) sl = n_slabs - 1u;
        st->b_bin_cnt[sl]++;
    }
    uint32_t sum = 0u;
    for (uint32_t s = 0u; s < n_slabs; s++) {
        st->b_bin_off[s] = sum;
        sum += st->b_bin_cnt[s];
        st->b_bin_cnt[s] = st->b_bin_off[s];
    }
    for (uint32_t j = 0u; j < m; j++) {
        double pz = base_wrap_grid(z[j], nf);
        int fz = (int)floor(pz);
        uint32_t i0z = (uint32_t)((fz - hw + 1) & (int)mask);
        uint32_t sl = i0z / slab_h;
        if (sl >= n_slabs) sl = n_slabs - 1u;
        st->b_sorted[st->b_bin_cnt[sl]++] = j;
    }

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (uint32_t color = 0u; color < 2u; color++) {
        uint32_t cnt_c = (n_slabs - color + 1u) / 2u;
        dispatch_apply(cnt_c, q, ^(size_t ci) {
            uint32_t sl = (uint32_t)ci * 2u + color;
            uint32_t beg = st->b_bin_off[sl];
            uint32_t end = st->b_bin_cnt[sl];
            float wx[12], wy[12], wz[12];
            for (uint32_t p = beg; p < end; p++) {
                uint32_t j = st->b_sorted[p];
                double px = base_wrap_grid(x[j], nf);
                double py = base_wrap_grid(y[j], nf);
                double pz = base_wrap_grid(z[j], nf);
                int fx = (int)floor(px), fy = (int)floor(py), fz = (int)floor(pz);
                base_es_weights((float)(px - fx), w, beta, wx);
                base_es_weights((float)(py - fy), w, beta, wy);
                base_es_weights((float)(pz - fz), w, beta, wz);
                uint32_t i0x = (uint32_t)((fx - hw + 1) & (int)mask);
                uint32_t i0y = (uint32_t)((fy - hw + 1) & (int)mask);
                uint32_t i0z = (uint32_t)((fz - hw + 1) & (int)mask);
                float cr = c[2u * j], ci_ = c[2u * j + 1u];
                for (uint32_t rz = 0u; rz < w; rz++) {
                    size_t slab = (size_t)((i0z + rz) & mask) * n2;
                    float wzr = wz[rz] * cr, wzi = wz[rz] * ci_;
                    for (uint32_t ry = 0u; ry < w; ry++) {
                        size_t row = slab + (size_t)((i0y + ry) & mask) * nf;
                        float wyzr = wy[ry] * wzr, wyzi = wy[ry] * wzi;
                        for (uint32_t rx = 0u; rx < w; rx++) {
                            size_t idx = row + ((i0x + rx) & mask);
                            gr[idx] += wx[rx] * wyzr;
                            gi[idx] += wx[rx] * wyzi;
                        }
                    }
                }
            }
        });
    }

    // 3D FFT via 10-core GCD: 2D XY slices via vDSP_fft2d_zip + Z pencils via vDSP_fft_zip
    FFTSetup setup = st->vdsp_setup;
    uint32_t lg = st->lg_nf;
    dispatch_apply(nf, q, ^(size_t iz) {
        DSPSplitComplex sc = {gr + iz * n2, gi + iz * n2};
        vDSP_fft2d_zip(setup, &sc, 1, 0, lg, lg, kFFTDirection_Inverse);
    });
    dispatch_apply(nf, q, ^(size_t iy) {
        for (uint32_t ix = 0u; ix < nf; ix++) {
            size_t off = iy * nf + ix;
            DSPSplitComplex sc = {gr + off, gi + off};
            vDSP_fft_zip(setup, &sc, (vDSP_Stride)n2, lg, kFFTDirection_Inverse);
        }
    });

    const uint32_t half = n >> 1;
    const float *dec = st->b_deconv;
    dispatch_apply(n, q, ^(size_t iz) {
        int32_t kz = (int32_t)iz - (int32_t)half;
        uint32_t bz = (uint32_t)(kz < 0 ? kz + (int32_t)nf : kz);
        float dz = dec[iz];
        for (uint32_t iy = 0u; iy < n; iy++) {
            int32_t ky = (int32_t)iy - (int32_t)half;
            uint32_t by = (uint32_t)(ky < 0 ? ky + (int32_t)nf : ky);
            float dyz = dz * dec[iy];
            size_t gbase = (size_t)bz * n2 + (size_t)by * nf;
            float *dst = out + ((size_t)iz * n + iy) * n * 2u;
            for (uint32_t ix = 0u; ix < n; ix++) {
                int32_t kx = (int32_t)ix - (int32_t)half;
                uint32_t bx = (uint32_t)(kx < 0 ? kx + (int32_t)nf : kx);
                float d = dyz * dec[ix];
                dst[2u * ix] = gr[gbase + bx] * d;
                dst[2u * ix + 1u] = gi[gbase + bx] * d;
            }
        }
    });
}

// 2D Type-3 baseline: bounds + pre-mod + 10-core spread + vDSP_fft2d_zip + interp + post-mod
static void base_vdsp_type3_2d(nufft_vs_state *st)
{
    const float *x = (const float *)st->bx[VS_BASE].contents;
    const float *y = (const float *)st->by[VS_BASE].contents;
    const float *sx = (const float *)st->bsx[VS_BASE].contents;
    const float *sy = (const float *)st->bsy[VS_BASE].contents;
    const float *c = (const float *)st->bin[VS_BASE].contents;
    float *out = (float *)st->bout[VS_BASE].contents;
    const uint32_t m = st->m, k = st->k, nf = st->nf, w = NUFFT_VS_WIDTH;
    const float beta = (float)bm_nufft_es_beta(w);
    const int hw = (int)(w >> 1);
    const uint32_t mask = nf - 1u;

    float xlo = x[0], xhi = x[0], ylo = y[0], yhi = y[0];
    for (uint32_t j = 1u; j < m; j++) {
        if (x[j] < xlo) xlo = x[j];
        if (x[j] > xhi) xhi = x[j];
        if (y[j] < ylo) ylo = y[j];
        if (y[j] > yhi) yhi = y[j];
    }
    float sxlo = sx[0], sxhi = sx[0], sylo = sy[0], syhi = sy[0];
    for (uint32_t i = 1u; i < k; i++) {
        if (sx[i] < sxlo) sxlo = sx[i];
        if (sx[i] > sxhi) sxhi = sx[i];
        if (sy[i] < sylo) sylo = sy[i];
        if (sy[i] > syhi) syhi = sy[i];
    }
    const double x0 = 0.5 * ((double)xlo + xhi), X = fmax(0.5 * ((double)xhi - xlo), 1e-6);
    const double y0 = 0.5 * ((double)ylo + yhi), Y = fmax(0.5 * ((double)yhi - ylo), 1e-6);
    const double sx0 = 0.5 * ((double)sxlo + sxhi), SX = fmax(0.5 * ((double)sxhi - sxlo), 1e-6);
    const double sy0 = 0.5 * ((double)sylo + syhi), SY = fmax(0.5 * ((double)syhi - sylo), 1e-6);
    const double hav = 0.25 * (double)nf - 1.0 - 0.5 * (double)w;
    const double dx = sqrt((0.5 * M_PI / SX) * (X / hav));
    const double dy = sqrt((0.5 * M_PI / SY) * (Y / hav));
    const double inv_dx = 1.0 / dx, inv_dy = 1.0 / dy;

    float *gr = st->b_re, *gi = st->b_im;
    memset(gr, 0, (size_t)nf * nf * sizeof(float));
    memset(gi, 0, (size_t)nf * nf * sizeof(float));

    uint32_t n_slabs = 1u, slab_h = nf;
    base_slab_plan(nf, w, &n_slabs, &slab_h);
    memset(st->b_bin_cnt, 0, (size_t)n_slabs * sizeof(uint32_t));
    for (uint32_t j = 0u; j < m; j++) {
        double py = ((double)y[j] - y0) * inv_dy;
        if (py < 0.0) py += (double)nf;
        int fy = (int)floor(py);
        uint32_t i0y = (uint32_t)((fy - hw + 1) & (int)mask);
        uint32_t sl = i0y / slab_h;
        if (sl >= n_slabs) sl = n_slabs - 1u;
        st->b_bin_cnt[sl]++;
    }
    uint32_t sum = 0u;
    for (uint32_t s = 0u; s < n_slabs; s++) {
        st->b_bin_off[s] = sum;
        sum += st->b_bin_cnt[s];
        st->b_bin_cnt[s] = st->b_bin_off[s];
    }
    for (uint32_t j = 0u; j < m; j++) {
        double py = ((double)y[j] - y0) * inv_dy;
        if (py < 0.0) py += (double)nf;
        int fy = (int)floor(py);
        uint32_t i0y = (uint32_t)((fy - hw + 1) & (int)mask);
        uint32_t sl = i0y / slab_h;
        if (sl >= n_slabs) sl = n_slabs - 1u;
        st->b_sorted[st->b_bin_cnt[sl]++] = j;
    }

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (uint32_t color = 0u; color < 2u; color++) {
        uint32_t cnt_c = (n_slabs - color + 1u) / 2u;
        dispatch_apply(cnt_c, q, ^(size_t ci) {
            uint32_t sl = (uint32_t)ci * 2u + color;
            uint32_t beg = st->b_bin_off[sl], end = st->b_bin_cnt[sl];
            float wx[12], wy[12];
            for (uint32_t p = beg; p < end; p++) {
                uint32_t j = st->b_sorted[p];
                double xt = (double)x[j] - x0, yt = (double)y[j] - y0;
                double px = xt * inv_dx;
                if (px < 0.0) px += (double)nf;
                double py = yt * inv_dy;
                if (py < 0.0) py += (double)nf;
                int fx = (int)floor(px), fy = (int)floor(py);
                base_es_weights((float)(px - fx), w, beta, wx);
                base_es_weights((float)(py - fy), w, beta, wy);
                uint32_t i0x = (uint32_t)((fx - hw + 1) & (int)mask);
                uint32_t i0y = (uint32_t)((fy - hw + 1) & (int)mask);
                double ang = sx0 * xt + sy0 * yt;
                double cs = cos(ang), sn = sin(ang);
                float cr = (float)(c[2u * j] * cs - c[2u * j + 1u] * sn);
                float ci_ = (float)(c[2u * j] * sn + c[2u * j + 1u] * cs);
                for (uint32_t ry = 0u; ry < w; ry++) {
                    size_t row = (size_t)((i0y + ry) & mask) * nf;
                    float wyr = wy[ry] * cr, wyi = wy[ry] * ci_;
                    for (uint32_t rx = 0u; rx < w; rx++) {
                        size_t idx = row + ((i0x + rx) & mask);
                        gr[idx] += wx[rx] * wyr;
                        gi[idx] += wx[rx] * wyi;
                    }
                }
            }
        });
    }

    // Pre-deconv on central n1 x n1 modes (n1 = nf / 2) before single 2D FFT
    const uint32_t n1 = nf >> 1;
    const float *dec = st->b_t3_deconv;
    dispatch_apply(n1, q, ^(size_t iy) {
        int32_t ky = (int32_t)iy - (int32_t)(n1 >> 1);
        uint32_t by = (uint32_t)(ky < 0 ? ky + (int32_t)nf : ky);
        float d1y = dec[iy];
        float *rr = gr + (size_t)by * nf;
        float *ri = gi + (size_t)by * nf;
        for (uint32_t ix = 0u; ix < n1; ix++) {
            int32_t kx = (int32_t)ix - (int32_t)(n1 >> 1);
            uint32_t bx = (uint32_t)(kx < 0 ? kx + (int32_t)nf : kx);
            float d = d1y * dec[ix];
            rr[bx] *= d;
            ri[bx] *= d;
        }
    });

    DSPSplitComplex sc = {gr, gi};
    vDSP_fft2d_zip(st->vdsp_setup, &sc, 1, 0, st->lg_nf, st->lg_nf,
                   kFFTDirection_Inverse);

    // Gather ES interpolation + continuous post-deconv + post-modulation
    const double inv_2pi = 0.15915494309189533577;
    const double beta_d = bm_nufft_es_beta(w);
    const uint32_t chunk = (k + NUFFT_VS_PARTS - 1u) / NUFFT_VS_PARTS;
    dispatch_apply(NUFFT_VS_PARTS, q, ^(size_t ti) {
        uint32_t i0 = (uint32_t)ti * chunk;
        uint32_t i1 = i0 + chunk;
        if (i1 > k) i1 = k;
        float wx[12], wy[12];
        for (uint32_t i = i0; i < i1; i++) {
            double spx = ((double)sx[i] - sx0) * dx;
            double spy = ((double)sy[i] - sy0) * dy;
            double qx = spx * ((double)nf * inv_2pi);
            if (qx < 0.0) qx += (double)nf;
            double qy = spy * ((double)nf * inv_2pi);
            if (qy < 0.0) qy += (double)nf;
            int fx = (int)floor(qx), fy = (int)floor(qy);
            base_es_weights((float)(qx - fx), w, beta, wx);
            base_es_weights((float)(qy - fy), w, beta, wy);
            uint32_t ix0 = (uint32_t)((fx - hw + 1) & (int)mask);
            uint32_t iy0 = (uint32_t)((fy - hw + 1) & (int)mask);
            float ar = 0.0f, ai = 0.0f;
            for (uint32_t ry = 0u; ry < w; ry++) {
                size_t row = (size_t)((iy0 + ry) & mask) * nf;
                float sr = 0.0f, si = 0.0f;
                for (uint32_t rx = 0u; rx < w; rx++) {
                    size_t idx = row + ((ix0 + rx) & mask);
                    sr += wx[rx] * gr[idx];
                    si += wx[rx] * gi[idx];
                }
                ar += wy[ry] * sr;
                ai += wy[ry] * si;
            }
            double dec_c = 1.0 / (base_es_phi_hat(0.5 * (double)w * fabs(spx), w, beta_d) *
                                  base_es_phi_hat(0.5 * (double)w * fabs(spy), w, beta_d));
            double ang = (double)sx[i] * x0 + (double)sy[i] * y0;
            double cs = cos(ang), sn = sin(ang);
            double vr = (double)ar * dec_c, vi = (double)ai * dec_c;
            out[2u * i] = (float)(vr * cs - vi * sn);
            out[2u * i + 1u] = (float)(vr * sn + vi * cs);
        }
    });
}

// 10-Core GCD + vDSP_fft_zip Bluestein CZT baseline
static void base_vdsp_czt(nufft_vs_state *st)
{
    const float *x = (const float *)st->bin[VS_BASE].contents;
    float *out = (float *)st->bout[VS_BASE].contents;
    const uint32_t n = st->n, L = st->nf, lg_L = st->lg_nf, B = st->batch;
    const float inv_L = 1.0f / (float)L;
    const uint32_t nt = B < NUFFT_VS_PARTS ? B : NUFFT_VS_PARTS;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(nt, q, ^(size_t ti) {
        float *wr = st->b_th_re + ti * L;
        float *wi = st->b_th_im + ti * L;
        const float *pr = st->b_pre_r, *pi_ = st->b_pre_i;
        const float *hr = st->b_h_r, *hi = st->b_h_i;
        const float *por = st->b_post_r, *poi = st->b_post_i;
        for (uint32_t b = (uint32_t)ti; b < B; b += nt) {
            const float *xb = x + (size_t)b * n * 2u;
            float *yb = out + (size_t)b * n * 2u;
            for (uint32_t i = 0u; i < n; i++) {
                float xr = xb[2u * i], xi = xb[2u * i + 1u];
                wr[i] = xr * pr[i] - xi * pi_[i];
                wi[i] = xr * pi_[i] + xi * pr[i];
            }
            memset(wr + n, 0, (size_t)(L - n) * sizeof(float));
            memset(wi + n, 0, (size_t)(L - n) * sizeof(float));
            DSPSplitComplex sc = {wr, wi};
            vDSP_fft_zip(st->vdsp_setup, &sc, 1, lg_L, kFFTDirection_Forward);
            for (uint32_t i = 0u; i < L; i++) {
                float ar = wr[i], ai = wi[i];
                wr[i] = (ar * hr[i] - ai * hi[i]) * inv_L;
                wi[i] = (ar * hi[i] + ai * hr[i]) * inv_L;
            }
            vDSP_fft_zip(st->vdsp_setup, &sc, 1, lg_L, kFFTDirection_Inverse);
            for (uint32_t k = 0u; k < n; k++) {
                float vr = wr[k], vi = wi[k];
                yb[2u * k] = vr * por[k] - vi * poi[k];
                yb[2u * k + 1u] = vr * poi[k] + vi * por[k];
            }
        }
    });
}

// Helper: shared Pipe-Menon + Toeplitz PSF + RHS setup for vDSP & MPSGraph recon baselines
static void base_vdsp_recon_setup(nufft_vs_state *st)
{
    const float *x = (const float *)st->bx[VS_BASE].contents;
    const float *y = (const float *)st->by[VS_BASE].contents;
    const float *ym = (const float *)st->bin[VS_BASE].contents;
    const uint32_t n = st->n, m = st->m, nf = st->nf, px = st->px;
    const uint32_t w = NUFFT_VS_WIDTH;
    const float beta = (float)bm_nufft_es_beta(w);
    const int hw = (int)(w >> 1);
    const uint32_t mask = nf - 1u;
    const size_t n2 = (size_t)nf * nf;
    uint32_t n_slabs = 1u, slab_h = nf;
    base_slab_plan(nf, w, &n_slabs, &slab_h);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // 1. Pipe-Menon iterative self-gridding weights
    float *wb = st->b_w;
    for (uint32_t j = 0u; j < m; j++) wb[j] = 1.0f;
    memset(st->b_bin_cnt, 0, (size_t)n_slabs * sizeof(uint32_t));
    for (uint32_t j = 0u; j < m; j++) {
        double py = base_wrap_grid(y[j], nf);
        int fy = (int)floor(py);
        uint32_t sl = (uint32_t)((fy - hw + 1) & (int)mask) / slab_h;
        if (sl >= n_slabs) sl = n_slabs - 1u;
        st->b_bin_cnt[sl]++;
    }
    uint32_t sum = 0u;
    for (uint32_t s = 0u; s < n_slabs; s++) {
        st->b_bin_off[s] = sum;
        sum += st->b_bin_cnt[s];
        st->b_bin_cnt[s] = st->b_bin_off[s];
    }
    for (uint32_t j = 0u; j < m; j++) {
        double py = base_wrap_grid(y[j], nf);
        int fy = (int)floor(py);
        uint32_t sl = (uint32_t)((fy - hw + 1) & (int)mask) / slab_h;
        if (sl >= n_slabs) sl = n_slabs - 1u;
        st->b_sorted[st->b_bin_cnt[sl]++] = j;
    }

    float *pmg = st->b_pm_grid;
    const uint32_t chunk = (m + NUFFT_VS_PARTS - 1u) / NUFFT_VS_PARTS;
    for (uint32_t it = 0u; it < NUFFT_VS_PM_ITERS; it++) {
        memset(pmg, 0, n2 * sizeof(float));
        for (uint32_t color = 0u; color < 2u; color++) {
            uint32_t cnt_c = (n_slabs - color + 1u) / 2u;
            dispatch_apply(cnt_c, q, ^(size_t ci) {
                uint32_t sl = (uint32_t)ci * 2u + color;
                uint32_t beg = st->b_bin_off[sl], end = st->b_bin_cnt[sl];
                float wx[12], wy[12];
                for (uint32_t p = beg; p < end; p++) {
                    uint32_t j = st->b_sorted[p];
                    double px_ = base_wrap_grid(x[j], nf);
                    double py_ = base_wrap_grid(y[j], nf);
                    int fx = (int)floor(px_), fy = (int)floor(py_);
                    base_es_weights((float)(px_ - fx), w, beta, wx);
                    base_es_weights((float)(py_ - fy), w, beta, wy);
                    uint32_t i0x = (uint32_t)((fx - hw + 1) & (int)mask);
                    uint32_t i0y = (uint32_t)((fy - hw + 1) & (int)mask);
                    float wj = wb[j];
                    for (uint32_t ry = 0u; ry < w; ry++) {
                        size_t row = (size_t)((i0y + ry) & mask) * nf;
                        float wyv = wy[ry] * wj;
                        for (uint32_t rx = 0u; rx < w; rx++) {
                            pmg[row + ((i0x + rx) & mask)] += wx[rx] * wyv;
                        }
                    }
                }
            });
        }
        dispatch_apply(NUFFT_VS_PARTS, q, ^(size_t ti) {
            uint32_t j0 = (uint32_t)ti * chunk;
            uint32_t j1 = j0 + chunk;
            if (j1 > m) j1 = m;
            float wx[12], wy[12];
            for (uint32_t j = j0; j < j1; j++) {
                double px_ = base_wrap_grid(x[j], nf);
                double py_ = base_wrap_grid(y[j], nf);
                int fx = (int)floor(px_), fy = (int)floor(py_);
                base_es_weights((float)(px_ - fx), w, beta, wx);
                base_es_weights((float)(py_ - fy), w, beta, wy);
                uint32_t i0x = (uint32_t)((fx - hw + 1) & (int)mask);
                uint32_t i0y = (uint32_t)((fy - hw + 1) & (int)mask);
                float d = 0.0f;
                for (uint32_t ry = 0u; ry < w; ry++) {
                    size_t row = (size_t)((i0y + ry) & mask) * nf;
                    float rs = 0.0f;
                    for (uint32_t rx = 0u; rx < w; rx++) {
                        rs += wx[rx] * pmg[row + ((i0x + rx) & mask)];
                    }
                    d += wy[ry] * rs;
                }
                wb[j] = d > 1e-30f ? (wb[j] / d) : 0.0f;
            }
        });
    }

    // 2. RHS b = A^H (W y) via Type-1 (+isign_adj = +1 for forward isign = -1)
    float *wy_c = st->b_re2; // reuse temporary buffer (>= 2*m floats)
    for (uint32_t j = 0u; j < m; j++) {
        wy_c[2u * j] = ym[2u * j] * wb[j];
        wy_c[2u * j + 1u] = ym[2u * j + 1u] * wb[j];
    }
    base_vdsp_type1_2d_slice(x, y, wy_c, m, n, nf, st->lg_nf, st->vdsp_setup,
                             st->b_deconv, st->b_re, st->b_im, st->b_bin_cnt,
                             st->b_bin_off, st->b_sorted, st->b_rhs, 1);

    // 3. Doubled-grid Toeplitz PSF kernel hat_T on px x px (px = 2*n, fine = 2*px)
    const uint32_t tnf = px * 2u;
    const uint32_t lg_tnf = log2_u32(tnf);
    for (uint32_t j = 0u; j < m; j++) {
        wy_c[2u * j] = wb[j];
        wy_c[2u * j + 1u] = 0.0f;
    }
    // Use b_p (size 2*px*px floats) as temporary psf output
    base_vdsp_type1_2d_slice(x, y, wy_c, m, px, tnf, lg_tnf, st->vdsp_setup_2n,
                             st->b_t3_deconv, st->b_re, st->b_im, st->b_bin_cnt,
                             st->b_bin_off, st->b_sorted, st->b_p, 1);
    const size_t p2 = (size_t)px * px;
    memset(st->b_re, 0, p2 * sizeof(float));
    memset(st->b_im, 0, p2 * sizeof(float));
    const int32_t half_px = (int32_t)(px >> 1);
    for (uint32_t ty = 0u; ty < px; ty++) {
        int32_t dy = (ty < n) ? (int32_t)ty : (int32_t)ty - (int32_t)px;
        if (dy <= -(int32_t)n || dy >= (int32_t)n) continue;
        uint32_t sy = (uint32_t)(dy + half_px);
        for (uint32_t tx = 0u; tx < px; tx++) {
            int32_t dx = (tx < n) ? (int32_t)tx : (int32_t)tx - (int32_t)px;
            if (dx <= -(int32_t)n || dx >= (int32_t)n) continue;
            uint32_t sx = (uint32_t)(dx + half_px);
            size_t si = (size_t)sy * px + sx;
            st->b_re[(size_t)ty * px + tx] = st->b_p[2u * si];
            st->b_im[(size_t)ty * px + tx] = st->b_p[2u * si + 1u];
        }
    }
    DSPSplitComplex tsc = {st->b_re, st->b_im};
    vDSP_fft2d_zip(st->vdsp_setup_2n, &tsc, 1, 0, st->lg_px, st->lg_px,
                   kFFTDirection_Forward);
    const float inv_p2 = 1.0f / (float)p2;
    for (size_t i = 0u; i < p2; i++) st->b_hat_t[i] = st->b_re[i] * inv_p2;
}

static void base_vdsp_recon_2d(nufft_vs_state *st)
{
    base_vdsp_recon_setup(st);
    const uint32_t n = st->n, px = st->px, iters = st->cg_iters;
    const size_t ng = (size_t)n * n;
    const size_t p2 = (size_t)px * px;
    const float lam = NUFFT_VS_RECON_LAMBDA;
    float *xo = (float *)st->bout[VS_BASE].contents;
    float *r = st->b_r, *p = st->b_p, *qv = st->b_q;
    float *gr = st->b_re, *gi = st->b_im;
    const float *ht = st->b_hat_t;

    memset(xo, 0, ng * 2u * sizeof(float));
    memcpy(r, st->b_rhs, ng * 2u * sizeof(float));
    memcpy(p, st->b_rhs, ng * 2u * sizeof(float));
    float rho = 0.0f;
    vDSP_dotpr(r, 1, r, 1, &rho, ng * 2u);
    if (!(rho > 0.0f)) return;

    for (uint32_t it = 0u; it < iters; it++) {
        memset(gr, 0, p2 * sizeof(float));
        memset(gi, 0, p2 * sizeof(float));
        for (uint32_t iy = 0u; iy < n; iy++) {
            const float *pr = p + (size_t)iy * n * 2u;
            float *dr = gr + (size_t)iy * px;
            float *di = gi + (size_t)iy * px;
            for (uint32_t ix = 0u; ix < n; ix++) {
                dr[ix] = pr[2u * ix];
                di[ix] = pr[2u * ix + 1u];
            }
        }
        DSPSplitComplex sc = {gr, gi};
        vDSP_fft2d_zip(st->vdsp_setup_2n, &sc, 1, 0, st->lg_px, st->lg_px,
                       kFFTDirection_Forward);
        vDSP_vmul(gr, 1, ht, 1, gr, 1, p2);
        vDSP_vmul(gi, 1, ht, 1, gi, 1, p2);
        vDSP_fft2d_zip(st->vdsp_setup_2n, &sc, 1, 0, st->lg_px, st->lg_px,
                       kFFTDirection_Inverse);
        for (uint32_t iy = 0u; iy < n; iy++) {
            const float *pr = p + (size_t)iy * n * 2u;
            float *qr = qv + (size_t)iy * n * 2u;
            const float *sr = gr + (size_t)iy * px;
            const float *si = gi + (size_t)iy * px;
            for (uint32_t ix = 0u; ix < n; ix++) {
                qr[2u * ix] = sr[ix] + lam * pr[2u * ix];
                qr[2u * ix + 1u] = si[ix] + lam * pr[2u * ix + 1u];
            }
        }
        float gamma = 0.0f;
        vDSP_dotpr(p, 1, qv, 1, &gamma, ng * 2u);
        if (!(gamma > 0.0f)) break;
        float alpha = rho / gamma;
        float neg_alpha = -alpha;
        vDSP_vsma(p, 1, &alpha, xo, 1, xo, 1, ng * 2u);
        vDSP_vsma(qv, 1, &neg_alpha, r, 1, r, 1, ng * 2u);
        float rho_new = 0.0f;
        vDSP_dotpr(r, 1, r, 1, &rho_new, ng * 2u);
        if (!(rho_new > 0.0f)) break;
        float beta_cg = rho_new / rho;
        vDSP_vsma(p, 1, &beta_cg, r, 1, p, 1, ng * 2u);
        rho = rho_new;
    }
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Compiled Baselines (CZT & Recon 2D Toeplitz FFT-CG)
// ---------------------------------------------------------------------------

static void compile_mpsg_pair(MPSGraph *g,
                              NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets,
                              NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *data_map,
                              nufft_vs_state *st)
{
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_nvs_dev];
    for (int lvl = 0; lvl < 2; lvl++) {
        MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
        cd.optimizationLevel = (lvl == 0) ? MPSGraphOptimizationLevel1
                                          : MPSGraphOptimizationLevel0;
        MPSGraphExecutable *ex = [g compileWithDevice:mdev
                                                feeds:feed_types
                                        targetTensors:targets
                                     targetOperations:nil
                                compilationDescriptor:cd];
        if (ex == nil) continue;
        NSMutableArray<MPSGraphTensorData *> *ins =
            [NSMutableArray arrayWithCapacity:ex.feedTensors.count];
        NSMutableArray<MPSGraphTensorData *> *outs =
            [NSMutableArray arrayWithCapacity:ex.targetTensors.count];
        int ok = 1;
        for (MPSGraphTensor *ft in ex.feedTensors) {
            MPSGraphTensorData *td = data_map[ft];
            if (td == nil) { ok = 0; break; }
            [ins addObject:td];
        }
        for (MPSGraphTensor *tt in ex.targetTensors) {
            MPSGraphTensorData *td = data_map[tt];
            if (td == nil) { ok = 0; break; }
            [outs addObject:td];
        }
        if (!ok) continue;
        if (lvl == 0) {
            st->ex_l1 = ex;
            st->ex_l1_in = ins;
            st->ex_l1_out = outs;
        } else {
            st->ex_l0 = ex;
            st->ex_l0_in = ins;
            st->ex_l0_out = outs;
        }
    }
}

static void build_mpsg_czt(nufft_vs_state *st)
{
    @autoreleasepool {
        const uint32_t n = st->n, L = st->nf, B = st->batch;
        st->mps_pre_buf = new_nvs_shared((uint64_t)n * 8u);
        st->mps_post_buf = new_nvs_shared((uint64_t)n * 8u);
        st->mps_h_buf = new_nvs_shared((uint64_t)L * 8u);
        if (st->mps_pre_buf == nil || st->mps_post_buf == nil || st->mps_h_buf == nil) {
            return;
        }
        const float inv_L = 1.0f / (float)L;
        float *pp = (float *)st->mps_pre_buf.contents;
        float *po = (float *)st->mps_post_buf.contents;
        float *ph = (float *)st->mps_h_buf.contents;
        for (uint32_t i = 0u; i < n; i++) {
            pp[2u * i] = st->b_pre_r[i];
            pp[2u * i + 1u] = st->b_pre_i[i];
            po[2u * i] = st->b_post_r[i];
            po[2u * i + 1u] = st->b_post_i[i];
        }
        for (uint32_t i = 0u; i < L; i++) {
            ph[2u * i] = st->b_h_r[i] * inv_L;
            ph[2u * i + 1u] = st->b_h_i[i] * inv_L;
        }

        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sh_x = @[@(B), @(n)];
        NSArray<NSNumber *> *sh_p = @[@1, @(n)];
        NSArray<NSNumber *> *sh_h = @[@1, @(L)];
        MPSDataType cdt = MPSDataTypeComplexFloat32;

        MPSGraphTensor *tx = [g placeholderWithShape:sh_x dataType:cdt name:@"x"];
        MPSGraphTensor *tpre = [g placeholderWithShape:sh_p dataType:cdt name:@"pre"];
        MPSGraphTensor *th = [g placeholderWithShape:sh_h dataType:cdt name:@"h"];
        MPSGraphTensor *tpost = [g placeholderWithShape:sh_p dataType:cdt name:@"post"];

        MPSGraphTensor *xp = [g multiplicationWithPrimaryTensor:tx
                                                secondaryTensor:tpre
                                                           name:@"pre_mul"];
        MPSGraphTensor *xpad = [g padTensor:xp
                            withPaddingMode:MPSGraphPaddingModeZero
                                leftPadding:@[@0, @0]
                               rightPadding:@[@0, @(L - n)]
                              constantValue:0.0
                                       name:@"pad"];
        MPSGraphFFTDescriptor *fd_fwd = [MPSGraphFFTDescriptor descriptor];
        fd_fwd.inverse = NO;
        fd_fwd.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphTensor *X = [g fastFourierTransformWithTensor:xpad
                                                         axes:@[@1]
                                                   descriptor:fd_fwd
                                                         name:@"fft_fwd"];
        MPSGraphTensor *Y = [g multiplicationWithPrimaryTensor:X
                                               secondaryTensor:th
                                                          name:@"spec_mul"];
        MPSGraphFFTDescriptor *fd_inv = [MPSGraphFFTDescriptor descriptor];
        fd_inv.inverse = YES;
        fd_inv.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphTensor *yf = [g fastFourierTransformWithTensor:Y
                                                          axes:@[@1]
                                                    descriptor:fd_inv
                                                          name:@"fft_inv"];
        MPSGraphTensor *yc = [g sliceTensor:yf
                                  dimension:1
                                      start:0
                                     length:(NSInteger)n
                                       name:@"crop"];
        MPSGraphTensor *yout = [g multiplicationWithPrimaryTensor:yc
                                                  secondaryTensor:tpost
                                                             name:@"post_mul"];

        MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin[VS_BASE] shape:sh_x dataType:cdt];
        MPSGraphTensorData *td_pre = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_pre_buf shape:sh_p dataType:cdt];
        MPSGraphTensorData *td_h = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_h_buf shape:sh_h dataType:cdt];
        MPSGraphTensorData *td_post = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_post_buf shape:sh_p dataType:cdt];
        MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout[VS_BASE] shape:sh_x dataType:cdt];

        NSDictionary *ftypes = @{
            tx : [[MPSGraphShapedType alloc] initWithShape:sh_x dataType:cdt],
            tpre : [[MPSGraphShapedType alloc] initWithShape:sh_p dataType:cdt],
            th : [[MPSGraphShapedType alloc] initWithShape:sh_h dataType:cdt],
            tpost : [[MPSGraphShapedType alloc] initWithShape:sh_p dataType:cdt],
        };
        NSDictionary *dmap = @{
            tx : td_x,
            tpre : td_pre,
            th : td_h,
            tpost : td_post,
            yout : td_out,
        };
        compile_mpsg_pair(g, ftypes, @[yout], dmap, st);
    }
}

static void build_mpsg_recon_cg(nufft_vs_state *st)
{
    @autoreleasepool {
        const uint32_t n = st->n, px = st->px, iters = st->cg_iters;
        st->mps_hat_t_buf = new_nvs_shared((uint64_t)px * px * 8u);
        st->mps_rhs_buf = new_nvs_shared((uint64_t)n * n * 8u);
        st->mps_xout_buf = st->bout[VS_BASE];
        if (st->mps_hat_t_buf == nil || st->mps_rhs_buf == nil) return;

        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sh_n = @[@(n), @(n)];
        NSArray<NSNumber *> *sh_p = @[@(px), @(px)];
        MPSDataType cdt = MPSDataTypeComplexFloat32;
        MPSDataType fdt = MPSDataTypeFloat32;

        MPSGraphTensor *tb = [g placeholderWithShape:sh_n dataType:cdt name:@"b"];
        MPSGraphTensor *tht = [g placeholderWithShape:sh_p dataType:cdt name:@"ht"];

        MPSGraphTensor *c_zero = [g constantWithScalar:0.0 shape:sh_n dataType:cdt];
        MPSGraphTensor *c_lam = [g constantWithScalar:(double)NUFFT_VS_RECON_LAMBDA shape:@[@1, @1] dataType:cdt];
        MPSGraphTensor *c_eps = [g constantWithScalar:1e-30 shape:@[@1, @1] dataType:fdt];

        MPSGraphFFTDescriptor *fd_fwd = [MPSGraphFFTDescriptor descriptor];
        fd_fwd.inverse = NO;
        fd_fwd.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphFFTDescriptor *fd_inv = [MPSGraphFFTDescriptor descriptor];
        fd_inv.inverse = YES;
        fd_inv.scalingMode = MPSGraphFFTScalingModeNone;

        MPSGraphTensor *x = c_zero;
        MPSGraphTensor *r = tb;
        MPSGraphTensor *p = tb;
        MPSGraphTensor *rr = [g realPartOfTensor:r name:@"r0_re"];
        MPSGraphTensor *ri = [g imaginaryPartOfTensor:r name:@"r0_im"];
        MPSGraphTensor *rho = [g reductionSumWithTensor:
            [g additionWithPrimaryTensor:[g squareWithTensor:rr name:nil]
                         secondaryTensor:[g squareWithTensor:ri name:nil]
                                    name:nil]
                                                   axes:@[@0, @1]
                                                   name:@"rho0"];

        for (uint32_t it = 0u; it < iters; it++) {
            MPSGraphTensor *ppad = [g padTensor:p
                                withPaddingMode:MPSGraphPaddingModeZero
                                    leftPadding:@[@0, @0]
                                   rightPadding:@[@(px - n), @(px - n)]
                                  constantValue:0.0
                                           name:nil];
            MPSGraphTensor *pf = [g fastFourierTransformWithTensor:ppad
                                                              axes:@[@0, @1]
                                                        descriptor:fd_fwd
                                                              name:nil];
            MPSGraphTensor *qf = [g multiplicationWithPrimaryTensor:pf
                                                    secondaryTensor:tht
                                                               name:nil];
            MPSGraphTensor *qfull = [g fastFourierTransformWithTensor:qf
                                                                 axes:@[@0, @1]
                                                           descriptor:fd_inv
                                                                 name:nil];
            MPSGraphTensor *q0 = [g sliceTensor:qfull dimension:0 start:0 length:(NSInteger)n name:nil];
            MPSGraphTensor *q1 = [g sliceTensor:q0 dimension:1 start:0 length:(NSInteger)n name:nil];
            MPSGraphTensor *q = [g additionWithPrimaryTensor:q1
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:c_lam secondaryTensor:p name:nil]
                                                        name:nil];
            MPSGraphTensor *pr = [g realPartOfTensor:p name:nil];
            MPSGraphTensor *pi_ = [g imaginaryPartOfTensor:p name:nil];
            MPSGraphTensor *qr = [g realPartOfTensor:q name:nil];
            MPSGraphTensor *qi = [g imaginaryPartOfTensor:q name:nil];
            MPSGraphTensor *pq = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pr secondaryTensor:qr name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:pi_ secondaryTensor:qi name:nil]
                                                         name:nil];
            MPSGraphTensor *gamma = [g maximumWithPrimaryTensor:[g reductionSumWithTensor:pq axes:@[@0, @1] name:nil]
                                                secondaryTensor:c_eps
                                                           name:nil];
            MPSGraphTensor *alpha_f = [g divisionWithPrimaryTensor:rho secondaryTensor:gamma name:nil];
            MPSGraphTensor *alpha_c = [g castTensor:alpha_f toType:cdt name:nil];
            x = [g additionWithPrimaryTensor:x
                             secondaryTensor:[g multiplicationWithPrimaryTensor:alpha_c secondaryTensor:p name:nil]
                                        name:nil];
            r = [g subtractionWithPrimaryTensor:r
                                secondaryTensor:[g multiplicationWithPrimaryTensor:alpha_c secondaryTensor:q name:nil]
                                           name:nil];
            if (it + 1u < iters) {
                MPSGraphTensor *nr = [g realPartOfTensor:r name:nil];
                MPSGraphTensor *ni = [g imaginaryPartOfTensor:r name:nil];
                MPSGraphTensor *rho_new = [g reductionSumWithTensor:
                    [g additionWithPrimaryTensor:[g squareWithTensor:nr name:nil]
                                 secondaryTensor:[g squareWithTensor:ni name:nil]
                                            name:nil]
                                                               axes:@[@0, @1]
                                                               name:nil];
                MPSGraphTensor *beta_f = [g divisionWithPrimaryTensor:rho_new
                                                      secondaryTensor:[g maximumWithPrimaryTensor:rho secondaryTensor:c_eps name:nil]
                                                                 name:nil];
                MPSGraphTensor *beta_c = [g castTensor:beta_f toType:cdt name:nil];
                p = [g additionWithPrimaryTensor:r
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:beta_c secondaryTensor:p name:nil]
                                            name:nil];
                rho = rho_new;
            }
        }

        MPSGraphTensorData *td_b = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_rhs_buf shape:sh_n dataType:cdt];
        MPSGraphTensorData *td_ht = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_hat_t_buf shape:sh_p dataType:cdt];
        MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_xout_buf shape:sh_n dataType:cdt];

        NSDictionary *ftypes = @{
            tb : [[MPSGraphShapedType alloc] initWithShape:sh_n dataType:cdt],
            tht : [[MPSGraphShapedType alloc] initWithShape:sh_p dataType:cdt],
        };
        NSDictionary *dmap = @{tb : td_b, tht : td_ht, x : td_x};
        compile_mpsg_pair(g, ftypes, @[x], dmap, st);
    }
}

static bm_status run_mpsg_exec(MPSGraphExecutable *ex,
                               NSArray<MPSGraphTensorData *> *ins,
                               NSArray<MPSGraphTensorData *> *outs)
{
    if (ex == nil) return BM_ERR_UNSUPPORTED;
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_nvs_queue];
        if (mcb == nil) return BM_ERR_METAL;
        [ex encodeToCommandBuffer:mcb
                      inputsArray:ins
                     resultsArray:outs
              executionDescriptor:nil];
        return wait_nvs_cb(mcb);
    }
}

// ---------------------------------------------------------------------------
// Runners, Verification (Full Golden + Pure-Double Direct Spot-Checks), & Corrupt
// ---------------------------------------------------------------------------

static bm_nufft_buf nbuf(id<MTLBuffer> b)
{
    bm_nufft_buf r = {(__bridge void *)b, 0u};
    return r;
}

static bm_nufft_buf nbuf_null(void)
{
    bm_nufft_buf r = {NULL, 0u};
    return r;
}

static bm_status run_ours(nufft_vs_state *st)
{
    // Pass info == NULL inside timed calls for steady-state shared-event wait!
    bm_nufft_params prm = {0u, NUFFT_VS_WIDTH, 0u, 0u, 0u, 0u};
    switch (st->which) {
    case NV_TYPE1_2D:
        return bm_gpu_nufft_type1_2d_c32(
            st->eng, nbuf(st->bx[VS_OURS]), nbuf(st->by[VS_OURS]),
            nbuf(st->bin[VS_OURS]), st->m, st->n, st->n, st->batch,
            BM_NUFFT_SIGN_POS, nbuf(st->bout[VS_OURS]), &prm, NULL);
    case NV_TYPE2_2D:
        return bm_gpu_nufft_type2_2d_c32(
            st->eng, nbuf(st->bx[VS_OURS]), nbuf(st->by[VS_OURS]),
            nbuf(st->bin[VS_OURS]), st->m, st->n, st->n, st->batch,
            BM_NUFFT_SIGN_NEG, nbuf(st->bout[VS_OURS]), &prm, NULL);
    case NV_TYPE1_3D:
        return bm_gpu_nufft_type1_3d_c32(
            st->eng, nbuf(st->bx[VS_OURS]), nbuf(st->by[VS_OURS]),
            nbuf(st->bz[VS_OURS]), nbuf(st->bin[VS_OURS]), st->m, st->n, st->n,
            st->n, 1u, BM_NUFFT_SIGN_POS, nbuf(st->bout[VS_OURS]), &prm, NULL);
    case NV_TYPE3_2D:
        prm.type3_nf_x = st->nf;
        prm.type3_nf_y = st->nf;
        return bm_gpu_nufft_type3_2d_c32(
            st->eng, nbuf(st->bx[VS_OURS]), nbuf(st->by[VS_OURS]),
            nbuf(st->bin[VS_OURS]), st->m, nbuf(st->bsx[VS_OURS]),
            nbuf(st->bsy[VS_OURS]), st->k, 1u, BM_NUFFT_SIGN_POS,
            nbuf(st->bout[VS_OURS]), &prm, NULL);
    case NV_CZT:
        return bm_gpu_nufft_czt_c32(
            st->eng, nbuf(st->bin[VS_OURS]), st->n, st->n, st->batch,
            st->czt_a_re, st->czt_a_im, st->czt_w_re, st->czt_w_im,
            nbuf(st->bout[VS_OURS]), NULL, NULL);
    case NV_RECON_2D: {
        bm_nufft_recon_params rp = {0u,
                                    NUFFT_VS_WIDTH,
                                    BM_NUFFT_FLAG_RECON_FIXED_ITERS,
                                    NUFFT_VS_PM_ITERS,
                                    st->cg_iters,
                                    NUFFT_VS_RECON_LAMBDA,
                                    0.0f,
                                    0u};
        return bm_gpu_nufft_recon_2d_c32(
            st->eng, nbuf(st->bx[VS_OURS]), nbuf(st->by[VS_OURS]),
            nbuf(st->bin[VS_OURS]), nbuf_null(), st->m, st->n, st->n, 1u,
            BM_NUFFT_SIGN_NEG, nbuf(st->bout[VS_OURS]), nbuf_null(), &rp, NULL);
    }
    }
    return BM_ERR_ARG;
}

static bm_status run_base(nufft_vs_state *st, nufft_vs_cand cand)
{
    switch (st->which) {
    case NV_TYPE1_2D:
        base_vdsp_type1_2d(st);
        return BM_OK;
    case NV_TYPE2_2D:
        base_vdsp_type2_2d(st);
        return BM_OK;
    case NV_TYPE1_3D:
        base_vdsp_type1_3d(st);
        return BM_OK;
    case NV_TYPE3_2D:
        base_vdsp_type3_2d(st);
        return BM_OK;
    case NV_CZT:
        if (cand == NVC_MPSG_EX_L1) {
            return run_mpsg_exec(st->ex_l1, st->ex_l1_in, st->ex_l1_out);
        }
        if (cand == NVC_MPSG_EX_L0) {
            return run_mpsg_exec(st->ex_l0, st->ex_l0_in, st->ex_l0_out);
        }
        base_vdsp_czt(st);
        return BM_OK;
    case NV_RECON_2D:
        if (cand == NVC_MPSG_EX_L1 || cand == NVC_MPSG_EX_L0) {
            MPSGraphExecutable *ex = (cand == NVC_MPSG_EX_L1) ? st->ex_l1 : st->ex_l0;
            if (ex == nil) return BM_ERR_UNSUPPORTED;
            base_vdsp_recon_setup(st);
            const size_t ng = (size_t)st->n * st->n;
            const size_t p2 = (size_t)st->px * st->px;
            memcpy(st->mps_rhs_buf.contents, st->b_rhs, ng * 8u);
            float *ht_c = (float *)st->mps_hat_t_buf.contents;
            for (size_t i = 0u; i < p2; i++) {
                ht_c[2u * i] = st->b_hat_t[i];
                ht_c[2u * i + 1u] = 0.0f;
            }
            return run_mpsg_exec(ex,
                                 (cand == NVC_MPSG_EX_L1) ? st->ex_l1_in : st->ex_l0_in,
                                 (cand == NVC_MPSG_EX_L1) ? st->ex_l1_out : st->ex_l0_out);
        }
        base_vdsp_recon_2d(st);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static const char *cand_name(nufft_vs_cand c, nufft_vs_case w)
{
    if (c == NVC_MPSG_EX_L1) {
        return (w == NV_CZT) ? "MPSGraph.exL1.czt.ev"
                             : "MPSGraph.exL1.fft_cg.ev";
    }
    if (c == NVC_MPSG_EX_L0) {
        return (w == NV_CZT) ? "MPSGraph.exL0.czt.ev"
                             : "MPSGraph.exL0.fft_cg.ev";
    }
    switch (w) {
    case NV_TYPE1_2D: return "GCD10+vDSP_fft2d_zip.t1";
    case NV_TYPE2_2D: return "GCD10+vDSP_fft2d_zip.t2";
    case NV_TYPE1_3D: return "GCD10+vDSP_fft3d.t1";
    case NV_TYPE3_2D: return "GCD10+vDSP_fft2d_zip.t3";
    case NV_CZT:      return "GCD10+vDSP_fft_zip.czt";
    case NV_RECON_2D: return "GCD10+vDSP_fft2d.cg";
    }
    return "GCD10+vDSP";
}

static void zero_out(nufft_vs_state *st, int side)
{
    memset(st->bout[side].contents, 0, st->ref_cpx * 8u);
}

static void corrupt_out(nufft_vs_state *st, int side)
{
    float *p = (float *)st->bout[side].contents;
    // Corrupt enough elements to visibly fail rel_l2 AND spot-check!
    const size_t stride = st->ref_cpx > 64u ? (st->ref_cpx / 64u) : 1u;
    for (size_t i = 0u; i < st->ref_cpx; i += stride) {
        p[2u * i] += 100.0f;
        p[2u * i + 1u] -= 100.0f;
    }
    if (st->spot_cnt > 0u) {
        uint32_t s0 = st->spot_idx[0];
        p[2u * s0] += 100.0f;
    }
}

static int verify_side(const nufft_vs_state *st, int side, char *txt,
                       size_t tsz)
{
    const float *got = (const float *)st->bout[side].contents;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0u; i < st->ref_cpx; i++) {
        double gr = (double)got[2u * i], gi = (double)got[2u * i + 1u];
        double rr = (double)st->ref_out[2u * i], ri = (double)st->ref_out[2u * i + 1u];
        if (!isfinite(gr) || !isfinite(gi)) {
            snprintf(txt, tsz, "nonfinite at idx %zu", i);
            return 0;
        }
        double dr = gr - rr, di = gi - ri;
        err2 += dr * dr + di * di;
        ref2 += rr * rr + ri * ri;
    }
    double rel = ref2 > 0.0 ? sqrt(err2 / ref2) : sqrt(err2);
    const double tol = (st->which == NV_RECON_2D) ? 5e-4 : 5e-5;

    // Also verify pure-double direct O(MN)/O(MK)/O(N) spot-checks when present!
    double spot_rel = 0.0;
    if (st->spot_cnt > 0u) {
        double se2 = 0.0, sr2 = 0.0;
        for (uint32_t s = 0u; s < st->spot_cnt; s++) {
            uint32_t idx = st->spot_idx[s];
            double dr = (double)got[2u * idx] - st->spot_ref[2u * s];
            double di = (double)got[2u * idx + 1u] - st->spot_ref[2u * s + 1u];
            se2 += dr * dr + di * di;
            sr2 += st->spot_ref[2u * s] * st->spot_ref[2u * s] +
                   st->spot_ref[2u * s + 1u] * st->spot_ref[2u * s + 1u];
        }
        spot_rel = sr2 > 0.0 ? sqrt(se2 / sr2) : sqrt(se2);
    }

    int pass = (rel < tol) && (st->spot_cnt == 0u || spot_rel < 5e-5);
    if (st->spot_cnt > 0u) {
        snprintf(txt, tsz, "rel=%.2e direct=%.2e", rel, spot_rel);
    } else {
        snprintf(txt, tsz, "rel=%.2e", rel);
    }
    return pass;
}

static bm_status trial_base(nufft_vs_state *st, nufft_vs_cand cand,
                            double *ns_out)
{
    uint64_t wt0 = bm_cpu_now_ns();
    for (int w = 0; w < 16; w++) {
        bm_status s = run_base(st, cand);
        if (s != BM_OK) return s;
        if (w >= 1 && bm_cpu_now_ns() - wt0 >= NUFFT_VS_TRIAL_WARM_NS) break;
    }
    double samp[NUFFT_VS_TRIAL_SAMPLES];
    for (int r = 0; r < NUFFT_VS_TRIAL_SAMPLES; r++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_base(st, cand);
        if (s != BM_OK) return s;
        samp[r] = (double)(bm_cpu_now_ns() - t0);
    }
    *ns_out = median_double(samp, NUFFT_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status nufft_vs_sample(void *ptr, int side, uint32_t calls,
                                 uint64_t *ns)
{
    nufft_vs_state *st = (nufft_vs_state *)ptr;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = (side == VS_OURS) ? run_ours(st)
                                        : run_base(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Prepare Entry Point for All 6 NUFFT Cases
// ---------------------------------------------------------------------------

bm_status vs_nufft_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    const char *nm = request->name;

    nufft_vs_case which;
    int exp_dims = 0;
    if (strcmp(nm, "nufft.hetero.type1_2d.c32") == 0) {
        which = NV_TYPE1_2D; exp_dims = 3;
    } else if (strcmp(nm, "nufft.hetero.type2_2d.c32") == 0) {
        which = NV_TYPE2_2D; exp_dims = 3;
    } else if (strcmp(nm, "gpu.nufft.type1_3d.c32") == 0) {
        which = NV_TYPE1_3D; exp_dims = 2;
    } else if (strcmp(nm, "gpu.nufft.type3_2d.c32") == 0) {
        which = NV_TYPE3_2D; exp_dims = 2;
    } else if (strcmp(nm, "nufft.hetero.czt.c32") == 0) {
        which = NV_CZT; exp_dims = 2;
    } else if (strcmp(nm, "gpu.nufft.recon_2d.c32") == 0) {
        which = NV_RECON_2D; exp_dims = 3;
    } else {
        snprintf(message, message_size, "unknown nufft case '%s'", nm);
        return BM_ERR_ARG;
    }

    if (request->dim_count != exp_dims) {
        snprintf(message, message_size, "%s expects %d dimension(s)", nm, exp_dims);
        return BM_ERR_ARG;
    }
    // Strict CLI overflow guard BEFORE casting to uint32_t!
    for (int i = 0; i < exp_dims; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            snprintf(message, message_size, "%s dimension %d out of range", nm, i);
            return BM_ERR_ARG;
        }
    }

    bm_status status = open_nufft_metal(message, message_size);
    if (status != BM_OK) return status;

    nufft_vs_state *st = (nufft_vs_state *)calloc(1u, sizeof(nufft_vs_state));
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", nm);
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->corrupt = request->corrupt;

    // Parse & validate shape parameters + compute working memory budget <= 6 GiB
    uint64_t est_mem = 0ull;
    uint64_t bytes = 0ull;
    double flops = 0.0;
    bm_nufft_mode mode = BM_NUFFT_GPU;

    if (which == NV_TYPE1_2D || which == NV_TYPE2_2D) {
        mode = BM_NUFFT_HETERO;
        st->n = (uint32_t)request->dims[0];
        st->m = (uint32_t)request->dims[1];
        st->batch = (uint32_t)request->dims[2];
        if (st->n > BM_NUFFT_MAX_2D || st->m > BM_NUFFT_MAX_POINTS ||
            st->batch > BM_NUFFT_MAX_BATCH) {
            return nufft_vs_fail(st, BM_ERR_RANGE, message, message_size, nm, "shape exceeds limits");
        }
        st->nf = bm_nufft_fine_len(st->n, NUFFT_VS_WIDTH);
        st->lg_nf = log2_u32(st->nf);
        const uint64_t ng = (uint64_t)st->n * st->n;
        const uint64_t nf2 = (uint64_t)st->nf * st->nf;
        st->ref_cpx = (which == NV_TYPE1_2D) ? (size_t)(st->batch * ng)
                                             : (size_t)(st->batch * st->m);
        est_mem = 2ull * (st->m * 8ull + st->batch * (st->m + ng) * 8ull) +
                  st->ref_cpx * 8ull + nf2 * 32ull + st->m * 8ull;
        bytes = (uint64_t)st->m * 8ull + (uint64_t)st->batch * (st->m + ng) * 8ull;
        flops = (double)st->batch *
                ((double)st->m * (64.0 * 4.0 + 160.0) +
                 5.0 * (double)nf2 * (double)(2u * st->lg_nf));
    } else if (which == NV_TYPE1_3D) {
        mode = BM_NUFFT_GPU;
        st->n = (uint32_t)request->dims[0];
        st->m = (uint32_t)request->dims[1];
        st->batch = 1u;
        if (st->n > BM_NUFFT_MAX_3D || st->m > BM_NUFFT_MAX_POINTS) {
            return nufft_vs_fail(st, BM_ERR_RANGE, message, message_size, nm, "shape exceeds limits");
        }
        st->nf = bm_nufft_fine_len(st->n, NUFFT_VS_WIDTH);
        st->lg_nf = log2_u32(st->nf);
        const uint64_t ng = (uint64_t)st->n * st->n * st->n;
        const uint64_t nf3 = (uint64_t)st->nf * st->nf * st->nf;
        st->ref_cpx = (size_t)ng;
        est_mem = 2ull * (st->m * 12ull + (st->m + ng) * 8ull) +
                  ng * 8ull + nf3 * 32ull + st->m * 8ull;
        bytes = (uint64_t)st->m * 20ull + ng * 8ull;
        flops = (double)st->m * (512.0 * 4.0 + 240.0) +
                5.0 * (double)nf3 * (double)(3u * st->lg_nf);
    } else if (which == NV_TYPE3_2D) {
        mode = BM_NUFFT_GPU;
        st->m = (uint32_t)request->dims[0];
        st->k = (uint32_t)request->dims[1];
        st->batch = 1u;
        if (st->m > BM_NUFFT_MAX_POINTS || st->k > BM_NUFFT_MAX_POINTS) {
            return nufft_vs_fail(st, BM_ERR_RANGE, message, message_size, nm, "shape exceeds limits");
        }
        // Space-bandwidth X=10, S=10 -> need = 8/pi*100 + 20 = 275 -> nf = 512!
        st->nf = 512u;
        st->lg_nf = 9u;
        st->ref_cpx = (size_t)st->k;
        const uint64_t nf2 = (uint64_t)st->nf * st->nf;
        est_mem = 2ull * ((st->m + st->k) * 16ull) + st->k * 8ull +
                  nf2 * 32ull + st->m * 8ull;
        bytes = ((uint64_t)st->m + st->k) * 16ull;
        flops = ((double)st->m + (double)st->k) * (64.0 * 4.0 + 200.0) +
                10.0 * (double)nf2 * (double)(2u * st->lg_nf);
    } else if (which == NV_CZT) {
        mode = BM_NUFFT_HETERO;
        st->n = (uint32_t)request->dims[0];
        st->batch = (uint32_t)request->dims[1];
        st->nf = bm_nufft_czt_fft_len(st->n, st->n);
        if (st->nf == 0u || st->batch > BM_NUFFT_MAX_BATCH) {
            return nufft_vs_fail(st, BM_ERR_RANGE, message, message_size, nm, "shape exceeds limits");
        }
        st->lg_nf = log2_u32(st->nf);
        st->ref_cpx = (size_t)((uint64_t)st->batch * st->n);
        const uint32_t nt = st->batch < NUFFT_VS_PARTS ? st->batch : NUFFT_VS_PARTS;
        est_mem = 4ull * st->ref_cpx * 8ull + st->ref_cpx * 8ull +
                  (uint64_t)nt * st->nf * 16ull + (uint64_t)st->nf * 32ull;
        bytes = 2ull * st->ref_cpx * 8ull;
        flops = (double)st->batch * (10.0 * (double)st->nf * (double)st->lg_nf +
                                     12.0 * (double)st->n + 6.0 * (double)st->nf);
    } else {
        // NV_RECON_2D: N x M x iters
        mode = BM_NUFFT_GPU;
        st->n = (uint32_t)request->dims[0];
        st->m = (uint32_t)request->dims[1];
        st->cg_iters = (uint32_t)request->dims[2];
        st->batch = 1u;
        if (st->n > BM_NUFFT_MAX_2D || st->m > BM_NUFFT_MAX_POINTS ||
            st->cg_iters == 0u || st->cg_iters > BM_NUFFT_MAX_CG_ITERS) {
            return nufft_vs_fail(st, BM_ERR_RANGE, message, message_size, nm, "shape exceeds limits");
        }
        st->nf = bm_nufft_fine_len(st->n, NUFFT_VS_WIDTH);
        st->lg_nf = log2_u32(st->nf);
        st->px = next_pow2_u32(2u * st->n);
        if (st->px < 16u) st->px = 16u;
        st->lg_px = log2_u32(st->px);
        const uint64_t ng = (uint64_t)st->n * st->n;
        const uint64_t p2 = (uint64_t)st->px * st->px;
        const uint64_t tnf2 = (uint64_t)(st->px * 2u) * (st->px * 2u);
        st->ref_cpx = (size_t)ng;
        est_mem = 2ull * (st->m * 16ull + ng * 8ull) + ng * 48ull +
                  p2 * 32ull + tnf2 * 16ull + st->m * 16ull;
        bytes = (uint64_t)st->m * 16ull + ng * 8ull;
        flops = (double)NUFFT_VS_PM_ITERS * (double)st->m * 300.0 +
                (double)st->cg_iters * (10.0 * (double)p2 * (double)(2u * st->lg_px) +
                                        24.0 * (double)ng);
    }

    if (est_mem > NUFFT_VS_MAX_MEM_BYTES) {
        return nufft_vs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                             "working set exceeds 6 GiB limit");
    }

    @autoreleasepool {
        char emsg[256] = "";
        status = bm_gpu_nufft_create((__bridge void *)g_nvs_dev,
                                     (__bridge void *)g_nvs_queue, mode,
                                     &st->eng, emsg, sizeof emsg);
        if (status != BM_OK) {
            return nufft_vs_fail(st, status, message, message_size, nm, emsg);
        }

        st->ref_out = (float *)malloc(st->ref_cpx * 8u);
        if (st->ref_out == NULL) {
            return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom ref_out");
        }

        uint64_t rng = 0x163F0001ull ^ ((uint64_t)which << 40) ^
                       ((uint64_t)st->n << 16) ^ (uint64_t)st->m ^
                       ((uint64_t)st->batch << 8);

        // Allocate shared Metal buffers, populate inputs, build golden ref & workspaces
        if (which == NV_TYPE1_2D || which == NV_TYPE2_2D) {
            const size_t ng = (size_t)st->n * st->n;
            const size_t in_b = (which == NV_TYPE1_2D) ? ((size_t)st->batch * st->m * 8u)
                                                       : ((size_t)st->batch * ng * 8u);
            const size_t out_b = st->ref_cpx * 8u;
            for (int s = 0; s < 2; s++) {
                st->bx[s] = new_nvs_shared((uint64_t)st->m * 4u);
                st->by[s] = new_nvs_shared((uint64_t)st->m * 4u);
                st->bin[s] = new_nvs_shared(in_b);
                st->bout[s] = new_nvs_shared(out_b);
                if (!st->bx[s] || !st->by[s] || !st->bin[s] || !st->bout[s]) {
                    return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom metal bufs");
                }
            }
            float *px = (float *)st->bx[VS_OURS].contents;
            float *py = (float *)st->by[VS_OURS].contents;
            float *pin = (float *)st->bin[VS_OURS].contents;
            for (uint32_t j = 0u; j < st->m; j++) {
                px[j] = rng_f(&rng, -M_PI, M_PI);
                py[j] = rng_f(&rng, -M_PI, M_PI);
            }
            for (size_t i = 0u; i < in_b / 4u; i++) pin[i] = rng_f(&rng, -1.0, 1.0);
            memcpy(st->bx[VS_BASE].contents, px, (size_t)st->m * 4u);
            memcpy(st->by[VS_BASE].contents, py, (size_t)st->m * 4u);
            memcpy(st->bin[VS_BASE].contents, pin, in_b);

            st->vdsp_setup = vDSP_create_fftsetup(st->lg_nf, kFFTRadix2);
            const size_t nf2 = (size_t)st->nf * st->nf;
            st->b_deconv = (float *)malloc((size_t)st->n * sizeof(float));
            st->b_re = (float *)malloc(nf2 * sizeof(float));
            st->b_im = (float *)malloc(nf2 * sizeof(float));
            st->b_bin_cnt = (uint32_t *)malloc(NUFFT_VS_PARTS * sizeof(uint32_t));
            st->b_bin_off = (uint32_t *)malloc(NUFFT_VS_PARTS * sizeof(uint32_t));
            st->b_sorted = (uint32_t *)malloc((size_t)st->m * sizeof(uint32_t));
            if (!st->vdsp_setup || !st->b_deconv || !st->b_re || !st->b_im ||
                !st->b_bin_cnt || !st->b_bin_off || !st->b_sorted) {
                return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom vdsp ws");
            }
            base_build_deconv(st->n, st->nf, NUFFT_VS_WIDTH, st->b_deconv);

            bm_nufft_params prm = {0u, NUFFT_VS_WIDTH, 0u, 0u, 0u, 0u};
            if (which == NV_TYPE1_2D) {
                status = bm_cpu_nufft_type1_2d_c32(px, py, pin, st->m, st->n, st->n,
                                                   st->batch, BM_NUFFT_SIGN_POS,
                                                   st->ref_out, &prm, NULL);
            } else {
                status = bm_cpu_nufft_type2_2d_c32(px, py, pin, st->m, st->n, st->n,
                                                   st->batch, BM_NUFFT_SIGN_NEG,
                                                   st->ref_out, &prm, NULL);
            }
            if (status != BM_OK) {
                return nufft_vs_fail(st, status, message, message_size, nm, "cpu ref failed");
            }

            // Independent pure-double direct O(MN) spot-checks (16 elements!)
            st->spot_cnt = 16u;
            st->spot_idx = (uint32_t *)malloc(16u * sizeof(uint32_t));
            st->spot_ref = (double *)malloc(32u * sizeof(double));
            if (!st->spot_idx || !st->spot_ref) {
                return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom spot");
            }
            const int32_t half = (int32_t)(st->n >> 1);
            if (which == NV_TYPE1_2D) {
                for (uint32_t s = 0u; s < 16u; s++) {
                    uint32_t ix = (uint32_t)((s * 17u + 3u) % st->n);
                    uint32_t iy = (uint32_t)((s * 29u + 7u) % st->n);
                    uint32_t idx = iy * st->n + ix;
                    st->spot_idx[s] = idx;
                    double kx = (double)((int32_t)ix - half);
                    double ky = (double)((int32_t)iy - half);
                    double sr = 0.0, si = 0.0;
                    for (uint32_t j = 0u; j < st->m; j++) {
                        double ang = kx * (double)px[j] + ky * (double)py[j];
                        double cs = cos(ang), sn = sin(ang);
                        sr += (double)pin[2u * j] * cs - (double)pin[2u * j + 1u] * sn;
                        si += (double)pin[2u * j] * sn + (double)pin[2u * j + 1u] * cs;
                    }
                    st->spot_ref[2u * s] = sr;
                    st->spot_ref[2u * s + 1u] = si;
                }
            } else {
                for (uint32_t s = 0u; s < 16u; s++) {
                    uint32_t j = (uint32_t)((s * 997u + 13u) % st->m);
                    st->spot_idx[s] = j;
                    double xj = (double)px[j], yj = (double)py[j];
                    double sr = 0.0, si = 0.0;
                    for (uint32_t iy = 0u; iy < st->n; iy++) {
                        double ky = (double)((int32_t)iy - half);
                        for (uint32_t ix = 0u; ix < st->n; ix++) {
                            double kx = (double)((int32_t)ix - half);
                            double ang = -(kx * xj + ky * yj);
                            double cs = cos(ang), sn = sin(ang);
                            size_t gi = (size_t)iy * st->n + ix;
                            sr += (double)pin[2u * gi] * cs - (double)pin[2u * gi + 1u] * sn;
                            si += (double)pin[2u * gi] * sn + (double)pin[2u * gi + 1u] * cs;
                        }
                    }
                    st->spot_ref[2u * s] = sr;
                    st->spot_ref[2u * s + 1u] = si;
                }
            }
        } else if (which == NV_TYPE1_3D) {
            const size_t ng = (size_t)st->n * st->n * st->n;
            for (int s = 0; s < 2; s++) {
                st->bx[s] = new_nvs_shared((uint64_t)st->m * 4u);
                st->by[s] = new_nvs_shared((uint64_t)st->m * 4u);
                st->bz[s] = new_nvs_shared((uint64_t)st->m * 4u);
                st->bin[s] = new_nvs_shared((uint64_t)st->m * 8u);
                st->bout[s] = new_nvs_shared(ng * 8u);
                if (!st->bx[s] || !st->by[s] || !st->bz[s] || !st->bin[s] || !st->bout[s]) {
                    return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom metal bufs");
                }
            }
            float *px = (float *)st->bx[VS_OURS].contents;
            float *py = (float *)st->by[VS_OURS].contents;
            float *pz = (float *)st->bz[VS_OURS].contents;
            float *pc = (float *)st->bin[VS_OURS].contents;
            for (uint32_t j = 0u; j < st->m; j++) {
                px[j] = rng_f(&rng, -M_PI, M_PI);
                py[j] = rng_f(&rng, -M_PI, M_PI);
                pz[j] = rng_f(&rng, -M_PI, M_PI);
                pc[2u * j] = rng_f(&rng, -1.0, 1.0);
                pc[2u * j + 1u] = rng_f(&rng, -1.0, 1.0);
            }
            memcpy(st->bx[VS_BASE].contents, px, (size_t)st->m * 4u);
            memcpy(st->by[VS_BASE].contents, py, (size_t)st->m * 4u);
            memcpy(st->bz[VS_BASE].contents, pz, (size_t)st->m * 4u);
            memcpy(st->bin[VS_BASE].contents, pc, (size_t)st->m * 8u);

            st->vdsp_setup = vDSP_create_fftsetup(st->lg_nf, kFFTRadix2);
            const size_t nf3 = (size_t)st->nf * st->nf * st->nf;
            st->b_deconv = (float *)malloc((size_t)st->n * sizeof(float));
            st->b_re = (float *)malloc(nf3 * sizeof(float));
            st->b_im = (float *)malloc(nf3 * sizeof(float));
            st->b_bin_cnt = (uint32_t *)malloc(NUFFT_VS_PARTS * sizeof(uint32_t));
            st->b_bin_off = (uint32_t *)malloc(NUFFT_VS_PARTS * sizeof(uint32_t));
            st->b_sorted = (uint32_t *)malloc((size_t)st->m * sizeof(uint32_t));
            if (!st->vdsp_setup || !st->b_deconv || !st->b_re || !st->b_im ||
                !st->b_bin_cnt || !st->b_bin_off || !st->b_sorted) {
                return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom 3d ws");
            }
            base_build_deconv(st->n, st->nf, NUFFT_VS_WIDTH, st->b_deconv);

            bm_nufft_params prm = {0u, NUFFT_VS_WIDTH, 0u, 0u, 0u, 0u};
            status = bm_cpu_nufft_type1_3d_c32(px, py, pz, pc, st->m, st->n, st->n,
                                               st->n, 1u, BM_NUFFT_SIGN_POS,
                                               st->ref_out, &prm, NULL);
            if (status != BM_OK) {
                return nufft_vs_fail(st, status, message, message_size, nm, "cpu 3d ref failed");
            }
            // Pure-double direct O(M) spot-check on 8 3D modes
            st->spot_cnt = 8u;
            st->spot_idx = (uint32_t *)malloc(8u * sizeof(uint32_t));
            st->spot_ref = (double *)malloc(16u * sizeof(double));
            if (!st->spot_idx || !st->spot_ref) {
                return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom spot");
            }
            const int32_t half = (int32_t)(st->n >> 1);
            for (uint32_t s = 0u; s < 8u; s++) {
                uint32_t ix = (s * 7u + 1u) % st->n;
                uint32_t iy = (s * 11u + 3u) % st->n;
                uint32_t iz = (s * 13u + 5u) % st->n;
                st->spot_idx[s] = (iz * st->n + iy) * st->n + ix;
                double kx = (double)((int32_t)ix - half);
                double ky = (double)((int32_t)iy - half);
                double kz = (double)((int32_t)iz - half);
                double sr = 0.0, si = 0.0;
                for (uint32_t j = 0u; j < st->m; j++) {
                    double ang = kx * px[j] + ky * py[j] + kz * pz[j];
                    double cs = cos(ang), sn = sin(ang);
                    sr += (double)pc[2u * j] * cs - (double)pc[2u * j + 1u] * sn;
                    si += (double)pc[2u * j] * sn + (double)pc[2u * j + 1u] * cs;
                }
                st->spot_ref[2u * s] = sr;
                st->spot_ref[2u * s + 1u] = si;
            }
        } else if (which == NV_TYPE3_2D) {
            for (int s = 0; s < 2; s++) {
                st->bx[s] = new_nvs_shared((uint64_t)st->m * 4u);
                st->by[s] = new_nvs_shared((uint64_t)st->m * 4u);
                st->bsx[s] = new_nvs_shared((uint64_t)st->k * 4u);
                st->bsy[s] = new_nvs_shared((uint64_t)st->k * 4u);
                st->bin[s] = new_nvs_shared((uint64_t)st->m * 8u);
                st->bout[s] = new_nvs_shared((uint64_t)st->k * 8u);
                if (!st->bx[s] || !st->by[s] || !st->bsx[s] || !st->bsy[s] ||
                    !st->bin[s] || !st->bout[s]) {
                    return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom metal bufs");
                }
            }
            float *px = (float *)st->bx[VS_OURS].contents;
            float *py = (float *)st->by[VS_OURS].contents;
            float *psx = (float *)st->bsx[VS_OURS].contents;
            float *psy = (float *)st->bsy[VS_OURS].contents;
            float *pc = (float *)st->bin[VS_OURS].contents;
            // Shifted asymmetric 2D source & frequency domains (X=10, S=10 -> nf=512)
            for (uint32_t j = 0u; j < st->m; j++) {
                px[j] = rng_f(&rng, -6.5, 13.5);
                py[j] = rng_f(&rng, -12.2, 7.8);
                pc[2u * j] = rng_f(&rng, -1.0, 1.0);
                pc[2u * j + 1u] = rng_f(&rng, -1.0, 1.0);
            }
            for (uint32_t i = 0u; i < st->k; i++) {
                psx[i] = rng_f(&rng, -14.1, 5.9);
                psy[i] = rng_f(&rng, -8.3, 11.7);
            }
            memcpy(st->bx[VS_BASE].contents, px, (size_t)st->m * 4u);
            memcpy(st->by[VS_BASE].contents, py, (size_t)st->m * 4u);
            memcpy(st->bsx[VS_BASE].contents, psx, (size_t)st->k * 4u);
            memcpy(st->bsy[VS_BASE].contents, psy, (size_t)st->k * 4u);
            memcpy(st->bin[VS_BASE].contents, pc, (size_t)st->m * 8u);

            st->vdsp_setup = vDSP_create_fftsetup(st->lg_nf, kFFTRadix2);
            const size_t nf2 = (size_t)st->nf * st->nf;
            st->b_t3_deconv = (float *)malloc((size_t)(st->nf >> 1) * sizeof(float));
            st->b_re = (float *)malloc(nf2 * sizeof(float));
            st->b_im = (float *)malloc(nf2 * sizeof(float));
            st->b_bin_cnt = (uint32_t *)malloc(NUFFT_VS_PARTS * sizeof(uint32_t));
            st->b_bin_off = (uint32_t *)malloc(NUFFT_VS_PARTS * sizeof(uint32_t));
            st->b_sorted = (uint32_t *)malloc((size_t)st->m * sizeof(uint32_t));
            if (!st->vdsp_setup || !st->b_t3_deconv || !st->b_re || !st->b_im ||
                !st->b_bin_cnt || !st->b_bin_off || !st->b_sorted) {
                return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom t3 ws");
            }
            base_build_deconv(st->nf >> 1, st->nf, NUFFT_VS_WIDTH, st->b_t3_deconv);

            bm_nufft_params prm = {0u, NUFFT_VS_WIDTH, 0u, st->nf, st->nf, 0u};
            status = bm_cpu_nufft_type3_2d_c32(px, py, pc, st->m, psx, psy, st->k,
                                               1u, BM_NUFFT_SIGN_POS, st->ref_out,
                                               &prm, NULL);
            if (status != BM_OK) {
                return nufft_vs_fail(st, status, message, message_size, nm, "cpu t3 ref failed");
            }
            // Direct O(M) Type-3 spot-check on 12 target frequencies
            st->spot_cnt = 12u;
            st->spot_idx = (uint32_t *)malloc(12u * sizeof(uint32_t));
            st->spot_ref = (double *)malloc(24u * sizeof(double));
            if (!st->spot_idx || !st->spot_ref) {
                return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom spot");
            }
            for (uint32_t s = 0u; s < 12u; s++) {
                uint32_t idx = (s * 733u + 19u) % st->k;
                st->spot_idx[s] = idx;
                double sxi = (double)psx[idx], syi = (double)psy[idx];
                double sr = 0.0, si = 0.0;
                for (uint32_t j = 0u; j < st->m; j++) {
                    double ang = sxi * px[j] + syi * py[j];
                    double cs = cos(ang), sn = sin(ang);
                    sr += (double)pc[2u * j] * cs - (double)pc[2u * j + 1u] * sn;
                    si += (double)pc[2u * j] * sn + (double)pc[2u * j + 1u] * cs;
                }
                st->spot_ref[2u * s] = sr;
                st->spot_ref[2u * s + 1u] = si;
            }
        } else if (which == NV_CZT) {
            const size_t nbytes = st->ref_cpx * 8u;
            for (int s = 0; s < 2; s++) {
                st->bin[s] = new_nvs_shared(nbytes);
                st->bout[s] = new_nvs_shared(nbytes);
                if (!st->bin[s] || !st->bout[s]) {
                    return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom czt bufs");
                }
            }
            float *px = (float *)st->bin[VS_OURS].contents;
            for (size_t i = 0u; i < st->ref_cpx * 2u; i++) px[i] = rng_f(&rng, -1.0, 1.0);
            memcpy(st->bin[VS_BASE].contents, px, nbytes);

            // Prime-length Zoom-FFT contour on magnitude-1 circle
            st->czt_a_re = (float)cos(0.35);
            st->czt_a_im = (float)sin(0.35);
            const double dth = -2.0 * M_PI / (double)st->n;
            st->czt_w_re = (float)cos(dth);
            st->czt_w_im = (float)sin(dth);

            st->vdsp_setup = vDSP_create_fftsetup(st->lg_nf, kFFTRadix2);
            const uint32_t L = st->nf, n = st->n;
            const uint32_t nt = st->batch < NUFFT_VS_PARTS ? st->batch : NUFFT_VS_PARTS;
            st->b_pre_r = (float *)malloc((size_t)n * sizeof(float));
            st->b_pre_i = (float *)malloc((size_t)n * sizeof(float));
            st->b_post_r = (float *)malloc((size_t)n * sizeof(float));
            st->b_post_i = (float *)malloc((size_t)n * sizeof(float));
            st->b_h_r = (float *)calloc((size_t)L, sizeof(float));
            st->b_h_i = (float *)calloc((size_t)L, sizeof(float));
            st->b_th_re = (float *)malloc((size_t)nt * L * sizeof(float));
            st->b_th_im = (float *)malloc((size_t)nt * L * sizeof(float));
            if (!st->vdsp_setup || !st->b_pre_r || !st->b_pre_i ||
                !st->b_post_r || !st->b_post_i || !st->b_h_r || !st->b_h_i ||
                !st->b_th_re || !st->b_th_im) {
                return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom czt ws");
            }
            const double ta = atan2((double)st->czt_a_im, (double)st->czt_a_re);
            const double tw = atan2((double)st->czt_w_im, (double)st->czt_w_re);
            for (uint32_t i = 0u; i < n; i++) {
                double p_pre = -(double)i * ta + 0.5 * (double)i * (double)i * tw;
                double p_post = 0.5 * (double)i * (double)i * tw;
                st->b_pre_r[i] = (float)cos(p_pre);
                st->b_pre_i[i] = (float)sin(p_pre);
                st->b_post_r[i] = (float)cos(p_post);
                st->b_post_i[i] = (float)sin(p_post);
                double p_h = -0.5 * (double)i * (double)i * tw;
                float hr = (float)cos(p_h), hi = (float)sin(p_h);
                st->b_h_r[i] = hr;
                st->b_h_i[i] = hi;
                if (i > 0u) {
                    st->b_h_r[L - i] = hr;
                    st->b_h_i[L - i] = hi;
                }
            }
            DSPSplitComplex hsc = {st->b_h_r, st->b_h_i};
            vDSP_fft_zip(st->vdsp_setup, &hsc, 1, st->lg_nf, kFFTDirection_Forward);

            // Build Apple MPSGraph compiled Bluestein CZT candidate!
            build_mpsg_czt(st);

            status = bm_cpu_nufft_czt_c32(px, n, n, st->batch, st->czt_a_re,
                                          st->czt_a_im, st->czt_w_re,
                                          st->czt_w_im, st->ref_out, NULL, NULL);
            if (status != BM_OK) {
                return nufft_vs_fail(st, status, message, message_size, nm, "cpu czt ref failed");
            }
            // Direct O(N) pure-double CZT spot-check on 12 outputs
            st->spot_cnt = 12u;
            st->spot_idx = (uint32_t *)malloc(12u * sizeof(uint32_t));
            st->spot_ref = (double *)malloc(24u * sizeof(double));
            if (!st->spot_idx || !st->spot_ref) {
                return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom spot");
            }
            for (uint32_t s = 0u; s < 12u; s++) {
                uint32_t k = (s * 317u + 11u) % n;
                st->spot_idx[s] = k;
                double tr = -ta + (double)k * tw;
                double sr = 0.0, si = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    double ang = (double)i * tr;
                    double cs = cos(ang), sn = sin(ang);
                    sr += (double)px[2u * i] * cs - (double)px[2u * i + 1u] * sn;
                    si += (double)px[2u * i] * sn + (double)px[2u * i + 1u] * cs;
                }
                st->spot_ref[2u * s] = sr;
                st->spot_ref[2u * s + 1u] = si;
            }
        } else {
            // NV_RECON_2D
            const size_t ng = (size_t)st->n * st->n;
            for (int s = 0; s < 2; s++) {
                st->bx[s] = new_nvs_shared((uint64_t)st->m * 4u);
                st->by[s] = new_nvs_shared((uint64_t)st->m * 4u);
                st->bin[s] = new_nvs_shared((uint64_t)st->m * 8u);
                st->bout[s] = new_nvs_shared(ng * 8u);
                if (!st->bx[s] || !st->by[s] || !st->bin[s] || !st->bout[s]) {
                    return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom recon bufs");
                }
            }
            float *px = (float *)st->bx[VS_OURS].contents;
            float *py = (float *)st->by[VS_OURS].contents;
            float *ym = (float *)st->bin[VS_OURS].contents;
            base_build_radial_traj(st->m, px, py);
            float *ph = (float *)malloc(ng * 8u);
            if (ph == NULL) {
                return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom phantom");
            }
            base_build_phantom_2d(st->n, st->n, ph);
            bm_nufft_params fp = {0u, NUFFT_VS_WIDTH, 0u, 0u, 0u, 0u};
            status = bm_cpu_nufft_type2_2d_c32(px, py, ph, st->m, st->n, st->n,
                                               1u, BM_NUFFT_SIGN_NEG, ym, &fp, NULL);
            free(ph);
            if (status != BM_OK) {
                return nufft_vs_fail(st, status, message, message_size, nm, "recon synth fwd failed");
            }
            memcpy(st->bx[VS_BASE].contents, px, (size_t)st->m * 4u);
            memcpy(st->by[VS_BASE].contents, py, (size_t)st->m * 4u);
            memcpy(st->bin[VS_BASE].contents, ym, (size_t)st->m * 8u);

            const uint32_t tnf = st->px * 2u;
            const size_t tnf2 = (size_t)tnf * tnf;
            const size_t nf2 = (size_t)st->nf * st->nf;
            const size_t p2 = (size_t)st->px * st->px;
            st->vdsp_setup = vDSP_create_fftsetup(st->lg_nf, kFFTRadix2);
            st->vdsp_setup_2n = vDSP_create_fftsetup(log2_u32(tnf), kFFTRadix2);
            st->b_deconv = (float *)malloc((size_t)st->n * sizeof(float));
            st->b_t3_deconv = (float *)malloc((size_t)st->px * sizeof(float));
            st->b_re = (float *)malloc(tnf2 * sizeof(float));
            st->b_im = (float *)malloc(tnf2 * sizeof(float));
            st->b_re2 = (float *)malloc((size_t)st->m * 2u * sizeof(float));
            st->b_pm_grid = (float *)malloc(nf2 * sizeof(float));
            st->b_w = (float *)malloc((size_t)st->m * sizeof(float));
            st->b_hat_t = (float *)malloc(p2 * sizeof(float));
            st->b_rhs = (float *)malloc(ng * 8u);
            st->b_r = (float *)malloc(ng * 8u);
            st->b_p = (float *)malloc(p2 * 8u);
            st->b_q = (float *)malloc(ng * 8u);
            st->b_bin_cnt = (uint32_t *)malloc(NUFFT_VS_PARTS * sizeof(uint32_t));
            st->b_bin_off = (uint32_t *)malloc(NUFFT_VS_PARTS * sizeof(uint32_t));
            st->b_sorted = (uint32_t *)malloc((size_t)st->m * sizeof(uint32_t));
            if (!st->vdsp_setup || !st->vdsp_setup_2n || !st->b_deconv ||
                !st->b_t3_deconv || !st->b_re || !st->b_im || !st->b_re2 ||
                !st->b_pm_grid || !st->b_w || !st->b_hat_t || !st->b_rhs ||
                !st->b_r || !st->b_p || !st->b_q || !st->b_bin_cnt ||
                !st->b_bin_off || !st->b_sorted) {
                return nufft_vs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom recon ws");
            }
            base_build_deconv(st->n, st->nf, NUFFT_VS_WIDTH, st->b_deconv);
            base_build_deconv(st->px, tnf, NUFFT_VS_WIDTH, st->b_t3_deconv);

            build_mpsg_recon_cg(st);

            bm_nufft_recon_params rp = {0u,
                                        NUFFT_VS_WIDTH,
                                        BM_NUFFT_FLAG_RECON_FIXED_ITERS,
                                        NUFFT_VS_PM_ITERS,
                                        st->cg_iters,
                                        NUFFT_VS_RECON_LAMBDA,
                                        0.0f,
                                        0u};
            status = bm_cpu_nufft_recon_2d_c32(px, py, ym, NULL, st->m, st->n,
                                               st->n, 1u, BM_NUFFT_SIGN_NEG,
                                               st->ref_out, NULL, &rp, NULL);
            if (status != BM_OK) {
                return nufft_vs_fail(st, status, message, message_size, nm, "cpu recon ref failed");
            }
        }

        // Run ours once on zeroed output & verify
        zero_out(st, VS_OURS);
        status = run_ours(st);
        if (status != BM_OK) {
            char why[64];
            snprintf(why, sizeof why, "ours failed (%s)", bm_status_str(status));
            return nufft_vs_fail(st, status, message, message_size, nm, why);
        }
        if (st->corrupt == VS_OURS) corrupt_out(st, VS_OURS);
        pair->check_pass[VS_OURS] = verify_side(
            st, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Race all applicable Apple baselines (vDSP+GCD & MPSGraph exL1/exL0)
        const nufft_vs_cand cands[3] = {NVC_VDSP_GCD, NVC_MPSG_EX_L1, NVC_MPSG_EX_L0};
        const int ncand = (which == NV_CZT || which == NV_RECON_2D) ? 3 : 1;
        int best = -1;
        double best_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncand; ci++) {
            zero_out(st, VS_BASE);
            bm_status rs = run_base(st, cands[ci]);
            char ctxt[sizeof pair->check[0]] = "";
            const int ok = (rs == BM_OK) && verify_side(st, VS_BASE, ctxt, sizeof ctxt);
            double ns = INFINITY;
            if (ok && trial_base(st, cands[ci], &ns) != BM_OK) ns = INFINITY;
            const double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                int nw = snprintf(pair->trials + used, sizeof pair->trials - used,
                                  "%s%s=%.4g", ci == 0 ? "" : " ",
                                  cand_name(cands[ci], which), ns);
                if (nw > 0) {
                    size_t rem = sizeof pair->trials - used;
                    used += (size_t)nw < rem ? (size_t)nw : rem;
                }
            }
            if (sh < best_shown) {
                best_shown = sh;
                best = ci;
            }
        }
        if (best < 0) {
            char why[sizeof pair->trials + 32];
            snprintf(why, sizeof why, "no baseline passed (%s)", pair->trials);
            return nufft_vs_fail(st, BM_ERR_GPU, message, message_size, nm, why);
        }
        st->base_cand = cands[best];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cand_name(st->base_cand, which));

        zero_out(st, VS_BASE);
        status = run_base(st, st->base_cand);
        if (status != BM_OK) {
            return nufft_vs_fail(st, status, message, message_size, nm,
                                 "winning base failed");
        }
        if (st->corrupt == VS_BASE) corrupt_out(st, VS_BASE);
        pair->check_pass[VS_BASE] = verify_side(
            st, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO split calibration outside timed blocks!
        if (pair->check_pass[VS_OURS]) {
            for (int w = 0; w < NUFFT_VS_SETTLE_CALLS; w++) (void)run_ours(st);
        }

        pair->state = st;
        pair->sample = nufft_vs_sample;
        pair->release = nufft_vs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        return BM_OK;
    }
}
