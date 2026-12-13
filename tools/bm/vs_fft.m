// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/fft.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define FFT_VS_GPU_TRIAL_SAMPLES 5
#define FFT_VS_GPU_TRIAL_WARM_NS 15000000ull
#define FFT_VS_CPU_TRIAL_SAMPLES 9
#define FFT_VS_CPU_TRIAL_WARM_NS 1500000ull
#define FFT_VS_SPIN_TIMEOUT_NS 10000000000ull
#define FFT_VS_REL_TOL 1e-5
#define FFT_VS_MAX_CANDS 6

typedef enum fft_vs_case {
    FFT_VS_CPU_1D = 0,
    FFT_VS_GPU_1D = 1,
    FFT_VS_GPU_R2C = 2,
    FFT_VS_GPU_2D = 3,
    FFT_VS_HETERO = 4,
} fft_vs_case;

typedef enum fft_cand_kind {
    CAND_VDSP_ZOP = 0,
    CAND_VDSP_ZIP = 1,
    CAND_VDSP_FFTM = 2,
    CAND_VDSP_DFT = 3,
    CAND_VDSP_2D = 4,
    CAND_MPSG_L1 = 5,
    CAND_MPSG_L0 = 6,
    CAND_MPSG_EX_L1 = 7,
    CAND_MPSG_EX_L0 = 8,
} fft_cand_kind;

static id<MTLDevice> g_fft_dev;
static id<MTLCommandQueue> g_fft_queue;
static id<MTLSharedEvent> g_fft_ev;
static uint64_t g_fft_sig;

static bm_status open_metal(char *message, size_t message_size)
{
    if (g_fft_dev != nil) {
        return BM_OK;
    }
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
    g_fft_dev = dev;
    g_fft_queue = q;
    g_fft_ev = ev;
    return BM_OK;
}

static uint32_t xorshift32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static void fill_f32(float *p, size_t n, uint32_t seed)
{
    uint32_t s = seed | 1u;
    for (size_t i = 0; i < n; i++) {
        int v = (int)(xorshift32(&s) >> 21) - 1024;
        p[i] = (float)v * (1.0f / 1024.0f);
    }
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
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

static bm_status wait_cmd_buf(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_fft_sig;
        [cb encodeSignalEvent:g_fft_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_fft_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > FFT_VS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

typedef struct fft_vs_state {
    fft_vs_case which;
    bm_fft_desc desc;
    size_t in_bytes;
    size_t out_bytes;
    size_t out_cpx; // complex output elements (total across batch)
    int is_gpu_case;
    int corrupt;
    uint32_t calls;
    double tick_ns;

    // Candidate list
    int cand_count;
    fft_cand_kind cands[FFT_VS_MAX_CANDS];
    const char *cand_names[FFT_VS_MAX_CANDS];
    int base_idx;
    int base_use_event;
    int ours_use_event;

    // CPU buffers (for cpu.fft.1d.f32 and vDSP candidate in fft.hetero.f32)
    bm_cpu_fft *cpu_plan;
    float *cpu_in_ours;
    float *cpu_out_ours;
    float *vdsp_in_r;
    float *vdsp_in_i;
    float *vdsp_out_r;
    float *vdsp_out_i;
    FFTSetup vdsp_setup;
    vDSP_DFT_Setup vdsp_dft;

    // GPU buffers (VS_BASE = 0, VS_OURS = 1)
    bm_gpu_fft *gpu_plan;
    id<MTLBuffer> gpu_in[2];
    id<MTLBuffer> gpu_out[2];

    // Apple MPSGraph objects
    MPSGraph *graph;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensorData *> *ex_l1_inputs;
    NSArray<MPSGraphTensorData *> *ex_l1_results;
    NSArray<MPSGraphTensorData *> *ex_l0_inputs;
    NSArray<MPSGraphTensorData *> *ex_l0_results;
} fft_vs_state;

static int is_mpsg_cand(fft_cand_kind k)
{
    return k == CAND_MPSG_L1 || k == CAND_MPSG_L0 || k == CAND_MPSG_EX_L1 ||
           k == CAND_MPSG_EX_L0;
}

static void fft_vs_release(void *ptr)
{
    fft_vs_state *st = (fft_vs_state *)ptr;
    if (st == NULL) {
        return;
    }
    bm_cpu_fft_free(st->cpu_plan);
    bm_gpu_fft_free(st->gpu_plan);
    free(st->cpu_in_ours);
    free(st->cpu_out_ours);
    free(st->vdsp_in_r);
    free(st->vdsp_in_i);
    free(st->vdsp_out_r);
    free(st->vdsp_out_i);
    if (st->vdsp_setup != NULL) {
        vDSP_destroy_fftsetup(st->vdsp_setup);
    }
    if (st->vdsp_dft != NULL) {
        vDSP_DFT_DestroySetup(st->vdsp_dft);
    }
    st->gpu_in[0] = nil;
    st->gpu_in[1] = nil;
    st->gpu_out[0] = nil;
    st->gpu_out[1] = nil;
    st->graph = nil;
    st->feeds = nil;
    st->results = nil;
    st->ed_l1 = nil;
    st->ed_l0 = nil;
    st->ex_l1 = nil;
    st->ex_l0 = nil;
    st->ex_l1_inputs = nil;
    st->ex_l1_results = nil;
    st->ex_l0_inputs = nil;
    st->ex_l0_results = nil;
    free(st);
}

// Compute shared double-precision reference ONCE (out_cpx * 2 doubles)
static double *compute_double_ref(const bm_fft_desc *d, const float *in_raw)
{
    size_t out_cpx = 0;
    if (d->rank == 1u && d->kind == BM_FFT_C2C) {
        out_cpx = (size_t)d->batch * d->n0;
    } else if (d->rank == 1u && d->kind == BM_FFT_R2C) {
        out_cpx = (size_t)d->batch * (d->n0 / 2u + 1u);
    } else {
        out_cpx = (size_t)d->batch * d->n0 * d->n1;
    }
    double *ref = (double *)malloc(out_cpx * 2u * sizeof(double));
    if (ref == NULL) {
        return NULL;
    }

    if (d->rank == 1u) {
        uint32_t n = d->n0;
        uint32_t lg = (uint32_t)__builtin_ctz(n);
        FFTSetupD setup = vDSP_create_fftsetupD(lg, kFFTRadix2);
        double *ir = (double *)malloc(n * sizeof(double));
        double *ii = (double *)malloc(n * sizeof(double));
        double *or_ = (double *)malloc(n * sizeof(double));
        double *oi = (double *)malloc(n * sizeof(double));
        if (!setup || !ir || !ii || !or_ || !oi) {
            if (setup) vDSP_destroy_fftsetupD(setup);
            free(ir); free(ii); free(or_); free(oi); free(ref);
            return NULL;
        }
        if (d->kind == BM_FFT_C2C) {
            for (uint32_t b = 0; b < d->batch; b++) {
                const float *xi = in_raw + (size_t)b * n * 2u;
                double *xo = ref + (size_t)b * n * 2u;
                for (uint32_t i = 0; i < n; i++) {
                    ir[i] = xi[2u * i + 0u];
                    ii[i] = xi[2u * i + 1u];
                }
                DSPDoubleSplitComplex si = {ir, ii}, so = {or_, oi};
                vDSP_fft_zopD(setup, &si, 1, &so, 1, lg, kFFTDirection_Forward);
                for (uint32_t i = 0; i < n; i++) {
                    xo[2u * i + 0u] = or_[i];
                    xo[2u * i + 1u] = oi[i];
                }
            }
        } else {
            uint32_t m = n / 2u;
            memset(ii, 0, n * sizeof(double));
            for (uint32_t b = 0; b < d->batch; b++) {
                const float *xi = in_raw + (size_t)b * n;
                double *xo = ref + (size_t)b * (m + 1u) * 2u;
                for (uint32_t i = 0; i < n; i++) {
                    ir[i] = xi[i];
                }
                DSPDoubleSplitComplex si = {ir, ii}, so = {or_, oi};
                vDSP_fft_zopD(setup, &si, 1, &so, 1, lg, kFFTDirection_Forward);
                for (uint32_t k = 0; k <= m; k++) {
                    xo[2u * k + 0u] = or_[k];
                    xo[2u * k + 1u] = oi[k];
                }
            }
        }
        free(ir); free(ii); free(or_); free(oi);
        vDSP_destroy_fftsetupD(setup);
    } else {
        uint32_t h = d->n0, w = d->n1;
        uint32_t lgh = (uint32_t)__builtin_ctz(h);
        uint32_t lgw = (uint32_t)__builtin_ctz(w);
        uint32_t mx = lgh > lgw ? lgh : lgw;
        size_t hw = (size_t)h * w;
        FFTSetupD setup = vDSP_create_fftsetupD(mx, kFFTRadix2);
        double *ir = (double *)malloc(hw * sizeof(double));
        double *ii = (double *)malloc(hw * sizeof(double));
        double *or_ = (double *)malloc(hw * sizeof(double));
        double *oi = (double *)malloc(hw * sizeof(double));
        if (!setup || !ir || !ii || !or_ || !oi) {
            if (setup) vDSP_destroy_fftsetupD(setup);
            free(ir); free(ii); free(or_); free(oi); free(ref);
            return NULL;
        }
        for (uint32_t b = 0; b < d->batch; b++) {
            const float *xi = in_raw + b * hw * 2u;
            double *xo = ref + b * hw * 2u;
            for (size_t i = 0; i < hw; i++) {
                ir[i] = xi[2u * i + 0u];
                ii[i] = xi[2u * i + 1u];
            }
            DSPDoubleSplitComplex si = {ir, ii}, so = {or_, oi};
            vDSP_fft2d_zopD(setup, &si, 1, 0, &so, 1, 0, lgw, lgh,
                            kFFTDirection_Forward);
            for (size_t i = 0; i < hw; i++) {
                xo[2u * i + 0u] = or_[i];
                xo[2u * i + 1u] = oi[i];
            }
        }
        free(ir); free(ii); free(or_); free(oi);
        vDSP_destroy_fftsetupD(setup);
    }
    return ref;
}

// Verify 100% of output elements against double-precision reference!
static void check_interleaved_100pct(const float *got, const double *ref,
                                     size_t cpx_count, int *pass, char *text,
                                     size_t text_sz)
{
    size_t nf = 0;
    double max_abs = 0.0, err2 = 0.0, ref2 = 0.0;
    size_t floats = cpx_count * 2u;
    for (size_t i = 0; i < floats; i++) {
        float g = got[i];
        if (!isfinite(g)) {
            nf++;
            continue;
        }
        double d = fabs((double)g - ref[i]);
        if (d > max_abs) {
            max_abs = d;
        }
        err2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    double rel = sqrt(err2 / (ref2 > 1e-30 ? ref2 : 1.0));
    *pass = (nf == 0 && rel <= FFT_VS_REL_TOL) ? 1 : 0;
    snprintf(text, text_sz, "max=%.2e rel=%.2e nf=%zu (100%% of %zu)", max_abs,
             rel, nf, cpx_count);
}

static void check_split_100pct(const float *got_r, const float *got_i,
                               const double *ref, size_t cpx_count, int *pass,
                               char *text, size_t text_sz)
{
    size_t nf = 0;
    double max_abs = 0.0, err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < cpx_count; i++) {
        float gr = got_r[i], gi = got_i[i];
        if (!isfinite(gr) || !isfinite(gi)) {
            nf++;
            continue;
        }
        double rr = ref[2u * i + 0u], ri = ref[2u * i + 1u];
        double dr = fabs((double)gr - rr);
        double di = fabs((double)gi - ri);
        if (dr > max_abs) max_abs = dr;
        if (di > max_abs) max_abs = di;
        err2 += dr * dr + di * di;
        ref2 += rr * rr + ri * ri;
    }
    double rel = sqrt(err2 / (ref2 > 1e-30 ? ref2 : 1.0));
    *pass = (nf == 0 && rel <= FFT_VS_REL_TOL) ? 1 : 0;
    snprintf(text, text_sz, "max=%.2e rel=%.2e nf=%zu (100%% of %zu)", max_abs,
             rel, nf, cpx_count);
}

static bm_status run_vdsp_cand(const fft_vs_state *st, fft_cand_kind k)
{
    uint32_t b = st->desc.batch;
    if (k == CAND_VDSP_2D) {
        uint32_t h = st->desc.n0, w = st->desc.n1;
        uint32_t lgh = (uint32_t)__builtin_ctz(h);
        uint32_t lgw = (uint32_t)__builtin_ctz(w);
        size_t hw = (size_t)h * w;
        for (uint32_t i = 0; i < b; i++) {
            DSPSplitComplex si = {st->vdsp_in_r + i * hw,
                                  st->vdsp_in_i + i * hw};
            DSPSplitComplex so = {st->vdsp_out_r + i * hw,
                                  st->vdsp_out_i + i * hw};
            vDSP_fft2d_zop(st->vdsp_setup, &si, 1, 0, &so, 1, 0, lgw, lgh,
                           kFFTDirection_Forward);
        }
        return BM_OK;
    }
    uint32_t n = st->desc.n0;
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    if (k == CAND_VDSP_ZOP) {
        for (uint32_t i = 0; i < b; i++) {
            DSPSplitComplex si = {st->vdsp_in_r + (size_t)i * n,
                                  st->vdsp_in_i + (size_t)i * n};
            DSPSplitComplex so = {st->vdsp_out_r + (size_t)i * n,
                                  st->vdsp_out_i + (size_t)i * n};
            vDSP_fft_zop(st->vdsp_setup, &si, 1, &so, 1, lg,
                         kFFTDirection_Forward);
        }
        return BM_OK;
    }
    if (k == CAND_VDSP_ZIP) {
        size_t bytes = (size_t)b * n * sizeof(float);
        memcpy(st->vdsp_out_r, st->vdsp_in_r, bytes);
        memcpy(st->vdsp_out_i, st->vdsp_in_i, bytes);
        for (uint32_t i = 0; i < b; i++) {
            DSPSplitComplex sw = {st->vdsp_out_r + (size_t)i * n,
                                  st->vdsp_out_i + (size_t)i * n};
            vDSP_fft_zip(st->vdsp_setup, &sw, 1, lg, kFFTDirection_Forward);
        }
        return BM_OK;
    }
    if (k == CAND_VDSP_FFTM) {
        DSPSplitComplex si = {st->vdsp_in_r, st->vdsp_in_i};
        DSPSplitComplex so = {st->vdsp_out_r, st->vdsp_out_i};
        vDSP_fftm_zop(st->vdsp_setup, &si, 1, (vDSP_Stride)n, &so, 1,
                      (vDSP_Stride)n, lg, (vDSP_Length)b,
                      kFFTDirection_Forward);
        return BM_OK;
    }
    if (k == CAND_VDSP_DFT && st->vdsp_dft != NULL) {
        for (uint32_t i = 0; i < b; i++) {
            vDSP_DFT_Execute(st->vdsp_dft, st->vdsp_in_r + (size_t)i * n,
                             st->vdsp_in_i + (size_t)i * n,
                             st->vdsp_out_r + (size_t)i * n,
                             st->vdsp_out_i + (size_t)i * n);
        }
        return BM_OK;
    }
    return BM_ERR_UNSUPPORTED;
}

static bm_status run_mpsg_cand(const fft_vs_state *st, fft_cand_kind k,
                               int use_event)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [g_fft_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        if (k == CAND_MPSG_L1) {
            [st->graph encodeToCommandBuffer:mcb
                                       feeds:st->feeds
                            targetOperations:nil
                           resultsDictionary:st->results
                         executionDescriptor:st->ed_l1];
        } else if (k == CAND_MPSG_L0) {
            [st->graph encodeToCommandBuffer:mcb
                                       feeds:st->feeds
                            targetOperations:nil
                           resultsDictionary:st->results
                         executionDescriptor:st->ed_l0];
        } else if (k == CAND_MPSG_EX_L1) {
            if (st->ex_l1 == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->ex_l1 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_l1_inputs
                                resultsArray:st->ex_l1_results
                         executionDescriptor:nil];
        } else {
            if (st->ex_l0 == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->ex_l0 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_l0_inputs
                                resultsArray:st->ex_l0_results
                         executionDescriptor:nil];
        }
        return wait_cmd_buf(mcb, use_event);
    }
}

static bm_status run_ours_once(const fft_vs_state *st, int use_event)
{
    if (st->which == FFT_VS_CPU_1D) {
        return bm_cpu_fft_run(st->cpu_plan, st->cpu_in_ours, st->cpu_out_ours);
    }
    if (st->which == FFT_VS_HETERO) {
        return bm_gpu_fft_run(st->gpu_plan,
                              (__bridge void *)st->gpu_in[VS_OURS],
                              (__bridge void *)st->gpu_out[VS_OURS],
                              BM_FFT_HETERO, NULL);
    }
    if (use_event) {
        return bm_gpu_fft_run(st->gpu_plan,
                              (__bridge void *)st->gpu_in[VS_OURS],
                              (__bridge void *)st->gpu_out[VS_OURS],
                              BM_FFT_GPU, NULL);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb =
            [g_fft_queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status s = bm_gpu_fft_encode(st->gpu_plan, (__bridge void *)cb,
                                        (__bridge void *)st->gpu_in[VS_OURS], 0,
                                        (__bridge void *)st->gpu_out[VS_OURS], 0);
        if (s != BM_OK) {
            return s;
        }
        return wait_cmd_buf(cb, 0);
    }
}

static bm_status run_base_once(const fft_vs_state *st, int ci, int use_event)
{
    fft_cand_kind k = st->cands[ci];
    if (is_mpsg_cand(k)) {
        return run_mpsg_cand(st, k, use_event);
    }
    return run_vdsp_cand(st, k);
}

static bm_status trial_base_cand(const fft_vs_state *st, int ci, int use_event,
                                 double *ns_out)
{
    int is_gpu = is_mpsg_cand(st->cands[ci]);
    uint64_t warm_lim = is_gpu ? FFT_VS_GPU_TRIAL_WARM_NS : FFT_VS_CPU_TRIAL_WARM_NS;
    int reps = is_gpu ? FFT_VS_GPU_TRIAL_SAMPLES : FFT_VS_CPU_TRIAL_SAMPLES;
    uint32_t calls = is_gpu ? 1u : st->calls;

    uint64_t wt0 = bm_cpu_now_ns();
    for (int w = 0; w < 64; w++) {
        for (uint32_t c = 0; c < calls; c++) {
            bm_status s = run_base_once(st, ci, use_event);
            if (s != BM_OK) {
                return s;
            }
        }
        if (w >= 1 && bm_cpu_now_ns() - wt0 >= warm_lim) {
            break;
        }
    }

    double samples[FFT_VS_CPU_TRIAL_SAMPLES];
    for (int r = 0; r < reps; r++) {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0; c < calls; c++) {
            bm_status s = run_base_once(st, ci, use_event);
            if (s != BM_OK) {
                return s;
            }
        }
        samples[r] = (double)(bm_cpu_now_ns() - t0) / (double)calls;
    }
    *ns_out = median_double(samples, reps);
    return BM_OK;
}

static bm_status trial_ours_gpu(const fft_vs_state *st, int use_event,
                                double *ns_out)
{
    uint64_t wt0 = bm_cpu_now_ns();
    for (int w = 0; w < 64; w++) {
        bm_status s = run_ours_once(st, use_event);
        if (s != BM_OK) {
            return s;
        }
        if (w >= 1 && bm_cpu_now_ns() - wt0 >= FFT_VS_GPU_TRIAL_WARM_NS) {
            break;
        }
    }
    double samples[FFT_VS_GPU_TRIAL_SAMPLES];
    for (int r = 0; r < FFT_VS_GPU_TRIAL_SAMPLES; r++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_ours_once(st, use_event);
        if (s != BM_OK) {
            return s;
        }
        samples[r] = (double)(bm_cpu_now_ns() - t0);
    }
    *ns_out = median_double(samples, FFT_VS_GPU_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status fft_vs_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    const fft_vs_state *st = (const fft_vs_state *)ptr;
    if (!st->is_gpu_case) {
        uint64_t t0 = bm_cpu_ticks();
        for (uint32_t c = 0; c < calls; c++) {
            bm_status s = (side == VS_OURS)
                              ? run_ours_once(st, 0)
                              : run_base_once(st, st->base_idx, 0);
            if (s != BM_OK) {
                return s;
            }
        }
        uint64_t dt = bm_cpu_ticks() - t0;
        *ns = (uint64_t)((double)dt * st->tick_ns + 0.5);
        return BM_OK;
    }

    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0; c < calls; c++) {
        bm_status s = (side == VS_OURS)
                          ? run_ours_once(st, st->ours_use_event)
                          : run_base_once(st, st->base_idx, st->base_use_event);
        if (s != BM_OK) {
            return s;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// Build MPSGraph + explicit feedTensors/targetTensors executables for GPU/Hetero
static bm_status build_mpsgraph(fft_vs_state *st, char *message,
                                size_t message_size)
{
    @autoreleasepool {
        const bm_fft_desc *d = &st->desc;
        NSArray<NSNumber *> *in_shape = nil;
        NSArray<NSNumber *> *out_shape = nil;
        NSArray<NSNumber *> *axes = nil;
        MPSDataType in_dt = MPSDataTypeComplexFloat32;
        MPSDataType out_dt = MPSDataTypeComplexFloat32;

        if (d->rank == 1u && d->kind == BM_FFT_C2C) {
            in_shape = (d->batch > 1u) ? @[@(d->batch), @(d->n0)] : @[@(d->n0)];
            out_shape = in_shape;
            axes = (d->batch > 1u) ? @[@1] : @[@0];
        } else if (d->rank == 1u && d->kind == BM_FFT_R2C) {
            in_shape = (d->batch > 1u) ? @[@(d->batch), @(d->n0)] : @[@(d->n0)];
            out_shape = (d->batch > 1u) ? @[@(d->batch), @(d->n0 / 2u + 1u)]
                                        : @[@(d->n0 / 2u + 1u)];
            axes = (d->batch > 1u) ? @[@1] : @[@0];
            in_dt = MPSDataTypeFloat32;
        } else {
            in_shape = (d->batch > 1u) ? @[@(d->batch), @(d->n0), @(d->n1)]
                                       : @[@(d->n0), @(d->n1)];
            out_shape = in_shape;
            axes = (d->batch > 1u) ? @[@1, @2] : @[@0, @1];
        }

        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *x = [g placeholderWithShape:in_shape
                                           dataType:in_dt
                                               name:@"x"];
        MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
        fd.inverse = NO;
        fd.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphTensor *y =
            (d->kind == BM_FFT_R2C)
                ? [g realToHermiteanFFTWithTensor:x
                                             axes:axes
                                       descriptor:fd
                                             name:@"fft"]
                : [g fastFourierTransformWithTensor:x
                                               axes:axes
                                         descriptor:fd
                                               name:@"fft"];

        MPSGraphTensorData *td_in =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->gpu_in[VS_BASE]
                                                    shape:in_shape
                                                 dataType:in_dt];
        MPSGraphTensorData *td_out =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->gpu_out[VS_BASE]
                                                    shape:out_shape
                                                 dataType:out_dt];
        st->graph = g;
        st->feeds = @{x : td_in};
        st->results = @{y : td_out};

        MPSGraphCompilationDescriptor *cd1 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd1.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphCompilationDescriptor *cd0 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd0.optimizationLevel = MPSGraphOptimizationLevel0;
        st->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
        st->ed_l1.compilationDescriptor = cd1;
        st->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
        st->ed_l0.compilationDescriptor = cd0;

        MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_fft_dev];
        MPSGraphShapedType *st_in =
            [[MPSGraphShapedType alloc] initWithShape:in_shape dataType:in_dt];
        st->ex_l1 = [g compileWithDevice:mdev
                                   feeds:@{x : st_in}
                           targetTensors:@[y]
                        targetOperations:nil
                   compilationDescriptor:cd1];
        st->ex_l0 = [g compileWithDevice:mdev
                                   feeds:@{x : st_in}
                           targetTensors:@[y]
                        targetOperations:nil
                   compilationDescriptor:cd0];

        // Explicit feedTensors / targetTensors mapping for compiled executables
        MPSGraphExecutable *exs[2] = {st->ex_l1, st->ex_l0};
        for (int e = 0; e < 2; e++) {
            MPSGraphExecutable *ex = exs[e];
            if (ex == nil) {
                continue;
            }
            NSMutableArray<MPSGraphTensorData *> *ins =
                [NSMutableArray arrayWithCapacity:ex.feedTensors.count];
            NSMutableArray<MPSGraphTensorData *> *outs =
                [NSMutableArray arrayWithCapacity:ex.targetTensors.count];
            int ok = (ex.feedTensors.count == 1 && ex.targetTensors.count == 1);
            for (MPSGraphTensor *ft in ex.feedTensors) {
                if (ft == x) {
                    [ins addObject:td_in];
                } else {
                    ok = 0;
                }
            }
            for (MPSGraphTensor *tt in ex.targetTensors) {
                if (tt == y) {
                    [outs addObject:td_out];
                } else {
                    ok = 0;
                }
            }
            if (!ok) {
                if (e == 0) st->ex_l1 = nil;
                else st->ex_l0 = nil;
            } else {
                if (e == 0) {
                    st->ex_l1_inputs = ins;
                    st->ex_l1_results = outs;
                } else {
                    st->ex_l0_inputs = ins;
                    st->ex_l0_results = outs;
                }
            }
        }
        (void)message;
        (void)message_size;
        return BM_OK;
    }
}

static bm_status parse_fft_request(const vs_request *req, fft_vs_case *which,
                                   bm_fft_desc *desc, char *msg, size_t msg_sz)
{
    memset(desc, 0, sizeof(*desc));
    desc->dir = BM_FFT_FORWARD;
    desc->scale = BM_FFT_SCALE_NONE;

    if (strcmp(req->name, "cpu.fft.1d.f32") == 0) {
        *which = FFT_VS_CPU_1D;
        desc->rank = 1u;
        desc->kind = BM_FFT_C2C;
        if (req->dim_count == 1) {
            desc->batch = 1u;
            desc->n0 = (uint32_t)req->dims[0];
        } else if (req->dim_count == 2) {
            desc->batch = (uint32_t)req->dims[0];
            desc->n0 = (uint32_t)req->dims[1];
        } else {
            snprintf(msg, msg_sz, "%s expects N or BxN", req->name);
            return BM_ERR_ARG;
        }
        desc->n1 = 1u;
    } else if (strcmp(req->name, "gpu.fft.1d.f32") == 0) {
        *which = FFT_VS_GPU_1D;
        desc->rank = 1u;
        desc->kind = BM_FFT_C2C;
        if (req->dim_count == 1) {
            desc->batch = 1u;
            desc->n0 = (uint32_t)req->dims[0];
        } else if (req->dim_count == 2) {
            desc->batch = (uint32_t)req->dims[0];
            desc->n0 = (uint32_t)req->dims[1];
        } else {
            snprintf(msg, msg_sz, "%s expects N or BxN", req->name);
            return BM_ERR_ARG;
        }
        desc->n1 = 1u;
    } else if (strcmp(req->name, "gpu.fft.r2c.f32") == 0) {
        *which = FFT_VS_GPU_R2C;
        desc->rank = 1u;
        desc->kind = BM_FFT_R2C;
        if (req->dim_count == 1) {
            desc->batch = 1u;
            desc->n0 = (uint32_t)req->dims[0];
        } else if (req->dim_count == 2) {
            desc->batch = (uint32_t)req->dims[0];
            desc->n0 = (uint32_t)req->dims[1];
        } else {
            snprintf(msg, msg_sz, "%s expects N or BxN", req->name);
            return BM_ERR_ARG;
        }
        desc->n1 = 1u;
    } else if (strcmp(req->name, "gpu.fft.2d.f32") == 0) {
        *which = FFT_VS_GPU_2D;
        desc->rank = 2u;
        desc->kind = BM_FFT_C2C;
        if (req->dim_count == 2) {
            desc->batch = 1u;
            desc->n0 = (uint32_t)req->dims[0];
            desc->n1 = (uint32_t)req->dims[1];
        } else if (req->dim_count == 3) {
            desc->batch = (uint32_t)req->dims[0];
            desc->n0 = (uint32_t)req->dims[1];
            desc->n1 = (uint32_t)req->dims[2];
        } else {
            snprintf(msg, msg_sz, "%s expects HxW or BxHxW", req->name);
            return BM_ERR_ARG;
        }
    } else if (strcmp(req->name, "fft.hetero.f32") == 0) {
        *which = FFT_VS_HETERO;
        desc->kind = BM_FFT_C2C;
        if (req->dim_count == 2) {
            desc->rank = 1u;
            desc->batch = (uint32_t)req->dims[0];
            desc->n0 = (uint32_t)req->dims[1];
            desc->n1 = 1u;
        } else if (req->dim_count == 3) {
            desc->rank = 2u;
            desc->batch = (uint32_t)req->dims[0];
            desc->n0 = (uint32_t)req->dims[1];
            desc->n1 = (uint32_t)req->dims[2];
        } else {
            snprintf(msg, msg_sz, "%s expects BxN or BxHxW", req->name);
            return BM_ERR_ARG;
        }
    } else {
        snprintf(msg, msg_sz, "unknown FFT case %s", req->name);
        return BM_ERR_ARG;
    }

    if (bm_fft_desc_check(desc) != BM_OK) {
        snprintf(msg, msg_sz, "%s: invalid FFT dimensions", req->name);
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static bm_status setup_vdsp_split(fft_vs_state *st, const float *interleaved_in)
{
    size_t cpx = st->out_cpx;
    st->vdsp_in_r = (float *)malloc(cpx * sizeof(float));
    st->vdsp_in_i = (float *)malloc(cpx * sizeof(float));
    st->vdsp_out_r = (float *)malloc(cpx * sizeof(float));
    st->vdsp_out_i = (float *)malloc(cpx * sizeof(float));
    if (!st->vdsp_in_r || !st->vdsp_in_i || !st->vdsp_out_r || !st->vdsp_out_i) {
        return BM_ERR_MEMORY;
    }
    // Pre-convert once before timing so Apple's vDSP pays ZERO conversion cost!
    for (size_t i = 0; i < cpx; i++) {
        st->vdsp_in_r[i] = interleaved_in[2u * i + 0u];
        st->vdsp_in_i[i] = interleaved_in[2u * i + 1u];
    }
    uint32_t lg = (uint32_t)__builtin_ctz(st->desc.n0);
    if (st->desc.rank == 2u) {
        uint32_t lg1 = (uint32_t)__builtin_ctz(st->desc.n1);
        if (lg1 > lg) lg = lg1;
    }
    st->vdsp_setup = vDSP_create_fftsetup(lg, kFFTRadix2);
    if (st->vdsp_setup == NULL) {
        return BM_ERR_MEMORY;
    }
    if (st->desc.rank == 1u) {
        st->vdsp_dft = vDSP_DFT_zop_CreateSetup(NULL, st->desc.n0,
                                                vDSP_DFT_FORWARD);
    }
    return BM_OK;
}

bm_status vs_fft_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    memset(pair, 0, sizeof(*pair));
    fft_vs_case which;
    bm_fft_desc desc;
    bm_status status = parse_fft_request(request, &which, &desc, message,
                                         message_size);
    if (status != BM_OK) {
        return status;
    }

    fft_vs_state *st = (fft_vs_state *)calloc(1, sizeof(*st));
    if (st == NULL) {
        snprintf(message, message_size, "host allocation failed");
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->desc = desc;
    st->in_bytes = bm_fft_input_bytes(&desc);
    st->out_bytes = bm_fft_output_bytes(&desc);
    st->out_cpx = st->out_bytes / sizeof(bm_cfloat);
    st->is_gpu_case = (which != FFT_VS_CPU_1D);
    st->corrupt = request->corrupt;
    st->tick_ns = bm_clock_tick_ns(BM_CLOCK_COUNTER);
    if (st->tick_ns <= 0.0) {
        st->tick_ns = 1.0;
    }

    uint32_t seed = 0x51A7u ^ desc.n0 ^ (desc.n1 << 5) ^ (desc.batch << 11) ^
                    ((uint32_t)which << 19);
    const float *in_for_ref = NULL;

    @autoreleasepool {
        if (!st->is_gpu_case) {
            st->cpu_in_ours = (float *)malloc(st->in_bytes);
            st->cpu_out_ours = (float *)malloc(st->out_bytes);
            if (!st->cpu_in_ours || !st->cpu_out_ours) {
                fft_vs_release(st);
                snprintf(message, message_size, "CPU buffer allocation failed");
                return BM_ERR_MEMORY;
            }
            fill_f32(st->cpu_in_ours, st->in_bytes / sizeof(float), seed);
            in_for_ref = st->cpu_in_ours;

            status = setup_vdsp_split(st, st->cpu_in_ours);
            if (status != BM_OK) {
                fft_vs_release(st);
                snprintf(message, message_size, "vDSP setup failed");
                return status;
            }
            status = bm_cpu_fft_create(&desc, 0u, &st->cpu_plan);
            if (status != BM_OK) {
                fft_vs_release(st);
                snprintf(message, message_size, "bm_cpu_fft_create failed");
                return status;
            }

            double per_sample = 65536.0 / (double)st->out_cpx;
            st->calls = per_sample > 1.0 ? (uint32_t)per_sample : 1u;
            pair->calls = st->calls;

            st->cand_count = 0;
            st->cands[st->cand_count] = CAND_VDSP_ZOP;
            st->cand_names[st->cand_count++] = "vDSP_zop";
            st->cands[st->cand_count] = CAND_VDSP_ZIP;
            st->cand_names[st->cand_count++] = "vDSP_zip";
            if (desc.batch > 1u) {
                st->cands[st->cand_count] = CAND_VDSP_FFTM;
                st->cand_names[st->cand_count++] = "vDSP_fftm";
            }
            if (st->vdsp_dft != NULL) {
                st->cands[st->cand_count] = CAND_VDSP_DFT;
                st->cand_names[st->cand_count++] = "vDSP_DFT";
            }
        } else {
            status = open_metal(message, message_size);
            if (status != BM_OK) {
                fft_vs_release(st);
                return status;
            }
            for (int side = 0; side < 2; side++) {
                st->gpu_in[side] = [g_fft_dev newBufferWithLength:st->in_bytes
                                                          options:MTLResourceStorageModeShared];
                st->gpu_out[side] = [g_fft_dev newBufferWithLength:st->out_bytes
                                                           options:MTLResourceStorageModeShared];
                if (st->gpu_in[side] == nil || st->gpu_out[side] == nil) {
                    fft_vs_release(st);
                    snprintf(message, message_size, "Metal buffer allocation failed");
                    return BM_ERR_MEMORY;
                }
            }
            fill_f32((float *)st->gpu_in[VS_OURS].contents,
                     st->in_bytes / sizeof(float), seed);
            memcpy(st->gpu_in[VS_BASE].contents, st->gpu_in[VS_OURS].contents,
                   st->in_bytes);
            in_for_ref = (const float *)st->gpu_in[VS_OURS].contents;

            status = bm_gpu_fft_create((__bridge void *)g_fft_dev,
                                       (__bridge void *)g_fft_queue, &desc,
                                       &st->gpu_plan, message, message_size);
            if (status == BM_OK) {
                bm_fft_mode prep_mode =
                    (which == FFT_VS_HETERO) ? BM_FFT_HETERO : BM_FFT_GPU;
                status = bm_gpu_fft_prepare(st->gpu_plan, prep_mode, message,
                                            message_size);
            }
            if (status != BM_OK) {
                fft_vs_release(st);
                return status;
            }
            status = build_mpsgraph(st, message, message_size);
            if (status != BM_OK) {
                fft_vs_release(st);
                return status;
            }

            st->calls = 1u;
            pair->calls = 1u;
            st->cand_count = 0;
            st->cands[st->cand_count] = CAND_MPSG_L1;
            st->cand_names[st->cand_count++] = "mpsg.L1";
            st->cands[st->cand_count] = CAND_MPSG_L0;
            st->cand_names[st->cand_count++] = "mpsg.L0";
            if (st->ex_l1 != nil) {
                st->cands[st->cand_count] = CAND_MPSG_EX_L1;
                st->cand_names[st->cand_count++] = "mpsg.exL1";
            }
            if (st->ex_l0 != nil) {
                st->cands[st->cand_count] = CAND_MPSG_EX_L0;
                st->cand_names[st->cand_count++] = "mpsg.exL0";
            }
            if (which == FFT_VS_HETERO) {
                status = setup_vdsp_split(st, in_for_ref);
                if (status != BM_OK) {
                    fft_vs_release(st);
                    snprintf(message, message_size, "vDSP setup failed");
                    return status;
                }
                st->cands[st->cand_count] =
                    (desc.rank == 2u) ? CAND_VDSP_2D : CAND_VDSP_ZOP;
                st->cand_names[st->cand_count++] = "vDSP";
            }
        }

        // Compute shared double-precision reference ONCE before any timing!
        double *ref = compute_double_ref(&desc, in_for_ref);
        if (ref == NULL) {
            fft_vs_release(st);
            snprintf(message, message_size, "double reference allocation failed");
            return BM_ERR_MEMORY;
        }

        // Verify & trial ALL Apple base candidates (output verified BEFORE trial!)
        int best_ci = 0;
        int best_gpu_ci = -1;
        double best_shown = INFINITY;
        double best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < st->cand_count; ci++) {
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            if (is_mpsg_cand(st->cands[ci])) {
                memset(st->gpu_out[VS_BASE].contents, 0, st->out_bytes);
                status = run_base_once(st, ci, 0);
                if (status == BM_OK) {
                    check_interleaved_100pct(
                        (const float *)st->gpu_out[VS_BASE].contents, ref,
                        st->out_cpx, &cpass, ctxt, sizeof ctxt);
                }
            } else {
                memset(st->vdsp_out_r, 0, st->out_cpx * sizeof(float));
                memset(st->vdsp_out_i, 0, st->out_cpx * sizeof(float));
                status = run_base_once(st, ci, 0);
                if (status == BM_OK) {
                    check_split_100pct(st->vdsp_out_r, st->vdsp_out_i, ref,
                                       st->out_cpx, &cpass, ctxt, sizeof ctxt);
                }
            }
            double ns = INFINITY;
            if (status == BM_OK && cpass) {
                status = trial_base_cand(st, ci, 0, &ns);
                if (status != BM_OK) {
                    free(ref);
                    fft_vs_release(st);
                    snprintf(message, message_size, "%s: %s trial failed",
                             request->name, st->cand_names[ci]);
                    return status;
                }
            }
            double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         "%s%s=%.4g", ci == 0 ? "" : " ",
                                         st->cand_names[ci], ns);
            }
            if (sh < best_shown) {
                best_shown = sh;
                best_ci = ci;
            }
            if (is_mpsg_cand(st->cands[ci]) && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = ci;
            }
        }

        // Symmetric MTLSharedEvent .ev trial on the winning Apple GPU candidate
        st->base_idx = best_ci;
        st->base_use_event = 0;
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            double ev_ns = INFINITY;
            status = trial_base_cand(st, best_gpu_ci, 1, &ev_ns);
            if (status != BM_OK) {
                free(ref);
                fft_vs_release(st);
                snprintf(message, message_size, "%s: %s.ev trial failed",
                         request->name, st->cand_names[best_gpu_ci]);
                return status;
            }
            if (used < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         " %s.ev=%.4g",
                                         st->cand_names[best_gpu_ci], ev_ns);
            }
            double ev_sh = shown_4g(ev_ns);
            if (ev_sh < best_shown) {
                best_shown = ev_sh;
                st->base_idx = best_gpu_ci;
                st->base_use_event = 1;
            }
        }

        // Final verified run of winning base candidate (100% of elements)
        if (is_mpsg_cand(st->cands[st->base_idx])) {
            memset(st->gpu_out[VS_BASE].contents, 0, st->out_bytes);
            status = run_base_once(st, st->base_idx, st->base_use_event);
            if (status != BM_OK) {
                free(ref);
                fft_vs_release(st);
                return status;
            }
            check_interleaved_100pct(
                (const float *)st->gpu_out[VS_BASE].contents, ref, st->out_cpx,
                &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                sizeof pair->check[VS_BASE]);
        } else {
            memset(st->vdsp_out_r, 0, st->out_cpx * sizeof(float));
            memset(st->vdsp_out_i, 0, st->out_cpx * sizeof(float));
            status = run_base_once(st, st->base_idx, 0);
            if (status != BM_OK) {
                free(ref);
                fft_vs_release(st);
                return status;
            }
            check_split_100pct(st->vdsp_out_r, st->vdsp_out_i, ref, st->out_cpx,
                               &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                               sizeof pair->check[VS_BASE]);
        }

        // Trial ours wait mode (GPU) or calibrate Hetero, then verify 100% of elements!
        if (!st->is_gpu_case) {
            memset(st->cpu_out_ours, 0, st->out_bytes);
            status = run_ours_once(st, 0);
            if (status != BM_OK) {
                free(ref);
                fft_vs_release(st);
                return status;
            }
            check_interleaved_100pct(st->cpu_out_ours, ref, st->out_cpx,
                                     &pair->check_pass[VS_OURS],
                                     pair->check[VS_OURS],
                                     sizeof pair->check[VS_OURS]);
        } else {
            if (which == FFT_VS_HETERO) {
                st->ours_use_event = 1;
                // Run 4 calibration calls so adaptive split locks onto optimal gpu_frac
                for (int w = 0; w < 4; w++) {
                    status = run_ours_once(st, 1);
                    if (status != BM_OK) {
                        free(ref);
                        fft_vs_release(st);
                        return status;
                    }
                }
            } else {
                double w_wait = INFINITY, w_ev = INFINITY;
                status = trial_ours_gpu(st, 0, &w_wait);
                if (status == BM_OK) {
                    status = trial_ours_gpu(st, 1, &w_ev);
                }
                if (status != BM_OK) {
                    free(ref);
                    fft_vs_release(st);
                    return status;
                }
                st->ours_use_event = (w_ev <= w_wait) ? 1 : 0;
            }
            memset(st->gpu_out[VS_OURS].contents, 0, st->out_bytes);
            status = run_ours_once(st, st->ours_use_event);
            if (status != BM_OK) {
                free(ref);
                fft_vs_release(st);
                return status;
            }
            check_interleaved_100pct(
                (const float *)st->gpu_out[VS_OURS].contents, ref, st->out_cpx,
                &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                sizeof pair->check[VS_OURS]);
        }

        // --corrupt ours / --corrupt base fault-injection gate
        if (st->corrupt == VS_OURS) {
            if (!st->is_gpu_case) {
                st->cpu_out_ours[0] = NAN;
                check_interleaved_100pct(st->cpu_out_ours, ref, st->out_cpx,
                                         &pair->check_pass[VS_OURS],
                                         pair->check[VS_OURS],
                                         sizeof pair->check[VS_OURS]);
            } else {
                ((float *)st->gpu_out[VS_OURS].contents)[0] = NAN;
                check_interleaved_100pct(
                    (const float *)st->gpu_out[VS_OURS].contents, ref,
                    st->out_cpx, &pair->check_pass[VS_OURS],
                    pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
            }
        } else if (st->corrupt == VS_BASE) {
            if (is_mpsg_cand(st->cands[st->base_idx])) {
                ((float *)st->gpu_out[VS_BASE].contents)[0] = NAN;
                check_interleaved_100pct(
                    (const float *)st->gpu_out[VS_BASE].contents, ref,
                    st->out_cpx, &pair->check_pass[VS_BASE],
                    pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
            } else {
                st->vdsp_out_r[0] = NAN;
                check_split_100pct(st->vdsp_out_r, st->vdsp_out_i, ref,
                                   st->out_cpx, &pair->check_pass[VS_BASE],
                                   pair->check[VS_BASE],
                                   sizeof pair->check[VS_BASE]);
            }
        }

        free(ref);
    }

    // Ideal bytes and FFT flops (5 N log2 N for C2C, 2.5 N log2 N for R2C)
    pair->bytes = (double)(st->in_bytes + st->out_bytes);
    if (desc.rank == 1u) {
        double n = (double)desc.n0;
        double mult = (desc.kind == BM_FFT_R2C) ? 2.5 : 5.0;
        pair->flops = mult * (double)desc.batch * n * log2(n);
    } else {
        double hw = (double)desc.n0 * (double)desc.n1;
        pair->flops = 5.0 * (double)desc.batch * hw * log2(hw);
    }

    pair->state = st;
    pair->sample = fft_vs_sample;
    pair->release = fft_vs_release;
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             st->cand_names[st->base_idx], st->base_use_event ? ".ev" : "");
    return BM_OK;
}
