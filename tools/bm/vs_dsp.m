// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <dispatch/dispatch.h>

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/dsp.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define DSP_VS_PI 3.14159265358979323846264338327950288
#define DSP_VS_GPU_TRIAL_SAMPLES 5
#define DSP_VS_GPU_TRIAL_WARM_NS 8000000ull
#define DSP_VS_CPU_TRIAL_SAMPLES 7
#define DSP_VS_CPU_TRIAL_WARM_NS 4000000ull
#define DSP_VS_SPIN_TIMEOUT_NS 15000000000ull
#define DSP_VS_MAX_CANDS 8

typedef enum dsp_vs_case {
    DSP_VS_CPU_BIQUAD = 0,
    DSP_VS_GPU_BIQUAD = 1,
    DSP_VS_GPU_FIR = 2,
    DSP_VS_GPU_STFT = 3,
    DSP_VS_GPU_LOGMEL = 4,
    DSP_VS_HETERO_LOGMEL = 5,
} dsp_vs_case;

typedef enum dsp_cand_kind {
    CAND_VDSP_BIQUAD = 0,
    CAND_VDSP_BIQUADM = 1,
    CAND_VDSP_BIQUAD_GCD = 2,
    CAND_VDSP_CONV = 3,
    CAND_VDSP_CONV_GCD = 4,
    CAND_VDSP_OLS_GCD = 5,
    CAND_VDSP_STFT_GCD = 6,
    CAND_VDSP_LOGMEL_GCD = 7,
    CAND_MPSG_L1 = 8,
    CAND_MPSG_L0 = 9,
    CAND_MPSG_EX_L1 = 10,
    CAND_MPSG_EX_L0 = 11,
} dsp_cand_kind;

static id<MTLDevice> g_dsp_dev;
static id<MTLCommandQueue> g_dsp_queue;
static id<MTLSharedEvent> g_dsp_ev;
static uint64_t g_dsp_sig;

static bm_status open_dsp_metal(char *message, size_t message_size)
{
    if (g_dsp_dev != nil) {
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
    g_dsp_dev = dev;
    g_dsp_queue = q;
    g_dsp_ev = ev;
    return BM_OK;
}

static uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static void fill_signal(float *p, size_t n, uint64_t seed, float scale)
{
    uint64_t s = seed | 1ull;
    for (size_t i = 0u; i < n; i++) {
        int v = (int)(sm64(&s) >> 54) - 512;
        p[i] = ((float)v / 512.0f) * scale;
    }
}

static void fill_pos(float *p, size_t n, uint64_t seed, float scale)
{
    uint64_t s = seed | 1ull;
    for (size_t i = 0u; i < n; i++) {
        double u = (double)(sm64(&s) >> 11) * (1.0 / 9007199254740992.0);
        p[i] = (float)(u * scale);
    }
}

static void fill_biquads(float *coeffs, double *coeffs_d, uint32_t S)
{
    for (uint32_t s = 0u; s < S; s++) {
        const double r = 0.995;
        const double theta = 0.16 + 0.19 * (double)(s % 8u);
        const double a1 = -2.0 * r * cos(theta);
        const double a2 = r * r;
        const double gain = (1.0 + a1 + a2) / 4.0;
        const double c5[5] = {gain, 2.0 * gain, gain, a1, a2};
        for (uint32_t k = 0u; k < 5u; k++) {
            coeffs[s * 5u + k] = (float)c5[k];
            coeffs_d[s * 5u + k] = (double)coeffs[s * 5u + k];
        }
    }
}

static uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) {
        return 1u;
    }
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static int64_t reflect_idx(int64_t idx, int64_t L)
{
    if (L <= 1) {
        return 0;
    }
    while (idx < 0 || idx >= L) {
        if (idx < 0) {
            idx = -idx;
        }
        if (idx >= L) {
            idx = 2 * (L - 1) - idx;
        }
    }
    return idx;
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

static int is_mpsg_cand(dsp_cand_kind k)
{
    return k == CAND_MPSG_L1 || k == CAND_MPSG_L0 || k == CAND_MPSG_EX_L1 ||
           k == CAND_MPSG_EX_L0;
}

static bm_status wait_cmd_buf(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_dsp_sig;
        [cb encodeSignalEvent:g_dsp_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_dsp_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > DSP_VS_SPIN_TIMEOUT_NS) {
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

typedef struct dsp_vs_state {
    dsp_vs_case which;
    int is_gpu_case;
    int corrupt;
    uint32_t calls;
    double tick_ns;

    // Descriptors
    bm_dsp_biquad_desc bq_desc;
    bm_dsp_fir_desc fir_desc;
    bm_dsp_stft_desc stft_desc;
    bm_dsp_logmel_desc mel_desc;
    uint32_t n_frames;
    uint32_t k_bins;
    size_t out_floats; // scalar float count for real outputs, or 2*cpx for STFT

    // Candidates
    int cand_count;
    dsp_cand_kind cands[DSP_VS_MAX_CANDS];
    const char *cand_names[DSP_VS_MAX_CANDS];
    int base_idx;
    int base_use_event;
    int ours_use_event;

    // Our engine & buffers
    bm_gpu_dsp *gpu_eng;
    float *cpu_x_ours;
    float *cpu_c_ours;
    float *cpu_y_ours;
    id<MTLBuffer> gpu_x[2];
    id<MTLBuffer> gpu_param[2]; // coeffs, h, or mel
    id<MTLBuffer> gpu_out[2];

    // Apple vDSP setups & pre-formatted buffers (zero layout tax!)
    float *vdsp_x;     // [B, L] or pre-padded [B, L + pad]
    float *vdsp_h_rev; // reversed filter for vDSP_conv
    float *vdsp_y;     // output for biquad / fir / logmel
    float *vdsp_re;    // split-complex STFT output real [B*F, K]
    float *vdsp_im;    // split-complex STFT output imag [B*F, K]
    float *vdsp_pwr;   // power spectrum [B*F, K] for vDSP+sgemm logmel
    float *vdsp_mel_t; // [K, n_mels] or [n_mels, K]
    float *vdsp_win;   // [n_fft]
    float *vdsp_delay; // [B, 2*S + 2]
    const float **bqm_in;
    float **bqm_out;
    vDSP_biquad_Setup vdsp_bq;
    vDSP_biquadm_Setup vdsp_bqm;

    // vDSP FFT (for OLS FIR & STFT/Log-Mel)
    FFTSetup vdsp_fft;
    uint32_t ols_nfft;
    uint32_t ols_hop;
    uint32_t ols_nblks;
    float *ols_hr;
    float *ols_hi;
    float *ols_wrk_r; // per-worker scratch
    float *ols_wrk_i;
    uint32_t gcd_workers;

    // Apple MPSGraph objects & pre-formatted GPU buffers
    id<MTLBuffer> mpsg_xpad;
    id<MTLBuffer> mpsg_idx;
    id<MTLBuffer> mpsg_win;
    id<MTLBuffer> mpsg_w; // reversed h or transposed melT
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
} dsp_vs_state;

static void dsp_vs_release(void *ptr)
{
    dsp_vs_state *st = (dsp_vs_state *)ptr;
    if (st == NULL) {
        return;
    }
    bm_gpu_dsp_free(st->gpu_eng);
    free(st->cpu_x_ours);
    free(st->cpu_c_ours);
    free(st->cpu_y_ours);
    free(st->vdsp_x);
    free(st->vdsp_h_rev);
    free(st->vdsp_y);
    free(st->vdsp_re);
    free(st->vdsp_im);
    free(st->vdsp_pwr);
    free(st->vdsp_mel_t);
    free(st->vdsp_win);
    free(st->vdsp_delay);
    free(st->bqm_in);
    free(st->bqm_out);
    if (st->vdsp_bq != NULL) {
        vDSP_biquad_DestroySetup(st->vdsp_bq);
    }
    if (st->vdsp_bqm != NULL) {
        vDSP_biquadm_DestroySetup(st->vdsp_bqm);
    }
    if (st->vdsp_fft != NULL) {
        vDSP_destroy_fftsetup(st->vdsp_fft);
    }
    free(st->ols_hr);
    free(st->ols_hi);
    free(st->ols_wrk_r);
    free(st->ols_wrk_i);

    for (int i = 0; i < 2; i++) {
        st->gpu_x[i] = nil;
        st->gpu_param[i] = nil;
        st->gpu_out[i] = nil;
    }
    st->mpsg_xpad = nil;
    st->mpsg_idx = nil;
    st->mpsg_win = nil;
    st->mpsg_w = nil;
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

// ---------------------------------------------------------------------------
// 100%-Element Pure-Double Verification (bound=acc_f32)
// ---------------------------------------------------------------------------

static void check_real_100pct(const float *got, const double *ref, size_t n,
                              double tol, int *pass, char *txt, size_t txt_sz)
{
    double max_abs = 0.0, max_ref = 0.0;
    size_t bad_idx = 0u;
    int non_finite = 0;
    for (size_t i = 0u; i < n; i++) {
        float g = got[i];
        if (!isfinite(g)) {
            non_finite = 1;
            bad_idx = i;
            break;
        }
        double e = fabs((double)g - ref[i]);
        if (e > max_abs) {
            max_abs = e;
            bad_idx = i;
        }
        double ar = fabs(ref[i]);
        if (ar > max_ref) {
            max_ref = ar;
        }
    }
    if (non_finite) {
        *pass = 0;
        snprintf(txt, txt_sz, "non-finite at idx=%zu (bound=acc_f32)", bad_idx);
        return;
    }
    double denom = max_ref > 1.0 ? max_ref : 1.0;
    double rel = max_abs / denom;
    *pass = (rel <= tol) ? 1 : 0;
    snprintf(txt, txt_sz, "max_abs=%.3e rel=%.3e (tol=%.1e, bound=acc_f32)",
             max_abs, rel, tol);
}

static void check_stft_interleaved_100pct(const float *got, const double *ref,
                                          size_t n_cpx, double tol, int *pass,
                                          char *txt, size_t txt_sz)
{
    double max_abs = 0.0, max_ref = 0.0;
    size_t bad = 0u;
    int nf = 0;
    for (size_t i = 0u; i < n_cpx; i++) {
        float gr = got[2u * i + 0u], gi = got[2u * i + 1u];
        if (!isfinite(gr) || !isfinite(gi)) {
            nf = 1;
            bad = i;
            break;
        }
        double dr = (double)gr - ref[2u * i + 0u];
        double di = (double)gi - ref[2u * i + 1u];
        double e = hypot(dr, di);
        if (e > max_abs) {
            max_abs = e;
            bad = i;
        }
        double ar = hypot(ref[2u * i + 0u], ref[2u * i + 1u]);
        if (ar > max_ref) {
            max_ref = ar;
        }
    }
    if (nf) {
        *pass = 0;
        snprintf(txt, txt_sz, "non-finite at bin=%zu (bound=acc_f32)", bad);
        return;
    }
    double rel = max_abs / (max_ref > 1.0 ? max_ref : 1.0);
    *pass = (rel <= tol) ? 1 : 0;
    snprintf(txt, txt_sz, "max_abs=%.3e rel=%.3e (tol=%.1e, bound=acc_f32)",
             max_abs, rel, tol);
}

static void check_stft_split_100pct(const float *gre, const float *gim,
                                    const double *ref, size_t n_cpx, double tol,
                                    int *pass, char *txt, size_t txt_sz)
{
    double max_abs = 0.0, max_ref = 0.0;
    size_t bad = 0u;
    int nf = 0;
    for (size_t i = 0u; i < n_cpx; i++) {
        float gr = gre[i], gi = gim[i];
        if (!isfinite(gr) || !isfinite(gi)) {
            nf = 1;
            bad = i;
            break;
        }
        double dr = (double)gr - ref[2u * i + 0u];
        double di = (double)gi - ref[2u * i + 1u];
        double e = hypot(dr, di);
        if (e > max_abs) {
            max_abs = e;
            bad = i;
        }
        double ar = hypot(ref[2u * i + 0u], ref[2u * i + 1u]);
        if (ar > max_ref) {
            max_ref = ar;
        }
    }
    if (nf) {
        *pass = 0;
        snprintf(txt, txt_sz, "non-finite at bin=%zu (bound=acc_f32)", bad);
        return;
    }
    double rel = max_abs / (max_ref > 1.0 ? max_ref : 1.0);
    *pass = (rel <= tol) ? 1 : 0;
    snprintf(txt, txt_sz, "max_abs=%.3e rel=%.3e (tol=%.1e, bound=acc_f32)",
             max_abs, rel, tol);
}

// Fast exact float64 reference computation (parallelized across channels/frames)
static double *compute_dsp_ref(const dsp_vs_state *st, const float *x_raw,
                               const float *param_raw)
{
    double *ref = (double *)malloc(st->out_floats * sizeof(double));
    if (ref == NULL) {
        return NULL;
    }
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    if (st->which == DSP_VS_CPU_BIQUAD || st->which == DSP_VS_GPU_BIQUAD) {
        const uint32_t B = st->bq_desc.batch, L = st->bq_desc.signal_len,
                       S = st->bq_desc.sections;
        dispatch_apply(B, q, ^(size_t b) {
          double w1[BM_DSP_BIQUAD_MAX_SECTIONS] = {0};
          double w2[BM_DSP_BIQUAD_MAX_SECTIONS] = {0};
          const float *xb = x_raw + b * L;
          double *yb = ref + b * L;
          for (uint32_t t = 0u; t < L; t++) {
              double v = (double)xb[t];
              for (uint32_t s = 0u; s < S; s++) {
                  const double b0 = (double)param_raw[s * 5u + 0u];
                  const double b1 = (double)param_raw[s * 5u + 1u];
                  const double b2 = (double)param_raw[s * 5u + 2u];
                  const double a1 = (double)param_raw[s * 5u + 3u];
                  const double a2 = (double)param_raw[s * 5u + 4u];
                  const double y = b0 * v + w1[s];
                  const double nw1 = b1 * v - a1 * y + w2[s];
                  w2[s] = b2 * v - a2 * y;
                  w1[s] = nw1;
                  v = y;
              }
              yb[t] = v;
          }
        });
        return ref;
    }

    if (st->which == DSP_VS_GPU_FIR) {
        const uint32_t B = st->fir_desc.batch, L = st->fir_desc.signal_len,
                       K = st->fir_desc.filter_len;
        if (K <= 64u) {
            dispatch_apply(B, q, ^(size_t b) {
              const float *xb = x_raw + b * L;
              double *yb = ref + b * L;
              for (uint32_t t = 0u; t < L; t++) {
                  double acc = 0.0;
                  uint32_t k1 = (t + 1u < K) ? (t + 1u) : K;
                  for (uint32_t k = 0u; k < k1; k++) {
                      acc += (double)param_raw[k] * (double)xb[t - k];
                  }
                  yb[t] = acc;
              }
            });
            return ref;
        }
        // Exact float64 FFT overlap-save reference (~1e-14 accuracy, 50x faster!)
        uint32_t n_fft = next_pow2_u32(K * 4u);
        if (n_fft < 4096u) {
            n_fft = 4096u;
        }
        const uint32_t lg = (uint32_t)__builtin_ctz(n_fft);
        const uint32_t hop = n_fft - (K - 1u);
        const uint32_t nblks = (L + hop - 1u) / hop;
        FFTSetupD fsd = vDSP_create_fftsetupD(lg, kFFTRadix2);
        double *hr = calloc(n_fft, sizeof(double));
        double *hi = calloc(n_fft, sizeof(double));
        double *Hr = calloc(n_fft, sizeof(double));
        double *Hi = calloc(n_fft, sizeof(double));
        if (!fsd || !hr || !hi || !Hr || !Hi) {
            if (fsd) vDSP_destroy_fftsetupD(fsd);
            free(hr);
            free(hi);
            free(Hr);
            free(Hi);
            free(ref);
            return NULL;
        }
        for (uint32_t k = 0u; k < K; k++) {
            hr[k] = (double)param_raw[k];
        }
        DSPDoubleSplitComplex sh = {hr, hi}, sH = {Hr, Hi};
        vDSP_fft_zopD(fsd, &sh, 1, &sH, 1, lg, kFFTDirection_Forward);
        const double inv_n = 1.0 / (double)n_fft;
        _Atomic int oom = 0;
        _Atomic int *oom_p = &oom;
        dispatch_apply(B * nblks, q, ^(size_t idx) {
          const uint32_t b = (uint32_t)(idx / nblks);
          const uint32_t blk = (uint32_t)(idx - b * nblks);
          const uint32_t out_base = blk * hop;
          double *xr = calloc(n_fft, sizeof(double));
          double *xi = calloc(n_fft, sizeof(double));
          double *Xr = malloc(n_fft * sizeof(double));
          double *Xi = malloc(n_fft * sizeof(double));
          if (!xr || !xi || !Xr || !Xi) {
              atomic_store_explicit(oom_p, 1, memory_order_relaxed);
              free(xr);
              free(xi);
              free(Xr);
              free(Xi);
              return;
          }
          const float *xb = x_raw + (size_t)b * L;
          const int64_t xbase = (int64_t)out_base - (int64_t)(K - 1u);
          for (uint32_t i = 0u; i < n_fft; i++) {
              int64_t pos = xbase + (int64_t)i;
              xr[i] = (pos >= 0 && pos < (int64_t)L) ? (double)xb[pos] : 0.0;
          }
          DSPDoubleSplitComplex sx = {xr, xi}, sX = {Xr, Xi};
          vDSP_fft_zopD(fsd, &sx, 1, &sX, 1, lg, kFFTDirection_Forward);
          for (uint32_t i = 0u; i < n_fft; i++) {
              double a = Xr[i], c_ = Xi[i], hr_ = Hr[i], hi_ = Hi[i];
              Xr[i] = a * hr_ - c_ * hi_;
              Xi[i] = a * hi_ + c_ * hr_;
          }
          vDSP_fft_zopD(fsd, &sX, 1, &sx, 1, lg, kFFTDirection_Inverse);
          double *yb = ref + (size_t)b * L;
          uint32_t lim = (out_base + hop < L) ? hop : (L - out_base);
          for (uint32_t j = 0u; j < lim; j++) {
              yb[out_base + j] = xr[(K - 1u) + j] * inv_n;
          }
          free(xr);
          free(xi);
          free(Xr);
          free(Xi);
        });
        vDSP_destroy_fftsetupD(fsd);
        free(hr);
        free(hi);
        free(Hr);
        free(Hi);
        if (atomic_load_explicit(&oom, memory_order_relaxed) != 0) {
            free(ref);
            return NULL;
        }
        return ref;
    }

    // STFT or Log-Mel exact float64 reference
    const bm_dsp_stft_desc *sd = (st->which == DSP_VS_GPU_STFT)
                                     ? &st->stft_desc
                                     : &st->mel_desc.stft;
    const uint32_t B = sd->batch, L = sd->signal_len, n = sd->n_fft;
    const uint32_t nf = st->n_frames, K = st->k_bins, tot_f = B * nf;
    const uint32_t lg = (uint32_t)__builtin_ctz(n);
    const int64_t pad = (int64_t)(n >> 1);
    double win[BM_DSP_STFT_MAX_FFT];
    memset(win, 0, sizeof win);
    const uint32_t wpad = (n - sd->win_len) >> 1;
    for (uint32_t i = 0u; i < sd->win_len; i++) {
        win[wpad + i] =
            0.5 - 0.5 * cos(2.0 * DSP_VS_PI * (double)i / (double)sd->win_len);
    }
    const double *win_p = win;
    FFTSetupD fsd = vDSP_create_fftsetupD(lg, kFFTRadix2);
    if (fsd == NULL) {
        free(ref);
        return NULL;
    }

    if (st->which == DSP_VS_GPU_STFT) {
        _Atomic int oom = 0;
        _Atomic int *oom_p = &oom;
        dispatch_apply(B, q, ^(size_t b) {
          double *fr = malloc(n * sizeof(double));
          double *fi = calloc(n, sizeof(double));
          double *or_ = malloc(n * sizeof(double));
          double *oi = malloc(n * sizeof(double));
          if (!fr || !fi || !or_ || !oi) {
              atomic_store_explicit(oom_p, 1, memory_order_relaxed);
              free(fr);
              free(fi);
              free(or_);
              free(oi);
              return;
          }
          const float *xb = x_raw + b * L;
          for (uint32_t f = 0u; f < nf; f++) {
              const int64_t base = (int64_t)f * sd->hop_len - pad;
              for (uint32_t i = 0u; i < n; i++) {
                  int64_t idx = base + (int64_t)i;
                  double s = (idx >= 0 && idx < (int64_t)L)
                                 ? (double)xb[idx]
                                 : (double)xb[reflect_idx(idx, (int64_t)L)];
                  fr[i] = s * win_p[i];
                  fi[i] = 0.0;
              }
              DSPDoubleSplitComplex si = {fr, fi}, so = {or_, oi};
              vDSP_fft_zopD(fsd, &si, 1, &so, 1, lg, kFFTDirection_Forward);
              double *dst = ref + (b * nf + f) * K * 2u;
              for (uint32_t k = 0u; k < K; k++) {
                  dst[2u * k + 0u] = or_[k];
                  dst[2u * k + 1u] = oi[k];
              }
          }
          free(fr);
          free(fi);
          free(or_);
          free(oi);
        });
        vDSP_destroy_fftsetupD(fsd);
        if (atomic_load_explicit(&oom, memory_order_relaxed) != 0) {
            free(ref);
            return NULL;
        }
        return ref;
    }

    // Log-Mel exact float64: power [tot_f, K] -> cblas_dgemm -> log(max(eps, v))
    const uint32_t M = st->mel_desc.n_mels;
    double *pwr = malloc((size_t)tot_f * K * sizeof(double));
    double *mel_d = malloc((size_t)M * K * sizeof(double));
    if (pwr == NULL || mel_d == NULL) {
        free(pwr);
        free(mel_d);
        vDSP_destroy_fftsetupD(fsd);
        free(ref);
        return NULL;
    }
    for (size_t i = 0u; i < (size_t)M * K; i++) {
        mel_d[i] = (double)param_raw[i];
    }
    _Atomic int mel_oom = 0;
    _Atomic int *mel_oom_p = &mel_oom;
    dispatch_apply(B, q, ^(size_t b) {
      double *fr = malloc(n * sizeof(double));
      double *fi = calloc(n, sizeof(double));
      double *or_ = malloc(n * sizeof(double));
      double *oi = malloc(n * sizeof(double));
      if (!fr || !fi || !or_ || !oi) {
          atomic_store_explicit(mel_oom_p, 1, memory_order_relaxed);
          free(fr);
          free(fi);
          free(or_);
          free(oi);
          return;
      }
      const float *xb = x_raw + b * L;
      for (uint32_t f = 0u; f < nf; f++) {
          const int64_t base = (int64_t)f * sd->hop_len - pad;
          for (uint32_t i = 0u; i < n; i++) {
              int64_t idx = base + (int64_t)i;
              double s = (idx >= 0 && idx < (int64_t)L)
                             ? (double)xb[idx]
                             : (double)xb[reflect_idx(idx, (int64_t)L)];
              fr[i] = s * win_p[i];
              fi[i] = 0.0;
          }
          DSPDoubleSplitComplex si = {fr, fi}, so = {or_, oi};
          vDSP_fft_zopD(fsd, &si, 1, &so, 1, lg, kFFTDirection_Forward);
          double *pd = pwr + (b * nf + f) * K;
          for (uint32_t k = 0u; k < K; k++) {
              pd[k] = or_[k] * or_[k] + oi[k] * oi[k];
          }
      }
      free(fr);
      free(fi);
      free(or_);
      free(oi);
    });
    vDSP_destroy_fftsetupD(fsd);
    if (atomic_load_explicit(&mel_oom, memory_order_relaxed) != 0) {
        free(pwr);
        free(mel_d);
        free(ref);
        return NULL;
    }

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)tot_f, (int)M,
                (int)K, 1.0, pwr, (int)K, mel_d, (int)K, 0.0, ref, (int)M);
    const double eps = (double)st->mel_desc.eps;
    const size_t total = (size_t)tot_f * M;
    for (size_t i = 0u; i < total; i++) {
        double v = ref[i] > eps ? ref[i] : eps;
        ref[i] = log(v);
    }
    free(pwr);
    free(mel_d);
    return ref;
}

// ---------------------------------------------------------------------------
// Apple vDSP / Accelerate & MPSGraph Candidate Runners
// ---------------------------------------------------------------------------

static bm_status run_vdsp_cand(const dsp_vs_state *st, dsp_cand_kind k)
{
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    if (k == CAND_VDSP_BIQUAD) {
        const uint32_t B = st->bq_desc.batch, L = st->bq_desc.signal_len,
                       S = st->bq_desc.sections;
        const size_t dlen = 2u * S + 2u;
        for (uint32_t b = 0u; b < B; b++) {
            float *del = st->vdsp_delay + (size_t)b * dlen;
            memset(del, 0, dlen * sizeof(float));
            vDSP_biquad(st->vdsp_bq, del, st->vdsp_x + (size_t)b * L, 1,
                        st->vdsp_y + (size_t)b * L, 1, L);
        }
        return BM_OK;
    }
    if (k == CAND_VDSP_BIQUADM) {
        vDSP_biquadm_ResetState(st->vdsp_bqm);
        vDSP_biquadm(st->vdsp_bqm, st->bqm_in, 1, st->bqm_out, 1,
                     st->bq_desc.signal_len);
        return BM_OK;
    }
    if (k == CAND_VDSP_BIQUAD_GCD) {
        const uint32_t B = st->bq_desc.batch, L = st->bq_desc.signal_len,
                       S = st->bq_desc.sections;
        const size_t dlen = 2u * S + 2u;
        dispatch_apply(B, q, ^(size_t b) {
          float *del = st->vdsp_delay + b * dlen;
          memset(del, 0, dlen * sizeof(float));
          vDSP_biquad(st->vdsp_bq, del, st->vdsp_x + b * L, 1,
                      st->vdsp_y + b * L, 1, L);
        });
        return BM_OK;
    }
    if (k == CAND_VDSP_CONV) {
        const uint32_t B = st->fir_desc.batch, L = st->fir_desc.signal_len,
                       K = st->fir_desc.filter_len;
        const size_t xp_stride = (size_t)L + K - 1u;
        for (uint32_t b = 0u; b < B; b++) {
            vDSP_conv(st->vdsp_x + (size_t)b * xp_stride, 1, st->vdsp_h_rev, 1,
                      st->vdsp_y + (size_t)b * L, 1, L, K);
        }
        return BM_OK;
    }
    if (k == CAND_VDSP_CONV_GCD) {
        const uint32_t B = st->fir_desc.batch, L = st->fir_desc.signal_len,
                       K = st->fir_desc.filter_len;
        const size_t xp_stride = (size_t)L + K - 1u;
        const uint32_t nw = st->gcd_workers;
        dispatch_apply(nw, q, ^(size_t w) {
          if (B >= nw) {
              const size_t b0 = (B * w) / nw, b1 = (B * (w + 1u)) / nw;
              for (size_t b = b0; b < b1; b++) {
                  vDSP_conv(st->vdsp_x + b * xp_stride, 1, st->vdsp_h_rev, 1,
                            st->vdsp_y + b * L, 1, L, K);
              }
          } else {
              const uint64_t tot = (uint64_t)B * L;
              const uint64_t i0 = (tot * w) / nw, i1 = (tot * (w + 1u)) / nw;
              uint64_t pos = i0;
              while (pos < i1) {
                  const size_t b = (size_t)(pos / L);
                  const size_t t0 = (size_t)(pos - (uint64_t)b * L);
                  size_t len = (size_t)(i1 - pos);
                  if (t0 + len > L) {
                      len = L - t0;
                  }
                  vDSP_conv(st->vdsp_x + b * xp_stride + t0, 1, st->vdsp_h_rev,
                            1, st->vdsp_y + b * L + t0, 1, len, K);
                  pos += len;
              }
          }
        });
        return BM_OK;
    }
    if (k == CAND_VDSP_OLS_GCD) {
        const uint32_t B = st->fir_desc.batch, L = st->fir_desc.signal_len,
                       K = st->fir_desc.filter_len;
        const uint32_t N = st->ols_nfft, M = N >> 1;
        const uint32_t lg = (uint32_t)__builtin_ctz(N);
        const uint32_t hop = st->ols_hop, nblks = st->ols_nblks;
        const size_t xp_stride = (size_t)L + K - 1u;
        const uint32_t tot_blks = B * nblks;
        const uint32_t nw = st->gcd_workers;
        // vDSP_fft_zrip forward scales by 2, inverse by 1 -> total scale 2*N!
        const float inv_2n = 0.5f / (float)N;
        dispatch_apply(nw, q, ^(size_t w) {
          const uint32_t i0 = (uint32_t)(((uint64_t)tot_blks * w) / nw);
          const uint32_t i1 = (uint32_t)(((uint64_t)tot_blks * (w + 1u)) / nw);
          float *wr = st->ols_wrk_r + w * M;
          float *wi = st->ols_wrk_i + w * M;
          DSPSplitComplex sp = {wr, wi};
          for (uint32_t idx = i0; idx < i1; idx++) {
              const uint32_t b = idx / nblks;
              const uint32_t blk = idx - b * nblks;
              const uint32_t out_base = blk * hop;
              const float *xp = st->vdsp_x + (size_t)b * xp_stride + out_base;
              const uint32_t avail = (out_base + N <= xp_stride)
                                         ? N
                                         : (uint32_t)(xp_stride - out_base);
              // Pack even/odd into split complex
              const uint32_t avail_m = avail >> 1;
              vDSP_ctoz((const DSPComplex *)xp, 2, &sp, 1, avail_m);
              if (avail_m < M) {
                  if ((avail & 1u) != 0u) {
                      wr[avail_m] = xp[avail - 1u];
                      wi[avail_m] = 0.0f;
                      if (avail_m + 1u < M) {
                          memset(wr + avail_m + 1u, 0,
                                 (M - avail_m - 1u) * sizeof(float));
                          memset(wi + avail_m + 1u, 0,
                                 (M - avail_m - 1u) * sizeof(float));
                      }
                  } else {
                      memset(wr + avail_m, 0, (M - avail_m) * sizeof(float));
                      memset(wi + avail_m, 0, (M - avail_m) * sizeof(float));
                  }
              }
              vDSP_fft_zrip(st->vdsp_fft, &sp, 1, lg, kFFTDirection_Forward);
              // Packed zrip multiply: DC in [0].r, Nyquist in [0].i, rest cmul
              // ols_hr/hi already pre-scaled by inv_2n!
              wr[0] *= st->ols_hr[0];
              wi[0] *= st->ols_hi[0];
              DSPSplitComplex sp1 = {wr + 1u, wi + 1u};
              DSPSplitComplex sh1 = {st->ols_hr + 1u, st->ols_hi + 1u};
              vDSP_zvmul(&sp1, 1, &sh1, 1, &sp1, 1, M - 1u, 1);
              vDSP_fft_zrip(st->vdsp_fft, &sp, 1, lg, kFFTDirection_Inverse);
              float *yo = st->vdsp_y + (size_t)b * L + out_base;
              const uint32_t lim =
                  (out_base + hop <= L) ? hop : (L - out_base);
              const uint32_t k1 = K - 1u;
              for (uint32_t j = 0u; j < lim; j++) {
                  const uint32_t s = k1 + j;
                  yo[j] = ((s & 1u) == 0u) ? (wr[s >> 1] * inv_2n)
                                           : (wi[s >> 1] * inv_2n);
              }
          }
        });
        return BM_OK;
    }
    if (k == CAND_VDSP_STFT_GCD || k == CAND_VDSP_LOGMEL_GCD) {
        const bm_dsp_stft_desc *sd = (k == CAND_VDSP_STFT_GCD)
                                         ? &st->stft_desc
                                         : &st->mel_desc.stft;
        const uint32_t B = sd->batch, L = sd->signal_len, N = sd->n_fft;
        const uint32_t M = N >> 1, K = M + 1u, nf = st->n_frames;
        const uint32_t lg = (uint32_t)__builtin_ctz(N);
        const size_t xp_stride = (size_t)L + N;
        const uint32_t tot_f = B * nf;
        const uint32_t nw = st->gcd_workers;
        const int is_mel = (k == CAND_VDSP_LOGMEL_GCD);

        dispatch_apply(nw, q, ^(size_t w) {
          const uint32_t f0 = (uint32_t)(((uint64_t)tot_f * w) / nw);
          const uint32_t f1 = (uint32_t)(((uint64_t)tot_f * (w + 1u)) / nw);
          float *tmp = st->ols_wrk_r + w * N;
          float *wr = st->ols_wrk_i + w * M * 2u;
          float *wi = wr + M;
          DSPSplitComplex sp = {wr, wi};
          const float half = 0.5f;
          const float qtr = 0.25f;
          for (uint32_t gf = f0; gf < f1; gf++) {
              const uint32_t b = gf / nf, f = gf - b * nf;
              const float *src =
                  st->vdsp_x + (size_t)b * xp_stride + (size_t)f * sd->hop_len;
              vDSP_vmul(src, 1, st->vdsp_win, 1, tmp, 1, N);
              vDSP_ctoz((const DSPComplex *)tmp, 2, &sp, 1, M);
              vDSP_fft_zrip(st->vdsp_fft, &sp, 1, lg, kFFTDirection_Forward);
              if (!is_mel) {
                  float *ore = st->vdsp_re + (size_t)gf * K;
                  float *oim = st->vdsp_im + (size_t)gf * K;
                  ore[0] = 0.5f * wr[0];
                  oim[0] = 0.0f;
                  ore[M] = 0.5f * wi[0];
                  oim[M] = 0.0f;
                  vDSP_vsmul(wr + 1u, 1, &half, ore + 1u, 1, M - 1u);
                  vDSP_vsmul(wi + 1u, 1, &half, oim + 1u, 1, M - 1u);
              } else {
                  float *po = st->vdsp_pwr + (size_t)gf * K;
                  const float dc = 0.5f * wr[0], ny = 0.5f * wi[0];
                  po[0] = dc * dc;
                  po[M] = ny * ny;
                  DSPSplitComplex sp1 = {wr + 1u, wi + 1u};
                  vDSP_zvmags(&sp1, 1, po + 1u, 1, M - 1u);
                  vDSP_vsmul(po + 1u, 1, &qtr, po + 1u, 1, M - 1u);
              }
          }
        });
        if (is_mel) {
            const uint32_t nm = st->mel_desc.n_mels;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)tot_f,
                        (int)nm, (int)K, 1.0f, st->vdsp_pwr, (int)K,
                        st->vdsp_mel_t, (int)K, 0.0f, st->vdsp_y, (int)nm);
            const size_t total = (size_t)tot_f * nm;
            const float eps = st->mel_desc.eps;
            dispatch_apply(nw, q, ^(size_t w) {
              const size_t i0 = (total * w) / nw;
              const size_t i1 = (total * (w + 1u)) / nw;
              if (i1 > i0) {
                  float *dst = st->vdsp_y + i0;
                  int cnt = (int)(i1 - i0);
                  vDSP_vthr(dst, 1, &eps, dst, 1, (vDSP_Length)cnt);
                  vvlogf(dst, dst, &cnt);
              }
            });
        }
        return BM_OK;
    }
    return BM_ERR_UNSUPPORTED;
}

static bm_status run_mpsg_cand(const dsp_vs_state *st, dsp_cand_kind k,
                               int use_event)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [g_dsp_queue commandBuffer];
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

static bm_status run_base_once(const dsp_vs_state *st, int ci, int use_event)
{
    const dsp_cand_kind k = st->cands[ci];
    if (is_mpsg_cand(k)) {
        return run_mpsg_cand(st, k, use_event);
    }
    return run_vdsp_cand(st, k);
}

static bm_status run_ours_once(const dsp_vs_state *st, int use_event)
{
    if (st->which == DSP_VS_CPU_BIQUAD) {
        return bm_cpu_dsp_biquad(&st->bq_desc, st->cpu_x_ours, st->cpu_c_ours,
                                 NULL, st->cpu_y_ours, NULL, 0u);
    }
    if (st->which == DSP_VS_HETERO_LOGMEL) {
        return bm_gpu_dsp_logmel(st->gpu_eng, &st->mel_desc,
                                 (__bridge void *)st->gpu_x[VS_OURS],
                                 (__bridge void *)st->gpu_param[VS_OURS],
                                 (__bridge void *)st->gpu_out[VS_OURS], NULL);
    }
    if (use_event) {
        if (st->which == DSP_VS_GPU_BIQUAD) {
            return bm_gpu_dsp_biquad(st->gpu_eng, &st->bq_desc,
                                     (__bridge void *)st->gpu_x[VS_OURS],
                                     (__bridge void *)st->gpu_param[VS_OURS],
                                     NULL, (__bridge void *)st->gpu_out[VS_OURS],
                                     NULL, NULL);
        }
        if (st->which == DSP_VS_GPU_FIR) {
            return bm_gpu_dsp_fir(st->gpu_eng, &st->fir_desc,
                                  (__bridge void *)st->gpu_x[VS_OURS],
                                  (__bridge void *)st->gpu_param[VS_OURS],
                                  (__bridge void *)st->gpu_out[VS_OURS], NULL);
        }
        if (st->which == DSP_VS_GPU_STFT) {
            return bm_gpu_dsp_stft(st->gpu_eng, &st->stft_desc,
                                   (__bridge void *)st->gpu_x[VS_OURS],
                                   (__bridge void *)st->gpu_out[VS_OURS], NULL);
        }
        return bm_gpu_dsp_logmel(st->gpu_eng, &st->mel_desc,
                                 (__bridge void *)st->gpu_x[VS_OURS],
                                 (__bridge void *)st->gpu_param[VS_OURS],
                                 (__bridge void *)st->gpu_out[VS_OURS], NULL);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_dsp_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status s = BM_OK;
        if (st->which == DSP_VS_GPU_BIQUAD) {
            s = bm_gpu_dsp_biquad_encode(
                st->gpu_eng, (__bridge void *)cb, &st->bq_desc,
                (__bridge void *)st->gpu_x[VS_OURS], 0u,
                (__bridge void *)st->gpu_param[VS_OURS], 0u, NULL, 0u,
                (__bridge void *)st->gpu_out[VS_OURS], 0u, NULL, 0u);
        } else if (st->which == DSP_VS_GPU_FIR) {
            s = bm_gpu_dsp_fir_encode(st->gpu_eng, (__bridge void *)cb,
                                      &st->fir_desc,
                                      (__bridge void *)st->gpu_x[VS_OURS], 0u,
                                      (__bridge void *)st->gpu_param[VS_OURS],
                                      0u, (__bridge void *)st->gpu_out[VS_OURS],
                                      0u);
        } else if (st->which == DSP_VS_GPU_STFT) {
            s = bm_gpu_dsp_stft_encode(st->gpu_eng, (__bridge void *)cb,
                                       &st->stft_desc,
                                       (__bridge void *)st->gpu_x[VS_OURS], 0u,
                                       (__bridge void *)st->gpu_out[VS_OURS],
                                       0u);
        } else {
            s = bm_gpu_dsp_logmel_encode(
                st->gpu_eng, (__bridge void *)cb, &st->mel_desc,
                (__bridge void *)st->gpu_x[VS_OURS], 0u,
                (__bridge void *)st->gpu_param[VS_OURS], 0u,
                (__bridge void *)st->gpu_out[VS_OURS], 0u);
        }
        if (s != BM_OK) {
            return s;
        }
        return wait_cmd_buf(cb, 0);
    }
}

// ---------------------------------------------------------------------------
// Trial Runners, Sampler, & MPSGraph Builders (Explicit Executable Mapping)
// ---------------------------------------------------------------------------

static bm_status trial_base_cand(const dsp_vs_state *st, int ci, int use_event,
                                 double *ns_out)
{
    const int is_gpu = is_mpsg_cand(st->cands[ci]);
    const uint64_t warm_lim =
        is_gpu ? DSP_VS_GPU_TRIAL_WARM_NS : DSP_VS_CPU_TRIAL_WARM_NS;
    const int reps =
        is_gpu ? DSP_VS_GPU_TRIAL_SAMPLES : DSP_VS_CPU_TRIAL_SAMPLES;
    const uint32_t calls = is_gpu ? 1u : st->calls;

    const uint64_t wt0 = bm_cpu_now_ns();
    for (int w = 0; w < 32; w++) {
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status s = run_base_once(st, ci, use_event);
            if (s != BM_OK) {
                return s;
            }
        }
        if (w >= 1 && bm_cpu_now_ns() - wt0 >= warm_lim) {
            break;
        }
    }

    double samples[DSP_VS_CPU_TRIAL_SAMPLES];
    for (int r = 0; r < reps; r++) {
        const uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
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

static bm_status trial_ours_gpu(const dsp_vs_state *st, int use_event,
                                double *ns_out)
{
    const uint64_t wt0 = bm_cpu_now_ns();
    for (int w = 0; w < 32; w++) {
        bm_status s = run_ours_once(st, use_event);
        if (s != BM_OK) {
            return s;
        }
        if (w >= 1 && bm_cpu_now_ns() - wt0 >= DSP_VS_GPU_TRIAL_WARM_NS) {
            break;
        }
    }
    double samples[DSP_VS_GPU_TRIAL_SAMPLES];
    for (int r = 0; r < DSP_VS_GPU_TRIAL_SAMPLES; r++) {
        const uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_ours_once(st, use_event);
        if (s != BM_OK) {
            return s;
        }
        samples[r] = (double)(bm_cpu_now_ns() - t0);
    }
    *ns_out = median_double(samples, DSP_VS_GPU_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status dsp_vs_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    const dsp_vs_state *st = (const dsp_vs_state *)ptr;
    if (!st->is_gpu_case) {
        const uint64_t t0 = bm_cpu_ticks();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status s = (side == VS_OURS)
                              ? run_ours_once(st, 0)
                              : run_base_once(st, st->base_idx, 0);
            if (s != BM_OK) {
                return s;
            }
        }
        const uint64_t dt = bm_cpu_ticks() - t0;
        *ns = (uint64_t)((double)dt * st->tick_ns + 0.5);
        return BM_OK;
    }

    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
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

static void compile_mpsg_executables(
    dsp_vs_state *st, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *shaped_feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *td_feeds,
    MPSGraphTensor *target_tensor, MPSGraphTensorData *td_out)
{
    MPSGraphCompilationDescriptor *cd1 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;

    st->graph = g;
    st->feeds = td_feeds;
    st->results = @{target_tensor : td_out};
    st->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
    st->ed_l1.compilationDescriptor = cd1;
    st->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
    st->ed_l0.compilationDescriptor = cd0;

    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_dsp_dev];
    st->ex_l1 = [g compileWithDevice:mdev
                               feeds:shaped_feeds
                       targetTensors:@[ target_tensor ]
                    targetOperations:nil
               compilationDescriptor:cd1];
    st->ex_l0 = [g compileWithDevice:mdev
                               feeds:shaped_feeds
                       targetTensors:@[ target_tensor ]
                    targetOperations:nil
               compilationDescriptor:cd0];

    // Explicitly map executable feedTensors and targetTensors to avoid slot mismatch
    MPSGraphExecutable *exs[2] = {st->ex_l1, st->ex_l0};
    for (int e = 0; e < 2; e++) {
        MPSGraphExecutable *ex = exs[e];
        if (ex == nil) {
            continue;
        }
        NSMutableArray<MPSGraphTensorData *> *in_arr =
            [NSMutableArray arrayWithCapacity:ex.feedTensors.count];
        int ok = 1;
        for (MPSGraphTensor *ft in ex.feedTensors) {
            MPSGraphTensorData *td = td_feeds[ft];
            if (td == nil) {
                ok = 0;
                break;
            }
            [in_arr addObject:td];
        }
        NSMutableArray<MPSGraphTensorData *> *out_arr =
            [NSMutableArray arrayWithCapacity:ex.targetTensors.count];
        for (MPSGraphTensor *tt in ex.targetTensors) {
            MPSGraphTensorData *td = st->results[tt];
            if (td == nil) {
                ok = 0;
                break;
            }
            [out_arr addObject:td];
        }
        if (!ok) {
            if (e == 0) st->ex_l1 = nil;
            else st->ex_l0 = nil;
            continue;
        }
        if (e == 0) {
            st->ex_l1_inputs = in_arr;
            st->ex_l1_results = out_arr;
        } else {
            st->ex_l0_inputs = in_arr;
            st->ex_l0_results = out_arr;
        }
    }
}

static bm_status build_fir_mpsgraph(dsp_vs_state *st, const float *h_raw)
{
    const uint32_t B = st->fir_desc.batch, L = st->fir_desc.signal_len,
                   K = st->fir_desc.filter_len;
    st->mpsg_w = [g_dsp_dev newBufferWithLength:(size_t)K * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    if (st->mpsg_w == nil) {
        return BM_ERR_MEMORY;
    }
    float *hr = (float *)st->mpsg_w.contents;
    for (uint32_t k = 0u; k < K; k++) {
        hr[k] = h_raw[K - 1u - k];
    }

    NSArray<NSNumber *> *x_sh = @[ @(B), @1, @1, @(L) ];
    NSArray<NSNumber *> *w_sh = @[ @1, @1, @1, @(K) ];
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *tx = [g placeholderWithShape:x_sh
                                        dataType:MPSDataTypeFloat32
                                            name:@"x"];
    MPSGraphTensor *tw = [g placeholderWithShape:w_sh
                                        dataType:MPSDataTypeFloat32
                                            name:@"w"];
    MPSGraphConvolution2DOpDescriptor *cd = [MPSGraphConvolution2DOpDescriptor
        descriptorWithStrideInX:1
                      strideInY:1
                dilationRateInX:1
                dilationRateInY:1
                         groups:1
                    paddingLeft:(NSUInteger)(K - 1u)
                   paddingRight:0
                     paddingTop:0
                  paddingBottom:0
                   paddingStyle:MPSGraphPaddingStyleExplicit
                     dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                  weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    MPSGraphTensor *ty = [g convolution2DWithSourceTensor:tx
                                            weightsTensor:tw
                                               descriptor:cd
                                                     name:@"y"];

    MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->gpu_x[VS_BASE]
                    shape:x_sh
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mpsg_w
                    shape:w_sh
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_y = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->gpu_out[VS_BASE]
                    shape:x_sh
                 dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_x =
        [[MPSGraphShapedType alloc] initWithShape:x_sh
                                         dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_w =
        [[MPSGraphShapedType alloc] initWithShape:w_sh
                                         dataType:MPSDataTypeFloat32];
    compile_mpsg_executables(st, g, @{tx : st_x, tw : st_w},
                             @{tx : td_x, tw : td_w}, ty, td_y);
    return BM_OK;
}

static bm_status build_stft_logmel_mpsgraph(dsp_vs_state *st, int is_mel,
                                            const float *mel_raw)
{
    const bm_dsp_stft_desc *sd = is_mel ? &st->mel_desc.stft : &st->stft_desc;
    const uint32_t B = sd->batch, L = sd->signal_len, N = sd->n_fft;
    const uint32_t nf = st->n_frames, K = st->k_bins, tot_f = B * nf;
    const uint32_t L_pad = L + N;

    st->mpsg_xpad =
        [g_dsp_dev newBufferWithLength:(size_t)B * L_pad * sizeof(float)
                               options:MTLResourceStorageModeShared];
    st->mpsg_idx =
        [g_dsp_dev newBufferWithLength:(size_t)nf * N * sizeof(int32_t)
                               options:MTLResourceStorageModeShared];
    st->mpsg_win =
        [g_dsp_dev newBufferWithLength:(size_t)N * sizeof(float)
                               options:MTLResourceStorageModeShared];
    if (st->mpsg_xpad == nil || st->mpsg_idx == nil || st->mpsg_win == nil) {
        return BM_ERR_MEMORY;
    }
    memcpy(st->mpsg_xpad.contents, st->vdsp_x,
           (size_t)B * L_pad * sizeof(float));
    memcpy(st->mpsg_win.contents, st->vdsp_win, (size_t)N * sizeof(float));
    int32_t *idxp = (int32_t *)st->mpsg_idx.contents;
    for (uint32_t f = 0u; f < nf; f++) {
        const uint32_t base = f * sd->hop_len;
        for (uint32_t i = 0u; i < N; i++) {
            idxp[(size_t)f * N + i] = (int32_t)(base + i);
        }
    }

    NSArray<NSNumber *> *xp_sh = @[ @(B), @(L_pad) ];
    NSArray<NSNumber *> *idx_sh = @[ @(nf * N) ];
    NSArray<NSNumber *> *win_sh = @[ @1, @(N) ];

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *txp = [g placeholderWithShape:xp_sh
                                         dataType:MPSDataTypeFloat32
                                             name:@"xpad"];
    MPSGraphTensor *tidx = [g placeholderWithShape:idx_sh
                                          dataType:MPSDataTypeInt32
                                              name:@"idx"];
    MPSGraphTensor *twin = [g placeholderWithShape:win_sh
                                          dataType:MPSDataTypeFloat32
                                              name:@"win"];

    MPSGraphTensor *gath = [g gatherWithUpdatesTensor:txp
                                        indicesTensor:tidx
                                                 axis:1
                                      batchDimensions:0
                                                 name:@"gath"];
    MPSGraphTensor *fr = [g reshapeTensor:gath
                                withShape:@[ @(tot_f), @(N) ]
                                     name:@"fr"];
    MPSGraphTensor *wfr = [g multiplicationWithPrimaryTensor:fr
                                             secondaryTensor:twin
                                                        name:@"wfr"];
    MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
    fd.inverse = NO;
    fd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphTensor *spec = [g realToHermiteanFFTWithTensor:wfr
                                                      axes:@[ @1 ]
                                                descriptor:fd
                                                      name:@"fft"];

    MPSGraphTensorData *td_xp = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mpsg_xpad
                    shape:xp_sh
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_idx = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mpsg_idx
                    shape:idx_sh
                 dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_win = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mpsg_win
                    shape:win_sh
                 dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_xp =
        [[MPSGraphShapedType alloc] initWithShape:xp_sh
                                         dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_idx =
        [[MPSGraphShapedType alloc] initWithShape:idx_sh
                                         dataType:MPSDataTypeInt32];
    MPSGraphShapedType *st_win =
        [[MPSGraphShapedType alloc] initWithShape:win_sh
                                         dataType:MPSDataTypeFloat32];

    if (!is_mel) {
        NSArray<NSNumber *> *out_sh = @[ @(tot_f), @(K) ];
        MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->gpu_out[VS_BASE]
                        shape:out_sh
                     dataType:MPSDataTypeComplexFloat32];
        compile_mpsg_executables(
            st, g, @{txp : st_xp, tidx : st_idx, twin : st_win},
            @{txp : td_xp, tidx : td_idx, twin : td_win}, spec, td_out);
        return BM_OK;
    }

    const uint32_t M = st->mel_desc.n_mels;
    st->mpsg_w = [g_dsp_dev newBufferWithLength:(size_t)K * M * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    if (st->mpsg_w == nil) {
        return BM_ERR_MEMORY;
    }
    float *mt = (float *)st->mpsg_w.contents;
    for (uint32_t m = 0u; m < M; m++) {
        for (uint32_t k = 0u; k < K; k++) {
            mt[(size_t)k * M + m] = mel_raw[(size_t)m * K + k];
        }
    }
    NSArray<NSNumber *> *mt_sh = @[ @(K), @(M) ];
    NSArray<NSNumber *> *out_sh = @[ @(tot_f), @(M) ];
    MPSGraphTensor *tmt = [g placeholderWithShape:mt_sh
                                         dataType:MPSDataTypeFloat32
                                             name:@"mt"];
    MPSGraphTensor *re = [g realPartOfTensor:spec name:@"re"];
    MPSGraphTensor *im = [g imaginaryPartOfTensor:spec name:@"im"];
    MPSGraphTensor *pwr =
        [g additionWithPrimaryTensor:[g squareWithTensor:re name:@"r2"]
                     secondaryTensor:[g squareWithTensor:im name:@"i2"]
                                name:@"pwr"];
    MPSGraphTensor *mm =
        [g matrixMultiplicationWithPrimaryTensor:pwr
                                 secondaryTensor:tmt
                                            name:@"mm"];
    MPSGraphTensor *cl = [g maximumWithPrimaryTensor:mm
                                     secondaryTensor:[g constantWithScalar:st->mel_desc.eps
                                                                  dataType:MPSDataTypeFloat32]
                                                name:@"cl"];
    MPSGraphTensor *lg = [g logarithmWithTensor:cl name:@"lg"];

    MPSGraphTensorData *td_mt = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mpsg_w
                    shape:mt_sh
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->gpu_out[VS_BASE]
                    shape:out_sh
                 dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_mt =
        [[MPSGraphShapedType alloc] initWithShape:mt_sh
                                         dataType:MPSDataTypeFloat32];
    compile_mpsg_executables(
        st, g, @{txp : st_xp, tidx : st_idx, twin : st_win, tmt : st_mt},
        @{txp : td_xp, tidx : td_idx, twin : td_win, tmt : td_mt}, lg, td_out);
    return BM_OK;
}

static void check_base_output(const dsp_vs_state *st, int ci, const double *ref,
                              double tol, int *pass, char *txt, size_t txt_sz)
{
    const dsp_cand_kind k = st->cands[ci];
    if (st->which == DSP_VS_GPU_STFT) {
        const size_t n_cpx = st->out_floats / 2u;
        if (is_mpsg_cand(k)) {
            check_stft_interleaved_100pct(
                (const float *)st->gpu_out[VS_BASE].contents, ref, n_cpx, tol,
                pass, txt, txt_sz);
        } else {
            check_stft_split_100pct(st->vdsp_re, st->vdsp_im, ref, n_cpx, tol,
                                    pass, txt, txt_sz);
        }
        return;
    }
    const float *got = is_mpsg_cand(k)
                           ? (const float *)st->gpu_out[VS_BASE].contents
                           : st->vdsp_y;
    check_real_100pct(got, ref, st->out_floats, tol, pass, txt, txt_sz);
}

static void check_ours_output(const dsp_vs_state *st, const double *ref,
                              double tol, int *pass, char *txt, size_t txt_sz)
{
    if (st->which == DSP_VS_GPU_STFT) {
        check_stft_interleaved_100pct(
            (const float *)st->gpu_out[VS_OURS].contents, ref,
            st->out_floats / 2u, tol, pass, txt, txt_sz);
        return;
    }
    const float *got = st->is_gpu_case
                           ? (const float *)st->gpu_out[VS_OURS].contents
                           : st->cpu_y_ours;
    check_real_100pct(got, ref, st->out_floats, tol, pass, txt, txt_sz);
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_dsp_prepare
// ---------------------------------------------------------------------------

bm_status vs_dsp_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    dsp_vs_case which;
    int need_dims = 3;
    if (strcmp(request->name, "cpu.dsp.biquad.f32") == 0) {
        which = DSP_VS_CPU_BIQUAD;
        need_dims = 3;
    } else if (strcmp(request->name, "gpu.dsp.biquad.f32") == 0) {
        which = DSP_VS_GPU_BIQUAD;
        need_dims = 3;
    } else if (strcmp(request->name, "gpu.dsp.fir.f32") == 0) {
        which = DSP_VS_GPU_FIR;
        need_dims = 3;
    } else if (strcmp(request->name, "gpu.dsp.stft.f32") == 0) {
        which = DSP_VS_GPU_STFT;
        need_dims = 4;
    } else if (strcmp(request->name, "gpu.dsp.logmel.f32") == 0) {
        which = DSP_VS_GPU_LOGMEL;
        need_dims = 4;
    } else if (strcmp(request->name, "dsp.hetero.logmel.f32") == 0) {
        which = DSP_VS_HETERO_LOGMEL;
        need_dims = 4;
    } else {
        snprintf(message, message_size, "unknown dsp case %s", request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s expects %d dimensions",
                 request->name, need_dims);
        return BM_ERR_ARG;
    }

    dsp_vs_state *st = (dsp_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->is_gpu_case = (which != DSP_VS_CPU_BIQUAD);
    st->corrupt = request->corrupt;
    st->tick_ns = bm_clock_tick_ns(BM_CLOCK_COUNTER);
    st->gcd_workers = 10u;

    double tol = 5e-5;
    const float *x_for_ref = NULL;
    const float *param_for_ref = NULL;

    @autoreleasepool {
        bm_status status = BM_OK;
        if (st->is_gpu_case) {
            status = open_dsp_metal(message, message_size);
            if (status != BM_OK) {
                dsp_vs_release(st);
                return status;
            }
        }

        if (which == DSP_VS_CPU_BIQUAD || which == DSP_VS_GPU_BIQUAD) {
            tol = 5e-4;
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t L = (uint32_t)request->dims[1];
            const uint32_t S = (uint32_t)request->dims[2];
            st->bq_desc =
                (bm_dsp_biquad_desc){BM_DSP_F32, B, L, S, 0u};
            status = bm_dsp_biquad_desc_check(&st->bq_desc);
            if (status != BM_OK) {
                dsp_vs_release(st);
                snprintf(message, message_size, "invalid biquad shape");
                return status;
            }
            st->out_floats = (size_t)B * L;
            const size_t xbytes = (size_t)B * L * sizeof(float);
            const size_t cbytes = (size_t)S * 5u * sizeof(float);

            double *cd = malloc((size_t)S * 5u * sizeof(double));
            double *cd_m = malloc((size_t)B * S * 5u * sizeof(double));
            st->vdsp_x = malloc(xbytes);
            st->vdsp_y = calloc((size_t)B * L, sizeof(float));
            st->vdsp_delay = calloc((size_t)B * (2u * S + 2u), sizeof(float));
            st->bqm_in = malloc(B * sizeof(const float *));
            st->bqm_out = malloc(B * sizeof(float *));
            if (!cd || !cd_m || !st->vdsp_x || !st->vdsp_y || !st->vdsp_delay ||
                !st->bqm_in || !st->bqm_out) {
                free(cd);
                free(cd_m);
                dsp_vs_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_signal(st->vdsp_x, (size_t)B * L, 0xD101ull, 1.0f);
            float *cf = malloc(cbytes);
            if (cf == NULL) {
                free(cd);
                free(cd_m);
                dsp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            fill_biquads(cf, cd, S);
            // vDSP_biquadm layout: [section][channel][5]
            for (uint32_t s = 0u; s < S; s++) {
                for (uint32_t b = 0u; b < B; b++) {
                    memcpy(cd_m + ((size_t)s * B + b) * 5u, cd + (size_t)s * 5u,
                           5u * sizeof(double));
                }
            }
            for (uint32_t b = 0u; b < B; b++) {
                st->bqm_in[b] = st->vdsp_x + (size_t)b * L;
                st->bqm_out[b] = st->vdsp_y + (size_t)b * L;
            }
            st->vdsp_bq = vDSP_biquad_CreateSetup(cd, S);
            st->vdsp_bqm = vDSP_biquadm_CreateSetup(cd_m, S, B);
            free(cd);
            free(cd_m);
            if (st->vdsp_bq == NULL || st->vdsp_bqm == NULL) {
                free(cf);
                dsp_vs_release(st);
                snprintf(message, message_size, "vDSP_biquad setup failed");
                return BM_ERR_ARG;
            }

            if (which == DSP_VS_CPU_BIQUAD) {
                st->cpu_x_ours = malloc(xbytes);
                st->cpu_c_ours = cf;
                st->cpu_y_ours = calloc((size_t)B * L, sizeof(float));
                if (!st->cpu_x_ours || !st->cpu_y_ours) {
                    dsp_vs_release(st);
                    return BM_ERR_MEMORY;
                }
                memcpy(st->cpu_x_ours, st->vdsp_x, xbytes);
                x_for_ref = st->cpu_x_ours;
                param_for_ref = st->cpu_c_ours;
                st->calls = ((uint64_t)B * L < 131072ull) ? 4u : 1u;
            } else {
                st->gpu_x[VS_OURS] = [g_dsp_dev
                    newBufferWithLength:xbytes
                                options:MTLResourceStorageModeShared];
                st->gpu_param[VS_OURS] = [g_dsp_dev
                    newBufferWithLength:cbytes
                                options:MTLResourceStorageModeShared];
                st->gpu_out[VS_OURS] = [g_dsp_dev
                    newBufferWithLength:xbytes
                                options:MTLResourceStorageModeShared];
                if (!st->gpu_x[VS_OURS] || !st->gpu_param[VS_OURS] ||
                    !st->gpu_out[VS_OURS]) {
                    free(cf);
                    dsp_vs_release(st);
                    return BM_ERR_MEMORY;
                }
                memcpy(st->gpu_x[VS_OURS].contents, st->vdsp_x, xbytes);
                memcpy(st->gpu_param[VS_OURS].contents, cf, cbytes);
                free(cf);
                x_for_ref = (const float *)st->gpu_x[VS_OURS].contents;
                param_for_ref = (const float *)st->gpu_param[VS_OURS].contents;
                status = bm_gpu_dsp_create((__bridge void *)g_dsp_dev,
                                           (__bridge void *)g_dsp_queue,
                                           BM_DSP_GPU, &st->gpu_eng, message,
                                           message_size);
                if (status != BM_OK) {
                    dsp_vs_release(st);
                    return status;
                }
                st->calls = 1u;
            }

            st->cands[st->cand_count] = CAND_VDSP_BIQUAD;
            st->cand_names[st->cand_count++] = "vDSP_biquad";
            st->cands[st->cand_count] = CAND_VDSP_BIQUADM;
            st->cand_names[st->cand_count++] = "vDSP_biquadm";
            if (B > 1u) {
                st->cands[st->cand_count] = CAND_VDSP_BIQUAD_GCD;
                st->cand_names[st->cand_count++] = "vDSP_bq.gcd";
            }
            pair->bytes = (double)(2u * xbytes + cbytes);
            pair->flops = 9.0 * (double)B * (double)L * (double)S;
        } else if (which == DSP_VS_GPU_FIR) {
            tol = 5e-5;
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t L = (uint32_t)request->dims[1];
            const uint32_t K = (uint32_t)request->dims[2];
            st->fir_desc = (bm_dsp_fir_desc){BM_DSP_F32, BM_DSP_CONV_CAUSAL, B,
                                             L,          K,                  0u};
            status = bm_dsp_fir_desc_check(&st->fir_desc);
            if (status != BM_OK) {
                dsp_vs_release(st);
                snprintf(message, message_size, "invalid fir shape");
                return status;
            }
            st->out_floats = (size_t)B * L;
            const size_t xbytes = (size_t)B * L * sizeof(float);
            const size_t hbytes = (size_t)K * sizeof(float);

            for (int side = 0; side < 2; side++) {
                st->gpu_x[side] = [g_dsp_dev
                    newBufferWithLength:xbytes
                                options:MTLResourceStorageModeShared];
                st->gpu_param[side] = [g_dsp_dev
                    newBufferWithLength:hbytes
                                options:MTLResourceStorageModeShared];
                st->gpu_out[side] = [g_dsp_dev
                    newBufferWithLength:xbytes
                                options:MTLResourceStorageModeShared];
                if (!st->gpu_x[side] || !st->gpu_param[side] ||
                    !st->gpu_out[side]) {
                    dsp_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            fill_signal((float *)st->gpu_x[VS_OURS].contents, (size_t)B * L,
                        0xD202ull, 1.0f);
            fill_signal((float *)st->gpu_param[VS_OURS].contents, K, 0xD203ull,
                        0.2f);
            memcpy(st->gpu_x[VS_BASE].contents, st->gpu_x[VS_OURS].contents,
                   xbytes);
            memcpy(st->gpu_param[VS_BASE].contents,
                   st->gpu_param[VS_OURS].contents, hbytes);
            x_for_ref = (const float *)st->gpu_x[VS_OURS].contents;
            param_for_ref = (const float *)st->gpu_param[VS_OURS].contents;

            // Pre-padded x_pad[B, L + K - 1] (K-1 leading zeros, zero layout tax!)
            const size_t xp_stride = (size_t)L + K - 1u;
            st->vdsp_x = calloc((size_t)B * xp_stride, sizeof(float));
            st->vdsp_h_rev = malloc(hbytes);
            st->vdsp_y = calloc((size_t)B * L, sizeof(float));
            if (!st->vdsp_x || !st->vdsp_h_rev || !st->vdsp_y) {
                dsp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                memcpy(st->vdsp_x + (size_t)b * xp_stride + (K - 1u),
                       x_for_ref + (size_t)b * L, (size_t)L * sizeof(float));
            }
            for (uint32_t k = 0u; k < K; k++) {
                st->vdsp_h_rev[k] = param_for_ref[K - 1u - k];
            }

            // Precompute vDSP_fft_zrip overlap-save setup & H(f) outside timing
            uint32_t n_fft =
                next_pow2_u32(K <= 32768u ? (K * 4u) : (K * 2u));
            if (n_fft < 1024u) {
                n_fft = 1024u;
            }
            if (n_fft > 131072u) {
                n_fft = 131072u;
            }
            const uint32_t M = n_fft >> 1;
            const uint32_t lg = (uint32_t)__builtin_ctz(n_fft);
            st->ols_nfft = n_fft;
            st->ols_hop = n_fft - (K - 1u);
            st->ols_nblks = (L + st->ols_hop - 1u) / st->ols_hop;
            st->vdsp_fft = vDSP_create_fftsetup(lg, kFFTRadix2);
            st->ols_hr = calloc(M, sizeof(float));
            st->ols_hi = calloc(M, sizeof(float));
            st->ols_wrk_r = calloc((size_t)st->gcd_workers * M, sizeof(float));
            st->ols_wrk_i = calloc((size_t)st->gcd_workers * M, sizeof(float));
            if (!st->vdsp_fft || !st->ols_hr || !st->ols_hi || !st->ols_wrk_r ||
                !st->ols_wrk_i) {
                dsp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *hpad = calloc(n_fft, sizeof(float));
            if (!hpad) {
                dsp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            memcpy(hpad, param_for_ref, hbytes);
            DSPSplitComplex sh = {st->ols_hr, st->ols_hi};
            vDSP_ctoz((const DSPComplex *)hpad, 2, &sh, 1, M);
            vDSP_fft_zrip(st->vdsp_fft, &sh, 1, lg, kFFTDirection_Forward);
            // Scale by 0.5 so forward_x(2x) * H(1x) * inv(N) * (0.5/N) = 1.0!
            const float half = 0.5f;
            vDSP_vsmul(st->ols_hr, 1, &half, st->ols_hr, 1, M);
            vDSP_vsmul(st->ols_hi, 1, &half, st->ols_hi, 1, M);
            free(hpad);

            status = bm_gpu_dsp_create((__bridge void *)g_dsp_dev,
                                       (__bridge void *)g_dsp_queue, BM_DSP_GPU,
                                       &st->gpu_eng, message, message_size);
            if (status == BM_OK) {
                status = build_fir_mpsgraph(st, param_for_ref);
            }
            if (status != BM_OK) {
                dsp_vs_release(st);
                return status;
            }
            st->calls = 1u;
            st->cands[st->cand_count] = CAND_VDSP_CONV;
            st->cand_names[st->cand_count++] = "vDSP_conv";
            st->cands[st->cand_count] = CAND_VDSP_CONV_GCD;
            st->cand_names[st->cand_count++] = "vDSP_conv.gcd";
            st->cands[st->cand_count] = CAND_VDSP_OLS_GCD;
            st->cand_names[st->cand_count++] = "vDSP_ols.gcd";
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
            pair->bytes = (double)(2u * xbytes + hbytes);
            pair->flops = 2.0 * (double)B * (double)L * (double)K;
        } else {
            // STFT or Log-Mel (GPU / HETERO)
            tol = 5e-5;
            const int is_mel = (which != DSP_VS_GPU_STFT);
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t L = (uint32_t)request->dims[1];
            const uint32_t N = (uint32_t)request->dims[2];
            const uint32_t d3 = (uint32_t)request->dims[3];
            const uint32_t hop = is_mel ? 160u : d3;
            const uint32_t wl = (is_mel && N == 512u) ? 400u : N;
            bm_dsp_stft_desc sd = {B,   L,   N,
                                   hop, wl,  BM_DSP_WIN_HANN,
                                   BM_DSP_PAD_REFLECT};
            if (!is_mel) {
                st->stft_desc = sd;
                status = bm_dsp_stft_desc_check(&st->stft_desc);
            } else {
                st->mel_desc = (bm_dsp_logmel_desc){sd, d3, 1e-10f,
                                                    BM_DSP_LOGMEL_LN};
                status = bm_dsp_logmel_desc_check(&st->mel_desc);
            }
            if (status != BM_OK) {
                dsp_vs_release(st);
                snprintf(message, message_size, "invalid stft/logmel shape");
                return status;
            }
            const uint32_t nf = bm_dsp_stft_num_frames(&sd);
            const uint32_t K = (N >> 1) + 1u;
            const uint32_t tot_f = B * nf;
            st->n_frames = nf;
            st->k_bins = K;
            const size_t xbytes = (size_t)B * L * sizeof(float);
            const size_t out_bytes =
                is_mel ? ((size_t)tot_f * d3 * sizeof(float))
                       : ((size_t)tot_f * K * sizeof(bm_cfloat));
            st->out_floats = out_bytes / sizeof(float);

            for (int side = 0; side < 2; side++) {
                st->gpu_x[side] = [g_dsp_dev
                    newBufferWithLength:xbytes
                                options:MTLResourceStorageModeShared];
                st->gpu_out[side] = [g_dsp_dev
                    newBufferWithLength:out_bytes
                                options:MTLResourceStorageModeShared];
                if (!st->gpu_x[side] || !st->gpu_out[side]) {
                    dsp_vs_release(st);
                    return BM_ERR_MEMORY;
                }
                if (is_mel) {
                    st->gpu_param[side] = [g_dsp_dev
                        newBufferWithLength:(size_t)d3 * K * sizeof(float)
                                    options:MTLResourceStorageModeShared];
                    if (!st->gpu_param[side]) {
                        dsp_vs_release(st);
                        return BM_ERR_MEMORY;
                    }
                }
            }
            fill_signal((float *)st->gpu_x[VS_OURS].contents, (size_t)B * L,
                        0xD303ull, 1.0f);
            memcpy(st->gpu_x[VS_BASE].contents, st->gpu_x[VS_OURS].contents,
                   xbytes);
            x_for_ref = (const float *)st->gpu_x[VS_OURS].contents;
            if (is_mel) {
                fill_pos((float *)st->gpu_param[VS_OURS].contents,
                         (size_t)d3 * K, 0xD304ull, 0.2f);
                memcpy(st->gpu_param[VS_BASE].contents,
                       st->gpu_param[VS_OURS].contents,
                       (size_t)d3 * K * sizeof(float));
                param_for_ref = (const float *)st->gpu_param[VS_OURS].contents;
            }

            // Pre-build reflect-padded x_pad[B, L + N] & Hann window (zero layout tax!)
            const uint32_t L_pad = L + N;
            const int64_t half_n = (int64_t)(N >> 1);
            st->vdsp_x = malloc((size_t)B * L_pad * sizeof(float));
            st->vdsp_win = calloc(N, sizeof(float));
            const uint32_t lg = (uint32_t)__builtin_ctz(N);
            st->vdsp_fft = vDSP_create_fftsetup(lg, kFFTRadix2);
            st->ols_wrk_r = calloc((size_t)st->gcd_workers * N, sizeof(float));
            st->ols_wrk_i = calloc((size_t)st->gcd_workers * N, sizeof(float));
            if (!st->vdsp_x || !st->vdsp_win || !st->vdsp_fft ||
                !st->ols_wrk_r || !st->ols_wrk_i) {
                dsp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            const uint32_t wpad = (N - wl) >> 1;
            for (uint32_t i = 0u; i < wl; i++) {
                st->vdsp_win[wpad + i] =
                    (float)(0.5 -
                            0.5 * cos(2.0 * DSP_VS_PI * (double)i / (double)wl));
            }
            for (uint32_t b = 0u; b < B; b++) {
                const float *xb = x_for_ref + (size_t)b * L;
                float *xp = st->vdsp_x + (size_t)b * L_pad;
                for (uint32_t i = 0u; i < L_pad; i++) {
                    int64_t idx = (int64_t)i - half_n;
                    xp[i] = (idx >= 0 && idx < (int64_t)L)
                                ? xb[idx]
                                : xb[reflect_idx(idx, (int64_t)L)];
                }
            }
            if (!is_mel) {
                st->vdsp_re = calloc((size_t)tot_f * K, sizeof(float));
                st->vdsp_im = calloc((size_t)tot_f * K, sizeof(float));
                if (!st->vdsp_re || !st->vdsp_im) {
                    dsp_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            } else {
                st->vdsp_pwr = calloc((size_t)tot_f * K, sizeof(float));
                st->vdsp_mel_t = malloc((size_t)d3 * K * sizeof(float));
                st->vdsp_y = calloc((size_t)tot_f * d3, sizeof(float));
                if (!st->vdsp_pwr || !st->vdsp_mel_t || !st->vdsp_y) {
                    dsp_vs_release(st);
                    return BM_ERR_MEMORY;
                }
                memcpy(st->vdsp_mel_t, param_for_ref,
                       (size_t)d3 * K * sizeof(float));
            }

            const bm_dsp_mode eng_mode =
                (which == DSP_VS_HETERO_LOGMEL) ? BM_DSP_HETERO : BM_DSP_GPU;
            status = bm_gpu_dsp_create((__bridge void *)g_dsp_dev,
                                       (__bridge void *)g_dsp_queue, eng_mode,
                                       &st->gpu_eng, message, message_size);
            if (status == BM_OK) {
                status = build_stft_logmel_mpsgraph(st, is_mel, param_for_ref);
            }
            if (status != BM_OK) {
                dsp_vs_release(st);
                return status;
            }
            st->calls = 1u;
            st->cands[st->cand_count] =
                is_mel ? CAND_VDSP_LOGMEL_GCD : CAND_VDSP_STFT_GCD;
            st->cand_names[st->cand_count++] =
                is_mel ? "vDSP+sgemm" : "vDSP_stft";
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
            pair->bytes = (double)(xbytes + out_bytes +
                                   (is_mel ? (size_t)d3 * K * sizeof(float) : 0u));
            pair->flops =
                (double)tot_f *
                (2.5 * (double)N * log2((double)N) + (double)N +
                 (is_mel ? (2.0 * (double)K * (double)d3) : 0.0));
        }

        pair->calls = st->calls;

        // Compute exact 100%-element pure-double reference ONCE
        double *ref = compute_dsp_ref(st, x_for_ref, param_for_ref);
        if (ref == NULL) {
            dsp_vs_release(st);
            snprintf(message, message_size,
                     "double reference allocation failed");
            return BM_ERR_MEMORY;
        }

        // Verify & trial ALL Apple base candidates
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
                memset(st->gpu_out[VS_BASE].contents, 0,
                       st->out_floats * sizeof(float));
            } else if (st->which == DSP_VS_GPU_STFT) {
                memset(st->vdsp_re, 0, (st->out_floats / 2u) * sizeof(float));
                memset(st->vdsp_im, 0, (st->out_floats / 2u) * sizeof(float));
            } else {
                memset(st->vdsp_y, 0, st->out_floats * sizeof(float));
            }
            status = run_base_once(st, ci, 0);
            if (status == BM_OK) {
                check_base_output(st, ci, ref, tol, &cpass, ctxt, sizeof ctxt);
            }
            double ns = INFINITY;
            if (status == BM_OK && cpass) {
                status = trial_base_cand(st, ci, 0, &ns);
                if (status != BM_OK) {
                    free(ref);
                    dsp_vs_release(st);
                    snprintf(message, message_size, "%s: %s trial failed",
                             request->name, st->cand_names[ci]);
                    return status;
                }
            }
            const double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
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

        // Symmetric MTLSharedEvent .ev trial on winning Apple GPU candidate
        st->base_idx = best_ci;
        st->base_use_event = 0;
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            double ev_ns = INFINITY;
            status = trial_base_cand(st, best_gpu_ci, 1, &ev_ns);
            if (status == BM_OK) {
                if (used < sizeof pair->trials) {
                    used += (size_t)snprintf(pair->trials + used,
                                             sizeof pair->trials - used,
                                             " %s.ev=%.4g",
                                             st->cand_names[best_gpu_ci],
                                             ev_ns);
                }
                const double ev_sh = shown_4g(ev_ns);
                if (ev_sh < best_shown) {
                    best_shown = ev_sh;
                    st->base_idx = best_gpu_ci;
                    st->base_use_event = 1;
                }
            }
        }

        // Final verified run of winning Apple base candidate
        if (is_mpsg_cand(st->cands[st->base_idx])) {
            memset(st->gpu_out[VS_BASE].contents, 0,
                   st->out_floats * sizeof(float));
        } else if (st->which == DSP_VS_GPU_STFT) {
            memset(st->vdsp_re, 0, (st->out_floats / 2u) * sizeof(float));
            memset(st->vdsp_im, 0, (st->out_floats / 2u) * sizeof(float));
        } else {
            memset(st->vdsp_y, 0, st->out_floats * sizeof(float));
        }
        status = run_base_once(st, st->base_idx, st->base_use_event);
        if (status != BM_OK) {
            free(ref);
            dsp_vs_release(st);
            return status;
        }
        check_base_output(st, st->base_idx, ref, tol, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Trial ours wait mode (or adaptive calibrate HETERO) and verify 100%
        if (!st->is_gpu_case) {
            memset(st->cpu_y_ours, 0, st->out_floats * sizeof(float));
            status = run_ours_once(st, 0);
            if (status != BM_OK) {
                free(ref);
                dsp_vs_release(st);
                return status;
            }
        } else {
            if (which == DSP_VS_HETERO_LOGMEL) {
                st->ours_use_event = 1;
                for (int w = 0; w < 4; w++) {
                    status = run_ours_once(st, 1);
                    if (status != BM_OK) {
                        free(ref);
                        dsp_vs_release(st);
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
                    dsp_vs_release(st);
                    return status;
                }
                st->ours_use_event = (w_ev <= w_wait) ? 1 : 0;
            }
            memset(st->gpu_out[VS_OURS].contents, 0,
                   st->out_floats * sizeof(float));
            status = run_ours_once(st, st->ours_use_event);
            if (status != BM_OK) {
                free(ref);
                dsp_vs_release(st);
                return status;
            }
        }
        check_ours_output(st, ref, tol, &pair->check_pass[VS_OURS],
                          pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // --corrupt ours / --corrupt base fault-injection verification
        if (st->corrupt == VS_OURS) {
            if (!st->is_gpu_case) {
                st->cpu_y_ours[0] = NAN;
            } else {
                ((float *)st->gpu_out[VS_OURS].contents)[0] = NAN;
            }
            check_ours_output(st, ref, tol, &pair->check_pass[VS_OURS],
                              pair->check[VS_OURS],
                              sizeof pair->check[VS_OURS]);
        } else if (st->corrupt == VS_BASE) {
            if (is_mpsg_cand(st->cands[st->base_idx])) {
                ((float *)st->gpu_out[VS_BASE].contents)[0] = NAN;
            } else if (st->which == DSP_VS_GPU_STFT) {
                st->vdsp_re[0] = NAN;
            } else {
                st->vdsp_y[0] = NAN;
            }
            check_base_output(st, st->base_idx, ref, tol,
                              &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                              sizeof pair->check[VS_BASE]);
        }

        free(ref);
    }

    pair->state = st;
    pair->sample = dsp_vs_sample;
    pair->release = dsp_vs_release;
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             st->cand_names[st->base_idx], st->base_use_event ? ".ev" : "");
    return BM_OK;
}
