// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/fin.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define FIN_VS_TRIAL_SAMPLES 5
#define FIN_VS_TRIAL_WARM_NS 10000000ull
#define FIN_VS_SPIN_TIMEOUT_NS 60000000000ull
#define FIN_VS_GCD_PARTS 10u
#define FIN_VS_TILE 8192u
// Strict per-case memory cap safely within 24 GiB unified memory.
#define FIN_VS_MAX_MEM_BYTES ((size_t)6u << 30)
#define FIN_VS_PI 3.14159265358979323846264338327950288
#define FIN_VS_INV_SQRT2 0.707106781186547524400844362104849039
#define FIN_VS_INV_SQRT2PI 0.398942280401432677939946059934381868

typedef enum fin_vs_case {
    FIN_VS_BSM_HETERO = 0,
    FIN_VS_IV_GPU = 1,
    FIN_VS_PDE1D_GPU = 2,
    FIN_VS_HESTON_GPU = 3,
    FIN_VS_LSM_GPU = 4,
    FIN_VS_VAR_HETERO = 5,
} fin_vs_case;

typedef enum fin_cand_kind {
    FIN_CAND_CPU_1T = 0,
    FIN_CAND_GCD_10C = 1,
    FIN_CAND_VFORCE_GCD10 = 2,
    FIN_CAND_ACCEL_GCD10 = 3,
    FIN_CAND_ACCEL_TILED = 4,
    FIN_CAND_MPSGRAPH = 5,
} fin_cand_kind;

static id<MTLDevice> g_fin_vs_dev;
static id<MTLCommandQueue> g_fin_vs_queue;
static id<MTLSharedEvent> g_fin_vs_ev;
static uint64_t g_fin_vs_sig;

static bm_status open_fin_vs_metal(char *message, size_t message_size)
{
    if (g_fin_vs_dev != nil) {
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
    g_fin_vs_dev = dev;
    g_fin_vs_queue = q;
    g_fin_vs_ev = ev;
    return BM_OK;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int add_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (b > SIZE_MAX - a) {
        return 1;
    }
    *out = a + b;
    return 0;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double rand_f64(uint64_t *s, double lo, double hi)
{
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return lo + u * (hi - lo);
}

static float rand_f32(uint64_t *s, float lo, float hi)
{
    return (float)rand_f64(s, (double)lo, (double)hi);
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

static id<MTLBuffer> new_shared_buf(size_t bytes)
{
    return [g_fin_vs_dev newBufferWithLength:bytes > 0u ? bytes : 64u
                                     options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_vs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_fin_vs_sig;
        [cb encodeSignalEvent:g_fin_vs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_fin_vs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > FIN_VS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

@interface BMVsFinCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic) fin_cand_kind kind;
@property(nonatomic) int useExec;
@property(nonatomic) int useEvent;
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *ownedBufs;
@end

@implementation BMVsFinCand
@end

typedef struct fin_vs_ref {
    double *out0;
    size_t n0;
    double *out1;
    size_t n1;
    double *out2;
    size_t n2;
} fin_vs_ref;

static void ref_free(fin_vs_ref *r)
{
    free(r->out0);
    free(r->out1);
    free(r->out2);
    memset(r, 0, sizeof *r);
}

typedef struct fin_vs_state {
    fin_vs_case which;
    int is_hetero;
    bm_gpu_fin *ctx;
    BMVsFinCand *winner;

    // Descriptors
    bm_fin_bsm_desc bsm_desc;
    bm_fin_iv_desc iv_desc;
    bm_fin_pde1d_desc pde1d_desc;
    bm_fin_heston_desc heston_desc;
    bm_fin_lsm_desc lsm_desc;
    bm_fin_var_desc var_desc;

    // Ours Metal buffers
    id<MTLBuffer> o_in0;
    id<MTLBuffer> o_in1;
    id<MTLBuffer> o_in2;
    id<MTLBuffer> o_in3;
    id<MTLBuffer> o_in4;
    id<MTLBuffer> o_in5;
    id<MTLBuffer> o_in6;
    id<MTLBuffer> o_out0;
    id<MTLBuffer> o_out1;
    id<MTLBuffer> o_out2;

    // Base Metal buffers (disjoint inputs & outputs)
    id<MTLBuffer> b_in0;
    id<MTLBuffer> b_in1;
    id<MTLBuffer> b_in2;
    id<MTLBuffer> b_in3;
    id<MTLBuffer> b_in4;
    id<MTLBuffer> b_in5;
    id<MTLBuffer> b_in6;
    id<MTLBuffer> b_out0;
    id<MTLBuffer> b_out1;
    id<MTLBuffer> b_out2;
    // Auxiliary float32 version of is_put for MPSGraph
    id<MTLBuffer> b_put_f32;
    // Preallocated CPU/Accelerate baseline scratch (zero malloc in timed loop)
    float *base_scratch;
    size_t base_scratch_floats;
    float *base_scratch2;
    size_t base_scratch2_floats;
    uint32_t *base_u32_scratch;
    size_t base_u32_count;
} fin_vs_state;

// ---------------------------------------------------------------------------
// Independent Pure-Double Parallel Reference Solvers (Outside Timing)
// ---------------------------------------------------------------------------

static inline double ref_norm_cdf_d(double x)
{
    return 0.5 * erfc(-x * FIN_VS_INV_SQRT2);
}

static inline double ref_norm_pdf_d(double x)
{
    return FIN_VS_INV_SQRT2PI * exp(-0.5 * x * x);
}

static inline void ref_bsm_one_d(double spot, double strike, double rate,
                                 double div_y, double vol, double T, int is_put,
                                 double out6[6])
{
    double sqt = sqrt(T);
    double sig_sqt = vol * sqt;
    double d1 =
        (log(spot) - log(strike) + (rate - div_y + 0.5 * vol * vol) * T) /
        sig_sqt;
    double d2 = d1 - sig_sqt;
    double dfr = exp(-rate * T);
    double dfq = exp(-div_y * T);
    double nd1 = ref_norm_cdf_d(d1);
    double nd2 = ref_norm_cdf_d(d2);
    double nmd1 = ref_norm_cdf_d(-d1);
    double nmd2 = ref_norm_cdf_d(-d2);
    double pdf = ref_norm_pdf_d(d1);
    if (!is_put) {
        out6[0] = spot * dfq * nd1 - strike * dfr * nd2;
        out6[1] = dfq * nd1;
        out6[4] = -(spot * dfq * pdf * vol) / (2.0 * sqt) -
                  rate * strike * dfr * nd2 + div_y * spot * dfq * nd1;
        out6[5] = strike * T * dfr * nd2;
    } else {
        out6[0] = strike * dfr * nmd2 - spot * dfq * nmd1;
        out6[1] = -dfq * nmd1;
        out6[4] = -(spot * dfq * pdf * vol) / (2.0 * sqt) +
                  rate * strike * dfr * nmd2 - div_y * spot * dfq * nmd1;
        out6[5] = -strike * T * dfr * nmd2;
    }
    out6[2] = (dfq * pdf) / (spot * sig_sqt);
    out6[3] = spot * dfq * pdf * sqt;
}

static inline void ref_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                     uint32_t c3, uint32_t k0, uint32_t k1,
                                     uint32_t out[4])
{
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline void ref_box_muller_4d(const uint32_t u[4], double z[4])
{
    const double sc = 1.0 / 8388608.0;
    double u0 = ((double)(u[0] >> 9) + 0.5) * sc;
    double u1 = ((double)(u[1] >> 9) + 0.5) * sc;
    double u2 = ((double)(u[2] >> 9) + 0.5) * sc;
    double u3 = ((double)(u[3] >> 9) + 0.5) * sc;
    double r0 = sqrt(-2.0 * log(u0));
    double a0 = 2.0 * FIN_VS_PI * u1;
    double r1 = sqrt(-2.0 * log(u2));
    double a1 = 2.0 * FIN_VS_PI * u3;
    z[0] = r0 * cos(a0);
    z[1] = r0 * sin(a0);
    z[2] = r1 * cos(a1);
    z[3] = r1 * sin(a1);
}

static bm_status ref_pde1d_batch_f64(const bm_fin_pde1d_desc *desc,
                                     const bm_fin_pde1d_contract *cs,
                                     double *p_out, double *d_out,
                                     double *g_out)
{
    const uint32_t B = desc->batch;
    const uint32_t n_s = desc->n_s;
    const uint32_t n_t = desc->n_t;
    __block _Atomic int ref_oom = 0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    uint32_t chunks = B < FIN_VS_GCD_PARTS ? B : FIN_VS_GCD_PARTS;
    dispatch_apply(chunks, q, ^(size_t t) {
      size_t b0 = ((size_t)B * t) / chunks;
      size_t b1 = ((size_t)B * (t + 1u)) / chunks;
      double *v = (double *)malloc((size_t)n_s * sizeof(double));
      double *pay = (double *)malloc((size_t)n_s * sizeof(double));
      double *rhs = (double *)malloc((size_t)n_s * sizeof(double));
      double *cp = (double *)malloc((size_t)n_s * sizeof(double));
      double *dp = (double *)malloc((size_t)n_s * sizeof(double));
      if (!v || !pay || !rhs || !cp || !dp) {
          atomic_store_explicit(&ref_oom, 1, memory_order_relaxed);
          free(v);
          free(pay);
          free(rhs);
          free(cp);
          free(dp);
          return;
      }
      for (size_t b = b0; b < b1; b++) {
          const bm_fin_pde1d_contract *c = &cs[b];
          double spot = c->spot, strike = c->strike, rate = c->rate,
                 qv = c->div_yield, vol = c->vol, T = c->maturity;
          uint32_t is_put = c->is_put, ex = c->exercise;
          double xs = log(spot), xk = log(strike);
          double mu = rate - qv - 0.5 * vol * vol;
          double hw = fmax(5.5 * vol * sqrt(T), 0.5);
          double x_min = (xs < xk ? xs : xk) - hw - fmax(-mu * T, 0.0);
          double x_max = (xs > xk ? xs : xk) + hw + fmax(mu * T, 0.0);
          double dx = (x_max - x_min) / (double)(n_s - 1u);
          double dt = T / (double)n_t;
          double alpha = 0.5 * vol * vol / (dx * dx);
          double beta = mu / (2.0 * dx);
          double l_lo, l_mid, l_hi;
          if (fabs(beta) <= alpha) {
              l_lo = alpha - beta;
              l_mid = -2.0 * alpha - rate;
              l_hi = alpha + beta;
          } else if (mu >= 0.0) {
              double up = mu / dx;
              l_lo = alpha;
              l_mid = -2.0 * alpha - up - rate;
              l_hi = alpha + up;
          } else {
              double dn = -mu / dx;
              l_lo = alpha + dn;
              l_mid = -2.0 * alpha - dn - rate;
              l_hi = alpha;
          }
          for (uint32_t i = 0u; i < n_s; i++) {
              double sv = exp(x_min + (double)i * dx);
              double pv = is_put ? (strike - sv) : (sv - strike);
              pay[i] = pv > 0.0 ? pv : 0.0;
              v[i] = pay[i];
          }
          double s_lo_v = exp(x_min), s_hi_v = exp(x_max);
          double tau = 0.0;
          uint32_t m = n_s - 2u;
          for (uint32_t st = 0u; st < n_t + 1u; st++) {
              double sdt = st < 2u ? (0.5 * dt) : dt;
              double th = st < 2u ? 1.0 : 0.5;
              tau += sdt;
              double b_lo =
                  is_put
                      ? (ex == BM_FIN_AMERICAN
                             ? fmax(strike - s_lo_v, 0.0)
                             : fmax(strike * exp(-rate * tau) -
                                        s_lo_v * exp(-qv * tau),
                                    0.0))
                      : 0.0;
              double b_hi =
                  !is_put
                      ? (ex == BM_FIN_AMERICAN
                             ? fmax(s_hi_v - strike, 0.0)
                             : fmax(s_hi_v * exp(-qv * tau) -
                                        strike * exp(-rate * tau),
                                    0.0))
                      : 0.0;
              double al = -th * sdt * l_lo;
              double bl = 1.0 - th * sdt * l_mid;
              double cl = -th * sdt * l_hi;
              double ar = (1.0 - th) * sdt * l_lo;
              double br = 1.0 + (1.0 - th) * sdt * l_mid;
              double cr = (1.0 - th) * sdt * l_hi;
              for (uint32_t i = 1u; i + 1u < n_s; i++) {
                  rhs[i] = ar * v[i - 1u] + br * v[i] + cr * v[i + 1u];
              }
              rhs[1u] -= al * b_lo;
              rhs[n_s - 2u] -= cl * b_hi;
              v[0] = b_lo;
              v[n_s - 1u] = b_hi;
              if (ex == BM_FIN_EUROPEAN) {
                  cp[0] = cl / bl;
                  dp[0] = rhs[1u] / bl;
                  for (uint32_t j = 1u; j < m; j++) {
                      double dn = bl - al * cp[j - 1u];
                      cp[j] = (j + 1u < m) ? (cl / dn) : 0.0;
                      dp[j] = (rhs[j + 1u] - al * dp[j - 1u]) / dn;
                  }
                  v[n_s - 2u] = dp[m - 1u];
                  for (int j = (int)m - 2; j >= 0; j--) {
                      v[j + 1] = dp[j] - cp[j] * v[j + 2];
                  }
              } else if (is_put) {
                  cp[m - 1u] = bl;
                  dp[m - 1u] = rhs[n_s - 2u];
                  for (int j = (int)m - 2; j >= 0; j--) {
                      double mult = cl / cp[j + 1];
                      cp[j] = bl - mult * al;
                      dp[j] = rhs[j + 1] - mult * dp[j + 1];
                  }
                  v[1u] = fmax(dp[0] / cp[0], pay[1u]);
                  for (uint32_t j = 1u; j < m; j++) {
                      v[j + 1u] = fmax((dp[j] - al * v[j]) / cp[j], pay[j + 1u]);
                  }
              } else {
                  cp[0] = bl;
                  dp[0] = rhs[1u];
                  for (uint32_t j = 1u; j < m; j++) {
                      double mult = al / cp[j - 1u];
                      cp[j] = bl - mult * cl;
                      dp[j] = rhs[j + 1u] - mult * dp[j - 1u];
                  }
                  v[n_s - 2u] = fmax(dp[m - 1u] / cp[m - 1u], pay[n_s - 2u]);
                  for (int j = (int)m - 2; j >= 0; j--) {
                      v[j + 1] =
                          fmax((dp[j] - cl * v[j + 2]) / cp[j], pay[j + 1]);
                  }
              }
          }
          double pos = (xs - x_min) / dx;
          int idx = (int)floor(pos);
          if (idx < 1) idx = 1;
          if (idx > (int)n_s - 3) idx = (int)n_s - 3;
          double u = pos - (double)idx;
          double y0 = v[idx - 1], y1 = v[idx], y2 = v[idx + 1], y3 = v[idx + 2];
          double w0 = -u * (u - 1.0) * (u - 2.0) / 6.0;
          double w1 = (u + 1.0) * (u - 1.0) * (u - 2.0) * 0.5;
          double w2 = -(u + 1.0) * u * (u - 2.0) * 0.5;
          double w3 = (u + 1.0) * u * (u - 1.0) / 6.0;
          double dw0 = -(3.0 * u * u - 6.0 * u + 2.0) / 6.0;
          double dw1 = (3.0 * u * u - 4.0 * u - 1.0) * 0.5;
          double dw2 = -(3.0 * u * u - 2.0 * u - 2.0) * 0.5;
          double dw3 = (3.0 * u * u - 1.0) / 6.0;
          double dv_dx = (dw0 * y0 + dw1 * y1 + dw2 * y2 + dw3 * y3) / dx;
          double d2v = (-(u - 1.0) * y0 + (3.0 * u - 2.0) * y1 -
                        (3.0 * u - 1.0) * y2 + u * y3) /
                       (dx * dx);
          p_out[b] = w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;
          d_out[b] = dv_dx / spot;
          g_out[b] = (d2v - dv_dx) / (spot * spot);
      }
      free(v);
      free(pay);
      free(rhs);
      free(cp);
      free(dp);
    });
    return atomic_load(&ref_oom) ? BM_ERR_MEMORY : BM_OK;
}

static bm_status ref_heston_batch_f64(const bm_fin_heston_desc *desc,
                                      const bm_fin_heston_contract *cs,
                                      double *p_out)
{
    const uint32_t B = desc->batch;
    const uint32_t n_s = desc->n_s;
    const uint32_t n_v = desc->n_v;
    const uint32_t n_t = desc->n_t;
    const double th_cn = desc->theta == 0.0f ? 0.5 : (double)desc->theta;
    const size_t nv_ns = (size_t)n_v * n_s;
    const size_t nmax = n_s > n_v ? n_s : n_v;
    __block _Atomic int ref_oom = 0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    uint32_t chunks = B < FIN_VS_GCD_PARTS ? B : FIN_VS_GCD_PARTS;
    dispatch_apply(chunks, q, ^(size_t t) {
      size_t b0 = ((size_t)B * t) / chunks;
      size_t b1 = ((size_t)B * (t + 1u)) / chunks;
      double *xg = (double *)malloc(n_s * sizeof(double));
      double *vg = (double *)malloc(n_v * sizeof(double));
      double *xd = (double *)calloc(6u * n_s, sizeof(double));
      double *vd = (double *)calloc(6u * n_v, sizeof(double));
      double *u = (double *)malloc(nv_ns * sizeof(double));
      double *y0 = (double *)malloc(nv_ns * sizeof(double));
      double *y1 = (double *)malloc(nv_ns * sizeof(double));
      double *y2 = (double *)malloc(nv_ns * sizeof(double));
      double *lam = (double *)malloc(nv_ns * sizeof(double));
      double *a1 = (double *)malloc(3u * nv_ns * sizeof(double));
      double *pay = (double *)malloc(n_s * sizeof(double));
      double *cp = (double *)malloc(nmax * sizeof(double));
      double *dp = (double *)malloc(nmax * sizeof(double));
      if (!xg || !vg || !xd || !vd || !u || !y0 || !y1 || !y2 || !lam || !a1 ||
          !pay || !cp || !dp) {
          atomic_store_explicit(&ref_oom, 1, memory_order_relaxed);
          free(xg); free(vg); free(xd); free(vd); free(u); free(y0);
          free(y1); free(y2); free(lam); free(a1); free(pay); free(cp); free(dp);
          return;
      }
      double *xd1l = xd, *xd1m = xd + n_s, *xd1r = xd + 2u * n_s,
             *xd2l = xd + 3u * n_s, *xd2m = xd + 4u * n_s,
             *xd2r = xd + 5u * n_s;
      double *vd1l = vd, *vd1m = vd + n_v, *vd1r = vd + 2u * n_v,
             *va = vd + 3u * n_v, *vb = vd + 4u * n_v, *vc = vd + 5u * n_v;
      double *a1a = a1, *a1b = a1 + nv_ns, *a1c = a1 + 2u * nv_ns;
      for (size_t b = b0; b < b1; b++) {
          const bm_fin_heston_contract *c = &cs[b];
          double spot = c->spot, strike = c->strike, r = c->rate,
                 qv = c->div_yield, v0 = c->v0, kappa = c->kappa, eta = c->eta,
                 sig_v = c->sigma_v, rho = c->rho, T = c->maturity;
          uint32_t is_put = c->is_put, ex = c->exercise;
          double x_s0 = log(spot), x_c = log(strike);
          double sig_rt = sqrt(fmax(v0, eta) * T);
          double w = c->s_span > 0.0f
                         ? (double)c->s_span
                         : fmax(4.5 * sig_rt + 1.5 * sig_v * sqrt(T), 2.5);
          double x_min = fmin(x_s0, x_c) - w;
          double x_max = fmax(x_s0, x_c) + w;
          double c_s = fmax(0.25, 0.4 * sig_rt);
          double v_max = c->v_max > 0.0f ? (double)c->v_max
                                         : fmax(fmax(10.0 * v0, 10.0 * eta), 5.0);
          double c_v = fmax(v_max / 50.0, fmin(v0, eta));
          if (c_v < 1e-3 * v_max) c_v = 1e-3 * v_max;
          double xi_lo = asinh((x_min - x_c) / c_s), xi_hi = asinh((x_max - x_c) / c_s);
          for (uint32_t i = 0u; i < n_s; i++) {
              xg[i] = x_c + c_s * sinh(xi_lo + ((double)i / (double)(n_s - 1u)) *
                                                   (xi_hi - xi_lo));
          }
          double eta_hi = asinh(v_max / c_v);
          for (uint32_t j = 0u; j < n_v; j++) {
              vg[j] = (j == 0u) ? 0.0
                                : (c_v * sinh(((double)j / (double)(n_v - 1u)) * eta_hi));
          }
          memset(xd, 0, 6u * n_s * sizeof(double));
          memset(vd, 0, 6u * n_v * sizeof(double));
          memset(lam, 0, nv_ns * sizeof(double));
          for (uint32_t i = 1u; i + 1u < n_s; i++) {
              double hm = xg[i] - xg[i - 1u], hp = xg[i + 1u] - xg[i], hs = hm + hp;
              xd1l[i] = -hp / (hm * hs);
              xd1m[i] = (hp - hm) / (hm * hp);
              xd1r[i] = hm / (hp * hs);
              xd2l[i] = 2.0 / (hm * hs);
              xd2m[i] = -2.0 / (hm * hp);
              xd2r[i] = 2.0 / (hp * hs);
          }
          {
              double dv0 = vg[1] - vg[0], dr0 = kappa * eta;
              va[0] = 0.0; vb[0] = -dr0 / dv0 - 0.5 * r; vc[0] = dr0 / dv0;
              vd1l[0] = 0.0; vd1m[0] = -1.0 / dv0; vd1r[0] = 1.0 / dv0;
          }
          for (uint32_t j = 1u; j + 1u < n_v; j++) {
              double hm = vg[j] - vg[j - 1u], hp = vg[j + 1u] - vg[j], hs = hm + hp;
              double d1l = -hp / (hm * hs), d1m = (hp - hm) / (hm * hp),
                     d1r = hm / (hp * hs);
              double d2l = 2.0 / (hm * hs), d2m = -2.0 / (hm * hp),
                     d2r = 2.0 / (hp * hs);
              vd1l[j] = d1l; vd1m[j] = d1m; vd1r[j] = d1r;
              double diff = 0.5 * sig_v * sig_v * vg[j];
              double dr = kappa * (eta - vg[j]);
              double al = diff * d2l + dr * d1l, ar = diff * d2r + dr * d1r;
              if (al >= 0.0 && ar >= 0.0) {
                  va[j] = al; vb[j] = diff * d2m + dr * d1m - 0.5 * r; vc[j] = ar;
              } else if (dr >= 0.0) {
                  va[j] = diff * d2l; vb[j] = diff * d2m - dr / hp - 0.5 * r;
                  vc[j] = diff * d2r + dr / hp;
              } else {
                  va[j] = diff * d2l - dr / hm;
                  vb[j] = diff * d2m + dr / hm - 0.5 * r; vc[j] = diff * d2r;
              }
          }
          va[n_v - 1u] = 0.0; vb[n_v - 1u] = -0.5 * r; vc[n_v - 1u] = 0.0;
          for (uint32_t i = 0u; i < n_s; i++) {
              double sv = exp(xg[i]);
              double pv = is_put ? (strike - sv) : (sv - strike);
              pay[i] = pv > 0.0 ? pv : 0.0;
          }
          for (uint32_t j = 0u; j < n_v; j++) {
              double vj = vg[j], diff_x = 0.5 * vj, dr_x = r - qv - 0.5 * vj;
              for (uint32_t i = 0u; i < n_s; i++) {
                  size_t idx = (size_t)j * n_s + i;
                  u[idx] = pay[i];
                  if (i == 0u || i == n_s - 1u) {
                      a1a[idx] = a1b[idx] = a1c[idx] = 0.0;
                  } else {
                      double al = diff_x * xd2l[i] + dr_x * xd1l[i];
                      double ar = diff_x * xd2r[i] + dr_x * xd1r[i];
                      double am = diff_x * xd2m[i] + dr_x * xd1m[i] - 0.5 * r;
                      if (al < 0.0 || ar < 0.0) {
                          double hm = xg[i] - xg[i - 1u], hp = xg[i + 1u] - xg[i];
                          if (dr_x >= 0.0) {
                              al = diff_x * xd2l[i];
                              am = diff_x * xd2m[i] - dr_x / hp - 0.5 * r;
                              ar = diff_x * xd2r[i] + dr_x / hp;
                          } else {
                              al = diff_x * xd2l[i] - dr_x / hm;
                              am = diff_x * xd2m[i] + dr_x / hm - 0.5 * r;
                              ar = diff_x * xd2r[i];
                          }
                      }
                      a1a[idx] = al; a1b[idx] = am; a1c[idx] = ar;
                  }
              }
          }
          double s_lo_v = exp(xg[0]), s_hi_v = exp(xg[n_s - 1u]);
          double dt = T / (double)n_t, tau = 0.0;
          for (uint32_t st = 0u; st < n_t + 1u; st++) {
              double sdt = st < 2u ? (0.5 * dt) : dt;
              double th = st < 2u ? 1.0 : th_cn;
              tau += sdt;
              double b_lo = 0.0, b_hi = 0.0;
              if (is_put) {
                  double a = fmax(strike * exp(-r * tau) - s_lo_v * exp(-qv * tau), 0.0);
                  if (ex == BM_FIN_AMERICAN) a = fmax(a, fmax(strike - s_lo_v, 0.0));
                  b_lo = a;
              } else {
                  double a = fmax(s_hi_v * exp(-qv * tau) - strike * exp(-r * tau), 0.0);
                  if (ex == BM_FIN_AMERICAN) a = fmax(a, fmax(s_hi_v - strike, 0.0));
                  b_hi = a;
              }
              for (uint32_t j = 0u; j < n_v; j++) {
                  for (uint32_t i = 0u; i < n_s; i++) {
                      size_t idx = (size_t)j * n_s + i;
                      if (i == 0u) { y0[idx] = b_lo; continue; }
                      if (i == n_s - 1u) { y0[idx] = b_hi; continue; }
                      double a1u = a1a[idx] * u[idx - 1u] + a1b[idx] * u[idx] +
                                   a1c[idx] * u[idx + 1u];
                      double a2u = vb[j] * u[idx];
                      if (j > 0u) a2u += va[j] * u[idx - n_s];
                      if (j + 1u < n_v) a2u += vc[j] * u[idx + n_s];
                      double a0u = 0.0;
                      if (j > 0u && j + 1u < n_v) {
                          double dxm = xd1l[i] * u[idx - n_s - 1u] +
                                       xd1m[i] * u[idx - n_s] +
                                       xd1r[i] * u[idx - n_s + 1u];
                          double dx0 = xd1l[i] * u[idx - 1u] + xd1m[i] * u[idx] +
                                       xd1r[i] * u[idx + 1u];
                          double dxp = xd1l[i] * u[idx + n_s - 1u] +
                                       xd1m[i] * u[idx + n_s] +
                                       xd1r[i] * u[idx + n_s + 1u];
                          a0u = rho * sig_v * vg[j] *
                                (vd1l[j] * dxm + vd1m[j] * dx0 + vd1r[j] * dxp);
                      }
                      double val = u[idx] + sdt * (a0u + a1u + a2u);
                      if (ex == BM_FIN_AMERICAN) val += sdt * lam[idx];
                      y0[idx] = val;
                  }
              }
              for (int pass = 0; pass < 2; pass++) {
                  if (pass == 1) {
                      for (uint32_t j = 1u; j + 1u < n_v; j++) {
                          for (uint32_t i = 1u; i + 1u < n_s; i++) {
                              size_t idx = (size_t)j * n_s + i;
                              double dm = xd1l[i] * (y2[idx - n_s - 1u] - u[idx - n_s - 1u]) +
                                          xd1m[i] * (y2[idx - n_s] - u[idx - n_s]) +
                                          xd1r[i] * (y2[idx - n_s + 1u] - u[idx - n_s + 1u]);
                              double d0 = xd1l[i] * (y2[idx - 1u] - u[idx - 1u]) +
                                          xd1m[i] * (y2[idx] - u[idx]) +
                                          xd1r[i] * (y2[idx + 1u] - u[idx + 1u]);
                              double dpp = xd1l[i] * (y2[idx + n_s - 1u] - u[idx + n_s - 1u]) +
                                           xd1m[i] * (y2[idx + n_s] - u[idx + n_s]) +
                                           xd1r[i] * (y2[idx + n_s + 1u] - u[idx + n_s + 1u]);
                              y0[idx] += 0.5 * sdt * rho * sig_v * vg[j] *
                                         (vd1l[j] * dm + vd1m[j] * d0 + vd1r[j] * dpp);
                          }
                      }
                  }
                  for (uint32_t j = 0u; j < n_v; j++) {
                      y1[(size_t)j * n_s] = b_lo;
                      y1[(size_t)j * n_s + n_s - 1u] = b_hi;
                      uint32_t m = n_s - 2u;
                      for (uint32_t k = 0u; k < m; k++) {
                          size_t idx = (size_t)j * n_s + k + 1u;
                          double al = -th * sdt * a1a[idx],
                                 bl = 1.0 - th * sdt * a1b[idx],
                                 cl = -th * sdt * a1c[idx];
                          double a1u = a1a[idx] * u[idx - 1u] + a1b[idx] * u[idx] +
                                       a1c[idx] * u[idx + 1u];
                          double rhs = y0[idx] - th * sdt * a1u;
                          if (k == 0u) rhs -= al * b_lo;
                          if (k + 1u == m) rhs -= cl * b_hi;
                          if (k == 0u) { cp[0] = cl / bl; dp[0] = rhs / bl; }
                          else {
                              double dn = bl - al * cp[k - 1u];
                              cp[k] = (k + 1u < m) ? (cl / dn) : 0.0;
                              dp[k] = (rhs - al * dp[k - 1u]) / dn;
                          }
                      }
                      y1[(size_t)j * n_s + n_s - 2u] = dp[m - 1u];
                      for (int k = (int)m - 2; k >= 0; k--) {
                          y1[(size_t)j * n_s + (uint32_t)k + 1u] =
                              dp[k] - cp[k] * y1[(size_t)j * n_s + (uint32_t)k + 2u];
                      }
                  }
                  double *dst = pass == 0 ? y2 : u;
                  for (uint32_t i = 0u; i < n_s; i++) {
                      if (i == 0u || i == n_s - 1u) {
                          for (uint32_t j = 0u; j < n_v; j++) {
                              dst[(size_t)j * n_s + i] = i == 0u ? b_lo : b_hi;
                          }
                          continue;
                      }
                      for (uint32_t j = 0u; j < n_v; j++) {
                          size_t idx = (size_t)j * n_s + i;
                          double al = -th * sdt * va[j], bl = 1.0 - th * sdt * vb[j],
                                 cl = -th * sdt * vc[j];
                          double a2u = vb[j] * u[idx];
                          if (j > 0u) a2u += va[j] * u[idx - n_s];
                          if (j + 1u < n_v) a2u += vc[j] * u[idx + n_s];
                          double rhs = y1[idx] - th * sdt * a2u;
                          if (j == 0u) { cp[0] = cl / bl; dp[0] = rhs / bl; }
                          else {
                              double dn = bl - al * cp[j - 1u];
                              cp[j] = (j + 1u < n_v) ? (cl / dn) : 0.0;
                              dp[j] = (rhs - al * dp[j - 1u]) / dn;
                          }
                      }
                      double vn = dp[n_v - 1u];
                      dst[(size_t)(n_v - 1u) * n_s + i] = vn;
                      for (int j = (int)n_v - 2; j >= 0; j--) {
                          vn = dp[j] - cp[j] * vn;
                          dst[(size_t)j * n_s + i] = vn;
                      }
                      if (pass == 1 && ex == BM_FIN_AMERICAN) {
                          double pi = pay[i];
                          for (uint32_t j = 0u; j < n_v; j++) {
                              size_t idx = (size_t)j * n_s + i;
                              double ut = u[idx];
                              u[idx] = fmax(ut - sdt * lam[idx], pi);
                              lam[idx] = fmax(lam[idx] + (pi - ut) / sdt, 0.0);
                          }
                      }
                  }
              }
          }
          double xs = log(spot);
          uint32_t ix = 0u, iv = 0u;
          while (ix + 2u < n_s && xg[ix + 1u] < xs) ix++;
          while (iv + 2u < n_v && vg[iv + 1u] < v0) iv++;
          double tx = (xs - xg[ix]) / (xg[ix + 1u] - xg[ix]);
          double tv = (v0 - vg[iv]) / (vg[iv + 1u] - vg[iv]);
          p_out[b] = (1.0 - tx) * (1.0 - tv) * u[(size_t)iv * n_s + ix] +
                     tx * (1.0 - tv) * u[(size_t)iv * n_s + ix + 1u] +
                     (1.0 - tx) * tv * u[(size_t)(iv + 1u) * n_s + ix] +
                     tx * tv * u[(size_t)(iv + 1u) * n_s + ix + 1u];
      }
      free(xg); free(vg); free(xd); free(vd); free(u); free(y0);
      free(y1); free(y2); free(lam); free(a1); free(pay); free(cp); free(dp);
    });
    return atomic_load(&ref_oom) ? BM_ERR_MEMORY : BM_OK;
}

static bm_status ref_lsm_f64(const bm_fin_lsm_desc *desc, double out[4])
{
    const uint32_t np = desc->n_paths, ns = desc->n_steps;
    const uint32_t stride =
        desc->exercise_stride == 0u ? 1u : desc->exercise_stride;
    const int anti = (desc->flags & BM_FIN_LSM_ANTITHETIC) != 0u;
    const uint32_t half = anti ? (np >> 1) : np;
    const double spot = desc->spot, strike = desc->strike, r = desc->rate,
                 qv = desc->div_yield, vol = desc->vol, T = desc->maturity;
    const double dt = T / (double)ns;
    const double drift = (r - qv - 0.5 * vol * vol) * dt;
    const double diff = vol * sqrt(dt);
    const double df = exp(-r * dt);
    const uint32_t k0 = (uint32_t)(desc->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(desc->seed >> 32);

    double *S = (double *)malloc((size_t)ns * np * sizeof(double));
    double *cf = (double *)malloc((size_t)np * sizeof(double));
    uint32_t *ex_s = (uint32_t *)malloc((size_t)np * sizeof(uint32_t));
    if (!S || !cf || !ex_s) {
        free(S); free(cf); free(ex_s);
        return BM_ERR_MEMORY;
    }
    const uint32_t lsm_tag = anti ? 0x4C534D30u : 0x4C534D31u;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(FIN_VS_GCD_PARTS, q, ^(size_t t) {
      size_t p0 = ((size_t)half * t) / FIN_VS_GCD_PARTS;
      size_t p1 = ((size_t)half * (t + 1u)) / FIN_VS_GCD_PARTS;
      for (size_t pair = p0; pair < p1; pair++) {
          double sp = spot, sm = spot;
          for (uint32_t step = 0u; step < ns; step += 4u) {
              uint32_t u4[4];
              double z4[4];
              ref_philox4x32_10((uint32_t)pair, step >> 2, lsm_tag, 0u, k0,
                                k1, u4);
              ref_box_muller_4d(u4, z4);
              for (uint32_t j = 0u; j < 4u && step + j < ns; j++) {
                  sp *= exp(drift + diff * z4[j]);
                  S[(size_t)(step + j) * np + pair] = sp;
                  if (anti) {
                      sm *= exp(drift - diff * z4[j]);
                      S[(size_t)(step + j) * np + half + pair] = sm;
                  }
              }
          }
      }
    });
    for (uint32_t p = 0u; p < np; p++) {
        double st = S[(size_t)(ns - 1u) * np + p];
        double pay = desc->is_put ? (strike - st) : (st - strike);
        cf[p] = pay > 0.0 ? pay : 0.0;
        ex_s[p] = pay > 0.0 ? ns : 0u;
    }
    for (int step = (int)ns - 2; step >= 0; step--) {
        for (uint32_t p = 0u; p < np; p++) cf[p] *= df;
        uint32_t tidx = (uint32_t)(step + 1);
        if ((tidx % stride) != 0u) continue;
        double A[16] = {0.0}, B[4] = {0.0};
        uint32_t cnt = 0u;
        for (uint32_t p = 0u; p < np; p++) {
            double st = S[(size_t)step * np + p];
            double pay = desc->is_put ? (strike - st) : (st - strike);
            if (pay > 0.0) {
                double x = fmin(st / strike, 16.0);
                double ph[4] = {1.0, 1.0 - x, 1.0 - 2.0 * x + 0.5 * x * x,
                                1.0 - 3.0 * x + 1.5 * x * x - (x * x * x) / 6.0};
                double y = cf[p];
                for (int r0 = 0; r0 < 4; r0++) {
                    B[r0] += ph[r0] * y;
                    for (int c0 = 0; c0 <= r0; c0++) A[r0 * 4 + c0] += ph[r0] * ph[c0];
                }
                cnt++;
            }
        }
        if (cnt < 4u) continue;
        double reg = 1e-6 * ((A[0] + A[5] + A[10] + A[15]) * 0.25) + 1e-10;
        double L[16] = {0.0};
        int ok = 1;
        for (int i = 0; i < 4 && ok; i++) {
            for (int j = 0; j <= i; j++) {
                double s = A[i * 4 + j] + (i == j ? reg : 0.0);
                for (int k = 0; k < j; k++) s -= L[i * 4 + k] * L[j * 4 + k];
                if (i == j) {
                    if (s <= 1e-30) { ok = 0; break; }
                    L[i * 4 + j] = sqrt(s);
                } else {
                    L[i * 4 + j] = s / L[j * 4 + j];
                }
            }
        }
        if (!ok) continue;
        double yv[4], beta[4];
        for (int i = 0; i < 4; i++) {
            double s = B[i];
            for (int k = 0; k < i; k++) s -= L[i * 4 + k] * yv[k];
            yv[i] = s / L[i * 4 + i];
        }
        for (int i = 3; i >= 0; i--) {
            double s = yv[i];
            for (int k = i + 1; k < 4; k++) s -= L[k * 4 + i] * beta[k];
            beta[i] = s / L[i * 4 + i];
        }
        for (uint32_t p = 0u; p < np; p++) {
            double st = S[(size_t)step * np + p];
            double pay = desc->is_put ? (strike - st) : (st - strike);
            if (pay > 0.0) {
                double x = fmin(st / strike, 16.0);
                double cont = beta[0] + beta[1] * (1.0 - x) +
                              beta[2] * (1.0 - 2.0 * x + 0.5 * x * x) +
                              beta[3] * (1.0 - 3.0 * x + 1.5 * x * x -
                                         (x * x * x) / 6.0);
                if (pay >= cont) {
                    cf[p] = pay;
                    ex_s[p] = tidx;
                }
            }
        }
    }
    double sum = 0.0, ec = 0.0, et = 0.0;
    for (uint32_t p = 0u; p < np; p++) {
        cf[p] *= df;
        sum += cf[p];
        if (ex_s[p] > 0u) { ec += 1.0; et += (double)ex_s[p] * dt; }
    }
    double mean = sum / (double)np;
    double imm = fmax(desc->is_put ? (strike - spot) : (spot - strike), 0.0);
    double se = 0.0;
    if (anti) {
        double vp = 0.0;
        for (uint32_t pair = 0u; pair < half; pair++) {
            double d = 0.5 * (cf[pair] + cf[half + pair]) - mean;
            vp += d * d;
        }
        se = sqrt(vp / ((double)half * (double)(half - 1u)));
    } else {
        double var = 0.0;
        for (uint32_t p = 0u; p < np; p++) {
            double d = cf[p] - mean;
            var += d * d;
        }
        se = sqrt(var / ((double)np * (double)(np - 1u)));
    }
    out[0] = fmax(mean, imm);
    out[1] = se;
    out[2] = ec / (double)np;
    out[3] = ec > 0.0 ? (et / ec) : 0.0;
    free(S); free(cf); free(ex_s);
    return BM_OK;
}

static bm_status ref_var_f64(const bm_fin_var_desc *desc, const float *chol_l,
                             const float *mu, const float *delta,
                             const float *gamma, const bm_fin_var_option *opts,
                             double *pnl_out, double sum_out[4])
{
    const uint32_t N = desc->n_scen, M = desc->n_assets, K = desc->n_options;
    const int anti = (desc->flags & BM_FIN_VAR_ANTITHETIC) != 0u;
    const uint32_t half = anti ? (N >> 1) : N;
    const uint32_t k0 = (uint32_t)(desc->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(desc->seed >> 32);

    double *loss = (double *)malloc((size_t)N * sizeof(double));
    if (!loss) return BM_ERR_MEMORY;
    const uint32_t var_tag = anti ? 0x56415230u : 0x56415231u;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(FIN_VS_GCD_PARTS, q, ^(size_t t) {
      size_t s0 = ((size_t)N * t) / FIN_VS_GCD_PARTS;
      size_t s1 = ((size_t)N * (t + 1u)) / FIN_VS_GCD_PARTS;
      double g[BM_FIN_VAR_MAX_ASSETS];
      double r[BM_FIN_VAR_MAX_ASSETS];
      for (size_t s = s0; s < s1; s++) {
          uint32_t bs = (anti && s >= half) ? (uint32_t)(s - half) : (uint32_t)s;
          double sgn = (anti && s >= half) ? -1.0 : 1.0;
          for (uint32_t b = 0u; b * 4u < M; b++) {
              uint32_t u4[4];
              double z4[4];
              ref_philox4x32_10(bs, b, var_tag, 0u, k0, k1, u4);
              ref_box_muller_4d(u4, z4);
              for (uint32_t j = 0u; j < 4u && b * 4u + j < M; j++) {
                  g[b * 4u + j] = sgn * z4[j];
              }
          }
          double acc = 0.0;
          for (uint32_t i = 0u; i < M; i++) {
              double zi = 0.0;
              const float *lr = chol_l + (size_t)i * M;
              for (uint32_t j = 0u; j <= i; j++) zi += (double)lr[j] * g[j];
              double ri = (mu ? (double)mu[i] : 0.0) + zi;
              r[i] = ri;
              acc += (double)delta[i] * ri;
              if (gamma) acc += 0.5 * (double)gamma[i] * ri * ri;
          }
          for (uint32_t k = 0u; k < K; k++) {
              const bm_fin_var_option *o = &opts[k];
              double ra = fmin(fmax(r[o->asset_idx], -20.0), 20.0);
              double b6[6];
              ref_bsm_one_d((double)o->spot * exp(ra), o->strike, o->rate,
                            o->div_yield, o->vol, o->maturity, (int)o->is_put,
                            b6);
              acc += (double)o->position * (b6[0] - (double)o->base_price);
          }
          pnl_out[s] = acc;
          loss[s] = -acc;
      }
    });
    qsort(loss, (size_t)N, sizeof(double), cmp_double);
    uint32_t kv = (uint32_t)floor((double)desc->alpha * (double)(N - 1u));
    if (kv >= N) kv = N - 1u;
    double var_v = loss[kv];
    double csum = 0.0;
    for (uint32_t j = kv; j < N; j++) csum += loss[j];
    double cvar_v = csum / (double)(N - kv);
    double mean = 0.0;
    for (uint32_t s = 0u; s < N; s++) mean += pnl_out[s];
    mean /= (double)N;
    double vp = 0.0;
    for (uint32_t s = 0u; s < N; s++) {
        double d = pnl_out[s] - mean;
        vp += d * d;
    }
    sum_out[0] = var_v;
    sum_out[1] = cvar_v >= var_v ? cvar_v : var_v;
    sum_out[2] = mean;
    sum_out[3] = sqrt(vp / (double)(N - 1u));
    free(loss);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Zero-Malloc Apple Accelerate & 10-Core GCD Baselines
// ---------------------------------------------------------------------------

static inline void base_philox_bm4_f32(uint32_t c0, uint32_t c1, uint32_t tag,
                                       uint32_t k0, uint32_t k1, float z[4])
{
    uint32_t u[4];
    ref_philox4x32_10(c0, c1, tag, 0u, k0, k1, u);
    const float sc = 1.0f / 8388608.0f;
    float u0 = ((float)(u[0] >> 9) + 0.5f) * sc;
    float u1 = ((float)(u[1] >> 9) + 0.5f) * sc;
    float u2 = ((float)(u[2] >> 9) + 0.5f) * sc;
    float u3 = ((float)(u[3] >> 9) + 0.5f) * sc;
    float r0 = sqrtf(-2.0f * logf(u0));
    float a0 = (float)(2.0 * FIN_VS_PI) * u1;
    float r1 = sqrtf(-2.0f * logf(u2));
    float a1 = (float)(2.0 * FIN_VS_PI) * u3;
    z[0] = r0 * cosf(a0);
    z[1] = r0 * sinf(a0);
    z[2] = r1 * cosf(a1);
    z[3] = r1 * sinf(a1);
}

// 1. BSM + 5 Greeks: 10-core Accelerate vForce (tiled, zero-malloc)
static bm_status run_bsm_vforce_gcd10(fin_vs_state *st)
{
    const uint32_t n = st->bsm_desc.n;
    const float *spot = (const float *)st->b_in0.contents;
    const float *strike = (const float *)st->b_in1.contents;
    const float *rate = (const float *)st->b_in2.contents;
    const float *div_y = (const float *)st->b_in3.contents;
    const float *vol = (const float *)st->b_in4.contents;
    const float *mat = (const float *)st->b_in5.contents;
    const uint8_t *is_put = (const uint8_t *)st->b_in6.contents;
    float *out = (float *)st->b_out0.contents;
    float *scratch = st->base_scratch; // 12 * FIN_VS_TILE floats per worker
    const uint32_t parts = n < FIN_VS_GCD_PARTS ? n : FIN_VS_GCD_PARTS;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(parts, q, ^(size_t t) {
      uint32_t i0 = (uint32_t)(((uint64_t)n * t) / parts);
      uint32_t i1 = (uint32_t)(((uint64_t)n * (t + 1u)) / parts);
      float *w = scratch + t * (12u * (size_t)FIN_VS_TILE);
      float *t_sqt = w + 0u * FIN_VS_TILE;
      float *t_ls = w + 1u * FIN_VS_TILE;
      float *t_lk = w + 2u * FIN_VS_TILE;
      float *t_dfr = w + 3u * FIN_VS_TILE;
      float *t_dfq = w + 4u * FIN_VS_TILE;
      float *t_d1 = w + 5u * FIN_VS_TILE;
      float *t_d2 = w + 6u * FIN_VS_TILE;
      float *t_e1 = w + 7u * FIN_VS_TILE;
      float *t_e2 = w + 8u * FIN_VS_TILE;
      float *t_pdf = w + 9u * FIN_VS_TILE;
      float *t_a = w + 10u * FIN_VS_TILE;
      float *t_b = w + 11u * FIN_VS_TILE;

      for (uint32_t base = i0; base < i1; base += FIN_VS_TILE) {
          uint32_t cnt = i1 - base;
          if (cnt > FIN_VS_TILE) cnt = FIN_VS_TILE;
          int ic = (int)cnt;
          vvsqrtf(t_sqt, mat + base, &ic);
          vvlogf(t_ls, spot + base, &ic);
          vvlogf(t_lk, strike + base, &ic);
          for (uint32_t j = 0u; j < cnt; j++) {
              uint32_t idx = base + j;
              t_a[j] = -rate[idx] * mat[idx];
              t_b[j] = -div_y[idx] * mat[idx];
          }
          vvexpf(t_dfr, t_a, &ic);
          vvexpf(t_dfq, t_b, &ic);
          for (uint32_t j = 0u; j < cnt; j++) {
              uint32_t idx = base + j;
              float v = vol[idx];
              float vst = v * t_sqt[j];
              float d1 = ((t_ls[j] - t_lk[j]) +
                          (rate[idx] - div_y[idx] + 0.5f * v * v) * mat[idx]) /
                         vst;
              float d2 = d1 - vst;
              t_d1[j] = d1;
              t_d2[j] = d2;
              t_a[j] = d1 * (float)FIN_VS_INV_SQRT2;
              t_b[j] = d2 * (float)FIN_VS_INV_SQRT2;
              t_pdf[j] = -0.5f * d1 * d1;
          }
          for (uint32_t j = 0u; j < cnt; j++) {
              t_e1[j] = erff(t_a[j]);
              t_e2[j] = erff(t_b[j]);
          }
          vvexpf(t_pdf, t_pdf, &ic);
          for (uint32_t j = 0u; j < cnt; j++) {
              uint32_t idx = base + j;
              float s = spot[idx], k = strike[idx], r = rate[idx],
                    qv = div_y[idx], v = vol[idx], tm = mat[idx];
              float sqt = t_sqt[j];
              float dfr = t_dfr[j], dfq = t_dfq[j];
              float nd1 = 0.5f * (1.0f + t_e1[j]);
              float nd2 = 0.5f * (1.0f + t_e2[j]);
              float pdf = (float)FIN_VS_INV_SQRT2PI * t_pdf[j];
              float sd = s * dfq, kd = k * dfr;
              float pr, de, th, rh;
              if (!is_put[idx]) {
                  pr = sd * nd1 - kd * nd2;
                  de = dfq * nd1;
                  th = -(sd * pdf * v) / (2.0f * sqt) - r * kd * nd2 +
                       qv * sd * nd1;
                  rh = kd * tm * nd2;
              } else {
                  float nmd1 = 1.0f - nd1, nmd2 = 1.0f - nd2;
                  pr = kd * nmd2 - sd * nmd1;
                  de = -dfq * nmd1;
                  th = -(sd * pdf * v) / (2.0f * sqt) + r * kd * nmd2 -
                       qv * sd * nmd1;
                  rh = -kd * tm * nmd2;
              }
              out[0u * (size_t)n + idx] = pr;
              out[1u * (size_t)n + idx] = de;
              out[2u * (size_t)n + idx] = (dfq * pdf) / (s * v * sqt);
              out[3u * (size_t)n + idx] = sd * pdf * sqt;
              out[4u * (size_t)n + idx] = th;
              out[5u * (size_t)n + idx] = rh;
          }
      }
    });
    return BM_OK;
}

static bm_status run_bsm_gcd10(fin_vs_state *st)
{
    const uint32_t n = st->bsm_desc.n;
    const float *spot = (const float *)st->b_in0.contents;
    const float *strike = (const float *)st->b_in1.contents;
    const float *rate = (const float *)st->b_in2.contents;
    const float *div_y = (const float *)st->b_in3.contents;
    const float *vol = (const float *)st->b_in4.contents;
    const float *mat = (const float *)st->b_in5.contents;
    const uint8_t *is_put = (const uint8_t *)st->b_in6.contents;
    float *out = (float *)st->b_out0.contents;
    const uint32_t parts = n < FIN_VS_GCD_PARTS ? n : FIN_VS_GCD_PARTS;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(parts, q, ^(size_t t) {
      uint32_t i0 = (uint32_t)(((uint64_t)n * t) / parts);
      uint32_t i1 = (uint32_t)(((uint64_t)n * (t + 1u)) / parts);
      for (uint32_t i = i0; i < i1; i++) {
          float s = spot[i], k = strike[i], r = rate[i], qv = div_y[i],
                v = vol[i], tm = mat[i];
          float sqt = sqrtf(tm), vst = v * sqt;
          float d1 = (logf(s) - logf(k) + (r - qv + 0.5f * v * v) * tm) / vst;
          float d2 = d1 - vst;
          float dfr = expf(-r * tm), dfq = expf(-qv * tm);
          float nd1 = 0.5f * erfcf(-d1 * (float)FIN_VS_INV_SQRT2);
          float nd2 = 0.5f * erfcf(-d2 * (float)FIN_VS_INV_SQRT2);
          float pdf = (float)FIN_VS_INV_SQRT2PI * expf(-0.5f * d1 * d1);
          float sd = s * dfq, kd = k * dfr;
          if (!is_put[i]) {
              out[0u * (size_t)n + i] = sd * nd1 - kd * nd2;
              out[1u * (size_t)n + i] = dfq * nd1;
              out[4u * (size_t)n + i] = -(sd * pdf * v) / (2.0f * sqt) -
                                        r * kd * nd2 + qv * sd * nd1;
              out[5u * (size_t)n + i] = kd * tm * nd2;
          } else {
              float nmd1 = 0.5f * erfcf(d1 * (float)FIN_VS_INV_SQRT2);
              float nmd2 = 0.5f * erfcf(d2 * (float)FIN_VS_INV_SQRT2);
              out[0u * (size_t)n + i] = kd * nmd2 - sd * nmd1;
              out[1u * (size_t)n + i] = -dfq * nmd1;
              out[4u * (size_t)n + i] = -(sd * pdf * v) / (2.0f * sqt) +
                                        r * kd * nmd2 - qv * sd * nmd1;
              out[5u * (size_t)n + i] = -kd * tm * nmd2;
          }
          out[2u * (size_t)n + i] = (dfq * pdf) / (s * vst);
          out[3u * (size_t)n + i] = sd * pdf * sqt;
      }
    });
    return BM_OK;
}

// 2. Implied Volatility: 10-core vForce vectorized Halley + 10-core GCD libm
static bm_status run_iv_vforce_gcd10(fin_vs_state *st)
{
    const uint32_t n = st->iv_desc.n;
    const float *price = (const float *)st->b_in0.contents;
    const float *spot = (const float *)st->b_in1.contents;
    const float *strike = (const float *)st->b_in2.contents;
    const float *rate = (const float *)st->b_in3.contents;
    const float *div_y = (const float *)st->b_in4.contents;
    const float *mat = (const float *)st->b_in5.contents;
    const uint8_t *is_put = (const uint8_t *)st->b_in6.contents;
    float *iv_out = (float *)st->b_out0.contents;
    uint8_t *st_out = (uint8_t *)st->b_out1.contents;
    float *scratch = st->base_scratch; // 14 * FIN_VS_TILE floats per worker
    const uint32_t parts = n < FIN_VS_GCD_PARTS ? n : FIN_VS_GCD_PARTS;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(parts, q, ^(size_t t) {
      uint32_t i0 = (uint32_t)(((uint64_t)n * t) / parts);
      uint32_t i1 = (uint32_t)(((uint64_t)n * (t + 1u)) / parts);
      float *w = scratch + t * (14u * (size_t)FIN_VS_TILE);
      float *t_sqt = w + 0u * FIN_VS_TILE;
      float *t_sd = w + 1u * FIN_VS_TILE;
      float *t_kd = w + 2u * FIN_VS_TILE;
      float *t_x = w + 3u * FIN_VS_TILE;
      float *t_tv = w + 4u * FIN_VS_TILE;
      float *t_sig = w + 5u * FIN_VS_TILE;
      float *t_lo = w + 6u * FIN_VS_TILE;
      float *t_hi = w + 7u * FIN_VS_TILE;
      float *t_a = w + 8u * FIN_VS_TILE;
      float *t_b = w + 9u * FIN_VS_TILE;
      float *t_e1 = w + 10u * FIN_VS_TILE;
      float *t_e2 = w + 11u * FIN_VS_TILE;
      float *t_pdf = w + 12u * FIN_VS_TILE;
      float *t_d1 = w + 13u * FIN_VS_TILE;

      for (uint32_t base = i0; base < i1; base += FIN_VS_TILE) {
          uint32_t cnt = i1 - base;
          if (cnt > FIN_VS_TILE) cnt = FIN_VS_TILE;
          int ic = (int)cnt;
          vvsqrtf(t_sqt, mat + base, &ic);
          for (uint32_t j = 0u; j < cnt; j++) {
              uint32_t idx = base + j;
              t_a[j] = -div_y[idx] * mat[idx];
              t_b[j] = -rate[idx] * mat[idx];
          }
          vvexpf(t_sd, t_a, &ic);
          vvexpf(t_kd, t_b, &ic);
          for (uint32_t j = 0u; j < cnt; j++) {
              uint32_t idx = base + j;
              t_sd[j] *= spot[idx];
              t_kd[j] *= strike[idx];
              t_a[j] = t_sd[j] / t_kd[j];
          }
          vvlogf(t_x, t_a, &ic);
          for (uint32_t j = 0u; j < cnt; j++) {
              uint32_t idx = base + j;
              float sd = t_sd[j], kd = t_kd[j];
              float intr = is_put[idx] ? fmaxf(kd - sd, 0.0f)
                                       : fmaxf(sd - kd, 0.0f);
              float tv = price[idx] - intr;
              t_tv[j] = tv;
              t_lo[j] = 1e-4f;
              t_hi[j] = 10.0f;
              float sc = fmaxf(sd, kd);
              float g = (2.50662827f / t_sqt[j]) * (tv / sc);
              float infl = sqrtf(2.0f * fabsf(t_x[j]) / mat[idx]);
              float s0 = fmaxf(g, infl * 0.75f);
              if (!(s0 > 1e-4f && s0 < 10.0f)) s0 = 0.5f;
              t_sig[j] = s0;
          }
          for (int it = 0; it < 12; it++) {
              for (uint32_t j = 0u; j < cnt; j++) {
                  float vst = t_sig[j] * t_sqt[j];
                  float d1 = t_x[j] / vst + 0.5f * vst;
                  float d2 = d1 - vst;
                  t_d1[j] = d1;
                  t_a[j] = d1 * (float)FIN_VS_INV_SQRT2;
                  t_b[j] = d2 * (float)FIN_VS_INV_SQRT2;
                  t_pdf[j] = -0.5f * d1 * d1;
              }
              for (uint32_t j = 0u; j < cnt; j++) {
                  t_e1[j] = erff(t_a[j]);
                  t_e2[j] = erff(t_b[j]);
              }
              vvexpf(t_pdf, t_pdf, &ic);
              for (uint32_t j = 0u; j < cnt; j++) {
                  float sd = t_sd[j], kd = t_kd[j], sqt = t_sqt[j];
                  float sig = t_sig[j];
                  float d1 = t_d1[j], d2 = d1 - sig * sqt;
                  float p;
                  if (sd > kd) {
                      float nm1 = 0.5f * (1.0f - t_e1[j]);
                      float nm2 = 0.5f * (1.0f - t_e2[j]);
                      p = fmaxf(kd * nm2 - sd * nm1, 0.0f);
                  } else {
                      float n1 = 0.5f * (1.0f + t_e1[j]);
                      float n2 = 0.5f * (1.0f + t_e2[j]);
                      p = fmaxf(sd * n1 - kd * n2, 0.0f);
                  }
                  float diff = p - t_tv[j];
                  if (diff < 0.0f) {
                      if (sig > t_lo[j]) t_lo[j] = sig;
                  } else {
                      if (sig < t_hi[j]) t_hi[j] = sig;
                  }
                  float vega = sd * (float)FIN_VS_INV_SQRT2PI * t_pdf[j] * sqt;
                  float cand;
                  if (vega > 1e-12f) {
                      float h = diff / vega;
                      float dn = 1.0f - 0.5f * h * (d1 * d2 / sig);
                      float ds = (dn > 0.25f && dn < 4.0f) ? (-h / dn) : (-h);
                      cand = sig + ds;
                  } else {
                      cand = 0.5f * (t_lo[j] + t_hi[j]);
                  }
                  if (!(cand > t_lo[j] && cand < t_hi[j])) {
                      cand = 0.5f * (t_lo[j] + t_hi[j]);
                  }
                  t_sig[j] = cand;
              }
          }
          for (uint32_t j = 0u; j < cnt; j++) {
              iv_out[base + j] = t_sig[j];
              st_out[base + j] = (uint8_t)BM_FIN_IV_CONVERGED;
          }
      }
    });
    return BM_OK;
}

static bm_status run_iv_gcd10(fin_vs_state *st)
{
    const uint32_t n = st->iv_desc.n;
    const float *price = (const float *)st->b_in0.contents;
    const float *spot = (const float *)st->b_in1.contents;
    const float *strike = (const float *)st->b_in2.contents;
    const float *rate = (const float *)st->b_in3.contents;
    const float *div_y = (const float *)st->b_in4.contents;
    const float *mat = (const float *)st->b_in5.contents;
    const uint8_t *is_put = (const uint8_t *)st->b_in6.contents;
    float *iv_out = (float *)st->b_out0.contents;
    uint8_t *st_out = (uint8_t *)st->b_out1.contents;
    const uint32_t parts = n < FIN_VS_GCD_PARTS ? n : FIN_VS_GCD_PARTS;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(parts, q, ^(size_t t) {
      uint32_t i0 = (uint32_t)(((uint64_t)n * t) / parts);
      uint32_t i1 = (uint32_t)(((uint64_t)n * (t + 1u)) / parts);
      for (uint32_t i = i0; i < i1; i++) {
          float s = spot[i], k = strike[i], r = rate[i], qv = div_y[i],
                tm = mat[i], pr = price[i];
          float sd = s * expf(-qv * tm), kd = k * expf(-r * tm);
          float intr = is_put[i] ? fmaxf(kd - sd, 0.0f) : fmaxf(sd - kd, 0.0f);
          float tv = pr - intr;
          float x = logf(sd / kd), sqt = sqrtf(tm);
          int otm_put = sd > kd;
          float lo = 1e-4f, hi = 10.0f;
          float sig = fmaxf((2.50662827f / sqt) * (tv / fmaxf(sd, kd)),
                            sqrtf(2.0f * fabsf(x) / tm));
          if (!(sig > lo && sig < hi)) sig = 0.5f;
          float tol_abs = 1e-6f * fmaxf(sd, kd);
          for (int it = 0; it < 24; it++) {
              float vst = sig * sqt;
              float d1 = x / vst + 0.5f * vst, d2 = d1 - vst;
              float p = otm_put
                            ? fmaxf(kd * 0.5f * erfcf(d2 * (float)FIN_VS_INV_SQRT2) -
                                        sd * 0.5f * erfcf(d1 * (float)FIN_VS_INV_SQRT2),
                                    0.0f)
                            : fmaxf(sd * 0.5f * erfcf(-d1 * (float)FIN_VS_INV_SQRT2) -
                                        kd * 0.5f * erfcf(-d2 * (float)FIN_VS_INV_SQRT2),
                                    0.0f);
              float diff = p - tv;
              if (diff < 0.0f) lo = fmaxf(lo, sig);
              else hi = fminf(hi, sig);
              if (fabsf(diff) <= tol_abs || (hi - lo) <= 1e-6f * fmaxf(1.0f, sig)) break;
              float vega = sd * (float)FIN_VS_INV_SQRT2PI * expf(-0.5f * d1 * d1) * sqt;
              float cand = (vega > 1e-20f)
                               ? (sig - (diff / vega) /
                                            fmaxf(0.25f, 1.0f - 0.5f * (diff / vega) * (d1 * d2 / sig)))
                               : 0.5f * (lo + hi);
              if (!(cand > lo && cand < hi)) cand = 0.5f * (lo + hi);
              sig = cand;
          }
          iv_out[i] = sig;
          st_out[i] = (uint8_t)BM_FIN_IV_CONVERGED;
      }
    });
    return BM_OK;
}

// 3. 1D American PDE: zero-malloc GCD / 1T exact Brennan-Schwartz
static bm_status run_pde1d_cpu(fin_vs_state *st, uint32_t threads)
{
    const uint32_t B = st->pde1d_desc.batch;
    const uint32_t n_s = st->pde1d_desc.n_s;
    const uint32_t n_t = st->pde1d_desc.n_t;
    const bm_fin_pde1d_contract *cs =
        (const bm_fin_pde1d_contract *)st->b_in0.contents;
    float *p_out = (float *)st->b_out0.contents;
    float *d_out = (float *)st->b_out1.contents;
    float *g_out = (float *)st->b_out2.contents;
    float *scratch = st->base_scratch; // 5 * n_s per worker
    const uint32_t parts = B < threads ? B : threads;

    void (^work)(size_t) = ^(size_t t) {
      size_t b0 = ((size_t)B * t) / parts;
      size_t b1 = ((size_t)B * (t + 1u)) / parts;
      float *w = scratch + t * (5u * (size_t)n_s);
      float *v = w + 0u * n_s;
      float *pay = w + 1u * n_s;
      float *rhs = w + 2u * n_s;
      float *cp = w + 3u * n_s;
      float *dp = w + 4u * n_s;
      for (size_t b = b0; b < b1; b++) {
          const bm_fin_pde1d_contract *c = &cs[b];
          float spot = c->spot, strike = c->strike, rate = c->rate,
                qv = c->div_yield, vol = c->vol, T = c->maturity;
          uint32_t is_put = c->is_put;
          float xs = logf(spot), xk = logf(strike);
          float mu = rate - qv - 0.5f * vol * vol;
          float hw = fmaxf(5.5f * vol * sqrtf(T), 0.5f);
          float x_min = fminf(xs, xk) - hw - fmaxf(-mu * T, 0.0f);
          float x_max = fmaxf(xs, xk) + hw + fmaxf(mu * T, 0.0f);
          float dx = (x_max - x_min) / (float)(n_s - 1u);
          float dt = T / (float)n_t;
          float alpha = 0.5f * vol * vol / (dx * dx);
          float beta = mu / (2.0f * dx);
          float l_lo, l_mid, l_hi;
          if (fabsf(beta) <= alpha) {
              l_lo = alpha - beta;
              l_mid = -2.0f * alpha - rate;
              l_hi = alpha + beta;
          } else if (mu >= 0.0f) {
              float up = mu / dx;
              l_lo = alpha;
              l_mid = -2.0f * alpha - up - rate;
              l_hi = alpha + up;
          } else {
              float dn = -mu / dx;
              l_lo = alpha + dn;
              l_mid = -2.0f * alpha - dn - rate;
              l_hi = alpha;
          }
          for (uint32_t i = 0u; i < n_s; i++) {
              float sv = expf(x_min + (float)i * dx);
              float pv = is_put ? (strike - sv) : (sv - strike);
              pay[i] = pv > 0.0f ? pv : 0.0f;
              v[i] = pay[i];
          }
          float s_lo_v = expf(x_min), s_hi_v = expf(x_max);
          uint32_t m = n_s - 2u;
          for (uint32_t step = 0u; step < n_t + 1u; step++) {
              float sdt = step < 2u ? (0.5f * dt) : dt;
              float th = step < 2u ? 1.0f : 0.5f;
              float b_lo = is_put ? fmaxf(strike - s_lo_v, 0.0f) : 0.0f;
              float b_hi = !is_put ? fmaxf(s_hi_v - strike, 0.0f) : 0.0f;
              float al = -th * sdt * l_lo, bl = 1.0f - th * sdt * l_mid,
                    cl = -th * sdt * l_hi;
              float ar = (1.0f - th) * sdt * l_lo,
                    br = 1.0f + (1.0f - th) * sdt * l_mid,
                    cr = (1.0f - th) * sdt * l_hi;
              for (uint32_t i = 1u; i + 1u < n_s; i++) {
                  rhs[i] = ar * v[i - 1u] + br * v[i] + cr * v[i + 1u];
              }
              rhs[1u] -= al * b_lo;
              rhs[n_s - 2u] -= cl * b_hi;
              v[0] = b_lo;
              v[n_s - 1u] = b_hi;
              if (is_put) {
                  cp[m - 1u] = bl;
                  dp[m - 1u] = rhs[n_s - 2u];
                  for (int j = (int)m - 2; j >= 0; j--) {
                      float mult = cl / cp[j + 1];
                      cp[j] = bl - mult * al;
                      dp[j] = rhs[j + 1] - mult * dp[j + 1];
                  }
                  v[1u] = fmaxf(dp[0] / cp[0], pay[1u]);
                  for (uint32_t j = 1u; j < m; j++) {
                      v[j + 1u] = fmaxf((dp[j] - al * v[j]) / cp[j], pay[j + 1u]);
                  }
              } else {
                  cp[0] = bl;
                  dp[0] = rhs[1u];
                  for (uint32_t j = 1u; j < m; j++) {
                      float mult = al / cp[j - 1u];
                      cp[j] = bl - mult * cl;
                      dp[j] = rhs[j + 1u] - mult * dp[j - 1u];
                  }
                  v[n_s - 2u] = fmaxf(dp[m - 1u] / cp[m - 1u], pay[n_s - 2u]);
                  for (int j = (int)m - 2; j >= 0; j--) {
                      v[j + 1] = fmaxf((dp[j] - cl * v[j + 2]) / cp[j], pay[j + 1]);
                  }
              }
          }
          float pos = (xs - x_min) / dx;
          int idx = (int)floorf(pos);
          if (idx < 1) idx = 1;
          if (idx > (int)n_s - 3) idx = (int)n_s - 3;
          float u = pos - (float)idx;
          float y0 = v[idx - 1], y1 = v[idx], y2 = v[idx + 1], y3 = v[idx + 2];
          float w0 = -u * (u - 1.0f) * (u - 2.0f) / 6.0f;
          float w1 = (u + 1.0f) * (u - 1.0f) * (u - 2.0f) * 0.5f;
          float w2 = -(u + 1.0f) * u * (u - 2.0f) * 0.5f;
          float w3 = (u + 1.0f) * u * (u - 1.0f) / 6.0f;
          float dw0 = -(3.0f * u * u - 6.0f * u + 2.0f) / 6.0f;
          float dw1 = (3.0f * u * u - 4.0f * u - 1.0f) * 0.5f;
          float dw2 = -(3.0f * u * u - 2.0f * u - 2.0f) * 0.5f;
          float dw3 = (3.0f * u * u - 1.0f) / 6.0f;
          float dv_dx = (dw0 * y0 + dw1 * y1 + dw2 * y2 + dw3 * y3) / dx;
          float d2v = (-(u - 1.0f) * y0 + (3.0f * u - 2.0f) * y1 -
                       (3.0f * u - 1.0f) * y2 + u * y3) /
                      (dx * dx);
          p_out[b] = w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;
          d_out[b] = dv_dx / spot;
          g_out[b] = (d2v - dv_dx) / (spot * spot);
      }
    };
    if (parts == 1u) {
        work(0u);
    } else {
        dispatch_apply(parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       work);
    }
    return BM_OK;
}

// 4. 2D Heston ADI: zero-malloc GCD / 1T Craig-Sneyd ADI
static bm_status run_heston_cpu(fin_vs_state *st, uint32_t threads)
{
    const uint32_t B = st->heston_desc.batch;
    const uint32_t n_s = st->heston_desc.n_s;
    const uint32_t n_v = st->heston_desc.n_v;
    const uint32_t n_t = st->heston_desc.n_t;
    const float th_cn =
        st->heston_desc.theta == 0.0f ? 0.5f : st->heston_desc.theta;
    const bm_fin_heston_contract *cs =
        (const bm_fin_heston_contract *)st->b_in0.contents;
    float *p_out = (float *)st->b_out0.contents;
    const size_t nv_ns = (size_t)n_v * n_s;
    const size_t nmax = n_s > n_v ? n_s : n_v;
    const size_t wpt = 8u * nv_ns + 8u * (size_t)n_s + 8u * (size_t)n_v +
                       2u * nmax;
    float *scratch = st->base_scratch;
    const uint32_t parts = B < threads ? B : threads;

    void (^work)(size_t) = ^(size_t t) {
      size_t b0 = ((size_t)B * t) / parts;
      size_t b1 = ((size_t)B * (t + 1u)) / parts;
      float *p = scratch + t * wpt;
      float *u = p; p += nv_ns;
      float *y0 = p; p += nv_ns;
      float *y1 = p; p += nv_ns;
      float *y2 = p; p += nv_ns;
      float *lam = p; p += nv_ns;
      float *a1a = p; p += nv_ns;
      float *a1b = p; p += nv_ns;
      float *a1c = p; p += nv_ns;
      float *xg = p; p += n_s;
      float *pay = p; p += n_s;
      float *xd1l = p; p += n_s;
      float *xd1m = p; p += n_s;
      float *xd1r = p; p += n_s;
      float *xd2l = p; p += n_s;
      float *xd2m = p; p += n_s;
      float *xd2r = p; p += n_s;
      float *vg = p; p += n_v;
      float *vd1l = p; p += n_v;
      float *vd1m = p; p += n_v;
      float *vd1r = p; p += n_v;
      float *va = p; p += n_v;
      float *vb = p; p += n_v;
      float *vc = p; p += n_v;
      float *cp = p; p += nmax;
      float *dp = p;

      for (size_t b = b0; b < b1; b++) {
          const bm_fin_heston_contract *c = &cs[b];
          float spot = c->spot, strike = c->strike, r = c->rate,
                qv = c->div_yield, v0 = c->v0, kappa = c->kappa, eta = c->eta,
                sig_v = c->sigma_v, rho = c->rho, T = c->maturity;
          uint32_t is_put = c->is_put, ex = c->exercise;
          float xs = logf(spot), xc = logf(strike);
          float sig_rt = sqrtf(fmaxf(v0, eta) * T);
          float w = c->s_span > 0.0f
                        ? c->s_span
                        : fmaxf(4.5f * sig_rt + 1.5f * sig_v * sqrtf(T), 2.5f);
          float x_min = fminf(xs, xc) - w, x_max = fmaxf(xs, xc) + w;
          float c_s = fmaxf(0.25f, 0.4f * sig_rt);
          float v_max = c->v_max > 0.0f ? c->v_max
                                        : fmaxf(fmaxf(10.0f * v0, 10.0f * eta), 5.0f);
          float c_v = fmaxf(v_max / 50.0f, fminf(v0, eta));
          if (c_v < 1e-3f * v_max) c_v = 1e-3f * v_max;
          float xi_lo = asinhf((x_min - xc) / c_s),
                xi_hi = asinhf((x_max - xc) / c_s);
          for (uint32_t i = 0u; i < n_s; i++) {
              xg[i] = xc + c_s * sinhf(xi_lo + ((float)i / (float)(n_s - 1u)) *
                                                   (xi_hi - xi_lo));
              float sv = expf(xg[i]);
              float pv = is_put ? (strike - sv) : (sv - strike);
              pay[i] = pv > 0.0f ? pv : 0.0f;
          }
          float eta_hi = asinhf(v_max / c_v);
          for (uint32_t j = 0u; j < n_v; j++) {
              vg[j] = (j == 0u) ? 0.0f
                                : (c_v * sinhf(((float)j / (float)(n_v - 1u)) * eta_hi));
          }
          xd1l[0] = xd1m[0] = xd1r[0] = xd2l[0] = xd2m[0] = xd2r[0] = 0.0f;
          xd1l[n_s - 1u] = xd1m[n_s - 1u] = xd1r[n_s - 1u] = 0.0f;
          xd2l[n_s - 1u] = xd2m[n_s - 1u] = xd2r[n_s - 1u] = 0.0f;
          for (uint32_t i = 1u; i + 1u < n_s; i++) {
              float hm = xg[i] - xg[i - 1u], hp = xg[i + 1u] - xg[i], hs = hm + hp;
              xd1l[i] = -hp / (hm * hs);
              xd1m[i] = (hp - hm) / (hm * hp);
              xd1r[i] = hm / (hp * hs);
              xd2l[i] = 2.0f / (hm * hs);
              xd2m[i] = -2.0f / (hm * hp);
              xd2r[i] = 2.0f / (hp * hs);
          }
          {
              float dv0 = vg[1] - vg[0], dr0 = kappa * eta;
              va[0] = 0.0f; vb[0] = -dr0 / dv0 - 0.5f * r; vc[0] = dr0 / dv0;
              vd1l[0] = 0.0f; vd1m[0] = -1.0f / dv0; vd1r[0] = 1.0f / dv0;
          }
          for (uint32_t j = 1u; j + 1u < n_v; j++) {
              float hm = vg[j] - vg[j - 1u], hp = vg[j + 1u] - vg[j], hs = hm + hp;
              float d1l = -hp / (hm * hs), d1m = (hp - hm) / (hm * hp),
                    d1r = hm / (hp * hs);
              float d2l = 2.0f / (hm * hs), d2m = -2.0f / (hm * hp),
                    d2r = 2.0f / (hp * hs);
              vd1l[j] = d1l; vd1m[j] = d1m; vd1r[j] = d1r;
              float diff = 0.5f * sig_v * sig_v * vg[j];
              float dr = kappa * (eta - vg[j]);
              float al = diff * d2l + dr * d1l, ar = diff * d2r + dr * d1r;
              if (al >= 0.0f && ar >= 0.0f) {
                  va[j] = al; vb[j] = diff * d2m + dr * d1m - 0.5f * r; vc[j] = ar;
              } else if (dr >= 0.0f) {
                  va[j] = diff * d2l; vb[j] = diff * d2m - dr / hp - 0.5f * r;
                  vc[j] = diff * d2r + dr / hp;
              } else {
                  va[j] = diff * d2l - dr / hm;
                  vb[j] = diff * d2m + dr / hm - 0.5f * r; vc[j] = diff * d2r;
              }
          }
          va[n_v - 1u] = 0.0f; vb[n_v - 1u] = -0.5f * r; vc[n_v - 1u] = 0.0f;
          vd1l[n_v - 1u] = vd1m[n_v - 1u] = vd1r[n_v - 1u] = 0.0f;
          if (ex == BM_FIN_AMERICAN) memset(lam, 0, nv_ns * sizeof(float));
          for (uint32_t j = 0u; j < n_v; j++) {
              float vj = vg[j], diff_x = 0.5f * vj, dr_x = r - qv - 0.5f * vj;
              for (uint32_t i = 0u; i < n_s; i++) {
                  size_t idx = (size_t)j * n_s + i;
                  u[idx] = pay[i];
                  if (i == 0u || i == n_s - 1u) {
                      a1a[idx] = a1b[idx] = a1c[idx] = 0.0f;
                  } else {
                      float al = diff_x * xd2l[i] + dr_x * xd1l[i];
                      float ar = diff_x * xd2r[i] + dr_x * xd1r[i];
                      float am = diff_x * xd2m[i] + dr_x * xd1m[i] - 0.5f * r;
                      if (al < 0.0f || ar < 0.0f) {
                          float hm = xg[i] - xg[i - 1u], hp = xg[i + 1u] - xg[i];
                          if (dr_x >= 0.0f) {
                              al = diff_x * xd2l[i];
                              am = diff_x * xd2m[i] - dr_x / hp - 0.5f * r;
                              ar = diff_x * xd2r[i] + dr_x / hp;
                          } else {
                              al = diff_x * xd2l[i] - dr_x / hm;
                              am = diff_x * xd2m[i] + dr_x / hm - 0.5f * r;
                              ar = diff_x * xd2r[i];
                          }
                      }
                      a1a[idx] = al; a1b[idx] = am; a1c[idx] = ar;
                  }
              }
          }
          float s_lo_v = expf(xg[0]), s_hi_v = expf(xg[n_s - 1u]);
          float dt = T / (float)n_t, tau = 0.0f;
          for (uint32_t step = 0u; step < n_t + 1u; step++) {
              float sdt = step < 2u ? (0.5f * dt) : dt;
              float th = step < 2u ? 1.0f : th_cn;
              tau += sdt;
              float b_lo = 0.0f, b_hi = 0.0f;
              if (is_put) {
                  float a = fmaxf(strike * expf(-r * tau) - s_lo_v * expf(-qv * tau), 0.0f);
                  if (ex == BM_FIN_AMERICAN) a = fmaxf(a, fmaxf(strike - s_lo_v, 0.0f));
                  b_lo = a;
              } else {
                  float a = fmaxf(s_hi_v * expf(-qv * tau) - strike * expf(-r * tau), 0.0f);
                  if (ex == BM_FIN_AMERICAN) a = fmaxf(a, fmaxf(s_hi_v - strike, 0.0f));
                  b_hi = a;
              }
              for (uint32_t j = 0u; j < n_v; j++) {
                  for (uint32_t i = 0u; i < n_s; i++) {
                      size_t idx = (size_t)j * n_s + i;
                      if (i == 0u) { y0[idx] = b_lo; continue; }
                      if (i == n_s - 1u) { y0[idx] = b_hi; continue; }
                      float a1u = a1a[idx] * u[idx - 1u] + a1b[idx] * u[idx] +
                                  a1c[idx] * u[idx + 1u];
                      float a2u = vb[j] * u[idx];
                      if (j > 0u) a2u += va[j] * u[idx - n_s];
                      if (j + 1u < n_v) a2u += vc[j] * u[idx + n_s];
                      float a0u = 0.0f;
                      if (j > 0u && j + 1u < n_v) {
                          float dxm = xd1l[i] * u[idx - n_s - 1u] + xd1m[i] * u[idx - n_s] +
                                      xd1r[i] * u[idx - n_s + 1u];
                          float dx0 = xd1l[i] * u[idx - 1u] + xd1m[i] * u[idx] +
                                      xd1r[i] * u[idx + 1u];
                          float dxp = xd1l[i] * u[idx + n_s - 1u] + xd1m[i] * u[idx + n_s] +
                                      xd1r[i] * u[idx + n_s + 1u];
                          a0u = rho * sig_v * vg[j] *
                                (vd1l[j] * dxm + vd1m[j] * dx0 + vd1r[j] * dxp);
                      }
                      float val = u[idx] + sdt * (a0u + a1u + a2u);
                      if (ex == BM_FIN_AMERICAN) val += sdt * lam[idx];
                      y0[idx] = val;
                  }
              }
              for (int pass = 0; pass < 2; pass++) {
                  if (pass == 1) {
                      for (uint32_t j = 1u; j + 1u < n_v; j++) {
                          for (uint32_t i = 1u; i + 1u < n_s; i++) {
                              size_t idx = (size_t)j * n_s + i;
                              float dm = xd1l[i] * (y2[idx - n_s - 1u] - u[idx - n_s - 1u]) +
                                         xd1m[i] * (y2[idx - n_s] - u[idx - n_s]) +
                                         xd1r[i] * (y2[idx - n_s + 1u] - u[idx - n_s + 1u]);
                              float d0 = xd1l[i] * (y2[idx - 1u] - u[idx - 1u]) +
                                         xd1m[i] * (y2[idx] - u[idx]) +
                                         xd1r[i] * (y2[idx + 1u] - u[idx + 1u]);
                              float dpp = xd1l[i] * (y2[idx + n_s - 1u] - u[idx + n_s - 1u]) +
                                          xd1m[i] * (y2[idx + n_s] - u[idx + n_s]) +
                                          xd1r[i] * (y2[idx + n_s + 1u] - u[idx + n_s + 1u]);
                              y0[idx] += 0.5f * sdt * rho * sig_v * vg[j] *
                                         (vd1l[j] * dm + vd1m[j] * d0 + vd1r[j] * dpp);
                          }
                      }
                  }
                  for (uint32_t j = 0u; j < n_v; j++) {
                      y1[(size_t)j * n_s] = b_lo;
                      y1[(size_t)j * n_s + n_s - 1u] = b_hi;
                      uint32_t m = n_s - 2u;
                      for (uint32_t k = 0u; k < m; k++) {
                          size_t idx = (size_t)j * n_s + k + 1u;
                          float al = -th * sdt * a1a[idx], bl = 1.0f - th * sdt * a1b[idx],
                                cl = -th * sdt * a1c[idx];
                          float a1u = a1a[idx] * u[idx - 1u] + a1b[idx] * u[idx] +
                                      a1c[idx] * u[idx + 1u];
                          float rhs = y0[idx] - th * sdt * a1u;
                          if (k == 0u) rhs -= al * b_lo;
                          if (k + 1u == m) rhs -= cl * b_hi;
                          if (k == 0u) { cp[0] = cl / bl; dp[0] = rhs / bl; }
                          else {
                              float dn = bl - al * cp[k - 1u];
                              cp[k] = (k + 1u < m) ? (cl / dn) : 0.0f;
                              dp[k] = (rhs - al * dp[k - 1u]) / dn;
                          }
                      }
                      y1[(size_t)j * n_s + n_s - 2u] = dp[m - 1u];
                      for (int k = (int)m - 2; k >= 0; k--) {
                          y1[(size_t)j * n_s + (uint32_t)k + 1u] =
                              dp[k] - cp[k] * y1[(size_t)j * n_s + (uint32_t)k + 2u];
                      }
                  }
                  float *dst = pass == 0 ? y2 : u;
                  for (uint32_t i = 0u; i < n_s; i++) {
                      if (i == 0u || i == n_s - 1u) {
                          for (uint32_t j = 0u; j < n_v; j++) {
                              dst[(size_t)j * n_s + i] = i == 0u ? b_lo : b_hi;
                          }
                          continue;
                      }
                      for (uint32_t j = 0u; j < n_v; j++) {
                          size_t idx = (size_t)j * n_s + i;
                          float al = -th * sdt * va[j], bl = 1.0f - th * sdt * vb[j],
                                cl = -th * sdt * vc[j];
                          float a2u = vb[j] * u[idx];
                          if (j > 0u) a2u += va[j] * u[idx - n_s];
                          if (j + 1u < n_v) a2u += vc[j] * u[idx + n_s];
                          float rhs = y1[idx] - th * sdt * a2u;
                          if (j == 0u) { cp[0] = cl / bl; dp[0] = rhs / bl; }
                          else {
                              float dn = bl - al * cp[j - 1u];
                              cp[j] = (j + 1u < n_v) ? (cl / dn) : 0.0f;
                              dp[j] = (rhs - al * dp[j - 1u]) / dn;
                          }
                      }
                      float vn = dp[n_v - 1u];
                      dst[(size_t)(n_v - 1u) * n_s + i] = vn;
                      for (int j = (int)n_v - 2; j >= 0; j--) {
                          vn = dp[j] - cp[j] * vn;
                          dst[(size_t)j * n_s + i] = vn;
                      }
                      if (pass == 1 && ex == BM_FIN_AMERICAN) {
                          float pi = pay[i];
                          for (uint32_t j = 0u; j < n_v; j++) {
                              size_t idx = (size_t)j * n_s + i;
                              float ut = u[idx];
                              u[idx] = fmaxf(ut - sdt * lam[idx], pi);
                              lam[idx] = fmaxf(lam[idx] + (pi - ut) / sdt, 0.0f);
                          }
                      }
                  }
              }
          }
          uint32_t ix = 0u, iv = 0u;
          while (ix + 2u < n_s && xg[ix + 1u] < xs) ix++;
          while (iv + 2u < n_v && vg[iv + 1u] < v0) iv++;
          float tx = (xs - xg[ix]) / (xg[ix + 1u] - xg[ix]);
          float tv = (v0 - vg[iv]) / (vg[iv + 1u] - vg[iv]);
          p_out[b] = (1.0f - tx) * (1.0f - tv) * u[(size_t)iv * n_s + ix] +
                     tx * (1.0f - tv) * u[(size_t)iv * n_s + ix + 1u] +
                     (1.0f - tx) * tv * u[(size_t)(iv + 1u) * n_s + ix] +
                     tx * tv * u[(size_t)(iv + 1u) * n_s + ix + 1u];
      }
    };
    if (parts == 1u) {
        work(0u);
    } else {
        dispatch_apply(parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       work);
    }
    return BM_OK;
}

// 5. Longstaff-Schwartz LSM: 10-core zero-malloc Accelerate (vForce + $NEWLAPACK)
static bm_status run_lsm_accel_gcd10(fin_vs_state *st, int use_accel)
{
    const bm_fin_lsm_desc *d = &st->lsm_desc;
    const uint32_t np = d->n_paths, ns = d->n_steps;
    const int anti = (d->flags & BM_FIN_LSM_ANTITHETIC) != 0u;
    const uint32_t half = anti ? (np >> 1) : np;
    const uint32_t tag = anti ? 0x4C534D30u : 0x4C534D31u;
    const uint32_t k0 = (uint32_t)(d->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(d->seed >> 32);
    const float spot = d->spot, strike = d->strike, inv_k = 1.0f / strike;
    const float dt = d->maturity / (float)ns;
    const float drift = (d->rate - d->div_yield - 0.5f * d->vol * d->vol) * dt;
    const float diff = d->vol * sqrtf(dt);
    const float df = expf(-d->rate * dt);

    float *S = st->base_scratch;                // [ns * np]
    float *cf = st->base_scratch2;              // [np]
    float *tmp = st->base_scratch2 + np;        // [FIN_VS_GCD_PARTS * 1024]
    uint32_t *ex_s = st->base_u32_scratch;      // [np]
    float *out = (float *)st->b_out0.contents;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(FIN_VS_GCD_PARTS, q, ^(size_t t) {
      size_t p0 = ((size_t)half * t) / FIN_VS_GCD_PARTS;
      size_t p1 = ((size_t)half * (t + 1u)) / FIN_VS_GCD_PARTS;
      float *et = tmp + t * 1024u;
      for (size_t pair = p0; pair < p1; pair++) {
          float sp = spot, sm = spot;
          if (use_accel && ns <= 512u) {
              for (uint32_t step = 0u; step < ns; step += 4u) {
                  float z4[4];
                  base_philox_bm4_f32((uint32_t)pair, step >> 2, tag, k0, k1, z4);
                  for (uint32_t j = 0u; j < 4u && step + j < ns; j++) {
                      et[step + j] = drift + diff * z4[j];
                      if (anti) et[ns + step + j] = drift - diff * z4[j];
                  }
              }
              int cnt = (int)(anti ? (2u * ns) : ns);
              vvexpf(et, et, &cnt);
              for (uint32_t step = 0u; step < ns; step++) {
                  sp *= et[step];
                  S[(size_t)step * np + pair] = sp;
                  if (anti) {
                      sm *= et[ns + step];
                      S[(size_t)step * np + half + pair] = sm;
                  }
              }
          } else {
              for (uint32_t step = 0u; step < ns; step += 4u) {
                  float z4[4];
                  base_philox_bm4_f32((uint32_t)pair, step >> 2, tag, k0, k1, z4);
                  for (uint32_t j = 0u; j < 4u && step + j < ns; j++) {
                      sp *= expf(drift + diff * z4[j]);
                      S[(size_t)(step + j) * np + pair] = sp;
                      if (anti) {
                          sm *= expf(drift - diff * z4[j]);
                          S[(size_t)(step + j) * np + half + pair] = sm;
                      }
                  }
              }
          }
      }
    });

    dispatch_apply(FIN_VS_GCD_PARTS, q, ^(size_t t) {
      size_t p0 = ((size_t)np * t) / FIN_VS_GCD_PARTS;
      size_t p1 = ((size_t)np * (t + 1u)) / FIN_VS_GCD_PARTS;
      const float *last = S + (size_t)(ns - 1u) * np;
      for (size_t p = p0; p < p1; p++) {
          float pay = d->is_put ? (strike - last[p]) : (last[p] - strike);
          cf[p] = pay > 0.0f ? pay : 0.0f;
          ex_s[p] = pay > 0.0f ? ns : 0u;
      }
    });

    double part_ab[FIN_VS_GCD_PARTS][15]; // 10 sym A + 4 B + 1 cnt
    for (int step = (int)ns - 2; step >= 0; step--) {
        const float *row = S + (size_t)step * np;
        double (*pab)[15] = part_ab;
        dispatch_apply(FIN_VS_GCD_PARTS, q, ^(size_t t) {
          size_t p0 = ((size_t)np * t) / FIN_VS_GCD_PARTS;
          size_t p1 = ((size_t)np * (t + 1u)) / FIN_VS_GCD_PARTS;
          double acc[15] = {0.0};
          for (size_t p = p0; p < p1; p++) {
              float y = cf[p] * df;
              cf[p] = y;
              float stv = row[p];
              float pay = d->is_put ? (strike - stv) : (stv - strike);
              if (pay > 0.0f) {
                  double x = fmin((double)(stv * inv_k), 16.0);
                  double ph0 = 1.0, ph1 = 1.0 - x,
                         ph2 = 1.0 - 2.0 * x + 0.5 * x * x,
                         ph3 = 1.0 - 3.0 * x + 1.5 * x * x - (x * x * x) / 6.0;
                  acc[0] += ph0 * ph0;
                  acc[1] += ph1 * ph0; acc[2] += ph1 * ph1;
                  acc[3] += ph2 * ph0; acc[4] += ph2 * ph1; acc[5] += ph2 * ph2;
                  acc[6] += ph3 * ph0; acc[7] += ph3 * ph1; acc[8] += ph3 * ph2;
                  acc[9] += ph3 * ph3;
                  acc[10] += ph0 * y; acc[11] += ph1 * y;
                  acc[12] += ph2 * y; acc[13] += ph3 * y;
                  acc[14] += 1.0;
              }
          }
          memcpy(pab[t], acc, sizeof acc);
        });
        double tot[15] = {0.0};
        for (uint32_t t = 0u; t < FIN_VS_GCD_PARTS; t++) {
            for (int k = 0; k < 15; k++) tot[k] += part_ab[t][k];
        }
        if (tot[14] < 4.0) continue;
        double reg = 1e-6 * ((tot[0] + tot[2] + tot[5] + tot[9]) * 0.25) + 1e-10;
        double A[16] = {
            tot[0] + reg, tot[1], tot[3], tot[6],
            tot[1], tot[2] + reg, tot[4], tot[7],
            tot[3], tot[4], tot[5] + reg, tot[8],
            tot[6], tot[7], tot[8], tot[9] + reg,
        };
        double B[4] = {tot[10], tot[11], tot[12], tot[13]};
        __LAPACK_int n4 = 4, nrhs = 1, info = 0;
        char uplo = 'L';
        dpotrf_(&uplo, &n4, A, &n4, &info);
        if (info != 0) continue;
        dpotrs_(&uplo, &n4, &nrhs, A, &n4, B, &n4, &info);
        if (info != 0) continue;
        const float b0 = (float)B[0], b1 = (float)B[1], b2 = (float)B[2],
                    b3 = (float)B[3];
        const uint32_t tidx = (uint32_t)(step + 1);
        dispatch_apply(FIN_VS_GCD_PARTS, q, ^(size_t t) {
          size_t p0 = ((size_t)np * t) / FIN_VS_GCD_PARTS;
          size_t p1 = ((size_t)np * (t + 1u)) / FIN_VS_GCD_PARTS;
          for (size_t p = p0; p < p1; p++) {
              float stv = row[p];
              float pay = d->is_put ? (strike - stv) : (stv - strike);
              if (pay > 0.0f) {
                  float x = fminf(stv * inv_k, 16.0f);
                  float cont = b0 + b1 * (1.0f - x) +
                               b2 * (1.0f - 2.0f * x + 0.5f * x * x) +
                               b3 * (1.0f - 3.0f * x + 1.5f * x * x -
                                     (x * x * x) * (1.0f / 6.0f));
                  if (pay >= cont) {
                      cf[p] = pay;
                      ex_s[p] = tidx;
                  }
              }
          }
        });
    }

    double sum = 0.0, ec = 0.0, et = 0.0;
    for (uint32_t p = 0u; p < np; p++) {
        cf[p] *= df;
        sum += (double)cf[p];
        if (ex_s[p] > 0u) { ec += 1.0; et += (double)ex_s[p] * (double)dt; }
    }
    double mean = sum / (double)np;
    double se = 0.0;
    if (anti) {
        double vp = 0.0;
        for (uint32_t pair = 0u; pair < half; pair++) {
            double dv = 0.5 * ((double)cf[pair] + (double)cf[half + pair]) - mean;
            vp += dv * dv;
        }
        se = sqrt(vp / ((double)half * (double)(half - 1u)));
    } else {
        double vp = 0.0;
        for (uint32_t p = 0u; p < np; p++) {
            double dv = (double)cf[p] - mean;
            vp += dv * dv;
        }
        se = sqrt(vp / ((double)np * (double)(np - 1u)));
    }
    float imm = fmaxf(d->is_put ? (strike - spot) : (spot - strike), 0.0f);
    out[0] = fmaxf((float)mean, imm);
    out[1] = (float)se;
    out[2] = (float)(ec / (double)np);
    out[3] = ec > 0.0 ? (float)(et / ec) : 0.0f;
    return BM_OK;
}

// 6. Portfolio VaR / CVaR: 10-core zero-malloc Accelerate tiled cblas_sgemm
// + vForce BSM + vDSP_vsort (copies to loss_tmp so pnl_out stays unsorted!)
static bm_status run_var_accel_tiled(fin_vs_state *st)
{
    const bm_fin_var_desc *d = &st->var_desc;
    const uint32_t N = d->n_scen, M = d->n_assets, K = d->n_options;
    const int anti = (d->flags & BM_FIN_VAR_ANTITHETIC) != 0u;
    const uint32_t half = anti ? (N >> 1) : N;
    const uint32_t tag = anti ? 0x56415230u : 0x56415231u;
    const uint32_t k0 = (uint32_t)(d->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(d->seed >> 32);
    const float *chol_l = (const float *)st->b_in0.contents;
    const float *mu = (const float *)st->b_in1.contents;
    const float *delta = (const float *)st->b_in2.contents;
    const float *gamma = (const float *)st->b_in3.contents;
    const bm_fin_var_option *opts =
        (const bm_fin_var_option *)st->b_in4.contents;
    float *pnl_out = (float *)st->b_out0.contents;
    float *sum_out = (float *)st->b_out1.contents;
    float *loss_buf = st->base_scratch2; // [N]
    float *tile_base = st->base_scratch; // FIN_VS_GCD_PARTS * (2*BLK*M + 6*BLK)
    const uint32_t BLK = 1024u;
    const size_t stride_w = 2u * (size_t)BLK * M + 6u * (size_t)BLK;

    float opt_lsk[BM_FIN_VAR_MAX_OPTIONS];
    float opt_dr[BM_FIN_VAR_MAX_OPTIONS];
    float opt_ivst[BM_FIN_VAR_MAX_OPTIONS];
    float opt_vst[BM_FIN_VAR_MAX_OPTIONS];
    float opt_sdfq[BM_FIN_VAR_MAX_OPTIONS];
    float opt_kd[BM_FIN_VAR_MAX_OPTIONS];
    for (uint32_t k = 0u; k < K; k++) {
        const bm_fin_var_option *o = &opts[k];
        float vst = o->vol * sqrtf(o->maturity);
        opt_lsk[k] = logf(o->spot / o->strike);
        opt_dr[k] = (o->rate - o->div_yield + 0.5f * o->vol * o->vol) * o->maturity;
        opt_ivst[k] = 1.0f / vst;
        opt_vst[k] = vst;
        opt_sdfq[k] = o->spot * expf(-o->div_yield * o->maturity);
        opt_kd[k] = o->strike * expf(-o->rate * o->maturity);
    }
    const float *p_lsk = opt_lsk, *p_dr = opt_dr, *p_ivst = opt_ivst,
                *p_vst = opt_vst, *p_sdfq = opt_sdfq, *p_kd = opt_kd;

    double part_sum[FIN_VS_GCD_PARTS] = {0.0};
    double part_sq[FIN_VS_GCD_PARTS] = {0.0};
    double *ps = part_sum, *pq = part_sq;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(FIN_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t s0 = (uint32_t)(((uint64_t)N * t) / FIN_VS_GCD_PARTS);
      uint32_t s1 = (uint32_t)(((uint64_t)N * (t + 1u)) / FIN_VS_GCD_PARTS);
      float *w = tile_base + t * stride_w;
      float *G = w;
      float *Z = w + (size_t)BLK * M;
      float *tb0 = Z + (size_t)BLK * M;
      float *tb1 = tb0 + BLK;
      float *tb2 = tb1 + BLK;
      float *tb3 = tb2 + BLK;
      float *tb4 = tb3 + BLK;
      float *tb5 = tb4 + BLK;
      double sp = 0.0, sq = 0.0;

      for (uint32_t base = s0; base < s1; base += BLK) {
          uint32_t cnt = s1 - base;
          if (cnt > BLK) cnt = BLK;
          for (uint32_t r = 0u; r < cnt; r++) {
              uint32_t s = base + r;
              uint32_t bs = (anti && s >= half) ? (s - half) : s;
              float sgn = (anti && s >= half) ? -1.0f : 1.0f;
              float *gr = G + (size_t)r * M;
              for (uint32_t b = 0u; b * 4u < M; b++) {
                  float z4[4];
                  base_philox_bm4_f32(bs, b, tag, k0, k1, z4);
                  for (uint32_t j = 0u; j < 4u && b * 4u + j < M; j++) {
                      gr[b * 4u + j] = sgn * z4[j];
                  }
              }
          }
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)cnt, (int)M,
                      (int)M, 1.0f, G, (int)M, chol_l, (int)M, 0.0f, Z, (int)M);
          for (uint32_t r = 0u; r < cnt; r++) {
              float *zr = Z + (size_t)r * M;
              float acc = 0.0f;
              for (uint32_t i = 0u; i < M; i++) {
                  float ri = mu[i] + zr[i];
                  zr[i] = ri;
                  acc += delta[i] * ri + 0.5f * gamma[i] * ri * ri;
              }
              tb5[r] = acc;
          }
          int ic = (int)cnt;
          for (uint32_t k = 0u; k < K; k++) {
              uint32_t ai = opts[k].asset_idx;
              for (uint32_t r = 0u; r < cnt; r++) {
                  float ra = Z[(size_t)r * M + ai];
                  tb0[r] = ra;
                  float d1 = (p_lsk[k] + ra + p_dr[k]) * p_ivst[k];
                  float d2 = d1 - p_vst[k];
                  tb1[r] = d1 * (float)FIN_VS_INV_SQRT2;
                  tb2[r] = d2 * (float)FIN_VS_INV_SQRT2;
              }
              vvexpf(tb0, tb0, &ic);
              for (uint32_t r = 0u; r < cnt; r++) {
                  tb3[r] = erff(tb1[r]);
                  tb4[r] = erff(tb2[r]);
              }
              float pos = opts[k].position, bp = opts[k].base_price,
                    sdfq = p_sdfq[k], kd = p_kd[k];
              if (!opts[k].is_put) {
                  for (uint32_t r = 0u; r < cnt; r++) {
                      float n1 = 0.5f * (1.0f + tb3[r]);
                      float n2 = 0.5f * (1.0f + tb4[r]);
                      float val = sdfq * tb0[r] * n1 - kd * n2;
                      tb5[r] += pos * (val - bp);
                  }
              } else {
                  for (uint32_t r = 0u; r < cnt; r++) {
                      float nm1 = 0.5f * (1.0f - tb3[r]);
                      float nm2 = 0.5f * (1.0f - tb4[r]);
                      float val = kd * nm2 - sdfq * tb0[r] * nm1;
                      tb5[r] += pos * (val - bp);
                  }
              }
          }
          for (uint32_t r = 0u; r < cnt; r++) {
              float pv = tb5[r];
              pnl_out[base + r] = pv;
              loss_buf[base + r] = -pv;
              sp += (double)pv;
              sq += (double)pv * (double)pv;
          }
      }
      ps[t] = sp;
      pq[t] = sq;
    });

    vDSP_vsort(loss_buf, (vDSP_Length)N, +1);
    uint32_t kv = (uint32_t)floor((double)d->alpha * (double)(N - 1u));
    if (kv >= N) kv = N - 1u;
    float var_v = loss_buf[kv];
    double csum = 0.0;
    for (uint32_t j = kv; j < N; j++) csum += (double)loss_buf[j];
    double cvar_v = csum / (double)(N - kv);
    double sum_p = 0.0, sum_q = 0.0;
    for (uint32_t t = 0u; t < FIN_VS_GCD_PARTS; t++) {
        sum_p += part_sum[t];
        sum_q += part_sq[t];
    }
    double mean = sum_p / (double)N;
    double var_p = fmax((sum_q - (double)N * mean * mean) / (double)(N - 1u), 0.0);
    sum_out[0] = var_v;
    sum_out[1] = (float)(cvar_v >= (double)var_v ? cvar_v : (double)var_v);
    sum_out[2] = (float)mean;
    sum_out[3] = (float)sqrt(var_p);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple MPSGraph (L1 / L0 / exL1 / exL0 + .ev) Builders & Runners
// ---------------------------------------------------------------------------

static BMVsFinCand *make_mpsg_cand(
    NSString *name, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    NSArray<id<MTLBuffer>> *owned, MPSGraphOptimization opt_level,
    int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;
    BMVsFinCand *cand = [BMVsFinCand new];
    cand.name = name;
    cand.kind = FIN_CAND_MPSGRAPH;
    cand.useExec = use_exec;
    cand.useEvent = 0;
    cand.graph = g;
    cand.feeds = feeds;
    cand.res = res;
    cand.ownedBufs = owned;

    if (use_exec) {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary new];
        for (MPSGraphTensor *k in feeds) {
            MPSGraphTensorData *td = feeds[k];
            ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                     dataType:td.dataType];
        }
        NSArray<MPSGraphTensor *> *targets = res.allKeys;
        MPSGraphDevice *gdev =
            [MPSGraphDevice deviceWithMTLDevice:g_fin_vs_dev];
        MPSGraphExecutable *exec = nil;
        @try {
            exec = [g compileWithDevice:gdev
                                  feeds:ft
                          targetTensors:targets
                       targetOperations:nil
                  compilationDescriptor:cd];
        } @catch (NSException *ex) {
            (void)ex;
            return nil;
        }
        if (exec == nil) return nil;
        NSMutableArray<MPSGraphTensorData *> *in_a = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.feedTensors) {
            MPSGraphTensorData *d = feeds[t];
            if (d == nil) return nil;
            [in_a addObject:d];
        }
        NSMutableArray<MPSGraphTensorData *> *out_a = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.targetTensors) {
            MPSGraphTensorData *d = res[t];
            if (d == nil) return nil;
            [out_a addObject:d];
        }
        cand.exec = exec;
        cand.execIn = in_a;
        cand.execOut = out_a;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;
    }
    return cand;
}

static void add_mpsg_variants(
    NSMutableArray<BMVsFinCand *> *list, NSString *prefix, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    NSArray<id<MTLBuffer>> *owned)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSString *nm = [NSString
                stringWithFormat:@"%@.%s%s", prefix, ex ? "ex" : "", olbl[oi]];
            BMVsFinCand *c = make_mpsg_cand(nm, g, feeds, res, owned, opts[oi],
                                            ex);
            if (c != nil) [list addObject:c];
        }
    }
}

static bm_status run_mpsg_once(BMVsFinCand *cand, int use_event)
{
    @try {
        id<MTLCommandBuffer> raw = [g_fin_vs_queue commandBuffer];
        if (raw == nil) return BM_ERR_GPU;
        MPSCommandBuffer *mcb =
            [[MPSCommandBuffer alloc] initWithCommandBuffer:raw];
        if (cand.useExec) {
            [cand.exec encodeToCommandBuffer:mcb
                                 inputsArray:cand.execIn
                                resultsArray:cand.execOut
                         executionDescriptor:nil];
        } else {
            [cand.graph encodeToCommandBuffer:mcb
                                        feeds:cand.feeds
                             targetOperations:nil
                            resultsDictionary:cand.res
                          executionDescriptor:cand.execDesc];
        }
        return wait_cb_vs(mcb.commandBuffer, use_event);
    } @catch (NSException *ex) {
        (void)ex;
        return BM_ERR_METAL;
    }
}

static MPSGraphTensor *mpsg_f32_const(MPSGraph *g, float v)
{
    return [g constantWithScalar:(double)v dataType:MPSDataTypeFloat32];
}

static MPSGraphTensor *mpsg_norm_cdf(MPSGraph *g, MPSGraphTensor *x)
{
    MPSGraphTensor *inv_sq2 = mpsg_f32_const(g, (float)FIN_VS_INV_SQRT2);
    MPSGraphTensor *half = mpsg_f32_const(g, 0.5f);
    MPSGraphTensor *one = mpsg_f32_const(g, 1.0f);
    MPSGraphTensor *er = [g erfWithTensor:[g multiplicationWithPrimaryTensor:x
                                                             secondaryTensor:inv_sq2
                                                                        name:nil]
                                     name:nil];
    return [g multiplicationWithPrimaryTensor:half
                              secondaryTensor:[g additionWithPrimaryTensor:one
                                                           secondaryTensor:er
                                                                      name:nil]
                                         name:nil];
}

// 1. MPSGraph BSM + 5 Greeks ([6, N])
static void build_bsm_mpsg_cands(fin_vs_state *st,
                                 NSMutableArray<BMVsFinCand *> *cands)
{
    const uint32_t n = st->bsm_desc.n;
    NSArray<NSNumber *> *sh1 = @[ @(n) ];
    NSArray<NSNumber *> *sh6 = @[ @6, @(n) ];
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *p_s =
        [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"S"];
    MPSGraphTensor *p_k =
        [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"K"];
    MPSGraphTensor *p_r =
        [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"r"];
    MPSGraphTensor *p_q =
        [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"q"];
    MPSGraphTensor *p_v =
        [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"v"];
    MPSGraphTensor *p_t =
        [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"T"];
    MPSGraphTensor *p_ip =
        [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"ip"];

    MPSGraphTensor *half = mpsg_f32_const(g, 0.5f);
    MPSGraphTensor *mhalf = mpsg_f32_const(g, -0.5f);
    MPSGraphTensor *one = mpsg_f32_const(g, 1.0f);
    MPSGraphTensor *two = mpsg_f32_const(g, 2.0f);
    MPSGraphTensor *inv_sq2pi = mpsg_f32_const(g, (float)FIN_VS_INV_SQRT2PI);

    MPSGraphTensor *sqt = [g squareRootWithTensor:p_t name:nil];
    MPSGraphTensor *vst = [g multiplicationWithPrimaryTensor:p_v
                                             secondaryTensor:sqt
                                                        name:nil];
    MPSGraphTensor *lsk =
        [g subtractionWithPrimaryTensor:[g logarithmWithTensor:p_s name:nil]
                        secondaryTensor:[g logarithmWithTensor:p_k name:nil]
                                   name:nil];
    MPSGraphTensor *v2h = [g multiplicationWithPrimaryTensor:half
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:p_v
                                                                                secondaryTensor:p_v
                                                                                           name:nil]
                                                        name:nil];
    MPSGraphTensor *rq = [g subtractionWithPrimaryTensor:p_r
                                         secondaryTensor:p_q
                                                    name:nil];
    MPSGraphTensor *dr =
        [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:rq
                                                        secondaryTensor:v2h
                                                                   name:nil]
                           secondaryTensor:p_t
                                      name:nil];
    MPSGraphTensor *d1 =
        [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:lsk
                                                  secondaryTensor:dr
                                                             name:nil]
                     secondaryTensor:vst
                                name:nil];
    MPSGraphTensor *d2 =
        [g subtractionWithPrimaryTensor:d1 secondaryTensor:vst name:nil];
    MPSGraphTensor *dfr =
        [g exponentWithTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:p_r
                                                                       secondaryTensor:p_t
                                                                                  name:nil]
                                               name:nil]
                         name:nil];
    MPSGraphTensor *dfq =
        [g exponentWithTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:p_q
                                                                       secondaryTensor:p_t
                                                                                  name:nil]
                                               name:nil]
                         name:nil];
    MPSGraphTensor *sd =
        [g multiplicationWithPrimaryTensor:p_s secondaryTensor:dfq name:nil];
    MPSGraphTensor *kd =
        [g multiplicationWithPrimaryTensor:p_k secondaryTensor:dfr name:nil];
    MPSGraphTensor *nd1 = mpsg_norm_cdf(g, d1);
    MPSGraphTensor *nd2 = mpsg_norm_cdf(g, d2);
    MPSGraphTensor *nmd1 =
        [g subtractionWithPrimaryTensor:one secondaryTensor:nd1 name:nil];
    MPSGraphTensor *nmd2 =
        [g subtractionWithPrimaryTensor:one secondaryTensor:nd2 name:nil];
    MPSGraphTensor *pdf = [g multiplicationWithPrimaryTensor:inv_sq2pi
                                             secondaryTensor:
                                                 [g exponentWithTensor:
                                                        [g multiplicationWithPrimaryTensor:mhalf
                                                                           secondaryTensor:
                                                                               [g multiplicationWithPrimaryTensor:d1
                                                                                                  secondaryTensor:d1
                                                                                                             name:nil]
                                                                                      name:nil]
                                                                  name:nil]
                                                        name:nil];
    MPSGraphTensor *is_call =
        [g subtractionWithPrimaryTensor:one secondaryTensor:p_ip name:nil];

    MPSGraphTensor *c_pr =
        [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sd secondaryTensor:nd1 name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:kd secondaryTensor:nd2 name:nil]
                                   name:nil];
    MPSGraphTensor *p_pr =
        [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kd secondaryTensor:nmd2 name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:sd secondaryTensor:nmd1 name:nil]
                                   name:nil];
    MPSGraphTensor *out_pr =
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:is_call secondaryTensor:c_pr name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:p_ip secondaryTensor:p_pr name:nil]
                                name:nil];

    MPSGraphTensor *c_de =
        [g multiplicationWithPrimaryTensor:dfq secondaryTensor:nd1 name:nil];
    MPSGraphTensor *p_de = [g negativeWithTensor:
                                  [g multiplicationWithPrimaryTensor:dfq secondaryTensor:nmd1 name:nil]
                                            name:nil];
    MPSGraphTensor *out_de =
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:is_call secondaryTensor:c_de name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:p_ip secondaryTensor:p_de name:nil]
                                name:nil];

    MPSGraphTensor *out_ga =
        [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dfq secondaryTensor:pdf name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:p_s secondaryTensor:vst name:nil]
                                name:nil];
    MPSGraphTensor *out_ve =
        [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sd secondaryTensor:pdf name:nil]
                           secondaryTensor:sqt
                                      name:nil];

    MPSGraphTensor *th0 = [g negativeWithTensor:
                                 [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:
                                                                     [g multiplicationWithPrimaryTensor:sd secondaryTensor:pdf name:nil]
                                                                                 secondaryTensor:p_v
                                                                                            name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:two secondaryTensor:sqt name:nil]
                                                         name:nil]
                                           name:nil];
    MPSGraphTensor *rkd = [g multiplicationWithPrimaryTensor:p_r secondaryTensor:kd name:nil];
    MPSGraphTensor *qsd = [g multiplicationWithPrimaryTensor:p_q secondaryTensor:sd name:nil];
    MPSGraphTensor *c_th =
        [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:th0
                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:rkd secondaryTensor:nd2 name:nil]
                                                                name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:qsd secondaryTensor:nd1 name:nil]
                                name:nil];
    MPSGraphTensor *p_th =
        [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:th0
                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:rkd secondaryTensor:nmd2 name:nil]
                                                                name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:qsd secondaryTensor:nmd1 name:nil]
                                   name:nil];
    MPSGraphTensor *out_th =
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:is_call secondaryTensor:c_th name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:p_ip secondaryTensor:p_th name:nil]
                                name:nil];

    MPSGraphTensor *kdt = [g multiplicationWithPrimaryTensor:kd secondaryTensor:p_t name:nil];
    MPSGraphTensor *c_rh = [g multiplicationWithPrimaryTensor:kdt secondaryTensor:nd2 name:nil];
    MPSGraphTensor *p_rh =
        [g negativeWithTensor:[g multiplicationWithPrimaryTensor:kdt secondaryTensor:nmd2 name:nil]
                         name:nil];
    MPSGraphTensor *out_rh =
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:is_call secondaryTensor:c_rh name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:p_ip secondaryTensor:p_rh name:nil]
                                name:nil];

    MPSGraphTensor *stacked =
        [g stackTensors:@[ out_pr, out_de, out_ga, out_ve, out_th, out_rh ]
                   axis:0
                   name:@"out"];

    MPSGraphTensorData *td_s = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_k = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_r = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_q = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in3 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_v = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in4 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in5 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ip = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_put_f32 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:sh6 dataType:MPSDataTypeFloat32];

    add_mpsg_variants(cands, @"mpsg", g,
                      @{p_s : td_s, p_k : td_k, p_r : td_r, p_q : td_q,
                        p_v : td_v, p_t : td_t, p_ip : td_ip},
                      @{stacked : td_out}, nil);
}

// 2. MPSGraph Safeguarded Halley Implied Volatility (8 unrolled iterations)
static void build_iv_mpsg_cands(fin_vs_state *st,
                                NSMutableArray<BMVsFinCand *> *cands)
{
    const uint32_t n = st->iv_desc.n;
    NSArray<NSNumber *> *sh1 = @[ @(n) ];
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *p_pr = [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"pr"];
    MPSGraphTensor *p_s = [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"S"];
    MPSGraphTensor *p_k = [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"K"];
    MPSGraphTensor *p_r = [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"r"];
    MPSGraphTensor *p_q = [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"q"];
    MPSGraphTensor *p_t = [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"T"];
    MPSGraphTensor *p_ip = [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"ip"];

    MPSGraphTensor *zero = mpsg_f32_const(g, 0.0f);
    MPSGraphTensor *half = mpsg_f32_const(g, 0.5f);
    MPSGraphTensor *mhalf = mpsg_f32_const(g, -0.5f);
    MPSGraphTensor *one = mpsg_f32_const(g, 1.0f);
    MPSGraphTensor *two = mpsg_f32_const(g, 2.0f);
    MPSGraphTensor *sq2pi = mpsg_f32_const(g, 2.50662827f);
    MPSGraphTensor *inv_sq2pi = mpsg_f32_const(g, (float)FIN_VS_INV_SQRT2PI);
    MPSGraphTensor *eps = mpsg_f32_const(g, 1e-12f);

    MPSGraphTensor *sqt = [g squareRootWithTensor:p_t name:nil];
    MPSGraphTensor *dfr = [g exponentWithTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:p_r secondaryTensor:p_t name:nil] name:nil] name:nil];
    MPSGraphTensor *dfq = [g exponentWithTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:p_q secondaryTensor:p_t name:nil] name:nil] name:nil];
    MPSGraphTensor *sd = [g multiplicationWithPrimaryTensor:p_s secondaryTensor:dfq name:nil];
    MPSGraphTensor *kd = [g multiplicationWithPrimaryTensor:p_k secondaryTensor:dfr name:nil];
    MPSGraphTensor *c_intr = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:sd secondaryTensor:kd name:nil] secondaryTensor:zero name:nil];
    MPSGraphTensor *p_intr = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:kd secondaryTensor:sd name:nil] secondaryTensor:zero name:nil];
    MPSGraphTensor *is_call = [g subtractionWithPrimaryTensor:one secondaryTensor:p_ip name:nil];
    MPSGraphTensor *intr = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:is_call secondaryTensor:c_intr name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:p_ip secondaryTensor:p_intr name:nil]
                                                   name:nil];
    MPSGraphTensor *tv = [g subtractionWithPrimaryTensor:p_pr secondaryTensor:intr name:nil];
    MPSGraphTensor *x = [g subtractionWithPrimaryTensor:[g logarithmWithTensor:sd name:nil]
                                        secondaryTensor:[g logarithmWithTensor:kd name:nil]
                                                   name:nil];
    MPSGraphTensor *sc = [g maximumWithPrimaryTensor:sd secondaryTensor:kd name:nil];
    MPSGraphTensor *otm_put = [g greaterThanWithPrimaryTensor:sd secondaryTensor:kd name:nil];

    MPSGraphTensor *lo = mpsg_f32_const(g, 1e-4f);
    MPSGraphTensor *hi = mpsg_f32_const(g, 10.0f);
    MPSGraphTensor *g1 = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:sq2pi secondaryTensor:sqt name:nil]
                                            secondaryTensor:[g divisionWithPrimaryTensor:tv secondaryTensor:sc name:nil]
                                                       name:nil];
    MPSGraphTensor *infl = [g squareRootWithTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:two secondaryTensor:[g absoluteWithTensor:x name:nil] name:nil]
                                                                secondaryTensor:p_t name:nil] name:nil];
    MPSGraphTensor *sig = [g clampWithTensor:[g maximumWithPrimaryTensor:g1 secondaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, 0.75f) secondaryTensor:infl name:nil] name:nil]
                               minValueTensor:mpsg_f32_const(g, 0.02f)
                               maxValueTensor:mpsg_f32_const(g, 8.0f)
                                         name:nil];

    for (int it = 0; it < 12; it++) {
        MPSGraphTensor *vst = [g multiplicationWithPrimaryTensor:sig secondaryTensor:sqt name:nil];
        MPSGraphTensor *d1 = [g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:x secondaryTensor:vst name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:vst name:nil]
                                                     name:nil];
        MPSGraphTensor *d2 = [g subtractionWithPrimaryTensor:d1 secondaryTensor:vst name:nil];
        MPSGraphTensor *nd1 = mpsg_norm_cdf(g, d1);
        MPSGraphTensor *nd2 = mpsg_norm_cdf(g, d2);
        MPSGraphTensor *p_c = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sd secondaryTensor:nd1 name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:kd secondaryTensor:nd2 name:nil]
                                                         name:nil];
        MPSGraphTensor *p_p = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kd secondaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:nd2 name:nil] name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:sd secondaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:nd1 name:nil] name:nil]
                                                         name:nil];
        MPSGraphTensor *p = [g maximumWithPrimaryTensor:[g selectWithPredicateTensor:otm_put truePredicateTensor:p_p falsePredicateTensor:p_c name:nil]
                                        secondaryTensor:zero
                                                   name:nil];
        MPSGraphTensor *diff = [g subtractionWithPrimaryTensor:p secondaryTensor:tv name:nil];
        MPSGraphTensor *lt = [g lessThanWithPrimaryTensor:diff secondaryTensor:zero name:nil];
        lo = [g selectWithPredicateTensor:lt truePredicateTensor:[g maximumWithPrimaryTensor:lo secondaryTensor:sig name:nil] falsePredicateTensor:lo name:nil];
        hi = [g selectWithPredicateTensor:lt truePredicateTensor:hi falsePredicateTensor:[g minimumWithPrimaryTensor:hi secondaryTensor:sig name:nil] name:nil];

        MPSGraphTensor *pdf = [g multiplicationWithPrimaryTensor:inv_sq2pi
                                                 secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:mhalf secondaryTensor:[g multiplicationWithPrimaryTensor:d1 secondaryTensor:d1 name:nil] name:nil] name:nil]
                                                            name:nil];
        MPSGraphTensor *vega = [g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sd secondaryTensor:pdf name:nil] secondaryTensor:sqt name:nil]
                                           secondaryTensor:eps
                                                      name:nil];
        MPSGraphTensor *h = [g divisionWithPrimaryTensor:diff secondaryTensor:vega name:nil];
        MPSGraphTensor *d12s = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:d1 secondaryTensor:d2 name:nil]
                                            secondaryTensor:sig name:nil];
        MPSGraphTensor *dn = [g clampWithTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:[g multiplicationWithPrimaryTensor:h secondaryTensor:d12s name:nil] name:nil] name:nil]
                                 minValueTensor:mpsg_f32_const(g, 0.25f)
                                 maxValueTensor:mpsg_f32_const(g, 4.0f)
                                           name:nil];
        MPSGraphTensor *cand = [g subtractionWithPrimaryTensor:sig secondaryTensor:[g divisionWithPrimaryTensor:h secondaryTensor:dn name:nil] name:nil];
        MPSGraphTensor *mid = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:lo secondaryTensor:hi name:nil] name:nil];
        MPSGraphTensor *in_b = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:cand secondaryTensor:lo name:nil]
                                              secondaryTensor:[g lessThanWithPrimaryTensor:cand secondaryTensor:hi name:nil]
                                                         name:nil];
        sig = [g selectWithPredicateTensor:in_b truePredicateTensor:cand falsePredicateTensor:mid name:nil];
    }

    MPSGraphTensorData *td_pr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_k = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_r = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in3 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_q = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in4 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in5 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ip = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_put_f32 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_iv = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:sh1 dataType:MPSDataTypeFloat32];

    add_mpsg_variants(cands, @"mpsg", g,
                      @{p_pr : td_pr, p_s : td_s, p_k : td_k, p_r : td_r,
                        p_q : td_q, p_t : td_t, p_ip : td_ip},
                      @{sig : td_iv}, nil);
}

// Helper: invert constant-coefficient tridiagonal matrix T(a, b, c) of size m
// into row-major M_inv[m, m] using O(m^2) rank-1 Greens function.
static void invert_const_tridiag_f32(uint32_t m, double a, double b, double c,
                                     float *inv_out)
{
    // Solve T * col_k = e_k via factored Thomas in O(m^2)
    double *cp = (double *)malloc(m * sizeof(double));
    double *invd = (double *)malloc(m * sizeof(double));
    double *y = (double *)malloc(m * sizeof(double));
    if (!cp || !invd || !y) { free(cp); free(invd); free(y); return; }
    invd[0] = 1.0 / b;
    cp[0] = c * invd[0];
    for (uint32_t i = 1u; i < m; i++) {
        invd[i] = 1.0 / (b - a * cp[i - 1u]);
        cp[i] = (i + 1u < m) ? (c * invd[i]) : 0.0;
    }
    for (uint32_t col = 0u; col < m; col++) {
        for (uint32_t i = 0u; i < col; i++) y[i] = 0.0;
        y[col] = invd[col];
        for (uint32_t i = col + 1u; i < m; i++) y[i] = (-a * y[i - 1u]) * invd[i];
        double xv = y[m - 1u];
        inv_out[(size_t)(m - 1u) * m + col] = (float)xv;
        for (int i = (int)m - 2; i >= 0; i--) {
            xv = y[i] - cp[i] * xv;
            inv_out[(size_t)i * m + col] = (float)xv;
        }
    }
    free(cp); free(invd); free(y);
}

// 3. MPSGraph 1D American PDE (operator-split batched M_inv * rhs + max payoff)
static void build_pde1d_mpsg_cands(fin_vs_state *st,
                                   NSMutableArray<BMVsFinCand *> *cands)
{
    const uint32_t B = st->pde1d_desc.batch;
    const uint32_t n_s = st->pde1d_desc.n_s;
    const uint32_t n_t = st->pde1d_desc.n_t;
    const uint32_t m = n_s - 2u;
    if (n_t < 2u) return;
    size_t mat_bytes = (size_t)B * (size_t)m * (size_t)m * sizeof(float);
    // Stay well inside memory budget
    if (mat_bytes > (size_t)1200u * 1024u * 1024u) return;

    const bm_fin_pde1d_contract *cs =
        (const bm_fin_pde1d_contract *)st->b_in0.contents;
    id<MTLBuffer> b_mcn = new_shared_buf(mat_bytes);
    id<MTLBuffer> b_pay = new_shared_buf((size_t)B * m * sizeof(float));
    id<MTLBuffer> b_bc = new_shared_buf((size_t)B * m * sizeof(float));
    id<MTLBuffer> b_bc_be = new_shared_buf((size_t)B * m * sizeof(float));
    id<MTLBuffer> b_ar = new_shared_buf((size_t)B * 3u * sizeof(float));
    id<MTLBuffer> b_w = new_shared_buf((size_t)B * 3u * m * sizeof(float));
    if (!b_mcn || !b_pay || !b_bc || !b_bc_be || !b_ar || !b_w) return;

    float *mcn_p = (float *)b_mcn.contents;
    float *pay_p = (float *)b_pay.contents;
    float *bc_p = (float *)b_bc.contents;
    float *bc_be_p = (float *)b_bc_be.contents;
    float *ar_p = (float *)b_ar.contents;
    float *w_p = (float *)b_w.contents;
    memset(bc_p, 0, (size_t)B * m * sizeof(float));
    memset(bc_be_p, 0, (size_t)B * m * sizeof(float));
    memset(w_p, 0, (size_t)B * 3u * m * sizeof(float));

    dispatch_apply(B, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t b) {
      const bm_fin_pde1d_contract *c = &cs[b];
      double spot = c->spot, strike = c->strike, rate = c->rate,
             qv = c->div_yield, vol = c->vol, T = c->maturity;
      double xs = log(spot), xk = log(strike);
      double mu = rate - qv - 0.5 * vol * vol;
      double hw = fmax(5.5 * vol * sqrt(T), 0.5);
      double x_min = fmin(xs, xk) - hw - fmax(-mu * T, 0.0);
      double x_max = fmax(xs, xk) + hw + fmax(mu * T, 0.0);
      double dx = (x_max - x_min) / (double)(n_s - 1u);
      double dt = T / (double)n_t;
      double alpha = 0.5 * vol * vol / (dx * dx);
      double beta = mu / (2.0 * dx);
      double l_lo, l_mid, l_hi;
      if (fabs(beta) <= alpha) {
          l_lo = alpha - beta; l_mid = -2.0 * alpha - rate; l_hi = alpha + beta;
      } else if (mu >= 0.0) {
          double up = mu / dx;
          l_lo = alpha; l_mid = -2.0 * alpha - up - rate; l_hi = alpha + up;
      } else {
          double dn = -mu / dx;
          l_lo = alpha + dn; l_mid = -2.0 * alpha - dn - rate; l_hi = alpha;
      }
      double al = -0.5 * dt * l_lo, bl = 1.0 - 0.5 * dt * l_mid, cl = -0.5 * dt * l_hi;
      double ar = 0.5 * dt * l_lo, br = 1.0 + 0.5 * dt * l_mid, cr = 0.5 * dt * l_hi;
      invert_const_tridiag_f32(m, al, bl, cl, mcn_p + b * (size_t)m * m);
      ar_p[b * 3u + 0u] = (float)ar;
      ar_p[b * 3u + 1u] = (float)br;
      ar_p[b * 3u + 2u] = (float)cr;
      double b_lo = c->is_put ? fmax(strike - exp(x_min), 0.0) : 0.0;
      double b_hi = !c->is_put ? fmax(exp(x_max) - strike, 0.0) : 0.0;
      bc_p[b * (size_t)m + 0u] = (float)((ar - al) * b_lo);
      bc_p[b * (size_t)m + m - 1u] = (float)((cr - cl) * b_hi);
      bc_be_p[b * (size_t)m + 0u] = (float)(-al * b_lo);
      bc_be_p[b * (size_t)m + m - 1u] = (float)(-cl * b_hi);
      for (uint32_t k = 0u; k < m; k++) {
          double sv = exp(x_min + (double)(k + 1u) * dx);
          double pv = c->is_put ? (strike - sv) : (sv - strike);
          pay_p[b * (size_t)m + k] = (float)(pv > 0.0 ? pv : 0.0);
      }
      // Cubic interpolation weights for Price, Delta, Gamma
      double pos = (xs - x_min) / dx;
      int idx = (int)floor(pos);
      if (idx < 2) idx = 2;
      if (idx > (int)n_s - 4) idx = (int)n_s - 4;
      double u = pos - (double)idx;
      double ww[4] = {-u * (u - 1.0) * (u - 2.0) / 6.0,
                      (u + 1.0) * (u - 1.0) * (u - 2.0) * 0.5,
                      -(u + 1.0) * u * (u - 2.0) * 0.5,
                      (u + 1.0) * u * (u - 1.0) / 6.0};
      double dw[4] = {-(3.0 * u * u - 6.0 * u + 2.0) / (6.0 * dx),
                      (3.0 * u * u - 4.0 * u - 1.0) * 0.5 / dx,
                      -(3.0 * u * u - 2.0 * u - 2.0) * 0.5 / dx,
                      (3.0 * u * u - 1.0) / (6.0 * dx)};
      double d2[4] = {-(u - 1.0) / (dx * dx), (3.0 * u - 2.0) / (dx * dx),
                      -(3.0 * u - 1.0) / (dx * dx), u / (dx * dx)};
      for (int q = 0; q < 4; q++) {
          uint32_t km = (uint32_t)(idx - 1 + q - 1);
          w_p[(b * 3u + 0u) * m + km] = (float)ww[q];
          w_p[(b * 3u + 1u) * m + km] = (float)(dw[q] / spot);
          w_p[(b * 3u + 2u) * m + km] = (float)((d2[q] - dw[q]) / (spot * spot));
      }
    });

    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *p_mcn = [g placeholderWithShape:@[ @(B), @(m), @(m) ]
                                               dataType:MPSDataTypeFloat32
                                                   name:@"Minv"];
        MPSGraphTensor *p_pay = [g placeholderWithShape:@[ @(B), @(m), @1 ]
                                               dataType:MPSDataTypeFloat32
                                                   name:@"pay"];
        MPSGraphTensor *p_bc = [g placeholderWithShape:@[ @(B), @(m), @1 ]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"bc"];
        MPSGraphTensor *p_bc_be = [g placeholderWithShape:@[ @(B), @(m), @1 ]
                                                 dataType:MPSDataTypeFloat32
                                                     name:@"bc_be"];
        MPSGraphTensor *p_ar = [g placeholderWithShape:@[ @(B), @3 ]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"ar"];
        MPSGraphTensor *p_w = [g placeholderWithShape:@[ @(B), @3, @(m) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"W"];
        MPSGraphTensor *ar0 = [g reshapeTensor:[g sliceTensor:p_ar dimension:1 start:0 length:1 name:nil]
                                     withShape:@[ @(B), @1, @1 ] name:nil];
        MPSGraphTensor *br0 = [g reshapeTensor:[g sliceTensor:p_ar dimension:1 start:1 length:1 name:nil]
                                     withShape:@[ @(B), @1, @1 ] name:nil];
        MPSGraphTensor *cr0 = [g reshapeTensor:[g sliceTensor:p_ar dimension:1 start:2 length:1 name:nil]
                                     withShape:@[ @(B), @1, @1 ] name:nil];
        MPSGraphTensor *z1 = [g constantWithScalar:0.0
                                             shape:@[ @(B), @1, @1 ]
                                          dataType:MPSDataTypeFloat32];
        // Two Rannacher implicit half-steps reuse p_mcn = (I - 0.5*dt*L)^{-1}
        MPSGraphTensor *v_init = p_pay;
        for (int rs = 0; rs < 2; rs++) {
            MPSGraphTensor *vr = [g matrixMultiplicationWithPrimaryTensor:p_mcn
                                                          secondaryTensor:[g additionWithPrimaryTensor:v_init secondaryTensor:p_bc_be name:nil]
                                                                     name:nil];
            v_init = [g maximumWithPrimaryTensor:vr secondaryTensor:p_pay name:nil];
        }
        NSArray<MPSGraphTensor *> *fin =
            [g forLoopWithNumberOfIterations:[g constantWithScalar:(double)(n_t - 1u) dataType:MPSDataTypeInt32]
                               initialBodyArguments:@[ v_init ]
                                               body:^NSArray<MPSGraphTensor *> *(
                                                   MPSGraphTensor *idx_t,
                                                   NSArray<MPSGraphTensor *> *args) {
              (void)idx_t;
              MPSGraphTensor *v = args[0];
              MPSGraphTensor *vl = [g concatTensors:@[ z1, [g sliceTensor:v dimension:1 start:0 length:(NSInteger)(m - 1u) name:nil] ]
                                          dimension:1 name:nil];
              MPSGraphTensor *vr = [g concatTensors:@[ [g sliceTensor:v dimension:1 start:1 length:(NSInteger)(m - 1u) name:nil], z1 ]
                                          dimension:1 name:nil];
              MPSGraphTensor *rhs = [g additionWithPrimaryTensor:
                                           [g additionWithPrimaryTensor:
                                                  [g multiplicationWithPrimaryTensor:ar0 secondaryTensor:vl name:nil]
                                                        secondaryTensor:
                                                  [g multiplicationWithPrimaryTensor:br0 secondaryTensor:v name:nil]
                                                                   name:nil]
                                                 secondaryTensor:
                                           [g additionWithPrimaryTensor:
                                                  [g multiplicationWithPrimaryTensor:cr0 secondaryTensor:vr name:nil]
                                                        secondaryTensor:p_bc
                                                                   name:nil]
                                                            name:nil];
              MPSGraphTensor *vn = [g matrixMultiplicationWithPrimaryTensor:p_mcn
                                                            secondaryTensor:rhs
                                                                       name:nil];
              return @[ [g maximumWithPrimaryTensor:vn secondaryTensor:p_pay name:nil] ];
            }
                                               name:@"pde1d_loop"];
        MPSGraphTensor *vfin = fin[0];
        MPSGraphTensor *pdg = [g squeezeTensor:[g matrixMultiplicationWithPrimaryTensor:p_w secondaryTensor:vfin name:nil]
                                          axis:2 name:nil]; // [B, 3]
        MPSGraphTensor *out_p = [g squeezeTensor:[g sliceTensor:pdg dimension:1 start:0 length:1 name:nil] axis:1 name:@"price"];
        MPSGraphTensor *out_d = [g squeezeTensor:[g sliceTensor:pdg dimension:1 start:1 length:1 name:nil] axis:1 name:@"delta"];
        MPSGraphTensor *out_g = [g squeezeTensor:[g sliceTensor:pdg dimension:1 start:2 length:1 name:nil] axis:1 name:@"gamma"];

        MPSGraphTensorData *td_m = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_mcn shape:@[ @(B), @(m), @(m) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_p = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_pay shape:@[ @(B), @(m), @1 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_bc = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_bc shape:@[ @(B), @(m), @1 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_bc_be = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_bc_be shape:@[ @(B), @(m), @1 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_ar = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_ar shape:@[ @(B), @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_w shape:@[ @(B), @3, @(m) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_op = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:@[ @(B) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_od = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out1 shape:@[ @(B) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_og = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out2 shape:@[ @(B) ] dataType:MPSDataTypeFloat32];

        add_mpsg_variants(cands, @"mpsg", g,
                          @{p_mcn : td_m, p_pay : td_p, p_bc : td_bc,
                            p_bc_be : td_bc_be, p_ar : td_ar, p_w : td_w},
                          @{out_p : td_op, out_d : td_od, out_g : td_og},
                          @[ b_mcn, b_pay, b_bc, b_bc_be, b_ar, b_w ]);
    } @catch (NSException *ex) {
        (void)ex;
    }
}

// Helper: MPSGraph Philox4x32-10 + Box-Muller generating [..., 4] float32 N(0,1)
static MPSGraphTensor *mpsg_philox_bm4(MPSGraph *g, MPSGraphTensor *c0_u32,
                                       MPSGraphTensor *c1_u32, uint32_t tag,
                                       uint32_t k0_init, uint32_t k1_init)
{
    MPSGraphTensor *c0 = [g castTensor:c0_u32 toType:MPSDataTypeUInt64 name:nil];
    MPSGraphTensor *c1 = [g castTensor:c1_u32 toType:MPSDataTypeUInt64 name:nil];
    MPSGraphTensor *c2 = [g constantWithScalar:(double)tag dataType:MPSDataTypeUInt64];
    MPSGraphTensor *c3 = [g constantWithScalar:0.0 dataType:MPSDataTypeUInt64];
    MPSGraphTensor *m0 = [g constantWithScalar:(double)0xD2511F53ull dataType:MPSDataTypeUInt64];
    MPSGraphTensor *m1 = [g constantWithScalar:(double)0xCD9E8D57ull dataType:MPSDataTypeUInt64];
    MPSGraphTensor *sh32 = [g constantWithScalar:32.0 dataType:MPSDataTypeUInt64];
    MPSGraphTensor *msk = [g constantWithScalar:(double)0xFFFFFFFFull dataType:MPSDataTypeUInt64];
    uint32_t k0 = k0_init, k1 = k1_init;
    for (int r = 0; r < 10; r++) {
        MPSGraphTensor *p0 = [g multiplicationWithPrimaryTensor:m0 secondaryTensor:c0 name:nil];
        MPSGraphTensor *p1 = [g multiplicationWithPrimaryTensor:m1 secondaryTensor:c2 name:nil];
        MPSGraphTensor *hi1 = [g bitwiseRightShiftWithPrimaryTensor:p1 secondaryTensor:sh32 name:nil];
        MPSGraphTensor *lo1 = [g bitwiseANDWithPrimaryTensor:p1 secondaryTensor:msk name:nil];
        MPSGraphTensor *hi0 = [g bitwiseRightShiftWithPrimaryTensor:p0 secondaryTensor:sh32 name:nil];
        MPSGraphTensor *lo0 = [g bitwiseANDWithPrimaryTensor:p0 secondaryTensor:msk name:nil];
        MPSGraphTensor *tk0 = [g constantWithScalar:(double)k0 dataType:MPSDataTypeUInt64];
        MPSGraphTensor *tk1 = [g constantWithScalar:(double)k1 dataType:MPSDataTypeUInt64];
        MPSGraphTensor *n0 = [g bitwiseXORWithPrimaryTensor:[g bitwiseXORWithPrimaryTensor:hi1 secondaryTensor:c1 name:nil] secondaryTensor:tk0 name:nil];
        MPSGraphTensor *n2 = [g bitwiseXORWithPrimaryTensor:[g bitwiseXORWithPrimaryTensor:hi0 secondaryTensor:c3 name:nil] secondaryTensor:tk1 name:nil];
        c0 = n0; c1 = lo1; c2 = n2; c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    MPSGraphTensor *sh9 = [g constantWithScalar:9.0 dataType:MPSDataTypeUInt64];
    MPSGraphTensor *sc = mpsg_f32_const(g, 1.0f / 8388608.0f);
    MPSGraphTensor *half = mpsg_f32_const(g, 0.5f);
    MPSGraphTensor *mtwo = mpsg_f32_const(g, -2.0f);
    MPSGraphTensor *twopi = mpsg_f32_const(g, (float)(2.0 * FIN_VS_PI));

    MPSGraphTensor *u0 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g castTensor:[g bitwiseRightShiftWithPrimaryTensor:c0 secondaryTensor:sh9 name:nil] toType:MPSDataTypeFloat32 name:nil] secondaryTensor:half name:nil] secondaryTensor:sc name:nil];
    MPSGraphTensor *u1 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g castTensor:[g bitwiseRightShiftWithPrimaryTensor:c1 secondaryTensor:sh9 name:nil] toType:MPSDataTypeFloat32 name:nil] secondaryTensor:half name:nil] secondaryTensor:sc name:nil];
    MPSGraphTensor *u2 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g castTensor:[g bitwiseRightShiftWithPrimaryTensor:c2 secondaryTensor:sh9 name:nil] toType:MPSDataTypeFloat32 name:nil] secondaryTensor:half name:nil] secondaryTensor:sc name:nil];
    MPSGraphTensor *u3 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g castTensor:[g bitwiseRightShiftWithPrimaryTensor:c3 secondaryTensor:sh9 name:nil] toType:MPSDataTypeFloat32 name:nil] secondaryTensor:half name:nil] secondaryTensor:sc name:nil];

    MPSGraphTensor *r0 = [g squareRootWithTensor:[g multiplicationWithPrimaryTensor:mtwo secondaryTensor:[g logarithmWithTensor:u0 name:nil] name:nil] name:nil];
    MPSGraphTensor *a0 = [g multiplicationWithPrimaryTensor:twopi secondaryTensor:u1 name:nil];
    MPSGraphTensor *r1 = [g squareRootWithTensor:[g multiplicationWithPrimaryTensor:mtwo secondaryTensor:[g logarithmWithTensor:u2 name:nil] name:nil] name:nil];
    MPSGraphTensor *a1 = [g multiplicationWithPrimaryTensor:twopi secondaryTensor:u3 name:nil];

    MPSGraphTensor *z0 = [g multiplicationWithPrimaryTensor:r0 secondaryTensor:[g cosWithTensor:a0 name:nil] name:nil];
    MPSGraphTensor *z1 = [g multiplicationWithPrimaryTensor:r0 secondaryTensor:[g sinWithTensor:a0 name:nil] name:nil];
    MPSGraphTensor *z2 = [g multiplicationWithPrimaryTensor:r1 secondaryTensor:[g cosWithTensor:a1 name:nil] name:nil];
    MPSGraphTensor *z3 = [g multiplicationWithPrimaryTensor:r1 secondaryTensor:[g sinWithTensor:a1 name:nil] name:nil];
    return [g stackTensors:@[ z0, z1, z2, z3 ] axis:-1 name:nil];
}

// 6. MPSGraph Portfolio VaR / CVaR (Philox + matmul(G, L^T) + BSM + sort)
static void build_var_mpsg_cands(fin_vs_state *st,
                                 NSMutableArray<BMVsFinCand *> *cands)
{
    const bm_fin_var_desc *d = &st->var_desc;
    const uint32_t N = d->n_scen, M = d->n_assets, K = d->n_options;
    const int anti = (d->flags & BM_FIN_VAR_ANTITHETIC) != 0u;
    const uint32_t half = anti ? (N >> 1) : N;
    const uint32_t nq = (M + 3u) >> 2;
    if ((size_t)N * (size_t)M * 4u > (size_t)768u * 1024u * 1024u) return;

    const bm_fin_var_option *opts =
        (const bm_fin_var_option *)st->b_in4.contents;
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *p_l = [g placeholderWithShape:@[ @(M), @(M) ] dataType:MPSDataTypeFloat32 name:@"L"];
        MPSGraphTensor *p_mu = [g placeholderWithShape:@[ @1, @(M) ] dataType:MPSDataTypeFloat32 name:@"mu"];
        MPSGraphTensor *p_de = [g placeholderWithShape:@[ @(M), @1 ] dataType:MPSDataTypeFloat32 name:@"de"];
        MPSGraphTensor *p_ga = [g placeholderWithShape:@[ @(M), @1 ] dataType:MPSDataTypeFloat32 name:@"ga"];

        MPSGraphTensor *s_idx = [g coordinateAlongAxis:0 withShape:@[ @(half), @(nq) ] name:nil];
        MPSGraphTensor *q_idx = [g coordinateAlongAxis:1 withShape:@[ @(half), @(nq) ] name:nil];
        MPSGraphTensor *z4 = mpsg_philox_bm4(g, [g castTensor:s_idx toType:MPSDataTypeUInt32 name:nil],
                                             [g castTensor:q_idx toType:MPSDataTypeUInt32 name:nil],
                                             anti ? 0x56415230u : 0x56415231u,
                                             (uint32_t)(d->seed & 0xFFFFFFFFull),
                                             (uint32_t)(d->seed >> 32));
        MPSGraphTensor *gh = [g sliceTensor:[g reshapeTensor:z4 withShape:@[ @(half), @(nq * 4u) ] name:nil]
                                  dimension:1 start:0 length:(NSInteger)M name:nil];
        MPSGraphTensor *G = anti ? [g concatTensors:@[ gh, [g negativeWithTensor:gh name:nil] ] dimension:0 name:nil] : gh;
        MPSGraphTensor *Lt = [g transposeTensor:p_l dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *Z = [g matrixMultiplicationWithPrimaryTensor:G secondaryTensor:Lt name:nil];
        MPSGraphTensor *R = [g additionWithPrimaryTensor:Z secondaryTensor:p_mu name:nil]; // [N, M]
        MPSGraphTensor *lin = [g squeezeTensor:[g matrixMultiplicationWithPrimaryTensor:R secondaryTensor:p_de name:nil] axis:1 name:nil];
        MPSGraphTensor *quad = [g multiplicationWithPrimaryTensor:mpsg_f32_const(g, 0.5f)
                                                  secondaryTensor:[g squeezeTensor:[g matrixMultiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:R secondaryTensor:R name:nil]
                                                                                                           secondaryTensor:p_ga name:nil] axis:1 name:nil]
                                                             name:nil];
        MPSGraphTensor *pnl = [g additionWithPrimaryTensor:lin secondaryTensor:quad name:nil];
        MPSGraphTensor *one = mpsg_f32_const(g, 1.0f);
        for (uint32_t k = 0u; k < K; k++) {
            const bm_fin_var_option *o = &opts[k];
            float vst = o->vol * sqrtf(o->maturity);
            float lsk_dr = logf(o->spot / o->strike) + (o->rate - o->div_yield + 0.5f * o->vol * o->vol) * o->maturity;
            float sdfq = o->spot * expf(-o->div_yield * o->maturity);
            float kd = o->strike * expf(-o->rate * o->maturity);
            MPSGraphTensor *ra = [g squeezeTensor:[g sliceTensor:R dimension:1 start:(NSInteger)o->asset_idx length:1 name:nil] axis:1 name:nil];
            MPSGraphTensor *sd = [g multiplicationWithPrimaryTensor:mpsg_f32_const(g, sdfq)
                                                    secondaryTensor:[g exponentWithTensor:ra name:nil] name:nil];
            MPSGraphTensor *d1 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:ra secondaryTensor:mpsg_f32_const(g, lsk_dr) name:nil]
                                                    secondaryTensor:mpsg_f32_const(g, 1.0f / vst) name:nil];
            MPSGraphTensor *d2 = [g subtractionWithPrimaryTensor:d1 secondaryTensor:mpsg_f32_const(g, vst) name:nil];
            MPSGraphTensor *nd1 = mpsg_norm_cdf(g, d1);
            MPSGraphTensor *nd2 = mpsg_norm_cdf(g, d2);
            MPSGraphTensor *val;
            if (!o->is_put) {
                val = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sd secondaryTensor:nd1 name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, kd) secondaryTensor:nd2 name:nil] name:nil];
            } else {
                val = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, kd) secondaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:nd2 name:nil] name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:sd secondaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:nd1 name:nil] name:nil] name:nil];
            }
            pnl = [g additionWithPrimaryTensor:pnl
                               secondaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, o->position)
                                                                  secondaryTensor:[g subtractionWithPrimaryTensor:val secondaryTensor:mpsg_f32_const(g, o->base_price) name:nil]
                                                                             name:nil]
                                          name:nil];
        }
        MPSGraphTensor *loss = [g negativeWithTensor:pnl name:nil];
        MPSGraphTensor *sloss = [g sortWithTensor:loss axis:0 name:nil];
        uint32_t kv = (uint32_t)floor((double)d->alpha * (double)(N - 1u));
        if (kv >= N) kv = N - 1u;
        MPSGraphTensor *var_t = [g sliceTensor:sloss dimension:0 start:(NSInteger)kv length:1 name:nil];
        MPSGraphTensor *tail = [g sliceTensor:sloss dimension:0 start:(NSInteger)kv length:(NSInteger)(N - kv) name:nil];
        MPSGraphTensor *cvar_t = [g reshapeTensor:[g meanOfTensor:tail axes:@[ @0 ] name:nil] withShape:@[ @1 ] name:nil];
        MPSGraphTensor *mean_t = [g reshapeTensor:[g meanOfTensor:pnl axes:@[ @0 ] name:nil] withShape:@[ @1 ] name:nil];
        MPSGraphTensor *diff = [g subtractionWithPrimaryTensor:pnl secondaryTensor:mean_t name:nil];
        MPSGraphTensor *var_p = [g divisionWithPrimaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:diff secondaryTensor:diff name:nil] axes:@[ @0 ] name:nil]
                                             secondaryTensor:mpsg_f32_const(g, (float)(N - 1u)) name:nil];
        MPSGraphTensor *std_t = [g reshapeTensor:[g squareRootWithTensor:var_p name:nil] withShape:@[ @1 ] name:nil];
        MPSGraphTensor *sum4 = [g concatTensors:@[ var_t, cvar_t, mean_t, std_t ] dimension:0 name:@"sum4"];

        MPSGraphTensorData *td_l = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:@[ @(M), @(M) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_mu = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:@[ @1, @(M) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_de = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2 shape:@[ @(M), @1 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_ga = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in3 shape:@[ @(M), @1 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_pnl = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:@[ @(N) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_sum = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out1 shape:@[ @4 ] dataType:MPSDataTypeFloat32];

        add_mpsg_variants(cands, @"mpsg", g,
                          @{p_l : td_l, p_mu : td_mu, p_de : td_de, p_ga : td_ga},
                          @{pnl : td_pnl, sum4 : td_sum}, nil);
    } @catch (NSException *ex) {
        (void)ex;
    }
}

// 4. MPSGraph 2D Heston ADI (operator-split Craig-Sneyd via batched matmul)
static void invert_tridiag_f32(uint32_t m, const double *a, const double *b,
                               const double *c, float *inv_out)
{
    double *cp = (double *)malloc(m * sizeof(double));
    double *invd = (double *)malloc(m * sizeof(double));
    double *y = (double *)malloc(m * sizeof(double));
    if (!cp || !invd || !y) { free(cp); free(invd); free(y); return; }
    invd[0] = 1.0 / b[0];
    cp[0] = (m > 1u) ? (c[0] * invd[0]) : 0.0;
    for (uint32_t i = 1u; i < m; i++) {
        invd[i] = 1.0 / (b[i] - a[i] * cp[i - 1u]);
        cp[i] = (i + 1u < m) ? (c[i] * invd[i]) : 0.0;
    }
    for (uint32_t col = 0u; col < m; col++) {
        for (uint32_t i = 0u; i < col; i++) y[i] = 0.0;
        y[col] = invd[col];
        for (uint32_t i = col + 1u; i < m; i++) y[i] = (-a[i] * y[i - 1u]) * invd[i];
        double xv = y[m - 1u];
        inv_out[(size_t)(m - 1u) * m + col] = (float)xv;
        for (int i = (int)m - 2; i >= 0; i--) {
            xv = y[i] - cp[i] * xv;
            inv_out[(size_t)i * m + col] = (float)xv;
        }
    }
    free(cp); free(invd); free(y);
}

static void build_heston_mpsg_cands(fin_vs_state *st,
                                    NSMutableArray<BMVsFinCand *> *cands)
{
    const uint32_t B = st->heston_desc.batch;
    const uint32_t n_s = st->heston_desc.n_s;
    const uint32_t n_v = st->heston_desc.n_v;
    const uint32_t n_t = st->heston_desc.n_t;
    const double th =
        st->heston_desc.theta == 0.0f ? 0.5 : (double)st->heston_desc.theta;
    const uint32_t ms = n_s - 2u;
    if (n_t < 2u || fabs(th - 0.5) > 1e-6) return;
    size_t ax_bytes = (size_t)B * n_v * ms * ms * sizeof(float);
    size_t av_bytes = (size_t)B * n_v * n_v * sizeof(float);
    size_t dx_bytes = (size_t)B * ms * ms * sizeof(float);
    // Keep precomputed batched operators strictly <= 512 MiB
    if (2u * ax_bytes + 3u * av_bytes + dx_bytes > (size_t)512u * 1024u * 1024u)
        return;

    const bm_fin_heston_contract *cs =
        (const bm_fin_heston_contract *)st->b_in0.contents;
    // Skip American contracts in European ADI MPSGraph
    for (uint32_t b = 0u; b < B; b++) {
        if (cs[b].exercise != BM_FIN_EUROPEAN) return;
    }

    size_t u_bytes = (size_t)B * n_v * ms * sizeof(float);
    id<MTLBuffer> b_ax = new_shared_buf(ax_bytes);
    id<MTLBuffer> b_a1 = new_shared_buf(ax_bytes);
    id<MTLBuffer> b_av = new_shared_buf(av_bytes);
    id<MTLBuffer> b_a2 = new_shared_buf(av_bytes);
    id<MTLBuffer> b_dvm = new_shared_buf(av_bytes);
    id<MTLBuffer> b_dxt = new_shared_buf(dx_bytes);
    id<MTLBuffer> b_blo = new_shared_buf(u_bytes);
    id<MTLBuffer> b_bhi = new_shared_buf(u_bytes);
    id<MTLBuffer> b_u0 = new_shared_buf(u_bytes);
    id<MTLBuffer> b_w = new_shared_buf(u_bytes);
    // Boundary time-schedule: blo_t[B, n_t + 2], bhi_t[B, n_t + 2]
    size_t bt_bytes = (size_t)(n_t + 2u) * B * sizeof(float);
    id<MTLBuffer> b_blot = new_shared_buf(bt_bytes);
    id<MTLBuffer> b_bhit = new_shared_buf(bt_bytes);
    if (!b_ax || !b_a1 || !b_av || !b_a2 || !b_dvm || !b_dxt || !b_blo ||
        !b_bhi || !b_u0 || !b_w || !b_blot || !b_bhit)
        return;

    float *ax_p = (float *)b_ax.contents;
    float *a1_p = (float *)b_a1.contents;
    float *av_p = (float *)b_av.contents;
    float *a2_p = (float *)b_a2.contents;
    float *dvm_p = (float *)b_dvm.contents;
    float *dxt_p = (float *)b_dxt.contents;
    float *blo_p = (float *)b_blo.contents;
    float *bhi_p = (float *)b_bhi.contents;
    float *u0_p = (float *)b_u0.contents;
    float *w_p = (float *)b_w.contents;
    float *blot_p = (float *)b_blot.contents;
    float *bhit_p = (float *)b_bhit.contents;
    memset(a1_p, 0, ax_bytes);
    memset(a2_p, 0, av_bytes);
    memset(dvm_p, 0, av_bytes);
    memset(dxt_p, 0, dx_bytes);
    memset(blo_p, 0, u_bytes);
    memset(bhi_p, 0, u_bytes);
    memset(w_p, 0, u_bytes);

    dispatch_apply(B, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t b) {
      const bm_fin_heston_contract *c = &cs[b];
      double spot = c->spot, strike = c->strike, r = c->rate, qv = c->div_yield,
             v0 = c->v0, kappa = c->kappa, eta = c->eta, sig_v = c->sigma_v,
             rho = c->rho, T = c->maturity;
      double xs = log(spot), xc = log(strike);
      double sig_rt = sqrt(fmax(v0, eta) * T);
      double w = fmax(4.5 * sig_rt + 1.5 * sig_v * sqrt(T), 2.5);
      double x_min = fmin(xs, xc) - w, x_max = fmax(xs, xc) + w;
      double c_s = fmax(0.25, 0.4 * sig_rt);
      double v_max = fmax(fmax(10.0 * v0, 10.0 * eta), 5.0);
      double c_v = fmax(fmax(v_max / 50.0, fmin(v0, eta)), 1e-3 * v_max);
      double xi_lo = asinh((x_min - xc) / c_s), xi_hi = asinh((x_max - xc) / c_s);
      double eta_hi = asinh(v_max / c_v);
      double *xg = (double *)malloc(n_s * sizeof(double));
      double *vg = (double *)malloc(n_v * sizeof(double));
      double *ta = (double *)malloc((n_s > n_v ? n_s : n_v) * sizeof(double));
      double *tb = (double *)malloc((n_s > n_v ? n_s : n_v) * sizeof(double));
      double *tc = (double *)malloc((n_s > n_v ? n_s : n_v) * sizeof(double));
      if (!xg || !vg || !ta || !tb || !tc) {
          free(xg); free(vg); free(ta); free(tb); free(tc);
          return;
      }
      for (uint32_t i = 0u; i < n_s; i++) {
          xg[i] = xc + c_s * sinh(xi_lo + ((double)i / (double)(n_s - 1u)) * (xi_hi - xi_lo));
      }
      for (uint32_t j = 0u; j < n_v; j++) {
          vg[j] = j == 0u ? 0.0 : c_v * sinh(((double)j / (double)(n_v - 1u)) * eta_hi);
      }
      double dt = T / (double)n_t;
      float *dxt_b = dxt_p + b * (size_t)ms * ms;
      for (uint32_t k = 0u; k < ms; k++) {
          uint32_t i = k + 1u;
          double hm = xg[i] - xg[i - 1u], hp = xg[i + 1u] - xg[i], hs = hm + hp;
          if (k > 0u) dxt_b[(size_t)(k - 1u) * ms + k] = (float)(-hp / (hm * hs));
          dxt_b[(size_t)k * ms + k] = (float)((hp - hm) / (hm * hp));
          if (k + 1u < ms) dxt_b[(size_t)(k + 1u) * ms + k] = (float)(hm / (hp * hs));
      }
      for (uint32_t j = 0u; j < n_v; j++) {
          double vj = vg[j], diff_x = 0.5 * vj, dr_x = r - qv - 0.5 * vj;
          float *a1_bj = a1_p + ((b * n_v + j) * ms) * ms;
          for (uint32_t k = 0u; k < ms; k++) {
              uint32_t i = k + 1u;
              double hm = xg[i] - xg[i - 1u], hp = xg[i + 1u] - xg[i], hs = hm + hp;
              double al = diff_x * (2.0 / (hm * hs)) + dr_x * (-hp / (hm * hs));
              double ar = diff_x * (2.0 / (hp * hs)) + dr_x * (hm / (hp * hs));
              double am = diff_x * (-2.0 / (hm * hp)) + dr_x * ((hp - hm) / (hm * hp)) - 0.5 * r;
              if (al < 0.0 || ar < 0.0) {
                  if (dr_x >= 0.0) {
                      al = diff_x * (2.0 / (hm * hs));
                      am = diff_x * (-2.0 / (hm * hp)) - dr_x / hp - 0.5 * r;
                      ar = diff_x * (2.0 / (hp * hs)) + dr_x / hp;
                  } else {
                      al = diff_x * (2.0 / (hm * hs)) - dr_x / hm;
                      am = diff_x * (-2.0 / (hm * hp)) + dr_x / hm - 0.5 * r;
                      ar = diff_x * (2.0 / (hp * hs));
                  }
              }
              ta[k] = -th * dt * al;
              tb[k] = 1.0 - th * dt * am;
              tc[k] = -th * dt * ar;
              if (k > 0u) a1_bj[(size_t)k * ms + k - 1u] = (float)(dt * al);
              else blo_p[(b * n_v + j) * ms + 0u] = (float)(dt * al);
              a1_bj[(size_t)k * ms + k] = (float)(dt * am);
              if (k + 1u < ms) a1_bj[(size_t)k * ms + k + 1u] = (float)(dt * ar);
              else bhi_p[(b * n_v + j) * ms + ms - 1u] = (float)(dt * ar);
              double sv = exp(xg[i]);
              double pv = c->is_put ? (strike - sv) : (sv - strike);
              u0_p[(b * n_v + j) * ms + k] = (float)(pv > 0.0 ? pv : 0.0);
          }
          invert_tridiag_f32(ms, ta, tb, tc, ax_p + ((b * n_v + j) * ms) * ms);
      }
      float *a2_b = a2_p + b * (size_t)n_v * n_v;
      float *dvm_b = dvm_p + b * (size_t)n_v * n_v;
      for (uint32_t j = 0u; j < n_v; j++) {
          double va = 0.0, vb = -0.5 * r, vc = 0.0;
          if (j == 0u) {
              double dv0 = vg[1] - vg[0], dr0 = kappa * eta;
              vb = -dr0 / dv0 - 0.5 * r; vc = dr0 / dv0;
          } else if (j + 1u < n_v) {
              double hm = vg[j] - vg[j - 1u], hp = vg[j + 1u] - vg[j], hs = hm + hp;
              double d1l = -hp / (hm * hs), d1m = (hp - hm) / (hm * hp), d1r = hm / (hp * hs);
              double mix = dt * rho * sig_v * vg[j];
              dvm_b[(size_t)j * n_v + j - 1u] = (float)(mix * d1l);
              dvm_b[(size_t)j * n_v + j] = (float)(mix * d1m);
              dvm_b[(size_t)j * n_v + j + 1u] = (float)(mix * d1r);
              double diff = 0.5 * sig_v * sig_v * vg[j], dr = kappa * (eta - vg[j]);
              double al = diff * (2.0 / (hm * hs)) + dr * d1l;
              double ar = diff * (2.0 / (hp * hs)) + dr * d1r;
              double am = diff * (-2.0 / (hm * hp)) + dr * d1m - 0.5 * r;
              if (al < 0.0 || ar < 0.0) {
                  if (dr >= 0.0) {
                      al = diff * (2.0 / (hm * hs)); am = diff * (-2.0 / (hm * hp)) - dr / hp - 0.5 * r;
                      ar = diff * (2.0 / (hp * hs)) + dr / hp;
                  } else {
                      al = diff * (2.0 / (hm * hs)) - dr / hm; am = diff * (-2.0 / (hm * hp)) + dr / hm - 0.5 * r;
                      ar = diff * (2.0 / (hp * hs));
                  }
              }
              va = al; vb = am; vc = ar;
          }
          ta[j] = -th * dt * va; tb[j] = 1.0 - th * dt * vb; tc[j] = -th * dt * vc;
          if (j > 0u) a2_b[(size_t)j * n_v + j - 1u] = (float)(dt * va);
          a2_b[(size_t)j * n_v + j] = (float)(dt * vb);
          if (j + 1u < n_v) a2_b[(size_t)j * n_v + j + 1u] = (float)(dt * vc);
      }
      invert_tridiag_f32(n_v, ta, tb, tc, av_p + b * (size_t)n_v * n_v);
      double s_lo_v = exp(xg[0]), s_hi_v = exp(xg[n_s - 1u]);
      double tau = 0.0;
      for (uint32_t st_i = 0u; st_i <= n_t + 1u; st_i++) {
          blot_p[(size_t)st_i * B + b] =
              c->is_put ? (float)fmax(strike * exp(-r * tau) - s_lo_v * exp(-qv * tau), 0.0)
                        : 0.0f;
          bhit_p[(size_t)st_i * B + b] =
              !c->is_put ? (float)fmax(s_hi_v * exp(-qv * tau) - strike * exp(-r * tau), 0.0)
                         : 0.0f;
          tau += (st_i < 2u) ? (0.5 * dt) : dt;
      }
      uint32_t ix = 1u, iv = 0u;
      while (ix + 2u < n_s - 1u && xg[ix + 1u] < xs) ix++;
      while (iv + 2u < n_v && vg[iv + 1u] < v0) iv++;
      double tx = (xs - xg[ix]) / (xg[ix + 1u] - xg[ix]);
      double tv = (v0 - vg[iv]) / (vg[iv + 1u] - vg[iv]);
      w_p[(b * n_v + iv) * ms + (ix - 1u)] = (float)((1.0 - tx) * (1.0 - tv));
      w_p[(b * n_v + iv) * ms + ix] = (float)(tx * (1.0 - tv));
      w_p[(b * n_v + iv + 1u) * ms + (ix - 1u)] = (float)((1.0 - tx) * tv);
      w_p[(b * n_v + iv + 1u) * ms + ix] = (float)(tx * tv);
      free(xg); free(vg); free(ta); free(tb); free(tc);
    });

    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *p_ax = [g placeholderWithShape:@[ @(B), @(n_v), @(ms), @(ms) ] dataType:MPSDataTypeFloat32 name:@"Ax"];
        MPSGraphTensor *p_a1 = [g placeholderWithShape:@[ @(B), @(n_v), @(ms), @(ms) ] dataType:MPSDataTypeFloat32 name:@"A1"];
        MPSGraphTensor *p_av = [g placeholderWithShape:@[ @(B), @(n_v), @(n_v) ] dataType:MPSDataTypeFloat32 name:@"Av"];
        MPSGraphTensor *p_a2 = [g placeholderWithShape:@[ @(B), @(n_v), @(n_v) ] dataType:MPSDataTypeFloat32 name:@"A2"];
        MPSGraphTensor *p_dvm = [g placeholderWithShape:@[ @(B), @(n_v), @(n_v) ] dataType:MPSDataTypeFloat32 name:@"Dvm"];
        MPSGraphTensor *p_dxt = [g placeholderWithShape:@[ @(B), @(ms), @(ms) ] dataType:MPSDataTypeFloat32 name:@"DxT"];
        MPSGraphTensor *p_blo = [g placeholderWithShape:@[ @(B), @(n_v), @(ms) ] dataType:MPSDataTypeFloat32 name:@"Blo"];
        MPSGraphTensor *p_bhi = [g placeholderWithShape:@[ @(B), @(n_v), @(ms) ] dataType:MPSDataTypeFloat32 name:@"Bhi"];
        MPSGraphTensor *p_u0 = [g placeholderWithShape:@[ @(B), @(n_v), @(ms) ] dataType:MPSDataTypeFloat32 name:@"u0"];
        MPSGraphTensor *p_w = [g placeholderWithShape:@[ @(B), @(n_v), @(ms) ] dataType:MPSDataTypeFloat32 name:@"w"];
        MPSGraphTensor *p_blot = [g placeholderWithShape:@[ @(n_t + 2u), @(B) ] dataType:MPSDataTypeFloat32 name:@"Blot"];
        MPSGraphTensor *p_bhit = [g placeholderWithShape:@[ @(n_t + 2u), @(B) ] dataType:MPSDataTypeFloat32 name:@"Bhit"];
        MPSGraphTensor *half_t = mpsg_f32_const(g, 0.5f);
        MPSGraphTensor *th_t = mpsg_f32_const(g, (float)th);

        MPSGraphTensor *(^cs_step)(MPSGraphTensor *, MPSGraphTensor *, MPSGraphTensor *,
                                   MPSGraphTensor *, MPSGraphTensor *, MPSGraphTensor *) =
            ^MPSGraphTensor *(MPSGraphTensor *u, MPSGraphTensor *sdt_sc,
                              MPSGraphTensor *lo_p, MPSGraphTensor *hi_p,
                              MPSGraphTensor *lo_c, MPSGraphTensor *hi_c) {
              MPSGraphTensor *uc = [g expandDimsOfTensor:u axis:3 name:nil];
              MPSGraphTensor *a1_int = [g squeezeTensor:[g matrixMultiplicationWithPrimaryTensor:p_a1 secondaryTensor:uc name:nil] axis:3 name:nil];
              MPSGraphTensor *bc_prev = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:lo_p secondaryTensor:p_blo name:nil]
                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:hi_p secondaryTensor:p_bhi name:nil] name:nil];
              MPSGraphTensor *bc_cur = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:lo_c secondaryTensor:p_blo name:nil]
                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:hi_c secondaryTensor:p_bhi name:nil] name:nil];
              MPSGraphTensor *a1u = [g additionWithPrimaryTensor:a1_int secondaryTensor:bc_prev name:nil];
              MPSGraphTensor *a2u = [g matrixMultiplicationWithPrimaryTensor:p_a2 secondaryTensor:u name:nil];
              MPSGraphTensor *a0u = [g matrixMultiplicationWithPrimaryTensor:p_dvm
                                                             secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:u secondaryTensor:p_dxt name:nil] name:nil];
              MPSGraphTensor *y0 = [g additionWithPrimaryTensor:u
                                                secondaryTensor:[g multiplicationWithPrimaryTensor:sdt_sc
                                                                                   secondaryTensor:[g additionWithPrimaryTensor:a0u
                                                                                                                secondaryTensor:[g additionWithPrimaryTensor:a1u secondaryTensor:a2u name:nil] name:nil] name:nil] name:nil];
              MPSGraphTensor *sub1 = [g multiplicationWithPrimaryTensor:th_t secondaryTensor:[g subtractionWithPrimaryTensor:bc_cur secondaryTensor:a1u name:nil] name:nil];
              MPSGraphTensor *sub2 = [g multiplicationWithPrimaryTensor:th_t secondaryTensor:a2u name:nil];
              // Pass 0
              MPSGraphTensor *r1 = [g expandDimsOfTensor:[g additionWithPrimaryTensor:y0 secondaryTensor:sub1 name:nil] axis:3 name:nil];
              MPSGraphTensor *y1 = [g squeezeTensor:[g matrixMultiplicationWithPrimaryTensor:p_ax secondaryTensor:r1 name:nil] axis:3 name:nil];
              MPSGraphTensor *y2 = [g matrixMultiplicationWithPrimaryTensor:p_av secondaryTensor:[g subtractionWithPrimaryTensor:y1 secondaryTensor:sub2 name:nil] name:nil];
              // Pass 1 (Craig-Sneyd mixed-derivative corrector)
              MPSGraphTensor *a0y2 = [g matrixMultiplicationWithPrimaryTensor:p_dvm
                                                              secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:y2 secondaryTensor:p_dxt name:nil] name:nil];
              MPSGraphTensor *y0t = [g additionWithPrimaryTensor:y0
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:half_t secondaryTensor:sdt_sc name:nil]
                                                                                    secondaryTensor:[g subtractionWithPrimaryTensor:a0y2 secondaryTensor:a0u name:nil] name:nil] name:nil];
              MPSGraphTensor *r1t = [g expandDimsOfTensor:[g additionWithPrimaryTensor:y0t secondaryTensor:sub1 name:nil] axis:3 name:nil];
              MPSGraphTensor *y1t = [g squeezeTensor:[g matrixMultiplicationWithPrimaryTensor:p_ax secondaryTensor:r1t name:nil] axis:3 name:nil];
              return [g matrixMultiplicationWithPrimaryTensor:p_av secondaryTensor:[g subtractionWithPrimaryTensor:y1t secondaryTensor:sub2 name:nil] name:nil];
            };

        MPSGraphTensor *(^bt_at)(MPSGraphTensor *, MPSGraphTensor *) =
            ^MPSGraphTensor *(MPSGraphTensor *tbl, MPSGraphTensor *idx) {
              MPSGraphTensor *row = [g gatherWithUpdatesTensor:tbl
                                                 indicesTensor:[g reshapeTensor:idx withShape:@[ @1 ] name:nil]
                                                          axis:0
                                               batchDimensions:0
                                                          name:nil];
              return [g reshapeTensor:row withShape:@[ @(B), @1, @1 ] name:nil];
            };

        // 2 Rannacher implicit half-steps
        MPSGraphTensor *u_cur = p_u0;
        for (uint32_t rs = 0u; rs < 2u; rs++) {
            MPSGraphTensor *i0 = [g constantWithScalar:(double)rs dataType:MPSDataTypeInt32];
            MPSGraphTensor *i1 = [g constantWithScalar:(double)(rs + 1u) dataType:MPSDataTypeInt32];
            u_cur = cs_step(u_cur, half_t, bt_at(p_blot, i0), bt_at(p_bhit, i0),
                            bt_at(p_blot, i1), bt_at(p_bhit, i1));
        }

        MPSGraphTensor *one_f = mpsg_f32_const(g, 1.0f);
        MPSGraphTensor *two_i = [g constantWithScalar:2.0 dataType:MPSDataTypeInt32];
        MPSGraphTensor *three_i = [g constantWithScalar:3.0 dataType:MPSDataTypeInt32];
        NSArray<MPSGraphTensor *> *fin =
            [g forLoopWithNumberOfIterations:[g constantWithScalar:(double)(n_t - 1u) dataType:MPSDataTypeInt32]
                               initialBodyArguments:@[ u_cur ]
                                               body:^NSArray<MPSGraphTensor *> *(
                                                   MPSGraphTensor *idx_t,
                                                   NSArray<MPSGraphTensor *> *args) {
              MPSGraphTensor *ip = [g additionWithPrimaryTensor:idx_t secondaryTensor:two_i name:nil];
              MPSGraphTensor *ic = [g additionWithPrimaryTensor:idx_t secondaryTensor:three_i name:nil];
              return @[ cs_step(args[0], one_f, bt_at(p_blot, ip), bt_at(p_bhit, ip),
                                bt_at(p_blot, ic), bt_at(p_bhit, ic)) ];
            }
                                               name:@"heston_loop"];
        MPSGraphTensor *pr = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:fin[0] secondaryTensor:p_w name:nil]
                                                  axes:@[ @1, @2 ] name:@"price"];
        pr = [g reshapeTensor:pr withShape:@[ @(B) ] name:nil];

        MPSGraphTensorData *td_ax = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_ax shape:@[ @(B), @(n_v), @(ms), @(ms) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_a1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_a1 shape:@[ @(B), @(n_v), @(ms), @(ms) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_av = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_av shape:@[ @(B), @(n_v), @(n_v) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_a2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_a2 shape:@[ @(B), @(n_v), @(n_v) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_dvm = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_dvm shape:@[ @(B), @(n_v), @(n_v) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_dxt = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_dxt shape:@[ @(B), @(ms), @(ms) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_blo = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_blo shape:@[ @(B), @(n_v), @(ms) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_bhi = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_bhi shape:@[ @(B), @(n_v), @(ms) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_u0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_u0 shape:@[ @(B), @(n_v), @(ms) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_w shape:@[ @(B), @(n_v), @(ms) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_blot = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_blot shape:@[ @(n_t + 2u), @(B) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_bhit = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_bhit shape:@[ @(n_t + 2u), @(B) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:@[ @(B) ] dataType:MPSDataTypeFloat32];

        add_mpsg_variants(cands, @"mpsg", g,
                          @{p_ax : td_ax, p_a1 : td_a1, p_av : td_av,
                            p_a2 : td_a2, p_dvm : td_dvm, p_dxt : td_dxt,
                            p_blo : td_blo, p_bhi : td_bhi, p_u0 : td_u0,
                            p_w : td_w, p_blot : td_blot, p_bhit : td_bhit},
                          @{pr : td_out},
                          @[ b_ax, b_a1, b_av, b_a2, b_dvm, b_dxt, b_blo, b_bhi,
                             b_u0, b_w, b_blot, b_bhit ]);
    } @catch (NSException *ex) {
        (void)ex;
    }
}

// 5. MPSGraph Longstaff-Schwartz LSM (Philox GBM + backward Laguerre regression)
static void build_lsm_mpsg_cands(fin_vs_state *st,
                                 NSMutableArray<BMVsFinCand *> *cands)
{
    const bm_fin_lsm_desc *d = &st->lsm_desc;
    const uint32_t np = d->n_paths, ns = d->n_steps;
    const int anti = (d->flags & BM_FIN_LSM_ANTITHETIC) != 0u;
    const uint32_t half = anti ? (np >> 1) : np;
    const uint32_t nblk = (ns + 3u) >> 2;
    if ((size_t)np * (size_t)ns * 4u > (size_t)512u * 1024u * 1024u) return;

    const float dt = d->maturity / (float)ns;
    const float drift = (d->rate - d->div_yield - 0.5f * d->vol * d->vol) * dt;
    const float diff = d->vol * sqrtf(dt);
    const float df = expf(-d->rate * dt);

    @try {
        id<MTLBuffer> b_dummy = new_shared_buf(64u);
        if (!b_dummy) return;
        ((float *)b_dummy.contents)[0] = 0.0f;
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *p_dummy = [g placeholderWithShape:@[ @1 ] dataType:MPSDataTypeFloat32 name:@"d"];
        MPSGraphTensor *p_idx = [g coordinateAlongAxis:0 withShape:@[ @(half), @(nblk) ] name:nil];
        MPSGraphTensor *b_idx = [g coordinateAlongAxis:1 withShape:@[ @(half), @(nblk) ] name:nil];
        MPSGraphTensor *z4 = mpsg_philox_bm4(g, [g castTensor:p_idx toType:MPSDataTypeUInt32 name:nil],
                                             [g castTensor:b_idx toType:MPSDataTypeUInt32 name:nil],
                                             anti ? 0x4C534D30u : 0x4C534D31u,
                                             (uint32_t)(d->seed & 0xFFFFFFFFull),
                                             (uint32_t)(d->seed >> 32));
        MPSGraphTensor *zh = [g sliceTensor:[g reshapeTensor:z4 withShape:@[ @(half), @(nblk * 4u) ] name:nil]
                                  dimension:1 start:0 length:(NSInteger)ns name:nil];
        MPSGraphTensor *Z = anti ? [g concatTensors:@[ zh, [g negativeWithTensor:zh name:nil] ] dimension:0 name:nil] : zh;
        MPSGraphTensor *linc = [g additionWithPrimaryTensor:mpsg_f32_const(g, drift)
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, diff) secondaryTensor:Z name:nil]
                                                       name:nil];
        MPSGraphTensor *log_s = [g cumulativeSumWithTensor:linc axis:1 exclusive:NO reverse:NO name:nil];
        MPSGraphTensor *S = [g multiplicationWithPrimaryTensor:mpsg_f32_const(g, d->spot)
                                               secondaryTensor:[g exponentWithTensor:log_s name:nil]
                                                          name:nil]; // [np, ns]
        MPSGraphTensor *S_T = [g transposeTensor:S dimension:0 withDimension:1 name:nil]; // [ns, np]
        MPSGraphTensor *zero = mpsg_f32_const(g, 0.0f);
        MPSGraphTensor *one = mpsg_f32_const(g, 1.0f);
        MPSGraphTensor *eps_c = mpsg_f32_const(g, 1e-10f);
        MPSGraphTensor *strike_t = mpsg_f32_const(g, d->strike);
        MPSGraphTensor *inv_k_t = mpsg_f32_const(g, 1.0f / d->strike);
        MPSGraphTensor *df_t = mpsg_f32_const(g, df);

        MPSGraphTensor *s_last = [g squeezeTensor:[g sliceTensor:S_T dimension:0 start:(NSInteger)(ns - 1u) length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *raw_last = d->is_put
                                       ? [g subtractionWithPrimaryTensor:strike_t secondaryTensor:s_last name:nil]
                                       : [g subtractionWithPrimaryTensor:s_last secondaryTensor:strike_t name:nil];
        MPSGraphTensor *cf0 = [g additionWithPrimaryTensor:[g maximumWithPrimaryTensor:raw_last secondaryTensor:zero name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:zero secondaryTensor:p_dummy name:nil] name:nil];
        MPSGraphTensor *ex0 = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:raw_last secondaryTensor:zero name:nil]
                                       truePredicateTensor:mpsg_f32_const(g, (float)ns)
                                      falsePredicateTensor:zero name:nil];
        MPSGraphTensor *eye4 = [g bandPartWithTensor:[g constantWithScalar:1.0 shape:@[ @4, @4 ] dataType:MPSDataTypeFloat32]
                                            numLower:0 numUpper:0 name:nil];

        MPSGraphTensor *(^at2)(MPSGraphTensor *, NSInteger, NSInteger) =
            ^MPSGraphTensor *(MPSGraphTensor *M, NSInteger r, NSInteger c) {
              MPSGraphTensor *sr = [g sliceTensor:M dimension:0 start:r length:1 name:nil];
              return [g reshapeTensor:[g sliceTensor:sr dimension:1 start:c length:1 name:nil] withShape:@[ @1 ] name:nil];
            };

        NSArray<MPSGraphTensor *> *fin =
            [g forLoopWithNumberOfIterations:[g constantWithScalar:(double)(ns - 1u) dataType:MPSDataTypeInt32]
                               initialBodyArguments:@[ cf0, ex0 ]
                                               body:^NSArray<MPSGraphTensor *> *(
                                                   MPSGraphTensor *it,
                                                   NSArray<MPSGraphTensor *> *args) {
              MPSGraphTensor *cf = [g multiplicationWithPrimaryTensor:args[0] secondaryTensor:df_t name:nil];
              MPSGraphTensor *ex = args[1];
              MPSGraphTensor *step_i = [g subtractionWithPrimaryTensor:[g constantWithScalar:(double)(ns - 2u) dataType:MPSDataTypeInt32]
                                                       secondaryTensor:it name:nil];
              MPSGraphTensor *st_row = [g reshapeTensor:
                  [g gatherWithUpdatesTensor:S_T
                               indicesTensor:[g reshapeTensor:step_i withShape:@[ @1 ] name:nil]
                                        axis:0
                             batchDimensions:0
                                        name:nil]
                                              withShape:@[ @(np) ]
                                                   name:nil];
              MPSGraphTensor *raw = d->is_put
                                        ? [g subtractionWithPrimaryTensor:strike_t secondaryTensor:st_row name:nil]
                                        : [g subtractionWithPrimaryTensor:st_row secondaryTensor:strike_t name:nil];
              MPSGraphTensor *itm = [g greaterThanWithPrimaryTensor:raw secondaryTensor:zero name:nil];
              MPSGraphTensor *mask = [g castTensor:itm toType:MPSDataTypeFloat32 name:nil];
              MPSGraphTensor *x = [g minimumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:st_row secondaryTensor:inv_k_t name:nil]
                                              secondaryTensor:mpsg_f32_const(g, 16.0f) name:nil];
              MPSGraphTensor *x2 = [g multiplicationWithPrimaryTensor:x secondaryTensor:x name:nil];
              MPSGraphTensor *x3 = [g multiplicationWithPrimaryTensor:x2 secondaryTensor:x name:nil];
              MPSGraphTensor *f1 = [g subtractionWithPrimaryTensor:one secondaryTensor:x name:nil];
              MPSGraphTensor *f2 = [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, 2.0f) secondaryTensor:x name:nil] name:nil]
                                                secondaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, 0.5f) secondaryTensor:x2 name:nil] name:nil];
              MPSGraphTensor *f3 = [g subtractionWithPrimaryTensor:
                                          [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, 3.0f) secondaryTensor:x name:nil] name:nil]
                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, 1.5f) secondaryTensor:x2 name:nil] name:nil]
                                                   secondaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, 1.0f / 6.0f) secondaryTensor:x3 name:nil] name:nil];
              MPSGraphTensor *Phi = [g stackTensors:@[ mask,
                                                       [g multiplicationWithPrimaryTensor:mask secondaryTensor:f1 name:nil],
                                                       [g multiplicationWithPrimaryTensor:mask secondaryTensor:f2 name:nil],
                                                       [g multiplicationWithPrimaryTensor:mask secondaryTensor:f3 name:nil] ]
                                               axis:1 name:nil];
              MPSGraphTensor *PhiT = [g transposeTensor:Phi dimension:0 withDimension:1 name:nil];
              MPSGraphTensor *Araw = [g matrixMultiplicationWithPrimaryTensor:PhiT secondaryTensor:Phi name:nil];
              MPSGraphTensor *tr4 = [g additionWithPrimaryTensor:
                                           [g additionWithPrimaryTensor:at2(Araw, 0, 0) secondaryTensor:at2(Araw, 1, 1) name:nil]
                                                 secondaryTensor:
                                           [g additionWithPrimaryTensor:at2(Araw, 2, 2) secondaryTensor:at2(Araw, 3, 3) name:nil] name:nil];
              MPSGraphTensor *reg = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mpsg_f32_const(g, 2.5e-7f) secondaryTensor:tr4 name:nil]
                                                 secondaryTensor:mpsg_f32_const(g, 1e-10f) name:nil];
              MPSGraphTensor *A = [g additionWithPrimaryTensor:Araw
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:reg secondaryTensor:eye4 name:nil] name:nil];
              MPSGraphTensor *B = [g matrixMultiplicationWithPrimaryTensor:PhiT
                                                           secondaryTensor:[g reshapeTensor:cf withShape:@[ @(np), @1 ] name:nil] name:nil];
              // Exact 4x4 Cholesky L L^T = A
              MPSGraphTensor *l00 = [g squareRootWithTensor:[g maximumWithPrimaryTensor:at2(A, 0, 0) secondaryTensor:eps_c name:nil] name:nil];
              MPSGraphTensor *l10 = [g divisionWithPrimaryTensor:at2(A, 1, 0) secondaryTensor:l00 name:nil];
              MPSGraphTensor *l11 = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:at2(A, 1, 1) secondaryTensor:[g multiplicationWithPrimaryTensor:l10 secondaryTensor:l10 name:nil] name:nil] secondaryTensor:eps_c name:nil] name:nil];
              MPSGraphTensor *l20 = [g divisionWithPrimaryTensor:at2(A, 2, 0) secondaryTensor:l00 name:nil];
              MPSGraphTensor *l21 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:at2(A, 2, 1) secondaryTensor:[g multiplicationWithPrimaryTensor:l20 secondaryTensor:l10 name:nil] name:nil] secondaryTensor:l11 name:nil];
              MPSGraphTensor *l22 = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:at2(A, 2, 2) secondaryTensor:[g multiplicationWithPrimaryTensor:l20 secondaryTensor:l20 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:l21 secondaryTensor:l21 name:nil] name:nil] secondaryTensor:eps_c name:nil] name:nil];
              MPSGraphTensor *l30 = [g divisionWithPrimaryTensor:at2(A, 3, 0) secondaryTensor:l00 name:nil];
              MPSGraphTensor *l31 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:at2(A, 3, 1) secondaryTensor:[g multiplicationWithPrimaryTensor:l30 secondaryTensor:l10 name:nil] name:nil] secondaryTensor:l11 name:nil];
              MPSGraphTensor *l32 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:at2(A, 3, 2) secondaryTensor:[g multiplicationWithPrimaryTensor:l30 secondaryTensor:l20 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:l31 secondaryTensor:l21 name:nil] name:nil] secondaryTensor:l22 name:nil];
              MPSGraphTensor *l33 = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:at2(A, 3, 3) secondaryTensor:[g multiplicationWithPrimaryTensor:l30 secondaryTensor:l30 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:l31 secondaryTensor:l31 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:l32 secondaryTensor:l32 name:nil] name:nil] secondaryTensor:eps_c name:nil] name:nil];
              // Forward L y = B
              MPSGraphTensor *y0 = [g divisionWithPrimaryTensor:at2(B, 0, 0) secondaryTensor:l00 name:nil];
              MPSGraphTensor *y1 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:at2(B, 1, 0) secondaryTensor:[g multiplicationWithPrimaryTensor:l10 secondaryTensor:y0 name:nil] name:nil] secondaryTensor:l11 name:nil];
              MPSGraphTensor *y2 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:at2(B, 2, 0) secondaryTensor:[g multiplicationWithPrimaryTensor:l20 secondaryTensor:y0 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:l21 secondaryTensor:y1 name:nil] name:nil] secondaryTensor:l22 name:nil];
              MPSGraphTensor *y3 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:at2(B, 3, 0) secondaryTensor:[g multiplicationWithPrimaryTensor:l30 secondaryTensor:y0 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:l31 secondaryTensor:y1 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:l32 secondaryTensor:y2 name:nil] name:nil] secondaryTensor:l33 name:nil];
              // Back L^T beta = y
              MPSGraphTensor *b3 = [g divisionWithPrimaryTensor:y3 secondaryTensor:l33 name:nil];
              MPSGraphTensor *b2 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:y2 secondaryTensor:[g multiplicationWithPrimaryTensor:l32 secondaryTensor:b3 name:nil] name:nil] secondaryTensor:l22 name:nil];
              MPSGraphTensor *b1 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:y1 secondaryTensor:[g multiplicationWithPrimaryTensor:l21 secondaryTensor:b2 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:l31 secondaryTensor:b3 name:nil] name:nil] secondaryTensor:l11 name:nil];
              MPSGraphTensor *b0 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:y0 secondaryTensor:[g multiplicationWithPrimaryTensor:l10 secondaryTensor:b1 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:l20 secondaryTensor:b2 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:l30 secondaryTensor:b3 name:nil] name:nil] secondaryTensor:l00 name:nil];

              MPSGraphTensor *cont = [g additionWithPrimaryTensor:b0
                                                  secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:b1 secondaryTensor:f1 name:nil]
                                                                               secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:b2 secondaryTensor:f2 name:nil]
                                                                                                            secondaryTensor:[g multiplicationWithPrimaryTensor:b3 secondaryTensor:f3 name:nil] name:nil] name:nil] name:nil];
              MPSGraphTensor *ex_now = [g logicalANDWithPrimaryTensor:itm
                                                      secondaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:raw secondaryTensor:cont name:nil] name:nil];
              MPSGraphTensor *cf_n = [g selectWithPredicateTensor:ex_now truePredicateTensor:raw falsePredicateTensor:cf name:nil];
              MPSGraphTensor *tidx_f = [g additionWithPrimaryTensor:[g castTensor:step_i toType:MPSDataTypeFloat32 name:nil] secondaryTensor:one name:nil];
              MPSGraphTensor *ex_n = [g selectWithPredicateTensor:ex_now truePredicateTensor:tidx_f falsePredicateTensor:ex name:nil];
              return @[ cf_n, ex_n ];
            }
                                               name:@"lsm_loop"];
        MPSGraphTensor *cf_fin = [g multiplicationWithPrimaryTensor:fin[0] secondaryTensor:df_t name:nil];
        MPSGraphTensor *ex_fin = fin[1];
        MPSGraphTensor *mean_t = [g reshapeTensor:[g meanOfTensor:cf_fin axes:@[ @0 ] name:nil] withShape:@[ @1 ] name:nil];
        float imm = fmaxf(d->is_put ? (d->strike - d->spot) : (d->spot - d->strike), 0.0f);
        MPSGraphTensor *price_t = [g maximumWithPrimaryTensor:mean_t secondaryTensor:mpsg_f32_const(g, imm) name:nil];
        MPSGraphTensor *se_t;
        if (anti) {
            MPSGraphTensor *c0 = [g sliceTensor:cf_fin dimension:0 start:0 length:(NSInteger)half name:nil];
            MPSGraphTensor *c1 = [g sliceTensor:cf_fin dimension:0 start:(NSInteger)half length:(NSInteger)half name:nil];
            MPSGraphTensor *pavg = [g multiplicationWithPrimaryTensor:mpsg_f32_const(g, 0.5f) secondaryTensor:[g additionWithPrimaryTensor:c0 secondaryTensor:c1 name:nil] name:nil];
            MPSGraphTensor *dv = [g subtractionWithPrimaryTensor:pavg secondaryTensor:mean_t name:nil];
            MPSGraphTensor *vp = [g divisionWithPrimaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dv secondaryTensor:dv name:nil] axes:@[ @0 ] name:nil]
                                              secondaryTensor:mpsg_f32_const(g, (float)half * (float)(half - 1u)) name:nil];
            se_t = [g reshapeTensor:[g squareRootWithTensor:vp name:nil] withShape:@[ @1 ] name:nil];
        } else {
            MPSGraphTensor *dv = [g subtractionWithPrimaryTensor:cf_fin secondaryTensor:mean_t name:nil];
            MPSGraphTensor *vp = [g divisionWithPrimaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dv secondaryTensor:dv name:nil] axes:@[ @0 ] name:nil]
                                              secondaryTensor:mpsg_f32_const(g, (float)np * (float)(np - 1u)) name:nil];
            se_t = [g reshapeTensor:[g squareRootWithTensor:vp name:nil] withShape:@[ @1 ] name:nil];
        }
        MPSGraphTensor *ex_mask = [g castTensor:[g greaterThanWithPrimaryTensor:ex_fin secondaryTensor:zero name:nil] toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *ex_cnt = [g reshapeTensor:[g reductionSumWithTensor:ex_mask axes:@[ @0 ] name:nil] withShape:@[ @1 ] name:nil];
        MPSGraphTensor *ex_frac = [g divisionWithPrimaryTensor:ex_cnt secondaryTensor:mpsg_f32_const(g, (float)np) name:nil];
        MPSGraphTensor *ex_time = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:[g reductionSumWithTensor:ex_fin axes:@[ @0 ] name:nil] withShape:@[ @1 ] name:nil] secondaryTensor:mpsg_f32_const(g, dt) name:nil]
                                               secondaryTensor:[g maximumWithPrimaryTensor:ex_cnt secondaryTensor:one name:nil] name:nil];
        MPSGraphTensor *sum4 = [g concatTensors:@[ price_t, se_t, ex_frac, ex_time ] dimension:0 name:@"sum4"];

        MPSGraphTensorData *td_d = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_dummy shape:@[ @1 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:@[ @4 ] dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg", g, @{p_dummy : td_d}, @{sum4 : td_out}, @[ b_dummy ]);
    } @catch (NSException *ex) {
        (void)ex;
    }
}

// ---------------------------------------------------------------------------
// Strict 100%-Element Pure-Double Verification & --corrupt Injection
// ---------------------------------------------------------------------------

static void check_array_strict(const float *got, const double *ref, size_t n,
                               double rel_tol, double abs_tol_scale,
                               int *pass_o, double *rel_l2_o,
                               double *max_abs_o)
{
    double num = 0.0, den = 0.0, max_a = 0.0, max_r = 0.0;
    int nonfin = 0;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i];
        double r = ref[i];
        if (!isfinite(g)) {
            nonfin = 1;
            break;
        }
        double e = fabs(g - r);
        num += e * e;
        den += r * r;
        if (e > max_a) max_a = e;
        if (fabs(r) > max_r) max_r = fabs(r);
    }
    double rel = nonfin ? INFINITY : sqrt(num / fmax(den, 1e-30));
    double abs_lim = abs_tol_scale * fmax(max_r, 1.0);
    *rel_l2_o = rel;
    *max_abs_o = nonfin ? INFINITY : max_a;
    // Strict &&: BOTH rel_l2 AND scale-aware max_abs MUST pass!
    *pass_o = (!nonfin && rel <= rel_tol && max_a <= abs_lim);
}

static void verify_side(fin_vs_state *st, const fin_vs_ref *ref, int side,
                        int corrupt, int *pass_o, char *msg, size_t msg_sz)
{
    id<MTLBuffer> b0 = (side == VS_OURS) ? st->o_out0 : st->b_out0;
    id<MTLBuffer> b1 = (side == VS_OURS) ? st->o_out1 : st->b_out1;
    id<MTLBuffer> b2 = (side == VS_OURS) ? st->o_out2 : st->b_out2;

    float *p0 = (float *)b0.contents;
    if (corrupt && p0 != NULL) {
        p0[0] = NAN;
    }

    int ok0 = 1, ok1 = 1, ok2 = 1;
    double r0 = 0.0, m0 = 0.0, r1 = 0.0, m1 = 0.0, r2 = 0.0, m2 = 0.0;

    if (st->which == FIN_VS_BSM_HETERO) {
        check_array_strict(p0, ref->out0, ref->n0, 1e-4, 2e-3, &ok0, &r0, &m0);
        *pass_o = ok0;
        snprintf(msg, msg_sz, "rel_l2=%.2e max=%.2e %s", r0, m0,
                 ok0 ? "pass" : "FAIL");
    } else if (st->which == FIN_VS_IV_GPU) {
        check_array_strict(p0, ref->out0, ref->n0, 5e-4, 5e-3, &ok0, &r0, &m0);
        *pass_o = ok0;
        snprintf(msg, msg_sz, "rel_l2=%.2e max=%.2e %s", r0, m0,
                 ok0 ? "pass" : "FAIL");
    } else if (st->which == FIN_VS_PDE1D_GPU) {
        check_array_strict(p0, ref->out0, ref->n0, 5e-3, 1e-2, &ok0, &r0, &m0);
        check_array_strict((const float *)b1.contents, ref->out1, ref->n1,
                           5e-3, 2e-2, &ok1, &r1, &m1);
        check_array_strict((const float *)b2.contents, ref->out2, ref->n2,
                           1e-2, 2e-2, &ok2, &r2, &m2);
        *pass_o = (ok0 && ok1 && ok2);
        snprintf(msg, msg_sz, "p=%.2e d=%.2e g=%.2e %s", r0, r1, r2,
                 *pass_o ? "pass" : "FAIL");
    } else if (st->which == FIN_VS_HESTON_GPU) {
        check_array_strict(p0, ref->out0, ref->n0, 5e-4, 2e-3, &ok0, &r0, &m0);
        *pass_o = ok0;
        snprintf(msg, msg_sz, "rel_l2=%.2e max=%.2e %s", r0, m0,
                 ok0 ? "pass" : "FAIL");
    } else if (st->which == FIN_VS_LSM_GPU) {
        check_array_strict(p0, ref->out0, ref->n0, 2e-3, 5e-3, &ok0, &r0, &m0);
        *pass_o = ok0;
        snprintf(msg, msg_sz, "rel_l2=%.2e max=%.2e %s", r0, m0,
                 ok0 ? "pass" : "FAIL");
    } else {
        // FIN_VS_VAR_HETERO: verify BOTH 100% of pnl_out[N] AND summary[4]
        const float *p1 = (const float *)b1.contents;
        check_array_strict(p0, ref->out0, ref->n0, 5e-4, 2e-3, &ok0, &r0, &m0);
        check_array_strict(p1, ref->out1, ref->n1, 5e-4, 2e-3, &ok1, &r1, &m1);
        int coh = (p1[1] >= p1[0] - 1e-5f * fmaxf(1.0f, fabsf(p1[0])));
        *pass_o = (ok0 && ok1 && coh);
        snprintf(msg, msg_sz, "pnl=%.2e sum=%.2e %s", r0, r1,
                 *pass_o ? "pass" : "FAIL");
    }
}

static bm_status run_ours_once(fin_vs_state *st)
{
    switch (st->which) {
    case FIN_VS_BSM_HETERO:
        return bm_gpu_fin_bsm_greeks_f32(
            st->ctx, &st->bsm_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_in2,
            (__bridge void *)st->o_in3, (__bridge void *)st->o_in4,
            (__bridge void *)st->o_in5, (__bridge void *)st->o_in6,
            (__bridge void *)st->o_out0, NULL, NULL);
    case FIN_VS_IV_GPU:
        return bm_gpu_fin_implied_vol_f32(
            st->ctx, &st->iv_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_in2,
            (__bridge void *)st->o_in3, (__bridge void *)st->o_in4,
            (__bridge void *)st->o_in5, (__bridge void *)st->o_in6,
            (__bridge void *)st->o_out0, (__bridge void *)st->o_out1, NULL,
            NULL);
    case FIN_VS_PDE1D_GPU:
        return bm_gpu_fin_pde_1d_f32(
            st->ctx, &st->pde1d_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_out0, (__bridge void *)st->o_out1,
            (__bridge void *)st->o_out2, NULL, NULL);
    case FIN_VS_HESTON_GPU:
        return bm_gpu_fin_heston_adi_f32(
            st->ctx, &st->heston_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_out0, NULL, NULL);
    case FIN_VS_LSM_GPU:
        return bm_gpu_fin_lsm_american_f32(
            st->ctx, &st->lsm_desc, (__bridge void *)st->o_out0, NULL, NULL);
    case FIN_VS_VAR_HETERO:
        return bm_gpu_fin_portfolio_var_f32(
            st->ctx, &st->var_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_in2,
            (__bridge void *)st->o_in3, (__bridge void *)st->o_in4,
            (__bridge void *)st->o_out0, (__bridge void *)st->o_out1, NULL,
            NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_cand_once(fin_vs_state *st, BMVsFinCand *cand,
                               int use_event)
{
    if (cand.kind == FIN_CAND_MPSGRAPH) {
        return run_mpsg_once(cand, use_event);
    }
    switch (st->which) {
    case FIN_VS_BSM_HETERO:
        return cand.kind == FIN_CAND_VFORCE_GCD10 ? run_bsm_vforce_gcd10(st)
                                                  : run_bsm_gcd10(st);
    case FIN_VS_IV_GPU:
        return cand.kind == FIN_CAND_VFORCE_GCD10 ? run_iv_vforce_gcd10(st)
                                                  : run_iv_gcd10(st);
    case FIN_VS_PDE1D_GPU:
        return run_pde1d_cpu(
            st, cand.kind == FIN_CAND_CPU_1T ? 1u : FIN_VS_GCD_PARTS);
    case FIN_VS_HESTON_GPU:
        return run_heston_cpu(
            st, cand.kind == FIN_CAND_CPU_1T ? 1u : FIN_VS_GCD_PARTS);
    case FIN_VS_LSM_GPU:
        return run_lsm_accel_gcd10(st, cand.kind == FIN_CAND_ACCEL_GCD10);
    case FIN_VS_VAR_HETERO:
        return run_var_accel_tiled(st);
    }
    return BM_ERR_ARG;
}

static bm_status trial_cand(fin_vs_state *st, BMVsFinCand *cand, int use_event,
                            double *median_ns)
{
    uint64_t t_warm = bm_cpu_now_ns();
    do {
        bm_status rc = run_cand_once(st, cand, use_event);
        if (rc != BM_OK) return rc;
    } while (bm_cpu_now_ns() - t_warm < FIN_VS_TRIAL_WARM_NS);

    double samples[FIN_VS_TRIAL_SAMPLES];
    for (int i = 0; i < FIN_VS_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) return rc;
        samples[i] = (double)(t1 - t0);
    }
    *median_ns = median_double(samples, FIN_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status fin_vs_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    fin_vs_state *st = (fin_vs_state *)state;
    @autoreleasepool {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status rc =
                (side == VS_OURS)
                    ? run_ours_once(st)
                    : run_cand_once(st, st->winner, st->winner.useEvent);
            if (rc != BM_OK) return rc;
        }
        *ns = bm_cpu_now_ns() - t0;
    }
    return BM_OK;
}

static void fin_vs_release(void *state)
{
    fin_vs_state *st = (fin_vs_state *)state;
    if (!st) return;
    bm_gpu_fin_free(st->ctx);
    free(st->base_scratch);
    free(st->base_scratch2);
    free(st->base_u32_scratch);
    st->winner = nil;
    st->o_in0 = st->o_in1 = st->o_in2 = st->o_in3 = st->o_in4 = st->o_in5 =
        st->o_in6 = nil;
    st->o_out0 = st->o_out1 = st->o_out2 = nil;
    st->b_in0 = st->b_in1 = st->b_in2 = st->b_in3 = st->b_in4 = st->b_in5 =
        st->b_in6 = nil;
    st->b_out0 = st->b_out1 = st->b_out2 = st->b_put_f32 = nil;
    free(st);
}

static int parse_fin_case(const char *name, fin_vs_case *out_case,
                          int *out_hetero, int *out_dims)
{
    if (strcmp(name, "fin.hetero.bsm_greeks.f32") == 0) {
        *out_case = FIN_VS_BSM_HETERO; *out_hetero = 1; *out_dims = 1; return 1;
    }
    if (strcmp(name, "gpu.fin.implied_vol.f32") == 0) {
        *out_case = FIN_VS_IV_GPU; *out_hetero = 0; *out_dims = 1; return 1;
    }
    if (strcmp(name, "gpu.fin.pde1d_american.f32") == 0) {
        *out_case = FIN_VS_PDE1D_GPU; *out_hetero = 0; *out_dims = 3; return 1;
    }
    if (strcmp(name, "gpu.fin.heston_adi.f32") == 0) {
        *out_case = FIN_VS_HESTON_GPU; *out_hetero = 0; *out_dims = 4; return 1;
    }
    if (strcmp(name, "gpu.fin.lsm_american.f32") == 0) {
        *out_case = FIN_VS_LSM_GPU; *out_hetero = 0; *out_dims = 2; return 1;
    }
    if (strcmp(name, "fin.hetero.portfolio_var.f32") == 0) {
        *out_case = FIN_VS_VAR_HETERO; *out_hetero = 1; *out_dims = 2; return 1;
    }
    return 0;
}

bm_status vs_fin_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (!request || !pair) {
        snprintf(message, message_size, "null request or pair");
        return BM_ERR_ARG;
    }
    fin_vs_case which;
    int is_hetero = 0, need_dims = 0;
    if (!parse_fin_case(request->name, &which, &is_hetero, &need_dims)) {
        snprintf(message, message_size, "unknown fin case: %s", request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s expects %d dims, got %d",
                 request->name, need_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    uint32_t dims[4] = {0};
    for (int i = 0; i < need_dims; i++) {
        if (request->dims[i] == 0ull || request->dims[i] > UINT32_MAX) {
            snprintf(message, message_size, "%s: dim[%d] out of range",
                     request->name, i);
            return BM_ERR_RANGE;
        }
        dims[i] = (uint32_t)request->dims[i];
    }

    bm_status rc = open_fin_vs_metal(message, message_size);
    if (rc != BM_OK) return rc;

    fin_vs_state *st = (fin_vs_state *)calloc(1, sizeof *st);
    if (!st) {
        snprintf(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->is_hetero = is_hetero;

    rc = bm_gpu_fin_create((__bridge void *)g_fin_vs_dev,
                           (__bridge void *)g_fin_vs_queue,
                           is_hetero ? BM_FIN_HETERO : BM_FIN_GPU, &st->ctx,
                           message, message_size);
    if (rc != BM_OK) {
        fin_vs_release(st);
        return rc;
    }

    fin_vs_ref ref = {0};
    double ideal_bytes = 0.0, ideal_flops = 0.0;
    @autoreleasepool {
        dispatch_queue_t q =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        if (which == FIN_VS_BSM_HETERO) {
            const uint32_t n = dims[0];
            st->bsm_desc = (bm_fin_bsm_desc){.n = n, .flags = 0u};
            rc = bm_fin_bsm_desc_check(&st->bsm_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: bad desc (%s)",
                         request->name, bm_status_str(rc));
                fin_vs_release(st);
                return rc;
            }
            const size_t f4 = (size_t)n * sizeof(float);
            const size_t ob = 6u * f4;
            size_t est = 0u;
            if (mul_sz_ovf(f4, 30u, &est) ||
                add_sz_ovf(est, 6u * (size_t)n * sizeof(double), &est) ||
                est > FIN_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "%s: N=%u exceeds 6 GiB cap",
                         request->name, n);
                fin_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_in0 = new_shared_buf(f4); st->o_in1 = new_shared_buf(f4);
            st->o_in2 = new_shared_buf(f4); st->o_in3 = new_shared_buf(f4);
            st->o_in4 = new_shared_buf(f4); st->o_in5 = new_shared_buf(f4);
            st->o_in6 = new_shared_buf(n);  st->o_out0 = new_shared_buf(ob);
            st->b_in0 = new_shared_buf(f4); st->b_in1 = new_shared_buf(f4);
            st->b_in2 = new_shared_buf(f4); st->b_in3 = new_shared_buf(f4);
            st->b_in4 = new_shared_buf(f4); st->b_in5 = new_shared_buf(f4);
            st->b_in6 = new_shared_buf(n);  st->b_out0 = new_shared_buf(ob);
            st->b_put_f32 = new_shared_buf(f4);
            st->base_scratch_floats =
                (size_t)FIN_VS_GCD_PARTS * 12u * (size_t)FIN_VS_TILE;
            st->base_scratch =
                (float *)malloc(st->base_scratch_floats * sizeof(float));
            ref.out0 = (double *)malloc(6u * (size_t)n * sizeof(double));
            ref.n0 = 6u * (size_t)n;
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_in3 ||
                !st->o_in4 || !st->o_in5 || !st->o_in6 || !st->o_out0 ||
                !st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 ||
                !st->b_in4 || !st->b_in5 || !st->b_in6 || !st->b_out0 ||
                !st->b_put_f32 || !st->base_scratch || !ref.out0) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: OOM", request->name);
                fin_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *s = (float *)st->o_in0.contents, *k = (float *)st->o_in1.contents,
                  *r = (float *)st->o_in2.contents, *qv = (float *)st->o_in3.contents,
                  *v = (float *)st->o_in4.contents, *tm = (float *)st->o_in5.contents;
            uint8_t *ip = (uint8_t *)st->o_in6.contents;
            float *ipf = (float *)st->b_put_f32.contents;
            double *ref0 = ref.out0;
            uint32_t parts = n < FIN_VS_GCD_PARTS ? n : FIN_VS_GCD_PARTS;
            dispatch_apply(parts, q, ^(size_t t) {
              uint32_t i0 = (uint32_t)(((uint64_t)n * t) / parts);
              uint32_t i1 = (uint32_t)(((uint64_t)n * (t + 1u)) / parts);
              uint64_t rng = 0x512301ull ^ ((uint64_t)t * 0x9e3779b97f4a7c15ull);
              for (uint32_t i = i0; i < i1; i++) {
                  s[i] = rand_f32(&rng, 40.0f, 250.0f);
                  k[i] = s[i] * rand_f32(&rng, 0.55f, 1.85f);
                  r[i] = rand_f32(&rng, 0.0f, 0.08f);
                  qv[i] = rand_f32(&rng, 0.0f, 0.04f);
                  v[i] = rand_f32(&rng, 0.10f, 0.80f);
                  tm[i] = rand_f32(&rng, 0.10f, 4.0f);
                  ip[i] = (uint8_t)(i & 1u);
                  ipf[i] = (float)ip[i];
                  double o6[6];
                  ref_bsm_one_d(s[i], k[i], r[i], qv[i], v[i], tm[i], ip[i], o6);
                  for (int c = 0; c < 6; c++) ref0[(size_t)c * n + i] = o6[c];
              }
            });
            memcpy(st->b_in0.contents, s, f4);
            memcpy(st->b_in1.contents, k, f4);
            memcpy(st->b_in2.contents, r, f4);
            memcpy(st->b_in3.contents, qv, f4);
            memcpy(st->b_in4.contents, v, f4);
            memcpy(st->b_in5.contents, tm, f4);
            memcpy(st->b_in6.contents, ip, n);
            ideal_bytes = (double)n * 49.0;
            ideal_flops = (double)n * 90.0;
        } else if (which == FIN_VS_IV_GPU) {
            const uint32_t n = dims[0];
            st->iv_desc = (bm_fin_iv_desc){.n = n, .max_iters = 32u, .tol = 1e-6f};
            rc = bm_fin_iv_desc_check(&st->iv_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: bad desc (%s)",
                         request->name, bm_status_str(rc));
                fin_vs_release(st);
                return rc;
            }
            const size_t f4 = (size_t)n * sizeof(float);
            size_t est = 0u;
            if (mul_sz_ovf(f4, 22u, &est) ||
                add_sz_ovf(est, (size_t)n * sizeof(double), &est) ||
                est > FIN_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "%s: N=%u exceeds 6 GiB cap",
                         request->name, n);
                fin_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_in0 = new_shared_buf(f4); st->o_in1 = new_shared_buf(f4);
            st->o_in2 = new_shared_buf(f4); st->o_in3 = new_shared_buf(f4);
            st->o_in4 = new_shared_buf(f4); st->o_in5 = new_shared_buf(f4);
            st->o_in6 = new_shared_buf(n);  st->o_out0 = new_shared_buf(f4);
            st->o_out1 = new_shared_buf(n);
            st->b_in0 = new_shared_buf(f4); st->b_in1 = new_shared_buf(f4);
            st->b_in2 = new_shared_buf(f4); st->b_in3 = new_shared_buf(f4);
            st->b_in4 = new_shared_buf(f4); st->b_in5 = new_shared_buf(f4);
            st->b_in6 = new_shared_buf(n);  st->b_out0 = new_shared_buf(f4);
            st->b_out1 = new_shared_buf(n);
            st->b_put_f32 = new_shared_buf(f4);
            st->base_scratch_floats =
                (size_t)FIN_VS_GCD_PARTS * 14u * (size_t)FIN_VS_TILE;
            st->base_scratch =
                (float *)malloc(st->base_scratch_floats * sizeof(float));
            ref.out0 = (double *)malloc((size_t)n * sizeof(double));
            ref.n0 = n;
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_in3 ||
                !st->o_in4 || !st->o_in5 || !st->o_in6 || !st->o_out0 ||
                !st->o_out1 || !st->b_in0 || !st->b_in1 || !st->b_in2 ||
                !st->b_in3 || !st->b_in4 || !st->b_in5 || !st->b_in6 ||
                !st->b_out0 || !st->b_out1 || !st->b_put_f32 ||
                !st->base_scratch || !ref.out0) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: OOM", request->name);
                fin_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *pr = (float *)st->o_in0.contents, *s = (float *)st->o_in1.contents,
                  *k = (float *)st->o_in2.contents, *r = (float *)st->o_in3.contents,
                  *qv = (float *)st->o_in4.contents, *tm = (float *)st->o_in5.contents;
            uint8_t *ip = (uint8_t *)st->o_in6.contents;
            float *ipf = (float *)st->b_put_f32.contents;
            double *ref0 = ref.out0;
            uint32_t parts = n < FIN_VS_GCD_PARTS ? n : FIN_VS_GCD_PARTS;
            dispatch_apply(parts, q, ^(size_t t) {
              uint32_t i0 = (uint32_t)(((uint64_t)n * t) / parts);
              uint32_t i1 = (uint32_t)(((uint64_t)n * (t + 1u)) / parts);
              uint64_t rng = 0x512302ull ^ ((uint64_t)t * 0x9e3779b97f4a7c15ull);
              for (uint32_t i = i0; i < i1; i++) {
                  s[i] = rand_f32(&rng, 50.0f, 200.0f);
                  k[i] = s[i] * rand_f32(&rng, 0.80f, 1.25f);
                  r[i] = rand_f32(&rng, 0.0f, 0.07f);
                  qv[i] = rand_f32(&rng, 0.0f, 0.03f);
                  tm[i] = rand_f32(&rng, 0.25f, 3.5f);
                  ip[i] = (uint8_t)(i & 1u);
                  ipf[i] = (float)ip[i];
                  double sig = rand_f64(&rng, 0.20, 0.90);
                  double o6[6];
                  ref_bsm_one_d(s[i], k[i], r[i], qv[i], sig, tm[i], ip[i], o6);
                  pr[i] = (float)o6[0];
                  ref0[i] = sig;
              }
            });
            memcpy(st->b_in0.contents, pr, f4);
            memcpy(st->b_in1.contents, s, f4);
            memcpy(st->b_in2.contents, k, f4);
            memcpy(st->b_in3.contents, r, f4);
            memcpy(st->b_in4.contents, qv, f4);
            memcpy(st->b_in5.contents, tm, f4);
            memcpy(st->b_in6.contents, ip, n);
            ideal_bytes = (double)n * 30.0;
            ideal_flops = (double)n * 320.0;
        } else if (which == FIN_VS_PDE1D_GPU) {
            const uint32_t B = dims[0], n_s = dims[1], n_t = dims[2];
            st->pde1d_desc =
                (bm_fin_pde1d_desc){.batch = B, .n_s = n_s, .n_t = n_t};
            rc = bm_fin_pde1d_desc_check(&st->pde1d_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: bad desc (%s)",
                         request->name, bm_status_str(rc));
                fin_vs_release(st);
                return rc;
            }
            const size_t cb = (size_t)B * sizeof(bm_fin_pde1d_contract);
            const size_t ob = (size_t)B * sizeof(float);
            size_t est = 0u, ref_b = 0u, sc_b = 0u;
            if (mul_sz_ovf(cb, 2u, &est) || mul_sz_ovf(ob, 6u, &ref_b) ||
                add_sz_ovf(est, ref_b, &est) ||
                mul_sz_ovf((size_t)B, 3u * sizeof(double), &ref_b) ||
                add_sz_ovf(est, ref_b, &est) ||
                mul_sz_ovf((size_t)FIN_VS_GCD_PARTS * 5u,
                           (size_t)n_s * sizeof(float), &sc_b) ||
                add_sz_ovf(est, sc_b, &est) || est > FIN_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: %ux%ux%u exceeds 6 GiB cap", request->name, B,
                         n_s, n_t);
                fin_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_in0 = new_shared_buf(cb);
            st->o_out0 = new_shared_buf(ob);
            st->o_out1 = new_shared_buf(ob);
            st->o_out2 = new_shared_buf(ob);
            st->b_in0 = new_shared_buf(cb);
            st->b_out0 = new_shared_buf(ob);
            st->b_out1 = new_shared_buf(ob);
            st->b_out2 = new_shared_buf(ob);
            st->base_scratch_floats =
                (size_t)FIN_VS_GCD_PARTS * 5u * (size_t)n_s;
            st->base_scratch =
                (float *)malloc(st->base_scratch_floats * sizeof(float));
            ref.out0 = (double *)malloc((size_t)B * sizeof(double));
            ref.out1 = (double *)malloc((size_t)B * sizeof(double));
            ref.out2 = (double *)malloc((size_t)B * sizeof(double));
            ref.n0 = ref.n1 = ref.n2 = B;
            if (!st->o_in0 || !st->o_out0 || !st->o_out1 || !st->o_out2 ||
                !st->b_in0 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->base_scratch || !ref.out0 || !ref.out1 || !ref.out2) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: OOM", request->name);
                fin_vs_release(st);
                return BM_ERR_MEMORY;
            }
            bm_fin_pde1d_contract *cs =
                (bm_fin_pde1d_contract *)st->o_in0.contents;
            uint64_t rng = 0x512303ull;
            for (uint32_t b = 0u; b < B; b++) {
                memset(&cs[b], 0, sizeof cs[b]);
                cs[b].spot = rand_f32(&rng, 80.0f, 120.0f);
                cs[b].strike = rand_f32(&rng, 85.0f, 115.0f);
                cs[b].rate = rand_f32(&rng, 0.02f, 0.07f);
                cs[b].div_yield = (b & 1u) ? 0.0f : rand_f32(&rng, 0.03f, 0.08f);
                cs[b].vol = rand_f32(&rng, 0.18f, 0.45f);
                cs[b].maturity = rand_f32(&rng, 0.4f, 1.5f);
                cs[b].is_put = b & 1u;
                cs[b].exercise = BM_FIN_AMERICAN;
                cs[b].barrier_type = BM_FIN_BARRIER_NONE;
            }
            memcpy(st->b_in0.contents, cs, cb);
            rc = ref_pde1d_batch_f64(&st->pde1d_desc, cs, ref.out0, ref.out1,
                                     ref.out2);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: ref OOM", request->name);
                fin_vs_release(st);
                return rc;
            }
            ideal_bytes = (double)B * (double)n_s * (double)n_t * 8.0;
            ideal_flops = (double)B * (double)n_s * (double)n_t * 18.0;
        } else if (which == FIN_VS_HESTON_GPU) {
            const uint32_t B = dims[0], n_s = dims[1], n_v = dims[2],
                           n_t = dims[3];
            st->heston_desc = (bm_fin_heston_desc){.batch = B,
                                                   .n_s = n_s,
                                                   .n_v = n_v,
                                                   .n_t = n_t,
                                                   .theta = 0.5f};
            rc = bm_fin_heston_desc_check(&st->heston_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: bad desc (%s)",
                         request->name, bm_status_str(rc));
                fin_vs_release(st);
                return rc;
            }
            const size_t nv_ns = (size_t)n_v * n_s;
            const size_t nmax = n_s > n_v ? n_s : n_v;
            const size_t wpt =
                8u * nv_ns + 8u * (size_t)n_s + 8u * (size_t)n_v + 2u * nmax;
            const uint32_t parts =
                B < FIN_VS_GCD_PARTS ? B : FIN_VS_GCD_PARTS;
            size_t est = 0u;
            if (mul_sz_ovf(wpt, (size_t)parts * sizeof(float), &est) ||
                est > FIN_VS_MAX_MEM_BYTES / 2u) {
                snprintf(message, message_size, "%s: exceeds 6 GiB cap",
                         request->name);
                fin_vs_release(st);
                return BM_ERR_RANGE;
            }
            const size_t cb = (size_t)B * sizeof(bm_fin_heston_contract);
            const size_t ob = (size_t)B * sizeof(float);
            st->o_in0 = new_shared_buf(cb);
            st->o_out0 = new_shared_buf(ob);
            st->b_in0 = new_shared_buf(cb);
            st->b_out0 = new_shared_buf(ob);
            st->base_scratch_floats = wpt * (size_t)parts;
            st->base_scratch =
                (float *)malloc(st->base_scratch_floats * sizeof(float));
            ref.out0 = (double *)malloc((size_t)B * sizeof(double));
            ref.n0 = B;
            if (!st->o_in0 || !st->o_out0 || !st->b_in0 || !st->b_out0 ||
                !st->base_scratch || !ref.out0) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: OOM", request->name);
                fin_vs_release(st);
                return BM_ERR_MEMORY;
            }
            bm_fin_heston_contract *cs =
                (bm_fin_heston_contract *)st->o_in0.contents;
            uint64_t rng = 0x512304ull;
            for (uint32_t b = 0u; b < B; b++) {
                memset(&cs[b], 0, sizeof cs[b]);
                cs[b].spot = rand_f32(&rng, 90.0f, 110.0f);
                cs[b].strike = rand_f32(&rng, 90.0f, 110.0f);
                cs[b].rate = rand_f32(&rng, 0.02f, 0.06f);
                cs[b].div_yield = rand_f32(&rng, 0.0f, 0.02f);
                cs[b].v0 = rand_f32(&rng, 0.03f, 0.07f);
                cs[b].kappa = rand_f32(&rng, 1.2f, 2.8f);
                cs[b].eta = rand_f32(&rng, 0.03f, 0.07f);
                cs[b].sigma_v = rand_f32(&rng, 0.25f, 0.45f);
                cs[b].rho = rand_f32(&rng, -0.75f, 0.35f);
                cs[b].maturity = rand_f32(&rng, 0.5f, 1.5f);
                cs[b].is_put = b & 1u;
                cs[b].exercise = BM_FIN_EUROPEAN;
            }
            memcpy(st->b_in0.contents, cs, cb);
            rc = ref_heston_batch_f64(&st->heston_desc, cs, ref.out0);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: ref OOM", request->name);
                fin_vs_release(st);
                return rc;
            }
            ideal_bytes = (double)B * (double)n_s * (double)n_v * (double)n_t * 32.0;
            ideal_flops = (double)B * (double)n_s * (double)n_v * (double)n_t * 64.0;
        } else if (which == FIN_VS_LSM_GPU) {
            const uint32_t np = dims[0], ns = dims[1];
            st->lsm_desc = (bm_fin_lsm_desc){.n_paths = np,
                                             .n_steps = ns,
                                             .exercise_stride = 1u,
                                             .is_put = 1u,
                                             .spot = 36.0f,
                                             .strike = 40.0f,
                                             .rate = 0.06f,
                                             .div_yield = 0.0f,
                                             .vol = 0.20f,
                                             .maturity = 1.0f,
                                             .seed = 0x512305ull,
                                             .flags = (np & 1u)
                                                          ? 0u
                                                          : BM_FIN_LSM_ANTITHETIC};
            rc = bm_fin_lsm_desc_check(&st->lsm_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: bad desc (%s)",
                         request->name, bm_status_str(rc));
                fin_vs_release(st);
                return rc;
            }
            size_t path_f = 0u, est = 0u;
            if (mul_sz_ovf((size_t)np, (size_t)ns, &path_f) ||
                mul_sz_ovf(path_f, sizeof(float) + sizeof(double), &est) ||
                est > FIN_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "%s: exceeds 6 GiB cap",
                         request->name);
                fin_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_out0 = new_shared_buf(16u);
            st->b_out0 = new_shared_buf(16u);
            st->base_scratch_floats = path_f;
            st->base_scratch = (float *)malloc(path_f * sizeof(float));
            st->base_scratch2_floats =
                (size_t)np + (size_t)FIN_VS_GCD_PARTS * 1024u;
            st->base_scratch2 =
                (float *)malloc(st->base_scratch2_floats * sizeof(float));
            st->base_u32_count = np;
            st->base_u32_scratch = (uint32_t *)malloc(np * sizeof(uint32_t));
            ref.out0 = (double *)malloc(4u * sizeof(double));
            ref.n0 = 4u;
            if (!st->o_out0 || !st->b_out0 || !st->base_scratch ||
                !st->base_scratch2 || !st->base_u32_scratch || !ref.out0) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: OOM", request->name);
                fin_vs_release(st);
                return BM_ERR_MEMORY;
            }
            rc = ref_lsm_f64(&st->lsm_desc, ref.out0);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: ref OOM", request->name);
                fin_vs_release(st);
                return rc;
            }
            ideal_bytes = (double)np * (double)ns * 8.0;
            ideal_flops = (double)np * (double)ns * 50.0;
        } else {
            // FIN_VS_VAR_HETERO
            const uint32_t N = dims[0], M = dims[1];
            const uint32_t K = 16u;
            st->var_desc = (bm_fin_var_desc){.n_scen = N,
                                             .n_assets = M,
                                             .n_options = K,
                                             .alpha = 0.99f,
                                             .seed = 0x512306ull,
                                             .flags = (N & 1u)
                                                          ? 0u
                                                          : BM_FIN_VAR_ANTITHETIC};
            rc = bm_fin_var_desc_check(&st->var_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: bad desc (%s)",
                         request->name, bm_status_str(rc));
                fin_vs_release(st);
                return rc;
            }
            const size_t lb = (size_t)M * M * sizeof(float);
            const size_t mb = (size_t)M * sizeof(float);
            const size_t ob = (size_t)K * sizeof(bm_fin_var_option);
            const size_t pb = (size_t)N * sizeof(float);
            const size_t blk = 1024u;
            const size_t tile_f =
                (size_t)FIN_VS_GCD_PARTS * (2u * blk * M + 6u * blk);
            size_t est = 0u;
            if (mul_sz_ovf(pb, 6u, &est) ||
                add_sz_ovf(est, tile_f * sizeof(float), &est) ||
                est > FIN_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "%s: exceeds 6 GiB cap",
                         request->name);
                fin_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_in0 = new_shared_buf(lb); st->o_in1 = new_shared_buf(mb);
            st->o_in2 = new_shared_buf(mb); st->o_in3 = new_shared_buf(mb);
            st->o_in4 = new_shared_buf(ob);
            st->o_out0 = new_shared_buf(pb); st->o_out1 = new_shared_buf(16u);
            st->b_in0 = new_shared_buf(lb); st->b_in1 = new_shared_buf(mb);
            st->b_in2 = new_shared_buf(mb); st->b_in3 = new_shared_buf(mb);
            st->b_in4 = new_shared_buf(ob);
            st->b_out0 = new_shared_buf(pb); st->b_out1 = new_shared_buf(16u);
            st->base_scratch_floats = tile_f;
            st->base_scratch = (float *)malloc(tile_f * sizeof(float));
            st->base_scratch2_floats = N;
            st->base_scratch2 = (float *)malloc(pb);
            ref.out0 = (double *)malloc((size_t)N * sizeof(double));
            ref.out1 = (double *)malloc(4u * sizeof(double));
            ref.n0 = N;
            ref.n1 = 4u;
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_in3 ||
                !st->o_in4 || !st->o_out0 || !st->o_out1 || !st->b_in0 ||
                !st->b_in1 || !st->b_in2 || !st->b_in3 || !st->b_in4 ||
                !st->b_out0 || !st->b_out1 || !st->base_scratch ||
                !st->base_scratch2 || !ref.out0 || !ref.out1) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: OOM", request->name);
                fin_vs_release(st);
                return BM_ERR_MEMORY;
            }
            uint64_t rng = 0x512307ull;
            float *L = (float *)st->o_in0.contents;
            float *mu = (float *)st->o_in1.contents;
            float *de = (float *)st->o_in2.contents;
            float *ga = (float *)st->o_in3.contents;
            bm_fin_var_option *opts = (bm_fin_var_option *)st->o_in4.contents;
            memset(L, 0, lb);
            for (uint32_t i = 0u; i < M; i++) {
                double rsq = 0.0;
                for (uint32_t j = 0u; j < i; j++) {
                    double v = rand_f64(&rng, -0.05, 0.05) / sqrt((double)M);
                    L[(size_t)i * M + j] = (float)v;
                    rsq += v * v;
                }
                double si = rand_f64(&rng, 0.015, 0.035);
                L[(size_t)i * M + i] = (float)sqrt(fmax(si * si - rsq, 1e-6));
                mu[i] = rand_f32(&rng, -0.001f, 0.0015f);
                de[i] = rand_f32(&rng, -400.0f, 600.0f);
                ga[i] = rand_f32(&rng, -500.0f, 800.0f);
            }
            for (uint32_t k = 0u; k < K; k++) {
                opts[k].asset_idx = (k * 5u) % M;
                opts[k].is_put = k & 1u;
                opts[k].position = (k % 3u == 0u) ? -8.0f : 10.0f;
                opts[k].spot = 100.0f + (float)k;
                opts[k].strike = 98.0f + (float)k * 1.25f;
                opts[k].rate = 0.04f;
                opts[k].div_yield = 0.01f;
                opts[k].vol = 0.24f;
                opts[k].maturity = 0.5f;
                double o6[6];
                ref_bsm_one_d(opts[k].spot, opts[k].strike, opts[k].rate,
                              opts[k].div_yield, opts[k].vol, opts[k].maturity,
                              (int)opts[k].is_put, o6);
                opts[k].base_price = (float)o6[0];
            }
            memcpy(st->b_in0.contents, L, lb);
            memcpy(st->b_in1.contents, mu, mb);
            memcpy(st->b_in2.contents, de, mb);
            memcpy(st->b_in3.contents, ga, mb);
            memcpy(st->b_in4.contents, opts, ob);
            rc = ref_var_f64(&st->var_desc, L, mu, de, ga, opts, ref.out0,
                             ref.out1);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: ref OOM", request->name);
                fin_vs_release(st);
                return rc;
            }
            ideal_bytes = (double)(pb + lb + 3u * mb + ob + 16u);
            ideal_flops = (double)N * ((double)M * (double)M + 5.0 * (double)M +
                                       80.0 * (double)K);
        }

        // Assemble candidate baselines
        NSMutableArray<BMVsFinCand *> *cands = [NSMutableArray new];
        if (which == FIN_VS_BSM_HETERO) {
            BMVsFinCand *cv = [BMVsFinCand new];
            cv.name = @"vforce.gcd10"; cv.kind = FIN_CAND_VFORCE_GCD10;
            [cands addObject:cv];
            BMVsFinCand *cg = [BMVsFinCand new];
            cg.name = @"gcd.10c"; cg.kind = FIN_CAND_GCD_10C;
            [cands addObject:cg];
            build_bsm_mpsg_cands(st, cands);
        } else if (which == FIN_VS_IV_GPU) {
            BMVsFinCand *cv = [BMVsFinCand new];
            cv.name = @"vforce.gcd10"; cv.kind = FIN_CAND_VFORCE_GCD10;
            [cands addObject:cv];
            BMVsFinCand *cg = [BMVsFinCand new];
            cg.name = @"gcd.10c"; cg.kind = FIN_CAND_GCD_10C;
            [cands addObject:cg];
            build_iv_mpsg_cands(st, cands);
        } else if (which == FIN_VS_PDE1D_GPU) {
            BMVsFinCand *cg = [BMVsFinCand new];
            cg.name = @"gcd.10c"; cg.kind = FIN_CAND_GCD_10C;
            [cands addObject:cg];
            BMVsFinCand *c1 = [BMVsFinCand new];
            c1.name = @"cpu.1t"; c1.kind = FIN_CAND_CPU_1T;
            [cands addObject:c1];
            build_pde1d_mpsg_cands(st, cands);
        } else if (which == FIN_VS_HESTON_GPU) {
            BMVsFinCand *cg = [BMVsFinCand new];
            cg.name = @"gcd.10c"; cg.kind = FIN_CAND_GCD_10C;
            [cands addObject:cg];
            BMVsFinCand *c1 = [BMVsFinCand new];
            c1.name = @"cpu.1t"; c1.kind = FIN_CAND_CPU_1T;
            [cands addObject:c1];
            build_heston_mpsg_cands(st, cands);
        } else if (which == FIN_VS_LSM_GPU) {
            BMVsFinCand *ca = [BMVsFinCand new];
            ca.name = @"accel.gcd10"; ca.kind = FIN_CAND_ACCEL_GCD10;
            [cands addObject:ca];
            BMVsFinCand *cg = [BMVsFinCand new];
            cg.name = @"gcd.10c"; cg.kind = FIN_CAND_GCD_10C;
            [cands addObject:cg];
            build_lsm_mpsg_cands(st, cands);
        } else {
            BMVsFinCand *ct = [BMVsFinCand new];
            ct.name = @"accel.tiled"; ct.kind = FIN_CAND_ACCEL_TILED;
            [cands addObject:ct];
            build_var_mpsg_cands(st, cands);
        }

        // Verify and trial every candidate baseline
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32] = {0};
        int trial_cnt = 0;

        BMVsFinCand *winner = nil;
        NSString *chosen_name = nil;
        int chosen_idx = -1;
        double best_shown = INFINITY, best_wall = INFINITY;

        for (BMVsFinCand *cand in cands) {
            if (run_cand_once(st, cand, 0) != BM_OK) continue;
            int pass = 0;
            char tmp_chk[160] = {0};
            verify_side(st, &ref, VS_BASE, 0, &pass, tmp_chk, sizeof tmp_chk);
            if (!pass) continue;
            double wns = 0.0;
            if (trial_cand(st, cand, 0, &wns) != BM_OK) continue;
            double sh = shown_4g(wns);
            int idx = trial_cnt;
            if (trial_cnt < 31) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = wns;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (sh < best_shown || (sh == best_shown && wns < best_wall)) {
                best_shown = sh; best_wall = wns;
                winner = cand; chosen_name = cand.name; chosen_idx = idx;
            }
        }

        if (winner == nil) {
            ref_free(&ref);
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification",
                     request->name);
            fin_vs_release(st);
            return BM_ERR_METAL;
        }

        // Symmetric MTLSharedEvent spin-wait trial on winning MPSGraph candidate
        if (winner.kind == FIN_CAND_MPSGRAPH) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, &ev_wall) == BM_OK) {
                NSString *ev_nm =
                    [NSString stringWithFormat:@"%@.ev", winner.name];
                double ev_sh = shown_4g(ev_wall);
                int ev_idx = trial_cnt;
                if (trial_cnt < 32) {
                    [trial_names addObject:ev_nm];
                    trial_walls[trial_cnt] = ev_wall;
                    trial_cnt++;
                } else {
                    ev_idx = -1;
                }
                if (ev_sh < best_shown ||
                    (ev_sh == best_shown && ev_wall < best_wall)) {
                    winner.useEvent = 1;
                    chosen_name = ev_nm;
                    chosen_idx = ev_idx;
                    best_shown = ev_sh;
                    best_wall = ev_wall;
                }
            }
        }
        st->winner = winner;

        // Warm up our engine (calibrates adaptive split on HETERO)
        for (int w = 0; w < (st->is_hetero ? 6 : 2); w++) {
            rc = run_ours_once(st);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: ours warmup failed (%s)",
                         request->name, bm_status_str(rc));
                fin_vs_release(st);
                return rc;
            }
        }

        // Clean final verification run on BOTH sides + --corrupt injection
        rc = run_ours_once(st);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent);
        }
        if (rc != BM_OK) {
            ref_free(&ref);
            snprintf(message, message_size, "%s: final check run failed (%s)",
                     request->name, bm_status_str(rc));
            fin_vs_release(st);
            return rc;
        }

        verify_side(st, &ref, VS_OURS, request->corrupt == VS_OURS,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);
        verify_side(st, &ref, VS_BASE, request->corrupt == VS_BASE,
                    &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                    sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);

        // Format trials string (winner first, then ascending wall ns)
        pair->trials[0] = '\0';
        int order[32];
        uint8_t used[32] = {0};
        int oc = 0;
        if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
            order[oc++] = chosen_idx;
            used[chosen_idx] = 1u;
        }
        int rem[32], rc_cnt = 0;
        for (int i = 0; i < trial_cnt; i++) {
            if (!used[i]) rem[rc_cnt++] = i;
        }
        for (int a = 0; a < rc_cnt; a++) {
            for (int b = a + 1; b < rc_cnt; b++) {
                if (trial_walls[rem[b]] < trial_walls[rem[a]]) {
                    int tmp = rem[a]; rem[a] = rem[b]; rem[b] = tmp;
                }
            }
        }
        for (int k = 0; k < rc_cnt; k++) order[oc++] = rem[k];
        size_t pos = 0u;
        for (int k = 0; k < oc; k++) {
            int idx = order[k];
            char entry[96];
            int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                pos == 0u ? "" : " ",
                                trial_names[(NSUInteger)idx].UTF8String,
                                trial_walls[idx]);
            if (elen > 0 && pos + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                pos += (size_t)elen;
            }
        }

        pair->state = st;
        pair->sample = fin_vs_sample;
        pair->release = fin_vs_release;
    }

    ref_free(&ref);
    return BM_OK;
}
