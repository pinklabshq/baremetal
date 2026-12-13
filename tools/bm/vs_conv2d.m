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

#include <baremetal/conv2d.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CONV_TRIAL_SAMPLES 5
#define CONV_TRIAL_WARM_NS 15000000ull
#define CONV_CPU_TRIAL_SAMPLES 7
#define CONV_CPU_TRIAL_WARM_NS 3000000ull
#define CONV_SPIN_TIMEOUT_NS 30000000000ull
#define CONV_MAX_CANDS 9

typedef enum conv_vs_kind {
    CONV_VS_GPU_F16 = 0,
    CONV_VS_GPU_F32 = 1,
    CONV_VS_GPU_DW_F16 = 2,
    CONV_VS_CPU_F32 = 3,
    CONV_VS_HETERO_F16 = 4,
} conv_vs_kind;

static id<MTLDevice> conv_dev;
static id<MTLCommandQueue> conv_q;
static id<MTLSharedEvent> conv_ev;
static uint64_t conv_sig;

static bm_status open_metal(char *message, size_t message_size)
{
    if (conv_dev != nil) {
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
    conv_dev = dev;
    conv_q = q;
    conv_ev = ev;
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

static inline uint16_t f32_to_f16(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static void fill_tensor(void *dst, int is_f16, size_t count, uint32_t seed,
                        float scale)
{
    uint32_t s = seed | 1u;
    if (is_f16) {
        uint16_t *p = dst;
        for (size_t i = 0u; i < count; i++) {
            int v = (int)(xorshift32(&s) >> 21) - 1024;
            p[i] = f32_to_f16(((float)v / 1024.0f) * scale);
        }
    } else {
        float *p = dst;
        for (size_t i = 0u; i < count; i++) {
            int v = (int)(xorshift32(&s) >> 21) - 1024;
            p[i] = ((float)v / 1024.0f) * scale;
        }
    }
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static void transpose_ohwi_to_oihw(const void *src, void *dst, uint32_t co,
                                   uint32_t k, uint32_t ci_g, int is_f16)
{
    for (uint32_t o = 0u; o < co; o++) {
        for (uint32_t ky = 0u; ky < k; ky++) {
            for (uint32_t kx = 0u; kx < k; kx++) {
                for (uint32_t c = 0u; c < ci_g; c++) {
                    size_t si = (((size_t)o * k + ky) * k + kx) * ci_g + c;
                    size_t di = (((size_t)o * ci_g + c) * k + ky) * k + kx;
                    if (is_f16) {
                        ((uint16_t *)dst)[di] = ((const uint16_t *)src)[si];
                    } else {
                        ((float *)dst)[di] = ((const float *)src)[si];
                    }
                }
            }
        }
    }
}

static void transpose_ohwi_to_hwio(const void *src, void *dst, uint32_t co,
                                   uint32_t k, uint32_t ci_g, int is_f16)
{
    for (uint32_t o = 0u; o < co; o++) {
        for (uint32_t ky = 0u; ky < k; ky++) {
            for (uint32_t kx = 0u; kx < k; kx++) {
                for (uint32_t c = 0u; c < ci_g; c++) {
                    size_t si = (((size_t)o * k + ky) * k + kx) * ci_g + c;
                    size_t di = (((size_t)ky * k + kx) * ci_g + c) * co + o;
                    if (is_f16) {
                        ((uint16_t *)dst)[di] = ((const uint16_t *)src)[si];
                    } else {
                        ((float *)dst)[di] = ((const float *)src)[si];
                    }
                }
            }
        }
    }
}

// Depthwise OHWI [C, K, K, 1] -> HWIO [K, K, C, 1]
static void transpose_dw_ohwi_to_hwio(const void *src, void *dst, uint32_t ch,
                                      uint32_t k, int is_f16)
{
    for (uint32_t c = 0u; c < ch; c++) {
        for (uint32_t ky = 0u; ky < k; ky++) {
            for (uint32_t kx = 0u; kx < k; kx++) {
                size_t si = ((size_t)c * k + ky) * k + kx;
                size_t di = ((size_t)ky * k + kx) * ch + c;
                if (is_f16) {
                    ((uint16_t *)dst)[di] = ((const uint16_t *)src)[si];
                } else {
                    ((float *)dst)[di] = ((const float *)src)[si];
                }
            }
        }
    }
}

static void nhwc_to_nchw_f32(const float *src, float *dst, uint32_t n,
                             uint32_t h, uint32_t w, uint32_t c)
{
    size_t hw = (size_t)h * w;
    dispatch_apply((size_t)n * h,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t nh) {
                       uint32_t ni = (uint32_t)(nh / h);
                       uint32_t yi = (uint32_t)(nh - (size_t)ni * h);
                       const float *sr = src + ((size_t)ni * h + yi) * w * c;
                       float *dn = dst + (size_t)ni * c * hw + (size_t)yi * w;
                       for (uint32_t xi = 0u; xi < w; xi++) {
                           const float *sp = sr + (size_t)xi * c;
                           for (uint32_t ci = 0u; ci < c; ci++) {
                               dn[(size_t)ci * hw + xi] = sp[ci];
                           }
                       }
                   });
}

static void nchw_to_nhwc_f32(const float *src, float *dst, uint32_t n,
                             uint32_t h, uint32_t w, uint32_t c)
{
    size_t hw = (size_t)h * w;
    dispatch_apply((size_t)n * h,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t nh) {
                       uint32_t ni = (uint32_t)(nh / h);
                       uint32_t yi = (uint32_t)(nh - (size_t)ni * h);
                       const float *sn =
                           src + (size_t)ni * c * hw + (size_t)yi * w;
                       float *dr = dst + ((size_t)ni * h + yi) * w * c;
                       for (uint32_t xi = 0u; xi < w; xi++) {
                           float *dp = dr + (size_t)xi * c;
                           for (uint32_t ci = 0u; ci < c; ci++) {
                               dp[ci] = sn[(size_t)ci * hw + xi];
                           }
                       }
                   });
}

// ---------------------------------------------------------------------------
// Shared 100%-element pure-double direct Conv2D reference
// ---------------------------------------------------------------------------

static bm_status build_double_ref(const bm_conv2d_desc *d, const void *in_buf,
                                  const void *w_buf, double *ref_out,
                                  double *abs_out)
{
    int is_f16 = d->dtype == BM_CONV2D_F16;
    uint32_t n = d->n, h = d->hi, w = d->wi, ci = d->ci, co = d->co;
    uint32_t k = d->kh, pad = d->ph;

    if (d->groups == ci && ci == co) {
        // Direct parallel pure-double depthwise stencil
        dispatch_apply(
            (size_t)n * h,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t nh) {
                uint32_t ni = (uint32_t)(nh / h);
                uint32_t yo = (uint32_t)(nh - (size_t)ni * h);
                for (uint32_t xo = 0u; xo < w; xo++) {
                    size_t ob = (((size_t)ni * h + yo) * w + xo) * ci;
                    for (uint32_t c = 0u; c < ci; c++) {
                        double s = 0.0, a = 0.0;
                        size_t wb = (size_t)c * k * k;
                        for (uint32_t ky = 0u; ky < k; ky++) {
                            int iy = (int)yo + (int)ky - (int)pad;
                            if (iy < 0 || iy >= (int)h) {
                                continue;
                            }
                            for (uint32_t kx = 0u; kx < k; kx++) {
                                int ix = (int)xo + (int)kx - (int)pad;
                                if (ix < 0 || ix >= (int)w) {
                                    continue;
                                }
                                size_t ib =
                                    (((size_t)ni * h + (size_t)iy) * w +
                                     (size_t)ix) *
                                        ci +
                                    c;
                                double xv =
                                    is_f16
                                        ? (double)f16_to_f32(
                                              ((const uint16_t *)in_buf)[ib])
                                        : (double)((const float *)in_buf)[ib];
                                size_t wi = wb + (size_t)ky * k + kx;
                                double wv =
                                    is_f16
                                        ? (double)f16_to_f32(
                                              ((const uint16_t *)w_buf)[wi])
                                        : (double)((const float *)w_buf)[wi];
                                s += xv * wv;
                                a += fabs(xv * wv);
                            }
                        }
                        ref_out[ob + c] = s;
                        abs_out[ob + c] = a;
                    }
                }
            });
        return BM_OK;
    }

    // Standard Conv2D (groups == 1): exact double im2col + cblas_dgemm gives
    // exact 53-bit IEEE-754 double inner products for 100% of all outputs.
    size_t m = (size_t)n * h * w;
    size_t kk = (size_t)k * k * ci;
    double *a_mat = malloc(m * kk * sizeof(double));
    double *a_abs = malloc(m * kk * sizeof(double));
    double *b_mat = malloc(kk * co * sizeof(double));
    double *b_abs = malloc(kk * co * sizeof(double));
    if (!a_mat || !a_abs || !b_mat || !b_abs) {
        free(a_mat);
        free(a_abs);
        free(b_mat);
        free(b_abs);
        return BM_ERR_MEMORY;
    }

    dispatch_apply((size_t)n * h,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t nh) {
                       uint32_t ni = (uint32_t)(nh / h);
                       uint32_t yo = (uint32_t)(nh - (size_t)ni * h);
                       for (uint32_t xo = 0u; xo < w; xo++) {
                           size_t row = ((size_t)ni * h + yo) * w + xo;
                           double *ar = a_mat + row * kk;
                           double *aa = a_abs + row * kk;
                           size_t col = 0u;
                           for (uint32_t ky = 0u; ky < k; ky++) {
                               int iy = (int)yo + (int)ky - (int)pad;
                               for (uint32_t kx = 0u; kx < k; kx++) {
                                   int ix = (int)xo + (int)kx - (int)pad;
                                   if (iy >= 0 && iy < (int)h && ix >= 0 &&
                                       ix < (int)w) {
                                       size_t ib =
                                           (((size_t)ni * h + (size_t)iy) * w +
                                            (size_t)ix) *
                                           ci;
                                       for (uint32_t c = 0u; c < ci; c++) {
                                           double xv =
                                               is_f16
                                                   ? (double)f16_to_f32(
                                                         ((const uint16_t *)
                                                              in_buf)[ib + c])
                                                   : (double)((const float *)
                                                                  in_buf)[ib +
                                                                          c];
                                           ar[col + c] = xv;
                                           aa[col + c] = fabs(xv);
                                       }
                                   } else {
                                       memset(ar + col, 0, ci * sizeof(double));
                                       memset(aa + col, 0, ci * sizeof(double));
                                   }
                                   col += ci;
                               }
                           }
                       }
                   });

    for (uint32_t o = 0u; o < co; o++) {
        for (size_t ki = 0u; ki < kk; ki++) {
            size_t wi = (size_t)o * kk + ki;
            double wv = is_f16 ? (double)f16_to_f32(((const uint16_t *)w_buf)[wi])
                               : (double)((const float *)w_buf)[wi];
            b_mat[ki * co + o] = wv;
            b_abs[ki * co + o] = fabs(wv);
        }
    }

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)co,
                (int)kk, 1.0, a_mat, (int)kk, b_mat, (int)co, 0.0, ref_out,
                (int)co);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)co,
                (int)kk, 1.0, a_abs, (int)kk, b_abs, (int)co, 0.0, abs_out,
                (int)co);

    free(a_mat);
    free(a_abs);
    free(b_mat);
    free(b_abs);
    return BM_OK;
}

static void check_acc_f32(const void *got_ptr, int is_f16, size_t elems,
                          size_t k_dot, const double *ref, const double *abss,
                          double gpu_ns, int *pass_out, char *txt,
                          size_t txt_sz)
{
    const double u_acc = ldexp(1.0, -24);
    const double u_out = is_f16 ? ldexp(1.0, -11) : ldexp(1.0, -24);
    const uint16_t *hp = got_ptr;
    const float *fp = got_ptr;
    size_t bad = 0u;
    double max_err = 0.0;
    double max_rat = 0.0;
    for (size_t i = 0u; i < elems; i++) {
        double g = is_f16 ? (double)f16_to_f32(hp[i]) : (double)fp[i];
        double tol =
            (double)k_dot * u_acc * abss[i] + u_out * fabs(ref[i]);
        double err = fabs(g - ref[i]);
        if (!isfinite(g) || err > tol) {
            bad++;
        }
        if (isfinite(err) && err > max_err) {
            max_err = err;
        }
        double rat = tol > 0.0 ? (err / tol) : (err > 0.0 ? 1e9 : 0.0);
        if (isfinite(rat) && rat > max_rat) {
            max_rat = rat;
        }
    }
    *pass_out = (bad == 0u) ? 1 : 0;
    if (bad == 0u) {
        if (gpu_ns > 0.0) {
            snprintf(txt, txt_sz,
                     "ok %zu/%zu max_err=%.2e bound=acc_f32 (ratio=%.2f, "
                     "gpu=%.1fus)",
                     elems, elems, max_err, max_rat, gpu_ns / 1e3);
        } else {
            snprintf(txt, txt_sz,
                     "ok %zu/%zu max_err=%.2e bound=acc_f32 (ratio=%.2f)",
                     elems, elems, max_err, max_rat);
        }
    } else {
        snprintf(txt, txt_sz,
                 "FAIL bad=%zu/%zu max_err=%.2e bound=acc_f32 (ratio=%.2f)",
                 bad, elems, max_err, max_rat);
    }
}

// ---------------------------------------------------------------------------
// MPSCNN Data Source Wrapper
// ---------------------------------------------------------------------------

@interface BmConvDataSource : NSObject <MPSCNNConvolutionDataSource>
@property(nonatomic, assign) MPSDataType dt;
@property(nonatomic, strong) MPSCNNConvolutionDescriptor *desc;
@property(nonatomic, assign) void *wptr;
@end

@implementation BmConvDataSource
- (MPSDataType)dataType { return self.dt; }
- (MPSCNNConvolutionDescriptor *)descriptor { return self.desc; }
- (void *)weights { return self.wptr; }
- (float *)biasTerms { return NULL; }
- (BOOL)load { return YES; }
- (void)purge {}
- (NSString *)label { return @"bm_vs_conv2d"; }
- (id)copyWithZone:(NSZone *)zone
{
    BmConvDataSource *c = [[BmConvDataSource allocWithZone:zone] init];
    c.dt = self.dt;
    c.desc = [self.desc copy];
    c.wptr = self.wptr;
    return c;
}
@end

// ---------------------------------------------------------------------------
// Benchmark State
// ---------------------------------------------------------------------------

typedef enum base_cand_type {
    BC_MPSG_A_L1 = 0,  // OIHW (std) or DW HWIO (dw), Level1
    BC_MPSG_A_L0 = 1,  // OIHW (std) or DW HWIO (dw), Level0
    BC_MPSG_B_L1 = 2,  // HWIO (std) or conv-grouped OIHW (dw), Level1
    BC_MPSG_B_L0 = 3,  // HWIO (std) or conv-grouped OIHW (dw), Level0
    BC_EXEC_A_L1 = 4,  // Compiled executable A, Level1
    BC_EXEC_A_L0 = 5,  // Compiled executable A, Level0
    BC_EXEC_B_L1 = 6,  // Compiled executable B, Level1
    BC_EXEC_B_L0 = 7,  // Compiled executable B, Level0
    BC_MPSCNN = 8,     // MPSCNNConvolution (f32acc)
    BC_CPU_BNNS_PURE = 9,
    BC_CPU_BNNS_E2E = 10,
    BC_CPU_IM2COL_SGEMM = 11,
} base_cand_type;

typedef struct conv_vs_state {
    conv_vs_kind kind;
    bm_conv2d_desc desc;
    int is_gpu;
    int is_f16;
    int is_dw;
    size_t elem_bytes;
    size_t in_elems, w_elems, out_elems;
    uint32_t calls;
    int corrupt;

    int cand_count;
    base_cand_type cand_types[CONV_MAX_CANDS];
    const char *cand_name[CONV_MAX_CANDS];
    int base_idx;
    int base_use_event;
    int ours_use_event;
    double base_gpu_ns;
    double ours_gpu_ns;

    // GPU objects
    id<MTLBuffer> in_buf[2];
    id<MTLBuffer> w_ohwi[2];
    id<MTLBuffer> w_a; // OIHW (std) or DW HWIO (dw)
    id<MTLBuffer> w_b; // HWIO (std) or grouped OIHW (dw)
    id<MTLBuffer> out_buf[2];
    bm_gpu_conv2d *gpu;

    // MPSGraph (2 layout graphs A and B) + 4 compiled executables
    MPSGraph *g_a, *g_b;
    MPSGraphTensor *tx_a, *tw_a, *ty_a;
    MPSGraphTensor *tx_b, *tw_b, *ty_b;
    MPSGraphTensorData *td_x, *td_wa, *td_wb, *td_y;
    NSDictionary *feeds_a, *res_a;
    NSDictionary *feeds_b, *res_b;
    MPSGraphExecutionDescriptor *exec_desc_l1, *exec_desc_l0;
    MPSGraphExecutable *ex_a1, *ex_a0, *ex_b1, *ex_b0;
    NSArray<MPSGraphTensorData *> *ex_a1_in, *ex_a0_in, *ex_b1_in, *ex_b0_in;
    NSArray<MPSGraphTensorData *> *ex_out;

    // MPSCNNConvolution
    MPSCNNConvolution *mps_cnn;
    NSArray<MPSImage *> *cnn_src;
    NSArray<MPSImage *> *cnn_dst;

    // CPU objects
    bm_cpu_conv2d *cpu;
    float *cin[2];
    float *cw[2];
    float *cout[2];
    float *cw_oihw;
    float *cw_hwio;
    float *cin_nchw;
    float *cout_nchw;
    float *im2col_buf;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    BNNSFilter bnns_conv;
#pragma clang diagnostic pop
} conv_vs_state;

static void conv_release(void *ctx)
{
    conv_vs_state *st = ctx;
    if (st == NULL) {
        return;
    }
    @autoreleasepool {
        bm_gpu_conv2d_free(st->gpu);
        bm_cpu_conv2d_free(st->cpu);
        if (st->bnns_conv != NULL) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            BNNSFilterDestroy(st->bnns_conv);
#pragma clang diagnostic pop
            st->bnns_conv = NULL;
        }
        for (int s = 0; s < 2; s++) {
            st->in_buf[s] = nil;
            st->w_ohwi[s] = nil;
            st->out_buf[s] = nil;
            free(st->cin[s]);
            free(st->cw[s]);
            free(st->cout[s]);
        }
        st->w_a = nil;
        st->w_b = nil;
        st->g_a = nil;
        st->g_b = nil;
        st->tx_a = nil;
        st->tw_a = nil;
        st->ty_a = nil;
        st->tx_b = nil;
        st->tw_b = nil;
        st->ty_b = nil;
        st->td_x = nil;
        st->td_wa = nil;
        st->td_wb = nil;
        st->td_y = nil;
        st->feeds_a = nil;
        st->res_a = nil;
        st->feeds_b = nil;
        st->res_b = nil;
        st->exec_desc_l1 = nil;
        st->exec_desc_l0 = nil;
        st->ex_a1 = nil;
        st->ex_a0 = nil;
        st->ex_b1 = nil;
        st->ex_b0 = nil;
        st->ex_a1_in = nil;
        st->ex_a0_in = nil;
        st->ex_b1_in = nil;
        st->ex_b0_in = nil;
        st->ex_out = nil;
        st->mps_cnn = nil;
        st->cnn_src = nil;
        st->cnn_dst = nil;
        free(st->cw_oihw);
        free(st->cw_hwio);
        free(st->cin_nchw);
        free(st->cout_nchw);
        free(st->im2col_buf);
        free(st);
    }
}

// ---------------------------------------------------------------------------
// GPU Wait & Runners
// ---------------------------------------------------------------------------

static bm_status wait_cb(id<MTLCommandBuffer> cb, int use_event,
                         double *gpu_ns_out)
{
    if (use_event && gpu_ns_out == NULL) {
        uint64_t val = ++conv_sig;
        [cb encodeSignalEvent:conv_ev value:val];
        [cb commit];
        uint64_t deadline = bm_cpu_now_ns() + CONV_SPIN_TIMEOUT_NS;
        while (conv_ev.signaledValue < val) {
            if (bm_cpu_now_ns() > deadline) {
                [conv_ev waitUntilSignaledValue:val timeoutMS:1000];
                if (conv_ev.signaledValue < val) {
                    return BM_ERR_GPU;
                }
                break;
            }
            __asm__ volatile("yield");
        }
        return BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return BM_ERR_GPU;
    }
    if (gpu_ns_out != NULL) {
        CFTimeInterval s = cb.GPUStartTime;
        CFTimeInterval e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
    }
    return BM_OK;
}

static bm_status run_gpu_base_once(const conv_vs_state *st, base_cand_type ct,
                                   int use_event, double *gpu_ns_out)
{
    @autoreleasepool {
        if (ct == BC_MPSCNN) {
            if (st->mps_cnn == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            id<MTLCommandBuffer> cb = [conv_q commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            if (st->desc.n == 1u) {
                [st->mps_cnn encodeToCommandBuffer:cb
                                       sourceImage:st->cnn_src[0]
                                  destinationImage:st->cnn_dst[0]];
            } else {
                [st->mps_cnn encodeBatchToCommandBuffer:cb
                                           sourceImages:st->cnn_src
                                      destinationImages:st->cnn_dst];
            }
            return wait_cb(cb, use_event, gpu_ns_out);
        }

        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:conv_q];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        switch (ct) {
        case BC_MPSG_A_L1:
            [st->g_a encodeToCommandBuffer:mcb
                                     feeds:st->feeds_a
                          targetOperations:nil
                         resultsDictionary:st->res_a
                       executionDescriptor:st->exec_desc_l1];
            break;
        case BC_MPSG_A_L0:
            [st->g_a encodeToCommandBuffer:mcb
                                     feeds:st->feeds_a
                          targetOperations:nil
                         resultsDictionary:st->res_a
                       executionDescriptor:st->exec_desc_l0];
            break;
        case BC_MPSG_B_L1:
            [st->g_b encodeToCommandBuffer:mcb
                                     feeds:st->feeds_b
                          targetOperations:nil
                         resultsDictionary:st->res_b
                       executionDescriptor:st->exec_desc_l1];
            break;
        case BC_MPSG_B_L0:
            [st->g_b encodeToCommandBuffer:mcb
                                     feeds:st->feeds_b
                          targetOperations:nil
                         resultsDictionary:st->res_b
                       executionDescriptor:st->exec_desc_l0];
            break;
        case BC_EXEC_A_L1:
            if (st->ex_a1 == nil) return BM_ERR_UNSUPPORTED;
            [st->ex_a1 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_a1_in
                                resultsArray:st->ex_out
                         executionDescriptor:nil];
            break;
        case BC_EXEC_A_L0:
            if (st->ex_a0 == nil) return BM_ERR_UNSUPPORTED;
            [st->ex_a0 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_a0_in
                                resultsArray:st->ex_out
                         executionDescriptor:nil];
            break;
        case BC_EXEC_B_L1:
            if (st->ex_b1 == nil) return BM_ERR_UNSUPPORTED;
            [st->ex_b1 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_b1_in
                                resultsArray:st->ex_out
                         executionDescriptor:nil];
            break;
        case BC_EXEC_B_L0:
            if (st->ex_b0 == nil) return BM_ERR_UNSUPPORTED;
            [st->ex_b0 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_b0_in
                                resultsArray:st->ex_out
                         executionDescriptor:nil];
            break;
        default:
            return BM_ERR_ARG;
        }
        return wait_cb(mcb, use_event, gpu_ns_out);
    }
}

static void readback_cnn_to_base_out(const conv_vs_state *st)
{
    size_t img_bytes =
        (size_t)st->desc.hi * st->desc.wi * st->desc.ci * st->elem_bytes;
    uint8_t *dst = st->out_buf[VS_BASE].contents;
    for (uint32_t n = 0u; n < st->desc.n; n++) {
        [st->cnn_dst[n] readBytes:dst + (size_t)n * img_bytes
                       dataLayout:MPSDataLayoutHeightxWidthxFeatureChannels
                       imageIndex:0];
    }
}

static bm_status run_gpu_ours_once(const conv_vs_state *st, int use_event,
                                   double *gpu_ns_out)
{
    if (st->kind == CONV_VS_HETERO_F16) {
        return bm_gpu_conv2d_run(
            st->gpu, (__bridge void *)st->in_buf[VS_OURS],
            (__bridge void *)st->w_ohwi[VS_OURS], NULL,
            (__bridge void *)st->out_buf[VS_OURS], BM_CONV2D_HETERO,
            gpu_ns_out);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [conv_q commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status s = bm_gpu_conv2d_encode(
            st->gpu, (__bridge void *)cb, (__bridge void *)st->in_buf[VS_OURS],
            0u, (__bridge void *)st->w_ohwi[VS_OURS], 0u, NULL, 0u,
            (__bridge void *)st->out_buf[VS_OURS], 0u);
        if (s != BM_OK) {
            return s;
        }
        return wait_cb(cb, use_event, gpu_ns_out);
    }
}

static bm_status trial_gpu_base(const conv_vs_state *st, base_cand_type ct,
                                int use_event, double *wall_med,
                                double *gpu_med)
{
    uint64_t wt = 0ull;
    for (int w = 0; w < 3 || wt < CONV_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_gpu_base_once(st, ct, use_event, NULL);
        if (s != BM_OK) {
            return s;
        }
        wt += bm_cpu_now_ns() - t0;
        if (w >= 40) {
            break;
        }
    }
    double ws[CONV_TRIAL_SAMPLES], gs[CONV_TRIAL_SAMPLES];
    for (int i = 0; i < CONV_TRIAL_SAMPLES; i++) {
        double g = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s =
            run_gpu_base_once(st, ct, use_event, gpu_med ? &g : NULL);
        if (s != BM_OK) {
            return s;
        }
        ws[i] = (double)(bm_cpu_now_ns() - t0);
        gs[i] = g;
    }
    qsort(ws, CONV_TRIAL_SAMPLES, sizeof(double), cmp_double);
    *wall_med = ws[CONV_TRIAL_SAMPLES / 2];
    if (gpu_med) {
        qsort(gs, CONV_TRIAL_SAMPLES, sizeof(double), cmp_double);
        *gpu_med = gs[CONV_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_gpu_ours(const conv_vs_state *st, int use_event,
                                double *wall_med, double *gpu_med)
{
    uint64_t wt = 0ull;
    int min_w = (st->kind == CONV_VS_HETERO_F16) ? 6 : 3;
    for (int w = 0; w < min_w || wt < CONV_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_gpu_ours_once(st, use_event, NULL);
        if (s != BM_OK) {
            return s;
        }
        wt += bm_cpu_now_ns() - t0;
        if (w >= 40) {
            break;
        }
    }
    double ws[CONV_TRIAL_SAMPLES], gs[CONV_TRIAL_SAMPLES];
    for (int i = 0; i < CONV_TRIAL_SAMPLES; i++) {
        double g = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_gpu_ours_once(st, use_event, gpu_med ? &g : NULL);
        if (s != BM_OK) {
            return s;
        }
        ws[i] = (double)(bm_cpu_now_ns() - t0);
        gs[i] = g;
    }
    qsort(ws, CONV_TRIAL_SAMPLES, sizeof(double), cmp_double);
    *wall_med = ws[CONV_TRIAL_SAMPLES / 2];
    if (gpu_med) {
        qsort(gs, CONV_TRIAL_SAMPLES, sizeof(double), cmp_double);
        *gpu_med = gs[CONV_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// CPU Runners
// ---------------------------------------------------------------------------

static bm_status run_cpu_once(const conv_vs_state *st, int side,
                              base_cand_type ct)
{
    if (side == VS_OURS) {
        return bm_cpu_conv2d_run(st->cpu, st->cin[VS_OURS], NULL, NULL,
                                 st->cout[VS_OURS]);
    }
    const bm_conv2d_desc *d = &st->desc;
    uint32_t n = d->n, h = d->hi, w = d->wi, c = d->ci;
    if (ct == BC_CPU_BNNS_PURE) {
        if (st->bnns_conv == NULL) {
            return BM_ERR_UNSUPPORTED;
        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        int rc = BNNSFilterApplyBatch(st->bnns_conv, n, st->cin_nchw,
                                      (size_t)c * h * w, st->cout_nchw,
                                      (size_t)c * h * w);
#pragma clang diagnostic pop
        return rc == 0 ? BM_OK : BM_ERR_ARG;
    }
    if (ct == BC_CPU_BNNS_E2E) {
        if (st->bnns_conv == NULL) {
            return BM_ERR_UNSUPPORTED;
        }
        nhwc_to_nchw_f32(st->cin[VS_BASE], st->cin_nchw, n, h, w, c);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        int rc = BNNSFilterApplyBatch(st->bnns_conv, n, st->cin_nchw,
                                      (size_t)c * h * w, st->cout_nchw,
                                      (size_t)c * h * w);
#pragma clang diagnostic pop
        if (rc != 0) {
            return BM_ERR_ARG;
        }
        nchw_to_nhwc_f32(st->cout_nchw, st->cout[VS_BASE], n, h, w, c);
        return BM_OK;
    }
    // BC_CPU_IM2COL_SGEMM: parallel im2col + Accelerate cblas_sgemm
    size_t m = (size_t)n * h * w;
    size_t kk = (size_t)9u * c;
    const float *in_p = st->cin[VS_BASE];
    float *col_p = st->im2col_buf;
    dispatch_apply((size_t)n * h,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t nh) {
                       uint32_t ni = (uint32_t)(nh / h);
                       uint32_t yo = (uint32_t)(nh - (size_t)ni * h);
                       for (uint32_t xo = 0u; xo < w; xo++) {
                           float *dst = col_p + (((size_t)ni * h + yo) * w + xo) * kk;
                           size_t off = 0u;
                           for (int ky = -1; ky <= 1; ky++) {
                               int iy = (int)yo + ky;
                               for (int kx = -1; kx <= 1; kx++) {
                                   int ix = (int)xo + kx;
                                   if (iy >= 0 && iy < (int)h && ix >= 0 &&
                                       ix < (int)w) {
                                       memcpy(dst + off,
                                              in_p + (((size_t)ni * h +
                                                       (size_t)iy) *
                                                          w +
                                                      (size_t)ix) *
                                                         c,
                                              c * sizeof(float));
                                   } else {
                                       memset(dst + off, 0, c * sizeof(float));
                                   }
                                   off += c;
                               }
                           }
                       }
                   });
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)c,
                (int)kk, 1.0f, col_p, (int)kk, st->cw_hwio, (int)c, 0.0f,
                st->cout[VS_BASE], (int)c);
    return BM_OK;
}

static bm_status trial_cpu_base(const conv_vs_state *st, base_cand_type ct,
                                double *med_ns)
{
    uint64_t wt = 0ull;
    for (int w = 0; w < 2 || wt < CONV_CPU_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_cpu_once(st, VS_BASE, ct);
        if (s != BM_OK) {
            return s;
        }
        wt += bm_cpu_now_ns() - t0;
        if (w >= 32) {
            break;
        }
    }
    double ts[CONV_CPU_TRIAL_SAMPLES];
    for (int i = 0; i < CONV_CPU_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < st->calls; c++) {
            bm_status s = run_cpu_once(st, VS_BASE, ct);
            if (s != BM_OK) {
                return s;
            }
        }
        ts[i] = (double)(bm_cpu_now_ns() - t0) / (double)st->calls;
    }
    qsort(ts, CONV_CPU_TRIAL_SAMPLES, sizeof(double), cmp_double);
    *med_ns = ts[CONV_CPU_TRIAL_SAMPLES / 2];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Unified Sample Callback
// ---------------------------------------------------------------------------

static bm_status conv_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    const conv_vs_state *st = ctx;
    uint64_t t0 = bm_cpu_now_ns();
    if (st->is_gpu) {
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status s;
            if (side == VS_OURS) {
                s = run_gpu_ours_once(st, st->ours_use_event, NULL);
            } else {
                s = run_gpu_base_once(st, st->cand_types[st->base_idx],
                                      st->base_use_event, NULL);
            }
            if (s != BM_OK) {
                return s;
            }
        }
    } else {
        base_cand_type ct = st->cand_types[st->base_idx];
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status s = run_cpu_once(st, side, ct);
            if (s != BM_OK) {
                return s;
            }
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph + MPSGraphExecutable Builders
// ---------------------------------------------------------------------------

static MPSGraphExecutable *
compile_exec(MPSGraph *g, MPSGraphDevice *gdev,
             NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *feeds,
             NSArray<MPSGraphTensor *> *targets,
             MPSGraphOptimization opt_level)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;
    return [g compileWithDevice:gdev
                          feeds:feeds
                  targetTensors:targets
               targetOperations:nil
          compilationDescriptor:cd];
}

static NSArray<MPSGraphTensorData *> *
ordered_inputs(MPSGraphExecutable *ex, MPSGraphTensor *tx,
               MPSGraphTensorData *dx, MPSGraphTensorData *dw)
{
    if (ex == nil || ex.feedTensors.count < 2) {
        return nil;
    }
    return (ex.feedTensors[0] == tx) ? @[dx, dw] : @[dw, dx];
}

static bm_status build_apple_gpu_baselines(conv_vs_state *st, char *message,
                                           size_t message_size)
{
    const bm_conv2d_desc *d = &st->desc;
    uint32_t n = d->n, h = d->hi, c = d->ci, k = d->kh, pad = d->ph;
    MPSDataType mdt = st->is_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    NSArray<NSNumber *> *in_sh = @[@(n), @(h), @(h), @(c)];
    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:conv_dev];

    st->exec_desc_l1 = [MPSGraphExecutionDescriptor new];
    MPSGraphCompilationDescriptor *cd1 = [MPSGraphCompilationDescriptor new];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    st->exec_desc_l1.compilationDescriptor = cd1;

    st->exec_desc_l0 = [MPSGraphExecutionDescriptor new];
    MPSGraphCompilationDescriptor *cd0 = [MPSGraphCompilationDescriptor new];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->exec_desc_l0.compilationDescriptor = cd0;

    st->td_x = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in_buf[VS_BASE]
                                                       shape:in_sh
                                                    dataType:mdt];
    st->td_y = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE]
                                                       shape:in_sh
                                                    dataType:mdt];
    st->ex_out = @[st->td_y];

    NSArray<NSNumber *> *wa_sh = nil;
    NSArray<NSNumber *> *wb_sh = nil;

    if (!st->is_dw) {
        // Graph A: OIHW [C, C, 3, 3]
        wa_sh = @[@(c), @(c), @(k), @(k)];
        st->g_a = [MPSGraph new];
        st->tx_a = [st->g_a placeholderWithShape:in_sh dataType:mdt name:@"x"];
        st->tw_a = [st->g_a placeholderWithShape:wa_sh dataType:mdt name:@"w"];
        MPSGraphConvolution2DOpDescriptor *da = [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1
                    dilationRateInY:1 groups:1 paddingLeft:pad paddingRight:pad
                         paddingTop:pad paddingBottom:pad
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                      weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        st->ty_a = [st->g_a convolution2DWithSourceTensor:st->tx_a
                                            weightsTensor:st->tw_a
                                               descriptor:da
                                                     name:@"y"];

        // Graph B: HWIO [3, 3, C, C]
        wb_sh = @[@(k), @(k), @(c), @(c)];
        st->g_b = [MPSGraph new];
        st->tx_b = [st->g_b placeholderWithShape:in_sh dataType:mdt name:@"x"];
        st->tw_b = [st->g_b placeholderWithShape:wb_sh dataType:mdt name:@"w"];
        MPSGraphConvolution2DOpDescriptor *db = [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1
                    dilationRateInY:1 groups:1 paddingLeft:pad paddingRight:pad
                         paddingTop:pad paddingBottom:pad
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                      weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
        st->ty_b = [st->g_b convolution2DWithSourceTensor:st->tx_b
                                            weightsTensor:st->tw_b
                                               descriptor:db
                                                     name:@"y"];
    } else {
        // Graph A: depthwiseConvolution2D HWIO [7, 7, C, 1]
        wa_sh = @[@(k), @(k), @(c), @(1)];
        st->g_a = [MPSGraph new];
        st->tx_a = [st->g_a placeholderWithShape:in_sh dataType:mdt name:@"x"];
        st->tw_a = [st->g_a placeholderWithShape:wa_sh dataType:mdt name:@"w"];
        MPSGraphDepthwiseConvolution2DOpDescriptor *da =
            [MPSGraphDepthwiseConvolution2DOpDescriptor
                descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1
                        dilationRateInY:1 paddingLeft:pad paddingRight:pad
                             paddingTop:pad paddingBottom:pad
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                          weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
        st->ty_a = [st->g_a depthwiseConvolution2DWithSourceTensor:st->tx_a
                                                     weightsTensor:st->tw_a
                                                        descriptor:da
                                                              name:@"y"];

        // Graph B: grouped convolution2D groups=C OIHW [C, 1, 7, 7]
        wb_sh = @[@(c), @(1), @(k), @(k)];
        st->g_b = [MPSGraph new];
        st->tx_b = [st->g_b placeholderWithShape:in_sh dataType:mdt name:@"x"];
        st->tw_b = [st->g_b placeholderWithShape:wb_sh dataType:mdt name:@"w"];
        MPSGraphConvolution2DOpDescriptor *db = [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1
                    dilationRateInY:1 groups:c paddingLeft:pad paddingRight:pad
                         paddingTop:pad paddingBottom:pad
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                      weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        st->ty_b = [st->g_b convolution2DWithSourceTensor:st->tx_b
                                            weightsTensor:st->tw_b
                                               descriptor:db
                                                     name:@"y"];
    }

    st->td_wa = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->w_a
                                                        shape:wa_sh
                                                     dataType:mdt];
    st->td_wb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->w_b
                                                        shape:wb_sh
                                                     dataType:mdt];
    st->feeds_a = @{st->tx_a : st->td_x, st->tw_a : st->td_wa};
    st->res_a = @{st->ty_a : st->td_y};
    st->feeds_b = @{st->tx_b : st->td_x, st->tw_b : st->td_wb};
    st->res_b = @{st->ty_b : st->td_y};

    MPSGraphShapedType *st_in =
        [[MPSGraphShapedType alloc] initWithShape:in_sh dataType:mdt];
    MPSGraphShapedType *st_wa =
        [[MPSGraphShapedType alloc] initWithShape:wa_sh dataType:mdt];
    MPSGraphShapedType *st_wb =
        [[MPSGraphShapedType alloc] initWithShape:wb_sh dataType:mdt];
    NSDictionary *cfa = @{st->tx_a : st_in, st->tw_a : st_wa};
    NSDictionary *cfb = @{st->tx_b : st_in, st->tw_b : st_wb};

    st->ex_a1 = compile_exec(st->g_a, gdev, cfa, @[st->ty_a],
                             MPSGraphOptimizationLevel1);
    st->ex_a0 = compile_exec(st->g_a, gdev, cfa, @[st->ty_a],
                             MPSGraphOptimizationLevel0);
    st->ex_b1 = compile_exec(st->g_b, gdev, cfb, @[st->ty_b],
                             MPSGraphOptimizationLevel1);
    st->ex_b0 = compile_exec(st->g_b, gdev, cfb, @[st->ty_b],
                             MPSGraphOptimizationLevel0);
    st->ex_a1_in = ordered_inputs(st->ex_a1, st->tx_a, st->td_x, st->td_wa);
    st->ex_a0_in = ordered_inputs(st->ex_a0, st->tx_a, st->td_x, st->td_wa);
    st->ex_b1_in = ordered_inputs(st->ex_b1, st->tx_b, st->td_x, st->td_wb);
    st->ex_b0_in = ordered_inputs(st->ex_b0, st->tx_b, st->td_x, st->td_wb);

    // MPSCNNConvolution (with float32 accumulator precision option)
    MPSCNNConvolutionDescriptor *cd = nil;
    if (!st->is_dw) {
        cd = [MPSCNNConvolutionDescriptor
            cnnConvolutionDescriptorWithKernelWidth:k
                                       kernelHeight:k
                               inputFeatureChannels:c
                              outputFeatureChannels:c];
        cd.groups = 1;
    } else {
        cd = [MPSCNNDepthWiseConvolutionDescriptor
            cnnConvolutionDescriptorWithKernelWidth:k
                                       kernelHeight:k
                               inputFeatureChannels:c
                              outputFeatureChannels:c];
    }
    cd.strideInPixelsX = 1;
    cd.strideInPixelsY = 1;
    BmConvDataSource *ds = [BmConvDataSource new];
    ds.dt = mdt;
    ds.desc = cd;
    ds.wptr = st->w_ohwi[VS_BASE].contents;
    st->mps_cnn = [[MPSCNNConvolution alloc] initWithDevice:conv_dev
                                                    weights:ds];
    if (st->mps_cnn != nil) {
        st->mps_cnn.edgeMode = MPSImageEdgeModeZero;
        st->mps_cnn.padding = [MPSNNDefaultPadding
            paddingWithMethod:MPSNNPaddingMethodAddRemainderToTopLeft |
                              MPSNNPaddingMethodAlignCentered |
                              MPSNNPaddingMethodSizeSame];
        st->mps_cnn.accumulatorPrecisionOption =
            MPSNNConvolutionAccumulatorPrecisionOptionFloat;
        MPSImageDescriptor *idesc = [MPSImageDescriptor
            imageDescriptorWithChannelFormat:
                st->is_f16 ? MPSImageFeatureChannelFormatFloat16
                           : MPSImageFeatureChannelFormatFloat32
                                       width:h
                                      height:h
                             featureChannels:c
                              numberOfImages:1
                                       usage:MTLTextureUsageShaderRead |
                                             MTLTextureUsageShaderWrite];
        NSMutableArray<MPSImage *> *sarr = [NSMutableArray arrayWithCapacity:n];
        NSMutableArray<MPSImage *> *darr = [NSMutableArray arrayWithCapacity:n];
        size_t img_b = (size_t)h * h * c * st->elem_bytes;
        for (uint32_t ni = 0u; ni < n; ni++) {
            MPSImage *si = [[MPSImage alloc] initWithDevice:conv_dev
                                            imageDescriptor:idesc];
            [si writeBytes:(const uint8_t *)st->in_buf[VS_BASE].contents +
                           (size_t)ni * img_b
                dataLayout:MPSDataLayoutHeightxWidthxFeatureChannels
                imageIndex:0];
            MPSImage *di = [[MPSImage alloc] initWithDevice:conv_dev
                                            imageDescriptor:idesc];
            [sarr addObject:si];
            [darr addObject:di];
        }
        st->cnn_src = sarr;
        st->cnn_dst = darr;
    }

    if (!st->is_dw) {
        st->cand_count = 9;
        base_cand_type types[9] = {
            BC_MPSG_A_L1, BC_MPSG_A_L0, BC_MPSG_B_L1, BC_MPSG_B_L0,
            BC_EXEC_A_L1, BC_EXEC_A_L0, BC_EXEC_B_L1, BC_EXEC_B_L0,
            BC_MPSCNN,
        };
        const char *names[9] = {
            "mpsg.o1", "mpsg.o0", "mpsg.h1", "mpsg.h0", "mpsg.ox1",
            "mpsg.ox0", "mpsg.hx1", "mpsg.hx0", "mpscnn",
        };
        for (int i = 0; i < 9; i++) {
            st->cand_types[i] = types[i];
            st->cand_name[i] = names[i];
        }
    } else {
        st->cand_count = 7;
        base_cand_type types[7] = {
            BC_MPSG_A_L1, BC_MPSG_A_L0, BC_EXEC_A_L1, BC_EXEC_A_L0,
            BC_EXEC_B_L1, BC_EXEC_B_L0, BC_MPSCNN,
        };
        const char *names[7] = {
            "mpsg.dw1", "mpsg.dw0", "mpsg.dwx1", "mpsg.dwx0",
            "mpsg.cgx1", "mpsg.cgx0", "mpscnn.dw",
        };
        for (int i = 0; i < 7; i++) {
            st->cand_types[i] = types[i];
            st->cand_name[i] = names[i];
        }
    }
    (void)message;
    (void)message_size;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Entry: vs_conv2d_prepare
// ---------------------------------------------------------------------------

bm_status vs_conv2d_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        snprintf(message, message_size, "null request or pair");
        return BM_ERR_ARG;
    }
    conv_vs_kind kind;
    if (strcmp(request->name, "gpu.conv2d.f16") == 0) {
        kind = CONV_VS_GPU_F16;
    } else if (strcmp(request->name, "gpu.conv2d.f32") == 0) {
        kind = CONV_VS_GPU_F32;
    } else if (strcmp(request->name, "gpu.dwconv2d.f16") == 0) {
        kind = CONV_VS_GPU_DW_F16;
    } else if (strcmp(request->name, "cpu.conv2d.f32") == 0) {
        kind = CONV_VS_CPU_F32;
    } else if (strcmp(request->name, "conv2d.hetero.f16") == 0) {
        kind = CONV_VS_HETERO_F16;
    } else {
        snprintf(message, message_size, "unknown conv2d vs case: %s",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != 3 || request->dims[0] == 0u ||
        request->dims[1] == 0u || request->dims[2] == 0u ||
        request->dims[0] > UINT32_MAX || request->dims[1] > UINT32_MAX ||
        request->dims[2] > UINT32_MAX) {
        snprintf(message, message_size, "%s expects size NxHxC", request->name);
        return BM_ERR_ARG;
    }

    uint32_t n = (uint32_t)request->dims[0];
    uint32_t h = (uint32_t)request->dims[1];
    uint32_t c = (uint32_t)request->dims[2];
    int is_dw = (kind == CONV_VS_GPU_DW_F16);
    int is_f16 = (kind == CONV_VS_GPU_F16 || kind == CONV_VS_GPU_DW_F16 ||
                  kind == CONV_VS_HETERO_F16);
    int is_gpu = (kind != CONV_VS_CPU_F32);
    uint32_t k = is_dw ? 7u : 3u;
    uint32_t pad = is_dw ? 3u : 1u;
    uint32_t groups = is_dw ? c : 1u;

    bm_conv2d_desc desc = {
        .n = n, .hi = h, .wi = h, .ci = c, .co = c,
        .kh = k, .kw = k, .sh = 1u, .sw = 1u, .ph = pad, .pw = pad,
        .dh = 1u, .dw = 1u, .groups = groups,
        .dtype = is_f16 ? BM_CONV2D_F16 : BM_CONV2D_F32,
        .act = BM_CONV2D_ACT_NONE,
        .has_bias = 0,
    };
    uint32_t ho = 0u, wo = 0u;
    bm_status status = bm_conv2d_desc_check(&desc, &ho, &wo);
    if (status != BM_OK) {
        snprintf(message, message_size, "%s: invalid shape %ux%ux%u",
                 request->name, n, h, c);
        return status;
    }

    if (is_gpu) {
        status = open_metal(message, message_size);
        if (status != BM_OK) {
            return status;
        }
    }

    @autoreleasepool {
        conv_vs_state *st = calloc(1u, sizeof *st);
        if (st == NULL) {
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->desc = desc;
        st->is_gpu = is_gpu;
        st->is_f16 = is_f16;
        st->is_dw = is_dw;
        st->elem_bytes = is_f16 ? 2u : 4u;
        st->in_elems = (size_t)n * h * h * c;
        st->w_elems = (size_t)c * k * k * (c / groups);
        st->out_elems = st->in_elems;
        st->corrupt = request->corrupt;

        size_t in_bytes = st->in_elems * st->elem_bytes;
        size_t w_bytes = st->w_elems * st->elem_bytes;
        size_t out_bytes = st->out_elems * st->elem_bytes;
        size_t k_dot = (size_t)k * k * (c / groups);

        double *ref = malloc(st->out_elems * sizeof(double));
        double *abss = malloc(st->out_elems * sizeof(double));
        if (!ref || !abss) {
            free(ref);
            free(abss);
            conv_release(st);
            return BM_ERR_MEMORY;
        }

        if (is_gpu) {
            for (int s = 0; s < 2; s++) {
                st->in_buf[s] =
                    [conv_dev newBufferWithLength:in_bytes
                                          options:MTLResourceStorageModeShared];
                st->w_ohwi[s] =
                    [conv_dev newBufferWithLength:w_bytes
                                          options:MTLResourceStorageModeShared];
                st->out_buf[s] =
                    [conv_dev newBufferWithLength:out_bytes
                                          options:MTLResourceStorageModeShared];
                if (!st->in_buf[s] || !st->w_ohwi[s] || !st->out_buf[s]) {
                    free(ref);
                    free(abss);
                    conv_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            st->w_a = [conv_dev newBufferWithLength:w_bytes
                                            options:MTLResourceStorageModeShared];
            st->w_b = [conv_dev newBufferWithLength:w_bytes
                                            options:MTLResourceStorageModeShared];
            if (!st->w_a || !st->w_b) {
                free(ref);
                free(abss);
                conv_release(st);
                return BM_ERR_MEMORY;
            }

            uint32_t seed = 0x8700u ^ (n * 17u) ^ (h * 31u) ^ (c * 131u);
            fill_tensor(st->in_buf[VS_OURS].contents, is_f16, st->in_elems,
                        seed, 1.0f);
            fill_tensor(st->w_ohwi[VS_OURS].contents, is_f16, st->w_elems,
                        seed ^ 0x55aau, 0.25f);
            memcpy(st->in_buf[VS_BASE].contents, st->in_buf[VS_OURS].contents,
                   in_bytes);
            memcpy(st->w_ohwi[VS_BASE].contents, st->w_ohwi[VS_OURS].contents,
                   w_bytes);

            if (!is_dw) {
                transpose_ohwi_to_oihw(st->w_ohwi[VS_BASE].contents,
                                       st->w_a.contents, c, k, c, is_f16);
                transpose_ohwi_to_hwio(st->w_ohwi[VS_BASE].contents,
                                       st->w_b.contents, c, k, c, is_f16);
            } else {
                transpose_dw_ohwi_to_hwio(st->w_ohwi[VS_BASE].contents,
                                          st->w_a.contents, c, k, is_f16);
                // Grouped OIHW [C, 1, K, K] is byte-identical to OHWI [C, K, K, 1]
                memcpy(st->w_b.contents, st->w_ohwi[VS_BASE].contents, w_bytes);
            }

            status = build_double_ref(&desc, st->in_buf[VS_OURS].contents,
                                      st->w_ohwi[VS_OURS].contents, ref, abss);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }

            // Prepare ours
            status = bm_gpu_conv2d_create(
                (__bridge void *)conv_dev, (__bridge void *)conv_q, &desc,
                &st->gpu, message, message_size);
            if (status == BM_OK) {
                bm_conv2d_mode pmode = (kind == CONV_VS_HETERO_F16)
                                           ? BM_CONV2D_HETERO
                                           : BM_CONV2D_GPU;
                status = bm_gpu_conv2d_prepare(
                    st->gpu, pmode, (__bridge void *)st->w_ohwi[VS_OURS], 0u,
                    message, message_size);
            }
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }

            // Build all Apple GPU baselines
            status = build_apple_gpu_baselines(st, message, message_size);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }

            // Race every Apple baseline (disqualifying any that fail acc_f32!)
            int best = -1;
            double best_ns = INFINITY;
            double best_gpu_ns = 0.0;
            size_t used = 0u;
            pair->trials[0] = '\0';

            for (int ci = 0; ci < st->cand_count; ci++) {
                base_cand_type ct = st->cand_types[ci];
                memset(st->out_buf[VS_BASE].contents, 0, out_bytes);
                bm_status cs = run_gpu_base_once(st, ct, 0, NULL);
                int cpass = 0;
                char ctxt[160] = "";
                if (cs == BM_OK) {
                    if (ct == BC_MPSCNN) {
                        readback_cnn_to_base_out(st);
                    }
                    check_acc_f32(st->out_buf[VS_BASE].contents, is_f16,
                                  st->out_elems, k_dot, ref, abss, 0.0, &cpass,
                                  ctxt, sizeof ctxt);
                }
                double wns = INFINITY, gns = 0.0;
                if (cs == BM_OK && cpass) {
                    cs = trial_gpu_base(st, ct, 0, &wns, &gns);
                    if (cs != BM_OK) {
                        wns = INFINITY;
                    }
                }
                if (used < sizeof pair->trials) {
                    int wr = snprintf(pair->trials + used,
                                      sizeof pair->trials - used, "%s%s=%.3g",
                                      ci == 0 ? "" : " ", st->cand_name[ci],
                                      wns);
                    if (wr > 0) {
                        used += (size_t)wr;
                    }
                }
                if (cs == BM_OK && cpass && wns < best_ns) {
                    best = ci;
                    best_ns = wns;
                    best_gpu_ns = gns;
                }
            }
            if (best < 0) {
                free(ref);
                free(abss);
                conv_release(st);
                snprintf(message, message_size,
                         "%s: no Apple baseline passed strict acc_f32",
                         request->name);
                return BM_ERR_GPU;
            }
            st->base_idx = best;
            st->base_gpu_ns = best_gpu_ns;

            // Symmetric MTLSharedEvent (.ev) spin-wait trial on winning Apple baseline
            double base_ev_ns = INFINITY;
            status = trial_gpu_base(st, st->cand_types[best], 1, &base_ev_ns,
                                    NULL);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }
            if (used < sizeof pair->trials) {
                int wr = snprintf(pair->trials + used,
                                  sizeof pair->trials - used, " %s.ev=%.3g",
                                  st->cand_name[best], base_ev_ns);
                if (wr > 0) {
                    used += (size_t)wr;
                }
            }
            st->base_use_event = (base_ev_ns < best_ns) ? 1 : 0;

            // Final verified check run of winning Apple baseline
            memset(st->out_buf[VS_BASE].contents, 0, out_bytes);
            status = run_gpu_base_once(st, st->cand_types[best],
                                       st->base_use_event, NULL);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }
            if (st->cand_types[best] == BC_MPSCNN) {
                readback_cnn_to_base_out(st);
            }
            check_acc_f32(st->out_buf[VS_BASE].contents, is_f16, st->out_elems,
                          k_dot, ref, abss, st->base_gpu_ns,
                          &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                          sizeof pair->check[VS_BASE]);

            // Trial ours: waitUntilCompleted vs MTLSharedEvent spin-wait
            double ow_wait = INFINITY, ow_ev = INFINITY;
            status = trial_gpu_ours(st, 0, &ow_wait, &st->ours_gpu_ns);
            if (status == BM_OK && kind != CONV_VS_HETERO_F16) {
                status = trial_gpu_ours(st, 1, &ow_ev, NULL);
            }
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }
            st->ours_use_event =
                (kind == CONV_VS_HETERO_F16) ? 1 : ((ow_ev < ow_wait) ? 1 : 0);

            memset(st->out_buf[VS_OURS].contents, 0, out_bytes);
            status = run_gpu_ours_once(st, st->ours_use_event, NULL);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }
            check_acc_f32(st->out_buf[VS_OURS].contents, is_f16, st->out_elems,
                          k_dot, ref, abss, st->ours_gpu_ns,
                          &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                          sizeof pair->check[VS_OURS]);

            if (st->corrupt == VS_OURS || st->corrupt == VS_BASE) {
                int s = st->corrupt;
                if (is_f16) {
                    ((uint16_t *)st->out_buf[s].contents)[0] = 0x7e00u;
                } else {
                    ((float *)st->out_buf[s].contents)[0] = NAN;
                }
                check_acc_f32(st->out_buf[s].contents, is_f16, st->out_elems,
                              k_dot, ref, abss,
                              s == VS_OURS ? st->ours_gpu_ns : st->base_gpu_ns,
                              &pair->check_pass[s], pair->check[s],
                              sizeof pair->check[s]);
            }

            st->calls = 1u;
            pair->calls = 1u;
        } else {
            // CPU FP32 Conv2D: bm_cpu_conv2d vs BNNS (pure NCHW + e2e) & im2col+sgemm
            for (int s = 0; s < 2; s++) {
                st->cin[s] = malloc(in_bytes);
                st->cw[s] = malloc(w_bytes);
                st->cout[s] = malloc(out_bytes);
                if (!st->cin[s] || !st->cw[s] || !st->cout[s]) {
                    free(ref);
                    free(abss);
                    conv_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            st->cw_oihw = malloc(w_bytes);
            st->cw_hwio = malloc(w_bytes);
            st->cin_nchw = malloc(in_bytes);
            st->cout_nchw = malloc(out_bytes);
            st->im2col_buf = malloc((size_t)n * h * h * 9u * c * sizeof(float));
            if (!st->cw_oihw || !st->cw_hwio || !st->cin_nchw ||
                !st->cout_nchw || !st->im2col_buf) {
                free(ref);
                free(abss);
                conv_release(st);
                return BM_ERR_MEMORY;
            }

            uint32_t seed = 0x87c0u ^ (n * 17u) ^ (h * 31u) ^ (c * 131u);
            fill_tensor(st->cin[VS_OURS], 0, st->in_elems, seed, 1.0f);
            fill_tensor(st->cw[VS_OURS], 0, st->w_elems, seed ^ 0x55aau, 0.25f);
            memcpy(st->cin[VS_BASE], st->cin[VS_OURS], in_bytes);
            memcpy(st->cw[VS_BASE], st->cw[VS_OURS], w_bytes);

            transpose_ohwi_to_oihw(st->cw[VS_BASE], st->cw_oihw, c, k, c, 0);
            transpose_ohwi_to_hwio(st->cw[VS_BASE], st->cw_hwio, c, k, c, 0);
            nhwc_to_nchw_f32(st->cin[VS_BASE], st->cin_nchw, n, h, h, c);

            status = build_double_ref(&desc, st->cin[VS_OURS], st->cw[VS_OURS],
                                      ref, abss);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }

            status = bm_cpu_conv2d_create(&desc, 0u, &st->cpu);
            if (status == BM_OK) {
                status = bm_cpu_conv2d_set_weights(st->cpu, st->cw[VS_OURS],
                                                   NULL);
            }
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            BNNSLayerParametersConvolution bp = {0};
            bp.i_desc.layout = BNNSDataLayoutImageCHW;
            bp.i_desc.size[0] = h;
            bp.i_desc.size[1] = h;
            bp.i_desc.size[2] = c;
            bp.i_desc.data_type = BNNSDataTypeFloat32;
            bp.o_desc = bp.i_desc;
            bp.w_desc.layout = BNNSDataLayoutConvolutionWeightsOIHW;
            bp.w_desc.size[0] = k;
            bp.w_desc.size[1] = k;
            bp.w_desc.size[2] = c;
            bp.w_desc.size[3] = c;
            bp.w_desc.data_type = BNNSDataTypeFloat32;
            bp.w_desc.data = st->cw_oihw;
            bp.x_stride = 1;
            bp.y_stride = 1;
            bp.x_padding = pad;
            bp.y_padding = pad;
            bp.groups = 1;
            bp.activation.function = BNNSActivationFunctionIdentity;
            st->bnns_conv = BNNSFilterCreateLayerConvolution(&bp, NULL);
#pragma clang diagnostic pop

            double flops = 2.0 * (double)n * h * h * c * k * k * c;
            st->calls = flops < 1e7 ? (uint32_t)(1e7 / flops) : 1u;
            if (st->calls < 1u) {
                st->calls = 1u;
            }
            pair->calls = st->calls;

            st->cand_count = 3;
            st->cand_types[0] = BC_CPU_BNNS_PURE;
            st->cand_types[1] = BC_CPU_BNNS_E2E;
            st->cand_types[2] = BC_CPU_IM2COL_SGEMM;
            st->cand_name[0] = "bnns.chw.pure";
            st->cand_name[1] = "bnns.chw.e2e";
            st->cand_name[2] = "im2col+cblas_sgemm";

            // Check ours
            memset(st->cout[VS_OURS], 0, out_bytes);
            status = run_cpu_once(st, VS_OURS, BC_CPU_BNNS_PURE);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }
            check_acc_f32(st->cout[VS_OURS], 0, st->out_elems, k_dot, ref, abss,
                          0.0, &pair->check_pass[VS_OURS],
                          pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

            // Race CPU baselines
            int best = -1;
            double best_ns = INFINITY;
            size_t used = 0u;
            pair->trials[0] = '\0';
            for (int ci = 0; ci < st->cand_count; ci++) {
                base_cand_type ct = st->cand_types[ci];
                memset(st->cout[VS_BASE], 0, out_bytes);
                memset(st->cout_nchw, 0, out_bytes);
                bm_status cs = run_cpu_once(st, VS_BASE, ct);
                int cpass = 0;
                char ctxt[160] = "";
                if (cs == BM_OK) {
                    if (ct == BC_CPU_BNNS_PURE) {
                        nchw_to_nhwc_f32(st->cout_nchw, st->cout[VS_BASE], n, h,
                                         h, c);
                    }
                    check_acc_f32(st->cout[VS_BASE], 0, st->out_elems, k_dot,
                                  ref, abss, 0.0, &cpass, ctxt, sizeof ctxt);
                }
                double ns = INFINITY;
                if (cs == BM_OK && cpass) {
                    cs = trial_cpu_base(st, ct, &ns);
                    if (cs != BM_OK) {
                        ns = INFINITY;
                    }
                }
                if (used < sizeof pair->trials) {
                    int wr = snprintf(pair->trials + used,
                                      sizeof pair->trials - used, "%s%s=%.4g",
                                      ci == 0 ? "" : " ", st->cand_name[ci],
                                      ns);
                    if (wr > 0) {
                        used += (size_t)wr;
                    }
                }
                if (cs == BM_OK && cpass && ns < best_ns) {
                    best = ci;
                    best_ns = ns;
                }
            }
            if (best < 0) {
                free(ref);
                free(abss);
                conv_release(st);
                snprintf(message, message_size,
                         "%s: no CPU baseline passed strict acc_f32",
                         request->name);
                return BM_ERR_ARG;
            }
            st->base_idx = best;
            memset(st->cout[VS_BASE], 0, out_bytes);
            status = run_cpu_once(st, VS_BASE, st->cand_types[best]);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                conv_release(st);
                return status;
            }
            if (st->cand_types[best] == BC_CPU_BNNS_PURE) {
                nchw_to_nhwc_f32(st->cout_nchw, st->cout[VS_BASE], n, h, h, c);
            }
            check_acc_f32(st->cout[VS_BASE], 0, st->out_elems, k_dot, ref, abss,
                          0.0, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

            if (st->corrupt == VS_OURS || st->corrupt == VS_BASE) {
                int s = st->corrupt;
                st->cout[s][0] = NAN;
                check_acc_f32(st->cout[s], 0, st->out_elems, k_dot, ref, abss,
                              0.0, &pair->check_pass[s], pair->check[s],
                              sizeof pair->check[s]);
            }
        }

        free(ref);
        free(abss);

        pair->bytes = (double)(in_bytes + w_bytes + out_bytes);
        pair->flops = 2.0 * (double)n * h * h * c * k * k * (c / groups);
        pair->state = st;
        pair->sample = conv_sample;
        pair->release = conv_release;
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 st->cand_name[st->base_idx],
                 (st->is_gpu && st->base_use_event) ? ".ev" : "");
    }
    return BM_OK;
}
