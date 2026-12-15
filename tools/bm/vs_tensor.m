// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK 1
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

#include <baremetal/status.h>
#include <baremetal/tensor.h>
#include <baremetal/timing.h>

#define TENSOR_VS_TRIAL_SAMPLES 5
#define TENSOR_VS_TRIAL_WARM_NS 10000000ull
#define TENSOR_VS_SPIN_TIMEOUT_NS 20000000000ull
#define TENSOR_VS_CPU_PARTS 10u
#define TENSOR_VS_U_F32 5.9604644775390625e-8
#define TENSOR_VS_U_F64 1.1102230246251565e-16

typedef enum tensor_vs_case {
    TENSOR_VS_GPU_PERMUTE_F32 = 0,
    TENSOR_VS_GPU_BMM_F32 = 1,
    TENSOR_VS_HETERO_BMM_F32 = 2,
    TENSOR_VS_CPU_BMM_F64 = 3,
    TENSOR_VS_GPU_MTTKRP_F32 = 4,
    TENSOR_VS_HETERO_TTM_F32 = 5,
} tensor_vs_case;

typedef enum tensor_cand_kind {
    TCAND_MPSG = 0,
    TCAND_MPS_BMM = 1,
    TCAND_MPS_TTM_LOOP = 2,
    TCAND_PERM_1T = 3,
    TCAND_PERM_10C = 4,
    TCAND_PERM_10C_TILED = 5,
    TCAND_BMM_CBLAS_1T = 6,
    TCAND_BMM_CBLAS_10C = 7,
    TCAND_BMM_CBLAS_BWAY = 8,
    TCAND_BMM64_CBLAS_1T = 9,
    TCAND_BMM64_CBLAS_10C = 10,
    TCAND_BMM64_CBLAS_BWAY = 11,
    TCAND_BMM64_VDSP_10C = 12,
    TCAND_MTTKRP_ACCEL_1T = 13,
    TCAND_MTTKRP_ACCEL_10C = 14,
    TCAND_MTTKRP_ACCEL_FULL = 15,
    TCAND_TTM_CBLAS_1T = 16,
    TCAND_TTM_CBLAS_10C = 17,
    TCAND_TTM_CBLAS_BWAY = 18,
} tensor_cand_kind;

static id<MTLDevice> g_tensor_dev;
static id<MTLCommandQueue> g_tensor_queue;
static id<MTLSharedEvent> g_tensor_ev;
static uint64_t g_tensor_sig;

static bm_status open_tensor_metal(char *message, size_t message_size)
{
    if (g_tensor_dev != nil) {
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
    g_tensor_dev = dev;
    g_tensor_queue = q;
    g_tensor_ev = ev;
    return BM_OK;
}

static uint64_t tvs_splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double tvs_rng_sym(uint64_t *s)
{
    double u = (double)(tvs_splitmix64(s) >> 11) * 0x1.0p-53;
    return 2.0 * u - 1.0;
}

static int tvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double tvs_median(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), tvs_cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double tvs_shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static id<MTLBuffer> tvs_new_shared(size_t bytes)
{
    return [g_tensor_dev newBufferWithLength:bytes > 0u ? bytes : 16u
                                     options:MTLResourceStorageModeShared];
}

static void *tvs_alloc_aligned(size_t bytes)
{
    void *p = NULL;
    size_t sz = bytes > 0u ? bytes : 64u;
    if (posix_memalign(&p, 64u, sz) != 0) {
        return NULL;
    }
    return p;
}

static bm_status tvs_wait_cb(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_tensor_sig;
        [cb encodeSignalEvent:g_tensor_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_tensor_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > TENSOR_VS_SPIN_TIMEOUT_NS) {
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

static void fill_f32_parallel(float *dst, size_t n, uint64_t seed_base,
                              double scale)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
        size_t i0 = (n * part) / TENSOR_VS_CPU_PARTS;
        size_t i1 = (n * (part + 1u)) / TENSOR_VS_CPU_PARTS;
        uint64_t s = seed_base ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        for (size_t i = i0; i < i1; i++) {
            dst[i] = (float)(scale * tvs_rng_sym(&s));
        }
    });
}

static void fill_f64_parallel(double *dst, size_t n, uint64_t seed_base,
                              double scale)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
        size_t i0 = (n * part) / TENSOR_VS_CPU_PARTS;
        size_t i1 = (n * (part + 1u)) / TENSOR_VS_CPU_PARTS;
        uint64_t s = seed_base ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        for (size_t i = i0; i < i1; i++) {
            dst[i] = scale * tvs_rng_sym(&s);
        }
    });
}

@interface BMVsTensorCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) tensor_cand_kind kind;
@property(nonatomic, assign) int isCpu;
@property(nonatomic, assign) int useExec;
@property(nonatomic, assign) int useEvent;
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong) NSDictionary *feeds;
@property(nonatomic, strong) NSDictionary *results;
@property(nonatomic, strong) NSArray *execIn;
@property(nonatomic, strong) NSArray *execOut;
@property(nonatomic, strong) MPSMatrixMultiplication *mpsMm;
@property(nonatomic, strong) MPSMatrix *mpsA;
@property(nonatomic, strong) MPSMatrix *mpsB;
@property(nonatomic, strong) MPSMatrix *mpsC;
@property(nonatomic, strong) NSArray<MPSMatrix *> *mpsXs;
@property(nonatomic, strong) NSArray<MPSMatrix *> *mpsYs;
@property(nonatomic, assign) NSUInteger mpsOutRowBytes;
@property(nonatomic, strong) id<MTLBuffer> mpsOutBuf;
@end

@implementation BMVsTensorCand
@end

@interface BMVsTensorState : NSObject
@property(nonatomic, assign) tensor_vs_case which;
@property(nonatomic, assign) int isHetero;
@property(nonatomic, assign) int isCpu;
@property(nonatomic, assign) uint32_t d0;
@property(nonatomic, assign) uint32_t d1;
@property(nonatomic, assign) uint32_t d2;
@property(nonatomic, assign) uint32_t d3;

@property(nonatomic, assign) bm_gpu_tensor *eng;
@property(nonatomic, assign) bm_tensor_permute_desc pdesc;
@property(nonatomic, assign) bm_tensor_bmm_desc bdesc;
@property(nonatomic, assign) bm_tensor_ttm_desc tdesc;
@property(nonatomic, assign) bm_tensor_mttkrp_desc mdesc;

@property(nonatomic, strong) id<MTLBuffer> o_a;
@property(nonatomic, strong) id<MTLBuffer> o_b;
@property(nonatomic, strong) id<MTLBuffer> o_c;
@property(nonatomic, strong) id<MTLBuffer> o_d;

@property(nonatomic, strong) id<MTLBuffer> b_a;
@property(nonatomic, strong) id<MTLBuffer> b_b;
@property(nonatomic, strong) id<MTLBuffer> b_c;
@property(nonatomic, strong) id<MTLBuffer> b_d;

@property(nonatomic, strong) id<MTLBuffer> b_a_pad;
@property(nonatomic, strong) id<MTLBuffer> b_b_pad;
@property(nonatomic, strong) id<MTLBuffer> b_c_pad;

@property(nonatomic, assign) double *o_ad;
@property(nonatomic, assign) double *o_bd;
@property(nonatomic, assign) double *o_cd;
@property(nonatomic, assign) double *b_ad;
@property(nonatomic, assign) double *b_bd;
@property(nonatomic, assign) double *b_cd;

@property(nonatomic, assign) float *mttkrp_slab_ws;
@property(nonatomic, assign) float *mttkrp_full_ws;
@property(nonatomic, assign) size_t mttkrp_slab_stride;

@property(nonatomic, strong) BMVsTensorCand *winner;
@end

@implementation BMVsTensorState
- (void)dealloc
{
    if (self.eng != NULL) {
        bm_gpu_tensor_free(self.eng);
        self.eng = NULL;
    }
    free(self.o_ad);
    free(self.o_bd);
    free(self.o_cd);
    free(self.b_ad);
    free(self.b_bd);
    free(self.b_cd);
    free(self.mttkrp_slab_ws);
    free(self.mttkrp_full_ws);
}
@end

typedef struct tensor_ref_bundle {
    float *perm_ref;
    double *val_ref;
    double *abs_ref;
    size_t count;
} tensor_ref_bundle;

static void free_ref_bundle(tensor_ref_bundle *r)
{
    free(r->perm_ref);
    free(r->val_ref);
    free(r->abs_ref);
    memset(r, 0, sizeof *r);
}

// ---------------------------------------------------------------------------
// Pure-Double References (100% of Output Elements)
// ---------------------------------------------------------------------------

static void compute_ref_permute_f32(uint32_t B, uint32_t H, uint32_t T,
                                    uint32_t D, const float *in, float *out)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t hd = (size_t)H * D;
    const size_t td = (size_t)T * D;
    const size_t htd = (size_t)H * td;
    dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / TENSOR_VS_CPU_PARTS);
        uint32_t b1 =
            (uint32_t)(((uint64_t)B * (part + 1u)) / TENSOR_VS_CPU_PARTS);
        for (uint32_t b = b0; b < b1; b++) {
            const float *ib = in + (size_t)b * htd;
            float *ob = out + (size_t)b * htd;
            for (uint32_t t = 0u; t < T; t++) {
                for (uint32_t h = 0u; h < H; h++) {
                    memcpy(ob + (size_t)t * hd + (size_t)h * D,
                           ib + (size_t)h * td + (size_t)t * D,
                           (size_t)D * sizeof(float));
                }
            }
        }
    });
}

static int compute_ref_bmm_f32(uint32_t B, uint32_t M, uint32_t N, uint32_t K,
                               const float *A, const float *Bm,
                               double *val_ref, double *abs_ref)
{
    const size_t mk = (size_t)M * K;
    const size_t kn = (size_t)K * N;
    const size_t mn = (size_t)M * N;
    __block _Atomic int oom = 0;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / TENSOR_VS_CPU_PARTS);
        uint32_t b1 =
            (uint32_t)(((uint64_t)B * (part + 1u)) / TENSOR_VS_CPU_PARTS);
        if (b0 >= b1) {
            return;
        }
        double *ad = (double *)malloc(mk * sizeof(double));
        double *bd = (double *)malloc(kn * sizeof(double));
        double *aa = (double *)malloc(mk * sizeof(double));
        double *ba = (double *)malloc(kn * sizeof(double));
        if (ad == NULL || bd == NULL || aa == NULL || ba == NULL) {
            __c11_atomic_store(&oom, 1, __ATOMIC_RELAXED);
            free(ad);
            free(bd);
            free(aa);
            free(ba);
            return;
        }
        for (uint32_t b = b0; b < b1; b++) {
            const float *af = A + (size_t)b * mk;
            const float *bf = Bm + (size_t)b * kn;
            for (size_t i = 0u; i < mk; i++) {
                double v = (double)af[i];
                ad[i] = v;
                aa[i] = fabs(v);
            }
            for (size_t i = 0u; i < kn; i++) {
                double v = (double)bf[i];
                bd[i] = v;
                ba[i] = fabs(v);
            }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M,
                        (int)N, (int)K, 1.0, ad, (int)K, bd, (int)N, 0.0,
                        val_ref + (size_t)b * mn, (int)N);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M,
                        (int)N, (int)K, 1.0, aa, (int)K, ba, (int)N, 0.0,
                        abs_ref + (size_t)b * mn, (int)N);
        }
        free(ad);
        free(bd);
        free(aa);
        free(ba);
    });
    return __c11_atomic_load(&oom, __ATOMIC_RELAXED) == 0;
}

// Independent blocked pure-double GEMM reference for cpu.tensor.bmm.f64
// (uses neither bm_cpu_tensor_bmm_f64 nor Accelerate cblas_dgemm).
static void compute_ref_bmm_f64(uint32_t B, uint32_t M, uint32_t N, uint32_t K,
                                const double *A, const double *Bm,
                                double *val_ref, double *abs_ref)
{
    const size_t mk = (size_t)M * K;
    const size_t kn = (size_t)K * N;
    const size_t mn = (size_t)M * N;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / TENSOR_VS_CPU_PARTS);
        uint32_t b1 =
            (uint32_t)(((uint64_t)B * (part + 1u)) / TENSOR_VS_CPU_PARTS);
        for (uint32_t b = b0; b < b1; b++) {
            const double *ab = A + (size_t)b * mk;
            const double *bb = Bm + (size_t)b * kn;
            double *cb = val_ref + (size_t)b * mn;
            double *eb = abs_ref + (size_t)b * mn;
            memset(cb, 0, mn * sizeof(double));
            memset(eb, 0, mn * sizeof(double));
            for (uint32_t i = 0u; i < M; i++) {
                const double *ai = ab + (size_t)i * K;
                double *ci = cb + (size_t)i * N;
                double *ei = eb + (size_t)i * N;
                for (uint32_t p = 0u; p < K; p++) {
                    double av = ai[p];
                    double aav = fabs(av);
                    const double *bp = bb + (size_t)p * N;
                    uint32_t j = 0u;
                    for (; j + 4u <= N; j += 4u) {
                        double b0v = bp[j + 0u], b1v = bp[j + 1u];
                        double b2v = bp[j + 2u], b3v = bp[j + 3u];
                        ci[j + 0u] += av * b0v;
                        ci[j + 1u] += av * b1v;
                        ci[j + 2u] += av * b2v;
                        ci[j + 3u] += av * b3v;
                        ei[j + 0u] += aav * fabs(b0v);
                        ei[j + 1u] += aav * fabs(b1v);
                        ei[j + 2u] += aav * fabs(b2v);
                        ei[j + 3u] += aav * fabs(b3v);
                    }
                    for (; j < N; j++) {
                        ci[j] += av * bp[j];
                        ei[j] += aav * fabs(bp[j]);
                    }
                }
            }
        }
    });
}

static int compute_ref_mttkrp_f32(uint32_t n0, uint32_t n1, uint32_t n2,
                                  uint32_t rk, const float *X, const float *Bm,
                                  const float *Cm, double *val_ref,
                                  double *abs_ref)
{
    const size_t n1n2 = (size_t)n1 * n2;
    const size_t n1r = (size_t)n1 * rk;
    const size_t n2r = (size_t)n2 * rk;
    double *cd = (double *)malloc(n2r * sizeof(double));
    double *ca = (double *)malloc(n2r * sizeof(double));
    double *bd = (double *)malloc(n1r * sizeof(double));
    double *ba = (double *)malloc(n1r * sizeof(double));
    if (cd == NULL || ca == NULL || bd == NULL || ba == NULL) {
        free(cd);
        free(ca);
        free(bd);
        free(ba);
        return 0;
    }
    for (size_t i = 0u; i < n2r; i++) {
        cd[i] = (double)Cm[i];
        ca[i] = fabs(cd[i]);
    }
    for (size_t i = 0u; i < n1r; i++) {
        bd[i] = (double)Bm[i];
        ba[i] = fabs(bd[i]);
    }

    __block _Atomic int oom = 0;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)n0 * part) / TENSOR_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)n0 * (part + 1u)) / TENSOR_VS_CPU_PARTS);
        if (i0 >= i1) {
            return;
        }
        double *xd = (double *)malloc(n1n2 * sizeof(double));
        double *xa = (double *)malloc(n1n2 * sizeof(double));
        double *td = (double *)malloc(n1r * sizeof(double));
        double *ta = (double *)malloc(n1r * sizeof(double));
        if (xd == NULL || xa == NULL || td == NULL || ta == NULL) {
            __c11_atomic_store(&oom, 1, __ATOMIC_RELAXED);
            free(xd);
            free(xa);
            free(td);
            free(ta);
            return;
        }
        for (uint32_t i = i0; i < i1; i++) {
            const float *xf = X + (size_t)i * n1n2;
            for (size_t p = 0u; p < n1n2; p++) {
                double v = (double)xf[p];
                xd[p] = v;
                xa[p] = fabs(v);
            }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n1,
                        (int)rk, (int)n2, 1.0, xd, (int)n2, cd, (int)rk, 0.0,
                        td, (int)rk);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n1,
                        (int)rk, (int)n2, 1.0, xa, (int)n2, ca, (int)rk, 0.0,
                        ta, (int)rk);
            double *vo = val_ref + (size_t)i * rk;
            double *ao = abs_ref + (size_t)i * rk;
            memset(vo, 0, (size_t)rk * sizeof(double));
            memset(ao, 0, (size_t)rk * sizeof(double));
            for (uint32_t j = 0u; j < n1; j++) {
                const double *tj = td + (size_t)j * rk;
                const double *taj = ta + (size_t)j * rk;
                const double *bj = bd + (size_t)j * rk;
                const double *baj = ba + (size_t)j * rk;
                for (uint32_t r = 0u; r < rk; r++) {
                    vo[r] += tj[r] * bj[r];
                    ao[r] += taj[r] * baj[r];
                }
            }
        }
        free(xd);
        free(xa);
        free(td);
        free(ta);
    });
    free(cd);
    free(ca);
    free(bd);
    free(ba);
    return __c11_atomic_load(&oom, __ATOMIC_RELAXED) == 0;
}

static int compute_ref_ttm_f32(uint32_t n0, uint32_t n1, uint32_t n2,
                               uint32_t rk, const float *X, const float *U,
                               double *val_ref, double *abs_ref)
{
    const size_t n1n2 = (size_t)n1 * n2;
    const size_t rkn1 = (size_t)rk * n1;
    const size_t rkn2 = (size_t)rk * n2;
    double *ud = (double *)malloc(rkn1 * sizeof(double));
    double *ua = (double *)malloc(rkn1 * sizeof(double));
    if (ud == NULL || ua == NULL) {
        free(ud);
        free(ua);
        return 0;
    }
    for (size_t i = 0u; i < rkn1; i++) {
        ud[i] = (double)U[i];
        ua[i] = fabs(ud[i]);
    }
    __block _Atomic int oom = 0;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)n0 * part) / TENSOR_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)n0 * (part + 1u)) / TENSOR_VS_CPU_PARTS);
        if (i0 >= i1) {
            return;
        }
        double *xd = (double *)malloc(n1n2 * sizeof(double));
        double *xa = (double *)malloc(n1n2 * sizeof(double));
        if (xd == NULL || xa == NULL) {
            __c11_atomic_store(&oom, 1, __ATOMIC_RELAXED);
            free(xd);
            free(xa);
            return;
        }
        for (uint32_t i = i0; i < i1; i++) {
            const float *xf = X + (size_t)i * n1n2;
            for (size_t p = 0u; p < n1n2; p++) {
                double v = (double)xf[p];
                xd[p] = v;
                xa[p] = fabs(v);
            }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rk,
                        (int)n2, (int)n1, 1.0, ud, (int)n1, xd, (int)n2, 0.0,
                        val_ref + (size_t)i * rkn2, (int)n2);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rk,
                        (int)n2, (int)n1, 1.0, ua, (int)n1, xa, (int)n2, 0.0,
                        abs_ref + (size_t)i * rkn2, (int)n2);
        }
        free(xd);
        free(xa);
    });
    free(ud);
    free(ua);
    return __c11_atomic_load(&oom, __ATOMIC_RELAXED) == 0;
}

// ---------------------------------------------------------------------------
// 100%-Element Verifiers (bound=exact, bound=acc_f32, bound=acc_f64)
// ---------------------------------------------------------------------------

static void verify_tensor_side(BMVsTensorState *st, const tensor_ref_bundle *ref,
                               int side, BMVsTensorCand *cand, int corrupt,
                               int *pass, char *txt, size_t txt_sz)
{
    if (st.which == TENSOR_VS_GPU_PERMUTE_F32) {
        float *got =
            (float *)((side == VS_OURS) ? st.o_b.contents : st.b_b.contents);
        float saved = got[0];
        if (corrupt) {
            got[0] = NAN;
        }
        size_t bad = 0u, nf = 0u;
        const size_t n = ref->count;
        for (size_t i = 0u; i < n; i++) {
            float gv = got[i];
            float rv = ref->perm_ref[i];
            if (!isfinite(gv)) {
                nf++;
                bad++;
            } else if (memcmp(&gv, &rv, sizeof(float)) != 0) {
                bad++;
            }
        }
        if (corrupt) {
            got[0] = saved;
        }
        *pass = (bad == 0u && nf == 0u);
        snprintf(txt, txt_sz, "n=%zu mism=%zu nf=%zu bound=exact", n, bad, nf);
        return;
    }

    if (st.which == TENSOR_VS_CPU_BMM_F64) {
        double *got = (side == VS_OURS) ? st.o_cd : st.b_cd;
        double saved = got[0];
        if (corrupt) {
            got[0] = NAN;
        }
        const size_t n = ref->count;
        const double gamma = 4.0 * (double)st.d3 * TENSOR_VS_U_F64;
        size_t bad = 0u, nf = 0u;
        double max_err = 0.0, tol_at_max = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double gv = got[i];
            double rv = ref->val_ref[i];
            double tol = 1e-12 + gamma * ref->abs_ref[i] +
                         4.0 * TENSOR_VS_U_F64 * fabs(rv);
            if (!isfinite(gv)) {
                nf++;
                bad++;
            } else {
                double e = fabs(gv - rv);
                if (e >= max_err) {
                    max_err = e;
                    tol_at_max = tol;
                }
                if (e > tol) {
                    bad++;
                }
            }
        }
        if (corrupt) {
            got[0] = saved;
        }
        *pass = (bad == 0u && nf == 0u);
        snprintf(txt, txt_sz,
                 "n=%zu max_err=%.3g tol=%.3g bad=%zu nf=%zu bound=acc_f64", n,
                 max_err, tol_at_max, bad, nf);
        return;
    }

    // Float32 cases: BMM, MTTKRP, TTM
    float *got_base = NULL;
    NSUInteger row_stride_elems = 0u;
    uint32_t rows = 0u, cols = 0u, batches = 1u;

    if (st.which == TENSOR_VS_GPU_BMM_F32 ||
        st.which == TENSOR_VS_HETERO_BMM_F32) {
        batches = st.d0;
        rows = st.d1;
        cols = st.d2;
        if (side == VS_OURS) {
            got_base = (float *)st.o_c.contents;
            row_stride_elems = cols;
        } else if (cand != nil && cand.kind == TCAND_MPS_BMM &&
                   cand.mpsOutBuf != nil) {
            got_base = (float *)cand.mpsOutBuf.contents;
            row_stride_elems = cand.mpsOutRowBytes / sizeof(float);
        } else {
            got_base = (float *)st.b_c.contents;
            row_stride_elems = cols;
        }
    } else if (st.which == TENSOR_VS_GPU_MTTKRP_F32) {
        batches = 1u;
        rows = st.d0;
        cols = st.d3;
        got_base =
            (float *)((side == VS_OURS) ? st.o_d.contents : st.b_d.contents);
        row_stride_elems = cols;
    } else {
        // TTM: [d0, d3, d2]
        batches = st.d0;
        rows = st.d3;
        cols = st.d2;
        if (side == VS_OURS) {
            got_base = (float *)st.o_c.contents;
            row_stride_elems = cols;
        } else if (cand != nil && cand.kind == TCAND_MPS_TTM_LOOP &&
                   cand.mpsOutBuf != nil) {
            got_base = (float *)cand.mpsOutBuf.contents;
            row_stride_elems = cand.mpsOutRowBytes / sizeof(float);
        } else {
            got_base = (float *)st.b_c.contents;
            row_stride_elems = cols;
        }
    }

    float saved = got_base[0];
    if (corrupt) {
        got_base[0] = NAN;
    }

    double k_eff = 1.0;
    if (st.which == TENSOR_VS_GPU_BMM_F32 ||
        st.which == TENSOR_VS_HETERO_BMM_F32) {
        k_eff = (double)st.d3;
    } else if (st.which == TENSOR_VS_GPU_MTTKRP_F32) {
        k_eff = (double)st.d1 + (double)st.d2 + 4.0;
    } else {
        k_eff = (double)st.d1;
    }
    const double gamma = 4.0 * k_eff * TENSOR_VS_U_F32;

    size_t bad = 0u, nf = 0u;
    double max_err = 0.0, tol_at_max = 0.0;
    size_t flat = 0u;
    for (uint32_t b = 0u; b < batches; b++) {
        const float *gb =
            got_base + (size_t)b * (size_t)rows * (size_t)row_stride_elems;
        for (uint32_t r = 0u; r < rows; r++) {
            const float *gr = gb + (size_t)r * (size_t)row_stride_elems;
            for (uint32_t c = 0u; c < cols; c++, flat++) {
                float gv = gr[c];
                double rv = ref->val_ref[flat];
                double tol = 1e-5 + gamma * ref->abs_ref[flat] +
                             4.0 * TENSOR_VS_U_F32 * fabs(rv);
                if (!isfinite(gv)) {
                    nf++;
                    bad++;
                } else {
                    double e = fabs((double)gv - rv);
                    if (e >= max_err) {
                        max_err = e;
                        tol_at_max = tol;
                    }
                    if (e > tol) {
                        bad++;
                    }
                }
            }
        }
    }
    if (corrupt) {
        got_base[0] = saved;
    }
    *pass = (bad == 0u && nf == 0u);
    snprintf(txt, txt_sz,
             "n=%zu max_err=%.3g tol=%.3g bad=%zu nf=%zu bound=acc_f32",
             ref->count, max_err, tol_at_max, bad, nf);
}

// ---------------------------------------------------------------------------
// MPSGraph & MPSMatrix Candidate Builders (Zero Alloc in Timed Loops)
// ---------------------------------------------------------------------------

static void add_tensor_mpsg_variants(NSMutableArray<BMVsTensorCand *> *list,
                                     NSString *prefix, MPSGraph *g,
                                     NSDictionary *feeds, NSDictionary *results)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    NSString *tags[2] = {@"L1", @"L0"};
    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_tensor_dev];

    for (int oi = 0; oi < 2; oi++) {
        MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
        cd.optimizationLevel = opts[oi];
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;

        BMVsTensorCand *c = [BMVsTensorCand new];
        c.name = [NSString stringWithFormat:@"%@.%@", prefix, tags[oi]];
        c.kind = TCAND_MPSG;
        c.isCpu = 0;
        c.useExec = 0;
        c.graph = g;
        c.execDesc = ed;
        c.feeds = feeds;
        c.results = results;
        [list addObject:c];

        @try {
            NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
                [NSMutableDictionary new];
            for (MPSGraphTensor *t in feeds) {
                MPSGraphTensorData *td = feeds[t];
                ft[t] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                         dataType:td.dataType];
            }
            MPSGraphExecutable *ex =
                [g compileWithDevice:gdev
                               feeds:ft
                       targetTensors:results.allKeys
                    targetOperations:nil
               compilationDescriptor:cd];
            if (ex == nil) {
                continue;
            }
            NSMutableArray *in_arr = [NSMutableArray new];
            for (MPSGraphTensor *t in ex.feedTensors) {
                if (feeds[t] == nil) {
                    in_arr = nil;
                    break;
                }
                [in_arr addObject:feeds[t]];
            }
            NSMutableArray *out_arr = [NSMutableArray new];
            for (MPSGraphTensor *t in ex.targetTensors) {
                if (results[t] == nil) {
                    out_arr = nil;
                    break;
                }
                [out_arr addObject:results[t]];
            }
            if (in_arr == nil || out_arr == nil) {
                continue;
            }
            BMVsTensorCand *ce = [BMVsTensorCand new];
            ce.name = [NSString stringWithFormat:@"%@.ex%@", prefix, tags[oi]];
            ce.kind = TCAND_MPSG;
            ce.isCpu = 0;
            ce.useExec = 1;
            ce.graph = g;
            ce.exec = ex;
            ce.execDesc = ed;
            ce.execIn = in_arr;
            ce.execOut = out_arr;
            [list addObject:ce];
        } @catch (NSException *ex) {
            (void)ex;
        }
    }
}

static void build_permute_cands(BMVsTensorState *st,
                                NSMutableArray<BMVsTensorCand *> *cands)
{
    const uint32_t B = st.d0, H = st.d1, T = st.d2, D = st.d3;
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx =
            [g placeholderWithShape:@[ @(B), @(H), @(T), @(D) ]
                           dataType:MPSDataTypeFloat32
                               name:@"X"];
        MPSGraphTensor *ty = [g transposeTensor:tx
                                      dimension:1
                                  withDimension:2
                                           name:nil];
        MPSGraphTensorData *dx = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_a
                        shape:@[ @(B), @(H), @(T), @(D) ]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dy = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_b
                        shape:@[ @(B), @(T), @(H), @(D) ]
                     dataType:MPSDataTypeFloat32];
        add_tensor_mpsg_variants(cands, @"mpsg", g, @{tx: dx}, @{ty: dy});
    } @catch (NSException *ex) {
        (void)ex;
    }

    BMVsTensorCand *c10 = [BMVsTensorCand new];
    c10.name = @"gcd.10c";
    c10.kind = TCAND_PERM_10C;
    c10.isCpu = 1;
    [cands addObject:c10];

    BMVsTensorCand *c10t = [BMVsTensorCand new];
    c10t.name = @"gcd.10c.t";
    c10t.kind = TCAND_PERM_10C_TILED;
    c10t.isCpu = 1;
    [cands addObject:c10t];

    BMVsTensorCand *c1 = [BMVsTensorCand new];
    c1.name = @"accel.1t";
    c1.kind = TCAND_PERM_1T;
    c1.isCpu = 1;
    [cands addObject:c1];
}

static void copy_padded_3d_f32(const float *src, float *dst, uint32_t B,
                               uint32_t rows, uint32_t cols,
                               NSUInteger row_bytes)
{
    const size_t dst_stride = row_bytes / sizeof(float);
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t r = 0u; r < rows; r++) {
            memcpy(dst + ((size_t)b * rows + r) * dst_stride,
                   src + ((size_t)b * rows + r) * cols,
                   (size_t)cols * sizeof(float));
        }
    }
}

static void build_bmm_f32_cands(BMVsTensorState *st,
                                NSMutableArray<BMVsTensorCand *> *cands)
{
    const uint32_t B = st.d0, M = st.d1, N = st.d2, K = st.d3;

    // 1. Batched MPSMatrixMultiplication (zero copy when tight rowBytes fits)
    @try {
        NSUInteger rbA =
            [MPSMatrixDescriptor rowBytesForColumns:K
                                           dataType:MPSDataTypeFloat32];
        NSUInteger rbB =
            [MPSMatrixDescriptor rowBytesForColumns:N
                                           dataType:MPSDataTypeFloat32];
        NSUInteger rbC =
            [MPSMatrixDescriptor rowBytesForColumns:N
                                           dataType:MPSDataTypeFloat32];
        id<MTLBuffer> bufA = st.b_a;
        id<MTLBuffer> bufB = st.b_b;
        id<MTLBuffer> bufC = st.b_c;
        if (rbA > (NSUInteger)K * sizeof(float)) {
            st.b_a_pad = tvs_new_shared((size_t)B * M * rbA);
            if (st.b_a_pad == nil) {
                bufA = nil;
            } else {
                copy_padded_3d_f32((const float *)st.b_a.contents,
                                   (float *)st.b_a_pad.contents, B, M, K, rbA);
                bufA = st.b_a_pad;
            }
        }
        if (rbB > (NSUInteger)N * sizeof(float)) {
            st.b_b_pad = tvs_new_shared((size_t)B * K * rbB);
            if (st.b_b_pad == nil) {
                bufB = nil;
            } else {
                copy_padded_3d_f32((const float *)st.b_b.contents,
                                   (float *)st.b_b_pad.contents, B, K, N, rbB);
                bufB = st.b_b_pad;
            }
        }
        if (rbC > (NSUInteger)N * sizeof(float)) {
            st.b_c_pad = tvs_new_shared((size_t)B * M * rbC);
            bufC = st.b_c_pad;
        }
        if (bufA != nil && bufB != nil && bufC != nil) {
            MPSMatrixDescriptor *da = [MPSMatrixDescriptor
                matrixDescriptorWithRows:M
                                 columns:K
                                matrices:B
                                rowBytes:rbA
                             matrixBytes:(NSUInteger)M * rbA
                                dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *db = [MPSMatrixDescriptor
                matrixDescriptorWithRows:K
                                 columns:N
                                matrices:B
                                rowBytes:rbB
                             matrixBytes:(NSUInteger)K * rbB
                                dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *dc = [MPSMatrixDescriptor
                matrixDescriptorWithRows:M
                                 columns:N
                                matrices:B
                                rowBytes:rbC
                             matrixBytes:(NSUInteger)M * rbC
                                dataType:MPSDataTypeFloat32];
            MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:da];
            MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:db];
            MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:dc];
            MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
                 initWithDevice:g_tensor_dev
                  transposeLeft:NO
                 transposeRight:NO
                     resultRows:M
                  resultColumns:N
                interiorColumns:K
                          alpha:1.0
                           beta:0.0];
            mm.batchStart = 0;
            mm.batchSize = B;
            if (mA != nil && mB != nil && mC != nil && mm != nil) {
                BMVsTensorCand *cm = [BMVsTensorCand new];
                cm.name = @"mps.bmm";
                cm.kind = TCAND_MPS_BMM;
                cm.isCpu = 0;
                cm.mpsMm = mm;
                cm.mpsA = mA;
                cm.mpsB = mB;
                cm.mpsC = mC;
                cm.mpsOutBuf = bufC;
                cm.mpsOutRowBytes = rbC;
                [cands addObject:cm];
            }
        }
    } @catch (NSException *ex) {
        (void)ex;
    }

    // 2. MPSGraph batched matmul (L1 / L0 / exL1 / exL0)
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *ta = [g placeholderWithShape:@[ @(B), @(M), @(K) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"A"];
        MPSGraphTensor *tb = [g placeholderWithShape:@[ @(B), @(K), @(N) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"B"];
        MPSGraphTensor *tc = [g matrixMultiplicationWithPrimaryTensor:ta
                                                      secondaryTensor:tb
                                                                 name:nil];
        MPSGraphTensorData *da = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_a
                        shape:@[ @(B), @(M), @(K) ]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *db = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_b
                        shape:@[ @(B), @(K), @(N) ]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dc = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_c
                        shape:@[ @(B), @(M), @(N) ]
                     dataType:MPSDataTypeFloat32];
        add_tensor_mpsg_variants(cands, @"mpsg", g, @{ta: da, tb: db},
                                 @{tc: dc});
    } @catch (NSException *ex) {
        (void)ex;
    }

    // 3. Accelerate cblas_sgemm (10-core GCD, B-way GCD, and 1T loop)
    BMVsTensorCand *c10 = [BMVsTensorCand new];
    c10.name = @"cblas.10c";
    c10.kind = TCAND_BMM_CBLAS_10C;
    c10.isCpu = 1;
    [cands addObject:c10];

    BMVsTensorCand *cb = [BMVsTensorCand new];
    cb.name = @"cblas.bway";
    cb.kind = TCAND_BMM_CBLAS_BWAY;
    cb.isCpu = 1;
    [cands addObject:cb];

    BMVsTensorCand *c1 = [BMVsTensorCand new];
    c1.name = @"cblas.1t";
    c1.kind = TCAND_BMM_CBLAS_1T;
    c1.isCpu = 1;
    [cands addObject:c1];
}

static void build_bmm_f64_cands(NSMutableArray<BMVsTensorCand *> *cands)
{
    BMVsTensorCand *c10 = [BMVsTensorCand new];
    c10.name = @"cblas.10c";
    c10.kind = TCAND_BMM64_CBLAS_10C;
    c10.isCpu = 1;
    [cands addObject:c10];

    BMVsTensorCand *cb = [BMVsTensorCand new];
    cb.name = @"cblas.bway";
    cb.kind = TCAND_BMM64_CBLAS_BWAY;
    cb.isCpu = 1;
    [cands addObject:cb];

    BMVsTensorCand *c1 = [BMVsTensorCand new];
    c1.name = @"cblas.1t";
    c1.kind = TCAND_BMM64_CBLAS_1T;
    c1.isCpu = 1;
    [cands addObject:c1];

    BMVsTensorCand *cv = [BMVsTensorCand new];
    cv.name = @"vdsp.10c";
    cv.kind = TCAND_BMM64_VDSP_10C;
    cv.isCpu = 1;
    [cands addObject:cv];
}

static void build_mttkrp_cands(BMVsTensorState *st,
                               NSMutableArray<BMVsTensorCand *> *cands)
{
    const uint32_t n0 = st.d0, n1 = st.d1, n2 = st.d2, rk = st.d3;

    // 1. Factored MPSGraph: T[n0*n1, rk] = X[n0*n1, n2] * C[n2, rk] ->
    //    M[n0, rk] = sum_j(T[n0, n1, rk] * B[1, n1, rk])
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:@[ @(n0), @(n1), @(n2) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"X"];
        MPSGraphTensor *tb = [g placeholderWithShape:@[ @(n1), @(rk) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"B"];
        MPSGraphTensor *tc = [g placeholderWithShape:@[ @(n2), @(rk) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"C"];
        MPSGraphTensor *tx2 =
            [g reshapeTensor:tx
                   withShape:@[ @((uint64_t)n0 * n1), @(n2) ]
                        name:nil];
        MPSGraphTensor *tt2 = [g matrixMultiplicationWithPrimaryTensor:tx2
                                                       secondaryTensor:tc
                                                                  name:nil];
        MPSGraphTensor *tt3 =
            [g reshapeTensor:tt2 withShape:@[ @(n0), @(n1), @(rk) ] name:nil];
        MPSGraphTensor *tb3 =
            [g reshapeTensor:tb withShape:@[ @1, @(n1), @(rk) ] name:nil];
        MPSGraphTensor *tprod = [g multiplicationWithPrimaryTensor:tt3
                                                   secondaryTensor:tb3
                                                              name:nil];
        MPSGraphTensor *tsum = [g reductionSumWithTensor:tprod axis:1 name:nil];
        MPSGraphTensor *tm =
            [g reshapeTensor:tsum withShape:@[ @(n0), @(rk) ] name:nil];

        MPSGraphTensorData *dx = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_a
                        shape:@[ @(n0), @(n1), @(n2) ]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *db = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_b
                        shape:@[ @(n1), @(rk) ]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dc = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_c
                        shape:@[ @(n2), @(rk) ]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dm = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_d
                        shape:@[ @(n0), @(rk) ]
                     dataType:MPSDataTypeFloat32];
        add_tensor_mpsg_variants(cands, @"mpsg.fac", g,
                                 @{tx: dx, tb: db, tc: dc}, @{tm: dm});
    } @catch (NSException *ex) {
        (void)ex;
    }

    // 2. Explicit Khatri-Rao MPSGraph when KR fits within 256 MiB
    if ((uint64_t)n1 * (uint64_t)n2 * (uint64_t)rk * sizeof(float) <=
        (256ull << 20)) {
        @try {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *tx =
                [g placeholderWithShape:@[ @(n0), @(n1), @(n2) ]
                               dataType:MPSDataTypeFloat32
                                   name:@"X"];
            MPSGraphTensor *tb = [g placeholderWithShape:@[ @(n1), @(rk) ]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"B"];
            MPSGraphTensor *tc = [g placeholderWithShape:@[ @(n2), @(rk) ]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"C"];
            MPSGraphTensor *tb3 =
                [g reshapeTensor:tb withShape:@[ @(n1), @1, @(rk) ] name:nil];
            MPSGraphTensor *tc3 =
                [g reshapeTensor:tc withShape:@[ @1, @(n2), @(rk) ] name:nil];
            MPSGraphTensor *tkr3 = [g multiplicationWithPrimaryTensor:tb3
                                                      secondaryTensor:tc3
                                                                 name:nil];
            MPSGraphTensor *tkr2 =
                [g reshapeTensor:tkr3
                       withShape:@[ @((uint64_t)n1 * n2), @(rk) ]
                            name:nil];
            MPSGraphTensor *tx2 =
                [g reshapeTensor:tx
                       withShape:@[ @(n0), @((uint64_t)n1 * n2) ]
                            name:nil];
            MPSGraphTensor *tm =
                [g matrixMultiplicationWithPrimaryTensor:tx2
                                         secondaryTensor:tkr2
                                                    name:nil];

            MPSGraphTensorData *dx = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st.b_a
                            shape:@[ @(n0), @(n1), @(n2) ]
                         dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *db = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st.b_b
                            shape:@[ @(n1), @(rk) ]
                         dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *dc = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st.b_c
                            shape:@[ @(n2), @(rk) ]
                         dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *dm = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st.b_d
                            shape:@[ @(n0), @(rk) ]
                         dataType:MPSDataTypeFloat32];
            add_tensor_mpsg_variants(cands, @"mpsg.kr", g,
                                     @{tx: dx, tb: db, tc: dc}, @{tm: dm});
        } @catch (NSException *ex) {
            (void)ex;
        }
    }

    // 3. Preallocated Accelerate cblas_sgemm + vDSP baselines (zero alloc!)
    BMVsTensorCand *c10 = [BMVsTensorCand new];
    c10.name = @"accel.10c";
    c10.kind = TCAND_MTTKRP_ACCEL_10C;
    c10.isCpu = 1;
    [cands addObject:c10];

    if (st.mttkrp_full_ws != NULL) {
        BMVsTensorCand *cf = [BMVsTensorCand new];
        cf.name = @"accel.full";
        cf.kind = TCAND_MTTKRP_ACCEL_FULL;
        cf.isCpu = 1;
        [cands addObject:cf];
    }

    BMVsTensorCand *c1 = [BMVsTensorCand new];
    c1.name = @"accel.1t";
    c1.kind = TCAND_MTTKRP_ACCEL_1T;
    c1.isCpu = 1;
    [cands addObject:c1];
}

static void build_ttm_cands(BMVsTensorState *st,
                            NSMutableArray<BMVsTensorCand *> *cands)
{
    const uint32_t n0 = st.d0, n1 = st.d1, n2 = st.d2, rk = st.d3;

    // 1. MPSGraph broadcast matmul: [1, rk, n1] * [n0, n1, n2] -> [n0, rk, n2]
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:@[ @(n0), @(n1), @(n2) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"X"];
        MPSGraphTensor *tu = [g placeholderWithShape:@[ @1, @(rk), @(n1) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"U"];
        MPSGraphTensor *ty = [g matrixMultiplicationWithPrimaryTensor:tu
                                                      secondaryTensor:tx
                                                                 name:nil];
        MPSGraphTensorData *dx = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_a
                        shape:@[ @(n0), @(n1), @(n2) ]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *du = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_b
                        shape:@[ @1, @(rk), @(n1) ]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dy = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st.b_c
                        shape:@[ @(n0), @(rk), @(n2) ]
                     dataType:MPSDataTypeFloat32];
        add_tensor_mpsg_variants(cands, @"mpsg", g, @{tx: dx, tu: du},
                                 @{ty: dy});
    } @catch (NSException *ex) {
        (void)ex;
    }

    // 2. Single-CB MPSMatrixMultiplication loop reusing shared U matrix
    @try {
        NSUInteger rbU =
            [MPSMatrixDescriptor rowBytesForColumns:n1
                                           dataType:MPSDataTypeFloat32];
        NSUInteger rbX =
            [MPSMatrixDescriptor rowBytesForColumns:n2
                                           dataType:MPSDataTypeFloat32];
        NSUInteger rbY =
            [MPSMatrixDescriptor rowBytesForColumns:n2
                                           dataType:MPSDataTypeFloat32];
        if (rbU == (NSUInteger)n1 * sizeof(float) &&
            rbX == (NSUInteger)n2 * sizeof(float) &&
            rbY == (NSUInteger)n2 * sizeof(float)) {
            MPSMatrixDescriptor *du =
                [MPSMatrixDescriptor matrixDescriptorWithRows:rk
                                                      columns:n1
                                                     rowBytes:rbU
                                                     dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *dx =
                [MPSMatrixDescriptor matrixDescriptorWithRows:n1
                                                      columns:n2
                                                     rowBytes:rbX
                                                     dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *dy =
                [MPSMatrixDescriptor matrixDescriptorWithRows:rk
                                                      columns:n2
                                                     rowBytes:rbY
                                                     dataType:MPSDataTypeFloat32];
            MPSMatrix *mU = [[MPSMatrix alloc] initWithBuffer:st.b_b
                                                   descriptor:du];
            NSMutableArray<MPSMatrix *> *xs =
                [NSMutableArray arrayWithCapacity:n0];
            NSMutableArray<MPSMatrix *> *ys =
                [NSMutableArray arrayWithCapacity:n0];
            const size_t x_sb = (size_t)n1 * n2 * sizeof(float);
            const size_t y_sb = (size_t)rk * n2 * sizeof(float);
            for (uint32_t i = 0u; i < n0; i++) {
                [xs addObject:[[MPSMatrix alloc] initWithBuffer:st.b_a
                                                         offset:i * x_sb
                                                     descriptor:dx]];
                [ys addObject:[[MPSMatrix alloc] initWithBuffer:st.b_c
                                                         offset:i * y_sb
                                                     descriptor:dy]];
            }
            MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
                 initWithDevice:g_tensor_dev
                  transposeLeft:NO
                 transposeRight:NO
                     resultRows:rk
                  resultColumns:n2
                interiorColumns:n1
                          alpha:1.0
                           beta:0.0];
            if (mU != nil && mm != nil) {
                BMVsTensorCand *cm = [BMVsTensorCand new];
                cm.name = @"mps.loop";
                cm.kind = TCAND_MPS_TTM_LOOP;
                cm.isCpu = 0;
                cm.mpsMm = mm;
                cm.mpsA = mU;
                cm.mpsXs = xs;
                cm.mpsYs = ys;
                cm.mpsOutBuf = st.b_c;
                cm.mpsOutRowBytes = rbY;
                [cands addObject:cm];
            }
        }
    } @catch (NSException *ex) {
        (void)ex;
    }

    // 3. Accelerate cblas_sgemm (10-core GCD, B-way GCD, and 1T loop)
    BMVsTensorCand *c10 = [BMVsTensorCand new];
    c10.name = @"cblas.10c";
    c10.kind = TCAND_TTM_CBLAS_10C;
    c10.isCpu = 1;
    [cands addObject:c10];

    BMVsTensorCand *cb = [BMVsTensorCand new];
    cb.name = @"cblas.bway";
    cb.kind = TCAND_TTM_CBLAS_BWAY;
    cb.isCpu = 1;
    [cands addObject:cb];

    BMVsTensorCand *c1 = [BMVsTensorCand new];
    c1.name = @"cblas.1t";
    c1.kind = TCAND_TTM_CBLAS_1T;
    c1.isCpu = 1;
    [cands addObject:c1];
}

// ---------------------------------------------------------------------------
// Candidate & Ours Execution (ZERO malloc/free inside timed loops)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(BMVsTensorState *st)
{
    bm_tensor_permute_desc pd = st.pdesc;
    bm_tensor_bmm_desc bd = st.bdesc;
    bm_tensor_ttm_desc td = st.tdesc;
    bm_tensor_mttkrp_desc md = st.mdesc;

    switch (st.which) {
    case TENSOR_VS_GPU_PERMUTE_F32:
        return bm_gpu_tensor_permute_f32(st.eng, &pd, (__bridge void *)st.o_a,
                                         (__bridge void *)st.o_b, NULL);
    case TENSOR_VS_GPU_BMM_F32:
    case TENSOR_VS_HETERO_BMM_F32:
        return bm_gpu_tensor_bmm_f32(st.eng, &bd, (__bridge void *)st.o_a,
                                     (__bridge void *)st.o_b,
                                     (__bridge void *)st.o_c, NULL);
    case TENSOR_VS_CPU_BMM_F64:
        return bm_cpu_tensor_bmm_f64(&bd, st.o_ad, st.o_bd, st.o_cd, 0u);
    case TENSOR_VS_GPU_MTTKRP_F32:
        return bm_gpu_tensor_mttkrp_f32(st.eng, &md, (__bridge void *)st.o_a,
                                        (__bridge void *)st.o_b,
                                        (__bridge void *)st.o_c,
                                        (__bridge void *)st.o_d, NULL);
    case TENSOR_VS_HETERO_TTM_F32:
        return bm_gpu_tensor_ttm_f32(st.eng, &td, (__bridge void *)st.o_a,
                                     (__bridge void *)st.o_b,
                                     (__bridge void *)st.o_c, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_cand_once(BMVsTensorState *st, BMVsTensorCand *cand,
                               int use_event)
{
    switch (cand.kind) {
    case TCAND_MPSG: {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_tensor_queue];
            if (mcb == nil) {
                return BM_ERR_METAL;
            }
            if (cand.useExec) {
                [cand.exec encodeToCommandBuffer:mcb
                                     inputsArray:cand.execIn
                                    resultsArray:cand.execOut
                             executionDescriptor:nil];
            } else {
                [cand.graph encodeToCommandBuffer:mcb
                                            feeds:cand.feeds
                                 targetOperations:nil
                                resultsDictionary:cand.results
                              executionDescriptor:cand.execDesc];
            }
            return tvs_wait_cb(mcb, use_event);
        }
    }
    case TCAND_MPS_BMM: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_tensor_queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            [cand.mpsMm encodeToCommandBuffer:cb
                                   leftMatrix:cand.mpsA
                                  rightMatrix:cand.mpsB
                                 resultMatrix:cand.mpsC];
            return tvs_wait_cb(cb, use_event);
        }
    }
    case TCAND_MPS_TTM_LOOP: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_tensor_queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            const NSUInteger n0 = cand.mpsXs.count;
            for (NSUInteger i = 0u; i < n0; i++) {
                [cand.mpsMm encodeToCommandBuffer:cb
                                       leftMatrix:cand.mpsA
                                      rightMatrix:cand.mpsXs[i]
                                     resultMatrix:cand.mpsYs[i]];
            }
            return tvs_wait_cb(cb, use_event);
        }
    }
    case TCAND_PERM_1T: {
        const uint32_t B = st.d0, H = st.d1, T = st.d2, D = st.d3;
        const size_t hd = (size_t)H * D;
        const size_t td = (size_t)T * D;
        const size_t htd = (size_t)H * td;
        const float *in = (const float *)st.b_a.contents;
        float *out = (float *)st.b_b.contents;
        for (uint32_t b = 0u; b < B; b++) {
            const float *ib = in + (size_t)b * htd;
            float *ob = out + (size_t)b * htd;
            for (uint32_t t = 0u; t < T; t++) {
                for (uint32_t h = 0u; h < H; h++) {
                    memcpy(ob + (size_t)t * hd + (size_t)h * D,
                           ib + (size_t)h * td + (size_t)t * D,
                           (size_t)D * sizeof(float));
                }
            }
        }
        return BM_OK;
    }
    case TCAND_PERM_10C: {
        const uint32_t B = st.d0, H = st.d1, T = st.d2, D = st.d3;
        const size_t hd = (size_t)H * D;
        const size_t td = (size_t)T * D;
        const size_t htd = (size_t)H * td;
        const float *in = (const float *)st.b_a.contents;
        float *out = (float *)st.b_b.contents;
        const uint64_t total_bt = (uint64_t)B * T;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
            uint64_t j0 = (total_bt * part) / TENSOR_VS_CPU_PARTS;
            uint64_t j1 = (total_bt * (part + 1u)) / TENSOR_VS_CPU_PARTS;
            for (uint64_t j = j0; j < j1; j++) {
                uint32_t b = (uint32_t)(j / T);
                uint32_t t = (uint32_t)(j % T);
                const float *ib = in + (size_t)b * htd + (size_t)t * D;
                float *ob = out + (size_t)b * htd + (size_t)t * hd;
                for (uint32_t h = 0u; h < H; h++) {
                    memcpy(ob + (size_t)h * D, ib + (size_t)h * td,
                           (size_t)D * sizeof(float));
                }
            }
        });
        return BM_OK;
    }
    case TCAND_PERM_10C_TILED: {
        const uint32_t B = st.d0, H = st.d1, T = st.d2, D = st.d3;
        const size_t hd = (size_t)H * D;
        const size_t td = (size_t)T * D;
        const size_t htd = (size_t)H * td;
        const float *in = (const float *)st.b_a.contents;
        float *out = (float *)st.b_b.contents;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
            uint32_t b0 =
                (uint32_t)(((uint64_t)B * part) / TENSOR_VS_CPU_PARTS);
            uint32_t b1 =
                (uint32_t)(((uint64_t)B * (part + 1u)) / TENSOR_VS_CPU_PARTS);
            for (uint32_t b = b0; b < b1; b++) {
                const float *ib = in + (size_t)b * htd;
                float *ob = out + (size_t)b * htd;
                for (uint32_t t0 = 0u; t0 < T; t0 += 16u) {
                    uint32_t te = (t0 + 16u < T) ? (t0 + 16u) : T;
                    for (uint32_t h0 = 0u; h0 < H; h0 += 16u) {
                        uint32_t he = (h0 + 16u < H) ? (h0 + 16u) : H;
                        for (uint32_t t = t0; t < te; t++) {
                            for (uint32_t h = h0; h < he; h++) {
                                memcpy(ob + (size_t)t * hd + (size_t)h * D,
                                       ib + (size_t)h * td + (size_t)t * D,
                                       (size_t)D * sizeof(float));
                            }
                        }
                    }
                }
            }
        });
        return BM_OK;
    }
    case TCAND_BMM_CBLAS_1T: {
        const uint32_t B = st.d0, M = st.d1, N = st.d2, K = st.d3;
        const size_t mk = (size_t)M * K, kn = (size_t)K * N, mn = (size_t)M * N;
        const float *A = (const float *)st.b_a.contents;
        const float *Bm = (const float *)st.b_b.contents;
        float *C = (float *)st.b_c.contents;
        for (uint32_t b = 0u; b < B; b++) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M,
                        (int)N, (int)K, 1.0f, A + (size_t)b * mk, (int)K,
                        Bm + (size_t)b * kn, (int)N, 0.0f, C + (size_t)b * mn,
                        (int)N);
        }
        return BM_OK;
    }
    case TCAND_BMM_CBLAS_10C: {
        const uint32_t B = st.d0, M = st.d1, N = st.d2, K = st.d3;
        const size_t mk = (size_t)M * K, kn = (size_t)K * N, mn = (size_t)M * N;
        const float *A = (const float *)st.b_a.contents;
        const float *Bm = (const float *)st.b_b.contents;
        float *C = (float *)st.b_c.contents;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
            uint32_t b0 =
                (uint32_t)(((uint64_t)B * part) / TENSOR_VS_CPU_PARTS);
            uint32_t b1 =
                (uint32_t)(((uint64_t)B * (part + 1u)) / TENSOR_VS_CPU_PARTS);
            for (uint32_t b = b0; b < b1; b++) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M,
                            (int)N, (int)K, 1.0f, A + (size_t)b * mk, (int)K,
                            Bm + (size_t)b * kn, (int)N, 0.0f,
                            C + (size_t)b * mn, (int)N);
            }
        });
        return BM_OK;
    }
    case TCAND_BMM_CBLAS_BWAY: {
        const uint32_t B = st.d0, M = st.d1, N = st.d2, K = st.d3;
        const size_t mk = (size_t)M * K, kn = (size_t)K * N, mn = (size_t)M * N;
        const float *A = (const float *)st.b_a.contents;
        const float *Bm = (const float *)st.b_b.contents;
        float *C = (float *)st.b_c.contents;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)B, dq, ^(size_t b) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M,
                        (int)N, (int)K, 1.0f, A + b * mk, (int)K, Bm + b * kn,
                        (int)N, 0.0f, C + b * mn, (int)N);
        });
        return BM_OK;
    }
    case TCAND_BMM64_CBLAS_1T: {
        const uint32_t B = st.d0, M = st.d1, N = st.d2, K = st.d3;
        const size_t mk = (size_t)M * K, kn = (size_t)K * N, mn = (size_t)M * N;
        const double *A = st.b_ad, *Bm = st.b_bd;
        double *C = st.b_cd;
        for (uint32_t b = 0u; b < B; b++) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M,
                        (int)N, (int)K, 1.0, A + (size_t)b * mk, (int)K,
                        Bm + (size_t)b * kn, (int)N, 0.0, C + (size_t)b * mn,
                        (int)N);
        }
        return BM_OK;
    }
    case TCAND_BMM64_CBLAS_10C: {
        const uint32_t B = st.d0, M = st.d1, N = st.d2, K = st.d3;
        const size_t mk = (size_t)M * K, kn = (size_t)K * N, mn = (size_t)M * N;
        const double *A = st.b_ad, *Bm = st.b_bd;
        double *C = st.b_cd;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
            uint32_t b0 =
                (uint32_t)(((uint64_t)B * part) / TENSOR_VS_CPU_PARTS);
            uint32_t b1 =
                (uint32_t)(((uint64_t)B * (part + 1u)) / TENSOR_VS_CPU_PARTS);
            for (uint32_t b = b0; b < b1; b++) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M,
                            (int)N, (int)K, 1.0, A + (size_t)b * mk, (int)K,
                            Bm + (size_t)b * kn, (int)N, 0.0,
                            C + (size_t)b * mn, (int)N);
            }
        });
        return BM_OK;
    }
    case TCAND_BMM64_CBLAS_BWAY: {
        const uint32_t B = st.d0, M = st.d1, N = st.d2, K = st.d3;
        const size_t mk = (size_t)M * K, kn = (size_t)K * N, mn = (size_t)M * N;
        const double *A = st.b_ad, *Bm = st.b_bd;
        double *C = st.b_cd;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)B, dq, ^(size_t b) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M,
                        (int)N, (int)K, 1.0, A + b * mk, (int)K, Bm + b * kn,
                        (int)N, 0.0, C + b * mn, (int)N);
        });
        return BM_OK;
    }
    case TCAND_BMM64_VDSP_10C: {
        const uint32_t B = st.d0, M = st.d1, N = st.d2, K = st.d3;
        const size_t mk = (size_t)M * K, kn = (size_t)K * N, mn = (size_t)M * N;
        const double *A = st.b_ad, *Bm = st.b_bd;
        double *C = st.b_cd;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
            uint32_t b0 =
                (uint32_t)(((uint64_t)B * part) / TENSOR_VS_CPU_PARTS);
            uint32_t b1 =
                (uint32_t)(((uint64_t)B * (part + 1u)) / TENSOR_VS_CPU_PARTS);
            for (uint32_t b = b0; b < b1; b++) {
                vDSP_mmulD(A + (size_t)b * mk, 1, Bm + (size_t)b * kn, 1,
                           C + (size_t)b * mn, 1, M, N, K);
            }
        });
        return BM_OK;
    }
    case TCAND_MTTKRP_ACCEL_1T: {
        const uint32_t n0 = st.d0, n1 = st.d1, n2 = st.d2, rk = st.d3;
        const size_t n1n2 = (size_t)n1 * n2;
        const float *X = (const float *)st.b_a.contents;
        const float *Bm = (const float *)st.b_b.contents;
        const float *Cm = (const float *)st.b_c.contents;
        float *Mout = (float *)st.b_d.contents;
        float *ws = st.mttkrp_slab_ws;
        for (uint32_t i = 0u; i < n0; i++) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n1,
                        (int)rk, (int)n2, 1.0f, X + (size_t)i * n1n2, (int)n2,
                        Cm, (int)rk, 0.0f, ws, (int)rk);
            float *mi = Mout + (size_t)i * rk;
            vDSP_vclr(mi, 1, rk);
            for (uint32_t j = 0u; j < n1; j++) {
                vDSP_vma(ws + (size_t)j * rk, 1, Bm + (size_t)j * rk, 1, mi, 1,
                         mi, 1, rk);
            }
        }
        return BM_OK;
    }
    case TCAND_MTTKRP_ACCEL_10C: {
        const uint32_t n0 = st.d0, n1 = st.d1, n2 = st.d2, rk = st.d3;
        const size_t n1n2 = (size_t)n1 * n2;
        const size_t ws_stride = st.mttkrp_slab_stride;
        const float *X = (const float *)st.b_a.contents;
        const float *Bm = (const float *)st.b_b.contents;
        const float *Cm = (const float *)st.b_c.contents;
        float *Mout = (float *)st.b_d.contents;
        float *ws_base = st.mttkrp_slab_ws;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
            uint32_t i0 =
                (uint32_t)(((uint64_t)n0 * part) / TENSOR_VS_CPU_PARTS);
            uint32_t i1 =
                (uint32_t)(((uint64_t)n0 * (part + 1u)) / TENSOR_VS_CPU_PARTS);
            float *ws = ws_base + part * ws_stride;
            for (uint32_t i = i0; i < i1; i++) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n1,
                            (int)rk, (int)n2, 1.0f, X + (size_t)i * n1n2,
                            (int)n2, Cm, (int)rk, 0.0f, ws, (int)rk);
                float *mi = Mout + (size_t)i * rk;
                vDSP_vclr(mi, 1, rk);
                for (uint32_t j = 0u; j < n1; j++) {
                    vDSP_vma(ws + (size_t)j * rk, 1, Bm + (size_t)j * rk, 1,
                             mi, 1, mi, 1, rk);
                }
            }
        });
        return BM_OK;
    }
    case TCAND_MTTKRP_ACCEL_FULL: {
        const uint32_t n0 = st.d0, n1 = st.d1, n2 = st.d2, rk = st.d3;
        const size_t n1r = (size_t)n1 * rk;
        const float *X = (const float *)st.b_a.contents;
        const float *Bm = (const float *)st.b_b.contents;
        const float *Cm = (const float *)st.b_c.contents;
        float *Mout = (float *)st.b_d.contents;
        float *Tbuf = st.mttkrp_full_ws;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)(n0 * n1),
                    (int)rk, (int)n2, 1.0f, X, (int)n2, Cm, (int)rk, 0.0f, Tbuf,
                    (int)rk);
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
            uint32_t i0 =
                (uint32_t)(((uint64_t)n0 * part) / TENSOR_VS_CPU_PARTS);
            uint32_t i1 =
                (uint32_t)(((uint64_t)n0 * (part + 1u)) / TENSOR_VS_CPU_PARTS);
            for (uint32_t i = i0; i < i1; i++) {
                const float *ti = Tbuf + (size_t)i * n1r;
                float *mi = Mout + (size_t)i * rk;
                vDSP_vclr(mi, 1, rk);
                for (uint32_t j = 0u; j < n1; j++) {
                    vDSP_vma(ti + (size_t)j * rk, 1, Bm + (size_t)j * rk, 1,
                             mi, 1, mi, 1, rk);
                }
            }
        });
        return BM_OK;
    }
    case TCAND_TTM_CBLAS_1T: {
        const uint32_t n0 = st.d0, n1 = st.d1, n2 = st.d2, rk = st.d3;
        const size_t n1n2 = (size_t)n1 * n2, rkn2 = (size_t)rk * n2;
        const float *X = (const float *)st.b_a.contents;
        const float *U = (const float *)st.b_b.contents;
        float *Y = (float *)st.b_c.contents;
        for (uint32_t i = 0u; i < n0; i++) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rk,
                        (int)n2, (int)n1, 1.0f, U, (int)n1,
                        X + (size_t)i * n1n2, (int)n2, 0.0f,
                        Y + (size_t)i * rkn2, (int)n2);
        }
        return BM_OK;
    }
    case TCAND_TTM_CBLAS_10C: {
        const uint32_t n0 = st.d0, n1 = st.d1, n2 = st.d2, rk = st.d3;
        const size_t n1n2 = (size_t)n1 * n2, rkn2 = (size_t)rk * n2;
        const float *X = (const float *)st.b_a.contents;
        const float *U = (const float *)st.b_b.contents;
        float *Y = (float *)st.b_c.contents;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)TENSOR_VS_CPU_PARTS, dq, ^(size_t part) {
            uint32_t i0 =
                (uint32_t)(((uint64_t)n0 * part) / TENSOR_VS_CPU_PARTS);
            uint32_t i1 =
                (uint32_t)(((uint64_t)n0 * (part + 1u)) / TENSOR_VS_CPU_PARTS);
            for (uint32_t i = i0; i < i1; i++) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rk,
                            (int)n2, (int)n1, 1.0f, U, (int)n1,
                            X + (size_t)i * n1n2, (int)n2, 0.0f,
                            Y + (size_t)i * rkn2, (int)n2);
            }
        });
        return BM_OK;
    }
    case TCAND_TTM_CBLAS_BWAY: {
        const uint32_t n0 = st.d0, n1 = st.d1, n2 = st.d2, rk = st.d3;
        const size_t n1n2 = (size_t)n1 * n2, rkn2 = (size_t)rk * n2;
        const float *X = (const float *)st.b_a.contents;
        const float *U = (const float *)st.b_b.contents;
        float *Y = (float *)st.b_c.contents;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)n0, dq, ^(size_t i) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rk,
                        (int)n2, (int)n1, 1.0f, U, (int)n1, X + i * n1n2,
                        (int)n2, 0.0f, Y + i * rkn2, (int)n2);
        });
        return BM_OK;
    }
    }
    return BM_ERR_ARG;
}

static bm_status trial_cand(BMVsTensorState *st, BMVsTensorCand *cand,
                            int use_event, double first_ns, double *median_ns)
{
    uint64_t wt0 = bm_cpu_now_ns();
    int w_iters = (first_ns > 5e7) ? 1 : 3;
    for (int w = 0; w < w_iters; w++) {
        bm_status rc = run_cand_once(st, cand, use_event);
        if (rc != BM_OK) {
            return rc;
        }
        if (bm_cpu_now_ns() - wt0 >= TENSOR_VS_TRIAL_WARM_NS) {
            break;
        }
    }
    double samples[TENSOR_VS_TRIAL_SAMPLES];
    int n_samp = (first_ns > 1.5e8) ? 3 : TENSOR_VS_TRIAL_SAMPLES;
    for (int s = 0; s < n_samp; s++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        samples[s] = (double)(t1 - t0);
    }
    *median_ns = tvs_median(samples, n_samp);
    return BM_OK;
}

static bm_status tensor_vs_sample(void *state, int side, uint32_t calls,
                                  uint64_t *ns)
{
    BMVsTensorState *st = (__bridge BMVsTensorState *)state;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc =
            (side == VS_OURS)
                ? run_ours_once(st)
                : run_cand_once(st, st.winner, st.winner.useEvent);
        if (rc != BM_OK) {
            return rc;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void tensor_vs_release(void *state)
{
    if (state != NULL) {
        @autoreleasepool {
            BMVsTensorState *st = (BMVsTensorState *)CFBridgingRelease(state);
            (void)st;
        }
    }
}

bm_status vs_tensor_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    tensor_vs_case which;
    int is_hetero = 0;
    int is_cpu = 0;

    if (strcmp(request->name, "gpu.tensor.permute.f32") == 0) {
        which = TENSOR_VS_GPU_PERMUTE_F32;
    } else if (strcmp(request->name, "gpu.tensor.bmm.f32") == 0) {
        which = TENSOR_VS_GPU_BMM_F32;
    } else if (strcmp(request->name, "tensor.hetero.bmm.f32") == 0) {
        which = TENSOR_VS_HETERO_BMM_F32;
        is_hetero = 1;
    } else if (strcmp(request->name, "cpu.tensor.bmm.f64") == 0) {
        which = TENSOR_VS_CPU_BMM_F64;
        is_cpu = 1;
    } else if (strcmp(request->name, "gpu.tensor.mttkrp.f32") == 0) {
        which = TENSOR_VS_GPU_MTTKRP_F32;
    } else if (strcmp(request->name, "tensor.hetero.ttm.f32") == 0) {
        which = TENSOR_VS_HETERO_TTM_F32;
        is_hetero = 1;
    } else {
        snprintf(message, message_size, "unknown tensor case %s",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != 4) {
        snprintf(message, message_size, "%s expects 4 dimensions (d0xd1xd2xd3)",
                 request->name);
        return BM_ERR_ARG;
    }
    uint32_t d0 = (uint32_t)request->dims[0];
    uint32_t d1 = (uint32_t)request->dims[1];
    uint32_t d2 = (uint32_t)request->dims[2];
    uint32_t d3 = (uint32_t)request->dims[3];
    if (d0 == 0u || d1 == 0u || d2 == 0u || d3 == 0u) {
        snprintf(message, message_size, "%s dimensions must be > 0",
                 request->name);
        return BM_ERR_ARG;
    }

    if (!is_cpu) {
        bm_status rc = open_tensor_metal(message, message_size);
        if (rc != BM_OK) {
            return rc;
        }
    }

    @autoreleasepool {
        BMVsTensorState *st = [BMVsTensorState new];
        st.which = which;
        st.isHetero = is_hetero;
        st.isCpu = is_cpu;
        st.d0 = d0;
        st.d1 = d1;
        st.d2 = d2;
        st.d3 = d3;

        tensor_ref_bundle ref = {0};
        double ideal_bytes = 0.0, ideal_flops = 0.0;
        NSMutableArray<BMVsTensorCand *> *cands = [NSMutableArray new];

        if (which == TENSOR_VS_GPU_PERMUTE_F32) {
            size_t total = (size_t)d0 * d1 * d2 * d3;
            st.pdesc = (bm_tensor_permute_desc){
                .ndim = 4u,
                .shape = {d0, d1, d2, d3},
                .perm = {0u, 2u, 1u, 3u},
            };
            st.o_a = tvs_new_shared(total * sizeof(float));
            st.o_b = tvs_new_shared(total * sizeof(float));
            st.b_a = tvs_new_shared(total * sizeof(float));
            st.b_b = tvs_new_shared(total * sizeof(float));
            if (st.o_a == nil || st.o_b == nil || st.b_a == nil ||
                st.b_b == nil) {
                snprintf(message, message_size,
                         "%s: Metal buffer allocation failed", request->name);
                return BM_ERR_MEMORY;
            }
            fill_f32_parallel((float *)st.o_a.contents, total,
                              0x109A0001ull ^ ((uint64_t)d0 << 16), 1.0);
            memcpy(st.b_a.contents, st.o_a.contents, total * sizeof(float));

            ref.count = total;
            ref.perm_ref = (float *)malloc(total * sizeof(float));
            if (ref.perm_ref == NULL) {
                snprintf(message, message_size,
                         "%s: reference buffer allocation failed",
                         request->name);
                return BM_ERR_MEMORY;
            }
            compute_ref_permute_f32(d0, d1, d2, d3,
                                    (const float *)st.o_a.contents,
                                    ref.perm_ref);

            bm_gpu_tensor *eng = NULL;
            bm_status rc = bm_gpu_tensor_create(
                (__bridge void *)g_tensor_dev, (__bridge void *)g_tensor_queue,
                BM_TENSOR_GPU, &eng, message, message_size);
            if (rc != BM_OK) {
                free_ref_bundle(&ref);
                return rc;
            }
            st.eng = eng;
            build_permute_cands(st, cands);
            ideal_bytes = 2.0 * (double)total * (double)sizeof(float);
            ideal_flops = 0.0;

        } else if (which == TENSOR_VS_GPU_BMM_F32 ||
                   which == TENSOR_VS_HETERO_BMM_F32) {
            const size_t mk = (size_t)d1 * d3;
            const size_t kn = (size_t)d3 * d2;
            const size_t mn = (size_t)d1 * d2;
            const size_t na = (size_t)d0 * mk;
            const size_t nb = (size_t)d0 * kn;
            const size_t nc = (size_t)d0 * mn;
            st.bdesc = (bm_tensor_bmm_desc){
                .batch = d0,
                .m = d1,
                .n = d2,
                .k = d3,
                .trans_a = 0u,
                .trans_b = 0u,
                .lda = d3,
                .ldb = d2,
                .ldc = d2,
                .stride_a = mk,
                .stride_b = kn,
                .stride_c = mn,
                .alpha = 1.0,
                .beta = 0.0,
            };
            st.o_a = tvs_new_shared(na * sizeof(float));
            st.o_b = tvs_new_shared(nb * sizeof(float));
            st.o_c = tvs_new_shared(nc * sizeof(float));
            st.b_a = tvs_new_shared(na * sizeof(float));
            st.b_b = tvs_new_shared(nb * sizeof(float));
            st.b_c = tvs_new_shared(nc * sizeof(float));
            if (st.o_a == nil || st.o_b == nil || st.o_c == nil ||
                st.b_a == nil || st.b_b == nil || st.b_c == nil) {
                snprintf(message, message_size,
                         "%s: Metal buffer allocation failed", request->name);
                return BM_ERR_MEMORY;
            }
            double sc = 1.0 / sqrt((double)d3);
            fill_f32_parallel((float *)st.o_a.contents, na, 0x109B0001ull, sc);
            fill_f32_parallel((float *)st.o_b.contents, nb, 0x109B0002ull, sc);
            memcpy(st.b_a.contents, st.o_a.contents, na * sizeof(float));
            memcpy(st.b_b.contents, st.o_b.contents, nb * sizeof(float));

            ref.count = nc;
            ref.val_ref = (double *)malloc(nc * sizeof(double));
            ref.abs_ref = (double *)malloc(nc * sizeof(double));
            if (ref.val_ref == NULL || ref.abs_ref == NULL) {
                snprintf(message, message_size,
                         "%s: reference buffer allocation failed",
                         request->name);
                free_ref_bundle(&ref);
                return BM_ERR_MEMORY;
            }
            if (!compute_ref_bmm_f32(d0, d1, d2, d3,
                                     (const float *)st.o_a.contents,
                                     (const float *)st.o_b.contents,
                                     ref.val_ref, ref.abs_ref)) {
                snprintf(message, message_size,
                         "%s: reference scratch allocation failed",
                         request->name);
                free_ref_bundle(&ref);
                return BM_ERR_MEMORY;
            }

            bm_gpu_tensor *eng = NULL;
            bm_status rc = bm_gpu_tensor_create(
                (__bridge void *)g_tensor_dev, (__bridge void *)g_tensor_queue,
                is_hetero ? BM_TENSOR_HETERO : BM_TENSOR_GPU, &eng, message,
                message_size);
            if (rc != BM_OK) {
                free_ref_bundle(&ref);
                return rc;
            }
            st.eng = eng;
            build_bmm_f32_cands(st, cands);
            ideal_flops = 2.0 * (double)d0 * (double)d1 * (double)d2 * (double)d3;
            ideal_bytes = (double)(na + nb + nc) * (double)sizeof(float);

        } else if (which == TENSOR_VS_CPU_BMM_F64) {
            const size_t mk = (size_t)d1 * d3;
            const size_t kn = (size_t)d3 * d2;
            const size_t mn = (size_t)d1 * d2;
            const size_t na = (size_t)d0 * mk;
            const size_t nb = (size_t)d0 * kn;
            const size_t nc = (size_t)d0 * mn;
            st.bdesc = (bm_tensor_bmm_desc){
                .batch = d0,
                .m = d1,
                .n = d2,
                .k = d3,
                .trans_a = 0u,
                .trans_b = 0u,
                .lda = d3,
                .ldb = d2,
                .ldc = d2,
                .stride_a = mk,
                .stride_b = kn,
                .stride_c = mn,
                .alpha = 1.0,
                .beta = 0.0,
            };
            st.o_ad = (double *)tvs_alloc_aligned(na * sizeof(double));
            st.o_bd = (double *)tvs_alloc_aligned(nb * sizeof(double));
            st.o_cd = (double *)tvs_alloc_aligned(nc * sizeof(double));
            st.b_ad = (double *)tvs_alloc_aligned(na * sizeof(double));
            st.b_bd = (double *)tvs_alloc_aligned(nb * sizeof(double));
            st.b_cd = (double *)tvs_alloc_aligned(nc * sizeof(double));
            if (st.o_ad == NULL || st.o_bd == NULL || st.o_cd == NULL ||
                st.b_ad == NULL || st.b_bd == NULL || st.b_cd == NULL) {
                snprintf(message, message_size, "%s: host allocation failed",
                         request->name);
                return BM_ERR_MEMORY;
            }
            double sc = 1.0 / sqrt((double)d3);
            fill_f64_parallel(st.o_ad, na, 0x109D0001ull, sc);
            fill_f64_parallel(st.o_bd, nb, 0x109D0002ull, sc);
            memcpy(st.b_ad, st.o_ad, na * sizeof(double));
            memcpy(st.b_bd, st.o_bd, nb * sizeof(double));

            ref.count = nc;
            ref.val_ref = (double *)malloc(nc * sizeof(double));
            ref.abs_ref = (double *)malloc(nc * sizeof(double));
            if (ref.val_ref == NULL || ref.abs_ref == NULL) {
                snprintf(message, message_size,
                         "%s: reference buffer allocation failed",
                         request->name);
                free_ref_bundle(&ref);
                return BM_ERR_MEMORY;
            }
            compute_ref_bmm_f64(d0, d1, d2, d3, st.o_ad, st.o_bd, ref.val_ref,
                                ref.abs_ref);
            build_bmm_f64_cands(cands);
            ideal_flops = 2.0 * (double)d0 * (double)d1 * (double)d2 * (double)d3;
            ideal_bytes = (double)(na + nb + nc) * (double)sizeof(double);

        } else if (which == TENSOR_VS_GPU_MTTKRP_F32) {
            const size_t nx = (size_t)d0 * d1 * d2;
            const size_t nb = (size_t)d1 * d3;
            const size_t nc = (size_t)d2 * d3;
            const size_t nm = (size_t)d0 * d3;
            st.mdesc = (bm_tensor_mttkrp_desc){
                .dim0 = d0,
                .dim1 = d1,
                .dim2 = d2,
                .rank = d3,
                .mode = 0u,
            };
            st.o_a = tvs_new_shared(nx * sizeof(float));
            st.o_b = tvs_new_shared(nb * sizeof(float));
            st.o_c = tvs_new_shared(nc * sizeof(float));
            st.o_d = tvs_new_shared(nm * sizeof(float));
            st.b_a = tvs_new_shared(nx * sizeof(float));
            st.b_b = tvs_new_shared(nb * sizeof(float));
            st.b_c = tvs_new_shared(nc * sizeof(float));
            st.b_d = tvs_new_shared(nm * sizeof(float));
            if (st.o_a == nil || st.o_b == nil || st.o_c == nil ||
                st.o_d == nil || st.b_a == nil || st.b_b == nil ||
                st.b_c == nil || st.b_d == nil) {
                snprintf(message, message_size,
                         "%s: Metal buffer allocation failed", request->name);
                return BM_ERR_MEMORY;
            }
            // Preallocate CPU Accelerate scratch outside timing (zero alloc!)
            size_t slab_stride = (((size_t)d1 * d3 + 31u) & ~(size_t)31u);
            st.mttkrp_slab_stride = slab_stride;
            st.mttkrp_slab_ws = (float *)tvs_alloc_aligned(
                (size_t)TENSOR_VS_CPU_PARTS * slab_stride * sizeof(float));
            if (st.mttkrp_slab_ws == NULL) {
                snprintf(message, message_size,
                         "%s: scratch buffer allocation failed", request->name);
                return BM_ERR_MEMORY;
            }
            uint64_t full_bytes =
                (uint64_t)d0 * (uint64_t)d1 * (uint64_t)d3 * sizeof(float);
            if (full_bytes <= (256ull << 20)) {
                st.mttkrp_full_ws = (float *)tvs_alloc_aligned((size_t)full_bytes);
            }

            fill_f32_parallel((float *)st.o_a.contents, nx, 0x109E0001ull, 0.5);
            fill_f32_parallel((float *)st.o_b.contents, nb, 0x109E0002ull, 0.5);
            fill_f32_parallel((float *)st.o_c.contents, nc, 0x109E0003ull, 0.5);
            memcpy(st.b_a.contents, st.o_a.contents, nx * sizeof(float));
            memcpy(st.b_b.contents, st.o_b.contents, nb * sizeof(float));
            memcpy(st.b_c.contents, st.o_c.contents, nc * sizeof(float));

            ref.count = nm;
            ref.val_ref = (double *)malloc(nm * sizeof(double));
            ref.abs_ref = (double *)malloc(nm * sizeof(double));
            if (ref.val_ref == NULL || ref.abs_ref == NULL) {
                snprintf(message, message_size,
                         "%s: reference buffer allocation failed",
                         request->name);
                free_ref_bundle(&ref);
                return BM_ERR_MEMORY;
            }
            if (!compute_ref_mttkrp_f32(d0, d1, d2, d3,
                                        (const float *)st.o_a.contents,
                                        (const float *)st.o_b.contents,
                                        (const float *)st.o_c.contents,
                                        ref.val_ref, ref.abs_ref)) {
                snprintf(message, message_size,
                         "%s: reference scratch allocation failed",
                         request->name);
                free_ref_bundle(&ref);
                return BM_ERR_MEMORY;
            }

            bm_gpu_tensor *eng = NULL;
            bm_status rc = bm_gpu_tensor_create(
                (__bridge void *)g_tensor_dev, (__bridge void *)g_tensor_queue,
                BM_TENSOR_GPU, &eng, message, message_size);
            if (rc != BM_OK) {
                free_ref_bundle(&ref);
                return rc;
            }
            st.eng = eng;
            build_mttkrp_cands(st, cands);
            ideal_flops = 2.0 * (double)d0 * (double)d1 * (double)d2 *
                              (double)d3 +
                          2.0 * (double)d0 * (double)d1 * (double)d3;
            ideal_bytes = (double)(nx + nb + nc + nm) * (double)sizeof(float);

        } else {
            // TENSOR_VS_HETERO_TTM_F32: 3D mode-1 TTM X[d0,d1,d2] x_1 U[d3,d1] -> Y[d0,d3,d2]
            const size_t nx = (size_t)d0 * d1 * d2;
            const size_t nu = (size_t)d3 * d1;
            const size_t ny = (size_t)d0 * d3 * d2;
            st.tdesc = (bm_tensor_ttm_desc){
                .ndim = 3u,
                .shape = {d0, d1, d2},
                .mode = 1u,
                .rank = d3,
            };
            st.o_a = tvs_new_shared(nx * sizeof(float));
            st.o_b = tvs_new_shared(nu * sizeof(float));
            st.o_c = tvs_new_shared(ny * sizeof(float));
            st.b_a = tvs_new_shared(nx * sizeof(float));
            st.b_b = tvs_new_shared(nu * sizeof(float));
            st.b_c = tvs_new_shared(ny * sizeof(float));
            if (st.o_a == nil || st.o_b == nil || st.o_c == nil ||
                st.b_a == nil || st.b_b == nil || st.b_c == nil) {
                snprintf(message, message_size,
                         "%s: Metal buffer allocation failed", request->name);
                return BM_ERR_MEMORY;
            }
            double sc = 1.0 / sqrt((double)d1);
            fill_f32_parallel((float *)st.o_a.contents, nx, 0x109F0001ull, sc);
            fill_f32_parallel((float *)st.o_b.contents, nu, 0x109F0002ull, sc);
            memcpy(st.b_a.contents, st.o_a.contents, nx * sizeof(float));
            memcpy(st.b_b.contents, st.o_b.contents, nu * sizeof(float));

            ref.count = ny;
            ref.val_ref = (double *)malloc(ny * sizeof(double));
            ref.abs_ref = (double *)malloc(ny * sizeof(double));
            if (ref.val_ref == NULL || ref.abs_ref == NULL) {
                snprintf(message, message_size,
                         "%s: reference buffer allocation failed",
                         request->name);
                free_ref_bundle(&ref);
                return BM_ERR_MEMORY;
            }
            if (!compute_ref_ttm_f32(d0, d1, d2, d3,
                                     (const float *)st.o_a.contents,
                                     (const float *)st.o_b.contents,
                                     ref.val_ref, ref.abs_ref)) {
                snprintf(message, message_size,
                         "%s: reference scratch allocation failed",
                         request->name);
                free_ref_bundle(&ref);
                return BM_ERR_MEMORY;
            }

            bm_gpu_tensor *eng = NULL;
            bm_status rc = bm_gpu_tensor_create(
                (__bridge void *)g_tensor_dev, (__bridge void *)g_tensor_queue,
                BM_TENSOR_HETERO, &eng, message, message_size);
            if (rc != BM_OK) {
                free_ref_bundle(&ref);
                return rc;
            }
            st.eng = eng;
            build_ttm_cands(st, cands);
            ideal_flops = 2.0 * (double)d0 * (double)d3 * (double)d1 * (double)d2;
            ideal_bytes = (double)(nx + nu + ny) * (double)sizeof(float);
        }

        // Pre-calibrate adaptive hetero split outside timing
        if (is_hetero) {
            for (int w = 0; w < 8; w++) {
                bm_status wr = run_ours_once(st);
                if (wr != BM_OK) {
                    snprintf(message, message_size,
                             "%s: hetero calibration failed: %s", request->name,
                             bm_status_str(wr));
                    free_ref_bundle(&ref);
                    return wr;
                }
            }
        }

        // Race all passing Apple candidates using shown_4g tie-breaking
        BMVsTensorCand *winner = nil;
        NSString *chosen_name = nil;
        double best_shown = INFINITY, best_wall = INFINITY;
        int chosen_idx = -1;
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32] = {0};
        double trial_shown[32] = {0};
        int trial_cnt = 0;

        for (BMVsTensorCand *cand in cands) {
            uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_cand_once(st, cand, 0);
            double first_ns = (double)(bm_cpu_now_ns() - t0);
            if (s != BM_OK) {
                continue;
            }

            int pass = 0;
            char chk[160] = {0};
            verify_tensor_side(st, &ref, VS_BASE, cand, 0, &pass, chk,
                               sizeof chk);
            if (!pass) {
                continue;
            }

            double wns = 0.0;
            s = trial_cand(st, cand, 0, first_ns, &wns);
            if (s != BM_OK) {
                continue;
            }

            double sh = tvs_shown_4g(wns);
            int idx = trial_cnt;
            if (trial_cnt < 31) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = wns;
                trial_shown[trial_cnt] = sh;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (sh < best_shown || (sh == best_shown && wns < best_wall)) {
                best_shown = sh;
                best_wall = wns;
                winner = cand;
                chosen_name = cand.name;
                chosen_idx = idx;
            }
        }

        if (winner == nil) {
            snprintf(message, message_size,
                     "%s: no Apple baseline candidate passed verification",
                     request->name);
            free_ref_bundle(&ref);
            return BM_ERR_METAL;
        }

        // Symmetric MTLSharedEvent (.ev) spin-wait trial on winning GPU baseline
        if (!winner.isCpu) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, best_wall, &ev_wall) == BM_OK) {
                NSString *ev_nm =
                    [NSString stringWithFormat:@"%@.ev", winner.name];
                double ev_sh = tvs_shown_4g(ev_wall);
                int ev_idx = trial_cnt;
                if (trial_cnt < 32) {
                    [trial_names addObject:ev_nm];
                    trial_walls[trial_cnt] = ev_wall;
                    trial_shown[trial_cnt] = ev_sh;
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
        st.winner = winner;

        // Clean final verified execution on BOTH sides (+ --corrupt check)
        bm_status rc = run_ours_once(st);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st.winner, st.winner.useEvent);
        }
        if (rc != BM_OK) {
            snprintf(message, message_size, "%s: final check run failed: %s",
                     request->name, bm_status_str(rc));
            free_ref_bundle(&ref);
            return rc;
        }

        verify_tensor_side(st, &ref, VS_OURS, nil, request->corrupt == VS_OURS,
                           &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                           sizeof pair->check[VS_OURS]);
        verify_tensor_side(st, &ref, VS_BASE, st.winner,
                           request->corrupt == VS_BASE,
                           &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                           sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);

        // Format trials string (< 192 bytes) with winner first, then sorted
        pair->trials[0] = '\0';
        int order[32];
        uint8_t used[32] = {0};
        int ord_cnt = 0;
        if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
            order[ord_cnt++] = chosen_idx;
            used[chosen_idx] = 1u;
        }
        int rem[32], rem_cnt = 0;
        for (int i = 0; i < trial_cnt; i++) {
            if (!used[i]) {
                rem[rem_cnt++] = i;
            }
        }
        for (int a = 0; a < rem_cnt; a++) {
            for (int b = a + 1; b < rem_cnt; b++) {
                int ia = rem[a], ib = rem[b];
                if (trial_shown[ib] < trial_shown[ia] ||
                    (trial_shown[ib] == trial_shown[ia] &&
                     trial_walls[ib] < trial_walls[ia])) {
                    rem[a] = ib;
                    rem[b] = ia;
                }
            }
        }
        for (int k = 0; k < rem_cnt; k++) {
            order[ord_cnt++] = rem[k];
        }
        size_t pos = 0u;
        for (int k = 0; k < ord_cnt; k++) {
            int idx = order[k];
            char entry[96];
            int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                pos == 0u ? "" : " ",
                                trial_names[(NSUInteger)idx].UTF8String,
                                trial_walls[idx]);
            if (elen <= 0 || (size_t)elen >= sizeof entry) {
                continue;
            }
            if (pos + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                pos += (size_t)elen;
            }
        }

        pair->state = (void *)CFBridgingRetain(st);
        pair->sample = tensor_vs_sample;
        pair->release = tensor_vs_release;
        free_ref_bundle(&ref);
        return BM_OK;
    }
}
