// SPDX-License-Identifier: Apache-2.0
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

#include <baremetal/rand.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define RAND_VS_GPU_TRIAL_SAMPLES 7
#define RAND_VS_GPU_TRIAL_WARM_NS 8000000ull
#define RAND_VS_CPU_TRIAL_SAMPLES 5
#define RAND_VS_CPU_TRIAL_WARM_NS 5000000ull
#define RAND_VS_SPIN_TIMEOUT_NS 30000000000ull
#define RAND_VS_MAX_CANDS 10
#define RAND_VS_CPU_THREADS 10u
#define RAND_VS_PI 3.14159265358979323846264338327950288
#define RAND_VS_SQRT1_2 0.70710678118654752440084436210484904

typedef enum rand_vs_case {
    RAND_VS_CPU_NORMAL = 0,
    RAND_VS_GPU_UNIFORM = 1,
    RAND_VS_GPU_NORMAL = 2,
    RAND_VS_HETERO_NORMAL = 3,
    RAND_VS_GPU_CATEGORICAL = 4,
    RAND_VS_GPU_MC_GBM = 5,
} rand_vs_case;

typedef enum rand_cand_kind {
    RC_BNNS_1T = 0,
    RC_BNNS_GCD = 1,
    RC_VFORCE_GCD = 2,
    RC_VDSP_GCD = 3,
    RC_CPU_NEON_MC = 4,
    RC_MPS_PHILOX = 5,
    RC_MPS_MTGP32 = 6,
    RC_MPSG_L1 = 7,
    RC_MPSG_L0 = 8,
    RC_MPSG_EX_L1 = 9,
    RC_MPSG_EX_L0 = 10,
    RC_MPSG_ICDF_L1 = 11,
    RC_MPSG_ICDF_EX_L1 = 12,
} rand_cand_kind;

static id<MTLDevice> g_rand_dev;
static id<MTLCommandQueue> g_rand_queue;
static id<MTLSharedEvent> g_rand_ev;
static uint64_t g_rand_sig;

static bm_status open_metal(char *message, size_t message_size)
{
    if (g_rand_dev != nil) {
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
    g_rand_dev = dev;
    g_rand_queue = q;
    g_rand_ev = ev;
    return BM_OK;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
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

static int is_gpu_cand(rand_cand_kind k)
{
    return k >= RC_MPS_PHILOX;
}

static bm_status wait_cmd_buf(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_rand_sig;
        [cb encodeSignalEvent:g_rand_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_rand_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > RAND_VS_SPIN_TIMEOUT_NS) {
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

static double norm_cdf(double x)
{
    return 0.5 * erfc(-x * RAND_VS_SQRT1_2);
}

static double black_scholes(const bm_rand_gbm_option *opt)
{
    const double spot = (double)opt->s0;
    const double k = (double)opt->strike;
    const double r = (double)opt->rate;
    const double sig = (double)opt->sigma;
    const double t = (double)opt->maturity;
    const double disc = exp(-r * t);
    if (sig == 0.0) {
        double fwd = spot * exp(r * t);
        return opt->is_put ? disc * (k > fwd ? k - fwd : 0.0)
                           : disc * (fwd > k ? fwd - k : 0.0);
    }
    const double vs = sig * sqrt(t);
    const double d1 = (log(spot / k) + (r + 0.5 * sig * sig) * t) / vs;
    const double d2 = d1 - vs;
    if (opt->is_put) {
        return k * disc * norm_cdf(-d2) - spot * norm_cdf(-d1);
    }
    return spot * norm_cdf(d1) - k * disc * norm_cdf(d2);
}

typedef struct rand_vs_state {
    rand_vs_case which;
    int corrupt;
    uint32_t calls;
    double tick_ns;

    // Dimensions
    size_t n;            // 1D element count (uniform / normal)
    uint32_t batch;      // categorical B
    uint32_t vocab;      // categorical V
    uint32_t n_options;  // mc_gbm options
    uint32_t n_paths;    // mc_gbm total paths (even)
    uint32_t n_steps;    // mc_gbm steps
    uint32_t mc_chunks;  // MPSGraph chunk count
    uint32_t mc_cpairs;  // MPSGraph antithetic pairs per chunk
    uint64_t seed;

    // Candidate list
    int cand_count;
    rand_cand_kind cands[RAND_VS_MAX_CANDS];
    const char *cand_names[RAND_VS_MAX_CANDS];
    int base_idx;
    int base_use_event;
    int ours_use_event;

    // Our engine
    bm_gpu_rand *gpu_eng;

    // CPU buffers (cpu.rand.normal.f32)
    float *cpu_out[2];

    // Accelerate BNNS / vForce / vDSP scratch
    BNNSRandomGenerator bnns_1t;
    BNNSRandomGenerator bnns_gcd[RAND_VS_CPU_THREADS];
    float *cat_bnns_out;     // B floats for BNNSRandomFillCategoricalFloat
    float *cat_vdsp_scratch; // RAND_VS_CPU_THREADS * V floats

    // Shared Metal buffers (GPU / HETERO cases)
    // Side 0 = base, Side 1 = ours. For 1D uniform/normal, gpu_out[0] is also
    // reused as host pointer for CPU base candidates (zero duplicate 1 GiB!).
    id<MTLBuffer> gpu_out[2];
    id<MTLBuffer> gpu_logits[2];
    id<MTLBuffer> gpu_opts[2];
    id<MTLBuffer> gpu_stderr;

    // Host copies of MC options & reference prices / stderr
    bm_rand_gbm_option *mc_opts;
    double *mc_ref_price;
    double *mc_ref_se;
    double *mc_cpu_price;
    double *mc_cpu_se;

    // Categorical reference expected score stats (exact pure-double softmax)
    double cat_exp_sum;
    double cat_var_sum;
    uint32_t *cat_ours_ref;

    // MPSMatrixRandom baselines
    MPSMatrixRandomPhilox *mps_phx;
    MPSMatrixRandomMTGP32 *mps_mtgp;
    MPSVector *mps_vec;

    // MPSGraph primary graph (Uniform, Box-Muller Normal, Categorical, MC GBM)
    MPSGraph *graph;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;

    // Secondary MPSGraph (InvCDF Normal for gpu.rand.normal.f32)
    MPSGraph *graph_icdf;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds_icdf;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results_icdf;
    MPSGraphExecutable *ex_icdf_l1;
    NSArray<MPSGraphTensorData *> *ex_icdf_in;
    NSArray<MPSGraphTensorData *> *ex_icdf_out;

    // Chunked MC GBM MPSGraph per-chunk feeds & output buffer
    id<MTLBuffer> mc_chunk_means_buf;
    NSMutableArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *>
        *mc_chunk_feeds;
    NSMutableArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *>
        *mc_chunk_results;
    NSMutableArray<NSArray<MPSGraphTensorData *> *> *mc_ex_l1_in;
    NSMutableArray<NSArray<MPSGraphTensorData *> *> *mc_ex_l1_out;
    NSMutableArray<NSArray<MPSGraphTensorData *> *> *mc_ex_l0_in;
    NSMutableArray<NSArray<MPSGraphTensorData *> *> *mc_ex_l0_out;
} rand_vs_state;

static void rand_vs_release(void *ptr)
{
    rand_vs_state *st = (rand_vs_state *)ptr;
    if (st == NULL) {
        return;
    }
    bm_gpu_rand_free(st->gpu_eng);
    if (st->bnns_1t != NULL) {
        BNNSDestroyRandomGenerator(st->bnns_1t);
    }
    for (uint32_t t = 0u; t < RAND_VS_CPU_THREADS; t++) {
        if (st->bnns_gcd[t] != NULL) {
            BNNSDestroyRandomGenerator(st->bnns_gcd[t]);
        }
    }
    free(st->cpu_out[0]);
    free(st->cpu_out[1]);
    free(st->cat_bnns_out);
    free(st->cat_vdsp_scratch);
    free(st->mc_opts);
    free(st->mc_ref_price);
    free(st->mc_ref_se);
    free(st->mc_cpu_price);
    free(st->mc_cpu_se);
    free(st->cat_ours_ref);
    for (int s = 0; s < 2; s++) {
        st->gpu_out[s] = nil;
        st->gpu_logits[s] = nil;
        st->gpu_opts[s] = nil;
    }
    st->gpu_stderr = nil;
    st->mps_phx = nil;
    st->mps_mtgp = nil;
    st->mps_vec = nil;
    st->graph = nil;
    st->feeds = nil;
    st->results = nil;
    st->ed_l1 = nil;
    st->ed_l0 = nil;
    st->ex_l1 = nil;
    st->ex_l0 = nil;
    st->ex_l1_in = nil;
    st->ex_l1_out = nil;
    st->ex_l0_in = nil;
    st->ex_l0_out = nil;
    st->graph_icdf = nil;
    st->feeds_icdf = nil;
    st->results_icdf = nil;
    st->ex_icdf_l1 = nil;
    st->ex_icdf_in = nil;
    st->ex_icdf_out = nil;
    st->mc_chunk_means_buf = nil;
    st->mc_chunk_feeds = nil;
    st->mc_chunk_results = nil;
    st->mc_ex_l1_in = nil;
    st->mc_ex_l1_out = nil;
    st->mc_ex_l0_in = nil;
    st->mc_ex_l0_out = nil;
    free(st);
}

// ---------------------------------------------------------------------------
// Apple CPU Base Runners (BNNSRandom, vForce Box-Muller, vDSP Categorical)
// ---------------------------------------------------------------------------

static void fill_bnns_normal_slice(BNNSRandomGenerator gen, float *dst,
                                   size_t count)
{
    if (count == 0u) {
        return;
    }
    BNNSNDArrayDescriptor desc = {0};
    desc.layout = BNNSDataLayoutVector;
    desc.size[0] = count;
    desc.stride[0] = 1u;
    desc.data = dst;
    desc.data_type = BNNSDataTypeFloat32;
    BNNSRandomFillNormalFloat(gen, &desc, 0.0f, 1.0f);
}

static void run_vforce_bm_gcd(rand_vs_state *st, float *out, size_t n)
{
    const uint32_t nt = RAND_VS_CPU_THREADS;
    dispatch_apply((size_t)nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
                     const size_t p0 = ((n * tid) / (size_t)nt) & ~31ull;
                     const size_t p1 =
                         (tid + 1u == (size_t)nt)
                             ? n
                             : ((n * (tid + 1u)) / (size_t)nt) & ~31ull;
                     if (p0 >= p1) {
                         return;
                     }
                     // L1-resident chunked Box-Muller via BNNS Uniform + vForce
                     enum { CHUNK = 2048 };
                     float u0[CHUNK];
                     float u1[CHUNK];
                     float rad[CHUNK];
                     float sn[CHUNK];
                     float cs[CHUNK];
                     BNNSRandomGenerator gen = st->bnns_gcd[tid];
                     size_t i = p0;
                     while (i < p1) {
                         size_t rem = p1 - i;
                         size_t pairs = rem >> 1;
                         if (pairs == 0u) {
                             pairs = 1u;
                         }
                         if (pairs > (size_t)CHUNK) {
                             pairs = (size_t)CHUNK;
                         }
                         BNNSNDArrayDescriptor d0 = {0};
                         d0.layout = BNNSDataLayoutVector;
                         d0.size[0] = pairs;
                         d0.stride[0] = 1u;
                         d0.data = u0;
                         d0.data_type = BNNSDataTypeFloat32;
                         BNNSRandomFillUniformFloat(gen, &d0, 1e-7f,
                                                    1.0f - 1e-7f);
                         BNNSNDArrayDescriptor d1 = d0;
                         d1.data = u1;
                         BNNSRandomFillUniformFloat(gen, &d1, 0.0f,
                                                    (float)(2.0 * RAND_VS_PI));
                         int np = (int)pairs;
                         vvlogf(rad, u0, &np);
                         float m2 = -2.0f;
                         vDSP_vsmul(rad, 1, &m2, rad, 1, (vDSP_Length)pairs);
                         vvsqrtf(rad, rad, &np);
                         vvsincosf(sn, cs, u1, &np);
                         vDSP_vmul(rad, 1, cs, 1, cs, 1, (vDSP_Length)pairs);
                         vDSP_vmul(rad, 1, sn, 1, sn, 1, (vDSP_Length)pairs);
                         size_t k = 0u;
                         for (; k < pairs && i + 1u < p1; k++, i += 2u) {
                             out[i] = cs[k];
                             out[i + 1u] = sn[k];
                         }
                         if (i < p1 && k < pairs) {
                             out[i++] = cs[k];
                         }
                     }
                   });
}

static void run_bnns_cat_gcd(rand_vs_state *st, const float *logits,
                             uint32_t *out)
{
    const uint32_t B = st->batch;
    const uint32_t V = st->vocab;
    const uint32_t nt = B < RAND_VS_CPU_THREADS ? B : RAND_VS_CPU_THREADS;
    float *fout = st->cat_bnns_out;
    dispatch_apply((size_t)nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
                     const uint32_t b0 = (uint32_t)((B * tid) / nt);
                     const uint32_t b1 = (uint32_t)((B * (tid + 1u)) / nt);
                     if (b0 >= b1) {
                         return;
                     }
                     const uint32_t rows = b1 - b0;
                     BNNSNDArrayDescriptor probs = {0};
                     probs.layout = BNNSDataLayout2DFirstMajor;
                     probs.size[0] = rows;
                     probs.size[1] = V;
                     probs.data = (void *)(logits + (size_t)b0 * (size_t)V);
                     probs.data_type = BNNSDataTypeFloat32;

                     BNNSNDArrayDescriptor dst = {0};
                     dst.layout = BNNSDataLayout2DFirstMajor;
                     dst.size[0] = rows;
                     dst.size[1] = 1u;
                     dst.data = fout + b0;
                     dst.data_type = BNNSDataTypeFloat32;

                     BNNSRandomFillCategoricalFloat(st->bnns_gcd[tid], &dst,
                                                    &probs, true);
                     for (uint32_t b = b0; b < b1; b++) {
                         float f = fout[b];
                         out[b] = (f >= 0.0f && f < (float)V) ? (uint32_t)f : 0u;
                     }
                   });
}

static void run_vdsp_cat_gcd(rand_vs_state *st, const float *logits,
                             uint32_t *out)
{
    const uint32_t B = st->batch;
    const uint32_t V = st->vocab;
    const uint32_t nt = B < RAND_VS_CPU_THREADS ? B : RAND_VS_CPU_THREADS;
    float *scratch = st->cat_vdsp_scratch;
    dispatch_apply((size_t)nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
                     const uint32_t b0 = (uint32_t)((B * tid) / nt);
                     const uint32_t b1 = (uint32_t)((B * (tid + 1u)) / nt);
                     float *tmp = scratch + tid * (size_t)V;
                     int nv = (int)V;
                     BNNSRandomGenerator gen = st->bnns_gcd[tid];
                     for (uint32_t b = b0; b < b1; b++) {
                         const float *row = logits + (size_t)b * (size_t)V;
                         float mx = 0.0f;
                         vDSP_maxv(row, 1, &mx, (vDSP_Length)V);
                         float neg_mx = -mx;
                         vDSP_vsadd(row, 1, &neg_mx, tmp, 1, (vDSP_Length)V);
                         vvexpf(tmp, tmp, &nv);
                         float sum = 0.0f;
                         vDSP_sve(tmp, 1, &sum, (vDSP_Length)V);
                         float u = 0.0f;
                         BNNSNDArrayDescriptor du = {0};
                         du.layout = BNNSDataLayoutVector;
                         du.size[0] = 1u;
                         du.stride[0] = 1u;
                         du.data = &u;
                         du.data_type = BNNSDataTypeFloat32;
                         BNNSRandomFillUniformFloat(gen, &du, 0.0f, sum);
                         float acc = 0.0f;
                         uint32_t pick = V - 1u;
                         for (uint32_t v = 0u; v < V; v++) {
                             acc += tmp[v];
                             if (acc >= u) {
                                 pick = v;
                                 break;
                             }
                         }
                         out[b] = pick;
                     }
                   });
}

// ---------------------------------------------------------------------------
// MPSGraph Helper Builders
// ---------------------------------------------------------------------------

static MPSGraphTensorData *make_philox_state_td(uint64_t ctr_hi, uint64_t seed,
                                                MPSShape *__strong *shape_out,
                                                MPSDataType *dtype_out)
{
    MPSGraph *ig = [[MPSGraph alloc] init];
    MPSGraphTensor *st =
        [ig randomPhiloxStateTensorWithCounterLow:0u
                                      counterHigh:(NSUInteger)ctr_hi
                                              key:(NSUInteger)seed
                                             name:nil];
    if (shape_out != NULL) {
        *shape_out = st.shape;
    }
    if (dtype_out != NULL) {
        *dtype_out = st.dataType;
    }
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res =
        [ig runWithMTLCommandQueue:g_rand_queue
                             feeds:@{}
                     targetTensors:@[ st ]
                  targetOperations:nil];
    return res[st];
}

static int compile_mpsg_pair(MPSGraph *graph,
                             NSDictionary<MPSGraphTensor *, MPSGraphTensorData *>
                                 *feeds,
                             NSArray<MPSGraphTensor *> *targets,
                             NSDictionary<MPSGraphTensor *, MPSGraphTensorData *>
                                 *res_map,
                             MPSGraphExecutable *__strong *ex_l1_out,
                             NSArray<MPSGraphTensorData *> *__strong *in_l1_out,
                             NSArray<MPSGraphTensorData *> *__strong *out_l1_out,
                             MPSGraphExecutable *__strong *ex_l0_out,
                             NSArray<MPSGraphTensorData *> *__strong *in_l0_out,
                             NSArray<MPSGraphTensorData *> *__strong *out_l0_out)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (MPSGraphTensor *t in feeds) {
        MPSGraphTensorData *td = feeds[t];
        ft[t] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                 dataType:td.dataType];
    }
    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_rand_dev];
    for (int e = 0; e < 2; e++) {
        if (e == 1 && ex_l0_out == NULL) {
            break;
        }
        MPSGraphCompilationDescriptor *cd =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd.optimizationLevel = (e == 0) ? MPSGraphOptimizationLevel1
                                        : MPSGraphOptimizationLevel0;
        MPSGraphExecutable *ex = [graph compileWithDevice:gdev
                                                    feeds:ft
                                            targetTensors:targets
                                         targetOperations:nil
                                    compilationDescriptor:cd];
        if (ex == nil) {
            continue;
        }
        NSMutableArray<MPSGraphTensorData *> *ins =
            [NSMutableArray arrayWithCapacity:ex.feedTensors.count];
        NSMutableArray<MPSGraphTensorData *> *outs =
            [NSMutableArray arrayWithCapacity:ex.targetTensors.count];
        int ok = 1;
        for (MPSGraphTensor *t in ex.feedTensors) {
            MPSGraphTensorData *td = feeds[t];
            if (td != nil) {
                [ins addObject:td];
            } else {
                ok = 0;
            }
        }
        for (MPSGraphTensor *t in ex.targetTensors) {
            MPSGraphTensorData *td = res_map[t];
            if (td != nil) {
                [outs addObject:td];
            } else {
                ok = 0;
            }
        }
        if (ok) {
            if (e == 0) {
                *ex_l1_out = ex;
                *in_l1_out = ins;
                *out_l1_out = outs;
            } else {
                *ex_l0_out = ex;
                *in_l0_out = ins;
                *out_l0_out = outs;
            }
        }
    }
    return 1;
}

static bm_status build_mpsg_1d_random(
    rand_vs_state *st, int is_normal, int is_icdf, MPSGraph *__strong *g_out,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *__strong *feeds_out,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *__strong *res_out,
    MPSGraphExecutable *__strong *ex1_out,
    NSArray<MPSGraphTensorData *> *__strong *in1_out,
    NSArray<MPSGraphTensorData *> *__strong *out1_out,
    MPSGraphExecutable *__strong *ex0_out,
    NSArray<MPSGraphTensorData *> *__strong *in0_out,
    NSArray<MPSGraphTensorData *> *__strong *out0_out)
{
    @autoreleasepool {
        MPSShape *sshape = nil;
        MPSDataType sdtype = MPSDataTypeInt32;
        MPSGraphTensorData *std =
            make_philox_state_td(0ull, st->seed, &sshape, &sdtype);
        if (std == nil) {
            return BM_ERR_METAL;
        }
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *st_ph = [g placeholderWithShape:sshape
                                               dataType:sdtype
                                                   name:@"state"];
        MPSGraphRandomOpDescriptor *rd = [MPSGraphRandomOpDescriptor
            descriptorWithDistribution:(is_normal
                                            ? MPSGraphRandomDistributionNormal
                                            : MPSGraphRandomDistributionUniform)
                              dataType:MPSDataTypeFloat32];
        if (is_normal) {
            rd.mean = 0.0f;
            rd.standardDeviation = 1.0f;
            rd.samplingMethod = is_icdf ? MPSGraphRandomNormalSamplingInvCDF
                                        : MPSGraphRandomNormalSamplingBoxMuller;
        } else {
            rd.min = 0.0f;
            rd.max = 1.0f;
        }
        NSArray<MPSGraphTensor *> *pair =
            [g randomTensorWithShape:@[ @(st->n) ]
                          descriptor:rd
                         stateTensor:st_ph
                                name:@"rand"];
        MPSGraphTensor *vals = pair[0];
        MPSGraphTensorData *out_td =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->gpu_out[VS_BASE]
                                                    shape:@[ @(st->n) ]
                                                 dataType:MPSDataTypeFloat32];
        NSDictionary *feeds = @{st_ph : std};
        NSDictionary *res = @{vals : out_td};
        compile_mpsg_pair(g, feeds, @[ vals ], res, ex1_out, in1_out, out1_out,
                          ex0_out, in0_out, out0_out);
        *g_out = g;
        *feeds_out = feeds;
        *res_out = res;
        return BM_OK;
    }
}

static bm_status build_mpsg_categorical(rand_vs_state *st)
{
    @autoreleasepool {
        MPSShape *sshape = nil;
        MPSDataType sdtype = MPSDataTypeInt32;
        MPSGraphTensorData *std =
            make_philox_state_td(0ull, st->seed, &sshape, &sdtype);
        if (std == nil) {
            return BM_ERR_METAL;
        }
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *st_ph = [g placeholderWithShape:sshape
                                               dataType:sdtype
                                                   name:@"state"];
        MPSShape *lshape = @[ @(st->batch), @(st->vocab) ];
        MPSGraphTensor *l_ph = [g placeholderWithShape:lshape
                                              dataType:MPSDataTypeFloat32
                                                  name:@"logits"];
        MPSGraphRandomOpDescriptor *rd = [MPSGraphRandomOpDescriptor
            descriptorWithDistribution:MPSGraphRandomDistributionUniform
                              dataType:MPSDataTypeFloat32];
        rd.min = 0.0f;
        rd.max = 1.0f;
        MPSGraphTensor *u =
            [g randomTensorWithShape:lshape
                          descriptor:rd
                         stateTensor:st_ph
                                name:@"u"][0];
        MPSGraphTensor *eps_lo = [g constantWithScalar:1e-7
                                              dataType:MPSDataTypeFloat32];
        MPSGraphTensor *eps_hi = [g constantWithScalar:1.0 - 1e-7
                                              dataType:MPSDataTypeFloat32];
        MPSGraphTensor *uc = [g clampWithTensor:u
                                 minValueTensor:eps_lo
                                 maxValueTensor:eps_hi
                                           name:@"uc"];
        MPSGraphTensor *neg_log_u =
            [g negativeWithTensor:[g logarithmWithTensor:uc name:nil] name:nil];
        MPSGraphTensor *gumbel =
            [g negativeWithTensor:[g logarithmWithTensor:neg_log_u name:nil]
                             name:@"gumbel"];
        MPSGraphTensor *scores = [g additionWithPrimaryTensor:l_ph
                                              secondaryTensor:gumbel
                                                         name:@"scores"];
        MPSGraphTensor *amax = [g reductionArgMaximumWithTensor:scores
                                                           axis:1
                                                           name:@"amax"];
        MPSGraphTensor *flat = [g reshapeTensor:amax
                                      withShape:@[ @(st->batch) ]
                                           name:@"flat"];
        MPSGraphTensor *out_u32 = [g castTensor:flat
                                         toType:MPSDataTypeUInt32
                                           name:@"out"];

        MPSGraphTensorData *l_td =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->gpu_logits[VS_BASE]
                                                    shape:lshape
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *o_td =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->gpu_out[VS_BASE]
                                                    shape:@[ @(st->batch) ]
                                                 dataType:MPSDataTypeUInt32];
        st->graph = g;
        st->feeds = @{st_ph : std, l_ph : l_td};
        st->results = @{out_u32 : o_td};
        compile_mpsg_pair(g, st->feeds, @[ out_u32 ], st->results, &st->ex_l1,
                          &st->ex_l1_in, &st->ex_l1_out, &st->ex_l0,
                          &st->ex_l0_in, &st->ex_l0_out);
        return BM_OK;
    }
}

static uint32_t choose_mc_chunk_pairs(uint32_t n_opt, uint32_t total_pairs,
                                      uint32_t n_steps)
{
    // Cap materialized [n_opt, chunk_pairs, n_steps] Z tensor to <= 32 MiB
    // (8M float32s) so MPSGraph stays fast in unified memory without OOM.
    const uint64_t max_elems = 8ull * 1024ull * 1024ull;
    const uint64_t per_pair = (uint64_t)n_opt * (uint64_t)n_steps;
    uint64_t cap = (per_pair > 0ull) ? (max_elems / per_pair) : total_pairs;
    if (cap == 0ull) {
        cap = 1ull;
    }
    if (cap >= (uint64_t)total_pairs) {
        return total_pairs;
    }
    // Prefer an exact divisor of total_pairs in [cap/2, cap] so every chunk
    // shares one full-occupancy MPSGraph; if total_pairs has no large divisor
    // (e.g. prime), balance nc chunks of ceil(total_pairs / nc) pairs each.
    const uint32_t min_d = (uint32_t)(cap >> 1);
    for (uint32_t d = (uint32_t)cap; d >= (min_d > 1u ? min_d : 1u); d--) {
        if ((total_pairs % d) == 0u) {
            return d;
        }
    }
    const uint32_t nc = (uint32_t)(((uint64_t)total_pairs + cap - 1ull) / cap);
    return (total_pairs + nc - 1u) / nc;
}

static bm_status build_mpsg_mc_gbm(rand_vs_state *st)
{
    @autoreleasepool {
        const uint32_t O = st->n_options;
        const uint32_t M = (st->n_paths + 1u) >> 1; // antithetic pairs
        const uint32_t T = st->n_steps;
        const uint32_t cp = choose_mc_chunk_pairs(O, M, T);
        const uint32_t nc = (M + cp - 1u) / cp;
        st->mc_cpairs = cp;
        st->mc_chunks = nc;

        MPSShape *sshape = nil;
        MPSDataType sdtype = MPSDataTypeInt32;
        NSMutableArray<MPSGraphTensorData *> *state_tds =
            [NSMutableArray arrayWithCapacity:nc];
        for (uint32_t c = 0u; c < nc; c++) {
            MPSGraphTensorData *std =
                make_philox_state_td((uint64_t)c, st->seed,
                                     c == 0u ? &sshape : NULL,
                                     c == 0u ? &sdtype : NULL);
            if (std == nil) {
                return BM_ERR_METAL;
            }
            [state_tds addObject:std];
        }

        // Precompute constant per-option [O, 1, 1] and [O, 1] arrays
        float *a_s0 = (float *)malloc(O * sizeof(float));
        float *a_k = (float *)malloc(O * sizeof(float));
        float *a_drift = (float *)malloc(O * sizeof(float));
        float *a_vol = (float *)malloc(O * sizeof(float));
        float *a_disc = (float *)malloc(O * sizeof(float));
        float *a_put = (float *)malloc(O * sizeof(float));
        float *a_asian = (float *)malloc(O * sizeof(float));
        if (!a_s0 || !a_k || !a_drift || !a_vol || !a_disc || !a_put ||
            !a_asian) {
            free(a_s0);
            free(a_k);
            free(a_drift);
            free(a_vol);
            free(a_disc);
            free(a_put);
            free(a_asian);
            return BM_ERR_MEMORY;
        }
        for (uint32_t o = 0u; o < O; o++) {
            const bm_rand_gbm_option *op = &st->mc_opts[o];
            double dt = (double)op->maturity / (double)T;
            a_s0[o] = op->s0;
            a_k[o] = op->strike;
            a_drift[o] =
                (float)(((double)op->rate - 0.5 * op->sigma * op->sigma) * dt);
            a_vol[o] = (float)((double)op->sigma * sqrt(dt));
            a_disc[o] = (float)exp(-(double)op->rate * (double)op->maturity);
            a_put[o] = op->is_put ? 1.0f : 0.0f;
            a_asian[o] = op->is_asian ? 1.0f : 0.0f;
        }

        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *st_ph = [g placeholderWithShape:sshape
                                               dataType:sdtype
                                                   name:@"state"];
        NSData *d_s0 = [NSData dataWithBytes:a_s0 length:O * sizeof(float)];
        NSData *d_k = [NSData dataWithBytes:a_k length:O * sizeof(float)];
        NSData *d_dr = [NSData dataWithBytes:a_drift length:O * sizeof(float)];
        NSData *d_vl = [NSData dataWithBytes:a_vol length:O * sizeof(float)];
        NSData *d_ds = [NSData dataWithBytes:a_disc length:O * sizeof(float)];
        NSData *d_pt = [NSData dataWithBytes:a_put length:O * sizeof(float)];
        NSData *d_as = [NSData dataWithBytes:a_asian length:O * sizeof(float)];
        free(a_s0);
        free(a_k);
        free(a_drift);
        free(a_vol);
        free(a_disc);
        free(a_put);
        free(a_asian);

        MPSShape *o11 = @[ @(O), @1, @1 ];
        MPSShape *o1 = @[ @(O), @1 ];
        MPSGraphTensor *t_s0 = [g constantWithData:d_s0
                                             shape:o11
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_k = [g constantWithData:d_k
                                            shape:o1
                                         dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_dr = [g constantWithData:d_dr
                                             shape:o11
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_vl = [g constantWithData:d_vl
                                             shape:o11
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_ds = [g constantWithData:d_ds
                                             shape:o1
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_pt = [g constantWithData:d_pt
                                             shape:o1
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_as = [g constantWithData:d_as
                                             shape:o1
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_zero = [g constantWithScalar:0.0
                                              dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_half = [g constantWithScalar:0.5
                                              dataType:MPSDataTypeFloat32];
        MPSGraphTensor *is_put_b =
            [g greaterThanWithPrimaryTensor:t_pt
                            secondaryTensor:t_zero
                                       name:nil];
        MPSGraphTensor *is_asian_b =
            [g greaterThanWithPrimaryTensor:t_as
                            secondaryTensor:t_zero
                                       name:nil];

        MPSGraphRandomOpDescriptor *rd = [MPSGraphRandomOpDescriptor
            descriptorWithDistribution:MPSGraphRandomDistributionNormal
                              dataType:MPSDataTypeFloat32];
        rd.mean = 0.0f;
        rd.standardDeviation = 1.0f;
        rd.samplingMethod = MPSGraphRandomNormalSamplingBoxMuller;

        MPSShape *zshape = @[ @(O), @(cp), @(T) ];
        MPSGraphTensor *z =
            [g randomTensorWithShape:zshape
                          descriptor:rd
                         stateTensor:st_ph
                                name:@"z"][0];
        MPSGraphTensor *vz = [g multiplicationWithPrimaryTensor:z
                                                secondaryTensor:t_vl
                                                           name:nil];
        MPSGraphTensor *dlog_p = [g additionWithPrimaryTensor:t_dr
                                              secondaryTensor:vz
                                                         name:nil];
        MPSGraphTensor *dlog_m = [g subtractionWithPrimaryTensor:t_dr
                                                 secondaryTensor:vz
                                                            name:nil];
        MPSGraphTensor *log_p = [g cumulativeSumWithTensor:dlog_p
                                                      axis:2
                                                 exclusive:NO
                                                   reverse:NO
                                                      name:nil];
        MPSGraphTensor *log_m = [g cumulativeSumWithTensor:dlog_m
                                                      axis:2
                                                 exclusive:NO
                                                   reverse:NO
                                                      name:nil];
        MPSGraphTensor *sp = [g multiplicationWithPrimaryTensor:t_s0
                                                secondaryTensor:[g exponentWithTensor:log_p name:nil]
                                                           name:nil];
        MPSGraphTensor *sm = [g multiplicationWithPrimaryTensor:t_s0
                                                secondaryTensor:[g exponentWithTensor:log_m name:nil]
                                                           name:nil];
        MPSGraphTensor *as_p =
            [g reshapeTensor:[g meanOfTensor:sp axes:@[ @2 ] name:nil]
                   withShape:@[ @(O), @(cp) ]
                        name:nil];
        MPSGraphTensor *as_m =
            [g reshapeTensor:[g meanOfTensor:sm axes:@[ @2 ] name:nil]
                   withShape:@[ @(O), @(cp) ]
                        name:nil];
        MPSGraphTensor *eu_p =
            [g reshapeTensor:[g sliceTensor:sp
                                  dimension:2
                                      start:(NSInteger)(T - 1u)
                                     length:1
                                       name:nil]
                   withShape:@[ @(O), @(cp) ]
                        name:nil];
        MPSGraphTensor *eu_m =
            [g reshapeTensor:[g sliceTensor:sm
                                  dimension:2
                                      start:(NSInteger)(T - 1u)
                                     length:1
                                       name:nil]
                   withShape:@[ @(O), @(cp) ]
                        name:nil];
        MPSGraphTensor *vp = [g selectWithPredicateTensor:is_asian_b
                                      truePredicateTensor:as_p
                                     falsePredicateTensor:eu_p
                                                     name:nil];
        MPSGraphTensor *vm = [g selectWithPredicateTensor:is_asian_b
                                      truePredicateTensor:as_m
                                     falsePredicateTensor:eu_m
                                                     name:nil];
        MPSGraphTensor *diff_p =
            [g selectWithPredicateTensor:is_put_b
                     truePredicateTensor:[g subtractionWithPrimaryTensor:t_k
                                                         secondaryTensor:vp
                                                                    name:nil]
                    falsePredicateTensor:[g subtractionWithPrimaryTensor:vp
                                                         secondaryTensor:t_k
                                                                    name:nil]
                                    name:nil];
        MPSGraphTensor *diff_m =
            [g selectWithPredicateTensor:is_put_b
                     truePredicateTensor:[g subtractionWithPrimaryTensor:t_k
                                                         secondaryTensor:vm
                                                                    name:nil]
                    falsePredicateTensor:[g subtractionWithPrimaryTensor:vm
                                                         secondaryTensor:t_k
                                                                    name:nil]
                                    name:nil];
        MPSGraphTensor *pay_p =
            [g maximumWithPrimaryTensor:diff_p secondaryTensor:t_zero name:nil];
        MPSGraphTensor *pay_m =
            [g maximumWithPrimaryTensor:diff_m secondaryTensor:t_zero name:nil];
        MPSGraphTensor *avg_pay = [g
            multiplicationWithPrimaryTensor:t_half
                            secondaryTensor:[g additionWithPrimaryTensor:pay_p
                                                         secondaryTensor:pay_m
                                                                    name:nil]
                                       name:nil];
        MPSGraphTensor *disc_pay = [g multiplicationWithPrimaryTensor:t_ds
                                                      secondaryTensor:avg_pay
                                                                 name:nil];
        MPSGraphTensor *chunk_mean =
            [g reshapeTensor:[g meanOfTensor:disc_pay axes:@[ @1 ] name:nil]
                   withShape:@[ @(O) ]
                        name:@"chunk_mean"];

        const size_t chunk_stride = ((size_t)O * sizeof(float) + 255u) & ~255u;
        st->mc_chunk_means_buf =
            [g_rand_dev newBufferWithLength:(size_t)nc * chunk_stride
                                    options:MTLResourceStorageModeShared];
        if (st->mc_chunk_means_buf == nil) {
            return BM_ERR_MEMORY;
        }

        // Compile once using chunk 0 shape, then bind per-chunk tensor data.
        MPSGraphTensorData *out0 = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->mc_chunk_means_buf
                        shape:@[ @(O) ]
                     dataType:MPSDataTypeFloat32];
        st->graph = g;
        NSDictionary *feeds0 = @{st_ph : state_tds[0]};
        NSDictionary *res0 = @{chunk_mean : out0};
        compile_mpsg_pair(g, feeds0, @[ chunk_mean ], res0, &st->ex_l1,
                          &st->ex_l1_in, &st->ex_l1_out, &st->ex_l0,
                          &st->ex_l0_in, &st->ex_l0_out);

        st->mc_chunk_feeds = [NSMutableArray arrayWithCapacity:nc];
        st->mc_chunk_results = [NSMutableArray arrayWithCapacity:nc];
        st->mc_ex_l1_in = [NSMutableArray arrayWithCapacity:nc];
        st->mc_ex_l1_out = [NSMutableArray arrayWithCapacity:nc];
        st->mc_ex_l0_in = [NSMutableArray arrayWithCapacity:nc];
        st->mc_ex_l0_out = [NSMutableArray arrayWithCapacity:nc];

        for (uint32_t c = 0u; c < nc; c++) {
            id<MTLBuffer> sub_buf =
                (c == 0u)
                    ? st->mc_chunk_means_buf
                    : [g_rand_dev
                          newBufferWithBytesNoCopy:(uint8_t *)st->mc_chunk_means_buf
                                                       .contents +
                                                   (size_t)c * chunk_stride
                                            length:chunk_stride
                                           options:MTLResourceStorageModeShared
                                       deallocator:nil];
            // Fallback to individual tiny shared buffer if BytesNoCopy fails
            // alignment (chunk_stride is 256B, page size is 16KiB on arm64).
            if (sub_buf == nil) {
                sub_buf = [g_rand_dev
                    newBufferWithLength:chunk_stride
                                options:MTLResourceStorageModeShared];
            }
            if (sub_buf == nil) {
                return BM_ERR_MEMORY;
            }
            MPSGraphTensorData *otd = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:sub_buf
                            shape:@[ @(O) ]
                         dataType:MPSDataTypeFloat32];
            NSDictionary *fdict = @{st_ph : state_tds[c]};
            NSDictionary *rdict = @{chunk_mean : otd};
            [st->mc_chunk_feeds addObject:fdict];
            [st->mc_chunk_results addObject:rdict];
            if (st->ex_l1 != nil) {
                [st->mc_ex_l1_in addObject:@[ state_tds[c] ]];
                [st->mc_ex_l1_out addObject:@[ otd ]];
            }
            if (st->ex_l0 != nil) {
                [st->mc_ex_l0_in addObject:@[ state_tds[c] ]];
                [st->mc_ex_l0_out addObject:@[ otd ]];
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Execution Helpers (Base & Ours)
// ---------------------------------------------------------------------------

static bm_status run_base_once(rand_vs_state *st, int ci, int use_event)
{
    const rand_cand_kind k = st->cands[ci];
    if (k == RC_BNNS_1T) {
        float *out = (st->which == RAND_VS_CPU_NORMAL)
                         ? st->cpu_out[VS_BASE]
                         : (float *)st->gpu_out[VS_BASE].contents;
        fill_bnns_normal_slice(st->bnns_1t, out, st->n);
        return BM_OK;
    }
    if (k == RC_BNNS_GCD) {
        if (st->which == RAND_VS_GPU_CATEGORICAL) {
            run_bnns_cat_gcd(st, (const float *)st->gpu_logits[VS_BASE].contents,
                             (uint32_t *)st->gpu_out[VS_BASE].contents);
            return BM_OK;
        }
        float *out = (st->which == RAND_VS_CPU_NORMAL)
                         ? st->cpu_out[VS_BASE]
                         : (float *)st->gpu_out[VS_BASE].contents;
        const size_t n = st->n;
        const uint32_t nt = RAND_VS_CPU_THREADS;
        dispatch_apply(
            (size_t)nt,
            dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
            ^(size_t tid) {
              const size_t p0 = ((n * tid) / (size_t)nt) & ~31ull;
              const size_t p1 =
                  (tid + 1u == (size_t)nt)
                      ? n
                      : ((n * (tid + 1u)) / (size_t)nt) & ~31ull;
              fill_bnns_normal_slice(st->bnns_gcd[tid], out + p0, p1 - p0);
            });
        return BM_OK;
    }
    if (k == RC_VFORCE_GCD) {
        run_vforce_bm_gcd(st, st->cpu_out[VS_BASE], st->n);
        return BM_OK;
    }
    if (k == RC_VDSP_GCD) {
        run_vdsp_cat_gcd(st, (const float *)st->gpu_logits[VS_BASE].contents,
                         (uint32_t *)st->gpu_out[VS_BASE].contents);
        return BM_OK;
    }
    if (k == RC_CPU_NEON_MC) {
        bm_rand_mc_gbm_desc md = {.n_options = st->n_options,
                                  .n_paths = st->n_paths,
                                  .n_steps = st->n_steps,
                                  .seed = st->seed,
                                  .offset = 0ull,
                                  .flags = BM_RAND_MC_ANTITHETIC};
        bm_status rc = bm_cpu_rand_mc_gbm(&md, st->mc_opts, st->mc_cpu_price,
                                          st->mc_cpu_se, 0u);
        if (rc == BM_OK) {
            float *dst = (float *)st->gpu_out[VS_BASE].contents;
            for (uint32_t o = 0u; o < st->n_options; o++) {
                dst[o] = (float)st->mc_cpu_price[o];
            }
        }
        return rc;
    }

    @autoreleasepool {
        if (k == RC_MPS_PHILOX || k == RC_MPS_MTGP32) {
            id<MTLCommandBuffer> cb = [g_rand_queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            if (k == RC_MPS_PHILOX) {
                [st->mps_phx encodeToCommandBuffer:cb
                                 destinationVector:st->mps_vec];
            } else {
                [st->mps_mtgp encodeToCommandBuffer:cb
                                  destinationVector:st->mps_vec];
            }
            return wait_cmd_buf(cb, use_event);
        }

        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_rand_queue];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        if (st->which == RAND_VS_GPU_MC_GBM) {
            for (uint32_t c = 0u; c < st->mc_chunks; c++) {
                if (k == RC_MPSG_L1 || k == RC_MPSG_L0) {
                    [st->graph
                        encodeToCommandBuffer:mcb
                                        feeds:st->mc_chunk_feeds[c]
                             targetOperations:nil
                            resultsDictionary:st->mc_chunk_results[c]
                          executionDescriptor:(k == RC_MPSG_L1 ? st->ed_l1
                                                               : st->ed_l0)];
                } else if (k == RC_MPSG_EX_L1) {
                    [st->ex_l1 encodeToCommandBuffer:mcb
                                         inputsArray:st->mc_ex_l1_in[c]
                                        resultsArray:st->mc_ex_l1_out[c]
                                 executionDescriptor:nil];
                } else {
                    [st->ex_l0 encodeToCommandBuffer:mcb
                                         inputsArray:st->mc_ex_l0_in[c]
                                        resultsArray:st->mc_ex_l0_out[c]
                                 executionDescriptor:nil];
                }
            }
            bm_status rc = wait_cmd_buf(mcb, use_event);
            if (rc != BM_OK) {
                return rc;
            }
            // Average the nc chunk means into gpu_out[VS_BASE] in pure double
            const uint32_t O = st->n_options;
            double acc[64];
            for (uint32_t o = 0u; o < O && o < 64u; o++) {
                acc[o] = 0.0;
            }
            for (uint32_t c = 0u; c < st->mc_chunks; c++) {
                MPSGraphTensorData *otd =
                    st->mc_chunk_results[c].allValues.firstObject;
                float tmp[64];
                [otd.mpsndarray readBytes:tmp strideBytes:NULL];
                for (uint32_t o = 0u; o < O && o < 64u; o++) {
                    acc[o] += (double)tmp[o];
                }
            }
            float *dst = (float *)st->gpu_out[VS_BASE].contents;
            const double inv_nc = 1.0 / (double)st->mc_chunks;
            for (uint32_t o = 0u; o < O && o < 64u; o++) {
                dst[o] = (float)(acc[o] * inv_nc);
            }
            return BM_OK;
        }

        if (k == RC_MPSG_L1 || k == RC_MPSG_L0) {
            [st->graph encodeToCommandBuffer:mcb
                                       feeds:st->feeds
                            targetOperations:nil
                           resultsDictionary:st->results
                         executionDescriptor:(k == RC_MPSG_L1 ? st->ed_l1
                                                              : st->ed_l0)];
        } else if (k == RC_MPSG_EX_L1) {
            [st->ex_l1 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_l1_in
                                resultsArray:st->ex_l1_out
                         executionDescriptor:nil];
        } else if (k == RC_MPSG_EX_L0) {
            [st->ex_l0 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_l0_in
                                resultsArray:st->ex_l0_out
                         executionDescriptor:nil];
        } else if (k == RC_MPSG_ICDF_L1) {
            [st->graph_icdf encodeToCommandBuffer:mcb
                                            feeds:st->feeds_icdf
                                 targetOperations:nil
                                resultsDictionary:st->results_icdf
                              executionDescriptor:st->ed_l1];
        } else if (k == RC_MPSG_ICDF_EX_L1) {
            [st->ex_icdf_l1 encodeToCommandBuffer:mcb
                                      inputsArray:st->ex_icdf_in
                                     resultsArray:st->ex_icdf_out
                              executionDescriptor:nil];
        } else {
            return BM_ERR_ARG;
        }
        return wait_cmd_buf(mcb, use_event);
    }
}

static bm_status run_ours_once(rand_vs_state *st, int use_event)
{
    if (st->which == RAND_VS_CPU_NORMAL) {
        bm_rand_normal_desc nd = {.dtype = BM_RAND_F32,
                                  .count = (uint64_t)st->n,
                                  .seed = st->seed,
                                  .offset = 0ull,
                                  .mean = 0.0,
                                  .stddev = 1.0};
        return bm_cpu_rand_normal(&nd, st->cpu_out[VS_OURS], 0u);
    }
    if (st->which == RAND_VS_HETERO_NORMAL) {
        bm_rand_normal_desc nd = {.dtype = BM_RAND_F32,
                                  .count = (uint64_t)st->n,
                                  .seed = st->seed,
                                  .offset = 0ull,
                                  .mean = 0.0,
                                  .stddev = 1.0};
        return bm_gpu_rand_normal(st->gpu_eng, &nd,
                                  (__bridge void *)st->gpu_out[VS_OURS], NULL);
    }

    // Pure GPU cases: use our direct public API when use_event==1 (which
    // already uses internal MTLSharedEvent spin-wait) or encode+wait when 0.
    if (use_event) {
        if (st->which == RAND_VS_GPU_UNIFORM) {
            bm_rand_uniform_desc ud = {.dtype = BM_RAND_F32,
                                       .count = (uint64_t)st->n,
                                       .seed = st->seed,
                                       .offset = 0ull,
                                       .low = 0.0,
                                       .high = 1.0};
            return bm_gpu_rand_uniform(
                st->gpu_eng, &ud, (__bridge void *)st->gpu_out[VS_OURS], NULL);
        }
        if (st->which == RAND_VS_GPU_NORMAL) {
            bm_rand_normal_desc nd = {.dtype = BM_RAND_F32,
                                      .count = (uint64_t)st->n,
                                      .seed = st->seed,
                                      .offset = 0ull,
                                      .mean = 0.0,
                                      .stddev = 1.0};
            return bm_gpu_rand_normal(
                st->gpu_eng, &nd, (__bridge void *)st->gpu_out[VS_OURS], NULL);
        }
        if (st->which == RAND_VS_GPU_CATEGORICAL) {
            bm_rand_categorical_desc cd = {.logit_dtype = BM_RAND_F32,
                                           .batch = st->batch,
                                           .vocab = st->vocab,
                                           .num_samples = 1u,
                                           .temperature = 1.0f,
                                           .seed = st->seed,
                                           .offset = 0ull};
            return bm_gpu_rand_categorical(
                st->gpu_eng, &cd, (__bridge void *)st->gpu_logits[VS_OURS],
                (__bridge void *)st->gpu_out[VS_OURS], NULL);
        }
        bm_rand_mc_gbm_desc md = {.n_options = st->n_options,
                                  .n_paths = st->n_paths,
                                  .n_steps = st->n_steps,
                                  .seed = st->seed,
                                  .offset = 0ull,
                                  .flags = BM_RAND_MC_ANTITHETIC};
        return bm_gpu_rand_mc_gbm(
            st->gpu_eng, &md, (__bridge void *)st->gpu_opts[VS_OURS],
            (__bridge void *)st->gpu_out[VS_OURS],
            (__bridge void *)st->gpu_stderr, NULL);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_rand_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status rc = BM_OK;
        if (st->which == RAND_VS_GPU_UNIFORM) {
            bm_rand_uniform_desc ud = {.dtype = BM_RAND_F32,
                                       .count = (uint64_t)st->n,
                                       .seed = st->seed,
                                       .offset = 0ull,
                                       .low = 0.0,
                                       .high = 1.0};
            rc = bm_gpu_rand_uniform_encode(
                st->gpu_eng, (__bridge void *)cb, &ud,
                (__bridge void *)st->gpu_out[VS_OURS], 0u);
        } else if (st->which == RAND_VS_GPU_NORMAL) {
            bm_rand_normal_desc nd = {.dtype = BM_RAND_F32,
                                      .count = (uint64_t)st->n,
                                      .seed = st->seed,
                                      .offset = 0ull,
                                      .mean = 0.0,
                                      .stddev = 1.0};
            rc = bm_gpu_rand_normal_encode(
                st->gpu_eng, (__bridge void *)cb, &nd,
                (__bridge void *)st->gpu_out[VS_OURS], 0u);
        } else if (st->which == RAND_VS_GPU_CATEGORICAL) {
            bm_rand_categorical_desc cd = {.logit_dtype = BM_RAND_F32,
                                           .batch = st->batch,
                                           .vocab = st->vocab,
                                           .num_samples = 1u,
                                           .temperature = 1.0f,
                                           .seed = st->seed,
                                           .offset = 0ull};
            rc = bm_gpu_rand_categorical_encode(
                st->gpu_eng, (__bridge void *)cb, &cd,
                (__bridge void *)st->gpu_logits[VS_OURS], 0u,
                (__bridge void *)st->gpu_out[VS_OURS], 0u);
        } else {
            bm_rand_mc_gbm_desc md = {.n_options = st->n_options,
                                      .n_paths = st->n_paths,
                                      .n_steps = st->n_steps,
                                      .seed = st->seed,
                                      .offset = 0ull,
                                      .flags = BM_RAND_MC_ANTITHETIC};
            rc = bm_gpu_rand_mc_gbm_encode(
                st->gpu_eng, (__bridge void *)cb, &md,
                (__bridge void *)st->gpu_opts[VS_OURS], 0u,
                (__bridge void *)st->gpu_out[VS_OURS], 0u,
                (__bridge void *)st->gpu_stderr, 0u);
        }
        if (rc != BM_OK) {
            return rc;
        }
        return wait_cmd_buf(cb, 0);
    }
}

// ---------------------------------------------------------------------------
// Memory-Frugal 100%-Element Verification (Pure Double, Zero Mirror Arrays!)
// ---------------------------------------------------------------------------

static void verify_uniform_100pct(const float *x, size_t n, int strict_lt1,
                                  int spot_ours, uint64_t seed, int *pass,
                                  char *txt, size_t txt_sz)
{
    size_t bad = 0u;
    double sum = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        float v = x[i];
        if (!isfinite(v) || v < 0.0f || (strict_lt1 ? (v >= 1.0f) : (v > 1.0f))) {
            bad++;
            continue;
        }
        double d = (double)v - 0.5;
        double d2 = d * d;
        sum += (double)v;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
    }
    const double dn = (double)n;
    const double mean = sum / dn;
    const double var = s2 / dn - (mean - 0.5) * (mean - 0.5);
    const double m_tol = 6.0 / sqrt(12.0 * dn);
    const double v_tol = 6.0 * sqrt(1.0 / (180.0 * dn));

    int bit_ok = 1;
    if (spot_ours) {
        const size_t spots[3] = {0u, n > 128u ? (n / 2u) : 0u,
                                 n > 64u ? (n - 64u) : 0u};
        for (int s = 0; s < 3 && bit_ok; s++) {
            const size_t off = spots[s];
            const size_t cnt = (n - off) < 64u ? (n - off) : 64u;
            float ref[64];
            bm_rand_uniform_desc ud = {.dtype = BM_RAND_F32,
                                       .count = (uint64_t)cnt,
                                       .seed = seed,
                                       .offset = (uint64_t)off,
                                       .low = 0.0,
                                       .high = 1.0};
            if (bm_cpu_rand_uniform(&ud, ref, 1u) != BM_OK ||
                memcmp(x + off, ref, cnt * sizeof(float)) != 0) {
                bit_ok = 0;
            }
        }
    }

    const int ok = (bad == 0u) && bit_ok && (fabs(mean - 0.5) < m_tol) &&
                   (fabs(var - 1.0 / 12.0) < v_tol);
    *pass = ok;
    (void)s3;
    (void)s4;
    if (ok) {
        snprintf(txt, txt_sz, "mean=%.5f var=%.5f%s (%zu/%zu)", mean, var,
                 spot_ours ? " bit_exact" : "", n, n);
    } else {
        snprintf(txt, txt_sz,
                 "fail bad=%zu bit_ok=%d mean=%.5f var=%.5f (%zu)", bad, bit_ok,
                 mean, var, n);
    }
}

static void verify_normal_100pct(const float *x, size_t n, int spot_ours,
                                 uint64_t seed, int *pass, char *txt,
                                 size_t txt_sz)
{
    size_t bad = 0u;
    double sum = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        float v = x[i];
        if (!isfinite(v) || fabsf(v) > 12.0f) {
            bad++;
            continue;
        }
        double d = (double)v;
        double d2 = d * d;
        sum += d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
    }
    const double dn = (double)n;
    const double mean = sum / dn;
    const double var = s2 / dn - mean * mean;
    const double cm3 = s3 / dn - 3.0 * mean * (s2 / dn) + 2.0 * mean * mean * mean;
    const double cm4 = s4 / dn - 4.0 * mean * (s3 / dn) +
                       6.0 * mean * mean * (s2 / dn) -
                       3.0 * mean * mean * mean * mean;
    const double skew = (var > 0.0) ? (cm3 / (var * sqrt(var))) : 99.0;
    const double ekurt = (var > 0.0) ? (cm4 / (var * var) - 3.0) : 99.0;

    const double m_tol = 6.0 / sqrt(dn);
    const double v_tol = 6.0 * sqrt(2.0 / dn);
    const double sk_tol = 8.0 * sqrt(6.0 / dn);
    const double ku_tol = 10.0 * sqrt(24.0 / dn);

    int bit_ok = 1;
    if (spot_ours) {
        const size_t spots[3] = {0u, n > 128u ? (n / 2u) : 0u,
                                 n > 64u ? (n - 64u) : 0u};
        for (int s = 0; s < 3 && bit_ok; s++) {
            const size_t off = spots[s];
            const size_t cnt = (n - off) < 64u ? (n - off) : 64u;
            float ref[64];
            bm_rand_normal_desc nd = {.dtype = BM_RAND_F32,
                                      .count = (uint64_t)cnt,
                                      .seed = seed,
                                      .offset = (uint64_t)off,
                                      .mean = 0.0,
                                      .stddev = 1.0};
            if (bm_cpu_rand_normal(&nd, ref, 1u) != BM_OK ||
                memcmp(x + off, ref, cnt * sizeof(float)) != 0) {
                bit_ok = 0;
            }
        }
    }

    const int ok = (bad == 0u) && bit_ok && (fabs(mean) < m_tol) &&
                   (fabs(var - 1.0) < v_tol) && (fabs(skew) < sk_tol) &&
                   (fabs(ekurt) < ku_tol);
    *pass = ok;
    if (ok) {
        snprintf(txt, txt_sz, "m=%.4f v=%.4f sk=%.3f k=%.3f%s", mean, var, skew,
                 ekurt, spot_ours ? " bit_exact" : "");
    } else {
        snprintf(txt, txt_sz,
                 "fail bad=%zu bit=%d m=%.4f v=%.4f sk=%.3f k=%.3f", bad,
                 bit_ok, mean, var, skew, ekurt);
    }
}

static void verify_categorical_100pct(const rand_vs_state *st,
                                      const float *logits, const uint32_t *out,
                                      int check_bit_exact, int *pass, char *txt,
                                      size_t txt_sz)
{
    size_t oob = 0u;
    double got_sum = 0.0;
    for (uint32_t b = 0u; b < st->batch; b++) {
        uint32_t idx = out[b];
        if (idx >= st->vocab) {
            oob++;
            continue;
        }
        float lv = logits[(size_t)b * (size_t)st->vocab + idx];
        if (!isfinite(lv) || lv < -1e15f) {
            oob++;
            continue;
        }
        got_sum += (double)lv;
    }
    const double z = (st->cat_var_sum > 0.0)
                         ? (got_sum - st->cat_exp_sum) / sqrt(st->cat_var_sum)
                         : 0.0;
    int bit_ok = 1;
    if (check_bit_exact && st->cat_ours_ref != NULL) {
        if (memcmp(out, st->cat_ours_ref,
                   (size_t)st->batch * sizeof(uint32_t)) != 0) {
            bit_ok = 0;
        }
    }
    const int ok = (oob == 0u) && bit_ok && (fabs(z) < 6.0);
    *pass = ok;
    if (ok) {
        snprintf(txt, txt_sz, "z=%.2f%s (%u/%u)", z,
                 check_bit_exact ? " bit_exact" : "", st->batch, st->batch);
    } else {
        snprintf(txt, txt_sz, "fail oob=%zu bit=%d z=%.2f (%u)", oob, bit_ok, z,
                 st->batch);
    }
}

static void verify_mc_gbm_100pct(const rand_vs_state *st, const float *prices,
                                 const float *stderrs, int is_ours, int *pass,
                                 char *txt, size_t txt_sz)
{
    size_t bad = 0u;
    double max_err = 0.0;
    for (uint32_t o = 0u; o < st->n_options; o++) {
        float pv = prices[o];
        if (!isfinite(pv) || pv < 0.0f) {
            bad++;
            continue;
        }
        if (stderrs != NULL && (!isfinite(stderrs[o]) || stderrs[o] < 0.0f)) {
            bad++;
            continue;
        }
        double ref = st->mc_ref_price[o];
        double err = fabs((double)pv - ref);
        if (err > max_err) {
            max_err = err;
        }
        double tol = 5.5 * st->mc_ref_se[o];
        if (tol < 0.05) {
            tol = 0.05;
        }
        if (err > tol) {
            bad++;
        }
        // For ours, GPU and CPU use the exact same Philox seed & path indexing,
        // so GPU price must agree tightly with pure-double CPU price.
        if (is_ours && fabs((double)pv - st->mc_cpu_price[o]) >
                           fmax(0.02, 5e-4 * fmax(1.0, ref))) {
            bad++;
        }
    }
    *pass = (bad == 0u);
    if (bad == 0u) {
        snprintf(txt, txt_sz, "max_err=%.4f (%u/%u)", max_err, st->n_options,
                 st->n_options);
    } else {
        snprintf(txt, txt_sz, "fail %zu/%u max_err=%.4f", bad, st->n_options,
                 max_err);
    }
}

static void zero_base_output(const rand_vs_state *st)
{
    if (st->which == RAND_VS_CPU_NORMAL) {
        memset(st->cpu_out[VS_BASE], 0, st->n * sizeof(float));
    } else if (st->which == RAND_VS_GPU_CATEGORICAL) {
        memset(st->gpu_out[VS_BASE].contents, 0,
               (size_t)st->batch * sizeof(uint32_t));
    } else if (st->which == RAND_VS_GPU_MC_GBM) {
        memset(st->gpu_out[VS_BASE].contents, 0,
               (size_t)st->n_options * sizeof(float));
    } else {
        memset(st->gpu_out[VS_BASE].contents, 0, st->n * sizeof(float));
    }
}

static void verify_side(const rand_vs_state *st, int side, int *pass, char *txt,
                        size_t txt_sz)
{
    const int is_ours = (side == VS_OURS);
    if (st->which == RAND_VS_CPU_NORMAL) {
        verify_normal_100pct(st->cpu_out[side], st->n, is_ours, st->seed, pass,
                             txt, txt_sz);
    } else if (st->which == RAND_VS_GPU_UNIFORM) {
        verify_uniform_100pct((const float *)st->gpu_out[side].contents, st->n,
                              is_ours, is_ours, st->seed, pass, txt, txt_sz);
    } else if (st->which == RAND_VS_GPU_NORMAL ||
               st->which == RAND_VS_HETERO_NORMAL) {
        verify_normal_100pct((const float *)st->gpu_out[side].contents, st->n,
                             is_ours, st->seed, pass, txt, txt_sz);
    } else if (st->which == RAND_VS_GPU_CATEGORICAL) {
        verify_categorical_100pct(
            st, (const float *)st->gpu_logits[side].contents,
            (const uint32_t *)st->gpu_out[side].contents, is_ours, pass, txt,
            txt_sz);
    } else {
        const float *se =
            is_ours ? (const float *)st->gpu_stderr.contents : NULL;
        verify_mc_gbm_100pct(st, (const float *)st->gpu_out[side].contents, se,
                             is_ours, pass, txt, txt_sz);
    }
}

// ---------------------------------------------------------------------------
// Trial Timing & Sample Callback
// ---------------------------------------------------------------------------

static bm_status trial_base_cand(rand_vs_state *st, int ci, int use_event,
                                 double first_ns, double *med_out)
{
    const int gpu = is_gpu_cand(st->cands[ci]);
    const int nsamp = gpu ? RAND_VS_GPU_TRIAL_SAMPLES : RAND_VS_CPU_TRIAL_SAMPLES;
    const uint64_t warm_ns =
        gpu ? RAND_VS_GPU_TRIAL_WARM_NS : RAND_VS_CPU_TRIAL_WARM_NS;

    // Keep short warm-ups (<= 8 ms) so Apple GPU stays at peak P15 clocks.
    uint64_t w0 = bm_cpu_now_ns();
    if (first_ns <= 0.0 || first_ns < (double)warm_ns) {
        do {
            bm_status rc = run_base_once(st, ci, use_event);
            if (rc != BM_OK) {
                return rc;
            }
        } while (bm_cpu_now_ns() - w0 < warm_ns);
    }

    double samp[16];
    for (int i = 0; i < nsamp; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_base_once(st, ci, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        samp[i] = (double)(t1 - t0);
    }
    *med_out = median_double(samp, nsamp);
    return BM_OK;
}

static bm_status trial_ours_gpu(rand_vs_state *st, int use_event,
                                double *med_out)
{
    uint64_t w0 = bm_cpu_now_ns();
    do {
        bm_status rc = run_ours_once(st, use_event);
        if (rc != BM_OK) {
            return rc;
        }
    } while (bm_cpu_now_ns() - w0 < RAND_VS_GPU_TRIAL_WARM_NS);

    double samp[RAND_VS_GPU_TRIAL_SAMPLES];
    for (int i = 0; i < RAND_VS_GPU_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_ours_once(st, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        samp[i] = (double)(t1 - t0);
    }
    *med_out = median_double(samp, RAND_VS_GPU_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status rand_vs_sample(void *ptr, int side, uint32_t calls,
                                uint64_t *ns)
{
    rand_vs_state *st = (rand_vs_state *)ptr;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_BASE)
                           ? run_base_once(st, st->base_idx, st->base_use_event)
                           : run_ours_once(st, st->ours_use_event);
        if (rc != BM_OK) {
            return rc;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Request Parsing & Preparation
// ---------------------------------------------------------------------------

static bm_status parse_rand_request(const vs_request *req, rand_vs_state *st,
                                    char *msg, size_t msg_sz)
{
    if (strcmp(req->name, "cpu.rand.normal.f32") == 0) {
        st->which = RAND_VS_CPU_NORMAL;
    } else if (strcmp(req->name, "gpu.rand.uniform.f32") == 0) {
        st->which = RAND_VS_GPU_UNIFORM;
    } else if (strcmp(req->name, "gpu.rand.normal.f32") == 0) {
        st->which = RAND_VS_GPU_NORMAL;
    } else if (strcmp(req->name, "rand.hetero.normal.f32") == 0) {
        st->which = RAND_VS_HETERO_NORMAL;
    } else if (strcmp(req->name, "gpu.rand.categorical.f32") == 0) {
        st->which = RAND_VS_GPU_CATEGORICAL;
    } else if (strcmp(req->name, "gpu.rand.mc_gbm.f32") == 0) {
        st->which = RAND_VS_GPU_MC_GBM;
    } else {
        snprintf(msg, msg_sz, "unknown rand case %s", req->name);
        return BM_ERR_ARG;
    }

    if (st->which == RAND_VS_GPU_CATEGORICAL) {
        if (req->dim_count != 2 || req->dims[0] == 0u || req->dims[1] < 2u ||
            req->dims[0] > 4096u || req->dims[1] > (1u << 22)) {
            snprintf(msg, msg_sz, "%s expects BxV (batch x vocab)", req->name);
            return BM_ERR_ARG;
        }
        st->batch = (uint32_t)req->dims[0];
        st->vocab = (uint32_t)req->dims[1];
        return BM_OK;
    }
    if (st->which == RAND_VS_GPU_MC_GBM) {
        if (req->dim_count != 3 || req->dims[0] == 0u || req->dims[0] > 64u ||
            req->dims[1] < 2u || (req->dims[1] & 1ull) != 0u ||
            req->dims[2] == 0u || req->dims[2] > 1024u) {
            snprintf(msg, msg_sz,
                     "%s expects OxPxT (options x even paths x steps)",
                     req->name);
            return BM_ERR_ARG;
        }
        st->n_options = (uint32_t)req->dims[0];
        st->n_paths = (uint32_t)req->dims[1];
        st->n_steps = (uint32_t)req->dims[2];
        return BM_OK;
    }
    if (req->dim_count != 1 || req->dims[0] < 64u ||
        req->dims[0] > ((uint64_t)1u << 30)) {
        snprintf(msg, msg_sz, "%s expects a single count N >= 64", req->name);
        return BM_ERR_ARG;
    }
    st->n = (size_t)req->dims[0];
    return BM_OK;
}

bm_status vs_rand_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    rand_vs_state *st = (rand_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "host allocation failed");
        return BM_ERR_MEMORY;
    }

    bm_status status = parse_rand_request(request, st, message, message_size);
    if (status != BM_OK) {
        rand_vs_release(st);
        return status;
    }

    st->corrupt = request->corrupt;
    st->tick_ns = bm_clock_tick_ns(BM_CLOCK_COUNTER);
    if (st->tick_ns <= 0.0) {
        st->tick_ns = 1.0;
    }
    st->seed = 0x51a9d10020260001ull ^ ((uint64_t)st->which << 40) ^
               (uint64_t)st->n ^ ((uint64_t)st->batch << 16) ^
               (uint64_t)st->n_paths;

    // Pre-create Accelerate BNNS random generators outside timing
    if (st->which == RAND_VS_CPU_NORMAL ||
        st->which == RAND_VS_HETERO_NORMAL ||
        st->which == RAND_VS_GPU_CATEGORICAL) {
        st->bnns_1t = BNNSCreateRandomGeneratorWithSeed(
            BNNSRandomGeneratorMethodAES_CTR, st->seed ^ 0x1111ull, NULL);
        for (uint32_t t = 0u; t < RAND_VS_CPU_THREADS; t++) {
            st->bnns_gcd[t] = BNNSCreateRandomGeneratorWithSeed(
                BNNSRandomGeneratorMethodAES_CTR,
                st->seed ^ (0x2000ull + (uint64_t)t * 0x9e3779b9ull), NULL);
            if (st->bnns_gcd[t] == NULL) {
                rand_vs_release(st);
                snprintf(message, message_size, "BNNS RNG creation failed");
                return BM_ERR_MEMORY;
            }
        }
        if (st->bnns_1t == NULL) {
            rand_vs_release(st);
            snprintf(message, message_size, "BNNS RNG creation failed");
            return BM_ERR_MEMORY;
        }
    }

    @autoreleasepool {
        if (st->which == RAND_VS_CPU_NORMAL) {
            for (int s = 0; s < 2; s++) {
                if (posix_memalign((void **)&st->cpu_out[s], 128u,
                                   st->n * sizeof(float)) != 0) {
                    st->cpu_out[s] = NULL;
                    rand_vs_release(st);
                    snprintf(message, message_size, "CPU output alloc failed");
                    return BM_ERR_MEMORY;
                }
            }
            st->cands[st->cand_count] = RC_BNNS_1T;
            st->cand_names[st->cand_count++] = "bnns.1t";
            st->cands[st->cand_count] = RC_BNNS_GCD;
            st->cand_names[st->cand_count++] = "bnns.gcd";
            st->cands[st->cand_count] = RC_VFORCE_GCD;
            st->cand_names[st->cand_count++] = "vforce.gcd";
        } else {
            status = open_metal(message, message_size);
            if (status != BM_OK) {
                rand_vs_release(st);
                return status;
            }
            bm_rand_mode mode = (st->which == RAND_VS_HETERO_NORMAL)
                                    ? BM_RAND_HETERO
                                    : BM_RAND_GPU;
            status = bm_gpu_rand_create((__bridge void *)g_rand_dev,
                                        (__bridge void *)g_rand_queue, mode,
                                        &st->gpu_eng, message, message_size);
            if (status != BM_OK) {
                rand_vs_release(st);
                return status;
            }

            st->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
            st->ed_l1.compilationDescriptor =
                [[MPSGraphCompilationDescriptor alloc] init];
            st->ed_l1.compilationDescriptor.optimizationLevel =
                MPSGraphOptimizationLevel1;
            st->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
            st->ed_l0.compilationDescriptor =
                [[MPSGraphCompilationDescriptor alloc] init];
            st->ed_l0.compilationDescriptor.optimizationLevel =
                MPSGraphOptimizationLevel0;

            if (st->which == RAND_VS_GPU_UNIFORM ||
                st->which == RAND_VS_GPU_NORMAL ||
                st->which == RAND_VS_HETERO_NORMAL) {
                const size_t bytes = st->n * sizeof(float);
                for (int s = 0; s < 2; s++) {
                    st->gpu_out[s] =
                        [g_rand_dev newBufferWithLength:bytes
                                                options:MTLResourceStorageModeShared];
                    if (st->gpu_out[s] == nil) {
                        rand_vs_release(st);
                        snprintf(message, message_size,
                                 "Metal output buffer allocation failed");
                        return BM_ERR_MEMORY;
                    }
                }
                const int is_norm = (st->which != RAND_VS_GPU_UNIFORM);
                MPSMatrixRandomDistributionDescriptor *md =
                    is_norm
                        ? [MPSMatrixRandomDistributionDescriptor
                              normalDistributionDescriptorWithMean:0.0f
                                                 standardDeviation:1.0f]
                        : [MPSMatrixRandomDistributionDescriptor
                              uniformDistributionDescriptorWithMinimum:0.0f
                                                               maximum:1.0f];
                // MPSMatrixRandomPhilox / MTGP32 assert that length is a
                // multiple of 4; skip them on odd N while keeping MPSGraph.
                if ((st->n & 3u) == 0u) {
                    st->mps_phx = [[MPSMatrixRandomPhilox alloc]
                              initWithDevice:g_rand_dev
                         destinationDataType:MPSDataTypeFloat32
                                        seed:(NSUInteger)st->seed
                      distributionDescriptor:md];
                    st->mps_mtgp = [[MPSMatrixRandomMTGP32 alloc]
                              initWithDevice:g_rand_dev
                         destinationDataType:MPSDataTypeFloat32
                                        seed:(NSUInteger)(st->seed ^ 0x5555ull)
                      distributionDescriptor:md];
                    MPSVectorDescriptor *vd = [MPSVectorDescriptor
                        vectorDescriptorWithLength:st->n
                                          dataType:MPSDataTypeFloat32];
                    st->mps_vec =
                        [[MPSVector alloc] initWithBuffer:st->gpu_out[VS_BASE]
                                               descriptor:vd];
                    if (st->mps_phx != nil && st->mps_vec != nil) {
                        st->cands[st->cand_count] = RC_MPS_PHILOX;
                        st->cand_names[st->cand_count++] = "mps.phx";
                    }
                    if (st->mps_mtgp != nil && st->mps_vec != nil) {
                        st->cands[st->cand_count] = RC_MPS_MTGP32;
                        st->cand_names[st->cand_count++] = "mps.mtgp";
                    }
                }
                status = build_mpsg_1d_random(
                    st, is_norm, 0, &st->graph, &st->feeds, &st->results,
                    &st->ex_l1, &st->ex_l1_in, &st->ex_l1_out, &st->ex_l0,
                    &st->ex_l0_in, &st->ex_l0_out);
                if (status == BM_OK) {
                    st->cands[st->cand_count] = RC_MPSG_L1;
                    st->cand_names[st->cand_count++] = "mpsg.L1";
                    st->cands[st->cand_count] = RC_MPSG_L0;
                    st->cand_names[st->cand_count++] = "mpsg.L0";
                    if (st->ex_l1 != nil) {
                        st->cands[st->cand_count] = RC_MPSG_EX_L1;
                        st->cand_names[st->cand_count++] = "mpsg.exL1";
                    }
                    if (st->ex_l0 != nil) {
                        st->cands[st->cand_count] = RC_MPSG_EX_L0;
                        st->cand_names[st->cand_count++] = "mpsg.exL0";
                    }
                }
                if (st->which == RAND_VS_GPU_NORMAL) {
                    if (build_mpsg_1d_random(
                            st, 1, 1, &st->graph_icdf, &st->feeds_icdf,
                            &st->results_icdf, &st->ex_icdf_l1, &st->ex_icdf_in,
                            &st->ex_icdf_out, NULL, NULL, NULL) == BM_OK) {
                        st->cands[st->cand_count] = RC_MPSG_ICDF_L1;
                        st->cand_names[st->cand_count++] = "mpsg.icdf";
                        if (st->ex_icdf_l1 != nil) {
                            st->cands[st->cand_count] = RC_MPSG_ICDF_EX_L1;
                            st->cand_names[st->cand_count++] = "mpsg.icdfEx";
                        }
                    }
                }
                if (st->which == RAND_VS_HETERO_NORMAL) {
                    st->cands[st->cand_count] = RC_BNNS_GCD;
                    st->cand_names[st->cand_count++] = "bnns.gcd";
                }
            } else if (st->which == RAND_VS_GPU_CATEGORICAL) {
                const size_t lbytes =
                    (size_t)st->batch * (size_t)st->vocab * sizeof(float);
                const size_t obytes = (size_t)st->batch * sizeof(uint32_t);
                for (int s = 0; s < 2; s++) {
                    st->gpu_logits[s] = [g_rand_dev
                        newBufferWithLength:lbytes
                                    options:MTLResourceStorageModeShared];
                    st->gpu_out[s] = [g_rand_dev
                        newBufferWithLength:obytes
                                    options:MTLResourceStorageModeShared];
                    if (st->gpu_logits[s] == nil || st->gpu_out[s] == nil) {
                        rand_vs_release(st);
                        snprintf(message, message_size,
                                 "Metal categorical buffer alloc failed");
                        return BM_ERR_MEMORY;
                    }
                }
                // Deterministic realistic LLM-style logits: smooth background
                // around [-10, -4] plus 16 active high-probability tokens per
                // row in [+1.5, +4.5], giving well-conditioned exact softmax.
                uint64_t rng = st->seed ^ 0xca7e6012ull;
                float *l0 = (float *)st->gpu_logits[VS_BASE].contents;
                for (uint32_t b = 0u; b < st->batch; b++) {
                    float *row = l0 + (size_t)b * (size_t)st->vocab;
                    for (uint32_t v = 0u; v < st->vocab; v++) {
                        uint64_t r = splitmix64(&rng);
                        double u = (double)(r >> 11) * 0x1.0p-53;
                        row[v] = (float)(-11.0 + 4.0 * u);
                    }
                    const uint32_t n_hot = st->vocab < 16u ? st->vocab : 16u;
                    for (uint32_t h = 0u; h < n_hot; h++) {
                        uint32_t idx =
                            (uint32_t)(splitmix64(&rng) % (uint64_t)st->vocab);
                        row[idx] = 1.5f + 0.18f * (float)h;
                    }
                }
                memcpy(st->gpu_logits[VS_OURS].contents, l0, lbytes);

                // Exact pure-double softmax expected score & variance for 100%
                // statistical verification of every candidate.
                double esum = 0.0, vsum = 0.0;
                for (uint32_t b = 0u; b < st->batch; b++) {
                    const float *row = l0 + (size_t)b * (size_t)st->vocab;
                    double mx = -INFINITY;
                    for (uint32_t v = 0u; v < st->vocab; v++) {
                        if ((double)row[v] > mx) {
                            mx = (double)row[v];
                        }
                    }
                    double z = 0.0, ml = 0.0, ml2 = 0.0;
                    for (uint32_t v = 0u; v < st->vocab; v++) {
                        double lv = (double)row[v];
                        double w = exp(lv - mx);
                        z += w;
                        ml += w * lv;
                        ml2 += w * lv * lv;
                    }
                    double mu = ml / z;
                    double vr = ml2 / z - mu * mu;
                    esum += mu;
                    vsum += (vr > 0.0 ? vr : 0.0);
                }
                st->cat_exp_sum = esum;
                st->cat_var_sum = vsum;

                st->cat_ours_ref =
                    (uint32_t *)malloc((size_t)st->batch * sizeof(uint32_t));
                st->cat_bnns_out =
                    (float *)malloc((size_t)st->batch * sizeof(float));
                st->cat_vdsp_scratch = (float *)malloc(
                    (size_t)RAND_VS_CPU_THREADS * (size_t)st->vocab *
                    sizeof(float));
                if (!st->cat_ours_ref || !st->cat_bnns_out ||
                    !st->cat_vdsp_scratch) {
                    rand_vs_release(st);
                    snprintf(message, message_size,
                             "categorical scratch alloc failed");
                    return BM_ERR_MEMORY;
                }
                bm_rand_categorical_desc cd = {.logit_dtype = BM_RAND_F32,
                                               .batch = st->batch,
                                               .vocab = st->vocab,
                                               .num_samples = 1u,
                                               .temperature = 1.0f,
                                               .seed = st->seed,
                                               .offset = 0ull};
                status = bm_cpu_rand_categorical(&cd, l0, st->cat_ours_ref, 0u);
                if (status != BM_OK) {
                    rand_vs_release(st);
                    return status;
                }

                if (build_mpsg_categorical(st) == BM_OK) {
                    st->cands[st->cand_count] = RC_MPSG_L1;
                    st->cand_names[st->cand_count++] = "mpsg.L1";
                    st->cands[st->cand_count] = RC_MPSG_L0;
                    st->cand_names[st->cand_count++] = "mpsg.L0";
                    if (st->ex_l1 != nil) {
                        st->cands[st->cand_count] = RC_MPSG_EX_L1;
                        st->cand_names[st->cand_count++] = "mpsg.exL1";
                    }
                    if (st->ex_l0 != nil) {
                        st->cands[st->cand_count] = RC_MPSG_EX_L0;
                        st->cand_names[st->cand_count++] = "mpsg.exL0";
                    }
                }
                st->cands[st->cand_count] = RC_BNNS_GCD;
                st->cand_names[st->cand_count++] = "bnns.gcd";
                st->cands[st->cand_count] = RC_VDSP_GCD;
                st->cand_names[st->cand_count++] = "vdsp.gcd";
            } else {
                // gpu.rand.mc_gbm.f32
                const uint32_t O = st->n_options;
                st->mc_opts = (bm_rand_gbm_option *)calloc(
                    O, sizeof(bm_rand_gbm_option));
                st->mc_ref_price = (double *)calloc(O, sizeof(double));
                st->mc_ref_se = (double *)calloc(O, sizeof(double));
                st->mc_cpu_price = (double *)calloc(O, sizeof(double));
                st->mc_cpu_se = (double *)calloc(O, sizeof(double));
                if (!st->mc_opts || !st->mc_ref_price || !st->mc_ref_se ||
                    !st->mc_cpu_price || !st->mc_cpu_se) {
                    rand_vs_release(st);
                    snprintf(message, message_size, "mc_gbm alloc failed");
                    return BM_ERR_MEMORY;
                }
                for (uint32_t o = 0u; o < O; o++) {
                    st->mc_opts[o].s0 = 95.0f + 2.5f * (float)(o & 7u);
                    st->mc_opts[o].strike = 96.0f + 3.0f * (float)((o + 2u) & 7u);
                    st->mc_opts[o].rate = 0.02f + 0.01f * (float)(o & 3u);
                    st->mc_opts[o].sigma = 0.16f + 0.04f * (float)(o & 3u);
                    st->mc_opts[o].maturity = 0.5f + 0.25f * (float)(o & 3u);
                    st->mc_opts[o].is_put = (o & 1u);
                    st->mc_opts[o].is_asian = ((o >> 1) & 1u);
                }

                const size_t opt_bytes =
                    (size_t)O * sizeof(bm_rand_gbm_option);
                const size_t out_bytes = (size_t)O * sizeof(float);
                for (int s = 0; s < 2; s++) {
                    st->gpu_opts[s] = [g_rand_dev
                        newBufferWithLength:opt_bytes
                                    options:MTLResourceStorageModeShared];
                    st->gpu_out[s] = [g_rand_dev
                        newBufferWithLength:out_bytes
                                    options:MTLResourceStorageModeShared];
                    if (st->gpu_opts[s] == nil || st->gpu_out[s] == nil) {
                        rand_vs_release(st);
                        snprintf(message, message_size,
                                 "Metal mc_gbm buffer alloc failed");
                        return BM_ERR_MEMORY;
                    }
                    memcpy(st->gpu_opts[s].contents, st->mc_opts, opt_bytes);
                }
                st->gpu_stderr = [g_rand_dev
                    newBufferWithLength:out_bytes
                                options:MTLResourceStorageModeShared];
                if (st->gpu_stderr == nil) {
                    rand_vs_release(st);
                    return BM_ERR_MEMORY;
                }

                // Pure-double CPU reference (also yields exact BS for European)
                bm_rand_mc_gbm_desc md = {.n_options = O,
                                          .n_paths = st->n_paths,
                                          .n_steps = st->n_steps,
                                          .seed = st->seed,
                                          .offset = 0ull,
                                          .flags = BM_RAND_MC_ANTITHETIC};
                status = bm_cpu_rand_mc_gbm(&md, st->mc_opts, st->mc_cpu_price,
                                            st->mc_cpu_se, 0u);
                if (status != BM_OK) {
                    rand_vs_release(st);
                    return status;
                }
                for (uint32_t o = 0u; o < O; o++) {
                    st->mc_ref_price[o] = st->mc_opts[o].is_asian
                                              ? st->mc_cpu_price[o]
                                              : black_scholes(&st->mc_opts[o]);
                    st->mc_ref_se[o] = st->mc_cpu_se[o];
                }

                if (build_mpsg_mc_gbm(st) == BM_OK) {
                    st->cands[st->cand_count] = RC_MPSG_L1;
                    st->cand_names[st->cand_count++] = "mpsg.L1";
                    st->cands[st->cand_count] = RC_MPSG_L0;
                    st->cand_names[st->cand_count++] = "mpsg.L0";
                    if (st->ex_l1 != nil) {
                        st->cands[st->cand_count] = RC_MPSG_EX_L1;
                        st->cand_names[st->cand_count++] = "mpsg.exL1";
                    }
                    if (st->ex_l0 != nil) {
                        st->cands[st->cand_count] = RC_MPSG_EX_L0;
                        st->cand_names[st->cand_count++] = "mpsg.exL0";
                    }
                }
                st->cands[st->cand_count] = RC_CPU_NEON_MC;
                st->cand_names[st->cand_count++] = "cpu.neon";
            }
        }

        // Verify & trial EVERY Apple base candidate
        int best_ci = -1;
        int best_gpu_ci = -1;
        double best_shown = INFINITY;
        double best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < st->cand_count; ci++) {
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            zero_base_output(st);
            uint64_t vt0 = bm_cpu_now_ns();
            status = run_base_once(st, ci, 0);
            double first_ns = (double)(bm_cpu_now_ns() - vt0);
            if (status == BM_OK) {
                verify_side(st, VS_BASE, &cpass, ctxt, sizeof ctxt);
            }
            double ns = INFINITY;
            if (status == BM_OK && cpass) {
                status = trial_base_cand(st, ci, 0, first_ns, &ns);
                if (status != BM_OK) {
                    ns = INFINITY;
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
            if (is_gpu_cand(st->cands[ci]) && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = ci;
            }
        }

        if (best_ci < 0) {
            rand_vs_release(st);
            snprintf(message, message_size,
                     "%s: no Apple baseline candidate passed verification",
                     request->name);
            return BM_ERR_GPU;
        }

        // Symmetric MTLSharedEvent .ev trial on the winning Apple GPU candidate
        st->base_idx = best_ci;
        st->base_use_event = 0;
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            double ev_ns = INFINITY;
            if (trial_base_cand(st, best_gpu_ci, 1, 0.0, &ev_ns) == BM_OK) {
                if (used < sizeof pair->trials) {
                    used += (size_t)snprintf(pair->trials + used,
                                             sizeof pair->trials - used,
                                             " %s.ev=%.4g",
                                             st->cand_names[best_gpu_ci],
                                             ev_ns);
                }
                if (shown_4g(ev_ns) < best_shown) {
                    best_shown = shown_4g(ev_ns);
                    st->base_idx = best_gpu_ci;
                    st->base_use_event = 1;
                }
            }
        }

        // Final 100% verified run of winning base candidate
        zero_base_output(st);
        status = run_base_once(st, st->base_idx, st->base_use_event);
        if (status != BM_OK) {
            rand_vs_release(st);
            return status;
        }
        verify_side(st, VS_BASE, &pair->check_pass[VS_BASE],
                    pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Prepare & verify ours (calibrate hetero calls 0..3; trial GPU wait/ev)
        if (st->which == RAND_VS_CPU_NORMAL) {
            st->ours_use_event = 0;
            memset(st->cpu_out[VS_OURS], 0, st->n * sizeof(float));
            status = run_ours_once(st, 0);
        } else if (st->which == RAND_VS_HETERO_NORMAL) {
            st->ours_use_event = 1;
            for (int w = 0; w < 4; w++) {
                status = run_ours_once(st, 1);
                if (status != BM_OK) {
                    break;
                }
            }
            if (status == BM_OK) {
                memset(st->gpu_out[VS_OURS].contents, 0, st->n * sizeof(float));
                status = run_ours_once(st, 1);
            }
        } else {
            double w_wait = INFINITY, w_ev = INFINITY;
            status = trial_ours_gpu(st, 0, &w_wait);
            if (status == BM_OK) {
                status = trial_ours_gpu(st, 1, &w_ev);
            }
            if (status == BM_OK) {
                st->ours_use_event = (w_ev <= w_wait) ? 1 : 0;
                if (st->which == RAND_VS_GPU_CATEGORICAL) {
                    memset(st->gpu_out[VS_OURS].contents, 0,
                           (size_t)st->batch * sizeof(uint32_t));
                } else if (st->which == RAND_VS_GPU_MC_GBM) {
                    memset(st->gpu_out[VS_OURS].contents, 0,
                           (size_t)st->n_options * sizeof(float));
                } else {
                    memset(st->gpu_out[VS_OURS].contents, 0,
                           st->n * sizeof(float));
                }
                status = run_ours_once(st, st->ours_use_event);
            }
        }
        if (status != BM_OK) {
            rand_vs_release(st);
            return status;
        }
        verify_side(st, VS_OURS, &pair->check_pass[VS_OURS],
                    pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // --corrupt ours / --corrupt base fault-injection gate
        if (st->corrupt == VS_OURS) {
            if (st->which == RAND_VS_CPU_NORMAL) {
                st->cpu_out[VS_OURS][0] = NAN;
            } else if (st->which == RAND_VS_GPU_CATEGORICAL) {
                ((uint32_t *)st->gpu_out[VS_OURS].contents)[0] = UINT32_MAX;
            } else {
                ((float *)st->gpu_out[VS_OURS].contents)[0] = NAN;
            }
            verify_side(st, VS_OURS, &pair->check_pass[VS_OURS],
                        pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        } else if (st->corrupt == VS_BASE) {
            if (st->which == RAND_VS_CPU_NORMAL) {
                st->cpu_out[VS_BASE][0] = NAN;
            } else if (st->which == RAND_VS_GPU_CATEGORICAL) {
                ((uint32_t *)st->gpu_out[VS_BASE].contents)[0] = UINT32_MAX;
            } else {
                ((float *)st->gpu_out[VS_BASE].contents)[0] = NAN;
            }
            verify_side(st, VS_BASE, &pair->check_pass[VS_BASE],
                        pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
        }
    }

    // Choose calls per hot sample (~1-5 ms per sample, >= 1)
    uint64_t t0 = bm_cpu_now_ns();
    (void)run_ours_once(st, st->ours_use_event);
    double ours_1_ns = (double)(bm_cpu_now_ns() - t0);
    double target_ns = 1500000.0; // 1.5 ms
    uint32_t calls = 1u;
    if (ours_1_ns > 0.0 && ours_1_ns < target_ns) {
        double c = floor(target_ns / ours_1_ns);
        if (c > 32.0) {
            c = 32.0;
        }
        if (c >= 1.0) {
            calls = (uint32_t)c;
        }
    }
    st->calls = calls;
    pair->calls = calls;

    if (st->which == RAND_VS_GPU_UNIFORM) {
        pair->bytes = (double)st->n * 4.0;
        pair->flops = (double)st->n * 18.0;
    } else if (st->which == RAND_VS_CPU_NORMAL ||
               st->which == RAND_VS_GPU_NORMAL ||
               st->which == RAND_VS_HETERO_NORMAL) {
        pair->bytes = (double)st->n * 4.0;
        pair->flops = (double)st->n * 36.0;
    } else if (st->which == RAND_VS_GPU_CATEGORICAL) {
        pair->bytes =
            (double)st->batch * (double)st->vocab * 4.0 + (double)st->batch * 4.0;
        pair->flops = (double)st->batch * (double)st->vocab * 28.0;
    } else {
        pair->bytes = (double)st->n_options *
                      ((double)sizeof(bm_rand_gbm_option) + 8.0);
        pair->flops = (double)st->n_options * (double)st->n_paths *
                      (double)st->n_steps * 42.0;
    }

    pair->state = st;
    pair->sample = rand_vs_sample;
    pair->release = rand_vs_release;
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             st->cand_names[st->base_idx], st->base_use_event ? ".ev" : "");
    return BM_OK;
}
