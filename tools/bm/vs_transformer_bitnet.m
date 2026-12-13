// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#undef I
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/bitnet.h>
#include <baremetal/sme.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/transformer_bitnet.h>

// Llama-3 8B layer geometry (54.53 MiB 2-bit ternary weights / layer)
#define BN_LLAMA3_H 4096u
#define BN_LLAMA3_INTER 14336u
#define BN_LLAMA3_HQ 32u
#define BN_LLAMA3_HKV 8u
#define BN_LLAMA3_D 128u
#define BN_LLAMA3_U4_GS 128u
#define BN_LLAMA3_EPS 1e-5f
#define BN_LLAMA3_THETA 500000.0f

#define BN_TRIAL_SAMPLES 5
#define BN_TRIAL_WARM_NS 15000000ull
#define BN_SPIN_TIMEOUT_NS 10000000000ull
#define BN_SAMPLE_TOKENS 8u

// Tolerances against shared pure-double CPU reference:
// Stage 1->3 (KV cache) has only 1 quantization site so KV tolerances are tight.
// Output hidden states cross FP16 SDPA + 4 sequential rint() quantizers where
// half-integer boundary flips shift isolated coordinates by +/-1 bucket (1/127
// for A8, 1/7 for A4) while mean absolute error (MAE) stays tightly bounded.
#define BN_OUT_ATOL_A8 5.0e-2
#define BN_OUT_RTOL_A8 3.0e-2
#define BN_OUT_MAE_A8 8.0e-3
#define BN_KV_ATOL_A8 5.0e-3
#define BN_KV_RTOL_A8 5.0e-3
#define BN_OUT_ATOL_A4 5.0e-1
#define BN_OUT_RTOL_A4 2.5e-1
#define BN_OUT_MAE_A4 8.0e-2
#define BN_KV_ATOL_A4 3.0e-2
#define BN_KV_RTOL_A4 3.0e-2

typedef enum bn_base_id {
    BN_BASE_F16_L1 = 0,
    BN_BASE_F16_L0 = 1,
    BN_BASE_F16_EXEC = 2,
    BN_BASE_U4_L1 = 3,
    BN_BASE_U4_L0 = 4,
    BN_BASE_U4_EXEC = 5,
    BN_BASE_COUNT = 6,
} bn_base_id;

static const char *const bn_base_names[BN_BASE_COUNT] = {
    "mps.f16.l1", "mps.f16.l0", "mps.f16.exec",
    "mps.u4.l1",  "mps.u4.l0",  "mps.u4.exec",
};

static id<MTLDevice> bn_device;
static id<MTLCommandQueue> bn_queue;
static id<MTLSharedEvent> bn_event;
static uint64_t bn_signals;

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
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

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static bm_status open_metal(char *message, size_t message_size)
{
    if (bn_device != nil) {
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
    bn_device = dev;
    bn_queue = q;
    bn_event = ev;
    return BM_OK;
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [bn_device newBufferWithLength:bytes > 0u ? bytes : 16u
                                  options:MTLResourceStorageModeShared];
}

static void fill_f16_fast(uint16_t *p, size_t n, uint64_t seed, float lo,
                          float hi)
{
    uint64_t s = seed | 1ull;
    const float span = (hi - lo) / 65535.0f;
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        uint64_t r = splitmix64(&s);
        p[i + 0u] = f32_to_f16(lo + (float)(r & 0xFFFFu) * span);
        p[i + 1u] = f32_to_f16(lo + (float)((r >> 16) & 0xFFFFu) * span);
        p[i + 2u] = f32_to_f16(lo + (float)((r >> 32) & 0xFFFFu) * span);
        p[i + 3u] = f32_to_f16(lo + (float)((r >> 48) & 0xFFFFu) * span);
    }
    for (; i < n; i++) {
        uint64_t r = splitmix64(&s);
        p[i] = f32_to_f16(lo + (float)(r & 0xFFFFu) * span);
    }
}

// Generates deterministic balanced ternary weights {-1, 0, +1} directly into:
//   - ours 2-bit (w_pos, w_neg, w_sum) [n, kw]
//   - Apple FP16 pre-transposed [k, n]
//   - Apple UInt4 packed [n, k/2] (0 -> -1, 1 -> 0, 2 -> +1)
// Parallelized across rows for fast Llama-3 8B setup (~15 ms total).
static void fill_ternary_all_par(uint32_t n, uint32_t k, uint64_t seed,
                                 uint32_t *w_pos, uint32_t *w_neg,
                                 int32_t *w_sum, uint16_t *f16_kn,
                                 uint8_t *u4_nk)
{
    const size_t kw = bm_bitnet_k_words(k);
    static const uint16_t h_vals[3] = {0xBC00u, 0x0000u, 0x3C00u};
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t r) {
                     uint64_t s =
                         (seed ^ ((uint64_t)r * 0x9e3779b97f4a7c15ull)) | 1ull;
                     uint32_t *wp = w_pos + r * kw;
                     uint32_t *wn = w_neg + r * kw;
                     uint8_t *u4 = u4_nk + r * (k >> 1);
                     int32_t row_sum = 0;
                     for (size_t wi = 0u; wi < kw; wi++) {
                         uint32_t pv = 0u, nv = 0u;
                         const uint32_t p0 = (uint32_t)(wi << 5);
                         uint64_t rnd = splitmix64(&s);
                         uint64_t rnd2 = splitmix64(&s);
                         for (uint32_t b = 0u; b < 32u; b += 2u) {
                             uint64_t src = (b < 16u) ? rnd : rnd2;
                             uint32_t shift = (b < 16u) ? (b * 4u)
                                                        : ((b - 16u) * 4u);
                             // Map 4-bit nibbles -> {0, 1, 2} balanced (~1/3 each)
                             uint32_t v0 = ((uint32_t)(src >> shift) & 15u) % 3u;
                             uint32_t v1 =
                                 ((uint32_t)(src >> (shift + 4u)) & 15u) % 3u;
                             if (v0 == 2u) {
                                 pv |= (1u << b);
                                 row_sum++;
                             } else if (v0 == 0u) {
                                 nv |= (1u << b);
                                 row_sum--;
                             }
                             if (v1 == 2u) {
                                 pv |= (1u << (b + 1u));
                                 row_sum++;
                             } else if (v1 == 0u) {
                                 nv |= (1u << (b + 1u));
                                 row_sum--;
                             }
                             u4[(p0 + b) >> 1] = (uint8_t)(v0 | (v1 << 4));
                             f16_kn[(size_t)(p0 + b) * n + r] = h_vals[v0];
                             f16_kn[(size_t)(p0 + b + 1u) * n + r] = h_vals[v1];
                         }
                         wp[wi] = pv;
                         wn[wi] = nv;
                     }
                     w_sum[r] = row_sum;
                   });
}

typedef struct bn_vs_state {
    int is_prefill;
    int is_a4;
    bm_transformer_bitnet_desc desc;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t pos_offset;
    uint32_t n_qkv;
    uint32_t n_gu;
    float qmax;
    float qkv_scale;
    float o_scale;
    float gu_scale;
    float dn_scale;
    int corrupt;

    bn_base_id base_id;
    int base_use_event;
    int ours_gpu_use_wait;
    double base_gpu_ns;
    double ours_gpu_ns;

    // Separate inputs/outputs/norms per side (VS_BASE = 0, VS_OURS = 1)
    id<MTLBuffer> x[2];
    id<MTLBuffer> out[2];
    id<MTLBuffer> k_cache[2];
    id<MTLBuffer> v_cache[2];
    id<MTLBuffer> norm1_w[2];
    id<MTLBuffer> norm2_w[2];
    id<MTLBuffer> attn_sub_w[2];
    id<MTLBuffer> ffn_sub_w[2];

    // Ours 2-bit ternary bit-planes + precomputed w_sum
    id<MTLBuffer> qkv_pos, qkv_neg;
    id<MTLBuffer> o_pos, o_neg;
    id<MTLBuffer> gu_pos, gu_neg;
    id<MTLBuffer> dn_pos, dn_neg;
    int32_t *qkv_wsum;
    int32_t *o_wsum;
    int32_t *gu_wsum;
    int32_t *dn_wsum;

    // Apple FP16 ternary weights (pre-transposed [K, N])
    id<MTLBuffer> f16_qkv, f16_o, f16_gu, f16_dn;

    // Apple UInt4 ternary weights ([N, K] u4 + [N, K/gs] fp16=1.0 + u4=1)
    id<MTLBuffer> u4_qkv, u4_o, u4_gu, u4_dn;
    id<MTLBuffer> u4_sqkv, u4_so, u4_sgu, u4_sdn;
    id<MTLBuffer> u4_zqkv, u4_zo, u4_zgu, u4_zdn;

    // Apple MPSGraph auxiliary buffers
    id<MTLBuffer> base_cos32;
    id<MTLBuffer> base_sin32;
    id<MTLBuffer> base_k_hist;
    id<MTLBuffer> base_v_hist;
    id<MTLBuffer> base_k_new;
    id<MTLBuffer> base_v_new;
    id<MTLBuffer> base_mask;

    // Ours engine
    bm_transformer_bitnet *layer;
    bm_transformer_bitnet_weights ours_w;

    // Apple MPSGraph families: 0 = FP16, 1 = UInt4
    MPSGraph *graph[2];
    NSDictionary *feeds[2];
    NSDictionary *ftypes[2];
    NSDictionary *results[2];
    NSArray<MPSGraphTensor *> *targets[2];
    MPSGraphExecutionDescriptor *exec_l0;
    MPSGraphExecutable *exec[2];
    NSArray<MPSGraphTensorData *> *exec_inputs[2];
    NSArray<MPSGraphTensorData *> *exec_results[2];
} bn_vs_state;

static void free_apple_family(bn_vs_state *st, int fam)
{
    st->graph[fam] = nil;
    st->feeds[fam] = nil;
    st->ftypes[fam] = nil;
    st->results[fam] = nil;
    st->targets[fam] = nil;
    st->exec[fam] = nil;
    st->exec_inputs[fam] = nil;
    st->exec_results[fam] = nil;
    if (fam == 0) {
        st->f16_qkv = nil;
        st->f16_o = nil;
        st->f16_gu = nil;
        st->f16_dn = nil;
    } else {
        st->u4_qkv = nil;
        st->u4_o = nil;
        st->u4_gu = nil;
        st->u4_dn = nil;
        st->u4_sqkv = nil;
        st->u4_so = nil;
        st->u4_sgu = nil;
        st->u4_sdn = nil;
        st->u4_zqkv = nil;
        st->u4_zo = nil;
        st->u4_zgu = nil;
        st->u4_zdn = nil;
    }
}

static void bn_release(void *ctx)
{
    bn_vs_state *st = ctx;
    if (st == NULL) {
        return;
    }
    bm_transformer_bitnet_free(st->layer);
    free(st->qkv_wsum);
    free(st->o_wsum);
    free(st->gu_wsum);
    free(st->dn_wsum);
    for (int side = 0; side < 2; side++) {
        st->x[side] = nil;
        st->out[side] = nil;
        st->k_cache[side] = nil;
        st->v_cache[side] = nil;
        st->norm1_w[side] = nil;
        st->norm2_w[side] = nil;
        st->attn_sub_w[side] = nil;
        st->ffn_sub_w[side] = nil;
    }
    st->qkv_pos = nil;
    st->qkv_neg = nil;
    st->o_pos = nil;
    st->o_neg = nil;
    st->gu_pos = nil;
    st->gu_neg = nil;
    st->dn_pos = nil;
    st->dn_neg = nil;
    free_apple_family(st, 0);
    free_apple_family(st, 1);
    st->base_cos32 = nil;
    st->base_sin32 = nil;
    st->base_k_hist = nil;
    st->base_v_hist = nil;
    st->base_k_new = nil;
    st->base_v_new = nil;
    st->base_mask = nil;
    st->exec_l0 = nil;
    free(st);
}

static bm_status wait_event_spin(id<MTLCommandBuffer> cb, uint64_t val)
{
    uint64_t deadline = bm_cpu_now_ns() + BN_SPIN_TIMEOUT_NS;
    while (bn_event.signaledValue < val) {
        if (bm_cpu_now_ns() > deadline) {
            [bn_event waitUntilSignaledValue:val timeoutMS:1000];
            if (bn_event.signaledValue < val) {
                return BM_ERR_GPU;
            }
            break;
        }
        __asm__ volatile("yield");
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static double combine_gpu_span(id<MTLCommandBuffer> a, id<MTLCommandBuffer> b)
{
    CFTimeInterval s0 = a.GPUStartTime, e0 = a.GPUEndTime;
    CFTimeInterval s1 = b.GPUStartTime, e1 = b.GPUEndTime;
    int v0 = (e0 > s0 && s0 > 0.0);
    int v1 = (e1 > s1 && s1 > 0.0);
    if (v0 && v1) {
        CFTimeInterval s = s0 < s1 ? s0 : s1;
        CFTimeInterval e = e0 > e1 ? e0 : e1;
        return (e - s) * 1e9;
    }
    if (v0) {
        return (e0 - s0) * 1e9;
    }
    if (v1) {
        return (e1 - s1) * 1e9;
    }
    return 0.0;
}

static bm_status run_base_once(const bn_vs_state *st, bn_base_id cand,
                               int use_event, double *gpu_ns_out)
{
    const int fam = (cand >= BN_BASE_U4_L1) ? 1 : 0;
    const int is_exec = (cand == BN_BASE_F16_EXEC || cand == BN_BASE_U4_EXEC);
    const int is_l0 = (cand == BN_BASE_F16_L0 || cand == BN_BASE_U4_L0);
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [bn_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *cb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        if (is_exec) {
            if (st->exec[fam] == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->exec[fam] encodeToCommandBuffer:cb
                                     inputsArray:st->exec_inputs[fam]
                                    resultsArray:st->exec_results[fam]
                             executionDescriptor:nil];
        } else {
            [st->graph[fam] encodeToCommandBuffer:cb
                                            feeds:st->feeds[fam]
                                 targetOperations:nil
                                resultsDictionary:st->results[fam]
                              executionDescriptor:is_l0 ? st->exec_l0 : nil];
        }
        if (use_event && gpu_ns_out == NULL) {
            uint64_t val = ++bn_signals;
            [cb encodeSignalEvent:bn_event value:val];
            [cb commit];
            return wait_event_spin(cb, val);
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = combine_gpu_span(raw, cb);
        }
        return BM_OK;
    }
}

static bm_status run_ours_once(const bn_vs_state *st, int force_wait,
                               double *gpu_ns_out)
{
    double dummy = 0.0;
    double *gptr =
        gpu_ns_out != NULL ? gpu_ns_out : (force_wait ? &dummy : NULL);
    return bm_transformer_bitnet_run(
        st->layer, &st->ours_w, (__bridge void *)st->x[VS_OURS],
        (__bridge void *)st->k_cache[VS_OURS],
        (__bridge void *)st->v_cache[VS_OURS],
        (__bridge void *)st->out[VS_OURS], st->seq_q, st->pos_offset,
        BM_TRANSFORMER_AUTO, gptr);
}

static bm_status bn_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    bn_vs_state *st = ctx;
    @autoreleasepool {
        uint64_t begin = bm_cpu_now_ns();
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status status =
                (side == VS_OURS)
                    ? run_ours_once(st, st->ours_gpu_use_wait, NULL)
                    : run_base_once(st, st->base_id, st->base_use_event, NULL);
            if (status != BM_OK) {
                return status;
            }
        }
        *ns = bm_cpu_now_ns() - begin;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Fast parallel double-precision CPU reference (independent of libbaremetal)
// ---------------------------------------------------------------------------

static void ref_rmsnorm_f64(const double *in, const uint16_t *w, double *out,
                            uint32_t rows, uint32_t dim, float eps)
{
    for (uint32_t r = 0u; r < rows; r++) {
        const double *ir = in + (size_t)r * dim;
        double *orow = out + (size_t)r * dim;
        double ss = 0.0;
        for (uint32_t j = 0u; j < dim; j++) {
            ss += ir[j] * ir[j];
        }
        double inv = 1.0 / sqrt(ss / (double)dim + (double)eps);
        for (uint32_t j = 0u; j < dim; j++) {
            orow[j] = (ir[j] * inv) * (double)f16_to_f32(w[j]);
        }
    }
}

static void ref_quant_f64(const double *v, uint32_t rows, uint32_t dim,
                          double qmax, double *q_as_f64, double *scale_out)
{
    for (uint32_t r = 0u; r < rows; r++) {
        const double *vr = v + (size_t)r * dim;
        double *qr = q_as_f64 + (size_t)r * dim;
        double amax = 0.0;
        for (uint32_t c = 0u; c < dim; c++) {
            double a = fabs(vr[c]);
            if (a > amax) {
                amax = a;
            }
        }
        if (!(amax > 0.0)) {
            scale_out[r] = 0.0;
            memset(qr, 0, (size_t)dim * sizeof(double));
            continue;
        }
        scale_out[r] = amax / qmax;
        double inv_s = qmax / amax;
        for (uint32_t c = 0u; c < dim; c++) {
            double q = rint(vr[c] * inv_s);
            if (q > qmax) {
                q = qmax;
            } else if (q < -qmax) {
                q = -qmax;
            }
            qr[c] = q;
        }
    }
}

static void unpack_ternary_rows_f64_par(const uint32_t *wp, const uint32_t *wn,
                                        uint32_t r0, uint32_t rcnt, uint32_t k,
                                        double *out)
{
    const size_t kw = bm_bitnet_k_words(k);
    dispatch_apply(rcnt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t ri) {
                     uint32_t r = r0 + (uint32_t)ri;
                     const uint32_t *pr = wp + (size_t)r * kw;
                     const uint32_t *nr = wn + (size_t)r * kw;
                     double *dr = out + ri * k;
                     for (size_t wi = 0u; wi < kw; wi++) {
                         uint32_t pv = pr[wi], nv = nr[wi];
                         uint32_t base = (uint32_t)(wi << 5);
                         uint32_t lim = (base + 32u <= k) ? 32u : (k - base);
                         for (uint32_t b = 0u; b < lim; b++) {
                             dr[base + b] = (double)((int)((pv >> b) & 1u) -
                                                     (int)((nv >> b) & 1u));
                         }
                     }
                   });
}

static bm_status ternary_matmul_f64_fast(const double *a_q,
                                         const double *row_scales, uint32_t m,
                                         uint32_t n_off, uint32_t n_cnt,
                                         uint32_t k, const uint32_t *wp,
                                         const uint32_t *wn, float w_scale,
                                         double *c, uint32_t ldc)
{
    const uint32_t chunk = 512u;
    double *wbuf = malloc((size_t)chunk * k * sizeof(double));
    if (wbuf == NULL) {
        return BM_ERR_MEMORY;
    }
    for (uint32_t r = 0u; r < n_cnt; r += chunk) {
        uint32_t rc = (r + chunk <= n_cnt) ? chunk : (n_cnt - r);
        unpack_ternary_rows_f64_par(wp, wn, n_off + r, rc, k, wbuf);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)rc,
                    (int)k, 1.0, a_q, (int)k, wbuf, (int)k, 0.0, c + r,
                    (int)ldc);
    }
    for (uint32_t i = 0u; i < m; i++) {
        double sc = row_scales[i] * (double)w_scale;
        double *cr = c + (size_t)i * ldc;
        for (uint32_t j = 0u; j < n_cnt; j++) {
            cr[j] *= sc;
        }
    }
    free(wbuf);
    return BM_OK;
}

typedef struct bn_ref_data {
    uint32_t n_toks;
    uint32_t tok_idx[BN_SAMPLE_TOKENS];
    double *out_ref; // [n_toks, H]
    double *k_ref;   // [n_toks, Hkv * D]
    double *v_ref;   // [n_toks, Hkv * D]
} bn_ref_data;

static void pick_sample_tokens(uint32_t M, uint32_t *out, uint32_t *cnt_out)
{
    if (M <= BN_SAMPLE_TOKENS) {
        for (uint32_t i = 0u; i < M; i++) {
            out[i] = i;
        }
        *cnt_out = M;
        return;
    }
    out[0] = 0u;
    out[1] = M / 2u;
    out[2] = M - 1u;
    uint32_t cnt = 3u;
    uint64_t rng = 0x73b17e5ull ^ M;
    while (cnt < BN_SAMPLE_TOKENS) {
        uint32_t t = (uint32_t)(splitmix64(&rng) % M);
        int dup = 0;
        for (uint32_t k = 0u; k < cnt; k++) {
            if (out[k] == t) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            out[cnt++] = t;
        }
    }
    *cnt_out = cnt;
}

static bm_status compute_ref_f64(const bn_vs_state *st, bn_ref_data *ref)
{
    memset(ref, 0, sizeof *ref);
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t H = st->desc.hidden_dim;
    const uint32_t inter = st->desc.intermediate_dim;
    const uint32_t Hq = st->desc.heads_q;
    const uint32_t Hkv = st->desc.heads_kv;
    const uint32_t D = st->desc.head_dim;
    const uint32_t hd = D / 2u;
    const uint32_t kv_dim = Hkv * D;
    const double qmax = (double)st->qmax;

    pick_sample_tokens(M, ref->tok_idx, &ref->n_toks);
    const uint32_t S = ref->n_toks;

    ref->out_ref = malloc((size_t)S * H * sizeof(double));
    ref->k_ref = malloc((size_t)S * kv_dim * sizeof(double));
    ref->v_ref = malloc((size_t)S * kv_dim * sizeof(double));
    double *x_all = malloc((size_t)M * H * sizeof(double));
    double *h1_all = malloc((size_t)M * H * sizeof(double));
    double *q1_all = malloc((size_t)M * H * sizeof(double));
    double *s1_all = malloc((size_t)M * sizeof(double));
    double *kv_new = malloc((size_t)M * (2u * kv_dim) * sizeof(double));
    double *k_full = malloc((size_t)Hkv * C * D * sizeof(double));
    double *v_full = malloc((size_t)Hkv * C * D * sizeof(double));
    double *x_s = malloc((size_t)S * H * sizeof(double));
    double *q1_s = malloc((size_t)S * H * sizeof(double));
    double *s1_s = malloc((size_t)S * sizeof(double));
    double *q_s = malloc((size_t)S * H * sizeof(double));
    double *attn_s = calloc((size_t)S * H, sizeof(double));
    double *attn_n = malloc((size_t)S * H * sizeof(double));
    double *qo_s = malloc((size_t)S * H * sizeof(double));
    double *so_s = malloc((size_t)S * sizeof(double));
    double *o_s = malloc((size_t)S * H * sizeof(double));
    double *res_s = malloc((size_t)S * H * sizeof(double));
    double *h2_s = malloc((size_t)S * H * sizeof(double));
    double *q2_s = malloc((size_t)S * H * sizeof(double));
    double *s2_s = malloc((size_t)S * sizeof(double));
    double *gu_s = malloc((size_t)S * st->n_gu * sizeof(double));
    double *ffn_s = malloc((size_t)S * inter * sizeof(double));
    double *ffn_n = malloc((size_t)S * inter * sizeof(double));
    double *qd_s = malloc((size_t)S * inter * sizeof(double));
    double *sd_s = malloc((size_t)S * sizeof(double));
    double *dn_s = malloc((size_t)S * H * sizeof(double));
    double *scores = malloc((size_t)C * sizeof(double));
    if (!ref->out_ref || !ref->k_ref || !ref->v_ref || !x_all || !h1_all ||
        !q1_all || !s1_all || !kv_new || !k_full || !v_full || !x_s || !q1_s ||
        !s1_s || !q_s || !attn_s || !attn_n || !qo_s || !so_s || !o_s ||
        !res_s || !h2_s || !q2_s || !s2_s || !gu_s || !ffn_s || !ffn_n ||
        !qd_s || !sd_s || !dn_s || !scores) {
        free(x_all);
        free(h1_all);
        free(q1_all);
        free(s1_all);
        free(kv_new);
        free(k_full);
        free(v_full);
        free(x_s);
        free(q1_s);
        free(s1_s);
        free(q_s);
        free(attn_s);
        free(attn_n);
        free(qo_s);
        free(so_s);
        free(o_s);
        free(res_s);
        free(h2_s);
        free(q2_s);
        free(s2_s);
        free(gu_s);
        free(ffn_s);
        free(ffn_n);
        free(qd_s);
        free(sd_s);
        free(dn_s);
        free(scores);
        return BM_ERR_MEMORY;
    }

    const uint16_t *xp = st->x[VS_OURS].contents;
    const uint16_t *n1p = st->norm1_w[VS_OURS].contents;
    const uint16_t *n2p = st->norm2_w[VS_OURS].contents;
    const uint16_t *asp = st->attn_sub_w[VS_OURS].contents;
    const uint16_t *fsp = st->ffn_sub_w[VS_OURS].contents;
    const uint16_t *kinit = st->k_cache[VS_OURS].contents;
    const uint16_t *vinit = st->v_cache[VS_OURS].contents;

    for (size_t i = 0u; i < (size_t)M * H; i++) {
        x_all[i] = (double)f16_to_f32(xp[i]);
    }
    ref_rmsnorm_f64(x_all, n1p, h1_all, M, H, st->desc.eps);
    ref_quant_f64(h1_all, M, H, qmax, q1_all, s1_all);

    for (uint32_t si = 0u; si < S; si++) {
        uint32_t r = ref->tok_idx[si];
        memcpy(x_s + (size_t)si * H, x_all + (size_t)r * H,
               (size_t)H * sizeof(double));
        memcpy(q1_s + (size_t)si * H, q1_all + (size_t)r * H,
               (size_t)H * sizeof(double));
        s1_s[si] = s1_all[r];
    }

    // K & V projections for all M tokens; Q for S sampled tokens
    bm_status status = ternary_matmul_f64_fast(
        q1_all, s1_all, M, H, 2u * kv_dim, H, st->qkv_pos.contents,
        st->qkv_neg.contents, st->qkv_scale, kv_new, 2u * kv_dim);
    if (status == BM_OK) {
        status = ternary_matmul_f64_fast(
            q1_s, s1_s, S, 0u, H, H, st->qkv_pos.contents, st->qkv_neg.contents,
            st->qkv_scale, q_s, H);
    }

    double inv_freq[64];
    for (uint32_t j = 0u; j < hd; j++) {
        inv_freq[j] =
            pow((double)st->desc.rope_theta, -2.0 * (double)j / (double)D);
    }
    if (status == BM_OK) {
        for (uint32_t h = 0u; h < Hkv; h++) {
            for (uint32_t t = 0u; t < pos; t++) {
                size_t idx = ((size_t)h * C + t) * D;
                for (uint32_t d = 0u; d < D; d++) {
                    k_full[idx + d] = (double)f16_to_f32(kinit[idx + d]);
                    v_full[idx + d] = (double)f16_to_f32(vinit[idx + d]);
                }
            }
            for (uint32_t s = 0u; s < M; s++) {
                uint32_t p = pos + s;
                const double *kr = kv_new + (size_t)s * (2u * kv_dim) + h * D;
                const double *vr =
                    kv_new + (size_t)s * (2u * kv_dim) + kv_dim + h * D;
                double *kd = k_full + ((size_t)h * C + p) * D;
                double *vd = v_full + ((size_t)h * C + p) * D;
                for (uint32_t j = 0u; j < hd; j++) {
                    double ang = (double)p * inv_freq[j];
                    double cv = cos(ang), sv = sin(ang);
                    kd[j] = kr[j] * cv - kr[hd + j] * sv;
                    kd[hd + j] = kr[hd + j] * cv + kr[j] * sv;
                }
                memcpy(vd, vr, (size_t)D * sizeof(double));
            }
        }
        for (uint32_t si = 0u; si < S; si++) {
            uint32_t p = pos + ref->tok_idx[si];
            for (uint32_t h = 0u; h < Hkv; h++) {
                memcpy(ref->k_ref + (size_t)si * kv_dim + h * D,
                       k_full + ((size_t)h * C + p) * D,
                       (size_t)D * sizeof(double));
                memcpy(ref->v_ref + (size_t)si * kv_dim + h * D,
                       v_full + ((size_t)h * C + p) * D,
                       (size_t)D * sizeof(double));
            }
        }

        const double sc_att = 1.0 / sqrt((double)D);
        const uint32_t g_ratio = Hq / Hkv;
        for (uint32_t si = 0u; si < S; si++) {
            uint32_t t = ref->tok_idx[si];
            uint32_t p = pos + t;
            uint32_t lim = (M > 1u) ? (p + 1u) : C;
            for (uint32_t h = 0u; h < Hq; h++) {
                double qrot[128];
                const double *qr = q_s + (size_t)si * H + h * D;
                for (uint32_t j = 0u; j < hd; j++) {
                    double ang = (double)p * inv_freq[j];
                    double cv = cos(ang), sv = sin(ang);
                    qrot[j] = qr[j] * cv - qr[hd + j] * sv;
                    qrot[hd + j] = qr[hd + j] * cv + qr[j] * sv;
                }
                uint32_t kh = h / g_ratio;
                double mx = -INFINITY;
                for (uint32_t j = 0u; j < lim; j++) {
                    const double *kr = k_full + ((size_t)kh * C + j) * D;
                    double dot = 0.0;
                    for (uint32_t c = 0u; c < D; c++) {
                        dot += qrot[c] * kr[c];
                    }
                    scores[j] = dot * sc_att;
                    if (scores[j] > mx) {
                        mx = scores[j];
                    }
                }
                double sm = 0.0;
                for (uint32_t j = 0u; j < lim; j++) {
                    scores[j] = exp(scores[j] - mx);
                    sm += scores[j];
                }
                double *ao = attn_s + (size_t)si * H + h * D;
                for (uint32_t j = 0u; j < lim; j++) {
                    double wt = scores[j] / sm;
                    const double *vr = v_full + ((size_t)kh * C + j) * D;
                    for (uint32_t c = 0u; c < D; c++) {
                        ao[c] += wt * vr[c];
                    }
                }
            }
        }

        // Attn SubLN + Quant + O projection
        ref_rmsnorm_f64(attn_s, asp, attn_n, S, H, st->desc.eps);
        ref_quant_f64(attn_n, S, H, qmax, qo_s, so_s);
        status = ternary_matmul_f64_fast(qo_s, so_s, S, 0u, H, H,
                                         st->o_pos.contents, st->o_neg.contents,
                                         st->o_scale, o_s, H);
    }
    if (status == BM_OK) {
        for (size_t i = 0u; i < (size_t)S * H; i++) {
            res_s[i] = x_s[i] + o_s[i];
        }
        ref_rmsnorm_f64(res_s, n2p, h2_s, S, H, st->desc.eps);
        ref_quant_f64(h2_s, S, H, qmax, q2_s, s2_s);
        status = ternary_matmul_f64_fast(
            q2_s, s2_s, S, 0u, st->n_gu, H, st->gu_pos.contents,
            st->gu_neg.contents, st->gu_scale, gu_s, st->n_gu);
    }
    if (status == BM_OK) {
        for (uint32_t si = 0u; si < S; si++) {
            for (uint32_t j = 0u; j < inter; j++) {
                double gv = gu_s[(size_t)si * st->n_gu + j];
                double uv = gu_s[(size_t)si * st->n_gu + inter + j];
                ffn_s[(size_t)si * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
            }
        }
        ref_rmsnorm_f64(ffn_s, fsp, ffn_n, S, inter, st->desc.eps);
        ref_quant_f64(ffn_n, S, inter, qmax, qd_s, sd_s);
        status = ternary_matmul_f64_fast(
            qd_s, sd_s, S, 0u, H, inter, st->dn_pos.contents,
            st->dn_neg.contents, st->dn_scale, dn_s, H);
    }
    if (status == BM_OK) {
        for (size_t i = 0u; i < (size_t)S * H; i++) {
            ref->out_ref[i] = res_s[i] + dn_s[i];
        }
    }

    free(x_all);
    free(h1_all);
    free(q1_all);
    free(s1_all);
    free(kv_new);
    free(k_full);
    free(v_full);
    free(x_s);
    free(q1_s);
    free(s1_s);
    free(q_s);
    free(attn_s);
    free(attn_n);
    free(qo_s);
    free(so_s);
    free(o_s);
    free(res_s);
    free(h2_s);
    free(q2_s);
    free(s2_s);
    free(gu_s);
    free(ffn_s);
    free(ffn_n);
    free(qd_s);
    free(sd_s);
    free(dn_s);
    free(scores);
    return status;
}

static void check_side(const bn_vs_state *st, const bn_ref_data *ref, int side,
                       int *pass_out, char *text, size_t size)
{
    const uint32_t H = st->desc.hidden_dim;
    const uint32_t Hkv = st->desc.heads_kv;
    const uint32_t D = st->desc.head_dim;
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t kv_dim = Hkv * D;
    const uint16_t *op = st->out[side].contents;
    const double out_atol = st->is_a4 ? BN_OUT_ATOL_A4 : BN_OUT_ATOL_A8;
    const double out_rtol = st->is_a4 ? BN_OUT_RTOL_A4 : BN_OUT_RTOL_A8;
    const double out_mae_tol = st->is_a4 ? BN_OUT_MAE_A4 : BN_OUT_MAE_A8;
    const double kv_atol = st->is_a4 ? BN_KV_ATOL_A4 : BN_KV_ATOL_A8;
    const double kv_rtol = st->is_a4 ? BN_KV_RTOL_A4 : BN_KV_RTOL_A8;

    uint64_t checked = 0u;
    uint64_t failed = 0u;
    uint64_t out_checked = 0u;
    double out_sum_err = 0.0;
    double max_err = 0.0;
    double tol_at_max = 0.0;

    for (uint32_t si = 0u; si < ref->n_toks; si++) {
        uint32_t t = ref->tok_idx[si];
        const uint16_t *orow = op + (size_t)t * H;
        const double *rrow = ref->out_ref + (size_t)si * H;
        for (uint32_t j = 0u; j < H; j++) {
            float gv = f16_to_f32(orow[j]);
            double err = fabs((double)gv - rrow[j]);
            double tol = out_atol + out_rtol * fabs(rrow[j]);
            if (!isfinite(gv) || err > tol) {
                failed++;
            }
            if (isfinite(err)) {
                out_sum_err += err;
                if (err >= max_err) {
                    max_err = err;
                    tol_at_max = tol;
                }
            }
            out_checked++;
            checked++;
        }
        for (uint32_t h = 0u; h < Hkv; h++) {
            const uint16_t *kp =
                (side == VS_OURS)
                    ? ((const uint16_t *)st->k_cache[VS_OURS].contents +
                       ((size_t)h * C + pos + t) * D)
                    : ((const uint16_t *)st->base_k_new.contents +
                       ((size_t)h * M + t) * D);
            const uint16_t *vp =
                (side == VS_OURS)
                    ? ((const uint16_t *)st->v_cache[VS_OURS].contents +
                       ((size_t)h * C + pos + t) * D)
                    : ((const uint16_t *)st->base_v_new.contents +
                       ((size_t)h * M + t) * D);
            const double *kr = ref->k_ref + (size_t)si * kv_dim + h * D;
            const double *vr = ref->v_ref + (size_t)si * kv_dim + h * D;
            for (uint32_t d = 0u; d < D; d++) {
                float kg = f16_to_f32(kp[d]);
                double ke = fabs((double)kg - kr[d]);
                double kt = kv_atol + kv_rtol * fabs(kr[d]);
                if (!isfinite(kg) || ke > kt) {
                    failed++;
                }
                if (isfinite(ke) && ke >= max_err) {
                    max_err = ke;
                    tol_at_max = kt;
                }
                float vg = f16_to_f32(vp[d]);
                double ve = fabs((double)vg - vr[d]);
                double vt = kv_atol + kv_rtol * fabs(vr[d]);
                if (!isfinite(vg) || ve > vt) {
                    failed++;
                }
                if (isfinite(ve) && ve >= max_err) {
                    max_err = ve;
                    tol_at_max = vt;
                }
                checked += 2u;
            }
        }
    }

    double mae = out_checked > 0u ? (out_sum_err / (double)out_checked) : 0.0;
    *pass_out = (failed == 0u && mae <= out_mae_tol);
    double gns = (side == VS_BASE) ? st->base_gpu_ns : st->ours_gpu_ns;
    snprintf(text, size,
             "toks=%u checked=%llu failed=%llu max_err=%.3g mae=%.3g "
             "tol=%.3g gpu_ns=%.1f",
             ref->n_toks, (unsigned long long)checked,
             (unsigned long long)failed, max_err, mae, tol_at_max, gns);
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Single-Graph BitNet b1.58 Layer Builder (FP16 & UInt4)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mps_rmsnorm(MPSGraph *g, MPSGraphTensor *xf,
                                   MPSGraphTensor *wf, float eps)
{
    MPSGraphTensor *mn = [g meanOfTensor:[g squareWithTensor:xf name:nil]
                                    axes:@[ @(-1) ]
                                    name:nil];
    MPSGraphTensor *ep =
        [g constantWithScalar:eps dataType:MPSDataTypeFloat32];
    MPSGraphTensor *rs = [g
        reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:mn
                                                    secondaryTensor:ep
                                                               name:nil]
                                  name:nil];
    return [g multiplicationWithPrimaryTensor:
                  [g multiplicationWithPrimaryTensor:xf
                                     secondaryTensor:rs
                                                name:nil]
                              secondaryTensor:wf
                                         name:nil];
}

static MPSGraphTensor *mps_quant_f16(MPSGraph *g, MPSGraphTensor *vf,
                                     float qmax)
{
    MPSGraphTensor *absv = [g absoluteWithTensor:vf name:nil];
    MPSGraphTensor *amax =
        [g reductionMaximumWithTensor:absv axis:-1 name:nil];
    MPSGraphTensor *zero =
        [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tiny =
        [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cq =
        [g constantWithScalar:qmax dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cnq =
        [g constantWithScalar:-qmax dataType:MPSDataTypeFloat32];
    MPSGraphTensor *safe =
        [g maximumWithPrimaryTensor:amax secondaryTensor:tiny name:nil];
    MPSGraphTensor *inv =
        [g divisionWithPrimaryTensor:cq secondaryTensor:safe name:nil];
    MPSGraphTensor *nz =
        [g greaterThanWithPrimaryTensor:amax secondaryTensor:zero name:nil];
    inv = [g selectWithPredicateTensor:nz
                   truePredicateTensor:inv
                  falsePredicateTensor:zero
                                  name:nil];
    MPSGraphTensor *scale =
        [g divisionWithPrimaryTensor:amax secondaryTensor:cq name:nil];
    MPSGraphTensor *q = [g
        clampWithTensor:[g roundWithTensor:[g multiplicationWithPrimaryTensor:vf
                                                              secondaryTensor:inv
                                                                         name:nil]
                                      name:nil]
         minValueTensor:cnq
         maxValueTensor:cq
                   name:nil];
    return [g castTensor:[g multiplicationWithPrimaryTensor:q
                                            secondaryTensor:scale
                                                       name:nil]
                  toType:MPSDataTypeFloat16
                    name:nil];
}

static MPSGraphTensor *mps_proj_f16(MPSGraph *g, MPSGraphTensor *vf,
                                    MPSGraphTensor *wt_kn, float qmax,
                                    float w_scale)
{
    MPSGraphTensor *a16 = mps_quant_f16(g, vf, qmax);
    MPSGraphTensor *mm = [g matrixMultiplicationWithPrimaryTensor:a16
                                                  secondaryTensor:wt_kn
                                                             name:nil];
    MPSGraphTensor *ws =
        [g constantWithScalar:w_scale dataType:MPSDataTypeFloat32];
    return [g multiplicationWithPrimaryTensor:[g castTensor:mm
                                                     toType:MPSDataTypeFloat32
                                                       name:nil]
                              secondaryTensor:ws
                                         name:nil];
}

static MPSGraphTensor *mps_proj_u4(MPSGraph *g, MPSGraphTensor *vf,
                                   MPSGraphTensor *w_u4, MPSGraphTensor *s_f16,
                                   MPSGraphTensor *z_u4, float qmax,
                                   float w_scale)
{
    MPSGraphTensor *a16 = mps_quant_f16(g, vf, qmax);
    MPSGraphTensor *wd = [g dequantizeTensor:w_u4
                                 scaleTensor:s_f16
                             zeroPointTensor:z_u4
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
    MPSGraphTensor *wt =
        [g transposeTensor:wd dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *mm = [g matrixMultiplicationWithPrimaryTensor:a16
                                                  secondaryTensor:wt
                                                             name:nil];
    MPSGraphTensor *ws =
        [g constantWithScalar:w_scale dataType:MPSDataTypeFloat32];
    return [g multiplicationWithPrimaryTensor:[g castTensor:mm
                                                     toType:MPSDataTypeFloat32
                                                       name:nil]
                              secondaryTensor:ws
                                         name:nil];
}

static MPSGraphTensor *mps_rope_half_f32(MPSGraph *g, MPSGraphTensor *x4,
                                         MPSGraphTensor *c, MPSGraphTensor *s,
                                         uint32_t hd)
{
    MPSGraphTensor *x1 =
        [g sliceTensor:x4 dimension:3 start:0 length:hd name:nil];
    MPSGraphTensor *x2 =
        [g sliceTensor:x4 dimension:3 start:hd length:hd name:nil];
    MPSGraphTensor *y1 = [g
        subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x1
                                                        secondaryTensor:c
                                                                   name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:x2
                                                        secondaryTensor:s
                                                                   name:nil]
                                name:nil];
    MPSGraphTensor *y2 = [g
        additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x2
                                                     secondaryTensor:c
                                                                name:nil]
                  secondaryTensor:[g multiplicationWithPrimaryTensor:x1
                                                     secondaryTensor:s
                                                                name:nil]
                             name:nil];
    return [g castTensor:[g concatTensors:@[ y1, y2 ] dimension:3 name:nil]
                  toType:MPSDataTypeFloat16
                    name:nil];
}

// fam = 0 => FP16 pre-transposed ternary weights; fam = 1 => UInt4 packed
static void build_apple_graph(bn_vs_state *st, int fam)
{
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t H = st->desc.hidden_dim;
    const uint32_t inter = st->desc.intermediate_dim;
    const uint32_t Hq = st->desc.heads_q;
    const uint32_t Hkv = st->desc.heads_kv;
    const uint32_t D = st->desc.head_dim;
    const uint32_t gs = BN_LLAMA3_U4_GS;
    const uint32_t n_qkv = st->n_qkv;
    const uint32_t n_gu = st->n_gu;

    MPSGraph *g = [MPSGraph new];
    NSMutableDictionary *feeds = [NSMutableDictionary new];
    NSMutableDictionary *ftypes = [NSMutableDictionary new];
    void (^add_feed)(MPSGraphTensor *, id<MTLBuffer>, NSArray *, MPSDataType) =
        ^(MPSGraphTensor *t, id<MTLBuffer> b, NSArray *sh, MPSDataType dt) {
          feeds[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                             shape:sh
                                                          dataType:dt];
          ftypes[t] = [[MPSGraphShapedType alloc] initWithShape:sh dataType:dt];
        };

    MPSGraphTensor *tx = [g placeholderWithShape:@[ @(M), @(H) ]
                                        dataType:MPSDataTypeFloat16
                                            name:@"x"];
    MPSGraphTensor *tn1 = [g placeholderWithShape:@[ @1, @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"n1"];
    MPSGraphTensor *tn2 = [g placeholderWithShape:@[ @1, @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"n2"];
    MPSGraphTensor *tas = [g placeholderWithShape:@[ @1, @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"as"];
    MPSGraphTensor *tfs = [g placeholderWithShape:@[ @1, @(inter) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"fs"];
    MPSGraphTensor *tc = [g placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"cos"];
    MPSGraphTensor *ts = [g placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"sin"];
    add_feed(tx, st->x[VS_BASE], @[ @(M), @(H) ], MPSDataTypeFloat16);
    add_feed(tn1, st->norm1_w[VS_BASE], @[ @1, @(H) ], MPSDataTypeFloat16);
    add_feed(tn2, st->norm2_w[VS_BASE], @[ @1, @(H) ], MPSDataTypeFloat16);
    add_feed(tas, st->attn_sub_w[VS_BASE], @[ @1, @(H) ], MPSDataTypeFloat16);
    add_feed(tfs, st->ffn_sub_w[VS_BASE], @[ @1, @(inter) ],
             MPSDataTypeFloat16);
    add_feed(tc, st->base_cos32, @[ @1, @1, @(M), @(D / 2u) ],
             MPSDataTypeFloat32);
    add_feed(ts, st->base_sin32, @[ @1, @1, @(M), @(D / 2u) ],
             MPSDataTypeFloat32);

    MPSGraphTensor *xf = [g castTensor:tx toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *h1 = mps_rmsnorm(
        g, xf, [g castTensor:tn1 toType:MPSDataTypeFloat32 name:nil],
        st->desc.eps);

    MPSGraphTensor *qkv = nil;
    if (fam == 0) {
        MPSGraphTensor *tw = [g placeholderWithShape:@[ @(H), @(n_qkv) ]
                                            dataType:MPSDataTypeFloat16
                                                name:@"wqkv"];
        add_feed(tw, st->f16_qkv, @[ @(H), @(n_qkv) ], MPSDataTypeFloat16);
        qkv = mps_proj_f16(g, h1, tw, st->qmax, st->qkv_scale);
    } else {
        MPSGraphTensor *tw = [g placeholderWithShape:@[ @(n_qkv), @(H) ]
                                            dataType:MPSDataTypeUInt4
                                                name:@"wqkv"];
        MPSGraphTensor *tsq = [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"sqkv"];
        MPSGraphTensor *tz = [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                            dataType:MPSDataTypeUInt4
                                                name:@"zqkv"];
        add_feed(tw, st->u4_qkv, @[ @(n_qkv), @(H) ], MPSDataTypeUInt4);
        add_feed(tsq, st->u4_sqkv, @[ @(n_qkv), @(H / gs) ],
                 MPSDataTypeFloat16);
        add_feed(tz, st->u4_zqkv, @[ @(n_qkv), @(H / gs) ], MPSDataTypeUInt4);
        qkv = mps_proj_u4(g, h1, tw, tsq, tz, st->qmax, st->qkv_scale);
    }

    MPSGraphTensor *q4 = [g
        transposeTensor:[g reshapeTensor:[g sliceTensor:qkv
                                              dimension:1
                                                  start:0
                                                 length:H
                                                   name:nil]
                               withShape:@[ @1, @(M), @(Hq), @(D) ]
                                    name:nil]
              dimension:1
          withDimension:2
                   name:nil];
    MPSGraphTensor *k4 = [g
        transposeTensor:[g reshapeTensor:[g sliceTensor:qkv
                                              dimension:1
                                                  start:H
                                                 length:Hkv * D
                                                   name:nil]
                               withShape:@[ @1, @(M), @(Hkv), @(D) ]
                                    name:nil]
              dimension:1
          withDimension:2
                   name:nil];
    MPSGraphTensor *v4 = [g
        castTensor:[g transposeTensor:[g reshapeTensor:
                                             [g sliceTensor:qkv
                                                  dimension:1
                                                      start:H + Hkv * D
                                                     length:Hkv * D
                                                       name:nil]
                                             withShape:@[ @1, @(M), @(Hkv),
                                                          @(D) ]
                                                  name:nil]
                            dimension:1
                        withDimension:2
                                 name:nil]
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *qr = mps_rope_half_f32(g, q4, tc, ts, D / 2u);
    MPSGraphTensor *kr = mps_rope_half_f32(g, k4, tc, ts, D / 2u);

    MPSGraphTensor *k_all = kr, *v_all = v4;
    if (pos > 0u) {
        MPSGraphTensor *tkh =
            [g placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                           dataType:MPSDataTypeFloat16
                               name:@"kh"];
        MPSGraphTensor *tvh =
            [g placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                           dataType:MPSDataTypeFloat16
                               name:@"vh"];
        add_feed(tkh, st->base_k_hist, @[ @1, @(Hkv), @(pos), @(D) ],
                 MPSDataTypeFloat16);
        add_feed(tvh, st->base_v_hist, @[ @1, @(Hkv), @(pos), @(D) ],
                 MPSDataTypeFloat16);
        k_all = [g concatTensors:@[ tkh, kr ] dimension:2 name:nil];
        v_all = [g concatTensors:@[ tvh, v4 ] dimension:2 name:nil];
    }

    MPSGraphTensor *att4 = nil;
    if (M > 1u) {
        if (@available(macOS 27.0, *)) {
            MPSGraphSDPADescriptor *sdesc = [MPSGraphSDPADescriptor new];
            sdesc.scale = 1.0f / sqrtf((float)D);
            sdesc.isCausal = YES;
            att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                     keyTensor:k_all
                                                   valueTensor:v_all
                                                    descriptor:sdesc
                                                          name:@"sdpa"];
        } else {
            MPSGraphTensor *tm = [g placeholderWithShape:@[ @1, @1, @(M), @(C) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:@"mask"];
            add_feed(tm, st->base_mask, @[ @1, @1, @(M), @(C) ],
                     MPSDataTypeFloat16);
            att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                     keyTensor:k_all
                                                   valueTensor:v_all
                                                    maskTensor:tm
                                                         scale:1.0f /
                                                               sqrtf((float)D)
                                                          name:@"sdpa"];
        }
    } else {
        att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                 keyTensor:k_all
                                               valueTensor:v_all
                                                maskTensor:nil
                                                     scale:1.0f / sqrtf((float)D)
                                                      name:@"sdpa"];
    }

    MPSGraphTensor *att_f = [g
        castTensor:[g reshapeTensor:[g transposeTensor:att4
                                             dimension:1
                                         withDimension:2
                                                  name:nil]
                          withShape:@[ @(M), @(H) ]
                               name:nil]
            toType:MPSDataTypeFloat32
              name:nil];
    att_f = mps_rmsnorm(
        g, att_f, [g castTensor:tas toType:MPSDataTypeFloat32 name:nil],
        st->desc.eps);

    MPSGraphTensor *o_f = nil;
    if (fam == 0) {
        MPSGraphTensor *two = [g placeholderWithShape:@[ @(H), @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"wo"];
        add_feed(two, st->f16_o, @[ @(H), @(H) ], MPSDataTypeFloat16);
        o_f = mps_proj_f16(g, att_f, two, st->qmax, st->o_scale);
    } else {
        MPSGraphTensor *two = [g placeholderWithShape:@[ @(H), @(H) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"wo"];
        MPSGraphTensor *tso = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"so"];
        MPSGraphTensor *tzo = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"zo"];
        add_feed(two, st->u4_o, @[ @(H), @(H) ], MPSDataTypeUInt4);
        add_feed(tso, st->u4_so, @[ @(H), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzo, st->u4_zo, @[ @(H), @(H / gs) ], MPSDataTypeUInt4);
        o_f = mps_proj_u4(g, att_f, two, tso, tzo, st->qmax, st->o_scale);
    }

    MPSGraphTensor *res_f =
        [g additionWithPrimaryTensor:xf secondaryTensor:o_f name:nil];
    MPSGraphTensor *h2 = mps_rmsnorm(
        g, res_f, [g castTensor:tn2 toType:MPSDataTypeFloat32 name:nil],
        st->desc.eps);

    MPSGraphTensor *gu_f = nil;
    if (fam == 0) {
        MPSGraphTensor *twgu = [g placeholderWithShape:@[ @(H), @(n_gu) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:@"wgu"];
        add_feed(twgu, st->f16_gu, @[ @(H), @(n_gu) ], MPSDataTypeFloat16);
        gu_f = mps_proj_f16(g, h2, twgu, st->qmax, st->gu_scale);
    } else {
        MPSGraphTensor *twgu = [g placeholderWithShape:@[ @(n_gu), @(H) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:@"wgu"];
        MPSGraphTensor *tsgu = [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:@"sgu"];
        MPSGraphTensor *tzgu = [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:@"zgu"];
        add_feed(twgu, st->u4_gu, @[ @(n_gu), @(H) ], MPSDataTypeUInt4);
        add_feed(tsgu, st->u4_sgu, @[ @(n_gu), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzgu, st->u4_zgu, @[ @(n_gu), @(H / gs) ], MPSDataTypeUInt4);
        gu_f = mps_proj_u4(g, h2, twgu, tsgu, tzgu, st->qmax, st->gu_scale);
    }

    MPSGraphTensor *gt =
        [g sliceTensor:gu_f dimension:1 start:0 length:inter name:nil];
    MPSGraphTensor *ut =
        [g sliceTensor:gu_f dimension:1 start:inter length:inter name:nil];
    MPSGraphTensor *silu =
        [g multiplicationWithPrimaryTensor:gt
                           secondaryTensor:[g sigmoidWithTensor:gt name:nil]
                                      name:nil];
    MPSGraphTensor *ffn_f =
        [g multiplicationWithPrimaryTensor:silu secondaryTensor:ut name:nil];
    ffn_f = mps_rmsnorm(
        g, ffn_f, [g castTensor:tfs toType:MPSDataTypeFloat32 name:nil],
        st->desc.eps);

    MPSGraphTensor *dn_f = nil;
    if (fam == 0) {
        MPSGraphTensor *twd = [g placeholderWithShape:@[ @(inter), @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"wd"];
        add_feed(twd, st->f16_dn, @[ @(inter), @(H) ], MPSDataTypeFloat16);
        dn_f = mps_proj_f16(g, ffn_f, twd, st->qmax, st->dn_scale);
    } else {
        MPSGraphTensor *twd = [g placeholderWithShape:@[ @(H), @(inter) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"wd"];
        MPSGraphTensor *tsd = [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"sd"];
        MPSGraphTensor *tzd = [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"zd"];
        add_feed(twd, st->u4_dn, @[ @(H), @(inter) ], MPSDataTypeUInt4);
        add_feed(tsd, st->u4_sdn, @[ @(H), @(inter / gs) ], MPSDataTypeFloat16);
        add_feed(tzd, st->u4_zdn, @[ @(H), @(inter / gs) ], MPSDataTypeUInt4);
        dn_f = mps_proj_u4(g, ffn_f, twd, tsd, tzd, st->qmax, st->dn_scale);
    }

    MPSGraphTensor *yout = [g
        castTensor:[g additionWithPrimaryTensor:res_f
                                secondaryTensor:dn_f
                                           name:nil]
            toType:MPSDataTypeFloat16
              name:nil];

    MPSGraphTensorData *d_out =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out[VS_BASE]
                                                shape:@[ @(M), @(H) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *d_kn =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_k_new
                                                shape:@[ @1, @(Hkv), @(M), @(D) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *d_vn =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_v_new
                                                shape:@[ @1, @(Hkv), @(M), @(D) ]
                                             dataType:MPSDataTypeFloat16];

    st->graph[fam] = g;
    st->feeds[fam] = feeds;
    st->ftypes[fam] = ftypes;
    st->results[fam] = @{yout : d_out, kr : d_kn, v4 : d_vn};
    st->targets[fam] = @[ yout, kr, v4 ];
}

static void compile_apple_exec(bn_vs_state *st, int fam)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:bn_device];
    MPSGraphExecutable *ex =
        [st->graph[fam] compileWithDevice:gdev
                                    feeds:st->ftypes[fam]
                            targetTensors:st->targets[fam]
                         targetOperations:nil
                    compilationDescriptor:cd];
    if (ex == nil) {
        return;
    }
    // Explicitly map BOTH exec.feedTensors AND exec.targetTensors because
    // compileWithDevice: can reorder targetTensors on macOS 27.2.
    NSMutableArray<MPSGraphTensorData *> *ordered_in = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *ordered_out = [NSMutableArray new];
    for (MPSGraphTensor *ft in ex.feedTensors) {
        MPSGraphTensorData *td = st->feeds[fam][ft];
        if (td == nil) {
            return;
        }
        [ordered_in addObject:td];
    }
    for (MPSGraphTensor *tt in ex.targetTensors) {
        MPSGraphTensorData *td = st->results[fam][tt];
        if (td == nil) {
            return;
        }
        [ordered_out addObject:td];
    }
    if (ordered_out.count != 3u) {
        return;
    }
    st->exec[fam] = ex;
    st->exec_inputs[fam] = ordered_in;
    st->exec_results[fam] = ordered_out;
}

static bm_status trial_base(const bn_vs_state *st, bn_base_id cand,
                            int use_event, double *wall_ns_out,
                            double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 3 || warmed < BN_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_base_once(st, cand, use_event, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0u ? dt : 1u;
        if (w >= 32) {
            break;
        }
    }
    double walls[BN_TRIAL_SAMPLES];
    double gpus[BN_TRIAL_SAMPLES];
    for (int i = 0; i < BN_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_base_once(st, cand, use_event,
                                         gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, BN_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[BN_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, BN_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[BN_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_ours(const bn_vs_state *st, int force_wait,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 5 || warmed < BN_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_ours_once(st, force_wait, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0u ? dt : 1u;
        if (w >= 32) {
            break;
        }
    }
    double walls[BN_TRIAL_SAMPLES];
    double gpus[BN_TRIAL_SAMPLES];
    for (int i = 0; i < BN_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status =
            run_ours_once(st, force_wait, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, BN_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[BN_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, BN_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[BN_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static void fill_u4_ones(id<MTLBuffer> sc_buf, id<MTLBuffer> zp_buf)
{
    uint16_t *sp = sc_buf.contents;
    const size_t cnt = sc_buf.length / 2u;
    const uint16_t one = f32_to_f16(1.0f);
    for (size_t i = 0u; i < cnt; i++) {
        sp[i] = one;
    }
    memset(zp_buf.contents, 0x11, zp_buf.length);
}

bm_status vs_transformer_bitnet_prepare(const vs_request *request,
                                        vs_pair *pair, char *message,
                                        size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    int is_prefill = 0;
    int is_a4 = 0;
    if (strcmp(request->name, "transformer.bitnet.decode") == 0) {
        is_prefill = 0;
        is_a4 = 0;
    } else if (strcmp(request->name, "transformer.bitnet.prefill") == 0) {
        is_prefill = 1;
        is_a4 = 0;
    } else if (strcmp(request->name, "transformer.bitnet.a4.decode") == 0) {
        is_prefill = 0;
        is_a4 = 1;
    } else if (strcmp(request->name, "transformer.bitnet.a4.prefill") == 0) {
        is_prefill = 1;
        is_a4 = 1;
    } else {
        snprintf(message, message_size, "unknown BitNet transformer case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != 2) {
        snprintf(message, message_size, "%s takes a size of MxC",
                 request->name);
        return BM_ERR_ARG;
    }
    const uint64_t m64 = request->dims[0];
    const uint64_t c64 = request->dims[1];
    if (m64 == 0u || c64 == 0u || m64 > c64 || c64 > 65536u ||
        (is_prefill && m64 != c64)) {
        snprintf(message, message_size,
                 "%s: invalid MxC=%llux%llu (need 0 < M <= C <= 65536%s)",
                 request->name, (unsigned long long)m64,
                 (unsigned long long)c64,
                 is_prefill ? ", M == C for prefill" : "");
        return BM_ERR_ARG;
    }

    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    bm_status status = open_metal(message, message_size);
    if (status != BM_OK) {
        return status;
    }

    bn_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->is_prefill = is_prefill;
    st->is_a4 = is_a4;
    st->seq_q = (uint32_t)m64;
    st->seq_kv = (uint32_t)c64;
    st->pos_offset = st->seq_kv - st->seq_q;
    st->corrupt = request->corrupt;
    st->qmax = is_a4 ? 7.0f : 127.0f;
    st->desc = (bm_transformer_bitnet_desc){
        .hidden_dim = BN_LLAMA3_H,
        .intermediate_dim = BN_LLAMA3_INTER,
        .heads_q = BN_LLAMA3_HQ,
        .heads_kv = BN_LLAMA3_HKV,
        .head_dim = BN_LLAMA3_D,
        .max_seq_len = st->seq_kv,
        .eps = BN_LLAMA3_EPS,
        .rope_theta = BN_LLAMA3_THETA,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .act_mode = is_a4 ? BM_BITNET_A4 : BM_BITNET_A8,
        .has_sub_norm = 1,
    };

    const uint32_t H = BN_LLAMA3_H;
    const uint32_t inter = BN_LLAMA3_INTER;
    const uint32_t Hkv = BN_LLAMA3_HKV;
    const uint32_t D = BN_LLAMA3_D;
    const uint32_t gs = BN_LLAMA3_U4_GS;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    st->n_qkv = n_qkv;
    st->n_gu = n_gu;
    st->qkv_scale = 0.35f / sqrtf((float)H);
    st->o_scale = 0.35f / sqrtf((float)H);
    st->gu_scale = 0.35f / sqrtf((float)H);
    st->dn_scale = 0.30f / sqrtf((float)inter);

    const size_t x_b = (size_t)st->seq_q * H * 2u;
    const size_t kv_b = (size_t)Hkv * st->seq_kv * D * 2u;
    const size_t nw_b = (size_t)H * 2u;
    const size_t fw_b = (size_t)inter * 2u;
    const size_t kw_h = bm_bitnet_k_words(H);
    const size_t kw_i = bm_bitnet_k_words(inter);
    const size_t qkv_pb = (size_t)n_qkv * kw_h * 4u;
    const size_t o_pb = (size_t)H * kw_h * 4u;
    const size_t gu_pb = (size_t)n_gu * kw_h * 4u;
    const size_t dn_pb = (size_t)H * kw_i * 4u;

    for (int side = 0; side < 2; side++) {
        st->x[side] = new_shared(x_b);
        st->out[side] = new_shared(x_b);
        st->k_cache[side] = new_shared(kv_b);
        st->v_cache[side] = new_shared(kv_b);
        st->norm1_w[side] = new_shared(nw_b);
        st->norm2_w[side] = new_shared(nw_b);
        st->attn_sub_w[side] = new_shared(nw_b);
        st->ffn_sub_w[side] = new_shared(fw_b);
        if (!st->x[side] || !st->out[side] || !st->k_cache[side] ||
            !st->v_cache[side] || !st->norm1_w[side] || !st->norm2_w[side] ||
            !st->attn_sub_w[side] || !st->ffn_sub_w[side]) {
            bn_release(st);
            snprintf(message, message_size, "%s: cannot allocate layer buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
    }

    st->qkv_pos = new_shared(qkv_pb);
    st->qkv_neg = new_shared(qkv_pb);
    st->o_pos = new_shared(o_pb);
    st->o_neg = new_shared(o_pb);
    st->gu_pos = new_shared(gu_pb);
    st->gu_neg = new_shared(gu_pb);
    st->dn_pos = new_shared(dn_pb);
    st->dn_neg = new_shared(dn_pb);
    st->qkv_wsum = malloc((size_t)n_qkv * sizeof(int32_t));
    st->o_wsum = malloc((size_t)H * sizeof(int32_t));
    st->gu_wsum = malloc((size_t)n_gu * sizeof(int32_t));
    st->dn_wsum = malloc((size_t)H * sizeof(int32_t));

    st->f16_qkv = new_shared((size_t)H * n_qkv * 2u);
    st->f16_o = new_shared((size_t)H * H * 2u);
    st->f16_gu = new_shared((size_t)H * n_gu * 2u);
    st->f16_dn = new_shared((size_t)inter * H * 2u);

    st->u4_qkv = new_shared((size_t)n_qkv * (H >> 1));
    st->u4_o = new_shared((size_t)H * (H >> 1));
    st->u4_gu = new_shared((size_t)n_gu * (H >> 1));
    st->u4_dn = new_shared((size_t)H * (inter >> 1));
    st->u4_sqkv = new_shared((size_t)n_qkv * (H / gs) * 2u);
    st->u4_so = new_shared((size_t)H * (H / gs) * 2u);
    st->u4_sgu = new_shared((size_t)n_gu * (H / gs) * 2u);
    st->u4_sdn = new_shared((size_t)H * (inter / gs) * 2u);
    st->u4_zqkv = new_shared(((size_t)n_qkv * (H / gs) + 1u) >> 1);
    st->u4_zo = new_shared(((size_t)H * (H / gs) + 1u) >> 1);
    st->u4_zgu = new_shared(((size_t)n_gu * (H / gs) + 1u) >> 1);
    st->u4_zdn = new_shared(((size_t)H * (inter / gs) + 1u) >> 1);

    st->base_cos32 = new_shared((size_t)st->seq_q * (D / 2u) * 4u);
    st->base_sin32 = new_shared((size_t)st->seq_q * (D / 2u) * 4u);
    st->base_k_new = new_shared((size_t)Hkv * st->seq_q * D * 2u);
    st->base_v_new = new_shared((size_t)Hkv * st->seq_q * D * 2u);
    if (st->pos_offset > 0u) {
        st->base_k_hist = new_shared((size_t)Hkv * st->pos_offset * D * 2u);
        st->base_v_hist = new_shared((size_t)Hkv * st->pos_offset * D * 2u);
    }

    if (!st->qkv_pos || !st->qkv_neg || !st->o_pos || !st->o_neg ||
        !st->gu_pos || !st->gu_neg || !st->dn_pos || !st->dn_neg ||
        !st->qkv_wsum || !st->o_wsum || !st->gu_wsum || !st->dn_wsum ||
        !st->f16_qkv || !st->f16_o || !st->f16_gu || !st->f16_dn ||
        !st->u4_qkv || !st->u4_o || !st->u4_gu || !st->u4_dn || !st->u4_sqkv ||
        !st->u4_so || !st->u4_sgu || !st->u4_sdn || !st->u4_zqkv ||
        !st->u4_zo || !st->u4_zgu || !st->u4_zdn || !st->base_cos32 ||
        !st->base_sin32 || !st->base_k_new || !st->base_v_new ||
        (st->pos_offset > 0u && (!st->base_k_hist || !st->base_v_hist))) {
        bn_release(st);
        snprintf(message, message_size, "%s: cannot allocate weight buffers",
                 request->name);
        return BM_ERR_MEMORY;
    }

    const uint64_t sseed = 0x73b17000ull ^ ((uint64_t)st->seq_q << 16) ^
                           (uint64_t)st->seq_kv ^ ((uint64_t)is_a4 << 32);
    fill_f16_fast(st->x[VS_OURS].contents, (size_t)st->seq_q * H, sseed + 1u,
                  -1.0f, 1.0f);
    fill_f16_fast(st->k_cache[VS_OURS].contents, (size_t)Hkv * st->seq_kv * D,
                  sseed + 2u, -0.5f, 0.5f);
    fill_f16_fast(st->v_cache[VS_OURS].contents, (size_t)Hkv * st->seq_kv * D,
                  sseed + 3u, -0.5f, 0.5f);
    fill_f16_fast(st->norm1_w[VS_OURS].contents, H, sseed + 4u, 0.75f, 1.25f);
    fill_f16_fast(st->norm2_w[VS_OURS].contents, H, sseed + 5u, 0.75f, 1.25f);
    fill_f16_fast(st->attn_sub_w[VS_OURS].contents, H, sseed + 6u, 0.75f,
                  1.25f);
    fill_f16_fast(st->ffn_sub_w[VS_OURS].contents, inter, sseed + 7u, 0.75f,
                  1.25f);

    memcpy(st->x[VS_BASE].contents, st->x[VS_OURS].contents, x_b);
    memcpy(st->k_cache[VS_BASE].contents, st->k_cache[VS_OURS].contents, kv_b);
    memcpy(st->v_cache[VS_BASE].contents, st->v_cache[VS_OURS].contents, kv_b);
    memcpy(st->norm1_w[VS_BASE].contents, st->norm1_w[VS_OURS].contents, nw_b);
    memcpy(st->norm2_w[VS_BASE].contents, st->norm2_w[VS_OURS].contents, nw_b);
    memcpy(st->attn_sub_w[VS_BASE].contents, st->attn_sub_w[VS_OURS].contents,
           nw_b);
    memcpy(st->ffn_sub_w[VS_BASE].contents, st->ffn_sub_w[VS_OURS].contents,
           fw_b);

    fill_ternary_all_par(n_qkv, H, sseed + 10u, st->qkv_pos.contents,
                         st->qkv_neg.contents, st->qkv_wsum,
                         st->f16_qkv.contents, st->u4_qkv.contents);
    fill_ternary_all_par(H, H, sseed + 20u, st->o_pos.contents,
                         st->o_neg.contents, st->o_wsum, st->f16_o.contents,
                         st->u4_o.contents);
    fill_ternary_all_par(n_gu, H, sseed + 30u, st->gu_pos.contents,
                         st->gu_neg.contents, st->gu_wsum, st->f16_gu.contents,
                         st->u4_gu.contents);
    fill_ternary_all_par(H, inter, sseed + 40u, st->dn_pos.contents,
                         st->dn_neg.contents, st->dn_wsum, st->f16_dn.contents,
                         st->u4_dn.contents);
    fill_u4_ones(st->u4_sqkv, st->u4_zqkv);
    fill_u4_ones(st->u4_so, st->u4_zo);
    fill_u4_ones(st->u4_sgu, st->u4_zgu);
    fill_u4_ones(st->u4_sdn, st->u4_zdn);

    if (st->pos_offset > 0u) {
        for (uint32_t h = 0u; h < Hkv; h++) {
            memcpy((uint16_t *)st->base_k_hist.contents +
                       (size_t)h * st->pos_offset * D,
                   (const uint16_t *)st->k_cache[VS_BASE].contents +
                       (size_t)h * st->seq_kv * D,
                   (size_t)st->pos_offset * D * 2u);
            memcpy((uint16_t *)st->base_v_hist.contents +
                       (size_t)h * st->pos_offset * D,
                   (const uint16_t *)st->v_cache[VS_BASE].contents +
                       (size_t)h * st->seq_kv * D,
                   (size_t)st->pos_offset * D * 2u);
        }
    }

    float *c32 = st->base_cos32.contents;
    float *s32 = st->base_sin32.contents;
    for (uint32_t j = 0u; j < D / 2u; j++) {
        double invf =
            pow((double)BN_LLAMA3_THETA, -2.0 * (double)j / (double)D);
        for (uint32_t s = 0u; s < st->seq_q; s++) {
            double ang = (double)(st->pos_offset + s) * invf;
            c32[(size_t)s * (D / 2u) + j] = (float)cos(ang);
            s32[(size_t)s * (D / 2u) + j] = (float)sin(ang);
        }
    }

    if (st->seq_q > 1u) {
        int has_desc = 0;
        if (@available(macOS 27.0, *)) {
            has_desc = 1;
        }
        if (!has_desc) {
            st->base_mask = new_shared((size_t)st->seq_q * st->seq_kv * 2u);
            if (!st->base_mask) {
                bn_release(st);
                return BM_ERR_MEMORY;
            }
            uint16_t *mp = st->base_mask.contents;
            uint16_t z0 = f32_to_f16(0.0f), ng = f32_to_f16(-65504.0f);
            for (uint32_t i = 0u; i < st->seq_q; i++) {
                for (uint32_t j = 0u; j < st->seq_kv; j++) {
                    mp[(size_t)i * st->seq_kv + j] =
                        (j <= i + st->pos_offset) ? z0 : ng;
                }
            }
        }
    }

    // Compute shared double-precision CPU reference ONCE.
    bn_ref_data ref;
    status = compute_ref_f64(st, &ref);
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.k_ref);
        free(ref.v_ref);
        bn_release(st);
        snprintf(message, message_size, "%s: failed to compute CPU reference",
                 request->name);
        return status;
    }

    // Prepare ours engine
    status = bm_transformer_bitnet_create((__bridge void *)bn_device,
                                          (__bridge void *)bn_queue, &st->desc,
                                          &st->layer, message, message_size);
    if (status == BM_OK) {
        status = bm_transformer_bitnet_prepare(
            st->layer, st->seq_q, st->pos_offset, BM_TRANSFORMER_AUTO, message,
            message_size);
    }
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.k_ref);
        free(ref.v_ref);
        bn_release(st);
        return status;
    }
    st->ours_w = (bm_transformer_bitnet_weights){
        .norm_attn_w = (__bridge void *)st->norm1_w[VS_OURS],
        .norm_ffn_w = (__bridge void *)st->norm2_w[VS_OURS],
        .attn_sub_norm_w = (__bridge void *)st->attn_sub_w[VS_OURS],
        .ffn_sub_norm_w = (__bridge void *)st->ffn_sub_w[VS_OURS],
        .qkv_pos = (__bridge void *)st->qkv_pos,
        .qkv_neg = (__bridge void *)st->qkv_neg,
        .qkv_wsum = st->qkv_wsum,
        .qkv_scale = st->qkv_scale,
        .o_pos = (__bridge void *)st->o_pos,
        .o_neg = (__bridge void *)st->o_neg,
        .o_wsum = st->o_wsum,
        .o_scale = st->o_scale,
        .gate_up_pos = (__bridge void *)st->gu_pos,
        .gate_up_neg = (__bridge void *)st->gu_neg,
        .gate_up_wsum = st->gu_wsum,
        .gate_up_scale = st->gu_scale,
        .down_pos = (__bridge void *)st->dn_pos,
        .down_neg = (__bridge void *)st->dn_neg,
        .down_wsum = st->dn_wsum,
        .down_scale = st->dn_scale,
    };

    // Build and compile BOTH Apple single-graph MPSGraph families (FP16 & U4)
    MPSGraphCompilationDescriptor *cd_l0 = [MPSGraphCompilationDescriptor new];
    cd_l0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->exec_l0 = [MPSGraphExecutionDescriptor new];
    st->exec_l0.compilationDescriptor = cd_l0;
    build_apple_graph(st, 0);
    build_apple_graph(st, 1);
    compile_apple_exec(st, 0);
    compile_apple_exec(st, 1);

    // Race all 6 Apple candidates (mps.f16.{l1,l0,exec} and mps.u4.{l1,l0,exec})
    double cand_ns[BN_BASE_COUNT];
    double cand_gpu[BN_BASE_COUNT];
    for (int i = 0; i < BN_BASE_COUNT; i++) {
        cand_ns[i] = INFINITY;
        cand_gpu[i] = 0.0;
    }

    for (int ci = 0; ci < BN_BASE_COUNT; ci++) {
        memset(st->out[VS_BASE].contents, 0, x_b);
        memset(st->base_k_new.contents, 0, (size_t)Hkv * st->seq_q * D * 2u);
        memset(st->base_v_new.contents, 0, (size_t)Hkv * st->seq_q * D * 2u);
        status = run_base_once(st, (bn_base_id)ci, 0, NULL);
        if (status != BM_OK) {
            continue;
        }
        int cpass = 0;
        char ctxt[sizeof pair->check[0]];
        check_side(st, &ref, VS_BASE, &cpass, ctxt, sizeof ctxt);
        if (cpass) {
            double wns = INFINITY, gns = 0.0;
            if (trial_base(st, (bn_base_id)ci, 0, &wns, &gns) == BM_OK) {
                cand_ns[ci] = wns;
                cand_gpu[ci] = gns;
            }
        }
    }

    int best = 0;
    double best_ns = INFINITY;
    for (int ci = 0; ci < BN_BASE_COUNT; ci++) {
        if (cand_ns[ci] < best_ns) {
            best_ns = cand_ns[ci];
            best = ci;
        }
    }
    st->base_id = (bn_base_id)best;
    st->base_gpu_ns = cand_gpu[best];

    // Free unused Apple family's buffers/graphs to save memory during sampling.
    const int win_fam = (best >= BN_BASE_U4_L1) ? 1 : 0;
    if (isfinite(best_ns)) {
        free_apple_family(st, 1 - win_fam);
    }

    // Symmetric MTLSharedEvent spin-wait trial on the winning Apple candidate.
    double base_ev_ns = INFINITY;
    if (isfinite(best_ns)) {
        status = trial_base(st, st->base_id, 1, &base_ev_ns, NULL);
        if (status != BM_OK) {
            free(ref.out_ref);
            free(ref.k_ref);
            free(ref.v_ref);
            bn_release(st);
            snprintf(message, message_size, "%s: %s event trial failed: %s",
                     request->name, bn_base_names[best], bm_status_str(status));
            return status;
        }
    }
    st->base_use_event = (base_ev_ns < best_ns) ? 1 : 0;

    // Trial ours (wait vs event-spin) and capture GPU time
    double ours_wait_ns = INFINITY, ours_ev_ns = INFINITY;
    status = trial_ours(st, 1, &ours_wait_ns, &st->ours_gpu_ns);
    if (status == BM_OK) {
        status = trial_ours(st, 0, &ours_ev_ns, NULL);
    }
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.k_ref);
        free(ref.v_ref);
        bn_release(st);
        snprintf(message, message_size, "%s: ours trial failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }
    st->ours_gpu_use_wait = (ours_wait_ns < ours_ev_ns) ? 1 : 0;

    // Clean verification runs on both sides
    memset(st->out[VS_OURS].contents, 0, x_b);
    memset(st->out[VS_BASE].contents, 0, x_b);
    memset(st->base_k_new.contents, 0, (size_t)Hkv * st->seq_q * D * 2u);
    memset(st->base_v_new.contents, 0, (size_t)Hkv * st->seq_q * D * 2u);
    status = run_ours_once(st, st->ours_gpu_use_wait, NULL);
    if (status == BM_OK && isfinite(best_ns)) {
        status = run_base_once(st, st->base_id, st->base_use_event, NULL);
    } else if (!isfinite(best_ns)) {
        status = run_base_once(st, BN_BASE_F16_L1, 0, NULL);
    }
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.k_ref);
        free(ref.v_ref);
        bn_release(st);
        snprintf(message, message_size, "%s: verification run failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    if (st->corrupt == VS_OURS) {
        ((uint16_t *)st->out[VS_OURS].contents)[0] = 0x7e00u;
    } else if (st->corrupt == VS_BASE) {
        ((uint16_t *)st->out[VS_BASE].contents)[0] = 0x7e00u;
    }

    check_side(st, &ref, VS_OURS, &pair->check_pass[VS_OURS],
               pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    check_side(st, &ref, VS_BASE, &pair->check_pass[VS_BASE],
               pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

    free(ref.out_ref);
    free(ref.k_ref);
    free(ref.v_ref);

    // Format trials and matching base_call (stays well within char trials[192])
    pair->trials[0] = '\0';
    size_t pos_str = 0u;
    for (int ci = 0; ci < BN_BASE_COUNT; ci++) {
        int n_wr = 0;
        if (!isfinite(cand_ns[ci])) {
            n_wr = snprintf(pair->trials + pos_str,
                            sizeof pair->trials - pos_str, "%s%s=inf",
                            ci == 0 ? "" : " ", bn_base_names[ci]);
        } else {
            n_wr = snprintf(pair->trials + pos_str,
                            sizeof pair->trials - pos_str, "%s%s=%.1f",
                            ci == 0 ? "" : " ", bn_base_names[ci], cand_ns[ci]);
        }
        if (n_wr < 0 || (size_t)n_wr >= sizeof pair->trials - pos_str) {
            break;
        }
        pos_str += (size_t)n_wr;
    }
    if (pos_str < sizeof pair->trials) {
        if (!isfinite(base_ev_ns)) {
            snprintf(pair->trials + pos_str, sizeof pair->trials - pos_str,
                     " %s.ev=inf", bn_base_names[best]);
        } else {
            snprintf(pair->trials + pos_str, sizeof pair->trials - pos_str,
                     " %s.ev=%.1f", bn_base_names[best], base_ev_ns);
        }
    }
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             bn_base_names[best], st->base_use_event ? ".ev" : "");

    // Ideal DRAM traffic: 2-bit ternary weights + norm weights + KV + acts
    const double weight_bytes =
        (double)(2u * (qkv_pb + o_pb + gu_pb + dn_pb) + 3u * nw_b + fw_b);
    const double kv_traffic = 2.0 * (double)kv_b;
    const double act_traffic = 2.0 * (double)x_b;
    pair->bytes = weight_bytes + kv_traffic + act_traffic;
    pair->flops =
        2.0 * (double)st->seq_q *
            ((double)H * n_qkv + (double)H * H + 3.0 * (double)H * inter) +
        4.0 * (double)BN_LLAMA3_HQ * (double)st->seq_q * (double)st->seq_kv *
            (double)D * (st->seq_q > 1u ? 0.5 : 1.0);
    pair->calls = 1u;
    pair->state = st;
    pair->sample = bn_sample;
    pair->release = bn_release;
    return BM_OK;
}
