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
#include <baremetal/llm_bitnet.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

// Complete 16-layer Llama-3.2 1B BitNet b1.58 geometry (2-bit ternary layers
// with SubLN + tied affine W4A16 embedding & 128,256-vocab LM head).
#define LLM_BN_1B_LAYERS 16u
#define LLM_BN_1B_VOCAB 128256u
#define LLM_BN_1B_H 2048u
#define LLM_BN_1B_INTER 8192u
#define LLM_BN_1B_HQ 32u
#define LLM_BN_1B_HKV 8u
#define LLM_BN_1B_D 64u
#define LLM_BN_1B_GS 64u
#define LLM_BN_1B_EPS 1e-5f
#define LLM_BN_1B_THETA 500000.0f

#define LLM_BN_TRIAL_SAMPLES 5
#define LLM_BN_TRIAL_WARM_NS 15000000ull
#define LLM_BN_SPIN_TIMEOUT_NS 20000000000ull

// Verification tolerances across all 128,256 logits against one shared
// double-precision CPU reference. Sixteen BitNet layers cross 64 cascaded
// rint() quantizers (1/127 step for A8, 1/7 step for A4) plus FP16 SDPA.
#define LLM_BN_LOGIT_ATOL_A8 1.2e-1
#define LLM_BN_LOGIT_RTOL_A8 8.0e-2
#define LLM_BN_LOGIT_MAE_A8 2.0e-2
#define LLM_BN_LOGIT_ATOL_A4 1.5
#define LLM_BN_LOGIT_RTOL_A4 5.0e-1
#define LLM_BN_LOGIT_MAE_A4 2.5e-1

typedef enum llm_bn_base_id {
    LLM_BN_BASE_FULL_L1 = 0,
    LLM_BN_BASE_FULL_L0 = 1,
    LLM_BN_BASE_FULL_EXEC = 2,
    LLM_BN_BASE_STK_L1 = 3,
    LLM_BN_BASE_STK_L0 = 4,
    LLM_BN_BASE_COUNT = 5,
} llm_bn_base_id;

static const char *const llm_bn_base_names[LLM_BN_BASE_COUNT] = {
    "full.l1", "full.l0", "full.exec", "stk.l1", "stk.l0",
};

static id<MTLDevice> llm_bn_device;
static id<MTLCommandQueue> llm_bn_queue;
static id<MTLSharedEvent> llm_bn_event;
static uint64_t llm_bn_signals;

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
    if (llm_bn_device != nil) {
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
    llm_bn_device = dev;
    llm_bn_queue = q;
    llm_bn_event = ev;
    return BM_OK;
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [llm_bn_device newBufferWithLength:bytes > 0u ? bytes : 16u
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

static void fill_w4_fast(uint8_t *w, uint16_t *sc, uint8_t *z, uint32_t n,
                         uint32_t k, uint32_t gs, float max_scale,
                         uint64_t seed)
{
    uint64_t s = seed | 1ull;
    const size_t wb = bm_qgemm_w_bytes(n, k);
    uint64_t *w64 = (uint64_t *)w;
    const size_t n64 = wb >> 3;
    for (size_t i = 0u; i < n64; i++) {
        w64[i] = splitmix64(&s);
    }
    for (size_t i = n64 << 3; i < wb; i++) {
        w[i] = (uint8_t)(splitmix64(&s) & 0xFFu);
    }

    uint16_t lut[8];
    for (int v = 0; v < 8; v++) {
        lut[v] = f32_to_f16(((float)(v + 1) / 8.0f) * max_scale);
    }
    const size_t sc_cnt = bm_qgemm_scales_count(n, k, gs);
    size_t i = 0u;
    for (; i + 8u <= sc_cnt; i += 8u) {
        uint64_t r = splitmix64(&s);
        for (size_t j = 0u; j < 8u; j++) {
            sc[i + j] = lut[(r >> (j * 3u)) & 7u];
        }
    }
    for (; i < sc_cnt; i++) {
        sc[i] = lut[splitmix64(&s) & 7u];
    }

    const size_t zb = bm_qgemm_zeros_bytes(n, k, gs);
    for (size_t b = 0u; b < zb; b++) {
        uint64_t r = splitmix64(&s);
        uint8_t z0 = (uint8_t)(6u + (r & 3u));
        uint8_t z1 = (uint8_t)(6u + ((r >> 2) & 3u));
        z[b] = (uint8_t)(z0 | (z1 << 4));
    }
}

// Fill ternary 2-bit bitplanes (row-major [N, K/32]), row w_sum[N], AND
// pre-transposed FP16 ternary matrix [K, N] for Apple MPSGraph in one pass.
static void fill_ternary_and_f16_t(uint32_t *wp, uint32_t *wn, int32_t *wsum,
                                   uint16_t *wt_f16, uint32_t n, uint32_t k,
                                   uint64_t seed)
{
    uint64_t s = seed | 1ull;
    const size_t kw = bm_bitnet_k_words(k);
    const uint16_t h_p1 = 0x3C00u; // +1.0
    const uint16_t h_m1 = 0xBC00u; // -1.0
    const uint16_t h_z0 = 0x0000u; //  0.0
    for (uint32_t r = 0u; r < n; r++) {
        int32_t sum = 0;
        uint32_t *pr = wp + (size_t)r * kw;
        uint32_t *nr = wn + (size_t)r * kw;
        for (size_t wi = 0u; wi < kw; wi++) {
            uint64_t rv = splitmix64(&s);
            uint32_t a = (uint32_t)rv;
            uint32_t b = (uint32_t)(rv >> 32);
            uint32_t pv = a & b;
            uint32_t nv = (~a) & b;
            pr[wi] = pv;
            nr[wi] = nv;
            sum += __builtin_popcount(pv) - __builtin_popcount(nv);
            uint32_t k0 = (uint32_t)(wi << 5);
            for (uint32_t bit = 0u; bit < 32u; bit++) {
                uint32_t bp = (pv >> bit) & 1u;
                uint32_t bn = (nv >> bit) & 1u;
                wt_f16[(size_t)(k0 + bit) * n + r] =
                    bp ? h_p1 : (bn ? h_m1 : h_z0);
            }
        }
        wsum[r] = sum;
    }
}

typedef struct llm_bn_layer_ours {
    id<MTLBuffer> n1;
    id<MTLBuffer> n2;
    id<MTLBuffer> asub;
    id<MTLBuffer> fsub;
    id<MTLBuffer> qkv_pos;
    id<MTLBuffer> qkv_neg;
    id<MTLBuffer> o_pos;
    id<MTLBuffer> o_neg;
    id<MTLBuffer> gu_pos;
    id<MTLBuffer> gu_neg;
    id<MTLBuffer> dn_pos;
    id<MTLBuffer> dn_neg;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
    int32_t *qkv_wsum;
    int32_t *o_wsum;
    int32_t *gu_wsum;
    int32_t *dn_wsum;
} llm_bn_layer_ours;

typedef struct llm_bn_layer_base {
    id<MTLBuffer> n1;
    id<MTLBuffer> n2;
    id<MTLBuffer> asub;
    id<MTLBuffer> fsub;
    id<MTLBuffer> f16_qkv;
    id<MTLBuffer> f16_o;
    id<MTLBuffer> f16_gu;
    id<MTLBuffer> f16_dn;
    id<MTLBuffer> k_hist;
    id<MTLBuffer> v_hist;
} llm_bn_layer_base;

typedef struct llm_bn_vs_state {
    int is_prefill;
    int is_a4;
    float qmax;
    float sc_h;
    float sc_i;
    bm_llm_bitnet_desc desc;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t pos_offset;
    uint32_t n_qkv;
    uint32_t n_gu;
    int corrupt;

    llm_bn_base_id base_id;
    int base_use_event;
    int ours_gpu_use_wait;
    double base_gpu_ns;
    double ours_gpu_ns;

    uint32_t *tokens;
    uint32_t argmax_out[2];

    // Separate top-level weights and outputs per side
    id<MTLBuffer> embed_w[2];
    id<MTLBuffer> embed_s[2];
    id<MTLBuffer> embed_z[2];
    id<MTLBuffer> norm_final[2];
    id<MTLBuffer> logits[2];

    llm_bn_layer_ours layers_ours[LLM_BN_1B_LAYERS];
    llm_bn_layer_base layers_base[LLM_BN_1B_LAYERS];

    // Ours engine handles
    bm_llm_bitnet *llm;
    bm_transformer_bitnet_weights ours_lw[LLM_BN_1B_LAYERS];
    void *ours_k[LLM_BN_1B_LAYERS];
    void *ours_v[LLM_BN_1B_LAYERS];
    bm_llm_bitnet_weights ours_w;
    bm_llm_bitnet_kv_cache ours_kv;

    // Apple MPSGraph auxiliary buffers
    id<MTLBuffer> base_tok_i32;
    id<MTLBuffer> base_cos32;
    id<MTLBuffer> base_sin32;
    id<MTLBuffer> base_argmax;
    id<MTLBuffer> base_ping[2];
    id<MTLBuffer> base_k_new;
    id<MTLBuffer> base_v_new;
    id<MTLBuffer> base_mask;

    // Apple monolithic 16-layer graph (full.l1, full.l0, full.exec)
    MPSGraph *full_graph;
    NSDictionary *full_feeds;
    NSDictionary *full_ftypes;
    NSDictionary *full_results;
    NSArray<MPSGraphTensor *> *full_targets;
    MPSGraphExecutionDescriptor *exec_l0;
    MPSGraphExecutable *full_exec;
    NSArray<MPSGraphTensorData *> *full_exec_in;
    NSArray<MPSGraphTensorData *> *full_exec_out;

    // Apple single-CB stacked 16-layer executables (stk.l1, stk.l0)
    MPSGraphExecutable *stk_emb;
    MPSGraphExecutable *stk_lay[2]; // 0 = L1, 1 = L0
    MPSGraphExecutable *stk_head;
    NSArray<MPSGraphTensorData *> *stk_emb_in;
    NSArray<MPSGraphTensorData *> *stk_emb_out;
    NSArray<NSArray<MPSGraphTensorData *> *> *stk_lay_in[2];
    NSArray<NSArray<MPSGraphTensorData *> *> *stk_lay_out[2];
    NSArray<MPSGraphTensorData *> *stk_head_in;
    NSArray<MPSGraphTensorData *> *stk_head_out;
} llm_bn_vs_state;

static void llm_bn_release(void *ctx)
{
    @autoreleasepool {
        llm_bn_vs_state *st = ctx;
        if (st == NULL) {
            return;
        }
        bm_llm_bitnet_free(st->llm);
        free(st->tokens);
        for (int side = 0; side < 2; side++) {
            st->embed_w[side] = nil;
            st->embed_s[side] = nil;
            st->embed_z[side] = nil;
            st->norm_final[side] = nil;
            st->logits[side] = nil;
        }
        for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
            llm_bn_layer_ours *lo = &st->layers_ours[l];
            lo->n1 = nil;
            lo->n2 = nil;
            lo->asub = nil;
            lo->fsub = nil;
            lo->qkv_pos = nil;
            lo->qkv_neg = nil;
            lo->o_pos = nil;
            lo->o_neg = nil;
            lo->gu_pos = nil;
            lo->gu_neg = nil;
            lo->dn_pos = nil;
            lo->dn_neg = nil;
            lo->k_cache = nil;
            lo->v_cache = nil;
            free(lo->qkv_wsum);
            free(lo->o_wsum);
            free(lo->gu_wsum);
            free(lo->dn_wsum);

            llm_bn_layer_base *lb = &st->layers_base[l];
            lb->n1 = nil;
            lb->n2 = nil;
            lb->asub = nil;
            lb->fsub = nil;
            lb->f16_qkv = nil;
            lb->f16_o = nil;
            lb->f16_gu = nil;
            lb->f16_dn = nil;
            lb->k_hist = nil;
            lb->v_hist = nil;
        }
        st->base_tok_i32 = nil;
        st->base_cos32 = nil;
        st->base_sin32 = nil;
        st->base_argmax = nil;
        st->base_ping[0] = nil;
        st->base_ping[1] = nil;
        st->base_k_new = nil;
        st->base_v_new = nil;
        st->base_mask = nil;
        st->full_graph = nil;
        st->full_feeds = nil;
        st->full_ftypes = nil;
        st->full_results = nil;
        st->full_targets = nil;
        st->exec_l0 = nil;
        st->full_exec = nil;
        st->full_exec_in = nil;
        st->full_exec_out = nil;
        st->stk_emb = nil;
        st->stk_lay[0] = nil;
        st->stk_lay[1] = nil;
        st->stk_head = nil;
        st->stk_emb_in = nil;
        st->stk_emb_out = nil;
        st->stk_lay_in[0] = nil;
        st->stk_lay_in[1] = nil;
        st->stk_lay_out[0] = nil;
        st->stk_lay_out[1] = nil;
        st->stk_head_in = nil;
        st->stk_head_out = nil;
        free(st);
    }
}

static void free_unused_apple_models(llm_bn_vs_state *st)
{
    @autoreleasepool {
        if (st->base_id != LLM_BN_BASE_FULL_L1 &&
            st->base_id != LLM_BN_BASE_FULL_L0) {
            st->full_graph = nil;
            st->full_feeds = nil;
            st->full_ftypes = nil;
            st->full_results = nil;
            st->full_targets = nil;
            st->exec_l0 = nil;
        }
        if (st->base_id != LLM_BN_BASE_FULL_EXEC) {
            st->full_exec = nil;
            st->full_exec_in = nil;
            st->full_exec_out = nil;
        }
        if (st->base_id != LLM_BN_BASE_STK_L1 &&
            st->base_id != LLM_BN_BASE_STK_L0) {
            st->stk_emb = nil;
            st->stk_lay[0] = nil;
            st->stk_lay[1] = nil;
            st->stk_head = nil;
            st->stk_emb_in = nil;
            st->stk_emb_out = nil;
            st->stk_lay_in[0] = nil;
            st->stk_lay_in[1] = nil;
            st->stk_lay_out[0] = nil;
            st->stk_lay_out[1] = nil;
            st->stk_head_in = nil;
            st->stk_head_out = nil;
        } else {
            int keep = (st->base_id == LLM_BN_BASE_STK_L0) ? 1 : 0;
            st->stk_lay[1 - keep] = nil;
            st->stk_lay_in[1 - keep] = nil;
            st->stk_lay_out[1 - keep] = nil;
        }
    }
}

static bm_status wait_event_spin(id<MTLCommandBuffer> cb, uint64_t val)
{
    uint64_t deadline = bm_cpu_now_ns() + LLM_BN_SPIN_TIMEOUT_NS;
    while (llm_bn_event.signaledValue < val) {
        if (bm_cpu_now_ns() > deadline) {
            [llm_bn_event waitUntilSignaledValue:val timeoutMS:5000];
            if (llm_bn_event.signaledValue < val) {
                return BM_ERR_GPU;
            }
            break;
        }
        __asm__ volatile("yield");
    }
    if (cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return BM_OK;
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

static bm_status run_ours_once(llm_bn_vs_state *st, int force_wait,
                               double *gpu_ns_out)
{
    double gns = 0.0;
    double *gp = (force_wait || gpu_ns_out != NULL) ? &gns : NULL;
    bm_status status = bm_llm_bitnet_forward(
        st->llm, &st->ours_w, &st->ours_kv, st->tokens, st->seq_q,
        st->pos_offset, 1, (__bridge void *)st->logits[VS_OURS],
        &st->argmax_out[VS_OURS], BM_LLM_AUTO, gp);
    if (status == BM_OK && gpu_ns_out != NULL) {
        *gpu_ns_out = gns;
    }
    return status;
}

static bm_status run_base_once(llm_bn_vs_state *st, llm_bn_base_id cand,
                               int use_event, double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [llm_bn_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        if (cand == LLM_BN_BASE_FULL_L1 || cand == LLM_BN_BASE_FULL_L0) {
            if (st->full_graph == nil) {
                return BM_ERR_METAL;
            }
            [st->full_graph
                encodeToCommandBuffer:mcb
                                feeds:st->full_feeds
                     targetOperations:nil
                    resultsDictionary:st->full_results
                  executionDescriptor:(cand == LLM_BN_BASE_FULL_L0)
                                          ? st->exec_l0
                                          : nil];
        } else if (cand == LLM_BN_BASE_FULL_EXEC) {
            if (st->full_exec == nil) {
                return BM_ERR_METAL;
            }
            [st->full_exec encodeToCommandBuffer:mcb
                                     inputsArray:st->full_exec_in
                                    resultsArray:st->full_exec_out
                             executionDescriptor:nil];
        } else {
            int opt = (cand == LLM_BN_BASE_STK_L0) ? 1 : 0;
            if (st->stk_emb == nil || st->stk_lay[opt] == nil ||
                st->stk_head == nil) {
                return BM_ERR_METAL;
            }
            [st->stk_emb encodeToCommandBuffer:mcb
                                   inputsArray:st->stk_emb_in
                                  resultsArray:st->stk_emb_out
                           executionDescriptor:nil];
            for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
                [st->stk_lay[opt] encodeToCommandBuffer:mcb
                                            inputsArray:st->stk_lay_in[opt][l]
                                           resultsArray:st->stk_lay_out[opt][l]
                                    executionDescriptor:nil];
            }
            [st->stk_head encodeToCommandBuffer:mcb
                                    inputsArray:st->stk_head_in
                                   resultsArray:st->stk_head_out
                            executionDescriptor:nil];
        }
        if (use_event && gpu_ns_out == NULL) {
            uint64_t val = ++llm_bn_signals;
            [mcb encodeSignalEvent:llm_bn_event value:val];
            [mcb commit];
            bm_status ws = wait_event_spin(mcb, val);
            if (ws != BM_OK) {
                return ws;
            }
        } else {
            [mcb commit];
            [mcb waitUntilCompleted];
            if (mcb.status != MTLCommandBufferStatusCompleted) {
                return BM_ERR_GPU;
            }
            if (gpu_ns_out != NULL) {
                *gpu_ns_out = combine_gpu_span(raw, mcb);
            }
        }
        st->argmax_out[VS_BASE] =
            (uint32_t)((const int32_t *)st->base_argmax.contents)[0];
        return BM_OK;
    }
}

static bm_status llm_bn_sample(void *ctx, int side, uint32_t calls,
                               uint64_t *ns)
{
    llm_bn_vs_state *st = ctx;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status status =
            (side == VS_OURS)
                ? run_ours_once(st, st->ours_gpu_use_wait, NULL)
                : run_base_once(st, st->base_id, st->base_use_event, NULL);
        if (status != BM_OK) {
            return status;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared double-precision CPU reference across all 16 BitNet layers + LM head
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
                          double qmax, double *aq_out, double *scale_out)
{
    for (uint32_t r = 0u; r < rows; r++) {
        const double *vr = v + (size_t)r * dim;
        double *qr = aq_out + (size_t)r * dim;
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
                                        uint32_t row0, uint32_t rows,
                                        uint32_t k, double *dst)
{
    const size_t kw = bm_bitnet_k_words(k);
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(rows, dq, ^(size_t ri) {
      const uint32_t col = row0 + (uint32_t)ri;
      const uint32_t *pr = wp + (size_t)col * kw;
      const uint32_t *nr = wn + (size_t)col * kw;
      double *dr = dst + ri * k;
      for (size_t wi = 0u; wi < kw; wi++) {
          uint32_t pv = pr[wi], nv = nr[wi];
          double *d0 = dr + (wi << 5);
          for (uint32_t b = 0u; b < 32u; b++) {
              int wv = (int)((pv >> b) & 1u) - (int)((nv >> b) & 1u);
              d0[b] = (double)wv;
          }
      }
    });
}

static void ternary_matmul_f64_fast(const double *a_q, const double *row_scales,
                                    uint32_t m, uint32_t n, uint32_t k,
                                    const uint32_t *wp, const uint32_t *wn,
                                    float w_scale, double *c, double *wbuf,
                                    uint32_t chunk)
{
    for (uint32_t r = 0u; r < n; r += chunk) {
        uint32_t rc = (r + chunk <= n) ? chunk : (n - r);
        unpack_ternary_rows_f64_par(wp, wn, r, rc, k, wbuf);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)rc,
                    (int)k, 1.0, a_q, (int)k, wbuf, (int)k, 0.0, c + r, (int)n);
    }
    const double ws = (double)w_scale;
    for (uint32_t i = 0u; i < m; i++) {
        double sc = row_scales[i] * ws;
        double *cr = c + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            cr[j] *= sc;
        }
    }
}

static void dequant_w4_rows_f64_par(const uint8_t *w, const uint16_t *sc,
                                    const uint8_t *z, uint32_t row0,
                                    uint32_t rows, uint32_t k, uint32_t gs,
                                    double *dst)
{
    const uint32_t ng = k / gs;
    const uint32_t k_half = k / 2u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(rows, dq, ^(size_t ri) {
      uint32_t col = row0 + (uint32_t)ri;
      const uint8_t *wr = w + (size_t)col * k_half;
      const uint16_t *sr = sc + (size_t)col * ng;
      double *dr = dst + ri * k;
      for (uint32_t g = 0u; g < ng; g++) {
          _Float16 s16;
          memcpy(&s16, &sr[g], 2);
          size_t zi = (size_t)col * ng + g;
          int zp =
              (zi & 1u) ? ((z[zi >> 1] >> 4) & 0xFu) : (z[zi >> 1] & 0xFu);
          uint32_t k0 = g * gs;
          for (uint32_t j = 0u; j < gs; j += 2u) {
              uint8_t b = wr[(k0 + j) >> 1];
              int q0 = b & 0xFu;
              int q1 = (b >> 4) & 0xFu;
              dr[k0 + j] = (double)(s16 * (_Float16)(q0 - zp));
              dr[k0 + j + 1u] = (double)(s16 * (_Float16)(q1 - zp));
          }
      }
    });
}

static void w4_matmul_f64_fast(const double *a, uint32_t m, uint32_t n,
                               uint32_t k, uint32_t gs, const uint8_t *w,
                               const uint16_t *sc, const uint8_t *z, double *c,
                               double *wbuf, uint32_t chunk)
{
    for (uint32_t r = 0u; r < n; r += chunk) {
        uint32_t rc = (r + chunk <= n) ? chunk : (n - r);
        dequant_w4_rows_f64_par(w, sc, z, r, rc, k, gs, wbuf);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)rc,
                    (int)k, 1.0, a, (int)k, wbuf, (int)k, 0.0, c + r, (int)n);
    }
}

typedef struct llm_bn_ref_data {
    double *logits_ref;
    uint32_t ref_argmax;
} llm_bn_ref_data;

static bm_status compute_ref_f64(const llm_bn_vs_state *st,
                                 llm_bn_ref_data *ref)
{
    memset(ref, 0, sizeof *ref);
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t H = LLM_BN_1B_H;
    const uint32_t inter = LLM_BN_1B_INTER;
    const uint32_t Hq = LLM_BN_1B_HQ;
    const uint32_t Hkv = LLM_BN_1B_HKV;
    const uint32_t D = LLM_BN_1B_D;
    const uint32_t hd = D / 2u;
    const uint32_t gs = LLM_BN_1B_GS;
    const uint32_t V = LLM_BN_1B_VOCAB;
    const uint32_t ng_h = H / gs;
    const uint32_t chunk = 1024u;
    const double qmax = (double)st->qmax;

    ref->logits_ref = malloc((size_t)V * sizeof(double));
    double *h_cur = malloc((size_t)M * H * sizeof(double));
    double *h_nxt = malloc((size_t)M * H * sizeof(double));
    double *h1 = malloc((size_t)M * H * sizeof(double));
    double *aq = malloc((size_t)M * inter * sizeof(double));
    double *rsc = malloc((size_t)M * sizeof(double));
    double *qkv = malloc((size_t)M * st->n_qkv * sizeof(double));
    double *q_rot = malloc((size_t)Hq * M * D * sizeof(double));
    double *k_full = malloc((size_t)Hkv * C * D * sizeof(double));
    double *v_full = malloc((size_t)Hkv * C * D * sizeof(double));
    double *attn = malloc((size_t)M * H * sizeof(double));
    double *attn_n = malloc((size_t)M * H * sizeof(double));
    double *o_out = malloc((size_t)M * H * sizeof(double));
    double *res_mid = malloc((size_t)M * H * sizeof(double));
    double *gu = malloc((size_t)M * st->n_gu * sizeof(double));
    double *ffn = malloc((size_t)M * inter * sizeof(double));
    double *ffn_n = malloc((size_t)M * inter * sizeof(double));
    double *dn_out = malloc((size_t)M * H * sizeof(double));
    double *wbuf = malloc((size_t)chunk * inter * sizeof(double));
    double *cos_tbl = malloc((size_t)M * hd * sizeof(double));
    double *sin_tbl = malloc((size_t)M * hd * sizeof(double));
    if (!ref->logits_ref || !h_cur || !h_nxt || !h1 || !aq || !rsc || !qkv ||
        !q_rot || !k_full || !v_full || !attn || !attn_n || !o_out ||
        !res_mid || !gu || !ffn || !ffn_n || !dn_out || !wbuf || !cos_tbl ||
        !sin_tbl) {
        free(h_cur);
        free(h_nxt);
        free(h1);
        free(aq);
        free(rsc);
        free(qkv);
        free(q_rot);
        free(k_full);
        free(v_full);
        free(attn);
        free(attn_n);
        free(o_out);
        free(res_mid);
        free(gu);
        free(ffn);
        free(ffn_n);
        free(dn_out);
        free(wbuf);
        free(cos_tbl);
        free(sin_tbl);
        return BM_ERR_MEMORY;
    }

    // 1. Tied W4A16 embedding gather
    const uint8_t *ew = st->embed_w[VS_OURS].contents;
    const uint16_t *es = st->embed_s[VS_OURS].contents;
    const uint8_t *ez = st->embed_z[VS_OURS].contents;
    for (uint32_t s = 0u; s < M; s++) {
        uint32_t tok = st->tokens[s];
        const uint8_t *wr = ew + (size_t)tok * (H / 2u);
        const uint16_t *sr = es + (size_t)tok * ng_h;
        double *dst = h_cur + (size_t)s * H;
        for (uint32_t g = 0u; g < ng_h; g++) {
            _Float16 s16;
            memcpy(&s16, &sr[g], 2);
            size_t zi = (size_t)tok * ng_h + g;
            int zp =
                (zi & 1u) ? ((ez[zi >> 1] >> 4) & 0xFu) : (ez[zi >> 1] & 0xFu);
            uint32_t k0 = g * gs;
            for (uint32_t j = 0u; j < gs; j += 2u) {
                uint8_t b = wr[(k0 + j) >> 1];
                int q0 = (int)(b & 0xFu);
                int q1 = (int)((b >> 4) & 0xFu);
                dst[k0 + j] = (double)(s16 * (_Float16)(q0 - zp));
                dst[k0 + j + 1u] = (double)(s16 * (_Float16)(q1 - zp));
            }
        }
    }

    for (uint32_t j = 0u; j < hd; j++) {
        double invf =
            pow((double)LLM_BN_1B_THETA, -2.0 * (double)j / (double)D);
        for (uint32_t s = 0u; s < M; s++) {
            double ang = (double)(pos + s) * invf;
            cos_tbl[(size_t)s * hd + j] = cos(ang);
            sin_tbl[(size_t)s * hd + j] = sin(ang);
        }
    }

    // 2. All 16 BitNet b1.58 Transformer layers (with SubLN)
    const double sc_att = 1.0 / sqrt((double)D);
    const uint32_t g_ratio = Hq / Hkv;
    const uint32_t n_qkv = st->n_qkv;
    const uint32_t n_gu = st->n_gu;
    const uint32_t kv_dim = Hkv * D;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
        const llm_bn_layer_ours *lo = &st->layers_ours[l];

        ref_rmsnorm_f64(h_cur, lo->n1.contents, h1, M, H, LLM_BN_1B_EPS);
        ref_quant_f64(h1, M, H, qmax, aq, rsc);
        ternary_matmul_f64_fast(aq, rsc, M, n_qkv, H, lo->qkv_pos.contents,
                                lo->qkv_neg.contents, st->sc_h, qkv, wbuf,
                                chunk);

        // RoPE + KV cache assembly
        const uint16_t *kinit = lo->k_cache.contents;
        const uint16_t *vinit = lo->v_cache.contents;
        for (uint32_t h = 0u; h < Hq; h++) {
            for (uint32_t s = 0u; s < M; s++) {
                const double *src = qkv + (size_t)s * n_qkv + (size_t)h * D;
                double *dst = q_rot + ((size_t)h * M + s) * D;
                const double *cv = cos_tbl + (size_t)s * hd;
                const double *sv = sin_tbl + (size_t)s * hd;
                for (uint32_t j = 0u; j < hd; j++) {
                    dst[j] = src[j] * cv[j] - src[hd + j] * sv[j];
                    dst[hd + j] = src[hd + j] * cv[j] + src[j] * sv[j];
                }
            }
        }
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
                const double *kr =
                    qkv + (size_t)s * n_qkv + H + (size_t)h * D;
                const double *vr =
                    qkv + (size_t)s * n_qkv + H + kv_dim + (size_t)h * D;
                double *kd = k_full + ((size_t)h * C + p) * D;
                double *vd = v_full + ((size_t)h * C + p) * D;
                const double *cv = cos_tbl + (size_t)s * hd;
                const double *sv = sin_tbl + (size_t)s * hd;
                for (uint32_t j = 0u; j < hd; j++) {
                    kd[j] = kr[j] * cv[j] - kr[hd + j] * sv[j];
                    kd[hd + j] = kr[hd + j] * cv[j] + kr[j] * sv[j];
                }
                memcpy(vd, vr, (size_t)D * sizeof(double));
            }
        }

        // Parallel causal GQA SDPA across all 32 query heads
        dispatch_apply(Hq, dq, ^(size_t h_sz) {
          uint32_t h = (uint32_t)h_sz;
          uint32_t kh = h / g_ratio;
          double *scores = malloc((size_t)C * sizeof(double));
          for (uint32_t qi = 0u; qi < M; qi++) {
              uint32_t lim = (M > 1u) ? (pos + qi + 1u) : C;
              const double *qr = q_rot + ((size_t)h * M + qi) * D;
              double mx = -INFINITY;
              for (uint32_t j = 0u; j < lim; j++) {
                  const double *kr = k_full + ((size_t)kh * C + j) * D;
                  double dot = 0.0;
                  for (uint32_t c = 0u; c < D; c++) {
                      dot += qr[c] * kr[c];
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
              double inv_sm = 1.0 / sm;
              double *ao = attn + (size_t)qi * H + (size_t)h * D;
              memset(ao, 0, (size_t)D * sizeof(double));
              for (uint32_t j = 0u; j < lim; j++) {
                  double wt = scores[j] * inv_sm;
                  const double *vr = v_full + ((size_t)kh * C + j) * D;
                  for (uint32_t c = 0u; c < D; c++) {
                      ao[c] += wt * vr[c];
                  }
              }
          }
          free(scores);
        });

        // Attention SubLN + Quant + O projection
        ref_rmsnorm_f64(attn, lo->asub.contents, attn_n, M, H, LLM_BN_1B_EPS);
        ref_quant_f64(attn_n, M, H, qmax, aq, rsc);
        ternary_matmul_f64_fast(aq, rsc, M, H, H, lo->o_pos.contents,
                                lo->o_neg.contents, st->sc_h, o_out, wbuf,
                                chunk);

        // Residual + FFN RMSNorm + Quant + Gate+Up projection
        for (size_t i = 0u; i < (size_t)M * H; i++) {
            res_mid[i] = h_cur[i] + o_out[i];
        }
        ref_rmsnorm_f64(res_mid, lo->n2.contents, h1, M, H, LLM_BN_1B_EPS);
        ref_quant_f64(h1, M, H, qmax, aq, rsc);
        ternary_matmul_f64_fast(aq, rsc, M, n_gu, H, lo->gu_pos.contents,
                                lo->gu_neg.contents, st->sc_h, gu, wbuf, chunk);

        // SwiGLU + FFN SubLN + Quant + Down projection
        for (uint32_t r = 0u; r < M; r++) {
            const double *gr = gu + (size_t)r * n_gu;
            const double *ur = gr + inter;
            double *fr = ffn + (size_t)r * inter;
            for (uint32_t j = 0u; j < inter; j++) {
                fr[j] = (gr[j] / (1.0 + exp(-gr[j]))) * ur[j];
            }
        }
        ref_rmsnorm_f64(ffn, lo->fsub.contents, ffn_n, M, inter, LLM_BN_1B_EPS);
        ref_quant_f64(ffn_n, M, inter, qmax, aq, rsc);
        ternary_matmul_f64_fast(aq, rsc, M, H, inter, lo->dn_pos.contents,
                                lo->dn_neg.contents, st->sc_i, dn_out, wbuf,
                                chunk);

        for (size_t i = 0u; i < (size_t)M * H; i++) {
            h_nxt[i] = res_mid[i] + dn_out[i];
        }
        double *tmp = h_cur;
        h_cur = h_nxt;
        h_nxt = tmp;
    }

    // 3. Final RMSNorm on last token + tied 128,256-vocab W4A16 LM head
    const double *last_h = h_cur + (size_t)(M - 1u) * H;
    ref_rmsnorm_f64(last_h, st->norm_final[VS_OURS].contents, h1, 1u, H,
                    LLM_BN_1B_EPS);
    w4_matmul_f64_fast(h1, 1u, V, H, gs, ew, es, ez, ref->logits_ref, wbuf,
                       chunk);

    double best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (uint32_t j = 0u; j < V; j++) {
        if (j == 0u || ref->logits_ref[j] > best_v) {
            best_v = ref->logits_ref[j];
            best_i = j;
        }
    }
    ref->ref_argmax = best_i;

    free(cos_tbl);
    free(sin_tbl);
    free(h_cur);
    free(h_nxt);
    free(h1);
    free(aq);
    free(rsc);
    free(qkv);
    free(q_rot);
    free(k_full);
    free(v_full);
    free(attn);
    free(attn_n);
    free(o_out);
    free(res_mid);
    free(gu);
    free(ffn);
    free(ffn_n);
    free(dn_out);
    free(wbuf);
    return BM_OK;
}

static void check_side(const llm_bn_vs_state *st, const llm_bn_ref_data *ref,
                       int side, int *pass_out, char *text, size_t size)
{
    const uint32_t V = LLM_BN_1B_VOCAB;
    const uint16_t *lp = st->logits[side].contents;
    const double atol = st->is_a4 ? LLM_BN_LOGIT_ATOL_A4 : LLM_BN_LOGIT_ATOL_A8;
    const double rtol = st->is_a4 ? LLM_BN_LOGIT_RTOL_A4 : LLM_BN_LOGIT_RTOL_A8;
    const double mae_tol =
        st->is_a4 ? LLM_BN_LOGIT_MAE_A4 : LLM_BN_LOGIT_MAE_A8;

    uint64_t failed = 0u;
    double sum_err = 0.0;
    double max_err = 0.0;
    float best_v = -INFINITY;
    uint32_t cpu_argmax = 0u;

    for (uint32_t j = 0u; j < V; j++) {
        float gv = f16_to_f32(lp[j]);
        double err = fabs((double)gv - ref->logits_ref[j]);
        double tol = atol + rtol * fabs(ref->logits_ref[j]);
        if (!isfinite(gv) || !isfinite(ref->logits_ref[j]) || !isfinite(err) ||
            err > tol) {
            failed++;
        }
        if (isfinite(err)) {
            sum_err += err;
            if (err >= max_err) {
                max_err = err;
            }
        }
        if (isfinite(gv) && (j == 0u || gv > best_v)) {
            best_v = gv;
            cpu_argmax = j;
        }
    }
    const double mae = sum_err / (double)V;
    if (mae > mae_tol) {
        failed++;
    }

    const uint32_t got_arg = st->argmax_out[side];
    int arg_exact_gpu = (got_arg == cpu_argmax && got_arg < V);
    double ref_best = ref->logits_ref[ref->ref_argmax];
    double ref_got = (got_arg < V) ? ref->logits_ref[got_arg] : -INFINITY;
    double arg_tol = 2.0 * (atol + rtol * fabs(ref_best));
    int arg_ok = arg_exact_gpu && (ref_best - ref_got <= arg_tol);
    if (!arg_ok) {
        failed++;
    }

    *pass_out = (failed == 0u);
    double gns = (side == VS_BASE) ? st->base_gpu_ns : st->ours_gpu_ns;
    snprintf(text, size,
             "v=%u failed=%llu max_err=%.3g mae=%.3g arg=%u/%u gpu_ns=%.1f", V,
             (unsigned long long)failed, max_err, mae, got_arg, ref->ref_argmax,
             gns);
}

// ---------------------------------------------------------------------------
// Apple MPSGraph builders (monolithic 16L AND single-CB stacked 16L)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mps_embed_w4_u8(MPSGraph *g, MPSGraphTensor *tok_i32,
                                       MPSGraphTensor *ew_u8,
                                       MPSGraphTensor *es_f16,
                                       MPSGraphTensor *ez_u8, uint32_t M,
                                       uint32_t H, uint32_t gs)
{
    const uint32_t ng = H / gs;
    MPSGraphTensor *gw = [g gatherWithUpdatesTensor:ew_u8
                                      indicesTensor:tok_i32
                                               axis:0
                                    batchDimensions:0
                                               name:nil];
    MPSGraphTensor *gs_t = [g gatherWithUpdatesTensor:es_f16
                                        indicesTensor:tok_i32
                                                 axis:0
                                      batchDimensions:0
                                                 name:nil];
    MPSGraphTensor *gz = [g gatherWithUpdatesTensor:ez_u8
                                      indicesTensor:tok_i32
                                               axis:0
                                    batchDimensions:0
                                               name:nil];
    MPSGraphTensor *mask15 =
        [g constantWithScalar:15.0 dataType:MPSDataTypeUInt8];
    MPSGraphTensor *sh4 = [g constantWithScalar:4.0 dataType:MPSDataTypeUInt8];
    MPSGraphTensor *w_lo =
        [g bitwiseANDWithPrimaryTensor:gw secondaryTensor:mask15 name:nil];
    MPSGraphTensor *w_hi =
        [g bitwiseRightShiftWithPrimaryTensor:gw secondaryTensor:sh4 name:nil];
    MPSGraphTensor *w_st = [g stackTensors:@[ w_lo, w_hi ] axis:2 name:nil];
    MPSGraphTensor *w_q =
        [g castTensor:[g reshapeTensor:w_st
                             withShape:@[ @(M), @(ng), @(gs) ]
                                  name:nil]
               toType:MPSDataTypeFloat16
                 name:nil];
    MPSGraphTensor *z_lo =
        [g bitwiseANDWithPrimaryTensor:gz secondaryTensor:mask15 name:nil];
    MPSGraphTensor *z_hi =
        [g bitwiseRightShiftWithPrimaryTensor:gz secondaryTensor:sh4 name:nil];
    MPSGraphTensor *z_st = [g stackTensors:@[ z_lo, z_hi ] axis:2 name:nil];
    MPSGraphTensor *z_q =
        [g castTensor:[g reshapeTensor:z_st
                             withShape:@[ @(M), @(ng), @1 ]
                                  name:nil]
               toType:MPSDataTypeFloat16
                 name:nil];
    MPSGraphTensor *s_r =
        [g reshapeTensor:gs_t withShape:@[ @(M), @(ng), @1 ] name:nil];
    MPSGraphTensor *diff =
        [g subtractionWithPrimaryTensor:w_q secondaryTensor:z_q name:nil];
    MPSGraphTensor *deq =
        [g multiplicationWithPrimaryTensor:diff secondaryTensor:s_r name:nil];
    return [g reshapeTensor:deq withShape:@[ @(M), @(H) ] name:nil];
}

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

static MPSGraphTensor *mps_quant_proj_f16(MPSGraph *g, MPSGraphTensor *vf,
                                          MPSGraphTensor *wt_f16, float qmax,
                                          float w_scale)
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
    MPSGraphTensor *a16 = [g
        castTensor:[g multiplicationWithPrimaryTensor:q
                                      secondaryTensor:scale
                                                 name:nil]
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *mm = [g matrixMultiplicationWithPrimaryTensor:a16
                                                  secondaryTensor:wt_f16
                                                             name:nil];
    MPSGraphTensor *ws =
        [g constantWithScalar:w_scale dataType:MPSDataTypeFloat32];
    return [g multiplicationWithPrimaryTensor:[g castTensor:mm
                                                     toType:MPSDataTypeFloat32
                                                       name:nil]
                              secondaryTensor:ws
                                         name:nil];
}

static MPSGraphTensor *mps_w4_proj(MPSGraph *g, MPSGraphTensor *a16,
                                   MPSGraphTensor *w_u4, MPSGraphTensor *s_f16,
                                   MPSGraphTensor *z_u4)
{
    MPSGraphTensor *wd = [g dequantizeTensor:w_u4
                                 scaleTensor:s_f16
                             zeroPointTensor:z_u4
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
    MPSGraphTensor *wt =
        [g transposeTensor:wd dimension:0 withDimension:1 name:nil];
    return [g matrixMultiplicationWithPrimaryTensor:a16
                                    secondaryTensor:wt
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

static MPSGraphTensor *mps_bitnet_layer_ops(
    MPSGraph *g, MPSGraphTensor *tx, MPSGraphTensor *tn1, MPSGraphTensor *tn2,
    MPSGraphTensor *tas, MPSGraphTensor *tfs, MPSGraphTensor *tcos,
    MPSGraphTensor *tsin, MPSGraphTensor *twqkv, MPSGraphTensor *tkh,
    MPSGraphTensor *tvh, MPSGraphTensor *tmask, MPSGraphTensor *two,
    MPSGraphTensor *twgu, MPSGraphTensor *twdn, uint32_t M, float qmax,
    float sc_h, float sc_i, MPSGraphTensor **kr_out, MPSGraphTensor **v4_out)
{
    const uint32_t H = LLM_BN_1B_H;
    const uint32_t inter = LLM_BN_1B_INTER;
    const uint32_t Hq = LLM_BN_1B_HQ;
    const uint32_t Hkv = LLM_BN_1B_HKV;
    const uint32_t D = LLM_BN_1B_D;
    const uint32_t kv_dim = Hkv * D;

    MPSGraphTensor *xf = [g castTensor:tx toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *h1 = mps_rmsnorm(
        g, xf, [g castTensor:tn1 toType:MPSDataTypeFloat32 name:nil],
        LLM_BN_1B_EPS);
    MPSGraphTensor *qkv = mps_quant_proj_f16(g, h1, twqkv, qmax, sc_h);

    MPSGraphTensor *q4 =
        [g transposeTensor:[g reshapeTensor:[g sliceTensor:qkv
                                                 dimension:1
                                                     start:0
                                                    length:H
                                                      name:nil]
                                  withShape:@[ @1, @(M), @(Hq), @(D) ]
                                       name:nil]
                 dimension:1
             withDimension:2
                      name:nil];
    MPSGraphTensor *k4 =
        [g transposeTensor:[g reshapeTensor:[g sliceTensor:qkv
                                                 dimension:1
                                                     start:H
                                                    length:kv_dim
                                                      name:nil]
                                  withShape:@[ @1, @(M), @(Hkv), @(D) ]
                                       name:nil]
                 dimension:1
             withDimension:2
                      name:nil];
    MPSGraphTensor *v4 = [g
        castTensor:[g transposeTensor:
                          [g reshapeTensor:[g sliceTensor:qkv
                                                dimension:1
                                                    start:H + kv_dim
                                                   length:kv_dim
                                                     name:nil]
                                 withShape:@[ @1, @(M), @(Hkv), @(D) ]
                                      name:nil]
                            dimension:1
                        withDimension:2
                                 name:nil]
            toType:MPSDataTypeFloat16
              name:nil];

    MPSGraphTensor *qr = mps_rope_half_f32(g, q4, tcos, tsin, D / 2u);
    MPSGraphTensor *kr = mps_rope_half_f32(g, k4, tcos, tsin, D / 2u);
    if (kr_out != NULL) {
        *kr_out = kr;
    }
    if (v4_out != NULL) {
        *v4_out = v4;
    }

    MPSGraphTensor *ka = (tkh != nil)
                             ? [g concatTensors:@[ tkh, kr ] dimension:2 name:nil]
                             : kr;
    MPSGraphTensor *va = (tvh != nil)
                             ? [g concatTensors:@[ tvh, v4 ] dimension:2 name:nil]
                             : v4;

    MPSGraphTensor *att4 = nil;
    const float sc = 1.0f / sqrtf((float)D);
    if (M > 1u && tmask == nil) {
        if (@available(macOS 27.0, *)) {
            MPSGraphSDPADescriptor *sd = [MPSGraphSDPADescriptor new];
            sd.scale = sc;
            sd.isCausal = YES;
            att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                     keyTensor:ka
                                                   valueTensor:va
                                                    descriptor:sd
                                                          name:nil];
        }
    }
    if (att4 == nil) {
        att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                 keyTensor:ka
                                               valueTensor:va
                                                maskTensor:tmask
                                                     scale:sc
                                                      name:nil];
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
        LLM_BN_1B_EPS);
    MPSGraphTensor *o_f = mps_quant_proj_f16(g, att_f, two, qmax, sc_h);
    MPSGraphTensor *res_f =
        [g additionWithPrimaryTensor:xf secondaryTensor:o_f name:nil];

    MPSGraphTensor *h2 = mps_rmsnorm(
        g, res_f, [g castTensor:tn2 toType:MPSDataTypeFloat32 name:nil],
        LLM_BN_1B_EPS);
    MPSGraphTensor *gu_f = mps_quant_proj_f16(g, h2, twgu, qmax, sc_h);
    MPSGraphTensor *gt =
        [g sliceTensor:gu_f dimension:1 start:0 length:inter name:nil];
    MPSGraphTensor *ut =
        [g sliceTensor:gu_f dimension:1 start:inter length:inter name:nil];
    MPSGraphTensor *ffn_f = [g
        multiplicationWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:gt
                               secondaryTensor:[g sigmoidWithTensor:gt
                                                               name:nil]
                                          name:nil]
                        secondaryTensor:ut
                                   name:nil];
    ffn_f = mps_rmsnorm(
        g, ffn_f, [g castTensor:tfs toType:MPSDataTypeFloat32 name:nil],
        LLM_BN_1B_EPS);
    MPSGraphTensor *dn_f = mps_quant_proj_f16(g, ffn_f, twdn, qmax, sc_i);
    return [g
        castTensor:[g additionWithPrimaryTensor:res_f
                                secondaryTensor:dn_f
                                           name:nil]
            toType:MPSDataTypeFloat16
              name:nil];
}

// Explicitly map BOTH exec.feedTensors AND exec.targetTensors because
// compileWithDevice: can reorder targetTensors on macOS 27.2.
static int map_exec_io(MPSGraphExecutable *ex, NSDictionary *feed_map,
                       NSDictionary *res_map,
                       NSArray<MPSGraphTensorData *> **in_out,
                       NSArray<MPSGraphTensorData *> **out_out)
{
    if (ex == nil) {
        return 0;
    }
    NSMutableArray<MPSGraphTensorData *> *ins =
        [NSMutableArray arrayWithCapacity:ex.feedTensors.count];
    NSMutableArray<MPSGraphTensorData *> *outs =
        [NSMutableArray arrayWithCapacity:ex.targetTensors.count];
    for (MPSGraphTensor *ft in ex.feedTensors) {
        MPSGraphTensorData *td = feed_map[ft];
        if (td == nil) {
            return 0;
        }
        [ins addObject:td];
    }
    for (MPSGraphTensor *tt in ex.targetTensors) {
        MPSGraphTensorData *td = res_map[tt];
        if (td == nil) {
            return 0;
        }
        [outs addObject:td];
    }
    if (outs.count != res_map.count) {
        return 0;
    }
    *in_out = ins;
    *out_out = outs;
    return 1;
}

static void build_apple_models_inner(llm_bn_vs_state *st)
{
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t H = LLM_BN_1B_H;
    const uint32_t inter = LLM_BN_1B_INTER;
    const uint32_t Hkv = LLM_BN_1B_HKV;
    const uint32_t D = LLM_BN_1B_D;
    const uint32_t gs = LLM_BN_1B_GS;
    const uint32_t V = LLM_BN_1B_VOCAB;
    const uint32_t n_qkv = st->n_qkv;
    const uint32_t n_gu = st->n_gu;

    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:llm_bn_device];
    MPSGraphCompilationDescriptor *cd1 = [MPSGraphCompilationDescriptor new];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [MPSGraphCompilationDescriptor new];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->exec_l0 = [MPSGraphExecutionDescriptor new];
    st->exec_l0.compilationDescriptor = cd0;

    // -----------------------------------------------------------------------
    // A. Monolithic 16-layer MPSGraph (full.l1, full.l0, full.exec)
    // -----------------------------------------------------------------------
    MPSGraph *gf = [MPSGraph new];
    NSMutableDictionary *ff = [NSMutableDictionary new];
    NSMutableDictionary *fft = [NSMutableDictionary new];
    void (^af)(MPSGraphTensor *, id<MTLBuffer>, NSArray *, MPSDataType) =
        ^(MPSGraphTensor *t, id<MTLBuffer> b, NSArray *sh, MPSDataType dt) {
          ff[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                          shape:sh
                                                       dataType:dt];
          fft[t] = [[MPSGraphShapedType alloc] initWithShape:sh dataType:dt];
        };

    MPSGraphTensor *fti = [gf placeholderWithShape:@[ @(M) ]
                                          dataType:MPSDataTypeInt32
                                              name:@"tok"];
    MPSGraphTensor *few8 = [gf placeholderWithShape:@[ @(V), @(H / 2u) ]
                                           dataType:MPSDataTypeUInt8
                                               name:@"ew8"];
    MPSGraphTensor *fes = [gf placeholderWithShape:@[ @(V), @(H / gs) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"es"];
    MPSGraphTensor *fez8 = [gf placeholderWithShape:@[ @(V), @(H / (2u * gs)) ]
                                           dataType:MPSDataTypeUInt8
                                               name:@"ez8"];
    MPSGraphTensor *flw4 = [gf placeholderWithShape:@[ @(V), @(H) ]
                                           dataType:MPSDataTypeUInt4
                                               name:@"lw4"];
    MPSGraphTensor *flz4 = [gf placeholderWithShape:@[ @(V), @(H / gs) ]
                                           dataType:MPSDataTypeUInt4
                                               name:@"lz4"];
    MPSGraphTensor *fcos =
        [gf placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                        dataType:MPSDataTypeFloat32
                            name:@"cos"];
    MPSGraphTensor *fsin =
        [gf placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                        dataType:MPSDataTypeFloat32
                            name:@"sin"];
    af(fti, st->base_tok_i32, @[ @(M) ], MPSDataTypeInt32);
    af(few8, st->embed_w[VS_BASE], @[ @(V), @(H / 2u) ], MPSDataTypeUInt8);
    af(fes, st->embed_s[VS_BASE], @[ @(V), @(H / gs) ], MPSDataTypeFloat16);
    af(fez8, st->embed_z[VS_BASE], @[ @(V), @(H / (2u * gs)) ],
       MPSDataTypeUInt8);
    af(flw4, st->embed_w[VS_BASE], @[ @(V), @(H) ], MPSDataTypeUInt4);
    af(flz4, st->embed_z[VS_BASE], @[ @(V), @(H / gs) ], MPSDataTypeUInt4);
    af(fcos, st->base_cos32, @[ @1, @1, @(M), @(D / 2u) ], MPSDataTypeFloat32);
    af(fsin, st->base_sin32, @[ @1, @1, @(M), @(D / 2u) ], MPSDataTypeFloat32);

    MPSGraphTensor *fmask = nil;
    if (st->base_mask != nil) {
        fmask = [gf placeholderWithShape:@[ @1, @1, @(M), @(C) ]
                                dataType:MPSDataTypeFloat16
                                    name:@"mask"];
        af(fmask, st->base_mask, @[ @1, @1, @(M), @(C) ], MPSDataTypeFloat16);
    }

    MPSGraphTensor *cur = mps_embed_w4_u8(gf, fti, few8, fes, fez8, M, H, gs);
    for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
        const llm_bn_layer_base *lb = &st->layers_base[l];
        MPSGraphTensor *n1 = [gf placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *n2 = [gf placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *asub = [gf placeholderWithShape:@[ @1, @(H) ]
                                               dataType:MPSDataTypeFloat16
                                                   name:nil];
        MPSGraphTensor *fsub = [gf placeholderWithShape:@[ @1, @(inter) ]
                                               dataType:MPSDataTypeFloat16
                                                   name:nil];
        MPSGraphTensor *wqkv = [gf placeholderWithShape:@[ @(H), @(n_qkv) ]
                                               dataType:MPSDataTypeFloat16
                                                   name:nil];
        MPSGraphTensor *wo = [gf placeholderWithShape:@[ @(H), @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *wgu = [gf placeholderWithShape:@[ @(H), @(n_gu) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *wdn = [gf placeholderWithShape:@[ @(inter), @(H) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        af(n1, lb->n1, @[ @1, @(H) ], MPSDataTypeFloat16);
        af(n2, lb->n2, @[ @1, @(H) ], MPSDataTypeFloat16);
        af(asub, lb->asub, @[ @1, @(H) ], MPSDataTypeFloat16);
        af(fsub, lb->fsub, @[ @1, @(inter) ], MPSDataTypeFloat16);
        af(wqkv, lb->f16_qkv, @[ @(H), @(n_qkv) ], MPSDataTypeFloat16);
        af(wo, lb->f16_o, @[ @(H), @(H) ], MPSDataTypeFloat16);
        af(wgu, lb->f16_gu, @[ @(H), @(n_gu) ], MPSDataTypeFloat16);
        af(wdn, lb->f16_dn, @[ @(inter), @(H) ], MPSDataTypeFloat16);

        MPSGraphTensor *tkh = nil, *tvh = nil;
        if (pos > 0u) {
            tkh = [gf placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                                  dataType:MPSDataTypeFloat16
                                      name:nil];
            tvh = [gf placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                                  dataType:MPSDataTypeFloat16
                                      name:nil];
            af(tkh, lb->k_hist, @[ @1, @(Hkv), @(pos), @(D) ],
               MPSDataTypeFloat16);
            af(tvh, lb->v_hist, @[ @1, @(Hkv), @(pos), @(D) ],
               MPSDataTypeFloat16);
        }
        cur = mps_bitnet_layer_ops(gf, cur, n1, n2, asub, fsub, fcos, fsin,
                                   wqkv, tkh, tvh, fmask, wo, wgu, wdn, M,
                                   st->qmax, st->sc_h, st->sc_i, NULL, NULL);
    }

    MPSGraphTensor *fnf = [gf placeholderWithShape:@[ @1, @(H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"nf"];
    af(fnf, st->norm_final[VS_BASE], @[ @1, @(H) ], MPSDataTypeFloat16);
    MPSGraphTensor *flast =
        (M > 1u) ? [gf sliceTensor:cur
                         dimension:0
                             start:(NSInteger)(M - 1u)
                            length:1
                              name:nil]
                 : cur;
    MPSGraphTensor *fhnorm = [gf
        castTensor:mps_rmsnorm(
                       gf,
                       [gf castTensor:flast
                               toType:MPSDataTypeFloat32
                                 name:nil],
                       [gf castTensor:fnf toType:MPSDataTypeFloat32 name:nil],
                       LLM_BN_1B_EPS)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *flog = mps_w4_proj(gf, fhnorm, flw4, fes, flz4);
    MPSGraphTensor *farg =
        [gf reductionArgMaximumWithTensor:flog axis:-1 name:nil];

    MPSGraphTensorData *td_lg =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->logits[VS_BASE]
                                                shape:@[ @1, @(V) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_ag =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_argmax
                                                shape:@[ @1, @1 ]
                                             dataType:MPSDataTypeInt32];
    st->full_graph = gf;
    st->full_feeds = ff;
    st->full_ftypes = fft;
    st->full_results = @{flog : td_lg, farg : td_ag};
    st->full_targets = @[ flog, farg ];

    st->full_exec = [gf compileWithDevice:gdev
                                    feeds:fft
                            targetTensors:st->full_targets
                         targetOperations:nil
                    compilationDescriptor:cd1];
    if (st->full_exec != nil) {
        NSArray<MPSGraphTensorData *> *fin = nil, *fout = nil;
        if (map_exec_io(st->full_exec, ff, st->full_results, &fin, &fout)) {
            st->full_exec_in = fin;
            st->full_exec_out = fout;
        } else {
            st->full_exec = nil;
        }
    }

    // -----------------------------------------------------------------------
    // B. Single-CB stacked 16-layer MPSGraphExecutables (stk.l1, stk.l0)
    // -----------------------------------------------------------------------
    MPSGraphTensorData *td_p[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_ping[0]
                                                shape:@[ @(M), @(H) ]
                                             dataType:MPSDataTypeFloat16],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_ping[1]
                                                shape:@[ @(M), @(H) ]
                                             dataType:MPSDataTypeFloat16],
    };
    MPSGraphTensorData *td_cos =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_cos32
                                                shape:@[ @1, @1, @(M), @(D / 2u) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_sin =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_sin32
                                                shape:@[ @1, @1, @(M), @(D / 2u) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_kn =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_k_new
                                                shape:@[ @1, @(Hkv), @(M), @(D) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_vn =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_v_new
                                                shape:@[ @1, @(Hkv), @(M), @(D) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_mask =
        st->base_mask
            ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_mask
                                                      shape:@[ @1, @1, @(M), @(C) ]
                                                   dataType:MPSDataTypeFloat16]
            : nil;

    // B1. Embed exec
    MPSGraph *ge = [MPSGraph new];
    MPSGraphTensor *e_ti = [ge placeholderWithShape:@[ @(M) ]
                                           dataType:MPSDataTypeInt32
                                               name:@"tok"];
    MPSGraphTensor *e_w = [ge placeholderWithShape:@[ @(V), @(H / 2u) ]
                                          dataType:MPSDataTypeUInt8
                                              name:@"ew"];
    MPSGraphTensor *e_s = [ge placeholderWithShape:@[ @(V), @(H / gs) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"es"];
    MPSGraphTensor *e_z = [ge placeholderWithShape:@[ @(V), @(H / (2u * gs)) ]
                                          dataType:MPSDataTypeUInt8
                                              name:@"ez"];
    MPSGraphTensor *e_out =
        mps_embed_w4_u8(ge, e_ti, e_w, e_s, e_z, M, H, gs);
    NSDictionary *e_ft = @{
        e_ti : [[MPSGraphShapedType alloc] initWithShape:@[ @(M) ]
                                                dataType:MPSDataTypeInt32],
        e_w : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H / 2u) ]
                                               dataType:MPSDataTypeUInt8],
        e_s : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H / gs) ]
                                               dataType:MPSDataTypeFloat16],
        e_z : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H / (2u * gs)) ]
                                               dataType:MPSDataTypeUInt8],
    };
    st->stk_emb = [ge compileWithDevice:gdev
                                  feeds:e_ft
                          targetTensors:@[ e_out ]
                       targetOperations:nil
                  compilationDescriptor:cd1];
    if (st->stk_emb != nil) {
        NSDictionary *em = @{
            e_ti : ff[fti],
            e_w : ff[few8],
            e_s : ff[fes],
            e_z : ff[fez8],
        };
        NSArray *ei = nil, *eo = nil;
        if (map_exec_io(st->stk_emb, em, @{e_out : td_p[0]}, &ei, &eo)) {
            st->stk_emb_in = ei;
            st->stk_emb_out = eo;
        } else {
            st->stk_emb = nil;
        }
    }

    // B2. Single reusable BitNet Transformer layer exec (compiled at L1 & L0)
    MPSGraph *gl = [MPSGraph new];
    MPSGraphTensor *lx = [gl placeholderWithShape:@[ @(M), @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"x"];
    MPSGraphTensor *ln1 = [gl placeholderWithShape:@[ @1, @(H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"n1"];
    MPSGraphTensor *ln2 = [gl placeholderWithShape:@[ @1, @(H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"n2"];
    MPSGraphTensor *las = [gl placeholderWithShape:@[ @1, @(H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"as"];
    MPSGraphTensor *lfs = [gl placeholderWithShape:@[ @1, @(inter) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"fs"];
    MPSGraphTensor *lcos =
        [gl placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                        dataType:MPSDataTypeFloat32
                            name:@"cos"];
    MPSGraphTensor *lsin =
        [gl placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                        dataType:MPSDataTypeFloat32
                            name:@"sin"];
    MPSGraphTensor *lwqkv = [gl placeholderWithShape:@[ @(H), @(n_qkv) ]
                                            dataType:MPSDataTypeFloat16
                                                name:@"wqkv"];
    MPSGraphTensor *lwo = [gl placeholderWithShape:@[ @(H), @(H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"wo"];
    MPSGraphTensor *lwgu = [gl placeholderWithShape:@[ @(H), @(n_gu) ]
                                           dataType:MPSDataTypeFloat16
                                               name:@"wgu"];
    MPSGraphTensor *lwd = [gl placeholderWithShape:@[ @(inter), @(H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"wd"];
    NSMutableDictionary *l_ft = [@{
        lx : [[MPSGraphShapedType alloc] initWithShape:@[ @(M), @(H) ]
                                              dataType:MPSDataTypeFloat16],
        ln1 : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ]
                                               dataType:MPSDataTypeFloat16],
        ln2 : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ]
                                               dataType:MPSDataTypeFloat16],
        las : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ]
                                               dataType:MPSDataTypeFloat16],
        lfs : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(inter) ]
                                               dataType:MPSDataTypeFloat16],
        lcos : [[MPSGraphShapedType alloc]
            initWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                 dataType:MPSDataTypeFloat32],
        lsin : [[MPSGraphShapedType alloc]
            initWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                 dataType:MPSDataTypeFloat32],
        lwqkv : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(n_qkv) ]
                                                 dataType:MPSDataTypeFloat16],
        lwo : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(H) ]
                                               dataType:MPSDataTypeFloat16],
        lwgu : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(n_gu) ]
                                                dataType:MPSDataTypeFloat16],
        lwd : [[MPSGraphShapedType alloc] initWithShape:@[ @(inter), @(H) ]
                                               dataType:MPSDataTypeFloat16],
    } mutableCopy];
    MPSGraphTensor *lkh = nil, *lvh = nil, *lmask = nil;
    if (pos > 0u) {
        lkh = [gl placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                              dataType:MPSDataTypeFloat16
                                  name:@"kh"];
        lvh = [gl placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                              dataType:MPSDataTypeFloat16
                                  name:@"vh"];
        l_ft[lkh] = [[MPSGraphShapedType alloc]
            initWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                 dataType:MPSDataTypeFloat16];
        l_ft[lvh] = [[MPSGraphShapedType alloc]
            initWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                 dataType:MPSDataTypeFloat16];
    }
    if (st->base_mask != nil) {
        lmask = [gl placeholderWithShape:@[ @1, @1, @(M), @(C) ]
                                dataType:MPSDataTypeFloat16
                                    name:@"mask"];
        l_ft[lmask] = [[MPSGraphShapedType alloc]
            initWithShape:@[ @1, @1, @(M), @(C) ]
                 dataType:MPSDataTypeFloat16];
    }
    MPSGraphTensor *lkr = nil, *lv4 = nil;
    MPSGraphTensor *lyout = mps_bitnet_layer_ops(
        gl, lx, ln1, ln2, las, lfs, lcos, lsin, lwqkv, lkh, lvh, lmask, lwo,
        lwgu, lwd, M, st->qmax, st->sc_h, st->sc_i, &lkr, &lv4);
    st->stk_lay[0] = [gl compileWithDevice:gdev
                                     feeds:l_ft
                             targetTensors:@[ lyout, lkr, lv4 ]
                          targetOperations:nil
                     compilationDescriptor:cd1];
    st->stk_lay[1] = [gl compileWithDevice:gdev
                                     feeds:l_ft
                             targetTensors:@[ lyout, lkr, lv4 ]
                          targetOperations:nil
                     compilationDescriptor:cd0];

    for (int opt = 0; opt < 2; opt++) {
        if (st->stk_lay[opt] == nil) {
            continue;
        }
        NSMutableArray *all_in =
            [NSMutableArray arrayWithCapacity:LLM_BN_1B_LAYERS];
        NSMutableArray *all_out =
            [NSMutableArray arrayWithCapacity:LLM_BN_1B_LAYERS];
        int ok = 1;
        for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
            const llm_bn_layer_base *lb = &st->layers_base[l];
            NSMutableDictionary *lm = [@{
                lx : td_p[l & 1u],
                ln1 : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->n1
                                shape:@[ @1, @(H) ]
                             dataType:MPSDataTypeFloat16],
                ln2 : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->n2
                                shape:@[ @1, @(H) ]
                             dataType:MPSDataTypeFloat16],
                las : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->asub
                                shape:@[ @1, @(H) ]
                             dataType:MPSDataTypeFloat16],
                lfs : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->fsub
                                shape:@[ @1, @(inter) ]
                             dataType:MPSDataTypeFloat16],
                lcos : td_cos,
                lsin : td_sin,
                lwqkv : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->f16_qkv
                                shape:@[ @(H), @(n_qkv) ]
                             dataType:MPSDataTypeFloat16],
                lwo : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->f16_o
                                shape:@[ @(H), @(H) ]
                             dataType:MPSDataTypeFloat16],
                lwgu : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->f16_gu
                                shape:@[ @(H), @(n_gu) ]
                             dataType:MPSDataTypeFloat16],
                lwd : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->f16_dn
                                shape:@[ @(inter), @(H) ]
                             dataType:MPSDataTypeFloat16],
            } mutableCopy];
            if (pos > 0u) {
                lm[lkh] = [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->k_hist
                                shape:@[ @1, @(Hkv), @(pos), @(D) ]
                             dataType:MPSDataTypeFloat16];
                lm[lvh] = [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->v_hist
                                shape:@[ @1, @(Hkv), @(pos), @(D) ]
                             dataType:MPSDataTypeFloat16];
            }
            if (lmask != nil && td_mask != nil) {
                lm[lmask] = td_mask;
            }
            NSDictionary *lom =
                @{lyout : td_p[(l + 1u) & 1u], lkr : td_kn, lv4 : td_vn};
            NSArray *li = nil, *lo = nil;
            if (!map_exec_io(st->stk_lay[opt], lm, lom, &li, &lo)) {
                ok = 0;
                break;
            }
            [all_in addObject:li];
            [all_out addObject:lo];
        }
        if (ok) {
            st->stk_lay_in[opt] = all_in;
            st->stk_lay_out[opt] = all_out;
        } else {
            st->stk_lay[opt] = nil;
        }
    }

    // B3. Final RMSNorm + 128k W4A16 LM head + argMax exec
    MPSGraph *gh = [MPSGraph new];
    MPSGraphTensor *hx = [gh placeholderWithShape:@[ @(M), @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"x"];
    MPSGraphTensor *hnf = [gh placeholderWithShape:@[ @1, @(H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"nf"];
    MPSGraphTensor *hlw = [gh placeholderWithShape:@[ @(V), @(H) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"lw"];
    MPSGraphTensor *hls = [gh placeholderWithShape:@[ @(V), @(H / gs) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"ls"];
    MPSGraphTensor *hlz = [gh placeholderWithShape:@[ @(V), @(H / gs) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"lz"];
    MPSGraphTensor *hlast =
        (M > 1u) ? [gh sliceTensor:hx
                         dimension:0
                             start:(NSInteger)(M - 1u)
                            length:1
                              name:nil]
                 : hx;
    MPSGraphTensor *hnorm = [gh
        castTensor:mps_rmsnorm(
                       gh,
                       [gh castTensor:hlast
                               toType:MPSDataTypeFloat32
                                 name:nil],
                       [gh castTensor:hnf toType:MPSDataTypeFloat32 name:nil],
                       LLM_BN_1B_EPS)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *hlog = mps_w4_proj(gh, hnorm, hlw, hls, hlz);
    MPSGraphTensor *harg =
        [gh reductionArgMaximumWithTensor:hlog axis:-1 name:nil];
    NSDictionary *h_ft = @{
        hx : [[MPSGraphShapedType alloc] initWithShape:@[ @(M), @(H) ]
                                              dataType:MPSDataTypeFloat16],
        hnf : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ]
                                               dataType:MPSDataTypeFloat16],
        hlw : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H) ]
                                               dataType:MPSDataTypeUInt4],
        hls : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H / gs) ]
                                               dataType:MPSDataTypeFloat16],
        hlz : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H / gs) ]
                                               dataType:MPSDataTypeUInt4],
    };
    st->stk_head = [gh compileWithDevice:gdev
                                   feeds:h_ft
                           targetTensors:@[ hlog, harg ]
                        targetOperations:nil
                   compilationDescriptor:cd1];
    if (st->stk_head != nil) {
        NSDictionary *hm = @{
            hx : td_p[LLM_BN_1B_LAYERS & 1u],
            hnf : ff[fnf],
            hlw : ff[flw4],
            hls : ff[fes],
            hlz : ff[flz4],
        };
        NSArray *hi = nil, *ho = nil;
        if (map_exec_io(st->stk_head, hm, @{hlog : td_lg, harg : td_ag}, &hi,
                        &ho)) {
            st->stk_head_in = hi;
            st->stk_head_out = ho;
        } else {
            st->stk_head = nil;
        }
    }
}

static void build_apple_models(llm_bn_vs_state *st)
{
    @autoreleasepool {
        build_apple_models_inner(st);
    }
}

static bm_status trial_base(llm_bn_vs_state *st, llm_bn_base_id cand,
                            int use_event, double *wall_ns_out,
                            double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 2 || warmed < LLM_BN_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_base_once(st, cand, use_event, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0u ? dt : 1u;
        if (w >= 16) {
            break;
        }
    }
    double walls[LLM_BN_TRIAL_SAMPLES];
    double gpus[LLM_BN_TRIAL_SAMPLES];
    for (int i = 0; i < LLM_BN_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status =
            run_base_once(st, cand, use_event, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, LLM_BN_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[LLM_BN_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, LLM_BN_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[LLM_BN_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_ours(llm_bn_vs_state *st, int force_wait,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 3 || warmed < LLM_BN_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_ours_once(st, force_wait, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0u ? dt : 1u;
        if (w >= 16) {
            break;
        }
    }
    double walls[LLM_BN_TRIAL_SAMPLES];
    double gpus[LLM_BN_TRIAL_SAMPLES];
    for (int i = 0; i < LLM_BN_TRIAL_SAMPLES; i++) {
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
    qsort(walls, LLM_BN_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[LLM_BN_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, LLM_BN_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[LLM_BN_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status vs_llm_bitnet_prepare_inner(const vs_request *request,
                                             vs_pair *pair, char *message,
                                             size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    int is_prefill = 0;
    int is_a4 = 0;
    if (strcmp(request->name, "llm.bitnet.decode") == 0) {
        is_prefill = 0;
        is_a4 = 0;
    } else if (strcmp(request->name, "llm.bitnet.a4.decode") == 0) {
        is_prefill = 0;
        is_a4 = 1;
    } else if (strcmp(request->name, "llm.bitnet.prefill") == 0) {
        is_prefill = 1;
        is_a4 = 0;
    } else if (strcmp(request->name, "llm.bitnet.a4.prefill") == 0) {
        is_prefill = 1;
        is_a4 = 1;
    } else {
        snprintf(message, message_size, "unknown llm bitnet case '%s'",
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
    if (m64 == 0u || c64 == 0u || m64 > c64 || c64 > 16384u ||
        (is_prefill && m64 != c64)) {
        snprintf(message, message_size,
                 "%s: invalid size %llux%llu (need 1 <= M <= C <= 16384%s)",
                 request->name, (unsigned long long)m64,
                 (unsigned long long)c64,
                 is_prefill ? ", M == C for prefill" : "");
        return BM_ERR_ARG;
    }

    bm_status status = open_metal(message, message_size);
    if (status != BM_OK) {
        return status;
    }

    llm_bn_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->is_prefill = is_prefill;
    st->is_a4 = is_a4;
    st->qmax = is_a4 ? 7.0f : 127.0f;
    st->seq_q = (uint32_t)m64;
    st->seq_kv = (uint32_t)c64;
    st->pos_offset = st->seq_kv - st->seq_q;
    st->corrupt = request->corrupt;

    const uint32_t H = LLM_BN_1B_H;
    const uint32_t inter = LLM_BN_1B_INTER;
    const uint32_t Hkv = LLM_BN_1B_HKV;
    const uint32_t D = LLM_BN_1B_D;
    const uint32_t gs = LLM_BN_1B_GS;
    const uint32_t V = LLM_BN_1B_VOCAB;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    st->n_qkv = n_qkv;
    st->n_gu = n_gu;
    // Realistic 16-layer residual scaling so activations stay O(1) across depth
    st->sc_h = 0.08f / sqrtf((float)H * (float)LLM_BN_1B_LAYERS);
    st->sc_i = 0.08f / sqrtf((float)inter * (float)LLM_BN_1B_LAYERS);
    st->desc = (bm_llm_bitnet_desc){
        .num_layers = LLM_BN_1B_LAYERS,
        .vocab_size = V,
        .layer =
            {
                .hidden_dim = H,
                .intermediate_dim = inter,
                .heads_q = LLM_BN_1B_HQ,
                .heads_kv = Hkv,
                .head_dim = D,
                .max_seq_len = st->seq_kv,
                .eps = LLM_BN_1B_EPS,
                .rope_theta = LLM_BN_1B_THETA,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = is_a4 ? BM_BITNET_A4 : BM_BITNET_A8,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = gs,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };

    st->tokens = malloc((size_t)st->seq_q * sizeof(uint32_t));
    if (st->tokens == NULL) {
        llm_bn_release(st);
        return BM_ERR_MEMORY;
    }
    uint64_t tseed = 0x75517500ull ^ ((uint64_t)is_a4 << 32) ^
                     ((uint64_t)st->seq_q << 16) ^ (uint64_t)st->seq_kv;
    for (uint32_t i = 0u; i < st->seq_q; i++) {
        st->tokens[i] = (uint32_t)(splitmix64(&tseed) % V);
    }

    const size_t emb_wb = bm_qgemm_w_bytes(V, H);
    const size_t emb_sb = bm_qgemm_scales_count(V, H, gs) * 2u;
    const size_t emb_zb = bm_qgemm_zeros_bytes(V, H, gs);
    const size_t nw_b = (size_t)H * 2u;
    const size_t fw_b = (size_t)inter * 2u;
    const size_t lg_b = (size_t)V * 2u;
    const size_t kv_b = (size_t)Hkv * st->seq_kv * D * 2u;
    const size_t kw_h = bm_bitnet_k_words(H);
    const size_t kw_i = bm_bitnet_k_words(inter);
    const size_t qkv_pb = (size_t)n_qkv * kw_h * 4u;
    const size_t o_pb = (size_t)H * kw_h * 4u;
    const size_t gu_pb = (size_t)n_gu * kw_h * 4u;
    const size_t dn_pb = (size_t)H * kw_i * 4u;

    for (int side = 0; side < 2; side++) {
        st->embed_w[side] = new_shared(emb_wb);
        st->embed_s[side] = new_shared(emb_sb);
        st->embed_z[side] = new_shared(emb_zb);
        st->norm_final[side] = new_shared(nw_b);
        st->logits[side] = new_shared(lg_b);
        if (!st->embed_w[side] || !st->embed_s[side] || !st->embed_z[side] ||
            !st->norm_final[side] || !st->logits[side]) {
            llm_bn_release(st);
            snprintf(message, message_size, "%s: cannot allocate model buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
    }

    const size_t hist_b =
        (st->pos_offset > 0u) ? (size_t)Hkv * st->pos_offset * D * 2u : 0u;
    for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
        llm_bn_layer_ours *lo = &st->layers_ours[l];
        llm_bn_layer_base *lb = &st->layers_base[l];
        lo->n1 = new_shared(nw_b);
        lo->n2 = new_shared(nw_b);
        lo->asub = new_shared(nw_b);
        lo->fsub = new_shared(fw_b);
        lo->qkv_pos = new_shared(qkv_pb);
        lo->qkv_neg = new_shared(qkv_pb);
        lo->o_pos = new_shared(o_pb);
        lo->o_neg = new_shared(o_pb);
        lo->gu_pos = new_shared(gu_pb);
        lo->gu_neg = new_shared(gu_pb);
        lo->dn_pos = new_shared(dn_pb);
        lo->dn_neg = new_shared(dn_pb);
        lo->k_cache = new_shared(kv_b);
        lo->v_cache = new_shared(kv_b);
        lo->qkv_wsum = malloc((size_t)n_qkv * sizeof(int32_t));
        lo->o_wsum = malloc((size_t)H * sizeof(int32_t));
        lo->gu_wsum = malloc((size_t)n_gu * sizeof(int32_t));
        lo->dn_wsum = malloc((size_t)H * sizeof(int32_t));

        lb->n1 = new_shared(nw_b);
        lb->n2 = new_shared(nw_b);
        lb->asub = new_shared(nw_b);
        lb->fsub = new_shared(fw_b);
        lb->f16_qkv = new_shared((size_t)H * n_qkv * 2u);
        lb->f16_o = new_shared((size_t)H * H * 2u);
        lb->f16_gu = new_shared((size_t)H * n_gu * 2u);
        lb->f16_dn = new_shared((size_t)inter * H * 2u);
        if (hist_b > 0u) {
            lb->k_hist = new_shared(hist_b);
            lb->v_hist = new_shared(hist_b);
        }
        if (!lo->n1 || !lo->n2 || !lo->asub || !lo->fsub || !lo->qkv_pos ||
            !lo->qkv_neg || !lo->o_pos || !lo->o_neg || !lo->gu_pos ||
            !lo->gu_neg || !lo->dn_pos || !lo->dn_neg || !lo->k_cache ||
            !lo->v_cache || !lo->qkv_wsum || !lo->o_wsum || !lo->gu_wsum ||
            !lo->dn_wsum || !lb->n1 || !lb->n2 || !lb->asub || !lb->fsub ||
            !lb->f16_qkv || !lb->f16_o || !lb->f16_gu || !lb->f16_dn ||
            (hist_b > 0u && (!lb->k_hist || !lb->v_hist))) {
            llm_bn_release(st);
            snprintf(message, message_size,
                     "%s: cannot allocate layer %u buffers", request->name, l);
            return BM_ERR_MEMORY;
        }
    }

    st->base_tok_i32 = new_shared((size_t)st->seq_q * sizeof(int32_t));
    st->base_cos32 = new_shared((size_t)st->seq_q * (D / 2u) * 4u);
    st->base_sin32 = new_shared((size_t)st->seq_q * (D / 2u) * 4u);
    st->base_argmax = new_shared(16u);
    st->base_ping[0] = new_shared((size_t)st->seq_q * H * 2u);
    st->base_ping[1] = new_shared((size_t)st->seq_q * H * 2u);
    st->base_k_new = new_shared((size_t)Hkv * st->seq_q * D * 2u);
    st->base_v_new = new_shared((size_t)Hkv * st->seq_q * D * 2u);
    if (!st->base_tok_i32 || !st->base_cos32 || !st->base_sin32 ||
        !st->base_argmax || !st->base_ping[0] || !st->base_ping[1] ||
        !st->base_k_new || !st->base_v_new) {
        llm_bn_release(st);
        return BM_ERR_MEMORY;
    }

    // Populate deterministic tied W4A16 embed/LM head + final norm
    fill_w4_fast(st->embed_w[VS_OURS].contents, st->embed_s[VS_OURS].contents,
                 st->embed_z[VS_OURS].contents, V, H, gs, 0.008f, tseed + 1u);
    fill_f16_fast(st->norm_final[VS_OURS].contents, H, tseed + 2u, 0.8f, 1.2f);
    memcpy(st->embed_w[VS_BASE].contents, st->embed_w[VS_OURS].contents,
           emb_wb);
    memcpy(st->embed_s[VS_BASE].contents, st->embed_s[VS_OURS].contents,
           emb_sb);
    memcpy(st->embed_z[VS_BASE].contents, st->embed_z[VS_OURS].contents,
           emb_zb);
    memcpy(st->norm_final[VS_BASE].contents, st->norm_final[VS_OURS].contents,
           nw_b);

    // Parallel per-layer ternary + FP16-transposed initialization across all 16L
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(LLM_BN_1B_LAYERS, dq, ^(size_t l_sz) {
      uint32_t l = (uint32_t)l_sz;
      uint64_t ls = tseed + 1000ull * (l + 1u);
      llm_bn_layer_ours *lo = &st->layers_ours[l];
      llm_bn_layer_base *lb = &st->layers_base[l];
      fill_f16_fast(lo->n1.contents, H, ls + 1u, 0.8f, 1.2f);
      fill_f16_fast(lo->n2.contents, H, ls + 2u, 0.8f, 1.2f);
      fill_f16_fast(lo->asub.contents, H, ls + 3u, 0.8f, 1.2f);
      fill_f16_fast(lo->fsub.contents, inter, ls + 4u, 0.8f, 1.2f);
      memcpy(lb->n1.contents, lo->n1.contents, nw_b);
      memcpy(lb->n2.contents, lo->n2.contents, nw_b);
      memcpy(lb->asub.contents, lo->asub.contents, nw_b);
      memcpy(lb->fsub.contents, lo->fsub.contents, fw_b);

      fill_ternary_and_f16_t(lo->qkv_pos.contents, lo->qkv_neg.contents,
                             lo->qkv_wsum, lb->f16_qkv.contents, n_qkv, H,
                             ls + 10u);
      fill_ternary_and_f16_t(lo->o_pos.contents, lo->o_neg.contents, lo->o_wsum,
                             lb->f16_o.contents, H, H, ls + 20u);
      fill_ternary_and_f16_t(lo->gu_pos.contents, lo->gu_neg.contents,
                             lo->gu_wsum, lb->f16_gu.contents, n_gu, H,
                             ls + 30u);
      fill_ternary_and_f16_t(lo->dn_pos.contents, lo->dn_neg.contents,
                             lo->dn_wsum, lb->f16_dn.contents, H, inter,
                             ls + 40u);

      fill_f16_fast(lo->k_cache.contents, kv_b / 2u, ls + 50u, -0.4f, 0.4f);
      fill_f16_fast(lo->v_cache.contents, kv_b / 2u, ls + 60u, -0.4f, 0.4f);
      if (st->pos_offset > 0u) {
          for (uint32_t h = 0u; h < Hkv; h++) {
              memcpy((uint16_t *)lb->k_hist.contents +
                         (size_t)h * st->pos_offset * D,
                     (const uint16_t *)lo->k_cache.contents +
                         (size_t)h * st->seq_kv * D,
                     (size_t)st->pos_offset * D * 2u);
              memcpy((uint16_t *)lb->v_hist.contents +
                         (size_t)h * st->pos_offset * D,
                     (const uint16_t *)lo->v_cache.contents +
                         (size_t)h * st->seq_kv * D,
                     (size_t)st->pos_offset * D * 2u);
          }
      }
    });

    int32_t *t32 = st->base_tok_i32.contents;
    for (uint32_t s = 0u; s < st->seq_q; s++) {
        t32[s] = (int32_t)st->tokens[s];
    }
    float *c32 = st->base_cos32.contents;
    float *s32 = st->base_sin32.contents;
    const uint32_t hd = D / 2u;
    for (uint32_t j = 0u; j < hd; j++) {
        double invf =
            pow((double)LLM_BN_1B_THETA, -2.0 * (double)j / (double)D);
        for (uint32_t s = 0u; s < st->seq_q; s++) {
            double ang = (double)(st->pos_offset + s) * invf;
            c32[(size_t)s * hd + j] = (float)cos(ang);
            s32[(size_t)s * hd + j] = (float)sin(ang);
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
                llm_bn_release(st);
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

    // Shared pure-double CPU reference across all 16 layers + 128k LM head
    llm_bn_ref_data ref;
    status = compute_ref_f64(st, &ref);
    if (status != BM_OK) {
        free(ref.logits_ref);
        llm_bn_release(st);
        snprintf(message, message_size, "%s: failed to compute CPU reference",
                 request->name);
        return status;
    }

    // Prepare ours bm_llm_bitnet engine
    status = bm_llm_bitnet_create((__bridge void *)llm_bn_device,
                                  (__bridge void *)llm_bn_queue, &st->desc,
                                  &st->llm, message, message_size);
    if (status == BM_OK) {
        status = bm_llm_bitnet_prepare(st->llm, st->seq_q, st->pos_offset,
                                       BM_LLM_AUTO, message, message_size);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        llm_bn_release(st);
        return status;
    }
    for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
        const llm_bn_layer_ours *lo = &st->layers_ours[l];
        st->ours_lw[l] = (bm_transformer_bitnet_weights){
            .norm_attn_w = (__bridge void *)lo->n1,
            .norm_ffn_w = (__bridge void *)lo->n2,
            .attn_sub_norm_w = (__bridge void *)lo->asub,
            .ffn_sub_norm_w = (__bridge void *)lo->fsub,
            .qkv_pos = (__bridge void *)lo->qkv_pos,
            .qkv_neg = (__bridge void *)lo->qkv_neg,
            .qkv_wsum = lo->qkv_wsum,
            .qkv_scale = st->sc_h,
            .o_pos = (__bridge void *)lo->o_pos,
            .o_neg = (__bridge void *)lo->o_neg,
            .o_wsum = lo->o_wsum,
            .o_scale = st->sc_h,
            .gate_up_pos = (__bridge void *)lo->gu_pos,
            .gate_up_neg = (__bridge void *)lo->gu_neg,
            .gate_up_wsum = lo->gu_wsum,
            .gate_up_scale = st->sc_h,
            .down_pos = (__bridge void *)lo->dn_pos,
            .down_neg = (__bridge void *)lo->dn_neg,
            .down_wsum = lo->dn_wsum,
            .down_scale = st->sc_i,
        };
        st->ours_k[l] = (__bridge void *)lo->k_cache;
        st->ours_v[l] = (__bridge void *)lo->v_cache;
    }
    st->ours_w = (bm_llm_bitnet_weights){
        .embed_w = (__bridge void *)st->embed_w[VS_OURS],
        .embed_s = (__bridge void *)st->embed_s[VS_OURS],
        .embed_z = (__bridge void *)st->embed_z[VS_OURS],
        .layers = st->ours_lw,
        .norm_final_w = (__bridge void *)st->norm_final[VS_OURS],
        .lm_head_w = (__bridge void *)st->embed_w[VS_OURS],
        .lm_head_s = (__bridge void *)st->embed_s[VS_OURS],
        .lm_head_z = (__bridge void *)st->embed_z[VS_OURS],
    };
    st->ours_kv = (bm_llm_bitnet_kv_cache){.k = st->ours_k, .v = st->ours_v};

    // Build and compile all 5 Apple 16-layer BitNet MPSGraph formulations
    build_apple_models(st);

    double cand_ns[LLM_BN_BASE_COUNT];
    double cand_gpu[LLM_BN_BASE_COUNT];
    for (int i = 0; i < LLM_BN_BASE_COUNT; i++) {
        cand_ns[i] = INFINITY;
        cand_gpu[i] = 0.0;
    }

    for (int ci = 0; ci < LLM_BN_BASE_COUNT; ci++) {
        memset(st->logits[VS_BASE].contents, 0, lg_b);
        status = run_base_once(st, (llm_bn_base_id)ci, 0, NULL);
        if (status != BM_OK) {
            continue;
        }
        int cpass = 0;
        char ctxt[sizeof pair->check[0]];
        check_side(st, &ref, VS_BASE, &cpass, ctxt, sizeof ctxt);
        if (cpass) {
            double wns = INFINITY, gns = 0.0;
            if (trial_base(st, (llm_bn_base_id)ci, 0, &wns, &gns) == BM_OK) {
                cand_ns[ci] = wns;
                cand_gpu[ci] = gns;
            }
        }
    }

    int best = 0;
    double best_ns = INFINITY;
    for (int ci = 0; ci < LLM_BN_BASE_COUNT; ci++) {
        if (cand_ns[ci] < best_ns) {
            best_ns = cand_ns[ci];
            best = ci;
        }
    }
    st->base_id = (llm_bn_base_id)best;
    st->base_gpu_ns = cand_gpu[best];
    if (isfinite(best_ns)) {
        free_unused_apple_models(st);
    }

    // Symmetric MTLSharedEvent spin-wait trial on winning Apple candidate
    double base_ev_ns = INFINITY;
    if (isfinite(best_ns)) {
        status = trial_base(st, st->base_id, 1, &base_ev_ns, NULL);
        if (status != BM_OK) {
            free(ref.logits_ref);
            llm_bn_release(st);
            snprintf(message, message_size, "%s: %s event trial failed: %s",
                     request->name, llm_bn_base_names[best],
                     bm_status_str(status));
            return status;
        }
    }
    st->base_use_event = (base_ev_ns < best_ns) ? 1 : 0;

    // Trial ours (waitUntilCompleted vs event-spin) and record GPU time
    double ours_wait_ns = INFINITY, ours_ev_ns = INFINITY;
    status = trial_ours(st, 1, &ours_wait_ns, &st->ours_gpu_ns);
    if (status == BM_OK) {
        status = trial_ours(st, 0, &ours_ev_ns, NULL);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        llm_bn_release(st);
        snprintf(message, message_size, "%s: ours trial failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }
    st->ours_gpu_use_wait = (ours_wait_ns < ours_ev_ns) ? 1 : 0;

    // Clean verification runs on both sides
    memset(st->logits[VS_OURS].contents, 0, lg_b);
    memset(st->logits[VS_BASE].contents, 0, lg_b);
    status = run_ours_once(st, st->ours_gpu_use_wait, NULL);
    if (status == BM_OK && isfinite(best_ns)) {
        status = run_base_once(st, st->base_id, st->base_use_event, NULL);
    } else if (!isfinite(best_ns)) {
        status = run_base_once(st, LLM_BN_BASE_FULL_L1, 0, NULL);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        llm_bn_release(st);
        snprintf(message, message_size, "%s: verification run failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    if (st->corrupt == VS_OURS) {
        ((uint16_t *)st->logits[VS_OURS].contents)[0] = 0x7e00u;
    } else if (st->corrupt == VS_BASE) {
        ((uint16_t *)st->logits[VS_BASE].contents)[0] = 0x7e00u;
    }

    check_side(st, &ref, VS_OURS, &pair->check_pass[VS_OURS],
               pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    check_side(st, &ref, VS_BASE, &pair->check_pass[VS_BASE],
               pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

    free(ref.logits_ref);

    // Format trials string with matching <best>.ev= key (fits in trials[192])
    pair->trials[0] = '\0';
    size_t pos_str = 0u;
    for (int ci = 0; ci < LLM_BN_BASE_COUNT; ci++) {
        int n_wr = 0;
        if (!isfinite(cand_ns[ci])) {
            n_wr = snprintf(pair->trials + pos_str,
                            sizeof pair->trials - pos_str, "%s%s=inf",
                            ci == 0 ? "" : " ", llm_bn_base_names[ci]);
        } else {
            n_wr = snprintf(pair->trials + pos_str,
                            sizeof pair->trials - pos_str, "%s%s=%.1f",
                            ci == 0 ? "" : " ", llm_bn_base_names[ci],
                            cand_ns[ci]);
        }
        if (n_wr < 0 || (size_t)n_wr >= sizeof pair->trials - pos_str) {
            break;
        }
        pos_str += (size_t)n_wr;
    }
    if (pos_str < sizeof pair->trials) {
        if (!isfinite(base_ev_ns)) {
            snprintf(pair->trials + pos_str, sizeof pair->trials - pos_str,
                     " %s.ev=inf", llm_bn_base_names[best]);
        } else {
            snprintf(pair->trials + pos_str, sizeof pair->trials - pos_str,
                     " %s.ev=%.1f", llm_bn_base_names[best], base_ev_ns);
        }
    }
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             llm_bn_base_names[best], st->base_use_event ? ".ev" : "");

    // Ideal DRAM traffic: 16L 2-bit ternary weights + norms + KV + 128k W4 head
    const double layer_w_bytes =
        (double)(2u * (qkv_pb + o_pb + gu_pb + dn_pb) + 3u * nw_b + fw_b);
    const double lm_bytes = (double)(emb_wb + emb_sb + emb_zb);
    const double kv_bytes = (double)LLM_BN_1B_LAYERS * 2.0 * (double)kv_b;
    pair->bytes = (double)LLM_BN_1B_LAYERS * layer_w_bytes + lm_bytes +
                  kv_bytes + (double)nw_b + (double)lg_b;

    const double layer_flops =
        2.0 * (double)st->seq_q *
            ((double)H * n_qkv + (double)H * H + 3.0 * (double)H * inter) +
        4.0 * (double)LLM_BN_1B_HQ * (double)st->seq_q * (double)st->seq_kv *
            (double)D * (st->seq_q > 1u ? 0.5 : 1.0);
    const double lm_flops = 2.0 * (double)V * (double)H;
    pair->flops = (double)LLM_BN_1B_LAYERS * layer_flops + lm_flops;

    pair->calls = 1u;
    pair->state = st;
    pair->sample = llm_bn_sample;
    pair->release = llm_bn_release;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Paged & Quantized (FP16 / Int8 / Q4) KV-Cache & Continuous-Batching 16L
// Llama-3.2 1B BitNet b1.58 W1.58A4 Benchmarks
// ---------------------------------------------------------------------------

#define LLM_BN_PAGED_BLOCK_SIZE 32u

typedef enum llm_bn_paged_kind {
    LLM_BN_PAGED_FP16 = 0,
    LLM_BN_PAGED_KV8 = 1,
    LLM_BN_PAGED_KV4 = 2,
    LLM_BN_PAGED_BATCH_KV4 = 3,
} llm_bn_paged_kind;

typedef enum llm_bn_pbase_id {
    LLM_BN_PBASE_FULL_L1 = 0,
    LLM_BN_PBASE_FULL_L0 = 1,
    LLM_BN_PBASE_FULL_EXEC = 2,
    LLM_BN_PBASE_STK_L1 = 3,
    LLM_BN_PBASE_STK_L0 = 4,
    LLM_BN_PBASE_STK_ALT = 5, // stk.gnd (FP16/Q4) or stk.dqg (Int8)
    LLM_BN_PBASE_COUNT = 6,
} llm_bn_pbase_id;

static const char *bn_pbase_name(llm_bn_paged_kind kind, llm_bn_pbase_id id)
{
    switch (id) {
    case LLM_BN_PBASE_FULL_L1:
        return "full.l1";
    case LLM_BN_PBASE_FULL_L0:
        return "full.l0";
    case LLM_BN_PBASE_FULL_EXEC:
        return "full.exec";
    case LLM_BN_PBASE_STK_L1:
        return "stk.l1";
    case LLM_BN_PBASE_STK_L0:
        return "stk.l0";
    case LLM_BN_PBASE_STK_ALT:
        return (kind == LLM_BN_PAGED_KV8) ? "stk.dqg" : "stk.gnd";
    default:
        return "?";
    }
}

typedef struct llm_bn_paged_layer_ours {
    id<MTLBuffer> n1;
    id<MTLBuffer> n2;
    id<MTLBuffer> asub;
    id<MTLBuffer> fsub;
    id<MTLBuffer> qkv_pos;
    id<MTLBuffer> qkv_neg;
    id<MTLBuffer> o_pos;
    id<MTLBuffer> o_neg;
    id<MTLBuffer> gu_pos;
    id<MTLBuffer> gu_neg;
    id<MTLBuffer> dn_pos;
    id<MTLBuffer> dn_neg;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
    id<MTLBuffer> k_scales;
    id<MTLBuffer> v_scales;
    id<MTLBuffer> k_zeros;
    id<MTLBuffer> v_zeros;
    int32_t *qkv_wsum;
    int32_t *o_wsum;
    int32_t *gu_wsum;
    int32_t *dn_wsum;
} llm_bn_paged_layer_ours;

typedef struct llm_bn_paged_layer_base {
    id<MTLBuffer> n1;
    id<MTLBuffer> n2;
    id<MTLBuffer> asub;
    id<MTLBuffer> fsub;
    id<MTLBuffer> f16_qkv;
    id<MTLBuffer> f16_o;
    id<MTLBuffer> f16_gu;
    id<MTLBuffer> f16_dn;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
    id<MTLBuffer> k_scales;
    id<MTLBuffer> v_scales;
    id<MTLBuffer> k_zeros;
    id<MTLBuffer> v_zeros;
} llm_bn_paged_layer_base;

typedef struct llm_bn_paged_vs_state {
    llm_bn_paged_kind kind;
    bm_llm_bitnet_desc desc;
    bm_transformer_bitnet_paged_kv_desc pdesc;
    bm_sdpa_paged_plan plan;
    uint32_t batch;
    uint32_t max_seq_kv;
    uint32_t padded_s;
    uint32_t n_qkv;
    uint32_t n_gu;
    float qmax;
    float sc_h;
    float sc_i;
    int corrupt;

    llm_bn_pbase_id base_id;
    int base_use_event;
    int ours_use_wait;
    double base_gpu_ns;
    double ours_gpu_ns;

    uint32_t *tokens;
    uint32_t *seq_lens;
    uint32_t *block_tables;
    uint32_t *argmax_ours;
    uint32_t *argmax_base;

    id<MTLBuffer> embed_w[2];
    id<MTLBuffer> embed_s[2];
    id<MTLBuffer> embed_z[2];
    id<MTLBuffer> norm_final[2];
    id<MTLBuffer> logits[2];

    llm_bn_paged_layer_ours layers_ours[LLM_BN_1B_LAYERS];
    llm_bn_paged_layer_base layers_base[LLM_BN_1B_LAYERS];

    // Ours paged engine handles
    bm_llm_bitnet *llm;
    bm_transformer_bitnet_weights ours_lw[LLM_BN_1B_LAYERS];
    void *ours_kc[LLM_BN_1B_LAYERS];
    void *ours_vc[LLM_BN_1B_LAYERS];
    void *ours_ks[LLM_BN_1B_LAYERS];
    void *ours_vs[LLM_BN_1B_LAYERS];
    void *ours_kz[LLM_BN_1B_LAYERS];
    void *ours_vz[LLM_BN_1B_LAYERS];
    id<MTLBuffer> ours_bt;
    id<MTLBuffer> ours_sl;
    bm_llm_bitnet_weights ours_w;
    bm_llm_bitnet_paged_kv_cache ours_kv;

    // Apple MPSGraph auxiliary buffers
    id<MTLBuffer> base_tok_i32;
    id<MTLBuffer> base_bt_i32;
    id<MTLBuffer> base_cos32;
    id<MTLBuffer> base_sin32;
    id<MTLBuffer> base_mask;
    id<MTLBuffer> base_argmax;
    id<MTLBuffer> base_ping[2];
    id<MTLBuffer> base_k_new;
    id<MTLBuffer> base_v_new;

    // Apple monolithic 16-layer graph (full.l1, full.l0, full.exec)
    MPSGraph *full_graph;
    NSDictionary *full_feeds;
    NSDictionary *full_ftypes;
    NSDictionary *full_results;
    NSArray<MPSGraphTensor *> *full_targets;
    MPSGraphExecutionDescriptor *exec_l0;
    MPSGraphExecutable *full_exec;
    NSArray<MPSGraphTensorData *> *full_exec_in;
    NSArray<MPSGraphTensorData *> *full_exec_out;

    // Apple single-CB stacked 16-layer executables:
    //   slot 0 = stk.l1, slot 1 = stk.l0, slot 2 = stk.gnd / stk.dqg
    MPSGraphExecutable *stk_emb;
    MPSGraphExecutable *stk_lay[3];
    MPSGraphExecutable *stk_head;
    NSArray<MPSGraphTensorData *> *stk_emb_in;
    NSArray<MPSGraphTensorData *> *stk_emb_out;
    NSArray<NSArray<MPSGraphTensorData *> *> *stk_lay_in[3];
    NSArray<NSArray<MPSGraphTensorData *> *> *stk_lay_out[3];
    NSArray<MPSGraphTensorData *> *stk_head_in;
    NSArray<MPSGraphTensorData *> *stk_head_out;
} llm_bn_paged_vs_state;

static void llm_bn_paged_release(void *ctx)
{
    @autoreleasepool {
        llm_bn_paged_vs_state *st = ctx;
        if (st == NULL) {
            return;
        }
        bm_llm_bitnet_free(st->llm);
        free(st->tokens);
        free(st->seq_lens);
        free(st->block_tables);
        free(st->argmax_ours);
        free(st->argmax_base);
        for (int side = 0; side < 2; side++) {
            st->embed_w[side] = nil;
            st->embed_s[side] = nil;
            st->embed_z[side] = nil;
            st->norm_final[side] = nil;
            st->logits[side] = nil;
        }
        for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
            llm_bn_paged_layer_ours *lo = &st->layers_ours[l];
            lo->n1 = nil;
            lo->n2 = nil;
            lo->asub = nil;
            lo->fsub = nil;
            lo->qkv_pos = nil;
            lo->qkv_neg = nil;
            lo->o_pos = nil;
            lo->o_neg = nil;
            lo->gu_pos = nil;
            lo->gu_neg = nil;
            lo->dn_pos = nil;
            lo->dn_neg = nil;
            lo->k_cache = nil;
            lo->v_cache = nil;
            lo->k_scales = nil;
            lo->v_scales = nil;
            lo->k_zeros = nil;
            lo->v_zeros = nil;
            free(lo->qkv_wsum);
            free(lo->o_wsum);
            free(lo->gu_wsum);
            free(lo->dn_wsum);

            llm_bn_paged_layer_base *lb = &st->layers_base[l];
            lb->n1 = nil;
            lb->n2 = nil;
            lb->asub = nil;
            lb->fsub = nil;
            lb->f16_qkv = nil;
            lb->f16_o = nil;
            lb->f16_gu = nil;
            lb->f16_dn = nil;
            lb->k_cache = nil;
            lb->v_cache = nil;
            lb->k_scales = nil;
            lb->v_scales = nil;
            lb->k_zeros = nil;
            lb->v_zeros = nil;
        }
        st->ours_bt = nil;
        st->ours_sl = nil;
        st->base_tok_i32 = nil;
        st->base_bt_i32 = nil;
        st->base_cos32 = nil;
        st->base_sin32 = nil;
        st->base_mask = nil;
        st->base_argmax = nil;
        st->base_ping[0] = nil;
        st->base_ping[1] = nil;
        st->base_k_new = nil;
        st->base_v_new = nil;
        st->full_graph = nil;
        st->full_feeds = nil;
        st->full_ftypes = nil;
        st->full_results = nil;
        st->full_targets = nil;
        st->exec_l0 = nil;
        st->full_exec = nil;
        st->full_exec_in = nil;
        st->full_exec_out = nil;
        st->stk_emb = nil;
        for (int s = 0; s < 3; s++) {
            st->stk_lay[s] = nil;
            st->stk_lay_in[s] = nil;
            st->stk_lay_out[s] = nil;
        }
        st->stk_head = nil;
        st->stk_emb_in = nil;
        st->stk_emb_out = nil;
        st->stk_head_in = nil;
        st->stk_head_out = nil;
        free(st);
    }
}

static void free_unused_paged_apple_models(llm_bn_paged_vs_state *st)
{
    @autoreleasepool {
        if (st->base_id != LLM_BN_PBASE_FULL_L1 &&
            st->base_id != LLM_BN_PBASE_FULL_L0) {
            st->full_graph = nil;
            st->full_feeds = nil;
            st->full_ftypes = nil;
            st->full_results = nil;
            st->full_targets = nil;
            st->exec_l0 = nil;
        }
        if (st->base_id != LLM_BN_PBASE_FULL_EXEC) {
            st->full_exec = nil;
            st->full_exec_in = nil;
            st->full_exec_out = nil;
        }
        if (st->base_id != LLM_BN_PBASE_STK_L1 &&
            st->base_id != LLM_BN_PBASE_STK_L0 &&
            st->base_id != LLM_BN_PBASE_STK_ALT) {
            st->stk_emb = nil;
            st->stk_head = nil;
            st->stk_emb_in = nil;
            st->stk_emb_out = nil;
            st->stk_head_in = nil;
            st->stk_head_out = nil;
            for (int s = 0; s < 3; s++) {
                st->stk_lay[s] = nil;
                st->stk_lay_in[s] = nil;
                st->stk_lay_out[s] = nil;
            }
        } else {
            int keep = (st->base_id == LLM_BN_PBASE_STK_L1)
                           ? 0
                           : ((st->base_id == LLM_BN_PBASE_STK_L0) ? 1 : 2);
            for (int s = 0; s < 3; s++) {
                if (s != keep) {
                    st->stk_lay[s] = nil;
                    st->stk_lay_in[s] = nil;
                    st->stk_lay_out[s] = nil;
                }
            }
        }
    }
}

static bm_status run_paged_ours_once(llm_bn_paged_vs_state *st, int force_wait,
                                     double *gpu_ns_out)
{
    double gns = 0.0;
    double *gp = (force_wait || gpu_ns_out != NULL) ? &gns : NULL;
    bm_status status = bm_llm_bitnet_paged_forward(
        st->llm, &st->ours_w, &st->ours_kv, st->tokens, &st->pdesc, 1,
        (__bridge void *)st->logits[VS_OURS], st->argmax_ours, gp);
    if (status == BM_OK && gpu_ns_out != NULL) {
        *gpu_ns_out = gns;
    }
    return status;
}

static bm_status run_paged_base_once(llm_bn_paged_vs_state *st,
                                     llm_bn_pbase_id cand, int use_event,
                                     double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [llm_bn_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        if (cand == LLM_BN_PBASE_FULL_L1 || cand == LLM_BN_PBASE_FULL_L0) {
            if (st->full_graph == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->full_graph
                encodeToCommandBuffer:mcb
                                feeds:st->full_feeds
                     targetOperations:nil
                    resultsDictionary:st->full_results
                  executionDescriptor:(cand == LLM_BN_PBASE_FULL_L0)
                                          ? st->exec_l0
                                          : nil];
        } else if (cand == LLM_BN_PBASE_FULL_EXEC) {
            if (st->full_exec == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->full_exec encodeToCommandBuffer:mcb
                                     inputsArray:st->full_exec_in
                                    resultsArray:st->full_exec_out
                             executionDescriptor:nil];
        } else {
            int slot = (cand == LLM_BN_PBASE_STK_L1)
                           ? 0
                           : ((cand == LLM_BN_PBASE_STK_L0) ? 1 : 2);
            if (st->stk_emb == nil || st->stk_lay[slot] == nil ||
                st->stk_head == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->stk_emb encodeToCommandBuffer:mcb
                                   inputsArray:st->stk_emb_in
                                  resultsArray:st->stk_emb_out
                           executionDescriptor:nil];
            for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
                [st->stk_lay[slot]
                    encodeToCommandBuffer:mcb
                              inputsArray:st->stk_lay_in[slot][l]
                             resultsArray:st->stk_lay_out[slot][l]
                      executionDescriptor:nil];
            }
            [st->stk_head encodeToCommandBuffer:mcb
                                    inputsArray:st->stk_head_in
                                   resultsArray:st->stk_head_out
                            executionDescriptor:nil];
        }
        if (use_event && gpu_ns_out == NULL) {
            uint64_t val = ++llm_bn_signals;
            [mcb encodeSignalEvent:llm_bn_event value:val];
            [mcb commit];
            bm_status ws = wait_event_spin(mcb, val);
            if (ws != BM_OK) {
                return ws;
            }
        } else {
            [mcb commit];
            [mcb waitUntilCompleted];
            if (mcb.status != MTLCommandBufferStatusCompleted) {
                return BM_ERR_GPU;
            }
            if (gpu_ns_out != NULL) {
                *gpu_ns_out = combine_gpu_span(raw, mcb);
            }
        }
        const int32_t *ap = (const int32_t *)st->base_argmax.contents;
        for (uint32_t b = 0u; b < st->batch; b++) {
            st->argmax_base[b] = (uint32_t)ap[b];
        }
        return BM_OK;
    }
}

static bm_status llm_bn_paged_sample(void *ctx, int side, uint32_t calls,
                                     uint64_t *ns)
{
    llm_bn_paged_vs_state *st = ctx;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status status =
            (side == VS_OURS)
                ? run_paged_ours_once(st, st->ours_use_wait, NULL)
                : run_paged_base_once(st, st->base_id, st->base_use_event, NULL);
        if (status != BM_OK) {
            return status;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

typedef struct llm_bn_paged_ref_data {
    double *logits_ref; // [batch, V]
    uint32_t *ref_argmax;
} llm_bn_paged_ref_data;

static bm_status compute_paged_ref_f64(const llm_bn_paged_vs_state *st,
                                       llm_bn_paged_ref_data *ref)
{
    memset(ref, 0, sizeof *ref);
    const uint32_t B = st->batch;
    const uint32_t H = LLM_BN_1B_H;
    const uint32_t inter = LLM_BN_1B_INTER;
    const uint32_t Hq = LLM_BN_1B_HQ;
    const uint32_t Hkv = LLM_BN_1B_HKV;
    const uint32_t D = LLM_BN_1B_D;
    const uint32_t hd = D / 2u;
    const uint32_t gs = LLM_BN_1B_GS;
    const uint32_t V = LLM_BN_1B_VOCAB;
    const uint32_t BS = st->pdesc.block_size;
    const uint32_t NB = st->pdesc.num_blocks;
    const uint32_t MB = st->pdesc.max_blocks_per_seq;
    const uint32_t ng_h = H / gs;
    const uint32_t chunk = 1024u;
    const double qmax = (double)st->qmax;
    const size_t pool_elems = (size_t)NB * Hkv * BS * D;

    ref->logits_ref = malloc((size_t)B * V * sizeof(double));
    ref->ref_argmax = malloc((size_t)B * sizeof(uint32_t));
    double *h_cur = malloc((size_t)B * H * sizeof(double));
    double *h_nxt = malloc((size_t)B * H * sizeof(double));
    double *h1 = malloc((size_t)B * H * sizeof(double));
    double *aq = malloc((size_t)B * inter * sizeof(double));
    double *rsc = malloc((size_t)B * sizeof(double));
    double *qkv = malloc((size_t)B * st->n_qkv * sizeof(double));
    double *attn = malloc((size_t)B * H * sizeof(double));
    double *attn_n = malloc((size_t)B * H * sizeof(double));
    double *o_out = malloc((size_t)B * H * sizeof(double));
    double *res_mid = malloc((size_t)B * H * sizeof(double));
    double *gu = malloc((size_t)B * st->n_gu * sizeof(double));
    double *ffn = malloc((size_t)B * inter * sizeof(double));
    double *ffn_n = malloc((size_t)B * inter * sizeof(double));
    double *dn_out = malloc((size_t)B * H * sizeof(double));
    double *wbuf = malloc((size_t)chunk * inter * sizeof(double));
    double *cos_tbl = malloc((size_t)B * hd * sizeof(double));
    double *sin_tbl = malloc((size_t)B * hd * sizeof(double));
    uint16_t *deq_k = malloc(pool_elems * 2u);
    uint16_t *deq_v = malloc(pool_elems * 2u);
    if (!ref->logits_ref || !ref->ref_argmax || !h_cur || !h_nxt || !h1 ||
        !aq || !rsc || !qkv || !attn || !attn_n || !o_out || !res_mid || !gu ||
        !ffn || !ffn_n || !dn_out || !wbuf || !cos_tbl || !sin_tbl || !deq_k ||
        !deq_v) {
        free(h_cur);
        free(h_nxt);
        free(h1);
        free(aq);
        free(rsc);
        free(qkv);
        free(attn);
        free(attn_n);
        free(o_out);
        free(res_mid);
        free(gu);
        free(ffn);
        free(ffn_n);
        free(dn_out);
        free(wbuf);
        free(cos_tbl);
        free(sin_tbl);
        free(deq_k);
        free(deq_v);
        return BM_ERR_MEMORY;
    }

    // Per-sequence RoPE cos/sin at position seq_lens[b] - 1
    for (uint32_t j = 0u; j < hd; j++) {
        double invf = pow((double)LLM_BN_1B_THETA, -2.0 * (double)j / D);
        for (uint32_t b = 0u; b < B; b++) {
            double ang = (double)(st->seq_lens[b] - 1u) * invf;
            cos_tbl[(size_t)b * hd + j] = cos(ang);
            sin_tbl[(size_t)b * hd + j] = sin(ang);
        }
    }

    // 1. Tied W4A16 embedding lookup for all B active tokens
    const uint8_t *ew = st->embed_w[VS_OURS].contents;
    const uint16_t *es = st->embed_s[VS_OURS].contents;
    const uint8_t *ez = st->embed_z[VS_OURS].contents;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t tok = st->tokens[b];
        const uint8_t *wr = ew + (size_t)tok * (H / 2u);
        const uint16_t *sr = es + (size_t)tok * ng_h;
        double *dst = h_cur + (size_t)b * H;
        for (uint32_t g = 0u; g < ng_h; g++) {
            _Float16 s16;
            memcpy(&s16, &sr[g], 2);
            size_t zi = (size_t)tok * ng_h + g;
            int zp = (zi & 1u) ? ((ez[zi >> 1] >> 4) & 0xFu)
                               : (ez[zi >> 1] & 0xFu);
            uint32_t k0 = g * gs;
            for (uint32_t j = 0u; j < gs; j += 2u) {
                uint8_t byte = wr[(k0 + j) >> 1];
                dst[k0 + j] = (double)(s16 * (_Float16)((int)(byte & 0xFu) - zp));
                dst[k0 + j + 1u] =
                    (double)(s16 * (_Float16)((int)((byte >> 4) & 0xFu) - zp));
            }
        }
    }

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const double attn_scale = 1.0 / sqrt((double)D);
    const uint32_t g_ratio = Hq / Hkv;

    // 2. All 16 BitNet SubLN layers
    for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
        const llm_bn_paged_layer_ours *lo = &st->layers_ours[l];
        ref_rmsnorm_f64(h_cur, lo->n1.contents, h1, B, H, LLM_BN_1B_EPS);
        ref_quant_f64(h1, B, H, qmax, aq, rsc);
        ternary_matmul_f64_fast(aq, rsc, B, st->n_qkv, H, lo->qkv_pos.contents,
                                lo->qkv_neg.contents, st->sc_h, qkv, wbuf,
                                chunk);

        // Dequantize this layer's pre-append paged KV pool once
        if (st->pdesc.kv_format == BM_SDPA_KV_NATIVE) {
            memcpy(deq_k, lo->k_cache.contents, pool_elems * 2u);
            memcpy(deq_v, lo->v_cache.contents, pool_elems * 2u);
        } else if (st->pdesc.kv_format == BM_SDPA_KV_I8) {
            bm_sdpa_dequantize_kv_i8(
                NB, Hkv, BS, D, st->pdesc.kv_group_size, st->pdesc.kv_has_zeros,
                lo->k_cache.contents, lo->k_scales.contents,
                st->pdesc.kv_has_zeros ? lo->k_zeros.contents : NULL, deq_k);
            bm_sdpa_dequantize_kv_i8(
                NB, Hkv, BS, D, st->pdesc.kv_group_size, st->pdesc.kv_has_zeros,
                lo->v_cache.contents, lo->v_scales.contents,
                st->pdesc.kv_has_zeros ? lo->v_zeros.contents : NULL, deq_v);
        } else {
            bm_sdpa_dequantize_kv_q4(
                NB, Hkv, BS, D, st->pdesc.kv_group_size, st->pdesc.kv_has_zeros,
                lo->k_cache.contents, lo->k_scales.contents,
                st->pdesc.kv_has_zeros ? lo->k_zeros.contents : NULL, deq_k);
            bm_sdpa_dequantize_kv_q4(
                NB, Hkv, BS, D, st->pdesc.kv_group_size, st->pdesc.kv_has_zeros,
                lo->v_cache.contents, lo->v_scales.contents,
                st->pdesc.kv_has_zeros ? lo->v_zeros.contents : NULL, deq_v);
        }

        // Parallel paged GQA decode attention over all B * Hq heads
        dispatch_apply((size_t)B * Hq, dq, ^(size_t bh) {
          const uint32_t b = (uint32_t)(bh / Hq);
          const uint32_t h = (uint32_t)(bh - (size_t)b * Hq);
          const uint32_t kh = h / g_ratio;
          const uint32_t slen = st->seq_lens[b];
          const uint32_t prev = slen - 1u;
          const uint32_t *bt_row = st->block_tables + (size_t)b * MB;
          const double *cv = cos_tbl + (size_t)b * hd;
          const double *sv = sin_tbl + (size_t)b * hd;

          double qr[LLM_BN_1B_D], kr_live[LLM_BN_1B_D], vr_live[LLM_BN_1B_D];
          const double *qsrc = qkv + (size_t)b * st->n_qkv + (size_t)h * D;
          const double *ksrc =
              qkv + (size_t)b * st->n_qkv + (size_t)(Hq + kh) * D;
          const double *vsrc =
              qkv + (size_t)b * st->n_qkv + (size_t)(Hq + Hkv + kh) * D;
          for (uint32_t j = 0u; j < hd; j++) {
              qr[j] = qsrc[j] * cv[j] - qsrc[j + hd] * sv[j];
              qr[j + hd] = qsrc[j + hd] * cv[j] + qsrc[j] * sv[j];
              kr_live[j] = ksrc[j] * cv[j] - ksrc[j + hd] * sv[j];
              kr_live[j + hd] = ksrc[j + hd] * cv[j] + ksrc[j] * sv[j];
          }
          for (uint32_t c = 0u; c < D; c++) {
              vr_live[c] = vsrc[c];
          }

          double acc[LLM_BN_1B_D];
          for (uint32_t c = 0u; c < D; c++) {
              acc[c] = 0.0;
          }
          double m_run = -INFINITY;
          double l_run = 0.0;
          for (uint32_t j = 0u; j < prev; j++) {
              uint32_t pb = bt_row[j / BS];
              uint32_t slot = j % BS;
              size_t off = (((size_t)pb * Hkv + kh) * BS + slot) * D;
              const uint16_t *kp = deq_k + off;
              const uint16_t *vp = deq_v + off;
              double dot = 0.0;
              for (uint32_t c = 0u; c < D; c++) {
                  dot += qr[c] * (double)f16_to_f32(kp[c]);
              }
              double s = dot * attn_scale;
              double mn = s > m_run ? s : m_run;
              double alpha = (l_run > 0.0) ? exp(m_run - mn) : 0.0;
              double p = exp(s - mn);
              l_run = l_run * alpha + p;
              for (uint32_t c = 0u; c < D; c++) {
                  acc[c] = acc[c] * alpha + p * (double)f16_to_f32(vp[c]);
              }
              m_run = mn;
          }
          {
              double dot = 0.0;
              for (uint32_t c = 0u; c < D; c++) {
                  dot += qr[c] * kr_live[c];
              }
              double s = dot * attn_scale;
              double mn = s > m_run ? s : m_run;
              double alpha = (l_run > 0.0) ? exp(m_run - mn) : 0.0;
              double p = exp(s - mn);
              l_run = l_run * alpha + p;
              for (uint32_t c = 0u; c < D; c++) {
                  acc[c] = acc[c] * alpha + p * vr_live[c];
              }
          }
          double inv_l = 1.0 / l_run;
          double *ao = attn + (size_t)b * H + (size_t)h * D;
          for (uint32_t c = 0u; c < D; c++) {
              ao[c] = acc[c] * inv_l;
          }
        });

        ref_rmsnorm_f64(attn, lo->asub.contents, attn_n, B, H, LLM_BN_1B_EPS);
        ref_quant_f64(attn_n, B, H, qmax, aq, rsc);
        ternary_matmul_f64_fast(aq, rsc, B, H, H, lo->o_pos.contents,
                                lo->o_neg.contents, st->sc_h, o_out, wbuf,
                                chunk);
        for (size_t i = 0u; i < (size_t)B * H; i++) {
            res_mid[i] = h_cur[i] + o_out[i];
        }
        ref_rmsnorm_f64(res_mid, lo->n2.contents, h1, B, H, LLM_BN_1B_EPS);
        ref_quant_f64(h1, B, H, qmax, aq, rsc);
        ternary_matmul_f64_fast(aq, rsc, B, st->n_gu, H, lo->gu_pos.contents,
                                lo->gu_neg.contents, st->sc_h, gu, wbuf, chunk);
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t j = 0u; j < inter; j++) {
                double gv = gu[(size_t)b * st->n_gu + j];
                double uv = gu[(size_t)b * st->n_gu + inter + j];
                ffn[(size_t)b * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
            }
        }
        ref_rmsnorm_f64(ffn, lo->fsub.contents, ffn_n, B, inter, LLM_BN_1B_EPS);
        ref_quant_f64(ffn_n, B, inter, qmax, aq, rsc);
        ternary_matmul_f64_fast(aq, rsc, B, H, inter, lo->dn_pos.contents,
                                lo->dn_neg.contents, st->sc_i, dn_out, wbuf,
                                chunk);
        for (size_t i = 0u; i < (size_t)B * H; i++) {
            h_nxt[i] = res_mid[i] + dn_out[i];
        }
        double *tmp = h_cur;
        h_cur = h_nxt;
        h_nxt = tmp;
    }

    // 3 & 4. Final RMSNorm + 128k W4A16 LM head for all B sequences
    ref_rmsnorm_f64(h_cur, st->norm_final[VS_OURS].contents, h1, B, H,
                    LLM_BN_1B_EPS);
    w4_matmul_f64_fast(h1, B, V, H, gs, st->embed_w[VS_OURS].contents,
                       st->embed_s[VS_OURS].contents,
                       st->embed_z[VS_OURS].contents, ref->logits_ref, wbuf,
                       chunk);
    for (uint32_t b = 0u; b < B; b++) {
        const double *row = ref->logits_ref + (size_t)b * V;
        double bv = -INFINITY;
        uint32_t bi = 0u;
        for (uint32_t j = 0u; j < V; j++) {
            if (row[j] > bv) {
                bv = row[j];
                bi = j;
            }
        }
        ref->ref_argmax[b] = bi;
    }

    free(h_cur);
    free(h_nxt);
    free(h1);
    free(aq);
    free(rsc);
    free(qkv);
    free(attn);
    free(attn_n);
    free(o_out);
    free(res_mid);
    free(gu);
    free(ffn);
    free(ffn_n);
    free(dn_out);
    free(wbuf);
    free(cos_tbl);
    free(sin_tbl);
    free(deq_k);
    free(deq_v);
    return BM_OK;
}

static void check_paged_side(const llm_bn_paged_vs_state *st,
                             const llm_bn_paged_ref_data *ref, int side,
                             int *pass_out, char *text, size_t size)
{
    const uint32_t B = st->batch;
    const uint32_t V = LLM_BN_1B_VOCAB;
    const uint16_t *lp = (const uint16_t *)st->logits[side].contents;
    const uint32_t *got_args =
        (side == VS_OURS) ? st->argmax_ours : st->argmax_base;
    const double atol = LLM_BN_LOGIT_ATOL_A4;
    const double rtol = LLM_BN_LOGIT_RTOL_A4;
    const double mae_tol = LLM_BN_LOGIT_MAE_A4;

    uint64_t failed = 0u;
    double max_err = 0.0;
    double sum_err = 0.0;
    for (uint32_t b = 0u; b < B; b++) {
        const uint16_t *lrow = lp + (size_t)b * V;
        const double *rrow = ref->logits_ref + (size_t)b * V;
        float best_v = -INFINITY;
        uint32_t cpu_arg = 0u;
        for (uint32_t j = 0u; j < V; j++) {
            float gv = f16_to_f32(lrow[j]);
            double err = fabs((double)gv - rrow[j]);
            double tol = atol + rtol * fabs(rrow[j]);
            if (!isfinite(gv) || !isfinite(rrow[j]) || !isfinite(err) ||
                err > tol) {
                failed++;
            }
            if (isfinite(err)) {
                sum_err += err;
                if (err >= max_err) {
                    max_err = err;
                }
            }
            if (isfinite(gv) && (j == 0u || gv > best_v)) {
                best_v = gv;
                cpu_arg = j;
            }
        }
        uint32_t ga = got_args[b];
        int exact_gpu = (ga == cpu_arg && ga < V);
        double ref_best = rrow[ref->ref_argmax[b]];
        double ref_got = (ga < V) ? rrow[ga] : -INFINITY;
        double arg_tol = 2.0 * (atol + rtol * fabs(ref_best));
        if (!exact_gpu || (ref_best - ref_got > arg_tol)) {
            failed++;
        }
    }
    const double mae = sum_err / ((double)B * (double)V);
    if (mae > mae_tol) {
        failed++;
    }
    *pass_out = (failed == 0u);
    double gns = (side == VS_BASE) ? st->base_gpu_ns : st->ours_gpu_ns;
    snprintf(text, size,
             "b=%u v=%u failed=%llu max_err=%.3g mae=%.3g arg0=%u/%u "
             "gpu_ns=%.1f",
             B, V, (unsigned long long)failed, max_err, mae, got_args[0],
             ref->ref_argmax[0], gns);
}

static MPSGraphTensor *mps_bitnet_paged_layer_ops(
    MPSGraph *g, MPSGraphTensor *tx, MPSGraphTensor *tn1, MPSGraphTensor *tn2,
    MPSGraphTensor *tas, MPSGraphTensor *tfs, MPSGraphTensor *tcos,
    MPSGraphTensor *tsin, MPSGraphTensor *tbt, MPSGraphTensor *tmask,
    MPSGraphTensor *twqkv, MPSGraphTensor *tkq, MPSGraphTensor *tvq,
    MPSGraphTensor *tks, MPSGraphTensor *tvs, MPSGraphTensor *tkz,
    MPSGraphTensor *tvz, MPSGraphTensor *two, MPSGraphTensor *twgu,
    MPSGraphTensor *twdn, const bm_transformer_bitnet_paged_kv_desc *p,
    uint32_t single_prev_len, int use_gnd, int i8_gather_first, float qmax,
    float sc_h, float sc_i, MPSGraphTensor *__autoreleasing *kr_out,
    MPSGraphTensor *__autoreleasing *v4_out)
{
    const uint32_t B = p->batch;
    const uint32_t H = LLM_BN_1B_H;
    const uint32_t inter = LLM_BN_1B_INTER;
    const uint32_t Hq = LLM_BN_1B_HQ;
    const uint32_t Hkv = LLM_BN_1B_HKV;
    const uint32_t D = LLM_BN_1B_D;
    const uint32_t kv_dim = Hkv * D;
    const uint32_t BS = p->block_size;
    const uint32_t NB = p->num_blocks;
    const uint32_t MB = p->max_blocks_per_seq;
    const uint32_t padded_s = MB * BS;
    const uint32_t ng_kv =
        (p->kv_format == BM_SDPA_KV_NATIVE) ? 0u : (D / p->kv_group_size);

    MPSGraphTensor *xf = [g castTensor:tx toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *h1 = mps_rmsnorm(
        g, xf, [g castTensor:tn1 toType:MPSDataTypeFloat32 name:nil],
        LLM_BN_1B_EPS);
    MPSGraphTensor *qkv = mps_quant_proj_f16(g, h1, twqkv, qmax, sc_h);

    MPSGraphTensor *q4 = [g
        reshapeTensor:[g sliceTensor:qkv dimension:1 start:0 length:H name:nil]
            withShape:@[ @(B), @(Hq), @1, @(D) ]
                 name:nil];
    MPSGraphTensor *k4 = [g
        reshapeTensor:[g sliceTensor:qkv
                           dimension:1
                               start:H
                              length:kv_dim
                                name:nil]
            withShape:@[ @(B), @(Hkv), @1, @(D) ]
                 name:nil];
    MPSGraphTensor *v4 = [g
        castTensor:[g reshapeTensor:[g sliceTensor:qkv
                                         dimension:1
                                             start:H + kv_dim
                                            length:kv_dim
                                              name:nil]
                          withShape:@[ @(B), @(Hkv), @1, @(D) ]
                               name:nil]
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *qr = mps_rope_half_f32(g, q4, tcos, tsin, D / 2u);
    MPSGraphTensor *kr = mps_rope_half_f32(g, k4, tcos, tsin, D / 2u);
    if (kr_out != NULL) {
        *kr_out = kr;
    }
    if (v4_out != NULL) {
        *v4_out = v4;
    }

    MPSGraphTensor *kh = nil, *vh = nil;
    NSArray<NSNumber *> *k5_sh = @[ @(B), @(MB), @(Hkv), @(BS), @(D) ];
    NSArray<NSNumber *> *flat_sh = @[ @(B), @(Hkv), @(padded_s), @(D) ];

    if (p->kv_format == BM_SDPA_KV_I8 && i8_gather_first) {
        NSArray<NSNumber *> *k2_sh = @[ @(NB), @(Hkv * BS * D) ];
        NSArray<NSNumber *> *s2_sh = @[ @(NB), @(Hkv * BS * ng_kv) ];
        NSArray<NSNumber *> *q4_sh = @[ @(B * MB), @(Hkv), @(BS), @(D) ];
        NSArray<NSNumber *> *s4_sh = @[ @(B * MB), @(Hkv), @(BS), @(ng_kv) ];
        MPSGraphTensor *kgq = [g
            reshapeTensor:[g gatherWithUpdatesTensor:[g reshapeTensor:tkq
                                                            withShape:k2_sh
                                                                 name:nil]
                                       indicesTensor:tbt
                                                axis:0
                                     batchDimensions:0
                                                name:nil]
                withShape:q4_sh
                     name:nil];
        MPSGraphTensor *vgq = [g
            reshapeTensor:[g gatherWithUpdatesTensor:[g reshapeTensor:tvq
                                                            withShape:k2_sh
                                                                 name:nil]
                                       indicesTensor:tbt
                                                axis:0
                                     batchDimensions:0
                                                name:nil]
                withShape:q4_sh
                     name:nil];
        MPSGraphTensor *kgs = [g
            reshapeTensor:[g gatherWithUpdatesTensor:[g reshapeTensor:tks
                                                            withShape:s2_sh
                                                                 name:nil]
                                       indicesTensor:tbt
                                                axis:0
                                     batchDimensions:0
                                                name:nil]
                withShape:s4_sh
                     name:nil];
        MPSGraphTensor *vgs = [g
            reshapeTensor:[g gatherWithUpdatesTensor:[g reshapeTensor:tvs
                                                            withShape:s2_sh
                                                                 name:nil]
                                       indicesTensor:tbt
                                                axis:0
                                     batchDimensions:0
                                                name:nil]
                withShape:s4_sh
                     name:nil];
        MPSGraphTensor *kdq = [g dequantizeTensor:kgq
                                      scaleTensor:kgs
                                         dataType:MPSDataTypeFloat16
                                             name:nil];
        MPSGraphTensor *vdq = [g dequantizeTensor:vgq
                                      scaleTensor:vgs
                                         dataType:MPSDataTypeFloat16
                                             name:nil];
        kh = [g reshapeTensor:[g transposeTensor:[g reshapeTensor:kdq
                                                        withShape:k5_sh
                                                             name:nil]
                                       dimension:1
                                   withDimension:2
                                            name:nil]
                    withShape:flat_sh
                         name:nil];
        vh = [g reshapeTensor:[g transposeTensor:[g reshapeTensor:vdq
                                                        withShape:k5_sh
                                                             name:nil]
                                       dimension:1
                                   withDimension:2
                                            name:nil]
                    withShape:flat_sh
                         name:nil];
    } else {
        MPSGraphTensor *kd = tkq, *vd = tvq;
        if (p->kv_format != BM_SDPA_KV_NATIVE) {
            if (p->kv_has_zeros) {
                kd = [g dequantizeTensor:tkq
                             scaleTensor:tks
                         zeroPointTensor:tkz
                                dataType:MPSDataTypeFloat16
                                    name:nil];
                vd = [g dequantizeTensor:tvq
                             scaleTensor:tvs
                         zeroPointTensor:tvz
                                dataType:MPSDataTypeFloat16
                                    name:nil];
            } else {
                kd = [g dequantizeTensor:tkq
                             scaleTensor:tks
                                dataType:MPSDataTypeFloat16
                                    name:nil];
                vd = [g dequantizeTensor:tvq
                             scaleTensor:tvs
                                dataType:MPSDataTypeFloat16
                                    name:nil];
            }
        }
        MPSGraphTensor *kg = nil, *vg = nil;
        if (use_gnd) {
            kg = [g gatherNDWithUpdatesTensor:kd
                                indicesTensor:tbt
                              batchDimensions:0
                                         name:nil];
            vg = [g gatherNDWithUpdatesTensor:vd
                                indicesTensor:tbt
                              batchDimensions:0
                                         name:nil];
        } else {
            NSArray<NSNumber *> *k2_sh = @[ @(NB), @(Hkv * BS * D) ];
            kg = [g
                reshapeTensor:[g gatherWithUpdatesTensor:[g reshapeTensor:kd
                                                                withShape:k2_sh
                                                                     name:nil]
                                           indicesTensor:tbt
                                                    axis:0
                                         batchDimensions:0
                                                    name:nil]
                    withShape:k5_sh
                         name:nil];
            vg = [g
                reshapeTensor:[g gatherWithUpdatesTensor:[g reshapeTensor:vd
                                                                withShape:k2_sh
                                                                     name:nil]
                                           indicesTensor:tbt
                                                    axis:0
                                         batchDimensions:0
                                                    name:nil]
                    withShape:k5_sh
                         name:nil];
        }
        kh = [g reshapeTensor:[g transposeTensor:kg
                                       dimension:1
                                   withDimension:2
                                            name:nil]
                    withShape:flat_sh
                         name:nil];
        vh = [g reshapeTensor:[g transposeTensor:vg
                                       dimension:1
                                   withDimension:2
                                            name:nil]
                    withShape:flat_sh
                         name:nil];
    }

    MPSGraphTensor *ka = nil, *va = nil;
    if (B == 1u && tmask == nil) {
        if (single_prev_len > 0u) {
            MPSGraphTensor *kp = [g sliceTensor:kh
                                      dimension:2
                                          start:0
                                         length:single_prev_len
                                           name:nil];
            MPSGraphTensor *vp = [g sliceTensor:vh
                                      dimension:2
                                          start:0
                                         length:single_prev_len
                                           name:nil];
            ka = [g concatTensors:@[ kp, kr ] dimension:2 name:nil];
            va = [g concatTensors:@[ vp, v4 ] dimension:2 name:nil];
        } else {
            ka = kr;
            va = v4;
        }
    } else {
        ka = [g concatTensors:@[ kh, kr ] dimension:2 name:nil];
        va = [g concatTensors:@[ vh, v4 ] dimension:2 name:nil];
    }

    MPSGraphTensor *att4 =
        [g scaledDotProductAttentionWithQueryTensor:qr
                                          keyTensor:ka
                                        valueTensor:va
                                         maskTensor:tmask
                                              scale:1.0f / sqrtf((float)D)
                                               name:nil];
    MPSGraphTensor *att_f = [g
        castTensor:[g reshapeTensor:att4 withShape:@[ @(B), @(H) ] name:nil]
            toType:MPSDataTypeFloat32
              name:nil];
    att_f = mps_rmsnorm(
        g, att_f, [g castTensor:tas toType:MPSDataTypeFloat32 name:nil],
        LLM_BN_1B_EPS);
    MPSGraphTensor *o_f = mps_quant_proj_f16(g, att_f, two, qmax, sc_h);
    MPSGraphTensor *res_f =
        [g additionWithPrimaryTensor:xf secondaryTensor:o_f name:nil];

    MPSGraphTensor *h2 = mps_rmsnorm(
        g, res_f, [g castTensor:tn2 toType:MPSDataTypeFloat32 name:nil],
        LLM_BN_1B_EPS);
    MPSGraphTensor *gu_f = mps_quant_proj_f16(g, h2, twgu, qmax, sc_h);
    MPSGraphTensor *gt =
        [g sliceTensor:gu_f dimension:1 start:0 length:inter name:nil];
    MPSGraphTensor *ut =
        [g sliceTensor:gu_f dimension:1 start:inter length:inter name:nil];
    MPSGraphTensor *ffn_f = [g
        multiplicationWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:gt
                               secondaryTensor:[g sigmoidWithTensor:gt
                                                               name:nil]
                                          name:nil]
                        secondaryTensor:ut
                                   name:nil];
    ffn_f = mps_rmsnorm(
        g, ffn_f, [g castTensor:tfs toType:MPSDataTypeFloat32 name:nil],
        LLM_BN_1B_EPS);
    MPSGraphTensor *dn_f = mps_quant_proj_f16(g, ffn_f, twdn, qmax, sc_i);
    return [g
        castTensor:[g additionWithPrimaryTensor:res_f
                                secondaryTensor:dn_f
                                           name:nil]
            toType:MPSDataTypeFloat16
              name:nil];
}

static void build_paged_apple_models(llm_bn_paged_vs_state *st)
{
    @autoreleasepool {
        const uint32_t B = st->batch;
        const uint32_t H = LLM_BN_1B_H;
        const uint32_t inter = LLM_BN_1B_INTER;
        const uint32_t Hkv = LLM_BN_1B_HKV;
        const uint32_t D = LLM_BN_1B_D;
        const uint32_t gs = LLM_BN_1B_GS;
        const uint32_t V = LLM_BN_1B_VOCAB;
        const uint32_t n_qkv = st->n_qkv;
        const uint32_t n_gu = st->n_gu;
        const uint32_t BS = st->pdesc.block_size;
        const uint32_t NB = st->pdesc.num_blocks;
        const uint32_t MB = st->pdesc.max_blocks_per_seq;
        const uint32_t total_s = st->padded_s + 1u;
        const uint32_t single_prev = (B == 1u) ? (st->seq_lens[0] - 1u) : 0u;
        const bm_sdpa_kv_format fmt = st->pdesc.kv_format;
        const int kv_hz = st->pdesc.kv_has_zeros;
        const uint32_t ng_kv =
            (fmt == BM_SDPA_KV_NATIVE) ? 0u : (D / st->pdesc.kv_group_size);
        const MPSDataType kv_dt =
            (fmt == BM_SDPA_KV_NATIVE)
                ? MPSDataTypeFloat16
                : ((fmt == BM_SDPA_KV_Q4)
                       ? MPSDataTypeUInt4
                       : (kv_hz ? MPSDataTypeUInt8 : MPSDataTypeInt8));
        NSArray<NSNumber *> *kv_sh = @[ @(NB), @(Hkv), @(BS), @(D) ];
        NSArray<NSNumber *> *sc_sh = @[ @(NB), @(Hkv), @(BS), @(ng_kv) ];
        NSArray<NSNumber *> *bt2d_sh = @[ @(B * MB) ];
        NSArray<NSNumber *> *btnd_sh = @[ @(B), @(MB), @1 ];

        MPSGraphDevice *gdev =
            [MPSGraphDevice deviceWithMTLDevice:llm_bn_device];
        MPSGraphCompilationDescriptor *cd1 =
            [MPSGraphCompilationDescriptor new];
        cd1.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphCompilationDescriptor *cd0 =
            [MPSGraphCompilationDescriptor new];
        cd0.optimizationLevel = MPSGraphOptimizationLevel0;
        st->exec_l0 = [MPSGraphExecutionDescriptor new];
        st->exec_l0.compilationDescriptor = cd0;

        // -------------------------------------------------------------------
        // A. Monolithic 16-layer MPSGraph (full.l1, full.l0, full.exec)
        // -------------------------------------------------------------------
        MPSGraph *gf = [MPSGraph new];
        NSMutableDictionary *ff = [NSMutableDictionary new];
        NSMutableDictionary *fft = [NSMutableDictionary new];
        void (^af)(MPSGraphTensor *, id<MTLBuffer>, NSArray *, MPSDataType) =
            ^(MPSGraphTensor *t, id<MTLBuffer> b, NSArray *sh, MPSDataType dt) {
              ff[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                              shape:sh
                                                           dataType:dt];
              fft[t] =
                  [[MPSGraphShapedType alloc] initWithShape:sh dataType:dt];
            };

        MPSGraphTensor *fti = [gf placeholderWithShape:@[ @(B) ]
                                              dataType:MPSDataTypeInt32
                                                  name:@"tok"];
        MPSGraphTensor *fbt = [gf placeholderWithShape:bt2d_sh
                                              dataType:MPSDataTypeInt32
                                                  name:@"bt"];
        MPSGraphTensor *few8 = [gf placeholderWithShape:@[ @(V), @(H / 2u) ]
                                               dataType:MPSDataTypeUInt8
                                                   name:@"ew8"];
        MPSGraphTensor *fes = [gf placeholderWithShape:@[ @(V), @(H / gs) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:@"es"];
        MPSGraphTensor *fez8 =
            [gf placeholderWithShape:@[ @(V), @(H / (2u * gs)) ]
                            dataType:MPSDataTypeUInt8
                                name:@"ez8"];
        MPSGraphTensor *flw4 = [gf placeholderWithShape:@[ @(V), @(H) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:@"lw4"];
        MPSGraphTensor *flz4 = [gf placeholderWithShape:@[ @(V), @(H / gs) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:@"lz4"];
        MPSGraphTensor *fcos =
            [gf placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                            dataType:MPSDataTypeFloat32
                                name:@"cos"];
        MPSGraphTensor *fsin =
            [gf placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                            dataType:MPSDataTypeFloat32
                                name:@"sin"];
        af(fti, st->base_tok_i32, @[ @(B) ], MPSDataTypeInt32);
        af(fbt, st->base_bt_i32, bt2d_sh, MPSDataTypeInt32);
        af(few8, st->embed_w[VS_BASE], @[ @(V), @(H / 2u) ], MPSDataTypeUInt8);
        af(fes, st->embed_s[VS_BASE], @[ @(V), @(H / gs) ], MPSDataTypeFloat16);
        af(fez8, st->embed_z[VS_BASE], @[ @(V), @(H / (2u * gs)) ],
           MPSDataTypeUInt8);
        af(flw4, st->embed_w[VS_BASE], @[ @(V), @(H) ], MPSDataTypeUInt4);
        af(flz4, st->embed_z[VS_BASE], @[ @(V), @(H / gs) ], MPSDataTypeUInt4);
        af(fcos, st->base_cos32, @[ @(B), @1, @1, @(D / 2u) ],
           MPSDataTypeFloat32);
        af(fsin, st->base_sin32, @[ @(B), @1, @1, @(D / 2u) ],
           MPSDataTypeFloat32);

        MPSGraphTensor *fmask = nil;
        if (st->base_mask != nil) {
            fmask = [gf placeholderWithShape:@[ @(B), @1, @1, @(total_s) ]
                                    dataType:MPSDataTypeFloat16
                                        name:@"mask"];
            af(fmask, st->base_mask, @[ @(B), @1, @1, @(total_s) ],
               MPSDataTypeFloat16);
        }

        MPSGraphTensor *cur =
            mps_embed_w4_u8(gf, fti, few8, fes, fez8, B, H, gs);
        for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
            const llm_bn_paged_layer_base *lb = &st->layers_base[l];
            MPSGraphTensor *tn1 = [gf placeholderWithShape:@[ @1, @(H) ]
                                                  dataType:MPSDataTypeFloat16
                                                      name:nil];
            MPSGraphTensor *tn2 = [gf placeholderWithShape:@[ @1, @(H) ]
                                                  dataType:MPSDataTypeFloat16
                                                      name:nil];
            MPSGraphTensor *tas = [gf placeholderWithShape:@[ @1, @(H) ]
                                                  dataType:MPSDataTypeFloat16
                                                      name:nil];
            MPSGraphTensor *tfs = [gf placeholderWithShape:@[ @1, @(inter) ]
                                                  dataType:MPSDataTypeFloat16
                                                      name:nil];
            MPSGraphTensor *twqkv =
                [gf placeholderWithShape:@[ @(H), @(n_qkv) ]
                                dataType:MPSDataTypeFloat16
                                    name:nil];
            MPSGraphTensor *two = [gf placeholderWithShape:@[ @(H), @(H) ]
                                                  dataType:MPSDataTypeFloat16
                                                      name:nil];
            MPSGraphTensor *twgu = [gf placeholderWithShape:@[ @(H), @(n_gu) ]
                                                   dataType:MPSDataTypeFloat16
                                                       name:nil];
            MPSGraphTensor *twdn = [gf placeholderWithShape:@[ @(inter), @(H) ]
                                                   dataType:MPSDataTypeFloat16
                                                       name:nil];
            MPSGraphTensor *tkq =
                [gf placeholderWithShape:kv_sh dataType:kv_dt name:nil];
            MPSGraphTensor *tvq =
                [gf placeholderWithShape:kv_sh dataType:kv_dt name:nil];
            MPSGraphTensor *tks = nil, *tvs = nil, *tkz = nil, *tvz = nil;

            af(tn1, lb->n1, @[ @1, @(H) ], MPSDataTypeFloat16);
            af(tn2, lb->n2, @[ @1, @(H) ], MPSDataTypeFloat16);
            af(tas, lb->asub, @[ @1, @(H) ], MPSDataTypeFloat16);
            af(tfs, lb->fsub, @[ @1, @(inter) ], MPSDataTypeFloat16);
            af(twqkv, lb->f16_qkv, @[ @(H), @(n_qkv) ], MPSDataTypeFloat16);
            af(two, lb->f16_o, @[ @(H), @(H) ], MPSDataTypeFloat16);
            af(twgu, lb->f16_gu, @[ @(H), @(n_gu) ], MPSDataTypeFloat16);
            af(twdn, lb->f16_dn, @[ @(inter), @(H) ], MPSDataTypeFloat16);
            af(tkq, lb->k_cache, kv_sh, kv_dt);
            af(tvq, lb->v_cache, kv_sh, kv_dt);
            if (fmt != BM_SDPA_KV_NATIVE) {
                tks = [gf placeholderWithShape:sc_sh
                                      dataType:MPSDataTypeFloat16
                                          name:nil];
                tvs = [gf placeholderWithShape:sc_sh
                                      dataType:MPSDataTypeFloat16
                                          name:nil];
                af(tks, lb->k_scales, sc_sh, MPSDataTypeFloat16);
                af(tvs, lb->v_scales, sc_sh, MPSDataTypeFloat16);
                if (kv_hz) {
                    tkz =
                        [gf placeholderWithShape:sc_sh dataType:kv_dt name:nil];
                    tvz =
                        [gf placeholderWithShape:sc_sh dataType:kv_dt name:nil];
                    af(tkz, lb->k_zeros, sc_sh, kv_dt);
                    af(tvz, lb->v_zeros, sc_sh, kv_dt);
                }
            }
            int i8_gf = (fmt == BM_SDPA_KV_I8) ? 1 : 0;
            cur = mps_bitnet_paged_layer_ops(
                gf, cur, tn1, tn2, tas, tfs, fcos, fsin, fbt, fmask, twqkv, tkq,
                tvq, tks, tvs, tkz, tvz, two, twgu, twdn, &st->pdesc,
                single_prev, 0, i8_gf, st->qmax, st->sc_h, st->sc_i, NULL,
                NULL);
        }

        MPSGraphTensor *fnf = [gf placeholderWithShape:@[ @1, @(H) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:@"nf"];
        af(fnf, st->norm_final[VS_BASE], @[ @1, @(H) ], MPSDataTypeFloat16);
        MPSGraphTensor *fhnorm = [gf
            castTensor:mps_rmsnorm(
                           gf,
                           [gf castTensor:cur
                                   toType:MPSDataTypeFloat32
                                     name:nil],
                           [gf castTensor:fnf
                                   toType:MPSDataTypeFloat32
                                     name:nil],
                           LLM_BN_1B_EPS)
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *flog = mps_w4_proj(gf, fhnorm, flw4, fes, flz4);
        MPSGraphTensor *farg =
            [gf reductionArgMaximumWithTensor:flog axis:-1 name:nil];

        MPSGraphTensorData *td_lg =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->logits[VS_BASE]
                                                    shape:@[ @(B), @(V) ]
                                                 dataType:MPSDataTypeFloat16];
        MPSGraphTensorData *td_ag =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_argmax
                                                    shape:@[ @(B), @1 ]
                                                 dataType:MPSDataTypeInt32];
        st->full_graph = gf;
        st->full_feeds = ff;
        st->full_ftypes = fft;
        st->full_results = @{flog : td_lg, farg : td_ag};
        st->full_targets = @[ flog, farg ];

        st->full_exec = [gf compileWithDevice:gdev
                                        feeds:fft
                                targetTensors:st->full_targets
                             targetOperations:nil
                        compilationDescriptor:cd1];
        if (st->full_exec != nil) {
            NSArray<MPSGraphTensorData *> *fin = nil, *fout = nil;
            if (map_exec_io(st->full_exec, ff, st->full_results, &fin, &fout)) {
                st->full_exec_in = fin;
                st->full_exec_out = fout;
            } else {
                st->full_exec = nil;
            }
        }

        // -------------------------------------------------------------------
        // B. Single-CB stacked 16-layer MPSGraphExecutables
        //    slot 0 = stk.l1, slot 1 = stk.l0, slot 2 = stk.gnd / stk.dqg
        // -------------------------------------------------------------------
        MPSGraphTensorData *td_p[2] = {
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_ping[0]
                                                    shape:@[ @(B), @(H) ]
                                                 dataType:MPSDataTypeFloat16],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_ping[1]
                                                    shape:@[ @(B), @(H) ]
                                                 dataType:MPSDataTypeFloat16],
        };
        MPSGraphTensorData *td_cos = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->base_cos32
                        shape:@[ @(B), @1, @1, @(D / 2u) ]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_sin = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->base_sin32
                        shape:@[ @(B), @1, @1, @(D / 2u) ]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_bt2d =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_bt_i32
                                                    shape:bt2d_sh
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_btnd =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_bt_i32
                                                    shape:btnd_sh
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_kn = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->base_k_new
                        shape:@[ @(B), @(Hkv), @1, @(D) ]
                     dataType:MPSDataTypeFloat16];
        MPSGraphTensorData *td_vn = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->base_v_new
                        shape:@[ @(B), @(Hkv), @1, @(D) ]
                     dataType:MPSDataTypeFloat16];
        MPSGraphTensorData *td_mask =
            st->base_mask
                ? [[MPSGraphTensorData alloc]
                      initWithMTLBuffer:st->base_mask
                                  shape:@[ @(B), @1, @1, @(total_s) ]
                               dataType:MPSDataTypeFloat16]
                : nil;

        // B1. Embed exec
        MPSGraph *ge = [MPSGraph new];
        MPSGraphTensor *e_ti = [ge placeholderWithShape:@[ @(B) ]
                                               dataType:MPSDataTypeInt32
                                                   name:@"tok"];
        MPSGraphTensor *e_w = [ge placeholderWithShape:@[ @(V), @(H / 2u) ]
                                              dataType:MPSDataTypeUInt8
                                                  name:@"ew"];
        MPSGraphTensor *e_s = [ge placeholderWithShape:@[ @(V), @(H / gs) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:@"es"];
        MPSGraphTensor *e_z =
            [ge placeholderWithShape:@[ @(V), @(H / (2u * gs)) ]
                            dataType:MPSDataTypeUInt8
                                name:@"ez"];
        MPSGraphTensor *e_out =
            mps_embed_w4_u8(ge, e_ti, e_w, e_s, e_z, B, H, gs);
        NSDictionary *e_ft = @{
            e_ti : [[MPSGraphShapedType alloc] initWithShape:@[ @(B) ]
                                                    dataType:MPSDataTypeInt32],
            e_w :
                [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H / 2u) ]
                                                 dataType:MPSDataTypeUInt8],
            e_s : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H / gs) ]
                                                   dataType:MPSDataTypeFloat16],
            e_z : [[MPSGraphShapedType alloc]
                initWithShape:@[ @(V), @(H / (2u * gs)) ]
                     dataType:MPSDataTypeUInt8],
        };
        st->stk_emb = [ge compileWithDevice:gdev
                                      feeds:e_ft
                              targetTensors:@[ e_out ]
                           targetOperations:nil
                      compilationDescriptor:cd1];
        if (st->stk_emb != nil) {
            NSDictionary *em = @{
                e_ti : ff[fti],
                e_w : ff[few8],
                e_s : ff[fes],
                e_z : ff[fez8],
            };
            NSArray *ei = nil, *eo = nil;
            if (map_exec_io(st->stk_emb, em, @{e_out : td_p[0]}, &ei, &eo)) {
                st->stk_emb_in = ei;
                st->stk_emb_out = eo;
            } else {
                st->stk_emb = nil;
            }
        }

        // B2. Single reusable paged BitNet layer execs (slots 0=L1, 1=L0, 2=alt)
        for (int variant = 0; variant < 2; variant++) {
            int use_gnd = (variant == 1 && fmt != BM_SDPA_KV_I8) ? 1 : 0;
            int i8_gf = (fmt == BM_SDPA_KV_I8) ? (variant == 0 ? 1 : 0) : 0;
            NSArray<NSNumber *> *cur_bt_sh = use_gnd ? btnd_sh : bt2d_sh;
            MPSGraphTensorData *cur_bt_td = use_gnd ? td_btnd : td_bt2d;

            MPSGraph *gl = [MPSGraph new];
            MPSGraphTensor *lx = [gl placeholderWithShape:@[ @(B), @(H) ]
                                                 dataType:MPSDataTypeFloat16
                                                     name:@"x"];
            MPSGraphTensor *ln1 = [gl placeholderWithShape:@[ @1, @(H) ]
                                                  dataType:MPSDataTypeFloat16
                                                      name:@"n1"];
            MPSGraphTensor *ln2 = [gl placeholderWithShape:@[ @1, @(H) ]
                                                  dataType:MPSDataTypeFloat16
                                                      name:@"n2"];
            MPSGraphTensor *las = [gl placeholderWithShape:@[ @1, @(H) ]
                                                  dataType:MPSDataTypeFloat16
                                                      name:@"as"];
            MPSGraphTensor *lfs = [gl placeholderWithShape:@[ @1, @(inter) ]
                                                  dataType:MPSDataTypeFloat16
                                                      name:@"fs"];
            MPSGraphTensor *lcos =
                [gl placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                                dataType:MPSDataTypeFloat32
                                    name:@"cos"];
            MPSGraphTensor *lsin =
                [gl placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                                dataType:MPSDataTypeFloat32
                                    name:@"sin"];
            MPSGraphTensor *lbt = [gl placeholderWithShape:cur_bt_sh
                                                  dataType:MPSDataTypeInt32
                                                      name:@"bt"];
            MPSGraphTensor *lwqkv =
                [gl placeholderWithShape:@[ @(H), @(n_qkv) ]
                                dataType:MPSDataTypeFloat16
                                    name:@"wqkv"];
            MPSGraphTensor *lwo = [gl placeholderWithShape:@[ @(H), @(H) ]
                                                  dataType:MPSDataTypeFloat16
                                                      name:@"wo"];
            MPSGraphTensor *lwgu = [gl placeholderWithShape:@[ @(H), @(n_gu) ]
                                                   dataType:MPSDataTypeFloat16
                                                       name:@"wgu"];
            MPSGraphTensor *lwdn = [gl placeholderWithShape:@[ @(inter), @(H) ]
                                                   dataType:MPSDataTypeFloat16
                                                       name:@"wdn"];
            MPSGraphTensor *lkq =
                [gl placeholderWithShape:kv_sh dataType:kv_dt name:@"kq"];
            MPSGraphTensor *lvq =
                [gl placeholderWithShape:kv_sh dataType:kv_dt name:@"vq"];

            NSMutableDictionary *l_ft = [@{
                lx : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @(B), @(H) ]
                         dataType:MPSDataTypeFloat16],
                ln1 : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @1, @(H) ]
                         dataType:MPSDataTypeFloat16],
                ln2 : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @1, @(H) ]
                         dataType:MPSDataTypeFloat16],
                las : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @1, @(H) ]
                         dataType:MPSDataTypeFloat16],
                lfs : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @1, @(inter) ]
                         dataType:MPSDataTypeFloat16],
                lcos : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                         dataType:MPSDataTypeFloat32],
                lsin : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                         dataType:MPSDataTypeFloat32],
                lbt : [[MPSGraphShapedType alloc]
                    initWithShape:cur_bt_sh
                         dataType:MPSDataTypeInt32],
                lwqkv : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @(H), @(n_qkv) ]
                         dataType:MPSDataTypeFloat16],
                lwo : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @(H), @(H) ]
                         dataType:MPSDataTypeFloat16],
                lwgu : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @(H), @(n_gu) ]
                         dataType:MPSDataTypeFloat16],
                lwdn : [[MPSGraphShapedType alloc]
                    initWithShape:@[ @(inter), @(H) ]
                         dataType:MPSDataTypeFloat16],
                lkq : [[MPSGraphShapedType alloc] initWithShape:kv_sh
                                                       dataType:kv_dt],
                lvq : [[MPSGraphShapedType alloc] initWithShape:kv_sh
                                                       dataType:kv_dt],
            } mutableCopy];

            MPSGraphTensor *lks = nil, *lvs = nil, *lkz = nil, *lvz = nil;
            if (fmt != BM_SDPA_KV_NATIVE) {
                lks = [gl placeholderWithShape:sc_sh
                                      dataType:MPSDataTypeFloat16
                                          name:@"ks"];
                lvs = [gl placeholderWithShape:sc_sh
                                      dataType:MPSDataTypeFloat16
                                          name:@"vs"];
                l_ft[lks] =
                    [[MPSGraphShapedType alloc] initWithShape:sc_sh
                                                     dataType:MPSDataTypeFloat16];
                l_ft[lvs] =
                    [[MPSGraphShapedType alloc] initWithShape:sc_sh
                                                     dataType:MPSDataTypeFloat16];
                if (kv_hz) {
                    lkz = [gl placeholderWithShape:sc_sh
                                          dataType:kv_dt
                                              name:@"kz"];
                    lvz = [gl placeholderWithShape:sc_sh
                                          dataType:kv_dt
                                              name:@"vz"];
                    l_ft[lkz] = [[MPSGraphShapedType alloc] initWithShape:sc_sh
                                                                 dataType:kv_dt];
                    l_ft[lvz] = [[MPSGraphShapedType alloc] initWithShape:sc_sh
                                                                 dataType:kv_dt];
                }
            }
            MPSGraphTensor *lmask = nil;
            if (st->base_mask != nil) {
                lmask = [gl placeholderWithShape:@[ @(B), @1, @1, @(total_s) ]
                                        dataType:MPSDataTypeFloat16
                                            name:@"mask"];
                l_ft[lmask] = [[MPSGraphShapedType alloc]
                    initWithShape:@[ @(B), @1, @1, @(total_s) ]
                         dataType:MPSDataTypeFloat16];
            }

            MPSGraphTensor *lkr = nil, *lv4 = nil;
            MPSGraphTensor *lyout = mps_bitnet_paged_layer_ops(
                gl, lx, ln1, ln2, las, lfs, lcos, lsin, lbt, lmask, lwqkv, lkq,
                lvq, lks, lvs, lkz, lvz, lwo, lwgu, lwdn, &st->pdesc,
                single_prev, use_gnd, i8_gf, st->qmax, st->sc_h, st->sc_i, &lkr,
                &lv4);

            int slots[2] = {variant == 0 ? 0 : 2, variant == 0 ? 1 : -1};
            MPSGraphCompilationDescriptor *cds[2] = {cd1, cd0};
            for (int si = 0; si < 2; si++) {
                int slot = slots[si];
                if (slot < 0) {
                    continue;
                }
                st->stk_lay[slot] = [gl compileWithDevice:gdev
                                                    feeds:l_ft
                                            targetTensors:@[ lyout, lkr, lv4 ]
                                         targetOperations:nil
                                    compilationDescriptor:cds[si]];
                if (st->stk_lay[slot] == nil) {
                    continue;
                }
                NSMutableArray *all_in =
                    [NSMutableArray arrayWithCapacity:LLM_BN_1B_LAYERS];
                NSMutableArray *all_out =
                    [NSMutableArray arrayWithCapacity:LLM_BN_1B_LAYERS];
                int ok = 1;
                for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
                    const llm_bn_paged_layer_base *lb = &st->layers_base[l];
                    NSMutableDictionary *lm = [@{
                        lx : td_p[l & 1u],
                        ln1 : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->n1
                                        shape:@[ @1, @(H) ]
                                     dataType:MPSDataTypeFloat16],
                        ln2 : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->n2
                                        shape:@[ @1, @(H) ]
                                     dataType:MPSDataTypeFloat16],
                        las : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->asub
                                        shape:@[ @1, @(H) ]
                                     dataType:MPSDataTypeFloat16],
                        lfs : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->fsub
                                        shape:@[ @1, @(inter) ]
                                     dataType:MPSDataTypeFloat16],
                        lcos : td_cos,
                        lsin : td_sin,
                        lbt : cur_bt_td,
                        lwqkv : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->f16_qkv
                                        shape:@[ @(H), @(n_qkv) ]
                                     dataType:MPSDataTypeFloat16],
                        lwo : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->f16_o
                                        shape:@[ @(H), @(H) ]
                                     dataType:MPSDataTypeFloat16],
                        lwgu : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->f16_gu
                                        shape:@[ @(H), @(n_gu) ]
                                     dataType:MPSDataTypeFloat16],
                        lwdn : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->f16_dn
                                        shape:@[ @(inter), @(H) ]
                                     dataType:MPSDataTypeFloat16],
                        lkq : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->k_cache
                                        shape:kv_sh
                                     dataType:kv_dt],
                        lvq : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->v_cache
                                        shape:kv_sh
                                     dataType:kv_dt],
                    } mutableCopy];
                    if (fmt != BM_SDPA_KV_NATIVE) {
                        lm[lks] = [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->k_scales
                                        shape:sc_sh
                                     dataType:MPSDataTypeFloat16];
                        lm[lvs] = [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:lb->v_scales
                                        shape:sc_sh
                                     dataType:MPSDataTypeFloat16];
                        if (kv_hz) {
                            lm[lkz] = [[MPSGraphTensorData alloc]
                                initWithMTLBuffer:lb->k_zeros
                                            shape:sc_sh
                                         dataType:kv_dt];
                            lm[lvz] = [[MPSGraphTensorData alloc]
                                initWithMTLBuffer:lb->v_zeros
                                            shape:sc_sh
                                         dataType:kv_dt];
                        }
                    }
                    if (lmask != nil && td_mask != nil) {
                        lm[lmask] = td_mask;
                    }
                    NSDictionary *lom = @{
                        lyout : td_p[(l + 1u) & 1u],
                        lkr : td_kn,
                        lv4 : td_vn,
                    };
                    NSArray *li = nil, *lo_arr = nil;
                    if (!map_exec_io(st->stk_lay[slot], lm, lom, &li,
                                     &lo_arr)) {
                        ok = 0;
                        break;
                    }
                    [all_in addObject:li];
                    [all_out addObject:lo_arr];
                }
                if (ok) {
                    st->stk_lay_in[slot] = all_in;
                    st->stk_lay_out[slot] = all_out;
                } else {
                    st->stk_lay[slot] = nil;
                }
            }
        }

        // B3. Final RMSNorm + 128k W4A16 LM head + argmax exec
        MPSGraph *gh = [MPSGraph new];
        MPSGraphTensor *hx = [gh placeholderWithShape:@[ @(B), @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"x"];
        MPSGraphTensor *hnf = [gh placeholderWithShape:@[ @1, @(H) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:@"nf"];
        MPSGraphTensor *hlw = [gh placeholderWithShape:@[ @(V), @(H) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:@"lw"];
        MPSGraphTensor *hls = [gh placeholderWithShape:@[ @(V), @(H / gs) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:@"ls"];
        MPSGraphTensor *hlz = [gh placeholderWithShape:@[ @(V), @(H / gs) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:@"lz"];
        MPSGraphTensor *hhn = [gh
            castTensor:mps_rmsnorm(
                           gh,
                           [gh castTensor:hx
                                   toType:MPSDataTypeFloat32
                                     name:nil],
                           [gh castTensor:hnf
                                   toType:MPSDataTypeFloat32
                                     name:nil],
                           LLM_BN_1B_EPS)
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *hlog = mps_w4_proj(gh, hhn, hlw, hls, hlz);
        MPSGraphTensor *harg =
            [gh reductionArgMaximumWithTensor:hlog axis:-1 name:nil];
        NSDictionary *h_ft = @{
            hx : [[MPSGraphShapedType alloc] initWithShape:@[ @(B), @(H) ]
                                                  dataType:MPSDataTypeFloat16],
            hnf : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ]
                                                   dataType:MPSDataTypeFloat16],
            hlw : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H) ]
                                                   dataType:MPSDataTypeUInt4],
            hls :
                [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H / gs) ]
                                                 dataType:MPSDataTypeFloat16],
            hlz :
                [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H / gs) ]
                                                 dataType:MPSDataTypeUInt4],
        };
        st->stk_head = [gh compileWithDevice:gdev
                                       feeds:h_ft
                               targetTensors:@[ hlog, harg ]
                            targetOperations:nil
                       compilationDescriptor:cd1];
        if (st->stk_head != nil) {
            NSDictionary *hm = @{
                hx : td_p[LLM_BN_1B_LAYERS & 1u],
                hnf : ff[fnf],
                hlw : ff[flw4],
                hls : ff[fes],
                hlz : ff[flz4],
            };
            NSArray *hi = nil, *ho = nil;
            if (map_exec_io(st->stk_head, hm, @{hlog : td_lg, harg : td_ag},
                            &hi, &ho)) {
                st->stk_head_in = hi;
                st->stk_head_out = ho;
            } else {
                st->stk_head = nil;
            }
        }
    }
}

static bm_status trial_paged_base(llm_bn_paged_vs_state *st,
                                  llm_bn_pbase_id cand, int use_event,
                                  double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 2 || warmed < LLM_BN_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_paged_base_once(st, cand, use_event, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0u ? dt : 1u;
        if (w >= 16) {
            break;
        }
    }
    double walls[LLM_BN_TRIAL_SAMPLES];
    double gpus[LLM_BN_TRIAL_SAMPLES];
    for (int i = 0; i < LLM_BN_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_paged_base_once(
            st, cand, use_event, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, LLM_BN_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[LLM_BN_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, LLM_BN_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[LLM_BN_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_paged_ours(llm_bn_paged_vs_state *st, int force_wait,
                                  double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 3 || warmed < LLM_BN_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_paged_ours_once(st, force_wait, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0u ? dt : 1u;
        if (w >= 16) {
            break;
        }
    }
    double walls[LLM_BN_TRIAL_SAMPLES];
    double gpus[LLM_BN_TRIAL_SAMPLES];
    for (int i = 0; i < LLM_BN_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_paged_ours_once(
            st, force_wait, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, LLM_BN_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[LLM_BN_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, LLM_BN_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[LLM_BN_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status vs_llm_bn_paged_prepare(const vs_request *request,
                                         vs_pair *pair, llm_bn_paged_kind kind,
                                         char *message, size_t message_size)
{
    if (request->dim_count != 2) {
        snprintf(message, message_size, "%s takes a size of BxC",
                 request->name);
        return BM_ERR_ARG;
    }
    const uint64_t b64 = request->dims[0];
    const uint64_t c64 = request->dims[1];
    if (b64 == 0u || b64 > 32u || c64 == 0u || c64 > 65536u ||
        (kind != LLM_BN_PAGED_BATCH_KV4 && b64 != 1u)) {
        snprintf(message, message_size,
                 "%s: invalid size %llux%llu (need 1 <= B <= 32, 1 <= C <= "
                 "65536%s)",
                 request->name, (unsigned long long)b64,
                 (unsigned long long)c64,
                 kind != LLM_BN_PAGED_BATCH_KV4 ? ", B == 1" : "");
        return BM_ERR_ARG;
    }

    bm_status status = open_metal(message, message_size);
    if (status != BM_OK) {
        return status;
    }

    llm_bn_paged_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->batch = (uint32_t)b64;
    st->max_seq_kv = (uint32_t)c64;
    st->corrupt = request->corrupt;
    st->qmax = 7.0f; // W1.58A4 + SubLN=1

    const uint32_t B = st->batch;
    const uint32_t C = st->max_seq_kv;
    const uint32_t H = LLM_BN_1B_H;
    const uint32_t inter = LLM_BN_1B_INTER;
    const uint32_t Hkv = LLM_BN_1B_HKV;
    const uint32_t D = LLM_BN_1B_D;
    const uint32_t gs = LLM_BN_1B_GS;
    const uint32_t V = LLM_BN_1B_VOCAB;
    const uint32_t BS = LLM_BN_PAGED_BLOCK_SIZE;
    const uint32_t MB = (C + BS - 1u) / BS;
    const uint32_t NB = B * MB + 2u;
    st->padded_s = MB * BS;
    st->n_qkv = H + 2u * Hkv * D;
    st->n_gu = 2u * inter;
    st->sc_h = 0.08f / sqrtf((float)H * (float)LLM_BN_1B_LAYERS);
    st->sc_i = 0.08f / sqrtf((float)inter * (float)LLM_BN_1B_LAYERS);

    bm_sdpa_kv_format kv_fmt = BM_SDPA_KV_NATIVE;
    uint32_t kv_gs = 0u;
    int kv_hz = 0;
    if (kind == LLM_BN_PAGED_KV8) {
        kv_fmt = BM_SDPA_KV_I8;
        kv_gs = 64u;
        kv_hz = 0;
    } else if (kind == LLM_BN_PAGED_KV4 || kind == LLM_BN_PAGED_BATCH_KV4) {
        kv_fmt = BM_SDPA_KV_Q4;
        kv_gs = 64u;
        kv_hz = 1;
    }

    st->desc = (bm_llm_bitnet_desc){
        .num_layers = LLM_BN_1B_LAYERS,
        .vocab_size = V,
        .layer =
            {
                .hidden_dim = H,
                .intermediate_dim = inter,
                .heads_q = LLM_BN_1B_HQ,
                .heads_kv = Hkv,
                .head_dim = D,
                .max_seq_len = C,
                .eps = LLM_BN_1B_EPS,
                .rope_theta = LLM_BN_1B_THETA,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = BM_BITNET_A4,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = gs,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    st->pdesc = (bm_transformer_bitnet_paged_kv_desc){
        .batch = B,
        .seq_q = 1u,
        .max_seq_kv = C,
        .block_size = BS,
        .num_blocks = NB,
        .max_blocks_per_seq = MB,
        .kv_format = kv_fmt,
        .kv_group_size = kv_gs,
        .kv_has_zeros = kv_hz,
    };
    status = bm_transformer_bitnet_paged_kv_desc_check(&st->desc.layer,
                                                       &st->pdesc, &st->plan);
    if (status != BM_OK) {
        llm_bn_paged_release(st);
        snprintf(message, message_size, "%s: paged plan failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    st->tokens = malloc((size_t)B * sizeof(uint32_t));
    st->seq_lens = malloc((size_t)B * sizeof(uint32_t));
    st->block_tables = malloc((size_t)B * MB * sizeof(uint32_t));
    st->argmax_ours = calloc(B, sizeof(uint32_t));
    st->argmax_base = calloc(B, sizeof(uint32_t));
    if (!st->tokens || !st->seq_lens || !st->block_tables || !st->argmax_ours ||
        !st->argmax_base) {
        llm_bn_paged_release(st);
        return BM_ERR_MEMORY;
    }

    uint64_t tseed = 0x84B17E00ull ^ ((uint64_t)kind << 28) ^
                     ((uint64_t)B << 16) ^ (uint64_t)C;
    uint64_t active_tokens = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        st->tokens[b] = (uint32_t)(splitmix64(&tseed) % V);
        if (B == 1u) {
            st->seq_lens[b] = C;
        } else {
            uint32_t lo = C / 4u;
            if (lo < 1u) {
                lo = 1u;
            }
            uint32_t sl = lo + (uint32_t)(((uint64_t)(C - lo) * b) / (B - 1u));
            if (sl > C) {
                sl = C;
            }
            if (sl < 1u) {
                sl = 1u;
            }
            st->seq_lens[b] = sl;
        }
        active_tokens += st->seq_lens[b];
    }

    // Non-trivial shuffled physical page table across the pool
    uint32_t *perm = malloc((size_t)NB * sizeof(uint32_t));
    if (perm == NULL) {
        llm_bn_paged_release(st);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < NB; i++) {
        perm[i] = i;
    }
    uint64_t pseed = tseed ^ 0x55AA33CCull;
    for (uint32_t i = NB; i > 1u; i--) {
        uint32_t j = (uint32_t)(splitmix64(&pseed) % i);
        uint32_t tmp = perm[i - 1u];
        perm[i - 1u] = perm[j];
        perm[j] = tmp;
    }
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t lb = 0u; lb < MB; lb++) {
            st->block_tables[(size_t)b * MB + lb] =
                perm[((size_t)b * MB + lb) % NB];
        }
    }
    free(perm);

    const size_t emb_wb = bm_qgemm_w_bytes(V, H);
    const size_t emb_sb = bm_qgemm_scales_count(V, H, gs) * 2u;
    const size_t emb_zb = bm_qgemm_zeros_bytes(V, H, gs);
    const size_t nw_b = (size_t)H * 2u;
    const size_t fw_b = (size_t)inter * 2u;
    const size_t lg_b = (size_t)B * V * 2u;
    const size_t kw_h = bm_bitnet_k_words(H);
    const size_t kw_i = bm_bitnet_k_words(inter);
    const size_t qkv_pb = (size_t)st->n_qkv * kw_h * 4u;
    const size_t o_pb = (size_t)H * kw_h * 4u;
    const size_t gu_pb = (size_t)st->n_gu * kw_h * 4u;
    const size_t dn_pb = (size_t)H * kw_i * 4u;

    for (int side = 0; side < 2; side++) {
        st->embed_w[side] = new_shared(emb_wb);
        st->embed_s[side] = new_shared(emb_sb);
        st->embed_z[side] = new_shared(emb_zb);
        st->norm_final[side] = new_shared(nw_b);
        st->logits[side] = new_shared(lg_b);
        if (!st->embed_w[side] || !st->embed_s[side] || !st->embed_z[side] ||
            !st->norm_final[side] || !st->logits[side]) {
            llm_bn_paged_release(st);
            snprintf(message, message_size,
                     "%s: cannot allocate top-level model buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
    }

    for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
        llm_bn_paged_layer_ours *lo = &st->layers_ours[l];
        llm_bn_paged_layer_base *lb = &st->layers_base[l];
        lo->n1 = new_shared(nw_b);
        lo->n2 = new_shared(nw_b);
        lo->asub = new_shared(nw_b);
        lo->fsub = new_shared(fw_b);
        lo->qkv_pos = new_shared(qkv_pb);
        lo->qkv_neg = new_shared(qkv_pb);
        lo->o_pos = new_shared(o_pb);
        lo->o_neg = new_shared(o_pb);
        lo->gu_pos = new_shared(gu_pb);
        lo->gu_neg = new_shared(gu_pb);
        lo->dn_pos = new_shared(dn_pb);
        lo->dn_neg = new_shared(dn_pb);
        lo->k_cache = new_shared(st->plan.k_cache_bytes);
        lo->v_cache = new_shared(st->plan.v_cache_bytes);
        lo->qkv_wsum = malloc((size_t)st->n_qkv * sizeof(int32_t));
        lo->o_wsum = malloc((size_t)H * sizeof(int32_t));
        lo->gu_wsum = malloc((size_t)st->n_gu * sizeof(int32_t));
        lo->dn_wsum = malloc((size_t)H * sizeof(int32_t));

        lb->n1 = new_shared(nw_b);
        lb->n2 = new_shared(nw_b);
        lb->asub = new_shared(nw_b);
        lb->fsub = new_shared(fw_b);
        lb->f16_qkv = new_shared((size_t)H * st->n_qkv * 2u);
        lb->f16_o = new_shared((size_t)H * H * 2u);
        lb->f16_gu = new_shared((size_t)H * st->n_gu * 2u);
        lb->f16_dn = new_shared((size_t)inter * H * 2u);
        lb->k_cache = new_shared(st->plan.k_cache_bytes);
        lb->v_cache = new_shared(st->plan.v_cache_bytes);

        if (kv_fmt != BM_SDPA_KV_NATIVE) {
            lo->k_scales = new_shared(st->plan.k_scale_bytes);
            lo->v_scales = new_shared(st->plan.v_scale_bytes);
            lb->k_scales = new_shared(st->plan.k_scale_bytes);
            lb->v_scales = new_shared(st->plan.v_scale_bytes);
            if (!lo->k_scales || !lo->v_scales || !lb->k_scales ||
                !lb->v_scales) {
                llm_bn_paged_release(st);
                return BM_ERR_MEMORY;
            }
            if (kv_hz) {
                lo->k_zeros = new_shared(st->plan.k_zero_bytes);
                lo->v_zeros = new_shared(st->plan.v_zero_bytes);
                lb->k_zeros = new_shared(st->plan.k_zero_bytes);
                lb->v_zeros = new_shared(st->plan.v_zero_bytes);
                if (!lo->k_zeros || !lo->v_zeros || !lb->k_zeros ||
                    !lb->v_zeros) {
                    llm_bn_paged_release(st);
                    return BM_ERR_MEMORY;
                }
            }
        }
        if (!lo->n1 || !lo->n2 || !lo->asub || !lo->fsub || !lo->qkv_pos ||
            !lo->qkv_neg || !lo->o_pos || !lo->o_neg || !lo->gu_pos ||
            !lo->gu_neg || !lo->dn_pos || !lo->dn_neg || !lo->k_cache ||
            !lo->v_cache || !lo->qkv_wsum || !lo->o_wsum || !lo->gu_wsum ||
            !lo->dn_wsum || !lb->n1 || !lb->n2 || !lb->asub || !lb->fsub ||
            !lb->f16_qkv || !lb->f16_o || !lb->f16_gu || !lb->f16_dn ||
            !lb->k_cache || !lb->v_cache) {
            llm_bn_paged_release(st);
            snprintf(message, message_size,
                     "%s: cannot allocate layer %u paged buffers",
                     request->name, l);
            return BM_ERR_MEMORY;
        }
    }

    st->ours_bt = new_shared(st->plan.block_table_bytes);
    st->ours_sl = new_shared(st->plan.seq_lens_bytes);
    st->base_tok_i32 = new_shared((size_t)B * sizeof(int32_t));
    st->base_bt_i32 = new_shared((size_t)B * MB * sizeof(int32_t));
    st->base_cos32 = new_shared((size_t)B * (D / 2u) * 4u);
    st->base_sin32 = new_shared((size_t)B * (D / 2u) * 4u);
    st->base_argmax = new_shared((size_t)B * sizeof(int32_t) > 16u
                                     ? (size_t)B * sizeof(int32_t)
                                     : 16u);
    st->base_ping[0] = new_shared((size_t)B * H * 2u);
    st->base_ping[1] = new_shared((size_t)B * H * 2u);
    st->base_k_new = new_shared((size_t)B * Hkv * D * 2u);
    st->base_v_new = new_shared((size_t)B * Hkv * D * 2u);
    if (!st->ours_bt || !st->ours_sl || !st->base_tok_i32 || !st->base_bt_i32 ||
        !st->base_cos32 || !st->base_sin32 || !st->base_argmax ||
        !st->base_ping[0] || !st->base_ping[1] || !st->base_k_new ||
        !st->base_v_new) {
        llm_bn_paged_release(st);
        return BM_ERR_MEMORY;
    }
    memcpy(st->ours_bt.contents, st->block_tables, st->plan.block_table_bytes);
    memcpy(st->ours_sl.contents, st->seq_lens, st->plan.seq_lens_bytes);

    if (B > 1u) {
        const uint32_t total_s = st->padded_s + 1u;
        st->base_mask = new_shared((size_t)B * total_s * 2u);
        if (!st->base_mask) {
            llm_bn_paged_release(st);
            return BM_ERR_MEMORY;
        }
        uint16_t z0 = f32_to_f16(0.0f), ng = f32_to_f16(-65504.0f);
        for (uint32_t b = 0u; b < B; b++) {
            uint16_t *mr =
                (uint16_t *)st->base_mask.contents + (size_t)b * total_s;
            for (uint32_t j = 0u; j < st->padded_s; j++) {
                mr[j] = (j < st->seq_lens[b] - 1u) ? z0 : ng;
            }
            mr[st->padded_s] = z0;
        }
    }

    // Populate deterministic weights & paged/quantized KV pools in parallel
    fill_w4_fast(st->embed_w[VS_OURS].contents, st->embed_s[VS_OURS].contents,
                 st->embed_z[VS_OURS].contents, V, H, gs, 0.008f, tseed + 1u);
    fill_f16_fast(st->norm_final[VS_OURS].contents, H, tseed + 2u, 0.8f, 1.2f);
    memcpy(st->embed_w[VS_BASE].contents, st->embed_w[VS_OURS].contents,
           emb_wb);
    memcpy(st->embed_s[VS_BASE].contents, st->embed_s[VS_OURS].contents,
           emb_sb);
    memcpy(st->embed_z[VS_BASE].contents, st->embed_z[VS_OURS].contents,
           emb_zb);
    memcpy(st->norm_final[VS_BASE].contents, st->norm_final[VS_OURS].contents,
           nw_b);

    const size_t pool_elems = (size_t)NB * Hkv * BS * D;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(LLM_BN_1B_LAYERS, dq, ^(size_t li) {
      const uint32_t l = (uint32_t)li;
      uint64_t ls = tseed + 1000ull * (l + 1u);
      llm_bn_paged_layer_ours *lo = &st->layers_ours[l];
      llm_bn_paged_layer_base *lb = &st->layers_base[l];
      fill_f16_fast(lo->n1.contents, H, ls + 1u, 0.8f, 1.2f);
      fill_f16_fast(lo->n2.contents, H, ls + 2u, 0.8f, 1.2f);
      fill_f16_fast(lo->asub.contents, H, ls + 3u, 0.8f, 1.2f);
      fill_f16_fast(lo->fsub.contents, inter, ls + 4u, 0.8f, 1.2f);
      fill_ternary_and_f16_t(lo->qkv_pos.contents, lo->qkv_neg.contents,
                             lo->qkv_wsum, lb->f16_qkv.contents, st->n_qkv, H,
                             ls + 10u);
      fill_ternary_and_f16_t(lo->o_pos.contents, lo->o_neg.contents, lo->o_wsum,
                             lb->f16_o.contents, H, H, ls + 20u);
      fill_ternary_and_f16_t(lo->gu_pos.contents, lo->gu_neg.contents,
                             lo->gu_wsum, lb->f16_gu.contents, st->n_gu, H,
                             ls + 30u);
      fill_ternary_and_f16_t(lo->dn_pos.contents, lo->dn_neg.contents,
                             lo->dn_wsum, lb->f16_dn.contents, H, inter,
                             ls + 40u);
      memcpy(lb->n1.contents, lo->n1.contents, nw_b);
      memcpy(lb->n2.contents, lo->n2.contents, nw_b);
      memcpy(lb->asub.contents, lo->asub.contents, nw_b);
      memcpy(lb->fsub.contents, lo->fsub.contents, fw_b);

      if (kv_fmt == BM_SDPA_KV_NATIVE) {
          fill_f16_fast(lo->k_cache.contents, pool_elems, ls + 50u, -0.4f,
                        0.4f);
          fill_f16_fast(lo->v_cache.contents, pool_elems, ls + 60u, -0.4f,
                        0.4f);
          memcpy(lb->k_cache.contents, lo->k_cache.contents,
                 st->plan.k_cache_bytes);
          memcpy(lb->v_cache.contents, lo->v_cache.contents,
                 st->plan.v_cache_bytes);
      } else {
          uint16_t *tk = malloc(pool_elems * 2u);
          uint16_t *tv = malloc(pool_elems * 2u);
          if (tk && tv) {
              fill_f16_fast(tk, pool_elems, ls + 50u, -0.4f, 0.4f);
              fill_f16_fast(tv, pool_elems, ls + 60u, -0.4f, 0.4f);
              if (kv_fmt == BM_SDPA_KV_I8) {
                  bm_sdpa_quantize_kv_i8(
                      NB, Hkv, BS, D, kv_gs, kv_hz, tk, lo->k_cache.contents,
                      lo->k_scales.contents,
                      kv_hz ? lo->k_zeros.contents : NULL);
                  bm_sdpa_quantize_kv_i8(
                      NB, Hkv, BS, D, kv_gs, kv_hz, tv, lo->v_cache.contents,
                      lo->v_scales.contents,
                      kv_hz ? lo->v_zeros.contents : NULL);
              } else {
                  bm_sdpa_quantize_kv_q4(
                      NB, Hkv, BS, D, kv_gs, kv_hz, tk, lo->k_cache.contents,
                      lo->k_scales.contents,
                      kv_hz ? lo->k_zeros.contents : NULL);
                  bm_sdpa_quantize_kv_q4(
                      NB, Hkv, BS, D, kv_gs, kv_hz, tv, lo->v_cache.contents,
                      lo->v_scales.contents,
                      kv_hz ? lo->v_zeros.contents : NULL);
              }
              memcpy(lb->k_cache.contents, lo->k_cache.contents,
                     st->plan.k_cache_bytes);
              memcpy(lb->v_cache.contents, lo->v_cache.contents,
                     st->plan.v_cache_bytes);
              memcpy(lb->k_scales.contents, lo->k_scales.contents,
                     st->plan.k_scale_bytes);
              memcpy(lb->v_scales.contents, lo->v_scales.contents,
                     st->plan.v_scale_bytes);
              if (kv_hz) {
                  memcpy(lb->k_zeros.contents, lo->k_zeros.contents,
                         st->plan.k_zero_bytes);
                  memcpy(lb->v_zeros.contents, lo->v_zeros.contents,
                         st->plan.v_zero_bytes);
              }
          }
          free(tk);
          free(tv);
      }
    });

    int32_t *t32 = st->base_tok_i32.contents;
    int32_t *bt32 = st->base_bt_i32.contents;
    float *c32 = st->base_cos32.contents;
    float *s32 = st->base_sin32.contents;
    const uint32_t hd = D / 2u;
    for (uint32_t b = 0u; b < B; b++) {
        t32[b] = (int32_t)st->tokens[b];
        for (uint32_t lb = 0u; lb < MB; lb++) {
            bt32[(size_t)b * MB + lb] =
                (int32_t)st->block_tables[(size_t)b * MB + lb];
        }
        uint32_t pos = st->seq_lens[b] - 1u;
        for (uint32_t j = 0u; j < hd; j++) {
            double invf = pow((double)LLM_BN_1B_THETA, -2.0 * (double)j / D);
            double ang = (double)pos * invf;
            c32[(size_t)b * hd + j] = (float)cos(ang);
            s32[(size_t)b * hd + j] = (float)sin(ang);
        }
    }

    // Shared double-precision 16-layer CPU reference ONCE before timing
    llm_bn_paged_ref_data ref;
    status = compute_paged_ref_f64(st, &ref);
    if (status != BM_OK) {
        free(ref.logits_ref);
        free(ref.ref_argmax);
        llm_bn_paged_release(st);
        snprintf(message, message_size, "%s: failed to compute CPU reference",
                 request->name);
        return status;
    }

    // Prepare ours bm_llm_bitnet paged engine
    status = bm_llm_bitnet_create((__bridge void *)llm_bn_device,
                                  (__bridge void *)llm_bn_queue, &st->desc,
                                  &st->llm, message, message_size);
    if (status == BM_OK) {
        status = bm_llm_bitnet_paged_prepare(st->llm, &st->pdesc, message,
                                             message_size);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        free(ref.ref_argmax);
        llm_bn_paged_release(st);
        return status;
    }
    for (uint32_t l = 0u; l < LLM_BN_1B_LAYERS; l++) {
        const llm_bn_paged_layer_ours *lo = &st->layers_ours[l];
        st->ours_lw[l] = (bm_transformer_bitnet_weights){
            .norm_attn_w = (__bridge void *)lo->n1,
            .norm_ffn_w = (__bridge void *)lo->n2,
            .attn_sub_norm_w = (__bridge void *)lo->asub,
            .ffn_sub_norm_w = (__bridge void *)lo->fsub,
            .qkv_pos = (__bridge void *)lo->qkv_pos,
            .qkv_neg = (__bridge void *)lo->qkv_neg,
            .qkv_wsum = lo->qkv_wsum,
            .qkv_scale = st->sc_h,
            .o_pos = (__bridge void *)lo->o_pos,
            .o_neg = (__bridge void *)lo->o_neg,
            .o_wsum = lo->o_wsum,
            .o_scale = st->sc_h,
            .gate_up_pos = (__bridge void *)lo->gu_pos,
            .gate_up_neg = (__bridge void *)lo->gu_neg,
            .gate_up_wsum = lo->gu_wsum,
            .gate_up_scale = st->sc_h,
            .down_pos = (__bridge void *)lo->dn_pos,
            .down_neg = (__bridge void *)lo->dn_neg,
            .down_wsum = lo->dn_wsum,
            .down_scale = st->sc_i,
        };
        st->ours_kc[l] = (__bridge void *)lo->k_cache;
        st->ours_vc[l] = (__bridge void *)lo->v_cache;
        st->ours_ks[l] = (__bridge void *)lo->k_scales;
        st->ours_vs[l] = (__bridge void *)lo->v_scales;
        st->ours_kz[l] = (__bridge void *)lo->k_zeros;
        st->ours_vz[l] = (__bridge void *)lo->v_zeros;
    }
    st->ours_w = (bm_llm_bitnet_weights){
        .embed_w = (__bridge void *)st->embed_w[VS_OURS],
        .embed_s = (__bridge void *)st->embed_s[VS_OURS],
        .embed_z = (__bridge void *)st->embed_z[VS_OURS],
        .layers = st->ours_lw,
        .norm_final_w = (__bridge void *)st->norm_final[VS_OURS],
        .lm_head_w = (__bridge void *)st->embed_w[VS_OURS],
        .lm_head_s = (__bridge void *)st->embed_s[VS_OURS],
        .lm_head_z = (__bridge void *)st->embed_z[VS_OURS],
    };
    st->ours_kv = (bm_llm_bitnet_paged_kv_cache){
        .k_cache = st->ours_kc,
        .v_cache = st->ours_vc,
        .k_scales = (kv_fmt != BM_SDPA_KV_NATIVE) ? st->ours_ks : NULL,
        .v_scales = (kv_fmt != BM_SDPA_KV_NATIVE) ? st->ours_vs : NULL,
        .k_zeros = kv_hz ? st->ours_kz : NULL,
        .v_zeros = kv_hz ? st->ours_vz : NULL,
        .block_tables = (__bridge void *)st->ours_bt,
        .seq_lens = (__bridge void *)st->ours_sl,
        .pos_offsets = NULL,
    };

    // Build and race all 6 official 16-layer Apple MPSGraph formulations
    build_paged_apple_models(st);

    double cand_ns[LLM_BN_PBASE_COUNT];
    double cand_gpu[LLM_BN_PBASE_COUNT];
    for (int ci = 0; ci < LLM_BN_PBASE_COUNT; ci++) {
        cand_ns[ci] = INFINITY;
        cand_gpu[ci] = 0.0;
        memset(st->logits[VS_BASE].contents, 0, lg_b);
        status = run_paged_base_once(st, (llm_bn_pbase_id)ci, 0, NULL);
        if (status != BM_OK) {
            continue;
        }
        int cpass = 0;
        char ctxt[sizeof pair->check[0]];
        check_paged_side(st, &ref, VS_BASE, &cpass, ctxt, sizeof ctxt);
        if (cpass) {
            double wns = INFINITY, gns = 0.0;
            if (trial_paged_base(st, (llm_bn_pbase_id)ci, 0, &wns, &gns) ==
                BM_OK) {
                cand_ns[ci] = wns;
                cand_gpu[ci] = gns;
            }
        }
    }

    int best = 0;
    double best_ns = INFINITY;
    for (int ci = 0; ci < LLM_BN_PBASE_COUNT; ci++) {
        if (cand_ns[ci] < best_ns) {
            best_ns = cand_ns[ci];
            best = ci;
        }
    }
    st->base_id = (llm_bn_pbase_id)best;
    st->base_gpu_ns = cand_gpu[best];
    if (isfinite(best_ns)) {
        free_unused_paged_apple_models(st);
    }

    // Symmetric MTLSharedEvent spin-wait trial on winning Apple candidate
    double base_ev_ns = INFINITY;
    if (isfinite(best_ns)) {
        status = trial_paged_base(st, st->base_id, 1, &base_ev_ns, NULL);
        if (status != BM_OK) {
            free(ref.logits_ref);
            free(ref.ref_argmax);
            llm_bn_paged_release(st);
            snprintf(message, message_size, "%s: %s event trial failed: %s",
                     request->name, bn_pbase_name(kind, (llm_bn_pbase_id)best),
                     bm_status_str(status));
            return status;
        }
    }
    st->base_use_event = (base_ev_ns < best_ns) ? 1 : 0;

    // Trial ours (waitUntilCompleted vs event-spin) and record GPU duration
    double ours_wait_ns = INFINITY, ours_ev_ns = INFINITY;
    status = trial_paged_ours(st, 1, &ours_wait_ns, &st->ours_gpu_ns);
    if (status == BM_OK) {
        status = trial_paged_ours(st, 0, &ours_ev_ns, NULL);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        free(ref.ref_argmax);
        llm_bn_paged_release(st);
        snprintf(message, message_size, "%s: ours trial failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }
    st->ours_use_wait = (ours_wait_ns < ours_ev_ns) ? 1 : 0;

    // Clean verification runs on both sides
    memset(st->logits[VS_OURS].contents, 0, lg_b);
    memset(st->logits[VS_BASE].contents, 0, lg_b);
    status = run_paged_ours_once(st, st->ours_use_wait, NULL);
    if (status == BM_OK && isfinite(best_ns)) {
        status = run_paged_base_once(st, st->base_id, st->base_use_event, NULL);
    } else if (!isfinite(best_ns)) {
        status = run_paged_base_once(st, LLM_BN_PBASE_FULL_L1, 0, NULL);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        free(ref.ref_argmax);
        llm_bn_paged_release(st);
        snprintf(message, message_size, "%s: verification run failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    if (st->corrupt == VS_OURS) {
        ((uint16_t *)st->logits[VS_OURS].contents)[0] = 0x7e00u;
    } else if (st->corrupt == VS_BASE) {
        ((uint16_t *)st->logits[VS_BASE].contents)[0] = 0x7e00u;
    }

    check_paged_side(st, &ref, VS_OURS, &pair->check_pass[VS_OURS],
                     pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    check_paged_side(st, &ref, VS_BASE, &pair->check_pass[VS_BASE],
                     pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

    free(ref.logits_ref);
    free(ref.ref_argmax);

    // Format trials (< 192 chars) & exact matching base_call for test_vs
    pair->trials[0] = '\0';
    size_t pos_str = 0u;
    for (int ci = 0; ci < LLM_BN_PBASE_COUNT; ci++) {
        if (!isfinite(cand_ns[ci])) {
            continue;
        }
        int n_wr = snprintf(pair->trials + pos_str,
                            sizeof pair->trials - pos_str, "%s%s=%.1f",
                            pos_str == 0u ? "" : " ",
                            bn_pbase_name(kind, (llm_bn_pbase_id)ci),
                            cand_ns[ci]);
        if (n_wr < 0 || (size_t)n_wr >= sizeof pair->trials - pos_str) {
            break;
        }
        pos_str += (size_t)n_wr;
    }
    if (isfinite(base_ev_ns) && pos_str < sizeof pair->trials) {
        snprintf(pair->trials + pos_str, sizeof pair->trials - pos_str,
                 "%s%s.ev=%.1f", pos_str == 0u ? "" : " ",
                 bn_pbase_name(kind, (llm_bn_pbase_id)best), base_ev_ns);
    }
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             bn_pbase_name(kind, (llm_bn_pbase_id)best),
             st->base_use_event ? ".ev" : "");

    const double layer_w_bytes =
        (double)(2u * (qkv_pb + o_pb + gu_pb + dn_pb) + 3u * nw_b + fw_b);
    const double lm_bytes = (double)(emb_wb + emb_sb + emb_zb);
    double kv_bytes_per_tok_head = (double)D * 2.0;
    if (kv_fmt == BM_SDPA_KV_I8) {
        uint32_t ng = D / kv_gs;
        kv_bytes_per_tok_head =
            (double)D + (double)ng * 2.0 + (kv_hz ? (double)ng : 0.0);
    } else if (kv_fmt == BM_SDPA_KV_Q4) {
        uint32_t ng = D / kv_gs;
        kv_bytes_per_tok_head = (double)(D / 2u) + (double)ng * 2.0 +
                                (kv_hz ? (double)ng * 0.5 : 0.0);
    }
    const double kv_bytes = (double)LLM_BN_1B_LAYERS * 2.0 *
                            (double)active_tokens * (double)Hkv *
                            kv_bytes_per_tok_head;
    pair->bytes = (double)LLM_BN_1B_LAYERS * layer_w_bytes + lm_bytes +
                  kv_bytes + (double)nw_b + (double)B * H * 2.0 + (double)lg_b;
    const double layer_flops =
        2.0 * (double)B *
            ((double)H * st->n_qkv + (double)H * H + 3.0 * (double)H * inter) +
        4.0 * (double)LLM_BN_1B_HQ * (double)active_tokens * (double)D;
    pair->flops = (double)LLM_BN_1B_LAYERS * layer_flops +
                  2.0 * (double)B * (double)V * (double)H;
    pair->calls = 1u;
    pair->state = st;
    pair->sample = llm_bn_paged_sample;
    pair->release = llm_bn_paged_release;
    return BM_OK;
}

bm_status vs_llm_bitnet_prepare(const vs_request *request, vs_pair *pair,
                                char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL) {
            return BM_ERR_ARG;
        }
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        if (strcmp(request->name, "llm.bitnet.paged.decode") == 0) {
            return vs_llm_bn_paged_prepare(request, pair, LLM_BN_PAGED_FP16,
                                           message, message_size);
        }
        if (strcmp(request->name, "llm.bitnet.kv8.decode") == 0) {
            return vs_llm_bn_paged_prepare(request, pair, LLM_BN_PAGED_KV8,
                                           message, message_size);
        }
        if (strcmp(request->name, "llm.bitnet.kv4.decode") == 0) {
            return vs_llm_bn_paged_prepare(request, pair, LLM_BN_PAGED_KV4,
                                           message, message_size);
        }
        if (strcmp(request->name, "llm.bitnet.batch.decode") == 0) {
            return vs_llm_bn_paged_prepare(request, pair,
                                           LLM_BN_PAGED_BATCH_KV4, message,
                                           message_size);
        }
        return vs_llm_bitnet_prepare_inner(request, pair, message,
                                           message_size);
    }
}
