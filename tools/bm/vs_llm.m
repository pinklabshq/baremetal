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

#include <baremetal/llm.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

// Complete 16-layer Llama-3.2 1B geometry (tied W4A16 embedding & 128k LM head)
#define LLM_1B_LAYERS 16u
#define LLM_1B_VOCAB 128256u
#define LLM_1B_H 2048u
#define LLM_1B_INTER 8192u
#define LLM_1B_HQ 32u
#define LLM_1B_HKV 8u
#define LLM_1B_D 64u
#define LLM_1B_GS 64u
#define LLM_1B_EPS 1e-5f
#define LLM_1B_THETA 500000.0f

#define LLM_TRIAL_SAMPLES 5
#define LLM_TRIAL_WARM_NS 15000000ull
#define LLM_SPIN_TIMEOUT_NS 15000000000ull
#define LLM_LOGIT_ATOL 2.5e-2
#define LLM_LOGIT_RTOL 2.5e-2

typedef enum llm_base_id {
    LLM_BASE_FULL_L1 = 0,
    LLM_BASE_FULL_L0 = 1,
    LLM_BASE_FULL_EXEC = 2,
    LLM_BASE_STK_L1 = 3,
    LLM_BASE_STK_L0 = 4,
    LLM_BASE_COUNT = 5,
} llm_base_id;

static const char *const llm_base_names[LLM_BASE_COUNT] = {
    "full.l1", "full.l0", "full.exec", "stk.l1", "stk.l0",
};

static id<MTLDevice> llm_device;
static id<MTLCommandQueue> llm_queue;
static id<MTLSharedEvent> llm_event;
static uint64_t llm_signals;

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
    if (llm_device != nil) {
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
    llm_device = dev;
    llm_queue = q;
    llm_event = ev;
    return BM_OK;
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [llm_device newBufferWithLength:bytes > 0u ? bytes : 16u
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

typedef struct llm_layer_bufs {
    id<MTLBuffer> n1;
    id<MTLBuffer> n2;
    id<MTLBuffer> qkv_w;
    id<MTLBuffer> qkv_s;
    id<MTLBuffer> qkv_z;
    id<MTLBuffer> o_w;
    id<MTLBuffer> o_s;
    id<MTLBuffer> o_z;
    id<MTLBuffer> gu_w;
    id<MTLBuffer> gu_s;
    id<MTLBuffer> gu_z;
    id<MTLBuffer> dn_w;
    id<MTLBuffer> dn_s;
    id<MTLBuffer> dn_z;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
} llm_layer_bufs;

typedef struct llm_vs_state {
    int is_prefill;
    bm_llm_w4a16_desc desc;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t pos_offset;
    uint32_t n_qkv;
    uint32_t n_gu;
    int corrupt;

    llm_base_id base_id;
    int base_use_event;
    int ours_gpu_use_wait;
    double base_gpu_ns;
    double ours_gpu_ns;

    uint32_t *tokens;
    uint32_t argmax_out[2];

    // Separate model weights, KV caches, and outputs per side
    id<MTLBuffer> embed_w[2];
    id<MTLBuffer> embed_s[2];
    id<MTLBuffer> embed_z[2];
    id<MTLBuffer> norm_final[2];
    id<MTLBuffer> logits[2];
    llm_layer_bufs layers[2][LLM_1B_LAYERS];

    // Ours engine handles
    bm_llm_w4a16 *llm;
    bm_transformer_w4a16_weights ours_lw[LLM_1B_LAYERS];
    void *ours_k[LLM_1B_LAYERS];
    void *ours_v[LLM_1B_LAYERS];
    bm_llm_w4a16_weights ours_w;
    bm_llm_w4a16_kv_cache ours_kv;

    // Apple MPSGraph auxiliary buffers
    id<MTLBuffer> base_tok_i32;
    id<MTLBuffer> base_cos16;
    id<MTLBuffer> base_sin16;
    id<MTLBuffer> base_argmax;
    id<MTLBuffer> base_ping[2];
    id<MTLBuffer> base_k_new;
    id<MTLBuffer> base_v_new;
    id<MTLBuffer> base_k_hist[LLM_1B_LAYERS];
    id<MTLBuffer> base_v_hist[LLM_1B_LAYERS];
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
} llm_vs_state;

static void llm_release(void *ctx)
{
    llm_vs_state *st = ctx;
    if (st == NULL) {
        return;
    }
    bm_llm_w4a16_free(st->llm);
    free(st->tokens);
    for (int side = 0; side < 2; side++) {
        st->embed_w[side] = nil;
        st->embed_s[side] = nil;
        st->embed_z[side] = nil;
        st->norm_final[side] = nil;
        st->logits[side] = nil;
        for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
            llm_layer_bufs *lb = &st->layers[side][l];
            lb->n1 = nil;
            lb->n2 = nil;
            lb->qkv_w = nil;
            lb->qkv_s = nil;
            lb->qkv_z = nil;
            lb->o_w = nil;
            lb->o_s = nil;
            lb->o_z = nil;
            lb->gu_w = nil;
            lb->gu_s = nil;
            lb->gu_z = nil;
            lb->dn_w = nil;
            lb->dn_s = nil;
            lb->dn_z = nil;
            lb->k_cache = nil;
            lb->v_cache = nil;
        }
    }
    st->base_tok_i32 = nil;
    st->base_cos16 = nil;
    st->base_sin16 = nil;
    st->base_argmax = nil;
    st->base_ping[0] = nil;
    st->base_ping[1] = nil;
    st->base_k_new = nil;
    st->base_v_new = nil;
    st->base_mask = nil;
    for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
        st->base_k_hist[l] = nil;
        st->base_v_hist[l] = nil;
    }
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

static bm_status wait_event_spin(id<MTLCommandBuffer> cb, uint64_t val)
{
    uint64_t deadline = bm_cpu_now_ns() + LLM_SPIN_TIMEOUT_NS;
    while (llm_event.signaledValue < val) {
        if (bm_cpu_now_ns() > deadline) {
            [llm_event waitUntilSignaledValue:val timeoutMS:5000];
            if (llm_event.signaledValue < val) {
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

static bm_status run_base_once(llm_vs_state *st, llm_base_id cand,
                               int use_event, double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [llm_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *cb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        if (cand == LLM_BASE_FULL_EXEC) {
            if (st->full_exec == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->full_exec encodeToCommandBuffer:cb
                                     inputsArray:st->full_exec_in
                                    resultsArray:st->full_exec_out
                             executionDescriptor:nil];
        } else if (cand == LLM_BASE_STK_L1 || cand == LLM_BASE_STK_L0) {
            int opt = (cand == LLM_BASE_STK_L0) ? 1 : 0;
            if (st->stk_emb == nil || st->stk_lay[opt] == nil ||
                st->stk_head == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->stk_emb encodeToCommandBuffer:cb
                                   inputsArray:st->stk_emb_in
                                  resultsArray:st->stk_emb_out
                           executionDescriptor:nil];
            for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
                [st->stk_lay[opt] encodeToCommandBuffer:cb
                                            inputsArray:st->stk_lay_in[opt][l]
                                           resultsArray:st->stk_lay_out[opt][l]
                                    executionDescriptor:nil];
            }
            [st->stk_head encodeToCommandBuffer:cb
                                    inputsArray:st->stk_head_in
                                   resultsArray:st->stk_head_out
                            executionDescriptor:nil];
        } else {
            int is_l0 = (cand == LLM_BASE_FULL_L0) ? 1 : 0;
            [st->full_graph encodeToCommandBuffer:cb
                                            feeds:st->full_feeds
                                 targetOperations:nil
                                resultsDictionary:st->full_results
                              executionDescriptor:is_l0 ? st->exec_l0 : nil];
        }

        if (use_event && gpu_ns_out == NULL) {
            uint64_t val = ++llm_signals;
            [cb encodeSignalEvent:llm_event value:val];
            [cb commit];
            bm_status err = wait_event_spin(cb, val);
            if (err == BM_OK) {
                st->argmax_out[VS_BASE] =
                    (uint32_t)((const int32_t *)st->base_argmax.contents)[0];
            }
            return err;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
        st->argmax_out[VS_BASE] =
            (uint32_t)((const int32_t *)st->base_argmax.contents)[0];
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = combine_gpu_span(raw, cb);
        }
        return BM_OK;
    }
}

static bm_status run_ours_once(llm_vs_state *st, int force_wait,
                               double *gpu_ns_out)
{
    double dummy = 0.0;
    double *gptr =
        gpu_ns_out != NULL ? gpu_ns_out : (force_wait ? &dummy : NULL);
    return bm_llm_w4a16_forward(
        st->llm, &st->ours_w, &st->ours_kv, st->tokens, st->seq_q,
        st->pos_offset, 1, (__bridge void *)st->logits[VS_OURS],
        &st->argmax_out[VS_OURS], BM_LLM_AUTO, gptr);
}

static bm_status llm_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    llm_vs_state *st = ctx;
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
// Fast parallel double-precision 16-layer CPU reference (chunked cblas_dgemm)
// ---------------------------------------------------------------------------

static void dequant_rows_f64_par(const uint8_t *w, const uint16_t *sc,
                                 const uint8_t *z, uint32_t r0, uint32_t rcnt,
                                 uint32_t k, uint32_t gs, double *out)
{
    const uint32_t ng = k / gs;
    const uint32_t k_half = k / 2u;
    dispatch_apply(rcnt,
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t ri) {
                     uint32_t r = r0 + (uint32_t)ri;
                     const uint8_t *wr = w + (size_t)r * k_half;
                     const uint16_t *sr = sc + (size_t)r * ng;
                     double *dr = out + ri * k;
                     for (uint32_t g = 0u; g < ng; g++) {
                         _Float16 s16;
                         memcpy(&s16, &sr[g], 2);
                         size_t zi = (size_t)r * ng + g;
                         int zp = (zi & 1u) ? ((z[zi >> 1] >> 4) & 0xFu)
                                            : (z[zi >> 1] & 0xFu);
                         uint32_t k0 = g * gs;
                         for (uint32_t j = 0u; j < gs; j += 2u) {
                             uint8_t b = wr[(k0 + j) >> 1];
                             int q0 = b & 0xFu;
                             int q1 = (b >> 4) & 0xFu;
                             dr[k0 + j] = (double)(s16 * (_Float16)(q0 - zp));
                             dr[k0 + j + 1u] =
                                 (double)(s16 * (_Float16)(q1 - zp));
                         }
                     }
                   });
}

static bm_status w4_matmul_f64_fast(const double *a, uint32_t m, uint32_t n,
                                    uint32_t k, uint32_t gs, const uint8_t *w,
                                    const uint16_t *sc, const uint8_t *z,
                                    double *c, double *wbuf, uint32_t chunk)
{
    for (uint32_t r = 0u; r < n; r += chunk) {
        uint32_t rc = (r + chunk <= n) ? chunk : (n - r);
        dequant_rows_f64_par(w, sc, z, r, rc, k, gs, wbuf);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)rc,
                    (int)k, 1.0, a, (int)k, wbuf, (int)k, 0.0, c + r, (int)n);
    }
    return BM_OK;
}

typedef struct llm_ref_data {
    double *logits_ref;
    uint32_t ref_argmax;
} llm_ref_data;

static bm_status compute_ref_f64(const llm_vs_state *st, llm_ref_data *ref)
{
    memset(ref, 0, sizeof *ref);
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t H = LLM_1B_H;
    const uint32_t inter = LLM_1B_INTER;
    const uint32_t Hq = LLM_1B_HQ;
    const uint32_t Hkv = LLM_1B_HKV;
    const uint32_t D = LLM_1B_D;
    const uint32_t hd = D / 2u;
    const uint32_t gs = LLM_1B_GS;
    const uint32_t V = LLM_1B_VOCAB;
    const uint32_t ng_h = H / gs;
    const uint32_t chunk = 1024u;

    ref->logits_ref = malloc((size_t)V * sizeof(double));
    double *h_cur = malloc((size_t)M * H * sizeof(double));
    double *h_nxt = malloc((size_t)M * H * sizeof(double));
    double *h1 = malloc((size_t)M * H * sizeof(double));
    double *qkv = malloc((size_t)M * st->n_qkv * sizeof(double));
    double *q_rot = malloc((size_t)Hq * M * D * sizeof(double));
    double *k_full = malloc((size_t)Hkv * C * D * sizeof(double));
    double *v_full = malloc((size_t)Hkv * C * D * sizeof(double));
    double *attn = malloc((size_t)M * H * sizeof(double));
    double *o_out = malloc((size_t)M * H * sizeof(double));
    double *res_mid = malloc((size_t)M * H * sizeof(double));
    double *gu = malloc((size_t)M * st->n_gu * sizeof(double));
    double *ffn = malloc((size_t)M * inter * sizeof(double));
    double *dn_out = malloc((size_t)M * H * sizeof(double));
    double *wbuf = malloc((size_t)chunk * inter * sizeof(double));
    if (!ref->logits_ref || !h_cur || !h_nxt || !h1 || !qkv || !q_rot ||
        !k_full || !v_full || !attn || !o_out || !res_mid || !gu || !ffn ||
        !dn_out || !wbuf) {
        free(h_cur);
        free(h_nxt);
        free(h1);
        free(qkv);
        free(q_rot);
        free(k_full);
        free(v_full);
        free(attn);
        free(o_out);
        free(res_mid);
        free(gu);
        free(ffn);
        free(dn_out);
        free(wbuf);
        return BM_ERR_MEMORY;
    }

    // 1. W4A16 embedding gather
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

    double *cos_tbl = malloc((size_t)M * hd * sizeof(double));
    double *sin_tbl = malloc((size_t)M * hd * sizeof(double));
    if (!cos_tbl || !sin_tbl) {
        free(cos_tbl);
        free(sin_tbl);
        free(h_cur);
        free(h_nxt);
        free(h1);
        free(qkv);
        free(q_rot);
        free(k_full);
        free(v_full);
        free(attn);
        free(o_out);
        free(res_mid);
        free(gu);
        free(ffn);
        free(dn_out);
        free(wbuf);
        return BM_ERR_MEMORY;
    }
    for (uint32_t j = 0u; j < hd; j++) {
        double invf = pow((double)LLM_1B_THETA, -2.0 * (double)j / (double)D);
        for (uint32_t s = 0u; s < M; s++) {
            double ang = (double)(pos + s) * invf;
            cos_tbl[(size_t)s * hd + j] = cos(ang);
            sin_tbl[(size_t)s * hd + j] = sin(ang);
        }
    }

    // 2. All 16 Transformer layers
    const double sc_att = 1.0 / sqrt((double)D);
    const uint32_t g_ratio = Hq / Hkv;
    const uint32_t n_qkv = st->n_qkv;
    const uint32_t n_gu = st->n_gu;
    const uint32_t kv_dim = Hkv * D;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
        const llm_layer_bufs *lb = &st->layers[VS_OURS][l];
        const uint16_t *n1p = lb->n1.contents;
        const uint16_t *n2p = lb->n2.contents;

        for (uint32_t r = 0u; r < M; r++) {
            const double *xr = h_cur + (size_t)r * H;
            double *hr = h1 + (size_t)r * H;
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                ss += xr[j] * xr[j];
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)LLM_1B_EPS);
            for (uint32_t j = 0u; j < H; j++) {
                hr[j] = xr[j] * inv * (double)f16_to_f32(n1p[j]);
            }
        }

        w4_matmul_f64_fast(h1, M, n_qkv, H, gs, lb->qkv_w.contents,
                           lb->qkv_s.contents, lb->qkv_z.contents, qkv, wbuf,
                           chunk);

        // Rotate Q and build full KV cache (history + rotated K_new + V_new)
        const uint16_t *kinit = lb->k_cache.contents;
        const uint16_t *vinit = lb->v_cache.contents;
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

        w4_matmul_f64_fast(attn, M, H, H, gs, lb->o_w.contents,
                           lb->o_s.contents, lb->o_z.contents, o_out, wbuf,
                           chunk);

        for (uint32_t r = 0u; r < M; r++) {
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                double v = h_cur[(size_t)r * H + j] + o_out[(size_t)r * H + j];
                res_mid[(size_t)r * H + j] = v;
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)LLM_1B_EPS);
            for (uint32_t j = 0u; j < H; j++) {
                h1[(size_t)r * H + j] = res_mid[(size_t)r * H + j] * inv *
                                        (double)f16_to_f32(n2p[j]);
            }
        }

        w4_matmul_f64_fast(h1, M, n_gu, H, gs, lb->gu_w.contents,
                           lb->gu_s.contents, lb->gu_z.contents, gu, wbuf,
                           chunk);

        for (uint32_t r = 0u; r < M; r++) {
            const double *gr = gu + (size_t)r * n_gu;
            const double *ur = gr + inter;
            double *fr = ffn + (size_t)r * inter;
            for (uint32_t j = 0u; j < inter; j++) {
                fr[j] = (gr[j] / (1.0 + exp(-gr[j]))) * ur[j];
            }
        }

        w4_matmul_f64_fast(ffn, M, H, inter, gs, lb->dn_w.contents,
                           lb->dn_s.contents, lb->dn_z.contents, dn_out, wbuf,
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
    const uint16_t *nfp = st->norm_final[VS_OURS].contents;
    double ss = 0.0;
    for (uint32_t j = 0u; j < H; j++) {
        ss += last_h[j] * last_h[j];
    }
    double inv = 1.0 / sqrt(ss / (double)H + (double)LLM_1B_EPS);
    for (uint32_t j = 0u; j < H; j++) {
        h1[j] = last_h[j] * inv * (double)f16_to_f32(nfp[j]);
    }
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
    free(qkv);
    free(q_rot);
    free(k_full);
    free(v_full);
    free(attn);
    free(o_out);
    free(res_mid);
    free(gu);
    free(ffn);
    free(dn_out);
    free(wbuf);
    return BM_OK;
}

static void check_side(const llm_vs_state *st, const llm_ref_data *ref,
                       int side, int *pass_out, char *text, size_t size)
{
    const uint32_t V = LLM_1B_VOCAB;
    const uint16_t *lp = st->logits[side].contents;
    uint64_t failed = 0u;
    double max_err = 0.0;
    double tol_at_max = 0.0;
    float best_v = -INFINITY;
    uint32_t cpu_argmax = 0u;

    for (uint32_t j = 0u; j < V; j++) {
        float gv = f16_to_f32(lp[j]);
        double err = fabs((double)gv - ref->logits_ref[j]);
        double tol = LLM_LOGIT_ATOL + LLM_LOGIT_RTOL * fabs(ref->logits_ref[j]);
        if (!isfinite(gv) || !isfinite(ref->logits_ref[j]) || !isfinite(err) ||
            err > tol) {
            failed++;
        }
        if (isfinite(err) && err >= max_err) {
            max_err = err;
            tol_at_max = tol;
        }
        if (isfinite(gv) && (j == 0u || gv > best_v)) {
            best_v = gv;
            cpu_argmax = j;
        }
    }

    const uint32_t got_arg = st->argmax_out[side];
    int arg_exact_gpu = (got_arg == cpu_argmax && got_arg < V);
    double ref_best = ref->logits_ref[ref->ref_argmax];
    double ref_got = (got_arg < V) ? ref->logits_ref[got_arg] : -INFINITY;
    double arg_tol = 2.0 * (LLM_LOGIT_ATOL + LLM_LOGIT_RTOL * fabs(ref_best));
    int arg_ok = arg_exact_gpu && (ref_best - ref_got <= arg_tol);
    if (!arg_ok) {
        failed++;
    }

    *pass_out = (failed == 0u);
    double gns = (side == VS_BASE) ? st->base_gpu_ns : st->ours_gpu_ns;
    snprintf(text, size,
             "v=%u failed=%llu max_err=%.3g tol=%.3g arg=%u/%u gpu_ns=%.1f", V,
             (unsigned long long)failed, max_err, tol_at_max, got_arg,
             ref->ref_argmax, gns);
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

static MPSGraphTensor *mps_w4_proj(MPSGraph *g, MPSGraphTensor *a,
                                   MPSGraphTensor *w, MPSGraphTensor *s,
                                   MPSGraphTensor *z)
{
    MPSGraphTensor *wd = [g dequantizeTensor:w
                                 scaleTensor:s
                             zeroPointTensor:z
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
    MPSGraphTensor *wt =
        [g transposeTensor:wd dimension:0 withDimension:1 name:nil];
    return [g matrixMultiplicationWithPrimaryTensor:a
                                    secondaryTensor:wt
                                               name:nil];
}

static MPSGraphTensor *mps_rope_half(MPSGraph *g, MPSGraphTensor *x4,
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
    return [g concatTensors:@[ y1, y2 ] dimension:3 name:nil];
}

static MPSGraphTensor *mps_transformer_layer_ops(
    MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *tn1, MPSGraphTensor *tn2,
    MPSGraphTensor *tcos, MPSGraphTensor *tsin, MPSGraphTensor *twqkv,
    MPSGraphTensor *tsqkv, MPSGraphTensor *tzqkv, MPSGraphTensor *tkh,
    MPSGraphTensor *tvh, MPSGraphTensor *tmask, MPSGraphTensor *two,
    MPSGraphTensor *tso, MPSGraphTensor *tzo, MPSGraphTensor *twgu,
    MPSGraphTensor *tsgu, MPSGraphTensor *tzgu, MPSGraphTensor *twd,
    MPSGraphTensor *tsd, MPSGraphTensor *tzd, uint32_t M,
    MPSGraphTensor *__autoreleasing *kr_out,
    MPSGraphTensor *__autoreleasing *v4_out)
{
    const uint32_t H = LLM_1B_H;
    const uint32_t inter = LLM_1B_INTER;
    const uint32_t Hq = LLM_1B_HQ;
    const uint32_t Hkv = LLM_1B_HKV;
    const uint32_t D = LLM_1B_D;

    MPSGraphTensor *xf = [g castTensor:x toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *h1 = [g
        castTensor:mps_rmsnorm(
                       g, xf,
                       [g castTensor:tn1 toType:MPSDataTypeFloat32 name:nil],
                       LLM_1B_EPS)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *qkv = mps_w4_proj(g, h1, twqkv, tsqkv, tzqkv);
    MPSGraphTensor *qf =
        [g sliceTensor:qkv dimension:1 start:0 length:H name:nil];
    MPSGraphTensor *kf =
        [g sliceTensor:qkv dimension:1 start:H length:Hkv * D name:nil];
    MPSGraphTensor *vf = [g sliceTensor:qkv
                              dimension:1
                                  start:H + Hkv * D
                                 length:Hkv * D
                                   name:nil];
    MPSGraphTensor *q4 =
        [g transposeTensor:[g reshapeTensor:qf
                                  withShape:@[ @1, @(M), @(Hq), @(D) ]
                                       name:nil]
                 dimension:1
             withDimension:2
                      name:nil];
    MPSGraphTensor *k4 =
        [g transposeTensor:[g reshapeTensor:kf
                                  withShape:@[ @1, @(M), @(Hkv), @(D) ]
                                       name:nil]
                 dimension:1
             withDimension:2
                      name:nil];
    MPSGraphTensor *v4 =
        [g transposeTensor:[g reshapeTensor:vf
                                  withShape:@[ @1, @(M), @(Hkv), @(D) ]
                                       name:nil]
                 dimension:1
             withDimension:2
                      name:nil];
    MPSGraphTensor *qr = mps_rope_half(g, q4, tcos, tsin, D / 2u);
    MPSGraphTensor *kr = mps_rope_half(g, k4, tcos, tsin, D / 2u);
    if (kr_out != NULL) {
        *kr_out = kr;
    }
    if (v4_out != NULL) {
        *v4_out = v4;
    }

    MPSGraphTensor *ka = kr, *va = v4;
    if (tkh != nil && tvh != nil) {
        ka = [g concatTensors:@[ tkh, kr ] dimension:2 name:nil];
        va = [g concatTensors:@[ tvh, v4 ] dimension:2 name:nil];
    }

    MPSGraphTensor *att4 = nil;
    if (M > 1u) {
        if (@available(macOS 27.0, *)) {
            MPSGraphSDPADescriptor *sd = [MPSGraphSDPADescriptor new];
            sd.scale = 1.0f / sqrtf((float)D);
            sd.isCausal = YES;
            att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                     keyTensor:ka
                                                   valueTensor:va
                                                    descriptor:sd
                                                          name:nil];
        } else {
            att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                     keyTensor:ka
                                                   valueTensor:va
                                                    maskTensor:tmask
                                                         scale:1.0f /
                                                               sqrtf((float)D)
                                                          name:nil];
        }
    } else {
        att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                 keyTensor:ka
                                               valueTensor:va
                                                maskTensor:nil
                                                     scale:1.0f / sqrtf((float)D)
                                                      name:nil];
    }

    MPSGraphTensor *att_flat =
        [g reshapeTensor:[g transposeTensor:att4
                                  dimension:1
                              withDimension:2
                                       name:nil]
               withShape:@[ @(M), @(H) ]
                    name:nil];
    MPSGraphTensor *oo = mps_w4_proj(g, att_flat, two, tso, tzo);
    MPSGraphTensor *rf = [g
        additionWithPrimaryTensor:xf
                  secondaryTensor:[g castTensor:oo
                                         toType:MPSDataTypeFloat32
                                           name:nil]
                             name:nil];
    MPSGraphTensor *h2 = [g
        castTensor:mps_rmsnorm(
                       g, rf,
                       [g castTensor:tn2 toType:MPSDataTypeFloat32 name:nil],
                       LLM_1B_EPS)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *gu = mps_w4_proj(g, h2, twgu, tsgu, tzgu);
    MPSGraphTensor *gt =
        [g castTensor:[g sliceTensor:gu dimension:1 start:0 length:inter name:nil]
               toType:MPSDataTypeFloat32
                 name:nil];
    MPSGraphTensor *ut = [g
        castTensor:[g sliceTensor:gu dimension:1 start:inter length:inter name:nil]
            toType:MPSDataTypeFloat32
              name:nil];
    MPSGraphTensor *silu =
        [g multiplicationWithPrimaryTensor:gt
                           secondaryTensor:[g sigmoidWithTensor:gt name:nil]
                                      name:nil];
    MPSGraphTensor *ffn =
        [g castTensor:[g multiplicationWithPrimaryTensor:silu
                                         secondaryTensor:ut
                                                    name:nil]
               toType:MPSDataTypeFloat16
                 name:nil];
    MPSGraphTensor *dn = mps_w4_proj(g, ffn, twd, tsd, tzd);
    return [g
        castTensor:[g additionWithPrimaryTensor:rf
                                secondaryTensor:[g castTensor:dn
                                                       toType:MPSDataTypeFloat32
                                                         name:nil]
                                           name:nil]
            toType:MPSDataTypeFloat16
              name:nil];
}

static int map_exec_io(MPSGraphExecutable *exec, NSDictionary *feed_map,
                       NSDictionary *res_map,
                       NSArray<MPSGraphTensorData *> *__strong *in_out,
                       NSArray<MPSGraphTensorData *> *__strong *out_out)
{
    NSMutableArray<MPSGraphTensorData *> *ins = [NSMutableArray new];
    for (MPSGraphTensor *ft in exec.feedTensors) {
        MPSGraphTensorData *td = feed_map[ft];
        if (td == nil) {
            return 0;
        }
        [ins addObject:td];
    }
    NSMutableArray<MPSGraphTensorData *> *outs = [NSMutableArray new];
    for (MPSGraphTensor *tt in exec.targetTensors) {
        MPSGraphTensorData *td = res_map[tt];
        if (td == nil) {
            return 0;
        }
        [outs addObject:td];
    }
    *in_out = ins;
    *out_out = outs;
    return 1;
}

static void build_apple_models(llm_vs_state *st)
{
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t H = LLM_1B_H;
    const uint32_t inter = LLM_1B_INTER;
    const uint32_t Hkv = LLM_1B_HKV;
    const uint32_t D = LLM_1B_D;
    const uint32_t gs = LLM_1B_GS;
    const uint32_t V = LLM_1B_VOCAB;
    const uint32_t n_qkv = st->n_qkv;
    const uint32_t n_gu = st->n_gu;

    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:llm_device];
    MPSGraphCompilationDescriptor *cd1 = [MPSGraphCompilationDescriptor new];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [MPSGraphCompilationDescriptor new];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->exec_l0 = [MPSGraphExecutionDescriptor new];
    st->exec_l0.compilationDescriptor = cd0;

    // -----------------------------------------------------------------------
    // A. Monolithic single 16-layer MPSGraph (full.l1, full.l0, full.exec)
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
                        dataType:MPSDataTypeFloat16
                            name:@"cos"];
    MPSGraphTensor *fsin =
        [gf placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                        dataType:MPSDataTypeFloat16
                            name:@"sin"];
    af(fti, st->base_tok_i32, @[ @(M) ], MPSDataTypeInt32);
    af(few8, st->embed_w[VS_BASE], @[ @(V), @(H / 2u) ], MPSDataTypeUInt8);
    af(fes, st->embed_s[VS_BASE], @[ @(V), @(H / gs) ], MPSDataTypeFloat16);
    af(fez8, st->embed_z[VS_BASE], @[ @(V), @(H / (2u * gs)) ],
       MPSDataTypeUInt8);
    af(flw4, st->embed_w[VS_BASE], @[ @(V), @(H) ], MPSDataTypeUInt4);
    af(flz4, st->embed_z[VS_BASE], @[ @(V), @(H / gs) ], MPSDataTypeUInt4);
    af(fcos, st->base_cos16, @[ @1, @1, @(M), @(D / 2u) ], MPSDataTypeFloat16);
    af(fsin, st->base_sin16, @[ @1, @1, @(M), @(D / 2u) ], MPSDataTypeFloat16);

    MPSGraphTensor *fmask = nil;
    if (st->base_mask != nil) {
        fmask = [gf placeholderWithShape:@[ @1, @1, @(M), @(C) ]
                                dataType:MPSDataTypeFloat16
                                    name:@"mask"];
        af(fmask, st->base_mask, @[ @1, @1, @(M), @(C) ], MPSDataTypeFloat16);
    }

    MPSGraphTensor *cur =
        mps_embed_w4_u8(gf, fti, few8, fes, fez8, M, H, gs);
    for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
        const llm_layer_bufs *lb = &st->layers[VS_BASE][l];
        MPSGraphTensor *tn1 = [gf placeholderWithShape:@[ @1, @(H) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *tn2 = [gf placeholderWithShape:@[ @1, @(H) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *twqkv = [gf placeholderWithShape:@[ @(n_qkv), @(H) ]
                                                dataType:MPSDataTypeUInt4
                                                    name:nil];
        MPSGraphTensor *tsqkv =
            [gf placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                            dataType:MPSDataTypeFloat16
                                name:nil];
        MPSGraphTensor *tzqkv =
            [gf placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                            dataType:MPSDataTypeUInt4
                                name:nil];
        MPSGraphTensor *two = [gf placeholderWithShape:@[ @(H), @(H) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:nil];
        MPSGraphTensor *tso = [gf placeholderWithShape:@[ @(H), @(H / gs) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *tzo = [gf placeholderWithShape:@[ @(H), @(H / gs) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:nil];
        MPSGraphTensor *twgu = [gf placeholderWithShape:@[ @(n_gu), @(H) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:nil];
        MPSGraphTensor *tsgu = [gf placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                               dataType:MPSDataTypeFloat16
                                                   name:nil];
        MPSGraphTensor *tzgu = [gf placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:nil];
        MPSGraphTensor *twd = [gf placeholderWithShape:@[ @(H), @(inter) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:nil];
        MPSGraphTensor *tsd =
            [gf placeholderWithShape:@[ @(H), @(inter / gs) ]
                            dataType:MPSDataTypeFloat16
                                name:nil];
        MPSGraphTensor *tzd = [gf placeholderWithShape:@[ @(H), @(inter / gs) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:nil];
        af(tn1, lb->n1, @[ @1, @(H) ], MPSDataTypeFloat16);
        af(tn2, lb->n2, @[ @1, @(H) ], MPSDataTypeFloat16);
        af(twqkv, lb->qkv_w, @[ @(n_qkv), @(H) ], MPSDataTypeUInt4);
        af(tsqkv, lb->qkv_s, @[ @(n_qkv), @(H / gs) ], MPSDataTypeFloat16);
        af(tzqkv, lb->qkv_z, @[ @(n_qkv), @(H / gs) ], MPSDataTypeUInt4);
        af(two, lb->o_w, @[ @(H), @(H) ], MPSDataTypeUInt4);
        af(tso, lb->o_s, @[ @(H), @(H / gs) ], MPSDataTypeFloat16);
        af(tzo, lb->o_z, @[ @(H), @(H / gs) ], MPSDataTypeUInt4);
        af(twgu, lb->gu_w, @[ @(n_gu), @(H) ], MPSDataTypeUInt4);
        af(tsgu, lb->gu_s, @[ @(n_gu), @(H / gs) ], MPSDataTypeFloat16);
        af(tzgu, lb->gu_z, @[ @(n_gu), @(H / gs) ], MPSDataTypeUInt4);
        af(twd, lb->dn_w, @[ @(H), @(inter) ], MPSDataTypeUInt4);
        af(tsd, lb->dn_s, @[ @(H), @(inter / gs) ], MPSDataTypeFloat16);
        af(tzd, lb->dn_z, @[ @(H), @(inter / gs) ], MPSDataTypeUInt4);

        MPSGraphTensor *tkh = nil, *tvh = nil;
        if (pos > 0u) {
            tkh = [gf placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                                  dataType:MPSDataTypeFloat16
                                      name:nil];
            tvh = [gf placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                                  dataType:MPSDataTypeFloat16
                                      name:nil];
            af(tkh, st->base_k_hist[l], @[ @1, @(Hkv), @(pos), @(D) ],
               MPSDataTypeFloat16);
            af(tvh, st->base_v_hist[l], @[ @1, @(Hkv), @(pos), @(D) ],
               MPSDataTypeFloat16);
        }
        cur = mps_transformer_layer_ops(gf, cur, tn1, tn2, fcos, fsin, twqkv,
                                        tsqkv, tzqkv, tkh, tvh, fmask, two, tso,
                                        tzo, twgu, tsgu, tzgu, twd, tsd, tzd, M,
                                        NULL, NULL);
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
                       LLM_1B_EPS)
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
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_cos16
                                                shape:@[ @1, @1, @(M), @(D / 2u) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_sin =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_sin16
                                                shape:@[ @1, @1, @(M), @(D / 2u) ]
                                             dataType:MPSDataTypeFloat16];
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

    // B2. Single reusable Transformer layer exec (compiled at L1 & L0)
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
    MPSGraphTensor *lcos =
        [gl placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                        dataType:MPSDataTypeFloat16
                            name:@"cos"];
    MPSGraphTensor *lsin =
        [gl placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                        dataType:MPSDataTypeFloat16
                            name:@"sin"];
    MPSGraphTensor *lwqkv = [gl placeholderWithShape:@[ @(n_qkv), @(H) ]
                                            dataType:MPSDataTypeUInt4
                                                name:@"wqkv"];
    MPSGraphTensor *lsqkv = [gl placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                            dataType:MPSDataTypeFloat16
                                                name:@"sqkv"];
    MPSGraphTensor *lzqkv = [gl placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                            dataType:MPSDataTypeUInt4
                                                name:@"zqkv"];
    MPSGraphTensor *lwo = [gl placeholderWithShape:@[ @(H), @(H) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"wo"];
    MPSGraphTensor *lso = [gl placeholderWithShape:@[ @(H), @(H / gs) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"so"];
    MPSGraphTensor *lzo = [gl placeholderWithShape:@[ @(H), @(H / gs) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"zo"];
    MPSGraphTensor *lwgu = [gl placeholderWithShape:@[ @(n_gu), @(H) ]
                                           dataType:MPSDataTypeUInt4
                                               name:@"wgu"];
    MPSGraphTensor *lsgu = [gl placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                           dataType:MPSDataTypeFloat16
                                               name:@"sgu"];
    MPSGraphTensor *lzgu = [gl placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                           dataType:MPSDataTypeUInt4
                                               name:@"zgu"];
    MPSGraphTensor *lwd = [gl placeholderWithShape:@[ @(H), @(inter) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"wd"];
    MPSGraphTensor *lsd = [gl placeholderWithShape:@[ @(H), @(inter / gs) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"sd"];
    MPSGraphTensor *lzd = [gl placeholderWithShape:@[ @(H), @(inter / gs) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"zd"];
    NSMutableDictionary *l_ft = [@{
        lx : [[MPSGraphShapedType alloc] initWithShape:@[ @(M), @(H) ]
                                              dataType:MPSDataTypeFloat16],
        ln1 : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ]
                                               dataType:MPSDataTypeFloat16],
        ln2 : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ]
                                               dataType:MPSDataTypeFloat16],
        lcos : [[MPSGraphShapedType alloc]
            initWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                 dataType:MPSDataTypeFloat16],
        lsin : [[MPSGraphShapedType alloc]
            initWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                 dataType:MPSDataTypeFloat16],
        lwqkv : [[MPSGraphShapedType alloc] initWithShape:@[ @(n_qkv), @(H) ]
                                                 dataType:MPSDataTypeUInt4],
        lsqkv :
            [[MPSGraphShapedType alloc] initWithShape:@[ @(n_qkv), @(H / gs) ]
                                             dataType:MPSDataTypeFloat16],
        lzqkv :
            [[MPSGraphShapedType alloc] initWithShape:@[ @(n_qkv), @(H / gs) ]
                                             dataType:MPSDataTypeUInt4],
        lwo : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(H) ]
                                               dataType:MPSDataTypeUInt4],
        lso : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(H / gs) ]
                                               dataType:MPSDataTypeFloat16],
        lzo : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(H / gs) ]
                                               dataType:MPSDataTypeUInt4],
        lwgu : [[MPSGraphShapedType alloc] initWithShape:@[ @(n_gu), @(H) ]
                                                dataType:MPSDataTypeUInt4],
        lsgu : [[MPSGraphShapedType alloc] initWithShape:@[ @(n_gu), @(H / gs) ]
                                                dataType:MPSDataTypeFloat16],
        lzgu : [[MPSGraphShapedType alloc] initWithShape:@[ @(n_gu), @(H / gs) ]
                                                dataType:MPSDataTypeUInt4],
        lwd : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(inter) ]
                                               dataType:MPSDataTypeUInt4],
        lsd : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(inter / gs) ]
                                               dataType:MPSDataTypeFloat16],
        lzd : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(inter / gs) ]
                                               dataType:MPSDataTypeUInt4],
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
    MPSGraphTensor *lyout = mps_transformer_layer_ops(
        gl, lx, ln1, ln2, lcos, lsin, lwqkv, lsqkv, lzqkv, lkh, lvh, lmask, lwo,
        lso, lzo, lwgu, lsgu, lzgu, lwd, lsd, lzd, M, &lkr, &lv4);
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
        NSMutableArray *all_in = [NSMutableArray arrayWithCapacity:LLM_1B_LAYERS];
        NSMutableArray *all_out =
            [NSMutableArray arrayWithCapacity:LLM_1B_LAYERS];
        int ok = 1;
        for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
            const llm_layer_bufs *lb = &st->layers[VS_BASE][l];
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
                lcos : td_cos,
                lsin : td_sin,
                lwqkv : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->qkv_w
                                shape:@[ @(n_qkv), @(H) ]
                             dataType:MPSDataTypeUInt4],
                lsqkv : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->qkv_s
                                shape:@[ @(n_qkv), @(H / gs) ]
                             dataType:MPSDataTypeFloat16],
                lzqkv : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->qkv_z
                                shape:@[ @(n_qkv), @(H / gs) ]
                             dataType:MPSDataTypeUInt4],
                lwo : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->o_w
                                shape:@[ @(H), @(H) ]
                             dataType:MPSDataTypeUInt4],
                lso : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->o_s
                                shape:@[ @(H), @(H / gs) ]
                             dataType:MPSDataTypeFloat16],
                lzo : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->o_z
                                shape:@[ @(H), @(H / gs) ]
                             dataType:MPSDataTypeUInt4],
                lwgu : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->gu_w
                                shape:@[ @(n_gu), @(H) ]
                             dataType:MPSDataTypeUInt4],
                lsgu : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->gu_s
                                shape:@[ @(n_gu), @(H / gs) ]
                             dataType:MPSDataTypeFloat16],
                lzgu : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->gu_z
                                shape:@[ @(n_gu), @(H / gs) ]
                             dataType:MPSDataTypeUInt4],
                lwd : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->dn_w
                                shape:@[ @(H), @(inter) ]
                             dataType:MPSDataTypeUInt4],
                lsd : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->dn_s
                                shape:@[ @(H), @(inter / gs) ]
                             dataType:MPSDataTypeFloat16],
                lzd : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:lb->dn_z
                                shape:@[ @(H), @(inter / gs) ]
                             dataType:MPSDataTypeUInt4],
            } mutableCopy];
            if (pos > 0u) {
                lm[lkh] = [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->base_k_hist[l]
                                shape:@[ @1, @(Hkv), @(pos), @(D) ]
                             dataType:MPSDataTypeFloat16];
                lm[lvh] = [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->base_v_hist[l]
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
                       LLM_1B_EPS)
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
            hx : td_p[LLM_1B_LAYERS & 1u],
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

static bm_status trial_base(llm_vs_state *st, llm_base_id cand, int use_event,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 2 || warmed < LLM_TRIAL_WARM_NS; w++) {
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
    double walls[LLM_TRIAL_SAMPLES];
    double gpus[LLM_TRIAL_SAMPLES];
    for (int i = 0; i < LLM_TRIAL_SAMPLES; i++) {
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
    qsort(walls, LLM_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[LLM_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, LLM_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[LLM_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_ours(llm_vs_state *st, int force_wait,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 3 || warmed < LLM_TRIAL_WARM_NS; w++) {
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
    double walls[LLM_TRIAL_SAMPLES];
    double gpus[LLM_TRIAL_SAMPLES];
    for (int i = 0; i < LLM_TRIAL_SAMPLES; i++) {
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
    qsort(walls, LLM_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[LLM_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, LLM_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[LLM_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Paged & Quantized (Int8 / Q4) & Continuous-Batching 16L Llama-3.2 1B cases
// ---------------------------------------------------------------------------

#define LLM_PAGED_BS 32u

typedef enum llm_paged_kind {
    LLM_PAGED_FP16 = 0,
    LLM_PAGED_KV8 = 1,
    LLM_PAGED_KV4 = 2,
    LLM_PAGED_BATCH_KV4 = 3,
} llm_paged_kind;

typedef enum llm_pbase_id {
    LLM_PBASE_FULL_L1 = 0,
    LLM_PBASE_FULL_L0 = 1,
    LLM_PBASE_FULL_EXEC = 2,
    LLM_PBASE_STK_L1 = 3,
    LLM_PBASE_STK_L0 = 4,
    LLM_PBASE_STK_ALT = 5, // stk.gnd (FP16/Q4) or stk.dqg (Int8)
    LLM_PBASE_COUNT = 6,
} llm_pbase_id;

typedef struct llm_paged_layer_bufs {
    id<MTLBuffer> n1;
    id<MTLBuffer> n2;
    id<MTLBuffer> qkv_w;
    id<MTLBuffer> qkv_s;
    id<MTLBuffer> qkv_z;
    id<MTLBuffer> o_w;
    id<MTLBuffer> o_s;
    id<MTLBuffer> o_z;
    id<MTLBuffer> gu_w;
    id<MTLBuffer> gu_s;
    id<MTLBuffer> gu_z;
    id<MTLBuffer> dn_w;
    id<MTLBuffer> dn_s;
    id<MTLBuffer> dn_z;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
    id<MTLBuffer> k_scales;
    id<MTLBuffer> v_scales;
    id<MTLBuffer> k_zeros;
    id<MTLBuffer> v_zeros;
} llm_paged_layer_bufs;

typedef struct llm_paged_vs_state {
    llm_paged_kind kind;
    bm_llm_w4a16_desc desc;
    bm_transformer_w4a16_paged_kv_desc pdesc;
    bm_sdpa_paged_plan plan;
    uint32_t batch;
    uint32_t max_seq;
    uint32_t padded_s;
    uint32_t n_qkv;
    uint32_t n_gu;
    int corrupt;

    llm_pbase_id base_id;
    int base_use_event;
    int ours_use_wait;
    double base_gpu_ns;
    double ours_gpu_ns;

    uint32_t *tokens;
    uint32_t *seq_lens;
    uint32_t *block_tables;
    uint32_t *argmax_out[2];

    id<MTLBuffer> embed_w[2];
    id<MTLBuffer> embed_s[2];
    id<MTLBuffer> embed_z[2];
    id<MTLBuffer> norm_final[2];
    id<MTLBuffer> logits[2];
    llm_paged_layer_bufs layers[2][LLM_1B_LAYERS];

    // Ours engine handles
    bm_llm_w4a16 *llm;
    bm_transformer_w4a16_weights ours_lw[LLM_1B_LAYERS];
    void *ours_kc[LLM_1B_LAYERS];
    void *ours_vc[LLM_1B_LAYERS];
    void *ours_ks[LLM_1B_LAYERS];
    void *ours_vs[LLM_1B_LAYERS];
    void *ours_kz[LLM_1B_LAYERS];
    void *ours_vz[LLM_1B_LAYERS];
    id<MTLBuffer> ours_bt;
    id<MTLBuffer> ours_sl;
    bm_llm_w4a16_weights ours_w;
    bm_llm_w4a16_paged_kv_cache ours_kv;

    // Apple MPSGraph auxiliary buffers
    id<MTLBuffer> base_tok_i32;
    id<MTLBuffer> base_bt_i32;
    id<MTLBuffer> base_cos16;
    id<MTLBuffer> base_sin16;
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
    //   stk_lay[0] = stk.l1, stk_lay[1] = stk.l0, stk_lay[2] = stk.gnd / dqg
    MPSGraphExecutable *stk_emb;
    MPSGraphExecutable *stk_lay[3];
    MPSGraphExecutable *stk_head;
    NSArray<MPSGraphTensorData *> *stk_emb_in;
    NSArray<MPSGraphTensorData *> *stk_emb_out;
    NSArray<NSArray<MPSGraphTensorData *> *> *stk_lay_in[3];
    NSArray<NSArray<MPSGraphTensorData *> *> *stk_lay_out[3];
    NSArray<MPSGraphTensorData *> *stk_head_in;
    NSArray<MPSGraphTensorData *> *stk_head_out;
} llm_paged_vs_state;

static const char *pbase_name(llm_paged_kind kind, llm_pbase_id id)
{
    switch (id) {
    case LLM_PBASE_FULL_L1:
        return "full.l1";
    case LLM_PBASE_FULL_L0:
        return "full.l0";
    case LLM_PBASE_FULL_EXEC:
        return "full.exec";
    case LLM_PBASE_STK_L1:
        return "stk.l1";
    case LLM_PBASE_STK_L0:
        return "stk.l0";
    case LLM_PBASE_STK_ALT:
        return (kind == LLM_PAGED_KV8) ? "stk.dqg" : "stk.gnd";
    default:
        return "?";
    }
}

static void llm_paged_release(void *ctx)
{
    llm_paged_vs_state *st = ctx;
    if (st == NULL) {
        return;
    }
    bm_llm_w4a16_free(st->llm);
    free(st->tokens);
    free(st->seq_lens);
    free(st->block_tables);
    free(st->argmax_out[0]);
    free(st->argmax_out[1]);
    for (int side = 0; side < 2; side++) {
        st->embed_w[side] = nil;
        st->embed_s[side] = nil;
        st->embed_z[side] = nil;
        st->norm_final[side] = nil;
        st->logits[side] = nil;
        for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
            llm_paged_layer_bufs *lb = &st->layers[side][l];
            lb->n1 = nil;
            lb->n2 = nil;
            lb->qkv_w = nil;
            lb->qkv_s = nil;
            lb->qkv_z = nil;
            lb->o_w = nil;
            lb->o_s = nil;
            lb->o_z = nil;
            lb->gu_w = nil;
            lb->gu_s = nil;
            lb->gu_z = nil;
            lb->dn_w = nil;
            lb->dn_s = nil;
            lb->dn_z = nil;
            lb->k_cache = nil;
            lb->v_cache = nil;
            lb->k_scales = nil;
            lb->v_scales = nil;
            lb->k_zeros = nil;
            lb->v_zeros = nil;
        }
    }
    st->ours_bt = nil;
    st->ours_sl = nil;
    st->base_tok_i32 = nil;
    st->base_bt_i32 = nil;
    st->base_cos16 = nil;
    st->base_sin16 = nil;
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
    st->stk_head = nil;
    st->stk_emb_in = nil;
    st->stk_emb_out = nil;
    st->stk_head_in = nil;
    st->stk_head_out = nil;
    for (int i = 0; i < 3; i++) {
        st->stk_lay[i] = nil;
        st->stk_lay_in[i] = nil;
        st->stk_lay_out[i] = nil;
    }
    free(st);
}

static bm_status run_paged_base_once(llm_paged_vs_state *st, llm_pbase_id cand,
                                     int use_event, double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [llm_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *cb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        if (cand == LLM_PBASE_FULL_EXEC) {
            if (st->full_exec == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->full_exec encodeToCommandBuffer:cb
                                     inputsArray:st->full_exec_in
                                    resultsArray:st->full_exec_out
                             executionDescriptor:nil];
        } else if (cand == LLM_PBASE_STK_L1 || cand == LLM_PBASE_STK_L0 ||
                   cand == LLM_PBASE_STK_ALT) {
            int slot = (cand == LLM_PBASE_STK_L1)
                           ? 0
                           : ((cand == LLM_PBASE_STK_L0) ? 1 : 2);
            if (st->stk_emb == nil || st->stk_lay[slot] == nil ||
                st->stk_head == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->stk_emb encodeToCommandBuffer:cb
                                   inputsArray:st->stk_emb_in
                                  resultsArray:st->stk_emb_out
                           executionDescriptor:nil];
            for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
                [st->stk_lay[slot] encodeToCommandBuffer:cb
                                             inputsArray:st->stk_lay_in[slot][l]
                                            resultsArray:st->stk_lay_out[slot][l]
                                     executionDescriptor:nil];
            }
            [st->stk_head encodeToCommandBuffer:cb
                                    inputsArray:st->stk_head_in
                                   resultsArray:st->stk_head_out
                            executionDescriptor:nil];
        } else {
            int is_l0 = (cand == LLM_PBASE_FULL_L0) ? 1 : 0;
            [st->full_graph encodeToCommandBuffer:cb
                                            feeds:st->full_feeds
                                 targetOperations:nil
                                resultsDictionary:st->full_results
                              executionDescriptor:is_l0 ? st->exec_l0 : nil];
        }

        if (use_event && gpu_ns_out == NULL) {
            uint64_t val = ++llm_signals;
            [cb encodeSignalEvent:llm_event value:val];
            [cb commit];
            bm_status err = wait_event_spin(cb, val);
            if (err == BM_OK) {
                const int32_t *ap = st->base_argmax.contents;
                for (uint32_t b = 0u; b < st->batch; b++) {
                    st->argmax_out[VS_BASE][b] = (uint32_t)ap[b];
                }
            }
            return err;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
        const int32_t *ap = st->base_argmax.contents;
        for (uint32_t b = 0u; b < st->batch; b++) {
            st->argmax_out[VS_BASE][b] = (uint32_t)ap[b];
        }
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = combine_gpu_span(raw, cb);
        }
        return BM_OK;
    }
}

static bm_status run_paged_ours_once(llm_paged_vs_state *st, int force_wait,
                                     double *gpu_ns_out)
{
    double dummy = 0.0;
    double *gptr =
        gpu_ns_out != NULL ? gpu_ns_out : (force_wait ? &dummy : NULL);
    return bm_llm_w4a16_paged_forward(
        st->llm, &st->ours_w, &st->ours_kv, st->tokens, &st->pdesc, 1,
        (__bridge void *)st->logits[VS_OURS], st->argmax_out[VS_OURS], gptr);
}

static bm_status llm_paged_sample(void *ctx, int side, uint32_t calls,
                                  uint64_t *ns)
{
    llm_paged_vs_state *st = ctx;
    @autoreleasepool {
        uint64_t begin = bm_cpu_now_ns();
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status status =
                (side == VS_OURS)
                    ? run_paged_ours_once(st, st->ours_use_wait, NULL)
                    : run_paged_base_once(st, st->base_id, st->base_use_event,
                                          NULL);
            if (status != BM_OK) {
                return status;
            }
        }
        *ns = bm_cpu_now_ns() - begin;
    }
    return BM_OK;
}

static bm_status trial_paged_base(llm_paged_vs_state *st, llm_pbase_id cand,
                                  int use_event, double *wall_ns_out,
                                  double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 2 || warmed < LLM_TRIAL_WARM_NS; w++) {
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
    double walls[LLM_TRIAL_SAMPLES];
    double gpus[LLM_TRIAL_SAMPLES];
    for (int i = 0; i < LLM_TRIAL_SAMPLES; i++) {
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
    qsort(walls, LLM_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[LLM_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, LLM_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[LLM_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_paged_ours(llm_paged_vs_state *st, int force_wait,
                                  double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 3 || warmed < LLM_TRIAL_WARM_NS; w++) {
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
    double walls[LLM_TRIAL_SAMPLES];
    double gpus[LLM_TRIAL_SAMPLES];
    for (int i = 0; i < LLM_TRIAL_SAMPLES; i++) {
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
    qsort(walls, LLM_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[LLM_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, LLM_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[LLM_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

typedef struct llm_paged_ref_data {
    double *logits_ref;    // [batch, V]
    uint32_t *ref_argmax;  // [batch]
} llm_paged_ref_data;

static inline double dequant_kv_elem(bm_sdpa_kv_format fmt, int has_zeros,
                                     uint32_t gs, uint32_t ng,
                                     const uint8_t *cache,
                                     const uint16_t *scales,
                                     const uint8_t *zeros, size_t slot_idx,
                                     uint32_t d, uint32_t D)
{
    if (fmt == BM_SDPA_KV_NATIVE) {
        const uint16_t *p16 = (const uint16_t *)cache;
        return (double)f16_to_f32(p16[slot_idx * D + d]);
    }
    uint32_t g = d / gs;
    size_t gi = slot_idx * ng + g;
    _Float16 s16;
    memcpy(&s16, &scales[gi], 2);
    if (fmt == BM_SDPA_KV_I8) {
        size_t qi = slot_idx * D + d;
        if (!has_zeros) {
            int qv = (int)((const int8_t *)cache)[qi];
            return (double)(s16 * (_Float16)qv);
        }
        int qv = (int)cache[qi];
        int zp = (int)zeros[gi];
        return (double)(s16 * (_Float16)(qv - zp));
    }
    // BM_SDPA_KV_Q4
    size_t qi = slot_idx * (D / 2u) + (d >> 1);
    uint8_t bv = cache[qi];
    int qv = (d & 1u) ? ((bv >> 4) & 0xFu) : (bv & 0xFu);
    int zp = 0;
    if (has_zeros && zeros != NULL) {
        uint8_t zb = zeros[gi >> 1];
        zp = (gi & 1u) ? ((zb >> 4) & 0xFu) : (zb & 0xFu);
    }
    return (double)(s16 * (_Float16)(qv - zp));
}

static bm_status compute_paged_ref_f64(const llm_paged_vs_state *st,
                                       llm_paged_ref_data *ref)
{
    memset(ref, 0, sizeof *ref);
    const uint32_t B = st->batch;
    const uint32_t H = LLM_1B_H;
    const uint32_t inter = LLM_1B_INTER;
    const uint32_t Hq = LLM_1B_HQ;
    const uint32_t Hkv = LLM_1B_HKV;
    const uint32_t D = LLM_1B_D;
    const uint32_t hd = D / 2u;
    const uint32_t gs = LLM_1B_GS;
    const uint32_t V = LLM_1B_VOCAB;
    const uint32_t ng_h = H / gs;
    const uint32_t BS = st->pdesc.block_size;
    const uint32_t mbps = st->pdesc.max_blocks_per_seq;
    const uint32_t chunk = 1024u;
    const bm_sdpa_kv_format kv_fmt = st->pdesc.kv_format;
    const uint32_t kv_gs = st->pdesc.kv_group_size;
    const int kv_hz = st->pdesc.kv_has_zeros;
    const uint32_t kv_ng = (kv_fmt == BM_SDPA_KV_NATIVE) ? 0u : (D / kv_gs);

    ref->logits_ref = malloc((size_t)B * V * sizeof(double));
    ref->ref_argmax = malloc((size_t)B * sizeof(uint32_t));
    double *h_cur = malloc((size_t)B * H * sizeof(double));
    double *h_nxt = malloc((size_t)B * H * sizeof(double));
    double *h1 = malloc((size_t)B * H * sizeof(double));
    double *qkv = malloc((size_t)B * st->n_qkv * sizeof(double));
    double *q_rot = malloc((size_t)B * Hq * D * sizeof(double));
    double *k_new = malloc((size_t)B * Hkv * D * sizeof(double));
    double *v_new = malloc((size_t)B * Hkv * D * sizeof(double));
    double *attn = malloc((size_t)B * H * sizeof(double));
    double *o_out = malloc((size_t)B * H * sizeof(double));
    double *res_mid = malloc((size_t)B * H * sizeof(double));
    double *gu = malloc((size_t)B * st->n_gu * sizeof(double));
    double *ffn = malloc((size_t)B * inter * sizeof(double));
    double *dn_out = malloc((size_t)B * H * sizeof(double));
    double *wbuf = malloc((size_t)chunk * inter * sizeof(double));
    double *cos_tbl = malloc((size_t)B * hd * sizeof(double));
    double *sin_tbl = malloc((size_t)B * hd * sizeof(double));
    if (!ref->logits_ref || !ref->ref_argmax || !h_cur || !h_nxt || !h1 ||
        !qkv || !q_rot || !k_new || !v_new || !attn || !o_out || !res_mid ||
        !gu || !ffn || !dn_out || !wbuf || !cos_tbl || !sin_tbl) {
        free(h_cur);
        free(h_nxt);
        free(h1);
        free(qkv);
        free(q_rot);
        free(k_new);
        free(v_new);
        free(attn);
        free(o_out);
        free(res_mid);
        free(gu);
        free(ffn);
        free(dn_out);
        free(wbuf);
        free(cos_tbl);
        free(sin_tbl);
        return BM_ERR_MEMORY;
    }

    // 1. W4A16 embedding gather for B tokens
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
            int zp =
                (zi & 1u) ? ((ez[zi >> 1] >> 4) & 0xFu) : (ez[zi >> 1] & 0xFu);
            uint32_t k0 = g * gs;
            for (uint32_t j = 0u; j < gs; j += 2u) {
                uint8_t bv = wr[(k0 + j) >> 1];
                dst[k0 + j] =
                    (double)(s16 * (_Float16)((int)(bv & 0xFu) - zp));
                dst[k0 + j + 1u] =
                    (double)(s16 * (_Float16)((int)((bv >> 4) & 0xFu) - zp));
            }
        }
    }

    // Per-sequence RoPE cos/sin for pos_b = seq_lens[b] - 1
    for (uint32_t j = 0u; j < hd; j++) {
        double invf = pow((double)LLM_1B_THETA, -2.0 * (double)j / (double)D);
        for (uint32_t b = 0u; b < B; b++) {
            double ang = (double)(st->seq_lens[b] - 1u) * invf;
            cos_tbl[(size_t)b * hd + j] = cos(ang);
            sin_tbl[(size_t)b * hd + j] = sin(ang);
        }
    }

    const double sc_att = 1.0 / sqrt((double)D);
    const uint32_t g_ratio = Hq / Hkv;
    const uint32_t n_qkv = st->n_qkv;
    const uint32_t n_gu = st->n_gu;
    const uint32_t kv_dim = Hkv * D;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
        const llm_paged_layer_bufs *lb = &st->layers[VS_OURS][l];
        const uint16_t *n1p = lb->n1.contents;
        const uint16_t *n2p = lb->n2.contents;

        for (uint32_t b = 0u; b < B; b++) {
            const double *xr = h_cur + (size_t)b * H;
            double *hr = h1 + (size_t)b * H;
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                ss += xr[j] * xr[j];
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)LLM_1B_EPS);
            for (uint32_t j = 0u; j < H; j++) {
                hr[j] = xr[j] * inv * (double)f16_to_f32(n1p[j]);
            }
        }

        w4_matmul_f64_fast(h1, B, n_qkv, H, gs, lb->qkv_w.contents,
                           lb->qkv_s.contents, lb->qkv_z.contents, qkv, wbuf,
                           chunk);

        for (uint32_t b = 0u; b < B; b++) {
            const double *cv = cos_tbl + (size_t)b * hd;
            const double *sv = sin_tbl + (size_t)b * hd;
            for (uint32_t h = 0u; h < Hq; h++) {
                const double *src = qkv + (size_t)b * n_qkv + (size_t)h * D;
                double *dst = q_rot + ((size_t)b * Hq + h) * D;
                for (uint32_t j = 0u; j < hd; j++) {
                    dst[j] = src[j] * cv[j] - src[hd + j] * sv[j];
                    dst[hd + j] = src[hd + j] * cv[j] + src[j] * sv[j];
                }
            }
            for (uint32_t h = 0u; h < Hkv; h++) {
                const double *kr =
                    qkv + (size_t)b * n_qkv + H + (size_t)h * D;
                const double *vr =
                    qkv + (size_t)b * n_qkv + H + kv_dim + (size_t)h * D;
                double *kd = k_new + ((size_t)b * Hkv + h) * D;
                double *vd = v_new + ((size_t)b * Hkv + h) * D;
                for (uint32_t j = 0u; j < hd; j++) {
                    kd[j] = kr[j] * cv[j] - kr[hd + j] * sv[j];
                    kd[hd + j] = kr[hd + j] * cv[j] + kr[j] * sv[j];
                }
                memcpy(vd, vr, (size_t)D * sizeof(double));
            }
        }

        // Parallel paged GQA decode attention over all B * Hq heads
        const uint8_t *k_raw = lb->k_cache.contents;
        const uint8_t *v_raw = lb->v_cache.contents;
        const uint16_t *ks_raw = lb->k_scales ? lb->k_scales.contents : NULL;
        const uint16_t *vs_raw = lb->v_scales ? lb->v_scales.contents : NULL;
        const uint8_t *kz_raw = lb->k_zeros ? lb->k_zeros.contents : NULL;
        const uint8_t *vz_raw = lb->v_zeros ? lb->v_zeros.contents : NULL;
        const uint32_t *bt_all = st->block_tables;
        const uint32_t *sl_all = st->seq_lens;

        dispatch_apply((size_t)B * Hq, dq, ^(size_t bh) {
          uint32_t b = (uint32_t)(bh / Hq);
          uint32_t h = (uint32_t)(bh % Hq);
          uint32_t kh = h / g_ratio;
          uint32_t sl = sl_all[b];
          uint32_t prev = sl - 1u;
          const uint32_t *bt = bt_all + (size_t)b * mbps;
          const double *qr = q_rot + ((size_t)b * Hq + h) * D;
          const double *kn = k_new + ((size_t)b * Hkv + kh) * D;
          const double *vn = v_new + ((size_t)b * Hkv + kh) * D;
          double *ao = attn + (size_t)b * H + (size_t)h * D;

          // Online float64 softmax over paged history [0, prev) + live slot
          double m_acc = -INFINITY;
          double l_acc = 0.0;
          double o_acc[LLM_1B_D];
          memset(o_acc, 0, sizeof o_acc);

          for (uint32_t j = 0u; j < prev; j++) {
              uint32_t pb = bt[j / BS];
              uint32_t off = j % BS;
              size_t slot = ((size_t)pb * Hkv + kh) * BS + off;
              double dot = 0.0;
              for (uint32_t c = 0u; c < D; c++) {
                  double kv = dequant_kv_elem(kv_fmt, kv_hz, kv_gs, kv_ng,
                                              k_raw, ks_raw, kz_raw, slot, c, D);
                  dot += qr[c] * kv;
              }
              double s = dot * sc_att;
              double m_new = s > m_acc ? s : m_acc;
              double alpha = (m_acc == -INFINITY) ? 0.0 : exp(m_acc - m_new);
              double p = exp(s - m_new);
              l_acc = l_acc * alpha + p;
              for (uint32_t c = 0u; c < D; c++) {
                  double vv = dequant_kv_elem(kv_fmt, kv_hz, kv_gs, kv_ng,
                                              v_raw, vs_raw, vz_raw, slot, c, D);
                  o_acc[c] = o_acc[c] * alpha + p * vv;
              }
              m_acc = m_new;
          }
          // Live token slot
          {
              double dot = 0.0;
              for (uint32_t c = 0u; c < D; c++) {
                  dot += qr[c] * kn[c];
              }
              double s = dot * sc_att;
              double m_new = s > m_acc ? s : m_acc;
              double alpha = (m_acc == -INFINITY) ? 0.0 : exp(m_acc - m_new);
              double p = exp(s - m_new);
              l_acc = l_acc * alpha + p;
              for (uint32_t c = 0u; c < D; c++) {
                  o_acc[c] = o_acc[c] * alpha + p * vn[c];
              }
          }
          double inv_l = 1.0 / l_acc;
          for (uint32_t c = 0u; c < D; c++) {
              ao[c] = o_acc[c] * inv_l;
          }
        });

        w4_matmul_f64_fast(attn, B, H, H, gs, lb->o_w.contents,
                           lb->o_s.contents, lb->o_z.contents, o_out, wbuf,
                           chunk);

        for (uint32_t b = 0u; b < B; b++) {
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                double v = h_cur[(size_t)b * H + j] + o_out[(size_t)b * H + j];
                res_mid[(size_t)b * H + j] = v;
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)LLM_1B_EPS);
            for (uint32_t j = 0u; j < H; j++) {
                h1[(size_t)b * H + j] = res_mid[(size_t)b * H + j] * inv *
                                        (double)f16_to_f32(n2p[j]);
            }
        }

        w4_matmul_f64_fast(h1, B, n_gu, H, gs, lb->gu_w.contents,
                           lb->gu_s.contents, lb->gu_z.contents, gu, wbuf,
                           chunk);

        for (uint32_t b = 0u; b < B; b++) {
            const double *gr = gu + (size_t)b * n_gu;
            const double *ur = gr + inter;
            double *fr = ffn + (size_t)b * inter;
            for (uint32_t j = 0u; j < inter; j++) {
                fr[j] = (gr[j] / (1.0 + exp(-gr[j]))) * ur[j];
            }
        }

        w4_matmul_f64_fast(ffn, B, H, inter, gs, lb->dn_w.contents,
                           lb->dn_s.contents, lb->dn_z.contents, dn_out, wbuf,
                           chunk);

        for (size_t i = 0u; i < (size_t)B * H; i++) {
            h_nxt[i] = res_mid[i] + dn_out[i];
        }
        double *tmp = h_cur;
        h_cur = h_nxt;
        h_nxt = tmp;
    }

    // 3. Final RMSNorm + tied 128k W4A16 LM head for all B sequences
    const uint16_t *nfp = st->norm_final[VS_OURS].contents;
    for (uint32_t b = 0u; b < B; b++) {
        const double *src = h_cur + (size_t)b * H;
        double *dst = h1 + (size_t)b * H;
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            ss += src[j] * src[j];
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)LLM_1B_EPS);
        for (uint32_t j = 0u; j < H; j++) {
            dst[j] = src[j] * inv * (double)f16_to_f32(nfp[j]);
        }
    }
    w4_matmul_f64_fast(h1, B, V, H, gs, ew, es, ez, ref->logits_ref, wbuf,
                       chunk);

    for (uint32_t b = 0u; b < B; b++) {
        const double *row = ref->logits_ref + (size_t)b * V;
        double best_v = -INFINITY;
        uint32_t best_i = 0u;
        for (uint32_t j = 0u; j < V; j++) {
            if (j == 0u || row[j] > best_v) {
                best_v = row[j];
                best_i = j;
            }
        }
        ref->ref_argmax[b] = best_i;
    }

    free(cos_tbl);
    free(sin_tbl);
    free(h_cur);
    free(h_nxt);
    free(h1);
    free(qkv);
    free(q_rot);
    free(k_new);
    free(v_new);
    free(attn);
    free(o_out);
    free(res_mid);
    free(gu);
    free(ffn);
    free(dn_out);
    free(wbuf);
    return BM_OK;
}

static void check_paged_side(const llm_paged_vs_state *st,
                             const llm_paged_ref_data *ref, int side,
                             int *pass_out, char *text, size_t size)
{
    const uint32_t B = st->batch;
    const uint32_t V = LLM_1B_VOCAB;
    const uint16_t *lp = st->logits[side].contents;
    uint64_t failed = 0u;
    double max_err = 0.0;
    double tol_at_max = 0.0;
    uint32_t arg_bad = 0u;

    for (uint32_t b = 0u; b < B; b++) {
        const uint16_t *row = lp + (size_t)b * V;
        const double *rrow = ref->logits_ref + (size_t)b * V;
        float best_v = -INFINITY;
        uint32_t cpu_argmax = 0u;
        for (uint32_t j = 0u; j < V; j++) {
            float gv = f16_to_f32(row[j]);
            double err = fabs((double)gv - rrow[j]);
            double tol = LLM_LOGIT_ATOL + LLM_LOGIT_RTOL * fabs(rrow[j]);
            if (!isfinite(gv) || !isfinite(rrow[j]) || !isfinite(err) ||
                err > tol) {
                failed++;
            }
            if (isfinite(err) && err >= max_err) {
                max_err = err;
                tol_at_max = tol;
            }
            if (isfinite(gv) && (j == 0u || gv > best_v)) {
                best_v = gv;
                cpu_argmax = j;
            }
        }
        uint32_t got_arg = st->argmax_out[side][b];
        int exact_gpu = (got_arg == cpu_argmax && got_arg < V);
        double ref_best = rrow[ref->ref_argmax[b]];
        double ref_got = (got_arg < V) ? rrow[got_arg] : -INFINITY;
        double arg_tol =
            2.0 * (LLM_LOGIT_ATOL + LLM_LOGIT_RTOL * fabs(ref_best));
        if (!exact_gpu || (ref_best - ref_got > arg_tol)) {
            arg_bad++;
            failed++;
        }
    }

    *pass_out = (failed == 0u);
    double gns = (side == VS_BASE) ? st->base_gpu_ns : st->ours_gpu_ns;
    snprintf(text, size,
             "b=%u v=%u failed=%llu arg_bad=%u max_err=%.3g tol=%.3g "
             "gpu_ns=%.1f",
             B, V, (unsigned long long)failed, arg_bad, max_err, tol_at_max,
             gns);
}

// Helper: build paged KV gather/dequantize + Transformer layer ops in MPSGraph.
// - use_gnd: 0 = 2D gatherWithUpdatesTensor, 1 = 4D gatherNDWithUpdatesTensor
// - i8_gather_first: for BM_SDPA_KV_I8, 1 = gather Int8 -> dequantizeTensor,
//                    0 = dequantizeTensor -> gather FP16
static MPSGraphTensor *mps_paged_layer_ops(
    MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *tn1, MPSGraphTensor *tn2,
    MPSGraphTensor *tcos, MPSGraphTensor *tsin, MPSGraphTensor *tbt,
    MPSGraphTensor *tmask, MPSGraphTensor *twqkv, MPSGraphTensor *tsqkv,
    MPSGraphTensor *tzqkv, MPSGraphTensor *tkq, MPSGraphTensor *tvq,
    MPSGraphTensor *tks, MPSGraphTensor *tvs, MPSGraphTensor *tkz,
    MPSGraphTensor *tvz, MPSGraphTensor *two, MPSGraphTensor *tso,
    MPSGraphTensor *tzo, MPSGraphTensor *twgu, MPSGraphTensor *tsgu,
    MPSGraphTensor *tzgu, MPSGraphTensor *twd, MPSGraphTensor *tsd,
    MPSGraphTensor *tzd, const bm_transformer_w4a16_paged_kv_desc *p,
    uint32_t single_prev_len, int use_gnd, int i8_gather_first,
    MPSGraphTensor *__autoreleasing *kr_out,
    MPSGraphTensor *__autoreleasing *v4_out)
{
    const uint32_t B = p->batch;
    const uint32_t H = LLM_1B_H;
    const uint32_t inter = LLM_1B_INTER;
    const uint32_t Hq = LLM_1B_HQ;
    const uint32_t Hkv = LLM_1B_HKV;
    const uint32_t D = LLM_1B_D;
    const uint32_t BS = p->block_size;
    const uint32_t NB = p->num_blocks;
    const uint32_t MB = p->max_blocks_per_seq;
    const uint32_t padded_s = MB * BS;
    const uint32_t ng_kv =
        (p->kv_format == BM_SDPA_KV_NATIVE) ? 0u : (D / p->kv_group_size);

    MPSGraphTensor *xf = [g castTensor:x toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *h1 = [g
        castTensor:mps_rmsnorm(
                       g, xf,
                       [g castTensor:tn1 toType:MPSDataTypeFloat32 name:nil],
                       LLM_1B_EPS)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *qkv = mps_w4_proj(g, h1, twqkv, tsqkv, tzqkv);
    MPSGraphTensor *q4 = [g
        reshapeTensor:[g sliceTensor:qkv dimension:1 start:0 length:H name:nil]
            withShape:@[ @(B), @(Hq), @1, @(D) ]
                 name:nil];
    MPSGraphTensor *k4 = [g
        reshapeTensor:[g sliceTensor:qkv
                           dimension:1
                               start:H
                              length:Hkv * D
                                name:nil]
            withShape:@[ @(B), @(Hkv), @1, @(D) ]
                 name:nil];
    MPSGraphTensor *v4 = [g
        reshapeTensor:[g sliceTensor:qkv
                           dimension:1
                               start:H + Hkv * D
                              length:Hkv * D
                                name:nil]
            withShape:@[ @(B), @(Hkv), @1, @(D) ]
                 name:nil];
    MPSGraphTensor *qr = mps_rope_half(g, q4, tcos, tsin, D / 2u);
    MPSGraphTensor *kr = mps_rope_half(g, k4, tcos, tsin, D / 2u);
    if (kr_out != NULL) {
        *kr_out = kr;
    }
    if (v4_out != NULL) {
        *v4_out = v4;
    }

    // Gather & dequantize paged history into [B, Hkv, padded_s, D] FP16
    MPSGraphTensor *kh = nil, *vh = nil;
    NSArray<NSNumber *> *k5_sh = @[ @(B), @(MB), @(Hkv), @(BS), @(D) ];
    NSArray<NSNumber *> *flat_sh = @[ @(B), @(Hkv), @(padded_s), @(D) ];

    if (p->kv_format == BM_SDPA_KV_I8 && i8_gather_first) {
        // Gather Int8 pages & FP16 scales first, then dequantizeTensor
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
        MPSGraphTensor *kt =
            [g transposeTensor:[g reshapeTensor:kdq withShape:k5_sh name:nil]
                     dimension:1
                 withDimension:2
                          name:nil];
        MPSGraphTensor *vt =
            [g transposeTensor:[g reshapeTensor:vdq withShape:k5_sh name:nil]
                     dimension:1
                 withDimension:2
                          name:nil];
        kh = [g reshapeTensor:kt withShape:flat_sh name:nil];
        vh = [g reshapeTensor:vt withShape:flat_sh name:nil];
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
            MPSGraphTensor *kp =
                [g sliceTensor:kh dimension:2 start:0 length:single_prev_len
                          name:nil];
            MPSGraphTensor *vp =
                [g sliceTensor:vh dimension:2 start:0 length:single_prev_len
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
    MPSGraphTensor *att_flat =
        [g reshapeTensor:att4 withShape:@[ @(B), @(H) ] name:nil];
    MPSGraphTensor *oo = mps_w4_proj(g, att_flat, two, tso, tzo);
    MPSGraphTensor *rf = [g
        additionWithPrimaryTensor:xf
                  secondaryTensor:[g castTensor:oo
                                         toType:MPSDataTypeFloat32
                                           name:nil]
                             name:nil];
    MPSGraphTensor *h2 = [g
        castTensor:mps_rmsnorm(
                       g, rf,
                       [g castTensor:tn2 toType:MPSDataTypeFloat32 name:nil],
                       LLM_1B_EPS)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *gu = mps_w4_proj(g, h2, twgu, tsgu, tzgu);
    MPSGraphTensor *gt =
        [g castTensor:[g sliceTensor:gu dimension:1 start:0 length:inter name:nil]
               toType:MPSDataTypeFloat32
                 name:nil];
    MPSGraphTensor *ut = [g
        castTensor:[g sliceTensor:gu dimension:1 start:inter length:inter name:nil]
            toType:MPSDataTypeFloat32
              name:nil];
    MPSGraphTensor *silu =
        [g multiplicationWithPrimaryTensor:gt
                           secondaryTensor:[g sigmoidWithTensor:gt name:nil]
                                      name:nil];
    MPSGraphTensor *ffn =
        [g castTensor:[g multiplicationWithPrimaryTensor:silu
                                         secondaryTensor:ut
                                                    name:nil]
               toType:MPSDataTypeFloat16
                 name:nil];
    MPSGraphTensor *dn = mps_w4_proj(g, ffn, twd, tsd, tzd);
    return [g
        castTensor:[g additionWithPrimaryTensor:rf
                                secondaryTensor:[g castTensor:dn
                                                       toType:MPSDataTypeFloat32
                                                         name:nil]
                                           name:nil]
            toType:MPSDataTypeFloat16
              name:nil];
}

static void build_paged_apple_models(llm_paged_vs_state *st)
{
    const uint32_t B = st->batch;
    const uint32_t H = LLM_1B_H;
    const uint32_t inter = LLM_1B_INTER;
    const uint32_t Hkv = LLM_1B_HKV;
    const uint32_t D = LLM_1B_D;
    const uint32_t gs = LLM_1B_GS;
    const uint32_t V = LLM_1B_VOCAB;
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

    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:llm_device];
    MPSGraphCompilationDescriptor *cd1 = [MPSGraphCompilationDescriptor new];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [MPSGraphCompilationDescriptor new];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->exec_l0 = [MPSGraphExecutionDescriptor new];
    st->exec_l0.compilationDescriptor = cd0;

    // -----------------------------------------------------------------------
    // A. Monolithic single 16-layer MPSGraph (full.l1, full.l0, full.exec)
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
        [gf placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                        dataType:MPSDataTypeFloat16
                            name:@"cos"];
    MPSGraphTensor *fsin =
        [gf placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                        dataType:MPSDataTypeFloat16
                            name:@"sin"];
    af(fti, st->base_tok_i32, @[ @(B) ], MPSDataTypeInt32);
    af(fbt, st->base_bt_i32, bt2d_sh, MPSDataTypeInt32);
    af(few8, st->embed_w[VS_BASE], @[ @(V), @(H / 2u) ], MPSDataTypeUInt8);
    af(fes, st->embed_s[VS_BASE], @[ @(V), @(H / gs) ], MPSDataTypeFloat16);
    af(fez8, st->embed_z[VS_BASE], @[ @(V), @(H / (2u * gs)) ],
       MPSDataTypeUInt8);
    af(flw4, st->embed_w[VS_BASE], @[ @(V), @(H) ], MPSDataTypeUInt4);
    af(flz4, st->embed_z[VS_BASE], @[ @(V), @(H / gs) ], MPSDataTypeUInt4);
    af(fcos, st->base_cos16, @[ @(B), @1, @1, @(D / 2u) ], MPSDataTypeFloat16);
    af(fsin, st->base_sin16, @[ @(B), @1, @1, @(D / 2u) ], MPSDataTypeFloat16);

    MPSGraphTensor *fmask = nil;
    if (st->base_mask != nil) {
        fmask = [gf placeholderWithShape:@[ @(B), @1, @1, @(total_s) ]
                                dataType:MPSDataTypeFloat16
                                    name:@"mask"];
        af(fmask, st->base_mask, @[ @(B), @1, @1, @(total_s) ],
           MPSDataTypeFloat16);
    }

    MPSGraphTensor *cur = mps_embed_w4_u8(gf, fti, few8, fes, fez8, B, H, gs);
    for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
        const llm_paged_layer_bufs *lb = &st->layers[VS_BASE][l];
        MPSGraphTensor *tn1 = [gf placeholderWithShape:@[ @1, @(H) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *tn2 = [gf placeholderWithShape:@[ @1, @(H) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *twqkv = [gf placeholderWithShape:@[ @(n_qkv), @(H) ]
                                                dataType:MPSDataTypeUInt4
                                                    name:nil];
        MPSGraphTensor *tsqkv =
            [gf placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                            dataType:MPSDataTypeFloat16
                                name:nil];
        MPSGraphTensor *tzqkv =
            [gf placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                            dataType:MPSDataTypeUInt4
                                name:nil];
        MPSGraphTensor *two = [gf placeholderWithShape:@[ @(H), @(H) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:nil];
        MPSGraphTensor *tso = [gf placeholderWithShape:@[ @(H), @(H / gs) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *tzo = [gf placeholderWithShape:@[ @(H), @(H / gs) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:nil];
        MPSGraphTensor *twgu = [gf placeholderWithShape:@[ @(n_gu), @(H) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:nil];
        MPSGraphTensor *tsgu = [gf placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                               dataType:MPSDataTypeFloat16
                                                   name:nil];
        MPSGraphTensor *tzgu = [gf placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:nil];
        MPSGraphTensor *twd = [gf placeholderWithShape:@[ @(H), @(inter) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:nil];
        MPSGraphTensor *tsd =
            [gf placeholderWithShape:@[ @(H), @(inter / gs) ]
                            dataType:MPSDataTypeFloat16
                                name:nil];
        MPSGraphTensor *tzd = [gf placeholderWithShape:@[ @(H), @(inter / gs) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:nil];
        MPSGraphTensor *tkq =
            [gf placeholderWithShape:kv_sh dataType:kv_dt name:nil];
        MPSGraphTensor *tvq =
            [gf placeholderWithShape:kv_sh dataType:kv_dt name:nil];
        MPSGraphTensor *tks = nil, *tvs = nil, *tkz = nil, *tvz = nil;

        af(tn1, lb->n1, @[ @1, @(H) ], MPSDataTypeFloat16);
        af(tn2, lb->n2, @[ @1, @(H) ], MPSDataTypeFloat16);
        af(twqkv, lb->qkv_w, @[ @(n_qkv), @(H) ], MPSDataTypeUInt4);
        af(tsqkv, lb->qkv_s, @[ @(n_qkv), @(H / gs) ], MPSDataTypeFloat16);
        af(tzqkv, lb->qkv_z, @[ @(n_qkv), @(H / gs) ], MPSDataTypeUInt4);
        af(two, lb->o_w, @[ @(H), @(H) ], MPSDataTypeUInt4);
        af(tso, lb->o_s, @[ @(H), @(H / gs) ], MPSDataTypeFloat16);
        af(tzo, lb->o_z, @[ @(H), @(H / gs) ], MPSDataTypeUInt4);
        af(twgu, lb->gu_w, @[ @(n_gu), @(H) ], MPSDataTypeUInt4);
        af(tsgu, lb->gu_s, @[ @(n_gu), @(H / gs) ], MPSDataTypeFloat16);
        af(tzgu, lb->gu_z, @[ @(n_gu), @(H / gs) ], MPSDataTypeUInt4);
        af(twd, lb->dn_w, @[ @(H), @(inter) ], MPSDataTypeUInt4);
        af(tsd, lb->dn_s, @[ @(H), @(inter / gs) ], MPSDataTypeFloat16);
        af(tzd, lb->dn_z, @[ @(H), @(inter / gs) ], MPSDataTypeUInt4);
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
                tkz = [gf placeholderWithShape:sc_sh dataType:kv_dt name:nil];
                tvz = [gf placeholderWithShape:sc_sh dataType:kv_dt name:nil];
                af(tkz, lb->k_zeros, sc_sh, kv_dt);
                af(tvz, lb->v_zeros, sc_sh, kv_dt);
            }
        }
        int i8_gf = (fmt == BM_SDPA_KV_I8) ? 1 : 0;
        cur = mps_paged_layer_ops(gf, cur, tn1, tn2, fcos, fsin, fbt, fmask,
                                  twqkv, tsqkv, tzqkv, tkq, tvq, tks, tvs, tkz,
                                  tvz, two, tso, tzo, twgu, tsgu, tzgu, twd,
                                  tsd, tzd, &st->pdesc, single_prev, 0, i8_gf,
                                  NULL, NULL);
    }

    MPSGraphTensor *fnf = [gf placeholderWithShape:@[ @1, @(H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"nf"];
    af(fnf, st->norm_final[VS_BASE], @[ @1, @(H) ], MPSDataTypeFloat16);
    MPSGraphTensor *fhnorm = [gf
        castTensor:mps_rmsnorm(
                       gf, [gf castTensor:cur toType:MPSDataTypeFloat32 name:nil],
                       [gf castTensor:fnf toType:MPSDataTypeFloat32 name:nil],
                       LLM_1B_EPS)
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

    // -----------------------------------------------------------------------
    // B. Single-CB stacked 16-layer MPSGraphExecutables
    //    slot 0 = stk.l1, slot 1 = stk.l0, slot 2 = stk.gnd (or stk.dqg for I8)
    // -----------------------------------------------------------------------
    MPSGraphTensorData *td_p[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_ping[0]
                                                shape:@[ @(B), @(H) ]
                                             dataType:MPSDataTypeFloat16],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_ping[1]
                                                shape:@[ @(B), @(H) ]
                                             dataType:MPSDataTypeFloat16],
    };
    MPSGraphTensorData *td_cos =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_cos16
                                                shape:@[ @(B), @1, @1, @(D / 2u) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_sin =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_sin16
                                                shape:@[ @(B), @1, @1, @(D / 2u) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_bt2d =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_bt_i32
                                                shape:bt2d_sh
                                             dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_btnd =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_bt_i32
                                                shape:btnd_sh
                                             dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_kn =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_k_new
                                                shape:@[ @(B), @(Hkv), @1, @(D) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_vn =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_v_new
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
    MPSGraphTensor *e_z = [ge placeholderWithShape:@[ @(V), @(H / (2u * gs)) ]
                                          dataType:MPSDataTypeUInt8
                                              name:@"ez"];
    MPSGraphTensor *e_out = mps_embed_w4_u8(ge, e_ti, e_w, e_s, e_z, B, H, gs);
    NSDictionary *e_ft = @{
        e_ti : [[MPSGraphShapedType alloc] initWithShape:@[ @(B) ]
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

    // B2. Single reusable paged layer execs (slots 0=L1, 1=L0, 2=alt)
    for (int variant = 0; variant < 2; variant++) {
        // variant 0 -> slots 0 (L1) & 1 (L0); variant 1 -> slot 2 (alt L1)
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
        MPSGraphTensor *lcos =
            [gl placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                            dataType:MPSDataTypeFloat16
                                name:@"cos"];
        MPSGraphTensor *lsin =
            [gl placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                            dataType:MPSDataTypeFloat16
                                name:@"sin"];
        MPSGraphTensor *lbt = [gl placeholderWithShape:cur_bt_sh
                                              dataType:MPSDataTypeInt32
                                                  name:@"bt"];
        MPSGraphTensor *lwqkv = [gl placeholderWithShape:@[ @(n_qkv), @(H) ]
                                                dataType:MPSDataTypeUInt4
                                                    name:@"wqkv"];
        MPSGraphTensor *lsqkv =
            [gl placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                            dataType:MPSDataTypeFloat16
                                name:@"sqkv"];
        MPSGraphTensor *lzqkv =
            [gl placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                            dataType:MPSDataTypeUInt4
                                name:@"zqkv"];
        MPSGraphTensor *lwo = [gl placeholderWithShape:@[ @(H), @(H) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:@"wo"];
        MPSGraphTensor *lso = [gl placeholderWithShape:@[ @(H), @(H / gs) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:@"so"];
        MPSGraphTensor *lzo = [gl placeholderWithShape:@[ @(H), @(H / gs) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:@"zo"];
        MPSGraphTensor *lwgu = [gl placeholderWithShape:@[ @(n_gu), @(H) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:@"wgu"];
        MPSGraphTensor *lsgu = [gl placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                               dataType:MPSDataTypeFloat16
                                                   name:@"sgu"];
        MPSGraphTensor *lzgu = [gl placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:@"zgu"];
        MPSGraphTensor *lwd = [gl placeholderWithShape:@[ @(H), @(inter) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:@"wd"];
        MPSGraphTensor *lsd =
            [gl placeholderWithShape:@[ @(H), @(inter / gs) ]
                            dataType:MPSDataTypeFloat16
                                name:@"sd"];
        MPSGraphTensor *lzd = [gl placeholderWithShape:@[ @(H), @(inter / gs) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:@"zd"];
        MPSGraphTensor *lkq =
            [gl placeholderWithShape:kv_sh dataType:kv_dt name:@"kq"];
        MPSGraphTensor *lvq =
            [gl placeholderWithShape:kv_sh dataType:kv_dt name:@"vq"];

        NSMutableDictionary *l_ft = [@{
            lx : [[MPSGraphShapedType alloc] initWithShape:@[ @(B), @(H) ]
                                                  dataType:MPSDataTypeFloat16],
            ln1 : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ]
                                                   dataType:MPSDataTypeFloat16],
            ln2 : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ]
                                                   dataType:MPSDataTypeFloat16],
            lcos : [[MPSGraphShapedType alloc]
                initWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                     dataType:MPSDataTypeFloat16],
            lsin : [[MPSGraphShapedType alloc]
                initWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                     dataType:MPSDataTypeFloat16],
            lbt : [[MPSGraphShapedType alloc] initWithShape:cur_bt_sh
                                                   dataType:MPSDataTypeInt32],
            lwqkv : [[MPSGraphShapedType alloc] initWithShape:@[ @(n_qkv), @(H) ]
                                                     dataType:MPSDataTypeUInt4],
            lsqkv : [[MPSGraphShapedType alloc]
                initWithShape:@[ @(n_qkv), @(H / gs) ]
                     dataType:MPSDataTypeFloat16],
            lzqkv : [[MPSGraphShapedType alloc]
                initWithShape:@[ @(n_qkv), @(H / gs) ]
                     dataType:MPSDataTypeUInt4],
            lwo : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(H) ]
                                                   dataType:MPSDataTypeUInt4],
            lso : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(H / gs) ]
                                                   dataType:MPSDataTypeFloat16],
            lzo : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(H / gs) ]
                                                   dataType:MPSDataTypeUInt4],
            lwgu : [[MPSGraphShapedType alloc] initWithShape:@[ @(n_gu), @(H) ]
                                                    dataType:MPSDataTypeUInt4],
            lsgu :
                [[MPSGraphShapedType alloc] initWithShape:@[ @(n_gu), @(H / gs) ]
                                                 dataType:MPSDataTypeFloat16],
            lzgu :
                [[MPSGraphShapedType alloc] initWithShape:@[ @(n_gu), @(H / gs) ]
                                                 dataType:MPSDataTypeUInt4],
            lwd : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(inter) ]
                                                   dataType:MPSDataTypeUInt4],
            lsd :
                [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(inter / gs) ]
                                                 dataType:MPSDataTypeFloat16],
            lzd :
                [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(inter / gs) ]
                                                 dataType:MPSDataTypeUInt4],
            lkq : [[MPSGraphShapedType alloc] initWithShape:kv_sh dataType:kv_dt],
            lvq : [[MPSGraphShapedType alloc] initWithShape:kv_sh dataType:kv_dt],
        } mutableCopy];

        MPSGraphTensor *lks = nil, *lvs = nil, *lkz = nil, *lvz = nil;
        if (fmt != BM_SDPA_KV_NATIVE) {
            lks = [gl placeholderWithShape:sc_sh
                                  dataType:MPSDataTypeFloat16
                                      name:@"ks"];
            lvs = [gl placeholderWithShape:sc_sh
                                  dataType:MPSDataTypeFloat16
                                      name:@"vs"];
            l_ft[lks] = [[MPSGraphShapedType alloc] initWithShape:sc_sh
                                                         dataType:MPSDataTypeFloat16];
            l_ft[lvs] = [[MPSGraphShapedType alloc] initWithShape:sc_sh
                                                         dataType:MPSDataTypeFloat16];
            if (kv_hz) {
                lkz = [gl placeholderWithShape:sc_sh dataType:kv_dt name:@"kz"];
                lvz = [gl placeholderWithShape:sc_sh dataType:kv_dt name:@"vz"];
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
        MPSGraphTensor *lyout = mps_paged_layer_ops(
            gl, lx, ln1, ln2, lcos, lsin, lbt, lmask, lwqkv, lsqkv, lzqkv, lkq,
            lvq, lks, lvs, lkz, lvz, lwo, lso, lzo, lwgu, lsgu, lzgu, lwd, lsd,
            lzd, &st->pdesc, single_prev, use_gnd, i8_gf, &lkr, &lv4);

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
                [NSMutableArray arrayWithCapacity:LLM_1B_LAYERS];
            NSMutableArray *all_out =
                [NSMutableArray arrayWithCapacity:LLM_1B_LAYERS];
            int ok = 1;
            for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
                const llm_paged_layer_bufs *lb = &st->layers[VS_BASE][l];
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
                    lcos : td_cos,
                    lsin : td_sin,
                    lbt : cur_bt_td,
                    lwqkv : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->qkv_w
                                    shape:@[ @(n_qkv), @(H) ]
                                 dataType:MPSDataTypeUInt4],
                    lsqkv : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->qkv_s
                                    shape:@[ @(n_qkv), @(H / gs) ]
                                 dataType:MPSDataTypeFloat16],
                    lzqkv : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->qkv_z
                                    shape:@[ @(n_qkv), @(H / gs) ]
                                 dataType:MPSDataTypeUInt4],
                    lwo : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->o_w
                                    shape:@[ @(H), @(H) ]
                                 dataType:MPSDataTypeUInt4],
                    lso : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->o_s
                                    shape:@[ @(H), @(H / gs) ]
                                 dataType:MPSDataTypeFloat16],
                    lzo : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->o_z
                                    shape:@[ @(H), @(H / gs) ]
                                 dataType:MPSDataTypeUInt4],
                    lwgu : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->gu_w
                                    shape:@[ @(n_gu), @(H) ]
                                 dataType:MPSDataTypeUInt4],
                    lsgu : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->gu_s
                                    shape:@[ @(n_gu), @(H / gs) ]
                                 dataType:MPSDataTypeFloat16],
                    lzgu : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->gu_z
                                    shape:@[ @(n_gu), @(H / gs) ]
                                 dataType:MPSDataTypeUInt4],
                    lwd : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->dn_w
                                    shape:@[ @(H), @(inter) ]
                                 dataType:MPSDataTypeUInt4],
                    lsd : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->dn_s
                                    shape:@[ @(H), @(inter / gs) ]
                                 dataType:MPSDataTypeFloat16],
                    lzd : [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:lb->dn_z
                                    shape:@[ @(H), @(inter / gs) ]
                                 dataType:MPSDataTypeUInt4],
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
                NSDictionary *lom =
                    @{lyout : td_p[(l + 1u) & 1u], lkr : td_kn, lv4 : td_vn};
                NSArray *li = nil, *lo = nil;
                if (!map_exec_io(st->stk_lay[slot], lm, lom, &li, &lo)) {
                    ok = 0;
                    break;
                }
                [all_in addObject:li];
                [all_out addObject:lo];
            }
            if (ok) {
                st->stk_lay_in[slot] = all_in;
                st->stk_lay_out[slot] = all_out;
            } else {
                st->stk_lay[slot] = nil;
            }
        }
    }

    // B3. Final RMSNorm + 128k W4A16 LM head + argMax exec for [B, H]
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
    MPSGraphTensor *hnorm = [gh
        castTensor:mps_rmsnorm(
                       gh, [gh castTensor:hx toType:MPSDataTypeFloat32 name:nil],
                       [gh castTensor:hnf toType:MPSDataTypeFloat32 name:nil],
                       LLM_1B_EPS)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *hlog = mps_w4_proj(gh, hnorm, hlw, hls, hlz);
    MPSGraphTensor *harg =
        [gh reductionArgMaximumWithTensor:hlog axis:-1 name:nil];
    NSDictionary *h_ft = @{
        hx : [[MPSGraphShapedType alloc] initWithShape:@[ @(B), @(H) ]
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
            hx : td_p[LLM_1B_LAYERS & 1u],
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

static bm_status vs_llm_paged_prepare(const vs_request *request, vs_pair *pair,
                                      llm_paged_kind kind, char *message,
                                      size_t message_size)
{
    if (request->dim_count != 2) {
        snprintf(message, message_size, "%s takes a size of BxC",
                 request->name);
        return BM_ERR_ARG;
    }
    const uint64_t b64 = request->dims[0];
    const uint64_t c64 = request->dims[1];
    if (b64 == 0u || b64 > 16u || c64 == 0u || c64 > 32768u) {
        snprintf(message, message_size,
                 "%s: invalid BxC=%llux%llu (need 1 <= B <= 16, 1 <= C <= "
                 "32768)",
                 request->name, (unsigned long long)b64,
                 (unsigned long long)c64);
        return BM_ERR_ARG;
    }

    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    bm_status status = open_metal(message, message_size);
    if (status != BM_OK) {
        return status;
    }

    llm_paged_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->batch = (uint32_t)b64;
    st->max_seq = (uint32_t)c64;
    st->corrupt = request->corrupt;

    const uint32_t B = st->batch;
    const uint32_t C = st->max_seq;
    const uint32_t BS = LLM_PAGED_BS;
    const uint32_t mbps = (C + BS - 1u) / BS;
    st->padded_s = mbps * BS;

    st->tokens = malloc((size_t)B * sizeof(uint32_t));
    st->seq_lens = malloc((size_t)B * sizeof(uint32_t));
    st->block_tables = malloc((size_t)B * mbps * sizeof(uint32_t));
    st->argmax_out[0] = calloc(B, sizeof(uint32_t));
    st->argmax_out[1] = calloc(B, sizeof(uint32_t));
    if (!st->tokens || !st->seq_lens || !st->block_tables ||
        !st->argmax_out[0] || !st->argmax_out[1]) {
        llm_paged_release(st);
        return BM_ERR_MEMORY;
    }

    // Staggered heterogeneous sequence lengths [C/4 .. C] when B > 1, else C
    uint32_t used_blks = 0u;
    uint64_t active_tokens = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t sl = C;
        if (B > 1u) {
            uint64_t lo = C / 4u;
            if (lo < 1u) {
                lo = 1u;
            }
            uint64_t frac = lo + ((uint64_t)(C - lo) * (uint64_t)b) / (B - 1u);
            uint32_t jitter = (b + 1u < B) ? ((b * 7u + 3u) % 15u) : 0u;
            sl = (frac > jitter + 1u) ? (uint32_t)(frac - jitter) : 1u;
            if (sl > C) {
                sl = C;
            }
        }
        st->seq_lens[b] = sl;
        used_blks += (sl + BS - 1u) / BS;
        active_tokens += sl;
    }
    const uint32_t num_blocks = used_blks + 4u;

    // Shuffled physical page assignment across all active blocks
    uint64_t tseed = 0x82518200ull ^ ((uint64_t)kind << 32) ^
                     ((uint64_t)B << 16) ^ (uint64_t)C;
    uint32_t *perm = malloc((size_t)num_blocks * sizeof(uint32_t));
    if (perm == NULL) {
        llm_paged_release(st);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < num_blocks; i++) {
        perm[i] = i;
    }
    for (uint32_t i = num_blocks; i > 1u; i--) {
        uint32_t j = (uint32_t)(splitmix64(&tseed) % i);
        uint32_t t = perm[i - 1u];
        perm[i - 1u] = perm[j];
        perm[j] = t;
    }
    uint32_t cur_blk = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t nb = (st->seq_lens[b] + BS - 1u) / BS;
        for (uint32_t k = 0u; k < mbps; k++) {
            st->block_tables[(size_t)b * mbps + k] =
                (k < nb) ? perm[cur_blk++] : perm[num_blocks - 1u];
        }
    }
    free(perm);

    const uint32_t H = LLM_1B_H;
    const uint32_t inter = LLM_1B_INTER;
    const uint32_t Hkv = LLM_1B_HKV;
    const uint32_t D = LLM_1B_D;
    const uint32_t gs = LLM_1B_GS;
    const uint32_t V = LLM_1B_VOCAB;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    st->n_qkv = n_qkv;
    st->n_gu = n_gu;

    for (uint32_t b = 0u; b < B; b++) {
        st->tokens[b] = (uint32_t)(splitmix64(&tseed) % V);
    }

    st->desc = (bm_llm_w4a16_desc){
        .num_layers = LLM_1B_LAYERS,
        .vocab_size = V,
        .layer =
            {
                .hidden_dim = H,
                .intermediate_dim = inter,
                .heads_q = LLM_1B_HQ,
                .heads_kv = Hkv,
                .head_dim = D,
                .group_size = gs,
                .max_seq_len = C,
                .eps = LLM_1B_EPS,
                .rope_theta = LLM_1B_THETA,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };

    bm_sdpa_kv_format kv_fmt = BM_SDPA_KV_NATIVE;
    uint32_t kv_gs = 0u;
    int kv_hz = 0;
    if (kind == LLM_PAGED_KV8) {
        kv_fmt = BM_SDPA_KV_I8;
        kv_gs = 64u;
        kv_hz = 0;
    } else if (kind == LLM_PAGED_KV4 || kind == LLM_PAGED_BATCH_KV4) {
        kv_fmt = BM_SDPA_KV_Q4;
        kv_gs = 64u;
        kv_hz = 1;
    }
    st->pdesc = (bm_transformer_w4a16_paged_kv_desc){
        .batch = B,
        .seq_q = 1u,
        .max_seq_kv = C,
        .block_size = BS,
        .num_blocks = num_blocks,
        .max_blocks_per_seq = mbps,
        .kv_format = kv_fmt,
        .kv_group_size = kv_gs,
        .kv_has_zeros = kv_hz,
    };
    status = bm_transformer_w4a16_paged_kv_desc_check(&st->desc.layer,
                                                      &st->pdesc, &st->plan);
    if (status != BM_OK) {
        llm_paged_release(st);
        snprintf(message, message_size, "%s: invalid paged KV descriptor: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    const size_t emb_wb = bm_qgemm_w_bytes(V, H);
    const size_t emb_sb = bm_qgemm_scales_count(V, H, gs) * 2u;
    const size_t emb_zb = bm_qgemm_zeros_bytes(V, H, gs);
    const size_t nw_b = (size_t)H * 2u;
    const size_t lg_b = (size_t)B * V * 2u;
    const size_t qkv_wb = bm_qgemm_w_bytes(n_qkv, H);
    const size_t qkv_sb = bm_qgemm_scales_count(n_qkv, H, gs) * 2u;
    const size_t qkv_zb = bm_qgemm_zeros_bytes(n_qkv, H, gs);
    const size_t o_wb = bm_qgemm_w_bytes(H, H);
    const size_t o_sb = bm_qgemm_scales_count(H, H, gs) * 2u;
    const size_t o_zb = bm_qgemm_zeros_bytes(H, H, gs);
    const size_t gu_wb = bm_qgemm_w_bytes(n_gu, H);
    const size_t gu_sb = bm_qgemm_scales_count(n_gu, H, gs) * 2u;
    const size_t gu_zb = bm_qgemm_zeros_bytes(n_gu, H, gs);
    const size_t dn_wb = bm_qgemm_w_bytes(H, inter);
    const size_t dn_sb = bm_qgemm_scales_count(H, inter, gs) * 2u;
    const size_t dn_zb = bm_qgemm_zeros_bytes(H, inter, gs);

    for (int side = 0; side < 2; side++) {
        st->embed_w[side] = new_shared(emb_wb);
        st->embed_s[side] = new_shared(emb_sb);
        st->embed_z[side] = new_shared(emb_zb);
        st->norm_final[side] = new_shared(nw_b);
        st->logits[side] = new_shared(lg_b);
        if (!st->embed_w[side] || !st->embed_s[side] || !st->embed_z[side] ||
            !st->norm_final[side] || !st->logits[side]) {
            llm_paged_release(st);
            snprintf(message, message_size, "%s: cannot allocate model buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
        for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
            llm_paged_layer_bufs *lb = &st->layers[side][l];
            lb->n1 = new_shared(nw_b);
            lb->n2 = new_shared(nw_b);
            lb->qkv_w = new_shared(qkv_wb);
            lb->qkv_s = new_shared(qkv_sb);
            lb->qkv_z = new_shared(qkv_zb);
            lb->o_w = new_shared(o_wb);
            lb->o_s = new_shared(o_sb);
            lb->o_z = new_shared(o_zb);
            lb->gu_w = new_shared(gu_wb);
            lb->gu_s = new_shared(gu_sb);
            lb->gu_z = new_shared(gu_zb);
            lb->dn_w = new_shared(dn_wb);
            lb->dn_s = new_shared(dn_sb);
            lb->dn_z = new_shared(dn_zb);
            lb->k_cache = new_shared(st->plan.k_cache_bytes);
            lb->v_cache = new_shared(st->plan.v_cache_bytes);
            if (st->plan.k_scale_bytes > 0u) {
                lb->k_scales = new_shared(st->plan.k_scale_bytes);
                lb->v_scales = new_shared(st->plan.v_scale_bytes);
            }
            if (st->plan.k_zero_bytes > 0u) {
                lb->k_zeros = new_shared(st->plan.k_zero_bytes);
                lb->v_zeros = new_shared(st->plan.v_zero_bytes);
            }
            if (!lb->n1 || !lb->n2 || !lb->qkv_w || !lb->qkv_s || !lb->qkv_z ||
                !lb->o_w || !lb->o_s || !lb->o_z || !lb->gu_w || !lb->gu_s ||
                !lb->gu_z || !lb->dn_w || !lb->dn_s || !lb->dn_z ||
                !lb->k_cache || !lb->v_cache ||
                (st->plan.k_scale_bytes > 0u &&
                 (!lb->k_scales || !lb->v_scales)) ||
                (st->plan.k_zero_bytes > 0u &&
                 (!lb->k_zeros || !lb->v_zeros))) {
                llm_paged_release(st);
                snprintf(message, message_size,
                         "%s: cannot allocate layer %u paged buffers",
                         request->name, l);
                return BM_ERR_MEMORY;
            }
        }
    }

    st->ours_bt = new_shared(st->plan.block_table_bytes);
    st->ours_sl = new_shared(st->plan.seq_lens_bytes);
    st->base_tok_i32 = new_shared((size_t)B * sizeof(int32_t));
    st->base_bt_i32 = new_shared((size_t)B * mbps * sizeof(int32_t));
    st->base_cos16 = new_shared((size_t)B * (D / 2u) * 2u);
    st->base_sin16 = new_shared((size_t)B * (D / 2u) * 2u);
    st->base_argmax = new_shared((size_t)B * sizeof(int32_t) > 16u
                                     ? (size_t)B * sizeof(int32_t)
                                     : 16u);
    st->base_ping[0] = new_shared((size_t)B * H * 2u);
    st->base_ping[1] = new_shared((size_t)B * H * 2u);
    st->base_k_new = new_shared((size_t)B * Hkv * D * 2u);
    st->base_v_new = new_shared((size_t)B * Hkv * D * 2u);
    if (!st->ours_bt || !st->ours_sl || !st->base_tok_i32 || !st->base_bt_i32 ||
        !st->base_cos16 || !st->base_sin16 || !st->base_argmax ||
        !st->base_ping[0] || !st->base_ping[1] || !st->base_k_new ||
        !st->base_v_new) {
        llm_paged_release(st);
        return BM_ERR_MEMORY;
    }

    // Build additive mask when B > 1 (heterogeneous continuous batching)
    if (B > 1u) {
        const uint32_t total_s = st->padded_s + 1u;
        st->base_mask = new_shared((size_t)B * total_s * 2u);
        if (!st->base_mask) {
            llm_paged_release(st);
            return BM_ERR_MEMORY;
        }
        uint16_t z0 = f32_to_f16(0.0f), ng = f32_to_f16(-65504.0f);
        uint16_t *mp = st->base_mask.contents;
        for (uint32_t b = 0u; b < B; b++) {
            uint16_t *mr = mp + (size_t)b * total_s;
            uint32_t prev = st->seq_lens[b] - 1u;
            for (uint32_t j = 0u; j < st->padded_s; j++) {
                mr[j] = (j < prev) ? z0 : ng;
            }
            mr[st->padded_s] = z0;
        }
    }

    memcpy(st->ours_bt.contents, st->block_tables, st->plan.block_table_bytes);
    memcpy(st->ours_sl.contents, st->seq_lens, st->plan.seq_lens_bytes);
    for (uint32_t b = 0u; b < B; b++) {
        ((int32_t *)st->base_tok_i32.contents)[b] = (int32_t)st->tokens[b];
        for (uint32_t k = 0u; k < mbps; k++) {
            ((int32_t *)st->base_bt_i32.contents)[(size_t)b * mbps + k] =
                (int32_t)st->block_tables[(size_t)b * mbps + k];
        }
    }
    uint16_t *c16 = st->base_cos16.contents;
    uint16_t *s16 = st->base_sin16.contents;
    for (uint32_t j = 0u; j < D / 2u; j++) {
        double invf = pow((double)LLM_1B_THETA, -2.0 * (double)j / (double)D);
        for (uint32_t b = 0u; b < B; b++) {
            double ang = (double)(st->seq_lens[b] - 1u) * invf;
            c16[(size_t)b * (D / 2u) + j] = f32_to_f16((float)cos(ang));
            s16[(size_t)b * (D / 2u) + j] = f32_to_f16((float)sin(ang));
        }
    }

    // Populate deterministic weights & paged KV pools on VS_OURS, mirror to BASE
    const float sc_h = 0.04f / sqrtf((float)H * (float)LLM_1B_LAYERS);
    const float sc_i = 0.04f / sqrtf((float)inter * (float)LLM_1B_LAYERS);
    fill_w4_fast(st->embed_w[VS_OURS].contents, st->embed_s[VS_OURS].contents,
                 st->embed_z[VS_OURS].contents, V, H, gs, 0.008f, tseed + 1u);
    fill_f16_fast(st->norm_final[VS_OURS].contents, H, tseed + 2u, 0.8f, 1.2f);
    memcpy(st->embed_w[VS_BASE].contents, st->embed_w[VS_OURS].contents, emb_wb);
    memcpy(st->embed_s[VS_BASE].contents, st->embed_s[VS_OURS].contents, emb_sb);
    memcpy(st->embed_z[VS_BASE].contents, st->embed_z[VS_OURS].contents, emb_zb);
    memcpy(st->norm_final[VS_BASE].contents, st->norm_final[VS_OURS].contents,
           nw_b);

    const size_t pool_elems = (size_t)num_blocks * Hkv * BS * D;
    uint16_t *tmp_k = (kv_fmt != BM_SDPA_KV_NATIVE)
                          ? malloc(pool_elems * 2u)
                          : NULL;
    uint16_t *tmp_v = (kv_fmt != BM_SDPA_KV_NATIVE)
                          ? malloc(pool_elems * 2u)
                          : NULL;
    if (kv_fmt != BM_SDPA_KV_NATIVE && (!tmp_k || !tmp_v)) {
        free(tmp_k);
        free(tmp_v);
        llm_paged_release(st);
        return BM_ERR_MEMORY;
    }

    for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
        uint64_t ls = tseed + 1000ull * (l + 1u);
        llm_paged_layer_bufs *lo = &st->layers[VS_OURS][l];
        llm_paged_layer_bufs *lb = &st->layers[VS_BASE][l];
        fill_f16_fast(lo->n1.contents, H, ls + 1u, 0.8f, 1.2f);
        fill_f16_fast(lo->n2.contents, H, ls + 2u, 0.8f, 1.2f);
        fill_w4_fast(lo->qkv_w.contents, lo->qkv_s.contents, lo->qkv_z.contents,
                     n_qkv, H, gs, sc_h, ls + 10u);
        fill_w4_fast(lo->o_w.contents, lo->o_s.contents, lo->o_z.contents, H, H,
                     gs, sc_h, ls + 20u);
        fill_w4_fast(lo->gu_w.contents, lo->gu_s.contents, lo->gu_z.contents,
                     n_gu, H, gs, sc_h, ls + 30u);
        fill_w4_fast(lo->dn_w.contents, lo->dn_s.contents, lo->dn_z.contents, H,
                     inter, gs, sc_i, ls + 40u);

        if (kv_fmt == BM_SDPA_KV_NATIVE) {
            fill_f16_fast(lo->k_cache.contents, pool_elems, ls + 50u, -0.4f,
                          0.4f);
            fill_f16_fast(lo->v_cache.contents, pool_elems, ls + 60u, -0.4f,
                          0.4f);
        } else {
            fill_f16_fast(tmp_k, pool_elems, ls + 50u, -0.4f, 0.4f);
            fill_f16_fast(tmp_v, pool_elems, ls + 60u, -0.4f, 0.4f);
            if (kv_fmt == BM_SDPA_KV_I8) {
                bm_sdpa_quantize_kv_i8(
                    num_blocks, Hkv, BS, D, kv_gs, kv_hz, tmp_k,
                    lo->k_cache.contents, lo->k_scales.contents,
                    kv_hz ? lo->k_zeros.contents : NULL);
                bm_sdpa_quantize_kv_i8(
                    num_blocks, Hkv, BS, D, kv_gs, kv_hz, tmp_v,
                    lo->v_cache.contents, lo->v_scales.contents,
                    kv_hz ? lo->v_zeros.contents : NULL);
            } else {
                bm_sdpa_quantize_kv_q4(
                    num_blocks, Hkv, BS, D, kv_gs, kv_hz, tmp_k,
                    lo->k_cache.contents, lo->k_scales.contents,
                    kv_hz ? lo->k_zeros.contents : NULL);
                bm_sdpa_quantize_kv_q4(
                    num_blocks, Hkv, BS, D, kv_gs, kv_hz, tmp_v,
                    lo->v_cache.contents, lo->v_scales.contents,
                    kv_hz ? lo->v_zeros.contents : NULL);
            }
        }

        memcpy(lb->n1.contents, lo->n1.contents, nw_b);
        memcpy(lb->n2.contents, lo->n2.contents, nw_b);
        memcpy(lb->qkv_w.contents, lo->qkv_w.contents, qkv_wb);
        memcpy(lb->qkv_s.contents, lo->qkv_s.contents, qkv_sb);
        memcpy(lb->qkv_z.contents, lo->qkv_z.contents, qkv_zb);
        memcpy(lb->o_w.contents, lo->o_w.contents, o_wb);
        memcpy(lb->o_s.contents, lo->o_s.contents, o_sb);
        memcpy(lb->o_z.contents, lo->o_z.contents, o_zb);
        memcpy(lb->gu_w.contents, lo->gu_w.contents, gu_wb);
        memcpy(lb->gu_s.contents, lo->gu_s.contents, gu_sb);
        memcpy(lb->gu_z.contents, lo->gu_z.contents, gu_zb);
        memcpy(lb->dn_w.contents, lo->dn_w.contents, dn_wb);
        memcpy(lb->dn_s.contents, lo->dn_s.contents, dn_sb);
        memcpy(lb->dn_z.contents, lo->dn_z.contents, dn_zb);
        memcpy(lb->k_cache.contents, lo->k_cache.contents,
               st->plan.k_cache_bytes);
        memcpy(lb->v_cache.contents, lo->v_cache.contents,
               st->plan.v_cache_bytes);
        if (st->plan.k_scale_bytes > 0u) {
            memcpy(lb->k_scales.contents, lo->k_scales.contents,
                   st->plan.k_scale_bytes);
            memcpy(lb->v_scales.contents, lo->v_scales.contents,
                   st->plan.v_scale_bytes);
        }
        if (st->plan.k_zero_bytes > 0u) {
            memcpy(lb->k_zeros.contents, lo->k_zeros.contents,
                   st->plan.k_zero_bytes);
            memcpy(lb->v_zeros.contents, lo->v_zeros.contents,
                   st->plan.v_zero_bytes);
        }
    }
    free(tmp_k);
    free(tmp_v);

    // Compute exact double-precision 16-layer paged CPU reference ONCE
    llm_paged_ref_data ref;
    status = compute_paged_ref_f64(st, &ref);
    if (status != BM_OK) {
        free(ref.logits_ref);
        free(ref.ref_argmax);
        llm_paged_release(st);
        snprintf(message, message_size, "%s: failed to compute CPU reference",
                 request->name);
        return status;
    }

    // Prepare ours multi-layer paged engine
    status = bm_llm_w4a16_create((__bridge void *)llm_device,
                                 (__bridge void *)llm_queue, &st->desc,
                                 &st->llm, message, message_size);
    if (status == BM_OK) {
        status = bm_llm_w4a16_paged_prepare(st->llm, &st->pdesc, message,
                                            message_size);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        free(ref.ref_argmax);
        llm_paged_release(st);
        return status;
    }
    for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
        llm_paged_layer_bufs *lo = &st->layers[VS_OURS][l];
        st->ours_lw[l] = (bm_transformer_w4a16_weights){
            .norm_attn_w = (__bridge void *)lo->n1,
            .norm_ffn_w = (__bridge void *)lo->n2,
            .qkv_w = (__bridge void *)lo->qkv_w,
            .qkv_s = (__bridge void *)lo->qkv_s,
            .qkv_z = (__bridge void *)lo->qkv_z,
            .o_w = (__bridge void *)lo->o_w,
            .o_s = (__bridge void *)lo->o_s,
            .o_z = (__bridge void *)lo->o_z,
            .gate_up_w = (__bridge void *)lo->gu_w,
            .gate_up_s = (__bridge void *)lo->gu_s,
            .gate_up_z = (__bridge void *)lo->gu_z,
            .down_w = (__bridge void *)lo->dn_w,
            .down_s = (__bridge void *)lo->dn_s,
            .down_z = (__bridge void *)lo->dn_z,
        };
        st->ours_kc[l] = (__bridge void *)lo->k_cache;
        st->ours_vc[l] = (__bridge void *)lo->v_cache;
        st->ours_ks[l] = (__bridge void *)lo->k_scales;
        st->ours_vs[l] = (__bridge void *)lo->v_scales;
        st->ours_kz[l] = (__bridge void *)lo->k_zeros;
        st->ours_vz[l] = (__bridge void *)lo->v_zeros;
    }
    st->ours_w = (bm_llm_w4a16_weights){
        .embed_w = (__bridge void *)st->embed_w[VS_OURS],
        .embed_s = (__bridge void *)st->embed_s[VS_OURS],
        .embed_z = (__bridge void *)st->embed_z[VS_OURS],
        .layers = st->ours_lw,
        .norm_final_w = (__bridge void *)st->norm_final[VS_OURS],
        .lm_head_w = (__bridge void *)st->embed_w[VS_OURS],
        .lm_head_s = (__bridge void *)st->embed_s[VS_OURS],
        .lm_head_z = (__bridge void *)st->embed_z[VS_OURS],
    };
    st->ours_kv = (bm_llm_w4a16_paged_kv_cache){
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

    // Build all Apple 16L paged/quantized MPSGraph formulations
    build_paged_apple_models(st);

    // Race all 6 Apple 16-layer candidates
    double cand_ns[LLM_PBASE_COUNT];
    double cand_gpu[LLM_PBASE_COUNT];
    for (int ci = 0; ci < LLM_PBASE_COUNT; ci++) {
        cand_ns[ci] = INFINITY;
        cand_gpu[ci] = 0.0;
        memset(st->logits[VS_BASE].contents, 0, lg_b);
        memset(st->base_argmax.contents, 0, st->base_argmax.length);
        status = run_paged_base_once(st, (llm_pbase_id)ci, 0, NULL);
        if (status == BM_ERR_UNSUPPORTED) {
            continue;
        }
        if (status != BM_OK) {
            free(ref.logits_ref);
            free(ref.ref_argmax);
            llm_paged_release(st);
            snprintf(message, message_size, "%s: %s failed: %s", request->name,
                     pbase_name(kind, (llm_pbase_id)ci), bm_status_str(status));
            return status;
        }
        int cpass = 0;
        char ctxt[sizeof pair->check[0]];
        check_paged_side(st, &ref, VS_BASE, &cpass, ctxt, sizeof ctxt);
        if (cpass) {
            double wns = INFINITY, gns = 0.0;
            status = trial_paged_base(st, (llm_pbase_id)ci, 0, &wns, &gns);
            if (status != BM_OK) {
                free(ref.logits_ref);
                free(ref.ref_argmax);
                llm_paged_release(st);
                return status;
            }
            cand_ns[ci] = wns;
            cand_gpu[ci] = gns;
        }
    }

    int best = 0;
    double best_ns = INFINITY;
    for (int ci = 0; ci < LLM_PBASE_COUNT; ci++) {
        if (cand_ns[ci] < best_ns) {
            best_ns = cand_ns[ci];
            best = ci;
        }
    }
    st->base_id = (llm_pbase_id)best;
    st->base_gpu_ns = cand_gpu[best];

    // Symmetric MTLSharedEvent spin-wait trial on the winning Apple candidate
    double base_ev_ns = INFINITY;
    if (isfinite(best_ns)) {
        status = trial_paged_base(st, st->base_id, 1, &base_ev_ns, NULL);
        if (status != BM_OK) {
            free(ref.logits_ref);
            free(ref.ref_argmax);
            llm_paged_release(st);
            snprintf(message, message_size, "%s: %s event trial failed: %s",
                     request->name, pbase_name(kind, (llm_pbase_id)best),
                     bm_status_str(status));
            return status;
        }
    }
    st->base_use_event = (base_ev_ns < best_ns) ? 1 : 0;

    // Trial ours (wait vs event-spin) and capture GPU duration
    double ours_wait_ns = INFINITY, ours_ev_ns = INFINITY;
    status = trial_paged_ours(st, 1, &ours_wait_ns, &st->ours_gpu_ns);
    if (status == BM_OK) {
        status = trial_paged_ours(st, 0, &ours_ev_ns, NULL);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        free(ref.ref_argmax);
        llm_paged_release(st);
        snprintf(message, message_size, "%s: ours trial failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }
    st->ours_use_wait = (ours_wait_ns < ours_ev_ns) ? 1 : 0;

    // Clean verification runs on both sides
    memset(st->logits[VS_OURS].contents, 0, lg_b);
    memset(st->logits[VS_BASE].contents, 0, lg_b);
    status = run_paged_ours_once(st, st->ours_use_wait, NULL);
    if (status == BM_OK) {
        status = run_paged_base_once(st, st->base_id, st->base_use_event, NULL);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        free(ref.ref_argmax);
        llm_paged_release(st);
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

    // Format trials (< 255 chars) & exact matching base_call for test_vs
    pair->trials[0] = '\0';
    size_t pos_str = 0u;
    for (int ci = 0; ci < LLM_PBASE_COUNT; ci++) {
        if (!isfinite(cand_ns[ci])) {
            continue;
        }
        int n_wr = snprintf(pair->trials + pos_str,
                            sizeof pair->trials - pos_str, "%s%s=%.1f",
                            pos_str == 0u ? "" : " ",
                            pbase_name(kind, (llm_pbase_id)ci), cand_ns[ci]);
        if (n_wr < 0 || (size_t)n_wr >= sizeof pair->trials - pos_str) {
            break;
        }
        pos_str += (size_t)n_wr;
    }
    if (isfinite(base_ev_ns) && pos_str < sizeof pair->trials) {
        snprintf(pair->trials + pos_str, sizeof pair->trials - pos_str,
                 "%s%s.ev=%.1f", pos_str == 0u ? "" : " ",
                 pbase_name(kind, (llm_pbase_id)best), base_ev_ns);
    }
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             pbase_name(kind, (llm_pbase_id)best),
             st->base_use_event ? ".ev" : "");

    const double layer_w_bytes =
        (double)(qkv_wb + qkv_sb + qkv_zb + o_wb + o_sb + o_zb + gu_wb + gu_sb +
                 gu_zb + dn_wb + dn_sb + dn_zb + 2u * nw_b);
    const double lm_bytes = (double)(emb_wb + emb_sb + emb_zb + nw_b);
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
    const double kv_bytes = (double)LLM_1B_LAYERS * 2.0 *
                            (double)active_tokens * (double)Hkv *
                            kv_bytes_per_tok_head;
    const double io_bytes = (double)B * H * 2.0 + (double)lg_b;
    pair->bytes = (double)LLM_1B_LAYERS * layer_w_bytes + lm_bytes + kv_bytes +
                  io_bytes;
    const double layer_flops =
        2.0 * (double)B *
            ((double)H * n_qkv + (double)H * H + 3.0 * (double)H * inter) +
        4.0 * (double)LLM_1B_HQ * (double)active_tokens * (double)D;
    pair->flops = (double)LLM_1B_LAYERS * layer_flops +
                  2.0 * (double)B * (double)V * (double)H;
    pair->calls = 1u;
    pair->state = st;
    pair->sample = llm_paged_sample;
    pair->release = llm_paged_release;
    return BM_OK;
}

bm_status vs_llm_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    if (strcmp(request->name, "llm.w4a16.paged.decode") == 0) {
        return vs_llm_paged_prepare(request, pair, LLM_PAGED_FP16, message,
                                    message_size);
    }
    if (strcmp(request->name, "llm.w4a16.kv8.decode") == 0) {
        return vs_llm_paged_prepare(request, pair, LLM_PAGED_KV8, message,
                                    message_size);
    }
    if (strcmp(request->name, "llm.w4a16.kv4.decode") == 0) {
        return vs_llm_paged_prepare(request, pair, LLM_PAGED_KV4, message,
                                    message_size);
    }
    if (strcmp(request->name, "llm.w4a16.batch.decode") == 0) {
        return vs_llm_paged_prepare(request, pair, LLM_PAGED_BATCH_KV4, message,
                                    message_size);
    }
    int is_prefill = 0;
    if (strcmp(request->name, "llm.w4a16.decode") == 0) {
        is_prefill = 0;
    } else if (strcmp(request->name, "llm.w4a16.prefill") == 0) {
        is_prefill = 1;
    } else {
        snprintf(message, message_size, "unknown llm case '%s'", request->name);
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
                 "%s: invalid MxC=%llux%llu (need 0 < M <= C <= 16384%s)",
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

    llm_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->is_prefill = is_prefill;
    st->seq_q = (uint32_t)m64;
    st->seq_kv = (uint32_t)c64;
    st->pos_offset = st->seq_kv - st->seq_q;
    st->corrupt = request->corrupt;
    st->desc = (bm_llm_w4a16_desc){
        .num_layers = LLM_1B_LAYERS,
        .vocab_size = LLM_1B_VOCAB,
        .layer =
            {
                .hidden_dim = LLM_1B_H,
                .intermediate_dim = LLM_1B_INTER,
                .heads_q = LLM_1B_HQ,
                .heads_kv = LLM_1B_HKV,
                .head_dim = LLM_1B_D,
                .group_size = LLM_1B_GS,
                .max_seq_len = st->seq_kv,
                .eps = LLM_1B_EPS,
                .rope_theta = LLM_1B_THETA,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .has_zeros = 1,
            },
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    const uint32_t H = LLM_1B_H;
    const uint32_t inter = LLM_1B_INTER;
    const uint32_t Hkv = LLM_1B_HKV;
    const uint32_t D = LLM_1B_D;
    const uint32_t gs = LLM_1B_GS;
    const uint32_t V = LLM_1B_VOCAB;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    st->n_qkv = n_qkv;
    st->n_gu = n_gu;

    st->tokens = malloc((size_t)st->seq_q * sizeof(uint32_t));
    if (st->tokens == NULL) {
        llm_release(st);
        return BM_ERR_MEMORY;
    }
    uint64_t tseed =
        0x72517200ull ^ ((uint64_t)st->seq_q << 16) ^ (uint64_t)st->seq_kv;
    for (uint32_t i = 0u; i < st->seq_q; i++) {
        st->tokens[i] = (uint32_t)(splitmix64(&tseed) % V);
    }

    const size_t emb_wb = bm_qgemm_w_bytes(V, H);
    const size_t emb_sb = bm_qgemm_scales_count(V, H, gs) * 2u;
    const size_t emb_zb = bm_qgemm_zeros_bytes(V, H, gs);
    const size_t nw_b = (size_t)H * 2u;
    const size_t lg_b = (size_t)V * 2u;
    const size_t kv_b = (size_t)Hkv * st->seq_kv * D * 2u;
    const size_t qkv_wb = bm_qgemm_w_bytes(n_qkv, H);
    const size_t qkv_sb = bm_qgemm_scales_count(n_qkv, H, gs) * 2u;
    const size_t qkv_zb = bm_qgemm_zeros_bytes(n_qkv, H, gs);
    const size_t o_wb = bm_qgemm_w_bytes(H, H);
    const size_t o_sb = bm_qgemm_scales_count(H, H, gs) * 2u;
    const size_t o_zb = bm_qgemm_zeros_bytes(H, H, gs);
    const size_t gu_wb = bm_qgemm_w_bytes(n_gu, H);
    const size_t gu_sb = bm_qgemm_scales_count(n_gu, H, gs) * 2u;
    const size_t gu_zb = bm_qgemm_zeros_bytes(n_gu, H, gs);
    const size_t dn_wb = bm_qgemm_w_bytes(H, inter);
    const size_t dn_sb = bm_qgemm_scales_count(H, inter, gs) * 2u;
    const size_t dn_zb = bm_qgemm_zeros_bytes(H, inter, gs);

    for (int side = 0; side < 2; side++) {
        st->embed_w[side] = new_shared(emb_wb);
        st->embed_s[side] = new_shared(emb_sb);
        st->embed_z[side] = new_shared(emb_zb);
        st->norm_final[side] = new_shared(nw_b);
        st->logits[side] = new_shared(lg_b);
        if (!st->embed_w[side] || !st->embed_s[side] || !st->embed_z[side] ||
            !st->norm_final[side] || !st->logits[side]) {
            llm_release(st);
            snprintf(message, message_size, "%s: cannot allocate model buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
        for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
            llm_layer_bufs *lb = &st->layers[side][l];
            lb->n1 = new_shared(nw_b);
            lb->n2 = new_shared(nw_b);
            lb->qkv_w = new_shared(qkv_wb);
            lb->qkv_s = new_shared(qkv_sb);
            lb->qkv_z = new_shared(qkv_zb);
            lb->o_w = new_shared(o_wb);
            lb->o_s = new_shared(o_sb);
            lb->o_z = new_shared(o_zb);
            lb->gu_w = new_shared(gu_wb);
            lb->gu_s = new_shared(gu_sb);
            lb->gu_z = new_shared(gu_zb);
            lb->dn_w = new_shared(dn_wb);
            lb->dn_s = new_shared(dn_sb);
            lb->dn_z = new_shared(dn_zb);
            lb->k_cache = new_shared(kv_b);
            lb->v_cache = new_shared(kv_b);
            if (!lb->n1 || !lb->n2 || !lb->qkv_w || !lb->qkv_s || !lb->qkv_z ||
                !lb->o_w || !lb->o_s || !lb->o_z || !lb->gu_w || !lb->gu_s ||
                !lb->gu_z || !lb->dn_w || !lb->dn_s || !lb->dn_z ||
                !lb->k_cache || !lb->v_cache) {
                llm_release(st);
                snprintf(message, message_size,
                         "%s: cannot allocate layer %u buffers", request->name,
                         l);
                return BM_ERR_MEMORY;
            }
        }
    }

    st->base_tok_i32 = new_shared((size_t)st->seq_q * sizeof(int32_t));
    st->base_cos16 = new_shared((size_t)st->seq_q * (D / 2u) * 2u);
    st->base_sin16 = new_shared((size_t)st->seq_q * (D / 2u) * 2u);
    st->base_argmax = new_shared(16u);
    st->base_ping[0] = new_shared((size_t)st->seq_q * H * 2u);
    st->base_ping[1] = new_shared((size_t)st->seq_q * H * 2u);
    st->base_k_new = new_shared((size_t)Hkv * st->seq_q * D * 2u);
    st->base_v_new = new_shared((size_t)Hkv * st->seq_q * D * 2u);
    if (!st->base_tok_i32 || !st->base_cos16 || !st->base_sin16 ||
        !st->base_argmax || !st->base_ping[0] || !st->base_ping[1] ||
        !st->base_k_new || !st->base_v_new) {
        llm_release(st);
        return BM_ERR_MEMORY;
    }
    if (st->pos_offset > 0u) {
        size_t hist_b = (size_t)Hkv * st->pos_offset * D * 2u;
        for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
            st->base_k_hist[l] = new_shared(hist_b);
            st->base_v_hist[l] = new_shared(hist_b);
            if (!st->base_k_hist[l] || !st->base_v_hist[l]) {
                llm_release(st);
                return BM_ERR_MEMORY;
            }
        }
    }

    // Populate deterministic realistic weights on VS_OURS and mirror to VS_BASE
    const float sc_h = 0.04f / sqrtf((float)H * (float)LLM_1B_LAYERS);
    const float sc_i = 0.04f / sqrtf((float)inter * (float)LLM_1B_LAYERS);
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

    for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
        uint64_t ls = tseed + 1000ull * (l + 1u);
        llm_layer_bufs *lo = &st->layers[VS_OURS][l];
        llm_layer_bufs *lb = &st->layers[VS_BASE][l];
        fill_f16_fast(lo->n1.contents, H, ls + 1u, 0.8f, 1.2f);
        fill_f16_fast(lo->n2.contents, H, ls + 2u, 0.8f, 1.2f);
        fill_w4_fast(lo->qkv_w.contents, lo->qkv_s.contents, lo->qkv_z.contents,
                     n_qkv, H, gs, sc_h, ls + 10u);
        fill_w4_fast(lo->o_w.contents, lo->o_s.contents, lo->o_z.contents, H, H,
                     gs, sc_h, ls + 20u);
        fill_w4_fast(lo->gu_w.contents, lo->gu_s.contents, lo->gu_z.contents,
                     n_gu, H, gs, sc_h, ls + 30u);
        fill_w4_fast(lo->dn_w.contents, lo->dn_s.contents, lo->dn_z.contents, H,
                     inter, gs, sc_i, ls + 40u);
        fill_f16_fast(lo->k_cache.contents, kv_b / 2u, ls + 50u, -0.4f, 0.4f);
        fill_f16_fast(lo->v_cache.contents, kv_b / 2u, ls + 60u, -0.4f, 0.4f);

        memcpy(lb->n1.contents, lo->n1.contents, nw_b);
        memcpy(lb->n2.contents, lo->n2.contents, nw_b);
        memcpy(lb->qkv_w.contents, lo->qkv_w.contents, qkv_wb);
        memcpy(lb->qkv_s.contents, lo->qkv_s.contents, qkv_sb);
        memcpy(lb->qkv_z.contents, lo->qkv_z.contents, qkv_zb);
        memcpy(lb->o_w.contents, lo->o_w.contents, o_wb);
        memcpy(lb->o_s.contents, lo->o_s.contents, o_sb);
        memcpy(lb->o_z.contents, lo->o_z.contents, o_zb);
        memcpy(lb->gu_w.contents, lo->gu_w.contents, gu_wb);
        memcpy(lb->gu_s.contents, lo->gu_s.contents, gu_sb);
        memcpy(lb->gu_z.contents, lo->gu_z.contents, gu_zb);
        memcpy(lb->dn_w.contents, lo->dn_w.contents, dn_wb);
        memcpy(lb->dn_s.contents, lo->dn_s.contents, dn_sb);
        memcpy(lb->dn_z.contents, lo->dn_z.contents, dn_zb);
        memcpy(lb->k_cache.contents, lo->k_cache.contents, kv_b);
        memcpy(lb->v_cache.contents, lo->v_cache.contents, kv_b);

        if (st->pos_offset > 0u) {
            for (uint32_t h = 0u; h < Hkv; h++) {
                memcpy((uint16_t *)st->base_k_hist[l].contents +
                           (size_t)h * st->pos_offset * D,
                       (const uint16_t *)lb->k_cache.contents +
                           (size_t)h * st->seq_kv * D,
                       (size_t)st->pos_offset * D * 2u);
                memcpy((uint16_t *)st->base_v_hist[l].contents +
                           (size_t)h * st->pos_offset * D,
                       (const uint16_t *)lb->v_cache.contents +
                           (size_t)h * st->seq_kv * D,
                       (size_t)st->pos_offset * D * 2u);
            }
        }
    }

    int32_t *t32 = st->base_tok_i32.contents;
    for (uint32_t i = 0u; i < st->seq_q; i++) {
        t32[i] = (int32_t)st->tokens[i];
    }
    uint16_t *c16 = st->base_cos16.contents;
    uint16_t *s16 = st->base_sin16.contents;
    for (uint32_t j = 0u; j < D / 2u; j++) {
        double invf =
            pow((double)LLM_1B_THETA, -2.0 * (double)j / (double)D);
        for (uint32_t s = 0u; s < st->seq_q; s++) {
            double ang = (double)(st->pos_offset + s) * invf;
            c16[(size_t)s * (D / 2u) + j] = f32_to_f16((float)cos(ang));
            s16[(size_t)s * (D / 2u) + j] = f32_to_f16((float)sin(ang));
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
                llm_release(st);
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

    // Compute exact double-precision 16-layer reference ONCE
    llm_ref_data ref;
    status = compute_ref_f64(st, &ref);
    if (status != BM_OK) {
        free(ref.logits_ref);
        llm_release(st);
        snprintf(message, message_size, "%s: failed to compute CPU reference",
                 request->name);
        return status;
    }

    // Prepare ours multi-layer engine
    status = bm_llm_w4a16_create((__bridge void *)llm_device,
                                 (__bridge void *)llm_queue, &st->desc,
                                 &st->llm, message, message_size);
    if (status == BM_OK) {
        status = bm_llm_w4a16_prepare(st->llm, st->seq_q, st->pos_offset,
                                      BM_LLM_AUTO, message, message_size);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        llm_release(st);
        return status;
    }
    for (uint32_t l = 0u; l < LLM_1B_LAYERS; l++) {
        llm_layer_bufs *lo = &st->layers[VS_OURS][l];
        st->ours_lw[l] = (bm_transformer_w4a16_weights){
            .norm_attn_w = (__bridge void *)lo->n1,
            .norm_ffn_w = (__bridge void *)lo->n2,
            .qkv_w = (__bridge void *)lo->qkv_w,
            .qkv_s = (__bridge void *)lo->qkv_s,
            .qkv_z = (__bridge void *)lo->qkv_z,
            .o_w = (__bridge void *)lo->o_w,
            .o_s = (__bridge void *)lo->o_s,
            .o_z = (__bridge void *)lo->o_z,
            .gate_up_w = (__bridge void *)lo->gu_w,
            .gate_up_s = (__bridge void *)lo->gu_s,
            .gate_up_z = (__bridge void *)lo->gu_z,
            .down_w = (__bridge void *)lo->dn_w,
            .down_s = (__bridge void *)lo->dn_s,
            .down_z = (__bridge void *)lo->dn_z,
        };
        st->ours_k[l] = (__bridge void *)lo->k_cache;
        st->ours_v[l] = (__bridge void *)lo->v_cache;
    }
    st->ours_w = (bm_llm_w4a16_weights){
        .embed_w = (__bridge void *)st->embed_w[VS_OURS],
        .embed_s = (__bridge void *)st->embed_s[VS_OURS],
        .embed_z = (__bridge void *)st->embed_z[VS_OURS],
        .layers = st->ours_lw,
        .norm_final_w = (__bridge void *)st->norm_final[VS_OURS],
        .lm_head_w = (__bridge void *)st->embed_w[VS_OURS],
        .lm_head_s = (__bridge void *)st->embed_s[VS_OURS],
        .lm_head_z = (__bridge void *)st->embed_z[VS_OURS],
    };
    st->ours_kv = (bm_llm_w4a16_kv_cache){.k = st->ours_k, .v = st->ours_v};

    // Build BOTH Apple monolithic 16L AND single-CB stacked 16L MPSGraphs
    build_apple_models(st);

    // Race all 5 Apple 16-layer candidates
    double cand_ns[LLM_BASE_COUNT];
    double cand_gpu[LLM_BASE_COUNT];
    for (int ci = 0; ci < LLM_BASE_COUNT; ci++) {
        cand_ns[ci] = INFINITY;
        cand_gpu[ci] = 0.0;
        memset(st->logits[VS_BASE].contents, 0, lg_b);
        memset(st->base_argmax.contents, 0, 16u);
        status = run_base_once(st, (llm_base_id)ci, 0, NULL);
        if (status == BM_ERR_UNSUPPORTED) {
            continue;
        }
        if (status != BM_OK) {
            free(ref.logits_ref);
            llm_release(st);
            snprintf(message, message_size, "%s: %s failed: %s", request->name,
                     llm_base_names[ci], bm_status_str(status));
            return status;
        }
        int cpass = 0;
        char ctxt[sizeof pair->check[0]];
        check_side(st, &ref, VS_BASE, &cpass, ctxt, sizeof ctxt);
        if (cpass) {
            double wns = INFINITY, gns = 0.0;
            status = trial_base(st, (llm_base_id)ci, 0, &wns, &gns);
            if (status != BM_OK) {
                free(ref.logits_ref);
                llm_release(st);
                return status;
            }
            cand_ns[ci] = wns;
            cand_gpu[ci] = gns;
        }
    }

    int best = 0;
    double best_ns = INFINITY;
    for (int ci = 0; ci < LLM_BASE_COUNT; ci++) {
        if (cand_ns[ci] < best_ns) {
            best_ns = cand_ns[ci];
            best = ci;
        }
    }
    st->base_id = (llm_base_id)best;
    st->base_gpu_ns = cand_gpu[best];

    // Symmetric MTLSharedEvent spin-wait trial on the winning Apple candidate
    double base_ev_ns = INFINITY;
    if (isfinite(best_ns)) {
        status = trial_base(st, st->base_id, 1, &base_ev_ns, NULL);
        if (status != BM_OK) {
            free(ref.logits_ref);
            llm_release(st);
            snprintf(message, message_size, "%s: %s event trial failed: %s",
                     request->name, llm_base_names[best],
                     bm_status_str(status));
            return status;
        }
    }
    st->base_use_event = (base_ev_ns < best_ns) ? 1 : 0;

    // Trial ours (wait vs event-spin) and capture GPU duration
    double ours_wait_ns = INFINITY, ours_ev_ns = INFINITY;
    status = trial_ours(st, 1, &ours_wait_ns, &st->ours_gpu_ns);
    if (status == BM_OK) {
        status = trial_ours(st, 0, &ours_ev_ns, NULL);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        llm_release(st);
        snprintf(message, message_size, "%s: ours trial failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }
    st->ours_gpu_use_wait = (ours_wait_ns < ours_ev_ns) ? 1 : 0;

    // Clean verification runs on both sides
    memset(st->logits[VS_OURS].contents, 0, lg_b);
    memset(st->logits[VS_BASE].contents, 0, lg_b);
    status = run_ours_once(st, st->ours_gpu_use_wait, NULL);
    if (status == BM_OK) {
        status = run_base_once(st, st->base_id, st->base_use_event, NULL);
    }
    if (status != BM_OK) {
        free(ref.logits_ref);
        llm_release(st);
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

    // Format trials and matching base_call so test_vs invariant passes cleanly
    pair->trials[0] = '\0';
    size_t pos_str = 0u;
    for (int ci = 0; ci < LLM_BASE_COUNT; ci++) {
        int n_wr = snprintf(pair->trials + pos_str,
                            sizeof pair->trials - pos_str, "%s%s=%.1f",
                            ci == 0 ? "" : " ", llm_base_names[ci],
                            cand_ns[ci]);
        if (n_wr < 0 || (size_t)n_wr >= sizeof pair->trials - pos_str) {
            break;
        }
        pos_str += (size_t)n_wr;
    }
    if (pos_str < sizeof pair->trials) {
        snprintf(pair->trials + pos_str, sizeof pair->trials - pos_str,
                 " %s.ev=%.1f", llm_base_names[best], base_ev_ns);
    }
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             llm_base_names[best], st->base_use_event ? ".ev" : "");

    const double layer_w_bytes =
        (double)(qkv_wb + qkv_sb + qkv_zb + o_wb + o_sb + o_zb + gu_wb + gu_sb +
                 gu_zb + dn_wb + dn_sb + dn_zb + 2u * nw_b);
    const double lm_bytes = (double)(emb_wb + emb_sb + emb_zb + nw_b);
    const double kv_bytes = (double)LLM_1B_LAYERS * 2.0 * (double)kv_b;
    const double io_bytes = (double)st->seq_q * H * 2.0 + (double)lg_b;
    pair->bytes = (double)LLM_1B_LAYERS * layer_w_bytes + lm_bytes + kv_bytes +
                  io_bytes;
    const double layer_flops =
        2.0 * (double)st->seq_q *
            ((double)H * n_qkv + (double)H * H + 3.0 * (double)H * inter) +
        4.0 * (double)LLM_1B_HQ * (double)st->seq_q * (double)st->seq_kv *
            (double)D * (st->seq_q > 1u ? 0.5 : 1.0);
    pair->flops =
        (double)LLM_1B_LAYERS * layer_flops + 2.0 * (double)V * (double)H;
    pair->calls = 1u;
    pair->state = st;
    pair->sample = llm_sample;
    pair->release = llm_release;
    return BM_OK;
}
