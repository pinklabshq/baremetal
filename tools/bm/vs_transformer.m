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

#include <baremetal/qgemm.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/transformer.h>

// Llama-3 8B layer geometry
#define TR_LLAMA3_H 4096u
#define TR_LLAMA3_INTER 14336u
#define TR_LLAMA3_HQ 32u
#define TR_LLAMA3_HKV 8u
#define TR_LLAMA3_D 128u
#define TR_LLAMA3_GS 64u
#define TR_LLAMA3_EPS 1e-5f
#define TR_LLAMA3_THETA 500000.0f

#define TR_TRIAL_SAMPLES 5
#define TR_TRIAL_WARM_NS 15000000ull
#define TR_SPIN_TIMEOUT_NS 10000000000ull
#define TR_SAMPLE_TOKENS 8u
#define TR_OUT_ATOL 5e-3
#define TR_OUT_RTOL 5e-3
#define TR_KV_ATOL 3e-3
#define TR_KV_RTOL 3e-3

typedef enum tr_base_id {
    TR_BASE_SEP_L1 = 0,
    TR_BASE_SEP_L0 = 1,
    TR_BASE_FUS_L1 = 2,
    TR_BASE_FUS_L0 = 3,
    TR_BASE_EXEC = 4,
    TR_BASE_COUNT = 5,
} tr_base_id;

static const char *const tr_base_names[TR_BASE_COUNT] = {
    "mps.sep.l1", "mps.sep.l0", "mps.fus.l1", "mps.fus.l0", "mps.exec",
};

static id<MTLDevice> tr_device;
static id<MTLCommandQueue> tr_queue;
static id<MTLSharedEvent> tr_event;
static uint64_t tr_signals;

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
    if (tr_device != nil) {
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
    tr_device = dev;
    tr_queue = q;
    tr_event = ev;
    return BM_OK;
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [tr_device newBufferWithLength:bytes > 0u ? bytes : 16u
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

    uint16_t scale_lut[8];
    for (int v = 0; v < 8; v++) {
        scale_lut[v] = f32_to_f16(((float)(v + 1) / 8.0f) * max_scale);
    }
    const size_t sc_cnt = bm_qgemm_scales_count(n, k, gs);
    size_t i = 0u;
    for (; i + 8u <= sc_cnt; i += 8u) {
        uint64_t r = splitmix64(&s);
        for (size_t j = 0u; j < 8u; j++) {
            sc[i + j] = scale_lut[(r >> (j * 3u)) & 7u];
        }
    }
    for (; i < sc_cnt; i++) {
        sc[i] = scale_lut[splitmix64(&s) & 7u];
    }

    // Zero-mean affine zero-points in [6, 9] (mean 7.5 == mean of uniform uint4)
    const size_t zb = bm_qgemm_zeros_bytes(n, k, gs);
    for (size_t b = 0u; b < zb; b++) {
        uint64_t r = splitmix64(&s);
        uint8_t z0 = (uint8_t)(6u + (r & 3u));
        uint8_t z1 = (uint8_t)(6u + ((r >> 2) & 3u));
        z[b] = (uint8_t)(z0 | (z1 << 4));
    }
}

typedef struct tr_vs_state {
    int is_prefill;
    bm_transformer_w4a16_desc desc;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t pos_offset;
    uint32_t n_qkv;
    uint32_t n_gu;
    int corrupt;

    tr_base_id base_id;
    int base_use_event;
    int ours_gpu_use_wait;
    double base_gpu_ns;
    double ours_gpu_ns;

    // Separate inputs/outputs per side (VS_BASE = 0, VS_OURS = 1)
    id<MTLBuffer> x[2];
    id<MTLBuffer> out[2];
    id<MTLBuffer> k_cache[2];
    id<MTLBuffer> v_cache[2];
    id<MTLBuffer> norm1_w[2];
    id<MTLBuffer> norm2_w[2];
    id<MTLBuffer> w_qkv[2];
    id<MTLBuffer> s_qkv[2];
    id<MTLBuffer> z_qkv[2];
    id<MTLBuffer> w_o[2];
    id<MTLBuffer> s_o[2];
    id<MTLBuffer> z_o[2];
    id<MTLBuffer> w_gu[2];
    id<MTLBuffer> s_gu[2];
    id<MTLBuffer> z_gu[2];
    id<MTLBuffer> w_dn[2];
    id<MTLBuffer> s_dn[2];
    id<MTLBuffer> z_dn[2];

    // Separate weight views for Apple's separate-weight graph candidate
    id<MTLBuffer> sep_wq;
    id<MTLBuffer> sep_sq;
    id<MTLBuffer> sep_zq;
    id<MTLBuffer> sep_wk;
    id<MTLBuffer> sep_sk;
    id<MTLBuffer> sep_zk;
    id<MTLBuffer> sep_wv;
    id<MTLBuffer> sep_sv;
    id<MTLBuffer> sep_zv;
    id<MTLBuffer> sep_wg;
    id<MTLBuffer> sep_sg;
    id<MTLBuffer> sep_zg;
    id<MTLBuffer> sep_wu;
    id<MTLBuffer> sep_su;
    id<MTLBuffer> sep_zu;

    // Apple MPSGraph auxiliary buffers (RoPE tables, KV history, outputs, mask)
    id<MTLBuffer> base_cos16;
    id<MTLBuffer> base_sin16;
    id<MTLBuffer> base_k_hist;
    id<MTLBuffer> base_v_hist;
    id<MTLBuffer> base_k_new;
    id<MTLBuffer> base_v_new;
    id<MTLBuffer> base_mask;

    // Ours engine
    bm_transformer_w4a16 *layer;
    bm_transformer_w4a16_weights ours_w;

    // Apple MPSGraph candidates: 0 = separate, 1 = fused, plus compiled exec
    MPSGraph *graph[2];
    NSDictionary *feeds[2];
    NSDictionary *ftypes[2];
    NSDictionary *results[2];
    NSArray<MPSGraphTensor *> *targets[2];
    MPSGraphExecutionDescriptor *exec_l0;
    MPSGraphExecutable *exec;
    NSArray<MPSGraphTensorData *> *exec_inputs;
    NSArray<MPSGraphTensorData *> *exec_results;
} tr_vs_state;

static void tr_release(void *ctx)
{
    tr_vs_state *st = ctx;
    if (st == NULL) {
        return;
    }
    bm_transformer_w4a16_free(st->layer);
    for (int side = 0; side < 2; side++) {
        st->x[side] = nil;
        st->out[side] = nil;
        st->k_cache[side] = nil;
        st->v_cache[side] = nil;
        st->norm1_w[side] = nil;
        st->norm2_w[side] = nil;
        st->w_qkv[side] = nil;
        st->s_qkv[side] = nil;
        st->z_qkv[side] = nil;
        st->w_o[side] = nil;
        st->s_o[side] = nil;
        st->z_o[side] = nil;
        st->w_gu[side] = nil;
        st->s_gu[side] = nil;
        st->z_gu[side] = nil;
        st->w_dn[side] = nil;
        st->s_dn[side] = nil;
        st->z_dn[side] = nil;
    }
    st->sep_wq = nil;
    st->sep_sq = nil;
    st->sep_zq = nil;
    st->sep_wk = nil;
    st->sep_sk = nil;
    st->sep_zk = nil;
    st->sep_wv = nil;
    st->sep_sv = nil;
    st->sep_zv = nil;
    st->sep_wg = nil;
    st->sep_sg = nil;
    st->sep_zg = nil;
    st->sep_wu = nil;
    st->sep_su = nil;
    st->sep_zu = nil;
    st->base_cos16 = nil;
    st->base_sin16 = nil;
    st->base_k_hist = nil;
    st->base_v_hist = nil;
    st->base_k_new = nil;
    st->base_v_new = nil;
    st->base_mask = nil;
    for (int g = 0; g < 2; g++) {
        st->graph[g] = nil;
        st->feeds[g] = nil;
        st->ftypes[g] = nil;
        st->results[g] = nil;
        st->targets[g] = nil;
    }
    st->exec_l0 = nil;
    st->exec = nil;
    st->exec_inputs = nil;
    st->exec_results = nil;
    free(st);
}

static bm_status wait_event_spin(id<MTLCommandBuffer> cb, uint64_t val)
{
    uint64_t deadline = bm_cpu_now_ns() + TR_SPIN_TIMEOUT_NS;
    while (tr_event.signaledValue < val) {
        if (bm_cpu_now_ns() > deadline) {
            [tr_event waitUntilSignaledValue:val timeoutMS:1000];
            if (tr_event.signaledValue < val) {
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

static bm_status run_base_once(const tr_vs_state *st, tr_base_id cand,
                               int use_event, double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [tr_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *cb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        if (cand == TR_BASE_EXEC) {
            if (st->exec == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->exec encodeToCommandBuffer:cb
                                inputsArray:st->exec_inputs
                               resultsArray:st->exec_results
                        executionDescriptor:nil];
        } else {
            int gi = (cand == TR_BASE_FUS_L1 || cand == TR_BASE_FUS_L0) ? 1 : 0;
            int is_l0 =
                (cand == TR_BASE_SEP_L0 || cand == TR_BASE_FUS_L0) ? 1 : 0;
            [st->graph[gi] encodeToCommandBuffer:cb
                                           feeds:st->feeds[gi]
                                targetOperations:nil
                               resultsDictionary:st->results[gi]
                             executionDescriptor:is_l0 ? st->exec_l0 : nil];
        }
        if (use_event && gpu_ns_out == NULL) {
            uint64_t val = ++tr_signals;
            [cb encodeSignalEvent:tr_event value:val];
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

static bm_status run_ours_once(const tr_vs_state *st, int force_wait,
                               double *gpu_ns_out)
{
    double dummy = 0.0;
    double *gptr = gpu_ns_out != NULL ? gpu_ns_out
                                      : (force_wait ? &dummy : NULL);
    return bm_transformer_w4a16_run(
        st->layer, &st->ours_w, (__bridge void *)st->x[VS_OURS],
        (__bridge void *)st->k_cache[VS_OURS],
        (__bridge void *)st->v_cache[VS_OURS],
        (__bridge void *)st->out[VS_OURS], st->seq_q, st->pos_offset,
        BM_TRANSFORMER_AUTO, gptr);
}

static bm_status tr_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    tr_vs_state *st = ctx;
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
// Fast parallel double-precision reference via chunked dequant + cblas_dgemm
// ---------------------------------------------------------------------------

static void dequant_rows_f64_par(const uint8_t *w, const uint16_t *sc,
                                 const uint8_t *z, uint32_t r0, uint32_t rcnt,
                                 uint32_t k, uint32_t gs, double *out)
{
    const uint32_t ng = k / gs;
    const uint32_t k_half = k / 2u;
    dispatch_apply(rcnt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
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

static bm_status w4_matmul_f64_fast(const double *a, uint32_t m, uint32_t n_off,
                                    uint32_t n_cnt, uint32_t k, uint32_t gs,
                                    const uint8_t *w, const uint16_t *sc,
                                    const uint8_t *z, double *c, uint32_t ldc)
{
    const uint32_t chunk = 512u;
    double *wbuf = malloc((size_t)chunk * k * sizeof(double));
    if (wbuf == NULL) {
        return BM_ERR_MEMORY;
    }
    for (uint32_t r = 0u; r < n_cnt; r += chunk) {
        uint32_t rc = (r + chunk <= n_cnt) ? chunk : (n_cnt - r);
        dequant_rows_f64_par(w, sc, z, n_off + r, rc, k, gs, wbuf);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)rc,
                    (int)k, 1.0, a, (int)k, wbuf, (int)k, 0.0, c + r, (int)ldc);
    }
    free(wbuf);
    return BM_OK;
}

typedef struct tr_ref_data {
    uint32_t n_toks;
    uint32_t tok_idx[TR_SAMPLE_TOKENS];
    double *out_ref; // [n_toks, H]
    double *k_ref;   // [n_toks, Hkv * D]
    double *v_ref;   // [n_toks, Hkv * D]
} tr_ref_data;

static void pick_sample_tokens(uint32_t M, uint32_t *out, uint32_t *cnt_out)
{
    if (M <= TR_SAMPLE_TOKENS) {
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
    uint64_t rng = 0x705370ull ^ M;
    while (cnt < TR_SAMPLE_TOKENS) {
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

static bm_status compute_ref_f64(const tr_vs_state *st, tr_ref_data *ref)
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
    const uint32_t gs = st->desc.group_size;
    const uint32_t kv_dim = Hkv * D;

    pick_sample_tokens(M, ref->tok_idx, &ref->n_toks);
    const uint32_t S = ref->n_toks;

    ref->out_ref = malloc((size_t)S * H * sizeof(double));
    ref->k_ref = malloc((size_t)S * kv_dim * sizeof(double));
    ref->v_ref = malloc((size_t)S * kv_dim * sizeof(double));
    double *h1_all = malloc((size_t)M * H * sizeof(double));
    double *kv_new = malloc((size_t)M * (2u * kv_dim) * sizeof(double));
    double *k_full = malloc((size_t)Hkv * C * D * sizeof(double));
    double *v_full = malloc((size_t)Hkv * C * D * sizeof(double));
    double *x_s = malloc((size_t)S * H * sizeof(double));
    double *h1_s = malloc((size_t)S * H * sizeof(double));
    double *q_s = malloc((size_t)S * H * sizeof(double));
    double *attn_s = calloc((size_t)S * H, sizeof(double));
    double *o_s = malloc((size_t)S * H * sizeof(double));
    double *res_s = malloc((size_t)S * H * sizeof(double));
    double *h2_s = malloc((size_t)S * H * sizeof(double));
    double *gu_s = malloc((size_t)S * st->n_gu * sizeof(double));
    double *ffn_s = malloc((size_t)S * inter * sizeof(double));
    double *dn_s = malloc((size_t)S * H * sizeof(double));
    double *scores = malloc((size_t)C * sizeof(double));
    if (!ref->out_ref || !ref->k_ref || !ref->v_ref || !h1_all || !kv_new ||
        !k_full || !v_full || !x_s || !h1_s || !q_s || !attn_s || !o_s ||
        !res_s || !h2_s || !gu_s || !ffn_s || !dn_s || !scores) {
        free(h1_all);
        free(kv_new);
        free(k_full);
        free(v_full);
        free(x_s);
        free(h1_s);
        free(q_s);
        free(attn_s);
        free(o_s);
        free(res_s);
        free(h2_s);
        free(gu_s);
        free(ffn_s);
        free(dn_s);
        free(scores);
        return BM_ERR_MEMORY;
    }

    const uint16_t *xp = st->x[VS_OURS].contents;
    const uint16_t *n1p = st->norm1_w[VS_OURS].contents;
    const uint16_t *n2p = st->norm2_w[VS_OURS].contents;
    const uint16_t *kinit = st->k_cache[VS_OURS].contents;
    const uint16_t *vinit = st->v_cache[VS_OURS].contents;

    // 1. RMSNorm for all M tokens (needed for K/V across all positions 0..M-1)
    for (uint32_t r = 0u; r < M; r++) {
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            double v = (double)f16_to_f32(xp[(size_t)r * H + j]);
            ss += v * v;
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)st->desc.eps);
        for (uint32_t j = 0u; j < H; j++) {
            h1_all[(size_t)r * H + j] = (double)f16_to_f32(xp[(size_t)r * H + j]) *
                                        inv * (double)f16_to_f32(n1p[j]);
        }
    }
    for (uint32_t si = 0u; si < S; si++) {
        uint32_t r = ref->tok_idx[si];
        for (uint32_t j = 0u; j < H; j++) {
            x_s[(size_t)si * H + j] = (double)f16_to_f32(xp[(size_t)r * H + j]);
            h1_s[(size_t)si * H + j] = h1_all[(size_t)r * H + j];
        }
    }

    // 2. K and V projections for all M tokens; Q projection for S sampled tokens
    bm_status status = w4_matmul_f64_fast(
        h1_all, M, H, 2u * kv_dim, H, gs, st->w_qkv[VS_OURS].contents,
        st->s_qkv[VS_OURS].contents, st->z_qkv[VS_OURS].contents, kv_new,
        2u * kv_dim);
    if (status == BM_OK) {
        status = w4_matmul_f64_fast(
            h1_s, S, 0u, H, H, gs, st->w_qkv[VS_OURS].contents,
            st->s_qkv[VS_OURS].contents, st->z_qkv[VS_OURS].contents, q_s, H);
    }

    // 3. Populate full KV cache (history + rotated K_new + V_new)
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
        // Record sampled tokens' expected K and V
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

        // 4. Rotate Q for sampled tokens + exact causal GQA SDPA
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

        // 5..8. O -> Res+RMSNorm -> Gate+Up -> SwiGLU -> Down -> ResAdd
        status = w4_matmul_f64_fast(
            attn_s, S, 0u, H, H, gs, st->w_o[VS_OURS].contents,
            st->s_o[VS_OURS].contents, st->z_o[VS_OURS].contents, o_s, H);
    }
    if (status == BM_OK) {
        for (uint32_t si = 0u; si < S; si++) {
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                double v = x_s[(size_t)si * H + j] + o_s[(size_t)si * H + j];
                res_s[(size_t)si * H + j] = v;
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)st->desc.eps);
            for (uint32_t j = 0u; j < H; j++) {
                h2_s[(size_t)si * H + j] =
                    res_s[(size_t)si * H + j] * inv * (double)f16_to_f32(n2p[j]);
            }
        }
        status = w4_matmul_f64_fast(
            h2_s, S, 0u, st->n_gu, H, gs, st->w_gu[VS_OURS].contents,
            st->s_gu[VS_OURS].contents, st->z_gu[VS_OURS].contents, gu_s,
            st->n_gu);
    }
    if (status == BM_OK) {
        for (uint32_t si = 0u; si < S; si++) {
            for (uint32_t j = 0u; j < inter; j++) {
                double gv = gu_s[(size_t)si * st->n_gu + j];
                double uv = gu_s[(size_t)si * st->n_gu + inter + j];
                ffn_s[(size_t)si * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
            }
        }
        status = w4_matmul_f64_fast(
            ffn_s, S, 0u, H, inter, gs, st->w_dn[VS_OURS].contents,
            st->s_dn[VS_OURS].contents, st->z_dn[VS_OURS].contents, dn_s, H);
    }
    if (status == BM_OK) {
        for (size_t i = 0u; i < (size_t)S * H; i++) {
            ref->out_ref[i] = res_s[i] + dn_s[i];
        }
    }

    free(h1_all);
    free(kv_new);
    free(k_full);
    free(v_full);
    free(x_s);
    free(h1_s);
    free(q_s);
    free(attn_s);
    free(o_s);
    free(res_s);
    free(h2_s);
    free(gu_s);
    free(ffn_s);
    free(dn_s);
    free(scores);
    return status;
}

static void check_side(const tr_vs_state *st, const tr_ref_data *ref, int side,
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

    uint64_t checked = 0u;
    uint64_t failed = 0u;
    double max_err = 0.0;
    double tol_at_max = 0.0;

    for (uint32_t si = 0u; si < ref->n_toks; si++) {
        uint32_t t = ref->tok_idx[si];
        // Check all H output columns for sampled token t
        const uint16_t *orow = op + (size_t)t * H;
        const double *rrow = ref->out_ref + (size_t)si * H;
        for (uint32_t j = 0u; j < H; j++) {
            float gv = f16_to_f32(orow[j]);
            double err = fabs((double)gv - rrow[j]);
            double tol = TR_OUT_ATOL + TR_OUT_RTOL * fabs(rrow[j]);
            if (!isfinite(gv) || err > tol) {
                failed++;
            }
            if (isfinite(err) && err >= max_err) {
                max_err = err;
                tol_at_max = tol;
            }
            checked++;
        }
        // Check appended K and V cache slices for sampled token t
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
                double kt = TR_KV_ATOL + TR_KV_RTOL * fabs(kr[d]);
                if (!isfinite(kg) || ke > kt) {
                    failed++;
                }
                if (isfinite(ke) && ke >= max_err) {
                    max_err = ke;
                    tol_at_max = kt;
                }
                float vg = f16_to_f32(vp[d]);
                double ve = fabs((double)vg - vr[d]);
                double vt = TR_KV_ATOL + TR_KV_RTOL * fabs(vr[d]);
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

    *pass_out = (failed == 0u);
    double gns = (side == VS_BASE) ? st->base_gpu_ns : st->ours_gpu_ns;
    snprintf(text, size,
             "toks=%u checked=%llu failed=%llu max_err=%.3g tol=%.3g "
             "gpu_ns=%.1f",
             ref->n_toks, (unsigned long long)checked,
             (unsigned long long)failed, max_err, tol_at_max, gns);
}

// ---------------------------------------------------------------------------
// Apple MPSGraph end-to-end quantized Llama-3 layer builder (separate & fused)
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

static void build_apple_graph(tr_vs_state *st, int fused)
{
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t H = st->desc.hidden_dim;
    const uint32_t inter = st->desc.intermediate_dim;
    const uint32_t Hq = st->desc.heads_q;
    const uint32_t Hkv = st->desc.heads_kv;
    const uint32_t D = st->desc.head_dim;
    const uint32_t gs = st->desc.group_size;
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
    MPSGraphTensor *tc = [g placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                                        dataType:MPSDataTypeFloat16
                                            name:@"cos"];
    MPSGraphTensor *ts = [g placeholderWithShape:@[ @1, @1, @(M), @(D / 2u) ]
                                        dataType:MPSDataTypeFloat16
                                            name:@"sin"];
    add_feed(tx, st->x[VS_BASE], @[ @(M), @(H) ], MPSDataTypeFloat16);
    add_feed(tn1, st->norm1_w[VS_BASE], @[ @1, @(H) ], MPSDataTypeFloat16);
    add_feed(tn2, st->norm2_w[VS_BASE], @[ @1, @(H) ], MPSDataTypeFloat16);
    add_feed(tc, st->base_cos16, @[ @1, @1, @(M), @(D / 2u) ],
             MPSDataTypeFloat16);
    add_feed(ts, st->base_sin16, @[ @1, @1, @(M), @(D / 2u) ],
             MPSDataTypeFloat16);

    MPSGraphTensor *xf = [g castTensor:tx toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *h1 = [g
        castTensor:mps_rmsnorm(g, xf,
                               [g castTensor:tn1
                                      toType:MPSDataTypeFloat32
                                        name:nil],
                               st->desc.eps)
            toType:MPSDataTypeFloat16
              name:nil];

    MPSGraphTensor *qf = nil, *kf = nil, *vf = nil;
    if (fused) {
        MPSGraphTensor *tw = [g placeholderWithShape:@[ @(n_qkv), @(H) ]
                                            dataType:MPSDataTypeUInt4
                                                name:@"wqkv"];
        MPSGraphTensor *tsq = [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"sqkv"];
        MPSGraphTensor *tz = [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                            dataType:MPSDataTypeUInt4
                                                name:@"zqkv"];
        add_feed(tw, st->w_qkv[VS_BASE], @[ @(n_qkv), @(H) ], MPSDataTypeUInt4);
        add_feed(tsq, st->s_qkv[VS_BASE], @[ @(n_qkv), @(H / gs) ],
                 MPSDataTypeFloat16);
        add_feed(tz, st->z_qkv[VS_BASE], @[ @(n_qkv), @(H / gs) ],
                 MPSDataTypeUInt4);
        MPSGraphTensor *qkv = mps_w4_proj(g, h1, tw, tsq, tz);
        qf = [g sliceTensor:qkv dimension:1 start:0 length:H name:nil];
        kf = [g sliceTensor:qkv dimension:1 start:H length:Hkv * D name:nil];
        vf = [g sliceTensor:qkv
                  dimension:1
                      start:H + Hkv * D
                     length:Hkv * D
                       name:nil];
    } else {
        MPSGraphTensor *twq = [g placeholderWithShape:@[ @(H), @(H) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"wq"];
        MPSGraphTensor *tsq = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"sq"];
        MPSGraphTensor *tzq = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"zq"];
        MPSGraphTensor *twk = [g placeholderWithShape:@[ @(Hkv * D), @(H) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"wk"];
        MPSGraphTensor *tsk = [g placeholderWithShape:@[ @(Hkv * D), @(H / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"sk"];
        MPSGraphTensor *tzk = [g placeholderWithShape:@[ @(Hkv * D), @(H / gs) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"zk"];
        MPSGraphTensor *twv = [g placeholderWithShape:@[ @(Hkv * D), @(H) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"wv"];
        MPSGraphTensor *tsv = [g placeholderWithShape:@[ @(Hkv * D), @(H / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"sv"];
        MPSGraphTensor *tzv = [g placeholderWithShape:@[ @(Hkv * D), @(H / gs) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"zv"];
        add_feed(twq, st->sep_wq, @[ @(H), @(H) ], MPSDataTypeUInt4);
        add_feed(tsq, st->sep_sq, @[ @(H), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzq, st->sep_zq, @[ @(H), @(H / gs) ], MPSDataTypeUInt4);
        add_feed(twk, st->sep_wk, @[ @(Hkv * D), @(H) ], MPSDataTypeUInt4);
        add_feed(tsk, st->sep_sk, @[ @(Hkv * D), @(H / gs) ],
                 MPSDataTypeFloat16);
        add_feed(tzk, st->sep_zk, @[ @(Hkv * D), @(H / gs) ], MPSDataTypeUInt4);
        add_feed(twv, st->sep_wv, @[ @(Hkv * D), @(H) ], MPSDataTypeUInt4);
        add_feed(tsv, st->sep_sv, @[ @(Hkv * D), @(H / gs) ],
                 MPSDataTypeFloat16);
        add_feed(tzv, st->sep_zv, @[ @(Hkv * D), @(H / gs) ], MPSDataTypeUInt4);
        qf = mps_w4_proj(g, h1, twq, tsq, tzq);
        kf = mps_w4_proj(g, h1, twk, tsk, tzk);
        vf = mps_w4_proj(g, h1, twv, tsv, tzv);
    }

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
    MPSGraphTensor *qr = mps_rope_half(g, q4, tc, ts, D / 2u);
    MPSGraphTensor *kr = mps_rope_half(g, k4, tc, ts, D / 2u);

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

    MPSGraphTensor *att_flat =
        [g reshapeTensor:[g transposeTensor:att4
                                  dimension:1
                              withDimension:2
                                       name:nil]
               withShape:@[ @(M), @(H) ]
                    name:nil];

    MPSGraphTensor *two = [g placeholderWithShape:@[ @(H), @(H) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"wo"];
    MPSGraphTensor *tso = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"so"];
    MPSGraphTensor *tzo = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"zo"];
    add_feed(two, st->w_o[VS_BASE], @[ @(H), @(H) ], MPSDataTypeUInt4);
    add_feed(tso, st->s_o[VS_BASE], @[ @(H), @(H / gs) ], MPSDataTypeFloat16);
    add_feed(tzo, st->z_o[VS_BASE], @[ @(H), @(H / gs) ], MPSDataTypeUInt4);
    MPSGraphTensor *o_out = mps_w4_proj(g, att_flat, two, tso, tzo);

    MPSGraphTensor *res_f = [g
        additionWithPrimaryTensor:xf
                  secondaryTensor:[g castTensor:o_out
                                         toType:MPSDataTypeFloat32
                                           name:nil]
                             name:nil];
    MPSGraphTensor *h2 = [g
        castTensor:mps_rmsnorm(g, res_f,
                               [g castTensor:tn2
                                      toType:MPSDataTypeFloat32
                                        name:nil],
                               st->desc.eps)
            toType:MPSDataTypeFloat16
              name:nil];

    MPSGraphTensor *gt = nil, *ut = nil;
    if (fused) {
        MPSGraphTensor *twgu = [g placeholderWithShape:@[ @(n_gu), @(H) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:@"wgu"];
        MPSGraphTensor *tsgu = [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:@"sgu"];
        MPSGraphTensor *tzgu = [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                              dataType:MPSDataTypeUInt4
                                                  name:@"zgu"];
        add_feed(twgu, st->w_gu[VS_BASE], @[ @(n_gu), @(H) ], MPSDataTypeUInt4);
        add_feed(tsgu, st->s_gu[VS_BASE], @[ @(n_gu), @(H / gs) ],
                 MPSDataTypeFloat16);
        add_feed(tzgu, st->z_gu[VS_BASE], @[ @(n_gu), @(H / gs) ],
                 MPSDataTypeUInt4);
        MPSGraphTensor *gu = mps_w4_proj(g, h2, twgu, tsgu, tzgu);
        gt = [g sliceTensor:gu dimension:1 start:0 length:inter name:nil];
        ut = [g sliceTensor:gu dimension:1 start:inter length:inter name:nil];
    } else {
        MPSGraphTensor *twg = [g placeholderWithShape:@[ @(inter), @(H) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"wg"];
        MPSGraphTensor *tsg = [g placeholderWithShape:@[ @(inter), @(H / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"sg"];
        MPSGraphTensor *tzg = [g placeholderWithShape:@[ @(inter), @(H / gs) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"zg"];
        MPSGraphTensor *twu = [g placeholderWithShape:@[ @(inter), @(H) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"wu"];
        MPSGraphTensor *tsu = [g placeholderWithShape:@[ @(inter), @(H / gs) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"su"];
        MPSGraphTensor *tzu = [g placeholderWithShape:@[ @(inter), @(H / gs) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:@"zu"];
        add_feed(twg, st->sep_wg, @[ @(inter), @(H) ], MPSDataTypeUInt4);
        add_feed(tsg, st->sep_sg, @[ @(inter), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzg, st->sep_zg, @[ @(inter), @(H / gs) ], MPSDataTypeUInt4);
        add_feed(twu, st->sep_wu, @[ @(inter), @(H) ], MPSDataTypeUInt4);
        add_feed(tsu, st->sep_su, @[ @(inter), @(H / gs) ], MPSDataTypeFloat16);
        add_feed(tzu, st->sep_zu, @[ @(inter), @(H / gs) ], MPSDataTypeUInt4);
        gt = mps_w4_proj(g, h2, twg, tsg, tzg);
        ut = mps_w4_proj(g, h2, twu, tsu, tzu);
    }

    MPSGraphTensor *gf32 =
        [g castTensor:gt toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *uf32 =
        [g castTensor:ut toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *silu =
        [g multiplicationWithPrimaryTensor:gf32
                           secondaryTensor:[g sigmoidWithTensor:gf32 name:nil]
                                      name:nil];
    MPSGraphTensor *ffn =
        [g castTensor:[g multiplicationWithPrimaryTensor:silu
                                         secondaryTensor:uf32
                                                    name:nil]
               toType:MPSDataTypeFloat16
                 name:nil];

    MPSGraphTensor *twd = [g placeholderWithShape:@[ @(H), @(inter) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"wd"];
    MPSGraphTensor *tsd = [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"sd"];
    MPSGraphTensor *tzd = [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"zd"];
    add_feed(twd, st->w_dn[VS_BASE], @[ @(H), @(inter) ], MPSDataTypeUInt4);
    add_feed(tsd, st->s_dn[VS_BASE], @[ @(H), @(inter / gs) ],
             MPSDataTypeFloat16);
    add_feed(tzd, st->z_dn[VS_BASE], @[ @(H), @(inter / gs) ],
             MPSDataTypeUInt4);
    MPSGraphTensor *dn_out = mps_w4_proj(g, ffn, twd, tsd, tzd);
    MPSGraphTensor *yout = [g
        castTensor:[g additionWithPrimaryTensor:res_f
                                secondaryTensor:[g castTensor:dn_out
                                                       toType:MPSDataTypeFloat32
                                                         name:nil]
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

    st->graph[fused] = g;
    st->feeds[fused] = feeds;
    st->ftypes[fused] = ftypes;
    st->results[fused] = @{yout : d_out, kr : d_kn, v4 : d_vn};
    st->targets[fused] = @[ yout, kr, v4 ];
}

static bm_status trial_base(const tr_vs_state *st, tr_base_id cand,
                            int use_event, double *wall_ns_out,
                            double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 3 || warmed < TR_TRIAL_WARM_NS; w++) {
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
    double walls[TR_TRIAL_SAMPLES];
    double gpus[TR_TRIAL_SAMPLES];
    for (int i = 0; i < TR_TRIAL_SAMPLES; i++) {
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
    qsort(walls, TR_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[TR_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, TR_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[TR_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_ours(const tr_vs_state *st, int force_wait,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 5 || warmed < TR_TRIAL_WARM_NS; w++) {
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
    double walls[TR_TRIAL_SAMPLES];
    double gpus[TR_TRIAL_SAMPLES];
    for (int i = 0; i < TR_TRIAL_SAMPLES; i++) {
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
    qsort(walls, TR_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[TR_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, TR_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[TR_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

bm_status vs_transformer_prepare(const vs_request *request, vs_pair *pair,
                                 char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    int is_prefill = 0;
    if (strcmp(request->name, "transformer.w4a16.decode") == 0) {
        is_prefill = 0;
    } else if (strcmp(request->name, "transformer.w4a16.prefill") == 0) {
        is_prefill = 1;
    } else {
        snprintf(message, message_size, "unknown transformer case '%s'",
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

    tr_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->is_prefill = is_prefill;
    st->seq_q = (uint32_t)m64;
    st->seq_kv = (uint32_t)c64;
    st->pos_offset = st->seq_kv - st->seq_q;
    st->corrupt = request->corrupt;
    st->desc = (bm_transformer_w4a16_desc){
        .hidden_dim = TR_LLAMA3_H,
        .intermediate_dim = TR_LLAMA3_INTER,
        .heads_q = TR_LLAMA3_HQ,
        .heads_kv = TR_LLAMA3_HKV,
        .head_dim = TR_LLAMA3_D,
        .group_size = TR_LLAMA3_GS,
        .max_seq_len = st->seq_kv,
        .eps = TR_LLAMA3_EPS,
        .rope_theta = TR_LLAMA3_THETA,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .has_zeros = 1,
    };
    const uint32_t H = TR_LLAMA3_H;
    const uint32_t inter = TR_LLAMA3_INTER;
    const uint32_t Hkv = TR_LLAMA3_HKV;
    const uint32_t D = TR_LLAMA3_D;
    const uint32_t gs = TR_LLAMA3_GS;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    st->n_qkv = n_qkv;
    st->n_gu = n_gu;

    const size_t x_b = (size_t)st->seq_q * H * 2u;
    const size_t kv_b = (size_t)Hkv * st->seq_kv * D * 2u;
    const size_t nw_b = (size_t)H * 2u;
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
        st->x[side] = new_shared(x_b);
        st->out[side] = new_shared(x_b);
        st->k_cache[side] = new_shared(kv_b);
        st->v_cache[side] = new_shared(kv_b);
        st->norm1_w[side] = new_shared(nw_b);
        st->norm2_w[side] = new_shared(nw_b);
        st->w_qkv[side] = new_shared(qkv_wb);
        st->s_qkv[side] = new_shared(qkv_sb);
        st->z_qkv[side] = new_shared(qkv_zb);
        st->w_o[side] = new_shared(o_wb);
        st->s_o[side] = new_shared(o_sb);
        st->z_o[side] = new_shared(o_zb);
        st->w_gu[side] = new_shared(gu_wb);
        st->s_gu[side] = new_shared(gu_sb);
        st->z_gu[side] = new_shared(gu_zb);
        st->w_dn[side] = new_shared(dn_wb);
        st->s_dn[side] = new_shared(dn_sb);
        st->z_dn[side] = new_shared(dn_zb);
        if (!st->x[side] || !st->out[side] || !st->k_cache[side] ||
            !st->v_cache[side] || !st->norm1_w[side] || !st->norm2_w[side] ||
            !st->w_qkv[side] || !st->s_qkv[side] || !st->z_qkv[side] ||
            !st->w_o[side] || !st->s_o[side] || !st->z_o[side] ||
            !st->w_gu[side] || !st->s_gu[side] || !st->z_gu[side] ||
            !st->w_dn[side] || !st->s_dn[side] || !st->z_dn[side]) {
            tr_release(st);
            snprintf(message, message_size, "%s: cannot allocate layer buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
    }

    // Separate weight buffers for Apple's separate-projection graph baseline
    const size_t q_wb = bm_qgemm_w_bytes(H, H);
    const size_t q_sb = bm_qgemm_scales_count(H, H, gs) * 2u;
    const size_t q_zb = bm_qgemm_zeros_bytes(H, H, gs);
    const size_t kvp_wb = bm_qgemm_w_bytes(Hkv * D, H);
    const size_t kvp_sb = bm_qgemm_scales_count(Hkv * D, H, gs) * 2u;
    const size_t kvp_zb = bm_qgemm_zeros_bytes(Hkv * D, H, gs);
    const size_t i_wb = bm_qgemm_w_bytes(inter, H);
    const size_t i_sb = bm_qgemm_scales_count(inter, H, gs) * 2u;
    const size_t i_zb = bm_qgemm_zeros_bytes(inter, H, gs);

    st->sep_wq = new_shared(q_wb);
    st->sep_sq = new_shared(q_sb);
    st->sep_zq = new_shared(q_zb);
    st->sep_wk = new_shared(kvp_wb);
    st->sep_sk = new_shared(kvp_sb);
    st->sep_zk = new_shared(kvp_zb);
    st->sep_wv = new_shared(kvp_wb);
    st->sep_sv = new_shared(kvp_sb);
    st->sep_zv = new_shared(kvp_zb);
    st->sep_wg = new_shared(i_wb);
    st->sep_sg = new_shared(i_sb);
    st->sep_zg = new_shared(i_zb);
    st->sep_wu = new_shared(i_wb);
    st->sep_su = new_shared(i_sb);
    st->sep_zu = new_shared(i_zb);
    st->base_cos16 = new_shared((size_t)st->seq_q * (D / 2u) * 2u);
    st->base_sin16 = new_shared((size_t)st->seq_q * (D / 2u) * 2u);
    st->base_k_new = new_shared((size_t)Hkv * st->seq_q * D * 2u);
    st->base_v_new = new_shared((size_t)Hkv * st->seq_q * D * 2u);
    if (st->pos_offset > 0u) {
        st->base_k_hist = new_shared((size_t)Hkv * st->pos_offset * D * 2u);
        st->base_v_hist = new_shared((size_t)Hkv * st->pos_offset * D * 2u);
    }
    if (!st->sep_wq || !st->sep_sq || !st->sep_zq || !st->sep_wk ||
        !st->sep_sk || !st->sep_zk || !st->sep_wv || !st->sep_sv ||
        !st->sep_zv || !st->sep_wg || !st->sep_sg || !st->sep_zg ||
        !st->sep_wu || !st->sep_su || !st->sep_zu || !st->base_cos16 ||
        !st->base_sin16 || !st->base_k_new || !st->base_v_new ||
        (st->pos_offset > 0u && (!st->base_k_hist || !st->base_v_hist))) {
        tr_release(st);
        snprintf(message, message_size,
                 "%s: cannot allocate baseline Metal buffers", request->name);
        return BM_ERR_MEMORY;
    }

    // Populate deterministic inputs and realistic zero-mean W4A16 weights
    const uint64_t sseed =
        0x70517000ull ^ ((uint64_t)st->seq_q << 16) ^ (uint64_t)st->seq_kv;
    fill_f16_fast(st->x[VS_OURS].contents, (size_t)st->seq_q * H, sseed + 1u,
                  -1.0f, 1.0f);
    fill_f16_fast(st->k_cache[VS_OURS].contents, (size_t)Hkv * st->seq_kv * D,
                  sseed + 2u, -0.6f, 0.6f);
    fill_f16_fast(st->v_cache[VS_OURS].contents, (size_t)Hkv * st->seq_kv * D,
                  sseed + 3u, -0.6f, 0.6f);
    fill_f16_fast(st->norm1_w[VS_OURS].contents, H, sseed + 4u, 0.75f, 1.25f);
    fill_f16_fast(st->norm2_w[VS_OURS].contents, H, sseed + 5u, 0.75f, 1.25f);
    fill_w4_fast(st->w_qkv[VS_OURS].contents, st->s_qkv[VS_OURS].contents,
                 st->z_qkv[VS_OURS].contents, n_qkv, H, gs, 0.004f, sseed + 6u);
    fill_w4_fast(st->w_o[VS_OURS].contents, st->s_o[VS_OURS].contents,
                 st->z_o[VS_OURS].contents, H, H, gs, 0.004f, sseed + 7u);
    fill_w4_fast(st->w_gu[VS_OURS].contents, st->s_gu[VS_OURS].contents,
                 st->z_gu[VS_OURS].contents, n_gu, H, gs, 0.004f, sseed + 8u);
    fill_w4_fast(st->w_dn[VS_OURS].contents, st->s_dn[VS_OURS].contents,
                 st->z_dn[VS_OURS].contents, H, inter, gs, 0.002f, sseed + 9u);

    // Copy identical inputs to VS_BASE's own buffers
    memcpy(st->x[VS_BASE].contents, st->x[VS_OURS].contents, x_b);
    memcpy(st->k_cache[VS_BASE].contents, st->k_cache[VS_OURS].contents, kv_b);
    memcpy(st->v_cache[VS_BASE].contents, st->v_cache[VS_OURS].contents, kv_b);
    memcpy(st->norm1_w[VS_BASE].contents, st->norm1_w[VS_OURS].contents, nw_b);
    memcpy(st->norm2_w[VS_BASE].contents, st->norm2_w[VS_OURS].contents, nw_b);
    memcpy(st->w_qkv[VS_BASE].contents, st->w_qkv[VS_OURS].contents, qkv_wb);
    memcpy(st->s_qkv[VS_BASE].contents, st->s_qkv[VS_OURS].contents, qkv_sb);
    memcpy(st->z_qkv[VS_BASE].contents, st->z_qkv[VS_OURS].contents, qkv_zb);
    memcpy(st->w_o[VS_BASE].contents, st->w_o[VS_OURS].contents, o_wb);
    memcpy(st->s_o[VS_BASE].contents, st->s_o[VS_OURS].contents, o_sb);
    memcpy(st->z_o[VS_BASE].contents, st->z_o[VS_OURS].contents, o_zb);
    memcpy(st->w_gu[VS_BASE].contents, st->w_gu[VS_OURS].contents, gu_wb);
    memcpy(st->s_gu[VS_BASE].contents, st->s_gu[VS_OURS].contents, gu_sb);
    memcpy(st->z_gu[VS_BASE].contents, st->z_gu[VS_OURS].contents, gu_zb);
    memcpy(st->w_dn[VS_BASE].contents, st->w_dn[VS_OURS].contents, dn_wb);
    memcpy(st->s_dn[VS_BASE].contents, st->s_dn[VS_OURS].contents, dn_sb);
    memcpy(st->z_dn[VS_BASE].contents, st->z_dn[VS_OURS].contents, dn_zb);

    // Slice separate Q, K, V, Gate, Up weight buffers for Apple sep baseline
    // (All row*ng counts are exact multiples of 64 -> byte-aligned zeros_u4.)
    memcpy(st->sep_wq.contents, st->w_qkv[VS_BASE].contents, q_wb);
    memcpy(st->sep_wk.contents, (uint8_t *)st->w_qkv[VS_BASE].contents + q_wb,
           kvp_wb);
    memcpy(st->sep_wv.contents,
           (uint8_t *)st->w_qkv[VS_BASE].contents + q_wb + kvp_wb, kvp_wb);
    memcpy(st->sep_sq.contents, st->s_qkv[VS_BASE].contents, q_sb);
    memcpy(st->sep_sk.contents, (uint8_t *)st->s_qkv[VS_BASE].contents + q_sb,
           kvp_sb);
    memcpy(st->sep_sv.contents,
           (uint8_t *)st->s_qkv[VS_BASE].contents + q_sb + kvp_sb, kvp_sb);
    memcpy(st->sep_zq.contents, st->z_qkv[VS_BASE].contents, q_zb);
    memcpy(st->sep_zk.contents, (uint8_t *)st->z_qkv[VS_BASE].contents + q_zb,
           kvp_zb);
    memcpy(st->sep_zv.contents,
           (uint8_t *)st->z_qkv[VS_BASE].contents + q_zb + kvp_zb, kvp_zb);
    memcpy(st->sep_wg.contents, st->w_gu[VS_BASE].contents, i_wb);
    memcpy(st->sep_wu.contents, (uint8_t *)st->w_gu[VS_BASE].contents + i_wb,
           i_wb);
    memcpy(st->sep_sg.contents, st->s_gu[VS_BASE].contents, i_sb);
    memcpy(st->sep_su.contents, (uint8_t *)st->s_gu[VS_BASE].contents + i_sb,
           i_sb);
    memcpy(st->sep_zg.contents, st->z_gu[VS_BASE].contents, i_zb);
    memcpy(st->sep_zu.contents, (uint8_t *)st->z_gu[VS_BASE].contents + i_zb,
           i_zb);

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

    uint16_t *c16 = st->base_cos16.contents;
    uint16_t *s16 = st->base_sin16.contents;
    for (uint32_t j = 0u; j < D / 2u; j++) {
        double invf =
            pow((double)TR_LLAMA3_THETA, -2.0 * (double)j / (double)D);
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
            st->base_mask =
                new_shared((size_t)st->seq_q * st->seq_kv * 2u);
            if (!st->base_mask) {
                tr_release(st);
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

    // Compute exact double-precision reference ONCE (shared inputs!)
    tr_ref_data ref;
    status = compute_ref_f64(st, &ref);
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.k_ref);
        free(ref.v_ref);
        tr_release(st);
        snprintf(message, message_size, "%s: failed to compute CPU reference",
                 request->name);
        return status;
    }

    // Prepare ours engine
    status = bm_transformer_w4a16_create((__bridge void *)tr_device,
                                         (__bridge void *)tr_queue, &st->desc,
                                         &st->layer, message, message_size);
    if (status == BM_OK) {
        status = bm_transformer_w4a16_prepare(st->layer, st->seq_q,
                                              st->pos_offset,
                                              BM_TRANSFORMER_AUTO, message,
                                              message_size);
    }
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.k_ref);
        free(ref.v_ref);
        tr_release(st);
        return status;
    }
    st->ours_w = (bm_transformer_w4a16_weights){
        .norm_attn_w = (__bridge void *)st->norm1_w[VS_OURS],
        .norm_ffn_w = (__bridge void *)st->norm2_w[VS_OURS],
        .qkv_w = (__bridge void *)st->w_qkv[VS_OURS],
        .qkv_s = (__bridge void *)st->s_qkv[VS_OURS],
        .qkv_z = (__bridge void *)st->z_qkv[VS_OURS],
        .o_w = (__bridge void *)st->w_o[VS_OURS],
        .o_s = (__bridge void *)st->s_o[VS_OURS],
        .o_z = (__bridge void *)st->z_o[VS_OURS],
        .gate_up_w = (__bridge void *)st->w_gu[VS_OURS],
        .gate_up_s = (__bridge void *)st->s_gu[VS_OURS],
        .gate_up_z = (__bridge void *)st->z_gu[VS_OURS],
        .down_w = (__bridge void *)st->w_dn[VS_OURS],
        .down_s = (__bridge void *)st->s_dn[VS_OURS],
        .down_z = (__bridge void *)st->z_dn[VS_OURS],
    };

    // Build Apple MPSGraph separate & fused layer graphs
    MPSGraphCompilationDescriptor *cd_l0 = [MPSGraphCompilationDescriptor new];
    cd_l0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->exec_l0 = [MPSGraphExecutionDescriptor new];
    st->exec_l0.compilationDescriptor = cd_l0;
    build_apple_graph(st, 0);
    build_apple_graph(st, 1);

    // Race Apple's 4 graph candidates (sep.l1, sep.l0, fus.l1, fus.l0)
    double cand_ns[TR_BASE_COUNT];
    double cand_gpu[TR_BASE_COUNT];
    for (int i = 0; i < TR_BASE_COUNT; i++) {
        cand_ns[i] = INFINITY;
        cand_gpu[i] = 0.0;
    }
    int best_graph = TR_BASE_FUS_L1;
    double best_graph_ns = INFINITY;

    for (int ci = 0; ci < 4; ci++) {
        memset(st->out[VS_BASE].contents, 0, x_b);
        status = run_base_once(st, (tr_base_id)ci, 0, NULL);
        if (status != BM_OK) {
            free(ref.out_ref);
            free(ref.k_ref);
            free(ref.v_ref);
            tr_release(st);
            snprintf(message, message_size, "%s: %s failed: %s", request->name,
                     tr_base_names[ci], bm_status_str(status));
            return status;
        }
        int cpass = 0;
        char ctxt[sizeof pair->check[0]];
        check_side(st, &ref, VS_BASE, &cpass, ctxt, sizeof ctxt);
        if (cpass) {
            double wns = INFINITY, gns = 0.0;
            status = trial_base(st, (tr_base_id)ci, 0, &wns, &gns);
            if (status != BM_OK) {
                free(ref.out_ref);
                free(ref.k_ref);
                free(ref.v_ref);
                tr_release(st);
                return status;
            }
            cand_ns[ci] = wns;
            cand_gpu[ci] = gns;
            if (wns < best_graph_ns) {
                best_graph_ns = wns;
                best_graph = ci;
            }
        }
    }

    // Compile MPSGraphExecutable on the winning graph formulation (Level1)
    int win_fused =
        (best_graph == TR_BASE_FUS_L1 || best_graph == TR_BASE_FUS_L0) ? 1 : 0;
    MPSGraphCompilationDescriptor *cd_exec =
        [MPSGraphCompilationDescriptor new];
    cd_exec.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:tr_device];
    st->exec = [st->graph[win_fused] compileWithDevice:gdev
                                                 feeds:st->ftypes[win_fused]
                                         targetTensors:st->targets[win_fused]
                                      targetOperations:nil
                                 compilationDescriptor:cd_exec];
    if (st->exec != nil) {
        NSMutableArray<MPSGraphTensorData *> *ordered_in =
            [NSMutableArray new];
        NSMutableArray<MPSGraphTensorData *> *ordered_out =
            [NSMutableArray new];
        int ok_exec = 1;
        for (MPSGraphTensor *ft in st->exec.feedTensors) {
            MPSGraphTensorData *td = st->feeds[win_fused][ft];
            if (td == nil) {
                ok_exec = 0;
                break;
            }
            [ordered_in addObject:td];
        }
        if (ok_exec) {
            for (MPSGraphTensor *tt in st->exec.targetTensors) {
                MPSGraphTensorData *td = st->results[win_fused][tt];
                if (td == nil) {
                    ok_exec = 0;
                    break;
                }
                [ordered_out addObject:td];
            }
        }
        if (ok_exec && ordered_out.count == 3u) {
            st->exec_inputs = ordered_in;
            st->exec_results = ordered_out;
            memset(st->out[VS_BASE].contents, 0, x_b);
            memset(st->base_k_new.contents, 0,
                   (size_t)Hkv * st->seq_q * D * 2u);
            memset(st->base_v_new.contents, 0,
                   (size_t)Hkv * st->seq_q * D * 2u);
            if (run_base_once(st, TR_BASE_EXEC, 0, NULL) == BM_OK) {
                int epass = 0;
                char etxt[sizeof pair->check[0]];
                check_side(st, &ref, VS_BASE, &epass, etxt, sizeof etxt);
                if (epass) {
                    double wns = INFINITY, gns = 0.0;
                    if (trial_base(st, TR_BASE_EXEC, 0, &wns, &gns) == BM_OK) {
                        cand_ns[TR_BASE_EXEC] = wns;
                        cand_gpu[TR_BASE_EXEC] = gns;
                    }
                }
            }
        } else {
            st->exec = nil;
        }
    }

    int best = 0;
    double best_ns = INFINITY;
    for (int ci = 0; ci < TR_BASE_COUNT; ci++) {
        if (cand_ns[ci] < best_ns) {
            best_ns = cand_ns[ci];
            best = ci;
        }
    }
    st->base_id = (tr_base_id)best;
    st->base_gpu_ns = cand_gpu[best];

    // Symmetric MTLSharedEvent spin-wait trial on the winning Apple candidate!
    double base_ev_ns = INFINITY;
    if (isfinite(best_ns)) {
        status = trial_base(st, st->base_id, 1, &base_ev_ns, NULL);
        if (status != BM_OK) {
            free(ref.out_ref);
            free(ref.k_ref);
            free(ref.v_ref);
            tr_release(st);
            snprintf(message, message_size, "%s: %s event trial failed: %s",
                     request->name, tr_base_names[best], bm_status_str(status));
            return status;
        }
    }
    st->base_use_event = (base_ev_ns < best_ns) ? 1 : 0;

    // Trial ours (wait vs event-spin) and capture pure GPU time
    double ours_wait_ns = INFINITY, ours_ev_ns = INFINITY;
    status = trial_ours(st, 1, &ours_wait_ns, &st->ours_gpu_ns);
    if (status == BM_OK) {
        status = trial_ours(st, 0, &ours_ev_ns, NULL);
    }
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.k_ref);
        free(ref.v_ref);
        tr_release(st);
        snprintf(message, message_size, "%s: ours trial failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }
    st->ours_gpu_use_wait = (ours_wait_ns < ours_ev_ns) ? 1 : 0;

    // Clean verification runs on both sides
    memset(st->out[VS_OURS].contents, 0, x_b);
    memset(st->out[VS_BASE].contents, 0, x_b);
    status = run_ours_once(st, st->ours_gpu_use_wait, NULL);
    if (status == BM_OK) {
        status = run_base_once(st, st->base_id, st->base_use_event, NULL);
    }
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.k_ref);
        free(ref.v_ref);
        tr_release(st);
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

    // Format trials and matching base_call so test_vs.c invariant passes 100%
    pair->trials[0] = '\0';
    size_t pos_str = 0u;
    for (int ci = 0; ci < TR_BASE_COUNT; ci++) {
        int n_wr = snprintf(pair->trials + pos_str,
                            sizeof pair->trials - pos_str, "%s%s=%.1f",
                            ci == 0 ? "" : " ", tr_base_names[ci], cand_ns[ci]);
        if (n_wr < 0 || (size_t)n_wr >= sizeof pair->trials - pos_str) {
            break;
        }
        pos_str += (size_t)n_wr;
    }
    if (pos_str < sizeof pair->trials) {
        snprintf(pair->trials + pos_str, sizeof pair->trials - pos_str,
                 " %s.ev=%.1f", tr_base_names[best], base_ev_ns);
    }
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             tr_base_names[best], st->base_use_event ? ".ev" : "");

    // Ideal DRAM bytes (weights + scales + zeros + KV cache + activations)
    const double weight_bytes =
        (double)(qkv_wb + qkv_sb + qkv_zb + o_wb + o_sb + o_zb + gu_wb + gu_sb +
                 gu_zb + dn_wb + dn_sb + dn_zb + 2u * nw_b);
    const double kv_traffic = 2.0 * (double)kv_b;
    const double act_traffic = 2.0 * (double)x_b;
    pair->bytes = weight_bytes + kv_traffic + act_traffic;
    pair->flops =
        2.0 * (double)st->seq_q *
            ((double)H * n_qkv + (double)H * H + 3.0 * (double)H * inter) +
        4.0 * (double)TR_LLAMA3_HQ * (double)st->seq_q * (double)st->seq_kv *
            (double)D * (st->seq_q > 1u ? 0.5 : 1.0);
    pair->calls = 1u;
    pair->state = st;
    pair->sample = tr_sample;
    pair->release = tr_release;
    return BM_OK;
}
