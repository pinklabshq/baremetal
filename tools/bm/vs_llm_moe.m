// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#undef I
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/llm_moe.h>
#include <baremetal/qgemm.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define LM_MOE_MAX_LAYERS 8u
#define LM_MOE_TRIAL_SAMPLES 5
#define LM_MOE_TRIAL_WARM_NS 15000000ull
#define LM_MOE_SPIN_NS 2000000ull
#define LM_MOE_TIMEOUT_MS 60000

// Qwen3-30B-A3B authentic geometry (decoupled q_dim = 4096 != H = 2048, QK-norm)
#define Q3_H 2048u
#define Q3_HQ 32u
#define Q3_HKV 4u
#define Q3_D 128u
#define Q3_E 128u
#define Q3_K 8u
#define Q3_INTER 768u
#define Q3_GS 64u
#define Q3_V 151936u
#define Q3_EPS 1e-6f
#define Q3_THETA 1000000.0f
#define Q3_LLM_LAYERS 8u

// Mixtral-8x7B authentic geometry (q_dim = 4096 == H = 4096, no QK-norm)
#define MX_H 4096u
#define MX_HQ 32u
#define MX_HKV 8u
#define MX_D 128u
#define MX_E 8u
#define MX_K 2u
#define MX_INTER 14336u
#define MX_GS 64u
#define MX_EPS 1e-5f
#define MX_THETA 1000000.0f

typedef enum lm_moe_base_id {
    LM_BASE_ACT_L1 = 0,
    LM_BASE_ACT_L0 = 1,
    LM_BASE_ACT_EX = 2,
    LM_BASE_FULL_EX = 3,
    LM_BASE_COUNT = 4,
} lm_moe_base_id;

static const char *const lm_base_names[LM_BASE_COUNT] = {
    "mps.act.l1", "mps.act.l0", "mps.act.ex", "mps.full.ex",
};

static id<MTLDevice> lm_dev;
static id<MTLCommandQueue> lm_queue;
static id<MTLSharedEvent> lm_event;
static uint64_t lm_signals;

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
    uint16_t b = 0u;
    memcpy(&b, &h, 2);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h = 0;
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
    if (lm_dev != nil) {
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
    lm_dev = dev;
    lm_queue = q;
    lm_event = ev;
    return BM_OK;
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [lm_dev newBufferWithLength:bytes > 0u ? bytes : 16u
                               options:MTLResourceStorageModeShared];
}

static bm_status wait_cb(id<MTLCommandBuffer> cb, int use_event)
{
    if (!use_event) {
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                              : BM_ERR_GPU;
    }
    uint64_t sig = ++lm_signals;
    [cb encodeSignalEvent:lm_event value:sig];
    [cb commit];
    uint64_t deadline = bm_cpu_now_ns() + LM_MOE_SPIN_NS;
    BOOL ok = YES;
    while (lm_event.signaledValue < sig) {
        if (bm_cpu_now_ns() > deadline) {
            ok = [lm_event waitUntilSignaledValue:sig
                                        timeoutMS:LM_MOE_TIMEOUT_MS];
            break;
        }
        __asm__ volatile("yield");
    }
    return (ok && cb.status != MTLCommandBufferStatusError) ? BM_OK
                                                            : BM_ERR_GPU;
}

static void fill_f16_range(uint16_t *p, size_t n, uint64_t seed, float lo,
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

static void fill_w4_block(uint8_t *w, uint16_t *sc, uint8_t *z, size_t rows,
                          size_t cols, uint32_t gs, float max_scale,
                          uint64_t seed)
{
    uint16_t slut[8];
    for (int v = 0; v < 8; v++) {
        slut[v] = f32_to_f16(((float)(v + 1) / 8.0f) * max_scale);
    }
    const size_t row_wb = cols >> 1;
    const size_t ng = cols / gs;
    const size_t row_zb = (ng + 1u) >> 1; // exact when ng is even (always here)
    const size_t wb = rows * row_wb;
    const size_t sc_cnt = rows * ng;
    const size_t zb = (sc_cnt + 1u) >> 1;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const size_t chunks = (wb >= (1u << 20)) ? 10u : 1u;
    if (chunks == 1u) {
        uint64_t s = seed | 1ull;
        uint64_t *w64 = (uint64_t *)w;
        for (size_t i = 0u; i < (wb >> 3); i++) w64[i] = splitmix64(&s);
        for (size_t i = (wb & ~7ull); i < wb; i++)
            w[i] = (uint8_t)(splitmix64(&s) & 0xFFu);
        for (size_t i = 0u; i < sc_cnt; i++)
            sc[i] = slut[splitmix64(&s) & 7u];
        for (size_t i = 0u; i < zb; i++) {
            uint64_t r = splitmix64(&s);
            z[i] = (uint8_t)((6u + (r & 3u)) | ((6u + ((r >> 2) & 3u)) << 4));
        }
        return;
    }
    (void)row_zb;
    const uint16_t *slut_p = slut;
    dispatch_apply(chunks, dq, ^(size_t c) {
      size_t r0 = (c * rows) / chunks;
      size_t r1 = ((c + 1u) * rows) / chunks;
      uint64_t s = (seed ^ (c * 0x9e3779b97f4a7c15ull)) | 1ull;
      uint8_t *wp = w + r0 * row_wb;
      size_t cwb = (r1 - r0) * row_wb;
      uint64_t *w64 = (uint64_t *)wp;
      for (size_t i = 0u; i < (cwb >> 3); i++) w64[i] = splitmix64(&s);
      for (size_t i = (cwb & ~7ull); i < cwb; i++)
          wp[i] = (uint8_t)(splitmix64(&s) & 0xFFu);
      uint16_t *sp = sc + r0 * ng;
      size_t csc = (r1 - r0) * ng;
      for (size_t i = 0u; i < csc; i++) sp[i] = slut_p[splitmix64(&s) & 7u];
      if ((ng & 1u) == 0u) {
          uint8_t *zp = z + (r0 * ng >> 1);
          size_t czb = (r1 - r0) * (ng >> 1);
          for (size_t i = 0u; i < czb; i++) {
              uint64_t r = splitmix64(&s);
              zp[i] = (uint8_t)((6u + (r & 3u)) | ((6u + ((r >> 2) & 3u)) << 4));
          }
      }
    });
    if ((ng & 1u) != 0u) {
        uint64_t s = (seed ^ 0x55AA55AAull) | 1ull;
        for (size_t i = 0u; i < zb; i++) {
            uint64_t r = splitmix64(&s);
            z[i] = (uint8_t)((6u + (r & 3u)) | ((6u + ((r >> 2) & 3u)) << 4));
        }
    }
}

static void parallel_memcpy(void *dst, const void *src, size_t bytes)
{
    if (bytes < (1u << 21)) {
        memcpy(dst, src, bytes);
        return;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const size_t chunks = 10u;
    dispatch_apply(chunks, dq, ^(size_t c) {
      size_t b0 = (c * bytes) / chunks;
      size_t b1 = ((c + 1u) * bytes) / chunks;
      memcpy((uint8_t *)dst + b0, (const uint8_t *)src + b0, b1 - b0);
    });
}

static int map_exec_io(MPSGraphExecutable *exec,
                       NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fm,
                       NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *tm,
                       NSArray<MPSGraphTensorData *> *__autoreleasing *in_out,
                       NSArray<MPSGraphTensorData *> *__autoreleasing *res_out)
{
    NSMutableArray<MPSGraphTensorData *> *ins =
        [NSMutableArray arrayWithCapacity:exec.feedTensors.count];
    for (MPSGraphTensor *t in exec.feedTensors) {
        MPSGraphTensorData *td = fm[t];
        if (td == nil) return 0;
        [ins addObject:td];
    }
    NSMutableArray<MPSGraphTensorData *> *outs =
        [NSMutableArray arrayWithCapacity:exec.targetTensors.count];
    for (MPSGraphTensor *t in exec.targetTensors) {
        MPSGraphTensorData *td = tm[t];
        if (td == nil) return 0;
        [outs addObject:td];
    }
    *in_out = ins;
    *res_out = outs;
    return 1;
}

// ---------------------------------------------------------------------------
// Benchmark State
// ---------------------------------------------------------------------------

typedef struct lm_layer_ours {
    id<MTLBuffer> na, nf, qn, kn;
    id<MTLBuffer> qkv_w, qkv_s, qkv_z;
    id<MTLBuffer> o_w, o_s, o_z;
    id<MTLBuffer> w_router;
    id<MTLBuffer> wg, sg, zg, wu, su, zu, wd, sd, zd;
    id<MTLBuffer> k_cache, v_cache;
} lm_layer_ours;

typedef struct lm_layer_base {
    id<MTLBuffer> na, nf, qn, kn;
    id<MTLBuffer> qkv_w, qkv_s, qkv_z;
    id<MTLBuffer> o_w, o_s, o_z;
    id<MTLBuffer> w_router;
    float *wr_f32;
    id<MTLBuffer> k_prev, v_prev; // [1, Hkv, pos_offset, D] (nil when pos==0)
    id<MTLBuffer> k_new, v_new;   // [1, Hkv, seq_q, D]

    // Per-expert zero-offset buffers + pre-built TensorData
    NSMutableArray<id<MTLBuffer>> *bwg, *bsg, *bzg;
    NSMutableArray<id<MTLBuffer>> *bwu, *bsu, *bzu;
    NSMutableArray<id<MTLBuffer>> *bwd, *bsd, *bzd;
    NSMutableArray<MPSGraphTensorData *> *td_wg, *td_sg, *td_zg;
    NSMutableArray<MPSGraphTensorData *> *td_wu, *td_su, *td_zu;
    NSMutableArray<MPSGraphTensorData *> *td_wd, *td_sd, *td_zd;

    // Pre-built TensorData for attention weights & KV history
    MPSGraphTensorData *td_na, *td_nf, *td_qn, *td_kn;
    MPSGraphTensorData *td_qkv_w, *td_qkv_s, *td_qkv_z;
    MPSGraphTensorData *td_o_w, *td_o_s, *td_o_z;
    MPSGraphTensorData *td_k_prev, *td_v_prev;
    MPSGraphTensorData *td_k_new, *td_v_new;

    // Pre-mapped executable IO arrays for attn_exec (ping-pong x input)
    NSArray<MPSGraphTensorData *> *attn_in;
    NSArray<MPSGraphTensorData *> *attn_out;
} lm_layer_base;

typedef struct lm_moe_vs_state {
    int is_llm;
    int is_mixtral;
    int is_prefill;
    int race_full;
    int corrupt;
    uint32_t num_layers;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t pos_offset;
    uint32_t q_dim;
    uint32_t kv_dim;
    uint32_t n_qkv;

    bm_llm_moe_w4a16_desc llm_desc;
    bm_moe_layer_w4a16_desc layer_desc;

    lm_moe_base_id base_id;
    int base_use_event;

    // 1-layer input/output or multi-layer tokens/logits/argmax
    id<MTLBuffer> x[2];
    id<MTLBuffer> out[2];
    uint32_t *tokens;
    id<MTLBuffer> tok_buf[2];
    id<MTLBuffer> embed_w[2];
    id<MTLBuffer> embed_s[2];
    id<MTLBuffer> embed_z[2];
    id<MTLBuffer> norm_final[2];
    id<MTLBuffer> logits[2];
    id<MTLBuffer> argmax_buf[2];
    uint32_t ours_argmax;

    lm_layer_ours lo[LM_MOE_MAX_LAYERS];
    lm_layer_base lb[LM_MOE_MAX_LAYERS];

    // Ours engine handles
    bm_moe_layer_w4a16 *ours_layer;
    bm_llm_moe_w4a16 *ours_llm;
    void *ours_k_arr[LM_MOE_MAX_LAYERS];
    void *ours_v_arr[LM_MOE_MAX_LAYERS];

    // Shared Apple MPSGraph scratch buffers & static tables
    id<MTLBuffer> b_h;        // [M, H] ping-pong current hidden
    id<MTLBuffer> b_res_mid;  // [M, H]
    id<MTLBuffer> b_x_norm2;  // [M, H]
    id<MTLBuffer> b_cos, b_sin, b_mask;
    MPSGraphTensorData *td_h, *td_res_mid, *td_x_norm2;
    MPSGraphTensorData *td_cos, *td_sin, *td_mask;

    // Reusable Apple Attention graph + executable
    MPSGraph *attn_g;
    MPSGraphTensor *at_x, *at_na, *at_nf, *at_qn, *at_kn;
    MPSGraphTensor *at_qkv_w, *at_qkv_s, *at_qkv_z;
    MPSGraphTensor *at_o_w, *at_o_s, *at_o_z;
    MPSGraphTensor *at_cos, *at_sin, *at_k_prev, *at_v_prev, *at_mask;
    MPSGraphTensor *at_res_mid, *at_x_norm2, *at_k_new, *at_v_new;
    MPSGraphExecutable *attn_exec;

    // Reusable Apple Single-Expert MoE graph + executable
    MPSGraph *moe_g;
    MPSGraphTensor *mt_x, *mt_wg, *mt_sg, *mt_zg, *mt_wu, *mt_su, *mt_zu;
    MPSGraphTensor *mt_wd, *mt_sd, *mt_zd, *mt_out;
    MPSGraphExecutable *moe_exec;
    int moe_feed_map[10];

    // Apple Embed & LM-Head graphs + executables (for is_llm == 1)
    MPSGraph *emb_g;
    MPSGraphTensor *et_tok, *et_w, *et_s, *et_z, *et_out;
    MPSGraphTensorData *td_et_tok, *td_et_w, *td_et_s, *td_et_z;
    MPSGraphExecutable *emb_exec;
    NSArray<MPSGraphTensorData *> *emb_in, *emb_out;

    MPSGraph *head_g;
    MPSGraphTensor *ht_h, *ht_nf, *ht_lw, *ht_ls, *ht_lz, *ht_log, *ht_am;
    MPSGraphTensorData *td_ht_nf, *td_ht_lw, *td_ht_ls, *td_ht_lz;
    MPSGraphTensorData *td_ht_log, *td_ht_am;
    MPSGraphExecutable *head_exec;
    NSArray<MPSGraphTensorData *> *head_in, *head_out;

    // Full-E single-CB compiled executable (Mixtral E=8 only)
    MPSGraph *full_g;
    MPSGraphExecutable *full_exec;
    NSArray<MPSGraphTensorData *> *full_in, *full_out;
    id<MTLBuffer> full_wg, full_sg, full_zg, full_wu, full_su, full_zu;
    id<MTLBuffer> full_wd, full_sd, full_zd;

    MPSGraphExecutionDescriptor *ed_l0;

    // Active-expert CPU router + gather scratch
    float *r_x_f32;
    float *r_logits;
    uint32_t *r_ids;
    float *r_ws;
    uint32_t *r_stok;
    uint32_t *r_inv;
    NSMutableArray<id<MTLBuffer>> *ex_in;
    NSMutableArray<id<MTLBuffer>> *ex_out;
    uint32_t ex_cap[256];
} lm_moe_vs_state;

static void lm_moe_release(void *ctx)
{
    @autoreleasepool {
        lm_moe_vs_state *st = ctx;
        if (st == NULL) return;
        bm_moe_layer_w4a16_free(st->ours_layer);
        bm_llm_moe_w4a16_free(st->ours_llm);
        free(st->tokens);
        for (int s = 0; s < 2; s++) {
            st->x[s] = nil;
            st->out[s] = nil;
            st->tok_buf[s] = nil;
            st->embed_w[s] = nil;
            st->embed_s[s] = nil;
            st->embed_z[s] = nil;
            st->norm_final[s] = nil;
            st->logits[s] = nil;
            st->argmax_buf[s] = nil;
        }
        for (uint32_t l = 0u; l < st->num_layers; l++) {
            st->lo[l].na = nil;
            st->lo[l].nf = nil;
            st->lo[l].qn = nil;
            st->lo[l].kn = nil;
            st->lo[l].qkv_w = nil;
            st->lo[l].qkv_s = nil;
            st->lo[l].qkv_z = nil;
            st->lo[l].o_w = nil;
            st->lo[l].o_s = nil;
            st->lo[l].o_z = nil;
            st->lo[l].w_router = nil;
            st->lo[l].wg = nil;
            st->lo[l].sg = nil;
            st->lo[l].zg = nil;
            st->lo[l].wu = nil;
            st->lo[l].su = nil;
            st->lo[l].zu = nil;
            st->lo[l].wd = nil;
            st->lo[l].sd = nil;
            st->lo[l].zd = nil;
            st->lo[l].k_cache = nil;
            st->lo[l].v_cache = nil;

            free(st->lb[l].wr_f32);
            st->lb[l].na = nil;
            st->lb[l].nf = nil;
            st->lb[l].qn = nil;
            st->lb[l].kn = nil;
            st->lb[l].qkv_w = nil;
            st->lb[l].qkv_s = nil;
            st->lb[l].qkv_z = nil;
            st->lb[l].o_w = nil;
            st->lb[l].o_s = nil;
            st->lb[l].o_z = nil;
            st->lb[l].w_router = nil;
            st->lb[l].k_prev = nil;
            st->lb[l].v_prev = nil;
            st->lb[l].k_new = nil;
            st->lb[l].v_new = nil;
            st->lb[l].bwg = nil;
            st->lb[l].bsg = nil;
            st->lb[l].bzg = nil;
            st->lb[l].bwu = nil;
            st->lb[l].bsu = nil;
            st->lb[l].bzu = nil;
            st->lb[l].bwd = nil;
            st->lb[l].bsd = nil;
            st->lb[l].bzd = nil;
            st->lb[l].td_wg = nil;
            st->lb[l].td_sg = nil;
            st->lb[l].td_zg = nil;
            st->lb[l].td_wu = nil;
            st->lb[l].td_su = nil;
            st->lb[l].td_zu = nil;
            st->lb[l].td_wd = nil;
            st->lb[l].td_sd = nil;
            st->lb[l].td_zd = nil;
            st->lb[l].td_na = nil;
            st->lb[l].td_nf = nil;
            st->lb[l].td_qn = nil;
            st->lb[l].td_kn = nil;
            st->lb[l].td_qkv_w = nil;
            st->lb[l].td_qkv_s = nil;
            st->lb[l].td_qkv_z = nil;
            st->lb[l].td_o_w = nil;
            st->lb[l].td_o_s = nil;
            st->lb[l].td_o_z = nil;
            st->lb[l].td_k_prev = nil;
            st->lb[l].td_v_prev = nil;
            st->lb[l].td_k_new = nil;
            st->lb[l].td_v_new = nil;
            st->lb[l].attn_in = nil;
            st->lb[l].attn_out = nil;
        }
        st->b_h = nil;
        st->b_res_mid = nil;
        st->b_x_norm2 = nil;
        st->b_cos = nil;
        st->b_sin = nil;
        st->b_mask = nil;
        st->td_h = nil;
        st->td_res_mid = nil;
        st->td_x_norm2 = nil;
        st->td_cos = nil;
        st->td_sin = nil;
        st->td_mask = nil;
        st->attn_g = nil;
        st->attn_exec = nil;
        st->moe_g = nil;
        st->moe_exec = nil;
        st->emb_g = nil;
        st->emb_exec = nil;
        st->emb_in = nil;
        st->emb_out = nil;
        st->head_g = nil;
        st->head_exec = nil;
        st->head_in = nil;
        st->head_out = nil;
        st->full_g = nil;
        st->full_exec = nil;
        st->full_in = nil;
        st->full_out = nil;
        st->full_wg = nil;
        st->full_sg = nil;
        st->full_zg = nil;
        st->full_wu = nil;
        st->full_su = nil;
        st->full_zu = nil;
        st->full_wd = nil;
        st->full_sd = nil;
        st->full_zd = nil;
        st->ed_l0 = nil;
        free(st->r_x_f32);
        free(st->r_logits);
        free(st->r_ids);
        free(st->r_ws);
        free(st->r_stok);
        free(st->r_inv);
        st->ex_in = nil;
        st->ex_out = nil;
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Fast Pure-Double CPU Reference (cblas_dgemm + parallel GQA SDPA + MoE)
// ---------------------------------------------------------------------------

static void dequant_w4_rows_f64(const uint8_t *w, const uint16_t *sc,
                                const uint8_t *z, size_t r0, size_t rn,
                                size_t k, uint32_t gs, double *dst)
{
    const size_t ng = k / gs;
    const size_t k2 = k >> 1;
    for (size_t ri = 0u; ri < rn; ri++) {
        size_t row = r0 + ri;
        const uint8_t *wr = w + row * k2;
        const uint16_t *sr = sc + row * ng;
        double *dr = dst + ri * k;
        for (size_t g = 0u; g < ng; g++) {
            double s = (double)f16_to_f32(sr[g]);
            size_t gi = row * ng + g;
            uint8_t zb = z[gi >> 1];
            int zp = (gi & 1u) ? (int)((zb >> 4) & 0xFu) : (int)(zb & 0xFu);
            size_t c0 = g * gs;
            for (size_t c = 0u; c < gs; c += 2u) {
                uint8_t b = wr[(c0 + c) >> 1];
                dr[c0 + c] = s * (double)((int)(b & 0xFu) - zp);
                dr[c0 + c + 1u] = s * (double)((int)((b >> 4) & 0xFu) - zp);
            }
        }
    }
}

static void w4_matmul_f64(const double *a, uint32_t m, uint32_t n, uint32_t k,
                          uint32_t gs, const uint8_t *w, const uint16_t *sc,
                          const uint8_t *z, double *c_out)
{
    const uint32_t blk = 256u;
    const uint32_t nb = (n + blk - 1u) / blk;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    if (nb <= 2u || (uint64_t)m * n * k < 2000000ull) {
        double *wb = malloc((size_t)(n < blk ? n : blk) * k * sizeof(double));
        for (uint32_t b = 0u; b < nb; b++) {
            uint32_t r0 = b * blk;
            uint32_t rn = (r0 + blk <= n) ? blk : (n - r0);
            dequant_w4_rows_f64(w, sc, z, r0, rn, k, gs, wb);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m,
                        (int)rn, (int)k, 1.0, a, (int)k, wb, (int)k, 0.0,
                        c_out + r0, (int)n);
        }
        free(wb);
        return;
    }
    dispatch_apply(nb, dq, ^(size_t bi) {
      uint32_t r0 = (uint32_t)bi * blk;
      uint32_t rn = (r0 + blk <= n) ? blk : (n - r0);
      double *wb = malloc((size_t)rn * k * sizeof(double));
      dequant_w4_rows_f64(w, sc, z, r0, rn, k, gs, wb);
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)rn,
                  (int)k, 1.0, a, (int)k, wb, (int)k, 0.0, c_out + r0, (int)n);
      free(wb);
    });
}

typedef struct lm_ref_out {
    double *vals; // [M * H] for 1L, [V] for multi-layer LLM
    size_t count;
    uint32_t argmax;
    uint32_t total_active_experts;
} lm_ref_out;

static bm_status compute_ref_f64(const lm_moe_vs_state *st, lm_ref_out *ref)
{
    memset(ref, 0, sizeof *ref);
    const bm_moe_layer_w4a16_desc *ld = &st->layer_desc;
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t H = ld->hidden_dim;
    const uint32_t Hq = ld->heads_q;
    const uint32_t Hkv = ld->heads_kv;
    const uint32_t D = ld->head_dim;
    const uint32_t hd = D >> 1;
    const uint32_t q_dim = st->q_dim;
    const uint32_t kv_dim = st->kv_dim;
    const uint32_t n_qkv = st->n_qkv;
    const uint32_t gs = ld->attn_group_size;
    const uint32_t E = ld->moe.num_experts;
    const uint32_t K = ld->moe.top_k;
    const uint32_t Inter = ld->moe.inter;
    const uint32_t gqa = Hq / Hkv;
    const double sc_att = 1.0 / sqrt((double)D);

    double *h_cur = malloc((size_t)M * H * sizeof(double));
    double *h_nxt = malloc((size_t)M * H * sizeof(double));
    double *h1 = malloc((size_t)M * H * sizeof(double));
    double *qkv = malloc((size_t)M * n_qkv * sizeof(double));
    double *q_rot = malloc((size_t)Hq * M * D * sizeof(double));
    double *k_full = malloc((size_t)Hkv * C * D * sizeof(double));
    double *v_full = malloc((size_t)Hkv * C * D * sizeof(double));
    double *attn = malloc((size_t)M * q_dim * sizeof(double));
    double *o_out = malloc((size_t)M * H * sizeof(double));
    double *res_mid = malloc((size_t)M * H * sizeof(double));
    double *cos_tbl = malloc((size_t)M * hd * sizeof(double));
    double *sin_tbl = malloc((size_t)M * hd * sizeof(double));
    if (!h_cur || !h_nxt || !h1 || !qkv || !q_rot || !k_full || !v_full ||
        !attn || !o_out || !res_mid || !cos_tbl || !sin_tbl) {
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
        free(cos_tbl);
        free(sin_tbl);
        return BM_ERR_MEMORY;
    }

    for (uint32_t j = 0u; j < hd; j++) {
        double invf = pow((double)ld->rope_theta, -2.0 * (double)j / (double)D);
        for (uint32_t s = 0u; s < M; s++) {
            double ang = (double)(pos + s) * invf;
            cos_tbl[(size_t)s * hd + j] = cos(ang);
            sin_tbl[(size_t)s * hd + j] = sin(ang);
        }
    }

    if (!st->is_llm) {
        const uint16_t *xp = (const uint16_t *)st->x[VS_OURS].contents;
        for (size_t i = 0u; i < (size_t)M * H; i++) {
            h_cur[i] = (double)f16_to_f32(xp[i]);
        }
    } else {
        const uint8_t *ew = st->embed_w[VS_OURS].contents;
        const uint16_t *es = st->embed_s[VS_OURS].contents;
        const uint8_t *ez = st->embed_z[VS_OURS].contents;
        for (uint32_t s = 0u; s < M; s++) {
            dequant_w4_rows_f64(ew, es, ez, st->tokens[s], 1u, H, gs,
                                h_cur + (size_t)s * H);
            for (uint32_t c = 0u; c < H; c++) {
                h_cur[(size_t)s * H + c] =
                    (double)f16_to_f32(f32_to_f16((float)h_cur[(size_t)s * H + c]));
            }
        }
    }

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const size_t gw_str = bm_qgemm_w_bytes(Inter, H);
    const size_t gs_str = bm_qgemm_scales_count(Inter, H, gs);
    const size_t gz_str = bm_qgemm_zeros_bytes(Inter, H, gs);
    const size_t dw_str = bm_qgemm_w_bytes(H, Inter);
    const size_t ds_str = bm_qgemm_scales_count(H, Inter, gs);
    const size_t dz_str = bm_qgemm_zeros_bytes(H, Inter, gs);

    for (uint32_t l = 0u; l < st->num_layers; l++) {
        const lm_layer_ours *lo = &st->lo[l];
        const uint16_t *nap = lo->na.contents;
        const uint16_t *nfp = lo->nf.contents;
        const uint16_t *qnp = ld->has_qk_norm ? lo->qn.contents : NULL;
        const uint16_t *knp = ld->has_qk_norm ? lo->kn.contents : NULL;

        // Pre-attention RMSNorm
        for (uint32_t r = 0u; r < M; r++) {
            const double *xr = h_cur + (size_t)r * H;
            double *hr = h1 + (size_t)r * H;
            double ss = 0.0;
            for (uint32_t c = 0u; c < H; c++) ss += xr[c] * xr[c];
            double inv = 1.0 / sqrt(ss / (double)H + (double)ld->eps);
            for (uint32_t c = 0u; c < H; c++) {
                hr[c] = xr[c] * inv * (double)f16_to_f32(nap[c]);
            }
        }

        w4_matmul_f64(h1, M, n_qkv, H, gs, lo->qkv_w.contents,
                      lo->qkv_s.contents, lo->qkv_z.contents, qkv);

        // Optional QK-RMSNorm + Half-Split RoPE + KV merge
        const uint16_t *ki = lo->k_cache.contents;
        const uint16_t *vi = lo->v_cache.contents;
        for (uint32_t h = 0u; h < Hq; h++) {
            for (uint32_t s = 0u; s < M; s++) {
                const double *src = qkv + (size_t)s * n_qkv + (size_t)h * D;
                double tmp[128];
                if (ld->has_qk_norm) {
                    double ss = 0.0;
                    for (uint32_t d = 0u; d < D; d++) ss += src[d] * src[d];
                    double inv = 1.0 / sqrt(ss / (double)D + (double)ld->eps);
                    for (uint32_t d = 0u; d < D; d++) {
                        tmp[d] = src[d] * inv * (double)f16_to_f32(qnp[d]);
                    }
                } else {
                    memcpy(tmp, src, (size_t)D * sizeof(double));
                }
                double *dst = q_rot + ((size_t)h * M + s) * D;
                const double *cv = cos_tbl + (size_t)s * hd;
                const double *sv = sin_tbl + (size_t)s * hd;
                for (uint32_t j = 0u; j < hd; j++) {
                    dst[j] = tmp[j] * cv[j] - tmp[hd + j] * sv[j];
                    dst[hd + j] = tmp[hd + j] * cv[j] + tmp[j] * sv[j];
                }
            }
        }
        for (uint32_t h = 0u; h < Hkv; h++) {
            for (uint32_t t = 0u; t < pos; t++) {
                size_t idx = ((size_t)h * C + t) * D;
                for (uint32_t d = 0u; d < D; d++) {
                    k_full[idx + d] = (double)f16_to_f32(ki[idx + d]);
                    v_full[idx + d] = (double)f16_to_f32(vi[idx + d]);
                }
            }
            for (uint32_t s = 0u; s < M; s++) {
                uint32_t p = pos + s;
                const double *kr =
                    qkv + (size_t)s * n_qkv + q_dim + (size_t)h * D;
                const double *vr =
                    qkv + (size_t)s * n_qkv + q_dim + kv_dim + (size_t)h * D;
                double tmp[128];
                if (ld->has_qk_norm) {
                    double ss = 0.0;
                    for (uint32_t d = 0u; d < D; d++) ss += kr[d] * kr[d];
                    double inv = 1.0 / sqrt(ss / (double)D + (double)ld->eps);
                    for (uint32_t d = 0u; d < D; d++) {
                        tmp[d] = kr[d] * inv * (double)f16_to_f32(knp[d]);
                    }
                } else {
                    memcpy(tmp, kr, (size_t)D * sizeof(double));
                }
                double *kd = k_full + ((size_t)h * C + p) * D;
                double *vd = v_full + ((size_t)h * C + p) * D;
                const double *cv = cos_tbl + (size_t)s * hd;
                const double *sv = sin_tbl + (size_t)s * hd;
                for (uint32_t j = 0u; j < hd; j++) {
                    kd[j] = tmp[j] * cv[j] - tmp[hd + j] * sv[j];
                    kd[hd + j] = tmp[hd + j] * cv[j] + tmp[j] * sv[j];
                }
                memcpy(vd, vr, (size_t)D * sizeof(double));
            }
        }

        // Parallel causal GQA SDPA across Hq query heads
        dispatch_apply(Hq, dq, ^(size_t hs) {
          uint32_t h = (uint32_t)hs;
          uint32_t kh = h / gqa;
          double *sc = malloc((size_t)C * sizeof(double));
          for (uint32_t qi = 0u; qi < M; qi++) {
              uint32_t lim = (M > 1u) ? (pos + qi + 1u) : C;
              const double *qr = q_rot + ((size_t)h * M + qi) * D;
              double mx = -INFINITY;
              for (uint32_t j = 0u; j < lim; j++) {
                  const double *kr = k_full + ((size_t)kh * C + j) * D;
                  double dot = 0.0;
                  for (uint32_t d = 0u; d < D; d++) dot += qr[d] * kr[d];
                  sc[j] = dot * sc_att;
                  if (sc[j] > mx) mx = sc[j];
              }
              double sm = 0.0;
              for (uint32_t j = 0u; j < lim; j++) {
                  sc[j] = exp(sc[j] - mx);
                  sm += sc[j];
              }
              double inv_sm = 1.0 / sm;
              double *ao = attn + (size_t)qi * q_dim + (size_t)h * D;
              memset(ao, 0, (size_t)D * sizeof(double));
              for (uint32_t j = 0u; j < lim; j++) {
                  double wt = sc[j] * inv_sm;
                  const double *vr = v_full + ((size_t)kh * C + j) * D;
                  for (uint32_t d = 0u; d < D; d++) ao[d] += wt * vr[d];
              }
          }
          free(sc);
        });

        w4_matmul_f64(attn, M, H, q_dim, gs, lo->o_w.contents, lo->o_s.contents,
                      lo->o_z.contents, o_out);

        for (size_t i = 0u; i < (size_t)M * H; i++) {
            res_mid[i] = h_cur[i] + o_out[i];
        }
        for (uint32_t r = 0u; r < M; r++) {
            const double *xr = res_mid + (size_t)r * H;
            double *hr = h1 + (size_t)r * H;
            double ss = 0.0;
            for (uint32_t c = 0u; c < H; c++) ss += xr[c] * xr[c];
            double inv = 1.0 / sqrt(ss / (double)H + (double)ld->eps);
            for (uint32_t c = 0u; c < H; c++) {
                hr[c] = xr[c] * inv * (double)f16_to_f32(nfp[c]);
            }
        }

        // Router + Top-K + batched active-expert MoE in double via cblas_dgemm
        double *wr_d = malloc((size_t)E * H * sizeof(double));
        double *rlog = malloc((size_t)M * E * sizeof(double));
        const uint16_t *wr16 = lo->w_router.contents;
        for (size_t i = 0u; i < (size_t)E * H; i++) {
            wr_d[i] = (double)f16_to_f32(wr16[i]);
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)E,
                    (int)H, 1.0, h1, (int)H, wr_d, (int)H, 0.0, rlog, (int)E);
        free(wr_d);

        uint32_t *tids = malloc((size_t)M * K * sizeof(uint32_t));
        double *tws = malloc((size_t)M * K * sizeof(double));
        uint32_t e_cnt[256] = {0u};
        for (uint32_t t = 0u; t < M; t++) {
            const double *lr = rlog + (size_t)t * E;
            double vals[256];
            if (ld->moe.router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
                double mx = lr[0];
                for (uint32_t e = 1u; e < E; e++)
                    if (lr[e] > mx) mx = lr[e];
                double sm = 0.0;
                for (uint32_t e = 0u; e < E; e++) {
                    vals[e] = exp(lr[e] - mx);
                    sm += vals[e];
                }
                for (uint32_t e = 0u; e < E; e++) vals[e] /= sm;
            } else {
                for (uint32_t e = 0u; e < E; e++) vals[e] = lr[e];
            }
            int used[256] = {0};
            for (uint32_t k = 0u; k < K; k++) {
                uint32_t best = 0u;
                double bv = -INFINITY;
                for (uint32_t e = 0u; e < E; e++) {
                    if (!used[e] && vals[e] > bv) {
                        bv = vals[e];
                        best = e;
                    }
                }
                used[best] = 1;
                tids[(size_t)t * K + k] = best;
                tws[(size_t)t * K + k] = bv;
                e_cnt[best]++;
            }
            if (ld->moe.router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
                if (ld->moe.renorm) {
                    double ws = 0.0;
                    for (uint32_t k = 0u; k < K; k++)
                        ws += tws[(size_t)t * K + k];
                    for (uint32_t k = 0u; k < K; k++)
                        tws[(size_t)t * K + k] /= ws;
                }
            } else {
                double mx = tws[(size_t)t * K];
                for (uint32_t k = 1u; k < K; k++)
                    if (tws[(size_t)t * K + k] > mx)
                        mx = tws[(size_t)t * K + k];
                double sm = 0.0;
                for (uint32_t k = 0u; k < K; k++) {
                    tws[(size_t)t * K + k] = exp(tws[(size_t)t * K + k] - mx);
                    sm += tws[(size_t)t * K + k];
                }
                for (uint32_t k = 0u; k < K; k++) tws[(size_t)t * K + k] /= sm;
            }
        }
        free(rlog);

        uint32_t e_off[257] = {0u};
        for (uint32_t e = 0u; e < E; e++) {
            if (e_cnt[e] > 0u) ref->total_active_experts++;
            e_off[e + 1u] = e_off[e] + e_cnt[e];
        }
        uint32_t cur_off[256];
        memcpy(cur_off, e_off, sizeof cur_off);
        uint32_t *e_tok = malloc((size_t)M * K * sizeof(uint32_t));
        uint32_t *e_slot = malloc((size_t)M * K * sizeof(uint32_t));
        for (uint32_t t = 0u; t < M; t++) {
            for (uint32_t k = 0u; k < K; k++) {
                uint32_t e = tids[(size_t)t * K + k];
                uint32_t p = cur_off[e]++;
                e_tok[p] = t;
                e_slot[p] = k;
            }
        }

        double *moe_acc = calloc((size_t)M * H, sizeof(double));
        const uint8_t *wg_all = lo->wg.contents;
        const uint16_t *sg_all = lo->sg.contents;
        const uint8_t *zg_all = lo->zg.contents;
        const uint8_t *wu_all = lo->wu.contents;
        const uint16_t *su_all = lo->su.contents;
        const uint8_t *zu_all = lo->zu.contents;
        const uint8_t *wd_all = lo->wd.contents;
        const uint16_t *sd_all = lo->sd.contents;
        const uint8_t *zd_all = lo->zd.contents;

        for (uint32_t e = 0u; e < E; e++) {
            uint32_t cnt = e_cnt[e];
            if (cnt == 0u) continue;
            double *xe = malloc((size_t)cnt * H * sizeof(double));
            double *go = malloc((size_t)cnt * Inter * sizeof(double));
            double *uo = malloc((size_t)cnt * Inter * sizeof(double));
            double *do_ = malloc((size_t)cnt * H * sizeof(double));
            for (uint32_t i = 0u; i < cnt; i++) {
                memcpy(xe + (size_t)i * H, h1 + (size_t)e_tok[e_off[e] + i] * H,
                       (size_t)H * sizeof(double));
            }
            w4_matmul_f64(xe, cnt, Inter, H, gs, wg_all + e * gw_str,
                          sg_all + e * gs_str, zg_all + e * gz_str, go);
            w4_matmul_f64(xe, cnt, Inter, H, gs, wu_all + e * gw_str,
                          su_all + e * gs_str, zu_all + e * gz_str, uo);
            for (size_t i = 0u; i < (size_t)cnt * Inter; i++) {
                double gv = go[i];
                go[i] = (gv / (1.0 + exp(-gv))) * uo[i];
            }
            w4_matmul_f64(go, cnt, H, Inter, gs, wd_all + e * dw_str,
                          sd_all + e * ds_str, zd_all + e * dz_str, do_);
            for (uint32_t i = 0u; i < cnt; i++) {
                uint32_t t = e_tok[e_off[e] + i];
                uint32_t k = e_slot[e_off[e] + i];
                double w = tws[(size_t)t * K + k];
                double *dst = moe_acc + (size_t)t * H;
                const double *src = do_ + (size_t)i * H;
                for (uint32_t h = 0u; h < H; h++) dst[h] += w * src[h];
            }
            free(xe);
            free(go);
            free(uo);
            free(do_);
        }

        for (size_t i = 0u; i < (size_t)M * H; i++) {
            h_nxt[i] = res_mid[i] + moe_acc[i];
        }
        double *swap = h_cur;
        h_cur = h_nxt;
        h_nxt = swap;

        free(moe_acc);
        free(tids);
        free(tws);
        free(e_tok);
        free(e_slot);
    }

    if (!st->is_llm) {
        ref->count = (size_t)M * H;
        ref->vals = malloc(ref->count * sizeof(double));
        if (ref->vals != NULL) {
            memcpy(ref->vals, h_cur, ref->count * sizeof(double));
        }
    } else {
        const uint32_t V = st->llm_desc.vocab_size;
        const uint16_t *nfw = st->norm_final[VS_OURS].contents;
        const double *last = h_cur + (size_t)(M - 1u) * H;
        double ss = 0.0;
        for (uint32_t c = 0u; c < H; c++) ss += last[c] * last[c];
        double inv = 1.0 / sqrt(ss / (double)H + (double)ld->eps);
        for (uint32_t c = 0u; c < H; c++) {
            h1[c] = last[c] * inv * (double)f16_to_f32(nfw[c]);
        }
        ref->count = V;
        ref->vals = malloc((size_t)V * sizeof(double));
        if (ref->vals != NULL) {
            w4_matmul_f64(h1, 1u, V, H, gs, st->embed_w[VS_OURS].contents,
                          st->embed_s[VS_OURS].contents,
                          st->embed_z[VS_OURS].contents, ref->vals);
            uint32_t best = 0u;
            double bv = ref->vals[0];
            for (uint32_t i = 1u; i < V; i++) {
                if (ref->vals[i] > bv) {
                    bv = ref->vals[i];
                    best = i;
                }
            }
            ref->argmax = best;
        }
    }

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
    free(cos_tbl);
    free(sin_tbl);
    return (ref->vals != NULL) ? BM_OK : BM_ERR_MEMORY;
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Builders & Active-Expert / Full-E Execution
// ---------------------------------------------------------------------------

static MPSGraphTensor *mps_rmsnorm_f32(MPSGraph *g, MPSGraphTensor *xf,
                                       MPSGraphTensor *wf, float eps)
{
    MPSGraphTensor *sq = [g multiplicationWithPrimaryTensor:xf
                                            secondaryTensor:xf
                                                       name:nil];
    MPSGraphTensor *mn = [g meanOfTensor:sq axes:@[ @(-1) ] name:nil];
    MPSGraphTensor *ec =
        [g constantWithScalar:eps dataType:MPSDataTypeFloat32];
    MPSGraphTensor *rs = [g
        reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:mn
                                                    secondaryTensor:ec
                                                               name:nil]
                                  name:nil];
    return [g multiplicationWithPrimaryTensor:
                  [g multiplicationWithPrimaryTensor:xf
                                     secondaryTensor:rs
                                                name:nil]
                              secondaryTensor:wf
                                         name:nil];
}

static MPSGraphTensor *mps_w4_proj(MPSGraph *g, MPSGraphTensor *a_f16,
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
    return [g matrixMultiplicationWithPrimaryTensor:a_f16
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

static MPSGraphTensor *mps_embed_w4_u8(MPSGraph *g, MPSGraphTensor *tok,
                                       MPSGraphTensor *w_u8,
                                       MPSGraphTensor *s_f16,
                                       MPSGraphTensor *z_u8, uint32_t M,
                                       uint32_t H, uint32_t gs)
{
    // gatherWithUpdatesTensor rejects MPSDataTypeUInt4 on macOS 27.2; gather
    // packed UInt8 rows and unpack nibbles into FP16.
    const uint32_t ng = H / gs;
    MPSGraphTensor *wb = [g gatherWithUpdatesTensor:w_u8
                                      indicesTensor:tok
                                               axis:0
                                    batchDimensions:0
                                               name:nil];
    MPSGraphTensor *sb = [g gatherWithUpdatesTensor:s_f16
                                      indicesTensor:tok
                                               axis:0
                                    batchDimensions:0
                                               name:nil];
    MPSGraphTensor *zb = [g gatherWithUpdatesTensor:z_u8
                                      indicesTensor:tok
                                               axis:0
                                    batchDimensions:0
                                               name:nil];
    MPSGraphTensor *wi = [g castTensor:wb toType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *c15 = [g constantWithScalar:15 dataType:MPSDataTypeInt32];
    MPSGraphTensor *c16 = [g constantWithScalar:16 dataType:MPSDataTypeInt32];
    MPSGraphTensor *lo =
        [g bitwiseANDWithPrimaryTensor:wi secondaryTensor:c15 name:nil];
    MPSGraphTensor *hi =
        [g divisionWithPrimaryTensor:wi secondaryTensor:c16 name:nil];
    MPSGraphTensor *lo4 = [g reshapeTensor:lo
                                 withShape:@[ @(M), @(H / 2u), @1 ]
                                      name:nil];
    MPSGraphTensor *hi4 = [g reshapeTensor:hi
                                 withShape:@[ @(M), @(H / 2u), @1 ]
                                      name:nil];
    MPSGraphTensor *q_full =
        [g reshapeTensor:[g concatTensors:@[ lo4, hi4 ] dimension:2 name:nil]
               withShape:@[ @(M), @(ng), @(gs) ]
                    name:nil];

    MPSGraphTensor *zi = [g castTensor:zb toType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *zlo =
        [g bitwiseANDWithPrimaryTensor:zi secondaryTensor:c15 name:nil];
    MPSGraphTensor *zhi =
        [g divisionWithPrimaryTensor:zi secondaryTensor:c16 name:nil];
    MPSGraphTensor *zlo3 = [g reshapeTensor:zlo
                                  withShape:@[ @(M), @(ng / 2u), @1 ]
                                       name:nil];
    MPSGraphTensor *zhi3 = [g reshapeTensor:zhi
                                  withShape:@[ @(M), @(ng / 2u), @1 ]
                                       name:nil];
    MPSGraphTensor *z_full =
        [g reshapeTensor:[g concatTensors:@[ zlo3, zhi3 ] dimension:2 name:nil]
               withShape:@[ @(M), @(ng), @1 ]
                    name:nil];

    MPSGraphTensor *diff =
        [g castTensor:[g subtractionWithPrimaryTensor:q_full
                                      secondaryTensor:z_full
                                                 name:nil]
               toType:MPSDataTypeFloat16
                 name:nil];
    MPSGraphTensor *sr =
        [g reshapeTensor:sb withShape:@[ @(M), @(ng), @1 ] name:nil];
    return [g reshapeTensor:[g multiplicationWithPrimaryTensor:diff
                                               secondaryTensor:sr
                                                          name:nil]
                  withShape:@[ @(M), @(H) ]
                       name:nil];
}

static void build_apple_graphs(lm_moe_vs_state *st)
{
    const bm_moe_layer_w4a16_desc *ld = &st->layer_desc;
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t H = ld->hidden_dim;
    const uint32_t Hq = ld->heads_q;
    const uint32_t Hkv = ld->heads_kv;
    const uint32_t D = ld->head_dim;
    const uint32_t hd = D >> 1;
    const uint32_t q_dim = st->q_dim;
    const uint32_t kv_dim = st->kv_dim;
    const uint32_t n_qkv = st->n_qkv;
    const uint32_t gs = ld->attn_group_size;
    const uint32_t E = ld->moe.num_experts;
    const uint32_t K = ld->moe.top_k;
    const uint32_t Inter = ld->moe.inter;
    const uint32_t ng_h = H / gs;
    const uint32_t ng_q = q_dim / gs;
    const uint32_t ng_i = Inter / gs;

    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:lm_dev];
    MPSGraphCompilationDescriptor *cd1 = [MPSGraphCompilationDescriptor new];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    st->ed_l0 = [MPSGraphExecutionDescriptor new];
    MPSGraphCompilationDescriptor *cd0 = [MPSGraphCompilationDescriptor new];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->ed_l0.compilationDescriptor = cd0;

    // 1. Reusable Attention sub-graph (x -> res_mid, x_norm2, k_new, v_new)
    MPSGraph *ag = [MPSGraph new];
    st->attn_g = ag;
    st->at_x =
        [ag placeholderWithShape:@[ @(M), @(H) ] dataType:MPSDataTypeFloat16 name:@"x"];
    st->at_na =
        [ag placeholderWithShape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16 name:@"na"];
    st->at_nf =
        [ag placeholderWithShape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16 name:@"nf"];
    if (ld->has_qk_norm) {
        st->at_qn = [ag placeholderWithShape:@[ @1, @1, @1, @(D) ]
                                    dataType:MPSDataTypeFloat16
                                        name:@"qn"];
        st->at_kn = [ag placeholderWithShape:@[ @1, @1, @1, @(D) ]
                                    dataType:MPSDataTypeFloat16
                                        name:@"kn"];
    }
    st->at_qkv_w = [ag placeholderWithShape:@[ @(n_qkv), @(H) ]
                                   dataType:MPSDataTypeUInt4
                                       name:@"qkv_w"];
    st->at_qkv_s = [ag placeholderWithShape:@[ @(n_qkv), @(ng_h) ]
                                   dataType:MPSDataTypeFloat16
                                       name:@"qkv_s"];
    st->at_qkv_z = [ag placeholderWithShape:@[ @(n_qkv), @(ng_h) ]
                                   dataType:MPSDataTypeUInt4
                                       name:@"qkv_z"];
    st->at_o_w = [ag placeholderWithShape:@[ @(H), @(q_dim) ]
                                 dataType:MPSDataTypeUInt4
                                     name:@"o_w"];
    st->at_o_s = [ag placeholderWithShape:@[ @(H), @(ng_q) ]
                                 dataType:MPSDataTypeFloat16
                                     name:@"o_s"];
    st->at_o_z = [ag placeholderWithShape:@[ @(H), @(ng_q) ]
                                 dataType:MPSDataTypeUInt4
                                     name:@"o_z"];
    st->at_cos = [ag placeholderWithShape:@[ @1, @1, @(M), @(hd) ]
                                 dataType:MPSDataTypeFloat16
                                     name:@"cos"];
    st->at_sin = [ag placeholderWithShape:@[ @1, @1, @(M), @(hd) ]
                                 dataType:MPSDataTypeFloat16
                                     name:@"sin"];
    if (pos > 0u) {
        st->at_k_prev = [ag placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                                        dataType:MPSDataTypeFloat16
                                            name:@"k_prev"];
        st->at_v_prev = [ag placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                                        dataType:MPSDataTypeFloat16
                                            name:@"v_prev"];
    }
    if (M > 1u) {
        st->at_mask = [ag placeholderWithShape:@[ @1, @1, @(M), @(C) ]
                                      dataType:MPSDataTypeFloat16
                                          name:@"mask"];
    }

    MPSGraphTensor *xf =
        [ag castTensor:st->at_x toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *h1 = [ag
        castTensor:mps_rmsnorm_f32(
                       ag, xf,
                       [ag castTensor:st->at_na
                               toType:MPSDataTypeFloat32
                                 name:nil],
                       ld->eps)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *qkv =
        mps_w4_proj(ag, h1, st->at_qkv_w, st->at_qkv_s, st->at_qkv_z);
    MPSGraphTensor *qf =
        [ag sliceTensor:qkv dimension:1 start:0 length:q_dim name:nil];
    MPSGraphTensor *kf =
        [ag sliceTensor:qkv dimension:1 start:q_dim length:kv_dim name:nil];
    MPSGraphTensor *vf = [ag sliceTensor:qkv
                               dimension:1
                                   start:(NSInteger)(q_dim + kv_dim)
                                  length:kv_dim
                                    name:nil];
    MPSGraphTensor *q4 =
        [ag transposeTensor:[ag reshapeTensor:qf
                                    withShape:@[ @1, @(M), @(Hq), @(D) ]
                                         name:nil]
                  dimension:1
              withDimension:2
                       name:nil];
    MPSGraphTensor *k4 =
        [ag transposeTensor:[ag reshapeTensor:kf
                                    withShape:@[ @1, @(M), @(Hkv), @(D) ]
                                         name:nil]
                  dimension:1
              withDimension:2
                       name:nil];
    MPSGraphTensor *v4 =
        [ag transposeTensor:[ag reshapeTensor:vf
                                    withShape:@[ @1, @(M), @(Hkv), @(D) ]
                                         name:nil]
                  dimension:1
              withDimension:2
                       name:nil];
    if (ld->has_qk_norm) {
        q4 = [ag
            castTensor:mps_rmsnorm_f32(
                           ag,
                           [ag castTensor:q4 toType:MPSDataTypeFloat32 name:nil],
                           [ag castTensor:st->at_qn
                                   toType:MPSDataTypeFloat32
                                     name:nil],
                           ld->eps)
                toType:MPSDataTypeFloat16
                  name:nil];
        k4 = [ag
            castTensor:mps_rmsnorm_f32(
                           ag,
                           [ag castTensor:k4 toType:MPSDataTypeFloat32 name:nil],
                           [ag castTensor:st->at_kn
                                   toType:MPSDataTypeFloat32
                                     name:nil],
                           ld->eps)
                toType:MPSDataTypeFloat16
                  name:nil];
    }
    MPSGraphTensor *qr = mps_rope_half(ag, q4, st->at_cos, st->at_sin, hd);
    MPSGraphTensor *kr = mps_rope_half(ag, k4, st->at_cos, st->at_sin, hd);
    st->at_k_new = kr;
    st->at_v_new = v4;

    MPSGraphTensor *ka =
        (pos > 0u) ? [ag concatTensors:@[ st->at_k_prev, kr ] dimension:2 name:nil]
                   : kr;
    MPSGraphTensor *va =
        (pos > 0u) ? [ag concatTensors:@[ st->at_v_prev, v4 ] dimension:2 name:nil]
                   : v4;
    MPSGraphTensor *sdpa =
        [ag scaledDotProductAttentionWithQueryTensor:qr
                                           keyTensor:ka
                                         valueTensor:va
                                          maskTensor:(M > 1u ? st->at_mask : nil)
                                               scale:(1.0f / sqrtf((float)D))
                                                name:nil];
    MPSGraphTensor *aflat = [ag
        reshapeTensor:[ag transposeTensor:sdpa
                                dimension:1
                            withDimension:2
                                     name:nil]
            withShape:@[ @(M), @(q_dim) ]
                 name:nil];
    MPSGraphTensor *o_out =
        mps_w4_proj(ag, aflat, st->at_o_w, st->at_o_s, st->at_o_z);
    MPSGraphTensor *rm_f32 = [ag
        additionWithPrimaryTensor:xf
                  secondaryTensor:[ag castTensor:o_out
                                          toType:MPSDataTypeFloat32
                                            name:nil]
                             name:nil];
    st->at_res_mid =
        [ag castTensor:rm_f32 toType:MPSDataTypeFloat16 name:nil];
    st->at_x_norm2 = [ag
        castTensor:mps_rmsnorm_f32(
                       ag, rm_f32,
                       [ag castTensor:st->at_nf
                               toType:MPSDataTypeFloat32
                                 name:nil],
                       ld->eps)
            toType:MPSDataTypeFloat16
              name:nil];

    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *aft =
        [NSMutableDictionary new];
    aft[st->at_x] = [[MPSGraphShapedType alloc] initWithShape:@[ @(M), @(H) ] dataType:MPSDataTypeFloat16];
    aft[st->at_na] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16];
    aft[st->at_nf] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16];
    if (ld->has_qk_norm) {
        aft[st->at_qn] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @1, @1, @(D) ] dataType:MPSDataTypeFloat16];
        aft[st->at_kn] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @1, @1, @(D) ] dataType:MPSDataTypeFloat16];
    }
    aft[st->at_qkv_w] = [[MPSGraphShapedType alloc] initWithShape:@[ @(n_qkv), @(H) ] dataType:MPSDataTypeUInt4];
    aft[st->at_qkv_s] = [[MPSGraphShapedType alloc] initWithShape:@[ @(n_qkv), @(ng_h) ] dataType:MPSDataTypeFloat16];
    aft[st->at_qkv_z] = [[MPSGraphShapedType alloc] initWithShape:@[ @(n_qkv), @(ng_h) ] dataType:MPSDataTypeUInt4];
    aft[st->at_o_w] = [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(q_dim) ] dataType:MPSDataTypeUInt4];
    aft[st->at_o_s] = [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(ng_q) ] dataType:MPSDataTypeFloat16];
    aft[st->at_o_z] = [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(ng_q) ] dataType:MPSDataTypeUInt4];
    aft[st->at_cos] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @1, @(M), @(hd) ] dataType:MPSDataTypeFloat16];
    aft[st->at_sin] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @1, @(M), @(hd) ] dataType:MPSDataTypeFloat16];
    if (pos > 0u) {
        aft[st->at_k_prev] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(Hkv), @(pos), @(D) ] dataType:MPSDataTypeFloat16];
        aft[st->at_v_prev] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(Hkv), @(pos), @(D) ] dataType:MPSDataTypeFloat16];
    }
    if (M > 1u) {
        aft[st->at_mask] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @1, @(M), @(C) ] dataType:MPSDataTypeFloat16];
    }
    st->attn_exec = [ag compileWithDevice:gdev
                                    feeds:aft
                            targetTensors:@[
                                st->at_res_mid, st->at_x_norm2, st->at_k_new,
                                st->at_v_new
                            ]
                         targetOperations:nil
                    compilationDescriptor:cd1];
    if (st->attn_exec != nil) {
        for (uint32_t l = 0u; l < st->num_layers; l++) {
            lm_layer_base *lb = &st->lb[l];
            NSMutableDictionary *fm = [NSMutableDictionary new];
            fm[st->at_x] = st->td_h;
            fm[st->at_na] = lb->td_na;
            fm[st->at_nf] = lb->td_nf;
            if (ld->has_qk_norm) {
                fm[st->at_qn] = lb->td_qn;
                fm[st->at_kn] = lb->td_kn;
            }
            fm[st->at_qkv_w] = lb->td_qkv_w;
            fm[st->at_qkv_s] = lb->td_qkv_s;
            fm[st->at_qkv_z] = lb->td_qkv_z;
            fm[st->at_o_w] = lb->td_o_w;
            fm[st->at_o_s] = lb->td_o_s;
            fm[st->at_o_z] = lb->td_o_z;
            fm[st->at_cos] = st->td_cos;
            fm[st->at_sin] = st->td_sin;
            if (pos > 0u) {
                fm[st->at_k_prev] = lb->td_k_prev;
                fm[st->at_v_prev] = lb->td_v_prev;
            }
            if (M > 1u) fm[st->at_mask] = st->td_mask;
            NSDictionary *tm = @{
                st->at_res_mid : st->td_res_mid,
                st->at_x_norm2 : st->td_x_norm2,
                st->at_k_new : lb->td_k_new,
                st->at_v_new : lb->td_v_new,
            };
            NSArray *ins = nil, *outs = nil;
            if (map_exec_io(st->attn_exec, fm, tm, &ins, &outs)) {
                lb->attn_in = ins;
                lb->attn_out = outs;
            } else {
                st->attn_exec = nil;
                break;
            }
        }
    }

    // 2. Reusable Single-Expert Active MoE sub-graph
    MPSGraph *mg = [MPSGraph new];
    st->moe_g = mg;
    NSArray<NSNumber *> *x_sh = (M == 1u) ? @[ @1, @(H) ] : @[ @(-1), @(H) ];
    st->mt_x = [mg placeholderWithShape:x_sh dataType:MPSDataTypeFloat16 name:@"x"];
    st->mt_wg = [mg placeholderWithShape:@[ @(Inter), @(H) ] dataType:MPSDataTypeUInt4 name:@"wg"];
    st->mt_sg = [mg placeholderWithShape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16 name:@"sg"];
    st->mt_zg = [mg placeholderWithShape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4 name:@"zg"];
    st->mt_wu = [mg placeholderWithShape:@[ @(Inter), @(H) ] dataType:MPSDataTypeUInt4 name:@"wu"];
    st->mt_su = [mg placeholderWithShape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16 name:@"su"];
    st->mt_zu = [mg placeholderWithShape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4 name:@"zu"];
    st->mt_wd = [mg placeholderWithShape:@[ @(H), @(Inter) ] dataType:MPSDataTypeUInt4 name:@"wd"];
    st->mt_sd = [mg placeholderWithShape:@[ @(H), @(ng_i) ] dataType:MPSDataTypeFloat16 name:@"sd"];
    st->mt_zd = [mg placeholderWithShape:@[ @(H), @(ng_i) ] dataType:MPSDataTypeUInt4 name:@"zd"];

    MPSGraphTensor *go = mps_w4_proj(mg, st->mt_x, st->mt_wg, st->mt_sg, st->mt_zg);
    MPSGraphTensor *uo = mps_w4_proj(mg, st->mt_x, st->mt_wu, st->mt_su, st->mt_zu);
    MPSGraphTensor *gf = [mg castTensor:go toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *uf = [mg castTensor:uo toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *silu = [mg multiplicationWithPrimaryTensor:gf
                                               secondaryTensor:[mg sigmoidWithTensor:gf name:nil]
                                                          name:nil];
    MPSGraphTensor *mid = [mg castTensor:[mg multiplicationWithPrimaryTensor:silu
                                                             secondaryTensor:uf
                                                                        name:nil]
                                  toType:MPSDataTypeFloat16
                                    name:nil];
    st->mt_out = mps_w4_proj(mg, mid, st->mt_wd, st->mt_sd, st->mt_zd);

    NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *mft = @{
        st->mt_x : [[MPSGraphShapedType alloc] initWithShape:x_sh dataType:MPSDataTypeFloat16],
        st->mt_wg : [[MPSGraphShapedType alloc] initWithShape:@[ @(Inter), @(H) ] dataType:MPSDataTypeUInt4],
        st->mt_sg : [[MPSGraphShapedType alloc] initWithShape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16],
        st->mt_zg : [[MPSGraphShapedType alloc] initWithShape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4],
        st->mt_wu : [[MPSGraphShapedType alloc] initWithShape:@[ @(Inter), @(H) ] dataType:MPSDataTypeUInt4],
        st->mt_su : [[MPSGraphShapedType alloc] initWithShape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16],
        st->mt_zu : [[MPSGraphShapedType alloc] initWithShape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4],
        st->mt_wd : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(Inter) ] dataType:MPSDataTypeUInt4],
        st->mt_sd : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(ng_i) ] dataType:MPSDataTypeFloat16],
        st->mt_zd : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(ng_i) ] dataType:MPSDataTypeUInt4],
    };
    st->moe_exec = [mg compileWithDevice:gdev
                                   feeds:mft
                           targetTensors:@[ st->mt_out ]
                        targetOperations:nil
                   compilationDescriptor:cd1];
    if (st->moe_exec != nil) {
        MPSGraphTensor *slots[10] = {
            st->mt_x,  st->mt_wg, st->mt_sg, st->mt_zg, st->mt_wu,
            st->mt_su, st->mt_zu, st->mt_wd, st->mt_sd, st->mt_zd,
        };
        int ok = (st->moe_exec.feedTensors.count == 10u);
        for (NSUInteger fi = 0u; fi < 10u && ok; fi++) {
            MPSGraphTensor *ft = st->moe_exec.feedTensors[fi];
            int idx = -1;
            for (int k = 0; k < 10; k++) {
                if (ft == slots[k]) { idx = k; break; }
            }
            if (idx < 0) ok = 0;
            else st->moe_feed_map[fi] = idx;
        }
        if (!ok) st->moe_exec = nil;
    }

    // 3. Embed + Final Norm + LM Head + argMax graphs (multi-layer LLM only)
    if (st->is_llm) {
        const uint32_t V = st->llm_desc.vocab_size;
        MPSGraph *eg = [MPSGraph new];
        st->emb_g = eg;
        st->et_tok = [eg placeholderWithShape:@[ @(M) ] dataType:MPSDataTypeUInt32 name:@"tok"];
        st->et_w = [eg placeholderWithShape:@[ @(V), @(H / 2u) ] dataType:MPSDataTypeUInt8 name:@"ew"];
        st->et_s = [eg placeholderWithShape:@[ @(V), @(ng_h) ] dataType:MPSDataTypeFloat16 name:@"es"];
        st->et_z = [eg placeholderWithShape:@[ @(V), @(ng_h / 2u) ] dataType:MPSDataTypeUInt8 name:@"ez"];
        st->et_out = mps_embed_w4_u8(eg, st->et_tok, st->et_w, st->et_s,
                                     st->et_z, M, H, gs);
        st->td_et_tok = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->tok_buf[VS_BASE] shape:@[ @(M) ] dataType:MPSDataTypeUInt32];
        st->td_et_w = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->embed_w[VS_BASE] shape:@[ @(V), @(H / 2u) ] dataType:MPSDataTypeUInt8];
        st->td_et_s = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->embed_s[VS_BASE] shape:@[ @(V), @(ng_h) ] dataType:MPSDataTypeFloat16];
        st->td_et_z = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->embed_z[VS_BASE] shape:@[ @(V), @(ng_h / 2u) ] dataType:MPSDataTypeUInt8];
        NSDictionary *eft = @{
            st->et_tok : [[MPSGraphShapedType alloc] initWithShape:@[ @(M) ] dataType:MPSDataTypeUInt32],
            st->et_w : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H / 2u) ] dataType:MPSDataTypeUInt8],
            st->et_s : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(ng_h) ] dataType:MPSDataTypeFloat16],
            st->et_z : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(ng_h / 2u) ] dataType:MPSDataTypeUInt8],
        };
        st->emb_exec = [eg compileWithDevice:gdev
                                       feeds:eft
                               targetTensors:@[ st->et_out ]
                            targetOperations:nil
                       compilationDescriptor:cd1];
        if (st->emb_exec != nil) {
            NSArray *ei = nil, *eo = nil;
            if (map_exec_io(st->emb_exec,
                            @{st->et_tok : st->td_et_tok, st->et_w : st->td_et_w,
                              st->et_s : st->td_et_s, st->et_z : st->td_et_z},
                            @{st->et_out : st->td_h}, &ei, &eo)) {
                st->emb_in = ei;
                st->emb_out = eo;
            } else {
                st->emb_exec = nil;
            }
        }

        MPSGraph *hg = [MPSGraph new];
        st->head_g = hg;
        st->ht_h = [hg placeholderWithShape:@[ @(M), @(H) ] dataType:MPSDataTypeFloat16 name:@"h"];
        st->ht_nf = [hg placeholderWithShape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16 name:@"nf"];
        st->ht_lw = [hg placeholderWithShape:@[ @(V), @(H) ] dataType:MPSDataTypeUInt4 name:@"lw"];
        st->ht_ls = [hg placeholderWithShape:@[ @(V), @(ng_h) ] dataType:MPSDataTypeFloat16 name:@"ls"];
        st->ht_lz = [hg placeholderWithShape:@[ @(V), @(ng_h) ] dataType:MPSDataTypeUInt4 name:@"lz"];
        MPSGraphTensor *hlast =
            (M > 1u) ? [hg sliceTensor:st->ht_h
                             dimension:0
                                 start:(NSInteger)(M - 1u)
                                length:1
                                  name:nil]
                     : st->ht_h;
        MPSGraphTensor *hn = [hg
            castTensor:mps_rmsnorm_f32(
                           hg,
                           [hg castTensor:hlast toType:MPSDataTypeFloat32 name:nil],
                           [hg castTensor:st->ht_nf toType:MPSDataTypeFloat32 name:nil],
                           ld->eps)
                toType:MPSDataTypeFloat16
                  name:nil];
        st->ht_log = mps_w4_proj(hg, hn, st->ht_lw, st->ht_ls, st->ht_lz);
        st->ht_am =
            [hg reductionArgMaximumWithTensor:st->ht_log axis:-1 name:nil];
        st->td_ht_nf = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->norm_final[VS_BASE] shape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16];
        st->td_ht_lw = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->embed_w[VS_BASE] shape:@[ @(V), @(H) ] dataType:MPSDataTypeUInt4];
        st->td_ht_ls = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->embed_s[VS_BASE] shape:@[ @(V), @(ng_h) ] dataType:MPSDataTypeFloat16];
        st->td_ht_lz = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->embed_z[VS_BASE] shape:@[ @(V), @(ng_h) ] dataType:MPSDataTypeUInt4];
        st->td_ht_log = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->logits[VS_BASE] shape:@[ @1, @(V) ] dataType:MPSDataTypeFloat16];
        st->td_ht_am = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->argmax_buf[VS_BASE] shape:@[ @1, @1 ] dataType:MPSDataTypeInt32];
        NSDictionary *hft = @{
            st->ht_h : [[MPSGraphShapedType alloc] initWithShape:@[ @(M), @(H) ] dataType:MPSDataTypeFloat16],
            st->ht_nf : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16],
            st->ht_lw : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(H) ] dataType:MPSDataTypeUInt4],
            st->ht_ls : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(ng_h) ] dataType:MPSDataTypeFloat16],
            st->ht_lz : [[MPSGraphShapedType alloc] initWithShape:@[ @(V), @(ng_h) ] dataType:MPSDataTypeUInt4],
        };
        st->head_exec = [hg compileWithDevice:gdev
                                        feeds:hft
                                targetTensors:@[ st->ht_log, st->ht_am ]
                             targetOperations:nil
                        compilationDescriptor:cd1];
        if (st->head_exec != nil) {
            NSArray *hi = nil, *ho = nil;
            if (map_exec_io(
                    st->head_exec,
                    @{st->ht_h : st->td_h, st->ht_nf : st->td_ht_nf,
                      st->ht_lw : st->td_ht_lw, st->ht_ls : st->td_ht_ls,
                      st->ht_lz : st->td_ht_lz},
                    @{st->ht_log : st->td_ht_log, st->ht_am : st->td_ht_am},
                    &hi, &ho)) {
                st->head_in = hi;
                st->head_out = ho;
            } else {
                st->head_exec = nil;
            }
        }
    }

    // 4. Full-E single-CB compiled executable for Mixtral 1-layer (E=8)
    if (st->race_full) {
        lm_layer_base *lb = &st->lb[0];
        MPSGraph *fg = [MPSGraph new];
        st->full_g = fg;
        MPSGraphTensor *fx = [fg placeholderWithShape:@[ @(M), @(H) ] dataType:MPSDataTypeFloat16 name:@"x"];
        MPSGraphTensor *fna = [fg placeholderWithShape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16 name:@"na"];
        MPSGraphTensor *fnf = [fg placeholderWithShape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16 name:@"nf"];
        MPSGraphTensor *fqw = [fg placeholderWithShape:@[ @(n_qkv), @(H) ] dataType:MPSDataTypeUInt4 name:@"qw"];
        MPSGraphTensor *fqs = [fg placeholderWithShape:@[ @(n_qkv), @(ng_h) ] dataType:MPSDataTypeFloat16 name:@"qs"];
        MPSGraphTensor *fqz = [fg placeholderWithShape:@[ @(n_qkv), @(ng_h) ] dataType:MPSDataTypeUInt4 name:@"qz"];
        MPSGraphTensor *fow = [fg placeholderWithShape:@[ @(H), @(q_dim) ] dataType:MPSDataTypeUInt4 name:@"ow"];
        MPSGraphTensor *fos = [fg placeholderWithShape:@[ @(H), @(ng_q) ] dataType:MPSDataTypeFloat16 name:@"os"];
        MPSGraphTensor *foz = [fg placeholderWithShape:@[ @(H), @(ng_q) ] dataType:MPSDataTypeUInt4 name:@"oz"];
        MPSGraphTensor *fcos = [fg placeholderWithShape:@[ @1, @1, @(M), @(hd) ] dataType:MPSDataTypeFloat16 name:@"cos"];
        MPSGraphTensor *fsin = [fg placeholderWithShape:@[ @1, @1, @(M), @(hd) ] dataType:MPSDataTypeFloat16 name:@"sin"];
        MPSGraphTensor *fkp = (pos > 0u) ? [fg placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ] dataType:MPSDataTypeFloat16 name:@"kp"] : nil;
        MPSGraphTensor *fvp = (pos > 0u) ? [fg placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ] dataType:MPSDataTypeFloat16 name:@"vp"] : nil;
        MPSGraphTensor *fmk = (M > 1u) ? [fg placeholderWithShape:@[ @1, @1, @(M), @(C) ] dataType:MPSDataTypeFloat16 name:@"mk"] : nil;
        MPSGraphTensor *fwr = [fg placeholderWithShape:@[ @(E), @(H) ] dataType:MPSDataTypeFloat16 name:@"wr"];
        MPSGraphTensor *fwg = [fg placeholderWithShape:@[ @(E), @(Inter), @(H) ] dataType:MPSDataTypeUInt4 name:@"wg"];
        MPSGraphTensor *fsg = [fg placeholderWithShape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16 name:@"sg"];
        MPSGraphTensor *fzg = [fg placeholderWithShape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4 name:@"zg"];
        MPSGraphTensor *fwu = [fg placeholderWithShape:@[ @(E), @(Inter), @(H) ] dataType:MPSDataTypeUInt4 name:@"wu"];
        MPSGraphTensor *fsu = [fg placeholderWithShape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16 name:@"su"];
        MPSGraphTensor *fzu = [fg placeholderWithShape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4 name:@"zu"];
        MPSGraphTensor *fwd = [fg placeholderWithShape:@[ @(E), @(H), @(Inter) ] dataType:MPSDataTypeUInt4 name:@"wd"];
        MPSGraphTensor *fsd = [fg placeholderWithShape:@[ @(E), @(H), @(ng_i) ] dataType:MPSDataTypeFloat16 name:@"sd"];
        MPSGraphTensor *fzd = [fg placeholderWithShape:@[ @(E), @(H), @(ng_i) ] dataType:MPSDataTypeUInt4 name:@"zd"];

        MPSGraphTensor *fxf = [fg castTensor:fx toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *fh1 = [fg castTensor:mps_rmsnorm_f32(fg, fxf, [fg castTensor:fna toType:MPSDataTypeFloat32 name:nil], ld->eps)
                                      toType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor *fqkv = mps_w4_proj(fg, fh1, fqw, fqs, fqz);
        MPSGraphTensor *fq4 = [fg transposeTensor:[fg reshapeTensor:[fg sliceTensor:fqkv dimension:1 start:0 length:q_dim name:nil]
                                                          withShape:@[ @1, @(M), @(Hq), @(D) ] name:nil]
                                        dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *fk4 = [fg transposeTensor:[fg reshapeTensor:[fg sliceTensor:fqkv dimension:1 start:q_dim length:kv_dim name:nil]
                                                          withShape:@[ @1, @(M), @(Hkv), @(D) ] name:nil]
                                        dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *fv4 = [fg transposeTensor:[fg reshapeTensor:[fg sliceTensor:fqkv dimension:1 start:(NSInteger)(q_dim + kv_dim) length:kv_dim name:nil]
                                                          withShape:@[ @1, @(M), @(Hkv), @(D) ] name:nil]
                                        dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *fqr = mps_rope_half(fg, fq4, fcos, fsin, hd);
        MPSGraphTensor *fkr = mps_rope_half(fg, fk4, fcos, fsin, hd);
        MPSGraphTensor *fka = (pos > 0u) ? [fg concatTensors:@[ fkp, fkr ] dimension:2 name:nil] : fkr;
        MPSGraphTensor *fva = (pos > 0u) ? [fg concatTensors:@[ fvp, fv4 ] dimension:2 name:nil] : fv4;
        MPSGraphTensor *fsdpa = [fg scaledDotProductAttentionWithQueryTensor:fqr keyTensor:fka valueTensor:fva
                                                                  maskTensor:fmk scale:(1.0f / sqrtf((float)D)) name:nil];
        MPSGraphTensor *faflat = [fg reshapeTensor:[fg transposeTensor:fsdpa dimension:1 withDimension:2 name:nil]
                                         withShape:@[ @(M), @(q_dim) ] name:nil];
        MPSGraphTensor *fo = mps_w4_proj(fg, faflat, fow, fos, foz);
        MPSGraphTensor *frm = [fg additionWithPrimaryTensor:fxf secondaryTensor:[fg castTensor:fo toType:MPSDataTypeFloat32 name:nil] name:nil];
        MPSGraphTensor *fxn2 = [fg castTensor:mps_rmsnorm_f32(fg, frm, [fg castTensor:fnf toType:MPSDataTypeFloat32 name:nil], ld->eps)
                                       toType:MPSDataTypeFloat16 name:nil];

        MPSGraphTensor *frlog = [fg matrixMultiplicationWithPrimaryTensor:[fg castTensor:fxn2 toType:MPSDataTypeFloat32 name:nil]
                                                          secondaryTensor:[fg transposeTensor:[fg castTensor:fwr toType:MPSDataTypeFloat32 name:nil]
                                                                                    dimension:0 withDimension:1 name:nil] name:nil];
        NSArray<MPSGraphTensor *> *ftk = [fg topKWithSourceTensor:frlog axis:-1 k:K name:nil];
        MPSGraphTensor *ftkw = [fg softMaxWithTensor:ftk[0] axis:-1 name:nil];
        MPSGraphTensor *ftki = ftk[1];

        MPSGraphTensor *dg = [fg dequantizeTensor:fwg scaleTensor:fsg zeroPointTensor:fzg dataType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor *du = [fg dequantizeTensor:fwu scaleTensor:fsu zeroPointTensor:fzu dataType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor *dd = [fg dequantizeTensor:fwd scaleTensor:fsd zeroPointTensor:fzd dataType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor *xb = [fg broadcastTensor:[fg reshapeTensor:fxn2 withShape:@[ @1, @(M), @(H) ] name:nil]
                                         toShape:@[ @(E), @(M), @(H) ] name:nil];
        MPSGraphTensor *fgo = [fg matrixMultiplicationWithPrimaryTensor:xb secondaryTensor:[fg transposeTensor:dg dimension:1 withDimension:2 name:nil] name:nil];
        MPSGraphTensor *fuo = [fg matrixMultiplicationWithPrimaryTensor:xb secondaryTensor:[fg transposeTensor:du dimension:1 withDimension:2 name:nil] name:nil];
        MPSGraphTensor *fgf = [fg castTensor:fgo toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *fuf = [fg castTensor:fuo toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *fmid = [fg castTensor:[fg multiplicationWithPrimaryTensor:[fg multiplicationWithPrimaryTensor:fgf secondaryTensor:[fg sigmoidWithTensor:fgf name:nil] name:nil]
                                                                  secondaryTensor:fuf name:nil]
                                       toType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor *feo = [fg matrixMultiplicationWithPrimaryTensor:fmid secondaryTensor:[fg transposeTensor:dd dimension:1 withDimension:2 name:nil] name:nil];
        MPSGraphTensor *fseh = [fg transposeTensor:[fg castTensor:feo toType:MPSDataTypeFloat32 name:nil] dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *fsel = [fg gatherWithUpdatesTensor:fseh indicesTensor:ftki axis:1 batchDimensions:1 name:nil];
        MPSGraphTensor *fmoe = [fg reshapeTensor:[fg reductionSumWithTensor:[fg multiplicationWithPrimaryTensor:fsel secondaryTensor:[fg reshapeTensor:ftkw withShape:@[ @(M), @(K), @1 ] name:nil] name:nil] axis:1 name:nil]
                                       withShape:@[ @(M), @(H) ] name:nil];
        MPSGraphTensor *fout = [fg castTensor:[fg additionWithPrimaryTensor:frm secondaryTensor:fmoe name:nil]
                                       toType:MPSDataTypeFloat16 name:nil];

        NSMutableDictionary *fft = [NSMutableDictionary new];
        NSMutableDictionary *ffm = [NSMutableDictionary new];
        fft[fx] = [[MPSGraphShapedType alloc] initWithShape:@[ @(M), @(H) ] dataType:MPSDataTypeFloat16];
        ffm[fx] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->x[VS_BASE] shape:@[ @(M), @(H) ] dataType:MPSDataTypeFloat16];
        fft[fna] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16];
        ffm[fna] = lb->td_na;
        fft[fnf] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16];
        ffm[fnf] = lb->td_nf;
        fft[fqw] = [[MPSGraphShapedType alloc] initWithShape:@[ @(n_qkv), @(H) ] dataType:MPSDataTypeUInt4];
        ffm[fqw] = lb->td_qkv_w;
        fft[fqs] = [[MPSGraphShapedType alloc] initWithShape:@[ @(n_qkv), @(ng_h) ] dataType:MPSDataTypeFloat16];
        ffm[fqs] = lb->td_qkv_s;
        fft[fqz] = [[MPSGraphShapedType alloc] initWithShape:@[ @(n_qkv), @(ng_h) ] dataType:MPSDataTypeUInt4];
        ffm[fqz] = lb->td_qkv_z;
        fft[fow] = [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(q_dim) ] dataType:MPSDataTypeUInt4];
        ffm[fow] = lb->td_o_w;
        fft[fos] = [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(ng_q) ] dataType:MPSDataTypeFloat16];
        ffm[fos] = lb->td_o_s;
        fft[foz] = [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(ng_q) ] dataType:MPSDataTypeUInt4];
        ffm[foz] = lb->td_o_z;
        fft[fcos] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @1, @(M), @(hd) ] dataType:MPSDataTypeFloat16];
        ffm[fcos] = st->td_cos;
        fft[fsin] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @1, @(M), @(hd) ] dataType:MPSDataTypeFloat16];
        ffm[fsin] = st->td_sin;
        if (pos > 0u) {
            fft[fkp] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(Hkv), @(pos), @(D) ] dataType:MPSDataTypeFloat16];
            ffm[fkp] = lb->td_k_prev;
            fft[fvp] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(Hkv), @(pos), @(D) ] dataType:MPSDataTypeFloat16];
            ffm[fvp] = lb->td_v_prev;
        }
        if (M > 1u) {
            fft[fmk] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @1, @(M), @(C) ] dataType:MPSDataTypeFloat16];
            ffm[fmk] = st->td_mask;
        }
        fft[fwr] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(H) ] dataType:MPSDataTypeFloat16];
        ffm[fwr] = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->w_router shape:@[ @(E), @(H) ] dataType:MPSDataTypeFloat16];
        fft[fwg] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(Inter), @(H) ] dataType:MPSDataTypeUInt4];
        ffm[fwg] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->full_wg shape:@[ @(E), @(Inter), @(H) ] dataType:MPSDataTypeUInt4];
        fft[fsg] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16];
        ffm[fsg] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->full_sg shape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16];
        fft[fzg] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4];
        ffm[fzg] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->full_zg shape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4];
        fft[fwu] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(Inter), @(H) ] dataType:MPSDataTypeUInt4];
        ffm[fwu] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->full_wu shape:@[ @(E), @(Inter), @(H) ] dataType:MPSDataTypeUInt4];
        fft[fsu] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16];
        ffm[fsu] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->full_su shape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16];
        fft[fzu] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4];
        ffm[fzu] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->full_zu shape:@[ @(E), @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4];
        fft[fwd] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(H), @(Inter) ] dataType:MPSDataTypeUInt4];
        ffm[fwd] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->full_wd shape:@[ @(E), @(H), @(Inter) ] dataType:MPSDataTypeUInt4];
        fft[fsd] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(H), @(ng_i) ] dataType:MPSDataTypeFloat16];
        ffm[fsd] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->full_sd shape:@[ @(E), @(H), @(ng_i) ] dataType:MPSDataTypeFloat16];
        fft[fzd] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(H), @(ng_i) ] dataType:MPSDataTypeUInt4];
        ffm[fzd] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->full_zd shape:@[ @(E), @(H), @(ng_i) ] dataType:MPSDataTypeUInt4];

        st->full_exec = [fg compileWithDevice:gdev
                                        feeds:fft
                                targetTensors:@[ fout, fkr, fv4 ]
                             targetOperations:nil
                        compilationDescriptor:cd1];
        if (st->full_exec != nil) {
            MPSGraphTensorData *td_fout = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->out[VS_BASE]
                            shape:@[ @(M), @(H) ]
                         dataType:MPSDataTypeFloat16];
            NSArray *fi = nil, *fo_arr = nil;
            if (map_exec_io(st->full_exec, ffm,
                            @{fout : td_fout, fkr : lb->td_k_new, fv4 : lb->td_v_new},
                            &fi, &fo_arr)) {
                st->full_in = fi;
                st->full_out = fo_arr;
            } else {
                st->full_exec = nil;
            }
        }
    }
}

static bm_status run_base_once(lm_moe_vs_state *st, lm_moe_base_id cand,
                               int use_event)
{
    @autoreleasepool {
        if (cand == LM_BASE_FULL_EX) {
            if (st->full_exec == nil) return BM_ERR_GPU;
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:lm_queue];
            [st->full_exec encodeToCommandBuffer:mcb
                                     inputsArray:st->full_in
                                    resultsArray:st->full_out
                             executionDescriptor:nil];
            return wait_cb(mcb.commandBuffer, use_event);
        }

        const bm_moe_layer_w4a16_desc *ld = &st->layer_desc;
        const uint32_t M = st->seq_q;
        const uint32_t pos = st->pos_offset;
        const uint32_t H = ld->hidden_dim;
        const uint32_t E = ld->moe.num_experts;
        const uint32_t K = ld->moe.top_k;
        MPSGraphExecutionDescriptor *ed =
            (cand == LM_BASE_ACT_L0) ? st->ed_l0 : nil;

        if (!st->is_llm) {
            memcpy(st->b_h.contents, st->x[VS_BASE].contents,
                   (size_t)M * H * 2u);
        }

        for (uint32_t l = 0u; l < st->num_layers; l++) {
            lm_layer_base *lb = &st->lb[l];
            MPSCommandBuffer *acb =
                [MPSCommandBuffer commandBufferFromCommandQueue:lm_queue];
            if (st->is_llm && l == 0u) {
                if (cand == LM_BASE_ACT_EX && st->emb_exec != nil) {
                    [st->emb_exec encodeToCommandBuffer:acb
                                            inputsArray:st->emb_in
                                           resultsArray:st->emb_out
                                    executionDescriptor:nil];
                } else {
                    NSDictionary *ef = @{
                        st->et_tok : st->td_et_tok,
                        st->et_w : st->td_et_w,
                        st->et_s : st->td_et_s,
                        st->et_z : st->td_et_z,
                    };
                    [st->emb_g encodeToCommandBuffer:acb
                                               feeds:ef
                                    targetOperations:nil
                                   resultsDictionary:@{st->et_out : st->td_h}
                                 executionDescriptor:ed];
                }
            }
            if (cand == LM_BASE_ACT_EX && st->attn_exec != nil) {
                [st->attn_exec encodeToCommandBuffer:acb
                                         inputsArray:lb->attn_in
                                        resultsArray:lb->attn_out
                                 executionDescriptor:nil];
            } else {
                NSMutableDictionary *af = [NSMutableDictionary new];
                af[st->at_x] = st->td_h;
                af[st->at_na] = lb->td_na;
                af[st->at_nf] = lb->td_nf;
                if (ld->has_qk_norm) {
                    af[st->at_qn] = lb->td_qn;
                    af[st->at_kn] = lb->td_kn;
                }
                af[st->at_qkv_w] = lb->td_qkv_w;
                af[st->at_qkv_s] = lb->td_qkv_s;
                af[st->at_qkv_z] = lb->td_qkv_z;
                af[st->at_o_w] = lb->td_o_w;
                af[st->at_o_s] = lb->td_o_s;
                af[st->at_o_z] = lb->td_o_z;
                af[st->at_cos] = st->td_cos;
                af[st->at_sin] = st->td_sin;
                if (pos > 0u) {
                    af[st->at_k_prev] = lb->td_k_prev;
                    af[st->at_v_prev] = lb->td_v_prev;
                }
                if (M > 1u) af[st->at_mask] = st->td_mask;
                [st->attn_g encodeToCommandBuffer:acb
                                            feeds:af
                                 targetOperations:nil
                                resultsDictionary:@{
                                    st->at_res_mid : st->td_res_mid,
                                    st->at_x_norm2 : st->td_x_norm2,
                                    st->at_k_new : lb->td_k_new,
                                    st->at_v_new : lb->td_v_new,
                                }
                              executionDescriptor:ed];
            }
            bm_status wst = wait_cb(acb.commandBuffer, use_event);
            if (wst != BM_OK) return wst;

            // Accelerate cblas_sgemm router + top-k + active-expert gather
            const __fp16 *x2_16 = (const __fp16 *)st->b_x_norm2.contents;
            float *xf32 = st->r_x_f32;
            const size_t tot = (size_t)M * H;
            for (size_t i = 0u; i < tot; i += 8u) {
                float16x8_t v = vld1q_f16(x2_16 + i);
                vst1q_f32(xf32 + i, vcvt_f32_f16(vget_low_f16(v)));
                vst1q_f32(xf32 + i + 4u, vcvt_f32_f16(vget_high_f16(v)));
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)E,
                        (int)H, 1.0f, xf32, (int)H, lb->wr_f32, (int)H, 0.0f,
                        st->r_logits, (int)E);

            uint32_t e_cnt[256] = {0u};
            for (uint32_t t = 0u; t < M; t++) {
                const float *lr = st->r_logits + (size_t)t * E;
                float vals[256];
                if (ld->moe.router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
                    float mx = lr[0];
                    for (uint32_t e = 1u; e < E; e++)
                        if (lr[e] > mx) mx = lr[e];
                    float sm = 0.0f;
                    for (uint32_t e = 0u; e < E; e++) {
                        vals[e] = expf(lr[e] - mx);
                        sm += vals[e];
                    }
                    float is = 1.0f / sm;
                    for (uint32_t e = 0u; e < E; e++) vals[e] *= is;
                } else {
                    memcpy(vals, lr, (size_t)E * sizeof(float));
                }
                int used[256] = {0};
                for (uint32_t k = 0u; k < K; k++) {
                    uint32_t best = 0u;
                    float bv = -INFINITY;
                    for (uint32_t e = 0u; e < E; e++) {
                        if (!used[e] && vals[e] > bv) {
                            bv = vals[e];
                            best = e;
                        }
                    }
                    used[best] = 1;
                    st->r_ids[(size_t)t * K + k] = best;
                    st->r_ws[(size_t)t * K + k] = bv;
                    e_cnt[best]++;
                }
                if (ld->moe.router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
                    if (ld->moe.renorm) {
                        float ws = 0.0f;
                        for (uint32_t k = 0u; k < K; k++)
                            ws += st->r_ws[(size_t)t * K + k];
                        float iw = 1.0f / ws;
                        for (uint32_t k = 0u; k < K; k++)
                            st->r_ws[(size_t)t * K + k] *= iw;
                    }
                } else {
                    float mx = st->r_ws[(size_t)t * K];
                    for (uint32_t k = 1u; k < K; k++)
                        if (st->r_ws[(size_t)t * K + k] > mx)
                            mx = st->r_ws[(size_t)t * K + k];
                    float sm = 0.0f;
                    for (uint32_t k = 0u; k < K; k++) {
                        st->r_ws[(size_t)t * K + k] =
                            expf(st->r_ws[(size_t)t * K + k] - mx);
                        sm += st->r_ws[(size_t)t * K + k];
                    }
                    float is = 1.0f / sm;
                    for (uint32_t k = 0u; k < K; k++)
                        st->r_ws[(size_t)t * K + k] *= is;
                }
            }

            uint32_t e_off[257] = {0u};
            for (uint32_t e = 0u; e < E; e++) e_off[e + 1u] = e_off[e] + e_cnt[e];
            uint32_t cur_off[256];
            memcpy(cur_off, e_off, sizeof cur_off);
            for (uint32_t t = 0u; t < M; t++) {
                for (uint32_t k = 0u; k < K; k++) {
                    uint32_t e = st->r_ids[(size_t)t * K + k];
                    uint32_t p = cur_off[e]++;
                    st->r_stok[p] = t;
                    st->r_inv[(size_t)t * K + k] = p;
                }
            }

            // Encode ONLY active experts into ONE Metal command buffer
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:lm_queue];
            for (uint32_t e = 0u; e < E; e++) {
                uint32_t cnt = e_cnt[e];
                if (cnt == 0u) continue;
                if (cnt > st->ex_cap[e]) {
                    st->ex_in[e] = new_shared((size_t)cnt * H * 2u);
                    st->ex_out[e] = new_shared((size_t)cnt * H * 2u);
                    st->ex_cap[e] = cnt;
                }
                id<MTLBuffer> xb = st->ex_in[e];
                id<MTLBuffer> ob = st->ex_out[e];
                uint16_t *xd = (uint16_t *)xb.contents;
                const uint16_t *xs = (const uint16_t *)st->b_x_norm2.contents;
                for (uint32_t i = 0u; i < cnt; i++) {
                    memcpy(xd + (size_t)i * H,
                           xs + (size_t)st->r_stok[e_off[e] + i] * H,
                           (size_t)H * 2u);
                }
                MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:xb
                                shape:@[ @(cnt), @(H) ]
                             dataType:MPSDataTypeFloat16];
                MPSGraphTensorData *td_o = [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:ob
                                shape:@[ @(cnt), @(H) ]
                             dataType:MPSDataTypeFloat16];
                if (cand == LM_BASE_ACT_EX && st->moe_exec != nil) {
                    MPSGraphTensorData *slots[10] = {
                        td_x,        lb->td_wg[e], lb->td_sg[e], lb->td_zg[e],
                        lb->td_wu[e], lb->td_su[e], lb->td_zu[e], lb->td_wd[e],
                        lb->td_sd[e], lb->td_zd[e],
                    };
                    NSMutableArray *ins = [NSMutableArray arrayWithCapacity:10];
                    for (int k = 0; k < 10; k++) {
                        [ins addObject:slots[st->moe_feed_map[k]]];
                    }
                    [st->moe_exec encodeToCommandBuffer:mcb
                                            inputsArray:ins
                                           resultsArray:@[ td_o ]
                                    executionDescriptor:nil];
                } else {
                    NSDictionary *mf = @{
                        st->mt_x : td_x,
                        st->mt_wg : lb->td_wg[e],
                        st->mt_sg : lb->td_sg[e],
                        st->mt_zg : lb->td_zg[e],
                        st->mt_wu : lb->td_wu[e],
                        st->mt_su : lb->td_su[e],
                        st->mt_zu : lb->td_zu[e],
                        st->mt_wd : lb->td_wd[e],
                        st->mt_sd : lb->td_sd[e],
                        st->mt_zd : lb->td_zd[e],
                    };
                    [st->moe_g encodeToCommandBuffer:mcb
                                               feeds:mf
                                    targetOperations:nil
                                   resultsDictionary:@{st->mt_out : td_o}
                                 executionDescriptor:ed];
                }
            }
            wst = wait_cb(mcb.commandBuffer, use_event);
            if (wst != BM_OK) return wst;

            // NEON weighted combine + residual add: h_next = res_mid + sum w*dn
            const __fp16 *rm_p = (const __fp16 *)st->b_res_mid.contents;
            __fp16 *dst_h =
                (!st->is_llm && l + 1u == st->num_layers)
                    ? (__fp16 *)st->out[VS_BASE].contents
                    : (__fp16 *)st->b_h.contents;
            for (uint32_t t = 0u; t < M; t++) {
                const __fp16 *rr = rm_p + (size_t)t * H;
                __fp16 *dr = dst_h + (size_t)t * H;
                const __fp16 *ptrs[16];
                float ws[16];
                for (uint32_t k = 0u; k < K; k++) {
                    uint32_t e = st->r_ids[(size_t)t * K + k];
                    uint32_t local = st->r_inv[(size_t)t * K + k] - e_off[e];
                    ptrs[k] = (const __fp16 *)st->ex_out[e].contents +
                              (size_t)local * H;
                    ws[k] = st->r_ws[(size_t)t * K + k];
                }
                for (uint32_t c = 0u; c < H; c += 8u) {
                    float16x8_t rv = vld1q_f16(rr + c);
                    float32x4_t a0 = vcvt_f32_f16(vget_low_f16(rv));
                    float32x4_t a1 = vcvt_f32_f16(vget_high_f16(rv));
                    for (uint32_t k = 0u; k < K; k++) {
                        float16x8_t ev = vld1q_f16(ptrs[k] + c);
                        float32x4_t wv = vdupq_n_f32(ws[k]);
                        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(ev)), wv);
                        a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(ev)), wv);
                    }
                    vst1q_f16(dr + c,
                              vcombine_f16(vcvt_f16_f32(a0), vcvt_f16_f32(a1)));
                }
            }
        }

        // Final Norm + 151,936-vocab W4A16 LM Head + argMax
        if (st->is_llm) {
            MPSCommandBuffer *hcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:lm_queue];
            if (cand == LM_BASE_ACT_EX && st->head_exec != nil) {
                [st->head_exec encodeToCommandBuffer:hcb
                                         inputsArray:st->head_in
                                        resultsArray:st->head_out
                                 executionDescriptor:nil];
            } else {
                NSDictionary *hf = @{
                    st->ht_h : st->td_h,
                    st->ht_nf : st->td_ht_nf,
                    st->ht_lw : st->td_ht_lw,
                    st->ht_ls : st->td_ht_ls,
                    st->ht_lz : st->td_ht_lz,
                };
                [st->head_g encodeToCommandBuffer:hcb
                                            feeds:hf
                                 targetOperations:nil
                                resultsDictionary:@{
                                    st->ht_log : st->td_ht_log,
                                    st->ht_am : st->td_ht_am,
                                }
                              executionDescriptor:ed];
            }
            return wait_cb(hcb.commandBuffer, use_event);
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Ours Execution, Verification, Trial Racing & Prepare
// ---------------------------------------------------------------------------

static bm_status run_ours_once(lm_moe_vs_state *st)
{
    if (!st->is_llm) {
        return bm_moe_layer_w4a16_run(
            st->ours_layer, (__bridge void *)st->x[VS_OURS],
            (__bridge void *)st->lo[0].k_cache,
            (__bridge void *)st->lo[0].v_cache,
            (__bridge void *)st->out[VS_OURS], st->seq_q, st->pos_offset,
            BM_LLM_MOE_AUTO, NULL);
    }
    bm_llm_moe_w4a16_kv_cache kv = {
        .k = st->ours_k_arr,
        .v = st->ours_v_arr,
    };
    return bm_llm_moe_w4a16_forward(
        st->ours_llm, &kv, st->tokens, st->seq_q, st->pos_offset, 1,
        (__bridge void *)st->logits[VS_OURS], &st->ours_argmax, BM_LLM_MOE_AUTO,
        NULL);
}

static void check_side(const lm_moe_vs_state *st, const lm_ref_out *ref,
                       int side, int *pass_out, char *text, size_t size)
{
    const double atol = st->is_llm ? 3.5e-2 : 2.0e-2;
    const double rtol = st->is_llm ? 3.5e-2 : 2.0e-2;
    const uint16_t *got =
        st->is_llm ? (const uint16_t *)st->logits[side].contents
                   : (const uint16_t *)st->out[side].contents;
    uint64_t failed = 0u;
    double max_err = 0.0;
    double tol_at_max = atol;
    float best_v = -INFINITY;
    uint32_t cpu_am = 0u;

    for (size_t i = 0u; i < ref->count; i++) {
        float gv = f16_to_f32(got[i]);
        double rv = ref->vals[i];
        double err = fabs((double)gv - rv);
        double tol = atol + rtol * fabs(rv);
        if (!isfinite(gv) || !isfinite(rv) || !isfinite(err) || err > tol) {
            failed++;
        }
        if (isfinite(err) && err >= max_err) {
            max_err = err;
            tol_at_max = tol;
        }
        if (st->is_llm && isfinite(gv) && (i == 0u || gv > best_v)) {
            best_v = gv;
            cpu_am = (uint32_t)i;
        }
    }

    if (st->is_llm) {
        const uint32_t V = st->llm_desc.vocab_size;
        const uint32_t got_am =
            (side == VS_OURS)
                ? st->ours_argmax
                : *(const uint32_t *)st->argmax_buf[VS_BASE].contents;
        int exact_gpu = (got_am == cpu_am && got_am < V);
        double ref_best = ref->vals[ref->argmax];
        double ref_got = (got_am < V) ? ref->vals[got_am] : -INFINITY;
        double arg_tol = 2.0 * (atol + rtol * fabs(ref_best));
        if (!exact_gpu || (ref_best - ref_got) > arg_tol) {
            failed++;
        }
        *pass_out = (failed == 0u);
        snprintf(text, size,
                 "v=%u failed=%llu max_err=%.3g tol=%.3g arg=%u/%u "
                 "bound=acc_f32",
                 V, (unsigned long long)failed, max_err, tol_at_max, got_am,
                 ref->argmax);
    } else {
        *pass_out = (failed == 0u);
        snprintf(text, size,
                 "n=%zu failed=%llu max_err=%.3g tol=%.3g bound=acc_f32",
                 ref->count, (unsigned long long)failed, max_err, tol_at_max);
    }
}

static bm_status trial_base(lm_moe_vs_state *st, lm_moe_base_id cand,
                            int use_event, double *med_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 2 || warmed < LM_MOE_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rs = run_base_once(st, cand, use_event);
        if (rs != BM_OK) return rs;
        warmed += bm_cpu_now_ns() - t0;
        if (w >= 4) break;
    }
    double ts[LM_MOE_TRIAL_SAMPLES];
    for (int i = 0; i < LM_MOE_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rs = run_base_once(st, cand, use_event);
        if (rs != BM_OK) return rs;
        ts[i] = (double)(bm_cpu_now_ns() - t0);
    }
    qsort(ts, LM_MOE_TRIAL_SAMPLES, sizeof ts[0], cmp_double);
    *med_ns_out = ts[LM_MOE_TRIAL_SAMPLES / 2];
    return BM_OK;
}

static bm_status lm_moe_sample(void *ctx, int side, uint32_t calls,
                               uint64_t *ns)
{
    lm_moe_vs_state *st = ctx;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rs = (side == VS_OURS)
                           ? run_ours_once(st)
                           : run_base_once(st, st->base_id, st->base_use_event);
        if (rs != BM_OK) return rs;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static bm_status vs_llm_moe_prepare_inner(const vs_request *request,
                                          vs_pair *pair, char *message,
                                          size_t message_size)
{
    int is_llm = 0, is_mixtral = 0, is_prefill = 0;
    if (strcmp(request->name, "transformer.moe.qwen3.decode") == 0) {
        is_llm = 0;
        is_mixtral = 0;
    } else if (strcmp(request->name, "transformer.moe.mixtral.decode") == 0) {
        is_llm = 0;
        is_mixtral = 1;
    } else if (strcmp(request->name, "llm.moe.qwen3.decode") == 0) {
        is_llm = 1;
        is_prefill = 0;
    } else if (strcmp(request->name, "llm.moe.qwen3.prefill") == 0) {
        is_llm = 1;
        is_prefill = 1;
    } else {
        snprintf(message, message_size, "unknown MoE LLM vs case %s",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != 2 || request->dims[0] == 0u ||
        request->dims[1] == 0u || request->dims[0] > request->dims[1] ||
        request->dims[1] > 65536u) {
        snprintf(message, message_size,
                 "%s: size must be <seq_q>x<seq_kv> with 1 <= seq_q <= seq_kv",
                 request->name);
        return BM_ERR_ARG;
    }

    bm_status status = open_metal(message, message_size);
    if (status != BM_OK) return status;

    lm_moe_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->is_llm = is_llm;
    st->is_mixtral = is_mixtral;
    st->is_prefill = is_prefill;
    st->race_full = (!is_llm && is_mixtral) ? 1 : 0;
    st->corrupt = request->corrupt;
    st->num_layers = is_llm ? Q3_LLM_LAYERS : 1u;
    st->seq_q = (uint32_t)request->dims[0];
    st->seq_kv = (uint32_t)request->dims[1];
    st->pos_offset = st->seq_kv - st->seq_q;

    if (is_mixtral) {
        st->layer_desc = (bm_moe_layer_w4a16_desc){
            .hidden_dim = MX_H,
            .heads_q = MX_HQ,
            .heads_kv = MX_HKV,
            .head_dim = MX_D,
            .attn_group_size = MX_GS,
            .attn_has_zeros = 1,
            .has_qk_norm = 0,
            .max_seq_len = st->seq_kv,
            .eps = MX_EPS,
            .rope_theta = MX_THETA,
            .rope_layout = BM_ROPE_HALF_SPLIT,
            .moe =
                {
                    .num_experts = MX_E,
                    .top_k = MX_K,
                    .hidden = MX_H,
                    .inter = MX_INTER,
                    .group_size = MX_GS,
                    .has_zeros = 1,
                    .router_mode = BM_MOE_ROUTER_TOPK_SOFTMAX,
                    .renorm = 0,
                },
        };
    } else {
        st->layer_desc = (bm_moe_layer_w4a16_desc){
            .hidden_dim = Q3_H,
            .heads_q = Q3_HQ,
            .heads_kv = Q3_HKV,
            .head_dim = Q3_D,
            .attn_group_size = Q3_GS,
            .attn_has_zeros = 1,
            .has_qk_norm = 1,
            .max_seq_len = st->seq_kv,
            .eps = Q3_EPS,
            .rope_theta = Q3_THETA,
            .rope_layout = BM_ROPE_HALF_SPLIT,
            .moe =
                {
                    .num_experts = Q3_E,
                    .top_k = Q3_K,
                    .hidden = Q3_H,
                    .inter = Q3_INTER,
                    .group_size = Q3_GS,
                    .has_zeros = 1,
                    .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
                    .renorm = 1,
                },
        };
    }
    st->llm_desc = (bm_llm_moe_w4a16_desc){
        .num_layers = st->num_layers,
        .vocab_size = Q3_V,
        .layer = st->layer_desc,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };

    const bm_moe_layer_w4a16_desc *ld = &st->layer_desc;
    const uint32_t M = st->seq_q;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos_offset;
    const uint32_t H = ld->hidden_dim;
    const uint32_t Hkv = ld->heads_kv;
    const uint32_t D = ld->head_dim;
    const uint32_t hd = D >> 1;
    const uint32_t gs = ld->attn_group_size;
    const uint32_t E = ld->moe.num_experts;
    const uint32_t K = ld->moe.top_k;
    const uint32_t Inter = ld->moe.inter;
    const uint32_t ng_h = H / gs;
    const uint32_t ng_i = Inter / gs;
    st->q_dim = ld->heads_q * D;
    st->kv_dim = Hkv * D;
    st->n_qkv = st->q_dim + 2u * st->kv_dim;
    const uint32_t ng_q = st->q_dim / gs;

    uint64_t seed = 0x51A79201ull ^ ((uint64_t)M << 20) ^ ((uint64_t)C << 4) ^
                    ((uint64_t)is_llm << 2) ^ (uint64_t)is_mixtral;

    // Allocate top-level inputs / outputs (independent copies for both sides)
    if (!is_llm) {
        size_t xb = (size_t)M * H * 2u;
        st->x[VS_OURS] = new_shared(xb);
        st->x[VS_BASE] = new_shared(xb);
        st->out[VS_OURS] = new_shared(xb);
        st->out[VS_BASE] = new_shared(xb);
        if (!st->x[VS_OURS] || !st->x[VS_BASE] || !st->out[VS_OURS] ||
            !st->out[VS_BASE]) {
            lm_moe_release(st);
            snprintf(message, message_size, "%s: out of Metal memory",
                     request->name);
            return BM_ERR_MEMORY;
        }
        fill_f16_range(st->x[VS_OURS].contents, (size_t)M * H,
                       splitmix64(&seed), -0.5f, 0.5f);
        memcpy(st->x[VS_BASE].contents, st->x[VS_OURS].contents, xb);
    } else {
        const uint32_t V = Q3_V;
        st->tokens = malloc((size_t)M * sizeof(uint32_t));
        if (!st->tokens) {
            lm_moe_release(st);
            return BM_ERR_MEMORY;
        }
        for (uint32_t i = 0u; i < M; i++) {
            st->tokens[i] = (uint32_t)(splitmix64(&seed) % V);
        }
        const size_t ewb = bm_qgemm_w_bytes(V, H);
        const size_t esb = bm_qgemm_scales_count(V, H, gs) * 2u;
        const size_t ezb = bm_qgemm_zeros_bytes(V, H, gs);
        for (int s = 0; s < 2; s++) {
            st->tok_buf[s] = new_shared((size_t)M * 4u);
            st->embed_w[s] = new_shared(ewb);
            st->embed_s[s] = new_shared(esb);
            st->embed_z[s] = new_shared(ezb);
            st->norm_final[s] = new_shared((size_t)H * 2u);
            st->logits[s] = new_shared((size_t)V * 2u);
            st->argmax_buf[s] = new_shared(16u);
            if (!st->tok_buf[s] || !st->embed_w[s] || !st->embed_s[s] ||
                !st->embed_z[s] || !st->norm_final[s] || !st->logits[s] ||
                !st->argmax_buf[s]) {
                lm_moe_release(st);
                snprintf(message, message_size, "%s: out of Metal memory",
                         request->name);
                return BM_ERR_MEMORY;
            }
            memcpy(st->tok_buf[s].contents, st->tokens, (size_t)M * 4u);
        }
        fill_w4_block(st->embed_w[VS_OURS].contents,
                      st->embed_s[VS_OURS].contents,
                      st->embed_z[VS_OURS].contents, V, H, gs, 0.045f,
                      splitmix64(&seed));
        fill_f16_range(st->norm_final[VS_OURS].contents, H, splitmix64(&seed),
                       0.85f, 1.15f);
        parallel_memcpy(st->embed_w[VS_BASE].contents,
                        st->embed_w[VS_OURS].contents, ewb);
        parallel_memcpy(st->embed_s[VS_BASE].contents,
                        st->embed_s[VS_OURS].contents, esb);
        parallel_memcpy(st->embed_z[VS_BASE].contents,
                        st->embed_z[VS_OURS].contents, ezb);
        memcpy(st->norm_final[VS_BASE].contents,
               st->norm_final[VS_OURS].contents, (size_t)H * 2u);
    }

    // Shared Apple MPSGraph scratch + RoPE tables + causal FP16 mask
    st->b_h = new_shared((size_t)M * H * 2u);
    st->b_res_mid = new_shared((size_t)M * H * 2u);
    st->b_x_norm2 = new_shared((size_t)M * H * 2u);
    st->b_cos = new_shared((size_t)M * hd * 2u);
    st->b_sin = new_shared((size_t)M * hd * 2u);
    if (M > 1u) st->b_mask = new_shared((size_t)M * C * 2u);
    if (!st->b_h || !st->b_res_mid || !st->b_x_norm2 || !st->b_cos ||
        !st->b_sin || (M > 1u && !st->b_mask)) {
        lm_moe_release(st);
        return BM_ERR_MEMORY;
    }
    uint16_t *cp16 = (uint16_t *)st->b_cos.contents;
    uint16_t *sp16 = (uint16_t *)st->b_sin.contents;
    for (uint32_t j = 0u; j < hd; j++) {
        double invf = pow((double)ld->rope_theta, -2.0 * (double)j / (double)D);
        for (uint32_t s = 0u; s < M; s++) {
            double ang = (double)(pos + s) * invf;
            cp16[(size_t)s * hd + j] = f32_to_f16((float)cos(ang));
            sp16[(size_t)s * hd + j] = f32_to_f16((float)sin(ang));
        }
    }
    if (M > 1u) {
        uint16_t *mp = (uint16_t *)st->b_mask.contents;
        uint16_t z16 = f32_to_f16(0.0f);
        uint16_t ni16 = f32_to_f16(-INFINITY);
        for (uint32_t r = 0u; r < M; r++) {
            uint32_t lim = pos + r;
            for (uint32_t c = 0u; c < C; c++) {
                mp[(size_t)r * C + c] = (c <= lim) ? z16 : ni16;
            }
        }
        st->td_mask = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_mask
                        shape:@[ @1, @1, @(M), @(C) ]
                     dataType:MPSDataTypeFloat16];
    }
    st->td_h = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_h shape:@[ @(M), @(H) ] dataType:MPSDataTypeFloat16];
    st->td_res_mid = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_res_mid shape:@[ @(M), @(H) ] dataType:MPSDataTypeFloat16];
    st->td_x_norm2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_x_norm2 shape:@[ @(M), @(H) ] dataType:MPSDataTypeFloat16];
    st->td_cos = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_cos shape:@[ @1, @1, @(M), @(hd) ] dataType:MPSDataTypeFloat16];
    st->td_sin = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_sin shape:@[ @1, @1, @(M), @(hd) ] dataType:MPSDataTypeFloat16];

    // Allocate & initialize all L distinct layers for both sides
    const size_t nw_b = (size_t)H * 2u;
    const size_t qkn_b = (size_t)D * 2u;
    const size_t qkv_wb = bm_qgemm_w_bytes(st->n_qkv, H);
    const size_t qkv_sb = bm_qgemm_scales_count(st->n_qkv, H, gs) * 2u;
    const size_t qkv_zb = bm_qgemm_zeros_bytes(st->n_qkv, H, gs);
    const size_t o_wb = bm_qgemm_w_bytes(H, st->q_dim);
    const size_t o_sb = bm_qgemm_scales_count(H, st->q_dim, gs) * 2u;
    const size_t o_zb = bm_qgemm_zeros_bytes(H, st->q_dim, gs);
    const size_t wr_b = (size_t)E * H * 2u;
    const size_t wgu_e = bm_qgemm_w_bytes(Inter, H);
    const size_t sgu_e = bm_qgemm_scales_count(Inter, H, gs) * 2u;
    const size_t zgu_e = bm_qgemm_zeros_bytes(Inter, H, gs);
    const size_t wdn_e = bm_qgemm_w_bytes(H, Inter);
    const size_t sdn_e = bm_qgemm_scales_count(H, Inter, gs) * 2u;
    const size_t zdn_e = bm_qgemm_zeros_bytes(H, Inter, gs);
    const size_t kv_full_b = (size_t)Hkv * C * D * 2u;
    const size_t kv_prev_b = (size_t)Hkv * pos * D * 2u;
    const size_t kv_new_b = (size_t)Hkv * M * D * 2u;

    const float sc_qkv = 0.045f / sqrtf((float)H);
    const float sc_o = 0.045f / sqrtf((float)st->q_dim);
    const float sc_g = 0.045f / sqrtf((float)H);
    const float sc_d = 0.045f / sqrtf((float)Inter);

    bm_moe_layer_w4a16_weights ours_lw[LM_MOE_MAX_LAYERS];
    memset(ours_lw, 0, sizeof ours_lw);

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t l = 0u; l < st->num_layers; l++) {
        lm_layer_ours *lo = &st->lo[l];
        lm_layer_base *lb = &st->lb[l];

        lo->na = new_shared(nw_b);
        lo->nf = new_shared(nw_b);
        if (ld->has_qk_norm) {
            lo->qn = new_shared(qkn_b);
            lo->kn = new_shared(qkn_b);
        }
        lo->qkv_w = new_shared(qkv_wb);
        lo->qkv_s = new_shared(qkv_sb);
        lo->qkv_z = new_shared(qkv_zb);
        lo->o_w = new_shared(o_wb);
        lo->o_s = new_shared(o_sb);
        lo->o_z = new_shared(o_zb);
        lo->w_router = new_shared(wr_b);
        lo->wg = new_shared((size_t)E * wgu_e);
        lo->sg = new_shared((size_t)E * sgu_e);
        lo->zg = new_shared((size_t)E * zgu_e);
        lo->wu = new_shared((size_t)E * wgu_e);
        lo->su = new_shared((size_t)E * sgu_e);
        lo->zu = new_shared((size_t)E * zgu_e);
        lo->wd = new_shared((size_t)E * wdn_e);
        lo->sd = new_shared((size_t)E * sdn_e);
        lo->zd = new_shared((size_t)E * zdn_e);
        lo->k_cache = new_shared(kv_full_b);
        lo->v_cache = new_shared(kv_full_b);

        lb->na = new_shared(nw_b);
        lb->nf = new_shared(nw_b);
        if (ld->has_qk_norm) {
            lb->qn = new_shared(qkn_b);
            lb->kn = new_shared(qkn_b);
        }
        lb->qkv_w = new_shared(qkv_wb);
        lb->qkv_s = new_shared(qkv_sb);
        lb->qkv_z = new_shared(qkv_zb);
        lb->o_w = new_shared(o_wb);
        lb->o_s = new_shared(o_sb);
        lb->o_z = new_shared(o_zb);
        lb->w_router = new_shared(wr_b);
        lb->wr_f32 = malloc((size_t)E * H * sizeof(float));
        if (pos > 0u) {
            lb->k_prev = new_shared(kv_prev_b);
            lb->v_prev = new_shared(kv_prev_b);
        }
        lb->k_new = new_shared(kv_new_b);
        lb->v_new = new_shared(kv_new_b);

        if (!lo->na || !lo->nf || !lo->qkv_w || !lo->o_w || !lo->wg ||
            !lo->wu || !lo->wd || !lo->k_cache || !lo->v_cache || !lb->na ||
            !lb->nf || !lb->qkv_w || !lb->o_w || !lb->w_router || !lb->wr_f32 ||
            !lb->k_new || !lb->v_new ||
            (pos > 0u && (!lb->k_prev || !lb->v_prev))) {
            lm_moe_release(st);
            snprintf(message, message_size, "%s: out of Metal memory",
                     request->name);
            return BM_ERR_MEMORY;
        }

        // Fill ours layer weights
        fill_f16_range(lo->na.contents, H, splitmix64(&seed), 0.85f, 1.15f);
        fill_f16_range(lo->nf.contents, H, splitmix64(&seed), 0.85f, 1.15f);
        if (ld->has_qk_norm) {
            fill_f16_range(lo->qn.contents, D, splitmix64(&seed), 0.85f, 1.15f);
            fill_f16_range(lo->kn.contents, D, splitmix64(&seed), 0.85f, 1.15f);
        }
        fill_w4_block(lo->qkv_w.contents, lo->qkv_s.contents, lo->qkv_z.contents,
                      st->n_qkv, H, gs, sc_qkv, splitmix64(&seed));
        fill_w4_block(lo->o_w.contents, lo->o_s.contents, lo->o_z.contents, H,
                      st->q_dim, gs, sc_o, splitmix64(&seed));
        fill_f16_range(lo->w_router.contents, (size_t)E * H, splitmix64(&seed),
                       -0.06f, 0.06f);
        fill_w4_block(lo->wg.contents, lo->sg.contents, lo->zg.contents,
                      (size_t)E * Inter, H, gs, sc_g, splitmix64(&seed));
        fill_w4_block(lo->wu.contents, lo->su.contents, lo->zu.contents,
                      (size_t)E * Inter, H, gs, sc_g, splitmix64(&seed));
        fill_w4_block(lo->wd.contents, lo->sd.contents, lo->zd.contents,
                      (size_t)E * H, Inter, gs, sc_d, splitmix64(&seed));

        // Seed identical historical KV prefix [0..pos-1]
        if (pos > 0u) {
            fill_f16_range(lo->k_cache.contents, (size_t)Hkv * C * D,
                           splitmix64(&seed), -0.35f, 0.35f);
            fill_f16_range(lo->v_cache.contents, (size_t)Hkv * C * D,
                           splitmix64(&seed), -0.35f, 0.35f);
            const uint16_t *ks = lo->k_cache.contents;
            const uint16_t *vs = lo->v_cache.contents;
            uint16_t *kd = lb->k_prev.contents;
            uint16_t *vd = lb->v_prev.contents;
            for (uint32_t kh = 0u; kh < Hkv; kh++) {
                memcpy(kd + (size_t)kh * pos * D, ks + (size_t)kh * C * D,
                       (size_t)pos * D * 2u);
                memcpy(vd + (size_t)kh * pos * D, vs + (size_t)kh * C * D,
                       (size_t)pos * D * 2u);
            }
        }

        // Copy attention weights to VS_BASE
        memcpy(lb->na.contents, lo->na.contents, nw_b);
        memcpy(lb->nf.contents, lo->nf.contents, nw_b);
        if (ld->has_qk_norm) {
            memcpy(lb->qn.contents, lo->qn.contents, qkn_b);
            memcpy(lb->kn.contents, lo->kn.contents, qkn_b);
        }
        parallel_memcpy(lb->qkv_w.contents, lo->qkv_w.contents, qkv_wb);
        memcpy(lb->qkv_s.contents, lo->qkv_s.contents, qkv_sb);
        memcpy(lb->qkv_z.contents, lo->qkv_z.contents, qkv_zb);
        parallel_memcpy(lb->o_w.contents, lo->o_w.contents, o_wb);
        memcpy(lb->o_s.contents, lo->o_s.contents, o_sb);
        memcpy(lb->o_z.contents, lo->o_z.contents, o_zb);
        memcpy(lb->w_router.contents, lo->w_router.contents, wr_b);
        const uint16_t *wr16 = lb->w_router.contents;
        for (size_t i = 0u; i < (size_t)E * H; i++) {
            lb->wr_f32[i] = f16_to_f32(wr16[i]);
        }

        // Pre-build attention TensorData
        lb->td_na = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->na shape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16];
        lb->td_nf = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->nf shape:@[ @1, @(H) ] dataType:MPSDataTypeFloat16];
        if (ld->has_qk_norm) {
            lb->td_qn = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->qn shape:@[ @1, @1, @1, @(D) ] dataType:MPSDataTypeFloat16];
            lb->td_kn = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->kn shape:@[ @1, @1, @1, @(D) ] dataType:MPSDataTypeFloat16];
        }
        lb->td_qkv_w = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->qkv_w shape:@[ @(st->n_qkv), @(H) ] dataType:MPSDataTypeUInt4];
        lb->td_qkv_s = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->qkv_s shape:@[ @(st->n_qkv), @(ng_h) ] dataType:MPSDataTypeFloat16];
        lb->td_qkv_z = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->qkv_z shape:@[ @(st->n_qkv), @(ng_h) ] dataType:MPSDataTypeUInt4];
        lb->td_o_w = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->o_w shape:@[ @(H), @(st->q_dim) ] dataType:MPSDataTypeUInt4];
        lb->td_o_s = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->o_s shape:@[ @(H), @(ng_q) ] dataType:MPSDataTypeFloat16];
        lb->td_o_z = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->o_z shape:@[ @(H), @(ng_q) ] dataType:MPSDataTypeUInt4];
        if (pos > 0u) {
            lb->td_k_prev = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->k_prev shape:@[ @1, @(Hkv), @(pos), @(D) ] dataType:MPSDataTypeFloat16];
            lb->td_v_prev = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->v_prev shape:@[ @1, @(Hkv), @(pos), @(D) ] dataType:MPSDataTypeFloat16];
        }
        lb->td_k_new = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->k_new shape:@[ @1, @(Hkv), @(M), @(D) ] dataType:MPSDataTypeFloat16];
        lb->td_v_new = [[MPSGraphTensorData alloc] initWithMTLBuffer:lb->v_new shape:@[ @1, @(Hkv), @(M), @(D) ] dataType:MPSDataTypeFloat16];

        // Allocate per-expert zero-offset buffers for VS_BASE & copy in parallel
        lb->bwg = [NSMutableArray arrayWithCapacity:E];
        lb->bsg = [NSMutableArray arrayWithCapacity:E];
        lb->bzg = [NSMutableArray arrayWithCapacity:E];
        lb->bwu = [NSMutableArray arrayWithCapacity:E];
        lb->bsu = [NSMutableArray arrayWithCapacity:E];
        lb->bzu = [NSMutableArray arrayWithCapacity:E];
        lb->bwd = [NSMutableArray arrayWithCapacity:E];
        lb->bsd = [NSMutableArray arrayWithCapacity:E];
        lb->bzd = [NSMutableArray arrayWithCapacity:E];
        lb->td_wg = [NSMutableArray arrayWithCapacity:E];
        lb->td_sg = [NSMutableArray arrayWithCapacity:E];
        lb->td_zg = [NSMutableArray arrayWithCapacity:E];
        lb->td_wu = [NSMutableArray arrayWithCapacity:E];
        lb->td_su = [NSMutableArray arrayWithCapacity:E];
        lb->td_zu = [NSMutableArray arrayWithCapacity:E];
        lb->td_wd = [NSMutableArray arrayWithCapacity:E];
        lb->td_sd = [NSMutableArray arrayWithCapacity:E];
        lb->td_zd = [NSMutableArray arrayWithCapacity:E];

        for (uint32_t e = 0u; e < E; e++) {
            id<MTLBuffer> wg = new_shared(wgu_e), sg = new_shared(sgu_e), zg = new_shared(zgu_e);
            id<MTLBuffer> wu = new_shared(wgu_e), su = new_shared(sgu_e), zu = new_shared(zgu_e);
            id<MTLBuffer> wd = new_shared(wdn_e), sd = new_shared(sdn_e), zd = new_shared(zdn_e);
            if (!wg || !sg || !zg || !wu || !su || !zu || !wd || !sd || !zd) {
                lm_moe_release(st);
                snprintf(message, message_size, "%s: out of expert memory",
                         request->name);
                return BM_ERR_MEMORY;
            }
            [lb->bwg addObject:wg]; [lb->bsg addObject:sg]; [lb->bzg addObject:zg];
            [lb->bwu addObject:wu]; [lb->bsu addObject:su]; [lb->bzu addObject:zu];
            [lb->bwd addObject:wd]; [lb->bsd addObject:sd]; [lb->bzd addObject:zd];
            [lb->td_wg addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:wg shape:@[ @(Inter), @(H) ] dataType:MPSDataTypeUInt4]];
            [lb->td_sg addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:sg shape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16]];
            [lb->td_zg addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:zg shape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4]];
            [lb->td_wu addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:wu shape:@[ @(Inter), @(H) ] dataType:MPSDataTypeUInt4]];
            [lb->td_su addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:su shape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeFloat16]];
            [lb->td_zu addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:zu shape:@[ @(Inter), @(ng_h) ] dataType:MPSDataTypeUInt4]];
            [lb->td_wd addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:wd shape:@[ @(H), @(Inter) ] dataType:MPSDataTypeUInt4]];
            [lb->td_sd addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:sd shape:@[ @(H), @(ng_i) ] dataType:MPSDataTypeFloat16]];
            [lb->td_zd addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:zd shape:@[ @(H), @(ng_i) ] dataType:MPSDataTypeUInt4]];
        }
        const uint8_t *owg = lo->wg.contents, *osg = lo->sg.contents, *ozg = lo->zg.contents;
        const uint8_t *owu = lo->wu.contents, *osu = lo->su.contents, *ozu = lo->zu.contents;
        const uint8_t *owd = lo->wd.contents, *osd = lo->sd.contents, *ozd = lo->zd.contents;
        dispatch_apply(E, dq, ^(size_t ei) {
          memcpy(lb->bwg[ei].contents, owg + ei * wgu_e, wgu_e);
          memcpy(lb->bsg[ei].contents, osg + ei * sgu_e, sgu_e);
          memcpy(lb->bzg[ei].contents, ozg + ei * zgu_e, zgu_e);
          memcpy(lb->bwu[ei].contents, owu + ei * wgu_e, wgu_e);
          memcpy(lb->bsu[ei].contents, osu + ei * sgu_e, sgu_e);
          memcpy(lb->bzu[ei].contents, ozu + ei * zgu_e, zgu_e);
          memcpy(lb->bwd[ei].contents, owd + ei * wdn_e, wdn_e);
          memcpy(lb->bsd[ei].contents, osd + ei * sdn_e, sdn_e);
          memcpy(lb->bzd[ei].contents, ozd + ei * zdn_e, zdn_e);
        });

        // Also populate monolithic base copy for Mixtral full-E candidate
        if (st->race_full && l == 0u) {
            st->full_wg = new_shared((size_t)E * wgu_e);
            st->full_sg = new_shared((size_t)E * sgu_e);
            st->full_zg = new_shared((size_t)E * zgu_e);
            st->full_wu = new_shared((size_t)E * wgu_e);
            st->full_su = new_shared((size_t)E * sgu_e);
            st->full_zu = new_shared((size_t)E * zgu_e);
            st->full_wd = new_shared((size_t)E * wdn_e);
            st->full_sd = new_shared((size_t)E * sdn_e);
            st->full_zd = new_shared((size_t)E * zdn_e);
            if (st->full_wg && st->full_wu && st->full_wd) {
                parallel_memcpy(st->full_wg.contents, lo->wg.contents, (size_t)E * wgu_e);
                parallel_memcpy(st->full_sg.contents, lo->sg.contents, (size_t)E * sgu_e);
                parallel_memcpy(st->full_zg.contents, lo->zg.contents, (size_t)E * zgu_e);
                parallel_memcpy(st->full_wu.contents, lo->wu.contents, (size_t)E * wgu_e);
                parallel_memcpy(st->full_su.contents, lo->su.contents, (size_t)E * sgu_e);
                parallel_memcpy(st->full_zu.contents, lo->zu.contents, (size_t)E * zgu_e);
                parallel_memcpy(st->full_wd.contents, lo->wd.contents, (size_t)E * wdn_e);
                parallel_memcpy(st->full_sd.contents, lo->sd.contents, (size_t)E * sdn_e);
                parallel_memcpy(st->full_zd.contents, lo->zd.contents, (size_t)E * zdn_e);
            } else {
                st->race_full = 0;
            }
        }

        ours_lw[l] = (bm_moe_layer_w4a16_weights){
            .norm_attn_w = (__bridge void *)lo->na,
            .norm_ffn_w = (__bridge void *)lo->nf,
            .q_norm_w = (__bridge void *)lo->qn,
            .k_norm_w = (__bridge void *)lo->kn,
            .qkv_w = (__bridge void *)lo->qkv_w,
            .qkv_s = (__bridge void *)lo->qkv_s,
            .qkv_z = (__bridge void *)lo->qkv_z,
            .o_w = (__bridge void *)lo->o_w,
            .o_s = (__bridge void *)lo->o_s,
            .o_z = (__bridge void *)lo->o_z,
            .moe =
                {
                    .w_router = (__bridge void *)lo->w_router,
                    .w_gate = (__bridge void *)lo->wg,
                    .s_gate = (__bridge void *)lo->sg,
                    .z_gate = (__bridge void *)lo->zg,
                    .w_up = (__bridge void *)lo->wu,
                    .s_up = (__bridge void *)lo->su,
                    .z_up = (__bridge void *)lo->zu,
                    .w_down = (__bridge void *)lo->wd,
                    .s_down = (__bridge void *)lo->sd,
                    .z_down = (__bridge void *)lo->zd,
                },
        };
        st->ours_k_arr[l] = (__bridge void *)lo->k_cache;
        st->ours_v_arr[l] = (__bridge void *)lo->v_cache;
    }

    // Router & per-expert scratch for Apple active-expert baseline
    st->r_x_f32 = malloc((size_t)M * H * sizeof(float));
    st->r_logits = malloc((size_t)M * E * sizeof(float));
    st->r_ids = malloc((size_t)M * K * sizeof(uint32_t));
    st->r_ws = malloc((size_t)M * K * sizeof(float));
    st->r_stok = malloc((size_t)M * K * sizeof(uint32_t));
    st->r_inv = malloc((size_t)M * K * sizeof(uint32_t));
    st->ex_in = [NSMutableArray arrayWithCapacity:E];
    st->ex_out = [NSMutableArray arrayWithCapacity:E];
    for (uint32_t e = 0u; e < E; e++) {
        [st->ex_in addObject:(id)[NSNull null]];
        [st->ex_out addObject:(id)[NSNull null]];
        st->ex_cap[e] = 0u;
    }
    if (!st->r_x_f32 || !st->r_logits || !st->r_ids || !st->r_ws ||
        !st->r_stok || !st->r_inv) {
        lm_moe_release(st);
        return BM_ERR_MEMORY;
    }

    // Compute exact pure-double reference
    lm_ref_out ref;
    status = compute_ref_f64(st, &ref);
    if (status != BM_OK) {
        lm_moe_release(st);
        snprintf(message, message_size, "%s: reference failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    // Create and prepare ours engine
    if (!is_llm) {
        status = bm_moe_layer_w4a16_create(
            (__bridge void *)lm_dev, (__bridge void *)lm_queue, &st->layer_desc,
            &ours_lw[0], &st->ours_layer, message, message_size);
        if (status == BM_OK) {
            status = bm_moe_layer_w4a16_prepare(st->ours_layer, M, pos,
                                                BM_LLM_MOE_AUTO, message,
                                                message_size);
        }
    } else {
        bm_llm_moe_w4a16_weights mw = {
            .embed_w = (__bridge void *)st->embed_w[VS_OURS],
            .embed_s = (__bridge void *)st->embed_s[VS_OURS],
            .embed_z = (__bridge void *)st->embed_z[VS_OURS],
            .layers = ours_lw,
            .norm_final_w = (__bridge void *)st->norm_final[VS_OURS],
            .lm_head_w = (__bridge void *)st->embed_w[VS_OURS],
            .lm_head_s = (__bridge void *)st->embed_s[VS_OURS],
            .lm_head_z = (__bridge void *)st->embed_z[VS_OURS],
        };
        status = bm_llm_moe_w4a16_create(
            (__bridge void *)lm_dev, (__bridge void *)lm_queue, &st->llm_desc,
            &mw, &st->ours_llm, message, message_size);
        if (status == BM_OK) {
            status = bm_llm_moe_w4a16_prepare(st->ours_llm, M, pos,
                                              BM_LLM_MOE_AUTO, message,
                                              message_size);
        }
    }
    if (status != BM_OK) {
        free(ref.vals);
        lm_moe_release(st);
        return status;
    }

    // Build and race Apple MPSGraph candidates
    build_apple_graphs(st);

    double cand_ns[LM_BASE_COUNT];
    int cand_valid[LM_BASE_COUNT] = {0};
    for (int ci = 0; ci < LM_BASE_COUNT; ci++) cand_ns[ci] = INFINITY;
    int n_cands = st->race_full ? LM_BASE_COUNT : 3;

    for (int ci = 0; ci < n_cands; ci++) {
        if (ci == LM_BASE_ACT_EX &&
            (st->attn_exec == nil || st->moe_exec == nil ||
             (is_llm && (st->emb_exec == nil || st->head_exec == nil)))) {
            continue;
        }
        if (ci == LM_BASE_FULL_EX && st->full_exec == nil) continue;
        if (run_base_once(st, (lm_moe_base_id)ci, 0) != BM_OK) continue;
        int cpass = 0;
        char ctxt[sizeof pair->check[0]];
        check_side(st, &ref, VS_BASE, &cpass, ctxt, sizeof ctxt);
        if (cpass) {
            double med = INFINITY;
            if (trial_base(st, (lm_moe_base_id)ci, 0, &med) == BM_OK) {
                cand_ns[ci] = med;
                cand_valid[ci] = 1;
            }
        }
    }

    int best = -1;
    double best_ns = INFINITY;
    for (int ci = 0; ci < n_cands; ci++) {
        if (cand_valid[ci] && cand_ns[ci] < best_ns) {
            best_ns = cand_ns[ci];
            best = ci;
        }
    }
    if (best < 0) {
        free(ref.vals);
        lm_moe_release(st);
        snprintf(message, message_size,
                 "%s: no Apple MPSGraph candidate passed accuracy check",
                 request->name);
        return BM_ERR_GPU;
    }
    st->base_id = (lm_moe_base_id)best;
    if (st->base_id != LM_BASE_FULL_EX) {
        st->full_exec = nil;
        st->full_g = nil;
        st->full_in = nil;
        st->full_out = nil;
        st->full_wg = nil;
        st->full_sg = nil;
        st->full_zg = nil;
        st->full_wu = nil;
        st->full_su = nil;
        st->full_zu = nil;
        st->full_wd = nil;
        st->full_sd = nil;
        st->full_zd = nil;
    }

    // Symmetric MTLSharedEvent spin-wait trial on the winning Apple candidate
    double ev_ns = INFINITY;
    status = trial_base(st, st->base_id, 1, &ev_ns);
    if (status != BM_OK) {
        free(ref.vals);
        lm_moe_release(st);
        snprintf(message, message_size, "%s: event trial failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }
    long long best_r = llround(best_ns * 10.0);
    long long ev_r = llround(ev_ns * 10.0);
    st->base_use_event = (ev_r < best_r) ? 1 : 0;

    // Clean verification runs on both sides
    status = run_ours_once(st);
    if (status == BM_OK) {
        status = run_base_once(st, st->base_id, st->base_use_event);
    }
    if (status != BM_OK) {
        free(ref.vals);
        lm_moe_release(st);
        snprintf(message, message_size, "%s: verification failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    if (st->corrupt == VS_OURS) {
        uint16_t *p = is_llm ? (uint16_t *)st->logits[VS_OURS].contents
                             : (uint16_t *)st->out[VS_OURS].contents;
        p[0] = 0x7e00u;
    } else if (st->corrupt == VS_BASE) {
        uint16_t *p = is_llm ? (uint16_t *)st->logits[VS_BASE].contents
                             : (uint16_t *)st->out[VS_BASE].contents;
        p[0] = 0x7e00u;
    }

    check_side(st, &ref, VS_OURS, &pair->check_pass[VS_OURS],
               pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    check_side(st, &ref, VS_BASE, &pair->check_pass[VS_BASE],
               pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

    const uint32_t act_e_tot = ref.total_active_experts;
    free(ref.vals);

    // Format trials & base_call (staying strictly inside 192-byte trials buf)
    pair->trials[0] = '\0';
    size_t pstr = 0u;
    int first = 1;
    for (int ci = 0; ci < n_cands; ci++) {
        if (!cand_valid[ci]) continue;
        int nw = snprintf(pair->trials + pstr, sizeof pair->trials - pstr,
                          "%s%s=%.1f", first ? "" : " ", lm_base_names[ci],
                          cand_ns[ci]);
        first = 0;
        if (nw < 0 || (size_t)nw >= sizeof pair->trials - pstr) break;
        pstr += (size_t)nw;
    }
    if (pstr < sizeof pair->trials) {
        snprintf(pair->trials + pstr, sizeof pair->trials - pstr, " %s.ev=%.1f",
                 lm_base_names[best], ev_ns);
    }
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             lm_base_names[best], st->base_use_event ? ".ev" : "");

    // Ideal active DRAM bytes & active FLOPs
    const double attn_w_bytes =
        (double)(qkv_wb + qkv_sb + qkv_zb + o_wb + o_sb + o_zb + 2u * nw_b +
                 (ld->has_qk_norm ? 2u * qkn_b : 0u));
    const double per_e_bytes =
        (double)(2u * (wgu_e + sgu_e + zgu_e) + (wdn_e + sdn_e + zdn_e));
    const double kv_read_bytes = (double)(2u * kv_full_b);
    double total_bytes =
        (double)st->num_layers * (attn_w_bytes + (double)wr_b + kv_read_bytes) +
        (double)act_e_tot * per_e_bytes;
    double per_layer_flops =
        2.0 * (double)M * (double)st->n_qkv * (double)H +
        4.0 * (double)ld->heads_q * (double)M * (double)C * (double)D +
        2.0 * (double)M * (double)H * (double)st->q_dim +
        2.0 * (double)M * (double)E * (double)H +
        6.0 * (double)M * (double)K * (double)Inter * (double)H;
    double total_flops = (double)st->num_layers * per_layer_flops;
    if (is_llm) {
        total_bytes += (double)(bm_qgemm_w_bytes(Q3_V, H) +
                                bm_qgemm_scales_count(Q3_V, H, gs) * 2u +
                                bm_qgemm_zeros_bytes(Q3_V, H, gs) + nw_b +
                                (size_t)Q3_V * 2u);
        total_flops += 2.0 * (double)Q3_V * (double)H;
    }

    pair->bytes = total_bytes;
    pair->flops = total_flops;
    pair->calls = 1u;
    pair->state = st;
    pair->sample = lm_moe_sample;
    pair->release = lm_moe_release;
    return BM_OK;
}

bm_status vs_llm_moe_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    @autoreleasepool {
        return vs_llm_moe_prepare_inner(request, pair, message, message_size);
    }
}
