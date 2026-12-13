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

#include <baremetal/spec_decode.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

// Authentic 4:1 Target-to-Draft speculative pair:
// - Draft:  4-layer Llama-3.2 1B-width (H=2048, I=8192,  Hq=32, Hkv=8, D=64)
// - Target: 8-layer Llama-3.1 8B-width (H=4096, I=14336, Hq=32, Hkv=8, D=128)
// Both share V=128256 tied affine W4A16 embed/LM head (gs=64).
#define SPEC_VOCAB 128256u
#define SPEC_GS 64u
#define SPEC_EPS 1e-5f
#define SPEC_THETA 500000.0f

#define SPEC_D_LAYERS 4u
#define SPEC_D_H 2048u
#define SPEC_D_INTER 8192u
#define SPEC_D_HQ 32u
#define SPEC_D_HKV 8u
#define SPEC_D_D 64u

#define SPEC_T_LAYERS 8u
#define SPEC_T_H 4096u
#define SPEC_T_INTER 14336u
#define SPEC_T_HQ 32u
#define SPEC_T_HKV 8u
#define SPEC_T_D 128u

#define SPEC_PAGED_BS 16u
#define SPEC_TRIAL_SAMPLES 5
#define SPEC_TRIAL_WARM_NS 15000000ull
#define SPEC_SPIN_TIMEOUT_NS 20000000000ull
#define SPEC_LOGIT_ATOL 2.5e-2
#define SPEC_LOGIT_RTOL 2.5e-2

typedef enum spec_base_id {
    SPEC_BASE_L1 = 0,
    SPEC_BASE_L0 = 1,
    SPEC_BASE_EX = 2,
    SPEC_BASE_COUNT = 3,
} spec_base_id;

static id<MTLDevice> sp_device;
static id<MTLCommandQueue> sp_queue;
static id<MTLSharedEvent> sp_event;
static uint64_t sp_signals;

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

static const char *base_cand_name(int is_paged, spec_base_id id)
{
    if (is_paged) {
        switch (id) {
        case SPEC_BASE_L1:
            return "mps.spec.q4.l1";
        case SPEC_BASE_L0:
            return "mps.spec.q4.l0";
        case SPEC_BASE_EX:
            return "mps.spec.q4.ex";
        default:
            return "?";
        }
    }
    switch (id) {
    case SPEC_BASE_L1:
        return "mps.spec.l1";
    case SPEC_BASE_L0:
        return "mps.spec.l0";
    case SPEC_BASE_EX:
        return "mps.spec.ex";
    default:
        return "?";
    }
}

static bm_status open_metal(char *message, size_t message_size)
{
    if (sp_device != nil) {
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
    sp_device = dev;
    sp_queue = q;
    sp_event = ev;
    return BM_OK;
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [sp_device newBufferWithLength:bytes > 0u ? bytes : 16u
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

typedef struct spec_layer_bufs {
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
    // Strided FP16 KV (for decode) OR Paged Q4 KV pool (for paged)
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
    id<MTLBuffer> k_scales;
    id<MTLBuffer> v_scales;
    id<MTLBuffer> k_zeros;
    id<MTLBuffer> v_zeros;
    // Contiguous history snapshot for strided MPSGraph [1, Hkv, pos, D]
    id<MTLBuffer> k_hist;
    id<MTLBuffer> v_hist;
} spec_layer_bufs;

typedef struct spec_model_bufs {
    id<MTLBuffer> embed_w;
    id<MTLBuffer> embed_s;
    id<MTLBuffer> embed_z;
    id<MTLBuffer> norm_final;
    spec_layer_bufs layers[SPEC_T_LAYERS];
} spec_model_bufs;

typedef struct spec_vs_state {
    int is_paged;
    uint32_t gamma;
    uint32_t seq_kv;
    uint32_t pos;
    uint32_t cur_token;
    int corrupt;

    bm_spec_decode_w4a16_desc desc;
    bm_transformer_w4a16_paged_kv_desc d_pdesc;
    bm_transformer_w4a16_paged_kv_desc t_pdesc;
    bm_sdpa_paged_plan d_plan;
    bm_sdpa_paged_plan t_plan;
    uint32_t *block_table;
    uint32_t mbps;
    uint32_t num_blocks;

    spec_base_id base_id;
    int base_use_event;
    int ours_use_wait;
    double base_gpu_ns;
    double ours_gpu_ns;

    // Independent model weights & KV caches per side (0 = BASE, 1 = OURS)
    spec_model_bufs draft[2];
    spec_model_bufs target[2];
    id<MTLBuffer> logits[2];

    // Step outputs captured for verification
    uint32_t emitted[2][BM_SPEC_MAX_GAMMA + 1u];
    uint32_t n_accepted[2];
    uint32_t n_emitted[2];

    // Ours engine & bindings
    bm_spec_decode_w4a16 *spec;
    bm_transformer_w4a16_weights d_lw[SPEC_D_LAYERS];
    bm_transformer_w4a16_weights t_lw[SPEC_T_LAYERS];
    bm_llm_w4a16_weights d_w;
    bm_llm_w4a16_weights t_w;
    void *d_kc[SPEC_D_LAYERS], *d_vc[SPEC_D_LAYERS];
    void *d_ks[SPEC_D_LAYERS], *d_vs[SPEC_D_LAYERS];
    void *d_kz[SPEC_D_LAYERS], *d_vz[SPEC_D_LAYERS];
    void *t_kc[SPEC_T_LAYERS], *t_vc[SPEC_T_LAYERS];
    void *t_ks[SPEC_T_LAYERS], *t_vs[SPEC_T_LAYERS];
    void *t_kz[SPEC_T_LAYERS], *t_vz[SPEC_T_LAYERS];
    bm_llm_w4a16_kv_cache d_kv;
    bm_llm_w4a16_kv_cache t_kv;
    id<MTLBuffer> ours_d_bt;
    id<MTLBuffer> ours_t_bt;
    id<MTLBuffer> ours_d_sl;
    id<MTLBuffer> ours_t_sl;
    bm_llm_w4a16_paged_kv_cache d_pkv;
    bm_llm_w4a16_paged_kv_cache t_pkv;

    // Apple MPSGraph auxiliary buffers & compiled executable
    id<MTLBuffer> base_cur_tok_i32;
    id<MTLBuffer> base_bt_i32;
    id<MTLBuffer> base_d_cos[BM_SPEC_MAX_GAMMA];
    id<MTLBuffer> base_d_sin[BM_SPEC_MAX_GAMMA];
    id<MTLBuffer> base_t_cos;
    id<MTLBuffer> base_t_sin;
    id<MTLBuffer> base_t_mask;
    id<MTLBuffer> base_t_argmax;
    id<MTLBuffer> base_d_toks_out;

    MPSGraph *graph;
    NSDictionary *feeds;
    NSDictionary *ftypes;
    NSDictionary *results;
    NSArray<MPSGraphTensor *> *targets;
    MPSGraphExecutionDescriptor *exec_l0;
    MPSGraphExecutable *exec;
    NSArray<MPSGraphTensorData *> *exec_in;
    NSArray<MPSGraphTensorData *> *exec_out;
} spec_vs_state;

static void clear_model_bufs(spec_model_bufs *m, uint32_t layers)
{
    m->embed_w = nil;
    m->embed_s = nil;
    m->embed_z = nil;
    m->norm_final = nil;
    for (uint32_t l = 0u; l < layers; l++) {
        spec_layer_bufs *lb = &m->layers[l];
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
        lb->k_hist = nil;
        lb->v_hist = nil;
    }
}

static void spec_release(void *ctx)
{
    spec_vs_state *st = ctx;
    if (st == NULL) {
        return;
    }
    bm_spec_decode_w4a16_free(st->spec);
    free(st->block_table);
    for (int side = 0; side < 2; side++) {
        clear_model_bufs(&st->draft[side], SPEC_D_LAYERS);
        clear_model_bufs(&st->target[side], SPEC_T_LAYERS);
        st->logits[side] = nil;
    }
    st->ours_d_bt = nil;
    st->ours_t_bt = nil;
    st->ours_d_sl = nil;
    st->ours_t_sl = nil;
    st->base_cur_tok_i32 = nil;
    st->base_bt_i32 = nil;
    for (uint32_t g = 0u; g < BM_SPEC_MAX_GAMMA; g++) {
        st->base_d_cos[g] = nil;
        st->base_d_sin[g] = nil;
    }
    st->base_t_cos = nil;
    st->base_t_sin = nil;
    st->base_t_mask = nil;
    st->base_t_argmax = nil;
    st->base_d_toks_out = nil;
    st->graph = nil;
    st->feeds = nil;
    st->ftypes = nil;
    st->results = nil;
    st->targets = nil;
    st->exec_l0 = nil;
    st->exec = nil;
    st->exec_in = nil;
    st->exec_out = nil;
    free(st);
}

static bm_status wait_event_spin(id<MTLCommandBuffer> cb, uint64_t val)
{
    uint64_t deadline = bm_cpu_now_ns() + SPEC_SPIN_TIMEOUT_NS;
    while (sp_event.signaledValue < val) {
        if (bm_cpu_now_ns() > deadline) {
            [sp_event waitUntilSignaledValue:val timeoutMS:5000];
            if (sp_event.signaledValue < val) {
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

static void extract_base_greedy(spec_vs_state *st)
{
    const int32_t *dt = (const int32_t *)st->base_d_toks_out.contents;
    const int32_t *ta = (const int32_t *)st->base_t_argmax.contents;
    uint32_t k = 0u;
    for (; k < st->gamma; k++) {
        uint32_t d = (uint32_t)dt[k];
        uint32_t t = (uint32_t)ta[k];
        if (t == d) {
            st->emitted[VS_BASE][k] = d;
        } else {
            st->emitted[VS_BASE][k] = t;
            st->n_accepted[VS_BASE] = k;
            st->n_emitted[VS_BASE] = k + 1u;
            return;
        }
    }
    st->emitted[VS_BASE][st->gamma] = (uint32_t)ta[st->gamma];
    st->n_accepted[VS_BASE] = st->gamma;
    st->n_emitted[VS_BASE] = st->gamma + 1u;
}

static bm_status run_base_once(spec_vs_state *st, spec_base_id cand,
                               int use_event, double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [sp_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *cb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        if (cand == SPEC_BASE_EX) {
            if (st->exec == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->exec encodeToCommandBuffer:cb
                                inputsArray:st->exec_in
                               resultsArray:st->exec_out
                        executionDescriptor:nil];
        } else {
            int is_l0 = (cand == SPEC_BASE_L0);
            [st->graph encodeToCommandBuffer:cb
                                       feeds:st->feeds
                            targetOperations:nil
                           resultsDictionary:st->results
                         executionDescriptor:is_l0 ? st->exec_l0 : nil];
        }

        if (use_event && gpu_ns_out == NULL) {
            uint64_t val = ++sp_signals;
            [cb encodeSignalEvent:sp_event value:val];
            [cb commit];
            bm_status err = wait_event_spin(cb, val);
            if (err == BM_OK) {
                extract_base_greedy(st);
            }
            return err;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
        extract_base_greedy(st);
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = combine_gpu_span(raw, cb);
        }
        return BM_OK;
    }
}

static bm_status run_ours_once(spec_vs_state *st, int force_wait,
                               double *gpu_ns_out)
{
    double dummy = 0.0;
    double *gptr =
        gpu_ns_out != NULL ? gpu_ns_out : (force_wait ? &dummy : NULL);
    bm_spec_decode_w4a16_step_state ss = {
        .pos = st->pos,
        .cur_token = st->cur_token,
        .draft_sync_token = 0u,
        .draft_needs_sync = 0,
        .cur_gamma = st->gamma,
    };
    if (st->is_paged) {
        return bm_spec_decode_w4a16_paged_step(
            st->spec, &st->d_w, &st->d_pkv, &st->d_pdesc, &st->t_w, &st->t_pkv,
            &st->t_pdesc, &ss, NULL, NULL,
            (__bridge void *)st->logits[VS_OURS], st->emitted[VS_OURS],
            &st->n_accepted[VS_OURS], &st->n_emitted[VS_OURS], gptr);
    }
    return bm_spec_decode_w4a16_step(
        st->spec, &st->d_w, &st->d_kv, &st->t_w, &st->t_kv, &ss, NULL, NULL,
        (__bridge void *)st->logits[VS_OURS], st->emitted[VS_OURS],
        &st->n_accepted[VS_OURS], &st->n_emitted[VS_OURS], gptr);
}

static bm_status spec_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    spec_vs_state *st = ctx;
    @autoreleasepool {
        uint64_t begin = bm_cpu_now_ns();
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status status =
                (side == VS_OURS)
                    ? run_ours_once(st, st->ours_use_wait, NULL)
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
// Parallel Double-Precision CPU Reference (Draft + Target Speculative Step)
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

static void w4_matmul_f64_fast(const double *a, uint32_t m, uint32_t n,
                               uint32_t k, uint32_t gs, const uint8_t *w,
                               const uint16_t *sc, const uint8_t *z, double *c,
                               double *wbuf, uint32_t chunk)
{
    for (uint32_t r = 0u; r < n; r += chunk) {
        uint32_t rc = (r + chunk <= n) ? chunk : (n - r);
        dequant_rows_f64_par(w, sc, z, r, rc, k, gs, wbuf);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)rc,
                    (int)k, 1.0, a, (int)k, wbuf, (int)k, 0.0, c + r, (int)n);
    }
}

static inline double dequant_q4_kv_elem(const uint8_t *raw,
                                        const uint16_t *scales,
                                        const uint8_t *zeros, size_t slot,
                                        uint32_t c, uint32_t D, uint32_t gs,
                                        uint32_t ng)
{
    uint32_t g = c / gs;
    size_t gi = slot * ng + g;
    _Float16 s16;
    memcpy(&s16, &scales[gi], 2);
    int zp =
        (gi & 1u) ? ((zeros[gi >> 1] >> 4) & 0xFu) : (zeros[gi >> 1] & 0xFu);
    uint8_t byte = raw[slot * (D / 2u) + (c >> 1)];
    int q = (c & 1u) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
    return (double)(s16 * (_Float16)(q - zp));
}

static void load_history_kv_f64(const spec_vs_state *st,
                                const spec_layer_bufs *lb, uint32_t Hkv,
                                uint32_t D, uint32_t max_seq, double *k_out,
                                double *v_out)
{
    const uint32_t pos = st->pos;
    if (!st->is_paged) {
        const uint16_t *ki = lb->k_cache.contents;
        const uint16_t *vi = lb->v_cache.contents;
        for (uint32_t h = 0u; h < Hkv; h++) {
            for (uint32_t t = 0u; t < pos; t++) {
                size_t si = ((size_t)h * max_seq + t) * D;
                size_t di = ((size_t)h * st->seq_kv + t) * D;
                for (uint32_t c = 0u; c < D; c++) {
                    k_out[di + c] = (double)f16_to_f32(ki[si + c]);
                    v_out[di + c] = (double)f16_to_f32(vi[si + c]);
                }
            }
        }
        return;
    }
    const uint32_t BS = SPEC_PAGED_BS;
    const uint32_t ng = D / SPEC_GS;
    const uint8_t *kr = lb->k_cache.contents;
    const uint8_t *vr = lb->v_cache.contents;
    const uint16_t *ks = lb->k_scales.contents;
    const uint16_t *vs = lb->v_scales.contents;
    const uint8_t *kz = lb->k_zeros.contents;
    const uint8_t *vz = lb->v_zeros.contents;
    for (uint32_t h = 0u; h < Hkv; h++) {
        for (uint32_t t = 0u; t < pos; t++) {
            uint32_t pb = st->block_table[t / BS];
            uint32_t off = t % BS;
            size_t slot = ((size_t)pb * Hkv + h) * BS + off;
            size_t di = ((size_t)h * st->seq_kv + t) * D;
            for (uint32_t c = 0u; c < D; c++) {
                k_out[di + c] = dequant_q4_kv_elem(kr, ks, kz, slot, c, D,
                                                   SPEC_GS, ng);
                v_out[di + c] = dequant_q4_kv_elem(vr, vs, vz, slot, c, D,
                                                   SPEC_GS, ng);
            }
        }
    }
}

static void ref_embed_tokens_f64(const spec_model_bufs *mb, uint32_t H,
                                 const uint32_t *tokens, uint32_t M,
                                 double *out)
{
    const uint32_t ng = H / SPEC_GS;
    const uint8_t *ew = mb->embed_w.contents;
    const uint16_t *es = mb->embed_s.contents;
    const uint8_t *ez = mb->embed_z.contents;
    for (uint32_t s = 0u; s < M; s++) {
        uint32_t tok = tokens[s];
        const uint8_t *wr = ew + (size_t)tok * (H / 2u);
        const uint16_t *sr = es + (size_t)tok * ng;
        double *dst = out + (size_t)s * H;
        for (uint32_t g = 0u; g < ng; g++) {
            _Float16 s16;
            memcpy(&s16, &sr[g], 2);
            size_t zi = (size_t)tok * ng + g;
            int zp =
                (zi & 1u) ? ((ez[zi >> 1] >> 4) & 0xFu) : (ez[zi >> 1] & 0xFu);
            uint32_t k0 = g * SPEC_GS;
            for (uint32_t j = 0u; j < SPEC_GS; j += 2u) {
                uint8_t b = wr[(k0 + j) >> 1];
                dst[k0 + j] = (double)(s16 * (_Float16)((int)(b & 0xFu) - zp));
                dst[k0 + j + 1u] =
                    (double)(s16 * (_Float16)((int)((b >> 4) & 0xFu) - zp));
            }
        }
    }
}

static void ref_model_pass_f64(const spec_vs_state *st,
                               const spec_model_bufs *mb, uint32_t num_layers,
                               uint32_t H, uint32_t inter, uint32_t Hq,
                               uint32_t Hkv, uint32_t D, double **k_hist_layers,
                               double **v_hist_layers, const uint32_t *tokens,
                               uint32_t M, uint32_t pos_off,
                               double *logits_out)
{
    const uint32_t C = st->seq_kv;
    const uint32_t hd = D / 2u;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const uint32_t kv_dim = Hkv * D;
    const uint32_t g_ratio = Hq / Hkv;
    const uint32_t chunk = 1024u;
    const double sc_att = 1.0 / sqrt((double)D);

    double *h_cur = malloc((size_t)M * H * sizeof(double));
    double *h_nxt = malloc((size_t)M * H * sizeof(double));
    double *h1 = malloc((size_t)M * H * sizeof(double));
    double *qkv = malloc((size_t)M * n_qkv * sizeof(double));
    double *q_rot = malloc((size_t)Hq * M * D * sizeof(double));
    double *attn = malloc((size_t)M * H * sizeof(double));
    double *o_out = malloc((size_t)M * H * sizeof(double));
    double *res_mid = malloc((size_t)M * H * sizeof(double));
    double *gu = malloc((size_t)M * n_gu * sizeof(double));
    double *ffn = malloc((size_t)M * inter * sizeof(double));
    double *dn_out = malloc((size_t)M * H * sizeof(double));
    double *wbuf = malloc((size_t)chunk * inter * sizeof(double));
    double *cos_tbl = malloc((size_t)M * hd * sizeof(double));
    double *sin_tbl = malloc((size_t)M * hd * sizeof(double));

    ref_embed_tokens_f64(mb, H, tokens, M, h_cur);

    for (uint32_t j = 0u; j < hd; j++) {
        double invf = pow((double)SPEC_THETA, -2.0 * (double)j / (double)D);
        for (uint32_t s = 0u; s < M; s++) {
            double ang = (double)(pos_off + s) * invf;
            cos_tbl[(size_t)s * hd + j] = cos(ang);
            sin_tbl[(size_t)s * hd + j] = sin(ang);
        }
    }

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t l = 0u; l < num_layers; l++) {
        const spec_layer_bufs *lb = &mb->layers[l];
        const uint16_t *n1p = lb->n1.contents;
        const uint16_t *n2p = lb->n2.contents;
        double *k_full = k_hist_layers[l];
        double *v_full = v_hist_layers[l];

        for (uint32_t r = 0u; r < M; r++) {
            const double *xr = h_cur + (size_t)r * H;
            double *hr = h1 + (size_t)r * H;
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                ss += xr[j] * xr[j];
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)SPEC_EPS);
            for (uint32_t j = 0u; j < H; j++) {
                hr[j] = xr[j] * inv * (double)f16_to_f32(n1p[j]);
            }
        }

        w4_matmul_f64_fast(h1, M, n_qkv, H, SPEC_GS, lb->qkv_w.contents,
                           lb->qkv_s.contents, lb->qkv_z.contents, qkv, wbuf,
                           chunk);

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
            for (uint32_t s = 0u; s < M; s++) {
                uint32_t p = pos_off + s;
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

        dispatch_apply(Hq, dq, ^(size_t h_sz) {
          uint32_t h = (uint32_t)h_sz;
          uint32_t kh = h / g_ratio;
          double *scores = malloc((size_t)C * sizeof(double));
          for (uint32_t qi = 0u; qi < M; qi++) {
              uint32_t lim = pos_off + qi + 1u;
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

        w4_matmul_f64_fast(attn, M, H, H, SPEC_GS, lb->o_w.contents,
                           lb->o_s.contents, lb->o_z.contents, o_out, wbuf,
                           chunk);

        for (uint32_t r = 0u; r < M; r++) {
            double ss = 0.0;
            for (uint32_t j = 0u; j < H; j++) {
                double v = h_cur[(size_t)r * H + j] + o_out[(size_t)r * H + j];
                res_mid[(size_t)r * H + j] = v;
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / (double)H + (double)SPEC_EPS);
            for (uint32_t j = 0u; j < H; j++) {
                h1[(size_t)r * H + j] = res_mid[(size_t)r * H + j] * inv *
                                        (double)f16_to_f32(n2p[j]);
            }
        }

        w4_matmul_f64_fast(h1, M, n_gu, H, SPEC_GS, lb->gu_w.contents,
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

        w4_matmul_f64_fast(ffn, M, H, inter, SPEC_GS, lb->dn_w.contents,
                           lb->dn_s.contents, lb->dn_z.contents, dn_out, wbuf,
                           chunk);

        for (size_t i = 0u; i < (size_t)M * H; i++) {
            h_nxt[i] = res_mid[i] + dn_out[i];
        }
        double *tmp = h_cur;
        h_cur = h_nxt;
        h_nxt = tmp;
    }

    const uint16_t *nfp = mb->norm_final.contents;
    for (uint32_t r = 0u; r < M; r++) {
        const double *src = h_cur + (size_t)r * H;
        double *dst = h1 + (size_t)r * H;
        double ss = 0.0;
        for (uint32_t j = 0u; j < H; j++) {
            ss += src[j] * src[j];
        }
        double inv = 1.0 / sqrt(ss / (double)H + (double)SPEC_EPS);
        for (uint32_t j = 0u; j < H; j++) {
            dst[j] = src[j] * inv * (double)f16_to_f32(nfp[j]);
        }
    }
    w4_matmul_f64_fast(h1, M, SPEC_VOCAB, H, SPEC_GS, mb->embed_w.contents,
                       mb->embed_s.contents, mb->embed_z.contents, logits_out,
                       wbuf, chunk);

    free(h_cur);
    free(h_nxt);
    free(h1);
    free(qkv);
    free(q_rot);
    free(attn);
    free(o_out);
    free(res_mid);
    free(gu);
    free(ffn);
    free(dn_out);
    free(wbuf);
    free(cos_tbl);
    free(sin_tbl);
}

typedef struct spec_ref_data {
    double *target_logits;
    uint32_t draft_toks[BM_SPEC_MAX_GAMMA];
    uint32_t target_argmax[BM_SPEC_MAX_GAMMA + 1u];
    uint32_t emitted[BM_SPEC_MAX_GAMMA + 1u];
    uint32_t n_accepted;
    uint32_t n_emitted;
} spec_ref_data;

static uint32_t argmax_f64_with_margin(const double *row, uint32_t n,
                                       double *margin_out)
{
    double b1 = -INFINITY, b2 = -INFINITY;
    uint32_t i1 = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        double v = row[i];
        if (i == 0u || v > b1) {
            b2 = b1;
            b1 = v;
            i1 = i;
        } else if (v > b2) {
            b2 = v;
        }
    }
    if (margin_out != NULL) {
        *margin_out = b1 - b2;
    }
    return i1;
}

static bm_status compute_spec_ref_f64(const spec_vs_state *st,
                                      spec_ref_data *ref)
{
    memset(ref, 0, sizeof *ref);
    const uint32_t G = st->gamma;
    const uint32_t V = SPEC_VOCAB;
    const uint32_t C = st->seq_kv;

    ref->target_logits = malloc((size_t)(G + 1u) * V * sizeof(double));
    double *d_row_lg = malloc((size_t)V * sizeof(double));
    if (!ref->target_logits || !d_row_lg) {
        free(d_row_lg);
        return BM_ERR_MEMORY;
    }

    // 1. Draft autoregression (gamma steps, updating draft KV in double)
    double *dk[SPEC_D_LAYERS] = {0}, *dv[SPEC_D_LAYERS] = {0};
    for (uint32_t l = 0u; l < SPEC_D_LAYERS; l++) {
        dk[l] = malloc((size_t)SPEC_D_HKV * C * SPEC_D_D * sizeof(double));
        dv[l] = malloc((size_t)SPEC_D_HKV * C * SPEC_D_D * sizeof(double));
        if (!dk[l] || !dv[l]) {
            for (uint32_t j = 0u; j <= l; j++) {
                free(dk[j]);
                free(dv[j]);
            }
            free(d_row_lg);
            return BM_ERR_MEMORY;
        }
        load_history_kv_f64(st, &st->draft[VS_OURS].layers[l], SPEC_D_HKV,
                            SPEC_D_D, C, dk[l], dv[l]);
    }

    uint32_t verify_toks[BM_SPEC_MAX_GAMMA + 1u];
    verify_toks[0] = st->cur_token;
    for (uint32_t g = 0u; g < G; g++) {
        ref_model_pass_f64(st, &st->draft[VS_OURS], SPEC_D_LAYERS, SPEC_D_H,
                           SPEC_D_INTER, SPEC_D_HQ, SPEC_D_HKV, SPEC_D_D, dk,
                           dv, &verify_toks[g], 1u, st->pos + g, d_row_lg);
        uint32_t nxt = argmax_f64_with_margin(d_row_lg, V, NULL);
        ref->draft_toks[g] = nxt;
        verify_toks[g + 1u] = nxt;
    }
    for (uint32_t l = 0u; l < SPEC_D_LAYERS; l++) {
        free(dk[l]);
        free(dv[l]);
    }
    free(d_row_lg);

    // 2. Target batched verification (seq_q = gamma + 1)
    double *tk[SPEC_T_LAYERS] = {0}, *tv[SPEC_T_LAYERS] = {0};
    for (uint32_t l = 0u; l < SPEC_T_LAYERS; l++) {
        tk[l] = malloc((size_t)SPEC_T_HKV * C * SPEC_T_D * sizeof(double));
        tv[l] = malloc((size_t)SPEC_T_HKV * C * SPEC_T_D * sizeof(double));
        if (!tk[l] || !tv[l]) {
            for (uint32_t j = 0u; j <= l; j++) {
                free(tk[j]);
                free(tv[j]);
            }
            return BM_ERR_MEMORY;
        }
        load_history_kv_f64(st, &st->target[VS_OURS].layers[l], SPEC_T_HKV,
                            SPEC_T_D, C, tk[l], tv[l]);
    }

    ref_model_pass_f64(st, &st->target[VS_OURS], SPEC_T_LAYERS, SPEC_T_H,
                       SPEC_T_INTER, SPEC_T_HQ, SPEC_T_HKV, SPEC_T_D, tk, tv,
                       verify_toks, G + 1u, st->pos, ref->target_logits);

    for (uint32_t l = 0u; l < SPEC_T_LAYERS; l++) {
        free(tk[l]);
        free(tv[l]);
    }

    for (uint32_t r = 0u; r <= G; r++) {
        ref->target_argmax[r] =
            argmax_f64_with_margin(ref->target_logits + (size_t)r * V, V, NULL);
    }

    uint32_t k = 0u;
    for (; k < G; k++) {
        if (ref->target_argmax[k] == ref->draft_toks[k]) {
            ref->emitted[k] = ref->draft_toks[k];
        } else {
            ref->emitted[k] = ref->target_argmax[k];
            ref->n_accepted = k;
            ref->n_emitted = k + 1u;
            return BM_OK;
        }
    }
    ref->emitted[G] = ref->target_argmax[G];
    ref->n_accepted = G;
    ref->n_emitted = G + 1u;
    return BM_OK;
}

static void check_spec_side(const spec_vs_state *st, const spec_ref_data *ref,
                            int side, int *pass_out, char *text, size_t size)
{
    const uint32_t G = st->gamma;
    const uint32_t V = SPEC_VOCAB;
    const uint16_t *lp = st->logits[side].contents;
    uint64_t failed = 0u;
    double max_err = 0.0;
    double tol_at_max = 0.0;

    for (uint32_t r = 0u; r <= G; r++) {
        const uint16_t *row = lp + (size_t)r * V;
        const double *rrow = ref->target_logits + (size_t)r * V;
        for (uint32_t j = 0u; j < V; j++) {
            float gv = f16_to_f32(row[j]);
            double err = fabs((double)gv - rrow[j]);
            double tol = SPEC_LOGIT_ATOL + SPEC_LOGIT_RTOL * fabs(rrow[j]);
            if (!isfinite(gv) || !isfinite(rrow[j]) || !isfinite(err) ||
                err > tol) {
                failed++;
            }
            if (isfinite(err) && err >= max_err) {
                max_err = err;
                tol_at_max = tol;
            }
        }
    }

    int tok_ok = (st->n_accepted[side] == ref->n_accepted &&
                  st->n_emitted[side] == ref->n_emitted);
    if (tok_ok) {
        for (uint32_t i = 0u; i < ref->n_emitted; i++) {
            if (st->emitted[side][i] != ref->emitted[i]) {
                tok_ok = 0;
                break;
            }
        }
    }
    if (!tok_ok) {
        failed++;
    }

    *pass_out = (failed == 0u);
    double gns = (side == VS_BASE) ? st->base_gpu_ns : st->ours_gpu_ns;
    snprintf(text, size,
             "rows=%u v=%u failed=%llu acc=%u/%u emit=%u/%u max_err=%.3g "
             "tol=%.3g gpu_ns=%.1f",
             G + 1u, V, (unsigned long long)failed, st->n_accepted[side],
             ref->n_accepted, st->n_emitted[side], ref->n_emitted, max_err,
             tol_at_max, gns);
}

// ---------------------------------------------------------------------------
// Apple Single-Graph Speculative Decoding Builder (Strided FP16 & Paged Q4)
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

static MPSGraphTensor *mps_paged_q4_gather_hist(
    MPSGraph *g, MPSGraphTensor *tq, MPSGraphTensor *ts, MPSGraphTensor *tz,
    MPSGraphTensor *tbt, uint32_t NB, uint32_t Hkv, uint32_t BS, uint32_t D,
    uint32_t MB, uint32_t pos)
{
    MPSGraphTensor *dq = [g dequantizeTensor:tq
                                 scaleTensor:ts
                             zeroPointTensor:tz
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
    MPSGraphTensor *flat = [g reshapeTensor:dq
                                  withShape:@[ @(NB), @(Hkv * BS * D) ]
                                       name:nil];
    MPSGraphTensor *ga = [g gatherWithUpdatesTensor:flat
                                      indicesTensor:tbt
                                               axis:0
                                    batchDimensions:0
                                               name:nil];
    MPSGraphTensor *g5 = [g reshapeTensor:ga
                                withShape:@[ @1, @(MB), @(Hkv), @(BS), @(D) ]
                                     name:nil];
    MPSGraphTensor *gt =
        [g transposeTensor:g5 dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *full = [g reshapeTensor:gt
                                  withShape:@[ @1, @(Hkv), @(MB * BS), @(D) ]
                                       name:nil];
    if (pos == MB * BS) {
        return full;
    }
    return [g sliceTensor:full dimension:2 start:0 length:pos name:nil];
}

typedef struct mps_layer_w {
    MPSGraphTensor *n1, *n2;
    MPSGraphTensor *wqkv, *sqkv, *zqkv;
    MPSGraphTensor *wo, *so, *zo;
    MPSGraphTensor *wgu, *sgu, *zgu;
    MPSGraphTensor *wd, *sd, *zd;
} mps_layer_w;

static MPSGraphTensor *mps_layer_forward(
    MPSGraph *g, MPSGraphTensor *x, const mps_layer_w *w, MPSGraphTensor *tcos,
    MPSGraphTensor *tsin, MPSGraphTensor *tkh, MPSGraphTensor *tvh,
    MPSGraphTensor *tmask, uint32_t M, uint32_t H, uint32_t inter, uint32_t Hq,
    uint32_t Hkv, uint32_t D, MPSGraphTensor *__autoreleasing *ka_out,
    MPSGraphTensor *__autoreleasing *va_out)
{
    MPSGraphTensor *xf = [g castTensor:x toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *h1 = [g
        castTensor:mps_rmsnorm(
                       g, xf,
                       [g castTensor:w->n1 toType:MPSDataTypeFloat32 name:nil],
                       SPEC_EPS)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *qkv = mps_w4_proj(g, h1, w->wqkv, w->sqkv, w->zqkv);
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

    MPSGraphTensor *ka = (tkh != nil)
                             ? [g concatTensors:@[ tkh, kr ] dimension:2 name:nil]
                             : kr;
    MPSGraphTensor *va = (tvh != nil)
                             ? [g concatTensors:@[ tvh, v4 ] dimension:2 name:nil]
                             : v4;
    if (ka_out != NULL) {
        *ka_out = ka;
    }
    if (va_out != NULL) {
        *va_out = va;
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
    MPSGraphTensor *oo = mps_w4_proj(g, att_flat, w->wo, w->so, w->zo);
    MPSGraphTensor *rf = [g
        additionWithPrimaryTensor:xf
                  secondaryTensor:[g castTensor:oo
                                         toType:MPSDataTypeFloat32
                                           name:nil]
                             name:nil];
    MPSGraphTensor *h2 = [g
        castTensor:mps_rmsnorm(
                       g, rf,
                       [g castTensor:w->n2 toType:MPSDataTypeFloat32 name:nil],
                       SPEC_EPS)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *gu = mps_w4_proj(g, h2, w->wgu, w->sgu, w->zgu);
    MPSGraphTensor *gt = [g
        castTensor:[g sliceTensor:gu dimension:1 start:0 length:inter name:nil]
            toType:MPSDataTypeFloat32
              name:nil];
    MPSGraphTensor *ut = [g
        castTensor:[g sliceTensor:gu
                        dimension:1
                            start:inter
                           length:inter
                             name:nil]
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
    MPSGraphTensor *dn = mps_w4_proj(g, ffn, w->wd, w->sd, w->zd);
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

static void add_model_layer_feeds(
    MPSGraph *g, NSMutableDictionary *ff, NSMutableDictionary *fft,
    const spec_layer_bufs *lb, uint32_t H, uint32_t inter, uint32_t Hkv,
    uint32_t D, mps_layer_w *out_w)
{
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const uint32_t gs = SPEC_GS;

    void (^af)(MPSGraphTensor *, id<MTLBuffer>, NSArray *, MPSDataType) =
        ^(MPSGraphTensor *t, id<MTLBuffer> b, NSArray *sh, MPSDataType dt) {
          ff[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                          shape:sh
                                                       dataType:dt];
          fft[t] = [[MPSGraphShapedType alloc] initWithShape:sh dataType:dt];
        };

    out_w->n1 = [g placeholderWithShape:@[ @1, @(H) ]
                               dataType:MPSDataTypeFloat16
                                   name:nil];
    out_w->n2 = [g placeholderWithShape:@[ @1, @(H) ]
                               dataType:MPSDataTypeFloat16
                                   name:nil];
    out_w->wqkv = [g placeholderWithShape:@[ @(n_qkv), @(H) ]
                                 dataType:MPSDataTypeUInt4
                                     name:nil];
    out_w->sqkv = [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                 dataType:MPSDataTypeFloat16
                                     name:nil];
    out_w->zqkv = [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                                 dataType:MPSDataTypeUInt4
                                     name:nil];
    out_w->wo = [g placeholderWithShape:@[ @(H), @(H) ]
                               dataType:MPSDataTypeUInt4
                                   name:nil];
    out_w->so = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                               dataType:MPSDataTypeFloat16
                                   name:nil];
    out_w->zo = [g placeholderWithShape:@[ @(H), @(H / gs) ]
                               dataType:MPSDataTypeUInt4
                                   name:nil];
    out_w->wgu = [g placeholderWithShape:@[ @(n_gu), @(H) ]
                                dataType:MPSDataTypeUInt4
                                    name:nil];
    out_w->sgu = [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                dataType:MPSDataTypeFloat16
                                    name:nil];
    out_w->zgu = [g placeholderWithShape:@[ @(n_gu), @(H / gs) ]
                                dataType:MPSDataTypeUInt4
                                    name:nil];
    out_w->wd = [g placeholderWithShape:@[ @(H), @(inter) ]
                               dataType:MPSDataTypeUInt4
                                   name:nil];
    out_w->sd = [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                               dataType:MPSDataTypeFloat16
                                   name:nil];
    out_w->zd = [g placeholderWithShape:@[ @(H), @(inter / gs) ]
                               dataType:MPSDataTypeUInt4
                                   name:nil];

    af(out_w->n1, lb->n1, @[ @1, @(H) ], MPSDataTypeFloat16);
    af(out_w->n2, lb->n2, @[ @1, @(H) ], MPSDataTypeFloat16);
    af(out_w->wqkv, lb->qkv_w, @[ @(n_qkv), @(H) ], MPSDataTypeUInt4);
    af(out_w->sqkv, lb->qkv_s, @[ @(n_qkv), @(H / gs) ], MPSDataTypeFloat16);
    af(out_w->zqkv, lb->qkv_z, @[ @(n_qkv), @(H / gs) ], MPSDataTypeUInt4);
    af(out_w->wo, lb->o_w, @[ @(H), @(H) ], MPSDataTypeUInt4);
    af(out_w->so, lb->o_s, @[ @(H), @(H / gs) ], MPSDataTypeFloat16);
    af(out_w->zo, lb->o_z, @[ @(H), @(H / gs) ], MPSDataTypeUInt4);
    af(out_w->wgu, lb->gu_w, @[ @(n_gu), @(H) ], MPSDataTypeUInt4);
    af(out_w->sgu, lb->gu_s, @[ @(n_gu), @(H / gs) ], MPSDataTypeFloat16);
    af(out_w->zgu, lb->gu_z, @[ @(n_gu), @(H / gs) ], MPSDataTypeUInt4);
    af(out_w->wd, lb->dn_w, @[ @(H), @(inter) ], MPSDataTypeUInt4);
    af(out_w->sd, lb->dn_s, @[ @(H), @(inter / gs) ], MPSDataTypeFloat16);
    af(out_w->zd, lb->dn_z, @[ @(H), @(inter / gs) ], MPSDataTypeUInt4);
}

static void build_apple_spec_graph(spec_vs_state *st)
{
    const uint32_t G = st->gamma;
    const uint32_t V = SPEC_VOCAB;
    const uint32_t gs = SPEC_GS;
    const uint32_t pos = st->pos;
    const uint32_t C = st->seq_kv;

    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:sp_device];
    MPSGraphCompilationDescriptor *cd1 = [MPSGraphCompilationDescriptor new];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [MPSGraphCompilationDescriptor new];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->exec_l0 = [MPSGraphExecutionDescriptor new];
    st->exec_l0.compilationDescriptor = cd0;

    MPSGraph *g = [MPSGraph new];
    NSMutableDictionary *ff = [NSMutableDictionary new];
    NSMutableDictionary *fft = [NSMutableDictionary new];
    void (^af)(MPSGraphTensor *, id<MTLBuffer>, NSArray *, MPSDataType) =
        ^(MPSGraphTensor *t, id<MTLBuffer> b, NSArray *sh, MPSDataType dt) {
          ff[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                          shape:sh
                                                       dataType:dt];
          fft[t] = [[MPSGraphShapedType alloc] initWithShape:sh dataType:dt];
        };

    MPSGraphTensor *t_cur = [g placeholderWithShape:@[ @1 ]
                                           dataType:MPSDataTypeInt32
                                               name:@"cur_tok"];
    af(t_cur, st->base_cur_tok_i32, @[ @1 ], MPSDataTypeInt32);

    MPSGraphTensor *t_bt = nil;
    if (st->is_paged) {
        t_bt = [g placeholderWithShape:@[ @(st->mbps) ]
                              dataType:MPSDataTypeInt32
                                  name:@"bt"];
        af(t_bt, st->base_bt_i32, @[ @(st->mbps) ], MPSDataTypeInt32);
    }

    // Draft model global weights
    const spec_model_bufs *dm = &st->draft[VS_BASE];
    MPSGraphTensor *d_ew8 = [g placeholderWithShape:@[ @(V), @(SPEC_D_H / 2u) ]
                                           dataType:MPSDataTypeUInt8
                                               name:nil];
    MPSGraphTensor *d_es = [g placeholderWithShape:@[ @(V), @(SPEC_D_H / gs) ]
                                          dataType:MPSDataTypeFloat16
                                              name:nil];
    MPSGraphTensor *d_ez8 =
        [g placeholderWithShape:@[ @(V), @(SPEC_D_H / (2u * gs)) ]
                       dataType:MPSDataTypeUInt8
                           name:nil];
    MPSGraphTensor *d_lw4 = [g placeholderWithShape:@[ @(V), @(SPEC_D_H) ]
                                           dataType:MPSDataTypeUInt4
                                               name:nil];
    MPSGraphTensor *d_lz4 = [g placeholderWithShape:@[ @(V), @(SPEC_D_H / gs) ]
                                           dataType:MPSDataTypeUInt4
                                               name:nil];
    MPSGraphTensor *d_nf = [g placeholderWithShape:@[ @1, @(SPEC_D_H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:nil];
    af(d_ew8, dm->embed_w, @[ @(V), @(SPEC_D_H / 2u) ], MPSDataTypeUInt8);
    af(d_es, dm->embed_s, @[ @(V), @(SPEC_D_H / gs) ], MPSDataTypeFloat16);
    af(d_ez8, dm->embed_z, @[ @(V), @(SPEC_D_H / (2u * gs)) ],
       MPSDataTypeUInt8);
    af(d_lw4, dm->embed_w, @[ @(V), @(SPEC_D_H) ], MPSDataTypeUInt4);
    af(d_lz4, dm->embed_z, @[ @(V), @(SPEC_D_H / gs) ], MPSDataTypeUInt4);
    af(d_nf, dm->norm_final, @[ @1, @(SPEC_D_H) ], MPSDataTypeFloat16);

    mps_layer_w d_lw[SPEC_D_LAYERS];
    MPSGraphTensor *d_kh[SPEC_D_LAYERS];
    MPSGraphTensor *d_vh[SPEC_D_LAYERS];
    for (uint32_t l = 0u; l < SPEC_D_LAYERS; l++) {
        const spec_layer_bufs *lb = &dm->layers[l];
        add_model_layer_feeds(g, ff, fft, lb, SPEC_D_H, SPEC_D_INTER,
                              SPEC_D_HKV, SPEC_D_D, &d_lw[l]);
        if (pos == 0u) {
            d_kh[l] = nil;
            d_vh[l] = nil;
        } else if (!st->is_paged) {
            NSArray *sh = @[ @1, @(SPEC_D_HKV), @(pos), @(SPEC_D_D) ];
            d_kh[l] = [g placeholderWithShape:sh
                                     dataType:MPSDataTypeFloat16
                                         name:nil];
            d_vh[l] = [g placeholderWithShape:sh
                                     dataType:MPSDataTypeFloat16
                                         name:nil];
            af(d_kh[l], lb->k_hist, sh, MPSDataTypeFloat16);
            af(d_vh[l], lb->v_hist, sh, MPSDataTypeFloat16);
        } else {
            NSArray *ksh =
                @[ @(st->num_blocks), @(SPEC_D_HKV), @(SPEC_PAGED_BS),
                   @(SPEC_D_D) ];
            NSArray *ssh = @[ @(st->num_blocks), @(SPEC_D_HKV),
                              @(SPEC_PAGED_BS), @(SPEC_D_D / gs) ];
            MPSGraphTensor *tkq = [g placeholderWithShape:ksh
                                                 dataType:MPSDataTypeUInt4
                                                     name:nil];
            MPSGraphTensor *tvq = [g placeholderWithShape:ksh
                                                 dataType:MPSDataTypeUInt4
                                                     name:nil];
            MPSGraphTensor *tks = [g placeholderWithShape:ssh
                                                 dataType:MPSDataTypeFloat16
                                                     name:nil];
            MPSGraphTensor *tvs = [g placeholderWithShape:ssh
                                                 dataType:MPSDataTypeFloat16
                                                     name:nil];
            MPSGraphTensor *tkz = [g placeholderWithShape:ssh
                                                 dataType:MPSDataTypeUInt4
                                                     name:nil];
            MPSGraphTensor *tvz = [g placeholderWithShape:ssh
                                                 dataType:MPSDataTypeUInt4
                                                     name:nil];
            af(tkq, lb->k_cache, ksh, MPSDataTypeUInt4);
            af(tvq, lb->v_cache, ksh, MPSDataTypeUInt4);
            af(tks, lb->k_scales, ssh, MPSDataTypeFloat16);
            af(tvs, lb->v_scales, ssh, MPSDataTypeFloat16);
            af(tkz, lb->k_zeros, ssh, MPSDataTypeUInt4);
            af(tvz, lb->v_zeros, ssh, MPSDataTypeUInt4);
            d_kh[l] = mps_paged_q4_gather_hist(g, tkq, tks, tkz, t_bt,
                                               st->num_blocks, SPEC_D_HKV,
                                               SPEC_PAGED_BS, SPEC_D_D,
                                               st->mbps, pos);
            d_vh[l] = mps_paged_q4_gather_hist(g, tvq, tvs, tvz, t_bt,
                                               st->num_blocks, SPEC_D_HKV,
                                               SPEC_PAGED_BS, SPEC_D_D,
                                               st->mbps, pos);
        }
    }

    // Unrolled gamma autoregressive draft passes chained inside ONE MPSGraph
    NSMutableArray<MPSGraphTensor *> *draft_tok_list =
        [NSMutableArray arrayWithCapacity:G];
    NSMutableArray<MPSGraphTensor *> *verify_tok_list =
        [NSMutableArray arrayWithCapacity:G + 1u];
    [verify_tok_list addObject:t_cur];

    MPSGraphTensor *d_in_tok = t_cur;
    for (uint32_t step = 0u; step < G; step++) {
        NSArray *rsh = @[ @1, @1, @1, @(SPEC_D_D / 2u) ];
        MPSGraphTensor *dcos = [g placeholderWithShape:rsh
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *dsin = [g placeholderWithShape:rsh
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        af(dcos, st->base_d_cos[step], rsh, MPSDataTypeFloat16);
        af(dsin, st->base_d_sin[step], rsh, MPSDataTypeFloat16);

        MPSGraphTensor *cur =
            mps_embed_w4_u8(g, d_in_tok, d_ew8, d_es, d_ez8, 1u, SPEC_D_H, gs);
        for (uint32_t l = 0u; l < SPEC_D_LAYERS; l++) {
            MPSGraphTensor *ka = nil, *va = nil;
            cur = mps_layer_forward(g, cur, &d_lw[l], dcos, dsin, d_kh[l],
                                    d_vh[l], nil, 1u, SPEC_D_H, SPEC_D_INTER,
                                    SPEC_D_HQ, SPEC_D_HKV, SPEC_D_D, &ka, &va);
            d_kh[l] = ka;
            d_vh[l] = va;
        }
        MPSGraphTensor *dhn = [g
            castTensor:mps_rmsnorm(
                           g, [g castTensor:cur toType:MPSDataTypeFloat32
                                       name:nil],
                           [g castTensor:d_nf toType:MPSDataTypeFloat32
                                    name:nil],
                           SPEC_EPS)
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *dlog = mps_w4_proj(g, dhn, d_lw4, d_es, d_lz4);
        MPSGraphTensor *darg =
            [g reshapeTensor:[g reductionArgMaximumWithTensor:dlog
                                                         axis:-1
                                                         name:nil]
                   withShape:@[ @1 ]
                        name:nil];
        [draft_tok_list addObject:darg];
        [verify_tok_list addObject:darg];
        d_in_tok = darg;
    }

    MPSGraphTensor *draft_toks_out =
        [g concatTensors:draft_tok_list dimension:0 name:nil];
    MPSGraphTensor *verify_toks =
        [g concatTensors:verify_tok_list dimension:0 name:nil];

    // Batched (gamma + 1)-token Target Verification inside the SAME MPSGraph
    const uint32_t M_t = G + 1u;
    const spec_model_bufs *tm = &st->target[VS_BASE];
    MPSGraphTensor *t_ew8 = [g placeholderWithShape:@[ @(V), @(SPEC_T_H / 2u) ]
                                           dataType:MPSDataTypeUInt8
                                               name:nil];
    MPSGraphTensor *t_es = [g placeholderWithShape:@[ @(V), @(SPEC_T_H / gs) ]
                                          dataType:MPSDataTypeFloat16
                                              name:nil];
    MPSGraphTensor *t_ez8 =
        [g placeholderWithShape:@[ @(V), @(SPEC_T_H / (2u * gs)) ]
                       dataType:MPSDataTypeUInt8
                           name:nil];
    MPSGraphTensor *t_lw4 = [g placeholderWithShape:@[ @(V), @(SPEC_T_H) ]
                                           dataType:MPSDataTypeUInt4
                                               name:nil];
    MPSGraphTensor *t_lz4 = [g placeholderWithShape:@[ @(V), @(SPEC_T_H / gs) ]
                                           dataType:MPSDataTypeUInt4
                                               name:nil];
    MPSGraphTensor *t_nf = [g placeholderWithShape:@[ @1, @(SPEC_T_H) ]
                                          dataType:MPSDataTypeFloat16
                                              name:nil];
    NSArray *trsh = @[ @1, @1, @(M_t), @(SPEC_T_D / 2u) ];
    MPSGraphTensor *t_cos = [g placeholderWithShape:trsh
                                           dataType:MPSDataTypeFloat16
                                               name:nil];
    MPSGraphTensor *t_sin = [g placeholderWithShape:trsh
                                           dataType:MPSDataTypeFloat16
                                               name:nil];
    af(t_ew8, tm->embed_w, @[ @(V), @(SPEC_T_H / 2u) ], MPSDataTypeUInt8);
    af(t_es, tm->embed_s, @[ @(V), @(SPEC_T_H / gs) ], MPSDataTypeFloat16);
    af(t_ez8, tm->embed_z, @[ @(V), @(SPEC_T_H / (2u * gs)) ],
       MPSDataTypeUInt8);
    af(t_lw4, tm->embed_w, @[ @(V), @(SPEC_T_H) ], MPSDataTypeUInt4);
    af(t_lz4, tm->embed_z, @[ @(V), @(SPEC_T_H / gs) ], MPSDataTypeUInt4);
    af(t_nf, tm->norm_final, @[ @1, @(SPEC_T_H) ], MPSDataTypeFloat16);
    af(t_cos, st->base_t_cos, trsh, MPSDataTypeFloat16);
    af(t_sin, st->base_t_sin, trsh, MPSDataTypeFloat16);

    MPSGraphTensor *t_mask = nil;
    if (st->base_t_mask != nil) {
        NSArray *msh = @[ @1, @1, @(M_t), @(C) ];
        t_mask = [g placeholderWithShape:msh
                                dataType:MPSDataTypeFloat16
                                    name:nil];
        af(t_mask, st->base_t_mask, msh, MPSDataTypeFloat16);
    }

    MPSGraphTensor *tcur =
        mps_embed_w4_u8(g, verify_toks, t_ew8, t_es, t_ez8, M_t, SPEC_T_H, gs);
    for (uint32_t l = 0u; l < SPEC_T_LAYERS; l++) {
        const spec_layer_bufs *lb = &tm->layers[l];
        mps_layer_w lw;
        add_model_layer_feeds(g, ff, fft, lb, SPEC_T_H, SPEC_T_INTER,
                              SPEC_T_HKV, SPEC_T_D, &lw);
        MPSGraphTensor *tkh = nil, *tvh = nil;
        if (pos > 0u) {
            if (!st->is_paged) {
                NSArray *sh = @[ @1, @(SPEC_T_HKV), @(pos), @(SPEC_T_D) ];
                tkh = [g placeholderWithShape:sh
                                     dataType:MPSDataTypeFloat16
                                         name:nil];
                tvh = [g placeholderWithShape:sh
                                     dataType:MPSDataTypeFloat16
                                         name:nil];
                af(tkh, lb->k_hist, sh, MPSDataTypeFloat16);
                af(tvh, lb->v_hist, sh, MPSDataTypeFloat16);
            } else {
                NSArray *ksh =
                    @[ @(st->num_blocks), @(SPEC_T_HKV), @(SPEC_PAGED_BS),
                       @(SPEC_T_D) ];
                NSArray *ssh = @[ @(st->num_blocks), @(SPEC_T_HKV),
                                  @(SPEC_PAGED_BS), @(SPEC_T_D / gs) ];
                MPSGraphTensor *tkq = [g placeholderWithShape:ksh
                                                     dataType:MPSDataTypeUInt4
                                                         name:nil];
                MPSGraphTensor *tvq = [g placeholderWithShape:ksh
                                                     dataType:MPSDataTypeUInt4
                                                         name:nil];
                MPSGraphTensor *tks = [g placeholderWithShape:ssh
                                                     dataType:MPSDataTypeFloat16
                                                         name:nil];
                MPSGraphTensor *tvs = [g placeholderWithShape:ssh
                                                     dataType:MPSDataTypeFloat16
                                                         name:nil];
                MPSGraphTensor *tkz = [g placeholderWithShape:ssh
                                                     dataType:MPSDataTypeUInt4
                                                         name:nil];
                MPSGraphTensor *tvz = [g placeholderWithShape:ssh
                                                     dataType:MPSDataTypeUInt4
                                                         name:nil];
                af(tkq, lb->k_cache, ksh, MPSDataTypeUInt4);
                af(tvq, lb->v_cache, ksh, MPSDataTypeUInt4);
                af(tks, lb->k_scales, ssh, MPSDataTypeFloat16);
                af(tvs, lb->v_scales, ssh, MPSDataTypeFloat16);
                af(tkz, lb->k_zeros, ssh, MPSDataTypeUInt4);
                af(tvz, lb->v_zeros, ssh, MPSDataTypeUInt4);
                tkh = mps_paged_q4_gather_hist(g, tkq, tks, tkz, t_bt,
                                               st->num_blocks, SPEC_T_HKV,
                                               SPEC_PAGED_BS, SPEC_T_D,
                                               st->mbps, pos);
                tvh = mps_paged_q4_gather_hist(g, tvq, tvs, tvz, t_bt,
                                               st->num_blocks, SPEC_T_HKV,
                                               SPEC_PAGED_BS, SPEC_T_D,
                                               st->mbps, pos);
            }
        }
        tcur = mps_layer_forward(g, tcur, &lw, t_cos, t_sin, tkh, tvh, t_mask,
                                 M_t, SPEC_T_H, SPEC_T_INTER, SPEC_T_HQ,
                                 SPEC_T_HKV, SPEC_T_D, NULL, NULL);
    }

    MPSGraphTensor *thn = [g
        castTensor:mps_rmsnorm(
                       g, [g castTensor:tcur toType:MPSDataTypeFloat32 name:nil],
                       [g castTensor:t_nf toType:MPSDataTypeFloat32 name:nil],
                       SPEC_EPS)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *tlog = mps_w4_proj(g, thn, t_lw4, t_es, t_lz4);
    MPSGraphTensor *targ =
        [g reductionArgMaximumWithTensor:tlog axis:-1 name:nil];

    MPSGraphTensorData *td_lg =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->logits[VS_BASE]
                                                shape:@[ @(M_t), @(V) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_ag =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_t_argmax
                                                shape:@[ @(M_t), @1 ]
                                             dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_dt =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_d_toks_out
                                                shape:@[ @(G) ]
                                             dataType:MPSDataTypeInt32];

    st->graph = g;
    st->feeds = ff;
    st->ftypes = fft;
    st->results = @{tlog : td_lg, targ : td_ag, draft_toks_out : td_dt};
    st->targets = @[ tlog, targ, draft_toks_out ];

    st->exec = [g compileWithDevice:gdev
                              feeds:fft
                      targetTensors:st->targets
                   targetOperations:nil
              compilationDescriptor:cd1];
    if (st->exec != nil) {
        NSArray<MPSGraphTensorData *> *fin = nil, *fout = nil;
        if (map_exec_io(st->exec, ff, st->results, &fin, &fout)) {
            st->exec_in = fin;
            st->exec_out = fout;
        } else {
            st->exec = nil;
        }
    }
}

// ---------------------------------------------------------------------------
// Allocation & Mirroring Helpers
// ---------------------------------------------------------------------------

static int alloc_and_init_model(spec_vs_state *st, spec_model_bufs models[2],
                                uint32_t layers, uint32_t H, uint32_t inter,
                                uint32_t Hkv, uint32_t D,
                                const bm_sdpa_paged_plan *plan, uint64_t seed)
{
    const uint32_t V = SPEC_VOCAB;
    const uint32_t gs = SPEC_GS;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const uint32_t C = st->seq_kv;
    const uint32_t pos = st->pos;

    const size_t emb_wb = bm_qgemm_w_bytes(V, H);
    const size_t emb_sb = bm_qgemm_scales_count(V, H, gs) * 2u;
    const size_t emb_zb = bm_qgemm_zeros_bytes(V, H, gs);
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
    const size_t strided_kv_b = (size_t)Hkv * C * D * 2u;
    const size_t hist_kv_b = (size_t)Hkv * (pos > 0u ? pos : 1u) * D * 2u;

    for (int side = 0; side < 2; side++) {
        models[side].embed_w = new_shared(emb_wb);
        models[side].embed_s = new_shared(emb_sb);
        models[side].embed_z = new_shared(emb_zb);
        models[side].norm_final = new_shared(nw_b);
        if (!models[side].embed_w || !models[side].embed_s ||
            !models[side].embed_z || !models[side].norm_final) {
            return 0;
        }
        for (uint32_t l = 0u; l < layers; l++) {
            spec_layer_bufs *lb = &models[side].layers[l];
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
            if (!st->is_paged) {
                lb->k_cache = new_shared(strided_kv_b);
                lb->v_cache = new_shared(strided_kv_b);
                if (side == VS_BASE) {
                    lb->k_hist = new_shared(hist_kv_b);
                    lb->v_hist = new_shared(hist_kv_b);
                }
            } else {
                lb->k_cache = new_shared(plan->k_cache_bytes);
                lb->v_cache = new_shared(plan->v_cache_bytes);
                lb->k_scales = new_shared(plan->k_scale_bytes);
                lb->v_scales = new_shared(plan->v_scale_bytes);
                lb->k_zeros = new_shared(plan->k_zero_bytes);
                lb->v_zeros = new_shared(plan->v_zero_bytes);
            }
            if (!lb->n1 || !lb->n2 || !lb->qkv_w || !lb->qkv_s || !lb->qkv_z ||
                !lb->o_w || !lb->o_s || !lb->o_z || !lb->gu_w || !lb->gu_s ||
                !lb->gu_z || !lb->dn_w || !lb->dn_s || !lb->dn_z ||
                !lb->k_cache || !lb->v_cache ||
                (!st->is_paged && side == VS_BASE &&
                 (!lb->k_hist || !lb->v_hist)) ||
                (st->is_paged &&
                 (!lb->k_scales || !lb->v_scales || !lb->k_zeros ||
                  !lb->v_zeros))) {
                return 0;
            }
        }
    }

    // Fill VS_OURS deterministically and mirror to VS_BASE
    const float sc_h = 0.04f / sqrtf((float)H * (float)layers);
    const float sc_i = 0.04f / sqrtf((float)inter * (float)layers);
    fill_w4_fast(models[VS_OURS].embed_w.contents,
                 models[VS_OURS].embed_s.contents,
                 models[VS_OURS].embed_z.contents, V, H, gs, 0.012f, seed + 1u);
    fill_f16_fast(models[VS_OURS].norm_final.contents, H, seed + 2u, 0.8f,
                  1.2f);
    memcpy(models[VS_BASE].embed_w.contents, models[VS_OURS].embed_w.contents,
           emb_wb);
    memcpy(models[VS_BASE].embed_s.contents, models[VS_OURS].embed_s.contents,
           emb_sb);
    memcpy(models[VS_BASE].embed_z.contents, models[VS_OURS].embed_z.contents,
           emb_zb);
    memcpy(models[VS_BASE].norm_final.contents,
           models[VS_OURS].norm_final.contents, nw_b);

    uint16_t *tmp_k = NULL, *tmp_v = NULL;
    size_t pool_elems = 0u;
    if (st->is_paged) {
        pool_elems = (size_t)st->num_blocks * Hkv * SPEC_PAGED_BS * D;
        tmp_k = malloc(pool_elems * 2u);
        tmp_v = malloc(pool_elems * 2u);
        if (!tmp_k || !tmp_v) {
            free(tmp_k);
            free(tmp_v);
            return 0;
        }
    }

    for (uint32_t l = 0u; l < layers; l++) {
        uint64_t ls = seed + 1000ull * (l + 1u);
        spec_layer_bufs *lo = &models[VS_OURS].layers[l];
        spec_layer_bufs *lb = &models[VS_BASE].layers[l];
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

        if (!st->is_paged) {
            fill_f16_fast(lo->k_cache.contents, (size_t)Hkv * C * D, ls + 50u,
                          -0.4f, 0.4f);
            fill_f16_fast(lo->v_cache.contents, (size_t)Hkv * C * D, ls + 60u,
                          -0.4f, 0.4f);
            memcpy(lb->k_cache.contents, lo->k_cache.contents, strided_kv_b);
            memcpy(lb->v_cache.contents, lo->v_cache.contents, strided_kv_b);
            for (uint32_t h = 0u; h < Hkv && pos > 0u; h++) {
                memcpy((uint16_t *)lb->k_hist.contents + (size_t)h * pos * D,
                       (const uint16_t *)lo->k_cache.contents +
                           (size_t)h * C * D,
                       (size_t)pos * D * 2u);
                memcpy((uint16_t *)lb->v_hist.contents + (size_t)h * pos * D,
                       (const uint16_t *)lo->v_cache.contents +
                           (size_t)h * C * D,
                       (size_t)pos * D * 2u);
            }
        } else {
            fill_f16_fast(tmp_k, pool_elems, ls + 50u, -0.4f, 0.4f);
            fill_f16_fast(tmp_v, pool_elems, ls + 60u, -0.4f, 0.4f);
            bm_sdpa_quantize_kv_q4(st->num_blocks, Hkv, SPEC_PAGED_BS, D,
                                   SPEC_GS, 1, tmp_k, lo->k_cache.contents,
                                   lo->k_scales.contents, lo->k_zeros.contents);
            bm_sdpa_quantize_kv_q4(st->num_blocks, Hkv, SPEC_PAGED_BS, D,
                                   SPEC_GS, 1, tmp_v, lo->v_cache.contents,
                                   lo->v_scales.contents, lo->v_zeros.contents);
            memcpy(lb->k_cache.contents, lo->k_cache.contents,
                   plan->k_cache_bytes);
            memcpy(lb->v_cache.contents, lo->v_cache.contents,
                   plan->v_cache_bytes);
            memcpy(lb->k_scales.contents, lo->k_scales.contents,
                   plan->k_scale_bytes);
            memcpy(lb->v_scales.contents, lo->v_scales.contents,
                   plan->v_scale_bytes);
            memcpy(lb->k_zeros.contents, lo->k_zeros.contents,
                   plan->k_zero_bytes);
            memcpy(lb->v_zeros.contents, lo->v_zeros.contents,
                   plan->v_zero_bytes);
        }
    }
    free(tmp_k);
    free(tmp_v);
    return 1;
}

static bm_status trial_base(spec_vs_state *st, spec_base_id cand, int use_event,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 2 || warmed < SPEC_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_base_once(st, cand, use_event, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0u ? dt : 1u;
        if (w >= 8) {
            break;
        }
    }
    double walls[SPEC_TRIAL_SAMPLES];
    double gpus[SPEC_TRIAL_SAMPLES];
    for (int i = 0; i < SPEC_TRIAL_SAMPLES; i++) {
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
    qsort(walls, SPEC_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[SPEC_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, SPEC_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[SPEC_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_ours(spec_vs_state *st, int force_wait,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 3 || warmed < SPEC_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_ours_once(st, force_wait, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0u ? dt : 1u;
        if (w >= 12) {
            break;
        }
    }
    double walls[SPEC_TRIAL_SAMPLES];
    double gpus[SPEC_TRIAL_SAMPLES];
    for (int i = 0; i < SPEC_TRIAL_SAMPLES; i++) {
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
    qsort(walls, SPEC_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[SPEC_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, SPEC_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[SPEC_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

bm_status vs_spec_decode_prepare(const vs_request *request, vs_pair *pair,
                                 char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    int is_paged = 0;
    if (strcmp(request->name, "llm.spec.w4a16.decode") == 0) {
        is_paged = 0;
    } else if (strcmp(request->name, "llm.spec.w4a16.paged") == 0) {
        is_paged = 1;
    } else {
        snprintf(message, message_size, "unknown spec decode case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != 2) {
        snprintf(message, message_size, "%s takes a size of GxC (gamma x ctx)",
                 request->name);
        return BM_ERR_ARG;
    }
    const uint64_t g64 = request->dims[0];
    const uint64_t c64 = request->dims[1];
    const uint64_t g_max = is_paged ? 15u : BM_SPEC_MAX_GAMMA;
    if (g64 == 0u || g64 > g_max || c64 <= g64 || c64 > 16384u) {
        snprintf(message, message_size,
                 "%s: invalid GxC=%llux%llu (need 1 <= G <= %llu, G < C <= "
                 "16384)",
                 request->name, (unsigned long long)g64,
                 (unsigned long long)c64, (unsigned long long)g_max);
        return BM_ERR_ARG;
    }

    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    bm_status status = open_metal(message, message_size);
    if (status != BM_OK) {
        return status;
    }

    spec_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->is_paged = is_paged;
    st->gamma = (uint32_t)g64;
    st->seq_kv = (uint32_t)c64;
    st->pos = st->seq_kv - (st->gamma + 1u);
    st->corrupt = request->corrupt;

    uint64_t tseed = 0x5EC0DE8500ull ^ ((uint64_t)is_paged << 32) ^
                     ((uint64_t)st->gamma << 16) ^ (uint64_t)st->seq_kv;
    st->cur_token = (uint32_t)(splitmix64(&tseed) % SPEC_VOCAB);

    st->desc = (bm_spec_decode_w4a16_desc){
        .draft =
            {
                .num_layers = SPEC_D_LAYERS,
                .vocab_size = SPEC_VOCAB,
                .layer =
                    {
                        .hidden_dim = SPEC_D_H,
                        .intermediate_dim = SPEC_D_INTER,
                        .heads_q = SPEC_D_HQ,
                        .heads_kv = SPEC_D_HKV,
                        .head_dim = SPEC_D_D,
                        .group_size = SPEC_GS,
                        .max_seq_len = st->seq_kv,
                        .eps = SPEC_EPS,
                        .rope_theta = SPEC_THETA,
                        .rope_layout = BM_ROPE_HALF_SPLIT,
                        .has_zeros = 1,
                    },
                .embed_is_w4a16 = 1,
                .lm_head_has_zeros = 1,
                .lm_head_is_fp16 = 0,
            },
        .target =
            {
                .num_layers = SPEC_T_LAYERS,
                .vocab_size = SPEC_VOCAB,
                .layer =
                    {
                        .hidden_dim = SPEC_T_H,
                        .intermediate_dim = SPEC_T_INTER,
                        .heads_q = SPEC_T_HQ,
                        .heads_kv = SPEC_T_HKV,
                        .head_dim = SPEC_T_D,
                        .group_size = SPEC_GS,
                        .max_seq_len = st->seq_kv,
                        .eps = SPEC_EPS,
                        .rope_theta = SPEC_THETA,
                        .rope_layout = BM_ROPE_HALF_SPLIT,
                        .has_zeros = 1,
                    },
                .embed_is_w4a16 = 1,
                .lm_head_has_zeros = 1,
                .lm_head_is_fp16 = 0,
            },
        .max_gamma = st->gamma,
        .initial_gamma = st->gamma,
        .adaptive_gamma = 0,
    };

    if (is_paged) {
        st->mbps = (st->seq_kv + SPEC_PAGED_BS - 1u) / SPEC_PAGED_BS;
        st->num_blocks = st->mbps + 4u;
        st->block_table = malloc((size_t)st->mbps * sizeof(uint32_t));
        uint32_t *perm = malloc((size_t)st->num_blocks * sizeof(uint32_t));
        if (!st->block_table || !perm) {
            free(perm);
            spec_release(st);
            return BM_ERR_MEMORY;
        }
        for (uint32_t i = 0u; i < st->num_blocks; i++) {
            perm[i] = i;
        }
        for (uint32_t i = st->num_blocks; i > 1u; i--) {
            uint32_t j = (uint32_t)(splitmix64(&tseed) % i);
            uint32_t t = perm[i - 1u];
            perm[i - 1u] = perm[j];
            perm[j] = t;
        }
        memcpy(st->block_table, perm, (size_t)st->mbps * sizeof(uint32_t));
        free(perm);

        st->d_pdesc = (bm_transformer_w4a16_paged_kv_desc){
            .batch = 1u,
            .seq_q = 1u,
            .max_seq_kv = st->seq_kv,
            .block_size = SPEC_PAGED_BS,
            .num_blocks = st->num_blocks,
            .max_blocks_per_seq = st->mbps,
            .kv_format = BM_SDPA_KV_Q4,
            .kv_group_size = SPEC_GS,
            .kv_has_zeros = 1,
        };
        st->t_pdesc = st->d_pdesc;
        status = bm_transformer_w4a16_paged_kv_desc_check(
            &st->desc.draft.layer, &st->d_pdesc, &st->d_plan);
        if (status == BM_OK) {
            status = bm_transformer_w4a16_paged_kv_desc_check(
                &st->desc.target.layer, &st->t_pdesc, &st->t_plan);
        }
        if (status != BM_OK) {
            spec_release(st);
            snprintf(message, message_size, "%s: invalid paged descriptor",
                     request->name);
            return status;
        }
    }

    const size_t lg_b = (size_t)(st->gamma + 1u) * SPEC_VOCAB * 2u;
    st->logits[VS_BASE] = new_shared(lg_b);
    st->logits[VS_OURS] = new_shared(lg_b);
    if (!st->logits[VS_BASE] || !st->logits[VS_OURS] ||
        !alloc_and_init_model(st, st->draft, SPEC_D_LAYERS, SPEC_D_H,
                              SPEC_D_INTER, SPEC_D_HKV, SPEC_D_D, &st->d_plan,
                              tseed + 0x10000ull) ||
        !alloc_and_init_model(st, st->target, SPEC_T_LAYERS, SPEC_T_H,
                              SPEC_T_INTER, SPEC_T_HKV, SPEC_T_D, &st->t_plan,
                              tseed + 0x20000ull)) {
        spec_release(st);
        snprintf(message, message_size, "%s: cannot allocate model buffers",
                 request->name);
        return BM_ERR_MEMORY;
    }

    // Apple MPSGraph auxiliary buffers
    const uint32_t M_t = st->gamma + 1u;
    st->base_cur_tok_i32 = new_shared(16u);
    st->base_t_cos = new_shared((size_t)M_t * (SPEC_T_D / 2u) * 2u);
    st->base_t_sin = new_shared((size_t)M_t * (SPEC_T_D / 2u) * 2u);
    st->base_t_argmax = new_shared((size_t)M_t * sizeof(int32_t) > 16u
                                       ? (size_t)M_t * sizeof(int32_t)
                                       : 16u);
    st->base_d_toks_out = new_shared((size_t)st->gamma * sizeof(int32_t) > 16u
                                         ? (size_t)st->gamma * sizeof(int32_t)
                                         : 16u);
    if (!st->base_cur_tok_i32 || !st->base_t_cos || !st->base_t_sin ||
        !st->base_t_argmax || !st->base_d_toks_out) {
        spec_release(st);
        return BM_ERR_MEMORY;
    }
    ((int32_t *)st->base_cur_tok_i32.contents)[0] = (int32_t)st->cur_token;

    for (uint32_t step = 0u; step < st->gamma; step++) {
        st->base_d_cos[step] = new_shared((size_t)(SPEC_D_D / 2u) * 2u);
        st->base_d_sin[step] = new_shared((size_t)(SPEC_D_D / 2u) * 2u);
        if (!st->base_d_cos[step] || !st->base_d_sin[step]) {
            spec_release(st);
            return BM_ERR_MEMORY;
        }
        uint16_t *dc = st->base_d_cos[step].contents;
        uint16_t *ds = st->base_d_sin[step].contents;
        for (uint32_t j = 0u; j < SPEC_D_D / 2u; j++) {
            double invf =
                pow((double)SPEC_THETA, -2.0 * (double)j / (double)SPEC_D_D);
            double ang = (double)(st->pos + step) * invf;
            dc[j] = f32_to_f16((float)cos(ang));
            ds[j] = f32_to_f16((float)sin(ang));
        }
    }

    uint16_t *tc16 = st->base_t_cos.contents;
    uint16_t *ts16 = st->base_t_sin.contents;
    for (uint32_t j = 0u; j < SPEC_T_D / 2u; j++) {
        double invf =
            pow((double)SPEC_THETA, -2.0 * (double)j / (double)SPEC_T_D);
        for (uint32_t s = 0u; s < M_t; s++) {
            double ang = (double)(st->pos + s) * invf;
            tc16[(size_t)s * (SPEC_T_D / 2u) + j] = f32_to_f16((float)cos(ang));
            ts16[(size_t)s * (SPEC_T_D / 2u) + j] = f32_to_f16((float)sin(ang));
        }
    }

    if (@available(macOS 27.0, *)) {
        st->base_t_mask = nil;
    } else {
        st->base_t_mask = new_shared((size_t)M_t * st->seq_kv * 2u);
        if (!st->base_t_mask) {
            spec_release(st);
            return BM_ERR_MEMORY;
        }
        uint16_t z0 = f32_to_f16(0.0f), ng = f32_to_f16(-65504.0f);
        uint16_t *mp = st->base_t_mask.contents;
        for (uint32_t qi = 0u; qi < M_t; qi++) {
            for (uint32_t j = 0u; j < st->seq_kv; j++) {
                mp[(size_t)qi * st->seq_kv + j] =
                    (j <= st->pos + qi) ? z0 : ng;
            }
        }
    }

    if (is_paged) {
        st->ours_d_bt = new_shared(st->d_plan.block_table_bytes);
        st->ours_t_bt = new_shared(st->t_plan.block_table_bytes);
        st->ours_d_sl = new_shared(st->d_plan.seq_lens_bytes);
        st->ours_t_sl = new_shared(st->t_plan.seq_lens_bytes);
        st->base_bt_i32 = new_shared((size_t)st->mbps * sizeof(int32_t));
        if (!st->ours_d_bt || !st->ours_t_bt || !st->ours_d_sl ||
            !st->ours_t_sl || !st->base_bt_i32) {
            spec_release(st);
            return BM_ERR_MEMORY;
        }
        memcpy(st->ours_d_bt.contents, st->block_table,
               st->d_plan.block_table_bytes);
        memcpy(st->ours_t_bt.contents, st->block_table,
               st->t_plan.block_table_bytes);
        *(uint32_t *)st->ours_d_sl.contents = st->pos;
        *(uint32_t *)st->ours_t_sl.contents = st->pos;
        for (uint32_t k = 0u; k < st->mbps; k++) {
            ((int32_t *)st->base_bt_i32.contents)[k] =
                (int32_t)st->block_table[k];
        }
    }

    // Compute exact double-precision CPU reference ONCE (draft + target)
    spec_ref_data ref;
    status = compute_spec_ref_f64(st, &ref);
    if (status != BM_OK) {
        free(ref.target_logits);
        spec_release(st);
        snprintf(message, message_size, "%s: CPU reference failed",
                 request->name);
        return status;
    }

    // Create & prepare our baremetal speculative engine
    status = bm_spec_decode_w4a16_create((__bridge void *)sp_device,
                                         (__bridge void *)sp_queue, &st->desc,
                                         &st->spec, message, message_size);
    if (status == BM_OK) {
        if (is_paged) {
            status = bm_spec_decode_w4a16_paged_prepare(
                st->spec, &st->d_pdesc, &st->t_pdesc, message, message_size);
        } else {
            status = bm_spec_decode_w4a16_prepare(st->spec, 0u, st->seq_kv,
                                                  message, message_size);
        }
    }
    if (status != BM_OK) {
        free(ref.target_logits);
        spec_release(st);
        return status;
    }

    // Bind VS_OURS weights and KV caches
    for (uint32_t l = 0u; l < SPEC_D_LAYERS; l++) {
        spec_layer_bufs *lb = &st->draft[VS_OURS].layers[l];
        st->d_lw[l] = (bm_transformer_w4a16_weights){
            .norm_attn_w = (__bridge void *)lb->n1,
            .norm_ffn_w = (__bridge void *)lb->n2,
            .qkv_w = (__bridge void *)lb->qkv_w,
            .qkv_s = (__bridge void *)lb->qkv_s,
            .qkv_z = (__bridge void *)lb->qkv_z,
            .o_w = (__bridge void *)lb->o_w,
            .o_s = (__bridge void *)lb->o_s,
            .o_z = (__bridge void *)lb->o_z,
            .gate_up_w = (__bridge void *)lb->gu_w,
            .gate_up_s = (__bridge void *)lb->gu_s,
            .gate_up_z = (__bridge void *)lb->gu_z,
            .down_w = (__bridge void *)lb->dn_w,
            .down_s = (__bridge void *)lb->dn_s,
            .down_z = (__bridge void *)lb->dn_z,
        };
        st->d_kc[l] = (__bridge void *)lb->k_cache;
        st->d_vc[l] = (__bridge void *)lb->v_cache;
        st->d_ks[l] = (__bridge void *)lb->k_scales;
        st->d_vs[l] = (__bridge void *)lb->v_scales;
        st->d_kz[l] = (__bridge void *)lb->k_zeros;
        st->d_vz[l] = (__bridge void *)lb->v_zeros;
    }
    for (uint32_t l = 0u; l < SPEC_T_LAYERS; l++) {
        spec_layer_bufs *lb = &st->target[VS_OURS].layers[l];
        st->t_lw[l] = (bm_transformer_w4a16_weights){
            .norm_attn_w = (__bridge void *)lb->n1,
            .norm_ffn_w = (__bridge void *)lb->n2,
            .qkv_w = (__bridge void *)lb->qkv_w,
            .qkv_s = (__bridge void *)lb->qkv_s,
            .qkv_z = (__bridge void *)lb->qkv_z,
            .o_w = (__bridge void *)lb->o_w,
            .o_s = (__bridge void *)lb->o_s,
            .o_z = (__bridge void *)lb->o_z,
            .gate_up_w = (__bridge void *)lb->gu_w,
            .gate_up_s = (__bridge void *)lb->gu_s,
            .gate_up_z = (__bridge void *)lb->gu_z,
            .down_w = (__bridge void *)lb->dn_w,
            .down_s = (__bridge void *)lb->dn_s,
            .down_z = (__bridge void *)lb->dn_z,
        };
        st->t_kc[l] = (__bridge void *)lb->k_cache;
        st->t_vc[l] = (__bridge void *)lb->v_cache;
        st->t_ks[l] = (__bridge void *)lb->k_scales;
        st->t_vs[l] = (__bridge void *)lb->v_scales;
        st->t_kz[l] = (__bridge void *)lb->k_zeros;
        st->t_vz[l] = (__bridge void *)lb->v_zeros;
    }
    st->d_w = (bm_llm_w4a16_weights){
        .embed_w = (__bridge void *)st->draft[VS_OURS].embed_w,
        .embed_s = (__bridge void *)st->draft[VS_OURS].embed_s,
        .embed_z = (__bridge void *)st->draft[VS_OURS].embed_z,
        .layers = st->d_lw,
        .norm_final_w = (__bridge void *)st->draft[VS_OURS].norm_final,
        .lm_head_w = (__bridge void *)st->draft[VS_OURS].embed_w,
        .lm_head_s = (__bridge void *)st->draft[VS_OURS].embed_s,
        .lm_head_z = (__bridge void *)st->draft[VS_OURS].embed_z,
    };
    st->t_w = (bm_llm_w4a16_weights){
        .embed_w = (__bridge void *)st->target[VS_OURS].embed_w,
        .embed_s = (__bridge void *)st->target[VS_OURS].embed_s,
        .embed_z = (__bridge void *)st->target[VS_OURS].embed_z,
        .layers = st->t_lw,
        .norm_final_w = (__bridge void *)st->target[VS_OURS].norm_final,
        .lm_head_w = (__bridge void *)st->target[VS_OURS].embed_w,
        .lm_head_s = (__bridge void *)st->target[VS_OURS].embed_s,
        .lm_head_z = (__bridge void *)st->target[VS_OURS].embed_z,
    };
    st->d_kv = (bm_llm_w4a16_kv_cache){.k = st->d_kc, .v = st->d_vc};
    st->t_kv = (bm_llm_w4a16_kv_cache){.k = st->t_kc, .v = st->t_vc};
    if (is_paged) {
        st->d_pkv = (bm_llm_w4a16_paged_kv_cache){
            .k_cache = st->d_kc,
            .v_cache = st->d_vc,
            .k_scales = st->d_ks,
            .v_scales = st->d_vs,
            .k_zeros = st->d_kz,
            .v_zeros = st->d_vz,
            .block_tables = (__bridge void *)st->ours_d_bt,
            .seq_lens = (__bridge void *)st->ours_d_sl,
            .pos_offsets = NULL,
        };
        st->t_pkv = (bm_llm_w4a16_paged_kv_cache){
            .k_cache = st->t_kc,
            .v_cache = st->t_vc,
            .k_scales = st->t_ks,
            .v_scales = st->t_vs,
            .k_zeros = st->t_kz,
            .v_zeros = st->t_vz,
            .block_tables = (__bridge void *)st->ours_t_bt,
            .seq_lens = (__bridge void *)st->ours_t_sl,
            .pos_offsets = NULL,
        };
    }

    // Build Apple's speculative MPSGraph + compiled MPSGraphExecutable
    build_apple_spec_graph(st);

    // Race all 3 Apple candidates (L1, L0, compiled executable)
    double cand_ns[SPEC_BASE_COUNT];
    double cand_gpu[SPEC_BASE_COUNT];
    for (int ci = 0; ci < SPEC_BASE_COUNT; ci++) {
        cand_ns[ci] = INFINITY;
        cand_gpu[ci] = 0.0;
        memset(st->logits[VS_BASE].contents, 0, lg_b);
        status = run_base_once(st, (spec_base_id)ci, 0, NULL);
        if (status == BM_ERR_UNSUPPORTED) {
            continue;
        }
        if (status != BM_OK) {
            free(ref.target_logits);
            spec_release(st);
            snprintf(message, message_size, "%s: %s failed: %s", request->name,
                     base_cand_name(is_paged, (spec_base_id)ci),
                     bm_status_str(status));
            return status;
        }
        int cpass = 0;
        char ctxt[sizeof pair->check[0]];
        check_spec_side(st, &ref, VS_BASE, &cpass, ctxt, sizeof ctxt);
        if (cpass) {
            double wns = INFINITY, gns = 0.0;
            status = trial_base(st, (spec_base_id)ci, 0, &wns, &gns);
            if (status != BM_OK) {
                free(ref.target_logits);
                spec_release(st);
                return status;
            }
            cand_ns[ci] = wns;
            cand_gpu[ci] = gns;
        }
    }

    int best = 0;
    double best_ns = INFINITY;
    for (int ci = 0; ci < SPEC_BASE_COUNT; ci++) {
        if (cand_ns[ci] < best_ns) {
            best_ns = cand_ns[ci];
            best = ci;
        }
    }
    st->base_id = (spec_base_id)best;
    st->base_gpu_ns = cand_gpu[best];

    // Symmetric MTLSharedEvent spin-wait trial on winning Apple candidate
    double base_ev_ns = INFINITY;
    if (isfinite(best_ns)) {
        status = trial_base(st, st->base_id, 1, &base_ev_ns, NULL);
        if (status != BM_OK) {
            free(ref.target_logits);
            spec_release(st);
            snprintf(message, message_size, "%s: %s event trial failed: %s",
                     request->name, base_cand_name(is_paged, st->base_id),
                     bm_status_str(status));
            return status;
        }
    }
    st->base_use_event = (base_ev_ns < best_ns) ? 1 : 0;

    // Trial ours (waitUntilCompleted vs shared-event spin) & capture GPU time
    double ours_wait_ns = INFINITY, ours_ev_ns = INFINITY;
    status = trial_ours(st, 1, &ours_wait_ns, &st->ours_gpu_ns);
    if (status == BM_OK) {
        status = trial_ours(st, 0, &ours_ev_ns, NULL);
    }
    if (status != BM_OK) {
        free(ref.target_logits);
        spec_release(st);
        snprintf(message, message_size, "%s: ours trial failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }
    st->ours_use_wait = (ours_wait_ns < ours_ev_ns) ? 1 : 0;

    // Clean verification pass on both sides
    memset(st->logits[VS_OURS].contents, 0, lg_b);
    memset(st->logits[VS_BASE].contents, 0, lg_b);
    status = run_ours_once(st, st->ours_use_wait, NULL);
    if (status == BM_OK) {
        status = run_base_once(st, st->base_id, st->base_use_event, NULL);
    }
    if (status != BM_OK) {
        free(ref.target_logits);
        spec_release(st);
        snprintf(message, message_size, "%s: verification failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    if (st->corrupt == VS_OURS) {
        ((uint16_t *)st->logits[VS_OURS].contents)[0] = 0x7e00u;
    } else if (st->corrupt == VS_BASE) {
        ((uint16_t *)st->logits[VS_BASE].contents)[0] = 0x7e00u;
    }

    check_spec_side(st, &ref, VS_OURS, &pair->check_pass[VS_OURS],
                    pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    check_spec_side(st, &ref, VS_BASE, &pair->check_pass[VS_BASE],
                    pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

    free(ref.target_logits);

    // Format pair->trials and exact matching pair->base_call
    pair->trials[0] = '\0';
    size_t pos_str = 0u;
    for (int ci = 0; ci < SPEC_BASE_COUNT; ci++) {
        if (!isfinite(cand_ns[ci])) {
            continue;
        }
        int n_wr = snprintf(pair->trials + pos_str,
                            sizeof pair->trials - pos_str, "%s%s=%.1f",
                            pos_str == 0u ? "" : " ",
                            base_cand_name(is_paged, (spec_base_id)ci),
                            cand_ns[ci]);
        if (n_wr < 0 || (size_t)n_wr >= sizeof pair->trials - pos_str) {
            break;
        }
        pos_str += (size_t)n_wr;
    }
    if (isfinite(base_ev_ns) && pos_str < sizeof pair->trials) {
        snprintf(pair->trials + pos_str, sizeof pair->trials - pos_str,
                 "%s%s.ev=%.1f", pos_str == 0u ? "" : " ",
                 base_cand_name(is_paged, st->base_id), base_ev_ns);
    }
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             base_cand_name(is_paged, st->base_id),
             st->base_use_event ? ".ev" : "");

    // Ideal traffic & FLOPs for 1 speculative step (gamma draft + (gamma+1)
    // target verify)
    const uint32_t d_nqkv = SPEC_D_H + 2u * SPEC_D_HKV * SPEC_D_D;
    const uint32_t d_ngu = 2u * SPEC_D_INTER;
    const double d_lw_b =
        (double)(bm_qgemm_w_bytes(d_nqkv, SPEC_D_H) +
                 bm_qgemm_scales_count(d_nqkv, SPEC_D_H, SPEC_GS) * 2u +
                 bm_qgemm_zeros_bytes(d_nqkv, SPEC_D_H, SPEC_GS) +
                 bm_qgemm_w_bytes(SPEC_D_H, SPEC_D_H) +
                 bm_qgemm_scales_count(SPEC_D_H, SPEC_D_H, SPEC_GS) * 2u +
                 bm_qgemm_zeros_bytes(SPEC_D_H, SPEC_D_H, SPEC_GS) +
                 bm_qgemm_w_bytes(d_ngu, SPEC_D_H) +
                 bm_qgemm_scales_count(d_ngu, SPEC_D_H, SPEC_GS) * 2u +
                 bm_qgemm_zeros_bytes(d_ngu, SPEC_D_H, SPEC_GS) +
                 bm_qgemm_w_bytes(SPEC_D_H, SPEC_D_INTER) +
                 bm_qgemm_scales_count(SPEC_D_H, SPEC_D_INTER, SPEC_GS) * 2u +
                 bm_qgemm_zeros_bytes(SPEC_D_H, SPEC_D_INTER, SPEC_GS) +
                 2u * SPEC_D_H * 2u);
    const double d_lm_b =
        (double)(bm_qgemm_w_bytes(SPEC_VOCAB, SPEC_D_H) +
                 bm_qgemm_scales_count(SPEC_VOCAB, SPEC_D_H, SPEC_GS) * 2u +
                 bm_qgemm_zeros_bytes(SPEC_VOCAB, SPEC_D_H, SPEC_GS) +
                 SPEC_D_H * 2u);

    const uint32_t t_nqkv = SPEC_T_H + 2u * SPEC_T_HKV * SPEC_T_D;
    const uint32_t t_ngu = 2u * SPEC_T_INTER;
    const double t_lw_b =
        (double)(bm_qgemm_w_bytes(t_nqkv, SPEC_T_H) +
                 bm_qgemm_scales_count(t_nqkv, SPEC_T_H, SPEC_GS) * 2u +
                 bm_qgemm_zeros_bytes(t_nqkv, SPEC_T_H, SPEC_GS) +
                 bm_qgemm_w_bytes(SPEC_T_H, SPEC_T_H) +
                 bm_qgemm_scales_count(SPEC_T_H, SPEC_T_H, SPEC_GS) * 2u +
                 bm_qgemm_zeros_bytes(SPEC_T_H, SPEC_T_H, SPEC_GS) +
                 bm_qgemm_w_bytes(t_ngu, SPEC_T_H) +
                 bm_qgemm_scales_count(t_ngu, SPEC_T_H, SPEC_GS) * 2u +
                 bm_qgemm_zeros_bytes(t_ngu, SPEC_T_H, SPEC_GS) +
                 bm_qgemm_w_bytes(SPEC_T_H, SPEC_T_INTER) +
                 bm_qgemm_scales_count(SPEC_T_H, SPEC_T_INTER, SPEC_GS) * 2u +
                 bm_qgemm_zeros_bytes(SPEC_T_H, SPEC_T_INTER, SPEC_GS) +
                 2u * SPEC_T_H * 2u);
    const double t_lm_b =
        (double)(bm_qgemm_w_bytes(SPEC_VOCAB, SPEC_T_H) +
                 bm_qgemm_scales_count(SPEC_VOCAB, SPEC_T_H, SPEC_GS) * 2u +
                 bm_qgemm_zeros_bytes(SPEC_VOCAB, SPEC_T_H, SPEC_GS) +
                 SPEC_T_H * 2u);

    const double d_kv_tok_b =
        is_paged ? ((double)(SPEC_D_D / 2u) +
                    (double)(SPEC_D_D / SPEC_GS) * 2.5)
                 : ((double)SPEC_D_D * 2.0);
    const double t_kv_tok_b =
        is_paged ? ((double)(SPEC_T_D / 2u) +
                    (double)(SPEC_T_D / SPEC_GS) * 2.5)
                 : ((double)SPEC_T_D * 2.0);

    double d_kv_sum = 0.0;
    for (uint32_t g = 0u; g < st->gamma; g++) {
        d_kv_sum += (double)(st->pos + g + 1u);
    }
    const double d_kv_b =
        (double)SPEC_D_LAYERS * 2.0 * d_kv_sum * (double)SPEC_D_HKV * d_kv_tok_b;
    const double t_kv_b = (double)SPEC_T_LAYERS * 2.0 * (double)st->seq_kv *
                          (double)SPEC_T_HKV * t_kv_tok_b;

    pair->bytes = (double)st->gamma * ((double)SPEC_D_LAYERS * d_lw_b + d_lm_b) +
                  d_kv_b + (double)SPEC_T_LAYERS * t_lw_b + t_lm_b + t_kv_b +
                  (double)lg_b;

    const double d_flops =
        (double)st->gamma *
        ((double)SPEC_D_LAYERS *
             (2.0 * ((double)SPEC_D_H * d_nqkv + (double)SPEC_D_H * SPEC_D_H +
                     3.0 * (double)SPEC_D_H * SPEC_D_INTER) +
              4.0 * (double)SPEC_D_HQ * (double)st->seq_kv * (double)SPEC_D_D) +
         2.0 * (double)SPEC_VOCAB * (double)SPEC_D_H);
    const double t_flops =
        (double)SPEC_T_LAYERS *
            (2.0 * (double)M_t *
                 ((double)SPEC_T_H * t_nqkv + (double)SPEC_T_H * SPEC_T_H +
                  3.0 * (double)SPEC_T_H * SPEC_T_INTER) +
             4.0 * (double)SPEC_T_HQ * (double)M_t * (double)st->seq_kv *
                 (double)SPEC_T_D) +
        2.0 * (double)M_t * (double)SPEC_VOCAB * (double)SPEC_T_H;

    pair->flops = d_flops + t_flops;
    pair->calls = 1u;
    pair->state = st;
    pair->sample = spec_sample;
    pair->release = spec_release;
    return BM_OK;
}
