// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/mlops.h>
#include <baremetal/moe.h>
#include <baremetal/sme.h>
#include <baremetal/timing.h>

#include "sme_pool.h"

#define BM_MOE_SPIN_NS 2000000ull
#define BM_MOE_TIMEOUT_MS 60000
#define BM_MOE_RATE_WEIGHT 0.5
#define BM_MOE_SNAP_RATIO 1.35
#define BM_MOE_HETERO_MIN_FLOPS 3.0e10
#define BM_MOE_HETERO_MIN_AVG_TOK 12.0
#define BM_MOE_HETERO_MIN_EXPERT_FLOPS 3.0e9
#define BM_MOE_MAX_TOKENS (1u << 20)

typedef struct moe_gpu_params {
    uint32_t M;
    uint32_t E;
    uint32_t K;
    uint32_t H;
    uint32_t I;
    uint32_t ng_h;
    uint32_t ng_i;
    uint32_t router_mode;
    uint32_t renorm;
    uint32_t enable_64;
    uint64_t w_gu_stride;
    uint64_t s_gu_stride;
    uint64_t z_gu_stride;
    uint64_t w_dn_stride;
    uint64_t s_dn_stride;
    uint64_t z_dn_stride;
} moe_gpu_params;

typedef struct moe_tile_entry {
    uint32_t eid;
    uint32_t e_start;
    uint32_t m_off;
    uint32_t m_cnt;
} moe_tile_entry;

typedef struct moe_sort_params {
    uint32_t off_mb;
    uint32_t off_8;
    uint32_t off_16;
    uint32_t off_32;
    uint32_t off_64;
    uint32_t bn_mb_gu;
    uint32_t bn_mb_dn;
    uint32_t pad;
} moe_sort_params;

typedef struct moe_gemm64_params {
    uint32_t N;
    uint32_t K;
    uint32_t use_sorted_tok;
    uint32_t pad;
    uint64_t w_stride;
    uint64_t s_stride;
    uint64_t z_stride;
} moe_gemm64_params;

typedef struct moe_pipeline_set {
    _Atomic int built;
    id<MTLComputePipelineState> router_fast;
    id<MTLComputePipelineState> router_logits_m1;
    id<MTLComputePipelineState> router_topk_only;
    id<MTLComputePipelineState> dec_gu_1r;
    id<MTLComputePipelineState> dec_dn_fused_2r;
    id<MTLComputePipelineState> dec_dn_sep_u16;
    id<MTLComputePipelineState> combine_direct;
    id<MTLComputePipelineState> sort_multibucket;
    id<MTLComputePipelineState> grp_gu_mbatch;
    id<MTLComputePipelineState> grp_dn_mbatch;
    id<MTLComputePipelineState> grp_gu_8x32;
    id<MTLComputePipelineState> grp_dn_8x32;
    id<MTLComputePipelineState> grp_gu_16x32;
    id<MTLComputePipelineState> grp_dn_16x32;
    id<MTLComputePipelineState> grp_gu_32x32;
    id<MTLComputePipelineState> grp_dn_32x32;
    id<MTLComputePipelineState> grp_gemm_64x64;
    id<MTLComputePipelineState> swiglu_tiles64;
    id<MTLComputePipelineState> combine_sorted;
} moe_pipeline_set;

struct bm_moe_w4a16 {
    bm_moe_w4a16_desc desc;
    size_t router_bytes;
    size_t w_gu_expert_bytes;
    size_t s_gu_expert_count;
    size_t z_gu_expert_bytes;
    size_t w_dn_expert_bytes;
    size_t s_dn_expert_count;
    size_t z_dn_expert_bytes;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal_val;
    uint64_t last_gpu_sig;
    id<MTLBuffer> dummy_zeros;
    pthread_mutex_t lock;

    // Bound weight buffers (retained via ARC).
    id<MTLBuffer> w_router;
    id<MTLBuffer> w_gate;
    id<MTLBuffer> s_gate;
    id<MTLBuffer> z_gate;
    id<MTLBuffer> w_up;
    id<MTLBuffer> s_up;
    id<MTLBuffer> z_up;
    id<MTLBuffer> w_down;
    id<MTLBuffer> s_down;
    id<MTLBuffer> z_down;
    int weights_all_shared;

    // Compiled pipelines for this handle's (group_size, has_zeros).
    moe_pipeline_set pso;

    // GPU / unified shared scratch buffers sized for >= scratch_tokens.
    uint32_t scratch_tokens;
    id<MTLBuffer> sc_logits;
    id<MTLBuffer> sc_topk_ids;
    id<MTLBuffer> sc_topk_w;
    id<MTLBuffer> sc_mid;
    id<MTLBuffer> sc_mid_u;
    id<MTLBuffer> sc_dn;
    id<MTLBuffer> sc_stok;
    id<MTLBuffer> sc_inv;
    id<MTLBuffer> sc_tiles;
    id<MTLBuffer> sc_indirect;
    uint32_t tile_off_mb;
    uint32_t tile_off_8;
    uint32_t tile_off_16;
    uint32_t tile_off_32;
    uint32_t tile_off_64;
    uint32_t tile_cap_total;

    // Host scratch for BM_MOE_HETERO.
    uint32_t cpu_scratch_tokens;
    float *cpu_x_f32;
    float *cpu_wr_t_f32;
    float *cpu_logits_f32;
    uint16_t *cpu_x_tmp;
    uint16_t *cpu_g_tmp;
    uint16_t *cpu_u_tmp;
    uint32_t *cpu_ids;
    float *cpu_ws;
    uint32_t *cpu_stok;
    uint32_t *cpu_inv;

    // Adaptive GPU/CPU split state for BM_MOE_HETERO.
    double het_gpu_rate;
    double het_cpu_rate;
    double het_gpu_share;
    uint32_t het_calls;
    uint32_t het_last_tokens;
};

static const char moe_metal_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct moe_gpu_params {\n"
    "    uint M;\n"
    "    uint E;\n"
    "    uint K;\n"
    "    uint H;\n"
    "    uint I;\n"
    "    uint ng_h;\n"
    "    uint ng_i;\n"
    "    uint router_mode;\n"
    "    uint renorm;\n"
    "    uint enable_64;\n"
    "    ulong w_gu_stride;\n"
    "    ulong s_gu_stride;\n"
    "    ulong z_gu_stride;\n"
    "    ulong w_dn_stride;\n"
    "    ulong s_dn_stride;\n"
    "    ulong z_dn_stride;\n"
    "};\n"
    "\n"
    "struct moe_tile_entry {\n"
    "    uint eid;\n"
    "    uint e_start;\n"
    "    uint m_off;\n"
    "    uint m_cnt;\n"
    "};\n"
    "\n"
    "struct moe_sort_params {\n"
    "    uint off_mb;\n"
    "    uint off_8;\n"
    "    uint off_16;\n"
    "    uint off_32;\n"
    "    uint off_64;\n"
    "    uint bn_mb_gu;\n"
    "    uint bn_mb_dn;\n"
    "    uint pad;\n"
    "};\n"
    "\n"
    "struct moe_gemm64_params {\n"
    "    uint N;\n"
    "    uint K;\n"
    "    uint use_sorted_tok;\n"
    "    uint pad;\n"
    "    ulong w_stride;\n"
    "    ulong s_stride;\n"
    "    ulong z_stride;\n"
    "};\n"
    "\n"
    "static inline half load_zp_lin(device const uchar *zeros, ulong idx)\n"
    "{\n"
    "#if MOE_HAS_ZEROS\n"
    "    uchar b = zeros[idx >> 1];\n"
    "    return half((idx & 1ul) ? ((b >> 4) & 0xFu) : (b & 0xFu));\n"
    "#else\n"
    "    (void)zeros; (void)idx;\n"
    "    return half(0.0h);\n"
    "#endif\n"
    "}\n"
    "\n"
    "// Exact FP16 bit-unpack matching MPSGraph dequantizeTensor(UInt4) under\n"
    "// MTLMathModeSafe: (half)(scale * (half)(q - zp)).\n"
    "#define UNPACK8_TO_H2(w, b2, s2, q04, q15, q26, q37) \\\n"
    "    half2 q04 = (as_type<half2>(((w) & 0x000F000Fu) | 0x64006400u) + (b2)) * (s2); \\\n"
    "    half2 q15 = (as_type<half2>((((w) >> 4) & 0x000F000Fu) | 0x64006400u) + (b2)) * (s2); \\\n"
    "    half2 q26 = (as_type<half2>((((w) >> 8) & 0x000F000Fu) | 0x64006400u) + (b2)) * (s2); \\\n"
    "    half2 q37 = (as_type<half2>((((w) >> 12) & 0x000F000Fu) | 0x64006400u) + (b2)) * (s2);\n"
    "\n"
    "#define STORE8_RM(bs, ldb, kb, col, w, b2, s2) { \\\n"
    "    UNPACK8_TO_H2((w), (b2), (s2), q04_, q15_, q26_, q37_) \\\n"
    "    (bs)[((kb) + 0u) * (ldb) + (col)] = q04_.x; \\\n"
    "    (bs)[((kb) + 1u) * (ldb) + (col)] = q15_.x; \\\n"
    "    (bs)[((kb) + 2u) * (ldb) + (col)] = q26_.x; \\\n"
    "    (bs)[((kb) + 3u) * (ldb) + (col)] = q37_.x; \\\n"
    "    (bs)[((kb) + 4u) * (ldb) + (col)] = q04_.y; \\\n"
    "    (bs)[((kb) + 5u) * (ldb) + (col)] = q15_.y; \\\n"
    "    (bs)[((kb) + 6u) * (ldb) + (col)] = q26_.y; \\\n"
    "    (bs)[((kb) + 7u) * (ldb) + (col)] = q37_.y; }\n"
    "\n"
    "static inline float dot4_hf(half4 a, half4 w)\n"
    "{\n"
    "    return fma(float(a.x), float(w.x), float(a.y) * float(w.y)) +\n"
    "           fma(float(a.z), float(w.z), float(a.w) * float(w.w));\n"
    "}\n"
    "\n"
    "static inline float dot8_h(half4 a0, half4 a1, uint pk, half2 b2, half2 s2)\n"
    "{\n"
    "    UNPACK8_TO_H2(pk, b2, s2, q04, q15, q26, q37)\n"
    "    return dot4_hf(a0, half4(q04.x, q15.x, q26.x, q37.x)) +\n"
    "           dot4_hf(a1, half4(q04.y, q15.y, q26.y, q37.y));\n"
    "}\n"
    "\n"
    "static inline float silu_f32(float x)\n"
    "{\n"
    "    return x / (1.0f + exp(-x));\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 1. Router + Top-K Softmax (strict float32, deterministic min-id ties)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void moe_router_fast(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const half *wr [[buffer(1)]],\n"
    "    device uint *topk_ids [[buffer(2)]],\n"
    "    device float *topk_w [[buffer(3)]],\n"
    "    constant moe_gpu_params &p [[buffer(4)]],\n"
    "    uint m [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (m >= p.M) return;\n"
    "    threadgroup float vals[256];\n"
    "    threadgroup float sg_red[8];\n"
    "    threadgroup uint sg_idx[8];\n"
    "    threadgroup uint out_ids[16];\n"
    "    threadgroup float out_ws[16];\n"
    "    threadgroup float g_mx;\n"
    "    threadgroup float g_sm;\n"
    "    device const half4 *xp = (device const half4 *)(x + ulong(m) * p.H);\n"
    "    uint h4 = p.H >> 2;\n"
    "    for (uint e = sg; e < p.E; e += nsg) {\n"
    "        device const half4 *wp = (device const half4 *)(wr + ulong(e) * p.H);\n"
    "        float acc = 0.0f;\n"
    "        for (uint j = ti; j < h4; j += 32u) {\n"
    "            acc += dot4_hf(xp[j], wp[j]);\n"
    "        }\n"
    "        float s = simd_sum(acc);\n"
    "        if (ti == 0u) vals[e] = s;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float my_v = (tid < p.E) ? vals[tid] : -INFINITY;\n"
    "    if (p.router_mode == 0u) {\n"
    "        float mx = simd_max(my_v);\n"
    "        if (ti == 0u) sg_red[sg] = mx;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float b = (ti < nsg) ? sg_red[ti] : -INFINITY;\n"
    "            float r = simd_max(b);\n"
    "            if (ti == 0u) g_mx = r;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float ev = (tid < p.E) ? exp(my_v - g_mx) : 0.0f;\n"
    "        float sm = simd_sum(ev);\n"
    "        if (ti == 0u) sg_red[sg] = sm;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float b = (ti < nsg) ? sg_red[ti] : 0.0f;\n"
    "            float r = simd_sum(b);\n"
    "            if (ti == 0u) g_sm = r;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        my_v = (tid < p.E) ? (ev / g_sm) : -INFINITY;\n"
    "    }\n"
    "    bool alive = (tid < p.E);\n"
    "    for (uint s = 0u; s < p.K; s++) {\n"
    "        float cur = alive ? my_v : -INFINITY;\n"
    "        float smx = simd_max(cur);\n"
    "        uint best_ti = simd_min((alive && cur == smx) ? uint(tid) : 0xFFFFFFFFu);\n"
    "        if (ti == 0u) { sg_red[sg] = smx; sg_idx[sg] = best_ti; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float sv = (ti < nsg) ? sg_red[ti] : -INFINITY;\n"
    "            uint si = (ti < nsg) ? sg_idx[ti] : 0xFFFFFFFFu;\n"
    "            float gmx = simd_max(sv);\n"
    "            uint win = simd_min((ti < nsg && sv == gmx) ? si : 0xFFFFFFFFu);\n"
    "            if (ti == 0u) { out_ids[s] = win; out_ws[s] = gmx; }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (uint(tid) == out_ids[s]) alive = false;\n"
    "    }\n"
    "    if (tid < p.K) {\n"
    "        float w = out_ws[tid];\n"
    "        if (p.router_mode == 1u) {\n"
    "            float mx = out_ws[0];\n"
    "            for (uint s = 1u; s < p.K; s++) mx = max(mx, out_ws[s]);\n"
    "            float sm = 0.0f;\n"
    "            for (uint s = 0u; s < p.K; s++) sm += exp(out_ws[s] - mx);\n"
    "            w = exp(w - mx) / sm;\n"
    "        } else if (p.renorm != 0u) {\n"
    "            float sm = 0.0f;\n"
    "            for (uint s = 0u; s < p.K; s++) sm += out_ws[s];\n"
    "            w = (sm > 0.0f) ? (w / sm) : (1.0f / float(p.K));\n"
    "        }\n"
    "        ulong base = ulong(m) * p.K;\n"
    "        topk_ids[base + tid] = out_ids[tid];\n"
    "        topk_w[base + tid] = w;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void moe_router_logits_m1(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const half *wr [[buffer(1)]],\n"
    "    device float *logits_out [[buffer(2)]],\n"
    "    constant moe_gpu_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint e = tgid * uint(nsg) + uint(sg);\n"
    "    if (e >= p.E) return;\n"
    "    device const half4 *xp = (device const half4 *)x;\n"
    "    device const half4 *wp = (device const half4 *)(wr + ulong(e) * p.H);\n"
    "    uint h4 = p.H >> 2;\n"
    "    float acc = 0.0f;\n"
    "    for (uint j = ti; j < h4; j += 32u) acc += dot4_hf(xp[j], wp[j]);\n"
    "    float s = simd_sum(acc);\n"
    "    if (ti == 0u) logits_out[e] = s;\n"
    "}\n"
    "\n"
    "kernel void moe_router_topk_only(\n"
    "    device const float *logits_in [[buffer(0)]],\n"
    "    device uint *topk_ids [[buffer(1)]],\n"
    "    device float *topk_w [[buffer(2)]],\n"
    "    constant moe_gpu_params &p [[buffer(3)]],\n"
    "    uint m [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (m >= p.M) return;\n"
    "    threadgroup float sg_red[8];\n"
    "    threadgroup uint sg_idx[8];\n"
    "    threadgroup uint out_ids[16];\n"
    "    threadgroup float out_ws[16];\n"
    "    threadgroup float g_mx;\n"
    "    threadgroup float g_sm;\n"
    "    float my_v = (tid < p.E) ? logits_in[ulong(m) * p.E + tid] : -INFINITY;\n"
    "    if (p.router_mode == 0u) {\n"
    "        float mx = simd_max(my_v);\n"
    "        if (ti == 0u) sg_red[sg] = mx;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float r = simd_max((ti < nsg) ? sg_red[ti] : -INFINITY);\n"
    "            if (ti == 0u) g_mx = r;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float ev = (tid < p.E) ? exp(my_v - g_mx) : 0.0f;\n"
    "        float sm = simd_sum(ev);\n"
    "        if (ti == 0u) sg_red[sg] = sm;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float r = simd_sum((ti < nsg) ? sg_red[ti] : 0.0f);\n"
    "            if (ti == 0u) g_sm = r;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        my_v = (tid < p.E) ? (ev / g_sm) : -INFINITY;\n"
    "    }\n"
    "    bool alive = (tid < p.E);\n"
    "    for (uint s = 0u; s < p.K; s++) {\n"
    "        float cur = alive ? my_v : -INFINITY;\n"
    "        float smx = simd_max(cur);\n"
    "        uint best_ti = simd_min((alive && cur == smx) ? uint(tid) : 0xFFFFFFFFu);\n"
    "        if (ti == 0u) { sg_red[sg] = smx; sg_idx[sg] = best_ti; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float sv = (ti < nsg) ? sg_red[ti] : -INFINITY;\n"
    "            uint si = (ti < nsg) ? sg_idx[ti] : 0xFFFFFFFFu;\n"
    "            float gmx = simd_max(sv);\n"
    "            uint win = simd_min((ti < nsg && sv == gmx) ? si : 0xFFFFFFFFu);\n"
    "            if (ti == 0u) { out_ids[s] = win; out_ws[s] = gmx; }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (uint(tid) == out_ids[s]) alive = false;\n"
    "    }\n"
    "    if (tid < p.K) {\n"
    "        float w = out_ws[tid];\n"
    "        if (p.router_mode == 1u) {\n"
    "            float mx = out_ws[0];\n"
    "            for (uint s = 1u; s < p.K; s++) mx = max(mx, out_ws[s]);\n"
    "            float sm = 0.0f;\n"
    "            for (uint s = 0u; s < p.K; s++) sm += exp(out_ws[s] - mx);\n"
    "            w = exp(w - mx) / sm;\n"
    "        } else if (p.renorm != 0u) {\n"
    "            float sm = 0.0f;\n"
    "            for (uint s = 0u; s < p.K; s++) sm += out_ws[s];\n"
    "            w = (sm > 0.0f) ? (w / sm) : (1.0f / float(p.K));\n"
    "        }\n"
    "        topk_ids[ulong(m) * p.K + tid] = out_ids[tid];\n"
    "        topk_w[ulong(m) * p.K + tid] = w;\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 2. Decode M=1 Direct Kernels (zero gather, zero inactive dispatch)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void moe_dec_gu_1r(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const uchar *wg [[buffer(1)]],\n"
    "    device const half *sg_b [[buffer(2)]],\n"
    "    device const uchar *zg [[buffer(3)]],\n"
    "    device const uchar *wu [[buffer(4)]],\n"
    "    device const half *su_b [[buffer(5)]],\n"
    "    device const uchar *zu [[buffer(6)]],\n"
    "    device const uint *topk_ids [[buffer(7)]],\n"
    "    device half *mid [[buffer(8)]],\n"
    "    constant moe_gpu_params &p [[buffer(9)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint r0 = tgid.x * uint(nsg) + uint(sg);\n"
    "    if (r0 >= p.I) return;\n"
    "    uint slot = tgid.y;\n"
    "    uint eid = topk_ids[slot];\n"
    "    uint k = p.H, ng = p.ng_h;\n"
    "    ulong wstride = ulong(k >> 5);\n"
    "    device const uchar *wge = wg + ulong(eid) * p.w_gu_stride;\n"
    "    device const half *sge = sg_b + ulong(eid) * p.s_gu_stride;\n"
    "    device const uchar *zge = zg + ulong(eid) * p.z_gu_stride;\n"
    "    device const uchar *wue = wu + ulong(eid) * p.w_gu_stride;\n"
    "    device const half *sue = su_b + ulong(eid) * p.s_gu_stride;\n"
    "    device const uchar *zue = zu + ulong(eid) * p.z_gu_stride;\n"
    "    device const uint4 *wgp = (device const uint4 *)wge + ulong(r0) * wstride;\n"
    "    device const uint4 *wup = (device const uint4 *)wue + ulong(r0) * wstride;\n"
    "    device const half *sgp = sge + ulong(r0) * ng;\n"
    "    device const half *sup = sue + ulong(r0) * ng;\n"
    "    ulong zb = ulong(r0) * ng;\n"
    "    float g0 = 0.0f, u0 = 0.0f;\n"
    "    uint chunks = k >> 5;\n"
    "    for (uint idx = ti; idx < chunks; idx += 32u) {\n"
    "        uint ko = idx << 5;\n"
    "        uint grp = ko >> MOE_GS_SHIFT;\n"
    "        device const half4 *ap = (device const half4 *)(x + ko);\n"
    "        half4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];\n"
    "        half4 a4 = ap[4], a5 = ap[5], a6 = ap[6], a7 = ap[7];\n"
    "        {\n"
    "            uint4 pk = wgp[idx];\n"
    "            half2 s2 = half2(sgp[grp]);\n"
    "            half2 b2 = half2(-(1024.0h + load_zp_lin(zge, zb + grp)));\n"
    "            g0 += dot8_h(a0, a1, pk.x, b2, s2) + dot8_h(a2, a3, pk.y, b2, s2) +\n"
    "                  dot8_h(a4, a5, pk.z, b2, s2) + dot8_h(a6, a7, pk.w, b2, s2);\n"
    "        }\n"
    "        {\n"
    "            uint4 pk = wup[idx];\n"
    "            half2 s2 = half2(sup[grp]);\n"
    "            half2 b2 = half2(-(1024.0h + load_zp_lin(zue, zb + grp)));\n"
    "            u0 += dot8_h(a0, a1, pk.x, b2, s2) + dot8_h(a2, a3, pk.y, b2, s2) +\n"
    "                  dot8_h(a4, a5, pk.z, b2, s2) + dot8_h(a6, a7, pk.w, b2, s2);\n"
    "        }\n"
    "    }\n"
    "    float sg0 = simd_sum(g0), su0 = simd_sum(u0);\n"
    "    if (ti == 0u) {\n"
    "        mid[ulong(slot) * p.I + r0] = half(silu_f32(sg0) * su0);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void moe_dec_dn_fused_2r(\n"
    "    device const half *mid [[buffer(0)]],\n"
    "    device const uchar *wd [[buffer(1)]],\n"
    "    device const half *sd [[buffer(2)]],\n"
    "    device const uchar *zd [[buffer(3)]],\n"
    "    device const uint *topk_ids [[buffer(4)]],\n"
    "    device const float *topk_w [[buffer(5)]],\n"
    "    device half *out [[buffer(6)]],\n"
    "    constant moe_gpu_params &p [[buffer(7)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row0 = (tgid * uint(nsg) + uint(sg)) * 2u;\n"
    "    if (row0 >= p.H) return;\n"
    "    uint k = p.I, ng = p.ng_i;\n"
    "    ulong wstride = ulong(k >> 5);\n"
    "    uint r0 = row0, r1 = min(row0 + 1u, p.H - 1u);\n"
    "    uint chunks = k >> 5;\n"
    "    float out0 = 0.0f, out1 = 0.0f;\n"
    "    for (uint s = 0u; s < p.K; s++) {\n"
    "        uint eid = topk_ids[s];\n"
    "        float ws = topk_w[s];\n"
    "        device const half *ms = mid + ulong(s) * k;\n"
    "        device const uchar *wde = wd + ulong(eid) * p.w_dn_stride;\n"
    "        device const half *sde = sd + ulong(eid) * p.s_dn_stride;\n"
    "        device const uchar *zde = zd + ulong(eid) * p.z_dn_stride;\n"
    "        device const uint4 *wp0 = (device const uint4 *)wde + ulong(r0) * wstride;\n"
    "        device const uint4 *wp1 = (device const uint4 *)wde + ulong(r1) * wstride;\n"
    "        device const half *sp0 = sde + ulong(r0) * ng;\n"
    "        device const half *sp1 = sde + ulong(r1) * ng;\n"
    "        ulong zb0 = ulong(r0) * ng, zb1 = ulong(r1) * ng;\n"
    "        float a0_s = 0.0f, a1_s = 0.0f;\n"
    "        for (uint idx = ti; idx < chunks; idx += 32u) {\n"
    "            uint ko = idx << 5;\n"
    "            uint grp = ko >> MOE_GS_SHIFT;\n"
    "            device const half4 *ap = (device const half4 *)(ms + ko);\n"
    "            half4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];\n"
    "            half4 a4 = ap[4], a5 = ap[5], a6 = ap[6], a7 = ap[7];\n"
    "            {\n"
    "                uint4 pk = wp0[idx];\n"
    "                half2 s2 = half2(sp0[grp]);\n"
    "                half2 b2 = half2(-(1024.0h + load_zp_lin(zde, zb0 + grp)));\n"
    "                a0_s += dot8_h(a0, a1, pk.x, b2, s2) + dot8_h(a2, a3, pk.y, b2, s2) +\n"
    "                        dot8_h(a4, a5, pk.z, b2, s2) + dot8_h(a6, a7, pk.w, b2, s2);\n"
    "            }\n"
    "            {\n"
    "                uint4 pk = wp1[idx];\n"
    "                half2 s2 = half2(sp1[grp]);\n"
    "                half2 b2 = half2(-(1024.0h + load_zp_lin(zde, zb1 + grp)));\n"
    "                a1_s += dot8_h(a0, a1, pk.x, b2, s2) + dot8_h(a2, a3, pk.y, b2, s2) +\n"
    "                        dot8_h(a4, a5, pk.z, b2, s2) + dot8_h(a6, a7, pk.w, b2, s2);\n"
    "            }\n"
    "        }\n"
    "        out0 += ws * simd_sum(a0_s);\n"
    "        out1 += ws * simd_sum(a1_s);\n"
    "    }\n"
    "    if (ti == 0u) {\n"
    "        out[r0] = half(out0);\n"
    "        if (row0 + 1u < p.H) out[r1] = half(out1);\n"
    "    }\n"
    "}\n"
    "\n"
    "// High-wave M=1 Down for fine-grained small-I MoE (e.g. K=8, I=768).\n"
    "kernel void moe_dec_dn_sep_u16(\n"
    "    device const half *mid [[buffer(0)]],\n"
    "    device const uchar *wd [[buffer(1)]],\n"
    "    device const half *sd [[buffer(2)]],\n"
    "    device const uchar *zd [[buffer(3)]],\n"
    "    device const uint *topk_ids [[buffer(4)]],\n"
    "    device half *dn_out [[buffer(5)]],\n"
    "    constant moe_gpu_params &p [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row0 = (tgid.x * uint(nsg) + uint(sg)) * 2u;\n"
    "    if (row0 >= p.H) return;\n"
    "    uint s = tgid.y;\n"
    "    uint eid = topk_ids[s];\n"
    "    uint k = p.I, ng = p.ng_i;\n"
    "    ulong wstride = ulong(k >> 4);\n"
    "    uint r0 = row0, r1 = min(row0 + 1u, p.H - 1u);\n"
    "    uint chunks = k >> 4;\n"
    "    device const half *ms = mid + ulong(s) * k;\n"
    "    device const uchar *wde = wd + ulong(eid) * p.w_dn_stride;\n"
    "    device const half *sde = sd + ulong(eid) * p.s_dn_stride;\n"
    "    device const uchar *zde = zd + ulong(eid) * p.z_dn_stride;\n"
    "    device const uint2 *wp0 = (device const uint2 *)wde + ulong(r0) * wstride;\n"
    "    device const uint2 *wp1 = (device const uint2 *)wde + ulong(r1) * wstride;\n"
    "    device const half *sp0 = sde + ulong(r0) * ng;\n"
    "    device const half *sp1 = sde + ulong(r1) * ng;\n"
    "    ulong zb0 = ulong(r0) * ng, zb1 = ulong(r1) * ng;\n"
    "    float a0_s = 0.0f, a1_s = 0.0f;\n"
    "    for (uint idx = ti; idx < chunks; idx += 32u) {\n"
    "        uint ko = idx << 4;\n"
    "        uint grp = ko >> MOE_GS_SHIFT;\n"
    "        device const half4 *ap = (device const half4 *)(ms + ko);\n"
    "        half4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];\n"
    "        {\n"
    "            uint2 pk = wp0[idx];\n"
    "            half2 s2 = half2(sp0[grp]);\n"
    "            half2 b2 = half2(-(1024.0h + load_zp_lin(zde, zb0 + grp)));\n"
    "            a0_s += dot8_h(a0, a1, pk.x, b2, s2) + dot8_h(a2, a3, pk.y, b2, s2);\n"
    "        }\n"
    "        {\n"
    "            uint2 pk = wp1[idx];\n"
    "            half2 s2 = half2(sp1[grp]);\n"
    "            half2 b2 = half2(-(1024.0h + load_zp_lin(zde, zb1 + grp)));\n"
    "            a1_s += dot8_h(a0, a1, pk.x, b2, s2) + dot8_h(a2, a3, pk.y, b2, s2);\n"
    "        }\n"
    "    }\n"
    "    float v0 = simd_sum(a0_s), v1 = simd_sum(a1_s);\n"
    "    if (ti == 0u) {\n"
    "        ulong base = ulong(s) * p.H;\n"
    "        dn_out[base + r0] = half(v0);\n"
    "        if (row0 + 1u < p.H) dn_out[base + r1] = half(v1);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void moe_combine_direct(\n"
    "    device const half *dn_out [[buffer(0)]],\n"
    "    device const float *topk_w [[buffer(1)]],\n"
    "    device half *out [[buffer(2)]],\n"
    "    constant moe_gpu_params &p [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint h8 = p.H >> 3;\n"
    "    if (gid >= h8) return;\n"
    "    uint c = gid << 3;\n"
    "    float4 s0 = float4(0.0f), s1 = float4(0.0f);\n"
    "    for (uint s = 0u; s < p.K; s++) {\n"
    "        float w = topk_w[s];\n"
    "        vec<half, 8> v = *(device const vec<half, 8> *)(dn_out + ulong(s) * p.H + c);\n"
    "        s0 += w * float4(v[0], v[1], v[2], v[3]);\n"
    "        s1 += w * float4(v[4], v[5], v[6], v[7]);\n"
    "    }\n"
    "    *(device vec<half, 8> *)(out + c) =\n"
    "        vec<half, 8>(half(s0.x), half(s0.y), half(s0.z), half(s0.w),\n"
    "                     half(s1.x), half(s1.y), half(s1.z), half(s1.w));\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 3. Zero-Host-Sync GPU Counting-Sort + 5-Bucket Indirect Planner\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void moe_sort_multibucket(\n"
    "    device const uint *topk_ids [[buffer(0)]],\n"
    "    device uint *sorted_tok [[buffer(1)]],\n"
    "    device uint *inv_pos [[buffer(2)]],\n"
    "    device moe_tile_entry *tiles [[buffer(3)]],\n"
    "    device uint *indirect [[buffer(4)]],\n"
    "    constant moe_gpu_params &p [[buffer(5)]],\n"
    "    constant moe_sort_params &sp [[buffer(6)]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup atomic_uint cnt[256];\n"
    "    threadgroup atomic_uint cur[256];\n"
    "    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint n_tot = p.M * p.K;\n"
    "    for (uint i = tid; i < n_tot; i += 256u) {\n"
    "        atomic_fetch_add_explicit(&cnt[topk_ids[i]], 1u, memory_order_relaxed);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint acc = 0u;\n"
    "        uint n_mb = 0u, n_8 = 0u, n_16 = 0u, n_32 = 0u, n_64 = 0u;\n"
    "        for (uint e = 0u; e < p.E; e++) {\n"
    "            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);\n"
    "            atomic_store_explicit(&cur[e], acc, memory_order_relaxed);\n"
    "            uint mo = 0u, rem = c;\n"
    "            while (p.enable_64 != 0u && rem >= 48u) {\n"
    "                uint tk = min(64u, rem);\n"
    "                tiles[sp.off_64 + n_64++] = moe_tile_entry{e, acc, mo, tk};\n"
    "                mo += tk; rem -= tk;\n"
    "            }\n"
    "            while (rem >= 20u) {\n"
    "                uint tk = min(32u, rem);\n"
    "                tiles[sp.off_32 + n_32++] = moe_tile_entry{e, acc, mo, tk};\n"
    "                mo += tk; rem -= tk;\n"
    "            }\n"
    "            while (rem >= 9u) {\n"
    "                uint tk = min(16u, rem);\n"
    "                tiles[sp.off_16 + n_16++] = moe_tile_entry{e, acc, mo, tk};\n"
    "                mo += tk; rem -= tk;\n"
    "            }\n"
    "            while (rem >= 5u) {\n"
    "                uint tk = min(8u, rem);\n"
    "                tiles[sp.off_8 + n_8++] = moe_tile_entry{e, acc, mo, tk};\n"
    "                mo += tk; rem -= tk;\n"
    "            }\n"
    "            if (rem > 0u) {\n"
    "                tiles[sp.off_mb + n_mb++] = moe_tile_entry{e, acc, mo, rem};\n"
    "            }\n"
    "            acc += c;\n"
    "        }\n"
    "        // Indirect slots (4 uints / 16 bytes each):\n"
    "        // 0..4: GU buckets (mb, 8, 16, 32, 64)\n"
    "        // 5..9: DN buckets (mb, 8, 16, 32, 64)\n"
    "        // 10:   SwiGLU for bucket 64\n"
    "        uint g_mb = (p.I + sp.bn_mb_gu - 1u) / sp.bn_mb_gu;\n"
    "        uint d_mb = (p.H + sp.bn_mb_dn - 1u) / sp.bn_mb_dn;\n"
    "        uint g_32 = (p.I + 31u) / 32u, d_32 = (p.H + 31u) / 32u;\n"
    "        uint g_64 = (p.I + 63u) / 64u, d_64 = (p.H + 63u) / 64u;\n"
    "        uint sw_x = ((p.I >> 3) + 63u) / 64u;\n"
    "        indirect[0 * 4 + 0] = n_mb ? g_mb : 0u; indirect[0 * 4 + 1] = n_mb; indirect[0 * 4 + 2] = 1u;\n"
    "        indirect[1 * 4 + 0] = n_8  ? g_32 : 0u; indirect[1 * 4 + 1] = n_8;  indirect[1 * 4 + 2] = 1u;\n"
    "        indirect[2 * 4 + 0] = n_16 ? g_32 : 0u; indirect[2 * 4 + 1] = n_16; indirect[2 * 4 + 2] = 1u;\n"
    "        indirect[3 * 4 + 0] = n_32 ? g_32 : 0u; indirect[3 * 4 + 1] = n_32; indirect[3 * 4 + 2] = 1u;\n"
    "        indirect[4 * 4 + 0] = n_64;             indirect[4 * 4 + 1] = n_64 ? g_64 : 0u; indirect[4 * 4 + 2] = 1u;\n"
    "        indirect[5 * 4 + 0] = n_mb ? d_mb : 0u; indirect[5 * 4 + 1] = n_mb; indirect[5 * 4 + 2] = 1u;\n"
    "        indirect[6 * 4 + 0] = n_8  ? d_32 : 0u; indirect[6 * 4 + 1] = n_8;  indirect[6 * 4 + 2] = 1u;\n"
    "        indirect[7 * 4 + 0] = n_16 ? d_32 : 0u; indirect[7 * 4 + 1] = n_16; indirect[7 * 4 + 2] = 1u;\n"
    "        indirect[8 * 4 + 0] = n_32 ? d_32 : 0u; indirect[8 * 4 + 1] = n_32; indirect[8 * 4 + 2] = 1u;\n"
    "        indirect[9 * 4 + 0] = n_64;             indirect[9 * 4 + 1] = n_64 ? d_64 : 0u; indirect[9 * 4 + 2] = 1u;\n"
    "        indirect[10 * 4 + 0] = n_64 ? sw_x : 0u; indirect[10 * 4 + 1] = n_64; indirect[10 * 4 + 2] = 1u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = tid; i < n_tot; i += 256u) {\n"
    "        uint e = topk_ids[i];\n"
    "        uint pos = atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);\n"
    "        sorted_tok[pos] = i / p.K;\n"
    "        inv_pos[i] = pos;\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 4. Bucket 0 (1..4 tokens/tile): Expert-Grouped Multi-Token GEMV\n"
    "// ----------------------------------------------------------------------\n"
    "#define MB1_STEP8(pkg, pku, off) { \\\n"
    "    UNPACK8_TO_H2((pkg), bg, sg2, x04_, x15_, x26_, x37_) \\\n"
    "    UNPACK8_TO_H2((pku), bu, su2, y04_, y15_, y26_, y37_) \\\n"
    "    half4 v0_(x04_.x, x15_.x, x26_.x, x37_.x), v1_(x04_.y, x15_.y, x26_.y, x37_.y); \\\n"
    "    half4 u0_(y04_.x, y15_.x, y26_.x, y37_.x), u1_(y04_.y, y15_.y, y26_.y, y37_.y); \\\n"
    "    { half4 t0_ = ap0[(off)], t1_ = ap0[(off) + 1u]; g0 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); u0 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } \\\n"
    "    if (mc >= 2u) { half4 t0_ = ap1[(off)], t1_ = ap1[(off) + 1u]; g1 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); u1 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } \\\n"
    "    if (mc >= 3u) { half4 t0_ = ap2[(off)], t1_ = ap2[(off) + 1u]; g2 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); u2 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } \\\n"
    "    if (mc >= 4u) { half4 t0_ = ap3[(off)], t1_ = ap3[(off) + 1u]; g3 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); u3 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } }\n"
    "\n"
    "kernel void moe_grp_gu_mbatch(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const uchar *wg [[buffer(1)]],\n"
    "    device const half *sg_b [[buffer(2)]],\n"
    "    device const uchar *zg [[buffer(3)]],\n"
    "    device const uchar *wu [[buffer(4)]],\n"
    "    device const half *su_b [[buffer(5)]],\n"
    "    device const uchar *zu [[buffer(6)]],\n"
    "    device const uint *sorted_tok [[buffer(7)]],\n"
    "    device const moe_tile_entry *tiles [[buffer(8)]],\n"
    "    device half *mid_sorted [[buffer(9)]],\n"
    "    constant moe_gpu_params &p [[buffer(10)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint r0 = tgid.x * uint(nsg) + uint(sg);\n"
    "    if (r0 >= p.I) return;\n"
    "    moe_tile_entry te = tiles[tgid.y];\n"
    "    uint mc = te.m_cnt, eid = te.eid, k = p.H, ng = p.ng_h;\n"
    "    ulong wstride = ulong(k >> 5);\n"
    "    uint base_pos = te.e_start + te.m_off;\n"
    "    device const half *a0b = x + ulong(sorted_tok[base_pos + 0u]) * k;\n"
    "    device const half *a1b = x + ulong(sorted_tok[base_pos + min(1u, mc - 1u)]) * k;\n"
    "    device const half *a2b = x + ulong(sorted_tok[base_pos + min(2u, mc - 1u)]) * k;\n"
    "    device const half *a3b = x + ulong(sorted_tok[base_pos + min(3u, mc - 1u)]) * k;\n"
    "    device const uchar *wge = wg + ulong(eid) * p.w_gu_stride;\n"
    "    device const half *sge = sg_b + ulong(eid) * p.s_gu_stride;\n"
    "    device const uchar *zge = zg + ulong(eid) * p.z_gu_stride;\n"
    "    device const uchar *wue = wu + ulong(eid) * p.w_gu_stride;\n"
    "    device const half *sue = su_b + ulong(eid) * p.s_gu_stride;\n"
    "    device const uchar *zue = zu + ulong(eid) * p.z_gu_stride;\n"
    "    device const uint4 *wgp = (device const uint4 *)wge + ulong(r0) * wstride;\n"
    "    device const uint4 *wup = (device const uint4 *)wue + ulong(r0) * wstride;\n"
    "    device const half *sgp = sge + ulong(r0) * ng, *sup = sue + ulong(r0) * ng;\n"
    "    ulong zb = ulong(r0) * ng;\n"
    "    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;\n"
    "    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;\n"
    "    uint chunks = k >> 5;\n"
    "    for (uint idx = ti; idx < chunks; idx += 32u) {\n"
    "        uint ko = idx << 5, grp = ko >> MOE_GS_SHIFT;\n"
    "        uint4 pkg = wgp[idx], pku = wup[idx];\n"
    "        half2 sg2 = half2(sgp[grp]), bg = half2(-(1024.0h + load_zp_lin(zge, zb + grp)));\n"
    "        half2 su2 = half2(sup[grp]), bu = half2(-(1024.0h + load_zp_lin(zue, zb + grp)));\n"
    "        device const half4 *ap0 = (device const half4 *)(a0b + ko);\n"
    "        device const half4 *ap1 = (device const half4 *)(a1b + ko);\n"
    "        device const half4 *ap2 = (device const half4 *)(a2b + ko);\n"
    "        device const half4 *ap3 = (device const half4 *)(a3b + ko);\n"
    "        MB1_STEP8(pkg.x, pku.x, 0u)\n"
    "        MB1_STEP8(pkg.y, pku.y, 2u)\n"
    "        MB1_STEP8(pkg.z, pku.z, 4u)\n"
    "        MB1_STEP8(pkg.w, pku.w, 6u)\n"
    "    }\n"
    "    { float a = simd_sum(g0), b = simd_sum(u0); if (ti == 0u) mid_sorted[ulong(base_pos + 0u) * p.I + r0] = half(silu_f32(a) * b); }\n"
    "    if (mc >= 2u) { float a = simd_sum(g1), b = simd_sum(u1); if (ti == 0u) mid_sorted[ulong(base_pos + 1u) * p.I + r0] = half(silu_f32(a) * b); }\n"
    "    if (mc >= 3u) { float a = simd_sum(g2), b = simd_sum(u2); if (ti == 0u) mid_sorted[ulong(base_pos + 2u) * p.I + r0] = half(silu_f32(a) * b); }\n"
    "    if (mc >= 4u) { float a = simd_sum(g3), b = simd_sum(u3); if (ti == 0u) mid_sorted[ulong(base_pos + 3u) * p.I + r0] = half(silu_f32(a) * b); }\n"
    "}\n"
    "#undef MB1_STEP8\n"
    "\n"
    "#define MBD_STEP8(pk0, pk1, off) { \\\n"
    "    UNPACK8_TO_H2((pk0), b0, s0, x04_, x15_, x26_, x37_) \\\n"
    "    UNPACK8_TO_H2((pk1), b1, s1, y04_, y15_, y26_, y37_) \\\n"
    "    half4 v0_(x04_.x, x15_.x, x26_.x, x37_.x), v1_(x04_.y, x15_.y, x26_.y, x37_.y); \\\n"
    "    half4 u0_(y04_.x, y15_.x, y26_.x, y37_.x), u1_(y04_.y, y15_.y, y26_.y, y37_.y); \\\n"
    "    { half4 t0_ = ap0[(off)], t1_ = ap0[(off) + 1u]; a00 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); a10 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } \\\n"
    "    if (mc >= 2u) { half4 t0_ = ap1[(off)], t1_ = ap1[(off) + 1u]; a01 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); a11 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } \\\n"
    "    if (mc >= 3u) { half4 t0_ = ap2[(off)], t1_ = ap2[(off) + 1u]; a02 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); a12 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } \\\n"
    "    if (mc >= 4u) { half4 t0_ = ap3[(off)], t1_ = ap3[(off) + 1u]; a03 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); a13 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } }\n"
    "\n"
    "kernel void moe_grp_dn_mbatch(\n"
    "    device const half *mid_sorted [[buffer(0)]],\n"
    "    device const uchar *wd [[buffer(1)]],\n"
    "    device const half *sd [[buffer(2)]],\n"
    "    device const uchar *zd [[buffer(3)]],\n"
    "    device const moe_tile_entry *tiles [[buffer(4)]],\n"
    "    device half *dn_sorted [[buffer(5)]],\n"
    "    constant moe_gpu_params &p [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row0 = (tgid.x * uint(nsg) + uint(sg)) * 2u;\n"
    "    if (row0 >= p.H) return;\n"
    "    moe_tile_entry te = tiles[tgid.y];\n"
    "    uint mc = te.m_cnt, eid = te.eid, k = p.I, ng = p.ng_i;\n"
    "    ulong wstride = ulong(k >> 5);\n"
    "    uint r0 = row0, r1 = min(row0 + 1u, p.H - 1u);\n"
    "    uint base_pos = te.e_start + te.m_off;\n"
    "    device const half *a0b = mid_sorted + ulong(base_pos + 0u) * k;\n"
    "    device const half *a1b = mid_sorted + ulong(base_pos + min(1u, mc - 1u)) * k;\n"
    "    device const half *a2b = mid_sorted + ulong(base_pos + min(2u, mc - 1u)) * k;\n"
    "    device const half *a3b = mid_sorted + ulong(base_pos + min(3u, mc - 1u)) * k;\n"
    "    device const uchar *wde = wd + ulong(eid) * p.w_dn_stride;\n"
    "    device const half *sde = sd + ulong(eid) * p.s_dn_stride;\n"
    "    device const uchar *zde = zd + ulong(eid) * p.z_dn_stride;\n"
    "    device const uint4 *wp0 = (device const uint4 *)wde + ulong(r0) * wstride;\n"
    "    device const uint4 *wp1 = (device const uint4 *)wde + ulong(r1) * wstride;\n"
    "    device const half *sp0 = sde + ulong(r0) * ng, *sp1 = sde + ulong(r1) * ng;\n"
    "    ulong zb0 = ulong(r0) * ng, zb1 = ulong(r1) * ng;\n"
    "    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;\n"
    "    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;\n"
    "    uint chunks = k >> 5;\n"
    "    for (uint idx = ti; idx < chunks; idx += 32u) {\n"
    "        uint ko = idx << 5, grp = ko >> MOE_GS_SHIFT;\n"
    "        uint4 pk0 = wp0[idx], pk1 = wp1[idx];\n"
    "        half2 s0 = half2(sp0[grp]), b0 = half2(-(1024.0h + load_zp_lin(zde, zb0 + grp)));\n"
    "        half2 s1 = half2(sp1[grp]), b1 = half2(-(1024.0h + load_zp_lin(zde, zb1 + grp)));\n"
    "        device const half4 *ap0 = (device const half4 *)(a0b + ko);\n"
    "        device const half4 *ap1 = (device const half4 *)(a1b + ko);\n"
    "        device const half4 *ap2 = (device const half4 *)(a2b + ko);\n"
    "        device const half4 *ap3 = (device const half4 *)(a3b + ko);\n"
    "        MBD_STEP8(pk0.x, pk1.x, 0u)\n"
    "        MBD_STEP8(pk0.y, pk1.y, 2u)\n"
    "        MBD_STEP8(pk0.z, pk1.z, 4u)\n"
    "        MBD_STEP8(pk0.w, pk1.w, 6u)\n"
    "    }\n"
    "    { float t = simd_sum(a00), u = simd_sum(a10); if (ti == 0u) { dn_sorted[ulong(base_pos + 0u) * p.H + r0] = half(t); if (row0 + 1u < p.H) dn_sorted[ulong(base_pos + 0u) * p.H + r1] = half(u); } }\n"
    "    if (mc >= 2u) { float t = simd_sum(a01), u = simd_sum(a11); if (ti == 0u) { dn_sorted[ulong(base_pos + 1u) * p.H + r0] = half(t); if (row0 + 1u < p.H) dn_sorted[ulong(base_pos + 1u) * p.H + r1] = half(u); } }\n"
    "    if (mc >= 3u) { float t = simd_sum(a02), u = simd_sum(a12); if (ti == 0u) { dn_sorted[ulong(base_pos + 2u) * p.H + r0] = half(t); if (row0 + 1u < p.H) dn_sorted[ulong(base_pos + 2u) * p.H + r1] = half(u); } }\n"
    "    if (mc >= 4u) { float t = simd_sum(a03), u = simd_sum(a13); if (ti == 0u) { dn_sorted[ulong(base_pos + 3u) * p.H + r0] = half(t); if (row0 + 1u < p.H) dn_sorted[ulong(base_pos + 3u) * p.H + r1] = half(u); } }\n"
    "}\n"
    "#undef MBD_STEP8\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 5. Bucket 1 (5..8 tokens/tile): 8x32x64 Single-Stage Row-Major MMA\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void moe_grp_gu_8x32(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const uchar *wg [[buffer(1)]],\n"
    "    device const half *sg_b [[buffer(2)]],\n"
    "    device const uchar *zg [[buffer(3)]],\n"
    "    device const uchar *wu [[buffer(4)]],\n"
    "    device const half *su_b [[buffer(5)]],\n"
    "    device const uchar *zu [[buffer(6)]],\n"
    "    device const uint *sorted_tok [[buffer(7)]],\n"
    "    device const moe_tile_entry *tiles [[buffer(8)]],\n"
    "    device half *mid_sorted [[buffer(9)]],\n"
    "    constant moe_gpu_params &p [[buffer(10)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 8u, BN = 32u, BK = 64u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + 2u * BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *as_b = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bsg_b = as_b + BM * LDA;\n"
    "    threadgroup half *bsu_b = bsg_b + BK * LDB;\n"
    "    moe_tile_entry te = tiles[tgid.y];\n"
    "    uint col0 = tgid.x * BN, eid = te.eid;\n"
    "    uint ar = tid >> 3, ac = (tid & 7u) << 3;\n"
    "    uint r_w = tid >> 1, c_w = (tid & 1u) << 5;\n"
    "    uint w_row = col0 + r_w;\n"
    "    bool w_in = w_row < p.I;\n"
    "    uint k = p.H, ng = p.ng_h;\n"
    "    uint tok0 = (ar < te.m_cnt) ? sorted_tok[te.e_start + te.m_off + ar] : 0u;\n"
    "    device const uchar *wge = wg + ulong(eid) * p.w_gu_stride;\n"
    "    device const half *sge = sg_b + ulong(eid) * p.s_gu_stride;\n"
    "    device const uchar *zge = zg + ulong(eid) * p.z_gu_stride;\n"
    "    device const uchar *wue = wu + ulong(eid) * p.w_gu_stride;\n"
    "    device const half *sue = su_b + ulong(eid) * p.s_gu_stride;\n"
    "    device const uchar *zue = zu + ulong(eid) * p.z_gu_stride;\n"
    "    uint wrs = w_in ? w_row : 0u;\n"
    "    device const uint4 *wgp = (device const uint4 *)(wge + ulong(wrs) * (k >> 1));\n"
    "    device const uint4 *wup = (device const uint4 *)(wue + ulong(wrs) * (k >> 1));\n"
    "    device const half *sgp = sge + ulong(wrs) * ng, *sup = sue + ulong(wrs) * ng;\n"
    "    ulong zb = ulong(wrs) * ng;\n"
    "    simdgroup_matrix<float, 8, 8> g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        uint kc = k0 + ac;\n"
    "        *(threadgroup vec<half, 8> *)(as_b + ar * LDA + ac) =\n"
    "            (ar < te.m_cnt && kc < k) ? *(device const vec<half, 8> *)(x + ulong(tok0) * k + kc) : vec<half, 8>(0.0h);\n"
    "        uint kw = k0 + c_w;\n"
    "        if (w_in && kw < k) {\n"
    "            uint grp = kw >> MOE_GS_SHIFT;\n"
    "            half2 sg2 = half2(sgp[grp]), bg2 = half2(-(1024.0h + load_zp_lin(zge, zb + grp)));\n"
    "            half2 su2 = half2(sup[grp]), bu2 = half2(-(1024.0h + load_zp_lin(zue, zb + grp)));\n"
    "            uint4 pkg = wgp[kw >> 5], pku = wup[kw >> 5];\n"
    "            STORE8_RM(bsg_b, LDB, c_w + 0u, r_w, pkg.x, bg2, sg2)\n"
    "            STORE8_RM(bsg_b, LDB, c_w + 8u, r_w, pkg.y, bg2, sg2)\n"
    "            STORE8_RM(bsg_b, LDB, c_w + 16u, r_w, pkg.z, bg2, sg2)\n"
    "            STORE8_RM(bsg_b, LDB, c_w + 24u, r_w, pkg.w, bg2, sg2)\n"
    "            STORE8_RM(bsu_b, LDB, c_w + 0u, r_w, pku.x, bu2, su2)\n"
    "            STORE8_RM(bsu_b, LDB, c_w + 8u, r_w, pku.y, bu2, su2)\n"
    "            STORE8_RM(bsu_b, LDB, c_w + 16u, r_w, pku.z, bu2, su2)\n"
    "            STORE8_RM(bsu_b, LDB, c_w + 24u, r_w, pku.w, bu2, su2)\n"
    "        } else {\n"
    "            for (uint e = 0u; e < 32u; e++) {\n"
    "                bsg_b[(c_w + e) * LDB + r_w] = 0.0h;\n"
    "                bsu_b[(c_w + e) * LDB + r_w] = 0.0h;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup const half *bsg = bsg_b + sg * 16u, *bsu = bsu_b + sg * 16u;\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma, mb0, mb1;\n"
    "            simdgroup_load(ma, as_b + kk, LDA);\n"
    "            simdgroup_load(mb0, bsg + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bsg + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(g0, ma, mb0, g0);\n"
    "            simdgroup_multiply_accumulate(g1, ma, mb1, g1);\n"
    "            simdgroup_load(mb0, bsu + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bsu + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(u0, ma, mb0, u0);\n"
    "            simdgroup_multiply_accumulate(u1, ma, mb1, u1);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup float *cg = (threadgroup float *)smem_vec, *cu = cg + BM * CS;\n"
    "    simdgroup_store(g0, cg + sg * 16u, CS);\n"
    "    simdgroup_store(g1, cg + sg * 16u + 8u, CS);\n"
    "    simdgroup_store(u0, cu + sg * 16u, CS);\n"
    "    simdgroup_store(u1, cu + sg * 16u + 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid < 32u) {\n"
    "        uint lr = tid >> 2, lc = (tid & 3u) << 3;\n"
    "        if (lr < te.m_cnt && col0 + lc < p.I) {\n"
    "            threadgroup const float *eg = cg + lr * CS + lc, *eu = cu + lr * CS + lc;\n"
    "            vec<half, 8> v;\n"
    "            for (uint q = 0u; q < 8u; q++) v[q] = half(silu_f32(eg[q]) * eu[q]);\n"
    "            *(device vec<half, 8> *)(mid_sorted + ulong(te.e_start + te.m_off + lr) * p.I + col0 + lc) = v;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void moe_grp_dn_8x32(\n"
    "    device const half *mid_sorted [[buffer(0)]],\n"
    "    device const uchar *wd [[buffer(1)]],\n"
    "    device const half *sd [[buffer(2)]],\n"
    "    device const uchar *zd [[buffer(3)]],\n"
    "    device const moe_tile_entry *tiles [[buffer(4)]],\n"
    "    device half *dn_sorted [[buffer(5)]],\n"
    "    constant moe_gpu_params &p [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 8u, BN = 32u, BK = 64u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *as_b = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bs_b = as_b + BM * LDA;\n"
    "    moe_tile_entry te = tiles[tgid.y];\n"
    "    uint col0 = tgid.x * BN, eid = te.eid;\n"
    "    uint ar = tid >> 3, ac = (tid & 7u) << 3;\n"
    "    uint r_w = tid >> 1, c_w = (tid & 1u) << 5;\n"
    "    uint w_row = col0 + r_w;\n"
    "    bool w_in = w_row < p.H;\n"
    "    uint k = p.I, ng = p.ng_i;\n"
    "    device const uchar *wde = wd + ulong(eid) * p.w_dn_stride;\n"
    "    device const half *sde = sd + ulong(eid) * p.s_dn_stride;\n"
    "    device const uchar *zde = zd + ulong(eid) * p.z_dn_stride;\n"
    "    uint wrs = w_in ? w_row : 0u;\n"
    "    device const uint4 *wp = (device const uint4 *)(wde + ulong(wrs) * (k >> 1));\n"
    "    device const half *sp = sde + ulong(wrs) * ng;\n"
    "    ulong zb = ulong(wrs) * ng;\n"
    "    simdgroup_matrix<float, 8, 8> a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        uint kc = k0 + ac;\n"
    "        *(threadgroup vec<half, 8> *)(as_b + ar * LDA + ac) =\n"
    "            (ar < te.m_cnt && kc < k) ? *(device const vec<half, 8> *)(mid_sorted + ulong(te.e_start + te.m_off + ar) * k + kc) : vec<half, 8>(0.0h);\n"
    "        uint kw = k0 + c_w;\n"
    "        if (w_in && kw < k) {\n"
    "            uint grp = kw >> MOE_GS_SHIFT;\n"
    "            half2 s2 = half2(sp[grp]), b2 = half2(-(1024.0h + load_zp_lin(zde, zb + grp)));\n"
    "            uint4 pk = wp[kw >> 5];\n"
    "            STORE8_RM(bs_b, LDB, c_w + 0u, r_w, pk.x, b2, s2)\n"
    "            STORE8_RM(bs_b, LDB, c_w + 8u, r_w, pk.y, b2, s2)\n"
    "            STORE8_RM(bs_b, LDB, c_w + 16u, r_w, pk.z, b2, s2)\n"
    "            STORE8_RM(bs_b, LDB, c_w + 24u, r_w, pk.w, b2, s2)\n"
    "        } else {\n"
    "            for (uint e = 0u; e < 32u; e++) bs_b[(c_w + e) * LDB + r_w] = 0.0h;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup const half *bs = bs_b + sg * 16u;\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma, mb0, mb1;\n"
    "            simdgroup_load(ma, as_b + kk, LDA);\n"
    "            simdgroup_load(mb0, bs + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bs + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(a0, ma, mb0, a0);\n"
    "            simdgroup_multiply_accumulate(a1, ma, mb1, a1);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    simdgroup_store(a0, cblk + sg * 16u, CS);\n"
    "    simdgroup_store(a1, cblk + sg * 16u + 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid < 32u) {\n"
    "        uint lr = tid >> 2, lc = (tid & 3u) << 3;\n"
    "        if (lr < te.m_cnt && col0 + lc < p.H) {\n"
    "            threadgroup const float *e = cblk + lr * CS + lc;\n"
    "            *(device vec<half, 8> *)(dn_sorted + ulong(te.e_start + te.m_off + lr) * p.H + col0 + lc) =\n"
    "                vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                             half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 6. Bucket 2 (9..16 tokens/tile): 16x32x64 Single-Stage Row-Major MMA\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void moe_grp_gu_16x32(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const uchar *wg [[buffer(1)]],\n"
    "    device const half *sg_b [[buffer(2)]],\n"
    "    device const uchar *zg [[buffer(3)]],\n"
    "    device const uchar *wu [[buffer(4)]],\n"
    "    device const half *su_b [[buffer(5)]],\n"
    "    device const uchar *zu [[buffer(6)]],\n"
    "    device const uint *sorted_tok [[buffer(7)]],\n"
    "    device const moe_tile_entry *tiles [[buffer(8)]],\n"
    "    device half *mid_sorted [[buffer(9)]],\n"
    "    constant moe_gpu_params &p [[buffer(10)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 16u, BN = 32u, BK = 64u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + 2u * BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *as_b = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bsg_b = as_b + BM * LDA;\n"
    "    threadgroup half *bsu_b = bsg_b + BK * LDB;\n"
    "    moe_tile_entry te = tiles[tgid.y];\n"
    "    uint col0 = tgid.x * BN, eid = te.eid;\n"
    "    uint ar = tid >> 3, ac = (tid & 7u) << 3;\n"
    "    uint r_w = tid >> 1, c_w = (tid & 1u) << 5;\n"
    "    uint w_row = col0 + r_w;\n"
    "    bool w_in = w_row < p.I;\n"
    "    uint k = p.H, ng = p.ng_h;\n"
    "    uint tok0 = (ar < te.m_cnt) ? sorted_tok[te.e_start + te.m_off + ar] : 0u;\n"
    "    uint tok1 = (ar + 8u < te.m_cnt) ? sorted_tok[te.e_start + te.m_off + ar + 8u] : 0u;\n"
    "    device const uchar *wge = wg + ulong(eid) * p.w_gu_stride;\n"
    "    device const half *sge = sg_b + ulong(eid) * p.s_gu_stride;\n"
    "    device const uchar *zge = zg + ulong(eid) * p.z_gu_stride;\n"
    "    device const uchar *wue = wu + ulong(eid) * p.w_gu_stride;\n"
    "    device const half *sue = su_b + ulong(eid) * p.s_gu_stride;\n"
    "    device const uchar *zue = zu + ulong(eid) * p.z_gu_stride;\n"
    "    uint wrs = w_in ? w_row : 0u;\n"
    "    device const uint4 *wgp = (device const uint4 *)(wge + ulong(wrs) * (k >> 1));\n"
    "    device const uint4 *wup = (device const uint4 *)(wue + ulong(wrs) * (k >> 1));\n"
    "    device const half *sgp = sge + ulong(wrs) * ng, *sup = sue + ulong(wrs) * ng;\n"
    "    ulong zb = ulong(wrs) * ng;\n"
    "    simdgroup_matrix<float, 8, 8> g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        uint kc = k0 + ac;\n"
    "        *(threadgroup vec<half, 8> *)(as_b + ar * LDA + ac) =\n"
    "            (ar < te.m_cnt && kc < k) ? *(device const vec<half, 8> *)(x + ulong(tok0) * k + kc) : vec<half, 8>(0.0h);\n"
    "        *(threadgroup vec<half, 8> *)(as_b + (ar + 8u) * LDA + ac) =\n"
    "            (ar + 8u < te.m_cnt && kc < k) ? *(device const vec<half, 8> *)(x + ulong(tok1) * k + kc) : vec<half, 8>(0.0h);\n"
    "        uint kw = k0 + c_w;\n"
    "        if (w_in && kw < k) {\n"
    "            uint grp = kw >> MOE_GS_SHIFT;\n"
    "            half2 sg2 = half2(sgp[grp]), bg2 = half2(-(1024.0h + load_zp_lin(zge, zb + grp)));\n"
    "            half2 su2 = half2(sup[grp]), bu2 = half2(-(1024.0h + load_zp_lin(zue, zb + grp)));\n"
    "            uint4 pkg = wgp[kw >> 5], pku = wup[kw >> 5];\n"
    "            STORE8_RM(bsg_b, LDB, c_w + 0u, r_w, pkg.x, bg2, sg2)\n"
    "            STORE8_RM(bsg_b, LDB, c_w + 8u, r_w, pkg.y, bg2, sg2)\n"
    "            STORE8_RM(bsg_b, LDB, c_w + 16u, r_w, pkg.z, bg2, sg2)\n"
    "            STORE8_RM(bsg_b, LDB, c_w + 24u, r_w, pkg.w, bg2, sg2)\n"
    "            STORE8_RM(bsu_b, LDB, c_w + 0u, r_w, pku.x, bu2, su2)\n"
    "            STORE8_RM(bsu_b, LDB, c_w + 8u, r_w, pku.y, bu2, su2)\n"
    "            STORE8_RM(bsu_b, LDB, c_w + 16u, r_w, pku.z, bu2, su2)\n"
    "            STORE8_RM(bsu_b, LDB, c_w + 24u, r_w, pku.w, bu2, su2)\n"
    "        } else {\n"
    "            for (uint e = 0u; e < 32u; e++) {\n"
    "                bsg_b[(c_w + e) * LDB + r_w] = 0.0h;\n"
    "                bsu_b[(c_w + e) * LDB + r_w] = 0.0h;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup const half *bsg = bsg_b + sg * 16u, *bsu = bsu_b + sg * 16u;\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma0, ma1, mb0, mb1;\n"
    "            simdgroup_load(ma0, as_b + kk, LDA);\n"
    "            simdgroup_load(ma1, as_b + 8u * LDA + kk, LDA);\n"
    "            simdgroup_load(mb0, bsg + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bsg + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(g00, ma0, mb0, g00);\n"
    "            simdgroup_multiply_accumulate(g10, ma1, mb0, g10);\n"
    "            simdgroup_multiply_accumulate(g01, ma0, mb1, g01);\n"
    "            simdgroup_multiply_accumulate(g11, ma1, mb1, g11);\n"
    "            simdgroup_load(mb0, bsu + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bsu + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(u00, ma0, mb0, u00);\n"
    "            simdgroup_multiply_accumulate(u10, ma1, mb0, u10);\n"
    "            simdgroup_multiply_accumulate(u01, ma0, mb1, u01);\n"
    "            simdgroup_multiply_accumulate(u11, ma1, mb1, u11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup float *cg = (threadgroup float *)smem_vec, *cu = cg + BM * CS;\n"
    "    simdgroup_store(g00, cg + sg * 16u, CS);\n"
    "    simdgroup_store(g01, cg + sg * 16u + 8u, CS);\n"
    "    simdgroup_store(g10, cg + 8u * CS + sg * 16u, CS);\n"
    "    simdgroup_store(g11, cg + 8u * CS + sg * 16u + 8u, CS);\n"
    "    simdgroup_store(u00, cu + sg * 16u, CS);\n"
    "    simdgroup_store(u01, cu + sg * 16u + 8u, CS);\n"
    "    simdgroup_store(u10, cu + 8u * CS + sg * 16u, CS);\n"
    "    simdgroup_store(u11, cu + 8u * CS + sg * 16u + 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint lr = tid >> 2, lc = (tid & 3u) << 3;\n"
    "    if (lr < te.m_cnt && col0 + lc < p.I) {\n"
    "        threadgroup const float *eg = cg + lr * CS + lc, *eu = cu + lr * CS + lc;\n"
    "        vec<half, 8> v;\n"
    "        for (uint q = 0u; q < 8u; q++) v[q] = half(silu_f32(eg[q]) * eu[q]);\n"
    "        *(device vec<half, 8> *)(mid_sorted + ulong(te.e_start + te.m_off + lr) * p.I + col0 + lc) = v;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void moe_grp_dn_16x32(\n"
    "    device const half *mid_sorted [[buffer(0)]],\n"
    "    device const uchar *wd [[buffer(1)]],\n"
    "    device const half *sd [[buffer(2)]],\n"
    "    device const uchar *zd [[buffer(3)]],\n"
    "    device const moe_tile_entry *tiles [[buffer(4)]],\n"
    "    device half *dn_sorted [[buffer(5)]],\n"
    "    constant moe_gpu_params &p [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 16u, BN = 32u, BK = 64u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *as_b = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bs_b = as_b + BM * LDA;\n"
    "    moe_tile_entry te = tiles[tgid.y];\n"
    "    uint col0 = tgid.x * BN, eid = te.eid;\n"
    "    uint ar = tid >> 3, ac = (tid & 7u) << 3;\n"
    "    uint r_w = tid >> 1, c_w = (tid & 1u) << 5;\n"
    "    uint w_row = col0 + r_w;\n"
    "    bool w_in = w_row < p.H;\n"
    "    uint k = p.I, ng = p.ng_i;\n"
    "    device const uchar *wde = wd + ulong(eid) * p.w_dn_stride;\n"
    "    device const half *sde = sd + ulong(eid) * p.s_dn_stride;\n"
    "    device const uchar *zde = zd + ulong(eid) * p.z_dn_stride;\n"
    "    uint wrs = w_in ? w_row : 0u;\n"
    "    device const uint4 *wp = (device const uint4 *)(wde + ulong(wrs) * (k >> 1));\n"
    "    device const half *sp = sde + ulong(wrs) * ng;\n"
    "    ulong zb = ulong(wrs) * ng;\n"
    "    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        uint kc = k0 + ac;\n"
    "        *(threadgroup vec<half, 8> *)(as_b + ar * LDA + ac) =\n"
    "            (ar < te.m_cnt && kc < k) ? *(device const vec<half, 8> *)(mid_sorted + ulong(te.e_start + te.m_off + ar) * k + kc) : vec<half, 8>(0.0h);\n"
    "        *(threadgroup vec<half, 8> *)(as_b + (ar + 8u) * LDA + ac) =\n"
    "            (ar + 8u < te.m_cnt && kc < k) ? *(device const vec<half, 8> *)(mid_sorted + ulong(te.e_start + te.m_off + ar + 8u) * k + kc) : vec<half, 8>(0.0h);\n"
    "        uint kw = k0 + c_w;\n"
    "        if (w_in && kw < k) {\n"
    "            uint grp = kw >> MOE_GS_SHIFT;\n"
    "            half2 s2 = half2(sp[grp]), b2 = half2(-(1024.0h + load_zp_lin(zde, zb + grp)));\n"
    "            uint4 pk = wp[kw >> 5];\n"
    "            STORE8_RM(bs_b, LDB, c_w + 0u, r_w, pk.x, b2, s2)\n"
    "            STORE8_RM(bs_b, LDB, c_w + 8u, r_w, pk.y, b2, s2)\n"
    "            STORE8_RM(bs_b, LDB, c_w + 16u, r_w, pk.z, b2, s2)\n"
    "            STORE8_RM(bs_b, LDB, c_w + 24u, r_w, pk.w, b2, s2)\n"
    "        } else {\n"
    "            for (uint e = 0u; e < 32u; e++) bs_b[(c_w + e) * LDB + r_w] = 0.0h;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup const half *bs = bs_b + sg * 16u;\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma0, ma1, mb0, mb1;\n"
    "            simdgroup_load(ma0, as_b + kk, LDA);\n"
    "            simdgroup_load(ma1, as_b + 8u * LDA + kk, LDA);\n"
    "            simdgroup_load(mb0, bs + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bs + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);\n"
    "            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);\n"
    "            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);\n"
    "            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    simdgroup_store(a00, cblk + sg * 16u, CS);\n"
    "    simdgroup_store(a01, cblk + sg * 16u + 8u, CS);\n"
    "    simdgroup_store(a10, cblk + 8u * CS + sg * 16u, CS);\n"
    "    simdgroup_store(a11, cblk + 8u * CS + sg * 16u + 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint lr = tid >> 2, lc = (tid & 3u) << 3;\n"
    "    if (lr < te.m_cnt && col0 + lc < p.H) {\n"
    "        threadgroup const float *e = cblk + lr * CS + lc;\n"
    "        *(device vec<half, 8> *)(dn_sorted + ulong(te.e_start + te.m_off + lr) * p.H + col0 + lc) =\n"
    "            vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                         half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "    }\n"
    "}\n"
    "\n";
static const char moe_metal_source_b[] =
    "// ----------------------------------------------------------------------\n"
    "// 7. Bucket 3 (17..32 tokens/tile): 32x32x32 Single-Stage Row-Major MMA\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void moe_grp_gu_32x32(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const uchar *wg [[buffer(1)]],\n"
    "    device const half *sg_b [[buffer(2)]],\n"
    "    device const uchar *zg [[buffer(3)]],\n"
    "    device const uchar *wu [[buffer(4)]],\n"
    "    device const half *su_b [[buffer(5)]],\n"
    "    device const uchar *zu [[buffer(6)]],\n"
    "    device const uint *sorted_tok [[buffer(7)]],\n"
    "    device const moe_tile_entry *tiles [[buffer(8)]],\n"
    "    device half *mid_sorted [[buffer(9)]],\n"
    "    constant moe_gpu_params &p [[buffer(10)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 32u, BN = 32u, BK = 32u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + 2u * BK * LDB;\n"
    "    constexpr uint SMEM_B = (STAGE * 2u > 2u * BM * CS * 4u) ? (STAGE * 2u) : (2u * BM * CS * 4u);\n"
    "    threadgroup float4 smem_vec[(SMEM_B + 15u) / 16u];\n"
    "    threadgroup half *as_b = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bsg_b = as_b + BM * LDA;\n"
    "    threadgroup half *bsu_b = bsg_b + BK * LDB;\n"
    "    moe_tile_entry te = tiles[tgid.y];\n"
    "    uint col0 = tgid.x * BN, eid = te.eid;\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    simdgroup_matrix<float, 8, 8> g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    uint r_t = tid >> 2, c_t = (tid & 3u) << 3;\n"
    "    uint k = p.H, ng = p.ng_h;\n"
    "    bool a_in = r_t < te.m_cnt;\n"
    "    uint tok = a_in ? sorted_tok[te.e_start + te.m_off + r_t] : 0u;\n"
    "    uint w_row = col0 + r_t;\n"
    "    bool w_in = w_row < p.I;\n"
    "    device const half *ap = x + ulong(tok) * k + c_t;\n"
    "    device const uchar *wge = wg + ulong(eid) * p.w_gu_stride;\n"
    "    device const half *sge = sg_b + ulong(eid) * p.s_gu_stride;\n"
    "    device const uchar *zge = zg + ulong(eid) * p.z_gu_stride;\n"
    "    device const uchar *wue = wu + ulong(eid) * p.w_gu_stride;\n"
    "    device const half *sue = su_b + ulong(eid) * p.s_gu_stride;\n"
    "    device const uchar *zue = zu + ulong(eid) * p.z_gu_stride;\n"
    "    uint wrs = w_in ? w_row : 0u;\n"
    "    device const uchar *wgp = wge + ulong(wrs) * (k >> 1) + (c_t >> 1);\n"
    "    device const uchar *wup = wue + ulong(wrs) * (k >> 1) + (c_t >> 1);\n"
    "    device const half *sgp = sge + ulong(wrs) * ng, *sup = sue + ulong(wrs) * ng;\n"
    "    ulong zb = ulong(wrs) * ng;\n"
    "    half2 sg2 = w_in ? half2(sgp[0]) : half2(0.0h);\n"
    "    half2 bg2 = w_in ? half2(-(1024.0h + load_zp_lin(zge, zb))) : half2(-1024.0h);\n"
    "    half2 su2 = w_in ? half2(sup[0]) : half2(0.0h);\n"
    "    half2 bu2 = w_in ? half2(-(1024.0h + load_zp_lin(zue, zb))) : half2(-1024.0h);\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        *(threadgroup vec<half, 8> *)(as_b + r_t * LDA + c_t) =\n"
    "            a_in ? *(device const vec<half, 8> *)(ap + k0) : vec<half, 8>(0.0h);\n"
    "        if (w_in) {\n"
    "            if (k0 > 0u && (k0 & (MOE_GS - 1u)) == 0u) {\n"
    "                uint grp = k0 >> MOE_GS_SHIFT;\n"
    "                sg2 = half2(sgp[grp]); bg2 = half2(-(1024.0h + load_zp_lin(zge, zb + grp)));\n"
    "                su2 = half2(sup[grp]); bu2 = half2(-(1024.0h + load_zp_lin(zue, zb + grp)));\n"
    "            }\n"
    "            uint rwg = *(device const uint *)(wgp + (k0 >> 1));\n"
    "            uint rwu = *(device const uint *)(wup + (k0 >> 1));\n"
    "            STORE8_RM(bsg_b, LDB, c_t, r_t, rwg, bg2, sg2)\n"
    "            STORE8_RM(bsu_b, LDB, c_t, r_t, rwu, bu2, su2)\n"
    "        } else {\n"
    "            for (uint e = 0u; e < 8u; e++) {\n"
    "                bsg_b[(c_t + e) * LDB + r_t] = 0.0h;\n"
    "                bsu_b[(c_t + e) * LDB + r_t] = 0.0h;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup const half *as = as_b + sg_row * 16u * LDA;\n"
    "        threadgroup const half *bsg = bsg_b + sg_col * 16u;\n"
    "        threadgroup const half *bsu = bsu_b + sg_col * 16u;\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma0, ma1, mb0, mb1;\n"
    "            simdgroup_load(ma0, as + kk, LDA);\n"
    "            simdgroup_load(ma1, as + 8u * LDA + kk, LDA);\n"
    "            simdgroup_load(mb0, bsg + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bsg + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(g00, ma0, mb0, g00);\n"
    "            simdgroup_multiply_accumulate(g10, ma1, mb0, g10);\n"
    "            simdgroup_multiply_accumulate(g01, ma0, mb1, g01);\n"
    "            simdgroup_multiply_accumulate(g11, ma1, mb1, g11);\n"
    "            simdgroup_load(mb0, bsu + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bsu + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(u00, ma0, mb0, u00);\n"
    "            simdgroup_multiply_accumulate(u10, ma1, mb0, u10);\n"
    "            simdgroup_multiply_accumulate(u01, ma0, mb1, u01);\n"
    "            simdgroup_multiply_accumulate(u11, ma1, mb1, u11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup float *cg = (threadgroup float *)smem_vec, *cu = cg + BM * CS;\n"
    "    simdgroup_store(g00, cg + (sg_row * 16u + 0u) * CS + sg_col * 16u + 0u, CS);\n"
    "    simdgroup_store(g10, cg + (sg_row * 16u + 8u) * CS + sg_col * 16u + 0u, CS);\n"
    "    simdgroup_store(g01, cg + (sg_row * 16u + 0u) * CS + sg_col * 16u + 8u, CS);\n"
    "    simdgroup_store(g11, cg + (sg_row * 16u + 8u) * CS + sg_col * 16u + 8u, CS);\n"
    "    simdgroup_store(u00, cu + (sg_row * 16u + 0u) * CS + sg_col * 16u + 0u, CS);\n"
    "    simdgroup_store(u10, cu + (sg_row * 16u + 8u) * CS + sg_col * 16u + 0u, CS);\n"
    "    simdgroup_store(u01, cu + (sg_row * 16u + 0u) * CS + sg_col * 16u + 8u, CS);\n"
    "    simdgroup_store(u11, cu + (sg_row * 16u + 8u) * CS + sg_col * 16u + 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint lr = tid >> 2, lc = (tid & 3u) << 3;\n"
    "    if (lr < te.m_cnt && col0 + lc < p.I) {\n"
    "        threadgroup const float *eg = cg + lr * CS + lc, *eu = cu + lr * CS + lc;\n"
    "        vec<half, 8> v;\n"
    "        for (uint q = 0u; q < 8u; q++) v[q] = half(silu_f32(eg[q]) * eu[q]);\n"
    "        *(device vec<half, 8> *)(mid_sorted + ulong(te.e_start + te.m_off + lr) * p.I + col0 + lc) = v;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void moe_grp_dn_32x32(\n"
    "    device const half *mid_sorted [[buffer(0)]],\n"
    "    device const uchar *wd [[buffer(1)]],\n"
    "    device const half *sd [[buffer(2)]],\n"
    "    device const uchar *zd [[buffer(3)]],\n"
    "    device const moe_tile_entry *tiles [[buffer(4)]],\n"
    "    device half *dn_sorted [[buffer(5)]],\n"
    "    constant moe_gpu_params &p [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 32u, BN = 32u, BK = 32u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    constexpr uint SMEM_B = (STAGE * 2u > BM * CS * 4u) ? (STAGE * 2u) : (BM * CS * 4u);\n"
    "    threadgroup float4 smem_vec[(SMEM_B + 15u) / 16u];\n"
    "    threadgroup half *as_b = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bs_b = as_b + BM * LDA;\n"
    "    moe_tile_entry te = tiles[tgid.y];\n"
    "    uint col0 = tgid.x * BN, eid = te.eid;\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    uint r_t = tid >> 2, c_t = (tid & 3u) << 3;\n"
    "    uint k = p.I, ng = p.ng_i;\n"
    "    bool a_in = r_t < te.m_cnt;\n"
    "    uint w_row = col0 + r_t;\n"
    "    bool w_in = w_row < p.H;\n"
    "    device const half *ap = mid_sorted + ulong(a_in ? (te.e_start + te.m_off + r_t) : 0u) * k + c_t;\n"
    "    device const uchar *wde = wd + ulong(eid) * p.w_dn_stride;\n"
    "    device const half *sde = sd + ulong(eid) * p.s_dn_stride;\n"
    "    device const uchar *zde = zd + ulong(eid) * p.z_dn_stride;\n"
    "    uint wrs = w_in ? w_row : 0u;\n"
    "    device const uchar *wp = wde + ulong(wrs) * (k >> 1) + (c_t >> 1);\n"
    "    device const half *sp = sde + ulong(wrs) * ng;\n"
    "    ulong zb = ulong(wrs) * ng;\n"
    "    half2 s2 = w_in ? half2(sp[0]) : half2(0.0h);\n"
    "    half2 b2 = w_in ? half2(-(1024.0h + load_zp_lin(zde, zb))) : half2(-1024.0h);\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        *(threadgroup vec<half, 8> *)(as_b + r_t * LDA + c_t) =\n"
    "            a_in ? *(device const vec<half, 8> *)(ap + k0) : vec<half, 8>(0.0h);\n"
    "        if (w_in) {\n"
    "            if (k0 > 0u && (k0 & (MOE_GS - 1u)) == 0u) {\n"
    "                uint grp = k0 >> MOE_GS_SHIFT;\n"
    "                s2 = half2(sp[grp]); b2 = half2(-(1024.0h + load_zp_lin(zde, zb + grp)));\n"
    "            }\n"
    "            uint rw = *(device const uint *)(wp + (k0 >> 1));\n"
    "            STORE8_RM(bs_b, LDB, c_t, r_t, rw, b2, s2)\n"
    "        } else {\n"
    "            for (uint e = 0u; e < 8u; e++) bs_b[(c_t + e) * LDB + r_t] = 0.0h;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup const half *as = as_b + sg_row * 16u * LDA;\n"
    "        threadgroup const half *bs = bs_b + sg_col * 16u;\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma0, ma1, mb0, mb1;\n"
    "            simdgroup_load(ma0, as + kk, LDA);\n"
    "            simdgroup_load(ma1, as + 8u * LDA + kk, LDA);\n"
    "            simdgroup_load(mb0, bs + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bs + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);\n"
    "            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);\n"
    "            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);\n"
    "            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    simdgroup_store(acc00, cblk + (sg_row * 16u + 0u) * CS + sg_col * 16u + 0u, CS);\n"
    "    simdgroup_store(acc10, cblk + (sg_row * 16u + 8u) * CS + sg_col * 16u + 0u, CS);\n"
    "    simdgroup_store(acc01, cblk + (sg_row * 16u + 0u) * CS + sg_col * 16u + 8u, CS);\n"
    "    simdgroup_store(acc11, cblk + (sg_row * 16u + 8u) * CS + sg_col * 16u + 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint lr = tid >> 2, lc = (tid & 3u) << 3;\n"
    "    if (lr < te.m_cnt && col0 + lc < p.H) {\n"
    "        threadgroup const float *e = cblk + lr * CS + lc;\n"
    "        *(device vec<half, 8> *)(dn_sorted + ulong(te.e_start + te.m_off + lr) * p.H + col0 + lc) =\n"
    "            vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                         half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 8. Bucket 4 (>=48 tokens/tile): 64x64x32 Single-Stage Row-Major MMA\n"
    "//    with branch-free interior fast path and L2-friendly expert swizzle\n"
    "// ----------------------------------------------------------------------\n"
    "#define MUL_SLIM_64(as, bs, LDA, LDB) { \\\n"
    "    simdgroup_matrix<half, 8, 8> a0, a1, a2, a3, b0, b1; \\\n"
    "    simdgroup_load(a0, (as) + 0u * (LDA), (LDA)); simdgroup_load(a1, (as) + 8u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(a2, (as) + 16u * (LDA), (LDA)); simdgroup_load(a3, (as) + 24u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(b0, (bs) + 0u, (LDB)); simdgroup_load(b1, (bs) + 8u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]); simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]); simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]); \\\n"
    "    simdgroup_load(b0, (bs) + 16u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]); simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]); simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]); \\\n"
    "    simdgroup_load(b1, (bs) + 24u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][2], a0, b0, acc[0][2]); simdgroup_multiply_accumulate(acc[1][2], a1, b0, acc[1][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][2], a2, b0, acc[2][2]); simdgroup_multiply_accumulate(acc[3][2], a3, b0, acc[3][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][3], a0, b1, acc[0][3]); simdgroup_load(a0, (as) + 0u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][3], a1, b1, acc[1][3]); simdgroup_load(a1, (as) + 8u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][3], a2, b1, acc[2][3]); simdgroup_load(a2, (as) + 16u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][3], a3, b1, acc[3][3]); simdgroup_load(a3, (as) + 24u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_load(b0, (bs) + 8u * (LDB) + 0u, (LDB)); simdgroup_load(b1, (bs) + 8u * (LDB) + 8u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]); simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]); simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]); \\\n"
    "    simdgroup_load(b0, (bs) + 8u * (LDB) + 16u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]); simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]); simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]); \\\n"
    "    simdgroup_load(b1, (bs) + 8u * (LDB) + 24u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][2], a0, b0, acc[0][2]); simdgroup_multiply_accumulate(acc[1][2], a1, b0, acc[1][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][2], a2, b0, acc[2][2]); simdgroup_multiply_accumulate(acc[3][2], a3, b0, acc[3][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][3], a0, b1, acc[0][3]); simdgroup_multiply_accumulate(acc[1][3], a1, b1, acc[1][3]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][3], a2, b1, acc[2][3]); simdgroup_multiply_accumulate(acc[3][3], a3, b1, acc[3][3]); }\n"
    "\n"
    "kernel void moe_grp_gemm_64x64(\n"
    "    device const half *a_in_buf [[buffer(0)]],\n"
    "    device const uchar *w_all [[buffer(1)]],\n"
    "    device const half *s_all [[buffer(2)]],\n"
    "    device const uchar *z_all [[buffer(3)]],\n"
    "    device const uint *sorted_tok [[buffer(4)]],\n"
    "    device const moe_tile_entry *tiles [[buffer(5)]],\n"
    "    device half *c_sorted [[buffer(6)]],\n"
    "    constant moe_gemm64_params &gp [[buffer(7)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 64u, BN = 64u, BK = 32u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *as_b = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bs_b = as_b + BM * LDA;\n"
    "    moe_tile_entry te = tiles[tgid.x];\n"
    "    uint col0 = tgid.y * BN, eid = te.eid;\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    simdgroup_matrix<float, 8, 8> acc[4][4];\n"
    "    for (uint i = 0u; i < 4u; i++) {\n"
    "        for (uint j = 0u; j < 4u; j++) {\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        }\n"
    "    }\n"
    "    uint r_a = tid >> 1, c_a = (tid & 1u) * 16u;\n"
    "    uint N = gp.N, K = gp.K, ng = K >> MOE_GS_SHIFT;\n"
    "    bool inside_m = (te.m_cnt == BM);\n"
    "    bool inside_n = (col0 + BN <= N);\n"
    "    uint w_row = col0 + r_a;\n"
    "    device const uchar *we = w_all + ulong(eid) * gp.w_stride;\n"
    "    device const half *se = s_all + ulong(eid) * gp.s_stride;\n"
    "    device const uchar *ze = z_all + ulong(eid) * gp.z_stride;\n"
    "    if (inside_m && inside_n) {\n"
    "        uint a_row = gp.use_sorted_tok ? sorted_tok[te.e_start + te.m_off + r_a]\n"
    "                                       : (te.e_start + te.m_off + r_a);\n"
    "        device const half *ap = a_in_buf + ulong(a_row) * K + c_a;\n"
    "        device const uchar *wp = we + ulong(w_row) * (K >> 1) + (c_a >> 1);\n"
    "        device const half *sp = se + ulong(w_row) * ng;\n"
    "        ulong zb = ulong(w_row) * ng;\n"
    "        half2 s2 = half2(sp[0]);\n"
    "        half2 b2 = half2(-(1024.0h + load_zp_lin(ze, zb)));\n"
    "        for (uint k0 = 0u; k0 < K; k0 += BK) {\n"
    "            *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a) = *(device const vec<half, 8> *)(ap + k0);\n"
    "            *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a + 8u) = *(device const vec<half, 8> *)(ap + k0 + 8u);\n"
    "            if (k0 > 0u && (k0 & (MOE_GS - 1u)) == 0u) {\n"
    "                uint grp = k0 >> MOE_GS_SHIFT;\n"
    "                s2 = half2(sp[grp]);\n"
    "                b2 = half2(-(1024.0h + load_zp_lin(ze, zb + grp)));\n"
    "            }\n"
    "            uint2 pk = *(device const uint2 *)(wp + (k0 >> 1));\n"
    "            STORE8_RM(bs_b, LDB, c_a + 0u, r_a, pk.x, b2, s2)\n"
    "            STORE8_RM(bs_b, LDB, c_a + 8u, r_a, pk.y, b2, s2)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            MUL_SLIM_64(as_b + sg_row * 32u * LDA, bs_b + sg_col * 32u, LDA, LDB)\n"
    "            MUL_SLIM_64(as_b + sg_row * 32u * LDA + 16u, bs_b + 16u * LDB + sg_col * 32u, LDA, LDB)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    } else {\n"
    "        bool a_in = r_a < te.m_cnt, w_in = w_row < N;\n"
    "        uint a_row = a_in ? (gp.use_sorted_tok ? sorted_tok[te.e_start + te.m_off + r_a]\n"
    "                                               : (te.e_start + te.m_off + r_a))\n"
    "                          : 0u;\n"
    "        device const half *ap = a_in_buf + ulong(a_row) * K + c_a;\n"
    "        uint wrs = w_in ? w_row : 0u;\n"
    "        device const uchar *wp = we + ulong(wrs) * (K >> 1) + (c_a >> 1);\n"
    "        device const half *sp = se + ulong(wrs) * ng;\n"
    "        ulong zb = ulong(wrs) * ng;\n"
    "        half2 s2 = w_in ? half2(sp[0]) : half2(0.0h);\n"
    "        half2 b2 = w_in ? half2(-(1024.0h + load_zp_lin(ze, zb))) : half2(-1024.0h);\n"
    "        for (uint k0 = 0u; k0 < K; k0 += BK) {\n"
    "            if (a_in) {\n"
    "                *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a) = *(device const vec<half, 8> *)(ap + k0);\n"
    "                *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a + 8u) = *(device const vec<half, 8> *)(ap + k0 + 8u);\n"
    "            } else {\n"
    "                *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a) = vec<half, 8>(0.0h);\n"
    "                *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a + 8u) = vec<half, 8>(0.0h);\n"
    "            }\n"
    "            if (w_in) {\n"
    "                if (k0 > 0u && (k0 & (MOE_GS - 1u)) == 0u) {\n"
    "                    uint grp = k0 >> MOE_GS_SHIFT;\n"
    "                    s2 = half2(sp[grp]);\n"
    "                    b2 = half2(-(1024.0h + load_zp_lin(ze, zb + grp)));\n"
    "                }\n"
    "                uint2 pk = *(device const uint2 *)(wp + (k0 >> 1));\n"
    "                STORE8_RM(bs_b, LDB, c_a + 0u, r_a, pk.x, b2, s2)\n"
    "                STORE8_RM(bs_b, LDB, c_a + 8u, r_a, pk.y, b2, s2)\n"
    "            } else {\n"
    "                for (uint e = 0u; e < 16u; e++) bs_b[(c_a + e) * LDB + r_a] = 0.0h;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            MUL_SLIM_64(as_b + sg_row * 32u * LDA, bs_b + sg_col * 32u, LDA, LDB)\n"
    "            MUL_SLIM_64(as_b + sg_row * 32u * LDA + 16u, bs_b + 16u * LDB + sg_col * 32u, LDA, LDB)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    for (uint half_r = 0u; half_r < 2u; half_r++) {\n"
    "        if (sg_row == half_r) {\n"
    "            for (uint i = 0u; i < 4u; i++) {\n"
    "                for (uint j = 0u; j < 4u; j++) {\n"
    "                    simdgroup_store(acc[i][j], cblk + i * 8u * CS + sg_col * 32u + j * 8u, CS);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint rb = half_r * 32u;\n"
    "        for (uint idx = tid; idx < 32u * 8u; idx += 128u) {\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 3;\n"
    "            if (rb + lr < te.m_cnt && col0 + lc < N) {\n"
    "                threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                *(device vec<half, 8> *)(c_sorted + ulong(te.e_start + te.m_off + rb + lr) * N + col0 + lc) =\n"
    "                    vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                                 half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "#undef MUL_SLIM_64\n"
    "\n"
    "// SwiGLU restricted strictly to bucket-64 rows (leaves fused buckets untouched).\n"
    "kernel void moe_swiglu_tiles64(\n"
    "    device half *gate_mid [[buffer(0)]],\n"
    "    device const half *up_buf [[buffer(1)]],\n"
    "    device const moe_tile_entry *tiles [[buffer(2)]],\n"
    "    constant moe_gpu_params &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    moe_tile_entry te = tiles[tgid.y];\n"
    "    uint i8 = p.I >> 3;\n"
    "    uint c_base = tgid.x * 64u;\n"
    "    uint c_local = tid & 63u;\n"
    "    uint r_step = tid >> 6;\n"
    "    uint col8 = c_base + c_local;\n"
    "    if (col8 >= i8) return;\n"
    "    uint col = col8 << 3;\n"
    "    for (uint lr = r_step; lr < te.m_cnt; lr += 4u) {\n"
    "        ulong off = ulong(te.e_start + te.m_off + lr) * p.I + col;\n"
    "        vec<half, 8> gv = *(device const vec<half, 8> *)(gate_mid + off);\n"
    "        vec<half, 8> uv = *(device const vec<half, 8> *)(up_buf + off);\n"
    "        vec<half, 8> o;\n"
    "        for (uint q = 0u; q < 8u; q++) {\n"
    "            o[q] = half(silu_f32(float(gv[q])) * float(uv[q]));\n"
    "        }\n"
    "        *(device vec<half, 8> *)(gate_mid + off) = o;\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 9. Atomic-Free Deterministic Weighted Combine (strict float32)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void moe_combine_sorted(\n"
    "    device const half *dn_sorted [[buffer(0)]],\n"
    "    device const uint *inv_pos [[buffer(1)]],\n"
    "    device const float *topk_w [[buffer(2)]],\n"
    "    device half *out [[buffer(3)]],\n"
    "    constant moe_gpu_params &p [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint h8 = p.H >> 3;\n"
    "    ulong total = ulong(p.M) * h8;\n"
    "    if (ulong(gid) >= total) return;\n"
    "    uint m = gid / h8;\n"
    "    uint c = (gid - m * h8) << 3;\n"
    "    float4 s0 = float4(0.0f), s1 = float4(0.0f);\n"
    "    for (uint s = 0u; s < p.K; s++) {\n"
    "        uint pos = inv_pos[m * p.K + s];\n"
    "        float w = topk_w[m * p.K + s];\n"
    "        vec<half, 8> v = *(device const vec<half, 8> *)(dn_sorted + ulong(pos) * p.H + c);\n"
    "        s0 += w * float4(v[0], v[1], v[2], v[3]);\n"
    "        s1 += w * float4(v[4], v[5], v[6], v[7]);\n"
    "    }\n"
    "    *(device vec<half, 8> *)(out + ulong(m) * p.H + c) =\n"
    "        vec<half, 8>(half(s0.x), half(s0.y), half(s0.z), half(s0.w),\n"
    "                     half(s1.x), half(s1.y), half(s1.z), half(s1.w));\n"
    "}\n";

static pthread_once_t moe_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t moe_pcores = 1u;

static void detect_moe_pcores(void)
{
    uint32_t c = 0u;
    size_t sz = sizeof c;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &c, &sz, NULL, 0) != 0 ||
        c == 0u) {
        c = 1u;
    }
    if (c > 16u) {
        c = 16u;
    }
    moe_pcores = c;
}

static uint32_t get_moe_pcores(void)
{
    pthread_once(&moe_pcores_once, detect_moe_pcores);
    return moe_pcores;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    return __builtin_mul_overflow(a, b, out);
}

static inline int add_sz_ovf(size_t a, size_t b, size_t *out)
{
    return __builtin_add_overflow(a, b, out);
}

static inline float f16_bits_to_f32(uint16_t bits)
{
    _Float16 h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static uint32_t gs_shift(uint32_t group_size)
{
    switch (group_size) {
    case 32u:
        return 5u;
    case 64u:
        return 6u;
    case 128u:
        return 7u;
    default:
        return 0u;
    }
}

static int valid_exec_mode(bm_moe_exec_mode mode)
{
    return mode == BM_MOE_AUTO || mode == BM_MOE_GPU || mode == BM_MOE_HETERO;
}

static int buf_is_shared(id<MTLBuffer> buf, size_t need_bytes)
{
    return buf != nil && buf.storageMode != MTLStorageModePrivate &&
           buf.contents != NULL && buf.length >= need_bytes;
}

static int should_use_hetero(const bm_moe_w4a16_desc *d, uint32_t seq_len)
{
    if (!bm_sme_f16_present()) {
        return 0;
    }
    double avg_tok =
        ((double)seq_len * (double)d->top_k) / (double)d->num_experts;
    double avg_expert_flops =
        6.0 * avg_tok * (double)d->hidden * (double)d->inter;
    double active_flops =
        2.0 * (double)seq_len *
        ((double)d->hidden * (double)d->num_experts +
         (double)d->top_k * 3.0 * (double)d->hidden * (double)d->inter);
    return active_flops >= BM_MOE_HETERO_MIN_FLOPS &&
           avg_tok >= BM_MOE_HETERO_MIN_AVG_TOK &&
           avg_expert_flops >= BM_MOE_HETERO_MIN_EXPERT_FLOPS;
}

static void compute_tile_layout(uint32_t max_tokens, uint32_t E, uint32_t K,
                                uint32_t *off_mb, uint32_t *off_8,
                                uint32_t *off_16, uint32_t *off_32,
                                uint32_t *off_64, uint32_t *total_out)
{
    uint32_t n_tot = max_tokens * K;
    uint32_t cap_mb = E + 1u;
    uint32_t cap_8 = E + 1u;
    uint32_t cap_16 = E + 1u;
    uint32_t cap_32 = E * 2u + n_tot / 20u + 2u;
    uint32_t cap_64 = n_tot / 48u + E + 2u;
    *off_mb = 0u;
    *off_8 = *off_mb + cap_mb;
    *off_16 = *off_8 + cap_8;
    *off_32 = *off_16 + cap_16;
    *off_64 = *off_32 + cap_32;
    *total_out = *off_64 + cap_64;
}

bm_status bm_moe_w4a16_desc_check(const bm_moe_w4a16_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->num_experts == 0u || desc->num_experts > BM_MOE_MAX_EXPERTS) {
        return BM_ERR_ARG;
    }
    if (desc->top_k == 0u || desc->top_k > BM_MOE_MAX_TOP_K ||
        desc->top_k > desc->num_experts) {
        return BM_ERR_ARG;
    }
    if (!bm_qgemm_group_size_valid(desc->group_size)) {
        return BM_ERR_ARG;
    }
    if (desc->hidden < BM_MOE_MIN_DIM || desc->inter < BM_MOE_MIN_DIM) {
        return BM_ERR_ARG;
    }
    if ((desc->hidden % desc->group_size) != 0u ||
        (desc->inter % desc->group_size) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->has_zeros != 0 && desc->has_zeros != 1) {
        return BM_ERR_ARG;
    }
    if (desc->router_mode != BM_MOE_ROUTER_SOFTMAX_TOPK &&
        desc->router_mode != BM_MOE_ROUTER_TOPK_SOFTMAX) {
        return BM_ERR_ARG;
    }
    if (desc->renorm != 0 && desc->renorm != 1) {
        return BM_ERR_ARG;
    }

    const size_t E = desc->num_experts;
    const size_t H = desc->hidden;
    const size_t I = desc->inter;
    const uint32_t gs = desc->group_size;

    size_t r_b = 0u, wg_e = 0u, sg_e = 0u, zg_e = 0u;
    size_t wd_e = 0u, sd_e = 0u, zd_e = 0u;
    if (mul_sz_ovf(E, H, &r_b) || mul_sz_ovf(r_b, 2u, &r_b)) {
        return BM_ERR_RANGE;
    }
    wg_e = bm_qgemm_w_bytes(I, H);
    sg_e = bm_qgemm_scales_count(I, H, gs);
    zg_e = bm_qgemm_zeros_bytes(I, H, gs);
    wd_e = bm_qgemm_w_bytes(H, I);
    sd_e = bm_qgemm_scales_count(H, I, gs);
    zd_e = bm_qgemm_zeros_bytes(H, I, gs);
    if (wg_e == 0u || sg_e == 0u || zg_e == 0u || wd_e == 0u || sd_e == 0u ||
        zd_e == 0u) {
        return BM_ERR_RANGE;
    }
    size_t wg_b = 0u, sg_b = 0u, zg_b = 0u, wd_b = 0u, sd_b = 0u, zd_b = 0u;
    if (mul_sz_ovf(E, wg_e, &wg_b) || mul_sz_ovf(E, sg_e, &sg_b) ||
        mul_sz_ovf(sg_b, 2u, &sg_b) || mul_sz_ovf(E, zg_e, &zg_b) ||
        mul_sz_ovf(E, wd_e, &wd_b) || mul_sz_ovf(E, sd_e, &sd_b) ||
        mul_sz_ovf(sd_b, 2u, &sd_b) || mul_sz_ovf(E, zd_e, &zd_b)) {
        return BM_ERR_RANGE;
    }
    size_t gu_tot = 0u, dn_tot = 0u, tot = 0u;
    if (add_sz_ovf(wg_b, sg_b, &gu_tot) ||
        (desc->has_zeros && add_sz_ovf(gu_tot, zg_b, &gu_tot)) ||
        mul_sz_ovf(gu_tot, 2u, &gu_tot) || add_sz_ovf(wd_b, sd_b, &dn_tot) ||
        (desc->has_zeros && add_sz_ovf(dn_tot, zd_b, &dn_tot)) ||
        add_sz_ovf(r_b, gu_tot, &tot) || add_sz_ovf(tot, dn_tot, &tot)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_moe_w4a16_plan_make(const bm_moe_w4a16_desc *desc,
                                 uint32_t seq_len, bm_moe_w4a16_plan *plan_out)
{
    if (plan_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status status = bm_moe_w4a16_desc_check(desc);
    if (status != BM_OK) {
        return status;
    }
    if (seq_len == 0u) {
        return BM_ERR_ARG;
    }
    if (seq_len > BM_MOE_MAX_TOKENS) {
        return BM_ERR_RANGE;
    }

    const size_t E = desc->num_experts;
    const size_t K = desc->top_k;
    const size_t H = desc->hidden;
    const size_t I = desc->inter;
    const uint32_t gs = desc->group_size;

    size_t x_b = 0u, n_tot = 0u, mid_b = 0u, dn_b = 0u, lg_b = 0u;
    if (mul_sz_ovf((size_t)seq_len, H, &x_b) || mul_sz_ovf(x_b, 2u, &x_b) ||
        mul_sz_ovf((size_t)seq_len, K, &n_tot) || n_tot > UINT32_MAX ||
        mul_sz_ovf(n_tot, I, &mid_b) || mul_sz_ovf(mid_b, 2u, &mid_b) ||
        mul_sz_ovf(n_tot, H, &dn_b) || mul_sz_ovf(dn_b, 2u, &dn_b) ||
        mul_sz_ovf((size_t)seq_len, E, &lg_b) ||
        mul_sz_ovf(lg_b, sizeof(float), &lg_b)) {
        return BM_ERR_RANGE;
    }

    uint32_t omb, o8, o16, o32, o64, tcap;
    compute_tile_layout(seq_len, (uint32_t)E, (uint32_t)K, &omb, &o8, &o16,
                        &o32, &o64, &tcap);
    size_t meta_b = 0u, tile_b = 0u, sc_tot = 0u;
    if (mul_sz_ovf(n_tot, 16u, &meta_b) ||
        mul_sz_ovf((size_t)tcap, sizeof(moe_tile_entry), &tile_b) ||
        add_sz_ovf(lg_b, meta_b, &sc_tot) || add_sz_ovf(sc_tot, mid_b, &sc_tot) ||
        add_sz_ovf(sc_tot, mid_b, &sc_tot) || add_sz_ovf(sc_tot, dn_b, &sc_tot) ||
        add_sz_ovf(sc_tot, tile_b, &sc_tot) || add_sz_ovf(sc_tot, 256u, &sc_tot)) {
        return BM_ERR_RANGE;
    }

    size_t r_b = E * H * 2u;
    size_t wg_b = E * bm_qgemm_w_bytes(I, H);
    size_t sg_b = E * bm_qgemm_scales_count(I, H, gs) * 2u;
    size_t zg_b = desc->has_zeros ? (E * bm_qgemm_zeros_bytes(I, H, gs)) : 0u;
    size_t wd_b = E * bm_qgemm_w_bytes(H, I);
    size_t sd_b = E * bm_qgemm_scales_count(H, I, gs) * 2u;
    size_t zd_b = desc->has_zeros ? (E * bm_qgemm_zeros_bytes(H, I, gs)) : 0u;

    memset(plan_out, 0, sizeof *plan_out);
    plan_out->seq_len = seq_len;
    plan_out->use_decode_path = (seq_len == 1u) ? 1u : 0u;
    plan_out->recommend_hetero = should_use_hetero(desc, seq_len) ? 1u : 0u;
    plan_out->router_bytes = r_b;
    plan_out->gate_w_bytes = wg_b;
    plan_out->gate_s_bytes = sg_b;
    plan_out->gate_z_bytes = zg_b;
    plan_out->down_w_bytes = wd_b;
    plan_out->down_s_bytes = sd_b;
    plan_out->down_z_bytes = zd_b;
    plan_out->x_bytes = x_b;
    plan_out->out_bytes = x_b;
    plan_out->total_weight_bytes =
        r_b + 2u * (wg_b + sg_b + zg_b) + (wd_b + sd_b + zd_b);
    plan_out->scratch_bytes = sc_tot;
    plan_out->active_flops =
        2.0 * (double)seq_len *
        ((double)H * (double)E + (double)K * 3.0 * (double)H * (double)I);
    return BM_OK;
}

static bm_status wait_event_locked_or_free(id<MTLSharedEvent> ev,
                                           id<MTLCommandBuffer> cb,
                                           uint64_t sig, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        BOOL ok = [ev waitUntilSignaledValue:sig timeoutMS:BM_MOE_TIMEOUT_MS];
        if (ok) {
            [cb waitUntilCompleted];
        }
        if (!ok || cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        CFTimeInterval s = cb.GPUStartTime;
        CFTimeInterval e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
        return BM_OK;
    }
    uint64_t spin_until = bm_cpu_now_ns() + BM_MOE_SPIN_NS;
    BOOL ok = YES;
    while (ev.signaledValue < sig) {
        if (bm_cpu_now_ns() > spin_until) {
            ok = [ev waitUntilSignaledValue:sig timeoutMS:BM_MOE_TIMEOUT_MS];
            break;
        }
        __asm__ volatile("yield");
    }
    if (!ok || cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return BM_OK;
}

static void drain_prior_gpu_locked(bm_moe_w4a16 *moe)
{
    if (moe->last_gpu_sig > 0u && moe->event.signaledValue < moe->last_gpu_sig) {
        [moe->event waitUntilSignaledValue:moe->last_gpu_sig
                                 timeoutMS:BM_MOE_TIMEOUT_MS];
    }
}

static bm_status build_pipelines_locked(bm_moe_w4a16 *moe)
{
    if (atomic_load_explicit(&moe->pso.built, memory_order_relaxed) != 0) {
        return BM_OK;
    }
    bm_status status = BM_OK;
    @autoreleasepool {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        opts.preprocessorMacros = @{
            @"MOE_GS" : @(moe->desc.group_size),
            @"MOE_GS_SHIFT" : @(gs_shift(moe->desc.group_size)),
            @"MOE_HAS_ZEROS" : @(moe->desc.has_zeros ? 1 : 0),
        };
        NSString *src = [NSString stringWithFormat:@"%s%s", moe_metal_source,
                                                   moe_metal_source_b];
        NSError *err = nil;
        id<MTLLibrary> lib = [moe->device newLibraryWithSource:src
                                                       options:opts
                                                         error:&err];
        if (lib == nil) {
            return BM_ERR_METAL;
        }
        struct {
            NSString *name;
            id<MTLComputePipelineState> __strong *slot;
        } targets[19] = {
            {@"moe_router_fast", &moe->pso.router_fast},
            {@"moe_router_logits_m1", &moe->pso.router_logits_m1},
            {@"moe_router_topk_only", &moe->pso.router_topk_only},
            {@"moe_dec_gu_1r", &moe->pso.dec_gu_1r},
            {@"moe_dec_dn_fused_2r", &moe->pso.dec_dn_fused_2r},
            {@"moe_dec_dn_sep_u16", &moe->pso.dec_dn_sep_u16},
            {@"moe_combine_direct", &moe->pso.combine_direct},
            {@"moe_sort_multibucket", &moe->pso.sort_multibucket},
            {@"moe_grp_gu_mbatch", &moe->pso.grp_gu_mbatch},
            {@"moe_grp_dn_mbatch", &moe->pso.grp_dn_mbatch},
            {@"moe_grp_gu_8x32", &moe->pso.grp_gu_8x32},
            {@"moe_grp_dn_8x32", &moe->pso.grp_dn_8x32},
            {@"moe_grp_gu_16x32", &moe->pso.grp_gu_16x32},
            {@"moe_grp_dn_16x32", &moe->pso.grp_dn_16x32},
            {@"moe_grp_gu_32x32", &moe->pso.grp_gu_32x32},
            {@"moe_grp_dn_32x32", &moe->pso.grp_dn_32x32},
            {@"moe_grp_gemm_64x64", &moe->pso.grp_gemm_64x64},
            {@"moe_swiglu_tiles64", &moe->pso.swiglu_tiles64},
            {@"moe_combine_sorted", &moe->pso.combine_sorted},
        };
        for (int i = 0; i < 19; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:targets[i].name];
            if (fn == nil) {
                status = BM_ERR_METAL;
                break;
            }
            id<MTLComputePipelineState> p =
                [moe->device newComputePipelineStateWithFunction:fn error:&err];
            if (p == nil) {
                status = BM_ERR_METAL;
                break;
            }
            *(targets[i].slot) = p;
        }
        if (status != BM_OK) {
            for (int i = 0; i < 19; i++) {
                *(targets[i].slot) = nil;
            }
            return status;
        }
        atomic_store_explicit(&moe->pso.built, 1, memory_order_release);
    }
    return BM_OK;
}

static bm_status ensure_gpu_scratch_locked(bm_moe_w4a16 *moe,
                                           uint32_t num_tokens)
{
    if (moe->scratch_tokens >= num_tokens) {
        return BM_OK;
    }
    drain_prior_gpu_locked(moe);
    const size_t E = moe->desc.num_experts;
    const size_t K = moe->desc.top_k;
    const size_t H = moe->desc.hidden;
    const size_t I = moe->desc.inter;
    size_t n_tot = 0u, mid_b = 0u, dn_b = 0u, lg_b = 0u, u4_b = 0u;
    if (mul_sz_ovf((size_t)num_tokens, K, &n_tot) || n_tot > UINT32_MAX ||
        mul_sz_ovf(n_tot, I, &mid_b) || mul_sz_ovf(mid_b, 2u, &mid_b) ||
        mul_sz_ovf(n_tot, H, &dn_b) || mul_sz_ovf(dn_b, 2u, &dn_b) ||
        mul_sz_ovf((size_t)num_tokens, E, &lg_b) ||
        mul_sz_ovf(lg_b, sizeof(float), &lg_b) ||
        mul_sz_ovf(n_tot, sizeof(uint32_t), &u4_b)) {
        return BM_ERR_RANGE;
    }
    uint32_t omb, o8, o16, o32, o64, tcap;
    compute_tile_layout(num_tokens, (uint32_t)E, (uint32_t)K, &omb, &o8, &o16,
                        &o32, &o64, &tcap);
    size_t tile_b = 0u;
    if (mul_sz_ovf((size_t)tcap, sizeof(moe_tile_entry), &tile_b)) {
        return BM_ERR_RANGE;
    }
    MTLResourceOptions opt = MTLResourceStorageModeShared;
    id<MTLBuffer> b_lg = [moe->device newBufferWithLength:lg_b options:opt];
    id<MTLBuffer> b_ids = [moe->device newBufferWithLength:u4_b options:opt];
    id<MTLBuffer> b_w = [moe->device newBufferWithLength:u4_b options:opt];
    id<MTLBuffer> b_mid = [moe->device newBufferWithLength:mid_b options:opt];
    id<MTLBuffer> b_midu = [moe->device newBufferWithLength:mid_b options:opt];
    id<MTLBuffer> b_dn = [moe->device newBufferWithLength:dn_b options:opt];
    id<MTLBuffer> b_stok = [moe->device newBufferWithLength:u4_b options:opt];
    id<MTLBuffer> b_inv = [moe->device newBufferWithLength:u4_b options:opt];
    id<MTLBuffer> b_tiles = [moe->device newBufferWithLength:tile_b options:opt];
    id<MTLBuffer> b_ind = [moe->device newBufferWithLength:256u options:opt];
    if (!b_lg || !b_ids || !b_w || !b_mid || !b_midu || !b_dn || !b_stok ||
        !b_inv || !b_tiles || !b_ind) {
        return BM_ERR_MEMORY;
    }
    moe->sc_logits = b_lg;
    moe->sc_topk_ids = b_ids;
    moe->sc_topk_w = b_w;
    moe->sc_mid = b_mid;
    moe->sc_mid_u = b_midu;
    moe->sc_dn = b_dn;
    moe->sc_stok = b_stok;
    moe->sc_inv = b_inv;
    moe->sc_tiles = b_tiles;
    moe->sc_indirect = b_ind;
    moe->tile_off_mb = omb;
    moe->tile_off_8 = o8;
    moe->tile_off_16 = o16;
    moe->tile_off_32 = o32;
    moe->tile_off_64 = o64;
    moe->tile_cap_total = tcap;
    moe->scratch_tokens = num_tokens;
    return BM_OK;
}

static void free_cpu_scratch(bm_moe_w4a16 *moe)
{
    free(moe->cpu_x_f32);
    free(moe->cpu_wr_t_f32);
    free(moe->cpu_logits_f32);
    free(moe->cpu_x_tmp);
    free(moe->cpu_g_tmp);
    free(moe->cpu_u_tmp);
    free(moe->cpu_ids);
    free(moe->cpu_ws);
    free(moe->cpu_stok);
    free(moe->cpu_inv);
    moe->cpu_x_f32 = NULL;
    moe->cpu_wr_t_f32 = NULL;
    moe->cpu_logits_f32 = NULL;
    moe->cpu_x_tmp = NULL;
    moe->cpu_g_tmp = NULL;
    moe->cpu_u_tmp = NULL;
    moe->cpu_ids = NULL;
    moe->cpu_ws = NULL;
    moe->cpu_stok = NULL;
    moe->cpu_inv = NULL;
    moe->cpu_scratch_tokens = 0u;
}

static bm_status ensure_cpu_scratch_locked(bm_moe_w4a16 *moe,
                                           uint32_t num_tokens)
{
    if (moe->cpu_scratch_tokens >= num_tokens) {
        return BM_OK;
    }
    const size_t E = moe->desc.num_experts;
    const size_t K = moe->desc.top_k;
    const size_t H = moe->desc.hidden;
    const size_t I = moe->desc.inter;
    size_t n_tot = 0u, xf_b = 0u, wf_b = 0u, lg_b = 0u, xt_b = 0u, gt_b = 0u,
           u4_b = 0u;
    if (mul_sz_ovf((size_t)num_tokens, K, &n_tot) ||
        mul_sz_ovf((size_t)num_tokens, H, &xf_b) ||
        mul_sz_ovf(xf_b, sizeof(float), &xf_b) ||
        mul_sz_ovf(E, H, &wf_b) || mul_sz_ovf(wf_b, sizeof(float), &wf_b) ||
        mul_sz_ovf((size_t)num_tokens, E, &lg_b) ||
        mul_sz_ovf(lg_b, sizeof(float), &lg_b) ||
        mul_sz_ovf((size_t)num_tokens, H, &xt_b) ||
        mul_sz_ovf(xt_b, sizeof(uint16_t), &xt_b) ||
        mul_sz_ovf((size_t)num_tokens, I, &gt_b) ||
        mul_sz_ovf(gt_b, sizeof(uint16_t), &gt_b) ||
        mul_sz_ovf(n_tot, sizeof(uint32_t), &u4_b)) {
        return BM_ERR_RANGE;
    }
    float *xf = malloc(xf_b);
    float *wf = malloc(wf_b);
    float *lg = malloc(lg_b);
    uint16_t *xt = malloc(xt_b);
    uint16_t *gt = malloc(gt_b);
    uint16_t *ut = malloc(gt_b);
    uint32_t *ids = malloc(u4_b);
    float *ws = malloc(u4_b);
    uint32_t *stok = malloc(u4_b);
    uint32_t *inv = malloc(u4_b);
    if (!xf || !wf || !lg || !xt || !gt || !ut || !ids || !ws || !stok ||
        !inv) {
        free(xf);
        free(wf);
        free(lg);
        free(xt);
        free(gt);
        free(ut);
        free(ids);
        free(ws);
        free(stok);
        free(inv);
        return BM_ERR_MEMORY;
    }
    free_cpu_scratch(moe);
    moe->cpu_x_f32 = xf;
    moe->cpu_wr_t_f32 = wf;
    moe->cpu_logits_f32 = lg;
    moe->cpu_x_tmp = xt;
    moe->cpu_g_tmp = gt;
    moe->cpu_u_tmp = ut;
    moe->cpu_ids = ids;
    moe->cpu_ws = ws;
    moe->cpu_stok = stok;
    moe->cpu_inv = inv;
    moe->cpu_scratch_tokens = num_tokens;
    return BM_OK;
}

static moe_gpu_params make_gpu_params(const bm_moe_w4a16 *moe,
                                      uint32_t num_tokens)
{
    const bm_moe_w4a16_desc *d = &moe->desc;
    moe_gpu_params p = {
        .M = num_tokens,
        .E = d->num_experts,
        .K = d->top_k,
        .H = d->hidden,
        .I = d->inter,
        .ng_h = d->hidden / d->group_size,
        .ng_i = d->inter / d->group_size,
        .router_mode = (uint32_t)d->router_mode,
        .renorm = (uint32_t)(d->renorm ? 1u : 0u),
        .enable_64 = (d->inter >= 256u && d->hidden >= 256u) ? 1u : 0u,
        .w_gu_stride = (uint64_t)moe->w_gu_expert_bytes,
        .s_gu_stride = (uint64_t)moe->s_gu_expert_count,
        .z_gu_stride = (uint64_t)moe->z_gu_expert_bytes,
        .w_dn_stride = (uint64_t)moe->w_dn_expert_bytes,
        .s_dn_stride = (uint64_t)moe->s_dn_expert_count,
        .z_dn_stride = (uint64_t)moe->z_dn_expert_bytes,
    };
    return p;
}

static bm_status encode_gpu_locked(bm_moe_w4a16 *moe, id<MTLCommandBuffer> cb,
                                   uint32_t num_tokens, id<MTLBuffer> x_buf,
                                   id<MTLBuffer> out_buf)
{
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const bm_moe_w4a16_desc *d = &moe->desc;
    const moe_gpu_params pm = make_gpu_params(moe, num_tokens);
    id<MTLBuffer> zg = d->has_zeros ? moe->z_gate : moe->dummy_zeros;
    id<MTLBuffer> zu = d->has_zeros ? moe->z_up : moe->dummy_zeros;
    id<MTLBuffer> zd = d->has_zeros ? moe->z_down : moe->dummy_zeros;

    // 1. Router + Top-K Softmax
    if (num_tokens == 1u && d->num_experts >= 16u) {
        [enc setComputePipelineState:moe->pso.router_logits_m1];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:moe->w_router offset:0 atIndex:1];
        [enc setBuffer:moe->sc_logits offset:0 atIndex:2];
        [enc setBytes:&pm length:sizeof pm atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((d->num_experts + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:moe->pso.router_topk_only];
        [enc setBuffer:moe->sc_logits offset:0 atIndex:0];
        [enc setBuffer:moe->sc_topk_ids offset:0 atIndex:1];
        [enc setBuffer:moe->sc_topk_w offset:0 atIndex:2];
        [enc setBytes:&pm length:sizeof pm atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:moe->pso.router_fast];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:moe->w_router offset:0 atIndex:1];
        [enc setBuffer:moe->sc_topk_ids offset:0 atIndex:2];
        [enc setBuffer:moe->sc_topk_w offset:0 atIndex:3];
        [enc setBytes:&pm length:sizeof pm atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(num_tokens, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (num_tokens == 1u) {
        // 2a. M=1 Direct Decode: Fused Gate+Up+SwiGLU (1 dispatch)
        NSUInteger tg_gu = (d->inter >= 256u) ? 128u : 64u;
        uint32_t rpt_gu = (uint32_t)(tg_gu / 32u);
        [enc setComputePipelineState:moe->pso.dec_gu_1r];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:moe->w_gate offset:0 atIndex:1];
        [enc setBuffer:moe->s_gate offset:0 atIndex:2];
        [enc setBuffer:zg offset:0 atIndex:3];
        [enc setBuffer:moe->w_up offset:0 atIndex:4];
        [enc setBuffer:moe->s_up offset:0 atIndex:5];
        [enc setBuffer:zu offset:0 atIndex:6];
        [enc setBuffer:moe->sc_topk_ids offset:0 atIndex:7];
        [enc setBuffer:moe->sc_mid offset:0 atIndex:8];
        [enc setBytes:&pm length:sizeof pm atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(
                                      (d->inter + rpt_gu - 1u) / rpt_gu,
                                      d->top_k, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_gu, 1, 1)];

        // 2b. M=1 Down + Weighted-Combine (atomic-free!)
        if (d->top_k >= 4u && d->inter <= 2048u) {
            NSUInteger tg_dn = 64u;
            uint32_t rpt_dn = (uint32_t)(tg_dn / 16u);
            [enc setComputePipelineState:moe->pso.dec_dn_sep_u16];
            [enc setBuffer:moe->sc_mid offset:0 atIndex:0];
            [enc setBuffer:moe->w_down offset:0 atIndex:1];
            [enc setBuffer:moe->s_down offset:0 atIndex:2];
            [enc setBuffer:zd offset:0 atIndex:3];
            [enc setBuffer:moe->sc_topk_ids offset:0 atIndex:4];
            [enc setBuffer:moe->sc_dn offset:0 atIndex:5];
            [enc setBytes:&pm length:sizeof pm atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (d->hidden + rpt_dn - 1u) / rpt_dn,
                                          d->top_k, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_dn, 1, 1)];

            [enc setComputePipelineState:moe->pso.combine_direct];
            [enc setBuffer:moe->sc_dn offset:0 atIndex:0];
            [enc setBuffer:moe->sc_topk_w offset:0 atIndex:1];
            [enc setBuffer:out_buf offset:0 atIndex:2];
            [enc setBytes:&pm length:sizeof pm atIndex:3];
            NSUInteger h8 = d->hidden >> 3;
            [enc dispatchThreadgroups:MTLSizeMake((h8 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            NSUInteger tg_dn = (d->hidden >= 512u) ? 128u : 64u;
            uint32_t rpt_dn = (uint32_t)(tg_dn / 16u);
            [enc setComputePipelineState:moe->pso.dec_dn_fused_2r];
            [enc setBuffer:moe->sc_mid offset:0 atIndex:0];
            [enc setBuffer:moe->w_down offset:0 atIndex:1];
            [enc setBuffer:moe->s_down offset:0 atIndex:2];
            [enc setBuffer:zd offset:0 atIndex:3];
            [enc setBuffer:moe->sc_topk_ids offset:0 atIndex:4];
            [enc setBuffer:moe->sc_topk_w offset:0 atIndex:5];
            [enc setBuffer:out_buf offset:0 atIndex:6];
            [enc setBytes:&pm length:sizeof pm atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (d->hidden + rpt_dn - 1u) / rpt_dn, 1,
                                          1)
                threadsPerThreadgroup:MTLSizeMake(tg_dn, 1, 1)];
        }
        [enc endEncoding];
        return BM_OK;
    }

    // 3. M >= 2: Zero-Sync GPU Counting-Sort + 5-Bucket Indirect Dispatch
    NSUInteger tg_mb = (d->inter >= 256u && d->hidden >= 256u) ? 128u : 64u;
    moe_sort_params sp = {
        .off_mb = moe->tile_off_mb,
        .off_8 = moe->tile_off_8,
        .off_16 = moe->tile_off_16,
        .off_32 = moe->tile_off_32,
        .off_64 = moe->tile_off_64,
        .bn_mb_gu = (uint32_t)(tg_mb / 32u),
        .bn_mb_dn = (uint32_t)(tg_mb / 16u),
        .pad = 0u,
    };
    [enc setComputePipelineState:moe->pso.sort_multibucket];
    [enc setBuffer:moe->sc_topk_ids offset:0 atIndex:0];
    [enc setBuffer:moe->sc_stok offset:0 atIndex:1];
    [enc setBuffer:moe->sc_inv offset:0 atIndex:2];
    [enc setBuffer:moe->sc_tiles offset:0 atIndex:3];
    [enc setBuffer:moe->sc_indirect offset:0 atIndex:4];
    [enc setBytes:&pm length:sizeof pm atIndex:5];
    [enc setBytes:&sp length:sizeof sp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    const NSUInteger off_mb_b =
        (NSUInteger)moe->tile_off_mb * sizeof(moe_tile_entry);
    const NSUInteger off_8_b =
        (NSUInteger)moe->tile_off_8 * sizeof(moe_tile_entry);
    const NSUInteger off_16_b =
        (NSUInteger)moe->tile_off_16 * sizeof(moe_tile_entry);
    const NSUInteger off_32_b =
        (NSUInteger)moe->tile_off_32 * sizeof(moe_tile_entry);
    const NSUInteger off_64_b =
        (NSUInteger)moe->tile_off_64 * sizeof(moe_tile_entry);

    // Gate+Up+SwiGLU Buckets 0..3 (fused, zero Gate/Up intermediate DRAM!)
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:moe->w_gate offset:0 atIndex:1];
    [enc setBuffer:moe->s_gate offset:0 atIndex:2];
    [enc setBuffer:zg offset:0 atIndex:3];
    [enc setBuffer:moe->w_up offset:0 atIndex:4];
    [enc setBuffer:moe->s_up offset:0 atIndex:5];
    [enc setBuffer:zu offset:0 atIndex:6];
    [enc setBuffer:moe->sc_stok offset:0 atIndex:7];
    [enc setBuffer:moe->sc_mid offset:0 atIndex:9];
    [enc setBytes:&pm length:sizeof pm atIndex:10];

    [enc setComputePipelineState:moe->pso.grp_gu_mbatch];
    [enc setBuffer:moe->sc_tiles offset:off_mb_b atIndex:8];
    [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                           indirectBufferOffset:0u * 16u
                          threadsPerThreadgroup:MTLSizeMake(tg_mb, 1, 1)];

    [enc setComputePipelineState:moe->pso.grp_gu_8x32];
    [enc setBuffer:moe->sc_tiles offset:off_8_b atIndex:8];
    [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                           indirectBufferOffset:1u * 16u
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:moe->pso.grp_gu_16x32];
    [enc setBuffer:moe->sc_tiles offset:off_16_b atIndex:8];
    [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                           indirectBufferOffset:2u * 16u
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:moe->pso.grp_gu_32x32];
    [enc setBuffer:moe->sc_tiles offset:off_32_b atIndex:8];
    [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                           indirectBufferOffset:3u * 16u
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // Gate, Up, SwiGLU Bucket 4 (64x64x32 L2-swizzled)
    if (pm.enable_64 != 0u) {
        moe_gemm64_params gp_gu = {
            .N = d->inter,
            .K = d->hidden,
            .use_sorted_tok = 1u,
            .pad = 0u,
            .w_stride = (uint64_t)moe->w_gu_expert_bytes,
            .s_stride = (uint64_t)moe->s_gu_expert_count,
            .z_stride = (uint64_t)moe->z_gu_expert_bytes,
        };
        [enc setComputePipelineState:moe->pso.grp_gemm_64x64];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:moe->w_gate offset:0 atIndex:1];
        [enc setBuffer:moe->s_gate offset:0 atIndex:2];
        [enc setBuffer:zg offset:0 atIndex:3];
        [enc setBuffer:moe->sc_stok offset:0 atIndex:4];
        [enc setBuffer:moe->sc_tiles offset:off_64_b atIndex:5];
        [enc setBuffer:moe->sc_mid offset:0 atIndex:6];
        [enc setBytes:&gp_gu length:sizeof gp_gu atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                               indirectBufferOffset:4u * 16u
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setBuffer:moe->w_up offset:0 atIndex:1];
        [enc setBuffer:moe->s_up offset:0 atIndex:2];
        [enc setBuffer:zu offset:0 atIndex:3];
        [enc setBuffer:moe->sc_mid_u offset:0 atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                               indirectBufferOffset:4u * 16u
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:moe->pso.swiglu_tiles64];
        [enc setBuffer:moe->sc_mid offset:0 atIndex:0];
        [enc setBuffer:moe->sc_mid_u offset:0 atIndex:1];
        [enc setBuffer:moe->sc_tiles offset:off_64_b atIndex:2];
        [enc setBytes:&pm length:sizeof pm atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                               indirectBufferOffset:10u * 16u
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Down Buckets 0..3
    [enc setBuffer:moe->sc_mid offset:0 atIndex:0];
    [enc setBuffer:moe->w_down offset:0 atIndex:1];
    [enc setBuffer:moe->s_down offset:0 atIndex:2];
    [enc setBuffer:zd offset:0 atIndex:3];
    [enc setBuffer:moe->sc_dn offset:0 atIndex:5];
    [enc setBytes:&pm length:sizeof pm atIndex:6];

    [enc setComputePipelineState:moe->pso.grp_dn_mbatch];
    [enc setBuffer:moe->sc_tiles offset:off_mb_b atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                           indirectBufferOffset:5u * 16u
                          threadsPerThreadgroup:MTLSizeMake(tg_mb, 1, 1)];

    [enc setComputePipelineState:moe->pso.grp_dn_8x32];
    [enc setBuffer:moe->sc_tiles offset:off_8_b atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                           indirectBufferOffset:6u * 16u
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:moe->pso.grp_dn_16x32];
    [enc setBuffer:moe->sc_tiles offset:off_16_b atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                           indirectBufferOffset:7u * 16u
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:moe->pso.grp_dn_32x32];
    [enc setBuffer:moe->sc_tiles offset:off_32_b atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                           indirectBufferOffset:8u * 16u
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // Down Bucket 4 (64x64x32)
    if (pm.enable_64 != 0u) {
        moe_gemm64_params gp_dn = {
            .N = d->hidden,
            .K = d->inter,
            .use_sorted_tok = 0u,
            .pad = 0u,
            .w_stride = (uint64_t)moe->w_dn_expert_bytes,
            .s_stride = (uint64_t)moe->s_dn_expert_count,
            .z_stride = (uint64_t)moe->z_dn_expert_bytes,
        };
        [enc setComputePipelineState:moe->pso.grp_gemm_64x64];
        [enc setBuffer:moe->sc_mid offset:0 atIndex:0];
        [enc setBuffer:moe->w_down offset:0 atIndex:1];
        [enc setBuffer:moe->s_down offset:0 atIndex:2];
        [enc setBuffer:zd offset:0 atIndex:3];
        [enc setBuffer:moe->sc_stok offset:0 atIndex:4];
        [enc setBuffer:moe->sc_tiles offset:off_64_b atIndex:5];
        [enc setBuffer:moe->sc_dn offset:0 atIndex:6];
        [enc setBytes:&gp_dn length:sizeof gp_dn atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe->sc_indirect
                               indirectBufferOffset:9u * 16u
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // 4. Atomic-Free Deterministic Weighted Combine
    [enc setComputePipelineState:moe->pso.combine_sorted];
    [enc setBuffer:moe->sc_dn offset:0 atIndex:0];
    [enc setBuffer:moe->sc_inv offset:0 atIndex:1];
    [enc setBuffer:moe->sc_topk_w offset:0 atIndex:2];
    [enc setBuffer:out_buf offset:0 atIndex:3];
    [enc setBytes:&pm length:sizeof pm atIndex:4];
    NSUInteger nvec = (NSUInteger)num_tokens * (d->hidden >> 3);
    [enc dispatchThreadgroups:MTLSizeMake((nvec + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// CPU NEON + SME2 Helpers for Whole-Machine Hybrid Execution (BM_MOE_HETERO)
// ---------------------------------------------------------------------------

typedef struct cpu_router_ctx {
    const uint16_t *x;
    const uint16_t *wr;
    float *logits;
    uint32_t M;
    uint32_t E;
    uint32_t H;
    uint32_t parts;
} cpu_router_ctx;

static void cpu_router_neon_part(void *vctx, uint32_t chunk)
{
    const cpu_router_ctx *c = vctx;
    uint32_t chunks = c->parts;
    uint32_t m0 = (uint32_t)(((uint64_t)c->M * chunk) / chunks);
    uint32_t m1 = (uint32_t)(((uint64_t)c->M * (chunk + 1u)) / chunks);
    const uint32_t E = c->E;
    const uint32_t H = c->H;
    for (uint32_t m = m0; m < m1; m++) {
        const __fp16 *xp = (const __fp16 *)(c->x + (size_t)m * H);
        float *lp = c->logits + (size_t)m * E;
        for (uint32_t e = 0u; e < E; e++) {
            const __fp16 *wp = (const __fp16 *)(c->wr + (size_t)e * H);
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 16u <= H; j += 16u) {
                float16x8_t x0 = vld1q_f16(xp + j);
                float16x8_t x1 = vld1q_f16(xp + j + 8u);
                float16x8_t w0 = vld1q_f16(wp + j);
                float16x8_t w1 = vld1q_f16(wp + j + 8u);
                a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(x0)),
                               vcvt_f32_f16(vget_low_f16(w0)));
                a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(x0)),
                               vcvt_f32_f16(vget_high_f16(w0)));
                a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(x1)),
                               vcvt_f32_f16(vget_low_f16(w1)));
                a3 = vfmaq_f32(a3, vcvt_f32_f16(vget_high_f16(x1)),
                               vcvt_f32_f16(vget_high_f16(w1)));
            }
            float32x4_t sum = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
            float acc = vaddvq_f32(sum);
            for (; j < H; j++) {
                acc += (float)xp[j] * (float)wp[j];
            }
            lp[e] = acc;
        }
    }
}

typedef struct cpu_f16_to_f32_ctx {
    const uint16_t *src;
    float *dst;
    size_t count;
    uint32_t parts;
} cpu_f16_to_f32_ctx;

static void cpu_f16_to_f32_part(void *vctx, uint32_t chunk)
{
    const cpu_f16_to_f32_ctx *c = vctx;
    uint32_t chunks = c->parts;
    size_t i0 = ((c->count * chunk) / chunks) & ~(size_t)7u;
    size_t i1 = (chunk + 1u == chunks)
                    ? c->count
                    : (((c->count * (chunk + 1u)) / chunks) & ~(size_t)7u);
    const __fp16 *sp = (const __fp16 *)c->src;
    size_t i = i0;
    for (; i + 8u <= i1; i += 8u) {
        float16x8_t v = vld1q_f16(sp + i);
        vst1q_f32(c->dst + i, vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(c->dst + i + 4u, vcvt_f32_f16(vget_high_f16(v)));
    }
    for (; i < i1; i++) {
        c->dst[i] = (float)sp[i];
    }
}

typedef struct cpu_swiglu_ctx {
    uint16_t *gate;
    const uint16_t *up;
    size_t count;
    uint32_t parts;
} cpu_swiglu_ctx;

static void cpu_swiglu_sme_part(void *vctx, uint32_t chunk)
{
    const cpu_swiglu_ctx *c = vctx;
    uint32_t chunks = c->parts;
    size_t i0 = ((c->count * chunk) / chunks) & ~(size_t)7u;
    size_t i1 = (chunk + 1u == chunks)
                    ? c->count
                    : (((c->count * (chunk + 1u)) / chunks) & ~(size_t)7u);
    if (i1 > i0) {
        (void)bm_cpu_swiglu(c->gate + i0, c->up + i0, c->gate + i0,
                            (uint64_t)(i1 - i0), BM_MLOPS_F16, 1u);
    }
}

typedef struct cpu_combine_ctx {
    const uint16_t *dn_sorted;
    const uint32_t *inv_pos;
    const float *topk_w;
    uint16_t *out;
    uint32_t M;
    uint32_t K;
    uint32_t H;
    uint32_t parts;
} cpu_combine_ctx;

static void cpu_combine_neon_part(void *vctx, uint32_t chunk)
{
    const cpu_combine_ctx *c = vctx;
    uint32_t chunks = c->parts;
    uint32_t m0 = (uint32_t)(((uint64_t)c->M * chunk) / chunks);
    uint32_t m1 = (uint32_t)(((uint64_t)c->M * (chunk + 1u)) / chunks);
    const uint32_t K = c->K;
    const uint32_t H = c->H;
    for (uint32_t m = m0; m < m1; m++) {
        __fp16 *op = (__fp16 *)(c->out + (size_t)m * H);
        const uint32_t *ip = c->inv_pos + (size_t)m * K;
        const float *wp = c->topk_w + (size_t)m * K;
        uint32_t h = 0u;
        for (; h + 8u <= H; h += 8u) {
            float32x4_t s0 = vdupq_n_f32(0.0f);
            float32x4_t s1 = vdupq_n_f32(0.0f);
            for (uint32_t s = 0u; s < K; s++) {
                const __fp16 *dp =
                    (const __fp16 *)(c->dn_sorted + (size_t)ip[s] * H + h);
                float16x8_t v = vld1q_f16(dp);
                float32x4_t wv = vdupq_n_f32(wp[s]);
                s0 = vfmaq_f32(s0, wv, vcvt_f32_f16(vget_low_f16(v)));
                s1 = vfmaq_f32(s1, wv, vcvt_f32_f16(vget_high_f16(v)));
            }
            float16x8_t res =
                vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1));
            vst1q_f16(op + h, res);
        }
        for (; h < H; h++) {
            float acc = 0.0f;
            for (uint32_t s = 0u; s < K; s++) {
                acc += wp[s] * f16_bits_to_f32(
                                   c->dn_sorted[(size_t)ip[s] * H + h]);
            }
            op[h] = (_Float16)acc;
        }
    }
}

static bm_status cpu_route_and_sort(bm_moe_w4a16 *moe, uint32_t num_tokens,
                                    const uint16_t *x_ptr, uint32_t ecnt[256],
                                    uint32_t eoff[256])
{
    const bm_moe_w4a16_desc *d = &moe->desc;
    const uint32_t M = num_tokens;
    const uint32_t E = d->num_experts;
    const uint32_t K = d->top_k;
    const uint32_t H = d->hidden;
    const uint16_t *wr_ptr = (const uint16_t *)moe->w_router.contents;
    uint32_t pcores = get_moe_pcores();

    double r_ops = (double)M * (double)E * (double)H;
    if (r_ops >= 3.2e7 && bm_sme_present()) {
        uint32_t fthr = (M * H >= 32768u && pcores > 1u) ? pcores : 1u;
        cpu_f16_to_f32_ctx fctx = {x_ptr, moe->cpu_x_f32, (size_t)M * H, fthr};
        if (fthr > 1u) {
            bm_sme_pool_run(cpu_f16_to_f32_part, &fctx, fthr);
        } else {
            cpu_f16_to_f32_part(&fctx, 0u);
        }
        for (uint32_t e = 0u; e < E; e++) {
            const uint16_t *wrow = wr_ptr + (size_t)e * H;
            for (uint32_t j = 0u; j < H; j++) {
                moe->cpu_wr_t_f32[(size_t)j * E + e] = f16_bits_to_f32(wrow[j]);
            }
        }
        bm_status st =
            bm_sme_sgemm(M, E, H, moe->cpu_x_f32, moe->cpu_wr_t_f32,
                         moe->cpu_logits_f32, 0u);
        if (st != BM_OK) {
            return st;
        }
    } else {
        uint32_t thr = (M >= 4u && r_ops >= 262144.0) ? pcores : 1u;
        if (thr > M) {
            thr = M;
        }
        cpu_router_ctx rctx = {x_ptr, wr_ptr, moe->cpu_logits_f32, M, E, H, thr};
        if (thr > 1u) {
            bm_sme_pool_run(cpu_router_neon_part, &rctx, thr);
        } else {
            cpu_router_neon_part(&rctx, 0u);
        }
    }

    memset(ecnt, 0, E * sizeof(uint32_t));
    for (uint32_t m = 0u; m < M; m++) {
        const float *row = moe->cpu_logits_f32 + (size_t)m * E;
        float vals[256];
        if (d->router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
            float mx = row[0];
            for (uint32_t e = 1u; e < E; e++) {
                if (row[e] > mx) {
                    mx = row[e];
                }
            }
            float sm = 0.0f;
            for (uint32_t e = 0u; e < E; e++) {
                vals[e] = expf(row[e] - mx);
                sm += vals[e];
            }
            float inv = 1.0f / sm;
            for (uint32_t e = 0u; e < E; e++) {
                vals[e] *= inv;
            }
        } else {
            memcpy(vals, row, E * sizeof(float));
        }

        uint8_t used[256];
        memset(used, 0, E);
        uint32_t ids[16];
        float ws[16];
        for (uint32_t s = 0u; s < K; s++) {
            uint32_t bi = 0u;
            float bv = -INFINITY;
            int have = 0;
            for (uint32_t e = 0u; e < E; e++) {
                if (used[e]) {
                    continue;
                }
                if (!have || vals[e] > bv) {
                    have = 1;
                    bv = vals[e];
                    bi = e;
                }
            }
            used[bi] = 1u;
            ids[s] = bi;
            ws[s] = bv;
        }
        if (d->router_mode == BM_MOE_ROUTER_TOPK_SOFTMAX) {
            float mx = ws[0];
            for (uint32_t s = 1u; s < K; s++) {
                if (ws[s] > mx) {
                    mx = ws[s];
                }
            }
            float sm = 0.0f;
            for (uint32_t s = 0u; s < K; s++) {
                ws[s] = expf(ws[s] - mx);
                sm += ws[s];
            }
            float inv = 1.0f / sm;
            for (uint32_t s = 0u; s < K; s++) {
                ws[s] *= inv;
            }
        } else if (d->renorm != 0) {
            float sm = 0.0f;
            for (uint32_t s = 0u; s < K; s++) {
                sm += ws[s];
            }
            float inv = sm > 0.0f ? (1.0f / sm) : (1.0f / (float)K);
            for (uint32_t s = 0u; s < K; s++) {
                ws[s] = sm > 0.0f ? (ws[s] * inv) : inv;
            }
        }
        for (uint32_t s = 0u; s < K; s++) {
            moe->cpu_ids[(size_t)m * K + s] = ids[s];
            moe->cpu_ws[(size_t)m * K + s] = ws[s];
            ecnt[ids[s]]++;
        }
    }

    uint32_t ecur[256];
    uint32_t acc = 0u;
    for (uint32_t e = 0u; e < E; e++) {
        eoff[e] = acc;
        ecur[e] = acc;
        acc += ecnt[e];
    }
    const uint32_t n_tot = M * K;
    for (uint32_t i = 0u; i < n_tot; i++) {
        uint32_t e = moe->cpu_ids[i];
        uint32_t pos = ecur[e]++;
        moe->cpu_stok[pos] = i / K;
        moe->cpu_inv[i] = pos;
    }
    return BM_OK;
}

static void update_het_rate(double *rate, double flops, double ns)
{
    if (ns <= 0.0 || flops <= 0.0) {
        return;
    }
    double m = flops / ns;
    if (*rate <= 0.0 || m > BM_MOE_SNAP_RATIO * *rate) {
        *rate = m;
    } else {
        *rate = (1.0 - BM_MOE_RATE_WEIGHT) * *rate + BM_MOE_RATE_WEIGHT * m;
    }
}

static bm_status run_hetero_locked(bm_moe_w4a16 *moe, uint32_t num_tokens,
                                   id<MTLBuffer> x_buf, id<MTLBuffer> out_buf,
                                   double *gpu_ns_out)
{
    drain_prior_gpu_locked(moe);
    bm_status status = build_pipelines_locked(moe);
    if (status == BM_OK) {
        status = ensure_gpu_scratch_locked(moe, num_tokens);
    }
    if (status == BM_OK) {
        status = ensure_cpu_scratch_locked(moe, num_tokens);
    }
    if (status != BM_OK) {
        return status;
    }

    const bm_moe_w4a16_desc *d = &moe->desc;
    const uint32_t E = d->num_experts;
    const uint32_t K = d->top_k;
    const uint32_t H = d->hidden;
    const uint32_t I = d->inter;
    const uint32_t gs = d->group_size;
    const uint32_t n_tot = num_tokens * K;
    const uint16_t *x_ptr = (const uint16_t *)x_buf.contents;

    if (moe->het_last_tokens != num_tokens) {
        moe->het_last_tokens = num_tokens;
        moe->het_calls = 0u;
        moe->het_gpu_rate = 0.0;
        moe->het_cpu_rate = 0.0;
        moe->het_gpu_share = (d->inter >= 4096u) ? 0.68 : 0.84;
    }

    uint32_t ecnt[256] = {0};
    uint32_t eoff[256] = {0};
    status = cpu_route_and_sort(moe, num_tokens, x_ptr, ecnt, eoff);
    if (status != BM_OK) {
        return status;
    }

    // Partition active token-expert rows across GPU and CPU SME2.
    uint32_t gpu_target = (uint32_t)llround((double)n_tot * moe->het_gpu_share);
    if (n_tot >= 2u) {
        if (gpu_target == 0u) {
            gpu_target = 1u;
        } else if (gpu_target >= n_tot) {
            gpu_target = n_tot - 1u;
        }
    }
    uint32_t gpu_cnt[256] = {0};
    uint32_t cpu_cnt[256] = {0};
    uint32_t gpu_toks = 0u;
    uint32_t cpu_toks = 0u;
    for (uint32_t e = 0u; e < E; e++) {
        uint32_t c = ecnt[e];
        if (c == 0u) {
            continue;
        }
        if (gpu_toks + c <= gpu_target) {
            gpu_cnt[e] = c;
            gpu_toks += c;
        } else if (gpu_toks < gpu_target &&
                   (E <= 16u || c >= (gpu_target - gpu_toks))) {
            uint32_t want = gpu_target - gpu_toks;
            // For large experts, snap GPU take to a multiple of 32 or 64 when
            // both sides retain work, maximizing GPU MMA full-tile utilization.
            if (E <= 16u && c >= 96u && want >= 64u) {
                uint32_t snapped = (want + 32u) & ~63u;
                if (snapped >= c) {
                    snapped = c & ~63u;
                }
                if (snapped > 0u && snapped < c) {
                    want = snapped;
                }
            }
            if (want > c) {
                want = c;
            }
            gpu_cnt[e] = want;
            cpu_cnt[e] = c - want;
            gpu_toks += want;
            cpu_toks += (c - want);
        } else {
            cpu_cnt[e] = c;
            cpu_toks += c;
        }
    }

    const moe_gpu_params pm = make_gpu_params(moe, num_tokens);
    id<MTLBuffer> zg = d->has_zeros ? moe->z_gate : moe->dummy_zeros;
    id<MTLBuffer> zu = d->has_zeros ? moe->z_up : moe->dummy_zeros;
    id<MTLBuffer> zd = d->has_zeros ? moe->z_down : moe->dummy_zeros;

    id<MTLCommandBuffer> cb = nil;
    uint64_t sig = 0u;
    double gpu_measured_ns = 0.0;
    double cpu_measured_ns = 0.0;
    bm_status cpu_status = BM_OK;

    @autoreleasepool {
        if (gpu_toks > 0u) {
            memcpy(moe->sc_stok.contents, moe->cpu_stok,
                   (size_t)n_tot * sizeof(uint32_t));
            moe_tile_entry *tb = (moe_tile_entry *)moe->sc_tiles.contents;
            uint32_t n_mb = 0u, n_8 = 0u, n_16 = 0u, n_32 = 0u, n_64 = 0u;
            for (uint32_t e = 0u; e < E; e++) {
                uint32_t rem = gpu_cnt[e];
                uint32_t mo = 0u;
                while (pm.enable_64 != 0u && rem >= 48u) {
                    uint32_t tk = rem < 64u ? rem : 64u;
                    tb[moe->tile_off_64 + n_64++] =
                        (moe_tile_entry){e, eoff[e], mo, tk};
                    mo += tk;
                    rem -= tk;
                }
                while (rem >= 20u) {
                    uint32_t tk = rem < 32u ? rem : 32u;
                    tb[moe->tile_off_32 + n_32++] =
                        (moe_tile_entry){e, eoff[e], mo, tk};
                    mo += tk;
                    rem -= tk;
                }
                while (rem >= 9u) {
                    uint32_t tk = rem < 16u ? rem : 16u;
                    tb[moe->tile_off_16 + n_16++] =
                        (moe_tile_entry){e, eoff[e], mo, tk};
                    mo += tk;
                    rem -= tk;
                }
                while (rem >= 5u) {
                    uint32_t tk = rem < 8u ? rem : 8u;
                    tb[moe->tile_off_8 + n_8++] =
                        (moe_tile_entry){e, eoff[e], mo, tk};
                    mo += tk;
                    rem -= tk;
                }
                if (rem > 0u) {
                    tb[moe->tile_off_mb + n_mb++] =
                        (moe_tile_entry){e, eoff[e], mo, rem};
                }
            }

            cb = [moe->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            NSUInteger tg_mb = (I >= 256u && H >= 256u) ? 128u : 64u;
            uint32_t bn_mb_gu = (uint32_t)(tg_mb / 32u);
            uint32_t bn_mb_dn = (uint32_t)(tg_mb / 16u);
            const NSUInteger off_mb_b =
                (NSUInteger)moe->tile_off_mb * sizeof(moe_tile_entry);
            const NSUInteger off_8_b =
                (NSUInteger)moe->tile_off_8 * sizeof(moe_tile_entry);
            const NSUInteger off_16_b =
                (NSUInteger)moe->tile_off_16 * sizeof(moe_tile_entry);
            const NSUInteger off_32_b =
                (NSUInteger)moe->tile_off_32 * sizeof(moe_tile_entry);
            const NSUInteger off_64_b =
                (NSUInteger)moe->tile_off_64 * sizeof(moe_tile_entry);

            // GPU Gate+Up+SwiGLU (only non-empty buckets)
            if (n_mb || n_8 || n_16 || n_32) {
                [enc setBuffer:x_buf offset:0 atIndex:0];
                [enc setBuffer:moe->w_gate offset:0 atIndex:1];
                [enc setBuffer:moe->s_gate offset:0 atIndex:2];
                [enc setBuffer:zg offset:0 atIndex:3];
                [enc setBuffer:moe->w_up offset:0 atIndex:4];
                [enc setBuffer:moe->s_up offset:0 atIndex:5];
                [enc setBuffer:zu offset:0 atIndex:6];
                [enc setBuffer:moe->sc_stok offset:0 atIndex:7];
                [enc setBuffer:moe->sc_mid offset:0 atIndex:9];
                [enc setBytes:&pm length:sizeof pm atIndex:10];
            }
            if (n_mb > 0u) {
                [enc setComputePipelineState:moe->pso.grp_gu_mbatch];
                [enc setBuffer:moe->sc_tiles offset:off_mb_b atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(
                                              (I + bn_mb_gu - 1u) / bn_mb_gu,
                                              n_mb, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_mb, 1, 1)];
            }
            if (n_8 > 0u) {
                [enc setComputePipelineState:moe->pso.grp_gu_8x32];
                [enc setBuffer:moe->sc_tiles offset:off_8_b atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, n_8, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            if (n_16 > 0u) {
                [enc setComputePipelineState:moe->pso.grp_gu_16x32];
                [enc setBuffer:moe->sc_tiles offset:off_16_b atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, n_16, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            if (n_32 > 0u) {
                [enc setComputePipelineState:moe->pso.grp_gu_32x32];
                [enc setBuffer:moe->sc_tiles offset:off_32_b atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, n_32, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (n_64 > 0u) {
                moe_gemm64_params gp_gu = {
                    .N = I,
                    .K = H,
                    .use_sorted_tok = 1u,
                    .pad = 0u,
                    .w_stride = (uint64_t)moe->w_gu_expert_bytes,
                    .s_stride = (uint64_t)moe->s_gu_expert_count,
                    .z_stride = (uint64_t)moe->z_gu_expert_bytes,
                };
                [enc setComputePipelineState:moe->pso.grp_gemm_64x64];
                [enc setBuffer:x_buf offset:0 atIndex:0];
                [enc setBuffer:moe->w_gate offset:0 atIndex:1];
                [enc setBuffer:moe->s_gate offset:0 atIndex:2];
                [enc setBuffer:zg offset:0 atIndex:3];
                [enc setBuffer:moe->sc_stok offset:0 atIndex:4];
                [enc setBuffer:moe->sc_tiles offset:off_64_b atIndex:5];
                [enc setBuffer:moe->sc_mid offset:0 atIndex:6];
                [enc setBytes:&gp_gu length:sizeof gp_gu atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n_64, (I + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setBuffer:moe->w_up offset:0 atIndex:1];
                [enc setBuffer:moe->s_up offset:0 atIndex:2];
                [enc setBuffer:zu offset:0 atIndex:3];
                [enc setBuffer:moe->sc_mid_u offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_64, (I + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:moe->pso.swiglu_tiles64];
                [enc setBuffer:moe->sc_mid offset:0 atIndex:0];
                [enc setBuffer:moe->sc_mid_u offset:0 atIndex:1];
                [enc setBuffer:moe->sc_tiles offset:off_64_b atIndex:2];
                [enc setBytes:&pm length:sizeof pm atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(
                                              ((I >> 3) + 63u) / 64u, n_64, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // GPU Down (only non-empty buckets)
            if (n_mb || n_8 || n_16 || n_32) {
                [enc setBuffer:moe->sc_mid offset:0 atIndex:0];
                [enc setBuffer:moe->w_down offset:0 atIndex:1];
                [enc setBuffer:moe->s_down offset:0 atIndex:2];
                [enc setBuffer:zd offset:0 atIndex:3];
                [enc setBuffer:moe->sc_dn offset:0 atIndex:5];
                [enc setBytes:&pm length:sizeof pm atIndex:6];
            }
            if (n_mb > 0u) {
                [enc setComputePipelineState:moe->pso.grp_dn_mbatch];
                [enc setBuffer:moe->sc_tiles offset:off_mb_b atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(
                                              (H + bn_mb_dn - 1u) / bn_mb_dn,
                                              n_mb, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_mb, 1, 1)];
            }
            if (n_8 > 0u) {
                [enc setComputePipelineState:moe->pso.grp_dn_8x32];
                [enc setBuffer:moe->sc_tiles offset:off_8_b atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, n_8, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            if (n_16 > 0u) {
                [enc setComputePipelineState:moe->pso.grp_dn_16x32];
                [enc setBuffer:moe->sc_tiles offset:off_16_b atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, n_16, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            if (n_32 > 0u) {
                [enc setComputePipelineState:moe->pso.grp_dn_32x32];
                [enc setBuffer:moe->sc_tiles offset:off_32_b atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, n_32, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (n_64 > 0u) {
                moe_gemm64_params gp_dn = {
                    .N = H,
                    .K = I,
                    .use_sorted_tok = 0u,
                    .pad = 0u,
                    .w_stride = (uint64_t)moe->w_dn_expert_bytes,
                    .s_stride = (uint64_t)moe->s_dn_expert_count,
                    .z_stride = (uint64_t)moe->z_dn_expert_bytes,
                };
                [enc setComputePipelineState:moe->pso.grp_gemm_64x64];
                [enc setBuffer:moe->sc_mid offset:0 atIndex:0];
                [enc setBuffer:moe->w_down offset:0 atIndex:1];
                [enc setBuffer:moe->s_down offset:0 atIndex:2];
                [enc setBuffer:zd offset:0 atIndex:3];
                [enc setBuffer:moe->sc_stok offset:0 atIndex:4];
                [enc setBuffer:moe->sc_tiles offset:off_64_b atIndex:5];
                [enc setBuffer:moe->sc_dn offset:0 atIndex:6];
                [enc setBytes:&gp_dn length:sizeof gp_dn atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n_64, (H + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            [enc endEncoding];
            sig = ++moe->signal_val;
            [cb encodeSignalEvent:moe->event value:sig];
            [cb commit];
            moe->last_gpu_sig = sig;
        }

        // Run CPU SME2 concurrently on strictly disjoint rows of sc_dn!
        if (cpu_toks > 0u) {
            uint64_t c0 = bm_cpu_now_ns();
            const uint8_t *wg_base = (const uint8_t *)moe->w_gate.contents;
            const uint16_t *sg_base = (const uint16_t *)moe->s_gate.contents;
            const uint8_t *zg_base =
                d->has_zeros ? (const uint8_t *)moe->z_gate.contents : NULL;
            const uint8_t *wu_base = (const uint8_t *)moe->w_up.contents;
            const uint16_t *su_base = (const uint16_t *)moe->s_up.contents;
            const uint8_t *zu_base =
                d->has_zeros ? (const uint8_t *)moe->z_up.contents : NULL;
            const uint8_t *wd_base = (const uint8_t *)moe->w_down.contents;
            const uint16_t *sd_base = (const uint16_t *)moe->s_down.contents;
            const uint8_t *zd_base =
                d->has_zeros ? (const uint8_t *)moe->z_down.contents : NULL;
            uint16_t *dn_base = (uint16_t *)moe->sc_dn.contents;

            for (uint32_t e = 0u; e < E && cpu_status == BM_OK; e++) {
                uint32_t c = cpu_cnt[e];
                if (c == 0u) {
                    continue;
                }
                uint32_t base = eoff[e] + gpu_cnt[e];
                for (uint32_t i = 0u; i < c; i++) {
                    memcpy(moe->cpu_x_tmp + (size_t)i * H,
                           x_ptr + (size_t)moe->cpu_stok[base + i] * H,
                           (size_t)H * 2u);
                }
                cpu_status = bm_sme_qgemm_w4a16(
                    c, I, H, gs, moe->cpu_x_tmp,
                    wg_base + (size_t)e * moe->w_gu_expert_bytes,
                    sg_base + (size_t)e * moe->s_gu_expert_count,
                    zg_base != NULL
                        ? zg_base + (size_t)e * moe->z_gu_expert_bytes
                        : NULL,
                    moe->cpu_g_tmp, 0u);
                if (cpu_status != BM_OK) {
                    break;
                }
                cpu_status = bm_sme_qgemm_w4a16(
                    c, I, H, gs, moe->cpu_x_tmp,
                    wu_base + (size_t)e * moe->w_gu_expert_bytes,
                    su_base + (size_t)e * moe->s_gu_expert_count,
                    zu_base != NULL
                        ? zu_base + (size_t)e * moe->z_gu_expert_bytes
                        : NULL,
                    moe->cpu_u_tmp, 0u);
                if (cpu_status != BM_OK) {
                    break;
                }
                size_t sw_cnt = (size_t)c * I;
                uint32_t sw_pcores = get_moe_pcores();
                uint32_t sw_thr = (sw_cnt >= 32768u && sw_pcores > 1u)
                                      ? sw_pcores
                                      : 1u;
                cpu_swiglu_ctx sw_ctx = {moe->cpu_g_tmp, moe->cpu_u_tmp, sw_cnt,
                                         sw_thr};
                if (sw_thr > 1u) {
                    bm_sme_pool_run(cpu_swiglu_sme_part, &sw_ctx, sw_thr);
                } else {
                    cpu_swiglu_sme_part(&sw_ctx, 0u);
                }
                cpu_status = bm_sme_qgemm_w4a16(
                    c, H, I, gs, moe->cpu_g_tmp,
                    wd_base + (size_t)e * moe->w_dn_expert_bytes,
                    sd_base + (size_t)e * moe->s_dn_expert_count,
                    zd_base != NULL
                        ? zd_base + (size_t)e * moe->z_dn_expert_bytes
                        : NULL,
                    dn_base + (size_t)base * H, 0u);
            }
            cpu_measured_ns = (double)(bm_cpu_now_ns() - c0);
        }

        if (cb != nil) {
            int want_ts =
                (gpu_ns_out != NULL) || (moe->het_calls >= 1u && moe->het_calls < 6u);
            double gns = 0.0;
            status = wait_event_locked_or_free(moe->event, cb, sig,
                                               want_ts ? &gns : NULL);
            gpu_measured_ns = gns;
        }
    }

    if (status == BM_OK && cpu_status != BM_OK) {
        status = cpu_status;
    }
    if (status != BM_OK) {
        return status;
    }

    // 10-core NEON deterministic float32 weighted combine on bm_sme_pool.
    uint32_t pcores = get_moe_pcores();
    uint32_t cthr =
        ((size_t)num_tokens * H >= 32768u && pcores > 1u) ? pcores : 1u;
    if (cthr > num_tokens) {
        cthr = num_tokens;
    }
    cpu_combine_ctx cctx = {
        .dn_sorted = (const uint16_t *)moe->sc_dn.contents,
        .inv_pos = moe->cpu_inv,
        .topk_w = moe->cpu_ws,
        .out = (uint16_t *)out_buf.contents,
        .M = num_tokens,
        .K = K,
        .H = H,
        .parts = cthr,
    };
    if (cthr > 1u) {
        bm_sme_pool_run(cpu_combine_neon_part, &cctx, cthr);
    } else {
        cpu_combine_neon_part(&cctx, 0u);
    }

    // Update adaptive GPU/CPU split ratio after cold call 0 has faulted pages.
    if (moe->het_calls >= 1u) {
        double flops_per_tok = 6.0 * (double)H * (double)I;
        if (gpu_toks > 0u && gpu_measured_ns > 0.0) {
            update_het_rate(&moe->het_gpu_rate, (double)gpu_toks * flops_per_tok,
                            gpu_measured_ns);
        }
        if (cpu_toks > 0u && cpu_measured_ns > 0.0) {
            update_het_rate(&moe->het_cpu_rate, (double)cpu_toks * flops_per_tok,
                            cpu_measured_ns);
        }
        if (moe->het_gpu_rate > 0.0 && moe->het_cpu_rate > 0.0) {
            double share =
                moe->het_gpu_rate / (moe->het_gpu_rate + moe->het_cpu_rate);
            if (share < 0.25) {
                share = 0.25;
            } else if (share > 0.92) {
                share = 0.92;
            }
            moe->het_gpu_share = share;
        }
    }
    if (moe->het_calls < UINT32_MAX) {
        moe->het_calls++;
    }
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = gpu_measured_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public C11 API
// ---------------------------------------------------------------------------

bm_status bm_moe_w4a16_create(void *device, void *queue,
                              const bm_moe_w4a16_desc *desc,
                              const bm_moe_w4a16_weights *weights,
                              bm_moe_w4a16 **out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (weights == NULL) {
        return BM_ERR_ARG;
    }
    bm_status status = bm_moe_w4a16_desc_check(desc);
    if (status != BM_OK) {
        return status;
    }

    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev != nil && q != nil && ![q.device isEqual:dev]) {
        return BM_ERR_ARG;
    }
    if (dev == nil && q != nil) {
        dev = q.device;
    }
    if (dev == nil) {
        dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            return BM_ERR_METAL;
        }
    }
    if (q == nil) {
        q = [dev newCommandQueue];
        if (q == nil) {
            return BM_ERR_METAL;
        }
    }

    const size_t E = desc->num_experts;
    const size_t H = desc->hidden;
    const size_t I = desc->inter;
    const uint32_t gs = desc->group_size;

    const size_t r_b = E * H * 2u;
    const size_t wg_e = bm_qgemm_w_bytes(I, H);
    const size_t sg_e = bm_qgemm_scales_count(I, H, gs);
    const size_t zg_e = bm_qgemm_zeros_bytes(I, H, gs);
    const size_t wd_e = bm_qgemm_w_bytes(H, I);
    const size_t sd_e = bm_qgemm_scales_count(H, I, gs);
    const size_t zd_e = bm_qgemm_zeros_bytes(H, I, gs);

    const size_t need_wg = E * wg_e;
    const size_t need_sg = E * sg_e * 2u;
    const size_t need_zg = E * zg_e;
    const size_t need_wd = E * wd_e;
    const size_t need_sd = E * sd_e * 2u;
    const size_t need_zd = E * zd_e;

    id<MTLBuffer> w_router = (__bridge id<MTLBuffer>)weights->w_router;
    id<MTLBuffer> w_gate = (__bridge id<MTLBuffer>)weights->w_gate;
    id<MTLBuffer> s_gate = (__bridge id<MTLBuffer>)weights->s_gate;
    id<MTLBuffer> z_gate = (__bridge id<MTLBuffer>)weights->z_gate;
    id<MTLBuffer> w_up = (__bridge id<MTLBuffer>)weights->w_up;
    id<MTLBuffer> s_up = (__bridge id<MTLBuffer>)weights->s_up;
    id<MTLBuffer> z_up = (__bridge id<MTLBuffer>)weights->z_up;
    id<MTLBuffer> w_down = (__bridge id<MTLBuffer>)weights->w_down;
    id<MTLBuffer> s_down = (__bridge id<MTLBuffer>)weights->s_down;
    id<MTLBuffer> z_down = (__bridge id<MTLBuffer>)weights->z_down;

    if (w_router == nil || w_gate == nil || s_gate == nil || w_up == nil ||
        s_up == nil || w_down == nil || s_down == nil) {
        return BM_ERR_ARG;
    }
    if (w_router.length < r_b || w_gate.length < need_wg ||
        s_gate.length < need_sg || w_up.length < need_wg ||
        s_up.length < need_sg || w_down.length < need_wd ||
        s_down.length < need_sd) {
        return BM_ERR_ARG;
    }
    if (desc->has_zeros) {
        if (z_gate == nil || z_up == nil || z_down == nil ||
            z_gate.length < need_zg || z_up.length < need_zg ||
            z_down.length < need_zd) {
            return BM_ERR_ARG;
        }
    } else {
        if (z_gate != nil || z_up != nil || z_down != nil) {
            return BM_ERR_ARG;
        }
    }

    bm_moe_w4a16 *moe = calloc(1, sizeof *moe);
    if (moe == NULL) {
        return BM_ERR_MEMORY;
    }
    moe->event = [dev newSharedEvent];
    moe->dummy_zeros =
        [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
    if (moe->event == nil || moe->dummy_zeros == nil) {
        moe->event = nil;
        moe->dummy_zeros = nil;
        free(moe);
        return BM_ERR_METAL;
    }
    memset(moe->dummy_zeros.contents, 0, 16u);
    if (pthread_mutex_init(&moe->lock, NULL) != 0) {
        moe->event = nil;
        moe->dummy_zeros = nil;
        free(moe);
        return BM_ERR_MEMORY;
    }

    moe->desc = *desc;
    moe->router_bytes = r_b;
    moe->w_gu_expert_bytes = wg_e;
    moe->s_gu_expert_count = sg_e;
    moe->z_gu_expert_bytes = zg_e;
    moe->w_dn_expert_bytes = wd_e;
    moe->s_dn_expert_count = sd_e;
    moe->z_dn_expert_bytes = zd_e;
    moe->device = dev;
    moe->queue = q;
    moe->w_router = w_router;
    moe->w_gate = w_gate;
    moe->s_gate = s_gate;
    moe->z_gate = z_gate;
    moe->w_up = w_up;
    moe->s_up = s_up;
    moe->z_up = z_up;
    moe->w_down = w_down;
    moe->s_down = s_down;
    moe->z_down = z_down;
    moe->weights_all_shared =
        buf_is_shared(w_router, r_b) && buf_is_shared(w_gate, need_wg) &&
        buf_is_shared(s_gate, need_sg) && buf_is_shared(w_up, need_wg) &&
        buf_is_shared(s_up, need_sg) && buf_is_shared(w_down, need_wd) &&
        buf_is_shared(s_down, need_sd) &&
        (!desc->has_zeros ||
         (buf_is_shared(z_gate, need_zg) && buf_is_shared(z_up, need_zg) &&
          buf_is_shared(z_down, need_zd)));
    moe->het_gpu_share = (desc->inter >= 4096u) ? 0.68 : 0.82;
    atomic_init(&moe->pso.built, 0);

    *out = moe;
    return BM_OK;
}

void bm_moe_w4a16_free(bm_moe_w4a16 *moe)
{
    if (moe == NULL) {
        return;
    }
    drain_prior_gpu_locked(moe);
    free_cpu_scratch(moe);
    moe->pso.router_fast = nil;
    moe->pso.router_logits_m1 = nil;
    moe->pso.router_topk_only = nil;
    moe->pso.dec_gu_1r = nil;
    moe->pso.dec_dn_fused_2r = nil;
    moe->pso.dec_dn_sep_u16 = nil;
    moe->pso.combine_direct = nil;
    moe->pso.sort_multibucket = nil;
    moe->pso.grp_gu_mbatch = nil;
    moe->pso.grp_dn_mbatch = nil;
    moe->pso.grp_gu_8x32 = nil;
    moe->pso.grp_dn_8x32 = nil;
    moe->pso.grp_gu_16x32 = nil;
    moe->pso.grp_dn_16x32 = nil;
    moe->pso.grp_gu_32x32 = nil;
    moe->pso.grp_dn_32x32 = nil;
    moe->pso.grp_gemm_64x64 = nil;
    moe->pso.swiglu_tiles64 = nil;
    moe->pso.combine_sorted = nil;
    moe->sc_logits = nil;
    moe->sc_topk_ids = nil;
    moe->sc_topk_w = nil;
    moe->sc_mid = nil;
    moe->sc_mid_u = nil;
    moe->sc_dn = nil;
    moe->sc_stok = nil;
    moe->sc_inv = nil;
    moe->sc_tiles = nil;
    moe->sc_indirect = nil;
    moe->w_router = nil;
    moe->w_gate = nil;
    moe->s_gate = nil;
    moe->z_gate = nil;
    moe->w_up = nil;
    moe->s_up = nil;
    moe->z_up = nil;
    moe->w_down = nil;
    moe->s_down = nil;
    moe->z_down = nil;
    moe->dummy_zeros = nil;
    moe->event = nil;
    moe->queue = nil;
    moe->device = nil;
    pthread_mutex_destroy(&moe->lock);
    free(moe);
}

bm_status bm_moe_w4a16_prepare(bm_moe_w4a16 *moe, uint32_t max_tokens)
{
    if (moe == NULL || max_tokens == 0u) {
        return BM_ERR_ARG;
    }
    if (max_tokens > BM_MOE_MAX_TOKENS) {
        return BM_ERR_RANGE;
    }
    pthread_mutex_lock(&moe->lock);
    bm_status status = build_pipelines_locked(moe);
    if (status == BM_OK) {
        status = ensure_gpu_scratch_locked(moe, max_tokens);
    }
    if (status == BM_OK && moe->weights_all_shared) {
        status = ensure_cpu_scratch_locked(moe, max_tokens);
    }
    pthread_mutex_unlock(&moe->lock);
    return status;
}

bm_status bm_moe_w4a16_encode(bm_moe_w4a16 *moe, void *command_buffer,
                              uint32_t num_tokens, void *x_f16, void *out_f16)
{
    if (moe == NULL || command_buffer == NULL || num_tokens == 0u ||
        x_f16 == NULL || out_f16 == NULL) {
        return BM_ERR_ARG;
    }
    if (num_tokens > BM_MOE_MAX_TOKENS) {
        return BM_ERR_RANGE;
    }
    size_t io_bytes = 0u;
    if (mul_sz_ovf((size_t)num_tokens, (size_t)moe->desc.hidden, &io_bytes) ||
        mul_sz_ovf(io_bytes, 2u, &io_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> x_buf = (__bridge id<MTLBuffer>)x_f16;
    id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_f16;
    if (x_buf.length < io_bytes || out_buf.length < io_bytes) {
        return BM_ERR_ARG;
    }

    pthread_mutex_lock(&moe->lock);
    bm_status status = build_pipelines_locked(moe);
    if (status == BM_OK) {
        status = ensure_gpu_scratch_locked(moe, num_tokens);
    }
    if (status == BM_OK) {
        status = encode_gpu_locked(moe, cb, num_tokens, x_buf, out_buf);
    }
    pthread_mutex_unlock(&moe->lock);
    return status;
}

bm_status bm_moe_w4a16_run(bm_moe_w4a16 *moe, uint32_t num_tokens, void *x_f16,
                           void *out_f16, bm_moe_exec_mode mode,
                           double *gpu_ns_out)
{
    if (moe == NULL || num_tokens == 0u || x_f16 == NULL || out_f16 == NULL ||
        !valid_exec_mode(mode)) {
        return BM_ERR_ARG;
    }
    if (num_tokens > BM_MOE_MAX_TOKENS) {
        return BM_ERR_RANGE;
    }
    size_t io_bytes = 0u;
    if (mul_sz_ovf((size_t)num_tokens, (size_t)moe->desc.hidden, &io_bytes) ||
        mul_sz_ovf(io_bytes, 2u, &io_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> x_buf = (__bridge id<MTLBuffer>)x_f16;
    id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_f16;
    if (x_buf.length < io_bytes || out_buf.length < io_bytes) {
        return BM_ERR_ARG;
    }

    int io_shared =
        buf_is_shared(x_buf, io_bytes) && buf_is_shared(out_buf, io_bytes);
    int all_shared = moe->weights_all_shared && io_shared;

    if (mode == BM_MOE_HETERO) {
        if (!all_shared) {
            return BM_ERR_ARG;
        }
        pthread_mutex_lock(&moe->lock);
        bm_status status =
            run_hetero_locked(moe, num_tokens, x_buf, out_buf, gpu_ns_out);
        pthread_mutex_unlock(&moe->lock);
        return status;
    }

    if (mode == BM_MOE_AUTO && all_shared &&
        should_use_hetero(&moe->desc, num_tokens)) {
        pthread_mutex_lock(&moe->lock);
        bm_status status =
            run_hetero_locked(moe, num_tokens, x_buf, out_buf, gpu_ns_out);
        pthread_mutex_unlock(&moe->lock);
        return status;
    }

    // Pure GPU execution: serialize pipeline cache, scratch growth, command
    // encoding, and MTLSharedEvent signal+commit under moe->lock, then wait
    // outside the lock (0 TSan races on shared handle!).
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLSharedEvent> ev = nil;
        uint64_t sig = 0u;
        pthread_mutex_lock(&moe->lock);
        bm_status status = build_pipelines_locked(moe);
        if (status == BM_OK) {
            status = ensure_gpu_scratch_locked(moe, num_tokens);
        }
        if (status == BM_OK) {
            cb = [moe->queue commandBuffer];
            if (cb == nil) {
                status = BM_ERR_METAL;
            }
        }
        if (status == BM_OK) {
            status = encode_gpu_locked(moe, cb, num_tokens, x_buf, out_buf);
        }
        if (status == BM_OK) {
            ev = moe->event;
            sig = ++moe->signal_val;
            [cb encodeSignalEvent:ev value:sig];
            [cb commit];
            moe->last_gpu_sig = sig;
        }
        pthread_mutex_unlock(&moe->lock);
        if (status != BM_OK) {
            return status;
        }
        return wait_event_locked_or_free(ev, cb, sig, gpu_ns_out);
    }
}
