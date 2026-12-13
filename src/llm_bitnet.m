// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/llm_bitnet.h>
#include <baremetal/sme.h>
#include <baremetal/timing.h>

#include "linalg_pool.h"

// Empirically tuned AUTO routing thresholds on Apple M4 Pro:
// - M=1 W1.58A4 decode: zero-Metal pure-CPU beats 1-CB GPU when the entire
//   L-layer active working set (weights + KV + small LM head) fits inside
//   P-core L2/SLC (<= 32 MiB total weights, <= 16 MiB total KV, V*H <= 8M).
//   Larger multi-layer models (1B/3B/8B, 368 MiB-1.94 GiB) stream cold from
//   DRAM where 1-CB stacked GPU wins ~2.0x via 273 GB/s GPU memory bandwidth.
// - Prefill: whole-machine GPU + CPU SME2 (SMOPA for A8, 4-tile BMOPA for A4)
//   beats 1-CB GPU from M >= 32 (A4, >= 2 GFLOP/layer) and M >= 128 (A8,
//   >= 20 GFLOP/layer) when all buffers use unified MTLStorageModeShared.
#define BM_LLM_BN_HETERO_MIN_SEQ_A8 128u
#define BM_LLM_BN_HETERO_MIN_SEQ_A4 32u
#define BM_LLM_BN_HETERO_MIN_FLOPS_A8 2.0e10
#define BM_LLM_BN_HETERO_MIN_FLOPS_A4 2.0e9
#define BM_LLM_BN_CPU_DECODE_MAX_TOTAL_KV_BYTES (16ull * 1024ull * 1024ull)
#define BM_LLM_BN_CPU_DECODE_MAX_TOTAL_W_BYTES (32ull * 1024ull * 1024ull)
#define BM_LLM_BN_CPU_LM_MAX_ELEMS (8ull * 1024ull * 1024ull)
#define BM_LLM_BN_SPIN_NS 2000000ull
#define BM_LLM_BN_TIMEOUT_MS 60000
#define BM_LLM_BN_ARGMAX_MAX_BLOCKS 256u
#define BM_LLM_BN_ARGMAX_TG 256u
#define BM_LLM_BN_CPU_PAR_BYTES 131072u
#define BM_LLM_BN_HETERO_LM_MIN_ROWS 64u

typedef struct llm_bn_embed_params {
    uint32_t seq_q;
    uint32_t hidden_dim;
    uint32_t vocab_size;
    uint32_t ng;
    uint32_t gs_shift;
    uint32_t has_zeros;
} llm_bn_embed_params;

typedef struct llm_bn_argmax_params {
    uint32_t vocab_size;
    uint32_t num_blocks;
    uint64_t row_off;
} llm_bn_argmax_params;

typedef struct llm_bn_f16_gemm_params {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t tiles_m;
    uint32_t tiles_n;
} llm_bn_f16_gemm_params;

typedef struct llm_bn_gather_last_params {
    uint32_t batch;
    uint32_t seq_q;
    uint32_t hidden_dim;
} llm_bn_gather_last_params;

typedef struct llm_bn_argmax_batch_params {
    uint32_t vocab_size;
    uint32_t num_blocks;
    uint32_t num_rows;
} llm_bn_argmax_batch_params;

struct bm_llm_bitnet {
    bm_llm_bitnet_desc desc;
    uint32_t n_qkv;
    uint32_t n_gate_up;
    pthread_mutex_t lock;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal_val;

    // One shared BitNet Transformer scratch executor reused across all L layers.
    bm_transformer_bitnet *layer_exec;
    bm_gpu_qgemm *gpu_qgemm;
    bm_gpu_mlops *mlops;

    id<MTLComputePipelineState> p_embed_f16;
    id<MTLComputePipelineState> p_embed_w4a16;
    id<MTLComputePipelineState> p_gather_last_f16;
    id<MTLComputePipelineState> p_argmax_s1;
    id<MTLComputePipelineState> p_argmax_s2;
    id<MTLComputePipelineState> p_argmax_batch_s1;
    id<MTLComputePipelineState> p_argmax_batch_s2;
    id<MTLComputePipelineState> p_f16_gemv_m1;
    id<MTLComputePipelineState> p_f16_gemm_nt;

    id<MTLBuffer> dummy_zeros;
    uint32_t argmax_rows_cap;
    id<MTLBuffer> sc_argmax_v;
    id<MTLBuffer> sc_argmax_i;
    id<MTLBuffer> sc_argmax;
    id<MTLBuffer> sc_logits_1;
    uint32_t logits_batch_cap;
    id<MTLBuffer> sc_logits_batch;

    uint32_t scratch_seq_q;
    id<MTLBuffer> sc_tokens;
    id<MTLBuffer> sc_h[2];

    uint32_t hetero_lm_seq_q;
    bm_qgemm_hetero *h_lm_head;
};

static const char llm_bitnet_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct llm_bn_embed_params {\n"
    "    uint seq_q;\n"
    "    uint hidden_dim;\n"
    "    uint vocab_size;\n"
    "    uint ng;\n"
    "    uint gs_shift;\n"
    "    uint has_zeros;\n"
    "};\n"
    "\n"
    "struct llm_bn_argmax_params {\n"
    "    uint vocab_size;\n"
    "    uint num_blocks;\n"
    "    ulong row_off;\n"
    "};\n"
    "\n"
    "struct llm_bn_f16_gemm_params {\n"
    "    uint m;\n"
    "    uint n;\n"
    "    uint k;\n"
    "    uint tiles_m;\n"
    "    uint tiles_n;\n"
    "};\n"
    "\n"
    "kernel void llm_bn_embed_f16(\n"
    "    device const uint *tokens [[buffer(0)]],\n"
    "    device const half *embed_w [[buffer(1)]],\n"
    "    device half *out [[buffer(2)]],\n"
    "    constant llm_bn_embed_params &p [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint h8 = p.hidden_dim >> 3;\n"
    "    ulong total = ulong(p.seq_q) * ulong(h8);\n"
    "    if (ulong(gid) >= total) {\n"
    "        return;\n"
    "    }\n"
    "    uint s = gid / h8;\n"
    "    uint c = (gid - s * h8) << 3;\n"
    "    uint tok = tokens[s];\n"
    "    if (tok < p.vocab_size) {\n"
    "        *(device vec<half, 8> *)(out + ulong(s) * p.hidden_dim + c) =\n"
    "            *(device const vec<half, 8> *)(embed_w + ulong(tok) * p.hidden_dim + c);\n"
    "    } else {\n"
    "        *(device vec<half, 8> *)(out + ulong(s) * p.hidden_dim + c) = vec<half, 8>(0);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_bn_embed_w4a16(\n"
    "    device const uint *tokens [[buffer(0)]],\n"
    "    device const uchar *embed_w [[buffer(1)]],\n"
    "    device const half *embed_s [[buffer(2)]],\n"
    "    device const uchar *embed_z [[buffer(3)]],\n"
    "    device half *out [[buffer(4)]],\n"
    "    constant llm_bn_embed_params &p [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint h8 = p.hidden_dim >> 3;\n"
    "    ulong total = ulong(p.seq_q) * ulong(h8);\n"
    "    if (ulong(gid) >= total) {\n"
    "        return;\n"
    "    }\n"
    "    uint s = gid / h8;\n"
    "    uint c = (gid - s * h8) << 3;\n"
    "    uint tok = tokens[s];\n"
    "    if (tok >= p.vocab_size) {\n"
    "        *(device vec<half, 8> *)(out + ulong(s) * p.hidden_dim + c) = vec<half, 8>(0);\n"
    "        return;\n"
    "    }\n"
    "    uint grp = c >> p.gs_shift;\n"
    "    ulong gidx = ulong(tok) * ulong(p.ng) + ulong(grp);\n"
    "    half2 s2 = half2(embed_s[gidx]);\n"
    "    half zp = half(0.0h);\n"
    "    if (p.has_zeros != 0u) {\n"
    "        uchar zb = embed_z[gidx >> 1];\n"
    "        zp = half((gidx & 1ul) ? ((zb >> 4) & 0xFu) : (zb & 0xFu));\n"
    "    }\n"
    "    half2 b2 = half2(-(1024.0h + zp));\n"
    "    uint rw = *(device const uint *)(embed_w + ulong(tok) * (p.hidden_dim >> 1) + (c >> 1));\n"
    "    half2 q04 = (as_type<half2>((rw & 0x000F000Fu) | 0x64006400u) + b2) * s2;\n"
    "    half2 q15 = (as_type<half2>(((rw >> 4) & 0x000F000Fu) | 0x64006400u) + b2) * s2;\n"
    "    half2 q26 = (as_type<half2>(((rw >> 8) & 0x000F000Fu) | 0x64006400u) + b2) * s2;\n"
    "    half2 q37 = (as_type<half2>(((rw >> 12) & 0x000F000Fu) | 0x64006400u) + b2) * s2;\n"
    "    *(device vec<half, 8> *)(out + ulong(s) * p.hidden_dim + c) =\n"
    "        vec<half, 8>(q04.x, q15.x, q26.x, q37.x, q04.y, q15.y, q26.y, q37.y);\n"
    "}\n"
    "\n"
    "static inline bool bn_argmax_better(float ov, uint oi, float bv, uint bi)\n"
    "{\n"
    "    if (oi == 0xFFFFFFFFu) {\n"
    "        return false;\n"
    "    }\n"
    "    if (bi == 0xFFFFFFFFu) {\n"
    "        return true;\n"
    "    }\n"
    "    return (ov > bv) || (ov == bv && oi < bi);\n"
    "}\n"
    "\n"
    "kernel void llm_bn_argmax_stage1(\n"
    "    device const half *logits [[buffer(0)]],\n"
    "    device float *part_v [[buffer(1)]],\n"
    "    device uint *part_i [[buffer(2)]],\n"
    "    device uint *out_idx [[buffer(3)]],\n"
    "    constant llm_bn_argmax_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    float best_v = -INFINITY;\n"
    "    uint best_i = 0xFFFFFFFFu;\n"
    "    uint stride = p.num_blocks * 256u;\n"
    "    for (uint i = tgid * 256u + uint(tid); i < p.vocab_size; i += stride) {\n"
    "        float v = float(logits[p.row_off + ulong(i)]);\n"
    "        if (!isnan(v) && bn_argmax_better(v, i, best_v, best_i)) {\n"
    "            best_v = v;\n"
    "            best_i = i;\n"
    "        }\n"
    "    }\n"
    "    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
    "        float ov = simd_shuffle_down(best_v, d);\n"
    "        uint oi = simd_shuffle_down(best_i, d);\n"
    "        if (bn_argmax_better(ov, oi, best_v, best_i)) {\n"
    "            best_v = ov;\n"
    "            best_i = oi;\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sg_v[8];\n"
    "    threadgroup uint sg_i[8];\n"
    "    if (simd_id == 0u) {\n"
    "        sg_v[sg] = best_v;\n"
    "        sg_i[sg] = best_i;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        best_v = (simd_id < 8u) ? sg_v[simd_id] : -INFINITY;\n"
    "        best_i = (simd_id < 8u) ? sg_i[simd_id] : 0xFFFFFFFFu;\n"
    "        for (ushort d = 4u; d > 0u; d >>= 1) {\n"
    "            float ov = simd_shuffle_down(best_v, d);\n"
    "            uint oi = simd_shuffle_down(best_i, d);\n"
    "            if (bn_argmax_better(ov, oi, best_v, best_i)) {\n"
    "                best_v = ov;\n"
    "                best_i = oi;\n"
    "            }\n"
    "        }\n"
    "        if (simd_id == 0u) {\n"
    "            if (p.num_blocks == 1u) {\n"
    "                out_idx[0] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;\n"
    "            } else {\n"
    "                part_v[tgid] = best_v;\n"
    "                part_i[tgid] = best_i;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_bn_argmax_stage2(\n"
    "    device const float *part_v [[buffer(0)]],\n"
    "    device const uint *part_i [[buffer(1)]],\n"
    "    device uint *out_idx [[buffer(2)]],\n"
    "    constant uint &num_blocks [[buffer(3)]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    float best_v = (uint(tid) < num_blocks) ? part_v[tid] : -INFINITY;\n"
    "    uint best_i = (uint(tid) < num_blocks) ? part_i[tid] : 0xFFFFFFFFu;\n"
    "    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
    "        float ov = simd_shuffle_down(best_v, d);\n"
    "        uint oi = simd_shuffle_down(best_i, d);\n"
    "        if (bn_argmax_better(ov, oi, best_v, best_i)) {\n"
    "            best_v = ov;\n"
    "            best_i = oi;\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sg_v[8];\n"
    "    threadgroup uint sg_i[8];\n"
    "    if (simd_id == 0u) {\n"
    "        sg_v[sg] = best_v;\n"
    "        sg_i[sg] = best_i;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        best_v = (simd_id < 8u) ? sg_v[simd_id] : -INFINITY;\n"
    "        best_i = (simd_id < 8u) ? sg_i[simd_id] : 0xFFFFFFFFu;\n"
    "        for (ushort d = 4u; d > 0u; d >>= 1) {\n"
    "            float ov = simd_shuffle_down(best_v, d);\n"
    "            uint oi = simd_shuffle_down(best_i, d);\n"
    "            if (bn_argmax_better(ov, oi, best_v, best_i)) {\n"
    "                best_v = ov;\n"
    "                best_i = oi;\n"
    "            }\n"
    "        }\n"
    "        if (simd_id == 0u) {\n"
    "            out_idx[0] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_bn_f16_gemv_m1(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const half *w [[buffer(1)]],\n"
    "    device half *c [[buffer(2)]],\n"
    "    constant llm_bn_f16_gemm_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row0 = (tgid * 4u + uint(sg)) * 4u;\n"
    "    if (row0 >= p.n) {\n"
    "        return;\n"
    "    }\n"
    "    uint k = p.k;\n"
    "    uint rows[4];\n"
    "    for (uint r = 0u; r < 4u; r++) {\n"
    "        rows[r] = min(row0 + r, p.n - 1u);\n"
    "    }\n"
    "    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    uint k8 = k >> 3;\n"
    "    for (uint idx = simd_id; idx < k8; idx += 32u) {\n"
    "        vec<half, 8> av = ((device const vec<half, 8> *)a)[idx];\n"
    "        float4 a0 = float4(av[0], av[1], av[2], av[3]);\n"
    "        float4 a1 = float4(av[4], av[5], av[6], av[7]);\n"
    "        for (uint r = 0u; r < 4u; r++) {\n"
    "            vec<half, 8> wv =\n"
    "                ((device const vec<half, 8> *)(w + ulong(rows[r]) * k))[idx];\n"
    "            acc[r] += dot(a0, float4(wv[0], wv[1], wv[2], wv[3])) +\n"
    "                      dot(a1, float4(wv[4], wv[5], wv[6], wv[7]));\n"
    "        }\n"
    "    }\n"
    "    for (uint r = 0u; r < 4u; r++) {\n"
    "        float s = simd_sum(acc[r]);\n"
    "        if (simd_id == 0u && row0 + r < p.n) {\n"
    "            c[row0 + r] = half(s);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_bn_f16_gemm_nt(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const half *w [[buffer(1)]],\n"
    "    device half *c [[buffer(2)]],\n"
    "    constant llm_bn_f16_gemm_params &p [[buffer(3)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 32u, BN = 32u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD;\n"
    "    constexpr uint LDB = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u) / 16u];\n"
    "    threadgroup half *stage = (threadgroup half *)smem_vec;\n"
    "\n"
    "    uint span = 4u * p.tiles_n;\n"
    "    uint band = group / span;\n"
    "    uint first = band * 4u;\n"
    "    uint rows = min(4u, p.tiles_m - first);\n"
    "    uint within = group - band * span;\n"
    "    uint row0 = (first + within % rows) * BM;\n"
    "    uint col0 = (within / rows) * BN;\n"
    "\n"
    "    uint sg_row = sg >> 1;\n"
    "    uint sg_col = sg & 1u;\n"
    "    simdgroup_matrix<float, 8, 8> acc[2][2];\n"
    "    for (uint i = 0u; i < 2u; i++) {\n"
    "        for (uint j = 0u; j < 2u; j++) {\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    uint t64 = tid & 63u;\n"
    "    uint r_t = t64 >> 1;\n"
    "    uint c_t = (t64 & 1u) * 8u;\n"
    "    bool is_a = tid < 64u;\n"
    "    uint k = p.k;\n"
    "    bool a_in = row0 + r_t < p.m;\n"
    "    bool w_in = col0 + r_t < p.n;\n"
    "    device const half *ap = a + ulong(a_in ? row0 + r_t : 0u) * k + c_t;\n"
    "    device const half *wp = w + ulong(w_in ? col0 + r_t : 0u) * k + c_t;\n"
    "\n"
    "#define LOAD_BN_F16_STAGE(k0_v, stg) { \\\n"
    "    if (is_a) { \\\n"
    "        *(threadgroup vec<half, 8> *)((stg) + r_t * LDA + c_t) = \\\n"
    "            a_in ? *(device const vec<half, 8> *)(ap + (k0_v)) : vec<half, 8>(0); \\\n"
    "    } else { \\\n"
    "        threadgroup half *bs_ = (stg) + BM * LDA; \\\n"
    "        vec<half, 8> wv = \\\n"
    "            w_in ? *(device const vec<half, 8> *)(wp + (k0_v)) : vec<half, 8>(0); \\\n"
    "        bs_[(c_t + 0u) * LDB + r_t] = wv[0]; bs_[(c_t + 1u) * LDB + r_t] = wv[1]; \\\n"
    "        bs_[(c_t + 2u) * LDB + r_t] = wv[2]; bs_[(c_t + 3u) * LDB + r_t] = wv[3]; \\\n"
    "        bs_[(c_t + 4u) * LDB + r_t] = wv[4]; bs_[(c_t + 5u) * LDB + r_t] = wv[5]; \\\n"
    "        bs_[(c_t + 6u) * LDB + r_t] = wv[6]; bs_[(c_t + 7u) * LDB + r_t] = wv[7]; \\\n"
    "    } \\\n"
    "}\n"
    "\n"
    "    LOAD_BN_F16_STAGE(0u, stage)\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint cur = 0u;\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        uint kn = k0 + BK;\n"
    "        if (kn < k) {\n"
    "            LOAD_BN_F16_STAGE(kn, stage + (cur ^ 1u) * STAGE)\n"
    "        }\n"
    "        threadgroup const half *as = stage + cur * STAGE + sg_row * 16u * LDA;\n"
    "        threadgroup const half *bs = stage + cur * STAGE + BM * LDA + sg_col * 16u;\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma0, ma1, mb0, mb1;\n"
    "            simdgroup_load(ma0, as + kk, LDA);\n"
    "            simdgroup_load(ma1, as + 8u * LDA + kk, LDA);\n"
    "            simdgroup_load(mb0, bs + kk * LDB, LDB);\n"
    "            simdgroup_load(mb1, bs + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);\n"
    "            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);\n"
    "            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);\n"
    "            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);\n"
    "        }\n"
    "        if (kn < k) {\n"
    "            cur ^= 1u;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "#undef LOAD_BN_F16_STAGE\n"
    "\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    constexpr uint CS = BN + PAD;\n"
    "    for (uint i = 0u; i < 2u; i++) {\n"
    "        for (uint j = 0u; j < 2u; j++) {\n"
    "            simdgroup_store(acc[i][j],\n"
    "                            cblk + (sg_row * 16u + i * 8u) * CS + sg_col * 16u + j * 8u,\n"
    "                            CS);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (row0 + BM <= p.m && col0 + BN <= p.n && (p.n & 7u) == 0u) {\n"
    "        for (uint idx = tid; idx < BM * 4u; idx += 128u) {\n"
    "            uint lr = idx >> 2;\n"
    "            uint lc = (idx & 3u) << 3;\n"
    "            threadgroup const float *e = cblk + lr * CS + lc;\n"
    "            *(device vec<half, 8> *)(c + ulong(row0 + lr) * p.n + col0 + lc) =\n"
    "                vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                             half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "        }\n"
    "    } else {\n"
    "        for (uint idx = tid; idx < BM * BN; idx += 128u) {\n"
    "            uint lr = idx / BN;\n"
    "            uint lc = idx - lr * BN;\n"
    "            if (row0 + lr < p.m && col0 + lc < p.n) {\n"
    "                c[ulong(row0 + lr) * p.n + col0 + lc] = half(cblk[lr * CS + lc]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "struct llm_bn_gather_last_params {\n"
    "    uint batch;\n"
    "    uint seq_q;\n"
    "    uint hidden_dim;\n"
    "};\n"
    "\n"
    "struct llm_bn_argmax_batch_params {\n"
    "    uint vocab_size;\n"
    "    uint num_blocks;\n"
    "    uint num_rows;\n"
    "};\n"
    "\n"
    "kernel void llm_bn_gather_last_f16(\n"
    "    device const half *src [[buffer(0)]],\n"
    "    device half *dst [[buffer(1)]],\n"
    "    constant llm_bn_gather_last_params &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint h8 = p.hidden_dim >> 3;\n"
    "    ulong total = ulong(p.batch) * ulong(h8);\n"
    "    if (ulong(gid) >= total) {\n"
    "        return;\n"
    "    }\n"
    "    uint b = gid / h8;\n"
    "    uint c = (gid - b * h8) << 3;\n"
    "    ulong src_row = ulong(b) * ulong(p.seq_q) + ulong(p.seq_q - 1u);\n"
    "    *(device vec<half, 8> *)(dst + ulong(b) * p.hidden_dim + c) =\n"
    "        *(device const vec<half, 8> *)(src + src_row * p.hidden_dim + c);\n"
    "}\n"
    "\n"
    "kernel void llm_bn_argmax_batch_stage1(\n"
    "    device const half *logits [[buffer(0)]],\n"
    "    device float *part_v [[buffer(1)]],\n"
    "    device uint *part_i [[buffer(2)]],\n"
    "    device uint *out_idx [[buffer(3)]],\n"
    "    constant llm_bn_argmax_batch_params &p [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row = tgid.y;\n"
    "    uint blk = tgid.x;\n"
    "    if (row >= p.num_rows || blk >= p.num_blocks) {\n"
    "        return;\n"
    "    }\n"
    "    ulong row_off = ulong(row) * ulong(p.vocab_size);\n"
    "    float best_v = -INFINITY;\n"
    "    uint best_i = 0xFFFFFFFFu;\n"
    "    uint stride = p.num_blocks * 256u;\n"
    "    for (uint i = blk * 256u + uint(tid); i < p.vocab_size; i += stride) {\n"
    "        float v = float(logits[row_off + ulong(i)]);\n"
    "        if (!isnan(v) && bn_argmax_better(v, i, best_v, best_i)) {\n"
    "            best_v = v;\n"
    "            best_i = i;\n"
    "        }\n"
    "    }\n"
    "    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
    "        float ov = simd_shuffle_down(best_v, d);\n"
    "        uint oi = simd_shuffle_down(best_i, d);\n"
    "        if (bn_argmax_better(ov, oi, best_v, best_i)) {\n"
    "            best_v = ov;\n"
    "            best_i = oi;\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sg_v[8];\n"
    "    threadgroup uint sg_i[8];\n"
    "    if (simd_id == 0u) {\n"
    "        sg_v[sg] = best_v;\n"
    "        sg_i[sg] = best_i;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        best_v = (simd_id < 8u) ? sg_v[simd_id] : -INFINITY;\n"
    "        best_i = (simd_id < 8u) ? sg_i[simd_id] : 0xFFFFFFFFu;\n"
    "        for (ushort d = 4u; d > 0u; d >>= 1) {\n"
    "            float ov = simd_shuffle_down(best_v, d);\n"
    "            uint oi = simd_shuffle_down(best_i, d);\n"
    "            if (bn_argmax_better(ov, oi, best_v, best_i)) {\n"
    "                best_v = ov;\n"
    "                best_i = oi;\n"
    "            }\n"
    "        }\n"
    "        if (simd_id == 0u) {\n"
    "            if (p.num_blocks == 1u) {\n"
    "                out_idx[row] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;\n"
    "            } else {\n"
    "                ulong slot = ulong(row) * ulong(p.num_blocks) + ulong(blk);\n"
    "                part_v[slot] = best_v;\n"
    "                part_i[slot] = best_i;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_bn_argmax_batch_stage2(\n"
    "    device const float *part_v [[buffer(0)]],\n"
    "    device const uint *part_i [[buffer(1)]],\n"
    "    device uint *out_idx [[buffer(2)]],\n"
    "    constant llm_bn_argmax_batch_params &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row = tgid.y;\n"
    "    if (row >= p.num_rows) {\n"
    "        return;\n"
    "    }\n"
    "    ulong base = ulong(row) * ulong(p.num_blocks);\n"
    "    float best_v = (uint(tid) < p.num_blocks) ? part_v[base + uint(tid)] : -INFINITY;\n"
    "    uint best_i = (uint(tid) < p.num_blocks) ? part_i[base + uint(tid)] : 0xFFFFFFFFu;\n"
    "    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
    "        float ov = simd_shuffle_down(best_v, d);\n"
    "        uint oi = simd_shuffle_down(best_i, d);\n"
    "        if (bn_argmax_better(ov, oi, best_v, best_i)) {\n"
    "            best_v = ov;\n"
    "            best_i = oi;\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sg_v[8];\n"
    "    threadgroup uint sg_i[8];\n"
    "    if (simd_id == 0u) {\n"
    "        sg_v[sg] = best_v;\n"
    "        sg_i[sg] = best_i;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        best_v = (simd_id < 8u) ? sg_v[simd_id] : -INFINITY;\n"
    "        best_i = (simd_id < 8u) ? sg_i[simd_id] : 0xFFFFFFFFu;\n"
    "        for (ushort d = 4u; d > 0u; d >>= 1) {\n"
    "            float ov = simd_shuffle_down(best_v, d);\n"
    "            uint oi = simd_shuffle_down(best_i, d);\n"
    "            if (bn_argmax_better(ov, oi, best_v, best_i)) {\n"
    "                best_v = ov;\n"
    "                best_i = oi;\n"
    "            }\n"
    "        }\n"
    "        if (simd_id == 0u) {\n"
    "            out_idx[row] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;\n"
    "        }\n"
    "    }\n"
    "}\n";

static pthread_once_t llm_bn_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t llm_bn_pcores = 1u;

static void detect_llm_bn_pcores(void)
{
    uint32_t c = 0u;
    size_t sz = sizeof c;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &c, &sz, NULL, 0) != 0 ||
        c == 0u) {
        c = 1u;
    }
    if (c > BM_MLOPS_MAX_THREADS) {
        c = BM_MLOPS_MAX_THREADS;
    }
    llm_bn_pcores = c;
}

static uint32_t get_llm_bn_pcores(void)
{
    pthread_once(&llm_bn_pcores_once, detect_llm_bn_pcores);
    return llm_bn_pcores;
}

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    return __builtin_mul_overflow(a, b, out);
}

static uint32_t gs_shift(uint32_t gs)
{
    if (gs == 32u) {
        return 5u;
    }
    if (gs == 64u) {
        return 6u;
    }
    return 7u;
}

static int valid_mode(bm_llm_mode mode)
{
    return mode == BM_LLM_AUTO || mode == BM_LLM_GPU || mode == BM_LLM_HETERO;
}

static int valid_sample_params(const bm_llm_sample_params *p)
{
    if (p == NULL) {
        return 1;
    }
    if (!isfinite(p->temperature) || p->temperature < 0.0f) {
        return 0;
    }
    if (p->temperature == 0.0f) {
        if (p->top_p != 0.0f &&
            (!isfinite(p->top_p) || p->top_p < 0.0f || p->top_p > 1.0f)) {
            return 0;
        }
        return 1;
    }
    if (!isfinite(p->top_p) || p->top_p <= 0.0f || p->top_p > 1.0f) {
        return 0;
    }
    return 1;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static int should_use_hetero(const bm_llm_bitnet_desc *d, uint32_t seq_q,
                             uint32_t pos_offset)
{
    const bm_transformer_bitnet_desc *ld = &d->layer;
    if (seq_q == 1u) {
        if (ld->act_mode != BM_BITNET_A4) {
            return 0;
        }
        const uint64_t lm_elems =
            (uint64_t)d->vocab_size * (uint64_t)ld->hidden_dim;
        if (lm_elems > BM_LLM_BN_CPU_LM_MAX_ELEMS) {
            return 0;
        }
        const uint64_t seq_kv = (uint64_t)pos_offset + 1ull;
        const uint64_t total_kv_bytes =
            (uint64_t)d->num_layers * 2ull * (uint64_t)ld->heads_kv * seq_kv *
            (uint64_t)ld->head_dim * 2ull;
        const uint64_t n_qkv =
            (uint64_t)ld->hidden_dim +
            2ull * (uint64_t)ld->heads_kv * (uint64_t)ld->head_dim;
        const uint64_t kw_h = (uint64_t)bm_bitnet_k_words(ld->hidden_dim);
        const uint64_t kw_i =
            (uint64_t)bm_bitnet_k_words(ld->intermediate_dim);
        const uint64_t layer_w_bytes =
            ((n_qkv + (uint64_t)ld->hidden_dim + 2ull * ld->intermediate_dim) *
                 kw_h +
             (uint64_t)ld->hidden_dim * kw_i) *
            8ull;
        const uint64_t total_w_bytes = (uint64_t)d->num_layers * layer_w_bytes;
        return total_kv_bytes <= BM_LLM_BN_CPU_DECODE_MAX_TOTAL_KV_BYTES &&
               total_w_bytes <= BM_LLM_BN_CPU_DECODE_MAX_TOTAL_W_BYTES;
    }
    if (ld->act_mode == BM_BITNET_A4) {
        if (!bm_sme_bi32_present() || seq_q < BM_LLM_BN_HETERO_MIN_SEQ_A4) {
            return 0;
        }
    } else {
        if (!bm_sme_i8_present() || seq_q < BM_LLM_BN_HETERO_MIN_SEQ_A8) {
            return 0;
        }
    }
    double h = (double)ld->hidden_dim;
    double inter = (double)ld->intermediate_dim;
    double n_qkv = h + 2.0 * (double)ld->heads_kv * (double)ld->head_dim;
    double flops = 2.0 * (double)seq_q * (h * n_qkv + h * h + 3.0 * h * inter);
    double min_f = (ld->act_mode == BM_BITNET_A4)
                       ? BM_LLM_BN_HETERO_MIN_FLOPS_A4
                       : BM_LLM_BN_HETERO_MIN_FLOPS_A8;
    return flops >= min_f;
}

bm_status bm_llm_bitnet_desc_check(const bm_llm_bitnet_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->num_layers == 0u || desc->num_layers > BM_LLM_MAX_LAYERS) {
        return BM_ERR_ARG;
    }
    if (desc->vocab_size == 0u || desc->vocab_size > (uint32_t)INT32_MAX) {
        return BM_ERR_ARG;
    }
    if (desc->embed_is_w4a16 != 0 && desc->embed_is_w4a16 != 1) {
        return BM_ERR_ARG;
    }
    if (desc->lm_head_has_zeros != 0 && desc->lm_head_has_zeros != 1) {
        return BM_ERR_ARG;
    }
    if (desc->lm_head_is_fp16 != 0 && desc->lm_head_is_fp16 != 1) {
        return BM_ERR_ARG;
    }
    if (desc->lm_head_is_fp16 != 0 && desc->lm_head_has_zeros != 0) {
        return BM_ERR_ARG;
    }

    bm_status st = bm_transformer_bitnet_desc_check(&desc->layer);
    if (st != BM_OK) {
        return st;
    }

    const int uses_w4 = (desc->embed_is_w4a16 != 0 || desc->lm_head_is_fp16 == 0);
    const uint32_t gs = desc->lm_head_group_size;
    const size_t v = desc->vocab_size;
    const size_t h = desc->layer.hidden_dim;
    if (uses_w4) {
        if (!bm_qgemm_group_size_valid(gs) || (h % (size_t)gs) != 0u) {
            return BM_ERR_ARG;
        }
    } else if (gs != 0u && !bm_qgemm_group_size_valid(gs)) {
        return BM_ERR_ARG;
    }

    size_t tmp = 0u;
    if (mul_sz_ovf(v, 2u, &tmp)) {
        return BM_ERR_RANGE;
    }
    if (desc->embed_is_w4a16) {
        size_t sc = bm_qgemm_scales_count(v, h, gs);
        if (bm_qgemm_w_bytes(v, h) == 0u || sc == 0u ||
            mul_sz_ovf(sc, 2u, &tmp) || bm_qgemm_zeros_bytes(v, h, gs) == 0u) {
            return BM_ERR_RANGE;
        }
    } else {
        if (mul_sz_ovf(v, h, &tmp) || mul_sz_ovf(tmp, 2u, &tmp)) {
            return BM_ERR_RANGE;
        }
    }
    if (desc->lm_head_is_fp16) {
        if (mul_sz_ovf(v, h, &tmp) || mul_sz_ovf(tmp, 2u, &tmp)) {
            return BM_ERR_RANGE;
        }
    } else {
        size_t sc = bm_qgemm_scales_count(v, h, gs);
        if (bm_qgemm_w_bytes(v, h) == 0u || sc == 0u ||
            mul_sz_ovf(sc, 2u, &tmp) ||
            (desc->lm_head_has_zeros && bm_qgemm_zeros_bytes(v, h, gs) == 0u)) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

static void free_hetero_lm_head(bm_llm_bitnet *llm)
{
    bm_qgemm_hetero_free(llm->h_lm_head);
    llm->h_lm_head = NULL;
    llm->hetero_lm_seq_q = 0u;
}

static bm_status ensure_scratch_locked(bm_llm_bitnet *llm, uint32_t seq_q,
                                       char *message, size_t message_size)
{
    if (seq_q <= llm->scratch_seq_q && llm->sc_tokens != nil &&
        llm->sc_h[0] != nil && llm->sc_h[1] != nil) {
        return BM_OK;
    }
    size_t tok_b = 0u, h_b = 0u;
    if (mul_sz_ovf((size_t)seq_q, sizeof(uint32_t), &tok_b) ||
        mul_sz_ovf((size_t)seq_q, (size_t)llm->desc.layer.hidden_dim, &h_b) ||
        mul_sz_ovf(h_b, 2u, &h_b)) {
        set_msg(message, message_size, "BitNet LLM scratch byte overflow");
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> tb =
        [llm->device newBufferWithLength:tok_b
                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> h0 =
        [llm->device newBufferWithLength:h_b
                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> h1 =
        [llm->device newBufferWithLength:h_b
                                 options:MTLResourceStorageModeShared];
    if (tb == nil || h0 == nil || h1 == nil) {
        set_msg(message, message_size,
                "cannot allocate BitNet LLM scratch buffers");
        return BM_ERR_MEMORY;
    }
    llm->sc_tokens = tb;
    llm->sc_h[0] = h0;
    llm->sc_h[1] = h1;
    llm->scratch_seq_q = seq_q;
    return BM_OK;
}

static bm_status ensure_argmax_scratch_locked(bm_llm_bitnet *llm,
                                              uint32_t need_rows, char *message,
                                              size_t message_size)
{
    if (need_rows <= llm->argmax_rows_cap && llm->sc_argmax_v != nil &&
        llm->sc_argmax_i != nil && llm->sc_argmax != nil) {
        return BM_OK;
    }
    size_t v_b = 0u, i_b = 0u, o_b = 0u;
    if (mul_sz_ovf((size_t)need_rows, BM_LLM_BN_ARGMAX_MAX_BLOCKS, &v_b) ||
        mul_sz_ovf(v_b, sizeof(float), &v_b) ||
        mul_sz_ovf((size_t)need_rows, BM_LLM_BN_ARGMAX_MAX_BLOCKS, &i_b) ||
        mul_sz_ovf(i_b, sizeof(uint32_t), &i_b) ||
        mul_sz_ovf((size_t)need_rows, sizeof(uint32_t), &o_b)) {
        set_msg(message, message_size, "BitNet argmax scratch byte overflow");
        return BM_ERR_RANGE;
    }
    if (o_b < 16u) {
        o_b = 16u;
    }
    id<MTLBuffer> av =
        [llm->device newBufferWithLength:v_b
                                 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> ai =
        [llm->device newBufferWithLength:i_b
                                 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> ao =
        [llm->device newBufferWithLength:o_b
                                 options:MTLResourceStorageModeShared];
    if (av == nil || ai == nil || ao == nil) {
        set_msg(message, message_size, "cannot allocate BitNet argmax scratch");
        return BM_ERR_MEMORY;
    }
    memset(ao.contents, 0, o_b);
    llm->sc_argmax_v = av;
    llm->sc_argmax_i = ai;
    llm->sc_argmax = ao;
    llm->argmax_rows_cap = need_rows;
    return BM_OK;
}

static bm_status ensure_logits_batch_scratch_locked(bm_llm_bitnet *llm,
                                                    uint32_t need_batch,
                                                    char *message,
                                                    size_t message_size)
{
    if (need_batch <= llm->logits_batch_cap && llm->sc_logits_batch != nil) {
        return BM_OK;
    }
    size_t lb = 0u;
    if (mul_sz_ovf((size_t)need_batch, (size_t)llm->desc.vocab_size, &lb) ||
        mul_sz_ovf(lb, 2u, &lb)) {
        set_msg(message, message_size,
                "BitNet batch logits scratch byte overflow");
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> b =
        [llm->device newBufferWithLength:lb
                                 options:MTLResourceStorageModePrivate];
    if (b == nil) {
        set_msg(message, message_size,
                "cannot allocate private BitNet batch logits scratch");
        return BM_ERR_MEMORY;
    }
    llm->sc_logits_batch = b;
    llm->logits_batch_cap = need_batch;
    return BM_OK;
}

static bm_status ensure_hetero_lm_head_locked(bm_llm_bitnet *llm, uint32_t rows,
                                              char *message,
                                              size_t message_size)
{
    if (llm->hetero_lm_seq_q == rows && llm->h_lm_head != NULL) {
        return BM_OK;
    }
    free_hetero_lm_head(llm);
    bm_status st = bm_qgemm_hetero_create(
        llm->device, llm->queue, rows, llm->desc.vocab_size,
        llm->desc.layer.hidden_dim, llm->desc.lm_head_group_size,
        llm->desc.lm_head_has_zeros, &llm->h_lm_head, message, message_size);
    if (st != BM_OK) {
        return st;
    }
    llm->hetero_lm_seq_q = rows;
    return BM_OK;
}

bm_status bm_llm_bitnet_create(void *device, void *queue,
                               const bm_llm_bitnet_desc *desc,
                               bm_llm_bitnet **out, char *message,
                               size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_status st = bm_llm_bitnet_desc_check(desc);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid BitNet LLM descriptor");
        return st;
    }

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device mismatch");
            return BM_ERR_ARG;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "cannot create command queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size, "cannot create shared event");
            return BM_ERR_METAL;
        }

        bm_llm_bitnet *llm = calloc(1, sizeof *llm);
        if (llm == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&llm->lock, NULL);
        llm->desc = *desc;
        llm->n_qkv = desc->layer.hidden_dim +
                     2u * desc->layer.heads_kv * desc->layer.head_dim;
        llm->n_gate_up = 2u * desc->layer.intermediate_dim;
        llm->device = dev;
        llm->queue = q;
        llm->event = ev;

        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev
            newLibraryWithSource:[NSString stringWithUTF8String:llm_bitnet_msl]
                         options:opts
                           error:&err];
        if (lib == nil) {
            set_msg(message, message_size,
                    err ? err.localizedDescription.UTF8String
                        : "failed to compile BitNet LLM Metal kernels");
            bm_llm_bitnet_free(llm);
            return BM_ERR_METAL;
        }

        struct {
            NSString *name;
            id<MTLComputePipelineState> __strong *slot;
        } targets[9] = {
            {@"llm_bn_embed_f16", &llm->p_embed_f16},
            {@"llm_bn_embed_w4a16", &llm->p_embed_w4a16},
            {@"llm_bn_gather_last_f16", &llm->p_gather_last_f16},
            {@"llm_bn_argmax_stage1", &llm->p_argmax_s1},
            {@"llm_bn_argmax_stage2", &llm->p_argmax_s2},
            {@"llm_bn_argmax_batch_stage1", &llm->p_argmax_batch_s1},
            {@"llm_bn_argmax_batch_stage2", &llm->p_argmax_batch_s2},
            {@"llm_bn_f16_gemv_m1", &llm->p_f16_gemv_m1},
            {@"llm_bn_f16_gemm_nt", &llm->p_f16_gemm_nt},
        };
        for (int i = 0; i < 9; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:targets[i].name];
            if (fn == nil) {
                set_msg(message, message_size,
                        "missing BitNet LLM Metal function");
                bm_llm_bitnet_free(llm);
                return BM_ERR_METAL;
            }
            *targets[i].slot = [dev newComputePipelineStateWithFunction:fn
                                                                  error:&err];
            if (*targets[i].slot == nil) {
                set_msg(message, message_size,
                        err ? err.localizedDescription.UTF8String
                            : "failed to create BitNet LLM compute pipeline");
                bm_llm_bitnet_free(llm);
                return BM_ERR_METAL;
            }
        }

        llm->dummy_zeros =
            [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
        llm->sc_argmax_v =
            [dev newBufferWithLength:BM_LLM_BN_ARGMAX_MAX_BLOCKS * sizeof(float)
                             options:MTLResourceStorageModePrivate];
        llm->sc_argmax_i =
            [dev newBufferWithLength:BM_LLM_BN_ARGMAX_MAX_BLOCKS *
                                     sizeof(uint32_t)
                             options:MTLResourceStorageModePrivate];
        llm->sc_argmax =
            [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
        llm->sc_logits_1 =
            [dev newBufferWithLength:(size_t)desc->vocab_size * 2u
                             options:MTLResourceStorageModeShared];
        if (!llm->dummy_zeros || !llm->sc_argmax_v || !llm->sc_argmax_i ||
            !llm->sc_argmax || !llm->sc_logits_1) {
            set_msg(message, message_size,
                    "cannot allocate BitNet LLM permanent scratch buffers");
            bm_llm_bitnet_free(llm);
            return BM_ERR_MEMORY;
        }
        llm->argmax_rows_cap = 1u;
        memset(llm->dummy_zeros.contents, 0, 16u);
        memset(llm->sc_argmax.contents, 0, 16u);

        st = bm_transformer_bitnet_create((__bridge void *)dev,
                                          (__bridge void *)q, &desc->layer,
                                          &llm->layer_exec, message,
                                          message_size);
        if (st == BM_OK && !desc->lm_head_is_fp16) {
            st = bm_gpu_qgemm_create(dev, q, &llm->gpu_qgemm, message,
                                     message_size);
            if (st == BM_OK) {
                st = bm_gpu_qgemm_prepare(
                    llm->gpu_qgemm, 1u, desc->vocab_size,
                    desc->layer.hidden_dim, desc->lm_head_group_size,
                    desc->lm_head_has_zeros, message, message_size);
            }
        }
        if (st == BM_OK) {
            st = bm_gpu_mlops_create((__bridge void *)dev, (__bridge void *)q,
                                     &llm->mlops);
            if (st == BM_OK) {
                st = bm_gpu_mlops_prepare(llm->mlops, BM_MLOPS_F16);
            }
            if (st != BM_OK) {
                set_msg(message, message_size,
                        "failed to prepare BitNet LLM GPU mlops engine");
            }
        }
        if (st != BM_OK) {
            bm_llm_bitnet_free(llm);
            return st;
        }
        *out = llm;
    }
    return BM_OK;
}

void bm_llm_bitnet_free(bm_llm_bitnet *llm)
{
    if (llm == NULL) {
        return;
    }
    free_hetero_lm_head(llm);
    bm_transformer_bitnet_free(llm->layer_exec);
    bm_gpu_qgemm_free(llm->gpu_qgemm);
    bm_gpu_mlops_free(llm->mlops);

    llm->p_embed_f16 = nil;
    llm->p_embed_w4a16 = nil;
    llm->p_gather_last_f16 = nil;
    llm->p_argmax_s1 = nil;
    llm->p_argmax_s2 = nil;
    llm->p_argmax_batch_s1 = nil;
    llm->p_argmax_batch_s2 = nil;
    llm->p_f16_gemv_m1 = nil;
    llm->p_f16_gemm_nt = nil;
    llm->dummy_zeros = nil;
    llm->sc_argmax_v = nil;
    llm->sc_argmax_i = nil;
    llm->sc_argmax = nil;
    llm->sc_logits_1 = nil;
    llm->sc_logits_batch = nil;
    llm->sc_tokens = nil;
    llm->sc_h[0] = nil;
    llm->sc_h[1] = nil;
    llm->event = nil;
    llm->queue = nil;
    llm->device = nil;
    pthread_mutex_destroy(&llm->lock);
    free(llm);
}

static bm_status prepare_locked(bm_llm_bitnet *llm, uint32_t seq_q,
                                uint32_t pos_offset, bm_llm_mode mode,
                                char *message, size_t message_size)
{
    @autoreleasepool {
        bm_status st = ensure_scratch_locked(llm, seq_q, message, message_size);
        if (st != BM_OK) {
            return st;
        }
        bm_transformer_mode tmode = BM_TRANSFORMER_GPU;
        if (mode == BM_LLM_HETERO ||
            (mode == BM_LLM_AUTO &&
             should_use_hetero(&llm->desc, seq_q, pos_offset))) {
            tmode = BM_TRANSFORMER_HETERO;
        }
        st = bm_transformer_bitnet_prepare(llm->layer_exec, seq_q, pos_offset,
                                           tmode, message, message_size);
        if (st != BM_OK) {
            return st;
        }
        if (!llm->desc.lm_head_is_fp16) {
            st = bm_gpu_qgemm_prepare(
                llm->gpu_qgemm, seq_q, llm->desc.vocab_size,
                llm->desc.layer.hidden_dim, llm->desc.lm_head_group_size,
                llm->desc.lm_head_has_zeros, message, message_size);
            if (st != BM_OK) {
                return st;
            }
        }
    }
    return BM_OK;
}

bm_status bm_llm_bitnet_prepare(bm_llm_bitnet *llm, uint32_t seq_q,
                                uint32_t pos_offset, bm_llm_mode mode,
                                char *message, size_t message_size)
{
    if (llm == NULL || seq_q == 0u || !valid_mode(mode)) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)pos_offset + (uint64_t)seq_q >
        (uint64_t)llm->desc.layer.max_seq_len) {
        set_msg(message, message_size, "pos_offset + seq_q exceeds max_seq_len");
        return BM_ERR_RANGE;
    }
    pthread_mutex_lock(&llm->lock);
    bm_status st =
        prepare_locked(llm, seq_q, pos_offset, mode, message, message_size);
    pthread_mutex_unlock(&llm->lock);
    return st;
}

static int buf_ok(void *ptr, size_t need, int require_shared)
{
    if (ptr == NULL) {
        return 0;
    }
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)ptr;
    if (b.length < need) {
        return 0;
    }
    if (require_shared &&
        (b.storageMode == MTLStorageModePrivate || b.contents == NULL)) {
        return 0;
    }
    return 1;
}

static bm_status validate_model_weights(const bm_llm_bitnet *llm,
                                        const bm_llm_bitnet_weights *w,
                                        int require_shared)
{
    const bm_llm_bitnet_desc *d = &llm->desc;
    const bm_transformer_bitnet_desc *ld = &d->layer;
    const size_t v = d->vocab_size;
    const size_t h = ld->hidden_dim;
    const size_t inter = ld->intermediate_dim;
    const uint32_t gs = d->lm_head_group_size;

    // Embedding buffers
    if (d->embed_is_w4a16) {
        const size_t e_wb = bm_qgemm_w_bytes(v, h);
        const size_t e_sb = bm_qgemm_scales_count(v, h, gs) * 2u;
        if (!buf_ok(w->embed_w, e_wb, require_shared) ||
            !buf_ok(w->embed_s, e_sb, require_shared)) {
            return BM_ERR_ARG;
        }
        if (w->embed_z != NULL) {
            const size_t e_zb = bm_qgemm_zeros_bytes(v, h, gs);
            if (!buf_ok(w->embed_z, e_zb, require_shared)) {
                return BM_ERR_ARG;
            }
        }
    } else {
        if (!buf_ok(w->embed_w, v * h * 2u, require_shared) ||
            w->embed_s != NULL || w->embed_z != NULL) {
            return BM_ERR_ARG;
        }
    }

    // Final norm & LM head buffers
    const size_t nw_b = h * 2u;
    if (!buf_ok(w->norm_final_w, nw_b, require_shared)) {
        return BM_ERR_ARG;
    }
    if (d->lm_head_is_fp16) {
        if (!buf_ok(w->lm_head_w, v * h * 2u, require_shared) ||
            w->lm_head_s != NULL || w->lm_head_z != NULL) {
            return BM_ERR_ARG;
        }
    } else {
        const size_t l_wb = bm_qgemm_w_bytes(v, h);
        const size_t l_sb = bm_qgemm_scales_count(v, h, gs) * 2u;
        if (!buf_ok(w->lm_head_w, l_wb, require_shared) ||
            !buf_ok(w->lm_head_s, l_sb, require_shared)) {
            return BM_ERR_ARG;
        }
        if (d->lm_head_has_zeros) {
            const size_t l_zb = bm_qgemm_zeros_bytes(v, h, gs);
            if (!buf_ok(w->lm_head_z, l_zb, require_shared)) {
                return BM_ERR_ARG;
            }
        } else if (w->lm_head_z != NULL) {
            return BM_ERR_ARG;
        }
    }

    // All L BitNet layers' weights
    const size_t ffn_sub_b = inter * 2u;
    const size_t kw_h = bm_bitnet_k_words(ld->hidden_dim);
    const size_t kw_i = bm_bitnet_k_words(ld->intermediate_dim);
    const size_t qkv_wb = (size_t)llm->n_qkv * kw_h * sizeof(uint32_t);
    const size_t o_wb = h * kw_h * sizeof(uint32_t);
    const size_t gu_wb = (size_t)llm->n_gate_up * kw_h * sizeof(uint32_t);
    const size_t dn_wb = h * kw_i * sizeof(uint32_t);

    for (uint32_t l = 0u; l < d->num_layers; l++) {
        const bm_transformer_bitnet_weights *lw = &w->layers[l];
        if (!isfinite(lw->qkv_scale) || !isfinite(lw->o_scale) ||
            !isfinite(lw->gate_up_scale) || !isfinite(lw->down_scale)) {
            return BM_ERR_ARG;
        }
        if (((uintptr_t)lw->qkv_wsum & 3u) != 0u ||
            ((uintptr_t)lw->o_wsum & 3u) != 0u ||
            ((uintptr_t)lw->gate_up_wsum & 3u) != 0u ||
            ((uintptr_t)lw->down_wsum & 3u) != 0u) {
            return BM_ERR_ARG;
        }
        if (!buf_ok(lw->norm_attn_w, nw_b, require_shared) ||
            !buf_ok(lw->norm_ffn_w, nw_b, require_shared) ||
            !buf_ok(lw->qkv_pos, qkv_wb, require_shared) ||
            !buf_ok(lw->qkv_neg, qkv_wb, require_shared) ||
            !buf_ok(lw->o_pos, o_wb, require_shared) ||
            !buf_ok(lw->o_neg, o_wb, require_shared) ||
            !buf_ok(lw->gate_up_pos, gu_wb, require_shared) ||
            !buf_ok(lw->gate_up_neg, gu_wb, require_shared) ||
            !buf_ok(lw->down_pos, dn_wb, require_shared) ||
            !buf_ok(lw->down_neg, dn_wb, require_shared)) {
            return BM_ERR_ARG;
        }
        if (ld->has_sub_norm) {
            if (!buf_ok(lw->attn_sub_norm_w, nw_b, require_shared) ||
                !buf_ok(lw->ffn_sub_norm_w, ffn_sub_b, require_shared)) {
                return BM_ERR_ARG;
            }
        } else if (lw->attn_sub_norm_w != NULL || lw->ffn_sub_norm_w != NULL) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

static bm_status validate_operands(const bm_llm_bitnet *llm,
                                   const bm_llm_bitnet_weights *w,
                                   const bm_llm_bitnet_kv_cache *kv,
                                   uint32_t seq_q, uint32_t pos_offset,
                                   int logits_last_only, void *logits_buf,
                                   int has_argmax, void *argmax_buf,
                                   int require_shared)
{
    if (llm == NULL || w == NULL || kv == NULL || w->layers == NULL ||
        kv->k == NULL || kv->v == NULL || seq_q == 0u) {
        return BM_ERR_ARG;
    }
    if (logits_last_only != 0 && logits_last_only != 1) {
        return BM_ERR_ARG;
    }
    const bm_llm_bitnet_desc *d = &llm->desc;
    const bm_transformer_bitnet_desc *ld = &d->layer;
    if ((uint64_t)pos_offset + (uint64_t)seq_q > (uint64_t)ld->max_seq_len) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)seq_q * (uint64_t)(ld->hidden_dim >> 3) > UINT32_MAX ||
        (uint64_t)(ld->heads_q + 2u * ld->heads_kv) * seq_q *
                (ld->head_dim >> 3) >
            UINT32_MAX ||
        2ull * (uint64_t)ld->heads_kv * pos_offset * (ld->head_dim >> 3) >
            UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    const uint32_t lm_rows = logits_last_only ? 1u : seq_q;
    if (logits_buf == NULL) {
        if (!has_argmax || lm_rows != 1u) {
            return BM_ERR_ARG;
        }
    } else {
        size_t logits_b = 0u;
        if (mul_sz_ovf((size_t)lm_rows, (size_t)d->vocab_size, &logits_b) ||
            mul_sz_ovf(logits_b, 2u, &logits_b)) {
            return BM_ERR_RANGE;
        }
        if (!buf_ok(logits_buf, logits_b, require_shared)) {
            return BM_ERR_ARG;
        }
    }
    if (argmax_buf != NULL &&
        !buf_ok(argmax_buf, sizeof(uint32_t), require_shared)) {
        return BM_ERR_ARG;
    }

    bm_status wst = validate_model_weights(llm, w, require_shared);
    if (wst != BM_OK) {
        return wst;
    }

    const size_t kv_b = (size_t)ld->heads_kv * (size_t)ld->max_seq_len *
                        (size_t)ld->head_dim * 2u;
    for (uint32_t l = 0u; l < d->num_layers; l++) {
        if (!buf_ok(kv->k[l], kv_b, require_shared) ||
            !buf_ok(kv->v[l], kv_b, require_shared)) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

static bm_status validate_host_tokens(const uint32_t *tokens, uint32_t seq_q,
                                      uint32_t vocab_size)
{
    if (tokens == NULL) {
        return BM_ERR_ARG;
    }
    for (uint32_t i = 0u; i < seq_q; i++) {
        if (tokens[i] >= vocab_size) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

static void encode_embed_gpu(const bm_llm_bitnet *llm,
                             id<MTLComputeCommandEncoder> enc,
                             const bm_llm_bitnet_weights *weights,
                             id<MTLBuffer> tokens_buf, uint32_t seq_q)
{
    const bm_llm_bitnet_desc *d = &llm->desc;
    const uint32_t h = d->layer.hidden_dim;
    const uint32_t gs = d->lm_head_group_size;
    llm_bn_embed_params ep = {
        .seq_q = seq_q,
        .hidden_dim = h,
        .vocab_size = d->vocab_size,
        .ng = d->embed_is_w4a16 ? (h / gs) : 0u,
        .gs_shift = d->embed_is_w4a16 ? gs_shift(gs) : 0u,
        .has_zeros = (weights->embed_z != NULL) ? 1u : 0u,
    };
    const uint64_t tot = (uint64_t)seq_q * (uint64_t)(h >> 3);
    const uint32_t tg = tot < 256u ? 64u : 256u;
    if (d->embed_is_w4a16) {
        id<MTLBuffer> zbuf = weights->embed_z != NULL
                                 ? (__bridge id<MTLBuffer>)weights->embed_z
                                 : llm->dummy_zeros;
        [enc setComputePipelineState:llm->p_embed_w4a16];
        [enc setBuffer:tokens_buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)weights->embed_w
                offset:0
               atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)weights->embed_s
                offset:0
               atIndex:2];
        [enc setBuffer:zbuf offset:0 atIndex:3];
        [enc setBuffer:llm->sc_h[0] offset:0 atIndex:4];
        [enc setBytes:&ep length:sizeof ep atIndex:5];
    } else {
        [enc setComputePipelineState:llm->p_embed_f16];
        [enc setBuffer:tokens_buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)weights->embed_w
                offset:0
               atIndex:1];
        [enc setBuffer:llm->sc_h[0] offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof ep atIndex:3];
    }
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot + tg - 1u) / tg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_f16_lm_head(const bm_llm_bitnet *llm,
                               id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> h_norm, id<MTLBuffer> lm_w,
                               id<MTLBuffer> dst_logits, uint32_t lm_rows)
{
    const uint32_t v = llm->desc.vocab_size;
    const uint32_t h = llm->desc.layer.hidden_dim;
    llm_bn_f16_gemm_params gp = {
        .m = lm_rows,
        .n = v,
        .k = h,
        .tiles_m = (lm_rows + 31u) / 32u,
        .tiles_n = (v + 31u) / 32u,
    };
    if (lm_rows == 1u) {
        [enc setComputePipelineState:llm->p_f16_gemv_m1];
        [enc setBuffer:h_norm offset:0 atIndex:0];
        [enc setBuffer:lm_w offset:0 atIndex:1];
        [enc setBuffer:dst_logits offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof gp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((v + 15u) / 16u), 1u,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:llm->p_f16_gemm_nt];
        [enc setBuffer:h_norm offset:0 atIndex:0];
        [enc setBuffer:lm_w offset:0 atIndex:1];
        [enc setBuffer:dst_logits offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof gp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)gp.tiles_m *
                                                  gp.tiles_n,
                                              1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
}

static void encode_argmax_gpu(const bm_llm_bitnet *llm,
                              id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> logits_buf, uint32_t lm_rows,
                              id<MTLBuffer> argmax_buf)
{
    const uint32_t v = llm->desc.vocab_size;
    uint32_t blocks = (v + 1023u) / 1024u;
    if (blocks == 0u) {
        blocks = 1u;
    }
    if (blocks > BM_LLM_BN_ARGMAX_MAX_BLOCKS) {
        blocks = BM_LLM_BN_ARGMAX_MAX_BLOCKS;
    }
    llm_bn_argmax_params ap = {
        .vocab_size = v,
        .num_blocks = blocks,
        .row_off = (uint64_t)(lm_rows - 1u) * (uint64_t)v,
    };
    [enc setComputePipelineState:llm->p_argmax_s1];
    [enc setBuffer:logits_buf offset:0 atIndex:0];
    [enc setBuffer:llm->sc_argmax_v offset:0 atIndex:1];
    [enc setBuffer:llm->sc_argmax_i offset:0 atIndex:2];
    [enc setBuffer:argmax_buf offset:0 atIndex:3];
    [enc setBytes:&ap length:sizeof ap atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(blocks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(BM_LLM_BN_ARGMAX_TG, 1u, 1u)];

    if (blocks > 1u) {
        [enc setComputePipelineState:llm->p_argmax_s2];
        [enc setBuffer:llm->sc_argmax_v offset:0 atIndex:0];
        [enc setBuffer:llm->sc_argmax_i offset:0 atIndex:1];
        [enc setBuffer:argmax_buf offset:0 atIndex:2];
        [enc setBytes:&blocks length:sizeof blocks atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(BM_LLM_BN_ARGMAX_TG, 1u, 1u)];
    }
}

static bm_status forward_encode_locked(
    bm_llm_bitnet *llm, void *command_buffer,
    const bm_llm_bitnet_weights *weights, const bm_llm_bitnet_kv_cache *kv,
    id<MTLBuffer> tok_mtl, uint32_t seq_q, uint32_t pos_offset,
    int logits_last_only, void *logits_buf, void *argmax_buf)
{
    const bm_llm_bitnet_desc *d = &llm->desc;
    const uint32_t h = d->layer.hidden_dim;
    const uint32_t v = d->vocab_size;
    const uint32_t lm_rows = logits_last_only ? 1u : seq_q;

    @autoreleasepool {
        bm_status st = ensure_scratch_locked(llm, seq_q, NULL, 0u);
        if (st != BM_OK) {
            return st;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;

        // 1. Embedding lookup: tokens_buf -> sc_h[0]
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_embed_gpu(llm, enc, weights, tok_mtl, seq_q);
        [enc endEncoding];

        // 2. All L stacked BitNet Transformer layers sharing ONE executor
        for (uint32_t l = 0u; l < d->num_layers; l++) {
            id<MTLBuffer> x_in = llm->sc_h[l & 1u];
            id<MTLBuffer> x_out = llm->sc_h[(l + 1u) & 1u];
            st = bm_transformer_bitnet_encode(
                llm->layer_exec, command_buffer, &weights->layers[l],
                (__bridge void *)x_in, kv->k[l], kv->v[l],
                (__bridge void *)x_out, seq_q, pos_offset);
            if (st != BM_OK) {
                return st;
            }
        }

        // 3. Final RMSNorm (last token only or all seq_q tokens)
        id<MTLBuffer> h_final = llm->sc_h[d->num_layers & 1u];
        id<MTLBuffer> h_norm = llm->sc_h[(d->num_layers + 1u) & 1u];
        size_t norm_in_off =
            logits_last_only ? ((size_t)(seq_q - 1u) * (size_t)h * 2u) : 0u;
        st = bm_gpu_rmsnorm_encode(
            llm->mlops, command_buffer, (__bridge void *)h_final, norm_in_off,
            weights->norm_final_w, 0u, (__bridge void *)h_norm, 0u, lm_rows, h,
            d->layer.eps, BM_MLOPS_F16);
        if (st != BM_OK) {
            return st;
        }

        // 4 & 5. LM head + optional 2-stage deterministic GPU argmax in one pass
        id<MTLBuffer> dst_logits = (logits_buf != NULL)
                                       ? (__bridge id<MTLBuffer>)logits_buf
                                       : llm->sc_logits_1;
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        if (d->lm_head_is_fp16) {
            encode_f16_lm_head(llm, enc, h_norm,
                               (__bridge id<MTLBuffer>)weights->lm_head_w,
                               dst_logits, lm_rows);
        } else {
            st = bm_gpu_qgemm_encode(
                llm->gpu_qgemm, enc, lm_rows, v, h, d->lm_head_group_size,
                h_norm, (__bridge id<MTLBuffer>)weights->lm_head_w,
                (__bridge id<MTLBuffer>)weights->lm_head_s,
                d->lm_head_has_zeros
                    ? (__bridge id<MTLBuffer>)weights->lm_head_z
                    : nil,
                dst_logits);
            if (st != BM_OK) {
                [enc endEncoding];
                return st;
            }
        }
        if (argmax_buf != NULL) {
            encode_argmax_gpu(llm, enc, dst_logits, lm_rows,
                              (__bridge id<MTLBuffer>)argmax_buf);
        }
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_llm_bitnet_forward_encode(
    bm_llm_bitnet *llm, void *command_buffer,
    const bm_llm_bitnet_weights *weights, const bm_llm_bitnet_kv_cache *kv,
    void *tokens_buf, uint32_t seq_q, uint32_t pos_offset, int logits_last_only,
    void *logits_buf, void *argmax_buf)
{
    if (command_buffer == NULL || tokens_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status vst = validate_operands(llm, weights, kv, seq_q, pos_offset,
                                      logits_last_only, logits_buf,
                                      argmax_buf != NULL, argmax_buf, 0);
    if (vst != BM_OK) {
        return vst;
    }
    const size_t tok_bytes = (size_t)seq_q * sizeof(uint32_t);
    if (!buf_ok(tokens_buf, tok_bytes, 0)) {
        return BM_ERR_ARG;
    }

    // Validate token IDs on CPU whenever tokens_buf is host-accessible so an
    // out-of-range token ID fails cleanly before any GPU dispatch.
    id<MTLBuffer> tok_mtl = (__bridge id<MTLBuffer>)tokens_buf;
    if (tok_mtl.storageMode != MTLStorageModePrivate &&
        tok_mtl.contents != NULL) {
        vst = validate_host_tokens((const uint32_t *)tok_mtl.contents, seq_q,
                                   llm->desc.vocab_size);
        if (vst != BM_OK) {
            return vst;
        }
    }

    pthread_mutex_lock(&llm->lock);
    bm_status st = forward_encode_locked(llm, command_buffer, weights, kv,
                                         tok_mtl, seq_q, pos_offset,
                                         logits_last_only, logits_buf,
                                         argmax_buf);
    pthread_mutex_unlock(&llm->lock);
    return st;
}

static bm_status wait_cb_locked(bm_llm_bitnet *llm, id<MTLCommandBuffer> cb,
                                double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        CFTimeInterval s = cb.GPUStartTime;
        CFTimeInterval e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
        return BM_OK;
    }
    uint64_t sig = ++llm->signal_val;
    [cb encodeSignalEvent:llm->event value:sig];
    [cb commit];
    uint64_t spin_until = bm_cpu_now_ns() + BM_LLM_BN_SPIN_NS;
    BOOL ok = YES;
    while (llm->event.signaledValue < sig) {
        if (bm_cpu_now_ns() > spin_until) {
            ok = [llm->event waitUntilSignaledValue:sig
                                          timeoutMS:BM_LLM_BN_TIMEOUT_MS];
            break;
        }
        __asm__ volatile("yield");
    }
    if (!ok || cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return BM_OK;
}

typedef struct llm_bn_cpu_embed_ctx {
    const uint32_t *tokens;
    const void *embed_w;
    const uint16_t *embed_s;
    const uint8_t *embed_z;
    uint16_t *out;
    uint32_t seq_q;
    uint32_t hidden_dim;
    uint32_t group_size;
    int is_w4a16;
} llm_bn_cpu_embed_ctx;

static void llm_bn_cpu_embed_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    const llm_bn_cpu_embed_ctx *c = vctx;
    uint32_t s0 = (uint32_t)(((uint64_t)idx * c->seq_q) / chunks);
    uint32_t s1 = (uint32_t)(((uint64_t)(idx + 1u) * c->seq_q) / chunks);
    const uint32_t h = c->hidden_dim;
    if (!c->is_w4a16) {
        const uint16_t *ew = (const uint16_t *)c->embed_w;
        for (uint32_t s = s0; s < s1; s++) {
            uint32_t tok = c->tokens[s];
            memcpy(c->out + (size_t)s * h, ew + (size_t)tok * h,
                   (size_t)h * 2u);
        }
        return;
    }
    const uint8_t *ew = (const uint8_t *)c->embed_w;
    const uint32_t gs = c->group_size;
    const uint32_t ng = h / gs;
    const uint32_t h_half = h >> 1;
    for (uint32_t s = s0; s < s1; s++) {
        uint32_t tok = c->tokens[s];
        const uint8_t *wr = ew + (size_t)tok * h_half;
        const uint16_t *sr = c->embed_s + (size_t)tok * ng;
        uint16_t *dst = c->out + (size_t)s * h;
        for (uint32_t g = 0u; g < ng; g++) {
            _Float16 s16;
            memcpy(&s16, &sr[g], 2);
            int zp = 0;
            if (c->embed_z != NULL) {
                size_t zi = (size_t)tok * ng + g;
                zp = (zi & 1u) ? ((c->embed_z[zi >> 1] >> 4) & 0xFu)
                               : (c->embed_z[zi >> 1] & 0xFu);
            }
            uint32_t k0 = g * gs;
            for (uint32_t j = 0u; j < gs; j += 2u) {
                uint8_t b = wr[(k0 + j) >> 1];
                int q0 = b & 0xFu;
                int q1 = (b >> 4) & 0xFu;
                _Float16 v0 = (_Float16)(s16 * (_Float16)(q0 - zp));
                _Float16 v1 = (_Float16)(s16 * (_Float16)(q1 - zp));
                memcpy(&dst[k0 + j], &v0, 2);
                memcpy(&dst[k0 + j + 1u], &v1, 2);
            }
        }
    }
}

static uint32_t cpu_argmax_f16(const uint16_t *logits, uint32_t vocab_size)
{
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < vocab_size; i++) {
        float v = f16_to_f32(logits[i]);
        if (!isnan(v) && (best_i == 0xFFFFFFFFu || v > best_v)) {
            best_v = v;
            best_i = i;
        }
    }
    return best_i == 0xFFFFFFFFu ? 0u : best_i;
}

static bm_status run_hetero_locked(bm_llm_bitnet *llm,
                                   const bm_llm_bitnet_weights *weights,
                                   const bm_llm_bitnet_kv_cache *kv,
                                   const uint32_t *tokens, uint32_t seq_q,
                                   uint32_t pos_offset, int logits_last_only,
                                   void *logits_buf, uint32_t *argmax_token_out,
                                   double *gpu_ns_out)
{
    const bm_llm_bitnet_desc *d = &llm->desc;
    const uint32_t h = d->layer.hidden_dim;
    const uint32_t v = d->vocab_size;
    const uint32_t lm_rows = logits_last_only ? 1u : seq_q;
    double total_gpu_ns = 0.0;

    @autoreleasepool {
        bm_status st = ensure_scratch_locked(llm, seq_q, NULL, 0u);
        if (st != BM_OK) {
            return st;
        }

        // 1. CPU embedding lookup directly into sc_h[0] (hot in CPU cache)
        id<MTLBuffer> ew = (__bridge id<MTLBuffer>)weights->embed_w;
        id<MTLBuffer> es = (__bridge id<MTLBuffer>)weights->embed_s;
        id<MTLBuffer> ez = (__bridge id<MTLBuffer>)weights->embed_z;
        llm_bn_cpu_embed_ctx ecx = {
            .tokens = tokens,
            .embed_w = ew.contents,
            .embed_s =
                d->embed_is_w4a16 ? (const uint16_t *)es.contents : NULL,
            .embed_z =
                (d->embed_is_w4a16 && ez != nil) ? (const uint8_t *)ez.contents
                                                 : NULL,
            .out = (uint16_t *)llm->sc_h[0].contents,
            .seq_q = seq_q,
            .hidden_dim = h,
            .group_size = d->lm_head_group_size,
            .is_w4a16 = d->embed_is_w4a16,
        };
        uint32_t th = get_llm_bn_pcores();
        if (th > seq_q) {
            th = seq_q;
        }
        if ((size_t)seq_q * h * 2u < BM_LLM_BN_CPU_PAR_BYTES || th <= 1u) {
            llm_bn_cpu_embed_part(&ecx, 0u, 1u);
        } else {
            bm_pool_run(llm_bn_cpu_embed_part, &ecx, th, th);
        }

        // 2. All L stacked BitNet layers in BM_TRANSFORMER_HETERO sharing
        //    layer_exec (zero-Metal pure-CPU for M=1; GPU+SME2 for prefill)
        for (uint32_t l = 0u; l < d->num_layers; l++) {
            id<MTLBuffer> x_in = llm->sc_h[l & 1u];
            id<MTLBuffer> x_out = llm->sc_h[(l + 1u) & 1u];
            double lgns = 0.0;
            st = bm_transformer_bitnet_run(
                llm->layer_exec, &weights->layers[l], (__bridge void *)x_in,
                kv->k[l], kv->v[l], (__bridge void *)x_out, seq_q, pos_offset,
                BM_TRANSFORMER_HETERO, gpu_ns_out != NULL ? &lgns : NULL);
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += lgns;
        }

        // 3. Final RMSNorm on CPU NEON (zero Metal sync)
        id<MTLBuffer> h_final = llm->sc_h[d->num_layers & 1u];
        id<MTLBuffer> h_norm = llm->sc_h[(d->num_layers + 1u) & 1u];
        id<MTLBuffer> nfw = (__bridge id<MTLBuffer>)weights->norm_final_w;
        const uint16_t *norm_src =
            (const uint16_t *)h_final.contents +
            (logits_last_only ? ((size_t)(seq_q - 1u) * h) : 0u);
        st = bm_cpu_rmsnorm(norm_src, nfw.contents, h_norm.contents, lm_rows, h,
                            d->layer.eps, BM_MLOPS_F16, 0u);
        if (st != BM_OK) {
            return st;
        }

        // 4 & 5. LM Head + optional Argmax
        id<MTLBuffer> dst_logits = (logits_buf != NULL)
                                       ? (__bridge id<MTLBuffer>)logits_buf
                                       : llm->sc_logits_1;
        if (!d->lm_head_is_fp16 && lm_rows >= BM_LLM_BN_HETERO_LM_MIN_ROWS) {
            st = ensure_hetero_lm_head_locked(llm, lm_rows, NULL, 0u);
            if (st != BM_OK) {
                return st;
            }
            bm_qgemm_hetero_call call = {0};
            st = bm_qgemm_hetero_run(
                llm->h_lm_head, h_norm,
                (__bridge id<MTLBuffer>)weights->lm_head_w,
                (__bridge id<MTLBuffer>)weights->lm_head_s,
                d->lm_head_has_zeros
                    ? (__bridge id<MTLBuffer>)weights->lm_head_z
                    : nil,
                dst_logits, BM_QGEMM_HETERO_BALANCE,
                gpu_ns_out != NULL ? &call : NULL);
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += (double)call.gpu_ns;
            if (argmax_token_out != NULL) {
                const uint16_t *last_row =
                    (const uint16_t *)dst_logits.contents +
                    (size_t)(lm_rows - 1u) * v;
                *argmax_token_out = cpu_argmax_f16(last_row, v);
            }
        } else if (!d->lm_head_is_fp16 && lm_rows == 1u &&
                   (uint64_t)v * (uint64_t)h <= BM_LLM_BN_CPU_LM_MAX_ELEMS) {
            // Small vocab M=1 LM head completes purely on CPU with zero Metal
            // launch latency.
            id<MTLBuffer> lmw = (__bridge id<MTLBuffer>)weights->lm_head_w;
            id<MTLBuffer> lms = (__bridge id<MTLBuffer>)weights->lm_head_s;
            id<MTLBuffer> lmz =
                d->lm_head_has_zeros
                    ? (__bridge id<MTLBuffer>)weights->lm_head_z
                    : nil;
            st = bm_sme_qgemm_w4a16(
                1u, v, h, d->lm_head_group_size,
                (const uint16_t *)h_norm.contents, (const uint8_t *)lmw.contents,
                (const uint16_t *)lms.contents,
                lmz != nil ? (const uint8_t *)lmz.contents : NULL,
                (uint16_t *)dst_logits.contents, 0u);
            if (st != BM_OK) {
                return st;
            }
            if (argmax_token_out != NULL) {
                *argmax_token_out =
                    cpu_argmax_f16((const uint16_t *)dst_logits.contents, v);
            }
        } else {
            id<MTLCommandBuffer> cb = [llm->queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            if (d->lm_head_is_fp16) {
                encode_f16_lm_head(llm, enc, h_norm,
                                   (__bridge id<MTLBuffer>)weights->lm_head_w,
                                   dst_logits, lm_rows);
            } else {
                st = bm_gpu_qgemm_encode(
                    llm->gpu_qgemm, enc, lm_rows, v, h, d->lm_head_group_size,
                    h_norm, (__bridge id<MTLBuffer>)weights->lm_head_w,
                    (__bridge id<MTLBuffer>)weights->lm_head_s,
                    d->lm_head_has_zeros
                        ? (__bridge id<MTLBuffer>)weights->lm_head_z
                        : nil,
                    dst_logits);
                if (st != BM_OK) {
                    [enc endEncoding];
                    return st;
                }
            }
            if (argmax_token_out != NULL) {
                encode_argmax_gpu(llm, enc, dst_logits, lm_rows,
                                  llm->sc_argmax);
            }
            [enc endEncoding];
            double head_gns = 0.0;
            st = wait_cb_locked(llm, cb, gpu_ns_out != NULL ? &head_gns : NULL);
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += head_gns;
            if (argmax_token_out != NULL) {
                *argmax_token_out = *(const uint32_t *)llm->sc_argmax.contents;
            }
        }
    }

    if (gpu_ns_out != NULL) {
        *gpu_ns_out = total_gpu_ns;
    }
    return BM_OK;
}

static bm_status forward_locked(bm_llm_bitnet *llm,
                                const bm_llm_bitnet_weights *weights,
                                const bm_llm_bitnet_kv_cache *kv,
                                const uint32_t *tokens, uint32_t seq_q,
                                uint32_t pos_offset, int logits_last_only,
                                void *logits_buf, uint32_t *argmax_token_out,
                                bm_llm_mode mode, double *gpu_ns_out)
{
    if (mode == BM_LLM_HETERO) {
        return run_hetero_locked(llm, weights, kv, tokens, seq_q, pos_offset,
                                 logits_last_only, logits_buf, argmax_token_out,
                                 gpu_ns_out);
    }
    if (mode == BM_LLM_AUTO &&
        should_use_hetero(&llm->desc, seq_q, pos_offset) &&
        validate_operands(llm, weights, kv, seq_q, pos_offset, logits_last_only,
                          logits_buf, argmax_token_out != NULL, NULL,
                          1) == BM_OK) {
        return run_hetero_locked(llm, weights, kv, tokens, seq_q, pos_offset,
                                 logits_last_only, logits_buf, argmax_token_out,
                                 gpu_ns_out);
    }

    @autoreleasepool {
        bm_status st = ensure_scratch_locked(llm, seq_q, NULL, 0u);
        if (st != BM_OK) {
            return st;
        }
        memcpy(llm->sc_tokens.contents, tokens,
               (size_t)seq_q * sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [llm->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        st = forward_encode_locked(
            llm, (__bridge void *)cb, weights, kv, llm->sc_tokens, seq_q,
            pos_offset, logits_last_only, logits_buf,
            argmax_token_out != NULL ? (__bridge void *)llm->sc_argmax : NULL);
        if (st != BM_OK) {
            return st;
        }
        st = wait_cb_locked(llm, cb, gpu_ns_out);
        if (st != BM_OK) {
            return st;
        }
        if (argmax_token_out != NULL) {
            *argmax_token_out = *(const uint32_t *)llm->sc_argmax.contents;
        }
    }
    return BM_OK;
}

bm_status bm_llm_bitnet_forward(bm_llm_bitnet *llm,
                                const bm_llm_bitnet_weights *weights,
                                const bm_llm_bitnet_kv_cache *kv,
                                const uint32_t *tokens, uint32_t seq_q,
                                uint32_t pos_offset, int logits_last_only,
                                void *logits_buf, uint32_t *argmax_token_out,
                                bm_llm_mode mode, double *gpu_ns_out)
{
    if (!valid_mode(mode)) {
        return BM_ERR_ARG;
    }
    const int req_shared = (mode == BM_LLM_HETERO) ? 1 : 0;
    bm_status vst = validate_operands(llm, weights, kv, seq_q, pos_offset,
                                      logits_last_only, logits_buf,
                                      argmax_token_out != NULL, NULL,
                                      req_shared);
    if (vst != BM_OK) {
        return vst;
    }
    vst = validate_host_tokens(tokens, seq_q, llm->desc.vocab_size);
    if (vst != BM_OK) {
        return vst;
    }

    pthread_mutex_lock(&llm->lock);
    bm_status st = forward_locked(llm, weights, kv, tokens, seq_q, pos_offset,
                                  logits_last_only, logits_buf,
                                  argmax_token_out, mode, gpu_ns_out);
    pthread_mutex_unlock(&llm->lock);
    return st;
}

bm_status bm_llm_bitnet_generate(bm_llm_bitnet *llm,
                                 const bm_llm_bitnet_weights *weights,
                                 const bm_llm_bitnet_kv_cache *kv,
                                 const uint32_t *prompt_tokens,
                                 uint32_t prompt_len, uint32_t max_new_tokens,
                                 const bm_llm_sample_params *sample,
                                 bm_llm_mode mode, uint32_t *out_tokens,
                                 double *prefill_ns_out, double *decode_ns_out)
{
    if (llm == NULL || weights == NULL || kv == NULL || prompt_tokens == NULL ||
        prompt_len == 0u || max_new_tokens == 0u || out_tokens == NULL ||
        !valid_mode(mode) || !valid_sample_params(sample)) {
        return BM_ERR_ARG;
    }
    const uint64_t total_kv =
        (uint64_t)prompt_len + (uint64_t)(max_new_tokens - 1u);
    if (total_kv > (uint64_t)llm->desc.layer.max_seq_len) {
        return BM_ERR_RANGE;
    }
    const int req_shared = (mode == BM_LLM_HETERO) ? 1 : 0;
    bm_status st = validate_operands(llm, weights, kv, prompt_len, 0u, 1, NULL,
                                     1, NULL, req_shared);
    if (st != BM_OK) {
        return st;
    }
    st = validate_host_tokens(prompt_tokens, prompt_len, llm->desc.vocab_size);
    if (st != BM_OK) {
        return st;
    }

    pthread_mutex_lock(&llm->lock);

    // Prepare full-horizon decode first (growing RoPE tables and compiling
    // decode pipelines), then prepare prefill so hetero engines match
    // prompt_len before timing begins.
    if (max_new_tokens > 1u) {
        st = prepare_locked(llm, 1u, (uint32_t)(total_kv - 1u), mode, NULL, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&llm->lock);
            return st;
        }
    }
    st = prepare_locked(llm, prompt_len, 0u, mode, NULL, 0u);
    if (st != BM_OK) {
        pthread_mutex_unlock(&llm->lock);
        return st;
    }

    const int greedy = (sample == NULL || sample->temperature == 0.0f);
    uint64_t rng = sample != NULL ? sample->seed : 0ull;
    const uint32_t v = llm->desc.vocab_size;

    uint64_t t_pre0 = bm_cpu_now_ns();
    uint32_t tok = 0u;
    if (greedy) {
        st = forward_locked(llm, weights, kv, prompt_tokens, prompt_len, 0u, 1,
                            NULL, &tok, mode, NULL);
    } else {
        st = forward_locked(llm, weights, kv, prompt_tokens, prompt_len, 0u, 1,
                            (__bridge void *)llm->sc_logits_1, NULL, mode,
                            NULL);
        if (st == BM_OK) {
            st = bm_llm_sample_f16(
                (const uint16_t *)llm->sc_logits_1.contents, v, sample, &rng,
                &tok);
        }
    }
    uint64_t t_pre1 = bm_cpu_now_ns();
    if (st != BM_OK) {
        pthread_mutex_unlock(&llm->lock);
        return st;
    }
    out_tokens[0] = tok;
    if (prefill_ns_out != NULL) {
        *prefill_ns_out = (double)(t_pre1 - t_pre0);
    }

    uint64_t t_dec0 = bm_cpu_now_ns();
    for (uint32_t step = 1u; step < max_new_tokens; step++) {
        uint32_t pos = prompt_len + step - 1u;
        uint32_t next_tok = 0u;
        if (greedy) {
            st = forward_locked(llm, weights, kv, &tok, 1u, pos, 1, NULL,
                                &next_tok, mode, NULL);
        } else {
            st = forward_locked(llm, weights, kv, &tok, 1u, pos, 1,
                                (__bridge void *)llm->sc_logits_1, NULL, mode,
                                NULL);
            if (st == BM_OK) {
                st = bm_llm_sample_f16(
                    (const uint16_t *)llm->sc_logits_1.contents, v, sample,
                    &rng, &next_tok);
            }
        }
        if (st != BM_OK) {
            pthread_mutex_unlock(&llm->lock);
            return st;
        }
        tok = next_tok;
        out_tokens[step] = tok;
    }
    uint64_t t_dec1 = bm_cpu_now_ns();
    if (decode_ns_out != NULL) {
        *decode_ns_out =
            max_new_tokens > 1u ? (double)(t_dec1 - t_dec0) : 0.0;
    }

    pthread_mutex_unlock(&llm->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Paged & Quantized (Int8 / Q4) KV-Cache & Continuous-Batching BitNet Engine
// ---------------------------------------------------------------------------

static bm_status validate_paged_operands(
    const bm_llm_bitnet *llm, const bm_llm_bitnet_weights *w,
    const bm_llm_bitnet_paged_kv_cache *kv,
    const bm_transformer_bitnet_paged_kv_desc *paged, int logits_last_only,
    void *logits_buf, int has_argmax, void *argmax_buf,
    bm_sdpa_paged_plan *plan_out)
{
    if (llm == NULL || w == NULL || kv == NULL || paged == NULL ||
        w->layers == NULL || kv->k_cache == NULL || kv->v_cache == NULL) {
        return BM_ERR_ARG;
    }
    if (logits_last_only != 0 && logits_last_only != 1) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan = {0};
    bm_status st = bm_transformer_bitnet_paged_kv_desc_check(&llm->desc.layer,
                                                             paged, &plan);
    if (st != BM_OK) {
        return st;
    }
    const bm_llm_bitnet_desc *d = &llm->desc;
    const bm_transformer_bitnet_desc *ld = &d->layer;
    const uint32_t m = paged->batch * paged->seq_q;
    if ((uint64_t)m * (uint64_t)(ld->hidden_dim >> 3) > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    const uint32_t lm_rows = logits_last_only ? paged->batch : m;
    if (logits_buf == NULL) {
        if (!has_argmax || (logits_last_only == 0 && paged->seq_q > 1u)) {
            return BM_ERR_ARG;
        }
    } else {
        size_t logits_b = 0u;
        if (mul_sz_ovf((size_t)lm_rows, (size_t)d->vocab_size, &logits_b) ||
            mul_sz_ovf(logits_b, 2u, &logits_b)) {
            return BM_ERR_RANGE;
        }
        if (!buf_ok(logits_buf, logits_b, 0)) {
            return BM_ERR_ARG;
        }
    }
    if (argmax_buf != NULL) {
        size_t arg_b = 0u;
        if (mul_sz_ovf((size_t)lm_rows, sizeof(uint32_t), &arg_b)) {
            return BM_ERR_RANGE;
        }
        if (!buf_ok(argmax_buf, arg_b, 0)) {
            return BM_ERR_ARG;
        }
    }
    if (!buf_ok(kv->block_tables, plan.block_table_bytes, 0) ||
        !buf_ok(kv->seq_lens, plan.seq_lens_bytes, 0)) {
        return BM_ERR_ARG;
    }
    if (kv->pos_offsets != NULL &&
        !buf_ok(kv->pos_offsets, (size_t)paged->batch * sizeof(uint32_t), 0)) {
        return BM_ERR_ARG;
    }
    if (paged->kv_format == BM_SDPA_KV_NATIVE) {
        if (kv->k_scales != NULL || kv->v_scales != NULL ||
            kv->k_zeros != NULL || kv->v_zeros != NULL) {
            return BM_ERR_ARG;
        }
    } else {
        if (kv->k_scales == NULL || kv->v_scales == NULL) {
            return BM_ERR_ARG;
        }
        if (paged->kv_has_zeros) {
            if (kv->k_zeros == NULL || kv->v_zeros == NULL) {
                return BM_ERR_ARG;
            }
        } else if (kv->k_zeros != NULL || kv->v_zeros != NULL) {
            return BM_ERR_ARG;
        }
    }
    st = validate_model_weights(llm, w, 0);
    if (st != BM_OK) {
        return st;
    }
    for (uint32_t l = 0u; l < d->num_layers; l++) {
        if (!buf_ok(kv->k_cache[l], plan.k_cache_bytes, 0) ||
            !buf_ok(kv->v_cache[l], plan.v_cache_bytes, 0)) {
            return BM_ERR_ARG;
        }
        if (paged->kv_format != BM_SDPA_KV_NATIVE) {
            if (!buf_ok(kv->k_scales[l], plan.k_scale_bytes, 0) ||
                !buf_ok(kv->v_scales[l], plan.v_scale_bytes, 0)) {
                return BM_ERR_ARG;
            }
            if (paged->kv_has_zeros) {
                if (!buf_ok(kv->k_zeros[l], plan.k_zero_bytes, 0) ||
                    !buf_ok(kv->v_zeros[l], plan.v_zero_bytes, 0)) {
                    return BM_ERR_ARG;
                }
            }
        }
    }
    if (plan_out != NULL) {
        *plan_out = plan;
    }
    return BM_OK;
}

static void encode_gather_last_gpu(const bm_llm_bitnet *llm,
                                   id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> src, id<MTLBuffer> dst,
                                   uint32_t batch, uint32_t seq_q)
{
    const uint32_t h = llm->desc.layer.hidden_dim;
    llm_bn_gather_last_params gp = {batch, seq_q, h};
    const uint64_t tot = (uint64_t)batch * (uint64_t)(h >> 3);
    const uint32_t tg = tot < 256u ? 64u : 256u;
    [enc setComputePipelineState:llm->p_gather_last_f16];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&gp length:sizeof gp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot + tg - 1u) / tg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_argmax_batch_gpu(const bm_llm_bitnet *llm,
                                    id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> logits_buf, uint32_t num_rows,
                                    id<MTLBuffer> argmax_buf)
{
    const uint32_t v = llm->desc.vocab_size;
    uint32_t blocks = (v + 1023u) / 1024u;
    if (blocks == 0u) {
        blocks = 1u;
    }
    if (blocks > BM_LLM_BN_ARGMAX_MAX_BLOCKS) {
        blocks = BM_LLM_BN_ARGMAX_MAX_BLOCKS;
    }
    llm_bn_argmax_batch_params ap = {
        .vocab_size = v,
        .num_blocks = blocks,
        .num_rows = num_rows,
    };
    [enc setComputePipelineState:llm->p_argmax_batch_s1];
    [enc setBuffer:logits_buf offset:0 atIndex:0];
    [enc setBuffer:llm->sc_argmax_v offset:0 atIndex:1];
    [enc setBuffer:llm->sc_argmax_i offset:0 atIndex:2];
    [enc setBuffer:argmax_buf offset:0 atIndex:3];
    [enc setBytes:&ap length:sizeof ap atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(blocks, num_rows, 1u)
        threadsPerThreadgroup:MTLSizeMake(BM_LLM_BN_ARGMAX_TG, 1u, 1u)];

    if (blocks > 1u) {
        [enc setComputePipelineState:llm->p_argmax_batch_s2];
        [enc setBuffer:llm->sc_argmax_v offset:0 atIndex:0];
        [enc setBuffer:llm->sc_argmax_i offset:0 atIndex:1];
        [enc setBuffer:argmax_buf offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof ap atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, num_rows, 1u)
            threadsPerThreadgroup:MTLSizeMake(BM_LLM_BN_ARGMAX_TG, 1u, 1u)];
    }
}

bm_status bm_llm_bitnet_paged_prepare(
    bm_llm_bitnet *llm, const bm_transformer_bitnet_paged_kv_desc *paged,
    char *message, size_t message_size)
{
    if (llm == NULL || paged == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_transformer_bitnet_paged_kv_desc_check(&llm->desc.layer,
                                                             paged, NULL);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid paged KV descriptor");
        return st;
    }
    const uint32_t m = paged->batch * paged->seq_q;

    pthread_mutex_lock(&llm->lock);
    @autoreleasepool {
        st = ensure_scratch_locked(llm, m, message, message_size);
        if (st == BM_OK) {
            st = ensure_argmax_scratch_locked(llm, m, message, message_size);
        }
        if (st == BM_OK) {
            st = ensure_logits_batch_scratch_locked(llm, paged->batch, message,
                                                    message_size);
        }
        if (st == BM_OK) {
            st = bm_transformer_bitnet_paged_prepare(llm->layer_exec, paged,
                                                     message, message_size);
        }
        if (st == BM_OK && !llm->desc.lm_head_is_fp16) {
            st = bm_gpu_qgemm_prepare(
                llm->gpu_qgemm, paged->batch, llm->desc.vocab_size,
                llm->desc.layer.hidden_dim, llm->desc.lm_head_group_size,
                llm->desc.lm_head_has_zeros, message, message_size);
            if (st == BM_OK && m != paged->batch) {
                st = bm_gpu_qgemm_prepare(
                    llm->gpu_qgemm, m, llm->desc.vocab_size,
                    llm->desc.layer.hidden_dim, llm->desc.lm_head_group_size,
                    llm->desc.lm_head_has_zeros, message, message_size);
            }
        }
    }
    pthread_mutex_unlock(&llm->lock);
    return st;
}

static bm_status paged_forward_encode_locked(
    bm_llm_bitnet *llm, void *command_buffer,
    const bm_llm_bitnet_weights *weights,
    const bm_llm_bitnet_paged_kv_cache *kv, id<MTLBuffer> tok_mtl,
    const bm_transformer_bitnet_paged_kv_desc *paged, int logits_last_only,
    void *logits_buf, void *argmax_buf)
{
    const bm_llm_bitnet_desc *d = &llm->desc;
    const uint32_t h = d->layer.hidden_dim;
    const uint32_t v = d->vocab_size;
    const uint32_t m = paged->batch * paged->seq_q;
    const uint32_t lm_rows = logits_last_only ? paged->batch : m;

    @autoreleasepool {
        bm_status st = ensure_scratch_locked(llm, m, NULL, 0u);
        if (st != BM_OK) {
            return st;
        }
        if (argmax_buf != NULL) {
            st = ensure_argmax_scratch_locked(llm, lm_rows, NULL, 0u);
            if (st != BM_OK) {
                return st;
            }
        }
        if (logits_buf == NULL) {
            st = ensure_logits_batch_scratch_locked(llm, paged->batch, NULL,
                                                    0u);
            if (st != BM_OK) {
                return st;
            }
        }

        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;

        // 1. Embedding lookup: tokens_buf[M] -> sc_h[0][M, H]
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_embed_gpu(llm, enc, weights, tok_mtl, m);
        [enc endEncoding];

        // 2. All L stacked paged/quantized BitNet Transformer layers sharing
        //    ONE scratch executor inside the same single command buffer
        for (uint32_t l = 0u; l < d->num_layers; l++) {
            id<MTLBuffer> x_in = llm->sc_h[l & 1u];
            id<MTLBuffer> x_out = llm->sc_h[(l + 1u) & 1u];
            bm_transformer_bitnet_paged_kv_buffers lkv = {
                .k_cache = kv->k_cache[l],
                .v_cache = kv->v_cache[l],
                .k_scales = kv->k_scales != NULL ? kv->k_scales[l] : NULL,
                .v_scales = kv->v_scales != NULL ? kv->v_scales[l] : NULL,
                .k_zeros = kv->k_zeros != NULL ? kv->k_zeros[l] : NULL,
                .v_zeros = kv->v_zeros != NULL ? kv->v_zeros[l] : NULL,
                .block_tables = kv->block_tables,
                .seq_lens = kv->seq_lens,
                .pos_offsets = kv->pos_offsets,
            };
            st = bm_transformer_bitnet_paged_encode(
                llm->layer_exec, command_buffer, &weights->layers[l], &lkv,
                (__bridge void *)x_in, (__bridge void *)x_out, paged);
            if (st != BM_OK) {
                return st;
            }
        }

        // 3. Batch-aware Final RMSNorm
        id<MTLBuffer> h_final = llm->sc_h[d->num_layers & 1u];
        id<MTLBuffer> h_alt = llm->sc_h[(d->num_layers + 1u) & 1u];
        id<MTLBuffer> h_norm = h_alt;
        if (logits_last_only && paged->seq_q > 1u && paged->batch > 1u) {
            enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            encode_gather_last_gpu(llm, enc, h_final, h_alt, paged->batch,
                                   paged->seq_q);
            [enc endEncoding];
            h_norm = h_final;
            st = bm_gpu_rmsnorm_encode(
                llm->mlops, command_buffer, (__bridge void *)h_alt, 0u,
                weights->norm_final_w, 0u, (__bridge void *)h_norm, 0u,
                paged->batch, h, d->layer.eps, BM_MLOPS_F16);
        } else {
            size_t norm_in_off =
                (logits_last_only && paged->seq_q > 1u)
                    ? ((size_t)(paged->seq_q - 1u) * (size_t)h * 2u)
                    : 0u;
            st = bm_gpu_rmsnorm_encode(
                llm->mlops, command_buffer, (__bridge void *)h_final,
                norm_in_off, weights->norm_final_w, 0u, (__bridge void *)h_norm,
                0u, lm_rows, h, d->layer.eps, BM_MLOPS_F16);
        }
        if (st != BM_OK) {
            return st;
        }

        // 4 & 5. LM head + optional multi-sequence 2-stage deterministic GPU
        //        argmax inside one encoder
        id<MTLBuffer> dst_logits = (logits_buf != NULL)
                                       ? (__bridge id<MTLBuffer>)logits_buf
                                       : llm->sc_logits_batch;
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        if (d->lm_head_is_fp16) {
            encode_f16_lm_head(llm, enc, h_norm,
                               (__bridge id<MTLBuffer>)weights->lm_head_w,
                               dst_logits, lm_rows);
        } else {
            st = bm_gpu_qgemm_encode(
                llm->gpu_qgemm, enc, lm_rows, v, h, d->lm_head_group_size,
                h_norm, (__bridge id<MTLBuffer>)weights->lm_head_w,
                (__bridge id<MTLBuffer>)weights->lm_head_s,
                d->lm_head_has_zeros
                    ? (__bridge id<MTLBuffer>)weights->lm_head_z
                    : nil,
                dst_logits);
            if (st != BM_OK) {
                [enc endEncoding];
                return st;
            }
        }
        if (argmax_buf != NULL) {
            encode_argmax_batch_gpu(llm, enc, dst_logits, lm_rows,
                                    (__bridge id<MTLBuffer>)argmax_buf);
        }
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_llm_bitnet_paged_forward_encode(
    bm_llm_bitnet *llm, void *command_buffer,
    const bm_llm_bitnet_weights *weights,
    const bm_llm_bitnet_paged_kv_cache *kv, void *tokens_buf,
    const bm_transformer_bitnet_paged_kv_desc *paged, int logits_last_only,
    void *logits_buf, void *argmax_buf)
{
    if (command_buffer == NULL || tokens_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status vst = validate_paged_operands(
        llm, weights, kv, paged, logits_last_only, logits_buf,
        argmax_buf != NULL, argmax_buf, NULL);
    if (vst != BM_OK) {
        return vst;
    }
    const uint32_t m = paged->batch * paged->seq_q;
    const size_t tok_bytes = (size_t)m * sizeof(uint32_t);
    if (!buf_ok(tokens_buf, tok_bytes, 0)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> tok_mtl = (__bridge id<MTLBuffer>)tokens_buf;
    if (tok_mtl.storageMode != MTLStorageModePrivate &&
        tok_mtl.contents != NULL) {
        vst = validate_host_tokens((const uint32_t *)tok_mtl.contents, m,
                                   llm->desc.vocab_size);
        if (vst != BM_OK) {
            return vst;
        }
    }
    pthread_mutex_lock(&llm->lock);
    bm_status st = paged_forward_encode_locked(
        llm, command_buffer, weights, kv, tok_mtl, paged, logits_last_only,
        logits_buf, argmax_buf);
    pthread_mutex_unlock(&llm->lock);
    return st;
}

bm_status bm_llm_bitnet_paged_forward(
    bm_llm_bitnet *llm, const bm_llm_bitnet_weights *weights,
    const bm_llm_bitnet_paged_kv_cache *kv, const uint32_t *tokens,
    const bm_transformer_bitnet_paged_kv_desc *paged, int logits_last_only,
    void *logits_buf, uint32_t *argmax_tokens_out, double *gpu_ns_out)
{
    bm_status vst = validate_paged_operands(
        llm, weights, kv, paged, logits_last_only, logits_buf,
        argmax_tokens_out != NULL, NULL, NULL);
    if (vst != BM_OK) {
        return vst;
    }
    const uint32_t m = paged->batch * paged->seq_q;
    const uint32_t lm_rows = logits_last_only ? paged->batch : m;
    vst = validate_host_tokens(tokens, m, llm->desc.vocab_size);
    if (vst != BM_OK) {
        return vst;
    }

    pthread_mutex_lock(&llm->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        st = ensure_scratch_locked(llm, m, NULL, 0u);
        if (st == BM_OK && argmax_tokens_out != NULL) {
            st = ensure_argmax_scratch_locked(llm, lm_rows, NULL, 0u);
        }
        if (st == BM_OK) {
            memcpy(llm->sc_tokens.contents, tokens,
                   (size_t)m * sizeof(uint32_t));
            id<MTLCommandBuffer> cb = [llm->queue commandBuffer];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = paged_forward_encode_locked(
                    llm, (__bridge void *)cb, weights, kv, llm->sc_tokens,
                    paged, logits_last_only, logits_buf,
                    argmax_tokens_out != NULL
                        ? (__bridge void *)llm->sc_argmax
                        : NULL);
                if (st == BM_OK) {
                    st = wait_cb_locked(llm, cb, gpu_ns_out);
                }
                if (st == BM_OK && argmax_tokens_out != NULL) {
                    memcpy(argmax_tokens_out, llm->sc_argmax.contents,
                           (size_t)lm_rows * sizeof(uint32_t));
                }
            }
        }
    }
    pthread_mutex_unlock(&llm->lock);
    return st;
}
