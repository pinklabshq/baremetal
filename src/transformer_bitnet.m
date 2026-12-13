// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/timing.h>
#include <baremetal/transformer_bitnet.h>

#include "sme_pool.h"

// Tuned AUTO routing thresholds (measured on Apple M4 Pro):
// - W1.58A4 prefill: 4-tile BMOPA SME2 + GPU hybrid beats single-CB GPU from M>=64.
// - W1.58A8 prefill: GPU+SME2 hybrid beats single-CB GPU from M>=256 (including cold call 1).
// - M==1 decode: zero-Metal 10-core CPU NEON beats single-CB GPU when active KV
//   working set fits within BM_TR_BN_CPU_DECODE_MAX_KV_BYTES.
#define BM_TR_BN_HETERO_MIN_SEQ_A8 256u
#define BM_TR_BN_HETERO_MIN_SEQ_A4 64u
#define BM_TR_BN_HETERO_MIN_FLOPS_A8 2.0e9
#define BM_TR_BN_HETERO_MIN_FLOPS_A4 1.0e9
#define BM_TR_BN_CPU_DECODE_MAX_SEQ 8u
#define BM_TR_BN_CPU_DECODE_MAX_KV_BYTES (20ull * 1024ull * 1024ull)
#define BM_TR_BN_CPU_DECODE_MAX_W_BYTES (80ull * 1024ull * 1024ull)
#define BM_TR_BN_CPU_PAR_ELEMS 16384u
#define BM_TR_BN_GPU_SWIGLU_MIN_ELEMS 262144ull
#define BM_TR_BN_SPIN_NS 2000000ull
#define BM_TR_BN_TIMEOUT_MS 60000
#define BM_TR_BN_SDPA_MAX_SPLITS 16u

typedef struct bn_norm_q_params {
    uint32_t rows;
    uint32_t dim;
    uint32_t nvec;
    float eps;
    float qmax;
    uint32_t has_sub_norm;
} bn_norm_q_params;

typedef struct bn_qkv_rope_params {
    uint32_t seq_q;
    uint32_t pos_offset;
    uint32_t max_seq_len;
    uint32_t hq;
    uint32_t hkv;
    uint32_t d;
    uint32_t n_qkv;
    uint32_t interleaved;
} bn_qkv_rope_params;

typedef struct bn_attn_tr_q_params {
    uint32_t seq_q;
    uint32_t hq;
    uint32_t d;
    uint32_t dim;
    uint32_t nvec;
    float eps;
    float qmax;
    uint32_t has_sub_norm;
} bn_attn_tr_q_params;

typedef struct bn_qkv_rope_paged_params {
    uint32_t batch;
    uint32_t seq_q;
    uint32_t max_seq_kv;
    uint32_t rope_len;
    uint32_t block_size;
    uint32_t num_blocks;
    uint32_t max_blocks_per_seq;
    uint32_t hq;
    uint32_t hkv;
    uint32_t d;
    uint32_t n_qkv;
    uint32_t interleaved;
    uint32_t group_size;
    uint32_t ng;
    uint32_t has_zeros;
    uint32_t has_pos_offsets;
} bn_qkv_rope_paged_params;

typedef struct bn_attn_tr_q_batched_params {
    uint32_t batch;
    uint32_t seq_q;
    uint32_t hq;
    uint32_t d;
    uint32_t dim;
    uint32_t nvec;
    float eps;
    float qmax;
    uint32_t has_sub_norm;
} bn_attn_tr_q_batched_params;

struct bm_transformer_bitnet {
    bm_transformer_bitnet_desc desc;
    uint32_t n_qkv;
    uint32_t n_gate_up;
    float qmax;
    double *inv_freq;
    pthread_mutex_t lock;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal_val;
    id<MTLBuffer> dummy_w;

    bm_gpu_bitnet *gpu_bitnet;
    bm_sdpa_engine *sdpa;

    id<MTLComputePipelineState> p_rmsnorm_q_1vec;
    id<MTLComputePipelineState> p_rmsnorm_q_stream;
    id<MTLComputePipelineState> p_qkv_rope;
    id<MTLComputePipelineState> p_qkv_rope_paged_native;
    id<MTLComputePipelineState> p_qkv_rope_paged_i8;
    id<MTLComputePipelineState> p_qkv_rope_paged_q4;
    id<MTLComputePipelineState> p_attn_tr_q_1vec;
    id<MTLComputePipelineState> p_attn_tr_q_stream;
    id<MTLComputePipelineState> p_attn_tr_q_batched_1vec;
    id<MTLComputePipelineState> p_attn_tr_q_batched_stream;
    id<MTLComputePipelineState> p_res_rmsnorm_q_1vec;
    id<MTLComputePipelineState> p_res_rmsnorm_q_stream;
    id<MTLComputePipelineState> p_swiglu_q_1vec;
    id<MTLComputePipelineState> p_swiglu_q_2vec;
    id<MTLComputePipelineState> p_swiglu_q_stream;
    id<MTLComputePipelineState> p_res_add_f32_f16;

    // Precomputed float32 RoPE cos/sin tables of shape [rope_cap, head_dim/2].
    id<MTLBuffer> cos_tbl;
    id<MTLBuffer> sin_tbl;
    uint32_t rope_cap;
    uint32_t rope_filled;

    // Shared scratch buffers sized for >= scratch_seq_q tokens.
    uint32_t scratch_seq_q;
    id<MTLBuffer> sc_big_f32; // [seq_q, max(n_qkv, 2*inter)] float32
    id<MTLBuffer> sc_q_i8;    // [seq_q, max(H, inter)] int8
    id<MTLBuffer> sc_scales;  // [seq_q] float32
    id<MTLBuffer> sc_f32_h;   // [seq_q, H] float32
    id<MTLBuffer> sc_f16_0;   // [seq_q, H] FP16 (Q or res_mid)
    id<MTLBuffer> sc_f16_1;   // [seq_q, H] FP16 (attn_out)

    // Per-thread CPU NEON row scratch (128B aligned per thread) and split-KV
    // partial softmax scratch.
    float *cpu_row_tmp;
    size_t cpu_row_stride;
    uint32_t cpu_row_threads;
    float *cpu_sdpa_tmp;
    size_t cpu_sdpa_cap;

    // Cached whole-machine hetero BitNet engines (4 independent handles so
    // each projection keeps its own adaptive GPU/CPU split state).
    uint32_t hetero_prepared_seq;
    bm_bitnet_hetero *h_qkv;
    bm_bitnet_hetero *h_o;
    bm_bitnet_hetero *h_gu;
    bm_bitnet_hetero *h_dn;
};

static const char bitnet_transformer_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant float LOG2E_F = 1.44269504088896340736f;\n"
    "\n"
    "struct bn_norm_q_params {\n"
    "    uint rows;\n"
    "    uint dim;\n"
    "    uint nvec;\n"
    "    float eps;\n"
    "    float qmax;\n"
    "    uint has_sub_norm;\n"
    "};\n"
    "\n"
    "struct bn_qkv_rope_params {\n"
    "    uint seq_q;\n"
    "    uint pos_offset;\n"
    "    uint max_seq_len;\n"
    "    uint hq;\n"
    "    uint hkv;\n"
    "    uint d;\n"
    "    uint n_qkv;\n"
    "    uint interleaved;\n"
    "};\n"
    "\n"
    "struct bn_attn_tr_q_params {\n"
    "    uint seq_q;\n"
    "    uint hq;\n"
    "    uint d;\n"
    "    uint dim;\n"
    "    uint nvec;\n"
    "    float eps;\n"
    "    float qmax;\n"
    "    uint has_sub_norm;\n"
    "};\n"
    "\n"
    "static inline void unpack_h8(vec<half, 8> v, thread float4 &a, thread float4 &b) {\n"
    "    a = float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));\n"
    "    b = float4(float(v[4]), float(v[5]), float(v[6]), float(v[7]));\n"
    "}\n"
    "\n"
    "static inline vec<half, 8> pack_h8(float4 a, float4 b) {\n"
    "    return vec<half, 8>(half(a[0]), half(a[1]), half(a[2]), half(a[3]),\n"
    "                        half(b[0]), half(b[1]), half(b[2]), half(b[3]));\n"
    "}\n"
    "\n"
    "static inline float max_abs8(float4 a, float4 b) {\n"
    "    float4 m = max(abs(a), abs(b));\n"
    "    return max(max(m[0], m[1]), max(m[2], m[3]));\n"
    "}\n"
    "\n"
    "static inline vec<char, 8> quant8_f32(float4 a, float4 b, float inv_s, float qmax) {\n"
    "    float4 qa = clamp(rint(a * inv_s), -qmax, qmax);\n"
    "    float4 qb = clamp(rint(b * inv_s), -qmax, qmax);\n"
    "    return vec<char, 8>(char(int(qa[0])), char(int(qa[1])),\n"
    "                        char(int(qa[2])), char(int(qa[3])),\n"
    "                        char(int(qb[0])), char(int(qb[1])),\n"
    "                        char(int(qb[2])), char(int(qb[3])));\n"
    "}\n"
    "\n"
    "static inline float tg_reduce_sum(float v, threadgroup float *sbuf,\n"
    "                                  ushort sg, ushort lid, ushort n_sg) {\n"
    "    v = simd_sum(v);\n"
    "    if (n_sg <= 1u) return v;\n"
    "    if (lid == 0u) sbuf[sg] = v;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        float x = (lid < n_sg) ? sbuf[lid] : 0.0f;\n"
    "        x = simd_sum(x);\n"
    "        if (lid == 0u) sbuf[32] = x;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return sbuf[32];\n"
    "}\n"
    "\n"
    "static inline float tg_reduce_max(float v, threadgroup float *sbuf,\n"
    "                                  ushort sg, ushort lid, ushort n_sg) {\n"
    "    v = simd_max(v);\n"
    "    if (n_sg <= 1u) return v;\n"
    "    if (lid == 0u) sbuf[sg] = v;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        float x = (lid < n_sg) ? sbuf[lid] : 0.0f;\n"
    "        x = simd_max(x);\n"
    "        if (lid == 0u) sbuf[32] = x;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return sbuf[32];\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 1. Fused RMSNorm + Per-Token Symmetric Absmax Quantization\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void tr_bn_rmsnorm_quant_1vec(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const half *w [[buffer(1)]],\n"
    "    device char *q_out [[buffer(2)]],\n"
    "    device float *scales [[buffer(3)]],\n"
    "    constant bn_norm_q_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    device const vec<half, 8> *xr = (device const vec<half, 8> *)(x + ulong(tgid) * p.dim);\n"
    "    device const vec<half, 8> *wr = (device const vec<half, 8> *)w;\n"
    "    device vec<char, 8> *qr = (device vec<char, 8> *)(q_out + ulong(tgid) * p.dim);\n"
    "    float4 a = float4(0.0f), b = float4(0.0f);\n"
    "    float sum_sq = 0.0f;\n"
    "    bool active = tid < p.nvec;\n"
    "    if (active) {\n"
    "        unpack_h8(xr[tid], a, b);\n"
    "        sum_sq = dot(a, a) + dot(b, b);\n"
    "    }\n"
    "    float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "    float inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "    float lmax = 0.0f;\n"
    "    if (active) {\n"
    "        float4 wa, wb;\n"
    "        unpack_h8(wr[tid], wa, wb);\n"
    "        a = (a * inv) * wa;\n"
    "        b = (b * inv) * wb;\n"
    "        lmax = max_abs8(a, b);\n"
    "    }\n"
    "    float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "    float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "    }\n"
    "    if (active) {\n"
    "        qr[tid] = quant8_f32(a, b, inv_s, p.qmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void tr_bn_rmsnorm_quant_stream(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const half *w [[buffer(1)]],\n"
    "    device char *q_out [[buffer(2)]],\n"
    "    device float *scales [[buffer(3)]],\n"
    "    constant bn_norm_q_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    device const vec<half, 8> *xr = (device const vec<half, 8> *)(x + ulong(tgid) * p.dim);\n"
    "    device const vec<half, 8> *wr = (device const vec<half, 8> *)w;\n"
    "    device vec<char, 8> *qr = (device vec<char, 8> *)(q_out + ulong(tgid) * p.dim);\n"
    "    float sum_sq = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        unpack_h8(xr[i], a, b);\n"
    "        sum_sq += dot(a, a) + dot(b, b);\n"
    "    }\n"
    "    float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "    float inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "    float lmax = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b, wa, wb;\n"
    "        unpack_h8(xr[i], a, b);\n"
    "        unpack_h8(wr[i], wa, wb);\n"
    "        lmax = max(lmax, max_abs8((a * inv) * wa, (b * inv) * wb));\n"
    "    }\n"
    "    float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "    float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "    }\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b, wa, wb;\n"
    "        unpack_h8(xr[i], a, b);\n"
    "        unpack_h8(wr[i], wa, wb);\n"
    "        qr[i] = quant8_f32((a * inv) * wa, (b * inv) * wb, inv_s, p.qmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 2. Fused Float32 QKV Split/RoPE/KV-Append\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void tr_bn_qkv_rope_kv(\n"
    "    device const float *qkv [[buffer(0)]],\n"
    "    device half *q_out [[buffer(1)]],\n"
    "    device half *k_cache [[buffer(2)]],\n"
    "    device half *v_cache [[buffer(3)]],\n"
    "    device const float *cos_tbl [[buffer(4)]],\n"
    "    device const float *sin_tbl [[buffer(5)]],\n"
    "    constant bn_qkv_rope_params &p [[buffer(6)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint d8 = p.d >> 3;\n"
    "    uint total_heads = p.hq + 2u * p.hkv;\n"
    "    ulong total = ulong(total_heads) * ulong(p.seq_q) * ulong(d8);\n"
    "    if (ulong(gid) >= total) return;\n"
    "    uint v8 = gid % d8;\n"
    "    uint tmp = gid / d8;\n"
    "    uint s = tmp % p.seq_q;\n"
    "    uint hh = tmp / p.seq_q;\n"
    "    uint half_d = p.d >> 1;\n"
    "    uint pos = p.pos_offset + s;\n"
    "\n"
    "    if (hh < p.hq) {\n"
    "        ulong src_base = ulong(s) * p.n_qkv + ulong(hh) * p.d;\n"
    "        ulong dst_base = (ulong(hh) * p.seq_q + s) * p.d;\n"
    "        uint j = v8 << 2;\n"
    "        ulong toff = ulong(pos) * half_d + j;\n"
    "        float4 cv = *(device const float4 *)(cos_tbl + toff);\n"
    "        float4 sv = *(device const float4 *)(sin_tbl + toff);\n"
    "        if (p.interleaved == 0u) {\n"
    "            float4 x0 = *(device const float4 *)(qkv + src_base + j);\n"
    "            float4 x1 = *(device const float4 *)(qkv + src_base + half_d + j);\n"
    "            *(device half4 *)(q_out + dst_base + j) = half4(x0 * cv - x1 * sv);\n"
    "            *(device half4 *)(q_out + dst_base + half_d + j) = half4(x1 * cv + x0 * sv);\n"
    "        } else {\n"
    "            float4 v0 = *(device const float4 *)(qkv + src_base + (j << 1));\n"
    "            float4 v1 = *(device const float4 *)(qkv + src_base + (j << 1) + 4u);\n"
    "            float4 x0 = float4(v0.x, v0.z, v1.x, v1.z);\n"
    "            float4 x1 = float4(v0.y, v0.w, v1.y, v1.w);\n"
    "            float4 y0 = x0 * cv - x1 * sv;\n"
    "            float4 y1 = x1 * cv + x0 * sv;\n"
    "            *(device vec<half, 8> *)(q_out + dst_base + (j << 1)) =\n"
    "                vec<half, 8>(half(y0.x), half(y1.x), half(y0.y), half(y1.y),\n"
    "                             half(y0.z), half(y1.z), half(y0.w), half(y1.w));\n"
    "        }\n"
    "    } else if (hh < p.hq + p.hkv) {\n"
    "        uint kh = hh - p.hq;\n"
    "        ulong src_base = ulong(s) * p.n_qkv + ulong(p.hq + kh) * p.d;\n"
    "        ulong dst_cache = (ulong(kh) * p.max_seq_len + pos) * p.d;\n"
    "        uint j = v8 << 2;\n"
    "        ulong toff = ulong(pos) * half_d + j;\n"
    "        float4 cv = *(device const float4 *)(cos_tbl + toff);\n"
    "        float4 sv = *(device const float4 *)(sin_tbl + toff);\n"
    "        if (p.interleaved == 0u) {\n"
    "            float4 x0 = *(device const float4 *)(qkv + src_base + j);\n"
    "            float4 x1 = *(device const float4 *)(qkv + src_base + half_d + j);\n"
    "            *(device half4 *)(k_cache + dst_cache + j) = half4(x0 * cv - x1 * sv);\n"
    "            *(device half4 *)(k_cache + dst_cache + half_d + j) = half4(x1 * cv + x0 * sv);\n"
    "        } else {\n"
    "            float4 v0 = *(device const float4 *)(qkv + src_base + (j << 1));\n"
    "            float4 v1 = *(device const float4 *)(qkv + src_base + (j << 1) + 4u);\n"
    "            float4 x0 = float4(v0.x, v0.z, v1.x, v1.z);\n"
    "            float4 x1 = float4(v0.y, v0.w, v1.y, v1.w);\n"
    "            float4 y0 = x0 * cv - x1 * sv;\n"
    "            float4 y1 = x1 * cv + x0 * sv;\n"
    "            *(device vec<half, 8> *)(k_cache + dst_cache + (j << 1)) =\n"
    "                vec<half, 8>(half(y0.x), half(y1.x), half(y0.y), half(y1.y),\n"
    "                             half(y0.z), half(y1.z), half(y0.w), half(y1.w));\n"
    "        }\n"
    "    } else {\n"
    "        uint vh = hh - (p.hq + p.hkv);\n"
    "        uint off = v8 << 3;\n"
    "        ulong src_off = ulong(s) * p.n_qkv + ulong(p.hq + p.hkv + vh) * p.d + off;\n"
    "        ulong dst_cache = (ulong(vh) * p.max_seq_len + pos) * p.d + off;\n"
    "        float4 v0 = *(device const float4 *)(qkv + src_off);\n"
    "        float4 v1 = *(device const float4 *)(qkv + src_off + 4u);\n"
    "        *(device vec<half, 8> *)(v_cache + dst_cache) = pack_h8(v0, v1);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 3. Fused Attention Transpose + Optional SubLN + Absmax Quantization\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void tr_bn_attn_transpose_quant_1vec(\n"
    "    device const half *attn [[buffer(0)]],\n"
    "    device const half *sub_w [[buffer(1)]],\n"
    "    device char *q_out [[buffer(2)]],\n"
    "    device float *scales [[buffer(3)]],\n"
    "    constant bn_attn_tr_q_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.seq_q) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    uint d8 = p.d >> 3;\n"
    "    device const vec<half, 8> *wr = (device const vec<half, 8> *)sub_w;\n"
    "    device vec<char, 8> *qr = (device vec<char, 8> *)(q_out + ulong(tgid) * p.dim);\n"
    "    float4 a = float4(0.0f), b = float4(0.0f);\n"
    "    bool active = tid < p.nvec;\n"
    "    if (active) {\n"
    "        uint h = uint(tid) / d8;\n"
    "        uint v8 = uint(tid) - h * d8;\n"
    "        ulong src_off = (ulong(h) * p.seq_q + tgid) * p.d + (v8 << 3);\n"
    "        unpack_h8(*(device const vec<half, 8> *)(attn + src_off), a, b);\n"
    "    }\n"
    "    if (p.has_sub_norm != 0u) {\n"
    "        float sum_sq = active ? (dot(a, a) + dot(b, b)) : 0.0f;\n"
    "        float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "        float inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "        if (active) {\n"
    "            float4 wa, wb;\n"
    "            unpack_h8(wr[tid], wa, wb);\n"
    "            a = (a * inv) * wa;\n"
    "            b = (b * inv) * wb;\n"
    "        }\n"
    "    }\n"
    "    float lmax = active ? max_abs8(a, b) : 0.0f;\n"
    "    float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "    float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "    }\n"
    "    if (active) {\n"
    "        qr[tid] = quant8_f32(a, b, inv_s, p.qmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void tr_bn_attn_transpose_quant_stream(\n"
    "    device const half *attn [[buffer(0)]],\n"
    "    device const half *sub_w [[buffer(1)]],\n"
    "    device char *q_out [[buffer(2)]],\n"
    "    device float *scales [[buffer(3)]],\n"
    "    constant bn_attn_tr_q_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.seq_q) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    uint d8 = p.d >> 3;\n"
    "    device const vec<half, 8> *wr = (device const vec<half, 8> *)sub_w;\n"
    "    device vec<char, 8> *qr = (device vec<char, 8> *)(q_out + ulong(tgid) * p.dim);\n"
    "    float inv = 1.0f;\n"
    "    if (p.has_sub_norm != 0u) {\n"
    "        float sum_sq = 0.0f;\n"
    "        for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "            uint h = i / d8;\n"
    "            uint v8 = i - h * d8;\n"
    "            ulong src_off = (ulong(h) * p.seq_q + tgid) * p.d + (v8 << 3);\n"
    "            float4 a, b;\n"
    "            unpack_h8(*(device const vec<half, 8> *)(attn + src_off), a, b);\n"
    "            sum_sq += dot(a, a) + dot(b, b);\n"
    "        }\n"
    "        float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "        inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "    }\n"
    "    float lmax = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        uint h = i / d8;\n"
    "        uint v8 = i - h * d8;\n"
    "        ulong src_off = (ulong(h) * p.seq_q + tgid) * p.d + (v8 << 3);\n"
    "        float4 a, b;\n"
    "        unpack_h8(*(device const vec<half, 8> *)(attn + src_off), a, b);\n"
    "        if (p.has_sub_norm != 0u) {\n"
    "            float4 wa, wb;\n"
    "            unpack_h8(wr[i], wa, wb);\n"
    "            a = (a * inv) * wa;\n"
    "            b = (b * inv) * wb;\n"
    "        }\n"
    "        lmax = max(lmax, max_abs8(a, b));\n"
    "    }\n"
    "    float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "    float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "    }\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        uint h = i / d8;\n"
    "        uint v8 = i - h * d8;\n"
    "        ulong src_off = (ulong(h) * p.seq_q + tgid) * p.d + (v8 << 3);\n"
    "        float4 a, b;\n"
    "        unpack_h8(*(device const vec<half, 8> *)(attn + src_off), a, b);\n"
    "        if (p.has_sub_norm != 0u) {\n"
    "            float4 wa, wb;\n"
    "            unpack_h8(wr[i], wa, wb);\n"
    "            a = (a * inv) * wa;\n"
    "            b = (b * inv) * wb;\n"
    "        }\n"
    "        qr[i] = quant8_f32(a, b, inv_s, p.qmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 4. Fused Residual (FP16 + FP32) + RMSNorm + Absmax Quantization\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void tr_bn_res_rmsnorm_quant_1vec(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const float *o_f32 [[buffer(1)]],\n"
    "    device const half *w [[buffer(2)]],\n"
    "    device half *res_mid [[buffer(3)]],\n"
    "    device char *q_out [[buffer(4)]],\n"
    "    device float *scales [[buffer(5)]],\n"
    "    constant bn_norm_q_params &p [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    ulong row_off = ulong(tgid) * p.dim;\n"
    "    device const vec<half, 8> *xr = (device const vec<half, 8> *)(x + row_off);\n"
    "    device const float4 *or4 = (device const float4 *)(o_f32 + row_off);\n"
    "    device const vec<half, 8> *wr = (device const vec<half, 8> *)w;\n"
    "    device vec<half, 8> *rr = (device vec<half, 8> *)(res_mid + row_off);\n"
    "    device vec<char, 8> *qr = (device vec<char, 8> *)(q_out + row_off);\n"
    "    float4 a = float4(0.0f), b = float4(0.0f);\n"
    "    float sum_sq = 0.0f;\n"
    "    bool active = tid < p.nvec;\n"
    "    if (active) {\n"
    "        unpack_h8(xr[tid], a, b);\n"
    "        a += or4[uint(tid) * 2u];\n"
    "        b += or4[uint(tid) * 2u + 1u];\n"
    "        rr[tid] = pack_h8(a, b);\n"
    "        sum_sq = dot(a, a) + dot(b, b);\n"
    "    }\n"
    "    float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "    float inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "    float lmax = 0.0f;\n"
    "    if (active) {\n"
    "        float4 wa, wb;\n"
    "        unpack_h8(wr[tid], wa, wb);\n"
    "        a = (a * inv) * wa;\n"
    "        b = (b * inv) * wb;\n"
    "        lmax = max_abs8(a, b);\n"
    "    }\n"
    "    float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "    float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "    }\n"
    "    if (active) {\n"
    "        qr[tid] = quant8_f32(a, b, inv_s, p.qmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void tr_bn_res_rmsnorm_quant_stream(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const float *o_f32 [[buffer(1)]],\n"
    "    device const half *w [[buffer(2)]],\n"
    "    device half *res_mid [[buffer(3)]],\n"
    "    device char *q_out [[buffer(4)]],\n"
    "    device float *scales [[buffer(5)]],\n"
    "    constant bn_norm_q_params &p [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    ulong row_off = ulong(tgid) * p.dim;\n"
    "    device const vec<half, 8> *xr = (device const vec<half, 8> *)(x + row_off);\n"
    "    device const float4 *or4 = (device const float4 *)(o_f32 + row_off);\n"
    "    device const vec<half, 8> *wr = (device const vec<half, 8> *)w;\n"
    "    device vec<half, 8> *rr = (device vec<half, 8> *)(res_mid + row_off);\n"
    "    device vec<char, 8> *qr = (device vec<char, 8> *)(q_out + row_off);\n"
    "    float sum_sq = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        unpack_h8(xr[i], a, b);\n"
    "        a += or4[i * 2u];\n"
    "        b += or4[i * 2u + 1u];\n"
    "        rr[i] = pack_h8(a, b);\n"
    "        sum_sq += dot(a, a) + dot(b, b);\n"
    "    }\n"
    "    float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "    float inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "    float lmax = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b, wa, wb;\n"
    "        unpack_h8(xr[i], a, b);\n"
    "        a += or4[i * 2u];\n"
    "        b += or4[i * 2u + 1u];\n"
    "        unpack_h8(wr[i], wa, wb);\n"
    "        lmax = max(lmax, max_abs8((a * inv) * wa, (b * inv) * wb));\n"
    "    }\n"
    "    float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "    float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "    }\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b, wa, wb;\n"
    "        unpack_h8(xr[i], a, b);\n"
    "        a += or4[i * 2u];\n"
    "        b += or4[i * 2u + 1u];\n"
    "        unpack_h8(wr[i], wa, wb);\n"
    "        qr[i] = quant8_f32((a * inv) * wa, (b * inv) * wb, inv_s, p.qmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 5. Fused SwiGLU (FP32) + Optional SubLN + Absmax Quantization\n"
    "// ----------------------------------------------------------------------\n"
    "static inline float4 silu_mul4(float4 g, float4 u) {\n"
    "    return (g / (1.0f + exp2(-g * LOG2E_F))) * u;\n"
    "}\n"
    "\n"
    "kernel void tr_bn_swiglu_quant_1vec(\n"
    "    device const float *gu [[buffer(0)]],\n"
    "    device const half *sub_w [[buffer(1)]],\n"
    "    device char *q_out [[buffer(2)]],\n"
    "    device float *scales [[buffer(3)]],\n"
    "    constant bn_norm_q_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    ulong row_in = ulong(tgid) * (2ul * ulong(p.dim));\n"
    "    device const float4 *gr = (device const float4 *)(gu + row_in);\n"
    "    device const float4 *ur = (device const float4 *)(gu + row_in + p.dim);\n"
    "    device const vec<half, 8> *wr = (device const vec<half, 8> *)sub_w;\n"
    "    device vec<char, 8> *qr = (device vec<char, 8> *)(q_out + ulong(tgid) * p.dim);\n"
    "    float4 a = float4(0.0f), b = float4(0.0f);\n"
    "    bool active = tid < p.nvec;\n"
    "    if (active) {\n"
    "        uint i2 = uint(tid) * 2u;\n"
    "        a = silu_mul4(gr[i2], ur[i2]);\n"
    "        b = silu_mul4(gr[i2 + 1u], ur[i2 + 1u]);\n"
    "    }\n"
    "    if (p.has_sub_norm != 0u) {\n"
    "        float sum_sq = active ? (dot(a, a) + dot(b, b)) : 0.0f;\n"
    "        float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "        float inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "        if (active) {\n"
    "            float4 wa, wb;\n"
    "            unpack_h8(wr[tid], wa, wb);\n"
    "            a = (a * inv) * wa;\n"
    "            b = (b * inv) * wb;\n"
    "        }\n"
    "    }\n"
    "    float lmax = active ? max_abs8(a, b) : 0.0f;\n"
    "    float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "    float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "    }\n"
    "    if (active) {\n"
    "        qr[tid] = quant8_f32(a, b, inv_s, p.qmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Single-pass 2-vector variant for 8192 < I <= 16384 (e.g. Llama-3 8B I=14336).\n"
    "// Uses explicit scalar registers (no indexed array) to avoid stack spills.\n"
    "kernel void tr_bn_swiglu_quant_2vec(\n"
    "    device const float *gu [[buffer(0)]],\n"
    "    device const half *sub_w [[buffer(1)]],\n"
    "    device char *q_out [[buffer(2)]],\n"
    "    device float *scales [[buffer(3)]],\n"
    "    constant bn_norm_q_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    ulong row_in = ulong(tgid) * (2ul * ulong(p.dim));\n"
    "    device const float4 *gr = (device const float4 *)(gu + row_in);\n"
    "    device const float4 *ur = (device const float4 *)(gu + row_in + p.dim);\n"
    "    device const vec<half, 8> *wr = (device const vec<half, 8> *)sub_w;\n"
    "    device vec<char, 8> *qr = (device vec<char, 8> *)(q_out + ulong(tgid) * p.dim);\n"
    "    uint i0 = uint(tid);\n"
    "    uint i1 = i0 + uint(tg_sz);\n"
    "    bool act0 = i0 < p.nvec;\n"
    "    bool act1 = i1 < p.nvec;\n"
    "    float4 a0 = float4(0.0f), b0 = float4(0.0f);\n"
    "    float4 a1 = float4(0.0f), b1 = float4(0.0f);\n"
    "    if (act0) {\n"
    "        uint k0 = i0 * 2u;\n"
    "        a0 = silu_mul4(gr[k0], ur[k0]);\n"
    "        b0 = silu_mul4(gr[k0 + 1u], ur[k0 + 1u]);\n"
    "    }\n"
    "    if (act1) {\n"
    "        uint k1 = i1 * 2u;\n"
    "        a1 = silu_mul4(gr[k1], ur[k1]);\n"
    "        b1 = silu_mul4(gr[k1 + 1u], ur[k1 + 1u]);\n"
    "    }\n"
    "    if (p.has_sub_norm != 0u) {\n"
    "        float sum_sq = 0.0f;\n"
    "        if (act0) sum_sq += dot(a0, a0) + dot(b0, b0);\n"
    "        if (act1) sum_sq += dot(a1, a1) + dot(b1, b1);\n"
    "        float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "        float inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "        if (act0) {\n"
    "            float4 wa, wb;\n"
    "            unpack_h8(wr[i0], wa, wb);\n"
    "            a0 = (a0 * inv) * wa;\n"
    "            b0 = (b0 * inv) * wb;\n"
    "        }\n"
    "        if (act1) {\n"
    "            float4 wa, wb;\n"
    "            unpack_h8(wr[i1], wa, wb);\n"
    "            a1 = (a1 * inv) * wa;\n"
    "            b1 = (b1 * inv) * wb;\n"
    "        }\n"
    "    }\n"
    "    float lmax = 0.0f;\n"
    "    if (act0) lmax = max(lmax, max_abs8(a0, b0));\n"
    "    if (act1) lmax = max(lmax, max_abs8(a1, b1));\n"
    "    float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "    float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "    }\n"
    "    if (act0) qr[i0] = quant8_f32(a0, b0, inv_s, p.qmax);\n"
    "    if (act1) qr[i1] = quant8_f32(a1, b1, inv_s, p.qmax);\n"
    "}\n"
    "\n"
    "kernel void tr_bn_swiglu_quant_stream(\n"
    "    device const float *gu [[buffer(0)]],\n"
    "    device const half *sub_w [[buffer(1)]],\n"
    "    device char *q_out [[buffer(2)]],\n"
    "    device float *scales [[buffer(3)]],\n"
    "    constant bn_norm_q_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    ulong row_in = ulong(tgid) * (2ul * ulong(p.dim));\n"
    "    device const float *gp = gu + row_in;\n"
    "    device const float *up = gu + row_in + p.dim;\n"
    "    device char *qp = q_out + ulong(tgid) * p.dim;\n"
    "    if ((p.dim & 7u) == 0u) {\n"
    "        device const float4 *gr = (device const float4 *)gp;\n"
    "        device const float4 *ur = (device const float4 *)up;\n"
    "        device const vec<half, 8> *wr = (device const vec<half, 8> *)sub_w;\n"
    "        device vec<char, 8> *qr = (device vec<char, 8> *)qp;\n"
    "        float inv = 1.0f;\n"
    "        if (p.has_sub_norm != 0u) {\n"
    "            float sum_sq = 0.0f;\n"
    "            for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "                float4 a = silu_mul4(gr[i * 2u], ur[i * 2u]);\n"
    "                float4 b = silu_mul4(gr[i * 2u + 1u], ur[i * 2u + 1u]);\n"
    "                sum_sq += dot(a, a) + dot(b, b);\n"
    "            }\n"
    "            float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "            inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "        }\n"
    "        float lmax = 0.0f;\n"
    "        for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "            float4 a = silu_mul4(gr[i * 2u], ur[i * 2u]);\n"
    "            float4 b = silu_mul4(gr[i * 2u + 1u], ur[i * 2u + 1u]);\n"
    "            if (p.has_sub_norm != 0u) {\n"
    "                float4 wa, wb;\n"
    "                unpack_h8(wr[i], wa, wb);\n"
    "                a = (a * inv) * wa;\n"
    "                b = (b * inv) * wb;\n"
    "            }\n"
    "            lmax = max(lmax, max_abs8(a, b));\n"
    "        }\n"
    "        float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "        float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "        if (tid == 0u) {\n"
    "            scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "        }\n"
    "        for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "            float4 a = silu_mul4(gr[i * 2u], ur[i * 2u]);\n"
    "            float4 b = silu_mul4(gr[i * 2u + 1u], ur[i * 2u + 1u]);\n"
    "            if (p.has_sub_norm != 0u) {\n"
    "                float4 wa, wb;\n"
    "                unpack_h8(wr[i], wa, wb);\n"
    "                a = (a * inv) * wa;\n"
    "                b = (b * inv) * wb;\n"
    "            }\n"
    "            qr[i] = quant8_f32(a, b, inv_s, p.qmax);\n"
    "        }\n"
    "    } else {\n"
    "        float inv = 1.0f;\n"
    "        if (p.has_sub_norm != 0u) {\n"
    "            float sum_sq = 0.0f;\n"
    "            for (uint c = tid; c < p.dim; c += tg_sz) {\n"
    "                float g = gp[c];\n"
    "                float v = (g / (1.0f + exp2(-g * LOG2E_F))) * up[c];\n"
    "                sum_sq += v * v;\n"
    "            }\n"
    "            float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "            inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "        }\n"
    "        float lmax = 0.0f;\n"
    "        for (uint c = tid; c < p.dim; c += tg_sz) {\n"
    "            float g = gp[c];\n"
    "            float v = (g / (1.0f + exp2(-g * LOG2E_F))) * up[c];\n"
    "            if (p.has_sub_norm != 0u) v = (v * inv) * float(sub_w[c]);\n"
    "            lmax = max(lmax, abs(v));\n"
    "        }\n"
    "        float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "        float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "        if (tid == 0u) {\n"
    "            scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "        }\n"
    "        for (uint c = tid; c < p.dim; c += tg_sz) {\n"
    "            float g = gp[c];\n"
    "            float v = (g / (1.0f + exp2(-g * LOG2E_F))) * up[c];\n"
    "            if (p.has_sub_norm != 0u) v = (v * inv) * float(sub_w[c]);\n"
    "            float q = clamp(rint(v * inv_s), -p.qmax, p.qmax);\n"
    "            qp[c] = char(int(q));\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 6. Final Residual Add: FP16 + FP32 -> FP16\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void tr_bn_res_add_f32_to_f16(\n"
    "    device const half *res_mid [[buffer(0)]],\n"
    "    device const float *down_f32 [[buffer(1)]],\n"
    "    device half *out [[buffer(2)]],\n"
    "    constant ulong &nvec [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (ulong(gid) >= nvec) return;\n"
    "    float4 a, b;\n"
    "    unpack_h8(((device const vec<half, 8> *)res_mid)[gid], a, b);\n"
    "    device const float4 *df4 = (device const float4 *)down_f32;\n"
    "    a += df4[ulong(gid) * 2ul];\n"
    "    b += df4[ulong(gid) * 2ul + 1ul];\n"
    "    ((device vec<half, 8> *)out)[gid] = pack_h8(a, b);\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 7. Fused Float32 QKV RoPE + Paged/Quantized KV-Cache Append\n"
    "// ----------------------------------------------------------------------\n"
    "struct bn_qkv_rope_paged_params {\n"
    "    uint batch;\n"
    "    uint seq_q;\n"
    "    uint max_seq_kv;\n"
    "    uint rope_len;\n"
    "    uint block_size;\n"
    "    uint num_blocks;\n"
    "    uint max_blocks_per_seq;\n"
    "    uint hq;\n"
    "    uint hkv;\n"
    "    uint d;\n"
    "    uint n_qkv;\n"
    "    uint interleaved;\n"
    "    uint group_size;\n"
    "    uint ng;\n"
    "    uint has_zeros;\n"
    "    uint has_pos_offsets;\n"
    "};\n"
    "\n"
    "struct bn_attn_tr_q_batched_params {\n"
    "    uint batch;\n"
    "    uint seq_q;\n"
    "    uint hq;\n"
    "    uint d;\n"
    "    uint dim;\n"
    "    uint nvec;\n"
    "    float eps;\n"
    "    float qmax;\n"
    "    uint has_sub_norm;\n"
    "};\n"
    "\n"
    "static inline uint bn_resolve_rope_pos(\n"
    "    uint b, uint qi, int kv_pos_i,\n"
    "    device const uint *pos_offsets,\n"
    "    constant bn_qkv_rope_paged_params &p)\n"
    "{\n"
    "    ulong rp = 0ul;\n"
    "    if (p.has_pos_offsets != 0u) {\n"
    "        rp = ulong(pos_offsets[b]) + ulong(qi);\n"
    "    } else if (kv_pos_i >= 0) {\n"
    "        rp = ulong(uint(kv_pos_i));\n"
    "    }\n"
    "    if (p.rope_len == 0u) {\n"
    "        return 0u;\n"
    "    }\n"
    "    if (rp >= ulong(p.rope_len)) {\n"
    "        rp = ulong(p.rope_len - 1u);\n"
    "    }\n"
    "    return uint(rp);\n"
    "}\n"
    "\n"
    "static inline float bn_load_kv_elem_f32(\n"
    "    device const float *qkv,\n"
    "    device const float *cos_tbl,\n"
    "    device const float *sin_tbl,\n"
    "    ulong src_base, ulong toff, uint d_idx, uint half_d,\n"
    "    bool is_k, uint interleaved)\n"
    "{\n"
    "    if (!is_k) {\n"
    "        return float(half(qkv[src_base + d_idx]));\n"
    "    }\n"
    "    if (interleaved == 0u) {\n"
    "        bool upper = (d_idx >= half_d);\n"
    "        uint j = upper ? (d_idx - half_d) : d_idx;\n"
    "        float x0 = qkv[src_base + j];\n"
    "        float x1 = qkv[src_base + half_d + j];\n"
    "        float cv = cos_tbl[toff + j];\n"
    "        float sv = sin_tbl[toff + j];\n"
    "        half h = upper ? half(x1 * cv + x0 * sv) : half(x0 * cv - x1 * sv);\n"
    "        return float(h);\n"
    "    }\n"
    "    uint j = d_idx >> 1;\n"
    "    bool odd = (d_idx & 1u) != 0u;\n"
    "    float x0 = qkv[src_base + (j << 1)];\n"
    "    float x1 = qkv[src_base + (j << 1) + 1u];\n"
    "    float cv = cos_tbl[toff + j];\n"
    "    float sv = sin_tbl[toff + j];\n"
    "    half h = odd ? half(x1 * cv + x0 * sv) : half(x0 * cv - x1 * sv);\n"
    "    return float(h);\n"
    "}\n"
    "\n"
    "static inline void bn_write_q_rope_sg(\n"
    "    device const float *qkv,\n"
    "    device half *q_out,\n"
    "    device const float *cos_tbl,\n"
    "    device const float *sin_tbl,\n"
    "    uint m, uint b, uint qi, uint hh, uint rope_pos,\n"
    "    constant bn_qkv_rope_paged_params &p, uint lid)\n"
    "{\n"
    "    uint half_d = p.d >> 1;\n"
    "    ulong src_base = ulong(m) * p.n_qkv + ulong(hh) * p.d;\n"
    "    ulong dst_base = ((ulong(b) * p.hq + hh) * p.seq_q + qi) * p.d;\n"
    "    ulong toff = ulong(rope_pos) * half_d;\n"
    "    for (uint j = lid; j < half_d; j += 32u) {\n"
    "        float cv = cos_tbl[toff + j];\n"
    "        float sv = sin_tbl[toff + j];\n"
    "        if (p.interleaved == 0u) {\n"
    "            float x0 = qkv[src_base + j];\n"
    "            float x1 = qkv[src_base + half_d + j];\n"
    "            q_out[dst_base + j] = half(x0 * cv - x1 * sv);\n"
    "            q_out[dst_base + half_d + j] = half(x1 * cv + x0 * sv);\n"
    "        } else {\n"
    "            float x0 = qkv[src_base + (j << 1)];\n"
    "            float x1 = qkv[src_base + (j << 1) + 1u];\n"
    "            q_out[dst_base + (j << 1)] = half(x0 * cv - x1 * sv);\n"
    "            q_out[dst_base + (j << 1) + 1u] = half(x1 * cv + x0 * sv);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bn_qkv_rope_paged_native(\n"
    "    device const float *qkv [[buffer(0)]],\n"
    "    device half *q_out [[buffer(1)]],\n"
    "    device half *k_cache [[buffer(2)]],\n"
    "    device half *v_cache [[buffer(3)]],\n"
    "    device const float *cos_tbl [[buffer(4)]],\n"
    "    device const float *sin_tbl [[buffer(5)]],\n"
    "    device const uint *block_tables [[buffer(6)]],\n"
    "    device const uint *seq_lens [[buffer(7)]],\n"
    "    device const uint *pos_offsets [[buffer(8)]],\n"
    "    constant bn_qkv_rope_paged_params &p [[buffer(9)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint d8 = p.d >> 3;\n"
    "    uint total_heads = p.hq + 2u * p.hkv;\n"
    "    uint M = p.batch * p.seq_q;\n"
    "    ulong total = ulong(total_heads) * ulong(M) * ulong(d8);\n"
    "    if (ulong(gid) >= total) {\n"
    "        return;\n"
    "    }\n"
    "    uint v8 = gid % d8;\n"
    "    uint tmp = gid / d8;\n"
    "    uint m = tmp % M;\n"
    "    uint hh = tmp / M;\n"
    "    uint b = m / p.seq_q;\n"
    "    uint qi = m - b * p.seq_q;\n"
    "    uint sl = min(seq_lens[b], p.max_seq_kv);\n"
    "    int kv_pos_i = int(sl) - int(p.seq_q) + int(qi);\n"
    "    uint half_d = p.d >> 1;\n"
    "\n"
    "    if (hh < p.hq) {\n"
    "        uint rpos = bn_resolve_rope_pos(b, qi, kv_pos_i, pos_offsets, p);\n"
    "        ulong src_base = ulong(m) * p.n_qkv + ulong(hh) * p.d;\n"
    "        ulong dst_base = ((ulong(b) * p.hq + hh) * p.seq_q + qi) * p.d;\n"
    "        uint j = v8 << 2;\n"
    "        ulong toff = ulong(rpos) * half_d + j;\n"
    "        float4 cv = *(device const float4 *)(cos_tbl + toff);\n"
    "        float4 sv = *(device const float4 *)(sin_tbl + toff);\n"
    "        if (p.interleaved == 0u) {\n"
    "            float4 x0 = *(device const float4 *)(qkv + src_base + j);\n"
    "            float4 x1 = *(device const float4 *)(qkv + src_base + half_d + j);\n"
    "            *(device half4 *)(q_out + dst_base + j) = half4(x0 * cv - x1 * sv);\n"
    "            *(device half4 *)(q_out + dst_base + half_d + j) = half4(x1 * cv + x0 * sv);\n"
    "        } else {\n"
    "            float4 v0 = *(device const float4 *)(qkv + src_base + (j << 1));\n"
    "            float4 v1 = *(device const float4 *)(qkv + src_base + (j << 1) + 4u);\n"
    "            float4 x0 = float4(v0.x, v0.z, v1.x, v1.z);\n"
    "            float4 x1 = float4(v0.y, v0.w, v1.y, v1.w);\n"
    "            float4 y0 = x0 * cv - x1 * sv;\n"
    "            float4 y1 = x1 * cv + x0 * sv;\n"
    "            *(device vec<half, 8> *)(q_out + dst_base + (j << 1)) =\n"
    "                vec<half, 8>(half(y0.x), half(y1.x), half(y0.y), half(y1.y),\n"
    "                             half(y0.z), half(y1.z), half(y0.w), half(y1.w));\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (kv_pos_i < 0) {\n"
    "        return;\n"
    "    }\n"
    "    uint kv_pos = uint(kv_pos_i);\n"
    "    uint lb = kv_pos / p.block_size;\n"
    "    uint slot = kv_pos - lb * p.block_size;\n"
    "    uint pb = block_tables[ulong(b) * p.max_blocks_per_seq + lb];\n"
    "    if (pb >= p.num_blocks) {\n"
    "        return;\n"
    "    }\n"
    "    if (hh < p.hq + p.hkv) {\n"
    "        uint kh = hh - p.hq;\n"
    "        uint rpos = bn_resolve_rope_pos(b, qi, kv_pos_i, pos_offsets, p);\n"
    "        ulong src_base = ulong(m) * p.n_qkv + ulong(p.hq + kh) * p.d;\n"
    "        ulong dst_cache = ((ulong(pb) * p.hkv + kh) * p.block_size + slot) * p.d;\n"
    "        uint j = v8 << 2;\n"
    "        ulong toff = ulong(rpos) * half_d + j;\n"
    "        float4 cv = *(device const float4 *)(cos_tbl + toff);\n"
    "        float4 sv = *(device const float4 *)(sin_tbl + toff);\n"
    "        if (p.interleaved == 0u) {\n"
    "            float4 x0 = *(device const float4 *)(qkv + src_base + j);\n"
    "            float4 x1 = *(device const float4 *)(qkv + src_base + half_d + j);\n"
    "            *(device half4 *)(k_cache + dst_cache + j) = half4(x0 * cv - x1 * sv);\n"
    "            *(device half4 *)(k_cache + dst_cache + half_d + j) = half4(x1 * cv + x0 * sv);\n"
    "        } else {\n"
    "            float4 v0 = *(device const float4 *)(qkv + src_base + (j << 1));\n"
    "            float4 v1 = *(device const float4 *)(qkv + src_base + (j << 1) + 4u);\n"
    "            float4 x0 = float4(v0.x, v0.z, v1.x, v1.z);\n"
    "            float4 x1 = float4(v0.y, v0.w, v1.y, v1.w);\n"
    "            float4 y0 = x0 * cv - x1 * sv;\n"
    "            float4 y1 = x1 * cv + x0 * sv;\n"
    "            *(device vec<half, 8> *)(k_cache + dst_cache + (j << 1)) =\n"
    "                vec<half, 8>(half(y0.x), half(y1.x), half(y0.y), half(y1.y),\n"
    "                             half(y0.z), half(y1.z), half(y0.w), half(y1.w));\n"
    "        }\n"
    "    } else {\n"
    "        uint vh = hh - (p.hq + p.hkv);\n"
    "        uint off = v8 << 3;\n"
    "        ulong src_off = ulong(m) * p.n_qkv + ulong(p.hq + p.hkv + vh) * p.d + off;\n"
    "        ulong dst_cache = ((ulong(pb) * p.hkv + vh) * p.block_size + slot) * p.d + off;\n"
    "        float4 v0 = *(device const float4 *)(qkv + src_off);\n"
    "        float4 v1 = *(device const float4 *)(qkv + src_off + 4u);\n"
    "        *(device vec<half, 8> *)(v_cache + dst_cache) = pack_h8(v0, v1);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bn_qkv_rope_paged_i8(\n"
    "    device const float *qkv [[buffer(0)]],\n"
    "    device half *q_out [[buffer(1)]],\n"
    "    device uchar *k_cache [[buffer(2)]],\n"
    "    device uchar *v_cache [[buffer(3)]],\n"
    "    device half *k_scales [[buffer(4)]],\n"
    "    device half *v_scales [[buffer(5)]],\n"
    "    device uchar *k_zeros [[buffer(6)]],\n"
    "    device uchar *v_zeros [[buffer(7)]],\n"
    "    device const float *cos_tbl [[buffer(8)]],\n"
    "    device const float *sin_tbl [[buffer(9)]],\n"
    "    device const uint *block_tables [[buffer(10)]],\n"
    "    device const uint *seq_lens [[buffer(11)]],\n"
    "    device const uint *pos_offsets [[buffer(12)]],\n"
    "    constant bn_qkv_rope_paged_params &p [[buffer(13)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint total_heads = p.hq + 2u * p.hkv;\n"
    "    uint M = p.batch * p.seq_q;\n"
    "    ulong sg_global = ulong(tgid) * 4ul + ulong(sg);\n"
    "    ulong total_sgs = ulong(M) * ulong(total_heads);\n"
    "    if (sg_global >= total_sgs) {\n"
    "        return;\n"
    "    }\n"
    "    uint m = uint(sg_global / ulong(total_heads));\n"
    "    uint hh = uint(sg_global - ulong(m) * ulong(total_heads));\n"
    "    uint b = m / p.seq_q;\n"
    "    uint qi = m - b * p.seq_q;\n"
    "    uint sl = min(seq_lens[b], p.max_seq_kv);\n"
    "    int kv_pos_i = int(sl) - int(p.seq_q) + int(qi);\n"
    "    uint rpos = bn_resolve_rope_pos(b, qi, kv_pos_i, pos_offsets, p);\n"
    "\n"
    "    if (hh < p.hq) {\n"
    "        bn_write_q_rope_sg(qkv, q_out, cos_tbl, sin_tbl, m, b, qi, hh, rpos, p, lid);\n"
    "        return;\n"
    "    }\n"
    "    if (kv_pos_i < 0) {\n"
    "        return;\n"
    "    }\n"
    "    uint kv_pos = uint(kv_pos_i);\n"
    "    uint lb = kv_pos / p.block_size;\n"
    "    uint slot = kv_pos - lb * p.block_size;\n"
    "    uint pb = block_tables[ulong(b) * p.max_blocks_per_seq + lb];\n"
    "    if (pb >= p.num_blocks) {\n"
    "        return;\n"
    "    }\n"
    "    bool is_k = (hh < p.hq + p.hkv);\n"
    "    uint kvh = is_k ? (hh - p.hq) : (hh - p.hq - p.hkv);\n"
    "    ulong src_base = ulong(m) * p.n_qkv + ulong(hh) * p.d;\n"
    "    ulong tok_idx = (ulong(pb) * p.hkv + kvh) * p.block_size + slot;\n"
    "    device uchar *qrow = (is_k ? k_cache : v_cache) + tok_idx * p.d;\n"
    "    device half *sc_buf = is_k ? k_scales : v_scales;\n"
    "    device uchar *zp_buf = is_k ? k_zeros : v_zeros;\n"
    "    uint half_d = p.d >> 1;\n"
    "    ulong toff = ulong(rpos) * half_d;\n"
    "    uint chunks = p.group_size >> 5;\n"
    "\n"
    "    for (uint g = 0u; g < p.ng; g++) {\n"
    "        uint c0 = g * p.group_size;\n"
    "        ulong gi = tok_idx * p.ng + g;\n"
    "        float v0 = bn_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                       c0 + lid, half_d, is_k, p.interleaved);\n"
    "        float v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;\n"
    "        if (chunks >= 2u) {\n"
    "            v1 = bn_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                     c0 + 32u + lid, half_d, is_k, p.interleaved);\n"
    "        }\n"
    "        if (chunks == 4u) {\n"
    "            v2 = bn_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                     c0 + 64u + lid, half_d, is_k, p.interleaved);\n"
    "            v3 = bn_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                     c0 + 96u + lid, half_d, is_k, p.interleaved);\n"
    "        }\n"
    "        if (p.has_zeros == 0u) {\n"
    "            float labs = fabs(v0);\n"
    "            if (chunks >= 2u) labs = fmax(labs, fabs(v1));\n"
    "            if (chunks == 4u) labs = fmax(labs, fmax(fabs(v2), fabs(v3)));\n"
    "            float max_abs = simd_max(labs);\n"
    "            float sc_raw = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;\n"
    "            half sc_h = half(sc_raw);\n"
    "            float sc = float(sc_h);\n"
    "            if (max_abs > 0.0f && sc == 0.0f) {\n"
    "                sc_h = as_type<half>(ushort(0x0001u));\n"
    "                sc = float(sc_h);\n"
    "            }\n"
    "            if (lid == 0u) {\n"
    "                sc_buf[gi] = sc_h;\n"
    "            }\n"
    "            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
    "            float s0 = v0 * inv;\n"
    "            qrow[c0 + lid] = as_type<uchar>(char(isnan(s0) ? 0 : int(clamp(rint(s0), -127.0f, 127.0f))));\n"
    "            if (chunks >= 2u) {\n"
    "                float s1 = v1 * inv;\n"
    "                qrow[c0 + 32u + lid] = as_type<uchar>(char(isnan(s1) ? 0 : int(clamp(rint(s1), -127.0f, 127.0f))));\n"
    "            }\n"
    "            if (chunks == 4u) {\n"
    "                float s2 = v2 * inv;\n"
    "                float s3 = v3 * inv;\n"
    "                qrow[c0 + 64u + lid] = as_type<uchar>(char(isnan(s2) ? 0 : int(clamp(rint(s2), -127.0f, 127.0f))));\n"
    "                qrow[c0 + 96u + lid] = as_type<uchar>(char(isnan(s3) ? 0 : int(clamp(rint(s3), -127.0f, 127.0f))));\n"
    "            }\n"
    "        } else {\n"
    "            float lmin = v0, lmax = v0;\n"
    "            if (chunks >= 2u) { lmin = fmin(lmin, v1); lmax = fmax(lmax, v1); }\n"
    "            if (chunks == 4u) { lmin = fmin(lmin, fmin(v2, v3)); lmax = fmax(lmax, fmax(v2, v3)); }\n"
    "            float vmin = simd_min(lmin);\n"
    "            float vmax = simd_max(lmax);\n"
    "            float span = vmax - vmin;\n"
    "            if (span == 0.0f) {\n"
    "                if (vmin == 0.0f) {\n"
    "                    if (lid == 0u) { sc_buf[gi] = half(0.0h); zp_buf[gi] = 0u; }\n"
    "                    qrow[c0 + lid] = 0u;\n"
    "                    if (chunks >= 2u) qrow[c0 + 32u + lid] = 0u;\n"
    "                    if (chunks == 4u) { qrow[c0 + 64u + lid] = 0u; qrow[c0 + 96u + lid] = 0u; }\n"
    "                } else {\n"
    "                    half sc_h = half(fabs(vmin) / 255.0f);\n"
    "                    float sc = float(sc_h);\n"
    "                    if (sc == 0.0f) {\n"
    "                        sc_h = as_type<half>(ushort(0x0001u));\n"
    "                        sc = float(sc_h);\n"
    "                    }\n"
    "                    uint zp = (vmin > 0.0f) ? 0u : 255u;\n"
    "                    float dv = vmin / sc;\n"
    "                    int qv = (isnan(dv) ? 0 : int(clamp(rint(dv), -512.0f, 512.0f))) + int(zp);\n"
    "                    uchar qb = uchar(clamp(qv, 0, 255));\n"
    "                    if (lid == 0u) { sc_buf[gi] = sc_h; zp_buf[gi] = uchar(zp); }\n"
    "                    qrow[c0 + lid] = qb;\n"
    "                    if (chunks >= 2u) qrow[c0 + 32u + lid] = qb;\n"
    "                    if (chunks == 4u) { qrow[c0 + 64u + lid] = qb; qrow[c0 + 96u + lid] = qb; }\n"
    "                }\n"
    "            } else {\n"
    "                half sc_h = half(span / 255.0f);\n"
    "                float sc = float(sc_h);\n"
    "                if (sc == 0.0f) {\n"
    "                    sc_h = as_type<half>(ushort(0x0001u));\n"
    "                    sc = float(sc_h);\n"
    "                }\n"
    "                float inv = 1.0f / sc;\n"
    "                float zv = -vmin * inv;\n"
    "                int z = isnan(zv) ? 0 : int(clamp(rint(zv), 0.0f, 255.0f));\n"
    "                if (lid == 0u) { sc_buf[gi] = sc_h; zp_buf[gi] = uchar(z); }\n"
    "                float s0 = v0 * inv;\n"
    "                qrow[c0 + lid] = uchar(clamp((isnan(s0) ? 0 : int(clamp(rint(s0), -512.0f, 512.0f))) + z, 0, 255));\n"
    "                if (chunks >= 2u) {\n"
    "                    float s1 = v1 * inv;\n"
    "                    qrow[c0 + 32u + lid] = uchar(clamp((isnan(s1) ? 0 : int(clamp(rint(s1), -512.0f, 512.0f))) + z, 0, 255));\n"
    "                }\n"
    "                if (chunks == 4u) {\n"
    "                    float s2 = v2 * inv;\n"
    "                    float s3 = v3 * inv;\n"
    "                    qrow[c0 + 64u + lid] = uchar(clamp((isnan(s2) ? 0 : int(clamp(rint(s2), -512.0f, 512.0f))) + z, 0, 255));\n"
    "                    qrow[c0 + 96u + lid] = uchar(clamp((isnan(s3) ? 0 : int(clamp(rint(s3), -512.0f, 512.0f))) + z, 0, 255));\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void bn_pack_q4_chunk(device uchar *qrow, uint base_d,\n"
    "                                    uint lid, float v, float inv, int z)\n"
    "{\n"
    "    float sv = v * inv;\n"
    "    int qv = (inv > 0.0f)\n"
    "                 ? ((isnan(sv) ? 0 : int(clamp(rint(sv), -64.0f, 64.0f))) + z)\n"
    "                 : z;\n"
    "    uint qu = uint(clamp(qv, 0, 15));\n"
    "    uint q_hi = simd_shuffle_xor(qu, 1);\n"
    "    if ((lid & 1u) == 0u) {\n"
    "        qrow[(base_d + lid) >> 1] = uchar(qu | (q_hi << 4));\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bn_qkv_rope_paged_q4(\n"
    "    device const float *qkv [[buffer(0)]],\n"
    "    device half *q_out [[buffer(1)]],\n"
    "    device uchar *k_cache [[buffer(2)]],\n"
    "    device uchar *v_cache [[buffer(3)]],\n"
    "    device half *k_scales [[buffer(4)]],\n"
    "    device half *v_scales [[buffer(5)]],\n"
    "    device atomic_uint *k_zeros [[buffer(6)]],\n"
    "    device atomic_uint *v_zeros [[buffer(7)]],\n"
    "    device const float *cos_tbl [[buffer(8)]],\n"
    "    device const float *sin_tbl [[buffer(9)]],\n"
    "    device const uint *block_tables [[buffer(10)]],\n"
    "    device const uint *seq_lens [[buffer(11)]],\n"
    "    device const uint *pos_offsets [[buffer(12)]],\n"
    "    constant bn_qkv_rope_paged_params &p [[buffer(13)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint total_heads = p.hq + 2u * p.hkv;\n"
    "    uint M = p.batch * p.seq_q;\n"
    "    ulong sg_global = ulong(tgid) * 4ul + ulong(sg);\n"
    "    ulong total_sgs = ulong(M) * ulong(total_heads);\n"
    "    if (sg_global >= total_sgs) {\n"
    "        return;\n"
    "    }\n"
    "    uint m = uint(sg_global / ulong(total_heads));\n"
    "    uint hh = uint(sg_global - ulong(m) * ulong(total_heads));\n"
    "    uint b = m / p.seq_q;\n"
    "    uint qi = m - b * p.seq_q;\n"
    "    uint sl = min(seq_lens[b], p.max_seq_kv);\n"
    "    int kv_pos_i = int(sl) - int(p.seq_q) + int(qi);\n"
    "    uint rpos = bn_resolve_rope_pos(b, qi, kv_pos_i, pos_offsets, p);\n"
    "\n"
    "    if (hh < p.hq) {\n"
    "        bn_write_q_rope_sg(qkv, q_out, cos_tbl, sin_tbl, m, b, qi, hh, rpos, p, lid);\n"
    "        return;\n"
    "    }\n"
    "    if (kv_pos_i < 0) {\n"
    "        return;\n"
    "    }\n"
    "    uint kv_pos = uint(kv_pos_i);\n"
    "    uint lb = kv_pos / p.block_size;\n"
    "    uint slot = kv_pos - lb * p.block_size;\n"
    "    uint pb = block_tables[ulong(b) * p.max_blocks_per_seq + lb];\n"
    "    if (pb >= p.num_blocks) {\n"
    "        return;\n"
    "    }\n"
    "    bool is_k = (hh < p.hq + p.hkv);\n"
    "    uint kvh = is_k ? (hh - p.hq) : (hh - p.hq - p.hkv);\n"
    "    ulong src_base = ulong(m) * p.n_qkv + ulong(hh) * p.d;\n"
    "    ulong tok_idx = (ulong(pb) * p.hkv + kvh) * p.block_size + slot;\n"
    "    device uchar *qrow = (is_k ? k_cache : v_cache) + tok_idx * (p.d >> 1);\n"
    "    device half *sc_buf = is_k ? k_scales : v_scales;\n"
    "    device atomic_uint *zp_buf = is_k ? k_zeros : v_zeros;\n"
    "    uint half_d = p.d >> 1;\n"
    "    ulong toff = ulong(rpos) * half_d;\n"
    "    uint chunks = p.group_size >> 5;\n"
    "    ulong gi_base = tok_idx * p.ng;\n"
    "    uint z_pack = 0u;\n"
    "\n"
    "    for (uint g = 0u; g < p.ng; g++) {\n"
    "        uint c0 = g * p.group_size;\n"
    "        ulong gi = gi_base + g;\n"
    "        float v0 = bn_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                       c0 + lid, half_d, is_k, p.interleaved);\n"
    "        float v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;\n"
    "        if (chunks >= 2u) {\n"
    "            v1 = bn_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                     c0 + 32u + lid, half_d, is_k, p.interleaved);\n"
    "        }\n"
    "        if (chunks == 4u) {\n"
    "            v2 = bn_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                     c0 + 64u + lid, half_d, is_k, p.interleaved);\n"
    "            v3 = bn_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                     c0 + 96u + lid, half_d, is_k, p.interleaved);\n"
    "        }\n"
    "        float lmin = v0, lmax = v0;\n"
    "        if (chunks >= 2u) { lmin = fmin(lmin, v1); lmax = fmax(lmax, v1); }\n"
    "        if (chunks == 4u) { lmin = fmin(lmin, fmin(v2, v3)); lmax = fmax(lmax, fmax(v2, v3)); }\n"
    "        float vmin = simd_min(lmin);\n"
    "        float vmax = simd_max(lmax);\n"
    "\n"
    "        half sc_h = half(0.0h);\n"
    "        int z = 0;\n"
    "        float inv = 0.0f;\n"
    "        if (p.has_zeros == 0u) {\n"
    "            float hi = (vmax > 0.0f) ? vmax : 0.0f;\n"
    "            sc_h = half(hi / 15.0f);\n"
    "            float sc = float(sc_h);\n"
    "            if (hi > 0.0f && sc == 0.0f) {\n"
    "                sc_h = as_type<half>(ushort(0x0001u));\n"
    "                sc = float(sc_h);\n"
    "            }\n"
    "            inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
    "        } else {\n"
    "            float span = vmax - vmin;\n"
    "            if (span == 0.0f) {\n"
    "                if (vmin == 0.0f) {\n"
    "                    sc_h = half(0.0h);\n"
    "                    z = 0;\n"
    "                    inv = 0.0f;\n"
    "                } else {\n"
    "                    sc_h = half(fabs(vmin) / 15.0f);\n"
    "                    float sc = float(sc_h);\n"
    "                    if (sc == 0.0f) {\n"
    "                        sc_h = as_type<half>(ushort(0x0001u));\n"
    "                        sc = float(sc_h);\n"
    "                    }\n"
    "                    z = (vmin > 0.0f) ? 0 : 15;\n"
    "                    inv = 1.0f / sc;\n"
    "                }\n"
    "            } else {\n"
    "                sc_h = half(span / 15.0f);\n"
    "                float sc = float(sc_h);\n"
    "                if (sc == 0.0f) {\n"
    "                    sc_h = as_type<half>(ushort(0x0001u));\n"
    "                    sc = float(sc_h);\n"
    "                }\n"
    "                inv = 1.0f / sc;\n"
    "                float zv = -vmin * inv;\n"
    "                z = isnan(zv) ? 0 : int(clamp(rint(zv), 0.0f, 15.0f));\n"
    "            }\n"
    "            z_pack |= (uint(z) & 0xFu) << (g << 2);\n"
    "        }\n"
    "        if (lid == 0u) {\n"
    "            sc_buf[gi] = sc_h;\n"
    "        }\n"
    "        bn_pack_q4_chunk(qrow, c0, lid, v0, inv, z);\n"
    "        if (chunks >= 2u) {\n"
    "            bn_pack_q4_chunk(qrow, c0 + 32u, lid, v1, inv, z);\n"
    "        }\n"
    "        if (chunks == 4u) {\n"
    "            bn_pack_q4_chunk(qrow, c0 + 64u, lid, v2, inv, z);\n"
    "            bn_pack_q4_chunk(qrow, c0 + 96u, lid, v3, inv, z);\n"
    "        }\n"
    "    }\n"
    "    if (p.has_zeros != 0u && lid == 0u) {\n"
    "        ulong widx = gi_base >> 3;\n"
    "        uint shift = uint(gi_base & 7ul) << 2;\n"
    "        uint wmask = (1u << (p.ng << 2)) - 1u;\n"
    "        uint clear_mask = ~(wmask << shift);\n"
    "        uint nv = (z_pack & wmask) << shift;\n"
    "        uint old = atomic_load_explicit(zp_buf + widx, memory_order_relaxed);\n"
    "        while (!atomic_compare_exchange_weak_explicit(\n"
    "                   zp_buf + widx, &old, (old & clear_mask) | nv,\n"
    "                   memory_order_relaxed, memory_order_relaxed)) {\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 8. Batched Attention Transpose + Optional SubLN + Absmax Quantization\n"
    "//    Skips transpose at zero cost whenever seq_q == 1 for any batch >= 1\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void bn_attn_transpose_quant_batched_1vec(\n"
    "    device const half *attn [[buffer(0)]],\n"
    "    device const half *sub_w [[buffer(1)]],\n"
    "    device char *q_out [[buffer(2)]],\n"
    "    device float *scales [[buffer(3)]],\n"
    "    constant bn_attn_tr_q_batched_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint M = p.batch * p.seq_q;\n"
    "    if (tgid >= M) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    device const vec<half, 8> *wr = (device const vec<half, 8> *)sub_w;\n"
    "    device vec<char, 8> *qr = (device vec<char, 8> *)(q_out + ulong(tgid) * p.dim);\n"
    "    float4 a = float4(0.0f), b = float4(0.0f);\n"
    "    bool active = tid < p.nvec;\n"
    "    if (active) {\n"
    "        if (p.seq_q == 1u) {\n"
    "            unpack_h8(((device const vec<half, 8> *)(attn + ulong(tgid) * p.dim))[tid], a, b);\n"
    "        } else {\n"
    "            uint d8 = p.d >> 3;\n"
    "            uint bi = tgid / p.seq_q;\n"
    "            uint qi = tgid - bi * p.seq_q;\n"
    "            uint h = uint(tid) / d8;\n"
    "            uint v8 = uint(tid) - h * d8;\n"
    "            ulong src_off = ((ulong(bi) * p.hq + h) * p.seq_q + qi) * p.d + (v8 << 3);\n"
    "            unpack_h8(*(device const vec<half, 8> *)(attn + src_off), a, b);\n"
    "        }\n"
    "    }\n"
    "    if (p.has_sub_norm != 0u) {\n"
    "        float sum_sq = active ? (dot(a, a) + dot(b, b)) : 0.0f;\n"
    "        float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "        float inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "        if (active) {\n"
    "            float4 wa, wb;\n"
    "            unpack_h8(wr[tid], wa, wb);\n"
    "            a = (a * inv) * wa;\n"
    "            b = (b * inv) * wb;\n"
    "        }\n"
    "    }\n"
    "    float lmax = active ? max_abs8(a, b) : 0.0f;\n"
    "    float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "    float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "    }\n"
    "    if (active) {\n"
    "        qr[tid] = quant8_f32(a, b, inv_s, p.qmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bn_attn_transpose_quant_batched_stream(\n"
    "    device const half *attn [[buffer(0)]],\n"
    "    device const half *sub_w [[buffer(1)]],\n"
    "    device char *q_out [[buffer(2)]],\n"
    "    device float *scales [[buffer(3)]],\n"
    "    constant bn_attn_tr_q_batched_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint M = p.batch * p.seq_q;\n"
    "    if (tgid >= M) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    uint d8 = p.d >> 3;\n"
    "    uint bi = (p.seq_q == 1u) ? tgid : (tgid / p.seq_q);\n"
    "    uint qi = (p.seq_q == 1u) ? 0u : (tgid - bi * p.seq_q);\n"
    "    device const vec<half, 8> *wr = (device const vec<half, 8> *)sub_w;\n"
    "    device vec<char, 8> *qr = (device vec<char, 8> *)(q_out + ulong(tgid) * p.dim);\n"
    "    device const vec<half, 8> *ar = (device const vec<half, 8> *)(attn + ulong(tgid) * p.dim);\n"
    "    float inv = 1.0f;\n"
    "    if (p.has_sub_norm != 0u) {\n"
    "        float sum_sq = 0.0f;\n"
    "        for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "            float4 a, b;\n"
    "            if (p.seq_q == 1u) {\n"
    "                unpack_h8(ar[i], a, b);\n"
    "            } else {\n"
    "                uint h = i / d8;\n"
    "                uint v8 = i - h * d8;\n"
    "                ulong src_off = ((ulong(bi) * p.hq + h) * p.seq_q + qi) * p.d + (v8 << 3);\n"
    "                unpack_h8(*(device const vec<half, 8> *)(attn + src_off), a, b);\n"
    "            }\n"
    "            sum_sq += dot(a, a) + dot(b, b);\n"
    "        }\n"
    "        float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, n_sg);\n"
    "        inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);\n"
    "    }\n"
    "    float lmax = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        if (p.seq_q == 1u) {\n"
    "            unpack_h8(ar[i], a, b);\n"
    "        } else {\n"
    "            uint h = i / d8;\n"
    "            uint v8 = i - h * d8;\n"
    "            ulong src_off = ((ulong(bi) * p.hq + h) * p.seq_q + qi) * p.d + (v8 << 3);\n"
    "            unpack_h8(*(device const vec<half, 8> *)(attn + src_off), a, b);\n"
    "        }\n"
    "        if (p.has_sub_norm != 0u) {\n"
    "            float4 wa, wb;\n"
    "            unpack_h8(wr[i], wa, wb);\n"
    "            a = (a * inv) * wa;\n"
    "            b = (b * inv) * wb;\n"
    "        }\n"
    "        lmax = max(lmax, max_abs8(a, b));\n"
    "    }\n"
    "    float amax = tg_reduce_max(lmax, sbuf, sg, lid, n_sg);\n"
    "    float inv_s = (amax > 0.0f) ? (p.qmax / amax) : 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        scales[tgid] = (amax > 0.0f) ? (amax / p.qmax) : 0.0f;\n"
    "    }\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        if (p.seq_q == 1u) {\n"
    "            unpack_h8(ar[i], a, b);\n"
    "        } else {\n"
    "            uint h = i / d8;\n"
    "            uint v8 = i - h * d8;\n"
    "            ulong src_off = ((ulong(bi) * p.hq + h) * p.seq_q + qi) * p.d + (v8 << 3);\n"
    "            unpack_h8(*(device const vec<half, 8> *)(attn + src_off), a, b);\n"
    "        }\n"
    "        if (p.has_sub_norm != 0u) {\n"
    "            float4 wa, wb;\n"
    "            unpack_h8(wr[i], wa, wb);\n"
    "            a = (a * inv) * wa;\n"
    "            b = (b * inv) * wb;\n"
    "        }\n"
    "        qr[i] = quant8_f32(a, b, inv_s, p.qmax);\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

static pthread_once_t bn_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t bn_pcores = 1u;

static void detect_bn_pcores(void)
{
    uint32_t c = 0u;
    size_t sz = sizeof c;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &c, &sz, NULL, 0) != 0 ||
        c == 0u) {
        c = 1u;
    }
    if (c > BM_SME_MAX_THREADS) {
        c = BM_SME_MAX_THREADS;
    }
    bn_pcores = c;
}

static uint32_t get_bn_pcores(void)
{
    pthread_once(&bn_pcores_once, detect_bn_pcores);
    return bn_pcores;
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

static int ptr_ranges_overlap(const void *a, size_t a_bytes, const void *b,
                              size_t b_bytes)
{
    if (a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    uintptr_t a0 = (uintptr_t)a;
    uintptr_t b0 = (uintptr_t)b;
    if (a0 < b0) {
        return a_bytes > (size_t)(b0 - a0);
    }
    return b_bytes > (size_t)(a0 - b0);
}

static int valid_mode(bm_transformer_mode mode)
{
    return mode == BM_TRANSFORMER_AUTO || mode == BM_TRANSFORMER_GPU ||
           mode == BM_TRANSFORMER_HETERO;
}

static int valid_act_mode(bm_bitnet_act_mode mode)
{
    return mode == BM_BITNET_A8 || mode == BM_BITNET_A4;
}

static inline uint32_t tg_align32(uint32_t nvec)
{
    uint32_t tg = ((nvec + 31u) / 32u) * 32u;
    if (tg < 32u) {
        tg = 32u;
    }
    if (tg > 1024u) {
        tg = 1024u;
    }
    return tg;
}

static int should_use_hetero(const bm_transformer_bitnet_desc *d,
                             uint32_t seq_q, uint32_t pos_offset)
{
    if (seq_q == 1u) {
        const uint64_t seq_kv = (uint64_t)pos_offset + 1ull;
        const uint64_t kv_bytes =
            2ull * (uint64_t)d->heads_kv * seq_kv * (uint64_t)d->head_dim * 2ull;
        const uint64_t n_qkv =
            (uint64_t)d->hidden_dim +
            2ull * (uint64_t)d->heads_kv * (uint64_t)d->head_dim;
        const uint64_t kw_h = (uint64_t)bm_bitnet_k_words(d->hidden_dim);
        const uint64_t kw_i = (uint64_t)bm_bitnet_k_words(d->intermediate_dim);
        const uint64_t w_bytes =
            ((n_qkv + (uint64_t)d->hidden_dim + 2ull * d->intermediate_dim) *
                 kw_h +
             (uint64_t)d->hidden_dim * kw_i) *
            8ull;
        if (d->act_mode == BM_BITNET_A4 &&
            kv_bytes <= BM_TR_BN_CPU_DECODE_MAX_KV_BYTES &&
            w_bytes <= BM_TR_BN_CPU_DECODE_MAX_W_BYTES) {
            return 1;
        }
        return 0;
    }
    if (d->act_mode == BM_BITNET_A4) {
        if (!bm_sme_bi32_present()) {
            return 0;
        }
        if (seq_q < BM_TR_BN_HETERO_MIN_SEQ_A4) {
            return 0;
        }
    } else {
        if (!bm_sme_i8_present()) {
            return 0;
        }
        if (seq_q < BM_TR_BN_HETERO_MIN_SEQ_A8) {
            return 0;
        }
    }
    double h = (double)d->hidden_dim;
    double inter = (double)d->intermediate_dim;
    double n_qkv = h + 2.0 * (double)d->heads_kv * (double)d->head_dim;
    double flops = 2.0 * (double)seq_q * (h * n_qkv + h * h + 3.0 * h * inter);
    double min_f = (d->act_mode == BM_BITNET_A4) ? BM_TR_BN_HETERO_MIN_FLOPS_A4
                                                 : BM_TR_BN_HETERO_MIN_FLOPS_A8;
    return flops >= min_f;
}

static bm_sdpa_desc make_sdpa_desc(const bm_transformer_bitnet_desc *d,
                                   uint32_t seq_q, uint32_t seq_kv)
{
    bm_sdpa_desc sd = {
        .batch = 1u,
        .heads_q = d->heads_q,
        .heads_kv = d->heads_kv,
        .seq_q = seq_q,
        .seq_kv = seq_kv,
        .head_dim = d->head_dim,
        .scale = 1.0f / sqrtf((float)d->head_dim),
        .causal = (seq_q > 1u) ? 1 : 0,
        .dtype = BM_SDPA_F16,
    };
    return sd;
}

// ---------------------------------------------------------------------------
// Descriptor validation and host ternary weight concatenation
// ---------------------------------------------------------------------------

bm_status bm_transformer_bitnet_desc_check(
    const bm_transformer_bitnet_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->heads_q == 0u || desc->heads_kv == 0u ||
        (desc->heads_q % desc->heads_kv) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->head_dim != 64u && desc->head_dim != 128u) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)desc->heads_q * (uint64_t)desc->head_dim !=
        (uint64_t)desc->hidden_dim) {
        return BM_ERR_ARG;
    }
    if (desc->hidden_dim == 0u || desc->intermediate_dim == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->max_seq_len == 0u || desc->max_seq_len > (uint32_t)INT32_MAX) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->eps) || desc->eps < 0.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->rope_theta) || desc->rope_theta <= 0.0f) {
        return BM_ERR_ARG;
    }
    if (desc->rope_layout != BM_ROPE_HALF_SPLIT &&
        desc->rope_layout != BM_ROPE_INTERLEAVED) {
        return BM_ERR_ARG;
    }
    if (!valid_act_mode(desc->act_mode)) {
        return BM_ERR_ARG;
    }
    if (desc->has_sub_norm != 0 && desc->has_sub_norm != 1) {
        return BM_ERR_ARG;
    }

    uint64_t kv_dim = (uint64_t)desc->heads_kv * (uint64_t)desc->head_dim;
    uint64_t n_qkv = (uint64_t)desc->hidden_dim + 2ull * kv_dim;
    uint64_t n_gu = 2ull * (uint64_t)desc->intermediate_dim;
    if (n_qkv > UINT32_MAX || n_gu > UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    size_t kv_bytes = 0u, rope_bytes = 0u, wb = 0u;
    if (mul_sz_ovf((size_t)desc->heads_kv, (size_t)desc->max_seq_len,
                   &kv_bytes) ||
        mul_sz_ovf(kv_bytes, (size_t)desc->head_dim, &kv_bytes) ||
        mul_sz_ovf(kv_bytes, 2u, &kv_bytes)) {
        return BM_ERR_RANGE;
    }
    if (mul_sz_ovf((size_t)desc->max_seq_len, (size_t)(desc->head_dim / 2u),
                   &rope_bytes) ||
        mul_sz_ovf(rope_bytes, sizeof(float), &rope_bytes)) {
        return BM_ERR_RANGE;
    }

    const size_t kw_h = bm_bitnet_k_words(desc->hidden_dim);
    const size_t kw_i = bm_bitnet_k_words(desc->intermediate_dim);
    if (kw_h == 0u || kw_i == 0u ||
        mul_sz_ovf((size_t)n_qkv, kw_h, &wb) || mul_sz_ovf(wb, 4u, &wb) ||
        mul_sz_ovf((size_t)n_gu, kw_h, &wb) || mul_sz_ovf(wb, 4u, &wb) ||
        mul_sz_ovf((size_t)desc->hidden_dim, kw_i, &wb) ||
        mul_sz_ovf(wb, 4u, &wb) ||
        mul_sz_ovf((size_t)desc->intermediate_dim, 2u, &wb)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_transformer_bitnet_concat_weights(
    uint32_t n_a, uint32_t n_b, uint32_t k, const uint32_t *pos_a,
    const uint32_t *neg_a, const int32_t *wsum_a, const uint32_t *pos_b,
    const uint32_t *neg_b, const int32_t *wsum_b, uint32_t *pos_out,
    uint32_t *neg_out, int32_t *wsum_out)
{
    if (n_a == 0u || n_b == 0u || k == 0u) {
        return BM_ERR_ARG;
    }
    if (pos_a == NULL || neg_a == NULL || pos_b == NULL || neg_b == NULL ||
        pos_out == NULL || neg_out == NULL) {
        return BM_ERR_ARG;
    }
    const int has_wsum =
        (wsum_a != NULL || wsum_b != NULL || wsum_out != NULL);
    if (has_wsum && (wsum_a == NULL || wsum_b == NULL || wsum_out == NULL)) {
        return BM_ERR_ARG;
    }
    const uint64_t n_tot64 = (uint64_t)n_a + (uint64_t)n_b;
    if (n_tot64 > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    const size_t n_tot = (size_t)n_tot64;
    const size_t kw = bm_bitnet_k_words(k);
    size_t wb_tot = 0u, sb_tot = 0u;
    if (kw == 0u || mul_sz_ovf(n_tot, kw, &wb_tot) ||
        mul_sz_ovf(wb_tot, sizeof(uint32_t), &wb_tot) ||
        mul_sz_ovf(n_tot, sizeof(int32_t), &sb_tot)) {
        return BM_ERR_RANGE;
    }
    const size_t wb_a = (size_t)n_a * kw * sizeof(uint32_t);
    const size_t wb_b = (size_t)n_b * kw * sizeof(uint32_t);

    if (ptr_ranges_overlap(pos_out, wb_tot, neg_out, wb_tot) ||
        ptr_ranges_overlap(pos_out, wb_tot, pos_a, wb_a) ||
        ptr_ranges_overlap(pos_out, wb_tot, pos_b, wb_b) ||
        ptr_ranges_overlap(pos_out, wb_tot, neg_a, wb_a) ||
        ptr_ranges_overlap(pos_out, wb_tot, neg_b, wb_b) ||
        ptr_ranges_overlap(neg_out, wb_tot, pos_a, wb_a) ||
        ptr_ranges_overlap(neg_out, wb_tot, pos_b, wb_b) ||
        ptr_ranges_overlap(neg_out, wb_tot, neg_a, wb_a) ||
        ptr_ranges_overlap(neg_out, wb_tot, neg_b, wb_b)) {
        return BM_ERR_ARG;
    }
    if (has_wsum) {
        const size_t sb_a = (size_t)n_a * sizeof(int32_t);
        const size_t sb_b = (size_t)n_b * sizeof(int32_t);
        if (ptr_ranges_overlap(wsum_out, sb_tot, wsum_a, sb_a) ||
            ptr_ranges_overlap(wsum_out, sb_tot, wsum_b, sb_b) ||
            ptr_ranges_overlap(wsum_out, sb_tot, pos_out, wb_tot) ||
            ptr_ranges_overlap(wsum_out, sb_tot, neg_out, wb_tot)) {
            return BM_ERR_ARG;
        }
    }

    memcpy(pos_out, pos_a, wb_a);
    memcpy(pos_out + (size_t)n_a * kw, pos_b, wb_b);
    memcpy(neg_out, neg_a, wb_a);
    memcpy(neg_out + (size_t)n_a * kw, neg_b, wb_b);

    const uint32_t rem = k & 31u;
    if (rem != 0u) {
        const uint32_t mask = (1u << rem) - 1u;
        for (size_t r = 0u; r < n_tot; r++) {
            pos_out[r * kw + (kw - 1u)] &= mask;
            neg_out[r * kw + (kw - 1u)] &= mask;
        }
    }
    if (has_wsum) {
        memcpy(wsum_out, wsum_a, (size_t)n_a * sizeof(int32_t));
        memcpy(wsum_out + n_a, wsum_b, (size_t)n_b * sizeof(int32_t));
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal resource management (caller holds layer->lock)
// ---------------------------------------------------------------------------

static void free_hetero_engines(bm_transformer_bitnet *layer)
{
    bm_bitnet_hetero_free(layer->h_qkv);
    bm_bitnet_hetero_free(layer->h_o);
    bm_bitnet_hetero_free(layer->h_gu);
    bm_bitnet_hetero_free(layer->h_dn);
    layer->h_qkv = NULL;
    layer->h_o = NULL;
    layer->h_gu = NULL;
    layer->h_dn = NULL;
    layer->hetero_prepared_seq = 0u;
}

static bm_status ensure_rope_tables(bm_transformer_bitnet *layer,
                                    uint32_t need_len, char *message,
                                    size_t message_size)
{
    if (need_len <= layer->rope_filled) {
        return BM_OK;
    }
    const uint32_t hd = layer->desc.head_dim / 2u;
    if (need_len > layer->rope_cap) {
        uint32_t new_cap = layer->rope_cap > 0u ? layer->rope_cap : 256u;
        while (new_cap < need_len) {
            if (new_cap > layer->desc.max_seq_len / 2u) {
                new_cap = layer->desc.max_seq_len;
                break;
            }
            new_cap *= 2u;
        }
        if (new_cap > layer->desc.max_seq_len) {
            new_cap = layer->desc.max_seq_len;
        }
        if (new_cap < need_len) {
            new_cap = need_len;
        }
        const size_t bytes = (size_t)new_cap * (size_t)hd * sizeof(float);
        id<MTLBuffer> new_cos =
            [layer->device newBufferWithLength:bytes
                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> new_sin =
            [layer->device newBufferWithLength:bytes
                                       options:MTLResourceStorageModeShared];
        if (new_cos == nil || new_sin == nil) {
            set_msg(message, message_size, "cannot allocate RoPE tables");
            return BM_ERR_MEMORY;
        }
        if (layer->rope_filled > 0u) {
            size_t copy_b =
                (size_t)layer->rope_filled * (size_t)hd * sizeof(float);
            memcpy(new_cos.contents, layer->cos_tbl.contents, copy_b);
            memcpy(new_sin.contents, layer->sin_tbl.contents, copy_b);
        }
        layer->cos_tbl = new_cos;
        layer->sin_tbl = new_sin;
        layer->rope_cap = new_cap;
    }
    float *cf = (float *)layer->cos_tbl.contents;
    float *sf = (float *)layer->sin_tbl.contents;
    for (uint32_t p = layer->rope_filled; p < need_len; p++) {
        const size_t row = (size_t)p * (size_t)hd;
        for (uint32_t j = 0u; j < hd; j++) {
            double ang = (double)p * layer->inv_freq[j];
            cf[row + j] = (float)cos(ang);
            sf[row + j] = (float)sin(ang);
        }
    }
    layer->rope_filled = need_len;
    return BM_OK;
}

static bm_status ensure_cpu_scratch(bm_transformer_bitnet *layer, char *message,
                                    size_t message_size)
{
    const uint32_t th = get_bn_pcores();
    const uint32_t max_dim = layer->desc.intermediate_dim > layer->desc.hidden_dim
                                 ? layer->desc.intermediate_dim
                                 : layer->desc.hidden_dim;
    const size_t stride = ((size_t)max_dim + 31u) & ~(size_t)31u;
    if (layer->cpu_row_tmp == NULL || layer->cpu_row_stride < stride ||
        layer->cpu_row_threads < th) {
        size_t bytes = 0u;
        if (mul_sz_ovf((size_t)th, stride, &bytes) ||
            mul_sz_ovf(bytes, sizeof(float), &bytes)) {
            set_msg(message, message_size, "CPU scratch overflow");
            return BM_ERR_RANGE;
        }
        void *ptr = NULL;
        if (posix_memalign(&ptr, 128u, bytes) != 0 || ptr == NULL) {
            set_msg(message, message_size, "cannot allocate CPU row scratch");
            return BM_ERR_MEMORY;
        }
        free(layer->cpu_row_tmp);
        layer->cpu_row_tmp = (float *)ptr;
        layer->cpu_row_stride = stride;
        layer->cpu_row_threads = th;
    }
    // Split-KV partial softmax buffer for M <= 8 CPU NEON decode SDPA:
    // [heads_q * BM_TR_BN_SDPA_MAX_SPLITS * (2 + head_dim)] floats.
    const size_t sdpa_floats =
        (size_t)layer->desc.heads_q * BM_TR_BN_SDPA_MAX_SPLITS *
        (size_t)(2u + layer->desc.head_dim);
    if (layer->cpu_sdpa_tmp == NULL || layer->cpu_sdpa_cap < sdpa_floats) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, 128u, sdpa_floats * sizeof(float)) != 0 ||
            ptr == NULL) {
            set_msg(message, message_size, "cannot allocate CPU SDPA scratch");
            return BM_ERR_MEMORY;
        }
        free(layer->cpu_sdpa_tmp);
        layer->cpu_sdpa_tmp = (float *)ptr;
        layer->cpu_sdpa_cap = sdpa_floats;
    }
    return BM_OK;
}

static bm_status ensure_scratch(bm_transformer_bitnet *layer, uint32_t seq_q,
                                char *message, size_t message_size)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    if (seq_q > layer->scratch_seq_q) {
        const uint32_t big_cols =
            layer->n_gate_up > layer->n_qkv ? layer->n_gate_up : layer->n_qkv;
        const uint32_t q_cols =
            d->intermediate_dim > d->hidden_dim ? d->intermediate_dim
                                                : d->hidden_dim;
        size_t big_f32_b = 0u, q_i8_b = 0u, sc_b = 0u, f32_h_b = 0u,
               f16_h_b = 0u;
        if (mul_sz_ovf((size_t)seq_q, (size_t)big_cols, &big_f32_b) ||
            mul_sz_ovf(big_f32_b, sizeof(float), &big_f32_b) ||
            mul_sz_ovf((size_t)seq_q, (size_t)q_cols, &q_i8_b) ||
            mul_sz_ovf((size_t)seq_q, sizeof(float), &sc_b) ||
            mul_sz_ovf((size_t)seq_q, (size_t)d->hidden_dim, &f32_h_b) ||
            mul_sz_ovf(f32_h_b, sizeof(float), &f32_h_b) ||
            mul_sz_ovf((size_t)seq_q, (size_t)d->hidden_dim, &f16_h_b) ||
            mul_sz_ovf(f16_h_b, 2u, &f16_h_b)) {
            set_msg(message, message_size, "scratch byte overflow");
            return BM_ERR_RANGE;
        }
        id<MTLBuffer> bf =
            [layer->device newBufferWithLength:big_f32_b
                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> qi =
            [layer->device newBufferWithLength:q_i8_b
                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb =
            [layer->device newBufferWithLength:sc_b > 16u ? sc_b : 16u
                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> fh =
            [layer->device newBufferWithLength:f32_h_b
                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> h0 =
            [layer->device newBufferWithLength:f16_h_b
                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> h1 =
            [layer->device newBufferWithLength:f16_h_b
                                       options:MTLResourceStorageModeShared];
        if (!bf || !qi || !sb || !fh || !h0 || !h1) {
            set_msg(message, message_size, "cannot allocate scratch buffers");
            return BM_ERR_MEMORY;
        }
        layer->sc_big_f32 = bf;
        layer->sc_q_i8 = qi;
        layer->sc_scales = sb;
        layer->sc_f32_h = fh;
        layer->sc_f16_0 = h0;
        layer->sc_f16_1 = h1;
        layer->scratch_seq_q = seq_q;
    }
    return BM_OK;
}

static bm_status ensure_hetero_engines(bm_transformer_bitnet *layer,
                                       uint32_t seq_q, char *message,
                                       size_t message_size)
{
    bm_status st = ensure_cpu_scratch(layer, message, message_size);
    if (st != BM_OK) {
        return st;
    }
    if (layer->h_qkv == NULL) {
        void *dev = (__bridge void *)layer->device;
        void *q = (__bridge void *)layer->queue;
        st = bm_bitnet_hetero_create(dev, q, &layer->h_qkv, message,
                                     message_size);
        if (st == BM_OK) {
            st = bm_bitnet_hetero_create(dev, q, &layer->h_o, message,
                                         message_size);
        }
        if (st == BM_OK) {
            st = bm_bitnet_hetero_create(dev, q, &layer->h_gu, message,
                                         message_size);
        }
        if (st == BM_OK) {
            st = bm_bitnet_hetero_create(dev, q, &layer->h_dn, message,
                                         message_size);
        }
        if (st != BM_OK) {
            free_hetero_engines(layer);
            return st;
        }
    }
    if (layer->hetero_prepared_seq != seq_q) {
        const bm_transformer_bitnet_desc *d = &layer->desc;
        st = bm_bitnet_hetero_prepare(layer->h_qkv, seq_q, layer->n_qkv,
                                      d->hidden_dim, d->act_mode, 1, message,
                                      message_size);
        if (st == BM_OK) {
            st = bm_bitnet_hetero_prepare(layer->h_o, seq_q, d->hidden_dim,
                                          d->hidden_dim, d->act_mode, 1,
                                          message, message_size);
        }
        if (st == BM_OK) {
            st = bm_bitnet_hetero_prepare(layer->h_gu, seq_q, layer->n_gate_up,
                                          d->hidden_dim, d->act_mode, 1,
                                          message, message_size);
        }
        if (st == BM_OK) {
            st = bm_bitnet_hetero_prepare(layer->h_dn, seq_q, d->hidden_dim,
                                          d->intermediate_dim, d->act_mode, 1,
                                          message, message_size);
        }
        if (st != BM_OK) {
            return st;
        }
        layer->hetero_prepared_seq = seq_q;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Lifecycle: create / free / prepare
// ---------------------------------------------------------------------------

bm_status bm_transformer_bitnet_create(void *device, void *queue,
                                       const bm_transformer_bitnet_desc *desc,
                                       bm_transformer_bitnet **out,
                                       char *message, size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_status st = bm_transformer_bitnet_desc_check(desc);
    if (st != BM_OK) {
        set_msg(message, message_size,
                "invalid BitNet transformer layer descriptor");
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
        id<MTLBuffer> dummy =
            [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
        if (ev == nil || dummy == nil) {
            set_msg(message, message_size,
                    "cannot create shared event or dummy buffer");
            return BM_ERR_METAL;
        }
        memset(dummy.contents, 0, 16u);

        bm_transformer_bitnet *layer = calloc(1, sizeof *layer);
        if (layer == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&layer->lock, NULL);
        layer->desc = *desc;
        layer->n_qkv = desc->hidden_dim + 2u * desc->heads_kv * desc->head_dim;
        layer->n_gate_up = 2u * desc->intermediate_dim;
        layer->qmax = (desc->act_mode == BM_BITNET_A4) ? 7.0f : 127.0f;
        layer->device = dev;
        layer->queue = q;
        layer->event = ev;
        layer->dummy_w = dummy;

        const uint32_t hd = desc->head_dim / 2u;
        layer->inv_freq = malloc((size_t)hd * sizeof(double));
        if (layer->inv_freq == NULL) {
            bm_transformer_bitnet_free(layer);
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        for (uint32_t j = 0u; j < hd; j++) {
            layer->inv_freq[j] =
                pow((double)desc->rope_theta,
                    -2.0 * (double)j / (double)desc->head_dim);
        }

        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev
            newLibraryWithSource:[NSString
                                     stringWithUTF8String:bitnet_transformer_msl]
                         options:opts
                           error:&err];
        if (lib == nil) {
            set_msg(message, message_size,
                    err ? err.localizedDescription.UTF8String
                        : "failed to compile BitNet transformer kernels");
            bm_transformer_bitnet_free(layer);
            return BM_ERR_METAL;
        }
        struct {
            NSString *name;
            id<MTLComputePipelineState> __strong *slot;
        } targets[16] = {
            {@"tr_bn_rmsnorm_quant_1vec", &layer->p_rmsnorm_q_1vec},
            {@"tr_bn_rmsnorm_quant_stream", &layer->p_rmsnorm_q_stream},
            {@"tr_bn_qkv_rope_kv", &layer->p_qkv_rope},
            {@"bn_qkv_rope_paged_native", &layer->p_qkv_rope_paged_native},
            {@"bn_qkv_rope_paged_i8", &layer->p_qkv_rope_paged_i8},
            {@"bn_qkv_rope_paged_q4", &layer->p_qkv_rope_paged_q4},
            {@"tr_bn_attn_transpose_quant_1vec", &layer->p_attn_tr_q_1vec},
            {@"tr_bn_attn_transpose_quant_stream", &layer->p_attn_tr_q_stream},
            {@"bn_attn_transpose_quant_batched_1vec",
             &layer->p_attn_tr_q_batched_1vec},
            {@"bn_attn_transpose_quant_batched_stream",
             &layer->p_attn_tr_q_batched_stream},
            {@"tr_bn_res_rmsnorm_quant_1vec", &layer->p_res_rmsnorm_q_1vec},
            {@"tr_bn_res_rmsnorm_quant_stream", &layer->p_res_rmsnorm_q_stream},
            {@"tr_bn_swiglu_quant_1vec", &layer->p_swiglu_q_1vec},
            {@"tr_bn_swiglu_quant_2vec", &layer->p_swiglu_q_2vec},
            {@"tr_bn_swiglu_quant_stream", &layer->p_swiglu_q_stream},
            {@"tr_bn_res_add_f32_to_f16", &layer->p_res_add_f32_f16},
        };
        for (int i = 0; i < 16; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:targets[i].name];
            if (fn == nil) {
                set_msg(message, message_size,
                        "missing BitNet transformer kernel function");
                bm_transformer_bitnet_free(layer);
                return BM_ERR_METAL;
            }
            *targets[i].slot = [dev newComputePipelineStateWithFunction:fn
                                                                  error:&err];
            if (*targets[i].slot == nil) {
                set_msg(message, message_size,
                        err ? err.localizedDescription.UTF8String
                            : "failed to create BitNet transformer pipeline");
                bm_transformer_bitnet_free(layer);
                return BM_ERR_METAL;
            }
        }

        st = bm_gpu_bitnet_create((__bridge void *)dev, (__bridge void *)q,
                                  &layer->gpu_bitnet, message, message_size);
        if (st == BM_OK) {
            const uint32_t max_k = desc->intermediate_dim > desc->hidden_dim
                                       ? desc->intermediate_dim
                                       : desc->hidden_dim;
            st = bm_gpu_bitnet_prepare(layer->gpu_bitnet, 1u, layer->n_qkv,
                                       desc->hidden_dim, 1, message,
                                       message_size);
            if (st == BM_OK && max_k != desc->hidden_dim) {
                st = bm_gpu_bitnet_prepare(layer->gpu_bitnet, 1u,
                                           desc->hidden_dim, max_k, 1, message,
                                           message_size);
            }
        }
        if (st == BM_OK) {
            st = bm_sdpa_create((__bridge void *)dev, (__bridge void *)q,
                                &layer->sdpa);
            if (st != BM_OK) {
                set_msg(message, message_size, "failed to create SDPA engine");
            }
        }
        if (st != BM_OK) {
            bm_transformer_bitnet_free(layer);
            return st;
        }
        *out = layer;
    }
    return BM_OK;
}

void bm_transformer_bitnet_free(bm_transformer_bitnet *layer)
{
    if (layer == NULL) {
        return;
    }
    free_hetero_engines(layer);
    bm_gpu_bitnet_free(layer->gpu_bitnet);
    bm_sdpa_free(layer->sdpa);
    free(layer->inv_freq);
    free(layer->cpu_row_tmp);
    free(layer->cpu_sdpa_tmp);

    layer->p_rmsnorm_q_1vec = nil;
    layer->p_rmsnorm_q_stream = nil;
    layer->p_qkv_rope = nil;
    layer->p_qkv_rope_paged_native = nil;
    layer->p_qkv_rope_paged_i8 = nil;
    layer->p_qkv_rope_paged_q4 = nil;
    layer->p_attn_tr_q_1vec = nil;
    layer->p_attn_tr_q_stream = nil;
    layer->p_attn_tr_q_batched_1vec = nil;
    layer->p_attn_tr_q_batched_stream = nil;
    layer->p_res_rmsnorm_q_1vec = nil;
    layer->p_res_rmsnorm_q_stream = nil;
    layer->p_swiglu_q_1vec = nil;
    layer->p_swiglu_q_2vec = nil;
    layer->p_swiglu_q_stream = nil;
    layer->p_res_add_f32_f16 = nil;

    layer->cos_tbl = nil;
    layer->sin_tbl = nil;
    layer->sc_big_f32 = nil;
    layer->sc_q_i8 = nil;
    layer->sc_scales = nil;
    layer->sc_f32_h = nil;
    layer->sc_f16_0 = nil;
    layer->sc_f16_1 = nil;
    layer->dummy_w = nil;
    layer->event = nil;
    layer->queue = nil;
    layer->device = nil;
    pthread_mutex_destroy(&layer->lock);
    free(layer);
}

bm_status bm_transformer_bitnet_prepare(bm_transformer_bitnet *layer,
                                        uint32_t seq_q, uint32_t pos_offset,
                                        bm_transformer_mode mode, char *message,
                                        size_t message_size)
{
    if (layer == NULL || !valid_mode(mode)) {
        return BM_ERR_ARG;
    }
    const uint64_t seq_kv64 = (uint64_t)pos_offset + (uint64_t)seq_q;
    if (seq_kv64 > (uint64_t)layer->desc.max_seq_len) {
        set_msg(message, message_size, "pos_offset + seq_q exceeds max_seq_len");
        return BM_ERR_RANGE;
    }
    if (seq_q == 0u) {
        return BM_OK;
    }
    const uint32_t seq_kv = (uint32_t)seq_kv64;

    pthread_mutex_lock(&layer->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        st = ensure_rope_tables(layer, seq_kv, message, message_size);
        if (st == BM_OK) {
            st = ensure_scratch(layer, seq_q, message, message_size);
        }
        if (st == BM_OK) {
            bm_sdpa_desc sd = make_sdpa_desc(&layer->desc, seq_q, seq_kv);
            st = bm_sdpa_prepare(layer->sdpa, &sd);
            if (st != BM_OK) {
                set_msg(message, message_size, "bm_sdpa_prepare failed");
            }
        }
        if (st == BM_OK &&
            (mode == BM_TRANSFORMER_HETERO ||
             (mode == BM_TRANSFORMER_AUTO &&
              (should_use_hetero(&layer->desc, seq_q, pos_offset) ||
               seq_q <= BM_TR_BN_CPU_DECODE_MAX_SEQ)))) {
            if (seq_q == 1u) {
                st = ensure_cpu_scratch(layer, message, message_size);
            } else {
                st = ensure_hetero_engines(layer, seq_q, message, message_size);
            }
        }
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}

// ---------------------------------------------------------------------------
// Strict Operand Validation
// ---------------------------------------------------------------------------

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

static bm_status validate_weights(const bm_transformer_bitnet *layer,
                                  const bm_transformer_bitnet_weights *w,
                                  int require_shared)
{
    if (layer == NULL || w == NULL) {
        return BM_ERR_ARG;
    }
    const bm_transformer_bitnet_desc *d = &layer->desc;
    if (!isfinite(w->qkv_scale) || !isfinite(w->o_scale) ||
        !isfinite(w->gate_up_scale) || !isfinite(w->down_scale)) {
        return BM_ERR_ARG;
    }
    if (((uintptr_t)w->qkv_wsum & 3u) != 0u ||
        ((uintptr_t)w->o_wsum & 3u) != 0u ||
        ((uintptr_t)w->gate_up_wsum & 3u) != 0u ||
        ((uintptr_t)w->down_wsum & 3u) != 0u) {
        return BM_ERR_ARG;
    }

    const size_t nw_b = (size_t)d->hidden_dim * 2u;
    const size_t kw_h = bm_bitnet_k_words(d->hidden_dim);
    const size_t kw_i = bm_bitnet_k_words(d->intermediate_dim);
    const size_t qkv_wb = (size_t)layer->n_qkv * kw_h * sizeof(uint32_t);
    const size_t o_wb = (size_t)d->hidden_dim * kw_h * sizeof(uint32_t);
    const size_t gu_wb = (size_t)layer->n_gate_up * kw_h * sizeof(uint32_t);
    const size_t dn_wb = (size_t)d->hidden_dim * kw_i * sizeof(uint32_t);

    if (!buf_ok(w->norm_attn_w, nw_b, require_shared) ||
        !buf_ok(w->norm_ffn_w, nw_b, require_shared) ||
        !buf_ok(w->qkv_pos, qkv_wb, require_shared) ||
        !buf_ok(w->qkv_neg, qkv_wb, require_shared) ||
        !buf_ok(w->o_pos, o_wb, require_shared) ||
        !buf_ok(w->o_neg, o_wb, require_shared) ||
        !buf_ok(w->gate_up_pos, gu_wb, require_shared) ||
        !buf_ok(w->gate_up_neg, gu_wb, require_shared) ||
        !buf_ok(w->down_pos, dn_wb, require_shared) ||
        !buf_ok(w->down_neg, dn_wb, require_shared)) {
        return BM_ERR_ARG;
    }

    if (d->has_sub_norm) {
        const size_t ffn_sub_b = (size_t)d->intermediate_dim * 2u;
        if (!buf_ok(w->attn_sub_norm_w, nw_b, require_shared) ||
            !buf_ok(w->ffn_sub_norm_w, ffn_sub_b, require_shared)) {
            return BM_ERR_ARG;
        }
    } else {
        if (w->attn_sub_norm_w != NULL || w->ffn_sub_norm_w != NULL) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

static bm_status validate_operands(const bm_transformer_bitnet *layer,
                                   const bm_transformer_bitnet_weights *w,
                                   void *x_buf, void *k_cache_buf,
                                   void *v_cache_buf, void *out_buf,
                                   uint32_t seq_q, uint32_t pos_offset,
                                   int require_shared)
{
    if (layer == NULL || w == NULL) {
        return BM_ERR_ARG;
    }
    const bm_transformer_bitnet_desc *d = &layer->desc;
    if ((uint64_t)pos_offset + (uint64_t)seq_q > (uint64_t)d->max_seq_len) {
        return BM_ERR_RANGE;
    }

    const size_t kv_b =
        (size_t)d->heads_kv * (size_t)d->max_seq_len * (size_t)d->head_dim * 2u;
    if (!buf_ok(k_cache_buf, kv_b, require_shared) ||
        !buf_ok(v_cache_buf, kv_b, require_shared)) {
        return BM_ERR_ARG;
    }
    bm_status wst = validate_weights(layer, w, require_shared);
    if (wst != BM_OK) {
        return wst;
    }

    if (seq_q == 0u) {
        if (x_buf != NULL && !buf_ok(x_buf, 0u, require_shared)) {
            return BM_ERR_ARG;
        }
        if (out_buf != NULL && !buf_ok(out_buf, 0u, require_shared)) {
            return BM_ERR_ARG;
        }
        return BM_OK;
    }

    if ((uint64_t)(d->heads_q + 2u * d->heads_kv) * seq_q * (d->head_dim >> 3) >
            UINT32_MAX ||
        (((uint64_t)seq_q * d->hidden_dim) >> 3) > UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    size_t x_b = 0u;
    if (mul_sz_ovf((size_t)seq_q, (size_t)d->hidden_dim, &x_b) ||
        mul_sz_ovf(x_b, 2u, &x_b)) {
        return BM_ERR_RANGE;
    }
    if (!buf_ok(x_buf, x_b, require_shared) ||
        !buf_ok(out_buf, x_b, require_shared)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Metal GPU Stage Encoders
// ---------------------------------------------------------------------------

static void encode_rmsnorm_quant(const bm_transformer_bitnet *layer,
                                 id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> x, id<MTLBuffer> w,
                                 uint32_t seq_q)
{
    const uint32_t dim = layer->desc.hidden_dim;
    const uint32_t nvec = dim >> 3;
    bn_norm_q_params p = {
        .rows = seq_q,
        .dim = dim,
        .nvec = nvec,
        .eps = layer->desc.eps,
        .qmax = layer->qmax,
        .has_sub_norm = 0u,
    };
    const int use_1vec = (nvec <= 1024u);
    const uint32_t tg = use_1vec ? tg_align32(nvec) : 512u;
    [enc setComputePipelineState:use_1vec ? layer->p_rmsnorm_q_1vec
                                          : layer->p_rmsnorm_q_stream];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:0 atIndex:1];
    [enc setBuffer:layer->sc_q_i8 offset:0 atIndex:2];
    [enc setBuffer:layer->sc_scales offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(seq_q, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_qkv_rope_and_kv(const bm_transformer_bitnet *layer,
                                   id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> k_cache, id<MTLBuffer> v_cache,
                                   uint32_t seq_q, uint32_t pos_offset)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    bn_qkv_rope_params qp = {
        .seq_q = seq_q,
        .pos_offset = pos_offset,
        .max_seq_len = d->max_seq_len,
        .hq = d->heads_q,
        .hkv = d->heads_kv,
        .d = d->head_dim,
        .n_qkv = layer->n_qkv,
        .interleaved = (d->rope_layout == BM_ROPE_INTERLEAVED) ? 1u : 0u,
    };
    const uint64_t qtot = (uint64_t)(d->heads_q + 2u * d->heads_kv) * seq_q *
                          (d->head_dim >> 3);
    const uint32_t qtg = qtot < 256u ? 64u : 256u;
    [enc setComputePipelineState:layer->p_qkv_rope];
    [enc setBuffer:layer->sc_big_f32 offset:0 atIndex:0];
    [enc setBuffer:layer->sc_f16_0 offset:0 atIndex:1];
    [enc setBuffer:k_cache offset:0 atIndex:2];
    [enc setBuffer:v_cache offset:0 atIndex:3];
    [enc setBuffer:layer->cos_tbl offset:0 atIndex:4];
    [enc setBuffer:layer->sin_tbl offset:0 atIndex:5];
    [enc setBytes:&qp length:sizeof qp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((qtot + qtg - 1u) / qtg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(qtg, 1u, 1u)];
}

static void encode_attn_transpose_quant(const bm_transformer_bitnet *layer,
                                        id<MTLComputeCommandEncoder> enc,
                                        id<MTLBuffer> sub_w, uint32_t seq_q)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    const uint32_t nvec = d->hidden_dim >> 3;
    bn_attn_tr_q_params p = {
        .seq_q = seq_q,
        .hq = d->heads_q,
        .d = d->head_dim,
        .dim = d->hidden_dim,
        .nvec = nvec,
        .eps = d->eps,
        .qmax = layer->qmax,
        .has_sub_norm = (uint32_t)d->has_sub_norm,
    };
    const int use_1vec = (nvec <= 1024u);
    const uint32_t tg = use_1vec ? tg_align32(nvec) : 512u;
    [enc setComputePipelineState:use_1vec ? layer->p_attn_tr_q_1vec
                                          : layer->p_attn_tr_q_stream];
    [enc setBuffer:layer->sc_f16_1 offset:0 atIndex:0];
    [enc setBuffer:(d->has_sub_norm && sub_w != nil) ? sub_w : layer->dummy_w
            offset:0
           atIndex:1];
    [enc setBuffer:layer->sc_q_i8 offset:0 atIndex:2];
    [enc setBuffer:layer->sc_scales offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(seq_q, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_res_rmsnorm_quant(const bm_transformer_bitnet *layer,
                                     id<MTLComputeCommandEncoder> enc,
                                     id<MTLBuffer> x, id<MTLBuffer> norm_ffn_w,
                                     uint32_t seq_q)
{
    const uint32_t dim = layer->desc.hidden_dim;
    const uint32_t nvec = dim >> 3;
    bn_norm_q_params p = {
        .rows = seq_q,
        .dim = dim,
        .nvec = nvec,
        .eps = layer->desc.eps,
        .qmax = layer->qmax,
        .has_sub_norm = 0u,
    };
    const int use_1vec = (nvec <= 1024u);
    const uint32_t tg = use_1vec ? tg_align32(nvec) : 512u;
    [enc setComputePipelineState:use_1vec ? layer->p_res_rmsnorm_q_1vec
                                          : layer->p_res_rmsnorm_q_stream];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:layer->sc_f32_h offset:0 atIndex:1];
    [enc setBuffer:norm_ffn_w offset:0 atIndex:2];
    [enc setBuffer:layer->sc_f16_0 offset:0 atIndex:3];
    [enc setBuffer:layer->sc_q_i8 offset:0 atIndex:4];
    [enc setBuffer:layer->sc_scales offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(seq_q, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_swiglu_quant(const bm_transformer_bitnet *layer,
                                id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> sub_w, uint32_t seq_q)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    const uint32_t dim = d->intermediate_dim;
    const uint32_t nvec = dim >> 3;
    bn_norm_q_params p = {
        .rows = seq_q,
        .dim = dim,
        .nvec = nvec,
        .eps = d->eps,
        .qmax = layer->qmax,
        .has_sub_norm = (uint32_t)d->has_sub_norm,
    };
    id<MTLComputePipelineState> pso = layer->p_swiglu_q_stream;
    uint32_t tg = 512u;
    if ((dim & 7u) == 0u) {
        if (nvec <= 1024u) {
            pso = layer->p_swiglu_q_1vec;
            tg = tg_align32(nvec);
        } else if (nvec <= 2048u) {
            pso = layer->p_swiglu_q_2vec;
            tg = tg_align32((nvec + 1u) >> 1);
        }
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:layer->sc_big_f32 offset:0 atIndex:0];
    [enc setBuffer:(d->has_sub_norm && sub_w != nil) ? sub_w : layer->dummy_w
            offset:0
           atIndex:1];
    [enc setBuffer:layer->sc_q_i8 offset:0 atIndex:2];
    [enc setBuffer:layer->sc_scales offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(seq_q, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_res_add_f32_to_f16(const bm_transformer_bitnet *layer,
                                      id<MTLComputeCommandEncoder> enc,
                                      id<MTLBuffer> out_buf, uint32_t seq_q)
{
    const uint64_t nvec = ((uint64_t)seq_q * layer->desc.hidden_dim) >> 3;
    const uint32_t tg = nvec < 256u ? 64u : 256u;
    [enc setComputePipelineState:layer->p_res_add_f32_f16];
    [enc setBuffer:layer->sc_f16_0 offset:0 atIndex:0];
    [enc setBuffer:layer->sc_f32_h offset:0 atIndex:1];
    [enc setBuffer:out_buf offset:0 atIndex:2];
    [enc setBytes:&nvec length:sizeof nvec atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nvec + tg - 1u) / tg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static bm_status encode_gpu_locked(bm_transformer_bitnet *layer,
                                   void *command_buffer,
                                   const bm_transformer_bitnet_weights *weights,
                                   void *x_buf, void *k_cache_buf,
                                   void *v_cache_buf, void *out_buf,
                                   uint32_t seq_q, uint32_t pos_offset)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    const uint32_t seq_kv = pos_offset + seq_q;

    @autoreleasepool {
        bm_status st = ensure_rope_tables(layer, seq_kv, NULL, 0u);
        if (st == BM_OK) {
            st = ensure_scratch(layer, seq_q, NULL, 0u);
        }
        if (st != BM_OK) {
            return st;
        }

        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> k_cache = (__bridge id<MTLBuffer>)k_cache_buf;
        id<MTLBuffer> v_cache = (__bridge id<MTLBuffer>)v_cache_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

        // 1. Fused Input RMSNorm + Absmax Quantization
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_rmsnorm_quant(layer, enc, xb,
                             (__bridge id<MTLBuffer>)weights->norm_attn_w,
                             seq_q);
        [enc endEncoding];

        // 2. Fused QKV BitNet projection -> sc_big_f32 [seq_q, n_qkv]
        st = bm_gpu_bitnet_encode(
            layer->gpu_bitnet, command_buffer, seq_q, layer->n_qkv,
            d->hidden_dim, (__bridge void *)layer->sc_q_i8, 0u,
            weights->qkv_pos, 0u, weights->qkv_neg, 0u,
            (__bridge void *)layer->sc_scales, 0u, weights->qkv_scale,
            (__bridge void *)layer->sc_big_f32, 0u, 1);
        if (st != BM_OK) {
            return st;
        }

        // 3. Fused QKV split + RoPE + KV-cache append
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_qkv_rope_and_kv(layer, enc, k_cache, v_cache, seq_q, pos_offset);
        [enc endEncoding];

        // 4. Causal GQA FlashAttention / Split-KV FlashDecoding (zero-copy
        // strided over [heads_kv, max_seq_len, head_dim])
        bm_sdpa_desc sd = make_sdpa_desc(d, seq_q, seq_kv);
        st = bm_sdpa_encode_strided(
            layer->sdpa, command_buffer, &sd, d->max_seq_len,
            (__bridge void *)layer->sc_f16_0, (__bridge void *)k_cache,
            (__bridge void *)v_cache, (__bridge void *)layer->sc_f16_1);
        if (st != BM_OK) {
            return st;
        }

        // 5. Fused Attn Transpose + Optional SubLN + Absmax Quantization
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_attn_transpose_quant(
            layer, enc, (__bridge id<MTLBuffer>)weights->attn_sub_norm_w,
            seq_q);
        [enc endEncoding];

        // 6. O BitNet projection -> sc_f32_h [seq_q, H]
        st = bm_gpu_bitnet_encode(
            layer->gpu_bitnet, command_buffer, seq_q, d->hidden_dim,
            d->hidden_dim, (__bridge void *)layer->sc_q_i8, 0u, weights->o_pos,
            0u, weights->o_neg, 0u, (__bridge void *)layer->sc_scales, 0u,
            weights->o_scale, (__bridge void *)layer->sc_f32_h, 0u, 1);
        if (st != BM_OK) {
            return st;
        }

        // 7. Fused Residual (x + o_f32 -> sc_f16_0) + RMSNorm + Quantization
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_res_rmsnorm_quant(layer, enc, xb,
                                 (__bridge id<MTLBuffer>)weights->norm_ffn_w,
                                 seq_q);
        [enc endEncoding];

        // 8. Fused Gate+Up BitNet projection -> sc_big_f32 [seq_q, 2*I]
        st = bm_gpu_bitnet_encode(
            layer->gpu_bitnet, command_buffer, seq_q, layer->n_gate_up,
            d->hidden_dim, (__bridge void *)layer->sc_q_i8, 0u,
            weights->gate_up_pos, 0u, weights->gate_up_neg, 0u,
            (__bridge void *)layer->sc_scales, 0u, weights->gate_up_scale,
            (__bridge void *)layer->sc_big_f32, 0u, 1);
        if (st != BM_OK) {
            return st;
        }

        // 9. Fused SwiGLU + Optional SubLN + Absmax Quantization
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_swiglu_quant(
            layer, enc, (__bridge id<MTLBuffer>)weights->ffn_sub_norm_w, seq_q);
        [enc endEncoding];

        // 10. Down BitNet projection -> sc_f32_h [seq_q, H]
        st = bm_gpu_bitnet_encode(
            layer->gpu_bitnet, command_buffer, seq_q, d->hidden_dim,
            d->intermediate_dim, (__bridge void *)layer->sc_q_i8, 0u,
            weights->down_pos, 0u, weights->down_neg, 0u,
            (__bridge void *)layer->sc_scales, 0u, weights->down_scale,
            (__bridge void *)layer->sc_f32_h, 0u, 1);
        if (st != BM_OK) {
            return st;
        }

        // 11. Final Residual Add: sc_f16_0 (res_mid) + sc_f32_h -> out
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_res_add_f32_to_f16(layer, enc, ob, seq_q);
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_transformer_bitnet_encode(
    bm_transformer_bitnet *layer, void *command_buffer,
    const bm_transformer_bitnet_weights *weights, void *x_buf,
    void *k_cache_buf, void *v_cache_buf, void *out_buf, uint32_t seq_q,
    uint32_t pos_offset)
{
    if (command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = validate_operands(layer, weights, x_buf, k_cache_buf,
                                     v_cache_buf, out_buf, seq_q, pos_offset,
                                     0);
    if (st != BM_OK || seq_q == 0u) {
        return st;
    }
    pthread_mutex_lock(&layer->lock);
    st = encode_gpu_locked(layer, command_buffer, weights, x_buf, k_cache_buf,
                           v_cache_buf, out_buf, seq_q, pos_offset);
    pthread_mutex_unlock(&layer->lock);
    return st;
}

static bm_status wait_cb_locked(bm_transformer_bitnet *layer,
                                id<MTLCommandBuffer> cb, double *gpu_ns_out)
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
    uint64_t sig = ++layer->signal_val;
    [cb encodeSignalEvent:layer->event value:sig];
    [cb commit];
    uint64_t spin_until = bm_cpu_now_ns() + BM_TR_BN_SPIN_NS;
    BOOL ok = YES;
    while (layer->event.signaledValue < sig) {
        if (bm_cpu_now_ns() > spin_until) {
            ok = [layer->event waitUntilSignaledValue:sig
                                            timeoutMS:BM_TR_BN_TIMEOUT_MS];
            break;
        }
        __asm__ volatile("yield");
    }
    if (!ok || cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// ARM64 NEON Fused Quantization, RoPE, Residual, and Decode GQA SDPA Kernels
// ---------------------------------------------------------------------------

static inline float f16_u16_to_f32(uint16_t bits)
{
    float16_t h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static inline uint16_t f32_to_f16_u16(float v)
{
    float16_t h = (float16_t)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

// Cody-Waite degree-6 Estrin NEON expf4 (<= 1 ULP across [-87, +88]).
static inline float32x4_t neon_expf4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-104.0f);
    const float32x4_t hi = vdupq_n_f32(88.72283935546875f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t n = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r = vfmsq_f32(x, n, ln2_hi);
    r = vfmsq_f32(r, n, ln2_lo);

    const float32x4_t c1 = vdupq_n_f32(1.0f);
    const float32x4_t c2 = vdupq_n_f32(0.5f);
    const float32x4_t c3 = vdupq_n_f32(0.1666666716337204f);
    const float32x4_t c4 = vdupq_n_f32(0.0416666641831398f);
    const float32x4_t c5 = vdupq_n_f32(0.0083333672955632f);
    const float32x4_t c6 = vdupq_n_f32(0.0013889660825953f);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p01 = vfmaq_f32(c1, r, c1);
    float32x4_t p23 = vfmaq_f32(c2, r, c3);
    float32x4_t p45 = vfmaq_f32(c4, r, c5);
    float32x4_t poly = vfmaq_f32(p45, r2, c6);
    poly = vfmaq_f32(p23, r2, poly);
    poly = vfmaq_f32(p01, r2, poly);

    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t n1 = vshrq_n_s32(ni, 1);
    int32x4_t n2 = vsubq_s32(ni, n1);
    float32x4_t s1 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
    return vmulq_f32(vmulq_f32(poly, s1), s2);
}

static inline int8x8_t quant8_neon(float32x4_t v0, float32x4_t v1,
                                   float32x4_t vinv, int32x4_t vqmin,
                                   int32x4_t vqmax)
{
    int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(v0, vinv));
    int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(v1, vinv));
    q0 = vmaxq_s32(vminq_s32(q0, vqmax), vqmin);
    q1 = vmaxq_s32(vminq_s32(q1, vqmax), vqmin);
    return vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
}

static void quantize_f32_row_neon(const float *tmp, uint32_t dim, float amax,
                                  float qmax, int8_t *q_out, float *scale_out)
{
    if (!(amax > 0.0f)) {
        *scale_out = 0.0f;
        memset(q_out, 0, dim);
        return;
    }
    *scale_out = amax / qmax;
    const float inv_s = qmax / amax;
    const int32_t qmax_i = (int32_t)qmax;
    const float32x4_t vinv = vdupq_n_f32(inv_s);
    const int32x4_t vqmax = vdupq_n_s32(qmax_i);
    const int32x4_t vqmin = vdupq_n_s32(-qmax_i);
    uint32_t j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        int8x8_t lo = quant8_neon(vld1q_f32(tmp + j), vld1q_f32(tmp + j + 4u),
                                  vinv, vqmin, vqmax);
        int8x8_t hi = quant8_neon(vld1q_f32(tmp + j + 8u),
                                  vld1q_f32(tmp + j + 12u), vinv, vqmin, vqmax);
        vst1q_s8(q_out + j, vcombine_s8(lo, hi));
    }
    for (; j + 8u <= dim; j += 8u) {
        int8x8_t lo = quant8_neon(vld1q_f32(tmp + j), vld1q_f32(tmp + j + 4u),
                                  vinv, vqmin, vqmax);
        vst1_s8(q_out + j, lo);
    }
    for (; j < dim; j++) {
        float rf = rintf(tmp[j] * inv_s);
        if (rf > qmax) {
            rf = qmax;
        } else if (rf < -qmax) {
            rf = -qmax;
        }
        q_out[j] = (int8_t)(int)rf;
    }
}

static uint32_t pick_cpu_parts(uint32_t rows, uint32_t cols)
{
    if (rows <= 1u || (uint64_t)rows * cols < BM_TR_BN_CPU_PAR_ELEMS) {
        return 1u;
    }
    uint32_t th = get_bn_pcores();
    return rows < th ? rows : th;
}

// 1. CPU RMSNorm + Quantize
typedef struct cpu_rmsnorm_q_ctx {
    const uint16_t *x;
    const uint16_t *w;
    int8_t *q;
    float *scales;
    float *row_tmp;
    size_t row_stride;
    uint32_t rows;
    uint32_t dim;
    uint32_t parts;
    float eps;
    float qmax;
} cpu_rmsnorm_q_ctx;

static void cpu_rmsnorm_q_part(void *vctx, uint32_t idx)
{
    cpu_rmsnorm_q_ctx *c = vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)idx * c->rows) / c->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)(idx + 1u) * c->rows) / c->parts);
    float *tmp = c->row_tmp + (size_t)idx * c->row_stride;
    const uint32_t dim = c->dim;

    for (uint32_t r = r0; r < r1; r++) {
        const uint16_t *xr = c->x + (size_t)r * dim;
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        for (uint32_t j = 0u; j < dim; j += 16u) {
            float16x8_t h0 = vld1q_f16((const float16_t *)(xr + j));
            float16x8_t h1 = vld1q_f16((const float16_t *)(xr + j + 8u));
            float32x4_t f0 = vcvt_f32_f16(vget_low_f16(h0));
            float32x4_t f1 = vcvt_f32_f16(vget_high_f16(h0));
            float32x4_t f2 = vcvt_f32_f16(vget_low_f16(h1));
            float32x4_t f3 = vcvt_f32_f16(vget_high_f16(h1));
            vst1q_f32(tmp + j, f0);
            vst1q_f32(tmp + j + 4u, f1);
            vst1q_f32(tmp + j + 8u, f2);
            vst1q_f32(tmp + j + 12u, f3);
            s0 = vfmaq_f32(s0, f0, f0);
            s1 = vfmaq_f32(s1, f1, f1);
            s2 = vfmaq_f32(s2, f2, f2);
            s3 = vfmaq_f32(s3, f3, f3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(ss / (float)dim + c->eps));
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
        for (uint32_t j = 0u; j < dim; j += 8u) {
            float16x8_t wh = vld1q_f16((const float16_t *)(c->w + j));
            float32x4_t a = vmulq_f32(vmulq_f32(vld1q_f32(tmp + j), vinv),
                                      vcvt_f32_f16(vget_low_f16(wh)));
            float32x4_t b = vmulq_f32(vmulq_f32(vld1q_f32(tmp + j + 4u), vinv),
                                      vcvt_f32_f16(vget_high_f16(wh)));
            vst1q_f32(tmp + j, a);
            vst1q_f32(tmp + j + 4u, b);
            m0 = vmaxq_f32(m0, vabsq_f32(a));
            m1 = vmaxq_f32(m1, vabsq_f32(b));
        }
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        quantize_f32_row_neon(tmp, dim, amax, c->qmax, c->q + (size_t)r * dim,
                              &c->scales[r]);
    }
}

static void run_cpu_rmsnorm_quant(bm_transformer_bitnet *layer,
                                  const uint16_t *x, const uint16_t *w,
                                  uint32_t seq_q)
{
    uint32_t parts = pick_cpu_parts(seq_q, layer->desc.hidden_dim);
    cpu_rmsnorm_q_ctx ctx = {
        .x = x,
        .w = w,
        .q = (int8_t *)layer->sc_q_i8.contents,
        .scales = (float *)layer->sc_scales.contents,
        .row_tmp = layer->cpu_row_tmp,
        .row_stride = layer->cpu_row_stride,
        .rows = seq_q,
        .dim = layer->desc.hidden_dim,
        .parts = parts,
        .eps = layer->desc.eps,
        .qmax = layer->qmax,
    };
    if (parts <= 1u) {
        cpu_rmsnorm_q_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_rmsnorm_q_part, &ctx, parts);
    }
}

// 2. CPU Residual + RMSNorm + Quantize
typedef struct cpu_res_rmsnorm_q_ctx {
    const uint16_t *x;
    const float *o_f32;
    const uint16_t *w;
    uint16_t *res_mid;
    int8_t *q;
    float *scales;
    float *row_tmp;
    size_t row_stride;
    uint32_t rows;
    uint32_t dim;
    uint32_t parts;
    float eps;
    float qmax;
} cpu_res_rmsnorm_q_ctx;

static void cpu_res_rmsnorm_q_part(void *vctx, uint32_t idx)
{
    cpu_res_rmsnorm_q_ctx *c = vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)idx * c->rows) / c->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)(idx + 1u) * c->rows) / c->parts);
    float *tmp = c->row_tmp + (size_t)idx * c->row_stride;
    const uint32_t dim = c->dim;

    for (uint32_t r = r0; r < r1; r++) {
        const size_t off = (size_t)r * dim;
        const uint16_t *xr = c->x + off;
        const float *orow = c->o_f32 + off;
        uint16_t *rr = c->res_mid + off;
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (uint32_t j = 0u; j < dim; j += 8u) {
            float16x8_t xh = vld1q_f16((const float16_t *)(xr + j));
            float32x4_t a = vaddq_f32(vcvt_f32_f16(vget_low_f16(xh)),
                                      vld1q_f32(orow + j));
            float32x4_t b = vaddq_f32(vcvt_f32_f16(vget_high_f16(xh)),
                                      vld1q_f32(orow + j + 4u));
            vst1q_f16((float16_t *)(rr + j),
                      vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
            vst1q_f32(tmp + j, a);
            vst1q_f32(tmp + j + 4u, b);
            s0 = vfmaq_f32(s0, a, a);
            s1 = vfmaq_f32(s1, b, b);
        }
        float ss = vaddvq_f32(vaddq_f32(s0, s1));
        float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(ss / (float)dim + c->eps));
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
        for (uint32_t j = 0u; j < dim; j += 8u) {
            float16x8_t wh = vld1q_f16((const float16_t *)(c->w + j));
            float32x4_t a = vmulq_f32(vmulq_f32(vld1q_f32(tmp + j), vinv),
                                      vcvt_f32_f16(vget_low_f16(wh)));
            float32x4_t b = vmulq_f32(vmulq_f32(vld1q_f32(tmp + j + 4u), vinv),
                                      vcvt_f32_f16(vget_high_f16(wh)));
            vst1q_f32(tmp + j, a);
            vst1q_f32(tmp + j + 4u, b);
            m0 = vmaxq_f32(m0, vabsq_f32(a));
            m1 = vmaxq_f32(m1, vabsq_f32(b));
        }
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        quantize_f32_row_neon(tmp, dim, amax, c->qmax, c->q + off,
                              &c->scales[r]);
    }
}

static void run_cpu_res_rmsnorm_quant(bm_transformer_bitnet *layer,
                                      const uint16_t *x, const uint16_t *w,
                                      uint32_t seq_q)
{
    uint32_t parts = pick_cpu_parts(seq_q, layer->desc.hidden_dim);
    cpu_res_rmsnorm_q_ctx ctx = {
        .x = x,
        .o_f32 = (const float *)layer->sc_f32_h.contents,
        .w = w,
        .res_mid = (uint16_t *)layer->sc_f16_0.contents,
        .q = (int8_t *)layer->sc_q_i8.contents,
        .scales = (float *)layer->sc_scales.contents,
        .row_tmp = layer->cpu_row_tmp,
        .row_stride = layer->cpu_row_stride,
        .rows = seq_q,
        .dim = layer->desc.hidden_dim,
        .parts = parts,
        .eps = layer->desc.eps,
        .qmax = layer->qmax,
    };
    if (parts <= 1u) {
        cpu_res_rmsnorm_q_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_res_rmsnorm_q_part, &ctx, parts);
    }
}

// 3. CPU SwiGLU + Optional SubLN + Quantize
typedef struct cpu_swiglu_q_ctx {
    const float *gu;
    const uint16_t *sub_w;
    int8_t *q;
    float *scales;
    float *row_tmp;
    size_t row_stride;
    uint32_t rows;
    uint32_t dim;
    uint32_t parts;
    int has_sub_norm;
    float eps;
    float qmax;
} cpu_swiglu_q_ctx;

static void cpu_swiglu_q_part(void *vctx, uint32_t idx)
{
    cpu_swiglu_q_ctx *c = vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)idx * c->rows) / c->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)(idx + 1u) * c->rows) / c->parts);
    float *tmp = c->row_tmp + (size_t)idx * c->row_stride;
    const uint32_t dim = c->dim;
    const float32x4_t one = vdupq_n_f32(1.0f);

    for (uint32_t r = r0; r < r1; r++) {
        const float *gp = c->gu + (size_t)r * (2u * (size_t)dim);
        const float *up = gp + dim;
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
        uint32_t j = 0u;
        for (; j + 8u <= dim; j += 8u) {
            float32x4_t g0 = vld1q_f32(gp + j);
            float32x4_t g1 = vld1q_f32(gp + j + 4u);
            float32x4_t u0 = vld1q_f32(up + j);
            float32x4_t u1 = vld1q_f32(up + j + 4u);
            float32x4_t y0 = vmulq_f32(
                vdivq_f32(g0, vaddq_f32(one, neon_expf4(vnegq_f32(g0)))), u0);
            float32x4_t y1 = vmulq_f32(
                vdivq_f32(g1, vaddq_f32(one, neon_expf4(vnegq_f32(g1)))), u1);
            vst1q_f32(tmp + j, y0);
            vst1q_f32(tmp + j + 4u, y1);
            if (c->has_sub_norm) {
                s0 = vfmaq_f32(s0, y0, y0);
                s1 = vfmaq_f32(s1, y1, y1);
            } else {
                m0 = vmaxq_f32(m0, vabsq_f32(y0));
                m1 = vmaxq_f32(m1, vabsq_f32(y1));
            }
        }
        float ss = vaddvq_f32(vaddq_f32(s0, s1));
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        for (; j < dim; j++) {
            float g = gp[j];
            float y = (g / (1.0f + expf(-g))) * up[j];
            tmp[j] = y;
            if (c->has_sub_norm) {
                ss += y * y;
            } else {
                float ay = fabsf(y);
                if (ay > amax) {
                    amax = ay;
                }
            }
        }
        if (c->has_sub_norm) {
            const float inv = 1.0f / sqrtf(ss / (float)dim + c->eps);
            const float32x4_t vinv = vdupq_n_f32(inv);
            m0 = vdupq_n_f32(0.0f);
            m1 = vdupq_n_f32(0.0f);
            j = 0u;
            for (; j + 8u <= dim; j += 8u) {
                float16x8_t wh = vld1q_f16((const float16_t *)(c->sub_w + j));
                float32x4_t a = vmulq_f32(vmulq_f32(vld1q_f32(tmp + j), vinv),
                                          vcvt_f32_f16(vget_low_f16(wh)));
                float32x4_t b =
                    vmulq_f32(vmulq_f32(vld1q_f32(tmp + j + 4u), vinv),
                              vcvt_f32_f16(vget_high_f16(wh)));
                vst1q_f32(tmp + j, a);
                vst1q_f32(tmp + j + 4u, b);
                m0 = vmaxq_f32(m0, vabsq_f32(a));
                m1 = vmaxq_f32(m1, vabsq_f32(b));
            }
            amax = vmaxvq_f32(vmaxq_f32(m0, m1));
            for (; j < dim; j++) {
                float y = (tmp[j] * inv) * f16_u16_to_f32(c->sub_w[j]);
                tmp[j] = y;
                float ay = fabsf(y);
                if (ay > amax) {
                    amax = ay;
                }
            }
        }
        quantize_f32_row_neon(tmp, dim, amax, c->qmax, c->q + (size_t)r * dim,
                              &c->scales[r]);
    }
}

static void run_cpu_swiglu_quant(bm_transformer_bitnet *layer,
                                 const uint16_t *sub_w, uint32_t seq_q)
{
    uint32_t parts = pick_cpu_parts(seq_q, layer->desc.intermediate_dim);
    cpu_swiglu_q_ctx ctx = {
        .gu = (const float *)layer->sc_big_f32.contents,
        .sub_w = sub_w,
        .q = (int8_t *)layer->sc_q_i8.contents,
        .scales = (float *)layer->sc_scales.contents,
        .row_tmp = layer->cpu_row_tmp,
        .row_stride = layer->cpu_row_stride,
        .rows = seq_q,
        .dim = layer->desc.intermediate_dim,
        .parts = parts,
        .has_sub_norm = layer->desc.has_sub_norm,
        .eps = layer->desc.eps,
        .qmax = layer->qmax,
    };
    if (parts <= 1u) {
        cpu_swiglu_q_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_swiglu_q_part, &ctx, parts);
    }
}

// 4. CPU Final Residual Add: FP16 + FP32 -> FP16
typedef struct cpu_resadd_ctx {
    const uint16_t *res_mid;
    const float *down_f32;
    uint16_t *out;
    size_t count;
    uint32_t parts;
} cpu_resadd_ctx;

static void cpu_resadd_part(void *vctx, uint32_t idx)
{
    cpu_resadd_ctx *c = vctx;
    const size_t i0 =
        (size_t)(((uint64_t)idx * c->count) / c->parts) & ~(size_t)7u;
    const size_t i1 =
        (idx + 1u == c->parts)
            ? c->count
            : ((size_t)(((uint64_t)(idx + 1u) * c->count) / c->parts) &
               ~(size_t)7u);
    for (size_t i = i0; i + 8u <= i1; i += 8u) {
        float16x8_t hr = vld1q_f16((const float16_t *)(c->res_mid + i));
        float32x4_t a =
            vaddq_f32(vcvt_f32_f16(vget_low_f16(hr)), vld1q_f32(c->down_f32 + i));
        float32x4_t b = vaddq_f32(vcvt_f32_f16(vget_high_f16(hr)),
                                  vld1q_f32(c->down_f32 + i + 4u));
        vst1q_f16((float16_t *)(c->out + i),
                  vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
    }
}

static void run_cpu_resadd(bm_transformer_bitnet *layer, uint16_t *out,
                           uint32_t seq_q)
{
    const size_t total = (size_t)seq_q * layer->desc.hidden_dim;
    const uint32_t parts =
        total >= (BM_TR_BN_CPU_PAR_ELEMS * 2u) ? get_bn_pcores() : 1u;
    cpu_resadd_ctx ctx = {
        .res_mid = (const uint16_t *)layer->sc_f16_0.contents,
        .down_f32 = (const float *)layer->sc_f32_h.contents,
        .out = out,
        .count = total,
        .parts = parts,
    };
    if (parts <= 1u) {
        cpu_resadd_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_resadd_part, &ctx, parts);
    }
}

// 5. CPU QKV Split + RoPE + KV-Cache Append (used on M <= 8 CPU decode path)
static void run_cpu_qkv_rope_kv(bm_transformer_bitnet *layer, uint16_t *k_cache,
                                uint16_t *v_cache, uint32_t seq_q,
                                uint32_t pos_offset)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    const uint32_t Hq = d->heads_q;
    const uint32_t Hkv = d->heads_kv;
    const uint32_t D = d->head_dim;
    const uint32_t hd = D >> 1;
    const int inter = (d->rope_layout == BM_ROPE_INTERLEAVED);
    const float *qkv = (const float *)layer->sc_big_f32.contents;
    uint16_t *q_out = (uint16_t *)layer->sc_f16_0.contents;
    const float *cos_tbl = (const float *)layer->cos_tbl.contents;
    const float *sin_tbl = (const float *)layer->sin_tbl.contents;

    for (uint32_t s = 0u; s < seq_q; s++) {
        const uint32_t pos = pos_offset + s;
        const float *cf = cos_tbl + (size_t)pos * hd;
        const float *sf = sin_tbl + (size_t)pos * hd;
        const float *row = qkv + (size_t)s * layer->n_qkv;
        for (uint32_t h = 0u; h < Hq; h++) {
            const float *src = row + (size_t)h * D;
            uint16_t *dst = q_out + ((size_t)h * seq_q + s) * D;
            if (!inter) {
                for (uint32_t j = 0u; j < hd; j += 4u) {
                    float32x4_t x0 = vld1q_f32(src + j);
                    float32x4_t x1 = vld1q_f32(src + hd + j);
                    float32x4_t cv = vld1q_f32(cf + j);
                    float32x4_t sv = vld1q_f32(sf + j);
                    float32x4_t y0 = vsubq_f32(vmulq_f32(x0, cv),
                                               vmulq_f32(x1, sv));
                    float32x4_t y1 = vaddq_f32(vmulq_f32(x1, cv),
                                               vmulq_f32(x0, sv));
                    vst1_f16((float16_t *)(dst + j), vcvt_f16_f32(y0));
                    vst1_f16((float16_t *)(dst + hd + j), vcvt_f16_f32(y1));
                }
            } else {
                for (uint32_t j = 0u; j < hd; j++) {
                    float x0 = src[2u * j], x1 = src[2u * j + 1u];
                    float cv = cf[j], sv = sf[j];
                    dst[2u * j] = f32_to_f16_u16(x0 * cv - x1 * sv);
                    dst[2u * j + 1u] = f32_to_f16_u16(x1 * cv + x0 * sv);
                }
            }
        }
        for (uint32_t h = 0u; h < Hkv; h++) {
            const float *ksrc = row + (size_t)(Hq + h) * D;
            const float *vsrc = row + (size_t)(Hq + Hkv + h) * D;
            uint16_t *kdst = k_cache + ((size_t)h * d->max_seq_len + pos) * D;
            uint16_t *vdst = v_cache + ((size_t)h * d->max_seq_len + pos) * D;
            if (!inter) {
                for (uint32_t j = 0u; j < hd; j += 4u) {
                    float32x4_t x0 = vld1q_f32(ksrc + j);
                    float32x4_t x1 = vld1q_f32(ksrc + hd + j);
                    float32x4_t cv = vld1q_f32(cf + j);
                    float32x4_t sv = vld1q_f32(sf + j);
                    float32x4_t y0 = vsubq_f32(vmulq_f32(x0, cv),
                                               vmulq_f32(x1, sv));
                    float32x4_t y1 = vaddq_f32(vmulq_f32(x1, cv),
                                               vmulq_f32(x0, sv));
                    vst1_f16((float16_t *)(kdst + j), vcvt_f16_f32(y0));
                    vst1_f16((float16_t *)(kdst + hd + j), vcvt_f16_f32(y1));
                }
            } else {
                for (uint32_t j = 0u; j < hd; j++) {
                    float x0 = ksrc[2u * j], x1 = ksrc[2u * j + 1u];
                    float cv = cf[j], sv = sf[j];
                    kdst[2u * j] = f32_to_f16_u16(x0 * cv - x1 * sv);
                    kdst[2u * j + 1u] = f32_to_f16_u16(x1 * cv + x0 * sv);
                }
            }
            for (uint32_t j = 0u; j < D; j += 8u) {
                float32x4_t v0 = vld1q_f32(vsrc + j);
                float32x4_t v1 = vld1q_f32(vsrc + j + 4u);
                vst1q_f16((float16_t *)(vdst + j),
                          vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
            }
        }
    }
}

// 6. CPU Attention Transpose + Optional SubLN + Quantize
typedef struct cpu_attn_tr_q_ctx {
    const uint16_t *attn;
    const uint16_t *sub_w;
    int8_t *q;
    float *scales;
    float *row_tmp;
    size_t row_stride;
    uint32_t seq_q;
    uint32_t hq;
    uint32_t d;
    uint32_t parts;
    int has_sub_norm;
    float eps;
    float qmax;
} cpu_attn_tr_q_ctx;

static void cpu_attn_tr_q_part(void *vctx, uint32_t idx)
{
    cpu_attn_tr_q_ctx *c = vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)idx * c->seq_q) / c->parts);
    const uint32_t r1 =
        (uint32_t)(((uint64_t)(idx + 1u) * c->seq_q) / c->parts);
    float *tmp = c->row_tmp + (size_t)idx * c->row_stride;
    const uint32_t dim = c->hq * c->d;

    for (uint32_t s = r0; s < r1; s++) {
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
        for (uint32_t h = 0u; h < c->hq; h++) {
            const uint16_t *src = c->attn + ((size_t)h * c->seq_q + s) * c->d;
            float *dst = tmp + (size_t)h * c->d;
            for (uint32_t j = 0u; j < c->d; j += 8u) {
                float16x8_t ah = vld1q_f16((const float16_t *)(src + j));
                float32x4_t a = vcvt_f32_f16(vget_low_f16(ah));
                float32x4_t b = vcvt_f32_f16(vget_high_f16(ah));
                vst1q_f32(dst + j, a);
                vst1q_f32(dst + j + 4u, b);
                if (c->has_sub_norm) {
                    s0 = vfmaq_f32(s0, a, a);
                    s1 = vfmaq_f32(s1, b, b);
                } else {
                    m0 = vmaxq_f32(m0, vabsq_f32(a));
                    m1 = vmaxq_f32(m1, vabsq_f32(b));
                }
            }
        }
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        if (c->has_sub_norm) {
            float ss = vaddvq_f32(vaddq_f32(s0, s1));
            float32x4_t vinv =
                vdupq_n_f32(1.0f / sqrtf(ss / (float)dim + c->eps));
            m0 = vdupq_n_f32(0.0f);
            m1 = vdupq_n_f32(0.0f);
            for (uint32_t j = 0u; j < dim; j += 8u) {
                float16x8_t wh = vld1q_f16((const float16_t *)(c->sub_w + j));
                float32x4_t a = vmulq_f32(vmulq_f32(vld1q_f32(tmp + j), vinv),
                                          vcvt_f32_f16(vget_low_f16(wh)));
                float32x4_t b =
                    vmulq_f32(vmulq_f32(vld1q_f32(tmp + j + 4u), vinv),
                              vcvt_f32_f16(vget_high_f16(wh)));
                vst1q_f32(tmp + j, a);
                vst1q_f32(tmp + j + 4u, b);
                m0 = vmaxq_f32(m0, vabsq_f32(a));
                m1 = vmaxq_f32(m1, vabsq_f32(b));
            }
            amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        }
        quantize_f32_row_neon(tmp, dim, amax, c->qmax, c->q + (size_t)s * dim,
                              &c->scales[s]);
    }
}

static void run_cpu_attn_transpose_quant(bm_transformer_bitnet *layer,
                                         const uint16_t *sub_w, uint32_t seq_q)
{
    uint32_t parts = pick_cpu_parts(seq_q, layer->desc.hidden_dim);
    cpu_attn_tr_q_ctx ctx = {
        .attn = (const uint16_t *)layer->sc_f16_1.contents,
        .sub_w = sub_w,
        .q = (int8_t *)layer->sc_q_i8.contents,
        .scales = (float *)layer->sc_scales.contents,
        .row_tmp = layer->cpu_row_tmp,
        .row_stride = layer->cpu_row_stride,
        .seq_q = seq_q,
        .hq = layer->desc.heads_q,
        .d = layer->desc.head_dim,
        .parts = parts,
        .has_sub_norm = layer->desc.has_sub_norm,
        .eps = layer->desc.eps,
        .qmax = layer->qmax,
    };
    if (parts <= 1u) {
        cpu_attn_tr_q_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_attn_tr_q_part, &ctx, parts);
    }
}

// 7. 10-Core NEON Split-KV Online-Softmax GQA Decode SDPA (M <= 8)
// Reads K and V once across G_BLK <= 4 Q heads sharing one KV head.
typedef struct cpu_sdpa_ctx {
    const uint16_t *q;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    uint16_t *attn_out;
    float *partials; // [hq * splits * (2 + D)] when splits > 1
    uint32_t seq_q;
    uint32_t pos_offset;
    uint32_t seq_kv;
    uint32_t max_seq_len;
    uint32_t hq;
    uint32_t hkv;
    uint32_t g_ratio;
    uint32_t d;
    uint32_t splits;
    uint32_t parts;
    float scale;
} cpu_sdpa_ctx;

static void cpu_sdpa_gqa_range(const uint16_t *q_base, uint32_t seq_q,
                               uint32_t qi, uint32_t h_start, uint32_t gb,
                               const uint16_t *k_head, const uint16_t *v_head,
                               uint32_t j0, uint32_t j1, uint32_t d,
                               float scale, float *m_out, float *l_out,
                               float *o_out)
{
    float qf[4][128];
    float of[4][128];
    float mf[4], lf[4];
    for (uint32_t g = 0u; g < gb; g++) {
        const uint16_t *qp = q_base + ((size_t)(h_start + g) * seq_q + qi) * d;
        for (uint32_t c = 0u; c < d; c += 8u) {
            float16x8_t h = vld1q_f16((const float16_t *)(qp + c));
            vst1q_f32(qf[g] + c, vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(qf[g] + c + 4u, vcvt_f32_f16(vget_high_f16(h)));
        }
        memset(of[g], 0, (size_t)d * sizeof(float));
        mf[g] = -INFINITY;
        lf[g] = 0.0f;
    }

    float sc[4][32];
    for (uint32_t jb = j0; jb < j1; jb += 32u) {
        const uint32_t bcnt = (jb + 32u <= j1) ? 32u : (j1 - jb);
        for (uint32_t b = 0u; b < bcnt; b++) {
            const uint16_t *kp = k_head + (size_t)(jb + b) * d;
            if (jb + b + 4u < j1) {
                __builtin_prefetch(k_head + (size_t)(jb + b + 4u) * d, 0, 0);
            }
            if (gb == 4u) {
                float32x4_t d0a = vdupq_n_f32(0.0f), d0b = vdupq_n_f32(0.0f);
                float32x4_t d1a = vdupq_n_f32(0.0f), d1b = vdupq_n_f32(0.0f);
                float32x4_t d2a = vdupq_n_f32(0.0f), d2b = vdupq_n_f32(0.0f);
                float32x4_t d3a = vdupq_n_f32(0.0f), d3b = vdupq_n_f32(0.0f);
                for (uint32_t c = 0u; c < d; c += 8u) {
                    float16x8_t kh = vld1q_f16((const float16_t *)(kp + c));
                    float32x4_t kl = vcvt_f32_f16(vget_low_f16(kh));
                    float32x4_t ku = vcvt_f32_f16(vget_high_f16(kh));
                    d0a = vfmaq_f32(d0a, vld1q_f32(qf[0] + c), kl);
                    d0b = vfmaq_f32(d0b, vld1q_f32(qf[0] + c + 4u), ku);
                    d1a = vfmaq_f32(d1a, vld1q_f32(qf[1] + c), kl);
                    d1b = vfmaq_f32(d1b, vld1q_f32(qf[1] + c + 4u), ku);
                    d2a = vfmaq_f32(d2a, vld1q_f32(qf[2] + c), kl);
                    d2b = vfmaq_f32(d2b, vld1q_f32(qf[2] + c + 4u), ku);
                    d3a = vfmaq_f32(d3a, vld1q_f32(qf[3] + c), kl);
                    d3b = vfmaq_f32(d3b, vld1q_f32(qf[3] + c + 4u), ku);
                }
                sc[0][b] = vaddvq_f32(vaddq_f32(d0a, d0b)) * scale;
                sc[1][b] = vaddvq_f32(vaddq_f32(d1a, d1b)) * scale;
                sc[2][b] = vaddvq_f32(vaddq_f32(d2a, d2b)) * scale;
                sc[3][b] = vaddvq_f32(vaddq_f32(d3a, d3b)) * scale;
            } else {
                float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
                float32x4_t d2 = vdupq_n_f32(0.0f);
                for (uint32_t c = 0u; c < d; c += 8u) {
                    float16x8_t kh = vld1q_f16((const float16_t *)(kp + c));
                    float32x4_t kl = vcvt_f32_f16(vget_low_f16(kh));
                    float32x4_t ku = vcvt_f32_f16(vget_high_f16(kh));
                    d0 = vfmaq_f32(d0, vld1q_f32(qf[0] + c), kl);
                    d0 = vfmaq_f32(d0, vld1q_f32(qf[0] + c + 4u), ku);
                    if (gb > 1u) {
                        d1 = vfmaq_f32(d1, vld1q_f32(qf[1] + c), kl);
                        d1 = vfmaq_f32(d1, vld1q_f32(qf[1] + c + 4u), ku);
                    }
                    if (gb > 2u) {
                        d2 = vfmaq_f32(d2, vld1q_f32(qf[2] + c), kl);
                        d2 = vfmaq_f32(d2, vld1q_f32(qf[2] + c + 4u), ku);
                    }
                }
                sc[0][b] = vaddvq_f32(d0) * scale;
                if (gb > 1u) sc[1][b] = vaddvq_f32(d1) * scale;
                if (gb > 2u) sc[2][b] = vaddvq_f32(d2) * scale;
            }
        }

        for (uint32_t g = 0u; g < gb; g++) {
            float bmax = mf[g];
            for (uint32_t b = 0u; b < bcnt; b++) {
                if (sc[g][b] > bmax) {
                    bmax = sc[g][b];
                }
            }
            if (bmax > mf[g] && lf[g] > 0.0f) {
                float alpha = expf(mf[g] - bmax);
                lf[g] *= alpha;
                float32x4_t va = vdupq_n_f32(alpha);
                for (uint32_t c = 0u; c < d; c += 8u) {
                    vst1q_f32(of[g] + c, vmulq_f32(vld1q_f32(of[g] + c), va));
                    vst1q_f32(of[g] + c + 4u,
                              vmulq_f32(vld1q_f32(of[g] + c + 4u), va));
                }
            }
            mf[g] = bmax;
            float32x4_t vm = vdupq_n_f32(bmax);
            uint32_t b = 0u;
            for (; b + 4u <= bcnt; b += 4u) {
                float32x4_t pv = neon_expf4(vsubq_f32(vld1q_f32(sc[g] + b), vm));
                vst1q_f32(sc[g] + b, pv);
                lf[g] += vaddvq_f32(pv);
            }
            for (; b < bcnt; b++) {
                float p = expf(sc[g][b] - bmax);
                sc[g][b] = p;
                lf[g] += p;
            }
        }

        // Register-blocked P @ V: keep 16 floats x gb heads in NEON registers
        // across all bcnt <= 32 tokens (zero stack loads/stores in inner loop).
        if (gb == 4u) {
            for (uint32_t c = 0u; c < d; c += 16u) {
                float32x4_t o00 = vld1q_f32(of[0] + c);
                float32x4_t o01 = vld1q_f32(of[0] + c + 4u);
                float32x4_t o02 = vld1q_f32(of[0] + c + 8u);
                float32x4_t o03 = vld1q_f32(of[0] + c + 12u);
                float32x4_t o10 = vld1q_f32(of[1] + c);
                float32x4_t o11 = vld1q_f32(of[1] + c + 4u);
                float32x4_t o12 = vld1q_f32(of[1] + c + 8u);
                float32x4_t o13 = vld1q_f32(of[1] + c + 12u);
                float32x4_t o20 = vld1q_f32(of[2] + c);
                float32x4_t o21 = vld1q_f32(of[2] + c + 4u);
                float32x4_t o22 = vld1q_f32(of[2] + c + 8u);
                float32x4_t o23 = vld1q_f32(of[2] + c + 12u);
                float32x4_t o30 = vld1q_f32(of[3] + c);
                float32x4_t o31 = vld1q_f32(of[3] + c + 4u);
                float32x4_t o32 = vld1q_f32(of[3] + c + 8u);
                float32x4_t o33 = vld1q_f32(of[3] + c + 12u);
                const uint16_t *vp = v_head + (size_t)jb * d + c;
                for (uint32_t b = 0u; b < bcnt; b++, vp += d) {
                    if (c == 0u && jb + b + 4u < j1) {
                        __builtin_prefetch(vp + (size_t)4u * d, 0, 0);
                    }
                    float16x8_t vh0 = vld1q_f16((const float16_t *)vp);
                    float16x8_t vh1 = vld1q_f16((const float16_t *)(vp + 8u));
                    float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vh0));
                    float32x4_t v1 = vcvt_f32_f16(vget_high_f16(vh0));
                    float32x4_t v2 = vcvt_f32_f16(vget_low_f16(vh1));
                    float32x4_t v3 = vcvt_f32_f16(vget_high_f16(vh1));
                    float32x4_t w0 = vdupq_n_f32(sc[0][b]);
                    float32x4_t w1 = vdupq_n_f32(sc[1][b]);
                    float32x4_t w2 = vdupq_n_f32(sc[2][b]);
                    float32x4_t w3 = vdupq_n_f32(sc[3][b]);
                    o00 = vfmaq_f32(o00, w0, v0);
                    o01 = vfmaq_f32(o01, w0, v1);
                    o02 = vfmaq_f32(o02, w0, v2);
                    o03 = vfmaq_f32(o03, w0, v3);
                    o10 = vfmaq_f32(o10, w1, v0);
                    o11 = vfmaq_f32(o11, w1, v1);
                    o12 = vfmaq_f32(o12, w1, v2);
                    o13 = vfmaq_f32(o13, w1, v3);
                    o20 = vfmaq_f32(o20, w2, v0);
                    o21 = vfmaq_f32(o21, w2, v1);
                    o22 = vfmaq_f32(o22, w2, v2);
                    o23 = vfmaq_f32(o23, w2, v3);
                    o30 = vfmaq_f32(o30, w3, v0);
                    o31 = vfmaq_f32(o31, w3, v1);
                    o32 = vfmaq_f32(o32, w3, v2);
                    o33 = vfmaq_f32(o33, w3, v3);
                }
                vst1q_f32(of[0] + c, o00);
                vst1q_f32(of[0] + c + 4u, o01);
                vst1q_f32(of[0] + c + 8u, o02);
                vst1q_f32(of[0] + c + 12u, o03);
                vst1q_f32(of[1] + c, o10);
                vst1q_f32(of[1] + c + 4u, o11);
                vst1q_f32(of[1] + c + 8u, o12);
                vst1q_f32(of[1] + c + 12u, o13);
                vst1q_f32(of[2] + c, o20);
                vst1q_f32(of[2] + c + 4u, o21);
                vst1q_f32(of[2] + c + 8u, o22);
                vst1q_f32(of[2] + c + 12u, o23);
                vst1q_f32(of[3] + c, o30);
                vst1q_f32(of[3] + c + 4u, o31);
                vst1q_f32(of[3] + c + 8u, o32);
                vst1q_f32(of[3] + c + 12u, o33);
            }
        } else {
            for (uint32_t c = 0u; c < d; c += 16u) {
                float32x4_t o00 = vld1q_f32(of[0] + c);
                float32x4_t o01 = vld1q_f32(of[0] + c + 4u);
                float32x4_t o02 = vld1q_f32(of[0] + c + 8u);
                float32x4_t o03 = vld1q_f32(of[0] + c + 12u);
                float32x4_t o10 = gb > 1u ? vld1q_f32(of[1] + c) : vdupq_n_f32(0.0f);
                float32x4_t o11 = gb > 1u ? vld1q_f32(of[1] + c + 4u) : vdupq_n_f32(0.0f);
                float32x4_t o12 = gb > 1u ? vld1q_f32(of[1] + c + 8u) : vdupq_n_f32(0.0f);
                float32x4_t o13 = gb > 1u ? vld1q_f32(of[1] + c + 12u) : vdupq_n_f32(0.0f);
                float32x4_t o20 = gb > 2u ? vld1q_f32(of[2] + c) : vdupq_n_f32(0.0f);
                float32x4_t o21 = gb > 2u ? vld1q_f32(of[2] + c + 4u) : vdupq_n_f32(0.0f);
                float32x4_t o22 = gb > 2u ? vld1q_f32(of[2] + c + 8u) : vdupq_n_f32(0.0f);
                float32x4_t o23 = gb > 2u ? vld1q_f32(of[2] + c + 12u) : vdupq_n_f32(0.0f);
                const uint16_t *vp = v_head + (size_t)jb * d + c;
                for (uint32_t b = 0u; b < bcnt; b++, vp += d) {
                    float16x8_t vh0 = vld1q_f16((const float16_t *)vp);
                    float16x8_t vh1 = vld1q_f16((const float16_t *)(vp + 8u));
                    float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vh0));
                    float32x4_t v1 = vcvt_f32_f16(vget_high_f16(vh0));
                    float32x4_t v2 = vcvt_f32_f16(vget_low_f16(vh1));
                    float32x4_t v3 = vcvt_f32_f16(vget_high_f16(vh1));
                    float32x4_t w0 = vdupq_n_f32(sc[0][b]);
                    o00 = vfmaq_f32(o00, w0, v0);
                    o01 = vfmaq_f32(o01, w0, v1);
                    o02 = vfmaq_f32(o02, w0, v2);
                    o03 = vfmaq_f32(o03, w0, v3);
                    if (gb > 1u) {
                        float32x4_t w1 = vdupq_n_f32(sc[1][b]);
                        o10 = vfmaq_f32(o10, w1, v0);
                        o11 = vfmaq_f32(o11, w1, v1);
                        o12 = vfmaq_f32(o12, w1, v2);
                        o13 = vfmaq_f32(o13, w1, v3);
                    }
                    if (gb > 2u) {
                        float32x4_t w2 = vdupq_n_f32(sc[2][b]);
                        o20 = vfmaq_f32(o20, w2, v0);
                        o21 = vfmaq_f32(o21, w2, v1);
                        o22 = vfmaq_f32(o22, w2, v2);
                        o23 = vfmaq_f32(o23, w2, v3);
                    }
                }
                vst1q_f32(of[0] + c, o00);
                vst1q_f32(of[0] + c + 4u, o01);
                vst1q_f32(of[0] + c + 8u, o02);
                vst1q_f32(of[0] + c + 12u, o03);
                if (gb > 1u) {
                    vst1q_f32(of[1] + c, o10);
                    vst1q_f32(of[1] + c + 4u, o11);
                    vst1q_f32(of[1] + c + 8u, o12);
                    vst1q_f32(of[1] + c + 12u, o13);
                }
                if (gb > 2u) {
                    vst1q_f32(of[2] + c, o20);
                    vst1q_f32(of[2] + c + 4u, o21);
                    vst1q_f32(of[2] + c + 8u, o22);
                    vst1q_f32(of[2] + c + 12u, o23);
                }
            }
        }
    }

    for (uint32_t g = 0u; g < gb; g++) {
        m_out[g] = mf[g];
        l_out[g] = lf[g];
        memcpy(o_out + (size_t)g * d, of[g], (size_t)d * sizeof(float));
    }
}

static void cpu_sdpa_part(void *vctx, uint32_t idx)
{
    cpu_sdpa_ctx *c = vctx;
    const uint32_t total_tasks = c->seq_q * c->hkv * c->splits;
    const uint32_t t0 = (uint32_t)(((uint64_t)idx * total_tasks) / c->parts);
    const uint32_t t1 =
        (uint32_t)(((uint64_t)(idx + 1u) * total_tasks) / c->parts);
    const size_t p_stride = (size_t)(2u + c->d);

    for (uint32_t t = t0; t < t1;) {
        const uint32_t sp = t % c->splits;
        const uint32_t tmp = t / c->splits;
        const uint32_t kh = tmp % c->hkv;
        const uint32_t qi = tmp / c->hkv;
        // Coalesce contiguous splits of the same (qi, kh) owned by this core.
        uint32_t cnt = 1u;
        while (t + cnt < t1 && ((t + cnt) / c->splits) == tmp) {
            cnt++;
        }
        const uint32_t lim =
            (c->seq_q > 1u) ? (c->pos_offset + qi + 1u) : c->seq_kv;
        const uint32_t j0 = (uint32_t)(((uint64_t)sp * lim) / c->splits);
        const uint32_t j1 =
            (uint32_t)(((uint64_t)(sp + cnt) * lim) / c->splits);
        const uint16_t *k_head =
            c->k_cache + (size_t)kh * c->max_seq_len * c->d;
        const uint16_t *v_head =
            c->v_cache + (size_t)kh * c->max_seq_len * c->d;

        for (uint32_t g0 = 0u; g0 < c->g_ratio; g0 += 4u) {
            const uint32_t gb =
                (g0 + 4u <= c->g_ratio) ? 4u : (c->g_ratio - g0);
            const uint32_t h_start = kh * c->g_ratio + g0;
            float mf[4], lf[4], of[4 * 128];
            if (j0 < j1) {
                cpu_sdpa_gqa_range(c->q, c->seq_q, qi, h_start, gb, k_head,
                                   v_head, j0, j1, c->d, c->scale, mf, lf, of);
            } else {
                for (uint32_t g = 0u; g < gb; g++) {
                    mf[g] = -INFINITY;
                    lf[g] = 0.0f;
                }
                memset(of, 0, (size_t)gb * c->d * sizeof(float));
            }
            if (c->splits == 1u) {
                for (uint32_t g = 0u; g < gb; g++) {
                    float inv_l = lf[g] > 0.0f ? (1.0f / lf[g]) : 0.0f;
                    float32x4_t vi = vdupq_n_f32(inv_l);
                    uint16_t *dst =
                        c->attn_out + ((size_t)(h_start + g) * c->seq_q + qi) *
                                          c->d;
                    const float *src = of + (size_t)g * c->d;
                    for (uint32_t k = 0u; k < c->d; k += 8u) {
                        float32x4_t a = vmulq_f32(vld1q_f32(src + k), vi);
                        float32x4_t b = vmulq_f32(vld1q_f32(src + k + 4u), vi);
                        vst1q_f16((float16_t *)(dst + k),
                                  vcombine_f16(vcvt_f16_f32(a),
                                               vcvt_f16_f32(b)));
                    }
                }
            } else {
                // Only used when seq_q == 1.
                for (uint32_t g = 0u; g < gb; g++) {
                    float *slot = c->partials +
                                  ((size_t)(h_start + g) * c->splits + sp) *
                                      p_stride;
                    slot[0] = mf[g];
                    slot[1] = lf[g];
                    memcpy(slot + 2u, of + (size_t)g * c->d,
                           (size_t)c->d * sizeof(float));
                    for (uint32_t k = 1u; k < cnt; k++) {
                        float *empty =
                            c->partials +
                            ((size_t)(h_start + g) * c->splits + sp + k) *
                                p_stride;
                        empty[0] = -INFINITY;
                        empty[1] = 0.0f;
                    }
                }
            }
        }
        t += cnt;
    }
}

static void run_cpu_gqa_sdpa_decode(bm_transformer_bitnet *layer,
                                    const uint16_t *k_cache,
                                    const uint16_t *v_cache, uint32_t seq_q,
                                    uint32_t pos_offset)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    const uint32_t seq_kv = pos_offset + seq_q;
    const uint32_t pcores = get_bn_pcores();
    uint32_t splits = 1u;
    if (seq_q == 1u && d->heads_kv < pcores && seq_kv >= 128u) {
        if (seq_kv >= 320u && (pcores % 2u == 0u) &&
            (d->heads_kv == 8u || d->heads_kv == 4u || d->heads_kv == 2u)) {
            splits = 5u; // 40 / 20 / 10 tasks: exact multiple of 10 P-cores!
        } else {
            splits = (pcores + d->heads_kv - 1u) / d->heads_kv;
            if (splits * 64u > seq_kv) {
                splits = seq_kv / 64u;
            }
        }
        if (splits < 1u) {
            splits = 1u;
        }
        if (splits > BM_TR_BN_SDPA_MAX_SPLITS) {
            splits = BM_TR_BN_SDPA_MAX_SPLITS;
        }
    }
    const uint32_t total_tasks = seq_q * d->heads_kv * splits;
    uint32_t parts = total_tasks < pcores ? total_tasks : pcores;
    if (seq_kv < 64u && total_tasks <= 4u) {
        parts = 1u;
    }

    cpu_sdpa_ctx ctx = {
        .q = (const uint16_t *)layer->sc_f16_0.contents,
        .k_cache = k_cache,
        .v_cache = v_cache,
        .attn_out = (uint16_t *)layer->sc_f16_1.contents,
        .partials = layer->cpu_sdpa_tmp,
        .seq_q = seq_q,
        .pos_offset = pos_offset,
        .seq_kv = seq_kv,
        .max_seq_len = d->max_seq_len,
        .hq = d->heads_q,
        .hkv = d->heads_kv,
        .g_ratio = d->heads_q / d->heads_kv,
        .d = d->head_dim,
        .splits = splits,
        .parts = parts,
        .scale = 1.0f / sqrtf((float)d->head_dim),
    };
    if (parts <= 1u) {
        cpu_sdpa_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_sdpa_part, &ctx, parts);
    }

    if (splits > 1u) {
        const size_t p_stride = (size_t)(2u + d->head_dim);
        uint16_t *out = (uint16_t *)layer->sc_f16_1.contents;
        for (uint32_t h = 0u; h < d->heads_q; h++) {
            float m_all = -INFINITY;
            for (uint32_t sp = 0u; sp < splits; sp++) {
                const float *slot =
                    layer->cpu_sdpa_tmp + ((size_t)h * splits + sp) * p_stride;
                if (slot[1] > 0.0f && slot[0] > m_all) {
                    m_all = slot[0];
                }
            }
            float acc[128] = {0};
            float l_all = 0.0f;
            for (uint32_t sp = 0u; sp < splits; sp++) {
                const float *slot =
                    layer->cpu_sdpa_tmp + ((size_t)h * splits + sp) * p_stride;
                if (slot[1] <= 0.0f) {
                    continue;
                }
                float w = expf(slot[0] - m_all);
                l_all += slot[1] * w;
                float32x4_t vw = vdupq_n_f32(w);
                const float *os = slot + 2u;
                for (uint32_t c = 0u; c < d->head_dim; c += 8u) {
                    vst1q_f32(acc + c,
                              vfmaq_f32(vld1q_f32(acc + c), vw,
                                        vld1q_f32(os + c)));
                    vst1q_f32(acc + c + 4u,
                              vfmaq_f32(vld1q_f32(acc + c + 4u), vw,
                                        vld1q_f32(os + c + 4u)));
                }
            }
            float inv_l = l_all > 0.0f ? (1.0f / l_all) : 0.0f;
            float32x4_t vi = vdupq_n_f32(inv_l);
            uint16_t *dst = out + (size_t)h * d->head_dim;
            for (uint32_t c = 0u; c < d->head_dim; c += 8u) {
                float32x4_t a = vmulq_f32(vld1q_f32(acc + c), vi);
                float32x4_t b = vmulq_f32(vld1q_f32(acc + c + 4u), vi);
                vst1q_f16((float16_t *)(dst + c),
                          vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Whole-Machine Hetero & Hybrid Execution Path (caller holds layer->lock)
// ---------------------------------------------------------------------------

static bm_status run_proj_hetero_or_cpu(bm_bitnet_hetero *h, uint32_t seq_q,
                                        uint32_t n, uint32_t k,
                                        bm_bitnet_act_mode mode,
                                        id<MTLBuffer> a_buf, void *w_pos_buf,
                                        void *w_neg_buf, const int32_t *w_sum,
                                        id<MTLBuffer> sc_buf, float w_scale,
                                        id<MTLBuffer> c_buf, int pure_cpu,
                                        double *total_gpu_ns, int track_gpu)
{
    if (pure_cpu) {
        const uint32_t ldw = (uint32_t)bm_bitnet_k_words(k);
        const int8_t *a = (const int8_t *)a_buf.contents;
        const uint32_t *wp =
            (const uint32_t *)((__bridge id<MTLBuffer>)w_pos_buf).contents;
        const uint32_t *wn =
            (const uint32_t *)((__bridge id<MTLBuffer>)w_neg_buf).contents;
        const float *sc = (const float *)sc_buf.contents;
        float *c = (float *)c_buf.contents;
        if (mode == BM_BITNET_A4) {
            return bm_sme_bitnet_w158a4_f32(seq_q, n, k, a, k, wp, wn, ldw,
                                            w_sum, sc, w_scale, c, n, 0u);
        }
        return bm_sme_bitnet_w158a8_f32(seq_q, n, k, a, k, wp, wn, ldw, sc,
                                        w_scale, c, n, 0u);
    }
    bm_bitnet_hetero_call call = {0};
    bm_status st = bm_bitnet_hetero_run(
        h, seq_q, n, k, mode, (__bridge void *)a_buf, 0u, w_pos_buf, 0u,
        w_neg_buf, 0u, w_sum, (__bridge void *)sc_buf, 0u, w_scale,
        (__bridge void *)c_buf, 0u, 1, track_gpu ? &call : NULL);
    if (st == BM_OK && track_gpu) {
        *total_gpu_ns += (double)call.gpu_ns;
    }
    return st;
}

static bm_status run_hetero_locked(bm_transformer_bitnet *layer,
                                   const bm_transformer_bitnet_weights *w,
                                   void *x_buf, void *k_cache_buf,
                                   void *v_cache_buf, void *out_buf,
                                   uint32_t seq_q, uint32_t pos_offset,
                                   double *gpu_ns_out)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    const uint32_t seq_kv = pos_offset + seq_q;
    const int pure_cpu_m1 = (seq_q == 1u);
    const int track_gpu = (gpu_ns_out != NULL);
    double total_gpu_ns = 0.0;

    @autoreleasepool {
        bm_status st = ensure_rope_tables(layer, seq_kv, NULL, 0u);
        if (st == BM_OK) {
            st = ensure_scratch(layer, seq_q, NULL, 0u);
        }
        if (st == BM_OK) {
            st = pure_cpu_m1 ? ensure_cpu_scratch(layer, NULL, 0u)
                             : ensure_hetero_engines(layer, seq_q, NULL, 0u);
        }
        if (st != BM_OK) {
            return st;
        }

        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> k_cache = (__bridge id<MTLBuffer>)k_cache_buf;
        id<MTLBuffer> v_cache = (__bridge id<MTLBuffer>)v_cache_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        id<MTLBuffer> n1w = (__bridge id<MTLBuffer>)w->norm_attn_w;
        id<MTLBuffer> n2w = (__bridge id<MTLBuffer>)w->norm_ffn_w;
        id<MTLBuffer> asw = (__bridge id<MTLBuffer>)w->attn_sub_norm_w;
        id<MTLBuffer> fsw = (__bridge id<MTLBuffer>)w->ffn_sub_norm_w;

        // 1. CPU NEON fused Input RMSNorm + Absmax Quantization
        run_cpu_rmsnorm_quant(layer, (const uint16_t *)xb.contents,
                              (const uint16_t *)n1w.contents, seq_q);

        // 2. Whole-machine (or zero-Metal M=1 CPU) BitNet QKV projection
        st = run_proj_hetero_or_cpu(
            layer->h_qkv, seq_q, layer->n_qkv, d->hidden_dim, d->act_mode,
            layer->sc_q_i8, w->qkv_pos, w->qkv_neg, w->qkv_wsum,
            layer->sc_scales, w->qkv_scale, layer->sc_big_f32, pure_cpu_m1,
            &total_gpu_ns, track_gpu);
        if (st != BM_OK) {
            return st;
        }

        // 3, 4 & 5. Attention block:
        // - For decode (seq_q <= 8): 10-core CPU NEON RoPE + Split-KV GQA SDPA
        //   + AttnTranspose/SubLN/Quantize with ZERO Metal command buffer!
        // - For prefill (seq_q > 8): 1 fused GPU CB [qkv_rope_kv ->
        //   bm_sdpa_encode_strided -> attn_transpose_quant]!
        if (seq_q <= BM_TR_BN_CPU_DECODE_MAX_SEQ) {
            run_cpu_qkv_rope_kv(layer, (uint16_t *)k_cache.contents,
                                (uint16_t *)v_cache.contents, seq_q,
                                pos_offset);
            run_cpu_gqa_sdpa_decode(layer, (const uint16_t *)k_cache.contents,
                                    (const uint16_t *)v_cache.contents, seq_q,
                                    pos_offset);
            run_cpu_attn_transpose_quant(
                layer,
                d->has_sub_norm ? (const uint16_t *)asw.contents : NULL, seq_q);
        } else {
            id<MTLCommandBuffer> cb = [layer->queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            encode_qkv_rope_and_kv(layer, enc, k_cache, v_cache, seq_q,
                                   pos_offset);
            [enc endEncoding];

            bm_sdpa_desc sd = make_sdpa_desc(d, seq_q, seq_kv);
            st = bm_sdpa_encode_strided(
                layer->sdpa, (__bridge void *)cb, &sd, d->max_seq_len,
                (__bridge void *)layer->sc_f16_0, (__bridge void *)k_cache,
                (__bridge void *)v_cache, (__bridge void *)layer->sc_f16_1);
            if (st != BM_OK) {
                return st;
            }
            enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            encode_attn_transpose_quant(layer, enc, asw, seq_q);
            [enc endEncoding];

            double attn_gpu_ns = 0.0;
            st = wait_cb_locked(layer, cb,
                                gpu_ns_out != NULL ? &attn_gpu_ns : NULL);
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += attn_gpu_ns;
        }

        // 6. Whole-machine (or zero-Metal M=1 CPU) BitNet O projection
        st = run_proj_hetero_or_cpu(
            layer->h_o, seq_q, d->hidden_dim, d->hidden_dim, d->act_mode,
            layer->sc_q_i8, w->o_pos, w->o_neg, w->o_wsum, layer->sc_scales,
            w->o_scale, layer->sc_f32_h, pure_cpu_m1, &total_gpu_ns, track_gpu);
        if (st != BM_OK) {
            return st;
        }

        // 7. CPU NEON fused Residual + Post-Attention RMSNorm + Quantize
        run_cpu_res_rmsnorm_quant(layer, (const uint16_t *)xb.contents,
                                  (const uint16_t *)n2w.contents, seq_q);

        // 8. Whole-machine (or zero-Metal M=1 CPU) BitNet Gate+Up projection
        st = run_proj_hetero_or_cpu(
            layer->h_gu, seq_q, layer->n_gate_up, d->hidden_dim, d->act_mode,
            layer->sc_q_i8, w->gate_up_pos, w->gate_up_neg, w->gate_up_wsum,
            layer->sc_scales, w->gate_up_scale, layer->sc_big_f32, pure_cpu_m1,
            &total_gpu_ns, track_gpu);
        if (st != BM_OK) {
            return st;
        }

        // 9. Fused SwiGLU + Optional SubLN + Quantize
        const uint64_t ffn_elems = (uint64_t)seq_q * d->intermediate_dim;
        if (seq_q > BM_TR_BN_CPU_DECODE_MAX_SEQ &&
            ffn_elems >= BM_TR_BN_GPU_SWIGLU_MIN_ELEMS) {
            id<MTLCommandBuffer> cb = [layer->queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            encode_swiglu_quant(layer, enc, fsw, seq_q);
            [enc endEncoding];
            double sw_gpu_ns = 0.0;
            st = wait_cb_locked(layer, cb,
                                gpu_ns_out != NULL ? &sw_gpu_ns : NULL);
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += sw_gpu_ns;
        } else {
            run_cpu_swiglu_quant(
                layer,
                d->has_sub_norm ? (const uint16_t *)fsw.contents : NULL, seq_q);
        }

        // 10. Whole-machine (or zero-Metal M=1 CPU) BitNet Down projection
        st = run_proj_hetero_or_cpu(
            layer->h_dn, seq_q, d->hidden_dim, d->intermediate_dim, d->act_mode,
            layer->sc_q_i8, w->down_pos, w->down_neg, w->down_wsum,
            layer->sc_scales, w->down_scale, layer->sc_f32_h, pure_cpu_m1,
            &total_gpu_ns, track_gpu);
        if (st != BM_OK) {
            return st;
        }

        // 11. CPU NEON Final Residual Add: out = res_mid + down_f32
        run_cpu_resadd(layer, (uint16_t *)ob.contents, seq_q);
    }

    if (gpu_ns_out != NULL) {
        *gpu_ns_out = total_gpu_ns;
    }
    return BM_OK;
}

bm_status bm_transformer_bitnet_run(
    bm_transformer_bitnet *layer, const bm_transformer_bitnet_weights *weights,
    void *x_buf, void *k_cache_buf, void *v_cache_buf, void *out_buf,
    uint32_t seq_q, uint32_t pos_offset, bm_transformer_mode mode,
    double *gpu_ns_out)
{
    if (!valid_mode(mode)) {
        return BM_ERR_ARG;
    }
    if (mode == BM_TRANSFORMER_HETERO) {
        bm_status vst =
            validate_operands(layer, weights, x_buf, k_cache_buf, v_cache_buf,
                              out_buf, seq_q, pos_offset, 1);
        if (vst != BM_OK) {
            return vst;
        }
        if (seq_q == 0u) {
            if (gpu_ns_out != NULL) {
                *gpu_ns_out = 0.0;
            }
            return BM_OK;
        }
        pthread_mutex_lock(&layer->lock);
        bm_status st =
            run_hetero_locked(layer, weights, x_buf, k_cache_buf, v_cache_buf,
                              out_buf, seq_q, pos_offset, gpu_ns_out);
        pthread_mutex_unlock(&layer->lock);
        return st;
    }

    bm_status vst = validate_operands(layer, weights, x_buf, k_cache_buf,
                                      v_cache_buf, out_buf, seq_q, pos_offset,
                                      0);
    if (vst != BM_OK) {
        return vst;
    }
    if (seq_q == 0u) {
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = 0.0;
        }
        return BM_OK;
    }

    if (mode == BM_TRANSFORMER_AUTO &&
        should_use_hetero(&layer->desc, seq_q, pos_offset) &&
        validate_operands(layer, weights, x_buf, k_cache_buf, v_cache_buf,
                          out_buf, seq_q, pos_offset, 1) == BM_OK) {
        pthread_mutex_lock(&layer->lock);
        bm_status st =
            run_hetero_locked(layer, weights, x_buf, k_cache_buf, v_cache_buf,
                              out_buf, seq_q, pos_offset, gpu_ns_out);
        pthread_mutex_unlock(&layer->lock);
        return st;
    }

    pthread_mutex_lock(&layer->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [layer->queue commandBuffer];
        if (cb == nil) {
            st = BM_ERR_METAL;
        } else {
            st = encode_gpu_locked(layer, (__bridge void *)cb, weights, x_buf,
                                   k_cache_buf, v_cache_buf, out_buf, seq_q,
                                   pos_offset);
            if (st == BM_OK) {
                st = wait_cb_locked(layer, cb, gpu_ns_out);
            }
        }
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}

// ---------------------------------------------------------------------------
// Paged & Quantized (Int8 / Q4) KV-Cache & Continuous-Batching Layer Path
// ---------------------------------------------------------------------------

static bm_sdpa_paged_desc
make_paged_sdpa_desc(const bm_transformer_bitnet_desc *d,
                     const bm_transformer_bitnet_paged_kv_desc *p)
{
    bm_sdpa_paged_desc sd = {
        .batch = p->batch,
        .heads_q = d->heads_q,
        .heads_kv = d->heads_kv,
        .seq_q = p->seq_q,
        .max_seq_kv = p->max_seq_kv,
        .head_dim = d->head_dim,
        .block_size = p->block_size,
        .num_blocks = p->num_blocks,
        .max_blocks_per_seq = p->max_blocks_per_seq,
        .group_size = p->kv_group_size,
        .scale = 1.0f / sqrtf((float)d->head_dim),
        .causal = (p->seq_q > 1u) ? 1 : 0,
        .dtype = BM_SDPA_F16,
        .kv_format = p->kv_format,
        .has_zeros = p->kv_has_zeros,
    };
    return sd;
}

bm_status bm_transformer_bitnet_paged_kv_desc_check(
    const bm_transformer_bitnet_desc *layer_desc,
    const bm_transformer_bitnet_paged_kv_desc *paged,
    bm_sdpa_paged_plan *plan_out)
{
    bm_status st = bm_transformer_bitnet_desc_check(layer_desc);
    if (st != BM_OK) {
        return st;
    }
    if (paged == NULL) {
        return BM_ERR_ARG;
    }
    if (paged->batch == 0u || paged->seq_q == 0u || paged->seq_q > 16u) {
        return BM_ERR_ARG;
    }
    if (paged->max_seq_kv == 0u ||
        paged->max_seq_kv > layer_desc->max_seq_len) {
        return BM_ERR_ARG;
    }
    if (paged->kv_has_zeros != 0 && paged->kv_has_zeros != 1) {
        return BM_ERR_ARG;
    }
    const uint64_t m64 = (uint64_t)paged->batch * (uint64_t)paged->seq_q;
    if (m64 == 0u || m64 > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    const uint32_t m = (uint32_t)m64;
    const uint32_t n_qkv =
        layer_desc->hidden_dim + 2u * layer_desc->heads_kv * layer_desc->head_dim;
    const uint32_t n_gu = 2u * layer_desc->intermediate_dim;
    const uint32_t big_cols = n_gu > n_qkv ? n_gu : n_qkv;
    const uint32_t max_k = layer_desc->intermediate_dim > layer_desc->hidden_dim
                               ? layer_desc->intermediate_dim
                               : layer_desc->hidden_dim;
    const uint64_t total_heads =
        (uint64_t)layer_desc->heads_q + 2ull * (uint64_t)layer_desc->heads_kv;

    if (total_heads * m64 * (uint64_t)(layer_desc->head_dim >> 3) > UINT32_MAX ||
        (((uint64_t)m * (uint64_t)layer_desc->hidden_dim) >> 3) > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    size_t tmp = 0u;
    if (mul_sz_ovf((size_t)m, (size_t)big_cols, &tmp) ||
        mul_sz_ovf(tmp, sizeof(float), &tmp) ||
        mul_sz_ovf((size_t)m, (size_t)layer_desc->hidden_dim, &tmp) ||
        mul_sz_ovf(tmp, sizeof(float), &tmp) ||
        mul_sz_ovf((size_t)m, (size_t)max_k, &tmp) ||
        mul_sz_ovf((size_t)m, sizeof(float), &tmp)) {
        return BM_ERR_RANGE;
    }

    bm_sdpa_paged_desc sd = make_paged_sdpa_desc(layer_desc, paged);
    return bm_sdpa_paged_plan_make(&sd, plan_out);
}

static bm_status validate_paged_operands(
    const bm_transformer_bitnet *layer, const bm_transformer_bitnet_weights *w,
    const bm_transformer_bitnet_paged_kv_buffers *kv, void *x_buf,
    void *out_buf, const bm_transformer_bitnet_paged_kv_desc *paged,
    bm_sdpa_paged_plan *plan_out)
{
    if (layer == NULL || w == NULL || kv == NULL || paged == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan = {0};
    bm_status st =
        bm_transformer_bitnet_paged_kv_desc_check(&layer->desc, paged, &plan);
    if (st != BM_OK) {
        return st;
    }
    const size_t m = (size_t)paged->batch * (size_t)paged->seq_q;
    const size_t x_b = m * (size_t)layer->desc.hidden_dim * 2u;
    if (!buf_ok(x_buf, x_b, 0) || !buf_ok(out_buf, x_b, 0)) {
        return BM_ERR_ARG;
    }
    if (!buf_ok(kv->k_cache, plan.k_cache_bytes, 0) ||
        !buf_ok(kv->v_cache, plan.v_cache_bytes, 0) ||
        !buf_ok(kv->block_tables, plan.block_table_bytes, 0) ||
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
        if (!buf_ok(kv->k_scales, plan.k_scale_bytes, 0) ||
            !buf_ok(kv->v_scales, plan.v_scale_bytes, 0)) {
            return BM_ERR_ARG;
        }
        if (paged->kv_has_zeros) {
            if (!buf_ok(kv->k_zeros, plan.k_zero_bytes, 0) ||
                !buf_ok(kv->v_zeros, plan.v_zero_bytes, 0)) {
                return BM_ERR_ARG;
            }
        } else if (kv->k_zeros != NULL || kv->v_zeros != NULL) {
            return BM_ERR_ARG;
        }
    }
    st = validate_weights(layer, w, 0);
    if (st != BM_OK) {
        return st;
    }
    if (plan_out != NULL) {
        *plan_out = plan;
    }
    return BM_OK;
}

static void encode_qkv_rope_paged(
    const bm_transformer_bitnet *layer, id<MTLComputeCommandEncoder> enc,
    const bm_transformer_bitnet_paged_kv_buffers *kv,
    const bm_transformer_bitnet_paged_kv_desc *paged, uint32_t ng)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    const uint32_t m = paged->batch * paged->seq_q;
    bn_qkv_rope_paged_params qp = {
        .batch = paged->batch,
        .seq_q = paged->seq_q,
        .max_seq_kv = paged->max_seq_kv,
        .rope_len = layer->rope_filled,
        .block_size = paged->block_size,
        .num_blocks = paged->num_blocks,
        .max_blocks_per_seq = paged->max_blocks_per_seq,
        .hq = d->heads_q,
        .hkv = d->heads_kv,
        .d = d->head_dim,
        .n_qkv = layer->n_qkv,
        .interleaved = (d->rope_layout == BM_ROPE_INTERLEAVED) ? 1u : 0u,
        .group_size = paged->kv_group_size,
        .ng = ng,
        .has_zeros = paged->kv_has_zeros ? 1u : 0u,
        .has_pos_offsets = (kv->pos_offsets != NULL) ? 1u : 0u,
    };
    id<MTLBuffer> pos_b = (kv->pos_offsets != NULL)
                              ? (__bridge id<MTLBuffer>)kv->pos_offsets
                              : layer->dummy_w;

    if (paged->kv_format == BM_SDPA_KV_NATIVE) {
        const uint64_t qtot = (uint64_t)(d->heads_q + 2u * d->heads_kv) * m *
                              (d->head_dim >> 3);
        const uint32_t qtg = qtot < 256u ? 64u : 256u;
        [enc setComputePipelineState:layer->p_qkv_rope_paged_native];
        [enc setBuffer:layer->sc_big_f32 offset:0 atIndex:0];
        [enc setBuffer:layer->sc_f16_0 offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)kv->k_cache offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)kv->v_cache offset:0 atIndex:3];
        [enc setBuffer:layer->cos_tbl offset:0 atIndex:4];
        [enc setBuffer:layer->sin_tbl offset:0 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)kv->block_tables
                offset:0
               atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)kv->seq_lens offset:0 atIndex:7];
        [enc setBuffer:pos_b offset:0 atIndex:8];
        [enc setBytes:&qp length:sizeof qp atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(
                                      (NSUInteger)((qtot + qtg - 1u) / qtg), 1u,
                                      1u)
            threadsPerThreadgroup:MTLSizeMake(qtg, 1u, 1u)];
        return;
    }

    id<MTLBuffer> kz_b = (paged->kv_has_zeros && kv->k_zeros != NULL)
                             ? (__bridge id<MTLBuffer>)kv->k_zeros
                             : layer->dummy_w;
    id<MTLBuffer> vz_b = (paged->kv_has_zeros && kv->v_zeros != NULL)
                             ? (__bridge id<MTLBuffer>)kv->v_zeros
                             : layer->dummy_w;
    const uint64_t total_sgs =
        (uint64_t)m * (uint64_t)(d->heads_q + 2u * d->heads_kv);
    const uint64_t num_tgs = (total_sgs + 3u) / 4u;
    [enc setComputePipelineState:(paged->kv_format == BM_SDPA_KV_I8)
                                     ? layer->p_qkv_rope_paged_i8
                                     : layer->p_qkv_rope_paged_q4];
    [enc setBuffer:layer->sc_big_f32 offset:0 atIndex:0];
    [enc setBuffer:layer->sc_f16_0 offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)kv->k_cache offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)kv->v_cache offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)kv->k_scales offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)kv->v_scales offset:0 atIndex:5];
    [enc setBuffer:kz_b offset:0 atIndex:6];
    [enc setBuffer:vz_b offset:0 atIndex:7];
    [enc setBuffer:layer->cos_tbl offset:0 atIndex:8];
    [enc setBuffer:layer->sin_tbl offset:0 atIndex:9];
    [enc setBuffer:(__bridge id<MTLBuffer>)kv->block_tables offset:0 atIndex:10];
    [enc setBuffer:(__bridge id<MTLBuffer>)kv->seq_lens offset:0 atIndex:11];
    [enc setBuffer:pos_b offset:0 atIndex:12];
    [enc setBytes:&qp length:sizeof qp atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)num_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

static void encode_attn_transpose_quant_batched(
    const bm_transformer_bitnet *layer, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> sub_w, uint32_t batch, uint32_t seq_q)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    const uint32_t m = batch * seq_q;
    // When seq_q == 1, SDPA output [batch, heads_q, 1, head_dim] is already
    // byte-identical to [batch, hidden_dim]. For SubLN, reuse the branchless
    // RMSNorm+Quant kernel directly with zero transpose overhead.
    if (seq_q == 1u && d->has_sub_norm) {
        encode_rmsnorm_quant(layer, enc, layer->sc_f16_1, sub_w, m);
        return;
    }
    const uint32_t nvec = d->hidden_dim >> 3;
    bn_attn_tr_q_batched_params p = {
        .batch = batch,
        .seq_q = seq_q,
        .hq = d->heads_q,
        .d = d->head_dim,
        .dim = d->hidden_dim,
        .nvec = nvec,
        .eps = d->eps,
        .qmax = layer->qmax,
        .has_sub_norm = (uint32_t)d->has_sub_norm,
    };
    const int use_1vec = (nvec <= 1024u);
    const uint32_t tg = use_1vec ? tg_align32(nvec) : 512u;
    [enc setComputePipelineState:use_1vec ? layer->p_attn_tr_q_batched_1vec
                                          : layer->p_attn_tr_q_batched_stream];
    [enc setBuffer:layer->sc_f16_1 offset:0 atIndex:0];
    [enc setBuffer:(d->has_sub_norm && sub_w != nil) ? sub_w : layer->dummy_w
            offset:0
           atIndex:1];
    [enc setBuffer:layer->sc_q_i8 offset:0 atIndex:2];
    [enc setBuffer:layer->sc_scales offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(m, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static uint32_t required_paged_rope_len(
    const bm_transformer_bitnet_desc *d,
    const bm_transformer_bitnet_paged_kv_buffers *kv,
    const bm_transformer_bitnet_paged_kv_desc *paged)
{
    uint32_t need = paged->max_seq_kv;
    if (kv != NULL && kv->pos_offsets != NULL) {
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)kv->pos_offsets;
        if (pb.storageMode == MTLStorageModePrivate || pb.contents == NULL) {
            return d->max_seq_len;
        }
        const uint32_t *po = (const uint32_t *)pb.contents;
        for (uint32_t b = 0u; b < paged->batch; b++) {
            uint64_t end = (uint64_t)po[b] + (uint64_t)paged->seq_q;
            if (end > (uint64_t)d->max_seq_len) {
                end = (uint64_t)d->max_seq_len;
            }
            if ((uint32_t)end > need) {
                need = (uint32_t)end;
            }
        }
    }
    return need;
}

bm_status bm_transformer_bitnet_paged_prepare(
    bm_transformer_bitnet *layer,
    const bm_transformer_bitnet_paged_kv_desc *paged, char *message,
    size_t message_size)
{
    if (layer == NULL || paged == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_transformer_bitnet_paged_kv_desc_check(&layer->desc,
                                                             paged, NULL);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid paged KV descriptor");
        return st;
    }
    const bm_transformer_bitnet_desc *d = &layer->desc;
    const uint32_t m = paged->batch * paged->seq_q;

    pthread_mutex_lock(&layer->lock);
    @autoreleasepool {
        st = ensure_rope_tables(layer, paged->max_seq_kv, message,
                                message_size);
        if (st == BM_OK) {
            st = ensure_scratch(layer, m, message, message_size);
        }
        if (st == BM_OK) {
            bm_sdpa_paged_desc sd = make_paged_sdpa_desc(d, paged);
            st = bm_sdpa_paged_prepare(layer->sdpa, &sd);
            if (st != BM_OK) {
                set_msg(message, message_size, "bm_sdpa_paged_prepare failed");
            }
        }
        if (st == BM_OK) {
            st = bm_gpu_bitnet_prepare(layer->gpu_bitnet, m, layer->n_qkv,
                                       d->hidden_dim, 1, message, message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_bitnet_prepare(layer->gpu_bitnet, m, d->hidden_dim,
                                       d->hidden_dim, 1, message, message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_bitnet_prepare(layer->gpu_bitnet, m, layer->n_gate_up,
                                       d->hidden_dim, 1, message, message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_bitnet_prepare(layer->gpu_bitnet, m, d->hidden_dim,
                                       d->intermediate_dim, 1, message,
                                       message_size);
        }
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}

static bm_status paged_encode_gpu_locked(
    bm_transformer_bitnet *layer, void *command_buffer,
    const bm_transformer_bitnet_weights *weights,
    const bm_transformer_bitnet_paged_kv_buffers *kv, void *x_buf,
    void *out_buf, const bm_transformer_bitnet_paged_kv_desc *paged,
    const bm_sdpa_paged_plan *plan)
{
    const bm_transformer_bitnet_desc *d = &layer->desc;
    const uint32_t m = paged->batch * paged->seq_q;

    @autoreleasepool {
        uint32_t rope_need = required_paged_rope_len(d, kv, paged);
        bm_status st = ensure_rope_tables(layer, rope_need, NULL, 0u);
        if (st == BM_OK) {
            st = ensure_scratch(layer, m, NULL, 0u);
        }
        if (st != BM_OK) {
            return st;
        }

        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

        // 1. Fused Input RMSNorm + Absmax Quantization: x[M, H] -> sc_q_i8
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_rmsnorm_quant(layer, enc, xb,
                             (__bridge id<MTLBuffer>)weights->norm_attn_w, m);
        [enc endEncoding];

        // 2. Fused QKV BitNet projection -> sc_big_f32 [M, n_qkv]
        st = bm_gpu_bitnet_encode(
            layer->gpu_bitnet, command_buffer, m, layer->n_qkv, d->hidden_dim,
            (__bridge void *)layer->sc_q_i8, 0u, weights->qkv_pos, 0u,
            weights->qkv_neg, 0u, (__bridge void *)layer->sc_scales, 0u,
            weights->qkv_scale, (__bridge void *)layer->sc_big_f32, 0u, 1);
        if (st != BM_OK) {
            return st;
        }

        // 3. Fused QKV split + RoPE + paged/quantized KV-cache append
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_qkv_rope_paged(layer, enc, kv, paged, plan->num_groups);
        [enc endEncoding];

        // 4. PagedAttention / Quantized Int8/Q4 FlashDecoding
        bm_sdpa_paged_desc sd = make_paged_sdpa_desc(d, paged);
        bm_sdpa_paged_buffers sb = {
            .q = (__bridge void *)layer->sc_f16_0,
            .k_cache = kv->k_cache,
            .v_cache = kv->v_cache,
            .k_scales = kv->k_scales,
            .v_scales = kv->v_scales,
            .k_zeros = kv->k_zeros,
            .v_zeros = kv->v_zeros,
            .block_tables = kv->block_tables,
            .seq_lens = kv->seq_lens,
            .o = (__bridge void *)layer->sc_f16_1,
        };
        st = bm_sdpa_paged_encode(layer->sdpa, command_buffer, &sd, &sb);
        if (st != BM_OK) {
            return st;
        }

        // 5. Fused Batched Attn Transpose (zero-cost when seq_q == 1 for any
        //    batch >= 1) + Optional SubLN + Absmax Quantization
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_attn_transpose_quant_batched(
            layer, enc, (__bridge id<MTLBuffer>)weights->attn_sub_norm_w,
            paged->batch, paged->seq_q);
        [enc endEncoding];

        // 6. O BitNet projection -> sc_f32_h [M, H]
        st = bm_gpu_bitnet_encode(
            layer->gpu_bitnet, command_buffer, m, d->hidden_dim, d->hidden_dim,
            (__bridge void *)layer->sc_q_i8, 0u, weights->o_pos, 0u,
            weights->o_neg, 0u, (__bridge void *)layer->sc_scales, 0u,
            weights->o_scale, (__bridge void *)layer->sc_f32_h, 0u, 1);
        if (st != BM_OK) {
            return st;
        }

        // 7. Fused Residual (x + o_f32 -> sc_f16_0) + RMSNorm + Quantization
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_res_rmsnorm_quant(layer, enc, xb,
                                 (__bridge id<MTLBuffer>)weights->norm_ffn_w,
                                 m);
        [enc endEncoding];

        // 8. Fused Gate+Up BitNet projection -> sc_big_f32 [M, 2*I]
        st = bm_gpu_bitnet_encode(
            layer->gpu_bitnet, command_buffer, m, layer->n_gate_up,
            d->hidden_dim, (__bridge void *)layer->sc_q_i8, 0u,
            weights->gate_up_pos, 0u, weights->gate_up_neg, 0u,
            (__bridge void *)layer->sc_scales, 0u, weights->gate_up_scale,
            (__bridge void *)layer->sc_big_f32, 0u, 1);
        if (st != BM_OK) {
            return st;
        }

        // 9. Fused SwiGLU + Optional SubLN + Absmax Quantization
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_swiglu_quant(
            layer, enc, (__bridge id<MTLBuffer>)weights->ffn_sub_norm_w, m);
        [enc endEncoding];

        // 10. Down BitNet projection -> sc_f32_h [M, H]
        st = bm_gpu_bitnet_encode(
            layer->gpu_bitnet, command_buffer, m, d->hidden_dim,
            d->intermediate_dim, (__bridge void *)layer->sc_q_i8, 0u,
            weights->down_pos, 0u, weights->down_neg, 0u,
            (__bridge void *)layer->sc_scales, 0u, weights->down_scale,
            (__bridge void *)layer->sc_f32_h, 0u, 1);
        if (st != BM_OK) {
            return st;
        }

        // 11. Final Residual Add: sc_f16_0 (res_mid) + sc_f32_h -> out
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_res_add_f32_to_f16(layer, enc, ob, m);
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_transformer_bitnet_paged_encode(
    bm_transformer_bitnet *layer, void *command_buffer,
    const bm_transformer_bitnet_weights *weights,
    const bm_transformer_bitnet_paged_kv_buffers *kv, void *x_buf,
    void *out_buf, const bm_transformer_bitnet_paged_kv_desc *paged)
{
    if (command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan = {0};
    bm_status st = validate_paged_operands(layer, weights, kv, x_buf, out_buf,
                                           paged, &plan);
    if (st != BM_OK) {
        return st;
    }
    pthread_mutex_lock(&layer->lock);
    st = paged_encode_gpu_locked(layer, command_buffer, weights, kv, x_buf,
                                 out_buf, paged, &plan);
    pthread_mutex_unlock(&layer->lock);
    return st;
}

bm_status bm_transformer_bitnet_paged_run(
    bm_transformer_bitnet *layer, const bm_transformer_bitnet_weights *weights,
    const bm_transformer_bitnet_paged_kv_buffers *kv, void *x_buf,
    void *out_buf, const bm_transformer_bitnet_paged_kv_desc *paged,
    double *gpu_ns_out)
{
    bm_sdpa_paged_plan plan = {0};
    bm_status st = validate_paged_operands(layer, weights, kv, x_buf, out_buf,
                                           paged, &plan);
    if (st != BM_OK) {
        return st;
    }
    pthread_mutex_lock(&layer->lock);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [layer->queue commandBuffer];
        if (cb == nil) {
            st = BM_ERR_METAL;
        } else {
            st = paged_encode_gpu_locked(layer, (__bridge void *)cb, weights,
                                         kv, x_buf, out_buf, paged, &plan);
            if (st == BM_OK) {
                st = wait_cb_locked(layer, cb, gpu_ns_out);
            }
        }
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}
