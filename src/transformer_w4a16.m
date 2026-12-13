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

#include <baremetal/timing.h>
#include <baremetal/transformer.h>

#include "linalg_pool.h"

#define BM_TR_HETERO_MIN_SEQ 384u
#define BM_TR_HETERO_MIN_FLOPS 1.0e10
#define BM_TR_GPU_SWIGLU_MIN_ELEMS 262144ull
#define BM_TR_CPU_PAR_BYTES 131072u
#define BM_TR_SPIN_NS 2000000ull
#define BM_TR_TIMEOUT_MS 60000

typedef struct tr_qkv_rope_params {
    uint32_t seq_q;
    uint32_t pos_offset;
    uint32_t max_seq_len;
    uint32_t hq;
    uint32_t hkv;
    uint32_t d;
    uint32_t n_qkv;
    uint32_t interleaved;
} tr_qkv_rope_params;

typedef struct tr_attn_tr_params {
    uint32_t hq;
    uint32_t seq_q;
    uint32_t d;
} tr_attn_tr_params;

typedef struct tr_swiglu_2d_params {
    uint32_t rows;
    uint32_t inter;
} tr_swiglu_2d_params;

typedef struct tr_qkv_rope_paged_params {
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
} tr_qkv_rope_paged_params;

typedef struct tr_attn_tr_batched_params {
    uint32_t batch;
    uint32_t hq;
    uint32_t seq_q;
    uint32_t d;
} tr_attn_tr_batched_params;

struct bm_transformer_w4a16 {
    bm_transformer_w4a16_desc desc;
    uint32_t n_qkv;
    uint32_t n_gate_up;
    double *inv_freq;
    pthread_mutex_t lock;
    int lock_init;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal_val;
    id<MTLBuffer> dummy_buf;

    bm_gpu_qgemm *gpu_qgemm;
    bm_sdpa_engine *sdpa;
    bm_gpu_mlops *mlops;

    id<MTLComputePipelineState> p_qkv_rope;
    id<MTLComputePipelineState> p_qkv_rope_paged_native;
    id<MTLComputePipelineState> p_qkv_rope_paged_i8;
    id<MTLComputePipelineState> p_qkv_rope_paged_q4;
    id<MTLComputePipelineState> p_attn_tr;
    id<MTLComputePipelineState> p_attn_tr_batched;
    id<MTLComputePipelineState> p_swiglu_2d;
    id<MTLComputePipelineState> p_res_add;

    // Precomputed float32 RoPE cos/sin tables of shape [rope_cap, head_dim/2].
    id<MTLBuffer> cos_tbl;
    id<MTLBuffer> sin_tbl;
    uint32_t rope_cap;
    uint32_t rope_filled;

    // Shared scratch buffers sized for >= scratch_seq_q tokens.
    uint32_t scratch_seq_q;
    id<MTLBuffer> sc_big_a; // [seq_q, max(n_qkv, n_gate_up)] FP16
    id<MTLBuffer> sc_big_b; // [seq_q, intermediate_dim] FP16
    id<MTLBuffer> sc_act0;  // [seq_q, hidden_dim] FP16
    id<MTLBuffer> sc_act1;  // [seq_q, hidden_dim] FP16
    id<MTLBuffer> sc_act2;  // [seq_q, hidden_dim] FP16

    // Cached whole-machine hetero W4A16 engines for hetero_seq_q tokens.
    uint32_t hetero_seq_q;
    bm_qgemm_hetero *h_qkv;
    bm_qgemm_hetero *h_o;
    bm_qgemm_hetero *h_gu;
    bm_qgemm_hetero *h_dn;
};

static const char transformer_glue_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct tr_qkv_rope_params {\n"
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
    "struct tr_attn_tr_params {\n"
    "    uint hq;\n"
    "    uint seq_q;\n"
    "    uint d;\n"
    "};\n"
    "\n"
    "struct tr_swiglu_2d_params {\n"
    "    uint rows;\n"
    "    uint inter;\n"
    "};\n"
    "\n"
    "kernel void tr_qkv_rope_kv(\n"
    "    device const half *qkv [[buffer(0)]],\n"
    "    device half *q_out [[buffer(1)]],\n"
    "    device half *k_cache [[buffer(2)]],\n"
    "    device half *v_cache [[buffer(3)]],\n"
    "    device const float *cos_tbl [[buffer(4)]],\n"
    "    device const float *sin_tbl [[buffer(5)]],\n"
    "    constant tr_qkv_rope_params &p [[buffer(6)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint d8 = p.d >> 3;\n"
    "    uint total_heads = p.hq + 2u * p.hkv;\n"
    "    ulong total = ulong(total_heads) * ulong(p.seq_q) * ulong(d8);\n"
    "    if (ulong(gid) >= total) {\n"
    "        return;\n"
    "    }\n"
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
    "            float4 x0 = float4(*(device const half4 *)(qkv + src_base + j));\n"
    "            float4 x1 = float4(*(device const half4 *)(qkv + src_base + half_d + j));\n"
    "            *(device half4 *)(q_out + dst_base + j) = half4(x0 * cv - x1 * sv);\n"
    "            *(device half4 *)(q_out + dst_base + half_d + j) = half4(x1 * cv + x0 * sv);\n"
    "        } else {\n"
    "            vec<half, 8> xv = *(device const vec<half, 8> *)(qkv + src_base + (j << 1));\n"
    "            float4 x0 = float4(xv[0], xv[2], xv[4], xv[6]);\n"
    "            float4 x1 = float4(xv[1], xv[3], xv[5], xv[7]);\n"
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
    "            float4 x0 = float4(*(device const half4 *)(qkv + src_base + j));\n"
    "            float4 x1 = float4(*(device const half4 *)(qkv + src_base + half_d + j));\n"
    "            *(device half4 *)(k_cache + dst_cache + j) = half4(x0 * cv - x1 * sv);\n"
    "            *(device half4 *)(k_cache + dst_cache + half_d + j) = half4(x1 * cv + x0 * sv);\n"
    "        } else {\n"
    "            vec<half, 8> xv = *(device const vec<half, 8> *)(qkv + src_base + (j << 1));\n"
    "            float4 x0 = float4(xv[0], xv[2], xv[4], xv[6]);\n"
    "            float4 x1 = float4(xv[1], xv[3], xv[5], xv[7]);\n"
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
    "        *(device vec<half, 8> *)(v_cache + dst_cache) =\n"
    "            *(device const vec<half, 8> *)(qkv + src_off);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void tr_attn_transpose(\n"
    "    device const half *src [[buffer(0)]],\n"
    "    device half *dst [[buffer(1)]],\n"
    "    constant tr_attn_tr_params &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint d8 = p.d >> 3;\n"
    "    ulong total = ulong(p.hq) * ulong(p.seq_q) * ulong(d8);\n"
    "    if (ulong(gid) >= total) {\n"
    "        return;\n"
    "    }\n"
    "    uint v8 = gid % d8;\n"
    "    uint tmp = gid / d8;\n"
    "    uint s = tmp % p.seq_q;\n"
    "    uint h = tmp / p.seq_q;\n"
    "    uint off = v8 << 3;\n"
    "    ulong src_off = (ulong(h) * p.seq_q + s) * p.d + off;\n"
    "    ulong dst_off = ulong(s) * (ulong(p.hq) * p.d) + ulong(h) * p.d + off;\n"
    "    *(device vec<half, 8> *)(dst + dst_off) =\n"
    "        *(device const vec<half, 8> *)(src + src_off);\n"
    "}\n"
    "\n"
    "kernel void tr_swiglu_2d(\n"
    "    device const half *gate_up [[buffer(0)]],\n"
    "    device half *out [[buffer(1)]],\n"
    "    constant tr_swiglu_2d_params &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint i8 = p.inter >> 3;\n"
    "    ulong total = ulong(p.rows) * ulong(i8);\n"
    "    if (ulong(gid) >= total) {\n"
    "        return;\n"
    "    }\n"
    "    uint r = gid / i8;\n"
    "    uint c = (gid - r * i8) << 3;\n"
    "    ulong row_in = ulong(r) * (2ul * ulong(p.inter));\n"
    "    vec<half, 8> gv = *(device const vec<half, 8> *)(gate_up + row_in + c);\n"
    "    vec<half, 8> uv =\n"
    "        *(device const vec<half, 8> *)(gate_up + row_in + p.inter + c);\n"
    "    float4 g0 = float4(gv[0], gv[1], gv[2], gv[3]);\n"
    "    float4 g1 = float4(gv[4], gv[5], gv[6], gv[7]);\n"
    "    float4 u0 = float4(uv[0], uv[1], uv[2], uv[3]);\n"
    "    float4 u1 = float4(uv[4], uv[5], uv[6], uv[7]);\n"
    "    constexpr float LOG2E = 1.44269504088896340736f;\n"
    "    float4 y0 = (g0 / (1.0f + exp2(-g0 * LOG2E))) * u0;\n"
    "    float4 y1 = (g1 / (1.0f + exp2(-g1 * LOG2E))) * u1;\n"
    "    *(device vec<half, 8> *)(out + ulong(r) * p.inter + c) =\n"
    "        vec<half, 8>(half(y0.x), half(y0.y), half(y0.z), half(y0.w),\n"
    "                     half(y1.x), half(y1.y), half(y1.z), half(y1.w));\n"
    "}\n"
    "\n"
    "kernel void tr_res_add_f16(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const half *b [[buffer(1)]],\n"
    "    device half *out [[buffer(2)]],\n"
    "    constant ulong &nvec [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (ulong(gid) >= nvec) {\n"
    "        return;\n"
    "    }\n"
    "    vec<half, 8> av = ((device const vec<half, 8> *)a)[gid];\n"
    "    vec<half, 8> bv = ((device const vec<half, 8> *)b)[gid];\n"
    "    float4 y0 = float4(av[0], av[1], av[2], av[3]) +\n"
    "                float4(bv[0], bv[1], bv[2], bv[3]);\n"
    "    float4 y1 = float4(av[4], av[5], av[6], av[7]) +\n"
    "                float4(bv[4], bv[5], bv[6], bv[7]);\n"
    "    ((device vec<half, 8> *)out)[gid] =\n"
    "        vec<half, 8>(half(y0.x), half(y0.y), half(y0.z), half(y0.w),\n"
    "                     half(y1.x), half(y1.y), half(y1.z), half(y1.w));\n"
    "}\n"
    "\n"
    "struct tr_qkv_rope_paged_params {\n"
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
    "struct tr_attn_tr_batched_params {\n"
    "    uint batch;\n"
    "    uint hq;\n"
    "    uint seq_q;\n"
    "    uint d;\n"
    "};\n"
    "\n"
    "static inline uint tr_resolve_rope_pos(\n"
    "    uint b, uint qi, int kv_pos_i,\n"
    "    device const uint *pos_offsets,\n"
    "    constant tr_qkv_rope_paged_params &p)\n"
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
    "static inline float tr_load_kv_elem_f32(\n"
    "    device const half *qkv,\n"
    "    device const float *cos_tbl,\n"
    "    device const float *sin_tbl,\n"
    "    ulong src_base, ulong toff, uint d_idx, uint half_d,\n"
    "    bool is_k, uint interleaved)\n"
    "{\n"
    "    if (!is_k) {\n"
    "        return float(qkv[src_base + d_idx]);\n"
    "    }\n"
    "    if (interleaved == 0u) {\n"
    "        bool upper = (d_idx >= half_d);\n"
    "        uint j = upper ? (d_idx - half_d) : d_idx;\n"
    "        float x0 = float(qkv[src_base + j]);\n"
    "        float x1 = float(qkv[src_base + half_d + j]);\n"
    "        float cv = cos_tbl[toff + j];\n"
    "        float sv = sin_tbl[toff + j];\n"
    "        half h = upper ? half(x1 * cv + x0 * sv) : half(x0 * cv - x1 * sv);\n"
    "        return float(h);\n"
    "    }\n"
    "    uint j = d_idx >> 1;\n"
    "    bool odd = (d_idx & 1u) != 0u;\n"
    "    float x0 = float(qkv[src_base + (j << 1)]);\n"
    "    float x1 = float(qkv[src_base + (j << 1) + 1u]);\n"
    "    float cv = cos_tbl[toff + j];\n"
    "    float sv = sin_tbl[toff + j];\n"
    "    half h = odd ? half(x1 * cv + x0 * sv) : half(x0 * cv - x1 * sv);\n"
    "    return float(h);\n"
    "}\n"
    "\n"
    "static inline void tr_write_q_rope_sg(\n"
    "    device const half *qkv,\n"
    "    device half *q_out,\n"
    "    device const float *cos_tbl,\n"
    "    device const float *sin_tbl,\n"
    "    uint m, uint b, uint qi, uint hh, uint rope_pos,\n"
    "    constant tr_qkv_rope_paged_params &p, uint lid)\n"
    "{\n"
    "    uint half_d = p.d >> 1;\n"
    "    ulong src_base = ulong(m) * p.n_qkv + ulong(hh) * p.d;\n"
    "    ulong dst_base = ((ulong(b) * p.hq + hh) * p.seq_q + qi) * p.d;\n"
    "    ulong toff = ulong(rope_pos) * half_d;\n"
    "    for (uint j = lid; j < half_d; j += 32u) {\n"
    "        float cv = cos_tbl[toff + j];\n"
    "        float sv = sin_tbl[toff + j];\n"
    "        if (p.interleaved == 0u) {\n"
    "            float x0 = float(qkv[src_base + j]);\n"
    "            float x1 = float(qkv[src_base + half_d + j]);\n"
    "            q_out[dst_base + j] = half(x0 * cv - x1 * sv);\n"
    "            q_out[dst_base + half_d + j] = half(x1 * cv + x0 * sv);\n"
    "        } else {\n"
    "            float x0 = float(qkv[src_base + (j << 1)]);\n"
    "            float x1 = float(qkv[src_base + (j << 1) + 1u]);\n"
    "            q_out[dst_base + (j << 1)] = half(x0 * cv - x1 * sv);\n"
    "            q_out[dst_base + (j << 1) + 1u] = half(x1 * cv + x0 * sv);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void tr_qkv_rope_paged_native(\n"
    "    device const half *qkv [[buffer(0)]],\n"
    "    device half *q_out [[buffer(1)]],\n"
    "    device half *k_cache [[buffer(2)]],\n"
    "    device half *v_cache [[buffer(3)]],\n"
    "    device const float *cos_tbl [[buffer(4)]],\n"
    "    device const float *sin_tbl [[buffer(5)]],\n"
    "    device const uint *block_tables [[buffer(6)]],\n"
    "    device const uint *seq_lens [[buffer(7)]],\n"
    "    device const uint *pos_offsets [[buffer(8)]],\n"
    "    constant tr_qkv_rope_paged_params &p [[buffer(9)]],\n"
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
    "        uint rpos = tr_resolve_rope_pos(b, qi, kv_pos_i, pos_offsets, p);\n"
    "        ulong src_base = ulong(m) * p.n_qkv + ulong(hh) * p.d;\n"
    "        ulong dst_base = ((ulong(b) * p.hq + hh) * p.seq_q + qi) * p.d;\n"
    "        uint j = v8 << 2;\n"
    "        ulong toff = ulong(rpos) * half_d + j;\n"
    "        float4 cv = *(device const float4 *)(cos_tbl + toff);\n"
    "        float4 sv = *(device const float4 *)(sin_tbl + toff);\n"
    "        if (p.interleaved == 0u) {\n"
    "            float4 x0 = float4(*(device const half4 *)(qkv + src_base + j));\n"
    "            float4 x1 = float4(*(device const half4 *)(qkv + src_base + half_d + j));\n"
    "            *(device half4 *)(q_out + dst_base + j) = half4(x0 * cv - x1 * sv);\n"
    "            *(device half4 *)(q_out + dst_base + half_d + j) = half4(x1 * cv + x0 * sv);\n"
    "        } else {\n"
    "            vec<half, 8> xv = *(device const vec<half, 8> *)(qkv + src_base + (j << 1));\n"
    "            float4 x0 = float4(xv[0], xv[2], xv[4], xv[6]);\n"
    "            float4 x1 = float4(xv[1], xv[3], xv[5], xv[7]);\n"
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
    "        uint rpos = tr_resolve_rope_pos(b, qi, kv_pos_i, pos_offsets, p);\n"
    "        ulong src_base = ulong(m) * p.n_qkv + ulong(p.hq + kh) * p.d;\n"
    "        ulong dst_cache = ((ulong(pb) * p.hkv + kh) * p.block_size + slot) * p.d;\n"
    "        uint j = v8 << 2;\n"
    "        ulong toff = ulong(rpos) * half_d + j;\n"
    "        float4 cv = *(device const float4 *)(cos_tbl + toff);\n"
    "        float4 sv = *(device const float4 *)(sin_tbl + toff);\n"
    "        if (p.interleaved == 0u) {\n"
    "            float4 x0 = float4(*(device const half4 *)(qkv + src_base + j));\n"
    "            float4 x1 = float4(*(device const half4 *)(qkv + src_base + half_d + j));\n"
    "            *(device half4 *)(k_cache + dst_cache + j) = half4(x0 * cv - x1 * sv);\n"
    "            *(device half4 *)(k_cache + dst_cache + half_d + j) = half4(x1 * cv + x0 * sv);\n"
    "        } else {\n"
    "            vec<half, 8> xv = *(device const vec<half, 8> *)(qkv + src_base + (j << 1));\n"
    "            float4 x0 = float4(xv[0], xv[2], xv[4], xv[6]);\n"
    "            float4 x1 = float4(xv[1], xv[3], xv[5], xv[7]);\n"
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
    "        *(device vec<half, 8> *)(v_cache + dst_cache) =\n"
    "            *(device const vec<half, 8> *)(qkv + src_off);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void tr_qkv_rope_paged_i8(\n"
    "    device const half *qkv [[buffer(0)]],\n"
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
    "    constant tr_qkv_rope_paged_params &p [[buffer(13)]],\n"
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
    "    uint rpos = tr_resolve_rope_pos(b, qi, kv_pos_i, pos_offsets, p);\n"
    "\n"
    "    if (hh < p.hq) {\n"
    "        tr_write_q_rope_sg(qkv, q_out, cos_tbl, sin_tbl, m, b, qi, hh, rpos, p, lid);\n"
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
    "        float v0 = tr_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                       c0 + lid, half_d, is_k, p.interleaved);\n"
    "        float v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;\n"
    "        if (chunks >= 2u) {\n"
    "            v1 = tr_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                     c0 + 32u + lid, half_d, is_k, p.interleaved);\n"
    "        }\n"
    "        if (chunks == 4u) {\n"
    "            v2 = tr_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                     c0 + 64u + lid, half_d, is_k, p.interleaved);\n"
    "            v3 = tr_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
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
    "static inline void tr_pack_q4_chunk(device uchar *qrow, uint base_d,\n"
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
    "kernel void tr_qkv_rope_paged_q4(\n"
    "    device const half *qkv [[buffer(0)]],\n"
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
    "    constant tr_qkv_rope_paged_params &p [[buffer(13)]],\n"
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
    "    uint rpos = tr_resolve_rope_pos(b, qi, kv_pos_i, pos_offsets, p);\n"
    "\n"
    "    if (hh < p.hq) {\n"
    "        tr_write_q_rope_sg(qkv, q_out, cos_tbl, sin_tbl, m, b, qi, hh, rpos, p, lid);\n"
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
    "        float v0 = tr_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                       c0 + lid, half_d, is_k, p.interleaved);\n"
    "        float v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;\n"
    "        if (chunks >= 2u) {\n"
    "            v1 = tr_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                     c0 + 32u + lid, half_d, is_k, p.interleaved);\n"
    "        }\n"
    "        if (chunks == 4u) {\n"
    "            v2 = tr_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
    "                                     c0 + 64u + lid, half_d, is_k, p.interleaved);\n"
    "            v3 = tr_load_kv_elem_f32(qkv, cos_tbl, sin_tbl, src_base, toff,\n"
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
    "        tr_pack_q4_chunk(qrow, c0, lid, v0, inv, z);\n"
    "        if (chunks >= 2u) {\n"
    "            tr_pack_q4_chunk(qrow, c0 + 32u, lid, v1, inv, z);\n"
    "        }\n"
    "        if (chunks == 4u) {\n"
    "            tr_pack_q4_chunk(qrow, c0 + 64u, lid, v2, inv, z);\n"
    "            tr_pack_q4_chunk(qrow, c0 + 96u, lid, v3, inv, z);\n"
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
    "kernel void tr_attn_transpose_batched(\n"
    "    device const half *src [[buffer(0)]],\n"
    "    device half *dst [[buffer(1)]],\n"
    "    constant tr_attn_tr_batched_params &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint d8 = p.d >> 3;\n"
    "    ulong total = ulong(p.batch) * ulong(p.hq) * ulong(p.seq_q) * ulong(d8);\n"
    "    if (ulong(gid) >= total) {\n"
    "        return;\n"
    "    }\n"
    "    uint v8 = gid % d8;\n"
    "    uint tmp = gid / d8;\n"
    "    uint s = tmp % p.seq_q;\n"
    "    tmp /= p.seq_q;\n"
    "    uint h = tmp % p.hq;\n"
    "    uint b = tmp / p.hq;\n"
    "    uint off = v8 << 3;\n"
    "    ulong src_off = ((ulong(b) * p.hq + h) * p.seq_q + s) * p.d + off;\n"
    "    ulong dst_off = (ulong(b) * p.seq_q + s) * (ulong(p.hq) * p.d) + ulong(h) * p.d + off;\n"
    "    *(device vec<half, 8> *)(dst + dst_off) =\n"
    "        *(device const vec<half, 8> *)(src + src_off);\n"
    "}\n";

static pthread_once_t tr_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t tr_pcores = 1u;

static void detect_tr_pcores(void)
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
    tr_pcores = c;
}

static uint32_t get_tr_pcores(void)
{
    pthread_once(&tr_pcores_once, detect_tr_pcores);
    return tr_pcores;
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

static int should_use_hetero(const bm_transformer_w4a16_desc *d, uint32_t seq_q)
{
    if (seq_q < BM_TR_HETERO_MIN_SEQ) {
        return 0;
    }
    double h = (double)d->hidden_dim;
    double inter = (double)d->intermediate_dim;
    double n_qkv = h + 2.0 * (double)d->heads_kv * (double)d->head_dim;
    double flops = 2.0 * (double)seq_q * (h * n_qkv + h * h + 3.0 * h * inter);
    return flops >= BM_TR_HETERO_MIN_FLOPS;
}

bm_status bm_transformer_w4a16_desc_check(const bm_transformer_w4a16_desc *desc)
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
    if (!bm_qgemm_group_size_valid(desc->group_size)) {
        return BM_ERR_ARG;
    }
    if ((desc->hidden_dim % desc->group_size) != 0u ||
        (desc->intermediate_dim % desc->group_size) != 0u) {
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
    if (desc->has_zeros != 0 && desc->has_zeros != 1) {
        return BM_ERR_ARG;
    }

    uint64_t kv_dim = (uint64_t)desc->heads_kv * (uint64_t)desc->head_dim;
    uint64_t n_qkv = (uint64_t)desc->hidden_dim + 2ull * kv_dim;
    uint64_t n_gu = 2ull * (uint64_t)desc->intermediate_dim;
    if (n_qkv > UINT32_MAX || n_gu > UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    size_t kv_bytes = 0u, rope_bytes = 0u, s_bytes = 0u;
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

    const size_t h = desc->hidden_dim;
    const size_t inter = desc->intermediate_dim;
    const uint32_t gs = desc->group_size;
    size_t sc_qkv = bm_qgemm_scales_count((size_t)n_qkv, h, gs);
    size_t sc_o = bm_qgemm_scales_count(h, h, gs);
    size_t sc_gu = bm_qgemm_scales_count((size_t)n_gu, h, gs);
    size_t sc_dn = bm_qgemm_scales_count(h, inter, gs);
    if (bm_qgemm_w_bytes((size_t)n_qkv, h) == 0u ||
        bm_qgemm_w_bytes(h, h) == 0u ||
        bm_qgemm_w_bytes((size_t)n_gu, h) == 0u ||
        bm_qgemm_w_bytes(h, inter) == 0u || sc_qkv == 0u || sc_o == 0u ||
        sc_gu == 0u || sc_dn == 0u || mul_sz_ovf(sc_qkv, 2u, &s_bytes) ||
        mul_sz_ovf(sc_o, 2u, &s_bytes) || mul_sz_ovf(sc_gu, 2u, &s_bytes) ||
        mul_sz_ovf(sc_dn, 2u, &s_bytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_transformer_w4a16_concat_weights(
    uint32_t n_a, uint32_t n_b, uint32_t k, uint32_t group_size,
    const uint8_t *w_a, const uint16_t *s_a, const uint8_t *z_a,
    const uint8_t *w_b, const uint16_t *s_b, const uint8_t *z_b,
    uint8_t *w_out, uint16_t *s_out, uint8_t *z_out)
{
    if (n_a == 0u || n_b == 0u || k == 0u ||
        !bm_qgemm_group_size_valid(group_size) || (k % group_size) != 0u) {
        return BM_ERR_ARG;
    }
    if (w_a == NULL || s_a == NULL || w_b == NULL || s_b == NULL ||
        w_out == NULL || s_out == NULL) {
        return BM_ERR_ARG;
    }
    const int has_z = (z_a != NULL || z_b != NULL || z_out != NULL);
    if (has_z && (z_a == NULL || z_b == NULL || z_out == NULL)) {
        return BM_ERR_ARG;
    }
    uint64_t n_tot64 = (uint64_t)n_a + (uint64_t)n_b;
    if (n_tot64 > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    const size_t n_tot = (size_t)n_tot64;
    const size_t wb_tot = bm_qgemm_w_bytes(n_tot, k);
    const size_t sc_tot = bm_qgemm_scales_count(n_tot, k, group_size);
    size_t sb_tot = 0u;
    if (wb_tot == 0u || sc_tot == 0u || mul_sz_ovf(sc_tot, 2u, &sb_tot)) {
        return BM_ERR_RANGE;
    }
    const size_t wb_a = bm_qgemm_w_bytes(n_a, k);
    const size_t wb_b = bm_qgemm_w_bytes(n_b, k);
    const size_t cnt_a = bm_qgemm_scales_count(n_a, k, group_size);
    const size_t cnt_b = bm_qgemm_scales_count(n_b, k, group_size);
    const size_t sb_a = cnt_a * 2u;
    const size_t sb_b = cnt_b * 2u;
    if (ptr_ranges_overlap(w_out, wb_tot, w_a, wb_a) ||
        ptr_ranges_overlap(w_out, wb_tot, w_b, wb_b) ||
        ptr_ranges_overlap(s_out, sb_tot, s_a, sb_a) ||
        ptr_ranges_overlap(s_out, sb_tot, s_b, sb_b)) {
        return BM_ERR_ARG;
    }
    if (has_z) {
        const size_t zb_tot = bm_qgemm_zeros_bytes(n_tot, k, group_size);
        const size_t zb_a = bm_qgemm_zeros_bytes(n_a, k, group_size);
        const size_t zb_b = bm_qgemm_zeros_bytes(n_b, k, group_size);
        if (ptr_ranges_overlap(z_out, zb_tot, z_a, zb_a) ||
            ptr_ranges_overlap(z_out, zb_tot, z_b, zb_b)) {
            return BM_ERR_ARG;
        }
    }

    memcpy(w_out, w_a, wb_a);
    memcpy(w_out + wb_a, w_b, wb_b);
    memcpy(s_out, s_a, sb_a);
    memcpy(s_out + cnt_a, s_b, sb_b);

    if (has_z) {
        const size_t half_a = cnt_a >> 1;
        const size_t half_b = cnt_b >> 1;
        if ((cnt_a & 1u) == 0u) {
            memcpy(z_out, z_a, half_a);
            memcpy(z_out + half_a, z_b, (cnt_b + 1u) >> 1);
            if ((cnt_b & 1u) != 0u) {
                z_out[half_a + half_b] &= 0x0Fu;
            }
        } else {
            memcpy(z_out, z_a, half_a);
            uint8_t carry = (uint8_t)(z_a[half_a] & 0x0Fu);
            for (size_t i = 0u; i < half_b; i++) {
                uint8_t b = z_b[i];
                z_out[half_a + i] = (uint8_t)(carry | ((b & 0x0Fu) << 4));
                carry = (uint8_t)((b >> 4) & 0x0Fu);
            }
            if ((cnt_b & 1u) != 0u) {
                uint8_t last_b = (uint8_t)(z_b[half_b] & 0x0Fu);
                z_out[half_a + half_b] = (uint8_t)(carry | (last_b << 4));
            } else {
                z_out[half_a + half_b] = carry;
            }
        }
    }
    return BM_OK;
}

static void free_hetero_engines(bm_transformer_w4a16 *layer)
{
    bm_qgemm_hetero_free(layer->h_qkv);
    bm_qgemm_hetero_free(layer->h_o);
    bm_qgemm_hetero_free(layer->h_gu);
    bm_qgemm_hetero_free(layer->h_dn);
    layer->h_qkv = NULL;
    layer->h_o = NULL;
    layer->h_gu = NULL;
    layer->h_dn = NULL;
    layer->hetero_seq_q = 0u;
}

static bm_status ensure_rope_tables(bm_transformer_w4a16 *layer,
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

static bm_status ensure_scratch(bm_transformer_w4a16 *layer, uint32_t seq_q,
                                char *message, size_t message_size)
{
    const bm_transformer_w4a16_desc *d = &layer->desc;
    if (seq_q > layer->scratch_seq_q) {
        const uint32_t big_cols =
            layer->n_gate_up > layer->n_qkv ? layer->n_gate_up : layer->n_qkv;
        size_t big_a_b = 0u, big_b_b = 0u, act_b = 0u;
        if (mul_sz_ovf((size_t)seq_q, (size_t)big_cols, &big_a_b) ||
            mul_sz_ovf(big_a_b, 2u, &big_a_b) ||
            mul_sz_ovf((size_t)seq_q, (size_t)d->intermediate_dim, &big_b_b) ||
            mul_sz_ovf(big_b_b, 2u, &big_b_b) ||
            mul_sz_ovf((size_t)seq_q, (size_t)d->hidden_dim, &act_b) ||
            mul_sz_ovf(act_b, 2u, &act_b)) {
            set_msg(message, message_size, "scratch byte overflow");
            return BM_ERR_RANGE;
        }
        id<MTLBuffer> ba =
            [layer->device newBufferWithLength:big_a_b
                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb =
            [layer->device newBufferWithLength:big_b_b
                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> a0 =
            [layer->device newBufferWithLength:act_b
                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> a1 =
            [layer->device newBufferWithLength:act_b
                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> a2 =
            [layer->device newBufferWithLength:act_b
                                       options:MTLResourceStorageModeShared];
        if (!ba || !bb || !a0 || !a1 || !a2) {
            set_msg(message, message_size, "cannot allocate scratch buffers");
            return BM_ERR_MEMORY;
        }
        layer->sc_big_a = ba;
        layer->sc_big_b = bb;
        layer->sc_act0 = a0;
        layer->sc_act1 = a1;
        layer->sc_act2 = a2;
        layer->scratch_seq_q = seq_q;
    }
    return BM_OK;
}

static bm_status ensure_hetero_engines(bm_transformer_w4a16 *layer,
                                       uint32_t seq_q, char *message,
                                       size_t message_size)
{
    if (layer->hetero_seq_q == seq_q && layer->h_qkv != NULL &&
        layer->h_o != NULL && layer->h_gu != NULL && layer->h_dn != NULL) {
        return BM_OK;
    }
    free_hetero_engines(layer);
    const bm_transformer_w4a16_desc *d = &layer->desc;
    bm_status st = bm_qgemm_hetero_create(
        layer->device, layer->queue, seq_q, layer->n_qkv, d->hidden_dim,
        d->group_size, d->has_zeros, &layer->h_qkv, message, message_size);
    if (st == BM_OK) {
        st = bm_qgemm_hetero_create(layer->device, layer->queue, seq_q,
                                    d->hidden_dim, d->hidden_dim, d->group_size,
                                    d->has_zeros, &layer->h_o, message,
                                    message_size);
    }
    if (st == BM_OK) {
        st = bm_qgemm_hetero_create(layer->device, layer->queue, seq_q,
                                    layer->n_gate_up, d->hidden_dim,
                                    d->group_size, d->has_zeros, &layer->h_gu,
                                    message, message_size);
    }
    if (st == BM_OK) {
        st = bm_qgemm_hetero_create(layer->device, layer->queue, seq_q,
                                    d->hidden_dim, d->intermediate_dim,
                                    d->group_size, d->has_zeros, &layer->h_dn,
                                    message, message_size);
    }
    if (st != BM_OK) {
        free_hetero_engines(layer);
        return st;
    }
    layer->hetero_seq_q = seq_q;
    return BM_OK;
}

static bm_sdpa_desc make_sdpa_desc(const bm_transformer_w4a16_desc *d,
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

bm_status bm_transformer_w4a16_create(void *device, void *queue,
                                      const bm_transformer_w4a16_desc *desc,
                                      bm_transformer_w4a16 **out, char *message,
                                      size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_status st = bm_transformer_w4a16_desc_check(desc);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid transformer layer descriptor");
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

        bm_transformer_w4a16 *layer = calloc(1, sizeof *layer);
        if (layer == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        if (pthread_mutex_init(&layer->lock, NULL) != 0) {
            free(layer);
            set_msg(message, message_size, "cannot initialize mutex");
            return BM_ERR_MEMORY;
        }
        layer->lock_init = 1;
        layer->desc = *desc;
        layer->n_qkv = desc->hidden_dim + 2u * desc->heads_kv * desc->head_dim;
        layer->n_gate_up = 2u * desc->intermediate_dim;
        layer->device = dev;
        layer->queue = q;
        layer->event = ev;
        layer->dummy_buf =
            [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
        if (layer->dummy_buf == nil) {
            bm_transformer_w4a16_free(layer);
            set_msg(message, message_size, "cannot allocate dummy buffer");
            return BM_ERR_MEMORY;
        }
        memset(layer->dummy_buf.contents, 0, 16u);

        const uint32_t hd = desc->head_dim / 2u;
        layer->inv_freq = malloc((size_t)hd * sizeof(double));
        if (layer->inv_freq == NULL) {
            bm_transformer_w4a16_free(layer);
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
                                     stringWithUTF8String:transformer_glue_msl]
                         options:opts
                           error:&err];
        if (lib == nil) {
            set_msg(message, message_size,
                    err ? err.localizedDescription.UTF8String
                        : "failed to compile transformer Metal kernels");
            bm_transformer_w4a16_free(layer);
            return BM_ERR_METAL;
        }
        struct {
            NSString *name;
            id<MTLComputePipelineState> __strong *slot;
        } targets[8] = {
            {@"tr_qkv_rope_kv", &layer->p_qkv_rope},
            {@"tr_qkv_rope_paged_native", &layer->p_qkv_rope_paged_native},
            {@"tr_qkv_rope_paged_i8", &layer->p_qkv_rope_paged_i8},
            {@"tr_qkv_rope_paged_q4", &layer->p_qkv_rope_paged_q4},
            {@"tr_attn_transpose", &layer->p_attn_tr},
            {@"tr_attn_transpose_batched", &layer->p_attn_tr_batched},
            {@"tr_swiglu_2d", &layer->p_swiglu_2d},
            {@"tr_res_add_f16", &layer->p_res_add},
        };
        for (int i = 0; i < 8; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:targets[i].name];
            if (fn == nil) {
                set_msg(message, message_size,
                        "missing transformer kernel function");
                bm_transformer_w4a16_free(layer);
                return BM_ERR_METAL;
            }
            *targets[i].slot = [dev newComputePipelineStateWithFunction:fn
                                                                  error:&err];
            if (*targets[i].slot == nil) {
                set_msg(message, message_size,
                        err ? err.localizedDescription.UTF8String
                            : "failed to create transformer pipeline");
                bm_transformer_w4a16_free(layer);
                return BM_ERR_METAL;
            }
        }

        st = bm_gpu_qgemm_create(dev, q, &layer->gpu_qgemm, message,
                                 message_size);
        if (st == BM_OK) {
            st = bm_gpu_qgemm_prepare(layer->gpu_qgemm, 1u, layer->n_qkv,
                                      desc->hidden_dim, desc->group_size,
                                      desc->has_zeros, message, message_size);
        }
        if (st == BM_OK) {
            st = bm_sdpa_create((__bridge void *)dev, (__bridge void *)q,
                                &layer->sdpa);
            if (st != BM_OK) {
                set_msg(message, message_size, "failed to create SDPA engine");
            }
        }
        if (st == BM_OK) {
            st = bm_gpu_mlops_create((__bridge void *)dev, (__bridge void *)q,
                                     &layer->mlops);
            if (st == BM_OK) {
                st = bm_gpu_mlops_prepare(layer->mlops, BM_MLOPS_F16);
            }
            if (st != BM_OK) {
                set_msg(message, message_size,
                        "failed to prepare GPU mlops engine");
            }
        }
        if (st != BM_OK) {
            bm_transformer_w4a16_free(layer);
            return st;
        }
        *out = layer;
    }
    return BM_OK;
}

void bm_transformer_w4a16_free(bm_transformer_w4a16 *layer)
{
    if (layer == NULL) {
        return;
    }
    free_hetero_engines(layer);
    bm_gpu_qgemm_free(layer->gpu_qgemm);
    bm_sdpa_free(layer->sdpa);
    bm_gpu_mlops_free(layer->mlops);
    free(layer->inv_freq);

    layer->p_qkv_rope = nil;
    layer->p_qkv_rope_paged_native = nil;
    layer->p_qkv_rope_paged_i8 = nil;
    layer->p_qkv_rope_paged_q4 = nil;
    layer->p_attn_tr = nil;
    layer->p_attn_tr_batched = nil;
    layer->p_swiglu_2d = nil;
    layer->p_res_add = nil;
    layer->dummy_buf = nil;
    layer->cos_tbl = nil;
    layer->sin_tbl = nil;
    layer->sc_big_a = nil;
    layer->sc_big_b = nil;
    layer->sc_act0 = nil;
    layer->sc_act1 = nil;
    layer->sc_act2 = nil;
    layer->event = nil;
    layer->queue = nil;
    layer->device = nil;
    if (layer->lock_init) {
        pthread_mutex_destroy(&layer->lock);
    }
    free(layer);
}

bm_status bm_transformer_w4a16_prepare(bm_transformer_w4a16 *layer,
                                       uint32_t seq_q, uint32_t pos_offset,
                                       bm_transformer_mode mode, char *message,
                                       size_t message_size)
{
    if (layer == NULL || seq_q == 0u || !valid_mode(mode)) {
        return BM_ERR_ARG;
    }
    const uint64_t seq_kv64 = (uint64_t)pos_offset + (uint64_t)seq_q;
    if (seq_kv64 > (uint64_t)layer->desc.max_seq_len) {
        set_msg(message, message_size, "pos_offset + seq_q exceeds max_seq_len");
        return BM_ERR_ARG;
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
              should_use_hetero(&layer->desc, seq_q)))) {
            st = ensure_hetero_engines(layer, seq_q, message, message_size);
        }
    }
    pthread_mutex_unlock(&layer->lock);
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

static int validate_weights(const bm_transformer_w4a16 *layer,
                            const bm_transformer_w4a16_weights *w,
                            int require_shared)
{
    const bm_transformer_w4a16_desc *d = &layer->desc;
    const size_t nw_b = (size_t)d->hidden_dim * 2u;
    const uint32_t gs = d->group_size;

    if (!buf_ok(w->norm_attn_w, nw_b, require_shared) ||
        !buf_ok(w->norm_ffn_w, nw_b, require_shared)) {
        return 0;
    }

    const size_t qkv_wb = bm_qgemm_w_bytes(layer->n_qkv, d->hidden_dim);
    const size_t qkv_sb =
        bm_qgemm_scales_count(layer->n_qkv, d->hidden_dim, gs) * 2u;
    const size_t o_wb = bm_qgemm_w_bytes(d->hidden_dim, d->hidden_dim);
    const size_t o_sb =
        bm_qgemm_scales_count(d->hidden_dim, d->hidden_dim, gs) * 2u;
    const size_t gu_wb = bm_qgemm_w_bytes(layer->n_gate_up, d->hidden_dim);
    const size_t gu_sb =
        bm_qgemm_scales_count(layer->n_gate_up, d->hidden_dim, gs) * 2u;
    const size_t dn_wb = bm_qgemm_w_bytes(d->hidden_dim, d->intermediate_dim);
    const size_t dn_sb =
        bm_qgemm_scales_count(d->hidden_dim, d->intermediate_dim, gs) * 2u;

    if (!buf_ok(w->qkv_w, qkv_wb, require_shared) ||
        !buf_ok(w->qkv_s, qkv_sb, require_shared) ||
        !buf_ok(w->o_w, o_wb, require_shared) ||
        !buf_ok(w->o_s, o_sb, require_shared) ||
        !buf_ok(w->gate_up_w, gu_wb, require_shared) ||
        !buf_ok(w->gate_up_s, gu_sb, require_shared) ||
        !buf_ok(w->down_w, dn_wb, require_shared) ||
        !buf_ok(w->down_s, dn_sb, require_shared)) {
        return 0;
    }

    if (d->has_zeros) {
        const size_t qkv_zb =
            bm_qgemm_zeros_bytes(layer->n_qkv, d->hidden_dim, gs);
        const size_t o_zb =
            bm_qgemm_zeros_bytes(d->hidden_dim, d->hidden_dim, gs);
        const size_t gu_zb =
            bm_qgemm_zeros_bytes(layer->n_gate_up, d->hidden_dim, gs);
        const size_t dn_zb =
            bm_qgemm_zeros_bytes(d->hidden_dim, d->intermediate_dim, gs);
        if (!buf_ok(w->qkv_z, qkv_zb, require_shared) ||
            !buf_ok(w->o_z, o_zb, require_shared) ||
            !buf_ok(w->gate_up_z, gu_zb, require_shared) ||
            !buf_ok(w->down_z, dn_zb, require_shared)) {
            return 0;
        }
    } else {
        if (w->qkv_z != NULL || w->o_z != NULL || w->gate_up_z != NULL ||
            w->down_z != NULL) {
            return 0;
        }
    }
    return 1;
}

static int validate_operands(const bm_transformer_w4a16 *layer,
                             const bm_transformer_w4a16_weights *w, void *x_buf,
                             void *k_cache_buf, void *v_cache_buf,
                             void *out_buf, uint32_t seq_q, uint32_t pos_offset,
                             int require_shared)
{
    if (layer == NULL || w == NULL || seq_q == 0u) {
        return 0;
    }
    const bm_transformer_w4a16_desc *d = &layer->desc;
    if ((uint64_t)pos_offset + (uint64_t)seq_q > (uint64_t)d->max_seq_len) {
        return 0;
    }
    if ((uint64_t)(d->heads_q + 2u * d->heads_kv) * seq_q * (d->head_dim >> 3) >
            UINT32_MAX ||
        (uint64_t)seq_q * (d->intermediate_dim >> 3) > UINT32_MAX) {
        return 0;
    }

    size_t x_b = 0u;
    if (mul_sz_ovf((size_t)seq_q, (size_t)d->hidden_dim, &x_b) ||
        mul_sz_ovf(x_b, 2u, &x_b)) {
        return 0;
    }
    const size_t kv_b =
        (size_t)d->heads_kv * (size_t)d->max_seq_len * (size_t)d->head_dim * 2u;

    if (!buf_ok(x_buf, x_b, require_shared) ||
        !buf_ok(out_buf, x_b, require_shared) ||
        !buf_ok(k_cache_buf, kv_b, require_shared) ||
        !buf_ok(v_cache_buf, kv_b, require_shared)) {
        return 0;
    }
    return validate_weights(layer, w, require_shared);
}

static void encode_qkv_rope_and_kv(const bm_transformer_w4a16 *layer,
                                   id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> k_cache, id<MTLBuffer> v_cache,
                                   uint32_t seq_q, uint32_t pos_offset)
{
    const bm_transformer_w4a16_desc *d = &layer->desc;
    tr_qkv_rope_params qp = {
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
    [enc setBuffer:layer->sc_big_a offset:0 atIndex:0];
    [enc setBuffer:layer->sc_act1 offset:0 atIndex:1];
    [enc setBuffer:k_cache offset:0 atIndex:2];
    [enc setBuffer:v_cache offset:0 atIndex:3];
    [enc setBuffer:layer->cos_tbl offset:0 atIndex:4];
    [enc setBuffer:layer->sin_tbl offset:0 atIndex:5];
    [enc setBytes:&qp length:sizeof qp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((qtot + qtg - 1u) / qtg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(qtg, 1u, 1u)];
}

static void encode_attn_transpose(const bm_transformer_w4a16 *layer,
                                  id<MTLComputeCommandEncoder> enc,
                                  uint32_t seq_q)
{
    const bm_transformer_w4a16_desc *d = &layer->desc;
    tr_attn_tr_params tp = {d->heads_q, seq_q, d->head_dim};
    const uint64_t ttot = (uint64_t)d->heads_q * seq_q * (d->head_dim >> 3);
    const uint32_t ttg = ttot < 256u ? 64u : 256u;
    [enc setComputePipelineState:layer->p_attn_tr];
    [enc setBuffer:layer->sc_act2 offset:0 atIndex:0];
    [enc setBuffer:layer->sc_act0 offset:0 atIndex:1];
    [enc setBytes:&tp length:sizeof tp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((ttot + ttg - 1u) / ttg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ttg, 1u, 1u)];
}

static void encode_swiglu_2d(const bm_transformer_w4a16 *layer,
                             id<MTLComputeCommandEncoder> enc, uint32_t seq_q)
{
    const uint32_t inter = layer->desc.intermediate_dim;
    tr_swiglu_2d_params sp = {seq_q, inter};
    const uint64_t stot = (uint64_t)seq_q * (inter >> 3);
    const uint32_t stg = stot < 256u ? 64u : 256u;
    [enc setComputePipelineState:layer->p_swiglu_2d];
    [enc setBuffer:layer->sc_big_a offset:0 atIndex:0];
    [enc setBuffer:layer->sc_big_b offset:0 atIndex:1];
    [enc setBytes:&sp length:sizeof sp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((stot + stg - 1u) / stg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(stg, 1u, 1u)];
}

static void encode_res_add(const bm_transformer_w4a16 *layer,
                           id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> out_buf, uint32_t seq_q)
{
    const uint64_t rvec = ((uint64_t)seq_q * layer->desc.hidden_dim) >> 3;
    const uint32_t rtg = rvec < 256u ? 64u : 256u;
    [enc setComputePipelineState:layer->p_res_add];
    [enc setBuffer:layer->sc_act2 offset:0 atIndex:0];
    [enc setBuffer:layer->sc_act0 offset:0 atIndex:1];
    [enc setBuffer:out_buf offset:0 atIndex:2];
    [enc setBytes:&rvec length:sizeof rvec atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rvec + rtg - 1u) / rtg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(rtg, 1u, 1u)];
}

static bm_status encode_locked(bm_transformer_w4a16 *layer,
                               void *command_buffer,
                               const bm_transformer_w4a16_weights *weights,
                               void *x_buf, void *k_cache_buf,
                               void *v_cache_buf, void *out_buf, uint32_t seq_q,
                               uint32_t pos_offset)
{
    const bm_transformer_w4a16_desc *d = &layer->desc;
    const uint32_t seq_kv = pos_offset + seq_q;

    @autoreleasepool {
        bm_status st = ensure_rope_tables(layer, seq_kv, NULL, 0u);
        if (st != BM_OK) {
            return st;
        }
        st = ensure_scratch(layer, seq_q, NULL, 0u);
        if (st != BM_OK) {
            return st;
        }

        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> k_cache = (__bridge id<MTLBuffer>)k_cache_buf;
        id<MTLBuffer> v_cache = (__bridge id<MTLBuffer>)v_cache_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_buf;

        // 1. Input RMSNorm: x -> sc_act0 (h1)
        st = bm_gpu_rmsnorm_encode(
            layer->mlops, command_buffer, x_buf, 0u, weights->norm_attn_w, 0u,
            (__bridge void *)layer->sc_act0, 0u, seq_q, d->hidden_dim, d->eps,
            BM_MLOPS_F16);
        if (st != BM_OK) {
            return st;
        }

        // 2 & 3. Fused QKV W4A16 + QKV-split/RoPE/KV-append in one encoder
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        st = bm_gpu_qgemm_encode(
            layer->gpu_qgemm, enc, seq_q, layer->n_qkv, d->hidden_dim,
            d->group_size, layer->sc_act0, (__bridge id<MTLBuffer>)weights->qkv_w,
            (__bridge id<MTLBuffer>)weights->qkv_s,
            (__bridge id<MTLBuffer>)weights->qkv_z, layer->sc_big_a);
        if (st != BM_OK) {
            [enc endEncoding];
            return st;
        }
        encode_qkv_rope_and_kv(layer, enc, k_cache, v_cache, seq_q, pos_offset);
        [enc endEncoding];

        // 4. Causal GQA FlashAttention / Split-KV FlashDecoding (zero-copy
        // strided over [heads_kv, max_seq_len, head_dim])
        bm_sdpa_desc sd = make_sdpa_desc(d, seq_q, seq_kv);
        st = bm_sdpa_encode_strided(
            layer->sdpa, command_buffer, &sd, d->max_seq_len,
            (__bridge void *)layer->sc_act1, (__bridge void *)k_cache,
            (__bridge void *)v_cache, (__bridge void *)layer->sc_act2);
        if (st != BM_OK) {
            return st;
        }

        // 5. Optional Attention Transpose (zero-cost when seq_q == 1) + O proj
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        id<MTLBuffer> o_in = layer->sc_act2;
        if (seq_q > 1u) {
            encode_attn_transpose(layer, enc, seq_q);
            o_in = layer->sc_act0;
        }
        st = bm_gpu_qgemm_encode(
            layer->gpu_qgemm, enc, seq_q, d->hidden_dim, d->hidden_dim,
            d->group_size, o_in, (__bridge id<MTLBuffer>)weights->o_w,
            (__bridge id<MTLBuffer>)weights->o_s,
            (__bridge id<MTLBuffer>)weights->o_z, layer->sc_act1);
        [enc endEncoding];
        if (st != BM_OK) {
            return st;
        }

        // 6. Fused Residual + Post-Attention RMSNorm:
        //    sc_act2 = x + o_out (res_mid), sc_act0 = RMSNorm(res_mid) (h2)
        st = bm_gpu_res_rmsnorm_encode(
            layer->mlops, command_buffer, x_buf, 0u,
            (__bridge void *)layer->sc_act1, 0u, weights->norm_ffn_w, 0u,
            (__bridge void *)layer->sc_act2, 0u,
            (__bridge void *)layer->sc_act0, 0u, seq_q, d->hidden_dim, d->eps,
            BM_MLOPS_F16);
        if (st != BM_OK) {
            return st;
        }

        // 7 & 8. Fused Gate+Up W4A16 -> SwiGLU -> Down W4A16 -> Final ResAdd
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        st = bm_gpu_qgemm_encode(
            layer->gpu_qgemm, enc, seq_q, layer->n_gate_up, d->hidden_dim,
            d->group_size, layer->sc_act0,
            (__bridge id<MTLBuffer>)weights->gate_up_w,
            (__bridge id<MTLBuffer>)weights->gate_up_s,
            (__bridge id<MTLBuffer>)weights->gate_up_z, layer->sc_big_a);
        if (st != BM_OK) {
            [enc endEncoding];
            return st;
        }
        if (seq_q == 1u) {
            [enc endEncoding];
            st = bm_gpu_swiglu_encode(
                layer->mlops, command_buffer, (__bridge void *)layer->sc_big_a,
                0u, (__bridge void *)layer->sc_big_a,
                (size_t)d->intermediate_dim * 2u,
                (__bridge void *)layer->sc_big_b, 0u, d->intermediate_dim,
                BM_MLOPS_F16);
            if (st != BM_OK) {
                return st;
            }
            enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
        } else {
            encode_swiglu_2d(layer, enc, seq_q);
        }
        st = bm_gpu_qgemm_encode(
            layer->gpu_qgemm, enc, seq_q, d->hidden_dim, d->intermediate_dim,
            d->group_size, layer->sc_big_b,
            (__bridge id<MTLBuffer>)weights->down_w,
            (__bridge id<MTLBuffer>)weights->down_s,
            (__bridge id<MTLBuffer>)weights->down_z, layer->sc_act0);
        if (st != BM_OK) {
            [enc endEncoding];
            return st;
        }
        encode_res_add(layer, enc, out_b, seq_q);
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_transformer_w4a16_encode(
    bm_transformer_w4a16 *layer, void *command_buffer,
    const bm_transformer_w4a16_weights *weights, void *x_buf, void *k_cache_buf,
    void *v_cache_buf, void *out_buf, uint32_t seq_q, uint32_t pos_offset)
{
    if (command_buffer == NULL ||
        !validate_operands(layer, weights, x_buf, k_cache_buf, v_cache_buf,
                           out_buf, seq_q, pos_offset, 0)) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&layer->lock);
    bm_status st = encode_locked(layer, command_buffer, weights, x_buf,
                                 k_cache_buf, v_cache_buf, out_buf, seq_q,
                                 pos_offset);
    pthread_mutex_unlock(&layer->lock);
    return st;
}

static bm_status wait_cb(bm_transformer_w4a16 *layer, id<MTLCommandBuffer> cb,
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
    uint64_t sig = ++layer->signal_val;
    [cb encodeSignalEvent:layer->event value:sig];
    [cb commit];
    uint64_t spin_until = bm_cpu_now_ns() + BM_TR_SPIN_NS;
    BOOL ok = YES;
    while (layer->event.signaledValue < sig) {
        if (bm_cpu_now_ns() > spin_until) {
            ok = [layer->event waitUntilSignaledValue:sig
                                            timeoutMS:BM_TR_TIMEOUT_MS];
            break;
        }
        __asm__ volatile("yield");
    }
    if (!ok || cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return BM_OK;
}

typedef struct tr_cpu_swiglu_ctx {
    const uint16_t *gate_up;
    uint16_t *out;
    uint32_t rows;
    uint32_t inter;
} tr_cpu_swiglu_ctx;

static void tr_cpu_swiglu_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    tr_cpu_swiglu_ctx *c = vctx;
    uint32_t r0 = (uint32_t)(((uint64_t)idx * c->rows) / chunks);
    uint32_t r1 = (uint32_t)(((uint64_t)(idx + 1u) * c->rows) / chunks);
    for (uint32_t r = r0; r < r1; r++) {
        const uint16_t *g = c->gate_up + (size_t)r * (2u * (size_t)c->inter);
        const uint16_t *u = g + c->inter;
        uint16_t *o = c->out + (size_t)r * c->inter;
        bm_cpu_swiglu(g, u, o, c->inter, BM_MLOPS_F16, 1u);
    }
}

typedef struct tr_cpu_resadd_ctx {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *out;
    size_t count;
} tr_cpu_resadd_ctx;

static void tr_cpu_resadd_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    tr_cpu_resadd_ctx *c = vctx;
    size_t i0 = (((uint64_t)idx * c->count) / chunks) & ~(size_t)7u;
    size_t i1 =
        (idx + 1u == chunks)
            ? c->count
            : ((((uint64_t)(idx + 1u) * c->count) / chunks) & ~(size_t)7u);
    for (size_t i = i0; i + 8u <= i1; i += 8u) {
        float16x8_t ha = vld1q_f16((const float16_t *)(c->a + i));
        float16x8_t hb = vld1q_f16((const float16_t *)(c->b + i));
        float32x4_t s0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(ha)),
                                   vcvt_f32_f16(vget_low_f16(hb)));
        float32x4_t s1 = vaddq_f32(vcvt_f32_f16(vget_high_f16(ha)),
                                   vcvt_f32_f16(vget_high_f16(hb)));
        vst1q_f16((float16_t *)(c->out + i),
                  vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
    }
}

static bm_status run_hetero(bm_transformer_w4a16 *layer,
                            const bm_transformer_w4a16_weights *w, void *x_buf,
                            void *k_cache_buf, void *v_cache_buf, void *out_buf,
                            uint32_t seq_q, uint32_t pos_offset,
                            double *gpu_ns_out)
{
    const bm_transformer_w4a16_desc *d = &layer->desc;
    const uint32_t seq_kv = pos_offset + seq_q;
    double total_gpu_ns = 0.0;

    @autoreleasepool {
        bm_status st = ensure_rope_tables(layer, seq_kv, NULL, 0u);
        if (st == BM_OK) {
            st = ensure_scratch(layer, seq_q, NULL, 0u);
        }
        if (st == BM_OK) {
            st = ensure_hetero_engines(layer, seq_q, NULL, 0u);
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

        // 1. CPU NEON RMSNorm: x -> sc_act0 (h1)
        st = bm_cpu_rmsnorm(xb.contents, n1w.contents, layer->sc_act0.contents,
                            seq_q, d->hidden_dim, d->eps, BM_MLOPS_F16, 0u);
        if (st != BM_OK) {
            return st;
        }

        // 2. Whole-machine GPU + SME2 QKV W4A16 projection
        bm_qgemm_hetero_call call = {0};
        st = bm_qgemm_hetero_run(layer->h_qkv, layer->sc_act0,
                                 (__bridge id<MTLBuffer>)w->qkv_w,
                                 (__bridge id<MTLBuffer>)w->qkv_s,
                                 (__bridge id<MTLBuffer>)w->qkv_z,
                                 layer->sc_big_a, BM_QGEMM_HETERO_BALANCE,
                                 gpu_ns_out != NULL ? &call : NULL);
        if (st != BM_OK) {
            return st;
        }
        total_gpu_ns += (double)call.gpu_ns;

        // 3, 4 & 5a. Single GPU CB: QKV-RoPE-KV + SDPA + AttnTranspose
        {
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
                (__bridge void *)layer->sc_act1, (__bridge void *)k_cache,
                (__bridge void *)v_cache, (__bridge void *)layer->sc_act2);
            if (st != BM_OK) {
                return st;
            }
            if (seq_q > 1u) {
                enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    return BM_ERR_METAL;
                }
                encode_attn_transpose(layer, enc, seq_q);
                [enc endEncoding];
            }
            double attn_gpu_ns = 0.0;
            st = wait_cb(layer, cb, gpu_ns_out != NULL ? &attn_gpu_ns : NULL);
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += attn_gpu_ns;
        }

        // 5b. Whole-machine GPU + SME2 O W4A16 projection
        memset(&call, 0, sizeof call);
        st = bm_qgemm_hetero_run(layer->h_o,
                                 seq_q > 1u ? layer->sc_act0 : layer->sc_act2,
                                 (__bridge id<MTLBuffer>)w->o_w,
                                 (__bridge id<MTLBuffer>)w->o_s,
                                 (__bridge id<MTLBuffer>)w->o_z, layer->sc_act1,
                                 BM_QGEMM_HETERO_BALANCE,
                                 gpu_ns_out != NULL ? &call : NULL);
        if (st != BM_OK) {
            return st;
        }
        total_gpu_ns += (double)call.gpu_ns;

        // 6. CPU NEON fused Residual + Post-Attention RMSNorm
        st = bm_cpu_res_rmsnorm(xb.contents, layer->sc_act1.contents,
                                n2w.contents, layer->sc_act2.contents,
                                layer->sc_act0.contents, seq_q, d->hidden_dim,
                                d->eps, BM_MLOPS_F16, 0u);
        if (st != BM_OK) {
            return st;
        }

        // 7a. Whole-machine GPU + SME2 Gate+Up W4A16 projection
        memset(&call, 0, sizeof call);
        st = bm_qgemm_hetero_run(layer->h_gu, layer->sc_act0,
                                 (__bridge id<MTLBuffer>)w->gate_up_w,
                                 (__bridge id<MTLBuffer>)w->gate_up_s,
                                 (__bridge id<MTLBuffer>)w->gate_up_z,
                                 layer->sc_big_a, BM_QGEMM_HETERO_BALANCE,
                                 gpu_ns_out != NULL ? &call : NULL);
        if (st != BM_OK) {
            return st;
        }
        total_gpu_ns += (double)call.gpu_ns;

        // 7b. Fused SwiGLU: GPU at large M*I (245+ GB/s), CPU NEON when small
        const uint64_t ffn_elems = (uint64_t)seq_q * d->intermediate_dim;
        if (ffn_elems >= BM_TR_GPU_SWIGLU_MIN_ELEMS) {
            id<MTLCommandBuffer> cb = [layer->queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            if (seq_q == 1u) {
                st = bm_gpu_swiglu_encode(
                    layer->mlops, (__bridge void *)cb,
                    (__bridge void *)layer->sc_big_a, 0u,
                    (__bridge void *)layer->sc_big_a,
                    (size_t)d->intermediate_dim * 2u,
                    (__bridge void *)layer->sc_big_b, 0u, d->intermediate_dim,
                    BM_MLOPS_F16);
                if (st != BM_OK) {
                    return st;
                }
            } else {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    return BM_ERR_METAL;
                }
                encode_swiglu_2d(layer, enc, seq_q);
                [enc endEncoding];
            }
            double sw_gpu_ns = 0.0;
            st = wait_cb(layer, cb, gpu_ns_out != NULL ? &sw_gpu_ns : NULL);
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += sw_gpu_ns;
        } else if (seq_q == 1u) {
            const uint16_t *gu = (const uint16_t *)layer->sc_big_a.contents;
            st = bm_cpu_swiglu(gu, gu + d->intermediate_dim,
                               layer->sc_big_b.contents, d->intermediate_dim,
                               BM_MLOPS_F16, 0u);
            if (st != BM_OK) {
                return st;
            }
        } else {
            tr_cpu_swiglu_ctx scx = {
                .gate_up = (const uint16_t *)layer->sc_big_a.contents,
                .out = (uint16_t *)layer->sc_big_b.contents,
                .rows = seq_q,
                .inter = d->intermediate_dim,
            };
            uint32_t th = get_tr_pcores();
            if (th > seq_q) {
                th = seq_q;
            }
            if (ffn_elems * 2u < BM_TR_CPU_PAR_BYTES || th <= 1u) {
                tr_cpu_swiglu_part(&scx, 0u, 1u);
            } else {
                bm_pool_run(tr_cpu_swiglu_part, &scx, th, th);
            }
        }

        // 8a. Whole-machine GPU + SME2 Down W4A16 projection
        memset(&call, 0, sizeof call);
        st = bm_qgemm_hetero_run(layer->h_dn, layer->sc_big_b,
                                 (__bridge id<MTLBuffer>)w->down_w,
                                 (__bridge id<MTLBuffer>)w->down_s,
                                 (__bridge id<MTLBuffer>)w->down_z,
                                 layer->sc_act0, BM_QGEMM_HETERO_BALANCE,
                                 gpu_ns_out != NULL ? &call : NULL);
        if (st != BM_OK) {
            return st;
        }
        total_gpu_ns += (double)call.gpu_ns;

        // 8b. CPU NEON Final Residual Add: out = res_mid + down_out
        const size_t total_out = (size_t)seq_q * (size_t)d->hidden_dim;
        tr_cpu_resadd_ctx rcx = {
            .a = (const uint16_t *)layer->sc_act2.contents,
            .b = (const uint16_t *)layer->sc_act0.contents,
            .out = (uint16_t *)ob.contents,
            .count = total_out,
        };
        if (total_out * 2u < BM_TR_CPU_PAR_BYTES) {
            tr_cpu_resadd_part(&rcx, 0u, 1u);
        } else {
            uint32_t th = get_tr_pcores();
            bm_pool_run(tr_cpu_resadd_part, &rcx, th, th);
        }
    }

    if (gpu_ns_out != NULL) {
        *gpu_ns_out = total_gpu_ns;
    }
    return BM_OK;
}

bm_status bm_transformer_w4a16_run(bm_transformer_w4a16 *layer,
                                   const bm_transformer_w4a16_weights *weights,
                                   void *x_buf, void *k_cache_buf,
                                   void *v_cache_buf, void *out_buf,
                                   uint32_t seq_q, uint32_t pos_offset,
                                   bm_transformer_mode mode, double *gpu_ns_out)
{
    if (!valid_mode(mode)) {
        return BM_ERR_ARG;
    }
    if (mode == BM_TRANSFORMER_HETERO) {
        if (!validate_operands(layer, weights, x_buf, k_cache_buf, v_cache_buf,
                               out_buf, seq_q, pos_offset, 1)) {
            return BM_ERR_ARG;
        }
        pthread_mutex_lock(&layer->lock);
        bm_status st =
            run_hetero(layer, weights, x_buf, k_cache_buf, v_cache_buf, out_buf,
                       seq_q, pos_offset, gpu_ns_out);
        pthread_mutex_unlock(&layer->lock);
        return st;
    }

    if (!validate_operands(layer, weights, x_buf, k_cache_buf, v_cache_buf,
                           out_buf, seq_q, pos_offset, 0)) {
        return BM_ERR_ARG;
    }

    if (mode == BM_TRANSFORMER_AUTO &&
        should_use_hetero(&layer->desc, seq_q) &&
        validate_operands(layer, weights, x_buf, k_cache_buf, v_cache_buf,
                          out_buf, seq_q, pos_offset, 1)) {
        pthread_mutex_lock(&layer->lock);
        bm_status st =
            run_hetero(layer, weights, x_buf, k_cache_buf, v_cache_buf, out_buf,
                       seq_q, pos_offset, gpu_ns_out);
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
            st = encode_locked(layer, (__bridge void *)cb, weights, x_buf,
                               k_cache_buf, v_cache_buf, out_buf, seq_q,
                               pos_offset);
            if (st == BM_OK) {
                st = wait_cb(layer, cb, gpu_ns_out);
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
make_paged_sdpa_desc(const bm_transformer_w4a16_desc *d,
                     const bm_transformer_w4a16_paged_kv_desc *p)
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

bm_status bm_transformer_w4a16_paged_kv_desc_check(
    const bm_transformer_w4a16_desc *layer_desc,
    const bm_transformer_w4a16_paged_kv_desc *paged,
    bm_sdpa_paged_plan *plan_out)
{
    bm_status st = bm_transformer_w4a16_desc_check(layer_desc);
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
    const uint64_t total_heads =
        (uint64_t)layer_desc->heads_q + 2ull * (uint64_t)layer_desc->heads_kv;

    if (total_heads * m64 * (uint64_t)(layer_desc->head_dim >> 3) > UINT32_MAX ||
        m64 * (uint64_t)(layer_desc->intermediate_dim >> 3) > UINT32_MAX ||
        ((uint64_t)m * (uint64_t)layer_desc->hidden_dim) >> 3 > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    size_t tmp = 0u;
    if (mul_sz_ovf((size_t)m, (size_t)big_cols, &tmp) ||
        mul_sz_ovf(tmp, 2u, &tmp) ||
        mul_sz_ovf((size_t)m, (size_t)layer_desc->intermediate_dim, &tmp) ||
        mul_sz_ovf(tmp, 2u, &tmp) ||
        mul_sz_ovf((size_t)m, (size_t)layer_desc->hidden_dim, &tmp) ||
        mul_sz_ovf(tmp, 2u, &tmp)) {
        return BM_ERR_RANGE;
    }

    bm_sdpa_paged_desc sd = make_paged_sdpa_desc(layer_desc, paged);
    return bm_sdpa_paged_plan_make(&sd, plan_out);
}

static int validate_paged_operands(
    const bm_transformer_w4a16 *layer, const bm_transformer_w4a16_weights *w,
    const bm_transformer_w4a16_paged_kv_buffers *kv, void *x_buf, void *out_buf,
    const bm_transformer_w4a16_paged_kv_desc *paged,
    bm_sdpa_paged_plan *plan_out)
{
    if (layer == NULL || w == NULL || kv == NULL || paged == NULL) {
        return 0;
    }
    bm_sdpa_paged_plan plan = {0};
    if (bm_transformer_w4a16_paged_kv_desc_check(&layer->desc, paged, &plan) !=
        BM_OK) {
        return 0;
    }
    const size_t m = (size_t)paged->batch * (size_t)paged->seq_q;
    const size_t x_b = m * (size_t)layer->desc.hidden_dim * 2u;
    if (!buf_ok(x_buf, x_b, 0) || !buf_ok(out_buf, x_b, 0)) {
        return 0;
    }
    if (!buf_ok(kv->k_cache, plan.k_cache_bytes, 0) ||
        !buf_ok(kv->v_cache, plan.v_cache_bytes, 0) ||
        !buf_ok(kv->block_tables, plan.block_table_bytes, 0) ||
        !buf_ok(kv->seq_lens, plan.seq_lens_bytes, 0)) {
        return 0;
    }
    if (kv->pos_offsets != NULL &&
        !buf_ok(kv->pos_offsets, (size_t)paged->batch * sizeof(uint32_t), 0)) {
        return 0;
    }
    if (paged->kv_format == BM_SDPA_KV_NATIVE) {
        if (kv->k_scales != NULL || kv->v_scales != NULL ||
            kv->k_zeros != NULL || kv->v_zeros != NULL) {
            return 0;
        }
    } else {
        if (!buf_ok(kv->k_scales, plan.k_scale_bytes, 0) ||
            !buf_ok(kv->v_scales, plan.v_scale_bytes, 0)) {
            return 0;
        }
        if (paged->kv_has_zeros) {
            if (!buf_ok(kv->k_zeros, plan.k_zero_bytes, 0) ||
                !buf_ok(kv->v_zeros, plan.v_zero_bytes, 0)) {
                return 0;
            }
        } else if (kv->k_zeros != NULL || kv->v_zeros != NULL) {
            return 0;
        }
    }
    if (!validate_weights(layer, w, 0)) {
        return 0;
    }
    if (plan_out != NULL) {
        *plan_out = plan;
    }
    return 1;
}

static void encode_qkv_rope_paged(
    const bm_transformer_w4a16 *layer, id<MTLComputeCommandEncoder> enc,
    const bm_transformer_w4a16_paged_kv_buffers *kv,
    const bm_transformer_w4a16_paged_kv_desc *paged, uint32_t ng)
{
    const bm_transformer_w4a16_desc *d = &layer->desc;
    const uint32_t m = paged->batch * paged->seq_q;
    tr_qkv_rope_paged_params qp = {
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
                              : layer->dummy_buf;

    if (paged->kv_format == BM_SDPA_KV_NATIVE) {
        const uint64_t qtot = (uint64_t)(d->heads_q + 2u * d->heads_kv) * m *
                              (d->head_dim >> 3);
        const uint32_t qtg = qtot < 256u ? 64u : 256u;
        [enc setComputePipelineState:layer->p_qkv_rope_paged_native];
        [enc setBuffer:layer->sc_big_a offset:0 atIndex:0];
        [enc setBuffer:layer->sc_act1 offset:0 atIndex:1];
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
                             : layer->dummy_buf;
    id<MTLBuffer> vz_b = (paged->kv_has_zeros && kv->v_zeros != NULL)
                             ? (__bridge id<MTLBuffer>)kv->v_zeros
                             : layer->dummy_buf;
    const uint64_t total_sgs =
        (uint64_t)m * (uint64_t)(d->heads_q + 2u * d->heads_kv);
    const uint64_t num_tgs = (total_sgs + 3u) / 4u;
    [enc setComputePipelineState:(paged->kv_format == BM_SDPA_KV_I8)
                                     ? layer->p_qkv_rope_paged_i8
                                     : layer->p_qkv_rope_paged_q4];
    [enc setBuffer:layer->sc_big_a offset:0 atIndex:0];
    [enc setBuffer:layer->sc_act1 offset:0 atIndex:1];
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

static void encode_attn_transpose_batched(const bm_transformer_w4a16 *layer,
                                          id<MTLComputeCommandEncoder> enc,
                                          uint32_t batch, uint32_t seq_q)
{
    const bm_transformer_w4a16_desc *d = &layer->desc;
    tr_attn_tr_batched_params tp = {batch, d->heads_q, seq_q, d->head_dim};
    const uint64_t ttot =
        (uint64_t)batch * (uint64_t)d->heads_q * seq_q * (d->head_dim >> 3);
    const uint32_t ttg = ttot < 256u ? 64u : 256u;
    [enc setComputePipelineState:layer->p_attn_tr_batched];
    [enc setBuffer:layer->sc_act2 offset:0 atIndex:0];
    [enc setBuffer:layer->sc_act0 offset:0 atIndex:1];
    [enc setBytes:&tp length:sizeof tp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((ttot + ttg - 1u) / ttg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ttg, 1u, 1u)];
}

static uint32_t required_paged_rope_len(
    const bm_transformer_w4a16_desc *d,
    const bm_transformer_w4a16_paged_kv_buffers *kv,
    const bm_transformer_w4a16_paged_kv_desc *paged)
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

bm_status bm_transformer_w4a16_paged_prepare(
    bm_transformer_w4a16 *layer,
    const bm_transformer_w4a16_paged_kv_desc *paged, char *message,
    size_t message_size)
{
    if (layer == NULL || paged == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_transformer_w4a16_paged_kv_desc_check(&layer->desc, paged,
                                                            NULL);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid paged KV descriptor");
        return st;
    }
    const bm_transformer_w4a16_desc *d = &layer->desc;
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
            st = bm_gpu_qgemm_prepare(layer->gpu_qgemm, m, layer->n_qkv,
                                      d->hidden_dim, d->group_size,
                                      d->has_zeros, message, message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_qgemm_prepare(layer->gpu_qgemm, m, d->hidden_dim,
                                      d->hidden_dim, d->group_size,
                                      d->has_zeros, message, message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_qgemm_prepare(layer->gpu_qgemm, m, layer->n_gate_up,
                                      d->hidden_dim, d->group_size,
                                      d->has_zeros, message, message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_qgemm_prepare(layer->gpu_qgemm, m, d->hidden_dim,
                                      d->intermediate_dim, d->group_size,
                                      d->has_zeros, message, message_size);
        }
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}

static bm_status paged_encode_locked(
    bm_transformer_w4a16 *layer, void *command_buffer,
    const bm_transformer_w4a16_weights *weights,
    const bm_transformer_w4a16_paged_kv_buffers *kv, void *x_buf, void *out_buf,
    const bm_transformer_w4a16_paged_kv_desc *paged,
    const bm_sdpa_paged_plan *plan)
{
    const bm_transformer_w4a16_desc *d = &layer->desc;
    const uint32_t m = paged->batch * paged->seq_q;

    @autoreleasepool {
        uint32_t rope_need = required_paged_rope_len(d, kv, paged);
        bm_status st = ensure_rope_tables(layer, rope_need, NULL, 0u);
        if (st != BM_OK) {
            return st;
        }
        st = ensure_scratch(layer, m, NULL, 0u);
        if (st != BM_OK) {
            return st;
        }

        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_buf;

        // 1. Input RMSNorm: x[M, H] -> sc_act0 (h1)
        st = bm_gpu_rmsnorm_encode(
            layer->mlops, command_buffer, x_buf, 0u, weights->norm_attn_w, 0u,
            (__bridge void *)layer->sc_act0, 0u, m, d->hidden_dim, d->eps,
            BM_MLOPS_F16);
        if (st != BM_OK) {
            return st;
        }

        // 2 & 3. Fused QKV W4A16 + RoPE + paged/quantized KV-cache write
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        st = bm_gpu_qgemm_encode(
            layer->gpu_qgemm, enc, m, layer->n_qkv, d->hidden_dim,
            d->group_size, layer->sc_act0, (__bridge id<MTLBuffer>)weights->qkv_w,
            (__bridge id<MTLBuffer>)weights->qkv_s,
            (__bridge id<MTLBuffer>)weights->qkv_z, layer->sc_big_a);
        if (st != BM_OK) {
            [enc endEncoding];
            return st;
        }
        encode_qkv_rope_paged(layer, enc, kv, paged, plan->num_groups);
        [enc endEncoding];

        // 4. PagedAttention / Quantized Int8/Q4 FlashDecoding
        bm_sdpa_paged_desc sd = make_paged_sdpa_desc(d, paged);
        bm_sdpa_paged_buffers sb = {
            .q = (__bridge void *)layer->sc_act1,
            .k_cache = kv->k_cache,
            .v_cache = kv->v_cache,
            .k_scales = kv->k_scales,
            .v_scales = kv->v_scales,
            .k_zeros = kv->k_zeros,
            .v_zeros = kv->v_zeros,
            .block_tables = kv->block_tables,
            .seq_lens = kv->seq_lens,
            .o = (__bridge void *)layer->sc_act2,
        };
        st = bm_sdpa_paged_encode(layer->sdpa, command_buffer, &sd, &sb);
        if (st != BM_OK) {
            return st;
        }

        // 5. Optional Attention Transpose (zero-cost whenever seq_q == 1, even
        //    for batch > 1 since [batch, hq, 1, d] == [batch, H]) + O proj
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        id<MTLBuffer> o_in = layer->sc_act2;
        if (paged->seq_q > 1u) {
            encode_attn_transpose_batched(layer, enc, paged->batch,
                                          paged->seq_q);
            o_in = layer->sc_act0;
        }
        st = bm_gpu_qgemm_encode(
            layer->gpu_qgemm, enc, m, d->hidden_dim, d->hidden_dim,
            d->group_size, o_in, (__bridge id<MTLBuffer>)weights->o_w,
            (__bridge id<MTLBuffer>)weights->o_s,
            (__bridge id<MTLBuffer>)weights->o_z, layer->sc_act1);
        [enc endEncoding];
        if (st != BM_OK) {
            return st;
        }

        // 6. Fused Residual + Post-Attention RMSNorm
        st = bm_gpu_res_rmsnorm_encode(
            layer->mlops, command_buffer, x_buf, 0u,
            (__bridge void *)layer->sc_act1, 0u, weights->norm_ffn_w, 0u,
            (__bridge void *)layer->sc_act2, 0u,
            (__bridge void *)layer->sc_act0, 0u, m, d->hidden_dim, d->eps,
            BM_MLOPS_F16);
        if (st != BM_OK) {
            return st;
        }

        // 7 & 8. Fused Gate+Up W4A16 -> SwiGLU -> Down W4A16 -> Final ResAdd
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        st = bm_gpu_qgemm_encode(
            layer->gpu_qgemm, enc, m, layer->n_gate_up, d->hidden_dim,
            d->group_size, layer->sc_act0,
            (__bridge id<MTLBuffer>)weights->gate_up_w,
            (__bridge id<MTLBuffer>)weights->gate_up_s,
            (__bridge id<MTLBuffer>)weights->gate_up_z, layer->sc_big_a);
        if (st != BM_OK) {
            [enc endEncoding];
            return st;
        }
        if (m == 1u) {
            [enc endEncoding];
            st = bm_gpu_swiglu_encode(
                layer->mlops, command_buffer, (__bridge void *)layer->sc_big_a,
                0u, (__bridge void *)layer->sc_big_a,
                (size_t)d->intermediate_dim * 2u,
                (__bridge void *)layer->sc_big_b, 0u, d->intermediate_dim,
                BM_MLOPS_F16);
            if (st != BM_OK) {
                return st;
            }
            enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
        } else {
            encode_swiglu_2d(layer, enc, m);
        }
        st = bm_gpu_qgemm_encode(
            layer->gpu_qgemm, enc, m, d->hidden_dim, d->intermediate_dim,
            d->group_size, layer->sc_big_b,
            (__bridge id<MTLBuffer>)weights->down_w,
            (__bridge id<MTLBuffer>)weights->down_s,
            (__bridge id<MTLBuffer>)weights->down_z, layer->sc_act0);
        if (st != BM_OK) {
            [enc endEncoding];
            return st;
        }
        encode_res_add(layer, enc, out_b, m);
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_transformer_w4a16_paged_encode(
    bm_transformer_w4a16 *layer, void *command_buffer,
    const bm_transformer_w4a16_weights *weights,
    const bm_transformer_w4a16_paged_kv_buffers *kv, void *x_buf, void *out_buf,
    const bm_transformer_w4a16_paged_kv_desc *paged)
{
    bm_sdpa_paged_plan plan = {0};
    if (command_buffer == NULL ||
        !validate_paged_operands(layer, weights, kv, x_buf, out_buf, paged,
                                 &plan)) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&layer->lock);
    bm_status st = paged_encode_locked(layer, command_buffer, weights, kv,
                                       x_buf, out_buf, paged, &plan);
    pthread_mutex_unlock(&layer->lock);
    return st;
}

bm_status bm_transformer_w4a16_paged_run(
    bm_transformer_w4a16 *layer, const bm_transformer_w4a16_weights *weights,
    const bm_transformer_w4a16_paged_kv_buffers *kv, void *x_buf, void *out_buf,
    const bm_transformer_w4a16_paged_kv_desc *paged, double *gpu_ns_out)
{
    bm_sdpa_paged_plan plan = {0};
    if (!validate_paged_operands(layer, weights, kv, x_buf, out_buf, paged,
                                 &plan)) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&layer->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [layer->queue commandBuffer];
        if (cb == nil) {
            st = BM_ERR_METAL;
        } else {
            st = paged_encode_locked(layer, (__bridge void *)cb, weights, kv,
                                     x_buf, out_buf, paged, &plan);
            if (st == BM_OK) {
                st = wait_cb(layer, cb, gpu_ns_out);
            }
        }
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}
