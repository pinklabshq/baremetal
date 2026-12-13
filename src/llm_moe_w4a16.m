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

#include <baremetal/llm_moe.h>
#include <baremetal/timing.h>

#include "sme_pool.h"

#define BM_LLM_MOE_SPIN_NS 2000000ull
#define BM_LLM_MOE_TIMEOUT_MS 60000
#define BM_LLM_MOE_ARGMAX_MAX_BLOCKS 256u
#define BM_LLM_MOE_ARGMAX_TG 256u
#define BM_LLM_MOE_CPU_PAR_BYTES 131072u
#define BM_LLM_MOE_HETERO_MIN_SEQ 128u
#define BM_LLM_MOE_HETERO_LM_MIN_ROWS 64u

typedef struct moe_embed_params {
    uint32_t seq_q;
    uint32_t hidden_dim;
    uint32_t vocab_size;
    uint32_t ng;
    uint32_t gs_shift;
    uint32_t has_zeros;
} moe_embed_params;

typedef struct moe_qkv_strided_params {
    uint32_t seq_q;
    uint32_t pos_offset;
    uint32_t max_seq_len;
    uint32_t hq;
    uint32_t hkv;
    uint32_t d;
    uint32_t n_qkv;
    uint32_t interleaved;
    uint32_t has_qk_norm;
    float eps;
} moe_qkv_strided_params;

typedef struct moe_qkv_paged_params {
    uint32_t batch;
    uint32_t seq_q;
    uint32_t max_seq_kv;
    uint32_t hq;
    uint32_t hkv;
    uint32_t d;
    uint32_t n_qkv;
    uint32_t block_size;
    uint32_t num_blocks;
    uint32_t max_blocks_per_seq;
    uint32_t interleaved;
    uint32_t has_qk_norm;
    uint32_t kv_gs;
    uint32_t ng;
    uint32_t kv_has_zeros;
    float eps;
} moe_qkv_paged_params;

typedef struct moe_attn_tr_params {
    uint32_t batch;
    uint32_t hq;
    uint32_t seq_q;
    uint32_t d;
} moe_attn_tr_params;

typedef struct moe_gather_last_params {
    uint32_t batch;
    uint32_t seq_q;
    uint32_t hidden_dim;
} moe_gather_last_params;

typedef struct moe_argmax_params {
    uint32_t vocab_size;
    uint32_t num_blocks;
    uint32_t batch;
    uint32_t pad;
    uint64_t row_off;
    uint64_t row_stride;
} moe_argmax_params;

typedef struct moe_f16_gemm_params {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t tiles_m;
    uint32_t tiles_n;
} moe_f16_gemm_params;

// ---------------------------------------------------------------------------
// Metal Shaders (compiled strictly with MTLMathModeSafe, float32 accumulation)
// ---------------------------------------------------------------------------

static const char llm_moe_msl_part1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct moe_embed_params {\n"
    "    uint seq_q;\n"
    "    uint hidden_dim;\n"
    "    uint vocab_size;\n"
    "    uint ng;\n"
    "    uint gs_shift;\n"
    "    uint has_zeros;\n"
    "};\n"
    "\n"
    "struct moe_qkv_strided_params {\n"
    "    uint seq_q;\n"
    "    uint pos_offset;\n"
    "    uint max_seq_len;\n"
    "    uint hq;\n"
    "    uint hkv;\n"
    "    uint d;\n"
    "    uint n_qkv;\n"
    "    uint interleaved;\n"
    "    uint has_qk_norm;\n"
    "    float eps;\n"
    "};\n"
    "\n"
    "struct moe_qkv_paged_params {\n"
    "    uint batch;\n"
    "    uint seq_q;\n"
    "    uint max_seq_kv;\n"
    "    uint hq;\n"
    "    uint hkv;\n"
    "    uint d;\n"
    "    uint n_qkv;\n"
    "    uint block_size;\n"
    "    uint num_blocks;\n"
    "    uint max_blocks_per_seq;\n"
    "    uint interleaved;\n"
    "    uint has_qk_norm;\n"
    "    uint kv_gs;\n"
    "    uint ng;\n"
    "    uint kv_has_zeros;\n"
    "    float eps;\n"
    "};\n"
    "\n"
    "struct moe_attn_tr_params {\n"
    "    uint batch;\n"
    "    uint hq;\n"
    "    uint seq_q;\n"
    "    uint d;\n"
    "};\n"
    "\n"
    "struct moe_gather_last_params {\n"
    "    uint batch;\n"
    "    uint seq_q;\n"
    "    uint hidden_dim;\n"
    "};\n"
    "\n"
    "struct moe_argmax_params {\n"
    "    uint vocab_size;\n"
    "    uint num_blocks;\n"
    "    uint batch;\n"
    "    uint pad;\n"
    "    ulong row_off;\n"
    "    ulong row_stride;\n"
    "};\n"
    "\n"
    "struct moe_f16_gemm_params {\n"
    "    uint m;\n"
    "    uint n;\n"
    "    uint k;\n"
    "    uint tiles_m;\n"
    "    uint tiles_n;\n"
    "};\n"
    "\n"
    "kernel void llm_moe_embed_f16(\n"
    "    device const uint *tokens [[buffer(0)]],\n"
    "    device const half *embed_w [[buffer(1)]],\n"
    "    device half *out [[buffer(2)]],\n"
    "    constant moe_embed_params &p [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint h8 = p.hidden_dim >> 3;\n"
    "    ulong total = ulong(p.seq_q) * ulong(h8);\n"
    "    if (ulong(gid) >= total) return;\n"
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
    "kernel void llm_moe_embed_w4a16(\n"
    "    device const uint *tokens [[buffer(0)]],\n"
    "    device const uchar *embed_w [[buffer(1)]],\n"
    "    device const half *embed_s [[buffer(2)]],\n"
    "    device const uchar *embed_z [[buffer(3)]],\n"
    "    device half *out [[buffer(4)]],\n"
    "    constant moe_embed_params &p [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint h8 = p.hidden_dim >> 3;\n"
    "    ulong total = ulong(p.seq_q) * ulong(h8);\n"
    "    if (ulong(gid) >= total) return;\n"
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
    "// Fused per-head QK-RMSNorm (optional, float32) + RoPE (float32) helper.\n"
    "// Executed by one 32-thread simdgroup over head_dim in {64, 128}.\n"
    "static inline void qknorm_rope_to_device(\n"
    "    device const half *src,\n"
    "    device half *dst,\n"
    "    device const half *nw,\n"
    "    device const float *cos_tbl,\n"
    "    device const float *sin_tbl,\n"
    "    uint pos, uint d, uint interleaved, uint has_qk_norm, float eps, ushort ti)\n"
    "{\n"
    "    uint u = uint(ti);\n"
    "    if (d == 64u) {\n"
    "        uint i0 = (interleaved == 0u) ? u : (u << 1);\n"
    "        uint i1 = (interleaved == 0u) ? (u + 32u) : (i0 + 1u);\n"
    "        float x0 = float(src[i0]);\n"
    "        float x1 = float(src[i1]);\n"
    "        if (has_qk_norm != 0u) {\n"
    "            float ss = simd_sum(x0 * x0 + x1 * x1);\n"
    "            float inv = rsqrt(ss * (1.0f / 64.0f) + eps);\n"
    "            x0 = x0 * inv * float(nw[i0]);\n"
    "            x1 = x1 * inv * float(nw[i1]);\n"
    "        }\n"
    "        ulong toff = ulong(pos) * 32ul + ulong(u);\n"
    "        float cv = cos_tbl[toff];\n"
    "        float sv = sin_tbl[toff];\n"
    "        dst[i0] = half(x0 * cv - x1 * sv);\n"
    "        dst[i1] = half(x1 * cv + x0 * sv);\n"
    "    } else {\n"
    "        uint i0 = (interleaved == 0u) ? u : (u << 1);\n"
    "        uint i1 = (interleaved == 0u) ? (u + 64u) : (i0 + 1u);\n"
    "        uint i2 = (interleaved == 0u) ? (u + 32u) : (i0 + 64u);\n"
    "        uint i3 = (interleaved == 0u) ? (u + 96u) : (i2 + 1u);\n"
    "        float x0 = float(src[i0]);\n"
    "        float x1 = float(src[i1]);\n"
    "        float x2 = float(src[i2]);\n"
    "        float x3 = float(src[i3]);\n"
    "        if (has_qk_norm != 0u) {\n"
    "            float ss = simd_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3));\n"
    "            float inv = rsqrt(ss * (1.0f / 128.0f) + eps);\n"
    "            x0 = x0 * inv * float(nw[i0]);\n"
    "            x1 = x1 * inv * float(nw[i1]);\n"
    "            x2 = x2 * inv * float(nw[i2]);\n"
    "            x3 = x3 * inv * float(nw[i3]);\n"
    "        }\n"
    "        ulong t0 = ulong(pos) * 64ul + ulong(u);\n"
    "        ulong t1 = t0 + 32ul;\n"
    "        float c0 = cos_tbl[t0], s0 = sin_tbl[t0];\n"
    "        float c1 = cos_tbl[t1], s1 = sin_tbl[t1];\n"
    "        dst[i0] = half(x0 * c0 - x1 * s0);\n"
    "        dst[i1] = half(x1 * c0 + x0 * s0);\n"
    "        dst[i2] = half(x2 * c1 - x3 * s1);\n"
    "        dst[i3] = half(x3 * c1 + x2 * s1);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void qknorm_rope_to_tg(\n"
    "    device const half *src,\n"
    "    threadgroup half *dst,\n"
    "    device const half *nw,\n"
    "    device const float *cos_tbl,\n"
    "    device const float *sin_tbl,\n"
    "    uint pos, uint d, uint interleaved, uint has_qk_norm, float eps, ushort ti)\n"
    "{\n"
    "    uint u = uint(ti);\n"
    "    if (d == 64u) {\n"
    "        uint i0 = (interleaved == 0u) ? u : (u << 1);\n"
    "        uint i1 = (interleaved == 0u) ? (u + 32u) : (i0 + 1u);\n"
    "        float x0 = float(src[i0]);\n"
    "        float x1 = float(src[i1]);\n"
    "        if (has_qk_norm != 0u) {\n"
    "            float ss = simd_sum(x0 * x0 + x1 * x1);\n"
    "            float inv = rsqrt(ss * (1.0f / 64.0f) + eps);\n"
    "            x0 = x0 * inv * float(nw[i0]);\n"
    "            x1 = x1 * inv * float(nw[i1]);\n"
    "        }\n"
    "        ulong toff = ulong(pos) * 32ul + ulong(u);\n"
    "        float cv = cos_tbl[toff];\n"
    "        float sv = sin_tbl[toff];\n"
    "        dst[i0] = half(x0 * cv - x1 * sv);\n"
    "        dst[i1] = half(x1 * cv + x0 * sv);\n"
    "    } else {\n"
    "        uint i0 = (interleaved == 0u) ? u : (u << 1);\n"
    "        uint i1 = (interleaved == 0u) ? (u + 64u) : (i0 + 1u);\n"
    "        uint i2 = (interleaved == 0u) ? (u + 32u) : (i0 + 64u);\n"
    "        uint i3 = (interleaved == 0u) ? (u + 96u) : (i2 + 1u);\n"
    "        float x0 = float(src[i0]);\n"
    "        float x1 = float(src[i1]);\n"
    "        float x2 = float(src[i2]);\n"
    "        float x3 = float(src[i3]);\n"
    "        if (has_qk_norm != 0u) {\n"
    "            float ss = simd_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3));\n"
    "            float inv = rsqrt(ss * (1.0f / 128.0f) + eps);\n"
    "            x0 = x0 * inv * float(nw[i0]);\n"
    "            x1 = x1 * inv * float(nw[i1]);\n"
    "            x2 = x2 * inv * float(nw[i2]);\n"
    "            x3 = x3 * inv * float(nw[i3]);\n"
    "        }\n"
    "        ulong t0 = ulong(pos) * 64ul + ulong(u);\n"
    "        ulong t1 = t0 + 32ul;\n"
    "        float c0 = cos_tbl[t0], s0 = sin_tbl[t0];\n"
    "        float c1 = cos_tbl[t1], s1 = sin_tbl[t1];\n"
    "        dst[i0] = half(x0 * c0 - x1 * s0);\n"
    "        dst[i1] = half(x1 * c0 + x0 * s0);\n"
    "        dst[i2] = half(x2 * c1 - x3 * s1);\n"
    "        dst[i3] = half(x3 * c1 + x2 * s1);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_moe_qkv_strided(\n"
    "    device const half *qkv [[buffer(0)]],\n"
    "    device half *q_out [[buffer(1)]],\n"
    "    device half *k_cache [[buffer(2)]],\n"
    "    device half *v_cache [[buffer(3)]],\n"
    "    device const half *q_norm_w [[buffer(4)]],\n"
    "    device const half *k_norm_w [[buffer(5)]],\n"
    "    device const float *cos_tbl [[buffer(6)]],\n"
    "    device const float *sin_tbl [[buffer(7)]],\n"
    "    constant moe_qkv_strided_params &p [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint total_heads = p.hq + 2u * p.hkv;\n"
    "    ulong sg_idx = ulong(tgid) * ulong(nsg) + ulong(sg);\n"
    "    if (sg_idx >= ulong(p.seq_q) * ulong(total_heads)) return;\n"
    "    uint s = uint(sg_idx / ulong(total_heads));\n"
    "    uint hh = uint(sg_idx - ulong(s) * ulong(total_heads));\n"
    "    uint pos = p.pos_offset + s;\n"
    "    if (hh < p.hq) {\n"
    "        device const half *src = qkv + ulong(s) * p.n_qkv + ulong(hh) * p.d;\n"
    "        device half *dst = q_out + (ulong(hh) * p.seq_q + s) * p.d;\n"
    "        qknorm_rope_to_device(src, dst, q_norm_w, cos_tbl, sin_tbl,\n"
    "                              pos, p.d, p.interleaved, p.has_qk_norm, p.eps, ti);\n"
    "    } else if (hh < p.hq + p.hkv) {\n"
    "        uint kh = hh - p.hq;\n"
    "        device const half *src = qkv + ulong(s) * p.n_qkv + ulong(p.hq + kh) * p.d;\n"
    "        device half *dst = k_cache + (ulong(kh) * p.max_seq_len + pos) * p.d;\n"
    "        qknorm_rope_to_device(src, dst, k_norm_w, cos_tbl, sin_tbl,\n"
    "                              pos, p.d, p.interleaved, p.has_qk_norm, p.eps, ti);\n"
    "    } else {\n"
    "        uint vh = hh - (p.hq + p.hkv);\n"
    "        device const half *src = qkv + ulong(s) * p.n_qkv + ulong(p.hq + p.hkv + vh) * p.d;\n"
    "        device half *dst = v_cache + (ulong(vh) * p.max_seq_len + pos) * p.d;\n"
    "        if (p.d == 64u) {\n"
    "            ((device half2 *)dst)[ti] = ((device const half2 *)src)[ti];\n"
    "        } else {\n"
    "            ((device half4 *)dst)[ti] = ((device const half4 *)src)[ti];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_moe_qkv_paged_native(\n"
    "    device const half *qkv [[buffer(0)]],\n"
    "    device half *q_out [[buffer(1)]],\n"
    "    device half *k_cache [[buffer(2)]],\n"
    "    device half *v_cache [[buffer(3)]],\n"
    "    device const half *q_norm_w [[buffer(4)]],\n"
    "    device const half *k_norm_w [[buffer(5)]],\n"
    "    device const float *cos_tbl [[buffer(6)]],\n"
    "    device const float *sin_tbl [[buffer(7)]],\n"
    "    device const uint *block_tables [[buffer(8)]],\n"
    "    device const uint *seq_lens [[buffer(9)]],\n"
    "    constant moe_qkv_paged_params &p [[buffer(10)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint M = p.batch * p.seq_q;\n"
    "    uint total_heads = p.hq + 2u * p.hkv;\n"
    "    ulong sg_idx = ulong(tgid) * ulong(nsg) + ulong(sg);\n"
    "    if (sg_idx >= ulong(M) * ulong(total_heads)) return;\n"
    "    uint m = uint(sg_idx / ulong(total_heads));\n"
    "    uint hh = uint(sg_idx - ulong(m) * ulong(total_heads));\n"
    "    uint b = m / p.seq_q;\n"
    "    uint qi = m - b * p.seq_q;\n"
    "    uint sl = seq_lens[b];\n"
    "    if (hh < p.hq) {\n"
    "        uint pos = (sl >= p.seq_q && sl <= p.max_seq_kv) ? ((sl - p.seq_q) + qi) : 0u;\n"
    "        device const half *src = qkv + ulong(m) * p.n_qkv + ulong(hh) * p.d;\n"
    "        device half *dst = q_out + (((ulong(b) * p.hq + hh) * p.seq_q + qi) * p.d);\n"
    "        qknorm_rope_to_device(src, dst, q_norm_w, cos_tbl, sin_tbl,\n"
    "                              pos, p.d, p.interleaved, p.has_qk_norm, p.eps, ti);\n"
    "        return;\n"
    "    }\n"
    "    if (sl < p.seq_q || sl > p.max_seq_kv) return;\n"
    "    uint pos = (sl - p.seq_q) + qi;\n"
    "    uint lblk = pos / p.block_size;\n"
    "    uint slot = pos - lblk * p.block_size;\n"
    "    if (lblk >= p.max_blocks_per_seq) return;\n"
    "    uint pblk = block_tables[ulong(b) * p.max_blocks_per_seq + lblk];\n"
    "    if (pblk >= p.num_blocks) return;\n"
    "    if (hh < p.hq + p.hkv) {\n"
    "        uint kh = hh - p.hq;\n"
    "        ulong tok_idx = (ulong(pblk) * p.hkv + kh) * p.block_size + slot;\n"
    "        device const half *src = qkv + ulong(m) * p.n_qkv + ulong(p.hq + kh) * p.d;\n"
    "        device half *dst = k_cache + tok_idx * p.d;\n"
    "        qknorm_rope_to_device(src, dst, k_norm_w, cos_tbl, sin_tbl,\n"
    "                              pos, p.d, p.interleaved, p.has_qk_norm, p.eps, ti);\n"
    "    } else {\n"
    "        uint vh = hh - (p.hq + p.hkv);\n"
    "        ulong tok_idx = (ulong(pblk) * p.hkv + vh) * p.block_size + slot;\n"
    "        device const half *src = qkv + ulong(m) * p.n_qkv + ulong(p.hq + p.hkv + vh) * p.d;\n"
    "        device half *dst = v_cache + tok_idx * p.d;\n"
    "        if (p.d == 64u) {\n"
    "            ((device half2 *)dst)[ti] = ((device const half2 *)src)[ti];\n"
    "        } else {\n"
    "            ((device half4 *)dst)[ti] = ((device const half4 *)src)[ti];\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char llm_moe_msl_part2[] =
    "\n"
    "kernel void llm_moe_qkv_paged_i8(\n"
    "    device const half *qkv [[buffer(0)]],\n"
    "    device half *q_out [[buffer(1)]],\n"
    "    device uchar *k_cache [[buffer(2)]],\n"
    "    device uchar *v_cache [[buffer(3)]],\n"
    "    device half *k_scales [[buffer(4)]],\n"
    "    device half *v_scales [[buffer(5)]],\n"
    "    device uchar *k_zeros [[buffer(6)]],\n"
    "    device uchar *v_zeros [[buffer(7)]],\n"
    "    device const half *q_norm_w [[buffer(8)]],\n"
    "    device const half *k_norm_w [[buffer(9)]],\n"
    "    device const float *cos_tbl [[buffer(10)]],\n"
    "    device const float *sin_tbl [[buffer(11)]],\n"
    "    device const uint *block_tables [[buffer(12)]],\n"
    "    device const uint *seq_lens [[buffer(13)]],\n"
    "    constant moe_qkv_paged_params &p [[buffer(14)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    threadgroup half kv_tmp[4][128];\n"
    "    uint M = p.batch * p.seq_q;\n"
    "    uint total_heads = p.hq + 2u * p.hkv;\n"
    "    ulong sg_idx = ulong(tgid) * ulong(nsg) + ulong(sg);\n"
    "    if (sg_idx >= ulong(M) * ulong(total_heads)) return;\n"
    "    uint m = uint(sg_idx / ulong(total_heads));\n"
    "    uint hh = uint(sg_idx - ulong(m) * ulong(total_heads));\n"
    "    uint b = m / p.seq_q;\n"
    "    uint qi = m - b * p.seq_q;\n"
    "    uint sl = seq_lens[b];\n"
    "    if (hh < p.hq) {\n"
    "        uint pos = (sl >= p.seq_q && sl <= p.max_seq_kv) ? ((sl - p.seq_q) + qi) : 0u;\n"
    "        device const half *src = qkv + ulong(m) * p.n_qkv + ulong(hh) * p.d;\n"
    "        device half *dst = q_out + (((ulong(b) * p.hq + hh) * p.seq_q + qi) * p.d);\n"
    "        qknorm_rope_to_device(src, dst, q_norm_w, cos_tbl, sin_tbl,\n"
    "                              pos, p.d, p.interleaved, p.has_qk_norm, p.eps, ti);\n"
    "        return;\n"
    "    }\n"
    "    if (sl < p.seq_q || sl > p.max_seq_kv) return;\n"
    "    uint pos = (sl - p.seq_q) + qi;\n"
    "    uint lblk = pos / p.block_size;\n"
    "    uint slot = pos - lblk * p.block_size;\n"
    "    if (lblk >= p.max_blocks_per_seq) return;\n"
    "    uint pblk = block_tables[ulong(b) * p.max_blocks_per_seq + lblk];\n"
    "    if (pblk >= p.num_blocks) return;\n"
    "    bool is_k = (hh < p.hq + p.hkv);\n"
    "    uint kh = is_k ? (hh - p.hq) : (hh - p.hq - p.hkv);\n"
    "    ulong tok_idx = (ulong(pblk) * p.hkv + kh) * p.block_size + slot;\n"
    "    threadgroup half *tbuf = kv_tmp[sg];\n"
    "    if (is_k) {\n"
    "        device const half *src = qkv + ulong(m) * p.n_qkv + ulong(p.hq + kh) * p.d;\n"
    "        qknorm_rope_to_tg(src, tbuf, k_norm_w, cos_tbl, sin_tbl,\n"
    "                          pos, p.d, p.interleaved, p.has_qk_norm, p.eps, ti);\n"
    "    } else {\n"
    "        device const half *src = qkv + ulong(m) * p.n_qkv + ulong(p.hq + p.hkv + kh) * p.d;\n"
    "        if (p.d == 64u) {\n"
    "            ((threadgroup half2 *)tbuf)[ti] = ((device const half2 *)src)[ti];\n"
    "        } else {\n"
    "            ((threadgroup half4 *)tbuf)[ti] = ((device const half4 *)src)[ti];\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    device uchar *qrow = (is_k ? k_cache : v_cache) + tok_idx * p.d;\n"
    "    device half *srow = (is_k ? k_scales : v_scales) + tok_idx * p.ng;\n"
    "    device uchar *zrow = (is_k ? k_zeros : v_zeros) + tok_idx * p.ng;\n"
    "    uint epl = p.kv_gs >> 5;\n"
    "    for (uint g = 0u; g < p.ng; g++) {\n"
    "        uint c0 = g * p.kv_gs;\n"
    "        float lv[4];\n"
    "        for (uint k = 0u; k < epl; k++) {\n"
    "            lv[k] = float(tbuf[c0 + k * 32u + uint(ti)]);\n"
    "        }\n"
    "        if (p.kv_has_zeros == 0u) {\n"
    "            float ma = fabs(lv[0]);\n"
    "            for (uint k = 1u; k < epl; k++) ma = fmax(ma, fabs(lv[k]));\n"
    "            float max_abs = simd_max(ma);\n"
    "            float sc_raw = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;\n"
    "            half sc_h = half(sc_raw);\n"
    "            if (max_abs > 0.0f && float(sc_h) == 0.0f) {\n"
    "                sc_h = as_type<half>(ushort(0x0001u));\n"
    "            }\n"
    "            float sc = float(sc_h);\n"
    "            if (ti == 0u) srow[g] = sc_h;\n"
    "            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
    "            for (uint k = 0u; k < epl; k++) {\n"
    "                int qv = int(clamp(rint(lv[k] * inv), -127.0f, 127.0f));\n"
    "                qrow[c0 + k * 32u + uint(ti)] = uchar(char(qv));\n"
    "            }\n"
    "        } else {\n"
    "            float lmin = lv[0], lmax = lv[0];\n"
    "            for (uint k = 1u; k < epl; k++) {\n"
    "                lmin = fmin(lmin, lv[k]);\n"
    "                lmax = fmax(lmax, lv[k]);\n"
    "            }\n"
    "            float vmin = simd_min(lmin);\n"
    "            float vmax = simd_max(lmax);\n"
    "            float span = vmax - vmin;\n"
    "            if (span == 0.0f) {\n"
    "                if (vmin == 0.0f) {\n"
    "                    if (ti == 0u) { srow[g] = half(0.0h); zrow[g] = 0u; }\n"
    "                    for (uint k = 0u; k < epl; k++) qrow[c0 + k * 32u + uint(ti)] = 0u;\n"
    "                } else {\n"
    "                    half sc_h = half(fabs(vmin) / 255.0f);\n"
    "                    if (float(sc_h) == 0.0f) sc_h = as_type<half>(ushort(0x0001u));\n"
    "                    float sc = float(sc_h);\n"
    "                    int zp = (vmin > 0.0f) ? 0 : 255;\n"
    "                    int qv = int(clamp(rint(vmin / sc) + float(zp), 0.0f, 255.0f));\n"
    "                    if (ti == 0u) { srow[g] = sc_h; zrow[g] = uchar(zp); }\n"
    "                    for (uint k = 0u; k < epl; k++) qrow[c0 + k * 32u + uint(ti)] = uchar(qv);\n"
    "                }\n"
    "            } else {\n"
    "                half sc_h = half(span / 255.0f);\n"
    "                if (float(sc_h) == 0.0f) sc_h = as_type<half>(ushort(0x0001u));\n"
    "                float sc = float(sc_h);\n"
    "                float inv = 1.0f / sc;\n"
    "                int z = int(clamp(rint(-vmin * inv), 0.0f, 255.0f));\n"
    "                if (ti == 0u) { srow[g] = sc_h; zrow[g] = uchar(z); }\n"
    "                for (uint k = 0u; k < epl; k++) {\n"
    "                    int qv = int(clamp(rint(lv[k] * inv) + float(z), 0.0f, 255.0f));\n"
    "                    qrow[c0 + k * 32u + uint(ti)] = uchar(qv);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_moe_qkv_paged_q4(\n"
    "    device const half *qkv [[buffer(0)]],\n"
    "    device half *q_out [[buffer(1)]],\n"
    "    device uchar *k_cache [[buffer(2)]],\n"
    "    device uchar *v_cache [[buffer(3)]],\n"
    "    device half *k_scales [[buffer(4)]],\n"
    "    device half *v_scales [[buffer(5)]],\n"
    "    device uchar *k_zeros [[buffer(6)]],\n"
    "    device uchar *v_zeros [[buffer(7)]],\n"
    "    device const half *q_norm_w [[buffer(8)]],\n"
    "    device const half *k_norm_w [[buffer(9)]],\n"
    "    device const float *cos_tbl [[buffer(10)]],\n"
    "    device const float *sin_tbl [[buffer(11)]],\n"
    "    device const uint *block_tables [[buffer(12)]],\n"
    "    device const uint *seq_lens [[buffer(13)]],\n"
    "    constant moe_qkv_paged_params &p [[buffer(14)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    threadgroup half kv_tmp[4][128];\n"
    "    uint M = p.batch * p.seq_q;\n"
    "    uint total_heads = p.hq + 2u * p.hkv;\n"
    "    ulong sg_idx = ulong(tgid) * ulong(nsg) + ulong(sg);\n"
    "    if (sg_idx >= ulong(M) * ulong(total_heads)) return;\n"
    "    uint m = uint(sg_idx / ulong(total_heads));\n"
    "    uint hh = uint(sg_idx - ulong(m) * ulong(total_heads));\n"
    "    uint b = m / p.seq_q;\n"
    "    uint qi = m - b * p.seq_q;\n"
    "    uint sl = seq_lens[b];\n"
    "    if (hh < p.hq) {\n"
    "        uint pos = (sl >= p.seq_q && sl <= p.max_seq_kv) ? ((sl - p.seq_q) + qi) : 0u;\n"
    "        device const half *src = qkv + ulong(m) * p.n_qkv + ulong(hh) * p.d;\n"
    "        device half *dst = q_out + (((ulong(b) * p.hq + hh) * p.seq_q + qi) * p.d);\n"
    "        qknorm_rope_to_device(src, dst, q_norm_w, cos_tbl, sin_tbl,\n"
    "                              pos, p.d, p.interleaved, p.has_qk_norm, p.eps, ti);\n"
    "        return;\n"
    "    }\n"
    "    if (sl < p.seq_q || sl > p.max_seq_kv) return;\n"
    "    uint pos = (sl - p.seq_q) + qi;\n"
    "    uint lblk = pos / p.block_size;\n"
    "    uint slot = pos - lblk * p.block_size;\n"
    "    if (lblk >= p.max_blocks_per_seq) return;\n"
    "    uint pblk = block_tables[ulong(b) * p.max_blocks_per_seq + lblk];\n"
    "    if (pblk >= p.num_blocks) return;\n"
    "    bool is_k = (hh < p.hq + p.hkv);\n"
    "    uint kh = is_k ? (hh - p.hq) : (hh - p.hq - p.hkv);\n"
    "    ulong tok_idx = (ulong(pblk) * p.hkv + kh) * p.block_size + slot;\n"
    "    threadgroup half *tbuf = kv_tmp[sg];\n"
    "    if (is_k) {\n"
    "        device const half *src = qkv + ulong(m) * p.n_qkv + ulong(p.hq + kh) * p.d;\n"
    "        qknorm_rope_to_tg(src, tbuf, k_norm_w, cos_tbl, sin_tbl,\n"
    "                          pos, p.d, p.interleaved, p.has_qk_norm, p.eps, ti);\n"
    "    } else {\n"
    "        device const half *src = qkv + ulong(m) * p.n_qkv + ulong(p.hq + p.hkv + kh) * p.d;\n"
    "        if (p.d == 64u) {\n"
    "            ((threadgroup half2 *)tbuf)[ti] = ((device const half2 *)src)[ti];\n"
    "        } else {\n"
    "            ((threadgroup half4 *)tbuf)[ti] = ((device const half4 *)src)[ti];\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    device uchar *qrow = (is_k ? k_cache : v_cache) + tok_idx * (p.d >> 1);\n"
    "    device half *srow = (is_k ? k_scales : v_scales) + tok_idx * p.ng;\n"
    "    device uchar *zbase = is_k ? k_zeros : v_zeros;\n"
    "    uint epl = p.kv_gs >> 5;\n"
    "    uint npairs = p.kv_gs >> 1;\n"
    "    uint z_vals[4] = {0u, 0u, 0u, 0u};\n"
    "    for (uint g = 0u; g < p.ng; g++) {\n"
    "        uint c0 = g * p.kv_gs;\n"
    "        float lmin = float(tbuf[c0 + uint(ti)]);\n"
    "        float lmax = lmin;\n"
    "        for (uint k = 1u; k < epl; k++) {\n"
    "            float v = float(tbuf[c0 + k * 32u + uint(ti)]);\n"
    "            lmin = fmin(lmin, v);\n"
    "            lmax = fmax(lmax, v);\n"
    "        }\n"
    "        float vmin = simd_min(lmin);\n"
    "        float vmax = simd_max(lmax);\n"
    "        half sc_h = half(0.0h);\n"
    "        int z = 0;\n"
    "        float inv = 0.0f;\n"
    "        if (p.kv_has_zeros == 0u) {\n"
    "            float hi = (vmax > 0.0f) ? vmax : 0.0f;\n"
    "            sc_h = half(hi / 15.0f);\n"
    "            if (hi > 0.0f && float(sc_h) == 0.0f) {\n"
    "                sc_h = as_type<half>(ushort(0x0001u));\n"
    "            }\n"
    "            float sc = float(sc_h);\n"
    "            inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
    "        } else {\n"
    "            float span = vmax - vmin;\n"
    "            if (span == 0.0f) {\n"
    "                if (vmin == 0.0f) {\n"
    "                    sc_h = half(0.0h); z = 0; inv = 0.0f;\n"
    "                } else {\n"
    "                    sc_h = half(fabs(vmin) / 15.0f);\n"
    "                    if (float(sc_h) == 0.0f) sc_h = as_type<half>(ushort(0x0001u));\n"
    "                    z = (vmin > 0.0f) ? 0 : 15;\n"
    "                    inv = 1.0f / float(sc_h);\n"
    "                }\n"
    "            } else {\n"
    "                sc_h = half(span / 15.0f);\n"
    "                if (float(sc_h) == 0.0f) sc_h = as_type<half>(ushort(0x0001u));\n"
    "                inv = 1.0f / float(sc_h);\n"
    "                z = int(clamp(rint(-vmin * inv), 0.0f, 15.0f));\n"
    "            }\n"
    "            z_vals[g] = uint(z) & 0xFu;\n"
    "        }\n"
    "        if (ti == 0u) srow[g] = sc_h;\n"
    "        for (uint pi = uint(ti); pi < npairs; pi += 32u) {\n"
    "            float v0 = float(tbuf[c0 + (pi << 1)]);\n"
    "            float v1 = float(tbuf[c0 + (pi << 1) + 1u]);\n"
    "            int q0 = (inv > 0.0f) ? int(clamp(rint(v0 * inv) + float(z), 0.0f, 15.0f)) : z;\n"
    "            int q1 = (inv > 0.0f) ? int(clamp(rint(v1 * inv) + float(z), 0.0f, 15.0f)) : z;\n"
    "            qrow[(c0 >> 1) + pi] = uchar((q0 & 0xFu) | ((q1 & 0xFu) << 4));\n"
    "        }\n"
    "    }\n"
    "    if (p.kv_has_zeros != 0u && ti == 0u) {\n"
    "        if (p.ng == 1u) {\n"
    "            // Race-free 32-bit atomic CAS preserving all sibling nibbles.\n"
    "            ulong byte_idx = tok_idx >> 1;\n"
    "            ulong word_idx = byte_idx >> 2;\n"
    "            uint shift = uint(((byte_idx & 3ul) << 3) + ((tok_idx & 1ul) << 2));\n"
    "            uint mask = 0xFu << shift;\n"
    "            uint val = (z_vals[0] & 0xFu) << shift;\n"
    "            device atomic_uint *zw = (device atomic_uint *)zbase + word_idx;\n"
    "            uint old_w = atomic_load_explicit(zw, memory_order_relaxed);\n"
    "            for (;;) {\n"
    "                uint new_w = (old_w & ~mask) | val;\n"
    "                if (atomic_compare_exchange_weak_explicit(\n"
    "                        zw, &old_w, new_w, memory_order_relaxed,\n"
    "                        memory_order_relaxed)) {\n"
    "                    break;\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            ulong b0 = (tok_idx * ulong(p.ng)) >> 1;\n"
    "            zbase[b0] = uchar((z_vals[0] & 0xFu) | ((z_vals[1] & 0xFu) << 4));\n"
    "            if (p.ng == 4u) {\n"
    "                zbase[b0 + 1ul] = uchar((z_vals[2] & 0xFu) | ((z_vals[3] & 0xFu) << 4));\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char llm_moe_msl_part3[] =
    "\n"
    "kernel void llm_moe_attn_transpose(\n"
    "    device const half *src [[buffer(0)]],\n"
    "    device half *dst [[buffer(1)]],\n"
    "    constant moe_attn_tr_params &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint d8 = p.d >> 3;\n"
    "    ulong total = ulong(p.batch) * ulong(p.hq) * ulong(p.seq_q) * ulong(d8);\n"
    "    if (ulong(gid) >= total) return;\n"
    "    uint v8 = gid % d8;\n"
    "    uint tmp = gid / d8;\n"
    "    uint s = tmp % p.seq_q;\n"
    "    tmp /= p.seq_q;\n"
    "    uint h = tmp % p.hq;\n"
    "    uint b = tmp / p.hq;\n"
    "    uint off = v8 << 3;\n"
    "    ulong src_off = (((ulong(b) * p.hq + h) * p.seq_q + s) * p.d) + off;\n"
    "    ulong dst_off = ((ulong(b) * p.seq_q + s) * p.hq + h) * p.d + off;\n"
    "    *(device vec<half, 8> *)(dst + dst_off) =\n"
    "        *(device const vec<half, 8> *)(src + src_off);\n"
    "}\n"
    "\n"
    "kernel void llm_moe_res_add_f16(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const half *b [[buffer(1)]],\n"
    "    device half *out [[buffer(2)]],\n"
    "    constant ulong &nvec [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (ulong(gid) >= nvec) return;\n"
    "    vec<half, 8> av = ((device const vec<half, 8> *)a)[gid];\n"
    "    vec<half, 8> bv = ((device const vec<half, 8> *)b)[gid];\n"
    "    float4 y0 = float4(av[0], av[1], av[2], av[3]) + float4(bv[0], bv[1], bv[2], bv[3]);\n"
    "    float4 y1 = float4(av[4], av[5], av[6], av[7]) + float4(bv[4], bv[5], bv[6], bv[7]);\n"
    "    ((device vec<half, 8> *)out)[gid] =\n"
    "        vec<half, 8>(half(y0.x), half(y0.y), half(y0.z), half(y0.w),\n"
    "                     half(y1.x), half(y1.y), half(y1.z), half(y1.w));\n"
    "}\n"
    "\n"
    "kernel void llm_moe_res_add_gather_last_f16(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const half *b [[buffer(1)]],\n"
    "    device half *out [[buffer(2)]],\n"
    "    constant moe_gather_last_params &p [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint h8 = p.hidden_dim >> 3;\n"
    "    ulong total = ulong(p.batch) * ulong(h8);\n"
    "    if (ulong(gid) >= total) return;\n"
    "    uint bi = gid / h8;\n"
    "    uint c = (gid - bi * h8) << 3;\n"
    "    ulong src_off = (ulong(bi) * p.seq_q + (p.seq_q - 1u)) * p.hidden_dim + c;\n"
    "    vec<half, 8> av = *(device const vec<half, 8> *)(a + src_off);\n"
    "    vec<half, 8> bv = *(device const vec<half, 8> *)(b + src_off);\n"
    "    float4 y0 = float4(av[0], av[1], av[2], av[3]) + float4(bv[0], bv[1], bv[2], bv[3]);\n"
    "    float4 y1 = float4(av[4], av[5], av[6], av[7]) + float4(bv[4], bv[5], bv[6], bv[7]);\n"
    "    *(device vec<half, 8> *)(out + ulong(bi) * p.hidden_dim + c) =\n"
    "        vec<half, 8>(half(y0.x), half(y0.y), half(y0.z), half(y0.w),\n"
    "                     half(y1.x), half(y1.y), half(y1.z), half(y1.w));\n"
    "}\n"
    "\n"
    "static inline bool argmax_better(float ov, uint oi, float bv, uint bi)\n"
    "{\n"
    "    if (oi == 0xFFFFFFFFu) return false;\n"
    "    if (bi == 0xFFFFFFFFu) return true;\n"
    "    return (ov > bv) || (ov == bv && oi < bi);\n"
    "}\n"
    "\n"
    "kernel void llm_moe_argmax_stage1(\n"
    "    device const half *logits [[buffer(0)]],\n"
    "    device float *part_v [[buffer(1)]],\n"
    "    device uint *part_i [[buffer(2)]],\n"
    "    device uint *out_idx [[buffer(3)]],\n"
    "    constant moe_argmax_params &p [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint bi = tgid.y;\n"
    "    if (bi >= p.batch) return;\n"
    "    ulong row_base = p.row_off + ulong(bi) * p.row_stride;\n"
    "    float best_v = -INFINITY;\n"
    "    uint best_i = 0xFFFFFFFFu;\n"
    "    uint stride = p.num_blocks * 256u;\n"
    "    for (uint i = tgid.x * 256u + uint(tid); i < p.vocab_size; i += stride) {\n"
    "        float v = float(logits[row_base + ulong(i)]);\n"
    "        if (!isnan(v) && argmax_better(v, i, best_v, best_i)) {\n"
    "            best_v = v;\n"
    "            best_i = i;\n"
    "        }\n"
    "    }\n"
    "    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
    "        float ov = simd_shuffle_down(best_v, d);\n"
    "        uint oi = simd_shuffle_down(best_i, d);\n"
    "        if (argmax_better(ov, oi, best_v, best_i)) {\n"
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
    "            if (argmax_better(ov, oi, best_v, best_i)) {\n"
    "                best_v = ov;\n"
    "                best_i = oi;\n"
    "            }\n"
    "        }\n"
    "        if (simd_id == 0u) {\n"
    "            if (p.num_blocks == 1u) {\n"
    "                out_idx[bi] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;\n"
    "            } else {\n"
    "                uint slot = bi * p.num_blocks + tgid.x;\n"
    "                part_v[slot] = best_v;\n"
    "                part_i[slot] = best_i;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_moe_argmax_stage2(\n"
    "    device const float *part_v [[buffer(0)]],\n"
    "    device const uint *part_i [[buffer(1)]],\n"
    "    device uint *out_idx [[buffer(2)]],\n"
    "    constant moe_argmax_params &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint bi = tgid.y;\n"
    "    if (bi >= p.batch) return;\n"
    "    uint base = bi * p.num_blocks;\n"
    "    float best_v = (uint(tid) < p.num_blocks) ? part_v[base + tid] : -INFINITY;\n"
    "    uint best_i = (uint(tid) < p.num_blocks) ? part_i[base + tid] : 0xFFFFFFFFu;\n"
    "    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
    "        float ov = simd_shuffle_down(best_v, d);\n"
    "        uint oi = simd_shuffle_down(best_i, d);\n"
    "        if (argmax_better(ov, oi, best_v, best_i)) {\n"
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
    "            if (argmax_better(ov, oi, best_v, best_i)) {\n"
    "                best_v = ov;\n"
    "                best_i = oi;\n"
    "            }\n"
    "        }\n"
    "        if (simd_id == 0u) {\n"
    "            out_idx[bi] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_moe_f16_gemv_m1(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const half *w [[buffer(1)]],\n"
    "    device half *c [[buffer(2)]],\n"
    "    constant moe_f16_gemm_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row0 = (tgid * 4u + uint(sg)) * 4u;\n"
    "    if (row0 >= p.n) return;\n"
    "    uint k = p.k;\n"
    "    uint rows[4];\n"
    "    for (uint r = 0u; r < 4u; r++) rows[r] = min(row0 + r, p.n - 1u);\n"
    "    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    uint k8 = k >> 3;\n"
    "    for (uint idx = simd_id; idx < k8; idx += 32u) {\n"
    "        vec<half, 8> av = ((device const vec<half, 8> *)a)[idx];\n"
    "        float4 a0 = float4(av[0], av[1], av[2], av[3]);\n"
    "        float4 a1 = float4(av[4], av[5], av[6], av[7]);\n"
    "        for (uint r = 0u; r < 4u; r++) {\n"
    "            vec<half, 8> wv = ((device const vec<half, 8> *)(w + ulong(rows[r]) * k))[idx];\n"
    "            acc[r] += dot(a0, float4(wv[0], wv[1], wv[2], wv[3])) +\n"
    "                      dot(a1, float4(wv[4], wv[5], wv[6], wv[7]));\n"
    "        }\n"
    "    }\n"
    "    for (uint r = 0u; r < 4u; r++) {\n"
    "        float s = simd_sum(acc[r]);\n"
    "        if (simd_id == 0u && row0 + r < p.n) c[row0 + r] = half(s);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void llm_moe_f16_gemm_nt(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const half *w [[buffer(1)]],\n"
    "    device half *c [[buffer(2)]],\n"
    "    constant moe_f16_gemm_params &p [[buffer(3)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 32u, BN = 32u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u) / 16u];\n"
    "    threadgroup half *stage = (threadgroup half *)smem_vec;\n"
    "    uint span = 4u * p.tiles_n;\n"
    "    uint band = group / span;\n"
    "    uint first = band * 4u;\n"
    "    uint rows = min(4u, p.tiles_m - first);\n"
    "    uint within = group - band * span;\n"
    "    uint row0 = (first + within % rows) * BM;\n"
    "    uint col0 = (within / rows) * BN;\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    simdgroup_matrix<float, 8, 8> acc[2][2];\n"
    "    for (uint i = 0u; i < 2u; i++)\n"
    "        for (uint j = 0u; j < 2u; j++)\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    uint t64 = tid & 63u;\n"
    "    uint r_t = t64 >> 1, c_t = (t64 & 1u) * 8u;\n"
    "    bool is_a = tid < 64u;\n"
    "    uint k = p.k;\n"
    "    bool a_in = row0 + r_t < p.m;\n"
    "    bool w_in = col0 + r_t < p.n;\n"
    "    device const half *ap = a + ulong(a_in ? row0 + r_t : 0u) * k + c_t;\n"
    "    device const half *wp = w + ulong(w_in ? col0 + r_t : 0u) * k + c_t;\n"
    "#define LOAD_F16_STG(k0_v, stg) { \\\n"
    "    if (is_a) { \\\n"
    "        *(threadgroup vec<half, 8> *)((stg) + r_t * LDA + c_t) = \\\n"
    "            a_in ? *(device const vec<half, 8> *)(ap + (k0_v)) : vec<half, 8>(0); \\\n"
    "    } else { \\\n"
    "        threadgroup half *bs_ = (stg) + BM * LDA; \\\n"
    "        vec<half, 8> wv = w_in ? *(device const vec<half, 8> *)(wp + (k0_v)) : vec<half, 8>(0); \\\n"
    "        bs_[(c_t + 0u) * LDB + r_t] = wv[0]; bs_[(c_t + 1u) * LDB + r_t] = wv[1]; \\\n"
    "        bs_[(c_t + 2u) * LDB + r_t] = wv[2]; bs_[(c_t + 3u) * LDB + r_t] = wv[3]; \\\n"
    "        bs_[(c_t + 4u) * LDB + r_t] = wv[4]; bs_[(c_t + 5u) * LDB + r_t] = wv[5]; \\\n"
    "        bs_[(c_t + 6u) * LDB + r_t] = wv[6]; bs_[(c_t + 7u) * LDB + r_t] = wv[7]; \\\n"
    "    } }\n"
    "    LOAD_F16_STG(0u, stage)\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint cur = 0u;\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        uint kn = k0 + BK;\n"
    "        if (kn < k) { LOAD_F16_STG(kn, stage + (cur ^ 1u) * STAGE) }\n"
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
    "        if (kn < k) { cur ^= 1u; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    "    }\n"
    "#undef LOAD_F16_STG\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    constexpr uint CS = BN + PAD;\n"
    "    for (uint i = 0u; i < 2u; i++)\n"
    "        for (uint j = 0u; j < 2u; j++)\n"
    "            simdgroup_store(acc[i][j], cblk + (sg_row * 16u + i * 8u) * CS + sg_col * 16u + j * 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (row0 + BM <= p.m && col0 + BN <= p.n && (p.n & 7u) == 0u) {\n"
    "        for (uint idx = tid; idx < BM * 4u; idx += 128u) {\n"
    "            uint lr = idx >> 2, lc = (idx & 3u) << 3;\n"
    "            threadgroup const float *e = cblk + lr * CS + lc;\n"
    "            *(device vec<half, 8> *)(c + ulong(row0 + lr) * p.n + col0 + lc) =\n"
    "                vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                             half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "        }\n"
    "    } else {\n"
    "        for (uint idx = tid; idx < BM * BN; idx += 128u) {\n"
    "            uint lr = idx / BN, lc = idx - lr * BN;\n"
    "            if (row0 + lr < p.m && col0 + lc < p.n)\n"
    "                c[ulong(row0 + lr) * p.n + col0 + lc] = half(cblk[lr * CS + lc]);\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Internal Shared Attention + Layer Core & Helpers
// ---------------------------------------------------------------------------

typedef struct moe_layer_retained_w {
    id<MTLBuffer> norm_attn_w;
    id<MTLBuffer> norm_ffn_w;
    id<MTLBuffer> q_norm_w;
    id<MTLBuffer> k_norm_w;
    id<MTLBuffer> qkv_w;
    id<MTLBuffer> qkv_s;
    id<MTLBuffer> qkv_z;
    id<MTLBuffer> o_w;
    id<MTLBuffer> o_s;
    id<MTLBuffer> o_z;
    int all_shared;
} moe_layer_retained_w;

typedef struct moe_attn_core {
    bm_moe_layer_w4a16_desc desc;
    uint32_t q_dim;
    uint32_t kv_dim;
    uint32_t n_qkv;
    double *inv_freq;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal_val;
    uint64_t last_gpu_sig;

    bm_gpu_qgemm *gpu_qgemm;
    bm_sdpa_engine *sdpa;
    bm_gpu_mlops *mlops;

    id<MTLComputePipelineState> p_embed_f16;
    id<MTLComputePipelineState> p_embed_w4a16;
    id<MTLComputePipelineState> p_qkv_strided;
    id<MTLComputePipelineState> p_qkv_paged_native;
    id<MTLComputePipelineState> p_qkv_paged_i8;
    id<MTLComputePipelineState> p_qkv_paged_q4;
    id<MTLComputePipelineState> p_attn_tr;
    id<MTLComputePipelineState> p_res_add;
    id<MTLComputePipelineState> p_res_add_gather;
    id<MTLComputePipelineState> p_argmax_s1;
    id<MTLComputePipelineState> p_argmax_s2;
    id<MTLComputePipelineState> p_f16_gemv_m1;
    id<MTLComputePipelineState> p_f16_gemm_nt;

    id<MTLBuffer> dummy_buf;

    // Precomputed float32 RoPE cos/sin tables [rope_cap, head_dim / 2].
    id<MTLBuffer> cos_tbl;
    id<MTLBuffer> sin_tbl;
    uint32_t rope_cap;
    uint32_t rope_filled;

    // Shared layer scratch buffers sized for >= scratch_tokens tokens.
    uint32_t scratch_tokens;
    id<MTLBuffer> sc_qkv;     // [M, n_qkv] FP16
    id<MTLBuffer> sc_q;       // [M, q_dim] FP16 (also attn transpose dst)
    id<MTLBuffer> sc_attn_o;  // [M, q_dim] FP16
    id<MTLBuffer> sc_h1;      // [M, hidden_dim] FP16
    id<MTLBuffer> sc_o_out;   // [M, hidden_dim] FP16
    id<MTLBuffer> sc_res_mid; // [M, hidden_dim] FP16
    id<MTLBuffer> sc_h2;      // [M, hidden_dim] FP16
    id<MTLBuffer> sc_moe_out; // [M, hidden_dim] FP16

    // Cached whole-machine hetero attention projections for hetero_seq_q.
    uint32_t hetero_seq_q;
    bm_qgemm_hetero *h_qkv;
    bm_qgemm_hetero *h_o;
} moe_attn_core;

struct bm_moe_layer_w4a16 {
    moe_attn_core core;
    moe_layer_retained_w w;
    bm_moe_w4a16 *moe;
    int moe_all_shared;
    pthread_mutex_t lock;
};

struct bm_llm_moe_w4a16 {
    bm_llm_moe_w4a16_desc desc;
    moe_attn_core core;

    id<MTLBuffer> embed_w;
    id<MTLBuffer> embed_s;
    id<MTLBuffer> embed_z;
    id<MTLBuffer> norm_final_w;
    id<MTLBuffer> lm_head_w;
    id<MTLBuffer> lm_head_s;
    id<MTLBuffer> lm_head_z;
    int top_weights_shared;

    moe_layer_retained_w *layers;
    bm_moe_w4a16 **layer_moe;  // [num_layers] non-owning aliases into unique_moe
    bm_moe_w4a16 **unique_moe; // [num_unique_moe] owned handles
    uint32_t num_unique_moe;
    int all_weights_shared;

    id<MTLBuffer> sc_argmax_v;
    id<MTLBuffer> sc_argmax_i;
    id<MTLBuffer> sc_argmax; // [BM_LLM_MOE_PAGED_MAX_BATCH] uint32_t
    id<MTLBuffer> sc_logits_b;
    uint32_t sc_logits_rows;

    uint32_t llm_scratch_tokens;
    id<MTLBuffer> sc_tokens;
    id<MTLBuffer> sc_h[2];

    uint32_t hetero_lm_rows;
    bm_qgemm_hetero *h_lm_head;

    pthread_mutex_t lock;
};

static pthread_once_t llm_moe_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t llm_moe_pcores = 1u;

static void detect_llm_moe_pcores(void)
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
    llm_moe_pcores = c;
}

static uint32_t get_llm_moe_pcores(void)
{
    pthread_once(&llm_moe_pcores_once, detect_llm_moe_pcores);
    return llm_moe_pcores;
}

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    return __builtin_mul_overflow(a, b, out);
}

static inline uint32_t gs_shift(uint32_t gs)
{
    if (gs == 32u) {
        return 5u;
    }
    if (gs == 64u) {
        return 6u;
    }
    return 7u;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static int valid_mode(bm_llm_moe_mode mode)
{
    return mode == BM_LLM_MOE_AUTO || mode == BM_LLM_MOE_GPU ||
           mode == BM_LLM_MOE_HETERO;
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

static int should_use_hetero_layer(const bm_moe_layer_w4a16_desc *d,
                                   uint32_t seq_q)
{
    if (seq_q < BM_LLM_MOE_HETERO_MIN_SEQ) {
        return 0;
    }
    bm_moe_w4a16_plan mp;
    if (bm_moe_w4a16_plan_make(&d->moe, seq_q, &mp) != BM_OK) {
        return 0;
    }
    return mp.recommend_hetero != 0u;
}

static bm_sdpa_desc make_sdpa_desc(const bm_moe_layer_w4a16_desc *d,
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

static bm_sdpa_paged_desc make_sdpa_paged_desc(
    const bm_moe_layer_w4a16_desc *d,
    const bm_llm_moe_w4a16_paged_kv_desc *pd)
{
    bm_sdpa_paged_desc sd = {
        .batch = pd->batch,
        .heads_q = d->heads_q,
        .heads_kv = d->heads_kv,
        .seq_q = pd->seq_q,
        .max_seq_kv = pd->max_seq_kv,
        .head_dim = d->head_dim,
        .block_size = pd->block_size,
        .num_blocks = pd->num_blocks,
        .max_blocks_per_seq = pd->max_blocks_per_seq,
        .group_size = pd->kv_group_size,
        .scale = 1.0f / sqrtf((float)d->head_dim),
        .causal = (pd->seq_q > 1u) ? 1 : 0,
        .dtype = BM_SDPA_F16,
        .kv_format = pd->kv_format,
        .has_zeros = pd->kv_has_zeros,
    };
    return sd;
}

// ---------------------------------------------------------------------------
// Descriptor & Paged Descriptor Validation
// ---------------------------------------------------------------------------

bm_status bm_moe_layer_w4a16_desc_check(const bm_moe_layer_w4a16_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->hidden_dim < BM_MOE_MIN_DIM || desc->heads_q == 0u ||
        desc->heads_kv == 0u || (desc->heads_q % desc->heads_kv) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->head_dim != 64u && desc->head_dim != 128u) {
        return BM_ERR_ARG;
    }
    if (!bm_qgemm_group_size_valid(desc->attn_group_size)) {
        return BM_ERR_ARG;
    }
    if (desc->attn_has_zeros != 0 && desc->attn_has_zeros != 1) {
        return BM_ERR_ARG;
    }
    if (desc->has_qk_norm != 0 && desc->has_qk_norm != 1) {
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

    bm_status st = bm_moe_w4a16_desc_check(&desc->moe);
    if (st != BM_OK) {
        return st;
    }
    if (desc->moe.hidden != desc->hidden_dim) {
        return BM_ERR_ARG;
    }

    uint64_t q_dim64 = (uint64_t)desc->heads_q * (uint64_t)desc->head_dim;
    uint64_t kv_dim64 = (uint64_t)desc->heads_kv * (uint64_t)desc->head_dim;
    uint64_t n_qkv64 = q_dim64 + 2ull * kv_dim64;
    if (q_dim64 == 0u || q_dim64 > UINT32_MAX || kv_dim64 > UINT32_MAX ||
        n_qkv64 > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if ((desc->hidden_dim % desc->attn_group_size) != 0u ||
        ((uint32_t)q_dim64 % desc->attn_group_size) != 0u) {
        return BM_ERR_ARG;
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
    const size_t qd = (size_t)q_dim64;
    const size_t nqkv = (size_t)n_qkv64;
    const uint32_t gs = desc->attn_group_size;
    size_t sc_qkv = bm_qgemm_scales_count(nqkv, h, gs);
    size_t sc_o = bm_qgemm_scales_count(h, qd, gs);
    if (bm_qgemm_w_bytes(nqkv, h) == 0u || bm_qgemm_w_bytes(h, qd) == 0u ||
        sc_qkv == 0u || sc_o == 0u || mul_sz_ovf(sc_qkv, 2u, &s_bytes) ||
        mul_sz_ovf(sc_o, 2u, &s_bytes) ||
        (desc->attn_has_zeros && (bm_qgemm_zeros_bytes(nqkv, h, gs) == 0u ||
                                  bm_qgemm_zeros_bytes(h, qd, gs) == 0u))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_llm_moe_w4a16_desc_check(const bm_llm_moe_w4a16_desc *desc)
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

    bm_status st = bm_moe_layer_w4a16_desc_check(&desc->layer);
    if (st != BM_OK) {
        return st;
    }

    const size_t v = desc->vocab_size;
    const size_t h = desc->layer.hidden_dim;
    const uint32_t gs = desc->layer.attn_group_size;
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

static bm_status check_layer_paged_desc(
    const bm_moe_layer_w4a16_desc *ld,
    const bm_llm_moe_w4a16_paged_kv_desc *pd, bm_sdpa_paged_plan *plan_out)
{
    if (ld == NULL || pd == NULL) {
        return BM_ERR_ARG;
    }
    if (pd->batch == 0u || pd->batch > BM_LLM_MOE_PAGED_MAX_BATCH ||
        pd->seq_q == 0u || pd->seq_q > BM_LLM_MOE_PAGED_MAX_SEQ_Q ||
        pd->max_seq_kv == 0u || pd->max_seq_kv > ld->max_seq_len) {
        return BM_ERR_ARG;
    }
    if (pd->kv_has_zeros != 0 && pd->kv_has_zeros != 1) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_desc sd = make_sdpa_paged_desc(ld, pd);
    return bm_sdpa_paged_plan_make(&sd, plan_out);
}

bm_status bm_llm_moe_w4a16_paged_desc_check(
    const bm_llm_moe_w4a16_desc *desc,
    const bm_llm_moe_w4a16_paged_kv_desc *paged_desc)
{
    bm_status st = bm_llm_moe_w4a16_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    return check_layer_paged_desc(&desc->layer, paged_desc, NULL);
}

// ---------------------------------------------------------------------------
// Core Resource Management (Pipelines, RoPE Tables, Scratch, Event Wait)
// ---------------------------------------------------------------------------

static void core_free_hetero(moe_attn_core *c)
{
    bm_qgemm_hetero_free(c->h_qkv);
    bm_qgemm_hetero_free(c->h_o);
    c->h_qkv = NULL;
    c->h_o = NULL;
    c->hetero_seq_q = 0u;
}

static void core_drain_gpu(moe_attn_core *c)
{
    if (c->event != nil && c->last_gpu_sig > 0u &&
        c->event.signaledValue < c->last_gpu_sig) {
        [c->event waitUntilSignaledValue:c->last_gpu_sig
                               timeoutMS:BM_LLM_MOE_TIMEOUT_MS];
    }
}

static void core_destroy(moe_attn_core *c)
{
    core_drain_gpu(c);
    core_free_hetero(c);
    bm_gpu_qgemm_free(c->gpu_qgemm);
    bm_sdpa_free(c->sdpa);
    bm_gpu_mlops_free(c->mlops);
    free(c->inv_freq);
    c->gpu_qgemm = NULL;
    c->sdpa = NULL;
    c->mlops = NULL;
    c->inv_freq = NULL;
    c->p_embed_f16 = nil;
    c->p_embed_w4a16 = nil;
    c->p_qkv_strided = nil;
    c->p_qkv_paged_native = nil;
    c->p_qkv_paged_i8 = nil;
    c->p_qkv_paged_q4 = nil;
    c->p_attn_tr = nil;
    c->p_res_add = nil;
    c->p_res_add_gather = nil;
    c->p_argmax_s1 = nil;
    c->p_argmax_s2 = nil;
    c->p_f16_gemv_m1 = nil;
    c->p_f16_gemm_nt = nil;
    c->dummy_buf = nil;
    c->cos_tbl = nil;
    c->sin_tbl = nil;
    c->sc_qkv = nil;
    c->sc_q = nil;
    c->sc_attn_o = nil;
    c->sc_h1 = nil;
    c->sc_o_out = nil;
    c->sc_res_mid = nil;
    c->sc_h2 = nil;
    c->sc_moe_out = nil;
    c->event = nil;
    c->queue = nil;
    c->device = nil;
}

static bm_status core_init(moe_attn_core *c, void *device, void *queue,
                           const bm_moe_layer_w4a16_desc *desc, char *message,
                           size_t message_size)
{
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
    if (q != nil && ![q.device isEqual:dev]) {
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

    c->desc = *desc;
    c->q_dim = desc->heads_q * desc->head_dim;
    c->kv_dim = desc->heads_kv * desc->head_dim;
    c->n_qkv = c->q_dim + 2u * c->kv_dim;
    c->device = dev;
    c->queue = q;
    c->event = ev;

    const uint32_t hd = desc->head_dim / 2u;
    c->inv_freq = malloc((size_t)hd * sizeof(double));
    if (c->inv_freq == NULL) {
        set_msg(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    for (uint32_t j = 0u; j < hd; j++) {
        c->inv_freq[j] =
            pow((double)desc->rope_theta, -2.0 * (double)j / (double)desc->head_dim);
    }

    c->dummy_buf =
        [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
    if (c->dummy_buf == nil) {
        set_msg(message, message_size, "cannot allocate dummy buffer");
        return BM_ERR_MEMORY;
    }
    memset(c->dummy_buf.contents, 0, 256u);

    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    NSString *src =
        [NSString stringWithFormat:@"%s%s%s", llm_moe_msl_part1,
                                   llm_moe_msl_part2, llm_moe_msl_part3];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(message, message_size,
                err ? err.localizedDescription.UTF8String
                    : "failed to compile MoE LLM Metal kernels");
        return BM_ERR_METAL;
    }

    struct {
        NSString *name;
        id<MTLComputePipelineState> __strong *slot;
    } targets[13] = {
        {@"llm_moe_embed_f16", &c->p_embed_f16},
        {@"llm_moe_embed_w4a16", &c->p_embed_w4a16},
        {@"llm_moe_qkv_strided", &c->p_qkv_strided},
        {@"llm_moe_qkv_paged_native", &c->p_qkv_paged_native},
        {@"llm_moe_qkv_paged_i8", &c->p_qkv_paged_i8},
        {@"llm_moe_qkv_paged_q4", &c->p_qkv_paged_q4},
        {@"llm_moe_attn_transpose", &c->p_attn_tr},
        {@"llm_moe_res_add_f16", &c->p_res_add},
        {@"llm_moe_res_add_gather_last_f16", &c->p_res_add_gather},
        {@"llm_moe_argmax_stage1", &c->p_argmax_s1},
        {@"llm_moe_argmax_stage2", &c->p_argmax_s2},
        {@"llm_moe_f16_gemv_m1", &c->p_f16_gemv_m1},
        {@"llm_moe_f16_gemm_nt", &c->p_f16_gemm_nt},
    };
    for (int i = 0; i < 13; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:targets[i].name];
        if (fn == nil) {
            set_msg(message, message_size, "missing MoE LLM Metal function");
            return BM_ERR_METAL;
        }
        *targets[i].slot = [dev newComputePipelineStateWithFunction:fn
                                                              error:&err];
        if (*targets[i].slot == nil) {
            set_msg(message, message_size,
                    err ? err.localizedDescription.UTF8String
                        : "failed to create MoE LLM compute pipeline");
            return BM_ERR_METAL;
        }
    }

    bm_status st =
        bm_gpu_qgemm_create(dev, q, &c->gpu_qgemm, message, message_size);
    if (st == BM_OK) {
        st = bm_gpu_qgemm_prepare(c->gpu_qgemm, 1u, c->n_qkv, desc->hidden_dim,
                                  desc->attn_group_size, desc->attn_has_zeros,
                                  message, message_size);
    }
    if (st == BM_OK) {
        st = bm_gpu_qgemm_prepare(c->gpu_qgemm, 1u, desc->hidden_dim, c->q_dim,
                                  desc->attn_group_size, desc->attn_has_zeros,
                                  message, message_size);
    }
    if (st == BM_OK) {
        st = bm_sdpa_create((__bridge void *)dev, (__bridge void *)q, &c->sdpa);
        if (st != BM_OK) {
            set_msg(message, message_size, "failed to create SDPA engine");
        }
    }
    if (st == BM_OK) {
        st = bm_gpu_mlops_create((__bridge void *)dev, (__bridge void *)q,
                                 &c->mlops);
        if (st == BM_OK) {
            st = bm_gpu_mlops_prepare(c->mlops, BM_MLOPS_F16);
        }
        if (st != BM_OK) {
            set_msg(message, message_size, "failed to prepare GPU mlops");
        }
    }
    return st;
}

static bm_status core_ensure_rope(moe_attn_core *c, uint32_t need_len,
                                  char *message, size_t message_size)
{
    if (need_len <= c->rope_filled) {
        return BM_OK;
    }
    const uint32_t hd = c->desc.head_dim / 2u;
    if (need_len > c->rope_cap) {
        core_drain_gpu(c);
        uint32_t new_cap = c->rope_cap > 0u ? c->rope_cap : 256u;
        while (new_cap < need_len) {
            if (new_cap > c->desc.max_seq_len / 2u) {
                new_cap = c->desc.max_seq_len;
                break;
            }
            new_cap *= 2u;
        }
        if (new_cap > c->desc.max_seq_len) {
            new_cap = c->desc.max_seq_len;
        }
        if (new_cap < need_len) {
            new_cap = need_len;
        }
        const size_t bytes = (size_t)new_cap * (size_t)hd * sizeof(float);
        id<MTLBuffer> nc =
            [c->device newBufferWithLength:bytes
                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> ns =
            [c->device newBufferWithLength:bytes
                                   options:MTLResourceStorageModeShared];
        if (nc == nil || ns == nil) {
            set_msg(message, message_size, "cannot allocate RoPE tables");
            return BM_ERR_MEMORY;
        }
        if (c->rope_filled > 0u) {
            size_t copy_b = (size_t)c->rope_filled * (size_t)hd * sizeof(float);
            memcpy(nc.contents, c->cos_tbl.contents, copy_b);
            memcpy(ns.contents, c->sin_tbl.contents, copy_b);
        }
        c->cos_tbl = nc;
        c->sin_tbl = ns;
        c->rope_cap = new_cap;
    }
    float *cf = (float *)c->cos_tbl.contents;
    float *sf = (float *)c->sin_tbl.contents;
    for (uint32_t p = c->rope_filled; p < need_len; p++) {
        const size_t row = (size_t)p * (size_t)hd;
        for (uint32_t j = 0u; j < hd; j++) {
            double ang = (double)p * c->inv_freq[j];
            cf[row + j] = (float)cos(ang);
            sf[row + j] = (float)sin(ang);
        }
    }
    c->rope_filled = need_len;
    return BM_OK;
}

static bm_status core_ensure_scratch(moe_attn_core *c, uint32_t tokens,
                                     char *message, size_t message_size)
{
    if (tokens <= c->scratch_tokens && c->sc_qkv != nil) {
        return BM_OK;
    }
    core_drain_gpu(c);
    size_t qkv_b = 0u, q_b = 0u, h_b = 0u;
    if (mul_sz_ovf((size_t)tokens, (size_t)c->n_qkv, &qkv_b) ||
        mul_sz_ovf(qkv_b, 2u, &qkv_b) ||
        mul_sz_ovf((size_t)tokens, (size_t)c->q_dim, &q_b) ||
        mul_sz_ovf(q_b, 2u, &q_b) ||
        mul_sz_ovf((size_t)tokens, (size_t)c->desc.hidden_dim, &h_b) ||
        mul_sz_ovf(h_b, 2u, &h_b)) {
        set_msg(message, message_size, "MoE layer scratch byte overflow");
        return BM_ERR_RANGE;
    }
    MTLResourceOptions opt = MTLResourceStorageModeShared;
    id<MTLBuffer> b_qkv = [c->device newBufferWithLength:qkv_b options:opt];
    id<MTLBuffer> b_q = [c->device newBufferWithLength:q_b options:opt];
    id<MTLBuffer> b_ao = [c->device newBufferWithLength:q_b options:opt];
    id<MTLBuffer> b_h1 = [c->device newBufferWithLength:h_b options:opt];
    id<MTLBuffer> b_oo = [c->device newBufferWithLength:h_b options:opt];
    id<MTLBuffer> b_rm = [c->device newBufferWithLength:h_b options:opt];
    id<MTLBuffer> b_h2 = [c->device newBufferWithLength:h_b options:opt];
    id<MTLBuffer> b_mo = [c->device newBufferWithLength:h_b options:opt];
    if (!b_qkv || !b_q || !b_ao || !b_h1 || !b_oo || !b_rm || !b_h2 || !b_mo) {
        set_msg(message, message_size, "cannot allocate MoE layer scratch");
        return BM_ERR_MEMORY;
    }
    c->sc_qkv = b_qkv;
    c->sc_q = b_q;
    c->sc_attn_o = b_ao;
    c->sc_h1 = b_h1;
    c->sc_o_out = b_oo;
    c->sc_res_mid = b_rm;
    c->sc_h2 = b_h2;
    c->sc_moe_out = b_mo;
    c->scratch_tokens = tokens;
    return BM_OK;
}

static bm_status core_ensure_hetero(moe_attn_core *c, uint32_t seq_q,
                                    char *message, size_t message_size)
{
    if (c->hetero_seq_q == seq_q && c->h_qkv != NULL && c->h_o != NULL) {
        return BM_OK;
    }
    core_free_hetero(c);
    const bm_moe_layer_w4a16_desc *d = &c->desc;
    bm_status st = bm_qgemm_hetero_create(
        c->device, c->queue, seq_q, c->n_qkv, d->hidden_dim, d->attn_group_size,
        d->attn_has_zeros, &c->h_qkv, message, message_size);
    if (st == BM_OK) {
        st = bm_qgemm_hetero_create(c->device, c->queue, seq_q, d->hidden_dim,
                                    c->q_dim, d->attn_group_size,
                                    d->attn_has_zeros, &c->h_o, message,
                                    message_size);
    }
    if (st != BM_OK) {
        core_free_hetero(c);
        return st;
    }
    c->hetero_seq_q = seq_q;
    return BM_OK;
}

static bm_status core_wait_cb(moe_attn_core *c, id<MTLCommandBuffer> cb,
                              double *gpu_ns_out)
{
    uint64_t sig = ++c->signal_val;
    [cb encodeSignalEvent:c->event value:sig];
    [cb commit];
    c->last_gpu_sig = sig;

    if (gpu_ns_out != NULL) {
        BOOL ok = [c->event waitUntilSignaledValue:sig
                                         timeoutMS:BM_LLM_MOE_TIMEOUT_MS];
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
    uint64_t spin_until = bm_cpu_now_ns() + BM_LLM_MOE_SPIN_NS;
    BOOL ok = YES;
    while (c->event.signaledValue < sig) {
        if (bm_cpu_now_ns() > spin_until) {
            ok = [c->event waitUntilSignaledValue:sig
                                        timeoutMS:BM_LLM_MOE_TIMEOUT_MS];
            break;
        }
        __asm__ volatile("yield");
    }
    if (!ok || cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return BM_OK;
}

static bm_status retain_layer_weights(const bm_moe_layer_w4a16_desc *d,
                                      uint32_t q_dim, uint32_t n_qkv,
                                      const bm_moe_layer_w4a16_weights *w,
                                      moe_layer_retained_w *out)
{
    if (w == NULL) {
        return BM_ERR_ARG;
    }
    const size_t h = d->hidden_dim;
    const uint32_t gs = d->attn_group_size;
    const size_t nw_b = h * 2u;
    const size_t qkn_b = (size_t)d->head_dim * 2u;
    const size_t qkv_wb = bm_qgemm_w_bytes(n_qkv, h);
    const size_t qkv_sb = bm_qgemm_scales_count(n_qkv, h, gs) * 2u;
    const size_t o_wb = bm_qgemm_w_bytes(h, q_dim);
    const size_t o_sb = bm_qgemm_scales_count(h, q_dim, gs) * 2u;

    if (!buf_ok(w->norm_attn_w, nw_b, 0) || !buf_ok(w->norm_ffn_w, nw_b, 0) ||
        !buf_ok(w->qkv_w, qkv_wb, 0) || !buf_ok(w->qkv_s, qkv_sb, 0) ||
        !buf_ok(w->o_w, o_wb, 0) || !buf_ok(w->o_s, o_sb, 0)) {
        return BM_ERR_ARG;
    }
    if (d->has_qk_norm) {
        if (!buf_ok(w->q_norm_w, qkn_b, 0) || !buf_ok(w->k_norm_w, qkn_b, 0)) {
            return BM_ERR_ARG;
        }
    } else if (w->q_norm_w != NULL || w->k_norm_w != NULL) {
        return BM_ERR_ARG;
    }
    const size_t qkv_zb =
        d->attn_has_zeros ? bm_qgemm_zeros_bytes(n_qkv, h, gs) : 0u;
    const size_t o_zb =
        d->attn_has_zeros ? bm_qgemm_zeros_bytes(h, q_dim, gs) : 0u;
    if (d->attn_has_zeros) {
        if (!buf_ok(w->qkv_z, qkv_zb, 0) || !buf_ok(w->o_z, o_zb, 0)) {
            return BM_ERR_ARG;
        }
    } else if (w->qkv_z != NULL || w->o_z != NULL) {
        return BM_ERR_ARG;
    }

    out->norm_attn_w = (__bridge id<MTLBuffer>)w->norm_attn_w;
    out->norm_ffn_w = (__bridge id<MTLBuffer>)w->norm_ffn_w;
    out->q_norm_w = (__bridge id<MTLBuffer>)w->q_norm_w;
    out->k_norm_w = (__bridge id<MTLBuffer>)w->k_norm_w;
    out->qkv_w = (__bridge id<MTLBuffer>)w->qkv_w;
    out->qkv_s = (__bridge id<MTLBuffer>)w->qkv_s;
    out->qkv_z = (__bridge id<MTLBuffer>)w->qkv_z;
    out->o_w = (__bridge id<MTLBuffer>)w->o_w;
    out->o_s = (__bridge id<MTLBuffer>)w->o_s;
    out->o_z = (__bridge id<MTLBuffer>)w->o_z;
    out->all_shared =
        buf_ok(w->norm_attn_w, nw_b, 1) && buf_ok(w->norm_ffn_w, nw_b, 1) &&
        (!d->has_qk_norm || (buf_ok(w->q_norm_w, qkn_b, 1) &&
                             buf_ok(w->k_norm_w, qkn_b, 1))) &&
        buf_ok(w->qkv_w, qkv_wb, 1) && buf_ok(w->qkv_s, qkv_sb, 1) &&
        buf_ok(w->o_w, o_wb, 1) && buf_ok(w->o_s, o_sb, 1) &&
        (!d->attn_has_zeros ||
         (buf_ok(w->qkv_z, qkv_zb, 1) && buf_ok(w->o_z, o_zb, 1)));
    return BM_OK;
}

static int moe_weights_all_shared(const bm_moe_w4a16_desc *d,
                                  const bm_moe_w4a16_weights *w)
{
    bm_moe_w4a16_plan mp;
    if (bm_moe_w4a16_plan_make(d, 1u, &mp) != BM_OK) {
        return 0;
    }
    return buf_ok(w->w_router, mp.router_bytes, 1) &&
           buf_ok(w->w_gate, mp.gate_w_bytes, 1) &&
           buf_ok(w->s_gate, mp.gate_s_bytes, 1) &&
           buf_ok(w->w_up, mp.gate_w_bytes, 1) &&
           buf_ok(w->s_up, mp.gate_s_bytes, 1) &&
           buf_ok(w->w_down, mp.down_w_bytes, 1) &&
           buf_ok(w->s_down, mp.down_s_bytes, 1) &&
           (!d->has_zeros || (buf_ok(w->z_gate, mp.gate_z_bytes, 1) &&
                              buf_ok(w->z_up, mp.gate_z_bytes, 1) &&
                              buf_ok(w->z_down, mp.down_z_bytes, 1)));
}

static void release_layer_weights(moe_layer_retained_w *w)
{
    w->norm_attn_w = nil;
    w->norm_ffn_w = nil;
    w->q_norm_w = nil;
    w->k_norm_w = nil;
    w->qkv_w = nil;
    w->qkv_s = nil;
    w->qkv_z = nil;
    w->o_w = nil;
    w->o_s = nil;
    w->o_z = nil;
}

static void encode_qkv_strided(const moe_attn_core *c,
                               id<MTLComputeCommandEncoder> enc,
                               const moe_layer_retained_w *lw,
                               id<MTLBuffer> k_cache, id<MTLBuffer> v_cache,
                               uint32_t seq_q, uint32_t pos_offset)
{
    const bm_moe_layer_w4a16_desc *d = &c->desc;
    moe_qkv_strided_params qp = {
        .seq_q = seq_q,
        .pos_offset = pos_offset,
        .max_seq_len = d->max_seq_len,
        .hq = d->heads_q,
        .hkv = d->heads_kv,
        .d = d->head_dim,
        .n_qkv = c->n_qkv,
        .interleaved = (d->rope_layout == BM_ROPE_INTERLEAVED) ? 1u : 0u,
        .has_qk_norm = d->has_qk_norm ? 1u : 0u,
        .eps = d->eps,
    };
    id<MTLBuffer> qnw = d->has_qk_norm ? lw->q_norm_w : c->dummy_buf;
    id<MTLBuffer> knw = d->has_qk_norm ? lw->k_norm_w : c->dummy_buf;
    const uint64_t total_sg =
        (uint64_t)seq_q * (uint64_t)(d->heads_q + 2u * d->heads_kv);
    const uint32_t nsg = 4u;
    [enc setComputePipelineState:c->p_qkv_strided];
    [enc setBuffer:c->sc_qkv offset:0 atIndex:0];
    [enc setBuffer:c->sc_q offset:0 atIndex:1];
    [enc setBuffer:k_cache offset:0 atIndex:2];
    [enc setBuffer:v_cache offset:0 atIndex:3];
    [enc setBuffer:qnw offset:0 atIndex:4];
    [enc setBuffer:knw offset:0 atIndex:5];
    [enc setBuffer:c->cos_tbl offset:0 atIndex:6];
    [enc setBuffer:c->sin_tbl offset:0 atIndex:7];
    [enc setBytes:&qp length:sizeof qp atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(
                                  (NSUInteger)((total_sg + nsg - 1u) / nsg), 1u,
                                  1u)
        threadsPerThreadgroup:MTLSizeMake(nsg * 32u, 1u, 1u)];
}

static void encode_qkv_paged(const moe_attn_core *c,
                             id<MTLComputeCommandEncoder> enc,
                             const moe_layer_retained_w *lw,
                             const bm_llm_moe_w4a16_paged_kv_desc *pd,
                             id<MTLBuffer> k_cache, id<MTLBuffer> v_cache,
                             id<MTLBuffer> k_scales, id<MTLBuffer> v_scales,
                             id<MTLBuffer> k_zeros, id<MTLBuffer> v_zeros,
                             id<MTLBuffer> block_tables, id<MTLBuffer> seq_lens)
{
    const bm_moe_layer_w4a16_desc *d = &c->desc;
    const uint32_t ng =
        (pd->kv_format == BM_SDPA_KV_NATIVE) ? 0u : (d->head_dim / pd->kv_group_size);
    moe_qkv_paged_params qp = {
        .batch = pd->batch,
        .seq_q = pd->seq_q,
        .max_seq_kv = pd->max_seq_kv,
        .hq = d->heads_q,
        .hkv = d->heads_kv,
        .d = d->head_dim,
        .n_qkv = c->n_qkv,
        .block_size = pd->block_size,
        .num_blocks = pd->num_blocks,
        .max_blocks_per_seq = pd->max_blocks_per_seq,
        .interleaved = (d->rope_layout == BM_ROPE_INTERLEAVED) ? 1u : 0u,
        .has_qk_norm = d->has_qk_norm ? 1u : 0u,
        .kv_gs = pd->kv_group_size,
        .ng = ng,
        .kv_has_zeros = pd->kv_has_zeros ? 1u : 0u,
        .eps = d->eps,
    };
    id<MTLBuffer> qnw = d->has_qk_norm ? lw->q_norm_w : c->dummy_buf;
    id<MTLBuffer> knw = d->has_qk_norm ? lw->k_norm_w : c->dummy_buf;
    const uint64_t total_sg = (uint64_t)pd->batch * (uint64_t)pd->seq_q *
                              (uint64_t)(d->heads_q + 2u * d->heads_kv);
    const uint32_t nsg = 4u;

    if (pd->kv_format == BM_SDPA_KV_NATIVE) {
        [enc setComputePipelineState:c->p_qkv_paged_native];
        [enc setBuffer:c->sc_qkv offset:0 atIndex:0];
        [enc setBuffer:c->sc_q offset:0 atIndex:1];
        [enc setBuffer:k_cache offset:0 atIndex:2];
        [enc setBuffer:v_cache offset:0 atIndex:3];
        [enc setBuffer:qnw offset:0 atIndex:4];
        [enc setBuffer:knw offset:0 atIndex:5];
        [enc setBuffer:c->cos_tbl offset:0 atIndex:6];
        [enc setBuffer:c->sin_tbl offset:0 atIndex:7];
        [enc setBuffer:block_tables offset:0 atIndex:8];
        [enc setBuffer:seq_lens offset:0 atIndex:9];
        [enc setBytes:&qp length:sizeof qp atIndex:10];
    } else {
        id<MTLBuffer> kz = (pd->kv_has_zeros && k_zeros != nil) ? k_zeros
                                                                : c->dummy_buf;
        id<MTLBuffer> vz = (pd->kv_has_zeros && v_zeros != nil) ? v_zeros
                                                                : c->dummy_buf;
        [enc setComputePipelineState:(pd->kv_format == BM_SDPA_KV_I8)
                                         ? c->p_qkv_paged_i8
                                         : c->p_qkv_paged_q4];
        [enc setBuffer:c->sc_qkv offset:0 atIndex:0];
        [enc setBuffer:c->sc_q offset:0 atIndex:1];
        [enc setBuffer:k_cache offset:0 atIndex:2];
        [enc setBuffer:v_cache offset:0 atIndex:3];
        [enc setBuffer:k_scales offset:0 atIndex:4];
        [enc setBuffer:v_scales offset:0 atIndex:5];
        [enc setBuffer:kz offset:0 atIndex:6];
        [enc setBuffer:vz offset:0 atIndex:7];
        [enc setBuffer:qnw offset:0 atIndex:8];
        [enc setBuffer:knw offset:0 atIndex:9];
        [enc setBuffer:c->cos_tbl offset:0 atIndex:10];
        [enc setBuffer:c->sin_tbl offset:0 atIndex:11];
        [enc setBuffer:block_tables offset:0 atIndex:12];
        [enc setBuffer:seq_lens offset:0 atIndex:13];
        [enc setBytes:&qp length:sizeof qp atIndex:14];
    }
    [enc dispatchThreadgroups:MTLSizeMake(
                                  (NSUInteger)((total_sg + nsg - 1u) / nsg), 1u,
                                  1u)
        threadsPerThreadgroup:MTLSizeMake(nsg * 32u, 1u, 1u)];
}

static void encode_attn_transpose(const moe_attn_core *c,
                                  id<MTLComputeCommandEncoder> enc,
                                  uint32_t batch, uint32_t seq_q)
{
    const bm_moe_layer_w4a16_desc *d = &c->desc;
    moe_attn_tr_params tp = {batch, d->heads_q, seq_q, d->head_dim};
    const uint64_t tot = (uint64_t)batch * d->heads_q * seq_q * (d->head_dim >> 3);
    const uint32_t tg = tot < 256u ? 64u : 256u;
    [enc setComputePipelineState:c->p_attn_tr];
    [enc setBuffer:c->sc_attn_o offset:0 atIndex:0];
    [enc setBuffer:c->sc_q offset:0 atIndex:1];
    [enc setBytes:&tp length:sizeof tp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot + tg - 1u) / tg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_res_add(const moe_attn_core *c,
                           id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a,
                           id<MTLBuffer> b, id<MTLBuffer> out_buf,
                           uint32_t tokens)
{
    const uint64_t nvec = ((uint64_t)tokens * c->desc.hidden_dim) >> 3;
    const uint32_t tg = nvec < 256u ? 64u : 256u;
    [enc setComputePipelineState:c->p_res_add];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:out_buf offset:0 atIndex:2];
    [enc setBytes:&nvec length:sizeof nvec atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nvec + tg - 1u) / tg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

// Encodes one layer's core GPU path assuming c->sc_h1 already holds
// RMSNorm(x_buf, lw->norm_attn_w) and leaves res_mid in c->sc_res_mid and MoE
// FFN output in c->sc_moe_out.
static bm_status encode_layer_body_strided(
    moe_attn_core *c, id<MTLCommandBuffer> cb, const moe_layer_retained_w *lw,
    bm_moe_w4a16 *moe, id<MTLBuffer> x_buf, id<MTLBuffer> k_cache,
    id<MTLBuffer> v_cache, uint32_t seq_q, uint32_t pos_offset)
{
    const bm_moe_layer_w4a16_desc *d = &c->desc;
    const uint32_t seq_kv = pos_offset + seq_q;

    // 1. W_qkv + fused QK-RMSNorm + RoPE + strided KV append in one encoder
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    bm_status st = bm_gpu_qgemm_encode(
        c->gpu_qgemm, enc, seq_q, c->n_qkv, d->hidden_dim, d->attn_group_size,
        c->sc_h1, lw->qkv_w, lw->qkv_s, lw->qkv_z, c->sc_qkv);
    if (st != BM_OK) {
        [enc endEncoding];
        return st;
    }
    encode_qkv_strided(c, enc, lw, k_cache, v_cache, seq_q, pos_offset);
    [enc endEncoding];

    // 2. Causal GQA FlashAttention / Split-KV FlashDecoding (zero-copy strided)
    bm_sdpa_desc sd = make_sdpa_desc(d, seq_q, seq_kv);
    st = bm_sdpa_encode_strided(
        c->sdpa, (__bridge void *)cb, &sd, d->max_seq_len,
        (__bridge void *)c->sc_q, (__bridge void *)k_cache,
        (__bridge void *)v_cache, (__bridge void *)c->sc_attn_o);
    if (st != BM_OK) {
        return st;
    }

    // 3. Optional transpose (zero-cost when seq_q == 1) + W_o [H, q_dim]
    enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    id<MTLBuffer> o_in = c->sc_attn_o;
    if (seq_q > 1u) {
        encode_attn_transpose(c, enc, 1u, seq_q);
        o_in = c->sc_q;
    }
    st = bm_gpu_qgemm_encode(c->gpu_qgemm, enc, seq_q, d->hidden_dim, c->q_dim,
                             d->attn_group_size, o_in, lw->o_w, lw->o_s,
                             lw->o_z, c->sc_o_out);
    [enc endEncoding];
    if (st != BM_OK) {
        return st;
    }

    // 4. Fused Residual + Post-Attention RMSNorm:
    //    sc_res_mid = x_buf + sc_o_out, sc_h2 = RMSNorm(sc_res_mid)
    st = bm_gpu_res_rmsnorm_encode(
        c->mlops, (__bridge void *)cb, (__bridge void *)x_buf, 0u,
        (__bridge void *)c->sc_o_out, 0u, (__bridge void *)lw->norm_ffn_w, 0u,
        (__bridge void *)c->sc_res_mid, 0u, (__bridge void *)c->sc_h2, 0u,
        seq_q, d->hidden_dim, d->eps, BM_MLOPS_F16);
    if (st != BM_OK) {
        return st;
    }

    // 5. Sparse W4A16 MoE FFN inside the exact same MTLCommandBuffer!
    return bm_moe_w4a16_encode(moe, (__bridge void *)cb, seq_q,
                               (__bridge void *)c->sc_h2,
                               (__bridge void *)c->sc_moe_out);
}

static bm_status encode_layer_body_paged(
    moe_attn_core *c, id<MTLCommandBuffer> cb, const moe_layer_retained_w *lw,
    bm_moe_w4a16 *moe, const bm_llm_moe_w4a16_paged_kv_desc *pd,
    id<MTLBuffer> k_cache, id<MTLBuffer> v_cache, id<MTLBuffer> k_scales,
    id<MTLBuffer> v_scales, id<MTLBuffer> k_zeros, id<MTLBuffer> v_zeros,
    id<MTLBuffer> block_tables, id<MTLBuffer> seq_lens, id<MTLBuffer> x_buf)
{
    const bm_moe_layer_w4a16_desc *d = &c->desc;
    const uint32_t M = pd->batch * pd->seq_q;

    // 1. W_qkv + fused QK-RMSNorm + RoPE + paged NATIVE/I8/Q4 KV append
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    bm_status st = bm_gpu_qgemm_encode(
        c->gpu_qgemm, enc, M, c->n_qkv, d->hidden_dim, d->attn_group_size,
        c->sc_h1, lw->qkv_w, lw->qkv_s, lw->qkv_z, c->sc_qkv);
    if (st != BM_OK) {
        [enc endEncoding];
        return st;
    }
    encode_qkv_paged(c, enc, lw, pd, k_cache, v_cache, k_scales, v_scales,
                     k_zeros, v_zeros, block_tables, seq_lens);
    [enc endEncoding];

    // 2. Paged / Quantized KV-Cache FlashDecoding
    bm_sdpa_paged_desc sd = make_sdpa_paged_desc(d, pd);
    bm_sdpa_paged_buffers pbufs = {
        .q = (__bridge void *)c->sc_q,
        .k_cache = (__bridge void *)k_cache,
        .v_cache = (__bridge void *)v_cache,
        .k_scales = (__bridge void *)k_scales,
        .v_scales = (__bridge void *)v_scales,
        .k_zeros = (__bridge void *)k_zeros,
        .v_zeros = (__bridge void *)v_zeros,
        .block_tables = (__bridge void *)block_tables,
        .seq_lens = (__bridge void *)seq_lens,
        .o = (__bridge void *)c->sc_attn_o,
    };
    st = bm_sdpa_paged_encode(c->sdpa, (__bridge void *)cb, &sd, &pbufs);
    if (st != BM_OK) {
        return st;
    }

    // 3. Optional transpose (zero-cost when seq_q == 1 for ANY batch!) + W_o
    enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    id<MTLBuffer> o_in = c->sc_attn_o;
    if (pd->seq_q > 1u) {
        encode_attn_transpose(c, enc, pd->batch, pd->seq_q);
        o_in = c->sc_q;
    }
    st = bm_gpu_qgemm_encode(c->gpu_qgemm, enc, M, d->hidden_dim, c->q_dim,
                             d->attn_group_size, o_in, lw->o_w, lw->o_s,
                             lw->o_z, c->sc_o_out);
    [enc endEncoding];
    if (st != BM_OK) {
        return st;
    }

    // 4. Fused Residual + Post-Attention RMSNorm
    st = bm_gpu_res_rmsnorm_encode(
        c->mlops, (__bridge void *)cb, (__bridge void *)x_buf, 0u,
        (__bridge void *)c->sc_o_out, 0u, (__bridge void *)lw->norm_ffn_w, 0u,
        (__bridge void *)c->sc_res_mid, 0u, (__bridge void *)c->sc_h2, 0u, M,
        d->hidden_dim, d->eps, BM_MLOPS_F16);
    if (st != BM_OK) {
        return st;
    }

    // 5. Sparse W4A16 MoE FFN
    return bm_moe_w4a16_encode(moe, (__bridge void *)cb, M,
                               (__bridge void *)c->sc_h2,
                               (__bridge void *)c->sc_moe_out);
}

// CPU NEON strict-float32 residual add on bm_sme_pool (no cross-pool contention)
typedef struct moe_cpu_resadd_ctx {
    const uint16_t *a;
    const uint16_t *b;
    uint16_t *out;
    size_t count;
    uint32_t parts;
} moe_cpu_resadd_ctx;

static void moe_cpu_resadd_part(void *vctx, uint32_t idx)
{
    const moe_cpu_resadd_ctx *c = vctx;
    const uint32_t chunks = c->parts;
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

static void run_cpu_resadd(const uint16_t *a, const uint16_t *b, uint16_t *out,
                           size_t count)
{
    uint32_t th = get_llm_moe_pcores();
    if (count * 2u < BM_LLM_MOE_CPU_PAR_BYTES || th <= 1u) {
        moe_cpu_resadd_ctx rcx = {a, b, out, count, 1u};
        moe_cpu_resadd_part(&rcx, 0u);
    } else {
        moe_cpu_resadd_ctx rcx = {a, b, out, count, th};
        bm_sme_pool_run(moe_cpu_resadd_part, &rcx, th);
    }
}

// Whole-machine GPU + CPU SME2 hybrid execution for one layer body (assumes
// sc_h1 already holds RMSNorm(x_buf); writes res_mid into sc_res_mid and MoE
// output into sc_moe_out).
static bm_status run_layer_body_hetero(
    moe_attn_core *c, const moe_layer_retained_w *lw, bm_moe_w4a16 *moe,
    id<MTLBuffer> x_buf, id<MTLBuffer> k_cache, id<MTLBuffer> v_cache,
    uint32_t seq_q, uint32_t pos_offset, double *gpu_ns_acc)
{
    const bm_moe_layer_w4a16_desc *d = &c->desc;
    const uint32_t seq_kv = pos_offset + seq_q;

    // 1. Whole-machine W_qkv
    bm_qgemm_hetero_call call = {0};
    bm_status st = bm_qgemm_hetero_run(
        c->h_qkv, c->sc_h1, lw->qkv_w, lw->qkv_s, lw->qkv_z, c->sc_qkv,
        BM_QGEMM_HETERO_BALANCE, gpu_ns_acc != NULL ? &call : NULL);
    if (st != BM_OK) {
        return st;
    }
    if (gpu_ns_acc != NULL) {
        *gpu_ns_acc += (double)call.gpu_ns;
    }

    // 2. Single GPU CB: fused QK-RMSNorm+RoPE+KV + FlashAttention + Transpose
    {
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_qkv_strided(c, enc, lw, k_cache, v_cache, seq_q, pos_offset);
        [enc endEncoding];

        bm_sdpa_desc sd = make_sdpa_desc(d, seq_q, seq_kv);
        st = bm_sdpa_encode_strided(
            c->sdpa, (__bridge void *)cb, &sd, d->max_seq_len,
            (__bridge void *)c->sc_q, (__bridge void *)k_cache,
            (__bridge void *)v_cache, (__bridge void *)c->sc_attn_o);
        if (st != BM_OK) {
            return st;
        }
        if (seq_q > 1u) {
            enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            encode_attn_transpose(c, enc, 1u, seq_q);
            [enc endEncoding];
        }
        double agns = 0.0;
        st = core_wait_cb(c, cb, gpu_ns_acc != NULL ? &agns : NULL);
        if (st != BM_OK) {
            return st;
        }
        if (gpu_ns_acc != NULL) {
            *gpu_ns_acc += agns;
        }
    }

    // 3. Whole-machine W_o [hidden_dim, q_dim]
    memset(&call, 0, sizeof call);
    st = bm_qgemm_hetero_run(c->h_o, seq_q > 1u ? c->sc_q : c->sc_attn_o,
                             lw->o_w, lw->o_s, lw->o_z, c->sc_o_out,
                             BM_QGEMM_HETERO_BALANCE,
                             gpu_ns_acc != NULL ? &call : NULL);
    if (st != BM_OK) {
        return st;
    }
    if (gpu_ns_acc != NULL) {
        *gpu_ns_acc += (double)call.gpu_ns;
    }

    // 4. CPU NEON fused Residual + Post-Attention RMSNorm
    st = bm_cpu_res_rmsnorm(x_buf.contents, c->sc_o_out.contents,
                            lw->norm_ffn_w.contents, c->sc_res_mid.contents,
                            c->sc_h2.contents, seq_q, d->hidden_dim, d->eps,
                            BM_MLOPS_F16, 0u);
    if (st != BM_OK) {
        return st;
    }

    // 5. Whole-machine GPU + SME2 MoE FFN
    double mgns = 0.0;
    st = bm_moe_w4a16_run(moe, seq_q, (__bridge void *)c->sc_h2,
                          (__bridge void *)c->sc_moe_out, BM_MOE_HETERO,
                          gpu_ns_acc != NULL ? &mgns : NULL);
    if (st == BM_OK && gpu_ns_acc != NULL) {
        *gpu_ns_acc += mgns;
    }
    return st;
}

static int validate_single_paged_kv(const bm_sdpa_paged_plan *plan,
                                    const bm_llm_moe_w4a16_paged_kv_desc *pd,
                                    void *k_cache, void *v_cache,
                                    void *k_scales, void *v_scales,
                                    void *k_zeros, void *v_zeros,
                                    void *block_tables, void *seq_lens)
{
    if (!buf_ok(k_cache, plan->k_cache_bytes, 0) ||
        !buf_ok(v_cache, plan->v_cache_bytes, 0) ||
        !buf_ok(block_tables, plan->block_table_bytes, 0) ||
        !buf_ok(seq_lens, plan->seq_lens_bytes, 0)) {
        return 0;
    }
    if (plan->k_scale_bytes > 0u) {
        if (!buf_ok(k_scales, plan->k_scale_bytes, 0) ||
            !buf_ok(v_scales, plan->v_scale_bytes, 0)) {
            return 0;
        }
    } else if (k_scales != NULL || v_scales != NULL) {
        return 0;
    }
    if (plan->k_zero_bytes > 0u) {
        if (!buf_ok(k_zeros, plan->k_zero_bytes, 0) ||
            !buf_ok(v_zeros, plan->v_zero_bytes, 0)) {
            return 0;
        }
    } else if (k_zeros != NULL || v_zeros != NULL) {
        return 0;
    }

    // Validate host-visible seq_lens entries when shared: must be 0 (padded)
    // or in [seq_q, max_seq_kv].
    id<MTLBuffer> sl_b = (__bridge id<MTLBuffer>)seq_lens;
    if (sl_b.storageMode != MTLStorageModePrivate && sl_b.contents != NULL) {
        const uint32_t *sls = (const uint32_t *)sl_b.contents;
        for (uint32_t b = 0u; b < pd->batch; b++) {
            uint32_t sl = sls[b];
            if (sl != 0u && (sl < pd->seq_q || sl > pd->max_seq_kv)) {
                return 0;
            }
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Single MoE Transformer Layer Public API (bm_moe_layer_w4a16)
// ---------------------------------------------------------------------------

bm_status bm_moe_layer_w4a16_create(void *device, void *queue,
                                    const bm_moe_layer_w4a16_desc *desc,
                                    const bm_moe_layer_w4a16_weights *weights,
                                    bm_moe_layer_w4a16 **out, char *message,
                                    size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_status st = bm_moe_layer_w4a16_desc_check(desc);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid MoE layer descriptor");
        return st;
    }
    if (weights == NULL) {
        set_msg(message, message_size, "NULL MoE layer weights");
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        bm_moe_layer_w4a16 *layer = calloc(1, sizeof *layer);
        if (layer == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        if (pthread_mutex_init(&layer->lock, NULL) != 0) {
            free(layer);
            set_msg(message, message_size, "mutex init failed");
            return BM_ERR_MEMORY;
        }
        st = core_init(&layer->core, device, queue, desc, message, message_size);
        if (st == BM_OK) {
            st = retain_layer_weights(desc, layer->core.q_dim,
                                      layer->core.n_qkv, weights, &layer->w);
            if (st != BM_OK) {
                set_msg(message, message_size,
                        "invalid MoE layer attention weight buffers");
            }
        }
        if (st == BM_OK) {
            st = bm_moe_w4a16_create((__bridge void *)layer->core.device,
                                     (__bridge void *)layer->core.queue,
                                     &desc->moe, &weights->moe, &layer->moe);
            if (st != BM_OK) {
                set_msg(message, message_size, "failed to create MoE FFN engine");
            } else {
                layer->moe_all_shared =
                    moe_weights_all_shared(&desc->moe, &weights->moe);
            }
        }
        if (st != BM_OK) {
            bm_moe_layer_w4a16_free(layer);
            return st;
        }
        *out = layer;
    }
    return BM_OK;
}

void bm_moe_layer_w4a16_free(bm_moe_layer_w4a16 *layer)
{
    if (layer == NULL) {
        return;
    }
    core_destroy(&layer->core);
    bm_moe_w4a16_free(layer->moe);
    release_layer_weights(&layer->w);
    pthread_mutex_destroy(&layer->lock);
    free(layer);
}

bm_status bm_moe_layer_w4a16_prepare(bm_moe_layer_w4a16 *layer, uint32_t seq_q,
                                     uint32_t pos_offset, bm_llm_moe_mode mode,
                                     char *message, size_t message_size)
{
    if (layer == NULL || seq_q == 0u || !valid_mode(mode)) {
        return BM_ERR_ARG;
    }
    const uint64_t seq_kv64 = (uint64_t)pos_offset + (uint64_t)seq_q;
    if (seq_kv64 > (uint64_t)layer->core.desc.max_seq_len) {
        set_msg(message, message_size, "pos_offset + seq_q exceeds max_seq_len");
        return BM_ERR_ARG;
    }
    const uint32_t seq_kv = (uint32_t)seq_kv64;

    pthread_mutex_lock(&layer->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        moe_attn_core *c = &layer->core;
        st = core_ensure_rope(c, seq_kv, message, message_size);
        if (st == BM_OK) {
            st = core_ensure_scratch(c, seq_q, message, message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_qgemm_prepare(c->gpu_qgemm, seq_q, c->n_qkv,
                                      c->desc.hidden_dim,
                                      c->desc.attn_group_size,
                                      c->desc.attn_has_zeros, message,
                                      message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_qgemm_prepare(c->gpu_qgemm, seq_q, c->desc.hidden_dim,
                                      c->q_dim, c->desc.attn_group_size,
                                      c->desc.attn_has_zeros, message,
                                      message_size);
        }
        if (st == BM_OK) {
            bm_sdpa_desc sd = make_sdpa_desc(&c->desc, seq_q, seq_kv);
            st = bm_sdpa_prepare(c->sdpa, &sd);
            if (st != BM_OK) {
                set_msg(message, message_size, "bm_sdpa_prepare failed");
            }
        }
        if (st == BM_OK) {
            st = bm_moe_w4a16_prepare(layer->moe, seq_q);
            if (st != BM_OK) {
                set_msg(message, message_size, "bm_moe_w4a16_prepare failed");
            }
        }
        if (st == BM_OK &&
            (mode == BM_LLM_MOE_HETERO ||
             (mode == BM_LLM_MOE_AUTO &&
              should_use_hetero_layer(&c->desc, seq_q)))) {
            st = core_ensure_hetero(c, seq_q, message, message_size);
        }
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}

static int validate_layer_strided_io(const bm_moe_layer_w4a16 *layer,
                                     void *x_buf, void *k_cache_buf,
                                     void *v_cache_buf, void *out_buf,
                                     uint32_t seq_q, uint32_t pos_offset,
                                     int require_shared)
{
    if (layer == NULL || seq_q == 0u) {
        return 0;
    }
    const bm_moe_layer_w4a16_desc *d = &layer->core.desc;
    if ((uint64_t)pos_offset + (uint64_t)seq_q > (uint64_t)d->max_seq_len) {
        return 0;
    }
    if (require_shared && (!layer->w.all_shared || !layer->moe_all_shared)) {
        return 0;
    }
    size_t x_b = 0u;
    if (mul_sz_ovf((size_t)seq_q, (size_t)d->hidden_dim, &x_b) ||
        mul_sz_ovf(x_b, 2u, &x_b)) {
        return 0;
    }
    const size_t kv_b =
        (size_t)d->heads_kv * (size_t)d->max_seq_len * (size_t)d->head_dim * 2u;
    return buf_ok(x_buf, x_b, require_shared) &&
           buf_ok(out_buf, x_b, require_shared) &&
           buf_ok(k_cache_buf, kv_b, require_shared) &&
           buf_ok(v_cache_buf, kv_b, require_shared);
}

static bm_status layer_encode_locked(bm_moe_layer_w4a16 *layer,
                                     id<MTLCommandBuffer> cb, void *x_buf,
                                     void *k_cache_buf, void *v_cache_buf,
                                     void *out_buf, uint32_t seq_q,
                                     uint32_t pos_offset)
{
    moe_attn_core *c = &layer->core;
    const bm_moe_layer_w4a16_desc *d = &c->desc;
    const uint32_t seq_kv = pos_offset + seq_q;
    bm_status st = core_ensure_rope(c, seq_kv, NULL, 0u);
    if (st == BM_OK) {
        st = core_ensure_scratch(c, seq_q, NULL, 0u);
    }
    if (st != BM_OK) {
        return st;
    }

    st = bm_gpu_rmsnorm_encode(
        c->mlops, (__bridge void *)cb, x_buf, 0u,
        (__bridge void *)layer->w.norm_attn_w, 0u, (__bridge void *)c->sc_h1,
        0u, seq_q, d->hidden_dim, d->eps, BM_MLOPS_F16);
    if (st != BM_OK) {
        return st;
    }

    st = encode_layer_body_strided(
        c, cb, &layer->w, layer->moe, (__bridge id<MTLBuffer>)x_buf,
        (__bridge id<MTLBuffer>)k_cache_buf,
        (__bridge id<MTLBuffer>)v_cache_buf, seq_q, pos_offset);
    if (st != BM_OK) {
        return st;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    encode_res_add(c, enc, c->sc_res_mid, c->sc_moe_out,
                   (__bridge id<MTLBuffer>)out_buf, seq_q);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_moe_layer_w4a16_encode(bm_moe_layer_w4a16 *layer,
                                    void *command_buffer, void *x_buf,
                                    void *k_cache_buf, void *v_cache_buf,
                                    void *out_buf, uint32_t seq_q,
                                    uint32_t pos_offset)
{
    if (command_buffer == NULL ||
        !validate_layer_strided_io(layer, x_buf, k_cache_buf, v_cache_buf,
                                   out_buf, seq_q, pos_offset, 0)) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&layer->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        st = layer_encode_locked(layer,
                                 (__bridge id<MTLCommandBuffer>)command_buffer,
                                 x_buf, k_cache_buf, v_cache_buf, out_buf,
                                 seq_q, pos_offset);
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}

bm_status bm_moe_layer_w4a16_run(bm_moe_layer_w4a16 *layer, void *x_buf,
                                 void *k_cache_buf, void *v_cache_buf,
                                 void *out_buf, uint32_t seq_q,
                                 uint32_t pos_offset, bm_llm_moe_mode mode,
                                 double *gpu_ns_out)
{
    if (!valid_mode(mode)) {
        return BM_ERR_ARG;
    }
    const int req_shared = (mode == BM_LLM_MOE_HETERO) ? 1 : 0;
    if (!validate_layer_strided_io(layer, x_buf, k_cache_buf, v_cache_buf,
                                   out_buf, seq_q, pos_offset, req_shared)) {
        return BM_ERR_ARG;
    }

    int use_hetero = 0;
    if (mode == BM_LLM_MOE_HETERO) {
        use_hetero = 1;
    } else if (mode == BM_LLM_MOE_AUTO &&
               should_use_hetero_layer(&layer->core.desc, seq_q) &&
               validate_layer_strided_io(layer, x_buf, k_cache_buf, v_cache_buf,
                                         out_buf, seq_q, pos_offset, 1)) {
        use_hetero = 1;
    }

    pthread_mutex_lock(&layer->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        moe_attn_core *c = &layer->core;
        if (use_hetero) {
            double total_gns = 0.0;
            const uint32_t seq_kv = pos_offset + seq_q;
            st = core_ensure_rope(c, seq_kv, NULL, 0u);
            if (st == BM_OK) {
                st = core_ensure_scratch(c, seq_q, NULL, 0u);
            }
            if (st == BM_OK) {
                st = core_ensure_hetero(c, seq_q, NULL, 0u);
            }
            if (st == BM_OK) {
                id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
                st = bm_cpu_rmsnorm(xb.contents, layer->w.norm_attn_w.contents,
                                    c->sc_h1.contents, seq_q,
                                    c->desc.hidden_dim, c->desc.eps,
                                    BM_MLOPS_F16, 0u);
            }
            if (st == BM_OK) {
                st = run_layer_body_hetero(
                    c, &layer->w, layer->moe, (__bridge id<MTLBuffer>)x_buf,
                    (__bridge id<MTLBuffer>)k_cache_buf,
                    (__bridge id<MTLBuffer>)v_cache_buf, seq_q, pos_offset,
                    gpu_ns_out != NULL ? &total_gns : NULL);
            }
            if (st == BM_OK) {
                id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
                run_cpu_resadd((const uint16_t *)c->sc_res_mid.contents,
                               (const uint16_t *)c->sc_moe_out.contents,
                               (uint16_t *)ob.contents,
                               (size_t)seq_q * (size_t)c->desc.hidden_dim);
                if (gpu_ns_out != NULL) {
                    *gpu_ns_out = total_gns;
                }
            }
        } else {
            id<MTLCommandBuffer> cb = [c->queue commandBuffer];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = layer_encode_locked(layer, cb, x_buf, k_cache_buf,
                                         v_cache_buf, out_buf, seq_q,
                                         pos_offset);
                if (st == BM_OK) {
                    st = core_wait_cb(c, cb, gpu_ns_out);
                }
            }
        }
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}

bm_status bm_moe_layer_w4a16_paged_prepare(
    bm_moe_layer_w4a16 *layer, const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    char *message, size_t message_size)
{
    if (layer == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan;
    bm_status st = check_layer_paged_desc(&layer->core.desc, paged_desc, &plan);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid paged KV descriptor");
        return st;
    }
    const uint32_t M = paged_desc->batch * paged_desc->seq_q;

    pthread_mutex_lock(&layer->lock);
    @autoreleasepool {
        moe_attn_core *c = &layer->core;
        st = core_ensure_rope(c, paged_desc->max_seq_kv, message, message_size);
        if (st == BM_OK) {
            st = core_ensure_scratch(c, M, message, message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_qgemm_prepare(c->gpu_qgemm, M, c->n_qkv,
                                      c->desc.hidden_dim,
                                      c->desc.attn_group_size,
                                      c->desc.attn_has_zeros, message,
                                      message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_qgemm_prepare(c->gpu_qgemm, M, c->desc.hidden_dim,
                                      c->q_dim, c->desc.attn_group_size,
                                      c->desc.attn_has_zeros, message,
                                      message_size);
        }
        if (st == BM_OK) {
            bm_sdpa_paged_desc sd = make_sdpa_paged_desc(&c->desc, paged_desc);
            st = bm_sdpa_paged_prepare(c->sdpa, &sd);
            if (st != BM_OK) {
                set_msg(message, message_size, "bm_sdpa_paged_prepare failed");
            }
        }
        if (st == BM_OK) {
            st = bm_moe_w4a16_prepare(layer->moe, M);
            if (st != BM_OK) {
                set_msg(message, message_size, "bm_moe_w4a16_prepare failed");
            }
        }
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}

static bm_status layer_paged_encode_locked(
    bm_moe_layer_w4a16 *layer, id<MTLCommandBuffer> cb,
    const bm_llm_moe_w4a16_paged_kv_desc *pd,
    const bm_moe_layer_w4a16_paged_kv *pkv, void *x_buf, void *out_buf)
{
    moe_attn_core *c = &layer->core;
    const uint32_t M = pd->batch * pd->seq_q;
    bm_status st = core_ensure_rope(c, pd->max_seq_kv, NULL, 0u);
    if (st == BM_OK) {
        st = core_ensure_scratch(c, M, NULL, 0u);
    }
    if (st != BM_OK) {
        return st;
    }

    st = bm_gpu_rmsnorm_encode(
        c->mlops, (__bridge void *)cb, x_buf, 0u,
        (__bridge void *)layer->w.norm_attn_w, 0u, (__bridge void *)c->sc_h1,
        0u, M, c->desc.hidden_dim, c->desc.eps, BM_MLOPS_F16);
    if (st != BM_OK) {
        return st;
    }

    st = encode_layer_body_paged(
        c, cb, &layer->w, layer->moe, pd,
        (__bridge id<MTLBuffer>)pkv->k_cache,
        (__bridge id<MTLBuffer>)pkv->v_cache,
        (__bridge id<MTLBuffer>)pkv->k_scales,
        (__bridge id<MTLBuffer>)pkv->v_scales,
        (__bridge id<MTLBuffer>)pkv->k_zeros,
        (__bridge id<MTLBuffer>)pkv->v_zeros,
        (__bridge id<MTLBuffer>)pkv->block_tables,
        (__bridge id<MTLBuffer>)pkv->seq_lens, (__bridge id<MTLBuffer>)x_buf);
    if (st != BM_OK) {
        return st;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    encode_res_add(c, enc, c->sc_res_mid, c->sc_moe_out,
                   (__bridge id<MTLBuffer>)out_buf, M);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_moe_layer_w4a16_paged_encode(
    bm_moe_layer_w4a16 *layer, void *command_buffer,
    const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    const bm_moe_layer_w4a16_paged_kv *paged_kv, void *x_buf, void *out_buf)
{
    if (layer == NULL || command_buffer == NULL || paged_kv == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan;
    bm_status st = check_layer_paged_desc(&layer->core.desc, paged_desc, &plan);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t M = paged_desc->batch * paged_desc->seq_q;
    size_t x_b = (size_t)M * (size_t)layer->core.desc.hidden_dim * 2u;
    if (!buf_ok(x_buf, x_b, 0) || !buf_ok(out_buf, x_b, 0) ||
        !validate_single_paged_kv(&plan, paged_desc, paged_kv->k_cache,
                                  paged_kv->v_cache, paged_kv->k_scales,
                                  paged_kv->v_scales, paged_kv->k_zeros,
                                  paged_kv->v_zeros, paged_kv->block_tables,
                                  paged_kv->seq_lens)) {
        return BM_ERR_ARG;
    }

    pthread_mutex_lock(&layer->lock);
    @autoreleasepool {
        st = layer_paged_encode_locked(
            layer, (__bridge id<MTLCommandBuffer>)command_buffer, paged_desc,
            paged_kv, x_buf, out_buf);
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}

bm_status bm_moe_layer_w4a16_paged_run(
    bm_moe_layer_w4a16 *layer, const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    const bm_moe_layer_w4a16_paged_kv *paged_kv, void *x_buf, void *out_buf,
    double *gpu_ns_out)
{
    if (layer == NULL || paged_kv == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan;
    bm_status st = check_layer_paged_desc(&layer->core.desc, paged_desc, &plan);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t M = paged_desc->batch * paged_desc->seq_q;
    size_t x_b = (size_t)M * (size_t)layer->core.desc.hidden_dim * 2u;
    if (!buf_ok(x_buf, x_b, 0) || !buf_ok(out_buf, x_b, 0) ||
        !validate_single_paged_kv(&plan, paged_desc, paged_kv->k_cache,
                                  paged_kv->v_cache, paged_kv->k_scales,
                                  paged_kv->v_scales, paged_kv->k_zeros,
                                  paged_kv->v_zeros, paged_kv->block_tables,
                                  paged_kv->seq_lens)) {
        return BM_ERR_ARG;
    }

    pthread_mutex_lock(&layer->lock);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [layer->core.queue commandBuffer];
        if (cb == nil) {
            st = BM_ERR_METAL;
        } else {
            st = layer_paged_encode_locked(layer, cb, paged_desc, paged_kv,
                                           x_buf, out_buf);
            if (st == BM_OK) {
                st = core_wait_cb(&layer->core, cb, gpu_ns_out);
            }
        }
    }
    pthread_mutex_unlock(&layer->lock);
    return st;
}

// ---------------------------------------------------------------------------
// Complete Multi-Layer Sparse MoE LLM Helpers & Public API (bm_llm_moe_w4a16)
// ---------------------------------------------------------------------------

static void llm_free_hetero_lm_head(bm_llm_moe_w4a16 *llm)
{
    bm_qgemm_hetero_free(llm->h_lm_head);
    llm->h_lm_head = NULL;
    llm->hetero_lm_rows = 0u;
}

static bm_status llm_ensure_scratch(bm_llm_moe_w4a16 *llm, uint32_t tokens,
                                    char *message, size_t message_size)
{
    bm_status st = core_ensure_scratch(&llm->core, tokens, message,
                                       message_size);
    if (st != BM_OK) {
        return st;
    }
    if (tokens <= llm->llm_scratch_tokens && llm->sc_tokens != nil &&
        llm->sc_h[0] != nil && llm->sc_h[1] != nil) {
        return BM_OK;
    }
    core_drain_gpu(&llm->core);
    size_t tok_b = 0u, h_b = 0u;
    if (mul_sz_ovf((size_t)tokens, sizeof(uint32_t), &tok_b) ||
        mul_sz_ovf((size_t)tokens, (size_t)llm->desc.layer.hidden_dim, &h_b) ||
        mul_sz_ovf(h_b, 2u, &h_b)) {
        set_msg(message, message_size, "MoE LLM scratch byte overflow");
        return BM_ERR_RANGE;
    }
    MTLResourceOptions opt = MTLResourceStorageModeShared;
    id<MTLBuffer> tb = [llm->core.device newBufferWithLength:tok_b options:opt];
    id<MTLBuffer> h0 = [llm->core.device newBufferWithLength:h_b options:opt];
    id<MTLBuffer> h1 = [llm->core.device newBufferWithLength:h_b options:opt];
    if (!tb || !h0 || !h1) {
        set_msg(message, message_size, "cannot allocate MoE LLM scratch");
        return BM_ERR_MEMORY;
    }
    llm->sc_tokens = tb;
    llm->sc_h[0] = h0;
    llm->sc_h[1] = h1;
    llm->llm_scratch_tokens = tokens;
    return BM_OK;
}

static bm_status llm_ensure_logits_scratch(bm_llm_moe_w4a16 *llm, uint32_t rows,
                                           char *message, size_t message_size)
{
    if (rows <= llm->sc_logits_rows && llm->sc_logits_b != nil) {
        return BM_OK;
    }
    core_drain_gpu(&llm->core);
    size_t lb = 0u;
    if (mul_sz_ovf((size_t)rows, (size_t)llm->desc.vocab_size, &lb) ||
        mul_sz_ovf(lb, 2u, &lb)) {
        set_msg(message, message_size, "MoE LLM logits scratch overflow");
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> buf =
        [llm->core.device newBufferWithLength:lb
                                      options:MTLResourceStorageModeShared];
    if (buf == nil) {
        set_msg(message, message_size, "cannot allocate MoE LLM logits scratch");
        return BM_ERR_MEMORY;
    }
    llm->sc_logits_b = buf;
    llm->sc_logits_rows = rows;
    return BM_OK;
}

static bm_status llm_ensure_hetero_lm_head(bm_llm_moe_w4a16 *llm, uint32_t rows,
                                           char *message, size_t message_size)
{
    if (llm->hetero_lm_rows == rows && llm->h_lm_head != NULL) {
        return BM_OK;
    }
    llm_free_hetero_lm_head(llm);
    bm_status st = bm_qgemm_hetero_create(
        llm->core.device, llm->core.queue, rows, llm->desc.vocab_size,
        llm->desc.layer.hidden_dim, llm->desc.layer.attn_group_size,
        llm->desc.lm_head_has_zeros, &llm->h_lm_head, message, message_size);
    if (st != BM_OK) {
        return st;
    }
    llm->hetero_lm_rows = rows;
    return BM_OK;
}

static int moe_w_equal(const bm_moe_w4a16_weights *a,
                       const bm_moe_w4a16_weights *b)
{
    return a->w_router == b->w_router && a->w_gate == b->w_gate &&
           a->s_gate == b->s_gate && a->z_gate == b->z_gate &&
           a->w_up == b->w_up && a->s_up == b->s_up && a->z_up == b->z_up &&
           a->w_down == b->w_down && a->s_down == b->s_down &&
           a->z_down == b->z_down;
}

static bm_status validate_host_tokens(const uint32_t *tokens, uint32_t count,
                                      uint32_t vocab_size)
{
    if (tokens == NULL) {
        return BM_ERR_ARG;
    }
    for (uint32_t i = 0u; i < count; i++) {
        if (tokens[i] >= vocab_size) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

static void encode_embed_gpu(const bm_llm_moe_w4a16 *llm,
                             id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> tokens_buf, uint32_t num_tokens)
{
    const bm_llm_moe_w4a16_desc *d = &llm->desc;
    const uint32_t h = d->layer.hidden_dim;
    const uint32_t gs = d->layer.attn_group_size;
    moe_embed_params ep = {
        .seq_q = num_tokens,
        .hidden_dim = h,
        .vocab_size = d->vocab_size,
        .ng = h / gs,
        .gs_shift = gs_shift(gs),
        .has_zeros = (llm->embed_z != nil) ? 1u : 0u,
    };
    const uint64_t tot = (uint64_t)num_tokens * (uint64_t)(h >> 3);
    const uint32_t tg = tot < 256u ? 64u : 256u;
    if (d->embed_is_w4a16) {
        id<MTLBuffer> zbuf =
            llm->embed_z != nil ? llm->embed_z : llm->core.dummy_buf;
        [enc setComputePipelineState:llm->core.p_embed_w4a16];
        [enc setBuffer:tokens_buf offset:0 atIndex:0];
        [enc setBuffer:llm->embed_w offset:0 atIndex:1];
        [enc setBuffer:llm->embed_s offset:0 atIndex:2];
        [enc setBuffer:zbuf offset:0 atIndex:3];
        [enc setBuffer:llm->sc_h[0] offset:0 atIndex:4];
        [enc setBytes:&ep length:sizeof ep atIndex:5];
    } else {
        [enc setComputePipelineState:llm->core.p_embed_f16];
        [enc setBuffer:tokens_buf offset:0 atIndex:0];
        [enc setBuffer:llm->embed_w offset:0 atIndex:1];
        [enc setBuffer:llm->sc_h[0] offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof ep atIndex:3];
    }
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot + tg - 1u) / tg),
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_f16_lm_head(const bm_llm_moe_w4a16 *llm,
                               id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> h_norm, id<MTLBuffer> dst_logits,
                               uint32_t lm_rows)
{
    const uint32_t v = llm->desc.vocab_size;
    const uint32_t h = llm->desc.layer.hidden_dim;
    moe_f16_gemm_params gp = {
        .m = lm_rows,
        .n = v,
        .k = h,
        .tiles_m = (lm_rows + 31u) / 32u,
        .tiles_n = (v + 31u) / 32u,
    };
    if (lm_rows == 1u) {
        [enc setComputePipelineState:llm->core.p_f16_gemv_m1];
        [enc setBuffer:h_norm offset:0 atIndex:0];
        [enc setBuffer:llm->lm_head_w offset:0 atIndex:1];
        [enc setBuffer:dst_logits offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof gp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((v + 15u) / 16u), 1u,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:llm->core.p_f16_gemm_nt];
        [enc setBuffer:h_norm offset:0 atIndex:0];
        [enc setBuffer:llm->lm_head_w offset:0 atIndex:1];
        [enc setBuffer:dst_logits offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof gp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(
                                      (NSUInteger)gp.tiles_m * gp.tiles_n, 1u,
                                      1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
}

static void encode_argmax_gpu(const bm_llm_moe_w4a16 *llm,
                              id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> logits_buf, uint32_t batch,
                              uint64_t row_off, uint64_t row_stride,
                              id<MTLBuffer> argmax_buf)
{
    const uint32_t v = llm->desc.vocab_size;
    uint32_t blocks = (v + 1023u) / 1024u;
    if (blocks == 0u) {
        blocks = 1u;
    }
    if (blocks > BM_LLM_MOE_ARGMAX_MAX_BLOCKS) {
        blocks = BM_LLM_MOE_ARGMAX_MAX_BLOCKS;
    }
    moe_argmax_params ap = {
        .vocab_size = v,
        .num_blocks = blocks,
        .batch = batch,
        .pad = 0u,
        .row_off = row_off,
        .row_stride = row_stride,
    };
    [enc setComputePipelineState:llm->core.p_argmax_s1];
    [enc setBuffer:logits_buf offset:0 atIndex:0];
    [enc setBuffer:llm->sc_argmax_v offset:0 atIndex:1];
    [enc setBuffer:llm->sc_argmax_i offset:0 atIndex:2];
    [enc setBuffer:argmax_buf offset:0 atIndex:3];
    [enc setBytes:&ap length:sizeof ap atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(blocks, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(BM_LLM_MOE_ARGMAX_TG, 1u, 1u)];

    if (blocks > 1u) {
        [enc setComputePipelineState:llm->core.p_argmax_s2];
        [enc setBuffer:llm->sc_argmax_v offset:0 atIndex:0];
        [enc setBuffer:llm->sc_argmax_i offset:0 atIndex:1];
        [enc setBuffer:argmax_buf offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof ap atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(BM_LLM_MOE_ARGMAX_TG, 1u, 1u)];
    }
}

bm_status bm_llm_moe_w4a16_create(void *device, void *queue,
                                  const bm_llm_moe_w4a16_desc *desc,
                                  const bm_llm_moe_w4a16_weights *weights,
                                  bm_llm_moe_w4a16 **out, char *message,
                                  size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_status st = bm_llm_moe_w4a16_desc_check(desc);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid MoE LLM descriptor");
        return st;
    }
    if (weights == NULL || weights->layers == NULL) {
        set_msg(message, message_size, "NULL MoE LLM weights");
        return BM_ERR_ARG;
    }

    const size_t v = desc->vocab_size;
    const size_t h = desc->layer.hidden_dim;
    const uint32_t gs = desc->layer.attn_group_size;

    // Validate top-level embedding, final norm, and LM head buffers.
    int top_shared = 1;
    if (desc->embed_is_w4a16) {
        size_t e_wb = bm_qgemm_w_bytes(v, h);
        size_t e_sb = bm_qgemm_scales_count(v, h, gs) * 2u;
        if (!buf_ok(weights->embed_w, e_wb, 0) ||
            !buf_ok(weights->embed_s, e_sb, 0)) {
            set_msg(message, message_size, "invalid W4A16 embedding buffers");
            return BM_ERR_ARG;
        }
        top_shared = top_shared && buf_ok(weights->embed_w, e_wb, 1) &&
                     buf_ok(weights->embed_s, e_sb, 1);
        if (weights->embed_z != NULL) {
            size_t e_zb = bm_qgemm_zeros_bytes(v, h, gs);
            if (!buf_ok(weights->embed_z, e_zb, 0)) {
                set_msg(message, message_size, "invalid embedding zeros buffer");
                return BM_ERR_ARG;
            }
            top_shared = top_shared && buf_ok(weights->embed_z, e_zb, 1);
        }
    } else {
        if (!buf_ok(weights->embed_w, v * h * 2u, 0) ||
            weights->embed_s != NULL || weights->embed_z != NULL) {
            set_msg(message, message_size, "invalid FP16 embedding buffers");
            return BM_ERR_ARG;
        }
        top_shared = top_shared && buf_ok(weights->embed_w, v * h * 2u, 1);
    }

    if (!buf_ok(weights->norm_final_w, h * 2u, 0)) {
        set_msg(message, message_size, "invalid final norm buffer");
        return BM_ERR_ARG;
    }
    top_shared = top_shared && buf_ok(weights->norm_final_w, h * 2u, 1);

    if (desc->lm_head_is_fp16) {
        if (!buf_ok(weights->lm_head_w, v * h * 2u, 0) ||
            weights->lm_head_s != NULL || weights->lm_head_z != NULL) {
            set_msg(message, message_size, "invalid FP16 LM head buffers");
            return BM_ERR_ARG;
        }
        top_shared = top_shared && buf_ok(weights->lm_head_w, v * h * 2u, 1);
    } else {
        size_t l_wb = bm_qgemm_w_bytes(v, h);
        size_t l_sb = bm_qgemm_scales_count(v, h, gs) * 2u;
        if (!buf_ok(weights->lm_head_w, l_wb, 0) ||
            !buf_ok(weights->lm_head_s, l_sb, 0)) {
            set_msg(message, message_size, "invalid W4A16 LM head buffers");
            return BM_ERR_ARG;
        }
        top_shared = top_shared && buf_ok(weights->lm_head_w, l_wb, 1) &&
                     buf_ok(weights->lm_head_s, l_sb, 1);
        if (desc->lm_head_has_zeros) {
            size_t l_zb = bm_qgemm_zeros_bytes(v, h, gs);
            if (!buf_ok(weights->lm_head_z, l_zb, 0)) {
                set_msg(message, message_size, "invalid LM head zeros buffer");
                return BM_ERR_ARG;
            }
            top_shared = top_shared && buf_ok(weights->lm_head_z, l_zb, 1);
        } else if (weights->lm_head_z != NULL) {
            set_msg(message, message_size,
                    "lm_head_z must be NULL when lm_head_has_zeros == 0");
            return BM_ERR_ARG;
        }
    }

    @autoreleasepool {
        bm_llm_moe_w4a16 *llm = calloc(1, sizeof *llm);
        if (llm == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        if (pthread_mutex_init(&llm->lock, NULL) != 0) {
            free(llm);
            set_msg(message, message_size, "mutex init failed");
            return BM_ERR_MEMORY;
        }
        llm->desc = *desc;
        llm->top_weights_shared = top_shared;
        llm->embed_w = (__bridge id<MTLBuffer>)weights->embed_w;
        llm->embed_s = (__bridge id<MTLBuffer>)weights->embed_s;
        llm->embed_z = (__bridge id<MTLBuffer>)weights->embed_z;
        llm->norm_final_w = (__bridge id<MTLBuffer>)weights->norm_final_w;
        llm->lm_head_w = (__bridge id<MTLBuffer>)weights->lm_head_w;
        llm->lm_head_s = (__bridge id<MTLBuffer>)weights->lm_head_s;
        llm->lm_head_z = (__bridge id<MTLBuffer>)weights->lm_head_z;

        st = core_init(&llm->core, device, queue, &desc->layer, message,
                       message_size);
        if (st == BM_OK && !desc->lm_head_is_fp16) {
            st = bm_gpu_qgemm_prepare(llm->core.gpu_qgemm, 1u, desc->vocab_size,
                                      desc->layer.hidden_dim,
                                      desc->layer.attn_group_size,
                                      desc->lm_head_has_zeros, message,
                                      message_size);
        }

        const uint32_t L = desc->num_layers;
        bm_moe_w4a16_weights *unique_w = NULL;
        if (st == BM_OK) {
            llm->layers = calloc(L, sizeof *llm->layers);
            llm->layer_moe = calloc(L, sizeof *llm->layer_moe);
            llm->unique_moe = calloc(L, sizeof *llm->unique_moe);
            unique_w = calloc(L, sizeof *unique_w);
            if (!llm->layers || !llm->layer_moe || !llm->unique_moe ||
                !unique_w) {
                st = BM_ERR_MEMORY;
                set_msg(message, message_size, "out of memory");
            }
        }

        int all_shared = top_shared;
        for (uint32_t l = 0u; st == BM_OK && l < L; l++) {
            st = retain_layer_weights(&desc->layer, llm->core.q_dim,
                                      llm->core.n_qkv, &weights->layers[l],
                                      &llm->layers[l]);
            if (st != BM_OK) {
                set_msg(message, message_size, "invalid layer weight buffers");
                break;
            }
            all_shared = all_shared && llm->layers[l].all_shared;

            // Reuse existing bm_moe_w4a16 handle when MoE weight buffers alias
            // an earlier layer (supports banked full-depth benchmarking cleanly).
            int found = -1;
            for (uint32_t u = 0u; u < llm->num_unique_moe; u++) {
                if (moe_w_equal(&unique_w[u], &weights->layers[l].moe)) {
                    found = (int)u;
                    break;
                }
            }
            if (found >= 0) {
                llm->layer_moe[l] = llm->unique_moe[found];
            } else {
                bm_moe_w4a16 *mh = NULL;
                st = bm_moe_w4a16_create((__bridge void *)llm->core.device,
                                         (__bridge void *)llm->core.queue,
                                         &desc->layer.moe,
                                         &weights->layers[l].moe, &mh);
                if (st != BM_OK) {
                    set_msg(message, message_size,
                            "failed to create layer MoE engine");
                    break;
                }
                unique_w[llm->num_unique_moe] = weights->layers[l].moe;
                llm->unique_moe[llm->num_unique_moe] = mh;
                llm->layer_moe[l] = mh;
                llm->num_unique_moe++;
                all_shared = all_shared &&
                             moe_weights_all_shared(&desc->layer.moe,
                                                    &weights->layers[l].moe);
            }
        }
        free(unique_w);
        llm->all_weights_shared = all_shared;

        if (st == BM_OK) {
            const size_t arg_slots =
                (size_t)BM_LLM_MOE_PAGED_MAX_BATCH * BM_LLM_MOE_ARGMAX_MAX_BLOCKS;
            llm->sc_argmax_v = [llm->core.device
                newBufferWithLength:arg_slots * sizeof(float)
                            options:MTLResourceStorageModePrivate];
            llm->sc_argmax_i = [llm->core.device
                newBufferWithLength:arg_slots * sizeof(uint32_t)
                            options:MTLResourceStorageModePrivate];
            llm->sc_argmax = [llm->core.device
                newBufferWithLength:(size_t)BM_LLM_MOE_PAGED_MAX_BATCH *
                                    sizeof(uint32_t)
                            options:MTLResourceStorageModeShared];
            if (!llm->sc_argmax_v || !llm->sc_argmax_i || !llm->sc_argmax) {
                st = BM_ERR_MEMORY;
                set_msg(message, message_size,
                        "cannot allocate argmax scratch");
            } else {
                memset(llm->sc_argmax.contents, 0,
                       (size_t)BM_LLM_MOE_PAGED_MAX_BATCH * sizeof(uint32_t));
                st = llm_ensure_logits_scratch(llm, 1u, message, message_size);
            }
        }

        if (st != BM_OK) {
            bm_llm_moe_w4a16_free(llm);
            return st;
        }
        *out = llm;
    }
    return BM_OK;
}

void bm_llm_moe_w4a16_free(bm_llm_moe_w4a16 *llm)
{
    if (llm == NULL) {
        return;
    }
    core_drain_gpu(&llm->core);
    llm_free_hetero_lm_head(llm);
    for (uint32_t u = 0u; u < llm->num_unique_moe; u++) {
        bm_moe_w4a16_free(llm->unique_moe[u]);
    }
    free(llm->unique_moe);
    free(llm->layer_moe);
    if (llm->layers != NULL) {
        for (uint32_t l = 0u; l < llm->desc.num_layers; l++) {
            release_layer_weights(&llm->layers[l]);
        }
        free(llm->layers);
    }
    core_destroy(&llm->core);
    llm->embed_w = nil;
    llm->embed_s = nil;
    llm->embed_z = nil;
    llm->norm_final_w = nil;
    llm->lm_head_w = nil;
    llm->lm_head_s = nil;
    llm->lm_head_z = nil;
    llm->sc_argmax_v = nil;
    llm->sc_argmax_i = nil;
    llm->sc_argmax = nil;
    llm->sc_logits_b = nil;
    llm->sc_tokens = nil;
    llm->sc_h[0] = nil;
    llm->sc_h[1] = nil;
    pthread_mutex_destroy(&llm->lock);
    free(llm);
}

static bm_status llm_prepare_locked(bm_llm_moe_w4a16 *llm, uint32_t seq_q,
                                    uint32_t pos_offset, bm_llm_moe_mode mode,
                                    char *message, size_t message_size)
{
    const uint32_t seq_kv = pos_offset + seq_q;
    moe_attn_core *c = &llm->core;
    bm_status st = core_ensure_rope(c, seq_kv, message, message_size);
    if (st == BM_OK) {
        st = llm_ensure_scratch(llm, seq_q, message, message_size);
    }
    if (st == BM_OK) {
        st = bm_gpu_qgemm_prepare(c->gpu_qgemm, seq_q, c->n_qkv,
                                  c->desc.hidden_dim, c->desc.attn_group_size,
                                  c->desc.attn_has_zeros, message, message_size);
    }
    if (st == BM_OK) {
        st = bm_gpu_qgemm_prepare(c->gpu_qgemm, seq_q, c->desc.hidden_dim,
                                  c->q_dim, c->desc.attn_group_size,
                                  c->desc.attn_has_zeros, message, message_size);
    }
    if (st == BM_OK && !llm->desc.lm_head_is_fp16) {
        st = bm_gpu_qgemm_prepare(c->gpu_qgemm, seq_q, llm->desc.vocab_size,
                                  c->desc.hidden_dim, c->desc.attn_group_size,
                                  llm->desc.lm_head_has_zeros, message,
                                  message_size);
    }
    if (st == BM_OK) {
        bm_sdpa_desc sd = make_sdpa_desc(&c->desc, seq_q, seq_kv);
        st = bm_sdpa_prepare(c->sdpa, &sd);
        if (st != BM_OK) {
            set_msg(message, message_size, "bm_sdpa_prepare failed");
        }
    }
    for (uint32_t u = 0u; st == BM_OK && u < llm->num_unique_moe; u++) {
        st = bm_moe_w4a16_prepare(llm->unique_moe[u], seq_q);
        if (st != BM_OK) {
            set_msg(message, message_size, "bm_moe_w4a16_prepare failed");
        }
    }
    if (st == BM_OK &&
        (mode == BM_LLM_MOE_HETERO ||
         (mode == BM_LLM_MOE_AUTO && should_use_hetero_layer(&c->desc, seq_q)))) {
        st = core_ensure_hetero(c, seq_q, message, message_size);
    }
    return st;
}

bm_status bm_llm_moe_w4a16_prepare(bm_llm_moe_w4a16 *llm, uint32_t seq_q,
                                   uint32_t pos_offset, bm_llm_moe_mode mode,
                                   char *message, size_t message_size)
{
    if (llm == NULL || seq_q == 0u || !valid_mode(mode)) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)pos_offset + (uint64_t)seq_q >
        (uint64_t)llm->desc.layer.max_seq_len) {
        set_msg(message, message_size, "pos_offset + seq_q exceeds max_seq_len");
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&llm->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        st = llm_prepare_locked(llm, seq_q, pos_offset, mode, message,
                                message_size);
    }
    pthread_mutex_unlock(&llm->lock);
    return st;
}

static int validate_llm_strided_io(const bm_llm_moe_w4a16 *llm,
                                   const bm_llm_moe_w4a16_kv_cache *kv,
                                   uint32_t seq_q, uint32_t pos_offset,
                                   int logits_last_only, void *logits_buf,
                                   int has_argmax, void *argmax_buf,
                                   int require_shared)
{
    if (llm == NULL || kv == NULL || kv->k == NULL || kv->v == NULL ||
        seq_q == 0u) {
        return 0;
    }
    if (logits_last_only != 0 && logits_last_only != 1) {
        return 0;
    }
    const bm_llm_moe_w4a16_desc *d = &llm->desc;
    const bm_moe_layer_w4a16_desc *ld = &d->layer;
    if ((uint64_t)pos_offset + (uint64_t)seq_q > (uint64_t)ld->max_seq_len) {
        return 0;
    }
    if (require_shared && !llm->all_weights_shared) {
        return 0;
    }
    if ((uint64_t)seq_q * (uint64_t)(ld->hidden_dim >> 3) > UINT32_MAX ||
        (uint64_t)seq_q * (uint64_t)ld->heads_q * (uint64_t)(ld->head_dim >> 3) >
            UINT32_MAX) {
        return 0;
    }

    const uint32_t lm_rows = logits_last_only ? 1u : seq_q;
    if (logits_buf == NULL) {
        if (!has_argmax || lm_rows != 1u) {
            return 0;
        }
    } else {
        size_t lb = 0u;
        if (mul_sz_ovf((size_t)lm_rows, (size_t)d->vocab_size, &lb) ||
            mul_sz_ovf(lb, 2u, &lb) || !buf_ok(logits_buf, lb, require_shared)) {
            return 0;
        }
    }
    if (argmax_buf != NULL &&
        !buf_ok(argmax_buf, sizeof(uint32_t), require_shared)) {
        return 0;
    }

    const size_t kv_b = (size_t)ld->heads_kv * (size_t)ld->max_seq_len *
                        (size_t)ld->head_dim * 2u;
    for (uint32_t l = 0u; l < d->num_layers; l++) {
        if (!buf_ok(kv->k[l], kv_b, require_shared) ||
            !buf_ok(kv->v[l], kv_b, require_shared)) {
            return 0;
        }
    }
    return 1;
}

static bm_status llm_forward_encode_locked(
    bm_llm_moe_w4a16 *llm, id<MTLCommandBuffer> cb,
    const bm_llm_moe_w4a16_kv_cache *kv, id<MTLBuffer> tok_mtl, uint32_t seq_q,
    uint32_t pos_offset, int logits_last_only, void *logits_buf,
    void *argmax_buf)
{
    const bm_llm_moe_w4a16_desc *d = &llm->desc;
    const uint32_t h = d->layer.hidden_dim;
    const uint32_t v = d->vocab_size;
    const uint32_t L = d->num_layers;
    const uint32_t seq_kv = pos_offset + seq_q;
    const uint32_t lm_rows = logits_last_only ? 1u : seq_q;
    moe_attn_core *c = &llm->core;

    bm_status st = core_ensure_rope(c, seq_kv, NULL, 0u);
    if (st == BM_OK) {
        st = llm_ensure_scratch(llm, seq_q, NULL, 0u);
    }
    if (st != BM_OK) {
        return st;
    }

    // 1. Embedding lookup: tok_mtl -> sc_h[0]
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    encode_embed_gpu(llm, enc, tok_mtl, seq_q);
    [enc endEncoding];

    // 2. Layer 0 Pre-Attention RMSNorm: sc_h[0] -> sc_h1
    st = bm_gpu_rmsnorm_encode(
        c->mlops, (__bridge void *)cb, (__bridge void *)llm->sc_h[0], 0u,
        (__bridge void *)llm->layers[0].norm_attn_w, 0u,
        (__bridge void *)c->sc_h1, 0u, seq_q, h, d->layer.eps, BM_MLOPS_F16);
    if (st != BM_OK) {
        return st;
    }

    // 3. All L stacked MoE Transformer layers with fused cross-layer Res+Norm
    for (uint32_t l = 0u; l < L; l++) {
        id<MTLBuffer> x_in = llm->sc_h[l & 1u];
        id<MTLBuffer> x_out = llm->sc_h[(l + 1u) & 1u];
        st = encode_layer_body_strided(
            c, cb, &llm->layers[l], llm->layer_moe[l], x_in,
            (__bridge id<MTLBuffer>)kv->k[l], (__bridge id<MTLBuffer>)kv->v[l],
            seq_q, pos_offset);
        if (st != BM_OK) {
            return st;
        }
        if (l + 1u < L) {
            st = bm_gpu_res_rmsnorm_encode(
                c->mlops, (__bridge void *)cb, (__bridge void *)c->sc_res_mid,
                0u, (__bridge void *)c->sc_moe_out, 0u,
                (__bridge void *)llm->layers[l + 1u].norm_attn_w, 0u,
                (__bridge void *)x_out, 0u, (__bridge void *)c->sc_h1, 0u,
                seq_q, h, d->layer.eps, BM_MLOPS_F16);
        } else {
            size_t last_off =
                logits_last_only ? ((size_t)(seq_q - 1u) * (size_t)h * 2u) : 0u;
            st = bm_gpu_res_rmsnorm_encode(
                c->mlops, (__bridge void *)cb, (__bridge void *)c->sc_res_mid,
                last_off, (__bridge void *)c->sc_moe_out, last_off,
                (__bridge void *)llm->norm_final_w, 0u, (__bridge void *)x_out,
                0u, (__bridge void *)c->sc_h1, 0u, lm_rows, h, d->layer.eps,
                BM_MLOPS_F16);
        }
        if (st != BM_OK) {
            return st;
        }
    }

    // 4 & 5. LM Head + optional 2-stage GPU argmax in one encoder
    id<MTLBuffer> dst_logits = (logits_buf != NULL)
                                   ? (__bridge id<MTLBuffer>)logits_buf
                                   : llm->sc_logits_b;
    enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    if (d->lm_head_is_fp16) {
        encode_f16_lm_head(llm, enc, c->sc_h1, dst_logits, lm_rows);
    } else {
        st = bm_gpu_qgemm_encode(
            c->gpu_qgemm, enc, lm_rows, v, h, d->layer.attn_group_size,
            c->sc_h1, llm->lm_head_w, llm->lm_head_s,
            d->lm_head_has_zeros ? llm->lm_head_z : nil, dst_logits);
        if (st != BM_OK) {
            [enc endEncoding];
            return st;
        }
    }
    if (argmax_buf != NULL) {
        encode_argmax_gpu(llm, enc, dst_logits, 1u,
                          (uint64_t)(lm_rows - 1u) * (uint64_t)v, 0ull,
                          (__bridge id<MTLBuffer>)argmax_buf);
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_llm_moe_w4a16_forward_encode(bm_llm_moe_w4a16 *llm,
                                          void *command_buffer,
                                          const bm_llm_moe_w4a16_kv_cache *kv,
                                          void *tokens_buf, uint32_t seq_q,
                                          uint32_t pos_offset,
                                          int logits_last_only,
                                          void *logits_buf, void *argmax_buf)
{
    if (command_buffer == NULL || tokens_buf == NULL) {
        return BM_ERR_ARG;
    }
    if (!validate_llm_strided_io(llm, kv, seq_q, pos_offset, logits_last_only,
                                 logits_buf, argmax_buf != NULL, argmax_buf,
                                 0)) {
        return BM_ERR_ARG;
    }
    if (!buf_ok(tokens_buf, (size_t)seq_q * sizeof(uint32_t), 0)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> tok_mtl = (__bridge id<MTLBuffer>)tokens_buf;
    if (tok_mtl.storageMode != MTLStorageModePrivate &&
        tok_mtl.contents != NULL) {
        bm_status vst = validate_host_tokens((const uint32_t *)tok_mtl.contents,
                                             seq_q, llm->desc.vocab_size);
        if (vst != BM_OK) {
            return vst;
        }
    }

    pthread_mutex_lock(&llm->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        st = llm_forward_encode_locked(
            llm, (__bridge id<MTLCommandBuffer>)command_buffer, kv, tok_mtl,
            seq_q, pos_offset, logits_last_only, logits_buf, argmax_buf);
    }
    pthread_mutex_unlock(&llm->lock);
    return st;
}

typedef struct moe_cpu_embed_ctx {
    const uint32_t *tokens;
    const void *embed_w;
    const uint16_t *embed_s;
    const uint8_t *embed_z;
    uint16_t *out;
    uint32_t seq_q;
    uint32_t hidden_dim;
    uint32_t group_size;
    int is_w4a16;
    uint32_t parts;
} moe_cpu_embed_ctx;

static void moe_cpu_embed_part(void *vctx, uint32_t idx)
{
    const moe_cpu_embed_ctx *c = vctx;
    const uint32_t chunks = c->parts;
    uint32_t s0 = (uint32_t)(((uint64_t)idx * c->seq_q) / chunks);
    uint32_t s1 = (uint32_t)(((uint64_t)(idx + 1u) * c->seq_q) / chunks);
    const uint32_t h = c->hidden_dim;
    if (!c->is_w4a16) {
        const uint16_t *ew = (const uint16_t *)c->embed_w;
        for (uint32_t s = s0; s < s1; s++) {
            memcpy(c->out + (size_t)s * h, ew + (size_t)c->tokens[s] * h,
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

static bm_status llm_run_hetero_locked(
    bm_llm_moe_w4a16 *llm, const bm_llm_moe_w4a16_kv_cache *kv,
    const uint32_t *tokens, uint32_t seq_q, uint32_t pos_offset,
    int logits_last_only, void *logits_buf, uint32_t *argmax_token_out,
    double *gpu_ns_out)
{
    const bm_llm_moe_w4a16_desc *d = &llm->desc;
    const uint32_t h = d->layer.hidden_dim;
    const uint32_t v = d->vocab_size;
    const uint32_t L = d->num_layers;
    const uint32_t seq_kv = pos_offset + seq_q;
    const uint32_t lm_rows = logits_last_only ? 1u : seq_q;
    moe_attn_core *c = &llm->core;
    double total_gpu_ns = 0.0;

    bm_status st = core_ensure_rope(c, seq_kv, NULL, 0u);
    if (st == BM_OK) {
        st = llm_ensure_scratch(llm, seq_q, NULL, 0u);
    }
    if (st == BM_OK) {
        st = core_ensure_hetero(c, seq_q, NULL, 0u);
    }
    if (st != BM_OK) {
        return st;
    }

    // 1. CPU parallel embedding lookup into sc_h[0] (on bm_sme_pool)
    uint32_t th = get_llm_moe_pcores();
    if (th > seq_q) {
        th = seq_q;
    }
    moe_cpu_embed_ctx ecx = {
        .tokens = tokens,
        .embed_w = llm->embed_w.contents,
        .embed_s = d->embed_is_w4a16 ? (const uint16_t *)llm->embed_s.contents
                                     : NULL,
        .embed_z = (d->embed_is_w4a16 && llm->embed_z != nil)
                       ? (const uint8_t *)llm->embed_z.contents
                       : NULL,
        .out = (uint16_t *)llm->sc_h[0].contents,
        .seq_q = seq_q,
        .hidden_dim = h,
        .group_size = d->layer.attn_group_size,
        .is_w4a16 = d->embed_is_w4a16,
        .parts = 1u,
    };
    if ((size_t)seq_q * h * 2u < BM_LLM_MOE_CPU_PAR_BYTES || th <= 1u) {
        moe_cpu_embed_part(&ecx, 0u);
    } else {
        ecx.parts = th;
        bm_sme_pool_run(moe_cpu_embed_part, &ecx, th);
    }

    // 2. Layer 0 Pre-Attention RMSNorm on CPU
    st = bm_cpu_rmsnorm(llm->sc_h[0].contents,
                        llm->layers[0].norm_attn_w.contents, c->sc_h1.contents,
                        seq_q, h, d->layer.eps, BM_MLOPS_F16, 0u);
    if (st != BM_OK) {
        return st;
    }

    // 3. All L layers in whole-machine HETERO mode with fused cross-layer Res+Norm
    for (uint32_t l = 0u; l < L; l++) {
        id<MTLBuffer> x_in = llm->sc_h[l & 1u];
        id<MTLBuffer> x_out = llm->sc_h[(l + 1u) & 1u];
        st = run_layer_body_hetero(
            c, &llm->layers[l], llm->layer_moe[l], x_in,
            (__bridge id<MTLBuffer>)kv->k[l], (__bridge id<MTLBuffer>)kv->v[l],
            seq_q, pos_offset, gpu_ns_out != NULL ? &total_gpu_ns : NULL);
        if (st != BM_OK) {
            return st;
        }
        if (l + 1u < L) {
            st = bm_cpu_res_rmsnorm(c->sc_res_mid.contents,
                                    c->sc_moe_out.contents,
                                    llm->layers[l + 1u].norm_attn_w.contents,
                                    x_out.contents, c->sc_h1.contents, seq_q, h,
                                    d->layer.eps, BM_MLOPS_F16, 0u);
        } else {
            size_t off_el = logits_last_only ? ((size_t)(seq_q - 1u) * h) : 0u;
            st = bm_cpu_res_rmsnorm(
                (const uint16_t *)c->sc_res_mid.contents + off_el,
                (const uint16_t *)c->sc_moe_out.contents + off_el,
                llm->norm_final_w.contents, x_out.contents, c->sc_h1.contents,
                lm_rows, h, d->layer.eps, BM_MLOPS_F16, 0u);
        }
        if (st != BM_OK) {
            return st;
        }
    }

    // 4 & 5. LM head + optional argmax
    id<MTLBuffer> dst_logits = (logits_buf != NULL)
                                   ? (__bridge id<MTLBuffer>)logits_buf
                                   : llm->sc_logits_b;
    if (!d->lm_head_is_fp16 && lm_rows >= BM_LLM_MOE_HETERO_LM_MIN_ROWS) {
        st = llm_ensure_hetero_lm_head(llm, lm_rows, NULL, 0u);
        if (st != BM_OK) {
            return st;
        }
        bm_qgemm_hetero_call call = {0};
        st = bm_qgemm_hetero_run(
            llm->h_lm_head, c->sc_h1, llm->lm_head_w, llm->lm_head_s,
            d->lm_head_has_zeros ? llm->lm_head_z : nil, dst_logits,
            BM_QGEMM_HETERO_BALANCE, gpu_ns_out != NULL ? &call : NULL);
        if (st != BM_OK) {
            return st;
        }
        total_gpu_ns += (double)call.gpu_ns;
        if (argmax_token_out != NULL) {
            const uint16_t *last_row = (const uint16_t *)dst_logits.contents +
                                       (size_t)(lm_rows - 1u) * v;
            *argmax_token_out = cpu_argmax_f16(last_row, v);
        }
    } else {
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        if (d->lm_head_is_fp16) {
            encode_f16_lm_head(llm, enc, c->sc_h1, dst_logits, lm_rows);
        } else {
            st = bm_gpu_qgemm_encode(
                c->gpu_qgemm, enc, lm_rows, v, h, d->layer.attn_group_size,
                c->sc_h1, llm->lm_head_w, llm->lm_head_s,
                d->lm_head_has_zeros ? llm->lm_head_z : nil, dst_logits);
            if (st != BM_OK) {
                [enc endEncoding];
                return st;
            }
        }
        if (argmax_token_out != NULL) {
            encode_argmax_gpu(llm, enc, dst_logits, 1u,
                              (uint64_t)(lm_rows - 1u) * (uint64_t)v, 0ull,
                              llm->sc_argmax);
        }
        [enc endEncoding];
        double hgns = 0.0;
        st = core_wait_cb(c, cb, gpu_ns_out != NULL ? &hgns : NULL);
        if (st != BM_OK) {
            return st;
        }
        total_gpu_ns += hgns;
        if (argmax_token_out != NULL) {
            *argmax_token_out = ((const uint32_t *)llm->sc_argmax.contents)[0];
        }
    }
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = total_gpu_ns;
    }
    return BM_OK;
}

static bm_status llm_forward_locked(bm_llm_moe_w4a16 *llm,
                                    const bm_llm_moe_w4a16_kv_cache *kv,
                                    const uint32_t *tokens, uint32_t seq_q,
                                    uint32_t pos_offset, int logits_last_only,
                                    void *logits_buf,
                                    uint32_t *argmax_token_out,
                                    bm_llm_moe_mode mode, double *gpu_ns_out)
{
    int use_hetero = 0;
    if (mode == BM_LLM_MOE_HETERO) {
        use_hetero = 1;
    } else if (mode == BM_LLM_MOE_AUTO &&
               should_use_hetero_layer(&llm->desc.layer, seq_q) &&
               validate_llm_strided_io(llm, kv, seq_q, pos_offset,
                                       logits_last_only, logits_buf,
                                       argmax_token_out != NULL, NULL, 1)) {
        use_hetero = 1;
    }
    if (use_hetero) {
        return llm_run_hetero_locked(llm, kv, tokens, seq_q, pos_offset,
                                     logits_last_only, logits_buf,
                                     argmax_token_out, gpu_ns_out);
    }

    bm_status st = llm_ensure_scratch(llm, seq_q, NULL, 0u);
    if (st != BM_OK) {
        return st;
    }
    memcpy(llm->sc_tokens.contents, tokens, (size_t)seq_q * sizeof(uint32_t));
    id<MTLCommandBuffer> cb = [llm->core.queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    st = llm_forward_encode_locked(
        llm, cb, kv, llm->sc_tokens, seq_q, pos_offset, logits_last_only,
        logits_buf,
        argmax_token_out != NULL ? (__bridge void *)llm->sc_argmax : NULL);
    if (st != BM_OK) {
        return st;
    }
    st = core_wait_cb(&llm->core, cb, gpu_ns_out);
    if (st == BM_OK && argmax_token_out != NULL) {
        *argmax_token_out = ((const uint32_t *)llm->sc_argmax.contents)[0];
    }
    return st;
}

bm_status bm_llm_moe_w4a16_forward(bm_llm_moe_w4a16 *llm,
                                   const bm_llm_moe_w4a16_kv_cache *kv,
                                   const uint32_t *tokens, uint32_t seq_q,
                                   uint32_t pos_offset, int logits_last_only,
                                   void *logits_buf, uint32_t *argmax_token_out,
                                   bm_llm_moe_mode mode, double *gpu_ns_out)
{
    if (!valid_mode(mode)) {
        return BM_ERR_ARG;
    }
    const int req_shared = (mode == BM_LLM_MOE_HETERO) ? 1 : 0;
    if (!validate_llm_strided_io(llm, kv, seq_q, pos_offset, logits_last_only,
                                 logits_buf, argmax_token_out != NULL, NULL,
                                 req_shared)) {
        return BM_ERR_ARG;
    }
    bm_status vst = validate_host_tokens(tokens, seq_q, llm->desc.vocab_size);
    if (vst != BM_OK) {
        return vst;
    }

    pthread_mutex_lock(&llm->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        st = llm_forward_locked(llm, kv, tokens, seq_q, pos_offset,
                                logits_last_only, logits_buf, argmax_token_out,
                                mode, gpu_ns_out);
    }
    pthread_mutex_unlock(&llm->lock);
    return st;
}

bm_status bm_llm_moe_w4a16_generate(bm_llm_moe_w4a16 *llm,
                                    const bm_llm_moe_w4a16_kv_cache *kv,
                                    const uint32_t *prompt_tokens,
                                    uint32_t prompt_len,
                                    uint32_t max_new_tokens,
                                    const bm_llm_sample_params *sample,
                                    bm_llm_moe_mode mode, uint32_t *out_tokens,
                                    double *prefill_ns_out,
                                    double *decode_ns_out)
{
    if (llm == NULL || kv == NULL || prompt_tokens == NULL ||
        prompt_len == 0u || max_new_tokens == 0u || out_tokens == NULL ||
        !valid_mode(mode) || !valid_sample_params(sample)) {
        return BM_ERR_ARG;
    }
    const uint64_t total_kv =
        (uint64_t)prompt_len + (uint64_t)(max_new_tokens - 1u);
    if (total_kv > (uint64_t)llm->desc.layer.max_seq_len) {
        return BM_ERR_ARG;
    }
    const int req_shared = (mode == BM_LLM_MOE_HETERO) ? 1 : 0;
    if (!validate_llm_strided_io(llm, kv, prompt_len, 0u, 1, NULL, 1, NULL,
                                 req_shared)) {
        return BM_ERR_ARG;
    }
    bm_status st =
        validate_host_tokens(prompt_tokens, prompt_len, llm->desc.vocab_size);
    if (st != BM_OK) {
        return st;
    }

    pthread_mutex_lock(&llm->lock);
    @autoreleasepool {
        if (max_new_tokens > 1u) {
            st = llm_prepare_locked(llm, 1u, (uint32_t)(total_kv - 1u), mode,
                                    NULL, 0u);
        }
        if (st == BM_OK) {
            st = llm_prepare_locked(llm, prompt_len, 0u, mode, NULL, 0u);
        }
        if (st == BM_OK) {
            const int greedy = (sample == NULL || sample->temperature == 0.0f);
            uint64_t rng = sample != NULL ? sample->seed : 0ull;
            const uint32_t v = llm->desc.vocab_size;

            uint64_t t_pre0 = bm_cpu_now_ns();
            uint32_t tok = 0u;
            if (greedy) {
                st = llm_forward_locked(llm, kv, prompt_tokens, prompt_len, 0u,
                                        1, NULL, &tok, mode, NULL);
            } else {
                st = llm_forward_locked(llm, kv, prompt_tokens, prompt_len, 0u,
                                        1, (__bridge void *)llm->sc_logits_b,
                                        NULL, mode, NULL);
                if (st == BM_OK) {
                    st = bm_llm_sample_f16(
                        (const uint16_t *)llm->sc_logits_b.contents, v, sample,
                        &rng, &tok);
                }
            }
            uint64_t t_pre1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                out_tokens[0] = tok;
                if (prefill_ns_out != NULL) {
                    *prefill_ns_out = (double)(t_pre1 - t_pre0);
                }
                uint64_t t_dec0 = bm_cpu_now_ns();
                for (uint32_t step = 1u; step < max_new_tokens; step++) {
                    uint32_t pos = prompt_len + step - 1u;
                    uint32_t next_tok = 0u;
                    if (greedy) {
                        st = llm_forward_locked(llm, kv, &tok, 1u, pos, 1, NULL,
                                                &next_tok, mode, NULL);
                    } else {
                        st = llm_forward_locked(
                            llm, kv, &tok, 1u, pos, 1,
                            (__bridge void *)llm->sc_logits_b, NULL, mode,
                            NULL);
                        if (st == BM_OK) {
                            st = bm_llm_sample_f16(
                                (const uint16_t *)llm->sc_logits_b.contents, v,
                                sample, &rng, &next_tok);
                        }
                    }
                    if (st != BM_OK) {
                        break;
                    }
                    tok = next_tok;
                    out_tokens[step] = tok;
                }
                uint64_t t_dec1 = bm_cpu_now_ns();
                if (st == BM_OK && decode_ns_out != NULL) {
                    *decode_ns_out =
                        max_new_tokens > 1u ? (double)(t_dec1 - t_dec0) : 0.0;
                }
            }
        }
    }
    pthread_mutex_unlock(&llm->lock);
    return st;
}

// ---------------------------------------------------------------------------
// Paged & Quantized (NATIVE / Int8 / Q4) Multi-Layer Decode API
// ---------------------------------------------------------------------------

bm_status bm_llm_moe_w4a16_paged_prepare(
    bm_llm_moe_w4a16 *llm, const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    char *message, size_t message_size)
{
    if (llm == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan;
    bm_status st = check_layer_paged_desc(&llm->desc.layer, paged_desc, &plan);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid paged KV descriptor");
        return st;
    }
    const uint32_t M = paged_desc->batch * paged_desc->seq_q;

    pthread_mutex_lock(&llm->lock);
    @autoreleasepool {
        moe_attn_core *c = &llm->core;
        st = core_ensure_rope(c, paged_desc->max_seq_kv, message, message_size);
        if (st == BM_OK) {
            st = llm_ensure_scratch(llm, M, message, message_size);
        }
        if (st == BM_OK) {
            st = llm_ensure_logits_scratch(llm, paged_desc->batch, message,
                                           message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_qgemm_prepare(c->gpu_qgemm, M, c->n_qkv,
                                      c->desc.hidden_dim,
                                      c->desc.attn_group_size,
                                      c->desc.attn_has_zeros, message,
                                      message_size);
        }
        if (st == BM_OK) {
            st = bm_gpu_qgemm_prepare(c->gpu_qgemm, M, c->desc.hidden_dim,
                                      c->q_dim, c->desc.attn_group_size,
                                      c->desc.attn_has_zeros, message,
                                      message_size);
        }
        if (st == BM_OK && !llm->desc.lm_head_is_fp16) {
            st = bm_gpu_qgemm_prepare(c->gpu_qgemm, paged_desc->batch,
                                      llm->desc.vocab_size, c->desc.hidden_dim,
                                      c->desc.attn_group_size,
                                      llm->desc.lm_head_has_zeros, message,
                                      message_size);
            if (st == BM_OK && paged_desc->seq_q > 1u) {
                st = bm_gpu_qgemm_prepare(
                    c->gpu_qgemm, M, llm->desc.vocab_size, c->desc.hidden_dim,
                    c->desc.attn_group_size, llm->desc.lm_head_has_zeros,
                    message, message_size);
            }
        }
        if (st == BM_OK) {
            bm_sdpa_paged_desc sd = make_sdpa_paged_desc(&c->desc, paged_desc);
            st = bm_sdpa_paged_prepare(c->sdpa, &sd);
            if (st != BM_OK) {
                set_msg(message, message_size, "bm_sdpa_paged_prepare failed");
            }
        }
        for (uint32_t u = 0u; st == BM_OK && u < llm->num_unique_moe; u++) {
            st = bm_moe_w4a16_prepare(llm->unique_moe[u], M);
            if (st != BM_OK) {
                set_msg(message, message_size, "bm_moe_w4a16_prepare failed");
            }
        }
    }
    pthread_mutex_unlock(&llm->lock);
    return st;
}

static int validate_llm_paged_io(const bm_llm_moe_w4a16 *llm,
                                 const bm_llm_moe_w4a16_paged_kv_desc *pd,
                                 const bm_llm_moe_w4a16_paged_kv_cache *pkv,
                                 int logits_last_only, void *logits_buf,
                                 int has_argmax, void *argmax_buf,
                                 bm_sdpa_paged_plan *plan_out)
{
    if (llm == NULL || pd == NULL || pkv == NULL || pkv->k_cache == NULL ||
        pkv->v_cache == NULL) {
        return 0;
    }
    if (logits_last_only != 0 && logits_last_only != 1) {
        return 0;
    }
    bm_sdpa_paged_plan plan;
    if (check_layer_paged_desc(&llm->desc.layer, pd, &plan) != BM_OK) {
        return 0;
    }
    if (plan.k_scale_bytes > 0u &&
        (pkv->k_scales == NULL || pkv->v_scales == NULL)) {
        return 0;
    }
    if (plan.k_scale_bytes == 0u &&
        (pkv->k_scales != NULL || pkv->v_scales != NULL)) {
        return 0;
    }
    if (plan.k_zero_bytes > 0u &&
        (pkv->k_zeros == NULL || pkv->v_zeros == NULL)) {
        return 0;
    }
    if (plan.k_zero_bytes == 0u &&
        (pkv->k_zeros != NULL || pkv->v_zeros != NULL)) {
        return 0;
    }

    const uint32_t lm_rows =
        logits_last_only ? pd->batch : (pd->batch * pd->seq_q);
    if (logits_buf == NULL) {
        if (!has_argmax || (!logits_last_only && pd->seq_q > 1u)) {
            return 0;
        }
    } else {
        size_t lb = 0u;
        if (mul_sz_ovf((size_t)lm_rows, (size_t)llm->desc.vocab_size, &lb) ||
            mul_sz_ovf(lb, 2u, &lb) || !buf_ok(logits_buf, lb, 0)) {
            return 0;
        }
    }
    if (argmax_buf != NULL &&
        !buf_ok(argmax_buf, (size_t)pd->batch * sizeof(uint32_t), 0)) {
        return 0;
    }

    for (uint32_t l = 0u; l < llm->desc.num_layers; l++) {
        void *ks = (plan.k_scale_bytes > 0u) ? pkv->k_scales[l] : NULL;
        void *vs = (plan.v_scale_bytes > 0u) ? pkv->v_scales[l] : NULL;
        void *kz = (plan.k_zero_bytes > 0u) ? pkv->k_zeros[l] : NULL;
        void *vz = (plan.v_zero_bytes > 0u) ? pkv->v_zeros[l] : NULL;
        if (!validate_single_paged_kv(&plan, pd, pkv->k_cache[l],
                                      pkv->v_cache[l], ks, vs, kz, vz,
                                      pkv->block_tables, pkv->seq_lens)) {
            return 0;
        }
    }
    if (plan_out != NULL) {
        *plan_out = plan;
    }
    return 1;
}

static bm_status llm_paged_forward_encode_locked(
    bm_llm_moe_w4a16 *llm, id<MTLCommandBuffer> cb,
    const bm_llm_moe_w4a16_paged_kv_desc *pd,
    const bm_llm_moe_w4a16_paged_kv_cache *pkv, id<MTLBuffer> tok_mtl,
    int logits_last_only, void *logits_buf, void *argmax_buf)
{
    const bm_llm_moe_w4a16_desc *d = &llm->desc;
    const uint32_t h = d->layer.hidden_dim;
    const uint32_t v = d->vocab_size;
    const uint32_t L = d->num_layers;
    const uint32_t M = pd->batch * pd->seq_q;
    const uint32_t lm_rows = logits_last_only ? pd->batch : M;
    moe_attn_core *c = &llm->core;

    bm_status st = core_ensure_rope(c, pd->max_seq_kv, NULL, 0u);
    if (st == BM_OK) {
        st = llm_ensure_scratch(llm, M, NULL, 0u);
    }
    if (st == BM_OK && logits_buf == NULL) {
        st = llm_ensure_logits_scratch(llm, pd->batch, NULL, 0u);
    }
    if (st != BM_OK) {
        return st;
    }

    // 1. Embedding lookup: [M] tokens -> sc_h[0] [M, H]
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    encode_embed_gpu(llm, enc, tok_mtl, M);
    [enc endEncoding];

    // 2. Layer 0 Pre-Attention RMSNorm
    st = bm_gpu_rmsnorm_encode(
        c->mlops, (__bridge void *)cb, (__bridge void *)llm->sc_h[0], 0u,
        (__bridge void *)llm->layers[0].norm_attn_w, 0u,
        (__bridge void *)c->sc_h1, 0u, M, h, d->layer.eps, BM_MLOPS_F16);
    if (st != BM_OK) {
        return st;
    }

    // 3. All L stacked MoE Transformer layers over paged/quantized KV
    id<MTLBuffer> b_bt = (__bridge id<MTLBuffer>)pkv->block_tables;
    id<MTLBuffer> b_sl = (__bridge id<MTLBuffer>)pkv->seq_lens;
    const int has_sc = (pd->kv_format != BM_SDPA_KV_NATIVE);
    const int has_zp = (has_sc && pd->kv_has_zeros != 0);

    for (uint32_t l = 0u; l < L; l++) {
        id<MTLBuffer> x_in = llm->sc_h[l & 1u];
        id<MTLBuffer> x_out = llm->sc_h[(l + 1u) & 1u];
        id<MTLBuffer> ks =
            has_sc ? (__bridge id<MTLBuffer>)pkv->k_scales[l] : nil;
        id<MTLBuffer> vs =
            has_sc ? (__bridge id<MTLBuffer>)pkv->v_scales[l] : nil;
        id<MTLBuffer> kz =
            has_zp ? (__bridge id<MTLBuffer>)pkv->k_zeros[l] : nil;
        id<MTLBuffer> vz =
            has_zp ? (__bridge id<MTLBuffer>)pkv->v_zeros[l] : nil;

        st = encode_layer_body_paged(
            c, cb, &llm->layers[l], llm->layer_moe[l], pd,
            (__bridge id<MTLBuffer>)pkv->k_cache[l],
            (__bridge id<MTLBuffer>)pkv->v_cache[l], ks, vs, kz, vz, b_bt, b_sl,
            x_in);
        if (st != BM_OK) {
            return st;
        }
        if (l + 1u < L) {
            st = bm_gpu_res_rmsnorm_encode(
                c->mlops, (__bridge void *)cb, (__bridge void *)c->sc_res_mid,
                0u, (__bridge void *)c->sc_moe_out, 0u,
                (__bridge void *)llm->layers[l + 1u].norm_attn_w, 0u,
                (__bridge void *)x_out, 0u, (__bridge void *)c->sc_h1, 0u, M, h,
                d->layer.eps, BM_MLOPS_F16);
        } else if (!logits_last_only || pd->seq_q == 1u) {
            st = bm_gpu_res_rmsnorm_encode(
                c->mlops, (__bridge void *)cb, (__bridge void *)c->sc_res_mid,
                0u, (__bridge void *)c->sc_moe_out, 0u,
                (__bridge void *)llm->norm_final_w, 0u, (__bridge void *)x_out,
                0u, (__bridge void *)c->sc_h1, 0u, lm_rows, h, d->layer.eps,
                BM_MLOPS_F16);
        } else {
            // batch >= 1, seq_q > 1, logits_last_only == 1: gather last token
            // of each sequence with fused residual add, then final RMSNorm.
            enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            moe_gather_last_params glp = {pd->batch, pd->seq_q, h};
            const uint64_t tot = (uint64_t)pd->batch * (uint64_t)(h >> 3);
            const uint32_t tg = tot < 256u ? 64u : 256u;
            [enc setComputePipelineState:c->p_res_add_gather];
            [enc setBuffer:c->sc_res_mid offset:0 atIndex:0];
            [enc setBuffer:c->sc_moe_out offset:0 atIndex:1];
            [enc setBuffer:x_out offset:0 atIndex:2];
            [enc setBytes:&glp length:sizeof glp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (NSUInteger)((tot + tg - 1u) / tg),
                                          1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
            [enc endEncoding];

            st = bm_gpu_rmsnorm_encode(
                c->mlops, (__bridge void *)cb, (__bridge void *)x_out, 0u,
                (__bridge void *)llm->norm_final_w, 0u,
                (__bridge void *)c->sc_h1, 0u, pd->batch, h, d->layer.eps,
                BM_MLOPS_F16);
        }
        if (st != BM_OK) {
            return st;
        }
    }

    // 4 & 5. LM head + optional batched 2-stage GPU argmax
    id<MTLBuffer> dst_logits = (logits_buf != NULL)
                                   ? (__bridge id<MTLBuffer>)logits_buf
                                   : llm->sc_logits_b;
    enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    if (d->lm_head_is_fp16) {
        encode_f16_lm_head(llm, enc, c->sc_h1, dst_logits, lm_rows);
    } else {
        st = bm_gpu_qgemm_encode(
            c->gpu_qgemm, enc, lm_rows, v, h, d->layer.attn_group_size,
            c->sc_h1, llm->lm_head_w, llm->lm_head_s,
            d->lm_head_has_zeros ? llm->lm_head_z : nil, dst_logits);
        if (st != BM_OK) {
            [enc endEncoding];
            return st;
        }
    }
    if (argmax_buf != NULL) {
        uint64_t row_off =
            (!logits_last_only && pd->seq_q > 1u)
                ? ((uint64_t)(pd->seq_q - 1u) * (uint64_t)v)
                : 0ull;
        uint64_t row_stride =
            (!logits_last_only && pd->seq_q > 1u)
                ? ((uint64_t)pd->seq_q * (uint64_t)v)
                : (uint64_t)v;
        encode_argmax_gpu(llm, enc, dst_logits, pd->batch, row_off, row_stride,
                          (__bridge id<MTLBuffer>)argmax_buf);
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_llm_moe_w4a16_paged_forward_encode(
    bm_llm_moe_w4a16 *llm, void *command_buffer,
    const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    const bm_llm_moe_w4a16_paged_kv_cache *paged_kv, void *tokens_buf,
    int logits_last_only, void *logits_buf, void *argmax_buf)
{
    if (command_buffer == NULL || tokens_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan;
    if (!validate_llm_paged_io(llm, paged_desc, paged_kv, logits_last_only,
                               logits_buf, argmax_buf != NULL, argmax_buf,
                               &plan)) {
        return BM_ERR_ARG;
    }
    const uint32_t M = paged_desc->batch * paged_desc->seq_q;
    if (!buf_ok(tokens_buf, (size_t)M * sizeof(uint32_t), 0)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> tok_mtl = (__bridge id<MTLBuffer>)tokens_buf;
    if (tok_mtl.storageMode != MTLStorageModePrivate &&
        tok_mtl.contents != NULL) {
        bm_status vst = validate_host_tokens((const uint32_t *)tok_mtl.contents,
                                             M, llm->desc.vocab_size);
        if (vst != BM_OK) {
            return vst;
        }
    }

    pthread_mutex_lock(&llm->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        st = llm_paged_forward_encode_locked(
            llm, (__bridge id<MTLCommandBuffer>)command_buffer, paged_desc,
            paged_kv, tok_mtl, logits_last_only, logits_buf, argmax_buf);
    }
    pthread_mutex_unlock(&llm->lock);
    return st;
}

bm_status bm_llm_moe_w4a16_paged_forward(
    bm_llm_moe_w4a16 *llm, const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    const bm_llm_moe_w4a16_paged_kv_cache *paged_kv, const uint32_t *tokens,
    int logits_last_only, void *logits_buf, uint32_t *argmax_tokens_out,
    double *gpu_ns_out)
{
    bm_sdpa_paged_plan plan;
    if (!validate_llm_paged_io(llm, paged_desc, paged_kv, logits_last_only,
                               logits_buf, argmax_tokens_out != NULL, NULL,
                               &plan)) {
        return BM_ERR_ARG;
    }
    const uint32_t M = paged_desc->batch * paged_desc->seq_q;
    bm_status vst = validate_host_tokens(tokens, M, llm->desc.vocab_size);
    if (vst != BM_OK) {
        return vst;
    }

    pthread_mutex_lock(&llm->lock);
    bm_status st = BM_OK;
    @autoreleasepool {
        st = llm_ensure_scratch(llm, M, NULL, 0u);
        if (st == BM_OK) {
            memcpy(llm->sc_tokens.contents, tokens,
                   (size_t)M * sizeof(uint32_t));
            id<MTLCommandBuffer> cb = [llm->core.queue commandBuffer];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = llm_paged_forward_encode_locked(
                    llm, cb, paged_desc, paged_kv, llm->sc_tokens,
                    logits_last_only, logits_buf,
                    argmax_tokens_out != NULL
                        ? (__bridge void *)llm->sc_argmax
                        : NULL);
                if (st == BM_OK) {
                    st = core_wait_cb(&llm->core, cb, gpu_ns_out);
                }
                if (st == BM_OK && argmax_tokens_out != NULL) {
                    memcpy(argmax_tokens_out, llm->sc_argmax.contents,
                           (size_t)paged_desc->batch * sizeof(uint32_t));
                }
            }
        }
    }
    pthread_mutex_unlock(&llm->lock);
    return st;
}
