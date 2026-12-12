// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/mlops.h>

typedef struct gpu_norm_params {
    uint32_t rows;
    uint32_t dim;
    uint32_t nvec;
    float eps;
    uint32_t has_w;
    uint32_t has_b;
} gpu_norm_params;

typedef struct gpu_rope_params {
    uint32_t batch;
    uint32_t heads_q;
    uint32_t heads_kv;
    uint32_t seq_len;
    uint32_t head_dim;
    uint32_t half_d;
    uint32_t pos_offset;
    uint32_t has_tables;
    uint32_t interleaved;
    float theta_base;
    uint64_t q_rows;
    uint64_t total_rows;
} gpu_rope_params;

typedef struct gpu_swiglu_params {
    uint64_t count;
    uint64_t full_vecs;
} gpu_swiglu_params;

typedef struct mlops_pipeline_set {
    int built;
    id<MTLComputePipelineState> rmsnorm_1vec;
    id<MTLComputePipelineState> rmsnorm_stream;
    id<MTLComputePipelineState> rmsnorm_gen;
    id<MTLComputePipelineState> res_rmsnorm_1vec;
    id<MTLComputePipelineState> res_rmsnorm_stream;
    id<MTLComputePipelineState> res_rmsnorm_gen;
    id<MTLComputePipelineState> layernorm_1vec;
    id<MTLComputePipelineState> layernorm_stream;
    id<MTLComputePipelineState> layernorm_gen;
    id<MTLComputePipelineState> softmax_1vec;
    id<MTLComputePipelineState> softmax_online;
    id<MTLComputePipelineState> softmax_gen;
    id<MTLComputePipelineState> rope_half_vec4;
    id<MTLComputePipelineState> rope_gen;
    id<MTLComputePipelineState> swiglu_vec;
    id<MTLComputePipelineState> swiglu_gen;
} mlops_pipeline_set;

struct bm_gpu_mlops {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> dummy_buf;
    pthread_mutex_t lock;
    mlops_pipeline_set sets[3];
};

static const char mlops_metal_body[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct gpu_norm_params {\n"
    "    uint rows;\n"
    "    uint dim;\n"
    "    uint nvec;\n"
    "    float eps;\n"
    "    uint has_w;\n"
    "    uint has_b;\n"
    "};\n"
    "\n"
    "struct gpu_rope_params {\n"
    "    uint batch;\n"
    "    uint heads_q;\n"
    "    uint heads_kv;\n"
    "    uint seq_len;\n"
    "    uint head_dim;\n"
    "    uint half_d;\n"
    "    uint pos_offset;\n"
    "    uint has_tables;\n"
    "    uint interleaved;\n"
    "    float theta_base;\n"
    "    ulong q_rows;\n"
    "    ulong total_rows;\n"
    "};\n"
    "\n"
    "struct gpu_swiglu_params {\n"
    "    ulong count;\n"
    "    ulong full_vecs;\n"
    "};\n"
    "\n"
    "#if MLOPS_DTYPE == 0\n"
    "typedef float elem_t;\n"
    "typedef float4 vec_t;\n"
    "typedef float4 rope4_t;\n"
    "typedef packed_float4 p4_t;\n"
    "constant uint VLEN = 4u;\n"
    "static inline float4 load_p4(device const elem_t *p) {\n"
    "    return float4(*(device const p4_t *)p);\n"
    "}\n"
    "static inline void store_p4(device elem_t *p, float4 v) {\n"
    "    *(device p4_t *)p = p4_t(v);\n"
    "}\n"
    "static inline void unpack_vec(vec_t v, thread float4 &a, thread float4 &b) {\n"
    "    a = v;\n"
    "    b = float4(0.0f);\n"
    "}\n"
    "static inline vec_t pack_vec(float4 a, float4 b) {\n"
    "    (void)b;\n"
    "    return a;\n"
    "}\n"
    "static inline float sum_vec_f(float4 a, float4 b) {\n"
    "    (void)b;\n"
    "    return (a[0] + a[1]) + (a[2] + a[3]);\n"
    "}\n"
    "static inline float sq_vec_f(float4 a, float4 b) {\n"
    "    (void)b;\n"
    "    return dot(a, a);\n"
    "}\n"
    "static inline float max_vec_f(float4 a, float4 b) {\n"
    "    (void)b;\n"
    "    return max(max(a[0], a[1]), max(a[2], a[3]));\n"
    "}\n"
    "static inline float4 load_r4(device const elem_t *p) {\n"
    "    return *(device const float4 *)p;\n"
    "}\n"
    "static inline void store_r4(device elem_t *p, float4 v) {\n"
    "    *(device float4 *)p = v;\n"
    "}\n"
    "#else\n"
    "#if MLOPS_DTYPE == 1\n"
    "typedef half elem_t;\n"
    "typedef vec<half, 8> vec_t;\n"
    "typedef half4 rope4_t;\n"
    "typedef packed_half4 p4_t;\n"
    "#else\n"
    "typedef bfloat elem_t;\n"
    "typedef vec<bfloat, 8> vec_t;\n"
    "typedef vec<bfloat, 4> rope4_t;\n"
    "typedef packed_bfloat4 p4_t;\n"
    "#endif\n"
    "constant uint VLEN = 8u;\n"
    "static inline float4 load_p4(device const elem_t *p) {\n"
    "    p4_t v = *(device const p4_t *)p;\n"
    "    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));\n"
    "}\n"
    "static inline void store_p4(device elem_t *p, float4 v) {\n"
    "    *(device p4_t *)p = p4_t(elem_t(v[0]), elem_t(v[1]), elem_t(v[2]), elem_t(v[3]));\n"
    "}\n"
    "static inline void unpack_vec(vec_t v, thread float4 &a, thread float4 &b) {\n"
    "    a = float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));\n"
    "    b = float4(float(v[4]), float(v[5]), float(v[6]), float(v[7]));\n"
    "}\n"
    "static inline vec_t pack_vec(float4 a, float4 b) {\n"
    "    return vec_t(elem_t(a[0]), elem_t(a[1]), elem_t(a[2]), elem_t(a[3]),\n"
    "                 elem_t(b[0]), elem_t(b[1]), elem_t(b[2]), elem_t(b[3]));\n"
    "}\n"
    "static inline float sum_vec_f(float4 a, float4 b) {\n"
    "    return ((a[0] + a[1]) + (a[2] + a[3])) + ((b[0] + b[1]) + (b[2] + b[3]));\n"
    "}\n"
    "static inline float sq_vec_f(float4 a, float4 b) {\n"
    "    return dot(a, a) + dot(b, b);\n"
    "}\n"
    "static inline float max_vec_f(float4 a, float4 b) {\n"
    "    return max(max(max(a[0], a[1]), max(a[2], a[3])),\n"
    "               max(max(b[0], b[1]), max(b[2], b[3])));\n"
    "}\n"
    "static inline float4 load_r4(device const elem_t *p) {\n"
    "    rope4_t v = *(device const rope4_t *)p;\n"
    "    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));\n"
    "}\n"
    "static inline void store_r4(device elem_t *p, float4 v) {\n"
    "    *(device rope4_t *)p = rope4_t(elem_t(v[0]), elem_t(v[1]), elem_t(v[2]), elem_t(v[3]));\n"
    "}\n"
    "#endif\n"
    "\n"
    "constant float LOG2E_F = 1.4426950408889634f;\n"
    "\n"
    "static inline float tg_reduce_sum(float v, threadgroup float *sbuf,\n"
    "                                  ushort sg, ushort lid, ushort n_sg) {\n"
    "    v = simd_sum(v);\n"
    "    if (n_sg <= 1u) {\n"
    "        return v;\n"
    "    }\n"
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
    "    if (n_sg <= 1u) {\n"
    "        return v;\n"
    "    }\n"
    "    if (lid == 0u) sbuf[sg] = v;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        float x = (lid < n_sg) ? sbuf[lid] : -INFINITY;\n"
    "        x = simd_max(x);\n"
    "        if (lid == 0u) sbuf[32] = x;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return sbuf[32];\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 1. RMSNorm\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void rmsnorm_1vec(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device const elem_t *w [[buffer(1)]],\n"
    "    device elem_t *y [[buffer(2)]],\n"
    "    constant gpu_norm_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    device const vec_t *xr = (device const vec_t *)(x + ulong(tgid) * p.dim);\n"
    "    device const vec_t *wr = (device const vec_t *)w;\n"
    "    device vec_t *yr = (device vec_t *)(y + ulong(tgid) * p.dim);\n"
    "    float4 a = float4(0.0f), b = float4(0.0f);\n"
    "    float sum_sq = 0.0f;\n"
    "    bool active = tid < p.nvec;\n"
    "    if (active) {\n"
    "        unpack_vec(xr[tid], a, b);\n"
    "        sum_sq = sq_vec_f(a, b);\n"
    "    }\n"
    "    float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, (tg_sz + 31u) >> 5);\n"
    "    float inv = rsqrt(tot / float(p.dim) + p.eps);\n"
    "    if (active) {\n"
    "        float4 wa, wb;\n"
    "        unpack_vec(wr[tid], wa, wb);\n"
    "        yr[tid] = pack_vec(a * inv * wa, b * inv * wb);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rmsnorm_stream(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device const elem_t *w [[buffer(1)]],\n"
    "    device elem_t *y [[buffer(2)]],\n"
    "    constant gpu_norm_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    device const vec_t *xr = (device const vec_t *)(x + ulong(tgid) * p.dim);\n"
    "    device const vec_t *wr = (device const vec_t *)w;\n"
    "    device vec_t *yr = (device vec_t *)(y + ulong(tgid) * p.dim);\n"
    "    float sum_sq = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        unpack_vec(xr[i], a, b);\n"
    "        sum_sq += sq_vec_f(a, b);\n"
    "    }\n"
    "    float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, (tg_sz + 31u) >> 5);\n"
    "    float inv = rsqrt(tot / float(p.dim) + p.eps);\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b, wa, wb;\n"
    "        unpack_vec(xr[i], a, b);\n"
    "        unpack_vec(wr[i], wa, wb);\n"
    "        yr[i] = pack_vec(a * inv * wa, b * inv * wb);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rmsnorm_gen(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device const elem_t *w [[buffer(1)]],\n"
    "    device elem_t *y [[buffer(2)]],\n"
    "    constant gpu_norm_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    device const elem_t *xr = x + ulong(tgid) * p.dim;\n"
    "    device elem_t *yr = y + ulong(tgid) * p.dim;\n"
    "    uint n4 = p.dim >> 2;\n"
    "    float sum_sq = 0.0f;\n"
    "    for (uint i = tid; i < n4; i += tg_sz) {\n"
    "        float4 v = load_p4(xr + (i << 2));\n"
    "        sum_sq += dot(v, v);\n"
    "    }\n"
    "    uint tail = (n4 << 2) + tid;\n"
    "    if (tail < p.dim) {\n"
    "        float v = float(xr[tail]);\n"
    "        sum_sq += v * v;\n"
    "    }\n"
    "    float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, (tg_sz + 31u) >> 5);\n"
    "    float inv = rsqrt(tot / float(p.dim) + p.eps);\n"
    "    for (uint i = tid; i < n4; i += tg_sz) {\n"
    "        uint off = i << 2;\n"
    "        store_p4(yr + off, load_p4(xr + off) * inv * load_p4(w + off));\n"
    "    }\n"
    "    if (tail < p.dim) {\n"
    "        yr[tail] = elem_t(float(xr[tail]) * inv * float(w[tail]));\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 2. Fused Residual + RMSNorm\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void res_rmsnorm_1vec(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device const elem_t *res [[buffer(1)]],\n"
    "    device const elem_t *w [[buffer(2)]],\n"
    "    device elem_t *res_out [[buffer(3)]],\n"
    "    device elem_t *norm_out [[buffer(4)]],\n"
    "    constant gpu_norm_params &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ulong row_off = ulong(tgid) * p.dim;\n"
    "    device const vec_t *xr = (device const vec_t *)(x + row_off);\n"
    "    device const vec_t *rr = (device const vec_t *)(res + row_off);\n"
    "    device const vec_t *wr = (device const vec_t *)w;\n"
    "    device vec_t *ror = (device vec_t *)(res_out + row_off);\n"
    "    device vec_t *nor = (device vec_t *)(norm_out + row_off);\n"
    "    float4 a = float4(0.0f), b = float4(0.0f);\n"
    "    float sum_sq = 0.0f;\n"
    "    bool active = tid < p.nvec;\n"
    "    if (active) {\n"
    "        float4 xa, xb, ra, rb;\n"
    "        unpack_vec(xr[tid], xa, xb);\n"
    "        unpack_vec(rr[tid], ra, rb);\n"
    "        vec_t rv = pack_vec(xa + ra, xb + rb);\n"
    "        ror[tid] = rv;\n"
    "        unpack_vec(rv, a, b);\n"
    "        sum_sq = sq_vec_f(a, b);\n"
    "    }\n"
    "    float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, (tg_sz + 31u) >> 5);\n"
    "    float inv = rsqrt(tot / float(p.dim) + p.eps);\n"
    "    if (active) {\n"
    "        float4 wa, wb;\n"
    "        unpack_vec(wr[tid], wa, wb);\n"
    "        nor[tid] = pack_vec(a * inv * wa, b * inv * wb);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void res_rmsnorm_stream(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device const elem_t *res [[buffer(1)]],\n"
    "    device const elem_t *w [[buffer(2)]],\n"
    "    device elem_t *res_out [[buffer(3)]],\n"
    "    device elem_t *norm_out [[buffer(4)]],\n"
    "    constant gpu_norm_params &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ulong row_off = ulong(tgid) * p.dim;\n"
    "    device const vec_t *xr = (device const vec_t *)(x + row_off);\n"
    "    device const vec_t *rr = (device const vec_t *)(res + row_off);\n"
    "    device const vec_t *wr = (device const vec_t *)w;\n"
    "    device vec_t *ror = (device vec_t *)(res_out + row_off);\n"
    "    device vec_t *nor = (device vec_t *)(norm_out + row_off);\n"
    "    float sum_sq = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 xa, xb, ra, rb, sa, sb;\n"
    "        unpack_vec(xr[i], xa, xb);\n"
    "        unpack_vec(rr[i], ra, rb);\n"
    "        vec_t rv = pack_vec(xa + ra, xb + rb);\n"
    "        ror[i] = rv;\n"
    "        unpack_vec(rv, sa, sb);\n"
    "        sum_sq += sq_vec_f(sa, sb);\n"
    "    }\n"
    "    float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, (tg_sz + 31u) >> 5);\n"
    "    float inv = rsqrt(tot / float(p.dim) + p.eps);\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 sa, sb, wa, wb;\n"
    "        unpack_vec(ror[i], sa, sb);\n"
    "        unpack_vec(wr[i], wa, wb);\n"
    "        nor[i] = pack_vec(sa * inv * wa, sb * inv * wb);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void res_rmsnorm_gen(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device const elem_t *res [[buffer(1)]],\n"
    "    device const elem_t *w [[buffer(2)]],\n"
    "    device elem_t *res_out [[buffer(3)]],\n"
    "    device elem_t *norm_out [[buffer(4)]],\n"
    "    constant gpu_norm_params &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ulong row_off = ulong(tgid) * p.dim;\n"
    "    device const elem_t *xr = x + row_off;\n"
    "    device const elem_t *rr = res + row_off;\n"
    "    device elem_t *ror = res_out + row_off;\n"
    "    device elem_t *nor = norm_out + row_off;\n"
    "    uint n4 = p.dim >> 2;\n"
    "    float sum_sq = 0.0f;\n"
    "    for (uint i = tid; i < n4; i += tg_sz) {\n"
    "        uint off = i << 2;\n"
    "        float4 s = load_p4(xr + off) + load_p4(rr + off);\n"
    "        p4_t qv = p4_t(elem_t(s[0]), elem_t(s[1]), elem_t(s[2]), elem_t(s[3]));\n"
    "        *(device p4_t *)(ror + off) = qv;\n"
    "        float4 q = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));\n"
    "        sum_sq += dot(q, q);\n"
    "    }\n"
    "    uint tail = (n4 << 2) + tid;\n"
    "    if (tail < p.dim) {\n"
    "        elem_t rv = elem_t(float(xr[tail]) + float(rr[tail]));\n"
    "        ror[tail] = rv;\n"
    "        float v = float(rv);\n"
    "        sum_sq += v * v;\n"
    "    }\n"
    "    float tot = tg_reduce_sum(sum_sq, sbuf, sg, lid, (tg_sz + 31u) >> 5);\n"
    "    float inv = rsqrt(tot / float(p.dim) + p.eps);\n"
    "    for (uint i = tid; i < n4; i += tg_sz) {\n"
    "        uint off = i << 2;\n"
    "        store_p4(nor + off, load_p4(ror + off) * inv * load_p4(w + off));\n"
    "    }\n"
    "    if (tail < p.dim) {\n"
    "        nor[tail] = elem_t(float(ror[tail]) * inv * float(w[tail]));\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 3. LayerNorm (centered two-pass variance in strict float32)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void layernorm_1vec(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device const elem_t *w [[buffer(1)]],\n"
    "    device const elem_t *bias [[buffer(2)]],\n"
    "    device elem_t *y [[buffer(3)]],\n"
    "    constant gpu_norm_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    device const vec_t *xr = (device const vec_t *)(x + ulong(tgid) * p.dim);\n"
    "    device const vec_t *wr = (device const vec_t *)w;\n"
    "    device const vec_t *br = (device const vec_t *)bias;\n"
    "    device vec_t *yr = (device vec_t *)(y + ulong(tgid) * p.dim);\n"
    "    float4 a = float4(0.0f), b = float4(0.0f);\n"
    "    float sum = 0.0f;\n"
    "    bool active = tid < p.nvec;\n"
    "    if (active) {\n"
    "        unpack_vec(xr[tid], a, b);\n"
    "        sum = sum_vec_f(a, b);\n"
    "    }\n"
    "    float mean = tg_reduce_sum(sum, sbuf, sg, lid, n_sg) / float(p.dim);\n"
    "    float var_sq = 0.0f;\n"
    "    if (active) {\n"
    "        a -= mean;\n"
    "        b -= mean;\n"
    "        var_sq = sq_vec_f(a, b);\n"
    "    }\n"
    "    float var = tg_reduce_sum(var_sq, sbuf, sg, lid, n_sg) / float(p.dim);\n"
    "    float inv = rsqrt(var + p.eps);\n"
    "    if (active) {\n"
    "        a *= inv;\n"
    "        b *= inv;\n"
    "        if (p.has_w != 0u) {\n"
    "            float4 wa, wb;\n"
    "            unpack_vec(wr[tid], wa, wb);\n"
    "            a *= wa;\n"
    "            b *= wb;\n"
    "        }\n"
    "        if (p.has_b != 0u) {\n"
    "            float4 ba, bb;\n"
    "            unpack_vec(br[tid], ba, bb);\n"
    "            a += ba;\n"
    "            b += bb;\n"
    "        }\n"
    "        yr[tid] = pack_vec(a, b);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void layernorm_stream(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device const elem_t *w [[buffer(1)]],\n"
    "    device const elem_t *bias [[buffer(2)]],\n"
    "    device elem_t *y [[buffer(3)]],\n"
    "    constant gpu_norm_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    device const vec_t *xr = (device const vec_t *)(x + ulong(tgid) * p.dim);\n"
    "    device const vec_t *wr = (device const vec_t *)w;\n"
    "    device const vec_t *br = (device const vec_t *)bias;\n"
    "    device vec_t *yr = (device vec_t *)(y + ulong(tgid) * p.dim);\n"
    "    float sum = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        unpack_vec(xr[i], a, b);\n"
    "        sum += sum_vec_f(a, b);\n"
    "    }\n"
    "    float mean = tg_reduce_sum(sum, sbuf, sg, lid, n_sg) / float(p.dim);\n"
    "    float var_sq = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        unpack_vec(xr[i], a, b);\n"
    "        a -= mean;\n"
    "        b -= mean;\n"
    "        var_sq += sq_vec_f(a, b);\n"
    "    }\n"
    "    float var = tg_reduce_sum(var_sq, sbuf, sg, lid, n_sg) / float(p.dim);\n"
    "    float inv = rsqrt(var + p.eps);\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        unpack_vec(xr[i], a, b);\n"
    "        a = (a - mean) * inv;\n"
    "        b = (b - mean) * inv;\n"
    "        if (p.has_w != 0u) {\n"
    "            float4 wa, wb;\n"
    "            unpack_vec(wr[i], wa, wb);\n"
    "            a *= wa;\n"
    "            b *= wb;\n"
    "        }\n"
    "        if (p.has_b != 0u) {\n"
    "            float4 ba, bb;\n"
    "            unpack_vec(br[i], ba, bb);\n"
    "            a += ba;\n"
    "            b += bb;\n"
    "        }\n"
    "        yr[i] = pack_vec(a, b);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void layernorm_gen(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device const elem_t *w [[buffer(1)]],\n"
    "    device const elem_t *bias [[buffer(2)]],\n"
    "    device elem_t *y [[buffer(3)]],\n"
    "    constant gpu_norm_params &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    device const elem_t *xr = x + ulong(tgid) * p.dim;\n"
    "    device elem_t *yr = y + ulong(tgid) * p.dim;\n"
    "    uint n4 = p.dim >> 2;\n"
    "    uint tail = (n4 << 2) + tid;\n"
    "    float sum = 0.0f;\n"
    "    for (uint i = tid; i < n4; i += tg_sz) {\n"
    "        float4 v = load_p4(xr + (i << 2));\n"
    "        sum += (v[0] + v[1]) + (v[2] + v[3]);\n"
    "    }\n"
    "    if (tail < p.dim) sum += float(xr[tail]);\n"
    "    float mean = tg_reduce_sum(sum, sbuf, sg, lid, n_sg) / float(p.dim);\n"
    "    float var_sq = 0.0f;\n"
    "    for (uint i = tid; i < n4; i += tg_sz) {\n"
    "        float4 d = load_p4(xr + (i << 2)) - mean;\n"
    "        var_sq += dot(d, d);\n"
    "    }\n"
    "    if (tail < p.dim) {\n"
    "        float d = float(xr[tail]) - mean;\n"
    "        var_sq += d * d;\n"
    "    }\n"
    "    float var = tg_reduce_sum(var_sq, sbuf, sg, lid, n_sg) / float(p.dim);\n"
    "    float inv = rsqrt(var + p.eps);\n"
    "    for (uint i = tid; i < n4; i += tg_sz) {\n"
    "        uint off = i << 2;\n"
    "        float4 v = (load_p4(xr + off) - mean) * inv;\n"
    "        if (p.has_w != 0u) v *= load_p4(w + off);\n"
    "        if (p.has_b != 0u) v += load_p4(bias + off);\n"
    "        store_p4(yr + off, v);\n"
    "    }\n"
    "    if (tail < p.dim) {\n"
    "        float v = (float(xr[tail]) - mean) * inv;\n"
    "        if (p.has_w != 0u) v *= float(w[tail]);\n"
    "        if (p.has_b != 0u) v += float(bias[tail]);\n"
    "        yr[tail] = elem_t(v);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 4. Row-wise Softmax (register-cached 1vec + online 2-pass streaming)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void softmax_1vec(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device elem_t *y [[buffer(1)]],\n"
    "    constant gpu_norm_params &p [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sbuf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    device const vec_t *xr = (device const vec_t *)(x + ulong(tgid) * p.dim);\n"
    "    device vec_t *yr = (device vec_t *)(y + ulong(tgid) * p.dim);\n"
    "    float4 a = float4(0.0f), b = float4(0.0f);\n"
    "    float lm = -INFINITY;\n"
    "    bool active = tid < p.nvec;\n"
    "    if (active) {\n"
    "        unpack_vec(xr[tid], a, b);\n"
    "        lm = max_vec_f(a, b);\n"
    "    }\n"
    "    float gm = tg_reduce_max(lm, sbuf, sg, lid, n_sg);\n"
    "    float ld = 0.0f;\n"
    "    if (active) {\n"
    "        a = exp2((a - gm) * LOG2E_F);\n"
    "        b = exp2((b - gm) * LOG2E_F);\n"
    "        ld = sum_vec_f(a, b);\n"
    "    }\n"
    "    float gd = tg_reduce_sum(ld, sbuf, sg, lid, n_sg);\n"
    "    float inv_d = 1.0f / gd;\n"
    "    if (active) {\n"
    "        yr[tid] = pack_vec(a * inv_d, b * inv_d);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void softmax_online(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device elem_t *y [[buffer(1)]],\n"
    "    constant gpu_norm_params &p [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sm_buf[33];\n"
    "    threadgroup float sd_buf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    device const vec_t *xr = (device const vec_t *)(x + ulong(tgid) * p.dim);\n"
    "    device vec_t *yr = (device vec_t *)(y + ulong(tgid) * p.dim);\n"
    "    float m = -INFINITY;\n"
    "    float d = 0.0f;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        unpack_vec(xr[i], a, b);\n"
    "        float lm = max_vec_f(a, b);\n"
    "        float nm = max(m, lm);\n"
    "        float4 ea = exp2((a - nm) * LOG2E_F);\n"
    "        float4 eb = exp2((b - nm) * LOG2E_F);\n"
    "        float scale = (d > 0.0f) ? exp2((m - nm) * LOG2E_F) : 0.0f;\n"
    "        d = d * scale + sum_vec_f(ea, eb);\n"
    "        m = nm;\n"
    "    }\n"
    "    float sm = simd_max(m);\n"
    "    float sd = simd_sum((d > 0.0f) ? d * exp2((m - sm) * LOG2E_F) : 0.0f);\n"
    "    float gm, inv_d;\n"
    "    if (n_sg <= 1u) {\n"
    "        gm = simd_broadcast_first(sm);\n"
    "        inv_d = 1.0f / simd_broadcast_first(sd);\n"
    "    } else {\n"
    "        if (lid == 0u) {\n"
    "            sm_buf[sg] = sm;\n"
    "            sd_buf[sg] = sd;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float lm = (lid < n_sg) ? sm_buf[lid] : -INFINITY;\n"
    "            float ld = (lid < n_sg) ? sd_buf[lid] : 0.0f;\n"
    "            float rgm = simd_max(lm);\n"
    "            float rgd = simd_sum((ld > 0.0f) ? ld * exp2((lm - rgm) * LOG2E_F) : 0.0f);\n"
    "            if (lid == 0u) {\n"
    "                sm_buf[32] = rgm;\n"
    "                sd_buf[32] = 1.0f / rgd;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        gm = sm_buf[32];\n"
    "        inv_d = sd_buf[32];\n"
    "    }\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        unpack_vec(xr[i], a, b);\n"
    "        a = exp2((a - gm) * LOG2E_F) * inv_d;\n"
    "        b = exp2((b - gm) * LOG2E_F) * inv_d;\n"
    "        yr[i] = pack_vec(a, b);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void softmax_gen(\n"
    "    device const elem_t *x [[buffer(0)]],\n"
    "    device elem_t *y [[buffer(1)]],\n"
    "    constant gpu_norm_params &p [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.rows) return;\n"
    "    threadgroup float sm_buf[33];\n"
    "    threadgroup float sd_buf[33];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    device const elem_t *xr = x + ulong(tgid) * p.dim;\n"
    "    device elem_t *yr = y + ulong(tgid) * p.dim;\n"
    "    uint n4 = p.dim >> 2;\n"
    "    uint tail = (n4 << 2) + tid;\n"
    "    float m = -INFINITY;\n"
    "    float d = 0.0f;\n"
    "    for (uint i = tid; i < n4; i += tg_sz) {\n"
    "        float4 v = load_p4(xr + (i << 2));\n"
    "        float lm = max(max(v[0], v[1]), max(v[2], v[3]));\n"
    "        float nm = max(m, lm);\n"
    "        float4 e = exp2((v - nm) * LOG2E_F);\n"
    "        float scale = (d > 0.0f) ? exp2((m - nm) * LOG2E_F) : 0.0f;\n"
    "        d = d * scale + ((e[0] + e[1]) + (e[2] + e[3]));\n"
    "        m = nm;\n"
    "    }\n"
    "    if (tail < p.dim) {\n"
    "        float v = float(xr[tail]);\n"
    "        float nm = max(m, v);\n"
    "        float scale = (d > 0.0f) ? exp2((m - nm) * LOG2E_F) : 0.0f;\n"
    "        d = d * scale + exp2((v - nm) * LOG2E_F);\n"
    "        m = nm;\n"
    "    }\n"
    "    float sm = simd_max(m);\n"
    "    float sd = simd_sum((d > 0.0f) ? d * exp2((m - sm) * LOG2E_F) : 0.0f);\n"
    "    float gm, inv_d;\n"
    "    if (n_sg <= 1u) {\n"
    "        gm = simd_broadcast_first(sm);\n"
    "        inv_d = 1.0f / simd_broadcast_first(sd);\n"
    "    } else {\n"
    "        if (lid == 0u) {\n"
    "            sm_buf[sg] = sm;\n"
    "            sd_buf[sg] = sd;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float lm = (lid < n_sg) ? sm_buf[lid] : -INFINITY;\n"
    "            float ld = (lid < n_sg) ? sd_buf[lid] : 0.0f;\n"
    "            float rgm = simd_max(lm);\n"
    "            float rgd = simd_sum((ld > 0.0f) ? ld * exp2((lm - rgm) * LOG2E_F) : 0.0f);\n"
    "            if (lid == 0u) {\n"
    "                sm_buf[32] = rgm;\n"
    "                sd_buf[32] = 1.0f / rgd;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        gm = sm_buf[32];\n"
    "        inv_d = sd_buf[32];\n"
    "    }\n"
    "    for (uint i = tid; i < n4; i += tg_sz) {\n"
    "        uint off = i << 2;\n"
    "        store_p4(yr + off, exp2((load_p4(xr + off) - gm) * LOG2E_F) * inv_d);\n"
    "    }\n"
    "    if (tail < p.dim) {\n"
    "        yr[tail] = elem_t(exp2((float(xr[tail]) - gm) * LOG2E_F) * inv_d);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 5 & 6. RoPE and Fused Q+K RoPE\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void rope_half_vec4(\n"
    "    device const elem_t *q_in [[buffer(0)]],\n"
    "    device const elem_t *k_in [[buffer(1)]],\n"
    "    device elem_t *q_out [[buffer(2)]],\n"
    "    device elem_t *k_out [[buffer(3)]],\n"
    "    device const float *cos_tbl [[buffer(4)]],\n"
    "    device const float *sin_tbl [[buffer(5)]],\n"
    "    constant gpu_rope_params &p [[buffer(6)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint vec4_pairs = p.half_d >> 2;\n"
    "    ulong total_work = p.total_rows * ulong(vec4_pairs);\n"
    "    if (ulong(gid) >= total_work) return;\n"
    "    ulong row = ulong(gid) / ulong(vec4_pairs);\n"
    "    uint p4 = uint(ulong(gid) - row * ulong(vec4_pairs));\n"
    "    uint j = p4 << 2;\n"
    "    bool is_q = row < p.q_rows;\n"
    "    ulong local = is_q ? row : (row - p.q_rows);\n"
    "    uint s = uint(local % ulong(p.seq_len));\n"
    "    ulong elem_off = local * ulong(p.head_dim) + ulong(j);\n"
    "    device const elem_t *src = (is_q ? q_in : k_in) + elem_off;\n"
    "    device elem_t *dst = (is_q ? q_out : k_out) + elem_off;\n"
    "    float4 x0 = load_r4(src);\n"
    "    float4 x1 = load_r4(src + p.half_d);\n"
    "    float4 cv, sv;\n"
    "    ulong pos = ulong(p.pos_offset) + ulong(s);\n"
    "    if (p.has_tables != 0u) {\n"
    "        ulong toff = pos * ulong(p.half_d) + ulong(j);\n"
    "        cv = *(device const float4 *)(cos_tbl + toff);\n"
    "        sv = *(device const float4 *)(sin_tbl + toff);\n"
    "    } else {\n"
    "        float pf = float(pos);\n"
    "        float inv_d = -2.0f / float(p.head_dim);\n"
    "        float4 jf = float4(float(j), float(j + 1u), float(j + 2u), float(j + 3u));\n"
    "        float4 ang = pf * pow(float4(p.theta_base), jf * inv_d);\n"
    "        sv = sincos(ang, cv);\n"
    "    }\n"
    "    store_r4(dst, x0 * cv - x1 * sv);\n"
    "    store_r4(dst + p.half_d, x1 * cv + x0 * sv);\n"
    "}\n"
    "\n"
    "kernel void rope_gen(\n"
    "    device const elem_t *q_in [[buffer(0)]],\n"
    "    device const elem_t *k_in [[buffer(1)]],\n"
    "    device elem_t *q_out [[buffer(2)]],\n"
    "    device elem_t *k_out [[buffer(3)]],\n"
    "    device const float *cos_tbl [[buffer(4)]],\n"
    "    device const float *sin_tbl [[buffer(5)]],\n"
    "    constant gpu_rope_params &p [[buffer(6)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    ulong total_work = p.total_rows * ulong(p.half_d);\n"
    "    if (ulong(gid) >= total_work) return;\n"
    "    ulong row = ulong(gid) / ulong(p.half_d);\n"
    "    uint j = uint(ulong(gid) - row * ulong(p.half_d));\n"
    "    bool is_q = row < p.q_rows;\n"
    "    ulong local = is_q ? row : (row - p.q_rows);\n"
    "    uint s = uint(local % ulong(p.seq_len));\n"
    "    ulong row_off = local * ulong(p.head_dim);\n"
    "    device const elem_t *src = (is_q ? q_in : k_in) + row_off;\n"
    "    device elem_t *dst = (is_q ? q_out : k_out) + row_off;\n"
    "    uint i0 = (p.interleaved != 0u) ? (j << 1) : j;\n"
    "    uint i1 = (p.interleaved != 0u) ? ((j << 1) + 1u) : (j + p.half_d);\n"
    "    float x0 = float(src[i0]);\n"
    "    float x1 = float(src[i1]);\n"
    "    float cv, sv;\n"
    "    ulong pos = ulong(p.pos_offset) + ulong(s);\n"
    "    if (p.has_tables != 0u) {\n"
    "        ulong toff = pos * ulong(p.half_d) + ulong(j);\n"
    "        cv = cos_tbl[toff];\n"
    "        sv = sin_tbl[toff];\n"
    "    } else {\n"
    "        float ang = float(pos) * pow(p.theta_base, -2.0f * float(j) / float(p.head_dim));\n"
    "        sv = sincos(ang, cv);\n"
    "    }\n"
    "    dst[i0] = elem_t(x0 * cv - x1 * sv);\n"
    "    dst[i1] = elem_t(x1 * cv + x0 * sv);\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 7. Fused SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void swiglu_vec(\n"
    "    device const elem_t *gate [[buffer(0)]],\n"
    "    device const elem_t *up [[buffer(1)]],\n"
    "    device elem_t *out [[buffer(2)]],\n"
    "    constant gpu_swiglu_params &p [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    ulong idx = ulong(gid);\n"
    "    if (idx < p.full_vecs) {\n"
    "        float4 g0, g1, u0, u1;\n"
    "        unpack_vec(((device const vec_t *)gate)[idx], g0, g1);\n"
    "        unpack_vec(((device const vec_t *)up)[idx], u0, u1);\n"
    "        float4 y0 = (g0 / (1.0f + exp2(-g0 * LOG2E_F))) * u0;\n"
    "        float4 y1 = (g1 / (1.0f + exp2(-g1 * LOG2E_F))) * u1;\n"
    "        ((device vec_t *)out)[idx] = pack_vec(y0, y1);\n"
    "    } else if (idx == p.full_vecs) {\n"
    "        for (ulong i = p.full_vecs * ulong(VLEN); i < p.count; i++) {\n"
    "            float g = float(gate[i]);\n"
    "            float u = float(up[i]);\n"
    "            out[i] = elem_t((g / (1.0f + exp2(-g * LOG2E_F))) * u);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void swiglu_gen(\n"
    "    device const elem_t *gate [[buffer(0)]],\n"
    "    device const elem_t *up [[buffer(1)]],\n"
    "    device elem_t *out [[buffer(2)]],\n"
    "    constant gpu_swiglu_params &p [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    ulong i = ulong(gid);\n"
    "    if (i >= p.count) return;\n"
    "    float g = float(gate[i]);\n"
    "    float u = float(up[i]);\n"
    "    out[i] = elem_t((g / (1.0f + exp2(-g * LOG2E_F))) * u);\n"
    "}\n";

static int valid_dtype(bm_mlops_dtype dtype)
{
    return dtype == BM_MLOPS_F32 || dtype == BM_MLOPS_F16 ||
           dtype == BM_MLOPS_BF16;
}

static int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0u && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int check_mtl_buf(void *buf_ptr, size_t offset, uint64_t need_bytes,
                         size_t align)
{
    if (buf_ptr == NULL) {
        return 0;
    }
    if ((offset % align) != 0u) {
        return 0;
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
    NSUInteger len = buf.length;
    if (offset > (size_t)len) {
        return 0;
    }
    if (need_bytes > (uint64_t)(len - offset)) {
        return 0;
    }
    return 1;
}

static int ranges_overlap(void *a, size_t a_off, void *b, size_t b_off,
                          uint64_t bytes)
{
    if (a != b) {
        return 0;
    }
    uint64_t a0 = (uint64_t)a_off;
    uint64_t b0 = (uint64_t)b_off;
    if (a0 < b0) {
        return bytes > (b0 - a0);
    }
    return bytes > (a0 - b0);
}

static uint32_t choose_tg_1vec(uint32_t nvec)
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

static uint32_t choose_tg_stream(uint32_t work_items, uint32_t max_tg)
{
    uint32_t tg = 32u;
    while (tg < work_items && tg < max_tg) {
        tg <<= 1;
    }
    return tg;
}

static bm_status ensure_pipelines(bm_gpu_mlops *engine, bm_mlops_dtype dtype)
{
    if (!valid_dtype(dtype)) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&engine->lock);
    mlops_pipeline_set *set = &engine->sets[(int)dtype];
    if (set->built) {
        pthread_mutex_unlock(&engine->lock);
        return BM_OK;
    }
    bm_status status = BM_OK;
    @autoreleasepool {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        if (dtype == BM_MLOPS_BF16) {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
        opts.preprocessorMacros = @{
            @"MLOPS_DTYPE" : @((int)dtype),
        };
        NSString *src = [NSString
            stringWithFormat:@"// baremetal mlops dtype=%d\n%s", (int)dtype,
                             mlops_metal_body];
        NSError *error = nil;
        id<MTLLibrary> lib = [engine->device newLibraryWithSource:src
                                                          options:opts
                                                            error:&error];
        if (lib == nil) {
            status = BM_ERR_METAL;
        } else {
            struct {
                NSString *name;
                id<MTLComputePipelineState> __strong *slot;
            } targets[16] = {
                {@"rmsnorm_1vec", &set->rmsnorm_1vec},
                {@"rmsnorm_stream", &set->rmsnorm_stream},
                {@"rmsnorm_gen", &set->rmsnorm_gen},
                {@"res_rmsnorm_1vec", &set->res_rmsnorm_1vec},
                {@"res_rmsnorm_stream", &set->res_rmsnorm_stream},
                {@"res_rmsnorm_gen", &set->res_rmsnorm_gen},
                {@"layernorm_1vec", &set->layernorm_1vec},
                {@"layernorm_stream", &set->layernorm_stream},
                {@"layernorm_gen", &set->layernorm_gen},
                {@"softmax_1vec", &set->softmax_1vec},
                {@"softmax_online", &set->softmax_online},
                {@"softmax_gen", &set->softmax_gen},
                {@"rope_half_vec4", &set->rope_half_vec4},
                {@"rope_gen", &set->rope_gen},
                {@"swiglu_vec", &set->swiglu_vec},
                {@"swiglu_gen", &set->swiglu_gen},
            };
            for (int i = 0; i < 16; i++) {
                id<MTLFunction> fn = [lib newFunctionWithName:targets[i].name];
                if (fn == nil) {
                    status = BM_ERR_METAL;
                    break;
                }
                id<MTLComputePipelineState> pso = [engine->device
                    newComputePipelineStateWithFunction:fn
                                                  error:&error];
                if (pso == nil) {
                    status = BM_ERR_METAL;
                    break;
                }
                *(targets[i].slot) = pso;
            }
            if (status == BM_OK) {
                set->built = 1;
            }
        }
    }
    pthread_mutex_unlock(&engine->lock);
    return status;
}

bm_status bm_gpu_mlops_create(void *device_ptr, void *queue_ptr,
                              bm_gpu_mlops **out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue_ptr;
    if (dev == nil && q != nil) {
        dev = q.device;
    }
    if (dev == nil) {
        dev = MTLCreateSystemDefaultDevice();
    }
    if (dev == nil) {
        return BM_ERR_METAL;
    }
    if (q != nil && q.device != dev) {
        return BM_ERR_ARG;
    }
    if (q == nil) {
        q = [dev newCommandQueue];
        if (q == nil) {
            return BM_ERR_METAL;
        }
    }
    id<MTLBuffer> dummy =
        [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
    if (dummy == nil) {
        return BM_ERR_METAL;
    }
    bm_gpu_mlops *eng = calloc(1, sizeof *eng);
    if (eng == NULL) {
        return BM_ERR_MEMORY;
    }
    eng->device = dev;
    eng->queue = q;
    eng->dummy_buf = dummy;
    pthread_mutex_init(&eng->lock, NULL);
    *out = eng;
    return BM_OK;
}

void bm_gpu_mlops_free(bm_gpu_mlops *engine)
{
    if (engine == NULL) {
        return;
    }
    for (int d = 0; d < 3; d++) {
        mlops_pipeline_set *s = &engine->sets[d];
        s->rmsnorm_1vec = nil;
        s->rmsnorm_stream = nil;
        s->rmsnorm_gen = nil;
        s->res_rmsnorm_1vec = nil;
        s->res_rmsnorm_stream = nil;
        s->res_rmsnorm_gen = nil;
        s->layernorm_1vec = nil;
        s->layernorm_stream = nil;
        s->layernorm_gen = nil;
        s->softmax_1vec = nil;
        s->softmax_online = nil;
        s->softmax_gen = nil;
        s->rope_half_vec4 = nil;
        s->rope_gen = nil;
        s->swiglu_vec = nil;
        s->swiglu_gen = nil;
    }
    engine->dummy_buf = nil;
    engine->queue = nil;
    engine->device = nil;
    pthread_mutex_destroy(&engine->lock);
    free(engine);
}

bm_status bm_gpu_mlops_prepare(bm_gpu_mlops *engine, bm_mlops_dtype dtype)
{
    if (engine == NULL || !valid_dtype(dtype)) {
        return BM_ERR_ARG;
    }
    return ensure_pipelines(engine, dtype);
}

static bm_status commit_and_wait(id<MTLCommandBuffer> cb, double *gpu_ns_out)
{
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return BM_ERR_GPU;
    }
    if (gpu_ns_out != NULL) {
        CFTimeInterval s = cb.GPUStartTime;
        CFTimeInterval e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. RMSNorm
// ---------------------------------------------------------------------------

bm_status bm_gpu_rmsnorm_encode(bm_gpu_mlops *engine, void *command_buffer,
                                void *x, size_t x_offset, void *weight,
                                size_t weight_offset, void *out,
                                size_t out_offset, uint32_t rows, uint32_t dim,
                                float eps, bm_mlops_dtype dtype)
{
    if (engine == NULL || command_buffer == NULL || rows == 0u || dim == 0u ||
        !isfinite(eps) || eps < 0.0f || !valid_dtype(dtype)) {
        return BM_ERR_ARG;
    }
    size_t eb = bm_mlops_dtype_bytes(dtype);
    uint64_t elems = 0u, mat_bytes = 0u, w_bytes = 0u;
    if (mul_u64_ovf(rows, dim, &elems) || mul_u64_ovf(elems, eb, &mat_bytes) ||
        mul_u64_ovf(dim, eb, &w_bytes)) {
        return BM_ERR_ARG;
    }
    if (!check_mtl_buf(x, x_offset, mat_bytes, eb) ||
        !check_mtl_buf(weight, weight_offset, w_bytes, eb) ||
        !check_mtl_buf(out, out_offset, mat_bytes, eb)) {
        return BM_ERR_ARG;
    }
    bm_status status = ensure_pipelines(engine, dtype);
    if (status != BM_OK) {
        return status;
    }
    const uint32_t vlen = dtype == BM_MLOPS_F32 ? 4u : 8u;
    const int aligned = ((dim & (vlen - 1u)) == 0u) &&
                        (((x_offset | weight_offset | out_offset) & 15u) == 0u);
    const uint32_t nvec = aligned ? (dim / vlen) : 0u;
    const mlops_pipeline_set *set = &engine->sets[(int)dtype];

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputePipelineState> pso;
        uint32_t tg;
        if (aligned && nvec <= 1024u) {
            pso = set->rmsnorm_1vec;
            tg = choose_tg_1vec(nvec);
        } else if (aligned) {
            pso = set->rmsnorm_stream;
            tg = choose_tg_stream(nvec, 512u);
        } else {
            pso = set->rmsnorm_gen;
            tg = choose_tg_stream((dim + 3u) >> 2, 512u);
        }
        gpu_norm_params prm = {rows, dim, nvec, eps, 1u, 0u};
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:x_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)weight
                offset:weight_offset
               atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:out_offset atIndex:2];
        [enc setBytes:&prm length:sizeof prm atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_gpu_rmsnorm_run(bm_gpu_mlops *engine, void *x, size_t x_offset,
                             void *weight, size_t weight_offset, void *out,
                             size_t out_offset, uint32_t rows, uint32_t dim,
                             float eps, bm_mlops_dtype dtype,
                             double *gpu_ns_out)
{
    if (engine == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status st = bm_gpu_rmsnorm_encode(
            engine, (__bridge void *)cb, x, x_offset, weight, weight_offset,
            out, out_offset, rows, dim, eps, dtype);
        if (st != BM_OK) {
            return st;
        }
        return commit_and_wait(cb, gpu_ns_out);
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Residual + RMSNorm
// ---------------------------------------------------------------------------

bm_status bm_gpu_res_rmsnorm_encode(bm_gpu_mlops *engine, void *command_buffer,
                                    void *x, size_t x_offset, void *residual,
                                    size_t residual_offset, void *weight,
                                    size_t weight_offset, void *res_out,
                                    size_t res_out_offset, void *norm_out,
                                    size_t norm_out_offset, uint32_t rows,
                                    uint32_t dim, float eps,
                                    bm_mlops_dtype dtype)
{
    if (engine == NULL || command_buffer == NULL || rows == 0u || dim == 0u ||
        !isfinite(eps) || eps < 0.0f || !valid_dtype(dtype)) {
        return BM_ERR_ARG;
    }
    size_t eb = bm_mlops_dtype_bytes(dtype);
    uint64_t elems = 0u, mat_bytes = 0u, w_bytes = 0u;
    if (mul_u64_ovf(rows, dim, &elems) || mul_u64_ovf(elems, eb, &mat_bytes) ||
        mul_u64_ovf(dim, eb, &w_bytes)) {
        return BM_ERR_ARG;
    }
    if (!check_mtl_buf(x, x_offset, mat_bytes, eb) ||
        !check_mtl_buf(residual, residual_offset, mat_bytes, eb) ||
        !check_mtl_buf(weight, weight_offset, w_bytes, eb) ||
        !check_mtl_buf(res_out, res_out_offset, mat_bytes, eb) ||
        !check_mtl_buf(norm_out, norm_out_offset, mat_bytes, eb)) {
        return BM_ERR_ARG;
    }
    if (ranges_overlap(res_out, res_out_offset, norm_out, norm_out_offset,
                       mat_bytes)) {
        return BM_ERR_ARG;
    }
    bm_status status = ensure_pipelines(engine, dtype);
    if (status != BM_OK) {
        return status;
    }
    const uint32_t vlen = dtype == BM_MLOPS_F32 ? 4u : 8u;
    const size_t all_off = x_offset | residual_offset | weight_offset |
                           res_out_offset | norm_out_offset;
    const int aligned = ((dim & (vlen - 1u)) == 0u) && ((all_off & 15u) == 0u);
    const uint32_t nvec = aligned ? (dim / vlen) : 0u;
    const mlops_pipeline_set *set = &engine->sets[(int)dtype];

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputePipelineState> pso;
        uint32_t tg;
        if (aligned && nvec <= 1024u) {
            pso = set->res_rmsnorm_1vec;
            tg = choose_tg_1vec(nvec);
        } else if (aligned) {
            pso = set->res_rmsnorm_stream;
            tg = choose_tg_stream(nvec, 512u);
        } else {
            pso = set->res_rmsnorm_gen;
            tg = choose_tg_stream((dim + 3u) >> 2, 512u);
        }
        gpu_norm_params prm = {rows, dim, nvec, eps, 1u, 0u};
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:x_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)residual
                offset:residual_offset
               atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)weight
                offset:weight_offset
               atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)res_out
                offset:res_out_offset
               atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)norm_out
                offset:norm_out_offset
               atIndex:4];
        [enc setBytes:&prm length:sizeof prm atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_gpu_res_rmsnorm_run(bm_gpu_mlops *engine, void *x, size_t x_offset,
                                 void *residual, size_t residual_offset,
                                 void *weight, size_t weight_offset,
                                 void *res_out, size_t res_out_offset,
                                 void *norm_out, size_t norm_out_offset,
                                 uint32_t rows, uint32_t dim, float eps,
                                 bm_mlops_dtype dtype, double *gpu_ns_out)
{
    if (engine == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status st = bm_gpu_res_rmsnorm_encode(
            engine, (__bridge void *)cb, x, x_offset, residual, residual_offset,
            weight, weight_offset, res_out, res_out_offset, norm_out,
            norm_out_offset, rows, dim, eps, dtype);
        if (st != BM_OK) {
            return st;
        }
        return commit_and_wait(cb, gpu_ns_out);
    }
}

// ---------------------------------------------------------------------------
// 3. LayerNorm
// ---------------------------------------------------------------------------

bm_status bm_gpu_layernorm_encode(bm_gpu_mlops *engine, void *command_buffer,
                                  void *x, size_t x_offset, void *weight,
                                  size_t weight_offset, void *bias,
                                  size_t bias_offset, void *out,
                                  size_t out_offset, uint32_t rows,
                                  uint32_t dim, float eps, bm_mlops_dtype dtype)
{
    if (engine == NULL || command_buffer == NULL || rows == 0u || dim == 0u ||
        !isfinite(eps) || eps < 0.0f || !valid_dtype(dtype)) {
        return BM_ERR_ARG;
    }
    size_t eb = bm_mlops_dtype_bytes(dtype);
    uint64_t elems = 0u, mat_bytes = 0u, vec_bytes = 0u;
    if (mul_u64_ovf(rows, dim, &elems) || mul_u64_ovf(elems, eb, &mat_bytes) ||
        mul_u64_ovf(dim, eb, &vec_bytes)) {
        return BM_ERR_ARG;
    }
    if (!check_mtl_buf(x, x_offset, mat_bytes, eb) ||
        !check_mtl_buf(out, out_offset, mat_bytes, eb)) {
        return BM_ERR_ARG;
    }
    if (weight != NULL && !check_mtl_buf(weight, weight_offset, vec_bytes, eb)) {
        return BM_ERR_ARG;
    }
    if (bias != NULL && !check_mtl_buf(bias, bias_offset, vec_bytes, eb)) {
        return BM_ERR_ARG;
    }
    bm_status status = ensure_pipelines(engine, dtype);
    if (status != BM_OK) {
        return status;
    }
    const uint32_t vlen = dtype == BM_MLOPS_F32 ? 4u : 8u;
    size_t all_off = x_offset | out_offset;
    if (weight != NULL) {
        all_off |= weight_offset;
    }
    if (bias != NULL) {
        all_off |= bias_offset;
    }
    const int aligned = ((dim & (vlen - 1u)) == 0u) && ((all_off & 15u) == 0u);
    const uint32_t nvec = aligned ? (dim / vlen) : 0u;
    const mlops_pipeline_set *set = &engine->sets[(int)dtype];

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputePipelineState> pso;
        uint32_t tg;
        if (aligned && nvec <= 1024u) {
            pso = set->layernorm_1vec;
            tg = choose_tg_1vec(nvec);
        } else if (aligned) {
            pso = set->layernorm_stream;
            tg = choose_tg_stream(nvec, 512u);
        } else {
            pso = set->layernorm_gen;
            tg = choose_tg_stream((dim + 3u) >> 2, 512u);
        }
        gpu_norm_params prm = {rows, dim, nvec, eps, weight != NULL ? 1u : 0u,
                               bias != NULL ? 1u : 0u};
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:x_offset atIndex:0];
        [enc setBuffer:weight != NULL ? (__bridge id<MTLBuffer>)weight
                                      : engine->dummy_buf
                offset:weight != NULL ? weight_offset : 0u
               atIndex:1];
        [enc setBuffer:bias != NULL ? (__bridge id<MTLBuffer>)bias
                                    : engine->dummy_buf
                offset:bias != NULL ? bias_offset : 0u
               atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:out_offset atIndex:3];
        [enc setBytes:&prm length:sizeof prm atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_gpu_layernorm_run(bm_gpu_mlops *engine, void *x, size_t x_offset,
                               void *weight, size_t weight_offset, void *bias,
                               size_t bias_offset, void *out, size_t out_offset,
                               uint32_t rows, uint32_t dim, float eps,
                               bm_mlops_dtype dtype, double *gpu_ns_out)
{
    if (engine == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status st = bm_gpu_layernorm_encode(
            engine, (__bridge void *)cb, x, x_offset, weight, weight_offset,
            bias, bias_offset, out, out_offset, rows, dim, eps, dtype);
        if (st != BM_OK) {
            return st;
        }
        return commit_and_wait(cb, gpu_ns_out);
    }
}

// ---------------------------------------------------------------------------
// 4. Softmax
// ---------------------------------------------------------------------------

bm_status bm_gpu_softmax_encode(bm_gpu_mlops *engine, void *command_buffer,
                                void *x, size_t x_offset, void *out,
                                size_t out_offset, uint32_t rows, uint32_t dim,
                                bm_mlops_dtype dtype)
{
    if (engine == NULL || command_buffer == NULL || rows == 0u || dim == 0u ||
        !valid_dtype(dtype)) {
        return BM_ERR_ARG;
    }
    size_t eb = bm_mlops_dtype_bytes(dtype);
    uint64_t elems = 0u, mat_bytes = 0u;
    if (mul_u64_ovf(rows, dim, &elems) || mul_u64_ovf(elems, eb, &mat_bytes)) {
        return BM_ERR_ARG;
    }
    if (!check_mtl_buf(x, x_offset, mat_bytes, eb) ||
        !check_mtl_buf(out, out_offset, mat_bytes, eb)) {
        return BM_ERR_ARG;
    }
    bm_status status = ensure_pipelines(engine, dtype);
    if (status != BM_OK) {
        return status;
    }
    const uint32_t vlen = dtype == BM_MLOPS_F32 ? 4u : 8u;
    const int aligned =
        ((dim & (vlen - 1u)) == 0u) && (((x_offset | out_offset) & 15u) == 0u);
    const uint32_t nvec = aligned ? (dim / vlen) : 0u;
    const mlops_pipeline_set *set = &engine->sets[(int)dtype];

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputePipelineState> pso;
        uint32_t tg;
        if (aligned && nvec <= 1024u) {
            pso = set->softmax_1vec;
            tg = choose_tg_1vec(nvec);
        } else if (aligned) {
            pso = set->softmax_online;
            tg = choose_tg_stream(nvec, 1024u);
        } else {
            pso = set->softmax_gen;
            tg = choose_tg_stream((dim + 3u) >> 2, 1024u);
        }
        gpu_norm_params prm = {rows, dim, nvec, 0.0f, 0u, 0u};
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:x_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:out_offset atIndex:1];
        [enc setBytes:&prm length:sizeof prm atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_gpu_softmax_run(bm_gpu_mlops *engine, void *x, size_t x_offset,
                             void *out, size_t out_offset, uint32_t rows,
                             uint32_t dim, bm_mlops_dtype dtype,
                             double *gpu_ns_out)
{
    if (engine == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status st =
            bm_gpu_softmax_encode(engine, (__bridge void *)cb, x, x_offset, out,
                                  out_offset, rows, dim, dtype);
        if (st != BM_OK) {
            return st;
        }
        return commit_and_wait(cb, gpu_ns_out);
    }
}

// ---------------------------------------------------------------------------
// 5 & 6. RoPE and Fused Q+K RoPE
// ---------------------------------------------------------------------------

static bm_status gpu_rope_encode_common(
    bm_gpu_mlops *engine, void *command_buffer, void *q_in, size_t q_in_offset,
    void *k_in, size_t k_in_offset, void *q_out, size_t q_out_offset,
    void *k_out, size_t k_out_offset, void *cos_table, size_t cos_offset,
    void *sin_table, size_t sin_offset, uint32_t batch, uint32_t heads_q,
    uint32_t heads_kv, uint32_t seq_len, uint32_t head_dim, uint32_t pos_offset,
    float theta_base, bm_rope_layout layout, bm_mlops_dtype dtype)
{
    if (engine == NULL || command_buffer == NULL || batch == 0u ||
        heads_q == 0u || seq_len == 0u || head_dim == 0u ||
        (head_dim & 1u) != 0u || !valid_dtype(dtype) ||
        (layout != BM_ROPE_HALF_SPLIT && layout != BM_ROPE_INTERLEAVED)) {
        return BM_ERR_ARG;
    }
    if ((cos_table == NULL) != (sin_table == NULL)) {
        return BM_ERR_ARG;
    }
    if (cos_table == NULL && (!isfinite(theta_base) || theta_base <= 0.0f)) {
        return BM_ERR_ARG;
    }
    size_t eb = bm_mlops_dtype_bytes(dtype);
    uint32_t half_d = head_dim / 2u;
    uint64_t bh_q = 0u, q_rows = 0u, q_elems = 0u, q_bytes = 0u;
    uint64_t bh_kv = 0u, k_rows = 0u, k_elems = 0u, k_bytes = 0u;
    if (mul_u64_ovf(batch, heads_q, &bh_q) ||
        mul_u64_ovf(bh_q, seq_len, &q_rows) ||
        mul_u64_ovf(q_rows, head_dim, &q_elems) ||
        mul_u64_ovf(q_elems, eb, &q_bytes)) {
        return BM_ERR_ARG;
    }
    if (mul_u64_ovf(batch, heads_kv, &bh_kv) ||
        mul_u64_ovf(bh_kv, seq_len, &k_rows) ||
        mul_u64_ovf(k_rows, head_dim, &k_elems) ||
        mul_u64_ovf(k_elems, eb, &k_bytes)) {
        return BM_ERR_ARG;
    }
    if (q_rows > UINT64_MAX - k_rows) {
        return BM_ERR_ARG;
    }
    uint64_t total_rows = q_rows + k_rows;
    if (!check_mtl_buf(q_in, q_in_offset, q_bytes, eb) ||
        !check_mtl_buf(q_out, q_out_offset, q_bytes, eb)) {
        return BM_ERR_ARG;
    }
    if (heads_kv > 0u) {
        if (!check_mtl_buf(k_in, k_in_offset, k_bytes, eb) ||
            !check_mtl_buf(k_out, k_out_offset, k_bytes, eb)) {
            return BM_ERR_ARG;
        }
    }
    uint64_t end_pos = (uint64_t)pos_offset + (uint64_t)seq_len;
    uint64_t tbl_elems = 0u, tbl_bytes = 0u;
    if (mul_u64_ovf(end_pos, half_d, &tbl_elems) ||
        mul_u64_ovf(tbl_elems, sizeof(float), &tbl_bytes)) {
        return BM_ERR_ARG;
    }
    if (cos_table != NULL) {
        if (!check_mtl_buf(cos_table, cos_offset, tbl_bytes, sizeof(float)) ||
            !check_mtl_buf(sin_table, sin_offset, tbl_bytes, sizeof(float))) {
            return BM_ERR_ARG;
        }
    }
    bm_status status = ensure_pipelines(engine, dtype);
    if (status != BM_OK) {
        return status;
    }

    const size_t r4_align = eb * 4u;
    size_t data_off = q_in_offset | q_out_offset;
    if (heads_kv > 0u) {
        data_off |= k_in_offset | k_out_offset;
    }
    int tbl_aligned =
        cos_table == NULL || (((cos_offset | sin_offset) & 15u) == 0u);
    int use_vec4 = (layout == BM_ROPE_HALF_SPLIT) && ((half_d & 3u) == 0u) &&
                   ((data_off & (r4_align - 1u)) == 0u) && tbl_aligned;

    uint64_t work_items = 0u;
    uint32_t pairs_per_row = use_vec4 ? (half_d >> 2) : half_d;
    if (mul_u64_ovf(total_rows, pairs_per_row, &work_items) ||
        work_items > UINT32_MAX) {
        return BM_ERR_ARG;
    }

    const mlops_pipeline_set *set = &engine->sets[(int)dtype];
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        gpu_rope_params prm = {
            batch,
            heads_q,
            heads_kv,
            seq_len,
            head_dim,
            half_d,
            pos_offset,
            cos_table != NULL ? 1u : 0u,
            layout == BM_ROPE_INTERLEAVED ? 1u : 0u,
            theta_base,
            q_rows,
            total_rows,
        };
        [enc setComputePipelineState:use_vec4 ? set->rope_half_vec4
                                              : set->rope_gen];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_in
                offset:q_in_offset
               atIndex:0];
        [enc setBuffer:heads_kv > 0u ? (__bridge id<MTLBuffer>)k_in
                                     : engine->dummy_buf
                offset:heads_kv > 0u ? k_in_offset : 0u
               atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_out
                offset:q_out_offset
               atIndex:2];
        [enc setBuffer:heads_kv > 0u ? (__bridge id<MTLBuffer>)k_out
                                     : engine->dummy_buf
                offset:heads_kv > 0u ? k_out_offset : 0u
               atIndex:3];
        [enc setBuffer:cos_table != NULL ? (__bridge id<MTLBuffer>)cos_table
                                         : engine->dummy_buf
                offset:cos_table != NULL ? cos_offset : 0u
               atIndex:4];
        [enc setBuffer:sin_table != NULL ? (__bridge id<MTLBuffer>)sin_table
                                         : engine->dummy_buf
                offset:sin_table != NULL ? sin_offset : 0u
               atIndex:5];
        [enc setBytes:&prm length:sizeof prm atIndex:6];
        uint32_t tg = work_items < 256u ? 64u : 256u;
        uint64_t groups = (work_items + tg - 1u) / tg;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)groups, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_gpu_rope_encode(bm_gpu_mlops *engine, void *command_buffer,
                             void *x, size_t x_offset, void *out,
                             size_t out_offset, void *cos_table,
                             size_t cos_offset, void *sin_table,
                             size_t sin_offset, uint32_t batch, uint32_t heads,
                             uint32_t seq_len, uint32_t head_dim,
                             uint32_t pos_offset, float theta_base,
                             bm_rope_layout layout, bm_mlops_dtype dtype)
{
    return gpu_rope_encode_common(engine, command_buffer, x, x_offset, NULL, 0u,
                                  out, out_offset, NULL, 0u, cos_table,
                                  cos_offset, sin_table, sin_offset, batch,
                                  heads, 0u, seq_len, head_dim, pos_offset,
                                  theta_base, layout, dtype);
}

bm_status bm_gpu_rope_run(bm_gpu_mlops *engine, void *x, size_t x_offset,
                          void *out, size_t out_offset, void *cos_table,
                          size_t cos_offset, void *sin_table, size_t sin_offset,
                          uint32_t batch, uint32_t heads, uint32_t seq_len,
                          uint32_t head_dim, uint32_t pos_offset,
                          float theta_base, bm_rope_layout layout,
                          bm_mlops_dtype dtype, double *gpu_ns_out)
{
    if (engine == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status st = bm_gpu_rope_encode(
            engine, (__bridge void *)cb, x, x_offset, out, out_offset,
            cos_table, cos_offset, sin_table, sin_offset, batch, heads, seq_len,
            head_dim, pos_offset, theta_base, layout, dtype);
        if (st != BM_OK) {
            return st;
        }
        return commit_and_wait(cb, gpu_ns_out);
    }
}

bm_status bm_gpu_rope_qk_encode(
    bm_gpu_mlops *engine, void *command_buffer, void *q_in, size_t q_in_offset,
    void *k_in, size_t k_in_offset, void *q_out, size_t q_out_offset,
    void *k_out, size_t k_out_offset, void *cos_table, size_t cos_offset,
    void *sin_table, size_t sin_offset, uint32_t batch, uint32_t heads_q,
    uint32_t heads_kv, uint32_t seq_len, uint32_t head_dim, uint32_t pos_offset,
    float theta_base, bm_rope_layout layout, bm_mlops_dtype dtype)
{
    if (heads_kv == 0u) {
        return BM_ERR_ARG;
    }
    return gpu_rope_encode_common(engine, command_buffer, q_in, q_in_offset,
                                  k_in, k_in_offset, q_out, q_out_offset, k_out,
                                  k_out_offset, cos_table, cos_offset,
                                  sin_table, sin_offset, batch, heads_q,
                                  heads_kv, seq_len, head_dim, pos_offset,
                                  theta_base, layout, dtype);
}

bm_status bm_gpu_rope_qk_run(
    bm_gpu_mlops *engine, void *q_in, size_t q_in_offset, void *k_in,
    size_t k_in_offset, void *q_out, size_t q_out_offset, void *k_out,
    size_t k_out_offset, void *cos_table, size_t cos_offset, void *sin_table,
    size_t sin_offset, uint32_t batch, uint32_t heads_q, uint32_t heads_kv,
    uint32_t seq_len, uint32_t head_dim, uint32_t pos_offset, float theta_base,
    bm_rope_layout layout, bm_mlops_dtype dtype, double *gpu_ns_out)
{
    if (engine == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status st = bm_gpu_rope_qk_encode(
            engine, (__bridge void *)cb, q_in, q_in_offset, k_in, k_in_offset,
            q_out, q_out_offset, k_out, k_out_offset, cos_table, cos_offset,
            sin_table, sin_offset, batch, heads_q, heads_kv, seq_len, head_dim,
            pos_offset, theta_base, layout, dtype);
        if (st != BM_OK) {
            return st;
        }
        return commit_and_wait(cb, gpu_ns_out);
    }
}

// ---------------------------------------------------------------------------
// 7. Fused SwiGLU
// ---------------------------------------------------------------------------

bm_status bm_gpu_swiglu_encode(bm_gpu_mlops *engine, void *command_buffer,
                               void *gate, size_t gate_offset, void *up,
                               size_t up_offset, void *out, size_t out_offset,
                               uint64_t count, bm_mlops_dtype dtype)
{
    if (engine == NULL || command_buffer == NULL || count == 0u ||
        !valid_dtype(dtype)) {
        return BM_ERR_ARG;
    }
    size_t eb = bm_mlops_dtype_bytes(dtype);
    uint64_t bytes = 0u;
    if (mul_u64_ovf(count, eb, &bytes)) {
        return BM_ERR_ARG;
    }
    if (!check_mtl_buf(gate, gate_offset, bytes, eb) ||
        !check_mtl_buf(up, up_offset, bytes, eb) ||
        !check_mtl_buf(out, out_offset, bytes, eb)) {
        return BM_ERR_ARG;
    }
    bm_status status = ensure_pipelines(engine, dtype);
    if (status != BM_OK) {
        return status;
    }
    const uint32_t vlen = dtype == BM_MLOPS_F32 ? 4u : 8u;
    const int aligned = (((gate_offset | up_offset | out_offset) & 15u) == 0u);
    uint64_t full_vecs = count / vlen;
    uint64_t work = aligned ? (full_vecs + ((count % vlen) != 0u ? 1u : 0u))
                            : count;
    if (work > UINT32_MAX) {
        return BM_ERR_ARG;
    }
    const mlops_pipeline_set *set = &engine->sets[(int)dtype];
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        gpu_swiglu_params prm = {count, full_vecs};
        [enc setComputePipelineState:aligned ? set->swiglu_vec
                                             : set->swiglu_gen];
        [enc setBuffer:(__bridge id<MTLBuffer>)gate
                offset:gate_offset
               atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)up offset:up_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:out_offset atIndex:2];
        [enc setBytes:&prm length:sizeof prm atIndex:3];
        uint32_t tg = work < 256u ? 64u : 256u;
        uint64_t groups = (work + tg - 1u) / tg;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)groups, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
    }
    return BM_OK;
}

bm_status bm_gpu_swiglu_run(bm_gpu_mlops *engine, void *gate,
                            size_t gate_offset, void *up, size_t up_offset,
                            void *out, size_t out_offset, uint64_t count,
                            bm_mlops_dtype dtype, double *gpu_ns_out)
{
    if (engine == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status st = bm_gpu_swiglu_encode(
            engine, (__bridge void *)cb, gate, gate_offset, up, up_offset, out,
            out_offset, count, dtype);
        if (st != BM_OK) {
            return st;
        }
        return commit_and_wait(cb, gpu_ns_out);
    }
}
