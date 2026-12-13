// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/qgemm.h>

typedef struct qgemm_gpu_params {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t ng;
    uint32_t tiles_m;
    uint32_t tiles_n;
} qgemm_gpu_params;

typedef struct qgemm_pipeline_set {
    _Atomic int built;
    id<MTLComputePipelineState> gemv_m1_2r;
    id<MTLComputePipelineState> gemv_mbatch_2r;
    id<MTLComputePipelineState> gemm_8x32;
    id<MTLComputePipelineState> gemm_16x32;
    id<MTLComputePipelineState> gemm_16x32_1sg;
    id<MTLComputePipelineState> gemm_32x32;
    id<MTLComputePipelineState> gemm_64x64;
} qgemm_pipeline_set;

struct bm_gpu_qgemm {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> dummy_zeros;
    pthread_mutex_t lock;
    // Indexed by [gs_idx (0:32, 1:64, 2:128)][has_zeros (0, 1)].
    qgemm_pipeline_set sets[3][2];
};

static const char qgemm_metal_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct qgemm_params {\n"
    "    uint m;\n"
    "    uint n;\n"
    "    uint k;\n"
    "    uint ng;\n"
    "    uint tiles_m;\n"
    "    uint tiles_n;\n"
    "};\n"
    "\n"
    "static inline half load_zp_lin(device const uchar *zeros, ulong idx)\n"
    "{\n"
    "#if QGEMM_HAS_ZEROS\n"
    "    uchar b = zeros[idx >> 1];\n"
    "    return half((idx & 1ul) ? ((b >> 4) & 0xFu) : (b & 0xFu));\n"
    "#else\n"
    "    (void)zeros; (void)idx;\n"
    "    return half(0.0h);\n"
    "#endif\n"
    "}\n"
    "\n"
    "// Exact FP16 bit-unpack: as_type<half>(0x6400 | q) = 1024.0h + half(q).\n"
    "// Under MTLMathModeSafe, (h + (-1024 - zp)) computes exact half(q - zp)\n"
    "// before multiplying by scale, matching MPSGraph dequantizeTensor bit for\n"
    "// bit.\n"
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
    "// ----------------------------------------------------------------------\n"
    "// 1. Decode M=1 GEMV: 2 rows/sg, dynamic 2 or 4 sg/tg, hoisted uint4\n"
    "//    pointers, half4 activations, strict float32 accumulation.\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void qgemv_m1_2r(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const uchar *wq [[buffer(1)]],\n"
    "    device const half *scales [[buffer(2)]],\n"
    "    device const uchar *zeros [[buffer(3)]],\n"
    "    device half *c [[buffer(4)]],\n"
    "    constant qgemm_params &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row0 = (tgid * uint(nsg) + uint(sg)) * 2u;\n"
    "    if (row0 >= p.n) {\n"
    "        return;\n"
    "    }\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    ulong wstride = ulong(k >> 5);\n"
    "    uint r0 = row0;\n"
    "    uint r1 = min(row0 + 1u, p.n - 1u);\n"
    "    device const uint4 *wp0 = (device const uint4 *)wq + ulong(r0) * wstride;\n"
    "    device const uint4 *wp1 = (device const uint4 *)wq + ulong(r1) * wstride;\n"
    "    device const half *sp0 = scales + ulong(r0) * ulong(ng);\n"
    "    device const half *sp1 = scales + ulong(r1) * ulong(ng);\n"
    "    ulong zb0 = ulong(r0) * ulong(ng);\n"
    "    ulong zb1 = ulong(r1) * ulong(ng);\n"
    "    float acc0 = 0.0f;\n"
    "    float acc1 = 0.0f;\n"
    "    uint chunks = k >> 5;\n"
    "    for (uint idx = ti; idx < chunks; idx += 32u) {\n"
    "        uint ko = idx << 5;\n"
    "        uint grp = ko >> QGEMM_GS_SHIFT;\n"
    "        device const half4 *ap = (device const half4 *)(a + ko);\n"
    "        half4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];\n"
    "        half4 a4 = ap[4], a5 = ap[5], a6 = ap[6], a7 = ap[7];\n"
    "        {\n"
    "            uint4 pk = wp0[idx];\n"
    "            half2 s2 = half2(sp0[grp]);\n"
    "            half2 b2 = half2(-(1024.0h + load_zp_lin(zeros, zb0 + grp)));\n"
    "            acc0 += dot8_h(a0, a1, pk.x, b2, s2) +\n"
    "                    dot8_h(a2, a3, pk.y, b2, s2) +\n"
    "                    dot8_h(a4, a5, pk.z, b2, s2) +\n"
    "                    dot8_h(a6, a7, pk.w, b2, s2);\n"
    "        }\n"
    "        {\n"
    "            uint4 pk = wp1[idx];\n"
    "            half2 s2 = half2(sp1[grp]);\n"
    "            half2 b2 = half2(-(1024.0h + load_zp_lin(zeros, zb1 + grp)));\n"
    "            acc1 += dot8_h(a0, a1, pk.x, b2, s2) +\n"
    "                    dot8_h(a2, a3, pk.y, b2, s2) +\n"
    "                    dot8_h(a4, a5, pk.z, b2, s2) +\n"
    "                    dot8_h(a6, a7, pk.w, b2, s2);\n"
    "        }\n"
    "    }\n"
    "    float s0 = simd_sum(acc0);\n"
    "    float s1 = simd_sum(acc1);\n"
    "    if (ti == 0u) {\n"
    "        c[r0] = half(s0);\n"
    "        if (row0 + 1u < p.n) {\n"
    "            c[r1] = half(s1);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 2. Batched Decode M=2..4 GEMV: 2 rows/sg, dynamic 2 or 4 sg/tg, uint4\n"
    "//    (32 w/thread), single unpack per weight reused across M tokens,\n"
    "//    spill-free named float32 accumulators.\n"
    "// ----------------------------------------------------------------------\n"
    "#define MB2_STEP8(pk0, pk1, off) { \\\n"
    "    UNPACK8_TO_H2((pk0), b0, s0, x04_, x15_, x26_, x37_) \\\n"
    "    UNPACK8_TO_H2((pk1), b1, s1, y04_, y15_, y26_, y37_) \\\n"
    "    half4 v0_(x04_.x, x15_.x, x26_.x, x37_.x); \\\n"
    "    half4 v1_(x04_.y, x15_.y, x26_.y, x37_.y); \\\n"
    "    half4 u0_(y04_.x, y15_.x, y26_.x, y37_.x); \\\n"
    "    half4 u1_(y04_.y, y15_.y, y26_.y, y37_.y); \\\n"
    "    { half4 t0_ = ap0[(off)], t1_ = ap0[(off) + 1u]; \\\n"
    "      a00 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); \\\n"
    "      a10 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } \\\n"
    "    if (m >= 2u) { half4 t0_ = ap1[(off)], t1_ = ap1[(off) + 1u]; \\\n"
    "      a01 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); \\\n"
    "      a11 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } \\\n"
    "    if (m >= 3u) { half4 t0_ = ap2[(off)], t1_ = ap2[(off) + 1u]; \\\n"
    "      a02 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); \\\n"
    "      a12 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } \\\n"
    "    if (m >= 4u) { half4 t0_ = ap3[(off)], t1_ = ap3[(off) + 1u]; \\\n"
    "      a03 += dot4_hf(t0_, v0_) + dot4_hf(t1_, v1_); \\\n"
    "      a13 += dot4_hf(t0_, u0_) + dot4_hf(t1_, u1_); } }\n"
    "\n"
    "kernel void qgemv_mbatch_2r(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const uchar *wq [[buffer(1)]],\n"
    "    device const half *scales [[buffer(2)]],\n"
    "    device const uchar *zeros [[buffer(3)]],\n"
    "    device half *c [[buffer(4)]],\n"
    "    constant qgemm_params &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort nsg [[simdgroups_per_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row0 = (tgid * uint(nsg) + uint(sg)) * 2u;\n"
    "    if (row0 >= p.n) {\n"
    "        return;\n"
    "    }\n"
    "    uint m = p.m;\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    ulong ws = ulong(k >> 5);\n"
    "    uint r0 = row0;\n"
    "    uint r1 = min(row0 + 1u, p.n - 1u);\n"
    "    device const uint4 *wp0 = (device const uint4 *)wq + ulong(r0) * ws;\n"
    "    device const uint4 *wp1 = (device const uint4 *)wq + ulong(r1) * ws;\n"
    "    device const half *sp0 = scales + ulong(r0) * ulong(ng);\n"
    "    device const half *sp1 = scales + ulong(r1) * ulong(ng);\n"
    "    ulong zb0 = ulong(r0) * ulong(ng);\n"
    "    ulong zb1 = ulong(r1) * ulong(ng);\n"
    "    device const half *a0b = a;\n"
    "    device const half *a1b = a + ulong(min(1u, m - 1u)) * ulong(k);\n"
    "    device const half *a2b = a + ulong(min(2u, m - 1u)) * ulong(k);\n"
    "    device const half *a3b = a + ulong(min(3u, m - 1u)) * ulong(k);\n"
    "    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;\n"
    "    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;\n"
    "    uint chunks = k >> 5;\n"
    "    for (uint idx = ti; idx < chunks; idx += 32u) {\n"
    "        uint ko = idx << 5;\n"
    "        uint grp = ko >> QGEMM_GS_SHIFT;\n"
    "        uint4 pk0 = wp0[idx];\n"
    "        uint4 pk1 = wp1[idx];\n"
    "        half2 s0 = half2(sp0[grp]);\n"
    "        half2 b0 = half2(-(1024.0h + load_zp_lin(zeros, zb0 + grp)));\n"
    "        half2 s1 = half2(sp1[grp]);\n"
    "        half2 b1 = half2(-(1024.0h + load_zp_lin(zeros, zb1 + grp)));\n"
    "        device const half4 *ap0 = (device const half4 *)(a0b + ko);\n"
    "        device const half4 *ap1 = (device const half4 *)(a1b + ko);\n"
    "        device const half4 *ap2 = (device const half4 *)(a2b + ko);\n"
    "        device const half4 *ap3 = (device const half4 *)(a3b + ko);\n"
    "        MB2_STEP8(pk0.x, pk1.x, 0u)\n"
    "        MB2_STEP8(pk0.y, pk1.y, 2u)\n"
    "        MB2_STEP8(pk0.z, pk1.z, 4u)\n"
    "        MB2_STEP8(pk0.w, pk1.w, 6u)\n"
    "    }\n"
    "    float t0 = simd_sum(a00), u0 = simd_sum(a10);\n"
    "    if (ti == 0u) {\n"
    "        c[r0] = half(t0);\n"
    "        if (row0 + 1u < p.n) { c[r1] = half(u0); }\n"
    "    }\n"
    "    if (m >= 2u) {\n"
    "        float t = simd_sum(a01), u = simd_sum(a11);\n"
    "        if (ti == 0u) {\n"
    "            c[ulong(1u) * ulong(p.n) + r0] = half(t);\n"
    "            if (row0 + 1u < p.n) { c[ulong(1u) * ulong(p.n) + r1] = half(u); }\n"
    "        }\n"
    "    }\n"
    "    if (m >= 3u) {\n"
    "        float t = simd_sum(a02), u = simd_sum(a12);\n"
    "        if (ti == 0u) {\n"
    "            c[ulong(2u) * ulong(p.n) + r0] = half(t);\n"
    "            if (row0 + 1u < p.n) { c[ulong(2u) * ulong(p.n) + r1] = half(u); }\n"
    "        }\n"
    "    }\n"
    "    if (m >= 4u) {\n"
    "        float t = simd_sum(a03), u = simd_sum(a13);\n"
    "        if (ti == 0u) {\n"
    "            c[ulong(3u) * ulong(p.n) + r0] = half(t);\n"
    "            if (row0 + 1u < p.n) { c[ulong(3u) * ulong(p.n) + r1] = half(u); }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "#undef MB2_STEP8\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 3. Batched Decode M=5..8 MMA: 8x32x64, 1-stage (6.27 KiB), 64 threads\n"
    "//    (2 sg), 2 threads/row uint4 (32 contiguous bytes/row), zero transpose.\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void qgemm_8x32x64(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const uchar *wq [[buffer(1)]],\n"
    "    device const half *scales [[buffer(2)]],\n"
    "    device const uchar *zeros [[buffer(3)]],\n"
    "    device half *c [[buffer(4)]],\n"
    "    constant qgemm_params &p [[buffer(5)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 8u, BN = 32u, BK = 64u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *as = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bs = as + BM * LDA;\n"
    "\n"
    "    uint col0 = group * BN;\n"
    "    uint ar = tid >> 3;\n"
    "    uint ac = (tid & 7u) << 3;\n"
    "    uint r_w = tid >> 1;\n"
    "    uint c_w = (tid & 1u) << 5;\n"
    "    uint w_row = col0 + r_w;\n"
    "    bool w_in = w_row < p.n;\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    device const uint4 *wp =\n"
    "        (device const uint4 *)(wq + ulong(w_in ? w_row : 0u) * ulong(k >> 1));\n"
    "    device const half *sp = scales + ulong(w_in ? w_row : 0u) * ulong(ng);\n"
    "    ulong zb = ulong(w_in ? w_row : 0u) * ulong(ng);\n"
    "\n"
    "    simdgroup_matrix<float, 8, 8> acc0 =\n"
    "        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> acc1 =\n"
    "        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        uint kc = k0 + ac;\n"
    "        *(threadgroup vec<half, 8> *)(as + ar * LDA + ac) =\n"
    "            (ar < p.m && kc < k)\n"
    "                ? *(device const vec<half, 8> *)(a + ulong(ar) * ulong(k) + kc)\n"
    "                : vec<half, 8>(0.0h);\n"
    "        uint kw = k0 + c_w;\n"
    "        if (w_in && kw < k) {\n"
    "            uint grp = kw >> QGEMM_GS_SHIFT;\n"
    "            half2 s2 = half2(sp[grp]);\n"
    "            half2 b2 = half2(-(1024.0h + load_zp_lin(zeros, zb + grp)));\n"
    "            uint4 pk = wp[kw >> 5];\n"
    "            STORE8_RM(bs, LDB, c_w + 0u, r_w, pk.x, b2, s2)\n"
    "            STORE8_RM(bs, LDB, c_w + 8u, r_w, pk.y, b2, s2)\n"
    "            STORE8_RM(bs, LDB, c_w + 16u, r_w, pk.z, b2, s2)\n"
    "            STORE8_RM(bs, LDB, c_w + 24u, r_w, pk.w, b2, s2)\n"
    "        } else {\n"
    "            for (uint e = 0u; e < 32u; e++) {\n"
    "                bs[(c_w + e) * LDB + r_w] = half(0.0h);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup const half *bs_sg = bs + sg * 16u;\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma, mb0, mb1;\n"
    "            simdgroup_load(ma, as + kk, LDA);\n"
    "            simdgroup_load(mb0, bs_sg + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bs_sg + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);\n"
    "            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    simdgroup_store(acc0, cblk + sg * 16u, CS);\n"
    "    simdgroup_store(acc1, cblk + sg * 16u + 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (col0 + BN <= p.n && (p.n & 7u) == 0u) {\n"
    "        if (tid < 32u) {\n"
    "            uint lr = tid >> 2;\n"
    "            uint lc = (tid & 3u) << 3;\n"
    "            if (lr < p.m) {\n"
    "                threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                *(device vec<half, 8> *)(c + ulong(lr) * ulong(p.n) + col0 + lc) =\n"
    "                    vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                                 half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        for (uint idx = tid; idx < BM * BN; idx += 64u) {\n"
    "            uint lr = idx >> 5;\n"
    "            uint lc = idx & 31u;\n"
    "            if (lr < p.m && col0 + lc < p.n) {\n"
    "                c[ulong(lr) * ulong(p.n) + col0 + lc] = half(cblk[lr * CS + lc]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 4. Batched Decode M=9..16 MMA (N < 32768): 16x32x64, 1-stage (7.42 KiB),\n"
    "//    64 threads (2 sg), 2 threads/row uint4, named a00..a11 accumulators.\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void qgemm_16x32x64(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const uchar *wq [[buffer(1)]],\n"
    "    device const half *scales [[buffer(2)]],\n"
    "    device const uchar *zeros [[buffer(3)]],\n"
    "    device half *c [[buffer(4)]],\n"
    "    constant qgemm_params &p [[buffer(5)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 16u, BN = 32u, BK = 64u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *as = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bs = as + BM * LDA;\n"
    "\n"
    "    uint col0 = group * BN;\n"
    "    uint ar = tid >> 3;\n"
    "    uint ac = (tid & 7u) << 3;\n"
    "    uint r_w = tid >> 1;\n"
    "    uint c_w = (tid & 1u) << 5;\n"
    "    uint w_row = col0 + r_w;\n"
    "    bool w_in = w_row < p.n;\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    device const uint4 *wp =\n"
    "        (device const uint4 *)(wq + ulong(w_in ? w_row : 0u) * ulong(k >> 1));\n"
    "    device const half *sp = scales + ulong(w_in ? w_row : 0u) * ulong(ng);\n"
    "    ulong zb = ulong(w_in ? w_row : 0u) * ulong(ng);\n"
    "\n"
    "    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        uint kc = k0 + ac;\n"
    "        *(threadgroup vec<half, 8> *)(as + ar * LDA + ac) =\n"
    "            (ar < p.m && kc < k)\n"
    "                ? *(device const vec<half, 8> *)(a + ulong(ar) * ulong(k) + kc)\n"
    "                : vec<half, 8>(0.0h);\n"
    "        *(threadgroup vec<half, 8> *)(as + (ar + 8u) * LDA + ac) =\n"
    "            (ar + 8u < p.m && kc < k)\n"
    "                ? *(device const vec<half, 8> *)(a + ulong(ar + 8u) * ulong(k) + kc)\n"
    "                : vec<half, 8>(0.0h);\n"
    "        uint kw = k0 + c_w;\n"
    "        if (w_in && kw < k) {\n"
    "            uint grp = kw >> QGEMM_GS_SHIFT;\n"
    "            half2 s2 = half2(sp[grp]);\n"
    "            half2 b2 = half2(-(1024.0h + load_zp_lin(zeros, zb + grp)));\n"
    "            uint4 pk = wp[kw >> 5];\n"
    "            STORE8_RM(bs, LDB, c_w + 0u, r_w, pk.x, b2, s2)\n"
    "            STORE8_RM(bs, LDB, c_w + 8u, r_w, pk.y, b2, s2)\n"
    "            STORE8_RM(bs, LDB, c_w + 16u, r_w, pk.z, b2, s2)\n"
    "            STORE8_RM(bs, LDB, c_w + 24u, r_w, pk.w, b2, s2)\n"
    "        } else {\n"
    "            for (uint e = 0u; e < 32u; e++) {\n"
    "                bs[(c_w + e) * LDB + r_w] = half(0.0h);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup const half *bs_sg = bs + sg * 16u;\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma0, ma1, mb0, mb1;\n"
    "            simdgroup_load(ma0, as + kk, LDA);\n"
    "            simdgroup_load(ma1, as + 8u * LDA + kk, LDA);\n"
    "            simdgroup_load(mb0, bs_sg + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bs_sg + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);\n"
    "            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);\n"
    "            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);\n"
    "            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    simdgroup_store(a00, cblk + sg * 16u, CS);\n"
    "    simdgroup_store(a01, cblk + sg * 16u + 8u, CS);\n"
    "    simdgroup_store(a10, cblk + 8u * CS + sg * 16u, CS);\n"
    "    simdgroup_store(a11, cblk + 8u * CS + sg * 16u + 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (col0 + BN <= p.n && (p.n & 7u) == 0u) {\n"
    "        uint lr = tid >> 2;\n"
    "        uint lc = (tid & 3u) << 3;\n"
    "        if (lr < p.m) {\n"
    "            threadgroup const float *e = cblk + lr * CS + lc;\n"
    "            *(device vec<half, 8> *)(c + ulong(lr) * ulong(p.n) + col0 + lc) =\n"
    "                vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                             half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "        }\n"
    "    } else {\n"
    "        for (uint idx = tid; idx < BM * BN; idx += 64u) {\n"
    "            uint lr = idx >> 5;\n"
    "            uint lc = idx & 31u;\n"
    "            if (lr < p.m && col0 + lc < p.n) {\n"
    "                c[ulong(lr) * ulong(p.n) + col0 + lc] = half(cblk[lr * CS + lc]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 5. Wide-N Batched Decode M=9..16 MMA (N >= 32768, e.g. 128k LM head):\n"
    "//    16x32x32, 1-stage (3.84 KiB), 32 threads (1 sg), simdgroup_barrier,\n"
    "//    hoisted group scales/zeros, zero transpose.\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void qgemm_16x32x32_1sg(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const uchar *wq [[buffer(1)]],\n"
    "    device const half *scales [[buffer(2)]],\n"
    "    device const uchar *zeros [[buffer(3)]],\n"
    "    device half *c [[buffer(4)]],\n"
    "    constant qgemm_params &p [[buffer(5)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 16u, BN = 32u, BK = 32u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *as = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bs = as + BM * LDA;\n"
    "\n"
    "    uint col0 = group * BN;\n"
    "    uint ar = tid >> 2;\n"
    "    uint ac = (tid & 3u) << 3;\n"
    "    uint w_row = col0 + tid;\n"
    "    bool w_in = w_row < p.n;\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    device const uint4 *wp =\n"
    "        (device const uint4 *)(wq + ulong(w_in ? w_row : 0u) * ulong(k >> 1));\n"
    "    device const half *sp = scales + ulong(w_in ? w_row : 0u) * ulong(ng);\n"
    "    ulong zb = ulong(w_in ? w_row : 0u) * ulong(ng);\n"
    "\n"
    "    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    half2 s2 = w_in ? half2(sp[0]) : half2(0.0h);\n"
    "    half2 b2 = w_in ? half2(-(1024.0h + load_zp_lin(zeros, zb))) : half2(-1024.0h);\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        *(threadgroup vec<half, 8> *)(as + ar * LDA + ac) =\n"
    "            (ar < p.m) ? *(device const vec<half, 8> *)(a + ulong(ar) * ulong(k) + k0 + ac)\n"
    "                       : vec<half, 8>(0.0h);\n"
    "        *(threadgroup vec<half, 8> *)(as + (ar + 8u) * LDA + ac) =\n"
    "            (ar + 8u < p.m) ? *(device const vec<half, 8> *)(a + ulong(ar + 8u) * ulong(k) + k0 + ac)\n"
    "                            : vec<half, 8>(0.0h);\n"
    "        if (w_in) {\n"
    "            if (k0 > 0u && (k0 & (QGEMM_GS - 1u)) == 0u) {\n"
    "                uint grp = k0 >> QGEMM_GS_SHIFT;\n"
    "                s2 = half2(sp[grp]);\n"
    "                b2 = half2(-(1024.0h + load_zp_lin(zeros, zb + grp)));\n"
    "            }\n"
    "            uint4 pk = wp[k0 >> 5];\n"
    "            STORE8_RM(bs, LDB, 0u, tid, pk.x, b2, s2)\n"
    "            STORE8_RM(bs, LDB, 8u, tid, pk.y, b2, s2)\n"
    "            STORE8_RM(bs, LDB, 16u, tid, pk.z, b2, s2)\n"
    "            STORE8_RM(bs, LDB, 24u, tid, pk.w, b2, s2)\n"
    "        } else {\n"
    "            for (uint e = 0u; e < 32u; e++) {\n"
    "                bs[e * LDB + tid] = half(0.0h);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma0, ma1, mb0, mb1;\n"
    "            simdgroup_load(ma0, as + kk, LDA);\n"
    "            simdgroup_load(ma1, as + 8u * LDA + kk, LDA);\n"
    "            simdgroup_load(mb0, bs + kk * LDB + 0u, LDB);\n"
    "            simdgroup_load(mb1, bs + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);\n"
    "            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);\n"
    "            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);\n"
    "            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);\n"
    "            simdgroup_load(mb0, bs + kk * LDB + 16u, LDB);\n"
    "            simdgroup_load(mb1, bs + kk * LDB + 24u, LDB);\n"
    "            simdgroup_multiply_accumulate(a02, ma0, mb0, a02);\n"
    "            simdgroup_multiply_accumulate(a12, ma1, mb0, a12);\n"
    "            simdgroup_multiply_accumulate(a03, ma0, mb1, a03);\n"
    "            simdgroup_multiply_accumulate(a13, ma1, mb1, a13);\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    simdgroup_store(a00, cblk + 0u, CS);\n"
    "    simdgroup_store(a01, cblk + 8u, CS);\n"
    "    simdgroup_store(a02, cblk + 16u, CS);\n"
    "    simdgroup_store(a03, cblk + 24u, CS);\n"
    "    simdgroup_store(a10, cblk + 8u * CS + 0u, CS);\n"
    "    simdgroup_store(a11, cblk + 8u * CS + 8u, CS);\n"
    "    simdgroup_store(a12, cblk + 8u * CS + 16u, CS);\n"
    "    simdgroup_store(a13, cblk + 8u * CS + 24u, CS);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (col0 + BN <= p.n && (p.n & 7u) == 0u) {\n"
    "        for (uint h = 0u; h < 2u; h++) {\n"
    "            uint lr = h * 8u + (tid >> 2);\n"
    "            uint lc = (tid & 3u) << 3;\n"
    "            if (lr < p.m) {\n"
    "                threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                *(device vec<half, 8> *)(c + ulong(lr) * ulong(p.n) + col0 + lc) =\n"
    "                    vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                                 half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        for (uint idx = tid; idx < BM * BN; idx += 32u) {\n"
    "            uint lr = idx >> 5;\n"
    "            uint lc = idx & 31u;\n"
    "            if (lr < p.m && col0 + lc < p.n) {\n"
    "                c[ulong(lr) * ulong(p.n) + col0 + lc] = half(cblk[lr * CS + lc]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 6. Small/Medium Prefill MMA: 32x32x32, 1-stage (5.12 KiB), 128 threads\n"
    "//    (2x2 sg), named acc00..acc11, hoisted scales/zeros, zero transpose.\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void qgemm_32x32x32(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const uchar *wq [[buffer(1)]],\n"
    "    device const half *scales [[buffer(2)]],\n"
    "    device const uchar *zeros [[buffer(3)]],\n"
    "    device half *c [[buffer(4)]],\n"
    "    constant qgemm_params &p [[buffer(5)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 32u, BN = 32u, BK = 32u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *as_b = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bs_b = as_b + BM * LDA;\n"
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
    "    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    uint r_t = tid >> 2;\n"
    "    uint c_t = (tid & 3u) << 3;\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    bool a_in = row0 + r_t < p.m;\n"
    "    bool w_in = col0 + r_t < p.n;\n"
    "    uint w_row = col0 + r_t;\n"
    "    device const half *ap = a + ulong(a_in ? row0 + r_t : 0u) * ulong(k) + c_t;\n"
    "    device const uchar *wp = wq + ulong(w_in ? w_row : 0u) * ulong(k >> 1) + (c_t >> 1);\n"
    "    device const half *sp = scales + ulong(w_in ? w_row : 0u) * ulong(ng);\n"
    "    ulong zb = ulong(w_in ? w_row : 0u) * ulong(ng);\n"
    "    half2 s2 = w_in ? half2(sp[0]) : half2(0.0h);\n"
    "    half2 b2 = w_in ? half2(-(1024.0h + load_zp_lin(zeros, zb))) : half2(-1024.0h);\n"
    "\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        *(threadgroup vec<half, 8> *)(as_b + r_t * LDA + c_t) =\n"
    "            a_in ? *(device const vec<half, 8> *)(ap + k0) : vec<half, 8>(0.0h);\n"
    "        if (w_in) {\n"
    "            if (k0 > 0u && (k0 & (QGEMM_GS - 1u)) == 0u) {\n"
    "                uint grp = k0 >> QGEMM_GS_SHIFT;\n"
    "                s2 = half2(sp[grp]);\n"
    "                b2 = half2(-(1024.0h + load_zp_lin(zeros, zb + grp)));\n"
    "            }\n"
    "            uint rw = *(device const uint *)(wp + (k0 >> 1));\n"
    "            STORE8_RM(bs_b, LDB, c_t, r_t, rw, b2, s2)\n"
    "        } else {\n"
    "            for (uint e = 0u; e < 8u; e++) {\n"
    "                bs_b[(c_t + e) * LDB + r_t] = half(0.0h);\n"
    "            }\n"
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
    "\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    simdgroup_store(acc00, cblk + (sg_row * 16u + 0u) * CS + sg_col * 16u + 0u, CS);\n"
    "    simdgroup_store(acc10, cblk + (sg_row * 16u + 8u) * CS + sg_col * 16u + 0u, CS);\n"
    "    simdgroup_store(acc01, cblk + (sg_row * 16u + 0u) * CS + sg_col * 16u + 8u, CS);\n"
    "    simdgroup_store(acc11, cblk + (sg_row * 16u + 8u) * CS + sg_col * 16u + 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (row0 + BM <= p.m && col0 + BN <= p.n && (p.n & 7u) == 0u) {\n"
    "        uint lr = tid >> 2;\n"
    "        uint lc = (tid & 3u) << 3;\n"
    "        threadgroup const float *e = cblk + lr * CS + lc;\n"
    "        *(device vec<half, 8> *)(c + ulong(row0 + lr) * ulong(p.n) + col0 + lc) =\n"
    "            vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                         half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "    } else {\n"
    "        for (uint idx = tid; idx < BM * BN; idx += 128u) {\n"
    "            uint lr = idx >> 5;\n"
    "            uint lc = idx & 31u;\n"
    "            if (row0 + lr < p.m && col0 + lc < p.n) {\n"
    "                c[ulong(row0 + lr) * ulong(p.n) + col0 + lc] = half(cblk[lr * CS + lc]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 7. Large Prefill Champion: 64x64x32, 1-stage (9.73 KiB), uint2 loads,\n"
    "//    row-major bs (zero transpose), 6-reg MUL_SLIM_64, branch-free interior.\n"
    "// ----------------------------------------------------------------------\n"
    "#define MUL_SLIM_64(as, bs, LDA, LDB) { \\\n"
    "    simdgroup_matrix<half, 8, 8> a0, a1, a2, a3, b0, b1; \\\n"
    "    simdgroup_load(a0, (as) + 0u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(a1, (as) + 8u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(a2, (as) + 16u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(a3, (as) + 24u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(b0, (bs) + 0u, (LDB)); \\\n"
    "    simdgroup_load(b1, (bs) + 8u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]); \\\n"
    "    simdgroup_load(b0, (bs) + 16u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]); \\\n"
    "    simdgroup_load(b1, (bs) + 24u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][2], a0, b0, acc[0][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][2], a1, b0, acc[1][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][2], a2, b0, acc[2][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][2], a3, b0, acc[3][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][3], a0, b1, acc[0][3]); simdgroup_load(a0, (as) + 0u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][3], a1, b1, acc[1][3]); simdgroup_load(a1, (as) + 8u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][3], a2, b1, acc[2][3]); simdgroup_load(a2, (as) + 16u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][3], a3, b1, acc[3][3]); simdgroup_load(a3, (as) + 24u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_load(b0, (bs) + 8u * (LDB) + 0u, (LDB)); \\\n"
    "    simdgroup_load(b1, (bs) + 8u * (LDB) + 8u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]); \\\n"
    "    simdgroup_load(b0, (bs) + 8u * (LDB) + 16u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]); \\\n"
    "    simdgroup_load(b1, (bs) + 8u * (LDB) + 24u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][2], a0, b0, acc[0][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][2], a1, b0, acc[1][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][2], a2, b0, acc[2][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][2], a3, b0, acc[3][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][3], a0, b1, acc[0][3]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][3], a1, b1, acc[1][3]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][3], a2, b1, acc[2][3]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][3], a3, b1, acc[3][3]); }\n"
    "\n"
    "kernel void qgemm_64x64x32(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const uchar *wq [[buffer(1)]],\n"
    "    device const half *scales [[buffer(2)]],\n"
    "    device const uchar *zeros [[buffer(3)]],\n"
    "    device half *c [[buffer(4)]],\n"
    "    constant qgemm_params &p [[buffer(5)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 64u, BN = 64u, BK = 32u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *as_b = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *bs_b = as_b + BM * LDA;\n"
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
    "    simdgroup_matrix<float, 8, 8> acc[4][4];\n"
    "    for (uint i = 0u; i < 4u; i++) {\n"
    "        for (uint j = 0u; j < 4u; j++) {\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    uint r_a = tid >> 1;\n"
    "    uint c_a = (tid & 1u) * 16u;\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    uint w_row = col0 + r_a;\n"
    "\n"
    "    if (inside_m && inside_n) {\n"
    "        device const half *ap = a + ulong(row0 + r_a) * ulong(k) + c_a;\n"
    "        device const uchar *wp = wq + ulong(w_row) * ulong(k >> 1) + (c_a >> 1);\n"
    "        device const half *sp = scales + ulong(w_row) * ulong(ng);\n"
    "        ulong zb = ulong(w_row) * ulong(ng);\n"
    "        half2 s2 = half2(sp[0]);\n"
    "        half2 b2 = half2(-(1024.0h + load_zp_lin(zeros, zb)));\n"
    "        for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "            *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a) =\n"
    "                *(device const vec<half, 8> *)(ap + k0);\n"
    "            *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a + 8u) =\n"
    "                *(device const vec<half, 8> *)(ap + k0 + 8u);\n"
    "            if (k0 > 0u && (k0 & (QGEMM_GS - 1u)) == 0u) {\n"
    "                uint grp = k0 >> QGEMM_GS_SHIFT;\n"
    "                s2 = half2(sp[grp]);\n"
    "                b2 = half2(-(1024.0h + load_zp_lin(zeros, zb + grp)));\n"
    "            }\n"
    "            uint2 pk = *(device const uint2 *)(wp + (k0 >> 1));\n"
    "            STORE8_RM(bs_b, LDB, c_a + 0u, r_a, pk.x, b2, s2)\n"
    "            STORE8_RM(bs_b, LDB, c_a + 8u, r_a, pk.y, b2, s2)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            MUL_SLIM_64(as_b + sg_row * 32u * LDA,\n"
    "                        bs_b + sg_col * 32u, LDA, LDB)\n"
    "            MUL_SLIM_64(as_b + sg_row * 32u * LDA + 16u,\n"
    "                        bs_b + 16u * LDB + sg_col * 32u, LDA, LDB)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    } else {\n"
    "        bool a_in = row0 + r_a < p.m;\n"
    "        bool w_in = w_row < p.n;\n"
    "        device const half *ap = a + ulong(a_in ? row0 + r_a : 0u) * ulong(k) + c_a;\n"
    "        device const uchar *wp = wq + ulong(w_in ? w_row : 0u) * ulong(k >> 1) + (c_a >> 1);\n"
    "        device const half *sp = scales + ulong(w_in ? w_row : 0u) * ulong(ng);\n"
    "        ulong zb = ulong(w_in ? w_row : 0u) * ulong(ng);\n"
    "        half2 s2 = w_in ? half2(sp[0]) : half2(0.0h);\n"
    "        half2 b2 = w_in ? half2(-(1024.0h + load_zp_lin(zeros, zb))) : half2(-1024.0h);\n"
    "        for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "            if (a_in) {\n"
    "                *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a) =\n"
    "                    *(device const vec<half, 8> *)(ap + k0);\n"
    "                *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a + 8u) =\n"
    "                    *(device const vec<half, 8> *)(ap + k0 + 8u);\n"
    "            } else {\n"
    "                *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a) = vec<half, 8>(0.0h);\n"
    "                *(threadgroup vec<half, 8> *)(as_b + r_a * LDA + c_a + 8u) = vec<half, 8>(0.0h);\n"
    "            }\n"
    "            if (w_in) {\n"
    "                if (k0 > 0u && (k0 & (QGEMM_GS - 1u)) == 0u) {\n"
    "                    uint grp = k0 >> QGEMM_GS_SHIFT;\n"
    "                    s2 = half2(sp[grp]);\n"
    "                    b2 = half2(-(1024.0h + load_zp_lin(zeros, zb + grp)));\n"
    "                }\n"
    "                uint2 pk = *(device const uint2 *)(wp + (k0 >> 1));\n"
    "                STORE8_RM(bs_b, LDB, c_a + 0u, r_a, pk.x, b2, s2)\n"
    "                STORE8_RM(bs_b, LDB, c_a + 8u, r_a, pk.y, b2, s2)\n"
    "            } else {\n"
    "                for (uint e = 0u; e < 16u; e++) {\n"
    "                    bs_b[(c_a + e) * LDB + r_a] = half(0.0h);\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            MUL_SLIM_64(as_b + sg_row * 32u * LDA,\n"
    "                        bs_b + sg_col * 32u, LDA, LDB)\n"
    "            MUL_SLIM_64(as_b + sg_row * 32u * LDA + 16u,\n"
    "                        bs_b + 16u * LDB + sg_col * 32u, LDA, LDB)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    for (uint half_r = 0u; half_r < 2u; half_r++) {\n"
    "        if (sg_row == half_r) {\n"
    "            for (uint i = 0u; i < 4u; i++) {\n"
    "                for (uint j = 0u; j < 4u; j++) {\n"
    "                    simdgroup_store(acc[i][j],\n"
    "                                    cblk + i * 8u * CS + sg_col * 32u + j * 8u,\n"
    "                                    CS);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint rb = row0 + half_r * 32u;\n"
    "        if (rb + 32u <= p.m && inside_n && (p.n & 7u) == 0u) {\n"
    "            for (uint idx = tid; idx < 32u * 8u; idx += 128u) {\n"
    "                uint lr = idx >> 3;\n"
    "                uint lc = (idx & 7u) << 3;\n"
    "                threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                *(device vec<half, 8> *)(c + ulong(rb + lr) * ulong(p.n) + col0 + lc) =\n"
    "                    vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                                 half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "            }\n"
    "        } else if (inside_n) {\n"
    "            for (uint idx = tid; idx < 32u * 16u; idx += 128u) {\n"
    "                uint lr = idx >> 4;\n"
    "                if (rb + lr < p.m) {\n"
    "                    uint lc = (idx & 15u) << 2;\n"
    "                    threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                    *(device packed_half4 *)(c + ulong(rb + lr) * ulong(p.n) + col0 + lc) =\n"
    "                        packed_half4(half(e[0]), half(e[1]), half(e[2]), half(e[3]));\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            for (uint idx = tid; idx < 32u * BN; idx += 128u) {\n"
    "                uint lr = idx >> 6;\n"
    "                uint lc = idx & 63u;\n"
    "                if (rb + lr < p.m && col0 + lc < p.n) {\n"
    "                    c[ulong(rb + lr) * ulong(p.n) + col0 + lc] = half(cblk[lr * CS + lc]);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n";

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message != NULL && message_size > 0) {
        snprintf(message, message_size, "%s", text);
    }
}

static int gs_index(uint32_t group_size)
{
    switch (group_size) {
    case 32u:
        return 0;
    case 64u:
        return 1;
    case 128u:
        return 2;
    default:
        return -1;
    }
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

static bm_status build_pipeline_set(bm_gpu_qgemm *engine, uint32_t group_size,
                                    int has_zeros, char *message,
                                    size_t message_size)
{
    int gi = gs_index(group_size);
    if (gi < 0) {
        set_message(message, message_size, "unsupported W4A16 group_size");
        return BM_ERR_ARG;
    }
    int zi = has_zeros ? 1 : 0;
    qgemm_pipeline_set *set = &engine->sets[gi][zi];
    if (atomic_load_explicit(&set->built, memory_order_acquire) != 0) {
        return BM_OK;
    }
    pthread_mutex_lock(&engine->lock);
    if (atomic_load_explicit(&set->built, memory_order_relaxed) != 0) {
        pthread_mutex_unlock(&engine->lock);
        return BM_OK;
    }
    bm_status status = BM_OK;
    @autoreleasepool {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        opts.preprocessorMacros = @{
            @"QGEMM_GS" : @(group_size),
            @"QGEMM_GS_SHIFT" : @(gs_shift(group_size)),
            @"QGEMM_HAS_ZEROS" : @(zi),
        };
        NSError *error = nil;
        NSString *src = [NSString stringWithUTF8String:qgemm_metal_source];
        id<MTLLibrary> lib = [engine->device newLibraryWithSource:src
                                                          options:opts
                                                            error:&error];
        if (lib == nil) {
            set_message(message, message_size,
                        error != nil ? error.localizedDescription.UTF8String
                                     : "Metal failed to compile W4A16 library");
            status = BM_ERR_METAL;
        } else {
            struct {
                NSString *name;
                id<MTLComputePipelineState> __strong *slot;
            } targets[7] = {
                {@"qgemv_m1_2r", &set->gemv_m1_2r},
                {@"qgemv_mbatch_2r", &set->gemv_mbatch_2r},
                {@"qgemm_8x32x64", &set->gemm_8x32},
                {@"qgemm_16x32x64", &set->gemm_16x32},
                {@"qgemm_16x32x32_1sg", &set->gemm_16x32_1sg},
                {@"qgemm_32x32x32", &set->gemm_32x32},
                {@"qgemm_64x64x32", &set->gemm_64x64},
            };
            for (int i = 0; i < 7; i++) {
                id<MTLFunction> fn = [lib newFunctionWithName:targets[i].name];
                if (fn == nil) {
                    set_message(message, message_size,
                                "missing W4A16 Metal kernel function");
                    status = BM_ERR_METAL;
                    break;
                }
                id<MTLComputePipelineState> pso =
                    [engine->device newComputePipelineStateWithFunction:fn
                                                                  error:&error];
                if (pso == nil) {
                    set_message(message, message_size,
                                error != nil
                                    ? error.localizedDescription.UTF8String
                                    : "Metal failed to create W4A16 PSO");
                    status = BM_ERR_METAL;
                    break;
                }
                *(targets[i].slot) = pso;
            }
            if (status != BM_OK) {
                for (int i = 0; i < 7; i++) {
                    *(targets[i].slot) = nil;
                }
            } else {
                atomic_store_explicit(&set->built, 1, memory_order_release);
            }
        }
    }
    pthread_mutex_unlock(&engine->lock);
    return status;
}

bm_status bm_gpu_qgemm_create(id<MTLDevice> device, id<MTLCommandQueue> queue,
                              bm_gpu_qgemm **out, char *message,
                              size_t message_size)
{
    if (device == nil || queue == nil || out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_gpu_qgemm *engine = calloc(1, sizeof *engine);
    if (engine == NULL) {
        set_message(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    engine->device = device;
    engine->queue = queue;
    engine->dummy_zeros =
        [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    if (engine->dummy_zeros == nil) {
        free(engine);
        set_message(message, message_size, "cannot allocate dummy zero buffer");
        return BM_ERR_METAL;
    }
    memset(engine->dummy_zeros.contents, 0, 16);
    if (pthread_mutex_init(&engine->lock, NULL) != 0) {
        engine->dummy_zeros = nil;
        engine->queue = nil;
        engine->device = nil;
        free(engine);
        set_message(message, message_size, "cannot initialize pipeline mutex");
        return BM_ERR_MEMORY;
    }
    for (int g = 0; g < 3; g++) {
        for (int z = 0; z < 2; z++) {
            atomic_init(&engine->sets[g][z].built, 0);
        }
    }
    *out = engine;
    return BM_OK;
}

void bm_gpu_qgemm_free(bm_gpu_qgemm *engine)
{
    if (engine == NULL) {
        return;
    }
    for (int g = 0; g < 3; g++) {
        for (int z = 0; z < 2; z++) {
            engine->sets[g][z].gemv_m1_2r = nil;
            engine->sets[g][z].gemv_mbatch_2r = nil;
            engine->sets[g][z].gemm_8x32 = nil;
            engine->sets[g][z].gemm_16x32 = nil;
            engine->sets[g][z].gemm_16x32_1sg = nil;
            engine->sets[g][z].gemm_32x32 = nil;
            engine->sets[g][z].gemm_64x64 = nil;
        }
    }
    pthread_mutex_destroy(&engine->lock);
    engine->dummy_zeros = nil;
    engine->queue = nil;
    engine->device = nil;
    free(engine);
}

bm_status bm_gpu_qgemm_prepare(bm_gpu_qgemm *engine, uint32_t m, uint32_t n,
                               uint32_t k, uint32_t group_size, int has_zeros,
                               char *message, size_t message_size)
{
    if (engine == NULL || m == 0 || n == 0 || k == 0 ||
        !bm_qgemm_group_size_valid(group_size) || (k % group_size) != 0) {
        return BM_ERR_ARG;
    }
    return build_pipeline_set(engine, group_size, has_zeros, message,
                              message_size);
}

bm_status bm_gpu_qgemm_encode(bm_gpu_qgemm *engine,
                              id<MTLComputeCommandEncoder> encoder, uint32_t m,
                              uint32_t n, uint32_t k, uint32_t group_size,
                              id<MTLBuffer> a_f16, id<MTLBuffer> w_u4,
                              id<MTLBuffer> scales_f16, id<MTLBuffer> zeros_u4,
                              id<MTLBuffer> c_f16)
{
    if (engine == NULL || encoder == nil || m == 0 || n == 0 || k == 0 ||
        !bm_qgemm_group_size_valid(group_size) || (k % group_size) != 0 ||
        a_f16 == nil || w_u4 == nil || scales_f16 == nil || c_f16 == nil) {
        return BM_ERR_ARG;
    }
    const size_t need_a = (size_t)m * (size_t)k * 2u;
    const size_t need_w = bm_qgemm_w_bytes(n, k);
    const size_t need_s = bm_qgemm_scales_count(n, k, group_size) * 2u;
    const size_t need_z = bm_qgemm_zeros_bytes(n, k, group_size);
    const size_t need_c = (size_t)m * (size_t)n * 2u;
    if (need_w == 0 || need_s == 0 || a_f16.length < need_a ||
        w_u4.length < need_w || scales_f16.length < need_s ||
        c_f16.length < need_c ||
        (zeros_u4 != nil && zeros_u4.length < need_z)) {
        return BM_ERR_ARG;
    }

    const int has_zeros = zeros_u4 != nil ? 1 : 0;
    bm_status status =
        build_pipeline_set(engine, group_size, has_zeros, NULL, 0);
    if (status != BM_OK) {
        return status;
    }
    qgemm_pipeline_set *set = &engine->sets[gs_index(group_size)][has_zeros];
    id<MTLBuffer> zbuf = has_zeros ? zeros_u4 : engine->dummy_zeros;

    qgemm_gpu_params params = {
        .m = m,
        .n = n,
        .k = k,
        .ng = k / group_size,
        .tiles_m = 0,
        .tiles_n = 0,
    };

    id<MTLComputePipelineState> pso = nil;
    MTLSize grid = MTLSizeMake(1, 1, 1);
    MTLSize tg = MTLSizeMake(128, 1, 1);

    if (m == 1u) {
        pso = set->gemv_m1_2r;
        if (k < 4096u || n <= 512u) {
            grid = MTLSizeMake((n + 3u) / 4u, 1, 1);
            tg = MTLSizeMake(64, 1, 1);
        } else {
            grid = MTLSizeMake((n + 7u) / 8u, 1, 1);
            tg = MTLSizeMake(128, 1, 1);
        }
    } else if (m <= 4u) {
        pso = set->gemv_mbatch_2r;
        if (n <= 4096u) {
            grid = MTLSizeMake((n + 3u) / 4u, 1, 1);
            tg = MTLSizeMake(64, 1, 1);
        } else {
            grid = MTLSizeMake((n + 7u) / 8u, 1, 1);
            tg = MTLSizeMake(128, 1, 1);
        }
    } else if (m <= 8u) {
        pso = set->gemm_8x32;
        grid = MTLSizeMake((n + 31u) / 32u, 1, 1);
        tg = MTLSizeMake(64, 1, 1);
    } else if (m <= 16u) {
        if (n >= 32768u) {
            pso = set->gemm_16x32_1sg;
            grid = MTLSizeMake((n + 31u) / 32u, 1, 1);
            tg = MTLSizeMake(32, 1, 1);
        } else {
            pso = set->gemm_16x32;
            grid = MTLSizeMake((n + 31u) / 32u, 1, 1);
            tg = MTLSizeMake(64, 1, 1);
        }
    } else {
        uint64_t tm64 = ((uint64_t)m + 63u) / 64u;
        uint64_t tn64 = ((uint64_t)n + 63u) / 64u;
        uint64_t blocks64 = tm64 * tn64;
        if (m <= 32u || n <= 64u || blocks64 < 40u) {
            params.tiles_m = (m + 31u) / 32u;
            params.tiles_n = (n + 31u) / 32u;
            pso = set->gemm_32x32;
            grid =
                MTLSizeMake((NSUInteger)params.tiles_m * params.tiles_n, 1, 1);
            tg = MTLSizeMake(128, 1, 1);
        } else {
            params.tiles_m = (uint32_t)tm64;
            params.tiles_n = (uint32_t)tn64;
            pso = set->gemm_64x64;
            grid =
                MTLSizeMake((NSUInteger)params.tiles_m * params.tiles_n, 1, 1);
            tg = MTLSizeMake(128, 1, 1);
        }
    }

    [encoder setComputePipelineState:pso];
    [encoder setBuffer:a_f16 offset:0 atIndex:0];
    [encoder setBuffer:w_u4 offset:0 atIndex:1];
    [encoder setBuffer:scales_f16 offset:0 atIndex:2];
    [encoder setBuffer:zbuf offset:0 atIndex:3];
    [encoder setBuffer:c_f16 offset:0 atIndex:4];
    [encoder setBytes:&params length:sizeof params atIndex:5];
    [encoder dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    return BM_OK;
}

bm_status bm_gpu_qgemm_run(bm_gpu_qgemm *engine, uint32_t m, uint32_t n,
                           uint32_t k, uint32_t group_size, id<MTLBuffer> a_f16,
                           id<MTLBuffer> w_u4, id<MTLBuffer> scales_f16,
                           id<MTLBuffer> zeros_u4, id<MTLBuffer> c_f16,
                           uint64_t *gpu_ns_out)
{
    if (engine == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        bm_status status =
            bm_gpu_qgemm_encode(engine, enc, m, n, k, group_size, a_f16, w_u4,
                                scales_f16, zeros_u4, c_f16);
        [enc endEncoding];
        if (status != BM_OK) {
            return status;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            CFTimeInterval s = cb.GPUStartTime;
            CFTimeInterval e = cb.GPUEndTime;
            *gpu_ns_out = (e > s && s > 0.0) ? (uint64_t)llround((e - s) * 1e9)
                                             : 0u;
        }
    }
    return BM_OK;
}
