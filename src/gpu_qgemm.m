// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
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
    int built;
    id<MTLComputePipelineState> gemv_m1_4r;
    id<MTLComputePipelineState> gemv_mbatch;
    id<MTLComputePipelineState> gemm_8x32;
    id<MTLComputePipelineState> gemm_32x32;
    id<MTLComputePipelineState> gemm_64x64;
} qgemm_pipeline_set;

struct bm_gpu_qgemm {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> dummy_zeros;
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
    "static inline half load_zp(device const uchar *zeros, uint row, uint grp,\n"
    "                           uint ng)\n"
    "{\n"
    "#if QGEMM_HAS_ZEROS\n"
    "    ulong idx = ulong(row) * ulong(ng) + ulong(grp);\n"
    "    uchar b = zeros[idx >> 1];\n"
    "    return half((idx & 1ul) ? ((b >> 4) & 0xFu) : (b & 0xFu));\n"
    "#else\n"
    "    (void)zeros; (void)row; (void)grp; (void)ng;\n"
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
    "// ----------------------------------------------------------------------\n"
    "// 1. Decode M=1 GEMV: 4 rows/sg, 4 sg/tg (16 rows/tg), uint4 (32 w/thread)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void qgemv_m1_4r(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const uchar *wq [[buffer(1)]],\n"
    "    device const half *scales [[buffer(2)]],\n"
    "    device const uchar *zeros [[buffer(3)]],\n"
    "    device half *c [[buffer(4)]],\n"
    "    constant qgemm_params &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row0 = (tgid * 4u + sg) * 4u;\n"
    "    if (row0 >= p.n) {\n"
    "        return;\n"
    "    }\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    uint rows[4];\n"
    "    for (uint r = 0; r < 4u; r++) {\n"
    "        rows[r] = min(row0 + r, p.n - 1u);\n"
    "    }\n"
    "    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    uint chunks = k >> 5;\n"
    "    for (uint idx = simd_id; idx < chunks; idx += 32u) {\n"
    "        uint ko = idx << 5;\n"
    "        uint grp = ko >> QGEMM_GS_SHIFT;\n"
    "        device const half4 *ap = (device const half4 *)(a + ko);\n"
    "        float4 a0 = float4(ap[0]);\n"
    "        float4 a1 = float4(ap[1]);\n"
    "        float4 a2 = float4(ap[2]);\n"
    "        float4 a3 = float4(ap[3]);\n"
    "        float4 a4 = float4(ap[4]);\n"
    "        float4 a5 = float4(ap[5]);\n"
    "        float4 a6 = float4(ap[6]);\n"
    "        float4 a7 = float4(ap[7]);\n"
    "        for (uint r = 0; r < 4u; r++) {\n"
    "            uint rr = rows[r];\n"
    "            uint4 pk = ((device const uint4 *)(wq + ulong(rr) * (k >> 1)))[idx];\n"
    "            half2 s2 = half2(scales[ulong(rr) * ng + grp]);\n"
    "            half2 b2 = half2(-(1024.0h + load_zp(zeros, rr, grp, ng)));\n"
    "            {\n"
    "                UNPACK8_TO_H2(pk.x, b2, s2, q04, q15, q26, q37)\n"
    "                acc[r] += dot(a0, float4(q04.x, q15.x, q26.x, q37.x)) +\n"
    "                          dot(a1, float4(q04.y, q15.y, q26.y, q37.y));\n"
    "            }\n"
    "            {\n"
    "                UNPACK8_TO_H2(pk.y, b2, s2, q04, q15, q26, q37)\n"
    "                acc[r] += dot(a2, float4(q04.x, q15.x, q26.x, q37.x)) +\n"
    "                          dot(a3, float4(q04.y, q15.y, q26.y, q37.y));\n"
    "            }\n"
    "            {\n"
    "                UNPACK8_TO_H2(pk.z, b2, s2, q04, q15, q26, q37)\n"
    "                acc[r] += dot(a4, float4(q04.x, q15.x, q26.x, q37.x)) +\n"
    "                          dot(a5, float4(q04.y, q15.y, q26.y, q37.y));\n"
    "            }\n"
    "            {\n"
    "                UNPACK8_TO_H2(pk.w, b2, s2, q04, q15, q26, q37)\n"
    "                acc[r] += dot(a6, float4(q04.x, q15.x, q26.x, q37.x)) +\n"
    "                          dot(a7, float4(q04.y, q15.y, q26.y, q37.y));\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint r = 0; r < 4u; r++) {\n"
    "        float s = simd_sum(acc[r]);\n"
    "        if (simd_id == 0u && row0 + r < p.n) {\n"
    "            c[row0 + r] = half(s);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 2. Batched Decode M=1..4 GEMV: 1 row/sg, 4 sg/tg, uint2 (16 w/thread)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void qgemv_mbatch(\n"
    "    device const half *a [[buffer(0)]],\n"
    "    device const uchar *wq [[buffer(1)]],\n"
    "    device const half *scales [[buffer(2)]],\n"
    "    device const uchar *zeros [[buffer(3)]],\n"
    "    device half *c [[buffer(4)]],\n"
    "    constant qgemm_params &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row = tgid * 4u + sg;\n"
    "    if (row >= p.n) {\n"
    "        return;\n"
    "    }\n"
    "    uint m = p.m;\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    device const uint2 *wrow = (device const uint2 *)(wq + ulong(row) * (k >> 1));\n"
    "    device const half *srow = scales + ulong(row) * ng;\n"
    "    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    uint chunks = k >> 4;\n"
    "    for (uint idx = simd_id; idx < chunks; idx += 32u) {\n"
    "        uint ko = idx << 4;\n"
    "        uint grp = ko >> QGEMM_GS_SHIFT;\n"
    "        uint2 pk = wrow[idx];\n"
    "        half2 s2 = half2(srow[grp]);\n"
    "        half2 b2 = half2(-(1024.0h + load_zp(zeros, row, grp, ng)));\n"
    "        UNPACK8_TO_H2(pk.x, b2, s2, x04, x15, x26, x37)\n"
    "        float4 w0 = float4(x04.x, x15.x, x26.x, x37.x);\n"
    "        float4 w1 = float4(x04.y, x15.y, x26.y, x37.y);\n"
    "        UNPACK8_TO_H2(pk.y, b2, s2, y04, y15, y26, y37)\n"
    "        float4 w2 = float4(y04.x, y15.x, y26.x, y37.x);\n"
    "        float4 w3 = float4(y04.y, y15.y, y26.y, y37.y);\n"
    "        for (uint mi = 0; mi < m; mi++) {\n"
    "            device const half4 *ap = (device const half4 *)(a + ulong(mi) * k + ko);\n"
    "            acc[mi] += dot(float4(ap[0]), w0) + dot(float4(ap[1]), w1) +\n"
    "                       dot(float4(ap[2]), w2) + dot(float4(ap[3]), w3);\n"
    "        }\n"
    "    }\n"
    "    for (uint mi = 0; mi < m; mi++) {\n"
    "        float s = simd_sum(acc[mi]);\n"
    "        if (simd_id == 0u) {\n"
    "            c[ulong(mi) * p.n + row] = half(s);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 3. Batched Decode M=5..8 MMA: 8x32x32, 2 stages, 64 threads (2 sg)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void qgemm_8x32x32(\n"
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
    "    constexpr uint BM = 8u, BN = 32u, BK = 32u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD;\n"
    "    constexpr uint LDB = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u) / 16u];\n"
    "    threadgroup half *stage = (threadgroup half *)smem_vec;\n"
    "\n"
    "    uint col0 = group * BN;\n"
    "    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    uint r_w = tid >> 1;\n"
    "    uint c_w = (tid & 1u) * 16u;\n"
    "    uint w_row = col0 + r_w;\n"
    "    bool w_in = w_row < p.n;\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    device const uchar *wp = wq + ulong(w_in ? w_row : 0u) * (k >> 1) + (c_w >> 1);\n"
    "    device const half *sp = scales + ulong(w_in ? w_row : 0u) * ng;\n"
    "\n"
    "#define LOAD_8X32_STAGE(k0_v, stg) { \\\n"
    "    if (tid < 32u) { \\\n"
    "        uint ar = tid >> 2; \\\n"
    "        uint ac = (tid & 3u) * 8u; \\\n"
    "        *(threadgroup vec<half, 8> *)((stg) + ar * LDA + ac) = \\\n"
    "            ar < p.m ? *(device const vec<half, 8> *)(a + ulong(ar) * k + (k0_v) + ac) \\\n"
    "                     : vec<half, 8>(0); \\\n"
    "    } \\\n"
    "    threadgroup half *bs_ = (stg) + BM * LDA; \\\n"
    "    if (w_in) { \\\n"
    "        uint grp = (k0_v) >> QGEMM_GS_SHIFT; \\\n"
    "        half2 s2 = half2(sp[grp]); \\\n"
    "        half2 b2 = half2(-(1024.0h + load_zp(zeros, w_row, grp, ng))); \\\n"
    "        uint2 pk = *(device const uint2 *)(wp + ((k0_v) >> 1)); \\\n"
    "        { \\\n"
    "            UNPACK8_TO_H2(pk.x, b2, s2, q04, q15, q26, q37) \\\n"
    "            bs_[(c_w + 0u) * LDB + r_w] = q04.x; bs_[(c_w + 1u) * LDB + r_w] = q15.x; \\\n"
    "            bs_[(c_w + 2u) * LDB + r_w] = q26.x; bs_[(c_w + 3u) * LDB + r_w] = q37.x; \\\n"
    "            bs_[(c_w + 4u) * LDB + r_w] = q04.y; bs_[(c_w + 5u) * LDB + r_w] = q15.y; \\\n"
    "            bs_[(c_w + 6u) * LDB + r_w] = q26.y; bs_[(c_w + 7u) * LDB + r_w] = q37.y; \\\n"
    "        } \\\n"
    "        { \\\n"
    "            UNPACK8_TO_H2(pk.y, b2, s2, q04, q15, q26, q37) \\\n"
    "            bs_[(c_w + 8u) * LDB + r_w] = q04.x; bs_[(c_w + 9u) * LDB + r_w] = q15.x; \\\n"
    "            bs_[(c_w + 10u) * LDB + r_w] = q26.x; bs_[(c_w + 11u) * LDB + r_w] = q37.x; \\\n"
    "            bs_[(c_w + 12u) * LDB + r_w] = q04.y; bs_[(c_w + 13u) * LDB + r_w] = q15.y; \\\n"
    "            bs_[(c_w + 14u) * LDB + r_w] = q26.y; bs_[(c_w + 15u) * LDB + r_w] = q37.y; \\\n"
    "        } \\\n"
    "    } else { \\\n"
    "        for (uint e = 0u; e < 16u; e++) { \\\n"
    "            bs_[(c_w + e) * LDB + r_w] = half(0.0h); \\\n"
    "        } \\\n"
    "    } \\\n"
    "}\n"
    "\n"
    "    LOAD_8X32_STAGE(0u, stage)\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint cur = 0u;\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        uint kn = k0 + BK;\n"
    "        if (kn < k) {\n"
    "            LOAD_8X32_STAGE(kn, stage + (cur ^ 1u) * STAGE)\n"
    "        }\n"
    "        threadgroup const half *as = stage + cur * STAGE;\n"
    "        threadgroup const half *bs = as + BM * LDA + sg * 16u;\n"
    "        for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "            simdgroup_matrix<half, 8, 8> ma, mb0, mb1;\n"
    "            simdgroup_load(ma, as + kk, LDA);\n"
    "            simdgroup_load(mb0, bs + kk * LDB, LDB);\n"
    "            simdgroup_load(mb1, bs + kk * LDB + 8u, LDB);\n"
    "            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);\n"
    "            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);\n"
    "        }\n"
    "        if (kn < k) {\n"
    "            cur ^= 1u;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "#undef LOAD_8X32_STAGE\n"
    "\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    constexpr uint CS = BN + PAD;\n"
    "    simdgroup_store(acc0, cblk + sg * 16u, CS);\n"
    "    simdgroup_store(acc1, cblk + sg * 16u + 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (col0 + BN <= p.n && (p.n & 7u) == 0u) {\n"
    "        for (uint idx = tid; idx < BM * 4u; idx += 64u) {\n"
    "            uint lr = idx >> 2;\n"
    "            uint lc = (idx & 3u) << 3;\n"
    "            if (lr < p.m) {\n"
    "                threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                *(device vec<half, 8> *)(c + ulong(lr) * p.n + col0 + lc) =\n"
    "                    vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                                 half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        for (uint idx = tid; idx < BM * BN; idx += 64u) {\n"
    "            uint lr = idx / BN;\n"
    "            uint lc = idx - lr * BN;\n"
    "            if (lr < p.m && col0 + lc < p.n) {\n"
    "                c[ulong(lr) * p.n + col0 + lc] = half(cblk[lr * CS + lc]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 4. Small/Medium Prefill MMA: 32x32x16, 2 stages, 128 threads (2x2 sg)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void qgemm_32x32x16(\n"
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
    "    for (uint i = 0; i < 2u; i++) {\n"
    "        for (uint j = 0; j < 2u; j++) {\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Threads 0..63 load A (32x16 = 64 half8), threads 64..127 load/unpack Wq.\n"
    "    uint t64 = tid & 63u;\n"
    "    uint r_t = t64 >> 1;\n"
    "    uint c_t = (t64 & 1u) * 8u;\n"
    "    bool is_a = tid < 64u;\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    bool a_in = row0 + r_t < p.m;\n"
    "    bool w_in = col0 + r_t < p.n;\n"
    "    uint w_row = col0 + r_t;\n"
    "    device const half *ap = a + ulong(a_in ? row0 + r_t : 0u) * k + c_t;\n"
    "    device const uchar *wp = wq + ulong(w_in ? w_row : 0u) * (k >> 1) + (c_t >> 1);\n"
    "    device const half *sp = scales + ulong(w_in ? w_row : 0u) * ng;\n"
    "\n"
    "#define LOAD_32X32_STAGE(k0_v, stg) { \\\n"
    "    if (is_a) { \\\n"
    "        *(threadgroup vec<half, 8> *)((stg) + r_t * LDA + c_t) = \\\n"
    "            a_in ? *(device const vec<half, 8> *)(ap + (k0_v)) : vec<half, 8>(0); \\\n"
    "    } else { \\\n"
    "        threadgroup half *bs_ = (stg) + BM * LDA; \\\n"
    "        if (w_in) { \\\n"
    "            uint grp = (k0_v) >> QGEMM_GS_SHIFT; \\\n"
    "            half2 s2 = half2(sp[grp]); \\\n"
    "            half2 b2 = half2(-(1024.0h + load_zp(zeros, w_row, grp, ng))); \\\n"
    "            uint rw = *(device const uint *)(wp + ((k0_v) >> 1)); \\\n"
    "            UNPACK8_TO_H2(rw, b2, s2, q04, q15, q26, q37) \\\n"
    "            bs_[(c_t + 0u) * LDB + r_t] = q04.x; bs_[(c_t + 1u) * LDB + r_t] = q15.x; \\\n"
    "            bs_[(c_t + 2u) * LDB + r_t] = q26.x; bs_[(c_t + 3u) * LDB + r_t] = q37.x; \\\n"
    "            bs_[(c_t + 4u) * LDB + r_t] = q04.y; bs_[(c_t + 5u) * LDB + r_t] = q15.y; \\\n"
    "            bs_[(c_t + 6u) * LDB + r_t] = q26.y; bs_[(c_t + 7u) * LDB + r_t] = q37.y; \\\n"
    "        } else { \\\n"
    "            for (uint e = 0u; e < 8u; e++) { \\\n"
    "                bs_[(c_t + e) * LDB + r_t] = half(0.0h); \\\n"
    "            } \\\n"
    "        } \\\n"
    "    } \\\n"
    "}\n"
    "\n"
    "    LOAD_32X32_STAGE(0u, stage)\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint cur = 0u;\n"
    "    for (uint k0 = 0u; k0 < k; k0 += BK) {\n"
    "        uint kn = k0 + BK;\n"
    "        if (kn < k) {\n"
    "            LOAD_32X32_STAGE(kn, stage + (cur ^ 1u) * STAGE)\n"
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
    "#undef LOAD_32X32_STAGE\n"
    "\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    constexpr uint CS = BN + PAD;\n"
    "    for (uint i = 0; i < 2u; i++) {\n"
    "        for (uint j = 0; j < 2u; j++) {\n"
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
    "// ----------------------------------------------------------------------\n"
    "// 5. Large Prefill Champion: 64x64x16, 2 stages, 2x unrolled, 6-reg MUL\n"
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
    "    simdgroup_multiply_accumulate(acc[3][3], a3, b1, acc[3][3]); \\\n"
    "}\n"
    "\n"
    "kernel void qgemm_64x64x16(\n"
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
    "    constexpr uint BM = 64u, BN = 64u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD;\n"
    "    constexpr uint LDB = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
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
    "    for (uint i = 0; i < 4u; i++) {\n"
    "        for (uint j = 0; j < 4u; j++) {\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    uint r_a = tid >> 1;\n"
    "    uint c_a = (tid & 1u) * 8u;\n"
    "    uint k = p.k;\n"
    "    uint ng = p.ng;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    uint w_row = col0 + r_a;\n"
    "\n"
    "#define STORE_S64(stg) { \\\n"
    "    *(threadgroup vec<half, 8> *)((stg) + r_a * LDA + c_a) = ra; \\\n"
    "    threadgroup half *b_ = (stg) + BM * LDA; \\\n"
    "    b_[(c_a + 0u) * LDB + r_a] = q04.x; b_[(c_a + 1u) * LDB + r_a] = q15.x; \\\n"
    "    b_[(c_a + 2u) * LDB + r_a] = q26.x; b_[(c_a + 3u) * LDB + r_a] = q37.x; \\\n"
    "    b_[(c_a + 4u) * LDB + r_a] = q04.y; b_[(c_a + 5u) * LDB + r_a] = q15.y; \\\n"
    "    b_[(c_a + 6u) * LDB + r_a] = q26.y; b_[(c_a + 7u) * LDB + r_a] = q37.y; \\\n"
    "}\n"
    "#define UNPACK_S64(w) { \\\n"
    "    q04 = (as_type<half2>(((w) & 0x000F000Fu) | 0x64006400u) + b2) * s2; \\\n"
    "    q15 = (as_type<half2>((((w) >> 4) & 0x000F000Fu) | 0x64006400u) + b2) * s2; \\\n"
    "    q26 = (as_type<half2>((((w) >> 8) & 0x000F000Fu) | 0x64006400u) + b2) * s2; \\\n"
    "    q37 = (as_type<half2>((((w) >> 12) & 0x000F000Fu) | 0x64006400u) + b2) * s2; \\\n"
    "}\n"
    "\n"
    "    if (inside_m && inside_n) {\n"
    "        device const half *ap = a + ulong(row0 + r_a) * k + c_a;\n"
    "        device const uchar *wp = wq + ulong(w_row) * (k >> 1) + (c_a >> 1);\n"
    "        device const half *sp = scales + ulong(w_row) * ng;\n"
    "        half2 s2 = half2(sp[0]);\n"
    "        half2 b2 = half2(-(1024.0h + load_zp(zeros, w_row, 0u, ng)));\n"
    "        vec<half, 8> ra = *(device const vec<half, 8> *)(ap);\n"
    "        uint rw = *(device const uint *)(wp);\n"
    "        half2 q04, q15, q26, q37;\n"
    "        UNPACK_S64(rw)\n"
    "        STORE_S64(stage0)\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        uint pairs = k >> 5;\n"
    "        for (uint pr = 0u; pr < pairs; pr++) {\n"
    "            uint k1 = pr * 32u + 16u;\n"
    "            ra = *(device const vec<half, 8> *)(ap + k1);\n"
    "            rw = *(device const uint *)(wp + (k1 >> 1));\n"
    "            UNPACK_S64(rw)\n"
    "            MUL_SLIM_64(stage0 + sg_row * 32u * LDA,\n"
    "                        stage0 + BM * LDA + sg_col * 32u, LDA, LDB)\n"
    "            STORE_S64(stage1)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "            uint k2 = pr * 32u + 32u;\n"
    "            if (k2 < k) {\n"
    "                ra = *(device const vec<half, 8> *)(ap + k2);\n"
    "                rw = *(device const uint *)(wp + (k2 >> 1));\n"
    "                if ((k2 & (QGEMM_GS - 1u)) == 0u) {\n"
    "                    uint grp = k2 >> QGEMM_GS_SHIFT;\n"
    "                    s2 = half2(sp[grp]);\n"
    "                    b2 = half2(-(1024.0h + load_zp(zeros, w_row, grp, ng)));\n"
    "                }\n"
    "                UNPACK_S64(rw)\n"
    "            }\n"
    "            MUL_SLIM_64(stage1 + sg_row * 32u * LDA,\n"
    "                        stage1 + BM * LDA + sg_col * 32u, LDA, LDB)\n"
    "            if (k2 < k) {\n"
    "                STORE_S64(stage0)\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        bool a_in = row0 + r_a < p.m;\n"
    "        bool w_in = w_row < p.n;\n"
    "        device const half *ap = a + ulong(a_in ? row0 + r_a : 0u) * k + c_a;\n"
    "        device const uchar *wp = wq + ulong(w_in ? w_row : 0u) * (k >> 1) + (c_a >> 1);\n"
    "        device const half *sp = scales + ulong(w_in ? w_row : 0u) * ng;\n"
    "        half2 s2 = w_in ? half2(sp[0]) : half2(0.0h);\n"
    "        half2 b2 = w_in ? half2(-(1024.0h + load_zp(zeros, w_row, 0u, ng))) : half2(-1024.0h);\n"
    "        vec<half, 8> ra = a_in ? *(device const vec<half, 8> *)(ap) : vec<half, 8>(0);\n"
    "        uint rw = w_in ? *(device const uint *)(wp) : 0u;\n"
    "        half2 q04, q15, q26, q37;\n"
    "        UNPACK_S64(rw)\n"
    "        if (!w_in) { q04 = q15 = q26 = q37 = half2(0.0h); }\n"
    "        STORE_S64(stage0)\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        uint pairs = k >> 5;\n"
    "        for (uint pr = 0u; pr < pairs; pr++) {\n"
    "            uint k1 = pr * 32u + 16u;\n"
    "            ra = a_in ? *(device const vec<half, 8> *)(ap + k1) : vec<half, 8>(0);\n"
    "            rw = w_in ? *(device const uint *)(wp + (k1 >> 1)) : 0u;\n"
    "            UNPACK_S64(rw)\n"
    "            if (!w_in) { q04 = q15 = q26 = q37 = half2(0.0h); }\n"
    "            MUL_SLIM_64(stage0 + sg_row * 32u * LDA,\n"
    "                        stage0 + BM * LDA + sg_col * 32u, LDA, LDB)\n"
    "            STORE_S64(stage1)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "            uint k2 = pr * 32u + 32u;\n"
    "            if (k2 < k) {\n"
    "                ra = a_in ? *(device const vec<half, 8> *)(ap + k2) : vec<half, 8>(0);\n"
    "                rw = w_in ? *(device const uint *)(wp + (k2 >> 1)) : 0u;\n"
    "                if (w_in && (k2 & (QGEMM_GS - 1u)) == 0u) {\n"
    "                    uint grp = k2 >> QGEMM_GS_SHIFT;\n"
    "                    s2 = half2(sp[grp]);\n"
    "                    b2 = half2(-(1024.0h + load_zp(zeros, w_row, grp, ng)));\n"
    "                }\n"
    "                UNPACK_S64(rw)\n"
    "                if (!w_in) { q04 = q15 = q26 = q37 = half2(0.0h); }\n"
    "            }\n"
    "            MUL_SLIM_64(stage1 + sg_row * 32u * LDA,\n"
    "                        stage1 + BM * LDA + sg_col * 32u, LDA, LDB)\n"
    "            if (k2 < k) {\n"
    "                STORE_S64(stage0)\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#undef STORE_S64\n"
    "#undef UNPACK_S64\n"
    "\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    constexpr uint CS = BN + PAD;\n"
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
    "                *(device vec<half, 8> *)(c + ulong(rb + lr) * p.n + col0 + lc) =\n"
    "                    vec<half, 8>(half(e[0]), half(e[1]), half(e[2]), half(e[3]),\n"
    "                                 half(e[4]), half(e[5]), half(e[6]), half(e[7]));\n"
    "            }\n"
    "        } else if (inside_n) {\n"
    "            for (uint idx = tid; idx < 32u * 16u; idx += 128u) {\n"
    "                uint lr = idx >> 4;\n"
    "                if (rb + lr < p.m) {\n"
    "                    uint lc = (idx & 15u) << 2;\n"
    "                    threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                    *(device packed_half4 *)(c + ulong(rb + lr) * p.n + col0 + lc) =\n"
    "                        packed_half4(half(e[0]), half(e[1]), half(e[2]), half(e[3]));\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            for (uint idx = tid; idx < 32u * BN; idx += 128u) {\n"
    "                uint lr = idx >> 6;\n"
    "                uint lc = idx & 63u;\n"
    "                if (rb + lr < p.m && col0 + lc < p.n) {\n"
    "                    c[ulong(rb + lr) * p.n + col0 + lc] = half(cblk[lr * CS + lc]);\n"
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
    if (set->built) {
        return BM_OK;
    }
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
            return BM_ERR_METAL;
        }
        struct {
            NSString *name;
            id<MTLComputePipelineState> __strong *slot;
        } targets[5] = {
            {@"qgemv_m1_4r", &set->gemv_m1_4r},
            {@"qgemv_mbatch", &set->gemv_mbatch},
            {@"qgemm_8x32x32", &set->gemm_8x32},
            {@"qgemm_32x32x16", &set->gemm_32x32},
            {@"qgemm_64x64x16", &set->gemm_64x64},
        };
        for (int i = 0; i < 5; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:targets[i].name];
            if (fn == nil) {
                set_message(message, message_size,
                            "missing W4A16 Metal kernel function");
                return BM_ERR_METAL;
            }
            id<MTLComputePipelineState> pso =
                [engine->device newComputePipelineStateWithFunction:fn
                                                              error:&error];
            if (pso == nil) {
                set_message(message, message_size,
                            error != nil ? error.localizedDescription.UTF8String
                                         : "Metal failed to create W4A16 PSO");
                return BM_ERR_METAL;
            }
            *(targets[i].slot) = pso;
        }
        set->built = 1;
    }
    return BM_OK;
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
            engine->sets[g][z].gemv_m1_4r = nil;
            engine->sets[g][z].gemv_mbatch = nil;
            engine->sets[g][z].gemm_8x32 = nil;
            engine->sets[g][z].gemm_32x32 = nil;
            engine->sets[g][z].gemm_64x64 = nil;
        }
    }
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

    if (m == 1u && n > 512u) {
        pso = set->gemv_m1_4r;
        grid = MTLSizeMake((n + 15u) / 16u, 1, 1);
        tg = MTLSizeMake(128, 1, 1);
    } else if (m <= 4u) {
        pso = set->gemv_mbatch;
        grid = MTLSizeMake((n + 3u) / 4u, 1, 1);
        tg = MTLSizeMake(128, 1, 1);
    } else if (m <= 8u) {
        pso = set->gemm_8x32;
        grid = MTLSizeMake((n + 31u) / 32u, 1, 1);
        tg = MTLSizeMake(64, 1, 1);
    } else {
        uint64_t tm64 = ((uint64_t)m + 63u) / 64u;
        uint64_t tn64 = ((uint64_t)n + 63u) / 64u;
        uint64_t blocks64 = tm64 * tn64;
        if (m <= 32u || n <= 64u || blocks64 < 40u) {
            params.tiles_m = (m + 31u) / 32u;
            params.tiles_n = (n + 31u) / 32u;
            pso = set->gemm_32x32;
            grid = MTLSizeMake((NSUInteger)params.tiles_m * params.tiles_n, 1, 1);
            tg = MTLSizeMake(128, 1, 1);
        } else {
            params.tiles_m = (uint32_t)tm64;
            params.tiles_n = (uint32_t)tn64;
            pso = set->gemm_64x64;
            grid = MTLSizeMake((NSUInteger)params.tiles_m * params.tiles_n, 1, 1);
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
