// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/bitnet.h>

#define BITNET_GPU_CHUNK_WORDS 4096u // 4096 * 32 = 131,072 k-steps (exact in f32)
#define BITNET_GPU_CHUNK_K (BITNET_GPU_CHUNK_WORDS * 32u)

typedef struct bitnet_gpu_params {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t kw;
    uint32_t tiles_m;
    uint32_t tiles_n;
    uint32_t last_mask;
    uint32_t has_row_scales;
    uint32_t a_align8;
    uint32_t c_align16;
    float w_scale;
} bitnet_gpu_params;

typedef struct bitnet_pipeline_set {
    int built;
    id<MTLComputePipelineState> dec_m1_pop;
    id<MTLComputePipelineState> dec_mb_pop_4r;
    id<MTLComputePipelineState> dec_mb_pop_8r;
    id<MTLComputePipelineState> gemm_8x32;
    id<MTLComputePipelineState> gemm_16x32;
    id<MTLComputePipelineState> gemm_32x32;
    id<MTLComputePipelineState> gemm_64x64;
} bitnet_pipeline_set;

struct bm_gpu_bitnet {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> dummy_scales;
    pthread_mutex_t lock;
    // Indexed by [output_f32 (0|1)][nochunk (0|1)].
    bitnet_pipeline_set sets[2][2];
};

static const char bitnet_metal_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct bitnet_params {\n"
    "    uint m;\n"
    "    uint n;\n"
    "    uint k;\n"
    "    uint kw;\n"
    "    uint tiles_m;\n"
    "    uint tiles_n;\n"
    "    uint last_mask;\n"
    "    uint has_row_scales;\n"
    "    uint a_align8;\n"
    "    uint c_align16;\n"
    "    float w_scale;\n"
    "};\n"
    "\n"
    "#if BITNET_OUT_F32\n"
    "typedef float out_t;\n"
    "typedef float4 out4_t;\n"
    "typedef packed_float4 pout4_t;\n"
    "#else\n"
    "typedef int out_t;\n"
    "typedef int4 out4_t;\n"
    "typedef packed_int4 pout4_t;\n"
    "#endif\n"
    "\n"
    "constant half4 BIT4_LUT[16] = {\n"
    "    half4(0,0,0,0), half4(1,0,0,0), half4(0,1,0,0), half4(1,1,0,0),\n"
    "    half4(0,0,1,0), half4(1,0,1,0), half4(0,1,1,0), half4(1,1,1,0),\n"
    "    half4(0,0,0,1), half4(1,0,0,1), half4(0,1,0,1), half4(1,1,0,1),\n"
    "    half4(0,0,1,1), half4(1,0,1,1), half4(0,1,1,1), half4(1,1,1,1)\n"
    "};\n"
    "\n"
    "static inline out_t format_out(int val, uint row,\n"
    "                               device const float *row_scales,\n"
    "                               constant bitnet_params &p)\n"
    "{\n"
    "#if BITNET_OUT_F32\n"
    "    float sc = (p.has_row_scales != 0u ? row_scales[row] : 1.0f) * p.w_scale;\n"
    "    return float(val) * sc;\n"
    "#else\n"
    "    (void)row; (void)row_scales; (void)p;\n"
    "    return val;\n"
    "#endif\n"
    "}\n"
    "\n"
    "static inline vec<half, 8> load_a8_aligned(device const char *ptr)\n"
    "{\n"
    "    return vec<half, 8>(*(device const vec<char, 8> *)ptr);\n"
    "}\n"
    "\n"
    "static inline vec<half, 8> load_a8_unaligned(device const char *ptr)\n"
    "{\n"
    "    packed_char4 lo = *(device const packed_char4 *)ptr;\n"
    "    packed_char4 hi = *(device const packed_char4 *)(ptr + 4u);\n"
    "    return vec<half, 8>(half(lo[0]), half(lo[1]), half(lo[2]), half(lo[3]),\n"
    "                        half(hi[0]), half(hi[1]), half(hi[2]), half(hi[3]));\n"
    "}\n"
    "\n"
    "static inline vec<half, 8> load_a8_safe(device const char *a, uint row,\n"
    "                                        uint m, uint col, uint stride_k,\n"
    "                                        uint k_lim)\n"
    "{\n"
    "    if (row >= m || col >= k_lim) {\n"
    "        return vec<half, 8>(0.0h);\n"
    "    }\n"
    "    device const char *ptr = a + ulong(row) * stride_k + col;\n"
    "    if (col + 8u <= k_lim) {\n"
    "        return load_a8_unaligned(ptr);\n"
    "    }\n"
    "    vec<half, 8> v(0.0h);\n"
    "    uint rem = k_lim - col;\n"
    "    for (uint i = 0u; i < rem; i++) {\n"
    "        v[i] = half(ptr[i]);\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "\n"
    "static inline ulong load_u64_unaligned(device const char *ptr)\n"
    "{\n"
    "    packed_uchar4 lo = *(device const packed_uchar4 *)ptr;\n"
    "    packed_uchar4 hi = *(device const packed_uchar4 *)(ptr + 4u);\n"
    "    uint u0 = uint(lo[0]) | (uint(lo[1]) << 8) |\n"
    "              (uint(lo[2]) << 16) | (uint(lo[3]) << 24);\n"
    "    uint u1 = uint(hi[0]) | (uint(hi[1]) << 8) |\n"
    "              (uint(hi[2]) << 16) | (uint(hi[3]) << 24);\n"
    "    return ulong(u0) | (ulong(u1) << 32);\n"
    "}\n"
    "\n"
    "static inline ulong transpose8x8(ulong x)\n"
    "{\n"
    "    ulong t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAul;\n"
    "    x ^= t ^ (t << 7);\n"
    "    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCul;\n"
    "    x ^= t ^ (t << 14);\n"
    "    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ul;\n"
    "    x ^= t ^ (t << 28);\n"
    "    return x;\n"
    "}\n"
    "\n"
    "static inline void bitslice32_swar_aligned(device const char *aw,\n"
    "                                           thread uint ap[8])\n"
    "{\n"
    "    ulong q0 = transpose8x8(*(device const ulong *)(aw + 0u));\n"
    "    ulong q1 = transpose8x8(*(device const ulong *)(aw + 8u));\n"
    "    ulong q2 = transpose8x8(*(device const ulong *)(aw + 16u));\n"
    "    ulong q3 = transpose8x8(*(device const ulong *)(aw + 24u));\n"
    "    #pragma unroll\n"
    "    for (uint b = 0u; b < 8u; b++) {\n"
    "        uint s = b << 3;\n"
    "        ap[b] = uint((q0 >> s) & 0xFFul) |\n"
    "                (uint((q1 >> s) & 0xFFul) << 8) |\n"
    "                (uint((q2 >> s) & 0xFFul) << 16) |\n"
    "                (uint((q3 >> s) & 0xFFul) << 24);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void bitslice32_swar_unaligned(device const char *aw,\n"
    "                                             thread uint ap[8])\n"
    "{\n"
    "    ulong q0 = transpose8x8(load_u64_unaligned(aw + 0u));\n"
    "    ulong q1 = transpose8x8(load_u64_unaligned(aw + 8u));\n"
    "    ulong q2 = transpose8x8(load_u64_unaligned(aw + 16u));\n"
    "    ulong q3 = transpose8x8(load_u64_unaligned(aw + 24u));\n"
    "    #pragma unroll\n"
    "    for (uint b = 0u; b < 8u; b++) {\n"
    "        uint s = b << 3;\n"
    "        ap[b] = uint((q0 >> s) & 0xFFul) |\n"
    "                (uint((q1 >> s) & 0xFFul) << 8) |\n"
    "                (uint((q2 >> s) & 0xFFul) << 16) |\n"
    "                (uint((q3 >> s) & 0xFFul) << 24);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline int dot32_pop_a8(uint wp, uint wn, thread const uint ap[8])\n"
    "{\n"
    "    int d = -(int(popcount(ap[7] & wp)) - int(popcount(ap[7] & wn)));\n"
    "    d = (d << 1) + (int(popcount(ap[6] & wp)) - int(popcount(ap[6] & wn)));\n"
    "    d = (d << 1) + (int(popcount(ap[5] & wp)) - int(popcount(ap[5] & wn)));\n"
    "    d = (d << 1) + (int(popcount(ap[4] & wp)) - int(popcount(ap[4] & wn)));\n"
    "    d = (d << 1) + (int(popcount(ap[3] & wp)) - int(popcount(ap[3] & wn)));\n"
    "    d = (d << 1) + (int(popcount(ap[2] & wp)) - int(popcount(ap[2] & wn)));\n"
    "    d = (d << 1) + (int(popcount(ap[1] & wp)) - int(popcount(ap[1] & wn)));\n"
    "    d = (d << 1) + (int(popcount(ap[0] & wp)) - int(popcount(ap[0] & wn)));\n"
    "    return d;\n"
    "}\n"
    "\n"
    "static inline int dot32_pop_a8_2c(uint wp, uint wn, thread const uint ap[8])\n"
    "{\n"
    "    int dp = -int(popcount(ap[7] & wp));\n"
    "    int dn = -int(popcount(ap[7] & wn));\n"
    "    dp = (dp << 1) + int(popcount(ap[6] & wp));\n"
    "    dn = (dn << 1) + int(popcount(ap[6] & wn));\n"
    "    dp = (dp << 1) + int(popcount(ap[5] & wp));\n"
    "    dn = (dn << 1) + int(popcount(ap[5] & wn));\n"
    "    dp = (dp << 1) + int(popcount(ap[4] & wp));\n"
    "    dn = (dn << 1) + int(popcount(ap[4] & wn));\n"
    "    dp = (dp << 1) + int(popcount(ap[3] & wp));\n"
    "    dn = (dn << 1) + int(popcount(ap[3] & wn));\n"
    "    dp = (dp << 1) + int(popcount(ap[2] & wp));\n"
    "    dn = (dn << 1) + int(popcount(ap[2] & wn));\n"
    "    dp = (dp << 1) + int(popcount(ap[1] & wp));\n"
    "    dn = (dn << 1) + int(popcount(ap[1] & wn));\n"
    "    dp = (dp << 1) + int(popcount(ap[0] & wp));\n"
    "    dn = (dn << 1) + int(popcount(ap[0] & wn));\n"
    "    return dp - dn;\n"
    "}\n"
    "\n"
    "static inline int dot32_pop_a4(uint wp, uint wn, thread const uint ap[8])\n"
    "{\n"
    "    int dp = -int(popcount(ap[3] & wp));\n"
    "    int dn = -int(popcount(ap[3] & wn));\n"
    "    dp = (dp << 1) + int(popcount(ap[2] & wp));\n"
    "    dn = (dn << 1) + int(popcount(ap[2] & wn));\n"
    "    dp = (dp << 1) + int(popcount(ap[1] & wp));\n"
    "    dn = (dn << 1) + int(popcount(ap[1] & wn));\n"
    "    dp = (dp << 1) + int(popcount(ap[0] & wp));\n"
    "    dn = (dn << 1) + int(popcount(ap[0] & wn));\n"
    "    return dp - dn;\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 1. Decode M=1 GEMV: 8 rows/sg, 2 sg/tg (16 rows/tg, 64 threads)\n"
    "//    Single base pointer + 4+4 streaming rows minimizes register pressure\n"
    "//    for cold-DRAM latency hiding; SWAR 8x8 transpose + exact popcount.\n"
    "//    Uniform simd_all detects 4-bit sign-extended activations on the fly.\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void bitnet_dec_m1_pop(\n"
    "    device const char *a [[buffer(0)]],\n"
    "    device const uint *w_pos [[buffer(1)]],\n"
    "    device const uint *w_neg [[buffer(2)]],\n"
    "    device const float *row_scales [[buffer(3)]],\n"
    "    device out_t *c [[buffer(4)]],\n"
    "    constant bitnet_params &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row0 = (tgid * 2u + sg) * 8u;\n"
    "    if (row0 >= p.n) {\n"
    "        return;\n"
    "    }\n"
    "    uint kw = p.kw;\n"
    "    uint full_w = p.k >> 5;\n"
    "    uint full_w_32 = full_w & ~31u;\n"
    "    uint rem = p.k & 31u;\n"
    "    bool aligned_a = p.a_align8 != 0u;\n"
    "    bool full_rows = (row0 + 7u < p.n);\n"
    "    device const uint *wp0 = w_pos + ulong(row0) * kw;\n"
    "    device const uint *wn0 = w_neg + ulong(row0) * kw;\n"
    "    uint acc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};\n"
    "    for (uint base = 0u; base < full_w_32; base += 32u) {\n"
    "        uint wi = base + ti;\n"
    "        uint ap[8];\n"
    "        if (aligned_a) {\n"
    "            bitslice32_swar_aligned(a + (wi << 5), ap);\n"
    "        } else {\n"
    "            bitslice32_swar_unaligned(a + (wi << 5), ap);\n"
    "        }\n"
    "        uint diff = (ap[3] ^ ap[4]) | (ap[3] ^ ap[5]) |\n"
    "                    (ap[3] ^ ap[6]) | (ap[3] ^ ap[7]);\n"
    "        bool is4 = simd_all(diff == 0u);\n"
    "        #pragma unroll\n"
    "        for (uint rb = 0u; rb < 8u; rb += 4u) {\n"
    "            uint wp[4], wn[4];\n"
    "            if (full_rows) {\n"
    "                #pragma unroll\n"
    "                for (uint j = 0u; j < 4u; j++) {\n"
    "                    ulong off = ulong(rb + j) * kw + wi;\n"
    "                    wp[j] = wp0[off];\n"
    "                    wn[j] = wn0[off];\n"
    "                }\n"
    "            } else {\n"
    "                #pragma unroll\n"
    "                for (uint j = 0u; j < 4u; j++) {\n"
    "                    ulong rr = ulong(min(row0 + rb + j, p.n - 1u));\n"
    "                    wp[j] = w_pos[rr * kw + wi];\n"
    "                    wn[j] = w_neg[rr * kw + wi];\n"
    "                }\n"
    "            }\n"
    "            if (is4) {\n"
    "                #pragma unroll\n"
    "                for (uint j = 0u; j < 4u; j++) {\n"
    "                    acc[rb + j] += uint(dot32_pop_a4(wp[j], wn[j], ap));\n"
    "                }\n"
    "            } else {\n"
    "                #pragma unroll\n"
    "                for (uint j = 0u; j < 4u; j++) {\n"
    "                    acc[rb + j] += uint(dot32_pop_a8(wp[j], wn[j], ap));\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (full_w_32 < full_w) {\n"
    "        uint wi = full_w_32 + ti;\n"
    "        if (wi < full_w) {\n"
    "            uint ap[8];\n"
    "            if (aligned_a) {\n"
    "                bitslice32_swar_aligned(a + (wi << 5), ap);\n"
    "            } else {\n"
    "                bitslice32_swar_unaligned(a + (wi << 5), ap);\n"
    "            }\n"
    "            #pragma unroll\n"
    "            for (uint r = 0u; r < 8u; r++) {\n"
    "                ulong rr = ulong(min(row0 + r, p.n - 1u));\n"
    "                uint wpr = w_pos[rr * kw + wi];\n"
    "                uint wnr = w_neg[rr * kw + wi];\n"
    "                acc[r] += uint(dot32_pop_a8(wpr, wnr, ap));\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (rem != 0u && ti < rem) {\n"
    "        int av = int(a[(full_w << 5) + ti]);\n"
    "        #pragma unroll\n"
    "        for (uint r = 0u; r < 8u; r++) {\n"
    "            ulong rr = ulong(min(row0 + r, p.n - 1u));\n"
    "            int pv = int((w_pos[rr * kw + full_w] >> ti) & 1u);\n"
    "            int nv = int((w_neg[rr * kw + full_w] >> ti) & 1u);\n"
    "            acc[r] += uint((pv - nv) * av);\n"
    "        }\n"
    "    }\n"
    "    #pragma unroll\n"
    "    for (uint r = 0u; r < 8u; r++) {\n"
    "        int tot = int(simd_sum(acc[r]));\n"
    "        if (ti == 0u && row0 + r < p.n) {\n"
    "            c[row0 + r] = format_out(tot, 0u, row_scales, p);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 2. Batched Decode SWAR Popcount (M=2..4 & skinny/deep-K M=5..8):\n"
    "//    BM=4, 4 sg/tg (128 threads). Collaborative 4 KiB smem bit-slice of A\n"
    "//    amortizes SWAR transpose across 16 (4r) or 32 (8r) weight rows.\n"
    "// ----------------------------------------------------------------------\n"
    "#define DEF_MB_POP_SMEM(NAME, ROWS_SG) \\\n"
    "kernel void NAME( \\\n"
    "    device const char *a [[buffer(0)]], \\\n"
    "    device const uint *w_pos [[buffer(1)]], \\\n"
    "    device const uint *w_neg [[buffer(2)]], \\\n"
    "    device const float *row_scales [[buffer(3)]], \\\n"
    "    device out_t *c [[buffer(4)]], \\\n"
    "    constant bitnet_params &p [[buffer(5)]], \\\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], \\\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]], \\\n"
    "    ushort ti [[thread_index_in_simdgroup]]) \\\n"
    "{ \\\n"
    "    threadgroup uint smem_ap[4][8][32]; \\\n"
    "    threadgroup uint smem_a4[4]; \\\n"
    "    uint m0 = tgid.y * 4u; \\\n"
    "    uint bm = min(4u, p.m - m0); \\\n"
    "    uint row0 = (tgid.x * 4u + sg) * (ROWS_SG); \\\n"
    "    uint k = p.k, kw = p.kw; \\\n"
    "    uint full_w = k >> 5; \\\n"
    "    uint rem = k & 31u; \\\n"
    "    bool aligned_a = (p.a_align8 != 0u) && ((k & 7u) == 0u); \\\n"
    "    bool full_rows = (row0 + (ROWS_SG) <= p.n); \\\n"
    "    device const uint *wp0 = w_pos + ulong(min(row0, p.n - 1u)) * kw; \\\n"
    "    device const uint *wn0 = w_neg + ulong(min(row0, p.n - 1u)) * kw; \\\n"
    "    uint acc[ROWS_SG][4]; \\\n"
    "    _Pragma(\"unroll\") \\\n"
    "    for (uint r = 0u; r < (ROWS_SG); r++) { \\\n"
    "        _Pragma(\"unroll\") \\\n"
    "        for (uint mi = 0u; mi < 4u; mi++) { \\\n"
    "            acc[r][mi] = 0u; \\\n"
    "        } \\\n"
    "    } \\\n"
    "    for (uint base = 0u; base < full_w; base += 32u) { \\\n"
    "        uint wi = base + ti; \\\n"
    "        for (uint mi = sg; mi < bm; mi += 4u) { \\\n"
    "            uint ap_s[8]; \\\n"
    "            if (wi < full_w) { \\\n"
    "                device const char *aptr = a + ulong(m0 + mi) * k + (wi << 5); \\\n"
    "                if (aligned_a) { \\\n"
    "                    bitslice32_swar_aligned(aptr, ap_s); \\\n"
    "                } else { \\\n"
    "                    bitslice32_swar_unaligned(aptr, ap_s); \\\n"
    "                } \\\n"
    "            } else { \\\n"
    "                _Pragma(\"unroll\") \\\n"
    "                for (uint b = 0u; b < 8u; b++) { ap_s[b] = 0u; } \\\n"
    "            } \\\n"
    "            _Pragma(\"unroll\") \\\n"
    "            for (uint b = 0u; b < 8u; b++) { smem_ap[mi][b][ti] = ap_s[b]; } \\\n"
    "            uint diff = (ap_s[3] ^ ap_s[4]) | (ap_s[3] ^ ap_s[5]) | \\\n"
    "                        (ap_s[3] ^ ap_s[6]) | (ap_s[3] ^ ap_s[7]); \\\n"
    "            uint is4 = simd_all(diff == 0u) ? 1u : 0u; \\\n"
    "            if (ti == 0u) { smem_a4[mi] = is4; } \\\n"
    "        } \\\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        if (wi < full_w && row0 < p.n) { \\\n"
    "            uint wp[ROWS_SG], wn[ROWS_SG]; \\\n"
    "            if (full_rows) { \\\n"
    "                _Pragma(\"unroll\") \\\n"
    "                for (uint r = 0u; r < (ROWS_SG); r++) { \\\n"
    "                    ulong off = ulong(r) * kw + wi; \\\n"
    "                    wp[r] = wp0[off]; \\\n"
    "                    wn[r] = wn0[off]; \\\n"
    "                } \\\n"
    "            } else { \\\n"
    "                _Pragma(\"unroll\") \\\n"
    "                for (uint r = 0u; r < (ROWS_SG); r++) { \\\n"
    "                    ulong rr = ulong(min(row0 + r, p.n - 1u)); \\\n"
    "                    wp[r] = w_pos[rr * kw + wi]; \\\n"
    "                    wn[r] = w_neg[rr * kw + wi]; \\\n"
    "                } \\\n"
    "            } \\\n"
    "            for (uint mi = 0u; mi < bm; mi++) { \\\n"
    "                uint ap[8]; \\\n"
    "                if (smem_a4[mi] != 0u) { \\\n"
    "                    ap[0] = smem_ap[mi][0][ti]; ap[1] = smem_ap[mi][1][ti]; \\\n"
    "                    ap[2] = smem_ap[mi][2][ti]; ap[3] = smem_ap[mi][3][ti]; \\\n"
    "                    _Pragma(\"unroll\") \\\n"
    "                    for (uint r = 0u; r < (ROWS_SG); r++) { \\\n"
    "                        acc[r][mi] += uint(dot32_pop_a4(wp[r], wn[r], ap)); \\\n"
    "                    } \\\n"
    "                } else { \\\n"
    "                    _Pragma(\"unroll\") \\\n"
    "                    for (uint b = 0u; b < 8u; b++) { ap[b] = smem_ap[mi][b][ti]; } \\\n"
    "                    _Pragma(\"unroll\") \\\n"
    "                    for (uint r = 0u; r < (ROWS_SG); r++) { \\\n"
    "                        acc[r][mi] += uint(dot32_pop_a8_2c(wp[r], wn[r], ap)); \\\n"
    "                    } \\\n"
    "                } \\\n"
    "            } \\\n"
    "        } \\\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "    } \\\n"
    "    if (rem != 0u && ti < rem && row0 < p.n) { \\\n"
    "        uint ko = (full_w << 5) + ti; \\\n"
    "        int tv[ROWS_SG]; \\\n"
    "        _Pragma(\"unroll\") \\\n"
    "        for (uint r = 0u; r < (ROWS_SG); r++) { \\\n"
    "            ulong rr = ulong(min(row0 + r, p.n - 1u)); \\\n"
    "            tv[r] = int((w_pos[rr * kw + full_w] >> ti) & 1u) - \\\n"
    "                    int((w_neg[rr * kw + full_w] >> ti) & 1u); \\\n"
    "        } \\\n"
    "        for (uint mi = 0u; mi < bm; mi++) { \\\n"
    "            int av = int(a[ulong(m0 + mi) * k + ko]); \\\n"
    "            _Pragma(\"unroll\") \\\n"
    "            for (uint r = 0u; r < (ROWS_SG); r++) { \\\n"
    "                acc[r][mi] += uint(tv[r] * av); \\\n"
    "            } \\\n"
    "        } \\\n"
    "    } \\\n"
    "    if (row0 < p.n) { \\\n"
    "        for (uint mi = 0u; mi < bm; mi++) { \\\n"
    "            _Pragma(\"unroll\") \\\n"
    "            for (uint r = 0u; r < (ROWS_SG); r++) { \\\n"
    "                int tot = int(simd_sum(acc[r][mi])); \\\n"
    "                if (ti == 0u && row0 + r < p.n) { \\\n"
    "                    c[ulong(m0 + mi) * p.n + row0 + r] = \\\n"
    "                        format_out(tot, m0 + mi, row_scales, p); \\\n"
    "                } \\\n"
    "            } \\\n"
    "        } \\\n"
    "    } \\\n"
    "}\n"
    "\n"
    "DEF_MB_POP_SMEM(bitnet_dec_mb_pop_4r, 4u)\n"
    "DEF_MB_POP_SMEM(bitnet_dec_mb_pop_8r, 8u)\n"
    "#undef DEF_MB_POP_SMEM\n"
    "\n"
    "// Helper macros to unpack 8, 16, or 32 weights from 2-bit planes into threadgroup B.\n"
    "#define UNPACK_W8_TO_B(b_dst, ldb, c_off, r_idx, wp8, wn8) { \\\n"
    "    half4 w0_ = BIT4_LUT[(wp8) & 15u] - BIT4_LUT[(wn8) & 15u]; \\\n"
    "    half4 w1_ = BIT4_LUT[((wp8) >> 4) & 15u] - BIT4_LUT[((wn8) >> 4) & 15u]; \\\n"
    "    (b_dst)[((c_off) + 0u) * (ldb) + (r_idx)] = w0_.x; \\\n"
    "    (b_dst)[((c_off) + 1u) * (ldb) + (r_idx)] = w0_.y; \\\n"
    "    (b_dst)[((c_off) + 2u) * (ldb) + (r_idx)] = w0_.z; \\\n"
    "    (b_dst)[((c_off) + 3u) * (ldb) + (r_idx)] = w0_.w; \\\n"
    "    (b_dst)[((c_off) + 4u) * (ldb) + (r_idx)] = w1_.x; \\\n"
    "    (b_dst)[((c_off) + 5u) * (ldb) + (r_idx)] = w1_.y; \\\n"
    "    (b_dst)[((c_off) + 6u) * (ldb) + (r_idx)] = w1_.z; \\\n"
    "    (b_dst)[((c_off) + 7u) * (ldb) + (r_idx)] = w1_.w; }\n"
    "\n"
    "#define UNPACK_W16_LUT_TO_B(b_dst, ldb, c_off, r_idx, wp16, wn16) { \\\n"
    "    half4 w0_ = BIT4_LUT[((wp16) >> 0)  & 15u] - BIT4_LUT[((wn16) >> 0)  & 15u]; \\\n"
    "    half4 w1_ = BIT4_LUT[((wp16) >> 4)  & 15u] - BIT4_LUT[((wn16) >> 4)  & 15u]; \\\n"
    "    half4 w2_ = BIT4_LUT[((wp16) >> 8)  & 15u] - BIT4_LUT[((wn16) >> 8)  & 15u]; \\\n"
    "    half4 w3_ = BIT4_LUT[((wp16) >> 12) & 15u] - BIT4_LUT[((wn16) >> 12) & 15u]; \\\n"
    "    (b_dst)[((c_off) + 0u)  * (ldb) + (r_idx)] = w0_.x; \\\n"
    "    (b_dst)[((c_off) + 1u)  * (ldb) + (r_idx)] = w0_.y; \\\n"
    "    (b_dst)[((c_off) + 2u)  * (ldb) + (r_idx)] = w0_.z; \\\n"
    "    (b_dst)[((c_off) + 3u)  * (ldb) + (r_idx)] = w0_.w; \\\n"
    "    (b_dst)[((c_off) + 4u)  * (ldb) + (r_idx)] = w1_.x; \\\n"
    "    (b_dst)[((c_off) + 5u)  * (ldb) + (r_idx)] = w1_.y; \\\n"
    "    (b_dst)[((c_off) + 6u)  * (ldb) + (r_idx)] = w1_.z; \\\n"
    "    (b_dst)[((c_off) + 7u)  * (ldb) + (r_idx)] = w1_.w; \\\n"
    "    (b_dst)[((c_off) + 8u)  * (ldb) + (r_idx)] = w2_.x; \\\n"
    "    (b_dst)[((c_off) + 9u)  * (ldb) + (r_idx)] = w2_.y; \\\n"
    "    (b_dst)[((c_off) + 10u) * (ldb) + (r_idx)] = w2_.z; \\\n"
    "    (b_dst)[((c_off) + 11u) * (ldb) + (r_idx)] = w2_.w; \\\n"
    "    (b_dst)[((c_off) + 12u) * (ldb) + (r_idx)] = w3_.x; \\\n"
    "    (b_dst)[((c_off) + 13u) * (ldb) + (r_idx)] = w3_.y; \\\n"
    "    (b_dst)[((c_off) + 14u) * (ldb) + (r_idx)] = w3_.z; \\\n"
    "    (b_dst)[((c_off) + 15u) * (ldb) + (r_idx)] = w3_.w; }\n"
    "\n"
    "#define UNPACK_W32_LUT_TO_B(b_dst, ldb, r_idx, wp32, wn32) { \\\n"
    "    UNPACK_W16_LUT_TO_B((b_dst), (ldb), 0u, (r_idx), (wp32), (wn32)) \\\n"
    "    UNPACK_W16_LUT_TO_B((b_dst), (ldb), 16u, (r_idx), (wp32) >> 16, (wn32) >> 16) }\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 3. Batched Decode MMA (M = 5..8 wide-N, M = 9..16 N < 8192):\n"
    "//    8x32x32, 1-buffered (3.2 KiB smem), 32 threads (1 sg).\n"
    "//    Each thread owns 1 unique row of B (zero duplicate word loads) and\n"
    "//    syncs via simdgroup_barrier for maximum occupancy.\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void bitnet_gemm_8x32x32(\n"
    "    device const char *a [[buffer(0)]],\n"
    "    device const uint *w_pos [[buffer(1)]],\n"
    "    device const uint *w_neg [[buffer(2)]],\n"
    "    device const float *row_scales [[buffer(3)]],\n"
    "    device out_t *c [[buffer(4)]],\n"
    "    constant bitnet_params &p [[buffer(5)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 8u, BN = 32u, BK = 32u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage = (threadgroup half *)smem_vec;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "\n"
    "    uint row0 = tgid.y * BM;\n"
    "    uint col0 = tgid.x * BN;\n"
    "    uint ar = tid >> 2, ac = (tid & 3u) * 8u;\n"
    "    uint w_row = col0 + tid;\n"
    "    bool w_in = w_row < p.n;\n"
    "    uint k = p.k, kw = p.kw;\n"
    "    bool aligned_a = (p.a_align8 != 0u) && ((k & 7u) == 0u);\n"
    "    device const uint *wpp = w_pos + ulong(w_in ? w_row : 0u) * kw;\n"
    "    device const uint *wnp = w_neg + ulong(w_in ? w_row : 0u) * kw;\n"
    "\n"
    "#if !BITNET_NOCHUNK\n"
    "    uint4 acc_u[2] = {uint4(0u), uint4(0u)};\n"
    "    for (uint k_chunk = 0u; k_chunk < k; k_chunk += 131072u) {\n"
    "        uint k_end = min(k_chunk + 131072u, k);\n"
    "#else\n"
    "    {\n"
    "        uint k_chunk = 0u;\n"
    "        uint k_end = k;\n"
    "#endif\n"
    "        simdgroup_matrix<float, 8, 8> acc[4];\n"
    "        for (uint j = 0u; j < 4u; j++) {\n"
    "            acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        }\n"
    "        for (uint k0 = k_chunk; k0 < k_end; k0 += BK) {\n"
    "            vec<half, 8> av;\n"
    "            if (aligned_a && (row0 + ar < p.m) && (k0 + 32u <= k_end)) {\n"
    "                av = load_a8_aligned(a + ulong(row0 + ar) * k + k0 + ac);\n"
    "            } else {\n"
    "                av = load_a8_safe(a, row0 + ar, p.m, k0 + ac, k, k_end);\n"
    "            }\n"
    "            *(threadgroup vec<half, 8> *)(stage + ar * LDA + ac) = av;\n"
    "            uint wi = k0 >> 5;\n"
    "            uint wpv = 0u, wnv = 0u;\n"
    "            if (w_in && wi < kw) {\n"
    "                wpv = wpp[wi];\n"
    "                wnv = wnp[wi];\n"
    "                if (wi + 1u == kw) {\n"
    "                    wpv &= p.last_mask;\n"
    "                    wnv &= p.last_mask;\n"
    "                }\n"
    "            }\n"
    "            UNPACK_W32_LUT_TO_B(stage + BM * LDA, LDB, tid, wpv, wnv)\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            threadgroup const half *as = stage;\n"
    "            threadgroup const half *bs = stage + BM * LDA;\n"
    "            #pragma unroll\n"
    "            for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "                simdgroup_matrix<half, 8, 8> ma;\n"
    "                simdgroup_load(ma, as + kk, LDA);\n"
    "                #pragma unroll\n"
    "                for (uint j = 0u; j < 4u; j++) {\n"
    "                    simdgroup_matrix<half, 8, 8> mb;\n"
    "                    simdgroup_load(mb, bs + kk * LDB + j * 8u, LDB);\n"
    "                    simdgroup_multiply_accumulate(acc[j], ma, mb, acc[j]);\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        for (uint j = 0u; j < 4u; j++) {\n"
    "            simdgroup_store(acc[j], cblk + j * 8u, CS);\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#if !BITNET_NOCHUNK\n"
    "        for (uint v = 0u; v < 2u; v++) {\n"
    "            uint idx = tid + v * 32u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            threadgroup const float *e = cblk + lr * CS + lc;\n"
    "            acc_u[v] += uint4(uint(int(e[0])), uint(int(e[1])),\n"
    "                              uint(int(e[2])), uint(int(e[3])));\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint v = 0u; v < 2u; v++) {\n"
    "        uint idx = tid + v * 32u;\n"
    "        uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "        if (row0 + lr < p.m) {\n"
    "            int4 iv = int4(acc_u[v]);\n"
    "            for (uint u = 0u; u < 4u; u++) {\n"
    "                if (col0 + lc + u < p.n) {\n"
    "                    c[ulong(row0 + lr) * p.n + col0 + lc + u] =\n"
    "                        format_out(iv[u], row0 + lr, row_scales, p);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#else\n"
    "    }\n"
    "    if (row0 + BM <= p.m && col0 + BN <= p.n) {\n"
    "        for (uint v = 0u; v < 2u; v++) {\n"
    "            uint idx = tid + v * 32u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            threadgroup const float *e = cblk + lr * CS + lc;\n"
    "#if BITNET_OUT_F32\n"
    "            float sc = (p.has_row_scales != 0u ? row_scales[row0 + lr] : 1.0f) * p.w_scale;\n"
    "            out4_t ov = float4(e[0], e[1], e[2], e[3]) * sc;\n"
    "#else\n"
    "            out4_t ov = int4(int(e[0]), int(e[1]), int(e[2]), int(e[3]));\n"
    "#endif\n"
    "            *(device pout4_t *)(c + ulong(row0 + lr) * p.n + col0 + lc) = pout4_t(ov);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint v = 0u; v < 2u; v++) {\n"
    "            uint idx = tid + v * 32u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            if (row0 + lr < p.m) {\n"
    "                threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                for (uint u = 0u; u < 4u; u++) {\n"
    "                    if (col0 + lc + u < p.n) {\n"
    "                        c[ulong(row0 + lr) * p.n + col0 + lc + u] =\n"
    "                            format_out(int(e[u]), row0 + lr, row_scales, p);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#endif\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 4. Batched Decode MMA (M = 9..16, N >= 8192):\n"
    "//    16x32x32, 1-buffered (3.8 KiB smem), 32 threads (1 sg).\n"
    "//    Each thread loads 1 unique weight word reused across all 16 rows of A.\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void bitnet_gemm_16x32x32(\n"
    "    device const char *a [[buffer(0)]],\n"
    "    device const uint *w_pos [[buffer(1)]],\n"
    "    device const uint *w_neg [[buffer(2)]],\n"
    "    device const float *row_scales [[buffer(3)]],\n"
    "    device out_t *c [[buffer(4)]],\n"
    "    constant bitnet_params &p [[buffer(5)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 16u, BN = 32u, BK = 32u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage = (threadgroup half *)smem_vec;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "\n"
    "    uint row0 = tgid.y * BM;\n"
    "    uint col0 = tgid.x * BN;\n"
    "    uint ar = tid >> 2, ac = (tid & 3u) * 8u;\n"
    "    uint w_row = col0 + tid;\n"
    "    bool w_in = w_row < p.n;\n"
    "    uint k = p.k, kw = p.kw;\n"
    "    bool aligned_a = (p.a_align8 != 0u) && ((k & 7u) == 0u);\n"
    "    device const uint *wpp = w_pos + ulong(w_in ? w_row : 0u) * kw;\n"
    "    device const uint *wnp = w_neg + ulong(w_in ? w_row : 0u) * kw;\n"
    "\n"
    "#if !BITNET_NOCHUNK\n"
    "    uint4 acc_u[4] = {uint4(0u), uint4(0u), uint4(0u), uint4(0u)};\n"
    "    for (uint k_chunk = 0u; k_chunk < k; k_chunk += 131072u) {\n"
    "        uint k_end = min(k_chunk + 131072u, k);\n"
    "#else\n"
    "    {\n"
    "        uint k_chunk = 0u;\n"
    "        uint k_end = k;\n"
    "#endif\n"
    "        simdgroup_matrix<float, 8, 8> acc[2][4];\n"
    "        for (uint i = 0u; i < 2u; i++) {\n"
    "            for (uint j = 0u; j < 4u; j++) {\n"
    "                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            }\n"
    "        }\n"
    "        for (uint k0 = k_chunk; k0 < k_end; k0 += BK) {\n"
    "            vec<half, 8> av0, av1;\n"
    "            if (aligned_a && (row0 + ar + 8u < p.m) && (k0 + 32u <= k_end)) {\n"
    "                av0 = load_a8_aligned(a + ulong(row0 + ar) * k + k0 + ac);\n"
    "                av1 = load_a8_aligned(a + ulong(row0 + ar + 8u) * k + k0 + ac);\n"
    "            } else {\n"
    "                av0 = load_a8_safe(a, row0 + ar, p.m, k0 + ac, k, k_end);\n"
    "                av1 = load_a8_safe(a, row0 + ar + 8u, p.m, k0 + ac, k, k_end);\n"
    "            }\n"
    "            *(threadgroup vec<half, 8> *)(stage + ar * LDA + ac) = av0;\n"
    "            *(threadgroup vec<half, 8> *)(stage + (ar + 8u) * LDA + ac) = av1;\n"
    "            uint wi = k0 >> 5;\n"
    "            uint wpv = 0u, wnv = 0u;\n"
    "            if (w_in && wi < kw) {\n"
    "                wpv = wpp[wi];\n"
    "                wnv = wnp[wi];\n"
    "                if (wi + 1u == kw) {\n"
    "                    wpv &= p.last_mask;\n"
    "                    wnv &= p.last_mask;\n"
    "                }\n"
    "            }\n"
    "            UNPACK_W32_LUT_TO_B(stage + BM * LDA, LDB, tid, wpv, wnv)\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            threadgroup const half *as = stage;\n"
    "            threadgroup const half *bs = stage + BM * LDA;\n"
    "            #pragma unroll\n"
    "            for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "                simdgroup_matrix<half, 8, 8> ma0, ma1;\n"
    "                simdgroup_load(ma0, as + kk, LDA);\n"
    "                simdgroup_load(ma1, as + 8u * LDA + kk, LDA);\n"
    "                #pragma unroll\n"
    "                for (uint j = 0u; j < 4u; j++) {\n"
    "                    simdgroup_matrix<half, 8, 8> mb;\n"
    "                    simdgroup_load(mb, bs + kk * LDB + j * 8u, LDB);\n"
    "                    simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);\n"
    "                    simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        for (uint i = 0u; i < 2u; i++) {\n"
    "            for (uint j = 0u; j < 4u; j++) {\n"
    "                simdgroup_store(acc[i][j], cblk + (i * 8u) * CS + j * 8u, CS);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#if !BITNET_NOCHUNK\n"
    "        for (uint v = 0u; v < 4u; v++) {\n"
    "            uint idx = tid + v * 32u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            threadgroup const float *e = cblk + lr * CS + lc;\n"
    "            acc_u[v] += uint4(uint(int(e[0])), uint(int(e[1])),\n"
    "                              uint(int(e[2])), uint(int(e[3])));\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint v = 0u; v < 4u; v++) {\n"
    "        uint idx = tid + v * 32u;\n"
    "        uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "        if (row0 + lr < p.m) {\n"
    "            int4 iv = int4(acc_u[v]);\n"
    "            for (uint u = 0u; u < 4u; u++) {\n"
    "                if (col0 + lc + u < p.n) {\n"
    "                    c[ulong(row0 + lr) * p.n + col0 + lc + u] =\n"
    "                        format_out(iv[u], row0 + lr, row_scales, p);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#else\n"
    "    }\n"
    "    if (row0 + BM <= p.m && col0 + BN <= p.n) {\n"
    "        for (uint v = 0u; v < 4u; v++) {\n"
    "            uint idx = tid + v * 32u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            threadgroup const float *e = cblk + lr * CS + lc;\n"
    "#if BITNET_OUT_F32\n"
    "            float sc = (p.has_row_scales != 0u ? row_scales[row0 + lr] : 1.0f) * p.w_scale;\n"
    "            out4_t ov = float4(e[0], e[1], e[2], e[3]) * sc;\n"
    "#else\n"
    "            out4_t ov = int4(int(e[0]), int(e[1]), int(e[2]), int(e[3]));\n"
    "#endif\n"
    "            *(device pout4_t *)(c + ulong(row0 + lr) * p.n + col0 + lc) = pout4_t(ov);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint v = 0u; v < 4u; v++) {\n"
    "            uint idx = tid + v * 32u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            if (row0 + lr < p.m) {\n"
    "                threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                for (uint u = 0u; u < 4u; u++) {\n"
    "                    if (col0 + lc + u < p.n) {\n"
    "                        c[ulong(row0 + lr) * p.n + col0 + lc + u] =\n"
    "                            format_out(int(e[u]), row0 + lr, row_scales, p);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#endif\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 5. Small/Medium Prefill MMA: 32x32x32, 2 stages, 128 threads (2x2 sg)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void bitnet_gemm_32x32x32(\n"
    "    device const char *a [[buffer(0)]],\n"
    "    device const uint *w_pos [[buffer(1)]],\n"
    "    device const uint *w_neg [[buffer(2)]],\n"
    "    device const float *row_scales [[buffer(3)]],\n"
    "    device out_t *c [[buffer(4)]],\n"
    "    constant bitnet_params &p [[buffer(5)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 32u, BN = 32u, BK = 32u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage = (threadgroup half *)smem_vec;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "\n"
    "    uint span = 4u * p.tiles_n;\n"
    "    uint band = group / span;\n"
    "    uint first = band * 4u;\n"
    "    uint rows = min(4u, p.tiles_m - first);\n"
    "    uint within = group - band * span;\n"
    "    uint row0 = (first + within % rows) * BM;\n"
    "    uint col0 = (within / rows) * BN;\n"
    "\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    uint ar = tid >> 2, ac = (tid & 3u) * 8u;\n"
    "    uint r_w = (tid & 63u) >> 1, c_off = (tid & 1u) * 16u;\n"
    "    uint k = p.k, kw = p.kw;\n"
    "    bool aligned_a = (p.a_align8 != 0u) && ((k & 7u) == 0u);\n"
    "    uint w_row = col0 + r_w;\n"
    "    bool w_in = (tid < 64u) && (w_row < p.n);\n"
    "    device const uint *wpp = w_pos + ulong(w_in ? w_row : 0u) * kw;\n"
    "    device const uint *wnp = w_neg + ulong(w_in ? w_row : 0u) * kw;\n"
    "\n"
    "#if !BITNET_NOCHUNK\n"
    "    uint4 acc_u[2] = {uint4(0u), uint4(0u)};\n"
    "    for (uint k_chunk = 0u; k_chunk < k; k_chunk += 131072u) {\n"
    "        uint k_end = min(k_chunk + 131072u, k);\n"
    "#else\n"
    "    {\n"
    "        uint k_chunk = 0u;\n"
    "        uint k_end = k;\n"
    "#endif\n"
    "        simdgroup_matrix<float, 8, 8> acc[2][2];\n"
    "        for (uint i = 0u; i < 2u; i++)\n"
    "            for (uint j = 0u; j < 2u; j++)\n"
    "                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        uint cur = 0u;\n"
    "#define LOAD_32X32(k0_v, stg) { \\\n"
    "    vec<half, 8> av_; \\\n"
    "    if (aligned_a && (row0 + ar < p.m) && ((k0_v) + 32u <= k_end)) { \\\n"
    "        av_ = load_a8_aligned(a + ulong(row0 + ar) * k + (k0_v) + ac); \\\n"
    "    } else { \\\n"
    "        av_ = load_a8_safe(a, row0 + ar, p.m, (k0_v) + ac, k, k_end); \\\n"
    "    } \\\n"
    "    *(threadgroup vec<half, 8> *)((stg) + ar * LDA + ac) = av_; \\\n"
    "    if (tid < 64u) { \\\n"
    "        threadgroup half *bs_ = (stg) + BM * LDA; \\\n"
    "        uint wi_ = (k0_v) >> 5; \\\n"
    "        uint wpv_ = 0u, wnv_ = 0u; \\\n"
    "        if (w_in && wi_ < kw) { \\\n"
    "            wpv_ = wpp[wi_]; wnv_ = wnp[wi_]; \\\n"
    "            if (wi_ + 1u == kw) { wpv_ &= p.last_mask; wnv_ &= p.last_mask; } \\\n"
    "            wpv_ >>= c_off; wnv_ >>= c_off; \\\n"
    "        } \\\n"
    "        UNPACK_W16_LUT_TO_B(bs_, LDB, c_off, r_w, wpv_, wnv_) \\\n"
    "    } }\n"
    "        LOAD_32X32(k_chunk, stage)\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint k0 = k_chunk; k0 < k_end; k0 += BK) {\n"
    "            uint kn = k0 + BK;\n"
    "            if (kn < k_end) {\n"
    "                LOAD_32X32(kn, stage + (cur ^ 1u) * STAGE)\n"
    "            }\n"
    "            threadgroup const half *as = stage + cur * STAGE + sg_row * 16u * LDA;\n"
    "            threadgroup const half *bs = stage + cur * STAGE + BM * LDA + sg_col * 16u;\n"
    "            #pragma unroll\n"
    "            for (uint kk = 0u; kk < BK; kk += 8u) {\n"
    "                simdgroup_matrix<half, 8, 8> ma0, ma1, mb0, mb1;\n"
    "                simdgroup_load(ma0, as + kk, LDA);\n"
    "                simdgroup_load(ma1, as + 8u * LDA + kk, LDA);\n"
    "                simdgroup_load(mb0, bs + kk * LDB, LDB);\n"
    "                simdgroup_load(mb1, bs + kk * LDB + 8u, LDB);\n"
    "                simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);\n"
    "                simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);\n"
    "                simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);\n"
    "                simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);\n"
    "            }\n"
    "            if (kn < k_end) {\n"
    "                cur ^= 1u;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "#undef LOAD_32X32\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = 0u; i < 2u; i++) {\n"
    "            for (uint j = 0u; j < 2u; j++) {\n"
    "                simdgroup_store(acc[i][j],\n"
    "                                cblk + (sg_row * 16u + i * 8u) * CS + sg_col * 16u + j * 8u,\n"
    "                                CS);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#if !BITNET_NOCHUNK\n"
    "        for (uint v = 0u; v < 2u; v++) {\n"
    "            uint idx = tid + v * 128u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            threadgroup const float *e = cblk + lr * CS + lc;\n"
    "            acc_u[v] += uint4(uint(int(e[0])), uint(int(e[1])), uint(int(e[2])), uint(int(e[3])));\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint v = 0u; v < 2u; v++) {\n"
    "        uint idx = tid + v * 128u;\n"
    "        uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "        if (row0 + lr < p.m) {\n"
    "            int4 iv = int4(acc_u[v]);\n"
    "            for (uint u = 0u; u < 4u; u++) {\n"
    "                if (col0 + lc + u < p.n) {\n"
    "                    c[ulong(row0 + lr) * p.n + col0 + lc + u] =\n"
    "                        format_out(iv[u], row0 + lr, row_scales, p);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#else\n"
    "    }\n"
    "    if (row0 + BM <= p.m && col0 + BN <= p.n) {\n"
    "        for (uint v = 0u; v < 2u; v++) {\n"
    "            uint idx = tid + v * 128u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            threadgroup const float *e = cblk + lr * CS + lc;\n"
    "#if BITNET_OUT_F32\n"
    "            float sc = (p.has_row_scales != 0u ? row_scales[row0 + lr] : 1.0f) * p.w_scale;\n"
    "            out4_t ov = float4(e[0], e[1], e[2], e[3]) * sc;\n"
    "#else\n"
    "            out4_t ov = int4(int(e[0]), int(e[1]), int(e[2]), int(e[3]));\n"
    "#endif\n"
    "            *(device pout4_t *)(c + ulong(row0 + lr) * p.n + col0 + lc) = pout4_t(ov);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint v = 0u; v < 2u; v++) {\n"
    "            uint idx = tid + v * 128u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            if (row0 + lr < p.m) {\n"
    "                threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                for (uint u = 0u; u < 4u; u++) {\n"
    "                    if (col0 + lc + u < p.n) {\n"
    "                        c[ulong(row0 + lr) * p.n + col0 + lc + u] =\n"
    "                            format_out(int(e[u]), row0 + lr, row_scales, p);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#endif\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 5. Large Prefill Champion: 64x64x16, 2 stages, branch-free interior,\n"
    "//    6-reg MUL_SLIM_64, exact Strategy B chunk-flush when K > 131,072.\n"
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
    "kernel void bitnet_gemm_64x64x16(\n"
    "    device const char *a [[buffer(0)]],\n"
    "    device const uint *w_pos [[buffer(1)]],\n"
    "    device const uint *w_neg [[buffer(2)]],\n"
    "    device const float *row_scales [[buffer(3)]],\n"
    "    device out_t *c [[buffer(4)]],\n"
    "    constant bitnet_params &p [[buffer(5)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    constexpr uint BM = 64u, BN = 64u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "\n"
    "    uint span = 4u * p.tiles_n;\n"
    "    uint band = group / span;\n"
    "    uint first = band * 4u;\n"
    "    uint rows = min(4u, p.tiles_m - first);\n"
    "    uint within = group - band * span;\n"
    "    uint row0 = (first + within % rows) * BM;\n"
    "    uint col0 = (within / rows) * BN;\n"
    "\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    uint r_a = tid >> 1, c_a = (tid & 1u) * 8u;\n"
    "    uint w_row = col0 + r_a;\n"
    "    uint k = p.k, kw = p.kw;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    bool aligned_a = (p.a_align8 != 0u) && ((k & 7u) == 0u);\n"
    "    bool w_in = w_row < p.n;\n"
    "    device const uint *wpp = w_pos + ulong(w_in ? w_row : 0u) * kw;\n"
    "    device const uint *wnp = w_neg + ulong(w_in ? w_row : 0u) * kw;\n"
    "\n"
    "#define STORE_S64(stg, ra_v, wpv, wnv) { \\\n"
    "    *(threadgroup vec<half, 8> *)((stg) + r_a * LDA + c_a) = (ra_v); \\\n"
    "    UNPACK_W8_TO_B((stg) + BM * LDA, LDB, c_a, r_a, (wpv), (wnv)) }\n"
    "\n"
    "#if !BITNET_NOCHUNK\n"
    "    uint4 acc_u[8];\n"
    "    for (uint i = 0u; i < 8u; i++) acc_u[i] = uint4(0u);\n"
    "    for (uint w_chunk = 0u; w_chunk < kw; w_chunk += 4096u) {\n"
    "        uint k_chunk = w_chunk << 5;\n"
    "        uint k_end = min(k_chunk + 131072u, k);\n"
    "        uint full_w_chunk = (k_end - k_chunk) >> 5;\n"
    "#else\n"
    "    {\n"
    "        uint w_chunk = 0u;\n"
    "        uint k_chunk = 0u;\n"
    "        uint k_end = k;\n"
    "        uint full_w_chunk = k >> 5;\n"
    "#endif\n"
    "        simdgroup_matrix<float, 8, 8> acc[4][4];\n"
    "        for (uint i = 0u; i < 4u; i++)\n"
    "            for (uint j = 0u; j < 4u; j++)\n"
    "                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "        if (inside_m && inside_n && aligned_a && full_w_chunk >= 1u) {\n"
    "            device const char *ap = a + ulong(row0 + r_a) * k + k_chunk + c_a;\n"
    "            device const uint *wpc = wpp + w_chunk;\n"
    "            device const uint *wnc = wnp + w_chunk;\n"
    "            vec<half, 8> ra = load_a8_aligned(ap);\n"
    "            uint wp0 = wpc[0] >> c_a, wn0 = wnc[0] >> c_a;\n"
    "            STORE_S64(stage0, ra, wp0, wn0)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            // Branch-free interior loop: words 0 .. full_w_chunk - 2\n"
    "            for (uint pr = 0u; pr + 1u < full_w_chunk; pr++) {\n"
    "                ra = load_a8_aligned(ap + pr * 32u + 16u);\n"
    "                MUL_SLIM_64(stage0 + sg_row * 32u * LDA,\n"
    "                            stage0 + BM * LDA + sg_col * 32u, LDA, LDB)\n"
    "                STORE_S64(stage1, ra, wp0 >> 16, wn0 >> 16)\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint pr2 = pr + 1u;\n"
    "                ra = load_a8_aligned(ap + pr2 * 32u);\n"
    "                wp0 = wpc[pr2] >> c_a;\n"
    "                wn0 = wnc[pr2] >> c_a;\n"
    "                MUL_SLIM_64(stage1 + sg_row * 32u * LDA,\n"
    "                            stage1 + BM * LDA + sg_col * 32u, LDA, LDB)\n"
    "                STORE_S64(stage0, ra, wp0, wn0)\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            // Final full word (full_w_chunk - 1)\n"
    "            ra = load_a8_aligned(ap + (full_w_chunk - 1u) * 32u + 16u);\n"
    "            MUL_SLIM_64(stage0 + sg_row * 32u * LDA,\n"
    "                        stage0 + BM * LDA + sg_col * 32u, LDA, LDB)\n"
    "            STORE_S64(stage1, ra, wp0 >> 16, wn0 >> 16)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            MUL_SLIM_64(stage1 + sg_row * 32u * LDA,\n"
    "                        stage1 + BM * LDA + sg_col * 32u, LDA, LDB)\n"
    "            // Partial final word if k_end not divisible by 32\n"
    "            uint k_rem_start = k_chunk + (full_w_chunk << 5);\n"
    "            if (k_rem_start < k_end) {\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint wi_ = w_chunk + full_w_chunk;\n"
    "                uint wp_t = wpp[wi_] & p.last_mask;\n"
    "                uint wn_t = wnp[wi_] & p.last_mask;\n"
    "                for (uint k0 = k_rem_start; k0 < k_end; k0 += BK) {\n"
    "                    uint sh_ = (k0 & 16u) + c_a;\n"
    "                    ra = load_a8_safe(a, row0 + r_a, p.m, k0 + c_a, k, k_end);\n"
    "                    STORE_S64(stage0, ra, wp_t >> sh_, wn_t >> sh_)\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    MUL_SLIM_64(stage0 + sg_row * 32u * LDA,\n"
    "                                stage0 + BM * LDA + sg_col * 32u, LDA, LDB)\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            // General ragged / unaligned path (handles any M, N, K).\n"
    "            uint cur = 0u;\n"
    "#define LOAD_64_GEN(k0_v, stg) { \\\n"
    "    vec<half, 8> ra_ = load_a8_safe(a, row0 + r_a, p.m, (k0_v) + c_a, k, k_end); \\\n"
    "    uint wi_ = (k0_v) >> 5; \\\n"
    "    uint sh_ = ((k0_v) & 16u) + c_a; \\\n"
    "    uint wpv_ = 0u, wnv_ = 0u; \\\n"
    "    if (w_in && wi_ < kw) { \\\n"
    "        wpv_ = wpp[wi_]; wnv_ = wnp[wi_]; \\\n"
    "        if (wi_ + 1u == kw) { wpv_ &= p.last_mask; wnv_ &= p.last_mask; } \\\n"
    "        wpv_ >>= sh_; wnv_ >>= sh_; \\\n"
    "    } \\\n"
    "    STORE_S64((stg), ra_, wpv_, wnv_) }\n"
    "            LOAD_64_GEN(k_chunk, stage0)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint k0 = k_chunk; k0 < k_end; k0 += BK) {\n"
    "                uint kn = k0 + BK;\n"
    "                if (kn < k_end) {\n"
    "                    LOAD_64_GEN(kn, cur == 0u ? stage1 : stage0)\n"
    "                }\n"
    "                threadgroup const half *stg = cur == 0u ? stage0 : stage1;\n"
    "                MUL_SLIM_64(stg + sg_row * 32u * LDA,\n"
    "                            stg + BM * LDA + sg_col * 32u, LDA, LDB)\n"
    "                if (kn < k_end) {\n"
    "                    cur ^= 1u;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "#undef LOAD_64_GEN\n"
    "        }\n"
    "\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#if !BITNET_NOCHUNK\n"
    "        for (uint hr = 0u; hr < 2u; hr++) {\n"
    "            if (sg_row == hr) {\n"
    "                for (uint i = 0u; i < 4u; i++)\n"
    "                    for (uint j = 0u; j < 4u; j++)\n"
    "                        simdgroup_store(acc[i][j],\n"
    "                                        cblk + i * 8u * CS + sg_col * 32u + j * 8u,\n"
    "                                        CS);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint v = 0u; v < 4u; v++) {\n"
    "                uint idx = tid + v * 128u;\n"
    "                uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                acc_u[hr * 4u + v] += uint4(uint(int(e[0])), uint(int(e[1])),\n"
    "                                            uint(int(e[2])), uint(int(e[3])));\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    for (uint hr = 0u; hr < 2u; hr++) {\n"
    "        uint rb = row0 + hr * 32u;\n"
    "        for (uint v = 0u; v < 4u; v++) {\n"
    "            uint idx = tid + v * 128u;\n"
    "            uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "            if (rb + lr < p.m) {\n"
    "                int4 iv = int4(acc_u[hr * 4u + v]);\n"
    "                for (uint u = 0u; u < 4u; u++) {\n"
    "                    if (col0 + lc + u < p.n) {\n"
    "                        c[ulong(rb + lr) * p.n + col0 + lc + u] =\n"
    "                            format_out(iv[u], rb + lr, row_scales, p);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#else\n"
    "        for (uint hr = 0u; hr < 2u; hr++) {\n"
    "            if (sg_row == hr) {\n"
    "                for (uint i = 0u; i < 4u; i++)\n"
    "                    for (uint j = 0u; j < 4u; j++)\n"
    "                        simdgroup_store(acc[i][j],\n"
    "                                        cblk + i * 8u * CS + sg_col * 32u + j * 8u,\n"
    "                                        CS);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint rb = row0 + hr * 32u;\n"
    "            if (rb + 32u <= p.m && inside_n) {\n"
    "                bool vec16 = (p.c_align16 != 0u) && ((p.n & 3u) == 0u);\n"
    "                for (uint idx = tid; idx < 32u * 16u; idx += 128u) {\n"
    "                    uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                    threadgroup const float *e = cblk + lr * CS + lc;\n"
    "#if BITNET_OUT_F32\n"
    "                    float sc = (p.has_row_scales != 0u ? row_scales[rb + lr] : 1.0f) * p.w_scale;\n"
    "                    out4_t ov = float4(e[0], e[1], e[2], e[3]) * sc;\n"
    "#else\n"
    "                    out4_t ov = int4(int(e[0]), int(e[1]), int(e[2]), int(e[3]));\n"
    "#endif\n"
    "                    device out_t *dst = c + ulong(rb + lr) * p.n + col0 + lc;\n"
    "                    if (vec16) {\n"
    "                        *(device out4_t *)dst = ov;\n"
    "                    } else {\n"
    "                        *(device pout4_t *)dst = pout4_t(ov);\n"
    "                    }\n"
    "                }\n"
    "            } else {\n"
    "                for (uint idx = tid; idx < 32u * 16u; idx += 128u) {\n"
    "                    uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                    if (rb + lr < p.m) {\n"
    "                        threadgroup const float *e = cblk + lr * CS + lc;\n"
    "                        for (uint u = 0u; u < 4u; u++) {\n"
    "                            if (col0 + lc + u < p.n) {\n"
    "                                c[ulong(rb + lr) * p.n + col0 + lc + u] =\n"
    "                                    format_out(int(e[u]), rb + lr, row_scales, p);\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "#endif\n"
    "#undef STORE_S64\n"
    "}\n";

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message != NULL && message_size > 0) {
        snprintf(message, message_size, "%s", text);
    }
}

static bm_status build_pipeline_set_locked(bm_gpu_bitnet *eng, int out_f32,
                                           int nochunk, char *message,
                                           size_t message_size)
{
    bitnet_pipeline_set *set = &eng->sets[out_f32 ? 1 : 0][nochunk ? 1 : 0];
    if (set->built) {
        return BM_OK;
    }
    @autoreleasepool {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        opts.preprocessorMacros = @{
            @"BITNET_OUT_F32" : @(out_f32 ? 1 : 0),
            @"BITNET_NOCHUNK" : @(nochunk ? 1 : 0),
        };
        NSError *error = nil;
        NSString *src = [NSString stringWithUTF8String:bitnet_metal_source];
        id<MTLLibrary> lib = [eng->device newLibraryWithSource:src
                                                       options:opts
                                                         error:&error];
        if (lib == nil) {
            set_message(message, message_size,
                        error != nil ? error.localizedDescription.UTF8String
                                     : "Metal failed to compile BitNet library");
            return BM_ERR_METAL;
        }
        struct {
            NSString *name;
            id<MTLComputePipelineState> __strong *slot;
        } targets[7] = {
            {@"bitnet_dec_m1_pop", &set->dec_m1_pop},
            {@"bitnet_dec_mb_pop_4r", &set->dec_mb_pop_4r},
            {@"bitnet_dec_mb_pop_8r", &set->dec_mb_pop_8r},
            {@"bitnet_gemm_8x32x32", &set->gemm_8x32},
            {@"bitnet_gemm_16x32x32", &set->gemm_16x32},
            {@"bitnet_gemm_32x32x32", &set->gemm_32x32},
            {@"bitnet_gemm_64x64x16", &set->gemm_64x64},
        };
        for (int i = 0; i < 7; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:targets[i].name];
            if (fn == nil) {
                set_message(message, message_size,
                            "missing BitNet Metal kernel function");
                return BM_ERR_METAL;
            }
            id<MTLComputePipelineState> pso =
                [eng->device newComputePipelineStateWithFunction:fn
                                                           error:&error];
            if (pso == nil) {
                set_message(message, message_size,
                            error != nil ? error.localizedDescription.UTF8String
                                         : "Metal failed to create BitNet PSO");
                return BM_ERR_METAL;
            }
            *(targets[i].slot) = pso;
        }
        set->built = 1;
    }
    return BM_OK;
}

bm_status bm_gpu_bitnet_create(void *device, void *queue, bm_gpu_bitnet **out,
                               char *message, size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev == nil && q != nil) {
        dev = q.device;
    }
    if (dev == nil) {
        dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_message(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
    }
    if (q == nil) {
        q = [dev newCommandQueue];
        if (q == nil) {
            set_message(message, message_size,
                        "Metal refused to create command queue");
            return BM_ERR_METAL;
        }
    } else if (q.device != dev) {
        set_message(message, message_size, "command queue device mismatch");
        return BM_ERR_ARG;
    }

    bm_gpu_bitnet *eng = calloc(1, sizeof *eng);
    if (eng == NULL) {
        set_message(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    eng->dummy_scales = [dev newBufferWithLength:16u
                                         options:MTLResourceStorageModeShared];
    if (eng->dummy_scales == nil) {
        free(eng);
        set_message(message, message_size,
                    "failed to allocate dummy scales buffer");
        return BM_ERR_METAL;
    }
    ((float *)eng->dummy_scales.contents)[0] = 1.0f;
    eng->device = dev;
    eng->queue = q;
    pthread_mutex_init(&eng->lock, NULL);
    *out = eng;
    return BM_OK;
}

void bm_gpu_bitnet_free(bm_gpu_bitnet *eng)
{
    if (eng == NULL) {
        return;
    }
    for (int f = 0; f < 2; f++) {
        for (int nc = 0; nc < 2; nc++) {
            eng->sets[f][nc].dec_m1_pop = nil;
            eng->sets[f][nc].dec_mb_pop_4r = nil;
            eng->sets[f][nc].dec_mb_pop_8r = nil;
            eng->sets[f][nc].gemm_8x32 = nil;
            eng->sets[f][nc].gemm_16x32 = nil;
            eng->sets[f][nc].gemm_32x32 = nil;
            eng->sets[f][nc].gemm_64x64 = nil;
        }
    }
    eng->dummy_scales = nil;
    eng->queue = nil;
    eng->device = nil;
    pthread_mutex_destroy(&eng->lock);
    free(eng);
}

bm_status bm_gpu_bitnet_prepare(bm_gpu_bitnet *eng, uint32_t m, uint32_t n,
                                uint32_t k, int output_f32, char *message,
                                size_t message_size)
{
    (void)m;
    (void)n;
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    const int f32 = output_f32 ? 1 : 0;
    const int nochunk = (k <= BITNET_GPU_CHUNK_K) ? 1 : 0;
    pthread_mutex_lock(&eng->lock);
    bm_status status =
        build_pipeline_set_locked(eng, f32, nochunk, message, message_size);
    pthread_mutex_unlock(&eng->lock);
    return status;
}

static int buf_range_bad(id<MTLBuffer> buf, size_t off, uint64_t need)
{
    if (buf == nil) {
        return 1;
    }
    const uint64_t len = (uint64_t)buf.length;
    if ((uint64_t)off > len || need > len - (uint64_t)off) {
        return 1;
    }
    return 0;
}

bm_status bm_gpu_bitnet_encode(bm_gpu_bitnet *eng, void *command_buffer,
                               uint32_t m, uint32_t n, uint32_t k, void *a_buf,
                               size_t a_off, void *w_pos_buf, size_t w_pos_off,
                               void *w_neg_buf, size_t w_neg_off,
                               void *row_scales_buf, size_t row_scales_off,
                               float w_scale, void *c_buf, size_t c_off,
                               int output_f32)
{
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    if (m == 0u || n == 0u) {
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bwp = (__bridge id<MTLBuffer>)w_pos_buf;
    id<MTLBuffer> bwn = (__bridge id<MTLBuffer>)w_neg_buf;
    id<MTLBuffer> brs = (__bridge id<MTLBuffer>)row_scales_buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)c_buf;

    const uint64_t mn = (uint64_t)m * (uint64_t)n;
    if (mn > UINT64_MAX / 4ull) {
        return BM_ERR_RANGE;
    }
    const uint64_t c_bytes = mn * 4ull;
    if ((c_off & 3u) != 0u || buf_range_bad(bc, c_off, c_bytes)) {
        return BM_ERR_ARG;
    }
    if (k == 0u) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit == nil) {
            return BM_ERR_METAL;
        }
        [blit fillBuffer:bc range:NSMakeRange(c_off, (NSUInteger)c_bytes)
                   value:0];
        [blit endEncoding];
        return BM_OK;
    }

    const uint64_t kw = (uint64_t)bm_bitnet_k_words(k);
    const uint64_t a_bytes = (uint64_t)m * (uint64_t)k;
    const uint64_t w_bytes = (uint64_t)n * kw * 4ull;
    if ((w_pos_off & 3u) != 0u || (w_neg_off & 3u) != 0u ||
        buf_range_bad(ba, a_off, a_bytes) ||
        buf_range_bad(bwp, w_pos_off, w_bytes) ||
        buf_range_bad(bwn, w_neg_off, w_bytes)) {
        return BM_ERR_ARG;
    }
    if (output_f32 && brs != nil) {
        const uint64_t rs_bytes = (uint64_t)m * 4ull;
        if ((row_scales_off & 3u) != 0u ||
            buf_range_bad(brs, row_scales_off, rs_bytes)) {
            return BM_ERR_ARG;
        }
    }

    const int f32 = output_f32 ? 1 : 0;
    const int nochunk = (k <= BITNET_GPU_CHUNK_K) ? 1 : 0;
    pthread_mutex_lock(&eng->lock);
    bm_status status =
        build_pipeline_set_locked(eng, f32, nochunk, NULL, 0);
    bitnet_pipeline_set *set = &eng->sets[f32][nochunk];
    id<MTLComputePipelineState> pso = nil;
    MTLSize grid = MTLSizeMake(1, 1, 1);
    MTLSize tg = MTLSizeMake(128, 1, 1);
    uint32_t tiles_m = 1u, tiles_n = 1u;

    if (status == BM_OK) {
        if (m == 1u) {
            pso = set->dec_m1_pop;
            grid = MTLSizeMake((n + 15u) / 16u, 1, 1);
            tg = MTLSizeMake(64, 1, 1);
        } else if (m <= 4u) {
            if (m == 4u && n > 8192u) {
                pso = set->dec_mb_pop_8r;
                grid = MTLSizeMake((n + 31u) / 32u, 1, 1);
            } else {
                pso = set->dec_mb_pop_4r;
                grid = MTLSizeMake((n + 15u) / 16u, 1, 1);
            }
            tg = MTLSizeMake(128, 1, 1);
        } else if (m <= 8u &&
                   (n <= 3072u || (uint64_t)k >= 2ull * (uint64_t)n)) {
            if (n <= 3072u) {
                pso = set->dec_mb_pop_4r;
                grid = MTLSizeMake((n + 15u) / 16u, (m + 3u) / 4u, 1);
            } else {
                pso = set->dec_mb_pop_8r;
                grid = MTLSizeMake((n + 31u) / 32u, (m + 3u) / 4u, 1);
            }
            tg = MTLSizeMake(128, 1, 1);
        } else if (m <= 16u) {
            if (m > 8u && n >= 8192u) {
                pso = set->gemm_16x32;
                grid = MTLSizeMake((n + 31u) / 32u, (m + 15u) / 16u, 1);
            } else {
                pso = set->gemm_8x32;
                grid = MTLSizeMake((n + 31u) / 32u, (m + 7u) / 8u, 1);
            }
            tg = MTLSizeMake(32, 1, 1);
        } else {
            const uint32_t tm64 = (m + 63u) / 64u;
            const uint32_t tn64 = (n + 63u) / 64u;
            if (m < 64u || (uint64_t)tm64 * tn64 < 80ull) {
                pso = set->gemm_32x32;
                tiles_m = (m + 31u) / 32u;
                tiles_n = (n + 31u) / 32u;
                grid = MTLSizeMake((NSUInteger)tiles_m * tiles_n, 1, 1);
                tg = MTLSizeMake(128, 1, 1);
            } else {
                pso = set->gemm_64x64;
                tiles_m = tm64;
                tiles_n = tn64;
                grid = MTLSizeMake((NSUInteger)tiles_m * tiles_n, 1, 1);
                tg = MTLSizeMake(128, 1, 1);
            }
        }
    }
    pthread_mutex_unlock(&eng->lock);
    if (status != BM_OK) {
        return status;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const uint32_t rem = k & 31u;
    bitnet_gpu_params params = {
        .m = m,
        .n = n,
        .k = k,
        .kw = (uint32_t)kw,
        .tiles_m = tiles_m,
        .tiles_n = tiles_n,
        .last_mask = rem == 0u ? 0xffffffffu : ((1u << rem) - 1u),
        .has_row_scales = (output_f32 && brs != nil) ? 1u : 0u,
        .a_align8 = ((a_off & 7u) == 0u) ? 1u : 0u,
        .c_align16 = ((c_off & 15u) == 0u) ? 1u : 0u,
        .w_scale = w_scale,
    };
    [enc setComputePipelineState:pso];
    [enc setBuffer:ba offset:a_off atIndex:0];
    [enc setBuffer:bwp offset:w_pos_off atIndex:1];
    [enc setBuffer:bwn offset:w_neg_off atIndex:2];
    [enc setBuffer:(output_f32 && brs != nil) ? brs : eng->dummy_scales
            offset:(output_f32 && brs != nil) ? row_scales_off : 0u
           atIndex:3];
    [enc setBuffer:bc offset:c_off atIndex:4];
    [enc setBytes:&params length:sizeof params atIndex:5];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_bitnet_run(bm_gpu_bitnet *eng, uint32_t m, uint32_t n,
                            uint32_t k, void *a_buf, size_t a_off,
                            void *w_pos_buf, size_t w_pos_off, void *w_neg_buf,
                            size_t w_neg_off, void *row_scales_buf,
                            size_t row_scales_off, float w_scale, void *c_buf,
                            size_t c_off, int output_f32, double *gpu_ns_out)
{
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    if (m == 0u || n == 0u) {
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = 0.0;
        }
        return BM_OK;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status status = bm_gpu_bitnet_encode(
            eng, (__bridge void *)cb, m, n, k, a_buf, a_off, w_pos_buf,
            w_pos_off, w_neg_buf, w_neg_off, row_scales_buf, row_scales_off,
            w_scale, c_buf, c_off, output_f32);
        if (status != BM_OK) {
            return status;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            const CFTimeInterval s = cb.GPUStartTime;
            const CFTimeInterval e = cb.GPUEndTime;
            *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
        }
    }
    return BM_OK;
}
