// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/fft.h>
#include <baremetal/timing.h>

#define BM_GPU_FFT_PI 3.14159265358979323846264338327950288
#define BM_GPU_FFT_SPIN_TIMEOUT_NS 10000000000ull
#define BM_GPU_FFT_L2_CHUNK_BYTES (8u << 20)

typedef struct gpu_row_params {
    uint32_t count;
    uint32_t out_stride;
    uint32_t tr_rows;
    uint32_t flags; // 0 = normal, 1 = transpose store out[col * tr_rows + row]
    float scale;
} gpu_row_params;

typedef struct gpu_col_params {
    uint32_t batch;
    uint32_t n1;
    uint32_t n2;
    uint32_t in_slice;
    uint32_t out_slice;
    uint32_t do_twid;
    uint32_t wr_tr;
    uint32_t n_mask;
    float scale;
    float angle_step; // sign * 2*pi / (n1 * n2)
} gpu_col_params;

typedef struct gpu_herm_params {
    uint32_t batch;
    uint32_t m;          // N / 2
    uint32_t in_stride;  // complex elements per batch slice in src
    uint32_t out_stride; // complex elements per batch slice in dst
    float scale;         // R2C output scale, or C2R pre-pack factor (1 or 2)
    float angle_step;    // -2*pi / N for R2C, +2*pi / N for C2R
} gpu_herm_params;

// ---------------------------------------------------------------------------
// Metal Shading Language source (compiled at runtime with FFT_INV = 0 or 1)
// ---------------------------------------------------------------------------

static const char fft_metal_part1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct gpu_row_params {\n"
    "    uint count;\n"
    "    uint out_stride;\n"
    "    uint tr_rows;\n"
    "    uint flags;\n"
    "    float scale;\n"
    "};\n"
    "\n"
    "struct gpu_col_params {\n"
    "    uint batch;\n"
    "    uint n1;\n"
    "    uint n2;\n"
    "    uint in_slice;\n"
    "    uint out_slice;\n"
    "    uint do_twid;\n"
    "    uint wr_tr;\n"
    "    uint n_mask;\n"
    "    float scale;\n"
    "    float angle_step;\n"
    "};\n"
    "\n"
    "struct gpu_herm_params {\n"
    "    uint batch;\n"
    "    uint m;\n"
    "    uint in_stride;\n"
    "    uint out_stride;\n"
    "    float scale;\n"
    "    float angle_step;\n"
    "};\n"
    "\n"
    "static inline float2 cmul(float2 a, float2 b) {\n"
    "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
    "}\n"
    "\n"
    "static inline float2 tw_sincos(float angle) {\n"
    "    float c;\n"
    "    float s = fast::sincos(angle, c);\n"
    "    return float2(c, s);\n"
    "}\n"
    "\n"
    "static inline uint swz16(uint i) {\n"
    "    return i ^ (((i >> 4) ^ (i >> 8)) & 15u);\n"
    "}\n"
    "\n"
    "static inline uint swz32(uint i) {\n"
    "    return i ^ (((i >> 5) ^ (i >> 10)) & 31u);\n"
    "}\n"
    "\n"
    "static inline void radix2(thread float2 &x0, thread float2 &x1) {\n"
    "    float2 a = x0 + x1;\n"
    "    float2 b = x0 - x1;\n"
    "    x0 = a; x1 = b;\n"
    "}\n"
    "\n"
    "static inline void radix4(thread float2 &x0, thread float2 &x1,\n"
    "                          thread float2 &x2, thread float2 &x3) {\n"
    "    float2 a0 = x0 + x2, a1 = x0 - x2;\n"
    "    float2 a2 = x1 + x3, a3 = x1 - x3;\n"
    "    x0 = a0 + a2;\n"
    "    x2 = a0 - a2;\n"
    "#if FFT_INV == 0\n"
    "    x1 = float2(a1.x + a3.y, a1.y - a3.x);\n"
    "    x3 = float2(a1.x - a3.y, a1.y + a3.x);\n"
    "#else\n"
    "    x1 = float2(a1.x - a3.y, a1.y + a3.x);\n"
    "    x3 = float2(a1.x + a3.y, a1.y - a3.x);\n"
    "#endif\n"
    "}\n"
    "\n"
    "static inline void radix8(thread float2 &x0, thread float2 &x1,\n"
    "                          thread float2 &x2, thread float2 &x3,\n"
    "                          thread float2 &x4, thread float2 &x5,\n"
    "                          thread float2 &x6, thread float2 &x7) {\n"
    "    const float c8 = 0.7071067811865475244f;\n"
    "    float2 a0 = x0, a1 = x2, a2 = x4, a3 = x6;\n"
    "    radix4(a0, a1, a2, a3);\n"
    "    float2 b0 = x1, b1 = x3, b2 = x5, b3 = x7;\n"
    "    radix4(b0, b1, b2, b3);\n"
    "    x0 = a0 + b0; x4 = a0 - b0;\n"
    "#if FFT_INV == 0\n"
    "    float2 t1 = float2((b1.x + b1.y) * c8, (b1.y - b1.x) * c8);\n"
    "    float2 t2 = float2(b2.y, -b2.x);\n"
    "    float2 t3 = float2((b3.y - b3.x) * c8, -(b3.x + b3.y) * c8);\n"
    "#else\n"
    "    float2 t1 = float2((b1.x - b1.y) * c8, (b1.x + b1.y) * c8);\n"
    "    float2 t2 = float2(-b2.y, b2.x);\n"
    "    float2 t3 = float2(-(b3.x + b3.y) * c8, (b3.x - b3.y) * c8);\n"
    "#endif\n"
    "    x1 = a1 + t1; x5 = a1 - t1;\n"
    "    x2 = a2 + t2; x6 = a2 - t2;\n"
    "    x3 = a3 + t3; x7 = a3 - t3;\n"
    "}\n"
    "\n"
    "static inline void radix16(\n"
    "    thread float2 &x0,  thread float2 &x1,  thread float2 &x2,  thread float2 &x3,\n"
    "    thread float2 &x4,  thread float2 &x5,  thread float2 &x6,  thread float2 &x7,\n"
    "    thread float2 &x8,  thread float2 &x9,  thread float2 &x10, thread float2 &x11,\n"
    "    thread float2 &x12, thread float2 &x13, thread float2 &x14, thread float2 &x15)\n"
    "{\n"
    "    radix4(x0, x4, x8,  x12);\n"
    "    radix4(x1, x5, x9,  x13);\n"
    "    radix4(x2, x6, x10, x14);\n"
    "    radix4(x3, x7, x11, x15);\n"
    "    const float c1 = 0.9238795325112867561f;\n"
    "    const float c2 = 0.7071067811865475244f;\n"
    "#if FFT_INV == 0\n"
    "    const float s1 = -0.3826834323650897717f;\n"
    "    x5  = cmul(x5, float2(c1, s1));\n"
    "    x6  = float2((x6.x + x6.y) * c2, (x6.y - x6.x) * c2);\n"
    "    x7  = cmul(x7, float2(-s1, -c1));\n"
    "    x9  = float2((x9.x + x9.y) * c2, (x9.y - x9.x) * c2);\n"
    "    x10 = float2(x10.y, -x10.x);\n"
    "    x11 = float2((x11.y - x11.x) * c2, -(x11.x + x11.y) * c2);\n"
    "    x13 = cmul(x13, float2(-s1, -c1));\n"
    "    x14 = float2((x14.y - x14.x) * c2, -(x14.x + x14.y) * c2);\n"
    "    x15 = cmul(x15, float2(-c1, -s1));\n"
    "#else\n"
    "    const float s1 = 0.3826834323650897717f;\n"
    "    x5  = cmul(x5, float2(c1, s1));\n"
    "    x6  = float2((x6.x - x6.y) * c2, (x6.x + x6.y) * c2);\n"
    "    x7  = cmul(x7, float2(s1, c1));\n"
    "    x9  = float2((x9.x - x9.y) * c2, (x9.x + x9.y) * c2);\n"
    "    x10 = float2(-x10.y, x10.x);\n"
    "    x11 = float2(-(x11.x + x11.y) * c2, (x11.x - x11.y) * c2);\n"
    "    x13 = cmul(x13, float2(s1, c1));\n"
    "    x14 = float2(-(x14.x + x14.y) * c2, (x14.x - x14.y) * c2);\n"
    "    x15 = cmul(x15, float2(-c1, -s1));\n"
    "#endif\n"
    "    radix4(x0,  x1,  x2,  x3);\n"
    "    radix4(x4,  x5,  x6,  x7);\n"
    "    radix4(x8,  x9,  x10, x11);\n"
    "    radix4(x12, x13, x14, x15);\n"
    "    float2 t;\n"
    "    t=x1; x1=x4; x4=t;   t=x2; x2=x8; x8=t;   t=x3; x3=x12; x12=t;\n"
    "    t=x6; x6=x9; x9=t;   t=x7; x7=x13; x13=t; t=x11; x11=x14; x14=t;\n"
    "}\n"
    "\n"
    "// Templated Stockham stages operating inside threadgroup memory sm[base + ...]\n"
    "template<uint N, uint M, uint S>\n"
    "static inline void stage_r8_sm(threadgroup float2 *sm, uint base, uint t,\n"
    "                               device const float2 *tw) {\n"
    "    uint j = t / M, r = t & (M - 1u);\n"
    "    float2 v0 = sm[base + swz16((j + 0u * S) * M + r)];\n"
    "    float2 v1 = sm[base + swz16((j + 1u * S) * M + r)];\n"
    "    float2 v2 = sm[base + swz16((j + 2u * S) * M + r)];\n"
    "    float2 v3 = sm[base + swz16((j + 3u * S) * M + r)];\n"
    "    float2 v4 = sm[base + swz16((j + 4u * S) * M + r)];\n"
    "    float2 v5 = sm[base + swz16((j + 5u * S) * M + r)];\n"
    "    float2 v6 = sm[base + swz16((j + 6u * S) * M + r)];\n"
    "    float2 v7 = sm[base + swz16((j + 7u * S) * M + r)];\n"
    "    if (M > 1u) {\n"
    "        uint step = r * S;\n"
    "        const uint mask = N - 1u;\n"
    "        v1 = cmul(v1, tw[(1u * step) & mask]);\n"
    "        v2 = cmul(v2, tw[(2u * step) & mask]);\n"
    "        v3 = cmul(v3, tw[(3u * step) & mask]);\n"
    "        v4 = cmul(v4, tw[(4u * step) & mask]);\n"
    "        v5 = cmul(v5, tw[(5u * step) & mask]);\n"
    "        v6 = cmul(v6, tw[(6u * step) & mask]);\n"
    "        v7 = cmul(v7, tw[(7u * step) & mask]);\n"
    "    }\n"
    "    radix8(v0, v1, v2, v3, v4, v5, v6, v7);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint ob = j * (8u * M) + r;\n"
    "    sm[base + swz16(ob + 0u * M)] = v0; sm[base + swz16(ob + 1u * M)] = v1;\n"
    "    sm[base + swz16(ob + 2u * M)] = v2; sm[base + swz16(ob + 3u * M)] = v3;\n"
    "    sm[base + swz16(ob + 4u * M)] = v4; sm[base + swz16(ob + 5u * M)] = v5;\n"
    "    sm[base + swz16(ob + 6u * M)] = v6; sm[base + swz16(ob + 7u * M)] = v7;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "template<uint N, uint M, uint S>\n"
    "static inline void stage_r4_2x_sm(threadgroup float2 *sm, uint base, uint t,\n"
    "                                  device const float2 *tw) {\n"
    "    // Each of N/8 threads performs two radix-4 butterflies (id0 = t, id1 = t + N/8).\n"
    "    const uint half_t = N / 8u;\n"
    "    const uint mask = N - 1u;\n"
    "    uint id0 = t, j0 = id0 / M, r0 = id0 & (M - 1u);\n"
    "    float2 a0 = sm[base + swz16((j0 + 0u * S) * M + r0)];\n"
    "    float2 a1 = sm[base + swz16((j0 + 1u * S) * M + r0)];\n"
    "    float2 a2 = sm[base + swz16((j0 + 2u * S) * M + r0)];\n"
    "    float2 a3 = sm[base + swz16((j0 + 3u * S) * M + r0)];\n"
    "    if (M > 1u) {\n"
    "        uint st0 = r0 * S;\n"
    "        a1 = cmul(a1, tw[(1u * st0) & mask]);\n"
    "        a2 = cmul(a2, tw[(2u * st0) & mask]);\n"
    "        a3 = cmul(a3, tw[(3u * st0) & mask]);\n"
    "    }\n"
    "    radix4(a0, a1, a2, a3);\n"
    "    uint id1 = t + half_t, j1 = id1 / M, r1 = id1 & (M - 1u);\n"
    "    float2 b0 = sm[base + swz16((j1 + 0u * S) * M + r1)];\n"
    "    float2 b1 = sm[base + swz16((j1 + 1u * S) * M + r1)];\n"
    "    float2 b2 = sm[base + swz16((j1 + 2u * S) * M + r1)];\n"
    "    float2 b3 = sm[base + swz16((j1 + 3u * S) * M + r1)];\n"
    "    if (M > 1u) {\n"
    "        uint st1 = r1 * S;\n"
    "        b1 = cmul(b1, tw[(1u * st1) & mask]);\n"
    "        b2 = cmul(b2, tw[(2u * st1) & mask]);\n"
    "        b3 = cmul(b3, tw[(3u * st1) & mask]);\n"
    "    }\n"
    "    radix4(b0, b1, b2, b3);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint ob0 = j0 * (4u * M) + r0;\n"
    "    sm[base + swz16(ob0 + 0u * M)] = a0; sm[base + swz16(ob0 + 1u * M)] = a1;\n"
    "    sm[base + swz16(ob0 + 2u * M)] = a2; sm[base + swz16(ob0 + 3u * M)] = a3;\n"
    "    uint ob1 = j1 * (4u * M) + r1;\n"
    "    sm[base + swz16(ob1 + 0u * M)] = b0; sm[base + swz16(ob1 + 1u * M)] = b1;\n"
    "    sm[base + swz16(ob1 + 2u * M)] = b2; sm[base + swz16(ob1 + 3u * M)] = b3;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "template<uint N, uint M, uint S>\n"
    "static inline void stage_r16_sm(threadgroup float2 *sm, uint base, uint t,\n"
    "                                device const float2 *tw) {\n"
    "    uint j = t / M, r = t & (M - 1u);\n"
    "    const uint mask = N - 1u;\n"
    "    uint step = r * S;\n"
    "    float2 v0  = sm[base + swz16((j +  0u * S) * M + r)];\n"
    "    float2 v1  = sm[base + swz16((j +  1u * S) * M + r)];\n"
    "    float2 v2  = sm[base + swz16((j +  2u * S) * M + r)];\n"
    "    float2 v3  = sm[base + swz16((j +  3u * S) * M + r)];\n"
    "    float2 v4  = sm[base + swz16((j +  4u * S) * M + r)];\n"
    "    float2 v5  = sm[base + swz16((j +  5u * S) * M + r)];\n"
    "    float2 v6  = sm[base + swz16((j +  6u * S) * M + r)];\n"
    "    float2 v7  = sm[base + swz16((j +  7u * S) * M + r)];\n"
    "    float2 v8  = sm[base + swz16((j +  8u * S) * M + r)];\n"
    "    float2 v9  = sm[base + swz16((j +  9u * S) * M + r)];\n"
    "    float2 v10 = sm[base + swz16((j + 10u * S) * M + r)];\n"
    "    float2 v11 = sm[base + swz16((j + 11u * S) * M + r)];\n"
    "    float2 v12 = sm[base + swz16((j + 12u * S) * M + r)];\n"
    "    float2 v13 = sm[base + swz16((j + 13u * S) * M + r)];\n"
    "    float2 v14 = sm[base + swz16((j + 14u * S) * M + r)];\n"
    "    float2 v15 = sm[base + swz16((j + 15u * S) * M + r)];\n"
    "    if (M > 1u) {\n"
    "        v1  = cmul(v1,  tw[( 1u * step) & mask]);\n"
    "        v2  = cmul(v2,  tw[( 2u * step) & mask]);\n"
    "        v3  = cmul(v3,  tw[( 3u * step) & mask]);\n"
    "        v4  = cmul(v4,  tw[( 4u * step) & mask]);\n"
    "        v5  = cmul(v5,  tw[( 5u * step) & mask]);\n"
    "        v6  = cmul(v6,  tw[( 6u * step) & mask]);\n"
    "        v7  = cmul(v7,  tw[( 7u * step) & mask]);\n"
    "        v8  = cmul(v8,  tw[( 8u * step) & mask]);\n"
    "        v9  = cmul(v9,  tw[( 9u * step) & mask]);\n"
    "        v10 = cmul(v10, tw[(10u * step) & mask]);\n"
    "        v11 = cmul(v11, tw[(11u * step) & mask]);\n"
    "        v12 = cmul(v12, tw[(12u * step) & mask]);\n"
    "        v13 = cmul(v13, tw[(13u * step) & mask]);\n"
    "        v14 = cmul(v14, tw[(14u * step) & mask]);\n"
    "        v15 = cmul(v15, tw[(15u * step) & mask]);\n"
    "    }\n"
    "    radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint ob = j * (16u * M) + r;\n"
    "    sm[base + swz16(ob +  0u * M)] = v0;  sm[base + swz16(ob +  1u * M)] = v1;\n"
    "    sm[base + swz16(ob +  2u * M)] = v2;  sm[base + swz16(ob +  3u * M)] = v3;\n"
    "    sm[base + swz16(ob +  4u * M)] = v4;  sm[base + swz16(ob +  5u * M)] = v5;\n"
    "    sm[base + swz16(ob +  6u * M)] = v6;  sm[base + swz16(ob +  7u * M)] = v7;\n"
    "    sm[base + swz16(ob +  8u * M)] = v8;  sm[base + swz16(ob +  9u * M)] = v9;\n"
    "    sm[base + swz16(ob + 10u * M)] = v10; sm[base + swz16(ob + 11u * M)] = v11;\n"
    "    sm[base + swz16(ob + 12u * M)] = v12; sm[base + swz16(ob + 13u * M)] = v13;\n"
    "    sm[base + swz16(ob + 14u * M)] = v14; sm[base + swz16(ob + 15u * M)] = v15;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "// Complete in-smem Stockham FFT for N in {16,32,64,128,256,512,1024,2048,4096}\n"
    "// Assumes data is already loaded in sm[base + swz16(0..N-1)] and barrier done.\n"
    "// Uses T = N/8 threads per FFT (except N=16 uses T=2, N=4096 r16 uses T=256).\n"
    "template<uint N>\n"
    "static inline void fft_sm_exec(threadgroup float2 *sm, uint base, uint t,\n"
    "                               device const float2 *tw) {\n"
    "    if (N == 16u) {\n"
    "        // T = 2 threads (t in 0..1), 8 elems/thread: r4 (m=1,s=4) then r4 (m=4,s=1)\n"
    "        stage_r4_2x_sm<16u, 1u, 4u>(sm, base, t, tw);\n"
    "        stage_r4_2x_sm<16u, 4u, 1u>(sm, base, t, tw);\n"
    "    } else if (N == 32u) {\n"
    "        stage_r8_sm<32u, 1u, 4u>(sm, base, t, tw);\n"
    "        stage_r4_2x_sm<32u, 8u, 1u>(sm, base, t, tw);\n"
    "    } else if (N == 64u) {\n"
    "        stage_r8_sm<64u, 1u, 8u>(sm, base, t, tw);\n"
    "        stage_r8_sm<64u, 8u, 1u>(sm, base, t, tw);\n"
    "    } else if (N == 128u) {\n"
    "        stage_r8_sm<128u, 1u, 16u>(sm, base, t, tw);\n"
    "        stage_r4_2x_sm<128u, 8u, 4u>(sm, base, t, tw);\n"
    "        stage_r4_2x_sm<128u, 32u, 1u>(sm, base, t, tw);\n"
    "    } else if (N == 256u) {\n"
    "        stage_r8_sm<256u, 1u, 32u>(sm, base, t, tw);\n"
    "        stage_r8_sm<256u, 8u, 4u>(sm, base, t, tw);\n"
    "        stage_r4_2x_sm<256u, 64u, 1u>(sm, base, t, tw);\n"
    "    } else if (N == 512u) {\n"
    "        stage_r8_sm<512u, 1u, 64u>(sm, base, t, tw);\n"
    "        stage_r8_sm<512u, 8u, 8u>(sm, base, t, tw);\n"
    "        stage_r8_sm<512u, 64u, 1u>(sm, base, t, tw);\n"
    "    } else if (N == 1024u) {\n"
    "        // 128 threads x 8: r8, r8, r4, r4\n"
    "        stage_r8_sm<1024u, 1u, 128u>(sm, base, t, tw);\n"
    "        stage_r8_sm<1024u, 8u, 16u>(sm, base, t, tw);\n"
    "        stage_r4_2x_sm<1024u, 64u, 4u>(sm, base, t, tw);\n"
    "        stage_r4_2x_sm<1024u, 256u, 1u>(sm, base, t, tw);\n"
    "    } else if (N == 2048u) {\n"
    "        // 256 threads x 8: r8, r8, r8, r4\n"
    "        stage_r8_sm<2048u, 1u, 256u>(sm, base, t, tw);\n"
    "        stage_r8_sm<2048u, 8u, 32u>(sm, base, t, tw);\n"
    "        stage_r8_sm<2048u, 64u, 4u>(sm, base, t, tw);\n"
    "        stage_r4_2x_sm<2048u, 512u, 1u>(sm, base, t, tw);\n"
    "    } else if (N == 4096u) {\n"
    "        // 512 threads x 8: r8 x 4\n"
    "        stage_r8_sm<4096u, 1u, 512u>(sm, base, t, tw);\n"
    "        stage_r8_sm<4096u, 8u, 64u>(sm, base, t, tw);\n"
    "        stage_r8_sm<4096u, 64u, 8u>(sm, base, t, tw);\n"
    "        stage_r8_sm<4096u, 512u, 1u>(sm, base, t, tw);\n"
    "    }\n"
    "}\n";

static const char fft_metal_part2[] =
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 1D / Row C2C Kernels (N = 16 .. 4096)\n"
    "// ----------------------------------------------------------------------\n"
    "template<uint N, uint K>\n"
    "static inline void run_row_multi(\n"
    "    device const float2 *in, device float2 *out, device const float2 *tw,\n"
    "    constant gpu_row_params &p, uint tgid, ushort tid,\n"
    "    threadgroup float2 *sm)\n"
    "{\n"
    "    const uint T = N / 8u;\n"
    "    uint local_b = uint(tid) / T;\n"
    "    uint t = uint(tid) & (T - 1u);\n"
    "    uint b = tgid * K + local_b;\n"
    "    uint base = local_b * N;\n"
    "    bool active = (b < p.count);\n"
    "    if (active) {\n"
    "        device const float2 *xi = in + ulong(b) * N;\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            uint idx = t + u * T;\n"
    "            sm[base + swz16(idx)] = xi[idx];\n"
    "        }\n"
    "    } else {\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            sm[base + swz16(t + u * T)] = float2(0.0f);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_sm_exec<N>(sm, base, t, tw);\n"
    "    if (active) {\n"
    "        float sc = p.scale;\n"
    "        if (p.flags != 0u) {\n"
    "            uint tr = p.tr_rows;\n"
    "            for (uint u = 0u; u < 8u; u++) {\n"
    "                uint idx = t + u * T;\n"
    "                out[ulong(idx) * tr + b] = sm[base + swz16(idx)] * sc;\n"
    "            }\n"
    "        } else {\n"
    "            device float2 *xo = out + ulong(b) * p.out_stride;\n"
    "            for (uint u = 0u; u < 8u; u++) {\n"
    "                uint idx = t + u * T;\n"
    "                xo[idx] = sm[base + swz16(idx)] * sc;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "#define DEF_ROW_KERNEL(N, K)                                               \\\n"
    "kernel void fft_row_##N(                                                   \\\n"
    "    device const float2 *in [[buffer(0)]],                                 \\\n"
    "    device float2 *out [[buffer(1)]],                                      \\\n"
    "    device const float2 *tw [[buffer(2)]],                                 \\\n"
    "    constant gpu_row_params &p [[buffer(3)]],                              \\\n"
    "    uint tgid [[threadgroup_position_in_grid]],                            \\\n"
    "    ushort tid [[thread_index_in_threadgroup]])                            \\\n"
    "{                                                                          \\\n"
    "    threadgroup float2 sm[(N) * (K)];                                      \\\n"
    "    run_row_multi<(N), (K)>(in, out, tw, p, tgid, tid, sm);                \\\n"
    "}\n"
    "\n"
    "DEF_ROW_KERNEL(16, 32)\n"
    "DEF_ROW_KERNEL(32, 16)\n"
    "DEF_ROW_KERNEL(64, 8)\n"
    "DEF_ROW_KERNEL(128, 4)\n"
    "DEF_ROW_KERNEL(256, 4)\n"
    "\n"
    "// Specialized 3-barrier radix-8^3 512-pt Row/1D FFT (64T, 4 KiB smem)\n"
    "kernel void fft_row_512(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]],\n"
    "    constant gpu_row_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tgid >= p.count) return;\n"
    "    threadgroup float2 sm[512];\n"
    "    device const float2 *xi = in + ulong(tgid) * 512u;\n"
    "    {\n"
    "        float2 v0=xi[tid+  0u], v1=xi[tid+ 64u], v2=xi[tid+128u], v3=xi[tid+192u];\n"
    "        float2 v4=xi[tid+256u], v5=xi[tid+320u], v6=xi[tid+384u], v7=xi[tid+448u];\n"
    "        radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "        uint o0 = uint(tid) * 8u;\n"
    "        sm[swz16(o0+0u)]=v0; sm[swz16(o0+1u)]=v1; sm[swz16(o0+2u)]=v2; sm[swz16(o0+3u)]=v3;\n"
    "        sm[swz16(o0+4u)]=v4; sm[swz16(o0+5u)]=v5; sm[swz16(o0+6u)]=v6; sm[swz16(o0+7u)]=v7;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    stage_r8_sm<512u, 8u, 8u>(sm, 0u, tid, tw);\n"
    "    uint r = uint(tid);\n"
    "    float2 z0 = sm[swz16(r +   0u)];\n"
    "    float2 z1 = cmul(sm[swz16(r +  64u)], tw[(1u * r) & 511u]);\n"
    "    float2 z2 = cmul(sm[swz16(r + 128u)], tw[(2u * r) & 511u]);\n"
    "    float2 z3 = cmul(sm[swz16(r + 192u)], tw[(3u * r) & 511u]);\n"
    "    float2 z4 = cmul(sm[swz16(r + 256u)], tw[(4u * r) & 511u]);\n"
    "    float2 z5 = cmul(sm[swz16(r + 320u)], tw[(5u * r) & 511u]);\n"
    "    float2 z6 = cmul(sm[swz16(r + 384u)], tw[(6u * r) & 511u]);\n"
    "    float2 z7 = cmul(sm[swz16(r + 448u)], tw[(7u * r) & 511u]);\n"
    "    radix8(z0, z1, z2, z3, z4, z5, z6, z7);\n"
    "    float sc = p.scale;\n"
    "    z0*=sc; z1*=sc; z2*=sc; z3*=sc; z4*=sc; z5*=sc; z6*=sc; z7*=sc;\n"
    "    if (p.flags != 0u) {\n"
    "        uint tr = p.tr_rows;\n"
    "        out[ulong(r+  0u)*tr+tgid]=z0; out[ulong(r+ 64u)*tr+tgid]=z1;\n"
    "        out[ulong(r+128u)*tr+tgid]=z2; out[ulong(r+192u)*tr+tgid]=z3;\n"
    "        out[ulong(r+256u)*tr+tgid]=z4; out[ulong(r+320u)*tr+tgid]=z5;\n"
    "        out[ulong(r+384u)*tr+tgid]=z6; out[ulong(r+448u)*tr+tgid]=z7;\n"
    "    } else {\n"
    "        device float2 *xo = out + ulong(tgid) * p.out_stride;\n"
    "        xo[r+  0u]=z0; xo[r+ 64u]=z1; xo[r+128u]=z2; xo[r+192u]=z3;\n"
    "        xo[r+256u]=z4; xo[r+320u]=z5; xo[r+384u]=z6; xo[r+448u]=z7;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Specialized radix-16 x radix-16 x radix-8 2048-pt Row/1D FFT (128T, 16 KiB, 2 barriers)\n"
    "kernel void fft_row_2048(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]],\n"
    "    constant gpu_row_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tgid >= p.count) return;\n"
    "    threadgroup float2 sm[2048];\n"
    "    device const float2 *xi = in + ulong(tgid) * 2048u;\n"
    "    {\n"
    "        float2 v0=xi[tid+0u],     v1=xi[tid+128u],  v2=xi[tid+256u],  v3=xi[tid+384u];\n"
    "        float2 v4=xi[tid+512u],   v5=xi[tid+640u],  v6=xi[tid+768u],  v7=xi[tid+896u];\n"
    "        float2 v8=xi[tid+1024u],  v9=xi[tid+1152u], v10=xi[tid+1280u],v11=xi[tid+1408u];\n"
    "        float2 v12=xi[tid+1536u], v13=xi[tid+1664u],v14=xi[tid+1792u],v15=xi[tid+1920u];\n"
    "        radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "        uint o0 = uint(tid) * 16u;\n"
    "        sm[swz16(o0+0u)]=v0;  sm[swz16(o0+1u)]=v1;  sm[swz16(o0+2u)]=v2;  sm[swz16(o0+3u)]=v3;\n"
    "        sm[swz16(o0+4u)]=v4;  sm[swz16(o0+5u)]=v5;  sm[swz16(o0+6u)]=v6;  sm[swz16(o0+7u)]=v7;\n"
    "        sm[swz16(o0+8u)]=v8;  sm[swz16(o0+9u)]=v9;  sm[swz16(o0+10u)]=v10;sm[swz16(o0+11u)]=v11;\n"
    "        sm[swz16(o0+12u)]=v12;sm[swz16(o0+13u)]=v13;sm[swz16(o0+14u)]=v14;sm[swz16(o0+15u)]=v15;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    stage_r16_sm<2048u, 16u, 8u>(sm, 0u, tid, tw);\n"
    "    float sc = p.scale;\n"
    "    for (uint u = 0u; u < 2u; u++) {\n"
    "        uint r = uint(tid) + u * 128u;\n"
    "        float2 z0 = sm[swz16(r +    0u)];\n"
    "        float2 z1 = cmul(sm[swz16(r +  256u)], tw[(1u * r) & 2047u]);\n"
    "        float2 z2 = cmul(sm[swz16(r +  512u)], tw[(2u * r) & 2047u]);\n"
    "        float2 z3 = cmul(sm[swz16(r +  768u)], tw[(3u * r) & 2047u]);\n"
    "        float2 z4 = cmul(sm[swz16(r + 1024u)], tw[(4u * r) & 2047u]);\n"
    "        float2 z5 = cmul(sm[swz16(r + 1280u)], tw[(5u * r) & 2047u]);\n"
    "        float2 z6 = cmul(sm[swz16(r + 1536u)], tw[(6u * r) & 2047u]);\n"
    "        float2 z7 = cmul(sm[swz16(r + 1792u)], tw[(7u * r) & 2047u]);\n"
    "        radix8(z0, z1, z2, z3, z4, z5, z6, z7);\n"
    "        z0*=sc; z1*=sc; z2*=sc; z3*=sc; z4*=sc; z5*=sc; z6*=sc; z7*=sc;\n"
    "        if (p.flags != 0u) {\n"
    "            uint tr = p.tr_rows;\n"
    "            out[ulong(r +    0u) * tr + tgid] = z0; out[ulong(r +  256u) * tr + tgid] = z1;\n"
    "            out[ulong(r +  512u) * tr + tgid] = z2; out[ulong(r +  768u) * tr + tgid] = z3;\n"
    "            out[ulong(r + 1024u) * tr + tgid] = z4; out[ulong(r + 1280u) * tr + tgid] = z5;\n"
    "            out[ulong(r + 1536u) * tr + tgid] = z6; out[ulong(r + 1792u) * tr + tgid] = z7;\n"
    "        } else {\n"
    "            device float2 *xo = out + ulong(tgid) * p.out_stride;\n"
    "            xo[r +    0u] = z0; xo[r +  256u] = z1; xo[r +  512u] = z2; xo[r +  768u] = z3;\n"
    "            xo[r + 1024u] = z4; xo[r + 1280u] = z5; xo[r + 1536u] = z6; xo[r + 1792u] = z7;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Specialized zero-spill radix-16 1024-pt Row/1D FFT (64T, 8 KiB smem, 2 barriers!)\n"
    "kernel void fft_row_1024(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]],\n"
    "    constant gpu_row_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tgid >= p.count) return;\n"
    "    threadgroup float2 sm[1024];\n"
    "    device const float2 *xi = in + ulong(tgid) * 1024u;\n"
    "    float2 v0=xi[tid+0u],    v1=xi[tid+64u],   v2=xi[tid+128u],  v3=xi[tid+192u];\n"
    "    float2 v4=xi[tid+256u],  v5=xi[tid+320u],  v6=xi[tid+384u],  v7=xi[tid+448u];\n"
    "    float2 v8=xi[tid+512u],  v9=xi[tid+576u],  v10=xi[tid+640u], v11=xi[tid+704u];\n"
    "    float2 v12=xi[tid+768u], v13=xi[tid+832u], v14=xi[tid+896u], v15=xi[tid+960u];\n"
    "    radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    uint o0 = uint(tid) * 16u;\n"
    "    sm[swz16(o0+0u)]=v0;  sm[swz16(o0+1u)]=v1;  sm[swz16(o0+2u)]=v2;  sm[swz16(o0+3u)]=v3;\n"
    "    sm[swz16(o0+4u)]=v4;  sm[swz16(o0+5u)]=v5;  sm[swz16(o0+6u)]=v6;  sm[swz16(o0+7u)]=v7;\n"
    "    sm[swz16(o0+8u)]=v8;  sm[swz16(o0+9u)]=v9;  sm[swz16(o0+10u)]=v10;sm[swz16(o0+11u)]=v11;\n"
    "    sm[swz16(o0+12u)]=v12;sm[swz16(o0+13u)]=v13;sm[swz16(o0+14u)]=v14;sm[swz16(o0+15u)]=v15;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    stage_r16_sm<1024u, 16u, 4u>(sm, 0u, tid, tw);\n"
    "    float sc = p.scale;\n"
    "    for (uint u = 0u; u < 4u; u++) {\n"
    "        uint r = uint(tid) + u * 64u;\n"
    "        float2 z0 = sm[swz16(r)];\n"
    "        float2 z1 = cmul(sm[swz16(r + 256u)], tw[r]);\n"
    "        float2 z2 = cmul(sm[swz16(r + 512u)], tw[(2u * r) & 1023u]);\n"
    "        float2 z3 = cmul(sm[swz16(r + 768u)], tw[(3u * r) & 1023u]);\n"
    "        radix4(z0, z1, z2, z3);\n"
    "        z0 *= sc; z1 *= sc; z2 *= sc; z3 *= sc;\n"
    "        if (p.flags != 0u) {\n"
    "            uint tr = p.tr_rows;\n"
    "            out[ulong(r +   0u) * tr + tgid] = z0;\n"
    "            out[ulong(r + 256u) * tr + tgid] = z1;\n"
    "            out[ulong(r + 512u) * tr + tgid] = z2;\n"
    "            out[ulong(r + 768u) * tr + tgid] = z3;\n"
    "        } else {\n"
    "            device float2 *xo = out + ulong(tgid) * p.out_stride;\n"
    "            xo[r + 0u] = z0; xo[r + 256u] = z1; xo[r + 512u] = z2; xo[r + 768u] = z3;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Specialized radix-16 4096-pt 1D/Row FFT (256T, 32 KiB smem, 228 GB/s!)\n"
    "kernel void fft_row_4096_r16(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]],\n"
    "    constant gpu_row_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tgid >= p.count) return;\n"
    "    threadgroup float2 sm[4096];\n"
    "    device const float2 *xi = in + ulong(tgid) * 4096u;\n"
    "    float2 v0=xi[tid+0u],     v1=xi[tid+256u],  v2=xi[tid+512u],  v3=xi[tid+768u];\n"
    "    float2 v4=xi[tid+1024u],  v5=xi[tid+1280u], v6=xi[tid+1536u], v7=xi[tid+1792u];\n"
    "    float2 v8=xi[tid+2048u],  v9=xi[tid+2304u], v10=xi[tid+2560u],v11=xi[tid+2816u];\n"
    "    float2 v12=xi[tid+3072u], v13=xi[tid+3328u],v14=xi[tid+3584u],v15=xi[tid+3840u];\n"
    "    radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    uint o0 = uint(tid) * 16u;\n"
    "    sm[swz16(o0+0u)]=v0;  sm[swz16(o0+1u)]=v1;  sm[swz16(o0+2u)]=v2;  sm[swz16(o0+3u)]=v3;\n"
    "    sm[swz16(o0+4u)]=v4;  sm[swz16(o0+5u)]=v5;  sm[swz16(o0+6u)]=v6;  sm[swz16(o0+7u)]=v7;\n"
    "    sm[swz16(o0+8u)]=v8;  sm[swz16(o0+9u)]=v9;  sm[swz16(o0+10u)]=v10;sm[swz16(o0+11u)]=v11;\n"
    "    sm[swz16(o0+12u)]=v12;sm[swz16(o0+13u)]=v13;sm[swz16(o0+14u)]=v14;sm[swz16(o0+15u)]=v15;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    stage_r16_sm<4096u, 16u, 16u>(sm, 0u, tid, tw);\n"
    "    uint r = uint(tid);\n"
    "    v0=sm[swz16(r+0u)];\n"
    "    v1=cmul(sm[swz16(r+256u)],  tw[(1u*r)&4095u]);\n"
    "    v2=cmul(sm[swz16(r+512u)],  tw[(2u*r)&4095u]);\n"
    "    v3=cmul(sm[swz16(r+768u)],  tw[(3u*r)&4095u]);\n"
    "    v4=cmul(sm[swz16(r+1024u)], tw[(4u*r)&4095u]);\n"
    "    v5=cmul(sm[swz16(r+1280u)], tw[(5u*r)&4095u]);\n"
    "    v6=cmul(sm[swz16(r+1536u)], tw[(6u*r)&4095u]);\n"
    "    v7=cmul(sm[swz16(r+1792u)], tw[(7u*r)&4095u]);\n"
    "    v8=cmul(sm[swz16(r+2048u)], tw[(8u*r)&4095u]);\n"
    "    v9=cmul(sm[swz16(r+2304u)], tw[(9u*r)&4095u]);\n"
    "    v10=cmul(sm[swz16(r+2560u)],tw[(10u*r)&4095u]);\n"
    "    v11=cmul(sm[swz16(r+2816u)],tw[(11u*r)&4095u]);\n"
    "    v12=cmul(sm[swz16(r+3072u)],tw[(12u*r)&4095u]);\n"
    "    v13=cmul(sm[swz16(r+3328u)],tw[(13u*r)&4095u]);\n"
    "    v14=cmul(sm[swz16(r+3584u)],tw[(14u*r)&4095u]);\n"
    "    v15=cmul(sm[swz16(r+3840u)],tw[(15u*r)&4095u]);\n"
    "    radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    float sc = p.scale;\n"
    "    device float2 *xo = out + ulong(tgid) * p.out_stride;\n"
    "    xo[r+0u]=v0*sc;    xo[r+256u]=v1*sc;  xo[r+512u]=v2*sc;  xo[r+768u]=v3*sc;\n"
    "    xo[r+1024u]=v4*sc; xo[r+1280u]=v5*sc; xo[r+1536u]=v6*sc; xo[r+1792u]=v7*sc;\n"
    "    xo[r+2048u]=v8*sc; xo[r+2304u]=v9*sc; xo[r+2560u]=v10*sc;xo[r+2816u]=v11*sc;\n"
    "    xo[r+3072u]=v12*sc;xo[r+3328u]=v13*sc;xo[r+3584u]=v14*sc;xo[r+3840u]=v15*sc;\n"
    "}\n"
    "\n"
    "// Specialized radix-8 4096-pt Row FFT with transposed store (512T, optimal for 2D 4096^2!)\n"
    "kernel void fft_row_4096_r8(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]],\n"
    "    constant gpu_row_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tgid >= p.count) return;\n"
    "    threadgroup float2 sm[4096];\n"
    "    device const float2 *xi = in + ulong(tgid) * 4096u;\n"
    "    float2 v0=xi[tid],       v1=xi[tid+512u],  v2=xi[tid+1024u], v3=xi[tid+1536u];\n"
    "    float2 v4=xi[tid+2048u], v5=xi[tid+2560u], v6=xi[tid+3072u], v7=xi[tid+3584u];\n"
    "    radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "    uint o0 = uint(tid) * 8u;\n"
    "    sm[swz16(o0+0u)]=v0; sm[swz16(o0+1u)]=v1; sm[swz16(o0+2u)]=v2; sm[swz16(o0+3u)]=v3;\n"
    "    sm[swz16(o0+4u)]=v4; sm[swz16(o0+5u)]=v5; sm[swz16(o0+6u)]=v6; sm[swz16(o0+7u)]=v7;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    stage_r8_sm<4096u, 8u, 64u>(sm, 0u, tid, tw);\n"
    "    stage_r8_sm<4096u, 64u, 8u>(sm, 0u, tid, tw);\n"
    "    uint r = uint(tid);\n"
    "    v0=sm[swz16(r+0u)];\n"
    "    v1=cmul(sm[swz16(r+512u)],  tw[(1u*r)&4095u]);\n"
    "    v2=cmul(sm[swz16(r+1024u)], tw[(2u*r)&4095u]);\n"
    "    v3=cmul(sm[swz16(r+1536u)], tw[(3u*r)&4095u]);\n"
    "    v4=cmul(sm[swz16(r+2048u)], tw[(4u*r)&4095u]);\n"
    "    v5=cmul(sm[swz16(r+2560u)], tw[(5u*r)&4095u]);\n"
    "    v6=cmul(sm[swz16(r+3072u)], tw[(6u*r)&4095u]);\n"
    "    v7=cmul(sm[swz16(r+3584u)], tw[(7u*r)&4095u]);\n"
    "    radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "    float sc = p.scale;\n"
    "    v0*=sc; v1*=sc; v2*=sc; v3*=sc; v4*=sc; v5*=sc; v6*=sc; v7*=sc;\n"
    "    if (p.flags != 0u) {\n"
    "        uint tr = p.tr_rows;\n"
    "        out[ulong(r+   0u)*tr + tgid] = v0; out[ulong(r+ 512u)*tr + tgid] = v1;\n"
    "        out[ulong(r+1024u)*tr + tgid] = v2; out[ulong(r+1536u)*tr + tgid] = v3;\n"
    "        out[ulong(r+2048u)*tr + tgid] = v4; out[ulong(r+2560u)*tr + tgid] = v5;\n"
    "        out[ulong(r+3072u)*tr + tgid] = v6; out[ulong(r+3584u)*tr + tgid] = v7;\n"
    "    } else {\n"
    "        device float2 *xo = out + ulong(tgid) * p.out_stride;\n"
    "        xo[r+0u]=v0; xo[r+512u]=v1; xo[r+1024u]=v2; xo[r+1536u]=v3;\n"
    "        xo[r+2048u]=v4; xo[r+2560u]=v5; xo[r+3072u]=v6; xo[r+3584u]=v7;\n"
    "    }\n"
    "}\n";

static const char fft_metal_part3[] =
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// Multi-Column Coalesced Column FFTs (Four-Step Bailey & 2D In-Place Cols)\n"
    "// ----------------------------------------------------------------------\n"
    "template<uint N1, uint B>\n"
    "static inline void run_col_multi(\n"
    "    device const float2 *in, device float2 *out, device const float2 *tw,\n"
    "    constant gpu_col_params &p, uint2 tgid, ushort tid,\n"
    "    threadgroup float2 *sm)\n"
    "{\n"
    "    const uint T = N1 / 8u;\n"
    "    uint cl = uint(tid) & (B - 1u);\n"
    "    uint t = uint(tid) / B;\n"
    "    uint col = tgid.x * B + cl;\n"
    "    uint b = tgid.y;\n"
    "    uint base = cl * N1;\n"
    "    bool active = (b < p.batch && col < p.n2);\n"
    "    device const float2 *xi = in + ulong(b) * p.in_slice;\n"
    "    device float2 *xo = out + ulong(b) * p.out_slice;\n"
    "    if (active) {\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            uint row = t + u * T;\n"
    "            sm[base + swz16(row)] = xi[ulong(row) * p.n2 + col];\n"
    "        }\n"
    "    } else {\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            sm[base + swz16(t + u * T)] = float2(0.0f);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_sm_exec<N1>(sm, base, t, tw);\n"
    "    if (active) {\n"
    "        float sc = p.scale;\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            uint row = t + u * T;\n"
    "            float2 val = sm[base + swz16(row)] * sc;\n"
    "            if (p.do_twid != 0u) {\n"
    "                uint prod = (row * col) & p.n_mask;\n"
    "                val = cmul(val, tw_sincos(float(prod) * p.angle_step));\n"
    "            }\n"
    "            if (p.wr_tr != 0u) {\n"
    "                xo[ulong(col) * N1 + row] = val;\n"
    "            } else {\n"
    "                xo[ulong(row) * p.n2 + col] = val;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "#define DEF_COL_KERNEL(N1, B)                                              \\\n"
    "kernel void fft_col_##N1(                                                  \\\n"
    "    device const float2 *in [[buffer(0)]],                                 \\\n"
    "    device float2 *out [[buffer(1)]],                                      \\\n"
    "    device const float2 *tw [[buffer(2)]],                                 \\\n"
    "    constant gpu_col_params &p [[buffer(3)]],                              \\\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],                           \\\n"
    "    ushort tid [[thread_index_in_threadgroup]])                            \\\n"
    "{                                                                          \\\n"
    "    threadgroup float2 sm[(N1) * (B)];                                     \\\n"
    "    run_col_multi<(N1), (B)>(in, out, tw, p, tgid, tid, sm);               \\\n"
    "}\n"
    "\n"
    "DEF_COL_KERNEL(16, 16)\n"
    "DEF_COL_KERNEL(32, 16)\n"
    "DEF_COL_KERNEL(64, 16)\n"
    "\n"
    "// Specialized 1-barrier radix-16 x radix-16 8-column 256-pt Column FFT (128T, 16 KiB)\n"
    "kernel void fft_col_256(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]],\n"
    "    constant gpu_col_params &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float2 sm[2048];\n"
    "    uint cl = uint(tid) & 7u, t = uint(tid) >> 3;\n"
    "    uint col = tgid.x * 8u + cl;\n"
    "    uint b = tgid.y;\n"
    "    uint base = cl * 256u;\n"
    "    bool active = (b < p.batch && col < p.n2);\n"
    "    device const float2 *xi = in + ulong(b) * p.in_slice;\n"
    "    device float2 *xo = out + ulong(b) * p.out_slice;\n"
    "    {\n"
    "        float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
    "        float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;\n"
    "        if (active) {\n"
    "            uint N2 = p.n2;\n"
    "            v0=xi[ulong(t+  0u)*N2+col]; v1=xi[ulong(t+ 16u)*N2+col];\n"
    "            v2=xi[ulong(t+ 32u)*N2+col]; v3=xi[ulong(t+ 48u)*N2+col];\n"
    "            v4=xi[ulong(t+ 64u)*N2+col]; v5=xi[ulong(t+ 80u)*N2+col];\n"
    "            v6=xi[ulong(t+ 96u)*N2+col]; v7=xi[ulong(t+112u)*N2+col];\n"
    "            v8=xi[ulong(t+128u)*N2+col]; v9=xi[ulong(t+144u)*N2+col];\n"
    "            v10=xi[ulong(t+160u)*N2+col];v11=xi[ulong(t+176u)*N2+col];\n"
    "            v12=xi[ulong(t+192u)*N2+col];v13=xi[ulong(t+208u)*N2+col];\n"
    "            v14=xi[ulong(t+224u)*N2+col];v15=xi[ulong(t+240u)*N2+col];\n"
    "        }\n"
    "        radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "        uint o0 = t * 16u;\n"
    "        sm[base+swz16(o0+ 0u)]=v0;  sm[base+swz16(o0+ 1u)]=v1;\n"
    "        sm[base+swz16(o0+ 2u)]=v2;  sm[base+swz16(o0+ 3u)]=v3;\n"
    "        sm[base+swz16(o0+ 4u)]=v4;  sm[base+swz16(o0+ 5u)]=v5;\n"
    "        sm[base+swz16(o0+ 6u)]=v6;  sm[base+swz16(o0+ 7u)]=v7;\n"
    "        sm[base+swz16(o0+ 8u)]=v8;  sm[base+swz16(o0+ 9u)]=v9;\n"
    "        sm[base+swz16(o0+10u)]=v10; sm[base+swz16(o0+11u)]=v11;\n"
    "        sm[base+swz16(o0+12u)]=v12; sm[base+swz16(o0+13u)]=v13;\n"
    "        sm[base+swz16(o0+14u)]=v14; sm[base+swz16(o0+15u)]=v15;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (active) {\n"
    "        uint r = t;\n"
    "        float2 z0  = sm[base + swz16(r +   0u)];\n"
    "        float2 z1  = cmul(sm[base + swz16(r +  16u)], tw[( 1u * r) & 255u]);\n"
    "        float2 z2  = cmul(sm[base + swz16(r +  32u)], tw[( 2u * r) & 255u]);\n"
    "        float2 z3  = cmul(sm[base + swz16(r +  48u)], tw[( 3u * r) & 255u]);\n"
    "        float2 z4  = cmul(sm[base + swz16(r +  64u)], tw[( 4u * r) & 255u]);\n"
    "        float2 z5  = cmul(sm[base + swz16(r +  80u)], tw[( 5u * r) & 255u]);\n"
    "        float2 z6  = cmul(sm[base + swz16(r +  96u)], tw[( 6u * r) & 255u]);\n"
    "        float2 z7  = cmul(sm[base + swz16(r + 112u)], tw[( 7u * r) & 255u]);\n"
    "        float2 z8  = cmul(sm[base + swz16(r + 128u)], tw[( 8u * r) & 255u]);\n"
    "        float2 z9  = cmul(sm[base + swz16(r + 144u)], tw[( 9u * r) & 255u]);\n"
    "        float2 z10 = cmul(sm[base + swz16(r + 160u)], tw[(10u * r) & 255u]);\n"
    "        float2 z11 = cmul(sm[base + swz16(r + 176u)], tw[(11u * r) & 255u]);\n"
    "        float2 z12 = cmul(sm[base + swz16(r + 192u)], tw[(12u * r) & 255u]);\n"
    "        float2 z13 = cmul(sm[base + swz16(r + 208u)], tw[(13u * r) & 255u]);\n"
    "        float2 z14 = cmul(sm[base + swz16(r + 224u)], tw[(14u * r) & 255u]);\n"
    "        float2 z15 = cmul(sm[base + swz16(r + 240u)], tw[(15u * r) & 255u]);\n"
    "        radix16(z0,z1,z2,z3,z4,z5,z6,z7,z8,z9,z10,z11,z12,z13,z14,z15);\n"
    "        float sc = p.scale;\n"
    "        z0*=sc; z1*=sc; z2*=sc; z3*=sc; z4*=sc; z5*=sc; z6*=sc; z7*=sc;\n"
    "        z8*=sc; z9*=sc; z10*=sc; z11*=sc; z12*=sc; z13*=sc; z14*=sc; z15*=sc;\n"
    "        if (p.do_twid != 0u) {\n"
    "            float2 w0 = tw_sincos(float((r * col) & p.n_mask) * p.angle_step);\n"
    "            float2 ws = tw_sincos(float((16u * col) & p.n_mask) * p.angle_step);\n"
    "            float2 w2 = cmul(ws, ws), w3 = cmul(w2, ws), w4 = cmul(w2, w2);\n"
    "            float2 b0 = w0, b1 = cmul(b0, w4), b2 = cmul(b1, w4), b3 = cmul(b2, w4);\n"
    "            z0=cmul(z0,b0);  z1=cmul(z1,cmul(b0,ws)); z2=cmul(z2,cmul(b0,w2)); z3=cmul(z3,cmul(b0,w3));\n"
    "            z4=cmul(z4,b1);  z5=cmul(z5,cmul(b1,ws)); z6=cmul(z6,cmul(b1,w2)); z7=cmul(z7,cmul(b1,w3));\n"
    "            z8=cmul(z8,b2);  z9=cmul(z9,cmul(b2,ws)); z10=cmul(z10,cmul(b2,w2));z11=cmul(z11,cmul(b2,w3));\n"
    "            z12=cmul(z12,b3);z13=cmul(z13,cmul(b3,ws));z14=cmul(z14,cmul(b3,w2));z15=cmul(z15,cmul(b3,w3));\n"
    "        }\n"
    "        uint N2 = p.n2;\n"
    "        if (p.wr_tr != 0u) {\n"
    "            device float2 *xr = xo + ulong(col) * 256u + r;\n"
    "            xr[  0u]=z0;  xr[ 16u]=z1;  xr[ 32u]=z2;  xr[ 48u]=z3;\n"
    "            xr[ 64u]=z4;  xr[ 80u]=z5;  xr[ 96u]=z6;  xr[112u]=z7;\n"
    "            xr[128u]=z8;  xr[144u]=z9;  xr[160u]=z10; xr[176u]=z11;\n"
    "            xr[192u]=z12; xr[208u]=z13; xr[224u]=z14; xr[240u]=z15;\n"
    "        } else {\n"
    "            xo[ulong(r+  0u)*N2+col]=z0;  xo[ulong(r+ 16u)*N2+col]=z1;\n"
    "            xo[ulong(r+ 32u)*N2+col]=z2;  xo[ulong(r+ 48u)*N2+col]=z3;\n"
    "            xo[ulong(r+ 64u)*N2+col]=z4;  xo[ulong(r+ 80u)*N2+col]=z5;\n"
    "            xo[ulong(r+ 96u)*N2+col]=z6;  xo[ulong(r+112u)*N2+col]=z7;\n"
    "            xo[ulong(r+128u)*N2+col]=z8;  xo[ulong(r+144u)*N2+col]=z9;\n"
    "            xo[ulong(r+160u)*N2+col]=z10; xo[ulong(r+176u)*N2+col]=z11;\n"
    "            xo[ulong(r+192u)*N2+col]=z12; xo[ulong(r+208u)*N2+col]=z13;\n"
    "            xo[ulong(r+224u)*N2+col]=z14; xo[ulong(r+240u)*N2+col]=z15;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Specialized 3-barrier radix-8^3 8-column 512-pt Column FFT (512T, 32 KiB)\n"
    "kernel void fft_col_512(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]],\n"
    "    constant gpu_col_params &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float2 sm[4096];\n"
    "    uint cl = uint(tid) & 7u, t = uint(tid) >> 3;\n"
    "    uint col = tgid.x * 8u + cl;\n"
    "    uint b = tgid.y;\n"
    "    uint base = cl * 512u;\n"
    "    bool active = (b < p.batch && col < p.n2);\n"
    "    device const float2 *xi = in + ulong(b) * p.in_slice;\n"
    "    device float2 *xo = out + ulong(b) * p.out_slice;\n"
    "    {\n"
    "        float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
    "        if (active) {\n"
    "            uint N2 = p.n2;\n"
    "            v0=xi[ulong(t+  0u)*N2+col]; v1=xi[ulong(t+ 64u)*N2+col];\n"
    "            v2=xi[ulong(t+128u)*N2+col]; v3=xi[ulong(t+192u)*N2+col];\n"
    "            v4=xi[ulong(t+256u)*N2+col]; v5=xi[ulong(t+320u)*N2+col];\n"
    "            v6=xi[ulong(t+384u)*N2+col]; v7=xi[ulong(t+448u)*N2+col];\n"
    "        }\n"
    "        radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "        uint o0 = t * 8u;\n"
    "        sm[base+swz16(o0+0u)]=v0; sm[base+swz16(o0+1u)]=v1;\n"
    "        sm[base+swz16(o0+2u)]=v2; sm[base+swz16(o0+3u)]=v3;\n"
    "        sm[base+swz16(o0+4u)]=v4; sm[base+swz16(o0+5u)]=v5;\n"
    "        sm[base+swz16(o0+6u)]=v6; sm[base+swz16(o0+7u)]=v7;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    stage_r8_sm<512u, 8u, 8u>(sm, base, t, tw);\n"
    "    if (active) {\n"
    "        uint r = t;\n"
    "        float2 z0 = sm[base + swz16(r +   0u)];\n"
    "        float2 z1 = cmul(sm[base + swz16(r +  64u)], tw[(1u * r) & 511u]);\n"
    "        float2 z2 = cmul(sm[base + swz16(r + 128u)], tw[(2u * r) & 511u]);\n"
    "        float2 z3 = cmul(sm[base + swz16(r + 192u)], tw[(3u * r) & 511u]);\n"
    "        float2 z4 = cmul(sm[base + swz16(r + 256u)], tw[(4u * r) & 511u]);\n"
    "        float2 z5 = cmul(sm[base + swz16(r + 320u)], tw[(5u * r) & 511u]);\n"
    "        float2 z6 = cmul(sm[base + swz16(r + 384u)], tw[(6u * r) & 511u]);\n"
    "        float2 z7 = cmul(sm[base + swz16(r + 448u)], tw[(7u * r) & 511u]);\n"
    "        radix8(z0, z1, z2, z3, z4, z5, z6, z7);\n"
    "        float sc = p.scale;\n"
    "        z0*=sc; z1*=sc; z2*=sc; z3*=sc; z4*=sc; z5*=sc; z6*=sc; z7*=sc;\n"
    "        if (p.do_twid != 0u) {\n"
    "            float2 w0 = tw_sincos(float((r * col) & p.n_mask) * p.angle_step);\n"
    "            float2 ws = tw_sincos(float((64u * col) & p.n_mask) * p.angle_step);\n"
    "            float2 w2 = cmul(ws, ws), w3 = cmul(w2, ws), w4 = cmul(w2, w2);\n"
    "            float2 b1 = cmul(w0, w4);\n"
    "            z0=cmul(z0,w0); z1=cmul(z1,cmul(w0,ws)); z2=cmul(z2,cmul(w0,w2)); z3=cmul(z3,cmul(w0,w3));\n"
    "            z4=cmul(z4,b1); z5=cmul(z5,cmul(b1,ws)); z6=cmul(z6,cmul(b1,w2)); z7=cmul(z7,cmul(b1,w3));\n"
    "        }\n"
    "        uint N2 = p.n2;\n"
    "        if (p.wr_tr != 0u) {\n"
    "            device float2 *xr = xo + ulong(col) * 512u + r;\n"
    "            xr[  0u]=z0; xr[ 64u]=z1; xr[128u]=z2; xr[192u]=z3;\n"
    "            xr[256u]=z4; xr[320u]=z5; xr[384u]=z6; xr[448u]=z7;\n"
    "        } else {\n"
    "            xo[ulong(r+  0u)*N2+col]=z0; xo[ulong(r+ 64u)*N2+col]=z1;\n"
    "            xo[ulong(r+128u)*N2+col]=z2; xo[ulong(r+192u)*N2+col]=z3;\n"
    "            xo[ulong(r+256u)*N2+col]=z4; xo[ulong(r+320u)*N2+col]=z5;\n"
    "            xo[ulong(r+384u)*N2+col]=z6; xo[ulong(r+448u)*N2+col]=z7;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Specialized 1-barrier radix-16 x radix-8 16-column 128-pt Column FFT (128T, 16 KiB)\n"
    "kernel void fft_col_128(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]],\n"
    "    constant gpu_col_params &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float2 sm[2048];\n"
    "    uint cl = uint(tid) & 15u, t = uint(tid) >> 4;\n"
    "    uint col = tgid.x * 16u + cl;\n"
    "    uint b = tgid.y;\n"
    "    uint base = cl * 128u;\n"
    "    bool active = (b < p.batch && col < p.n2);\n"
    "    device const float2 *xi = in + ulong(b) * p.in_slice;\n"
    "    device float2 *xo = out + ulong(b) * p.out_slice;\n"
    "    {\n"
    "        float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
    "        float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;\n"
    "        if (active) {\n"
    "            uint N2 = p.n2;\n"
    "            v0=xi[ulong(t+  0u)*N2+col]; v1=xi[ulong(t+  8u)*N2+col];\n"
    "            v2=xi[ulong(t+ 16u)*N2+col]; v3=xi[ulong(t+ 24u)*N2+col];\n"
    "            v4=xi[ulong(t+ 32u)*N2+col]; v5=xi[ulong(t+ 40u)*N2+col];\n"
    "            v6=xi[ulong(t+ 48u)*N2+col]; v7=xi[ulong(t+ 56u)*N2+col];\n"
    "            v8=xi[ulong(t+ 64u)*N2+col]; v9=xi[ulong(t+ 72u)*N2+col];\n"
    "            v10=xi[ulong(t+ 80u)*N2+col];v11=xi[ulong(t+ 88u)*N2+col];\n"
    "            v12=xi[ulong(t+ 96u)*N2+col];v13=xi[ulong(t+104u)*N2+col];\n"
    "            v14=xi[ulong(t+112u)*N2+col];v15=xi[ulong(t+120u)*N2+col];\n"
    "        }\n"
    "        radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "        uint o0 = t * 16u;\n"
    "        sm[base+swz16(o0+ 0u)]=v0;  sm[base+swz16(o0+ 1u)]=v1;\n"
    "        sm[base+swz16(o0+ 2u)]=v2;  sm[base+swz16(o0+ 3u)]=v3;\n"
    "        sm[base+swz16(o0+ 4u)]=v4;  sm[base+swz16(o0+ 5u)]=v5;\n"
    "        sm[base+swz16(o0+ 6u)]=v6;  sm[base+swz16(o0+ 7u)]=v7;\n"
    "        sm[base+swz16(o0+ 8u)]=v8;  sm[base+swz16(o0+ 9u)]=v9;\n"
    "        sm[base+swz16(o0+10u)]=v10; sm[base+swz16(o0+11u)]=v11;\n"
    "        sm[base+swz16(o0+12u)]=v12; sm[base+swz16(o0+13u)]=v13;\n"
    "        sm[base+swz16(o0+14u)]=v14; sm[base+swz16(o0+15u)]=v15;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (active) {\n"
    "        float sc = p.scale;\n"
    "        uint N2 = p.n2;\n"
    "        for (uint u = 0u; u < 2u; u++) {\n"
    "            uint r = t + u * 8u;\n"
    "            float2 z0 = sm[base + swz16(r +   0u)];\n"
    "            float2 z1 = cmul(sm[base + swz16(r +  16u)], tw[(1u * r) & 127u]);\n"
    "            float2 z2 = cmul(sm[base + swz16(r +  32u)], tw[(2u * r) & 127u]);\n"
    "            float2 z3 = cmul(sm[base + swz16(r +  48u)], tw[(3u * r) & 127u]);\n"
    "            float2 z4 = cmul(sm[base + swz16(r +  64u)], tw[(4u * r) & 127u]);\n"
    "            float2 z5 = cmul(sm[base + swz16(r +  80u)], tw[(5u * r) & 127u]);\n"
    "            float2 z6 = cmul(sm[base + swz16(r +  96u)], tw[(6u * r) & 127u]);\n"
    "            float2 z7 = cmul(sm[base + swz16(r + 112u)], tw[(7u * r) & 127u]);\n"
    "            radix8(z0, z1, z2, z3, z4, z5, z6, z7);\n"
    "            z0*=sc; z1*=sc; z2*=sc; z3*=sc; z4*=sc; z5*=sc; z6*=sc; z7*=sc;\n"
    "            if (p.do_twid != 0u) {\n"
    "                z0 = cmul(z0, tw_sincos(float(((r +   0u) * col) & p.n_mask) * p.angle_step));\n"
    "                z1 = cmul(z1, tw_sincos(float(((r +  16u) * col) & p.n_mask) * p.angle_step));\n"
    "                z2 = cmul(z2, tw_sincos(float(((r +  32u) * col) & p.n_mask) * p.angle_step));\n"
    "                z3 = cmul(z3, tw_sincos(float(((r +  48u) * col) & p.n_mask) * p.angle_step));\n"
    "                z4 = cmul(z4, tw_sincos(float(((r +  64u) * col) & p.n_mask) * p.angle_step));\n"
    "                z5 = cmul(z5, tw_sincos(float(((r +  80u) * col) & p.n_mask) * p.angle_step));\n"
    "                z6 = cmul(z6, tw_sincos(float(((r +  96u) * col) & p.n_mask) * p.angle_step));\n"
    "                z7 = cmul(z7, tw_sincos(float(((r + 112u) * col) & p.n_mask) * p.angle_step));\n"
    "            }\n"
    "            if (p.wr_tr != 0u) {\n"
    "                xo[ulong(col)*128u+r+  0u]=z0; xo[ulong(col)*128u+r+ 16u]=z1;\n"
    "                xo[ulong(col)*128u+r+ 32u]=z2; xo[ulong(col)*128u+r+ 48u]=z3;\n"
    "                xo[ulong(col)*128u+r+ 64u]=z4; xo[ulong(col)*128u+r+ 80u]=z5;\n"
    "                xo[ulong(col)*128u+r+ 96u]=z6; xo[ulong(col)*128u+r+112u]=z7;\n"
    "            } else {\n"
    "                xo[ulong(r+  0u)*N2+col]=z0; xo[ulong(r+ 16u)*N2+col]=z1;\n"
    "                xo[ulong(r+ 32u)*N2+col]=z2; xo[ulong(r+ 48u)*N2+col]=z3;\n"
    "                xo[ulong(r+ 64u)*N2+col]=z4; xo[ulong(r+ 80u)*N2+col]=z5;\n"
    "                xo[ulong(r+ 96u)*N2+col]=z6; xo[ulong(r+112u)*N2+col]=z7;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Specialized 2-barrier radix-16 x radix-16 x radix-8 2-column 2048-pt Column FFT (256T, 32 KiB)\n"
    "kernel void fft_col_2048(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]],\n"
    "    constant gpu_col_params &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float2 sm[4096];\n"
    "    uint cl = uint(tid) & 1u, t = uint(tid) >> 1;\n"
    "    uint col = tgid.x * 2u + cl;\n"
    "    uint b = tgid.y;\n"
    "    uint base = cl * 2048u;\n"
    "    bool active = (b < p.batch && col < p.n2);\n"
    "    device const float2 *xi = in + ulong(b) * p.in_slice;\n"
    "    device float2 *xo = out + ulong(b) * p.out_slice;\n"
    "    {\n"
    "        float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
    "        float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;\n"
    "        if (active) {\n"
    "            uint N2 = p.n2;\n"
    "            v0=xi[ulong(t+   0u)*N2+col]; v1=xi[ulong(t+ 128u)*N2+col];\n"
    "            v2=xi[ulong(t+ 256u)*N2+col]; v3=xi[ulong(t+ 384u)*N2+col];\n"
    "            v4=xi[ulong(t+ 512u)*N2+col]; v5=xi[ulong(t+ 640u)*N2+col];\n"
    "            v6=xi[ulong(t+ 768u)*N2+col]; v7=xi[ulong(t+ 896u)*N2+col];\n"
    "            v8=xi[ulong(t+1024u)*N2+col]; v9=xi[ulong(t+1152u)*N2+col];\n"
    "            v10=xi[ulong(t+1280u)*N2+col];v11=xi[ulong(t+1408u)*N2+col];\n"
    "            v12=xi[ulong(t+1536u)*N2+col];v13=xi[ulong(t+1664u)*N2+col];\n"
    "            v14=xi[ulong(t+1792u)*N2+col];v15=xi[ulong(t+1920u)*N2+col];\n"
    "        }\n"
    "        radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "        uint o0 = t * 16u;\n"
    "        sm[base+swz16(o0+ 0u)]=v0;  sm[base+swz16(o0+ 1u)]=v1;\n"
    "        sm[base+swz16(o0+ 2u)]=v2;  sm[base+swz16(o0+ 3u)]=v3;\n"
    "        sm[base+swz16(o0+ 4u)]=v4;  sm[base+swz16(o0+ 5u)]=v5;\n"
    "        sm[base+swz16(o0+ 6u)]=v6;  sm[base+swz16(o0+ 7u)]=v7;\n"
    "        sm[base+swz16(o0+ 8u)]=v8;  sm[base+swz16(o0+ 9u)]=v9;\n"
    "        sm[base+swz16(o0+10u)]=v10; sm[base+swz16(o0+11u)]=v11;\n"
    "        sm[base+swz16(o0+12u)]=v12; sm[base+swz16(o0+13u)]=v13;\n"
    "        sm[base+swz16(o0+14u)]=v14; sm[base+swz16(o0+15u)]=v15;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    stage_r16_sm<2048u, 16u, 8u>(sm, base, t, tw);\n"
    "    if (active) {\n"
    "        float sc = p.scale;\n"
    "        uint N2 = p.n2;\n"
    "        for (uint u = 0u; u < 2u; u++) {\n"
    "            uint r = t + u * 128u;\n"
    "            float2 z0 = sm[base + swz16(r +    0u)];\n"
    "            float2 z1 = cmul(sm[base + swz16(r +  256u)], tw[(1u * r) & 2047u]);\n"
    "            float2 z2 = cmul(sm[base + swz16(r +  512u)], tw[(2u * r) & 2047u]);\n"
    "            float2 z3 = cmul(sm[base + swz16(r +  768u)], tw[(3u * r) & 2047u]);\n"
    "            float2 z4 = cmul(sm[base + swz16(r + 1024u)], tw[(4u * r) & 2047u]);\n"
    "            float2 z5 = cmul(sm[base + swz16(r + 1280u)], tw[(5u * r) & 2047u]);\n"
    "            float2 z6 = cmul(sm[base + swz16(r + 1536u)], tw[(6u * r) & 2047u]);\n"
    "            float2 z7 = cmul(sm[base + swz16(r + 1792u)], tw[(7u * r) & 2047u]);\n"
    "            radix8(z0, z1, z2, z3, z4, z5, z6, z7);\n"
    "            z0*=sc; z1*=sc; z2*=sc; z3*=sc; z4*=sc; z5*=sc; z6*=sc; z7*=sc;\n"
    "            if (p.do_twid != 0u) {\n"
    "                z0 = cmul(z0, tw_sincos(float(((r +    0u) * col) & p.n_mask) * p.angle_step));\n"
    "                z1 = cmul(z1, tw_sincos(float(((r +  256u) * col) & p.n_mask) * p.angle_step));\n"
    "                z2 = cmul(z2, tw_sincos(float(((r +  512u) * col) & p.n_mask) * p.angle_step));\n"
    "                z3 = cmul(z3, tw_sincos(float(((r +  768u) * col) & p.n_mask) * p.angle_step));\n"
    "                z4 = cmul(z4, tw_sincos(float(((r + 1024u) * col) & p.n_mask) * p.angle_step));\n"
    "                z5 = cmul(z5, tw_sincos(float(((r + 1280u) * col) & p.n_mask) * p.angle_step));\n"
    "                z6 = cmul(z6, tw_sincos(float(((r + 1536u) * col) & p.n_mask) * p.angle_step));\n"
    "                z7 = cmul(z7, tw_sincos(float(((r + 1792u) * col) & p.n_mask) * p.angle_step));\n"
    "            }\n"
    "            if (p.wr_tr != 0u) {\n"
    "                xo[ulong(col)*2048u+r+   0u]=z0; xo[ulong(col)*2048u+r+ 256u]=z1;\n"
    "                xo[ulong(col)*2048u+r+ 512u]=z2; xo[ulong(col)*2048u+r+ 768u]=z3;\n"
    "                xo[ulong(col)*2048u+r+1024u]=z4; xo[ulong(col)*2048u+r+1280u]=z5;\n"
    "                xo[ulong(col)*2048u+r+1536u]=z6; xo[ulong(col)*2048u+r+1792u]=z7;\n"
    "            } else {\n"
    "                xo[ulong(r+   0u)*N2+col]=z0; xo[ulong(r+ 256u)*N2+col]=z1;\n"
    "                xo[ulong(r+ 512u)*N2+col]=z2; xo[ulong(r+ 768u)*N2+col]=z3;\n"
    "                xo[ulong(r+1024u)*N2+col]=z4; xo[ulong(r+1280u)*N2+col]=z5;\n"
    "                xo[ulong(r+1536u)*N2+col]=z6; xo[ulong(r+1792u)*N2+col]=z7;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Specialized radix-16 4-column 1024-pt Column FFT (256T, 32 KiB smem, 170 us on 1M!)\n"
    "kernel void fft_col_1024(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]],\n"
    "    constant gpu_col_params &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float2 sm[4096];\n"
    "    uint cl = uint(tid) & 3u, t = uint(tid) >> 2;\n"
    "    uint col = tgid.x * 4u + cl;\n"
    "    uint b = tgid.y;\n"
    "    uint base = cl * 1024u;\n"
    "    bool active = (b < p.batch && col < p.n2);\n"
    "    device const float2 *xi = in + ulong(b) * p.in_slice;\n"
    "    device float2 *xo = out + ulong(b) * p.out_slice;\n"
    "    {\n"
    "        float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
    "        float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;\n"
    "        if (active) {\n"
    "            uint N2 = p.n2;\n"
    "            v0=xi[ulong(t+0u)*N2+col];   v1=xi[ulong(t+64u)*N2+col];\n"
    "            v2=xi[ulong(t+128u)*N2+col]; v3=xi[ulong(t+192u)*N2+col];\n"
    "            v4=xi[ulong(t+256u)*N2+col]; v5=xi[ulong(t+320u)*N2+col];\n"
    "            v6=xi[ulong(t+384u)*N2+col]; v7=xi[ulong(t+448u)*N2+col];\n"
    "            v8=xi[ulong(t+512u)*N2+col]; v9=xi[ulong(t+576u)*N2+col];\n"
    "            v10=xi[ulong(t+640u)*N2+col];v11=xi[ulong(t+704u)*N2+col];\n"
    "            v12=xi[ulong(t+768u)*N2+col];v13=xi[ulong(t+832u)*N2+col];\n"
    "            v14=xi[ulong(t+896u)*N2+col];v15=xi[ulong(t+960u)*N2+col];\n"
    "        }\n"
    "        radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "        uint o0 = t * 16u;\n"
    "        sm[base+swz16(o0+0u)]=v0;  sm[base+swz16(o0+1u)]=v1;  sm[base+swz16(o0+2u)]=v2;  sm[base+swz16(o0+3u)]=v3;\n"
    "        sm[base+swz16(o0+4u)]=v4;  sm[base+swz16(o0+5u)]=v5;  sm[base+swz16(o0+6u)]=v6;  sm[base+swz16(o0+7u)]=v7;\n"
    "        sm[base+swz16(o0+8u)]=v8;  sm[base+swz16(o0+9u)]=v9;  sm[base+swz16(o0+10u)]=v10;sm[base+swz16(o0+11u)]=v11;\n"
    "        sm[base+swz16(o0+12u)]=v12;sm[base+swz16(o0+13u)]=v13;sm[base+swz16(o0+14u)]=v14;sm[base+swz16(o0+15u)]=v15;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    stage_r16_sm<1024u, 16u, 4u>(sm, base, t, tw);\n"
    "    if (active) {\n"
    "        float sc = p.scale;\n"
    "        uint N2 = p.n2;\n"
    "        float2 wb = float2(1.0f, 0.0f), w64 = float2(1.0f, 0.0f);\n"
    "        float2 w256 = float2(1.0f, 0.0f), w512 = float2(1.0f, 0.0f), w768 = float2(1.0f, 0.0f);\n"
    "        if (p.do_twid != 0u) {\n"
    "            wb = tw_sincos(float((t * col) & p.n_mask) * p.angle_step);\n"
    "            w64 = tw_sincos(float((64u * col) & p.n_mask) * p.angle_step);\n"
    "            float2 w128 = cmul(w64, w64);\n"
    "            w256 = cmul(w128, w128);\n"
    "            w512 = cmul(w256, w256);\n"
    "            w768 = cmul(w512, w256);\n"
    "        }\n"
    "        for (uint u = 0u; u < 4u; u++) {\n"
    "            uint r = t + u * 64u;\n"
    "            float2 z0 = sm[base + swz16(r)];\n"
    "            float2 z1 = cmul(sm[base + swz16(r + 256u)], tw[r]);\n"
    "            float2 z2 = cmul(sm[base + swz16(r + 512u)], tw[(2u * r) & 1023u]);\n"
    "            float2 z3 = cmul(sm[base + swz16(r + 768u)], tw[(3u * r) & 1023u]);\n"
    "            radix4(z0, z1, z2, z3);\n"
    "            z0 *= sc; z1 *= sc; z2 *= sc; z3 *= sc;\n"
    "            if (p.do_twid != 0u) {\n"
    "                z0 = cmul(z0, wb);\n"
    "                z1 = cmul(z1, cmul(wb, w256));\n"
    "                z2 = cmul(z2, cmul(wb, w512));\n"
    "                z3 = cmul(z3, cmul(wb, w768));\n"
    "                wb = cmul(wb, w64);\n"
    "            }\n"
    "            if (p.wr_tr != 0u) {\n"
    "                xo[ulong(col) * 1024u + r +   0u] = z0;\n"
    "                xo[ulong(col) * 1024u + r + 256u] = z1;\n"
    "                xo[ulong(col) * 1024u + r + 512u] = z2;\n"
    "                xo[ulong(col) * 1024u + r + 768u] = z3;\n"
    "            } else {\n"
    "                xo[ulong(r +   0u) * N2 + col] = z0;\n"
    "                xo[ulong(r + 256u) * N2 + col] = z1;\n"
    "                xo[ulong(r + 512u) * N2 + col] = z2;\n"
    "                xo[ulong(r + 768u) * N2 + col] = z3;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char fft_metal_part4[] =
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// Fused Single-Pass R2C & C2R (N = 16 .. 8192 -> M = 8 .. 4096 in smem!)\n"
    "// Plus Split-Exchange Single-Pass R2C/C2R for N = 16384 (M = 8192)\n"
    "// Plus Standalone Large Hermitian Unpack / Pre-Pack (N >= 16384)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void fft_r2c_16(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    constant gpu_herm_params &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid >= p.batch) return;\n"
    "    device const float2 *xi = in + ulong(gid) * 8u;\n"
    "    device float2 *xo = out + ulong(gid) * 9u;\n"
    "    float2 z0=xi[0], z1=xi[1], z2=xi[2], z3=xi[3], z4=xi[4], z5=xi[5], z6=xi[6], z7=xi[7];\n"
    "    radix8(z0, z1, z2, z3, z4, z5, z6, z7);\n"
    "    float2 Z[8] = {z0, z1, z2, z3, z4, z5, z6, z7};\n"
    "    float sc = p.scale;\n"
    "    xo[0] = float2(Z[0].x + Z[0].y, 0.0f) * sc;\n"
    "    xo[8] = float2(Z[0].x - Z[0].y, 0.0f) * sc;\n"
    "    xo[4] = float2(Z[4].x, -Z[4].y) * sc;\n"
    "    for (uint k = 1u; k < 4u; k++) {\n"
    "        float2 zk = Z[k], zm = Z[8u - k];\n"
    "        float2 zc = float2(zm.x, -zm.y);\n"
    "        float2 fe = 0.5f * (zk + zc);\n"
    "        float2 d  = 0.5f * (zk - zc);\n"
    "        float2 fo = float2(d.y, -d.x);\n"
    "        float2 t  = cmul(tw_sincos(float(k) * p.angle_step), fo);\n"
    "        xo[k] = (fe + t) * sc;\n"
    "        float2 xm = (fe - t) * sc;\n"
    "        xo[8u - k] = float2(xm.x, -xm.y);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void fft_c2r_16(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    constant gpu_herm_params &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid >= p.batch) return;\n"
    "    device const float2 *xi = in + ulong(gid) * 9u;\n"
    "    device float2 *xo = out + ulong(gid) * 8u;\n"
    "    float fac = p.scale;\n"
    "    float hf = 0.5f * fac;\n"
    "    float c2c_sc = (fac < 1.5f) ? (1.0f / 8.0f) : 1.0f;\n"
    "    float2 Z[8];\n"
    "    Z[0] = float2(hf * (xi[0].x + xi[8].x), hf * (xi[0].x - xi[8].x));\n"
    "    Z[4] = float2(fac * xi[4].x, -fac * xi[4].y);\n"
    "    for (uint k = 1u; k < 4u; k++) {\n"
    "        float2 xk = xi[k], xm = xi[8u - k];\n"
    "        float2 xc = float2(xm.x, -xm.y);\n"
    "        float2 fe = hf * (xk + xc);\n"
    "        float2 d  = hf * (xk - xc);\n"
    "        float2 fo = cmul(tw_sincos(float(k) * p.angle_step), d);\n"
    "        Z[k] = float2(fe.x - fo.y, fe.y + fo.x);\n"
    "        Z[8u - k] = float2(fe.x + fo.y, fo.x - fe.y);\n"
    "    }\n"
    "    radix8(Z[0], Z[1], Z[2], Z[3], Z[4], Z[5], Z[6], Z[7]);\n"
    "    for (uint i = 0u; i < 8u; i++) xo[i] = Z[i] * c2c_sc;\n"
    "}\n"
    "\n"
    "template<uint M, uint K>\n"
    "static inline void run_r2c_fused(\n"
    "    device const float2 *in, device float2 *out, device const float2 *tw,\n"
    "    constant gpu_herm_params &p, uint tgid, ushort tid, threadgroup float2 *sm)\n"
    "{\n"
    "    const uint T = M / 8u;\n"
    "    uint local_b = uint(tid) / T;\n"
    "    uint t = uint(tid) & (T - 1u);\n"
    "    uint b = tgid * K + local_b;\n"
    "    uint base = local_b * M;\n"
    "    bool active = (b < p.batch);\n"
    "    if (active) {\n"
    "        device const float2 *xi = in + ulong(b) * M;\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            uint idx = t + u * T;\n"
    "            sm[base + swz16(idx)] = xi[idx];\n"
    "        }\n"
    "    } else {\n"
    "        for (uint u = 0u; u < 8u; u++) sm[base + swz16(t + u * T)] = float2(0.0f);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_sm_exec<M>(sm, base, t, tw);\n"
    "    if (active) {\n"
    "        device float2 *xo = out + ulong(b) * (M + 1u);\n"
    "        float sc = p.scale;\n"
    "        // M/2 pairs handled by T = M/8 threads -> 4 pairs per thread!\n"
    "        for (uint u = 0u; u < 4u; u++) {\n"
    "            uint k = t + u * T;\n"
    "            if (k == 0u) {\n"
    "                float2 z0 = sm[base + swz16(0u)];\n"
    "                xo[0u] = float2(z0.x + z0.y, 0.0f) * sc;\n"
    "                xo[M]  = float2(z0.x - z0.y, 0.0f) * sc;\n"
    "                float2 zm = sm[base + swz16(M >> 1)];\n"
    "                xo[M >> 1] = float2(zm.x, -zm.y) * sc;\n"
    "            } else {\n"
    "                float2 zk = sm[base + swz16(k)];\n"
    "                float2 zm = sm[base + swz16(M - k)];\n"
    "                float2 zc = float2(zm.x, -zm.y);\n"
    "                float2 fe = 0.5f * (zk + zc);\n"
    "                float2 d  = 0.5f * (zk - zc);\n"
    "                float2 fo = float2(d.y, -d.x);\n"
    "                float2 tv = cmul(tw_sincos(float(k) * p.angle_step), fo);\n"
    "                xo[k] = (fe + tv) * sc;\n"
    "                float2 xm = (fe - tv) * sc;\n"
    "                xo[M - k] = float2(xm.x, -xm.y);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "template<uint M, uint K>\n"
    "static inline void run_c2r_fused(\n"
    "    device const float2 *in, device float2 *out, device const float2 *tw,\n"
    "    constant gpu_herm_params &p, uint tgid, ushort tid, threadgroup float2 *sm)\n"
    "{\n"
    "    const uint T = M / 8u;\n"
    "    uint local_b = uint(tid) / T;\n"
    "    uint t = uint(tid) & (T - 1u);\n"
    "    uint b = tgid * K + local_b;\n"
    "    uint base = local_b * M;\n"
    "    bool active = (b < p.batch);\n"
    "    float fac = p.scale;\n"
    "    float hf = 0.5f * fac;\n"
    "    float c2c_sc = (fac < 1.5f) ? (1.0f / float(M)) : 1.0f;\n"
    "    if (active) {\n"
    "        device const float2 *xi = in + ulong(b) * (M + 1u);\n"
    "        for (uint u = 0u; u < 4u; u++) {\n"
    "            uint k = t + u * T;\n"
    "            if (k == 0u) {\n"
    "                float2 x0 = xi[0u], xM = xi[M], xh = xi[M >> 1];\n"
    "                sm[base + swz16(0u)] = float2(hf * (x0.x + xM.x), hf * (x0.x - xM.x));\n"
    "                sm[base + swz16(M >> 1)] = float2(fac * xh.x, -fac * xh.y);\n"
    "            } else {\n"
    "                float2 xk = xi[k], xm = xi[M - k];\n"
    "                float2 xc = float2(xm.x, -xm.y);\n"
    "                float2 fe = hf * (xk + xc);\n"
    "                float2 d  = hf * (xk - xc);\n"
    "                float2 fo = cmul(tw_sincos(float(k) * p.angle_step), d);\n"
    "                sm[base + swz16(k)] = float2(fe.x - fo.y, fe.y + fo.x);\n"
    "                sm[base + swz16(M - k)] = float2(fe.x + fo.y, fo.x - fe.y);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        for (uint u = 0u; u < 8u; u++) sm[base + swz16(t + u * T)] = float2(0.0f);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_sm_exec<M>(sm, base, t, tw);\n"
    "    if (active) {\n"
    "        device float2 *xo = out + ulong(b) * M;\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            uint idx = t + u * T;\n"
    "            xo[idx] = sm[base + swz16(idx)] * c2c_sc;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "#define DEF_REAL_KERNELS(N, M, K)                                          \\\n"
    "kernel void fft_r2c_##N(                                                   \\\n"
    "    device const float2 *in [[buffer(0)]],                                 \\\n"
    "    device float2 *out [[buffer(1)]],                                      \\\n"
    "    device const float2 *tw [[buffer(2)]],                                 \\\n"
    "    constant gpu_herm_params &p [[buffer(3)]],                             \\\n"
    "    uint tgid [[threadgroup_position_in_grid]],                            \\\n"
    "    ushort tid [[thread_index_in_threadgroup]])                            \\\n"
    "{                                                                          \\\n"
    "    threadgroup float2 sm[(M) * (K)];                                      \\\n"
    "    run_r2c_fused<(M), (K)>(in, out, tw, p, tgid, tid, sm);                \\\n"
    "}                                                                          \\\n"
    "kernel void fft_c2r_##N(                                                   \\\n"
    "    device const float2 *in [[buffer(0)]],                                 \\\n"
    "    device float2 *out [[buffer(1)]],                                      \\\n"
    "    device const float2 *tw [[buffer(2)]],                                 \\\n"
    "    constant gpu_herm_params &p [[buffer(3)]],                             \\\n"
    "    uint tgid [[threadgroup_position_in_grid]],                            \\\n"
    "    ushort tid [[thread_index_in_threadgroup]])                            \\\n"
    "{                                                                          \\\n"
    "    threadgroup float2 sm[(M) * (K)];                                      \\\n"
    "    run_c2r_fused<(M), (K)>(in, out, tw, p, tgid, tid, sm);                \\\n"
    "}\n"
    "\n"
    "DEF_REAL_KERNELS(32, 16, 32)\n"
    "DEF_REAL_KERNELS(64, 32, 16)\n"
    "DEF_REAL_KERNELS(128, 64, 8)\n"
    "DEF_REAL_KERNELS(256, 128, 4)\n"
    "DEF_REAL_KERNELS(512, 256, 4)\n"
    "DEF_REAL_KERNELS(1024, 512, 1)\n"
    "DEF_REAL_KERNELS(2048, 1024, 1)\n"
    "DEF_REAL_KERNELS(4096, 2048, 1)\n"
    "DEF_REAL_KERNELS(8192, 4096, 1)\n"
    "\n"
    "// Split-exchange single-pass 16384 R2C (M = 8192 in 32 KiB float sm[8192], 1024T!)\n"
    "static inline void split_exch_8(threadgroup float *sm, uint w0, uint w1, uint w2, uint w3,\n"
    "                                uint w4, uint w5, uint w6, uint w7,\n"
    "                                uint r0, uint r1, uint r2, uint r3,\n"
    "                                uint r4, uint r5, uint r6, uint r7,\n"
    "                                thread float2 &v0, thread float2 &v1, thread float2 &v2, thread float2 &v3,\n"
    "                                thread float2 &v4, thread float2 &v5, thread float2 &v6, thread float2 &v7)\n"
    "{\n"
    "    sm[swz32(w0)]=v0.x; sm[swz32(w1)]=v1.x; sm[swz32(w2)]=v2.x; sm[swz32(w3)]=v3.x;\n"
    "    sm[swz32(w4)]=v4.x; sm[swz32(w5)]=v5.x; sm[swz32(w6)]=v6.x; sm[swz32(w7)]=v7.x;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float x0=sm[swz32(r0)], x1=sm[swz32(r1)], x2=sm[swz32(r2)], x3=sm[swz32(r3)];\n"
    "    float x4=sm[swz32(r4)], x5=sm[swz32(r5)], x6=sm[swz32(r6)], x7=sm[swz32(r7)];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    sm[swz32(w0)]=v0.y; sm[swz32(w1)]=v1.y; sm[swz32(w2)]=v2.y; sm[swz32(w3)]=v3.y;\n"
    "    sm[swz32(w4)]=v4.y; sm[swz32(w5)]=v5.y; sm[swz32(w6)]=v6.y; sm[swz32(w7)]=v7.y;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float y0=sm[swz32(r0)], y1=sm[swz32(r1)], y2=sm[swz32(r2)], y3=sm[swz32(r3)];\n"
    "    float y4=sm[swz32(r4)], y5=sm[swz32(r5)], y6=sm[swz32(r6)], y7=sm[swz32(r7)];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    v0=float2(x0,y0); v1=float2(x1,y1); v2=float2(x2,y2); v3=float2(x3,y3);\n"
    "    v4=float2(x4,y4); v5=float2(x5,y5); v6=float2(x6,y6); v7=float2(x7,y7);\n"
    "}\n"
    "\n"
    "static inline void emit_r2c_8192(device float2 *xo, uint k, float2 zk, float2 zm,\n"
    "                                 float sc, float angle_step)\n"
    "{\n"
    "    if (k == 0u) {\n"
    "        xo[0u]    = float2(zk.x + zk.y, 0.0f) * sc;\n"
    "        xo[8192u] = float2(zk.x - zk.y, 0.0f) * sc;\n"
    "        xo[4096u] = float2(zm.x, -zm.y) * sc;\n"
    "    } else {\n"
    "        float2 zc = float2(zm.x, -zm.y);\n"
    "        float2 fe = 0.5f * (zk + zc);\n"
    "        float2 d  = 0.5f * (zk - zc);\n"
    "        float2 fo = float2(d.y, -d.x);\n"
    "        float2 tv = cmul(tw_sincos(float(k) * angle_step), fo);\n"
    "        xo[k] = (fe + tv) * sc;\n"
    "        float2 xm = (fe - tv) * sc;\n"
    "        xo[8192u - k] = float2(xm.x, -xm.y);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void fft_r2c_16384(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    device const float2 *tw [[buffer(2)]], // 8192 twiddles\n"
    "    constant gpu_herm_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tgid >= p.batch) return;\n"
    "    threadgroup float sm[8192];\n"
    "    device const float2 *xi = in + ulong(tgid) * 8192u;\n"
    "    device float2 *xo = out + ulong(tgid) * 8193u;\n"
    "    uint t = uint(tid);\n"
    "    // 8192 = 8 * 8 * 8 * 8 * 2 (1024 threads x 8 elems)\n"
    "    // Stage 0: r8, m=1, s=1024\n"
    "    float2 v0=xi[t+0u], v1=xi[t+1024u], v2=xi[t+2048u], v3=xi[t+3072u];\n"
    "    float2 v4=xi[t+4096u], v5=xi[t+5120u], v6=xi[t+6144u], v7=xi[t+7168u];\n"
    "    radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "    // Write ob0 = t*8 + 0..7; Read Stage 1 (m=8, s=128): j1=t>>3, r1=t&7\n"
    "    uint j1 = t >> 3, r1 = t & 7u;\n"
    "    split_exch_8(sm, t*8u+0u,t*8u+1u,t*8u+2u,t*8u+3u,t*8u+4u,t*8u+5u,t*8u+6u,t*8u+7u,\n"
    "                 (j1+0u)*8u+r1,(j1+128u)*8u+r1,(j1+256u)*8u+r1,(j1+384u)*8u+r1,\n"
    "                 (j1+512u)*8u+r1,(j1+640u)*8u+r1,(j1+768u)*8u+r1,(j1+896u)*8u+r1,\n"
    "                 v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "    { uint s1 = r1 * 128u;\n"
    "      v1=cmul(v1,tw[(1u*s1)&8191u]); v2=cmul(v2,tw[(2u*s1)&8191u]); v3=cmul(v3,tw[(3u*s1)&8191u]);\n"
    "      v4=cmul(v4,tw[(4u*s1)&8191u]); v5=cmul(v5,tw[(5u*s1)&8191u]); v6=cmul(v6,tw[(6u*s1)&8191u]);\n"
    "      v7=cmul(v7,tw[(7u*s1)&8191u]); radix8(v0,v1,v2,v3,v4,v5,v6,v7); }\n"
    "    // Write ob1 = j1*64 + r1 + k*8; Read Stage 2 (m=64, s=16): j2=t>>6, r2=t&63\n"
    "    uint ob1 = j1 * 64u + r1, j2 = t >> 6, r2 = t & 63u;\n"
    "    split_exch_8(sm, ob1+0u,ob1+8u,ob1+16u,ob1+24u,ob1+32u,ob1+40u,ob1+48u,ob1+56u,\n"
    "                 (j2+0u)*64u+r2,(j2+16u)*64u+r2,(j2+32u)*64u+r2,(j2+48u)*64u+r2,\n"
    "                 (j2+64u)*64u+r2,(j2+80u)*64u+r2,(j2+96u)*64u+r2,(j2+112u)*64u+r2,\n"
    "                 v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "    { uint s2 = r2 * 16u;\n"
    "      v1=cmul(v1,tw[(1u*s2)&8191u]); v2=cmul(v2,tw[(2u*s2)&8191u]); v3=cmul(v3,tw[(3u*s2)&8191u]);\n"
    "      v4=cmul(v4,tw[(4u*s2)&8191u]); v5=cmul(v5,tw[(5u*s2)&8191u]); v6=cmul(v6,tw[(6u*s2)&8191u]);\n"
    "      v7=cmul(v7,tw[(7u*s2)&8191u]); radix8(v0,v1,v2,v3,v4,v5,v6,v7); }\n"
    "    // Write ob2 = j2*512 + r2 + k*64; Read Stage 3 (m=512, s=2): j3=t>>9, r3=t&511\n"
    "    uint ob2 = j2 * 512u + r2, j3 = t >> 9, r3 = t & 511u;\n"
    "    split_exch_8(sm, ob2+0u,ob2+64u,ob2+128u,ob2+192u,ob2+256u,ob2+320u,ob2+384u,ob2+448u,\n"
    "                 (j3+0u)*512u+r3,(j3+2u)*512u+r3,(j3+4u)*512u+r3,(j3+6u)*512u+r3,\n"
    "                 (j3+8u)*512u+r3,(j3+10u)*512u+r3,(j3+12u)*512u+r3,(j3+14u)*512u+r3,\n"
    "                 v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "    { uint s3 = r3 * 2u;\n"
    "      v1=cmul(v1,tw[(1u*s3)&8191u]); v2=cmul(v2,tw[(2u*s3)&8191u]); v3=cmul(v3,tw[(3u*s3)&8191u]);\n"
    "      v4=cmul(v4,tw[(4u*s3)&8191u]); v5=cmul(v5,tw[(5u*s3)&8191u]); v6=cmul(v6,tw[(6u*s3)&8191u]);\n"
    "      v7=cmul(v7,tw[(7u*s3)&8191u]); radix8(v0,v1,v2,v3,v4,v5,v6,v7); }\n"
    "    // Write ob3 = j3*4096 + r3 + k*512; Read Stage 4 (r2, m=4096, s=1): 4 butterflies/thread!\n"
    "    // Each thread reads pairs (k, k+4096) for k = t + u*1024 (u=0..3)\n"
    "    uint ob3 = j3 * 4096u + r3;\n"
    "    split_exch_8(sm, ob3+0u,ob3+512u,ob3+1024u,ob3+1536u,ob3+2048u,ob3+2560u,ob3+3072u,ob3+3584u,\n"
    "                 t+0u,t+4096u, t+1024u,t+5120u, t+2048u,t+6144u, t+3072u,t+7168u,\n"
    "                 v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "    v1 = cmul(v1, tw[t +    0u]); radix2(v0, v1);\n"
    "    v3 = cmul(v3, tw[t + 1024u]); radix2(v2, v3);\n"
    "    v5 = cmul(v5, tw[t + 2048u]); radix2(v4, v5);\n"
    "    v7 = cmul(v7, tw[t + 3072u]); radix2(v6, v7);\n"
    "    // Now v0..v7 hold Z[t], Z[t+4096], Z[t+1024], Z[t+5120], Z[t+2048], Z[t+6144], Z[t+3072], Z[t+7168]!\n"
    "    // Exchange so each thread holds pairs (Z[k], Z[8192-k]) for k = t + u*1024 (u=0..3)!\n"
    "    uint k0 = t, k1 = t + 1024u, k2 = t + 2048u, k3 = t + 3072u;\n"
    "    uint m0 = (k0 == 0u) ? 4096u : (8192u - k0);\n"
    "    split_exch_8(sm, k0,k0+4096u, k1,k1+4096u, k2,k2+4096u, k3,k3+4096u,\n"
    "                 k0,m0, k1,8192u-k1, k2,8192u-k2, k3,8192u-k3,\n"
    "                 v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "    float sc = p.scale;\n"
    "    emit_r2c_8192(xo, k0, v0, v1, sc, p.angle_step);\n"
    "    emit_r2c_8192(xo, k1, v2, v3, sc, p.angle_step);\n"
    "    emit_r2c_8192(xo, k2, v4, v5, sc, p.angle_step);\n"
    "    emit_r2c_8192(xo, k3, v6, v7, sc, p.angle_step);\n"
    "}\n"
    "\n"
    "// Standalone in-place R2C Hermitian unpack (coalesced 4 pairs/thread)\n"
    "kernel void fft_r2c_herm_inplace(\n"
    "    device float2 *buf [[buffer(0)]],\n"
    "    constant gpu_herm_params &p [[buffer(1)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    uint b = tgid.y;\n"
    "    uint M = p.m;\n"
    "    uint half_m = M >> 1;\n"
    "    if (b >= p.batch) return;\n"
    "    device float2 *xo = buf + ulong(b) * p.out_stride;\n"
    "    float sc = p.scale;\n"
    "    uint base_k = tgid.x * 1024u + tid;\n"
    "    if (base_k >= half_m) return;\n"
    "    float2 w = tw_sincos(float(base_k) * p.angle_step);\n"
    "    float2 ws = tw_sincos(256.0f * p.angle_step);\n"
    "    for (uint u = 0u; u < 4u; u++) {\n"
    "        uint k = base_k + u * 256u;\n"
    "        if (k >= half_m) break;\n"
    "        if (k == 0u) {\n"
    "            float2 z0 = xo[0u];\n"
    "            xo[0u] = float2(z0.x + z0.y, 0.0f) * sc;\n"
    "            xo[M]  = float2(z0.x - z0.y, 0.0f) * sc;\n"
    "            float2 zm = xo[half_m];\n"
    "            xo[half_m] = float2(zm.x, -zm.y) * sc;\n"
    "        } else {\n"
    "            float2 zk = xo[k];\n"
    "            float2 zm = xo[M - k];\n"
    "            float2 zc = float2(zm.x, -zm.y);\n"
    "            float2 fe = 0.5f * (zk + zc);\n"
    "            float2 d  = 0.5f * (zk - zc);\n"
    "            float2 fo = float2(d.y, -d.x);\n"
    "            float2 tv = cmul(w, fo);\n"
    "            xo[k] = (fe + tv) * sc;\n"
    "            float2 xm = (fe - tv) * sc;\n"
    "            xo[M - k] = float2(xm.x, -xm.y);\n"
    "        }\n"
    "        w = cmul(w, ws);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Standalone C2R Hermitian pre-pack: in[b*(M+1) + 0..M] -> out[b*M + 0..M-1]\n"
    "kernel void fft_c2r_pack(\n"
    "    device const float2 *in [[buffer(0)]],\n"
    "    device float2 *out [[buffer(1)]],\n"
    "    constant gpu_herm_params &p [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint k = gid.x;\n"
    "    uint b = gid.y;\n"
    "    uint M = p.m;\n"
    "    uint half_m = M >> 1;\n"
    "    if (b >= p.batch || k >= half_m) return;\n"
    "    device const float2 *xi = in + ulong(b) * p.in_stride;\n"
    "    device float2 *xo = out + ulong(b) * p.out_stride;\n"
    "    float fac = p.scale;\n"
    "    float hf = 0.5f * fac;\n"
    "    if (k == 0u) {\n"
    "        float2 x0 = xi[0u], xM = xi[M], xh = xi[half_m];\n"
    "        xo[0u] = float2(hf * (x0.x + xM.x), hf * (x0.x - xM.x));\n"
    "        xo[half_m] = float2(fac * xh.x, -fac * xh.y);\n"
    "    } else {\n"
    "        float2 xk = xi[k], xm = xi[M - k];\n"
    "        float2 xc = float2(xm.x, -xm.y);\n"
    "        float2 fe = hf * (xk + xc);\n"
    "        float2 d  = hf * (xk - xc);\n"
    "        float2 fo = cmul(tw_sincos(float(k) * p.angle_step), d);\n"
    "        xo[k] = float2(fe.x - fo.y, fe.y + fo.x);\n"
    "        xo[M - k] = float2(fe.x + fo.y, fo.x - fe.y);\n"
    "    }\n"
    "}\n";


// ---------------------------------------------------------------------------
// Host Plan & Dispatch Implementation
// ---------------------------------------------------------------------------

struct bm_gpu_fft {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t event_val;
    pthread_mutex_t lock;

    bm_fft_desc desc;
    size_t in_bytes;
    size_t out_bytes;
    size_t slice_in_bytes;
    size_t slice_out_bytes;

    bool gpu_ready;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> p_row_a;
    id<MTLComputePipelineState> p_row_b;
    id<MTLComputePipelineState> p_col_a;
    id<MTLComputePipelineState> p_col_b;
    id<MTLComputePipelineState> p_herm;
    id<MTLComputePipelineState> p_r2c_16k;

    id<MTLBuffer> tw_a;
    id<MTLBuffer> tw_b;
    id<MTLBuffer> tw_r2c_16k;
    id<MTLBuffer> scratch;
    uint32_t scratch_chunk_batch;

    uint32_t bailey_n1;
    uint32_t bailey_n2;
    uint32_t row_k_a;
    uint32_t row_tpg_a;
    uint32_t row_tpg_b;
    uint32_t col_b_a;
    uint32_t col_tpg_a;
    uint32_t col_b_b;
    uint32_t col_tpg_b;
    bool use_r2c_16k;
    bool use_2d_tr;

    bm_cpu_fft *cpu;
    double gpu_frac;
    double c_gpu_ns;
    double c_cpu_ns;
    uint32_t hetero_calls;
};

static void set_msg(char *msg, size_t msg_sz, const char *text) {
    if (msg != NULL && msg_sz > 0) {
        snprintf(msg, msg_sz, "%s", text != NULL ? text : "");
    }
}

static bool valid_mode(bm_fft_mode mode) {
    return mode == BM_FFT_AUTO || mode == BM_FFT_GPU ||
           mode == BM_FFT_CPU || mode == BM_FFT_HETERO;
}

static void bailey_factor(uint32_t n, uint32_t *n1_out, uint32_t *n2_out) {
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    uint32_t lg1 = lg / 2u;
    uint32_t lg2 = lg - lg1;
    *n1_out = 1u << lg1;
    *n2_out = 1u << lg2;
}

static void row_kernel_info(uint32_t n, bool prefer_r8, const char **name,
                            uint32_t *k_out, uint32_t *tpg_out) {
    switch (n) {
    case 16u:   *name = "fft_row_16";   *k_out = 32u; *tpg_out = 64u;  break;
    case 32u:   *name = "fft_row_32";   *k_out = 16u; *tpg_out = 64u;  break;
    case 64u:   *name = "fft_row_64";   *k_out = 8u;  *tpg_out = 64u;  break;
    case 128u:  *name = "fft_row_128";  *k_out = 4u;  *tpg_out = 64u;  break;
    case 256u:  *name = "fft_row_256";  *k_out = 4u;  *tpg_out = 128u; break;
    case 512u:  *name = "fft_row_512";  *k_out = 1u;  *tpg_out = 64u;  break;
    case 1024u: *name = "fft_row_1024"; *k_out = 1u;  *tpg_out = 64u;  break;
    case 2048u: *name = "fft_row_2048"; *k_out = 1u;  *tpg_out = 128u; break;
    case 4096u:
        if (prefer_r8) {
            *name = "fft_row_4096_r8";  *k_out = 1u; *tpg_out = 512u;
        } else {
            *name = "fft_row_4096_r16"; *k_out = 1u; *tpg_out = 256u;
        }
        break;
    default:
        *name = NULL; *k_out = 0u; *tpg_out = 0u; break;
    }
}

static void col_kernel_info(uint32_t n1, const char **name,
                            uint32_t *b_out, uint32_t *tpg_out) {
    switch (n1) {
    case 16u:   *name = "fft_col_16";   *b_out = 16u; *tpg_out = 32u;  break;
    case 32u:   *name = "fft_col_32";   *b_out = 16u; *tpg_out = 64u;  break;
    case 64u:   *name = "fft_col_64";   *b_out = 16u; *tpg_out = 128u; break;
    case 128u:  *name = "fft_col_128";  *b_out = 16u; *tpg_out = 128u; break;
    case 256u:  *name = "fft_col_256";  *b_out = 8u;  *tpg_out = 128u; break;
    case 512u:  *name = "fft_col_512";  *b_out = 8u;  *tpg_out = 512u; break;
    case 1024u: *name = "fft_col_1024"; *b_out = 4u;  *tpg_out = 256u; break;
    case 2048u: *name = "fft_col_2048"; *b_out = 2u;  *tpg_out = 256u; break;
    default:
        *name = NULL; *b_out = 0u; *tpg_out = 0u; break;
    }
}

static void real_fused_info(uint32_t n, bool is_r2c, const char **name,
                            uint32_t *k_out, uint32_t *tpg_out) {
    switch (n) {
    case 16u:   *name = is_r2c ? "fft_r2c_16"   : "fft_c2r_16";   *k_out = 1u;  *tpg_out = 64u;  break;
    case 32u:   *name = is_r2c ? "fft_r2c_32"   : "fft_c2r_32";   *k_out = 32u; *tpg_out = 64u;  break;
    case 64u:   *name = is_r2c ? "fft_r2c_64"   : "fft_c2r_64";   *k_out = 16u; *tpg_out = 64u;  break;
    case 128u:  *name = is_r2c ? "fft_r2c_128"  : "fft_c2r_128";  *k_out = 8u;  *tpg_out = 64u;  break;
    case 256u:  *name = is_r2c ? "fft_r2c_256"  : "fft_c2r_256";  *k_out = 4u;  *tpg_out = 64u;  break;
    case 512u:  *name = is_r2c ? "fft_r2c_512"  : "fft_c2r_512";  *k_out = 4u;  *tpg_out = 128u; break;
    case 1024u: *name = is_r2c ? "fft_r2c_1024" : "fft_c2r_1024"; *k_out = 1u;  *tpg_out = 64u;  break;
    case 2048u: *name = is_r2c ? "fft_r2c_2048" : "fft_c2r_2048"; *k_out = 1u;  *tpg_out = 128u; break;
    case 4096u: *name = is_r2c ? "fft_r2c_4096" : "fft_c2r_4096"; *k_out = 1u;  *tpg_out = 256u; break;
    case 8192u: *name = is_r2c ? "fft_r2c_8192" : "fft_c2r_8192"; *k_out = 1u;  *tpg_out = 512u; break;
    default:
        *name = NULL; *k_out = 0u; *tpg_out = 0u; break;
    }
}

static id<MTLBuffer> make_twiddle_buf(id<MTLDevice> dev, uint32_t n,
                                      bm_fft_dir dir) {
    size_t bytes = (size_t)n * sizeof(bm_cfloat);
    id<MTLBuffer> buf = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
    if (buf == nil) {
        return nil;
    }
    bm_cfloat *dst = (bm_cfloat *)buf.contents;
    double sign = (dir == BM_FFT_INVERSE) ? 1.0 : -1.0;
    double step = sign * 2.0 * BM_GPU_FFT_PI / (double)n;
    for (uint32_t k = 0; k < n; k++) {
        double a = step * (double)k;
        dst[k].re = (float)cos(a);
        dst[k].im = (float)sin(a);
    }
    return buf;
}

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev,
                                                 id<MTLLibrary> lib,
                                                 const char *name,
                                                 char *msg, size_t msg_sz) {
    NSString *fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0) {
            snprintf(msg, msg_sz, "missing Metal kernel %s", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn
                                                                         error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz, err ? err.localizedDescription.UTF8String
                                 : "Metal pipeline creation failed");
        return nil;
    }
    return pso;
}

static pthread_mutex_t g_fft_lib_lock = PTHREAD_MUTEX_INITIALIZER;
static id<MTLDevice> g_fft_lib_dev;
static id<MTLLibrary> g_fft_libs[2];

static id<MTLLibrary> get_fft_library(id<MTLDevice> dev, int inv_flag,
                                      char *msg, size_t msg_sz) {
    pthread_mutex_lock(&g_fft_lib_lock);
    if (g_fft_lib_dev == dev && g_fft_libs[inv_flag] != nil) {
        id<MTLLibrary> cached = g_fft_libs[inv_flag];
        pthread_mutex_unlock(&g_fft_lib_lock);
        return cached;
    }
    NSString *src = [NSString stringWithFormat:@"#define FFT_INV %d\n%s%s%s%s",
                     inv_flag, fft_metal_part1, fft_metal_part2,
                     fft_metal_part3, fft_metal_part4];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        pthread_mutex_unlock(&g_fft_lib_lock);
        set_msg(msg, msg_sz, err ? err.localizedDescription.UTF8String
                                 : "Metal library compile failed");
        return nil;
    }
    if (g_fft_lib_dev != dev) {
        g_fft_lib_dev = dev;
        g_fft_libs[0] = nil;
        g_fft_libs[1] = nil;
    }
    g_fft_libs[inv_flag] = lib;
    pthread_mutex_unlock(&g_fft_lib_lock);
    return lib;
}

static bm_status ensure_gpu_prepared_locked(bm_gpu_fft *p, char *msg,
                                            size_t msg_sz) {
    if (p->gpu_ready) {
        return BM_OK;
    }
    @autoreleasepool {
        int inv_flag = (p->desc.dir == BM_FFT_INVERSE) ? 1 : 0;
        id<MTLLibrary> lib = get_fft_library(p->device, inv_flag, msg, msg_sz);
        if (lib == nil) {
            return BM_ERR_METAL;
        }
        p->lib = lib;

        const bm_fft_desc *d = &p->desc;
        if (d->rank == 1u && d->kind == BM_FFT_C2C) {
            if (d->n0 <= 4096u) {
                const char *kname = NULL;
                row_kernel_info(d->n0, false, &kname, &p->row_k_a, &p->row_tpg_a);
                p->p_row_a = make_pipeline(p->device, lib, kname, msg, msg_sz);
                if (p->p_row_a == nil) {
                    return BM_ERR_METAL;
                }
                p->tw_a = make_twiddle_buf(p->device, d->n0, d->dir);
                if (p->tw_a == nil) {
                    set_msg(msg, msg_sz, "twiddle allocation failed");
                    return BM_ERR_MEMORY;
                }
            } else {
                bailey_factor(d->n0, &p->bailey_n1, &p->bailey_n2);
                const char *n1_name = NULL, *n2_name = NULL;
                col_kernel_info(p->bailey_n1, &n1_name, &p->col_b_a, &p->col_tpg_a);
                col_kernel_info(p->bailey_n2, &n2_name, &p->col_b_b, &p->col_tpg_b);
                p->p_col_a = make_pipeline(p->device, lib, n1_name, msg, msg_sz);
                if (p->p_col_a == nil) {
                    return BM_ERR_METAL;
                }
                if (p->bailey_n2 == p->bailey_n1) {
                    p->p_col_b = p->p_col_a;
                } else {
                    p->p_col_b = make_pipeline(p->device, lib, n2_name, msg, msg_sz);
                    if (p->p_col_b == nil) {
                        return BM_ERR_METAL;
                    }
                }
                p->tw_a = make_twiddle_buf(p->device, p->bailey_n1, d->dir);
                if (p->tw_a == nil) {
                    set_msg(msg, msg_sz, "twiddle allocation failed");
                    return BM_ERR_MEMORY;
                }
                if (p->bailey_n2 == p->bailey_n1) {
                    p->tw_b = p->tw_a;
                } else {
                    p->tw_b = make_twiddle_buf(p->device, p->bailey_n2, d->dir);
                    if (p->tw_b == nil) {
                        set_msg(msg, msg_sz, "twiddle allocation failed");
                        return BM_ERR_MEMORY;
                    }
                }
                size_t slice_b = (size_t)d->n0 * sizeof(bm_cfloat);
                uint32_t chunk = (uint32_t)(BM_GPU_FFT_L2_CHUNK_BYTES / slice_b);
                if (chunk < 1u) {
                    chunk = 1u;
                }
                if (chunk > d->batch) {
                    chunk = d->batch;
                }
                p->scratch_chunk_batch = chunk;
                p->scratch = [p->device newBufferWithLength:(size_t)chunk * slice_b
                                                    options:MTLResourceStorageModePrivate];
                if (p->scratch == nil) {
                    set_msg(msg, msg_sz, "scratch allocation failed");
                    return BM_ERR_MEMORY;
                }
            }
        } else if (d->rank == 1u &&
                   (d->kind == BM_FFT_R2C || d->kind == BM_FFT_C2R)) {
            bool is_r2c = (d->kind == BM_FFT_R2C);
            if (d->n0 <= 8192u) {
                const char *kname = NULL;
                real_fused_info(d->n0, is_r2c, &kname, &p->row_k_a, &p->row_tpg_a);
                p->p_row_a = make_pipeline(p->device, lib, kname, msg, msg_sz);
                if (p->p_row_a == nil) {
                    return BM_ERR_METAL;
                }
                if (d->n0 >= 32u) {
                    p->tw_a = make_twiddle_buf(p->device, d->n0 / 2u, d->dir);
                    if (p->tw_a == nil) {
                        set_msg(msg, msg_sz, "twiddle allocation failed");
                        return BM_ERR_MEMORY;
                    }
                }
            } else {
                uint32_t m = d->n0 / 2u;
                bailey_factor(m, &p->bailey_n1, &p->bailey_n2);
                const char *n1_name = NULL, *n2_name = NULL;
                col_kernel_info(p->bailey_n1, &n1_name, &p->col_b_a, &p->col_tpg_a);
                col_kernel_info(p->bailey_n2, &n2_name, &p->col_b_b, &p->col_tpg_b);
                p->p_col_a = make_pipeline(p->device, lib, n1_name, msg, msg_sz);
                if (p->p_col_a == nil) {
                    return BM_ERR_METAL;
                }
                if (p->bailey_n2 == p->bailey_n1) {
                    p->p_col_b = p->p_col_a;
                } else {
                    p->p_col_b = make_pipeline(p->device, lib, n2_name, msg, msg_sz);
                    if (p->p_col_b == nil) {
                        return BM_ERR_METAL;
                    }
                }
                p->p_herm = make_pipeline(p->device, lib,
                                          is_r2c ? "fft_r2c_herm_inplace"
                                                 : "fft_c2r_pack",
                                          msg, msg_sz);
                if (p->p_herm == nil) {
                    return BM_ERR_METAL;
                }
                p->tw_a = make_twiddle_buf(p->device, p->bailey_n1, d->dir);
                if (p->tw_a == nil) {
                    set_msg(msg, msg_sz, "twiddle allocation failed");
                    return BM_ERR_MEMORY;
                }
                if (p->bailey_n2 == p->bailey_n1) {
                    p->tw_b = p->tw_a;
                } else {
                    p->tw_b = make_twiddle_buf(p->device, p->bailey_n2, d->dir);
                    if (p->tw_b == nil) {
                        set_msg(msg, msg_sz, "twiddle allocation failed");
                        return BM_ERR_MEMORY;
                    }
                }
                if (is_r2c && d->n0 == 16384u) {
                    id<MTLComputePipelineState> p16k =
                        make_pipeline(p->device, lib, "fft_r2c_16384", NULL, 0);
                    if (p16k != nil && p16k.maxTotalThreadsPerThreadgroup >= 1024u) {
                        p->p_r2c_16k = p16k;
                        p->tw_r2c_16k = make_twiddle_buf(p->device, 8192u, d->dir);
                        if (p->tw_r2c_16k != nil) {
                            p->use_r2c_16k = true;
                        }
                    }
                }
                size_t slice_b = (size_t)m * sizeof(bm_cfloat);
                uint32_t chunk = (uint32_t)(BM_GPU_FFT_L2_CHUNK_BYTES / slice_b);
                if (chunk < 1u) {
                    chunk = 1u;
                }
                if (chunk > d->batch) {
                    chunk = d->batch;
                }
                p->scratch_chunk_batch = chunk;
                p->scratch = [p->device newBufferWithLength:(size_t)chunk * slice_b
                                                    options:MTLResourceStorageModePrivate];
                if (p->scratch == nil) {
                    set_msg(msg, msg_sz, "scratch allocation failed");
                    return BM_ERR_MEMORY;
                }
            }
        } else {
            // 2D C2C (H = n0, W = n1)
            uint32_t h = d->n0;
            uint32_t w = d->n1;
            p->use_2d_tr = (h == 4096u);
            const char *row_name = NULL;
            row_kernel_info(w, p->use_2d_tr, &row_name, &p->row_k_a, &p->row_tpg_a);
            p->p_row_a = make_pipeline(p->device, lib, row_name, msg, msg_sz);
            if (p->p_row_a == nil) {
                return BM_ERR_METAL;
            }
            p->tw_a = make_twiddle_buf(p->device, w, d->dir);
            if (p->tw_a == nil) {
                set_msg(msg, msg_sz, "twiddle allocation failed");
                return BM_ERR_MEMORY;
            }
            if (p->use_2d_tr) {
                if (w == 4096u) {
                    p->p_row_b = p->p_row_a;
                    p->row_tpg_b = p->row_tpg_a;
                    p->tw_b = p->tw_a;
                } else {
                    const char *b_name = NULL;
                    uint32_t b_k = 0;
                    row_kernel_info(4096u, true, &b_name, &b_k, &p->row_tpg_b);
                    p->p_row_b = make_pipeline(p->device, lib, b_name, msg, msg_sz);
                    if (p->p_row_b == nil) {
                        return BM_ERR_METAL;
                    }
                    p->tw_b = make_twiddle_buf(p->device, 4096u, d->dir);
                    if (p->tw_b == nil) {
                        set_msg(msg, msg_sz, "twiddle allocation failed");
                        return BM_ERR_MEMORY;
                    }
                }
                size_t slice_b = (size_t)h * (size_t)w * sizeof(bm_cfloat);
                p->scratch_chunk_batch = 1u;
                p->scratch = [p->device newBufferWithLength:slice_b
                                                    options:MTLResourceStorageModePrivate];
                if (p->scratch == nil) {
                    set_msg(msg, msg_sz, "scratch allocation failed");
                    return BM_ERR_MEMORY;
                }
            } else {
                const char *col_name = NULL;
                col_kernel_info(h, &col_name, &p->col_b_a, &p->col_tpg_a);
                p->p_col_a = make_pipeline(p->device, lib, col_name, msg, msg_sz);
                if (p->p_col_a == nil) {
                    return BM_ERR_METAL;
                }
                if (h == w) {
                    p->tw_b = p->tw_a;
                } else {
                    p->tw_b = make_twiddle_buf(p->device, h, d->dir);
                    if (p->tw_b == nil) {
                        set_msg(msg, msg_sz, "twiddle allocation failed");
                        return BM_ERR_MEMORY;
                    }
                }
            }
        }
        p->gpu_ready = true;
    }
    return BM_OK;
}

static bm_status ensure_cpu_prepared_locked(bm_gpu_fft *p, char *msg,
                                            size_t msg_sz) {
    if (p->cpu != NULL) {
        return BM_OK;
    }
    bm_status st = bm_cpu_fft_create(&p->desc, 0u, &p->cpu);
    if (st != BM_OK) {
        set_msg(msg, msg_sz, "CPU FFT plan creation failed");
    }
    return st;
}

static void encode_gpu_range_locked(bm_gpu_fft *p, id<MTLCommandBuffer> cb,
                                    id<MTLBuffer> in_buf, size_t in_off,
                                    id<MTLBuffer> out_buf, size_t out_off,
                                    uint32_t batch_start, uint32_t batch_count) {
    const bm_fft_desc *d = &p->desc;
    double sign = (d->dir == BM_FFT_INVERSE) ? 1.0 : -1.0;
    double total_pts = (d->rank == 2u) ? ((double)d->n0 * (double)d->n1)
                                       : (double)d->n0;
    float out_scale = (d->scale == BM_FFT_SCALE_INV_N)
                          ? (float)(1.0 / total_pts)
                          : 1.0f;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    size_t base_in = in_off + (size_t)batch_start * p->slice_in_bytes;
    size_t base_out = out_off + (size_t)batch_start * p->slice_out_bytes;

    if (d->rank == 1u && d->kind == BM_FFT_C2C) {
        if (d->n0 <= 4096u) {
            gpu_row_params rp = {
                .count = batch_count,
                .out_stride = d->n0,
                .tr_rows = 0u,
                .flags = 0u,
                .scale = out_scale,
            };
            uint32_t tgs = (batch_count + p->row_k_a - 1u) / p->row_k_a;
            [enc setComputePipelineState:p->p_row_a];
            [enc setBuffer:in_buf offset:base_in atIndex:0];
            [enc setBuffer:out_buf offset:base_out atIndex:1];
            [enc setBuffer:p->tw_a offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(p->row_tpg_a, 1, 1)];
        } else {
            uint32_t n = d->n0;
            uint32_t n1 = p->bailey_n1;
            uint32_t n2 = p->bailey_n2;
            uint32_t gx1 = (n2 + p->col_b_a - 1u) / p->col_b_a;
            uint32_t gx2 = (n1 + p->col_b_b - 1u) / p->col_b_b;
            float step = (float)(sign * 2.0 * BM_GPU_FFT_PI / (double)n);

            for (uint32_t cs = 0; cs < batch_count; cs += p->scratch_chunk_batch) {
                uint32_t cc = batch_count - cs;
                if (cc > p->scratch_chunk_batch) {
                    cc = p->scratch_chunk_batch;
                }
                size_t ci = base_in + (size_t)cs * p->slice_in_bytes;
                size_t co = base_out + (size_t)cs * p->slice_out_bytes;

                gpu_col_params cp1 = {
                    .batch = cc, .n1 = n1, .n2 = n2,
                    .in_slice = n, .out_slice = n,
                    .do_twid = 1u, .wr_tr = 1u, .n_mask = n - 1u,
                    .scale = 1.0f, .angle_step = step,
                };
                [enc setComputePipelineState:p->p_col_a];
                [enc setBuffer:in_buf offset:ci atIndex:0];
                [enc setBuffer:p->scratch offset:0 atIndex:1];
                [enc setBuffer:p->tw_a offset:0 atIndex:2];
                [enc setBytes:&cp1 length:sizeof(cp1) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(gx1, cc, 1)
                    threadsPerThreadgroup:MTLSizeMake(p->col_tpg_a, 1, 1)];

                gpu_col_params cp2 = {
                    .batch = cc, .n1 = n2, .n2 = n1,
                    .in_slice = n, .out_slice = n,
                    .do_twid = 0u, .wr_tr = 0u, .n_mask = n - 1u,
                    .scale = out_scale, .angle_step = 0.0f,
                };
                [enc setComputePipelineState:p->p_col_b];
                [enc setBuffer:p->scratch offset:0 atIndex:0];
                [enc setBuffer:out_buf offset:co atIndex:1];
                [enc setBuffer:p->tw_b offset:0 atIndex:2];
                [enc setBytes:&cp2 length:sizeof(cp2) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(gx2, cc, 1)
                    threadsPerThreadgroup:MTLSizeMake(p->col_tpg_b, 1, 1)];
            }
        }
    } else if (d->rank == 1u && d->kind == BM_FFT_R2C) {
        uint32_t n = d->n0;
        uint32_t m = n / 2u;
        float h_step = (float)(-2.0 * BM_GPU_FFT_PI / (double)n);

        if (n == 16u) {
            gpu_herm_params hp = {
                .batch = batch_count, .m = 8u,
                .in_stride = 8u, .out_stride = 9u,
                .scale = out_scale, .angle_step = h_step,
            };
            uint32_t tgs = (batch_count + 63u) / 64u;
            [enc setComputePipelineState:p->p_row_a];
            [enc setBuffer:in_buf offset:base_in atIndex:0];
            [enc setBuffer:out_buf offset:base_out atIndex:1];
            [enc setBytes:&hp length:sizeof(hp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (n <= 8192u) {
            gpu_herm_params hp = {
                .batch = batch_count, .m = m,
                .in_stride = m, .out_stride = m + 1u,
                .scale = out_scale, .angle_step = h_step,
            };
            uint32_t tgs = (batch_count + p->row_k_a - 1u) / p->row_k_a;
            [enc setComputePipelineState:p->p_row_a];
            [enc setBuffer:in_buf offset:base_in atIndex:0];
            [enc setBuffer:out_buf offset:base_out atIndex:1];
            [enc setBuffer:p->tw_a offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(p->row_tpg_a, 1, 1)];
        } else if (n == 16384u && p->use_r2c_16k && batch_count >= 16u) {
            gpu_herm_params hp = {
                .batch = batch_count, .m = 8192u,
                .in_stride = 8192u, .out_stride = 8193u,
                .scale = out_scale, .angle_step = h_step,
            };
            [enc setComputePipelineState:p->p_r2c_16k];
            [enc setBuffer:in_buf offset:base_in atIndex:0];
            [enc setBuffer:out_buf offset:base_out atIndex:1];
            [enc setBuffer:p->tw_r2c_16k offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(batch_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        } else {
            uint32_t n1 = p->bailey_n1;
            uint32_t n2 = p->bailey_n2;
            uint32_t gx1 = (n2 + p->col_b_a - 1u) / p->col_b_a;
            uint32_t gx2 = (n1 + p->col_b_b - 1u) / p->col_b_b;
            uint32_t gxh = ((m / 8u) + 255u) / 256u;
            float m_step = (float)(-2.0 * BM_GPU_FFT_PI / (double)m);

            for (uint32_t cs = 0; cs < batch_count; cs += p->scratch_chunk_batch) {
                uint32_t cc = batch_count - cs;
                if (cc > p->scratch_chunk_batch) {
                    cc = p->scratch_chunk_batch;
                }
                size_t ci = base_in + (size_t)cs * p->slice_in_bytes;
                size_t co = base_out + (size_t)cs * p->slice_out_bytes;

                gpu_col_params cp1 = {
                    .batch = cc, .n1 = n1, .n2 = n2,
                    .in_slice = m, .out_slice = m,
                    .do_twid = 1u, .wr_tr = 1u, .n_mask = m - 1u,
                    .scale = 1.0f, .angle_step = m_step,
                };
                [enc setComputePipelineState:p->p_col_a];
                [enc setBuffer:in_buf offset:ci atIndex:0];
                [enc setBuffer:p->scratch offset:0 atIndex:1];
                [enc setBuffer:p->tw_a offset:0 atIndex:2];
                [enc setBytes:&cp1 length:sizeof(cp1) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(gx1, cc, 1)
                    threadsPerThreadgroup:MTLSizeMake(p->col_tpg_a, 1, 1)];

                gpu_col_params cp2 = {
                    .batch = cc, .n1 = n2, .n2 = n1,
                    .in_slice = m, .out_slice = m + 1u,
                    .do_twid = 0u, .wr_tr = 0u, .n_mask = m - 1u,
                    .scale = 1.0f, .angle_step = 0.0f,
                };
                [enc setComputePipelineState:p->p_col_b];
                [enc setBuffer:p->scratch offset:0 atIndex:0];
                [enc setBuffer:out_buf offset:co atIndex:1];
                [enc setBuffer:p->tw_b offset:0 atIndex:2];
                [enc setBytes:&cp2 length:sizeof(cp2) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(gx2, cc, 1)
                    threadsPerThreadgroup:MTLSizeMake(p->col_tpg_b, 1, 1)];

                gpu_herm_params hp = {
                    .batch = cc, .m = m,
                    .in_stride = m + 1u, .out_stride = m + 1u,
                    .scale = out_scale, .angle_step = h_step,
                };
                [enc setComputePipelineState:p->p_herm];
                [enc setBuffer:out_buf offset:co atIndex:0];
                [enc setBytes:&hp length:sizeof(hp) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(gxh, cc, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    } else if (d->rank == 1u && d->kind == BM_FFT_C2R) {
        uint32_t n = d->n0;
        uint32_t m = n / 2u;
        float pack_fac = (d->scale == BM_FFT_SCALE_INV_N) ? 1.0f : 2.0f;
        float h_step = (float)(2.0 * BM_GPU_FFT_PI / (double)n);

        if (n == 16u) {
            gpu_herm_params hp = {
                .batch = batch_count, .m = 8u,
                .in_stride = 9u, .out_stride = 8u,
                .scale = pack_fac, .angle_step = h_step,
            };
            uint32_t tgs = (batch_count + 63u) / 64u;
            [enc setComputePipelineState:p->p_row_a];
            [enc setBuffer:in_buf offset:base_in atIndex:0];
            [enc setBuffer:out_buf offset:base_out atIndex:1];
            [enc setBytes:&hp length:sizeof(hp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (n <= 8192u) {
            gpu_herm_params hp = {
                .batch = batch_count, .m = m,
                .in_stride = m + 1u, .out_stride = m,
                .scale = pack_fac, .angle_step = h_step,
            };
            uint32_t tgs = (batch_count + p->row_k_a - 1u) / p->row_k_a;
            [enc setComputePipelineState:p->p_row_a];
            [enc setBuffer:in_buf offset:base_in atIndex:0];
            [enc setBuffer:out_buf offset:base_out atIndex:1];
            [enc setBuffer:p->tw_a offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(p->row_tpg_a, 1, 1)];
        } else {
            uint32_t n1 = p->bailey_n1;
            uint32_t n2 = p->bailey_n2;
            uint32_t gx1 = (n2 + p->col_b_a - 1u) / p->col_b_a;
            uint32_t gx2 = (n1 + p->col_b_b - 1u) / p->col_b_b;
            uint32_t gxh = ((m / 2u) + 255u) / 256u;
            float m_step = (float)(2.0 * BM_GPU_FFT_PI / (double)m);
            float c2c_sc = (d->scale == BM_FFT_SCALE_INV_N)
                               ? (float)(1.0 / (double)m)
                               : 1.0f;

            for (uint32_t cs = 0; cs < batch_count; cs += p->scratch_chunk_batch) {
                uint32_t cc = batch_count - cs;
                if (cc > p->scratch_chunk_batch) {
                    cc = p->scratch_chunk_batch;
                }
                size_t ci = base_in + (size_t)cs * p->slice_in_bytes;
                size_t co = base_out + (size_t)cs * p->slice_out_bytes;

                gpu_herm_params hp = {
                    .batch = cc, .m = m,
                    .in_stride = m + 1u, .out_stride = m,
                    .scale = pack_fac, .angle_step = h_step,
                };
                [enc setComputePipelineState:p->p_herm];
                [enc setBuffer:in_buf offset:ci atIndex:0];
                [enc setBuffer:out_buf offset:co atIndex:1];
                [enc setBytes:&hp length:sizeof(hp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(gxh, cc, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                gpu_col_params cp1 = {
                    .batch = cc, .n1 = n1, .n2 = n2,
                    .in_slice = m, .out_slice = m,
                    .do_twid = 1u, .wr_tr = 1u, .n_mask = m - 1u,
                    .scale = 1.0f, .angle_step = m_step,
                };
                [enc setComputePipelineState:p->p_col_a];
                [enc setBuffer:out_buf offset:co atIndex:0];
                [enc setBuffer:p->scratch offset:0 atIndex:1];
                [enc setBuffer:p->tw_a offset:0 atIndex:2];
                [enc setBytes:&cp1 length:sizeof(cp1) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(gx1, cc, 1)
                    threadsPerThreadgroup:MTLSizeMake(p->col_tpg_a, 1, 1)];

                gpu_col_params cp2 = {
                    .batch = cc, .n1 = n2, .n2 = n1,
                    .in_slice = m, .out_slice = m,
                    .do_twid = 0u, .wr_tr = 0u, .n_mask = m - 1u,
                    .scale = c2c_sc, .angle_step = 0.0f,
                };
                [enc setComputePipelineState:p->p_col_b];
                [enc setBuffer:p->scratch offset:0 atIndex:0];
                [enc setBuffer:out_buf offset:co atIndex:1];
                [enc setBuffer:p->tw_b offset:0 atIndex:2];
                [enc setBytes:&cp2 length:sizeof(cp2) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(gx2, cc, 1)
                    threadsPerThreadgroup:MTLSizeMake(p->col_tpg_b, 1, 1)];
            }
        }
    } else {
        // 2D C2C (H = n0, W = n1)
        uint32_t h = d->n0;
        uint32_t w = d->n1;
        uint32_t hw = h * w;

        if (!p->use_2d_tr) {
            uint32_t chunk_slices = (uint32_t)(BM_GPU_FFT_L2_CHUNK_BYTES /
                                               p->slice_out_bytes);
            if (chunk_slices < 1u) {
                chunk_slices = 1u;
            }
            if (chunk_slices > batch_count) {
                chunk_slices = batch_count;
            }
            uint32_t gx_col = (w + p->col_b_a - 1u) / p->col_b_a;

            for (uint32_t cs = 0; cs < batch_count; cs += chunk_slices) {
                uint32_t cc = batch_count - cs;
                if (cc > chunk_slices) {
                    cc = chunk_slices;
                }
                size_t ci = base_in + (size_t)cs * p->slice_in_bytes;
                size_t co = base_out + (size_t)cs * p->slice_out_bytes;
                uint32_t rows = cc * h;
                uint32_t tgs_row = (rows + p->row_k_a - 1u) / p->row_k_a;

                gpu_row_params rp = {
                    .count = rows,
                    .out_stride = w,
                    .tr_rows = 0u,
                    .flags = 0u,
                    .scale = 1.0f,
                };
                [enc setComputePipelineState:p->p_row_a];
                [enc setBuffer:in_buf offset:ci atIndex:0];
                [enc setBuffer:out_buf offset:co atIndex:1];
                [enc setBuffer:p->tw_a offset:0 atIndex:2];
                [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tgs_row, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(p->row_tpg_a, 1, 1)];

                gpu_col_params cp = {
                    .batch = cc, .n1 = h, .n2 = w,
                    .in_slice = hw, .out_slice = hw,
                    .do_twid = 0u, .wr_tr = 0u, .n_mask = 0u,
                    .scale = out_scale, .angle_step = 0.0f,
                };
                [enc setComputePipelineState:p->p_col_a];
                [enc setBuffer:out_buf offset:co atIndex:0];
                [enc setBuffer:out_buf offset:co atIndex:1];
                [enc setBuffer:p->tw_b offset:0 atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(gx_col, cc, 1)
                    threadsPerThreadgroup:MTLSizeMake(p->col_tpg_a, 1, 1)];
            }
        } else {
            // H == 4096: per-slice 2-pass row_tr -> row_tr via private scratch
            uint32_t tgs1 = (h + p->row_k_a - 1u) / p->row_k_a;
            for (uint32_t s = 0; s < batch_count; s++) {
                size_t ci = base_in + (size_t)s * p->slice_in_bytes;
                size_t co = base_out + (size_t)s * p->slice_out_bytes;

                gpu_row_params rp1 = {
                    .count = h,
                    .out_stride = w,
                    .tr_rows = h,
                    .flags = 1u,
                    .scale = 1.0f,
                };
                [enc setComputePipelineState:p->p_row_a];
                [enc setBuffer:in_buf offset:ci atIndex:0];
                [enc setBuffer:p->scratch offset:0 atIndex:1];
                [enc setBuffer:p->tw_a offset:0 atIndex:2];
                [enc setBytes:&rp1 length:sizeof(rp1) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tgs1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(p->row_tpg_a, 1, 1)];

                gpu_row_params rp2 = {
                    .count = w,
                    .out_stride = h,
                    .tr_rows = w,
                    .flags = 1u,
                    .scale = out_scale,
                };
                [enc setComputePipelineState:p->p_row_b];
                [enc setBuffer:p->scratch offset:0 atIndex:0];
                [enc setBuffer:out_buf offset:co atIndex:1];
                [enc setBuffer:p->tw_b offset:0 atIndex:2];
                [enc setBytes:&rp2 length:sizeof(rp2) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(w, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(p->row_tpg_b, 1, 1)];
            }
        }
    }

    [enc endEncoding];
}

static bm_status wait_cb_event(id<MTLSharedEvent> ev, uint64_t sig,
                               id<MTLCommandBuffer> cb) {
    uint64_t t0 = bm_cpu_now_ns();
    while (ev.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - t0 > BM_GPU_FFT_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    if (cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

bm_status bm_gpu_fft_create(void *device, void *queue, const bm_fft_desc *desc,
                            bm_gpu_fft **out, char *message,
                            size_t message_size) {
    set_msg(message, message_size, "");
    if (desc == NULL || out == NULL) {
        set_msg(message, message_size, "NULL descriptor or output pointer");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (bm_fft_desc_check(desc) != BM_OK) {
        set_msg(message, message_size, "invalid FFT descriptor");
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "Metal command queue creation failed");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size, "Metal shared event creation failed");
            return BM_ERR_METAL;
        }

        bm_gpu_fft *p = (bm_gpu_fft *)calloc(1, sizeof(*p));
        if (p == NULL) {
            set_msg(message, message_size, "host allocation failed");
            return BM_ERR_MEMORY;
        }
        if (pthread_mutex_init(&p->lock, NULL) != 0) {
            free(p);
            set_msg(message, message_size, "mutex init failed");
            return BM_ERR_MEMORY;
        }
        p->device = dev;
        p->queue = q;
        p->event = ev;
        p->event_val = 0;
        p->desc = *desc;
        p->in_bytes = bm_fft_input_bytes(desc);
        p->out_bytes = bm_fft_output_bytes(desc);
        p->slice_in_bytes = p->in_bytes / desc->batch;
        p->slice_out_bytes = p->out_bytes / desc->batch;
        p->gpu_frac = (desc->rank == 2u) ? 0.78 : 0.65;
        p->hetero_calls = 0u;

        *out = p;
        return BM_OK;
    }
}

void bm_gpu_fft_free(bm_gpu_fft *plan) {
    if (plan == NULL) {
        return;
    }
    if (plan->cpu != NULL) {
        bm_cpu_fft_free(plan->cpu);
        plan->cpu = NULL;
    }
    pthread_mutex_destroy(&plan->lock);
    plan->p_row_a = nil;
    plan->p_row_b = nil;
    plan->p_col_a = nil;
    plan->p_col_b = nil;
    plan->p_herm = nil;
    plan->p_r2c_16k = nil;
    plan->tw_a = nil;
    plan->tw_b = nil;
    plan->tw_r2c_16k = nil;
    plan->scratch = nil;
    plan->lib = nil;
    plan->event = nil;
    plan->queue = nil;
    plan->device = nil;
    free(plan);
}

bm_status bm_gpu_fft_prepare(bm_gpu_fft *plan, bm_fft_mode mode, char *message,
                             size_t message_size) {
    set_msg(message, message_size, "");
    if (plan == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid plan or execution mode");
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&plan->lock);
    bm_status st = BM_OK;
    if (mode != BM_FFT_CPU) {
        st = ensure_gpu_prepared_locked(plan, message, message_size);
    }
    if (st == BM_OK && mode != BM_FFT_GPU) {
        st = ensure_cpu_prepared_locked(plan, message, message_size);
    }
    pthread_mutex_unlock(&plan->lock);
    return st;
}

bm_status bm_gpu_fft_encode(bm_gpu_fft *plan, void *command_buffer,
                            void *in_buf, size_t in_off, void *out_buf,
                            size_t out_off) {
    if (plan == NULL || command_buffer == NULL || in_buf == NULL ||
        out_buf == NULL) {
        return BM_ERR_ARG;
    }
    if ((in_off & 3u) != 0 || (out_off & 3u) != 0) {
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

        if (in_off > ib.length || plan->in_bytes > ib.length - in_off) {
            return BM_ERR_ARG;
        }
        if (out_off > ob.length || plan->out_bytes > ob.length - out_off) {
            return BM_ERR_ARG;
        }
        if (ib == ob) {
            bool overlaps = (in_off < out_off + plan->out_bytes) &&
                            (out_off < in_off + plan->in_bytes);
            if (plan->desc.kind != BM_FFT_C2C) {
                if (overlaps) {
                    return BM_ERR_ARG;
                }
            } else if (overlaps && in_off != out_off) {
                return BM_ERR_ARG;
            }
        }

        pthread_mutex_lock(&plan->lock);
        bm_status st = ensure_gpu_prepared_locked(plan, NULL, 0);
        if (st == BM_OK) {
            encode_gpu_range_locked(plan, cb, ib, in_off, ob, out_off,
                                    0u, plan->desc.batch);
        }
        pthread_mutex_unlock(&plan->lock);
        return st;
    }
}

bm_status bm_gpu_fft_run(bm_gpu_fft *plan, void *in_buf, void *out_buf,
                         bm_fft_mode mode, double *gpu_ns_out) {
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (plan == NULL || in_buf == NULL || out_buf == NULL || !valid_mode(mode)) {
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

        if (ib.length < plan->in_bytes || ob.length < plan->out_bytes) {
            return BM_ERR_ARG;
        }
        if (ib == ob && plan->desc.kind != BM_FFT_C2C) {
            return BM_ERR_ARG;
        }

        bool is_private = (ib.storageMode == MTLStorageModePrivate ||
                           ob.storageMode == MTLStorageModePrivate ||
                           ib.contents == NULL || ob.contents == NULL);
        if ((mode == BM_FFT_CPU || mode == BM_FFT_HETERO) && is_private) {
            return BM_ERR_ARG;
        }

        bm_fft_mode eff = mode;
        uint64_t total_pts = (uint64_t)plan->desc.batch * (uint64_t)plan->desc.n0 *
                             (uint64_t)((plan->desc.rank == 2u) ? plan->desc.n1 : 1u);
        if (eff == BM_FFT_AUTO) {
            if (is_private) {
                eff = BM_FFT_GPU;
            } else if (total_pts <= 65536ull) {
                eff = BM_FFT_CPU;
            } else if (plan->desc.batch >= 8u && total_pts >= 2097152ull &&
                       (plan->desc.kind == BM_FFT_C2C || plan->desc.batch >= 32u)) {
                eff = BM_FFT_HETERO;
            } else {
                eff = BM_FFT_GPU;
            }
        }
        if (eff == BM_FFT_HETERO) {
            uint32_t min_b = (plan->desc.kind == BM_FFT_C2C) ? 2u : 32u;
            if (plan->desc.batch < min_b) {
                eff = BM_FFT_GPU;
            }
        }

        pthread_mutex_lock(&plan->lock);
        bm_status st = BM_OK;
        if (eff == BM_FFT_CPU) {
            st = ensure_cpu_prepared_locked(plan, NULL, 0);
            if (st == BM_OK) {
                st = bm_cpu_fft_run(plan->cpu, ib.contents, ob.contents);
            }
        } else if (eff == BM_FFT_GPU) {
            st = ensure_gpu_prepared_locked(plan, NULL, 0);
            if (st == BM_OK) {
                id<MTLCommandBuffer> cb =
                    [plan->queue commandBufferWithUnretainedReferences];
                if (cb == nil) {
                    st = BM_ERR_METAL;
                } else {
                    encode_gpu_range_locked(plan, cb, ib, 0, ob, 0,
                                            0u, plan->desc.batch);
                    if (gpu_ns_out != NULL) {
                        [cb commit];
                        pthread_mutex_unlock(&plan->lock);
                        [cb waitUntilCompleted];
                        pthread_mutex_lock(&plan->lock);
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            st = BM_ERR_METAL;
                        } else if (cb.GPUEndTime > cb.GPUStartTime) {
                            *gpu_ns_out = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                        }
                    } else {
                        uint64_t sig = ++plan->event_val;
                        [cb encodeSignalEvent:plan->event value:sig];
                        [cb commit];
                        pthread_mutex_unlock(&plan->lock);
                        st = wait_cb_event(plan->event, sig, cb);
                        pthread_mutex_lock(&plan->lock);
                    }
                }
            }
        } else {
            // BM_FFT_HETERO: concurrent Metal GPU [0, gpu_batch) + 10-core CPU [gpu_batch, batch)
            st = ensure_gpu_prepared_locked(plan, NULL, 0);
            if (st == BM_OK) {
                st = ensure_cpu_prepared_locked(plan, NULL, 0);
            }
            if (st == BM_OK) {
                uint32_t b = plan->desc.batch;
                uint32_t gb = (uint32_t)(plan->gpu_frac * (double)b + 0.5);
                if (plan->desc.kind != BM_FFT_C2C) {
                    gb = (gb + 8u) & ~15u;
                    if (gb < 16u) {
                        gb = 16u;
                    }
                    if (gb >= b) {
                        gb = (b > 16u) ? ((b - 1u) & ~15u) : 16u;
                    }
                }
                if (gb < 1u) {
                    gb = 1u;
                }
                if (gb >= b) {
                    gb = b - 1u;
                }
                uint32_t cb_cnt = b - gb;

                id<MTLCommandBuffer> cb =
                    [plan->queue commandBufferWithUnretainedReferences];
                if (cb == nil) {
                    st = BM_ERR_METAL;
                } else {
                    encode_gpu_range_locked(plan, cb, ib, 0, ob, 0, 0u, gb);
                    bool need_ts = (gpu_ns_out != NULL || plan->hetero_calls < 3u);
                    uint64_t sig = 0;
                    if (!need_ts) {
                        sig = ++plan->event_val;
                        [cb encodeSignalEvent:plan->event value:sig];
                    }
                    uint64_t t0 = bm_cpu_now_ns();
                    [cb commit];

                    bm_status cpu_st = bm_cpu_fft_run_range(
                        plan->cpu, ib.contents, ob.contents, gb, cb_cnt);
                    uint64_t t_cpu = bm_cpu_now_ns() - t0;

                    bm_status gpu_st = BM_OK;
                    double gpu_dur_ns = 0.0;
                    if (need_ts) {
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            gpu_st = BM_ERR_METAL;
                        } else if (cb.GPUEndTime > cb.GPUStartTime) {
                            gpu_dur_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                            if (gpu_ns_out != NULL) {
                                *gpu_ns_out = gpu_dur_ns;
                            }
                        }
                    } else {
                        gpu_st = wait_cb_event(plan->event, sig, cb);
                    }
                    uint64_t t_gpu = bm_cpu_now_ns() - t0;

                    if (cpu_st != BM_OK) {
                        st = cpu_st;
                    } else if (gpu_st != BM_OK) {
                        st = gpu_st;
                    } else if (t_cpu > 0 && t_gpu > 0) {
                        const double t_launch = 55000.0;
                        double obs_cpu = (double)t_cpu / (double)cb_cnt;
                        if (plan->c_cpu_ns <= 0.0) {
                            plan->c_cpu_ns = obs_cpu;
                        } else {
                            plan->c_cpu_ns = 0.7 * plan->c_cpu_ns + 0.3 * obs_cpu;
                        }
                        if (need_ts && gpu_dur_ns > 0.0) {
                            double obs_gpu = gpu_dur_ns / (double)gb;
                            if (plan->c_gpu_ns <= 0.0) {
                                plan->c_gpu_ns = obs_gpu;
                            } else {
                                plan->c_gpu_ns = 0.5 * plan->c_gpu_ns + 0.5 * obs_gpu;
                            }
                            double denom = (plan->c_gpu_ns + plan->c_cpu_ns) * (double)b;
                            if (denom > 0.0) {
                                double f_tgt = (plan->c_cpu_ns * (double)b - t_launch) / denom;
                                if (f_tgt < 0.25) {
                                    f_tgt = 0.25;
                                } else if (f_tgt > 0.92) {
                                    f_tgt = 0.92;
                                }
                                plan->gpu_frac = f_tgt;
                            }
                        } else if (plan->c_cpu_ns > 0.0 && plan->c_gpu_ns > 0.0) {
                            int64_t wait_ns = (int64_t)t_gpu - (int64_t)t_cpu;
                            double step = 1.0 / (double)b;
                            if ((double)wait_ns > plan->c_cpu_ns * 0.9 && gb > 1u) {
                                plan->gpu_frac -= step;
                                if (plan->gpu_frac < 0.25) {
                                    plan->gpu_frac = 0.25;
                                }
                            } else if (wait_ns < 2000 &&
                                       (double)t_cpu > (t_launch + plan->c_gpu_ns * (double)(gb + 1u)) * 1.1 &&
                                       gb + 1u < b) {
                                plan->gpu_frac += step;
                                if (plan->gpu_frac > 0.92) {
                                    plan->gpu_frac = 0.92;
                                }
                            }
                        }
                        if (plan->hetero_calls < 1000u) {
                            plan->hetero_calls++;
                        }
                    }
                }
            }
        }
        pthread_mutex_unlock(&plan->lock);
        return st;
    }
}
