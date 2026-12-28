// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/grid3d.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice helpers defined in src/cpu_grid3d.c for zero-copy
// whole-machine unified-memory execution.
__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_fft_xy_slabs(
    const bm_grid3d_fft_desc *desc, const void *in, void *out, int kind,
    float scale, uint32_t z_start, uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_fft_z_cols(
    const bm_cfloat *in, bm_cfloat *out, uint32_t dz, uint32_t dy,
    uint32_t stride_x, int inv, float scale, uint32_t x_start, uint32_t x_end,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_stencil7_zrange(
    const bm_grid3d_stencil_desc *desc, const float *in, float *out,
    const float weights[7], uint32_t z_start, uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_stencil27_zrange(
    const bm_grid3d_stencil_desc *desc, const float *in, float *out,
    const float weights[27], uint32_t z_start, uint32_t z_end,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_heat_step_zrange(
    uint32_t dz, uint32_t dy, uint32_t dx, bm_grid3d_bc bc, float alpha,
    const float *in, float *out, uint32_t z_start, uint32_t z_end,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_wave_step_zrange(
    const bm_grid3d_wave_desc *desc, const float *u_prev, const float *u_curr,
    float *u_next, uint32_t z_start, uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_sep_conv_xy_zrange(
    const bm_grid3d_sep_conv_desc *desc, const float *in, float *out,
    const float *ky, const float *kx, uint32_t z_start, uint32_t z_end,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_sep_conv_z_zrange(
    const bm_grid3d_sep_conv_desc *desc, const float *in, float *out,
    const float *kz, uint32_t z_start, uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_grid3d_dw_conv3d_zrange(
    const bm_grid3d_dw_conv_desc *desc, const float *in, const float *weights,
    const float *bias, float *out, uint32_t z_start, uint32_t z_end,
    uint32_t threads);

#define GRID3D_PI 3.14159265358979323846264338327950288
#define GRID3D_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GRID3D_HETERO_RATE_WEIGHT 0.5
#define GRID3D_HETERO_SNAP_RATIO 1.35
#define GRID3D_HETERO_OH_CAP_NS 2000000ull
#define GRID3D_HETERO_HYSTERESIS 0.02
#define GRID3D_HETERO_MIN_FRAC 0.30
#define GRID3D_HETERO_MAX_FRAC 0.96
#define GRID3D_FFT_L2_SLAB_BUDGET (4u << 20)

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_grid3d_mode m)
{
    return m >= BM_GRID3D_AUTO && m <= BM_GRID3D_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) {
        return 0;
    }
    if (off > buf.length || need > buf.length - off) {
        return 0;
    }
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) {
        return 0;
    }
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int bufs_partial_overlap(id<MTLBuffer> a, size_t a_off,
                                       size_t a_len, id<MTLBuffer> b,
                                       size_t b_off, size_t b_len)
{
    if (a == b && a_off == b_off) {
        return 0;
    }
    return bufs_overlap(a, a_off, a_len, b, b_off, b_len);
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

// ---------------------------------------------------------------------------
// Shared Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_fft_row_params {
    uint32_t count;
    uint32_t in_off_elems;
    uint32_t out_off_elems;
    uint32_t in_stride;
    uint32_t out_stride;
    float scale;
} gpu_fft_row_params;

typedef struct gpu_fft_pencil_params {
    uint32_t outer_count;
    uint32_t col_start;
    uint32_t col_count;
    uint32_t in_off_elems;
    uint32_t out_off_elems;
    uint32_t in_row_stride;
    uint32_t in_outer_stride;
    uint32_t out_row_stride;
    uint32_t out_outer_stride;
    float scale;
} gpu_fft_pencil_params;

typedef struct gpu_fft_slab_params {
    uint32_t z_start;
    uint32_t z_count;
    float scale;
    uint32_t pad0;
} gpu_fft_slab_params;

typedef struct gpu_stencil7_params {
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    uint32_t bc;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t z_chunk;
    uint32_t pad0;
    float w[7];
    float pad1;
} gpu_stencil7_params;

typedef struct gpu_stencil27_params {
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    uint32_t bc;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t z_chunk;
    uint32_t pad0;
    float w[27];
    float pad1;
} gpu_stencil27_params;

typedef struct gpu_heat_params {
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    uint32_t bc;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t z_chunk;
    uint32_t steps_fused;
    float alpha;
    uint32_t pad0;
} gpu_heat_params;

typedef struct gpu_wave_params {
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    uint32_t bc;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t z_chunk;
    uint32_t order;
    uint32_t pml_width;
    uint32_t write_prev;
    uint32_t steps_fused;
    uint32_t pad0;
    float c2;
    float damping;
} gpu_wave_params;

// Mirrors struct gpu_pad_x_params in the Metal source.
typedef struct gpu_pad_x_p {
    uint32_t dx;
    uint32_t dy;
    uint32_t dz;
    uint32_t dxp;
} gpu_pad_x_p;

typedef struct gpu_sep_params {
    uint32_t channels;
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    uint32_t rx;
    uint32_t ry;
    uint32_t rz;
    uint32_t bc;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t z_chunk;
    uint32_t pad0;
    float kx[15];
    float pad1;
    float ky[15];
    float pad2;
    float kz[15];
    float pad3;
} gpu_sep_params;

typedef struct gpu_dw3d_params {
    uint32_t batch;
    uint32_t channels;
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    uint32_t ksize;
    uint32_t bc;
    uint32_t act;
    uint32_t has_bias;
    uint32_t z_start;
    uint32_t z_end;
    uint32_t z_chunk;
} gpu_dw3d_params;

// ---------------------------------------------------------------------------
// MSL Source 1: 3D FFT (C2C Row, R2C/C2R Fused Row, 64x64 XY Slab, Pencils)
// Compiled with #define FFT_INV 0 or 1 under MTLMathModeSafe.
// All twiddle LUT pointers are device const float2 * (L1D banked, never
// constant broadcast). Zero-padding XOR swizzle swz16 eliminates bank conflicts.
// ---------------------------------------------------------------------------

static NSString *grid3d_fft_metal_source(int inv)
{
    static const char body[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct gpu_fft_row_params {\n"
        "    uint count;\n"
        "    uint in_off_elems;\n"
        "    uint out_off_elems;\n"
        "    uint in_stride;\n"
        "    uint out_stride;\n"
        "    float scale;\n"
        "};\n"
        "\n"
        "struct gpu_fft_pencil_params {\n"
        "    uint outer_count;\n"
        "    uint col_start;\n"
        "    uint col_count;\n"
        "    uint in_off_elems;\n"
        "    uint out_off_elems;\n"
        "    uint in_row_stride;\n"
        "    uint in_outer_stride;\n"
        "    uint out_row_stride;\n"
        "    uint out_outer_stride;\n"
        "    float scale;\n"
        "};\n"
        "\n"
        "struct gpu_fft_slab_params {\n"
        "    uint z_start;\n"
        "    uint z_count;\n"
        "    float scale;\n"
        "    uint pad0;\n"
        "};\n"
        "\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "\n"
        "static inline uint swz16(uint i) {\n"
        "    return i ^ (((i >> 4) ^ (i >> 8)) & 15u);\n"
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
        "    x5  = cmul(x5,  float2(c1, s1));\n"
        "    x6  = float2((x6.x + x6.y) * c2, (x6.y - x6.x) * c2);\n"
        "    x7  = cmul(x7,  float2(-s1, -c1));\n"
        "    x9  = float2((x9.x + x9.y) * c2, (x9.y - x9.x) * c2);\n"
        "    x10 = float2(x10.y, -x10.x);\n"
        "    x11 = float2((x11.y - x11.x) * c2, -(x11.x + x11.y) * c2);\n"
        "    x13 = cmul(x13, float2(-s1, -c1));\n"
        "    x14 = float2((x14.y - x14.x) * c2, -(x14.x + x14.y) * c2);\n"
        "    x15 = cmul(x15, float2(-c1, -s1));\n"
        "#else\n"
        "    const float s1 = 0.3826834323650897717f;\n"
        "    x5  = cmul(x5,  float2(c1, s1));\n"
        "    x6  = float2((x6.x - x6.y) * c2, (x6.x + x6.y) * c2);\n"
        "    x7  = cmul(x7,  float2(s1, c1));\n"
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
        "// General in-smem Stockham FFT for N in {16, 32, 64, 128, 256, 512}\n"
        "template<uint N>\n"
        "static inline void fft_sm_exec(threadgroup float2 *sm, uint base, uint t,\n"
        "                               device const float2 *tw) {\n"
        "    if (N == 16u) {\n"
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
        "    }\n"
        "}\n"
        "\n"
        "// Register-only Row C2C FFT for N = 2, 4, 8\n"
        "kernel void fft3d_row_2(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_row_params &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    (void)tw;\n"
        "    if (gid >= p.count) return;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(gid) * p.in_stride;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(gid) * p.out_stride;\n"
        "    float2 v0 = xi[0], v1 = xi[1];\n"
        "    radix2(v0, v1);\n"
        "    xo[0] = v0 * p.scale; xo[1] = v1 * p.scale;\n"
        "}\n"
        "\n"
        "kernel void fft3d_row_4(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_row_params &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    (void)tw;\n"
        "    if (gid >= p.count) return;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(gid) * p.in_stride;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(gid) * p.out_stride;\n"
        "    float2 v0 = xi[0], v1 = xi[1], v2 = xi[2], v3 = xi[3];\n"
        "    radix4(v0, v1, v2, v3);\n"
        "    float sc = p.scale;\n"
        "    xo[0] = v0 * sc; xo[1] = v1 * sc; xo[2] = v2 * sc; xo[3] = v3 * sc;\n"
        "}\n"
        "\n"
        "kernel void fft3d_row_8(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_row_params &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    (void)tw;\n"
        "    if (gid >= p.count) return;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(gid) * p.in_stride;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(gid) * p.out_stride;\n"
        "    float2 v0=xi[0], v1=xi[1], v2=xi[2], v3=xi[3], v4=xi[4], v5=xi[5], v6=xi[6], v7=xi[7];\n"
        "    radix8(v0, v1, v2, v3, v4, v5, v6, v7);\n"
        "    float sc = p.scale;\n"
        "    xo[0]=v0*sc; xo[1]=v1*sc; xo[2]=v2*sc; xo[3]=v3*sc;\n"
        "    xo[4]=v4*sc; xo[5]=v5*sc; xo[6]=v6*sc; xo[7]=v7*sc;\n"
        "}\n"
        "\n"
        "template<uint N, uint K>\n"
        "static inline void run_row_c2c(\n"
        "    device const float2 *in, device float2 *out, device const float2 *tw,\n"
        "    constant gpu_fft_row_params &p, uint tgid, ushort tid, threadgroup float2 *sm)\n"
        "{\n"
        "    const uint T = N / 8u;\n"
        "    uint local_b = uint(tid) / T;\n"
        "    uint t = uint(tid) & (T - 1u);\n"
        "    uint b = tgid * K + local_b;\n"
        "    uint base = local_b * N;\n"
        "    bool active = (b < p.count);\n"
        "    if (active) {\n"
        "        device const float2 *xi = in + ulong(p.in_off_elems) + ulong(b) * p.in_stride;\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint idx = t + u * T;\n"
        "            sm[base + swz16(idx)] = xi[idx];\n"
        "        }\n"
        "    } else {\n"
        "        for (uint u = 0u; u < 8u; u++) sm[base + swz16(t + u * T)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_sm_exec<N>(sm, base, t, tw);\n"
        "    if (active) {\n"
        "        device float2 *xo = out + ulong(p.out_off_elems) + ulong(b) * p.out_stride;\n"
        "        float sc = p.scale;\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint idx = t + u * T;\n"
        "            xo[idx] = sm[base + swz16(idx)] * sc;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "#define DEF_FFT3D_ROW(N, K)                                                 \\\n"
        "kernel void fft3d_row_##N(                                                  \\\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\\\n"
        "    device const float2 *tw [[buffer(2)]],                                  \\\n"
        "    constant gpu_fft_row_params &p [[buffer(3)]],                           \\\n"
        "    uint tgid [[threadgroup_position_in_grid]],                             \\\n"
        "    ushort tid [[thread_index_in_threadgroup]])                             \\\n"
        "{                                                                           \\\n"
        "    threadgroup float2 sm[(N) * (K)];                                       \\\n"
        "    run_row_c2c<(N), (K)>(in, out, tw, p, tgid, tid, sm);                   \\\n"
        "}\n"
        "DEF_FFT3D_ROW(16, 32)\n"
        "DEF_FFT3D_ROW(32, 16)\n"
        "\n"
        "// 1-barrier radix-8 x radix-8 8-row 64-pt Row FFT (64T, 4 KiB)\n"
        "kernel void fft3d_row_64(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_row_params &p [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float2 sm[512];\n"
        "    uint local_b = uint(tid) >> 3, t = uint(tid) & 7u;\n"
        "    uint b = tgid * 8u + local_b;\n"
        "    uint base = local_b * 64u;\n"
        "    bool active = (b < p.count);\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    if (active) {\n"
        "        device const float2 *xi = in + ulong(p.in_off_elems) + ulong(b) * p.in_stride;\n"
        "        v0=xi[t+ 0u]; v1=xi[t+ 8u]; v2=xi[t+16u]; v3=xi[t+24u];\n"
        "        v4=xi[t+32u]; v5=xi[t+40u]; v6=xi[t+48u]; v7=xi[t+56u];\n"
        "    }\n"
        "    radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
        "    uint o0 = t * 8u;\n"
        "    sm[base+swz16(o0+0u)]=v0; sm[base+swz16(o0+1u)]=v1;\n"
        "    sm[base+swz16(o0+2u)]=v2; sm[base+swz16(o0+3u)]=v3;\n"
        "    sm[base+swz16(o0+4u)]=v4; sm[base+swz16(o0+5u)]=v5;\n"
        "    sm[base+swz16(o0+6u)]=v6; sm[base+swz16(o0+7u)]=v7;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (active) {\n"
        "        float2 z0 = sm[base + swz16(t +  0u)];\n"
        "        float2 z1 = cmul(sm[base + swz16(t +  8u)], tw[(1u * t) & 63u]);\n"
        "        float2 z2 = cmul(sm[base + swz16(t + 16u)], tw[(2u * t) & 63u]);\n"
        "        float2 z3 = cmul(sm[base + swz16(t + 24u)], tw[(3u * t) & 63u]);\n"
        "        float2 z4 = cmul(sm[base + swz16(t + 32u)], tw[(4u * t) & 63u]);\n"
        "        float2 z5 = cmul(sm[base + swz16(t + 40u)], tw[(5u * t) & 63u]);\n"
        "        float2 z6 = cmul(sm[base + swz16(t + 48u)], tw[(6u * t) & 63u]);\n"
        "        float2 z7 = cmul(sm[base + swz16(t + 56u)], tw[(7u * t) & 63u]);\n"
        "        radix8(z0,z1,z2,z3,z4,z5,z6,z7);\n"
        "        device float2 *xo = out + ulong(p.out_off_elems) + ulong(b) * p.out_stride;\n"
        "        float sc = p.scale;\n"
        "        xo[t+ 0u]=z0*sc; xo[t+ 8u]=z1*sc; xo[t+16u]=z2*sc; xo[t+24u]=z3*sc;\n"
        "        xo[t+32u]=z4*sc; xo[t+40u]=z5*sc; xo[t+48u]=z6*sc; xo[t+56u]=z7*sc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1-barrier radix-16 x radix-8 8-row 128-pt Row FFT (64T, 8 KiB)\n"
        "kernel void fft3d_row_128(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_row_params &p [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float2 sm[1024];\n"
        "    uint local_b = uint(tid) >> 3, t = uint(tid) & 7u;\n"
        "    uint b = tgid * 8u + local_b;\n"
        "    uint base = local_b * 128u;\n"
        "    bool active = (b < p.count);\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;\n"
        "    if (active) {\n"
        "        device const float2 *xi = in + ulong(p.in_off_elems) + ulong(b) * p.in_stride;\n"
        "        v0=xi[t+  0u]; v1=xi[t+  8u]; v2=xi[t+ 16u]; v3=xi[t+ 24u];\n"
        "        v4=xi[t+ 32u]; v5=xi[t+ 40u]; v6=xi[t+ 48u]; v7=xi[t+ 56u];\n"
        "        v8=xi[t+ 64u]; v9=xi[t+ 72u]; v10=xi[t+80u]; v11=xi[t+88u];\n"
        "        v12=xi[t+96u]; v13=xi[t+104u];v14=xi[t+112u];v15=xi[t+120u];\n"
        "    }\n"
        "    radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
        "    uint o0 = t * 16u;\n"
        "    sm[base+swz16(o0+ 0u)]=v0;  sm[base+swz16(o0+ 1u)]=v1;\n"
        "    sm[base+swz16(o0+ 2u)]=v2;  sm[base+swz16(o0+ 3u)]=v3;\n"
        "    sm[base+swz16(o0+ 4u)]=v4;  sm[base+swz16(o0+ 5u)]=v5;\n"
        "    sm[base+swz16(o0+ 6u)]=v6;  sm[base+swz16(o0+ 7u)]=v7;\n"
        "    sm[base+swz16(o0+ 8u)]=v8;  sm[base+swz16(o0+ 9u)]=v9;\n"
        "    sm[base+swz16(o0+10u)]=v10; sm[base+swz16(o0+11u)]=v11;\n"
        "    sm[base+swz16(o0+12u)]=v12; sm[base+swz16(o0+13u)]=v13;\n"
        "    sm[base+swz16(o0+14u)]=v14; sm[base+swz16(o0+15u)]=v15;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (active) {\n"
        "        device float2 *xo = out + ulong(p.out_off_elems) + ulong(b) * p.out_stride;\n"
        "        float sc = p.scale;\n"
        "        uint k1a = t;\n"
        "        float2 a0 = sm[base + swz16(k1a +   0u)];\n"
        "        float2 a1 = cmul(sm[base + swz16(k1a +  16u)], tw[(1u * k1a) & 127u]);\n"
        "        float2 a2 = cmul(sm[base + swz16(k1a +  32u)], tw[(2u * k1a) & 127u]);\n"
        "        float2 a3 = cmul(sm[base + swz16(k1a +  48u)], tw[(3u * k1a) & 127u]);\n"
        "        float2 a4 = cmul(sm[base + swz16(k1a +  64u)], tw[(4u * k1a) & 127u]);\n"
        "        float2 a5 = cmul(sm[base + swz16(k1a +  80u)], tw[(5u * k1a) & 127u]);\n"
        "        float2 a6 = cmul(sm[base + swz16(k1a +  96u)], tw[(6u * k1a) & 127u]);\n"
        "        float2 a7 = cmul(sm[base + swz16(k1a + 112u)], tw[(7u * k1a) & 127u]);\n"
        "        radix8(a0,a1,a2,a3,a4,a5,a6,a7);\n"
        "        xo[k1a+  0u]=a0*sc; xo[k1a+ 16u]=a1*sc; xo[k1a+ 32u]=a2*sc; xo[k1a+ 48u]=a3*sc;\n"
        "        xo[k1a+ 64u]=a4*sc; xo[k1a+ 80u]=a5*sc; xo[k1a+ 96u]=a6*sc; xo[k1a+112u]=a7*sc;\n"
        "        uint k1b = t + 8u;\n"
        "        float2 b0 = sm[base + swz16(k1b +   0u)];\n"
        "        float2 b1 = cmul(sm[base + swz16(k1b +  16u)], tw[(1u * k1b) & 127u]);\n"
        "        float2 b2 = cmul(sm[base + swz16(k1b +  32u)], tw[(2u * k1b) & 127u]);\n"
        "        float2 b3 = cmul(sm[base + swz16(k1b +  48u)], tw[(3u * k1b) & 127u]);\n"
        "        float2 b4 = cmul(sm[base + swz16(k1b +  64u)], tw[(4u * k1b) & 127u]);\n"
        "        float2 b5 = cmul(sm[base + swz16(k1b +  80u)], tw[(5u * k1b) & 127u]);\n"
        "        float2 b6 = cmul(sm[base + swz16(k1b +  96u)], tw[(6u * k1b) & 127u]);\n"
        "        float2 b7 = cmul(sm[base + swz16(k1b + 112u)], tw[(7u * k1b) & 127u]);\n"
        "        radix8(b0,b1,b2,b3,b4,b5,b6,b7);\n"
        "        xo[k1b+  0u]=b0*sc; xo[k1b+ 16u]=b1*sc; xo[k1b+ 32u]=b2*sc; xo[k1b+ 48u]=b3*sc;\n"
        "        xo[k1b+ 64u]=b4*sc; xo[k1b+ 80u]=b5*sc; xo[k1b+ 96u]=b6*sc; xo[k1b+112u]=b7*sc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1-barrier radix-16 x radix-16 4-row 256-pt Row FFT (64T, 8 KiB)\n"
        "kernel void fft3d_row_256(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_row_params &p [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float2 sm[1024];\n"
        "    uint local_b = uint(tid) >> 4, t = uint(tid) & 15u;\n"
        "    uint b = tgid * 4u + local_b;\n"
        "    uint base = local_b * 256u;\n"
        "    bool active = (b < p.count);\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;\n"
        "    if (active) {\n"
        "        device const float2 *xi = in + ulong(p.in_off_elems) + ulong(b) * p.in_stride;\n"
        "        v0=xi[t+0u];    v1=xi[t+16u];   v2=xi[t+32u];   v3=xi[t+48u];\n"
        "        v4=xi[t+64u];   v5=xi[t+80u];   v6=xi[t+96u];   v7=xi[t+112u];\n"
        "        v8=xi[t+128u];  v9=xi[t+144u];  v10=xi[t+160u]; v11=xi[t+176u];\n"
        "        v12=xi[t+192u]; v13=xi[t+208u]; v14=xi[t+224u]; v15=xi[t+240u];\n"
        "    }\n"
        "    radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
        "    uint o0 = t * 16u;\n"
        "    sm[base+swz16(o0+ 0u)]=v0;  sm[base+swz16(o0+ 1u)]=v1;\n"
        "    sm[base+swz16(o0+ 2u)]=v2;  sm[base+swz16(o0+ 3u)]=v3;\n"
        "    sm[base+swz16(o0+ 4u)]=v4;  sm[base+swz16(o0+ 5u)]=v5;\n"
        "    sm[base+swz16(o0+ 6u)]=v6;  sm[base+swz16(o0+ 7u)]=v7;\n"
        "    sm[base+swz16(o0+ 8u)]=v8;  sm[base+swz16(o0+ 9u)]=v9;\n"
        "    sm[base+swz16(o0+10u)]=v10; sm[base+swz16(o0+11u)]=v11;\n"
        "    sm[base+swz16(o0+12u)]=v12; sm[base+swz16(o0+13u)]=v13;\n"
        "    sm[base+swz16(o0+14u)]=v14; sm[base+swz16(o0+15u)]=v15;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (active) {\n"
        "        float2 z0  = sm[base + swz16(t +   0u)];\n"
        "        float2 z1  = cmul(sm[base + swz16(t +  16u)], tw[( 1u * t) & 255u]);\n"
        "        float2 z2  = cmul(sm[base + swz16(t +  32u)], tw[( 2u * t) & 255u]);\n"
        "        float2 z3  = cmul(sm[base + swz16(t +  48u)], tw[( 3u * t) & 255u]);\n"
        "        float2 z4  = cmul(sm[base + swz16(t +  64u)], tw[( 4u * t) & 255u]);\n"
        "        float2 z5  = cmul(sm[base + swz16(t +  80u)], tw[( 5u * t) & 255u]);\n"
        "        float2 z6  = cmul(sm[base + swz16(t +  96u)], tw[( 6u * t) & 255u]);\n"
        "        float2 z7  = cmul(sm[base + swz16(t + 112u)], tw[( 7u * t) & 255u]);\n"
        "        float2 z8  = cmul(sm[base + swz16(t + 128u)], tw[( 8u * t) & 255u]);\n"
        "        float2 z9  = cmul(sm[base + swz16(t + 144u)], tw[( 9u * t) & 255u]);\n"
        "        float2 z10 = cmul(sm[base + swz16(t + 160u)], tw[(10u * t) & 255u]);\n"
        "        float2 z11 = cmul(sm[base + swz16(t + 176u)], tw[(11u * t) & 255u]);\n"
        "        float2 z12 = cmul(sm[base + swz16(t + 192u)], tw[(12u * t) & 255u]);\n"
        "        float2 z13 = cmul(sm[base + swz16(t + 208u)], tw[(13u * t) & 255u]);\n"
        "        float2 z14 = cmul(sm[base + swz16(t + 224u)], tw[(14u * t) & 255u]);\n"
        "        float2 z15 = cmul(sm[base + swz16(t + 240u)], tw[(15u * t) & 255u]);\n"
        "        radix16(z0,z1,z2,z3,z4,z5,z6,z7,z8,z9,z10,z11,z12,z13,z14,z15);\n"
        "        device float2 *xo = out + ulong(p.out_off_elems) + ulong(b) * p.out_stride;\n"
        "        float sc = p.scale;\n"
        "        xo[t+  0u]=z0*sc;  xo[t+ 16u]=z1*sc;  xo[t+ 32u]=z2*sc;  xo[t+ 48u]=z3*sc;\n"
        "        xo[t+ 64u]=z4*sc;  xo[t+ 80u]=z5*sc;  xo[t+ 96u]=z6*sc;  xo[t+112u]=z7*sc;\n"
        "        xo[t+128u]=z8*sc;  xo[t+144u]=z9*sc;  xo[t+160u]=z10*sc; xo[t+176u]=z11*sc;\n"
        "        xo[t+192u]=z12*sc; xo[t+208u]=z13*sc; xo[t+224u]=z14*sc; xo[t+240u]=z15*sc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 3-barrier radix-8^3 512-pt Row FFT (64T, 4 KiB)\n"
        "kernel void fft3d_row_512(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_row_params &p [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    if (tgid >= p.count) return;\n"
        "    threadgroup float2 sm[512];\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(tgid) * p.in_stride;\n"
        "    float2 v0=xi[tid+0u], v1=xi[tid+64u], v2=xi[tid+128u], v3=xi[tid+192u];\n"
        "    float2 v4=xi[tid+256u], v5=xi[tid+320u], v6=xi[tid+384u], v7=xi[tid+448u];\n"
        "    radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
        "    uint o0 = uint(tid) * 8u;\n"
        "    sm[swz16(o0+0u)]=v0; sm[swz16(o0+1u)]=v1; sm[swz16(o0+2u)]=v2; sm[swz16(o0+3u)]=v3;\n"
        "    sm[swz16(o0+4u)]=v4; sm[swz16(o0+5u)]=v5; sm[swz16(o0+6u)]=v6; sm[swz16(o0+7u)]=v7;\n"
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
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(tgid) * p.out_stride;\n"
        "    float sc = p.scale;\n"
        "    xo[r+  0u]=z0*sc; xo[r+ 64u]=z1*sc; xo[r+128u]=z2*sc; xo[r+192u]=z3*sc;\n"
        "    xo[r+256u]=z4*sc; xo[r+320u]=z5*sc; xo[r+384u]=z6*sc; xo[r+448u]=z7*sc;\n"
        "}\n"
        "\n"
        "// Fused single-pass 64x64 XY 2D-slab C2C FFT inside 32 KiB SMEM (512T)\n"
        "kernel void fft3d_xy_slab_64(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw64 [[buffer(2)]], constant gpu_fft_slab_params &p [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    if (tgid >= p.z_count) return;\n"
        "    threadgroup float2 sm[4096];\n"
        "    uint z = p.z_start + tgid;\n"
        "    uint y = uint(tid) >> 3;\n"
        "    uint tx = uint(tid) & 7u;\n"
        "    device const float2 *xi = in + ulong(z) * 4096u + ulong(y) * 64u;\n"
        "    // X stage 1: radix-8 from DRAM -> sm[y*64 + swz16(x)]\n"
        "    float2 v0=xi[tx+ 0u], v1=xi[tx+ 8u], v2=xi[tx+16u], v3=xi[tx+24u];\n"
        "    float2 v4=xi[tx+32u], v5=xi[tx+40u], v6=xi[tx+48u], v7=xi[tx+56u];\n"
        "    radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
        "    uint yb = y * 64u;\n"
        "    uint ox = tx * 8u;\n"
        "    sm[yb + swz16(ox+0u)]=v0; sm[yb + swz16(ox+1u)]=v1;\n"
        "    sm[yb + swz16(ox+2u)]=v2; sm[yb + swz16(ox+3u)]=v3;\n"
        "    sm[yb + swz16(ox+4u)]=v4; sm[yb + swz16(ox+5u)]=v5;\n"
        "    sm[yb + swz16(ox+6u)]=v6; sm[yb + swz16(ox+7u)]=v7;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // X stage 2: radix-8\n"
        "    v0 = sm[yb + swz16(tx +  0u)];\n"
        "    v1 = cmul(sm[yb + swz16(tx +  8u)], tw64[(1u * tx) & 63u]);\n"
        "    v2 = cmul(sm[yb + swz16(tx + 16u)], tw64[(2u * tx) & 63u]);\n"
        "    v3 = cmul(sm[yb + swz16(tx + 24u)], tw64[(3u * tx) & 63u]);\n"
        "    v4 = cmul(sm[yb + swz16(tx + 32u)], tw64[(4u * tx) & 63u]);\n"
        "    v5 = cmul(sm[yb + swz16(tx + 40u)], tw64[(5u * tx) & 63u]);\n"
        "    v6 = cmul(sm[yb + swz16(tx + 48u)], tw64[(6u * tx) & 63u]);\n"
        "    v7 = cmul(sm[yb + swz16(tx + 56u)], tw64[(7u * tx) & 63u]);\n"
        "    radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Store transposed into sm[x*64 + swz16(y)] so Y-FFT has contiguous column layout\n"
        "    sm[(tx +  0u) * 64u + swz16(y)] = v0; sm[(tx +  8u) * 64u + swz16(y)] = v1;\n"
        "    sm[(tx + 16u) * 64u + swz16(y)] = v2; sm[(tx + 24u) * 64u + swz16(y)] = v3;\n"
        "    sm[(tx + 32u) * 64u + swz16(y)] = v4; sm[(tx + 40u) * 64u + swz16(y)] = v5;\n"
        "    sm[(tx + 48u) * 64u + swz16(y)] = v6; sm[(tx + 56u) * 64u + swz16(y)] = v7;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Y stage 1 & 2 on column x = y (0..63), ty = tx (0..7)\n"
        "    stage_r8_sm<64u, 1u, 8u>(sm, yb, tx, tw64);\n"
        "    stage_r8_sm<64u, 8u, 1u>(sm, yb, tx, tw64);\n"
        "    // Coalesced row write back to DRAM: each thread writes 8 elements of row y\n"
        "    device float2 *xo = out + ulong(z) * 4096u + ulong(y) * 64u;\n"
        "    float sc = p.scale;\n"
        "    xo[tx +  0u] = sm[(tx +  0u) * 64u + swz16(y)] * sc;\n"
        "    xo[tx +  8u] = sm[(tx +  8u) * 64u + swz16(y)] * sc;\n"
        "    xo[tx + 16u] = sm[(tx + 16u) * 64u + swz16(y)] * sc;\n"
        "    xo[tx + 24u] = sm[(tx + 24u) * 64u + swz16(y)] * sc;\n"
        "    xo[tx + 32u] = sm[(tx + 32u) * 64u + swz16(y)] * sc;\n"
        "    xo[tx + 40u] = sm[(tx + 40u) * 64u + swz16(y)] * sc;\n"
        "    xo[tx + 48u] = sm[(tx + 48u) * 64u + swz16(y)] * sc;\n"
        "    xo[tx + 56u] = sm[(tx + 56u) * 64u + swz16(y)] * sc;\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Fused R2C / C2R Hermitian Row Pack/Unpack (operates on M = Dx/2)\n"
        "// -------------------------------------------------------------------\n"
        "#if FFT_INV == 0\n"
        "kernel void fft3d_r2c_unpack(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *twN [[buffer(2)]], constant gpu_fft_row_params &p [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]])\n"
        "{\n"
        "    // in_stride = M = Dx/2, out_stride = M + 1, gid.x in [0, M], gid.y in [0, count)\n"
        "    uint M = p.in_stride;\n"
        "    uint k = gid.x, row = gid.y;\n"
        "    if (k > M || row >= p.count) return;\n"
        "    device const float2 *zi = in + ulong(p.in_off_elems) + ulong(row) * M;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(row) * (M + 1u);\n"
        "    float sc = p.scale;\n"
        "    if (k == 0u) {\n"
        "        float2 z0 = zi[0];\n"
        "        xo[0] = float2((z0.x + z0.y) * sc, 0.0f);\n"
        "    } else if (k == M) {\n"
        "        float2 z0 = zi[0];\n"
        "        xo[M] = float2((z0.x - z0.y) * sc, 0.0f);\n"
        "    } else {\n"
        "        float2 zk = zi[k];\n"
        "        float2 zmk = zi[M - k];\n"
        "        float2 e = float2(0.5f * (zk.x + zmk.x), 0.5f * (zk.y - zmk.y));\n"
        "        float2 o = float2(0.5f * (zk.y + zmk.y), -0.5f * (zk.x - zmk.x));\n"
        "        xo[k] = (e + cmul(o, twN[k])) * sc;\n"
        "    }\n"
        "}\n"
        "kernel void fft3d_r2c_row2(\n"
        "    device const float *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    constant gpu_fft_row_params &p [[buffer(2)]], uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.count) return;\n"
        "    device const float *xi = in + ulong(p.in_off_elems) + ulong(gid) * 2u;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(gid) * 2u;\n"
        "    float a = xi[0], b = xi[1];\n"
        "    xo[0] = float2((a + b) * p.scale, 0.0f);\n"
        "    xo[1] = float2((a - b) * p.scale, 0.0f);\n"
        "}\n"
        "#else\n"
        "kernel void fft3d_c2r_pack(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *twN [[buffer(2)]], constant gpu_fft_row_params &p [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]])\n"
        "{\n"
        "    // in_stride = M + 1, out_stride = M, gid.x in [0, M), gid.y in [0, count)\n"
        "    uint M = p.out_stride;\n"
        "    uint k = gid.x, row = gid.y;\n"
        "    if (k >= M || row >= p.count) return;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(row) * (M + 1u);\n"
        "    device float2 *zo = out + ulong(p.out_off_elems) + ulong(row) * M;\n"
        "    float2 xk = xi[k], xmk = xi[M - k];\n"
        "    float2 e = float2(xk.x + xmk.x, xk.y - xmk.y);\n"
        "    float2 d = float2(xk.x - xmk.x, xk.y + xmk.y);\n"
        "    float2 o = cmul(d, twN[k]);\n"
        "    zo[k] = float2(e.x - o.y, e.y + o.x);\n"
        "}\n"
        "kernel void fft3d_c2r_row2(\n"
        "    device const float2 *in [[buffer(0)]], device float *out [[buffer(1)]],\n"
        "    constant gpu_fft_row_params &p [[buffer(2)]], uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.count) return;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(gid) * 2u;\n"
        "    device float *xo = out + ulong(p.out_off_elems) + ulong(gid) * 2u;\n"
        "    xo[0] = (xi[0].x + xi[1].x) * p.scale;\n"
        "    xo[1] = (xi[0].x - xi[1].x) * p.scale;\n"
        "}\n"
        "#endif\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Coalesced Strided Pencil FFTs (used for BOTH Y-axis and Z-axis!)\n"
        "// -------------------------------------------------------------------\n"
        "kernel void fft3d_pencil_2(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_pencil_params &p [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    (void)tw;\n"
        "    if (gid.x >= p.col_count || gid.y >= p.outer_count) return;\n"
        "    uint col = p.col_start + gid.x;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(gid.y) * p.in_outer_stride + col;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(gid.y) * p.out_outer_stride + col;\n"
        "    float2 v0 = xi[0], v1 = xi[p.in_row_stride];\n"
        "    radix2(v0, v1);\n"
        "    xo[0] = v0 * p.scale; xo[p.out_row_stride] = v1 * p.scale;\n"
        "}\n"
        "\n"
        "kernel void fft3d_pencil_4(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_pencil_params &p [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    (void)tw;\n"
        "    if (gid.x >= p.col_count || gid.y >= p.outer_count) return;\n"
        "    uint col = p.col_start + gid.x;\n"
        "    ulong rs = p.in_row_stride, os = p.out_row_stride;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(gid.y) * p.in_outer_stride + col;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(gid.y) * p.out_outer_stride + col;\n"
        "    float2 v0 = xi[0], v1 = xi[rs], v2 = xi[2u*rs], v3 = xi[3u*rs];\n"
        "    radix4(v0, v1, v2, v3);\n"
        "    float sc = p.scale;\n"
        "    xo[0]=v0*sc; xo[os]=v1*sc; xo[2u*os]=v2*sc; xo[3u*os]=v3*sc;\n"
        "}\n"
        "\n"
        "kernel void fft3d_pencil_8(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_pencil_params &p [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    (void)tw;\n"
        "    if (gid.x >= p.col_count || gid.y >= p.outer_count) return;\n"
        "    uint col = p.col_start + gid.x;\n"
        "    ulong rs = p.in_row_stride, os = p.out_row_stride;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(gid.y) * p.in_outer_stride + col;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(gid.y) * p.out_outer_stride + col;\n"
        "    float2 v0=xi[0], v1=xi[rs], v2=xi[2u*rs], v3=xi[3u*rs];\n"
        "    float2 v4=xi[4u*rs], v5=xi[5u*rs], v6=xi[6u*rs], v7=xi[7u*rs];\n"
        "    radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
        "    float sc = p.scale;\n"
        "    xo[0]=v0*sc; xo[os]=v1*sc; xo[2u*os]=v2*sc; xo[3u*os]=v3*sc;\n"
        "    xo[4u*os]=v4*sc; xo[5u*os]=v5*sc; xo[6u*os]=v6*sc; xo[7u*os]=v7*sc;\n"
        "}\n"
        "\n"
        "template<uint N1, uint B>\n"
        "static inline void run_pencil_multi(\n"
        "    device const float2 *in, device float2 *out, device const float2 *tw,\n"
        "    constant gpu_fft_pencil_params &p, uint2 tgid, ushort tid,\n"
        "    threadgroup float2 *sm)\n"
        "{\n"
        "    const uint T = N1 / 8u;\n"
        "    uint cl = uint(tid) & (B - 1u);\n"
        "    uint t = uint(tid) / B;\n"
        "    uint lc = tgid.x * B + cl;\n"
        "    uint ob = tgid.y;\n"
        "    uint base = cl * N1;\n"
        "    bool active = (ob < p.outer_count && lc < p.col_count);\n"
        "    uint col = p.col_start + lc;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(ob) * p.in_outer_stride + col;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(ob) * p.out_outer_stride + col;\n"
        "    if (active) {\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint row = t + u * T;\n"
        "            sm[base + swz16(row)] = xi[ulong(row) * p.in_row_stride];\n"
        "        }\n"
        "    } else {\n"
        "        for (uint u = 0u; u < 8u; u++) sm[base + swz16(t + u * T)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_sm_exec<N1>(sm, base, t, tw);\n"
        "    if (active) {\n"
        "        float sc = p.scale;\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint row = t + u * T;\n"
        "            xo[ulong(row) * p.out_row_stride] = sm[base + swz16(row)] * sc;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "#define DEF_FFT3D_PENCIL(N1, B)                                             \\\n"
        "kernel void fft3d_pencil_##N1(                                              \\\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\\\n"
        "    device const float2 *tw [[buffer(2)]],                                  \\\n"
        "    constant gpu_fft_pencil_params &p [[buffer(3)]],                        \\\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],                            \\\n"
        "    ushort tid [[thread_index_in_threadgroup]])                             \\\n"
        "{                                                                           \\\n"
        "    threadgroup float2 sm[(N1) * (B)];                                      \\\n"
        "    run_pencil_multi<(N1), (B)>(in, out, tw, p, tgid, tid, sm);             \\\n"
        "}\n"
        "DEF_FFT3D_PENCIL(16, 16)\n"
        "DEF_FFT3D_PENCIL(32, 16)\n"
        "\n"
        "// 1-barrier radix-8 x radix-8 16-column 64-pt Pencil FFT (128T, 8 KiB)\n"
        "kernel void fft3d_pencil_64(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_pencil_params &p [[buffer(3)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float2 sm[1024];\n"
        "    uint cl = uint(tid) & 15u, t = uint(tid) >> 4;\n"
        "    uint lc = tgid.x * 16u + cl;\n"
        "    uint ob = tgid.y;\n"
        "    uint base = cl * 64u;\n"
        "    bool active = (ob < p.outer_count && lc < p.col_count);\n"
        "    uint col = p.col_start + lc;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(ob) * p.in_outer_stride + col;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(ob) * p.out_outer_stride + col;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    if (active) {\n"
        "        ulong rs = p.in_row_stride;\n"
        "        v0=xi[ulong(t+ 0u)*rs]; v1=xi[ulong(t+ 8u)*rs];\n"
        "        v2=xi[ulong(t+16u)*rs]; v3=xi[ulong(t+24u)*rs];\n"
        "        v4=xi[ulong(t+32u)*rs]; v5=xi[ulong(t+40u)*rs];\n"
        "        v6=xi[ulong(t+48u)*rs]; v7=xi[ulong(t+56u)*rs];\n"
        "    }\n"
        "    radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
        "    uint o0 = t * 8u;\n"
        "    sm[base+swz16(o0+0u)]=v0; sm[base+swz16(o0+1u)]=v1;\n"
        "    sm[base+swz16(o0+2u)]=v2; sm[base+swz16(o0+3u)]=v3;\n"
        "    sm[base+swz16(o0+4u)]=v4; sm[base+swz16(o0+5u)]=v5;\n"
        "    sm[base+swz16(o0+6u)]=v6; sm[base+swz16(o0+7u)]=v7;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (active) {\n"
        "        float2 z0 = sm[base + swz16(t +  0u)];\n"
        "        float2 z1 = cmul(sm[base + swz16(t +  8u)], tw[(1u * t) & 63u]);\n"
        "        float2 z2 = cmul(sm[base + swz16(t + 16u)], tw[(2u * t) & 63u]);\n"
        "        float2 z3 = cmul(sm[base + swz16(t + 24u)], tw[(3u * t) & 63u]);\n"
        "        float2 z4 = cmul(sm[base + swz16(t + 32u)], tw[(4u * t) & 63u]);\n"
        "        float2 z5 = cmul(sm[base + swz16(t + 40u)], tw[(5u * t) & 63u]);\n"
        "        float2 z6 = cmul(sm[base + swz16(t + 48u)], tw[(6u * t) & 63u]);\n"
        "        float2 z7 = cmul(sm[base + swz16(t + 56u)], tw[(7u * t) & 63u]);\n"
        "        radix8(z0,z1,z2,z3,z4,z5,z6,z7);\n"
        "        float sc = p.scale;\n"
        "        ulong os = p.out_row_stride;\n"
        "        xo[ulong(t+ 0u)*os]=z0*sc; xo[ulong(t+ 8u)*os]=z1*sc;\n"
        "        xo[ulong(t+16u)*os]=z2*sc; xo[ulong(t+24u)*os]=z3*sc;\n"
        "        xo[ulong(t+32u)*os]=z4*sc; xo[ulong(t+40u)*os]=z5*sc;\n"
        "        xo[ulong(t+48u)*os]=z6*sc; xo[ulong(t+56u)*os]=z7*sc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1-barrier radix-16 x radix-8 16-column 128-pt Pencil FFT (128T, 16 KiB)\n"
        "kernel void fft3d_pencil_128(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_pencil_params &p [[buffer(3)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float2 sm[2048];\n"
        "    uint cl = uint(tid) & 15u, t = uint(tid) >> 4;\n"
        "    uint lc = tgid.x * 16u + cl;\n"
        "    uint ob = tgid.y;\n"
        "    uint base = cl * 128u;\n"
        "    bool active = (ob < p.outer_count && lc < p.col_count);\n"
        "    uint col = p.col_start + lc;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(ob) * p.in_outer_stride + col;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(ob) * p.out_outer_stride + col;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;\n"
        "    if (active) {\n"
        "        ulong rs = p.in_row_stride;\n"
        "        v0=xi[ulong(t+  0u)*rs]; v1=xi[ulong(t+  8u)*rs];\n"
        "        v2=xi[ulong(t+ 16u)*rs]; v3=xi[ulong(t+ 24u)*rs];\n"
        "        v4=xi[ulong(t+ 32u)*rs]; v5=xi[ulong(t+ 40u)*rs];\n"
        "        v6=xi[ulong(t+ 48u)*rs]; v7=xi[ulong(t+ 56u)*rs];\n"
        "        v8=xi[ulong(t+ 64u)*rs]; v9=xi[ulong(t+ 72u)*rs];\n"
        "        v10=xi[ulong(t+80u)*rs]; v11=xi[ulong(t+88u)*rs];\n"
        "        v12=xi[ulong(t+96u)*rs]; v13=xi[ulong(t+104u)*rs];\n"
        "        v14=xi[ulong(t+112u)*rs];v15=xi[ulong(t+120u)*rs];\n"
        "    }\n"
        "    radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
        "    uint o0 = t * 16u;\n"
        "    sm[base+swz16(o0+ 0u)]=v0;  sm[base+swz16(o0+ 1u)]=v1;\n"
        "    sm[base+swz16(o0+ 2u)]=v2;  sm[base+swz16(o0+ 3u)]=v3;\n"
        "    sm[base+swz16(o0+ 4u)]=v4;  sm[base+swz16(o0+ 5u)]=v5;\n"
        "    sm[base+swz16(o0+ 6u)]=v6;  sm[base+swz16(o0+ 7u)]=v7;\n"
        "    sm[base+swz16(o0+ 8u)]=v8;  sm[base+swz16(o0+ 9u)]=v9;\n"
        "    sm[base+swz16(o0+10u)]=v10; sm[base+swz16(o0+11u)]=v11;\n"
        "    sm[base+swz16(o0+12u)]=v12; sm[base+swz16(o0+13u)]=v13;\n"
        "    sm[base+swz16(o0+14u)]=v14; sm[base+swz16(o0+15u)]=v15;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (active) {\n"
        "        float sc = p.scale;\n"
        "        ulong os = p.out_row_stride;\n"
        "        uint k1a = t;\n"
        "        float2 a0 = sm[base + swz16(k1a +   0u)];\n"
        "        float2 a1 = cmul(sm[base + swz16(k1a +  16u)], tw[(1u * k1a) & 127u]);\n"
        "        float2 a2 = cmul(sm[base + swz16(k1a +  32u)], tw[(2u * k1a) & 127u]);\n"
        "        float2 a3 = cmul(sm[base + swz16(k1a +  48u)], tw[(3u * k1a) & 127u]);\n"
        "        float2 a4 = cmul(sm[base + swz16(k1a +  64u)], tw[(4u * k1a) & 127u]);\n"
        "        float2 a5 = cmul(sm[base + swz16(k1a +  80u)], tw[(5u * k1a) & 127u]);\n"
        "        float2 a6 = cmul(sm[base + swz16(k1a +  96u)], tw[(6u * k1a) & 127u]);\n"
        "        float2 a7 = cmul(sm[base + swz16(k1a + 112u)], tw[(7u * k1a) & 127u]);\n"
        "        radix8(a0,a1,a2,a3,a4,a5,a6,a7);\n"
        "        xo[ulong(k1a+  0u)*os]=a0*sc; xo[ulong(k1a+ 16u)*os]=a1*sc;\n"
        "        xo[ulong(k1a+ 32u)*os]=a2*sc; xo[ulong(k1a+ 48u)*os]=a3*sc;\n"
        "        xo[ulong(k1a+ 64u)*os]=a4*sc; xo[ulong(k1a+ 80u)*os]=a5*sc;\n"
        "        xo[ulong(k1a+ 96u)*os]=a6*sc; xo[ulong(k1a+112u)*os]=a7*sc;\n"
        "        uint k1b = t + 8u;\n"
        "        float2 b0 = sm[base + swz16(k1b +   0u)];\n"
        "        float2 b1 = cmul(sm[base + swz16(k1b +  16u)], tw[(1u * k1b) & 127u]);\n"
        "        float2 b2 = cmul(sm[base + swz16(k1b +  32u)], tw[(2u * k1b) & 127u]);\n"
        "        float2 b3 = cmul(sm[base + swz16(k1b +  48u)], tw[(3u * k1b) & 127u]);\n"
        "        float2 b4 = cmul(sm[base + swz16(k1b +  64u)], tw[(4u * k1b) & 127u]);\n"
        "        float2 b5 = cmul(sm[base + swz16(k1b +  80u)], tw[(5u * k1b) & 127u]);\n"
        "        float2 b6 = cmul(sm[base + swz16(k1b +  96u)], tw[(6u * k1b) & 127u]);\n"
        "        float2 b7 = cmul(sm[base + swz16(k1b + 112u)], tw[(7u * k1b) & 127u]);\n"
        "        radix8(b0,b1,b2,b3,b4,b5,b6,b7);\n"
        "        xo[ulong(k1b+  0u)*os]=b0*sc; xo[ulong(k1b+ 16u)*os]=b1*sc;\n"
        "        xo[ulong(k1b+ 32u)*os]=b2*sc; xo[ulong(k1b+ 48u)*os]=b3*sc;\n"
        "        xo[ulong(k1b+ 64u)*os]=b4*sc; xo[ulong(k1b+ 80u)*os]=b5*sc;\n"
        "        xo[ulong(k1b+ 96u)*os]=b6*sc; xo[ulong(k1b+112u)*os]=b7*sc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1-barrier radix-16 x radix-16 16-column 256-pt Pencil FFT (256T, 32 KiB, 128B aligned)\n"
        "kernel void fft3d_pencil_256(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_pencil_params &p [[buffer(3)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float2 sm[4096];\n"
        "    uint cl = uint(tid) & 15u, t = uint(tid) >> 4;\n"
        "    uint lc = tgid.x * 16u + cl;\n"
        "    uint ob = tgid.y;\n"
        "    uint base = cl * 256u;\n"
        "    bool active = (ob < p.outer_count && lc < p.col_count);\n"
        "    uint col = p.col_start + lc;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(ob) * p.in_outer_stride + col;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(ob) * p.out_outer_stride + col;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;\n"
        "    if (active) {\n"
        "        ulong rs = p.in_row_stride;\n"
        "        v0=xi[ulong(t+  0u)*rs]; v1=xi[ulong(t+ 16u)*rs];\n"
        "        v2=xi[ulong(t+ 32u)*rs]; v3=xi[ulong(t+ 48u)*rs];\n"
        "        v4=xi[ulong(t+ 64u)*rs]; v5=xi[ulong(t+ 80u)*rs];\n"
        "        v6=xi[ulong(t+ 96u)*rs]; v7=xi[ulong(t+112u)*rs];\n"
        "        v8=xi[ulong(t+128u)*rs]; v9=xi[ulong(t+144u)*rs];\n"
        "        v10=xi[ulong(t+160u)*rs];v11=xi[ulong(t+176u)*rs];\n"
        "        v12=xi[ulong(t+192u)*rs];v13=xi[ulong(t+208u)*rs];\n"
        "        v14=xi[ulong(t+224u)*rs];v15=xi[ulong(t+240u)*rs];\n"
        "    }\n"
        "    radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
        "    uint o0 = t * 16u;\n"
        "    sm[base+swz16(o0+ 0u)]=v0;  sm[base+swz16(o0+ 1u)]=v1;\n"
        "    sm[base+swz16(o0+ 2u)]=v2;  sm[base+swz16(o0+ 3u)]=v3;\n"
        "    sm[base+swz16(o0+ 4u)]=v4;  sm[base+swz16(o0+ 5u)]=v5;\n"
        "    sm[base+swz16(o0+ 6u)]=v6;  sm[base+swz16(o0+ 7u)]=v7;\n"
        "    sm[base+swz16(o0+ 8u)]=v8;  sm[base+swz16(o0+ 9u)]=v9;\n"
        "    sm[base+swz16(o0+10u)]=v10; sm[base+swz16(o0+11u)]=v11;\n"
        "    sm[base+swz16(o0+12u)]=v12; sm[base+swz16(o0+13u)]=v13;\n"
        "    sm[base+swz16(o0+14u)]=v14; sm[base+swz16(o0+15u)]=v15;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (active) {\n"
        "        float2 z0  = sm[base + swz16(t +   0u)];\n"
        "        float2 z1  = cmul(sm[base + swz16(t +  16u)], tw[( 1u * t) & 255u]);\n"
        "        float2 z2  = cmul(sm[base + swz16(t +  32u)], tw[( 2u * t) & 255u]);\n"
        "        float2 z3  = cmul(sm[base + swz16(t +  48u)], tw[( 3u * t) & 255u]);\n"
        "        float2 z4  = cmul(sm[base + swz16(t +  64u)], tw[( 4u * t) & 255u]);\n"
        "        float2 z5  = cmul(sm[base + swz16(t +  80u)], tw[( 5u * t) & 255u]);\n"
        "        float2 z6  = cmul(sm[base + swz16(t +  96u)], tw[( 6u * t) & 255u]);\n"
        "        float2 z7  = cmul(sm[base + swz16(t + 112u)], tw[( 7u * t) & 255u]);\n"
        "        float2 z8  = cmul(sm[base + swz16(t + 128u)], tw[( 8u * t) & 255u]);\n"
        "        float2 z9  = cmul(sm[base + swz16(t + 144u)], tw[( 9u * t) & 255u]);\n"
        "        float2 z10 = cmul(sm[base + swz16(t + 160u)], tw[(10u * t) & 255u]);\n"
        "        float2 z11 = cmul(sm[base + swz16(t + 176u)], tw[(11u * t) & 255u]);\n"
        "        float2 z12 = cmul(sm[base + swz16(t + 192u)], tw[(12u * t) & 255u]);\n"
        "        float2 z13 = cmul(sm[base + swz16(t + 208u)], tw[(13u * t) & 255u]);\n"
        "        float2 z14 = cmul(sm[base + swz16(t + 224u)], tw[(14u * t) & 255u]);\n"
        "        float2 z15 = cmul(sm[base + swz16(t + 240u)], tw[(15u * t) & 255u]);\n"
        "        radix16(z0,z1,z2,z3,z4,z5,z6,z7,z8,z9,z10,z11,z12,z13,z14,z15);\n"
        "        float sc = p.scale;\n"
        "        ulong os = p.out_row_stride;\n"
        "        xo[ulong(t+  0u)*os]=z0*sc;  xo[ulong(t+ 16u)*os]=z1*sc;\n"
        "        xo[ulong(t+ 32u)*os]=z2*sc;  xo[ulong(t+ 48u)*os]=z3*sc;\n"
        "        xo[ulong(t+ 64u)*os]=z4*sc;  xo[ulong(t+ 80u)*os]=z5*sc;\n"
        "        xo[ulong(t+ 96u)*os]=z6*sc;  xo[ulong(t+112u)*os]=z7*sc;\n"
        "        xo[ulong(t+128u)*os]=z8*sc;  xo[ulong(t+144u)*os]=z9*sc;\n"
        "        xo[ulong(t+160u)*os]=z10*sc; xo[ulong(t+176u)*os]=z11*sc;\n"
        "        xo[ulong(t+192u)*os]=z12*sc; xo[ulong(t+208u)*os]=z13*sc;\n"
        "        xo[ulong(t+224u)*os]=z14*sc; xo[ulong(t+240u)*os]=z15*sc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 3-barrier radix-8^3 4-column 512-pt Pencil FFT (256T, 16 KiB)\n"
        "kernel void fft3d_pencil_512(\n"
        "    device const float2 *in [[buffer(0)]], device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]], constant gpu_fft_pencil_params &p [[buffer(3)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float2 sm[2048];\n"
        "    uint cl = uint(tid) & 3u, t = uint(tid) >> 2;\n"
        "    uint lc = tgid.x * 4u + cl;\n"
        "    uint ob = tgid.y;\n"
        "    uint base = cl * 512u;\n"
        "    bool active = (ob < p.outer_count && lc < p.col_count);\n"
        "    uint col = p.col_start + lc;\n"
        "    device const float2 *xi = in + ulong(p.in_off_elems) + ulong(ob) * p.in_outer_stride + col;\n"
        "    device float2 *xo = out + ulong(p.out_off_elems) + ulong(ob) * p.out_outer_stride + col;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    if (active) {\n"
        "        ulong rs = p.in_row_stride;\n"
        "        v0=xi[ulong(t+  0u)*rs]; v1=xi[ulong(t+ 64u)*rs];\n"
        "        v2=xi[ulong(t+128u)*rs]; v3=xi[ulong(t+192u)*rs];\n"
        "        v4=xi[ulong(t+256u)*rs]; v5=xi[ulong(t+320u)*rs];\n"
        "        v6=xi[ulong(t+384u)*rs]; v7=xi[ulong(t+448u)*rs];\n"
        "    }\n"
        "    radix8(v0,v1,v2,v3,v4,v5,v6,v7);\n"
        "    uint o0 = t * 8u;\n"
        "    sm[base+swz16(o0+0u)]=v0; sm[base+swz16(o0+1u)]=v1;\n"
        "    sm[base+swz16(o0+2u)]=v2; sm[base+swz16(o0+3u)]=v3;\n"
        "    sm[base+swz16(o0+4u)]=v4; sm[base+swz16(o0+5u)]=v5;\n"
        "    sm[base+swz16(o0+6u)]=v6; sm[base+swz16(o0+7u)]=v7;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    stage_r8_sm<512u, 8u, 8u>(sm, base, t, tw);\n"
        "    if (active) {\n"
        "        float2 z0 = sm[base + swz16(t +   0u)];\n"
        "        float2 z1 = cmul(sm[base + swz16(t +  64u)], tw[(1u * t) & 511u]);\n"
        "        float2 z2 = cmul(sm[base + swz16(t + 128u)], tw[(2u * t) & 511u]);\n"
        "        float2 z3 = cmul(sm[base + swz16(t + 192u)], tw[(3u * t) & 511u]);\n"
        "        float2 z4 = cmul(sm[base + swz16(t + 256u)], tw[(4u * t) & 511u]);\n"
        "        float2 z5 = cmul(sm[base + swz16(t + 320u)], tw[(5u * t) & 511u]);\n"
        "        float2 z6 = cmul(sm[base + swz16(t + 384u)], tw[(6u * t) & 511u]);\n"
        "        float2 z7 = cmul(sm[base + swz16(t + 448u)], tw[(7u * t) & 511u]);\n"
        "        radix8(z0, z1, z2, z3, z4, z5, z6, z7);\n"
        "        float sc = p.scale;\n"
        "        ulong os = p.out_row_stride;\n"
        "        xo[ulong(t+  0u)*os]=z0*sc; xo[ulong(t+ 64u)*os]=z1*sc;\n"
        "        xo[ulong(t+128u)*os]=z2*sc; xo[ulong(t+192u)*os]=z3*sc;\n"
        "        xo[ulong(t+256u)*os]=z4*sc; xo[ulong(t+320u)*os]=z5*sc;\n"
        "        xo[ulong(t+384u)*os]=z6*sc; xo[ulong(t+448u)*os]=z7*sc;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithFormat:@"#define FFT_INV %d\n%s", inv ? 1 : 0,
                                      body];
}

// ---------------------------------------------------------------------------
// MSL Source 2: 2.5D Z-Streaming Stencils, Temporal-Blocked Heat & Wave FDTD,
//               Separable 3D Conv, and 3x3x3 / 5x5x5 Depthwise Conv3D
// ---------------------------------------------------------------------------

static NSString *grid3d_vol_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct gpu_stencil7_params {\n"
        "    uint dz, dy, dx, bc, z_start, z_end, z_chunk, pad0;\n"
        "    float w[7]; float pad1;\n"
        "};\n"
        "struct gpu_stencil27_params {\n"
        "    uint dz, dy, dx, bc, z_start, z_end, z_chunk, pad0;\n"
        "    float w[27]; float pad1;\n"
        "};\n"
        "struct gpu_heat_params {\n"
        "    uint dz, dy, dx, bc, z_start, z_end, z_chunk, steps_fused;\n"
        "    float alpha; uint pad0;\n"
        "};\n"
        "struct gpu_wave_params {\n"
        "    uint dz, dy, dx, bc, z_start, z_end, z_chunk, order;\n"
        "    uint pml_width, write_prev, steps_fused, pad0;\n"
        "    float c2, damping;\n"
        "};\n"
        "struct gpu_sep_params {\n"
        "    uint channels, dz, dy, dx, rx, ry, rz, bc, z_start, z_end, z_chunk, pad0;\n"
        "    float kx[15]; float pad1;\n"
        "    float ky[15]; float pad2;\n"
        "    float kz[15]; float pad3;\n"
        "};\n"
        "struct gpu_dw3d_params {\n"
        "    uint batch, channels, dz, dy, dx, ksize, bc, act;\n"
        "    uint has_bias, z_start, z_end, z_chunk;\n"
        "};\n"
        "\n"
        "static inline int bc_idx(int i, uint dim, uint bc) {\n"
        "    int d = int(dim);\n"
        "    if (i >= 0 && i < d) return i;\n"
        "    if (bc == 0u) return -1;\n"
        "    if (bc == 1u) return i < 0 ? 0 : (d - 1);\n"
        "    int r = i % d;\n"
        "    return r < 0 ? (r + d) : r;\n"
        "}\n"
        "\n"
        "static inline float load3d(device const float *in, int z, int y, int x,\n"
        "                           uint dz, uint dy, uint dx, uint bc) {\n"
        "    int zi = bc_idx(z, dz, bc);\n"
        "    int yi = bc_idx(y, dy, bc);\n"
        "    int xi = bc_idx(x, dx, bc);\n"
        "    if (zi < 0 || yi < 0 || xi < 0) return 0.0f;\n"
        "    return in[(ulong(zi) * dy + uint(yi)) * dx + uint(xi)];\n"
        "}\n"
        "\n"
        "static inline float pml_damp(int z, int y, int x, uint dz, uint dy, uint dx,\n"
        "                             float damping, uint pml) {\n"
        "    if (damping == 0.0f) return 0.0f;\n"
        "    if (pml == 0u) return damping;\n"
        "    if (z < 0 || z >= int(dz) || y < 0 || y >= int(dy) || x < 0 || x >= int(dx)) {\n"
        "        return damping;\n"
        "    }\n"
        "    uint uz = uint(z), uy = uint(y), ux = uint(x);\n"
        "    uint dbz = min(uz, dz - 1u - uz);\n"
        "    uint dby = min(uy, dy - 1u - uy);\n"
        "    uint dbx = min(ux, dx - 1u - ux);\n"
        "    uint md = min(dbz, min(dby, dbx));\n"
        "    if (md >= pml) return 0.0f;\n"
        "    float s = float(pml - md) / float(pml);\n"
        "    return damping * s * s;\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 1. 2.5D Register-Queue Z-Streaming 7-Point Stencil (32x8 = 256T)\n"
        "//    128B coalesced row loads + simd_shuffle X neighbors + 1.25 KiB SMEM\n"
        "// -------------------------------------------------------------------\n"
        "kernel void stencil7_zstream(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    constant gpu_stencil7_params &p [[buffer(2)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sm[10][32];\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    int gx = int(tgid.x * 32u + tx);\n"
        "    int gy = int(tgid.y * 8u + ty);\n"
        "    uint z0 = p.z_start + tgid.z * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    if (z0 >= z1) return;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, bc = p.bc;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    float w0 = p.w[0], w1 = p.w[1], w2 = p.w[2], w3 = p.w[3];\n"
        "    float w4 = p.w[4], w5 = p.w[5], w6 = p.w[6];\n"
        "    bool in_xy = (gx < int(dx) && gy < int(dy));\n"
        "    bool fast_x = (int(tgid.x * 32u) > 0 && int(tgid.x * 32u + 32u) < int(dx));\n"
        "    bool fast_y = (int(tgid.y * 8u) > 0 && int(tgid.y * 8u + 8u) < int(dy));\n"
        "\n"
        "    float prev = load3d(in, int(z0) - 1, gy, gx, dz, dy, dx, bc);\n"
        "    float curr = load3d(in, int(z0),     gy, gx, dz, dy, dx, bc);\n"
        "\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        int zp = int(z) + 1;\n"
        "        float next = (zp < int(dz) && in_xy)\n"
        "                         ? in[ulong(zp) * plane + ulong(gy) * dx + uint(gx)]\n"
        "                         : load3d(in, zp, gy, gx, dz, dy, dx, bc);\n"
        "\n"
        "        sm[ty + 1u][tx] = curr;\n"
        "        if (ty == 0u) {\n"
        "            sm[0][tx] = (fast_y && gx < int(dx))\n"
        "                            ? in[ulong(z) * plane + ulong(gy - 1) * dx + uint(gx)]\n"
        "                            : load3d(in, int(z), gy - 1, gx, dz, dy, dx, bc);\n"
        "        }\n"
        "        if (ty == 7u) {\n"
        "            sm[9][tx] = (fast_y && gx < int(dx))\n"
        "                            ? in[ulong(z) * plane + ulong(gy + 1) * dx + uint(gx)]\n"
        "                            : load3d(in, int(z), gy + 1, gx, dz, dy, dx, bc);\n"
        "        }\n"
        "        float xm_shuf = simd_shuffle_up(curr, 1);\n"
        "        float xp_shuf = simd_shuffle_down(curr, 1);\n"
        "        float xm = (tx == 0u)\n"
        "                       ? ((fast_x && gy < int(dy))\n"
        "                              ? in[ulong(z) * plane + ulong(gy) * dx + uint(gx - 1)]\n"
        "                              : load3d(in, int(z), gy, gx - 1, dz, dy, dx, bc))\n"
        "                       : xm_shuf;\n"
        "        float xp = (tx == 31u)\n"
        "                       ? ((fast_x && gy < int(dy))\n"
        "                              ? in[ulong(z) * plane + ulong(gy) * dx + uint(gx + 1)]\n"
        "                              : load3d(in, int(z), gy, gx + 1, dz, dy, dx, bc))\n"
        "                       : xp_shuf;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (in_xy) {\n"
        "            float ym = sm[ty][tx];\n"
        "            float yp = sm[ty + 2u][tx];\n"
        "            float acc = w0 * curr;\n"
        "            acc = fma(w1, xm, acc);\n"
        "            acc = fma(w2, xp, acc);\n"
        "            acc = fma(w3, ym, acc);\n"
        "            acc = fma(w4, yp, acc);\n"
        "            acc = fma(w5, prev, acc);\n"
        "            acc = fma(w6, next, acc);\n"
        "            out[ulong(z) * plane + ulong(gy) * dx + uint(gx)] = acc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        prev = curr;\n"
        "        curr = next;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1b. Zero-SMEM, Zero-Barrier float4 X-Vectorized 2-Row/Thread 7-Pt Stencil\n"
        "//     32x8 = 256T covering 128x16 XY tile (dx % 4 == 0, 16B aligned offsets)\n"
        "static inline float4 load_f4(device const float4 *in4, int z, int y, int x4,\n"
        "                             uint dz, uint dy, uint dx4, uint bc) {\n"
        "    if (bc == 0u) {\n"
        "        if (uint(z) >= dz || uint(y) >= dy || uint(x4) >= dx4) return float4(0.0f);\n"
        "        return in4[(ulong(z) * dy + uint(y)) * dx4 + uint(x4)];\n"
        "    }\n"
        "    int zi = bc_idx(z, dz, bc), yi = bc_idx(y, dy, bc), xi = bc_idx(x4, dx4, bc);\n"
        "    return in4[(ulong(zi) * dy + uint(yi)) * dx4 + uint(xi)];\n"
        "}\n"
        "\n"
        "kernel void stencil7_zstream_f4(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    constant gpu_stencil7_params &p [[buffer(2)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    uint dx = p.dx, dy = p.dy, dz = p.dz, bc = p.bc;\n"
        "    uint dx4 = dx >> 2;\n"
        "    uint gx4 = tgid.x * 32u + tx;\n"
        "    uint gy0 = tgid.y * 16u + ty * 2u;\n"
        "    uint gy1 = gy0 + 1u;\n"
        "    uint z0 = p.z_start + tgid.z * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    if (z0 >= z1) return;\n"
        "    device const float4 *in4 = (device const float4 *)in;\n"
        "    device float4 *out4 = (device float4 *)out;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    ulong plane4 = ulong(dy) * dx4;\n"
        "    float w0 = p.w[0], w1 = p.w[1], w2 = p.w[2], w3 = p.w[3];\n"
        "    float w4 = p.w[4], w5 = p.w[5], w6 = p.w[6];\n"
        "    bool in_x = (gx4 < dx4);\n"
        "    bool in_y0 = (gy0 < dy), in_y1 = (gy1 < dy);\n"
        "\n"
        "    float4 prev0 = load_f4(in4, int(z0) - 1, int(gy0), int(gx4), dz, dy, dx4, bc);\n"
        "    float4 prev1 = load_f4(in4, int(z0) - 1, int(gy1), int(gx4), dz, dy, dx4, bc);\n"
        "    float4 curr0 = load_f4(in4, int(z0),     int(gy0), int(gx4), dz, dy, dx4, bc);\n"
        "    float4 curr1 = load_f4(in4, int(z0),     int(gy1), int(gx4), dz, dy, dx4, bc);\n"
        "\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        uint zp = z + 1u;\n"
        "        float4 next0 = (zp < dz && in_x && in_y0)\n"
        "                           ? in4[ulong(zp) * plane4 + ulong(gy0) * dx4 + gx4]\n"
        "                           : load_f4(in4, int(zp), int(gy0), int(gx4), dz, dy, dx4, bc);\n"
        "        float4 next1 = (zp < dz && in_x && in_y1)\n"
        "                           ? in4[ulong(zp) * plane4 + ulong(gy1) * dx4 + gx4]\n"
        "                           : load_f4(in4, int(zp), int(gy1), int(gx4), dz, dy, dx4, bc);\n"
        "\n"
        "        float l0 = simd_shuffle_up(curr0.w, 1);\n"
        "        float r0 = simd_shuffle_down(curr0.x, 1);\n"
        "        float l1 = simd_shuffle_up(curr1.w, 1);\n"
        "        float r1 = simd_shuffle_down(curr1.x, 1);\n"
        "\n"
        "        if (in_x && in_y0) {\n"
        "            if (tx == 0u) {\n"
        "                if (gx4 > 0u) l0 = in[ulong(z) * plane + ulong(gy0) * dx + gx4 * 4u - 1u];\n"
        "                else if (bc == 0u) l0 = 0.0f;\n"
        "                else if (bc == 1u) l0 = curr0.x;\n"
        "                else l0 = in[ulong(z) * plane + ulong(gy0) * dx + dx - 1u];\n"
        "            }\n"
        "            if (tx == 31u || gx4 + 1u == dx4) {\n"
        "                if (gx4 + 1u < dx4) r0 = in[ulong(z) * plane + ulong(gy0) * dx + (gx4 + 1u) * 4u];\n"
        "                else if (bc == 0u) r0 = 0.0f;\n"
        "                else if (bc == 1u) r0 = curr0.w;\n"
        "                else r0 = in[ulong(z) * plane + ulong(gy0) * dx];\n"
        "            }\n"
        "            float4 ym0 = (gy0 > 0u)\n"
        "                             ? in4[ulong(z) * plane4 + ulong(gy0 - 1u) * dx4 + gx4]\n"
        "                             : load_f4(in4, int(z), -1, int(gx4), dz, dy, dx4, bc);\n"
        "            float4 yp0 = in_y1 ? curr1 : load_f4(in4, int(z), int(gy0) + 1, int(gx4), dz, dy, dx4, bc);\n"
        "            float4 xm0 = float4(l0, curr0.x, curr0.y, curr0.z);\n"
        "            float4 xp0 = float4(curr0.y, curr0.z, curr0.w, r0);\n"
        "            float4 a0 = w0 * curr0;\n"
        "            a0 = fma(w1, xm0, a0); a0 = fma(w2, xp0, a0);\n"
        "            a0 = fma(w3, ym0, a0); a0 = fma(w4, yp0, a0);\n"
        "            a0 = fma(w5, prev0, a0); a0 = fma(w6, next0, a0);\n"
        "            out4[ulong(z) * plane4 + ulong(gy0) * dx4 + gx4] = a0;\n"
        "        }\n"
        "        if (in_x && in_y1) {\n"
        "            if (tx == 0u) {\n"
        "                if (gx4 > 0u) l1 = in[ulong(z) * plane + ulong(gy1) * dx + gx4 * 4u - 1u];\n"
        "                else if (bc == 0u) l1 = 0.0f;\n"
        "                else if (bc == 1u) l1 = curr1.x;\n"
        "                else l1 = in[ulong(z) * plane + ulong(gy1) * dx + dx - 1u];\n"
        "            }\n"
        "            if (tx == 31u || gx4 + 1u == dx4) {\n"
        "                if (gx4 + 1u < dx4) r1 = in[ulong(z) * plane + ulong(gy1) * dx + (gx4 + 1u) * 4u];\n"
        "                else if (bc == 0u) r1 = 0.0f;\n"
        "                else if (bc == 1u) r1 = curr1.w;\n"
        "                else r1 = in[ulong(z) * plane + ulong(gy1) * dx];\n"
        "            }\n"
        "            float4 yp1 = (gy1 + 1u < dy)\n"
        "                             ? in4[ulong(z) * plane4 + ulong(gy1 + 1u) * dx4 + gx4]\n"
        "                             : load_f4(in4, int(z), int(gy1) + 1, int(gx4), dz, dy, dx4, bc);\n"
        "            float4 xm1 = float4(l1, curr1.x, curr1.y, curr1.z);\n"
        "            float4 xp1 = float4(curr1.y, curr1.z, curr1.w, r1);\n"
        "            float4 a1 = w0 * curr1;\n"
        "            a1 = fma(w1, xm1, a1); a1 = fma(w2, xp1, a1);\n"
        "            a1 = fma(w3, curr0, a1); a1 = fma(w4, yp1, a1);\n"
        "            a1 = fma(w5, prev1, a1); a1 = fma(w6, next1, a1);\n"
        "            out4[ulong(z) * plane4 + ulong(gy1) * dx4 + gx4] = a1;\n"
        "        }\n"
        "        prev0 = curr0; curr0 = next0;\n"
        "        prev1 = curr1; curr1 = next1;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 2. 2.5D 4-Slot 1-Barrier-Per-Plane Ring 27-Point Stencil (32x16, 256T)\n"
        "//    Zero-division coalesced loader + 2 Y-rows/thread weight reuse\n"
        "// -------------------------------------------------------------------\n"
        "static inline float load2d_bc(device const float *zp, int gy, int gx,\n"
        "                              uint dy, uint dx, uint bc) {\n"
        "    if (bc == 0u) {\n"
        "        return (uint(gy) < dy && uint(gx) < dx)\n"
        "                   ? zp[ulong(uint(gy)) * dx + uint(gx)] : 0.0f;\n"
        "    }\n"
        "    int yi = bc_idx(gy, dy, bc), xi = bc_idx(gx, dx, bc);\n"
        "    return zp[ulong(uint(yi)) * dx + uint(xi)];\n"
        "}\n"
        "\n"
        "static inline void load_halo_plane_34x18(\n"
        "    device const float *in, threadgroup float (&sm)[18][34],\n"
        "    int z, int bx, int by, uint dz, uint dy, uint dx, uint bc,\n"
        "    uint tx, uint ty, ushort tid)\n"
        "{\n"
        "    int zi = (bc == 0u) ? ((uint(z) < dz) ? z : -1) : bc_idx(z, dz, bc);\n"
        "    if (zi < 0) {\n"
        "        sm[ty + 1u][tx + 1u] = 0.0f;\n"
        "        sm[ty + 9u][tx + 1u] = 0.0f;\n"
        "        if (tid < 32u) sm[0][tid + 1u] = 0.0f;\n"
        "        else if (tid < 64u) sm[17][tid - 31u] = 0.0f;\n"
        "        else if (tid < 100u) {\n"
        "            uint h = uint(tid) - 64u;\n"
        "            sm[h >> 1][(h & 1u) ? 33u : 0u] = 0.0f;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    device const float *zp = in + ulong(uint(zi)) * plane;\n"
        "    int gx = bx + int(tx);\n"
        "    int gy0 = by + int(ty), gy1 = gy0 + 8;\n"
        "    sm[ty + 1u][tx + 1u] = (uint(gx) < dx && uint(gy0) < dy)\n"
        "                               ? zp[ulong(uint(gy0)) * dx + uint(gx)]\n"
        "                               : ((bc == 0u) ? 0.0f : load2d_bc(zp, gy0, gx, dy, dx, bc));\n"
        "    sm[ty + 9u][tx + 1u] = (uint(gx) < dx && uint(gy1) < dy)\n"
        "                               ? zp[ulong(uint(gy1)) * dx + uint(gx)]\n"
        "                               : ((bc == 0u) ? 0.0f : load2d_bc(zp, gy1, gx, dy, dx, bc));\n"
        "    if (tid < 32u) {\n"
        "        sm[0][tid + 1u] = load2d_bc(zp, by - 1, bx + int(tid), dy, dx, bc);\n"
        "    } else if (tid < 64u) {\n"
        "        sm[17][tid - 31u] = load2d_bc(zp, by + 16, bx + int(tid - 32u), dy, dx, bc);\n"
        "    } else if (tid < 100u) {\n"
        "        uint h = uint(tid) - 64u;\n"
        "        uint ly = h >> 1;\n"
        "        uint is_r = h & 1u;\n"
        "        sm[ly][is_r ? 33u : 0u] = load2d_bc(zp, by + int(ly) - 1, bx + (is_r ? 32 : -1), dy, dx, bc);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stencil27_zstream(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    constant gpu_stencil27_params &p [[buffer(2)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]],\n"
        "    ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sm[4][18][34];\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    int bx = int(tgid.x * 32u), by = int(tgid.y * 16u);\n"
        "    int gx = bx + int(tx);\n"
        "    int gy0 = by + int(ty), gy1 = gy0 + 8;\n"
        "    uint z0 = p.z_start + tgid.z * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    if (z0 >= z1) return;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, bc = p.bc;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    bool in_x = (gx < int(dx));\n"
        "    bool in_y0 = (in_x && gy0 < int(dy));\n"
        "    bool in_y1 = (in_x && gy1 < int(dy));\n"
        "\n"
        "    float w00=p.w[0],  w01=p.w[1],  w02=p.w[2],  w03=p.w[3],  w04=p.w[4],\n"
        "          w05=p.w[5],  w06=p.w[6],  w07=p.w[7],  w08=p.w[8];\n"
        "    float w09=p.w[9],  w10=p.w[10], w11=p.w[11], w12=p.w[12], w13=p.w[13],\n"
        "          w14=p.w[14], w15=p.w[15], w16=p.w[16], w17=p.w[17];\n"
        "    float w18=p.w[18], w19=p.w[19], w20=p.w[20], w21=p.w[21], w22=p.w[22],\n"
        "          w23=p.w[23], w24=p.w[24], w25=p.w[25], w26=p.w[26];\n"
        "\n"
        "    load_halo_plane_34x18(in, sm[0], int(z0) - 1, bx, by, dz, dy, dx, bc, tx, ty, tid);\n"
        "    load_halo_plane_34x18(in, sm[1], int(z0),     bx, by, dz, dy, dx, bc, tx, ty, tid);\n"
        "\n"
        "    uint nplanes = z1 - z0;\n"
        "    for (uint k = 0u; k < nplanes; k++) {\n"
        "        uint z = z0 + k;\n"
        "        uint s0 = k & 3u, s1 = (k + 1u) & 3u, s2 = (k + 2u) & 3u;\n"
        "        load_halo_plane_34x18(in, sm[s2], int(z) + 1, bx, by, dz, dy, dx, bc, tx, ty, tid);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (in_y0) {\n"
        "            float a = w00 * sm[s0][ty][tx];\n"
        "            a = fma(w01, sm[s0][ty][tx + 1u], a);      a = fma(w02, sm[s0][ty][tx + 2u], a);\n"
        "            a = fma(w03, sm[s0][ty + 1u][tx], a);      a = fma(w04, sm[s0][ty + 1u][tx + 1u], a);\n"
        "            a = fma(w05, sm[s0][ty + 1u][tx + 2u], a); a = fma(w06, sm[s0][ty + 2u][tx], a);\n"
        "            a = fma(w07, sm[s0][ty + 2u][tx + 1u], a); a = fma(w08, sm[s0][ty + 2u][tx + 2u], a);\n"
        "            a = fma(w09, sm[s1][ty][tx], a);           a = fma(w10, sm[s1][ty][tx + 1u], a);\n"
        "            a = fma(w11, sm[s1][ty][tx + 2u], a);      a = fma(w12, sm[s1][ty + 1u][tx], a);\n"
        "            a = fma(w13, sm[s1][ty + 1u][tx + 1u], a); a = fma(w14, sm[s1][ty + 1u][tx + 2u], a);\n"
        "            a = fma(w15, sm[s1][ty + 2u][tx], a);      a = fma(w16, sm[s1][ty + 2u][tx + 1u], a);\n"
        "            a = fma(w17, sm[s1][ty + 2u][tx + 2u], a);\n"
        "            a = fma(w18, sm[s2][ty][tx], a);           a = fma(w19, sm[s2][ty][tx + 1u], a);\n"
        "            a = fma(w20, sm[s2][ty][tx + 2u], a);      a = fma(w21, sm[s2][ty + 1u][tx], a);\n"
        "            a = fma(w22, sm[s2][ty + 1u][tx + 1u], a); a = fma(w23, sm[s2][ty + 1u][tx + 2u], a);\n"
        "            a = fma(w24, sm[s2][ty + 2u][tx], a);      a = fma(w25, sm[s2][ty + 2u][tx + 1u], a);\n"
        "            a = fma(w26, sm[s2][ty + 2u][tx + 2u], a);\n"
        "            out[ulong(z) * plane + ulong(gy0) * dx + uint(gx)] = a;\n"
        "        }\n"
        "        if (in_y1) {\n"
        "            uint r = ty + 8u;\n"
        "            float a = w00 * sm[s0][r][tx];\n"
        "            a = fma(w01, sm[s0][r][tx + 1u], a);      a = fma(w02, sm[s0][r][tx + 2u], a);\n"
        "            a = fma(w03, sm[s0][r + 1u][tx], a);      a = fma(w04, sm[s0][r + 1u][tx + 1u], a);\n"
        "            a = fma(w05, sm[s0][r + 1u][tx + 2u], a); a = fma(w06, sm[s0][r + 2u][tx], a);\n"
        "            a = fma(w07, sm[s0][r + 2u][tx + 1u], a); a = fma(w08, sm[s0][r + 2u][tx + 2u], a);\n"
        "            a = fma(w09, sm[s1][r][tx], a);           a = fma(w10, sm[s1][r][tx + 1u], a);\n"
        "            a = fma(w11, sm[s1][r][tx + 2u], a);      a = fma(w12, sm[s1][r + 1u][tx], a);\n"
        "            a = fma(w13, sm[s1][r + 1u][tx + 1u], a); a = fma(w14, sm[s1][r + 1u][tx + 2u], a);\n"
        "            a = fma(w15, sm[s1][r + 2u][tx], a);      a = fma(w16, sm[s1][r + 2u][tx + 1u], a);\n"
        "            a = fma(w17, sm[s1][r + 2u][tx + 2u], a);\n"
        "            a = fma(w18, sm[s2][r][tx], a);           a = fma(w19, sm[s2][r][tx + 1u], a);\n"
        "            a = fma(w20, sm[s2][r][tx + 2u], a);      a = fma(w21, sm[s2][r + 1u][tx], a);\n"
        "            a = fma(w22, sm[s2][r + 1u][tx + 1u], a); a = fma(w23, sm[s2][r + 1u][tx + 2u], a);\n"
        "            a = fma(w24, sm[s2][r + 2u][tx], a);      a = fma(w25, sm[s2][r + 2u][tx + 1u], a);\n"
        "            a = fma(w26, sm[s2][r + 2u][tx + 2u], a);\n"
        "            out[ulong(z) * plane + ulong(gy1) * dx + uint(gx)] = a;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 2b. Zero-SMEM Zero-Barrier float4 Z-Accumulator 27-Point Stencil (128x8, 256T)\n"
        "static inline float load_edge_scalar(device const float *zp, int gy, uint dy, uint dx,\n"
        "                                     uint gx4, uint bc, bool is_left, float fallback) {\n"
        "    int yi = (bc == 0u) ? ((uint(gy) < dy) ? gy : -1) : bc_idx(gy, dy, bc);\n"
        "    if (yi < 0) return 0.0f;\n"
        "    device const float *row = zp + ulong(uint(yi)) * dx;\n"
        "    if (is_left) {\n"
        "        if (gx4 > 0u) return row[gx4 * 4u - 1u];\n"
        "        if (bc == 0u) return 0.0f;\n"
        "        if (bc == 1u) return fallback;\n"
        "        return row[dx - 1u];\n"
        "    } else {\n"
        "        if ((gx4 + 1u) * 4u < dx) return row[(gx4 + 1u) * 4u];\n"
        "        if (bc == 0u) return 0.0f;\n"
        "        if (bc == 1u) return fallback;\n"
        "        return row[0];\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float4 conv3x3_plane_f4(\n"
        "    float4 mL, float4 ym, float4 mR,\n"
        "    float4 cL, float4 yc, float4 cR,\n"
        "    float4 pL, float4 yp, float4 pR,\n"
        "    float w0, float w1, float w2, float w3, float w4,\n"
        "    float w5, float w6, float w7, float w8)\n"
        "{\n"
        "    float4 a = w0 * mL;\n"
        "    a = fma(w1, ym, a); a = fma(w2, mR, a);\n"
        "    a = fma(w3, cL, a); a = fma(w4, yc, a); a = fma(w5, cR, a);\n"
        "    a = fma(w6, pL, a); a = fma(w7, yp, a); a = fma(w8, pR, a);\n"
        "    return a;\n"
        "}\n"
        "\n"
        "kernel void stencil27_zstream_f4(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    constant gpu_stencil27_params &p [[buffer(2)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, bc = p.bc;\n"
        "    uint dx4 = dx >> 2;\n"
        "    uint gx4 = tgid.x * 32u + tx;\n"
        "    uint gy = tgid.y * 8u + ty;\n"
        "    uint z0 = p.z_start + tgid.z * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    if (z0 >= z1) return;\n"
        "    device const float4 *in4 = (device const float4 *)in;\n"
        "    device float4 *out4 = (device float4 *)out;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    ulong plane4 = ulong(dy) * dx4;\n"
        "    bool in_xy = (gx4 < dx4 && gy < dy);\n"
        "    bool is_r_edge = (tx == 31u || gx4 + 1u == dx4);\n"
        "\n"
        "    float w00=p.w[0],  w01=p.w[1],  w02=p.w[2],  w03=p.w[3],  w04=p.w[4],\n"
        "          w05=p.w[5],  w06=p.w[6],  w07=p.w[7],  w08=p.w[8];\n"
        "    float w09=p.w[9],  w10=p.w[10], w11=p.w[11], w12=p.w[12], w13=p.w[13],\n"
        "          w14=p.w[14], w15=p.w[15], w16=p.w[16], w17=p.w[17];\n"
        "    float w18=p.w[18], w19=p.w[19], w20=p.w[20], w21=p.w[21], w22=p.w[22],\n"
        "          w23=p.w[23], w24=p.w[24], w25=p.w[25], w26=p.w[26];\n"
        "\n"
        "    float4 acc_m = float4(0.0f), acc_c = float4(0.0f);\n"
        "    int z_last = int(z1);\n"
        "    for (int zi_cur = int(z0) - 1; zi_cur <= z_last; zi_cur++) {\n"
        "        int zi = (bc == 0u) ? ((uint(zi_cur) < dz) ? zi_cur : -1) : bc_idx(zi_cur, dz, bc);\n"
        "        float4 ym = float4(0.0f), yc = float4(0.0f), yp = float4(0.0f);\n"
        "        if (zi >= 0 && in_xy) {\n"
        "            device const float4 *zp4 = in4 + ulong(uint(zi)) * plane4;\n"
        "            yc = zp4[ulong(gy) * dx4 + gx4];\n"
        "            ym = (gy > 0u) ? zp4[ulong(gy - 1u) * dx4 + gx4]\n"
        "                           : load_f4(in4, zi, -1, int(gx4), dz, dy, dx4, bc);\n"
        "            yp = (gy + 1u < dy) ? zp4[ulong(gy + 1u) * dx4 + gx4]\n"
        "                                : load_f4(in4, zi, int(gy) + 1, int(gx4), dz, dy, dx4, bc);\n"
        "        }\n"
        "        float ml = simd_shuffle_up(ym.w, 1), mr = simd_shuffle_down(ym.x, 1);\n"
        "        float cl = simd_shuffle_up(yc.w, 1), cr = simd_shuffle_down(yc.x, 1);\n"
        "        float pl = simd_shuffle_up(yp.w, 1), pr = simd_shuffle_down(yp.x, 1);\n"
        "        if (in_xy) {\n"
        "            if (zi >= 0) {\n"
        "                device const float *zp = in + ulong(uint(zi)) * plane;\n"
        "                if (tx == 0u) {\n"
        "                    ml = load_edge_scalar(zp, int(gy) - 1, dy, dx, gx4, bc, true, ym.x);\n"
        "                    cl = load_edge_scalar(zp, int(gy),     dy, dx, gx4, bc, true, yc.x);\n"
        "                    pl = load_edge_scalar(zp, int(gy) + 1, dy, dx, gx4, bc, true, yp.x);\n"
        "                }\n"
        "                if (is_r_edge) {\n"
        "                    mr = load_edge_scalar(zp, int(gy) - 1, dy, dx, gx4, bc, false, ym.w);\n"
        "                    cr = load_edge_scalar(zp, int(gy),     dy, dx, gx4, bc, false, yc.w);\n"
        "                    pr = load_edge_scalar(zp, int(gy) + 1, dy, dx, gx4, bc, false, yp.w);\n"
        "                }\n"
        "            } else {\n"
        "                ml = 0.0f; mr = 0.0f; cl = 0.0f; cr = 0.0f; pl = 0.0f; pr = 0.0f;\n"
        "            }\n"
        "            float4 mL = float4(ml, ym.x, ym.y, ym.z), mR = float4(ym.y, ym.z, ym.w, mr);\n"
        "            float4 cL = float4(cl, yc.x, yc.y, yc.z), cR = float4(yc.y, yc.z, yc.w, cr);\n"
        "            float4 pL = float4(pl, yp.x, yp.y, yp.z), pR = float4(yp.y, yp.z, yp.w, pr);\n"
        "            if (zi_cur >= int(z0) + 1) {\n"
        "                float4 done = acc_m + conv3x3_plane_f4(mL, ym, mR, cL, yc, cR, pL, yp, pR,\n"
        "                                                       w18,w19,w20,w21,w22,w23,w24,w25,w26);\n"
        "                out4[ulong(uint(zi_cur - 1)) * plane4 + ulong(gy) * dx4 + gx4] = done;\n"
        "            }\n"
        "            acc_m = acc_c + conv3x3_plane_f4(mL, ym, mR, cL, yc, cR, pL, yp, pR,\n"
        "                                             w09,w10,w11,w12,w13,w14,w15,w16,w17);\n"
        "            acc_c = conv3x3_plane_f4(mL, ym, mR, cL, yc, cR, pL, yp, pR,\n"
        "                                     w00,w01,w02,w03,w04,w05,w06,w07,w08);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 3. Multi-Step Temporal-Blocked 3D Heat Diffusion (TB=4 & TB=2)\n"
        "//    32x32 input tile -> 24x24 output tile (512T, 2 Y-rows/thread)\n"
        "// -------------------------------------------------------------------\n"
        "static inline float heat_stage_eval(\n"
        "    threadgroup float (&sm)[32][33], int gz, uint ly, uint lx,\n"
        "    float zm, float zc, float zp, int lx_lo, int lx_hi, int ly_lo, int ly_hi,\n"
        "    uint dz, uint bc, float w0, float alpha)\n"
        "{\n"
        "    if (bc == 0u) {\n"
        "        if (gz < 0 || gz >= int(dz) || int(lx) < lx_lo || int(lx) > lx_hi ||\n"
        "            int(ly) < ly_lo || int(ly) > ly_hi) {\n"
        "            return 0.0f;\n"
        "        }\n"
        "        float xm = (lx > 0u) ? sm[ly][lx - 1u] : 0.0f;\n"
        "        float xp = (lx < 31u) ? sm[ly][lx + 1u] : 0.0f;\n"
        "        float ym = (ly > 0u) ? sm[ly - 1u][lx] : 0.0f;\n"
        "        float yp = (ly < 31u) ? sm[ly + 1u][lx] : 0.0f;\n"
        "        float acc = w0 * zc;\n"
        "        acc = fma(alpha, xm, acc); acc = fma(alpha, xp, acc);\n"
        "        acc = fma(alpha, ym, acc); acc = fma(alpha, yp, acc);\n"
        "        acc = fma(alpha, zm, acc); acc = fma(alpha, zp, acc);\n"
        "        return acc;\n"
        "    } else if (bc == 1u) {\n"
        "        int lxm = clamp(int(lx) - 1, lx_lo, lx_hi);\n"
        "        int lxp = clamp(int(lx) + 1, lx_lo, lx_hi);\n"
        "        int lym = clamp(int(ly) - 1, ly_lo, ly_hi);\n"
        "        int lyp = clamp(int(ly) + 1, ly_lo, ly_hi);\n"
        "        int clx = clamp(int(lx), lx_lo, lx_hi);\n"
        "        int cly = clamp(int(ly), ly_lo, ly_hi);\n"
        "        float xm = sm[cly][lxm], xp = sm[cly][lxp];\n"
        "        float ym = sm[lym][clx], yp = sm[lyp][clx];\n"
        "        float zm_e = (gz <= 0) ? zc : zm;\n"
        "        float zp_e = (gz >= int(dz) - 1) ? zc : zp;\n"
        "        float acc = w0 * zc;\n"
        "        acc = fma(alpha, xm, acc); acc = fma(alpha, xp, acc);\n"
        "        acc = fma(alpha, ym, acc); acc = fma(alpha, yp, acc);\n"
        "        acc = fma(alpha, zm_e, acc); acc = fma(alpha, zp_e, acc);\n"
        "        return acc;\n"
        "    } else {\n"
        "        // PERIODIC: outer halo already wrapped modulo (dz, dy, dx)\n"
        "        float xm = (lx > 0u) ? sm[ly][lx - 1u] : 0.0f;\n"
        "        float xp = (lx < 31u) ? sm[ly][lx + 1u] : 0.0f;\n"
        "        float ym = (ly > 0u) ? sm[ly - 1u][lx] : 0.0f;\n"
        "        float yp = (ly < 31u) ? sm[ly + 1u][lx] : 0.0f;\n"
        "        float acc = w0 * zc;\n"
        "        acc = fma(alpha, xm, acc); acc = fma(alpha, xp, acc);\n"
        "        acc = fma(alpha, ym, acc); acc = fma(alpha, yp, acc);\n"
        "        acc = fma(alpha, zm, acc); acc = fma(alpha, zp, acc);\n"
        "        return acc;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void heat_tb4(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    constant gpu_heat_params &p [[buffer(2)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sm0[32][33], sm1[32][33], sm2[32][33], sm3[32][33];\n"
        "    uint lx = tid & 31u;\n"
        "    uint ly0 = (tid >> 5) * 2u;\n"
        "    int bx = int(tgid.x * 24u), by = int(tgid.y * 24u);\n"
        "    int gx = bx + int(lx) - 4;\n"
        "    int gy0 = by + int(ly0) - 4, gy1 = gy0 + 1;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, bc = p.bc;\n"
        "    uint z_st = p.z_start + tgid.z * p.z_chunk;\n"
        "    uint z_en = min(z_st + p.z_chunk, p.z_end);\n"
        "    if (z_st >= z_en) return;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    float alpha = p.alpha, w0 = 1.0f - 6.0f * alpha;\n"
        "    int lx_lo = max(0, 4 - bx), lx_hi = min(31, int(dx) - 1 - bx + 4);\n"
        "    int ly_lo = max(0, 4 - by), ly_hi = min(31, int(dy) - 1 - by + 4);\n"
        "    int z_first = int(z_st) - 3, z_last = int(z_en) + 2;\n"
        "\n"
        "    float s0m0 = load3d(in, z_first - 1, gy0, gx, dz, dy, dx, bc);\n"
        "    float s0m1 = load3d(in, z_first - 1, gy1, gx, dz, dy, dx, bc);\n"
        "    float s0c0 = load3d(in, z_first,     gy0, gx, dz, dy, dx, bc);\n"
        "    float s0c1 = load3d(in, z_first,     gy1, gx, dz, dy, dx, bc);\n"
        "    float s0p0 = load3d(in, z_first + 1, gy0, gx, dz, dy, dx, bc);\n"
        "    float s0p1 = load3d(in, z_first + 1, gy1, gx, dz, dy, dx, bc);\n"
        "    sm0[ly0][lx] = s0c0; sm0[ly0 + 1u][lx] = s0c1;\n"
        "    float s1m0 = 0.0f, s1m1 = 0.0f, s1c0 = 0.0f, s1c1 = 0.0f;\n"
        "    float s2m0 = 0.0f, s2m1 = 0.0f, s2c0 = 0.0f, s2c1 = 0.0f;\n"
        "    float s3m0 = 0.0f, s3m1 = 0.0f, s3c0 = 0.0f, s3c1 = 0.0f;\n"
        "    sm1[ly0][lx] = 0.0f; sm1[ly0 + 1u][lx] = 0.0f;\n"
        "    sm2[ly0][lx] = 0.0f; sm2[ly0 + 1u][lx] = 0.0f;\n"
        "    sm3[ly0][lx] = 0.0f; sm3[ly0 + 1u][lx] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    bool out_x = (lx >= 4u && lx < 28u && gx < int(dx));\n"
        "    bool out_y0 = (ly0 >= 4u && ly0 < 28u && gy0 < int(dy));\n"
        "    bool out_y1 = ((ly0 + 1u) >= 4u && (ly0 + 1u) < 28u && gy1 < int(dy));\n"
        "\n"
        "    for (int z = z_first; z <= z_last; z++) {\n"
        "        float p1_0 = heat_stage_eval(sm0, z,     ly0,      lx, s0m0, s0c0, s0p0, lx_lo, lx_hi, ly_lo, ly_hi, dz, bc, w0, alpha);\n"
        "        float p1_1 = heat_stage_eval(sm0, z,     ly0 + 1u, lx, s0m1, s0c1, s0p1, lx_lo, lx_hi, ly_lo, ly_hi, dz, bc, w0, alpha);\n"
        "        float p2_0 = heat_stage_eval(sm1, z - 1, ly0,      lx, s1m0, s1c0, p1_0, lx_lo, lx_hi, ly_lo, ly_hi, dz, bc, w0, alpha);\n"
        "        float p2_1 = heat_stage_eval(sm1, z - 1, ly0 + 1u, lx, s1m1, s1c1, p1_1, lx_lo, lx_hi, ly_lo, ly_hi, dz, bc, w0, alpha);\n"
        "        float p3_0 = heat_stage_eval(sm2, z - 2, ly0,      lx, s2m0, s2c0, p2_0, lx_lo, lx_hi, ly_lo, ly_hi, dz, bc, w0, alpha);\n"
        "        float p3_1 = heat_stage_eval(sm2, z - 2, ly0 + 1u, lx, s2m1, s2c1, p2_1, lx_lo, lx_hi, ly_lo, ly_hi, dz, bc, w0, alpha);\n"
        "        if (z - 3 >= int(z_st) && z - 3 < int(z_en) && out_x) {\n"
        "            uint oz = uint(z - 3);\n"
        "            if (out_y0) {\n"
        "                float p4_0 = heat_stage_eval(sm3, z - 3, ly0, lx, s3m0, s3c0, p3_0, lx_lo, lx_hi, ly_lo, ly_hi, dz, bc, w0, alpha);\n"
        "                out[ulong(oz) * plane + ulong(gy0) * dx + uint(gx)] = p4_0;\n"
        "            }\n"
        "            if (out_y1) {\n"
        "                float p4_1 = heat_stage_eval(sm3, z - 3, ly0 + 1u, lx, s3m1, s3c1, p3_1, lx_lo, lx_hi, ly_lo, ly_hi, dz, bc, w0, alpha);\n"
        "                out[ulong(oz) * plane + ulong(gy1) * dx + uint(gx)] = p4_1;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        s0m0 = s0c0; s0c0 = s0p0; s0p0 = load3d(in, z + 2, gy0, gx, dz, dy, dx, bc);\n"
        "        s0m1 = s0c1; s0c1 = s0p1; s0p1 = load3d(in, z + 2, gy1, gx, dz, dy, dx, bc);\n"
        "        sm0[ly0][lx] = s0c0; sm0[ly0 + 1u][lx] = s0c1;\n"
        "        s1m0 = s1c0; s1c0 = p1_0; sm1[ly0][lx] = p1_0;\n"
        "        s1m1 = s1c1; s1c1 = p1_1; sm1[ly0 + 1u][lx] = p1_1;\n"
        "        s2m0 = s2c0; s2c0 = p2_0; sm2[ly0][lx] = p2_0;\n"
        "        s2m1 = s2c1; s2c1 = p2_1; sm2[ly0 + 1u][lx] = p2_1;\n"
        "        s3m0 = s3c0; s3c0 = p3_0; sm3[ly0][lx] = p3_0;\n"
        "        s3m1 = s3c1; s3c1 = p3_1; sm3[ly0 + 1u][lx] = p3_1;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 4. Multi-Step 3D Acoustic Wave FDTD (TB=4 Order-2 + General TB=1)\n"
        "// -------------------------------------------------------------------\n"
        "static inline float wave_stage_eval(\n"
        "    threadgroup float (&sm)[32][33], int gz, int gy, int gx, uint ly, uint lx,\n"
        "    float zm, float zc, float zp, float uprev,\n"
        "    int lx_lo, int lx_hi, int ly_lo, int ly_hi,\n"
        "    uint dz, uint dy, uint dx, uint bc, float c2, float damping, uint pml)\n"
        "{\n"
        "    float xm, xp, ym, yp, zm_e = zm, zp_e = zp;\n"
        "    if (bc == 0u) {\n"
        "        if (gz < 0 || gz >= int(dz) || int(lx) < lx_lo || int(lx) > lx_hi ||\n"
        "            int(ly) < ly_lo || int(ly) > ly_hi) {\n"
        "            return 0.0f;\n"
        "        }\n"
        "        xm = (lx > 0u) ? sm[ly][lx - 1u] : 0.0f;\n"
        "        xp = (lx < 31u) ? sm[ly][lx + 1u] : 0.0f;\n"
        "        ym = (ly > 0u) ? sm[ly - 1u][lx] : 0.0f;\n"
        "        yp = (ly < 31u) ? sm[ly + 1u][lx] : 0.0f;\n"
        "    } else if (bc == 1u) {\n"
        "        int lxm = clamp(int(lx) - 1, lx_lo, lx_hi);\n"
        "        int lxp = clamp(int(lx) + 1, lx_lo, lx_hi);\n"
        "        int lym = clamp(int(ly) - 1, ly_lo, ly_hi);\n"
        "        int lyp = clamp(int(ly) + 1, ly_lo, ly_hi);\n"
        "        int clx = clamp(int(lx), lx_lo, lx_hi);\n"
        "        int cly = clamp(int(ly), ly_lo, ly_hi);\n"
        "        xm = sm[cly][lxm]; xp = sm[cly][lxp];\n"
        "        ym = sm[lym][clx]; yp = sm[lyp][clx];\n"
        "        zm_e = (gz <= 0) ? zc : zm;\n"
        "        zp_e = (gz >= int(dz) - 1) ? zc : zp;\n"
        "    } else {\n"
        "        xm = (lx > 0u) ? sm[ly][lx - 1u] : 0.0f;\n"
        "        xp = (lx < 31u) ? sm[ly][lx + 1u] : 0.0f;\n"
        "        ym = (ly > 0u) ? sm[ly - 1u][lx] : 0.0f;\n"
        "        yp = (ly < 31u) ? sm[ly + 1u][lx] : 0.0f;\n"
        "    }\n"
        "    float lap = fma(-6.0f, zc, (xm + xp) + (ym + yp) + (zm_e + zp_e));\n"
        "    if (damping == 0.0f) {\n"
        "        return fma(c2, lap, 2.0f * zc - uprev);\n"
        "    }\n"
        "    int gz_m = bc_idx(gz, dz, bc), gy_m = bc_idx(gy, dy, bc), gx_m = bc_idx(gx, dx, bc);\n"
        "    float g = pml_damp(gz_m, gy_m, gx_m, dz, dy, dx, damping, pml);\n"
        "    if (g == 0.0f) return fma(c2, lap, 2.0f * zc - uprev);\n"
        "    return fma(c2, lap, 2.0f * zc - (1.0f - g) * uprev) / (1.0f + g);\n"
        "}\n"
        "\n"
        "kernel void wave_tb4(\n"
        "    device const float *u_prev [[buffer(0)]],\n"
        "    device const float *u_curr [[buffer(1)]],\n"
        "    device float *out_curr [[buffer(2)]],\n"
        "    device float *out_prev [[buffer(3)]],\n"
        "    constant gpu_wave_params &p [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sm0[32][33], sm1[32][33], sm2[32][33], sm3[32][33];\n"
        "    uint lx = tid & 31u;\n"
        "    uint ly0 = (tid >> 5) * 2u;\n"
        "    int bx = int(tgid.x * 24u), by = int(tgid.y * 24u);\n"
        "    int gx = bx + int(lx) - 4;\n"
        "    int gy0 = by + int(ly0) - 4, gy1 = gy0 + 1;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, bc = p.bc;\n"
        "    uint z_st = p.z_start + tgid.z * p.z_chunk;\n"
        "    uint z_en = min(z_st + p.z_chunk, p.z_end);\n"
        "    if (z_st >= z_en) return;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    float c2 = p.c2, damp = p.damping;\n"
        "    uint pml = p.pml_width, wr_prev = p.write_prev;\n"
        "    int lx_lo = max(0, 4 - bx), lx_hi = min(31, int(dx) - 1 - bx + 4);\n"
        "    int ly_lo = max(0, 4 - by), ly_hi = min(31, int(dy) - 1 - by + 4);\n"
        "    int z_first = int(z_st) - 3, z_last = int(z_en) + 2;\n"
        "    bool fast_xy = (gx >= 0 && gx < int(dx) && gy0 >= 0 && gy1 < int(dy));\n"
        "\n"
        "    float s0m0 = load3d(u_curr, z_first - 1, gy0, gx, dz, dy, dx, bc);\n"
        "    float s0m1 = load3d(u_curr, z_first - 1, gy1, gx, dz, dy, dx, bc);\n"
        "    float s0c0 = load3d(u_curr, z_first,     gy0, gx, dz, dy, dx, bc);\n"
        "    float s0c1 = load3d(u_curr, z_first,     gy1, gx, dz, dy, dx, bc);\n"
        "    float s0p0 = load3d(u_curr, z_first + 1, gy0, gx, dz, dy, dx, bc);\n"
        "    float s0p1 = load3d(u_curr, z_first + 1, gy1, gx, dz, dy, dx, bc);\n"
        "    sm0[ly0][lx] = s0c0; sm0[ly0 + 1u][lx] = s0c1;\n"
        "    float s1m0 = 0.0f, s1m1 = 0.0f, s1c0 = 0.0f, s1c1 = 0.0f;\n"
        "    float s2m0 = 0.0f, s2m1 = 0.0f, s2c0 = 0.0f, s2c1 = 0.0f;\n"
        "    float s3m0 = 0.0f, s3m1 = 0.0f, s3c0 = 0.0f, s3c1 = 0.0f;\n"
        "    sm1[ly0][lx] = 0.0f; sm1[ly0 + 1u][lx] = 0.0f;\n"
        "    sm2[ly0][lx] = 0.0f; sm2[ly0 + 1u][lx] = 0.0f;\n"
        "    sm3[ly0][lx] = 0.0f; sm3[ly0 + 1u][lx] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    bool out_x = (lx >= 4u && lx < 28u && gx < int(dx));\n"
        "    bool out_y0 = (ly0 >= 4u && ly0 < 28u && gy0 < int(dy));\n"
        "    bool out_y1 = ((ly0 + 1u) >= 4u && (ly0 + 1u) < 28u && gy1 < int(dy));\n"
        "\n"
        "    for (int z = z_first; z <= z_last; z++) {\n"
        "        float up0, up1;\n"
        "        if (fast_xy && z >= 0 && z < int(dz)) {\n"
        "            ulong base = ulong(z) * plane + ulong(gy0) * dx + uint(gx);\n"
        "            up0 = u_prev[base];\n"
        "            up1 = u_prev[base + dx];\n"
        "        } else {\n"
        "            up0 = load3d(u_prev, z, gy0, gx, dz, dy, dx, bc);\n"
        "            up1 = load3d(u_prev, z, gy1, gx, dz, dy, dx, bc);\n"
        "        }\n"
        "        float p1_0 = wave_stage_eval(sm0, z,     gy0, gx, ly0,      lx, s0m0, s0c0, s0p0, up0,  lx_lo, lx_hi, ly_lo, ly_hi, dz, dy, dx, bc, c2, damp, pml);\n"
        "        float p1_1 = wave_stage_eval(sm0, z,     gy1, gx, ly0 + 1u, lx, s0m1, s0c1, s0p1, up1,  lx_lo, lx_hi, ly_lo, ly_hi, dz, dy, dx, bc, c2, damp, pml);\n"
        "        float p2_0 = wave_stage_eval(sm1, z - 1, gy0, gx, ly0,      lx, s1m0, s1c0, p1_0, s0m0, lx_lo, lx_hi, ly_lo, ly_hi, dz, dy, dx, bc, c2, damp, pml);\n"
        "        float p2_1 = wave_stage_eval(sm1, z - 1, gy1, gx, ly0 + 1u, lx, s1m1, s1c1, p1_1, s0m1, lx_lo, lx_hi, ly_lo, ly_hi, dz, dy, dx, bc, c2, damp, pml);\n"
        "        float p3_0 = wave_stage_eval(sm2, z - 2, gy0, gx, ly0,      lx, s2m0, s2c0, p2_0, s1m0, lx_lo, lx_hi, ly_lo, ly_hi, dz, dy, dx, bc, c2, damp, pml);\n"
        "        float p3_1 = wave_stage_eval(sm2, z - 2, gy1, gx, ly0 + 1u, lx, s2m1, s2c1, p2_1, s1m1, lx_lo, lx_hi, ly_lo, ly_hi, dz, dy, dx, bc, c2, damp, pml);\n"
        "        if (z - 3 >= int(z_st) && z - 3 < int(z_en) && out_x) {\n"
        "            uint oz = uint(z - 3);\n"
        "            if (out_y0) {\n"
        "                float p4_0 = wave_stage_eval(sm3, z - 3, gy0, gx, ly0, lx, s3m0, s3c0, p3_0, s2m0, lx_lo, lx_hi, ly_lo, ly_hi, dz, dy, dx, bc, c2, damp, pml);\n"
        "                ulong oidx = ulong(oz) * plane + ulong(gy0) * dx + uint(gx);\n"
        "                out_curr[oidx] = p4_0;\n"
        "                if (wr_prev != 0u) out_prev[oidx] = s3c0;\n"
        "            }\n"
        "            if (out_y1) {\n"
        "                float p4_1 = wave_stage_eval(sm3, z - 3, gy1, gx, ly0 + 1u, lx, s3m1, s3c1, p3_1, s2m1, lx_lo, lx_hi, ly_lo, ly_hi, dz, dy, dx, bc, c2, damp, pml);\n"
        "                ulong oidx = ulong(oz) * plane + ulong(gy1) * dx + uint(gx);\n"
        "                out_curr[oidx] = p4_1;\n"
        "                if (wr_prev != 0u) out_prev[oidx] = s3c1;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        int zn = z + 2;\n"
        "        float n0, n1;\n"
        "        if (fast_xy && zn >= 0 && zn < int(dz)) {\n"
        "            ulong base = ulong(zn) * plane + ulong(gy0) * dx + uint(gx);\n"
        "            n0 = u_curr[base];\n"
        "            n1 = u_curr[base + dx];\n"
        "        } else {\n"
        "            n0 = load3d(u_curr, zn, gy0, gx, dz, dy, dx, bc);\n"
        "            n1 = load3d(u_curr, zn, gy1, gx, dz, dy, dx, bc);\n"
        "        }\n"
        "        s0m0 = s0c0; s0c0 = s0p0; s0p0 = n0;\n"
        "        s0m1 = s0c1; s0c1 = s0p1; s0p1 = n1;\n"
        "        sm0[ly0][lx] = s0c0; sm0[ly0 + 1u][lx] = s0c1;\n"
        "        s1m0 = s1c0; s1c0 = p1_0; sm1[ly0][lx] = p1_0;\n"
        "        s1m1 = s1c1; s1c1 = p1_1; sm1[ly0 + 1u][lx] = p1_1;\n"
        "        s2m0 = s2c0; s2c0 = p2_0; sm2[ly0][lx] = p2_0;\n"
        "        s2m1 = s2c1; s2c1 = p2_1; sm2[ly0 + 1u][lx] = p2_1;\n"
        "        s3m0 = s3c0; s3c0 = p3_0; sm3[ly0][lx] = p3_0;\n"
        "        s3m1 = s3c1; s3c1 = p3_1; sm3[ly0 + 1u][lx] = p3_1;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1-step 2.5D Z-Streaming Wave Kernel supporting Orders 2, 4, 8 (32x8 = 256T)\n"
        "kernel void wave_step1(\n"
        "    device const float *u_prev [[buffer(0)]],\n"
        "    device const float *u_curr [[buffer(1)]],\n"
        "    device float *out_curr [[buffer(2)]],\n"
        "    device float *out_prev [[buffer(3)]],\n"
        "    constant gpu_wave_params &p [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]],\n"
        "    ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sm[16][41];\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    int bx = int(tgid.x * 32u), by = int(tgid.y * 8u);\n"
        "    int gx = bx + int(tx), gy = by + int(ty);\n"
        "    uint z0 = p.z_start + tgid.z * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    if (z0 >= z1) return;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, bc = p.bc;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    bool in_xy = (gx < int(dx) && gy < int(dy));\n"
        "\n"
        "    uint rad = 1u;\n"
        "    float fd0 = -6.0f;\n"
        "    float fd[4] = {1.0f, 0.0f, 0.0f, 0.0f};\n"
        "    if (p.order == 4u) {\n"
        "        rad = 2u; fd0 = -7.5f;\n"
        "        fd[0] = float(4.0 / 3.0); fd[1] = float(-1.0 / 12.0);\n"
        "    } else if (p.order == 8u) {\n"
        "        rad = 4u; fd0 = float(-205.0 / 24.0);\n"
        "        fd[0] = float(8.0 / 5.0); fd[1] = float(-1.0 / 5.0);\n"
        "        fd[2] = float(8.0 / 315.0); fd[3] = float(-1.0 / 560.0);\n"
        "    }\n"
        "    uint sm_w = 32u + 2u * rad;\n"
        "    uint sm_h = 8u + 2u * rad;\n"
        "    uint sm_tot = sm_w * sm_h;\n"
        "    uint qlen = 2u * rad + 1u;\n"
        "    float zq[9];\n"
        "    for (uint q = 0u; q < qlen - 1u; q++) {\n"
        "        zq[q] = load3d(u_curr, int(z0) - int(rad) + int(q), gy, gx, dz, dy, dx, bc);\n"
        "    }\n"
        "\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        zq[qlen - 1u] = load3d(u_curr, int(z) + int(rad), gy, gx, dz, dy, dx, bc);\n"
        "        for (uint idx = tid; idx < sm_tot; idx += 256u) {\n"
        "            uint ly = idx / sm_w;\n"
        "            uint lx = idx - ly * sm_w;\n"
        "            sm[ly][lx] = load3d(u_curr, int(z), by + int(ly) - int(rad),\n"
        "                                bx + int(lx) - int(rad), dz, dy, dx, bc);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (in_xy) {\n"
        "            float uc = zq[rad];\n"
        "            float lap = fd0 * uc;\n"
        "            for (uint m = 0u; m < rad; m++) {\n"
        "                uint off = m + 1u;\n"
        "                float sum = sm[ty + rad][tx + rad - off] + sm[ty + rad][tx + rad + off]\n"
        "                          + sm[ty + rad - off][tx + rad] + sm[ty + rad + off][tx + rad]\n"
        "                          + zq[rad - off] + zq[rad + off];\n"
        "                lap = fma(fd[m], sum, lap);\n"
        "            }\n"
        "            ulong oidx = ulong(z) * plane + ulong(gy) * dx + uint(gx);\n"
        "            float up = u_prev[oidx];\n"
        "            float g = pml_damp(int(z), gy, gx, dz, dy, dx, p.damping, p.pml_width);\n"
        "            float un = (g == 0.0f)\n"
        "                           ? fma(p.c2, lap, 2.0f * uc - up)\n"
        "                           : fma(p.c2, lap, 2.0f * uc - (1.0f - g) * up) / (1.0f + g);\n"
        "            out_curr[oidx] = un;\n"
        "            if (p.write_prev != 0u) out_prev[oidx] = uc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint q = 0u; q < qlen - 1u; q++) zq[q] = zq[q + 1u];\n"
        "    }\n"
        "}\n"
        "\n"
        "// 4b. Specialized Order-2 BC_ZERO Undamped Wave FDTD: TB=4 (16 KiB exact, simd_shuffle X)\n"
        "kernel void wave_tb4_zero(\n"
        "    device const float *u_prev [[buffer(0)]],\n"
        "    device const float *u_curr [[buffer(1)]],\n"
        "    device float *out_curr [[buffer(2)]],\n"
        "    device float *out_prev [[buffer(3)]],\n"
        "    constant gpu_wave_params &p [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sm0[32][32], sm1[32][32], sm2[32][32], sm3[32][32];\n"
        "    uint lx = tid & 31u;\n"
        "    uint ly0 = (tid >> 5) * 2u;\n"
        "    uint ly1 = ly0 + 1u;\n"
        "    int bx = int(tgid.x * 24u), by = int(tgid.y * 24u);\n"
        "    int gx = bx + int(lx) - 4;\n"
        "    int gy0 = by + int(ly0) - 4, gy1 = gy0 + 1;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx;\n"
        "    uint z_st = p.z_start + tgid.z * p.z_chunk;\n"
        "    uint z_en = min(z_st + p.z_chunk, p.z_end);\n"
        "    if (z_st >= z_en) return;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    float c2 = p.c2, w0 = 2.0f - 6.0f * c2;\n"
        "    uint wr_prev = p.write_prev;\n"
        "    bool in_x = (uint(gx) < dx);\n"
        "    bool dom0 = (in_x && uint(gy0) < dy);\n"
        "    bool dom1 = (in_x && uint(gy1) < dy);\n"
        "    ulong xy0 = dom0 ? (ulong(uint(gy0)) * dx + uint(gx)) : 0ul;\n"
        "    ulong xy1 = dom1 ? (ulong(uint(gy1)) * dx + uint(gx)) : 0ul;\n"
        "    int z_first = int(z_st) - 3, z_last = int(z_en) + 2;\n"
        "\n"
        "    float s0m0 = (dom0 && uint(z_first - 1) < dz) ? u_curr[ulong(uint(z_first - 1)) * plane + xy0] : 0.0f;\n"
        "    float s0m1 = (dom1 && uint(z_first - 1) < dz) ? u_curr[ulong(uint(z_first - 1)) * plane + xy1] : 0.0f;\n"
        "    float s0c0 = (dom0 && uint(z_first)     < dz) ? u_curr[ulong(uint(z_first))     * plane + xy0] : 0.0f;\n"
        "    float s0c1 = (dom1 && uint(z_first)     < dz) ? u_curr[ulong(uint(z_first))     * plane + xy1] : 0.0f;\n"
        "    float s0p0 = (dom0 && uint(z_first + 1) < dz) ? u_curr[ulong(uint(z_first + 1)) * plane + xy0] : 0.0f;\n"
        "    float s0p1 = (dom1 && uint(z_first + 1) < dz) ? u_curr[ulong(uint(z_first + 1)) * plane + xy1] : 0.0f;\n"
        "    sm0[ly0][lx] = s0c0; sm0[ly1][lx] = s0c1;\n"
        "    float s1m0 = 0.0f, s1m1 = 0.0f, s1c0 = 0.0f, s1c1 = 0.0f;\n"
        "    float s2m0 = 0.0f, s2m1 = 0.0f, s2c0 = 0.0f, s2c1 = 0.0f;\n"
        "    float s3m0 = 0.0f, s3m1 = 0.0f, s3c0 = 0.0f, s3c1 = 0.0f;\n"
        "    sm1[ly0][lx] = 0.0f; sm1[ly1][lx] = 0.0f;\n"
        "    sm2[ly0][lx] = 0.0f; sm2[ly1][lx] = 0.0f;\n"
        "    sm3[ly0][lx] = 0.0f; sm3[ly1][lx] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    bool out_x = (lx >= 4u && lx < 28u && in_x);\n"
        "    bool out_y0 = (out_x && ly0 >= 4u && ly0 < 28u && dom0);\n"
        "    bool out_y1 = (out_x && ly1 >= 4u && ly1 < 28u && dom1);\n"
        "    bool has_xm = (lx > 0u), has_xp = (lx < 31u);\n"
        "    bool has_ym0 = (ly0 > 0u), has_yp1 = (ly1 < 31u);\n"
        "\n"
        "    for (int z = z_first; z <= z_last; z++) {\n"
        "        // Stage 1: s0 -> p1\n"
        "        float up0 = (dom0 && uint(z) < dz) ? u_prev[ulong(uint(z)) * plane + xy0] : 0.0f;\n"
        "        float up1 = (dom1 && uint(z) < dz) ? u_prev[ulong(uint(z)) * plane + xy1] : 0.0f;\n"
        "        float s0_0u = simd_shuffle_up(s0c0, 1), s0_0d = simd_shuffle_down(s0c0, 1);\n"
        "        float s0_1u = simd_shuffle_up(s0c1, 1), s0_1d = simd_shuffle_down(s0c1, 1);\n"
        "        float x0m = has_xm ? s0_0u : 0.0f, x0p = has_xp ? s0_0d : 0.0f;\n"
        "        float x1m = has_xm ? s0_1u : 0.0f, x1p = has_xp ? s0_1d : 0.0f;\n"
        "        float p1_0 = (dom0 && uint(z) < dz)\n"
        "                         ? fma(c2, (x0m + x0p) + ((has_ym0 ? sm0[ly0 - 1u][lx] : 0.0f) + s0c1) + (s0m0 + s0p0), fma(w0, s0c0, -up0))\n"
        "                         : 0.0f;\n"
        "        float p1_1 = (dom1 && uint(z) < dz)\n"
        "                         ? fma(c2, (x1m + x1p) + (s0c0 + (has_yp1 ? sm0[ly1 + 1u][lx] : 0.0f)) + (s0m1 + s0p1), fma(w0, s0c1, -up1))\n"
        "                         : 0.0f;\n"
        "        // Stage 2: s1 -> p2\n"
        "        float s1_0u = simd_shuffle_up(s1c0, 1), s1_0d = simd_shuffle_down(s1c0, 1);\n"
        "        float s1_1u = simd_shuffle_up(s1c1, 1), s1_1d = simd_shuffle_down(s1c1, 1);\n"
        "        float y1m = has_xm ? s1_0u : 0.0f, y1p = has_xp ? s1_0d : 0.0f;\n"
        "        float y2m = has_xm ? s1_1u : 0.0f, y2p = has_xp ? s1_1d : 0.0f;\n"
        "        float p2_0 = (dom0 && uint(z - 1) < dz)\n"
        "                         ? fma(c2, (y1m + y1p) + ((has_ym0 ? sm1[ly0 - 1u][lx] : 0.0f) + s1c1) + (s1m0 + p1_0), fma(w0, s1c0, -s0m0))\n"
        "                         : 0.0f;\n"
        "        float p2_1 = (dom1 && uint(z - 1) < dz)\n"
        "                         ? fma(c2, (y2m + y2p) + (s1c0 + (has_yp1 ? sm1[ly1 + 1u][lx] : 0.0f)) + (s1m1 + p1_1), fma(w0, s1c1, -s0m1))\n"
        "                         : 0.0f;\n"
        "        // Stage 3: s2 -> p3\n"
        "        float s2_0u = simd_shuffle_up(s2c0, 1), s2_0d = simd_shuffle_down(s2c0, 1);\n"
        "        float s2_1u = simd_shuffle_up(s2c1, 1), s2_1d = simd_shuffle_down(s2c1, 1);\n"
        "        float z1m = has_xm ? s2_0u : 0.0f, z1p = has_xp ? s2_0d : 0.0f;\n"
        "        float z2m = has_xm ? s2_1u : 0.0f, z2p = has_xp ? s2_1d : 0.0f;\n"
        "        float p3_0 = (dom0 && uint(z - 2) < dz)\n"
        "                         ? fma(c2, (z1m + z1p) + ((has_ym0 ? sm2[ly0 - 1u][lx] : 0.0f) + s2c1) + (s2m0 + p2_0), fma(w0, s2c0, -s1m0))\n"
        "                         : 0.0f;\n"
        "        float p3_1 = (dom1 && uint(z - 2) < dz)\n"
        "                         ? fma(c2, (z2m + z2p) + (s2c0 + (has_yp1 ? sm2[ly1 + 1u][lx] : 0.0f)) + (s2m1 + p2_1), fma(w0, s2c1, -s1m1))\n"
        "                         : 0.0f;\n"
        "        // Stage 4: s3 -> out\n"
        "        float s3_0u = simd_shuffle_up(s3c0, 1), s3_0d = simd_shuffle_down(s3c0, 1);\n"
        "        float s3_1u = simd_shuffle_up(s3c1, 1), s3_1d = simd_shuffle_down(s3c1, 1);\n"
        "        float q1m = has_xm ? s3_0u : 0.0f, q1p = has_xp ? s3_0d : 0.0f;\n"
        "        float q2m = has_xm ? s3_1u : 0.0f, q2p = has_xp ? s3_1d : 0.0f;\n"
        "        int oz = z - 3;\n"
        "        if (oz >= int(z_st) && oz < int(z_en)) {\n"
        "            ulong zb = ulong(uint(oz)) * plane;\n"
        "            if (out_y0) {\n"
        "                float p4_0 = fma(c2, (q1m + q1p) + (sm3[ly0 - 1u][lx] + s3c1) + (s3m0 + p3_0), fma(w0, s3c0, -s2m0));\n"
        "                out_curr[zb + xy0] = p4_0;\n"
        "                if (wr_prev != 0u) out_prev[zb + xy0] = s3c0;\n"
        "            }\n"
        "            if (out_y1) {\n"
        "                float p4_1 = fma(c2, (q2m + q2p) + (s3c0 + sm3[ly1 + 1u][lx]) + (s3m1 + p3_1), fma(w0, s3c1, -s2m1));\n"
        "                out_curr[zb + xy1] = p4_1;\n"
        "                if (wr_prev != 0u) out_prev[zb + xy1] = s3c1;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        int zn = z + 2;\n"
        "        float n0 = (dom0 && uint(zn) < dz) ? u_curr[ulong(uint(zn)) * plane + xy0] : 0.0f;\n"
        "        float n1 = (dom1 && uint(zn) < dz) ? u_curr[ulong(uint(zn)) * plane + xy1] : 0.0f;\n"
        "        s0m0 = s0c0; s0c0 = s0p0; s0p0 = n0;\n"
        "        s0m1 = s0c1; s0c1 = s0p1; s0p1 = n1;\n"
        "        sm0[ly0][lx] = s0c0; sm0[ly1][lx] = s0c1;\n"
        "        s1m0 = s1c0; s1c0 = p1_0; sm1[ly0][lx] = p1_0;\n"
        "        s1m1 = s1c1; s1c1 = p1_1; sm1[ly1][lx] = p1_1;\n"
        "        s2m0 = s2c0; s2c0 = p2_0; sm2[ly0][lx] = p2_0;\n"
        "        s2m1 = s2c1; s2c1 = p2_1; sm2[ly1][lx] = p2_1;\n"
        "        s3m0 = s3c0; s3c0 = p3_0; sm3[ly0][lx] = p3_0;\n"
        "        s3m1 = s3c1; s3c1 = p3_1; sm3[ly1][lx] = p3_1;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 4c. Zero-SMEM Zero-Barrier float4 1-Step Order-2 BC_ZERO Undamped Wave\n"
        "kernel void wave_step1_o2_f4(\n"
        "    device const float *u_prev [[buffer(0)]],\n"
        "    device const float *u_curr [[buffer(1)]],\n"
        "    device float *out_curr [[buffer(2)]],\n"
        "    device float *out_prev [[buffer(3)]],\n"
        "    constant gpu_wave_params &p [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    uint dx = p.dx, dy = p.dy, dz = p.dz;\n"
        "    uint dx4 = dx >> 2;\n"
        "    uint gx4 = tgid.x * 32u + tx;\n"
        "    uint gy0 = tgid.y * 16u + ty * 2u;\n"
        "    uint gy1 = gy0 + 1u;\n"
        "    uint z0 = p.z_start + tgid.z * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    if (z0 >= z1) return;\n"
        "    device const float4 *up4 = (device const float4 *)u_prev;\n"
        "    device const float4 *uc4 = (device const float4 *)u_curr;\n"
        "    device float4 *oc4 = (device float4 *)out_curr;\n"
        "    device float4 *op4 = (device float4 *)out_prev;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    ulong plane4 = ulong(dy) * dx4;\n"
        "    float c2 = p.c2, w0 = 2.0f - 6.0f * c2;\n"
        "    uint wr_prev = p.write_prev;\n"
        "    bool in_x = (gx4 < dx4);\n"
        "    bool in_y0 = (in_x && gy0 < dy), in_y1 = (in_x && gy1 < dy);\n"
        "\n"
        "    float4 prev0 = (in_y0 && z0 > 0u) ? uc4[ulong(z0 - 1u) * plane4 + ulong(gy0) * dx4 + gx4] : float4(0.0f);\n"
        "    float4 prev1 = (in_y1 && z0 > 0u) ? uc4[ulong(z0 - 1u) * plane4 + ulong(gy1) * dx4 + gx4] : float4(0.0f);\n"
        "    float4 curr0 = in_y0 ? uc4[ulong(z0) * plane4 + ulong(gy0) * dx4 + gx4] : float4(0.0f);\n"
        "    float4 curr1 = in_y1 ? uc4[ulong(z0) * plane4 + ulong(gy1) * dx4 + gx4] : float4(0.0f);\n"
        "\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        uint zp = z + 1u;\n"
        "        float4 next0 = (in_y0 && zp < dz) ? uc4[ulong(zp) * plane4 + ulong(gy0) * dx4 + gx4] : float4(0.0f);\n"
        "        float4 next1 = (in_y1 && zp < dz) ? uc4[ulong(zp) * plane4 + ulong(gy1) * dx4 + gx4] : float4(0.0f);\n"
        "        float l0 = simd_shuffle_up(curr0.w, 1);\n"
        "        float r0 = simd_shuffle_down(curr0.x, 1);\n"
        "        float l1 = simd_shuffle_up(curr1.w, 1);\n"
        "        float r1 = simd_shuffle_down(curr1.x, 1);\n"
        "        if (in_y0) {\n"
        "            if (tx == 0u) l0 = (gx4 > 0u) ? u_curr[ulong(z) * plane + ulong(gy0) * dx + gx4 * 4u - 1u] : 0.0f;\n"
        "            if (tx == 31u || gx4 + 1u == dx4) r0 = (gx4 + 1u < dx4) ? u_curr[ulong(z) * plane + ulong(gy0) * dx + (gx4 + 1u) * 4u] : 0.0f;\n"
        "            float4 ym0 = (gy0 > 0u) ? uc4[ulong(z) * plane4 + ulong(gy0 - 1u) * dx4 + gx4] : float4(0.0f);\n"
        "            float4 xm0 = float4(l0, curr0.x, curr0.y, curr0.z);\n"
        "            float4 xp0 = float4(curr0.y, curr0.z, curr0.w, r0);\n"
        "            ulong oidx = ulong(z) * plane4 + ulong(gy0) * dx4 + gx4;\n"
        "            float4 a0 = fma(c2, (xm0 + xp0) + (ym0 + curr1) + (prev0 + next0), fma(w0, curr0, -up4[oidx]));\n"
        "            oc4[oidx] = a0;\n"
        "            if (wr_prev != 0u) op4[oidx] = curr0;\n"
        "        }\n"
        "        if (in_y1) {\n"
        "            if (tx == 0u) l1 = (gx4 > 0u) ? u_curr[ulong(z) * plane + ulong(gy1) * dx + gx4 * 4u - 1u] : 0.0f;\n"
        "            if (tx == 31u || gx4 + 1u == dx4) r1 = (gx4 + 1u < dx4) ? u_curr[ulong(z) * plane + ulong(gy1) * dx + (gx4 + 1u) * 4u] : 0.0f;\n"
        "            float4 yp1 = (gy1 + 1u < dy) ? uc4[ulong(z) * plane4 + ulong(gy1 + 1u) * dx4 + gx4] : float4(0.0f);\n"
        "            float4 xm1 = float4(l1, curr1.x, curr1.y, curr1.z);\n"
        "            float4 xp1 = float4(curr1.y, curr1.z, curr1.w, r1);\n"
        "            ulong oidx = ulong(z) * plane4 + ulong(gy1) * dx4 + gx4;\n"
        "            float4 a1 = fma(c2, (xm1 + xp1) + (curr0 + yp1) + (prev1 + next1), fma(w0, curr1, -up4[oidx]));\n"
        "            oc4[oidx] = a1;\n"
        "            if (wr_prev != 0u) op4[oidx] = curr1;\n"
        "        }\n"
        "        prev0 = curr0; curr0 = next0;\n"
        "        prev1 = curr1; curr1 = next1;\n"
        "    }\n"
        "}\n"
        "kernel void wave_step1_o2_f4p(\n"
        "    device const float *u_prev [[buffer(0)]],\n"
        "    device const float *u_curr [[buffer(1)]],\n"
        "    device float *out_curr [[buffer(2)]],\n"
        "    device float *out_prev [[buffer(3)]],\n"
        "    constant gpu_wave_params &p [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    uint dx = p.dx, dy = p.dy, dz = p.dz;\n"
        "    // Padded twin of wave_step1_o2_f4: dx was rounded up to a multiple of 4\n"
        "    // so this kernel could run, and pad0 carries the caller's real dx. The\n"
        "    // columns past it are held at zero every step, because the last real\n"
        "    // column takes its right neighbour from them and BC_ZERO needs a zero\n"
        "    // there. Keeping this in its own kernel leaves the aligned path exactly\n"
        "    // as it was.\n"
        "    uint dxr = (p.pad0 != 0u) ? p.pad0 : dx;\n"
        "    uint dx4 = dx >> 2;\n"
        "    uint gx4 = tgid.x * 32u + tx;\n"
        "    uint gy0 = tgid.y * 16u + ty * 2u;\n"
        "    uint gy1 = gy0 + 1u;\n"
        "    uint z0 = p.z_start + tgid.z * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    if (z0 >= z1) return;\n"
        "    device const float4 *up4 = (device const float4 *)u_prev;\n"
        "    device const float4 *uc4 = (device const float4 *)u_curr;\n"
        "    device float4 *oc4 = (device float4 *)out_curr;\n"
        "    device float4 *op4 = (device float4 *)out_prev;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    ulong plane4 = ulong(dy) * dx4;\n"
        "    float c2 = p.c2, w0 = 2.0f - 6.0f * c2;\n"
        "    uint wr_prev = p.write_prev;\n"
        "    bool in_x = (gx4 < dx4);\n"
        "    bool in_y0 = (in_x && gy0 < dy), in_y1 = (in_x && gy1 < dy);\n"
        "\n"
        "    float4 prev0 = (in_y0 && z0 > 0u) ? uc4[ulong(z0 - 1u) * plane4 + ulong(gy0) * dx4 + gx4] : float4(0.0f);\n"
        "    float4 prev1 = (in_y1 && z0 > 0u) ? uc4[ulong(z0 - 1u) * plane4 + ulong(gy1) * dx4 + gx4] : float4(0.0f);\n"
        "    float4 curr0 = in_y0 ? uc4[ulong(z0) * plane4 + ulong(gy0) * dx4 + gx4] : float4(0.0f);\n"
        "    float4 curr1 = in_y1 ? uc4[ulong(z0) * plane4 + ulong(gy1) * dx4 + gx4] : float4(0.0f);\n"
        "\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        uint zp = z + 1u;\n"
        "        float4 next0 = (in_y0 && zp < dz) ? uc4[ulong(zp) * plane4 + ulong(gy0) * dx4 + gx4] : float4(0.0f);\n"
        "        float4 next1 = (in_y1 && zp < dz) ? uc4[ulong(zp) * plane4 + ulong(gy1) * dx4 + gx4] : float4(0.0f);\n"
        "        float l0 = simd_shuffle_up(curr0.w, 1);\n"
        "        float r0 = simd_shuffle_down(curr0.x, 1);\n"
        "        float l1 = simd_shuffle_up(curr1.w, 1);\n"
        "        float r1 = simd_shuffle_down(curr1.x, 1);\n"
        "        if (in_y0) {\n"
        "            if (tx == 0u) l0 = (gx4 > 0u) ? u_curr[ulong(z) * plane + ulong(gy0) * dx + gx4 * 4u - 1u] : 0.0f;\n"
        "            if (tx == 31u || gx4 + 1u == dx4) r0 = (gx4 + 1u < dx4) ? u_curr[ulong(z) * plane + ulong(gy0) * dx + (gx4 + 1u) * 4u] : 0.0f;\n"
        "            float4 ym0 = (gy0 > 0u) ? uc4[ulong(z) * plane4 + ulong(gy0 - 1u) * dx4 + gx4] : float4(0.0f);\n"
        "            float4 xm0 = float4(l0, curr0.x, curr0.y, curr0.z);\n"
        "            float4 xp0 = float4(curr0.y, curr0.z, curr0.w, r0);\n"
        "            ulong oidx = ulong(z) * plane4 + ulong(gy0) * dx4 + gx4;\n"
        "            float4 a0 = fma(c2, (xm0 + xp0) + (ym0 + curr1) + (prev0 + next0), fma(w0, curr0, -up4[oidx]));\n"
        "            if (dxr < dx) {\n"
        "                const uint b0 = gx4 * 4u;\n"
        "                if (b0 >= dxr) a0.x = 0.0f;\n"
        "                if (b0 + 1u >= dxr) a0.y = 0.0f;\n"
        "                if (b0 + 2u >= dxr) a0.z = 0.0f;\n"
        "                if (b0 + 3u >= dxr) a0.w = 0.0f;\n"
        "            }\n"

        "            oc4[oidx] = a0;\n"
        "            if (wr_prev != 0u) op4[oidx] = curr0;\n"
        "        }\n"
        "        if (in_y1) {\n"
        "            if (tx == 0u) l1 = (gx4 > 0u) ? u_curr[ulong(z) * plane + ulong(gy1) * dx + gx4 * 4u - 1u] : 0.0f;\n"
        "            if (tx == 31u || gx4 + 1u == dx4) r1 = (gx4 + 1u < dx4) ? u_curr[ulong(z) * plane + ulong(gy1) * dx + (gx4 + 1u) * 4u] : 0.0f;\n"
        "            float4 yp1 = (gy1 + 1u < dy) ? uc4[ulong(z) * plane4 + ulong(gy1 + 1u) * dx4 + gx4] : float4(0.0f);\n"
        "            float4 xm1 = float4(l1, curr1.x, curr1.y, curr1.z);\n"
        "            float4 xp1 = float4(curr1.y, curr1.z, curr1.w, r1);\n"
        "            ulong oidx = ulong(z) * plane4 + ulong(gy1) * dx4 + gx4;\n"
        "            float4 a1 = fma(c2, (xm1 + xp1) + (curr0 + yp1) + (prev1 + next1), fma(w0, curr1, -up4[oidx]));\n"
        "            if (dxr < dx) {\n"
        "                const uint b1 = gx4 * 4u;\n"
        "                if (b1 >= dxr) a1.x = 0.0f;\n"
        "                if (b1 + 1u >= dxr) a1.y = 0.0f;\n"
        "                if (b1 + 2u >= dxr) a1.z = 0.0f;\n"
        "                if (b1 + 3u >= dxr) a1.w = 0.0f;\n"
        "            }\n"

        "            oc4[oidx] = a1;\n"
        "            if (wr_prev != 0u) op4[oidx] = curr1;\n"
        "        }\n"
        "        prev0 = curr0; curr0 = next0;\n"
        "        prev1 = curr1; curr1 = next1;\n"
        "    }\n"
        "}\n"
        "\n"
        "\n"
        "// Row-strided copies between the caller's [dz][dy][dx] grid and the\n"
        "// [dz][dy][dxp] grid the float4 step kernels need. Only used for BC_ZERO\n"
        "// wave runs, where the extra columns are zeros on both sides.\n"
        "struct gpu_pad_x_params {\n"
        "    uint dx, dy, dz, dxp;\n"
        "};\n"
        "\n"
        "kernel void wave_pad_x_in(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    constant gpu_pad_x_params &p [[buffer(2)]],\n"
        "    uint3 gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid.y >= p.dy || gid.z >= p.dz || gid.x >= p.dxp) return;\n"
        "    const ulong rowo = ((ulong)gid.z * p.dy + gid.y) * p.dxp + gid.x;\n"
        "    dst[rowo] = (gid.x < p.dx)\n"
        "                    ? src[((ulong)gid.z * p.dy + gid.y) * p.dx + gid.x]\n"
        "                    : 0.0f;\n"
        "}\n"
        "\n"
        "kernel void wave_pad_x_out(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    constant gpu_pad_x_params &p [[buffer(2)]],\n"
        "    uint3 gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid.y >= p.dy || gid.z >= p.dz || gid.x >= p.dx) return;\n"
        "    dst[((ulong)gid.z * p.dy + gid.y) * p.dx + gid.x] =\n"
        "        src[((ulong)gid.z * p.dy + gid.y) * p.dxp + gid.x];\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 5. Fused XY-Plane + Coalesced Z-Streaming 3D Separable Conv\n"
        "// -------------------------------------------------------------------\n"
        "kernel void sep_conv_xy(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    constant gpu_sep_params &p [[buffer(2)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]],\n"
        "    ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sm_in[22][47];\n"
        "    threadgroup float sm_mid[22][33];\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    uint zcnt = p.z_end - p.z_start;\n"
        "    uint cz = tgid.z;\n"
        "    uint ch = cz / zcnt;\n"
        "    uint z = p.z_start + (cz - ch * zcnt);\n"
        "    if (ch >= p.channels || z >= p.z_end) return;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, rx = p.rx, ry = p.ry, bc = p.bc;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    ulong vol = ulong(dz) * plane;\n"
        "    device const float *src_p = in + ulong(ch) * vol + ulong(z) * plane;\n"
        "    device float *dst_p = out + ulong(ch) * vol + ulong(z) * plane;\n"
        "    int bx = int(tgid.x * 32u), by = int(tgid.y * 8u);\n"
        "    uint sw = 32u + 2u * rx, sh = 8u + 2u * ry;\n"
        "    uint stot = sw * sh;\n"
        "    for (uint idx = tid; idx < stot; idx += 256u) {\n"
        "        uint ly = idx / sw, lx = idx - ly * sw;\n"
        "        int yi = bc_idx(by + int(ly) - int(ry), dy, bc);\n"
        "        int xi = bc_idx(bx + int(lx) - int(rx), dx, bc);\n"
        "        sm_in[ly][lx] = (yi < 0 || xi < 0) ? 0.0f : src_p[ulong(yi) * dx + uint(xi)];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint kx_len = 2u * rx + 1u;\n"
        "    for (uint ly = ty; ly < sh; ly += 8u) {\n"
        "        float acc = 0.0f;\n"
        "        for (uint k = 0u; k < kx_len; k++) acc = fma(p.kx[k], sm_in[ly][tx + k], acc);\n"
        "        sm_mid[ly][tx] = acc;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    int gx = bx + int(tx), gy = by + int(ty);\n"
        "    if (gx < int(dx) && gy < int(dy)) {\n"
        "        uint ky_len = 2u * ry + 1u;\n"
        "        float acc = 0.0f;\n"
        "        for (uint k = 0u; k < ky_len; k++) acc = fma(p.ky[k], sm_mid[ty + k][tx], acc);\n"
        "        if (p.rz == 0u) acc *= p.kz[0];\n"
        "        dst_p[ulong(gy) * dx + uint(gx)] = acc;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sep_conv_z(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    constant gpu_sep_params &p [[buffer(2)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint gx = tgid.x * 32u + lid.x;\n"
        "    uint gy = tgid.y * 8u + lid.y;\n"
        "    if (gx >= p.dx || gy >= p.dy) return;\n"
        "    uint zcnt = p.z_end - p.z_start;\n"
        "    uint nchunks = (zcnt + p.z_chunk - 1u) / p.z_chunk;\n"
        "    uint ch = tgid.z / nchunks;\n"
        "    uint ci = tgid.z - ch * nchunks;\n"
        "    if (ch >= p.channels) return;\n"
        "    uint z0 = p.z_start + ci * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, rz = p.rz, bc = p.bc;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    ulong vol = ulong(dz) * plane;\n"
        "    ulong xy = ulong(gy) * dx + gx;\n"
        "    device const float *cin = in + ulong(ch) * vol + xy;\n"
        "    device float *cout = out + ulong(ch) * vol + xy;\n"
        "    uint klen = 2u * rz + 1u;\n"
        "    float rq[15];\n"
        "    for (uint q = 0u; q < klen - 1u; q++) {\n"
        "        int zi = bc_idx(int(z0) - int(rz) + int(q), dz, bc);\n"
        "        rq[q] = zi < 0 ? 0.0f : cin[ulong(zi) * plane];\n"
        "    }\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        int zi = bc_idx(int(z) + int(rz), dz, bc);\n"
        "        rq[klen - 1u] = zi < 0 ? 0.0f : cin[ulong(zi) * plane];\n"
        "        float acc = 0.0f;\n"
        "        for (uint k = 0u; k < klen; k++) acc = fma(p.kz[k], rq[k], acc);\n"
        "        cout[ulong(z) * plane] = acc;\n"
        "        for (uint q = 0u; q < klen - 1u; q++) rq[q] = rq[q + 1u];\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 6. 2.5D Z-Streaming Depthwise Conv3D (3x3x3 & 5x5x5 + Bias + Act)\n"
        "// -------------------------------------------------------------------\n"
        "static inline float apply_act_gpu(float v, uint act) {\n"
        "    if (act == 1u) return v > 0.0f ? v : 0.0f;\n"
        "    if (act == 2u) return v / (1.0f + exp(-v));\n"
        "    return v;\n"
        "}\n"
        "\n"
        "kernel void dw_conv3d_k3(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device const float *weights [[buffer(1)]],\n"
        "    device const float *bias [[buffer(2)]],\n"
        "    device float *out [[buffer(3)]],\n"
        "    constant gpu_dw3d_params &p [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]],\n"
        "    ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sm[4][18][34];\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    uint zcnt = p.z_end - p.z_start;\n"
        "    uint nchunks = (zcnt + p.z_chunk - 1u) / p.z_chunk;\n"
        "    uint bc_i = tgid.z / nchunks;\n"
        "    uint ci = tgid.z - bc_i * nchunks;\n"
        "    if (bc_i >= p.batch * p.channels) return;\n"
        "    uint ch = bc_i % p.channels;\n"
        "    uint z0 = p.z_start + ci * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    if (z0 >= z1) return;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, bc = p.bc;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    ulong vol = ulong(dz) * plane;\n"
        "    device const float *cin = in + ulong(bc_i) * vol;\n"
        "    device float *cout = out + ulong(bc_i) * vol;\n"
        "    device const float *w = weights + ulong(ch) * 27u;\n"
        "    float bval = (p.has_bias != 0u) ? bias[ch] : 0.0f;\n"
        "    int bx = int(tgid.x * 32u), by = int(tgid.y * 16u);\n"
        "    int gx = bx + int(tx);\n"
        "    int gy0 = by + int(ty), gy1 = gy0 + 8;\n"
        "    bool in_x = (gx < int(dx));\n"
        "    bool in_y0 = (in_x && gy0 < int(dy));\n"
        "    bool in_y1 = (in_x && gy1 < int(dy));\n"
        "\n"
        "    float w00=w[0],  w01=w[1],  w02=w[2],  w03=w[3],  w04=w[4],\n"
        "          w05=w[5],  w06=w[6],  w07=w[7],  w08=w[8];\n"
        "    float w09=w[9],  w10=w[10], w11=w[11], w12=w[12], w13=w[13],\n"
        "          w14=w[14], w15=w[15], w16=w[16], w17=w[17];\n"
        "    float w18=w[18], w19=w[19], w20=w[20], w21=w[21], w22=w[22],\n"
        "          w23=w[23], w24=w[24], w25=w[25], w26=w[26];\n"
        "\n"
        "    load_halo_plane_34x18(cin, sm[0], int(z0) - 1, bx, by, dz, dy, dx, bc, tx, ty, tid);\n"
        "    load_halo_plane_34x18(cin, sm[1], int(z0),     bx, by, dz, dy, dx, bc, tx, ty, tid);\n"
        "\n"
        "    uint nplanes = z1 - z0;\n"
        "    for (uint k = 0u; k < nplanes; k++) {\n"
        "        uint z = z0 + k;\n"
        "        uint s0 = k & 3u, s1 = (k + 1u) & 3u, s2 = (k + 2u) & 3u;\n"
        "        load_halo_plane_34x18(cin, sm[s2], int(z) + 1, bx, by, dz, dy, dx, bc, tx, ty, tid);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (in_y0) {\n"
        "            float a = bval;\n"
        "            a = fma(w00, sm[s0][ty][tx], a);           a = fma(w01, sm[s0][ty][tx + 1u], a);\n"
        "            a = fma(w02, sm[s0][ty][tx + 2u], a);      a = fma(w03, sm[s0][ty + 1u][tx], a);\n"
        "            a = fma(w04, sm[s0][ty + 1u][tx + 1u], a); a = fma(w05, sm[s0][ty + 1u][tx + 2u], a);\n"
        "            a = fma(w06, sm[s0][ty + 2u][tx], a);      a = fma(w07, sm[s0][ty + 2u][tx + 1u], a);\n"
        "            a = fma(w08, sm[s0][ty + 2u][tx + 2u], a);\n"
        "            a = fma(w09, sm[s1][ty][tx], a);           a = fma(w10, sm[s1][ty][tx + 1u], a);\n"
        "            a = fma(w11, sm[s1][ty][tx + 2u], a);      a = fma(w12, sm[s1][ty + 1u][tx], a);\n"
        "            a = fma(w13, sm[s1][ty + 1u][tx + 1u], a); a = fma(w14, sm[s1][ty + 1u][tx + 2u], a);\n"
        "            a = fma(w15, sm[s1][ty + 2u][tx], a);      a = fma(w16, sm[s1][ty + 2u][tx + 1u], a);\n"
        "            a = fma(w17, sm[s1][ty + 2u][tx + 2u], a);\n"
        "            a = fma(w18, sm[s2][ty][tx], a);           a = fma(w19, sm[s2][ty][tx + 1u], a);\n"
        "            a = fma(w20, sm[s2][ty][tx + 2u], a);      a = fma(w21, sm[s2][ty + 1u][tx], a);\n"
        "            a = fma(w22, sm[s2][ty + 1u][tx + 1u], a); a = fma(w23, sm[s2][ty + 1u][tx + 2u], a);\n"
        "            a = fma(w24, sm[s2][ty + 2u][tx], a);      a = fma(w25, sm[s2][ty + 2u][tx + 1u], a);\n"
        "            a = fma(w26, sm[s2][ty + 2u][tx + 2u], a);\n"
        "            cout[ulong(z) * plane + ulong(gy0) * dx + uint(gx)] = apply_act_gpu(a, p.act);\n"
        "        }\n"
        "        if (in_y1) {\n"
        "            uint r = ty + 8u;\n"
        "            float a = bval;\n"
        "            a = fma(w00, sm[s0][r][tx], a);           a = fma(w01, sm[s0][r][tx + 1u], a);\n"
        "            a = fma(w02, sm[s0][r][tx + 2u], a);      a = fma(w03, sm[s0][r + 1u][tx], a);\n"
        "            a = fma(w04, sm[s0][r + 1u][tx + 1u], a); a = fma(w05, sm[s0][r + 1u][tx + 2u], a);\n"
        "            a = fma(w06, sm[s0][r + 2u][tx], a);      a = fma(w07, sm[s0][r + 2u][tx + 1u], a);\n"
        "            a = fma(w08, sm[s0][r + 2u][tx + 2u], a);\n"
        "            a = fma(w09, sm[s1][r][tx], a);           a = fma(w10, sm[s1][r][tx + 1u], a);\n"
        "            a = fma(w11, sm[s1][r][tx + 2u], a);      a = fma(w12, sm[s1][r + 1u][tx], a);\n"
        "            a = fma(w13, sm[s1][r + 1u][tx + 1u], a); a = fma(w14, sm[s1][r + 1u][tx + 2u], a);\n"
        "            a = fma(w15, sm[s1][r + 2u][tx], a);      a = fma(w16, sm[s1][r + 2u][tx + 1u], a);\n"
        "            a = fma(w17, sm[s1][r + 2u][tx + 2u], a);\n"
        "            a = fma(w18, sm[s2][r][tx], a);           a = fma(w19, sm[s2][r][tx + 1u], a);\n"
        "            a = fma(w20, sm[s2][r][tx + 2u], a);      a = fma(w21, sm[s2][r + 1u][tx], a);\n"
        "            a = fma(w22, sm[s2][r + 1u][tx + 1u], a); a = fma(w23, sm[s2][r + 1u][tx + 2u], a);\n"
        "            a = fma(w24, sm[s2][r + 2u][tx], a);      a = fma(w25, sm[s2][r + 2u][tx + 1u], a);\n"
        "            a = fma(w26, sm[s2][r + 2u][tx + 2u], a);\n"
        "            cout[ulong(z) * plane + ulong(gy1) * dx + uint(gx)] = apply_act_gpu(a, p.act);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Zero-SMEM Zero-Barrier float4 Z-Accumulator 3x3x3 Depthwise Conv3D (128x8, 256T)\n"
        "kernel void dw_conv3d_k3_f4(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device const float *weights [[buffer(1)]],\n"
        "    device const float *bias [[buffer(2)]],\n"
        "    device float *out [[buffer(3)]],\n"
        "    constant gpu_dw3d_params &p [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    uint zcnt = p.z_end - p.z_start;\n"
        "    uint nchunks = (zcnt + p.z_chunk - 1u) / p.z_chunk;\n"
        "    uint bc_i = tgid.z / nchunks;\n"
        "    uint ci = tgid.z - bc_i * nchunks;\n"
        "    if (bc_i >= p.batch * p.channels) return;\n"
        "    uint ch = bc_i % p.channels;\n"
        "    uint z0 = p.z_start + ci * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    if (z0 >= z1) return;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, bc = p.bc;\n"
        "    uint dx4 = dx >> 2;\n"
        "    uint gx4 = tgid.x * 32u + tx;\n"
        "    uint gy = tgid.y * 8u + ty;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    ulong plane4 = ulong(dy) * dx4;\n"
        "    ulong vol = ulong(dz) * plane;\n"
        "    ulong vol4 = ulong(dz) * plane4;\n"
        "    device const float *cin = in + ulong(bc_i) * vol;\n"
        "    device const float4 *cin4 = (device const float4 *)in + ulong(bc_i) * vol4;\n"
        "    device float4 *cout4 = (device float4 *)out + ulong(bc_i) * vol4;\n"
        "    device const float *w = weights + ulong(ch) * 27u;\n"
        "    float4 bvec = float4((p.has_bias != 0u) ? bias[ch] : 0.0f);\n"
        "    bool in_xy = (gx4 < dx4 && gy < dy);\n"
        "    bool is_r_edge = (tx == 31u || gx4 + 1u == dx4);\n"
        "\n"
        "    float w00=w[0],  w01=w[1],  w02=w[2],  w03=w[3],  w04=w[4],\n"
        "          w05=w[5],  w06=w[6],  w07=w[7],  w08=w[8];\n"
        "    float w09=w[9],  w10=w[10], w11=w[11], w12=w[12], w13=w[13],\n"
        "          w14=w[14], w15=w[15], w16=w[16], w17=w[17];\n"
        "    float w18=w[18], w19=w[19], w20=w[20], w21=w[21], w22=w[22],\n"
        "          w23=w[23], w24=w[24], w25=w[25], w26=w[26];\n"
        "\n"
        "    float4 acc_m = float4(0.0f), acc_c = float4(0.0f);\n"
        "    int z_last = int(z1);\n"
        "    for (int zi_cur = int(z0) - 1; zi_cur <= z_last; zi_cur++) {\n"
        "        int zi = (bc == 0u) ? ((uint(zi_cur) < dz) ? zi_cur : -1) : bc_idx(zi_cur, dz, bc);\n"
        "        float4 ym = float4(0.0f), yc = float4(0.0f), yp = float4(0.0f);\n"
        "        if (zi >= 0 && in_xy) {\n"
        "            device const float4 *zp4 = cin4 + ulong(uint(zi)) * plane4;\n"
        "            yc = zp4[ulong(gy) * dx4 + gx4];\n"
        "            ym = (gy > 0u) ? zp4[ulong(gy - 1u) * dx4 + gx4]\n"
        "                           : load_f4(cin4, zi, -1, int(gx4), dz, dy, dx4, bc);\n"
        "            yp = (gy + 1u < dy) ? zp4[ulong(gy + 1u) * dx4 + gx4]\n"
        "                                : load_f4(cin4, zi, int(gy) + 1, int(gx4), dz, dy, dx4, bc);\n"
        "        }\n"
        "        float ml = simd_shuffle_up(ym.w, 1), mr = simd_shuffle_down(ym.x, 1);\n"
        "        float cl = simd_shuffle_up(yc.w, 1), cr = simd_shuffle_down(yc.x, 1);\n"
        "        float pl = simd_shuffle_up(yp.w, 1), pr = simd_shuffle_down(yp.x, 1);\n"
        "        if (in_xy) {\n"
        "            if (zi >= 0) {\n"
        "                device const float *zp = cin + ulong(uint(zi)) * plane;\n"
        "                if (tx == 0u) {\n"
        "                    ml = load_edge_scalar(zp, int(gy) - 1, dy, dx, gx4, bc, true, ym.x);\n"
        "                    cl = load_edge_scalar(zp, int(gy),     dy, dx, gx4, bc, true, yc.x);\n"
        "                    pl = load_edge_scalar(zp, int(gy) + 1, dy, dx, gx4, bc, true, yp.x);\n"
        "                }\n"
        "                if (is_r_edge) {\n"
        "                    mr = load_edge_scalar(zp, int(gy) - 1, dy, dx, gx4, bc, false, ym.w);\n"
        "                    cr = load_edge_scalar(zp, int(gy),     dy, dx, gx4, bc, false, yc.w);\n"
        "                    pr = load_edge_scalar(zp, int(gy) + 1, dy, dx, gx4, bc, false, yp.w);\n"
        "                }\n"
        "            } else {\n"
        "                ml = 0.0f; mr = 0.0f; cl = 0.0f; cr = 0.0f; pl = 0.0f; pr = 0.0f;\n"
        "            }\n"
        "            float4 mL = float4(ml, ym.x, ym.y, ym.z), mR = float4(ym.y, ym.z, ym.w, mr);\n"
        "            float4 cL = float4(cl, yc.x, yc.y, yc.z), cR = float4(yc.y, yc.z, yc.w, cr);\n"
        "            float4 pL = float4(pl, yp.x, yp.y, yp.z), pR = float4(yp.y, yp.z, yp.w, pr);\n"
        "            if (zi_cur >= int(z0) + 1) {\n"
        "                float4 done = acc_m + bvec + conv3x3_plane_f4(mL, ym, mR, cL, yc, cR, pL, yp, pR,\n"
        "                                                              w18,w19,w20,w21,w22,w23,w24,w25,w26);\n"
        "                if (p.act == 1u) done = max(done, float4(0.0f));\n"
        "                else if (p.act == 2u) done = done / (float4(1.0f) + exp(-done));\n"
        "                cout4[ulong(uint(zi_cur - 1)) * plane4 + ulong(gy) * dx4 + gx4] = done;\n"
        "            }\n"
        "            acc_m = acc_c + conv3x3_plane_f4(mL, ym, mR, cL, yc, cR, pL, yp, pR,\n"
        "                                             w09,w10,w11,w12,w13,w14,w15,w16,w17);\n"
        "            acc_c = conv3x3_plane_f4(mL, ym, mR, cL, yc, cR, pL, yp, pR,\n"
        "                                     w00,w01,w02,w03,w04,w05,w06,w07,w08);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void load_halo_plane_36x12(\n"
        "    device const float *in, threadgroup float (&sm)[12][37],\n"
        "    int z, int bx, int by, uint dz, uint dy, uint dx, uint bc,\n"
        "    ushort tid, bool fast_xy)\n"
        "{\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    int zi = bc_idx(z, dz, bc);\n"
        "    for (uint idx = tid; idx < 432u; idx += 256u) {\n"
        "        uint ly = idx / 36u, lx = idx - ly * 36u;\n"
        "        int gy = by + int(ly) - 2, gx = bx + int(lx) - 2;\n"
        "        float v;\n"
        "        if (zi < 0) v = 0.0f;\n"
        "        else if (fast_xy) v = in[ulong(zi) * plane + ulong(gy) * dx + uint(gx)];\n"
        "        else {\n"
        "            int yi = bc_idx(gy, dy, bc), xi = bc_idx(gx, dx, bc);\n"
        "            v = (yi < 0 || xi < 0) ? 0.0f\n"
        "                                   : in[ulong(zi) * plane + ulong(yi) * dx + uint(xi)];\n"
        "        }\n"
        "        sm[ly][lx] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void dw_conv3d_k5(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device const float *weights [[buffer(1)]],\n"
        "    device const float *bias [[buffer(2)]],\n"
        "    device float *out [[buffer(3)]],\n"
        "    constant gpu_dw3d_params &p [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort3 lid [[thread_position_in_threadgroup]],\n"
        "    ushort tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sm[6][12][37];\n"
        "    threadgroup float sm_w[125];\n"
        "    uint tx = lid.x, ty = lid.y;\n"
        "    uint zcnt = p.z_end - p.z_start;\n"
        "    uint nchunks = (zcnt + p.z_chunk - 1u) / p.z_chunk;\n"
        "    uint bc_i = tgid.z / nchunks;\n"
        "    uint ci = tgid.z - bc_i * nchunks;\n"
        "    if (bc_i >= p.batch * p.channels) return;\n"
        "    uint ch = bc_i % p.channels;\n"
        "    uint z0 = p.z_start + ci * p.z_chunk;\n"
        "    uint z1 = min(z0 + p.z_chunk, p.z_end);\n"
        "    if (z0 >= z1) return;\n"
        "    uint dz = p.dz, dy = p.dy, dx = p.dx, bc = p.bc;\n"
        "    ulong plane = ulong(dy) * dx;\n"
        "    ulong vol = ulong(dz) * plane;\n"
        "    device const float *cin = in + ulong(bc_i) * vol;\n"
        "    device float *cout = out + ulong(bc_i) * vol;\n"
        "    if (tid < 125u) sm_w[tid] = weights[ulong(ch) * 125u + tid];\n"
        "    float bval = (p.has_bias != 0u) ? bias[ch] : 0.0f;\n"
        "    int bx = int(tgid.x * 32u), by = int(tgid.y * 8u);\n"
        "    int gx = bx + int(tx), gy = by + int(ty);\n"
        "    bool in_xy = (gx < int(dx) && gy < int(dy));\n"
        "    bool fast_xy = (bx >= 2 && bx + 34 <= int(dx) && by >= 2 && by + 10 <= int(dy));\n"
        "\n"
        "    for (uint q = 0u; q < 4u; q++) {\n"
        "        load_halo_plane_36x12(cin, sm[q], int(z0) - 2 + int(q), bx, by, dz, dy, dx, bc, tid, fast_xy);\n"
        "    }\n"
        "    uint nplanes = z1 - z0;\n"
        "    for (uint k = 0u; k < nplanes; k++) {\n"
        "        uint z = z0 + k;\n"
        "        uint sn = (k + 4u) % 6u;\n"
        "        load_halo_plane_36x12(cin, sm[sn], int(z) + 2, bx, by, dz, dy, dx, bc, tid, fast_xy);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (in_xy) {\n"
        "            float acc = bval;\n"
        "            for (uint kz = 0u; kz < 5u; kz++) {\n"
        "                uint sk = (k + kz) % 6u;\n"
        "                uint wb = kz * 25u;\n"
        "                for (uint ky = 0u; ky < 5u; ky++) {\n"
        "                    uint wy = wb + ky * 5u;\n"
        "                    acc = fma(sm_w[wy + 0u], sm[sk][ty + ky][tx + 0u], acc);\n"
        "                    acc = fma(sm_w[wy + 1u], sm[sk][ty + ky][tx + 1u], acc);\n"
        "                    acc = fma(sm_w[wy + 2u], sm[sk][ty + ky][tx + 2u], acc);\n"
        "                    acc = fma(sm_w[wy + 3u], sm[sk][ty + ky][tx + 3u], acc);\n"
        "                    acc = fma(sm_w[wy + 4u], sm[sk][ty + ky][tx + 4u], acc);\n"
        "                }\n"
        "            }\n"
        "            cout[ulong(z) * plane + ulong(gy) * dx + uint(gx)] = apply_act_gpu(acc, p.act);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Libraries, Pipelines, & L1-Resident Twiddle LUT
// ---------------------------------------------------------------------------

// Twiddle buffer layout: 2 directions x (2 + 4 + 8 + 16 + 32 + 64 + 128 + 256 + 512)
// = 2 x 1022 = 2044 float2s = 16,352 bytes (padded to 16,384 bytes).
static size_t fft_tw_byte_offset(int inv, uint32_t n)
{
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    // sum_{k=1}^{lg-1} 2^k = (1 << lg) - 2
    size_t idx = (size_t)((1u << lg) - 2u);
    if (inv) {
        idx += 1022u;
    }
    return idx * 2u * sizeof(float);
}

typedef struct grid3d_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> fft_lib[2];
    id<MTLLibrary> vol_lib;
    id<MTLBuffer> tw_buf; // Private/Shared L1-resident twiddle LUT (16 KiB)

    // Indexed by lg - 1 (0..8 => N = 2, 4, 8, 16, 32, 64, 128, 256, 512)
    id<MTLComputePipelineState> fft_row[2][9];
    id<MTLComputePipelineState> fft_pencil[2][9];
    id<MTLComputePipelineState> fft_xy_slab_64[2];
    id<MTLComputePipelineState> fft_r2c_unpack;
    id<MTLComputePipelineState> fft_r2c_row2;
    id<MTLComputePipelineState> fft_c2r_pack;
    id<MTLComputePipelineState> fft_c2r_row2;

    id<MTLComputePipelineState> stencil7_zstream;
    id<MTLComputePipelineState> stencil7_zstream_f4;
    id<MTLComputePipelineState> stencil27_zstream;
    id<MTLComputePipelineState> stencil27_zstream_f4;
    id<MTLComputePipelineState> heat_tb4;
    id<MTLComputePipelineState> wave_tb4;
    id<MTLComputePipelineState> wave_tb4_zero;
    id<MTLComputePipelineState> wave_step1;
    id<MTLComputePipelineState> wave_step1_o2_f4;
    id<MTLComputePipelineState> wave_step1_o2_f4p;
    id<MTLComputePipelineState> wave_pad_x_in;
    id<MTLComputePipelineState> wave_pad_x_out;
    id<MTLComputePipelineState> sep_conv_xy;
    id<MTLComputePipelineState> sep_conv_z;
    id<MTLComputePipelineState> dw_conv3d_k3;
    id<MTLComputePipelineState> dw_conv3d_k3_f4;
    id<MTLComputePipelineState> dw_conv3d_k5;

    struct grid3d_gpu_cache *next;
} grid3d_gpu_cache;

static pthread_mutex_t g_grid3d_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static grid3d_gpu_cache *g_grid3d_cache_head = NULL;

static void clear_grid3d_cache(grid3d_gpu_cache *node)
{
    if (node == NULL) {
        return;
    }
    node->dev = nil;
    node->fft_lib[0] = nil;
    node->fft_lib[1] = nil;
    node->vol_lib = nil;
    node->tw_buf = nil;
    for (int inv = 0; inv < 2; inv++) {
        for (int i = 0; i < 9; i++) {
            node->fft_row[inv][i] = nil;
            node->fft_pencil[inv][i] = nil;
        }
        node->fft_xy_slab_64[inv] = nil;
    }
    node->fft_r2c_unpack = nil;
    node->fft_r2c_row2 = nil;
    node->fft_c2r_pack = nil;
    node->fft_c2r_row2 = nil;
    node->stencil7_zstream = nil;
    node->stencil7_zstream_f4 = nil;
    node->stencil27_zstream = nil;
    node->stencil27_zstream_f4 = nil;
    node->heat_tb4 = nil;
    node->wave_tb4 = nil;
    node->wave_tb4_zero = nil;
    node->wave_step1 = nil;
    node->wave_step1_o2_f4 = nil;
    node->wave_step1_o2_f4p = nil;
    node->wave_pad_x_in = nil;
    node->wave_pad_x_out = nil;
    node->sep_conv_xy = nil;
    node->sep_conv_z = nil;
    node->dw_conv3d_k3 = nil;
    node->dw_conv3d_k3_f4 = nil;
    node->dw_conv3d_k5 = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            NSString *fn_name, char *msg,
                                            size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal function %s missing",
                     fn_name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "Metal PSO %s failed: %s", fn_name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static grid3d_gpu_cache *get_grid3d_cache(id<MTLDevice> dev, char *msg,
                                          size_t msg_sz)
{
    pthread_mutex_lock(&g_grid3d_cache_lock);
    for (grid3d_gpu_cache *c = g_grid3d_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_grid3d_cache_lock);
            return c;
        }
    }

    grid3d_gpu_cache *node = calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory for GPU grid3d cache");
        pthread_mutex_unlock(&g_grid3d_cache_lock);
        return NULL;
    }
    node->dev = dev;

    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;

    int ok = 1;
    for (int inv = 0; inv < 2 && ok; inv++) {
        NSError *err = nil;
        node->fft_lib[inv] =
            [dev newLibraryWithSource:grid3d_fft_metal_source(inv)
                              options:opts
                                error:&err];
        if (node->fft_lib[inv] == nil) {
            if (msg != NULL && msg_sz > 0u) {
                snprintf(msg, msg_sz, "Metal grid3d FFT shader compile failed: %s",
                         err != nil ? err.localizedDescription.UTF8String
                                    : "unknown");
            }
            ok = 0;
            break;
        }
        for (uint32_t i = 0u; i < 9u && ok; i++) {
            uint32_t n = 1u << (i + 1u);
            NSString *rn = [NSString stringWithFormat:@"fft3d_row_%u", n];
            NSString *pn = [NSString stringWithFormat:@"fft3d_pencil_%u", n];
            node->fft_row[inv][i] =
                make_pso(dev, node->fft_lib[inv], rn, msg, msg_sz);
            node->fft_pencil[inv][i] =
                make_pso(dev, node->fft_lib[inv], pn, msg, msg_sz);
            if (node->fft_row[inv][i] == nil ||
                node->fft_pencil[inv][i] == nil) {
                ok = 0;
            }
        }
        if (ok) {
            node->fft_xy_slab_64[inv] = make_pso(
                dev, node->fft_lib[inv], @"fft3d_xy_slab_64", msg, msg_sz);
            if (node->fft_xy_slab_64[inv] == nil) {
                ok = 0;
            }
        }
    }
    if (ok) {
        node->fft_r2c_unpack = make_pso(dev, node->fft_lib[0],
                                        @"fft3d_r2c_unpack", msg, msg_sz);
        node->fft_r2c_row2 =
            make_pso(dev, node->fft_lib[0], @"fft3d_r2c_row2", msg, msg_sz);
        node->fft_c2r_pack =
            make_pso(dev, node->fft_lib[1], @"fft3d_c2r_pack", msg, msg_sz);
        node->fft_c2r_row2 =
            make_pso(dev, node->fft_lib[1], @"fft3d_c2r_row2", msg, msg_sz);
        if (node->fft_r2c_unpack == nil || node->fft_r2c_row2 == nil ||
            node->fft_c2r_pack == nil || node->fft_c2r_row2 == nil) {
            ok = 0;
        }
    }

    if (ok) {
        NSError *err = nil;
        node->vol_lib = [dev newLibraryWithSource:grid3d_vol_metal_source()
                                          options:opts
                                            error:&err];
        if (node->vol_lib == nil) {
            if (msg != NULL && msg_sz > 0u) {
                snprintf(msg, msg_sz,
                         "Metal grid3d volumetric shader compile failed: %s",
                         err != nil ? err.localizedDescription.UTF8String
                                    : "unknown");
            }
            ok = 0;
        }
    }

#define LOAD_VOL_PSO(field, name)                                              \
    do {                                                                       \
        if (ok) {                                                              \
            node->field = make_pso(dev, node->vol_lib, @(name), msg, msg_sz);  \
            if (node->field == nil) {                                          \
                ok = 0;                                                        \
            }                                                                  \
        }                                                                      \
    } while (0)

    LOAD_VOL_PSO(stencil7_zstream, "stencil7_zstream");
    LOAD_VOL_PSO(stencil7_zstream_f4, "stencil7_zstream_f4");
    LOAD_VOL_PSO(stencil27_zstream, "stencil27_zstream");
    LOAD_VOL_PSO(stencil27_zstream_f4, "stencil27_zstream_f4");
    LOAD_VOL_PSO(heat_tb4, "heat_tb4");
    LOAD_VOL_PSO(wave_tb4, "wave_tb4");
    LOAD_VOL_PSO(wave_tb4_zero, "wave_tb4_zero");
    LOAD_VOL_PSO(wave_step1, "wave_step1");
    LOAD_VOL_PSO(wave_step1_o2_f4, "wave_step1_o2_f4");
    LOAD_VOL_PSO(wave_step1_o2_f4p, "wave_step1_o2_f4p");
    LOAD_VOL_PSO(wave_pad_x_in, "wave_pad_x_in");
    LOAD_VOL_PSO(wave_pad_x_out, "wave_pad_x_out");
    LOAD_VOL_PSO(sep_conv_xy, "sep_conv_xy");
    LOAD_VOL_PSO(sep_conv_z, "sep_conv_z");
    LOAD_VOL_PSO(dw_conv3d_k3, "dw_conv3d_k3");
    LOAD_VOL_PSO(dw_conv3d_k3_f4, "dw_conv3d_k3_f4");
    LOAD_VOL_PSO(dw_conv3d_k5, "dw_conv3d_k5");
#undef LOAD_VOL_PSO

    // Precompute 16 KiB twiddle LUT once (shared unified memory, read-only)
    if (ok) {
        node->tw_buf =
            [dev newBufferWithLength:16384u
                             options:MTLResourceStorageModeShared];
        if (node->tw_buf == nil) {
            set_msg(msg, msg_sz, "Metal refused FFT twiddle buffer");
            ok = 0;
        } else {
            float *tp = (float *)node->tw_buf.contents;
            memset(tp, 0, 16384u);
            for (int inv = 0; inv < 2; inv++) {
                double sign = inv ? 1.0 : -1.0;
                for (uint32_t lg = 1u; lg <= 9u; lg++) {
                    uint32_t n = 1u << lg;
                    float *dst = tp + (fft_tw_byte_offset(inv, n) / sizeof(float));
                    double step = sign * (2.0 * GRID3D_PI) / (double)n;
                    for (uint32_t k = 0u; k < n; k++) {
                        double ang = step * (double)k;
                        dst[2u * k] = (float)cos(ang);
                        dst[2u * k + 1u] = (float)sin(ang);
                    }
                }
            }
        }
    }

    if (!ok) {
        clear_grid3d_cache(node);
        free(node);
        pthread_mutex_unlock(&g_grid3d_cache_lock);
        return NULL;
    }

    node->next = g_grid3d_cache_head;
    g_grid3d_cache_head = node;
    pthread_mutex_unlock(&g_grid3d_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler, Zero Races)
// ---------------------------------------------------------------------------

@interface BmGrid3dScratch : NSObject
@property(nonatomic, strong) id<MTLBuffer> privBuf0;
@property(nonatomic, strong) id<MTLBuffer> privBuf1;
@property(nonatomic, strong) id<MTLBuffer> privBuf2;
@property(nonatomic, strong) id<MTLBuffer> privBuf3;
@property(nonatomic, strong) id<MTLBuffer> privSlab;
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmGrid3dScratch
@end

@interface BmGrid3dScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmGrid3dScratch *> *_slots;
}
- (instancetype)init;
- (BmGrid3dScratch *)borrowForDevice:(id<MTLDevice>)dev
                              bytes0:(size_t)b0
                              bytes1:(size_t)b1
                              bytes2:(size_t)b2
                              bytes3:(size_t)b3
                           slabBytes:(size_t)sb;
- (void)recycle:(BmGrid3dScratch *)sc;
@end

@implementation BmGrid3dScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}

- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}

- (BmGrid3dScratch *)borrowForDevice:(id<MTLDevice>)dev
                              bytes0:(size_t)b0
                              bytes1:(size_t)b1
                              bytes2:(size_t)b2
                              bytes3:(size_t)b3
                           slabBytes:(size_t)sb
{
    BmGrid3dScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmGrid3dScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmGrid3dScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    if (b0 > 0u && (sc.privBuf0 == nil || sc.privBuf0.length < b0)) {
        sc.privBuf0 = [dev newBufferWithLength:b0
                                       options:MTLResourceStorageModePrivate];
        if (sc.privBuf0 == nil) return nil;
    }
    if (b1 > 0u && (sc.privBuf1 == nil || sc.privBuf1.length < b1)) {
        sc.privBuf1 = [dev newBufferWithLength:b1
                                       options:MTLResourceStorageModePrivate];
        if (sc.privBuf1 == nil) return nil;
    }
    if (b2 > 0u && (sc.privBuf2 == nil || sc.privBuf2.length < b2)) {
        sc.privBuf2 = [dev newBufferWithLength:b2
                                       options:MTLResourceStorageModePrivate];
        if (sc.privBuf2 == nil) return nil;
    }
    if (b3 > 0u && (sc.privBuf3 == nil || sc.privBuf3.length < b3)) {
        sc.privBuf3 = [dev newBufferWithLength:b3
                                       options:MTLResourceStorageModePrivate];
        if (sc.privBuf3 == nil) return nil;
    }
    if (sb > 0u && (sc.privSlab == nil || sc.privSlab.length < sb)) {
        sc.privSlab = [dev newBufferWithLength:sb
                                       options:MTLResourceStorageModePrivate];
        if (sc.privSlab == nil) return nil;
    }
    return sc;
}

- (void)recycle:(BmGrid3dScratch *)sc
{
    if (sc == nil) {
        return;
    }
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// bm_gpu_grid3d Handle & Adaptive Whole-Machine Split State
// ---------------------------------------------------------------------------

typedef struct grid3d_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
} grid3d_hetero_track;

// Track slots:
// 0=fft_xy, 1=fft_z, 2=stencil7, 3=stencil27, 4=heat, 5=wave, 6=sep, 7=dw3d
#define GRID3D_TRACK_COUNT 8

struct bm_gpu_grid3d {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    bm_grid3d_mode mode;
    float pinned_split;

    grid3d_gpu_cache *cache;
    BmGrid3dScratch *exec_scratch;
    BmGrid3dScratchPool *encode_pool;

    // Padded [dz][dy][dxp] state for the BC_ZERO wave route. The float4 step
    // kernel needs dx % 4 == 0, so an odd dx run is copied in once, stepped on
    // the padded grid and copied back. Slots: up, curr, out_curr, out_prev.
    id<MTLBuffer> wave_pad_buf[4];

    id<MTLBuffer> dummy_buf;      // 64B private placeholder for NULL optional slots
    id<MTLBuffer> hetero_shared0; // Shared unified intermediate 0
    id<MTLBuffer> hetero_shared1; // Shared unified intermediate 1
    id<MTLBuffer> hetero_shared2; // Shared unified intermediate 2 (3-ring wave)

    grid3d_hetero_track track[GRID3D_TRACK_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_grid3d *eng, id<MTLCommandBuffer> cb,
                                 uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + GRID3D_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static bm_status ensure_exec_scratch_locked(bm_gpu_grid3d *eng, size_t b0,
                                            size_t b1, size_t b2, size_t b3,
                                            size_t sb)
{
    if (eng->exec_scratch == nil) {
        eng->exec_scratch = [[BmGrid3dScratch alloc] init];
    }
    BmGrid3dScratch *sc = eng->exec_scratch;
    if (b0 > 0u && (sc.privBuf0 == nil || sc.privBuf0.length < b0)) {
        sc.privBuf0 = [eng->dev newBufferWithLength:b0
                                            options:MTLResourceStorageModePrivate];
        if (sc.privBuf0 == nil) return BM_ERR_METAL;
    }
    if (b1 > 0u && (sc.privBuf1 == nil || sc.privBuf1.length < b1)) {
        sc.privBuf1 = [eng->dev newBufferWithLength:b1
                                            options:MTLResourceStorageModePrivate];
        if (sc.privBuf1 == nil) return BM_ERR_METAL;
    }
    if (b2 > 0u && (sc.privBuf2 == nil || sc.privBuf2.length < b2)) {
        sc.privBuf2 = [eng->dev newBufferWithLength:b2
                                            options:MTLResourceStorageModePrivate];
        if (sc.privBuf2 == nil) return BM_ERR_METAL;
    }
    if (b3 > 0u && (sc.privBuf3 == nil || sc.privBuf3.length < b3)) {
        sc.privBuf3 = [eng->dev newBufferWithLength:b3
                                            options:MTLResourceStorageModePrivate];
        if (sc.privBuf3 == nil) return BM_ERR_METAL;
    }
    if (sb > 0u && (sc.privSlab == nil || sc.privSlab.length < sb)) {
        sc.privSlab = [eng->dev newBufferWithLength:sb
                                            options:MTLResourceStorageModePrivate];
        if (sc.privSlab == nil) return BM_ERR_METAL;
    }
    return BM_OK;
}

static bm_status ensure_hetero_shared_locked(bm_gpu_grid3d *eng, size_t b0,
                                             size_t b1, size_t b2)
{
    if (b0 > 0u &&
        (eng->hetero_shared0 == nil || eng->hetero_shared0.length < b0)) {
        eng->hetero_shared0 =
            [eng->dev newBufferWithLength:b0
                                  options:MTLResourceStorageModeShared];
        if (eng->hetero_shared0 == nil) return BM_ERR_METAL;
    }
    if (b1 > 0u &&
        (eng->hetero_shared1 == nil || eng->hetero_shared1.length < b1)) {
        eng->hetero_shared1 =
            [eng->dev newBufferWithLength:b1
                                  options:MTLResourceStorageModeShared];
        if (eng->hetero_shared1 == nil) return BM_ERR_METAL;
    }
    if (b2 > 0u &&
        (eng->hetero_shared2 == nil || eng->hetero_shared2.length < b2)) {
        eng->hetero_shared2 =
            [eng->dev newBufferWithLength:b2
                                  options:MTLResourceStorageModeShared];
        if (eng->hetero_shared2 == nil) return BM_ERR_METAL;
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_grid3d *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        return BM_OK;
    }
    uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    return wait_event_spin(eng, cb, sig);
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * GRID3D_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = GRID3D_HETERO_RATE_WEIGHT * cur +
                (1.0 - GRID3D_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > GRID3D_HETERO_OH_CAP_NS) return;
    double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / GRID3D_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = GRID3D_HETERO_RATE_WEIGHT * cur +
                (1.0 - GRID3D_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static double default_hetero_frac(int kind, uint64_t total_voxels)
{
    if (kind == 2 && total_voxels > 8388608u) {
        // Unified-memory L2/SLC CPU budget (~2.8M voxels ~= 22 MiB R/W traffic
        // keeps CPU inside its own 32 MiB P-L2 without starving GPU DRAM).
        double f = 1.0 - 2800000.0 / (double)total_voxels;
        if (f < 0.72) f = 0.72;
        if (f > 0.94) f = 0.94;
        return f;
    }
    return 0.78;
}

static uint32_t cacheline_step_u32(size_t item_bytes)
{
    size_t rem = item_bytes & 127u;
    if (rem == 0u) return 1u;
    size_t a = 128u, b = rem;
    while (b != 0u) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return (uint32_t)(128u / a);
}

static uint32_t choose_split(const bm_gpu_grid3d *eng, int kind, uint64_t key,
                             uint32_t total, uint64_t total_voxels,
                             uint32_t align_step)
{
    double frac = (eng->pinned_split > 0.0f)
                      ? (double)eng->pinned_split
                      : ((eng->track[kind].key == key &&
                          eng->track[kind].gpu_frac > 0.0)
                             ? eng->track[kind].gpu_frac
                             : default_hetero_frac(kind, total_voxels));
    uint32_t step = align_step > 0u ? align_step : 1u;
    uint32_t min_g = step;
    uint32_t max_g = ((total - 1u) / step) * step;
    if (max_g < min_g) {
        uint32_t half = total / 2u;
        return half > 0u ? half : 1u;
    }
    uint32_t g = (uint32_t)llround(frac * (double)total);
    if (step > 1u) {
        g = ((g + step / 2u) / step) * step;
    }
    if (g < min_g) g = min_g;
    if (g > max_g) g = max_g;
    return g;
}

static void record_hetero_timing(bm_gpu_grid3d *eng, int kind, uint64_t key,
                                 uint32_t total, uint64_t total_voxels,
                                 uint32_t gpu_n, uint32_t cpu_n, int had_ts,
                                 id<MTLCommandBuffer> cb, uint64_t t_commit,
                                 uint64_t t_cpu0, uint64_t t_cpu1,
                                 uint64_t t_wake, double *gpu_ns_out)
{
    grid3d_hetero_track *tr = &eng->track[kind];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_frac = default_hetero_frac(kind, total_voxels);
    }
    if (had_ts) {
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        if (ge > gs && gs > 0.0) {
            uint64_t gs_ns = host_sec_ns(gs);
            uint64_t ge_ns = host_sec_ns(ge);
            uint64_t g_dur = ge_ns > gs_ns ? (ge_ns - gs_ns) : 0ull;
            if (gpu_ns_out != NULL) *gpu_ns_out += (double)g_dur;
            if (tr->calls >= 1u && g_dur > 0ull) {
                update_rate(&tr->gpu_rate, (double)gpu_n, g_dur);
                if (gs_ns > t_commit) {
                    update_latency(&tr->gpu_launch_ns, gs_ns - t_commit);
                }
                if (t_wake > ge_ns && t_wake > t_cpu1 + 5000ull) {
                    update_latency(&tr->gpu_wake_ns, t_wake - ge_ns);
                }
            }
        }
    } else if (tr->calls >= 1u && t_wake > t_cpu1 + 5000ull &&
               t_wake > t_commit) {
        uint64_t wall_g = t_wake - t_commit;
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        uint64_t est = (double)wall_g > oh ? (wall_g - (uint64_t)oh) : wall_g;
        if (est > 0ull) update_rate(&tr->gpu_rate, (double)gpu_n, est);
    }
    if (tr->calls >= 1u && t_cpu1 > t_cpu0) {
        update_rate(&tr->cpu_rate, (double)cpu_n, t_cpu1 - t_cpu0);
    }
    tr->calls++;
    if (eng->pinned_split == 0.0f && tr->calls >= 2u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0) {
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        if (oh < 20000.0) oh = 45000.0;
        if (oh > 65000.0) oh = 65000.0;
        double t_cpu_all = (double)total / tr->cpu_rate;
        double t_gpu_all = (double)total / tr->gpu_rate;
        if (oh > 0.25 * t_cpu_all) oh = 0.25 * t_cpu_all;
        double f = (t_cpu_all - oh) / (t_gpu_all + t_cpu_all);
        if (kind == 2 && total_voxels > 8388608u) {
            double slc_floor = 1.0 - 3400000.0 / (double)total_voxels;
            if (slc_floor > 0.94) slc_floor = 0.94;
            if (f < slc_floor) f = slc_floor;
        }
        if (f < GRID3D_HETERO_MIN_FRAC) f = GRID3D_HETERO_MIN_FRAC;
        if (f > GRID3D_HETERO_MAX_FRAC) f = GRID3D_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= GRID3D_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
}

static inline int want_hetero_cal_wait(const bm_gpu_grid3d *eng, int kind,
                                       const double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) return 1;
    return eng->pinned_split == 0.0f && (eng->track[kind].calls & 63u) < 4u;
}

// ---------------------------------------------------------------------------
// Public Lifecycle API
// ---------------------------------------------------------------------------

bm_status bm_gpu_grid3d_create(void *device, void *queue, bm_grid3d_mode mode,
                               bm_gpu_grid3d **out, char *message,
                               size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid argument to bm_gpu_grid3d_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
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
        if (q == nil) {
            q = [dev newCommandQueue];
        }
        if (q == nil) {
            set_msg(message, message_size,
                    "failed to create Metal command queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size,
                    "Metal queue does not belong to device");
            return BM_ERR_ARG;
        }

        grid3d_gpu_cache *cache = get_grid3d_cache(dev, message, message_size);
        if (cache == NULL) {
            return BM_ERR_METAL;
        }

        bm_gpu_grid3d *eng = calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
        eng->dev = dev;
        eng->queue = q;
        eng->event = [dev newSharedEvent];
        eng->mode = mode;
        eng->cache = cache;
        eng->encode_pool = [[BmGrid3dScratchPool alloc] init];
        eng->dummy_buf =
            [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
        if (eng->event == nil || eng->encode_pool == nil ||
            eng->dummy_buf == nil) {
            bm_gpu_grid3d_free(eng);
            set_msg(message, message_size,
                    "Metal refused grid3d engine state");
            return BM_ERR_METAL;
        }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_grid3d_free(bm_gpu_grid3d *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&eng->lock);
        eng->dev = nil;
        eng->queue = nil;
        eng->event = nil;
        eng->exec_scratch = nil;
        eng->encode_pool = nil;
        for (int i = 0; i < 4; i++) {
            eng->wave_pad_buf[i] = nil;
        }
        eng->dummy_buf = nil;
        eng->hetero_shared0 = nil;
        eng->hetero_shared1 = nil;
        eng->hetero_shared2 = nil;
        free(eng);
    }
}

bm_status bm_gpu_grid3d_set_split(bm_gpu_grid3d *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->pinned_split = gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Threadgroup Guard Helpers
// ---------------------------------------------------------------------------

static inline uint32_t clamp_tg_1d(id<MTLComputePipelineState> pso,
                                   uint32_t want)
{
    uint32_t max_tg = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    if (max_tg == 0u) max_tg = 32u;
    return want <= max_tg ? want : max_tg;
}

static inline int check_fixed_tg(id<MTLComputePipelineState> pso, uint32_t tx,
                                 uint32_t ty)
{
    return (NSUInteger)tx * (NSUInteger)ty <= pso.maxTotalThreadsPerThreadgroup;
}

// ---------------------------------------------------------------------------
// Internal FFT GPU Encoders (C2C / R2C / C2R with L2 Slab Chunking)
// ---------------------------------------------------------------------------

static void fft_row_geometry(uint32_t n, uint32_t *k_per_tg, uint32_t *tg_sz)
{
    switch (n) {
    case 2u:
    case 4u:
    case 8u:
        *k_per_tg = 1u;
        *tg_sz = 128u;
        return;
    case 16u:
        *k_per_tg = 32u;
        *tg_sz = 64u;
        return;
    case 32u:
        *k_per_tg = 16u;
        *tg_sz = 64u;
        return;
    case 64u:
        *k_per_tg = 8u;
        *tg_sz = 64u;
        return;
    case 128u:
        *k_per_tg = 8u;
        *tg_sz = 64u;
        return;
    case 256u:
        *k_per_tg = 4u;
        *tg_sz = 64u;
        return;
    default: // 512
        *k_per_tg = 1u;
        *tg_sz = 64u;
        return;
    }
}

static void fft_pencil_geometry(uint32_t n, uint32_t *b_cols, uint32_t *tg_sz)
{
    switch (n) {
    case 2u:
    case 4u:
    case 8u:
        *b_cols = 16u;
        *tg_sz = 128u;
        return;
    case 16u:
        *b_cols = 16u;
        *tg_sz = 32u;
        return;
    case 32u:
        *b_cols = 16u;
        *tg_sz = 64u;
        return;
    case 64u:
        *b_cols = 16u;
        *tg_sz = 128u;
        return;
    case 128u:
        *b_cols = 16u;
        *tg_sz = 128u;
        return;
    case 256u:
        *b_cols = 16u;
        *tg_sz = 256u;
        return;
    default: // 512
        *b_cols = 4u;
        *tg_sz = 256u;
        return;
    }
}

static bm_status dispatch_fft_row_c2c(const grid3d_gpu_cache *c,
                                      id<MTLComputeCommandEncoder> enc,
                                      uint32_t n, int inv, id<MTLBuffer> in_b,
                                      size_t in_off, id<MTLBuffer> out_b,
                                      size_t out_off,
                                      const gpu_fft_row_params *p)
{
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    id<MTLComputePipelineState> pso = c->fft_row[inv][lg - 1u];
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBuffer:c->tw_buf offset:fft_tw_byte_offset(inv, n) atIndex:2];
    [enc setBytes:p length:sizeof *p atIndex:3];

    if (n <= 8u) {
        uint32_t tg = clamp_tg_1d(pso, 128u);
        uint32_t ntg = (p->count + tg - 1u) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        return BM_OK;
    }
    uint32_t k = 1u, tg = 64u;
    fft_row_geometry(n, &k, &tg);
    if (!check_fixed_tg(pso, tg, 1u)) {
        return BM_ERR_GPU;
    }
    uint32_t ntg = (p->count + k - 1u) / k;
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    return BM_OK;
}

static bm_status dispatch_fft_pencil(const grid3d_gpu_cache *c,
                                     id<MTLComputeCommandEncoder> enc,
                                     uint32_t n, int inv, id<MTLBuffer> in_b,
                                     size_t in_off, id<MTLBuffer> out_b,
                                     size_t out_off,
                                     const gpu_fft_pencil_params *p)
{
    if (p->col_count == 0u || p->outer_count == 0u) {
        return BM_OK;
    }
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    id<MTLComputePipelineState> pso = c->fft_pencil[inv][lg - 1u];
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBuffer:c->tw_buf offset:fft_tw_byte_offset(inv, n) atIndex:2];
    [enc setBytes:p length:sizeof *p atIndex:3];

    if (n <= 8u) {
        uint32_t tx = 16u, ty = 8u;
        if (!check_fixed_tg(pso, tx, ty)) {
            tx = 16u;
            ty = clamp_tg_1d(pso, 128u) / 16u;
            if (ty < 1u) ty = 1u;
        }
        uint32_t gx = (p->col_count + tx - 1u) / tx;
        uint32_t gy = (p->outer_count + ty - 1u) / ty;
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];
        return BM_OK;
    }
    uint32_t b_cols = 16u, tg = 128u;
    fft_pencil_geometry(n, &b_cols, &tg);
    if (!check_fixed_tg(pso, tg, 1u)) {
        return BM_ERR_GPU;
    }
    uint32_t gx = (p->col_count + b_cols - 1u) / b_cols;
    [enc dispatchThreadgroups:MTLSizeMake(gx, p->outer_count, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    return BM_OK;
}

static size_t fft_slab_scratch_bytes(uint32_t dz, uint32_t dy, uint32_t stride_x,
                                     uint32_t *chunk_z_out)
{
    size_t one_slab = (size_t)dy * stride_x * sizeof(bm_cfloat);
    size_t total_b = (size_t)dz * one_slab;
    // Small/medium volumes (<= 32 MiB) stay inside per-partition GPU L2 (4 MiB);
    // larger out-of-L2 volumes (e.g. 256^3 = 128 MiB) step up to 16 MiB SLC
    // chunks to cut serial encoder barriers 4x while staying SLC-resident.
    size_t budget = (total_b > (32u << 20)) ? (16u << 20)
                                            : GRID3D_FFT_L2_SLAB_BUDGET;
    uint32_t cz = (uint32_t)(budget / one_slab);
    if (cz < 1u) cz = 1u;
    if (cz > dz) cz = dz;
    *chunk_z_out = cz;
    return (size_t)cz * one_slab;
}

// Encode XY passes on Z-slabs [z_start, z_end) for C2C (in -> out_tmp) using
// either fused 64x64 single-pass SMEM slab or L2/SLC-chunked X->slab->Y.
static bm_status encode_fft_c2c_xy(const bm_gpu_grid3d *eng,
                                   id<MTLComputeCommandEncoder> enc,
                                   const bm_grid3d_fft_desc *desc,
                                   id<MTLBuffer> in_b, size_t in_off,
                                   id<MTLBuffer> slab_b, id<MTLBuffer> out_b,
                                   size_t out_off, uint32_t z_start,
                                   uint32_t z_end)
{
    if (z_start >= z_end) return BM_OK;
    const grid3d_gpu_cache *c = eng->cache;
    int inv = (desc->dir == BM_GRID3D_FFT_INVERSE);
    uint32_t zcnt = z_end - z_start;
    uint32_t dy = desc->dy, dx = desc->dx;

    if (dx == 64u && dy == 64u &&
        check_fixed_tg(c->fft_xy_slab_64[inv], 512u, 1u)) {
        gpu_fft_slab_params sp = {z_start, zcnt, 1.0f, 0u};
        [enc setComputePipelineState:c->fft_xy_slab_64[inv]];
        [enc setBuffer:in_b offset:in_off atIndex:0];
        [enc setBuffer:out_b offset:out_off atIndex:1];
        [enc setBuffer:c->tw_buf offset:fft_tw_byte_offset(inv, 64u) atIndex:2];
        [enc setBytes:&sp length:sizeof sp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(zcnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
        return BM_OK;
    }

    uint32_t cz = 1u;
    (void)fft_slab_scratch_bytes(zcnt, dy, dx, &cz);
    uint32_t plane = dy * dx;
    for (uint32_t z0 = z_start; z0 < z_end; z0 += cz) {
        uint32_t n_z = (z0 + cz <= z_end) ? cz : (z_end - z0);
        gpu_fft_row_params rp = {
            .count = n_z * dy,
            .in_off_elems = z0 * plane,
            .out_off_elems = 0u,
            .in_stride = dx,
            .out_stride = dx,
            .scale = 1.0f,
        };
        bm_status st = dispatch_fft_row_c2c(c, enc, dx, inv, in_b, in_off,
                                            slab_b, 0u, &rp);
        if (st != BM_OK) return st;

        gpu_fft_pencil_params pp = {
            .outer_count = n_z,
            .col_start = 0u,
            .col_count = dx,
            .in_off_elems = 0u,
            .out_off_elems = z0 * plane,
            .in_row_stride = dx,
            .in_outer_stride = plane,
            .out_row_stride = dx,
            .out_outer_stride = plane,
            .scale = 1.0f,
        };
        st = dispatch_fft_pencil(c, enc, dy, inv, slab_b, 0u, out_b, out_off,
                                 &pp);
        if (st != BM_OK) return st;
    }
    return BM_OK;
}

static bm_status encode_fft_z_range(const bm_gpu_grid3d *eng,
                                    id<MTLComputeCommandEncoder> enc,
                                    uint32_t dz, uint32_t dy, uint32_t stride_x,
                                    int inv, float scale, id<MTLBuffer> in_b,
                                    size_t in_off, id<MTLBuffer> out_b,
                                    size_t out_off, uint32_t x_start,
                                    uint32_t x_end)
{
    if (x_start >= x_end) return BM_OK;
    gpu_fft_pencil_params pp = {
        .outer_count = dy,
        .col_start = x_start,
        .col_count = x_end - x_start,
        .in_off_elems = 0u,
        .out_off_elems = 0u,
        .in_row_stride = dy * stride_x,
        .in_outer_stride = stride_x,
        .out_row_stride = dy * stride_x,
        .out_outer_stride = stride_x,
        .scale = scale,
    };
    return dispatch_fft_pencil(eng->cache, enc, dz, inv, in_b, in_off, out_b,
                               out_off, &pp);
}

// Encode R2C XY passes on Z-slabs [z_start, z_end): real [dz, dy, dx] ->
// complex [dz, dy, dx/2 + 1] via L2-resident slab buffers.
static bm_status encode_fft_r2c_xy(const bm_gpu_grid3d *eng,
                                   id<MTLComputeCommandEncoder> enc,
                                   const bm_grid3d_fft_desc *desc,
                                   id<MTLBuffer> in_b, size_t in_off,
                                   id<MTLBuffer> slab0, id<MTLBuffer> slab1,
                                   id<MTLBuffer> out_b, size_t out_off,
                                   uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) return BM_OK;
    const grid3d_gpu_cache *c = eng->cache;
    uint32_t dy = desc->dy, dx = desc->dx;
    uint32_t m = dx >> 1, hx = m + 1u;
    uint32_t zcnt = z_end - z_start;
    uint32_t cz = 1u;
    (void)fft_slab_scratch_bytes(zcnt, dy, hx, &cz);

    for (uint32_t z0 = z_start; z0 < z_end; z0 += cz) {
        uint32_t n_z = (z0 + cz <= z_end) ? cz : (z_end - z0);
        uint32_t nrows = n_z * dy;
        if (dx == 2u) {
            gpu_fft_row_params rp = {nrows, z0 * dy * 2u, 0u, 2u, 2u, 1.0f};
            id<MTLComputePipelineState> pso = c->fft_r2c_row2;
            uint32_t tg = clamp_tg_1d(pso, 128u);
            [enc setComputePipelineState:pso];
            [enc setBuffer:in_b offset:in_off atIndex:0];
            [enc setBuffer:slab1 offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof rp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((nrows + tg - 1u) / tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        } else {
            // Reinterpret real[n_z, dy, 2*m] as complex[n_z, dy, m]
            gpu_fft_row_params rp = {nrows, z0 * dy * m, 0u, m, m, 1.0f};
            bm_status st = dispatch_fft_row_c2c(c, enc, m, 0, in_b, in_off,
                                                slab0, 0u, &rp);
            if (st != BM_OK) return st;

            gpu_fft_row_params up = {nrows, 0u, 0u, m, hx, 1.0f};
            id<MTLComputePipelineState> upso = c->fft_r2c_unpack;
            uint32_t tx = 16u, ty = 8u;
            if (!check_fixed_tg(upso, tx, ty)) {
                ty = clamp_tg_1d(upso, 128u) / 16u;
                if (ty < 1u) ty = 1u;
            }
            [enc setComputePipelineState:upso];
            [enc setBuffer:slab0 offset:0 atIndex:0];
            [enc setBuffer:slab1 offset:0 atIndex:1];
            [enc setBuffer:c->tw_buf
                    offset:fft_tw_byte_offset(0, dx)
                   atIndex:2];
            [enc setBytes:&up length:sizeof up atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((hx + tx - 1u) / tx,
                                                  (nrows + ty - 1u) / ty, 1u)
                threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];
        }

        gpu_fft_pencil_params pp = {
            .outer_count = n_z,
            .col_start = 0u,
            .col_count = hx,
            .in_off_elems = 0u,
            .out_off_elems = z0 * dy * hx,
            .in_row_stride = hx,
            .in_outer_stride = dy * hx,
            .out_row_stride = hx,
            .out_outer_stride = dy * hx,
            .scale = 1.0f,
        };
        bm_status st =
            dispatch_fft_pencil(c, enc, dy, 0, slab1, 0u, out_b, out_off, &pp);
        if (st != BM_OK) return st;
    }
    return BM_OK;
}

// Encode C2R Y+X passes on Z-slabs [z_start, z_end): complex [dz, dy, dx/2+1]
// -> real [dz, dy, dx] with final scale.
static bm_status encode_fft_c2r_yx(const bm_gpu_grid3d *eng,
                                   id<MTLComputeCommandEncoder> enc,
                                   const bm_grid3d_fft_desc *desc,
                                   id<MTLBuffer> in_b, size_t in_off,
                                   id<MTLBuffer> slab0, id<MTLBuffer> slab1,
                                   id<MTLBuffer> out_b, size_t out_off,
                                   float scale, uint32_t z_start,
                                   uint32_t z_end)
{
    if (z_start >= z_end) return BM_OK;
    const grid3d_gpu_cache *c = eng->cache;
    uint32_t dy = desc->dy, dx = desc->dx;
    uint32_t m = dx >> 1, hx = m + 1u;
    uint32_t zcnt = z_end - z_start;
    uint32_t cz = 1u;
    (void)fft_slab_scratch_bytes(zcnt, dy, hx, &cz);

    for (uint32_t z0 = z_start; z0 < z_end; z0 += cz) {
        uint32_t n_z = (z0 + cz <= z_end) ? cz : (z_end - z0);
        uint32_t nrows = n_z * dy;

        gpu_fft_pencil_params pp = {
            .outer_count = n_z,
            .col_start = 0u,
            .col_count = hx,
            .in_off_elems = z0 * dy * hx,
            .out_off_elems = 0u,
            .in_row_stride = hx,
            .in_outer_stride = dy * hx,
            .out_row_stride = hx,
            .out_outer_stride = dy * hx,
            .scale = 1.0f,
        };
        bm_status st =
            dispatch_fft_pencil(c, enc, dy, 1, in_b, in_off, slab0, 0u, &pp);
        if (st != BM_OK) return st;

        if (dx == 2u) {
            gpu_fft_row_params rp = {nrows, 0u, z0 * dy * 2u, 2u, 2u, scale};
            id<MTLComputePipelineState> pso = c->fft_c2r_row2;
            uint32_t tg = clamp_tg_1d(pso, 128u);
            [enc setComputePipelineState:pso];
            [enc setBuffer:slab0 offset:0 atIndex:0];
            [enc setBuffer:out_b offset:out_off atIndex:1];
            [enc setBytes:&rp length:sizeof rp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((nrows + tg - 1u) / tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        } else {
            gpu_fft_row_params kp = {nrows, 0u, 0u, hx, m, 1.0f};
            id<MTLComputePipelineState> ppso = c->fft_c2r_pack;
            uint32_t tx = 16u, ty = 8u;
            if (!check_fixed_tg(ppso, tx, ty)) {
                ty = clamp_tg_1d(ppso, 128u) / 16u;
                if (ty < 1u) ty = 1u;
            }
            [enc setComputePipelineState:ppso];
            [enc setBuffer:slab0 offset:0 atIndex:0];
            [enc setBuffer:slab1 offset:0 atIndex:1];
            [enc setBuffer:c->tw_buf
                    offset:fft_tw_byte_offset(1, dx)
                   atIndex:2];
            [enc setBytes:&kp length:sizeof kp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((m + tx - 1u) / tx,
                                                  (nrows + ty - 1u) / ty, 1u)
                threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];

            // Inverse M-pt C2C writes directly into real out_b[z0*dy*2m ...]
            gpu_fft_row_params rp = {nrows, 0u, z0 * dy * m, m, m, scale};
            st = dispatch_fft_row_c2c(c, enc, m, 1, slab1, 0u, out_b, out_off,
                                      &rp);
            if (st != BM_OK) return st;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Volumetric Stencil / PDE / Conv GPU Encoders
// ---------------------------------------------------------------------------

static uint32_t choose_z_chunk_ex(uint32_t dz, uint32_t dy, uint32_t dx,
                                  uint32_t bx, uint32_t by, uint32_t outer_mult)
{
    uint64_t xy_tgs = (uint64_t)((dx + bx - 1u) / bx) *
                      (uint64_t)((dy + by - 1u) / by) * (uint64_t)outer_mult;
    uint32_t cz = 32u;
    if (xy_tgs < 128u) cz = 16u;
    if (xy_tgs <= 64u) cz = 8u;
    if (xy_tgs < 16u) cz = 4u;
    if (cz > dz) cz = dz;
    return cz < 1u ? 1u : cz;
}

static uint32_t choose_z_chunk(uint32_t dz, uint32_t dy, uint32_t dx,
                               uint32_t bx, uint32_t by)
{
    return choose_z_chunk_ex(dz, dy, dx, bx, by, 1u);
}

static bm_status encode_stencil7_range(const bm_gpu_grid3d *eng,
                                       id<MTLCommandBuffer> cb,
                                       const bm_grid3d_stencil_desc *desc,
                                       id<MTLBuffer> in_b, size_t in_off,
                                       id<MTLBuffer> out_b, size_t out_off,
                                       const float weights[7], uint32_t z_start,
                                       uint32_t z_end)
{
    if (z_start >= z_end) return BM_OK;
    int use_f4 = ((desc->dx & 3u) == 0u && desc->dx >= 4u &&
                  (in_off & 15u) == 0u && (out_off & 15u) == 0u &&
                  check_fixed_tg(eng->cache->stencil7_zstream_f4, 32u, 8u));
    id<MTLComputePipelineState> pso =
        use_f4 ? eng->cache->stencil7_zstream_f4 : eng->cache->stencil7_zstream;
    if (!check_fixed_tg(pso, 32u, 8u)) return BM_ERR_GPU;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    uint32_t zcnt = z_end - z_start;
    uint32_t bx = use_f4 ? 128u : 32u;
    uint32_t by = use_f4 ? 16u : 8u;
    uint32_t cz = choose_z_chunk(zcnt, desc->dy, desc->dx, bx, by);
    gpu_stencil7_params p;
    memset(&p, 0, sizeof p);
    p.dz = desc->dz;
    p.dy = desc->dy;
    p.dx = desc->dx;
    p.bc = (uint32_t)desc->bc;
    p.z_start = z_start;
    p.z_end = z_end;
    p.z_chunk = cz;
    memcpy(p.w, weights, 7u * sizeof(float));

    [enc setComputePipelineState:pso];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((desc->dx + bx - 1u) / bx,
                                          (desc->dy + by - 1u) / by,
                                          (zcnt + cz - 1u) / cz)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_stencil27_range(const bm_gpu_grid3d *eng,
                                        id<MTLCommandBuffer> cb,
                                        const bm_grid3d_stencil_desc *desc,
                                        id<MTLBuffer> in_b, size_t in_off,
                                        id<MTLBuffer> out_b, size_t out_off,
                                        const float weights[27],
                                        uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) return BM_OK;
    int use_f4 = ((desc->dx & 3u) == 0u && desc->dx >= 128u &&
                  (in_off & 15u) == 0u && (out_off & 15u) == 0u &&
                  check_fixed_tg(eng->cache->stencil27_zstream_f4, 32u, 8u));
    id<MTLComputePipelineState> pso = use_f4 ? eng->cache->stencil27_zstream_f4
                                             : eng->cache->stencil27_zstream;
    if (!check_fixed_tg(pso, 32u, 8u)) return BM_ERR_GPU;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    uint32_t zcnt = z_end - z_start;
    uint32_t bx = use_f4 ? 128u : 32u;
    uint32_t by = use_f4 ? 8u : 16u;
    uint32_t cz = choose_z_chunk(zcnt, desc->dy, desc->dx, bx, by);
    gpu_stencil27_params p;
    memset(&p, 0, sizeof p);
    p.dz = desc->dz;
    p.dy = desc->dy;
    p.dx = desc->dx;
    p.bc = (uint32_t)desc->bc;
    p.z_start = z_start;
    p.z_end = z_end;
    p.z_chunk = cz;
    memcpy(p.w, weights, 27u * sizeof(float));

    [enc setComputePipelineState:pso];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((desc->dx + bx - 1u) / bx,
                                          (desc->dy + by - 1u) / by,
                                          (zcnt + cz - 1u) / cz)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_heat_steps_internal(const bm_gpu_grid3d *eng,
                                            id<MTLCommandBuffer> cb,
                                            BmGrid3dScratch *sc,
                                            const bm_grid3d_heat_desc *desc,
                                            id<MTLBuffer> in_b, size_t in_off,
                                            id<MTLBuffer> out_b, size_t out_off)
{
    const grid3d_gpu_cache *c = eng->cache;
    int allow_tb4 = (desc->dx >= 8u && desc->dy >= 8u && desc->dz >= 8u &&
                     check_fixed_tg(c->heat_tb4, 512u, 1u));
    if (!check_fixed_tg(c->stencil7_zstream, 32u, 8u)) return BM_ERR_GPU;

    // Count total passes so the final pass lands directly in out_b
    uint32_t n4 = allow_tb4 ? (desc->n_steps / 4u) : 0u;
    uint32_t n1 = desc->n_steps - n4 * 4u;
    uint32_t total_passes = n4 + n1;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    float w7[7] = {1.0f - 6.0f * desc->alpha, desc->alpha, desc->alpha,
                   desc->alpha, desc->alpha, desc->alpha, desc->alpha};
    uint32_t cz4 = choose_z_chunk(desc->dz, desc->dy, desc->dx, 24u, 24u);
    uint32_t cz1 = choose_z_chunk(desc->dz, desc->dy, desc->dx, 32u, 8u);

    id<MTLBuffer> cur_in = in_b;
    size_t cur_in_off = in_off;
    id<MTLBuffer> tmp_b = sc != nil ? sc.privBuf0 : nil;

    for (uint32_t pi = 0u; pi < total_passes; pi++) {
        int use_tb4 = (pi < n4);
        int is_last = (pi + 1u == total_passes);
        int want_out = is_last || (((total_passes - 1u - pi) & 1u) == 0u);
        id<MTLBuffer> cur_out = want_out ? out_b : tmp_b;
        size_t cur_out_off = want_out ? out_off : 0u;

        if (use_tb4) {
            gpu_heat_params hp = {desc->dz, desc->dy, desc->dx,
                                  (uint32_t)desc->bc, 0u, desc->dz, cz4, 4u,
                                  desc->alpha, 0u};
            [enc setComputePipelineState:c->heat_tb4];
            [enc setBuffer:cur_in offset:cur_in_off atIndex:0];
            [enc setBuffer:cur_out offset:cur_out_off atIndex:1];
            [enc setBytes:&hp length:sizeof hp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((desc->dx + 23u) / 24u,
                                                  (desc->dy + 23u) / 24u,
                                                  (desc->dz + cz4 - 1u) / cz4)
                threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
        } else {
            gpu_stencil7_params sp;
            memset(&sp, 0, sizeof sp);
            sp.dz = desc->dz;
            sp.dy = desc->dy;
            sp.dx = desc->dx;
            sp.bc = (uint32_t)desc->bc;
            sp.z_start = 0u;
            sp.z_end = desc->dz;
            sp.z_chunk = cz1;
            memcpy(sp.w, w7, sizeof w7);
            [enc setComputePipelineState:c->stencil7_zstream];
            [enc setBuffer:cur_in offset:cur_in_off atIndex:0];
            [enc setBuffer:cur_out offset:cur_out_off atIndex:1];
            [enc setBytes:&sp length:sizeof sp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((desc->dx + 31u) / 32u,
                                                  (desc->dy + 7u) / 8u,
                                                  (desc->dz + cz1 - 1u) / cz1)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
        }
        cur_in = cur_out;
        cur_in_off = cur_out_off;
    }

    [enc endEncoding];
    return BM_OK;
}

static inline int wave_want_tb4(const bm_grid3d_wave_desc *desc,
                                uint32_t z_start, uint32_t z_end)
{
    if (desc->order != BM_GRID3D_WAVE_ORDER2 || desc->dx < 8u ||
        desc->dy < 8u || desc->dz < 8u || z_start != 0u ||
        z_end != desc->dz) {
        return 0;
    }
    // Small BC_ZERO undamped grids (<= 16 MiB) stay inside the 24 MiB SLC,
    // where zero-SMEM zero-barrier float4 TB=1 outruns TB=4's halo overhead;
    // out-of-SLC grids (> 16 MiB) win strongly with 4-step temporal blocking.
    uint64_t vol = (uint64_t)desc->dz * desc->dy * desc->dx;
    if (desc->bc == BM_GRID3D_BC_ZERO && desc->damping == 0.0f &&
        (desc->dx & 3u) == 0u && vol <= 4194304u) {
        return 0;
    }
    return 1;
}

// Padding dx up to a multiple of 4 is what lets a BC_ZERO ORDER2 undamped run
// use the float4 single-step wave kernel; without it those dimensions drop to
// the scalar temporal-blocking tile kernel, which costs 1.7-3.2x across a whole
// run. CLAMP and PERIODIC cannot be padded, because their extra columns would
// need the clamped or wrapped value rather than zero, and a padded grid that
// leaves the SLC-resident regime is no faster than the TB=4 route it already
// takes, so both keep the unpadded path.
static inline uint32_t wave_pad_dx(const bm_grid3d_wave_desc *desc)
{
    if (desc->order != BM_GRID3D_WAVE_ORDER2 ||
        desc->bc != BM_GRID3D_BC_ZERO || desc->damping != 0.0f ||
        desc->pml_width != 0u || desc->dx < 8u || desc->dy < 8u ||
        desc->dz < 8u || (desc->dx & 3u) == 0u) {
        return 0u;
    }
    const uint32_t dxp = desc->dx + ((4u - (desc->dx & 3u)) & 3u);
    if ((uint64_t)desc->dz * desc->dy * dxp > 4194304u) {
        return 0u;
    }
    return dxp;
}

static bm_status ensure_wave_pad_locked(bm_gpu_grid3d *eng, size_t bytes,
                                        int need_op)
{
    const int n = need_op ? 4 : 3;
    for (int i = 0; i < n; i++) {
        if (eng->wave_pad_buf[i] == nil || eng->wave_pad_buf[i].length < bytes) {
            eng->wave_pad_buf[i] =
                [eng->dev newBufferWithLength:bytes
                                      options:MTLResourceStorageModePrivate];
            if (eng->wave_pad_buf[i] == nil) {
                return BM_ERR_METAL;
            }
        }
    }
    return BM_OK;
}

static bm_status encode_wave_steps_internal(
    const bm_gpu_grid3d *eng, id<MTLCommandBuffer> cb, BmGrid3dScratch *sc,
    const bm_grid3d_wave_desc *desc, id<MTLBuffer> up_b, size_t up_off,
    id<MTLBuffer> uc_b, size_t uc_off, id<MTLBuffer> oc_b, size_t oc_off,
    id<MTLBuffer> op_b, size_t op_off, uint32_t z_start, uint32_t z_end,
    uint32_t dx_real)
{
    const grid3d_gpu_cache *c = eng->cache;
    int allow_tb4 =
        (wave_want_tb4(desc, z_start, z_end) &&
         check_fixed_tg(c->wave_tb4, 512u, 1u));
    if (!check_fixed_tg(c->wave_step1, 32u, 8u)) return BM_ERR_GPU;

    uint32_t n4 = allow_tb4 ? (desc->n_steps / 4u) : 0u;
    uint32_t n1 = desc->n_steps - n4 * 4u;
    uint32_t total_passes = n4 + n1;
    uint32_t zcnt = z_end - z_start;
    uint32_t cz4 = choose_z_chunk(zcnt, desc->dy, desc->dx, 24u, 24u);
    if (zcnt >= 64u &&
        ((desc->dx + 23u) / 24u) * ((desc->dy + 23u) / 24u) >= 64u) {
        cz4 = 64u;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> cur_p = up_b;
    size_t cur_p_off = up_off;
    id<MTLBuffer> cur_c = uc_b;
    size_t cur_c_off = uc_off;
    id<MTLBuffer> tmp0 = sc != nil ? sc.privBuf0 : nil;
    id<MTLBuffer> tmp1 = sc != nil ? sc.privBuf1 : nil;
    id<MTLBuffer> tmp2 = sc != nil ? sc.privBuf2 : nil;
    id<MTLBuffer> tmp3 = sc != nil ? sc.privBuf3 : nil;
    id<MTLBuffer> dummy = eng->dummy_buf;

    // For TB=4 passes, alternate strictly between private pairs (tmp0, tmp1)
    // and (tmp2, tmp3) so oc_b and op_b are never touched until is_last.
    for (uint32_t pi = 0u; pi < total_passes; pi++) {
        int use_tb4 = (pi < n4);
        int is_last = (pi + 1u == total_passes);

        if (use_tb4) {
            id<MTLBuffer> dst_c;
            size_t dst_c_off;
            id<MTLBuffer> dst_p;
            size_t dst_p_off;
            uint32_t wr_prev = 1u;
            if (is_last) {
                dst_c = oc_b;
                dst_c_off = oc_off;
                dst_p = op_b != nil ? op_b : dummy;
                dst_p_off = op_b != nil ? op_off : 0u;
                wr_prev = op_b != nil ? 1u : 0u;
            } else if (cur_c == tmp1) {
                dst_p = tmp2;
                dst_p_off = 0u;
                dst_c = tmp3;
                dst_c_off = 0u;
            } else {
                dst_p = tmp0;
                dst_p_off = 0u;
                dst_c = tmp1;
                dst_c_off = 0u;
            }
            gpu_wave_params wp = {
                desc->dz, desc->dy, desc->dx, (uint32_t)desc->bc, z_start,
                z_end, cz4, (uint32_t)desc->order, desc->pml_width, wr_prev,
                4u, dx_real, desc->c2, desc->damping,
            };
            id<MTLComputePipelineState> wpso =
                (desc->bc == BM_GRID3D_BC_ZERO && desc->damping == 0.0f &&
                 check_fixed_tg(c->wave_tb4_zero, 512u, 1u))
                    ? c->wave_tb4_zero
                    : c->wave_tb4;
            [enc setComputePipelineState:wpso];
            [enc setBuffer:cur_p offset:cur_p_off atIndex:0];
            [enc setBuffer:cur_c offset:cur_c_off atIndex:1];
            [enc setBuffer:dst_c offset:dst_c_off atIndex:2];
            [enc setBuffer:dst_p offset:dst_p_off atIndex:3];
            [enc setBytes:&wp length:sizeof wp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((desc->dx + 23u) / 24u,
                                                  (desc->dy + 23u) / 24u,
                                                  (zcnt + cz4 - 1u) / cz4)
                threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
            cur_p = dst_p;
            cur_p_off = dst_p_off;
            cur_c = dst_c;
            cur_c_off = dst_c_off;
        } else {
            id<MTLBuffer> dst_c;
            size_t dst_c_off;
            id<MTLBuffer> dst_p = dummy;
            size_t dst_p_off = 0u;
            uint32_t wr_prev = 0u;
            if (is_last) {
                dst_c = oc_b;
                dst_c_off = oc_off;
                if (op_b != nil) {
                    dst_p = op_b;
                    dst_p_off = op_off;
                    wr_prev = 1u;
                }
            } else if (tmp0 != nil && tmp0 != cur_p && tmp0 != cur_c) {
                dst_c = tmp0;
                dst_c_off = 0u;
            } else if (tmp1 != nil && tmp1 != cur_p && tmp1 != cur_c) {
                dst_c = tmp1;
                dst_c_off = 0u;
            } else {
                dst_c = tmp2;
                dst_c_off = 0u;
            }
            int use_s1_f4 =
                (desc->order == BM_GRID3D_WAVE_ORDER2 &&
                 desc->bc == BM_GRID3D_BC_ZERO && desc->damping == 0.0f &&
                 (desc->dx & 3u) == 0u && desc->dx >= 4u &&
                 (cur_p_off & 15u) == 0u && (cur_c_off & 15u) == 0u &&
                 (dst_c_off & 15u) == 0u && (dst_p_off & 15u) == 0u &&
                 check_fixed_tg(c->wave_step1_o2_f4, 32u, 8u));
            uint32_t bx1 = use_s1_f4 ? 128u : 32u;
            uint32_t by1 = use_s1_f4 ? 16u : 8u;
            uint32_t cz1_use = choose_z_chunk(zcnt, desc->dy, desc->dx, bx1, by1);
            gpu_wave_params wp = {
                desc->dz, desc->dy, desc->dx, (uint32_t)desc->bc, z_start,
                z_end, cz1_use, (uint32_t)desc->order, desc->pml_width, wr_prev,
                1u, dx_real, desc->c2, desc->damping,
            };
            [enc setComputePipelineState:
                     (use_s1_f4 ? (dx_real != 0u ? c->wave_step1_o2_f4p
                                                 : c->wave_step1_o2_f4)
                                : c->wave_step1)];
            [enc setBuffer:cur_p offset:cur_p_off atIndex:0];
            [enc setBuffer:cur_c offset:cur_c_off atIndex:1];
            [enc setBuffer:dst_c offset:dst_c_off atIndex:2];
            [enc setBuffer:dst_p offset:dst_p_off atIndex:3];
            [enc setBytes:&wp length:sizeof wp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((desc->dx + bx1 - 1u) / bx1,
                                                  (desc->dy + by1 - 1u) / by1,
                                                  (zcnt + cz1_use - 1u) / cz1_use)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
            cur_p = cur_c;
            cur_p_off = cur_c_off;
            cur_c = dst_c;
            cur_c_off = dst_c_off;
        }
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sep_conv_range(
    const bm_gpu_grid3d *eng, id<MTLCommandBuffer> cb,
    const bm_grid3d_sep_conv_desc *desc, id<MTLBuffer> in_b, size_t in_off,
    id<MTLBuffer> tmp_b, id<MTLBuffer> out_b, size_t out_off, const float *kz,
    const float *ky, const float *kx, uint32_t z_start, uint32_t z_end,
    int do_xy, int do_z)
{
    if (z_start >= z_end) return BM_OK;
    const grid3d_gpu_cache *c = eng->cache;
    if (!check_fixed_tg(c->sep_conv_xy, 32u, 8u) ||
        !check_fixed_tg(c->sep_conv_z, 32u, 8u)) {
        return BM_ERR_GPU;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    uint32_t zcnt = z_end - z_start;
    uint32_t cz = choose_z_chunk(zcnt, desc->dy, desc->dx, 32u, 8u);
    gpu_sep_params p;
    memset(&p, 0, sizeof p);
    p.channels = desc->channels;
    p.dz = desc->dz;
    p.dy = desc->dy;
    p.dx = desc->dx;
    p.rx = desc->rx;
    p.ry = desc->ry;
    p.rz = desc->rz;
    p.bc = (uint32_t)desc->bc;
    p.z_start = z_start;
    p.z_end = z_end;
    p.z_chunk = cz;
    memcpy(p.kx, kx, (2u * desc->rx + 1u) * sizeof(float));
    memcpy(p.ky, ky, (2u * desc->ry + 1u) * sizeof(float));
    memcpy(p.kz, kz, (2u * desc->rz + 1u) * sizeof(float));

    uint32_t gx = (desc->dx + 31u) / 32u;
    uint32_t gy = (desc->dy + 7u) / 8u;

    if (do_xy) {
        id<MTLBuffer> xy_dst = (desc->rz == 0u) ? out_b : tmp_b;
        size_t xy_dst_off = (desc->rz == 0u) ? out_off : 0u;
        [enc setComputePipelineState:c->sep_conv_xy];
        [enc setBuffer:in_b offset:in_off atIndex:0];
        [enc setBuffer:xy_dst offset:xy_dst_off atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, desc->channels * zcnt)
            threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    }
    if (do_z && desc->rz > 0u) {
        uint32_t nchunks = (zcnt + cz - 1u) / cz;
        [enc setComputePipelineState:c->sep_conv_z];
        [enc setBuffer:tmp_b offset:0 atIndex:0];
        [enc setBuffer:out_b offset:out_off atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, desc->channels * nchunks)
            threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_dw_conv3d_range(
    const bm_gpu_grid3d *eng, id<MTLCommandBuffer> cb,
    const bm_grid3d_dw_conv_desc *desc, id<MTLBuffer> in_b, size_t in_off,
    id<MTLBuffer> w_b, size_t w_off, id<MTLBuffer> b_b, size_t b_off,
    id<MTLBuffer> out_b, size_t out_off, uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) return BM_OK;
    const grid3d_gpu_cache *c = eng->cache;
    int use_k3_f4 = (desc->ksize == 3u && (desc->dx & 3u) == 0u &&
                     desc->dx >= 128u && (in_off & 15u) == 0u &&
                     (out_off & 15u) == 0u &&
                     check_fixed_tg(c->dw_conv3d_k3_f4, 32u, 8u));
    id<MTLComputePipelineState> pso =
        use_k3_f4 ? c->dw_conv3d_k3_f4
                  : ((desc->ksize == 3u) ? c->dw_conv3d_k3 : c->dw_conv3d_k5);
    if (!check_fixed_tg(pso, 32u, 8u)) return BM_ERR_GPU;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    uint32_t zcnt = z_end - z_start;
    uint32_t bx = use_k3_f4 ? 128u : 32u;
    uint32_t by = use_k3_f4 ? 8u : ((desc->ksize == 3u) ? 16u : 8u);
    uint32_t cz = choose_z_chunk_ex(zcnt, desc->dy, desc->dx, bx, by,
                                    desc->batch * desc->channels);
    uint32_t nchunks = (zcnt + cz - 1u) / cz;
    gpu_dw3d_params p = {
        desc->batch, desc->channels, desc->dz, desc->dy, desc->dx, desc->ksize,
        (uint32_t)desc->bc, (uint32_t)desc->act, b_b != nil ? 1u : 0u, z_start,
        z_end, cz,
    };

    [enc setComputePipelineState:pso];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:w_b offset:w_off atIndex:1];
    [enc setBuffer:(b_b != nil ? b_b : eng->dummy_buf)
            offset:(b_b != nil ? b_off : 0u)
           atIndex:2];
    [enc setBuffer:out_b offset:out_off atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((desc->dx + bx - 1u) / bx,
                                          (desc->dy + by - 1u) / by,
                                          desc->batch * desc->channels * nchunks)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Buffer Validation Helpers (Every Active Slot Checked!)
// ---------------------------------------------------------------------------

static bm_status validate_fft_bufs(const bm_gpu_grid3d *eng,
                                   const bm_grid3d_fft_desc *desc, int kind,
                                   void *in_buf, size_t in_off, void *out_buf,
                                   size_t out_off, int *any_priv_out)
{
    if (eng == NULL || in_buf == NULL || out_buf == NULL) return BM_ERR_ARG;
    bm_status st = bm_grid3d_fft_desc_check(desc);
    if (st != BM_OK) return st;
    if (kind == 1 && desc->dir != BM_GRID3D_FFT_FORWARD) return BM_ERR_ARG;
    if (kind == 2 && desc->dir != BM_GRID3D_FFT_INVERSE) return BM_ERR_ARG;

    size_t in_b = (kind == 0) ? bm_grid3d_fft_c2c_bytes(desc)
                              : (kind == 1 ? bm_grid3d_fft_real_bytes(desc)
                                           : bm_grid3d_fft_r2c_bytes(desc));
    size_t out_b = (kind == 0) ? bm_grid3d_fft_c2c_bytes(desc)
                               : (kind == 1 ? bm_grid3d_fft_r2c_bytes(desc)
                                            : bm_grid3d_fft_real_bytes(desc));
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (ib.device != eng->dev || ob.device != eng->dev ||
        !check_range(ib, in_off, in_b, 4u) ||
        !check_range(ob, out_off, out_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (kind == 0) {
        if (bufs_partial_overlap(ib, in_off, in_b, ob, out_off, out_b)) {
            return BM_ERR_ARG;
        }
    } else if (bufs_overlap(ib, in_off, in_b, ob, out_off, out_b)) {
        return BM_ERR_ARG;
    }
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(ib) || is_private_buf(ob);
    }
    return BM_OK;
}

static bm_status validate_two_vol_bufs(const bm_gpu_grid3d *eng, size_t bytes,
                                       void *in_buf, size_t in_off,
                                       void *out_buf, size_t out_off,
                                       int *any_priv_out)
{
    if (eng == NULL || in_buf == NULL || out_buf == NULL) return BM_ERR_ARG;
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (ib.device != eng->dev || ob.device != eng->dev ||
        !check_range(ib, in_off, bytes, 4u) ||
        !check_range(ob, out_off, bytes, 4u) ||
        bufs_overlap(ib, in_off, bytes, ob, out_off, bytes)) {
        return BM_ERR_ARG;
    }
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(ib) || is_private_buf(ob);
    }
    return BM_OK;
}

static bm_status validate_wave_bufs(const bm_gpu_grid3d *eng,
                                    const bm_grid3d_wave_desc *desc,
                                    void *up_buf, size_t up_off, void *uc_buf,
                                    size_t uc_off, void *oc_buf, size_t oc_off,
                                    void *op_buf, size_t op_off,
                                    int *any_priv_out)
{
    if (eng == NULL || up_buf == NULL || uc_buf == NULL || oc_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_grid3d_wave_desc_check(desc);
    if (st != BM_OK) return st;
    size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
    id<MTLBuffer> up = (__bridge id<MTLBuffer>)up_buf;
    id<MTLBuffer> uc = (__bridge id<MTLBuffer>)uc_buf;
    id<MTLBuffer> oc = (__bridge id<MTLBuffer>)oc_buf;
    id<MTLBuffer> op = (__bridge id<MTLBuffer>)op_buf;
    if (up.device != eng->dev || uc.device != eng->dev ||
        oc.device != eng->dev || (op != nil && op.device != eng->dev) ||
        !check_range(up, up_off, bytes, 4u) ||
        !check_range(uc, uc_off, bytes, 4u) ||
        !check_range(oc, oc_off, bytes, 4u) ||
        (op != nil && !check_range(op, op_off, bytes, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(up, up_off, bytes, oc, oc_off, bytes) ||
        bufs_overlap(uc, uc_off, bytes, oc, oc_off, bytes) ||
        (op != nil &&
         (bufs_overlap(up, up_off, bytes, op, op_off, bytes) ||
          bufs_overlap(uc, uc_off, bytes, op, op_off, bytes) ||
          bufs_overlap(oc, oc_off, bytes, op, op_off, bytes)))) {
        return BM_ERR_ARG;
    }
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(up) || is_private_buf(uc) ||
                        is_private_buf(oc) || (op != nil && is_private_buf(op));
    }
    return BM_OK;
}

static bm_status validate_dw3d_bufs(const bm_gpu_grid3d *eng,
                                    const bm_grid3d_dw_conv_desc *desc,
                                    void *in_buf, size_t in_off, void *w_buf,
                                    size_t w_off, void *b_buf, size_t b_off,
                                    void *out_buf, size_t out_off,
                                    int *any_priv_out)
{
    if (eng == NULL || in_buf == NULL || w_buf == NULL || out_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_grid3d_dw_conv_desc_check(desc);
    if (st != BM_OK) return st;
    size_t io_b = (size_t)desc->batch * desc->channels * desc->dz * desc->dy *
                  desc->dx * sizeof(float);
    size_t w_b = (size_t)desc->channels * desc->ksize * desc->ksize *
                 desc->ksize * sizeof(float);
    size_t b_b = (size_t)desc->channels * sizeof(float);
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)w_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (ib.device != eng->dev || wb.device != eng->dev ||
        ob.device != eng->dev || (bb != nil && bb.device != eng->dev) ||
        !check_range(ib, in_off, io_b, 4u) ||
        !check_range(wb, w_off, w_b, 4u) ||
        !check_range(ob, out_off, io_b, 4u) ||
        (bb != nil && !check_range(bb, b_off, b_b, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ib, in_off, io_b, ob, out_off, io_b) ||
        bufs_overlap(wb, w_off, w_b, ob, out_off, io_b) ||
        (bb != nil && bufs_overlap(bb, b_off, b_b, ob, out_off, io_b))) {
        return BM_ERR_ARG;
    }
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(ib) || is_private_buf(wb) ||
                        is_private_buf(ob) || (bb != nil && is_private_buf(bb));
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable *_encode APIs (Per-Slot MTLSharedEvent Scratch Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_grid3d_fft_c2c_encode(bm_gpu_grid3d *eng, void *command_buffer,
                                       const bm_grid3d_fft_desc *desc,
                                       void *in_buf, size_t in_off,
                                       void *out_buf, size_t out_off)
{
    @autoreleasepool {
        if (command_buffer == NULL) return BM_ERR_ARG;
        bm_status st = validate_fft_bufs(eng, desc, 0, in_buf, in_off, out_buf,
                                         out_off, NULL);
        if (st != BM_OK) return st;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) return BM_ERR_ARG;

        size_t vol_b = bm_grid3d_fft_c2c_bytes(desc);
        uint32_t cz = 1u;
        size_t slab_b = fft_slab_scratch_bytes(desc->dz, desc->dy, desc->dx, &cz);
        BmGrid3dScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                         bytes0:vol_b
                                                         bytes1:0u
                                                         bytes2:0u
                                                         bytes3:0u
                                                      slabBytes:slab_b];
        if (sc == nil) return BM_ERR_METAL;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [eng->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        float scale =
            desc->scale == BM_GRID3D_FFT_SCALE_INV_N
                ? (float)(1.0 / ((double)desc->dz * desc->dy * desc->dx))
                : 1.0f;
        int inv = (desc->dir == BM_GRID3D_FFT_INVERSE);
        st = encode_fft_c2c_xy(eng, enc, desc, (__bridge id<MTLBuffer>)in_buf,
                               in_off, sc.privSlab, sc.privBuf0, 0u, 0u,
                               desc->dz);
        if (st == BM_OK) {
            st = encode_fft_z_range(eng, enc, desc->dz, desc->dy, desc->dx, inv,
                                    scale, sc.privBuf0, 0u,
                                    (__bridge id<MTLBuffer>)out_buf, out_off,
                                    0u, desc->dx);
        }
        [enc endEncoding];
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_grid3d_fft_r2c_encode(bm_gpu_grid3d *eng, void *command_buffer,
                                       const bm_grid3d_fft_desc *desc,
                                       void *in_buf, size_t in_off,
                                       void *out_buf, size_t out_off)
{
    @autoreleasepool {
        if (command_buffer == NULL) return BM_ERR_ARG;
        bm_status st = validate_fft_bufs(eng, desc, 1, in_buf, in_off, out_buf,
                                         out_off, NULL);
        if (st != BM_OK) return st;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) return BM_ERR_ARG;

        uint32_t hx = desc->dx / 2u + 1u;
        size_t r2c_b = bm_grid3d_fft_r2c_bytes(desc);
        uint32_t cz = 1u;
        size_t slab_b = fft_slab_scratch_bytes(desc->dz, desc->dy, hx, &cz);
        BmGrid3dScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                         bytes0:r2c_b
                                                         bytes1:slab_b
                                                         bytes2:0u
                                                         bytes3:0u
                                                      slabBytes:slab_b];
        if (sc == nil) return BM_ERR_METAL;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [eng->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        float scale =
            desc->scale == BM_GRID3D_FFT_SCALE_INV_N
                ? (float)(1.0 / ((double)desc->dz * desc->dy * desc->dx))
                : 1.0f;
        st = encode_fft_r2c_xy(eng, enc, desc, (__bridge id<MTLBuffer>)in_buf,
                               in_off, sc.privBuf1, sc.privSlab, sc.privBuf0,
                               0u, 0u, desc->dz);
        if (st == BM_OK) {
            st = encode_fft_z_range(eng, enc, desc->dz, desc->dy, hx, 0, scale,
                                    sc.privBuf0, 0u,
                                    (__bridge id<MTLBuffer>)out_buf, out_off,
                                    0u, hx);
        }
        [enc endEncoding];
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_grid3d_fft_c2r_encode(bm_gpu_grid3d *eng, void *command_buffer,
                                       const bm_grid3d_fft_desc *desc,
                                       void *in_buf, size_t in_off,
                                       void *out_buf, size_t out_off)
{
    @autoreleasepool {
        if (command_buffer == NULL) return BM_ERR_ARG;
        bm_status st = validate_fft_bufs(eng, desc, 2, in_buf, in_off, out_buf,
                                         out_off, NULL);
        if (st != BM_OK) return st;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) return BM_ERR_ARG;

        uint32_t hx = desc->dx / 2u + 1u;
        size_t r2c_b = bm_grid3d_fft_r2c_bytes(desc);
        uint32_t cz = 1u;
        size_t slab_b = fft_slab_scratch_bytes(desc->dz, desc->dy, hx, &cz);
        BmGrid3dScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                         bytes0:r2c_b
                                                         bytes1:slab_b
                                                         bytes2:0u
                                                         bytes3:0u
                                                      slabBytes:slab_b];
        if (sc == nil) return BM_ERR_METAL;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [eng->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        float scale =
            desc->scale == BM_GRID3D_FFT_SCALE_INV_N
                ? (float)(1.0 / ((double)desc->dz * desc->dy * desc->dx))
                : 1.0f;
        st = encode_fft_z_range(eng, enc, desc->dz, desc->dy, hx, 1, 1.0f,
                                (__bridge id<MTLBuffer>)in_buf, in_off,
                                sc.privBuf0, 0u, 0u, hx);
        if (st == BM_OK) {
            st = encode_fft_c2r_yx(eng, enc, desc, sc.privBuf0, 0u, sc.privBuf1,
                                   sc.privSlab, (__bridge id<MTLBuffer>)out_buf,
                                   out_off, scale, 0u, desc->dz);
        }
        [enc endEncoding];
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_grid3d_stencil7_encode(bm_gpu_grid3d *eng,
                                        void *command_buffer,
                                        const bm_grid3d_stencil_desc *desc,
                                        void *in_buf, size_t in_off,
                                        void *out_buf, size_t out_off,
                                        const float weights[7])
{
    @autoreleasepool {
        if (command_buffer == NULL || weights == NULL) return BM_ERR_ARG;
        bm_status st = bm_grid3d_stencil_desc_check(desc);
        if (st != BM_OK) return st;
        for (int i = 0; i < 7; i++) {
            if (!isfinite(weights[i])) return BM_ERR_RANGE;
        }
        size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
        st = validate_two_vol_bufs(eng, bytes, in_buf, in_off, out_buf, out_off,
                                   NULL);
        if (st != BM_OK) return st;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) return BM_ERR_ARG;
        return encode_stencil7_range(eng, cb, desc,
                                     (__bridge id<MTLBuffer>)in_buf, in_off,
                                     (__bridge id<MTLBuffer>)out_buf, out_off,
                                     weights, 0u, desc->dz);
    }
}

bm_status bm_gpu_grid3d_stencil27_encode(bm_gpu_grid3d *eng,
                                         void *command_buffer,
                                         const bm_grid3d_stencil_desc *desc,
                                         void *in_buf, size_t in_off,
                                         void *out_buf, size_t out_off,
                                         const float weights[27])
{
    @autoreleasepool {
        if (command_buffer == NULL || weights == NULL) return BM_ERR_ARG;
        bm_status st = bm_grid3d_stencil_desc_check(desc);
        if (st != BM_OK) return st;
        for (int i = 0; i < 27; i++) {
            if (!isfinite(weights[i])) return BM_ERR_RANGE;
        }
        size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
        st = validate_two_vol_bufs(eng, bytes, in_buf, in_off, out_buf, out_off,
                                   NULL);
        if (st != BM_OK) return st;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) return BM_ERR_ARG;
        return encode_stencil27_range(eng, cb, desc,
                                      (__bridge id<MTLBuffer>)in_buf, in_off,
                                      (__bridge id<MTLBuffer>)out_buf, out_off,
                                      weights, 0u, desc->dz);
    }
}

bm_status bm_gpu_grid3d_heat_steps_encode(bm_gpu_grid3d *eng,
                                          void *command_buffer,
                                          const bm_grid3d_heat_desc *desc,
                                          void *in_buf, size_t in_off,
                                          void *out_buf, size_t out_off)
{
    @autoreleasepool {
        if (command_buffer == NULL) return BM_ERR_ARG;
        bm_status st = bm_grid3d_heat_desc_check(desc);
        if (st != BM_OK) return st;
        size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
        st = validate_two_vol_bufs(eng, bytes, in_buf, in_off, out_buf, out_off,
                                   NULL);
        if (st != BM_OK) return st;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) return BM_ERR_ARG;

        int allow_tb4 = (desc->dx >= 8u && desc->dy >= 8u && desc->dz >= 8u);
        uint32_t np = allow_tb4 ? (desc->n_steps / 4u + desc->n_steps % 4u)
                                : desc->n_steps;
        if (np <= 1u) {
            return encode_heat_steps_internal(
                eng, cb, nil, desc, (__bridge id<MTLBuffer>)in_buf, in_off,
                (__bridge id<MTLBuffer>)out_buf, out_off);
        }
        BmGrid3dScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                         bytes0:bytes
                                                         bytes1:0u
                                                         bytes2:0u
                                                         bytes3:0u
                                                      slabBytes:0u];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_heat_steps_internal(eng, cb, sc, desc,
                                        (__bridge id<MTLBuffer>)in_buf, in_off,
                                        (__bridge id<MTLBuffer>)out_buf, out_off);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_grid3d_wave_steps_encode(
    bm_gpu_grid3d *eng, void *command_buffer, const bm_grid3d_wave_desc *desc,
    void *u_prev_buf, size_t u_prev_off, void *u_curr_buf, size_t u_curr_off,
    void *u_out_curr_buf, size_t u_out_curr_off, void *u_out_prev_buf,
    size_t u_out_prev_off)
{
    @autoreleasepool {
        if (command_buffer == NULL) return BM_ERR_ARG;
        bm_status st = validate_wave_bufs(
            eng, desc, u_prev_buf, u_prev_off, u_curr_buf, u_curr_off,
            u_out_curr_buf, u_out_curr_off, u_out_prev_buf, u_out_prev_off,
            NULL);
        if (st != BM_OK) return st;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) return BM_ERR_ARG;

        size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
        int allow_tb4 = wave_want_tb4(desc, 0u, desc->dz);
        uint32_t np = allow_tb4 ? (desc->n_steps / 4u + desc->n_steps % 4u)
                                : desc->n_steps;
        if (np <= 1u) {
            return encode_wave_steps_internal(
                eng, cb, nil, desc, (__bridge id<MTLBuffer>)u_prev_buf,
                u_prev_off, (__bridge id<MTLBuffer>)u_curr_buf, u_curr_off,
                (__bridge id<MTLBuffer>)u_out_curr_buf, u_out_curr_off,
                (__bridge id<MTLBuffer>)u_out_prev_buf, u_out_prev_off, 0u,
                desc->dz, 0u);
        }
        size_t b2 = (np >= 3u) ? bytes : 0u;
        size_t b3 = (allow_tb4 && (desc->n_steps / 4u) >= 2u && np >= 3u)
                        ? bytes
                        : 0u;
        BmGrid3dScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                         bytes0:bytes
                                                         bytes1:bytes
                                                         bytes2:b2
                                                         bytes3:b3
                                                      slabBytes:0u];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_wave_steps_internal(
            eng, cb, sc, desc, (__bridge id<MTLBuffer>)u_prev_buf, u_prev_off,
            (__bridge id<MTLBuffer>)u_curr_buf, u_curr_off,
            (__bridge id<MTLBuffer>)u_out_curr_buf, u_out_curr_off,
            (__bridge id<MTLBuffer>)u_out_prev_buf, u_out_prev_off, 0u,
            desc->dz, 0u);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_grid3d_sep_conv_encode(bm_gpu_grid3d *eng,
                                        void *command_buffer,
                                        const bm_grid3d_sep_conv_desc *desc,
                                        void *in_buf, size_t in_off,
                                        void *out_buf, size_t out_off,
                                        const float *kz, const float *ky,
                                        const float *kx)
{
    @autoreleasepool {
        if (command_buffer == NULL || kz == NULL || ky == NULL || kx == NULL) {
            return BM_ERR_ARG;
        }
        bm_status st = bm_grid3d_sep_conv_desc_check(desc);
        if (st != BM_OK) return st;
        for (uint32_t i = 0u; i < 2u * desc->rz + 1u; i++) {
            if (!isfinite(kz[i])) return BM_ERR_RANGE;
        }
        for (uint32_t i = 0u; i < 2u * desc->ry + 1u; i++) {
            if (!isfinite(ky[i])) return BM_ERR_RANGE;
        }
        for (uint32_t i = 0u; i < 2u * desc->rx + 1u; i++) {
            if (!isfinite(kx[i])) return BM_ERR_RANGE;
        }
        size_t bytes = (size_t)desc->channels * desc->dz * desc->dy * desc->dx *
                       sizeof(float);
        st = validate_two_vol_bufs(eng, bytes, in_buf, in_off, out_buf, out_off,
                                   NULL);
        if (st != BM_OK) return st;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) return BM_ERR_ARG;

        if (desc->rz == 0u) {
            return encode_sep_conv_range(
                eng, cb, desc, (__bridge id<MTLBuffer>)in_buf, in_off, nil,
                (__bridge id<MTLBuffer>)out_buf, out_off, kz, ky, kx, 0u,
                desc->dz, 1, 0);
        }
        BmGrid3dScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                         bytes0:bytes
                                                         bytes1:0u
                                                         bytes2:0u
                                                         bytes3:0u
                                                      slabBytes:0u];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_sep_conv_range(eng, cb, desc,
                                   (__bridge id<MTLBuffer>)in_buf, in_off,
                                   sc.privBuf0, (__bridge id<MTLBuffer>)out_buf,
                                   out_off, kz, ky, kx, 0u, desc->dz, 1, 1);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_grid3d_dw_conv3d_encode(
    bm_gpu_grid3d *eng, void *command_buffer,
    const bm_grid3d_dw_conv_desc *desc, void *in_buf, size_t in_off,
    void *weights_buf, size_t weights_off, void *bias_buf, size_t bias_off,
    void *out_buf, size_t out_off)
{
    @autoreleasepool {
        if (command_buffer == NULL) return BM_ERR_ARG;
        bm_status st = validate_dw3d_bufs(
            eng, desc, in_buf, in_off, weights_buf, weights_off, bias_buf,
            bias_off, out_buf, out_off, NULL);
        if (st != BM_OK) return st;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) return BM_ERR_ARG;
        return encode_dw_conv3d_range(
            eng, cb, desc, (__bridge id<MTLBuffer>)in_buf, in_off,
            (__bridge id<MTLBuffer>)weights_buf, weights_off,
            (__bridge id<MTLBuffer>)bias_buf, bias_off,
            (__bridge id<MTLBuffer>)out_buf, out_off, 0u, desc->dz);
    }
}

// ---------------------------------------------------------------------------
// Public Blocking APIs (AUTO / GPU / CPU / HETERO + Strict Private Guards)
// ---------------------------------------------------------------------------

static bm_grid3d_mode resolve_mode(bm_grid3d_mode mode, int any_priv,
                                   int can_hetero, int auto_prefers_cpu)
{
    if (mode == BM_GRID3D_GPU) return BM_GRID3D_GPU;
    if (mode == BM_GRID3D_CPU) return BM_GRID3D_CPU;
    if (mode == BM_GRID3D_HETERO) {
        return can_hetero ? BM_GRID3D_HETERO : BM_GRID3D_GPU;
    }
    if (any_priv) return BM_GRID3D_GPU;
    return auto_prefers_cpu ? BM_GRID3D_CPU : BM_GRID3D_GPU;
}

static bm_status run_fft_blocking(bm_gpu_grid3d *eng,
                                  const bm_grid3d_fft_desc *desc, int kind,
                                  void *in_buf, void *out_buf,
                                  double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_fft_bufs(eng, desc, kind, in_buf, 0u, out_buf,
                                         0u, &any_priv);
        if (st != BM_OK) return st;
        if ((eng->mode == BM_GRID3D_CPU || eng->mode == BM_GRID3D_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        uint64_t vol = (uint64_t)desc->dz * desc->dy * desc->dx;
        uint32_t hx = (kind == 0) ? desc->dx : (desc->dx / 2u + 1u);
        size_t xy_plane_b =
            (kind == 2) ? ((size_t)desc->dy * desc->dx * sizeof(float))
                        : ((size_t)desc->dy * hx * sizeof(bm_cfloat));
        uint32_t z_step = cacheline_step_u32(xy_plane_b);
        int can_xy_hetero = (desc->dz >= 2u * z_step);
        int can_z_hetero = (kind == 0 && desc->dx >= 32u);
        int can_hetero = can_xy_hetero || can_z_hetero;
        bm_grid3d_mode eff =
            resolve_mode(eng->mode, any_priv, can_hetero, vol <= 32768u);

        if (eff == BM_GRID3D_CPU) {
            if (kind == 0) {
                return bm_cpu_grid3d_fft_c2c(desc, (const bm_cfloat *)ib.contents,
                                             (bm_cfloat *)ob.contents, 0u);
            }
            if (kind == 1) {
                return bm_cpu_grid3d_fft_r2c(desc, (const float *)ib.contents,
                                             (bm_cfloat *)ob.contents, 0u);
            }
            return bm_cpu_grid3d_fft_c2r(desc, (const bm_cfloat *)ib.contents,
                                         (float *)ob.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        size_t mid_b = (kind == 0) ? bm_grid3d_fft_c2c_bytes(desc)
                                   : bm_grid3d_fft_r2c_bytes(desc);
        uint32_t cz = 1u;
        size_t slab_b = fft_slab_scratch_bytes(desc->dz, desc->dy, hx, &cz);
        float scale = desc->scale == BM_GRID3D_FFT_SCALE_INV_N
                          ? (float)(1.0 / (double)vol)
                          : 1.0f;
        int inv = (desc->dir == BM_GRID3D_FFT_INVERSE);

        if (eff == BM_GRID3D_GPU) {
            st = ensure_exec_scratch_locked(
                eng, mid_b, kind == 0 ? 0u : slab_b, 0u, 0u, slab_b);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            BmGrid3dScratch *sc = eng->exec_scratch;
            if (kind == 0) {
                st = encode_fft_c2c_xy(eng, enc, desc, ib, 0u, sc.privSlab,
                                       sc.privBuf0, 0u, 0u, desc->dz);
                if (st == BM_OK) {
                    st = encode_fft_z_range(eng, enc, desc->dz, desc->dy,
                                            desc->dx, inv, scale, sc.privBuf0,
                                            0u, ob, 0u, 0u, desc->dx);
                }
            } else if (kind == 1) {
                st = encode_fft_r2c_xy(eng, enc, desc, ib, 0u, sc.privBuf1,
                                       sc.privSlab, sc.privBuf0, 0u, 0u,
                                       desc->dz);
                if (st == BM_OK) {
                    st = encode_fft_z_range(eng, enc, desc->dz, desc->dy, hx, 0,
                                            scale, sc.privBuf0, 0u, ob, 0u, 0u,
                                            hx);
                }
            } else {
                st = encode_fft_z_range(eng, enc, desc->dz, desc->dy, hx, 1,
                                        1.0f, ib, 0u, sc.privBuf0, 0u, 0u, hx);
                if (st == BM_OK) {
                    st = encode_fft_c2r_yx(eng, enc, desc, sc.privBuf0, 0u,
                                           sc.privBuf1, sc.privSlab, ob, 0u,
                                           scale, 0u, desc->dz);
                }
            }
            [enc endEncoding];
            if (st == BM_OK) st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_GRID3D_HETERO: 128B-disjoint Z-slab split for XY and (for C2C with
        // dx >= 32) 128B-disjoint X-column split for Z, cal_wait on calls 0..3.
        st = ensure_exec_scratch_locked(eng, 0u, kind == 0 ? 0u : slab_b, 0u,
                                        0u, slab_b);
        if (st == BM_OK) st = ensure_hetero_shared_locked(eng, mid_b, 0u, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        id<MTLBuffer> tmp_shared = eng->hetero_shared0;
        BmGrid3dScratch *sc = eng->exec_scratch;
        uint64_t key = ((uint64_t)desc->dz << 36) ^ ((uint64_t)desc->dy << 20) ^
                       ((uint64_t)desc->dx << 4) ^ (uint64_t)kind;
        uint32_t gz = can_xy_hetero
                          ? choose_split(eng, 0, key, desc->dz, vol, z_step)
                          : desc->dz;
        uint32_t gx = can_z_hetero ? choose_split(eng, 1, key, hx, vol, 16u) : hx;

        if (kind == 0 || kind == 1) {
            // Stage 1: XY split on 128B-aligned Z-slabs [0, gz) GPU / [gz, dz) CPU
            id<MTLCommandBuffer> cb1 = [eng->queue commandBuffer];
            if (cb1 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
            if (enc1 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = (kind == 0)
                     ? encode_fft_c2c_xy(eng, enc1, desc, ib, 0u, sc.privSlab,
                                         tmp_shared, 0u, 0u, gz)
                     : encode_fft_r2c_xy(eng, enc1, desc, ib, 0u, sc.privBuf1,
                                         sc.privSlab, tmp_shared, 0u, 0u, gz);
            [enc1 endEncoding];
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            if (!can_xy_hetero) {
                double stage_ns = 0.0;
                st = commit_and_wait_locked(eng, cb1,
                                            gpu_ns_out ? &stage_ns : NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                if (gpu_ns_out != NULL) *gpu_ns_out += stage_ns;
            } else {
                int wts1 = want_hetero_cal_wait(eng, 0, gpu_ns_out);
                uint64_t sig1 = 0u, t_c1 = bm_cpu_now_ns();
                if (wts1) {
                    [cb1 commit];
                } else {
                    sig1 = ++eng->signal;
                    [cb1 encodeSignalEvent:eng->event value:sig1];
                    [cb1 commit];
                }
                uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst1 = bm_cpu_grid3d_fft_xy_slabs(
                    desc, ib.contents, tmp_shared.contents, kind, 1.0f, gz,
                    desc->dz, 0u);
                uint64_t tc1 = bm_cpu_now_ns();
                bm_status gst1 = BM_OK;
                if (wts1) {
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted)
                        gst1 = BM_ERR_GPU;
                } else {
                    gst1 = wait_event_spin(eng, cb1, sig1);
                }
                uint64_t tw1 = bm_cpu_now_ns();
                if (gst1 != BM_OK || cst1 != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return gst1 != BM_OK ? gst1 : cst1;
                }
                record_hetero_timing(eng, 0, key, desc->dz, vol, gz,
                                     desc->dz - gz, wts1, cb1, t_c1, tc0, tc1,
                                     tw1, gpu_ns_out);
            }

            // Stage 2: Z split on 128B-aligned X-columns (C2C dx>=32) or GPU-only
            id<MTLCommandBuffer> cb2 = [eng->queue commandBuffer];
            if (cb2 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            if (enc2 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_fft_z_range(eng, enc2, desc->dz, desc->dy, hx, inv,
                                    scale, tmp_shared, 0u, ob, 0u, 0u, gx);
            [enc2 endEncoding];
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            if (!can_z_hetero) {
                double stage_ns = 0.0;
                st = commit_and_wait_locked(eng, cb2,
                                            gpu_ns_out ? &stage_ns : NULL);
                if (st == BM_OK && gpu_ns_out != NULL) *gpu_ns_out += stage_ns;
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            int wts2 = want_hetero_cal_wait(eng, 1, gpu_ns_out);
            uint64_t sig2 = 0u, t_c2 = bm_cpu_now_ns();
            if (wts2) {
                [cb2 commit];
            } else {
                sig2 = ++eng->signal;
                [cb2 encodeSignalEvent:eng->event value:sig2];
                [cb2 commit];
            }
            uint64_t t2c0 = bm_cpu_now_ns();
            bm_status cst2 = bm_cpu_grid3d_fft_z_cols(
                (const bm_cfloat *)tmp_shared.contents,
                (bm_cfloat *)ob.contents, desc->dz, desc->dy, hx, inv, scale,
                gx, hx, 0u);
            uint64_t t2c1 = bm_cpu_now_ns();
            bm_status gst2 = BM_OK;
            if (wts2) {
                [cb2 waitUntilCompleted];
                if (cb2.status != MTLCommandBufferStatusCompleted)
                    gst2 = BM_ERR_GPU;
            } else {
                gst2 = wait_event_spin(eng, cb2, sig2);
            }
            uint64_t tw2 = bm_cpu_now_ns();
            if (gst2 == BM_OK && cst2 == BM_OK) {
                record_hetero_timing(eng, 1, key, hx, vol, gx, hx - gx, wts2,
                                     cb2, t_c2, t2c0, t2c1, tw2, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return gst2 != BM_OK ? gst2 : cst2;
        } else {
            // C2R: Stage 1 Z-pass on GPU (hx is odd -> rows are never 128B
            // aligned), Stage 2 YX split on 128B-aligned Z-slabs
            id<MTLCommandBuffer> cb1 = [eng->queue commandBuffer];
            if (cb1 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
            if (enc1 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_fft_z_range(eng, enc1, desc->dz, desc->dy, hx, 1, 1.0f,
                                    ib, 0u, tmp_shared, 0u, 0u, hx);
            [enc1 endEncoding];
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            double stage1_ns = 0.0;
            st = commit_and_wait_locked(eng, cb1,
                                        gpu_ns_out ? &stage1_ns : NULL);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            if (gpu_ns_out != NULL) *gpu_ns_out += stage1_ns;

            id<MTLCommandBuffer> cb2 = [eng->queue commandBuffer];
            if (cb2 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            if (enc2 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_fft_c2r_yx(eng, enc2, desc, tmp_shared, 0u, sc.privBuf1,
                                   sc.privSlab, ob, 0u, scale, 0u, gz);
            [enc2 endEncoding];
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            int wts2 = want_hetero_cal_wait(eng, 0, gpu_ns_out);
            uint64_t sig2 = 0u, t_c2 = bm_cpu_now_ns();
            if (wts2) {
                [cb2 commit];
            } else {
                sig2 = ++eng->signal;
                [cb2 encodeSignalEvent:eng->event value:sig2];
                [cb2 commit];
            }
            uint64_t t2c0 = bm_cpu_now_ns();
            bm_status cst2 = bm_cpu_grid3d_fft_xy_slabs(
                desc, tmp_shared.contents, ob.contents, 2, scale, gz, desc->dz,
                0u);
            uint64_t t2c1 = bm_cpu_now_ns();
            bm_status gst2 = BM_OK;
            if (wts2) {
                [cb2 waitUntilCompleted];
                if (cb2.status != MTLCommandBufferStatusCompleted)
                    gst2 = BM_ERR_GPU;
            } else {
                gst2 = wait_event_spin(eng, cb2, sig2);
            }
            uint64_t tw2 = bm_cpu_now_ns();
            if (gst2 == BM_OK && cst2 == BM_OK) {
                record_hetero_timing(eng, 0, key, desc->dz, vol, gz,
                                     desc->dz - gz, wts2, cb2, t_c2, t2c0, t2c1,
                                     tw2, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return gst2 != BM_OK ? gst2 : cst2;
        }
    }
}

bm_status bm_gpu_grid3d_fft_c2c(bm_gpu_grid3d *eng,
                                const bm_grid3d_fft_desc *desc, void *in_buf,
                                void *out_buf, double *gpu_ns_out)
{
    return run_fft_blocking(eng, desc, 0, in_buf, out_buf, gpu_ns_out);
}

bm_status bm_gpu_grid3d_fft_r2c(bm_gpu_grid3d *eng,
                                const bm_grid3d_fft_desc *desc, void *in_buf,
                                void *out_buf, double *gpu_ns_out)
{
    return run_fft_blocking(eng, desc, 1, in_buf, out_buf, gpu_ns_out);
}

bm_status bm_gpu_grid3d_fft_c2r(bm_gpu_grid3d *eng,
                                const bm_grid3d_fft_desc *desc, void *in_buf,
                                void *out_buf, double *gpu_ns_out)
{
    return run_fft_blocking(eng, desc, 2, in_buf, out_buf, gpu_ns_out);
}

bm_status bm_gpu_grid3d_stencil7(bm_gpu_grid3d *eng,
                                 const bm_grid3d_stencil_desc *desc,
                                 void *in_buf, void *out_buf,
                                 const float weights[7], double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    @autoreleasepool {
        if (weights == NULL) return BM_ERR_ARG;
        bm_status st = bm_grid3d_stencil_desc_check(desc);
        if (st != BM_OK) return st;
        for (int i = 0; i < 7; i++) {
            if (!isfinite(weights[i])) return BM_ERR_RANGE;
        }
        size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
        int any_priv = 0;
        st = validate_two_vol_bufs(eng, bytes, in_buf, 0u, out_buf, 0u,
                                   &any_priv);
        if (st != BM_OK) return st;
        if ((eng->mode == BM_GRID3D_CPU || eng->mode == BM_GRID3D_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        uint64_t vol = (uint64_t)desc->dz * desc->dy * desc->dx;
        uint32_t z_step =
            cacheline_step_u32((size_t)desc->dy * desc->dx * sizeof(float));
        bm_grid3d_mode eff = resolve_mode(
            eng->mode, any_priv, desc->dz >= 2u * z_step, vol <= 65536u);
        if (eff == BM_GRID3D_CPU) {
            return bm_cpu_grid3d_stencil7(desc, (const float *)ib.contents,
                                          (float *)ob.contents, weights, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (eff == BM_GRID3D_GPU) {
            st = encode_stencil7_range(eng, cb, desc, ib, 0u, ob, 0u, weights,
                                       0u, desc->dz);
            if (st == BM_OK) st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_GRID3D_HETERO: 128B-disjoint Z-slab split [0, gz) GPU / [gz, dz) CPU
        uint64_t key = ((uint64_t)desc->dz << 36) ^ ((uint64_t)desc->dy << 18) ^
                       (uint64_t)desc->dx;
        uint32_t gz = choose_split(eng, 2, key, desc->dz, vol, z_step);
        st = encode_stencil7_range(eng, cb, desc, ib, 0u, ob, 0u, weights, 0u,
                                   gz);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int wts = want_hetero_cal_wait(eng, 2, gpu_ns_out);
        uint64_t sig = 0u, t_commit = bm_cpu_now_ns();
        if (wts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        uint64_t tc0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_grid3d_stencil7_zrange(
            desc, (const float *)ib.contents, (float *)ob.contents, weights, gz,
            desc->dz, 0u);
        uint64_t tc1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (wts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
        } else {
            gst = wait_event_spin(eng, cb, sig);
        }
        uint64_t tw = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 2, key, desc->dz, vol, gz, desc->dz - gz,
                                 wts, cb, t_commit, tc0, tc1, tw, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_grid3d_stencil27(bm_gpu_grid3d *eng,
                                  const bm_grid3d_stencil_desc *desc,
                                  void *in_buf, void *out_buf,
                                  const float weights[27], double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    @autoreleasepool {
        if (weights == NULL) return BM_ERR_ARG;
        bm_status st = bm_grid3d_stencil_desc_check(desc);
        if (st != BM_OK) return st;
        for (int i = 0; i < 27; i++) {
            if (!isfinite(weights[i])) return BM_ERR_RANGE;
        }
        size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
        int any_priv = 0;
        st = validate_two_vol_bufs(eng, bytes, in_buf, 0u, out_buf, 0u,
                                   &any_priv);
        if (st != BM_OK) return st;
        if ((eng->mode == BM_GRID3D_CPU || eng->mode == BM_GRID3D_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        uint64_t vol = (uint64_t)desc->dz * desc->dy * desc->dx;
        uint32_t z_step =
            cacheline_step_u32((size_t)desc->dy * desc->dx * sizeof(float));
        bm_grid3d_mode eff = resolve_mode(
            eng->mode, any_priv, desc->dz >= 2u * z_step, vol <= 32768u);
        if (eff == BM_GRID3D_CPU) {
            return bm_cpu_grid3d_stencil27(desc, (const float *)ib.contents,
                                           (float *)ob.contents, weights, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (eff == BM_GRID3D_GPU) {
            st = encode_stencil27_range(eng, cb, desc, ib, 0u, ob, 0u, weights,
                                        0u, desc->dz);
            if (st == BM_OK) st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = ((uint64_t)desc->dz << 36) ^ ((uint64_t)desc->dy << 18) ^
                       (uint64_t)desc->dx;
        uint32_t gz = choose_split(eng, 3, key, desc->dz, vol, z_step);
        st = encode_stencil27_range(eng, cb, desc, ib, 0u, ob, 0u, weights, 0u,
                                    gz);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int wts = want_hetero_cal_wait(eng, 3, gpu_ns_out);
        uint64_t sig = 0u, t_commit = bm_cpu_now_ns();
        if (wts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        uint64_t tc0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_grid3d_stencil27_zrange(
            desc, (const float *)ib.contents, (float *)ob.contents, weights, gz,
            desc->dz, 0u);
        uint64_t tc1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (wts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
        } else {
            gst = wait_event_spin(eng, cb, sig);
        }
        uint64_t tw = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 3, key, desc->dz, vol, gz, desc->dz - gz,
                                 wts, cb, t_commit, tc0, tc1, tw, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_grid3d_heat_steps(bm_gpu_grid3d *eng,
                                   const bm_grid3d_heat_desc *desc,
                                   void *in_buf, void *out_buf,
                                   double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    @autoreleasepool {
        bm_status st = bm_grid3d_heat_desc_check(desc);
        if (st != BM_OK) return st;
        size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
        int any_priv = 0;
        st = validate_two_vol_bufs(eng, bytes, in_buf, 0u, out_buf, 0u,
                                   &any_priv);
        if (st != BM_OK) return st;
        if ((eng->mode == BM_GRID3D_CPU || eng->mode == BM_GRID3D_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        uint64_t vol = (uint64_t)desc->dz * desc->dy * desc->dx;
        uint32_t z_step =
            cacheline_step_u32((size_t)desc->dy * desc->dx * sizeof(float));
        bm_grid3d_mode eff = resolve_mode(
            eng->mode, any_priv, desc->dz >= 2u * z_step, vol <= 32768u);
        if (eff == BM_GRID3D_CPU) {
            return bm_cpu_grid3d_heat_steps(desc, (const float *)ib.contents,
                                            (float *)ob.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_GRID3D_GPU) {
            int allow_tb4 = (desc->dx >= 8u && desc->dy >= 8u && desc->dz >= 8u);
            uint32_t np = allow_tb4 ? (desc->n_steps / 4u + desc->n_steps % 4u)
                                    : desc->n_steps;
            if (np > 1u) {
                st = ensure_exec_scratch_locked(eng, bytes, 0u, 0u, 0u, 0u);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
            }
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_heat_steps_internal(
                eng, cb, np > 1u ? eng->exec_scratch : nil, desc, ib, 0u, ob,
                0u);
            if (st == BM_OK) st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_GRID3D_HETERO: 128B-disjoint Z-slab split per step, cal_wait 0..3
        if (desc->n_steps > 1u) {
            st = ensure_hetero_shared_locked(eng, bytes, 0u, 0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
        }
        bm_grid3d_stencil_desc sd = {desc->dz, desc->dy, desc->dx, desc->bc};
        float w7[7] = {1.0f - 6.0f * desc->alpha, desc->alpha, desc->alpha,
                       desc->alpha, desc->alpha, desc->alpha, desc->alpha};
        uint64_t key = ((uint64_t)desc->dz << 36) ^ ((uint64_t)desc->dy << 18) ^
                       (uint64_t)desc->dx;
        id<MTLBuffer> cur_in = ib;
        id<MTLBuffer> cur_out = (desc->n_steps & 1u) ? ob : eng->hetero_shared0;
        for (uint32_t s = 0u; s < desc->n_steps; s++) {
            uint32_t gz = choose_split(eng, 4, key, desc->dz, vol, z_step);
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_stencil7_range(eng, cb, &sd, cur_in, 0u, cur_out, 0u,
                                       w7, 0u, gz);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            int wts = want_hetero_cal_wait(eng, 4, gpu_ns_out);
            uint64_t sig = 0u, t_commit = bm_cpu_now_ns();
            if (wts) {
                [cb commit];
            } else {
                sig = ++eng->signal;
                [cb encodeSignalEvent:eng->event value:sig];
                [cb commit];
            }
            uint64_t tc0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_grid3d_heat_step_zrange(
                desc->dz, desc->dy, desc->dx, desc->bc, desc->alpha,
                (const float *)cur_in.contents, (float *)cur_out.contents, gz,
                desc->dz, 0u);
            uint64_t tc1 = bm_cpu_now_ns();
            bm_status gst = BM_OK;
            if (wts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted)
                    gst = BM_ERR_GPU;
            } else {
                gst = wait_event_spin(eng, cb, sig);
            }
            uint64_t tw = bm_cpu_now_ns();
            if (gst != BM_OK || cst != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }
            record_hetero_timing(eng, 4, key, desc->dz, vol, gz, desc->dz - gz,
                                 wts, cb, t_commit, tc0, tc1, tw, gpu_ns_out);
            cur_in = cur_out;
            cur_out = (cur_out == ob) ? eng->hetero_shared0 : ob;
        }
        pthread_mutex_unlock(&eng->lock);
        return BM_OK;
    }
}

bm_status bm_gpu_grid3d_wave_steps(bm_gpu_grid3d *eng,
                                   const bm_grid3d_wave_desc *desc,
                                   void *u_prev_buf, void *u_curr_buf,
                                   void *u_out_curr_buf, void *u_out_prev_buf,
                                   double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_wave_bufs(eng, desc, u_prev_buf, 0u, u_curr_buf,
                                          0u, u_out_curr_buf, 0u,
                                          u_out_prev_buf, 0u, &any_priv);
        if (st != BM_OK) return st;
        if ((eng->mode == BM_GRID3D_CPU || eng->mode == BM_GRID3D_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> up = (__bridge id<MTLBuffer>)u_prev_buf;
        id<MTLBuffer> uc = (__bridge id<MTLBuffer>)u_curr_buf;
        id<MTLBuffer> oc = (__bridge id<MTLBuffer>)u_out_curr_buf;
        id<MTLBuffer> op = (__bridge id<MTLBuffer>)u_out_prev_buf;
        size_t bytes = (size_t)desc->dz * desc->dy * desc->dx * sizeof(float);
        uint64_t vol = (uint64_t)desc->dz * desc->dy * desc->dx;
        uint32_t z_step =
            cacheline_step_u32((size_t)desc->dy * desc->dx * sizeof(float));
        bm_grid3d_mode eff = resolve_mode(
            eng->mode, any_priv, desc->dz >= 2u * z_step, vol <= 32768u);
        if (eff == BM_GRID3D_CPU) {
            return bm_cpu_grid3d_wave_steps(
                desc, (const float *)up.contents, (const float *)uc.contents,
                (float *)oc.contents, op != nil ? (float *)op.contents : NULL,
                0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_GRID3D_GPU) {
            const uint32_t dxp = wave_pad_dx(desc);
            if (dxp != 0u) {
                bm_grid3d_wave_desc pd = *desc;
                pd.dx = dxp;
                const size_t pbytes =
                    (size_t)pd.dz * pd.dy * dxp * sizeof(float);
                const int need_op = (op != nil);
                st = ensure_wave_pad_locked(eng, pbytes, need_op);
                if (st == BM_OK) {
                    st = ensure_exec_scratch_locked(
                        eng, pbytes, pbytes, pd.n_steps >= 3u ? pbytes : 0u, 0u,
                        0u);
                }
                id<MTLCommandBuffer> pcb =
                    (st == BM_OK) ? [eng->queue commandBuffer] : nil;
                if (st == BM_OK && pcb == nil) {
                    st = BM_ERR_METAL;
                }
                if (st == BM_OK) {
                    gpu_pad_x_p pp = {desc->dx, desc->dy, desc->dz, dxp};
                    const MTLSize in_tg = MTLSizeMake(
                        (dxp + 63u) / 64u, desc->dy, desc->dz);
                    const MTLSize th = MTLSizeMake(64u, 1u, 1u);
                    id<MTLComputeCommandEncoder> pe =
                        [pcb computeCommandEncoder];
                    if (pe == nil) {
                        st = BM_ERR_METAL;
                    } else {
                        [pe setComputePipelineState:
                                eng->cache->wave_pad_x_in];
                        [pe setBytes:&pp length:sizeof pp atIndex:2];
                        [pe setBuffer:up offset:0u atIndex:0];
                        [pe setBuffer:eng->wave_pad_buf[0] offset:0u atIndex:1];
                        [pe dispatchThreadgroups:in_tg
                            threadsPerThreadgroup:th];
                        [pe setBuffer:uc offset:0u atIndex:0];
                        [pe setBuffer:eng->wave_pad_buf[1] offset:0u atIndex:1];
                        [pe dispatchThreadgroups:in_tg
                            threadsPerThreadgroup:th];
                        [pe endEncoding];
                    }
                }
                if (st == BM_OK) {
                    st = encode_wave_steps_internal(
                        eng, pcb, eng->exec_scratch, &pd, eng->wave_pad_buf[0],
                        0u, eng->wave_pad_buf[1], 0u, eng->wave_pad_buf[2], 0u,
                        need_op ? eng->wave_pad_buf[3] : nil, 0u, 0u, pd.dz,
                        desc->dx);
                }
                if (st == BM_OK) {
                    gpu_pad_x_p pp = {desc->dx, desc->dy, desc->dz, dxp};
                    const MTLSize out_tg = MTLSizeMake(
                        (desc->dx + 63u) / 64u, desc->dy, desc->dz);
                    const MTLSize th = MTLSizeMake(64u, 1u, 1u);
                    id<MTLComputeCommandEncoder> pe =
                        [pcb computeCommandEncoder];
                    if (pe == nil) {
                        st = BM_ERR_METAL;
                    } else {
                        [pe setComputePipelineState:
                                eng->cache->wave_pad_x_out];
                        [pe setBytes:&pp length:sizeof pp atIndex:2];
                        [pe setBuffer:eng->wave_pad_buf[2] offset:0u atIndex:0];
                        [pe setBuffer:oc offset:0u atIndex:1];
                        [pe dispatchThreadgroups:out_tg
                            threadsPerThreadgroup:th];
                        if (need_op) {
                            [pe setBuffer:eng->wave_pad_buf[3]
                                    offset:0u atIndex:0];
                            [pe setBuffer:op offset:0u atIndex:1];
                            [pe dispatchThreadgroups:out_tg
                                threadsPerThreadgroup:th];
                        }
                        [pe endEncoding];
                    }
                }
                if (st == BM_OK) {
                    st = commit_and_wait_locked(eng, pcb, gpu_ns_out);
                }
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            int allow_tb4 = wave_want_tb4(desc, 0u, desc->dz);
            uint32_t np = allow_tb4 ? (desc->n_steps / 4u + desc->n_steps % 4u)
                                    : desc->n_steps;
            if (np > 1u) {
                size_t b2 = (np >= 3u) ? bytes : 0u;
                size_t b3 =
                    (allow_tb4 && (desc->n_steps / 4u) >= 2u && np >= 3u)
                        ? bytes
                        : 0u;
                st = ensure_exec_scratch_locked(eng, bytes, bytes, b2, b3, 0u);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
            }
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_wave_steps_internal(
                eng, cb, np > 1u ? eng->exec_scratch : nil, desc, up, 0u, uc,
                0u, oc, 0u, op, 0u, 0u, desc->dz, 0u);
            if (st == BM_OK) st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_GRID3D_HETERO: Z-slab split per step with cal_wait on calls 0..3
        {
            size_t hb0 = (desc->n_steps >= 3u || (desc->n_steps == 2u && op == nil))
                             ? bytes
                             : 0u;
            size_t hb1 = (desc->n_steps >= 4u || (desc->n_steps == 3u && op == nil))
                             ? bytes
                             : 0u;
            size_t hb2 = (desc->n_steps >= 5u || (desc->n_steps == 4u && op == nil))
                             ? bytes
                             : 0u;
            if (hb0 > 0u) {
                st = ensure_hetero_shared_locked(eng, hb0, hb1, hb2);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
            }
        }
        uint64_t key = ((uint64_t)desc->dz << 36) ^ ((uint64_t)desc->dy << 18) ^
                       (uint64_t)desc->dx ^ ((uint64_t)desc->order << 58);
        bm_grid3d_wave_desc step1_d = *desc;
        step1_d.n_steps = 1u;

        id<MTLBuffer> cur_p = up, cur_c = uc;
        id<MTLBuffer> ring[3] = {eng->hetero_shared0, eng->hetero_shared1,
                                 eng->hetero_shared2};
        for (uint32_t s = 0u; s < desc->n_steps; s++) {
            id<MTLBuffer> dst;
            if (s + 1u == desc->n_steps) {
                dst = oc;
            } else if (s + 2u == desc->n_steps && op != nil) {
                dst = op;
            } else {
                dst = ring[s % 3u];
            }
            uint32_t gz = choose_split(eng, 5, key, desc->dz, vol, z_step);
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_wave_steps_internal(eng, cb, nil, &step1_d, cur_p, 0u,
                                            cur_c, 0u, dst, 0u, nil, 0u, 0u,
                                            gz, 0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            int wts = want_hetero_cal_wait(eng, 5, gpu_ns_out);
            uint64_t sig = 0u, t_commit = bm_cpu_now_ns();
            if (wts) {
                [cb commit];
            } else {
                sig = ++eng->signal;
                [cb encodeSignalEvent:eng->event value:sig];
                [cb commit];
            }
            uint64_t tc0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_grid3d_wave_step_zrange(
                &step1_d, (const float *)cur_p.contents,
                (const float *)cur_c.contents, (float *)dst.contents, gz,
                desc->dz, 0u);
            uint64_t tc1 = bm_cpu_now_ns();
            bm_status gst = BM_OK;
            if (wts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted)
                    gst = BM_ERR_GPU;
            } else {
                gst = wait_event_spin(eng, cb, sig);
            }
            uint64_t tw = bm_cpu_now_ns();
            if (gst != BM_OK || cst != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }
            record_hetero_timing(eng, 5, key, desc->dz, vol, gz, desc->dz - gz,
                                 wts, cb, t_commit, tc0, tc1, tw, gpu_ns_out);
            cur_p = cur_c;
            cur_c = dst;
        }
        if (op != nil && cur_p != op) {
            memcpy(op.contents, cur_p.contents, bytes);
        }
        pthread_mutex_unlock(&eng->lock);
        return BM_OK;
    }
}

bm_status bm_gpu_grid3d_sep_conv(bm_gpu_grid3d *eng,
                                 const bm_grid3d_sep_conv_desc *desc,
                                 void *in_buf, void *out_buf, const float *kz,
                                 const float *ky, const float *kx,
                                 double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    @autoreleasepool {
        if (kz == NULL || ky == NULL || kx == NULL) return BM_ERR_ARG;
        bm_status st = bm_grid3d_sep_conv_desc_check(desc);
        if (st != BM_OK) return st;
        for (uint32_t i = 0u; i < 2u * desc->rz + 1u; i++) {
            if (!isfinite(kz[i])) return BM_ERR_RANGE;
        }
        for (uint32_t i = 0u; i < 2u * desc->ry + 1u; i++) {
            if (!isfinite(ky[i])) return BM_ERR_RANGE;
        }
        for (uint32_t i = 0u; i < 2u * desc->rx + 1u; i++) {
            if (!isfinite(kx[i])) return BM_ERR_RANGE;
        }
        size_t bytes = (size_t)desc->channels * desc->dz * desc->dy * desc->dx *
                       sizeof(float);
        int any_priv = 0;
        st = validate_two_vol_bufs(eng, bytes, in_buf, 0u, out_buf, 0u,
                                   &any_priv);
        if (st != BM_OK) return st;
        if ((eng->mode == BM_GRID3D_CPU || eng->mode == BM_GRID3D_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        uint64_t vol = (uint64_t)desc->channels * desc->dz * desc->dy * desc->dx;
        size_t plane_b = (size_t)desc->dy * desc->dx * sizeof(float);
        size_t ch_vol_b = (size_t)desc->dz * plane_b;
        uint32_t z_step = cacheline_step_u32(plane_b);
        int can_hetero = (desc->dz >= 2u * z_step) &&
                         (desc->channels == 1u || (ch_vol_b & 127u) == 0u);
        bm_grid3d_mode eff =
            resolve_mode(eng->mode, any_priv, can_hetero, vol <= 32768u);
        if (eff == BM_GRID3D_CPU) {
            return bm_cpu_grid3d_sep_conv(desc, (const float *)ib.contents,
                                          (float *)ob.contents, kz, ky, kx, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_GRID3D_GPU) {
            if (desc->rz > 0u) {
                st = ensure_exec_scratch_locked(eng, bytes, 0u, 0u, 0u, 0u);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
            }
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_sep_conv_range(
                eng, cb, desc, ib, 0u,
                desc->rz > 0u ? eng->exec_scratch.privBuf0 : nil, ob, 0u, kz,
                ky, kx, 0u, desc->dz, 1, desc->rz > 0u ? 1 : 0);
            if (st == BM_OK) st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_GRID3D_HETERO: 128B-disjoint Z-slab split for XY, then Z pass
        if (desc->rz > 0u) {
            st = ensure_hetero_shared_locked(eng, bytes, 0u, 0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
        }
        uint64_t key = ((uint64_t)desc->channels << 44) ^
                       ((uint64_t)desc->dz << 28) ^ ((uint64_t)desc->dy << 14) ^
                       (uint64_t)desc->dx;
        uint32_t gz = choose_split(eng, 6, key, desc->dz, vol, z_step);
        id<MTLBuffer> xy_dst = desc->rz > 0u ? eng->hetero_shared0 : ob;

        id<MTLCommandBuffer> cb1 = [eng->queue commandBuffer];
        if (cb1 == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_sep_conv_range(eng, cb1, desc, ib, 0u, xy_dst, ob, 0u, kz,
                                   ky, kx, 0u, gz, 1, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int wts = want_hetero_cal_wait(eng, 6, gpu_ns_out);
        uint64_t sig = 0u, t_commit = bm_cpu_now_ns();
        if (wts) {
            [cb1 commit];
        } else {
            sig = ++eng->signal;
            [cb1 encodeSignalEvent:eng->event value:sig];
            [cb1 commit];
        }
        uint64_t tc0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_grid3d_sep_conv_xy_zrange(
            desc, (const float *)ib.contents, (float *)xy_dst.contents, ky, kx,
            gz, desc->dz, 0u);
        if (cst == BM_OK && desc->rz == 0u && kz[0] != 1.0f) {
            cst = bm_cpu_grid3d_sep_conv_z_zrange(
                desc, (const float *)xy_dst.contents, (float *)xy_dst.contents,
                kz, gz, desc->dz, 0u);
        }
        uint64_t tc1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (wts) {
            [cb1 waitUntilCompleted];
            if (cb1.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
        } else {
            gst = wait_event_spin(eng, cb1, sig);
        }
        uint64_t tw = bm_cpu_now_ns();
        if (gst != BM_OK || cst != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return gst != BM_OK ? gst : cst;
        }
        record_hetero_timing(eng, 6, key, desc->dz, vol, gz, desc->dz - gz, wts,
                             cb1, t_commit, tc0, tc1, tw, gpu_ns_out);

        if (desc->rz > 0u) {
            id<MTLCommandBuffer> cb2 = [eng->queue commandBuffer];
            if (cb2 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_sep_conv_range(eng, cb2, desc, ib, 0u, xy_dst, ob, 0u,
                                       kz, ky, kx, 0u, gz, 0, 1);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            int wts2 = want_hetero_cal_wait(eng, 6, gpu_ns_out);
            uint64_t sig2 = 0u, t_c2 = bm_cpu_now_ns();
            if (wts2) {
                [cb2 commit];
            } else {
                sig2 = ++eng->signal;
                [cb2 encodeSignalEvent:eng->event value:sig2];
                [cb2 commit];
            }
            uint64_t t2c0 = bm_cpu_now_ns();
            bm_status cst2 = bm_cpu_grid3d_sep_conv_z_zrange(
                desc, (const float *)xy_dst.contents, (float *)ob.contents, kz,
                gz, desc->dz, 0u);
            uint64_t t2c1 = bm_cpu_now_ns();
            bm_status gst2 = BM_OK;
            if (wts2) {
                [cb2 waitUntilCompleted];
                if (cb2.status != MTLCommandBufferStatusCompleted)
                    gst2 = BM_ERR_GPU;
            } else {
                gst2 = wait_event_spin(eng, cb2, sig2);
            }
            uint64_t tw2 = bm_cpu_now_ns();
            if (gst2 == BM_OK && cst2 == BM_OK) {
                record_hetero_timing(eng, 6, key, desc->dz, vol, gz,
                                     desc->dz - gz, wts2, cb2, t_c2, t2c0, t2c1,
                                     tw2, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return gst2 != BM_OK ? gst2 : cst2;
        }
        pthread_mutex_unlock(&eng->lock);
        return BM_OK;
    }
}

bm_status bm_gpu_grid3d_dw_conv3d(bm_gpu_grid3d *eng,
                                  const bm_grid3d_dw_conv_desc *desc,
                                  void *in_buf, void *weights_buf,
                                  void *bias_buf, void *out_buf,
                                  double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_dw3d_bufs(eng, desc, in_buf, 0u, weights_buf,
                                          0u, bias_buf, 0u, out_buf, 0u,
                                          &any_priv);
        if (st != BM_OK) return st;
        if ((eng->mode == BM_GRID3D_CPU || eng->mode == BM_GRID3D_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)weights_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bias_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        uint64_t vol = (uint64_t)desc->batch * desc->channels * desc->dz *
                       desc->dy * desc->dx;
        size_t plane_b = (size_t)desc->dy * desc->dx * sizeof(float);
        size_t ch_vol_b = (size_t)desc->dz * plane_b;
        uint32_t z_step = cacheline_step_u32(plane_b);
        uint64_t bc_n = (uint64_t)desc->batch * desc->channels;
        int can_hetero = (desc->dz >= 2u * z_step) &&
                         (bc_n == 1u || (ch_vol_b & 127u) == 0u);
        bm_grid3d_mode eff =
            resolve_mode(eng->mode, any_priv, can_hetero, vol <= 32768u);
        if (eff == BM_GRID3D_CPU) {
            return bm_cpu_grid3d_dw_conv3d(
                desc, (const float *)ib.contents, (const float *)wb.contents,
                bb != nil ? (const float *)bb.contents : NULL,
                (float *)ob.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (eff == BM_GRID3D_GPU) {
            st = encode_dw_conv3d_range(eng, cb, desc, ib, 0u, wb, 0u, bb, 0u,
                                        ob, 0u, 0u, desc->dz);
            if (st == BM_OK) st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = ((uint64_t)desc->channels << 40) ^
                       ((uint64_t)desc->dz << 26) ^ ((uint64_t)desc->dy << 13) ^
                       (uint64_t)desc->dx ^ ((uint64_t)desc->ksize << 60);
        uint32_t gz = choose_split(eng, 7, key, desc->dz, vol, z_step);
        st = encode_dw_conv3d_range(eng, cb, desc, ib, 0u, wb, 0u, bb, 0u, ob,
                                    0u, 0u, gz);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int wts = want_hetero_cal_wait(eng, 7, gpu_ns_out);
        uint64_t sig = 0u, t_commit = bm_cpu_now_ns();
        if (wts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        uint64_t tc0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_grid3d_dw_conv3d_zrange(
            desc, (const float *)ib.contents, (const float *)wb.contents,
            bb != nil ? (const float *)bb.contents : NULL, (float *)ob.contents,
            gz, desc->dz, 0u);
        uint64_t tc1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (wts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
        } else {
            gst = wait_event_spin(eng, cb, sig);
        }
        uint64_t tw = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 7, key, desc->dz, vol, gz, desc->dz - gz,
                                 wts, cb, t_commit, tc0, tc1, tw, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}
