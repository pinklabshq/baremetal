// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <baremetal/tensor.h>
#include <baremetal/timing.h>

// Hidden CPU slice entry points defined in src/cpu_tensor.c for whole-machine
// zero-copy unified-memory concurrent GPU + CPU execution.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_permute_slice_f32(const bm_tensor_permute_desc *desc,
                                const float *in, float *out,
                                uint32_t out0_start, uint32_t out0_end,
                                uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_permute_slice_f16(const bm_tensor_permute_desc *desc,
                                const uint16_t *in, uint16_t *out,
                                uint32_t out0_start, uint32_t out0_end,
                                uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_permute_slice_f64(const bm_tensor_permute_desc *desc,
                                const double *in, double *out,
                                uint32_t out0_start, uint32_t out0_end,
                                uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_bmm_range_f32(const bm_tensor_bmm_desc *desc, const float *a,
                            const float *b, float *c, uint32_t b_start,
                            uint32_t b_end, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_bmm_range_f16(const bm_tensor_bmm_desc *desc, const uint16_t *a,
                            const uint16_t *b, uint16_t *c, uint32_t b_start,
                            uint32_t b_end, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_bmm_rows_f32(const bm_tensor_bmm_desc *desc, const float *a,
                           const float *b, float *c, uint32_t m_start,
                           uint32_t m_end, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_bmm_rows_f16(const bm_tensor_bmm_desc *desc, const uint16_t *a,
                           const uint16_t *b, uint16_t *c, uint32_t m_start,
                           uint32_t m_end, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_ttm_range_f32(const bm_tensor_ttm_desc *desc, const float *x,
                            const float *u, float *y, uint32_t o_start,
                            uint32_t o_end, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_mttkrp_range_f32(const bm_tensor_mttkrp_desc *desc,
                               const float *x, const float *f1, const float *f2,
                               float *out, uint32_t r_start, uint32_t r_end,
                               uint32_t threads);

#define TENSOR_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define TENSOR_HETERO_RATE_WEIGHT 0.5
#define TENSOR_HETERO_SNAP_RATIO 1.35
#define TENSOR_HETERO_OH_CAP_NS 2000000ull
#define TENSOR_HETERO_HYSTERESIS 0.015
#define TENSOR_HETERO_MIN_FRAC 0.15
#define TENSOR_HETERO_MAX_FRAC 0.96
#define TENSOR_HETERO_CAL_CALLS 4u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_buf_range(id<MTLBuffer> buf, id<MTLDevice> dev,
                                  size_t off, size_t need, size_t align)
{
    if (buf == nil || buf.device != dev || (off % align) != 0u) {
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

static inline int pso_supports_tg(id<MTLComputePipelineState> pso,
                                  uint32_t want)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= want;
}

static inline uint32_t clamp_tg(id<MTLComputePipelineState> pso, uint32_t want)
{
    const uint32_t lim = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    uint32_t tg = want < lim ? want : lim;
    return tg < 1u ? 1u : tg;
}

static inline uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static inline uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline uint64_t hash_u64(uint64_t h, uint64_t v)
{
    return (h * 1315423911ull) ^ v;
}

static inline uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline uint64_t cacheline_step_u64(uint64_t row_bytes)
{
    const uint64_t r = row_bytes & 127ull;
    if (r == 0ull) {
        return 1ull;
    }
    return 128ull / gcd_u64(r, 128ull);
}

// Strict 128B cache-line disjoint aligned split: returns g in [align, max_gpu]
// where both g and max_gpu are exact multiples of align, and total - g >= align
// (or 0 when total < 2 * align or frac <= 0).
static inline uint64_t hetero_aligned_split_u64(uint64_t total, uint64_t align,
                                                double frac)
{
    if (frac <= 0.0) {
        return 0ull;
    }
    if (align == 0ull) {
        align = 1ull;
    }
    if (total < 2ull * align) {
        return 0ull;
    }
    const uint64_t max_gpu = ((total - align) / align) * align;
    if (max_gpu < align) {
        return 0ull;
    }
    double raw = floor((double)total * frac + 0.5);
    if (raw < (double)align) {
        raw = (double)align;
    }
    uint64_t g = (uint64_t)raw;
    g = ((g + align / 2ull) / align) * align;
    if (g < align) {
        g = align;
    }
    if (g > max_gpu) {
        g = max_gpu;
    }
    return g;
}

// ---------------------------------------------------------------------------
// Shared Host / Metal MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_perm_copy_p {
    uint64_t count;
} gpu_perm_copy_p;

typedef struct gpu_perm_bhtd_p {
    uint64_t in_base;
    uint64_t out_base;
    uint64_t outer_b;
    uint32_t T;
    uint32_t H;
    uint32_t D;
    uint32_t row_threads;
    uint32_t tile_t;
    uint32_t tile_h;
    uint64_t is_t;
    uint64_t is_h;
    uint64_t os_t;
    uint64_t os_h;
    uint32_t outer_ndim;
    uint32_t aligned_vec;
    uint64_t oshape[8];
    uint64_t oistr[8];
    uint64_t oostr[8];
} gpu_perm_bhtd_p;

typedef struct gpu_perm_mat2d_p {
    uint64_t in_base;
    uint64_t out_base;
    uint64_t outer_b;
    uint32_t o_rows;
    uint32_t o_cols;
    uint64_t in_col_str;
    uint64_t out_row_str;
    uint32_t outer_ndim;
    uint32_t pad0;
    uint64_t oshape[8];
    uint64_t oistr[8];
    uint64_t oostr[8];
} gpu_perm_mat2d_p;

typedef struct gpu_perm_gen_p {
    uint64_t in_base;
    uint64_t out_base;
    uint64_t total;
    uint32_t ndim;
    uint32_t pad0;
    uint64_t shape[8];
    uint64_t istr[8];
    uint64_t ostr[8];
} gpu_perm_gen_p;

typedef struct gpu_bmm_p {
    uint32_t batch;
    uint32_t b_start;
    uint32_t m_start;
    uint32_t m_rows;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t trans_a;
    uint32_t trans_b;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t tiles_m;
    uint32_t tiles_n;
    uint32_t swizzle;
    uint32_t b_div; // 0 or 1: normal batch; >1: semi-batch A index = b / b_div
    uint64_t stride_a;
    uint64_t stride_b;
    uint64_t stride_c;
    float alpha;
    float beta;
} gpu_bmm_p;

typedef struct gpu_axpby_p {
    uint64_t n;
    float beta;
    uint32_t pad0;
} gpu_axpby_p;

typedef struct gpu_mttkrp_p {
    uint32_t d0;
    uint32_t d1;
    uint32_t d2;
    uint32_t rank;
    uint32_t r_start;
    uint32_t r_end;
    uint32_t j_splits;
    uint32_t pad0;
} gpu_mttkrp_p;

// ---------------------------------------------------------------------------
// Metal Shader Library 1: N-D Permute (FP32, FP16, FP64) & Helper
// ---------------------------------------------------------------------------

static NSString *tensor_perm_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct PermCopyP { ulong count; };\n"
        "struct PermBhtdP {\n"
        "    ulong in_base, out_base, outer_b;\n"
        "    uint T, H, D, row_threads, tile_t, tile_h;\n"
        "    ulong is_t, is_h, os_t, os_h;\n"
        "    uint outer_ndim, aligned_vec;\n"
        "    ulong oshape[8], oistr[8], oostr[8];\n"
        "};\n"
        "struct PermMat2dP {\n"
        "    ulong in_base, out_base, outer_b;\n"
        "    uint o_rows, o_cols;\n"
        "    ulong in_col_str, out_row_str;\n"
        "    uint outer_ndim, pad0;\n"
        "    ulong oshape[8], oistr[8], oostr[8];\n"
        "};\n"
        "struct PermGenP {\n"
        "    ulong in_base, out_base, total;\n"
        "    uint ndim, pad0;\n"
        "    ulong shape[8], istr[8], ostr[8];\n"
        "};\n"
        "struct AxpbyP { ulong n; float beta; uint pad0; };\n"
        "\n"
        "static inline void outer_offsets(ulong b_flat, uint ond,\n"
        "                                 constant ulong *oshp,\n"
        "                                 constant ulong *ois,\n"
        "                                 constant ulong *oos,\n"
        "                                 thread ulong &io,\n"
        "                                 thread ulong &oo) {\n"
        "    ulong rem = b_flat;\n"
        "    for (int d = int(ond) - 1; d >= 0; d--) {\n"
        "        ulong shp = oshp[d];\n"
        "        ulong q = rem / shp;\n"
        "        ulong c = rem - q * shp;\n"
        "        rem = q;\n"
        "        io += c * ois[d];\n"
        "        oo += c * oos[d];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void perm_copy_1d_f32(device const float *in [[buffer(0)]],\n"
        "                             device float *out [[buffer(1)]],\n"
        "                             constant PermCopyP &p [[buffer(2)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    ulong i = ulong(gid) * 4ul;\n"
        "    if (i + 4ul <= p.count) {\n"
        "        *(device packed_float4 *)(out + i) = *(device const packed_float4 *)(in + i);\n"
        "    } else {\n"
        "        for (ulong k = i; k < p.count; k++) out[k] = in[k];\n"
        "    }\n"
        "}\n"
        "kernel void perm_copy_1d_f16(device const half *in [[buffer(0)]],\n"
        "                             device half *out [[buffer(1)]],\n"
        "                             constant PermCopyP &p [[buffer(2)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    ulong i = ulong(gid) * 4ul;\n"
        "    if (i + 4ul <= p.count) {\n"
        "        *(device packed_half4 *)(out + i) = *(device const packed_half4 *)(in + i);\n"
        "    } else {\n"
        "        for (ulong k = i; k < p.count; k++) out[k] = in[k];\n"
        "    }\n"
        "}\n"
        "kernel void perm_copy_1d_f64(device const uint2 *in [[buffer(0)]],\n"
        "                             device uint2 *out [[buffer(1)]],\n"
        "                             constant PermCopyP &p [[buffer(2)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    ulong i = ulong(gid) * 2ul;\n"
        "    if (i + 2ul <= p.count) {\n"
        "        out[i] = in[i];\n"
        "        out[i + 1ul] = in[i + 1ul];\n"
        "    } else if (i < p.count) {\n"
        "        out[i] = in[i];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Zero-SMEM coalesced inner-vector permute for [outer..., T, H, D]\n"
        "// with contiguous D. Tiling (t, h) preserves L2/TLB locality.\n"
        "kernel void perm_bhtd_f32(device const float *in [[buffer(0)]],\n"
        "                          device float *out [[buffer(1)]],\n"
        "                          constant PermBhtdP &p [[buffer(2)]],\n"
        "                          uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                          ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    ulong io = p.in_base, oo = p.out_base;\n"
        "    if (p.outer_ndim > 0u) {\n"
        "        outer_offsets(ulong(tgp.z), p.outer_ndim, p.oshape, p.oistr, p.oostr, io, oo);\n"
        "    }\n"
        "    const uint h0 = tgp.x * p.tile_h;\n"
        "    const uint t0 = tgp.y * p.tile_t;\n"
        "    const uint rt = p.row_threads;\n"
        "    const uint dt = uint(tid) / rt;\n"
        "    const uint rd = uint(tid) - dt * rt;\n"
        "    const uint t = t0 + dt;\n"
        "    if (t >= p.T) return;\n"
        "    const ulong in_t = io + ulong(t) * p.is_t;\n"
        "    const ulong out_t = oo + ulong(t) * p.os_t;\n"
        "    const uint h_lim = min(p.tile_h, p.H - h0);\n"
        "    if (p.aligned_vec != 0u) {\n"
        "        const uint d4_n = p.D >> 2;\n"
        "        for (uint d4 = rd; d4 < d4_n; d4 += rt) {\n"
        "            const ulong d_el = ulong(d4) << 2;\n"
        "            uint dh = 0u;\n"
        "            for (; dh + 4u <= h_lim; dh += 4u) {\n"
        "                ulong ib0 = in_t + ulong(h0 + dh) * p.is_h + d_el;\n"
        "                float4 v0 = *(device const float4 *)(in + ib0);\n"
        "                float4 v1 = *(device const float4 *)(in + ib0 + p.is_h);\n"
        "                float4 v2 = *(device const float4 *)(in + ib0 + 2ul * p.is_h);\n"
        "                float4 v3 = *(device const float4 *)(in + ib0 + 3ul * p.is_h);\n"
        "                ulong ob0 = out_t + ulong(h0 + dh) * p.os_h + d_el;\n"
        "                *(device float4 *)(out + ob0) = v0;\n"
        "                *(device float4 *)(out + ob0 + p.os_h) = v1;\n"
        "                *(device float4 *)(out + ob0 + 2ul * p.os_h) = v2;\n"
        "                *(device float4 *)(out + ob0 + 3ul * p.os_h) = v3;\n"
        "            }\n"
        "            for (; dh < h_lim; dh++) {\n"
        "                *(device float4 *)(out + out_t + ulong(h0 + dh) * p.os_h + d_el) =\n"
        "                    *(device const float4 *)(in + in_t + ulong(h0 + dh) * p.is_h + d_el);\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        for (uint d = rd; d < p.D; d += rt) {\n"
        "            for (uint dh = 0u; dh < h_lim; dh++) {\n"
        "                out[out_t + ulong(h0 + dh) * p.os_h + d] =\n"
        "                    in[in_t + ulong(h0 + dh) * p.is_h + d];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void perm_bhtd_f16(device const half *in [[buffer(0)]],\n"
        "                          device half *out [[buffer(1)]],\n"
        "                          constant PermBhtdP &p [[buffer(2)]],\n"
        "                          uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                          ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    ulong io = p.in_base, oo = p.out_base;\n"
        "    if (p.outer_ndim > 0u) {\n"
        "        outer_offsets(ulong(tgp.z), p.outer_ndim, p.oshape, p.oistr, p.oostr, io, oo);\n"
        "    }\n"
        "    const uint h0 = tgp.x * p.tile_h;\n"
        "    const uint t0 = tgp.y * p.tile_t;\n"
        "    const uint rt = p.row_threads;\n"
        "    const uint dt = uint(tid) / rt;\n"
        "    const uint rd = uint(tid) - dt * rt;\n"
        "    const uint t = t0 + dt;\n"
        "    if (t >= p.T) return;\n"
        "    const ulong in_t = io + ulong(t) * p.is_t;\n"
        "    const ulong out_t = oo + ulong(t) * p.os_t;\n"
        "    const uint h_lim = min(p.tile_h, p.H - h0);\n"
        "    if (p.aligned_vec != 0u) {\n"
        "        const uint d4_n = p.D >> 2;\n"
        "        for (uint d4 = rd; d4 < d4_n; d4 += rt) {\n"
        "            const ulong d_el = ulong(d4) << 2;\n"
        "            for (uint dh = 0u; dh < h_lim; dh++) {\n"
        "                *(device half4 *)(out + out_t + ulong(h0 + dh) * p.os_h + d_el) =\n"
        "                    *(device const half4 *)(in + in_t + ulong(h0 + dh) * p.is_h + d_el);\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        for (uint d = rd; d < p.D; d += rt) {\n"
        "            for (uint dh = 0u; dh < h_lim; dh++) {\n"
        "                out[out_t + ulong(h0 + dh) * p.os_h + d] =\n"
        "                    in[in_t + ulong(h0 + dh) * p.is_h + d];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void perm_bhtd_f64(device const uint2 *in [[buffer(0)]],\n"
        "                          device uint2 *out [[buffer(1)]],\n"
        "                          constant PermBhtdP &p [[buffer(2)]],\n"
        "                          uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                          ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    ulong io = p.in_base, oo = p.out_base;\n"
        "    if (p.outer_ndim > 0u) {\n"
        "        outer_offsets(ulong(tgp.z), p.outer_ndim, p.oshape, p.oistr, p.oostr, io, oo);\n"
        "    }\n"
        "    const uint h0 = tgp.x * p.tile_h;\n"
        "    const uint t0 = tgp.y * p.tile_t;\n"
        "    const uint rt = p.row_threads;\n"
        "    const uint dt = uint(tid) / rt;\n"
        "    const uint rd = uint(tid) - dt * rt;\n"
        "    const uint t = t0 + dt;\n"
        "    if (t >= p.T) return;\n"
        "    const ulong in_t = io + ulong(t) * p.is_t;\n"
        "    const ulong out_t = oo + ulong(t) * p.os_t;\n"
        "    const uint h_lim = min(p.tile_h, p.H - h0);\n"
        "    for (uint d = rd; d < p.D; d += rt) {\n"
        "        for (uint dh = 0u; dh < h_lim; dh++) {\n"
        "            out[out_t + ulong(h0 + dh) * p.os_h + d] =\n"
        "                in[in_t + ulong(h0 + dh) * p.is_h + d];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Bank-conflict-free 32x32 (+1 stride) threadgroup tile transpose\n"
        "kernel void perm_mat2d_f32(device const float *in [[buffer(0)]],\n"
        "                           device float *out [[buffer(1)]],\n"
        "                           constant PermMat2dP &p [[buffer(2)]],\n"
        "                           uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                           uint3 lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float sm[32][33];\n"
        "    ulong io = p.in_base, oo = p.out_base;\n"
        "    if (p.outer_ndim > 0u) {\n"
        "        outer_offsets(ulong(tgp.z), p.outer_ndim, p.oshape, p.oistr, p.oostr, io, oo);\n"
        "    }\n"
        "    const uint c0 = tgp.x * 32u;\n"
        "    const uint r0 = tgp.y * 32u;\n"
        "    const uint lx = lid.x;\n"
        "    const uint ly = lid.y;\n"
        "    if (r0 + lx < p.o_rows) {\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            uint col = c0 + ly + k;\n"
        "            if (col < p.o_cols) {\n"
        "                sm[ly + k][lx] = in[io + ulong(col) * p.in_col_str + ulong(r0 + lx)];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (c0 + lx < p.o_cols) {\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            uint row = r0 + ly + k;\n"
        "            if (row < p.o_rows) {\n"
        "                out[oo + ulong(row) * p.out_row_str + ulong(c0 + lx)] = sm[lx][ly + k];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void perm_mat2d_f16(device const half *in [[buffer(0)]],\n"
        "                           device half *out [[buffer(1)]],\n"
        "                           constant PermMat2dP &p [[buffer(2)]],\n"
        "                           uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                           uint3 lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup half sm[32][33];\n"
        "    ulong io = p.in_base, oo = p.out_base;\n"
        "    if (p.outer_ndim > 0u) {\n"
        "        outer_offsets(ulong(tgp.z), p.outer_ndim, p.oshape, p.oistr, p.oostr, io, oo);\n"
        "    }\n"
        "    const uint c0 = tgp.x * 32u;\n"
        "    const uint r0 = tgp.y * 32u;\n"
        "    const uint lx = lid.x;\n"
        "    const uint ly = lid.y;\n"
        "    if (r0 + lx < p.o_rows) {\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            uint col = c0 + ly + k;\n"
        "            if (col < p.o_cols) {\n"
        "                sm[ly + k][lx] = in[io + ulong(col) * p.in_col_str + ulong(r0 + lx)];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (c0 + lx < p.o_cols) {\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            uint row = r0 + ly + k;\n"
        "            if (row < p.o_rows) {\n"
        "                out[oo + ulong(row) * p.out_row_str + ulong(c0 + lx)] = sm[lx][ly + k];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void perm_mat2d_f64(device const uint2 *in [[buffer(0)]],\n"
        "                           device uint2 *out [[buffer(1)]],\n"
        "                           constant PermMat2dP &p [[buffer(2)]],\n"
        "                           uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                           uint3 lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup uint2 sm[32][33];\n"
        "    ulong io = p.in_base, oo = p.out_base;\n"
        "    if (p.outer_ndim > 0u) {\n"
        "        outer_offsets(ulong(tgp.z), p.outer_ndim, p.oshape, p.oistr, p.oostr, io, oo);\n"
        "    }\n"
        "    const uint c0 = tgp.x * 32u;\n"
        "    const uint r0 = tgp.y * 32u;\n"
        "    const uint lx = lid.x;\n"
        "    const uint ly = lid.y;\n"
        "    if (r0 + lx < p.o_rows) {\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            uint col = c0 + ly + k;\n"
        "            if (col < p.o_cols) {\n"
        "                sm[ly + k][lx] = in[io + ulong(col) * p.in_col_str + ulong(r0 + lx)];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (c0 + lx < p.o_cols) {\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            uint row = r0 + ly + k;\n"
        "            if (row < p.o_rows) {\n"
        "                out[oo + ulong(row) * p.out_row_str + ulong(c0 + lx)] = sm[lx][ly + k];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void perm_gen_f32(device const float *in [[buffer(0)]],\n"
        "                         device float *out [[buffer(1)]],\n"
        "                         constant PermGenP &p [[buffer(2)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    ulong idx = ulong(gid);\n"
        "    if (idx >= p.total) return;\n"
        "    ulong io = p.in_base, oo = p.out_base;\n"
        "    outer_offsets(idx, p.ndim, p.shape, p.istr, p.ostr, io, oo);\n"
        "    out[oo] = in[io];\n"
        "}\n"
        "kernel void perm_gen_f16(device const half *in [[buffer(0)]],\n"
        "                         device half *out [[buffer(1)]],\n"
        "                         constant PermGenP &p [[buffer(2)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    ulong idx = ulong(gid);\n"
        "    if (idx >= p.total) return;\n"
        "    ulong io = p.in_base, oo = p.out_base;\n"
        "    outer_offsets(idx, p.ndim, p.shape, p.istr, p.ostr, io, oo);\n"
        "    out[oo] = in[io];\n"
        "}\n"
        "kernel void perm_gen_f64(device const uint2 *in [[buffer(0)]],\n"
        "                         device uint2 *out [[buffer(1)]],\n"
        "                         constant PermGenP &p [[buffer(2)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    ulong idx = ulong(gid);\n"
        "    if (idx >= p.total) return;\n"
        "    ulong io = p.in_base, oo = p.out_base;\n"
        "    outer_offsets(idx, p.ndim, p.shape, p.istr, p.ostr, io, oo);\n"
        "    out[oo] = in[io];\n"
        "}\n"
        "\n"
        "kernel void axpby_f32(device const float *src [[buffer(0)]],\n"
        "                      device float *dst [[buffer(1)]],\n"
        "                      constant AxpbyP &p [[buffer(2)]],\n"
        "                      uint gid [[thread_position_in_grid]]) {\n"
        "    ulong idx = ulong(gid);\n"
        "    if (idx >= p.n) return;\n"
        "    dst[idx] = fma(p.beta, dst[idx], src[idx]);\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shader Library 2: Named-Scalar Batched GEMM & Fused 3D MTTKRP
// ---------------------------------------------------------------------------

static NSString *tensor_mma_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "struct BmmP {\n"
        "    uint batch, b_start, m_start, m_rows;\n"
        "    uint m, n, k, trans_a;\n"
        "    uint trans_b, lda, ldb, ldc;\n"
        "    uint tiles_m, tiles_n, swizzle, b_div;\n"
        "    ulong stride_a, stride_b, stride_c;\n"
        "    float alpha, beta;\n"
        "};\n"
        "struct MttkrpP {\n"
        "    uint d0, d1, d2, rank;\n"
        "    uint r_start, r_end, j_splits, pad0;\n"
        "};\n"
        "\n"
        "// Helper: swizzle linear tile index into (row_tile, col_tile)\n"
        "static inline uint2 swizzle_tile(uint grp, uint tm, uint tn, uint sw) {\n"
        "    uint span = sw * tn;\n"
        "    uint band = grp / span;\n"
        "    uint first = band * sw;\n"
        "    uint rows = min(sw, tm - first);\n"
        "    uint within = grp - band * span;\n"
        "    return uint2(first + (within % rows), within / rows);\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Batched Strided FP32 GEMM: 64x64x16 (2x2 simdgroups, 128 threads,\n"
        "// 2-stage double-buffered TG staging, explicit named scalars c00..c33)\n"
        "// -------------------------------------------------------------------\n"
        "static inline void stage_a64_f32(device const float *A, uint lda, uint ta,\n"
        "                                 uint r0, uint m_lim, uint k0, uint k_lim,\n"
        "                                 threadgroup float *sa, ushort tid) {\n"
        "    // 64 x 16 = 1024 floats = 256 float4s -> 2 vecs per thread\n"
        "    if (ta == 0u && r0 + 64u <= m_lim && k0 + 16u <= k_lim) {\n"
        "        for (uint v = 0u; v < 2u; v++) {\n"
        "            uint idx = uint(tid) + v * 128u;\n"
        "            uint r = idx >> 2;\n"
        "            uint q = (idx & 3u) << 2;\n"
        "            *(threadgroup float4 *)(sa + r * 20u + q) =\n"
        "                float4(*(device const packed_float4 *)(A + ulong(r0 + r) * lda + k0 + q));\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    for (uint v = 0u; v < 2u; v++) {\n"
        "        uint idx = uint(tid) + v * 128u;\n"
        "        uint r = idx >> 2;\n"
        "        uint q = (idx & 3u) << 2;\n"
        "        float4 val(0.0f);\n"
        "        if (r0 + r < m_lim) {\n"
        "            if (ta == 0u) {\n"
        "                device const float *rowp = A + ulong(r0 + r) * lda + k0 + q;\n"
        "                if (k0 + q + 4u <= k_lim) {\n"
        "                    val = float4(*(device const packed_float4 *)rowp);\n"
        "                } else {\n"
        "                    for (uint e = 0u; e < 4u; e++) {\n"
        "                        if (k0 + q + e < k_lim) val[e] = rowp[e];\n"
        "                    }\n"
        "                }\n"
        "            } else {\n"
        "                for (uint e = 0u; e < 4u; e++) {\n"
        "                    if (k0 + q + e < k_lim) val[e] = A[ulong(k0 + q + e) * lda + (r0 + r)];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        *(threadgroup float4 *)(sa + r * 20u + q) = val;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void stage_b64_f32(device const float *B, uint ldb, uint tb,\n"
        "                                 uint c0, uint n_lim, uint k0, uint k_lim,\n"
        "                                 threadgroup float *sb, ushort tid) {\n"
        "    // 16 x 64 = 1024 floats = 256 float4s -> 2 vecs per thread\n"
        "    if (tb == 0u && k0 + 16u <= k_lim && c0 + 64u <= n_lim) {\n"
        "        for (uint v = 0u; v < 2u; v++) {\n"
        "            uint idx = uint(tid) + v * 128u;\n"
        "            uint r = idx >> 4;\n"
        "            uint q = (idx & 15u) << 2;\n"
        "            *(threadgroup float4 *)(sb + r * 68u + q) =\n"
        "                float4(*(device const packed_float4 *)(B + ulong(k0 + r) * ldb + c0 + q));\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    for (uint v = 0u; v < 2u; v++) {\n"
        "        uint idx = uint(tid) + v * 128u;\n"
        "        uint r = idx >> 4;\n"
        "        uint q = (idx & 15u) << 2;\n"
        "        float4 val(0.0f);\n"
        "        if (k0 + r < k_lim) {\n"
        "            if (tb == 0u) {\n"
        "                device const float *rowp = B + ulong(k0 + r) * ldb + c0 + q;\n"
        "                if (c0 + q + 4u <= n_lim) {\n"
        "                    val = float4(*(device const packed_float4 *)rowp);\n"
        "                } else {\n"
        "                    for (uint e = 0u; e < 4u; e++) {\n"
        "                        if (c0 + q + e < n_lim) val[e] = rowp[e];\n"
        "                    }\n"
        "                }\n"
        "            } else {\n"
        "                for (uint e = 0u; e < 4u; e++) {\n"
        "                    if (c0 + q + e < n_lim) val[e] = B[ulong(c0 + q + e) * ldb + (k0 + r)];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        *(threadgroup float4 *)(sb + r * 68u + q) = val;\n"
        "    }\n"
        "}\n"
        "\n"
        "#define MMA_64X64_STEP(SA, SB, LDA, LDB, SGR, SGC) do { \\\n"
        "    for (uint kk = 0u; kk < 16u; kk += 8u) { \\\n"
        "        simdgroup_float8x8 a0, a1, a2, a3, b0, b1, b2, b3; \\\n"
        "        simdgroup_load(a0, SA + (SGR + 0u) * LDA + kk, LDA); \\\n"
        "        simdgroup_load(a1, SA + (SGR + 8u) * LDA + kk, LDA); \\\n"
        "        simdgroup_load(a2, SA + (SGR + 16u) * LDA + kk, LDA); \\\n"
        "        simdgroup_load(a3, SA + (SGR + 24u) * LDA + kk, LDA); \\\n"
        "        simdgroup_load(b0, SB + kk * LDB + (SGC + 0u), LDB); \\\n"
        "        simdgroup_load(b1, SB + kk * LDB + (SGC + 8u), LDB); \\\n"
        "        simdgroup_load(b2, SB + kk * LDB + (SGC + 16u), LDB); \\\n"
        "        simdgroup_load(b3, SB + kk * LDB + (SGC + 24u), LDB); \\\n"
        "        simdgroup_multiply_accumulate(c00, a0, b0, c00); \\\n"
        "        simdgroup_multiply_accumulate(c01, a0, b1, c01); \\\n"
        "        simdgroup_multiply_accumulate(c02, a0, b2, c02); \\\n"
        "        simdgroup_multiply_accumulate(c03, a0, b3, c03); \\\n"
        "        simdgroup_multiply_accumulate(c10, a1, b0, c10); \\\n"
        "        simdgroup_multiply_accumulate(c11, a1, b1, c11); \\\n"
        "        simdgroup_multiply_accumulate(c12, a1, b2, c12); \\\n"
        "        simdgroup_multiply_accumulate(c13, a1, b3, c13); \\\n"
        "        simdgroup_multiply_accumulate(c20, a2, b0, c20); \\\n"
        "        simdgroup_multiply_accumulate(c21, a2, b1, c21); \\\n"
        "        simdgroup_multiply_accumulate(c22, a2, b2, c22); \\\n"
        "        simdgroup_multiply_accumulate(c23, a2, b3, c23); \\\n"
        "        simdgroup_multiply_accumulate(c30, a3, b0, c30); \\\n"
        "        simdgroup_multiply_accumulate(c31, a3, b1, c31); \\\n"
        "        simdgroup_multiply_accumulate(c32, a3, b2, c32); \\\n"
        "        simdgroup_multiply_accumulate(c33, a3, b3, c33); \\\n"
        "    } \\\n"
        "} while (0)\n"
        "\n"
        "kernel void bmm_64x64_f32(device const float *A_all [[buffer(0)]],\n"
        "                          device const float *B_all [[buffer(1)]],\n"
        "                          device float *C_all [[buffer(2)]],\n"
        "                          constant BmmP &p [[buffer(3)]],\n"
        "                          uint2 tgp [[threadgroup_position_in_grid]],\n"
        "                          ushort tid [[thread_index_in_threadgroup]],\n"
        "                          ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    // 2 stages * (64*20 + 16*68) = 4736 floats = 18944 B <= 32 KiB\n"
        "    threadgroup float4 sm_vec[1184];\n"
        "    threadgroup float *sm = (threadgroup float *)sm_vec;\n"
        "    const uint b_idx = p.b_start + tgp.y;\n"
        "    const uint a_b = (p.b_div > 1u) ? (b_idx / p.b_div) : b_idx;\n"
        "    device const float *A = A_all + ulong(a_b) * p.stride_a;\n"
        "    device const float *B = B_all + ulong(b_idx) * p.stride_b;\n"
        "    device float *C = C_all + ulong(b_idx) * p.stride_c;\n"
        "\n"
        "    uint2 rc = swizzle_tile(tgp.x, p.tiles_m, p.tiles_n, p.swizzle);\n"
        "    const uint r0 = p.m_start + rc.x * 64u;\n"
        "    const uint c0 = rc.y * 64u;\n"
        "    const uint m_lim = p.m_start + p.m_rows;\n"
        "    const uint sg_r = (uint(sg) >> 1) * 32u;\n"
        "    const uint sg_c = (uint(sg) & 1u) * 32u;\n"
        "\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
        "    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
        "    simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);\n"
        "    simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);\n"
        "\n"
        "    const uint stg_elems = 64u * 20u + 16u * 68u;\n"
        "    stage_a64_f32(A, p.lda, p.trans_a, r0, m_lim, 0u, p.k, sm, tid);\n"
        "    stage_b64_f32(B, p.ldb, p.trans_b, c0, p.n, 0u, p.k, sm + 64u * 20u, tid);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint cur = 0u;\n"
        "    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {\n"
        "        const uint nxt = cur ^ 1u;\n"
        "        if (k0 + 16u < p.k) {\n"
        "            threadgroup float *sn = sm + nxt * stg_elems;\n"
        "            stage_a64_f32(A, p.lda, p.trans_a, r0, m_lim, k0 + 16u, p.k, sn, tid);\n"
        "            stage_b64_f32(B, p.ldb, p.trans_b, c0, p.n, k0 + 16u, p.k, sn + 64u * 20u, tid);\n"
        "        }\n"
        "        threadgroup float *sc = sm + cur * stg_elems;\n"
        "        MMA_64X64_STEP(sc, sc + 64u * 20u, 20u, 68u, sg_r, sg_c);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        cur = nxt;\n"
        "    }\n"
        "\n"
        "    // Reuse smem (4736 floats >= 64*68 = 4352 floats) for coalesced epilogue\n"
        "    const uint c_str = 68u;\n"
        "    simdgroup_store(c00, sm + (sg_r + 0u) * c_str + (sg_c + 0u), c_str);\n"
        "    simdgroup_store(c01, sm + (sg_r + 0u) * c_str + (sg_c + 8u), c_str);\n"
        "    simdgroup_store(c02, sm + (sg_r + 0u) * c_str + (sg_c + 16u), c_str);\n"
        "    simdgroup_store(c03, sm + (sg_r + 0u) * c_str + (sg_c + 24u), c_str);\n"
        "    simdgroup_store(c10, sm + (sg_r + 8u) * c_str + (sg_c + 0u), c_str);\n"
        "    simdgroup_store(c11, sm + (sg_r + 8u) * c_str + (sg_c + 8u), c_str);\n"
        "    simdgroup_store(c12, sm + (sg_r + 8u) * c_str + (sg_c + 16u), c_str);\n"
        "    simdgroup_store(c13, sm + (sg_r + 8u) * c_str + (sg_c + 24u), c_str);\n"
        "    simdgroup_store(c20, sm + (sg_r + 16u) * c_str + (sg_c + 0u), c_str);\n"
        "    simdgroup_store(c21, sm + (sg_r + 16u) * c_str + (sg_c + 8u), c_str);\n"
        "    simdgroup_store(c22, sm + (sg_r + 16u) * c_str + (sg_c + 16u), c_str);\n"
        "    simdgroup_store(c23, sm + (sg_r + 16u) * c_str + (sg_c + 24u), c_str);\n"
        "    simdgroup_store(c30, sm + (sg_r + 24u) * c_str + (sg_c + 0u), c_str);\n"
        "    simdgroup_store(c31, sm + (sg_r + 24u) * c_str + (sg_c + 8u), c_str);\n"
        "    simdgroup_store(c32, sm + (sg_r + 24u) * c_str + (sg_c + 16u), c_str);\n"
        "    simdgroup_store(c33, sm + (sg_r + 24u) * c_str + (sg_c + 24u), c_str);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (r0 + 64u <= m_lim && c0 + 64u <= p.n) {\n"
        "        for (uint idx = uint(tid); idx < 64u * 16u; idx += 128u) {\n"
        "            uint lr = idx >> 4;\n"
        "            uint lc = (idx & 15u) << 2;\n"
        "            float4 v = *(threadgroup const float4 *)(sm + lr * c_str + lc);\n"
        "            device float *dst = C + ulong(r0 + lr) * p.ldc + c0 + lc;\n"
        "            if (p.beta == 0.0f) {\n"
        "                float4 o = (p.alpha == 1.0f) ? v : (p.alpha * v);\n"
        "                *(device packed_float4 *)dst = packed_float4(o.x, o.y, o.z, o.w);\n"
        "            } else {\n"
        "                float4 oldv = float4(*(device const packed_float4 *)dst);\n"
        "                float4 o = fma(float4(p.alpha), v, float4(p.beta) * oldv);\n"
        "                *(device packed_float4 *)dst = packed_float4(o.x, o.y, o.z, o.w);\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    for (uint idx = uint(tid); idx < 64u * 64u; idx += 128u) {\n"
        "        uint lr = idx >> 6;\n"
        "        uint lc = idx & 63u;\n"
        "        if (r0 + lr < m_lim && c0 + lc < p.n) {\n"
        "            float v = sm[lr * c_str + lc];\n"
        "            device float *dst = C + ulong(r0 + lr) * p.ldc + c0 + lc;\n"
        "            *dst = (p.beta == 0.0f) ? (p.alpha * v) : fma(p.alpha, v, p.beta * (*dst));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Batched Strided FP32 GEMM: 32x32x16 (2x2 simdgroups, 128 threads)\n"
        "kernel void bmm_32x32_f32(device const float *A_all [[buffer(0)]],\n"
        "                          device const float *B_all [[buffer(1)]],\n"
        "                          device float *C_all [[buffer(2)]],\n"
        "                          constant BmmP &p [[buffer(3)]],\n"
        "                          uint2 tgp [[threadgroup_position_in_grid]],\n"
        "                          ushort tid [[thread_index_in_threadgroup]],\n"
        "                          ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sm_vec[608];\n"
        "    threadgroup float *sm = (threadgroup float *)sm_vec;\n"
        "    const uint b_idx = p.b_start + tgp.y;\n"
        "    const uint a_b = (p.b_div > 1u) ? (b_idx / p.b_div) : b_idx;\n"
        "    device const float *A = A_all + ulong(a_b) * p.stride_a;\n"
        "    device const float *B = B_all + ulong(b_idx) * p.stride_b;\n"
        "    device float *C = C_all + ulong(b_idx) * p.stride_c;\n"
        "\n"
        "    uint2 rc = swizzle_tile(tgp.x, p.tiles_m, p.tiles_n, p.swizzle);\n"
        "    const uint r0 = p.m_start + rc.x * 32u;\n"
        "    const uint c0 = rc.y * 32u;\n"
        "    const uint m_lim = p.m_start + p.m_rows;\n"
        "    const uint sg_r = (uint(sg) >> 1) * 16u;\n"
        "    const uint sg_c = (uint(sg) & 1u) * 16u;\n"
        "\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    const uint stg_elems = 32u * 20u + 16u * 36u; // 1216 floats\n"
        "\n"
        "    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {\n"
        "        uint cur = (k0 >> 4) & 1u;\n"
        "        threadgroup float *sa = sm + cur * stg_elems;\n"
        "        threadgroup float *sb = sa + 32u * 20u;\n"
        "        // 32*16 = 512 floats = 128 float4s -> 1 per thread\n"
        "        {\n"
        "            uint r = uint(tid) >> 2;\n"
        "            uint q = (uint(tid) & 3u) << 2;\n"
        "            float4 val(0.0f);\n"
        "            if (r0 + r < m_lim) {\n"
        "                if (p.trans_a == 0u) {\n"
        "                    for (uint e = 0u; e < 4u; e++) {\n"
        "                        if (k0 + q + e < p.k) val[e] = A[ulong(r0 + r) * p.lda + k0 + q + e];\n"
        "                    }\n"
        "                } else {\n"
        "                    for (uint e = 0u; e < 4u; e++) {\n"
        "                        if (k0 + q + e < p.k) val[e] = A[ulong(k0 + q + e) * p.lda + r0 + r];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            *(threadgroup float4 *)(sa + r * 20u + q) = val;\n"
        "        }\n"
        "        {\n"
        "            uint r = uint(tid) >> 3;\n"
        "            uint q = (uint(tid) & 7u) << 2;\n"
        "            float4 val(0.0f);\n"
        "            if (k0 + r < p.k) {\n"
        "                if (p.trans_b == 0u) {\n"
        "                    for (uint e = 0u; e < 4u; e++) {\n"
        "                        if (c0 + q + e < p.n) val[e] = B[ulong(k0 + r) * p.ldb + c0 + q + e];\n"
        "                    }\n"
        "                } else {\n"
        "                    for (uint e = 0u; e < 4u; e++) {\n"
        "                        if (c0 + q + e < p.n) val[e] = B[ulong(c0 + q + e) * p.ldb + k0 + r];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            *(threadgroup float4 *)(sb + r * 36u + q) = val;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, b0, b1;\n"
        "            simdgroup_load(a0, sa + (sg_r + 0u) * 20u + kk, 20u);\n"
        "            simdgroup_load(a1, sa + (sg_r + 8u) * 20u + kk, 20u);\n"
        "            simdgroup_load(b0, sb + kk * 36u + (sg_c + 0u), 36u);\n"
        "            simdgroup_load(b1, sb + kk * 36u + (sg_c + 8u), 36u);\n"
        "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    const uint c_str = 36u;\n"
        "    simdgroup_store(c00, sm + (sg_r + 0u) * c_str + (sg_c + 0u), c_str);\n"
        "    simdgroup_store(c01, sm + (sg_r + 0u) * c_str + (sg_c + 8u), c_str);\n"
        "    simdgroup_store(c10, sm + (sg_r + 8u) * c_str + (sg_c + 0u), c_str);\n"
        "    simdgroup_store(c11, sm + (sg_r + 8u) * c_str + (sg_c + 8u), c_str);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = uint(tid); idx < 32u * 32u; idx += 128u) {\n"
        "        uint lr = idx >> 5;\n"
        "        uint lc = idx & 31u;\n"
        "        if (r0 + lr < m_lim && c0 + lc < p.n) {\n"
        "            float v = sm[lr * c_str + lc];\n"
        "            device float *dst = C + ulong(r0 + lr) * p.ldc + c0 + lc;\n"
        "            *dst = (p.beta == 0.0f) ? (p.alpha * v) : fma(p.alpha, v, p.beta * (*dst));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Batched Strided FP16 GEMM (Strict FP32 Accumulation): 64x64x16 & 32x32x16\n"
        "// -------------------------------------------------------------------\n"
        "static inline void stage_a64_f16(device const half *A, uint lda, uint ta,\n"
        "                                 uint r0, uint m_lim, uint k0, uint k_lim,\n"
        "                                 threadgroup half *sa, ushort tid) {\n"
        "    // 64 x 16 = 1024 halfs = 128 half8s -> 1 per thread\n"
        "    uint r = uint(tid) >> 1;\n"
        "    uint q = (uint(tid) & 1u) << 3;\n"
        "    if (ta == 0u && r0 + 64u <= m_lim && k0 + 16u <= k_lim) {\n"
        "        device const half *p0 = A + ulong(r0 + r) * lda + k0 + q;\n"
        "        *(threadgroup half4 *)(sa + r * 24u + q) = half4(*(device const packed_half4 *)p0);\n"
        "        *(threadgroup half4 *)(sa + r * 24u + q + 4u) = half4(*(device const packed_half4 *)(p0 + 4u));\n"
        "        return;\n"
        "    }\n"
        "    half4 v0(0.0h), v1(0.0h);\n"
        "    if (r0 + r < m_lim) {\n"
        "        if (ta == 0u) {\n"
        "            for (uint e = 0u; e < 4u; e++) {\n"
        "                if (k0 + q + e < k_lim) v0[e] = A[ulong(r0 + r) * lda + k0 + q + e];\n"
        "                if (k0 + q + 4u + e < k_lim) v1[e] = A[ulong(r0 + r) * lda + k0 + q + 4u + e];\n"
        "            }\n"
        "        } else {\n"
        "            for (uint e = 0u; e < 4u; e++) {\n"
        "                if (k0 + q + e < k_lim) v0[e] = A[ulong(k0 + q + e) * lda + r0 + r];\n"
        "                if (k0 + q + 4u + e < k_lim) v1[e] = A[ulong(k0 + q + 4u + e) * lda + r0 + r];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    *(threadgroup half4 *)(sa + r * 24u + q) = v0;\n"
        "    *(threadgroup half4 *)(sa + r * 24u + q + 4u) = v1;\n"
        "}\n"
        "\n"
        "static inline void stage_b64_f16(device const half *B, uint ldb, uint tb,\n"
        "                                 uint c0, uint n_lim, uint k0, uint k_lim,\n"
        "                                 threadgroup half *sb, ushort tid) {\n"
        "    uint r = uint(tid) >> 3;\n"
        "    uint q = (uint(tid) & 7u) << 3;\n"
        "    if (tb == 0u && k0 + 16u <= k_lim && c0 + 64u <= n_lim) {\n"
        "        device const half *p0 = B + ulong(k0 + r) * ldb + c0 + q;\n"
        "        *(threadgroup half4 *)(sb + r * 72u + q) = half4(*(device const packed_half4 *)p0);\n"
        "        *(threadgroup half4 *)(sb + r * 72u + q + 4u) = half4(*(device const packed_half4 *)(p0 + 4u));\n"
        "        return;\n"
        "    }\n"
        "    half4 v0(0.0h), v1(0.0h);\n"
        "    if (k0 + r < k_lim) {\n"
        "        if (tb == 0u) {\n"
        "            for (uint e = 0u; e < 4u; e++) {\n"
        "                if (c0 + q + e < n_lim) v0[e] = B[ulong(k0 + r) * ldb + c0 + q + e];\n"
        "                if (c0 + q + 4u + e < n_lim) v1[e] = B[ulong(k0 + r) * ldb + c0 + q + 4u + e];\n"
        "            }\n"
        "        } else {\n"
        "            for (uint e = 0u; e < 4u; e++) {\n"
        "                if (c0 + q + e < n_lim) v0[e] = B[ulong(c0 + q + e) * ldb + k0 + r];\n"
        "                if (c0 + q + 4u + e < n_lim) v1[e] = B[ulong(c0 + q + 4u + e) * ldb + k0 + r];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    *(threadgroup half4 *)(sb + r * 72u + q) = v0;\n"
        "    *(threadgroup half4 *)(sb + r * 72u + q + 4u) = v1;\n"
        "}\n"
        "\n"
        "kernel void bmm_64x64_f16(device const half *A_all [[buffer(0)]],\n"
        "                          device const half *B_all [[buffer(1)]],\n"
        "                          device half *C_all [[buffer(2)]],\n"
        "                          constant BmmP &p [[buffer(3)]],\n"
        "                          uint2 tgp [[threadgroup_position_in_grid]],\n"
        "                          ushort tid [[thread_index_in_threadgroup]],\n"
        "                          ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    // 2 stages * (64*24 + 16*72) = 5376 halfs = 10752 B; output band 32*68*4 = 8704 B\n"
        "    threadgroup float4 sm_vec[672];\n"
        "    threadgroup half *smh = (threadgroup half *)sm_vec;\n"
        "    threadgroup float *smf = (threadgroup float *)sm_vec;\n"
        "    const uint b_idx = p.b_start + tgp.y;\n"
        "    const uint a_b = (p.b_div > 1u) ? (b_idx / p.b_div) : b_idx;\n"
        "    device const half *A = A_all + ulong(a_b) * p.stride_a;\n"
        "    device const half *B = B_all + ulong(b_idx) * p.stride_b;\n"
        "    device half *C = C_all + ulong(b_idx) * p.stride_c;\n"
        "\n"
        "    uint2 rc = swizzle_tile(tgp.x, p.tiles_m, p.tiles_n, p.swizzle);\n"
        "    const uint r0 = p.m_start + rc.x * 64u;\n"
        "    const uint c0 = rc.y * 64u;\n"
        "    const uint m_lim = p.m_start + p.m_rows;\n"
        "    const uint sg_row = uint(sg) >> 1;\n"
        "    const uint sg_r = sg_row * 32u;\n"
        "    const uint sg_c = (uint(sg) & 1u) * 32u;\n"
        "\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
        "    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
        "    simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);\n"
        "    simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);\n"
        "\n"
        "    const uint stg_h = 64u * 24u + 16u * 72u;\n"
        "    stage_a64_f16(A, p.lda, p.trans_a, r0, m_lim, 0u, p.k, smh, tid);\n"
        "    stage_b64_f16(B, p.ldb, p.trans_b, c0, p.n, 0u, p.k, smh + 64u * 24u, tid);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint cur = 0u;\n"
        "    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {\n"
        "        const uint nxt = cur ^ 1u;\n"
        "        if (k0 + 16u < p.k) {\n"
        "            threadgroup half *sn = smh + nxt * stg_h;\n"
        "            stage_a64_f16(A, p.lda, p.trans_a, r0, m_lim, k0 + 16u, p.k, sn, tid);\n"
        "            stage_b64_f16(B, p.ldb, p.trans_b, c0, p.n, k0 + 16u, p.k, sn + 64u * 24u, tid);\n"
        "        }\n"
        "        threadgroup half *sc = smh + cur * stg_h;\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3;\n"
        "            simdgroup_load(a0, sc + (sg_r + 0u) * 24u + kk, 24u);\n"
        "            simdgroup_load(a1, sc + (sg_r + 8u) * 24u + kk, 24u);\n"
        "            simdgroup_load(a2, sc + (sg_r + 16u) * 24u + kk, 24u);\n"
        "            simdgroup_load(a3, sc + (sg_r + 24u) * 24u + kk, 24u);\n"
        "            simdgroup_load(b0, sc + 64u * 24u + kk * 72u + (sg_c + 0u), 72u);\n"
        "            simdgroup_load(b1, sc + 64u * 24u + kk * 72u + (sg_c + 8u), 72u);\n"
        "            simdgroup_load(b2, sc + 64u * 24u + kk * 72u + (sg_c + 16u), 72u);\n"
        "            simdgroup_load(b3, sc + 64u * 24u + kk * 72u + (sg_c + 24u), 72u);\n"
        "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c02, a0, b2, c02);\n"
        "            simdgroup_multiply_accumulate(c03, a0, b3, c03);\n"
        "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "            simdgroup_multiply_accumulate(c12, a1, b2, c12);\n"
        "            simdgroup_multiply_accumulate(c13, a1, b3, c13);\n"
        "            simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
        "            simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
        "            simdgroup_multiply_accumulate(c22, a2, b2, c22);\n"
        "            simdgroup_multiply_accumulate(c23, a2, b3, c23);\n"
        "            simdgroup_multiply_accumulate(c30, a3, b0, c30);\n"
        "            simdgroup_multiply_accumulate(c31, a3, b1, c31);\n"
        "            simdgroup_multiply_accumulate(c32, a3, b2, c32);\n"
        "            simdgroup_multiply_accumulate(c33, a3, b3, c33);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        cur = nxt;\n"
        "    }\n"
        "\n"
        "    // Two 32-row output bands so smf fits in 2176 floats (<= 2688 floats)\n"
        "    const uint c_str = 68u;\n"
        "    for (uint band = 0u; band < 2u; band++) {\n"
        "        if (sg_row == band) {\n"
        "            simdgroup_store(c00, smf + 0u * c_str + (sg_c + 0u), c_str);\n"
        "            simdgroup_store(c01, smf + 0u * c_str + (sg_c + 8u), c_str);\n"
        "            simdgroup_store(c02, smf + 0u * c_str + (sg_c + 16u), c_str);\n"
        "            simdgroup_store(c03, smf + 0u * c_str + (sg_c + 24u), c_str);\n"
        "            simdgroup_store(c10, smf + 8u * c_str + (sg_c + 0u), c_str);\n"
        "            simdgroup_store(c11, smf + 8u * c_str + (sg_c + 8u), c_str);\n"
        "            simdgroup_store(c12, smf + 8u * c_str + (sg_c + 16u), c_str);\n"
        "            simdgroup_store(c13, smf + 8u * c_str + (sg_c + 24u), c_str);\n"
        "            simdgroup_store(c20, smf + 16u * c_str + (sg_c + 0u), c_str);\n"
        "            simdgroup_store(c21, smf + 16u * c_str + (sg_c + 8u), c_str);\n"
        "            simdgroup_store(c22, smf + 16u * c_str + (sg_c + 16u), c_str);\n"
        "            simdgroup_store(c23, smf + 16u * c_str + (sg_c + 24u), c_str);\n"
        "            simdgroup_store(c30, smf + 24u * c_str + (sg_c + 0u), c_str);\n"
        "            simdgroup_store(c31, smf + 24u * c_str + (sg_c + 8u), c_str);\n"
        "            simdgroup_store(c32, smf + 24u * c_str + (sg_c + 16u), c_str);\n"
        "            simdgroup_store(c33, smf + 24u * c_str + (sg_c + 24u), c_str);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        const uint br = r0 + band * 32u;\n"
        "        for (uint idx = uint(tid); idx < 32u * 64u; idx += 128u) {\n"
        "            uint lr = idx >> 6;\n"
        "            uint lc = idx & 63u;\n"
        "            if (br + lr < m_lim && c0 + lc < p.n) {\n"
        "                float v = smf[lr * c_str + lc];\n"
        "                device half *dst = C + ulong(br + lr) * p.ldc + c0 + lc;\n"
        "                float o = (p.beta == 0.0f) ? (p.alpha * v)\n"
        "                                           : fma(p.alpha, v, p.beta * float(*dst));\n"
        "                *dst = half(o);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bmm_32x32_f16(device const half *A_all [[buffer(0)]],\n"
        "                          device const half *B_all [[buffer(1)]],\n"
        "                          device half *C_all [[buffer(2)]],\n"
        "                          constant BmmP &p [[buffer(3)]],\n"
        "                          uint2 tgp [[threadgroup_position_in_grid]],\n"
        "                          ushort tid [[thread_index_in_threadgroup]],\n"
        "                          ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sm_vec[360]; // 1440 floats >= 32*36 = 1152\n"
        "    threadgroup half *smh = (threadgroup half *)sm_vec;\n"
        "    threadgroup float *smf = (threadgroup float *)sm_vec;\n"
        "    const uint b_idx = p.b_start + tgp.y;\n"
        "    const uint a_b = (p.b_div > 1u) ? (b_idx / p.b_div) : b_idx;\n"
        "    device const half *A = A_all + ulong(a_b) * p.stride_a;\n"
        "    device const half *B = B_all + ulong(b_idx) * p.stride_b;\n"
        "    device half *C = C_all + ulong(b_idx) * p.stride_c;\n"
        "\n"
        "    uint2 rc = swizzle_tile(tgp.x, p.tiles_m, p.tiles_n, p.swizzle);\n"
        "    const uint r0 = p.m_start + rc.x * 32u;\n"
        "    const uint c0 = rc.y * 32u;\n"
        "    const uint m_lim = p.m_start + p.m_rows;\n"
        "    const uint sg_r = (uint(sg) >> 1) * 16u;\n"
        "    const uint sg_c = (uint(sg) & 1u) * 16u;\n"
        "\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    const uint stg_h = 32u * 24u + 16u * 40u;\n"
        "    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {\n"
        "        uint cur = (k0 >> 4) & 1u;\n"
        "        threadgroup half *sa = smh + cur * stg_h;\n"
        "        threadgroup half *sb = sa + 32u * 24u;\n"
        "        {\n"
        "            uint r = uint(tid) >> 2;\n"
        "            uint q = (uint(tid) & 3u) << 2;\n"
        "            half4 v(0.0h);\n"
        "            if (r0 + r < m_lim) {\n"
        "                for (uint e = 0u; e < 4u; e++) {\n"
        "                    if (k0 + q + e < p.k) {\n"
        "                        v[e] = (p.trans_a == 0u)\n"
        "                                   ? A[ulong(r0 + r) * p.lda + k0 + q + e]\n"
        "                                   : A[ulong(k0 + q + e) * p.lda + r0 + r];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            *(threadgroup half4 *)(sa + r * 24u + q) = v;\n"
        "        }\n"
        "        {\n"
        "            uint r = uint(tid) >> 3;\n"
        "            uint q = (uint(tid) & 7u) << 2;\n"
        "            half4 v(0.0h);\n"
        "            if (k0 + r < p.k) {\n"
        "                for (uint e = 0u; e < 4u; e++) {\n"
        "                    if (c0 + q + e < p.n) {\n"
        "                        v[e] = (p.trans_b == 0u)\n"
        "                                   ? B[ulong(k0 + r) * p.ldb + c0 + q + e]\n"
        "                                   : B[ulong(c0 + q + e) * p.ldb + k0 + r];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            *(threadgroup half4 *)(sb + r * 40u + q) = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_half8x8 a0, a1, b0, b1;\n"
        "            simdgroup_load(a0, sa + (sg_r + 0u) * 24u + kk, 24u);\n"
        "            simdgroup_load(a1, sa + (sg_r + 8u) * 24u + kk, 24u);\n"
        "            simdgroup_load(b0, sb + kk * 40u + (sg_c + 0u), 40u);\n"
        "            simdgroup_load(b1, sb + kk * 40u + (sg_c + 8u), 40u);\n"
        "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    const uint c_str = 36u;\n"
        "    simdgroup_store(c00, smf + (sg_r + 0u) * c_str + (sg_c + 0u), c_str);\n"
        "    simdgroup_store(c01, smf + (sg_r + 0u) * c_str + (sg_c + 8u), c_str);\n"
        "    simdgroup_store(c10, smf + (sg_r + 8u) * c_str + (sg_c + 0u), c_str);\n"
        "    simdgroup_store(c11, smf + (sg_r + 8u) * c_str + (sg_c + 8u), c_str);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = uint(tid); idx < 32u * 32u; idx += 128u) {\n"
        "        uint lr = idx >> 5;\n"
        "        uint lc = idx & 31u;\n"
        "        if (r0 + lr < m_lim && c0 + lc < p.n) {\n"
        "            float v = smf[lr * c_str + lc];\n"
        "            device half *dst = C + ulong(r0 + lr) * p.ldc + c0 + lc;\n"
        "            float o = (p.beta == 0.0f) ? (p.alpha * v)\n"
        "                                       : fma(p.alpha, v, p.beta * float(*dst));\n"
        "            *dst = half(o);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Single-Pass Fused 3D MTTKRP (Modes 0, 1, 2; Zero Khatri-Rao DRAM)\n"
        "// -------------------------------------------------------------------\n"
        "kernel void mttkrp_mode0_64x64(device const float *X [[buffer(0)]],\n"
        "                               device const float *B [[buffer(1)]],\n"
        "                               device const float *C [[buffer(2)]],\n"
        "                               device float *M_out [[buffer(3)]],\n"
        "                               constant MttkrpP &p [[buffer(4)]],\n"
        "                               uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                               ushort tid [[thread_index_in_threadgroup]],\n"
        "                               ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sm_vec[1184];\n"
        "    threadgroup float *sm = (threadgroup float *)sm_vec;\n"
        "    threadgroup float red_buf[128];\n"
        "\n"
        "    const uint r0 = tgp.x * 64u;\n"
        "    const uint i = p.r_start + tgp.y;\n"
        "    const uint js = tgp.z;\n"
        "    if (i >= p.r_end) return;\n"
        "    device const float *Xi = X + ulong(i) * ulong(p.d1) * ulong(p.d2);\n"
        "\n"
        "    const uint j_blocks = (p.d1 + 63u) >> 6;\n"
        "    const uint jb_lo = (j_blocks * js) / p.j_splits;\n"
        "    const uint jb_hi = (j_blocks * (js + 1u)) / p.j_splits;\n"
        "    const uint sg_r = (uint(sg) >> 1) * 32u;\n"
        "    const uint sg_c = (uint(sg) & 1u) * 32u;\n"
        "    const uint stg_elems = 64u * 20u + 16u * 68u;\n"
        "    const uint my_col = uint(tid) & 63u;\n"
        "    const uint my_half = uint(tid) >> 6;\n"
        "    float acc_m = 0.0f;\n"
        "\n"
        "    for (uint jb = jb_lo; jb < jb_hi; jb++) {\n"
        "        const uint j0 = jb * 64u;\n"
        "        simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
        "        simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
        "        simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);\n"
        "        simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);\n"
        "\n"
        "        stage_a64_f32(Xi, p.d2, 0u, j0, p.d1, 0u, p.d2, sm, tid);\n"
        "        stage_b64_f32(C, p.rank, 0u, r0, p.rank, 0u, p.d2, sm + 64u * 20u, tid);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cur = 0u;\n"
        "        for (uint k0 = 0u; k0 < p.d2; k0 += 16u) {\n"
        "            const uint nxt = cur ^ 1u;\n"
        "            if (k0 + 16u < p.d2) {\n"
        "                threadgroup float *sn = sm + nxt * stg_elems;\n"
        "                stage_a64_f32(Xi, p.d2, 0u, j0, p.d1, k0 + 16u, p.d2, sn, tid);\n"
        "                stage_b64_f32(C, p.rank, 0u, r0, p.rank, k0 + 16u, p.d2, sn + 64u * 20u, tid);\n"
        "            }\n"
        "            threadgroup float *sc = sm + cur * stg_elems;\n"
        "            MMA_64X64_STEP(sc, sc + 64u * 20u, 20u, 68u, sg_r, sg_c);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            cur = nxt;\n"
        "        }\n"
        "        const uint c_str = 68u;\n"
        "        simdgroup_store(c00, sm + (sg_r + 0u) * c_str + (sg_c + 0u), c_str);\n"
        "        simdgroup_store(c01, sm + (sg_r + 0u) * c_str + (sg_c + 8u), c_str);\n"
        "        simdgroup_store(c02, sm + (sg_r + 0u) * c_str + (sg_c + 16u), c_str);\n"
        "        simdgroup_store(c03, sm + (sg_r + 0u) * c_str + (sg_c + 24u), c_str);\n"
        "        simdgroup_store(c10, sm + (sg_r + 8u) * c_str + (sg_c + 0u), c_str);\n"
        "        simdgroup_store(c11, sm + (sg_r + 8u) * c_str + (sg_c + 8u), c_str);\n"
        "        simdgroup_store(c12, sm + (sg_r + 8u) * c_str + (sg_c + 16u), c_str);\n"
        "        simdgroup_store(c13, sm + (sg_r + 8u) * c_str + (sg_c + 24u), c_str);\n"
        "        simdgroup_store(c20, sm + (sg_r + 16u) * c_str + (sg_c + 0u), c_str);\n"
        "        simdgroup_store(c21, sm + (sg_r + 16u) * c_str + (sg_c + 8u), c_str);\n"
        "        simdgroup_store(c22, sm + (sg_r + 16u) * c_str + (sg_c + 16u), c_str);\n"
        "        simdgroup_store(c23, sm + (sg_r + 16u) * c_str + (sg_c + 24u), c_str);\n"
        "        simdgroup_store(c30, sm + (sg_r + 24u) * c_str + (sg_c + 0u), c_str);\n"
        "        simdgroup_store(c31, sm + (sg_r + 24u) * c_str + (sg_c + 8u), c_str);\n"
        "        simdgroup_store(c32, sm + (sg_r + 24u) * c_str + (sg_c + 16u), c_str);\n"
        "        simdgroup_store(c33, sm + (sg_r + 24u) * c_str + (sg_c + 24u), c_str);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (r0 + my_col < p.rank) {\n"
        "            const uint jj_start = my_half * 32u;\n"
        "            const uint jj_end = min(jj_start + 32u, p.d1 - j0);\n"
        "            for (uint jj = jj_start; jj < jj_end; jj++) {\n"
        "                acc_m = fma(sm[jj * c_str + my_col],\n"
        "                            B[ulong(j0 + jj) * p.rank + r0 + my_col], acc_m);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    red_buf[tid] = acc_m;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (my_half == 0u && r0 + my_col < p.rank) {\n"
        "        float tot = red_buf[my_col] + red_buf[my_col + 64u];\n"
        "        if (p.j_splits == 1u) {\n"
        "            M_out[ulong(i) * p.rank + r0 + my_col] = tot;\n"
        "        } else {\n"
        "            ulong out_rows = ulong(p.r_end - p.r_start);\n"
        "            M_out[(ulong(js) * out_rows + ulong(i - p.r_start)) * p.rank + r0 + my_col] = tot;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Compact 64x32 Mode-0 MTTKRP (64 threads, 2x1 simdgroups, high occupancy for R <= 32)\n"
        "kernel void mttkrp_mode0_64x32(device const float *X [[buffer(0)]],\n"
        "                               device const float *B [[buffer(1)]],\n"
        "                               device const float *C [[buffer(2)]],\n"
        "                               device float *M_out [[buffer(3)]],\n"
        "                               constant MttkrpP &p [[buffer(4)]],\n"
        "                               uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                               ushort tid [[thread_index_in_threadgroup]],\n"
        "                               ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    // 2 stages * (64*20 + 16*36) = 3712 floats = 14848 B (< 16 KiB!)\n"
        "    threadgroup float4 sm_vec[928];\n"
        "    threadgroup float *sm = (threadgroup float *)sm_vec;\n"
        "    threadgroup float red_buf[64];\n"
        "\n"
        "    const uint r0 = tgp.x * 32u;\n"
        "    const uint i = p.r_start + tgp.y;\n"
        "    const uint js = tgp.z;\n"
        "    if (i >= p.r_end) return;\n"
        "    device const float *Xi = X + ulong(i) * ulong(p.d1) * ulong(p.d2);\n"
        "\n"
        "    const uint j_blocks = (p.d1 + 63u) >> 6;\n"
        "    const uint jb_lo = (j_blocks * js) / p.j_splits;\n"
        "    const uint jb_hi = (j_blocks * (js + 1u)) / p.j_splits;\n"
        "    const uint sg_r = uint(sg) * 32u;\n"
        "    const uint stg_elems = 64u * 20u + 16u * 36u;\n"
        "    const uint my_col = uint(tid) & 31u;\n"
        "    const uint my_half = uint(tid) >> 5;\n"
        "    float acc_m = 0.0f;\n"
        "\n"
        "    for (uint jb = jb_lo; jb < jb_hi; jb++) {\n"
        "        const uint j0 = jb * 64u;\n"
        "        simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
        "        simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
        "        simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);\n"
        "        simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);\n"
        "\n"
        "        for (uint k0 = 0u; k0 < p.d2; k0 += 16u) {\n"
        "            uint cur = (k0 >> 4) & 1u;\n"
        "            threadgroup float *sa = sm + cur * stg_elems;\n"
        "            threadgroup float *sb = sa + 64u * 20u;\n"
        "            // 64x16 = 256 float4s -> 4 per thread (64 threads)\n"
        "            for (uint v = 0u; v < 4u; v++) {\n"
        "                uint idx = uint(tid) + v * 64u;\n"
        "                uint r = idx >> 2;\n"
        "                uint q = (idx & 3u) << 2;\n"
        "                float4 val(0.0f);\n"
        "                if (j0 + r < p.d1) {\n"
        "                    if (k0 + q + 4u <= p.d2) {\n"
        "                        val = float4(*(device const packed_float4 *)(Xi + ulong(j0 + r) * p.d2 + k0 + q));\n"
        "                    } else {\n"
        "                        for (uint e = 0u; e < 4u; e++) {\n"
        "                            if (k0 + q + e < p.d2) val[e] = Xi[ulong(j0 + r) * p.d2 + k0 + q + e];\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                *(threadgroup float4 *)(sa + r * 20u + q) = val;\n"
        "            }\n"
        "            // 16x32 = 128 float4s -> 2 per thread\n"
        "            for (uint v = 0u; v < 2u; v++) {\n"
        "                uint idx = uint(tid) + v * 64u;\n"
        "                uint r = idx >> 3;\n"
        "                uint q = (idx & 7u) << 2;\n"
        "                float4 val(0.0f);\n"
        "                if (k0 + r < p.d2) {\n"
        "                    if (r0 + q + 4u <= p.rank) {\n"
        "                        val = float4(*(device const packed_float4 *)(C + ulong(k0 + r) * p.rank + r0 + q));\n"
        "                    } else {\n"
        "                        for (uint e = 0u; e < 4u; e++) {\n"
        "                            if (r0 + q + e < p.rank) val[e] = C[ulong(k0 + r) * p.rank + r0 + q + e];\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                *(threadgroup float4 *)(sb + r * 36u + q) = val;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            MMA_64X64_STEP(sa, sb, 20u, 36u, sg_r, 0u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        const uint c_str = 36u;\n"
        "        simdgroup_store(c00, sm + (sg_r + 0u) * c_str + 0u, c_str);\n"
        "        simdgroup_store(c01, sm + (sg_r + 0u) * c_str + 8u, c_str);\n"
        "        simdgroup_store(c02, sm + (sg_r + 0u) * c_str + 16u, c_str);\n"
        "        simdgroup_store(c03, sm + (sg_r + 0u) * c_str + 24u, c_str);\n"
        "        simdgroup_store(c10, sm + (sg_r + 8u) * c_str + 0u, c_str);\n"
        "        simdgroup_store(c11, sm + (sg_r + 8u) * c_str + 8u, c_str);\n"
        "        simdgroup_store(c12, sm + (sg_r + 8u) * c_str + 16u, c_str);\n"
        "        simdgroup_store(c13, sm + (sg_r + 8u) * c_str + 24u, c_str);\n"
        "        simdgroup_store(c20, sm + (sg_r + 16u) * c_str + 0u, c_str);\n"
        "        simdgroup_store(c21, sm + (sg_r + 16u) * c_str + 8u, c_str);\n"
        "        simdgroup_store(c22, sm + (sg_r + 16u) * c_str + 16u, c_str);\n"
        "        simdgroup_store(c23, sm + (sg_r + 16u) * c_str + 24u, c_str);\n"
        "        simdgroup_store(c30, sm + (sg_r + 24u) * c_str + 0u, c_str);\n"
        "        simdgroup_store(c31, sm + (sg_r + 24u) * c_str + 8u, c_str);\n"
        "        simdgroup_store(c32, sm + (sg_r + 24u) * c_str + 16u, c_str);\n"
        "        simdgroup_store(c33, sm + (sg_r + 24u) * c_str + 24u, c_str);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (r0 + my_col < p.rank) {\n"
        "            const uint jj_start = my_half * 32u;\n"
        "            const uint jj_end = min(jj_start + 32u, p.d1 - j0);\n"
        "            for (uint jj = jj_start; jj < jj_end; jj++) {\n"
        "                acc_m = fma(sm[jj * c_str + my_col],\n"
        "                            B[ulong(j0 + jj) * p.rank + r0 + my_col], acc_m);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    red_buf[tid] = acc_m;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (my_half == 0u && r0 + my_col < p.rank) {\n"
        "        float tot = red_buf[my_col] + red_buf[my_col + 32u];\n"
        "        if (p.j_splits == 1u) {\n"
        "            M_out[ulong(i) * p.rank + r0 + my_col] = tot;\n"
        "        } else {\n"
        "            ulong out_rows = ulong(p.r_end - p.r_start);\n"
        "            M_out[(ulong(js) * out_rows + ulong(i - p.r_start)) * p.rank + r0 + my_col] = tot;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Mode-1 & Mode-2 Fused 3D MTTKRP: 32x32 persistent TG accumulator\n"
        "kernel void mttkrp_mode1_32x32(device const float *X [[buffer(0)]],\n"
        "                               device const float *A [[buffer(1)]],\n"
        "                               device const float *C [[buffer(2)]],\n"
        "                               device float *M_out [[buffer(3)]],\n"
        "                               constant MttkrpP &p [[buffer(4)]],\n"
        "                               uint2 tgp [[threadgroup_position_in_grid]],\n"
        "                               ushort tid [[thread_index_in_threadgroup]],\n"
        "                               ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float sm_M[32 * 36];\n"
        "    threadgroup float4 sm_vec[304]; // 1216 floats = 32*20 + 16*36\n"
        "    threadgroup float *sm = (threadgroup float *)sm_vec;\n"
        "    const uint r0 = tgp.x * 32u;\n"
        "    const uint j0 = p.r_start + tgp.y * 32u;\n"
        "    const uint sg_r = (uint(sg) >> 1) * 16u;\n"
        "    const uint sg_c = (uint(sg) & 1u) * 16u;\n"
        "\n"
        "    for (uint idx = uint(tid); idx < 32u * 32u; idx += 128u) {\n"
        "        sm_M[(idx >> 5) * 36u + (idx & 31u)] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint i = 0u; i < p.d0; i++) {\n"
        "        device const float *Xi = X + ulong(i) * ulong(p.d1) * ulong(p.d2);\n"
        "        simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "        for (uint k0 = 0u; k0 < p.d2; k0 += 16u) {\n"
        "            threadgroup float *sa = sm;\n"
        "            threadgroup float *sb = sm + 32u * 20u;\n"
        "            {\n"
        "                uint r = uint(tid) >> 2;\n"
        "                uint q = (uint(tid) & 3u) << 2;\n"
        "                float4 val(0.0f);\n"
        "                if (j0 + r < p.r_end) {\n"
        "                    for (uint e = 0u; e < 4u; e++) {\n"
        "                        if (k0 + q + e < p.d2) val[e] = Xi[ulong(j0 + r) * p.d2 + k0 + q + e];\n"
        "                    }\n"
        "                }\n"
        "                *(threadgroup float4 *)(sa + r * 20u + q) = val;\n"
        "            }\n"
        "            {\n"
        "                uint r = uint(tid) >> 3;\n"
        "                uint q = (uint(tid) & 7u) << 2;\n"
        "                float4 val(0.0f);\n"
        "                if (k0 + r < p.d2) {\n"
        "                    for (uint e = 0u; e < 4u; e++) {\n"
        "                        if (r0 + q + e < p.rank) val[e] = C[ulong(k0 + r) * p.rank + r0 + q + e];\n"
        "                    }\n"
        "                }\n"
        "                *(threadgroup float4 *)(sb + r * 36u + q) = val;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                simdgroup_float8x8 a0, a1, b0, b1;\n"
        "                simdgroup_load(a0, sa + (sg_r + 0u) * 20u + kk, 20u);\n"
        "                simdgroup_load(a1, sa + (sg_r + 8u) * 20u + kk, 20u);\n"
        "                simdgroup_load(b0, sb + kk * 36u + (sg_c + 0u), 36u);\n"
        "                simdgroup_load(b1, sb + kk * 36u + (sg_c + 8u), 36u);\n"
        "                simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "                simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "                simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "                simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        simdgroup_store(c00, sm + (sg_r + 0u) * 36u + (sg_c + 0u), 36u);\n"
        "        simdgroup_store(c01, sm + (sg_r + 0u) * 36u + (sg_c + 8u), 36u);\n"
        "        simdgroup_store(c10, sm + (sg_r + 8u) * 36u + (sg_c + 0u), 36u);\n"
        "        simdgroup_store(c11, sm + (sg_r + 8u) * 36u + (sg_c + 8u), 36u);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = uint(tid); idx < 32u * 32u; idx += 128u) {\n"
        "            uint lr = idx >> 5;\n"
        "            uint lc = idx & 31u;\n"
        "            if (j0 + lr < p.r_end && r0 + lc < p.rank) {\n"
        "                float av = A[ulong(i) * p.rank + r0 + lc];\n"
        "                sm_M[lr * 36u + lc] = fma(av, sm[lr * 36u + lc], sm_M[lr * 36u + lc]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint idx = uint(tid); idx < 32u * 32u; idx += 128u) {\n"
        "        uint lr = idx >> 5;\n"
        "        uint lc = idx & 31u;\n"
        "        if (j0 + lr < p.r_end && r0 + lc < p.rank) {\n"
        "            M_out[ulong(j0 + lr) * p.rank + r0 + lc] = sm_M[lr * 36u + lc];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mttkrp_mode2_32x32(device const float *X [[buffer(0)]],\n"
        "                               device const float *A [[buffer(1)]],\n"
        "                               device const float *B [[buffer(2)]],\n"
        "                               device float *M_out [[buffer(3)]],\n"
        "                               constant MttkrpP &p [[buffer(4)]],\n"
        "                               uint2 tgp [[threadgroup_position_in_grid]],\n"
        "                               ushort tid [[thread_index_in_threadgroup]],\n"
        "                               ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float sm_M[32 * 36];\n"
        "    threadgroup float4 sm_vec[304];\n"
        "    threadgroup float *sm = (threadgroup float *)sm_vec;\n"
        "    const uint r0 = tgp.x * 32u;\n"
        "    const uint k0 = p.r_start + tgp.y * 32u;\n"
        "    const uint sg_r = (uint(sg) >> 1) * 16u;\n"
        "    const uint sg_c = (uint(sg) & 1u) * 16u;\n"
        "\n"
        "    for (uint idx = uint(tid); idx < 32u * 32u; idx += 128u) {\n"
        "        sm_M[(idx >> 5) * 36u + (idx & 31u)] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint i = 0u; i < p.d0; i++) {\n"
        "        device const float *Xi = X + ulong(i) * ulong(p.d1) * ulong(p.d2);\n"
        "        simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "        for (uint j0 = 0u; j0 < p.d1; j0 += 16u) {\n"
        "            threadgroup float *sa = sm;\n"
        "            threadgroup float *sb = sm + 32u * 20u;\n"
        "            // Coalesced read along k into transposed sa[kk][jj]\n"
        "            for (uint v = 0u; v < 4u; v++) {\n"
        "                uint idx = uint(tid) + v * 128u;\n"
        "                uint jj = idx >> 5;\n"
        "                uint kk = idx & 31u;\n"
        "                float val = (j0 + jj < p.d1 && k0 + kk < p.r_end)\n"
        "                                ? Xi[ulong(j0 + jj) * p.d2 + k0 + kk]\n"
        "                                : 0.0f;\n"
        "                sa[kk * 20u + jj] = val;\n"
        "            }\n"
        "            {\n"
        "                uint r = uint(tid) >> 3;\n"
        "                uint q = (uint(tid) & 7u) << 2;\n"
        "                float4 val(0.0f);\n"
        "                if (j0 + r < p.d1) {\n"
        "                    for (uint e = 0u; e < 4u; e++) {\n"
        "                        if (r0 + q + e < p.rank) val[e] = B[ulong(j0 + r) * p.rank + r0 + q + e];\n"
        "                    }\n"
        "                }\n"
        "                *(threadgroup float4 *)(sb + r * 36u + q) = val;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint jj = 0u; jj < 16u; jj += 8u) {\n"
        "                simdgroup_float8x8 a0, a1, b0, b1;\n"
        "                simdgroup_load(a0, sa + (sg_r + 0u) * 20u + jj, 20u);\n"
        "                simdgroup_load(a1, sa + (sg_r + 8u) * 20u + jj, 20u);\n"
        "                simdgroup_load(b0, sb + jj * 36u + (sg_c + 0u), 36u);\n"
        "                simdgroup_load(b1, sb + jj * 36u + (sg_c + 8u), 36u);\n"
        "                simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "                simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "                simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "                simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        simdgroup_store(c00, sm + (sg_r + 0u) * 36u + (sg_c + 0u), 36u);\n"
        "        simdgroup_store(c01, sm + (sg_r + 0u) * 36u + (sg_c + 8u), 36u);\n"
        "        simdgroup_store(c10, sm + (sg_r + 8u) * 36u + (sg_c + 0u), 36u);\n"
        "        simdgroup_store(c11, sm + (sg_r + 8u) * 36u + (sg_c + 8u), 36u);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = uint(tid); idx < 32u * 32u; idx += 128u) {\n"
        "            uint lr = idx >> 5;\n"
        "            uint lc = idx & 31u;\n"
        "            if (k0 + lr < p.r_end && r0 + lc < p.rank) {\n"
        "                float av = A[ulong(i) * p.rank + r0 + lc];\n"
        "                sm_M[lr * 36u + lc] = fma(av, sm[lr * 36u + lc], sm_M[lr * 36u + lc]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint idx = uint(tid); idx < 32u * 32u; idx += 128u) {\n"
        "        uint lr = idx >> 5;\n"
        "        uint lc = idx & 31u;\n"
        "        if (k0 + lr < p.r_end && r0 + lc < p.rank) {\n"
        "            M_out[ulong(k0 + lr) * p.rank + r0 + lc] = sm_M[lr * 36u + lc];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mttkrp_reduce_f32(device const float *part [[buffer(0)]],\n"
        "                              device float *M_out [[buffer(1)]],\n"
        "                              constant MttkrpP &p [[buffer(2)]],\n"
        "                              uint gid [[thread_position_in_grid]]) {\n"
        "    const ulong rows = ulong(p.r_end - p.r_start);\n"
        "    const ulong n_el = rows * ulong(p.rank);\n"
        "    const ulong idx = ulong(gid);\n"
        "    if (idx >= n_el) return;\n"
        "    float sum = 0.0f;\n"
        "    for (uint js = 0u; js < p.j_splits; js++) {\n"
        "        sum += part[ulong(js) * n_el + idx];\n"
        "    }\n"
        "    const ulong row = idx / ulong(p.rank);\n"
        "    const ulong col = idx - row * ulong(p.rank);\n"
        "    M_out[(ulong(p.r_start) + row) * ulong(p.rank) + col] = sum;\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Pipelines (with Partial-Init ARC Cleanup)
// ---------------------------------------------------------------------------

typedef struct tensor_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib_perm;
    id<MTLLibrary> lib_mma;
    id<MTLComputePipelineState> perm_copy_1d_f32;
    id<MTLComputePipelineState> perm_copy_1d_f16;
    id<MTLComputePipelineState> perm_copy_1d_f64;
    id<MTLComputePipelineState> perm_bhtd_f32;
    id<MTLComputePipelineState> perm_bhtd_f16;
    id<MTLComputePipelineState> perm_bhtd_f64;
    id<MTLComputePipelineState> perm_mat2d_f32;
    id<MTLComputePipelineState> perm_mat2d_f16;
    id<MTLComputePipelineState> perm_mat2d_f64;
    id<MTLComputePipelineState> perm_gen_f32;
    id<MTLComputePipelineState> perm_gen_f16;
    id<MTLComputePipelineState> perm_gen_f64;
    id<MTLComputePipelineState> axpby_f32;
    id<MTLComputePipelineState> bmm_64x64_f32;
    id<MTLComputePipelineState> bmm_32x32_f32;
    id<MTLComputePipelineState> bmm_64x64_f16;
    id<MTLComputePipelineState> bmm_32x32_f16;
    id<MTLComputePipelineState> mttkrp_mode0_64x64;
    id<MTLComputePipelineState> mttkrp_mode0_64x32;
    id<MTLComputePipelineState> mttkrp_mode1_32x32;
    id<MTLComputePipelineState> mttkrp_mode2_32x32;
    id<MTLComputePipelineState> mttkrp_reduce_f32;
    struct tensor_gpu_cache *next;
} tensor_gpu_cache;

static pthread_mutex_t g_tensor_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static tensor_gpu_cache *g_tensor_cache_head = NULL;

static void clear_tensor_cache(tensor_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->lib_perm = nil;
    c->lib_mma = nil;
    c->perm_copy_1d_f32 = nil;
    c->perm_copy_1d_f16 = nil;
    c->perm_copy_1d_f64 = nil;
    c->perm_bhtd_f32 = nil;
    c->perm_bhtd_f16 = nil;
    c->perm_bhtd_f64 = nil;
    c->perm_mat2d_f32 = nil;
    c->perm_mat2d_f16 = nil;
    c->perm_mat2d_f64 = nil;
    c->perm_gen_f32 = nil;
    c->perm_gen_f16 = nil;
    c->perm_gen_f64 = nil;
    c->axpby_f32 = nil;
    c->bmm_64x64_f32 = nil;
    c->bmm_32x32_f32 = nil;
    c->bmm_64x64_f16 = nil;
    c->bmm_32x32_f16 = nil;
    c->mttkrp_mode0_64x64 = nil;
    c->mttkrp_mode0_64x32 = nil;
    c->mttkrp_mode1_32x32 = nil;
    c->mttkrp_mode2_32x32 = nil;
    c->mttkrp_reduce_f32 = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            NSString *name, char *msg,
                                            size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msz, "missing Metal kernel function");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to build Metal pipeline");
    }
    return pso;
}

static tensor_gpu_cache *get_tensor_gpu_cache(id<MTLDevice> dev, char *msg,
                                              size_t msz)
{
    pthread_mutex_lock(&g_tensor_cache_lock);
    for (tensor_gpu_cache *p = g_tensor_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_tensor_cache_lock);
            return p;
        }
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;

    NSError *err = nil;
    id<MTLLibrary> lib_perm = [dev newLibraryWithSource:tensor_perm_metal_source()
                                                options:opts
                                                  error:&err];
    if (lib_perm == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile tensor permute Metal library");
        pthread_mutex_unlock(&g_tensor_cache_lock);
        return NULL;
    }
    err = nil;
    id<MTLLibrary> lib_mma = [dev newLibraryWithSource:tensor_mma_metal_source()
                                               options:opts
                                                 error:&err];
    if (lib_mma == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile tensor MMA Metal library");
        pthread_mutex_unlock(&g_tensor_cache_lock);
        return NULL;
    }

    tensor_gpu_cache *node =
        (tensor_gpu_cache *)calloc(1u, sizeof(tensor_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating tensor GPU cache");
        pthread_mutex_unlock(&g_tensor_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib_perm = lib_perm;
    node->lib_mma = lib_mma;
    node->perm_copy_1d_f32 = make_pso(dev, lib_perm, @"perm_copy_1d_f32", msg, msz);
    node->perm_copy_1d_f16 = make_pso(dev, lib_perm, @"perm_copy_1d_f16", msg, msz);
    node->perm_copy_1d_f64 = make_pso(dev, lib_perm, @"perm_copy_1d_f64", msg, msz);
    node->perm_bhtd_f32 = make_pso(dev, lib_perm, @"perm_bhtd_f32", msg, msz);
    node->perm_bhtd_f16 = make_pso(dev, lib_perm, @"perm_bhtd_f16", msg, msz);
    node->perm_bhtd_f64 = make_pso(dev, lib_perm, @"perm_bhtd_f64", msg, msz);
    node->perm_mat2d_f32 = make_pso(dev, lib_perm, @"perm_mat2d_f32", msg, msz);
    node->perm_mat2d_f16 = make_pso(dev, lib_perm, @"perm_mat2d_f16", msg, msz);
    node->perm_mat2d_f64 = make_pso(dev, lib_perm, @"perm_mat2d_f64", msg, msz);
    node->perm_gen_f32 = make_pso(dev, lib_perm, @"perm_gen_f32", msg, msz);
    node->perm_gen_f16 = make_pso(dev, lib_perm, @"perm_gen_f16", msg, msz);
    node->perm_gen_f64 = make_pso(dev, lib_perm, @"perm_gen_f64", msg, msz);
    node->axpby_f32 = make_pso(dev, lib_perm, @"axpby_f32", msg, msz);
    node->bmm_64x64_f32 = make_pso(dev, lib_mma, @"bmm_64x64_f32", msg, msz);
    node->bmm_32x32_f32 = make_pso(dev, lib_mma, @"bmm_32x32_f32", msg, msz);
    node->bmm_64x64_f16 = make_pso(dev, lib_mma, @"bmm_64x64_f16", msg, msz);
    node->bmm_32x32_f16 = make_pso(dev, lib_mma, @"bmm_32x32_f16", msg, msz);
    node->mttkrp_mode0_64x64 =
        make_pso(dev, lib_mma, @"mttkrp_mode0_64x64", msg, msz);
    node->mttkrp_mode0_64x32 =
        make_pso(dev, lib_mma, @"mttkrp_mode0_64x32", msg, msz);
    node->mttkrp_mode1_32x32 =
        make_pso(dev, lib_mma, @"mttkrp_mode1_32x32", msg, msz);
    node->mttkrp_mode2_32x32 =
        make_pso(dev, lib_mma, @"mttkrp_mode2_32x32", msg, msz);
    node->mttkrp_reduce_f32 =
        make_pso(dev, lib_mma, @"mttkrp_reduce_f32", msg, msz);

    const int ok = (node->perm_copy_1d_f32 != nil && node->perm_copy_1d_f16 != nil &&
                    node->perm_copy_1d_f64 != nil && node->perm_bhtd_f32 != nil &&
                    node->perm_bhtd_f16 != nil && node->perm_bhtd_f64 != nil &&
                    node->perm_mat2d_f32 != nil && node->perm_mat2d_f16 != nil &&
                    node->perm_mat2d_f64 != nil && node->perm_gen_f32 != nil &&
                    node->perm_gen_f16 != nil && node->perm_gen_f64 != nil &&
                    node->axpby_f32 != nil && node->bmm_64x64_f32 != nil &&
                    node->bmm_32x32_f32 != nil && node->bmm_64x64_f16 != nil &&
                    node->bmm_32x32_f16 != nil &&
                    node->mttkrp_mode0_64x64 != nil &&
                    node->mttkrp_mode0_64x32 != nil &&
                    node->mttkrp_mode1_32x32 != nil &&
                    node->mttkrp_mode2_32x32 != nil &&
                    node->mttkrp_reduce_f32 != nil);
    if (!ok) {
        clear_tensor_cache(node);
        free(node);
        pthread_mutex_unlock(&g_tensor_cache_lock);
        return NULL;
    }

    node->next = g_tensor_cache_head;
    g_tensor_cache_head = node;
    pthread_mutex_unlock(&g_tensor_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    TSC_PRIV_A = 0,
    TSC_PRIV_B = 1,
    TSC_PRIV_C = 2,
    TSC_PRIV_C2 = 3,
    TSC_PRIV_RED = 4,
    TSC_PRIV_COUNT = 5
};

@interface BmTensorScratch : NSObject {
  @public
    id<MTLBuffer> _priv[TSC_PRIV_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmTensorScratch
- (void)dealloc
{
    for (int i = 0; i < TSC_PRIV_COUNT; i++) {
        _priv[i] = nil;
    }
}
@end

static int ensure_t_priv(BmTensorScratch *sc, id<MTLDevice> dev, int slot,
                         size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

@interface BmTensorScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmTensorScratch *> *_slots;
}
- (BmTensorScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmTensorScratch *)sc;
@end

@implementation BmTensorScratchPool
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
- (BmTensorScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmTensorScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmTensorScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmTensorScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmTensorScratch *)sc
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
// Engine Handle, Synchronization, & Shape-Key-Aware Adaptive Hetero State
// ---------------------------------------------------------------------------

enum {
    TENSOR_OP_PERM_F32 = 0,
    TENSOR_OP_PERM_F16 = 1,
    TENSOR_OP_PERM_F64 = 2,
    TENSOR_OP_BMM_F32 = 3,
    TENSOR_OP_BMM_F16 = 4,
    TENSOR_OP_TTM_F32 = 5,
    TENSOR_OP_MTTKRP_F32 = 6,
    TENSOR_OP_CONTRACT_F32 = 7,
    TENSOR_OP_COUNT = 8
};

typedef struct tensor_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t recal_done;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} tensor_hetero_state;

struct bm_gpu_tensor {
    bm_tensor_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    tensor_gpu_cache *cache;
    BmTensorScratch *sync_scratch;
    BmTensorScratchPool *encode_pool;
    float user_split_frac;
    tensor_hetero_state hetero[TENSOR_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_tensor *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + TENSOR_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_tensor *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(eng, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * TENSOR_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = TENSOR_HETERO_RATE_WEIGHT * cur +
                (1.0 - TENSOR_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > TENSOR_HETERO_OH_CAP_NS) {
        return;
    }
    if (*slot <= 0.0 || (double)ns * TENSOR_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = TENSOR_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - TENSOR_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_tensor *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) {
        return 0;
    }
    tensor_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < TENSOR_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_tensor *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) {
            f = 0.001;
        }
        if (f > 0.999) {
            f = 0.999;
        }
        return f;
    }
    tensor_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
        tr->recal_done = 0u;
        tr->analytical_pending = 0u;
        tr->gpu_frac = init_frac;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_launch_ns = 0.0;
    }
    if (tr->analytical_pending != 0u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0 && total_work > 0.0) {
        tr->analytical_pending = 0u;
        const double denom = tr->gpu_rate + tr->cpu_rate;
        double f = (tr->gpu_rate / denom) *
                   (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < TENSOR_HETERO_MIN_FRAC) {
            f = TENSOR_HETERO_MIN_FRAC;
        }
        if (f > TENSOR_HETERO_MAX_FRAC) {
            f = TENSOR_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) > TENSOR_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_tensor *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) {
        return;
    }
    tensor_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        return;
    }
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) {
        return;
    }
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    const double total_work = gpu_work + cpu_work;
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            const uint64_t gpu_exec_ns = ge - gs;
            update_rate(&tr->gpu_rate, gpu_work, gpu_exec_ns);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < TENSOR_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u) {
                double nf = tr->gpu_frac + 0.04;
                if (nf > TENSOR_HETERO_MAX_FRAC) {
                    nf = TENSOR_HETERO_MAX_FRAC;
                }
                tr->gpu_frac = nf;
            } else if (tr->early_streak >= 3u) {
                double nf = tr->gpu_frac + 0.008;
                if (nf > TENSOR_HETERO_MAX_FRAC) {
                    nf = TENSOR_HETERO_MAX_FRAC;
                }
                tr->gpu_frac = nf;
                tr->early_streak = 0u;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= TENSOR_HETERO_MIN_FRAC + 1e-6 &&
            tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double step = -0.20 * (diff / scale);
            if (step < -0.08) {
                step = -0.08;
            }
            double nf = tr->gpu_frac + step;
            if (nf < TENSOR_HETERO_MIN_FRAC) {
                nf = TENSOR_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = nf;
        }
    }
}

bm_status bm_gpu_tensor_create(void *device, void *queue, bm_tensor_mode mode,
                               bm_gpu_tensor **out, char *message,
                               size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    if (mode != BM_TENSOR_AUTO && mode != BM_TENSOR_GPU &&
        mode != BM_TENSOR_CPU && mode != BM_TENSOR_HETERO) {
        set_msg(message, message_size, "invalid bm_tensor_mode");
        return BM_ERR_ARG;
    }

    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev != nil && q != nil && q.device != dev) {
        set_msg(message, message_size, "queue device does not match device");
        return BM_ERR_ARG;
    }
    if (dev == nil && q != nil) {
        dev = q.device;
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
            set_msg(message, message_size, "failed to create command queue");
            return BM_ERR_METAL;
        }
    }

    tensor_gpu_cache *cache = get_tensor_gpu_cache(dev, message, message_size);
    if (cache == NULL) {
        return BM_ERR_METAL;
    }

    id<MTLSharedEvent> ev = [dev newSharedEvent];
    BmTensorScratch *sync_sc = [[BmTensorScratch alloc] init];
    BmTensorScratchPool *pool = [[BmTensorScratchPool alloc] init];
    if (ev == nil || sync_sc == nil || pool == nil) {
        set_msg(message, message_size, "failed to allocate Metal sync state");
        return BM_ERR_METAL;
    }

    bm_gpu_tensor *eng = (bm_gpu_tensor *)calloc(1u, sizeof(bm_gpu_tensor));
    if (eng == NULL) {
        set_msg(message, message_size, "out of memory allocating bm_gpu_tensor");
        return BM_ERR_MEMORY;
    }
    eng->mode = mode;
    eng->dev = dev;
    eng->queue = q;
    eng->event = ev;
    eng->signal = 0ull;
    eng->cache = cache;
    eng->sync_scratch = sync_sc;
    eng->encode_pool = pool;
    eng->user_split_frac = 0.0f;
    pthread_mutex_init(&eng->lock, NULL);

    *out = eng;
    return BM_OK;
}

void bm_gpu_tensor_free(bm_gpu_tensor *eng)
{
    if (eng == NULL) {
        return;
    }
    pthread_mutex_destroy(&eng->lock);
    eng->dev = nil;
    eng->queue = nil;
    eng->event = nil;
    eng->sync_scratch = nil;
    eng->encode_pool = nil;
    free(eng);
}

bm_status bm_gpu_tensor_set_split(bm_gpu_tensor *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    if (gpu_frac == 0.0f) {
        eng->user_split_frac = 0.0f;
        memset(eng->hetero, 0, sizeof eng->hetero);
    } else {
        eng->user_split_frac = gpu_frac;
    }
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Host Helpers: Permute Axis Resolution & Collapse
// ---------------------------------------------------------------------------

typedef struct gpu_perm_plan {
    uint32_t orig_ndim;
    uint32_t orig_out0;
    uint64_t orig_in_str0;
    uint64_t orig_out_str0;
    int orig_out0_outermost;
    uint64_t in_span;
    uint64_t out_span;

    uint32_t c_ndim;
    uint64_t c_shape[BM_TENSOR_MAX_NDIM];
    uint64_t c_istr[BM_TENSOR_MAX_NDIM];
    uint64_t c_ostr[BM_TENSOR_MAX_NDIM];
    uint64_t in_base;
    uint64_t out_base;
    uint64_t total;
} gpu_perm_plan;

static bm_status build_gpu_perm_plan(const bm_tensor_permute_desc *desc,
                                     uint32_t out0_start, uint32_t out0_end,
                                     int use_full, gpu_perm_plan *pl)
{
    memset(pl, 0, sizeof *pl);
    bm_status st =
        bm_tensor_permute_spans(desc, &pl->in_span, &pl->out_span);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t nd = desc->ndim;
    int has_in = 0, has_out = 0;
    for (uint32_t d = 0u; d < nd; d++) {
        if (desc->in_strides[d] != 0ull) {
            has_in = 1;
        }
        if (desc->out_strides[d] != 0ull) {
            has_out = 1;
        }
    }
    uint64_t raw_in[BM_TENSOR_MAX_NDIM];
    if (!has_in) {
        uint64_t s = 1ull;
        for (uint32_t i = nd; i > 0u; i--) {
            raw_in[i - 1u] = s;
            s *= desc->shape[i - 1u];
        }
    } else {
        for (uint32_t d = 0u; d < nd; d++) {
            raw_in[d] = desc->in_strides[d];
        }
    }
    uint32_t oshp[BM_TENSOR_MAX_NDIM];
    uint64_t istr[BM_TENSOR_MAX_NDIM];
    uint64_t ostr[BM_TENSOR_MAX_NDIM];
    for (uint32_t d = 0u; d < nd; d++) {
        oshp[d] = desc->shape[desc->perm[d]];
        istr[d] = raw_in[desc->perm[d]];
    }
    if (!has_out) {
        uint64_t s = 1ull;
        for (uint32_t i = nd; i > 0u; i--) {
            ostr[i - 1u] = s;
            s *= oshp[i - 1u];
        }
    } else {
        for (uint32_t d = 0u; d < nd; d++) {
            ostr[d] = desc->out_strides[d];
        }
    }

    pl->orig_ndim = nd;
    pl->orig_out0 = oshp[0];
    pl->orig_in_str0 = istr[0];
    pl->orig_out_str0 = ostr[0];
    // Verify axis 0 is strictly the outermost output axis (slices [0, g) and
    // [g, oshp[0]) occupy non-interleaved byte ranges).
    uint64_t inner_max = 0ull;
    for (uint32_t d = 1u; d < nd; d++) {
        inner_max += (uint64_t)(oshp[d] - 1u) * ostr[d];
    }
    pl->orig_out0_outermost = (ostr[0] > inner_max) ? 1 : 0;

    if (use_full) {
        out0_start = 0u;
        out0_end = oshp[0];
    }
    if (out0_start > out0_end || out0_end > oshp[0]) {
        return BM_ERR_ARG;
    }
    pl->in_base = (uint64_t)out0_start * istr[0];
    pl->out_base = (uint64_t)out0_start * ostr[0];

    uint32_t n = 0u;
    uint64_t shp[BM_TENSOR_MAX_NDIM];
    uint64_t is[BM_TENSOR_MAX_NDIM];
    uint64_t os[BM_TENSOR_MAX_NDIM];
    for (uint32_t d = 0u; d < nd; d++) {
        uint64_t ext = (d == 0u) ? (uint64_t)(out0_end - out0_start)
                                 : (uint64_t)oshp[d];
        if (ext == 1ull) {
            continue;
        }
        shp[n] = ext;
        is[n] = istr[d];
        os[n] = ostr[d];
        n++;
    }
    if (n == 0u) {
        pl->c_ndim = 1u;
        pl->c_shape[0] = 1ull;
        pl->c_istr[0] = 1ull;
        pl->c_ostr[0] = 1ull;
        pl->total = 1ull;
        return BM_OK;
    }
    uint32_t m = 0u;
    pl->c_shape[0] = shp[0];
    pl->c_istr[0] = is[0];
    pl->c_ostr[0] = os[0];
    for (uint32_t d = 1u; d < n; d++) {
        if (pl->c_ostr[m] == os[d] * shp[d] &&
            pl->c_istr[m] == is[d] * shp[d]) {
            pl->c_shape[m] *= shp[d];
            pl->c_istr[m] = is[d];
            pl->c_ostr[m] = os[d];
        } else {
            m++;
            pl->c_shape[m] = shp[d];
            pl->c_istr[m] = is[d];
            pl->c_ostr[m] = os[d];
        }
    }
    pl->c_ndim = m + 1u;
    uint64_t tot = 1ull;
    for (uint32_t d = 0u; d < pl->c_ndim; d++) {
        tot *= pl->c_shape[d];
    }
    pl->total = tot;
    return BM_OK;
}

static bm_status encode_permute_on_cb(bm_gpu_tensor *eng,
                                      id<MTLCommandBuffer> cb,
                                      const gpu_perm_plan *pl,
                                      bm_tensor_dtype dt, id<MTLBuffer> in_buf,
                                      size_t in_off, id<MTLBuffer> out_buf,
                                      size_t out_off)
{
    tensor_gpu_cache *c = eng->cache;
    const size_t eb = (dt == BM_TENSOR_F64)
                          ? sizeof(double)
                          : ((dt == BM_TENSOR_F16) ? sizeof(uint16_t)
                                                   : sizeof(float));
    const uint32_t nd = pl->c_ndim;

    // Fast path 1: 1D contiguous copy
    if (nd == 1u && pl->c_istr[0] == 1ull && pl->c_ostr[0] == 1ull) {
        id<MTLComputePipelineState> pso =
            (dt == BM_TENSOR_F32)
                ? c->perm_copy_1d_f32
                : ((dt == BM_TENSOR_F16) ? c->perm_copy_1d_f16
                                         : c->perm_copy_1d_f64);
        const uint64_t step = (dt == BM_TENSOR_F64) ? 2ull : 4ull;
        const uint64_t n_thr = (pl->c_shape[0] + step - 1ull) / step;
        if (n_thr > UINT32_MAX) {
            return BM_ERR_RANGE;
        }
        const uint32_t tg = clamp_tg(pso, 256u);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        gpu_perm_copy_p p = {.count = pl->c_shape[0]};
        [enc setComputePipelineState:pso];
        [enc setBuffer:in_buf offset:in_off + (size_t)pl->in_base * eb atIndex:0];
        [enc setBuffer:out_buf offset:out_off + (size_t)pl->out_base * eb atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n_thr, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    // Fast path 2: Innermost contiguous vector copy [outer..., T, H, D]
    if (nd >= 2u && pl->c_istr[nd - 1u] == 1ull && pl->c_ostr[nd - 1u] == 1ull &&
        pl->c_shape[nd - 1u] <= UINT32_MAX) {
        id<MTLComputePipelineState> pso =
            (dt == BM_TENSOR_F32)
                ? c->perm_bhtd_f32
                : ((dt == BM_TENSOR_F16) ? c->perm_bhtd_f16
                                         : c->perm_bhtd_f64);
        const uint32_t tg_threads = 128u;
        if (!pso_supports_tg(pso, tg_threads)) {
            return BM_ERR_UNSUPPORTED;
        }
        gpu_perm_bhtd_p p;
        memset(&p, 0, sizeof p);
        p.in_base = pl->in_base;
        p.out_base = pl->out_base;
        p.D = (uint32_t)pl->c_shape[nd - 1u];
        uint32_t outer_end = 0u;
        if (nd >= 3u && pl->c_shape[nd - 2u] <= UINT32_MAX &&
            pl->c_shape[nd - 3u] <= UINT32_MAX) {
            p.H = (uint32_t)pl->c_shape[nd - 2u];
            p.T = (uint32_t)pl->c_shape[nd - 3u];
            p.is_h = pl->c_istr[nd - 2u];
            p.is_t = pl->c_istr[nd - 3u];
            p.os_h = pl->c_ostr[nd - 2u];
            p.os_t = pl->c_ostr[nd - 3u];
            outer_end = nd - 3u;
        } else if (pl->c_shape[nd - 2u] <= UINT32_MAX) {
            p.H = 1u;
            p.T = (uint32_t)pl->c_shape[nd - 2u];
            p.is_h = 0ull;
            p.is_t = pl->c_istr[nd - 2u];
            p.os_h = 0ull;
            p.os_t = pl->c_ostr[nd - 2u];
            outer_end = nd - 2u;
        } else {
            goto fallback_gen;
        }
        uint64_t ob = 1ull;
        for (uint32_t d = 0u; d < outer_end; d++) {
            p.oshape[d] = pl->c_shape[d];
            p.oistr[d] = pl->c_istr[d];
            p.oostr[d] = pl->c_ostr[d];
            ob *= pl->c_shape[d];
        }
        if (ob > UINT32_MAX) {
            goto fallback_gen;
        }
        p.outer_ndim = outer_end;
        p.outer_b = ob;

        // Check strict vector alignment for float4 (16B) / half4 (8B)
        int av = 0;
        if (dt == BM_TENSOR_F32 || dt == BM_TENSOR_F16) {
            const size_t align_b = (dt == BM_TENSOR_F32) ? 16u : 8u;
            av = ((in_off % align_b) == 0u && (out_off % align_b) == 0u &&
                  (p.in_base & 3ull) == 0ull && (p.out_base & 3ull) == 0ull &&
                  (p.D & 3u) == 0u && (p.is_t & 3ull) == 0ull &&
                  (p.is_h & 3ull) == 0ull && (p.os_t & 3ull) == 0ull &&
                  (p.os_h & 3ull) == 0ull);
            for (uint32_t d = 0u; av && d < outer_end; d++) {
                if ((p.oistr[d] & 3ull) != 0ull || (p.oostr[d] & 3ull) != 0ull) {
                    av = 0;
                }
            }
        }
        p.aligned_vec = (uint32_t)av;
        const uint32_t work_d = av ? (p.D >> 2) : p.D;
        uint32_t rt = 4u;
        if (work_d >= 32u) {
            rt = 32u;
        } else if (work_d >= 16u) {
            rt = 16u;
        } else if (work_d >= 8u) {
            rt = 8u;
        }
        p.row_threads = rt;
        p.tile_t = tg_threads / rt;
        p.tile_h = (p.H >= 8u) ? 8u : p.H;
        const uint32_t gx = (p.H + p.tile_h - 1u) / p.tile_h;
        const uint32_t gy = (p.T + p.tile_t - 1u) / p.tile_t;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:in_buf offset:in_off atIndex:0];
        [enc setBuffer:out_buf offset:out_off atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, (NSUInteger)ob)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    // Fast path 3: Bank-free 32x32 (+1 stride) batched 2D matrix transpose
    if (nd >= 2u && pl->c_istr[nd - 2u] == 1ull && pl->c_ostr[nd - 1u] == 1ull &&
        pl->c_shape[nd - 2u] <= UINT32_MAX &&
        pl->c_shape[nd - 1u] <= UINT32_MAX) {
        id<MTLComputePipelineState> pso =
            (dt == BM_TENSOR_F32)
                ? c->perm_mat2d_f32
                : ((dt == BM_TENSOR_F16) ? c->perm_mat2d_f16
                                         : c->perm_mat2d_f64);
        if (!pso_supports_tg(pso, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
        gpu_perm_mat2d_p p;
        memset(&p, 0, sizeof p);
        p.in_base = pl->in_base;
        p.out_base = pl->out_base;
        p.o_rows = (uint32_t)pl->c_shape[nd - 2u];
        p.o_cols = (uint32_t)pl->c_shape[nd - 1u];
        p.in_col_str = pl->c_istr[nd - 1u];
        p.out_row_str = pl->c_ostr[nd - 2u];
        p.outer_ndim = nd - 2u;
        uint64_t ob = 1ull;
        for (uint32_t d = 0u; d < p.outer_ndim; d++) {
            p.oshape[d] = pl->c_shape[d];
            p.oistr[d] = pl->c_istr[d];
            p.oostr[d] = pl->c_ostr[d];
            ob *= pl->c_shape[d];
        }
        if (ob > UINT32_MAX) {
            goto fallback_gen;
        }
        p.outer_b = ob;
        const uint32_t gx = (p.o_cols + 31u) >> 5;
        const uint32_t gy = (p.o_rows + 31u) >> 5;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:in_buf offset:in_off atIndex:0];
        [enc setBuffer:out_buf offset:out_off atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, (NSUInteger)ob)
            threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

fallback_gen:;
    if (pl->total > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    id<MTLComputePipelineState> pso =
        (dt == BM_TENSOR_F32)
            ? c->perm_gen_f32
            : ((dt == BM_TENSOR_F16) ? c->perm_gen_f16 : c->perm_gen_f64);
    const uint32_t tg = clamp_tg(pso, 256u);
    gpu_perm_gen_p p;
    memset(&p, 0, sizeof p);
    p.in_base = pl->in_base;
    p.out_base = pl->out_base;
    p.total = pl->total;
    p.ndim = pl->c_ndim;
    for (uint32_t d = 0u; d < pl->c_ndim; d++) {
        p.shape[d] = pl->c_shape[d];
        p.istr[d] = pl->c_istr[d];
        p.ostr[d] = pl->c_ostr[d];
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_buf offset:in_off atIndex:0];
    [enc setBuffer:out_buf offset:out_off atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)pl->total, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Host Helper: Single-Dispatch 3D Batched GEMM Encoding
// ---------------------------------------------------------------------------

static bm_status encode_bmm_on_cb(bm_gpu_tensor *eng, id<MTLCommandBuffer> cb,
                                  const bm_tensor_bmm_desc *desc,
                                  bm_tensor_dtype dt, uint32_t b_start,
                                  uint32_t b_count, uint32_t m_start,
                                  uint32_t m_rows, uint32_t b_div,
                                  id<MTLBuffer> a_buf, size_t a_off,
                                  id<MTLBuffer> b_buf, size_t b_off,
                                  id<MTLBuffer> c_buf, size_t c_off)
{
    if (b_count == 0u || m_rows == 0u) {
        return BM_OK;
    }
    tensor_gpu_cache *c = eng->cache;
    const uint32_t ta = desc->trans_a != 0u ? 1u : 0u;
    const uint32_t tb = desc->trans_b != 0u ? 1u : 0u;
    const uint32_t lda = desc->lda != 0u ? desc->lda : (ta ? desc->m : desc->k);
    const uint32_t ldb = desc->ldb != 0u ? desc->ldb : (tb ? desc->k : desc->n);
    const uint32_t ldc = desc->ldc != 0u ? desc->ldc : desc->n;
    const uint64_t sc = (desc->batch > 1u && desc->stride_c == 0ull)
                            ? (uint64_t)desc->m * ldc
                            : desc->stride_c;

    const uint32_t tm64 = (m_rows + 63u) >> 6;
    const uint32_t tn64 = (desc->n + 63u) >> 6;
    const uint64_t grid64 = (uint64_t)b_count * tm64 * tn64;
    const int use_64 = (m_rows >= 48u && desc->n >= 48u && grid64 >= 40ull) ||
                       (m_rows >= 64u && desc->n >= 64u && grid64 >= 16ull);
    const uint32_t tile = use_64 ? 64u : 32u;
    id<MTLComputePipelineState> pso =
        (dt == BM_TENSOR_F32)
            ? (use_64 ? c->bmm_64x64_f32 : c->bmm_32x32_f32)
            : (use_64 ? c->bmm_64x64_f16 : c->bmm_32x32_f16);
    if (!pso_supports_tg(pso, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const uint32_t tm = (m_rows + tile - 1u) / tile;
    const uint32_t tn = (desc->n + tile - 1u) / tile;
    const uint64_t tiles_mn = (uint64_t)tm * tn;
    if (tiles_mn > UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    gpu_bmm_p p;
    memset(&p, 0, sizeof p);
    p.batch = desc->batch;
    p.b_start = b_start;
    p.m_start = m_start;
    p.m_rows = m_rows;
    p.m = desc->m;
    p.n = desc->n;
    p.k = desc->k;
    p.trans_a = ta;
    p.trans_b = tb;
    p.lda = lda;
    p.ldb = ldb;
    p.ldc = ldc;
    p.tiles_m = tm;
    p.tiles_n = tn;
    p.swizzle = (tm >= 4u && tn >= 4u) ? 4u : 1u;
    p.b_div = b_div;
    p.stride_a = desc->stride_a;
    p.stride_b = desc->stride_b;
    p.stride_c = sc;
    p.alpha = (float)desc->alpha;
    p.beta = (float)desc->beta;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_buf offset:a_off atIndex:0];
    [enc setBuffer:b_buf offset:b_off atIndex:1];
    [enc setBuffer:c_buf offset:c_off atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tiles_mn, b_count, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Host Helper: Contract Classification & GPU Encoding
// ---------------------------------------------------------------------------

typedef struct gpu_contract_plan {
    int fast_kind; // 0=general, 1=direct, 2=swapped, 3=semi-batch
    uint32_t fast_ta;
    uint32_t fast_tb;
    uint32_t semi_outer_b;
    uint32_t semi_inner_i;
    uint64_t B_sz, M_sz, N_sz, K_sz;
    uint64_t a_elems, b_elems, c_elems;
    int need_perm_a, need_perm_b, need_perm_c;
    uint32_t gen_ta, gen_tb;
    bm_tensor_permute_desc perm_a, perm_b, perm_c;
} gpu_contract_plan;

static int gpu_find_lbl(const uint32_t *arr, uint32_t n, uint32_t lbl)
{
    for (uint32_t i = 0u; i < n; i++) {
        if (arr[i] == lbl) {
            return (int)i;
        }
    }
    return -1;
}

static int gpu_seq_eq(const uint32_t *arr, uint32_t start, const uint32_t *want,
                      uint32_t count)
{
    for (uint32_t i = 0u; i < count; i++) {
        if (arr[start + i] != want[i]) {
            return 0;
        }
    }
    return 1;
}

static bm_status build_gpu_contract_plan(const bm_tensor_contract_desc *desc,
                                         gpu_contract_plan *pl)
{
    memset(pl, 0, sizeof *pl);
    bm_status st = bm_tensor_contract_spans(desc, &pl->a_elems, &pl->b_elems,
                                            &pl->c_elems, NULL);
    if (st != BM_OK) {
        return st;
    }

    uint32_t bl[8], fl_a[8], fl_b[8], cl[8];
    uint32_t be[8], fe_a[8], fe_b[8], ce[8];
    uint32_t nb = 0u, nfa = 0u, nfb = 0u, nc = 0u;
    for (uint32_t c = 0u; c < desc->ndim_c; c++) {
        uint32_t lbl = desc->axes_c[c];
        int ia = gpu_find_lbl(desc->axes_a, desc->ndim_a, lbl);
        int ib = gpu_find_lbl(desc->axes_b, desc->ndim_b, lbl);
        if (ia >= 0 && ib >= 0) {
            bl[nb] = lbl;
            be[nb++] = desc->shape_a[ia];
        } else if (ia >= 0) {
            fl_a[nfa] = lbl;
            fe_a[nfa++] = desc->shape_a[ia];
        } else {
            fl_b[nfb] = lbl;
            fe_b[nfb++] = desc->shape_b[ib];
        }
    }
    for (uint32_t i = 0u; i < desc->ndim_a; i++) {
        uint32_t lbl = desc->axes_a[i];
        if (gpu_find_lbl(desc->axes_c, desc->ndim_c, lbl) < 0) {
            cl[nc] = lbl;
            ce[nc++] = desc->shape_a[i];
        }
    }

    pl->B_sz = 1ull;
    pl->M_sz = 1ull;
    pl->N_sz = 1ull;
    pl->K_sz = 1ull;
    for (uint32_t i = 0u; i < nb; i++) {
        pl->B_sz *= be[i];
    }
    for (uint32_t i = 0u; i < nfa; i++) {
        pl->M_sz *= fe_a[i];
    }
    for (uint32_t i = 0u; i < nfb; i++) {
        pl->N_sz *= fe_b[i];
    }
    for (uint32_t i = 0u; i < nc; i++) {
        pl->K_sz *= ce[i];
    }

    int a_bmk = gpu_seq_eq(desc->axes_a, 0u, bl, nb) &&
                gpu_seq_eq(desc->axes_a, nb, fl_a, nfa) &&
                gpu_seq_eq(desc->axes_a, nb + nfa, cl, nc);
    int a_bkm = gpu_seq_eq(desc->axes_a, 0u, bl, nb) &&
                gpu_seq_eq(desc->axes_a, nb, cl, nc) &&
                gpu_seq_eq(desc->axes_a, nb + nc, fl_a, nfa);
    int b_bkn = gpu_seq_eq(desc->axes_b, 0u, bl, nb) &&
                gpu_seq_eq(desc->axes_b, nb, cl, nc) &&
                gpu_seq_eq(desc->axes_b, nb + nc, fl_b, nfb);
    int b_bnk = gpu_seq_eq(desc->axes_b, 0u, bl, nb) &&
                gpu_seq_eq(desc->axes_b, nb, fl_b, nfb) &&
                gpu_seq_eq(desc->axes_b, nb + nfb, cl, nc);
    int c_bmn = gpu_seq_eq(desc->axes_c, 0u, bl, nb) &&
                gpu_seq_eq(desc->axes_c, nb, fl_a, nfa) &&
                gpu_seq_eq(desc->axes_c, nb + nfa, fl_b, nfb);
    int c_bnm = gpu_seq_eq(desc->axes_c, 0u, bl, nb) &&
                gpu_seq_eq(desc->axes_c, nb, fl_b, nfb) &&
                gpu_seq_eq(desc->axes_c, nb + nfb, fl_a, nfa);

    if ((a_bmk || a_bkm) && (b_bkn || b_bnk) && c_bmn) {
        pl->fast_kind = 1;
        pl->fast_ta = a_bmk ? 0u : 1u;
        pl->fast_tb = b_bkn ? 0u : 1u;
        return BM_OK;
    }
    if ((a_bmk || a_bkm) && (b_bkn || b_bnk) && c_bnm) {
        pl->fast_kind = 2;
        pl->fast_ta = b_bnk ? 0u : 1u;
        pl->fast_tb = a_bkm ? 0u : 1u;
        return BM_OK;
    }
    if ((b_bkn || b_bnk) && nfa >= 2u && nfb >= 1u) {
        for (uint32_t sp = 1u; sp < nfa; sp++) {
            uint32_t on = sp, in = nfa - sp;
            int c_ok = gpu_seq_eq(desc->axes_c, 0u, bl, nb) &&
                       gpu_seq_eq(desc->axes_c, nb, fl_a, on) &&
                       gpu_seq_eq(desc->axes_c, nb + on, fl_b, nfb) &&
                       gpu_seq_eq(desc->axes_c, nb + on + nfb, fl_a + on, in);
            if (!c_ok) {
                continue;
            }
            int a_km = gpu_seq_eq(desc->axes_a, 0u, bl, nb) &&
                       gpu_seq_eq(desc->axes_a, nb, fl_a, on) &&
                       gpu_seq_eq(desc->axes_a, nb + on, cl, nc) &&
                       gpu_seq_eq(desc->axes_a, nb + on + nc, fl_a + on, in);
            int a_mk = gpu_seq_eq(desc->axes_a, 0u, bl, nb) &&
                       gpu_seq_eq(desc->axes_a, nb, fl_a, on) &&
                       gpu_seq_eq(desc->axes_a, nb + on, fl_a + on, in) &&
                       gpu_seq_eq(desc->axes_a, nb + nfa, cl, nc);
            if (a_km || a_mk) {
                uint64_t osz = 1ull, isz = 1ull;
                for (uint32_t i = 0u; i < on; i++) {
                    osz *= fe_a[i];
                }
                for (uint32_t i = on; i < nfa; i++) {
                    isz *= fe_a[i];
                }
                if (pl->B_sz * osz <= UINT32_MAX && osz <= UINT32_MAX &&
                    isz <= UINT32_MAX) {
                    pl->fast_kind = 3;
                    pl->semi_outer_b = (uint32_t)pl->B_sz;
                    pl->semi_inner_i = (uint32_t)osz;
                    pl->M_sz = isz;
                    pl->fast_ta = b_bnk ? 0u : 1u;
                    pl->fast_tb = a_km ? 0u : 1u;
                    return BM_OK;
                }
            }
        }
    }

    pl->fast_kind = 0;
    if (a_bmk || a_bkm) {
        pl->need_perm_a = 0;
        pl->gen_ta = a_bmk ? 0u : 1u;
    } else {
        pl->need_perm_a = 1;
        pl->gen_ta = 0u;
        pl->perm_a.ndim = desc->ndim_a;
        for (uint32_t i = 0u; i < desc->ndim_a; i++) {
            pl->perm_a.shape[i] = desc->shape_a[i];
        }
        uint32_t p = 0u;
        for (uint32_t i = 0u; i < nb; i++) {
            pl->perm_a.perm[p++] =
                (uint32_t)gpu_find_lbl(desc->axes_a, desc->ndim_a, bl[i]);
        }
        for (uint32_t i = 0u; i < nfa; i++) {
            pl->perm_a.perm[p++] =
                (uint32_t)gpu_find_lbl(desc->axes_a, desc->ndim_a, fl_a[i]);
        }
        for (uint32_t i = 0u; i < nc; i++) {
            pl->perm_a.perm[p++] =
                (uint32_t)gpu_find_lbl(desc->axes_a, desc->ndim_a, cl[i]);
        }
    }
    if (b_bkn || b_bnk) {
        pl->need_perm_b = 0;
        pl->gen_tb = b_bkn ? 0u : 1u;
    } else {
        pl->need_perm_b = 1;
        pl->gen_tb = 0u;
        pl->perm_b.ndim = desc->ndim_b;
        for (uint32_t i = 0u; i < desc->ndim_b; i++) {
            pl->perm_b.shape[i] = desc->shape_b[i];
        }
        uint32_t p = 0u;
        for (uint32_t i = 0u; i < nb; i++) {
            pl->perm_b.perm[p++] =
                (uint32_t)gpu_find_lbl(desc->axes_b, desc->ndim_b, bl[i]);
        }
        for (uint32_t i = 0u; i < nc; i++) {
            pl->perm_b.perm[p++] =
                (uint32_t)gpu_find_lbl(desc->axes_b, desc->ndim_b, cl[i]);
        }
        for (uint32_t i = 0u; i < nfb; i++) {
            pl->perm_b.perm[p++] =
                (uint32_t)gpu_find_lbl(desc->axes_b, desc->ndim_b, fl_b[i]);
        }
    }
    if (c_bmn || desc->ndim_c == 0u) {
        pl->need_perm_c = 0;
    } else {
        pl->need_perm_c = 1;
        uint32_t canon_l[8], canon_s[8], p = 0u;
        for (uint32_t i = 0u; i < nb; i++) {
            canon_l[p] = bl[i];
            canon_s[p++] = be[i];
        }
        for (uint32_t i = 0u; i < nfa; i++) {
            canon_l[p] = fl_a[i];
            canon_s[p++] = fe_a[i];
        }
        for (uint32_t i = 0u; i < nfb; i++) {
            canon_l[p] = fl_b[i];
            canon_s[p++] = fe_b[i];
        }
        pl->perm_c.ndim = desc->ndim_c;
        for (uint32_t i = 0u; i < desc->ndim_c; i++) {
            pl->perm_c.shape[i] = canon_s[i];
            pl->perm_c.perm[i] =
                (uint32_t)gpu_find_lbl(canon_l, desc->ndim_c, desc->axes_c[i]);
        }
    }
    return BM_OK;
}

static bm_status encode_contract_f32_on_cb(
    bm_gpu_tensor *eng, id<MTLCommandBuffer> cb, BmTensorScratch *sc,
    const bm_tensor_contract_desc *desc, const gpu_contract_plan *pl,
    id<MTLBuffer> a_buf, size_t a_off, id<MTLBuffer> b_buf, size_t b_off,
    id<MTLBuffer> c_buf, size_t c_off)
{
    if (pl->fast_kind == 1) {
        bm_tensor_bmm_desc bd = {0};
        bd.batch = (uint32_t)pl->B_sz;
        bd.m = (uint32_t)pl->M_sz;
        bd.n = (uint32_t)pl->N_sz;
        bd.k = (uint32_t)pl->K_sz;
        bd.trans_a = pl->fast_ta;
        bd.trans_b = pl->fast_tb;
        bd.stride_a = pl->M_sz * pl->K_sz;
        bd.stride_b = pl->K_sz * pl->N_sz;
        bd.stride_c = pl->M_sz * pl->N_sz;
        bd.alpha = desc->alpha;
        bd.beta = desc->beta;
        return encode_bmm_on_cb(eng, cb, &bd, BM_TENSOR_F32, 0u, bd.batch, 0u,
                                bd.m, 0u, a_buf, a_off, b_buf, b_off, c_buf,
                                c_off);
    }
    if (pl->fast_kind == 2) {
        bm_tensor_bmm_desc bd = {0};
        bd.batch = (uint32_t)pl->B_sz;
        bd.m = (uint32_t)pl->N_sz;
        bd.n = (uint32_t)pl->M_sz;
        bd.k = (uint32_t)pl->K_sz;
        bd.trans_a = pl->fast_ta;
        bd.trans_b = pl->fast_tb;
        bd.stride_a = pl->K_sz * pl->N_sz;
        bd.stride_b = pl->M_sz * pl->K_sz;
        bd.stride_c = pl->N_sz * pl->M_sz;
        bd.alpha = desc->alpha;
        bd.beta = desc->beta;
        return encode_bmm_on_cb(eng, cb, &bd, BM_TENSOR_F32, 0u, bd.batch, 0u,
                                bd.m, 0u, b_buf, b_off, a_buf, a_off, c_buf,
                                c_off);
    }
    if (pl->fast_kind == 3) {
        // Single-dispatch 3D grid with b_div = semi_inner_i!
        bm_tensor_bmm_desc bd = {0};
        bd.batch = pl->semi_outer_b * pl->semi_inner_i;
        bd.m = (uint32_t)pl->N_sz;
        bd.n = (uint32_t)pl->M_sz;
        bd.k = (uint32_t)pl->K_sz;
        bd.trans_a = pl->fast_ta;
        bd.trans_b = pl->fast_tb;
        bd.stride_a = pl->K_sz * pl->N_sz;
        bd.stride_b = pl->K_sz * pl->M_sz;
        bd.stride_c = pl->N_sz * pl->M_sz;
        bd.alpha = desc->alpha;
        bd.beta = desc->beta;
        return encode_bmm_on_cb(eng, cb, &bd, BM_TENSOR_F32, 0u, bd.batch, 0u,
                                bd.m, pl->semi_inner_i, b_buf, b_off, a_buf,
                                a_off, c_buf, c_off);
    }

    // General path: allocate needed scratch slots in sc, permute -> BMM -> permute
    id<MTLBuffer> a_use = a_buf;
    size_t a_uoff = a_off;
    id<MTLBuffer> b_use = b_buf;
    size_t b_uoff = b_off;
    id<MTLBuffer> c_use = c_buf;
    size_t c_uoff = c_off;

    if (pl->need_perm_a) {
        if (!ensure_t_priv(sc, eng->dev, TSC_PRIV_A,
                           (size_t)pl->a_elems * sizeof(float))) {
            return BM_ERR_MEMORY;
        }
        gpu_perm_plan pa;
        bm_status st = build_gpu_perm_plan(&pl->perm_a, 0u, 0u, 1, &pa);
        if (st != BM_OK) {
            return st;
        }
        st = encode_permute_on_cb(eng, cb, &pa, BM_TENSOR_F32, a_buf, a_off,
                                  sc->_priv[TSC_PRIV_A], 0u);
        if (st != BM_OK) {
            return st;
        }
        a_use = sc->_priv[TSC_PRIV_A];
        a_uoff = 0u;
    }
    if (pl->need_perm_b) {
        if (!ensure_t_priv(sc, eng->dev, TSC_PRIV_B,
                           (size_t)pl->b_elems * sizeof(float))) {
            return BM_ERR_MEMORY;
        }
        gpu_perm_plan pb;
        bm_status st = build_gpu_perm_plan(&pl->perm_b, 0u, 0u, 1, &pb);
        if (st != BM_OK) {
            return st;
        }
        st = encode_permute_on_cb(eng, cb, &pb, BM_TENSOR_F32, b_buf, b_off,
                                  sc->_priv[TSC_PRIV_B], 0u);
        if (st != BM_OK) {
            return st;
        }
        b_use = sc->_priv[TSC_PRIV_B];
        b_uoff = 0u;
    }
    if (pl->need_perm_c) {
        if (!ensure_t_priv(sc, eng->dev, TSC_PRIV_C,
                           (size_t)pl->c_elems * sizeof(float))) {
            return BM_ERR_MEMORY;
        }
        c_use = sc->_priv[TSC_PRIV_C];
        c_uoff = 0u;
    }

    bm_tensor_bmm_desc bd = {0};
    bd.batch = (uint32_t)pl->B_sz;
    bd.m = (uint32_t)pl->M_sz;
    bd.n = (uint32_t)pl->N_sz;
    bd.k = (uint32_t)pl->K_sz;
    bd.trans_a = pl->gen_ta;
    bd.trans_b = pl->gen_tb;
    bd.stride_a = pl->M_sz * pl->K_sz;
    bd.stride_b = pl->K_sz * pl->N_sz;
    bd.stride_c = pl->M_sz * pl->N_sz;
    bd.alpha = desc->alpha;
    bd.beta = pl->need_perm_c ? 0.0 : desc->beta;
    bm_status st = encode_bmm_on_cb(eng, cb, &bd, BM_TENSOR_F32, 0u, bd.batch,
                                    0u, bd.m, 0u, a_use, a_uoff, b_use, b_uoff,
                                    c_use, c_uoff);
    if (st != BM_OK) {
        return st;
    }

    if (pl->need_perm_c) {
        gpu_perm_plan pc;
        st = build_gpu_perm_plan(&pl->perm_c, 0u, 0u, 1, &pc);
        if (st != BM_OK) {
            return st;
        }
        if (desc->beta == 0.0) {
            return encode_permute_on_cb(eng, cb, &pc, BM_TENSOR_F32, c_use, 0u,
                                        c_buf, c_off);
        }
        if (!ensure_t_priv(sc, eng->dev, TSC_PRIV_C2,
                           (size_t)pl->c_elems * sizeof(float))) {
            return BM_ERR_MEMORY;
        }
        st = encode_permute_on_cb(eng, cb, &pc, BM_TENSOR_F32, c_use, 0u,
                                  sc->_priv[TSC_PRIV_C2], 0u);
        if (st != BM_OK) {
            return st;
        }
        if (pl->c_elems > UINT32_MAX) {
            return BM_ERR_RANGE;
        }
        id<MTLComputePipelineState> pso = eng->cache->axpby_f32;
        uint32_t tg = clamp_tg(pso, 256u);
        gpu_axpby_p ap = {.n = pl->c_elems, .beta = (float)desc->beta, .pad0 = 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:sc->_priv[TSC_PRIV_C2] offset:0u atIndex:0];
        [enc setBuffer:c_buf offset:c_off atIndex:1];
        [enc setBytes:&ap length:sizeof ap atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)pl->c_elems, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Host Helper: Mode-n TTM & Fused 3D MTTKRP GPU Encoding
// ---------------------------------------------------------------------------

static bm_status encode_ttm_f32_on_cb(bm_gpu_tensor *eng,
                                      id<MTLCommandBuffer> cb,
                                      const bm_tensor_ttm_desc *desc,
                                      uint32_t o_start, uint32_t o_end,
                                      id<MTLBuffer> x_buf, size_t x_off,
                                      id<MTLBuffer> u_buf, size_t u_off,
                                      id<MTLBuffer> y_buf, size_t y_off)
{
    uint64_t outer = 1ull, inner = 1ull;
    for (uint32_t d = 0u; d < desc->ndim; d++) {
        if (d < desc->mode) {
            outer *= desc->shape[d];
        } else if (d > desc->mode) {
            inner *= desc->shape[d];
        }
    }
    const uint32_t km = desc->shape[desc->mode];
    if (o_start >= o_end) {
        return BM_OK;
    }

    if (inner == 1ull) {
        // Mode == ndim - 1: Y[o_range, R] = X[o_range, K] * U^T[K, R]
        bm_tensor_bmm_desc bd = {0};
        bd.batch = 1u;
        bd.m = (uint32_t)outer;
        bd.n = desc->rank;
        bd.k = km;
        bd.trans_a = 0u;
        bd.trans_b = 1u;
        bd.alpha = 1.0;
        bd.beta = 0.0;
        return encode_bmm_on_cb(eng, cb, &bd, BM_TENSOR_F32, 0u, 1u, o_start,
                                o_end - o_start, 0u, x_buf, x_off, u_buf, u_off,
                                y_buf, y_off);
    }

    bm_tensor_bmm_desc bd = {0};
    bd.batch = (uint32_t)outer;
    bd.m = desc->rank;
    bd.n = (uint32_t)inner;
    bd.k = km;
    bd.stride_a = 0ull; // broadcast U across outer slices
    bd.stride_b = (uint64_t)km * inner;
    bd.stride_c = (uint64_t)desc->rank * inner;
    bd.alpha = 1.0;
    bd.beta = 0.0;
    return encode_bmm_on_cb(eng, cb, &bd, BM_TENSOR_F32, o_start,
                            o_end - o_start, 0u, bd.m, 0u, u_buf, u_off, x_buf,
                            x_off, y_buf, y_off);
}

static bm_status encode_mttkrp_f32_on_cb(bm_gpu_tensor *eng,
                                         id<MTLCommandBuffer> cb,
                                         BmTensorScratch *sc,
                                         const bm_tensor_mttkrp_desc *desc,
                                         uint32_t r_start, uint32_t r_end,
                                         id<MTLBuffer> x_buf, size_t x_off,
                                         id<MTLBuffer> f1_buf, size_t f1_off,
                                         id<MTLBuffer> f2_buf, size_t f2_off,
                                         id<MTLBuffer> out_buf, size_t out_off)
{
    if (r_start >= r_end) {
        return BM_OK;
    }
    tensor_gpu_cache *c = eng->cache;
    const uint32_t rows = r_end - r_start;
    gpu_mttkrp_p p = {.d0 = desc->dim0,
                      .d1 = desc->dim1,
                      .d2 = desc->dim2,
                      .rank = desc->rank,
                      .r_start = r_start,
                      .r_end = r_end,
                      .j_splits = 1u,
                      .pad0 = 0u};

    if (desc->mode == 0u) {
        const int use_32 = (desc->rank <= 32u);
        id<MTLComputePipelineState> pso =
            use_32 ? c->mttkrp_mode0_64x32 : c->mttkrp_mode0_64x64;
        const uint32_t tg_w = use_32 ? 64u : 128u;
        const uint32_t br = use_32 ? 32u : 64u;
        if (!pso_supports_tg(pso, tg_w)) {
            return BM_ERR_UNSUPPORTED;
        }
        const uint32_t r_tiles = (desc->rank + br - 1u) / br;
        const uint32_t j_blocks = (desc->dim1 + 63u) >> 6;
        uint32_t js = 1u;
        if ((uint64_t)rows * r_tiles < 40ull && j_blocks >= 4u) {
            js = 40u / (rows * r_tiles);
            if (js < 2u) {
                js = 2u;
            }
            if (js > j_blocks) {
                js = j_blocks;
            }
            if (js > 16u) {
                js = 16u;
            }
        }
        p.j_splits = js;

        id<MTLBuffer> dst_buf = out_buf;
        size_t dst_off = out_off;
        if (js > 1u) {
            const size_t part_bytes =
                (size_t)js * rows * desc->rank * sizeof(float);
            if (!ensure_t_priv(sc, eng->dev, TSC_PRIV_RED, part_bytes)) {
                return BM_ERR_MEMORY;
            }
            dst_buf = sc->_priv[TSC_PRIV_RED];
            dst_off = 0u;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:f1_buf offset:f1_off atIndex:1];
        [enc setBuffer:f2_buf offset:f2_off atIndex:2];
        [enc setBuffer:dst_buf offset:dst_off atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(r_tiles, rows, js)
            threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
        if (js > 1u) {
            const uint64_t n_el = (uint64_t)rows * desc->rank;
            if (n_el > UINT32_MAX) {
                [enc endEncoding];
                return BM_ERR_RANGE;
            }
            id<MTLComputePipelineState> rpso = c->mttkrp_reduce_f32;
            uint32_t rtg = clamp_tg(rpso, 256u);
            [enc setComputePipelineState:rpso];
            [enc setBuffer:sc->_priv[TSC_PRIV_RED] offset:0u atIndex:0];
            [enc setBuffer:out_buf offset:out_off atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_el, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(rtg, 1u, 1u)];
        }
        [enc endEncoding];
        return BM_OK;
    }

    id<MTLComputePipelineState> pso =
        (desc->mode == 1u) ? c->mttkrp_mode1_32x32 : c->mttkrp_mode2_32x32;
    if (!pso_supports_tg(pso, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t r_tiles = (desc->rank + 31u) >> 5;
    const uint32_t m_tiles = (rows + 31u) >> 5;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:f1_buf offset:f1_off atIndex:1];
    [enc setBuffer:f2_buf offset:f2_off atIndex:2];
    [enc setBuffer:out_buf offset:out_off atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(r_tiles, m_tiles, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

static bm_status gpu_permute_encode_impl(bm_gpu_tensor *eng,
                                         void *command_buffer,
                                         const bm_tensor_permute_desc *desc,
                                         bm_tensor_dtype dt, void *in_buf_p,
                                         size_t in_off, void *out_buf_p,
                                         size_t out_off)
{
    if (eng == NULL || command_buffer == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> in_buf = (__bridge id<MTLBuffer>)in_buf_p;
    id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_buf_p;
    if (cb.device != eng->dev) {
        return BM_ERR_ARG;
    }
    gpu_perm_plan pl;
    bm_status st = build_gpu_perm_plan(desc, 0u, 0u, 1, &pl);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = (dt == BM_TENSOR_F64)
                          ? sizeof(double)
                          : ((dt == BM_TENSOR_F16) ? sizeof(uint16_t)
                                                   : sizeof(float));
    if (pl.in_span > SIZE_MAX / eb || pl.out_span > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t in_bytes = (size_t)pl.in_span * eb;
    const size_t out_bytes = (size_t)pl.out_span * eb;
    if (!check_buf_range(in_buf, eng->dev, in_off, in_bytes, eb) ||
        !check_buf_range(out_buf, eng->dev, out_off, out_bytes, eb) ||
        bufs_overlap(in_buf, in_off, in_bytes, out_buf, out_off, out_bytes)) {
        return BM_ERR_ARG;
    }
    return encode_permute_on_cb(eng, cb, &pl, dt, in_buf, in_off, out_buf,
                                out_off);
}

bm_status bm_gpu_tensor_permute_f32_encode(bm_gpu_tensor *eng,
                                           void *command_buffer,
                                           const bm_tensor_permute_desc *desc,
                                           void *in_buf, size_t in_off,
                                           void *out_buf, size_t out_off)
{
    return gpu_permute_encode_impl(eng, command_buffer, desc, BM_TENSOR_F32,
                                   in_buf, in_off, out_buf, out_off);
}

bm_status bm_gpu_tensor_permute_f16_encode(bm_gpu_tensor *eng,
                                           void *command_buffer,
                                           const bm_tensor_permute_desc *desc,
                                           void *in_buf, size_t in_off,
                                           void *out_buf, size_t out_off)
{
    return gpu_permute_encode_impl(eng, command_buffer, desc, BM_TENSOR_F16,
                                   in_buf, in_off, out_buf, out_off);
}

bm_status bm_gpu_tensor_permute_f64_encode(bm_gpu_tensor *eng,
                                           void *command_buffer,
                                           const bm_tensor_permute_desc *desc,
                                           void *in_buf, size_t in_off,
                                           void *out_buf, size_t out_off)
{
    return gpu_permute_encode_impl(eng, command_buffer, desc, BM_TENSOR_F64,
                                   in_buf, in_off, out_buf, out_off);
}

static bm_status gpu_bmm_encode_impl(bm_gpu_tensor *eng, void *command_buffer,
                                     const bm_tensor_bmm_desc *desc,
                                     bm_tensor_dtype dt, void *a_buf_p,
                                     size_t a_off, void *b_buf_p, size_t b_off,
                                     void *c_buf_p, size_t c_off)
{
    if (eng == NULL || command_buffer == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> a_buf = (__bridge id<MTLBuffer>)a_buf_p;
    id<MTLBuffer> b_buf = (__bridge id<MTLBuffer>)b_buf_p;
    id<MTLBuffer> c_buf = (__bridge id<MTLBuffer>)c_buf_p;
    if (cb.device != eng->dev) {
        return BM_ERR_ARG;
    }
    uint64_t ae = 0ull, be = 0ull, ce = 0ull;
    bm_status st = bm_tensor_bmm_spans(desc, &ae, &be, &ce);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = (dt == BM_TENSOR_F16) ? sizeof(uint16_t) : sizeof(float);
    if (ae > SIZE_MAX / eb || be > SIZE_MAX / eb || ce > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t ab = (size_t)ae * eb;
    const size_t bb = (size_t)be * eb;
    const size_t cb_sz = (size_t)ce * eb;
    if (!check_buf_range(a_buf, eng->dev, a_off, ab, eb) ||
        !check_buf_range(b_buf, eng->dev, b_off, bb, eb) ||
        !check_buf_range(c_buf, eng->dev, c_off, cb_sz, eb) ||
        bufs_overlap(a_buf, a_off, ab, c_buf, c_off, cb_sz) ||
        bufs_overlap(b_buf, b_off, bb, c_buf, c_off, cb_sz)) {
        return BM_ERR_ARG;
    }
    return encode_bmm_on_cb(eng, cb, desc, dt, 0u, desc->batch, 0u, desc->m, 0u,
                            a_buf, a_off, b_buf, b_off, c_buf, c_off);
}

bm_status bm_gpu_tensor_bmm_f32_encode(bm_gpu_tensor *eng, void *command_buffer,
                                       const bm_tensor_bmm_desc *desc,
                                       void *a_buf, size_t a_off, void *b_buf,
                                       size_t b_off, void *c_buf, size_t c_off)
{
    return gpu_bmm_encode_impl(eng, command_buffer, desc, BM_TENSOR_F32, a_buf,
                               a_off, b_buf, b_off, c_buf, c_off);
}

bm_status bm_gpu_tensor_bmm_f16_encode(bm_gpu_tensor *eng, void *command_buffer,
                                       const bm_tensor_bmm_desc *desc,
                                       void *a_buf, size_t a_off, void *b_buf,
                                       size_t b_off, void *c_buf, size_t c_off)
{
    return gpu_bmm_encode_impl(eng, command_buffer, desc, BM_TENSOR_F16, a_buf,
                               a_off, b_buf, b_off, c_buf, c_off);
}

bm_status bm_gpu_tensor_contract_f32_encode(bm_gpu_tensor *eng,
                                            void *command_buffer,
                                            const bm_tensor_contract_desc *desc,
                                            void *a_buf_p, size_t a_off,
                                            void *b_buf_p, size_t b_off,
                                            void *c_buf_p, size_t c_off)
{
    if (eng == NULL || command_buffer == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> a_buf = (__bridge id<MTLBuffer>)a_buf_p;
    id<MTLBuffer> b_buf = (__bridge id<MTLBuffer>)b_buf_p;
    id<MTLBuffer> c_buf = (__bridge id<MTLBuffer>)c_buf_p;
    if (cb.device != eng->dev) {
        return BM_ERR_ARG;
    }
    gpu_contract_plan pl;
    bm_status st = build_gpu_contract_plan(desc, &pl);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = sizeof(float);
    if (pl.a_elems > SIZE_MAX / eb || pl.b_elems > SIZE_MAX / eb ||
        pl.c_elems > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t ab = (size_t)pl.a_elems * eb;
    const size_t bb = (size_t)pl.b_elems * eb;
    const size_t cb_sz = (size_t)pl.c_elems * eb;
    if (!check_buf_range(a_buf, eng->dev, a_off, ab, eb) ||
        !check_buf_range(b_buf, eng->dev, b_off, bb, eb) ||
        !check_buf_range(c_buf, eng->dev, c_off, cb_sz, eb) ||
        bufs_overlap(a_buf, a_off, ab, c_buf, c_off, cb_sz) ||
        bufs_overlap(b_buf, b_off, bb, c_buf, c_off, cb_sz)) {
        return BM_ERR_ARG;
    }

    const int needs_sc =
        (pl.fast_kind == 0) && (pl.need_perm_a || pl.need_perm_b || pl.need_perm_c);
    BmTensorScratch *sc = nil;
    if (needs_sc) {
        sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
    }
    st = encode_contract_f32_on_cb(eng, cb, sc, desc, &pl, a_buf, a_off, b_buf,
                                   b_off, c_buf, c_off);
    if (sc != nil) {
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
    }
    return st;
}

bm_status bm_gpu_tensor_ttm_f32_encode(bm_gpu_tensor *eng, void *command_buffer,
                                       const bm_tensor_ttm_desc *desc,
                                       void *x_buf_p, size_t x_off,
                                       void *u_buf_p, size_t u_off,
                                       void *y_buf_p, size_t y_off)
{
    if (eng == NULL || command_buffer == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> x_buf = (__bridge id<MTLBuffer>)x_buf_p;
    id<MTLBuffer> u_buf = (__bridge id<MTLBuffer>)u_buf_p;
    id<MTLBuffer> y_buf = (__bridge id<MTLBuffer>)y_buf_p;
    if (cb.device != eng->dev) {
        return BM_ERR_ARG;
    }
    uint64_t xe = 0ull, ue = 0ull, ye = 0ull;
    bm_status st = bm_tensor_ttm_spans(desc, &xe, &ue, &ye);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = sizeof(float);
    if (xe > SIZE_MAX / eb || ue > SIZE_MAX / eb || ye > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t xb = (size_t)xe * eb;
    const size_t ub = (size_t)ue * eb;
    const size_t yb = (size_t)ye * eb;
    if (!check_buf_range(x_buf, eng->dev, x_off, xb, eb) ||
        !check_buf_range(u_buf, eng->dev, u_off, ub, eb) ||
        !check_buf_range(y_buf, eng->dev, y_off, yb, eb) ||
        bufs_overlap(x_buf, x_off, xb, y_buf, y_off, yb) ||
        bufs_overlap(u_buf, u_off, ub, y_buf, y_off, yb)) {
        return BM_ERR_ARG;
    }
    uint64_t outer = 1ull;
    for (uint32_t d = 0u; d < desc->mode; d++) {
        outer *= desc->shape[d];
    }
    return encode_ttm_f32_on_cb(eng, cb, desc, 0u, (uint32_t)outer, x_buf,
                                x_off, u_buf, u_off, y_buf, y_off);
}

bm_status bm_gpu_tensor_mttkrp_f32_encode(bm_gpu_tensor *eng,
                                          void *command_buffer,
                                          const bm_tensor_mttkrp_desc *desc,
                                          void *x_buf_p, size_t x_off,
                                          void *f1_buf_p, size_t f1_off,
                                          void *f2_buf_p, size_t f2_off,
                                          void *out_buf_p, size_t out_off)
{
    if (eng == NULL || command_buffer == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> x_buf = (__bridge id<MTLBuffer>)x_buf_p;
    id<MTLBuffer> f1_buf = (__bridge id<MTLBuffer>)f1_buf_p;
    id<MTLBuffer> f2_buf = (__bridge id<MTLBuffer>)f2_buf_p;
    id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_buf_p;
    if (cb.device != eng->dev) {
        return BM_ERR_ARG;
    }
    uint64_t xe = 0ull, f1e = 0ull, f2e = 0ull, oe = 0ull;
    bm_status st = bm_tensor_mttkrp_spans(desc, &xe, &f1e, &f2e, &oe);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = sizeof(float);
    if (xe > SIZE_MAX / eb || f1e > SIZE_MAX / eb || f2e > SIZE_MAX / eb ||
        oe > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t xb = (size_t)xe * eb;
    const size_t f1b = (size_t)f1e * eb;
    const size_t f2b = (size_t)f2e * eb;
    const size_t ob = (size_t)oe * eb;
    if (!check_buf_range(x_buf, eng->dev, x_off, xb, eb) ||
        !check_buf_range(f1_buf, eng->dev, f1_off, f1b, eb) ||
        !check_buf_range(f2_buf, eng->dev, f2_off, f2b, eb) ||
        !check_buf_range(out_buf, eng->dev, out_off, ob, eb) ||
        bufs_overlap(x_buf, x_off, xb, out_buf, out_off, ob) ||
        bufs_overlap(f1_buf, f1_off, f1b, out_buf, out_off, ob) ||
        bufs_overlap(f2_buf, f2_off, f2b, out_buf, out_off, ob)) {
        return BM_ERR_ARG;
    }
    const uint32_t out_rows = (desc->mode == 0u)
                                  ? desc->dim0
                                  : ((desc->mode == 1u) ? desc->dim1 : desc->dim2);
    BmTensorScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
    if (sc == nil) {
        return BM_ERR_METAL;
    }
    st = encode_mttkrp_f32_on_cb(eng, cb, sc, desc, 0u, out_rows, x_buf, x_off,
                                 f1_buf, f1_off, f2_buf, f2_off, out_buf,
                                 out_off);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [eng->encode_pool recycle:sc];
    return st;
}

// ---------------------------------------------------------------------------
// Public Blocking APIs (CPU, GPU, AUTO, & 128B-Disjoint Adaptive HETERO)
// ---------------------------------------------------------------------------

static bm_status gpu_permute_blocking(bm_gpu_tensor *eng,
                                      const bm_tensor_permute_desc *desc,
                                      bm_tensor_dtype dt, void *in_buf_p,
                                      void *out_buf_p, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> in_buf = (__bridge id<MTLBuffer>)in_buf_p;
    id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_buf_p;
    gpu_perm_plan pl;
    bm_status st = build_gpu_perm_plan(desc, 0u, 0u, 1, &pl);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = (dt == BM_TENSOR_F64)
                          ? sizeof(double)
                          : ((dt == BM_TENSOR_F16) ? sizeof(uint16_t)
                                                   : sizeof(float));
    if (pl.in_span > SIZE_MAX / eb || pl.out_span > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t in_bytes = (size_t)pl.in_span * eb;
    const size_t out_bytes = (size_t)pl.out_span * eb;
    if (!check_buf_range(in_buf, eng->dev, 0u, in_bytes, eb) ||
        !check_buf_range(out_buf, eng->dev, 0u, out_bytes, eb) ||
        bufs_overlap(in_buf, 0u, in_bytes, out_buf, 0u, out_bytes)) {
        return BM_ERR_ARG;
    }

    const int any_priv = is_private_buf(in_buf) || is_private_buf(out_buf);
    if ((eng->mode == BM_TENSOR_CPU || eng->mode == BM_TENSOR_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_tensor_mode run_mode = eng->mode;
    if (run_mode == BM_TENSOR_AUTO) {
        if (any_priv) {
            run_mode = BM_TENSOR_GPU;
        } else if (out_bytes < (256u << 10)) {
            run_mode = BM_TENSOR_CPU;
        } else {
            run_mode = BM_TENSOR_GPU;
        }
    }

    if (run_mode == BM_TENSOR_CPU) {
        if (dt == BM_TENSOR_F32) {
            return bm_cpu_tensor_permute_f32(desc, (const float *)in_buf.contents,
                                             (float *)out_buf.contents, 0u);
        }
        if (dt == BM_TENSOR_F16) {
            return bm_cpu_tensor_permute_f16(desc,
                                             (const uint16_t *)in_buf.contents,
                                             (uint16_t *)out_buf.contents, 0u);
        }
        return bm_cpu_tensor_permute_f64(desc, (const double *)in_buf.contents,
                                         (double *)out_buf.contents, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    @autoreleasepool {
        if (run_mode == BM_TENSOR_HETERO && pl.orig_out0_outermost &&
            pl.orig_out0 >= 2u) {
            const int op = (dt == BM_TENSOR_F32)
                               ? TENSOR_OP_PERM_F32
                               : ((dt == BM_TENSOR_F16) ? TENSOR_OP_PERM_F16
                                                        : TENSOR_OP_PERM_F64);
            uint64_t key = hash_u64(0x5045524Dull, desc->ndim);
            for (uint32_t d = 0u; d < desc->ndim; d++) {
                key = hash_u64(key, ((uint64_t)desc->shape[d] << 8) |
                                        desc->perm[d]);
            }
            const uint64_t slice_bytes = pl.orig_out_str0 * (uint64_t)eb;
            const uint64_t step = cacheline_step_u64(slice_bytes);
            const double total_work = (double)pl.total * (double)eb;
            const double frac =
                hetero_choose_frac(eng, op, key, total_work, 0.72);
            const uint64_t g0 =
                hetero_aligned_split_u64(pl.orig_out0, step, frac);

            if (g0 > 0ull && g0 < pl.orig_out0) {
                gpu_perm_plan gpl;
                st = build_gpu_perm_plan(desc, 0u, (uint32_t)g0, 0, &gpl);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_permute_on_cb(eng, cb, &gpl, dt, in_buf, 0u, out_buf,
                                          0u);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                const int cal = want_hetero_cal_wait(eng, op, key);
                const int use_ts = cal || (gpu_ns_out != NULL);
                const uint64_t sig = use_ts ? 0ull : ++eng->signal;
                if (!use_ts) {
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                const uint64_t t_commit = bm_cpu_now_ns();
                const uint64_t commit_up = host_uptime_ns();
                [cb commit];

                bm_status cst = BM_OK;
                if (dt == BM_TENSOR_F32) {
                    cst = bm_cpu_tensor_permute_slice_f32(
                        desc, (const float *)in_buf.contents,
                        (float *)out_buf.contents, (uint32_t)g0, pl.orig_out0,
                        0u);
                } else if (dt == BM_TENSOR_F16) {
                    cst = bm_cpu_tensor_permute_slice_f16(
                        desc, (const uint16_t *)in_buf.contents,
                        (uint16_t *)out_buf.contents, (uint32_t)g0,
                        pl.orig_out0, 0u);
                } else {
                    cst = bm_cpu_tensor_permute_slice_f64(
                        desc, (const double *)in_buf.contents,
                        (double *)out_buf.contents, (uint32_t)g0, pl.orig_out0,
                        0u);
                }
                const uint64_t t_cpu = bm_cpu_now_ns();
                const int early =
                    (!use_ts && eng->event.signaledValue >= sig) ? 1 : 0;

                bm_status gst = BM_OK;
                if (use_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        const CFTimeInterval gs = cb.GPUStartTime;
                        const CFTimeInterval ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(eng, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gpu = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const double gw =
                        total_work * ((double)g0 / (double)pl.orig_out0);
                    const double cw = total_work - gw;
                    hetero_record(eng, op, key, gw, cw, commit_up, cb,
                                  t_cpu - t_commit, t_gpu - t_commit, use_ts,
                                  early);
                }
                pthread_mutex_unlock(&eng->lock);
                return (gst != BM_OK) ? gst : cst;
            }
        }

        // Pure GPU fallback
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_permute_on_cb(eng, cb, &pl, dt, in_buf, 0u, out_buf, 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_tensor_permute_f32(bm_gpu_tensor *eng,
                                    const bm_tensor_permute_desc *desc,
                                    void *in_buf, void *out_buf,
                                    double *gpu_ns_out)
{
    return gpu_permute_blocking(eng, desc, BM_TENSOR_F32, in_buf, out_buf,
                                gpu_ns_out);
}

bm_status bm_gpu_tensor_permute_f16(bm_gpu_tensor *eng,
                                    const bm_tensor_permute_desc *desc,
                                    void *in_buf, void *out_buf,
                                    double *gpu_ns_out)
{
    return gpu_permute_blocking(eng, desc, BM_TENSOR_F16, in_buf, out_buf,
                                gpu_ns_out);
}

bm_status bm_gpu_tensor_permute_f64(bm_gpu_tensor *eng,
                                    const bm_tensor_permute_desc *desc,
                                    void *in_buf, void *out_buf,
                                    double *gpu_ns_out)
{
    return gpu_permute_blocking(eng, desc, BM_TENSOR_F64, in_buf, out_buf,
                                gpu_ns_out);
}

static bm_status gpu_bmm_blocking(bm_gpu_tensor *eng,
                                  const bm_tensor_bmm_desc *desc,
                                  bm_tensor_dtype dt, void *a_buf_p,
                                  void *b_buf_p, void *c_buf_p,
                                  double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> a_buf = (__bridge id<MTLBuffer>)a_buf_p;
    id<MTLBuffer> b_buf = (__bridge id<MTLBuffer>)b_buf_p;
    id<MTLBuffer> c_buf = (__bridge id<MTLBuffer>)c_buf_p;
    uint64_t ae = 0ull, be = 0ull, ce = 0ull;
    bm_status st = bm_tensor_bmm_spans(desc, &ae, &be, &ce);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = (dt == BM_TENSOR_F64)
                          ? sizeof(double)
                          : ((dt == BM_TENSOR_F16) ? sizeof(uint16_t)
                                                   : sizeof(float));
    if (ae > SIZE_MAX / eb || be > SIZE_MAX / eb || ce > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t ab = (size_t)ae * eb;
    const size_t bb = (size_t)be * eb;
    const size_t cb_sz = (size_t)ce * eb;
    if (!check_buf_range(a_buf, eng->dev, 0u, ab, eb) ||
        !check_buf_range(b_buf, eng->dev, 0u, bb, eb) ||
        !check_buf_range(c_buf, eng->dev, 0u, cb_sz, eb) ||
        bufs_overlap(a_buf, 0u, ab, c_buf, 0u, cb_sz) ||
        bufs_overlap(b_buf, 0u, bb, c_buf, 0u, cb_sz)) {
        return BM_ERR_ARG;
    }

    const int any_priv =
        is_private_buf(a_buf) || is_private_buf(b_buf) || is_private_buf(c_buf);
    if ((eng->mode == BM_TENSOR_CPU || eng->mode == BM_TENSOR_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    if (dt == BM_TENSOR_F64) {
        if (eng->mode == BM_TENSOR_GPU || eng->mode == BM_TENSOR_HETERO ||
            any_priv) {
            return BM_ERR_UNSUPPORTED;
        }
        return bm_cpu_tensor_bmm_f64(desc, (const double *)a_buf.contents,
                                     (const double *)b_buf.contents,
                                     (double *)c_buf.contents, 0u);
    }

    const double flops = 2.0 * (double)desc->batch * (double)desc->m *
                         (double)desc->n * (double)desc->k;
    bm_tensor_mode run_mode = eng->mode;
    if (run_mode == BM_TENSOR_AUTO) {
        if (any_priv) {
            run_mode = BM_TENSOR_GPU;
        } else if (flops < 2.0e7) {
            run_mode = BM_TENSOR_CPU;
        } else if (flops >= 4.0e8) {
            run_mode = BM_TENSOR_HETERO;
        } else {
            run_mode = BM_TENSOR_GPU;
        }
    }

    if (run_mode == BM_TENSOR_CPU) {
        if (dt == BM_TENSOR_F32) {
            return bm_cpu_tensor_bmm_f32(desc, (const float *)a_buf.contents,
                                         (const float *)b_buf.contents,
                                         (float *)c_buf.contents, 0u);
        }
        return bm_cpu_tensor_bmm_f16(desc, (const uint16_t *)a_buf.contents,
                                     (const uint16_t *)b_buf.contents,
                                     (uint16_t *)c_buf.contents, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    @autoreleasepool {
        if (run_mode == BM_TENSOR_HETERO) {
            const int op =
                (dt == BM_TENSOR_F32) ? TENSOR_OP_BMM_F32 : TENSOR_OP_BMM_F16;
            uint64_t key = hash_u64(0x424D4D30ull, desc->batch);
            key = hash_u64(key, desc->m);
            key = hash_u64(key, desc->n);
            key = hash_u64(key, desc->k);
            key = hash_u64(key, ((uint64_t)desc->trans_a << 1) |
                                    (desc->trans_b != 0u));

            const uint32_t ldc = desc->ldc != 0u ? desc->ldc : desc->n;
            const uint64_t sc = (desc->batch > 1u && desc->stride_c == 0ull)
                                    ? (uint64_t)desc->m * ldc
                                    : desc->stride_c;
            const int split_batch = (desc->batch >= 2u);
            const uint64_t total_dim =
                split_batch ? (uint64_t)desc->batch : (uint64_t)desc->m;
            const uint64_t slab_bytes =
                split_batch ? (sc * (uint64_t)eb) : ((uint64_t)ldc * eb);
            const uint64_t step = cacheline_step_u64(slab_bytes);
            const double frac = hetero_choose_frac(eng, op, key, flops, 0.65);

            if (frac <= 0.0 && eng->user_split_frac <= 0.0f) {
                pthread_mutex_unlock(&eng->lock);
                if (dt == BM_TENSOR_F32) {
                    return bm_cpu_tensor_bmm_f32(
                        desc, (const float *)a_buf.contents,
                        (const float *)b_buf.contents,
                        (float *)c_buf.contents, 0u);
                }
                return bm_cpu_tensor_bmm_f16(
                    desc, (const uint16_t *)a_buf.contents,
                    (const uint16_t *)b_buf.contents,
                    (uint16_t *)c_buf.contents, 0u);
            }

            const uint64_t g_n = hetero_aligned_split_u64(total_dim, step, frac);
            if (g_n > 0ull && g_n < total_dim) {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                if (split_batch) {
                    st = encode_bmm_on_cb(eng, cb, desc, dt, 0u, (uint32_t)g_n,
                                          0u, desc->m, 0u, a_buf, 0u, b_buf, 0u,
                                          c_buf, 0u);
                } else {
                    st = encode_bmm_on_cb(eng, cb, desc, dt, 0u, 1u, 0u,
                                          (uint32_t)g_n, 0u, a_buf, 0u, b_buf,
                                          0u, c_buf, 0u);
                }
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                const int cal = want_hetero_cal_wait(eng, op, key);
                const int use_ts = cal || (gpu_ns_out != NULL);
                const uint64_t sig = use_ts ? 0ull : ++eng->signal;
                if (!use_ts) {
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                const uint64_t t_commit = bm_cpu_now_ns();
                const uint64_t commit_up = host_uptime_ns();
                [cb commit];

                bm_status cst = BM_OK;
                if (split_batch) {
                    if (dt == BM_TENSOR_F32) {
                        cst = bm_cpu_tensor_bmm_range_f32(
                            desc, (const float *)a_buf.contents,
                            (const float *)b_buf.contents,
                            (float *)c_buf.contents, (uint32_t)g_n, desc->batch,
                            0u);
                    } else {
                        cst = bm_cpu_tensor_bmm_range_f16(
                            desc, (const uint16_t *)a_buf.contents,
                            (const uint16_t *)b_buf.contents,
                            (uint16_t *)c_buf.contents, (uint32_t)g_n,
                            desc->batch, 0u);
                    }
                } else {
                    if (dt == BM_TENSOR_F32) {
                        cst = bm_cpu_tensor_bmm_rows_f32(
                            desc, (const float *)a_buf.contents,
                            (const float *)b_buf.contents,
                            (float *)c_buf.contents, (uint32_t)g_n, desc->m,
                            0u);
                    } else {
                        cst = bm_cpu_tensor_bmm_rows_f16(
                            desc, (const uint16_t *)a_buf.contents,
                            (const uint16_t *)b_buf.contents,
                            (uint16_t *)c_buf.contents, (uint32_t)g_n, desc->m,
                            0u);
                    }
                }
                const uint64_t t_cpu = bm_cpu_now_ns();
                const int early =
                    (!use_ts && eng->event.signaledValue >= sig) ? 1 : 0;

                bm_status gst = BM_OK;
                if (use_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        const CFTimeInterval gs = cb.GPUStartTime;
                        const CFTimeInterval ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(eng, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gpu = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const double gw =
                        flops * ((double)g_n / (double)total_dim);
                    const double cw = flops - gw;
                    hetero_record(eng, op, key, gw, cw, commit_up, cb,
                                  t_cpu - t_commit, t_gpu - t_commit, use_ts,
                                  early);
                }
                pthread_mutex_unlock(&eng->lock);
                return (gst != BM_OK) ? gst : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_bmm_on_cb(eng, cb, desc, dt, 0u, desc->batch, 0u, desc->m,
                              0u, a_buf, 0u, b_buf, 0u, c_buf, 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_tensor_bmm_f32(bm_gpu_tensor *eng,
                                const bm_tensor_bmm_desc *desc, void *a_buf,
                                void *b_buf, void *c_buf, double *gpu_ns_out)
{
    return gpu_bmm_blocking(eng, desc, BM_TENSOR_F32, a_buf, b_buf, c_buf,
                            gpu_ns_out);
}

bm_status bm_gpu_tensor_bmm_f16(bm_gpu_tensor *eng,
                                const bm_tensor_bmm_desc *desc, void *a_buf,
                                void *b_buf, void *c_buf, double *gpu_ns_out)
{
    return gpu_bmm_blocking(eng, desc, BM_TENSOR_F16, a_buf, b_buf, c_buf,
                            gpu_ns_out);
}

bm_status bm_gpu_tensor_bmm_f64(bm_gpu_tensor *eng,
                                const bm_tensor_bmm_desc *desc, void *a_buf,
                                void *b_buf, void *c_buf, double *gpu_ns_out)
{
    return gpu_bmm_blocking(eng, desc, BM_TENSOR_F64, a_buf, b_buf, c_buf,
                            gpu_ns_out);
}

bm_status bm_gpu_tensor_contract_f32(bm_gpu_tensor *eng,
                                     const bm_tensor_contract_desc *desc,
                                     void *a_buf_p, void *b_buf_p,
                                     void *c_buf_p, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> a_buf = (__bridge id<MTLBuffer>)a_buf_p;
    id<MTLBuffer> b_buf = (__bridge id<MTLBuffer>)b_buf_p;
    id<MTLBuffer> c_buf = (__bridge id<MTLBuffer>)c_buf_p;
    gpu_contract_plan pl;
    bm_status st = build_gpu_contract_plan(desc, &pl);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = sizeof(float);
    if (pl.a_elems > SIZE_MAX / eb || pl.b_elems > SIZE_MAX / eb ||
        pl.c_elems > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t ab = (size_t)pl.a_elems * eb;
    const size_t bb = (size_t)pl.b_elems * eb;
    const size_t cb_sz = (size_t)pl.c_elems * eb;
    if (!check_buf_range(a_buf, eng->dev, 0u, ab, eb) ||
        !check_buf_range(b_buf, eng->dev, 0u, bb, eb) ||
        !check_buf_range(c_buf, eng->dev, 0u, cb_sz, eb) ||
        bufs_overlap(a_buf, 0u, ab, c_buf, 0u, cb_sz) ||
        bufs_overlap(b_buf, 0u, bb, c_buf, 0u, cb_sz)) {
        return BM_ERR_ARG;
    }

    const int any_priv =
        is_private_buf(a_buf) || is_private_buf(b_buf) || is_private_buf(c_buf);
    if ((eng->mode == BM_TENSOR_CPU || eng->mode == BM_TENSOR_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    if (pl.fast_kind == 1) {
        bm_tensor_bmm_desc bd = {0};
        bd.batch = (uint32_t)pl.B_sz;
        bd.m = (uint32_t)pl.M_sz;
        bd.n = (uint32_t)pl.N_sz;
        bd.k = (uint32_t)pl.K_sz;
        bd.trans_a = pl.fast_ta;
        bd.trans_b = pl.fast_tb;
        bd.stride_a = pl.M_sz * pl.K_sz;
        bd.stride_b = pl.K_sz * pl.N_sz;
        bd.stride_c = pl.M_sz * pl.N_sz;
        bd.alpha = desc->alpha;
        bd.beta = desc->beta;
        return bm_gpu_tensor_bmm_f32(eng, &bd, a_buf_p, b_buf_p, c_buf_p,
                                     gpu_ns_out);
    }
    if (pl.fast_kind == 2) {
        bm_tensor_bmm_desc bd = {0};
        bd.batch = (uint32_t)pl.B_sz;
        bd.m = (uint32_t)pl.N_sz;
        bd.n = (uint32_t)pl.M_sz;
        bd.k = (uint32_t)pl.K_sz;
        bd.trans_a = pl.fast_ta;
        bd.trans_b = pl.fast_tb;
        bd.stride_a = pl.K_sz * pl.N_sz;
        bd.stride_b = pl.M_sz * pl.K_sz;
        bd.stride_c = pl.N_sz * pl.M_sz;
        bd.alpha = desc->alpha;
        bd.beta = desc->beta;
        return bm_gpu_tensor_bmm_f32(eng, &bd, b_buf_p, a_buf_p, c_buf_p,
                                     gpu_ns_out);
    }

    if (eng->mode == BM_TENSOR_CPU) {
        return bm_cpu_tensor_contract_f32(desc, (const float *)a_buf.contents,
                                          (const float *)b_buf.contents,
                                          (float *)c_buf.contents, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_contract_f32_on_cb(eng, cb, eng->sync_scratch, desc, &pl,
                                       a_buf, 0u, b_buf, 0u, c_buf, 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_tensor_contract_f64(bm_gpu_tensor *eng,
                                     const bm_tensor_contract_desc *desc,
                                     void *a_buf_p, void *b_buf_p,
                                     void *c_buf_p, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> a_buf = (__bridge id<MTLBuffer>)a_buf_p;
    id<MTLBuffer> b_buf = (__bridge id<MTLBuffer>)b_buf_p;
    id<MTLBuffer> c_buf = (__bridge id<MTLBuffer>)c_buf_p;
    uint64_t ae = 0ull, be = 0ull, ce = 0ull;
    bm_status st = bm_tensor_contract_spans(desc, &ae, &be, &ce, NULL);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = sizeof(double);
    if (ae > SIZE_MAX / eb || be > SIZE_MAX / eb || ce > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t ab = (size_t)ae * eb;
    const size_t bb = (size_t)be * eb;
    const size_t cb_sz = (size_t)ce * eb;
    if (!check_buf_range(a_buf, eng->dev, 0u, ab, eb) ||
        !check_buf_range(b_buf, eng->dev, 0u, bb, eb) ||
        !check_buf_range(c_buf, eng->dev, 0u, cb_sz, eb) ||
        bufs_overlap(a_buf, 0u, ab, c_buf, 0u, cb_sz) ||
        bufs_overlap(b_buf, 0u, bb, c_buf, 0u, cb_sz)) {
        return BM_ERR_ARG;
    }
    const int any_priv =
        is_private_buf(a_buf) || is_private_buf(b_buf) || is_private_buf(c_buf);
    if ((eng->mode == BM_TENSOR_CPU || eng->mode == BM_TENSOR_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if (eng->mode == BM_TENSOR_GPU || eng->mode == BM_TENSOR_HETERO ||
        any_priv) {
        return BM_ERR_UNSUPPORTED;
    }
    return bm_cpu_tensor_contract_f64(desc, (const double *)a_buf.contents,
                                      (const double *)b_buf.contents,
                                      (double *)c_buf.contents, 0u);
}

bm_status bm_gpu_tensor_ttm_f32(bm_gpu_tensor *eng,
                                const bm_tensor_ttm_desc *desc, void *x_buf_p,
                                void *u_buf_p, void *y_buf_p,
                                double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> x_buf = (__bridge id<MTLBuffer>)x_buf_p;
    id<MTLBuffer> u_buf = (__bridge id<MTLBuffer>)u_buf_p;
    id<MTLBuffer> y_buf = (__bridge id<MTLBuffer>)y_buf_p;
    uint64_t xe = 0ull, ue = 0ull, ye = 0ull;
    bm_status st = bm_tensor_ttm_spans(desc, &xe, &ue, &ye);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = sizeof(float);
    if (xe > SIZE_MAX / eb || ue > SIZE_MAX / eb || ye > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t xb = (size_t)xe * eb;
    const size_t ub = (size_t)ue * eb;
    const size_t yb = (size_t)ye * eb;
    if (!check_buf_range(x_buf, eng->dev, 0u, xb, eb) ||
        !check_buf_range(u_buf, eng->dev, 0u, ub, eb) ||
        !check_buf_range(y_buf, eng->dev, 0u, yb, eb) ||
        bufs_overlap(x_buf, 0u, xb, y_buf, 0u, yb) ||
        bufs_overlap(u_buf, 0u, ub, y_buf, 0u, yb)) {
        return BM_ERR_ARG;
    }

    const int any_priv =
        is_private_buf(x_buf) || is_private_buf(u_buf) || is_private_buf(y_buf);
    if ((eng->mode == BM_TENSOR_CPU || eng->mode == BM_TENSOR_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    uint64_t outer = 1ull, inner = 1ull;
    for (uint32_t d = 0u; d < desc->ndim; d++) {
        if (d < desc->mode) {
            outer *= desc->shape[d];
        } else if (d > desc->mode) {
            inner *= desc->shape[d];
        }
    }
    const uint32_t km = desc->shape[desc->mode];

    // Mode 0 (outer == 1) reduces to a single dense GEMM; delegate to bmm so
    // it also gets row-split HETERO automatically.
    if (outer == 1ull) {
        bm_tensor_bmm_desc bd = {0};
        bd.batch = 1u;
        bd.m = desc->rank;
        bd.n = (uint32_t)inner;
        bd.k = km;
        bd.alpha = 1.0;
        bd.beta = 0.0;
        return bm_gpu_tensor_bmm_f32(eng, &bd, u_buf_p, x_buf_p, y_buf_p,
                                     gpu_ns_out);
    }

    const double flops =
        2.0 * (double)outer * (double)desc->rank * (double)km * (double)inner;
    bm_tensor_mode run_mode = eng->mode;
    if (run_mode == BM_TENSOR_AUTO) {
        if (any_priv) {
            run_mode = BM_TENSOR_GPU;
        } else if (flops < 2.0e7) {
            run_mode = BM_TENSOR_CPU;
        } else if (flops >= 1.2e8) {
            run_mode = BM_TENSOR_HETERO;
        } else {
            run_mode = BM_TENSOR_GPU;
        }
    }

    if (run_mode == BM_TENSOR_CPU) {
        return bm_cpu_tensor_ttm_f32(desc, (const float *)x_buf.contents,
                                     (const float *)u_buf.contents,
                                     (float *)y_buf.contents, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    @autoreleasepool {
        if (run_mode == BM_TENSOR_HETERO && outer >= 2ull) {
            uint64_t key = hash_u64(0x54544D30ull, outer);
            key = hash_u64(key, km);
            key = hash_u64(key, inner);
            key = hash_u64(key, desc->rank);
            const uint64_t slice_bytes = (uint64_t)desc->rank * inner * eb;
            const uint64_t step = cacheline_step_u64(slice_bytes);
            const double frac =
                hetero_choose_frac(eng, TENSOR_OP_TTM_F32, key, flops, 0.62);

            if (frac <= 0.0 && eng->user_split_frac <= 0.0f) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tensor_ttm_f32(desc,
                                             (const float *)x_buf.contents,
                                             (const float *)u_buf.contents,
                                             (float *)y_buf.contents, 0u);
            }

            const uint64_t g_o = hetero_aligned_split_u64(outer, step, frac);
            if (g_o > 0ull && g_o < outer) {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_ttm_f32_on_cb(eng, cb, desc, 0u, (uint32_t)g_o,
                                          x_buf, 0u, u_buf, 0u, y_buf, 0u);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                const int cal =
                    want_hetero_cal_wait(eng, TENSOR_OP_TTM_F32, key);
                const int use_ts = cal || (gpu_ns_out != NULL);
                const uint64_t sig = use_ts ? 0ull : ++eng->signal;
                if (!use_ts) {
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                const uint64_t t_commit = bm_cpu_now_ns();
                const uint64_t commit_up = host_uptime_ns();
                [cb commit];

                bm_status cst = bm_cpu_tensor_ttm_range_f32(
                    desc, (const float *)x_buf.contents,
                    (const float *)u_buf.contents, (float *)y_buf.contents,
                    (uint32_t)g_o, (uint32_t)outer, 0u);
                const uint64_t t_cpu = bm_cpu_now_ns();
                const int early =
                    (!use_ts && eng->event.signaledValue >= sig) ? 1 : 0;

                bm_status gst = BM_OK;
                if (use_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        const CFTimeInterval gs = cb.GPUStartTime;
                        const CFTimeInterval ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(eng, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gpu = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const double gw = flops * ((double)g_o / (double)outer);
                    const double cw = flops - gw;
                    hetero_record(eng, TENSOR_OP_TTM_F32, key, gw, cw,
                                  commit_up, cb, t_cpu - t_commit,
                                  t_gpu - t_commit, use_ts, early);
                }
                pthread_mutex_unlock(&eng->lock);
                return (gst != BM_OK) ? gst : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_ttm_f32_on_cb(eng, cb, desc, 0u, (uint32_t)outer, x_buf, 0u,
                                  u_buf, 0u, y_buf, 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_tensor_mttkrp_f32(bm_gpu_tensor *eng,
                                   const bm_tensor_mttkrp_desc *desc,
                                   void *x_buf_p, void *f1_buf_p,
                                   void *f2_buf_p, void *out_buf_p,
                                   double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> x_buf = (__bridge id<MTLBuffer>)x_buf_p;
    id<MTLBuffer> f1_buf = (__bridge id<MTLBuffer>)f1_buf_p;
    id<MTLBuffer> f2_buf = (__bridge id<MTLBuffer>)f2_buf_p;
    id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_buf_p;
    uint64_t xe = 0ull, f1e = 0ull, f2e = 0ull, oe = 0ull;
    bm_status st = bm_tensor_mttkrp_spans(desc, &xe, &f1e, &f2e, &oe);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = sizeof(float);
    if (xe > SIZE_MAX / eb || f1e > SIZE_MAX / eb || f2e > SIZE_MAX / eb ||
        oe > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    const size_t xb = (size_t)xe * eb;
    const size_t f1b = (size_t)f1e * eb;
    const size_t f2b = (size_t)f2e * eb;
    const size_t ob = (size_t)oe * eb;
    if (!check_buf_range(x_buf, eng->dev, 0u, xb, eb) ||
        !check_buf_range(f1_buf, eng->dev, 0u, f1b, eb) ||
        !check_buf_range(f2_buf, eng->dev, 0u, f2b, eb) ||
        !check_buf_range(out_buf, eng->dev, 0u, ob, eb) ||
        bufs_overlap(x_buf, 0u, xb, out_buf, 0u, ob) ||
        bufs_overlap(f1_buf, 0u, f1b, out_buf, 0u, ob) ||
        bufs_overlap(f2_buf, 0u, f2b, out_buf, 0u, ob)) {
        return BM_ERR_ARG;
    }

    const int any_priv = is_private_buf(x_buf) || is_private_buf(f1_buf) ||
                         is_private_buf(f2_buf) || is_private_buf(out_buf);
    if ((eng->mode == BM_TENSOR_CPU || eng->mode == BM_TENSOR_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t out_rows = (desc->mode == 0u)
                                  ? desc->dim0
                                  : ((desc->mode == 1u) ? desc->dim1 : desc->dim2);
    const double flops = 2.0 * (double)desc->dim0 * (double)desc->dim1 *
                         (double)desc->dim2 * (double)desc->rank;
    bm_tensor_mode run_mode = eng->mode;
    if (run_mode == BM_TENSOR_AUTO) {
        if (any_priv) {
            run_mode = BM_TENSOR_GPU;
        } else if (flops < 2.0e7) {
            run_mode = BM_TENSOR_CPU;
        } else if (flops >= 4.0e8) {
            run_mode = BM_TENSOR_HETERO;
        } else {
            run_mode = BM_TENSOR_GPU;
        }
    }

    if (run_mode == BM_TENSOR_CPU) {
        return bm_cpu_tensor_mttkrp_f32(desc, (const float *)x_buf.contents,
                                        (const float *)f1_buf.contents,
                                        (const float *)f2_buf.contents,
                                        (float *)out_buf.contents, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    @autoreleasepool {
        if (run_mode == BM_TENSOR_HETERO && out_rows >= 2u) {
            uint64_t key = hash_u64(0x4D54544Bull, desc->dim0);
            key = hash_u64(key, desc->dim1);
            key = hash_u64(key, desc->dim2);
            key = hash_u64(key, ((uint64_t)desc->rank << 4) | desc->mode);
            const uint64_t row_bytes = (uint64_t)desc->rank * eb;
            const uint64_t step = cacheline_step_u64(row_bytes);
            const double frac = hetero_choose_frac(eng, TENSOR_OP_MTTKRP_F32,
                                                   key, flops, 0.65);

            if (frac <= 0.0 && eng->user_split_frac <= 0.0f) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tensor_mttkrp_f32(
                    desc, (const float *)x_buf.contents,
                    (const float *)f1_buf.contents,
                    (const float *)f2_buf.contents, (float *)out_buf.contents,
                    0u);
            }

            const uint64_t g_r = hetero_aligned_split_u64(out_rows, step, frac);
            if (g_r > 0ull && g_r < out_rows) {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_mttkrp_f32_on_cb(
                    eng, cb, eng->sync_scratch, desc, 0u, (uint32_t)g_r, x_buf,
                    0u, f1_buf, 0u, f2_buf, 0u, out_buf, 0u);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                const int cal =
                    want_hetero_cal_wait(eng, TENSOR_OP_MTTKRP_F32, key);
                const int use_ts = cal || (gpu_ns_out != NULL);
                const uint64_t sig = use_ts ? 0ull : ++eng->signal;
                if (!use_ts) {
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                const uint64_t t_commit = bm_cpu_now_ns();
                const uint64_t commit_up = host_uptime_ns();
                [cb commit];

                bm_status cst = bm_cpu_tensor_mttkrp_range_f32(
                    desc, (const float *)x_buf.contents,
                    (const float *)f1_buf.contents,
                    (const float *)f2_buf.contents, (float *)out_buf.contents,
                    (uint32_t)g_r, out_rows, 0u);
                const uint64_t t_cpu = bm_cpu_now_ns();
                const int early =
                    (!use_ts && eng->event.signaledValue >= sig) ? 1 : 0;

                bm_status gst = BM_OK;
                if (use_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        const CFTimeInterval gs = cb.GPUStartTime;
                        const CFTimeInterval ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(eng, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gpu = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const double gw = flops * ((double)g_r / (double)out_rows);
                    const double cw = flops - gw;
                    hetero_record(eng, TENSOR_OP_MTTKRP_F32, key, gw, cw,
                                  commit_up, cb, t_cpu - t_commit,
                                  t_gpu - t_commit, use_ts, early);
                }
                pthread_mutex_unlock(&eng->lock);
                return (gst != BM_OK) ? gst : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_mttkrp_f32_on_cb(eng, cb, eng->sync_scratch, desc, 0u,
                                     out_rows, x_buf, 0u, f1_buf, 0u, f2_buf,
                                     0u, out_buf, 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}
