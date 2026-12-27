// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/sparse.h>
#include <baremetal/timing.h>

#define SPARSE_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define SPARSE_CSR_SHORT_MAX 8u
#define SPARSE_CSR_LONG_MIN 1025u
#define SPARSE_CSR_CHUNK_NNZ 2048u
#define SPARSE_SPMM_LONG_MIN 2049u
#define SPARSE_SPMM_PARTIALS_CAP (32u << 20)

#define SPARSE_HETERO_RATE_WEIGHT 0.5
#define SPARSE_HETERO_SNAP_RATIO 1.35
#define SPARSE_HETERO_OVERHEAD_CAP_NS 2000000ull
#define SPARSE_HETERO_HYSTERESIS 0.02

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static int is_buf_private(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static int check_buf_range(id<MTLBuffer> buf, size_t off, size_t need,
                           size_t align)
{
    if (buf == nil) {
        return 0;
    }
    if ((off % align) != 0u) {
        return 0;
    }
    if (off > buf.length || need > buf.length - off) {
        return 0;
    }
    return 1;
}

static inline size_t dtype_bytes(bm_sparse_dtype dt)
{
    if (dt == BM_SPARSE_F32) {
        return 4u;
    }
    if (dt == BM_SPARSE_F16) {
        return 2u;
    }
    return 8u;
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

// ---------------------------------------------------------------------------
// Shared MSL Parameter & Work-Index Structs
// ---------------------------------------------------------------------------

typedef struct gpu_scale_params {
    uint32_t row_start;
    uint32_t row_count;
    uint32_t n;
    float beta;
} gpu_scale_params;

typedef struct gpu_spmv_params {
    uint32_t count;
    uint32_t base_idx;
    float alpha;
    float beta;
} gpu_spmv_params;

typedef struct gpu_chunk_desc {
    uint32_t nz_start;
    uint32_t nz_end;
} gpu_chunk_desc;

typedef struct gpu_long_row_desc {
    uint32_t row;
    uint32_t c_start;
    uint32_t c_count;
} gpu_long_row_desc;

typedef struct gpu_spmm_params {
    uint32_t count;
    uint32_t base_idx;
    uint32_t n;
    uint32_t use_rows;
    float alpha;
    float beta;
} gpu_spmm_params;

typedef struct gpu_bsr_params {
    uint32_t br_start;
    uint32_t br_count;
    uint32_t n;
    uint32_t tiles_n;
    float alpha;
    float beta;
} gpu_bsr_params;

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary (MTLMathModeSafe, explicit named accumulators)
// ---------------------------------------------------------------------------

typedef struct bsr_pso_set {
    id<MTLComputePipelineState> f32_al;
    id<MTLComputePipelineState> f32_gen;
    id<MTLComputePipelineState> f16_al;
    id<MTLComputePipelineState> f16_gen;
} bsr_pso_set;

typedef struct sparse_gpu_cache {
    uint64_t registry_id;
    id<MTLLibrary> lib;
    // Scale-only
    id<MTLComputePipelineState> scale_f32;
    id<MTLComputePipelineState> scale_f16;
    // CSR SpMV (FP32 & FP16 strict acc_f32)
    id<MTLComputePipelineState> spmv_short_f32;
    id<MTLComputePipelineState> spmv_med_f32;
    id<MTLComputePipelineState> spmv_sub16_med_f32;
    id<MTLComputePipelineState> spmv_sub8_direct_f32;
    id<MTLComputePipelineState> spmv_sub16_direct_f32;
    id<MTLComputePipelineState> spmv_vec_direct_f32;
    id<MTLComputePipelineState> spmv_long_chunk_f32;
    id<MTLComputePipelineState> spmv_long_reduce_f32;
    id<MTLComputePipelineState> spmv_short_f16;
    id<MTLComputePipelineState> spmv_med_f16;
    id<MTLComputePipelineState> spmv_sub16_med_f16;
    id<MTLComputePipelineState> spmv_sub8_direct_f16;
    id<MTLComputePipelineState> spmv_sub16_direct_f16;
    id<MTLComputePipelineState> spmv_vec_direct_f16;
    id<MTLComputePipelineState> spmv_long_chunk_f16;
    id<MTLComputePipelineState> spmv_long_reduce_f16;
    // CSR SpMM (FP32 & FP16 strict acc_f32)
    id<MTLComputePipelineState> spmm_bn32_f32;
    id<MTLComputePipelineState> spmm_bn64_f32;
    id<MTLComputePipelineState> spmm_bn128_f32;
    id<MTLComputePipelineState> spmm_bn256_f32;
    id<MTLComputePipelineState> spmm_long_chunk_f32;
    id<MTLComputePipelineState> spmm_long_reduce_f32;
    id<MTLComputePipelineState> spmm_bn32_f16;
    id<MTLComputePipelineState> spmm_bn128_f16;
    id<MTLComputePipelineState> spmm_bn256_f16;
    id<MTLComputePipelineState> spmm_long_chunk_f16;
    id<MTLComputePipelineState> spmm_long_reduce_f16;
    // BSR SpMM (bs = 8, 16, 32 x BN = 32, 64; explicit named accumulators)
    bsr_pso_set bsr32_bn64;
    bsr_pso_set bsr32_bn32;
    bsr_pso_set bsr16_bn64;
    bsr_pso_set bsr16_bn32;
    bsr_pso_set bsr8_bn64;
    bsr_pso_set bsr8_bn32;
} sparse_gpu_cache;

static pthread_mutex_t g_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static sparse_gpu_cache *g_caches[8];
static size_t g_cache_count;

// Generates a spill-free BSR SpMM Metal kernel with explicit named scalar
// simdgroup_matrix<float,8,8> accumulators (sum0_0..sum1_3) — NEVER indexed
// acc[][] arrays.
static NSString *gen_bsr_kernel_msl(NSString *name, uint32_t bs, uint32_t bn,
                                    uint32_t sgm, uint32_t sgn, int is_f16,
                                    int aligned)
{
    uint32_t wm = bs / sgm;
    uint32_t wn = bn / sgn;
    uint32_t rows = wm / 8u;
    uint32_t cols = wn / 8u;
    uint32_t threads = sgm * sgn * 32u;
    uint32_t pad = is_f16 ? 8u : 4u;
    uint32_t lda = bs + pad;
    uint32_t ldb = bn + pad;
    NSString *T = is_f16 ? @"half" : @"float";
    NSString *barrier =
        (sgm * sgn > 1u)
            ? @"threadgroup_barrier(mem_flags::mem_threadgroup);"
            : @"simdgroup_barrier(mem_flags::mem_threadgroup);";

    // Explicit named scalar accumulator declarations and stores.
    NSMutableString *decl = [NSMutableString string];
    NSMutableString *store = [NSMutableString string];
    for (uint32_t i = 0u; i < rows; i++) {
        for (uint32_t j = 0u; j < cols; j++) {
            [decl appendFormat:
                      @"  simdgroup_matrix<float, 8, 8> sum%u_%u = "
                      @"simdgroup_matrix<float, 8, 8>(0.0f);\n",
                      i, j];
            [store appendFormat:
                       @"  simdgroup_store(sum%u_%u, cf + (sg_r + %u) * %u + "
                       @"sg_c + %u, %u);\n",
                       i, j, 8u * i, bn, 8u * j, bn];
        }
    }

    // Explicit named multiply-accumulate loop over kk = 0..bs-1 in steps of 8.
    NSMutableString *mult = [NSMutableString string];
    [mult appendString:@"    {\n"];
    for (uint32_t i = 0u; i < rows; i++) {
        [mult appendFormat:
                  @"      simdgroup_matrix<%@, 8, 8> a%u;\n"
                  @"      simdgroup_load(a%u, as + %u * LDA, LDA);\n",
                  T, i, i, 8u * i];
    }
    [mult appendFormat:@"      simdgroup_matrix<%@, 8, 8> b0%@;\n", T,
                       cols > 1u ? @", b1" : @""];
    for (uint32_t kk = 0u; kk < bs; kk += 8u) {
        int has_next = (kk + 8u < bs);
        [mult appendFormat:@"      simdgroup_load(b0, bs_s + %u * LDB, LDB);\n",
                           kk];
        for (uint32_t j = 0u; j < cols; j++) {
            uint32_t cur = j & 1u;
            uint32_t nxt = cur ^ 1u;
            if (j + 1u < cols) {
                [mult appendFormat:
                          @"      simdgroup_load(b%u, bs_s + %u * LDB + %u, "
                          @"LDB);\n",
                          nxt, kk, 8u * (j + 1u)];
            }
            for (uint32_t i = 0u; i < rows; i++) {
                [mult appendFormat:
                          @"      simdgroup_multiply_accumulate(sum%u_%u, a%u, "
                          @"b%u, sum%u_%u);\n",
                          i, j, i, cur, i, j];
                if (has_next && j + 1u == cols) {
                    [mult appendFormat:
                              @"      simdgroup_load(a%u, as + %u * LDA + %u, "
                              @"LDA);\n",
                              i, 8u * i, kk + 8u];
                }
            }
        }
    }
    [mult appendString:@"    }\n"];

    // Staging loads for A [bs, bs] and B [bs, bn].
    uint32_t vw = is_f16 ? 8u : 4u;
    NSString *vecT = is_f16 ? @"vec<half, 8>" : @"float4";
    NSMutableString *load_ab = [NSMutableString string];
    if (aligned) {
        uint32_t a_vecs = (bs * bs) / vw;
        uint32_t b_vecs = (bs * bn) / vw;
        uint32_t a_row_v = bs / vw;
        uint32_t b_row_v = bn / vw;
        [load_ab appendFormat:
                     @"    for (uint v = tid; v < %uu; v += %uu) {\n"
                     @"      uint r = v / %uu, c = (v %% %uu) * %uu;\n"
                     @"      *(threadgroup %@ *)(sa + r * LDA + c) = "
                     @"*(device const %@ *)(ap + r * %uu + c);\n"
                     @"    }\n"
                     @"    for (uint v = tid; v < %uu; v += %uu) {\n"
                     @"      uint r = v / %uu, c = (v %% %uu) * %uu;\n"
                     @"      *(threadgroup %@ *)(sb + r * LDB + c) = "
                     @"*(device const %@ *)(bp + (ulong)r * p.n + c);\n"
                     @"    }\n",
                     a_vecs, threads, a_row_v, a_row_v, vw, vecT, vecT, bs,
                     b_vecs, threads, b_row_v, b_row_v, vw, vecT, vecT];
    } else {
        uint32_t a_el = bs * bs;
        uint32_t b_el = bs * bn;
        [load_ab appendFormat:
                     @"    for (uint i = tid; i < %uu; i += %uu) {\n"
                     @"      uint r = i / %uu, c = i %% %uu;\n"
                     @"      sa[r * LDA + c] = ap[r * %uu + c];\n"
                     @"    }\n"
                     @"    for (uint i = tid; i < %uu; i += %uu) {\n"
                     @"      uint r = i / %uu, c = i %% %uu;\n"
                     @"      sb[r * LDB + c] = (n0 + c < p.n) ? "
                     @"bp[(ulong)r * p.n + c] : %@(0.0f);\n"
                     @"    }\n",
                     a_el, threads, bs, bs, bs, b_el, threads, bn, bn, T];
    }

    // Epilogue: apply alpha & beta (beta == 0 ignores NaN in C) and store.
    NSMutableString *epilogue = [NSMutableString string];
    if (aligned) {
        uint32_t c_vecs = (bs * bn) / vw;
        uint32_t c_row_v = bn / vw;
        if (is_f16) {
            [epilogue appendFormat:
                          @"  for (uint v = tid; v < %uu; v += %uu) {\n"
                          @"    uint r = v / %uu, c = (v %% %uu) * 8u;\n"
                          @"    float4 f0 = *(threadgroup float4 *)(cf + r * %uu + c) * p.alpha;\n"
                          @"    float4 f1 = *(threadgroup float4 *)(cf + r * %uu + c + 4u) * p.alpha;\n"
                          @"    if (p.beta != 0.0f) {\n"
                          @"      vec<half, 8> old = *(device const vec<half, 8> *)(cp + (ulong)r * p.n + c);\n"
                          @"      f0 = fma(float4(p.beta), float4(float(old[0]), float(old[1]), float(old[2]), float(old[3])), f0);\n"
                          @"      f1 = fma(float4(p.beta), float4(float(old[4]), float(old[5]), float(old[6]), float(old[7])), f1);\n"
                          @"    }\n"
                          @"    *(device vec<half, 8> *)(cp + (ulong)r * p.n + c) = "
                          @"vec<half, 8>(half(f0.x), half(f0.y), half(f0.z), half(f0.w), "
                          @"half(f1.x), half(f1.y), half(f1.z), half(f1.w));\n"
                          @"  }\n",
                          c_vecs, threads, c_row_v, c_row_v, bn, bn];
        } else {
            [epilogue appendFormat:
                          @"  for (uint v = tid; v < %uu; v += %uu) {\n"
                          @"    uint r = v / %uu, c = (v %% %uu) * 4u;\n"
                          @"    float4 f0 = *(threadgroup float4 *)(cf + r * %uu + c) * p.alpha;\n"
                          @"    if (p.beta != 0.0f) {\n"
                          @"      f0 = fma(float4(p.beta), *(device const float4 *)(cp + (ulong)r * p.n + c), f0);\n"
                          @"    }\n"
                          @"    *(device float4 *)(cp + (ulong)r * p.n + c) = f0;\n"
                          @"  }\n",
                          c_vecs, threads, c_row_v, c_row_v, bn];
        }
    } else {
        uint32_t c_el = bs * bn;
        if (is_f16) {
            [epilogue appendFormat:
                          @"  for (uint i = tid; i < %uu; i += %uu) {\n"
                          @"    uint r = i / %uu, c = i %% %uu;\n"
                          @"    if (n0 + c < p.n) {\n"
                          @"      float val = cf[r * %uu + c] * p.alpha;\n"
                          @"      if (p.beta != 0.0f) val = fma(p.beta, float(cp[(ulong)r * p.n + c]), val);\n"
                          @"      cp[(ulong)r * p.n + c] = half(val);\n"
                          @"    }\n"
                          @"  }\n",
                          c_el, threads, bn, bn, bn];
        } else {
            [epilogue appendFormat:
                          @"  for (uint i = tid; i < %uu; i += %uu) {\n"
                          @"    uint r = i / %uu, c = i %% %uu;\n"
                          @"    if (n0 + c < p.n) {\n"
                          @"      float val = cf[r * %uu + c] * p.alpha;\n"
                          @"      if (p.beta != 0.0f) val = fma(p.beta, cp[(ulong)r * p.n + c], val);\n"
                          @"      cp[(ulong)r * p.n + c] = val;\n"
                          @"    }\n"
                          @"  }\n",
                          c_el, threads, bn, bn, bn];
        }
    }

    uint32_t stage_bytes = (bs * lda + bs * ldb) * (is_f16 ? 2u : 4u);
    uint32_t cf_bytes = bs * bn * 4u;
    uint32_t smem_u4 = ((stage_bytes > cf_bytes ? stage_bytes : cf_bytes) + 15u) / 16u;

    return [NSString stringWithFormat:
        @"kernel void %@(\n"
        @"  device const uint *rp [[buffer(0)]],\n"
        @"  device const uint *ci [[buffer(1)]],\n"
        @"  device const %@ *aval [[buffer(2)]],\n"
        @"  device const %@ *B [[buffer(3)]],\n"
        @"  device %@ *C [[buffer(4)]],\n"
        @"  constant gpu_bsr_params &p [[buffer(5)]],\n"
        @"  uint tg_id [[threadgroup_position_in_grid]],\n"
        @"  ushort tid [[thread_index_in_threadgroup]],\n"
        @"  ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        @"  constexpr uint LDA = %uu, LDB = %uu, SWIZ = 4u;\n"
        @"  uint span = SWIZ * p.tiles_n;\n"
        @"  uint band = tg_id / span;\n"
        @"  uint first = band * SWIZ;\n"
        @"  uint rband = min(SWIZ, p.br_count - first);\n"
        @"  uint within = tg_id - band * span;\n"
        @"  uint br = p.br_start + first + (within %% rband);\n"
        @"  uint n0 = (within / rband) * %uu;\n"
        @"  uint s = rp[br], e = rp[br + 1u];\n"
        @"  threadgroup uint4 smem_raw[%uu];\n"
        @"  threadgroup %@ *sa = (threadgroup %@ *)smem_raw;\n"
        @"  threadgroup %@ *sb = sa + %uu;\n"
        @"  uint sg_r = (sg / %uu) * %uu, sg_c = (sg %% %uu) * %uu;\n"
        @"%@"
        @"  for (uint idx = s; idx < e; idx++) {\n"
        @"    uint cb = ci[idx];\n"
        @"    device const %@ *ap = aval + (ulong)idx * %uu;\n"
        @"    device const %@ *bp = B + (ulong)(cb * %uu) * p.n + n0;\n"
        @"%@"
        @"    %@\n"
        @"    threadgroup const %@ *as = sa + sg_r * LDA;\n"
        @"    threadgroup const %@ *bs_s = sb + sg_c;\n"
        @"%@"
        @"    %@\n"
        @"  }\n"
        @"  threadgroup float *cf = (threadgroup float *)smem_raw;\n"
        @"%@"
        @"  %@\n"
        @"  device %@ *cp = C + (ulong)(br * %uu) * p.n + n0;\n"
        @"%@"
        @"}\n",
        name, T, T, T, lda, ldb, bn, smem_u4, T, T, T, bs * lda, sgn, wm, sgn,
        wn, decl, T, bs * bs, T, bs, load_ab, barrier, T, T, mult, barrier,
        store, barrier, T, bs, epilogue];
}

static NSString *build_sparse_msl(void)
{
    NSMutableString *src = [NSMutableString string];
    [src appendString:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"struct gpu_scale_params { uint row_start, row_count, n; float beta; };\n"
        @"struct gpu_spmv_params { uint count, base_idx; float alpha, beta; };\n"
        @"struct gpu_chunk_desc { uint nz_start, nz_end; };\n"
        @"struct gpu_long_row_desc { uint row, c_start, c_count; };\n"
        @"struct gpu_spmm_params { uint count, base_idx, n, use_rows; float alpha, beta; };\n"
        @"struct gpu_bsr_params { uint br_start, br_count, n, tiles_n; float alpha, beta; };\n"

        // --- Scale-only kernels (NaN-safe when beta == 0) ---
        @"kernel void sparse_scale_f32(device float *C [[buffer(0)]],\n"
        @"  constant gpu_scale_params &p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
        @"  ulong tot = (ulong)p.row_count * p.n;\n"
        @"  if ((ulong)gid >= tot) return;\n"
        @"  ulong idx = (ulong)p.row_start * p.n + gid;\n"
        @"  C[idx] = (p.beta == 0.0f) ? 0.0f : (p.beta * C[idx]);\n"
        @"}\n"
        @"kernel void sparse_scale_f16(device half *C [[buffer(0)]],\n"
        @"  constant gpu_scale_params &p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
        @"  ulong tot = (ulong)p.row_count * p.n;\n"
        @"  if ((ulong)gid >= tot) return;\n"
        @"  ulong idx = (ulong)p.row_start * p.n + gid;\n"
        @"  C[idx] = (p.beta == 0.0f) ? half(0.0f) : half(p.beta * float(C[idx]));\n"
        @"}\n"

        // --- CSR SpMV FP32 (3-bucket CSR-Adaptive + direct vector fast path) ---
        @"kernel void spmv_short_f32(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const float *val [[buffer(2)]], device const float *x [[buffer(3)]], device float *y [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmv_params &p [[buffer(6)]],\n"
        @"  uint gid [[thread_position_in_grid]]) {\n"
        @"  if (gid >= p.count) return;\n"
        @"  uint r = rows[p.base_idx + gid];\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s; j < e; j++) sum = fma(val[j], x[ci[j]], sum);\n"
        @"  y[r] = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, y[r], p.alpha * sum);\n"
        @"}\n"
        @"kernel void spmv_med_f32(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const float *val [[buffer(2)]], device const float *x [[buffer(3)]], device float *y [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmv_params &p [[buffer(6)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tgid * 8u + sg;\n"
        @"  if (idx >= p.count) return;\n"
        @"  uint r = rows[p.base_idx + idx];\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s + tiisg; j < e; j += 32u) sum = fma(val[j], x[ci[j]], sum);\n"
        @"  sum = simd_sum(sum);\n"
        @"  if (tiisg == 0u) y[r] = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, y[r], p.alpha * sum);\n"
        @"}\n"
        @"kernel void spmv_sub16_med_f32(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const float *val [[buffer(2)]], device const float *x [[buffer(3)]], device float *y [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmv_params &p [[buffer(6)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint sub = tiisg >> 4u, lid = tiisg & 15u;\n"
        @"  uint idx = (tgid * 8u + sg) * 2u + sub;\n"
        @"  if (idx >= p.count) return;\n"
        @"  uint r = rows[p.base_idx + idx];\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s + lid; j < e; j += 16u) sum = fma(val[j], x[ci[j]], sum);\n"
        @"  sum += simd_shuffle_xor(sum, 8u); sum += simd_shuffle_xor(sum, 4u);\n"
        @"  sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 1u);\n"
        @"  if (lid == 0u) y[r] = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, y[r], p.alpha * sum);\n"
        @"}\n"
        @"kernel void spmv_sub8_direct_f32(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const float *val [[buffer(2)]], device const float *x [[buffer(3)]], device float *y [[buffer(4)]],\n"
        @"  constant gpu_spmv_params &p [[buffer(5)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint sub = tiisg >> 3u, lid = tiisg & 7u;\n"
        @"  uint idx = (tgid * 8u + sg) * 4u + sub;\n"
        @"  if (idx >= p.count) return;\n"
        @"  uint r = p.base_idx + idx;\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s + lid; j < e; j += 8u) sum = fma(val[j], x[ci[j]], sum);\n"
        @"  sum += simd_shuffle_xor(sum, 4u); sum += simd_shuffle_xor(sum, 2u);\n"
        @"  sum += simd_shuffle_xor(sum, 1u);\n"
        @"  if (lid == 0u) y[r] = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, y[r], p.alpha * sum);\n"
        @"}\n"
        @"kernel void spmv_sub16_direct_f32(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const float *val [[buffer(2)]], device const float *x [[buffer(3)]], device float *y [[buffer(4)]],\n"
        @"  constant gpu_spmv_params &p [[buffer(5)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint sub = tiisg >> 4u, lid = tiisg & 15u;\n"
        @"  uint idx = (tgid * 8u + sg) * 2u + sub;\n"
        @"  if (idx >= p.count) return;\n"
        @"  uint r = p.base_idx + idx;\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s + lid; j < e; j += 16u) sum = fma(val[j], x[ci[j]], sum);\n"
        @"  sum += simd_shuffle_xor(sum, 8u); sum += simd_shuffle_xor(sum, 4u);\n"
        @"  sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 1u);\n"
        @"  if (lid == 0u) y[r] = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, y[r], p.alpha * sum);\n"
        @"}\n"
        @"kernel void spmv_vec_direct_f32(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const float *val [[buffer(2)]], device const float *x [[buffer(3)]], device float *y [[buffer(4)]],\n"
        @"  constant gpu_spmv_params &p [[buffer(5)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tgid * 8u + sg;\n"
        @"  if (idx >= p.count) return;\n"
        @"  uint r = p.base_idx + idx;\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s + tiisg; j < e; j += 32u) sum = fma(val[j], x[ci[j]], sum);\n"
        @"  sum = simd_sum(sum);\n"
        @"  if (tiisg == 0u) y[r] = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, y[r], p.alpha * sum);\n"
        @"}\n"
        @"kernel void spmv_long_chunk_f32(device const uint *ci [[buffer(0)]], device const float *val [[buffer(1)]],\n"
        @"  device const float *x [[buffer(2)]], device const gpu_chunk_desc *chunks [[buffer(3)]],\n"
        @"  device float *partials [[buffer(4)]], constant gpu_spmv_params &p [[buffer(5)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        @"  uint sg [[simdgroup_index_in_threadgroup]], uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  gpu_chunk_desc ch = chunks[p.base_idx + tgid];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = ch.nz_start + tid; j < ch.nz_end; j += 256u) sum = fma(val[j], x[ci[j]], sum);\n"
        @"  sum = simd_sum(sum);\n"
        @"  threadgroup float red[8];\n"
        @"  if (tiisg == 0u) red[sg] = sum;\n"
        @"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"  if (tid == 0u) {\n"
        @"    float t = 0.0f;\n"
        @"    for (uint i = 0u; i < 8u; i++) t += red[i];\n"
        @"    partials[p.base_idx + tgid] = t;\n"
        @"  }\n"
        @"}\n"
        @"kernel void spmv_long_reduce_f32(device const float *partials [[buffer(0)]],\n"
        @"  device const gpu_long_row_desc *lrows [[buffer(1)]], device float *y [[buffer(2)]],\n"
        @"  constant gpu_spmv_params &p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
        @"  if (gid >= p.count) return;\n"
        @"  gpu_long_row_desc lr = lrows[p.base_idx + gid];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint i = 0u; i < lr.c_count; i++) sum += partials[lr.c_start + i];\n"
        @"  y[lr.row] = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, y[lr.row], p.alpha * sum);\n"
        @"}\n"

        // --- CSR SpMV FP16 (strict float32 accumulation) ---
        @"kernel void spmv_short_f16(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const half *val [[buffer(2)]], device const half *x [[buffer(3)]], device half *y [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmv_params &p [[buffer(6)]],\n"
        @"  uint gid [[thread_position_in_grid]]) {\n"
        @"  if (gid >= p.count) return;\n"
        @"  uint r = rows[p.base_idx + gid];\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s; j < e; j++) sum = fma(float(val[j]), float(x[ci[j]]), sum);\n"
        @"  float v = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, float(y[r]), p.alpha * sum);\n"
        @"  y[r] = half(v);\n"
        @"}\n"
        @"kernel void spmv_med_f16(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const half *val [[buffer(2)]], device const half *x [[buffer(3)]], device half *y [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmv_params &p [[buffer(6)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tgid * 8u + sg;\n"
        @"  if (idx >= p.count) return;\n"
        @"  uint r = rows[p.base_idx + idx];\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s + tiisg; j < e; j += 32u) sum = fma(float(val[j]), float(x[ci[j]]), sum);\n"
        @"  sum = simd_sum(sum);\n"
        @"  if (tiisg == 0u) {\n"
        @"    float v = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, float(y[r]), p.alpha * sum);\n"
        @"    y[r] = half(v);\n"
        @"  }\n"
        @"}\n"
        @"kernel void spmv_sub16_med_f16(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const half *val [[buffer(2)]], device const half *x [[buffer(3)]], device half *y [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmv_params &p [[buffer(6)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint sub = tiisg >> 4u, lid = tiisg & 15u;\n"
        @"  uint idx = (tgid * 8u + sg) * 2u + sub;\n"
        @"  if (idx >= p.count) return;\n"
        @"  uint r = rows[p.base_idx + idx];\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s + lid; j < e; j += 16u) sum = fma(float(val[j]), float(x[ci[j]]), sum);\n"
        @"  sum += simd_shuffle_xor(sum, 8u); sum += simd_shuffle_xor(sum, 4u);\n"
        @"  sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 1u);\n"
        @"  if (lid == 0u) {\n"
        @"    float v = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, float(y[r]), p.alpha * sum);\n"
        @"    y[r] = half(v);\n"
        @"  }\n"
        @"}\n"
        @"kernel void spmv_sub8_direct_f16(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const half *val [[buffer(2)]], device const half *x [[buffer(3)]], device half *y [[buffer(4)]],\n"
        @"  constant gpu_spmv_params &p [[buffer(5)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint sub = tiisg >> 3u, lid = tiisg & 7u;\n"
        @"  uint idx = (tgid * 8u + sg) * 4u + sub;\n"
        @"  if (idx >= p.count) return;\n"
        @"  uint r = p.base_idx + idx;\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s + lid; j < e; j += 8u) sum = fma(float(val[j]), float(x[ci[j]]), sum);\n"
        @"  sum += simd_shuffle_xor(sum, 4u); sum += simd_shuffle_xor(sum, 2u);\n"
        @"  sum += simd_shuffle_xor(sum, 1u);\n"
        @"  if (lid == 0u) {\n"
        @"    float v = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, float(y[r]), p.alpha * sum);\n"
        @"    y[r] = half(v);\n"
        @"  }\n"
        @"}\n"
        @"kernel void spmv_sub16_direct_f16(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const half *val [[buffer(2)]], device const half *x [[buffer(3)]], device half *y [[buffer(4)]],\n"
        @"  constant gpu_spmv_params &p [[buffer(5)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint sub = tiisg >> 4u, lid = tiisg & 15u;\n"
        @"  uint idx = (tgid * 8u + sg) * 2u + sub;\n"
        @"  if (idx >= p.count) return;\n"
        @"  uint r = p.base_idx + idx;\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s + lid; j < e; j += 16u) sum = fma(float(val[j]), float(x[ci[j]]), sum);\n"
        @"  sum += simd_shuffle_xor(sum, 8u); sum += simd_shuffle_xor(sum, 4u);\n"
        @"  sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 1u);\n"
        @"  if (lid == 0u) {\n"
        @"    float v = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, float(y[r]), p.alpha * sum);\n"
        @"    y[r] = half(v);\n"
        @"  }\n"
        @"}\n"
        @"kernel void spmv_vec_direct_f16(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const half *val [[buffer(2)]], device const half *x [[buffer(3)]], device half *y [[buffer(4)]],\n"
        @"  constant gpu_spmv_params &p [[buffer(5)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tgid * 8u + sg;\n"
        @"  if (idx >= p.count) return;\n"
        @"  uint r = p.base_idx + idx;\n"
        @"  uint s = rp[r], e = rp[r + 1u];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = s + tiisg; j < e; j += 32u) sum = fma(float(val[j]), float(x[ci[j]]), sum);\n"
        @"  sum = simd_sum(sum);\n"
        @"  if (tiisg == 0u) {\n"
        @"    float v = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, float(y[r]), p.alpha * sum);\n"
        @"    y[r] = half(v);\n"
        @"  }\n"
        @"}\n"
        @"kernel void spmv_long_chunk_f16(device const uint *ci [[buffer(0)]], device const half *val [[buffer(1)]],\n"
        @"  device const half *x [[buffer(2)]], device const gpu_chunk_desc *chunks [[buffer(3)]],\n"
        @"  device float *partials [[buffer(4)]], constant gpu_spmv_params &p [[buffer(5)]],\n"
        @"  uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        @"  uint sg [[simdgroup_index_in_threadgroup]], uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  gpu_chunk_desc ch = chunks[p.base_idx + tgid];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint j = ch.nz_start + tid; j < ch.nz_end; j += 256u) sum = fma(float(val[j]), float(x[ci[j]]), sum);\n"
        @"  sum = simd_sum(sum);\n"
        @"  threadgroup float red[8];\n"
        @"  if (tiisg == 0u) red[sg] = sum;\n"
        @"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"  if (tid == 0u) {\n"
        @"    float t = 0.0f;\n"
        @"    for (uint i = 0u; i < 8u; i++) t += red[i];\n"
        @"    partials[p.base_idx + tgid] = t;\n"
        @"  }\n"
        @"}\n"
        @"kernel void spmv_long_reduce_f16(device const float *partials [[buffer(0)]],\n"
        @"  device const gpu_long_row_desc *lrows [[buffer(1)]], device half *y [[buffer(2)]],\n"
        @"  constant gpu_spmv_params &p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
        @"  if (gid >= p.count) return;\n"
        @"  gpu_long_row_desc lr = lrows[p.base_idx + gid];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint i = 0u; i < lr.c_count; i++) sum += partials[lr.c_start + i];\n"
        @"  float v = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, float(y[lr.row]), p.alpha * sum);\n"
        @"  y[lr.row] = half(v);\n"
        @"}\n"

        // --- CSR SpMM FP32 (N-tiled simdgroup-per-row + long-row split) ---
        @"kernel void spmm_bn32_f32(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const float *val [[buffer(2)]], device const float *B [[buffer(3)]], device float *C [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmm_params &p [[buffer(6)]],\n"
        @"  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tg.y * 8u + sg; if (idx >= p.count) return;\n"
        @"  uint row = (p.use_rows != 0u) ? rows[p.base_idx + idx] : (p.base_idx + idx);\n"
        @"  uint col = tg.x * 32u + tiisg;\n"
        @"  uint s = rp[row], e = rp[row + 1u];\n"
        @"  float acc = 0.0f;\n"
        @"  for (uint base = s; base < e; base += 32u) {\n"
        @"    uint j = base + tiisg;\n"
        @"    uint kidx = (j < e) ? ci[j] : 0u;\n"
        @"    float aval = (j < e) ? val[j] : 0.0f;\n"
        @"    uint cnt = min(32u, e - base);\n"
        @"    for (uint t = 0u; t < cnt; t++) {\n"
        @"      uint kk = simd_shuffle(kidx, t);\n"
        @"      float av = simd_shuffle(aval, t);\n"
        @"      if (col < p.n) acc = fma(av, B[(ulong)kk * p.n + col], acc);\n"
        @"    }\n"
        @"  }\n"
        @"  if (col < p.n) {\n"
        @"    ulong oi = (ulong)row * p.n + col;\n"
        @"    C[oi] = (p.beta == 0.0f) ? (p.alpha * acc) : fma(p.beta, C[oi], p.alpha * acc);\n"
        @"  }\n"
        @"}\n"
        @"kernel void spmm_bn64_f32(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const float *val [[buffer(2)]], device const float *B [[buffer(3)]], device float *C [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmm_params &p [[buffer(6)]],\n"
        @"  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tg.y * 4u + sg; if (idx >= p.count) return;\n"
        @"  uint row = (p.use_rows != 0u) ? rows[p.base_idx + idx] : (p.base_idx + idx);\n"
        @"  uint col = tg.x * 64u + tiisg * 2u;\n"
        @"  uint s = rp[row], e = rp[row + 1u];\n"
        @"  float2 acc = float2(0.0f);\n"
        @"  for (uint base = s; base < e; base += 32u) {\n"
        @"    uint j = base + tiisg;\n"
        @"    uint kidx = (j < e) ? ci[j] : 0u;\n"
        @"    float aval = (j < e) ? val[j] : 0.0f;\n"
        @"    uint cnt = min(32u, e - base);\n"
        @"    uint t = 0u;\n"
        @"    for (; t + 4u <= cnt; t += 4u) {\n"
        @"      uint k0 = simd_shuffle(kidx, t), k1 = simd_shuffle(kidx, t + 1u);\n"
        @"      uint k2 = simd_shuffle(kidx, t + 2u), k3 = simd_shuffle(kidx, t + 3u);\n"
        @"      float a0 = simd_shuffle(aval, t), a1 = simd_shuffle(aval, t + 1u);\n"
        @"      float a2 = simd_shuffle(aval, t + 2u), a3 = simd_shuffle(aval, t + 3u);\n"
        @"      float2 b0 = *(device const float2 *)(B + (ulong)k0 * p.n + col);\n"
        @"      float2 b1 = *(device const float2 *)(B + (ulong)k1 * p.n + col);\n"
        @"      float2 b2 = *(device const float2 *)(B + (ulong)k2 * p.n + col);\n"
        @"      float2 b3 = *(device const float2 *)(B + (ulong)k3 * p.n + col);\n"
        @"      acc = fma(a0, b0, acc); acc = fma(a1, b1, acc);\n"
        @"      acc = fma(a2, b2, acc); acc = fma(a3, b3, acc);\n"
        @"    }\n"
        @"    for (; t < cnt; t++) {\n"
        @"      uint kk = simd_shuffle(kidx, t);\n"
        @"      float av = simd_shuffle(aval, t);\n"
        @"      acc = fma(av, *(device const float2 *)(B + (ulong)kk * p.n + col), acc);\n"
        @"    }\n"
        @"  }\n"
        @"  ulong oi = (ulong)row * p.n + col;\n"
        @"  float2 out = acc * p.alpha;\n"
        @"  if (p.beta != 0.0f) out = fma(float2(p.beta), *(device const float2 *)(C + oi), out);\n"
        @"  *(device float2 *)(C + oi) = out;\n"
        @"}\n"
        @"kernel void spmm_bn128_f32(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const float *val [[buffer(2)]], device const float *B [[buffer(3)]], device float *C [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmm_params &p [[buffer(6)]],\n"
        @"  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tg.y * 4u + sg; if (idx >= p.count) return;\n"
        @"  uint row = (p.use_rows != 0u) ? rows[p.base_idx + idx] : (p.base_idx + idx);\n"
        @"  uint col = tg.x * 128u + tiisg * 4u;\n"
        @"  uint s = rp[row], e = rp[row + 1u];\n"
        @"  float4 acc = float4(0.0f);\n"
        @"  for (uint base = s; base < e; base += 32u) {\n"
        @"    uint j = base + tiisg;\n"
        @"    uint kidx = (j < e) ? ci[j] : 0u;\n"
        @"    float aval = (j < e) ? val[j] : 0.0f;\n"
        @"    uint cnt = min(32u, e - base);\n"
        @"    uint t = 0u;\n"
        @"    for (; t + 4u <= cnt; t += 4u) {\n"
        @"      uint k0 = simd_shuffle(kidx, t), k1 = simd_shuffle(kidx, t + 1u);\n"
        @"      uint k2 = simd_shuffle(kidx, t + 2u), k3 = simd_shuffle(kidx, t + 3u);\n"
        @"      float a0 = simd_shuffle(aval, t), a1 = simd_shuffle(aval, t + 1u);\n"
        @"      float a2 = simd_shuffle(aval, t + 2u), a3 = simd_shuffle(aval, t + 3u);\n"
        @"      float4 b0 = *(device const float4 *)(B + (ulong)k0 * p.n + col);\n"
        @"      float4 b1 = *(device const float4 *)(B + (ulong)k1 * p.n + col);\n"
        @"      float4 b2 = *(device const float4 *)(B + (ulong)k2 * p.n + col);\n"
        @"      float4 b3 = *(device const float4 *)(B + (ulong)k3 * p.n + col);\n"
        @"      acc = fma(a0, b0, acc); acc = fma(a1, b1, acc);\n"
        @"      acc = fma(a2, b2, acc); acc = fma(a3, b3, acc);\n"
        @"    }\n"
        @"    for (; t < cnt; t++) {\n"
        @"      uint kk = simd_shuffle(kidx, t); float av = simd_shuffle(aval, t);\n"
        @"      acc = fma(av, *(device const float4 *)(B + (ulong)kk * p.n + col), acc);\n"
        @"    }\n"
        @"  }\n"
        @"  ulong oi = (ulong)row * p.n + col;\n"
        @"  float4 out = acc * p.alpha;\n"
        @"  if (p.beta != 0.0f) out = fma(float4(p.beta), *(device const float4 *)(C + oi), out);\n"
        @"  *(device float4 *)(C + oi) = out;\n"
        @"}\n"
        @"kernel void spmm_bn256_f32(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const float *val [[buffer(2)]], device const float *B [[buffer(3)]], device float *C [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmm_params &p [[buffer(6)]],\n"
        @"  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tg.y * 4u + sg; if (idx >= p.count) return;\n"
        @"  uint row = (p.use_rows != 0u) ? rows[p.base_idx + idx] : (p.base_idx + idx);\n"
        @"  uint col0 = tg.x * 256u + tiisg * 4u;\n"
        @"  uint col1 = col0 + 128u;\n"
        @"  uint s = rp[row], e = rp[row + 1u];\n"
        @"  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);\n"
        @"  for (uint base = s; base < e; base += 32u) {\n"
        @"    uint j = base + tiisg;\n"
        @"    uint kidx = (j < e) ? ci[j] : 0u;\n"
        @"    float aval = (j < e) ? val[j] : 0.0f;\n"
        @"    uint cnt = min(32u, e - base);\n"
        @"    for (uint t = 0u; t < cnt; t++) {\n"
        @"      uint kk = simd_shuffle(kidx, t); float av = simd_shuffle(aval, t);\n"
        @"      ulong ro = (ulong)kk * p.n;\n"
        @"      acc0 = fma(av, *(device const float4 *)(B + ro + col0), acc0);\n"
        @"      acc1 = fma(av, *(device const float4 *)(B + ro + col1), acc1);\n"
        @"    }\n"
        @"  }\n"
        @"  ulong ro = (ulong)row * p.n;\n"
        @"  float4 o0 = acc0 * p.alpha, o1 = acc1 * p.alpha;\n"
        @"  if (p.beta != 0.0f) {\n"
        @"    o0 = fma(float4(p.beta), *(device const float4 *)(C + ro + col0), o0);\n"
        @"    o1 = fma(float4(p.beta), *(device const float4 *)(C + ro + col1), o1);\n"
        @"  }\n"
        @"  *(device float4 *)(C + ro + col0) = o0;\n"
        @"  *(device float4 *)(C + ro + col1) = o1;\n"
        @"}\n"
        @"kernel void spmm_long_chunk_f32(device const uint *ci [[buffer(0)]], device const float *val [[buffer(1)]],\n"
        @"  device const float *B [[buffer(2)]], device const gpu_chunk_desc *chunks [[buffer(3)]],\n"
        @"  device float *partials [[buffer(4)]], constant gpu_spmm_params &p [[buffer(5)]],\n"
        @"  uint2 tg [[threadgroup_position_in_grid]], uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint cid = p.base_idx + tg.y;\n"
        @"  uint col = tg.x * 32u + tiisg;\n"
        @"  gpu_chunk_desc ch = chunks[cid];\n"
        @"  float acc = 0.0f;\n"
        @"  for (uint base = ch.nz_start; base < ch.nz_end; base += 32u) {\n"
        @"    uint j = base + tiisg;\n"
        @"    uint kidx = (j < ch.nz_end) ? ci[j] : 0u;\n"
        @"    float aval = (j < ch.nz_end) ? val[j] : 0.0f;\n"
        @"    uint cnt = min(32u, ch.nz_end - base);\n"
        @"    for (uint t = 0u; t < cnt; t++) {\n"
        @"      uint kk = simd_shuffle(kidx, t); float av = simd_shuffle(aval, t);\n"
        @"      if (col < p.n) acc = fma(av, B[(ulong)kk * p.n + col], acc);\n"
        @"    }\n"
        @"  }\n"
        @"  if (col < p.n) partials[(ulong)cid * p.n + col] = acc;\n"
        @"}\n"
        @"kernel void spmm_long_reduce_f32(device const float *partials [[buffer(0)]],\n"
        @"  device const gpu_long_row_desc *lrows [[buffer(1)]], device float *C [[buffer(2)]],\n"
        @"  constant gpu_spmm_params &p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {\n"
        @"  if (gid.y >= p.count || gid.x >= p.n) return;\n"
        @"  gpu_long_row_desc lr = lrows[p.base_idx + gid.y];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint i = 0u; i < lr.c_count; i++) sum += partials[(ulong)(lr.c_start + i) * p.n + gid.x];\n"
        @"  ulong oi = (ulong)lr.row * p.n + gid.x;\n"
        @"  C[oi] = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, C[oi], p.alpha * sum);\n"
        @"}\n"

        // --- CSR SpMM FP16 (strict float32 accumulation) ---
        @"kernel void spmm_bn32_f16(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const half *val [[buffer(2)]], device const half *B [[buffer(3)]], device half *C [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmm_params &p [[buffer(6)]],\n"
        @"  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tg.y * 8u + sg; if (idx >= p.count) return;\n"
        @"  uint row = (p.use_rows != 0u) ? rows[p.base_idx + idx] : (p.base_idx + idx);\n"
        @"  uint col = tg.x * 32u + tiisg;\n"
        @"  uint s = rp[row], e = rp[row + 1u];\n"
        @"  float acc = 0.0f;\n"
        @"  for (uint base = s; base < e; base += 32u) {\n"
        @"    uint j = base + tiisg;\n"
        @"    uint kidx = (j < e) ? ci[j] : 0u;\n"
        @"    float aval = (j < e) ? float(val[j]) : 0.0f;\n"
        @"    uint cnt = min(32u, e - base);\n"
        @"    for (uint t = 0u; t < cnt; t++) {\n"
        @"      uint kk = simd_shuffle(kidx, t); float av = simd_shuffle(aval, t);\n"
        @"      if (col < p.n) acc = fma(av, float(B[(ulong)kk * p.n + col]), acc);\n"
        @"    }\n"
        @"  }\n"
        @"  if (col < p.n) {\n"
        @"    ulong oi = (ulong)row * p.n + col;\n"
        @"    float v = (p.beta == 0.0f) ? (p.alpha * acc) : fma(p.beta, float(C[oi]), p.alpha * acc);\n"
        @"    C[oi] = half(v);\n"
        @"  }\n"
        @"}\n"
        @"kernel void spmm_bn128_f16(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const half *val [[buffer(2)]], device const half *B [[buffer(3)]], device half *C [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmm_params &p [[buffer(6)]],\n"
        @"  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tg.y * 4u + sg; if (idx >= p.count) return;\n"
        @"  uint row = (p.use_rows != 0u) ? rows[p.base_idx + idx] : (p.base_idx + idx);\n"
        @"  uint col = tg.x * 128u + tiisg * 4u;\n"
        @"  uint s = rp[row], e = rp[row + 1u];\n"
        @"  float4 acc = float4(0.0f);\n"
        @"  for (uint base = s; base < e; base += 32u) {\n"
        @"    uint j = base + tiisg;\n"
        @"    uint kidx = (j < e) ? ci[j] : 0u;\n"
        @"    float aval = (j < e) ? float(val[j]) : 0.0f;\n"
        @"    uint cnt = min(32u, e - base);\n"
        @"    for (uint t = 0u; t < cnt; t++) {\n"
        @"      uint kk = simd_shuffle(kidx, t); float av = simd_shuffle(aval, t);\n"
        @"      half4 bv = *(device const half4 *)(B + (ulong)kk * p.n + col);\n"
        @"      acc = fma(av, float4(bv), acc);\n"
        @"    }\n"
        @"  }\n"
        @"  ulong oi = (ulong)row * p.n + col;\n"
        @"  float4 out = acc * p.alpha;\n"
        @"  if (p.beta != 0.0f) out = fma(float4(p.beta), float4(*(device const half4 *)(C + oi)), out);\n"
        @"  *(device half4 *)(C + oi) = half4(out);\n"
        @"}\n"
        @"kernel void spmm_bn256_f16(device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],\n"
        @"  device const half *val [[buffer(2)]], device const half *B [[buffer(3)]], device half *C [[buffer(4)]],\n"
        @"  device const uint *rows [[buffer(5)]], constant gpu_spmm_params &p [[buffer(6)]],\n"
        @"  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
        @"  uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint idx = tg.y * 4u + sg; if (idx >= p.count) return;\n"
        @"  uint row = (p.use_rows != 0u) ? rows[p.base_idx + idx] : (p.base_idx + idx);\n"
        @"  uint col = tg.x * 256u + tiisg * 8u;\n"
        @"  uint s = rp[row], e = rp[row + 1u];\n"
        @"  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);\n"
        @"  for (uint base = s; base < e; base += 32u) {\n"
        @"    uint j = base + tiisg;\n"
        @"    uint kidx = (j < e) ? ci[j] : 0u;\n"
        @"    float aval = (j < e) ? float(val[j]) : 0.0f;\n"
        @"    uint cnt = min(32u, e - base);\n"
        @"    for (uint t = 0u; t < cnt; t++) {\n"
        @"      uint kk = simd_shuffle(kidx, t); float av = simd_shuffle(aval, t);\n"
        @"      vec<half, 8> bv = *(device const vec<half, 8> *)(B + (ulong)kk * p.n + col);\n"
        @"      acc0 = fma(av, float4(float(bv[0]), float(bv[1]), float(bv[2]), float(bv[3])), acc0);\n"
        @"      acc1 = fma(av, float4(float(bv[4]), float(bv[5]), float(bv[6]), float(bv[7])), acc1);\n"
        @"    }\n"
        @"  }\n"
        @"  ulong oi = (ulong)row * p.n + col;\n"
        @"  float4 o0 = acc0 * p.alpha, o1 = acc1 * p.alpha;\n"
        @"  if (p.beta != 0.0f) {\n"
        @"    vec<half, 8> old = *(device const vec<half, 8> *)(C + oi);\n"
        @"    o0 = fma(float4(p.beta), float4(float(old[0]), float(old[1]), float(old[2]), float(old[3])), o0);\n"
        @"    o1 = fma(float4(p.beta), float4(float(old[4]), float(old[5]), float(old[6]), float(old[7])), o1);\n"
        @"  }\n"
        @"  *(device vec<half, 8> *)(C + oi) = vec<half, 8>(half(o0.x), half(o0.y), half(o0.z), half(o0.w), "
        @"half(o1.x), half(o1.y), half(o1.z), half(o1.w));\n"
        @"}\n"
        @"kernel void spmm_long_chunk_f16(device const uint *ci [[buffer(0)]], device const half *val [[buffer(1)]],\n"
        @"  device const half *B [[buffer(2)]], device const gpu_chunk_desc *chunks [[buffer(3)]],\n"
        @"  device float *partials [[buffer(4)]], constant gpu_spmm_params &p [[buffer(5)]],\n"
        @"  uint2 tg [[threadgroup_position_in_grid]], uint tiisg [[thread_index_in_simdgroup]]) {\n"
        @"  uint cid = p.base_idx + tg.y;\n"
        @"  uint col = tg.x * 32u + tiisg;\n"
        @"  gpu_chunk_desc ch = chunks[cid];\n"
        @"  float acc = 0.0f;\n"
        @"  for (uint base = ch.nz_start; base < ch.nz_end; base += 32u) {\n"
        @"    uint j = base + tiisg;\n"
        @"    uint kidx = (j < ch.nz_end) ? ci[j] : 0u;\n"
        @"    float aval = (j < ch.nz_end) ? float(val[j]) : 0.0f;\n"
        @"    uint cnt = min(32u, ch.nz_end - base);\n"
        @"    for (uint t = 0u; t < cnt; t++) {\n"
        @"      uint kk = simd_shuffle(kidx, t); float av = simd_shuffle(aval, t);\n"
        @"      if (col < p.n) acc = fma(av, float(B[(ulong)kk * p.n + col]), acc);\n"
        @"    }\n"
        @"  }\n"
        @"  if (col < p.n) partials[(ulong)cid * p.n + col] = acc;\n"
        @"}\n"
        @"kernel void spmm_long_reduce_f16(device const float *partials [[buffer(0)]],\n"
        @"  device const gpu_long_row_desc *lrows [[buffer(1)]], device half *C [[buffer(2)]],\n"
        @"  constant gpu_spmm_params &p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {\n"
        @"  if (gid.y >= p.count || gid.x >= p.n) return;\n"
        @"  gpu_long_row_desc lr = lrows[p.base_idx + gid.y];\n"
        @"  float sum = 0.0f;\n"
        @"  for (uint i = 0u; i < lr.c_count; i++) sum += partials[(ulong)(lr.c_start + i) * p.n + gid.x];\n"
        @"  ulong oi = (ulong)lr.row * p.n + gid.x;\n"
        @"  float v = (p.beta == 0.0f) ? (p.alpha * sum) : fma(p.beta, float(C[oi]), p.alpha * sum);\n"
        @"  C[oi] = half(v);\n"
        @"}\n"];

    // Append all 24 named-scalar simdgroup_matrix BSR SpMM kernels.
    struct {
        NSString *base;
        uint32_t bs, bn, sgm, sgn;
    } bsr_cfgs[] = {
        {@"bsr32_bn64", 32u, 64u, 2u, 2u},
        {@"bsr32_bn32", 32u, 32u, 2u, 2u},
        {@"bsr16_bn64", 16u, 64u, 1u, 2u},
        {@"bsr16_bn32", 16u, 32u, 1u, 1u},
        {@"bsr8_bn64", 8u, 64u, 1u, 2u},
        {@"bsr8_bn32", 8u, 32u, 1u, 1u},
    };
    for (size_t i = 0u; i < sizeof bsr_cfgs / sizeof bsr_cfgs[0]; i++) {
        [src appendString:gen_bsr_kernel_msl(
                              [bsr_cfgs[i].base stringByAppendingString:@"_f32_al"],
                              bsr_cfgs[i].bs, bsr_cfgs[i].bn, bsr_cfgs[i].sgm,
                              bsr_cfgs[i].sgn, 0, 1)];
        [src appendString:gen_bsr_kernel_msl(
                              [bsr_cfgs[i].base stringByAppendingString:@"_f32_gen"],
                              bsr_cfgs[i].bs, bsr_cfgs[i].bn, bsr_cfgs[i].sgm,
                              bsr_cfgs[i].sgn, 0, 0)];
        [src appendString:gen_bsr_kernel_msl(
                              [bsr_cfgs[i].base stringByAppendingString:@"_f16_al"],
                              bsr_cfgs[i].bs, bsr_cfgs[i].bn, bsr_cfgs[i].sgm,
                              bsr_cfgs[i].sgn, 1, 1)];
        [src appendString:gen_bsr_kernel_msl(
                              [bsr_cfgs[i].base stringByAppendingString:@"_f16_gen"],
                              bsr_cfgs[i].bs, bsr_cfgs[i].bn, bsr_cfgs[i].sgm,
                              bsr_cfgs[i].sgn, 1, 0)];
    }
    return src;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "Metal shader function missing");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "Metal pipeline creation failed");
    }
    return pso;
}

static int load_bsr_set(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *base,
                        bsr_pso_set *out, char *msg, size_t msg_sz)
{
    out->f32_al = make_pso(dev, lib, [base stringByAppendingString:@"_f32_al"],
                           msg, msg_sz);
    out->f32_gen = make_pso(
        dev, lib, [base stringByAppendingString:@"_f32_gen"], msg, msg_sz);
    out->f16_al = make_pso(dev, lib, [base stringByAppendingString:@"_f16_al"],
                           msg, msg_sz);
    out->f16_gen = make_pso(
        dev, lib, [base stringByAppendingString:@"_f16_gen"], msg, msg_sz);
    return out->f32_al != nil && out->f32_gen != nil && out->f16_al != nil &&
           out->f16_gen != nil;
}

static sparse_gpu_cache *get_device_cache(id<MTLDevice> dev, char *msg,
                                          size_t msg_sz)
{
    uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_cache_lock);
    for (size_t i = 0u; i < g_cache_count; i++) {
        if (g_caches[i]->registry_id == rid) {
            sparse_gpu_cache *found = g_caches[i];
            pthread_mutex_unlock(&g_cache_lock);
            return found;
        }
    }

    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    NSString *src = build_sparse_msl();
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "Metal sparse shader compilation failed");
        pthread_mutex_unlock(&g_cache_lock);
        return NULL;
    }

    sparse_gpu_cache *c = calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msg_sz, "out of memory allocating Metal cache");
        pthread_mutex_unlock(&g_cache_lock);
        return NULL;
    }
    c->registry_id = rid;
    c->lib = lib;

    int ok = 1;
    ok = ok && (c->scale_f32 = make_pso(dev, lib, @"sparse_scale_f32", msg, msg_sz)) != nil;
    ok = ok && (c->scale_f16 = make_pso(dev, lib, @"sparse_scale_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_short_f32 = make_pso(dev, lib, @"spmv_short_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_med_f32 = make_pso(dev, lib, @"spmv_med_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_sub16_med_f32 = make_pso(dev, lib, @"spmv_sub16_med_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_sub8_direct_f32 = make_pso(dev, lib, @"spmv_sub8_direct_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_sub16_direct_f32 = make_pso(dev, lib, @"spmv_sub16_direct_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_vec_direct_f32 = make_pso(dev, lib, @"spmv_vec_direct_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_long_chunk_f32 = make_pso(dev, lib, @"spmv_long_chunk_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_long_reduce_f32 = make_pso(dev, lib, @"spmv_long_reduce_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_short_f16 = make_pso(dev, lib, @"spmv_short_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_med_f16 = make_pso(dev, lib, @"spmv_med_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_sub16_med_f16 = make_pso(dev, lib, @"spmv_sub16_med_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_sub8_direct_f16 = make_pso(dev, lib, @"spmv_sub8_direct_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_sub16_direct_f16 = make_pso(dev, lib, @"spmv_sub16_direct_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_vec_direct_f16 = make_pso(dev, lib, @"spmv_vec_direct_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_long_chunk_f16 = make_pso(dev, lib, @"spmv_long_chunk_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmv_long_reduce_f16 = make_pso(dev, lib, @"spmv_long_reduce_f16", msg, msg_sz)) != nil;

    ok = ok && (c->spmm_bn32_f32 = make_pso(dev, lib, @"spmm_bn32_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmm_bn64_f32 = make_pso(dev, lib, @"spmm_bn64_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmm_bn128_f32 = make_pso(dev, lib, @"spmm_bn128_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmm_bn256_f32 = make_pso(dev, lib, @"spmm_bn256_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmm_long_chunk_f32 = make_pso(dev, lib, @"spmm_long_chunk_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmm_long_reduce_f32 = make_pso(dev, lib, @"spmm_long_reduce_f32", msg, msg_sz)) != nil;
    ok = ok && (c->spmm_bn32_f16 = make_pso(dev, lib, @"spmm_bn32_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmm_bn128_f16 = make_pso(dev, lib, @"spmm_bn128_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmm_bn256_f16 = make_pso(dev, lib, @"spmm_bn256_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmm_long_chunk_f16 = make_pso(dev, lib, @"spmm_long_chunk_f16", msg, msg_sz)) != nil;
    ok = ok && (c->spmm_long_reduce_f16 = make_pso(dev, lib, @"spmm_long_reduce_f16", msg, msg_sz)) != nil;

    ok = ok && load_bsr_set(dev, lib, @"bsr32_bn64", &c->bsr32_bn64, msg, msg_sz);
    ok = ok && load_bsr_set(dev, lib, @"bsr32_bn32", &c->bsr32_bn32, msg, msg_sz);
    ok = ok && load_bsr_set(dev, lib, @"bsr16_bn64", &c->bsr16_bn64, msg, msg_sz);
    ok = ok && load_bsr_set(dev, lib, @"bsr16_bn32", &c->bsr16_bn32, msg, msg_sz);
    ok = ok && load_bsr_set(dev, lib, @"bsr8_bn64", &c->bsr8_bn64, msg, msg_sz);
    ok = ok && load_bsr_set(dev, lib, @"bsr8_bn32", &c->bsr8_bn32, msg, msg_sz);

    if (!ok) {
        free(c);
        pthread_mutex_unlock(&g_cache_lock);
        return NULL;
    }

    if (g_cache_count < sizeof g_caches / sizeof g_caches[0]) {
        g_caches[g_cache_count++] = c;
    }
    pthread_mutex_unlock(&g_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// GPU & Whole-Machine Plan Struct
// ---------------------------------------------------------------------------

struct bm_gpu_sparse {
    bm_sparse_desc desc;
    uint32_t row_blocks;
    uint32_t col_blocks;
    size_t elem_bytes;
    size_t b_bytes;
    size_t c_bytes;
    double total_flops;
    // Widest row in stored entries, for the AUTO routing cut.
    uint32_t max_row_nnz;

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    sparse_gpu_cache *cache;

    // Host copies of structure & values (used for NNZ binary search and lazy
    // paired CPU plan creation).
    uint32_t *row_ptr;
    uint32_t *col_idx;
    void *values;

    // GPU buffers for sparse A (nil when dtype == BM_SPARSE_F64).
    id<MTLBuffer> rp_buf;
    id<MTLBuffer> ci_buf;
    id<MTLBuffer> val_buf;

    // Sorted CSR row-bucket indices for O(log M) [row_start, row_end) slicing.
    uint32_t *short_rows;
    uint32_t short_count;
    uint32_t *med_rows;
    uint32_t med_count;
    gpu_long_row_desc *long_rows;
    uint32_t long_count;
    gpu_chunk_desc *long_chunks;
    uint32_t chunk_count;
    id<MTLBuffer> short_buf;
    id<MTLBuffer> med_buf;
    id<MTLBuffer> lrow_buf;
    id<MTLBuffer> chunk_buf;
    id<MTLBuffer> partials_buf;
    int spmm_use_long_split;
    uint32_t med_avg_deg;

    // Paired CPU plan (created on demand for CPU / HETERO / AUTO).
    bm_cpu_sparse *cpu_plan;
    int gpu_prepared;

    // Adaptive NNZ-balanced hetero split state (block-rows [0, hetero_split_br)
    // on GPU, [hetero_split_br, row_blocks) on CPU).
    uint32_t hetero_split_br;
    uint32_t hetero_calls;
    double gpu_rate; // nnz per ns
    double cpu_rate; // nnz per ns
    double gpu_launch_ns;
    double gpu_wake_ns;

    pthread_mutex_t lock;
};

// Binary-search lower_bound in sorted uint32_t array a[0..n).
static uint32_t lb_u32(const uint32_t *a, uint32_t n, uint32_t key)
{
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static uint32_t lb_lrow(const gpu_long_row_desc *a, uint32_t n, uint32_t key)
{
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (a[mid].row < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Finds block-row br in [1, row_blocks - 1] whose cumulative NNZ row_ptr[br]
// is closest to target_nnz (exact NNZ-balanced split even on skewed power-law
// matrices!).
static uint32_t find_nnz_split_br(const uint32_t *rp, uint32_t row_blocks,
                                  uint32_t target_nnz)
{
    if (row_blocks < 2u) {
        return row_blocks;
    }
    uint32_t lo = 1u, hi = row_blocks - 1u;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (rp[mid] < target_nnz) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo > 1u) {
        uint32_t d_cur = rp[lo] >= target_nnz ? (rp[lo] - target_nnz)
                                              : (target_nnz - rp[lo]);
        uint32_t d_prev = rp[lo - 1u] >= target_nnz
                              ? (rp[lo - 1u] - target_nnz)
                              : (target_nnz - rp[lo - 1u]);
        if (d_prev < d_cur) {
            lo--;
        }
    }
    return lo;
}

static uint32_t hetero_seed_split_br(const bm_gpu_sparse *plan)
{
    if (plan->row_blocks < 2u || plan->desc.nnz == 0u) {
        return plan->row_blocks;
    }
    // BSR FP16/FP32: G16 GPU ~7.3 TF vs SME2 CPU ~3.6 TF -> ~67% GPU.
    // CSR SpMV / SpMM: GPU ~260 GB/s vs CPU ~230 GB/s -> ~55% GPU.
    double frac = (plan->desc.format == BM_SPARSE_BSR && plan->desc.n >= 32u)
                      ? 0.67
                      : 0.55;
    uint32_t target = (uint32_t)llround((double)plan->desc.nnz * frac);
    return find_nnz_split_br(plan->row_ptr, plan->row_blocks, target);
}

static void update_rate(double *rate, double work, uint64_t ns)
{
    if (ns == 0ull || work <= 0.0) {
        return;
    }
    double m = work / (double)ns;
    if (*rate <= 0.0 || m > SPARSE_HETERO_SNAP_RATIO * (*rate)) {
        *rate = m;
    } else {
        *rate = (1.0 - SPARSE_HETERO_RATE_WEIGHT) * (*rate) +
                SPARSE_HETERO_RATE_WEIGHT * m;
    }
}

static void update_latency(double *lat, uint64_t ns)
{
    if (ns == 0ull || ns >= SPARSE_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    double m = (double)ns;
    if (*lat <= 0.0 || m * SPARSE_HETERO_SNAP_RATIO < *lat) {
        *lat = m;
    } else {
        *lat = (1.0 - SPARSE_HETERO_RATE_WEIGHT) * (*lat) +
               SPARSE_HETERO_RATE_WEIGHT * m;
    }
}

static void hetero_rebalance(bm_gpu_sparse *plan)
{
    if (plan->gpu_rate <= 0.0 || plan->cpu_rate <= 0.0 ||
        plan->row_blocks < 2u || plan->desc.nnz == 0u) {
        return;
    }
    double tot = (double)plan->desc.nnz;
    double share = plan->gpu_rate / (plan->gpu_rate + plan->cpu_rate);
    double target = tot * share;
    double oh = plan->gpu_launch_ns + plan->gpu_wake_ns;
    if (oh > 0.0) {
        double eff = (plan->gpu_rate * plan->cpu_rate) /
                     (plan->gpu_rate + plan->cpu_rate);
        double shift = oh * eff;
        target = target > shift ? (target - shift) : 0.0;
    }
    // Clamp GPU NNZ share to [35%, 88%] so neither device starves or drops out
    // of its active P-state on transient noise.
    double lo = tot * 0.35;
    double hi = tot * 0.88;
    if (target < lo) {
        target = lo;
    }
    if (target > hi) {
        target = hi;
    }
    uint32_t cur_nnz = plan->row_ptr[plan->hetero_split_br];
    if (fabs(target - (double)cur_nnz) < tot * SPARSE_HETERO_HYSTERESIS) {
        return;
    }
    plan->hetero_split_br =
        find_nnz_split_br(plan->row_ptr, plan->row_blocks,
                          (uint32_t)llround(target));
}

static bm_status wait_event_spin(bm_gpu_sparse *plan, uint64_t sig)
{
    uint64_t deadline = bm_cpu_now_ns() + SPARSE_GPU_SPIN_TIMEOUT_NS;
    while (plan->event.signaledValue < sig) {
        if (bm_cpu_now_ns() > deadline) {
            [plan->event waitUntilSignaledValue:sig timeoutMS:1000];
            if (plan->event.signaledValue < sig) {
                return BM_ERR_GPU;
            }
            break;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Metal GPU Encoding (Rows / Block-Rows [br_start, br_start + br_count))
// ---------------------------------------------------------------------------

static bm_status encode_gpu_slice_locked(bm_gpu_sparse *plan,
                                         id<MTLCommandBuffer> cb, double alpha,
                                         double beta, id<MTLBuffer> b_buf,
                                         size_t b_off, id<MTLBuffer> c_buf,
                                         size_t c_off, uint32_t br_start,
                                         uint32_t br_count)
{
    if (br_count == 0u) {
        return BM_OK;
    }
    const bm_sparse_desc *d = &plan->desc;
    const sparse_gpu_cache *kc = plan->cache;
    int is_f16 = (d->dtype == BM_SPARSE_F16);
    uint32_t br_end = br_start + br_count;
    uint32_t slice_nnz = plan->row_ptr[br_end] - plan->row_ptr[br_start];
    uint32_t row_start = br_start * d->block_size;
    uint32_t row_count = br_count * d->block_size;

    // Empty slice or alpha == 0: scale/zero C without reading A or B.
    if (alpha == 0.0 || slice_nnz == 0u) {
        if (beta == 1.0) {
            return BM_OK;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        gpu_scale_params sp = {row_start, row_count, d->n, (float)beta};
        [enc setComputePipelineState:is_f16 ? kc->scale_f16 : kc->scale_f32];
        [enc setBuffer:c_buf offset:c_off atIndex:0];
        [enc setBytes:&sp length:sizeof sp atIndex:1];
        size_t tot = (size_t)row_count * d->n;
        [enc dispatchThreads:MTLSizeMake(tot, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return BM_OK;
    }

    // --- CSR SpMV (n == 1) ---
    if (d->format == BM_SPARSE_CSR && d->n == 1u) {
        uint32_t s_lo = lb_u32(plan->short_rows, plan->short_count, row_start);
        uint32_t s_hi = lb_u32(plan->short_rows, plan->short_count, row_start + row_count);
        uint32_t m_lo = lb_u32(plan->med_rows, plan->med_count, row_start);
        uint32_t m_hi = lb_u32(plan->med_rows, plan->med_count, row_start + row_count);
        uint32_t l_lo = lb_lrow(plan->long_rows, plan->long_count, row_start);
        uint32_t l_hi = lb_lrow(plan->long_rows, plan->long_count, row_start + row_count);
        uint32_t sc = s_hi - s_lo;
        uint32_t mc = m_hi - m_lo;
        uint32_t lc = l_hi - l_lo;

        // Fast path: 100% of rows in slice are medium -> single direct dispatch
        // with zero row-table indirection, choosing sub-simdgroup width by
        // average row degree (8 for <=20, 16 for <=96, 32 for >96).
        if (sc == 0u && lc == 0u && mc == row_count) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            gpu_spmv_params p = {row_count, row_start, (float)alpha, (float)beta};
            uint32_t avg_d = slice_nnz / (row_count > 0u ? row_count : 1u);
            id<MTLComputePipelineState> pso;
            uint32_t rows_per_tg;
            if (avg_d <= 20u) {
                pso = is_f16 ? kc->spmv_sub8_direct_f16
                             : kc->spmv_sub8_direct_f32;
                rows_per_tg = 32u;
            } else if (avg_d <= 96u) {
                pso = is_f16 ? kc->spmv_sub16_direct_f16
                             : kc->spmv_sub16_direct_f32;
                rows_per_tg = 16u;
            } else {
                pso = is_f16 ? kc->spmv_vec_direct_f16
                             : kc->spmv_vec_direct_f32;
                rows_per_tg = 8u;
            }
            [enc setComputePipelineState:pso];
            [enc setBuffer:plan->rp_buf offset:0 atIndex:0];
            [enc setBuffer:plan->ci_buf offset:0 atIndex:1];
            [enc setBuffer:plan->val_buf offset:0 atIndex:2];
            [enc setBuffer:b_buf offset:b_off atIndex:3];
            [enc setBuffer:c_buf offset:c_off atIndex:4];
            [enc setBytes:&p length:sizeof p atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (row_count + rows_per_tg - 1u) /
                                              rows_per_tg,
                                          1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            return BM_OK;
        }

        // Mixed buckets (e.g. power-law skewed matrices): overlap short, medium,
        // and long-chunk dispatches concurrently inside one compute encoder,
        // then barrier before deterministic long-row reduction.
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        if (sc > 0u) {
            gpu_spmv_params p = {sc, s_lo, (float)alpha, (float)beta};
            [enc setComputePipelineState:is_f16 ? kc->spmv_short_f16
                                                : kc->spmv_short_f32];
            [enc setBuffer:plan->rp_buf offset:0 atIndex:0];
            [enc setBuffer:plan->ci_buf offset:0 atIndex:1];
            [enc setBuffer:plan->val_buf offset:0 atIndex:2];
            [enc setBuffer:b_buf offset:b_off atIndex:3];
            [enc setBuffer:c_buf offset:c_off atIndex:4];
            [enc setBuffer:plan->short_buf offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof p atIndex:6];
            [enc dispatchThreads:MTLSizeMake(sc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (mc > 0u) {
            gpu_spmv_params p = {mc, m_lo, (float)alpha, (float)beta};
            int use_s16 = (plan->med_avg_deg <= 96u);
            uint32_t rptg = use_s16 ? 16u : 8u;
            [enc setComputePipelineState:use_s16
                                             ? (is_f16 ? kc->spmv_sub16_med_f16
                                                       : kc->spmv_sub16_med_f32)
                                             : (is_f16 ? kc->spmv_med_f16
                                                       : kc->spmv_med_f32)];
            [enc setBuffer:plan->rp_buf offset:0 atIndex:0];
            [enc setBuffer:plan->ci_buf offset:0 atIndex:1];
            [enc setBuffer:plan->val_buf offset:0 atIndex:2];
            [enc setBuffer:b_buf offset:b_off atIndex:3];
            [enc setBuffer:c_buf offset:c_off atIndex:4];
            [enc setBuffer:plan->med_buf offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof p atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((mc + rptg - 1u) / rptg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (lc > 0u) {
            uint32_t c_lo = plan->long_rows[l_lo].c_start;
            uint32_t c_hi = plan->long_rows[l_hi - 1u].c_start +
                            plan->long_rows[l_hi - 1u].c_count;
            uint32_t cc = c_hi - c_lo;
            gpu_spmv_params pc = {cc, c_lo, (float)alpha, (float)beta};
            [enc setComputePipelineState:is_f16 ? kc->spmv_long_chunk_f16
                                                : kc->spmv_long_chunk_f32];
            [enc setBuffer:plan->ci_buf offset:0 atIndex:0];
            [enc setBuffer:plan->val_buf offset:0 atIndex:1];
            [enc setBuffer:b_buf offset:b_off atIndex:2];
            [enc setBuffer:plan->chunk_buf offset:0 atIndex:3];
            [enc setBuffer:plan->partials_buf offset:0 atIndex:4];
            [enc setBytes:&pc length:sizeof pc atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            gpu_spmv_params pr = {lc, l_lo, (float)alpha, (float)beta};
            [enc setComputePipelineState:is_f16 ? kc->spmv_long_reduce_f16
                                                : kc->spmv_long_reduce_f32];
            [enc setBuffer:plan->partials_buf offset:0 atIndex:0];
            [enc setBuffer:plan->lrow_buf offset:0 atIndex:1];
            [enc setBuffer:c_buf offset:c_off atIndex:2];
            [enc setBytes:&pr length:sizeof pr atIndex:3];
            [enc dispatchThreads:MTLSizeMake(lc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [enc endEncoding];
        return BM_OK;
    }

    // --- CSR SpMM (n > 1) ---
    if (d->format == BM_SPARSE_CSR) {
        int al16 = (((b_off | c_off) & 15u) == 0u);
        uint32_t bn = 32u;
        uint32_t sgs_per_tg = 8u;
        id<MTLComputePipelineState> pso = nil;
        if (!is_f16) {
            if (al16 && (d->n % 256u) == 0u) {
                bn = 256u;
                sgs_per_tg = 4u;
                pso = kc->spmm_bn256_f32;
            } else if (al16 && (d->n % 128u) == 0u) {
                bn = 128u;
                sgs_per_tg = 4u;
                pso = kc->spmm_bn128_f32;
            } else if (al16 && (d->n % 64u) == 0u) {
                bn = 64u;
                sgs_per_tg = 4u;
                pso = kc->spmm_bn64_f32;
            } else {
                bn = 32u;
                sgs_per_tg = 8u;
                pso = kc->spmm_bn32_f32;
            }
        } else {
            if (al16 && (d->n % 256u) == 0u) {
                bn = 256u;
                sgs_per_tg = 4u;
                pso = kc->spmm_bn256_f16;
            } else if (al16 && (d->n % 128u) == 0u) {
                bn = 128u;
                sgs_per_tg = 4u;
                pso = kc->spmm_bn128_f16;
            } else {
                bn = 32u;
                sgs_per_tg = 8u;
                pso = kc->spmm_bn32_f16;
            }
        }

        uint32_t l_lo = 0u, l_hi = 0u;
        if (plan->spmm_use_long_split && plan->long_count > 0u) {
            l_lo = lb_lrow(plan->long_rows, plan->long_count, row_start);
            l_hi = lb_lrow(plan->long_rows, plan->long_count,
                           row_start + row_count);
        }
        uint32_t lc = l_hi - l_lo;

        id<MTLComputeCommandEncoder> enc =
            lc > 0u ? [cb computeCommandEncoderWithDispatchType:
                              MTLDispatchTypeConcurrent]
                    : [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        uint32_t tiles_n = (d->n + bn - 1u) / bn;

        if (lc == 0u) {
            // Direct dispatch over [row_start, row_start + row_count).
            gpu_spmm_params p = {row_count, row_start, d->n, 0u, (float)alpha,
                                 (float)beta};
            [enc setComputePipelineState:pso];
            [enc setBuffer:plan->rp_buf offset:0 atIndex:0];
            [enc setBuffer:plan->ci_buf offset:0 atIndex:1];
            [enc setBuffer:plan->val_buf offset:0 atIndex:2];
            [enc setBuffer:b_buf offset:b_off atIndex:3];
            [enc setBuffer:c_buf offset:c_off atIndex:4];
            [enc setBuffer:plan->rp_buf offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof p atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          tiles_n,
                                          (row_count + sgs_per_tg - 1u) /
                                              sgs_per_tg,
                                          1)
                threadsPerThreadgroup:MTLSizeMake(sgs_per_tg * 32u, 1, 1)];
        } else {
            // Non-long rows stored in med_rows[]; long hub rows split in chunks.
            uint32_t m_lo = lb_u32(plan->med_rows, plan->med_count, row_start);
            uint32_t m_hi = lb_u32(plan->med_rows, plan->med_count,
                                   row_start + row_count);
            uint32_t mc = m_hi - m_lo;
            if (mc > 0u) {
                gpu_spmm_params p = {mc, m_lo, d->n, 1u, (float)alpha,
                                     (float)beta};
                [enc setComputePipelineState:pso];
                [enc setBuffer:plan->rp_buf offset:0 atIndex:0];
                [enc setBuffer:plan->ci_buf offset:0 atIndex:1];
                [enc setBuffer:plan->val_buf offset:0 atIndex:2];
                [enc setBuffer:b_buf offset:b_off atIndex:3];
                [enc setBuffer:c_buf offset:c_off atIndex:4];
                [enc setBuffer:plan->med_buf offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof p atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(
                                              tiles_n,
                                              (mc + sgs_per_tg - 1u) /
                                                  sgs_per_tg,
                                              1)
                    threadsPerThreadgroup:MTLSizeMake(sgs_per_tg * 32u, 1, 1)];
            }
            uint32_t c_lo = plan->long_rows[l_lo].c_start;
            uint32_t c_hi = plan->long_rows[l_hi - 1u].c_start +
                            plan->long_rows[l_hi - 1u].c_count;
            uint32_t cc = c_hi - c_lo;
            uint32_t c_tiles_n = (d->n + 31u) / 32u;
            gpu_spmm_params pc = {cc, c_lo, d->n, 0u, (float)alpha,
                                  (float)beta};
            [enc setComputePipelineState:is_f16 ? kc->spmm_long_chunk_f16
                                                : kc->spmm_long_chunk_f32];
            [enc setBuffer:plan->ci_buf offset:0 atIndex:0];
            [enc setBuffer:plan->val_buf offset:0 atIndex:1];
            [enc setBuffer:b_buf offset:b_off atIndex:2];
            [enc setBuffer:plan->chunk_buf offset:0 atIndex:3];
            [enc setBuffer:plan->partials_buf offset:0 atIndex:4];
            [enc setBytes:&pc length:sizeof pc atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(c_tiles_n, cc, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            gpu_spmm_params pr = {lc, l_lo, d->n, 0u, (float)alpha,
                                  (float)beta};
            [enc setComputePipelineState:is_f16 ? kc->spmm_long_reduce_f16
                                                : kc->spmm_long_reduce_f32];
            [enc setBuffer:plan->partials_buf offset:0 atIndex:0];
            [enc setBuffer:plan->lrow_buf offset:0 atIndex:1];
            [enc setBuffer:c_buf offset:c_off atIndex:2];
            [enc setBytes:&pr length:sizeof pr atIndex:3];
            [enc dispatchThreads:MTLSizeMake(d->n, lc, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        [enc endEncoding];
        return BM_OK;
    }

    // --- BSR SpMM (bs in {8, 16, 32}; explicit named scalar simdgroup_matrix) ---
    uint32_t bn = (d->n >= 64u) ? 64u : 32u;
    int aligned = (((b_off | c_off) & 15u) == 0u) && ((d->n % bn) == 0u);
    const bsr_pso_set *set = NULL;
    uint32_t tg_threads = 128u;
    if (d->block_size == 32u) {
        set = (bn == 64u) ? &kc->bsr32_bn64 : &kc->bsr32_bn32;
        tg_threads = 128u;
    } else if (d->block_size == 16u) {
        set = (bn == 64u) ? &kc->bsr16_bn64 : &kc->bsr16_bn32;
        tg_threads = (bn == 64u) ? 64u : 32u;
    } else {
        set = (bn == 64u) ? &kc->bsr8_bn64 : &kc->bsr8_bn32;
        tg_threads = (bn == 64u) ? 64u : 32u;
    }
    id<MTLComputePipelineState> pso =
        is_f16 ? (aligned ? set->f16_al : set->f16_gen)
               : (aligned ? set->f32_al : set->f32_gen);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    uint32_t tiles_n = (d->n + bn - 1u) / bn;
    gpu_bsr_params bp = {br_start, br_count, d->n, tiles_n, (float)alpha,
                         (float)beta};
    [enc setComputePipelineState:pso];
    [enc setBuffer:plan->rp_buf offset:0 atIndex:0];
    [enc setBuffer:plan->ci_buf offset:0 atIndex:1];
    [enc setBuffer:plan->val_buf offset:0 atIndex:2];
    [enc setBuffer:b_buf offset:b_off atIndex:3];
    [enc setBuffer:c_buf offset:c_off atIndex:4];
    [enc setBytes:&bp length:sizeof bp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((size_t)br_count * tiles_n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Preparation (locked)
// ---------------------------------------------------------------------------

static bm_status prepare_locked(bm_gpu_sparse *plan, bm_sparse_mode mode,
                                char *msg, size_t msg_sz)
{
    const bm_sparse_desc *d = &plan->desc;
    if (d->dtype == BM_SPARSE_F64 &&
        (mode == BM_SPARSE_GPU || mode == BM_SPARSE_HETERO)) {
        set_msg(msg, msg_sz, "FP64 sparse execution is not supported on Metal GPU");
        return BM_ERR_UNSUPPORTED;
    }

    int need_gpu = (d->dtype != BM_SPARSE_F64) && (mode != BM_SPARSE_CPU);
    int need_cpu = (mode == BM_SPARSE_CPU || mode == BM_SPARSE_HETERO ||
                    mode == BM_SPARSE_AUTO);

    if (need_gpu && !plan->gpu_prepared) {
        plan->cache = get_device_cache(plan->dev, msg, msg_sz);
        if (plan->cache == NULL) {
            return BM_ERR_METAL;
        }
        plan->gpu_prepared = 1;
    }
    if (need_cpu && plan->cpu_plan == NULL) {
        bm_status st = bm_cpu_sparse_create(d, plan->row_ptr, plan->col_idx,
                                            plan->values, 0u, &plan->cpu_plan);
        if (st != BM_OK) {
            set_msg(msg, msg_sz, "failed to create paired CPU sparse plan");
            return st;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public GPU & Whole-Machine API
// ---------------------------------------------------------------------------

bm_status bm_gpu_sparse_create(void *device, void *queue,
                               const bm_sparse_desc *desc,
                               const uint32_t *row_ptr,
                               const uint32_t *col_idx, const void *values,
                               bm_gpu_sparse **out, char *message,
                               size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "null output plan pointer");
        return BM_ERR_ARG;
    }
    bm_status st = bm_sparse_structure_check(desc, row_ptr, col_idx);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid sparse descriptor or structure");
        return st;
    }
    if (desc->nnz > 0u && values == NULL) {
        set_msg(message, message_size, "null values pointer for non-empty matrix");
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLDevice> dev = device != NULL ? (__bridge id<MTLDevice>)device
                                           : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> q = queue != NULL
                                    ? (__bridge id<MTLCommandQueue>)queue
                                    : [dev newCommandQueue];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (q == nil || ev == nil) {
            set_msg(message, message_size,
                    "Metal refused command queue or shared event");
            return BM_ERR_METAL;
        }

        bm_gpu_sparse *plan = calloc(1u, sizeof *plan);
        if (plan == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        plan->desc = *desc;
        plan->row_blocks = desc->m / desc->block_size;
        plan->col_blocks = desc->k / desc->block_size;
        plan->elem_bytes = dtype_bytes(desc->dtype);
        plan->b_bytes = (size_t)desc->k * desc->n * plan->elem_bytes;
        plan->c_bytes = (size_t)desc->m * desc->n * plan->elem_bytes;
        plan->total_flops = 2.0 * (double)desc->nnz * (double)desc->block_size *
                            (double)desc->block_size * (double)desc->n;
        plan->dev = dev;
        plan->queue = q;
        plan->event = ev;
        if (pthread_mutex_init(&plan->lock, NULL) != 0) {
            free(plan);
            return BM_ERR_MEMORY;
        }

        // Copy host structure & values so paired CPU plans and NNZ slicing work
        // independently of caller buffer lifetimes.
        size_t rp_bytes = ((size_t)plan->row_blocks + 1u) * 4u;
        size_t val_bytes = bm_sparse_values_bytes(desc);
        plan->row_ptr = malloc(rp_bytes);
        if (plan->row_ptr == NULL) {
            bm_gpu_sparse_free(plan);
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        memcpy(plan->row_ptr, row_ptr, rp_bytes);
        for (uint32_t r = 0; r < plan->row_blocks; r++) {
            uint32_t deg = plan->row_ptr[r + 1u] - plan->row_ptr[r];
            if (deg > plan->max_row_nnz) {
                plan->max_row_nnz = deg;
            }
        }
        if (desc->nnz > 0u) {
            plan->col_idx = malloc((size_t)desc->nnz * 4u);
            plan->values = malloc(val_bytes);
            if (plan->col_idx == NULL || plan->values == NULL) {
                bm_gpu_sparse_free(plan);
                set_msg(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(plan->col_idx, col_idx, (size_t)desc->nnz * 4u);
            memcpy(plan->values, values, val_bytes);
        }

        // Upload immutable sparse A and sorted CSR bucket indices into GPU
        // private storage via a single blit command buffer to eliminate
        // CPU-GPU coherency snoop overhead during SpMV/SpMM.
        if (desc->dtype != BM_SPARSE_F64) {
            size_t ci_len = desc->nnz > 0u ? (size_t)desc->nnz * 4u : 16u;
            size_t vl_len = val_bytes > 0u ? val_bytes : 16u;
            id<MTLBuffer> st_rp =
                [dev newBufferWithBytes:plan->row_ptr
                                 length:rp_bytes
                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> st_ci = desc->nnz > 0u
                                      ? [dev newBufferWithBytes:plan->col_idx
                                                         length:ci_len
                                                        options:MTLResourceStorageModeShared]
                                      : nil;
            id<MTLBuffer> st_vl = desc->nnz > 0u
                                      ? [dev newBufferWithBytes:plan->values
                                                         length:vl_len
                                                        options:MTLResourceStorageModeShared]
                                      : nil;
            plan->rp_buf =
                [dev newBufferWithLength:rp_bytes
                                 options:MTLResourceStorageModePrivate];
            plan->ci_buf =
                [dev newBufferWithLength:ci_len
                                 options:MTLResourceStorageModePrivate];
            plan->val_buf =
                [dev newBufferWithLength:vl_len
                                 options:MTLResourceStorageModePrivate];
            if (st_rp == nil || (desc->nnz > 0u && (st_ci == nil || st_vl == nil)) ||
                plan->rp_buf == nil || plan->ci_buf == nil ||
                plan->val_buf == nil) {
                bm_gpu_sparse_free(plan);
                set_msg(message, message_size,
                        "Metal refused sparse matrix buffer allocation");
                return BM_ERR_METAL;
            }

            id<MTLBuffer> st_short = nil, st_med = nil, st_lrow = nil,
                          st_chunk = nil;
            if (desc->format == BM_SPARSE_CSR && desc->nnz > 0u) {
                uint32_t m = desc->m;
                if (desc->n == 1u) {
                    // 3-bucket CSR-Adaptive (short / medium / long-split).
                    plan->short_rows = malloc((size_t)m * 4u);
                    plan->med_rows = malloc((size_t)m * 4u);
                    plan->long_rows = malloc((size_t)m * sizeof(gpu_long_row_desc));
                    size_t max_ch = (size_t)(desc->nnz / SPARSE_CSR_CHUNK_NNZ) +
                                    (size_t)m + 1u;
                    plan->long_chunks = malloc(max_ch * sizeof(gpu_chunk_desc));
                    if (!plan->short_rows || !plan->med_rows ||
                        !plan->long_rows || !plan->long_chunks) {
                        bm_gpu_sparse_free(plan);
                        set_msg(message, message_size, "out of memory");
                        return BM_ERR_MEMORY;
                    }
                    uint64_t med_nnz_sum = 0ull;
                    for (uint32_t r = 0u; r < m; r++) {
                        uint32_t s = plan->row_ptr[r];
                        uint32_t e = plan->row_ptr[r + 1u];
                        uint32_t deg = e - s;
                        if (deg <= SPARSE_CSR_SHORT_MAX) {
                            plan->short_rows[plan->short_count++] = r;
                        } else if (deg < SPARSE_CSR_LONG_MIN) {
                            plan->med_rows[plan->med_count++] = r;
                            med_nnz_sum += deg;
                        } else {
                            uint32_t cs = plan->chunk_count;
                            for (uint32_t j = s; j < e;
                                 j += SPARSE_CSR_CHUNK_NNZ) {
                                uint32_t je =
                                    (j + SPARSE_CSR_CHUNK_NNZ < e)
                                        ? (j + SPARSE_CSR_CHUNK_NNZ)
                                        : e;
                                plan->long_chunks[plan->chunk_count++] =
                                    (gpu_chunk_desc){j, je};
                            }
                            plan->long_rows[plan->long_count++] =
                                (gpu_long_row_desc){r, cs,
                                                    plan->chunk_count - cs};
                        }
                    }
                    plan->med_avg_deg =
                        plan->med_count > 0u
                            ? (uint32_t)(med_nnz_sum / plan->med_count)
                            : 32u;
                    if (plan->short_count > 0u) {
                        size_t len = (size_t)plan->short_count * 4u;
                        st_short = [dev
                            newBufferWithBytes:plan->short_rows
                                        length:len
                                       options:MTLResourceStorageModeShared];
                        plan->short_buf = [dev
                            newBufferWithLength:len
                                        options:MTLResourceStorageModePrivate];
                        if (st_short == nil || plan->short_buf == nil) {
                            bm_gpu_sparse_free(plan);
                            set_msg(message, message_size,
                                    "Metal refused CSR short-row buffer");
                            return BM_ERR_METAL;
                        }
                    }
                    if (plan->med_count > 0u) {
                        size_t len = (size_t)plan->med_count * 4u;
                        st_med = [dev
                            newBufferWithBytes:plan->med_rows
                                        length:len
                                       options:MTLResourceStorageModeShared];
                        plan->med_buf = [dev
                            newBufferWithLength:len
                                        options:MTLResourceStorageModePrivate];
                        if (st_med == nil || plan->med_buf == nil) {
                            bm_gpu_sparse_free(plan);
                            set_msg(message, message_size,
                                    "Metal refused CSR medium-row buffer");
                            return BM_ERR_METAL;
                        }
                    }
                    if (plan->long_count > 0u) {
                        size_t llen = (size_t)plan->long_count *
                                      sizeof(gpu_long_row_desc);
                        size_t clen = (size_t)plan->chunk_count *
                                      sizeof(gpu_chunk_desc);
                        st_lrow = [dev
                            newBufferWithBytes:plan->long_rows
                                        length:llen
                                       options:MTLResourceStorageModeShared];
                        st_chunk = [dev
                            newBufferWithBytes:plan->long_chunks
                                        length:clen
                                       options:MTLResourceStorageModeShared];
                        plan->lrow_buf = [dev
                            newBufferWithLength:llen
                                        options:MTLResourceStorageModePrivate];
                        plan->chunk_buf = [dev
                            newBufferWithLength:clen
                                        options:MTLResourceStorageModePrivate];
                        plan->partials_buf = [dev
                            newBufferWithLength:(size_t)plan->chunk_count * 4u
                                        options:MTLResourceStorageModePrivate];
                        if (st_lrow == nil || st_chunk == nil ||
                            plan->lrow_buf == nil || plan->chunk_buf == nil ||
                            plan->partials_buf == nil) {
                            bm_gpu_sparse_free(plan);
                            set_msg(message, message_size,
                                    "Metal refused CSR long-row buffers");
                            return BM_ERR_METAL;
                        }
                    }
                } else {
                    // CSR SpMM: split hub rows (> 2048 nnz) when partials fit.
                    uint32_t lcnt = 0u;
                    uint64_t ccnt = 0ull;
                    for (uint32_t r = 0u; r < m; r++) {
                        uint32_t deg = plan->row_ptr[r + 1u] - plan->row_ptr[r];
                        if (deg >= SPARSE_SPMM_LONG_MIN) {
                            lcnt++;
                            ccnt += ((uint64_t)deg + SPARSE_CSR_CHUNK_NNZ - 1u) /
                                    SPARSE_CSR_CHUNK_NNZ;
                        }
                    }
                    if (lcnt > 0u &&
                        ccnt * (uint64_t)desc->n * 4ull <=
                            SPARSE_SPMM_PARTIALS_CAP) {
                        plan->med_rows = malloc((size_t)m * 4u);
                        plan->long_rows =
                            malloc((size_t)lcnt * sizeof(gpu_long_row_desc));
                        plan->long_chunks =
                            malloc((size_t)ccnt * sizeof(gpu_chunk_desc));
                        if (!plan->med_rows || !plan->long_rows ||
                            !plan->long_chunks) {
                            bm_gpu_sparse_free(plan);
                            set_msg(message, message_size, "out of memory");
                            return BM_ERR_MEMORY;
                        }
                        for (uint32_t r = 0u; r < m; r++) {
                            uint32_t s = plan->row_ptr[r];
                            uint32_t e = plan->row_ptr[r + 1u];
                            if (e - s < SPARSE_SPMM_LONG_MIN) {
                                plan->med_rows[plan->med_count++] = r;
                            } else {
                                uint32_t cs = plan->chunk_count;
                                for (uint32_t j = s; j < e;
                                     j += SPARSE_CSR_CHUNK_NNZ) {
                                    uint32_t je =
                                        (j + SPARSE_CSR_CHUNK_NNZ < e)
                                            ? (j + SPARSE_CSR_CHUNK_NNZ)
                                            : e;
                                    plan->long_chunks[plan->chunk_count++] =
                                        (gpu_chunk_desc){j, je};
                                }
                                plan->long_rows[plan->long_count++] =
                                    (gpu_long_row_desc){r, cs,
                                                        plan->chunk_count - cs};
                            }
                        }
                        if (plan->med_count > 0u) {
                            size_t len = (size_t)plan->med_count * 4u;
                            st_med = [dev
                                newBufferWithBytes:plan->med_rows
                                            length:len
                                           options:MTLResourceStorageModeShared];
                            plan->med_buf = [dev
                                newBufferWithLength:len
                                            options:MTLResourceStorageModePrivate];
                        }
                        size_t llen = (size_t)plan->long_count *
                                      sizeof(gpu_long_row_desc);
                        size_t clen = (size_t)plan->chunk_count *
                                      sizeof(gpu_chunk_desc);
                        st_lrow = [dev
                            newBufferWithBytes:plan->long_rows
                                        length:llen
                                       options:MTLResourceStorageModeShared];
                        st_chunk = [dev
                            newBufferWithBytes:plan->long_chunks
                                        length:clen
                                       options:MTLResourceStorageModeShared];
                        plan->lrow_buf = [dev
                            newBufferWithLength:llen
                                        options:MTLResourceStorageModePrivate];
                        plan->chunk_buf = [dev
                            newBufferWithLength:clen
                                        options:MTLResourceStorageModePrivate];
                        plan->partials_buf = [dev
                            newBufferWithLength:(size_t)plan->chunk_count *
                                                desc->n * 4u
                                        options:MTLResourceStorageModePrivate];
                        if ((plan->med_count > 0u &&
                             (st_med == nil || plan->med_buf == nil)) ||
                            st_lrow == nil || st_chunk == nil ||
                            plan->lrow_buf == nil || plan->chunk_buf == nil ||
                            plan->partials_buf == nil) {
                            bm_gpu_sparse_free(plan);
                            set_msg(message, message_size,
                                    "Metal refused SpMM long-row buffers");
                            return BM_ERR_METAL;
                        }
                        plan->spmm_use_long_split = 1;
                    }
                }
            }

            id<MTLCommandBuffer> bcb = [q commandBuffer];
            id<MTLBlitCommandEncoder> blit =
                bcb != nil ? [bcb blitCommandEncoder] : nil;
            if (blit == nil) {
                bm_gpu_sparse_free(plan);
                set_msg(message, message_size,
                        "Metal refused blit encoder for sparse upload");
                return BM_ERR_METAL;
            }
            [blit copyFromBuffer:st_rp
                    sourceOffset:0
                        toBuffer:plan->rp_buf
               destinationOffset:0
                            size:rp_bytes];
            if (desc->nnz > 0u) {
                [blit copyFromBuffer:st_ci
                        sourceOffset:0
                            toBuffer:plan->ci_buf
                   destinationOffset:0
                                size:ci_len];
                [blit copyFromBuffer:st_vl
                        sourceOffset:0
                            toBuffer:plan->val_buf
                   destinationOffset:0
                                size:vl_len];
            }
            if (st_short != nil) {
                [blit copyFromBuffer:st_short
                        sourceOffset:0
                            toBuffer:plan->short_buf
                   destinationOffset:0
                                size:st_short.length];
            }
            if (st_med != nil) {
                [blit copyFromBuffer:st_med
                        sourceOffset:0
                            toBuffer:plan->med_buf
                   destinationOffset:0
                                size:st_med.length];
            }
            if (st_lrow != nil) {
                [blit copyFromBuffer:st_lrow
                        sourceOffset:0
                            toBuffer:plan->lrow_buf
                   destinationOffset:0
                                size:st_lrow.length];
            }
            if (st_chunk != nil) {
                [blit copyFromBuffer:st_chunk
                        sourceOffset:0
                            toBuffer:plan->chunk_buf
                   destinationOffset:0
                                size:st_chunk.length];
            }
            [blit endEncoding];
            [bcb commit];
            [bcb waitUntilCompleted];
            if (bcb.status != MTLCommandBufferStatusCompleted) {
                bm_gpu_sparse_free(plan);
                set_msg(message, message_size,
                        "Metal blit upload of sparse matrix failed");
                return BM_ERR_GPU;
            }
        }

        plan->hetero_split_br = hetero_seed_split_br(plan);
        *out = plan;
        return BM_OK;
    }
}

void bm_gpu_sparse_free(bm_gpu_sparse *plan)
{
    if (plan == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&plan->lock);
        bm_cpu_sparse_free(plan->cpu_plan);
        free(plan->row_ptr);
        free(plan->col_idx);
        free(plan->values);
        free(plan->short_rows);
        free(plan->med_rows);
        free(plan->long_rows);
        free(plan->long_chunks);
        plan->dev = nil;
        plan->queue = nil;
        plan->event = nil;
        plan->rp_buf = nil;
        plan->ci_buf = nil;
        plan->val_buf = nil;
        plan->short_buf = nil;
        plan->med_buf = nil;
        plan->lrow_buf = nil;
        plan->chunk_buf = nil;
        plan->partials_buf = nil;
        free(plan);
    }
}

bm_status bm_gpu_sparse_prepare(bm_gpu_sparse *plan, bm_sparse_mode mode,
                                char *message, size_t message_size)
{
    if (plan == NULL || mode < BM_SPARSE_AUTO || mode > BM_SPARSE_HETERO) {
        set_msg(message, message_size, "invalid sparse plan or mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        pthread_mutex_lock(&plan->lock);
        bm_status st = prepare_locked(plan, mode, message, message_size);
        pthread_mutex_unlock(&plan->lock);
        return st;
    }
}

bm_status bm_gpu_sparse_encode(bm_gpu_sparse *plan, void *command_buffer,
                               double alpha, double beta, void *b_buf,
                               size_t b_off, void *c_buf, size_t c_off)
{
    if (plan == NULL || command_buffer == NULL || b_buf == NULL ||
        c_buf == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(alpha) || !isfinite(beta)) {
        return BM_ERR_ARG;
    }
    if (plan->desc.dtype == BM_SPARSE_F64) {
        return BM_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        id<MTLBuffer> bc = (__bridge id<MTLBuffer>)c_buf;

        if (!check_buf_range(bb, b_off, plan->b_bytes, 4u) ||
            !check_buf_range(bc, c_off, plan->c_bytes, 4u)) {
            return BM_ERR_ARG;
        }
        // Reject overlapping slices within the same buffer.
        if (bb == bc && b_off < c_off + plan->c_bytes &&
            c_off < b_off + plan->b_bytes) {
            return BM_ERR_ARG;
        }

        pthread_mutex_lock(&plan->lock);
        if (!plan->gpu_prepared) {
            bm_status ps =
                prepare_locked(plan, BM_SPARSE_GPU, NULL, 0u);
            if (ps != BM_OK) {
                pthread_mutex_unlock(&plan->lock);
                return ps;
            }
        }
        bm_status st = encode_gpu_slice_locked(
            plan, cb, alpha, beta, bb, b_off, bc, c_off, 0u, plan->row_blocks);
        pthread_mutex_unlock(&plan->lock);
        return st;
    }
}

// Whether AUTO keeps a CSR product on the CPU engine. The cut comes from
// measured crossings on a 10-core M4 Pro over 1024..4194304 rows, 1..64
// non-zeros per row and n = 1, 2, 4, 8, 16, 24, 32, 64, 128:
//  - n == 1 keeps the CPU engine on every shape and size measured, by 1.3x
//    (block diagonal, 1M rows) up to 38x (uniform 8-wide, 16k rows), median
//    3.6x. The cut this replaces compared 2*nnz*n against 2e7, so for SpMV it
//    only ever fired below 32768 non-zeros and no real SpMV reached the CPU.
//  - n >= 2: the GPU takes over once the column stream nnz*n reaches 5e7.
//    Below it the CPU's row-blocked SpMM keeps the row (uniform 262144 rows at
//    n=16, nnz*n = 3.4e7: 1.20 ms against 1.14 ms; at n=32, 6.7e7, the GPU wins
//    3.03 ms against 1.70 ms, so the cut sits under that).
//  - the CPU engine does not split a row across cores, so one row holding an
//    eighth of the non-zeros streams B on a single core while the GPU's
//    long-row split does not: at 262144 rows with one 262147-wide row the CPU
//    keeps the row at n=24 (1.93 ms against 2.13 ms) and loses it at n=64
//    (3.58 ms against 1.52 ms), and at 1M rows with a dense first row it loses
//    it from n=16 (5.45 ms against 3.31 ms).
static int auto_keeps_cpu(const bm_gpu_sparse *plan)
{
    const bm_sparse_desc *d = &plan->desc;
    if (d->n < 2u) {
        return 1;
    }
    if ((double)d->nnz * (double)d->n >= 5.0e7) {
        return 0;
    }
    if ((double)plan->max_row_nnz * (double)d->n >= 1.2e7) {
        return 0;
    }
    return 1;
}

bm_status bm_gpu_sparse_run(bm_gpu_sparse *plan, double alpha, double beta,
                            void *b_buf, void *c_buf, bm_sparse_mode mode,
                            double *gpu_ns_out)
{
    if (plan == NULL || b_buf == NULL || c_buf == NULL || b_buf == c_buf ||
        mode < BM_SPARSE_AUTO || mode > BM_SPARSE_HETERO) {
        return BM_ERR_ARG;
    }
    if (!isfinite(alpha) || !isfinite(beta)) {
        return BM_ERR_ARG;
    }
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (plan->desc.dtype == BM_SPARSE_F64 &&
        (mode == BM_SPARSE_GPU || mode == BM_SPARSE_HETERO)) {
        return BM_ERR_UNSUPPORTED;
    }

    @autoreleasepool {
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        id<MTLBuffer> bc = (__bridge id<MTLBuffer>)c_buf;

        if (!check_buf_range(bb, 0u, plan->b_bytes, plan->elem_bytes) ||
            !check_buf_range(bc, 0u, plan->c_bytes, plan->elem_bytes)) {
            return BM_ERR_ARG;
        }

        int any_private = is_buf_private(bb) || is_buf_private(bc);
        if ((mode == BM_SPARSE_CPU || mode == BM_SPARSE_HETERO) &&
            any_private) {
            return BM_ERR_ARG;
        }

        bm_sparse_mode eff_mode = mode;
        if (eff_mode == BM_SPARSE_AUTO) {
            // BSR keeps the size cut: its CPU path switches to SME2 from n = 32
            // and the GPU BSR kernel is 22x slower than the CPU on a wide block
            // row, so the CSR crossing does not carry over (measured, see the
            // CSR cut above).
            int keep_cpu = (plan->desc.format == BM_SPARSE_CSR)
                               ? auto_keeps_cpu(plan)
                               : (plan->total_flops < 2.0e7 &&
                                  plan->desc.nnz < 32768u);
            if (plan->desc.dtype == BM_SPARSE_F64) {
                if (any_private) {
                    return BM_ERR_ARG;
                }
                eff_mode = BM_SPARSE_CPU;
            } else if (any_private) {
                eff_mode = BM_SPARSE_GPU;
            } else if (plan->desc.format == BM_SPARSE_BSR &&
                       plan->total_flops >= 1.5e9 && plan->row_blocks >= 8u &&
                       plan->desc.n >= 32u) {
                eff_mode = BM_SPARSE_HETERO;
            } else if (keep_cpu) {
                eff_mode = BM_SPARSE_CPU;
            } else {
                eff_mode = BM_SPARSE_GPU;
            }
        }

        pthread_mutex_lock(&plan->lock);
        bm_status ps = prepare_locked(plan, eff_mode, NULL, 0u);
        if (ps != BM_OK) {
            pthread_mutex_unlock(&plan->lock);
            return ps;
        }

        // Pure CPU path.
        if (eff_mode == BM_SPARSE_CPU) {
            bm_status st = bm_cpu_sparse_run(plan->cpu_plan, alpha, beta,
                                             bb.contents, bc.contents);
            pthread_mutex_unlock(&plan->lock);
            return st;
        }

        // Pure GPU path (or single block-row / empty matrix on HETERO).
        if (eff_mode == BM_SPARSE_GPU || plan->row_blocks < 2u ||
            plan->desc.nnz == 0u || alpha == 0.0) {
            id<MTLCommandBuffer> cb =
                [plan->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                pthread_mutex_unlock(&plan->lock);
                return BM_ERR_METAL;
            }
            bm_status st = encode_gpu_slice_locked(plan, cb, alpha, beta, bb,
                                                   0u, bc, 0u, 0u,
                                                   plan->row_blocks);
            if (st != BM_OK) {
                pthread_mutex_unlock(&plan->lock);
                return st;
            }
            if (gpu_ns_out != NULL) {
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    pthread_mutex_unlock(&plan->lock);
                    return BM_ERR_GPU;
                }
                CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                *gpu_ns_out =
                    (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            } else {
                uint64_t sig = ++plan->signal;
                [cb encodeSignalEvent:plan->event value:sig];
                [cb commit];
                st = wait_event_spin(plan, sig);
            }
            pthread_mutex_unlock(&plan->lock);
            return st;
        }

        // Whole-Machine Hybrid path (BM_SPARSE_HETERO): exact NNZ-balanced
        // split across Metal GPU [0, gpu_br) and CPU SME2/NEON [gpu_br, mb).
        uint32_t gpu_br = plan->hetero_split_br;
        if (gpu_br >= plan->row_blocks) {
            gpu_br = plan->row_blocks - 1u;
        }
        uint32_t cpu_br = plan->row_blocks - gpu_br;
        uint32_t gpu_nnz = plan->row_ptr[gpu_br];
        uint32_t cpu_nnz = plan->desc.nnz - gpu_nnz;

        id<MTLCommandBuffer> cb =
            [plan->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pthread_mutex_unlock(&plan->lock);
            return BM_ERR_METAL;
        }
        bm_status st = encode_gpu_slice_locked(plan, cb, alpha, beta, bb, 0u,
                                               bc, 0u, 0u, gpu_br);
        if (st != BM_OK) {
            pthread_mutex_unlock(&plan->lock);
            return st;
        }

        int need_timestamps =
            (gpu_ns_out != NULL) ||
            (plan->hetero_calls >= 1u && plan->hetero_calls < 5u) ||
            (plan->hetero_calls >= 5u && (plan->hetero_calls & 63u) == 0u);
        uint64_t sig = 0ull;
        uint64_t t_commit = bm_cpu_now_ns();
        if (!need_timestamps) {
            sig = ++plan->signal;
            [cb encodeSignalEvent:plan->event value:sig];
        }
        [cb commit];

        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = BM_OK;
        if (cpu_br > 0u) {
            uint32_t bs = plan->desc.block_size;
            cpu_st = bm_cpu_sparse_run_rows(plan->cpu_plan, alpha, beta,
                                            bb.contents, bc.contents,
                                            gpu_br * bs, cpu_br * bs);
        }
        uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gpu_st = BM_OK;
        uint64_t t_wake = 0ull;
        if (need_timestamps) {
            [cb waitUntilCompleted];
            t_wake = bm_cpu_now_ns();
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(plan, sig);
            t_wake = bm_cpu_now_ns();
        }

        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            if (need_timestamps) {
                CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                if (ge > gs && gs > 0.0) {
                    uint64_t gs_ns = host_sec_ns(gs);
                    uint64_t ge_ns = host_sec_ns(ge);
                    uint64_t g_dur = ge_ns > gs_ns ? (ge_ns - gs_ns) : 0ull;
                    if (gpu_ns_out != NULL) {
                        *gpu_ns_out = (double)g_dur;
                    }
                    if (plan->hetero_calls >= 1u && gpu_nnz > 0u) {
                        if (g_dur > 0ull) {
                            update_rate(&plan->gpu_rate, (double)gpu_nnz, g_dur);
                        }
                        if (gs_ns > t_commit) {
                            update_latency(&plan->gpu_launch_ns,
                                           gs_ns - t_commit);
                        }
                        if (t_wake > ge_ns && t_wake > t_cpu1 + 5000ull) {
                            update_latency(&plan->gpu_wake_ns, t_wake - ge_ns);
                        }
                    }
                }
            } else if (plan->hetero_calls >= 1u && gpu_nnz > 0u &&
                       t_wake > t_cpu1 + 5000ull && t_wake > t_commit) {
                uint64_t wall_g = t_wake - t_commit;
                double oh = plan->gpu_launch_ns + plan->gpu_wake_ns;
                uint64_t est_k =
                    (double)wall_g > oh ? (wall_g - (uint64_t)oh) : wall_g;
                if (est_k > 0ull) {
                    update_rate(&plan->gpu_rate, (double)gpu_nnz, est_k);
                }
            }
            if (plan->hetero_calls >= 1u && cpu_nnz > 0u && t_cpu1 > t_cpu0) {
                update_rate(&plan->cpu_rate, (double)cpu_nnz, t_cpu1 - t_cpu0);
            }
            plan->hetero_calls++;
            if (plan->hetero_calls >= 2u) {
                hetero_rebalance(plan);
            }
        }

        pthread_mutex_unlock(&plan->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}
