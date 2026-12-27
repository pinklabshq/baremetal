// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/lapack.h>
#include <baremetal/timing.h>

// Hidden internal CPU SME2/NEON helpers from src/cpu_lapack.c.
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_lapack_gemm_f32_sub(size_t m, size_t n, size_t k, const float *a,
                           size_t lda, int ta, const float *b, size_t ldb,
                           int tb, float *c, size_t ldc);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_lapack_syrk_f32_range(bm_lapack_uplo uplo, size_t n, size_t k,
                             const float *a, size_t lda, float *c, size_t ldc,
                             size_t r_start, size_t r_end, size_t c_start,
                             size_t c_end);
extern __attribute__((visibility("hidden"))) void
bm_cpu_lapack_laswp_f32(float *a, size_t lda, size_t c0, size_t c1, size_t k1,
                        size_t k2, const int32_t *ipiv, int rev);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_lapack_panel_spotrf(bm_lapack_uplo uplo, size_t rem, size_t jb,
                           float *a_sub, size_t lda, size_t global_off,
                           int32_t *info);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_lapack_panel_sgetrf(size_t rows, size_t jb, float *a_sub, size_t lda,
                           size_t global_k, int32_t *ipiv, int32_t *info);

#define LAPACK_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define LAPACK_HETERO_TAIL_POTRF 512u
#define LAPACK_HETERO_TAIL_GETRF 640u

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

static int check_mat_buf(id<MTLBuffer> buf, size_t off, size_t rows,
                         size_t cols, size_t ld)
{
    if (cols > 0u && ld < cols) {
        return 0;
    }
    if (rows == 0u || cols == 0u) {
        return 1;
    }
    if (buf == nil || (off & 3u) != 0u) {
        return 0;
    }
    if (ld > SIZE_MAX / sizeof(float)) {
        return 0;
    }
    if (rows - 1u > (SIZE_MAX / sizeof(float) - cols) / (ld > 0u ? ld : 1u)) {
        return 0;
    }
    const size_t elems = (rows - 1u) * ld + cols;
    const size_t need = elems * sizeof(float);
    if (off > buf.length || need > buf.length - off) {
        return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Shared Parameter Structs (host + MSL)
// ---------------------------------------------------------------------------

typedef struct gpu_gemm_params {
    uint32_t m, n, k;
    uint32_t lda, ldb, ldc;
    uint32_t tiles_m, tiles_n;
    uint32_t row_base, col_base; // global row/col offset inside triangle (SYRK)
    uint32_t ta, tb;             // transpose flags
    uint32_t tri_mode;           // 0 = full GEMM, 1 = lower SYRK, 2 = upper SYRK
} gpu_gemm_params;

typedef struct gpu_trsm_params {
    uint32_t m, n;
    uint32_t lda, ldb;
    uint32_t uplo, trans, diag;
} gpu_trsm_params;

typedef struct gpu_scale_params {
    uint32_t m, n, ldb;
    float alpha;
} gpu_scale_params;

typedef struct gpu_potf2_params {
    uint32_t n, lda, uplo, global_off;
} gpu_potf2_params;

typedef struct gpu_piv_params {
    uint32_t m, lda, col, k_base, jb;
} gpu_piv_params;

typedef struct gpu_laswp_params {
    uint32_t lda, c0, c1, k1, k2, rev;
} gpu_laswp_params;

// ---------------------------------------------------------------------------
// Spill-Free Named-Scalar simdgroup_matrix FP32 Strided GEMM / SYRK Generator
//
// Emits explicit named scalar accumulators sum0_0..sum3_3 and double-buffered
// b0, b1 (NEVER indexed acc[][] arrays, which spill to stack on G16!).
// Computes C -= opA(A) * opB(B) with arbitrary lda, ldb, ldc, ta, tb, and
// optional lower/upper SYRK triangle masking (preserving opposite triangle).
// ---------------------------------------------------------------------------

static NSString *build_gemm_syrk_msl(uint32_t bm, uint32_t bn, uint32_t bk,
                                     uint32_t sgm, uint32_t sgn, uint32_t pad,
                                     uint32_t swiz, uint32_t ta, uint32_t tb,
                                     NSString *fn_name)
{
    const uint32_t rows = bm / sgm / 8u;
    const uint32_t cols = bn / sgn / 8u;
    NSMutableString *decl = [NSMutableString string];
    NSMutableString *mult = [NSMutableString string];
    NSMutableString *store = [NSMutableString string];

    for (uint32_t i = 0u; i < rows; i++) {
        for (uint32_t j = 0u; j < cols; j++) {
            [decl appendFormat:
                @"  simdgroup_matrix<float, 8, 8> sum%u_%u = "
                @"simdgroup_matrix<float, 8, 8>(0.0f);\n",
                i, j];
            [store appendFormat:
                @"      simdgroup_store(sum%u_%u, cblk + (sg_r - rb + %u) * CS "
                @"+ sg_c + %u, CS);\n",
                i, j, 8u * i, 8u * j];
        }
    }

    [mult appendString:@"{\n"];
    for (uint32_t i = 0u; i < rows; i++) {
        [mult appendFormat:
            @"      simdgroup_matrix<float, 8, 8> a%u; "
            @"simdgroup_load(a%u, as + %u * LDA, LDA);\n",
            i, i, 8u * i];
    }
    [mult appendString:cols > 1u ? @"      simdgroup_matrix<float, 8, 8> b0, b1;\n"
                                 : @"      simdgroup_matrix<float, 8, 8> b0;\n"];
    for (uint32_t kk = 0u; kk < bk; kk += 8u) {
        const int has_next = kk + 8u < bk;
        [mult appendFormat:@"      simdgroup_load(b0, bs + %u * LDB, LDB);\n",
                           kk];
        for (uint32_t j = 0u; j < cols; j++) {
            const uint32_t cur = j & 1u, nxt = cur ^ 1u;
            if (j + 1u < cols) {
                [mult appendFormat:
                    @"      simdgroup_load(b%u, bs + %u * LDB + %u, LDB);\n",
                    nxt, kk, 8u * (j + 1u)];
            }
            for (uint32_t i = 0u; i < rows; i++) {
                [mult appendFormat:
                    @"      simdgroup_multiply_accumulate(sum%u_%u, a%u, b%u, "
                    @"sum%u_%u);\n",
                    i, j, i, cur, i, j];
                if (has_next && j + 1u == cols) {
                    [mult appendFormat:
                        @"      simdgroup_load(a%u, as + %u * LDA + %u, LDA);\n",
                        i, 8u * i, kk + 8u];
                }
            }
        }
    }
    [mult appendString:@"    }\n"];

    return [NSString stringWithFormat:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"struct gpu_gemm_params {\n"
        @"  uint m, n, k, lda, ldb, ldc, tiles_m, tiles_n;\n"
        @"  uint row_base, col_base, ta, tb, tri_mode;\n"
        @"};\n"
        @"static inline float4 ld_f4(device const float *p, uint row, uint rows,\n"
        @"                           uint col, uint cols, uint ld) {\n"
        @"  if (row >= rows || col >= cols) return float4(0.0f);\n"
        @"  device const float *r = p + (ulong)row * ld + col;\n"
        @"  if (col + 4u <= cols) {\n"
        @"    packed_float4 v = *(device const packed_float4 *)r;\n"
        @"    return float4(v.x, v.y, v.z, v.w);\n"
        @"  }\n"
        @"  float4 o = float4(0.0f);\n"
        @"  for (uint e = 0u; e < 4u; e++) if (col + e < cols) o[e] = r[e];\n"
        @"  return o;\n"
        @"}\n"
        @"kernel void %@(\n"
        @"  device const float *A [[buffer(0)]],\n"
        @"  device const float *B [[buffer(1)]],\n"
        @"  device float *C [[buffer(2)]],\n"
        @"  constant gpu_gemm_params &p [[buffer(3)]],\n"
        @"  device const int *status [[buffer(4)]],\n"
        @"  uint group [[threadgroup_position_in_grid]],\n"
        @"  ushort tid [[thread_index_in_threadgroup]],\n"
        @"  ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        @"  if (status[0] != 0) return;\n"
        @"  constexpr uint BM=%u, BN=%u, BK=%u, SGM=%u, SGN=%u, PAD=%u, SWIZ=%u;\n"
        @"  constexpr uint TA=%u, TB=%u;\n"
        @"  constexpr uint WM = BM/SGM, WN = BN/SGN, THREADS = SGM*SGN*32;\n"
        @"  constexpr uint LDA = BK+PAD, LDB = BN+PAD, STAGE_EL = BM*LDA + BK*LDB;\n"
        @"  constexpr uint CS = BN+PAD, C_BAND = (BM > 32 ? BM/2 : BM);\n"
        @"  constexpr uint A_TOT = BM*BK/4, B_TOT = BK*BN/4;\n"
        @"  constexpr uint A_VECS = (A_TOT+THREADS-1)/THREADS;\n"
        @"  constexpr uint B_VECS = (B_TOT+THREADS-1)/THREADS;\n"
        @"  constexpr uint SMEM_EL = (STAGE_EL*2 > C_BAND*CS ? STAGE_EL*2 : C_BAND*CS);\n"
        @"  uint span = SWIZ * p.tiles_n;\n"
        @"  uint band = group / span;\n"
        @"  uint first = band * SWIZ;\n"
        @"  uint rband = min((uint)SWIZ, p.tiles_m - first);\n"
        @"  uint within = group - band * span;\n"
        @"  uint m0 = (first + within %% rband) * BM;\n"
        @"  uint n0 = (within / rband) * BN;\n"
        @"  if (m0 >= p.m || n0 >= p.n) return;\n"
        @"  uint gm0 = p.row_base + m0, gn0 = p.col_base + n0;\n"
        @"  if (p.tri_mode == 1u && gm0 + BM <= gn0) return;\n"
        @"  if (p.tri_mode == 2u && gn0 + BN <= gm0) return;\n"
        @"  threadgroup float4 smem_v[(SMEM_EL + 3) / 4];\n"
        @"  threadgroup float *stage = (threadgroup float *)smem_v;\n"
        @"  uint sg_r = (sg / SGN) * WM, sg_c = (sg %% SGN) * WN;\n"
        @"%@\n"
        @"  bool in_m = (m0 + BM <= p.m), in_n = (n0 + BN <= p.n);\n"
        @"  uint ar[A_VECS], aq[A_VECS], ao[A_VECS];\n"
        @"  uint br[B_VECS], bq[B_VECS], bo[B_VECS];\n"
        @"  device const float *ap[A_VECS], *bp[B_VECS];\n"
        @"  for (uint v = 0; v < A_VECS; v++) {\n"
        @"    uint idx = tid + v * THREADS;\n"
        @"    if (TA == 0u) {\n"
        @"      ar[v] = idx / (BK / 4); aq[v] = (idx %% (BK / 4)) * 4;\n"
        @"      ao[v] = ar[v] * LDA + aq[v];\n"
        @"      ap[v] = A + (ulong)(m0 + ar[v]) * p.lda + aq[v];\n"
        @"    } else {\n"
        @"      aq[v] = idx / (BM / 4); ar[v] = (idx %% (BM / 4)) * 4;\n"
        @"      ao[v] = ar[v] * LDA + aq[v];\n"
        @"      ap[v] = A + (ulong)aq[v] * p.lda + m0 + ar[v];\n"
        @"    }\n"
        @"  }\n"
        @"  for (uint v = 0; v < B_VECS; v++) {\n"
        @"    uint idx = tid + v * THREADS;\n"
        @"    if (TB == 0u) {\n"
        @"      br[v] = idx / (BN / 4); bq[v] = (idx %% (BN / 4)) * 4;\n"
        @"      bo[v] = br[v] * LDB + bq[v];\n"
        @"      bp[v] = B + (ulong)br[v] * p.ldb + n0 + bq[v];\n"
        @"    } else {\n"
        @"      bq[v] = idx / (BK / 4); br[v] = (idx %% (BK / 4)) * 4;\n"
        @"      bo[v] = br[v] * LDB + bq[v];\n"
        @"      bp[v] = B + (ulong)(n0 + bq[v]) * p.ldb + br[v];\n"
        @"    }\n"
        @"  }\n"
        @"  const ulong step_a = (TA == 0u) ? (ulong)BK : (ulong)BK * p.lda;\n"
        @"  const ulong step_b = (TB == 0u) ? (ulong)BK * p.ldb : (ulong)BK;\n"
        @"  float4 ra[A_VECS], rb[B_VECS];\n"
        @"  uint steps = (p.k + BK - 1u) / BK;\n"
        @"  uint full_steps = p.k / BK;\n"
        @"  uint cur = 0u;\n"
        @"#define LAP_FAST_LOAD() do { \\\n"
        @"    for (uint v = 0; v < A_VECS; v++) { \\\n"
        @"      uint idx = tid + v * THREADS; \\\n"
        @"      if (A_TOT %% THREADS == 0 || idx < A_TOT) { \\\n"
        @"        packed_float4 t = *(device const packed_float4 *)ap[v]; \\\n"
        @"        ra[v] = float4(t.x, t.y, t.z, t.w); \\\n"
        @"      } \\\n"
        @"    } \\\n"
        @"    for (uint v = 0; v < B_VECS; v++) { \\\n"
        @"      uint idx = tid + v * THREADS; \\\n"
        @"      if (B_TOT %% THREADS == 0 || idx < B_TOT) { \\\n"
        @"        packed_float4 t = *(device const packed_float4 *)bp[v]; \\\n"
        @"        rb[v] = float4(t.x, t.y, t.z, t.w); \\\n"
        @"      } \\\n"
        @"    } \\\n"
        @"  } while (0)\n"
        @"#define LAP_ADVANCE() do { \\\n"
        @"    for (uint v = 0; v < A_VECS; v++) ap[v] += step_a; \\\n"
        @"    for (uint v = 0; v < B_VECS; v++) bp[v] += step_b; \\\n"
        @"  } while (0)\n"
        @"#define LAP_RAGGED_LOAD(K0) do { \\\n"
        @"    uint _k0 = (K0); \\\n"
        @"    for (uint v = 0; v < A_VECS; v++) { \\\n"
        @"      uint idx = tid + v * THREADS; \\\n"
        @"      if (A_TOT %% THREADS == 0 || idx < A_TOT) { \\\n"
        @"        ra[v] = (TA == 0u) ? ld_f4(A, m0 + ar[v], p.m, _k0 + aq[v], p.k, p.lda) \\\n"
        @"                           : ld_f4(A, _k0 + aq[v], p.k, m0 + ar[v], p.m, p.lda); \\\n"
        @"      } \\\n"
        @"    } \\\n"
        @"    for (uint v = 0; v < B_VECS; v++) { \\\n"
        @"      uint idx = tid + v * THREADS; \\\n"
        @"      if (B_TOT %% THREADS == 0 || idx < B_TOT) { \\\n"
        @"        rb[v] = (TB == 0u) ? ld_f4(B, _k0 + br[v], p.k, n0 + bq[v], p.n, p.ldb) \\\n"
        @"                           : ld_f4(B, n0 + bq[v], p.n, _k0 + br[v], p.k, p.ldb); \\\n"
        @"      } \\\n"
        @"    } \\\n"
        @"  } while (0)\n"
        @"#define LAP_STORE_AB(DST) do { \\\n"
        @"    threadgroup float *asw = (DST), *bsw = (DST) + BM * LDA; \\\n"
        @"    for (uint v = 0; v < A_VECS; v++) { \\\n"
        @"      uint idx = tid + v * THREADS; \\\n"
        @"      if (A_TOT %% THREADS == 0 || idx < A_TOT) { \\\n"
        @"        if (TA == 0u) { *(threadgroup float4 *)(asw + ao[v]) = ra[v]; } \\\n"
        @"        else { \\\n"
        @"          asw[ao[v] + 0u * LDA] = ra[v].x; asw[ao[v] + 1u * LDA] = ra[v].y; \\\n"
        @"          asw[ao[v] + 2u * LDA] = ra[v].z; asw[ao[v] + 3u * LDA] = ra[v].w; \\\n"
        @"        } \\\n"
        @"      } \\\n"
        @"    } \\\n"
        @"    for (uint v = 0; v < B_VECS; v++) { \\\n"
        @"      uint idx = tid + v * THREADS; \\\n"
        @"      if (B_TOT %% THREADS == 0 || idx < B_TOT) { \\\n"
        @"        if (TB == 0u) { *(threadgroup float4 *)(bsw + bo[v]) = rb[v]; } \\\n"
        @"        else { \\\n"
        @"          bsw[bo[v] + 0u * LDB] = rb[v].x; bsw[bo[v] + 1u * LDB] = rb[v].y; \\\n"
        @"          bsw[bo[v] + 2u * LDB] = rb[v].z; bsw[bo[v] + 3u * LDB] = rb[v].w; \\\n"
        @"        } \\\n"
        @"      } \\\n"
        @"    } \\\n"
        @"  } while (0)\n"
        @"  if (in_m && in_n && full_steps >= 1u) {\n"
        @"    LAP_FAST_LOAD();\n"
        @"    LAP_STORE_AB(stage);\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    for (uint st = 0u; st < full_steps; st++) {\n"
        @"      bool more = (st + 1u < full_steps);\n"
        @"      if (more) { LAP_ADVANCE(); LAP_FAST_LOAD(); }\n"
        @"      threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const float *as = staged + sg_r * LDA;\n"
        @"      threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      if (more) { cur ^= 1u; LAP_STORE_AB(stage + cur * STAGE_EL); }\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"    if (steps > full_steps) {\n"
        @"      LAP_RAGGED_LOAD(full_steps * BK);\n"
        @"      cur ^= 1u;\n"
        @"      LAP_STORE_AB(stage + cur * STAGE_EL);\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"      threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const float *as = staged + sg_r * LDA;\n"
        @"      threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"  } else if (steps >= 1u) {\n"
        @"    LAP_RAGGED_LOAD(0u);\n"
        @"    LAP_STORE_AB(stage);\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    for (uint st = 0u; st < steps; st++) {\n"
        @"      bool more = (st + 1u < steps);\n"
        @"      if (more) LAP_RAGGED_LOAD((st + 1u) * BK);\n"
        @"      threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const float *as = staged + sg_r * LDA;\n"
        @"      threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      if (more) { cur ^= 1u; LAP_STORE_AB(stage + cur * STAGE_EL); }\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"  }\n"
        @"#undef LAP_FAST_LOAD\n"
        @"#undef LAP_ADVANCE\n"
        @"#undef LAP_RAGGED_LOAD\n"
        @"#undef LAP_STORE_AB\n"
        @"  threadgroup float *cblk = stage;\n"
        @"  bool tri_full = (p.tri_mode == 0u) ||\n"
        @"                  (p.tri_mode == 1u && gm0 >= gn0 + BN - 1u) ||\n"
        @"                  (p.tri_mode == 2u && gn0 >= gm0 + BM - 1u);\n"
        @"  for (uint rb = 0u; rb < BM; rb += C_BAND) {\n"
        @"    if (sg_r >= rb && sg_r < rb + C_BAND) {\n"
        @"%@\n"
        @"    }\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    uint r0 = m0 + rb;\n"
        @"    if (tri_full && r0 + C_BAND <= p.m && n0 + BN <= p.n) {\n"
        @"      uint per_row4 = BN / 4u;\n"
        @"      for (uint idx = tid; idx < C_BAND * per_row4; idx += THREADS) {\n"
        @"        uint lr = idx / per_row4;\n"
        @"        uint lc = (idx - lr * per_row4) * 4u;\n"
        @"        device float *cp = C + (ulong)(r0 + lr) * p.ldc + n0 + lc;\n"
        @"        packed_float4 cv = *(device const packed_float4 *)cp;\n"
        @"        float4 sv = *(threadgroup const float4 *)(cblk + lr * CS + lc);\n"
        @"        *(device packed_float4 *)cp = packed_float4(cv.x - sv.x, cv.y - sv.y, cv.z - sv.z, cv.w - sv.w);\n"
        @"      }\n"
        @"    } else {\n"
        @"      for (uint idx = tid; idx < C_BAND * BN; idx += THREADS) {\n"
        @"        uint lr = idx / BN, lc = idx - lr * BN;\n"
        @"        uint gr = r0 + lr, gc = n0 + lc;\n"
        @"        if (gr < p.m && gc < p.n) {\n"
        @"          uint ggr = p.row_base + gr, ggc = p.col_base + gc;\n"
        @"          bool ok = (p.tri_mode == 0u) ||\n"
        @"                    (p.tri_mode == 1u && ggc <= ggr) ||\n"
        @"                    (p.tri_mode == 2u && ggc >= ggr);\n"
        @"          if (ok) C[(ulong)gr * p.ldc + gc] -= cblk[lr * CS + lc];\n"
        @"        }\n"
        @"      }\n"
        @"    }\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"  }\n"
        @"}\n",
        fn_name, bm, bn, bk, sgm, sgn, pad, swiz, ta, tb, decl, mult, mult,
        mult, store];
}

// Utility kernels: scale, strictly backward-stable 32x32 diagonal TRSM leaves,
// pure-GPU potf2 (up to 64x64), GPU LU pivot reduction + panel step + laswp.
static const char k_lapack_util_msl[] =
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "struct gpu_trsm_params { uint m, n, lda, ldb, uplo, trans, diag; };\n"
    "struct gpu_scale_params { uint m, n, ldb; float alpha; };\n"
    "struct gpu_potf2_params { uint n, lda, uplo, global_off; };\n"
    "struct gpu_piv_params { uint m, lda, col, k_base, jb; };\n"
    "struct gpu_laswp_params { uint lda, c0, c1, k1, k2, rev; };\n"
    "\n"
    "kernel void lapack_scale_f32(\n"
    "  device float *B [[buffer(0)]],\n"
    "  constant gpu_scale_params &p [[buffer(1)]],\n"
    "  uint2 gid [[thread_position_in_grid]]) {\n"
    "  if (gid.y >= p.m || gid.x >= p.n) return;\n"
    "  ulong off = (ulong)gid.y * p.ldb + gid.x;\n"
    "  B[off] = (p.alpha == 0.0f) ? 0.0f : B[off] * p.alpha;\n"
    "}\n"
    "\n"
    "// Strictly backward-stable Left TRSM leaf: m <= 32, 2 simdgroups (64 threads)\n"
    "// per 64 columns of B. Left-looking inner loop (32 sB stores total).\n"
    "kernel void lapack_trsm_left32(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device float *B [[buffer(1)]],\n"
    "  constant gpu_trsm_params &p [[buffer(2)]],\n"
    "  device const int *status [[buffer(3)]],\n"
    "  uint tg_x [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]]) {\n"
    "  if (status[0] != 0) return;\n"
    "  uint col = tg_x * 64u + tid;\n"
    "  threadgroup float sA[32][33];\n"
    "  threadgroup float sB[32][65];\n"
    "  uint m = p.m;\n"
    "  bool fwd = (p.uplo == 0u) == (p.trans == 0u);\n"
    "  for (uint idx = tid; idx < m * m; idx += 64u) {\n"
    "    uint r = idx / m;\n"
    "    uint c = idx - r * m;\n"
    "    sA[r][c] = (p.trans == 0u) ? A[(ulong)r * p.lda + c]\n"
    "                               : A[(ulong)c * p.lda + r];\n"
    "  }\n"
    "  for (uint i = 0u; i < m; i++) {\n"
    "    sB[i][tid] = (col < p.n) ? B[(ulong)i * p.ldb + col] : 0.0f;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  if (col < p.n) {\n"
    "    for (uint step = 0u; step < m; step++) {\n"
    "      uint i = fwd ? step : (m - 1u - step);\n"
    "      float acc = sB[i][tid];\n"
    "      if (fwd) {\n"
    "        for (uint k = 0u; k < i; k++) acc -= sA[i][k] * sB[k][tid];\n"
    "      } else {\n"
    "        for (uint k = i + 1u; k < m; k++) acc -= sA[i][k] * sB[k][tid];\n"
    "      }\n"
    "      if (p.diag == 0u) acc /= sA[i][i];\n"
    "      sB[i][tid] = acc;\n"
    "    }\n"
    "    for (uint i = 0u; i < m; i++) B[(ulong)i * p.ldb + col] = sB[i][tid];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Strictly backward-stable Left TRSM leaf: 32 < m <= 64, 4 simdgroups (128\n"
    "// threads) per 64 columns of B. Uses named scalar simdgroup_float8x8\n"
    "// accumulators for the 32x64x32 off-diagonal update (zero stack spills).\n"
    "kernel void lapack_trsm_left64(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device float *B [[buffer(1)]],\n"
    "  constant gpu_trsm_params &p [[buffer(2)]],\n"
    "  device const int *status [[buffer(3)]],\n"
    "  uint tg_x [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]]) {\n"
    "  if (status[0] != 0) return;\n"
    "  uint col_base = tg_x * 64u;\n"
    "  uint m = p.m;\n"
    "  uint m1 = m - 32u;\n"
    "  bool fwd = (p.uplo == 0u) == (p.trans == 0u);\n"
    "  threadgroup float sA[32][36];\n"
    "  threadgroup float sB[64][68];\n"
    "  for (uint idx = tid; idx < 64u * 64u; idx += 128u) {\n"
    "    uint r = idx >> 6u;\n"
    "    uint c = idx & 63u;\n"
    "    uint gc = col_base + c;\n"
    "    sB[r][c] = (r < m && gc < p.n) ? B[(ulong)r * p.ldb + gc] : 0.0f;\n"
    "  }\n"
    "  uint d0_r = fwd ? 0u : 32u;\n"
    "  uint d0_len = fwd ? 32u : m1;\n"
    "  for (uint idx = tid; idx < d0_len * d0_len; idx += 128u) {\n"
    "    uint r = idx / d0_len;\n"
    "    uint c = idx - r * d0_len;\n"
    "    sA[r][c] = (p.trans == 0u)\n"
    "      ? A[(ulong)(d0_r + r) * p.lda + (d0_r + c)]\n"
    "      : A[(ulong)(d0_r + c) * p.lda + (d0_r + r)];\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  if (tid < 64u && col_base + tid < p.n) {\n"
    "    for (uint step = 0u; step < d0_len; step++) {\n"
    "      uint li = fwd ? step : (d0_len - 1u - step);\n"
    "      float acc = sB[d0_r + li][tid];\n"
    "      if (fwd) {\n"
    "        for (uint k = 0u; k < li; k++) acc -= sA[li][k] * sB[d0_r + k][tid];\n"
    "      } else {\n"
    "        for (uint k = li + 1u; k < d0_len; k++) acc -= sA[li][k] * sB[d0_r + k][tid];\n"
    "      }\n"
    "      if (p.diag == 0u) acc /= sA[li][li];\n"
    "      sB[d0_r + li][tid] = acc;\n"
    "    }\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  uint d1_r = fwd ? 32u : 0u;\n"
    "  uint d1_len = fwd ? m1 : 32u;\n"
    "  for (uint idx = tid; idx < 32u * 32u; idx += 128u) {\n"
    "    uint r = idx >> 5u;\n"
    "    uint c = idx & 31u;\n"
    "    float val = 0.0f;\n"
    "    if (r < d1_len && c < d0_len) {\n"
    "      val = (p.trans == 0u)\n"
    "        ? -A[(ulong)(d1_r + r) * p.lda + (d0_r + c)]\n"
    "        : -A[(ulong)(d0_r + c) * p.lda + (d1_r + r)];\n"
    "    }\n"
    "    sA[r][c] = val;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  {\n"
    "    uint sg = tid >> 5u;\n"
    "    uint sgr = (sg >> 1u) * 16u;\n"
    "    uint sgc = (sg & 1u) * 32u;\n"
    "    simdgroup_float8x8 c00, c01, c02, c03, c10, c11, c12, c13;\n"
    "    simdgroup_load(c00, &sB[d1_r + sgr + 0u][sgc +  0u], 68);\n"
    "    simdgroup_load(c01, &sB[d1_r + sgr + 0u][sgc +  8u], 68);\n"
    "    simdgroup_load(c02, &sB[d1_r + sgr + 0u][sgc + 16u], 68);\n"
    "    simdgroup_load(c03, &sB[d1_r + sgr + 0u][sgc + 24u], 68);\n"
    "    simdgroup_load(c10, &sB[d1_r + sgr + 8u][sgc +  0u], 68);\n"
    "    simdgroup_load(c11, &sB[d1_r + sgr + 8u][sgc +  8u], 68);\n"
    "    simdgroup_load(c12, &sB[d1_r + sgr + 8u][sgc + 16u], 68);\n"
    "    simdgroup_load(c13, &sB[d1_r + sgr + 8u][sgc + 24u], 68);\n"
    "    for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
    "      simdgroup_float8x8 a0, a1, b0, b1, b2, b3;\n"
    "      simdgroup_load(a0, &sA[sgr + 0u][kk], 36);\n"
    "      simdgroup_load(a1, &sA[sgr + 8u][kk], 36);\n"
    "      simdgroup_load(b0, &sB[d0_r + kk][sgc +  0u], 68);\n"
    "      simdgroup_load(b1, &sB[d0_r + kk][sgc +  8u], 68);\n"
    "      simdgroup_load(b2, &sB[d0_r + kk][sgc + 16u], 68);\n"
    "      simdgroup_load(b3, &sB[d0_r + kk][sgc + 24u], 68);\n"
    "      simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "      simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "      simdgroup_multiply_accumulate(c02, a0, b2, c02);\n"
    "      simdgroup_multiply_accumulate(c03, a0, b3, c03);\n"
    "      simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "      simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "      simdgroup_multiply_accumulate(c12, a1, b2, c12);\n"
    "      simdgroup_multiply_accumulate(c13, a1, b3, c13);\n"
    "    }\n"
    "    simdgroup_store(c00, &sB[d1_r + sgr + 0u][sgc +  0u], 68);\n"
    "    simdgroup_store(c01, &sB[d1_r + sgr + 0u][sgc +  8u], 68);\n"
    "    simdgroup_store(c02, &sB[d1_r + sgr + 0u][sgc + 16u], 68);\n"
    "    simdgroup_store(c03, &sB[d1_r + sgr + 0u][sgc + 24u], 68);\n"
    "    simdgroup_store(c10, &sB[d1_r + sgr + 8u][sgc +  0u], 68);\n"
    "    simdgroup_store(c11, &sB[d1_r + sgr + 8u][sgc +  8u], 68);\n"
    "    simdgroup_store(c12, &sB[d1_r + sgr + 8u][sgc + 16u], 68);\n"
    "    simdgroup_store(c13, &sB[d1_r + sgr + 8u][sgc + 24u], 68);\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint idx = tid; idx < d1_len * d1_len; idx += 128u) {\n"
    "    uint r = idx / d1_len;\n"
    "    uint c = idx - r * d1_len;\n"
    "    sA[r][c] = (p.trans == 0u)\n"
    "      ? A[(ulong)(d1_r + r) * p.lda + (d1_r + c)]\n"
    "      : A[(ulong)(d1_r + c) * p.lda + (d1_r + r)];\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  if (tid < 64u && col_base + tid < p.n) {\n"
    "    for (uint step = 0u; step < d1_len; step++) {\n"
    "      uint li = fwd ? step : (d1_len - 1u - step);\n"
    "      float acc = sB[d1_r + li][tid];\n"
    "      if (fwd) {\n"
    "        for (uint k = 0u; k < li; k++) acc -= sA[li][k] * sB[d1_r + k][tid];\n"
    "      } else {\n"
    "        for (uint k = li + 1u; k < d1_len; k++) acc -= sA[li][k] * sB[d1_r + k][tid];\n"
    "      }\n"
    "      if (p.diag == 0u) acc /= sA[li][li];\n"
    "      sB[d1_r + li][tid] = acc;\n"
    "    }\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint idx = tid; idx < m * 64u; idx += 128u) {\n"
    "    uint r = idx >> 6u;\n"
    "    uint c = idx & 63u;\n"
    "    uint gc = col_base + c;\n"
    "    if (gc < p.n) B[(ulong)r * p.ldb + gc] = sB[r][c];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Strictly backward-stable Right TRSM leaf: n <= 32, 1 simdgroup (32 threads)\n"
    "// per 32 rows of B. Coalesced cooperative load/store through sB[32][33].\n"
    "kernel void lapack_trsm_right32(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device float *B [[buffer(1)]],\n"
    "  constant gpu_trsm_params &p [[buffer(2)]],\n"
    "  device const int *status [[buffer(3)]],\n"
    "  uint tg_x [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]]) {\n"
    "  if (status[0] != 0) return;\n"
    "  uint r0 = tg_x * 32u;\n"
    "  uint n = p.n;\n"
    "  threadgroup float sA[32][33];\n"
    "  threadgroup float sB[32][33];\n"
    "  bool fwd = (p.uplo == 1u) == (p.trans == 0u);\n"
    "  for (uint j = 0u; j < n; j++) {\n"
    "    if (tid < n) {\n"
    "      // sA[j][k] = op(A)[k, j]\n"
    "      sA[j][tid] = (p.trans == 0u) ? A[(ulong)tid * p.lda + j]\n"
    "                                   : A[(ulong)j * p.lda + tid];\n"
    "    }\n"
    "  }\n"
    "  for (uint r = 0u; r < 32u; r++) {\n"
    "    if (r0 + r < p.m && tid < n) {\n"
    "      sB[r][tid] = B[(ulong)(r0 + r) * p.ldb + tid];\n"
    "    }\n"
    "  }\n"
    "  simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  if (r0 + tid < p.m) {\n"
    "    for (uint step = 0u; step < n; step++) {\n"
    "      uint j = fwd ? step : (n - 1u - step);\n"
    "      float x = sB[tid][j];\n"
    "      if (fwd) {\n"
    "        for (uint k = 0u; k < j; k++) x -= sB[tid][k] * sA[j][k];\n"
    "      } else {\n"
    "        for (uint k = j + 1u; k < n; k++) x -= sB[tid][k] * sA[j][k];\n"
    "      }\n"
    "      if (p.diag == 0u) x /= sA[j][j];\n"
    "      sB[tid][j] = x;\n"
    "    }\n"
    "  }\n"
    "  simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint r = 0u; r < 32u; r++) {\n"
    "    if (r0 + r < p.m && tid < n) {\n"
    "      B[(ulong)(r0 + r) * p.ldb + tid] = sB[r][tid];\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"
    "// Pure-GPU diagonal Cholesky (n <= 64) in one 64-thread threadgroup.\n"
    "// Never touches the opposite triangle; writes 1-based failing minor to status[0].\n"
    "kernel void lapack_potf2_64(\n"
    "  device float *A [[buffer(0)]],\n"
    "  constant gpu_potf2_params &p [[buffer(1)]],\n"
    "  device int *status [[buffer(2)]],\n"
    "  ushort tid [[thread_index_in_threadgroup]]) {\n"
    "  if (status[0] != 0) return;\n"
    "  uint n = p.n;\n"
    "  threadgroup float sT[64][65];\n"
    "  threadgroup int failed;\n"
    "  if (tid == 0u) failed = 0;\n"
    "  if (p.uplo == 0u) {\n"
    "    for (uint i = 0u; i < n; i++) {\n"
    "      if (tid <= i) sT[tid][i] = A[(ulong)i * p.lda + tid];\n"
    "    }\n"
    "  } else {\n"
    "    for (uint i = 0u; i < n; i++) {\n"
    "      if (tid >= i && tid < n) sT[i][tid] = A[(ulong)i * p.lda + tid];\n"
    "    }\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  uint done = n;\n"
    "  for (uint j = 0u; j < n; j++) {\n"
    "    if (tid == 0u) {\n"
    "      float ajj = sT[j][j];\n"
    "      if (!(ajj > 0.0f) || !isfinite(ajj)) {\n"
    "        A[(ulong)j * p.lda + j] = ajj;\n"
    "        status[0] = (int)(p.global_off + j + 1u);\n"
    "        failed = 1;\n"
    "      } else {\n"
    "        sT[j][j] = sqrt(ajj);\n"
    "      }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (failed != 0) { done = j; break; }\n"
    "    float inv = 1.0f / sT[j][j];\n"
    "    if (tid > j && tid < n) sT[j][tid] *= inv;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid > j && tid < n) {\n"
    "      float c_t = sT[j][tid];\n"
    "      for (uint k = j + 1u; k <= tid; k++) {\n"
    "        sT[k][tid] -= sT[j][k] * c_t;\n"
    "      }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  }\n"
    "  if (p.uplo == 0u) {\n"
    "    for (uint i = 0u; i < n; i++) {\n"
    "      if (tid <= i && tid < done) A[(ulong)i * p.lda + tid] = sT[tid][i];\n"
    "    }\n"
    "  } else {\n"
    "    for (uint i = 0u; i < done; i++) {\n"
    "      if (tid >= i && tid < n) A[(ulong)i * p.lda + tid] = sT[i][tid];\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"
    "// Pure-GPU LU single-column partial pivot search (1 threadgroup of 256 threads).\n"
    "kernel void lapack_lu_piv_find(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device int *ipiv [[buffer(1)]],\n"
    "  device int *status [[buffer(2)]],\n"
    "  constant gpu_piv_params &p [[buffer(3)]],\n"
    "  ushort tid [[thread_index_in_threadgroup]]) {\n"
    "  uint col = p.col;\n"
    "  float best_v = -1.0f;\n"
    "  uint best_i = col;\n"
    "  for (uint r = col + tid; r < p.m; r += 256u) {\n"
    "    float v = fabs(A[(ulong)r * p.lda + col]);\n"
    "    if (v > best_v || (v == best_v && r < best_i)) { best_v = v; best_i = r; }\n"
    "  }\n"
    "  threadgroup float sv[256];\n"
    "  threadgroup uint si[256];\n"
    "  sv[tid] = best_v; si[tid] = best_i;\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "    if (tid < s) {\n"
    "      float v2 = sv[tid + s]; uint i2 = si[tid + s];\n"
    "      if (v2 > sv[tid] || (v2 == sv[tid] && i2 < si[tid])) {\n"
    "        sv[tid] = v2; si[tid] = i2;\n"
    "      }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  }\n"
    "  if (tid == 0u) {\n"
    "    uint piv_i = (sv[0] >= 0.0f) ? si[0] : col;\n"
    "    ipiv[col] = (int)piv_i;\n"
    "    if (A[(ulong)piv_i * p.lda + col] == 0.0f && status[0] == 0) {\n"
    "      status[0] = (int)(col + 1u);\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"
    "// Swaps pivot row inside current panel [k_base, k_base + jb) before rank-1 update.\n"
    "kernel void lapack_lu_panel_swap(\n"
    "  device float *A [[buffer(0)]],\n"
    "  device const int *ipiv [[buffer(1)]],\n"
    "  constant gpu_piv_params &p [[buffer(2)]],\n"
    "  uint tid [[thread_position_in_grid]]) {\n"
    "  if (tid >= p.jb) return;\n"
    "  uint r0 = p.col, r1 = (uint)ipiv[p.col];\n"
    "  if (r0 == r1) return;\n"
    "  uint c = p.k_base + tid;\n"
    "  float t = A[(ulong)r0 * p.lda + c];\n"
    "  A[(ulong)r0 * p.lda + c] = A[(ulong)r1 * p.lda + c];\n"
    "  A[(ulong)r1 * p.lda + c] = t;\n"
    "}\n"
    "\n"
    "// Scales column col below diagonal and applies rank-1 update inside panel.\n"
    "kernel void lapack_lu_panel_step(\n"
    "  device float *A [[buffer(0)]],\n"
    "  constant gpu_piv_params &p [[buffer(1)]],\n"
    "  uint gid [[thread_position_in_grid]]) {\n"
    "  uint r = p.col + 1u + gid;\n"
    "  if (r >= p.m) return;\n"
    "  float piv = A[(ulong)p.col * p.lda + p.col];\n"
    "  if (piv == 0.0f) return;\n"
    "  float l_rc = A[(ulong)r * p.lda + p.col] / piv;\n"
    "  A[(ulong)r * p.lda + p.col] = l_rc;\n"
    "  uint c_end = p.k_base + p.jb;\n"
    "  for (uint c = p.col + 1u; c < c_end; c++) {\n"
    "    A[(ulong)r * p.lda + c] -= l_rc * A[(ulong)p.col * p.lda + c];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Parallel row swaps across columns [c0, c1) for pivot range [k1, k2).\n"
    "kernel void lapack_laswp_f32(\n"
    "  device float *A [[buffer(0)]],\n"
    "  device const int *ipiv [[buffer(1)]],\n"
    "  constant gpu_laswp_params &p [[buffer(2)]],\n"
    "  uint gid [[thread_position_in_grid]]) {\n"
    "  uint c = p.c0 + gid;\n"
    "  if (c >= p.c1) return;\n"
    "  uint cnt = p.k2 - p.k1;\n"
    "  for (uint s = 0u; s < cnt; s++) {\n"
    "    uint i = p.rev ? (p.k2 - 1u - s) : (p.k1 + s);\n"
    "    uint piv = (uint)ipiv[i];\n"
    "    if (piv != i) {\n"
    "      float t = A[(ulong)i * p.lda + c];\n"
    "      A[(ulong)i * p.lda + c] = A[(ulong)piv * p.lda + c];\n"
    "      A[(ulong)piv * p.lda + c] = t;\n"
    "    }\n"
    "  }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Engine Handle & Pipeline Cache
// ---------------------------------------------------------------------------

typedef struct lapack_pso_bundle {
    uint64_t registry_id;
    id<MTLComputePipelineState> gemm64_pso[3]; // 0=NN, 1=NT, 2=TN
    id<MTLComputePipelineState> gemm32_pso[3];
    id<MTLComputePipelineState> scale_pso;
    id<MTLComputePipelineState> trsm_l32_pso;
    id<MTLComputePipelineState> trsm_l128_pso;
    id<MTLComputePipelineState> trsm_r32_pso;
    id<MTLComputePipelineState> potf2_pso;
    id<MTLComputePipelineState> lu_piv_pso;
    id<MTLComputePipelineState> lu_swap_pso;
    id<MTLComputePipelineState> lu_step_pso;
    id<MTLComputePipelineState> laswp_pso;
} lapack_pso_bundle;

static pthread_mutex_t g_pso_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static lapack_pso_bundle g_pso_cache[4];
static size_t g_pso_cache_cnt = 0u;

struct bm_gpu_lapack {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t sig;
    bm_lapack_exec exec;
    pthread_mutex_t lock;

    id<MTLComputePipelineState> gemm64_pso[3];
    id<MTLComputePipelineState> gemm32_pso[3];
    id<MTLComputePipelineState> scale_pso;
    id<MTLComputePipelineState> trsm_l32_pso;
    id<MTLComputePipelineState> trsm_l128_pso;
    id<MTLComputePipelineState> trsm_r32_pso;
    id<MTLComputePipelineState> potf2_pso;
    id<MTLComputePipelineState> lu_piv_pso;
    id<MTLComputePipelineState> lu_swap_pso;
    id<MTLComputePipelineState> lu_step_pso;
    id<MTLComputePipelineState> laswp_pso;

    id<MTLBuffer> zero_status; // 4-byte constant 0 buffer (read-only)
    id<MTLBuffer> status_buf;  // 4-byte shared status for pure-GPU POTRF/GETRF
    id<MTLBuffer> ipiv_buf;    // shared pivot buffer for pure-GPU GETRF/GETRS
    size_t ipiv_cap;

    // Whole-machine adaptive GPU share (0 => auto-calibrated)
    float forced_split;
    double auto_gpu_frac;
    double auto_gpu_frac_lu;
};

static id<MTLComputePipelineState> compile_one(id<MTLDevice> dev, NSString *src,
                                               NSString *fn_name, char *msg,
                                               size_t msg_sz)
{
    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msg_sz,
                err ? err.localizedDescription.UTF8String
                    : "Metal shader compilation failed");
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "Metal shader function missing");
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err ? err.localizedDescription.UTF8String
                    : "Metal pipeline creation failed");
        return nil;
    }
    return pso;
}

static bm_status acquire_pso_bundle(id<MTLDevice> dev, bm_gpu_lapack *eng,
                                    char *msg, size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_pso_cache_mu);
    for (size_t i = 0u; i < g_pso_cache_cnt; i++) {
        if (g_pso_cache[i].registry_id == rid) {
            for (int k = 0; k < 3; k++) {
                eng->gemm64_pso[k] = g_pso_cache[i].gemm64_pso[k];
                eng->gemm32_pso[k] = g_pso_cache[i].gemm32_pso[k];
            }
            eng->scale_pso = g_pso_cache[i].scale_pso;
            eng->trsm_l32_pso = g_pso_cache[i].trsm_l32_pso;
            eng->trsm_l128_pso = g_pso_cache[i].trsm_l128_pso;
            eng->trsm_r32_pso = g_pso_cache[i].trsm_r32_pso;
            eng->potf2_pso = g_pso_cache[i].potf2_pso;
            eng->lu_piv_pso = g_pso_cache[i].lu_piv_pso;
            eng->lu_swap_pso = g_pso_cache[i].lu_swap_pso;
            eng->lu_step_pso = g_pso_cache[i].lu_step_pso;
            eng->laswp_pso = g_pso_cache[i].laswp_pso;
            pthread_mutex_unlock(&g_pso_cache_mu);
            return BM_OK;
        }
    }
    pthread_mutex_unlock(&g_pso_cache_mu);

    // Compile spill-free 64x64x16 and 32x32x16 named-scalar GEMM/SYRK for
    // NN (0), NT (1), and TN (2).
    const uint32_t tas[3] = {0u, 0u, 1u};
    const uint32_t tbs[3] = {0u, 1u, 0u};
    NSString *names64[3] = {@"lapack_gemm64_nn", @"lapack_gemm64_nt",
                            @"lapack_gemm64_tn"};
    NSString *names32[3] = {@"lapack_gemm32_nn", @"lapack_gemm32_nt",
                            @"lapack_gemm32_tn"};
    for (int k = 0; k < 3; k++) {
        NSString *src64 = build_gemm_syrk_msl(64u, 64u, 16u, 2u, 2u, 4u, 4u,
                                              tas[k], tbs[k], names64[k]);
        eng->gemm64_pso[k] = compile_one(dev, src64, names64[k], msg, msg_sz);
        if (eng->gemm64_pso[k] == nil) {
            return BM_ERR_METAL;
        }
        NSString *src32 = build_gemm_syrk_msl(32u, 32u, 16u, 2u, 2u, 4u, 4u,
                                              tas[k], tbs[k], names32[k]);
        eng->gemm32_pso[k] = compile_one(dev, src32, names32[k], msg, msg_sz);
        if (eng->gemm32_pso[k] == nil) {
            return BM_ERR_METAL;
        }
    }

    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    }
    id<MTLLibrary> ulib =
        [dev newLibraryWithSource:[NSString
                                      stringWithUTF8String:k_lapack_util_msl]
                          options:opts
                            error:&err];
    if (ulib == nil) {
        set_msg(msg, msg_sz,
                err ? err.localizedDescription.UTF8String
                    : "Metal utility shader compilation failed");
        return BM_ERR_METAL;
    }
    struct {
        NSString *name;
        id<MTLComputePipelineState> __strong *dst;
    } utbl[] = {
        {@"lapack_scale_f32", &eng->scale_pso},
        {@"lapack_trsm_left32", &eng->trsm_l32_pso},
        {@"lapack_trsm_left64", &eng->trsm_l128_pso},
        {@"lapack_trsm_right32", &eng->trsm_r32_pso},
        {@"lapack_potf2_64", &eng->potf2_pso},
        {@"lapack_lu_piv_find", &eng->lu_piv_pso},
        {@"lapack_lu_panel_swap", &eng->lu_swap_pso},
        {@"lapack_lu_panel_step", &eng->lu_step_pso},
        {@"lapack_laswp_f32", &eng->laswp_pso},
    };
    for (size_t i = 0u; i < sizeof(utbl) / sizeof(utbl[0]); i++) {
        id<MTLFunction> fn = [ulib newFunctionWithName:utbl[i].name];
        if (fn == nil) {
            set_msg(msg, msg_sz, "missing utility Metal kernel");
            return BM_ERR_METAL;
        }
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            set_msg(msg, msg_sz,
                    err ? err.localizedDescription.UTF8String
                        : "utility pipeline creation failed");
            return BM_ERR_METAL;
        }
        *utbl[i].dst = pso;
    }

    pthread_mutex_lock(&g_pso_cache_mu);
    int found = 0;
    for (size_t i = 0u; i < g_pso_cache_cnt; i++) {
        if (g_pso_cache[i].registry_id == rid) {
            found = 1;
            break;
        }
    }
    if (!found && g_pso_cache_cnt < 4u) {
        lapack_pso_bundle *slot = &g_pso_cache[g_pso_cache_cnt++];
        slot->registry_id = rid;
        for (int k = 0; k < 3; k++) {
            slot->gemm64_pso[k] = eng->gemm64_pso[k];
            slot->gemm32_pso[k] = eng->gemm32_pso[k];
        }
        slot->scale_pso = eng->scale_pso;
        slot->trsm_l32_pso = eng->trsm_l32_pso;
        slot->trsm_l128_pso = eng->trsm_l128_pso;
        slot->trsm_r32_pso = eng->trsm_r32_pso;
        slot->potf2_pso = eng->potf2_pso;
        slot->lu_piv_pso = eng->lu_piv_pso;
        slot->lu_swap_pso = eng->lu_swap_pso;
        slot->lu_step_pso = eng->lu_step_pso;
        slot->laswp_pso = eng->laswp_pso;
    }
    pthread_mutex_unlock(&g_pso_cache_mu);
    return BM_OK;
}

bm_status bm_gpu_lapack_supports(bm_lapack_dtype dtype, bm_lapack_exec exec)
{
    if ((dtype != BM_LAPACK_F32 && dtype != BM_LAPACK_F64) ||
        (exec != BM_LAPACK_AUTO && exec != BM_LAPACK_GPU &&
         exec != BM_LAPACK_CPU && exec != BM_LAPACK_HETERO)) {
        return BM_ERR_ARG;
    }
    if (dtype == BM_LAPACK_F64 &&
        (exec == BM_LAPACK_GPU || exec == BM_LAPACK_HETERO)) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

bm_status bm_gpu_lapack_create(void *device, void *queue, bm_lapack_exec exec,
                               bm_gpu_lapack **out, char *message,
                               size_t message_size)
{
    if (out == NULL ||
        (exec != BM_LAPACK_AUTO && exec != BM_LAPACK_GPU &&
         exec != BM_LAPACK_CPU && exec != BM_LAPACK_HETERO)) {
        set_msg(message, message_size, "invalid LAPACK engine arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;

    @autoreleasepool {
        id<MTLDevice> dev =
            device != NULL ? (__bridge id<MTLDevice>)device
                           : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> q = queue != NULL
                                    ? (__bridge id<MTLCommandQueue>)queue
                                    : [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create Metal queue");
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size, "failed to create shared event");
            return BM_ERR_METAL;
        }

        bm_gpu_lapack *eng = (bm_gpu_lapack *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
        eng->device = dev;
        eng->queue = q;
        eng->event = ev;
        eng->exec = exec;
        eng->forced_split = 0.0f;
        eng->auto_gpu_frac = 0.68;
        eng->auto_gpu_frac_lu = 0.94;

        int32_t zero = 0;
        eng->zero_status =
            [dev newBufferWithBytes:&zero
                             length:sizeof(int32_t)
                            options:MTLResourceStorageModeShared];
        eng->status_buf =
            [dev newBufferWithLength:sizeof(int32_t)
                             options:MTLResourceStorageModeShared];
        if (eng->zero_status == nil || eng->status_buf == nil) {
            bm_gpu_lapack_free(eng);
            set_msg(message, message_size, "failed to allocate status buffers");
            return BM_ERR_MEMORY;
        }

        bm_status pst = acquire_pso_bundle(dev, eng, message, message_size);
        if (pst != BM_OK) {
            bm_gpu_lapack_free(eng);
            return pst;
        }

        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_lapack_free(bm_gpu_lapack *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&eng->lock);
        eng->device = nil;
        eng->queue = nil;
        eng->event = nil;
        for (int k = 0; k < 3; k++) {
            eng->gemm64_pso[k] = nil;
            eng->gemm32_pso[k] = nil;
        }
        eng->scale_pso = nil;
        eng->trsm_l32_pso = nil;
        eng->trsm_l128_pso = nil;
        eng->trsm_r32_pso = nil;
        eng->potf2_pso = nil;
        eng->lu_piv_pso = nil;
        eng->lu_swap_pso = nil;
        eng->lu_step_pso = nil;
        eng->laswp_pso = nil;
        eng->zero_status = nil;
        eng->status_buf = nil;
        eng->ipiv_buf = nil;
        free(eng);
    }
}

bm_status bm_gpu_lapack_set_split(bm_gpu_lapack *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->forced_split = gpu_frac <= 0.0f ? 0.0f : gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal GPU Command Buffer Helpers (called under eng->lock)
// ---------------------------------------------------------------------------

static bm_status ensure_ipiv_buf(bm_gpu_lapack *eng, size_t need)
{
    if (need <= eng->ipiv_cap && eng->ipiv_buf != nil) {
        return BM_OK;
    }
    size_t cap = need < 1024u ? 1024u : need;
    id<MTLBuffer> buf =
        [eng->device newBufferWithLength:cap * sizeof(int32_t)
                                 options:MTLResourceStorageModeShared];
    if (buf == nil) {
        return BM_ERR_MEMORY;
    }
    eng->ipiv_buf = buf;
    eng->ipiv_cap = cap;
    return BM_OK;
}

static bm_status wait_event_spin(bm_gpu_lapack *eng, id<MTLCommandBuffer> cb,
                                 uint64_t sig)
{
    const uint64_t t0 = bm_cpu_now_ns();
    while (eng->event.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - t0 > LAPACK_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    atomic_thread_fence(memory_order_acquire);
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static uint64_t commit_with_event(bm_gpu_lapack *eng, id<MTLCommandBuffer> cb)
{
    const uint64_t sig = ++eng->sig;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    return sig;
}

static void encode_gemm_syrk(bm_gpu_lapack *eng,
                             id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> a_buf, size_t a_off, size_t lda,
                             uint32_t ta, id<MTLBuffer> b_buf, size_t b_off,
                             size_t ldb, uint32_t tb, id<MTLBuffer> c_buf,
                             size_t c_off, size_t ldc, size_t m, size_t n,
                             size_t k, uint32_t row_base, uint32_t col_base,
                             uint32_t tri_mode, id<MTLBuffer> status_buf)
{
    if (m == 0u || n == 0u || k == 0u) {
        return;
    }
    const uint32_t t64_m = (uint32_t)((m + 63u) / 64u);
    const uint32_t t64_n = (uint32_t)((n + 63u) / 64u);
    const uint32_t g64 = t64_m * t64_n;
    const int use32 = (tri_mode == 0u && g64 < 40u) ||
                      (tri_mode != 0u && g64 < 64u);
    const uint32_t tm = use32 ? (uint32_t)((m + 31u) / 32u) : t64_m;
    const uint32_t tn = use32 ? (uint32_t)((n + 31u) / 32u) : t64_n;
    gpu_gemm_params p = {
        .m = (uint32_t)m,
        .n = (uint32_t)n,
        .k = (uint32_t)k,
        .lda = (uint32_t)lda,
        .ldb = (uint32_t)ldb,
        .ldc = (uint32_t)ldc,
        .tiles_m = tm,
        .tiles_n = tn,
        .row_base = row_base,
        .col_base = col_base,
        .ta = ta,
        .tb = tb,
        .tri_mode = tri_mode,
    };
    const uint32_t vidx = ta ? 2u : (tb ? 1u : 0u);
    [enc setComputePipelineState:use32 ? eng->gemm32_pso[vidx]
                                       : eng->gemm64_pso[vidx]];
    [enc setBuffer:a_buf offset:a_off atIndex:0];
    [enc setBuffer:b_buf offset:b_off atIndex:1];
    [enc setBuffer:c_buf offset:c_off atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc setBuffer:status_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tm * tn, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_scale(bm_gpu_lapack *eng, id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> b_buf, size_t b_off, size_t ldb,
                         size_t m, size_t n, float alpha)
{
    if (alpha == 1.0f || m == 0u || n == 0u) {
        return;
    }
    gpu_scale_params p = {(uint32_t)m, (uint32_t)n, (uint32_t)ldb, alpha};
    [enc setComputePipelineState:eng->scale_pso];
    [enc setBuffer:b_buf offset:b_off atIndex:0];
    [enc setBytes:&p length:sizeof p atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u, (m + 15u) / 16u, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

static void encode_trsm_rec(bm_gpu_lapack *eng,
                            id<MTLComputeCommandEncoder> enc,
                            bm_lapack_side side, bm_lapack_uplo uplo,
                            bm_lapack_trans trans, bm_lapack_diag diag,
                            size_t m, size_t n, id<MTLBuffer> a_buf,
                            size_t a_off, size_t lda, id<MTLBuffer> b_buf,
                            size_t b_off, size_t ldb, id<MTLBuffer> status_buf)
{
    if (m == 0u || n == 0u) {
        return;
    }
    if (side == BM_LAPACK_LEFT) {
        if (m <= 64u) {
            gpu_trsm_params p = {(uint32_t)m,    (uint32_t)n,
                                 (uint32_t)lda,  (uint32_t)ldb,
                                 (uint32_t)uplo, (uint32_t)trans,
                                 (uint32_t)diag};
            const int use64 = (m > 32u);
            [enc setComputePipelineState:use64 ? eng->trsm_l128_pso
                                               : eng->trsm_l32_pso];
            [enc setBuffer:a_buf offset:a_off atIndex:0];
            [enc setBuffer:b_buf offset:b_off atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc setBuffer:status_buf offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n + 63u) / 64u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(use64 ? 128 : 64, 1, 1)];
            return;
        }
        size_t m1 = m / 2u;
        if (m >= 128u) {
            m1 = (m1 + 63u) & ~(size_t)63u;
            if (m1 >= m) {
                m1 = (m / 2u) & ~(size_t)63u;
            }
        } else {
            m1 = (m1 + 31u) & ~(size_t)31u;
            if (m1 >= m) {
                m1 = m / 2u;
            }
        }
        const size_t m2 = m - m1;
        const int fwd = (uplo == BM_LAPACK_LOWER) ==
                        (trans == BM_LAPACK_NO_TRANS);
        const uint32_t ta = trans == BM_LAPACK_TRANS ? 1u : 0u;
        const size_t a22_off = a_off + (m1 * lda + m1) * sizeof(float);
        const size_t b2_off = b_off + (m1 * ldb) * sizeof(float);
        if (fwd) {
            encode_trsm_rec(eng, enc, side, uplo, trans, diag, m1, n, a_buf,
                            a_off, lda, b_buf, b_off, ldb, status_buf);
            const size_t aoff =
                a_off + (ta ? m1 : m1 * lda) * sizeof(float);
            encode_gemm_syrk(eng, enc, a_buf, aoff, lda, ta, b_buf, b_off, ldb,
                             0u, b_buf, b2_off, ldb, m2, n, m1, 0u, 0u, 0u,
                             status_buf);
            encode_trsm_rec(eng, enc, side, uplo, trans, diag, m2, n, a_buf,
                            a22_off, lda, b_buf, b2_off, ldb, status_buf);
        } else {
            encode_trsm_rec(eng, enc, side, uplo, trans, diag, m2, n, a_buf,
                            a22_off, lda, b_buf, b2_off, ldb, status_buf);
            const size_t aoff =
                a_off + (ta ? m1 * lda : m1) * sizeof(float);
            encode_gemm_syrk(eng, enc, a_buf, aoff, lda, ta, b_buf, b2_off, ldb,
                             0u, b_buf, b_off, ldb, m1, n, m2, 0u, 0u, 0u,
                             status_buf);
            encode_trsm_rec(eng, enc, side, uplo, trans, diag, m1, n, a_buf,
                            a_off, lda, b_buf, b_off, ldb, status_buf);
        }
    } else {
        if (n <= 32u) {
            gpu_trsm_params p = {(uint32_t)m,    (uint32_t)n,
                                 (uint32_t)lda,  (uint32_t)ldb,
                                 (uint32_t)uplo, (uint32_t)trans,
                                 (uint32_t)diag};
            [enc setComputePipelineState:eng->trsm_r32_pso];
            [enc setBuffer:a_buf offset:a_off atIndex:0];
            [enc setBuffer:b_buf offset:b_off atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc setBuffer:status_buf offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((m + 31u) / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        size_t n1 = n / 2u;
        if (n >= 64u) {
            n1 = (n1 + 31u) & ~(size_t)31u;
            if (n1 >= n) {
                n1 = n / 2u;
            }
        }
        const size_t n2 = n - n1;
        const int fwd = (uplo == BM_LAPACK_UPPER) ==
                        (trans == BM_LAPACK_NO_TRANS);
        const uint32_t tb = trans == BM_LAPACK_TRANS ? 1u : 0u;
        const size_t a22_off = a_off + (n1 * lda + n1) * sizeof(float);
        const size_t b2_off = b_off + n1 * sizeof(float);
        if (fwd) {
            encode_trsm_rec(eng, enc, side, uplo, trans, diag, m, n1, a_buf,
                            a_off, lda, b_buf, b_off, ldb, status_buf);
            const size_t aoff =
                a_off + (tb ? n1 * lda : n1) * sizeof(float);
            encode_gemm_syrk(eng, enc, b_buf, b_off, ldb, 0u, a_buf, aoff, lda,
                             tb, b_buf, b2_off, ldb, m, n2, n1, 0u, 0u, 0u,
                             status_buf);
            encode_trsm_rec(eng, enc, side, uplo, trans, diag, m, n2, a_buf,
                            a22_off, lda, b_buf, b2_off, ldb, status_buf);
        } else {
            encode_trsm_rec(eng, enc, side, uplo, trans, diag, m, n2, a_buf,
                            a22_off, lda, b_buf, b2_off, ldb, status_buf);
            const size_t aoff =
                a_off + (tb ? n1 : n1 * lda) * sizeof(float);
            encode_gemm_syrk(eng, enc, b_buf, b2_off, ldb, 0u, a_buf, aoff, lda,
                             tb, b_buf, b_off, ldb, m, n1, n2, 0u, 0u, 0u,
                             status_buf);
            encode_trsm_rec(eng, enc, side, uplo, trans, diag, m, n1, a_buf,
                            a_off, lda, b_buf, b_off, ldb, status_buf);
        }
    }
}

static void encode_laswp(bm_gpu_lapack *eng, id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> a_buf, size_t a_off, size_t lda,
                         id<MTLBuffer> ipiv_buf, size_t c0, size_t c1,
                         size_t k1, size_t k2, int rev)
{
    if (c0 >= c1 || k1 >= k2) {
        return;
    }
    const size_t ncols = c1 - c0;
    gpu_laswp_params p = {(uint32_t)lda, (uint32_t)c0, (uint32_t)c1,
                          (uint32_t)k1,  (uint32_t)k2, (uint32_t)(rev ? 1 : 0)};
    [enc setComputePipelineState:eng->laswp_pso];
    [enc setBuffer:a_buf offset:a_off atIndex:0];
    [enc setBuffer:ipiv_buf offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((ncols + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// ---------------------------------------------------------------------------
// Public API: STRSM (encode & run across GPU / CPU / HETERO / AUTO)
// ---------------------------------------------------------------------------

static bm_status validate_gpu_trsm(bm_gpu_lapack *eng, bm_lapack_side side,
                                   bm_lapack_uplo uplo, bm_lapack_trans trans,
                                   bm_lapack_diag diag, size_t m, size_t n,
                                   id<MTLBuffer> a_buf, size_t a_off,
                                   size_t lda, id<MTLBuffer> b_buf,
                                   size_t b_off, size_t ldb)
{
    if (eng == NULL ||
        (side != BM_LAPACK_LEFT && side != BM_LAPACK_RIGHT) ||
        (uplo != BM_LAPACK_LOWER && uplo != BM_LAPACK_UPPER) ||
        (trans != BM_LAPACK_NO_TRANS && trans != BM_LAPACK_TRANS) ||
        (diag != BM_LAPACK_NON_UNIT && diag != BM_LAPACK_UNIT)) {
        return BM_ERR_ARG;
    }
    const size_t adim = (side == BM_LAPACK_LEFT) ? m : n;
    if (!check_mat_buf(a_buf, a_off, adim, adim, lda) ||
        !check_mat_buf(b_buf, b_off, m, n, ldb)) {
        return BM_ERR_ARG;
    }
    if (m > UINT32_MAX || n > UINT32_MAX || lda > UINT32_MAX ||
        ldb > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gpu_lapack_strsm_encode(bm_gpu_lapack *eng, void *command_buffer,
                                     bm_lapack_side side, bm_lapack_uplo uplo,
                                     bm_lapack_trans trans,
                                     bm_lapack_diag diag, size_t m, size_t n,
                                     float alpha, void *a_buf, size_t a_off,
                                     size_t lda, void *b_buf, size_t b_off,
                                     size_t ldb)
{
    if (command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        bm_status st = validate_gpu_trsm(eng, side, uplo, trans, diag, m, n, ab,
                                         a_off, lda, bb, b_off, ldb);
        if (st != BM_OK || m == 0u || n == 0u) {
            return st;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_scale(eng, enc, bb, b_off, ldb, m, n, alpha);
        if (alpha != 0.0f) {
            encode_trsm_rec(eng, enc, side, uplo, trans, diag, m, n, ab, a_off,
                            lda, bb, b_off, ldb, eng->zero_status);
        }
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_lapack_strsm(bm_gpu_lapack *eng, bm_lapack_side side,
                              bm_lapack_uplo uplo, bm_lapack_trans trans,
                              bm_lapack_diag diag, size_t m, size_t n,
                              float alpha, void *a_buf, size_t a_off,
                              size_t lda, void *b_buf, size_t b_off, size_t ldb)
{
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        bm_status st = validate_gpu_trsm(eng, side, uplo, trans, diag, m, n, ab,
                                         a_off, lda, bb, b_off, ldb);
        if (st != BM_OK || m == 0u || n == 0u) {
            return st;
        }

        const int priv = is_buf_private(ab) || is_buf_private(bb);
        bm_lapack_exec mode = eng->exec;
        if (priv) {
            if (mode == BM_LAPACK_CPU || mode == BM_LAPACK_HETERO) {
                return BM_ERR_ARG;
            }
            mode = BM_LAPACK_GPU;
        }
        if (mode == BM_LAPACK_CPU) {
            const float *ap = (const float *)((const uint8_t *)ab.contents +
                                              a_off);
            float *bp = (float *)((uint8_t *)bb.contents + b_off);
            return bm_cpu_strsm(side, uplo, trans, diag, m, n, alpha, ap, lda,
                                bp, ldb, 0u);
        }

        const size_t rhs = (side == BM_LAPACK_LEFT) ? n : m;
        const size_t sdim = (side == BM_LAPACK_LEFT) ? m : n;
        const double flops = (double)sdim * (double)sdim * (double)rhs;
        if (mode == BM_LAPACK_AUTO) {
            // The GPU solve is a blocked recursion whose only parallelism is
            // the right-hand side: each leaf dispatches one 64-column
            // threadgroup, so a narrow B or a small triangular factor leaves
            // the GPU idle while the CPU's NEON threads walk the same
            // recursion 2-4x faster. Measured on this box: 9216x1 CPU 5.6 ms
            // against GPU 14.0, 2048x256 1.6 against 3.5, 4096x256 3.9 against
            // 6.8, 1024x2048 1.7 against 2.5, 256x4096 0.45 against 1.63, and
            // 4096x64 1.7 against 6.4. Above 4.5e9 multiply-adds with at most
            // 2048 right-hand sides the split pays instead: 2048x4096 costs
            // 4.9 ms against the plain GPU's 7.9, 1024x4096 2.8 against 3.2
            // and 8192x1024 19.3 against 22.3. The one band the CPU does not
            // win outright is 256-2048 columns against a factor wider than
            // 2048 (4096x256: CPU 3.9 ms in one take, 6.8 in another, against
            // a 6.4-6.8 GPU), so that band keeps the shipped GPU/HETERO
            // choice instead of following the CPU's best case.
            const int small =
                sdim <= 512u ||
                (rhs <= 2048u && flops <= 4.5e9 &&
                 (rhs <= 64u || sdim <= 2048u));
            if (small) {
                const float *ap =
                    (const float *)((const uint8_t *)ab.contents + a_off);
                float *bp = (float *)((uint8_t *)bb.contents + b_off);
                return bm_cpu_strsm(side, uplo, trans, diag, m, n, alpha, ap,
                                    lda, bp, ldb, 0u);
            }
            mode = (rhs >= 256u) ? BM_LAPACK_HETERO : BM_LAPACK_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        if (mode == BM_LAPACK_HETERO && alpha != 0.0f && rhs >= 256u &&
            flops >= 5.0e8) {
            const double gf =
                eng->forced_split > 0.0f ? (double)eng->forced_split : 0.68;
            size_t gpu_rhs = (size_t)llround((double)rhs * gf);
            gpu_rhs = (gpu_rhs + 31u) & ~(size_t)31u;
            if (gpu_rhs > 0u && gpu_rhs < rhs) {
                const size_t cpu_rhs = rhs - gpu_rhs;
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
                if (side == BM_LAPACK_LEFT) {
                    encode_scale(eng, enc, bb, b_off, ldb, m, gpu_rhs, alpha);
                    encode_trsm_rec(eng, enc, side, uplo, trans, diag, m,
                                    gpu_rhs, ab, a_off, lda, bb, b_off, ldb,
                                    eng->zero_status);
                } else {
                    encode_scale(eng, enc, bb, b_off, ldb, gpu_rhs, n, alpha);
                    encode_trsm_rec(eng, enc, side, uplo, trans, diag, gpu_rhs,
                                    n, ab, a_off, lda, bb, b_off, ldb,
                                    eng->zero_status);
                }
                [enc endEncoding];
                const uint64_t sig = commit_with_event(eng, cb);

                const float *ap =
                    (const float *)((const uint8_t *)ab.contents + a_off);
                float *bp = (float *)((uint8_t *)bb.contents + b_off);
                bm_status cst;
                if (side == BM_LAPACK_LEFT) {
                    cst = bm_cpu_strsm(side, uplo, trans, diag, m, cpu_rhs,
                                       alpha, ap, lda, bp + gpu_rhs, ldb, 0u);
                } else {
                    cst = bm_cpu_strsm(side, uplo, trans, diag, cpu_rhs, n,
                                       alpha, ap, lda, bp + gpu_rhs * ldb, ldb,
                                       0u);
                }
                bm_status gst = wait_event_spin(eng, cb, sig);
                pthread_mutex_unlock(&eng->lock);
                return cst != BM_OK ? cst : gst;
            }
        }

        // Pure Metal GPU path (single CB + shared event spin-wait).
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
        encode_scale(eng, enc, bb, b_off, ldb, m, n, alpha);
        if (alpha != 0.0f) {
            encode_trsm_rec(eng, enc, side, uplo, trans, diag, m, n, ab, a_off,
                            lda, bb, b_off, ldb, eng->zero_status);
        }
        [enc endEncoding];
        const uint64_t sig = commit_with_event(eng, cb);
        st = wait_event_spin(eng, cb, sig);
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public API: SPOTRF & SPOTRS (Pure GPU + Whole-Machine Lookahead Hetero)
// ---------------------------------------------------------------------------

static bm_status spotrf_pure_gpu(bm_gpu_lapack *eng, bm_lapack_uplo uplo,
                                 size_t n, id<MTLBuffer> ab, size_t a_off,
                                 size_t lda, int32_t *info)
{
    *(int32_t *)eng->status_buf.contents = 0;
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const size_t nb = n <= 256u ? 32u : 64u;
    for (size_t k = 0u; k < n; k += nb) {
        const size_t jb = n - k < nb ? n - k : nb;
        const size_t diag_off = a_off + (k * lda + k) * sizeof(float);
        gpu_potf2_params pp = {(uint32_t)jb, (uint32_t)lda, (uint32_t)uplo,
                               (uint32_t)k};
        [enc setComputePipelineState:eng->potf2_pso];
        [enc setBuffer:ab offset:diag_off atIndex:0];
        [enc setBytes:&pp length:sizeof pp atIndex:1];
        [enc setBuffer:eng->status_buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        if (k + jb < n) {
            const size_t rem = n - (k + jb);
            const size_t a22_off =
                a_off + ((k + jb) * lda + (k + jb)) * sizeof(float);
            if (uplo == BM_LAPACK_LOWER) {
                const size_t l21_off =
                    a_off + ((k + jb) * lda + k) * sizeof(float);
                encode_trsm_rec(eng, enc, BM_LAPACK_RIGHT, BM_LAPACK_LOWER,
                                BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, rem, jb,
                                ab, diag_off, lda, ab, l21_off, lda,
                                eng->status_buf);
                encode_gemm_syrk(eng, enc, ab, l21_off, lda, 0u, ab, l21_off,
                                 lda, 1u, ab, a22_off, lda, rem, rem, jb, 0u,
                                 0u, 1u, eng->status_buf);
            } else {
                const size_t u12_off =
                    a_off + (k * lda + (k + jb)) * sizeof(float);
                encode_trsm_rec(eng, enc, BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, jb, rem,
                                ab, diag_off, lda, ab, u12_off, lda,
                                eng->status_buf);
                encode_gemm_syrk(eng, enc, ab, u12_off, lda, 1u, ab, u12_off,
                                 lda, 0u, ab, a22_off, lda, rem, rem, jb, 0u,
                                 0u, 2u, eng->status_buf);
            }
        }
    }
    [enc endEncoding];
    const uint64_t sig = commit_with_event(eng, cb);
    bm_status st = wait_event_spin(eng, cb, sig);
    if (st == BM_OK && info != NULL) {
        *info = *(const int32_t *)eng->status_buf.contents;
    }
    return st;
}

// Whole-machine zero-copy Unified-Memory Cholesky with CPU lookahead +
// concurrent Metal GPU + CPU SME2 split trailing SYRK.
static bm_status spotrf_hetero(bm_gpu_lapack *eng, bm_lapack_uplo uplo,
                               size_t n, id<MTLBuffer> ab, size_t a_off,
                               size_t lda, int32_t *info)
{
    float *a = (float *)((uint8_t *)ab.contents + a_off);
    int32_t local_info = 0;

    if (n <= LAPACK_HETERO_TAIL_POTRF) {
        bm_status st = bm_cpu_spotrf(uplo, n, a, lda, &local_info, 0u);
        if (info != NULL) {
            *info = local_info;
        }
        return st;
    }

    const size_t nb = n <= 1024u ? 128u : (n <= 2048u ? 192u : (n <= 4096u ? 256u : 320u));
    size_t k = 0u;
    size_t jb = n < nb ? n : nb;

    // Step 0: CPU factors initial panel 0.
    bm_status st =
        bm_cpu_lapack_panel_spotrf(uplo, n, jb, a, lda, 0u, &local_info);
    if (st != BM_OK || local_info != 0) {
        if (info != NULL) {
            *info = local_info;
        }
        return st;
    }

    while (k + jb < n) {
        const size_t rem = n - (k + jb);
        const size_t k_next = k + jb;
        float *a22 = a + k_next * lda + k_next;
        const float *panel =
            (uplo == BM_LAPACK_LOWER) ? (a + k_next * lda + k)
                                      : (a + k * lda + k_next);

        if (rem <= LAPACK_HETERO_TAIL_POTRF) {
            st = bm_cpu_lapack_syrk_f32_range(uplo, rem, jb, panel, lda, a22,
                                              lda, 0u, rem, 0u, rem);
            if (st != BM_OK) {
                break;
            }
            int32_t sub_info = 0;
            st = bm_cpu_spotrf(uplo, rem, a22, lda, &sub_info, 0u);
            if (sub_info != 0) {
                local_info = (int32_t)k_next + sub_info;
            }
            break;
        }

        const size_t jb_next = rem < nb ? rem : nb;
        const size_t rest = rem - jb_next;

        // Compute GPU share of the remaining rest x rest triangle, accounting
        // for CPU's lookahead panel update + panel factorization work.
        double target_gf = eng->forced_split > 0.0f ? (double)eng->forced_split
                                                    : eng->auto_gpu_frac;
        if (target_gf < 0.35) {
            target_gf = 0.35;
        }
        if (target_gf > 0.96) {
            target_gf = 0.96;
        }
        // CPU lookahead cost relative to rest^2/2 triangle area:
        const double tri_area = 0.5 * (double)rest * (double)rest;
        const double panel_work =
            1.35 * (double)rem * (double)jb_next; // update + panel factor
        double total_work = tri_area + panel_work;
        double gpu_work = total_work * target_gf;
        double gpu_rest_frac = gpu_work / (tri_area > 1.0 ? tri_area : 1.0);
        if (gpu_rest_frac > 0.98) {
            gpu_rest_frac = 1.0;
        }
        if (gpu_rest_frac < 0.25) {
            gpu_rest_frac = 0.25;
        }

        const size_t a22_off =
            a_off + (k_next * lda + k_next) * sizeof(float);
        const size_t panel_off =
            (uplo == BM_LAPACK_LOWER)
                ? (a_off + (k_next * lda + k) * sizeof(float))
                : (a_off + (k * lda + k_next) * sizeof(float));

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            st = BM_ERR_METAL;
            break;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            st = BM_ERR_METAL;
            break;
        }

        size_t cpu_r0 = 0u, cpu_r1 = 0u;
        if (uplo == BM_LAPACK_LOWER) {
            // GPU gets bottom trapezoid [r_split, rem) x [jb_next, rem).
            size_t cpu_tri_rows =
                (size_t)llround((double)rest * sqrt(1.0 - gpu_rest_frac));
            cpu_tri_rows = (cpu_tri_rows + 31u) & ~(size_t)63u;
            if (cpu_tri_rows > rest) {
                cpu_tri_rows = rest;
            }
            size_t r_split = jb_next + cpu_tri_rows;
            if (r_split >= rem) {
                r_split = (rem > 64u ? (rem - 64u) : jb_next) & ~(size_t)31u;
                if (r_split < jb_next) {
                    r_split = jb_next;
                }
            }
            const size_t gpu_rows = rem - r_split;
            // A_gpu = L21[r_split..rem, 0..jb), B_gpu = L21[jb_next..rem, 0..jb)^T
            const size_t ga_off = panel_off + (r_split * lda) * sizeof(float);
            const size_t gb_off = panel_off + (jb_next * lda) * sizeof(float);
            const size_t gc_off =
                a22_off + (r_split * lda + jb_next) * sizeof(float);
            encode_gemm_syrk(eng, enc, ab, ga_off, lda, 0u, ab, gb_off, lda, 1u,
                             ab, gc_off, lda, gpu_rows, rest, jb,
                             (uint32_t)r_split, (uint32_t)jb_next, 1u,
                             eng->zero_status);
            cpu_r0 = jb_next;
            cpu_r1 = r_split;
        } else {
            // UPPER: GPU gets top trapezoid [jb_next, r_split) x [jb_next, rem).
            // r_split must stay 32-aligned so CPU's syrk_f32_range starts on
            // a clean NR32 block boundary.
            size_t cpu_tri_rows =
                (size_t)llround((double)rest * sqrt(1.0 - gpu_rest_frac));
            cpu_tri_rows = (cpu_tri_rows + 31u) & ~(size_t)63u;
            if (cpu_tri_rows > rest) {
                cpu_tri_rows = rest;
            }
            size_t r_split = (rem - cpu_tri_rows + 31u) & ~(size_t)31u;
            if (r_split <= jb_next) {
                r_split = jb_next + (rest >= 64u ? 64u : rest);
            }
            if (r_split > rem) {
                r_split = rem;
            }
            const size_t gpu_rows = r_split - jb_next;
            // A_gpu = U12[0..jb, jb_next..r_split)^T, B_gpu = U12[0..jb, jb_next..rem)
            const size_t ga_off = panel_off + jb_next * sizeof(float);
            const size_t gb_off = panel_off + jb_next * sizeof(float);
            const size_t gc_off =
                a22_off + (jb_next * lda + jb_next) * sizeof(float);
            encode_gemm_syrk(eng, enc, ab, ga_off, lda, 1u, ab, gb_off, lda, 0u,
                             ab, gc_off, lda, gpu_rows, rest, jb,
                             (uint32_t)jb_next, (uint32_t)jb_next, 2u,
                             eng->zero_status);
            cpu_r0 = r_split;
            cpu_r1 = rem;
        }
        [enc endEncoding];

        const uint64_t t_step0 = bm_cpu_now_ns();
        const uint64_t sig = commit_with_event(eng, cb);

        // Concurrent CPU work:
        // (1) Update next panel columns (LOWER) or rows (UPPER).
        int32_t next_info = 0;
        bm_status cst;
        if (uplo == BM_LAPACK_LOWER) {
            cst = bm_cpu_lapack_syrk_f32_range(BM_LAPACK_LOWER, rem, jb, panel,
                                               lda, a22, lda, 0u, rem, 0u,
                                               jb_next);
        } else {
            cst = bm_cpu_lapack_syrk_f32_range(BM_LAPACK_UPPER, rem, jb, panel,
                                               lda, a22, lda, 0u, jb_next, 0u,
                                               rem);
        }
        // (2) Immediately factor next panel k+1 while GPU runs!
        if (cst == BM_OK) {
            cst = bm_cpu_lapack_panel_spotrf(uplo, rem, jb_next, a22, lda,
                                             k_next, &next_info);
        }
        // (3) Help with CPU's disjoint sub-triangle of A22_rest!
        if (cst == BM_OK && next_info == 0 && cpu_r0 < cpu_r1) {
            cst = bm_cpu_lapack_syrk_f32_range(uplo, rem, jb, panel, lda, a22,
                                               lda, cpu_r0, cpu_r1, cpu_r0,
                                               cpu_r1);
        }
        const uint64_t cpu_ns = bm_cpu_now_ns() - t_step0;

        bm_status gst = wait_event_spin(eng, cb, sig);
        const uint64_t wall_ns = bm_cpu_now_ns() - t_step0;

        // Gentle closed-loop split calibration on large steps.
        if (eng->forced_split <= 0.0f && rest >= 1024u && wall_ns > 200000ull) {
            if (cpu_ns + 50000ull < wall_ns) {
                // GPU was the bottleneck -> give CPU slightly more work.
                eng->auto_gpu_frac =
                    eng->auto_gpu_frac * 0.85 + (eng->auto_gpu_frac - 0.04) * 0.15;
            } else if (cpu_ns >= wall_ns - 20000ull) {
                // CPU was the bottleneck -> give GPU slightly more work.
                eng->auto_gpu_frac =
                    eng->auto_gpu_frac * 0.85 + (eng->auto_gpu_frac + 0.04) * 0.15;
            }
            if (eng->auto_gpu_frac < 0.55) {
                eng->auto_gpu_frac = 0.55;
            }
            if (eng->auto_gpu_frac > 0.88) {
                eng->auto_gpu_frac = 0.88;
            }
        }

        if (cst != BM_OK) {
            st = cst;
            break;
        }
        if (gst != BM_OK) {
            st = gst;
            break;
        }
        if (next_info != 0) {
            local_info = next_info;
            break;
        }

        k = k_next;
        jb = jb_next;
    }

    if (info != NULL) {
        *info = local_info;
    }
    return st;
}

bm_status bm_gpu_lapack_spotrf(bm_gpu_lapack *eng, bm_lapack_uplo uplo,
                               size_t n, void *a_buf, size_t a_off, size_t lda,
                               int32_t *info)
{
    if (eng == NULL || (uplo != BM_LAPACK_LOWER && uplo != BM_LAPACK_UPPER)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        if (!check_mat_buf(ab, a_off, n, n, lda)) {
            return BM_ERR_ARG;
        }
        if (n > UINT32_MAX || lda > UINT32_MAX) {
            return BM_ERR_RANGE;
        }
        if (n == 0u) {
            if (info != NULL) {
                *info = 0;
            }
            return BM_OK;
        }
        const int priv = is_buf_private(ab);
        bm_lapack_exec mode = eng->exec;
        if (priv) {
            if (mode == BM_LAPACK_CPU || mode == BM_LAPACK_HETERO) {
                return BM_ERR_ARG;
            }
            mode = BM_LAPACK_GPU;
        }
        if (mode == BM_LAPACK_CPU) {
            float *ap = (float *)((uint8_t *)ab.contents + a_off);
            return bm_cpu_spotrf(uplo, n, ap, lda, info, 0u);
        }
        pthread_mutex_lock(&eng->lock);
        bm_status st;
        if (mode == BM_LAPACK_GPU) {
            st = spotrf_pure_gpu(eng, uplo, n, ab, a_off, lda, info);
        } else {
            st = spotrf_hetero(eng, uplo, n, ab, a_off, lda, info);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_lapack_spotrs(bm_gpu_lapack *eng, bm_lapack_uplo uplo,
                               size_t n, size_t nrhs, void *a_buf,
                               size_t a_off, size_t lda, void *b_buf,
                               size_t b_off, size_t ldb)
{
    if (eng == NULL || (uplo != BM_LAPACK_LOWER && uplo != BM_LAPACK_UPPER)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        if (!check_mat_buf(ab, a_off, n, n, lda) ||
            !check_mat_buf(bb, b_off, n, nrhs, ldb)) {
            return BM_ERR_ARG;
        }
        if (n > UINT32_MAX || nrhs > UINT32_MAX || lda > UINT32_MAX ||
            ldb > UINT32_MAX) {
            return BM_ERR_RANGE;
        }
        if (n == 0u || nrhs == 0u) {
            return BM_OK;
        }
        const int priv = is_buf_private(ab) || is_buf_private(bb);
        bm_lapack_exec mode = eng->exec;
        if (priv) {
            if (mode == BM_LAPACK_CPU || mode == BM_LAPACK_HETERO) {
                return BM_ERR_ARG;
            }
            mode = BM_LAPACK_GPU;
        }
        if (mode == BM_LAPACK_GPU) {
            pthread_mutex_lock(&eng->lock);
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
            if (uplo == BM_LAPACK_LOWER) {
                encode_trsm_rec(eng, enc, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n, nrhs,
                                ab, a_off, lda, bb, b_off, ldb,
                                eng->zero_status);
                encode_trsm_rec(eng, enc, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, n, nrhs,
                                ab, a_off, lda, bb, b_off, ldb,
                                eng->zero_status);
            } else {
                encode_trsm_rec(eng, enc, BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, n, nrhs,
                                ab, a_off, lda, bb, b_off, ldb,
                                eng->zero_status);
                encode_trsm_rec(eng, enc, BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n, nrhs,
                                ab, a_off, lda, bb, b_off, ldb,
                                eng->zero_status);
            }
            [enc endEncoding];
            const uint64_t sig = commit_with_event(eng, cb);
            bm_status st = wait_event_spin(eng, cb, sig);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        bm_status st;
        if (uplo == BM_LAPACK_LOWER) {
            st = bm_gpu_lapack_strsm(eng, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                     BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n,
                                     nrhs, 1.0f, a_buf, a_off, lda, b_buf,
                                     b_off, ldb);
            if (st == BM_OK) {
                st = bm_gpu_lapack_strsm(eng, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                         BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, n,
                                         nrhs, 1.0f, a_buf, a_off, lda, b_buf,
                                         b_off, ldb);
            }
        } else {
            st = bm_gpu_lapack_strsm(eng, BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                     BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, n,
                                     nrhs, 1.0f, a_buf, a_off, lda, b_buf,
                                     b_off, ldb);
            if (st == BM_OK) {
                st = bm_gpu_lapack_strsm(eng, BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                         BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT,
                                         n, nrhs, 1.0f, a_buf, a_off, lda,
                                         b_buf, b_off, ldb);
            }
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public API: SGETRF & SGETRS (Pure GPU + Whole-Machine Lookahead Hetero)
// ---------------------------------------------------------------------------

static bm_status sgetrf_pure_gpu(bm_gpu_lapack *eng, size_t m, size_t n,
                                 id<MTLBuffer> ab, size_t a_off, size_t lda,
                                 int32_t *ipiv, int32_t *info)
{
    const size_t k_max = m < n ? m : n;
    bm_status st = ensure_ipiv_buf(eng, k_max);
    if (st != BM_OK) {
        return st;
    }
    *(int32_t *)eng->status_buf.contents = 0;

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    const size_t nb = 32u;
    for (size_t k = 0u; k < k_max; k += nb) {
        const size_t jb = k_max - k < nb ? k_max - k : nb;
        for (size_t j = 0u; j < jb; j++) {
            const size_t col = k + j;
            gpu_piv_params pp = {(uint32_t)m, (uint32_t)lda, (uint32_t)col,
                                 (uint32_t)k, (uint32_t)jb};
            [enc setComputePipelineState:eng->lu_piv_pso];
            [enc setBuffer:ab offset:a_off atIndex:0];
            [enc setBuffer:eng->ipiv_buf offset:0 atIndex:1];
            [enc setBuffer:eng->status_buf offset:0 atIndex:2];
            [enc setBytes:&pp length:sizeof pp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:eng->lu_swap_pso];
            [enc setBuffer:ab offset:a_off atIndex:0];
            [enc setBuffer:eng->ipiv_buf offset:0 atIndex:1];
            [enc setBytes:&pp length:sizeof pp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(jb, 1, 1)];

            if (col + 1u < m) {
                const size_t rem_r = m - (col + 1u);
                [enc setComputePipelineState:eng->lu_step_pso];
                [enc setBuffer:ab offset:a_off atIndex:0];
                [enc setBytes:&pp length:sizeof pp atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake((rem_r + 127u) / 128u, 1,
                                                      1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        // Swap left columns [0, k) and right columns [k + jb, n).
        if (k > 0u) {
            encode_laswp(eng, enc, ab, a_off, lda, eng->ipiv_buf, 0u, k, k,
                         k + jb, 0);
        }
        if (k + jb < n) {
            const size_t rem_c = n - (k + jb);
            encode_laswp(eng, enc, ab, a_off, lda, eng->ipiv_buf, k + jb, n, k,
                         k + jb, 0);
            const size_t diag_off = a_off + (k * lda + k) * sizeof(float);
            const size_t u12_off = a_off + (k * lda + (k + jb)) * sizeof(float);
            encode_trsm_rec(eng, enc, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                            BM_LAPACK_NO_TRANS, BM_LAPACK_UNIT, jb, rem_c, ab,
                            diag_off, lda, ab, u12_off, lda, eng->zero_status);
            if (k + jb < m) {
                const size_t rem_r = m - (k + jb);
                const size_t l21_off =
                    a_off + ((k + jb) * lda + k) * sizeof(float);
                const size_t a22_off =
                    a_off + ((k + jb) * lda + (k + jb)) * sizeof(float);
                encode_gemm_syrk(eng, enc, ab, l21_off, lda, 0u, ab, u12_off,
                                 lda, 0u, ab, a22_off, lda, rem_r, rem_c, jb,
                                 0u, 0u, 0u, eng->zero_status);
            }
        }
    }

    [enc endEncoding];
    const uint64_t sig = commit_with_event(eng, cb);
    st = wait_event_spin(eng, cb, sig);
    if (st == BM_OK) {
        memcpy(ipiv, eng->ipiv_buf.contents, k_max * sizeof(int32_t));
        if (info != NULL) {
            *info = *(const int32_t *)eng->status_buf.contents;
        }
    }
    return st;
}

static bm_status sgetrf_hetero(bm_gpu_lapack *eng, size_t m, size_t n,
                               id<MTLBuffer> ab, size_t a_off, size_t lda,
                               int32_t *ipiv, int32_t *info)
{
    float *a = (float *)((uint8_t *)ab.contents + a_off);
    const size_t k_max = m < n ? m : n;
    int32_t local_info = 0;

    if (k_max <= LAPACK_HETERO_TAIL_GETRF) {
        bm_status st = bm_cpu_sgetrf(m, n, a, lda, ipiv, &local_info, 0u);
        if (info != NULL) {
            *info = local_info;
        }
        return st;
    }

    const size_t nb = k_max <= 1024u ? 128u : (k_max <= 2048u ? 192u : 256u);
    const size_t max_p = (k_max + nb - 1u) / nb + 2u;
    size_t *p_starts = (size_t *)malloc(max_p * 2u * sizeof(size_t));
    if (p_starts == NULL) {
        return BM_ERR_MEMORY;
    }
    size_t *p_ends = p_starts + max_p;
    size_t npanels = 0u;

    size_t k = 0u;
    size_t jb = k_max < nb ? k_max : nb;

    // Step 0: CPU factors initial panel 0.
    bm_status st = bm_cpu_lapack_panel_sgetrf(m, jb, a, lda, 0u, ipiv,
                                              &local_info);
    while (st == BM_OK && k < k_max) {
        p_starts[npanels] = k;
        p_ends[npanels] = k + jb;
        npanels++;

        const size_t k_next = k + jb;
        if (k_next >= n) {
            break;
        }
        const size_t rem_c = n - k_next;
        // Apply right swaps and compute U12 = L11^{-1} * A12.
        bm_cpu_lapack_laswp_f32(a, lda, k_next, n, k, k_next, ipiv, 0);
        st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                          BM_LAPACK_UNIT, jb, rem_c, 1.0f, a + k * lda + k, lda,
                          a + k * lda + k_next, lda, 0u);
        if (st != BM_OK || k_next >= m) {
            break;
        }

        const size_t rem_r = m - k_next;
        const size_t rem_k = k_max - k_next;
        float *l21 = a + k_next * lda + k;
        float *u12 = a + k * lda + k_next;
        float *a22 = a + k_next * lda + k_next;

        if (rem_k <= LAPACK_HETERO_TAIL_GETRF) {
            st = bm_cpu_lapack_gemm_f32_sub(rem_r, rem_c, jb, l21, lda, 0, u12,
                                            lda, 0, a22, lda);
            if (st != BM_OK) {
                break;
            }
            int32_t sub_info = 0;
            st = bm_cpu_sgetrf(rem_r, rem_c, a22, lda, ipiv + k_next, &sub_info,
                               0u);
            if (st == BM_OK) {
                for (size_t i = 0u; i < rem_k; i++) {
                    ipiv[k_next + i] += (int32_t)k_next;
                }
                if (local_info == 0 && sub_info != 0) {
                    local_info = (int32_t)k_next + sub_info;
                }
            }
            break;
        }

        const size_t jb_next = rem_k < nb ? rem_k : nb;
        const size_t rest_c = rem_c - jb_next;

        double target_gf = eng->forced_split > 0.0f ? (double)eng->forced_split
                                                    : eng->auto_gpu_frac_lu;
        if (target_gf < 0.35) {
            target_gf = 0.35;
        }
        if (target_gf > 1.0) {
            target_gf = 1.0;
        }
        // Account for CPU's lookahead next-panel GEMM + panel GETF2 work.
        const double rest_work = (double)rem_r * (double)rest_c;
        const double panel_work = 1.6 * (double)rem_r * (double)jb_next;
        double gpu_frac_rows =
            target_gf >= 0.98
                ? 1.0
                : ((rest_work + panel_work) * target_gf) /
                      (rest_work > 1.0 ? rest_work : 1.0);
        if (gpu_frac_rows > 0.97) {
            gpu_frac_rows = 1.0;
        }
        if (gpu_frac_rows < 0.25) {
            gpu_frac_rows = 0.25;
        }
        size_t gpu_rows = (size_t)llround((double)rem_r * gpu_frac_rows);
        gpu_rows = (gpu_rows + 31u) & ~(size_t)63u;
        if (gpu_rows > rem_r) {
            gpu_rows = rem_r;
        }
        if (gpu_rows == 0u && rem_r > 0u) {
            gpu_rows = rem_r < 64u ? rem_r : 64u;
        }

        // Launch GPU GEMM on A22[0..gpu_rows, jb_next..rem_c) (disjoint cols
        // from next panel [0..jb_next) and disjoint rows from CPU [gpu_rows..rem_r)!).
        const size_t l21_off = a_off + (k_next * lda + k) * sizeof(float);
        const size_t u12_rest_off =
            a_off + (k * lda + k_next + jb_next) * sizeof(float);
        const size_t a22_rest_off =
            a_off + (k_next * lda + k_next + jb_next) * sizeof(float);

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            st = BM_ERR_METAL;
            break;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            st = BM_ERR_METAL;
            break;
        }
        if (rest_c > 0u && gpu_rows > 0u) {
            encode_gemm_syrk(eng, enc, ab, l21_off, lda, 0u, ab, u12_rest_off,
                             lda, 0u, ab, a22_rest_off, lda, gpu_rows, rest_c,
                             jb, 0u, 0u, 0u, eng->zero_status);
        }
        [enc endEncoding];

        const uint64_t t_step0 = bm_cpu_now_ns();
        const uint64_t sig = commit_with_event(eng, cb);

        // Concurrent CPU work:
        // (1) Update next panel columns [0..jb_next) of A22.
        bm_status cst = bm_cpu_lapack_gemm_f32_sub(rem_r, jb_next, jb, l21, lda,
                                                   0, u12, lda, 0, a22, lda);
        // (2) Factor next panel k+1 immediately while GPU runs!
        if (cst == BM_OK) {
            cst = bm_cpu_lapack_panel_sgetrf(rem_r, jb_next, a22, lda, k_next,
                                             ipiv, &local_info);
        }
        // (3) Help with CPU's bottom rows [gpu_rows..rem_r) of A22_rest!
        if (cst == BM_OK && gpu_rows < rem_r && rest_c > 0u) {
            cst = bm_cpu_lapack_gemm_f32_sub(
                rem_r - gpu_rows, rest_c, jb, l21 + gpu_rows * lda, lda, 0,
                u12 + jb_next, lda, 0, a22 + gpu_rows * lda + jb_next, lda);
        }
        const uint64_t cpu_ns = bm_cpu_now_ns() - t_step0;

        bm_status gst = wait_event_spin(eng, cb, sig);
        const uint64_t wall_ns = bm_cpu_now_ns() - t_step0;

        if (eng->forced_split <= 0.0f && rest_c >= 1024u &&
            wall_ns > 250000ull) {
            if (cpu_ns + 50000ull < wall_ns) {
                eng->auto_gpu_frac_lu = eng->auto_gpu_frac_lu * 0.85 +
                                        (eng->auto_gpu_frac_lu - 0.04) * 0.15;
            } else if (cpu_ns >= wall_ns - 20000ull) {
                eng->auto_gpu_frac_lu = eng->auto_gpu_frac_lu * 0.85 +
                                        (eng->auto_gpu_frac_lu + 0.04) * 0.15;
            }
            if (eng->auto_gpu_frac_lu < 0.60) {
                eng->auto_gpu_frac_lu = 0.60;
            }
            if (eng->auto_gpu_frac_lu > 1.00) {
                eng->auto_gpu_frac_lu = 1.00;
            }
        }

        if (cst != BM_OK) {
            st = cst;
            break;
        }
        if (gst != BM_OK) {
            st = gst;
            break;
        }

        k = k_next;
        jb = jb_next;
    }

    // Apply deferred left-column swaps for every earlier panel [p_starts, p_ends).
    if (st == BM_OK) {
        for (size_t p = 0u; p < npanels; p++) {
            if (p_ends[p] < k_max) {
                bm_cpu_lapack_laswp_f32(a, lda, p_starts[p], p_ends[p],
                                        p_ends[p], k_max, ipiv, 0);
            }
        }
    }

    free(p_starts);
    if (info != NULL) {
        *info = local_info;
    }
    return st;
}

bm_status bm_gpu_lapack_sgetrf(bm_gpu_lapack *eng, size_t m, size_t n,
                               void *a_buf, size_t a_off, size_t lda,
                               int32_t *ipiv, int32_t *info)
{
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        if (!check_mat_buf(ab, a_off, m, n, lda)) {
            return BM_ERR_ARG;
        }
        const size_t k_max = m < n ? m : n;
        if (k_max > 0u && ipiv == NULL) {
            return BM_ERR_ARG;
        }
        if (m > UINT32_MAX || n > UINT32_MAX || lda > UINT32_MAX) {
            return BM_ERR_RANGE;
        }
        if (k_max == 0u) {
            if (info != NULL) {
                *info = 0;
            }
            return BM_OK;
        }
        const int priv = is_buf_private(ab);
        bm_lapack_exec mode = eng->exec;
        if (priv) {
            if (mode == BM_LAPACK_CPU || mode == BM_LAPACK_HETERO) {
                return BM_ERR_ARG;
            }
            mode = BM_LAPACK_GPU;
        }
        if (mode == BM_LAPACK_CPU) {
            float *ap = (float *)((uint8_t *)ab.contents + a_off);
            return bm_cpu_sgetrf(m, n, ap, lda, ipiv, info, 0u);
        }
        pthread_mutex_lock(&eng->lock);
        bm_status st;
        if (mode == BM_LAPACK_GPU) {
            st = sgetrf_pure_gpu(eng, m, n, ab, a_off, lda, ipiv, info);
        } else {
            st = sgetrf_hetero(eng, m, n, ab, a_off, lda, ipiv, info);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_lapack_sgetrs(bm_gpu_lapack *eng, bm_lapack_trans trans,
                               size_t n, size_t nrhs, void *a_buf,
                               size_t a_off, size_t lda, const int32_t *ipiv,
                               void *b_buf, size_t b_off, size_t ldb)
{
    if (eng == NULL ||
        (trans != BM_LAPACK_NO_TRANS && trans != BM_LAPACK_TRANS)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        if (!check_mat_buf(ab, a_off, n, n, lda) ||
            !check_mat_buf(bb, b_off, n, nrhs, ldb)) {
            return BM_ERR_ARG;
        }
        if (n > 0u && nrhs > 0u && ipiv == NULL) {
            return BM_ERR_ARG;
        }
        if (n > UINT32_MAX || nrhs > UINT32_MAX || lda > UINT32_MAX ||
            ldb > UINT32_MAX) {
            return BM_ERR_RANGE;
        }
        if (n == 0u || nrhs == 0u) {
            return BM_OK;
        }
        for (size_t i = 0u; i < n; i++) {
            if (ipiv[i] < 0 || (size_t)ipiv[i] >= n) {
                return BM_ERR_ARG;
            }
        }
        const int priv = is_buf_private(ab) || is_buf_private(bb);
        bm_lapack_exec mode = eng->exec;
        if (priv) {
            if (mode == BM_LAPACK_CPU || mode == BM_LAPACK_HETERO) {
                return BM_ERR_ARG;
            }
            mode = BM_LAPACK_GPU;
        }
        if (mode == BM_LAPACK_CPU) {
            const float *ap =
                (const float *)((const uint8_t *)ab.contents + a_off);
            float *bp = (float *)((uint8_t *)bb.contents + b_off);
            return bm_cpu_sgetrs(trans, n, nrhs, ap, lda, ipiv, bp, ldb, 0u);
        }

        // Single-CB GPU solve for BM_LAPACK_GPU (supports private buffers too).
        if (mode == BM_LAPACK_GPU) {
            pthread_mutex_lock(&eng->lock);
            bm_status st = ensure_ipiv_buf(eng, n);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            memcpy(eng->ipiv_buf.contents, ipiv, n * sizeof(int32_t));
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
            if (trans == BM_LAPACK_NO_TRANS) {
                encode_laswp(eng, enc, bb, b_off, ldb, eng->ipiv_buf, 0u, nrhs,
                             0u, n, 0);
                encode_trsm_rec(eng, enc, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                BM_LAPACK_NO_TRANS, BM_LAPACK_UNIT, n, nrhs, ab,
                                a_off, lda, bb, b_off, ldb, eng->zero_status);
                encode_trsm_rec(eng, enc, BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n, nrhs,
                                ab, a_off, lda, bb, b_off, ldb,
                                eng->zero_status);
            } else {
                encode_trsm_rec(eng, enc, BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, n, nrhs,
                                ab, a_off, lda, bb, b_off, ldb,
                                eng->zero_status);
                encode_trsm_rec(eng, enc, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                BM_LAPACK_TRANS, BM_LAPACK_UNIT, n, nrhs, ab,
                                a_off, lda, bb, b_off, ldb, eng->zero_status);
                encode_laswp(eng, enc, bb, b_off, ldb, eng->ipiv_buf, 0u, nrhs,
                             0u, n, 1);
            }
            [enc endEncoding];
            const uint64_t sig = commit_with_event(eng, cb);
            st = wait_event_spin(eng, cb, sig);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Shared-memory HETERO / AUTO: CPU laswp + hetero/auto TRSM.
        float *bp = (float *)((uint8_t *)bb.contents + b_off);
        bm_status st;
        if (trans == BM_LAPACK_NO_TRANS) {
            bm_cpu_lapack_laswp_f32(bp, ldb, 0u, nrhs, 0u, n, ipiv, 0);
            st = bm_gpu_lapack_strsm(eng, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                     BM_LAPACK_NO_TRANS, BM_LAPACK_UNIT, n,
                                     nrhs, 1.0f, a_buf, a_off, lda, b_buf,
                                     b_off, ldb);
            if (st == BM_OK) {
                st = bm_gpu_lapack_strsm(eng, BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                         BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT,
                                         n, nrhs, 1.0f, a_buf, a_off, lda,
                                         b_buf, b_off, ldb);
            }
        } else {
            st = bm_gpu_lapack_strsm(eng, BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                     BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, n,
                                     nrhs, 1.0f, a_buf, a_off, lda, b_buf,
                                     b_off, ldb);
            if (st == BM_OK) {
                st = bm_gpu_lapack_strsm(eng, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                         BM_LAPACK_TRANS, BM_LAPACK_UNIT, n,
                                         nrhs, 1.0f, a_buf, a_off, lda, b_buf,
                                         b_off, ldb);
            }
            if (st == BM_OK) {
                bm_cpu_lapack_laswp_f32(bp, ldb, 0u, nrhs, 0u, n, ipiv, 1);
            }
        }
        return st;
    }
}
