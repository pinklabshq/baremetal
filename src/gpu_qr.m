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
#include <baremetal/qr.h>
#include <baremetal/timing.h>

// Hidden internal CPU SME2/NEON helpers from src/cpu_qr.c.
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_qr_panel_f32(uint32_t rows, uint32_t jb, float *a_sub, uint32_t lda,
                    float *tau_out, float *t_out, uint32_t ldt,
                    uint32_t threads);
extern __attribute__((visibility("hidden"))) void
bm_cpu_qr_panel_xpose_f32(float *a_sub, uint32_t lda, float *pcol, uint32_t ldp,
                          uint32_t rows, uint32_t jb, int to_col,
                          uint32_t threads);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_qr_panel_col_f32(float *pcol, uint32_t ldp, uint32_t rows, uint32_t jb,
                        float *tau_out, float *t_out, uint32_t ldt,
                        uint32_t threads);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_qr_apply_wy_f32(bm_qr_trans trans, uint32_t m, uint32_t n_cols,
                       uint32_t jb, const float *v_src, uint32_t ldv,
                       const float *t_mat, uint32_t ldt, float *c, uint32_t ldc,
                       uint32_t threads);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_qr_larft_f32(uint32_t m, uint32_t jb, const float *v_src, uint32_t ldv,
                    const float *tau, float *t_mat, uint32_t ldt,
                    uint32_t threads);

#define QR_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define QR_HETERO_TAIL_CUTOFF 384u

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

static int check_mat_buf(id<MTLBuffer> buf, uint32_t rows, uint32_t cols,
                         uint32_t ld)
{
    if (buf == nil || rows == 0u || cols == 0u || ld < cols) {
        return 0;
    }
    const size_t r = (size_t)rows;
    const size_t c = (size_t)cols;
    const size_t l = (size_t)ld;
    if (l > SIZE_MAX / sizeof(float)) {
        return 0;
    }
    if (r - 1u > (SIZE_MAX / sizeof(float) - c) / l) {
        return 0;
    }
    const size_t need = ((r - 1u) * l + c) * sizeof(float);
    return need <= buf.length;
}

static int check_vec_buf(id<MTLBuffer> buf, uint32_t len)
{
    if (len == 0u) {
        return 1;
    }
    if (buf == nil) {
        return 0;
    }
    const size_t need = (size_t)len * sizeof(float);
    return need <= buf.length;
}

// ---------------------------------------------------------------------------
// Shared Parameter Structs (Host + MSL)
// ---------------------------------------------------------------------------

typedef struct qr_gemm_params {
    uint32_t m, n, k;
    uint32_t lda, ldb, ldc;
    uint32_t tiles_m, tiles_n;
    uint32_t splits;
    uint32_t v_mode; // 0=normal, 1=A is V^T (k x m 1-diag lower), 2=A is V (m x k 1-diag lower)
    uint32_t mode;   // 0=overwrite (=), 1=add (+=), 2=sub (-=)
    uint32_t stride_part; // per-split element stride in partial buffer
} qr_gemm_params;

typedef struct qr_reduce_params {
    uint32_t m, n, ldw, splits, stride_part;
} qr_reduce_params;

typedef struct qr_panel_params {
    uint32_t rows, jb, lda, ldt;
} qr_panel_params;

typedef struct qr_larft_params {
    uint32_t m, jb, ldv, ldg, ldt;
} qr_larft_params;

typedef struct qr_trsm_params {
    uint32_t m, n, lda, ldb;
} qr_trsm_params;

typedef struct qr_diag_params {
    uint32_t n, lda;
} qr_diag_params;

typedef struct qr_tsqr64_params {
    uint32_t m, n, lda, ldr;
    uint32_t n_groups;
    uint32_t canonical;
} qr_tsqr64_params;

typedef struct qr_tsqr_batch_params {
    uint32_t m, n, lda, ldw;
    uint32_t mb, n_leaves, chunk_idx, n_chunks;
    uint32_t j0, jb;
    uint32_t ldt;
    uint32_t src_stride, dst_stride;
} qr_tsqr_batch_params;

typedef struct qr_copy_r_params {
    uint32_t n, lda, ldr, canonical;
} qr_copy_r_params;

// ---------------------------------------------------------------------------
// Spill-Free Named-Scalar simdgroup_matrix FP32 GEMM Generator (Supports
// Split-K, 1-Diagonal Lower-Trapezoidal V Masking, and Overwrite/Sub Modes)
// ---------------------------------------------------------------------------

static NSString *build_qr_gemm_msl(uint32_t bm, uint32_t bn, uint32_t bk,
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
    [mult appendString:cols > 1u
                           ? @"      simdgroup_matrix<float, 8, 8> b0, b1;\n"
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
        @"struct qr_gemm_params {\n"
        @"  uint m, n, k, lda, ldb, ldc, tiles_m, tiles_n;\n"
        @"  uint splits, v_mode, mode, stride_part;\n"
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
        @"static inline float4 ld_v_f4(device const float *p, uint row, uint rows,\n"
        @"                             uint col, uint cols, uint ld, uint v_mode) {\n"
        @"  if (row >= rows || col >= cols) return float4(0.0f);\n"
        @"  if (v_mode == 0u || row >= col + 4u) {\n"
        @"    return ld_f4(p, row, rows, col, cols, ld);\n"
        @"  }\n"
        @"  device const float *r = p + (ulong)row * ld + col;\n"
        @"  float4 o = float4(0.0f);\n"
        @"  for (uint e = 0u; e < 4u; e++) {\n"
        @"    uint gc = col + e;\n"
        @"    if (gc < cols) o[e] = (row > gc) ? r[e] : (row == gc ? 1.0f : 0.0f);\n"
        @"  }\n"
        @"  return o;\n"
        @"}\n"
        @"kernel void %@(\n"
        @"  device const float *A [[buffer(0)]],\n"
        @"  device const float *B [[buffer(1)]],\n"
        @"  device float *C [[buffer(2)]],\n"
        @"  constant qr_gemm_params &p [[buffer(3)]],\n"
        @"  device const int *status [[buffer(4)]],\n"
        @"  uint2 grp2 [[threadgroup_position_in_grid]],\n"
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
        @"  uint group = grp2.x;\n"
        @"  uint sp = grp2.y;\n"
        @"  uint span = SWIZ * p.tiles_n;\n"
        @"  uint band = group / span;\n"
        @"  uint first = band * SWIZ;\n"
        @"  uint rband = min((uint)SWIZ, p.tiles_m - first);\n"
        @"  uint within = group - band * span;\n"
        @"  uint m0 = (first + within %% rband) * BM;\n"
        @"  uint n0 = (within / rband) * BN;\n"
        @"  if (m0 >= p.m || n0 >= p.n) return;\n"
        @"  uint k_beg = 0u, k_end = p.k;\n"
        @"  if (p.splits > 1u) {\n"
        @"    uint tot_bk = (p.k + BK - 1u) / BK;\n"
        @"    k_beg = ((sp * tot_bk) / p.splits) * BK;\n"
        @"    k_end = (((sp + 1u) * tot_bk) / p.splits) * BK;\n"
        @"    if (k_beg > p.k) k_beg = p.k;\n"
        @"    if (k_end > p.k) k_end = p.k;\n"
        @"  }\n"
        @"  uint k_len = k_end - k_beg;\n"
        @"  threadgroup float4 smem_v[(SMEM_EL + 3) / 4];\n"
        @"  threadgroup float *stage = (threadgroup float *)smem_v;\n"
        @"  uint sg_r = (sg / SGN) * WM, sg_c = (sg %% SGN) * WN;\n"
        @"%@\n"
        @"  bool in_m = (m0 + BM <= p.m), in_n = (n0 + BN <= p.n);\n"
        @"  bool v_clear = (p.v_mode == 0u) ||\n"
        @"                 (p.v_mode == 1u && k_beg >= m0 + BM) ||\n"
        @"                 (p.v_mode == 2u && m0 >= p.k);\n"
        @"  uint ar[A_VECS], aq[A_VECS], ao[A_VECS];\n"
        @"  uint br[B_VECS], bq[B_VECS], bo[B_VECS];\n"
        @"  device const float *ap[A_VECS], *bp[B_VECS];\n"
        @"  for (uint v = 0; v < A_VECS; v++) {\n"
        @"    uint idx = tid + v * THREADS;\n"
        @"    if (TA == 0u) {\n"
        @"      ar[v] = idx / (BK / 4); aq[v] = (idx %% (BK / 4)) * 4;\n"
        @"      ao[v] = ar[v] * LDA + aq[v];\n"
        @"      ap[v] = A + (ulong)(m0 + ar[v]) * p.lda + k_beg + aq[v];\n"
        @"    } else {\n"
        @"      aq[v] = idx / (BM / 4); ar[v] = (idx %% (BM / 4)) * 4;\n"
        @"      ao[v] = ar[v] * LDA + aq[v];\n"
        @"      ap[v] = A + (ulong)(k_beg + aq[v]) * p.lda + m0 + ar[v];\n"
        @"    }\n"
        @"  }\n"
        @"  for (uint v = 0; v < B_VECS; v++) {\n"
        @"    uint idx = tid + v * THREADS;\n"
        @"    if (TB == 0u) {\n"
        @"      br[v] = idx / (BN / 4); bq[v] = (idx %% (BN / 4)) * 4;\n"
        @"      bo[v] = br[v] * LDB + bq[v];\n"
        @"      bp[v] = B + (ulong)(k_beg + br[v]) * p.ldb + n0 + bq[v];\n"
        @"    } else {\n"
        @"      bq[v] = idx / (BK / 4); br[v] = (idx %% (BK / 4)) * 4;\n"
        @"      bo[v] = br[v] * LDB + bq[v];\n"
        @"      bp[v] = B + (ulong)(n0 + bq[v]) * p.ldb + k_beg + br[v];\n"
        @"    }\n"
        @"  }\n"
        @"  const ulong step_a = (TA == 0u) ? (ulong)BK : (ulong)BK * p.lda;\n"
        @"  const ulong step_b = (TB == 0u) ? (ulong)BK * p.ldb : (ulong)BK;\n"
        @"  float4 ra[A_VECS], rb[B_VECS];\n"
        @"  uint steps = (k_len + BK - 1u) / BK;\n"
        @"  uint full_steps = k_len / BK;\n"
        @"  uint cur = 0u;\n"
        @"#define QR_FAST_LOAD() do { \\\n"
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
        @"#define QR_ADVANCE() do { \\\n"
        @"    for (uint v = 0; v < A_VECS; v++) ap[v] += step_a; \\\n"
        @"    for (uint v = 0; v < B_VECS; v++) bp[v] += step_b; \\\n"
        @"  } while (0)\n"
        @"#define QR_RAGGED_LOAD(K0) do { \\\n"
        @"    uint _k0 = (K0); \\\n"
        @"    for (uint v = 0; v < A_VECS; v++) { \\\n"
        @"      uint idx = tid + v * THREADS; \\\n"
        @"      if (A_TOT %% THREADS == 0 || idx < A_TOT) { \\\n"
        @"        ra[v] = (TA == 0u) ? ld_v_f4(A, m0 + ar[v], p.m, _k0 + aq[v], k_end, p.lda, p.v_mode) \\\n"
        @"                           : ld_v_f4(A, _k0 + aq[v], k_end, m0 + ar[v], p.m, p.lda, p.v_mode); \\\n"
        @"      } \\\n"
        @"    } \\\n"
        @"    for (uint v = 0; v < B_VECS; v++) { \\\n"
        @"      uint idx = tid + v * THREADS; \\\n"
        @"      if (B_TOT %% THREADS == 0 || idx < B_TOT) { \\\n"
        @"        rb[v] = (TB == 0u) ? ld_f4(B, _k0 + br[v], k_end, n0 + bq[v], p.n, p.ldb) \\\n"
        @"                           : ld_f4(B, n0 + bq[v], p.n, _k0 + br[v], k_end, p.ldb); \\\n"
        @"      } \\\n"
        @"    } \\\n"
        @"  } while (0)\n"
        @"#define QR_STORE_AB(DST) do { \\\n"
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
        @"  if (in_m && in_n && v_clear && full_steps >= 1u) {\n"
        @"    QR_FAST_LOAD();\n"
        @"    QR_STORE_AB(stage);\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    for (uint st = 0u; st < full_steps; st++) {\n"
        @"      bool more = (st + 1u < full_steps);\n"
        @"      if (more) { QR_ADVANCE(); QR_FAST_LOAD(); }\n"
        @"      threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const float *as = staged + sg_r * LDA;\n"
        @"      threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      if (more) { cur ^= 1u; QR_STORE_AB(stage + cur * STAGE_EL); }\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"    if (steps > full_steps) {\n"
        @"      QR_RAGGED_LOAD(k_beg + full_steps * BK);\n"
        @"      cur ^= 1u;\n"
        @"      QR_STORE_AB(stage + cur * STAGE_EL);\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"      threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const float *as = staged + sg_r * LDA;\n"
        @"      threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"  } else if (steps >= 1u) {\n"
        @"    uint st = 0u;\n"
        @"    // For v_mode == 1 with in_m && in_n, handle masked top steps first then switch to fast path.\n"
        @"    uint masked_steps = (in_m && in_n && p.v_mode == 1u && k_beg < m0 + BM)\n"
        @"                            ? min(steps, (m0 + BM - k_beg + BK - 1u) / BK)\n"
        @"                            : steps;\n"
        @"    if (masked_steps > 0u) {\n"
        @"      QR_RAGGED_LOAD(k_beg);\n"
        @"      QR_STORE_AB(stage);\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"      for (; st < masked_steps; st++) {\n"
        @"        bool more = (st + 1u < masked_steps);\n"
        @"        if (more) QR_RAGGED_LOAD(k_beg + (st + 1u) * BK);\n"
        @"        threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"        threadgroup const float *as = staged + sg_r * LDA;\n"
        @"        threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"        %@\n"
        @"        if (more) { cur ^= 1u; QR_STORE_AB(stage + cur * STAGE_EL); }\n"
        @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"      }\n"
        @"    }\n"
        @"    if (st < full_steps && in_m && in_n) {\n"
        @"      for (uint v = 0; v < A_VECS; v++) ap[v] += (ulong)st * step_a;\n"
        @"      for (uint v = 0; v < B_VECS; v++) bp[v] += (ulong)st * step_b;\n"
        @"      QR_FAST_LOAD();\n"
        @"      cur ^= 1u;\n"
        @"      QR_STORE_AB(stage + cur * STAGE_EL);\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"      for (; st < full_steps; st++) {\n"
        @"        bool more = (st + 1u < full_steps);\n"
        @"        if (more) { QR_ADVANCE(); QR_FAST_LOAD(); }\n"
        @"        threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"        threadgroup const float *as = staged + sg_r * LDA;\n"
        @"        threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"        %@\n"
        @"        if (more) { cur ^= 1u; QR_STORE_AB(stage + cur * STAGE_EL); }\n"
        @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"      }\n"
        @"    }\n"
        @"    for (; st < steps; st++) {\n"
        @"      QR_RAGGED_LOAD(k_beg + st * BK);\n"
        @"      cur ^= 1u;\n"
        @"      QR_STORE_AB(stage + cur * STAGE_EL);\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"      threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const float *as = staged + sg_r * LDA;\n"
        @"      threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"  }\n"
        @"#undef QR_FAST_LOAD\n"
        @"#undef QR_ADVANCE\n"
        @"#undef QR_RAGGED_LOAD\n"
        @"#undef QR_STORE_AB\n"
        @"  device float *Cd = (p.splits > 1u) ? (C + (ulong)sp * p.stride_part) : C;\n"
        @"  threadgroup float *cblk = stage;\n"
        @"  for (uint rb = 0u; rb < BM; rb += C_BAND) {\n"
        @"    if (sg_r >= rb && sg_r < rb + C_BAND) {\n"
        @"%@\n"
        @"    }\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    uint r0 = m0 + rb;\n"
        @"    if (r0 + C_BAND <= p.m && n0 + BN <= p.n) {\n"
        @"      uint per_row4 = BN / 4u;\n"
        @"      for (uint idx = tid; idx < C_BAND * per_row4; idx += THREADS) {\n"
        @"        uint lr = idx / per_row4;\n"
        @"        uint lc = (idx - lr * per_row4) * 4u;\n"
        @"        device float *cp = Cd + (ulong)(r0 + lr) * p.ldc + n0 + lc;\n"
        @"        float4 sv = *(threadgroup const float4 *)(cblk + lr * CS + lc);\n"
        @"        if (p.mode == 0u || p.splits > 1u) {\n"
        @"          *(device packed_float4 *)cp = packed_float4(sv.x, sv.y, sv.z, sv.w);\n"
        @"        } else if (p.mode == 1u) {\n"
        @"          packed_float4 cv = *(device const packed_float4 *)cp;\n"
        @"          *(device packed_float4 *)cp = packed_float4(cv.x + sv.x, cv.y + sv.y, cv.z + sv.z, cv.w + sv.w);\n"
        @"        } else {\n"
        @"          packed_float4 cv = *(device const packed_float4 *)cp;\n"
        @"          *(device packed_float4 *)cp = packed_float4(cv.x - sv.x, cv.y - sv.y, cv.z - sv.z, cv.w - sv.w);\n"
        @"        }\n"
        @"      }\n"
        @"    } else {\n"
        @"      for (uint idx = tid; idx < C_BAND * BN; idx += THREADS) {\n"
        @"        uint lr = idx / BN, lc = idx - lr * BN;\n"
        @"        uint gr = r0 + lr, gc = n0 + lc;\n"
        @"        if (gr < p.m && gc < p.n) {\n"
        @"          float sv = cblk[lr * CS + lc];\n"
        @"          if (p.mode == 0u || p.splits > 1u) Cd[(ulong)gr * p.ldc + gc] = sv;\n"
        @"          else if (p.mode == 1u) Cd[(ulong)gr * p.ldc + gc] += sv;\n"
        @"          else Cd[(ulong)gr * p.ldc + gc] -= sv;\n"
        @"        }\n"
        @"      }\n"
        @"    }\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"  }\n"
        @"}\n",
        fn_name, bm, bn, bk, sgm, sgn, pad, swiz, ta, tb, decl, mult, mult,
        mult, mult, mult, store];
}

// ---------------------------------------------------------------------------
// Utility, Panel QR, LARFT, TRSM, and Streaming/Batched TSQR Metal Kernels
// ---------------------------------------------------------------------------

static const char k_qr_util_msl[] =
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "struct qr_reduce_params { uint m, n, ldw, splits, stride_part; };\n"
    "struct qr_panel_params { uint rows, jb, lda, ldt; };\n"
    "struct qr_larft_params { uint m, jb, ldv, ldg, ldt; };\n"
    "struct qr_trsm_params { uint m, n, lda, ldb; };\n"
    "struct qr_diag_params { uint n, lda; };\n"
    "struct qr_tsqr64_params { uint m, n, lda, ldr, n_groups, canonical; };\n"
    "struct qr_tsqr_batch_params {\n"
    "  uint m, n, lda, ldw, mb, n_leaves, chunk_idx, n_chunks;\n"
    "  uint j0, jb, ldt, src_stride, dst_stride;\n"
    "};\n"
    "struct qr_copy_r_params { uint n, lda, ldr, canonical; };\n"
    "\n"
    "static inline float qr_hypot(float a, float b) {\n"
    "  float aa = fabs(a), bb = fabs(b);\n"
    "  if (aa > bb) { float r = bb / aa; return aa * sqrt(1.0f + r * r); }\n"
    "  if (bb > 0.0f) { float r = aa / bb; return bb * sqrt(1.0f + r * r); }\n"
    "  return 0.0f;\n"
    "}\n"
    "\n"
    "// Deterministic split-K partial reduction across 0..splits-1.\n"
    "kernel void qr_reduce_splitk(\n"
    "  device const float *parts [[buffer(0)]],\n"
    "  device float *dst [[buffer(1)]],\n"
    "  constant qr_reduce_params &p [[buffer(2)]],\n"
    "  uint2 gid [[thread_position_in_grid]]) {\n"
    "  if (gid.y >= p.m || gid.x >= p.n) return;\n"
    "  ulong base = (ulong)gid.y * p.ldw + gid.x;\n"
    "  float sum = 0.0f;\n"
    "  for (uint s = 0u; s < p.splits; s++) {\n"
    "    sum += parts[(ulong)s * p.stride_part + base];\n"
    "  }\n"
    "  dst[base] = sum;\n"
    "}\n"
    "\n"
    "// Coalesced 16x16 shared-memory transpose: row-major A(rows x jb) -> col-major P(jb x ldp).\n"
    "kernel void qr_panel_pack(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device float *P [[buffer(1)]],\n"
    "  constant qr_panel_params &p [[buffer(2)]],\n"
    "  uint2 grp [[threadgroup_position_in_grid]],\n"
    "  ushort2 ltid [[thread_position_in_threadgroup]]) {\n"
    "  threadgroup float tile[16][17];\n"
    "  uint r = grp.y * 16u + ltid.y;\n"
    "  uint c = grp.x * 16u + ltid.x;\n"
    "  tile[ltid.y][ltid.x] = (r < p.rows && c < p.jb) ? A[(ulong)r * p.lda + c] : 0.0f;\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  uint pr = grp.y * 16u + ltid.x;\n"
    "  uint pc = grp.x * 16u + ltid.y;\n"
    "  if (pc < p.jb && pr < p.rows) {\n"
    "    P[(ulong)pc * p.ldt + pr] = tile[ltid.x][ltid.y];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Coalesced 16x16 shared-memory transpose: col-major P(jb x ldp) -> row-major A(rows x jb).\n"
    "kernel void qr_panel_unpack(\n"
    "  device const float *P [[buffer(0)]],\n"
    "  device float *A [[buffer(1)]],\n"
    "  constant qr_panel_params &p [[buffer(2)]],\n"
    "  uint2 grp [[threadgroup_position_in_grid]],\n"
    "  ushort2 ltid [[thread_position_in_threadgroup]]) {\n"
    "  threadgroup float tile[16][17];\n"
    "  uint pr = grp.y * 16u + ltid.x;\n"
    "  uint pc = grp.x * 16u + ltid.y;\n"
    "  tile[ltid.x][ltid.y] = (pc < p.jb && pr < p.rows) ? P[(ulong)pc * p.ldt + pr] : 0.0f;\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  uint r = grp.y * 16u + ltid.y;\n"
    "  uint c = grp.x * 16u + ltid.x;\n"
    "  if (r < p.rows && c < p.jb) {\n"
    "    A[(ulong)r * p.lda + c] = tile[ltid.y][ltid.x];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Pure-GPU contiguous column-major Householder panel QR for jb <= 32.\n"
    "// Factors P[jb][ldp] (p.lda == ldp) in place with coalesced packed_float4 loads.\n"
    "kernel void qr_panel_f32(\n"
    "  device float *P [[buffer(0)]],\n"
    "  device float *tau [[buffer(1)]],\n"
    "  device float *T [[buffer(2)]],\n"
    "  constant qr_panel_params &p [[buffer(3)]],\n"
    "  ushort tid [[thread_index_in_threadgroup]],\n"
    "  ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "  ushort sgl [[thread_index_in_simdgroup]]) {\n"
    "  uint rows = p.rows, jb = p.jb, ldp = p.lda;\n"
    "  threadgroup float sbuf[4][8];\n"
    "  threadgroup float sT[32][33];\n"
    "  threadgroup float sZ[32];\n"
    "  threadgroup float g_tau, g_inv, g_w[4];\n"
    "  for (uint idx = tid; idx < jb * jb; idx += 256u) {\n"
    "    sT[idx / jb][idx % jb] = 0.0f;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint j = 0u; j < jb; j++) {\n"
    "    device float *pj = P + (ulong)j * ldp;\n"
    "    uint r_beg = j + 1u;\n"
    "    uint tail = (rows > r_beg) ? (rows - r_beg) : 0u;\n"
    "    uint tail4 = tail & ~3u;\n"
    "    float ss = 0.0f;\n"
    "    for (uint off = tid * 4u; off < tail4; off += 1024u) {\n"
    "      packed_float4 pv = *(device const packed_float4 *)(pj + r_beg + off);\n"
    "      ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;\n"
    "    }\n"
    "    if (tid < (tail - tail4)) {\n"
    "      float v = pj[r_beg + tail4 + tid];\n"
    "      ss += v * v;\n"
    "    }\n"
    "    ss = simd_sum(ss);\n"
    "    if (sgl == 0u) sbuf[0][sg] = ss;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "      float tot_ss = simd_sum((sgl < 8u) ? sbuf[0][sgl] : 0.0f);\n"
    "      if (sgl == 0u) sbuf[0][0] = tot_ss;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float tot_ss = sbuf[0][0];\n"
    "    float xnorm = 0.0f;\n"
    "    if (tot_ss == 0.0f) {\n"
    "      xnorm = 0.0f;\n"
    "    } else if (isfinite(tot_ss) && tot_ss >= 1e-34f && tot_ss <= 1e34f) {\n"
    "      xnorm = sqrt(tot_ss);\n"
    "    } else {\n"
    "      float lm = 0.0f;\n"
    "      for (uint r = r_beg + tid; r < rows; r += 256u) lm = fmax(lm, fabs(pj[r]));\n"
    "      lm = simd_max(lm);\n"
    "      if (sgl == 0u) sbuf[0][sg] = lm;\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      if (sg == 0u) {\n"
    "        float gm = simd_max((sgl < 8u) ? sbuf[0][sgl] : 0.0f);\n"
    "        if (sgl == 0u) sbuf[0][0] = gm;\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      float gm = sbuf[0][0];\n"
    "      float sc_ss = 0.0f;\n"
    "      if (gm > 0.0f && isfinite(gm)) {\n"
    "        for (uint r = r_beg + tid; r < rows; r += 256u) {\n"
    "          float t = pj[r] / gm; sc_ss += t * t;\n"
    "        }\n"
    "      }\n"
    "      sc_ss = simd_sum(sc_ss);\n"
    "      if (sgl == 0u) sbuf[0][sg] = sc_ss;\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      if (sg == 0u) {\n"
    "        float gs = simd_sum((sgl < 8u) ? sbuf[0][sgl] : 0.0f);\n"
    "        if (sgl == 0u) sbuf[0][0] = gs;\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      xnorm = gm * sqrt(sbuf[0][0]);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "      if (xnorm == 0.0f) {\n"
    "        tau[j] = 0.0f; sT[j][j] = 0.0f;\n"
    "        g_tau = 0.0f; g_inv = 0.0f;\n"
    "      } else {\n"
    "        float alpha = pj[j];\n"
    "        float norm = qr_hypot(alpha, xnorm);\n"
    "        float beta = (alpha >= 0.0f) ? -norm : norm;\n"
    "        float tj = (beta - alpha) / beta;\n"
    "        pj[j] = beta;\n"
    "        tau[j] = tj; sT[j][j] = tj;\n"
    "        g_tau = tj; g_inv = 1.0f / (alpha - beta);\n"
    "      }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float tj = g_tau;\n"
    "    if (tj == 0.0f) continue;\n"
    "    float inv = g_inv;\n"
    "    for (uint off = tid * 4u; off < tail4; off += 1024u) {\n"
    "      device packed_float4 *vp = (device packed_float4 *)(pj + r_beg + off);\n"
    "      packed_float4 pv = *vp;\n"
    "      *vp = packed_float4(pv.x * inv, pv.y * inv, pv.z * inv, pv.w * inv);\n"
    "    }\n"
    "    if (tid < (tail - tail4)) pj[r_beg + tail4 + tid] *= inv;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // Apply H_j to remaining panel columns j+1..jb-1 (4 contiguous cols/pass).\n"
    "    for (uint c = j + 1u; c < jb; c += 4u) {\n"
    "      uint nc = min(4u, jb - c);\n"
    "      device float *p0 = P + (ulong)(c + 0u) * ldp;\n"
    "      device float *p1 = (nc > 1u) ? (P + (ulong)(c + 1u) * ldp) : p0;\n"
    "      device float *p2 = (nc > 2u) ? (P + (ulong)(c + 2u) * ldp) : p0;\n"
    "      device float *p3 = (nc > 3u) ? (P + (ulong)(c + 3u) * ldp) : p0;\n"
    "      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
    "      for (uint off = tid * 4u; off < tail4; off += 1024u) {\n"
    "        uint r = r_beg + off;\n"
    "        packed_float4 vv = *(device const packed_float4 *)(pj + r);\n"
    "        packed_float4 q0 = *(device const packed_float4 *)(p0 + r);\n"
    "        d0 += vv.x*q0.x + vv.y*q0.y + vv.z*q0.z + vv.w*q0.w;\n"
    "        if (nc > 1u) {\n"
    "          packed_float4 q1 = *(device const packed_float4 *)(p1 + r);\n"
    "          d1 += vv.x*q1.x + vv.y*q1.y + vv.z*q1.z + vv.w*q1.w;\n"
    "        }\n"
    "        if (nc > 2u) {\n"
    "          packed_float4 q2 = *(device const packed_float4 *)(p2 + r);\n"
    "          d2 += vv.x*q2.x + vv.y*q2.y + vv.z*q2.z + vv.w*q2.w;\n"
    "        }\n"
    "        if (nc > 3u) {\n"
    "          packed_float4 q3 = *(device const packed_float4 *)(p3 + r);\n"
    "          d3 += vv.x*q3.x + vv.y*q3.y + vv.z*q3.z + vv.w*q3.w;\n"
    "        }\n"
    "      }\n"
    "      if (tid < (tail - tail4)) {\n"
    "        uint r = r_beg + tail4 + tid;\n"
    "        float v = pj[r];\n"
    "        d0 += v * p0[r];\n"
    "        if (nc > 1u) d1 += v * p1[r];\n"
    "        if (nc > 2u) d2 += v * p2[r];\n"
    "        if (nc > 3u) d3 += v * p3[r];\n"
    "      }\n"
    "      d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);\n"
    "      if (sgl == 0u) {\n"
    "        sbuf[0][sg] = d0; sbuf[1][sg] = d1; sbuf[2][sg] = d2; sbuf[3][sg] = d3;\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      if (sg < nc) {\n"
    "        float tot = simd_sum((sgl < 8u) ? sbuf[sg][sgl] : 0.0f);\n"
    "        if (sgl == 0u) {\n"
    "          device float *pc = P + (ulong)(c + sg) * ldp;\n"
    "          float w = -tj * (pc[j] + tot);\n"
    "          pc[j] += w;\n"
    "          g_w[sg] = w;\n"
    "        }\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      float w0 = g_w[0], w1 = g_w[1], w2 = g_w[2], w3 = g_w[3];\n"
    "      for (uint off = tid * 4u; off < tail4; off += 1024u) {\n"
    "        uint r = r_beg + off;\n"
    "        packed_float4 vv = *(device const packed_float4 *)(pj + r);\n"
    "        device packed_float4 *q0p = (device packed_float4 *)(p0 + r);\n"
    "        packed_float4 q0 = *q0p;\n"
    "        *q0p = packed_float4(q0.x+w0*vv.x, q0.y+w0*vv.y, q0.z+w0*vv.z, q0.w+w0*vv.w);\n"
    "        if (nc > 1u) {\n"
    "          device packed_float4 *q1p = (device packed_float4 *)(p1 + r);\n"
    "          packed_float4 q1 = *q1p;\n"
    "          *q1p = packed_float4(q1.x+w1*vv.x, q1.y+w1*vv.y, q1.z+w1*vv.z, q1.w+w1*vv.w);\n"
    "        }\n"
    "        if (nc > 2u) {\n"
    "          device packed_float4 *q2p = (device packed_float4 *)(p2 + r);\n"
    "          packed_float4 q2 = *q2p;\n"
    "          *q2p = packed_float4(q2.x+w2*vv.x, q2.y+w2*vv.y, q2.z+w2*vv.z, q2.w+w2*vv.w);\n"
    "        }\n"
    "        if (nc > 3u) {\n"
    "          device packed_float4 *q3p = (device packed_float4 *)(p3 + r);\n"
    "          packed_float4 q3 = *q3p;\n"
    "          *q3p = packed_float4(q3.x+w3*vv.x, q3.y+w3*vv.y, q3.z+w3*vv.z, q3.w+w3*vv.w);\n"
    "        }\n"
    "      }\n"
    "      if (tid < (tail - tail4)) {\n"
    "        uint r = r_beg + tail4 + tid;\n"
    "        float v = pj[r];\n"
    "        p0[r] += w0 * v;\n"
    "        if (nc > 1u) p1[r] += w1 * v;\n"
    "        if (nc > 2u) p2[r] += w2 * v;\n"
    "        if (nc > 3u) p3[r] += w3 * v;\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    // Build column j of T (4 previous contiguous cols/pass).\n"
    "    for (uint pr = 0u; pr < j; pr += 4u) {\n"
    "      uint np = min(4u, j - pr);\n"
    "      device const float *p0 = P + (ulong)(pr + 0u) * ldp;\n"
    "      device const float *p1 = (np > 1u) ? (P + (ulong)(pr + 1u) * ldp) : p0;\n"
    "      device const float *p2 = (np > 2u) ? (P + (ulong)(pr + 2u) * ldp) : p0;\n"
    "      device const float *p3 = (np > 3u) ? (P + (ulong)(pr + 3u) * ldp) : p0;\n"
    "      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
    "      for (uint off = tid * 4u; off < tail4; off += 1024u) {\n"
    "        uint r = r_beg + off;\n"
    "        packed_float4 vv = *(device const packed_float4 *)(pj + r);\n"
    "        packed_float4 q0 = *(device const packed_float4 *)(p0 + r);\n"
    "        d0 += vv.x*q0.x + vv.y*q0.y + vv.z*q0.z + vv.w*q0.w;\n"
    "        if (np > 1u) {\n"
    "          packed_float4 q1 = *(device const packed_float4 *)(p1 + r);\n"
    "          d1 += vv.x*q1.x + vv.y*q1.y + vv.z*q1.z + vv.w*q1.w;\n"
    "        }\n"
    "        if (np > 2u) {\n"
    "          packed_float4 q2 = *(device const packed_float4 *)(p2 + r);\n"
    "          d2 += vv.x*q2.x + vv.y*q2.y + vv.z*q2.z + vv.w*q2.w;\n"
    "        }\n"
    "        if (np > 3u) {\n"
    "          packed_float4 q3 = *(device const packed_float4 *)(p3 + r);\n"
    "          d3 += vv.x*q3.x + vv.y*q3.y + vv.z*q3.z + vv.w*q3.w;\n"
    "        }\n"
    "      }\n"
    "      if (tid < (tail - tail4)) {\n"
    "        uint r = r_beg + tail4 + tid;\n"
    "        float v = pj[r];\n"
    "        d0 += v * p0[r];\n"
    "        if (np > 1u) d1 += v * p1[r];\n"
    "        if (np > 2u) d2 += v * p2[r];\n"
    "        if (np > 3u) d3 += v * p3[r];\n"
    "      }\n"
    "      d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);\n"
    "      if (sgl == 0u) {\n"
    "        sbuf[0][sg] = d0; sbuf[1][sg] = d1; sbuf[2][sg] = d2; sbuf[3][sg] = d3;\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      if (sg < np) {\n"
    "        float tot = simd_sum((sgl < 8u) ? sbuf[sg][sgl] : 0.0f);\n"
    "        if (sgl == 0u) {\n"
    "          sZ[pr + sg] = P[(ulong)(pr + sg) * ldp + j] + tot;\n"
    "        }\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid < j) {\n"
    "      float acc = 0.0f;\n"
    "      for (uint q = tid; q < j; q++) acc += sT[tid][q] * sZ[q];\n"
    "      sT[tid][j] = -tj * acc;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  }\n"
    "  for (uint idx = tid; idx < jb * jb; idx += 256u) {\n"
    "    uint r = idx / jb, c = idx - r * jb;\n"
    "    T[(ulong)r * p.ldt + c] = sT[r][c];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Finishes Compact-WY T (jb <= 64) in place from Gram matrix G_bot = V_bot^T * V_bot.\n"
    "kernel void qr_larft_finish(\n"
    "  device const float *V [[buffer(0)]],\n"
    "  device const float *tau [[buffer(1)]],\n"
    "  device const float *Gbot [[buffer(2)]],\n"
    "  device float *T [[buffer(3)]],\n"
    "  constant qr_larft_params &p [[buffer(4)]],\n"
    "  ushort tid [[thread_index_in_threadgroup]]) {\n"
    "  uint jb = p.jb;\n"
    "  threadgroup float sT[64][65];\n"
    "  for (uint idx = tid; idx < jb * jb; idx += 64u) {\n"
    "    uint r = idx / jb, c = idx - r * jb;\n"
    "    float g = 0.0f;\n"
    "    if (r < c) {\n"
    "      g = (p.m > jb) ? Gbot[(ulong)r * p.ldg + c] : 0.0f;\n"
    "      g += V[(ulong)c * p.ldv + r];\n"
    "      for (uint k = c + 1u; k < jb; k++) {\n"
    "        g += V[(ulong)k * p.ldv + r] * V[(ulong)k * p.ldv + c];\n"
    "      }\n"
    "    }\n"
    "    sT[r][c] = g;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint j = 0u; j < jb; j++) {\n"
    "    float tj = tau[j];\n"
    "    float val = 0.0f;\n"
    "    if (tj != 0.0f && tid < j) {\n"
    "      float acc = 0.0f;\n"
    "      for (uint q = tid; q < j; q++) acc += sT[tid][q] * sT[q][j];\n"
    "      val = -tj * acc;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) sT[j][j] = tj;\n"
    "    if (tid < j) sT[tid][j] = val;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  }\n"
    "  for (uint idx = tid; idx < jb * jb; idx += 64u) {\n"
    "    uint r = idx / jb, c = idx - r * jb;\n"
    "    T[(ulong)r * p.ldt + c] = sT[r][c];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Checks diagonal entries of upper-triangular R for zero or non-finite.\n"
    "kernel void qr_check_diag(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device atomic_int *status [[buffer(1)]],\n"
    "  constant qr_diag_params &p [[buffer(2)]],\n"
    "  uint gid [[thread_position_in_grid]]) {\n"
    "  if (gid >= p.n) return;\n"
    "  float d = A[(ulong)gid * p.lda + gid];\n"
    "  if (!isfinite(d) || d == 0.0f) {\n"
    "    atomic_store_explicit(status, 1, memory_order_relaxed);\n"
    "  }\n"
    "}\n"
    "\n"
    "// Backward-stable Left Upper Non-1-Diag TRSM leaf (m <= 32, 64 threads / 64 cols).\n"
    "kernel void qr_trsm_upper32(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device float *B [[buffer(1)]],\n"
    "  constant qr_trsm_params &p [[buffer(2)]],\n"
    "  device const int *status [[buffer(3)]],\n"
    "  uint tg_x [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]]) {\n"
    "  if (status[0] != 0) return;\n"
    "  uint col = tg_x * 64u + tid;\n"
    "  uint m = p.m;\n"
    "  threadgroup float sA[32][33];\n"
    "  threadgroup float sB[32][65];\n"
    "  for (uint idx = tid; idx < m * m; idx += 64u) {\n"
    "    uint r = idx / m, c = idx - r * m;\n"
    "    sA[r][c] = A[(ulong)r * p.lda + c];\n"
    "  }\n"
    "  for (uint i = 0u; i < m; i++) {\n"
    "    sB[i][tid] = (col < p.n) ? B[(ulong)i * p.ldb + col] : 0.0f;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  if (col < p.n) {\n"
    "    for (uint step = 0u; step < m; step++) {\n"
    "      uint i = m - 1u - step;\n"
    "      float acc = sB[i][tid];\n"
    "      for (uint k = i + 1u; k < m; k++) acc -= sA[i][k] * sB[k][tid];\n"
    "      sB[i][tid] = acc / sA[i][i];\n"
    "    }\n"
    "    for (uint i = 0u; i < m; i++) B[(ulong)i * p.ldb + col] = sB[i][tid];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Backward-stable Left Upper Non-1-Diag TRSM leaf (32 < m <= 64, 128 threads / 64 cols).\n"
    "kernel void qr_trsm_upper64(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device float *B [[buffer(1)]],\n"
    "  constant qr_trsm_params &p [[buffer(2)]],\n"
    "  device const int *status [[buffer(3)]],\n"
    "  uint tg_x [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]]) {\n"
    "  if (status[0] != 0) return;\n"
    "  uint col_base = tg_x * 64u;\n"
    "  uint m = p.m;\n"
    "  uint m1 = m - 32u;\n"
    "  threadgroup float sA[32][36];\n"
    "  threadgroup float sB[64][68];\n"
    "  for (uint idx = tid; idx < 64u * 64u; idx += 128u) {\n"
    "    uint r = idx >> 6u, c = idx & 63u, gc = col_base + c;\n"
    "    sB[r][c] = (r < m && gc < p.n) ? B[(ulong)r * p.ldb + gc] : 0.0f;\n"
    "  }\n"
    "  for (uint idx = tid; idx < m1 * m1; idx += 128u) {\n"
    "    uint r = idx / m1, c = idx - r * m1;\n"
    "    sA[r][c] = A[(ulong)(32u + r) * p.lda + (32u + c)];\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  if (tid < 64u && col_base + tid < p.n) {\n"
    "    for (uint step = 0u; step < m1; step++) {\n"
    "      uint li = m1 - 1u - step;\n"
    "      float acc = sB[32u + li][tid];\n"
    "      for (uint k = li + 1u; k < m1; k++) acc -= sA[li][k] * sB[32u + k][tid];\n"
    "      sB[32u + li][tid] = acc / sA[li][li];\n"
    "    }\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint idx = tid; idx < 32u * 32u; idx += 128u) {\n"
    "    uint r = idx >> 5u, c = idx & 31u;\n"
    "    sA[r][c] = (c < m1) ? -A[(ulong)r * p.lda + (32u + c)] : 0.0f;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  {\n"
    "    uint sg = tid >> 5u, sgr = (sg >> 1u) * 16u, sgc = (sg & 1u) * 32u;\n"
    "    simdgroup_float8x8 c00, c01, c02, c03, c10, c11, c12, c13;\n"
    "    simdgroup_load(c00, &sB[sgr + 0u][sgc +  0u], 68);\n"
    "    simdgroup_load(c01, &sB[sgr + 0u][sgc +  8u], 68);\n"
    "    simdgroup_load(c02, &sB[sgr + 0u][sgc + 16u], 68);\n"
    "    simdgroup_load(c03, &sB[sgr + 0u][sgc + 24u], 68);\n"
    "    simdgroup_load(c10, &sB[sgr + 8u][sgc +  0u], 68);\n"
    "    simdgroup_load(c11, &sB[sgr + 8u][sgc +  8u], 68);\n"
    "    simdgroup_load(c12, &sB[sgr + 8u][sgc + 16u], 68);\n"
    "    simdgroup_load(c13, &sB[sgr + 8u][sgc + 24u], 68);\n"
    "    for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
    "      simdgroup_float8x8 a0, a1, b0, b1, b2, b3;\n"
    "      simdgroup_load(a0, &sA[sgr + 0u][kk], 36);\n"
    "      simdgroup_load(a1, &sA[sgr + 8u][kk], 36);\n"
    "      simdgroup_load(b0, &sB[32u + kk][sgc +  0u], 68);\n"
    "      simdgroup_load(b1, &sB[32u + kk][sgc +  8u], 68);\n"
    "      simdgroup_load(b2, &sB[32u + kk][sgc + 16u], 68);\n"
    "      simdgroup_load(b3, &sB[32u + kk][sgc + 24u], 68);\n"
    "      simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "      simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "      simdgroup_multiply_accumulate(c02, a0, b2, c02);\n"
    "      simdgroup_multiply_accumulate(c03, a0, b3, c03);\n"
    "      simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "      simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "      simdgroup_multiply_accumulate(c12, a1, b2, c12);\n"
    "      simdgroup_multiply_accumulate(c13, a1, b3, c13);\n"
    "    }\n"
    "    simdgroup_store(c00, &sB[sgr + 0u][sgc +  0u], 68);\n"
    "    simdgroup_store(c01, &sB[sgr + 0u][sgc +  8u], 68);\n"
    "    simdgroup_store(c02, &sB[sgr + 0u][sgc + 16u], 68);\n"
    "    simdgroup_store(c03, &sB[sgr + 0u][sgc + 24u], 68);\n"
    "    simdgroup_store(c10, &sB[sgr + 8u][sgc +  0u], 68);\n"
    "    simdgroup_store(c11, &sB[sgr + 8u][sgc +  8u], 68);\n"
    "    simdgroup_store(c12, &sB[sgr + 8u][sgc + 16u], 68);\n"
    "    simdgroup_store(c13, &sB[sgr + 8u][sgc + 24u], 68);\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint idx = tid; idx < 32u * 32u; idx += 128u) {\n"
    "    uint r = idx >> 5u, c = idx & 31u;\n"
    "    sA[r][c] = A[(ulong)r * p.lda + c];\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  if (tid < 64u && col_base + tid < p.n) {\n"
    "    for (uint step = 0u; step < 32u; step++) {\n"
    "      uint li = 31u - step;\n"
    "      float acc = sB[li][tid];\n"
    "      for (uint k = li + 1u; k < 32u; k++) acc -= sA[li][k] * sB[k][tid];\n"
    "      sB[li][tid] = acc / sA[li][li];\n"
    "    }\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint idx = tid; idx < m * 64u; idx += 128u) {\n"
    "    uint r = idx >> 6u, c = idx & 63u, gc = col_base + c;\n"
    "    if (gc < p.n) B[(ulong)r * p.ldb + gc] = sB[r][c];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Tier-1 Single-Pass Streaming GPU TSQR (n <= 64): 256 threads (8 simdgroups)/TG.\n"
    "// All 8 simdgroups cooperate across panel columns + named-scalar simdgroup_matrix.\n"
    "kernel void qr_tsqr_leaf64(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device float *Rout [[buffer(1)]],\n"
    "  constant qr_tsqr64_params &p [[buffer(2)]],\n"
    "  uint tg [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]],\n"
    "  ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "  ushort sgl [[thread_index_in_simdgroup]]) {\n"
    "  uint n = p.n;\n"
    "  ulong r0 = ((ulong)p.m * tg) / p.n_groups;\n"
    "  ulong r1 = ((ulong)p.m * (tg + 1u)) / p.n_groups;\n"
    "  threadgroup float sR[64][68];\n"
    "  threadgroup float sB[32][68];\n"
    "  threadgroup float sZ[16][52];\n"
    "  threadgroup float sT[16][20];\n"
    "  for (uint idx = tid; idx < 64u * 68u; idx += 256u) {\n"
    "    sR[idx / 68u][idx % 68u] = 0.0f;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (ulong row = r0; row < r1; row += 32ull) {\n"
    "    uint mb = (uint)min(32ull, r1 - row);\n"
    "    for (uint idx = tid; idx < 32u * 64u; idx += 256u) {\n"
    "      uint lr = idx >> 6u, lc = idx & 63u;\n"
    "      sB[lr][lc] = (lr < mb && lc < n) ? A[(row + lr) * p.lda + lc] : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint j0 = 0u; j0 < n; j0 += 16u) {\n"
    "      uint jb = min(16u, n - j0);\n"
    "      for (uint idx = tid; idx < 16u * 20u; idx += 256u) {\n"
    "        sT[idx / 20u][idx % 20u] = 0.0f;\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      for (uint c = 0u; c < jb; c++) {\n"
    "        uint col = j0 + c;\n"
    "        // Every simdgroup computes larfg locally so vc/tau_c are in registers immediately.\n"
    "        float bc = (sgl < mb) ? sB[sgl][col] : 0.0f;\n"
    "        float ss = simd_sum(bc * bc);\n"
    "        float alpha = sR[col][col];\n"
    "        if (ss == 0.0f) {\n"
    "          if (sg == 0u) {\n"
    "            sB[sgl][col] = 0.0f;\n"
    "            if (sgl == 0u) sT[c][c] = 0.0f;\n"
    "          }\n"
    "          threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "          continue;\n"
    "        }\n"
    "        float xnorm;\n"
    "        if (isfinite(ss) && ss >= 1e-34f && ss <= 1e34f) {\n"
    "          xnorm = sqrt(ss);\n"
    "        } else {\n"
    "          float mx = simd_max(fabs(bc));\n"
    "          float sc = (mx > 0.0f && isfinite(mx)) ? (bc / mx) : 0.0f;\n"
    "          xnorm = mx * sqrt(simd_sum(sc * sc));\n"
    "        }\n"
    "        float norm = qr_hypot(alpha, xnorm);\n"
    "        float beta = (alpha >= 0.0f) ? -norm : norm;\n"
    "        float tau_c = (beta != 0.0f) ? ((beta - alpha) / beta) : 0.0f;\n"
    "        float inv_s = (alpha - beta != 0.0f) ? (1.0f / (alpha - beta)) : 0.0f;\n"
    "        float vc = (sgl < mb) ? (bc * inv_s) : 0.0f;\n"
    "        if (sg == 0u) {\n"
    "          sB[sgl][col] = vc;\n"
    "          if (sgl == 0u) { sR[col][col] = beta; sT[c][c] = tau_c; }\n"
    "        }\n"
    "        // All 8 simdgroups update remaining panel columns AND compute T dots in parallel.\n"
    "        for (uint cc = c + 1u + sg; cc < jb; cc += 8u) {\n"
    "          uint gcol = j0 + cc;\n"
    "          float bcc = (sgl < mb) ? sB[sgl][gcol] : 0.0f;\n"
    "          float d = sR[col][gcol] + simd_sum(vc * bcc);\n"
    "          float w = -tau_c * d;\n"
    "          if (sgl == 0u) sR[col][gcol] += w;\n"
    "          if (sgl < mb) sB[sgl][gcol] = bcc + w * vc;\n"
    "        }\n"
    "        uint zrow = c & 1u;\n"
    "        for (uint prev = sg; prev < c; prev += 8u) {\n"
    "          float dp = simd_sum(sB[sgl][j0 + prev] * vc);\n"
    "          if (sgl == 0u) sZ[zrow][prev] = dp;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u && sgl < c) {\n"
    "          float acc = 0.0f;\n"
    "          for (uint q = sgl; q < c; q++) acc += sT[sgl][q] * sZ[zrow][q];\n"
    "          sT[sgl][c] = -tau_c * acc;\n"
    "        }\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      if (j0 + 16u < n) {\n"
    "        uint c_off = j0 + 16u;\n"
    "        uint rem_c = n - c_off;\n"
    "        uint sg_r = (sg >> 2u);\n"
    "        uint sg_c = (sg & 3u);\n"
    "        uint r8 = sg_r * 8u;\n"
    "        uint c_base = sg_c * 16u;\n"
    "        bool h0 = (sg_c < 3u && c_base < rem_c);\n"
    "        bool h1 = (sg_c < 3u && c_base + 8u < rem_c);\n"
    "        // Step 2a: sZ = sR[j0..j0+15, c_off..] + W^T * B_rem\n"
    "        if (h0) {\n"
    "          simdgroup_float8x8 z0, z1;\n"
    "          simdgroup_load(z0, &sR[j0 + r8][c_off + c_base], 68);\n"
    "          if (h1) simdgroup_load(z1, &sR[j0 + r8][c_off + c_base + 8u], 68);\n"
    "          for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
    "            simdgroup_float8x8 a0, b0, b1;\n"
    "            simdgroup_load(a0, &sB[kk][j0 + r8], 68, 0, true);\n"
    "            simdgroup_load(b0, &sB[kk][c_off + c_base], 68);\n"
    "            simdgroup_multiply_accumulate(z0, a0, b0, z0);\n"
    "            if (h1) {\n"
    "              simdgroup_load(b1, &sB[kk][c_off + c_base + 8u], 68);\n"
    "              simdgroup_multiply_accumulate(z1, a0, b1, z1);\n"
    "            }\n"
    "          }\n"
    "          simdgroup_store(z0, &sZ[r8][c_base], 52);\n"
    "          if (h1) simdgroup_store(z1, &sZ[r8][c_base + 8u], 52);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        // Step 2b: w = T^T * sZ\n"
    "        simdgroup_float8x8 w0 = simdgroup_float8x8(0.0f);\n"
    "        simdgroup_float8x8 w1 = simdgroup_float8x8(0.0f);\n"
    "        if (h0) {\n"
    "          for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "            simdgroup_float8x8 t0, q0, q1;\n"
    "            simdgroup_load(t0, &sT[kk][r8], 20, 0, true);\n"
    "            simdgroup_load(q0, &sZ[kk][c_base], 52);\n"
    "            simdgroup_multiply_accumulate(w0, t0, q0, w0);\n"
    "            if (h1) {\n"
    "              simdgroup_load(q1, &sZ[kk][c_base + 8u], 52);\n"
    "              simdgroup_multiply_accumulate(w1, t0, q1, w1);\n"
    "            }\n"
    "          }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (h0) {\n"
    "          simdgroup_store(w0, &sZ[r8][c_base], 52);\n"
    "          if (h1) simdgroup_store(w1, &sZ[r8][c_base + 8u], 52);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        // Step 2c: sR -= sZ; negate sZ in place; sB += W * (-sZ)\n"
    "        for (uint idx = tid; idx < 16u * rem_c; idx += 256u) {\n"
    "          uint lr = idx / rem_c, lc = idx - lr * rem_c;\n"
    "          float zv = sZ[lr][lc];\n"
    "          sR[j0 + lr][c_off + lc] -= zv;\n"
    "          sZ[lr][lc] = -zv;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (h0) {\n"
    "          uint r16 = sg_r * 16u;\n"
    "          simdgroup_float8x8 c00, c01, c10, c11;\n"
    "          simdgroup_load(c00, &sB[r16 + 0u][c_off + c_base], 68);\n"
    "          simdgroup_load(c10, &sB[r16 + 8u][c_off + c_base], 68);\n"
    "          if (h1) {\n"
    "            simdgroup_load(c01, &sB[r16 + 0u][c_off + c_base + 8u], 68);\n"
    "            simdgroup_load(c11, &sB[r16 + 8u][c_off + c_base + 8u], 68);\n"
    "          }\n"
    "          for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, &sB[r16 + 0u][j0 + kk], 68);\n"
    "            simdgroup_load(a1, &sB[r16 + 8u][j0 + kk], 68);\n"
    "            simdgroup_load(b0, &sZ[kk][c_base], 52);\n"
    "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "            if (h1) {\n"
    "              simdgroup_load(b1, &sZ[kk][c_base + 8u], 52);\n"
    "              simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "              simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "            }\n"
    "          }\n"
    "          simdgroup_store(c00, &sB[r16 + 0u][c_off + c_base], 68);\n"
    "          simdgroup_store(c10, &sB[r16 + 8u][c_off + c_base], 68);\n"
    "          if (h1) {\n"
    "            simdgroup_store(c01, &sB[r16 + 0u][c_off + c_base + 8u], 68);\n"
    "            simdgroup_store(c11, &sB[r16 + 8u][c_off + c_base + 8u], 68);\n"
    "          }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  // Write n x n upper-triangular R (with optional sign canonicalization).\n"
    "  device float *dst = Rout + (ulong)tg * n * p.ldr;\n"
    "  for (uint idx = tid; idx < n * n; idx += 256u) {\n"
    "    uint r = idx / n, c = idx - r * n;\n"
    "    float v = (c >= r) ? sR[r][c] : 0.0f;\n"
    "    if (p.canonical != 0u && c >= r && sR[r][r] < 0.0f) v = -v;\n"
    "    dst[(ulong)r * p.ldr + c] = v;\n"
    "  }\n"
    "}\n"
    "\n"
    "// Tier-2 Batched Blocked GPU TSQR (64 < n <= 256)\n"
    "kernel void qr_tsqr_batch_zero(\n"
    "  device float *W [[buffer(0)]],\n"
    "  constant qr_tsqr_batch_params &p [[buffer(1)]],\n"
    "  uint3 gid [[thread_position_in_grid]]) {\n"
    "  if (gid.z >= p.n_leaves || gid.y >= p.n || gid.x >= p.n) return;\n"
    "  W[(ulong)gid.z * p.dst_stride + (ulong)gid.y * p.ldw + gid.x] = 0.0f;\n"
    "}\n"
    "\n"
    "kernel void qr_tsqr_batch_load(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device float *W [[buffer(1)]],\n"
    "  constant qr_tsqr_batch_params &p [[buffer(2)]],\n"
    "  uint3 gid [[thread_position_in_grid]]) {\n"
    "  uint g = gid.z, lr = gid.y, c = gid.x;\n"
    "  if (g >= p.n_leaves || lr >= p.mb || c >= p.n) return;\n"
    "  ulong r0 = ((ulong)p.m * g) / p.n_leaves;\n"
    "  ulong r1 = ((ulong)p.m * (g + 1u)) / p.n_leaves;\n"
    "  ulong gr = r0 + (ulong)p.chunk_idx * p.mb + lr;\n"
    "  float v = (gr < r1) ? A[gr * p.lda + c] : 0.0f;\n"
    "  W[(ulong)g * p.dst_stride + (ulong)(p.n + lr) * p.ldw + c] = v;\n"
    "}\n"
    "\n"
    "kernel void qr_tsqr_batch_stack(\n"
    "  device float *W [[buffer(0)]],\n"
    "  constant qr_tsqr_batch_params &p [[buffer(1)]],\n"
    "  uint3 gid [[thread_position_in_grid]]) {\n"
    "  // k-way tree stack: p.n_leaves = groups, p.chunk_idx = lstride,\n"
    "  // p.n_chunks = fan, p.j0 = active_leaves, p.mb = (fan - 1) * n.\n"
    "  uint grp = gid.z, lr = gid.y, c = gid.x;\n"
    "  if (grp >= p.n_leaves || lr >= p.mb || c >= p.n) return;\n"
    "  uint fan = p.n_chunks;\n"
    "  uint ch = 1u + (lr / p.n);\n"
    "  uint r = lr - (ch - 1u) * p.n;\n"
    "  uint src_logical = grp * fan + ch;\n"
    "  ulong dst_g = (ulong)(grp * fan * p.chunk_idx) * p.dst_stride;\n"
    "  float v = 0.0f;\n"
    "  if (src_logical < p.j0 && c >= r) {\n"
    "    ulong src_g = (ulong)(src_logical * p.chunk_idx) * p.src_stride;\n"
    "    v = W[src_g + (ulong)r * p.ldw + c];\n"
    "  }\n"
    "  W[dst_g + (ulong)(p.n + lr) * p.ldw + c] = v;\n"
    "}\n"
    "\n"
    "// Register-resident batched TPQRT panel (jb <= 16, mb <= 512, 256 threads/TG, 2.8 KiB smem).\n"
    "// Dedicated jb==16 packed_float4 unrolled fast path guarantees zero register spill.\n"
    "kernel void qr_tsqr_tp_panel32(\n"
    "  device float *W [[buffer(0)]],\n"
    "  device float *T [[buffer(1)]],\n"
    "  constant qr_tsqr_batch_params &p [[buffer(2)]],\n"
    "  uint g [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]],\n"
    "  ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "  ushort sgl [[thread_index_in_simdgroup]]) {\n"
    "  if (g >= p.n_leaves) return;\n"
    "  uint leaf_idx = g * p.chunk_idx;\n"
    "  device float *Wg = W + (ulong)leaf_idx * p.dst_stride;\n"
    "  device float *Bg = Wg + (ulong)p.n * p.ldw;\n"
    "  device float *Tg = T + (ulong)g * 16u * p.ldt;\n"
    "  uint jb = p.jb, mb = p.mb, j0 = p.j0;\n"
    "  threadgroup float sRd[16][17];\n"
    "  threadgroup float sT[16][17];\n"
    "  threadgroup float sRed[8][16];\n"
    "  threadgroup float sW[16];\n"
    "  threadgroup float g_tau, g_inv;\n"
    "  uint row0 = tid, row1 = tid + 256u;\n"
    "  bool h0 = (row0 < mb), h1 = (row1 < mb);\n"
    "  device float *b0 = Bg + (ulong)row0 * p.ldw + j0;\n"
    "  device float *b1 = Bg + (ulong)row1 * p.ldw + j0;\n"
    "  float r0[16], r1[16];\n"
    "  if (jb == 16u) {\n"
    "    if (h0) {\n"
    "      packed_float4 v0 = *(device const packed_float4 *)(b0 + 0u);\n"
    "      packed_float4 v1 = *(device const packed_float4 *)(b0 + 4u);\n"
    "      packed_float4 v2 = *(device const packed_float4 *)(b0 + 8u);\n"
    "      packed_float4 v3 = *(device const packed_float4 *)(b0 + 12u);\n"
    "      r0[0]=v0.x; r0[1]=v0.y; r0[2]=v0.z; r0[3]=v0.w;\n"
    "      r0[4]=v1.x; r0[5]=v1.y; r0[6]=v1.z; r0[7]=v1.w;\n"
    "      r0[8]=v2.x; r0[9]=v2.y; r0[10]=v2.z; r0[11]=v2.w;\n"
    "      r0[12]=v3.x; r0[13]=v3.y; r0[14]=v3.z; r0[15]=v3.w;\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (uint cc = 0u; cc < 16u; cc++) r0[cc] = 0.0f;\n"
    "    }\n"
    "    if (h1) {\n"
    "      packed_float4 v0 = *(device const packed_float4 *)(b1 + 0u);\n"
    "      packed_float4 v1 = *(device const packed_float4 *)(b1 + 4u);\n"
    "      packed_float4 v2 = *(device const packed_float4 *)(b1 + 8u);\n"
    "      packed_float4 v3 = *(device const packed_float4 *)(b1 + 12u);\n"
    "      r1[0]=v0.x; r1[1]=v0.y; r1[2]=v0.z; r1[3]=v0.w;\n"
    "      r1[4]=v1.x; r1[5]=v1.y; r1[6]=v1.z; r1[7]=v1.w;\n"
    "      r1[8]=v2.x; r1[9]=v2.y; r1[10]=v2.z; r1[11]=v2.w;\n"
    "      r1[12]=v3.x; r1[13]=v3.y; r1[14]=v3.z; r1[15]=v3.w;\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (uint cc = 0u; cc < 16u; cc++) r1[cc] = 0.0f;\n"
    "    }\n"
    "  } else {\n"
    "    #pragma unroll\n"
    "    for (uint cc = 0u; cc < 16u; cc++) {\n"
    "      r0[cc] = (h0 && cc < jb) ? b0[cc] : 0.0f;\n"
    "      r1[cc] = (h1 && cc < jb) ? b1[cc] : 0.0f;\n"
    "    }\n"
    "  }\n"
    "  {\n"
    "    uint rr = tid >> 4u, cc = tid & 15u;\n"
    "    sT[rr][cc] = 0.0f;\n"
    "    sRd[rr][cc] = (rr < jb && cc < jb) ? Wg[(ulong)(j0 + rr) * p.ldw + (j0 + cc)] : 0.0f;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  #pragma unroll\n"
    "  for (uint c = 0u; c < 16u; c++) {\n"
    "    float bc0 = r0[c], bc1 = r1[c];\n"
    "    float ss = simd_sum(bc0 * bc0 + bc1 * bc1);\n"
    "    if (sgl == 0u) sRed[sg][0] = ss;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "      float tot = simd_sum((sgl < 8u) ? sRed[sgl][0] : 0.0f);\n"
    "      if (sgl == 0u) sRed[0][0] = tot;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float tot_ss = sRed[0][0];\n"
    "    float xnorm = 0.0f;\n"
    "    if (tot_ss == 0.0f || c >= jb) {\n"
    "      xnorm = 0.0f;\n"
    "    } else if (isfinite(tot_ss) && tot_ss >= 1e-34f && tot_ss <= 1e34f) {\n"
    "      xnorm = sqrt(tot_ss);\n"
    "    } else {\n"
    "      float lm = simd_max(fmax(fabs(bc0), fabs(bc1)));\n"
    "      if (sgl == 0u) sRed[sg][0] = lm;\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      if (sg == 0u) {\n"
    "        float gm = simd_max((sgl < 8u) ? sRed[sgl][0] : 0.0f);\n"
    "        if (sgl == 0u) sRed[0][0] = gm;\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      float gm = sRed[0][0];\n"
    "      float sc0 = (gm > 0.0f && isfinite(gm)) ? (bc0 / gm) : 0.0f;\n"
    "      float sc1 = (gm > 0.0f && isfinite(gm)) ? (bc1 / gm) : 0.0f;\n"
    "      float scs = simd_sum(sc0 * sc0 + sc1 * sc1);\n"
    "      if (sgl == 0u) sRed[sg][0] = scs;\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      if (sg == 0u) {\n"
    "        float gs = simd_sum((sgl < 8u) ? sRed[sgl][0] : 0.0f);\n"
    "        if (sgl == 0u) sRed[0][0] = gs;\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      xnorm = gm * sqrt(sRed[0][0]);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "      if (xnorm == 0.0f || c >= jb) {\n"
    "        sT[c][c] = 0.0f; g_tau = 0.0f; g_inv = 0.0f;\n"
    "      } else {\n"
    "        float alpha = sRd[c][c];\n"
    "        float norm = qr_hypot(alpha, xnorm);\n"
    "        float beta = (alpha >= 0.0f) ? -norm : norm;\n"
    "        float tc = (beta - alpha) / beta;\n"
    "        sRd[c][c] = beta; sT[c][c] = tc;\n"
    "        g_tau = tc; g_inv = 1.0f / (alpha - beta);\n"
    "      }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float tc = g_tau;\n"
    "    if (tc != 0.0f) {\n"
    "      float inv = g_inv;\n"
    "      float vc0 = bc0 * inv, vc1 = bc1 * inv;\n"
    "      r0[c] = vc0; r1[c] = vc1;\n"
    "      #pragma unroll\n"
    "      for (uint cc = 0u; cc < 16u; cc++) {\n"
    "        if (cc != c) {\n"
    "          float dp = simd_sum(vc0 * r0[cc] + vc1 * r1[cc]);\n"
    "          if (sgl == 0u) sRed[sg][cc] = dp;\n"
    "        }\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      if (tid < jb && tid != c) {\n"
    "        float tot = sRed[0][tid] + sRed[1][tid] + sRed[2][tid] + sRed[3][tid] +\n"
    "                    sRed[4][tid] + sRed[5][tid] + sRed[6][tid] + sRed[7][tid];\n"
    "        if (tid > c) {\n"
    "          float w = -tc * (sRd[c][tid] + tot);\n"
    "          sRd[c][tid] += w;\n"
    "          sW[tid] = w;\n"
    "        } else {\n"
    "          sW[tid] = tot;\n"
    "        }\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      #pragma unroll\n"
    "      for (uint cc = c + 1u; cc < 16u; cc++) {\n"
    "        float w = (cc < jb) ? sW[cc] : 0.0f;\n"
    "        r0[cc] += w * vc0;\n"
    "        r1[cc] += w * vc1;\n"
    "      }\n"
    "      if (tid < c) {\n"
    "        float acc = 0.0f;\n"
    "        for (uint q = tid; q < c; q++) acc += sT[tid][q] * sW[q];\n"
    "        sT[tid][c] = -tc * acc;\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "  }\n"
    "  if (jb == 16u) {\n"
    "    if (h0) {\n"
    "      *(device packed_float4 *)(b0 + 0u) = packed_float4(r0[0], r0[1], r0[2], r0[3]);\n"
    "      *(device packed_float4 *)(b0 + 4u) = packed_float4(r0[4], r0[5], r0[6], r0[7]);\n"
    "      *(device packed_float4 *)(b0 + 8u) = packed_float4(r0[8], r0[9], r0[10], r0[11]);\n"
    "      *(device packed_float4 *)(b0 + 12u) = packed_float4(r0[12], r0[13], r0[14], r0[15]);\n"
    "    }\n"
    "    if (h1) {\n"
    "      *(device packed_float4 *)(b1 + 0u) = packed_float4(r1[0], r1[1], r1[2], r1[3]);\n"
    "      *(device packed_float4 *)(b1 + 4u) = packed_float4(r1[4], r1[5], r1[6], r1[7]);\n"
    "      *(device packed_float4 *)(b1 + 8u) = packed_float4(r1[8], r1[9], r1[10], r1[11]);\n"
    "      *(device packed_float4 *)(b1 + 12u) = packed_float4(r1[12], r1[13], r1[14], r1[15]);\n"
    "    }\n"
    "  } else {\n"
    "    #pragma unroll\n"
    "    for (uint cc = 0u; cc < 16u; cc++) {\n"
    "      if (h0 && cc < jb) b0[cc] = r0[cc];\n"
    "      if (h1 && cc < jb) b1[cc] = r1[cc];\n"
    "    }\n"
    "  }\n"
    "  {\n"
    "    uint rr = tid >> 4u, cc = tid & 15u;\n"
    "    if (rr < jb && cc < jb && cc >= rr) Wg[(ulong)(j0 + rr) * p.ldw + (j0 + cc)] = sRd[rr][cc];\n"
    "    Tg[(ulong)rr * p.ldt + cc] = sT[rr][cc];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Batched TPQRT Z = T^T * (R12 + W^T * B2) and R12 -= Z (16x32 tile/TG, 7 KiB smem).\n"
    "kernel void qr_tsqr_tp_z32(\n"
    "  device float *W [[buffer(0)]],\n"
    "  device const float *T [[buffer(1)]],\n"
    "  device float *Zout [[buffer(2)]],\n"
    "  constant qr_tsqr_batch_params &p [[buffer(3)]],\n"
    "  uint2 grp [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]],\n"
    "  ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
    "  uint g = grp.y;\n"
    "  uint c_off = p.j0 + p.jb + grp.x * 32u;\n"
    "  if (g >= p.n_leaves || c_off >= p.n) return;\n"
    "  uint rem_c = min(32u, p.n - c_off);\n"
    "  uint jb = p.jb, mb = p.mb, j0 = p.j0;\n"
    "  uint leaf_idx = g * p.chunk_idx;\n"
    "  device float *Wg = W + (ulong)leaf_idx * p.dst_stride;\n"
    "  device const float *Bg = Wg + (ulong)p.n * p.ldw;\n"
    "  device const float *Tg = T + (ulong)g * 16u * p.ldt;\n"
    "  device float *Zg = Zout + (ulong)g * 16u * p.ldw;\n"
    "  threadgroup float sA[16][20];\n"
    "  threadgroup float sB[16][36];\n"
    "  threadgroup float sC[16][36];\n"
    "  threadgroup float sT[16][20];\n"
    "  for (uint idx = tid; idx < 16u * 32u; idx += 128u) {\n"
    "    uint r = idx >> 5u, c = idx & 31u;\n"
    "    sC[r][c] = (r < jb && c < rem_c) ? Wg[(ulong)(j0 + r) * p.ldw + (c_off + c)] : 0.0f;\n"
    "  }\n"
    "  for (uint idx = tid; idx < 16u * 16u; idx += 128u) {\n"
    "    uint r = idx >> 4u, c = idx & 15u;\n"
    "    sT[r][c] = (r < jb && c < jb) ? Tg[(ulong)r * p.ldt + c] : 0.0f;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  uint sgr = (sg >> 1u) * 8u, sgc = (sg & 1u) * 16u;\n"
    "  simdgroup_float8x8 z0, z1;\n"
    "  simdgroup_load(z0, &sC[sgr][sgc + 0u], 36);\n"
    "  simdgroup_load(z1, &sC[sgr][sgc + 8u], 36);\n"
    "  for (uint k0 = 0u; k0 < mb; k0 += 16u) {\n"
    "    for (uint idx = tid; idx < 16u * 16u; idx += 128u) {\n"
    "      uint lr = idx >> 4u, lc = idx & 15u;\n"
    "      uint gr = k0 + lr;\n"
    "      sA[lr][lc] = (gr < mb && lc < jb) ? Bg[(ulong)gr * p.ldw + (j0 + lc)] : 0.0f;\n"
    "    }\n"
    "    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {\n"
    "      uint lr = idx >> 5u, lc = idx & 31u;\n"
    "      uint gr = k0 + lr;\n"
    "      sB[lr][lc] = (gr < mb && lc < rem_c) ? Bg[(ulong)gr * p.ldw + (c_off + lc)] : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "      simdgroup_float8x8 a0, b0, b1;\n"
    "      simdgroup_load(a0, &sA[kk][sgr], 20, 0, true);\n"
    "      simdgroup_load(b0, &sB[kk][sgc + 0u], 36);\n"
    "      simdgroup_load(b1, &sB[kk][sgc + 8u], 36);\n"
    "      simdgroup_multiply_accumulate(z0, a0, b0, z0);\n"
    "      simdgroup_multiply_accumulate(z1, a0, b1, z1);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  }\n"
    "  simdgroup_store(z0, &sC[sgr][sgc + 0u], 36);\n"
    "  simdgroup_store(z1, &sC[sgr][sgc + 8u], 36);\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  simdgroup_float8x8 w0 = simdgroup_float8x8(0.0f), w1 = simdgroup_float8x8(0.0f);\n"
    "  for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "    simdgroup_float8x8 t0, q0, q1;\n"
    "    simdgroup_load(t0, &sT[kk][sgr], 20, 0, true);\n"
    "    simdgroup_load(q0, &sC[kk][sgc + 0u], 36);\n"
    "    simdgroup_load(q1, &sC[kk][sgc + 8u], 36);\n"
    "    simdgroup_multiply_accumulate(w0, t0, q0, w0);\n"
    "    simdgroup_multiply_accumulate(w1, t0, q1, w1);\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  simdgroup_store(w0, &sC[sgr][sgc + 0u], 36);\n"
    "  simdgroup_store(w1, &sC[sgr][sgc + 8u], 36);\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint idx = tid; idx < jb * rem_c; idx += 128u) {\n"
    "    uint r = idx / rem_c, c = idx - r * rem_c;\n"
    "    float zv = sC[r][c];\n"
    "    Wg[(ulong)(j0 + r) * p.ldw + (c_off + c)] -= zv;\n"
    "    Zg[(ulong)r * p.ldw + (c_off + c)] = zv;\n"
    "  }\n"
    "}\n"
    "\n"
    "// Batched TPQRT B2 -= W * Z (64x32 tile/TG, 16 KiB smem, named-scalar simdgroup_matrix).\n"
    "kernel void qr_tsqr_tp_upd32(\n"
    "  device float *W [[buffer(0)]],\n"
    "  device const float *Z [[buffer(1)]],\n"
    "  constant qr_tsqr_batch_params &p [[buffer(2)]],\n"
    "  uint3 grp [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]],\n"
    "  ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
    "  uint g = grp.z;\n"
    "  uint r_off = grp.y * 64u;\n"
    "  uint c_off = p.j0 + p.jb + grp.x * 32u;\n"
    "  if (g >= p.n_leaves || r_off >= p.mb || c_off >= p.n) return;\n"
    "  uint rem_r = min(64u, p.mb - r_off), rem_c = min(32u, p.n - c_off);\n"
    "  uint jb = p.jb, j0 = p.j0;\n"
    "  uint leaf_idx = g * p.chunk_idx;\n"
    "  device float *Bg = W + (ulong)leaf_idx * p.dst_stride + (ulong)p.n * p.ldw;\n"
    "  device const float *Zg = Z + (ulong)g * 16u * p.ldw;\n"
    "  threadgroup float sA[64][20];\n"
    "  threadgroup float sB[16][36];\n"
    "  threadgroup float sC[64][36];\n"
    "  for (uint idx = tid; idx < 64u * 16u; idx += 128u) {\n"
    "    uint r = idx >> 4u, c = idx & 15u;\n"
    "    sA[r][c] = (r < rem_r && c < jb) ? Bg[(ulong)(r_off + r) * p.ldw + (j0 + c)] : 0.0f;\n"
    "  }\n"
    "  for (uint idx = tid; idx < 16u * 32u; idx += 128u) {\n"
    "    uint r = idx >> 5u, c = idx & 31u;\n"
    "    sB[r][c] = (r < jb && c < rem_c) ? Zg[(ulong)r * p.ldw + (c_off + c)] : 0.0f;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  uint sgr = (sg >> 1u) * 32u, sgc = (sg & 1u) * 16u;\n"
    "  simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f), c11 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 c20 = simdgroup_float8x8(0.0f), c21 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 c30 = simdgroup_float8x8(0.0f), c31 = simdgroup_float8x8(0.0f);\n"
    "  for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "    simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
    "    simdgroup_load(a0, &sA[sgr + 0u][kk], 20);\n"
    "    simdgroup_load(a1, &sA[sgr + 8u][kk], 20);\n"
    "    simdgroup_load(a2, &sA[sgr + 16u][kk], 20);\n"
    "    simdgroup_load(a3, &sA[sgr + 24u][kk], 20);\n"
    "    simdgroup_load(b0, &sB[kk][sgc + 0u], 36);\n"
    "    simdgroup_load(b1, &sB[kk][sgc + 8u], 36);\n"
    "    simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "    simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "    simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "    simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "    simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
    "    simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
    "    simdgroup_multiply_accumulate(c30, a3, b0, c30);\n"
    "    simdgroup_multiply_accumulate(c31, a3, b1, c31);\n"
    "  }\n"
    "  simdgroup_store(c00, &sC[sgr + 0u][sgc + 0u], 36);\n"
    "  simdgroup_store(c01, &sC[sgr + 0u][sgc + 8u], 36);\n"
    "  simdgroup_store(c10, &sC[sgr + 8u][sgc + 0u], 36);\n"
    "  simdgroup_store(c11, &sC[sgr + 8u][sgc + 8u], 36);\n"
    "  simdgroup_store(c20, &sC[sgr + 16u][sgc + 0u], 36);\n"
    "  simdgroup_store(c21, &sC[sgr + 16u][sgc + 8u], 36);\n"
    "  simdgroup_store(c30, &sC[sgr + 24u][sgc + 0u], 36);\n"
    "  simdgroup_store(c31, &sC[sgr + 24u][sgc + 8u], 36);\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint idx = tid; idx < rem_r * rem_c; idx += 128u) {\n"
    "    uint r = idx / rem_c, c = idx - r * rem_c;\n"
    "    Bg[(ulong)(r_off + r) * p.ldw + (c_off + c)] -= sC[r][c];\n"
    "  }\n"
    "}\n"
    "\n"
    "// Extracts canonical upper-triangular R (non-negative diagonal, zero below).\n"
    "kernel void qr_copy_r_f32(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device float *Rout [[buffer(1)]],\n"
    "  constant qr_copy_r_params &p [[buffer(2)]],\n"
    "  uint2 gid [[thread_position_in_grid]]) {\n"
    "  if (gid.y >= p.n || gid.x >= p.n) return;\n"
    "  float v = (gid.x >= gid.y) ? A[(ulong)gid.y * p.lda + gid.x] : 0.0f;\n"
    "  if (p.canonical != 0u && gid.x >= gid.y && A[(ulong)gid.y * p.lda + gid.y] < 0.0f) {\n"
    "    v = -v;\n"
    "  }\n"
    "  Rout[(ulong)gid.y * p.ldr + gid.x] = v;\n"
    "}\n"
    "\n"
    "// Copies m x n matrix A (lda) -> dst (ldd) on GPU (supports private buffers).\n"
    "kernel void qr_copy_mat_f32(\n"
    "  device const float *src [[buffer(0)]],\n"
    "  device float *dst [[buffer(1)]],\n"
    "  constant qr_trsm_params &p [[buffer(2)]],\n"
    "  uint2 gid [[thread_position_in_grid]]) {\n"
    "  if (gid.y >= p.m || gid.x >= p.n) return;\n"
    "  dst[(ulong)gid.y * p.ldb + gid.x] = src[(ulong)gid.y * p.lda + gid.x];\n"
    "}\n";

// ---------------------------------------------------------------------------
// Engine Handle & Per-Device Pipeline Cache
// ---------------------------------------------------------------------------

typedef struct qr_pso_bundle {
    uint64_t registry_id;
    id<MTLComputePipelineState> gemm64_nn;   // 64x64x16 NN (C -= V*W or TRSM)
    id<MTLComputePipelineState> gemm64_tn;   // 64x64x16 TN (W = V^T*C, jb>=64)
    id<MTLComputePipelineState> gemm32_nn;   // 32x32x16 NN (small grids)
    id<MTLComputePipelineState> gemm32x64_tn; // 32x64x16 TN (W = V^T*C, split-K)
    id<MTLComputePipelineState> gemm32x64_nn; // 32x64x16 NN (W2 = T*W1)
    id<MTLComputePipelineState> reduce_pso;
    id<MTLComputePipelineState> panel_pack_pso;
    id<MTLComputePipelineState> panel_unpack_pso;
    id<MTLComputePipelineState> panel_pso;
    id<MTLComputePipelineState> larft_pso;
    id<MTLComputePipelineState> diag_pso;
    id<MTLComputePipelineState> trsm32_pso;
    id<MTLComputePipelineState> trsm64_pso;
    id<MTLComputePipelineState> tsqr64_pso;
    id<MTLComputePipelineState> tsqr_bzero_pso;
    id<MTLComputePipelineState> tsqr_bload_pso;
    id<MTLComputePipelineState> tsqr_bstack_pso;
    id<MTLComputePipelineState> tsqr_bpanel_pso;
    id<MTLComputePipelineState> tsqr_bz_pso;
    id<MTLComputePipelineState> tsqr_bupd_pso;
    id<MTLComputePipelineState> copy_r_pso;
    id<MTLComputePipelineState> copy_mat_pso;
} qr_pso_bundle;

static pthread_mutex_t g_qr_pso_mu = PTHREAD_MUTEX_INITIALIZER;
static qr_pso_bundle g_qr_pso_cache[4];
static size_t g_qr_pso_cnt = 0u;

struct bm_gpu_qr {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t sig;
    bm_qr_mode mode;
    pthread_mutex_t lock;

    id<MTLComputePipelineState> gemm64_nn;
    id<MTLComputePipelineState> gemm64_tn;
    id<MTLComputePipelineState> gemm32_nn;
    id<MTLComputePipelineState> gemm32x64_tn;
    id<MTLComputePipelineState> gemm32x64_nn;
    id<MTLComputePipelineState> reduce_pso;
    id<MTLComputePipelineState> panel_pack_pso;
    id<MTLComputePipelineState> panel_unpack_pso;
    id<MTLComputePipelineState> panel_pso;
    id<MTLComputePipelineState> larft_pso;
    id<MTLComputePipelineState> diag_pso;
    id<MTLComputePipelineState> trsm32_pso;
    id<MTLComputePipelineState> trsm64_pso;
    id<MTLComputePipelineState> tsqr64_pso;
    id<MTLComputePipelineState> tsqr_bzero_pso;
    id<MTLComputePipelineState> tsqr_bload_pso;
    id<MTLComputePipelineState> tsqr_bstack_pso;
    id<MTLComputePipelineState> tsqr_bpanel_pso;
    id<MTLComputePipelineState> tsqr_bz_pso;
    id<MTLComputePipelineState> tsqr_bupd_pso;
    id<MTLComputePipelineState> copy_r_pso;
    id<MTLComputePipelineState> copy_mat_pso;

    id<MTLBuffer> zero_status; // 4B shared zero
    id<MTLBuffer> status_buf;  // 4B shared status
    id<MTLBuffer> t_buf[2];    // ping-pong shared T buffers (up to 256x256)
    id<MTLBuffer> panel_buf;   // private packed column-major panel (16 x m)
    size_t panel_cap;
    id<MTLBuffer> w1_buf;      // private scratch for W1 / split-K partials
    size_t w1_cap;
    id<MTLBuffer> w2_buf;      // private scratch for W2
    size_t w2_cap;
    id<MTLBuffer> g_buf;       // private scratch for Gram / TSQR leaves
    size_t g_cap;
    id<MTLBuffer> tsqr_t_buf;  // private scratch for batched TSQR T/Z
    size_t tsqr_t_cap;
    id<MTLBuffer> tau_tmp_buf; // private tau buffer for pure-GPU SGELS/TSQR
    size_t tau_tmp_cap;

    float forced_split;
    double auto_gpu_frac;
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
                    : "Metal QR shader compilation failed");
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "Metal QR shader function missing");
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err ? err.localizedDescription.UTF8String
                    : "Metal QR pipeline creation failed");
        return nil;
    }
    return pso;
}

static bm_status acquire_qr_pso(id<MTLDevice> dev, bm_gpu_qr *eng, char *msg,
                                size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_qr_pso_mu);
    for (size_t i = 0u; i < g_qr_pso_cnt; i++) {
        if (g_qr_pso_cache[i].registry_id == rid) {
            qr_pso_bundle *s = &g_qr_pso_cache[i];
            eng->gemm64_nn = s->gemm64_nn;
            eng->gemm64_tn = s->gemm64_tn;
            eng->gemm32_nn = s->gemm32_nn;
            eng->gemm32x64_tn = s->gemm32x64_tn;
            eng->gemm32x64_nn = s->gemm32x64_nn;
            eng->reduce_pso = s->reduce_pso;
            eng->panel_pack_pso = s->panel_pack_pso;
            eng->panel_unpack_pso = s->panel_unpack_pso;
            eng->panel_pso = s->panel_pso;
            eng->larft_pso = s->larft_pso;
            eng->diag_pso = s->diag_pso;
            eng->trsm32_pso = s->trsm32_pso;
            eng->trsm64_pso = s->trsm64_pso;
            eng->tsqr64_pso = s->tsqr64_pso;
            eng->tsqr_bzero_pso = s->tsqr_bzero_pso;
            eng->tsqr_bload_pso = s->tsqr_bload_pso;
            eng->tsqr_bstack_pso = s->tsqr_bstack_pso;
            eng->tsqr_bpanel_pso = s->tsqr_bpanel_pso;
            eng->tsqr_bz_pso = s->tsqr_bz_pso;
            eng->tsqr_bupd_pso = s->tsqr_bupd_pso;
            eng->copy_r_pso = s->copy_r_pso;
            eng->copy_mat_pso = s->copy_mat_pso;
            pthread_mutex_unlock(&g_qr_pso_mu);
            return BM_OK;
        }
    }
    pthread_mutex_unlock(&g_qr_pso_mu);

    eng->gemm64_nn = compile_one(
        dev,
        build_qr_gemm_msl(64u, 64u, 16u, 2u, 2u, 4u, 4u, 0u, 0u, @"qr_g64_nn"),
        @"qr_g64_nn", msg, msg_sz);
    if (eng->gemm64_nn == nil) {
        return BM_ERR_METAL;
    }
    eng->gemm64_tn = compile_one(
        dev,
        build_qr_gemm_msl(64u, 64u, 16u, 2u, 2u, 4u, 4u, 1u, 0u, @"qr_g64_tn"),
        @"qr_g64_tn", msg, msg_sz);
    if (eng->gemm64_tn == nil) {
        return BM_ERR_METAL;
    }
    eng->gemm32_nn = compile_one(
        dev,
        build_qr_gemm_msl(32u, 32u, 16u, 2u, 2u, 4u, 4u, 0u, 0u, @"qr_g32_nn"),
        @"qr_g32_nn", msg, msg_sz);
    if (eng->gemm32_nn == nil) {
        return BM_ERR_METAL;
    }
    eng->gemm32x64_tn = compile_one(
        dev,
        build_qr_gemm_msl(32u, 64u, 16u, 2u, 2u, 4u, 4u, 1u, 0u, @"qr_g32x64_tn"),
        @"qr_g32x64_tn", msg, msg_sz);
    if (eng->gemm32x64_tn == nil) {
        return BM_ERR_METAL;
    }
    eng->gemm32x64_nn = compile_one(
        dev,
        build_qr_gemm_msl(32u, 64u, 16u, 2u, 2u, 4u, 4u, 0u, 0u, @"qr_g32x64_nn"),
        @"qr_g32x64_nn", msg, msg_sz);
    if (eng->gemm32x64_nn == nil) {
        return BM_ERR_METAL;
    }

    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    }
    id<MTLLibrary> ulib =
        [dev newLibraryWithSource:[NSString stringWithUTF8String:k_qr_util_msl]
                          options:opts
                            error:&err];
    if (ulib == nil) {
        set_msg(msg, msg_sz,
                err ? err.localizedDescription.UTF8String
                    : "Metal QR utility shader compilation failed");
        return BM_ERR_METAL;
    }
    struct {
        NSString *name;
        id<MTLComputePipelineState> __strong *dst;
    } utbl[] = {
        {@"qr_reduce_splitk", &eng->reduce_pso},
        {@"qr_panel_pack", &eng->panel_pack_pso},
        {@"qr_panel_unpack", &eng->panel_unpack_pso},
        {@"qr_panel_f32", &eng->panel_pso},
        {@"qr_larft_finish", &eng->larft_pso},
        {@"qr_check_diag", &eng->diag_pso},
        {@"qr_trsm_upper32", &eng->trsm32_pso},
        {@"qr_trsm_upper64", &eng->trsm64_pso},
        {@"qr_tsqr_leaf64", &eng->tsqr64_pso},
        {@"qr_tsqr_batch_zero", &eng->tsqr_bzero_pso},
        {@"qr_tsqr_batch_load", &eng->tsqr_bload_pso},
        {@"qr_tsqr_batch_stack", &eng->tsqr_bstack_pso},
        {@"qr_tsqr_tp_panel32", &eng->tsqr_bpanel_pso},
        {@"qr_tsqr_tp_z32", &eng->tsqr_bz_pso},
        {@"qr_tsqr_tp_upd32", &eng->tsqr_bupd_pso},
        {@"qr_copy_r_f32", &eng->copy_r_pso},
        {@"qr_copy_mat_f32", &eng->copy_mat_pso},
    };
    for (size_t i = 0u; i < sizeof(utbl) / sizeof(utbl[0]); i++) {
        id<MTLFunction> fn = [ulib newFunctionWithName:utbl[i].name];
        if (fn == nil) {
            set_msg(msg, msg_sz, "missing QR utility Metal kernel");
            return BM_ERR_METAL;
        }
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            set_msg(msg, msg_sz,
                    err ? err.localizedDescription.UTF8String
                        : "QR utility pipeline creation failed");
            return BM_ERR_METAL;
        }
        *utbl[i].dst = pso;
    }

    pthread_mutex_lock(&g_qr_pso_mu);
    int found = 0;
    for (size_t i = 0u; i < g_qr_pso_cnt; i++) {
        if (g_qr_pso_cache[i].registry_id == rid) {
            found = 1;
            break;
        }
    }
    if (!found && g_qr_pso_cnt < 4u) {
        qr_pso_bundle *s = &g_qr_pso_cache[g_qr_pso_cnt++];
        s->registry_id = rid;
        s->gemm64_nn = eng->gemm64_nn;
        s->gemm64_tn = eng->gemm64_tn;
        s->gemm32_nn = eng->gemm32_nn;
        s->gemm32x64_tn = eng->gemm32x64_tn;
        s->gemm32x64_nn = eng->gemm32x64_nn;
        s->reduce_pso = eng->reduce_pso;
        s->panel_pack_pso = eng->panel_pack_pso;
        s->panel_unpack_pso = eng->panel_unpack_pso;
        s->panel_pso = eng->panel_pso;
        s->larft_pso = eng->larft_pso;
        s->diag_pso = eng->diag_pso;
        s->trsm32_pso = eng->trsm32_pso;
        s->trsm64_pso = eng->trsm64_pso;
        s->tsqr64_pso = eng->tsqr64_pso;
        s->tsqr_bzero_pso = eng->tsqr_bzero_pso;
        s->tsqr_bload_pso = eng->tsqr_bload_pso;
        s->tsqr_bstack_pso = eng->tsqr_bstack_pso;
        s->tsqr_bpanel_pso = eng->tsqr_bpanel_pso;
        s->tsqr_bz_pso = eng->tsqr_bz_pso;
        s->tsqr_bupd_pso = eng->tsqr_bupd_pso;
        s->copy_r_pso = eng->copy_r_pso;
        s->copy_mat_pso = eng->copy_mat_pso;
    }
    pthread_mutex_unlock(&g_qr_pso_mu);
    return BM_OK;
}

static bm_status ensure_priv_buf(id<MTLDevice> dev,
                                 id<MTLBuffer> __strong *slot, size_t *cap,
                                 size_t need_bytes)
{
    if (need_bytes <= *cap && *slot != nil) {
        return BM_OK;
    }
    size_t alloc = need_bytes < 65536u ? 65536u : need_bytes;
    alloc = (alloc + 4095u) & ~(size_t)4095u;
    id<MTLBuffer> buf =
        [dev newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
    if (buf == nil) {
        return BM_ERR_MEMORY;
    }
    *slot = buf;
    *cap = alloc;
    return BM_OK;
}

static uint64_t commit_event(bm_gpu_qr *eng, id<MTLCommandBuffer> cb)
{
    const uint64_t sig = ++eng->sig;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    return sig;
}

static bm_status wait_event(bm_gpu_qr *eng, id<MTLCommandBuffer> cb,
                            uint64_t sig, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
        if (dt > 0.0) {
            *gpu_ns_out += dt;
        }
        return BM_OK;
    }
    const uint64_t t0 = bm_cpu_now_ns();
    while (eng->event.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - t0 > QR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    atomic_thread_fence(memory_order_acquire);
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Internal GPU Compute Encoders (called under eng->lock)
// ---------------------------------------------------------------------------

// Encodes W = V^T * C (jb x n_cols), W2 = op(T) * W, C -= V * W2.
static bm_status encode_gpu_apply_wy(bm_gpu_qr *eng,
                                     id<MTLComputeCommandEncoder> enc,
                                     bm_qr_trans trans, uint32_t m,
                                     uint32_t n_cols, uint32_t jb,
                                     id<MTLBuffer> v_buf, size_t v_off,
                                     uint32_t ldv, id<MTLBuffer> t_buf,
                                     size_t t_off, uint32_t ldt,
                                     id<MTLBuffer> c_buf, size_t c_off,
                                     uint32_t ldc)
{
    if (m == 0u || n_cols == 0u || jb == 0u) {
        return BM_OK;
    }
    const uint32_t ldw = (n_cols + 15u) & ~15u;
    const int use64_tn = (jb >= 64u && n_cols >= 64u);
    const uint32_t tm1 = use64_tn ? ((jb + 63u) / 64u) : ((jb + 31u) / 32u);
    const uint32_t tn1 = (n_cols + 63u) / 64u;
    const uint32_t g1 = tm1 * tn1;
    uint32_t splits = 1u;
    if (g1 < 80u && m >= 512u) {
        splits = (80u + g1 - 1u) / g1;
        if (splits > 8u) {
            splits = 8u;
        }
        const uint32_t max_sp = m / 256u;
        if (max_sp < 1u) {
            splits = 1u;
        } else if (splits > max_sp) {
            splits = max_sp;
        }
    }
    const size_t stride_part = (size_t)jb * (size_t)ldw;
    const size_t w1_need =
        (splits > 1u ? (size_t)(splits + 1u) : 1u) * stride_part * sizeof(float);
    const size_t w2_need = stride_part * sizeof(float);
    bm_status st = ensure_priv_buf(eng->device, &eng->w1_buf, &eng->w1_cap,
                                   w1_need);
    if (st != BM_OK) {
        return st;
    }
    st = ensure_priv_buf(eng->device, &eng->w2_buf, &eng->w2_cap, w2_need);
    if (st != BM_OK) {
        return st;
    }

    // 1. W1 = V^T * C (jb x n_cols, inner dim m, split-K when needed)
    const size_t part_off = (splits > 1u) ? (stride_part * sizeof(float)) : 0u;
    qr_gemm_params p1 = {
        .m = jb,
        .n = n_cols,
        .k = m,
        .lda = ldv,
        .ldb = ldc,
        .ldc = ldw,
        .tiles_m = tm1,
        .tiles_n = tn1,
        .splits = splits,
        .v_mode = 1u,
        .mode = 0u,
        .stride_part = (uint32_t)stride_part,
    };
    [enc setComputePipelineState:use64_tn ? eng->gemm64_tn : eng->gemm32x64_tn];
    [enc setBuffer:v_buf offset:v_off atIndex:0];
    [enc setBuffer:c_buf offset:c_off atIndex:1];
    [enc setBuffer:eng->w1_buf offset:part_off atIndex:2];
    [enc setBytes:&p1 length:sizeof p1 atIndex:3];
    [enc setBuffer:eng->zero_status offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tm1 * tn1, splits, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (splits > 1u) {
        qr_reduce_params rp = {jb, n_cols, ldw, splits, (uint32_t)stride_part};
        [enc setComputePipelineState:eng->reduce_pso];
        [enc setBuffer:eng->w1_buf offset:part_off atIndex:0];
        [enc setBuffer:eng->w1_buf offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof rp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_cols + 15u) / 16u,
                                              (jb + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }

    // 2. W2 = op(T) * W1 (jb x n_cols)
    const uint32_t tm2 = (jb + 31u) / 32u;
    qr_gemm_params p2 = {
        .m = jb,
        .n = n_cols,
        .k = jb,
        .lda = ldt,
        .ldb = ldw,
        .ldc = ldw,
        .tiles_m = tm2,
        .tiles_n = tn1,
        .splits = 1u,
        .v_mode = 0u,
        .mode = 0u,
        .stride_part = 0u,
    };
    [enc setComputePipelineState:(trans == BM_QR_TRANS) ? eng->gemm32x64_tn
                                                        : eng->gemm32x64_nn];
    [enc setBuffer:t_buf offset:t_off atIndex:0];
    [enc setBuffer:eng->w1_buf offset:0 atIndex:1];
    [enc setBuffer:eng->w2_buf offset:0 atIndex:2];
    [enc setBytes:&p2 length:sizeof p2 atIndex:3];
    [enc setBuffer:eng->zero_status offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tm2 * tn1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 3. C -= V * W2 (m x n_cols, inner dim jb)
    const uint32_t t64_m = (m + 63u) / 64u;
    const uint32_t t64_n = (n_cols + 63u) / 64u;
    const int use32 = (t64_m * t64_n < 40u);
    const uint32_t tm3 = use32 ? ((m + 31u) / 32u) : t64_m;
    const uint32_t tn3 = use32 ? ((n_cols + 31u) / 32u) : t64_n;
    qr_gemm_params p3 = {
        .m = m,
        .n = n_cols,
        .k = jb,
        .lda = ldv,
        .ldb = ldw,
        .ldc = ldc,
        .tiles_m = tm3,
        .tiles_n = tn3,
        .splits = 1u,
        .v_mode = 2u,
        .mode = 2u,
        .stride_part = 0u,
    };
    [enc setComputePipelineState:use32 ? eng->gemm32_nn : eng->gemm64_nn];
    [enc setBuffer:v_buf offset:v_off atIndex:0];
    [enc setBuffer:eng->w2_buf offset:0 atIndex:1];
    [enc setBuffer:c_buf offset:c_off atIndex:2];
    [enc setBytes:&p3 length:sizeof p3 atIndex:3];
    [enc setBuffer:eng->zero_status offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tm3 * tn3, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return BM_OK;
}

static bm_status encode_gpu_larft(bm_gpu_qr *eng,
                                  id<MTLComputeCommandEncoder> enc, uint32_t m,
                                  uint32_t jb, id<MTLBuffer> v_buf,
                                  size_t v_off, uint32_t ldv,
                                  id<MTLBuffer> tau_buf, size_t tau_off,
                                  id<MTLBuffer> t_buf, size_t t_off,
                                  uint32_t ldt)
{
    const uint32_t ldg = (jb + 15u) & ~15u;
    const size_t stride_part = (size_t)jb * (size_t)ldg;
    uint32_t splits = 1u;
    if (m > jb + 512u) {
        splits = 8u;
        uint32_t max_sp = (m - jb) / 256u;
        if (max_sp < 1u) {
            splits = 1u;
        } else if (splits > max_sp) {
            splits = max_sp;
        }
    }
    const size_t g_need =
        (splits > 1u ? (size_t)(splits + 1u) : 1u) * stride_part * sizeof(float);
    bm_status st = ensure_priv_buf(eng->device, &eng->g_buf, &eng->g_cap, g_need);
    if (st != BM_OK) {
        return st;
    }
    if (m > jb) {
        const size_t vbot_off = v_off + (size_t)jb * (size_t)ldv * sizeof(float);
        const size_t part_off =
            (splits > 1u) ? (stride_part * sizeof(float)) : 0u;
        const uint32_t tm = (jb + 31u) / 32u;
        const uint32_t tn = (jb + 63u) / 64u;
        qr_gemm_params gp = {
            .m = jb,
            .n = jb,
            .k = m - jb,
            .lda = ldv,
            .ldb = ldv,
            .ldc = ldg,
            .tiles_m = tm,
            .tiles_n = tn,
            .splits = splits,
            .v_mode = 0u,
            .mode = 0u,
            .stride_part = (uint32_t)stride_part,
        };
        [enc setComputePipelineState:eng->gemm32x64_tn];
        [enc setBuffer:v_buf offset:vbot_off atIndex:0];
        [enc setBuffer:v_buf offset:vbot_off atIndex:1];
        [enc setBuffer:eng->g_buf offset:part_off atIndex:2];
        [enc setBytes:&gp length:sizeof gp atIndex:3];
        [enc setBuffer:eng->zero_status offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tm * tn, splits, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (splits > 1u) {
            qr_reduce_params rp = {jb, jb, ldg, splits, (uint32_t)stride_part};
            [enc setComputePipelineState:eng->reduce_pso];
            [enc setBuffer:eng->g_buf offset:part_off atIndex:0];
            [enc setBuffer:eng->g_buf offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof rp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((jb + 15u) / 16u,
                                                  (jb + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
    }
    qr_larft_params lp = {m, jb, ldv, ldg, ldt};
    [enc setComputePipelineState:eng->larft_pso];
    [enc setBuffer:v_buf offset:v_off atIndex:0];
    [enc setBuffer:tau_buf offset:tau_off atIndex:1];
    [enc setBuffer:eng->g_buf offset:0 atIndex:2];
    [enc setBuffer:t_buf offset:t_off atIndex:3];
    [enc setBytes:&lp length:sizeof lp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    return BM_OK;
}

static void encode_gpu_trsm_upper(bm_gpu_qr *eng,
                                  id<MTLComputeCommandEncoder> enc, uint32_t m,
                                  uint32_t n, id<MTLBuffer> a_buf, size_t a_off,
                                  uint32_t lda, id<MTLBuffer> b_buf,
                                  size_t b_off, uint32_t ldb,
                                  id<MTLBuffer> status_buf)
{
    if (m == 0u || n == 0u) {
        return;
    }
    if (m <= 64u) {
        qr_trsm_params p = {m, n, lda, ldb};
        const int use64 = (m > 32u);
        [enc setComputePipelineState:use64 ? eng->trsm64_pso : eng->trsm32_pso];
        [enc setBuffer:a_buf offset:a_off atIndex:0];
        [enc setBuffer:b_buf offset:b_off atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc setBuffer:status_buf offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n + 63u) / 64u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(use64 ? 128 : 64, 1, 1)];
        return;
    }
    uint32_t m1 = m / 2u;
    if (m >= 128u) {
        m1 = (m1 + 63u) & ~63u;
        if (m1 >= m) {
            m1 = (m / 2u) & ~63u;
        }
    } else {
        m1 = (m1 + 31u) & ~31u;
        if (m1 >= m) {
            m1 = m / 2u;
        }
    }
    const uint32_t m2 = m - m1;
    const size_t a22_off =
        a_off + ((size_t)m1 * (size_t)lda + (size_t)m1) * sizeof(float);
    const size_t a12_off = a_off + (size_t)m1 * sizeof(float);
    const size_t b2_off = b_off + (size_t)m1 * (size_t)ldb * sizeof(float);

    encode_gpu_trsm_upper(eng, enc, m2, n, a_buf, a22_off, lda, b_buf, b2_off,
                          ldb, status_buf);
    const uint32_t t64_m = (m1 + 63u) / 64u;
    const uint32_t t64_n = (n + 63u) / 64u;
    const int use32 = (t64_m * t64_n < 40u);
    const uint32_t tm = use32 ? ((m1 + 31u) / 32u) : t64_m;
    const uint32_t tn = use32 ? ((n + 31u) / 32u) : t64_n;
    qr_gemm_params gp = {
        .m = m1,
        .n = n,
        .k = m2,
        .lda = lda,
        .ldb = ldb,
        .ldc = ldb,
        .tiles_m = tm,
        .tiles_n = tn,
        .splits = 1u,
        .v_mode = 0u,
        .mode = 2u,
        .stride_part = 0u,
    };
    [enc setComputePipelineState:use32 ? eng->gemm32_nn : eng->gemm64_nn];
    [enc setBuffer:a_buf offset:a12_off atIndex:0];
    [enc setBuffer:b_buf offset:b2_off atIndex:1];
    [enc setBuffer:b_buf offset:b_off atIndex:2];
    [enc setBytes:&gp length:sizeof gp atIndex:3];
    [enc setBuffer:status_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tm * tn, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    encode_gpu_trsm_upper(eng, enc, m1, n, a_buf, a_off, lda, b_buf, b_off, ldb,
                          status_buf);
}

// ---------------------------------------------------------------------------
// Pure Metal GPU Paths (Support MTLStorageModePrivate & Shared, 1-CB)
// ---------------------------------------------------------------------------

// Recursive pure-GPU panel QR (jb <= 64) using 16-col packed contiguous leaves
// and 20-core simdgroup_matrix Compact-WY merges (16 -> 32 -> 64).
static bm_status encode_gpu_panel(bm_gpu_qr *eng,
                                  id<MTLComputeCommandEncoder> enc,
                                  uint32_t rows, uint32_t jb,
                                  id<MTLBuffer> a_buf, size_t a_off,
                                  uint32_t lda, id<MTLBuffer> tau_buf,
                                  size_t tau_off, id<MTLBuffer> t_buf,
                                  int need_t)
{
    if (jb <= 16u) {
        const uint32_t ldp = (rows + 15u) & ~15u;
        qr_panel_params pk = {rows, jb, lda, ldp};
        [enc setComputePipelineState:eng->panel_pack_pso];
        [enc setBuffer:a_buf offset:a_off atIndex:0];
        [enc setBuffer:eng->panel_buf offset:0 atIndex:1];
        [enc setBytes:&pk length:sizeof pk atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((jb + 15u) / 16u,
                                              (rows + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        qr_panel_params pp = {rows, jb, ldp, jb};
        [enc setComputePipelineState:eng->panel_pso];
        [enc setBuffer:eng->panel_buf offset:0 atIndex:0];
        [enc setBuffer:tau_buf offset:tau_off atIndex:1];
        [enc setBuffer:t_buf offset:0 atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:eng->panel_unpack_pso];
        [enc setBuffer:eng->panel_buf offset:0 atIndex:0];
        [enc setBuffer:a_buf offset:a_off atIndex:1];
        [enc setBytes:&pk length:sizeof pk atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((jb + 15u) / 16u,
                                              (rows + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        return BM_OK;
    }

    const uint32_t c1 = (jb > 32u) ? 32u : 16u;
    const uint32_t c2 = jb - c1;
    bm_status st = encode_gpu_panel(eng, enc, rows, c1, a_buf, a_off, lda,
                                    tau_buf, tau_off, t_buf, 1);
    if (st != BM_OK) {
        return st;
    }
    st = encode_gpu_apply_wy(eng, enc, BM_QR_TRANS, rows, c2, c1, a_buf, a_off,
                             lda, t_buf, 0u, c1, a_buf,
                             a_off + (size_t)c1 * sizeof(float), lda);
    if (st != BM_OK) {
        return st;
    }
    const size_t a2_off =
        a_off + ((size_t)c1 * (size_t)lda + (size_t)c1) * sizeof(float);
    st = encode_gpu_panel(eng, enc, rows - c1, c2, a_buf, a2_off, lda, tau_buf,
                          tau_off + (size_t)c1 * sizeof(float), eng->t_buf[1],
                          0);
    if (st != BM_OK) {
        return st;
    }
    if (need_t) {
        st = encode_gpu_larft(eng, enc, rows, jb, a_buf, a_off, lda, tau_buf,
                              tau_off, t_buf, 0u, jb);
    }
    return st;
}

static bm_status sgeqrf_pure_gpu(bm_gpu_qr *eng, uint32_t m, uint32_t n,
                                 id<MTLBuffer> a_buf, uint32_t lda,
                                 id<MTLBuffer> tau_buf, id<MTLBuffer> b_buf,
                                 uint32_t nrhs, uint32_t ldb,
                                 double *gpu_ns_out)
{
    const uint32_t k_max = m < n ? m : n;
    const uint32_t nb = (k_max >= 256u) ? 64u : 32u;
    const uint32_t ldp_max = (m + 15u) & ~15u;
    bm_status st = ensure_priv_buf(eng->device, &eng->panel_buf,
                                   &eng->panel_cap,
                                   16u * (size_t)ldp_max * sizeof(float));
    if (st != BM_OK) {
        return st;
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    for (uint32_t k = 0u; k < k_max; k += nb) {
        const uint32_t jb = k_max - k < nb ? k_max - k : nb;
        const uint32_t rows = m - k;
        const size_t ak_off =
            ((size_t)k * (size_t)lda + (size_t)k) * sizeof(float);
        const size_t tauk_off = (size_t)k * sizeof(float);
        const int need_t = (k + jb < n || (b_buf != nil && nrhs > 0u)) ? 1 : 0;

        st = encode_gpu_panel(eng, enc, rows, jb, a_buf, ak_off, lda, tau_buf,
                              tauk_off, eng->t_buf[0], need_t);
        if (st != BM_OK) {
            break;
        }

        if (k + jb < n) {
            const uint32_t rem_c = n - (k + jb);
            st = encode_gpu_apply_wy(eng, enc, BM_QR_TRANS, rows, rem_c, jb,
                                     a_buf, ak_off, lda, eng->t_buf[0], 0u, jb,
                                     a_buf, ak_off + (size_t)jb * sizeof(float),
                                     lda);
            if (st != BM_OK) {
                break;
            }
        }
        if (b_buf != nil && nrhs > 0u) {
            const size_t bk_off = (size_t)k * (size_t)ldb * sizeof(float);
            st = encode_gpu_apply_wy(eng, enc, BM_QR_TRANS, rows, nrhs, jb,
                                     a_buf, ak_off, lda, eng->t_buf[0], 0u, jb,
                                     b_buf, bk_off, ldb);
            if (st != BM_OK) {
                break;
            }
        }
    }

    if (st == BM_OK && b_buf != nil && nrhs > 0u) {
        *(int32_t *)eng->status_buf.contents = 0;
        qr_diag_params dp = {n, lda};
        [enc setComputePipelineState:eng->diag_pso];
        [enc setBuffer:a_buf offset:0 atIndex:0];
        [enc setBuffer:eng->status_buf offset:0 atIndex:1];
        [enc setBytes:&dp length:sizeof dp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n + 63u) / 64u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        encode_gpu_trsm_upper(eng, enc, n, nrhs, a_buf, 0u, lda, b_buf, 0u, ldb,
                              eng->status_buf);
    }

    [enc endEncoding];
    if (st != BM_OK) {
        return st;
    }
    const uint64_t sig = commit_event(eng, cb);
    st = wait_event(eng, cb, sig, gpu_ns_out);
    if (st == BM_OK && b_buf != nil && nrhs > 0u &&
        *(const int32_t *)eng->status_buf.contents != 0) {
        return BM_ERR_RANGE;
    }
    return st;
}

static bm_status sormqr_pure_gpu(bm_gpu_qr *eng, bm_qr_trans trans, uint32_t m,
                                 uint32_t nrhs, uint32_t k, id<MTLBuffer> a_buf,
                                 uint32_t lda, id<MTLBuffer> tau_buf,
                                 id<MTLBuffer> c_buf, uint32_t ldc,
                                 double *gpu_ns_out)
{
    const uint32_t nb = 64u;
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    bm_status st = BM_OK;
    if (trans == BM_QR_TRANS) {
        for (uint32_t p = 0u; p < k; p += nb) {
            const uint32_t jb = k - p < nb ? k - p : nb;
            const uint32_t rows = m - p;
            const size_t ap_off =
                ((size_t)p * (size_t)lda + (size_t)p) * sizeof(float);
            const size_t tp_off = (size_t)p * sizeof(float);
            const size_t cp_off = (size_t)p * (size_t)ldc * sizeof(float);
            st = encode_gpu_larft(eng, enc, rows, jb, a_buf, ap_off, lda,
                                  tau_buf, tp_off, eng->t_buf[0], 0u, jb);
            if (st != BM_OK) {
                break;
            }
            st = encode_gpu_apply_wy(eng, enc, BM_QR_TRANS, rows, nrhs, jb,
                                     a_buf, ap_off, lda, eng->t_buf[0], 0u, jb,
                                     c_buf, cp_off, ldc);
            if (st != BM_OK) {
                break;
            }
        }
    } else {
        const uint32_t last = ((k - 1u) / nb) * nb;
        for (uint32_t p = last;; p -= nb) {
            const uint32_t jb = k - p < nb ? k - p : nb;
            const uint32_t rows = m - p;
            const size_t ap_off =
                ((size_t)p * (size_t)lda + (size_t)p) * sizeof(float);
            const size_t tp_off = (size_t)p * sizeof(float);
            const size_t cp_off = (size_t)p * (size_t)ldc * sizeof(float);
            st = encode_gpu_larft(eng, enc, rows, jb, a_buf, ap_off, lda,
                                  tau_buf, tp_off, eng->t_buf[0], 0u, jb);
            if (st != BM_OK) {
                break;
            }
            st = encode_gpu_apply_wy(eng, enc, BM_QR_NO_TRANS, rows, nrhs, jb,
                                     a_buf, ap_off, lda, eng->t_buf[0], 0u, jb,
                                     c_buf, cp_off, ldc);
            if (st != BM_OK || p == 0u) {
                break;
            }
        }
    }

    [enc endEncoding];
    if (st != BM_OK) {
        return st;
    }
    const uint64_t sig = commit_event(eng, cb);
    return wait_event(eng, cb, sig, gpu_ns_out);
}

static bm_status tsqr_pure_gpu(bm_gpu_qr *eng, uint32_t m, uint32_t n,
                               id<MTLBuffer> a_buf, uint32_t lda,
                               id<MTLBuffer> r_buf, uint32_t ldr,
                               double *gpu_ns_out)
{
    // Tier 1: small m < 2048 and n <= 64 — Single-TG Streaming GPU TSQR
    if (n <= 64u && m < 2048u) {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        qr_tsqr64_params p = {m, n, lda, ldr, 1u, 1u};
        [enc setComputePipelineState:eng->tsqr64_pso];
        [enc setBuffer:a_buf offset:0 atIndex:0];
        [enc setBuffer:r_buf offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        const uint64_t sig = commit_event(eng, cb);
        return wait_event(eng, cb, sig, gpu_ns_out);
    }

    // Tier 2: n <= 256 — SLC-Resident mb=512 jb=16 Zero-Spill Register TPQRT + k-Way Tree
    if (n <= 256u) {
        const uint32_t mb_tile = 512u;
        const uint32_t jb_step = 16u;
        const uint32_t ldw = (n + 15u) & ~15u;
        const uint32_t leaf_stride = (n + mb_tile) * ldw;
        const size_t leaf_bytes = (size_t)leaf_stride * sizeof(float);
        uint32_t max_leaves = (uint32_t)((24u << 20) / leaf_bytes);
        if (max_leaves > 160u) {
            max_leaves = 160u;
        }
        if (max_leaves < 16u) {
            max_leaves = 16u;
        }
        uint32_t n_leaves = 1u;
        if (m >= 2u * n) {
            n_leaves = m / mb_tile;
            if (n_leaves > max_leaves) {
                n_leaves = max_leaves;
            }
            if (n_leaves < 1u) {
                n_leaves = 1u;
            }
            while (n_leaves > 1u && m / n_leaves < n) {
                n_leaves /= 2u;
            }
        }
        const size_t w_bytes = (size_t)n_leaves * leaf_bytes;
        const size_t t_bytes = (size_t)n_leaves * 16u * 16u * sizeof(float);
        const size_t z_bytes =
            (size_t)n_leaves * 16u * (size_t)ldw * sizeof(float);
        bm_status st = ensure_priv_buf(eng->device, &eng->g_buf, &eng->g_cap,
                                       w_bytes);
        if (st != BM_OK) {
            return st;
        }
        st = ensure_priv_buf(eng->device, &eng->tsqr_t_buf, &eng->tsqr_t_cap,
                             t_bytes + z_bytes);
        if (st != BM_OK) {
            return st;
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }

        // Zero top n x n R for all leaves.
        qr_tsqr_batch_params pz = {m, n, lda, ldw, mb_tile, n_leaves, 0u, 0u,
                                   0u, 0u, 16u, leaf_stride, leaf_stride};
        [enc setComputePipelineState:eng->tsqr_bzero_pso];
        [enc setBuffer:eng->g_buf offset:0 atIndex:0];
        [enc setBytes:&pz length:sizeof pz atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u, (n + 15u) / 16u,
                                              n_leaves)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        const uint32_t max_rows = (m + n_leaves - 1u) / n_leaves;
        const uint32_t n_chunks = (max_rows + mb_tile - 1u) / mb_tile;
        for (uint32_t ch = 0u; ch < n_chunks; ch++) {
            const uint32_t rem_r = max_rows - ch * mb_tile;
            const uint32_t mb = rem_r < mb_tile ? rem_r : mb_tile;
            qr_tsqr_batch_params pl = {m, n, lda, ldw, mb, n_leaves, ch,
                                       n_chunks, 0u, 0u, 16u, leaf_stride,
                                       leaf_stride};
            [enc setComputePipelineState:eng->tsqr_bload_pso];
            [enc setBuffer:a_buf offset:0 atIndex:0];
            [enc setBuffer:eng->g_buf offset:0 atIndex:1];
            [enc setBytes:&pl length:sizeof pl atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u,
                                                  (mb + 15u) / 16u, n_leaves)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

            for (uint32_t j0 = 0u; j0 < n; j0 += jb_step) {
                const uint32_t jb = n - j0 < jb_step ? n - j0 : jb_step;
                qr_tsqr_batch_params pp = {m, n, lda, ldw, mb, n_leaves, 1u,
                                           n_chunks, j0, jb, 16u, leaf_stride,
                                           leaf_stride};
                [enc setComputePipelineState:eng->tsqr_bpanel_pso];
                [enc setBuffer:eng->g_buf offset:0 atIndex:0];
                [enc setBuffer:eng->tsqr_t_buf offset:0 atIndex:1];
                [enc setBytes:&pp length:sizeof pp atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_leaves, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (j0 + jb < n) {
                    const uint32_t rem_c = n - (j0 + jb);
                    const uint32_t ctiles = (rem_c + 31u) / 32u;
                    [enc setComputePipelineState:eng->tsqr_bz_pso];
                    [enc setBuffer:eng->g_buf offset:0 atIndex:0];
                    [enc setBuffer:eng->tsqr_t_buf offset:0 atIndex:1];
                    [enc setBuffer:eng->tsqr_t_buf offset:t_bytes atIndex:2];
                    [enc setBytes:&pp length:sizeof pp atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(ctiles, n_leaves, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:eng->tsqr_bupd_pso];
                    [enc setBuffer:eng->g_buf offset:0 atIndex:0];
                    [enc setBuffer:eng->tsqr_t_buf offset:t_bytes atIndex:1];
                    [enc setBytes:&pp length:sizeof pp atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(ctiles,
                                                          (mb + 63u) / 64u,
                                                          n_leaves)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        }

        // k-way reduction tree across leaves: fan = 1 + (mb_tile / n) -> at most
        // 2-3 tree levels total (17-way at n=32, 9-way at n=64, 5-way at n=128,
        // 3-way at n=256).
        uint32_t active = n_leaves;
        uint32_t lstride = 1u;
        const uint32_t max_fan = 1u + (mb_tile / n);
        while (active > 1u) {
            uint32_t fan = active < max_fan ? active : max_fan;
            if (fan < 2u) {
                fan = 2u;
            }
            const uint32_t groups = (active + fan - 1u) / fan;
            const uint32_t stack_mb = (fan - 1u) * n;
            qr_tsqr_batch_params ps = {m,        n,      lda,      ldw,
                                       stack_mb, groups, lstride,  fan,
                                       active,   0u,     16u,      leaf_stride,
                                       leaf_stride};
            [enc setComputePipelineState:eng->tsqr_bstack_pso];
            [enc setBuffer:eng->g_buf offset:0 atIndex:0];
            [enc setBytes:&ps length:sizeof ps atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u,
                                                  (stack_mb + 15u) / 16u,
                                                  groups)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

            for (uint32_t j0 = 0u; j0 < n; j0 += jb_step) {
                const uint32_t jb = n - j0 < jb_step ? n - j0 : jb_step;
                qr_tsqr_batch_params pp = {
                    m,           n,       lda,          ldw,         stack_mb,
                    groups,      fan * lstride, 0u,     j0,          jb,
                    16u,         leaf_stride, leaf_stride};
                [enc setComputePipelineState:eng->tsqr_bpanel_pso];
                [enc setBuffer:eng->g_buf offset:0 atIndex:0];
                [enc setBuffer:eng->tsqr_t_buf offset:0 atIndex:1];
                [enc setBytes:&pp length:sizeof pp atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (j0 + jb < n) {
                    const uint32_t rem_c = n - (j0 + jb);
                    const uint32_t ctiles = (rem_c + 31u) / 32u;
                    [enc setComputePipelineState:eng->tsqr_bz_pso];
                    [enc setBuffer:eng->g_buf offset:0 atIndex:0];
                    [enc setBuffer:eng->tsqr_t_buf offset:0 atIndex:1];
                    [enc setBuffer:eng->tsqr_t_buf offset:t_bytes atIndex:2];
                    [enc setBytes:&pp length:sizeof pp atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(ctiles, groups, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:eng->tsqr_bupd_pso];
                    [enc setBuffer:eng->g_buf offset:0 atIndex:0];
                    [enc setBuffer:eng->tsqr_t_buf offset:t_bytes atIndex:1];
                    [enc setBytes:&pp length:sizeof pp atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(
                                                  ctiles,
                                                  (stack_mb + 63u) / 64u,
                                                  groups)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            lstride *= fan;
            active = groups;
        }

        qr_copy_r_params cr = {n, ldw, ldr, 1u};
        [enc setComputePipelineState:eng->copy_r_pso];
        [enc setBuffer:eng->g_buf offset:0 atIndex:0];
        [enc setBuffer:r_buf offset:0 atIndex:1];
        [enc setBytes:&cr length:sizeof cr atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u, (n + 15u) / 16u,
                                              1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc endEncoding];
        const uint64_t sig = commit_event(eng, cb);
        return wait_event(eng, cb, sig, gpu_ns_out);
    }

    // Tier 3: n > 256 — copy A to private buffer (disjoint from eng->g_buf),
    // run pure-GPU GEQRF, and extract canonical upper-triangular R.
    const size_t ac_bytes = (size_t)m * (size_t)n * sizeof(float);
    id<MTLBuffer> acopy =
        [eng->device newBufferWithLength:ac_bytes
                                 options:MTLResourceStorageModePrivate];
    if (acopy == nil) {
        return BM_ERR_MEMORY;
    }
    bm_status st = ensure_priv_buf(eng->device, &eng->tau_tmp_buf,
                                   &eng->tau_tmp_cap,
                                   (size_t)n * sizeof(float));
    if (st != BM_OK) {
        return st;
    }
    {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        qr_trsm_params cp = {m, n, lda, n};
        [enc setComputePipelineState:eng->copy_mat_pso];
        [enc setBuffer:a_buf offset:0 atIndex:0];
        [enc setBuffer:acopy offset:0 atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u, (m + 15u) / 16u,
                                              1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        const uint64_t sig = commit_event(eng, cb);
        st = wait_event(eng, cb, sig, gpu_ns_out);
        if (st != BM_OK) {
            return st;
        }
    }
    st = sgeqrf_pure_gpu(eng, m, n, acopy, n, eng->tau_tmp_buf, nil, 0u, 0u,
                         gpu_ns_out);
    if (st != BM_OK) {
        return st;
    }
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    qr_copy_r_params cr = {n, n, ldr, 1u};
    [enc setComputePipelineState:eng->copy_r_pso];
    [enc setBuffer:acopy offset:0 atIndex:0];
    [enc setBuffer:r_buf offset:0 atIndex:1];
    [enc setBytes:&cr length:sizeof cr atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u, (n + 15u) / 16u, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    const uint64_t sig = commit_event(eng, cb);
    return wait_event(eng, cb, sig, gpu_ns_out);
}

// ---------------------------------------------------------------------------
// Whole-Machine Zero-Copy Unified-Memory Lookahead GEQRF (BM_QR_HETERO)
//   CPU factors panel k+1 in parallel with Metal GPU + CPU SME2 updating
//   disjoint column blocks of the trailing matrix A[k..m, k+jb..n).
// ---------------------------------------------------------------------------

static bm_status sgeqrf_hetero(bm_gpu_qr *eng, uint32_t m, uint32_t n,
                               id<MTLBuffer> a_buf, uint32_t lda,
                               id<MTLBuffer> tau_buf, float *b_host,
                               uint32_t nrhs, uint32_t ldb, double *gpu_ns_out)
{
    float *a = (float *)a_buf.contents;
    float *tau = (float *)tau_buf.contents;
    const uint32_t k_max = m < n ? m : n;

    if (k_max <= QR_HETERO_TAIL_CUTOFF || m <= QR_HETERO_TAIL_CUTOFF ||
        n <= QR_HETERO_TAIL_CUTOFF) {
        if (b_host != NULL && nrhs > 0u) {
            return bm_cpu_qr_sgels(m, n, nrhs, a, lda, b_host, ldb, 0u);
        }
        return bm_cpu_qr_sgeqrf(m, n, a, lda, tau, 0u);
    }

    const uint32_t nb = (k_max >= 3072u && m <= 6144u) ? 96u : 64u;
    uint32_t k = 0u;
    uint32_t jb = k_max < nb ? k_max : nb;
    uint32_t slot = 0u;

    // Step 0: CPU factors initial panel 0 into a_buf and t_buf[0].
    bm_status st = bm_cpu_qr_panel_f32(
        m, jb, a, lda, tau, (float *)eng->t_buf[slot].contents, jb, 0u);
    if (st != BM_OK) {
        return st;
    }

    float *pcol_odd = NULL;
    size_t pcol_cap = 0u;

    while (k < k_max) {
        const uint32_t k_next = k + jb;
        const uint32_t rows = m - k;
        float *t_cur = (float *)eng->t_buf[slot].contents;

        if (b_host != NULL && nrhs > 0u) {
            st = bm_cpu_qr_apply_wy_f32(BM_QR_TRANS, rows, nrhs, jb,
                                        a + (size_t)k * (size_t)lda + k, lda,
                                        t_cur, jb,
                                        b_host + (size_t)k * (size_t)ldb, ldb,
                                        0u);
            if (st != BM_OK) {
                break;
            }
        }

        if (k_next >= n) {
            break;
        }
        const uint32_t rem_c = n - k_next;
        const uint32_t rem_k = k_max - k_next;

        // Finish small trailing submatrix purely on CPU SME2.
        if (rem_c <= QR_HETERO_TAIL_CUTOFF ||
            (m - k_next) <= QR_HETERO_TAIL_CUTOFF || rem_k == 0u) {
            st = bm_cpu_qr_apply_wy_f32(BM_QR_TRANS, rows, rem_c, jb,
                                        a + (size_t)k * (size_t)lda + k, lda,
                                        t_cur, jb,
                                        a + (size_t)k * (size_t)lda + k_next,
                                        lda, 0u);
            if (st != BM_OK) {
                break;
            }
            if (rem_k > 0u) {
                if (b_host != NULL && nrhs > 0u) {
                    st = bm_cpu_qr_sgels(m - k_next, rem_c, nrhs,
                                         a + (size_t)k_next * (size_t)lda +
                                             k_next,
                                         lda,
                                         b_host + (size_t)k_next * (size_t)ldb,
                                         ldb, 0u);
                } else {
                    st = bm_cpu_qr_sgeqrf(m - k_next, rem_c,
                                          a + (size_t)k_next * (size_t)lda +
                                              k_next,
                                          lda, tau + k_next, 0u);
                }
            }
            break;
        }

        const uint32_t jb_next = rem_k < nb ? rem_k : nb;
        const uint32_t rest_c = rem_c - jb_next;
        const uint32_t next_slot = slot ^ 1u;
        float *t_nxt = (float *)eng->t_buf[next_slot].contents;

        // Guarantee 128-byte (32-float) cache-line isolation between concurrent
        // CPU and GPU writes on every row before splitting columns.
        const int aligned_split =
            (lda % 32u == 0u) && (k % 32u == 0u) && (jb % 32u == 0u) &&
            (jb_next % 32u == 0u);

        if (aligned_split && rest_c >= 128u) {
            double target_gf = eng->forced_split > 0.0f
                                   ? (double)eng->forced_split
                                   : eng->auto_gpu_frac;
            if (target_gf < 0.35) {
                target_gf = 0.35;
            }
            if (target_gf > 1.0) {
                target_gf = 1.0;
            }
            // Account for CPU lookahead (next-panel update + panel factor).
            const double lookahead_cols = 1.45 * (double)jb_next;
            double gpu_share =
                target_gf >= 0.99
                    ? 1.0
                    : (((double)rest_c + lookahead_cols) * target_gf) /
                          (double)rest_c;
            if (gpu_share > 0.97) {
                gpu_share = 1.0;
            }
            if (gpu_share < 0.25) {
                gpu_share = 0.25;
            }
            uint32_t gpu_cols = (uint32_t)llround((double)rest_c * gpu_share);
            gpu_cols = (gpu_cols + 31u) & ~63u;
            if (gpu_cols > rest_c) {
                gpu_cols = rest_c;
            }
            if (gpu_cols < 64u) {
                gpu_cols = rest_c < 64u ? rest_c : 64u;
            }
            // Ensure remaining CPU slice starts on a 32-float cache-line edge.
            if (gpu_cols < rest_c && (gpu_cols & 31u) != 0u) {
                gpu_cols &= ~31u;
            }
            const uint32_t cpu_cols = rest_c - gpu_cols;
            const uint32_t gpu_c0 = k_next + jb_next;
            const uint32_t cpu_c0 = gpu_c0 + gpu_cols;

            const size_t ak_off =
                ((size_t)k * (size_t)lda + (size_t)k) * sizeof(float);
            const size_t ag_off =
                ((size_t)k * (size_t)lda + (size_t)gpu_c0) * sizeof(float);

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
            st = encode_gpu_apply_wy(eng, enc, BM_QR_TRANS, rows, gpu_cols, jb,
                                     a_buf, ak_off, lda, eng->t_buf[slot], 0u,
                                     jb, a_buf, ag_off, lda);
            [enc endEncoding];
            if (st != BM_OK) {
                break;
            }

            const uint64_t t_step0 = bm_cpu_now_ns();
            const uint64_t sig = commit_event(eng, cb);

            // Concurrent CPU work:
            // (1) Update next panel columns [k_next .. k_next + jb_next)
            bm_status cst = bm_cpu_qr_apply_wy_f32(
                BM_QR_TRANS, rows, jb_next, jb,
                a + (size_t)k * (size_t)lda + k, lda, t_cur, jb,
                a + (size_t)k * (size_t)lda + k_next, lda, 0u);
            // (2) Factor next panel k+1 immediately while GPU runs!
            if (cst == BM_OK) {
                cst = bm_cpu_qr_panel_f32(
                    m - k_next, jb_next,
                    a + (size_t)k_next * (size_t)lda + k_next, lda,
                    tau + k_next, t_nxt, jb_next, 0u);
            }
            // (3) Help update CPU's disjoint columns [cpu_c0 .. n)
            if (cst == BM_OK && cpu_cols > 0u) {
                cst = bm_cpu_qr_apply_wy_f32(
                    BM_QR_TRANS, rows, cpu_cols, jb,
                    a + (size_t)k * (size_t)lda + k, lda, t_cur, jb,
                    a + (size_t)k * (size_t)lda + cpu_c0, lda, 0u);
            }
            const uint64_t cpu_ns = bm_cpu_now_ns() - t_step0;

            bm_status gst = wait_event(eng, cb, sig, gpu_ns_out);
            const uint64_t wall_ns = bm_cpu_now_ns() - t_step0;

            if (eng->forced_split <= 0.0f && rest_c >= 1024u &&
                wall_ns > 250000ull) {
                if (cpu_ns + 50000ull < wall_ns) {
                    eng->auto_gpu_frac = eng->auto_gpu_frac * 0.85 +
                                         (eng->auto_gpu_frac - 0.04) * 0.15;
                } else if (cpu_ns >= wall_ns - 20000ull) {
                    eng->auto_gpu_frac = eng->auto_gpu_frac * 0.85 +
                                         (eng->auto_gpu_frac + 0.04) * 0.15;
                }
                if (eng->auto_gpu_frac < 0.50) {
                    eng->auto_gpu_frac = 0.50;
                }
                if (eng->auto_gpu_frac > 0.90) {
                    eng->auto_gpu_frac = 0.90;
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
        } else {
            // Unaligned lda fallback: CPU updates & copies next panel into
            // private CPU scratch BEFORE GPU runs, then factors strictly in
            // private memory while GPU updates rest_c (zero shared cache lines).
            st = bm_cpu_qr_apply_wy_f32(BM_QR_TRANS, rows, jb_next, jb,
                                        a + (size_t)k * (size_t)lda + k, lda,
                                        t_cur, jb,
                                        a + (size_t)k * (size_t)lda + k_next,
                                        lda, 0u);
            if (st != BM_OK) {
                break;
            }
            const uint32_t next_rows = m - k_next;
            const uint32_t ldp = ((next_rows + 15u) & ~15u) + 16u;
            const size_t p_need = (size_t)jb_next * (size_t)ldp;
            if (p_need > pcol_cap) {
                free(pcol_odd);
                pcol_odd = (float *)malloc(p_need * sizeof(float));
                if (pcol_odd == NULL) {
                    st = BM_ERR_MEMORY;
                    break;
                }
                pcol_cap = p_need;
            }
            bm_cpu_qr_panel_xpose_f32(a + (size_t)k_next * (size_t)lda + k_next,
                                      lda, pcol_odd, ldp, next_rows, jb_next, 1,
                                      0u);

            id<MTLCommandBuffer> cb = nil;
            uint64_t sig = 0u;
            if (rest_c > 0u) {
                cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    st = BM_ERR_METAL;
                    break;
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    st = BM_ERR_METAL;
                    break;
                }
                const size_t ak_off =
                    ((size_t)k * (size_t)lda + (size_t)k) * sizeof(float);
                const size_t ar_off =
                    ((size_t)k * (size_t)lda + (size_t)(k_next + jb_next)) *
                    sizeof(float);
                st = encode_gpu_apply_wy(eng, enc, BM_QR_TRANS, rows, rest_c,
                                         jb, a_buf, ak_off, lda,
                                         eng->t_buf[slot], 0u, jb, a_buf,
                                         ar_off, lda);
                [enc endEncoding];
                if (st != BM_OK) {
                    break;
                }
                sig = commit_event(eng, cb);
            }

            bm_status cst = bm_cpu_qr_panel_col_f32(
                pcol_odd, ldp, next_rows, jb_next, tau + k_next, t_nxt, jb_next,
                0u);
            bm_status gst =
                (cb != nil) ? wait_event(eng, cb, sig, gpu_ns_out) : BM_OK;
            if (cst != BM_OK) {
                st = cst;
                break;
            }
            if (gst != BM_OK) {
                st = gst;
                break;
            }
            bm_cpu_qr_panel_xpose_f32(a + (size_t)k_next * (size_t)lda + k_next,
                                      lda, pcol_odd, ldp, next_rows, jb_next, 0,
                                      0u);
        }

        k = k_next;
        jb = jb_next;
        slot = next_slot;
    }

    free(pcol_odd);
    if (st == BM_OK && b_host != NULL && nrhs > 0u) {
        // Check diagonal entries of R and solve R * X = Q^T * B.
        for (uint32_t i = 0u; i < n; i++) {
            float d = a[(size_t)i * (size_t)lda + i];
            if (!isfinite(d) || d == 0.0f) {
                return BM_ERR_RANGE;
            }
        }
        st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER, BM_LAPACK_NO_TRANS,
                          BM_LAPACK_NON_UNIT, n, nrhs, 1.0f, a, lda, b_host,
                          ldb, 0u);
    }
    return st;
}

// ---------------------------------------------------------------------------
// Public C11 API
// ---------------------------------------------------------------------------

bm_status bm_gpu_qr_supports(bm_qr_dtype dtype, bm_qr_mode mode)
{
    if ((dtype != BM_QR_F32 && dtype != BM_QR_F64) ||
        (mode != BM_QR_AUTO && mode != BM_QR_GPU && mode != BM_QR_CPU &&
         mode != BM_QR_HETERO)) {
        return BM_ERR_ARG;
    }
    if (dtype == BM_QR_F64 && (mode == BM_QR_GPU || mode == BM_QR_HETERO)) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

bm_status bm_gpu_qr_create(void *device, void *queue, bm_qr_mode mode,
                           bm_gpu_qr **out, char *message, size_t message_size)
{
    if (out == NULL ||
        (mode != BM_QR_AUTO && mode != BM_QR_GPU && mode != BM_QR_CPU &&
         mode != BM_QR_HETERO)) {
        set_msg(message, message_size, "invalid QR engine arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;

    @autoreleasepool {
        id<MTLCommandQueue> q =
            queue != NULL ? (__bridge id<MTLCommandQueue>)queue : nil;
        id<MTLDevice> dev =
            device != NULL
                ? (__bridge id<MTLDevice>)device
                : (q != nil ? q.device : MTLCreateSystemDefaultDevice());
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device mismatch");
            return BM_ERR_ARG;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "failed to create Metal queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size, "failed to create shared event");
            return BM_ERR_METAL;
        }

        bm_gpu_qr *eng = (bm_gpu_qr *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
        eng->device = dev;
        eng->queue = q;
        eng->event = ev;
        eng->mode = mode;
        eng->forced_split = 0.0f;
        eng->auto_gpu_frac = 0.68;

        int32_t zero = 0;
        eng->zero_status =
            [dev newBufferWithBytes:&zero
                             length:sizeof(int32_t)
                            options:MTLResourceStorageModeShared];
        eng->status_buf =
            [dev newBufferWithLength:sizeof(int32_t)
                             options:MTLResourceStorageModeShared];
        eng->t_buf[0] =
            [dev newBufferWithLength:256u * 256u * sizeof(float)
                             options:MTLResourceStorageModeShared];
        eng->t_buf[1] =
            [dev newBufferWithLength:256u * 256u * sizeof(float)
                             options:MTLResourceStorageModeShared];
        if (eng->zero_status == nil || eng->status_buf == nil ||
            eng->t_buf[0] == nil || eng->t_buf[1] == nil) {
            bm_gpu_qr_free(eng);
            set_msg(message, message_size, "failed to allocate QR scratch");
            return BM_ERR_MEMORY;
        }

        bm_status pst = acquire_qr_pso(dev, eng, message, message_size);
        if (pst != BM_OK) {
            bm_gpu_qr_free(eng);
            return pst;
        }

        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_qr_free(bm_gpu_qr *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&eng->lock);
        eng->device = nil;
        eng->queue = nil;
        eng->event = nil;
        eng->gemm64_nn = nil;
        eng->gemm64_tn = nil;
        eng->gemm32_nn = nil;
        eng->gemm32x64_tn = nil;
        eng->gemm32x64_nn = nil;
        eng->reduce_pso = nil;
        eng->panel_pack_pso = nil;
        eng->panel_unpack_pso = nil;
        eng->panel_pso = nil;
        eng->larft_pso = nil;
        eng->diag_pso = nil;
        eng->trsm32_pso = nil;
        eng->trsm64_pso = nil;
        eng->tsqr64_pso = nil;
        eng->tsqr_bzero_pso = nil;
        eng->tsqr_bload_pso = nil;
        eng->tsqr_bstack_pso = nil;
        eng->tsqr_bpanel_pso = nil;
        eng->tsqr_bz_pso = nil;
        eng->tsqr_bupd_pso = nil;
        eng->copy_r_pso = nil;
        eng->copy_mat_pso = nil;
        eng->zero_status = nil;
        eng->status_buf = nil;
        eng->t_buf[0] = nil;
        eng->t_buf[1] = nil;
        eng->panel_buf = nil;
        eng->w1_buf = nil;
        eng->w2_buf = nil;
        eng->g_buf = nil;
        eng->tsqr_t_buf = nil;
        eng->tau_tmp_buf = nil;
        free(eng);
    }
}

bm_status bm_gpu_qr_set_split(bm_gpu_qr *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->forced_split = gpu_frac <= 0.0f ? 0.0f : gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

bm_status bm_gpu_qr_sgeqrf(bm_gpu_qr *eng, uint32_t m, uint32_t n, void *a_buf,
                           uint32_t lda, void *tau_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || m == 0u || n == 0u || lda < n) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tau_buf;
        const uint32_t k_max = m < n ? m : n;
        if (!check_mat_buf(ab, m, n, lda) || !check_vec_buf(tb, k_max)) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(ab) || is_buf_private(tb);
        bm_qr_mode mode = eng->mode;
        if (priv) {
            if (mode == BM_QR_CPU || mode == BM_QR_HETERO) {
                return BM_ERR_ARG;
            }
            mode = BM_QR_GPU;
        }
        if (mode == BM_QR_CPU) {
            return bm_cpu_qr_sgeqrf(m, n, (float *)ab.contents, lda,
                                    (float *)tb.contents, 0u);
        }
        pthread_mutex_lock(&eng->lock);
        bm_status st;
        if (mode == BM_QR_GPU) {
            st = sgeqrf_pure_gpu(eng, m, n, ab, lda, tb, nil, 0u, 0u,
                                 gpu_ns_out);
        } else {
            st = sgeqrf_hetero(eng, m, n, ab, lda, tb, NULL, 0u, 0u,
                               gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_qr_sormqr(bm_gpu_qr *eng, bm_qr_trans trans, uint32_t m,
                           uint32_t nrhs, uint32_t k, void *a_buf, uint32_t lda,
                           void *tau_buf, void *c_buf, uint32_t ldc,
                           double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || (trans != BM_QR_NO_TRANS && trans != BM_QR_TRANS) ||
        m == 0u || nrhs == 0u || k > m || ldc < nrhs) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tau_buf;
        id<MTLBuffer> cb = (__bridge id<MTLBuffer>)c_buf;
        if (!check_mat_buf(cb, m, nrhs, ldc)) {
            return BM_ERR_ARG;
        }
        if (k > 0u &&
            (!check_mat_buf(ab, m, k, lda) || !check_vec_buf(tb, k))) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(cb) ||
                         (k > 0u && (is_buf_private(ab) || is_buf_private(tb)));
        bm_qr_mode mode = eng->mode;
        if (priv) {
            if (mode == BM_QR_CPU || mode == BM_QR_HETERO) {
                return BM_ERR_ARG;
            }
            mode = BM_QR_GPU;
        }
        if (k == 0u) {
            return BM_OK;
        }
        if (mode == BM_QR_CPU ||
            (mode == BM_QR_AUTO &&
             (double)m * (double)nrhs * (double)k < 6.0e7)) {
            return bm_cpu_qr_sormqr(trans, m, nrhs, k,
                                    (const float *)ab.contents, lda,
                                    (const float *)tb.contents,
                                    (float *)cb.contents, ldc, 0u);
        }
        pthread_mutex_lock(&eng->lock);
        bm_status st = BM_OK;
        if (mode == BM_QR_GPU || nrhs < 512u || m < 512u ||
            (ldc % 32u != 0u)) {
            st = sormqr_pure_gpu(eng, trans, m, nrhs, k, ab, lda, tb, cb, ldc,
                                 gpu_ns_out);
        } else {
            // Whole-machine column-split ORMQR on 128-byte aligned columns.
            const uint32_t gpu_c = ((uint32_t)llround((double)nrhs * 0.68) + 31u) &
                                   ~31u;
            if (gpu_c == 0u || gpu_c >= nrhs) {
                st = sormqr_pure_gpu(eng, trans, m, nrhs, k, ab, lda, tb, cb,
                                     ldc, gpu_ns_out);
            } else {
                const uint32_t cpu_c = nrhs - gpu_c;
                id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
                if (cmd == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (enc == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                const uint32_t nb = 64u;
                if (trans == BM_QR_TRANS) {
                    for (uint32_t p = 0u; p < k; p += nb) {
                        const uint32_t jb = k - p < nb ? k - p : nb;
                        const uint32_t rows = m - p;
                        const size_t ap_off =
                            ((size_t)p * (size_t)lda + (size_t)p) * sizeof(float);
                        const size_t tp_off = (size_t)p * sizeof(float);
                        const size_t cp_off =
                            (size_t)p * (size_t)ldc * sizeof(float);
                        st = encode_gpu_larft(eng, enc, rows, jb, ab, ap_off,
                                              lda, tb, tp_off, eng->t_buf[0],
                                              0u, jb);
                        if (st != BM_OK) {
                            break;
                        }
                        st = encode_gpu_apply_wy(eng, enc, BM_QR_TRANS, rows,
                                                 gpu_c, jb, ab, ap_off, lda,
                                                 eng->t_buf[0], 0u, jb, cb,
                                                 cp_off, ldc);
                        if (st != BM_OK) {
                            break;
                        }
                    }
                } else {
                    const uint32_t last = ((k - 1u) / nb) * nb;
                    for (uint32_t p = last;; p -= nb) {
                        const uint32_t jb = k - p < nb ? k - p : nb;
                        const uint32_t rows = m - p;
                        const size_t ap_off =
                            ((size_t)p * (size_t)lda + (size_t)p) * sizeof(float);
                        const size_t tp_off = (size_t)p * sizeof(float);
                        const size_t cp_off =
                            (size_t)p * (size_t)ldc * sizeof(float);
                        st = encode_gpu_larft(eng, enc, rows, jb, ab, ap_off,
                                              lda, tb, tp_off, eng->t_buf[0],
                                              0u, jb);
                        if (st != BM_OK) {
                            break;
                        }
                        st = encode_gpu_apply_wy(eng, enc, BM_QR_NO_TRANS, rows,
                                                 gpu_c, jb, ab, ap_off, lda,
                                                 eng->t_buf[0], 0u, jb, cb,
                                                 cp_off, ldc);
                        if (st != BM_OK || p == 0u) {
                            break;
                        }
                    }
                }
                [enc endEncoding];
                if (st == BM_OK) {
                    const uint64_t sig = commit_event(eng, cmd);
                    bm_status cst = bm_cpu_qr_sormqr(
                        trans, m, cpu_c, k, (const float *)ab.contents, lda,
                        (const float *)tb.contents,
                        (float *)cb.contents + gpu_c, ldc, 0u);
                    bm_status gst = wait_event(eng, cmd, sig, gpu_ns_out);
                    st = (cst != BM_OK) ? cst : gst;
                }
            }
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_qr_sgels(bm_gpu_qr *eng, uint32_t m, uint32_t n, uint32_t nrhs,
                          void *a_buf, uint32_t lda, void *b_buf, uint32_t ldb,
                          double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || m == 0u || n == 0u || nrhs == 0u || m < n || lda < n ||
        ldb < nrhs) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        if (!check_mat_buf(ab, m, n, lda) || !check_mat_buf(bb, m, nrhs, ldb)) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(ab) || is_buf_private(bb);
        bm_qr_mode mode = eng->mode;
        if (priv) {
            if (mode == BM_QR_CPU || mode == BM_QR_HETERO) {
                return BM_ERR_ARG;
            }
            mode = BM_QR_GPU;
        }
        if (mode == BM_QR_CPU) {
            return bm_cpu_qr_sgels(m, n, nrhs, (float *)ab.contents, lda,
                                   (float *)bb.contents, ldb, 0u);
        }
        pthread_mutex_lock(&eng->lock);
        bm_status st;
        if (mode == BM_QR_GPU) {
            st = ensure_priv_buf(eng->device, &eng->tau_tmp_buf,
                                 &eng->tau_tmp_cap, (size_t)n * sizeof(float));
            if (st == BM_OK) {
                st = sgeqrf_pure_gpu(eng, m, n, ab, lda, eng->tau_tmp_buf, bb,
                                     nrhs, ldb, gpu_ns_out);
            }
        } else {
            id<MTLBuffer> tau_sh =
                [eng->device newBufferWithLength:(size_t)n * sizeof(float)
                                         options:MTLResourceStorageModeShared];
            if (tau_sh == nil) {
                st = BM_ERR_MEMORY;
            } else {
                st = sgeqrf_hetero(eng, m, n, ab, lda, tau_sh,
                                   (float *)bb.contents, nrhs, ldb, gpu_ns_out);
            }
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_qr_tsqr_f32(bm_gpu_qr *eng, uint32_t m, uint32_t n,
                             void *a_buf, uint32_t lda, void *r_buf,
                             uint32_t ldr, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || m == 0u || n == 0u || m < n || lda < n || ldr < n) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)r_buf;
        if (!check_mat_buf(ab, m, n, lda) || !check_mat_buf(rb, n, n, ldr)) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(ab) || is_buf_private(rb);
        bm_qr_mode mode = eng->mode;
        if (priv) {
            if (mode == BM_QR_CPU || mode == BM_QR_HETERO) {
                return BM_ERR_ARG;
            }
            mode = BM_QR_GPU;
        }
        if (mode == BM_QR_CPU) {
            return bm_cpu_qr_tsqr_f32(m, n, (const float *)ab.contents, lda,
                                      (float *)rb.contents, ldr, 0u);
        }
        if (mode == BM_QR_AUTO && (double)m * (double)n < 131072.0) {
            return bm_cpu_qr_tsqr_f32(m, n, (const float *)ab.contents, lda,
                                      (float *)rb.contents, ldr, 0u);
        }
        pthread_mutex_lock(&eng->lock);
        bm_status st =
            tsqr_pure_gpu(eng, m, n, ab, lda, rb, ldr, gpu_ns_out);
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}
