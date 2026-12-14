// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/eigen.h>
#include <baremetal/qr.h>
#include <baremetal/sme.h>
#include <baremetal/timing.h>

// ---------------------------------------------------------------------------
// Hidden CPU Helpers from src/cpu_eigen.c
// ---------------------------------------------------------------------------

typedef bm_status (*bm_eigen_gemm_f32_cb)(void *ctx, uint32_t m, uint32_t n,
                                          uint32_t k, const float *a,
                                          uint32_t lda, const float *b,
                                          uint32_t ldb, float *c, uint32_t ldc);

extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_gemm_f32(int ta, int tb, size_t m, size_t n, size_t k,
                      const float *a, size_t lda, const float *b, size_t ldb,
                      float *c, size_t ldc, int mode, uint32_t threads);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_syr2k_f32(size_t n, size_t jb, const float *v, size_t ldv,
                       const float *w, size_t ldw, float *a, size_t lda,
                       size_t r_start, size_t r_end, uint32_t threads);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_qr_panel_f32(size_t rows, size_t cols, const float *a_sub,
                          size_t lda, float *r_out, size_t ldr, float *v_out,
                          size_t ldv, float *t_out, size_t ldt);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_lq_panel_f32(size_t rows, size_t cols, const float *a_sub,
                          size_t lda, float *l_out, size_t ldl, float *v_out,
                          size_t ldv, float *t_out, size_t ldt);
extern __attribute__((visibility("hidden"))) size_t
bm_cpu_eigen_bulge_prefix_sums(size_t n, size_t b, size_t *sweep_off);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_band2tridiag_f32(uint32_t n, uint32_t b, float *ab, uint32_t ldb,
                              double *d, double *e, int compz,
                              const size_t *sweep_off, float *v_store,
                              float *tau_store, uint32_t threads);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_band2bidiag_f32(uint32_t n, uint32_t b, float *bb, uint32_t stride,
                             double *d, double *e, int compuv,
                             const size_t *sweep_off, float *vl, float *taul,
                             float *vr, float *taur, uint32_t threads);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_stedc_f32(uint32_t n, double *d, double *e, float *z, uint32_t ldz,
                       int compz, uint32_t threads,
                       bm_eigen_gemm_f32_cb gemm_cb, void *gemm_ctx);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_bdsdc_f32(uint32_t n, double *d, double *e, float *u, uint32_t ldu,
                       float *vt, uint32_t ldvt, int compuv, uint32_t threads,
                       bm_eigen_gemm_f32_cb gemm_cb, void *gemm_ctx);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_build_bulge_wy_f32(uint32_t n, uint32_t b, uint32_t g,
                                const size_t *sweep_off, const float *v_raw,
                                const float *tau_raw, void **blks_out,
                                size_t *n_blks_out, float **v_blks_out,
                                size_t *v_tot_out, float **t_blks_out,
                                size_t *t_tot_out, uint32_t threads);
extern __attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_backtr_slice_f32(uint32_t m_out, uint32_t n_in, uint32_t c_start,
                              uint32_t c_end, const float *z_in,
                              uint32_t ldz_in, float *out, uint32_t ld_out,
                              const void *bulge_blks, size_t n_bulge,
                              const float *bv, const float *bt,
                              const void *s1_blks, size_t n_s1,
                              const float *s1v, const float *s1t,
                              uint32_t threads);
extern __attribute__((visibility("hidden"))) void
bm_cpu_eigen_fill_omega_f32(float *omega, size_t n, size_t ell, uint64_t seed);

// Must match eig_wy_blk and eig_stage1_blk in src/cpu_eigen.c.
typedef struct {
    uint32_t row_beg;
    uint32_t h;
    uint32_t cnt;
    uint32_t gr;
    uint32_t k;
    size_t v_off;
    size_t t_off;
} eig_cpu_wy_blk;

typedef struct {
    uint32_t r0;
    uint32_t m_rows;
    uint32_t jb;
    size_t v_off;
    size_t t_off;
} eig_cpu_s1_blk;

#define EIG_GPU_SPIN_TIMEOUT_NS 60000000000ull

// ---------------------------------------------------------------------------
// Validation & Alignment Helpers
// ---------------------------------------------------------------------------

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline uint32_t eig_pad_ld_f32(uint32_t n)
{
    uint32_t s = (n + 31u) & ~31u;
    if ((s & 511u) == 0u) {
        s += 32u;
    }
    return s;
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
// Shared Host + MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct eig_gemm_params {
    uint32_t m, n, k;
    uint32_t lda, ldb, ldc;
    uint32_t tiles_m, tiles_n;
    uint32_t splits;
    uint32_t mode; // 0=overwrite (=), 1=add (+=), 2=sub (-=)
    uint32_t stride_part;
    uint32_t pad0;
} eig_gemm_params;

typedef struct eig_reduce_params {
    uint32_t m, n, ldc, splits, stride_part, mode;
} eig_reduce_params;

typedef struct eig_syr2k_params {
    uint32_t n, jb;
    uint32_t ldv, ldw, lda;
    uint32_t r_start, r_end;
    uint32_t tiles_n;
} eig_syr2k_params;

typedef struct eig_sym_params {
    uint32_t n, lda, lds, uplo;
    float scale;
    uint32_t pad0;
} eig_sym_params;

typedef struct eig_rect_params {
    uint32_t m, n, lda, ldb;
    float scale;
    uint32_t pad0;
} eig_rect_params;

typedef struct eig_gpu_wave_blk {
    uint32_t row_beg;
    uint32_t h;
    uint32_t cnt;
    uint32_t pad0;
    uint64_t v_off;
    uint64_t t_off;
} eig_gpu_wave_blk;

typedef struct eig_wave_params {
    uint32_t blk_base;
    uint32_t n_blks;
    uint32_t c_start;
    uint32_t c_end;
    uint32_t ldz;
    uint32_t pad0;
} eig_wave_params;

// ---------------------------------------------------------------------------
// Named-Scalar simdgroup_matrix FP32 GEMM & SYR2K Metal Shader Generators
// (ZERO indexed acc[][] arrays, compiled with MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *build_eig_gemm_msl(uint32_t bm, uint32_t bn, uint32_t bk,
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
        @"struct eig_gemm_params {\n"
        @"  uint m, n, k, lda, ldb, ldc, tiles_m, tiles_n;\n"
        @"  uint splits, mode, stride_part, pad0;\n"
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
        @"  constant eig_gemm_params &p [[buffer(3)]],\n"
        @"  uint2 grp2 [[threadgroup_position_in_grid]],\n"
        @"  ushort tid [[thread_index_in_threadgroup]],\n"
        @"  ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        @"  constexpr uint BM=%u, BN=%u, BK=%u, SGM=%u, SGN=%u, PAD=%u, SWIZ=%u;\n"
        @"  constexpr uint TA=%u, TB=%u;\n"
        @"  constexpr uint WM = BM/SGM, WN = BN/SGN, THREADS = SGM*SGN*32;\n"
        @"  constexpr uint LDA = BK+PAD, LDB = BN+PAD, STAGE_EL = BM*LDA + BK*LDB;\n"
        @"  constexpr uint CS = BN+PAD, C_BAND = (BM > 32 ? BM/2 : BM);\n"
        @"  constexpr uint A_TOT = BM*BK/4, B_TOT = BK*BN/4;\n"
        @"  constexpr uint A_VECS = (A_TOT+THREADS-1)/THREADS;\n"
        @"  constexpr uint B_VECS = (B_TOT+THREADS-1)/THREADS;\n"
        @"  constexpr uint SMEM_EL = (STAGE_EL*2 > C_BAND*CS ? STAGE_EL*2 : C_BAND*CS);\n"
        @"  uint group = grp2.x, sp = grp2.y;\n"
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
        @"#define EG_FAST_LOAD() do { \\\n"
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
        @"#define EG_ADVANCE() do { \\\n"
        @"    for (uint v = 0; v < A_VECS; v++) ap[v] += step_a; \\\n"
        @"    for (uint v = 0; v < B_VECS; v++) bp[v] += step_b; \\\n"
        @"  } while (0)\n"
        @"#define EG_RAGGED_LOAD(K0) do { \\\n"
        @"    uint _k0 = (K0); \\\n"
        @"    for (uint v = 0; v < A_VECS; v++) { \\\n"
        @"      uint idx = tid + v * THREADS; \\\n"
        @"      if (A_TOT %% THREADS == 0 || idx < A_TOT) { \\\n"
        @"        ra[v] = (TA == 0u) ? ld_f4(A, m0 + ar[v], p.m, _k0 + aq[v], k_end, p.lda) \\\n"
        @"                           : ld_f4(A, _k0 + aq[v], k_end, m0 + ar[v], p.m, p.lda); \\\n"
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
        @"#define EG_STORE_AB(DST) do { \\\n"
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
        @"    EG_FAST_LOAD();\n"
        @"    EG_STORE_AB(stage);\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    for (uint st = 0u; st < full_steps; st++) {\n"
        @"      bool more = (st + 1u < full_steps);\n"
        @"      if (more) { EG_ADVANCE(); EG_FAST_LOAD(); }\n"
        @"      threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const float *as = staged + sg_r * LDA;\n"
        @"      threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      if (more) { cur ^= 1u; EG_STORE_AB(stage + cur * STAGE_EL); }\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"    if (steps > full_steps) {\n"
        @"      EG_RAGGED_LOAD(k_beg + full_steps * BK);\n"
        @"      cur ^= 1u;\n"
        @"      EG_STORE_AB(stage + cur * STAGE_EL);\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"      threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const float *as = staged + sg_r * LDA;\n"
        @"      threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"  } else if (steps >= 1u) {\n"
        @"    for (uint st = 0u; st < steps; st++) {\n"
        @"      EG_RAGGED_LOAD(k_beg + st * BK);\n"
        @"      cur ^= 1u;\n"
        @"      EG_STORE_AB(stage + cur * STAGE_EL);\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"      threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const float *as = staged + sg_r * LDA;\n"
        @"      threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"  }\n"
        @"#undef EG_FAST_LOAD\n"
        @"#undef EG_ADVANCE\n"
        @"#undef EG_RAGGED_LOAD\n"
        @"#undef EG_STORE_AB\n"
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
        mult, store];
}

// Lower-triangle 64x64x16 SYR2K: A[i,j] -= V[i]*W[j]^T + W[i]*V[j]^T (i >= j)
// Restricted to rows [p.r_start, p.r_end) for clean HETERO row partitioning.
// Explicit named-scalar simdgroup_matrix<float, 8, 8> accumulators only!
static const char *k_eig_util_msl =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct eig_reduce_params { uint m, n, ldc, splits, stride_part, mode; };\n"
    "struct eig_syr2k_params { uint n, jb, ldv, ldw, lda, r_start, r_end, tiles_n; };\n"
    "struct eig_sym_params { uint n, lda, lds, uplo; float scale; uint pad0; };\n"
    "struct eig_rect_params { uint m, n, lda, ldb; float scale; uint pad0; };\n"
    "struct eig_gpu_wave_blk { uint row_beg, h, cnt, pad0; ulong v_off, t_off; };\n"
    "struct eig_wave_params { uint blk_base, n_blks, c_start, c_end, ldz, pad0; };\n"
    "\n"
    "kernel void eig_reduce_splitk(\n"
    "  device const float *parts [[buffer(0)]],\n"
    "  device float *C [[buffer(1)]],\n"
    "  constant eig_reduce_params &p [[buffer(2)]],\n"
    "  uint2 gid [[thread_position_in_grid]]) {\n"
    "  if (gid.y >= p.m || gid.x >= p.n) return;\n"
    "  uint p_ldc = (p.n + 15u) & ~15u;\n"
    "  ulong p_off = (ulong)gid.y * p_ldc + gid.x;\n"
    "  ulong c_off = (ulong)gid.y * p.ldc + gid.x;\n"
    "  float acc = 0.0f;\n"
    "  for (uint sp = 0u; sp < p.splits; sp++) {\n"
    "    acc += parts[(ulong)sp * p.stride_part + p_off];\n"
    "  }\n"
    "  if (p.mode == 0u) C[c_off] = acc;\n"
    "  else if (p.mode == 1u) C[c_off] += acc;\n"
    "  else C[c_off] -= acc;\n"
    "}\n"
    "\n"
    "kernel void eig_syr2k_lower64(\n"
    "  device const float *V [[buffer(0)]],\n"
    "  device const float *W [[buffer(1)]],\n"
    "  device float *A [[buffer(2)]],\n"
    "  constant eig_syr2k_params &p [[buffer(3)]],\n"
    "  uint2 grp [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]],\n"
    "  ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
    "  uint m0 = p.r_start + grp.y * 64u;\n"
    "  uint n0 = grp.x * 64u;\n"
    "  if (m0 >= p.r_end || n0 >= p.r_end || n0 > m0 + 63u) return;\n"
    "  threadgroup float sA[64][20];\n"
    "  threadgroup float sB[16][68];\n"
    "  threadgroup float sC[32][68];\n"
    "  uint sgr = (sg >> 1u) * 32u, sgc = (sg & 1u) * 32u;\n"
    "  simdgroup_float8x8 sum0_0 = simdgroup_float8x8(0.0f), sum0_1 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 sum0_2 = simdgroup_float8x8(0.0f), sum0_3 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 sum1_0 = simdgroup_float8x8(0.0f), sum1_1 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 sum1_2 = simdgroup_float8x8(0.0f), sum1_3 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 sum2_0 = simdgroup_float8x8(0.0f), sum2_1 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 sum2_2 = simdgroup_float8x8(0.0f), sum2_3 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 sum3_0 = simdgroup_float8x8(0.0f), sum3_1 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 sum3_2 = simdgroup_float8x8(0.0f), sum3_3 = simdgroup_float8x8(0.0f);\n"
    "  for (uint pass = 0u; pass < 2u; pass++) {\n"
    "    device const float *L = (pass == 0u) ? V : W;\n"
    "    device const float *R = (pass == 0u) ? W : V;\n"
    "    uint ldl = (pass == 0u) ? p.ldv : p.ldw;\n"
    "    uint ldr = (pass == 0u) ? p.ldw : p.ldv;\n"
    "    for (uint k0 = 0u; k0 < p.jb; k0 += 16u) {\n"
    "      for (uint idx = tid; idx < 64u * 16u; idx += 128u) {\n"
    "        uint lr = idx >> 4u, lc = idx & 15u;\n"
    "        uint gr = m0 + lr, gk = k0 + lc;\n"
    "        sA[lr][lc] = (gr < p.r_end && gk < p.jb) ? L[(ulong)gr * ldl + gk] : 0.0f;\n"
    "        uint nr = n0 + lr;\n"
    "        sB[lc][lr] = (nr < p.r_end && gk < p.jb) ? R[(ulong)nr * ldr + gk] : 0.0f;\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "      for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "        simdgroup_float8x8 a0, a1, a2, a3, b0, b1, b2, b3;\n"
    "        simdgroup_load(a0, &sA[sgr + 0u][kk], 20);\n"
    "        simdgroup_load(a1, &sA[sgr + 8u][kk], 20);\n"
    "        simdgroup_load(a2, &sA[sgr + 16u][kk], 20);\n"
    "        simdgroup_load(a3, &sA[sgr + 24u][kk], 20);\n"
    "        simdgroup_load(b0, &sB[kk][sgc + 0u], 68);\n"
    "        simdgroup_load(b1, &sB[kk][sgc + 8u], 68);\n"
    "        simdgroup_load(b2, &sB[kk][sgc + 16u], 68);\n"
    "        simdgroup_load(b3, &sB[kk][sgc + 24u], 68);\n"
    "        simdgroup_multiply_accumulate(sum0_0, a0, b0, sum0_0);\n"
    "        simdgroup_multiply_accumulate(sum0_1, a0, b1, sum0_1);\n"
    "        simdgroup_multiply_accumulate(sum0_2, a0, b2, sum0_2);\n"
    "        simdgroup_multiply_accumulate(sum0_3, a0, b3, sum0_3);\n"
    "        simdgroup_multiply_accumulate(sum1_0, a1, b0, sum1_0);\n"
    "        simdgroup_multiply_accumulate(sum1_1, a1, b1, sum1_1);\n"
    "        simdgroup_multiply_accumulate(sum1_2, a1, b2, sum1_2);\n"
    "        simdgroup_multiply_accumulate(sum1_3, a1, b3, sum1_3);\n"
    "        simdgroup_multiply_accumulate(sum2_0, a2, b0, sum2_0);\n"
    "        simdgroup_multiply_accumulate(sum2_1, a2, b1, sum2_1);\n"
    "        simdgroup_multiply_accumulate(sum2_2, a2, b2, sum2_2);\n"
    "        simdgroup_multiply_accumulate(sum2_3, a2, b3, sum2_3);\n"
    "        simdgroup_multiply_accumulate(sum3_0, a3, b0, sum3_0);\n"
    "        simdgroup_multiply_accumulate(sum3_1, a3, b1, sum3_1);\n"
    "        simdgroup_multiply_accumulate(sum3_2, a3, b2, sum3_2);\n"
    "        simdgroup_multiply_accumulate(sum3_3, a3, b3, sum3_3);\n"
    "      }\n"
    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "  }\n"
    "  for (uint rb = 0u; rb < 64u; rb += 32u) {\n"
    "    if (sgr == rb) {\n"
    "      simdgroup_store(sum0_0, &sC[0u][sgc + 0u], 68);\n"
    "      simdgroup_store(sum0_1, &sC[0u][sgc + 8u], 68);\n"
    "      simdgroup_store(sum0_2, &sC[0u][sgc + 16u], 68);\n"
    "      simdgroup_store(sum0_3, &sC[0u][sgc + 24u], 68);\n"
    "      simdgroup_store(sum1_0, &sC[8u][sgc + 0u], 68);\n"
    "      simdgroup_store(sum1_1, &sC[8u][sgc + 8u], 68);\n"
    "      simdgroup_store(sum1_2, &sC[8u][sgc + 16u], 68);\n"
    "      simdgroup_store(sum1_3, &sC[8u][sgc + 24u], 68);\n"
    "      simdgroup_store(sum2_0, &sC[16u][sgc + 0u], 68);\n"
    "      simdgroup_store(sum2_1, &sC[16u][sgc + 8u], 68);\n"
    "      simdgroup_store(sum2_2, &sC[16u][sgc + 16u], 68);\n"
    "      simdgroup_store(sum2_3, &sC[16u][sgc + 24u], 68);\n"
    "      simdgroup_store(sum3_0, &sC[24u][sgc + 0u], 68);\n"
    "      simdgroup_store(sum3_1, &sC[24u][sgc + 8u], 68);\n"
    "      simdgroup_store(sum3_2, &sC[24u][sgc + 16u], 68);\n"
    "      simdgroup_store(sum3_3, &sC[24u][sgc + 24u], 68);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint r0 = m0 + rb;\n"
    "    if (r0 + 32u <= p.r_end && n0 + 64u <= r0) {\n"
    "      for (uint idx = tid; idx < 32u * 16u; idx += 128u) {\n"
    "        uint lr = idx >> 4u, lc = (idx & 15u) << 2u;\n"
    "        device float *cp = A + (ulong)(r0 + lr) * p.lda + n0 + lc;\n"
    "        packed_float4 cv = *(device const packed_float4 *)cp;\n"
    "        float4 sv = *(threadgroup const float4 *)&sC[lr][lc];\n"
    "        *(device packed_float4 *)cp = packed_float4(cv.x - sv.x, cv.y - sv.y, cv.z - sv.z, cv.w - sv.w);\n"
    "      }\n"
    "    } else {\n"
    "      for (uint idx = tid; idx < 32u * 64u; idx += 128u) {\n"
    "        uint lr = idx >> 6u, lc = idx & 63u;\n"
    "        uint gr = r0 + lr, gc = n0 + lc;\n"
    "        if (gr < p.r_end && gc <= gr) {\n"
    "          A[(ulong)gr * p.lda + gc] -= sC[lr][lc];\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  }\n"
    "}\n"
    "\n"
    "kernel void eig_sym_mirror_f32(\n"
    "  device float *A [[buffer(0)]],\n"
    "  constant eig_sym_params &p [[buffer(1)]],\n"
    "  uint2 grp [[threadgroup_position_in_grid]],\n"
    "  uint2 lid [[thread_position_in_threadgroup]]) {\n"
    "  uint bi = grp.y, bj = grp.x;\n"
    "  if (bj > bi) return;\n"
    "  threadgroup float tile[16][17];\n"
    "  uint r = bi * 16u + lid.y, c = bj * 16u + lid.x;\n"
    "  if (r < p.n && c < p.n && c <= r) {\n"
    "    tile[lid.y][lid.x] = A[(ulong)r * p.lda + c];\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  uint dr = bj * 16u + lid.y, dc = bi * 16u + lid.x;\n"
    "  if (dr < p.n && dc < p.n && dr < dc) {\n"
    "    A[(ulong)dr * p.lda + dc] = tile[lid.x][lid.y];\n"
    "  }\n"
    "}\n"
    "\n"
    "kernel void eig_transpose_f32(\n"
    "  device const float *src [[buffer(0)]],\n"
    "  device float *dst [[buffer(1)]],\n"
    "  constant eig_rect_params &p [[buffer(2)]],\n"
    "  uint2 grp [[threadgroup_position_in_grid]],\n"
    "  uint2 lid [[thread_position_in_threadgroup]]) {\n"
    "  threadgroup float tile[16][17];\n"
    "  uint r = grp.y * 16u + lid.y, c = grp.x * 16u + lid.x;\n"
    "  if (r < p.m && c < p.n) tile[lid.y][lid.x] = src[(ulong)r * p.lda + c] * p.scale;\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  uint dr = grp.x * 16u + lid.y, dc = grp.y * 16u + lid.x;\n"
    "  if (dr < p.n && dc < p.m) dst[(ulong)dr * p.ldb + dc] = tile[lid.x][lid.y];\n"
    "}\n"
    "\n"
    "kernel void eig_copy_mat_f32(\n"
    "  device const float *src [[buffer(0)]],\n"
    "  device float *dst [[buffer(1)]],\n"
    "  constant eig_rect_params &p [[buffer(2)]],\n"
    "  uint2 gid [[thread_position_in_grid]]) {\n"
    "  if (gid.y >= p.m || gid.x >= p.n) return;\n"
    "  dst[(ulong)gid.y * p.ldb + gid.x] = src[(ulong)gid.y * p.lda + gid.x] * p.scale;\n"
    "}\n"
    "\n"
    "kernel void eig_scan_sym_f32(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device atomic_uint *out_bits [[buffer(1)]],\n"
    "  constant eig_sym_params &p [[buffer(2)]],\n"
    "  uint tid [[thread_index_in_threadgroup]],\n"
    "  uint gid [[threadgroup_position_in_grid]],\n"
    "  uint ngrp [[threadgroups_per_grid]]) {\n"
    "  float local_max = 0.0f;\n"
    "  uint bad = 0u;\n"
    "  for (uint r = gid; r < p.n; r += ngrp) {\n"
    "    uint c0 = (p.uplo == 0u) ? 0u : r;\n"
    "    uint c1 = (p.uplo == 0u) ? (r + 1u) : p.n;\n"
    "    device const float *ar = A + (ulong)r * p.lda;\n"
    "    for (uint c = c0 + tid; c < c1; c += 256u) {\n"
    "      float v = ar[c];\n"
    "      if (!isfinite(v)) bad = 1u;\n"
    "      else local_max = max(local_max, fabs(v));\n"
    "    }\n"
    "  }\n"
    "  threadgroup float smax[256];\n"
    "  threadgroup uint sbad[256];\n"
    "  smax[tid] = local_max;\n"
    "  sbad[tid] = bad;\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "    if (tid < s) {\n"
    "      smax[tid] = max(smax[tid], smax[tid + s]);\n"
    "      sbad[tid] |= sbad[tid + s];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  }\n"
    "  if (tid == 0u) {\n"
    "    if (sbad[0] != 0u) atomic_fetch_or_explicit(&out_bits[0], 1u, memory_order_relaxed);\n"
    "    uint bits = as_type<uint>(smax[0]);\n"
    "    atomic_fetch_max_explicit(&out_bits[1], bits, memory_order_relaxed);\n"
    "  }\n"
    "}\n"
    "\n"
    "kernel void eig_copy_sym_scale_f32(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device float *S [[buffer(1)]],\n"
    "  constant eig_sym_params &p [[buffer(2)]],\n"
    "  uint2 gid [[thread_position_in_grid]]) {\n"
    "  uint r = gid.y, c = gid.x;\n"
    "  if (r >= p.n || c >= p.n) return;\n"
    "  uint sr = (p.uplo == 0u) ? max(r, c) : min(r, c);\n"
    "  uint sc = (p.uplo == 0u) ? min(r, c) : max(r, c);\n"
    "  S[(ulong)r * p.lds + c] = A[(ulong)sr * p.lda + sc] * p.scale;\n"
    "}\n"
    "\n"
    "kernel void eig_scan_rect_f32(\n"
    "  device const float *A [[buffer(0)]],\n"
    "  device atomic_uint *out_bits [[buffer(1)]],\n"
    "  constant eig_rect_params &p [[buffer(2)]],\n"
    "  uint tid [[thread_index_in_threadgroup]],\n"
    "  uint gid [[threadgroup_position_in_grid]],\n"
    "  uint ngrp [[threadgroups_per_grid]]) {\n"
    "  float local_max = 0.0f;\n"
    "  uint bad = 0u;\n"
    "  uint n4 = p.n & ~3u;\n"
    "  for (uint r = gid; r < p.m; r += ngrp) {\n"
    "    device const float *ar = A + (ulong)r * p.lda;\n"
    "    for (uint c = tid * 4u; c < n4; c += 1024u) {\n"
    "      packed_float4 v = *(device const packed_float4 *)(ar + c);\n"
    "      float4 f = float4(v.x, v.y, v.z, v.w);\n"
    "      if (!all(isfinite(f))) bad = 1u;\n"
    "      else {\n"
    "        float4 af = fabs(f);\n"
    "        local_max = max(local_max, max(max(af.x, af.y), max(af.z, af.w)));\n"
    "      }\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "      for (uint c = n4; c < p.n; c++) {\n"
    "        float v = ar[c];\n"
    "        if (!isfinite(v)) bad = 1u;\n"
    "        else local_max = max(local_max, fabs(v));\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  threadgroup float smax[256];\n"
    "  threadgroup uint sbad[256];\n"
    "  smax[tid] = local_max;\n"
    "  sbad[tid] = bad;\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "    if (tid < s) {\n"
    "      smax[tid] = max(smax[tid], smax[tid + s]);\n"
    "      sbad[tid] |= sbad[tid + s];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  }\n"
    "  if (tid == 0u) {\n"
    "    if (sbad[0] != 0u) atomic_fetch_or_explicit(&out_bits[0], 1u, memory_order_relaxed);\n"
    "    uint bits = as_type<uint>(smax[0]);\n"
    "    atomic_fetch_max_explicit(&out_bits[1], bits, memory_order_relaxed);\n"
    "  }\n"
    "}\n"
    "\n"
    "// Fused Wavefront Stage-4 Bulge WY Kernel: Z_sub <- (I - V * T * V^T) * Z_sub\n"
    "// Handles h <= 96, cnt <= 32, 64 cols/TG, 30.5 KiB threadgroup memory,\n"
    "// ZERO DRAM scratch for W1/W2, explicit named-scalar simdgroup_float8x8!\n"
    "kernel void eig_bulge_wy_wave_f32(\n"
    "  device const eig_gpu_wave_blk *blks [[buffer(0)]],\n"
    "  device const float *V_all [[buffer(1)]],\n"
    "  device const float *T_all [[buffer(2)]],\n"
    "  device float *Z [[buffer(3)]],\n"
    "  constant eig_wave_params &p [[buffer(4)]],\n"
    "  uint2 grp [[threadgroup_position_in_grid]],\n"
    "  ushort tid [[thread_index_in_threadgroup]],\n"
    "  ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
    "  if (grp.x >= p.n_blks) return;\n"
    "  uint c0 = p.c_start + grp.y * 64u;\n"
    "  if (c0 >= p.c_end) return;\n"
    "  eig_gpu_wave_blk bk = blks[p.blk_base + grp.x];\n"
    "  uint rb = bk.row_beg, h = bk.h, cnt = bk.cnt;\n"
    "  device const float *Vb = V_all + bk.v_off;\n"
    "  device const float *Tb = T_all + bk.t_off;\n"
    "  threadgroup float sV[96 * 36];\n"
    "  threadgroup float sW[32 * 68];\n"
    "  threadgroup float sTmp[32 * 68];\n"
    "  for (uint idx = tid; idx < 96u * 32u; idx += 128u) {\n"
    "    uint r = idx >> 5u, c = idx & 31u;\n"
    "    sV[r * 36u + c] = (r < h && c < cnt) ? Vb[r * cnt + c] : 0.0f;\n"
    "  }\n"
    "  for (uint idx = tid; idx < 32u * 32u; idx += 128u) {\n"
    "    uint r = idx >> 5u, c = idx & 31u;\n"
    "    sTmp[r * 36u + c] = (r < cnt && c < cnt) ? Tb[r * cnt + c] : 0.0f;\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  uint sgr = (sg >> 1u) * 16u, sgc = (sg & 1u) * 32u;\n"
    "  // Step B: W1 (32 x 64) = V^T * Z_sub\n"
    "  simdgroup_float8x8 w0_0 = simdgroup_float8x8(0.0f), w0_1 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 w0_2 = simdgroup_float8x8(0.0f), w0_3 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 w1_0 = simdgroup_float8x8(0.0f), w1_1 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 w1_2 = simdgroup_float8x8(0.0f), w1_3 = simdgroup_float8x8(0.0f);\n"
    "  bool full_c = (c0 + 64u <= p.c_end);\n"
    "  for (uint kk = 0u; kk < h; kk += 32u) {\n"
    "    if (full_c && kk + 32u <= h) {\n"
    "      for (uint idx = tid; idx < 32u * 16u; idx += 128u) {\n"
    "        uint lr = idx >> 4u, lc = (idx & 15u) << 2u;\n"
    "        packed_float4 v = *(device const packed_float4 *)(Z + (ulong)(rb + kk + lr) * p.ldz + c0 + lc);\n"
    "        *(threadgroup float4 *)&sW[lr * 68u + lc] = float4(v.x, v.y, v.z, v.w);\n"
    "      }\n"
    "    } else {\n"
    "      for (uint idx = tid; idx < 32u * 64u; idx += 128u) {\n"
    "        uint lr = idx >> 6u, lc = idx & 63u;\n"
    "        uint gc = c0 + lc;\n"
    "        sW[lr * 68u + lc] = (kk + lr < h && gc < p.c_end) ? Z[(ulong)(rb + kk + lr) * p.ldz + gc] : 0.0f;\n"
    "      }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint k8 = 0u; k8 < 32u; k8 += 8u) {\n"
    "      simdgroup_float8x8 a0, a1, b0, b1, b2, b3;\n"
    "      simdgroup_load(a0, &sV[(kk + k8) * 36u + sgr + 0u], 36, ulong2(0), true);\n"
    "      simdgroup_load(a1, &sV[(kk + k8) * 36u + sgr + 8u], 36, ulong2(0), true);\n"
    "      simdgroup_load(b0, &sW[k8 * 68u + sgc + 0u], 68);\n"
    "      simdgroup_load(b1, &sW[k8 * 68u + sgc + 8u], 68);\n"
    "      simdgroup_load(b2, &sW[k8 * 68u + sgc + 16u], 68);\n"
    "      simdgroup_load(b3, &sW[k8 * 68u + sgc + 24u], 68);\n"
    "      simdgroup_multiply_accumulate(w0_0, a0, b0, w0_0);\n"
    "      simdgroup_multiply_accumulate(w0_1, a0, b1, w0_1);\n"
    "      simdgroup_multiply_accumulate(w0_2, a0, b2, w0_2);\n"
    "      simdgroup_multiply_accumulate(w0_3, a0, b3, w0_3);\n"
    "      simdgroup_multiply_accumulate(w1_0, a1, b0, w1_0);\n"
    "      simdgroup_multiply_accumulate(w1_1, a1, b1, w1_1);\n"
    "      simdgroup_multiply_accumulate(w1_2, a1, b2, w1_2);\n"
    "      simdgroup_multiply_accumulate(w1_3, a1, b3, w1_3);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  }\n"
    "  simdgroup_store(w0_0, &sW[(sgr + 0u) * 68u + sgc + 0u], 68);\n"
    "  simdgroup_store(w0_1, &sW[(sgr + 0u) * 68u + sgc + 8u], 68);\n"
    "  simdgroup_store(w0_2, &sW[(sgr + 0u) * 68u + sgc + 16u], 68);\n"
    "  simdgroup_store(w0_3, &sW[(sgr + 0u) * 68u + sgc + 24u], 68);\n"
    "  simdgroup_store(w1_0, &sW[(sgr + 8u) * 68u + sgc + 0u], 68);\n"
    "  simdgroup_store(w1_1, &sW[(sgr + 8u) * 68u + sgc + 8u], 68);\n"
    "  simdgroup_store(w1_2, &sW[(sgr + 8u) * 68u + sgc + 16u], 68);\n"
    "  simdgroup_store(w1_3, &sW[(sgr + 8u) * 68u + sgc + 24u], 68);\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  // Step C: W2 (32 x 64) = T * W1\n"
    "  simdgroup_float8x8 u0_0 = simdgroup_float8x8(0.0f), u0_1 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 u0_2 = simdgroup_float8x8(0.0f), u0_3 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 u1_0 = simdgroup_float8x8(0.0f), u1_1 = simdgroup_float8x8(0.0f);\n"
    "  simdgroup_float8x8 u1_2 = simdgroup_float8x8(0.0f), u1_3 = simdgroup_float8x8(0.0f);\n"
    "  for (uint k8 = 0u; k8 < 32u; k8 += 8u) {\n"
    "    simdgroup_float8x8 t0, t1, b0, b1, b2, b3;\n"
    "    simdgroup_load(t0, &sTmp[(sgr + 0u) * 36u + k8], 36);\n"
    "    simdgroup_load(t1, &sTmp[(sgr + 8u) * 36u + k8], 36);\n"
    "    simdgroup_load(b0, &sW[k8 * 68u + sgc + 0u], 68);\n"
    "    simdgroup_load(b1, &sW[k8 * 68u + sgc + 8u], 68);\n"
    "    simdgroup_load(b2, &sW[k8 * 68u + sgc + 16u], 68);\n"
    "    simdgroup_load(b3, &sW[k8 * 68u + sgc + 24u], 68);\n"
    "    simdgroup_multiply_accumulate(u0_0, t0, b0, u0_0);\n"
    "    simdgroup_multiply_accumulate(u0_1, t0, b1, u0_1);\n"
    "    simdgroup_multiply_accumulate(u0_2, t0, b2, u0_2);\n"
    "    simdgroup_multiply_accumulate(u0_3, t0, b3, u0_3);\n"
    "    simdgroup_multiply_accumulate(u1_0, t1, b0, u1_0);\n"
    "    simdgroup_multiply_accumulate(u1_1, t1, b1, u1_1);\n"
    "    simdgroup_multiply_accumulate(u1_2, t1, b2, u1_2);\n"
    "    simdgroup_multiply_accumulate(u1_3, t1, b3, u1_3);\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  simdgroup_store(u0_0, &sW[(sgr + 0u) * 68u + sgc + 0u], 68);\n"
    "  simdgroup_store(u0_1, &sW[(sgr + 0u) * 68u + sgc + 8u], 68);\n"
    "  simdgroup_store(u0_2, &sW[(sgr + 0u) * 68u + sgc + 16u], 68);\n"
    "  simdgroup_store(u0_3, &sW[(sgr + 0u) * 68u + sgc + 24u], 68);\n"
    "  simdgroup_store(u1_0, &sW[(sgr + 8u) * 68u + sgc + 0u], 68);\n"
    "  simdgroup_store(u1_1, &sW[(sgr + 8u) * 68u + sgc + 8u], 68);\n"
    "  simdgroup_store(u1_2, &sW[(sgr + 8u) * 68u + sgc + 16u], 68);\n"
    "  simdgroup_store(u1_3, &sW[(sgr + 8u) * 68u + sgc + 24u], 68);\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  // Step D: Z_sub -= V * W2 (32 rows at a time, reusing sTmp)\n"
    "  for (uint rr = 0u; rr < h; rr += 32u) {\n"
    "    simdgroup_float8x8 z0_0 = simdgroup_float8x8(0.0f), z0_1 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 z0_2 = simdgroup_float8x8(0.0f), z0_3 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 z1_0 = simdgroup_float8x8(0.0f), z1_1 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 z1_2 = simdgroup_float8x8(0.0f), z1_3 = simdgroup_float8x8(0.0f);\n"
    "    for (uint k8 = 0u; k8 < 32u; k8 += 8u) {\n"
    "      simdgroup_float8x8 v0, v1, b0, b1, b2, b3;\n"
    "      simdgroup_load(v0, &sV[(rr + sgr + 0u) * 36u + k8], 36);\n"
    "      simdgroup_load(v1, &sV[(rr + sgr + 8u) * 36u + k8], 36);\n"
    "      simdgroup_load(b0, &sW[k8 * 68u + sgc + 0u], 68);\n"
    "      simdgroup_load(b1, &sW[k8 * 68u + sgc + 8u], 68);\n"
    "      simdgroup_load(b2, &sW[k8 * 68u + sgc + 16u], 68);\n"
    "      simdgroup_load(b3, &sW[k8 * 68u + sgc + 24u], 68);\n"
    "      simdgroup_multiply_accumulate(z0_0, v0, b0, z0_0);\n"
    "      simdgroup_multiply_accumulate(z0_1, v0, b1, z0_1);\n"
    "      simdgroup_multiply_accumulate(z0_2, v0, b2, z0_2);\n"
    "      simdgroup_multiply_accumulate(z0_3, v0, b3, z0_3);\n"
    "      simdgroup_multiply_accumulate(z1_0, v1, b0, z1_0);\n"
    "      simdgroup_multiply_accumulate(z1_1, v1, b1, z1_1);\n"
    "      simdgroup_multiply_accumulate(z1_2, v1, b2, z1_2);\n"
    "      simdgroup_multiply_accumulate(z1_3, v1, b3, z1_3);\n"
    "    }\n"
    "    simdgroup_store(z0_0, &sTmp[(sgr + 0u) * 68u + sgc + 0u], 68);\n"
    "    simdgroup_store(z0_1, &sTmp[(sgr + 0u) * 68u + sgc + 8u], 68);\n"
    "    simdgroup_store(z0_2, &sTmp[(sgr + 0u) * 68u + sgc + 16u], 68);\n"
    "    simdgroup_store(z0_3, &sTmp[(sgr + 0u) * 68u + sgc + 24u], 68);\n"
    "    simdgroup_store(z1_0, &sTmp[(sgr + 8u) * 68u + sgc + 0u], 68);\n"
    "    simdgroup_store(z1_1, &sTmp[(sgr + 8u) * 68u + sgc + 8u], 68);\n"
    "    simdgroup_store(z1_2, &sTmp[(sgr + 8u) * 68u + sgc + 16u], 68);\n"
    "    simdgroup_store(z1_3, &sTmp[(sgr + 8u) * 68u + sgc + 24u], 68);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (full_c && rr + 32u <= h) {\n"
    "      for (uint idx = tid; idx < 32u * 16u; idx += 128u) {\n"
    "        uint lr = idx >> 4u, lc = (idx & 15u) << 2u;\n"
    "        device float *zp = Z + (ulong)(rb + rr + lr) * p.ldz + c0 + lc;\n"
    "        packed_float4 zv = *(device const packed_float4 *)zp;\n"
    "        float4 dv = *(threadgroup const float4 *)&sTmp[lr * 68u + lc];\n"
    "        *(device packed_float4 *)zp = packed_float4(zv.x - dv.x, zv.y - dv.y, zv.z - dv.z, zv.w - dv.w);\n"
    "      }\n"
    "    } else {\n"
    "      for (uint idx = tid; idx < 32u * 64u; idx += 128u) {\n"
    "        uint lr = idx >> 6u, lc = idx & 63u;\n"
    "        uint gc = c0 + lc;\n"
    "        if (rr + lr < h && gc < p.c_end) {\n"
    "          Z[(ulong)(rb + rr + lr) * p.ldz + gc] -= sTmp[lr * 68u + lc];\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary / PSO Bundle & Engine Handle
// ---------------------------------------------------------------------------

typedef struct eig_pso_bundle {
    uint64_t registry_id;
    id<MTLComputePipelineState> gemm64_nn;
    id<MTLComputePipelineState> gemm64_tn;
    id<MTLComputePipelineState> gemm64_nt;
    id<MTLComputePipelineState> gemm32x64_nn;
    id<MTLComputePipelineState> gemm64x32_tn;
    id<MTLComputePipelineState> reduce_pso;
    id<MTLComputePipelineState> syr2k_pso;
    id<MTLComputePipelineState> mirror_pso;
    id<MTLComputePipelineState> transpose_pso;
    id<MTLComputePipelineState> copy_mat_pso;
    id<MTLComputePipelineState> scan_sym_pso;
    id<MTLComputePipelineState> copy_sym_pso;
    id<MTLComputePipelineState> scan_rect_pso;
    id<MTLComputePipelineState> bulge_wave_pso;
} eig_pso_bundle;

static pthread_mutex_t g_eig_pso_mu = PTHREAD_MUTEX_INITIALIZER;
static eig_pso_bundle g_eig_pso_cache[4];
static size_t g_eig_pso_cnt = 0u;

struct bm_gpu_eigen {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t sig;
    bm_eigen_mode mode;
    pthread_mutex_t lock;

    id<MTLComputePipelineState> gemm64_nn;
    id<MTLComputePipelineState> gemm64_tn;
    id<MTLComputePipelineState> gemm64_nt;
    id<MTLComputePipelineState> gemm32x64_nn;
    id<MTLComputePipelineState> gemm64x32_tn;
    id<MTLComputePipelineState> reduce_pso;
    id<MTLComputePipelineState> syr2k_pso;
    id<MTLComputePipelineState> mirror_pso;
    id<MTLComputePipelineState> transpose_pso;
    id<MTLComputePipelineState> copy_mat_pso;
    id<MTLComputePipelineState> scan_sym_pso;
    id<MTLComputePipelineState> copy_sym_pso;
    id<MTLComputePipelineState> scan_rect_pso;
    id<MTLComputePipelineState> bulge_wave_pso;

    // Reusable Metal buffers (protected by eng->lock)
    id<MTLBuffer> scan_buf;  // 16B shared atomic scan output
    id<MTLBuffer> split_buf; // private split-K partial buffer
    size_t split_cap;
    id<MTLBuffer> w1_buf;    // shared/private Stage-1/Stage-4 scratch
    size_t w1_cap;
    id<MTLBuffer> w2_buf;
    size_t w2_cap;
    id<MTLBuffer> cb_a_buf;  // shared staging for STEDC/BDSDC GEMM callback
    size_t cb_a_cap;
    id<MTLBuffer> cb_b_buf;
    size_t cb_b_cap;
    id<MTLBuffer> cb_c_buf;
    size_t cb_c_cap;
    id<MTLBuffer> work_s_buf; // shared S / A_work matrix
    size_t work_s_cap;
    id<MTLBuffer> work_z_buf; // shared Z / U_work matrix
    size_t work_z_cap;
    id<MTLBuffer> work_v_buf; // shared V_all / aux buffer
    size_t work_v_cap;
    id<MTLBuffer> work_t_buf; // shared T_all / aux buffer
    size_t work_t_cap;
    id<MTLBuffer> wave_meta_buf; // shared eig_gpu_wave_blk array
    size_t wave_meta_cap;

    // Reusable pooled shared buffers for RSVD (protected by eng->lock)
    id<MTLBuffer> rsvd_omega_buf;
    size_t rsvd_omega_cap;
    id<MTLBuffer> rsvd_y_buf;
    size_t rsvd_y_cap;
    id<MTLBuffer> rsvd_q_buf;
    size_t rsvd_q_cap;
    id<MTLBuffer> rsvd_z_buf;
    size_t rsvd_z_cap;
    id<MTLBuffer> rsvd_zo_buf;
    size_t rsvd_zo_cap;
    id<MTLBuffer> rsvd_usm_buf;
    size_t rsvd_usm_cap;
    id<MTLBuffer> rsvd_vt_buf;
    size_t rsvd_vt_cap;

    // Lazily created child QR engines sharing device & queue
    bm_gpu_qr *qr_gpu;
    bm_gpu_qr *qr_het;

    float forced_split; // <= 0 => auto, (0, 1] => forced GPU fraction
};

static id<MTLComputePipelineState> eig_compile_one(id<MTLDevice> dev,
                                                   NSString *src,
                                                   NSString *fn_name,
                                                   char *msg, size_t msg_sz)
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
                    : "Metal eigen shader compilation failed");
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "Metal eigen shader function missing");
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err ? err.localizedDescription.UTF8String
                    : "Metal eigen pipeline creation failed");
        return nil;
    }
    return pso;
}

static bm_status acquire_eigen_pso(id<MTLDevice> dev, bm_gpu_eigen *eng,
                                   char *msg, size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_eig_pso_mu);
    for (size_t i = 0u; i < g_eig_pso_cnt; i++) {
        if (g_eig_pso_cache[i].registry_id == rid) {
            eig_pso_bundle *s = &g_eig_pso_cache[i];
            eng->gemm64_nn = s->gemm64_nn;
            eng->gemm64_tn = s->gemm64_tn;
            eng->gemm64_nt = s->gemm64_nt;
            eng->gemm32x64_nn = s->gemm32x64_nn;
            eng->gemm64x32_tn = s->gemm64x32_tn;
            eng->reduce_pso = s->reduce_pso;
            eng->syr2k_pso = s->syr2k_pso;
            eng->mirror_pso = s->mirror_pso;
            eng->transpose_pso = s->transpose_pso;
            eng->copy_mat_pso = s->copy_mat_pso;
            eng->scan_sym_pso = s->scan_sym_pso;
            eng->copy_sym_pso = s->copy_sym_pso;
            eng->scan_rect_pso = s->scan_rect_pso;
            eng->bulge_wave_pso = s->bulge_wave_pso;
            pthread_mutex_unlock(&g_eig_pso_mu);
            return BM_OK;
        }
    }
    pthread_mutex_unlock(&g_eig_pso_mu);

    eng->gemm64_nn = eig_compile_one(
        dev,
        build_eig_gemm_msl(64u, 64u, 16u, 2u, 2u, 4u, 4u, 0u, 0u,
                           @"eig_g64_nn"),
        @"eig_g64_nn", msg, msg_sz);
    if (eng->gemm64_nn == nil) {
        return BM_ERR_METAL;
    }
    eng->gemm64_tn = eig_compile_one(
        dev,
        build_eig_gemm_msl(64u, 64u, 16u, 2u, 2u, 4u, 4u, 1u, 0u,
                           @"eig_g64_tn"),
        @"eig_g64_tn", msg, msg_sz);
    if (eng->gemm64_tn == nil) {
        return BM_ERR_METAL;
    }
    eng->gemm64_nt = eig_compile_one(
        dev,
        build_eig_gemm_msl(64u, 64u, 16u, 2u, 2u, 4u, 4u, 0u, 1u,
                           @"eig_g64_nt"),
        @"eig_g64_nt", msg, msg_sz);
    if (eng->gemm64_nt == nil) {
        return BM_ERR_METAL;
    }
    eng->gemm32x64_nn = eig_compile_one(
        dev,
        build_eig_gemm_msl(32u, 64u, 16u, 2u, 2u, 4u, 4u, 0u, 0u,
                           @"eig_g32x64_nn"),
        @"eig_g32x64_nn", msg, msg_sz);
    if (eng->gemm32x64_nn == nil) {
        return BM_ERR_METAL;
    }
    eng->gemm64x32_tn = eig_compile_one(
        dev,
        build_eig_gemm_msl(64u, 32u, 16u, 2u, 2u, 4u, 4u, 1u, 0u,
                           @"eig_g64x32_tn"),
        @"eig_g64x32_tn", msg, msg_sz);
    if (eng->gemm64x32_tn == nil) {
        return BM_ERR_METAL;
    }

    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    }
    id<MTLLibrary> ulib =
        [dev newLibraryWithSource:[NSString stringWithUTF8String:k_eig_util_msl]
                          options:opts
                            error:&err];
    if (ulib == nil) {
        set_msg(msg, msg_sz,
                err ? err.localizedDescription.UTF8String
                    : "Metal eigen utility shader compilation failed");
        return BM_ERR_METAL;
    }
    struct {
        NSString *name;
        id<MTLComputePipelineState> __strong *dst;
    } utbl[] = {
        {@"eig_reduce_splitk", &eng->reduce_pso},
        {@"eig_syr2k_lower64", &eng->syr2k_pso},
        {@"eig_sym_mirror_f32", &eng->mirror_pso},
        {@"eig_transpose_f32", &eng->transpose_pso},
        {@"eig_copy_mat_f32", &eng->copy_mat_pso},
        {@"eig_scan_sym_f32", &eng->scan_sym_pso},
        {@"eig_copy_sym_scale_f32", &eng->copy_sym_pso},
        {@"eig_scan_rect_f32", &eng->scan_rect_pso},
        {@"eig_bulge_wy_wave_f32", &eng->bulge_wave_pso},
    };
    for (size_t i = 0u; i < sizeof(utbl) / sizeof(utbl[0]); i++) {
        id<MTLFunction> fn = [ulib newFunctionWithName:utbl[i].name];
        if (fn == nil) {
            set_msg(msg, msg_sz, "missing eigen utility Metal kernel");
            return BM_ERR_METAL;
        }
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            set_msg(msg, msg_sz,
                    err ? err.localizedDescription.UTF8String
                        : "eigen utility pipeline creation failed");
            return BM_ERR_METAL;
        }
        *utbl[i].dst = pso;
    }

    pthread_mutex_lock(&g_eig_pso_mu);
    int found = 0;
    for (size_t i = 0u; i < g_eig_pso_cnt; i++) {
        if (g_eig_pso_cache[i].registry_id == rid) {
            found = 1;
            break;
        }
    }
    if (!found && g_eig_pso_cnt < 4u) {
        eig_pso_bundle *s = &g_eig_pso_cache[g_eig_pso_cnt++];
        s->registry_id = rid;
        s->gemm64_nn = eng->gemm64_nn;
        s->gemm64_tn = eng->gemm64_tn;
        s->gemm64_nt = eng->gemm64_nt;
        s->gemm32x64_nn = eng->gemm32x64_nn;
        s->gemm64x32_tn = eng->gemm64x32_tn;
        s->reduce_pso = eng->reduce_pso;
        s->syr2k_pso = eng->syr2k_pso;
        s->mirror_pso = eng->mirror_pso;
        s->transpose_pso = eng->transpose_pso;
        s->copy_mat_pso = eng->copy_mat_pso;
        s->scan_sym_pso = eng->scan_sym_pso;
        s->copy_sym_pso = eng->copy_sym_pso;
        s->scan_rect_pso = eng->scan_rect_pso;
        s->bulge_wave_pso = eng->bulge_wave_pso;
    }
    pthread_mutex_unlock(&g_eig_pso_mu);
    return BM_OK;
}

static bm_status ensure_buf(id<MTLDevice> dev, id<MTLBuffer> __strong *slot,
                            size_t *cap, size_t need_bytes,
                            MTLResourceOptions opts)
{
    if (need_bytes <= *cap && *slot != nil) {
        return BM_OK;
    }
    size_t alloc = need_bytes < 65536u ? 65536u : need_bytes;
    alloc = (alloc + 4095u) & ~(size_t)4095u;
    id<MTLBuffer> buf = [dev newBufferWithLength:alloc options:opts];
    if (buf == nil) {
        return BM_ERR_MEMORY;
    }
    *slot = buf;
    *cap = alloc;
    return BM_OK;
}

static uint64_t eig_commit_event(bm_gpu_eigen *eng, id<MTLCommandBuffer> cb)
{
    const uint64_t sig = ++eng->sig;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    return sig;
}

static bm_status eig_wait_event(bm_gpu_eigen *eng, id<MTLCommandBuffer> cb,
                                uint64_t sig, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
        const double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
        if (dt > 0.0) {
            *gpu_ns_out += dt;
        }
        return BM_OK;
    }
    const uint64_t t0 = bm_cpu_now_ns();
    while (eng->event.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - t0 > EIG_GPU_SPIN_TIMEOUT_NS) {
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

static bm_status encode_eig_gemm(bm_gpu_eigen *eng,
                                 id<MTLComputeCommandEncoder> enc, int ta,
                                 int tb, uint32_t m, uint32_t n, uint32_t k,
                                 id<MTLBuffer> a_buf, size_t a_off,
                                 uint32_t lda, id<MTLBuffer> b_buf,
                                 size_t b_off, uint32_t ldb,
                                 id<MTLBuffer> c_buf, size_t c_off,
                                 uint32_t ldc, uint32_t mode)
{
    if (m == 0u || n == 0u) {
        return BM_OK;
    }
    id<MTLComputePipelineState> pso = nil;
    uint32_t bm = 64u, bn = 64u;
    if (ta == 0 && tb == 0) {
        if (m <= 64u || (n <= 64u && m >= 128u)) {
            pso = eng->gemm32x64_nn;
            bm = 32u;
            bn = 64u;
        } else {
            pso = eng->gemm64_nn;
        }
    } else if (ta == 1 && tb == 0) {
        if (n <= 48u && m >= 128u) {
            pso = eng->gemm64x32_tn;
            bm = 64u;
            bn = 32u;
        } else {
            pso = eng->gemm64_tn;
        }
    } else {
        pso = eng->gemm64_nt;
    }

    const uint32_t tm = (m + bm - 1u) / bm;
    const uint32_t tn = (n + bn - 1u) / bn;
    const uint32_t g = tm * tn;
    uint32_t splits = 1u;
    if (g < 80u && k >= 512u) {
        splits = (80u + g - 1u) / g;
        if (splits > 8u) {
            splits = 8u;
        }
        const uint32_t max_sp = k / 256u;
        if (max_sp < 1u) {
            splits = 1u;
        } else if (splits > max_sp) {
            splits = max_sp;
        }
    }

    const uint32_t p_ldc = (splits > 1u) ? ((n + 15u) & ~15u) : ldc;
    const uint32_t stride_part = (splits > 1u) ? (m * p_ldc) : 0u;
    if (splits > 1u) {
        const size_t need =
            (size_t)splits * (size_t)stride_part * sizeof(float);
        bm_status st = ensure_buf(eng->device, &eng->split_buf, &eng->split_cap,
                                  need, MTLResourceStorageModePrivate);
        if (st != BM_OK) {
            return st;
        }
    }

    eig_gemm_params p = {
        .m = m,
        .n = n,
        .k = k,
        .lda = lda,
        .ldb = ldb,
        .ldc = p_ldc,
        .tiles_m = tm,
        .tiles_n = tn,
        .splits = splits,
        .mode = mode,
        .stride_part = stride_part,
        .pad0 = 0u,
    };
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_buf offset:a_off atIndex:0];
    [enc setBuffer:b_buf offset:b_off atIndex:1];
    if (splits > 1u) {
        [enc setBuffer:eng->split_buf offset:0 atIndex:2];
    } else {
        [enc setBuffer:c_buf offset:c_off atIndex:2];
    }
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(g, splits, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (splits > 1u) {
        eig_reduce_params rp = {
            .m = m,
            .n = n,
            .ldc = ldc,
            .splits = splits,
            .stride_part = stride_part,
            .mode = mode,
        };
        [enc setComputePipelineState:eng->reduce_pso];
        [enc setBuffer:eng->split_buf offset:0 atIndex:0];
        [enc setBuffer:c_buf offset:c_off atIndex:1];
        [enc setBytes:&rp length:sizeof rp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u, (m + 15u) / 16u,
                                              1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    return BM_OK;
}

static void encode_eig_syr2k(bm_gpu_eigen *eng,
                             id<MTLComputeCommandEncoder> enc, uint32_t n,
                             uint32_t jb, id<MTLBuffer> v_buf, size_t v_off,
                             uint32_t ldv, id<MTLBuffer> w_buf, size_t w_off,
                             uint32_t ldw, id<MTLBuffer> a_buf, size_t a_off,
                             uint32_t lda, uint32_t r_start, uint32_t r_end)
{
    if (r_start >= r_end || jb == 0u) {
        return;
    }
    const uint32_t gm = (r_end - r_start + 63u) / 64u;
    const uint32_t gn = (r_end + 63u) / 64u;
    eig_syr2k_params sp = {
        .n = n,
        .jb = jb,
        .ldv = ldv,
        .ldw = ldw,
        .lda = lda,
        .r_start = r_start,
        .r_end = r_end,
        .tiles_n = gn,
    };
    [enc setComputePipelineState:eng->syr2k_pso];
    [enc setBuffer:v_buf offset:v_off atIndex:0];
    [enc setBuffer:w_buf offset:w_off atIndex:1];
    [enc setBuffer:a_buf offset:a_off atIndex:2];
    [enc setBytes:&sp length:sizeof sp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gn, gm, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_eig_mirror(bm_gpu_eigen *eng,
                              id<MTLComputeCommandEncoder> enc, uint32_t n,
                              id<MTLBuffer> a_buf, size_t a_off, uint32_t lda)
{
    if (n <= 1u) {
        return;
    }
    const uint32_t nb = (n + 15u) / 16u;
    eig_sym_params sp = {.n = n, .lda = lda, .lds = lda, .uplo = 0u, .scale = 1.0f};
    [enc setComputePipelineState:eng->mirror_pso];
    [enc setBuffer:a_buf offset:a_off atIndex:0];
    [enc setBytes:&sp length:sizeof sp atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(nb, nb, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

static void encode_eig_transpose(bm_gpu_eigen *eng,
                                 id<MTLComputeCommandEncoder> enc, uint32_t m,
                                 uint32_t n, id<MTLBuffer> src, size_t src_off,
                                 uint32_t lda, id<MTLBuffer> dst,
                                 size_t dst_off, uint32_t ldb, float scale)
{
    eig_rect_params rp = {m, n, lda, ldb, scale, 0u};
    [enc setComputePipelineState:eng->transpose_pso];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&rp length:sizeof rp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u, (m + 15u) / 16u, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

static void encode_eig_copy_mat(bm_gpu_eigen *eng,
                                id<MTLComputeCommandEncoder> enc, uint32_t m,
                                uint32_t n, id<MTLBuffer> src, size_t src_off,
                                uint32_t lda, id<MTLBuffer> dst, size_t dst_off,
                                uint32_t ldb, float scale)
{
    eig_rect_params rp = {m, n, lda, ldb, scale, 0u};
    [enc setComputePipelineState:eng->copy_mat_pso];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&rp length:sizeof rp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u, (m + 15u) / 16u, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

// GPU GEMM callback used by STEDC & BDSDC large tree merges.
typedef struct {
    bm_gpu_eigen *eng;
    double *gpu_ns_out;
} eig_dc_cb_ctx;

static bm_status eig_dc_gemm_cb(void *vctx, uint32_t m, uint32_t n, uint32_t k,
                                const float *a, uint32_t lda, const float *b,
                                uint32_t ldb, float *c, uint32_t ldc)
{
    eig_dc_cb_ctx *ctx = (eig_dc_cb_ctx *)vctx;
    bm_gpu_eigen *eng = ctx->eng;
    const size_t a_bytes = (size_t)m * (size_t)k * sizeof(float);
    const size_t b_bytes = (size_t)k * (size_t)n * sizeof(float);
    const size_t c_bytes = (size_t)m * (size_t)n * sizeof(float);
    bm_status st = ensure_buf(eng->device, &eng->cb_a_buf, &eng->cb_a_cap,
                              a_bytes, MTLResourceStorageModeShared);
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->cb_b_buf, &eng->cb_b_cap, b_bytes,
                        MTLResourceStorageModeShared);
    }
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->cb_c_buf, &eng->cb_c_cap, c_bytes,
                        MTLResourceStorageModeShared);
    }
    if (st != BM_OK) {
        return st;
    }
    float *ad = (float *)eng->cb_a_buf.contents;
    float *bd = (float *)eng->cb_b_buf.contents;
    if (lda == k) {
        memcpy(ad, a, a_bytes);
    } else {
        for (uint32_t r = 0u; r < m; r++) {
            memcpy(ad + (size_t)r * k, a + (size_t)r * lda,
                   (size_t)k * sizeof(float));
        }
    }
    if (ldb == n) {
        memcpy(bd, b, b_bytes);
    } else {
        for (uint32_t r = 0u; r < k; r++) {
            memcpy(bd + (size_t)r * n, b + (size_t)r * ldb,
                   (size_t)n * sizeof(float));
        }
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    st = encode_eig_gemm(eng, enc, 0, 0, m, n, k, eng->cb_a_buf, 0u, k,
                         eng->cb_b_buf, 0u, n, eng->cb_c_buf, 0u, n, 0u);
    [enc endEncoding];
    if (st != BM_OK) {
        return st;
    }
    const uint64_t sig = eig_commit_event(eng, cb);
    st = eig_wait_event(eng, cb, sig, ctx->gpu_ns_out);
    if (st == BM_OK) {
        const float *cs = (const float *)eng->cb_c_buf.contents;
        if (ldc == n) {
            memcpy(c, cs, c_bytes);
        } else {
            for (uint32_t r = 0u; r < m; r++) {
                memcpy(c + (size_t)r * ldc, cs + (size_t)r * n,
                       (size_t)n * sizeof(float));
            }
        }
    }
    return st;
}

// Whole-Machine GPU + CPU SME2 row-split GEMM (zero-copy directly on MTLBuffers).
// When is_hetero == 0 (or small m), runs 100% on Metal GPU.
static bm_status run_gpu_or_hetero_gemm_f32(
    bm_gpu_eigen *eng, int is_hetero, float default_frac, int ta, int tb,
    uint32_t m, uint32_t n, uint32_t k, id<MTLBuffer> a_buf, size_t a_off,
    uint32_t lda, id<MTLBuffer> b_buf, size_t b_off, uint32_t ldb,
    id<MTLBuffer> c_buf, size_t c_off, uint32_t ldc, uint32_t mode,
    double *gpu_ns_out)
{
    if (m == 0u || n == 0u) {
        return BM_OK;
    }
    float frac = eng->forced_split > 0.0f ? eng->forced_split : default_frac;
    uint32_t gpu_m = m;
    if (is_hetero && frac < 0.999f && m >= 512u && (c_off & 127u) == 0u &&
        (double)m * (double)n * (double)k >= 1.5e8) {
        // Align split to 64 rows (256 * ldc bytes >= 2 cache lines for any ldc).
        gpu_m = (uint32_t)((double)m * (double)frac);
        gpu_m = (gpu_m + 31u) & ~63u;
        if (gpu_m >= m || m - gpu_m < 64u) {
            gpu_m = m;
        }
    }
    const uint32_t cpu_m = m - gpu_m;

    id<MTLCommandBuffer> cb = nil;
    uint64_t sig = 0u;
    if (gpu_m > 0u) {
        cb = [eng->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        bm_status st =
            encode_eig_gemm(eng, enc, ta, tb, gpu_m, n, k, a_buf, a_off, lda,
                            b_buf, b_off, ldb, c_buf, c_off, ldc, mode);
        [enc endEncoding];
        if (st != BM_OK) {
            return st;
        }
        sig = eig_commit_event(eng, cb);
    }

    bm_status cst = BM_OK;
    if (cpu_m > 0u) {
        const float *ap =
            (const float *)((const uint8_t *)a_buf.contents + a_off);
        const float *bp =
            (const float *)((const uint8_t *)b_buf.contents + b_off);
        float *cp = (float *)((uint8_t *)c_buf.contents + c_off);
        const float *a_cpu =
            (ta == 0) ? (ap + (size_t)gpu_m * (size_t)lda) : (ap + gpu_m);
        float *c_cpu = cp + (size_t)gpu_m * (size_t)ldc;
        if (ta == 0 && tb == 0 && mode == 0u && lda == k && ldb == n &&
            ldc == n && bm_sme_present()) {
            cst = bm_sme_sgemm(cpu_m, n, k, a_cpu, bp, c_cpu, 0u);
        } else {
            cst = bm_cpu_eigen_gemm_f32(ta, tb, cpu_m, n, k, a_cpu, lda, bp,
                                        ldb, c_cpu, ldc, (int)mode, 0u);
        }
    }

    bm_status gst =
        (cb != nil) ? eig_wait_event(eng, cb, sig, gpu_ns_out) : BM_OK;
    return cst != BM_OK ? cst : gst;
}

// Stage-4 Back-Transformation on GPU (Fused Wavefront Bulge + Stage-1 Panel
// GEMMs in ONE Command Buffer) optionally overlapped with CPU Dual-SME2 on
// columns [gpu_cols .. n_cols) when is_hetero != 0!
static bm_status run_stage4_gpu_or_hetero(
    bm_gpu_eigen *eng, int is_hetero, uint32_t m_out, uint32_t n_in,
    uint32_t n_cols, id<MTLBuffer> z_buf, uint32_t ldz,
    const eig_cpu_wy_blk *bulge_blks, size_t n_bulge, id<MTLBuffer> bv_buf,
    id<MTLBuffer> bt_buf, const eig_cpu_s1_blk *s1_blks, size_t n_s1,
    id<MTLBuffer> s1v_buf, id<MTLBuffer> s1t_buf, double *gpu_ns_out)
{
    if (n_cols == 0u || (n_bulge == 0u && n_s1 == 0u)) {
        return BM_OK;
    }

    float frac = eng->forced_split > 0.0f ? eng->forced_split : 0.72f;
    uint32_t gpu_cols = n_cols;
    if (is_hetero && frac < 0.999f &&
        (eng->forced_split > 0.0f ? n_cols >= 512u : n_cols >= 2560u)) {
        // Align column split to 64 columns (256 bytes = 2 cache lines).
        gpu_cols = (uint32_t)((double)n_cols * (double)frac);
        gpu_cols = (gpu_cols + 31u) & ~63u;
        if (gpu_cols >= n_cols || n_cols - gpu_cols < 64u) {
            gpu_cols = n_cols;
        }
    }
    const uint32_t cpu_cols = n_cols - gpu_cols;

    // Organize bulge blocks by exact wavefront w = (max_gr - gr) + k so every
    // block in the same wave has strictly disjoint row intervals!
    uint32_t max_w = 0u, max_gr = 0u;
    for (size_t i = 0u; i < n_bulge; i++) {
        if (bulge_blks[i].gr > max_gr) {
            max_gr = bulge_blks[i].gr;
        }
    }
    for (size_t i = 0u; i < n_bulge; i++) {
        const uint32_t w = (max_gr - bulge_blks[i].gr) + bulge_blks[i].k;
        if (w > max_w) {
            max_w = w;
        }
    }
    const size_t n_waves = n_bulge > 0u ? (size_t)max_w + 1u : 0u;
    uint32_t *w_cnt =
        n_waves > 0u ? (uint32_t *)calloc(n_waves, sizeof(uint32_t)) : NULL;
    uint32_t *w_off =
        n_waves > 0u ? (uint32_t *)calloc(n_waves + 1u, sizeof(uint32_t)) : NULL;
    if (n_waves > 0u && (w_cnt == NULL || w_off == NULL)) {
        free(w_cnt);
        free(w_off);
        return BM_ERR_MEMORY;
    }
    if (gpu_cols > 0u && n_bulge > 0u) {
        for (size_t i = 0u; i < n_bulge; i++) {
            const uint32_t w = (max_gr - bulge_blks[i].gr) + bulge_blks[i].k;
            w_cnt[w]++;
        }
        uint32_t acc = 0u;
        for (size_t w = 0u; w < n_waves; w++) {
            w_off[w] = acc;
            acc += w_cnt[w];
            w_cnt[w] = 0u;
        }
        w_off[n_waves] = acc;

        bm_status st = ensure_buf(eng->device, &eng->wave_meta_buf,
                                  &eng->wave_meta_cap,
                                  n_bulge * sizeof(eig_gpu_wave_blk),
                                  MTLResourceStorageModeShared);
        if (st != BM_OK) {
            free(w_cnt);
            free(w_off);
            return st;
        }
        eig_gpu_wave_blk *wb = (eig_gpu_wave_blk *)eng->wave_meta_buf.contents;
        for (size_t i = 0u; i < n_bulge; i++) {
            const uint32_t w = (max_gr - bulge_blks[i].gr) + bulge_blks[i].k;
            const uint32_t pos = w_off[w] + (w_cnt[w]++);
            wb[pos].row_beg = bulge_blks[i].row_beg;
            wb[pos].h = bulge_blks[i].h;
            wb[pos].cnt = bulge_blks[i].cnt;
            wb[pos].pad0 = 0u;
            wb[pos].v_off = (uint64_t)bulge_blks[i].v_off;
            wb[pos].t_off = (uint64_t)bulge_blks[i].t_off;
        }
    }

    // Size W1 / W2 scratch for GPU Stage-1 panel WY updates on [0 .. gpu_cols).
    uint32_t max_jb = 1u;
    for (size_t i = 0u; i < n_s1; i++) {
        if (s1_blks[i].jb > max_jb) {
            max_jb = s1_blks[i].jb;
        }
    }
    const uint32_t ldw = (gpu_cols + 15u) & ~15u;
    if (gpu_cols > 0u && n_s1 > 0u) {
        const size_t w_need = (size_t)max_jb * (size_t)ldw * sizeof(float);
        bm_status st = ensure_buf(eng->device, &eng->w1_buf, &eng->w1_cap,
                                  w_need, MTLResourceStorageModePrivate);
        if (st == BM_OK) {
            st = ensure_buf(eng->device, &eng->w2_buf, &eng->w2_cap, w_need,
                            MTLResourceStorageModePrivate);
        }
        if (st != BM_OK) {
            free(w_cnt);
            free(w_off);
            return st;
        }
    }

    id<MTLCommandBuffer> cb = nil;
    uint64_t sig = 0u;
    bm_status st = BM_OK;
    if (gpu_cols > 0u) {
        cb = [eng->queue commandBuffer];
        if (cb == nil) {
            free(w_cnt);
            free(w_off);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            free(w_cnt);
            free(w_off);
            return BM_ERR_METAL;
        }
        // 1. All bulge wavefronts in ONE compute encoder!
        if (n_bulge > 0u) {
            const uint32_t col_tiles = (gpu_cols + 63u) / 64u;
            [enc setComputePipelineState:eng->bulge_wave_pso];
            [enc setBuffer:eng->wave_meta_buf offset:0 atIndex:0];
            [enc setBuffer:bv_buf offset:0 atIndex:1];
            [enc setBuffer:bt_buf offset:0 atIndex:2];
            [enc setBuffer:z_buf offset:0 atIndex:3];
            for (size_t w = 0u; w < n_waves; w++) {
                const uint32_t cnt_w = w_off[w + 1u] - w_off[w];
                if (cnt_w == 0u) {
                    continue;
                }
                eig_wave_params wp = {
                    .blk_base = w_off[w],
                    .n_blks = cnt_w,
                    .c_start = 0u,
                    .c_end = gpu_cols,
                    .ldz = ldz,
                    .pad0 = 0u,
                };
                [enc setBytes:&wp length:sizeof wp atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(cnt_w, col_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        // 2. All Stage-1 panel WY blocks in reverse order!
        for (size_t si = n_s1; si > 0u && st == BM_OK; si--) {
            const eig_cpu_s1_blk *sb = &s1_blks[si - 1u];
            const size_t v_off = sb->v_off * sizeof(float);
            const size_t t_off = sb->t_off * sizeof(float);
            const size_t z_off = (size_t)sb->r0 * (size_t)ldz * sizeof(float);
            st = encode_eig_gemm(eng, enc, 1, 0, sb->jb, gpu_cols, sb->m_rows,
                                 s1v_buf, v_off, sb->jb, z_buf, z_off, ldz,
                                 eng->w1_buf, 0u, ldw, 0u);
            if (st == BM_OK) {
                st = encode_eig_gemm(eng, enc, 0, 0, sb->jb, gpu_cols, sb->jb,
                                     s1t_buf, t_off, sb->jb, eng->w1_buf, 0u,
                                     ldw, eng->w2_buf, 0u, ldw, 0u);
            }
            if (st == BM_OK) {
                st = encode_eig_gemm(eng, enc, 0, 0, sb->m_rows, gpu_cols,
                                     sb->jb, s1v_buf, v_off, sb->jb,
                                     eng->w2_buf, 0u, ldw, z_buf, z_off, ldz,
                                     2u);
            }
        }
        [enc endEncoding];
        if (st == BM_OK) {
            sig = eig_commit_event(eng, cb);
        }
    }
    free(w_cnt);
    free(w_off);
    if (st != BM_OK) {
        return st;
    }

    // Concurrently run CPU Dual-SME2 back-transform on columns [gpu_cols .. n_cols)!
    bm_status cst = BM_OK;
    if (cpu_cols > 0u) {
        float *zp = (float *)z_buf.contents;
        cst = bm_cpu_eigen_backtr_slice_f32(
            m_out, n_in, gpu_cols, n_cols, zp, ldz, zp, ldz, bulge_blks,
            n_bulge, (const float *)bv_buf.contents,
            (const float *)bt_buf.contents, s1_blks, n_s1,
            (const float *)s1v_buf.contents, (const float *)s1t_buf.contents,
            0u);
    }

    bm_status gst =
        (cb != nil) ? eig_wait_event(eng, cb, sig, gpu_ns_out) : BM_OK;
    return cst != BM_OK ? cst : gst;
}

// ---------------------------------------------------------------------------
// Lazy Child QR Engine & GPU Scan / Staging Helpers
// ---------------------------------------------------------------------------

static bm_status eig_get_qr_child(bm_gpu_eigen *eng, int is_hetero,
                                  bm_gpu_qr **out_qr)
{
    bm_gpu_qr **slot = is_hetero ? &eng->qr_het : &eng->qr_gpu;
    if (*slot != NULL) {
        *out_qr = *slot;
        return BM_OK;
    }
    bm_status st = bm_gpu_qr_create(
        (__bridge void *)eng->device, (__bridge void *)eng->queue,
        is_hetero ? BM_QR_HETERO : BM_QR_GPU, slot, NULL, 0u);
    if (st == BM_OK) {
        *out_qr = *slot;
    }
    return st;
}

static bm_status eig_gpu_scan_sym(bm_gpu_eigen *eng, id<MTLBuffer> a_buf,
                                  uint32_t n, uint32_t lda, bm_eigen_uplo uplo,
                                  float *anrm_out, double *gpu_ns_out)
{
    uint32_t *sb = (uint32_t *)eng->scan_buf.contents;
    sb[0] = 0u;
    sb[1] = 0u;
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    eig_sym_params sp = {
        .n = n,
        .lda = lda,
        .lds = lda,
        .uplo = (uplo == BM_EIGEN_UPPER) ? 1u : 0u,
        .scale = 1.0f,
    };
    const uint32_t ngrp = n < 256u ? n : 256u;
    [enc setComputePipelineState:eng->scan_sym_pso];
    [enc setBuffer:a_buf offset:0 atIndex:0];
    [enc setBuffer:eng->scan_buf offset:0 atIndex:1];
    [enc setBytes:&sp length:sizeof sp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ngrp, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    const uint64_t sig = eig_commit_event(eng, cb);
    bm_status st = eig_wait_event(eng, cb, sig, gpu_ns_out);
    if (st != BM_OK) {
        return st;
    }
    if (sb[0] != 0u) {
        return BM_ERR_NONFINITE;
    }
    float anrm = 0.0f;
    memcpy(&anrm, &sb[1], sizeof anrm);
    *anrm_out = anrm;
    return BM_OK;
}

static bm_status eig_gpu_scan_rect(bm_gpu_eigen *eng, id<MTLBuffer> a_buf,
                                   uint32_t m, uint32_t n, uint32_t lda,
                                   float *anrm_out, double *gpu_ns_out)
{
    uint32_t *sb = (uint32_t *)eng->scan_buf.contents;
    sb[0] = 0u;
    sb[1] = 0u;
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    eig_rect_params rp = {m, n, lda, lda, 1.0f, 0u};
    const uint32_t ngrp = m < 1024u ? m : 1024u;
    [enc setComputePipelineState:eng->scan_rect_pso];
    [enc setBuffer:a_buf offset:0 atIndex:0];
    [enc setBuffer:eng->scan_buf offset:0 atIndex:1];
    [enc setBytes:&rp length:sizeof rp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ngrp, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    const uint64_t sig = eig_commit_event(eng, cb);
    bm_status st = eig_wait_event(eng, cb, sig, gpu_ns_out);
    if (st != BM_OK) {
        return st;
    }
    if (sb[0] != 0u) {
        return BM_ERR_NONFINITE;
    }
    float anrm = 0.0f;
    memcpy(&anrm, &sb[1], sizeof anrm);
    *anrm_out = anrm;
    return BM_OK;
}

static bm_status eig_blit_vec_out(bm_gpu_eigen *eng, const float *src,
                                  uint32_t len, id<MTLBuffer> dst_buf,
                                  double *gpu_ns_out)
{
    if (!is_buf_private(dst_buf)) {
        memcpy(dst_buf.contents, src, (size_t)len * sizeof(float));
        return BM_OK;
    }
    const size_t bytes = (size_t)len * sizeof(float);
    bm_status st = ensure_buf(eng->device, &eng->cb_a_buf, &eng->cb_a_cap,
                              bytes, MTLResourceStorageModeShared);
    if (st != BM_OK) {
        return st;
    }
    memcpy(eng->cb_a_buf.contents, src, bytes);
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) {
        return BM_ERR_METAL;
    }
    [blit copyFromBuffer:eng->cb_a_buf
            sourceOffset:0
                toBuffer:dst_buf
       destinationOffset:0
                    size:bytes];
    [blit endEncoding];
    const uint64_t sig = eig_commit_event(eng, cb);
    return eig_wait_event(eng, cb, sig, gpu_ns_out);
}

static bm_status eig_copy_mat_out(bm_gpu_eigen *eng, id<MTLBuffer> src_buf,
                                  uint32_t lds, id<MTLBuffer> dst_buf,
                                  uint32_t ldd, uint32_t m, uint32_t n,
                                  double *gpu_ns_out)
{
    if (!is_buf_private(dst_buf) && !is_buf_private(src_buf)) {
        const float *sp = (const float *)src_buf.contents;
        float *dp = (float *)dst_buf.contents;
        for (uint32_t r = 0u; r < m; r++) {
            memcpy(dp + (size_t)r * ldd, sp + (size_t)r * lds,
                   (size_t)n * sizeof(float));
        }
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    encode_eig_copy_mat(eng, enc, m, n, src_buf, 0u, lds, dst_buf, 0u, ldd,
                        1.0f);
    [enc endEncoding];
    const uint64_t sig = eig_commit_event(eng, cb);
    return eig_wait_event(eng, cb, sig, gpu_ns_out);
}

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine FP32 2-Stage SYEVD
// ---------------------------------------------------------------------------

static bm_status ssyevd_gpu_or_hetero(bm_gpu_eigen *eng, int is_hetero,
                                      bm_eigen_job job, bm_eigen_uplo uplo,
                                      uint32_t n, id<MTLBuffer> a_buf,
                                      uint32_t lda, id<MTLBuffer> w_buf,
                                      double *gpu_ns_out)
{
    // 1. Scan ONLY active triangle on GPU (supports MTLStorageModePrivate).
    float anrm = 0.0f;
    bm_status st =
        eig_gpu_scan_sym(eng, a_buf, n, lda, uplo, &anrm, gpu_ns_out);
    if (st != BM_OK) {
        return st;
    }

    if (anrm == 0.0f) {
        float *w_zero = (float *)calloc(n, sizeof(float));
        if (w_zero == NULL) {
            return BM_ERR_MEMORY;
        }
        st = eig_blit_vec_out(eng, w_zero, n, w_buf, gpu_ns_out);
        free(w_zero);
        if (st == BM_OK && job == BM_EIGEN_VECTORS) {
            const uint32_t ldz = eig_pad_ld_f32(n);
            st = ensure_buf(eng->device, &eng->work_z_buf, &eng->work_z_cap,
                            (size_t)n * ldz * sizeof(float),
                            MTLResourceStorageModeShared);
            if (st == BM_OK) {
                float *zp = (float *)eng->work_z_buf.contents;
                memset(zp, 0, (size_t)n * ldz * sizeof(float));
                for (uint32_t i = 0u; i < n; i++) {
                    zp[(size_t)i * ldz + i] = 1.0f;
                }
                st = eig_copy_mat_out(eng, eng->work_z_buf, ldz, a_buf, lda, n,
                                      n, gpu_ns_out);
            }
        }
        return st;
    }

    // Small n <= 256: stage via GPU into shared buffer and run CPU SME2/NEON.
    if (n <= 256u) {
        const uint32_t lds = eig_pad_ld_f32(n);
        st = ensure_buf(eng->device, &eng->work_s_buf, &eng->work_s_cap,
                        (size_t)n * lds * sizeof(float),
                        MTLResourceStorageModeShared);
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
        eig_sym_params sp = {n, lda, lds, (uplo == BM_EIGEN_UPPER) ? 1u : 0u,
                             1.0f, 0u};
        [enc setComputePipelineState:eng->copy_sym_pso];
        [enc setBuffer:a_buf offset:0 atIndex:0];
        [enc setBuffer:eng->work_s_buf offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof sp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u, (n + 15u) / 16u,
                                              1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        const uint64_t sig = eig_commit_event(eng, cb);
        st = eig_wait_event(eng, cb, sig, gpu_ns_out);
        if (st != BM_OK) {
            return st;
        }
        float *w_tmp = (float *)malloc((size_t)n * sizeof(float));
        if (w_tmp == NULL) {
            return BM_ERR_MEMORY;
        }
        st = bm_cpu_eigen_ssyevd(job, BM_EIGEN_LOWER, n,
                                 (float *)eng->work_s_buf.contents, lds, w_tmp,
                                 0u);
        if (st == BM_OK) {
            st = eig_blit_vec_out(eng, w_tmp, n, w_buf, gpu_ns_out);
        }
        free(w_tmp);
        if (st == BM_OK && job == BM_EIGEN_VECTORS) {
            st = eig_copy_mat_out(eng, eng->work_s_buf, lds, a_buf, lda, n, n,
                                  gpu_ns_out);
        }
        return st;
    }

    int exp_a = 0;
    float scale = 1.0f;
    if (anrm < 1e-4f || anrm > 1e4f) {
        exp_a = ilogbf(anrm);
        scale = ldexpf(1.0f, -exp_a);
    }

    // 2. Copy scaled active triangle into aligned full-symmetric shared S.
    const uint32_t lds = eig_pad_ld_f32(n);
    st = ensure_buf(eng->device, &eng->work_s_buf, &eng->work_s_cap,
                    (size_t)n * lds * sizeof(float),
                    MTLResourceStorageModeShared);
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
        eig_sym_params sp = {n, lda, lds, (uplo == BM_EIGEN_UPPER) ? 1u : 0u,
                             scale, 0u};
        [enc setComputePipelineState:eng->copy_sym_pso];
        [enc setBuffer:a_buf offset:0 atIndex:0];
        [enc setBuffer:eng->work_s_buf offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof sp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n + 15u) / 16u, (n + 15u) / 16u,
                                              1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        const uint64_t sig = eig_commit_event(eng, cb);
        st = eig_wait_event(eng, cb, sig, gpu_ns_out);
        if (st != BM_OK) {
            return st;
        }
    }

    // 3. Stage 1 (Full -> Band width nb in {48, 64}, fitting h <= 96 at g=32).
    const uint32_t nb = (n <= 1536u) ? 48u : 64u;
    const uint32_t ldb = 2u * nb + 1u;
    const uint32_t max_steps = (n + nb - 1u) / nb;
    float *ab = (float *)calloc((size_t)n * ldb, sizeof(float));
    eig_cpu_s1_blk *s1_blks =
        (eig_cpu_s1_blk *)malloc(max_steps * sizeof(eig_cpu_s1_blk));
    const size_t s1_v_cap = ((size_t)n * n) / 2u + (size_t)n * nb;
    const size_t s1_t_cap = (size_t)max_steps * nb * nb;
    id<MTLBuffer> s1v_buf =
        (job == BM_EIGEN_VECTORS)
            ? [eng->device
                  newBufferWithLength:s1_v_cap * sizeof(float)
                              options:MTLResourceStorageModeShared]
            : nil;
    id<MTLBuffer> s1t_buf =
        (job == BM_EIGEN_VECTORS)
            ? [eng->device
                  newBufferWithLength:s1_t_cap * sizeof(float)
                              options:MTLResourceStorageModeShared]
            : nil;
    // Shared buffers for Stage-1 V, W, X, Y, T, R (small: n * nb floats each)
    const size_t n_nb = (size_t)n * nb;
    id<MTLBuffer> vw_buf =
        [eng->device newBufferWithLength:4u * n_nb * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    float *t_cur = (float *)malloc((size_t)nb * nb * sizeof(float));
    float *r_cur = (float *)malloc((size_t)nb * nb * sizeof(float));
    float *g_cur = (float *)malloc((size_t)nb * nb * sizeof(float));
    float *m_cur = (float *)malloc((size_t)nb * nb * sizeof(float));
    if (ab == NULL || s1_blks == NULL ||
        (job == BM_EIGEN_VECTORS && (s1v_buf == nil || s1t_buf == nil)) ||
        vw_buf == nil || t_cur == NULL || r_cur == NULL || g_cur == NULL ||
        m_cur == NULL) {
        free(ab);
        free(s1_blks);
        free(t_cur);
        free(r_cur);
        free(g_cur);
        free(m_cur);
        return BM_ERR_MEMORY;
    }

    float *s_ptr = (float *)eng->work_s_buf.contents;
    float *v_cur = (float *)vw_buf.contents;
    float *w_cur = v_cur + n_nb;
    float *x_cur = w_cur + n_nb;
    float *y_cur = x_cur + n_nb;
    const size_t v_off_b = 0u;
    const size_t w_off_b = n_nb * sizeof(float);
    const size_t x_off_b = 2u * n_nb * sizeof(float);

    size_t n_s1 = 0u, s1_v_off = 0u, s1_t_off = 0u;
    uint32_t k = 0u;
    for (; k + nb + 1u < n && st == BM_OK; k += nb) {
        const uint32_t r0 = k + nb;
        const uint32_t m = n - r0;
        const uint32_t jb = m < nb ? m : nb;

        for (uint32_t c = 0u; c < nb; c++) {
            float *dst = ab + (size_t)(k + c) * ldb;
            for (uint32_t r = c; r < nb; r++) {
                dst[r - c] = s_ptr[(size_t)(k + r) * lds + (k + c)];
            }
        }

        st = bm_cpu_eigen_qr_panel_f32(m, nb, s_ptr + (size_t)r0 * lds + k, lds,
                                       r_cur, nb, v_cur, jb, t_cur, jb);
        if (st != BM_OK) {
            break;
        }
        for (uint32_t r = 0u; r < jb; r++) {
            for (uint32_t c = r; c < nb; c++) {
                const uint32_t gr = r0 + r;
                const uint32_t gc = k + c;
                ab[(size_t)gc * ldb + (gr - gc)] = r_cur[(size_t)r * nb + c];
            }
        }
        if (job == BM_EIGEN_VECTORS) {
            s1_blks[n_s1].r0 = r0;
            s1_blks[n_s1].m_rows = m;
            s1_blks[n_s1].jb = jb;
            s1_blks[n_s1].v_off = s1_v_off;
            s1_blks[n_s1].t_off = s1_t_off;
            memcpy((float *)s1v_buf.contents + s1_v_off, v_cur,
                   (size_t)m * jb * sizeof(float));
            memcpy((float *)s1t_buf.contents + s1_t_off, t_cur,
                   (size_t)jb * jb * sizeof(float));
            s1_v_off += (size_t)m * jb;
            s1_t_off += (size_t)jb * jb;
            n_s1++;
        }

        const size_t a22_off_b = ((size_t)r0 * lds + r0) * sizeof(float);
        float *a22_ptr = s_ptr + (size_t)r0 * lds + r0;

        // X = A22 * V (m x jb) on GPU / Whole-Machine HETERO (or CPU for tiny tail)
        if (m >= 256u) {
            st = run_gpu_or_hetero_gemm_f32(
                eng, is_hetero, 0.82f, 0, 0, m, jb, m, eng->work_s_buf,
                a22_off_b, lds, vw_buf, v_off_b, jb, vw_buf, x_off_b, jb, 0u,
                gpu_ns_out);
        } else {
            st = bm_cpu_eigen_gemm_f32(0, 0, m, jb, m, a22_ptr, lds, v_cur, jb,
                                       x_cur, jb, 0, 0u);
        }
        if (st != BM_OK) {
            break;
        }

        // Small skinny contractions Y = X*T, G = V^T*Y, M = sym(T^T*G)/2, W = Y - V*M
        st = bm_cpu_eigen_gemm_f32(0, 0, m, jb, jb, x_cur, jb, t_cur, jb, y_cur,
                                   jb, 0, 0u);
        if (st == BM_OK) {
            st = bm_cpu_eigen_gemm_f32(1, 0, jb, jb, m, v_cur, jb, y_cur, jb,
                                       g_cur, jb, 0, 0u);
        }
        if (st == BM_OK) {
            st = bm_cpu_eigen_gemm_f32(1, 0, jb, jb, jb, t_cur, jb, g_cur, jb,
                                       m_cur, jb, 0, 0u);
        }
        if (st != BM_OK) {
            break;
        }
        for (uint32_t i = 0u; i < jb; i++) {
            for (uint32_t j = i; j < jb; j++) {
                const float sym =
                    0.25f * (m_cur[(size_t)i * jb + j] + m_cur[(size_t)j * jb + i]);
                m_cur[(size_t)i * jb + j] = sym;
                m_cur[(size_t)j * jb + i] = sym;
            }
        }
        memcpy(w_cur, y_cur, (size_t)m * jb * sizeof(float));
        st = bm_cpu_eigen_gemm_f32(0, 0, m, jb, jb, v_cur, jb, m_cur, jb, w_cur,
                                   jb, 2, 0u);
        if (st != BM_OK) {
            break;
        }

        // Lower-triangle SYR2K A22 -= V*W^T + W*V^T + symmetric mirror
        if (m >= 256u) {
            const float f_syr =
                eng->forced_split > 0.0f ? eng->forced_split : 0.72f;
            uint32_t gpu_r = m;
            if (is_hetero && f_syr < 0.999f && m >= 1024u) {
                // Lower-triangle area is proportional to r^2, so split at sqrt(f).
                gpu_r = (uint32_t)((double)m * sqrt((double)f_syr));
                gpu_r = (gpu_r + 31u) & ~63u;
                if (gpu_r >= m || m - gpu_r < 64u) {
                    gpu_r = m;
                }
            }
            const int need_mirror = (r0 + nb + 1u < n);
            id<MTLCommandBuffer> cb = nil;
            uint64_t sig = 0u;
            if (gpu_r > 0u) {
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
                encode_eig_syr2k(eng, enc, m, jb, vw_buf, v_off_b, jb, vw_buf,
                                 w_off_b, jb, eng->work_s_buf, a22_off_b, lds,
                                 0u, gpu_r);
                if (gpu_r == m && need_mirror) {
                    encode_eig_mirror(eng, enc, m, eng->work_s_buf, a22_off_b,
                                      lds);
                }
                [enc endEncoding];
                sig = eig_commit_event(eng, cb);
            }
            bm_status cst = BM_OK;
            if (gpu_r < m) {
                cst = bm_cpu_eigen_syr2k_f32(m, jb, v_cur, jb, w_cur, jb,
                                             a22_ptr, lds, gpu_r, m, 0u);
            }
            bm_status gst =
                (cb != nil) ? eig_wait_event(eng, cb, sig, gpu_ns_out) : BM_OK;
            st = cst != BM_OK ? cst : gst;
            if (st == BM_OK && gpu_r < m && need_mirror) {
                id<MTLCommandBuffer> mcb = [eng->queue commandBuffer];
                if (mcb == nil) {
                    st = BM_ERR_METAL;
                    break;
                }
                id<MTLComputeCommandEncoder> menc = [mcb computeCommandEncoder];
                if (menc == nil) {
                    st = BM_ERR_METAL;
                    break;
                }
                encode_eig_mirror(eng, menc, m, eng->work_s_buf, a22_off_b,
                                  lds);
                [menc endEncoding];
                const uint64_t msig = eig_commit_event(eng, mcb);
                st = eig_wait_event(eng, mcb, msig, gpu_ns_out);
            }
        } else {
            st = bm_cpu_eigen_syr2k_f32(m, jb, v_cur, jb, w_cur, jb, a22_ptr,
                                        lds, 0u, m, 0u);
            if (st == BM_OK && r0 + nb + 1u < n) {
                for (uint32_t i = 0u; i < m; i++) {
                    for (uint32_t j = 0u; j < i; j++) {
                        a22_ptr[(size_t)j * lds + i] =
                            a22_ptr[(size_t)i * lds + j];
                    }
                }
            }
        }
    }

    if (st == BM_OK) {
        for (uint32_t c = k; c < n; c++) {
            float *dst = ab + (size_t)c * ldb;
            for (uint32_t r = c; r < n; r++) {
                dst[r - c] = s_ptr[(size_t)r * lds + c];
            }
        }
    }

    free(t_cur);
    free(r_cur);
    free(g_cur);
    free(m_cur);
    vw_buf = nil;
    if (st != BM_OK) {
        free(ab);
        free(s1_blks);
        return st;
    }

    // 4. Stage 2: 10-Core Cache-Resident Pipelined Band -> Tridiagonal.
    size_t *sweep_off = (size_t *)malloc(((size_t)n + 1u) * sizeof(size_t));
    double *d = (double *)malloc((size_t)n * sizeof(double));
    double *e = (double *)malloc((size_t)n * sizeof(double));
    if (sweep_off == NULL || d == NULL || e == NULL) {
        free(ab);
        free(s1_blks);
        free(sweep_off);
        free(d);
        free(e);
        return BM_ERR_MEMORY;
    }
    const size_t total_refs = bm_cpu_eigen_bulge_prefix_sums(n, nb, sweep_off);
    float *v_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                       ? (float *)malloc(total_refs * nb * sizeof(float))
                       : NULL;
    float *tau_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                         ? (float *)malloc(total_refs * sizeof(float))
                         : NULL;
    if (job == BM_EIGEN_VECTORS && total_refs > 0u &&
        (v_raw == NULL || tau_raw == NULL)) {
        free(ab);
        free(s1_blks);
        free(sweep_off);
        free(d);
        free(e);
        free(v_raw);
        free(tau_raw);
        return BM_ERR_MEMORY;
    }

    st = bm_cpu_eigen_band2tridiag_f32(n, nb, ab, ldb, d, e,
                                       job == BM_EIGEN_VECTORS, sweep_off,
                                       v_raw, tau_raw, 0u);
    free(ab);
    if (st != BM_OK) {
        free(s1_blks);
        free(sweep_off);
        free(d);
        free(e);
        free(v_raw);
        free(tau_raw);
        return st;
    }

    // 5. Stage 3: Tridiagonal Divide-and-Conquer (STEDC) with GPU GEMM Callback.
    const uint32_t ldz = eig_pad_ld_f32(n);
    if (job == BM_EIGEN_VECTORS) {
        st = ensure_buf(eng->device, &eng->work_z_buf, &eng->work_z_cap,
                        (size_t)n * ldz * sizeof(float),
                        MTLResourceStorageModeShared);
        if (st != BM_OK) {
            free(s1_blks);
            free(sweep_off);
            free(d);
            free(e);
            free(v_raw);
            free(tau_raw);
            return st;
        }
    }
    eig_dc_cb_ctx dc_ctx = {.eng = eng, .gpu_ns_out = gpu_ns_out};
    st = bm_cpu_eigen_stedc_f32(
        n, d, e,
        job == BM_EIGEN_VECTORS ? (float *)eng->work_z_buf.contents : NULL, ldz,
        job == BM_EIGEN_VECTORS, 0u, eig_dc_gemm_cb, &dc_ctx);
    free(e);
    if (st == BM_OK) {
        float *w_out = (float *)malloc((size_t)n * sizeof(float));
        if (w_out == NULL) {
            st = BM_ERR_MEMORY;
        } else {
            for (uint32_t i = 0u; i < n; i++) {
                w_out[i] = (float)(exp_a != 0 ? ldexp(d[i], exp_a) : d[i]);
            }
            st = eig_blit_vec_out(eng, w_out, n, w_buf, gpu_ns_out);
            free(w_out);
        }
    }
    free(d);
    if (st != BM_OK || job == BM_EIGEN_VALUES_ONLY) {
        free(s1_blks);
        free(sweep_off);
        free(v_raw);
        free(tau_raw);
        return st;
    }

    // 6. Stage 4: Fused Wavefront Bulge + Stage-1 Back-Transform (GPU / HETERO).
    void *bulge_blks_v = NULL;
    size_t n_bulge = 0u, bv_tot = 0u, bt_tot = 0u;
    float *bv_host = NULL, *bt_host = NULL;
    st = bm_cpu_eigen_build_bulge_wy_f32(n, nb, 32u, sweep_off, v_raw, tau_raw,
                                         &bulge_blks_v, &n_bulge, &bv_host,
                                         &bv_tot, &bt_host, &bt_tot, 0u);
    free(sweep_off);
    free(v_raw);
    free(tau_raw);
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->work_v_buf, &eng->work_v_cap,
                        (bv_tot > 0u ? bv_tot : 1u) * sizeof(float),
                        MTLResourceStorageModeShared);
        if (st == BM_OK) {
            st = ensure_buf(eng->device, &eng->work_t_buf, &eng->work_t_cap,
                            (bt_tot > 0u ? bt_tot : 1u) * sizeof(float),
                            MTLResourceStorageModeShared);
        }
        if (st == BM_OK) {
            if (bv_tot > 0u) {
                memcpy(eng->work_v_buf.contents, bv_host,
                       bv_tot * sizeof(float));
            }
            if (bt_tot > 0u) {
                memcpy(eng->work_t_buf.contents, bt_host,
                       bt_tot * sizeof(float));
            }
            st = run_stage4_gpu_or_hetero(
                eng, is_hetero, n, n, n, eng->work_z_buf, ldz,
                (const eig_cpu_wy_blk *)bulge_blks_v, n_bulge, eng->work_v_buf,
                eng->work_t_buf, s1_blks, n_s1, s1v_buf, s1t_buf, gpu_ns_out);
        }
    }
    free(bulge_blks_v);
    free(bv_host);
    free(bt_host);
    free(s1_blks);

    if (st == BM_OK) {
        st = eig_copy_mat_out(eng, eng->work_z_buf, ldz, a_buf, lda, n, n,
                              gpu_ns_out);
    }
    return st;
}

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine FP32 Exact GESVD (QR-First + 2-Stage Bidiag)
// ---------------------------------------------------------------------------

static bm_status sgesvd_tall_gpu_or_hetero(
    bm_gpu_eigen *eng, int is_hetero, bm_eigen_job job, uint32_t m, uint32_t n,
    id<MTLBuffer> aw_buf, uint32_t ldw, id<MTLBuffer> s_buf,
    id<MTLBuffer> u_buf, uint32_t ldu, id<MTLBuffer> vt_buf, uint32_t ldvt,
    int exp_a, double *gpu_ns_out)
{
    // Small base case: run CPU FP32 exact SVD (promotes n <= 64 to FP64).
    if (n <= 256u && m < (n * 8u) / 5u) {
        float *s_tmp = (float *)malloc((size_t)n * sizeof(float));
        float *u_tmp = (job == BM_EIGEN_VECTORS)
                           ? (float *)malloc((size_t)m * n * sizeof(float))
                           : NULL;
        float *vt_tmp = (job == BM_EIGEN_VECTORS)
                            ? (float *)malloc((size_t)n * n * sizeof(float))
                            : NULL;
        if (s_tmp == NULL ||
            (job == BM_EIGEN_VECTORS && (u_tmp == NULL || vt_tmp == NULL))) {
            free(s_tmp);
            free(u_tmp);
            free(vt_tmp);
            return BM_ERR_MEMORY;
        }
        bm_status st = bm_cpu_eigen_sgesvd(
            job, m, n, (float *)aw_buf.contents, ldw, s_tmp, u_tmp, n, vt_tmp,
            n, 0u);
        if (st == BM_OK) {
            if (exp_a != 0) {
                for (uint32_t i = 0u; i < n; i++) {
                    s_tmp[i] = ldexpf(s_tmp[i], exp_a);
                }
            }
            st = eig_blit_vec_out(eng, s_tmp, n, s_buf, gpu_ns_out);
        }
        if (st == BM_OK && job == BM_EIGEN_VECTORS) {
            id<MTLBuffer> su =
                [eng->device newBufferWithBytes:u_tmp
                                         length:(size_t)m * n * sizeof(float)
                                        options:MTLResourceStorageModeShared];
            id<MTLBuffer> sv =
                [eng->device newBufferWithBytes:vt_tmp
                                         length:(size_t)n * n * sizeof(float)
                                        options:MTLResourceStorageModeShared];
            if (su == nil || sv == nil) {
                st = BM_ERR_MEMORY;
            } else {
                st = eig_copy_mat_out(eng, su, n, u_buf, ldu, m, n, gpu_ns_out);
                if (st == BM_OK) {
                    st = eig_copy_mat_out(eng, sv, n, vt_buf, ldvt, n, n,
                                          gpu_ns_out);
                }
            }
        }
        free(s_tmp);
        free(u_tmp);
        free(vt_tmp);
        return st;
    }

    // Tall-Skinny QR-First Path (m >= 1.6 * n): reuse landed bm_gpu_qr!
    if (m >= (n * 8u) / 5u && n >= 1u) {
        bm_gpu_qr *qr = NULL;
        bm_status st = eig_get_qr_child(eng, is_hetero, &qr);
        if (st != BM_OK) {
            return st;
        }
        const uint32_t ldr = eig_pad_ld_f32(n);
        id<MTLBuffer> tau_buf =
            [eng->device newBufferWithLength:(size_t)n * sizeof(float)
                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> r_buf =
            [eng->device newBufferWithLength:(size_t)n * ldr * sizeof(float)
                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> ur_buf =
            (job == BM_EIGEN_VECTORS)
                ? [eng->device
                      newBufferWithLength:(size_t)n * ldr * sizeof(float)
                                  options:MTLResourceStorageModeShared]
                : nil;
        if (tau_buf == nil || r_buf == nil ||
            (job == BM_EIGEN_VECTORS && ur_buf == nil)) {
            return BM_ERR_MEMORY;
        }
        double qr_ns = 0.0;
        st = bm_gpu_qr_sgeqrf(qr, m, n, (__bridge void *)aw_buf, ldw,
                              (__bridge void *)tau_buf,
                              gpu_ns_out != NULL ? &qr_ns : NULL);
        if (gpu_ns_out != NULL) {
            *gpu_ns_out += qr_ns;
        }
        if (st != BM_OK) {
            return st;
        }
        float *rp = (float *)r_buf.contents;
        const float *ap = (const float *)aw_buf.contents;
        memset(rp, 0, (size_t)n * ldr * sizeof(float));
        for (uint32_t r = 0u; r < n; r++) {
            memcpy(rp + (size_t)r * ldr + r, ap + (size_t)r * ldw + r,
                   (size_t)(n - r) * sizeof(float));
        }
        st = sgesvd_tall_gpu_or_hetero(eng, is_hetero, job, n, n, r_buf, ldr,
                                       s_buf, ur_buf, ldr, vt_buf, ldvt, exp_a,
                                       gpu_ns_out);
        if (st != BM_OK || job == BM_EIGEN_VALUES_ONLY) {
            return st;
        }

        // Form U = Q * [U_R; 0] via bm_gpu_qr_sormqr!
        const int u_priv = is_buf_private(u_buf);
        const uint32_t ldu_w = u_priv ? eig_pad_ld_f32(n) : ldu;
        id<MTLBuffer> u_work =
            u_priv ? [eng->device
                         newBufferWithLength:(size_t)m * ldu_w * sizeof(float)
                                     options:MTLResourceStorageModeShared]
                   : u_buf;
        if (u_work == nil) {
            return BM_ERR_MEMORY;
        }
        float *up = (float *)u_work.contents;
        const float *urp = (const float *)ur_buf.contents;
        for (uint32_t r = 0u; r < n; r++) {
            memcpy(up + (size_t)r * ldu_w, urp + (size_t)r * ldr,
                   (size_t)n * sizeof(float));
        }
        for (uint32_t r = n; r < m; r++) {
            memset(up + (size_t)r * ldu_w, 0, (size_t)n * sizeof(float));
        }
        double orm_ns = 0.0;
        st = bm_gpu_qr_sormqr(qr, BM_QR_NO_TRANS, m, n, n,
                              (__bridge void *)aw_buf, ldw,
                              (__bridge void *)tau_buf, (__bridge void *)u_work,
                              ldu_w, gpu_ns_out != NULL ? &orm_ns : NULL);
        if (gpu_ns_out != NULL) {
            *gpu_ns_out += orm_ns;
        }
        if (st == BM_OK && u_priv) {
            st = eig_copy_mat_out(eng, u_work, ldu_w, u_buf, ldu, m, n,
                                  gpu_ns_out);
        }
        return st;
    }

    // 2-Stage Bidiagonalization (m >= n > 256)
    const uint32_t nb = (n <= 1536u) ? 48u : 64u;
    const uint32_t stride = 3u * nb + 1u;
    const uint32_t max_steps = (n + nb - 1u) / nb;
    float *bb = (float *)calloc((size_t)n * stride, sizeof(float));
    eig_cpu_s1_blk *sl_blks =
        (eig_cpu_s1_blk *)malloc(max_steps * sizeof(eig_cpu_s1_blk));
    eig_cpu_s1_blk *sr_blks =
        (eig_cpu_s1_blk *)malloc(max_steps * sizeof(eig_cpu_s1_blk));
    const size_t sl_v_cap = (size_t)m * n + (size_t)m * nb;
    const size_t sr_v_cap = (size_t)n * n + (size_t)n * nb;
    const size_t s_t_cap = (size_t)max_steps * nb * nb;
    id<MTLBuffer> slv_buf =
        (job == BM_EIGEN_VECTORS)
            ? [eng->device
                  newBufferWithLength:sl_v_cap * sizeof(float)
                              options:MTLResourceStorageModeShared]
            : nil;
    id<MTLBuffer> slt_buf =
        (job == BM_EIGEN_VECTORS)
            ? [eng->device
                  newBufferWithLength:s_t_cap * sizeof(float)
                              options:MTLResourceStorageModeShared]
            : nil;
    id<MTLBuffer> srv_buf =
        (job == BM_EIGEN_VECTORS)
            ? [eng->device
                  newBufferWithLength:sr_v_cap * sizeof(float)
                              options:MTLResourceStorageModeShared]
            : nil;
    id<MTLBuffer> srt_buf =
        (job == BM_EIGEN_VECTORS)
            ? [eng->device
                  newBufferWithLength:s_t_cap * sizeof(float)
                              options:MTLResourceStorageModeShared]
            : nil;
    id<MTLBuffer> vcur_buf =
        [eng->device newBufferWithLength:(size_t)m * nb * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> tcur_buf =
        [eng->device newBufferWithLength:(size_t)nb * nb * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    const uint32_t ldw_tmp = (m > n ? m : n);
    const uint32_t ldw_pad = (ldw_tmp + 15u) & ~15u;
    bm_status st = ensure_buf(eng->device, &eng->w1_buf, &eng->w1_cap,
                              (size_t)nb * ldw_pad * sizeof(float),
                              MTLResourceStorageModePrivate);
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->w2_buf, &eng->w2_cap,
                        (size_t)nb * ldw_pad * sizeof(float),
                        MTLResourceStorageModePrivate);
    }
    float *rl_cur = (float *)malloc((size_t)nb * nb * sizeof(float));
    if (st != BM_OK || bb == NULL || sl_blks == NULL || sr_blks == NULL ||
        (job == BM_EIGEN_VECTORS &&
         (slv_buf == nil || slt_buf == nil || srv_buf == nil ||
          srt_buf == nil)) ||
        vcur_buf == nil || tcur_buf == nil || rl_cur == NULL) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(rl_cur);
        return st != BM_OK ? st : BM_ERR_MEMORY;
    }

    float *aw = (float *)aw_buf.contents;
    float *v_cur = (float *)vcur_buf.contents;
    float *t_cur = (float *)tcur_buf.contents;
    size_t n_sl = 0u, sl_v_off = 0u, sl_t_off = 0u;
    size_t n_sr = 0u, sr_v_off = 0u, sr_t_off = 0u;

    for (uint32_t k = 0u; k < n && st == BM_OK; k += nb) {
        const uint32_t jb = n - k < nb ? n - k : nb;
        const uint32_t rows = m - k;

        // 1a. Left QR panel A[k..m-1, k..k+jb-1]
        st = bm_cpu_eigen_qr_panel_f32(rows, jb, aw + (size_t)k * ldw + k, ldw,
                                       rl_cur, jb, v_cur, jb, t_cur, jb);
        if (st != BM_OK) {
            break;
        }
        for (uint32_t r = 0u; r < jb; r++) {
            for (uint32_t c = r; c < jb; c++) {
                bb[(size_t)(k + r) * stride + (c - r + nb)] =
                    rl_cur[(size_t)r * jb + c];
            }
        }
        if (job == BM_EIGEN_VECTORS) {
            sl_blks[n_sl].r0 = k;
            sl_blks[n_sl].m_rows = rows;
            sl_blks[n_sl].jb = jb;
            sl_blks[n_sl].v_off = sl_v_off;
            sl_blks[n_sl].t_off = sl_t_off;
            memcpy((float *)slv_buf.contents + sl_v_off, v_cur,
                   (size_t)rows * jb * sizeof(float));
            memcpy((float *)slt_buf.contents + sl_t_off, t_cur,
                   (size_t)jb * jb * sizeof(float));
            sl_v_off += (size_t)rows * jb;
            sl_t_off += (size_t)jb * jb;
            n_sl++;
        }

        if (k + jb < n) {
            const uint32_t rem_c = n - (k + jb);
            const size_t tr_off =
                ((size_t)k * ldw + (k + jb)) * sizeof(float);
            const uint32_t ldw_c = (rem_c + 15u) & ~15u;

            // 1b. Apply Q_L^T = I - V * T^T * V^T to A[k..m-1, k+jb..n-1]
            if (rem_c >= 192u && rows >= 192u) {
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
                st = encode_eig_gemm(eng, enc, 1, 0, jb, rem_c, rows, vcur_buf,
                                     0u, jb, aw_buf, tr_off, ldw, eng->w1_buf,
                                     0u, ldw_c, 0u);
                if (st == BM_OK) {
                    st = encode_eig_gemm(eng, enc, 1, 0, jb, rem_c, jb,
                                         tcur_buf, 0u, jb, eng->w1_buf, 0u,
                                         ldw_c, eng->w2_buf, 0u, ldw_c, 0u);
                }
                if (st == BM_OK) {
                    st = encode_eig_gemm(eng, enc, 0, 0, rows, rem_c, jb,
                                         vcur_buf, 0u, jb, eng->w2_buf, 0u,
                                         ldw_c, aw_buf, tr_off, ldw, 2u);
                }
                [enc endEncoding];
                if (st == BM_OK) {
                    const uint64_t sig = eig_commit_event(eng, cb);
                    st = eig_wait_event(eng, cb, sig, gpu_ns_out);
                }
            } else {
                float *w1h = (float *)malloc((size_t)jb * rem_c * sizeof(float));
                float *w2h = (float *)malloc((size_t)jb * rem_c * sizeof(float));
                if (w1h == NULL || w2h == NULL) {
                    free(w1h);
                    free(w2h);
                    st = BM_ERR_MEMORY;
                    break;
                }
                float *tr_a = aw + (size_t)k * ldw + (k + jb);
                st = bm_cpu_eigen_gemm_f32(1, 0, jb, rem_c, rows, v_cur, jb,
                                           tr_a, ldw, w1h, rem_c, 0, 0u);
                if (st == BM_OK) {
                    st = bm_cpu_eigen_gemm_f32(1, 0, jb, rem_c, jb, t_cur, jb,
                                               w1h, rem_c, w2h, rem_c, 0, 0u);
                }
                if (st == BM_OK) {
                    st = bm_cpu_eigen_gemm_f32(0, 0, rows, rem_c, jb, v_cur, jb,
                                               w2h, rem_c, tr_a, ldw, 2, 0u);
                }
                free(w1h);
                free(w2h);
            }
            if (st != BM_OK) {
                break;
            }

            // 1c. Right LQ panel A[k..k+jb-1, k+jb..n-1]
            const uint32_t jbr = jb < rem_c ? jb : rem_c;
            st = bm_cpu_eigen_lq_panel_f32(jb, rem_c,
                                           aw + (size_t)k * ldw + (k + jb), ldw,
                                           rl_cur, jbr, v_cur, jbr, t_cur, jbr);
            if (st != BM_OK) {
                break;
            }
            for (uint32_t r = 0u; r < jb; r++) {
                const uint32_t clim = r + 1u < jbr ? r + 1u : jbr;
                for (uint32_t c = 0u; c < clim; c++) {
                    const uint32_t gr = k + r;
                    const uint32_t gc = k + jb + c;
                    bb[(size_t)gr * stride + (gc - gr + nb)] =
                        rl_cur[(size_t)r * jbr + c];
                }
            }
            if (job == BM_EIGEN_VECTORS) {
                sr_blks[n_sr].r0 = k + jb;
                sr_blks[n_sr].m_rows = rem_c;
                sr_blks[n_sr].jb = jbr;
                sr_blks[n_sr].v_off = sr_v_off;
                sr_blks[n_sr].t_off = sr_t_off;
                memcpy((float *)srv_buf.contents + sr_v_off, v_cur,
                       (size_t)rem_c * jbr * sizeof(float));
                memcpy((float *)srt_buf.contents + sr_t_off, t_cur,
                       (size_t)jbr * jbr * sizeof(float));
                sr_v_off += (size_t)rem_c * jbr;
                sr_t_off += (size_t)jbr * jbr;
                n_sr++;
            }

            // 1d. Apply Q_R = I - V * T * V^T from right to A[k+jb..m-1, k+jb..n-1]
            const uint32_t rem_r = m - (k + jb);
            if (rem_r > 0u) {
                const size_t a22_off =
                    ((size_t)(k + jb) * ldw + (k + jb)) * sizeof(float);
                if (rem_r >= 192u && rem_c >= 192u) {
                    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                    if (cb == nil) {
                        st = BM_ERR_METAL;
                        break;
                    }
                    id<MTLComputeCommandEncoder> enc =
                        [cb computeCommandEncoder];
                    if (enc == nil) {
                        st = BM_ERR_METAL;
                        break;
                    }
                    st = encode_eig_gemm(eng, enc, 0, 0, rem_r, jbr, rem_c,
                                         aw_buf, a22_off, ldw, vcur_buf, 0u,
                                         jbr, eng->w1_buf, 0u, jbr, 0u);
                    if (st == BM_OK) {
                        st = encode_eig_gemm(eng, enc, 0, 0, rem_r, jbr, jbr,
                                             eng->w1_buf, 0u, jbr, tcur_buf, 0u,
                                             jbr, eng->w2_buf, 0u, jbr, 0u);
                    }
                    if (st == BM_OK) {
                        st = encode_eig_gemm(eng, enc, 0, 1, rem_r, rem_c, jbr,
                                             eng->w2_buf, 0u, jbr, vcur_buf, 0u,
                                             jbr, aw_buf, a22_off, ldw, 2u);
                    }
                    [enc endEncoding];
                    if (st == BM_OK) {
                        const uint64_t sig = eig_commit_event(eng, cb);
                        st = eig_wait_event(eng, cb, sig, gpu_ns_out);
                    }
                } else {
                    float *w1h =
                        (float *)malloc((size_t)rem_r * jbr * sizeof(float));
                    float *w2h =
                        (float *)malloc((size_t)rem_r * jbr * sizeof(float));
                    if (w1h == NULL || w2h == NULL) {
                        free(w1h);
                        free(w2h);
                        st = BM_ERR_MEMORY;
                        break;
                    }
                    float *a22 = aw + (size_t)(k + jb) * ldw + (k + jb);
                    st = bm_cpu_eigen_gemm_f32(0, 0, rem_r, jbr, rem_c, a22,
                                               ldw, v_cur, jbr, w1h, jbr, 0, 0u);
                    if (st == BM_OK) {
                        st = bm_cpu_eigen_gemm_f32(0, 0, rem_r, jbr, jbr, w1h,
                                                   jbr, t_cur, jbr, w2h, jbr, 0,
                                                   0u);
                    }
                    if (st == BM_OK) {
                        st = bm_cpu_eigen_gemm_f32(0, 1, rem_r, rem_c, jbr, w2h,
                                                   jbr, v_cur, jbr, a22, ldw, 2,
                                                   0u);
                    }
                    free(w1h);
                    free(w2h);
                }
            }
        }
    }

    free(rl_cur);
    vcur_buf = nil;
    tcur_buf = nil;
    if (st != BM_OK) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        return st;
    }

    // Stage 2: 10-Core Pipelined Band -> Upper Bidiagonal.
    size_t *sweep_off = (size_t *)malloc(((size_t)n + 1u) * sizeof(size_t));
    double *d = (double *)malloc((size_t)n * sizeof(double));
    double *e = (double *)malloc((size_t)n * sizeof(double));
    if (sweep_off == NULL || d == NULL || e == NULL) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(sweep_off);
        free(d);
        free(e);
        return BM_ERR_MEMORY;
    }
    const size_t total_refs = bm_cpu_eigen_bulge_prefix_sums(n, nb, sweep_off);
    float *vl_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                        ? (float *)malloc(total_refs * nb * sizeof(float))
                        : NULL;
    float *taul_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                          ? (float *)malloc(total_refs * sizeof(float))
                          : NULL;
    float *vr_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                        ? (float *)malloc(total_refs * nb * sizeof(float))
                        : NULL;
    float *taur_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                          ? (float *)malloc(total_refs * sizeof(float))
                          : NULL;
    if (job == BM_EIGEN_VECTORS && total_refs > 0u &&
        (vl_raw == NULL || taul_raw == NULL || vr_raw == NULL ||
         taur_raw == NULL)) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(sweep_off);
        free(d);
        free(e);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        return BM_ERR_MEMORY;
    }

    st = bm_cpu_eigen_band2bidiag_f32(n, nb, bb, stride, d, e,
                                      job == BM_EIGEN_VECTORS, sweep_off,
                                      vl_raw, taul_raw, vr_raw, taur_raw, 0u);
    free(bb);
    if (st != BM_OK) {
        free(sl_blks);
        free(sr_blks);
        free(sweep_off);
        free(d);
        free(e);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        return st;
    }

    // Stage 3: Bidiagonal Divide-and-Conquer (BDSDC) with GPU GEMM Callback.
    const uint32_t ldz = eig_pad_ld_f32(n);
    id<MTLBuffer> ub_buf =
        (job == BM_EIGEN_VECTORS)
            ? [eng->device
                  newBufferWithLength:(size_t)m * ldz * sizeof(float)
                              options:MTLResourceStorageModeShared]
            : nil;
    id<MTLBuffer> vtb_buf =
        (job == BM_EIGEN_VECTORS)
            ? [eng->device
                  newBufferWithLength:(size_t)n * ldz * sizeof(float)
                              options:MTLResourceStorageModeShared]
            : nil;
    if (job == BM_EIGEN_VECTORS && (ub_buf == nil || vtb_buf == nil)) {
        free(sl_blks);
        free(sr_blks);
        free(sweep_off);
        free(d);
        free(e);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        return BM_ERR_MEMORY;
    }
    eig_dc_cb_ctx dc_ctx = {.eng = eng, .gpu_ns_out = gpu_ns_out};
    st = bm_cpu_eigen_bdsdc_f32(
        n, d, e, job == BM_EIGEN_VECTORS ? (float *)ub_buf.contents : NULL, ldz,
        job == BM_EIGEN_VECTORS ? (float *)vtb_buf.contents : NULL, ldz,
        job == BM_EIGEN_VECTORS, 0u, eig_dc_gemm_cb, &dc_ctx);
    free(e);
    if (st == BM_OK) {
        float *s_out = (float *)malloc((size_t)n * sizeof(float));
        if (s_out == NULL) {
            st = BM_ERR_MEMORY;
        } else {
            for (uint32_t i = 0u; i < n; i++) {
                s_out[i] = (float)(exp_a != 0 ? ldexp(d[i], exp_a) : d[i]);
            }
            st = eig_blit_vec_out(eng, s_out, n, s_buf, gpu_ns_out);
            free(s_out);
        }
    }
    free(d);
    if (st != BM_OK || job == BM_EIGEN_VALUES_ONLY) {
        free(sl_blks);
        free(sr_blks);
        free(sweep_off);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        return st;
    }

    // Stage 4a: Back-Transform U = Q_L1 * Q_L2 * [ub; 0]
    if (m > n) {
        memset((float *)ub_buf.contents + (size_t)n * ldz, 0,
               (size_t)(m - n) * ldz * sizeof(float));
    }
    void *blks_v = NULL;
    size_t n_bulge = 0u, bv_tot = 0u, bt_tot = 0u;
    float *bv_host = NULL, *bt_host = NULL;
    st = bm_cpu_eigen_build_bulge_wy_f32(n, nb, 32u, sweep_off, vl_raw,
                                         taul_raw, &blks_v, &n_bulge, &bv_host,
                                         &bv_tot, &bt_host, &bt_tot, 0u);
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->work_v_buf, &eng->work_v_cap,
                        (bv_tot > 0u ? bv_tot : 1u) * sizeof(float),
                        MTLResourceStorageModeShared);
        if (st == BM_OK) {
            st = ensure_buf(eng->device, &eng->work_t_buf, &eng->work_t_cap,
                            (bt_tot > 0u ? bt_tot : 1u) * sizeof(float),
                            MTLResourceStorageModeShared);
        }
        if (st == BM_OK) {
            if (bv_tot > 0u) {
                memcpy(eng->work_v_buf.contents, bv_host,
                       bv_tot * sizeof(float));
            }
            if (bt_tot > 0u) {
                memcpy(eng->work_t_buf.contents, bt_host,
                       bt_tot * sizeof(float));
            }
            st = run_stage4_gpu_or_hetero(
                eng, is_hetero, m, n, n, ub_buf, ldz,
                (const eig_cpu_wy_blk *)blks_v, n_bulge, eng->work_v_buf,
                eng->work_t_buf, sl_blks, n_sl, slv_buf, slt_buf, gpu_ns_out);
        }
        if (st == BM_OK) {
            st = eig_copy_mat_out(eng, ub_buf, ldz, u_buf, ldu, m, n,
                                  gpu_ns_out);
        }
    }
    free(blks_v);
    free(bv_host);
    free(bt_host);
    blks_v = NULL;
    bv_host = NULL;
    bt_host = NULL;

    // Stage 4b: Transpose vtb -> ub_buf, Back-Transform V, Transpose V -> vt_buf!
    if (st == BM_OK) {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            st = BM_ERR_METAL;
        } else {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                st = BM_ERR_METAL;
            } else {
                encode_eig_transpose(eng, enc, n, n, vtb_buf, 0u, ldz, ub_buf,
                                     0u, ldz, 1.0f);
                [enc endEncoding];
                const uint64_t sig = eig_commit_event(eng, cb);
                st = eig_wait_event(eng, cb, sig, gpu_ns_out);
            }
        }
    }
    if (st == BM_OK) {
        st = bm_cpu_eigen_build_bulge_wy_f32(n, nb, 32u, sweep_off, vr_raw,
                                             taur_raw, &blks_v, &n_bulge,
                                             &bv_host, &bv_tot, &bt_host,
                                             &bt_tot, 0u);
        if (st == BM_OK) {
            st = ensure_buf(eng->device, &eng->work_v_buf, &eng->work_v_cap,
                            (bv_tot > 0u ? bv_tot : 1u) * sizeof(float),
                            MTLResourceStorageModeShared);
            if (st == BM_OK) {
                st = ensure_buf(eng->device, &eng->work_t_buf, &eng->work_t_cap,
                                (bt_tot > 0u ? bt_tot : 1u) * sizeof(float),
                                MTLResourceStorageModeShared);
            }
            if (st == BM_OK) {
                if (bv_tot > 0u) {
                    memcpy(eng->work_v_buf.contents, bv_host,
                           bv_tot * sizeof(float));
                }
                if (bt_tot > 0u) {
                    memcpy(eng->work_t_buf.contents, bt_host,
                           bt_tot * sizeof(float));
                }
                st = run_stage4_gpu_or_hetero(
                    eng, is_hetero, n, n, n, ub_buf, ldz,
                    (const eig_cpu_wy_blk *)blks_v, n_bulge, eng->work_v_buf,
                    eng->work_t_buf, sr_blks, n_sr, srv_buf, srt_buf,
                    gpu_ns_out);
            }
        }
        if (st == BM_OK) {
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    st = BM_ERR_METAL;
                } else {
                    encode_eig_transpose(eng, enc, n, n, ub_buf, 0u, ldz,
                                         vt_buf, 0u, ldvt, 1.0f);
                    [enc endEncoding];
                    const uint64_t sig = eig_commit_event(eng, cb);
                    st = eig_wait_event(eng, cb, sig, gpu_ns_out);
                }
            }
        }
    }

    free(blks_v);
    free(bv_host);
    free(bt_host);
    free(sl_blks);
    free(sr_blks);
    free(sweep_off);
    free(vl_raw);
    free(taul_raw);
    free(vr_raw);
    free(taur_raw);
    return st;
}


static bm_status sgesvd_gpu_or_hetero(bm_gpu_eigen *eng, int is_hetero,
                                      bm_eigen_job job, uint32_t m, uint32_t n,
                                      id<MTLBuffer> a_buf, uint32_t lda,
                                      id<MTLBuffer> s_buf, id<MTLBuffer> u_buf,
                                      uint32_t ldu, id<MTLBuffer> vt_buf,
                                      uint32_t ldvt, double *gpu_ns_out)
{
    const uint32_t k_min = m < n ? m : n;
    float anrm = 0.0f;
    bm_status st =
        eig_gpu_scan_rect(eng, a_buf, m, n, lda, &anrm, gpu_ns_out);
    if (st != BM_OK) {
        return st;
    }

    if (anrm == 0.0f) {
        float *s_zero = (float *)calloc(k_min, sizeof(float));
        if (s_zero == NULL) {
            return BM_ERR_MEMORY;
        }
        st = eig_blit_vec_out(eng, s_zero, k_min, s_buf, gpu_ns_out);
        free(s_zero);
        if (st == BM_OK && job == BM_EIGEN_VECTORS) {
            const uint32_t ldu_w = eig_pad_ld_f32(k_min);
            const uint32_t ldv_w = eig_pad_ld_f32(n);
            id<MTLBuffer> u_id = [eng->device
                newBufferWithLength:(size_t)m * ldu_w * sizeof(float)
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> v_id = [eng->device
                newBufferWithLength:(size_t)k_min * ldv_w * sizeof(float)
                            options:MTLResourceStorageModeShared];
            if (u_id == nil || v_id == nil) {
                return BM_ERR_MEMORY;
            }
            float *up = (float *)u_id.contents;
            float *vp = (float *)v_id.contents;
            memset(up, 0, (size_t)m * ldu_w * sizeof(float));
            memset(vp, 0, (size_t)k_min * ldv_w * sizeof(float));
            for (uint32_t i = 0u; i < k_min; i++) {
                up[(size_t)i * ldu_w + i] = 1.0f;
                vp[(size_t)i * ldv_w + i] = 1.0f;
            }
            st = eig_copy_mat_out(eng, u_id, ldu_w, u_buf, ldu, m, k_min,
                                  gpu_ns_out);
            if (st == BM_OK) {
                st = eig_copy_mat_out(eng, v_id, ldv_w, vt_buf, ldvt, k_min, n,
                                      gpu_ns_out);
            }
        }
        return st;
    }

    int exp_a = 0;
    float scale = 1.0f;
    if (anrm < 1e-4f || anrm > 1e4f) {
        exp_a = ilogbf(anrm);
        scale = ldexpf(1.0f, -exp_a);
    }

    if (m >= n) {
        const uint32_t ldw = eig_pad_ld_f32(n);
        st = ensure_buf(eng->device, &eng->work_s_buf, &eng->work_s_cap,
                        (size_t)m * ldw * sizeof(float),
                        MTLResourceStorageModeShared);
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
        encode_eig_copy_mat(eng, enc, m, n, a_buf, 0u, lda, eng->work_s_buf, 0u,
                            ldw, scale);
        [enc endEncoding];
        const uint64_t sig = eig_commit_event(eng, cb);
        st = eig_wait_event(eng, cb, sig, gpu_ns_out);
        if (st != BM_OK) {
            return st;
        }
        return sgesvd_tall_gpu_or_hetero(eng, is_hetero, job, m, n,
                                         eng->work_s_buf, ldw, s_buf, u_buf,
                                         ldu, vt_buf, ldvt, exp_a, gpu_ns_out);
    }

    // Wide matrix (m < n): transpose A -> A^T (n x m), run tall SVD, transpose U & VT.
    const uint32_t ldw = eig_pad_ld_f32(m);
    st = ensure_buf(eng->device, &eng->work_s_buf, &eng->work_s_cap,
                    (size_t)n * ldw * sizeof(float),
                    MTLResourceStorageModeShared);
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
        encode_eig_transpose(eng, enc, m, n, a_buf, 0u, lda, eng->work_s_buf,
                             0u, ldw, scale);
        [enc endEncoding];
        const uint64_t sig = eig_commit_event(eng, cb);
        st = eig_wait_event(eng, cb, sig, gpu_ns_out);
        if (st != BM_OK) {
            return st;
        }
    }
    if (job == BM_EIGEN_VALUES_ONLY) {
        return sgesvd_tall_gpu_or_hetero(eng, is_hetero, job, n, m,
                                         eng->work_s_buf, ldw, s_buf, nil, 0u,
                                         nil, 0u, exp_a, gpu_ns_out);
    }

    const uint32_t ldu_t = eig_pad_ld_f32(m);
    const uint32_t ldv_t = eig_pad_ld_f32(m);
    id<MTLBuffer> ut_buf =
        [eng->device newBufferWithLength:(size_t)n * ldu_t * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> vtt_buf =
        [eng->device newBufferWithLength:(size_t)m * ldv_t * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    if (ut_buf == nil || vtt_buf == nil) {
        return BM_ERR_MEMORY;
    }
    st = sgesvd_tall_gpu_or_hetero(eng, is_hetero, job, n, m, eng->work_s_buf,
                                   ldw, s_buf, ut_buf, ldu_t, vtt_buf, ldv_t,
                                   exp_a, gpu_ns_out);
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
    encode_eig_transpose(eng, enc, m, m, vtt_buf, 0u, ldv_t, u_buf, 0u, ldu,
                         1.0f);
    encode_eig_transpose(eng, enc, n, m, ut_buf, 0u, ldu_t, vt_buf, 0u, ldvt,
                         1.0f);
    [enc endEncoding];
    const uint64_t sig = eig_commit_event(eng, cb);
    return eig_wait_event(eng, cb, sig, gpu_ns_out);
}

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine FP32 Deterministic HMT Randomized SVD (RSVD)
// ---------------------------------------------------------------------------

static inline uint64_t eig_gpu_splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Parallel bit-identical Gaussian Omega fill into row-major n x ld_e with
// zero-padded columns [ell .. ld_e) for 100% fast double-buffered GPU GEMMs!
static void eig_rsvd_fill_omega_pad(float *omega, uint32_t n, uint32_t ell,
                                    uint32_t ld_e, uint64_t seed, float scale)
{
    const double two_pi = 6.283185307179586476925286766559;
    const size_t total = (size_t)n * ell;
    const size_t n_pairs = (total + 1u) / 2u;
    const size_t chunks = (n_pairs >= 16384u) ? 8u : 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(chunks, dq, ^(size_t cid) {
      const size_t p0 = (n_pairs * cid) / chunks;
      const size_t p1 = (n_pairs * (cid + 1u)) / chunks;
      for (size_t p = p0; p < p1; p++) {
          const size_t i = p * 2u;
          const uint64_t r0 =
              eig_gpu_splitmix64(seed + (uint64_t)i * 2u + 1u);
          const uint64_t r1 =
              eig_gpu_splitmix64(seed + (uint64_t)i * 2u + 2u);
          const double u1 =
              ((double)(r0 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
          const double u2 = ((double)(r1 >> 11)) * (1.0 / 9007199254740992.0);
          const double rad = sqrt(-2.0 * log(u1));
          const double ang = two_pi * u2;
          const size_t row0 = i / ell;
          const size_t col0 = i % ell;
          omega[row0 * ld_e + col0] = (float)(rad * cos(ang)) * scale;
          if (i + 1u < total) {
              const size_t row1 = (i + 1u) / ell;
              const size_t col1 = (i + 1u) % ell;
              omega[row1 * ld_e + col1] = (float)(rad * sin(ang)) * scale;
          }
      }
    });
    if (ld_e > ell) {
        const size_t pad_bytes = (size_t)(ld_e - ell) * sizeof(float);
        for (uint32_t r = 0u; r < n; r++) {
            memset(omega + (size_t)r * ld_e + ell, 0, pad_bytes);
        }
    }
}

// 100%-exact 2-stage parallel Householder thin-QR (TSQR):
// Computes Y (m x ell, stride ld_e) = Q_out (m x ell, stride ld_e) * R_out
// with zero-padded columns [ell .. ld_e) in Q_out. Works identically on
// full-rank, rank-deficient, zero, and ill-conditioned matrices!
static bm_status eig_rsvd_thin_ortho_f32(uint32_t m, uint32_t ell, float *y,
                                         uint32_t ld_e, float *q_out,
                                         float *r_out)
{
    if (m < 1024u || m < 8u * ell) {
        float *tau = (float *)malloc((size_t)ell * sizeof(float));
        if (tau == NULL) {
            return BM_ERR_MEMORY;
        }
        bm_status st = bm_cpu_qr_sgeqrf(m, ell, y, ld_e, tau, 0u);
        if (st == BM_OK && r_out != NULL) {
            memset(r_out, 0, (size_t)ell * ell * sizeof(float));
            for (uint32_t r = 0u; r < ell; r++) {
                memcpy(r_out + (size_t)r * ell + r, y + (size_t)r * ld_e + r,
                       (size_t)(ell - r) * sizeof(float));
            }
        }
        if (st == BM_OK) {
            memset(q_out, 0, (size_t)m * ld_e * sizeof(float));
            for (uint32_t i = 0u; i < ell; i++) {
                q_out[(size_t)i * ld_e + i] = 1.0f;
            }
            st = bm_cpu_qr_sormqr(BM_QR_NO_TRANS, m, ell, ell, y, ld_e, tau,
                                  q_out, ld_e, 0u);
        }
        free(tau);
        return st;
    }

    const uint32_t P = 8u;
    float *r_stack = (float *)calloc((size_t)P * ell * ell, sizeof(float));
    float *q_top = (float *)calloc((size_t)P * ell * ell, sizeof(float));
    float *q_tmp = (float *)malloc((size_t)m * ell * sizeof(float));
    float *tau_all = (float *)malloc((size_t)(P + 1u) * ell * sizeof(float));
    if (r_stack == NULL || q_top == NULL || q_tmp == NULL || tau_all == NULL) {
        free(r_stack);
        free(q_top);
        free(q_tmp);
        free(tau_all);
        return BM_ERR_MEMORY;
    }

    __block _Atomic int err_flag = 0;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // Stage 1: 8-core parallel local QR on row chunks of Y -> Q_p + R_p
    dispatch_apply(P, dq, ^(size_t p) {
      const uint32_t r0 = (uint32_t)(((uint64_t)m * p) / P);
      const uint32_t r1 = (uint32_t)(((uint64_t)m * (p + 1u)) / P);
      const uint32_t mp = r1 - r0;
      float *yp = y + (size_t)r0 * ld_e;
      float *tp = tau_all + p * ell;
      bm_status st = bm_cpu_qr_sgeqrf(mp, ell, yp, ld_e, tp, 1u);
      if (st != BM_OK) {
          atomic_store_explicit(&err_flag, (int)st, memory_order_relaxed);
          return;
      }
      float *rp = r_stack + p * (size_t)ell * ell;
      for (uint32_t r = 0u; r < ell; r++) {
          memcpy(rp + (size_t)r * ell + r, yp + (size_t)r * ld_e + r,
                 (size_t)(ell - r) * sizeof(float));
      }
      float *qp = q_tmp + (size_t)r0 * ell;
      memset(qp, 0, (size_t)mp * ell * sizeof(float));
      for (uint32_t i = 0u; i < ell; i++) {
          qp[(size_t)i * ell + i] = 1.0f;
      }
      st = bm_cpu_qr_sormqr(BM_QR_NO_TRANS, mp, ell, ell, yp, ld_e, tp, qp, ell,
                            1u);
      if (st != BM_OK) {
          atomic_store_explicit(&err_flag, (int)st, memory_order_relaxed);
      }
    });

    bm_status st =
        (bm_status)atomic_load_explicit(&err_flag, memory_order_relaxed);
    // Stage 2: QR on stacked (P * ell) x ell upper-triangular blocks
    if (st == BM_OK) {
        float *tau_top = tau_all + (size_t)P * ell;
        st = bm_cpu_qr_sgeqrf(P * ell, ell, r_stack, ell, tau_top, 0u);
        if (st == BM_OK && r_out != NULL) {
            memset(r_out, 0, (size_t)ell * ell * sizeof(float));
            for (uint32_t r = 0u; r < ell; r++) {
                memcpy(r_out + (size_t)r * ell + r,
                       r_stack + (size_t)r * ell + r,
                       (size_t)(ell - r) * sizeof(float));
            }
        }
        if (st == BM_OK) {
            for (uint32_t i = 0u; i < ell; i++) {
                q_top[(size_t)i * ell + i] = 1.0f;
            }
            st = bm_cpu_qr_sormqr(BM_QR_NO_TRANS, P * ell, ell, ell, r_stack,
                                  ell, tau_top, q_top, ell, 0u);
        }
    }

    // Stage 3: 8-core parallel Q_out_p = Q_p * Q_top_p (and zero-pad tail cols)
    if (st == BM_OK) {
        dispatch_apply(P, dq, ^(size_t p) {
          const uint32_t r0 = (uint32_t)(((uint64_t)m * p) / P);
          const uint32_t r1 = (uint32_t)(((uint64_t)m * (p + 1u)) / P);
          const uint32_t mp = r1 - r0;
          const float *qp = q_tmp + (size_t)r0 * ell;
          const float *qtp = q_top + p * (size_t)ell * ell;
          float *dst = q_out + (size_t)r0 * ld_e;
          bm_status pst = bm_cpu_eigen_gemm_f32(0, 0, mp, ell, ell, qp, ell,
                                                qtp, ell, dst, ld_e, 0, 1u);
          if (pst != BM_OK) {
              atomic_store_explicit(&err_flag, (int)pst, memory_order_relaxed);
              return;
          }
          if (ld_e > ell) {
              const size_t pad_bytes = (size_t)(ld_e - ell) * sizeof(float);
              for (uint32_t r = 0u; r < mp; r++) {
                  memset(dst + (size_t)r * ld_e + ell, 0, pad_bytes);
              }
          }
        });
        st = (bm_status)atomic_load_explicit(&err_flag, memory_order_relaxed);
    }

    free(r_stack);
    free(q_top);
    free(q_tmp);
    free(tau_all);
    return st;
}

static void eig_rsvd_scale_buf(float *p, size_t n, float s)
{
    for (size_t i = 0u; i < n; i++) {
        p[i] *= s;
    }
}

static bm_status srsvd_gpu_or_hetero(bm_gpu_eigen *eng, int is_hetero,
                                     uint32_t m, uint32_t n, uint32_t rank,
                                     uint32_t oversample, uint32_t power_iters,
                                     uint64_t seed, id<MTLBuffer> a_buf,
                                     uint32_t lda, id<MTLBuffer> u_buf,
                                     uint32_t ldu, id<MTLBuffer> s_buf,
                                     id<MTLBuffer> vt_buf, uint32_t ldvt,
                                     double *gpu_ns_out)
{
    const uint32_t k_min = m < n ? m : n;
    const uint64_t ell64 = (uint64_t)rank + (uint64_t)oversample;
    const uint32_t ell =
        ell64 < (uint64_t)k_min ? (uint32_t)ell64 : k_min;

    float anrm = 0.0f;
    bm_status st =
        eig_gpu_scan_rect(eng, a_buf, m, n, lda, &anrm, gpu_ns_out);
    if (st != BM_OK) {
        return st;
    }

    if (anrm == 0.0f) {
        float *s_zero = (float *)calloc(rank, sizeof(float));
        if (s_zero == NULL) {
            return BM_ERR_MEMORY;
        }
        st = eig_blit_vec_out(eng, s_zero, rank, s_buf, gpu_ns_out);
        free(s_zero);
        if (st == BM_OK) {
            const uint32_t ldu_w = eig_pad_ld_f32(rank);
            const uint32_t ldv_w = eig_pad_ld_f32(n);
            id<MTLBuffer> u_id = [eng->device
                newBufferWithLength:(size_t)m * ldu_w * sizeof(float)
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> v_id = [eng->device
                newBufferWithLength:(size_t)rank * ldv_w * sizeof(float)
                            options:MTLResourceStorageModeShared];
            if (u_id == nil || v_id == nil) {
                return BM_ERR_MEMORY;
            }
            float *up = (float *)u_id.contents;
            float *vp = (float *)v_id.contents;
            memset(up, 0, (size_t)m * ldu_w * sizeof(float));
            memset(vp, 0, (size_t)rank * ldv_w * sizeof(float));
            for (uint32_t i = 0u; i < rank; i++) {
                up[(size_t)i * ldu_w + i] = 1.0f;
                vp[(size_t)i * ldv_w + i] = 1.0f;
            }
            st = eig_copy_mat_out(eng, u_id, ldu_w, u_buf, ldu, m, rank,
                                  gpu_ns_out);
            if (st == BM_OK) {
                st = eig_copy_mat_out(eng, v_id, ldv_w, vt_buf, ldvt, rank, n,
                                      gpu_ns_out);
            }
        }
        return st;
    }

    int exp_a = 0;
    float scale = 1.0f;
    if (anrm < 1e-4f || anrm > 1e4f) {
        exp_a = ilogbf(anrm);
        scale = ldexpf(1.0f, -exp_a);
    }

    // Pad sketch width to multiple of 64 so 100% of GPU tiles take the fast
    // double-buffered vectorized path (zero ragged tail penalty!).
    const uint32_t ld_e = (ell + 63u) & ~63u;
    const size_t n_lde = (size_t)n * ld_e;
    const size_t m_lde = (size_t)m * ld_e;
    st = ensure_buf(eng->device, &eng->rsvd_omega_buf, &eng->rsvd_omega_cap,
                    n_lde * sizeof(float), MTLResourceStorageModeShared);
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->rsvd_y_buf, &eng->rsvd_y_cap,
                        m_lde * sizeof(float), MTLResourceStorageModeShared);
    }
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->rsvd_q_buf, &eng->rsvd_q_cap,
                        m_lde * sizeof(float), MTLResourceStorageModeShared);
    }
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->rsvd_z_buf, &eng->rsvd_z_cap,
                        n_lde * sizeof(float), MTLResourceStorageModeShared);
    }
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->rsvd_zo_buf, &eng->rsvd_zo_cap,
                        n_lde * sizeof(float), MTLResourceStorageModeShared);
    }
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->rsvd_usm_buf, &eng->rsvd_usm_cap,
                        (size_t)ell * rank * sizeof(float),
                        MTLResourceStorageModeShared);
    }
    if (st == BM_OK) {
        st = ensure_buf(eng->device, &eng->rsvd_vt_buf, &eng->rsvd_vt_cap,
                        (size_t)rank * n * sizeof(float),
                        MTLResourceStorageModeShared);
    }
    if (st != BM_OK) {
        return st;
    }

    float *r_small = (float *)malloc((size_t)ell * ell * sizeof(float));
    float *u_r = (float *)malloc((size_t)ell * ell * sizeof(float));
    float *ur_t = (float *)malloc((size_t)rank * ell * sizeof(float));
    float *bt_vt = (float *)malloc((size_t)ell * ell * sizeof(float));
    float *bt_s = (float *)malloc((size_t)ell * sizeof(float));
    if (r_small == NULL || u_r == NULL || ur_t == NULL || bt_vt == NULL ||
        bt_s == NULL) {
        free(r_small);
        free(u_r);
        free(ur_t);
        free(bt_vt);
        free(bt_s);
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> omega_buf = eng->rsvd_omega_buf;
    id<MTLBuffer> y_buf = eng->rsvd_y_buf;
    id<MTLBuffer> q_buf = eng->rsvd_q_buf;
    id<MTLBuffer> z_buf = eng->rsvd_z_buf;
    id<MTLBuffer> zorth_buf = eng->rsvd_zo_buf;
    id<MTLBuffer> usm_buf = eng->rsvd_usm_buf;
    id<MTLBuffer> vttmp_buf = eng->rsvd_vt_buf;

    float *omega_p = (float *)omega_buf.contents;
    float *y_p = (float *)y_buf.contents;
    float *q_p = (float *)q_buf.contents;
    float *z_p = (float *)z_buf.contents;
    float *zo_p = (float *)zorth_buf.contents;

    // 1. Parallel deterministic Omega & initial sketch Y = A * Omega
    eig_rsvd_fill_omega_pad(omega_p, n, ell, ld_e, seed, scale);

    const float rsvd_frac_nn = 0.56f;
    const float rsvd_frac_tn = 0.65f;
    st = run_gpu_or_hetero_gemm_f32(eng, is_hetero, rsvd_frac_nn, 0, 0, m, ld_e,
                                    n, a_buf, 0u, lda, omega_buf, 0u, ld_e,
                                    y_buf, 0u, ld_e, 0u, gpu_ns_out);
    if (st == BM_OK) {
        st = eig_rsvd_thin_ortho_f32(m, ell, y_p, ld_e, q_p, NULL);
    }

    // 2. Stabilized subspace power iterations
    for (uint32_t it = 0u; it < power_iters && st == BM_OK; it++) {
        if (exp_a != 0) {
            eig_rsvd_scale_buf(q_p, m_lde, scale);
        }
        st = run_gpu_or_hetero_gemm_f32(eng, is_hetero, rsvd_frac_tn, 1, 0, n,
                                        ld_e, m, a_buf, 0u, lda, q_buf, 0u,
                                        ld_e, z_buf, 0u, ld_e, 0u, gpu_ns_out);
        if (st == BM_OK) {
            st = eig_rsvd_thin_ortho_f32(n, ell, z_p, ld_e, zo_p, NULL);
        }
        if (st == BM_OK) {
            if (exp_a != 0) {
                eig_rsvd_scale_buf(zo_p, n_lde, scale);
            }
            st = run_gpu_or_hetero_gemm_f32(eng, is_hetero, rsvd_frac_nn, 0, 0,
                                            m, ld_e, n, a_buf, 0u, lda,
                                            zorth_buf, 0u, ld_e, y_buf, 0u,
                                            ld_e, 0u, gpu_ns_out);
        }
        if (st == BM_OK) {
            st = eig_rsvd_thin_ortho_f32(m, ell, y_p, ld_e, q_p, NULL);
        }
    }

    // 3. Projection B^T (n x ell) = A^T * Q (preserving unscaled Q if exp_a != 0)
    if (st == BM_OK) {
        id<MTLBuffer> q_mul = q_buf;
        if (exp_a != 0) {
            memcpy(y_p, q_p, m_lde * sizeof(float));
            eig_rsvd_scale_buf(y_p, m_lde, scale);
            q_mul = y_buf;
        }
        st = run_gpu_or_hetero_gemm_f32(eng, is_hetero, rsvd_frac_tn, 1, 0, n,
                                        ld_e, m, a_buf, 0u, lda, q_mul, 0u,
                                        ld_e, z_buf, 0u, ld_e, 0u, gpu_ns_out);
    }

    // 4. Exact small SVD of B^T (n x ell) via 8-core TSQR (B^T = Q_B * R_B)
    //    followed by tiny ell x ell exact SVD (R_B = U_R * diag(s) * VT_R)!
    if (st == BM_OK) {
        st = eig_rsvd_thin_ortho_f32(n, ell, z_p, ld_e, zo_p, r_small);
    }
    if (st == BM_OK) {
        st = bm_cpu_eigen_sgesvd(BM_EIGEN_VECTORS, ell, ell, r_small, ell, bt_s,
                                 u_r, ell, bt_vt, ell, 0u);
    }

    // 5. Truncate to rank, emit s, form U = Q * U_small and VT = U_R^T * Q_B^T!
    if (st == BM_OK) {
        for (uint32_t i = 0u; i < rank; i++) {
            bt_s[i] = exp_a != 0 ? ldexpf(bt_s[i], exp_a) : bt_s[i];
        }
        st = eig_blit_vec_out(eng, bt_s, rank, s_buf, gpu_ns_out);
    }
    if (st == BM_OK) {
        float *usm = (float *)usm_buf.contents;
        for (uint32_t j = 0u; j < ell; j++) {
            for (uint32_t r = 0u; r < rank; r++) {
                usm[(size_t)j * rank + r] = bt_vt[(size_t)r * ell + j];
            }
        }
        st = run_gpu_or_hetero_gemm_f32(eng, is_hetero, 0.70f, 0, 0, m, rank,
                                        ell, q_buf, 0u, ld_e, usm_buf, 0u, rank,
                                        u_buf, 0u, ldu, 0u, gpu_ns_out);
    }
    if (st == BM_OK) {
        for (uint32_t r = 0u; r < rank; r++) {
            for (uint32_t j = 0u; j < ell; j++) {
                ur_t[(size_t)r * ell + j] = u_r[(size_t)j * ell + r];
            }
        }
        if (!is_buf_private(vt_buf)) {
            st = bm_cpu_eigen_gemm_f32(0, 1, rank, n, ell, ur_t, ell, zo_p,
                                       ld_e, (float *)vt_buf.contents, ldvt, 0,
                                       0u);
        } else {
            float *vtp = (float *)vttmp_buf.contents;
            st = bm_cpu_eigen_gemm_f32(0, 1, rank, n, ell, ur_t, ell, zo_p,
                                       ld_e, vtp, n, 0, 0u);
            if (st == BM_OK) {
                st = eig_copy_mat_out(eng, vttmp_buf, n, vt_buf, ldvt, rank, n,
                                      gpu_ns_out);
            }
        }
    }

    free(r_small);
    free(u_r);
    free(ur_t);
    free(bt_vt);
    free(bt_s);
    return st;
}

// ---------------------------------------------------------------------------
// Public C11 API: bm_gpu_eigen_*
// ---------------------------------------------------------------------------

bm_status bm_gpu_eigen_supports(bm_eigen_dtype dtype, bm_eigen_mode mode)
{
    if (dtype != BM_EIGEN_F32 && dtype != BM_EIGEN_F64) {
        return BM_ERR_ARG;
    }
    if (mode != BM_EIGEN_AUTO && mode != BM_EIGEN_GPU && mode != BM_EIGEN_CPU &&
        mode != BM_EIGEN_HETERO) {
        return BM_ERR_ARG;
    }
    if (dtype == BM_EIGEN_F64 &&
        (mode == BM_EIGEN_GPU || mode == BM_EIGEN_HETERO)) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static void eig_clear_psos(bm_gpu_eigen *eng)
{
    eng->gemm64_nn = nil;
    eng->gemm64_tn = nil;
    eng->gemm64_nt = nil;
    eng->gemm32x64_nn = nil;
    eng->gemm64x32_tn = nil;
    eng->reduce_pso = nil;
    eng->syr2k_pso = nil;
    eng->mirror_pso = nil;
    eng->transpose_pso = nil;
    eng->copy_mat_pso = nil;
    eng->scan_sym_pso = nil;
    eng->copy_sym_pso = nil;
    eng->scan_rect_pso = nil;
    eng->bulge_wave_pso = nil;
}

bm_status bm_gpu_eigen_create(void *device, void *queue, bm_eigen_mode mode,
                              bm_gpu_eigen **out, char *message,
                              size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "bm_gpu_eigen_create: out is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (mode != BM_EIGEN_AUTO && mode != BM_EIGEN_GPU && mode != BM_EIGEN_CPU &&
        mode != BM_EIGEN_HETERO) {
        set_msg(message, message_size, "bm_gpu_eigen_create: invalid mode");
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "bm_gpu_eigen_create: queue belongs to a different device");
            return BM_ERR_ARG;
        }
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size,
                        "bm_gpu_eigen_create: no Metal device");
                return BM_ERR_METAL;
            }
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size,
                        "bm_gpu_eigen_create: failed to create command queue");
                return BM_ERR_METAL;
            }
        }

        bm_gpu_eigen *eng = (bm_gpu_eigen *)calloc(1u, sizeof(bm_gpu_eigen));
        if (eng == NULL) {
            set_msg(message, message_size,
                    "bm_gpu_eigen_create: out of memory");
            return BM_ERR_MEMORY;
        }
        eng->device = dev;
        eng->queue = q;
        eng->mode = mode;
        eng->forced_split = 0.0f;

        eng->event = [dev newSharedEvent];
        eng->scan_buf = [dev newBufferWithLength:16u
                                         options:MTLResourceStorageModeShared];
        if (eng->event == nil || eng->scan_buf == nil) {
            eng->device = nil;
            eng->queue = nil;
            eng->event = nil;
            eng->scan_buf = nil;
            free(eng);
            set_msg(message, message_size,
                    "bm_gpu_eigen_create: failed to create Metal resources");
            return BM_ERR_METAL;
        }

        bm_status st = acquire_eigen_pso(dev, eng, message, message_size);
        if (st != BM_OK) {
            eig_clear_psos(eng);
            eng->device = nil;
            eng->queue = nil;
            eng->event = nil;
            eng->scan_buf = nil;
            free(eng);
            return st;
        }

        if (pthread_mutex_init(&eng->lock, NULL) != 0) {
            eig_clear_psos(eng);
            eng->device = nil;
            eng->queue = nil;
            eng->event = nil;
            eng->scan_buf = nil;
            free(eng);
            set_msg(message, message_size,
                    "bm_gpu_eigen_create: pthread_mutex_init failed");
            return BM_ERR_MEMORY;
        }

        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_eigen_free(bm_gpu_eigen *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_lock(&eng->lock);
        if (eng->qr_gpu != NULL) {
            bm_gpu_qr_free(eng->qr_gpu);
            eng->qr_gpu = NULL;
        }
        if (eng->qr_het != NULL) {
            bm_gpu_qr_free(eng->qr_het);
            eng->qr_het = NULL;
        }
        eng->scan_buf = nil;
        eng->split_buf = nil;
        eng->w1_buf = nil;
        eng->w2_buf = nil;
        eng->cb_a_buf = nil;
        eng->cb_b_buf = nil;
        eng->cb_c_buf = nil;
        eng->work_s_buf = nil;
        eng->work_z_buf = nil;
        eng->work_v_buf = nil;
        eng->work_t_buf = nil;
        eng->wave_meta_buf = nil;
        eng->rsvd_omega_buf = nil;
        eng->rsvd_y_buf = nil;
        eng->rsvd_q_buf = nil;
        eng->rsvd_z_buf = nil;
        eng->rsvd_zo_buf = nil;
        eng->rsvd_usm_buf = nil;
        eng->rsvd_vt_buf = nil;
        eig_clear_psos(eng);
        eng->event = nil;
        eng->queue = nil;
        eng->device = nil;
        pthread_mutex_unlock(&eng->lock);
        pthread_mutex_destroy(&eng->lock);
        free(eng);
    }
}

bm_status bm_gpu_eigen_set_split(bm_gpu_eigen *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->forced_split = gpu_frac <= 0.0f ? 0.0f : gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

bm_status bm_gpu_eigen_ssyevd(bm_gpu_eigen *eng, bm_eigen_job job,
                              bm_eigen_uplo uplo, uint32_t n, void *a_buf,
                              uint32_t lda, void *w_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || n == 0u || lda < n || a_buf == NULL || w_buf == NULL ||
        (job != BM_EIGEN_VALUES_ONLY && job != BM_EIGEN_VECTORS) ||
        (uplo != BM_EIGEN_LOWER && uplo != BM_EIGEN_UPPER)) {
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLBuffer> a = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)w_buf;
        if (!check_mat_buf(a, n, n, lda) || !check_vec_buf(w, n)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_buf_private(a) || is_buf_private(w);
        if (any_priv &&
            (eng->mode == BM_EIGEN_CPU || eng->mode == BM_EIGEN_HETERO)) {
            return BM_ERR_ARG;
        }

        if (eng->mode == BM_EIGEN_CPU ||
            (eng->mode == BM_EIGEN_AUTO && !any_priv && n <= 256u)) {
            return bm_cpu_eigen_ssyevd(job, uplo, n, (float *)a.contents, lda,
                                       (float *)w.contents, 0u);
        }

        const int is_hetero =
            (eng->mode == BM_EIGEN_HETERO) ||
            (eng->mode == BM_EIGEN_AUTO && !any_priv);

        pthread_mutex_lock(&eng->lock);
        bm_status st = ssyevd_gpu_or_hetero(eng, is_hetero, job, uplo, n, a,
                                            lda, w, gpu_ns_out);
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_eigen_sgesvd(bm_gpu_eigen *eng, bm_eigen_job job, uint32_t m,
                              uint32_t n, void *a_buf, uint32_t lda,
                              void *s_buf, void *u_buf, uint32_t ldu,
                              void *vt_buf, uint32_t ldvt, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || m == 0u || n == 0u || lda < n || a_buf == NULL ||
        s_buf == NULL ||
        (job != BM_EIGEN_VALUES_ONLY && job != BM_EIGEN_VECTORS)) {
        return BM_ERR_ARG;
    }
    const uint32_t k_min = m < n ? m : n;
    if (job == BM_EIGEN_VECTORS &&
        (u_buf == NULL || vt_buf == NULL || ldu < k_min || ldvt < n)) {
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLBuffer> a = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> s = (__bridge id<MTLBuffer>)s_buf;
        id<MTLBuffer> u = (__bridge id<MTLBuffer>)u_buf;
        id<MTLBuffer> vt = (__bridge id<MTLBuffer>)vt_buf;
        if (!check_mat_buf(a, m, n, lda) || !check_vec_buf(s, k_min)) {
            return BM_ERR_ARG;
        }
        if (job == BM_EIGEN_VECTORS &&
            (!check_mat_buf(u, m, k_min, ldu) ||
             !check_mat_buf(vt, k_min, n, ldvt))) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_buf_private(a) || is_buf_private(s) ||
            (job == BM_EIGEN_VECTORS &&
             (is_buf_private(u) || is_buf_private(vt)));
        if (any_priv &&
            (eng->mode == BM_EIGEN_CPU || eng->mode == BM_EIGEN_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint32_t max_mn = m > n ? m : n;
        if (eng->mode == BM_EIGEN_CPU ||
            (eng->mode == BM_EIGEN_AUTO && !any_priv && max_mn <= 256u)) {
            return bm_cpu_eigen_sgesvd(
                job, m, n, (float *)a.contents, lda, (float *)s.contents,
                job == BM_EIGEN_VECTORS ? (float *)u.contents : NULL, ldu,
                job == BM_EIGEN_VECTORS ? (float *)vt.contents : NULL, ldvt,
                0u);
        }

        const int is_hetero =
            (eng->mode == BM_EIGEN_HETERO) ||
            (eng->mode == BM_EIGEN_AUTO && !any_priv);

        pthread_mutex_lock(&eng->lock);
        bm_status st = sgesvd_gpu_or_hetero(eng, is_hetero, job, m, n, a, lda,
                                            s, u, ldu, vt, ldvt, gpu_ns_out);
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_eigen_srsvd(bm_gpu_eigen *eng, uint32_t m, uint32_t n,
                             uint32_t rank, uint32_t oversample,
                             uint32_t power_iters, uint64_t seed, void *a_buf,
                             uint32_t lda, void *u_buf, uint32_t ldu,
                             void *s_buf, void *vt_buf, uint32_t ldvt,
                             double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || m == 0u || n == 0u || rank == 0u || lda < n ||
        ldu < rank || ldvt < n || a_buf == NULL || u_buf == NULL ||
        s_buf == NULL || vt_buf == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t k_min = m < n ? m : n;
    if (rank > k_min) {
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLBuffer> a = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> u = (__bridge id<MTLBuffer>)u_buf;
        id<MTLBuffer> s = (__bridge id<MTLBuffer>)s_buf;
        id<MTLBuffer> vt = (__bridge id<MTLBuffer>)vt_buf;
        if (!check_mat_buf(a, m, n, lda) || !check_mat_buf(u, m, rank, ldu) ||
            !check_vec_buf(s, rank) || !check_mat_buf(vt, rank, n, ldvt)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_buf_private(a) || is_buf_private(u) ||
                             is_buf_private(s) || is_buf_private(vt);
        if (any_priv &&
            (eng->mode == BM_EIGEN_CPU || eng->mode == BM_EIGEN_HETERO)) {
            return BM_ERR_ARG;
        }

        if (eng->mode == BM_EIGEN_CPU ||
            (eng->mode == BM_EIGEN_AUTO && !any_priv &&
             (uint64_t)m * (uint64_t)n < 262144ull)) {
            return bm_cpu_eigen_srsvd(
                m, n, rank, oversample, power_iters, seed,
                (const float *)a.contents, lda, (float *)u.contents, ldu,
                (float *)s.contents, (float *)vt.contents, ldvt, 0u);
        }

        const int is_hetero =
            (eng->mode == BM_EIGEN_HETERO) ||
            (eng->mode == BM_EIGEN_AUTO && !any_priv);

        pthread_mutex_lock(&eng->lock);
        bm_status st = srsvd_gpu_or_hetero(eng, is_hetero, m, n, rank,
                                           oversample, power_iters, seed, a,
                                           lda, u, ldu, s, vt, ldvt,
                                           gpu_ns_out);
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}
