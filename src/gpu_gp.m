// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <baremetal/gp.h>
#include <baremetal/lapack.h>
#include <baremetal/sme.h>
#include <baremetal/timing.h>

// Hidden CPU range-sliced helpers from src/cpu_gp.c for unified-memory HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_kernel_range_f32(const bm_gp_kernel_desc *desc, const float *x,
                           const float *y, const float *lengthscales,
                           uint32_t r_start, uint32_t r_end, float *k_out,
                           uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_kernel_mvm_range_f32(const bm_gp_mvm_desc *desc, const float *x,
                               const float *lengthscales, const float *v,
                               uint32_t r_start, uint32_t r_end, float *y_out,
                               uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_predict_range_f32(const bm_gp_predict_desc *desc,
                            const float *x_train, const float *l_factor,
                            const float *alpha, const float *x_test,
                            const float *lengthscales, uint32_t t_start,
                            uint32_t t_end, float *mean_out, float *var_out,
                            float *cov_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_vfe_congruence_f64(const float *lm, const double *s_mat,
                             const double *g_vec, uint32_t m, double sn2,
                             float *la_out, float *c_out, double *tr_q_out,
                             uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_sgpr_accum_range_f32(const bm_gp_sgpr_desc *desc, const float *x,
                               const float *y, const float *z,
                               const float *lengthscales, const float *lm_inv_t,
                               uint32_t r_start, uint32_t r_end,
                               double *a_acc_out, double *c_acc_out,
                               double *yd_out, double *logdet_d_out,
                               double *tr_q_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_sgpr_predict_range_f32(const bm_gp_sgpr_predict_desc *desc,
                                 const float *z, const float *lm_factor,
                                 const float *la_factor, const float *alpha_m,
                                 const float *x_test, const float *lengthscales,
                                 uint32_t t_start, uint32_t t_end,
                                 float *mean_out, float *var_out,
                                 uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gp_acq_range_f32(const bm_gp_acq_desc *desc, const float *mean,
                        const float *cov_or_var, uint32_t c_start,
                        uint32_t c_end, float *acq_out, float *best_val_out,
                        uint32_t *best_idx_out, uint32_t threads);

#define GP_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GP_HETERO_CAL_CALLS 6u
#define GP_HETERO_RATE_WEIGHT 0.25
#define GP_HETERO_SNAP_RATIO 1.35
#define GP_HETERO_OH_CAP_NS 250000ull
#define GP_HETERO_MIN_FRAC 0.15
#define GP_HETERO_MAX_FRAC 0.96
#define GP_HETERO_HYSTERESIS 0.015
#define GP_RED_TG 256u
#define GP_MAX_RED_GROUPS 1024u
#define GP_PANEL_NB 64u
#define GP_SGM_MAX_NORM2 512.0f
#define GP_DEFAULT_CG_ITERS 64u
#define GP_DEFAULT_CG_TOL 1e-4f
#define GP_DEFAULT_ACQ_MC 64u
#define GP_LOG_2PI_D 1.8378770664093454836

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_gp_mode m)
{
    return m >= BM_GP_AUTO && m <= BM_GP_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range4(id<MTLBuffer> buf, size_t off, size_t bytes)
{
    if (buf == nil || (off & 3u) != 0u) {
        return 0;
    }
    if (off > buf.length || bytes > buf.length - off) {
        return 0;
    }
    return 1;
}

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

typedef struct mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} mtl_range;

static inline int mtl_ranges_overlap(mtl_range a, mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) {
        return (b.off - a.off) < a.len;
    }
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mtl_range *outs, size_t n_outs,
                              const mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) {
            continue;
        }
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) {
                return 1;
            }
        }
    }
    return 0;
}

static inline bm_status check_pso_tg(id<MTLComputePipelineState> pso,
                                     NSUInteger want)
{
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup < want) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) {
        return 1ull;
    }
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return (s > 0.0) ? (uint64_t)(s * 1e9) : 0ull;
}

static uint64_t mix_key(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    uint64_t h = a * 0x9e3779b97f4a7c15ull;
    h ^= (b + 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2));
    h ^= (c + 0x94d049bb133111ebull + (h << 6) + (h >> 2));
    h ^= (d + 0x517cc1b727220a95ull + (h << 6) + (h >> 2));
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static inline uint32_t red_groups_for(uint32_t n)
{
    uint32_t g = (n + GP_RED_TG * 4u - 1u) / (GP_RED_TG * 4u);
    if (g < 1u) g = 1u;
    if (g > GP_MAX_RED_GROUPS) g = GP_MAX_RED_GROUPS;
    return g;
}

// ---------------------------------------------------------------------------
// Host <-> MSL Exact Parameter & State Structs
// ---------------------------------------------------------------------------

typedef struct gpu_prep_p {
    uint32_t n;
    uint32_t m;
    uint32_t d;
    uint32_t ktype;
    uint32_t has_ls;
    uint32_t has_y;
    uint32_t sgm_grid_x;
    uint32_t sgm_grid_y;
    uint32_t dir_grid_x;
    uint32_t dir_grid_y;
    float iso_ls;
    float pad0;
} gpu_prep_p;

typedef struct gpu_prep_state {
    uint32_t err_flags;  // bit0=nonfinite, bit1=range/spd/breakdown
    uint32_t use_direct; // 0=sgm, 1=direct
    uint32_t spd_fail;   // 1-based failing row on Cholesky failure
    uint32_t pad0;
    // Indirect dispatch triples (16B aligned, starting at byte offset 16):
    uint32_t ind_sgm[4]; // off 16
    uint32_t ind_dir[4]; // off 32
    // Summary reduction accumulators (starting at byte offset 48):
    float s0_hi, s0_lo;
    float s1_hi, s1_lo;
    float s2_hi, s2_lo;
    float s3_hi, s3_lo;
} gpu_prep_state;

typedef struct gpu_kern_p {
    uint32_t r_start;
    uint32_t r_end;
    uint32_t n;
    uint32_t m;
    uint32_t d;
    uint32_t ktype;
    uint32_t flags; // bit0=sym, bit1=upper_only, bit2=want_psi, bit3=mirror_sym
    uint32_t tiles_m;
    uint32_t tiles_n;
    uint32_t k_row_base;
    float sf2;
    float sn2;
    float rq_alpha;
    float inv_2alpha;
} gpu_kern_p;

typedef struct gpu_mvm_p {
    uint32_t r_start;
    uint32_t r_end;
    uint32_t n;
    uint32_t d;
    uint32_t r_cols;
    uint32_t ktype;
    uint32_t pad0;
    uint32_t pad1;
    float sf2;
    float sn2;
    float rq_alpha;
    float inv_2alpha;
} gpu_mvm_p;

typedef struct gpu_gemm_p {
    uint32_t m, n, k;
    uint32_t lda, ldb, ldc;
    uint32_t tiles_m, tiles_n;
    uint32_t row_base, col_base;
    uint32_t ta, tb;
    uint32_t mode; // 0: C=A*B, 1: C-=A*B, 2: lower SYRK C-=A*A^T,
                   // 3: LAUUM C=L^{-T}*L^{-1} (sym), 4: SGPR df A_acc += A^T*A
    uint32_t pad0;
} gpu_gemm_p;

typedef struct gpu_panel_p {
    uint32_t n;
    uint32_t m;
    uint32_t k_off;
    uint32_t jb;
    uint32_t lda;
    uint32_t ldb;
    uint32_t trans; // 0=L*X=B, 1=L^T*X=B
    uint32_t pad0;
} gpu_panel_p;

typedef struct gpu_sgpr_p {
    uint32_t n_total;
    uint32_t r_start;
    uint32_t cur_n;
    uint32_t m;
    uint32_t d;
    uint32_t is_fitc;
    uint32_t ng;
    uint32_t pad0;
    float sf2;
    float sn2;
    float inv_sn;
    float log_sn2;
} gpu_sgpr_p;

typedef struct gpu_cg_p {
    uint32_t n;
    uint32_t d;
    uint32_t r_cols;
    uint32_t ktype;
    uint32_t req_rank;
    uint32_t cur_k;
    uint32_t max_iters;
    uint32_t ng_n;
    uint32_t ng_nr;
    uint32_t vec_tgs;
    uint32_t mvm_sgm_gx;
    uint32_t mvm_sgm_gy;
    uint32_t mvm_dir_gx;
    uint32_t mvm_dir_gy;
    uint32_t piv_tgs;
    uint32_t pad0;
    float sf2;
    float sn2;
    float inv_diag;
    float inv_sn2;
    float inv_sn4;
    float rq_alpha;
    float inv_2alpha;
    float tol2;
} gpu_cg_p;

typedef struct gpu_cg_state {
    uint32_t err_flags;  // bit0=nonfinite, bit1=range/breakdown
    uint32_t use_direct; // 0=sgm, 1=direct
    uint32_t converged;  // 0=running, 1=converged, 2=breakdown
    uint32_t iters_done;
    uint32_t eff_rank;
    uint32_t piv_idx;
    float piv_val;
    float max_rel_res;
    // Dedicated indirect dispatch slots (16B aligned, starting at offset 32):
    uint32_t ind_piv[4];     // off 32 (pivoted Cholesky column kernel)
    uint32_t ind_mvm_sgm[4]; // off 48 (Flash-GP sgm MVM)
    uint32_t ind_mvm_dir[4]; // off 64 (direct pairwise MVM)
    uint32_t ind_vec[4];     // off 80 (vector updates)
    uint32_t ind_red[4];     // off 96 (dot-product reductions)
    uint32_t ind_small[4];   // off 112 (1-TG scalar finalize / Woodbury solve)
    uint32_t ind_pre_u[4];   // off 128 (Woodbury L_r^T R)
    // Per-column state (up to BM_GP_MAX_MVM_RHS = 64):
    uint32_t col_done[BM_GP_MAX_MVM_RHS];
    float b2_hi[BM_GP_MAX_MVM_RHS];
    float b2_lo[BM_GP_MAX_MVM_RHS];
    float r2_hi[BM_GP_MAX_MVM_RHS];
    float r2_lo[BM_GP_MAX_MVM_RHS];
    float rz_hi[BM_GP_MAX_MVM_RHS];
    float rz_lo[BM_GP_MAX_MVM_RHS];
    float alpha[BM_GP_MAX_MVM_RHS];
    float beta[BM_GP_MAX_MVM_RHS];
} gpu_cg_state;

typedef struct gpu_acq_p {
    uint32_t c_start;
    uint32_t c_end;
    uint32_t q;
    uint32_t type;
    uint32_t n_mc;
    uint32_t minimize;
    uint32_t k0;
    uint32_t k1;
    uint32_t n_groups;
    uint32_t has_best_idx;
    float f_best;
    float xi;
    float ucb_kappa;
    float pad0;
} gpu_acq_p;

// ---------------------------------------------------------------------------
// Spill-Free Named-Scalar simdgroup_matrix 64x64 GEMM / SYRK / LAUUM Generator
// ---------------------------------------------------------------------------

static NSString *build_gp_gemm_msl(uint32_t ta, uint32_t tb, NSString *fn_name)
{
    // 64x64 tile, BK=16, 2x2 simdgroups (128 threads), 4x4 named accumulators.
    NSMutableString *decl = [NSMutableString string];
    NSMutableString *mult = [NSMutableString string];
    NSMutableString *store = [NSMutableString string];

    for (uint32_t i = 0u; i < 4u; i++) {
        for (uint32_t j = 0u; j < 4u; j++) {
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
    for (uint32_t i = 0u; i < 4u; i++) {
        [mult appendFormat:
            @"      simdgroup_matrix<float, 8, 8> a%u; "
            @"simdgroup_load(a%u, as + %u * LDA, LDA);\n",
            i, i, 8u * i];
    }
    [mult appendString:@"      simdgroup_matrix<float, 8, 8> b0, b1;\n"];
    for (uint32_t kk = 0u; kk < 16u; kk += 8u) {
        const int has_next = (kk + 8u < 16u);
        [mult appendFormat:@"      simdgroup_load(b0, bs + %u * LDB, LDB);\n",
                           kk];
        for (uint32_t j = 0u; j < 4u; j++) {
            const uint32_t cur = j & 1u, nxt = cur ^ 1u;
            if (j + 1u < 4u) {
                [mult appendFormat:
                    @"      simdgroup_load(b%u, bs + %u * LDB + %u, LDB);\n",
                    nxt, kk, 8u * (j + 1u)];
            }
            for (uint32_t i = 0u; i < 4u; i++) {
                [mult appendFormat:
                    @"      simdgroup_multiply_accumulate(sum%u_%u, a%u, b%u, "
                    @"sum%u_%u);\n",
                    i, j, i, cur, i, j];
                if (has_next && j + 1u == 4u) {
                    [mult appendFormat:
                        @"      simdgroup_load(a%u, as + %u * LDA + %u, LDA);\n",
                        i, 8u * i, kk + 8u];
                }
            }
        }
    }
    [mult appendString:@"    }\n"];

    return [NSString stringWithFormat:
        @"kernel void %@(\n"
        @"  device const float *A [[buffer(0)]],\n"
        @"  device const float *B [[buffer(1)]],\n"
        @"  device float *C [[buffer(2)]],\n"
        @"  device float2 *C_df [[buffer(3)]],\n"
        @"  constant PGemm &p [[buffer(4)]],\n"
        @"  device const PrepState *st [[buffer(5)]],\n"
        @"  uint group [[threadgroup_position_in_grid]],\n"
        @"  ushort tid [[thread_index_in_threadgroup]],\n"
        @"  ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        @"  if (st->err_flags != 0u) return;\n"
        @"  constexpr uint BM=64, BN=64, BK=16, SGM=2, SGN=2, PAD=4, SWIZ=4;\n"
        @"  constexpr uint TA=%u, TB=%u;\n"
        @"  constexpr uint WM = 32, WN = 32, THREADS = 128;\n"
        @"  constexpr uint LDA = BK+PAD, LDB = BN+PAD, STAGE_EL = BM*LDA + BK*LDB;\n"
        @"  constexpr uint CS = BN+PAD, C_BAND = 32;\n"
        @"  constexpr uint A_VECS = 2, B_VECS = 2;\n"
        @"  constexpr uint SMEM_EL = STAGE_EL * 2;\n"
        @"  uint span = SWIZ * p.tiles_n;\n"
        @"  uint band = group / span;\n"
        @"  uint first = band * SWIZ;\n"
        @"  uint rband = min((uint)SWIZ, p.tiles_m - first);\n"
        @"  uint within = group - band * span;\n"
        @"  uint m0 = (first + within %% rband) * BM;\n"
        @"  uint n0 = (within / rband) * BN;\n"
        @"  if (m0 >= p.m || n0 >= p.n) return;\n"
        @"  uint gm0 = p.row_base + m0, gn0 = p.col_base + n0;\n"
        @"  if (p.mode == 2u && gm0 + BM <= gn0) return;\n"
        @"  if (p.mode == 3u && m0 > n0) return;\n"
        @"  if (p.mode == 4u && m0 > n0) return;\n"
        @"  threadgroup float4 smem_v[(SMEM_EL + 3) / 4];\n"
        @"  threadgroup float *stage = (threadgroup float *)smem_v;\n"
        @"  uint sg_r = (sg / SGN) * WM, sg_c = (sg %% SGN) * WN;\n"
        @"%@\n"
        @"  uint k_start = (p.mode == 3u) ? ((max(m0, n0) / BK) * BK) : 0u;\n"
        @"  uint cur = 0u;\n"
        @"  auto load_stage = [&](uint k0, uint s_idx) {\n"
        @"    threadgroup float *sa = stage + s_idx * STAGE_EL;\n"
        @"    threadgroup float *sb = sa + BM * LDA;\n"
        @"    for (uint v = 0u; v < A_VECS; v++) {\n"
        @"      uint idx = tid + v * THREADS;\n"
        @"      if (TA == 0u) {\n"
        @"        uint ar = idx >> 2u, aq = (idx & 3u) << 2u;\n"
        @"        float4 fv = ld_f4(A, m0 + ar, p.m, k0 + aq, p.k, p.lda);\n"
        @"        sa[ar * LDA + aq + 0u] = fv.x; sa[ar * LDA + aq + 1u] = fv.y;\n"
        @"        sa[ar * LDA + aq + 2u] = fv.z; sa[ar * LDA + aq + 3u] = fv.w;\n"
        @"      } else {\n"
        @"        uint aq = idx >> 4u, ar = (idx & 15u) << 2u;\n"
        @"        float4 fv = ld_f4(A, k0 + aq, p.k, m0 + ar, p.m, p.lda);\n"
        @"        sa[(ar + 0u) * LDA + aq] = fv.x; sa[(ar + 1u) * LDA + aq] = fv.y;\n"
        @"        sa[(ar + 2u) * LDA + aq] = fv.z; sa[(ar + 3u) * LDA + aq] = fv.w;\n"
        @"      }\n"
        @"    }\n"
        @"    for (uint v = 0u; v < B_VECS; v++) {\n"
        @"      uint idx = tid + v * THREADS;\n"
        @"      if (TB == 0u) {\n"
        @"        uint br = idx >> 4u, bq = (idx & 15u) << 2u;\n"
        @"        float4 fv = ld_f4(B, k0 + br, p.k, n0 + bq, p.n, p.ldb);\n"
        @"        sb[br * LDB + bq + 0u] = fv.x; sb[br * LDB + bq + 1u] = fv.y;\n"
        @"        sb[br * LDB + bq + 2u] = fv.z; sb[br * LDB + bq + 3u] = fv.w;\n"
        @"      } else {\n"
        @"        uint bq = idx >> 2u, br = (idx & 3u) << 2u;\n"
        @"        float4 fv = ld_f4(B, n0 + bq, p.n, k0 + br, p.k, p.ldb);\n"
        @"        sb[(br + 0u) * LDB + bq] = fv.x; sb[(br + 1u) * LDB + bq] = fv.y;\n"
        @"        sb[(br + 2u) * LDB + bq] = fv.z; sb[(br + 3u) * LDB + bq] = fv.w;\n"
        @"      }\n"
        @"    }\n"
        @"  };\n"
        @"  if (k_start < p.k) {\n"
        @"    load_stage(k_start, 0u);\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    for (uint k0 = k_start; k0 < p.k; k0 += BK) {\n"
        @"      if (k0 + BK < p.k) load_stage(k0 + BK, cur ^ 1u);\n"
        @"      threadgroup float *as = stage + cur * STAGE_EL + sg_r * LDA;\n"
        @"      threadgroup float *bs = stage + cur * STAGE_EL + BM * LDA + sg_c;\n"
        @"%@\n"
        @"      cur ^= 1u;\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"  }\n"
        @"  threadgroup float *cblk = stage;\n"
        @"  for (uint rb = 0u; rb < BM; rb += C_BAND) {\n"
        @"    if (sg_r >= rb && sg_r < rb + C_BAND) {\n"
        @"%@\n"
        @"    }\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    for (uint idx = tid; idx < C_BAND * BN; idx += THREADS) {\n"
        @"      uint lr = idx / BN, lc = idx %% BN;\n"
        @"      uint r = m0 + rb + lr, c = n0 + lc;\n"
        @"      if (r < p.m && c < p.n) {\n"
        @"        float v = cblk[lr * CS + lc];\n"
        @"        if (p.mode == 0u) {\n"
        @"          C[(ulong)r * p.ldc + c] = v;\n"
        @"        } else if (p.mode == 1u) {\n"
        @"          C[(ulong)r * p.ldc + c] -= v;\n"
        @"        } else if (p.mode == 2u) {\n"
        @"          if (p.row_base + r >= p.col_base + c) C[(ulong)r * p.ldc + c] -= v;\n"
        @"        } else if (p.mode == 3u) {\n"
        @"          if (r <= c) {\n"
        @"            C[(ulong)r * p.ldc + c] = v;\n"
        @"            if (r < c) C[(ulong)c * p.ldc + r] = v;\n"
        @"          }\n"
        @"        } else if (p.mode == 4u) {\n"
        @"          if (r <= c) {\n"
        @"            ulong ij = (ulong)r * p.ldc + c;\n"
        @"            float2 nv = df_add_f(C_df[ij], v);\n"
        @"            C_df[ij] = nv;\n"
        @"            if (r < c) C_df[(ulong)c * p.ldc + r] = nv;\n"
        @"          }\n"
        @"        }\n"
        @"      }\n"
        @"    }\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"  }\n"
        @"}\n",
        fn_name, ta, tb, decl, mult, store];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source (Compiled at Runtime under MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *build_gp_msl_source(void)
{
    static const char *src_part1 =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint GP_RED_TG = 256u;\n"
        "constant uint GP_MAX_MVM_RHS = 64u;\n"
        "constant uint GP_MAX_PRECOND_RANK = 64u;\n"
        "constant uint GP_MAX_Q = 16u;\n"
        "constant float GP_SQRT3 = 1.7320508075688772935f;\n"
        "constant float GP_SQRT5 = 2.2360679774997896964f;\n"
        "constant float GP_FIVE_THIRDS = 1.6666666666666666667f;\n"
        "constant float GP_INV_SQRT2 = 0.7071067811865475244f;\n"
        "constant float GP_INV_SQRTPI = 0.5641895835477562869f;\n"
        "constant float GP_INV_SQRT2PI = 0.3989422804014326779f;\n"
        "constant float GP_HALF_LOG_2PI = 0.9189385332046727418f;\n"
        "constant float GP_LOG_2PI_HI = 1.8378770351409912109f;\n"
        "constant float GP_LOG_2PI_LO = 3.12683542726259e-8f;\n"
        "constant float GP_LOG_EI_ZERO_SENT = -1e30f;\n"
        "constant float GP_SGM_MAX_N2 = 1024.0f;\n"
        "\n"
        "struct PPrep {\n"
        "    uint n, m, d, ktype, has_ls, has_y;\n"
        "    uint sgm_gx, sgm_gy, dir_gx, dir_gy;\n"
        "    float iso_ls, pad0;\n"
        "};\n"
        "struct PrepState {\n"
        "    uint err_flags, use_direct, spd_fail, pad0;\n"
        "    uint ind_sgm[4];\n"
        "    uint ind_dir[4];\n"
        "    float s0_hi, s0_lo, s1_hi, s1_lo;\n"
        "    float s2_hi, s2_lo, s3_hi, s3_lo;\n"
        "};\n"
        "struct PKern {\n"
        "    uint r_start, r_end, n, m, d, ktype, flags, tiles_m, tiles_n, k_row_base;\n"
        "    float sf2, sn2, rq_alpha, inv_2alpha;\n"
        "};\n"
        "struct PMvm {\n"
        "    uint r_start, r_end, n, d, r_cols, ktype, pad0, pad1;\n"
        "    float sf2, sn2, rq_alpha, inv_2alpha;\n"
        "};\n"
        "struct PGemm {\n"
        "    uint m, n, k, lda, ldb, ldc, tiles_m, tiles_n;\n"
        "    uint row_base, col_base, ta, tb, mode, pad0;\n"
        "};\n"
        "struct PPanel {\n"
        "    uint n, m, k_off, jb, lda, ldb, trans, pad0;\n"
        "};\n"
        "struct PSgpr {\n"
        "    uint n_total, r_start, cur_n, m, d, is_fitc, ng, pad0;\n"
        "    float sf2, sn2, inv_sn, log_sn2;\n"
        "};\n"
        "struct PCg {\n"
        "    uint n, d, r_cols, ktype, req_rank, cur_k, max_iters;\n"
        "    uint ng_n, ng_nr, vec_tgs;\n"
        "    uint mvm_sgm_gx, mvm_sgm_gy, mvm_dir_gx, mvm_dir_gy, piv_tgs, pad0;\n"
        "    float sf2, sn2, inv_diag, inv_sn2, inv_sn4, rq_alpha, inv_2alpha, tol2;\n"
        "};\n"
        "struct CgState {\n"
        "    uint err_flags, use_direct, converged, iters_done;\n"
        "    uint eff_rank, piv_idx;\n"
        "    float piv_val, max_rel_res;\n"
        "    uint ind_piv[4];\n"
        "    uint ind_mvm_sgm[4];\n"
        "    uint ind_mvm_dir[4];\n"
        "    uint ind_vec[4];\n"
        "    uint ind_red[4];\n"
        "    uint ind_small[4];\n"
        "    uint ind_pre_u[4];\n"
        "    uint col_done[GP_MAX_MVM_RHS];\n"
        "    float b2_hi[GP_MAX_MVM_RHS];\n"
        "    float b2_lo[GP_MAX_MVM_RHS];\n"
        "    float r2_hi[GP_MAX_MVM_RHS];\n"
        "    float r2_lo[GP_MAX_MVM_RHS];\n"
        "    float rz_hi[GP_MAX_MVM_RHS];\n"
        "    float rz_lo[GP_MAX_MVM_RHS];\n"
        "    float alpha[GP_MAX_MVM_RHS];\n"
        "    float beta[GP_MAX_MVM_RHS];\n"
        "};\n"
        "struct PAcq {\n"
        "    uint c_start, c_end, q, type, n_mc, minimize, k0, k1, n_groups, has_best_idx;\n"
        "    float f_best, xi, ucb_kappa, pad0;\n"
        "};\n"
        "\n"
        "static inline uint is_nf_f(float x) {\n"
        "    return ((as_type<uint>(x) & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;\n"
        "}\n"
        "static inline float4 ld_f4(device const float *p, uint row, uint rows,\n"
        "                           uint col, uint cols, uint ld) {\n"
        "    if (row >= rows || col >= cols) return float4(0.0f);\n"
        "    device const float *r = p + (ulong)row * ld + col;\n"
        "    if (col + 4u <= cols) {\n"
        "        packed_float4 v = *(device const packed_float4 *)r;\n"
        "        return float4(v.x, v.y, v.z, v.w);\n"
        "    }\n"
        "    float4 o = float4(0.0f);\n"
        "    for (uint e = 0u; e < 4u; e++) if (col + e < cols) o[e] = r[e];\n"
        "    return o;\n"
        "}\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    float e = (a - (s - bb)) + (b - bb);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    s.y += a.y + b.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 s = df_two_sum(a.x, b);\n"
        "    s.y += a.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "static inline float2 df_mul_f(float2 a, float b) {\n"
        "    float p = a.x * b;\n"
        "    float e = fma(a.x, b, -p) + a.y * b;\n"
        "    return df_two_sum(p, e);\n"
        "}\n"
        "static inline float2 df_mul(float2 a, float2 b) {\n"
        "    float p = a.x * b.x;\n"
        "    float e = fma(a.x, b.x, -p) + a.x * b.y + a.y * b.x;\n"
        "    return df_two_sum(p, e);\n"
        "}\n"
        "static inline float2 df_from_u32(uint v) {\n"
        "    return df_add(float2(float(v & 0xFFFF0000u), 0.0f),\n"
        "                  float2(float(v & 0x0000FFFFu), 0.0f));\n"
        "}\n"
        "static inline float2 df_simd_sum(float2 v) {\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float oh = simd_shuffle_down(v.x, off);\n"
        "        float ol = simd_shuffle_down(v.y, off);\n"
        "        v = df_add(v, float2(oh, ol));\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "static inline float gp_exp_norm(float x) {\n"
        "    float k = rint(x * 1.4426950408889634f);\n"
        "    float r = fma(-k, 0.693145751953125f, x);\n"
        "    r = fma(-k, 1.428606765330187045e-6f, r);\n"
        "    float r2 = r * r;\n"
        "    float p23 = fma(0x1.5554dep-3f, r, 0x1.000000p-1f);\n"
        "    float p45 = fma(0x1.120b66p-7f, r, 0x1.5554b8p-5f);\n"
        "    float poly = fma(r2, fma(r2, fma(0x1.6d7580p-10f, r2, p45), p23), r);\n"
        "    float s = as_type<float>((int(k) + 127) << 23);\n"
        "    return fma(poly, s, s);\n"
        "}\n"
        "static inline float gp_exp(float x) {\n"
        "    uint xi = as_type<uint>(x);\n"
        "    uint ax = xi & 0x7FFFFFFFu;\n"
        "    if (ax < 0x42AD47AEu) return gp_exp_norm(x);\n"
        "    if (ax > 0x7F800000u) return x;\n"
        "    if (x >= 88.72283935546875f) return INFINITY;\n"
        "    if (x <= -87.3365478515625f) return 0.0f;\n"
        "    float k = rint(x * 1.4426950408889634f);\n"
        "    float r = fma(-k, 0.693145751953125f, x);\n"
        "    r = fma(-k, 1.428606765330187045e-6f, r);\n"
        "    float r2 = r * r;\n"
        "    float p23 = fma(0x1.5554dep-3f, r, 0x1.000000p-1f);\n"
        "    float p45 = fma(0x1.120b66p-7f, r, 0x1.5554b8p-5f);\n"
        "    float poly = fma(r2, fma(r2, fma(0x1.6d7580p-10f, r2, p45), p23), r);\n"
        "    int ki = int(k);\n"
        "    int k1 = ki >> 1; int k2 = ki - k1;\n"
        "    float s1 = as_type<float>((k1 + 127) << 23);\n"
        "    float s2 = as_type<float>((k2 + 127) << 23);\n"
        "    return fma(poly, s1, s1) * s2;\n"
        "}\n"
        "static inline float gp_log(float x) {\n"
        "    uint xi = as_type<uint>(x);\n"
        "    uint ax = xi & 0x7FFFFFFFu;\n"
        "    if (ax == 0u) return -INFINITY;\n"
        "    if (ax > 0x7F800000u) return x;\n"
        "    if ((xi & 0x80000000u) != 0u) return NAN;\n"
        "    if (xi == 0x7F800000u) return INFINITY;\n"
        "    int e_bias = 0;\n"
        "    if (xi < 0x00800000u) {\n"
        "        uint sh = clz(xi) - 8u;\n"
        "        xi = ((xi << sh) & 0x007FFFFFu) | 0x3F800000u;\n"
        "        e_bias = -126 - int(sh);\n"
        "    }\n"
        "    uint tmp = xi - 0x3F3504F3u;\n"
        "    int e = (as_type<int>(tmp) >> 23) + e_bias;\n"
        "    float m = as_type<float>((tmp & 0x007FFFFFu) + 0x3F3504F3u);\n"
        "    float r = m - 1.0f;\n"
        "    float r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;\n"
        "    float p0 = fma(0x1.555548p-2f, r, -0x1.fffffep-2f);\n"
        "    float p1 = fma(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);\n"
        "    float p2 = fma(0x1.22463ep-3f, r, -0x1.548f8cp-3f);\n"
        "    float p3 = fma(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);\n"
        "    float poly = r2 * fma(r8, -0x1.4a4e3cp-4f, fma(r4, fma(r2, p3, p2), fma(r2, p1, p0)));\n"
        "    float ef = float(e);\n"
        "    float lo = fma(ef, 1.428606765330187045e-6f, poly);\n"
        "    float2 s = df_two_sum(ef * 0.693145751953125f, r);\n"
        "    return s.x + (s.y + lo);\n"
        "}\n"
        "static inline float gp_norm_cdf(float x) {\n"
        "    if (!isfinite(x)) return isnan(x) ? x : (x > 0.0f ? 1.0f : 0.0f);\n"
        "    float a = fabs(x) * GP_INV_SQRT2;\n"
        "    if (a <= 0.92f) {\n"
        "        float u = a * a, u2 = u * u, u4 = u2 * u2;\n"
        "        float p01 = fma(0x1.ce2e24p-4f, u, -0x1.812744p-2f);\n"
        "        float p23 = fma(0x1.54df1cp-8f, u, -0x1.b810e8p-6f);\n"
        "        float p45 = fma(0x1.5f958ep-14f, u, -0x1.ab1074p-11f);\n"
        "        float pu = fma(u4, p45, fma(u2, p23, p01));\n"
        "        float erf_a = fma(a, fma(u, pu, 0x1.06eba8p-3f), a);\n"
        "        return (x >= 0.0f) ? fma(0.5f, erf_a, 0.5f) : fma(-0.5f, erf_a, 0.5f);\n"
        "    }\n"
        "    if (a < 4.0f) {\n"
        "        float t = a - 2.0f, t2 = t * t, t4 = t2 * t2;\n"
        "        float q01 = fma(-0x1.ac325cp-2f, t, -0x1.5d6ccap+0f);\n"
        "        float q23 = fma(-0x1.0dc22ap-6f, t, 0x1.385108p-4f);\n"
        "        float q45 = fma(-0x1.80730cp-11f, t, 0x1.d40a0ap-9f);\n"
        "        float q67 = fma(-0x1.4d8b60p-16f, t, 0x1.1bd014p-13f);\n"
        "        float ql = fma(t4, fma(t4, 0x1.b93140p-20f, fma(t2, q67, q45)), fma(t2, q23, q01));\n"
        "        float a2_hi = a * a, a2_lo = fma(a, a, -a2_hi);\n"
        "        float ex = gp_exp_norm(ql - a2_hi);\n"
        "        float erfc_a = fma(-ex, a2_lo, ex);\n"
        "        return (x >= 0.0f) ? fma(-0.5f, erfc_a, 1.0f) : (0.5f * erfc_a);\n"
        "    }\n"
        "    if (a < 9.30f) {\n"
        "        float cf = a + 3.0f / a;\n"
        "        cf = a + 2.5f / cf; cf = a + 2.0f / cf;\n"
        "        cf = a + 1.5f / cf; cf = a + 1.0f / cf; cf = a + 0.5f / cf;\n"
        "        float a2_hi = a * a, a2_lo = fma(a, a, -a2_hi);\n"
        "        float ex = gp_exp_norm(-a2_hi);\n"
        "        ex = fma(-ex, a2_lo, ex);\n"
        "        float erfc_a = (GP_INV_SQRTPI * ex) / cf;\n"
        "        return (x >= 0.0f) ? fma(-0.5f, erfc_a, 1.0f) : (0.5f * erfc_a);\n"
        "    }\n"
        "    return (x >= 0.0f) ? 1.0f : 0.0f;\n"
        "}\n"
        "static inline float gp_log_h(float z) {\n"
        "    if (z > -3.0f) {\n"
        "        float phi = GP_INV_SQRT2PI * gp_exp(-0.5f * z * z);\n"
        "        float h = fma(z, gp_norm_cdf(z), phi);\n"
        "        return gp_log(max(h, 1e-38f));\n"
        "    }\n"
        "    float t = -z;\n"
        "    float log_denom;\n"
        "    if (t > 1e15f) {\n"
        "        log_denom = 2.0f * gp_log(t);\n"
        "    } else {\n"
        "        int top = (t > 10.0f) ? 7 : 19;\n"
        "        float cf = t + float(top + 1) / t;\n"
        "        for (int k = top; k >= 2; k--) cf = t + float(k) / cf;\n"
        "        log_denom = gp_log(fma(t, cf, 1.0f));\n"
        "    }\n"
        "    return (-0.5f * t * t) - GP_HALF_LOG_2PI - log_denom;\n"
        "}\n"
        "static inline float bm_log_f1(float x) {\n"
        "    uint xi = as_type<uint>(x);\n"
        "    uint tmp = xi - 0x3F3504F3u;\n"
        "    int e = as_type<int>(tmp) >> 23;\n"
        "    float m = as_type<float>((tmp & 0x007FFFFFu) + 0x3F3504F3u);\n"
        "    float r = m - 1.0f; float r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;\n"
        "    float p0 = fma(0x1.555548p-2f, r, -0x1.fffffep-2f);\n"
        "    float p1 = fma(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);\n"
        "    float p2 = fma(0x1.22463ep-3f, r, -0x1.548f8cp-3f);\n"
        "    float p3 = fma(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);\n"
        "    float poly = r2 * fma(r8, -0x1.4a4e3cp-4f, fma(r4, fma(r2, p3, p2), fma(r2, p1, p0)));\n"
        "    float ef = float(e);\n"
        "    float lo = fma(ef, 1.428606765330187045e-6f, poly);\n"
        "    return fma(ef, 0.693145751953125f, r + lo);\n"
        "}\n"
        "static inline void bm_sincospi2(float u, thread float &sn, thread float &cs) {\n"
        "    float u4 = u * 4.0f;\n"
        "    float qf = rint(u4);\n"
        "    uint q = uint(int(qf));\n"
        "    float t = u4 - qf; float t2 = t * t, t4 = t2 * t2;\n"
        "    float s01 = fma(t2, -0x1.4abbcep-1f, 0x1.921fb6p+0f);\n"
        "    float s23 = fma(t2, -0x1.32ca9ep-8f, 0x1.466bbap-4f);\n"
        "    float sr = t * fma(t4, fma(t4, 0x1.4bc87ap-13f, s23), s01);\n"
        "    float c01 = fma(t2, 0x1.03c1f0p-2f, -0x1.3bd3ccp+0f);\n"
        "    float c23 = fma(t2, 0x1.e1ece8p-11f, -0x1.55d3c2p-6f);\n"
        "    float cr = fma(t2, fma(t4, fma(t4, -0x1.a20280p-16f, c23), c01), 1.0f);\n"
        "    bool sw = (q & 1u) != 0u;\n"
        "    uint s_neg = (q & 2u) << 30;\n"
        "    uint c_neg = ((q + 1u) & 2u) << 30;\n"
        "    sn = as_type<float>(as_type<uint>(sw ? cr : sr) ^ s_neg);\n"
        "    cs = as_type<float>(as_type<uint>(sw ? sr : cr) ^ c_neg);\n"
        "}\n"
        "static inline float4 philox_normals4(uint c0, uint c1, uint tag, uint k0, uint k1) {\n"
        "    uint c2 = tag, c3 = 0u;\n"
        "    for (int s = 0; s < 10; s++) {\n"
        "        ulong p0 = ulong(0xD2511F53u) * ulong(c0);\n"
        "        ulong p1 = ulong(0xCD9E8D57u) * ulong(c2);\n"
        "        uint n0 = uint(p1 >> 32) ^ c1 ^ k0;\n"
        "        uint n1 = uint(p1);\n"
        "        uint n2 = uint(p0 >> 32) ^ c3 ^ k1;\n"
        "        uint n3 = uint(p0);\n"
        "        c0 = n0; c1 = n1; c2 = n2; c3 = n3;\n"
        "        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;\n"
        "    }\n"
        "    float u0 = fma(float(c0 >> 9), 0x1.0p-23f, 0x1.0p-24f);\n"
        "    float u1 = fma(float(c1 >> 9), 0x1.0p-23f, 0x1.0p-24f);\n"
        "    float u2 = fma(float(c2 >> 9), 0x1.0p-23f, 0x1.0p-24f);\n"
        "    float u3 = fma(float(c3 >> 9), 0x1.0p-23f, 0x1.0p-24f);\n"
        "    float r0 = precise::sqrt(-2.0f * bm_log_f1(u0));\n"
        "    float r1 = precise::sqrt(-2.0f * bm_log_f1(u2));\n"
        "    float s0, cs0, s1, cs1;\n"
        "    bm_sincospi2(u1, s0, cs0);\n"
        "    bm_sincospi2(u3, s1, cs1);\n"
        "    return float4(r0 * cs0, r0 * s0, r1 * cs1, r1 * s1);\n"
        "}\n"
        "static inline float eval_k(uint ktype, float r2, float sf2, float rq_a, float inv_2a) {\n"
        "    if (r2 <= 0.0f) return sf2;\n"
        "    if (ktype == 0u) return sf2 * exp(-0.5f * r2);\n"
        "    if (ktype == 1u) return sf2 * exp(-sqrt(r2));\n"
        "    if (ktype == 2u) {\n"
        "        float u = GP_SQRT3 * sqrt(r2);\n"
        "        return sf2 * (1.0f + u) * exp(-u);\n"
        "    }\n"
        "    if (ktype == 3u) {\n"
        "        float u = GP_SQRT5 * sqrt(r2);\n"
        "        return sf2 * fma(GP_FIVE_THIRDS, r2, 1.0f + u) * exp(-u);\n"
        "    }\n"
        "    float t = fma(r2, inv_2a, 1.0f);\n"
        "    return sf2 * exp(-rq_a * log(t));\n"
        "}\n"
        "static inline void eval_k_psi(uint ktype, float r2, float sf2, float rq_a, float inv_2a,\n"
        "                              thread float &kv, thread float &pv) {\n"
        "    if (r2 <= 0.0f) { kv = sf2; pv = 0.0f; return; }\n"
        "    if (ktype == 0u) { kv = sf2 * exp(-0.5f * r2); pv = kv; return; }\n"
        "    if (ktype == 1u) {\n"
        "        float r = sqrt(r2);\n"
        "        kv = sf2 * exp(-r);\n"
        "        pv = (r > 1e-12f) ? (kv / r) : 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    if (ktype == 2u) {\n"
        "        float u = GP_SQRT3 * sqrt(r2);\n"
        "        float ex = sf2 * exp(-u);\n"
        "        kv = (1.0f + u) * ex; pv = 3.0f * ex;\n"
        "        return;\n"
        "    }\n"
        "    if (ktype == 3u) {\n"
        "        float u = GP_SQRT5 * sqrt(r2);\n"
        "        float ex = sf2 * exp(-u);\n"
        "        kv = fma(GP_FIVE_THIRDS, r2, 1.0f + u) * ex;\n"
        "        pv = GP_FIVE_THIRDS * (1.0f + u) * ex;\n"
        "        return;\n"
        "    }\n"
        "    float t = fma(r2, inv_2a, 1.0f);\n"
        "    kv = sf2 * exp(-rq_a * log(t));\n"
        "    pv = kv / t;\n"
        "}\n"
        "\n"
        "// ---- Utility & Prep Kernels ----\n"
        "kernel void gp_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                        constant uint &cnt [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < cnt) dst[gid] = 0u;\n"
        "}\n"
        "kernel void gp_prep_ls(device const float *ls [[buffer(0)]],\n"
        "                       device float *inv_ls [[buffer(1)]],\n"
        "                       device atomic_uint *err [[buffer(2)]],\n"
        "                       constant PPrep &P [[buffer(3)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.d) return;\n"
        "    float l = (P.has_ls != 0u) ? ls[gid] : P.iso_ls;\n"
        "    if (is_nf_f(l) != 0u) { atomic_fetch_or_explicit(err, 1u, memory_order_relaxed); inv_ls[gid] = 1.0f; return; }\n"
        "    if (l <= 0.0f) { atomic_fetch_or_explicit(err, 2u, memory_order_relaxed); inv_ls[gid] = 1.0f; return; }\n"
        "    float il = 1.0f / l;\n"
        "    float il2 = il * il;\n"
        "    if (is_nf_f(il) != 0u || is_nf_f(il2) != 0u || il2 <= 0.0f) {\n"
        "        atomic_fetch_or_explicit(err, 2u, memory_order_relaxed); inv_ls[gid] = 1.0f; return;\n"
        "    }\n"
        "    inv_ls[gid] = il;\n"
        "}\n"
        "kernel void gp_prep_center(device const float *X [[buffer(0)]],\n"
        "                           device float *center [[buffer(1)]],\n"
        "                           constant uint2 &nd [[buffer(2)]],\n"
        "                           uint tg [[threadgroup_position_in_grid]],\n"
        "                           uint lid [[thread_index_in_threadgroup]],\n"
        "                           uint sgl [[thread_index_in_simdgroup]],\n"
        "                           uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    uint n = nd.x, d = nd.y, j = tg;\n"
        "    if (j >= d) return;\n"
        "    threadgroup float s_lo[8], s_hi[8];\n"
        "    if (lid < 8u) { s_lo[lid] = INFINITY; s_hi[lid] = -INFINITY; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float lo = INFINITY, hi = -INFINITY;\n"
        "    for (uint i = lid; i < n; i += GP_RED_TG) {\n"
        "        float v = X[ulong(i) * d + j];\n"
        "        if (is_nf_f(v) == 0u) {\n"
        "            if (v < lo) lo = v;\n"
        "            if (v > hi) hi = v;\n"
        "        }\n"
        "    }\n"
        "    lo = simd_min(lo); hi = simd_max(hi);\n"
        "    if (sgl == 0u) { s_lo[sgid] = lo; s_hi[sgid] = hi; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float vlo = (sgl < 8u) ? s_lo[sgl] : INFINITY;\n"
        "        float vhi = (sgl < 8u) ? s_hi[sgl] : -INFINITY;\n"
        "        vlo = simd_min(vlo); vhi = simd_max(vhi);\n"
        "        if (sgl == 0u) {\n"
        "            float c = 0.5f * vlo + 0.5f * vhi;\n"
        "            center[j] = (is_nf_f(c) == 0u) ? c : 0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void gp_prep_scale(device const float *X [[buffer(0)]],\n"
        "                          device const float *X_ref [[buffer(1)]],\n"
        "                          device const float *inv_ls [[buffer(2)]],\n"
        "                          device float *X_s [[buffer(3)]],\n"
        "                          device float *nx [[buffer(4)]],\n"
        "                          device atomic_uint *err [[buffer(5)]],\n"
        "                          device atomic_uint *dir_flag [[buffer(6)]],\n"
        "                          constant uint2 &nd [[buffer(7)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = nd.x, d = nd.y;\n"
        "    if (gid >= n) return;\n"
        "    device const float *row = X + ulong(gid) * d;\n"
        "    device float *dst = X_s + ulong(gid) * d;\n"
        "    float n2 = 0.0f;\n"
        "    uint bad = 0u;\n"
        "    for (uint j = 0u; j < d; j++) {\n"
        "        float v = row[j];\n"
        "        float c = X_ref[j];\n"
        "        if (is_nf_f(v) != 0u || is_nf_f(c) != 0u) { bad |= 1u; dst[j] = 0.0f; continue; }\n"
        "        float s = (v - c) * inv_ls[j];\n"
        "        if (is_nf_f(s) != 0u) { bad |= 2u; dst[j] = 0.0f; continue; }\n"
        "        dst[j] = s;\n"
        "        n2 = fma(s, s, n2);\n"
        "    }\n"
        "    if (bad != 0u) atomic_fetch_or_explicit(err, bad, memory_order_relaxed);\n"
        "    if (is_nf_f(n2) != 0u || n2 > GP_SGM_MAX_N2) {\n"
        "        atomic_fetch_or_explicit(dir_flag, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    nx[gid] = n2;\n"
        "}\n"
        "kernel void gp_prep_dispatch(device PrepState *st [[buffer(0)]],\n"
        "                             constant PPrep &P [[buffer(1)]]) {\n"
        "    if (st->err_flags != 0u) {\n"
        "        st->ind_sgm[0] = 0u; st->ind_sgm[1] = 0u; st->ind_sgm[2] = 0u;\n"
        "        st->ind_dir[0] = 0u; st->ind_dir[1] = 0u; st->ind_dir[2] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    bool direct = (st->use_direct != 0u) || (P.ktype == 1u) || (P.d < 16u);\n"
        "    st->use_direct = direct ? 1u : 0u;\n"
        "    if (direct) {\n"
        "        st->ind_sgm[0] = 0u; st->ind_sgm[1] = 0u; st->ind_sgm[2] = 0u;\n"
        "        st->ind_dir[0] = P.dir_gx; st->ind_dir[1] = P.dir_gy; st->ind_dir[2] = 1u;\n"
        "    } else {\n"
        "        st->ind_sgm[0] = P.sgm_gx; st->ind_sgm[1] = P.sgm_gy; st->ind_sgm[2] = 1u;\n"
        "        st->ind_dir[0] = 0u; st->ind_dir[1] = 0u; st->ind_dir[2] = 0u;\n"
        "    }\n"
        "}\n"
        "kernel void gp_check_vec_finite(device const float *v [[buffer(0)]],\n"
        "                                device atomic_uint *err [[buffer(1)]],\n"
        "                                constant uint &n [[buffer(2)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n && is_nf_f(v[gid]) != 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "kernel void gp_check_tri_lower(device const float *L [[buffer(0)]],\n"
        "                               device atomic_uint *err [[buffer(1)]],\n"
        "                               constant uint &n [[buffer(2)]],\n"
        "                               uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint r = gid.y, c = gid.x;\n"
        "    if (r >= n || c > r) return;\n"
        "    float v = L[ulong(r) * n + c];\n"
        "    if (is_nf_f(v) != 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    } else if (r == c && v <= 0.0f) {\n"
        "        atomic_fetch_or_explicit(err, 2u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "kernel void gp_transpose_f32(device const float *src [[buffer(0)]],\n"
        "                             device float *dst [[buffer(1)]],\n"
        "                             constant uint2 &rc [[buffer(2)]],\n"
        "                             uint2 tg [[threadgroup_position_in_grid]],\n"
        "                             uint2 lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float sm[16][17];\n"
        "    uint rows = rc.x, cols = rc.y;\n"
        "    uint r = tg.y * 16u + lid.y;\n"
        "    uint c = tg.x * 16u + lid.x;\n"
        "    if (r < rows && c < cols) sm[lid.y][lid.x] = src[ulong(r) * cols + c];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint dr = tg.x * 16u + lid.y;\n"
        "    uint dc = tg.y * 16u + lid.x;\n"
        "    if (dr < cols && dc < rows) dst[ulong(dr) * rows + dc] = sm[lid.x][lid.y];\n"
        "}\n"
        "\n"
        "// ---- Pillar 1A: Dense Kernel Matrix (64x64 SGM & 32x32 Direct) ----\n"
        "kernel void gp_kernel_sgm_f32(\n"
        "    device const float *X_s [[buffer(0)]],\n"
        "    device const float *Y_s [[buffer(1)]],\n"
        "    device const float *nx [[buffer(2)]],\n"
        "    device const float *ny [[buffer(3)]],\n"
        "    device float *K_out [[buffer(4)]],\n"
        "    device float *Psi_out [[buffer(5)]],\n"
        "    constant PKern &p [[buffer(6)]],\n"
        "    device const PrepState *st [[buffer(7)]],\n"
        "    uint group [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]],\n"
        "    ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    constexpr uint BM=64, BN=64, BK=16, PAD=4, SWIZ=4, THREADS=128;\n"
        "    constexpr uint LDA=BK+PAD, LDB=BN+PAD, STAGE_EL=BM*LDA+BK*LDB, CS=BN+PAD;\n"
        "    uint rows = p.r_end - p.r_start;\n"
        "    uint span = SWIZ * p.tiles_n;\n"
        "    uint band = group / span;\n"
        "    uint first = band * SWIZ;\n"
        "    uint rband = min((uint)SWIZ, p.tiles_m - first);\n"
        "    uint within = group - band * span;\n"
        "    uint lm0 = (first + within % rband) * BM;\n"
        "    uint n0 = (within / rband) * BN;\n"
        "    if (lm0 >= rows || n0 >= p.m) return;\n"
        "    uint m0 = p.r_start + lm0;\n"
        "    bool sym = (p.flags & 1u) != 0u;\n"
        "    bool up_only = (p.flags & 2u) != 0u;\n"
        "    bool want_psi = (p.flags & 4u) != 0u;\n"
        "    bool mirror_sym = (p.flags & 8u) != 0u;\n"
        "    if (sym && m0 > n0 + BN - 1u) return;\n"
        "    // Single-buffered 9.5 KiB TG SRAM -> 3 TGs/core on Apple G16 (3x occupancy!).\n"
        "    threadgroup float4 smem_v[(STAGE_EL + 3) / 4];\n"
        "    threadgroup float *stage = (threadgroup float *)smem_v;\n"
        "    uint sg_r = (sg >> 1u) * 32u, sg_c = (sg & 1u) * 32u;\n"
        "    simdgroup_matrix<float,8,8> s0_0(0), s0_1(0), s0_2(0), s0_3(0);\n"
        "    simdgroup_matrix<float,8,8> s1_0(0), s1_1(0), s1_2(0), s1_3(0);\n"
        "    simdgroup_matrix<float,8,8> s2_0(0), s2_1(0), s2_2(0), s2_3(0);\n"
        "    simdgroup_matrix<float,8,8> s3_0(0), s3_1(0), s3_2(0), s3_3(0);\n"
        "    threadgroup float *sa = stage;\n"
        "    threadgroup float *sb = stage + BM * LDA;\n"
        "    threadgroup float *as = sa + sg_r * LDA;\n"
        "    threadgroup float *bs = sb + sg_c;\n"
        "    for (uint k0 = 0u; k0 < p.d; k0 += BK) {\n"
        "        for (uint v = 0u; v < 2u; v++) {\n"
        "            uint idx = tid + v * THREADS;\n"
        "            uint ar = idx >> 2u, aq = (idx & 3u) << 2u;\n"
        "            float4 fa = ld_f4(X_s, m0 + ar, p.r_end, k0 + aq, p.d, p.d);\n"
        "            sa[ar * LDA + aq + 0u] = fa.x; sa[ar * LDA + aq + 1u] = fa.y;\n"
        "            sa[ar * LDA + aq + 2u] = fa.z; sa[ar * LDA + aq + 3u] = fa.w;\n"
        "            float4 fb = ld_f4(Y_s, n0 + ar, p.m, k0 + aq, p.d, p.d);\n"
        "            sb[(aq + 0u) * LDB + ar] = fb.x; sb[(aq + 1u) * LDB + ar] = fb.y;\n"
        "            sb[(aq + 2u) * LDB + ar] = fb.z; sb[(aq + 3u) * LDB + ar] = fb.w;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        simdgroup_matrix<float,8,8> a0, a1, a2, a3, b0, b1;\n"
        "        simdgroup_load(a0, as + 0*LDA, LDA); simdgroup_load(a1, as + 8*LDA, LDA);\n"
        "        simdgroup_load(a2, as + 16*LDA, LDA); simdgroup_load(a3, as + 24*LDA, LDA);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_load(b0, bs + kk*LDB, LDB);\n"
        "            simdgroup_load(b1, bs + kk*LDB + 8, LDB);\n"
        "            simdgroup_multiply_accumulate(s0_0, a0, b0, s0_0); simdgroup_multiply_accumulate(s1_0, a1, b0, s1_0);\n"
        "            simdgroup_multiply_accumulate(s2_0, a2, b0, s2_0); simdgroup_multiply_accumulate(s3_0, a3, b0, s3_0);\n"
        "            simdgroup_load(b0, bs + kk*LDB + 16, LDB);\n"
        "            simdgroup_multiply_accumulate(s0_1, a0, b1, s0_1); simdgroup_multiply_accumulate(s1_1, a1, b1, s1_1);\n"
        "            simdgroup_multiply_accumulate(s2_1, a2, b1, s2_1); simdgroup_multiply_accumulate(s3_1, a3, b1, s3_1);\n"
        "            simdgroup_load(b1, bs + kk*LDB + 24, LDB);\n"
        "            simdgroup_multiply_accumulate(s0_2, a0, b0, s0_2); simdgroup_multiply_accumulate(s1_2, a1, b0, s1_2);\n"
        "            simdgroup_multiply_accumulate(s2_2, a2, b0, s2_2); simdgroup_multiply_accumulate(s3_2, a3, b0, s3_2);\n"
        "            simdgroup_multiply_accumulate(s0_3, a0, b1, s0_3); simdgroup_multiply_accumulate(s1_3, a1, b1, s1_3);\n"
        "            simdgroup_multiply_accumulate(s2_3, a2, b1, s2_3); simdgroup_multiply_accumulate(s3_3, a3, b1, s3_3);\n"
        "            if (kk == 0u) {\n"
        "                simdgroup_load(a0, as + 0*LDA + 8, LDA); simdgroup_load(a1, as + 8*LDA + 8, LDA);\n"
        "                simdgroup_load(a2, as + 16*LDA + 8, LDA); simdgroup_load(a3, as + 24*LDA + 8, LDA);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup float *cblk = stage;\n"
        "    threadgroup float *sNx = stage + 32u * CS;\n"
        "    threadgroup float *sNy = sNx + 64u;\n"
        "    if (tid < 64u) {\n"
        "        sNx[tid] = (m0 + tid < p.r_end) ? nx[m0 + tid] : 0.0f;\n"
        "        sNy[tid] = (n0 + tid < p.m) ? ny[n0 + tid] : 0.0f;\n"
        "    }\n"
        "    const bool vec4_fast = (!sym && !want_psi && (p.m & 3u) == 0u && n0 + 64u <= p.m);\n"
        "    for (uint rb = 0u; rb < 64u; rb += 32u) {\n"
        "        if (sg_r == rb) {\n"
        "            simdgroup_store(s0_0, cblk + 0*CS + sg_c + 0, CS); simdgroup_store(s0_1, cblk + 0*CS + sg_c + 8, CS);\n"
        "            simdgroup_store(s0_2, cblk + 0*CS + sg_c + 16, CS); simdgroup_store(s0_3, cblk + 0*CS + sg_c + 24, CS);\n"
        "            simdgroup_store(s1_0, cblk + 8*CS + sg_c + 0, CS); simdgroup_store(s1_1, cblk + 8*CS + sg_c + 8, CS);\n"
        "            simdgroup_store(s1_2, cblk + 8*CS + sg_c + 16, CS); simdgroup_store(s1_3, cblk + 8*CS + sg_c + 24, CS);\n"
        "            simdgroup_store(s2_0, cblk + 16*CS + sg_c + 0, CS); simdgroup_store(s2_1, cblk + 16*CS + sg_c + 8, CS);\n"
        "            simdgroup_store(s2_2, cblk + 16*CS + sg_c + 16, CS); simdgroup_store(s2_3, cblk + 16*CS + sg_c + 24, CS);\n"
        "            simdgroup_store(s3_0, cblk + 24*CS + sg_c + 0, CS); simdgroup_store(s3_1, cblk + 24*CS + sg_c + 8, CS);\n"
        "            simdgroup_store(s3_2, cblk + 24*CS + sg_c + 16, CS); simdgroup_store(s3_3, cblk + 24*CS + sg_c + 24, CS);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (vec4_fast) {\n"
        "            for (uint v = tid; v < 32u * 16u; v += THREADS) {\n"
        "                uint lr = v >> 4u, lc = (v & 15u) << 2u;\n"
        "                uint r = m0 + rb + lr;\n"
        "                if (r < p.r_end) {\n"
        "                    float nxi = sNx[rb + lr];\n"
        "                    float4 dot = *(threadgroup const float4 *)(cblk + lr * CS + lc);\n"
        "                    float4 ny4 = *(threadgroup const float4 *)(sNy + lc);\n"
        "                    float4 r2 = fma(-2.0f, dot, float4(nxi) + ny4);\n"
        "                    float4 kv = float4(\n"
        "                        eval_k(p.ktype, r2.x, p.sf2, p.rq_alpha, p.inv_2alpha),\n"
        "                        eval_k(p.ktype, r2.y, p.sf2, p.rq_alpha, p.inv_2alpha),\n"
        "                        eval_k(p.ktype, r2.z, p.sf2, p.rq_alpha, p.inv_2alpha),\n"
        "                        eval_k(p.ktype, r2.w, p.sf2, p.rq_alpha, p.inv_2alpha));\n"
        "                    *(device packed_float4 *)(K_out + ulong(r - p.k_row_base) * p.m + n0 + lc) = packed_float4(kv);\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint idx = tid; idx < 32u * 64u; idx += THREADS) {\n"
        "                uint lr = idx >> 6u, lc = idx & 63u;\n"
        "                uint r = m0 + rb + lr, c = n0 + lc;\n"
        "                if (r < p.r_end && c < p.m) {\n"
        "                    if (sym && r > c) continue;\n"
        "                    float kv, pv;\n"
        "                    if (sym && r == c) {\n"
        "                        kv = p.sf2 + p.sn2; pv = 0.0f;\n"
        "                    } else {\n"
        "                        float r2 = fma(-2.0f, cblk[lr * CS + lc], sNx[rb + lr] + sNy[lc]);\n"
        "                        if (want_psi) eval_k_psi(p.ktype, r2, p.sf2, p.rq_alpha, p.inv_2alpha, kv, pv);\n"
        "                        else { kv = eval_k(p.ktype, r2, p.sf2, p.rq_alpha, p.inv_2alpha); pv = 0.0f; }\n"
        "                    }\n"
        "                    K_out[ulong(r - p.k_row_base) * p.m + c] = kv;\n"
        "                    if (want_psi) Psi_out[ulong(r - p.k_row_base) * p.m + c] = pv;\n"
        "                    if (sym && !up_only && mirror_sym && r < c) {\n"
        "                        K_out[ulong(c - p.k_row_base) * p.m + r] = kv;\n"
        "                        if (want_psi) Psi_out[ulong(c - p.k_row_base) * p.m + r] = pv;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gp_kernel_direct_f32(\n"
        "    device const float *X [[buffer(0)]],\n"
        "    device const float *Y [[buffer(1)]],\n"
        "    device const float *inv_ls [[buffer(2)]],\n"
        "    device float *K_out [[buffer(3)]],\n"
        "    device float *Psi_out [[buffer(4)]],\n"
        "    constant PKern &p [[buffer(5)]],\n"
        "    device const PrepState *st [[buffer(6)]],\n"
        "    uint2 tg [[threadgroup_position_in_grid]],\n"
        "    uint2 lid [[thread_position_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    bool sym = (p.flags & 1u) != 0u;\n"
        "    bool up_only = (p.flags & 2u) != 0u;\n"
        "    bool want_psi = (p.flags & 4u) != 0u;\n"
        "    bool mirror_sym = (p.flags & 8u) != 0u;\n"
        "    uint r0 = p.r_start + tg.y * 32u;\n"
        "    uint c0 = tg.x * 32u;\n"
        "    if (r0 >= p.r_end || c0 >= p.m) return;\n"
        "    if (sym && r0 > c0 + 31u) return;\n"
        "    threadgroup float sX[32][17];\n"
        "    threadgroup float sY[32][17];\n"
        "    threadgroup float sIL[16];\n"
        "    uint flat = lid.y * 16u + lid.x;\n"
        "    float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;\n"
        "    uint ra = r0 + lid.y * 2u, ca = c0 + lid.x * 2u;\n"
        "    for (uint k0 = 0u; k0 < p.d; k0 += 16u) {\n"
        "        uint kc = min(16u, p.d - k0);\n"
        "        if (flat < 16u) sIL[flat] = (flat < kc) ? inv_ls[k0 + flat] : 0.0f;\n"
        "        for (uint e = flat; e < 32u * 16u; e += 256u) {\n"
        "            uint lr = e >> 4u, lk = e & 15u;\n"
        "            uint gr = r0 + lr, gc = c0 + lr;\n"
        "            sX[lr][lk] = (gr < p.r_end && lk < kc) ? X[ulong(gr) * p.d + k0 + lk] : 0.0f;\n"
        "            sY[lr][lk] = (gc < p.m && lk < kc) ? Y[ulong(gc) * p.d + k0 + lk] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k < kc; k++) {\n"
        "            float il = sIL[k];\n"
        "            float x0 = sX[lid.y * 2u][k], x1 = sX[lid.y * 2u + 1u][k];\n"
        "            float y0 = sY[lid.x * 2u][k], y1 = sY[lid.x * 2u + 1u][k];\n"
        "            float t00 = (x0 - y0) * il, t01 = (x0 - y1) * il;\n"
        "            float t10 = (x1 - y0) * il, t11 = (x1 - y1) * il;\n"
        "            d00 = fma(t00, t00, d00); d01 = fma(t01, t01, d01);\n"
        "            d10 = fma(t10, t10, d10); d11 = fma(t11, t11, d11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float ds[4] = {d00, d01, d10, d11};\n"
        "    for (uint s = 0u; s < 4u; s++) {\n"
        "        uint r = ra + (s >> 1u), c = ca + (s & 1u);\n"
        "        if (r >= p.r_end || c >= p.m) continue;\n"
        "        if (sym && r > c) continue;\n"
        "        float kv, pv;\n"
        "        if (sym && r == c) { kv = p.sf2 + p.sn2; pv = 0.0f; }\n"
        "        else if (want_psi) eval_k_psi(p.ktype, ds[s], p.sf2, p.rq_alpha, p.inv_2alpha, kv, pv);\n"
        "        else { kv = eval_k(p.ktype, ds[s], p.sf2, p.rq_alpha, p.inv_2alpha); pv = 0.0f; }\n"
        "        K_out[ulong(r - p.k_row_base) * p.m + c] = kv;\n"
        "        if (want_psi) Psi_out[ulong(r - p.k_row_base) * p.m + c] = pv;\n"
        "        if (sym && !up_only && mirror_sym && r < c) {\n"
        "            K_out[ulong(c - p.k_row_base) * p.m + r] = kv;\n"
        "            if (want_psi) Psi_out[ulong(c - p.k_row_base) * p.m + r] = pv;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gp_kernel_summary(device const float *K_out [[buffer(0)]],\n"
        "                              device const PrepState *st [[buffer(1)]],\n"
        "                              device float *summary_out [[buffer(2)]],\n"
        "                              constant PKern &p [[buffer(3)]],\n"
        "                              uint lid [[thread_index_in_threadgroup]],\n"
        "                              uint sgl [[thread_index_in_simdgroup]],\n"
        "                              uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_tr[8];\n"
        "    threadgroup float sg_mx[8];\n"
        "    if (lid < 8u) { sg_tr[lid] = float2(0.0f); sg_mx[lid] = -INFINITY; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint diag_n = min(p.n, p.m);\n"
        "    float2 tr = float2(0.0f);\n"
        "    float mx = -INFINITY;\n"
        "    if (st->err_flags == 0u) {\n"
        "        for (uint i = lid; i < diag_n; i += GP_RED_TG) {\n"
        "            float v = K_out[ulong(i) * p.m + i];\n"
        "            tr = df_add_f(tr, v);\n"
        "            if (v > mx) mx = v;\n"
        "        }\n"
        "    }\n"
        "    tr = df_simd_sum(tr);\n"
        "    mx = simd_max(mx);\n"
        "    if (sgl == 0u) { sg_tr[sgid] = tr; sg_mx[sgid] = mx; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 vt = (sgl < 8u) ? sg_tr[sgl] : float2(0.0f);\n"
        "        float vm = (sgl < 8u) ? sg_mx[sgl] : -INFINITY;\n"
        "        vt = df_simd_sum(vt);\n"
        "        vm = simd_max(vm);\n"
        "        if (sgl == 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
        "            summary_out[0] = (ef == 0u) ? (vt.x + vt.y) : 0.0f;\n"
        "            summary_out[1] = (ef == 0u && diag_n > 0u) ? vm : 0.0f;\n"
        "            summary_out[2] = 0.0f;\n"
        "            summary_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 1B: Zero-Materialization Flash-GP Kernel MVM ----\n"
        "// BM=64, BN=64, BK=16, BR=32, 128 threads (4 simdgroups), <16 KiB aliased TG SRAM (2x occupancy).\n"
        "kernel void gp_mvm_sgm_f32(\n"
        "    device const float *X_s [[buffer(0)]],\n"
        "    device const float *nx [[buffer(1)]],\n"
        "    device const float *V [[buffer(2)]],\n"
        "    device float *Y_out [[buffer(3)]],\n"
        "    constant PMvm &p [[buffer(4)]],\n"
        "    device const uint *stop_word [[buffer(5)]],\n"
        "    uint2 tg [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]],\n"
        "    ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (stop_word[0] != 0u) return;\n"
        "    constexpr uint BM=64, BN=64, BK=16, BR=32, LDA=20, LDB=68, KS=68, VS=20, THREADS=128;\n"
        "    uint r0 = p.r_start + tg.x * BM;\n"
        "    uint col_b = tg.y * BR;\n"
        "    if (r0 >= p.r_end || col_b >= p.r_cols) return;\n"
        "    // Total TG SRAM: 3968 floats = 15,872 B (< 16 KiB -> 2 TGs/core on G16!)\n"
        "    threadgroup float4 smem_v[992];\n"
        "    threadgroup float *smem = (threadgroup float *)smem_v;\n"
        "    threadgroup float *sA = smem;\n"
        "    threadgroup float *sB = smem + BM * LDA;\n"
        "    threadgroup float *sK = smem;\n"
        "    threadgroup float *sVj = smem + 32u * KS;\n"
        "    threadgroup float *sNx_i = smem + 3840u;\n"
        "    threadgroup float *sNx_j = smem + 3904u;\n"
        "    if (tid < BM) sNx_i[tid] = (r0 + tid < p.r_end) ? nx[r0 + tid] : 0.0f;\n"
        "    uint sg_r = (sg >> 1u) * 32u, sg_c = (sg & 1u) * 32u;\n"
        "    uint kv_r = sg * 8u;\n"
        "    uint br_active = min(BR, p.r_cols - col_b);\n"
        "    simdgroup_matrix<float,8,8> yt0(0), yt1(0), yt2(0), yt3(0);\n"
        "    simdgroup_matrix<float,8,8> yb0(0), yb1(0), yb2(0), yb3(0);\n"
        "    auto load_vj16 = [&](uint j0, uint c_off) {\n"
        "        uint c_lim = (br_active > c_off) ? min(16u, br_active - c_off) : 0u;\n"
        "        for (uint v = 0u; v < 2u; v++) {\n"
        "            uint idx = tid + v * THREADS;\n"
        "            uint vr = idx >> 2u, vc = (idx & 3u) << 2u;\n"
        "            float4 fv = ld_f4(V, j0 + vr, p.n, col_b + c_off + vc, p.r_cols, p.r_cols);\n"
        "            sVj[vr * VS + vc + 0u] = (vc + 0u < c_lim) ? fv.x : 0.0f;\n"
        "            sVj[vr * VS + vc + 1u] = (vc + 1u < c_lim) ? fv.y : 0.0f;\n"
        "            sVj[vr * VS + vc + 2u] = (vc + 2u < c_lim) ? fv.z : 0.0f;\n"
        "            sVj[vr * VS + vc + 3u] = (vc + 3u < c_lim) ? fv.w : 0.0f;\n"
        "        }\n"
        "    };\n"
        "    for (uint j0 = 0u; j0 < p.n; j0 += BN) {\n"
        "        simdgroup_matrix<float,8,8> s0_0(0), s0_1(0), s0_2(0), s0_3(0);\n"
        "        simdgroup_matrix<float,8,8> s1_0(0), s1_1(0), s1_2(0), s1_3(0);\n"
        "        simdgroup_matrix<float,8,8> s2_0(0), s2_1(0), s2_2(0), s2_3(0);\n"
        "        simdgroup_matrix<float,8,8> s3_0(0), s3_1(0), s3_2(0), s3_3(0);\n"
        "        for (uint k0 = 0u; k0 < p.d; k0 += BK) {\n"
        "            for (uint v = 0u; v < 2u; v++) {\n"
        "                uint idx = tid + v * THREADS;\n"
        "                uint ar = idx >> 2u, aq = (idx & 3u) << 2u;\n"
        "                float4 fa = ld_f4(X_s, r0 + ar, p.r_end, k0 + aq, p.d, p.d);\n"
        "                sA[ar * LDA + aq + 0u] = fa.x; sA[ar * LDA + aq + 1u] = fa.y;\n"
        "                sA[ar * LDA + aq + 2u] = fa.z; sA[ar * LDA + aq + 3u] = fa.w;\n"
        "                float4 fb = ld_f4(X_s, j0 + ar, p.n, k0 + aq, p.d, p.d);\n"
        "                sB[(aq + 0u) * LDB + ar] = fb.x; sB[(aq + 1u) * LDB + ar] = fb.y;\n"
        "                sB[(aq + 2u) * LDB + ar] = fb.z; sB[(aq + 3u) * LDB + ar] = fb.w;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            threadgroup float *as = sA + sg_r * LDA;\n"
        "            threadgroup float *bs = sB + sg_c;\n"
        "            simdgroup_matrix<float,8,8> a0, a1, a2, a3, b0, b1;\n"
        "            simdgroup_load(a0, as + 0*LDA, LDA); simdgroup_load(a1, as + 8*LDA, LDA);\n"
        "            simdgroup_load(a2, as + 16*LDA, LDA); simdgroup_load(a3, as + 24*LDA, LDA);\n"
        "            for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                simdgroup_load(b0, bs + kk*LDB, LDB);\n"
        "                simdgroup_load(b1, bs + kk*LDB + 8, LDB);\n"
        "                simdgroup_multiply_accumulate(s0_0, a0, b0, s0_0); simdgroup_multiply_accumulate(s1_0, a1, b0, s1_0);\n"
        "                simdgroup_multiply_accumulate(s2_0, a2, b0, s2_0); simdgroup_multiply_accumulate(s3_0, a3, b0, s3_0);\n"
        "                simdgroup_load(b0, bs + kk*LDB + 16, LDB);\n"
        "                simdgroup_multiply_accumulate(s0_1, a0, b1, s0_1); simdgroup_multiply_accumulate(s1_1, a1, b1, s1_1);\n"
        "                simdgroup_multiply_accumulate(s2_1, a2, b1, s2_1); simdgroup_multiply_accumulate(s3_1, a3, b1, s3_1);\n"
        "                simdgroup_load(b1, bs + kk*LDB + 24, LDB);\n"
        "                simdgroup_multiply_accumulate(s0_2, a0, b0, s0_2); simdgroup_multiply_accumulate(s1_2, a1, b0, s1_2);\n"
        "                simdgroup_multiply_accumulate(s2_2, a2, b0, s2_2); simdgroup_multiply_accumulate(s3_2, a3, b0, s3_2);\n"
        "                simdgroup_multiply_accumulate(s0_3, a0, b1, s0_3); simdgroup_multiply_accumulate(s1_3, a1, b1, s1_3);\n"
        "                simdgroup_multiply_accumulate(s2_3, a2, b1, s2_3); simdgroup_multiply_accumulate(s3_3, a3, b1, s3_3);\n"
        "                if (kk == 0u) {\n"
        "                    simdgroup_load(a0, as + 0*LDA + 8, LDA); simdgroup_load(a1, as + 8*LDA + 8, LDA);\n"
        "                    simdgroup_load(a2, as + 16*LDA + 8, LDA); simdgroup_load(a3, as + 24*LDA + 8, LDA);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid < BN) sNx_j[tid] = (j0 + tid < p.n) ? nx[j0 + tid] : 0.0f;\n"
        "        load_vj16(j0, 0u);\n"
        "        if (sg_r == 0u) {\n"
        "            simdgroup_store(s0_0, sK + 0*KS + sg_c + 0, KS); simdgroup_store(s0_1, sK + 0*KS + sg_c + 8, KS);\n"
        "            simdgroup_store(s0_2, sK + 0*KS + sg_c + 16, KS); simdgroup_store(s0_3, sK + 0*KS + sg_c + 24, KS);\n"
        "            simdgroup_store(s1_0, sK + 8*KS + sg_c + 0, KS); simdgroup_store(s1_1, sK + 8*KS + sg_c + 8, KS);\n"
        "            simdgroup_store(s1_2, sK + 8*KS + sg_c + 16, KS); simdgroup_store(s1_3, sK + 8*KS + sg_c + 24, KS);\n"
        "            simdgroup_store(s2_0, sK + 16*KS + sg_c + 0, KS); simdgroup_store(s2_1, sK + 16*KS + sg_c + 8, KS);\n"
        "            simdgroup_store(s2_2, sK + 16*KS + sg_c + 16, KS); simdgroup_store(s2_3, sK + 16*KS + sg_c + 24, KS);\n"
        "            simdgroup_store(s3_0, sK + 24*KS + sg_c + 0, KS); simdgroup_store(s3_1, sK + 24*KS + sg_c + 8, KS);\n"
        "            simdgroup_store(s3_2, sK + 24*KS + sg_c + 16, KS); simdgroup_store(s3_3, sK + 24*KS + sg_c + 24, KS);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint e = tid; e < 32u * BN; e += THREADS) {\n"
        "            uint lr = e >> 6u, lc = e & 63u;\n"
        "            uint gr = r0 + lr, gc = j0 + lc;\n"
        "            float kv = 0.0f;\n"
        "            if (gr < p.r_end && gc < p.n) {\n"
        "                if (gr == gc) kv = p.sf2 + p.sn2;\n"
        "                else {\n"
        "                    float r2 = fma(-2.0f, sK[lr * KS + lc], sNx_i[lr] + sNx_j[lc]);\n"
        "                    kv = eval_k(p.ktype, r2, p.sf2, p.rq_alpha, p.inv_2alpha);\n"
        "                }\n"
        "            }\n"
        "            sK[lr * KS + lc] = kv;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        {\n"
        "            simdgroup_matrix<float,8,8> km, v0, v1;\n"
        "            for (uint kk = 0u; kk < BN; kk += 8u) {\n"
        "                simdgroup_load(km, sK + kv_r * KS + kk, KS);\n"
        "                simdgroup_load(v0, sVj + kk * VS + 0, VS);\n"
        "                simdgroup_multiply_accumulate(yt0, km, v0, yt0);\n"
        "                if (br_active > 8u) {\n"
        "                    simdgroup_load(v1, sVj + kk * VS + 8, VS);\n"
        "                    simdgroup_multiply_accumulate(yt1, km, v1, yt1);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (br_active > 16u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            load_vj16(j0, 16u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            simdgroup_matrix<float,8,8> km, v0, v1;\n"
        "            for (uint kk = 0u; kk < BN; kk += 8u) {\n"
        "                simdgroup_load(km, sK + kv_r * KS + kk, KS);\n"
        "                simdgroup_load(v0, sVj + kk * VS + 0, VS);\n"
        "                simdgroup_multiply_accumulate(yt2, km, v0, yt2);\n"
        "                if (br_active > 24u) {\n"
        "                    simdgroup_load(v1, sVj + kk * VS + 8, VS);\n"
        "                    simdgroup_multiply_accumulate(yt3, km, v1, yt3);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Bottom 32x64 of K (reuses whichever 16-col half of sVj is resident!)\n"
        "        if (sg_r == 32u) {\n"
        "            simdgroup_store(s0_0, sK + 0*KS + sg_c + 0, KS); simdgroup_store(s0_1, sK + 0*KS + sg_c + 8, KS);\n"
        "            simdgroup_store(s0_2, sK + 0*KS + sg_c + 16, KS); simdgroup_store(s0_3, sK + 0*KS + sg_c + 24, KS);\n"
        "            simdgroup_store(s1_0, sK + 8*KS + sg_c + 0, KS); simdgroup_store(s1_1, sK + 8*KS + sg_c + 8, KS);\n"
        "            simdgroup_store(s1_2, sK + 8*KS + sg_c + 16, KS); simdgroup_store(s1_3, sK + 8*KS + sg_c + 24, KS);\n"
        "            simdgroup_store(s2_0, sK + 16*KS + sg_c + 0, KS); simdgroup_store(s2_1, sK + 16*KS + sg_c + 8, KS);\n"
        "            simdgroup_store(s2_2, sK + 16*KS + sg_c + 16, KS); simdgroup_store(s2_3, sK + 16*KS + sg_c + 24, KS);\n"
        "            simdgroup_store(s3_0, sK + 24*KS + sg_c + 0, KS); simdgroup_store(s3_1, sK + 24*KS + sg_c + 8, KS);\n"
        "            simdgroup_store(s3_2, sK + 24*KS + sg_c + 16, KS); simdgroup_store(s3_3, sK + 24*KS + sg_c + 24, KS);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint e = tid; e < 32u * BN; e += THREADS) {\n"
        "            uint lr = e >> 6u, lc = e & 63u;\n"
        "            uint gr = r0 + 32u + lr, gc = j0 + lc;\n"
        "            float kv = 0.0f;\n"
        "            if (gr < p.r_end && gc < p.n) {\n"
        "                if (gr == gc) kv = p.sf2 + p.sn2;\n"
        "                else {\n"
        "                    float r2 = fma(-2.0f, sK[lr * KS + lc], sNx_i[32u + lr] + sNx_j[lc]);\n"
        "                    kv = eval_k(p.ktype, r2, p.sf2, p.rq_alpha, p.inv_2alpha);\n"
        "                }\n"
        "            }\n"
        "            sK[lr * KS + lc] = kv;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (br_active > 16u) {\n"
        "            // sVj currently holds cols [16..32) -> accumulate yb2/yb3 first, then reload [0..16)\n"
        "            simdgroup_matrix<float,8,8> km, v0, v1;\n"
        "            for (uint kk = 0u; kk < BN; kk += 8u) {\n"
        "                simdgroup_load(km, sK + kv_r * KS + kk, KS);\n"
        "                simdgroup_load(v0, sVj + kk * VS + 0, VS);\n"
        "                simdgroup_multiply_accumulate(yb2, km, v0, yb2);\n"
        "                if (br_active > 24u) {\n"
        "                    simdgroup_load(v1, sVj + kk * VS + 8, VS);\n"
        "                    simdgroup_multiply_accumulate(yb3, km, v1, yb3);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            load_vj16(j0, 0u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        {\n"
        "            simdgroup_matrix<float,8,8> km, v0, v1;\n"
        "            for (uint kk = 0u; kk < BN; kk += 8u) {\n"
        "                simdgroup_load(km, sK + kv_r * KS + kk, KS);\n"
        "                simdgroup_load(v0, sVj + kk * VS + 0, VS);\n"
        "                simdgroup_multiply_accumulate(yb0, km, v0, yb0);\n"
        "                if (br_active > 8u) {\n"
        "                    simdgroup_load(v1, sVj + kk * VS + 8, VS);\n"
        "                    simdgroup_multiply_accumulate(yb1, km, v1, yb1);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Store Y cols [0..16)\n"
        "    simdgroup_store(yt0, smem + kv_r * VS + 0, VS);\n"
        "    if (br_active > 8u) simdgroup_store(yt1, smem + kv_r * VS + 8, VS);\n"
        "    simdgroup_store(yb0, smem + (32u + kv_r) * VS + 0, VS);\n"
        "    if (br_active > 8u) simdgroup_store(yb1, smem + (32u + kv_r) * VS + 8, VS);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint c0_lim = min(16u, br_active);\n"
        "    for (uint e = tid; e < BM * 16u; e += THREADS) {\n"
        "        uint lr = e >> 4u, lc = e & 15u;\n"
        "        if (r0 + lr < p.r_end && lc < c0_lim) {\n"
        "            Y_out[ulong(r0 + lr) * p.r_cols + col_b + lc] = smem[lr * VS + lc];\n"
        "        }\n"
        "    }\n"
        "    if (br_active > 16u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        simdgroup_store(yt2, smem + kv_r * VS + 0, VS);\n"
        "        if (br_active > 24u) simdgroup_store(yt3, smem + kv_r * VS + 8, VS);\n"
        "        simdgroup_store(yb2, smem + (32u + kv_r) * VS + 0, VS);\n"
        "        if (br_active > 24u) simdgroup_store(yb3, smem + (32u + kv_r) * VS + 8, VS);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint c1_lim = br_active - 16u;\n"
        "        for (uint e = tid; e < BM * 16u; e += THREADS) {\n"
        "            uint lr = e >> 4u, lc = e & 15u;\n"
        "            if (r0 + lr < p.r_end && lc < c1_lim) {\n"
        "                Y_out[ulong(r0 + lr) * p.r_cols + col_b + 16u + lc] = smem[lr * VS + lc];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gp_mvm_direct_f32(\n"
        "    device const float *X [[buffer(0)]],\n"
        "    device const float *inv_ls [[buffer(1)]],\n"
        "    device const float *V [[buffer(2)]],\n"
        "    device float *Y_out [[buffer(3)]],\n"
        "    constant PMvm &p [[buffer(4)]],\n"
        "    device const uint *stop_word [[buffer(5)]],\n"
        "    uint2 tg [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (stop_word[0] != 0u) return;\n"
        "    uint r0 = p.r_start + tg.x * 64u;\n"
        "    uint col_b = tg.y * 16u;\n"
        "    uint row = r0 + tid;\n"
        "    if (r0 >= p.r_end || col_b >= p.r_cols) return;\n"
        "    uint br = min(16u, p.r_cols - col_b);\n"
        "    threadgroup float sXj[64][17];\n"
        "    threadgroup float sVj[64][17];\n"
        "    float acc[16];\n"
        "    for (uint c = 0u; c < 16u; c++) acc[c] = 0.0f;\n"
        "    for (uint j0 = 0u; j0 < p.n; j0 += 64u) {\n"
        "        uint jn = min(64u, p.n - j0);\n"
        "        // Load Vj [64 x br]\n"
        "        for (uint c = 0u; c < br; c++) {\n"
        "            sVj[tid][c] = (tid < jn) ? V[ulong(j0 + tid) * p.r_cols + col_b + c] : 0.0f;\n"
        "        }\n"
        "        // Compute pairwise distances for this row against jn columns in k0 chunks\n"
        "        float r2s[64];\n"
        "        for (uint jj = 0u; jj < 64u; jj++) r2s[jj] = 0.0f;\n"
        "        for (uint k0 = 0u; k0 < p.d; k0 += 16u) {\n"
        "            uint kc = min(16u, p.d - k0);\n"
        "            for (uint lk = 0u; lk < kc; lk++) {\n"
        "                sXj[tid][lk] = (tid < jn) ? X[ulong(j0 + tid) * p.d + k0 + lk] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (row < p.r_end) {\n"
        "                for (uint lk = 0u; lk < kc; lk++) {\n"
        "                    float xr = X[ulong(row) * p.d + k0 + lk];\n"
        "                    float il = inv_ls[k0 + lk];\n"
        "                    for (uint jj = 0u; jj < jn; jj++) {\n"
        "                        float df = (xr - sXj[jj][lk]) * il;\n"
        "                        r2s[jj] = fma(df, df, r2s[jj]);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (row < p.r_end) {\n"
        "            for (uint jj = 0u; jj < jn; jj++) {\n"
        "                uint gc = j0 + jj;\n"
        "                float kv = (row == gc) ? (p.sf2 + p.sn2)\n"
        "                                       : eval_k(p.ktype, r2s[jj], p.sf2, p.rq_alpha, p.inv_2alpha);\n"
        "                for (uint c = 0u; c < br; c++) acc[c] = fma(kv, sVj[jj][c], acc[c]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (row < p.r_end) {\n"
        "        for (uint c = 0u; c < br; c++) {\n"
        "            Y_out[ulong(row) * p.r_cols + col_b + c] = acc[c];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gp_mvm_summary(device const float *Y_out [[buffer(0)]],\n"
        "                           device const PrepState *st [[buffer(1)]],\n"
        "                           device float *summary_out [[buffer(2)]],\n"
        "                           constant uint &tot [[buffer(3)]],\n"
        "                           uint lid [[thread_index_in_threadgroup]],\n"
        "                           uint sgl [[thread_index_in_simdgroup]],\n"
        "                           uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 acc = float2(0.0f);\n"
        "    if (st->err_flags == 0u) {\n"
        "        for (uint i = lid; i < tot; i += GP_RED_TG) {\n"
        "            float v = Y_out[i];\n"
        "            acc = df_add_f(acc, v * v);\n"
        "        }\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
        "            summary_out[0] = (ef == 0u) ? (v.x + v.y) : 0.0f;\n"
        "            summary_out[1] = 0.0f;\n"
        "            summary_out[2] = 0.0f;\n"
        "            summary_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n";

    static const char *src_part2 =
        "// ---- Pillar 2: Blocked Cholesky, Triangular Solves, LML & Analytic Gradients ----\n"
        "// 64x64 lower Cholesky diagonal panel in TG SRAM (64 threads).\n"
        "kernel void gp_potf2_panel(device float *A [[buffer(0)]],\n"
        "                           device PrepState *st [[buffer(1)]],\n"
        "                           constant PPanel &P [[buffer(2)]],\n"
        "                           uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup float sm[64 * 68];\n"
        "    threadgroup uint bad_flag;\n"
        "    const uint jb = P.jb, k0 = P.k_off, lda = P.lda;\n"
        "    if (lid == 0u) bad_flag = 0u;\n"
        "    for (uint r = 0u; r < jb; r++) {\n"
        "        if (lid < jb) {\n"
        "            float v = A[ulong(k0 + r) * lda + (k0 + lid)];\n"
        "            sm[r * 68u + lid] = (lid <= r) ? v : 0.0f;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint j = 0u; j < jb; j++) {\n"
        "        if (lid == 0u) {\n"
        "            float diag = sm[j * 68u + j];\n"
        "            if (is_nf_f(diag) != 0u) {\n"
        "                st->err_flags |= 1u; bad_flag = 1u;\n"
        "            } else if (diag <= 0.0f) {\n"
        "                st->err_flags |= 2u; st->spd_fail = k0 + j + 1u; bad_flag = 1u;\n"
        "            } else {\n"
        "                sm[j * 68u + j] = precise::sqrt(diag);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (bad_flag != 0u) return;\n"
        "        float inv_d = 1.0f / sm[j * 68u + j];\n"
        "        if (lid > j && lid < jb) {\n"
        "            sm[lid * 68u + j] *= inv_d;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid > j && lid < jb) {\n"
        "            float lj = sm[lid * 68u + j];\n"
        "            for (uint c = j + 1u; c <= lid; c++) {\n"
        "                sm[lid * 68u + c] = fma(-lj, sm[c * 68u + j], sm[lid * 68u + c]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint r = 0u; r < jb; r++) {\n"
        "        if (lid < jb) {\n"
        "            A[ulong(k0 + r) * lda + (k0 + lid)] = sm[r * 68u + lid];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Right lower-transpose TRSM: B[m x jb] = B * L_kk^{-T}, 128 threads/TG, 16 KiB sL.\n"
        "kernel void gp_trsm_right_lt(device const float *L [[buffer(0)]],\n"
        "                             device float *B [[buffer(1)]],\n"
        "                             device const PrepState *st [[buffer(2)]],\n"
        "                             constant PPanel &P [[buffer(3)]],\n"
        "                             uint tg [[threadgroup_position_in_grid]],\n"
        "                             uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup float sL[64 * 64];\n"
        "    const uint jb = P.jb, k0 = P.k_off, lda = P.lda;\n"
        "    for (uint e = lid; e < jb * jb; e += 128u) {\n"
        "        uint r = e / jb, c = e - r * jb;\n"
        "        sL[r * 64u + c] = L[ulong(k0 + r) * lda + (k0 + c)];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint row = k0 + jb + tg * 128u + lid;\n"
        "    if (row >= P.n) return;\n"
        "    device float *br = B + ulong(row) * lda + k0;\n"
        "    float reg[64];\n"
        "    for (uint c = 0u; c < jb; c++) reg[c] = br[c];\n"
        "    for (uint c = 0u; c < jb; c++) {\n"
        "        float s = reg[c];\n"
        "        threadgroup const float *slc = sL + c * 64u;\n"
        "        for (uint k = 0u; k < c; k++) s = fma(-reg[k], slc[k], s);\n"
        "        reg[c] = s / slc[c];\n"
        "    }\n"
        "    for (uint c = 0u; c < jb; c++) br[c] = reg[c];\n"
        "}\n"
        "\n"
        "// Left lower (or lower-transpose) TRSM on panel [jb x cols], 128 threads/TG, 16 KiB sL.\n"
        "kernel void gp_trsm_left_panel(device const float *L [[buffer(0)]],\n"
        "                               device float *B [[buffer(1)]],\n"
        "                               device const PrepState *st [[buffer(2)]],\n"
        "                               constant PPanel &P [[buffer(3)]],\n"
        "                               uint tg [[threadgroup_position_in_grid]],\n"
        "                               uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup float sL[64 * 64];\n"
        "    const uint jb = P.jb, k0 = P.k_off, lda = P.lda, ldb = P.ldb;\n"
        "    for (uint e = lid; e < jb * jb; e += 128u) {\n"
        "        uint r = e / jb, c = e - r * jb;\n"
        "        sL[r * 64u + c] = L[ulong(k0 + r) * lda + (k0 + c)];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint col = tg * 128u + lid;\n"
        "    if (col >= P.m) return;\n"
        "    float reg[64];\n"
        "    for (uint r = 0u; r < jb; r++) reg[r] = B[ulong(k0 + r) * ldb + col];\n"
        "    if (P.trans == 0u) {\n"
        "        for (uint r = 0u; r < jb; r++) {\n"
        "            float s = reg[r];\n"
        "            threadgroup const float *slr = sL + r * 64u;\n"
        "            for (uint k = 0u; k < r; k++) s = fma(-slr[k], reg[k], s);\n"
        "            reg[r] = s / slr[r];\n"
        "        }\n"
        "    } else {\n"
        "        for (int r = int(jb) - 1; r >= 0; r--) {\n"
        "            float s = reg[r];\n"
        "            for (uint k = uint(r) + 1u; k < jb; k++) s = fma(-sL[k * 64u + uint(r)], reg[k], s);\n"
        "            reg[r] = s / sL[uint(r) * 64u + uint(r)];\n"
        "        }\n"
        "    }\n"
        "    for (uint r = 0u; r < jb; r++) B[ulong(k0 + r) * ldb + col] = reg[r];\n"
        "}\n"
        "\n"
        "// Trailing vector update for blocked TRSV (nrhs == 1): B[rows] -= L * B_panel.\n"
        "kernel void gp_trsv_update(device const float *L [[buffer(0)]],\n"
        "                           device float *B [[buffer(1)]],\n"
        "                           device const PrepState *st [[buffer(2)]],\n"
        "                           constant PPanel &P [[buffer(3)]],\n"
        "                           uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint jb = P.jb, k0 = P.k_off, lda = P.lda;\n"
        "    if (P.trans == 0u) {\n"
        "        uint row = k0 + jb + gid;\n"
        "        if (row >= P.n) return;\n"
        "        device const float *lr = L + ulong(row) * lda + k0;\n"
        "        float s = B[row];\n"
        "        for (uint k = 0u; k < jb; k++) s = fma(-lr[k], B[k0 + k], s);\n"
        "        B[row] = s;\n"
        "    } else {\n"
        "        uint row = gid;\n"
        "        if (row >= k0) return;\n"
        "        float s = B[row];\n"
        "        for (uint k = 0u; k < jb; k++) s = fma(-L[ulong(k0 + k) * lda + row], B[k0 + k], s);\n"
        "        B[row] = s;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gp_zero_upper_tri(device float *L [[buffer(0)]],\n"
        "                              device const PrepState *st [[buffer(1)]],\n"
        "                              constant uint &n [[buffer(2)]],\n"
        "                              uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    if (gid.y < n && gid.x < n && gid.x > gid.y) L[ulong(gid.y) * n + gid.x] = 0.0f;\n"
        "}\n"
        "kernel void gp_set_identity(device float *A [[buffer(0)]],\n"
        "                            device const PrepState *st [[buffer(1)]],\n"
        "                            constant uint &n [[buffer(2)]],\n"
        "                            uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    if (gid.y < n && gid.x < n) A[ulong(gid.y) * n + gid.x] = (gid.y == gid.x) ? 1.0f : 0.0f;\n"
        "}\n"
        "kernel void gp_copy_f32(device const float *src [[buffer(0)]],\n"
        "                        device float *dst [[buffer(1)]],\n"
        "                        device const PrepState *st [[buffer(2)]],\n"
        "                        constant uint &n [[buffer(3)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags == 0u && gid < n) dst[gid] = src[gid];\n"
        "}\n"
        "\n"
        "// 48-bit Knuth TwoSum reduction for Exact GP LML & ||alpha||^2.\n"
        "kernel void gp_fit_lml_part(device const float *L [[buffer(0)]],\n"
        "                            device const float *y [[buffer(1)]],\n"
        "                            device const float *alpha [[buffer(2)]],\n"
        "                            device float2 *part [[buffer(3)]], // [ng * 3]: quad, logdet, alpha2\n"
        "                            device atomic_uint *err [[buffer(4)]],\n"
        "                            constant uint2 &n_ng [[buffer(5)]],\n"
        "                            uint tg [[threadgroup_position_in_grid]],\n"
        "                            uint lid [[thread_index_in_threadgroup]],\n"
        "                            uint sgl [[thread_index_in_simdgroup]],\n"
        "                            uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_q[8], sg_l[8], sg_a[8];\n"
        "    if (lid < 8u) { sg_q[lid] = float2(0.0f); sg_l[lid] = float2(0.0f); sg_a[lid] = float2(0.0f); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint n = n_ng.x, ng = n_ng.y;\n"
        "    float2 q = float2(0.0f), ld = float2(0.0f), a2 = float2(0.0f);\n"
        "    if (atomic_load_explicit(err, memory_order_relaxed) == 0u) {\n"
        "        for (uint i = tg * GP_RED_TG + lid; i < n; i += ng * GP_RED_TG) {\n"
        "            float yi = y[i], ai = alpha[i], di = L[ulong(i) * n + i];\n"
        "            if (is_nf_f(ai) != 0u || is_nf_f(di) != 0u) {\n"
        "                atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "            } else {\n"
        "                q = df_add_f(q, yi * ai);\n"
        "                ld = df_add_f(ld, gp_log(di));\n"
        "                a2 = df_add_f(a2, ai * ai);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    q = df_simd_sum(q); ld = df_simd_sum(ld); a2 = df_simd_sum(a2);\n"
        "    if (sgl == 0u) { sg_q[sgid] = q; sg_l[sgid] = ld; sg_a[sgid] = a2; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 vq = (sgl < 8u) ? sg_q[sgl] : float2(0.0f);\n"
        "        float2 vl = (sgl < 8u) ? sg_l[sgl] : float2(0.0f);\n"
        "        float2 va = (sgl < 8u) ? sg_a[sgl] : float2(0.0f);\n"
        "        vq = df_simd_sum(vq); vl = df_simd_sum(vl); va = df_simd_sum(va);\n"
        "        if (sgl == 0u) { part[tg * 3u + 0u] = vq; part[tg * 3u + 1u] = vl; part[tg * 3u + 2u] = va; }\n"
        "    }\n"
        "}\n"
        "kernel void gp_fit_lml_fin(device const float2 *part [[buffer(0)]],\n"
        "                           device PrepState *st [[buffer(1)]],\n"
        "                           device float *summary_out [[buffer(2)]],\n"
        "                           constant uint3 &n_ng_has [[buffer(3)]],\n"
        "                           uint lid [[thread_index_in_threadgroup]],\n"
        "                           uint sgl [[thread_index_in_simdgroup]],\n"
        "                           uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_q[8], sg_l[8], sg_a[8];\n"
        "    if (lid < 8u) { sg_q[lid] = float2(0.0f); sg_l[lid] = float2(0.0f); sg_a[lid] = float2(0.0f); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint n = n_ng_has.x, ng = n_ng_has.y, has_sum = n_ng_has.z;\n"
        "    float2 q = float2(0.0f), ld = float2(0.0f), a2 = float2(0.0f);\n"
        "    for (uint i = lid; i < ng; i += GP_RED_TG) {\n"
        "        q = df_add(q, part[i * 3u + 0u]);\n"
        "        ld = df_add(ld, part[i * 3u + 1u]);\n"
        "        a2 = df_add(a2, part[i * 3u + 2u]);\n"
        "    }\n"
        "    q = df_simd_sum(q); ld = df_simd_sum(ld); a2 = df_simd_sum(a2);\n"
        "    if (sgl == 0u) { sg_q[sgid] = q; sg_l[sgid] = ld; sg_a[sgid] = a2; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 vq = (sgl < 8u) ? sg_q[sgl] : float2(0.0f);\n"
        "        float2 vl = (sgl < 8u) ? sg_l[sgl] : float2(0.0f);\n"
        "        float2 va = (sgl < 8u) ? sg_a[sgl] : float2(0.0f);\n"
        "        vq = df_simd_sum(vq); vl = df_simd_sum(vl); va = df_simd_sum(va);\n"
        "        if (sgl == 0u) {\n"
        "            float2 c_term = df_mul(df_mul_f(df_from_u32(n), -0.5f), float2(GP_LOG_2PI_HI, GP_LOG_2PI_LO));\n"
        "            float2 lml = df_add(df_add(df_mul_f(vq, -0.5f), df_mul_f(vl, -1.0f)), c_term);\n"
        "            if (st->err_flags == 0u && (is_nf_f(lml.x) != 0u || is_nf_f(lml.y) != 0u ||\n"
        "                is_nf_f(vq.x) != 0u || is_nf_f(vl.x) != 0u || is_nf_f(va.x) != 0u)) {\n"
        "                st->err_flags |= 1u;\n"
        "            }\n"
        "            st->s0_hi = lml.x; st->s0_lo = lml.y;\n"
        "            st->s1_hi = vq.x;  st->s1_lo = vq.y;\n"
        "            st->s2_hi = vl.x;  st->s2_lo = vl.y;\n"
        "            st->s3_hi = va.x;  st->s3_lo = va.y;\n"
        "            if (has_sum != 0u) {\n"
        "                uint ef = st->err_flags;\n"
        "                float code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
        "                summary_out[0] = (ef == 0u) ? (lml.x + lml.y) : 0.0f;\n"
        "                summary_out[1] = (ef == 0u) ? (vq.x + vq.y) : 0.0f;\n"
        "                summary_out[2] = (ef == 0u) ? (vl.x + vl.y) : 0.0f;\n"
        "                summary_out[3] = code;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Form G[i,j] = (alpha_i*alpha_j - Kinv_ij) * Psi_ij (in-place in Psi) + row sums g_row[i] + tr(Kinv).\n"
        "kernel void gp_fit_form_g(device float *Psi [[buffer(0)]],\n"
        "                          device const float *Kinv [[buffer(1)]],\n"
        "                          device const float *alpha [[buffer(2)]],\n"
        "                          device float2 *g_row [[buffer(3)]],\n"
        "                          device float2 *tr_part [[buffer(4)]],\n"
        "                          device const PrepState *st [[buffer(5)]],\n"
        "                          constant uint &n [[buffer(6)]],\n"
        "                          uint tg [[threadgroup_position_in_grid]],\n"
        "                          uint lid [[thread_index_in_threadgroup]],\n"
        "                          uint sgl [[thread_index_in_simdgroup]],\n"
        "                          uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u || tg >= n) return;\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint r = tg;\n"
        "    float ar = alpha[r];\n"
        "    device float *pr = Psi + ulong(r) * n;\n"
        "    device const float *kr = Kinv + ulong(r) * n;\n"
        "    float2 rs = float2(0.0f);\n"
        "    for (uint c = lid; c < n; c += GP_RED_TG) {\n"
        "        float g = (r == c) ? 0.0f : (fma(ar, alpha[c], -kr[c]) * pr[c]);\n"
        "        pr[c] = g;\n"
        "        rs = df_add_f(rs, g);\n"
        "    }\n"
        "    rs = df_simd_sum(rs);\n"
        "    if (sgl == 0u) sg_buf[sgid] = rs;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            g_row[r] = v;\n"
        "            tr_part[r] = float2(kr[r], 0.0f);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void gp_fit_grad_sfsn(device const float2 *tr_part [[buffer(0)]],\n"
        "                             device PrepState *st [[buffer(1)]],\n"
        "                             device float *grad_out [[buffer(2)]],\n"
        "                             constant uint &n [[buffer(3)]],\n"
        "                             constant float &sn2 [[buffer(4)]],\n"
        "                             uint lid [[thread_index_in_threadgroup]],\n"
        "                             uint sgl [[thread_index_in_simdgroup]],\n"
        "                             uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 tr = float2(0.0f);\n"
        "    for (uint i = lid; i < n; i += GP_RED_TG) tr = df_add(tr, tr_part[i]);\n"
        "    tr = df_simd_sum(tr);\n"
        "    if (sgl == 0u) sg_buf[sgid] = tr;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            float2 a2 = float2(st->s3_hi, st->s3_lo);\n"
        "            float2 quad = float2(st->s1_hi, st->s1_lo);\n"
        "            float2 gsn = df_mul_f(df_add(a2, df_mul_f(v, -1.0f)), sn2);\n"
        "            float2 gsf = df_add(df_add(quad, df_mul_f(df_from_u32(n), -1.0f)), df_mul_f(gsn, -1.0f));\n"
        "            float g0 = gsf.x + gsf.y;\n"
        "            float g1 = gsn.x + gsn.y;\n"
        "            grad_out[0] = g0;\n"
        "            grad_out[1] = g1;\n"
        "            if (is_nf_f(g0) != 0u || is_nf_f(g1) != 0u) st->err_flags |= 1u;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// Fast centered grad_ell[d] from H = G * X_s and g_row (1 TG per dim d).\n"
        "kernel void gp_fit_grad_ell_fast(device const float *X_s [[buffer(0)]],\n"
        "                                 device const float *H [[buffer(1)]],\n"
        "                                 device const float2 *g_row [[buffer(2)]],\n"
        "                                 device float *grad_out [[buffer(3)]],\n"
        "                                 device atomic_uint *st_u32 [[buffer(4)]],\n"
        "                                 constant uint2 &nd [[buffer(5)]],\n"
        "                                 uint tg [[threadgroup_position_in_grid]],\n"
        "                                 uint lid [[thread_index_in_threadgroup]],\n"
        "                                 uint sgl [[thread_index_in_simdgroup]],\n"
        "                                 uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    uint ef = atomic_load_explicit(&st_u32[0], memory_order_relaxed);\n"
        "    uint ud = atomic_load_explicit(&st_u32[1], memory_order_relaxed);\n"
        "    if (ef != 0u || ud != 0u || tg >= nd.y) return;\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint n = nd.x, d = nd.y, k = tg;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = lid; i < n; i += GP_RED_TG) {\n"
        "        float xv = X_s[ulong(i) * d + k];\n"
        "        float2 gr = g_row[i];\n"
        "        float2 term = df_mul_f(df_add(df_mul_f(gr, xv), float2(-H[ulong(i) * d + k], 0.0f)), xv);\n"
        "        acc = df_add(acc, term);\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            float g = v.x + v.y;\n"
        "            grad_out[2u + k] = g;\n"
        "            if (is_nf_f(g) != 0u) atomic_fetch_or_explicit(&st_u32[0], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// Direct cancellation-free grad_ell[d] = sum_{i < j} G[i,j] * ((X[i,d]-X[j,d])*inv_ls[d])^2.\n"
        "kernel void gp_fit_grad_ell_direct(device const float *G [[buffer(0)]],\n"
        "                                   device const float *X [[buffer(1)]],\n"
        "                                   device const float *inv_ls [[buffer(2)]],\n"
        "                                   device float *grad_out [[buffer(3)]],\n"
        "                                   device atomic_uint *st_u32 [[buffer(4)]],\n"
        "                                   constant uint3 &nd_gate [[buffer(5)]],\n"
        "                                   uint tg [[threadgroup_position_in_grid]],\n"
        "                                   uint lid [[thread_index_in_threadgroup]],\n"
        "                                   uint sgl [[thread_index_in_simdgroup]],\n"
        "                                   uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    uint ef = atomic_load_explicit(&st_u32[0], memory_order_relaxed);\n"
        "    uint ud = atomic_load_explicit(&st_u32[1], memory_order_relaxed);\n"
        "    if (ef != 0u || (nd_gate.z != 0u && ud == 0u) || tg >= nd_gate.y) return;\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint n = nd_gate.x, d = nd_gate.y, k = tg;\n"
        "    float il = inv_ls[k];\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = lid; i < n; i += GP_RED_TG) {\n"
        "        float xi = X[ulong(i) * d + k];\n"
        "        device const float *gi = G + ulong(i) * n;\n"
        "        for (uint j = i + 1u; j < n; j++) {\n"
        "            float df = (xi - X[ulong(j) * d + k]) * il;\n"
        "            acc = df_add_f(acc, gi[j] * (df * df));\n"
        "        }\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            float g = v.x + v.y;\n"
        "            grad_out[2u + k] = g;\n"
        "            if (is_nf_f(g) != 0u) atomic_fetch_or_explicit(&st_u32[0], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Exact & SGPR Predict Kernels ----\n"
        "kernel void gp_matvec_row(device const float *K [[buffer(0)]],\n"
        "                          device const float *vec [[buffer(1)]],\n"
        "                          device float *out [[buffer(2)]],\n"
        "                          device const PrepState *st [[buffer(3)]],\n"
        "                          constant uint2 &nm [[buffer(4)]],\n"
        "                          uint tg [[threadgroup_position_in_grid]],\n"
        "                          uint lid [[thread_index_in_threadgroup]],\n"
        "                          uint sgl [[thread_index_in_simdgroup]],\n"
        "                          uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u || tg >= nm.x) return;\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint cols = nm.y;\n"
        "    device const float *kr = K + ulong(tg) * cols;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint c = lid; c < cols; c += GP_RED_TG) acc = df_add_f(acc, kr[c] * vec[c]);\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) out[tg] = v.x + v.y;\n"
        "    }\n"
        "}\n"
        "kernel void gp_predict_var(device const float *V1 [[buffer(0)]],\n"
        "                           device const float *V2 [[buffer(1)]],\n"
        "                           device float *var_out [[buffer(2)]],\n"
        "                           device const PrepState *st [[buffer(3)]],\n"
        "                           constant uint4 &dims [[buffer(4)]], // x=n_rows(nt/m), y=n_test, z=is_sgpr\n"
        "                           constant float2 &sfsn [[buffer(5)]], // x=sf2, y=sn2_add\n"
        "                           uint tg [[threadgroup_position_in_grid]],\n"
        "                           uint lid [[thread_index_in_threadgroup]],\n"
        "                           uint sgl [[thread_index_in_simdgroup]],\n"
        "                           uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u || tg >= dims.y) return;\n"
        "    threadgroup float2 sg_a[8], sg_b[8];\n"
        "    if (lid < 8u) { sg_a[lid] = float2(0.0f); sg_b[lid] = float2(0.0f); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint nrows = dims.x, ntest = dims.y, is_sgpr = dims.z;\n"
        "    float2 n1 = float2(0.0f), n2 = float2(0.0f);\n"
        "    for (uint r = lid; r < nrows; r += GP_RED_TG) {\n"
        "        float a = V1[ulong(r) * ntest + tg];\n"
        "        n1 = df_add_f(n1, a * a);\n"
        "        if (is_sgpr != 0u) {\n"
        "            float b = V2[ulong(r) * ntest + tg];\n"
        "            n2 = df_add_f(n2, b * b);\n"
        "        }\n"
        "    }\n"
        "    n1 = df_simd_sum(n1); n2 = df_simd_sum(n2);\n"
        "    if (sgl == 0u) { sg_a[sgid] = n1; sg_b[sgid] = n2; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 va = (sgl < 8u) ? sg_a[sgl] : float2(0.0f);\n"
        "        float2 vb = (sgl < 8u) ? sg_b[sgl] : float2(0.0f);\n"
        "        va = df_simd_sum(va); vb = df_simd_sum(vb);\n"
        "        if (sgl == 0u) {\n"
        "            float2 vr = df_add(float2(sfsn.x, 0.0f), df_mul_f(va, -1.0f));\n"
        "            if (is_sgpr != 0u) vr = df_add(vr, vb);\n"
        "            float val = max(0.0f, vr.x + vr.y) + sfsn.y;\n"
        "            var_out[tg] = val;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void gp_sym_sub_clamp(device float *cov [[buffer(0)]],\n"
        "                             device const float *vtv [[buffer(1)]],\n"
        "                             device const PrepState *st [[buffer(2)]],\n"
        "                             constant uint &n [[buffer(3)]],\n"
        "                             uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    uint r = gid.y, c = gid.x;\n"
        "    if (r >= n || c >= n || r > c) return;\n"
        "    ulong ij = ulong(r) * n + c, ji = ulong(c) * n + r;\n"
        "    float v = cov[ij] - 0.5f * (vtv[ij] + vtv[ji]);\n"
        "    if (r == c && v < 0.0f) v = 0.0f;\n"
        "    cov[ij] = v; cov[ji] = v;\n"
        "}\n"
        "kernel void gp_predict_summary(device const float *mean [[buffer(0)]],\n"
        "                               device const float *var_b [[buffer(1)]],\n"
        "                               device const PrepState *st [[buffer(2)]],\n"
        "                               device float *summary_out [[buffer(3)]],\n"
        "                               constant uint2 &nt_hv [[buffer(4)]],\n"
        "                               uint lid [[thread_index_in_threadgroup]],\n"
        "                               uint sgl [[thread_index_in_simdgroup]],\n"
        "                               uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_m[8];\n"
        "    threadgroup float sg_lo[8], sg_hi[8];\n"
        "    if (lid < 8u) { sg_m[lid] = float2(0.0f); sg_lo[lid] = INFINITY; sg_hi[lid] = -INFINITY; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint nt = nt_hv.x, hv = nt_hv.y;\n"
        "    float2 m2 = float2(0.0f); float lo = INFINITY, hi = -INFINITY;\n"
        "    if (st->err_flags == 0u) {\n"
        "        for (uint i = lid; i < nt; i += GP_RED_TG) {\n"
        "            float mv = mean[i];\n"
        "            m2 = df_add_f(m2, mv * mv);\n"
        "            if (hv != 0u) {\n"
        "                float vv = var_b[i];\n"
        "                if (vv < lo) lo = vv;\n"
        "                if (vv > hi) hi = vv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    m2 = df_simd_sum(m2); lo = simd_min(lo); hi = simd_max(hi);\n"
        "    if (sgl == 0u) { sg_m[sgid] = m2; sg_lo[sgid] = lo; sg_hi[sgid] = hi; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 vm = (sgl < 8u) ? sg_m[sgl] : float2(0.0f);\n"
        "        float vlo = (sgl < 8u) ? sg_lo[sgl] : INFINITY;\n"
        "        float vhi = (sgl < 8u) ? sg_hi[sgl] : -INFINITY;\n"
        "        vm = df_simd_sum(vm); vlo = simd_min(vlo); vhi = simd_max(vhi);\n"
        "        if (sgl == 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
        "            summary_out[0] = (ef == 0u) ? precise::sqrt(max(0.0f, vm.x + vm.y)) : 0.0f;\n"
        "            summary_out[1] = (ef == 0u && hv != 0u) ? vlo : 0.0f;\n"
        "            summary_out[2] = (ef == 0u && hv != 0u) ? vhi : 0.0f;\n"
        "            summary_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 3: Scalable Inducing-Point SGPR (Titsias VFE / FITC) ----\n"
        "kernel void gp_sgpr_scale_rows(device float *B_tile [[buffer(0)]],\n"
        "                               device const float *y [[buffer(1)]],\n"
        "                               device float *y_sc [[buffer(2)]],\n"
        "                               device float2 *row_stats [[buffer(3)]], // [cur_n * 3]: yd, ldet, trq\n"
        "                               device const PrepState *st [[buffer(4)]],\n"
        "                               constant PSgpr &P [[buffer(5)]],\n"
        "                               uint tg [[threadgroup_position_in_grid]],\n"
        "                               uint lid [[thread_index_in_threadgroup]],\n"
        "                               uint sgl [[thread_index_in_simdgroup]],\n"
        "                               uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u || tg >= P.cur_n) return;\n"
        "    threadgroup float2 sg_q[8];\n"
        "    if (lid < 8u) sg_q[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float *br = B_tile + ulong(tg) * P.m;\n"
        "    float2 q = float2(0.0f);\n"
        "    for (uint c = lid; c < P.m; c += GP_RED_TG) {\n"
        "        float v = br[c];\n"
        "        q = df_add_f(q, v * v);\n"
        "    }\n"
        "    q = df_simd_sum(q);\n"
        "    if (sgl == 0u) sg_q[sgid] = q;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup float s_inv_sd;\n"
        "    if (sgid == 0u) {\n"
        "        float2 vq = (sgl < 8u) ? sg_q[sgl] : float2(0.0f);\n"
        "        vq = df_simd_sum(vq);\n"
        "        if (sgl == 0u) {\n"
        "            float qii = vq.x + vq.y;\n"
        "            float di = (P.is_fitc != 0u) ? (P.sn2 + max(0.0f, P.sf2 - qii)) : P.sn2;\n"
        "            float inv_sd = (P.is_fitc != 0u) ? (1.0f / precise::sqrt(di)) : P.inv_sn;\n"
        "            float ldet = (P.is_fitc != 0u) ? gp_log(di) : P.log_sn2;\n"
        "            float yr = y[P.r_start + tg];\n"
        "            float ysc = yr * inv_sd;\n"
        "            y_sc[tg] = ysc;\n"
        "            s_inv_sd = inv_sd;\n"
        "            row_stats[tg * 3u + 0u] = float2(ysc * ysc, 0.0f);\n"
        "            row_stats[tg * 3u + 1u] = float2(ldet, 0.0f);\n"
        "            row_stats[tg * 3u + 2u] = vq;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float isd = s_inv_sd;\n"
        "    for (uint c = lid; c < P.m; c += GP_RED_TG) br[c] *= isd;\n"
        "}\n"
        "kernel void gp_sgpr_accum_scalars(device const float2 *row_stats [[buffer(0)]],\n"
        "                                  device PrepState *st [[buffer(1)]],\n"
        "                                  constant uint &cur_n [[buffer(2)]],\n"
        "                                  uint lid [[thread_index_in_threadgroup]],\n"
        "                                  uint sgl [[thread_index_in_simdgroup]],\n"
        "                                  uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup float2 s0[8], s1[8], s2[8];\n"
        "    if (lid < 8u) { s0[lid] = float2(0.0f); s1[lid] = float2(0.0f); s2[lid] = float2(0.0f); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f);\n"
        "    for (uint i = lid; i < cur_n; i += GP_RED_TG) {\n"
        "        a0 = df_add(a0, row_stats[i * 3u + 0u]);\n"
        "        a1 = df_add(a1, row_stats[i * 3u + 1u]);\n"
        "        a2 = df_add(a2, row_stats[i * 3u + 2u]);\n"
        "    }\n"
        "    a0 = df_simd_sum(a0); a1 = df_simd_sum(a1); a2 = df_simd_sum(a2);\n"
        "    if (sgl == 0u) { s0[sgid] = a0; s1[sgid] = a1; s2[sgid] = a2; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v0 = (sgl < 8u) ? s0[sgl] : float2(0.0f);\n"
        "        float2 v1 = (sgl < 8u) ? s1[sgl] : float2(0.0f);\n"
        "        float2 v2 = (sgl < 8u) ? s2[sgl] : float2(0.0f);\n"
        "        v0 = df_simd_sum(v0); v1 = df_simd_sum(v1); v2 = df_simd_sum(v2);\n"
        "        if (sgl == 0u) {\n"
        "            float2 n0 = df_add(float2(st->s0_hi, st->s0_lo), v0);\n"
        "            float2 n1 = df_add(float2(st->s1_hi, st->s1_lo), v1);\n"
        "            float2 n2 = df_add(float2(st->s2_hi, st->s2_lo), v2);\n"
        "            st->s0_hi = n0.x; st->s0_lo = n0.y;\n"
        "            st->s1_hi = n1.x; st->s1_lo = n1.y;\n"
        "            st->s2_hi = n2.x; st->s2_lo = n2.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void gp_sgpr_accum_c(device const float *B_tile [[buffer(0)]],\n"
        "                            device const float *y_sc [[buffer(1)]],\n"
        "                            device float2 *c_acc [[buffer(2)]],\n"
        "                            device const PrepState *st [[buffer(3)]],\n"
        "                            constant uint2 &nm [[buffer(4)]],\n"
        "                            uint tg [[threadgroup_position_in_grid]],\n"
        "                            uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    uint cur_n = nm.x, m = nm.y;\n"
        "    uint col_base = tg * 32u;\n"
        "    if (col_base >= m) return;\n"
        "    threadgroup float2 s_acc[8][32];\n"
        "    uint lc = lid & 31u, lr = lid >> 5u;\n"
        "    uint col = col_base + lc;\n"
        "    float2 acc = float2(0.0f);\n"
        "    if (col < m) {\n"
        "        for (uint r = lr; r < cur_n; r += 8u) {\n"
        "            acc = df_add_f(acc, B_tile[ulong(r) * m + col] * y_sc[r]);\n"
        "        }\n"
        "    }\n"
        "    s_acc[lr][lc] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < 32u && col < m) {\n"
        "        float2 tot = s_acc[0][lid];\n"
        "        for (uint w = 1u; w < 8u; w++) tot = df_add(tot, s_acc[w][lid]);\n"
        "        c_acc[col] = df_add(c_acc[col], tot);\n"
        "    }\n"
        "}\n"
        "kernel void gp_sgpr_finalize_a(device const float2 *A_df [[buffer(0)]],\n"
        "                               device const float2 *c_acc [[buffer(1)]],\n"
        "                               device float *La [[buffer(2)]],\n"
        "                               device float *alpha_m [[buffer(3)]],\n"
        "                               device const PrepState *st [[buffer(4)]],\n"
        "                               constant uint &m [[buffer(5)]],\n"
        "                               uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || gid.y >= m || gid.x >= m) return;\n"
        "    ulong idx = ulong(gid.y) * m + gid.x;\n"
        "    float2 v = A_df[idx];\n"
        "    float fv = v.x + v.y + ((gid.y == gid.x) ? 1.0f : 0.0f);\n"
        "    La[idx] = fv;\n"
        "    if (gid.y == 0u) alpha_m[gid.x] = c_acc[gid.x].x + c_acc[gid.x].y;\n"
        "}\n"
        "kernel void gp_sgpr_elbo_fin(device const float *La [[buffer(0)]],\n"
        "                             device const float *beta [[buffer(1)]],\n"
        "                             device PrepState *st [[buffer(2)]],\n"
        "                             device float *summary_out [[buffer(3)]],\n"
        "                             constant PSgpr &P [[buffer(4)]],\n"
        "                             constant uint &has_sum [[buffer(5)]],\n"
        "                             uint lid [[thread_index_in_threadgroup]],\n"
        "                             uint sgl [[thread_index_in_simdgroup]],\n"
        "                             uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_ld[8], s_b2[8];\n"
        "    threadgroup uint s_nf[8];\n"
        "    if (lid < 8u) { s_ld[lid] = float2(0.0f); s_b2[lid] = float2(0.0f); s_nf[lid] = 0u; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 ld = float2(0.0f), b2 = float2(0.0f);\n"
        "    uint nf = 0u;\n"
        "    if (st->err_flags == 0u) {\n"
        "        for (uint i = lid; i < P.m; i += GP_RED_TG) {\n"
        "            float d = La[ulong(i) * P.m + i];\n"
        "            float bv = beta[i];\n"
        "            if (is_nf_f(d) != 0u || is_nf_f(bv) != 0u) { nf = 1u; continue; }\n"
        "            ld = df_add_f(ld, gp_log(d));\n"
        "            b2 = df_add_f(b2, bv * bv);\n"
        "        }\n"
        "    }\n"
        "    ld = df_simd_sum(ld); b2 = df_simd_sum(b2);\n"
        "    nf = simd_or(nf);\n"
        "    if (sgl == 0u) { s_ld[sgid] = ld; s_b2[sgid] = b2; s_nf[sgid] = nf; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 vld = (sgl < 8u) ? s_ld[sgl] : float2(0.0f);\n"
        "        float2 vb2 = (sgl < 8u) ? s_b2[sgl] : float2(0.0f);\n"
        "        uint vnf = (sgl < 8u) ? s_nf[sgl] : 0u;\n"
        "        vld = df_simd_sum(vld); vb2 = df_simd_sum(vb2);\n"
        "        vnf = simd_or(vnf);\n"
        "        if (sgl == 0u) {\n"
        "            float2 yd = float2(st->s0_hi, st->s0_lo);\n"
        "            float2 logdet_d = float2(st->s1_hi, st->s1_lo);\n"
        "            float2 tr_q = float2(st->s2_hi, st->s2_lo);\n"
        "            float2 logdet_half = df_add(df_mul_f(logdet_d, 0.5f), vld);\n"
        "            float2 quad = df_add(yd, df_mul_f(vb2, -1.0f));\n"
        "            float2 tpen = float2(0.0f);\n"
        "            if (P.is_fitc == 0u) {\n"
        "                float2 n_sf2 = df_mul_f(df_from_u32(P.n_total), P.sf2);\n"
        "                float2 diff = df_add(n_sf2, df_mul_f(tr_q, -1.0f));\n"
        "                if (diff.x + diff.y > 0.0f) tpen = df_mul_f(diff, 0.5f / P.sn2);\n"
        "            }\n"
        "            float2 c_term = df_mul(df_mul_f(df_from_u32(P.n_total), -0.5f), float2(GP_LOG_2PI_HI, GP_LOG_2PI_LO));\n"
        "            float2 elbo = df_add(df_add(c_term, df_mul_f(logdet_half, -1.0f)),\n"
        "                                 df_add(df_mul_f(quad, -0.5f), df_mul_f(tpen, -1.0f)));\n"
        "            if (st->err_flags == 0u && (vnf != 0u || is_nf_f(elbo.x) != 0u || is_nf_f(elbo.y) != 0u ||\n"
        "                is_nf_f(logdet_half.x) != 0u || is_nf_f(tpen.x) != 0u || is_nf_f(vb2.x) != 0u)) {\n"
        "                st->err_flags |= 1u;\n"
        "            }\n"
        "            st->s0_hi = elbo.x; st->s0_lo = elbo.y;\n"
        "            st->s1_hi = tpen.x; st->s1_lo = tpen.y;\n"
        "            st->s2_hi = logdet_half.x; st->s2_lo = logdet_half.y;\n"
        "            if (has_sum != 0u) {\n"
        "                uint ef = st->err_flags;\n"
        "                float code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
        "                summary_out[0] = (ef == 0u) ? (elbo.x + elbo.y) : 0.0f;\n"
        "                summary_out[1] = (ef == 0u) ? (tpen.x + tpen.y) : 0.0f;\n"
        "                summary_out[2] = (ef == 0u) ? (logdet_half.x + logdet_half.y) : 0.0f;\n"
        "                summary_out[3] = code;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void gp_sgpr_vfe_y_stats(device const float *y [[buffer(0)]],\n"
        "                                device PrepState *st [[buffer(1)]],\n"
        "                                constant PSgpr &P [[buffer(2)]],\n"
        "                                uint lid [[thread_index_in_threadgroup]],\n"
        "                                uint sgl [[thread_index_in_simdgroup]],\n"
        "                                uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup float2 s0[8];\n"
        "    if (lid < 8u) s0[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = lid; i < P.cur_n; i += GP_RED_TG) {\n"
        "        float yv = y[i];\n"
        "        acc = df_add_f(acc, yv * yv);\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) s0[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? s0[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            float2 yd = df_mul_f(v, 1.0f / P.sn2);\n"
        "            float2 ld = df_mul_f(df_from_u32(P.cur_n), P.log_sn2);\n"
        "            st->s0_hi = yd.x; st->s0_lo = yd.y;\n"
        "            st->s1_hi = ld.x; st->s1_lo = ld.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void gp_sgpr_vfe_scale_s(device const float2 *S_df [[buffer(0)]],\n"
        "                                device const float2 *g_df [[buffer(1)]],\n"
        "                                device float *S_out [[buffer(2)]],\n"
        "                                device float *c_out [[buffer(3)]],\n"
        "                                device const PrepState *st [[buffer(4)]],\n"
        "                                constant uint &m [[buffer(5)]],\n"
        "                                constant float &inv_sn2 [[buffer(6)]],\n"
        "                                uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || gid.y >= m || gid.x >= m) return;\n"
        "    ulong idx = ulong(gid.y) * m + gid.x;\n"
        "    float2 sv = S_df[idx];\n"
        "    S_out[idx] = (sv.x + sv.y) * inv_sn2;\n"
        "    if (gid.y == 0u) {\n"
        "        float2 gv = g_df[gid.x];\n"
        "        c_out[gid.x] = (gv.x + gv.y) * inv_sn2;\n"
        "    }\n"
        "}\n"
        "kernel void gp_sgpr_vfe_fin_a(device float *La [[buffer(0)]],\n"
        "                              device PrepState *st [[buffer(1)]],\n"
        "                              constant uint &m [[buffer(2)]],\n"
        "                              constant float &sn2 [[buffer(3)]],\n"
        "                              uint lid [[thread_index_in_threadgroup]],\n"
        "                              uint sgl [[thread_index_in_simdgroup]],\n"
        "                              uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup float2 s_tr[8];\n"
        "    if (lid < 8u) s_tr[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 tr = float2(0.0f);\n"
        "    for (uint r = lid; r < m; r += GP_RED_TG) {\n"
        "        ulong ii = ulong(r) * m + r;\n"
        "        float d = La[ii];\n"
        "        tr = df_add_f(tr, d);\n"
        "        La[ii] = d + 1.0f;\n"
        "        for (uint c = r + 1u; c < m; c++) {\n"
        "            ulong ij = ulong(r) * m + c, ji = ulong(c) * m + r;\n"
        "            float symv = 0.5f * (La[ij] + La[ji]);\n"
        "            La[ij] = symv; La[ji] = symv;\n"
        "        }\n"
        "    }\n"
        "    tr = df_simd_sum(tr);\n"
        "    if (sgl == 0u) s_tr[sgid] = tr;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? s_tr[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            float2 trq = df_mul_f(v, sn2);\n"
        "            st->s2_hi = trq.x; st->s2_lo = trq.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// Split-K Symmetric A^T * A (upper-triangle tiles ONLY, 9.5 KiB TG SRAM -> 3 TGs/core).\n"
        "kernel void gp_syrk_tn_splitk(device const float *A [[buffer(0)]],\n"
        "                              device float *C_part [[buffer(1)]],\n"
        "                              constant PGemm &p [[buffer(2)]],\n"
        "                              device const PrepState *st [[buffer(3)]],\n"
        "                              uint2 tg [[threadgroup_position_in_grid]],\n"
        "                              ushort tid [[thread_index_in_threadgroup]],\n"
        "                              ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    constexpr uint BM=64, BN=64, BK=16, PAD=4, THREADS=128;\n"
        "    constexpr uint LDA=BK+PAD, LDB=BN+PAD, STAGE_EL=BM*LDA+BK*LDB, CS=BN+PAD;\n"
        "    uint idx_t = tg.x, tm_i = 0u;\n"
        "    while (tm_i < p.tiles_m) {\n"
        "        uint rlen = p.tiles_m - tm_i;\n"
        "        if (idx_t < rlen) break;\n"
        "        idx_t -= rlen;\n"
        "        tm_i++;\n"
        "    }\n"
        "    if (tm_i >= p.tiles_m) return;\n"
        "    uint tn_j = tm_i + idx_t;\n"
        "    uint m0 = tm_i * BM, n0 = tn_j * BN;\n"
        "    uint ks = p.pad0, s_id = tg.y;\n"
        "    if (s_id >= ks) return;\n"
        "    uint chunk = (((p.k + ks - 1u) / ks) + 15u) & ~15u;\n"
        "    uint k_begin = min(s_id * chunk, p.k);\n"
        "    uint k_end = min(k_begin + chunk, p.k);\n"
        "    threadgroup float4 smem_v[(STAGE_EL + 3) / 4];\n"
        "    threadgroup float *stage = (threadgroup float *)smem_v;\n"
        "    threadgroup float *sa = stage;\n"
        "    threadgroup float *sb = stage + BM * LDA;\n"
        "    uint sg_r = (sg >> 1u) * 32u, sg_c = (sg & 1u) * 32u;\n"
        "    threadgroup float *as = sa + sg_r * LDA;\n"
        "    threadgroup float *bs = sb + sg_c;\n"
        "    simdgroup_matrix<float,8,8> s0_0(0), s0_1(0), s0_2(0), s0_3(0);\n"
        "    simdgroup_matrix<float,8,8> s1_0(0), s1_1(0), s1_2(0), s1_3(0);\n"
        "    simdgroup_matrix<float,8,8> s2_0(0), s2_1(0), s2_2(0), s2_3(0);\n"
        "    simdgroup_matrix<float,8,8> s3_0(0), s3_1(0), s3_2(0), s3_3(0);\n"
        "    const bool diag_tile = (tm_i == tn_j);\n"
        "    for (uint k0 = k_begin; k0 < k_end; k0 += BK) {\n"
        "        for (uint v = 0u; v < 2u; v++) {\n"
        "            uint idx = tid + v * THREADS;\n"
        "            uint aq = idx >> 4u, ar = (idx & 15u) << 2u;\n"
        "            float4 fa = ld_f4(A, k0 + aq, k_end, m0 + ar, p.m, p.lda);\n"
        "            sa[(ar + 0u) * LDA + aq] = fa.x; sa[(ar + 1u) * LDA + aq] = fa.y;\n"
        "            sa[(ar + 2u) * LDA + aq] = fa.z; sa[(ar + 3u) * LDA + aq] = fa.w;\n"
        "            if (diag_tile) {\n"
        "                sb[aq * LDB + ar + 0u] = fa.x; sb[aq * LDB + ar + 1u] = fa.y;\n"
        "                sb[aq * LDB + ar + 2u] = fa.z; sb[aq * LDB + ar + 3u] = fa.w;\n"
        "            } else {\n"
        "                float4 fb = ld_f4(A, k0 + aq, k_end, n0 + ar, p.n, p.ldb);\n"
        "                sb[aq * LDB + ar + 0u] = fb.x; sb[aq * LDB + ar + 1u] = fb.y;\n"
        "                sb[aq * LDB + ar + 2u] = fb.z; sb[aq * LDB + ar + 3u] = fb.w;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        simdgroup_matrix<float,8,8> a0, a1, a2, a3, b0, b1;\n"
        "        simdgroup_load(a0, as + 0*LDA, LDA); simdgroup_load(a1, as + 8*LDA, LDA);\n"
        "        simdgroup_load(a2, as + 16*LDA, LDA); simdgroup_load(a3, as + 24*LDA, LDA);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_load(b0, bs + kk*LDB, LDB);\n"
        "            simdgroup_load(b1, bs + kk*LDB + 8, LDB);\n"
        "            simdgroup_multiply_accumulate(s0_0, a0, b0, s0_0); simdgroup_multiply_accumulate(s1_0, a1, b0, s1_0);\n"
        "            simdgroup_multiply_accumulate(s2_0, a2, b0, s2_0); simdgroup_multiply_accumulate(s3_0, a3, b0, s3_0);\n"
        "            simdgroup_load(b0, bs + kk*LDB + 16, LDB);\n"
        "            simdgroup_multiply_accumulate(s0_1, a0, b1, s0_1); simdgroup_multiply_accumulate(s1_1, a1, b1, s1_1);\n"
        "            simdgroup_multiply_accumulate(s2_1, a2, b1, s2_1); simdgroup_multiply_accumulate(s3_1, a3, b1, s3_1);\n"
        "            simdgroup_load(b1, bs + kk*LDB + 24, LDB);\n"
        "            simdgroup_multiply_accumulate(s0_2, a0, b0, s0_2); simdgroup_multiply_accumulate(s1_2, a1, b0, s1_2);\n"
        "            simdgroup_multiply_accumulate(s2_2, a2, b0, s2_2); simdgroup_multiply_accumulate(s3_2, a3, b0, s3_2);\n"
        "            simdgroup_multiply_accumulate(s0_3, a0, b1, s0_3); simdgroup_multiply_accumulate(s1_3, a1, b1, s1_3);\n"
        "            simdgroup_multiply_accumulate(s2_3, a2, b1, s2_3); simdgroup_multiply_accumulate(s3_3, a3, b1, s3_3);\n"
        "            if (kk == 0u) {\n"
        "                simdgroup_load(a0, as + 0*LDA + 8, LDA); simdgroup_load(a1, as + 8*LDA + 8, LDA);\n"
        "                simdgroup_load(a2, as + 16*LDA + 8, LDA); simdgroup_load(a3, as + 24*LDA + 8, LDA);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    device float *C_out = C_part + ulong(s_id) * ulong(p.m) * p.m;\n"
        "    threadgroup float *cblk = stage;\n"
        "    for (uint rb = 0u; rb < 64u; rb += 32u) {\n"
        "        if (sg_r == rb) {\n"
        "            simdgroup_store(s0_0, cblk + 0*CS + sg_c + 0, CS); simdgroup_store(s0_1, cblk + 0*CS + sg_c + 8, CS);\n"
        "            simdgroup_store(s0_2, cblk + 0*CS + sg_c + 16, CS); simdgroup_store(s0_3, cblk + 0*CS + sg_c + 24, CS);\n"
        "            simdgroup_store(s1_0, cblk + 8*CS + sg_c + 0, CS); simdgroup_store(s1_1, cblk + 8*CS + sg_c + 8, CS);\n"
        "            simdgroup_store(s1_2, cblk + 8*CS + sg_c + 16, CS); simdgroup_store(s1_3, cblk + 8*CS + sg_c + 24, CS);\n"
        "            simdgroup_store(s2_0, cblk + 16*CS + sg_c + 0, CS); simdgroup_store(s2_1, cblk + 16*CS + sg_c + 8, CS);\n"
        "            simdgroup_store(s2_2, cblk + 16*CS + sg_c + 16, CS); simdgroup_store(s2_3, cblk + 16*CS + sg_c + 24, CS);\n"
        "            simdgroup_store(s3_0, cblk + 24*CS + sg_c + 0, CS); simdgroup_store(s3_1, cblk + 24*CS + sg_c + 8, CS);\n"
        "            simdgroup_store(s3_2, cblk + 24*CS + sg_c + 16, CS); simdgroup_store(s3_3, cblk + 24*CS + sg_c + 24, CS);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < 32u * 64u; idx += THREADS) {\n"
        "            uint lr = idx >> 6u, lc = idx & 63u;\n"
        "            uint r = m0 + rb + lr, c = n0 + lc;\n"
        "            if (r < p.m && c < p.n && r <= c) {\n"
        "                C_out[ulong(r) * p.m + c] = cblk[lr * CS + lc];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "kernel void gp_syrk_reduce(device const float *C_part [[buffer(0)]],\n"
        "                           device float2 *A_df [[buffer(1)]],\n"
        "                           device const PrepState *st [[buffer(2)]],\n"
        "                           constant uint2 &m_ks [[buffer(3)]],\n"
        "                           uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    uint m = m_ks.x, ks = m_ks.y;\n"
        "    uint r = gid.y, c = gid.x;\n"
        "    if (r >= m || c >= m || r > c) return;\n"
        "    ulong mm = ulong(m) * m;\n"
        "    ulong ij = ulong(r) * m + c;\n"
        "    float2 acc = A_df[ij];\n"
        "    for (uint s = 0u; s < ks; s++) {\n"
        "        acc = df_add_f(acc, C_part[ulong(s) * mm + ij]);\n"
        "    }\n"
        "    A_df[ij] = acc;\n"
        "    if (r < c) A_df[ulong(c) * m + r] = acc;\n"
        "}\n";

    static const char *src_part3 =
        "// ---- Pillar 4: Single-CB Indirect-Dispatch Preconditioned CG ----\n"
        "kernel void gp_cg_init_vecs(device const float *B [[buffer(0)]],\n"
        "                            device float *V_out [[buffer(1)]],\n"
        "                            device float *R [[buffer(2)]],\n"
        "                            device float *diag [[buffer(3)]],\n"
        "                            device CgState *st [[buffer(4)]],\n"
        "                            device atomic_uint *err [[buffer(5)]],\n"
        "                            constant PCg &P [[buffer(6)]],\n"
        "                            uint gid [[thread_position_in_grid]]) {\n"
        "    uint nr = P.n * P.r_cols;\n"
        "    if (gid == 0u) {\n"
        "        st->ind_piv[0] = (P.req_rank > 0u) ? P.piv_tgs : 0u;\n"
        "        st->ind_piv[1] = (P.req_rank > 0u) ? 1u : 0u;\n"
        "        st->ind_piv[2] = (P.req_rank > 0u) ? 1u : 0u;\n"
        "    }\n"
        "    if (gid < nr) {\n"
        "        float bv = B[gid];\n"
        "        if (is_nf_f(bv) != 0u) atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "        V_out[gid] = 0.0f;\n"
        "        R[gid] = bv;\n"
        "    }\n"
        "    if (gid < P.n) diag[gid] = P.sf2;\n"
        "}\n"
        "kernel void gp_cg_piv_arg_part(device const float *diag [[buffer(0)]],\n"
        "                               device float *p_val [[buffer(1)]],\n"
        "                               device uint *p_idx [[buffer(2)]],\n"
        "                               device const CgState *st [[buffer(3)]],\n"
        "                               constant PCg &P [[buffer(4)]],\n"
        "                               uint tg [[threadgroup_position_in_grid]],\n"
        "                               uint lid [[thread_index_in_threadgroup]],\n"
        "                               uint sgl [[thread_index_in_simdgroup]],\n"
        "                               uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float sg_v[8];\n"
        "    threadgroup uint sg_i[8];\n"
        "    if (lid < 8u) { sg_v[lid] = -1.0f; sg_i[lid] = 0xFFFFFFFFu; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float bv = -1.0f; uint bi = 0xFFFFFFFFu;\n"
        "    if (st->err_flags == 0u && st->ind_piv[0] != 0u) {\n"
        "        for (uint i = tg * GP_RED_TG + lid; i < P.n; i += P.ng_n * GP_RED_TG) {\n"
        "            float v = diag[i];\n"
        "            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }\n"
        "        }\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float ov = simd_shuffle_down(bv, off);\n"
        "        uint oi = simd_shuffle_down(bi, off);\n"
        "        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
        "    }\n"
        "    if (sgl == 0u) { sg_v[sgid] = bv; sg_i[sgid] = bi; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float v = (sgl < 8u) ? sg_v[sgl] : -1.0f;\n"
        "        uint ix = (sgl < 8u) ? sg_i[sgl] : 0xFFFFFFFFu;\n"
        "        for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "            float ov = simd_shuffle_down(v, off);\n"
        "            uint oi = simd_shuffle_down(ix, off);\n"
        "            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }\n"
        "        }\n"
        "        if (sgl == 0u) { p_val[tg] = v; p_idx[tg] = ix; }\n"
        "    }\n"
        "}\n"
        "kernel void gp_cg_piv_arg_fin(device const float *p_val [[buffer(0)]],\n"
        "                              device const uint *p_idx [[buffer(1)]],\n"
        "                              device CgState *st [[buffer(2)]],\n"
        "                              constant PCg &P [[buffer(3)]],\n"
        "                              uint lid [[thread_index_in_threadgroup]],\n"
        "                              uint sgl [[thread_index_in_simdgroup]],\n"
        "                              uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float sg_v[8];\n"
        "    threadgroup uint sg_i[8];\n"
        "    if (lid < 8u) { sg_v[lid] = -1.0f; sg_i[lid] = 0xFFFFFFFFu; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float bv = -1.0f; uint bi = 0xFFFFFFFFu;\n"
        "    if (st->err_flags == 0u && st->ind_piv[0] != 0u) {\n"
        "        for (uint i = lid; i < P.ng_n; i += GP_RED_TG) {\n"
        "            float v = p_val[i]; uint ix = p_idx[i];\n"
        "            if (v > bv || (v == bv && ix < bi)) { bv = v; bi = ix; }\n"
        "        }\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float ov = simd_shuffle_down(bv, off);\n"
        "        uint oi = simd_shuffle_down(bi, off);\n"
        "        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
        "    }\n"
        "    if (sgl == 0u) { sg_v[sgid] = bv; sg_i[sgid] = bi; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float v = (sgl < 8u) ? sg_v[sgl] : -1.0f;\n"
        "        uint ix = (sgl < 8u) ? sg_i[sgl] : 0xFFFFFFFFu;\n"
        "        for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "            float ov = simd_shuffle_down(v, off);\n"
        "            uint oi = simd_shuffle_down(ix, off);\n"
        "            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }\n"
        "        }\n"
        "        if (sgl == 0u) {\n"
        "            if (st->err_flags != 0u || st->ind_piv[0] == 0u || v <= 1e-7f * P.sf2 || ix >= P.n) {\n"
        "                st->ind_piv[0] = 0u; st->ind_piv[1] = 0u; st->ind_piv[2] = 0u;\n"
        "            } else {\n"
        "                st->piv_idx = ix;\n"
        "                st->piv_val = v;\n"
        "                st->eff_rank = P.cur_k + 1u;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void gp_cg_piv_col(device const float *X [[buffer(0)]],\n"
        "                          device const float *inv_ls [[buffer(1)]],\n"
        "                          device float *Lr [[buffer(2)]],\n"
        "                          device float *diag [[buffer(3)]],\n"
        "                          device const CgState *st [[buffer(4)]],\n"
        "                          constant PCg &P [[buffer(5)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || st->ind_piv[0] == 0u || gid >= P.n) return;\n"
        "    uint piv = st->piv_idx, k = P.cur_k, rr = P.req_rank;\n"
        "    float sq_piv = precise::sqrt(st->piv_val);\n"
        "    float inv_sq = 1.0f / sq_piv;\n"
        "    float val;\n"
        "    if (gid == piv) {\n"
        "        val = sq_piv;\n"
        "    } else {\n"
        "        device const float *xi = X + ulong(gid) * P.d;\n"
        "        device const float *xp = X + ulong(piv) * P.d;\n"
        "        float r2 = 0.0f;\n"
        "        for (uint j = 0u; j < P.d; j++) {\n"
        "            float df = (xi[j] - xp[j]) * inv_ls[j];\n"
        "            r2 = fma(df, df, r2);\n"
        "        }\n"
        "        float kij = eval_k(P.ktype, r2, P.sf2, P.rq_alpha, P.inv_2alpha);\n"
        "        device const float *li = Lr + ulong(gid) * rr;\n"
        "        device const float *lp = Lr + ulong(piv) * rr;\n"
        "        float dot = 0.0f;\n"
        "        for (uint s = 0u; s < k; s++) dot = fma(lp[s], li[s], dot);\n"
        "        val = (kij - dot) * inv_sq;\n"
        "    }\n"
        "    Lr[ulong(gid) * rr + k] = val;\n"
        "    float nd = diag[gid] - val * val;\n"
        "    diag[gid] = (gid == piv || nd < 0.0f) ? 0.0f : nd;\n"
        "}\n"
        "// Build Woodbury M_r = I + sn^{-2} L_r^T L_r (1 TG per (a,b) entry, a >= b) + 1-TG Cholesky.\n"
        "kernel void gp_cg_woodbury_m(device const float *Lr [[buffer(0)]],\n"
        "                             device float *Cr [[buffer(1)]],\n"
        "                             device const CgState *st [[buffer(2)]],\n"
        "                             constant PCg &P [[buffer(3)]],\n"
        "                             uint2 tg [[threadgroup_position_in_grid]],\n"
        "                             uint lid [[thread_index_in_threadgroup]],\n"
        "                             uint sgl [[thread_index_in_simdgroup]],\n"
        "                             uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    uint er = st->eff_rank;\n"
        "    if (st->err_flags != 0u || er == 0u || tg.y >= er || tg.x > tg.y) return;\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint a = tg.y, b = tg.x, rr = P.req_rank;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n; i += GP_RED_TG) {\n"
        "        device const float *li = Lr + ulong(i) * rr;\n"
        "        acc = df_add_f(acc, li[a] * li[b]);\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            float mv = (v.x + v.y) * P.inv_sn2 + ((a == b) ? 1.0f : 0.0f);\n"
        "            Cr[a * rr + b] = mv;\n"
        "            Cr[b * rr + a] = mv;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void gp_cg_woodbury_chol(device float *Cr [[buffer(0)]],\n"
        "                                device CgState *st [[buffer(1)]],\n"
        "                                constant PCg &P [[buffer(2)]]) {\n"
        "    uint er = st->eff_rank, rr = P.req_rank;\n"
        "    if (st->err_flags != 0u || er == 0u) return;\n"
        "    for (uint j = 0u; j < er; j++) {\n"
        "        float s = Cr[j * rr + j];\n"
        "        for (uint k = 0u; k < j; k++) { float v = Cr[j * rr + k]; s = fma(-v, v, s); }\n"
        "        if (is_nf_f(s) != 0u || s <= 0.0f) { st->eff_rank = 0u; return; }\n"
        "        float d = precise::sqrt(s);\n"
        "        Cr[j * rr + j] = d;\n"
        "        for (uint i = j + 1u; i < er; i++) {\n"
        "            float t = Cr[i * rr + j];\n"
        "            for (uint k = 0u; k < j; k++) t = fma(-Cr[i * rr + k], Cr[j * rr + k], t);\n"
        "            Cr[i * rr + j] = t / d;\n"
        "        }\n"
        "        for (uint i = 0u; i < j; i++) Cr[i * rr + j] = 0.0f;\n"
        "    }\n"
        "}\n"
        "// Preconditioner step 1: U[a, c] = sum_i Lr[i, a] * R[i, c] (grid: (r_cols, req_rank)).\n"
        "kernel void gp_cg_precond_u(device const float *Lr [[buffer(0)]],\n"
        "                            device const float *R [[buffer(1)]],\n"
        "                            device float *U [[buffer(2)]],\n"
        "                            device const CgState *st [[buffer(3)]],\n"
        "                            constant PCg &P [[buffer(4)]],\n"
        "                            uint2 tg [[threadgroup_position_in_grid]],\n"
        "                            uint lid [[thread_index_in_threadgroup]],\n"
        "                            uint sgl [[thread_index_in_simdgroup]],\n"
        "                            uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    uint er = st->eff_rank;\n"
        "    if (st->converged != 0u || st->err_flags != 0u || er == 0u || tg.y >= er || tg.x >= P.r_cols) return;\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint a = tg.y, c = tg.x, rr = P.req_rank, rc = P.r_cols;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n; i += GP_RED_TG) {\n"
        "        acc = df_add_f(acc, Lr[ulong(i) * rr + a] * R[ulong(i) * rc + c]);\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) U[a * rc + c] = v.x + v.y;\n"
        "    }\n"
        "}\n"
        "// Preconditioner step 2: solve Cr * Cr^T * W = U (1 TG, 1 thread per col c < r_cols).\n"
        "kernel void gp_cg_precond_solve(device const float *Cr [[buffer(0)]],\n"
        "                                device float *U [[buffer(1)]],\n"
        "                                device const CgState *st [[buffer(2)]],\n"
        "                                constant PCg &P [[buffer(3)]],\n"
        "                                uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint er = st->eff_rank, rr = P.req_rank, rc = P.r_cols;\n"
        "    if (st->converged != 0u || st->err_flags != 0u || er == 0u || lid >= rc) return;\n"
        "    float w[GP_MAX_PRECOND_RANK];\n"
        "    for (uint i = 0u; i < er; i++) w[i] = U[i * rc + lid];\n"
        "    for (uint i = 0u; i < er; i++) {\n"
        "        float s = w[i];\n"
        "        for (uint k = 0u; k < i; k++) s = fma(-Cr[i * rr + k], w[k], s);\n"
        "        w[i] = s / Cr[i * rr + i];\n"
        "    }\n"
        "    for (int i = int(er) - 1; i >= 0; i--) {\n"
        "        float s = w[i];\n"
        "        for (uint k = uint(i) + 1u; k < er; k++) s = fma(-Cr[k * rr + uint(i)], w[k], s);\n"
        "        w[i] = s / Cr[uint(i) * rr + uint(i)];\n"
        "    }\n"
        "    for (uint i = 0u; i < er; i++) U[i * rc + lid] = w[i];\n"
        "}\n"
        "// Preconditioner step 3: Z = inv_sn2 * R - inv_sn4 * Lr * W (or inv_diag * R when eff_rank==0).\n"
        "kernel void gp_cg_precond_apply(device const float *Lr [[buffer(0)]],\n"
        "                                device const float *W [[buffer(1)]],\n"
        "                                device const float *R [[buffer(2)]],\n"
        "                                device float *Z [[buffer(3)]],\n"
        "                                device float *P_vec [[buffer(4)]],\n"
        "                                device const CgState *st [[buffer(5)]],\n"
        "                                constant PCg &P [[buffer(6)]],\n"
        "                                constant uint &copy_p [[buffer(7)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->converged != 0u || st->err_flags != 0u) return;\n"
        "    uint rc = P.r_cols;\n"
        "    uint nr = P.n * rc;\n"
        "    if (gid >= nr) return;\n"
        "    uint i = gid / rc, c = gid - i * rc;\n"
        "    float rv = R[gid];\n"
        "    float zv;\n"
        "    uint er = st->eff_rank;\n"
        "    if (er == 0u) {\n"
        "        zv = rv * P.inv_diag;\n"
        "    } else {\n"
        "        device const float *li = Lr + ulong(i) * P.req_rank;\n"
        "        float lw = 0.0f;\n"
        "        for (uint a = 0u; a < er; a++) lw = fma(li[a], W[a * rc + c], lw);\n"
        "        zv = fma(-P.inv_sn4, lw, P.inv_sn2 * rv);\n"
        "    }\n"
        "    Z[gid] = zv;\n"
        "    if (copy_p != 0u) P_vec[gid] = zv;\n"
        "}\n"
        "// Multi-RHS dot product partial reduction: part[c * ng_n + tg] = sum_i A[i,c] * B[i,c].\n"
        "kernel void gp_cg_dot_part(device const float *A [[buffer(0)]],\n"
        "                           device const float *B [[buffer(1)]],\n"
        "                           device float2 *part [[buffer(2)]],\n"
        "                           device const CgState *st [[buffer(3)]],\n"
        "                           constant PCg &P [[buffer(4)]],\n"
        "                           uint2 tg [[threadgroup_position_in_grid]],\n"
        "                           uint lid [[thread_index_in_threadgroup]],\n"
        "                           uint sgl [[thread_index_in_simdgroup]],\n"
        "                           uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->converged != 0u || st->err_flags != 0u) return;\n"
        "    uint c = tg.y, g = tg.x;\n"
        "    if (c >= P.r_cols || g >= P.ng_n) return;\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = g * GP_RED_TG + lid; i < P.n; i += P.ng_n * GP_RED_TG) {\n"
        "        ulong idx = ulong(i) * P.r_cols + c;\n"
        "        acc = df_add_f(acc, A[idx] * B[idx]);\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) part[c * P.ng_n + g] = v;\n"
        "    }\n"
        "}\n"
        "static inline void cg_zero_compute_ind(device CgState *st) {\n"
        "    st->ind_mvm_sgm[0] = 0u; st->ind_mvm_sgm[1] = 0u; st->ind_mvm_sgm[2] = 0u;\n"
        "    st->ind_mvm_dir[0] = 0u; st->ind_mvm_dir[1] = 0u; st->ind_mvm_dir[2] = 0u;\n"
        "    st->ind_vec[0] = 0u; st->ind_vec[1] = 0u; st->ind_vec[2] = 0u;\n"
        "    st->ind_red[0] = 0u; st->ind_red[1] = 0u; st->ind_red[2] = 0u;\n"
        "    st->ind_small[0] = 0u; st->ind_small[1] = 0u; st->ind_small[2] = 0u;\n"
        "    st->ind_pre_u[0] = 0u; st->ind_pre_u[1] = 0u; st->ind_pre_u[2] = 0u;\n"
        "}\n"
        "kernel void gp_cg_init_fin(device const float2 *part_b2 [[buffer(0)]],\n"
        "                           device const float2 *part_rz [[buffer(1)]],\n"
        "                           device CgState *st [[buffer(2)]],\n"
        "                           constant PCg &P [[buffer(3)]]) {\n"
        "    if (st->err_flags != 0u) {\n"
        "        st->converged = 2u;\n"
        "        cg_zero_compute_ind(st);\n"
        "        return;\n"
        "    }\n"
        "    bool direct = (st->use_direct != 0u) || (P.ktype == 1u) || (P.d < 16u);\n"
        "    st->use_direct = direct ? 1u : 0u;\n"
        "    uint active = 0u;\n"
        "    for (uint c = 0u; c < P.r_cols; c++) {\n"
        "        float2 b2 = float2(0.0f), rz = float2(0.0f);\n"
        "        for (uint g = 0u; g < P.ng_n; g++) {\n"
        "            b2 = df_add(b2, part_b2[c * P.ng_n + g]);\n"
        "            rz = df_add(rz, part_rz[c * P.ng_n + g]);\n"
        "        }\n"
        "        st->b2_hi[c] = b2.x; st->b2_lo[c] = b2.y;\n"
        "        st->r2_hi[c] = b2.x; st->r2_lo[c] = b2.y;\n"
        "        st->rz_hi[c] = rz.x; st->rz_lo[c] = rz.y;\n"
        "        float b2v = b2.x + b2.y;\n"
        "        if (b2v == 0.0f) { st->col_done[c] = 1u; }\n"
        "        else { st->col_done[c] = 0u; active++; }\n"
        "    }\n"
        "    if (active == 0u) {\n"
        "        st->converged = 1u;\n"
        "        st->max_rel_res = 0.0f;\n"
        "        cg_zero_compute_ind(st);\n"
        "    } else {\n"
        "        st->converged = 0u;\n"
        "        if (direct) {\n"
        "            st->ind_mvm_sgm[0] = 0u; st->ind_mvm_sgm[1] = 0u; st->ind_mvm_sgm[2] = 0u;\n"
        "            st->ind_mvm_dir[0] = P.mvm_dir_gx; st->ind_mvm_dir[1] = P.mvm_dir_gy; st->ind_mvm_dir[2] = 1u;\n"
        "        } else {\n"
        "            st->ind_mvm_sgm[0] = P.mvm_sgm_gx; st->ind_mvm_sgm[1] = P.mvm_sgm_gy; st->ind_mvm_sgm[2] = 1u;\n"
        "            st->ind_mvm_dir[0] = 0u; st->ind_mvm_dir[1] = 0u; st->ind_mvm_dir[2] = 0u;\n"
        "        }\n"
        "        st->ind_vec[0] = P.vec_tgs; st->ind_vec[1] = 1u; st->ind_vec[2] = 1u;\n"
        "        st->ind_red[0] = P.ng_n; st->ind_red[1] = P.r_cols; st->ind_red[2] = 1u;\n"
        "        st->ind_small[0] = 1u; st->ind_small[1] = 1u; st->ind_small[2] = 1u;\n"
        "        if (st->eff_rank > 0u) {\n"
        "            st->ind_pre_u[0] = P.r_cols; st->ind_pre_u[1] = st->eff_rank; st->ind_pre_u[2] = 1u;\n"
        "        } else {\n"
        "            st->ind_pre_u[0] = 0u; st->ind_pre_u[1] = 0u; st->ind_pre_u[2] = 0u;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void gp_cg_step1_fin(device const float2 *part_pq [[buffer(0)]],\n"
        "                            device CgState *st [[buffer(1)]],\n"
        "                            constant PCg &P [[buffer(2)]]) {\n"
        "    if (st->converged != 0u || st->err_flags != 0u) return;\n"
        "    for (uint c = 0u; c < P.r_cols; c++) {\n"
        "        if (st->col_done[c] != 0u) { st->alpha[c] = 0.0f; continue; }\n"
        "        float2 pq = float2(0.0f);\n"
        "        for (uint g = 0u; g < P.ng_n; g++) pq = df_add(pq, part_pq[c * P.ng_n + g]);\n"
        "        float pqv = pq.x + pq.y;\n"
        "        float rzv = st->rz_hi[c] + st->rz_lo[c];\n"
        "        if (is_nf_f(pqv) != 0u || is_nf_f(rzv) != 0u) {\n"
        "            st->err_flags |= 1u; st->converged = 2u; cg_zero_compute_ind(st); return;\n"
        "        }\n"
        "        if (pqv <= 0.0f || rzv <= 0.0f) {\n"
        "            st->err_flags |= 2u; st->converged = 2u; cg_zero_compute_ind(st); return;\n"
        "        }\n"
        "        float a = rzv / pqv;\n"
        "        if (is_nf_f(a) != 0u) {\n"
        "            st->err_flags |= 1u; st->converged = 2u; cg_zero_compute_ind(st); return;\n"
        "        }\n"
        "        st->alpha[c] = a;\n"
        "    }\n"
        "    st->iters_done += 1u;\n"
        "}\n"
        "kernel void gp_cg_upd_vr(device float *V_out [[buffer(0)]],\n"
        "                         device float *R [[buffer(1)]],\n"
        "                         device const float *P_vec [[buffer(2)]],\n"
        "                         device const float *Q [[buffer(3)]],\n"
        "                         device const CgState *st [[buffer(4)]],\n"
        "                         constant PCg &P [[buffer(5)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->converged != 0u || st->err_flags != 0u) return;\n"
        "    uint rc = P.r_cols;\n"
        "    if (gid >= P.n * rc) return;\n"
        "    uint c = gid % rc;\n"
        "    if (st->col_done[c] != 0u) return;\n"
        "    float a = st->alpha[c];\n"
        "    V_out[gid] = fma(a, P_vec[gid], V_out[gid]);\n"
        "    R[gid] = fma(-a, Q[gid], R[gid]);\n"
        "}\n"
        "kernel void gp_cg_step2_fin(device const float2 *part_r2 [[buffer(0)]],\n"
        "                            device CgState *st [[buffer(1)]],\n"
        "                            constant PCg &P [[buffer(2)]]) {\n"
        "    if (st->converged != 0u || st->err_flags != 0u) return;\n"
        "    uint active = 0u;\n"
        "    for (uint c = 0u; c < P.r_cols; c++) {\n"
        "        if (st->col_done[c] != 0u) continue;\n"
        "        float2 r2 = float2(0.0f);\n"
        "        for (uint g = 0u; g < P.ng_n; g++) r2 = df_add(r2, part_r2[c * P.ng_n + g]);\n"
        "        st->r2_hi[c] = r2.x; st->r2_lo[c] = r2.y;\n"
        "        float r2v = r2.x + r2.y;\n"
        "        float b2v = st->b2_hi[c] + st->b2_lo[c];\n"
        "        if (is_nf_f(r2v) != 0u) {\n"
        "            st->err_flags |= 1u; st->converged = 2u; cg_zero_compute_ind(st); return;\n"
        "        }\n"
        "        if (r2v <= P.tol2 * b2v) st->col_done[c] = 1u;\n"
        "        else active++;\n"
        "    }\n"
        "    if (active == 0u) {\n"
        "        st->converged = 1u;\n"
        "        cg_zero_compute_ind(st);\n"
        "    }\n"
        "}\n"
        "kernel void gp_cg_step3_fin(device const float2 *part_rz [[buffer(0)]],\n"
        "                            device CgState *st [[buffer(1)]],\n"
        "                            constant PCg &P [[buffer(2)]]) {\n"
        "    if (st->converged != 0u || st->err_flags != 0u) return;\n"
        "    for (uint c = 0u; c < P.r_cols; c++) {\n"
        "        if (st->col_done[c] != 0u) { st->beta[c] = 0.0f; continue; }\n"
        "        float2 rzn = float2(0.0f);\n"
        "        for (uint g = 0u; g < P.ng_n; g++) rzn = df_add(rzn, part_rz[c * P.ng_n + g]);\n"
        "        float rzn_v = rzn.x + rzn.y;\n"
        "        float rzo_v = st->rz_hi[c] + st->rz_lo[c];\n"
        "        if (is_nf_f(rzn_v) != 0u) {\n"
        "            st->err_flags |= 1u; st->converged = 2u; cg_zero_compute_ind(st); return;\n"
        "        }\n"
        "        if (rzn_v <= 0.0f) {\n"
        "            st->err_flags |= 2u; st->converged = 2u; cg_zero_compute_ind(st); return;\n"
        "        }\n"
        "        st->beta[c] = rzn_v / rzo_v;\n"
        "        st->rz_hi[c] = rzn.x; st->rz_lo[c] = rzn.y;\n"
        "    }\n"
        "}\n"
        "kernel void gp_cg_upd_p(device float *P_vec [[buffer(0)]],\n"
        "                        device const float *Z [[buffer(1)]],\n"
        "                        device const CgState *st [[buffer(2)]],\n"
        "                        constant PCg &P [[buffer(3)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->converged != 0u || st->err_flags != 0u) return;\n"
        "    uint rc = P.r_cols;\n"
        "    if (gid >= P.n * rc) return;\n"
        "    uint c = gid % rc;\n"
        "    P_vec[gid] = (st->col_done[c] != 0u) ? 0.0f : fma(st->beta[c], P_vec[gid], Z[gid]);\n"
        "}\n"
        "kernel void gp_cg_summary(device CgState *st [[buffer(0)]],\n"
        "                          device float *summary_out [[buffer(1)]],\n"
        "                          constant uint2 &rc_hsum [[buffer(2)]]) {\n"
        "    float max_rel = 0.0f;\n"
        "    for (uint c = 0u; c < rc_hsum.x; c++) {\n"
        "        float b2v = st->b2_hi[c] + st->b2_lo[c];\n"
        "        float r2v = st->r2_hi[c] + st->r2_lo[c];\n"
        "        if (b2v > 0.0f) {\n"
        "            float rel = precise::sqrt(max(0.0f, r2v) / b2v);\n"
        "            if (rel > max_rel) max_rel = rel;\n"
        "        }\n"
        "    }\n"
        "    st->max_rel_res = max_rel;\n"
        "    if (rc_hsum.y != 0u) {\n"
        "        uint ef = st->err_flags;\n"
        "        float code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
        "        summary_out[0] = (ef == 0u) ? max_rel : 0.0f;\n"
        "        summary_out[1] = float(st->iters_done);\n"
        "        summary_out[2] = (st->converged == 1u && ef == 0u) ? 1.0f : 0.0f;\n"
        "        summary_out[3] = code;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 5: Batched Bayesian Optimization Acquisition Engine ----\n"
        "kernel void gp_acq_build_z(device float *Z [[buffer(0)]],\n"
        "                           constant PAcq &P [[buffer(1)]],\n"
        "                           uint gid [[thread_position_in_grid]]) {\n"
        "    uint half_mc = (P.n_mc + 1u) >> 1u;\n"
        "    uint q4 = (P.q + 3u) >> 2u;\n"
        "    if (gid >= half_mc * q4) return;\n"
        "    uint s = gid / q4, j4 = gid - s * q4;\n"
        "    float4 g = philox_normals4(s, j4, 0x4750424Fu, P.k0, P.k1);\n"
        "    uint j0 = j4 << 2u;\n"
        "    uint rp = 2u * s, rn = rp + 1u;\n"
        "    for (uint t = 0u; t < 4u && j0 + t < P.q; t++) {\n"
        "        Z[ulong(rp) * P.q + j0 + t] = g[t];\n"
        "        if (rn < P.n_mc) Z[ulong(rn) * P.q + j0 + t] = -g[t];\n"
        "    }\n"
        "}\n"
        "kernel void gp_acq_eval_1d(device const float *mean [[buffer(0)]],\n"
        "                           device const float *var_b [[buffer(1)]],\n"
        "                           device float *acq_out [[buffer(2)]],\n"
        "                           device float *part_v [[buffer(3)]],\n"
        "                           device uint *part_i [[buffer(4)]],\n"
        "                           device atomic_uint *err [[buffer(5)]],\n"
        "                           constant PAcq &P [[buffer(6)]],\n"
        "                           uint tg [[threadgroup_position_in_grid]],\n"
        "                           uint lid [[thread_index_in_threadgroup]],\n"
        "                           uint sgl [[thread_index_in_simdgroup]],\n"
        "                           uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float sg_v[8];\n"
        "    threadgroup uint sg_i[8];\n"
        "    if (lid < 8u) { sg_v[lid] = -INFINITY; sg_i[lid] = 0xFFFFFFFFu; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float bv = -INFINITY; uint bi = 0xFFFFFFFFu;\n"
        "    uint local_err = 0u;\n"
        "    uint span = P.c_end - P.c_start;\n"
        "    for (uint k = tg * GP_RED_TG + lid; k < span; k += P.n_groups * GP_RED_TG) {\n"
        "        uint idx = P.c_start + k;\n"
        "        float mu = mean[idx], vr = var_b[idx];\n"
        "        if (is_nf_f(mu) != 0u || is_nf_f(vr) != 0u) { local_err |= 1u; acq_out[idx] = 0.0f; continue; }\n"
        "        if (vr < 0.0f) { local_err |= 2u; acq_out[idx] = 0.0f; continue; }\n"
        "        float sd = precise::sqrt(vr);\n"
        "        float delta = ((P.minimize != 0u) ? (P.f_best - mu) : (mu - P.f_best)) - P.xi;\n"
        "        float val = 0.0f;\n"
        "        if (P.type == 0u) {\n"
        "            if (sd > 0.0f) {\n"
        "                float z = delta / sd;\n"
        "                float phi = GP_INV_SQRT2PI * gp_exp(-0.5f * z * z);\n"
        "                val = max(0.0f, fma(delta, gp_norm_cdf(z), sd * phi));\n"
        "            } else val = max(0.0f, delta);\n"
        "        } else if (P.type == 1u) {\n"
        "            if (sd > 0.0f) val = gp_log(sd) + gp_log_h(delta / sd);\n"
        "            else val = (delta > 0.0f) ? gp_log(delta) : GP_LOG_EI_ZERO_SENT;\n"
        "        } else if (P.type == 2u) {\n"
        "            val = ((P.minimize != 0u) ? -mu : mu) + P.ucb_kappa * sd;\n"
        "        } else {\n"
        "            val = (sd > 0.0f) ? gp_norm_cdf(delta / sd) : ((delta > 0.0f) ? 1.0f : 0.0f);\n"
        "        }\n"
        "        if (is_nf_f(val) != 0u) { local_err |= 1u; val = 0.0f; }\n"
        "        acq_out[idx] = val;\n"
        "        if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }\n"
        "    }\n"
        "    if (local_err != 0u) atomic_fetch_or_explicit(err, local_err, memory_order_relaxed);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float ov = simd_shuffle_down(bv, off);\n"
        "        uint oi = simd_shuffle_down(bi, off);\n"
        "        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
        "    }\n"
        "    if (sgl == 0u) { sg_v[sgid] = bv; sg_i[sgid] = bi; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float v = (sgl < 8u) ? sg_v[sgl] : -INFINITY;\n"
        "        uint ix = (sgl < 8u) ? sg_i[sgl] : 0xFFFFFFFFu;\n"
        "        for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "            float ov = simd_shuffle_down(v, off);\n"
        "            uint oi = simd_shuffle_down(ix, off);\n"
        "            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }\n"
        "        }\n"
        "        if (sgl == 0u) { part_v[tg] = v; part_i[tg] = ix; }\n"
        "    }\n"
        "}\n"
        "kernel void gp_acq_eval_qei(device const float *mean [[buffer(0)]],\n"
        "                            device const float *cov [[buffer(1)]],\n"
        "                            device const float *Z [[buffer(2)]],\n"
        "                            device float *acq_out [[buffer(3)]],\n"
        "                            device float *part_v [[buffer(4)]],\n"
        "                            device uint *part_i [[buffer(5)]],\n"
        "                            device atomic_uint *err [[buffer(6)]],\n"
        "                            constant PAcq &P [[buffer(7)]],\n"
        "                            uint tg [[threadgroup_position_in_grid]],\n"
        "                            uint lid [[thread_index_in_threadgroup]],\n"
        "                            uint sgl [[thread_index_in_simdgroup]],\n"
        "                            uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    constexpr uint QTG = 128u;\n"
        "    threadgroup float sZ[64 * GP_MAX_Q]; // 4 KiB\n"
        "    threadgroup float sg_v[4];\n"
        "    threadgroup uint sg_i[4];\n"
        "    if (lid < 4u) { sg_v[lid] = -INFINITY; sg_i[lid] = 0xFFFFFFFFu; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint q = P.q, qq = q * q, n_mc = P.n_mc;\n"
        "    const float inv_mc = 1.0f / float(n_mc);\n"
        "    const float sign = (P.minimize != 0u) ? -1.0f : 1.0f;\n"
        "    const uint span = P.c_end - P.c_start;\n"
        "    const uint n_chunks = (span + P.n_groups * QTG - 1u) / (P.n_groups * QTG);\n"
        "    float bv = -INFINITY; uint bi = 0xFFFFFFFFu;\n"
        "    uint local_err = 0u;\n"
        "    for (uint ch = 0u; ch < n_chunks; ch++) {\n"
        "        uint k = (ch * P.n_groups + tg) * QTG + lid;\n"
        "        uint idx = P.c_start + k;\n"
        "        bool valid = (k < span);\n"
        "        float l_mat[GP_MAX_Q * GP_MAX_Q];\n"
        "        float dq[GP_MAX_Q];\n"
        "        bool ok_cand = valid;\n"
        "        if (valid) {\n"
        "            device const float *mu = mean + ulong(idx) * q;\n"
        "            device const float *cm = cov + ulong(idx) * qq;\n"
        "            uint bad_nf = 0u, bad_rng = 0u;\n"
        "            float max_d = 0.0f;\n"
        "            for (uint r = 0u; r < q; r++) {\n"
        "                float mr = mu[r];\n"
        "                if (is_nf_f(mr) != 0u) bad_nf = 1u;\n"
        "                dq[r] = ((P.minimize != 0u) ? (P.f_best - mr) : (mr - P.f_best)) - P.xi;\n"
        "                float dg = cm[r * q + r];\n"
        "                if (is_nf_f(dg) != 0u) bad_nf = 1u;\n"
        "                if (dg > max_d) max_d = dg;\n"
        "                for (uint c = 0u; c < q; c++) if (is_nf_f(cm[r * q + c]) != 0u) bad_nf = 1u;\n"
        "            }\n"
        "            if (bad_nf != 0u) { local_err |= 1u; acq_out[idx] = 0.0f; ok_cand = false; }\n"
        "            else {\n"
        "                float neg_tol = -1e-5f * max(max_d, 1.0f);\n"
        "                for (uint r = 0u; r < q; r++) {\n"
        "                    for (uint c = 0u; c < r; c++) {\n"
        "                        float s = 0.5f * (cm[r * q + c] + cm[c * q + r]);\n"
        "                        for (uint t = 0u; t < c; t++) s = fma(-l_mat[r * q + t], l_mat[c * q + t], s);\n"
        "                        float lc = l_mat[c * q + c];\n"
        "                        l_mat[r * q + c] = (lc > 0.0f) ? (s / lc) : 0.0f;\n"
        "                    }\n"
        "                    float dv = cm[r * q + r];\n"
        "                    for (uint t = 0u; t < r; t++) { float lv = l_mat[r * q + t]; dv = fma(-lv, lv, dv); }\n"
        "                    if (dv < neg_tol) { bad_rng = 1u; break; }\n"
        "                    l_mat[r * q + r] = (dv > 0.0f) ? precise::sqrt(dv) : 0.0f;\n"
        "                    for (uint c = r + 1u; c < q; c++) l_mat[r * q + c] = 0.0f;\n"
        "                }\n"
        "                if (bad_rng != 0u) { local_err |= 2u; acq_out[idx] = 0.0f; ok_cand = false; }\n"
        "            }\n"
        "        }\n"
        "        float2 sum_imp = float2(0.0f);\n"
        "        for (uint s0 = 0u; s0 < n_mc; s0 += 64u) {\n"
        "            uint sc = min(64u, n_mc - s0);\n"
        "            for (uint e = lid; e < sc * q; e += QTG) {\n"
        "                sZ[e] = Z[ulong(s0) * q + e];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ok_cand) {\n"
        "                for (uint ls = 0u; ls < sc; ls++) {\n"
        "                    float best_imp = 0.0f;\n"
        "                    for (uint r = 0u; r < q; r++) {\n"
        "                        float lz = 0.0f;\n"
        "                        for (uint c = 0u; c <= r; c++) lz = fma(l_mat[r * q + c], sZ[ls * q + c], lz);\n"
        "                        float imp = fma(sign, lz, dq[r]);\n"
        "                        if (imp > best_imp) best_imp = imp;\n"
        "                    }\n"
        "                    sum_imp = df_add_f(sum_imp, best_imp);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (ok_cand) {\n"
        "            float val = (sum_imp.x + sum_imp.y) * inv_mc;\n"
        "            if (is_nf_f(val) != 0u) { local_err |= 1u; val = 0.0f; }\n"
        "            acq_out[idx] = val;\n"
        "            if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }\n"
        "        }\n"
        "    }\n"
        "    if (local_err != 0u) atomic_fetch_or_explicit(err, local_err, memory_order_relaxed);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float ov = simd_shuffle_down(bv, off);\n"
        "        uint oi = simd_shuffle_down(bi, off);\n"
        "        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
        "    }\n"
        "    if (sgl == 0u) { sg_v[sgid] = bv; sg_i[sgid] = bi; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float v = (sgl < 4u) ? sg_v[sgl] : -INFINITY;\n"
        "        uint ix = (sgl < 4u) ? sg_i[sgl] : 0xFFFFFFFFu;\n"
        "        for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "            float ov = simd_shuffle_down(v, off);\n"
        "            uint oi = simd_shuffle_down(ix, off);\n"
        "            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }\n"
        "        }\n"
        "        if (sgl == 0u) { part_v[tg] = v; part_i[tg] = ix; }\n"
        "    }\n"
        "}\n"
        "kernel void gp_acq_argmax_fin(device const float *part_v [[buffer(0)]],\n"
        "                              device const uint *part_i [[buffer(1)]],\n"
        "                              device PrepState *st [[buffer(2)]],\n"
        "                              device uint *best_idx_out [[buffer(3)]],\n"
        "                              device float *summary_out [[buffer(4)]],\n"
        "                              constant PAcq &P [[buffer(5)]],\n"
        "                              constant uint &has_sum [[buffer(6)]],\n"
        "                              uint lid [[thread_index_in_threadgroup]],\n"
        "                              uint sgl [[thread_index_in_simdgroup]],\n"
        "                              uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float sg_v[8];\n"
        "    threadgroup uint sg_i[8];\n"
        "    if (lid < 8u) { sg_v[lid] = -INFINITY; sg_i[lid] = 0xFFFFFFFFu; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float bv = -INFINITY; uint bi = 0xFFFFFFFFu;\n"
        "    for (uint i = lid; i < P.n_groups; i += GP_RED_TG) {\n"
        "        float v = part_v[i]; uint ix = part_i[i];\n"
        "        if (v > bv || (v == bv && ix < bi)) { bv = v; bi = ix; }\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float ov = simd_shuffle_down(bv, off);\n"
        "        uint oi = simd_shuffle_down(bi, off);\n"
        "        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
        "    }\n"
        "    if (sgl == 0u) { sg_v[sgid] = bv; sg_i[sgid] = bi; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float v = (sgl < 8u) ? sg_v[sgl] : -INFINITY;\n"
        "        uint ix = (sgl < 8u) ? sg_i[sgl] : 0xFFFFFFFFu;\n"
        "        for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "            float ov = simd_shuffle_down(v, off);\n"
        "            uint oi = simd_shuffle_down(ix, off);\n"
        "            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }\n"
        "        }\n"
        "        if (sgl == 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            uint out_i = (ef == 0u && ix != 0xFFFFFFFFu) ? ix : 0u;\n"
        "            float out_v = (ef == 0u && ix != 0xFFFFFFFFu) ? v : 0.0f;\n"
        "            st->s0_hi = out_v;\n"
        "            st->spd_fail = out_i;\n"
        "            if (P.has_best_idx != 0u) best_idx_out[0] = out_i;\n"
        "            if (has_sum != 0u) {\n"
        "                float code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
        "                summary_out[0] = out_v;\n"
        "                summary_out[1] = float(out_i);\n"
        "                summary_out[2] = 0.0f;\n"
        "                summary_out[3] = code;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n";

    NSMutableString *full = [[NSMutableString alloc] initWithCapacity:98304];
    [full appendString:[NSString stringWithUTF8String:src_part1]];
    [full appendString:build_gp_gemm_msl(0u, 0u, @"gp_gemm_nn_64x64")];
    [full appendString:build_gp_gemm_msl(0u, 1u, @"gp_gemm_nt_64x64")];
    [full appendString:build_gp_gemm_msl(1u, 0u, @"gp_gemm_tn_64x64")];
    [full appendString:[NSString stringWithUTF8String:src_part2]];
    [full appendString:[NSString stringWithUTF8String:src_part3]];
    return full;
}

// ---------------------------------------------------------------------------
// Per-Device Runtime-Compiled Metal Library & Pipeline Cache (ARC-Safe)
// ---------------------------------------------------------------------------

typedef struct gp_gpu_cache {
    uint64_t registry_id;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> prep_ls;
    id<MTLComputePipelineState> prep_center;
    id<MTLComputePipelineState> prep_scale;
    id<MTLComputePipelineState> prep_dispatch;
    id<MTLComputePipelineState> check_vec_finite;
    id<MTLComputePipelineState> check_tri_lower;
    id<MTLComputePipelineState> transpose_f32;
    id<MTLComputePipelineState> kernel_sgm;
    id<MTLComputePipelineState> kernel_direct;
    id<MTLComputePipelineState> kernel_summary;
    id<MTLComputePipelineState> mvm_sgm;
    id<MTLComputePipelineState> mvm_direct;
    id<MTLComputePipelineState> mvm_summary;
    id<MTLComputePipelineState> gemm_nn;
    id<MTLComputePipelineState> gemm_nt;
    id<MTLComputePipelineState> gemm_tn;
    id<MTLComputePipelineState> potf2_panel;
    id<MTLComputePipelineState> trsm_right_lt;
    id<MTLComputePipelineState> trsm_left_panel;
    id<MTLComputePipelineState> trsv_update;
    id<MTLComputePipelineState> zero_upper_tri;
    id<MTLComputePipelineState> set_identity;
    id<MTLComputePipelineState> copy_f32;
    id<MTLComputePipelineState> fit_lml_part;
    id<MTLComputePipelineState> fit_lml_fin;
    id<MTLComputePipelineState> fit_form_g;
    id<MTLComputePipelineState> fit_grad_sfsn;
    id<MTLComputePipelineState> fit_grad_ell_fast;
    id<MTLComputePipelineState> fit_grad_ell_direct;
    id<MTLComputePipelineState> matvec_row;
    id<MTLComputePipelineState> predict_var;
    id<MTLComputePipelineState> sym_sub_clamp;
    id<MTLComputePipelineState> predict_summary;
    id<MTLComputePipelineState> sgpr_scale_rows;
    id<MTLComputePipelineState> sgpr_accum_scalars;
    id<MTLComputePipelineState> sgpr_accum_c;
    id<MTLComputePipelineState> sgpr_finalize_a;
    id<MTLComputePipelineState> sgpr_elbo_fin;
    id<MTLComputePipelineState> sgpr_vfe_y_stats;
    id<MTLComputePipelineState> sgpr_vfe_scale_s;
    id<MTLComputePipelineState> sgpr_vfe_fin_a;
    id<MTLComputePipelineState> sgpr_syrk_splitk;
    id<MTLComputePipelineState> sgpr_syrk_reduce;
    id<MTLComputePipelineState> cg_init_vecs;
    id<MTLComputePipelineState> cg_piv_arg_part;
    id<MTLComputePipelineState> cg_piv_arg_fin;
    id<MTLComputePipelineState> cg_piv_col;
    id<MTLComputePipelineState> cg_woodbury_m;
    id<MTLComputePipelineState> cg_woodbury_chol;
    id<MTLComputePipelineState> cg_precond_u;
    id<MTLComputePipelineState> cg_precond_solve;
    id<MTLComputePipelineState> cg_precond_apply;
    id<MTLComputePipelineState> cg_dot_part;
    id<MTLComputePipelineState> cg_init_fin;
    id<MTLComputePipelineState> cg_step1_fin;
    id<MTLComputePipelineState> cg_upd_vr;
    id<MTLComputePipelineState> cg_step2_fin;
    id<MTLComputePipelineState> cg_step3_fin;
    id<MTLComputePipelineState> cg_upd_p;
    id<MTLComputePipelineState> cg_summary;
    id<MTLComputePipelineState> acq_build_z;
    id<MTLComputePipelineState> acq_eval_1d;
    id<MTLComputePipelineState> acq_eval_qei;
    id<MTLComputePipelineState> acq_argmax_fin;
    struct gp_gpu_cache *next;
} gp_gpu_cache;

static pthread_mutex_t g_gp_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static gp_gpu_cache *g_gp_cache_head = NULL;

static void clear_gp_cache(gp_gpu_cache *c)
{
    if (c == NULL) return;
    c->ro_dummy = nil;
    c->zero_u32 = nil;
    c->prep_ls = nil;
    c->prep_center = nil;
    c->prep_scale = nil;
    c->prep_dispatch = nil;
    c->check_vec_finite = nil;
    c->check_tri_lower = nil;
    c->transpose_f32 = nil;
    c->kernel_sgm = nil;
    c->kernel_direct = nil;
    c->kernel_summary = nil;
    c->mvm_sgm = nil;
    c->mvm_direct = nil;
    c->mvm_summary = nil;
    c->gemm_nn = nil;
    c->gemm_nt = nil;
    c->gemm_tn = nil;
    c->potf2_panel = nil;
    c->trsm_right_lt = nil;
    c->trsm_left_panel = nil;
    c->trsv_update = nil;
    c->zero_upper_tri = nil;
    c->set_identity = nil;
    c->copy_f32 = nil;
    c->fit_lml_part = nil;
    c->fit_lml_fin = nil;
    c->fit_form_g = nil;
    c->fit_grad_sfsn = nil;
    c->fit_grad_ell_fast = nil;
    c->fit_grad_ell_direct = nil;
    c->matvec_row = nil;
    c->predict_var = nil;
    c->sym_sub_clamp = nil;
    c->predict_summary = nil;
    c->sgpr_scale_rows = nil;
    c->sgpr_accum_scalars = nil;
    c->sgpr_accum_c = nil;
    c->sgpr_finalize_a = nil;
    c->sgpr_elbo_fin = nil;
    c->sgpr_vfe_y_stats = nil;
    c->sgpr_vfe_scale_s = nil;
    c->sgpr_vfe_fin_a = nil;
    c->sgpr_syrk_splitk = nil;
    c->sgpr_syrk_reduce = nil;
    c->cg_init_vecs = nil;
    c->cg_piv_arg_part = nil;
    c->cg_piv_arg_fin = nil;
    c->cg_piv_col = nil;
    c->cg_woodbury_m = nil;
    c->cg_woodbury_chol = nil;
    c->cg_precond_u = nil;
    c->cg_precond_solve = nil;
    c->cg_precond_apply = nil;
    c->cg_dot_part = nil;
    c->cg_init_fin = nil;
    c->cg_step1_fin = nil;
    c->cg_upd_vr = nil;
    c->cg_step2_fin = nil;
    c->cg_step3_fin = nil;
    c->cg_upd_p = nil;
    c->cg_summary = nil;
    c->acq_build_z = nil;
    c->acq_eval_1d = nil;
    c->acq_eval_qei = nil;
    c->acq_argmax_fin = nil;
}

static __attribute__((destructor)) void destroy_gp_gpu_caches(void)
{
    pthread_mutex_lock(&g_gp_cache_lock);
    gp_gpu_cache *cur = g_gp_cache_head;
    g_gp_cache_head = NULL;
    while (cur != NULL) {
        gp_gpu_cache *nxt = cur->next;
        clear_gp_cache(cur);
        free(cur);
        cur = nxt;
    }
    pthread_mutex_unlock(&g_gp_cache_lock);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msz,
                [[NSString stringWithFormat:@"missing MSL fn %@", name]
                    UTF8String]);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msz,
                err != nil ? [[err localizedDescription] UTF8String]
                           : "failed to compile Metal pipeline");
    }
    return pso;
}

static gp_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    const uint64_t rid = (uint64_t)dev.registryID;
    pthread_mutex_lock(&g_gp_cache_lock);
    for (gp_gpu_cache *c = g_gp_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == rid) {
            pthread_mutex_unlock(&g_gp_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    NSString *src = build_gp_msl_source();
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? [[err localizedDescription] UTF8String]
                           : "failed to compile GP Metal library");
        pthread_mutex_unlock(&g_gp_cache_lock);
        return NULL;
    }
    gp_gpu_cache *n = (gp_gpu_cache *)calloc(1u, sizeof *n);
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating GP pipeline cache");
        pthread_mutex_unlock(&g_gp_cache_lock);
        return NULL;
    }
    n->registry_id = rid;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModePrivate];
    n->zero_u32 = make_pso(dev, lib, @"gp_zero_u32", msg, msz);
    n->prep_ls = make_pso(dev, lib, @"gp_prep_ls", msg, msz);
    n->prep_center = make_pso(dev, lib, @"gp_prep_center", msg, msz);
    n->prep_scale = make_pso(dev, lib, @"gp_prep_scale", msg, msz);
    n->prep_dispatch = make_pso(dev, lib, @"gp_prep_dispatch", msg, msz);
    n->check_vec_finite = make_pso(dev, lib, @"gp_check_vec_finite", msg, msz);
    n->check_tri_lower = make_pso(dev, lib, @"gp_check_tri_lower", msg, msz);
    n->transpose_f32 = make_pso(dev, lib, @"gp_transpose_f32", msg, msz);
    n->kernel_sgm = make_pso(dev, lib, @"gp_kernel_sgm_f32", msg, msz);
    n->kernel_direct = make_pso(dev, lib, @"gp_kernel_direct_f32", msg, msz);
    n->kernel_summary = make_pso(dev, lib, @"gp_kernel_summary", msg, msz);
    n->mvm_sgm = make_pso(dev, lib, @"gp_mvm_sgm_f32", msg, msz);
    n->mvm_direct = make_pso(dev, lib, @"gp_mvm_direct_f32", msg, msz);
    n->mvm_summary = make_pso(dev, lib, @"gp_mvm_summary", msg, msz);
    n->gemm_nn = make_pso(dev, lib, @"gp_gemm_nn_64x64", msg, msz);
    n->gemm_nt = make_pso(dev, lib, @"gp_gemm_nt_64x64", msg, msz);
    n->gemm_tn = make_pso(dev, lib, @"gp_gemm_tn_64x64", msg, msz);
    n->potf2_panel = make_pso(dev, lib, @"gp_potf2_panel", msg, msz);
    n->trsm_right_lt = make_pso(dev, lib, @"gp_trsm_right_lt", msg, msz);
    n->trsm_left_panel = make_pso(dev, lib, @"gp_trsm_left_panel", msg, msz);
    n->trsv_update = make_pso(dev, lib, @"gp_trsv_update", msg, msz);
    n->zero_upper_tri = make_pso(dev, lib, @"gp_zero_upper_tri", msg, msz);
    n->set_identity = make_pso(dev, lib, @"gp_set_identity", msg, msz);
    n->copy_f32 = make_pso(dev, lib, @"gp_copy_f32", msg, msz);
    n->fit_lml_part = make_pso(dev, lib, @"gp_fit_lml_part", msg, msz);
    n->fit_lml_fin = make_pso(dev, lib, @"gp_fit_lml_fin", msg, msz);
    n->fit_form_g = make_pso(dev, lib, @"gp_fit_form_g", msg, msz);
    n->fit_grad_sfsn = make_pso(dev, lib, @"gp_fit_grad_sfsn", msg, msz);
    n->fit_grad_ell_fast = make_pso(dev, lib, @"gp_fit_grad_ell_fast", msg, msz);
    n->fit_grad_ell_direct =
        make_pso(dev, lib, @"gp_fit_grad_ell_direct", msg, msz);
    n->matvec_row = make_pso(dev, lib, @"gp_matvec_row", msg, msz);
    n->predict_var = make_pso(dev, lib, @"gp_predict_var", msg, msz);
    n->sym_sub_clamp = make_pso(dev, lib, @"gp_sym_sub_clamp", msg, msz);
    n->predict_summary = make_pso(dev, lib, @"gp_predict_summary", msg, msz);
    n->sgpr_scale_rows = make_pso(dev, lib, @"gp_sgpr_scale_rows", msg, msz);
    n->sgpr_accum_scalars =
        make_pso(dev, lib, @"gp_sgpr_accum_scalars", msg, msz);
    n->sgpr_accum_c = make_pso(dev, lib, @"gp_sgpr_accum_c", msg, msz);
    n->sgpr_finalize_a = make_pso(dev, lib, @"gp_sgpr_finalize_a", msg, msz);
    n->sgpr_elbo_fin = make_pso(dev, lib, @"gp_sgpr_elbo_fin", msg, msz);
    n->sgpr_vfe_y_stats = make_pso(dev, lib, @"gp_sgpr_vfe_y_stats", msg, msz);
    n->sgpr_vfe_scale_s = make_pso(dev, lib, @"gp_sgpr_vfe_scale_s", msg, msz);
    n->sgpr_vfe_fin_a = make_pso(dev, lib, @"gp_sgpr_vfe_fin_a", msg, msz);
    n->sgpr_syrk_splitk = make_pso(dev, lib, @"gp_syrk_tn_splitk", msg, msz);
    n->sgpr_syrk_reduce = make_pso(dev, lib, @"gp_syrk_reduce", msg, msz);
    n->cg_init_vecs = make_pso(dev, lib, @"gp_cg_init_vecs", msg, msz);
    n->cg_piv_arg_part = make_pso(dev, lib, @"gp_cg_piv_arg_part", msg, msz);
    n->cg_piv_arg_fin = make_pso(dev, lib, @"gp_cg_piv_arg_fin", msg, msz);
    n->cg_piv_col = make_pso(dev, lib, @"gp_cg_piv_col", msg, msz);
    n->cg_woodbury_m = make_pso(dev, lib, @"gp_cg_woodbury_m", msg, msz);
    n->cg_woodbury_chol = make_pso(dev, lib, @"gp_cg_woodbury_chol", msg, msz);
    n->cg_precond_u = make_pso(dev, lib, @"gp_cg_precond_u", msg, msz);
    n->cg_precond_solve = make_pso(dev, lib, @"gp_cg_precond_solve", msg, msz);
    n->cg_precond_apply = make_pso(dev, lib, @"gp_cg_precond_apply", msg, msz);
    n->cg_dot_part = make_pso(dev, lib, @"gp_cg_dot_part", msg, msz);
    n->cg_init_fin = make_pso(dev, lib, @"gp_cg_init_fin", msg, msz);
    n->cg_step1_fin = make_pso(dev, lib, @"gp_cg_step1_fin", msg, msz);
    n->cg_upd_vr = make_pso(dev, lib, @"gp_cg_upd_vr", msg, msz);
    n->cg_step2_fin = make_pso(dev, lib, @"gp_cg_step2_fin", msg, msz);
    n->cg_step3_fin = make_pso(dev, lib, @"gp_cg_step3_fin", msg, msz);
    n->cg_upd_p = make_pso(dev, lib, @"gp_cg_upd_p", msg, msz);
    n->cg_summary = make_pso(dev, lib, @"gp_cg_summary", msg, msz);
    n->acq_build_z = make_pso(dev, lib, @"gp_acq_build_z", msg, msz);
    n->acq_eval_1d = make_pso(dev, lib, @"gp_acq_eval_1d", msg, msz);
    n->acq_eval_qei = make_pso(dev, lib, @"gp_acq_eval_qei", msg, msz);
    n->acq_argmax_fin = make_pso(dev, lib, @"gp_acq_argmax_fin", msg, msz);

    const int ok =
        (n->ro_dummy != nil && n->zero_u32 != nil && n->prep_ls != nil &&
         n->prep_center != nil && n->prep_scale != nil &&
         n->prep_dispatch != nil &&
         n->check_vec_finite != nil && n->check_tri_lower != nil &&
         n->transpose_f32 != nil && n->kernel_sgm != nil &&
         n->kernel_direct != nil && n->kernel_summary != nil &&
         n->mvm_sgm != nil && n->mvm_direct != nil && n->mvm_summary != nil &&
         n->gemm_nn != nil && n->gemm_nt != nil && n->gemm_tn != nil &&
         n->potf2_panel != nil && n->trsm_right_lt != nil &&
         n->trsm_left_panel != nil && n->trsv_update != nil &&
         n->zero_upper_tri != nil && n->set_identity != nil &&
         n->copy_f32 != nil && n->fit_lml_part != nil &&
         n->fit_lml_fin != nil && n->fit_form_g != nil &&
         n->fit_grad_sfsn != nil && n->fit_grad_ell_fast != nil &&
         n->fit_grad_ell_direct != nil && n->matvec_row != nil &&
         n->predict_var != nil && n->sym_sub_clamp != nil &&
         n->predict_summary != nil && n->sgpr_scale_rows != nil &&
         n->sgpr_accum_scalars != nil && n->sgpr_accum_c != nil &&
         n->sgpr_finalize_a != nil && n->sgpr_elbo_fin != nil &&
         n->sgpr_vfe_y_stats != nil && n->sgpr_vfe_scale_s != nil &&
         n->sgpr_vfe_fin_a != nil && n->sgpr_syrk_splitk != nil &&
         n->sgpr_syrk_reduce != nil &&
         n->cg_init_vecs != nil && n->cg_piv_arg_part != nil &&
         n->cg_piv_arg_fin != nil && n->cg_piv_col != nil &&
         n->cg_woodbury_m != nil && n->cg_woodbury_chol != nil &&
         n->cg_precond_u != nil && n->cg_precond_solve != nil &&
         n->cg_precond_apply != nil && n->cg_dot_part != nil &&
         n->cg_init_fin != nil && n->cg_step1_fin != nil &&
         n->cg_upd_vr != nil && n->cg_step2_fin != nil &&
         n->cg_step3_fin != nil && n->cg_upd_p != nil && n->cg_summary != nil &&
         n->acq_build_z != nil && n->acq_eval_1d != nil &&
         n->acq_eval_qei != nil && n->acq_argmax_fin != nil);
    if (!ok) {
        clear_gp_cache(n);
        free(n);
        pthread_mutex_unlock(&g_gp_cache_lock);
        return NULL;
    }
    n->next = g_gp_cache_head;
    g_gp_cache_head = n;
    pthread_mutex_unlock(&g_gp_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    GP_SC_INV_LS = 0,
    GP_SC_XS = 1,
    GP_SC_NX = 2,
    GP_SC_YS = 3,
    GP_SC_NY = 4,
    GP_SC_AUX0 = 5, // Psi / K_star / K_tile / R / Z_tab
    GP_SC_AUX1 = 6, // Linv / V1 / B_tile / Z_vec / part_v
    GP_SC_AUX2 = 7, // Kinv / V2 / y_sc / P_vec / part_i
    GP_SC_AUX3 = 8, // H / VtV / row_stats / Q_vec
    GP_SC_AUX4 = 9, // g_row / Lm_inv / Lr_mat
    GP_SC_AUX5 = 10,// tr_part / Lm_inv_t / diag
    GP_SC_AUX6 = 11,// red_part / Cr / U_mat
    GP_SC_AUX7 = 12,// dummy_write (never ro_dummy!) / part_b2 / part_rz
    GP_SC_AUX8 = 13,// part_pq / part_r2 / part_rzn
    GP_SC_PRIV_COUNT = 14
};

enum {
    GP_SC_SH_STATE = 0, // PrepState / CgState
    GP_SC_SH_A_DF = 1,  // SGPR float2 A_acc[M*M] (shared for HETERO merge!)
    GP_SC_SH_C_DF = 2,  // SGPR float2 c_acc[M] (shared for HETERO merge!)
    GP_SC_SH_LM_T = 3,  // SGPR shared Lm_inv_t[M*M] for HETERO
    GP_SC_SH_COUNT = 4
};

@interface BmGpScratch : NSObject {
  @public
    id<MTLBuffer> _priv[GP_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[GP_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmGpScratch
- (void)dealloc
{
    for (int i = 0; i < GP_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < GP_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmGpScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmGpScratch *sc, id<MTLDevice> dev, int slot, size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmGpScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmGpScratch *> *_slots;
}
- (BmGpScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmGpScratch *)sc;
@end

@implementation BmGpScratchPool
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
- (BmGpScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmGpScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmGpScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmGpScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmGpScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine Handle, Spin-Wait, & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    GP_OP_KERNEL = 0,
    GP_OP_MVM = 1,
    GP_OP_PREDICT = 2,
    GP_OP_SGPR_FIT = 3,
    GP_OP_SGPR_PRED = 4,
    GP_OP_ACQ = 5,
    GP_OP_COUNT = 6
};

typedef struct gp_hetero_state {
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
} gp_hetero_state;

struct bm_gpu_gp {
    bm_gp_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    gp_gpu_cache *cache;
    BmGpScratch *sync_scratch;
    BmGpScratchPool *encode_pool;
    float user_split_frac;
    gp_hetero_state hetero[GP_OP_COUNT];
    double *het_a_cpu;
    size_t het_a_cap;
    double *het_c_cpu;
    size_t het_c_cap;
    float *het_lm_inv;
    size_t het_lm_cap;
    pthread_mutex_t lock;
};

static pthread_mutex_t g_gp_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static gp_gpu_cache *lazy_cache_build(bm_gpu_gp *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    gp_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_gp_build_lock);
    if (c->cache == NULL) {
        gp_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    gp_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_gp_build_lock);
    return out;
}

static gp_gpu_cache *lazy_cache_get(const bm_gpu_gp *ctx_in)
{
    return lazy_cache_build((bm_gpu_gp *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_gp *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + GP_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_gp *eng, id<MTLCommandBuffer> cb,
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
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * GP_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot =
            GP_HETERO_RATE_WEIGHT * cur + (1.0 - GP_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > GP_HETERO_OH_CAP_NS) ns = GP_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_gp *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    gp_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < GP_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_gp *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    gp_hetero_state *tr = &eng->hetero[op];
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
        if (f < GP_HETERO_MIN_FRAC) f = GP_HETERO_MIN_FRAC;
        if (f > GP_HETERO_MAX_FRAC) f = GP_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > GP_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_gp *eng, int op, uint64_t key, double gpu_work,
                          double cpu_work, uint64_t commit_uptime_ns,
                          id<MTLCommandBuffer> cb, uint64_t cpu_dur_ns,
                          uint64_t gpu_wall_ns, int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) return;
    gp_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) return;
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    const double total_work = gpu_work + cpu_work;
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            update_rate(&tr->gpu_rate, gpu_work, ge - gs);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < GP_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u && tr->early_streak >= 2u) {
                tr->recal = 1u;
                tr->recal_done = 1u;
                tr->early_streak = 0u;
            } else {
                double f = tr->gpu_frac + 0.02;
                if (f > GP_HETERO_MAX_FRAC) f = GP_HETERO_MAX_FRAC;
                tr->gpu_frac = f;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        if (gpu_wall_ns > cpu_dur_ns + cpu_dur_ns / 8u &&
            tr->gpu_frac > GP_HETERO_MIN_FRAC) {
            double ratio = (double)cpu_dur_ns / (double)gpu_wall_ns;
            double f = tr->gpu_frac * (0.75 + 0.25 * ratio);
            if (f < GP_HETERO_MIN_FRAC) f = GP_HETERO_MIN_FRAC;
            if (fabs(f - tr->gpu_frac) > GP_HETERO_HYSTERESIS) {
                tr->gpu_frac = f;
            }
        } else if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 &&
                   total_work > 0.0) {
            const double denom = tr->gpu_rate + tr->cpu_rate;
            double f = (tr->gpu_rate / denom) *
                       (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
            if (f <= 0.0) {
                tr->gpu_frac = 0.0;
            } else {
                if (f < GP_HETERO_MIN_FRAC) f = GP_HETERO_MIN_FRAC;
                if (f > GP_HETERO_MAX_FRAC) f = GP_HETERO_MAX_FRAC;
                if (fabs(f - tr->gpu_frac) > GP_HETERO_HYSTERESIS) {
                    tr->gpu_frac = f;
                }
            }
        }
    }
}

static uint32_t choose_hetero_gpu_items(uint32_t total, double frac,
                                        uint64_t step, uint32_t min_cpu)
{
    if (frac <= 0.0 || total <= step + min_cpu) {
        return 0u;
    }
    uint64_t raw = (uint64_t)llround((double)total * frac);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    uint64_t max_gpu = (uint64_t)total - (uint64_t)min_cpu;
    max_gpu = (max_gpu / step) * step;
    if (max_gpu < step) {
        return 0u;
    }
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_status state_err_to_status(uint32_t ef)
{
    if ((ef & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((ef & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_gpu_gp_create(void *device, void *queue, bm_gp_mode mode,
                           bm_gpu_gp **out, char *message, size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_gp_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "command queue device does not match device");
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
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size,
                    "failed to create Metal shared event");
            return BM_ERR_METAL;
        }
        bm_gpu_gp *eng = (bm_gpu_gp *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_gp");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->sync_scratch = [[BmGpScratch alloc] init];
        eng->encode_pool = [[BmGpScratchPool alloc] init];
        eng->user_split_frac = 0.0f;
        if (eng->sync_scratch == nil || eng->encode_pool == nil) {
            eng->dev = nil;
            eng->queue = nil;
            eng->event = nil;
            eng->sync_scratch = nil;
            eng->encode_pool = nil;
            free(eng);
            set_msg(message, message_size, "out of memory for GP scratch pool");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_GP_CPU && mode != BM_GP_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_gp_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_gp_free(bm_gpu_gp *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        free(ctx->het_a_cpu);
        free(ctx->het_c_cpu);
        free(ctx->het_lm_inv);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_gp_set_split(bm_gpu_gp *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Metal Encoding Helpers (Caller checks PSO TG widths & allocates
// scratch BEFORE opening the compute encoder!)
// ---------------------------------------------------------------------------

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, gp_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint32_t cnt)
{
    if (cnt == 0u) return;
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&cnt length:sizeof cnt atIndex:1];
    [enc dispatchThreads:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
}

static void enc_check_vec_finite(id<MTLComputeCommandEncoder> enc,
                                 gp_gpu_cache *c, id<MTLBuffer> v, size_t off,
                                 id<MTLBuffer> st_buf, uint32_t n)
{
    if (n == 0u) return;
    [enc setComputePipelineState:c->check_vec_finite];
    [enc setBuffer:v offset:off atIndex:0];
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&n length:sizeof n atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
}

static void enc_check_tri_lower(id<MTLComputeCommandEncoder> enc,
                                gp_gpu_cache *c, id<MTLBuffer> l_b, size_t off,
                                id<MTLBuffer> st_buf, uint32_t n)
{
    [enc setComputePipelineState:c->check_tri_lower];
    [enc setBuffer:l_b offset:off atIndex:0];
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&n length:sizeof n atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, n, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
}

static void enc_transpose_f32(id<MTLComputeCommandEncoder> enc, gp_gpu_cache *c,
                              id<MTLBuffer> src, size_t soff, id<MTLBuffer> dst,
                              size_t doff, uint32_t rows, uint32_t cols)
{
    uint32_t rc[2] = {rows, cols};
    [enc setComputePipelineState:c->transpose_f32];
    [enc setBuffer:src offset:soff atIndex:0];
    [enc setBuffer:dst offset:doff atIndex:1];
    [enc setBytes:rc length:sizeof rc atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((cols + 15u) / 16u,
                                          (rows + 15u) / 16u, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
}

static void enc_gemm_64x64(id<MTLComputeCommandEncoder> enc, gp_gpu_cache *c,
                           uint32_t ta, uint32_t tb, uint32_t mode, uint32_t m,
                           uint32_t n, uint32_t k, id<MTLBuffer> a, size_t aoff,
                           uint32_t lda, id<MTLBuffer> b, size_t boff,
                           uint32_t ldb, id<MTLBuffer> dst, size_t doff,
                           uint32_t ldc, id<MTLBuffer> dst_df, size_t df_off,
                           id<MTLBuffer> st_buf, uint32_t row_base,
                           uint32_t col_base)
{
    if (m == 0u || n == 0u || k == 0u) return;
    id<MTLComputePipelineState> pso =
        (ta == 0u && tb == 0u) ? c->gemm_nn
                               : ((ta == 0u && tb == 1u) ? c->gemm_nt : c->gemm_tn);
    const uint32_t tm = (m + 63u) / 64u;
    const uint32_t tn = (n + 63u) / 64u;
    gpu_gemm_p gp = {m,        n,    k,  lda, ldb, ldc,  tm,
                     tn,       row_base, col_base, ta, tb, mode, 0u};
    [enc setComputePipelineState:pso];
    [enc setBuffer:a offset:aoff atIndex:0];
    [enc setBuffer:b offset:boff atIndex:1];
    [enc setBuffer:dst offset:doff atIndex:2];
    [enc setBuffer:dst_df offset:df_off atIndex:3];
    [enc setBytes:&gp length:sizeof gp atIndex:4];
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(tm * tn, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

static void enc_potrf_lower(id<MTLComputeCommandEncoder> enc, gp_gpu_cache *c,
                            id<MTLBuffer> a, size_t aoff, id<MTLBuffer> st_buf,
                            id<MTLBuffer> dummy_w, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k += GP_PANEL_NB) {
        const uint32_t jb = (k + GP_PANEL_NB < n) ? GP_PANEL_NB : (n - k);
        gpu_panel_p pp = {n, n, k, jb, n, n, 0u, 0u};
        [enc setComputePipelineState:c->potf2_panel];
        [enc setBuffer:a offset:aoff atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&pp length:sizeof pp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        if (k + jb < n) {
            const uint32_t rem = n - (k + jb);
            [enc setComputePipelineState:c->trsm_right_lt];
            [enc setBuffer:a offset:aoff atIndex:0];
            [enc setBuffer:a offset:aoff atIndex:1];
            [enc setBuffer:st_buf offset:0u atIndex:2];
            [enc setBytes:&pp length:sizeof pp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((rem + 127u) / 128u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            // Trailing SYRK: A[k+jb:, k+jb:] -= A[k+jb:, k:k+jb] * A[k+jb:, k:k+jb]^T
            const size_t sub_a_off =
                aoff + ((size_t)(k + jb) * n + k) * sizeof(float);
            const size_t sub_c_off =
                aoff + ((size_t)(k + jb) * n + (k + jb)) * sizeof(float);
            enc_gemm_64x64(enc, c, 0u, 1u, 2u, rem, rem, jb, a, sub_a_off, n, a,
                           sub_a_off, n, a, sub_c_off, n, dummy_w, 0u, st_buf,
                           k + jb, k + jb);
        }
    }
    [enc setComputePipelineState:c->zero_upper_tri];
    [enc setBuffer:a offset:aoff atIndex:0];
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&n length:sizeof n atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, n, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
}

// Blocked left lower TRSV (nrhs == 1): solves L * x = x (trans=0) or L^T * x = x (trans=1).
static void enc_trsv_lower(id<MTLComputeCommandEncoder> enc, gp_gpu_cache *c,
                           id<MTLBuffer> l_b, size_t loff, id<MTLBuffer> x_b,
                           size_t xoff, id<MTLBuffer> st_buf, uint32_t n,
                           uint32_t trans)
{
    if (trans == 0u) {
        for (uint32_t k = 0u; k < n; k += GP_PANEL_NB) {
            const uint32_t jb = (k + GP_PANEL_NB < n) ? GP_PANEL_NB : (n - k);
            gpu_panel_p pp = {n, 1u, k, jb, n, 1u, 0u, 0u};
            [enc setComputePipelineState:c->trsm_left_panel];
            [enc setBuffer:l_b offset:loff atIndex:0];
            [enc setBuffer:x_b offset:xoff atIndex:1];
            [enc setBuffer:st_buf offset:0u atIndex:2];
            [enc setBytes:&pp length:sizeof pp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            if (k + jb < n) {
                const uint32_t rem = n - (k + jb);
                [enc setComputePipelineState:c->trsv_update];
                [enc setBuffer:l_b offset:loff atIndex:0];
                [enc setBuffer:x_b offset:xoff atIndex:1];
                [enc setBuffer:st_buf offset:0u atIndex:2];
                [enc setBytes:&pp length:sizeof pp atIndex:3];
                [enc dispatchThreads:MTLSizeMake(rem, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
            }
        }
    } else {
        uint32_t k_end = n;
        while (k_end > 0u) {
            uint32_t k = (k_end > GP_PANEL_NB) ? (k_end - GP_PANEL_NB) : 0u;
            uint32_t jb = k_end - k;
            gpu_panel_p pp = {n, 1u, k, jb, n, 1u, 1u, 0u};
            [enc setComputePipelineState:c->trsm_left_panel];
            [enc setBuffer:l_b offset:loff atIndex:0];
            [enc setBuffer:x_b offset:xoff atIndex:1];
            [enc setBuffer:st_buf offset:0u atIndex:2];
            [enc setBytes:&pp length:sizeof pp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            if (k > 0u) {
                [enc setComputePipelineState:c->trsv_update];
                [enc setBuffer:l_b offset:loff atIndex:0];
                [enc setBuffer:x_b offset:xoff atIndex:1];
                [enc setBuffer:st_buf offset:0u atIndex:2];
                [enc setBytes:&pp length:sizeof pp atIndex:3];
                [enc dispatchThreads:MTLSizeMake(k, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
            }
            k_end = k;
        }
    }
}

// Blocked left lower TRSM: solves L * B = B [n x cols].
// If lower_tri_rhs != 0 (for B = I_n -> L^{-1}), restricts trailing updates
// to columns [0, k + jb) for exact (1/3) n^3 triangular complexity.
static void enc_trsm_left_lower(id<MTLComputeCommandEncoder> enc,
                                gp_gpu_cache *c, id<MTLBuffer> l_b, size_t loff,
                                id<MTLBuffer> b_b, size_t boff,
                                id<MTLBuffer> st_buf, id<MTLBuffer> dummy_w,
                                uint32_t n, uint32_t cols, int lower_tri_rhs)
{
    for (uint32_t k = 0u; k < n; k += GP_PANEL_NB) {
        const uint32_t jb = (k + GP_PANEL_NB < n) ? GP_PANEL_NB : (n - k);
        const uint32_t active_cols = lower_tri_rhs ? (k + jb) : cols;
        gpu_panel_p pp = {n, active_cols, k, jb, n, cols, 0u, 0u};
        [enc setComputePipelineState:c->trsm_left_panel];
        [enc setBuffer:l_b offset:loff atIndex:0];
        [enc setBuffer:b_b offset:boff atIndex:1];
        [enc setBuffer:st_buf offset:0u atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((active_cols + 127u) / 128u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        if (k + jb < n) {
            const uint32_t rem = n - (k + jb);
            const size_t l_sub =
                loff + ((size_t)(k + jb) * n + k) * sizeof(float);
            const size_t b_top = boff + (size_t)k * cols * sizeof(float);
            const size_t b_bot =
                boff + (size_t)(k + jb) * cols * sizeof(float);
            enc_gemm_64x64(enc, c, 0u, 0u, 1u, rem, active_cols, jb, l_b, l_sub,
                           n, b_b, b_top, cols, b_b, b_bot, cols, dummy_w, 0u,
                           st_buf, 0u, 0u);
        }
    }
}

static void enc_prep_xy(id<MTLComputeCommandEncoder> enc, gp_gpu_cache *c,
                        BmGpScratch *sc, id<MTLBuffer> x_b, size_t x_off,
                        id<MTLBuffer> y_b, size_t y_off, id<MTLBuffer> ls_b,
                        size_t ls_off, uint32_t n, uint32_t m, uint32_t d,
                        const bm_gp_kernel_params *kp, uint32_t sgm_gx,
                        uint32_t sgm_gy, uint32_t dir_gx, uint32_t dir_gy,
                        int zero_state)
{
    id<MTLBuffer> st_b = sc->_sh[GP_SC_SH_STATE];
    if (zero_state) {
        enc_zero_u32(enc, c, st_b, 0u,
                     (uint32_t)(sizeof(gpu_prep_state) / sizeof(uint32_t)));
    }
    const int has_y = (y_b != nil && (y_b != x_b || y_off != x_off)) ? 1 : 0;
    gpu_prep_p pp = {n,
                     m,
                     d,
                     (uint32_t)kp->type,
                     ls_b != nil ? 1u : 0u,
                     (uint32_t)has_y,
                     sgm_gx,
                     sgm_gy,
                     dir_gx,
                     dir_gy,
                     kp->lengthscale,
                     0.0f};
    [enc setComputePipelineState:c->prep_ls];
    [enc setBuffer:(ls_b != nil ? ls_b : c->ro_dummy)
            offset:(ls_b != nil ? ls_off : 0u)
           atIndex:0];
    [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&pp length:sizeof pp atIndex:3];
    [enc dispatchThreads:MTLSizeMake(d, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    const size_t center_off = (size_t)d * sizeof(float);
    uint32_t nd[2] = {n, d};
    [enc setComputePipelineState:c->prep_center];
    [enc setBuffer:x_b offset:x_off atIndex:0];
    [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:center_off atIndex:1];
    [enc setBytes:nd length:sizeof nd atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(d, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->prep_scale];
    [enc setBuffer:x_b offset:x_off atIndex:0];
    [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:center_off atIndex:1];
    [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[GP_SC_XS] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[GP_SC_NX] offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBuffer:st_b offset:4u atIndex:6];
    [enc setBytes:nd length:sizeof nd atIndex:7];
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    if (has_y) {
        uint32_t md[2] = {m, d};
        [enc setComputePipelineState:c->prep_scale];
        [enc setBuffer:y_b offset:y_off atIndex:0];
        [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:center_off atIndex:1];
        [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[GP_SC_YS] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[GP_SC_NY] offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBuffer:st_b offset:4u atIndex:6];
        [enc setBytes:md length:sizeof md atIndex:7];
        [enc dispatchThreads:MTLSizeMake(m, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
    }

    [enc setComputePipelineState:c->prep_dispatch];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBytes:&pp length:sizeof pp atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void enc_kernel_dispatch(
    id<MTLComputeCommandEncoder> enc, gp_gpu_cache *c, BmGpScratch *sc,
    id<MTLBuffer> x_b, size_t x_off, id<MTLBuffer> y_b, size_t y_off,
    id<MTLBuffer> k_b, size_t k_off, id<MTLBuffer> psi_b, size_t psi_off,
    uint32_t r_start, uint32_t r_end, uint32_t n, uint32_t m, uint32_t d,
    uint32_t k_row_base, const bm_gp_kernel_params *kp, uint32_t kflags)
{
    id<MTLBuffer> st_b = sc->_sh[GP_SC_SH_STATE];
    const int has_y = (y_b != nil && (y_b != x_b || y_off != x_off)) ? 1 : 0;
    const uint32_t rows = r_end - r_start;
    const uint32_t tm = (rows + 63u) / 64u;
    const uint32_t tn = (m + 63u) / 64u;
    const float sf2 = kp->signal_std * kp->signal_std;
    const float sn2 =
        ((kflags & 1u) != 0u) ? (kp->noise_std * kp->noise_std) : 0.0f;
    const float inv_2a =
        (kp->type == BM_GP_KERNEL_RQ) ? (0.5f / kp->rq_alpha) : 0.0f;
    gpu_kern_p p = {r_start, r_end, n,   m,   d,         (uint32_t)kp->type,
                    kflags,  tm,    tn,  k_row_base, sf2,       sn2,
                    kp->rq_alpha, inv_2a};
    id<MTLBuffer> psi_use =
        (psi_b != nil) ? psi_b : sc->_priv[GP_SC_AUX7];
    const size_t psi_use_off = (psi_b != nil) ? psi_off : 0u;

    [enc setComputePipelineState:c->kernel_sgm];
    [enc setBuffer:sc->_priv[GP_SC_XS] offset:0u atIndex:0];
    [enc setBuffer:(has_y ? sc->_priv[GP_SC_YS] : sc->_priv[GP_SC_XS])
            offset:0u
           atIndex:1];
    [enc setBuffer:sc->_priv[GP_SC_NX] offset:0u atIndex:2];
    [enc setBuffer:(has_y ? sc->_priv[GP_SC_NY] : sc->_priv[GP_SC_NX])
            offset:0u
           atIndex:3];
    [enc setBuffer:k_b offset:k_off atIndex:4];
    [enc setBuffer:psi_use offset:psi_use_off atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc setBuffer:st_b offset:0u atIndex:7];
    [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                           indirectBufferOffset:offsetof(gpu_prep_state, ind_sgm)
                          threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:c->kernel_direct];
    [enc setBuffer:x_b offset:x_off atIndex:0];
    [enc setBuffer:(has_y ? y_b : x_b) offset:(has_y ? y_off : x_off) atIndex:1];
    [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:2];
    [enc setBuffer:k_b offset:k_off atIndex:3];
    [enc setBuffer:psi_use offset:psi_use_off atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setBuffer:st_b offset:0u atIndex:6];
    [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                           indirectBufferOffset:offsetof(gpu_prep_state, ind_dir)
                          threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
}

// ---------------------------------------------------------------------------
// PSO Exact Threadgroup-Width Guards (Checked BEFORE Opening Any Encoder!)
// ---------------------------------------------------------------------------

static bm_status check_prep_kernel_psos(gp_gpu_cache *c)
{
    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->prep_ls, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->prep_center, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->prep_scale, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->prep_dispatch, 1u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->kernel_sgm, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->kernel_direct, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->kernel_summary, GP_RED_TG)) != BM_OK) return st;
    return BM_OK;
}

static bm_status check_mvm_psos(gp_gpu_cache *c)
{
    bm_status st = check_prep_kernel_psos(c);
    if (st != BM_OK) return st;
    if ((st = check_pso_tg(c->check_vec_finite, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->mvm_sgm, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->mvm_direct, 64u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->mvm_summary, GP_RED_TG)) != BM_OK) return st;
    return BM_OK;
}

static bm_status check_linalg_psos(gp_gpu_cache *c)
{
    bm_status st = check_prep_kernel_psos(c);
    if (st != BM_OK) return st;
    if ((st = check_pso_tg(c->check_vec_finite, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->check_tri_lower, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->transpose_f32, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->gemm_nn, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->gemm_nt, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->gemm_tn, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->potf2_panel, 64u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->trsm_right_lt, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->trsm_left_panel, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->trsv_update, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->zero_upper_tri, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->set_identity, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->copy_f32, GP_RED_TG)) != BM_OK) return st;
    return BM_OK;
}

static bm_status check_fit_psos(gp_gpu_cache *c)
{
    bm_status st = check_linalg_psos(c);
    if (st != BM_OK) return st;
    if ((st = check_pso_tg(c->fit_lml_part, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->fit_lml_fin, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->fit_form_g, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->fit_grad_sfsn, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->fit_grad_ell_fast, GP_RED_TG)) != BM_OK)
        return st;
    if ((st = check_pso_tg(c->fit_grad_ell_direct, GP_RED_TG)) != BM_OK)
        return st;
    return BM_OK;
}

static bm_status check_predict_psos(gp_gpu_cache *c)
{
    bm_status st = check_linalg_psos(c);
    if (st != BM_OK) return st;
    if ((st = check_pso_tg(c->matvec_row, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->predict_var, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sym_sub_clamp, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->predict_summary, GP_RED_TG)) != BM_OK) return st;
    return BM_OK;
}

static bm_status check_sgpr_psos(gp_gpu_cache *c)
{
    bm_status st = check_linalg_psos(c);
    if (st != BM_OK) return st;
    if ((st = check_pso_tg(c->sgpr_scale_rows, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgpr_accum_scalars, GP_RED_TG)) != BM_OK)
        return st;
    if ((st = check_pso_tg(c->sgpr_accum_c, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgpr_finalize_a, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgpr_elbo_fin, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgpr_vfe_y_stats, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgpr_vfe_scale_s, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgpr_vfe_fin_a, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgpr_syrk_splitk, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgpr_syrk_reduce, 256u)) != BM_OK) return st;
    return BM_OK;
}

static bm_status check_cg_psos(gp_gpu_cache *c)
{
    bm_status st = check_mvm_psos(c);
    if (st != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_init_vecs, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_piv_arg_part, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_piv_arg_fin, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_piv_col, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_woodbury_m, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_woodbury_chol, 1u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_precond_u, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_precond_solve, 64u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_precond_apply, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_dot_part, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_init_fin, 1u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_step1_fin, 1u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_upd_vr, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_step2_fin, 1u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_step3_fin, 1u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_upd_p, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cg_summary, 1u)) != BM_OK) return st;
    return BM_OK;
}

static bm_status check_acq_psos(gp_gpu_cache *c)
{
    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->acq_build_z, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->acq_eval_1d, GP_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->acq_eval_qei, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->acq_argmax_fin, GP_RED_TG)) != BM_OK) return st;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Core Encoders (Used by both _encode and sync GPU paths)
// ---------------------------------------------------------------------------

static bm_status encode_kernel_impl(
    bm_gpu_gp *eng, id<MTLCommandBuffer> cb, BmGpScratch *sc,
    const bm_gp_kernel_desc *desc, id<MTLBuffer> x_b, size_t x_off,
    id<MTLBuffer> y_b, size_t y_off, id<MTLBuffer> ls_b, size_t ls_off,
    id<MTLBuffer> k_b, size_t k_off, id<MTLBuffer> sum_b, size_t sum_off,
    uint32_t r_start, uint32_t r_end, int mirror_sym)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_prep_kernel_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t n = desc->n, m = desc->m, d = desc->d;
    const int sym = (desc->flags & BM_GP_KERNEL_SYMMETRIC) != 0u;
    const int has_y = (!sym && (y_b != x_b || y_off != x_off)) ? 1 : 0;

    if (!ensure_sh(sc, eng->dev, GP_SC_SH_STATE, sizeof(gpu_prep_state)) ||
        !ensure_priv(sc, eng->dev, GP_SC_INV_LS, (size_t)2u * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_XS, (size_t)n * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_NX, (size_t)n * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX7, 64u) ||
        (has_y &&
         (!ensure_priv(sc, eng->dev, GP_SC_YS, (size_t)m * d * sizeof(float)) ||
          !ensure_priv(sc, eng->dev, GP_SC_NY, (size_t)m * sizeof(float))))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const uint32_t rows = r_end - r_start;
    const uint32_t sgm_gx = ((rows + 63u) / 64u) * ((m + 63u) / 64u);
    const uint32_t dir_gx = (m + 31u) / 32u;
    const uint32_t dir_gy = (rows + 31u) / 32u;
    enc_prep_xy(enc, lazy_cache_get(eng), sc, x_b, x_off, sym ? x_b : y_b,
                sym ? x_off : y_off, ls_b, ls_off, n, m, d, &desc->kernel,
                sgm_gx, 1u, dir_gx, dir_gy, 1);

    uint32_t kflags = desc->flags & 3u;
    if (mirror_sym) kflags |= 8u;
    enc_kernel_dispatch(enc, lazy_cache_get(eng), sc, x_b, x_off, sym ? x_b : y_b,
                        sym ? x_off : y_off, k_b, k_off, nil, 0u, r_start,
                        r_end, n, m, d, 0u, &desc->kernel, kflags);

    if (sum_b != nil) {
        gpu_kern_p kp = {r_start, r_end, n, m, d, (uint32_t)desc->kernel.type,
                         kflags,  0u,    0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
        [enc setComputePipelineState:lazy_cache_get(eng)->kernel_summary];
        [enc setBuffer:k_b offset:k_off atIndex:0];
        [enc setBuffer:sc->_sh[GP_SC_SH_STATE] offset:0u atIndex:1];
        [enc setBuffer:sum_b offset:sum_off atIndex:2];
        [enc setBytes:&kp length:sizeof kp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_mvm_impl(bm_gpu_gp *eng, id<MTLCommandBuffer> cb,
                                 BmGpScratch *sc, const bm_gp_mvm_desc *desc,
                                 id<MTLBuffer> x_b, size_t x_off,
                                 id<MTLBuffer> ls_b, size_t ls_off,
                                 id<MTLBuffer> v_b, size_t v_off,
                                 id<MTLBuffer> y_b, size_t y_off,
                                 id<MTLBuffer> sum_b, size_t sum_off,
                                 uint32_t r_start, uint32_t r_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_mvm_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t n = desc->n, d = desc->d, rc = desc->r;
    if (!ensure_sh(sc, eng->dev, GP_SC_SH_STATE, sizeof(gpu_prep_state)) ||
        !ensure_priv(sc, eng->dev, GP_SC_INV_LS, (size_t)2u * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_XS, (size_t)n * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_NX, (size_t)n * sizeof(float))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const uint32_t rows = r_end - r_start;
    const uint32_t sgm_gx = (rows + 63u) / 64u;
    const uint32_t sgm_gy = (rc + 31u) / 32u;
    const uint32_t dir_gx = (rows + 63u) / 64u;
    const uint32_t dir_gy = (rc + 15u) / 16u;

    id<MTLBuffer> st_b = sc->_sh[GP_SC_SH_STATE];
    enc_zero_u32(enc, lazy_cache_get(eng), st_b, 0u,
                 (uint32_t)(sizeof(gpu_prep_state) / sizeof(uint32_t)));
    enc_check_vec_finite(enc, lazy_cache_get(eng), v_b, v_off, st_b, n * rc);
    enc_prep_xy(enc, lazy_cache_get(eng), sc, x_b, x_off, x_b, x_off, ls_b, ls_off, n, n,
                d, &desc->kernel, sgm_gx, sgm_gy, dir_gx, dir_gy, 0);

    const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
    const float sn2 = desc->kernel.noise_std * desc->kernel.noise_std;
    const float inv_2a = (desc->kernel.type == BM_GP_KERNEL_RQ)
                             ? (0.5f / desc->kernel.rq_alpha)
                             : 0.0f;
    gpu_mvm_p mp = {r_start, r_end, n,   d,   rc,   (uint32_t)desc->kernel.type,
                    0u,      0u,    sf2, sn2, desc->kernel.rq_alpha, inv_2a};

    [enc setComputePipelineState:lazy_cache_get(eng)->mvm_sgm];
    [enc setBuffer:sc->_priv[GP_SC_XS] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[GP_SC_NX] offset:0u atIndex:1];
    [enc setBuffer:v_b offset:v_off atIndex:2];
    [enc setBuffer:y_b offset:y_off atIndex:3];
    [enc setBytes:&mp length:sizeof mp atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                           indirectBufferOffset:offsetof(gpu_prep_state, ind_sgm)
                          threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:lazy_cache_get(eng)->mvm_direct];
    [enc setBuffer:x_b offset:x_off atIndex:0];
    [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:1];
    [enc setBuffer:v_b offset:v_off atIndex:2];
    [enc setBuffer:y_b offset:y_off atIndex:3];
    [enc setBytes:&mp length:sizeof mp atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                           indirectBufferOffset:offsetof(gpu_prep_state, ind_dir)
                          threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    if (sum_b != nil) {
        uint32_t tot = n * rc;
        [enc setComputePipelineState:lazy_cache_get(eng)->mvm_summary];
        [enc setBuffer:y_b offset:y_off atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBuffer:sum_b offset:sum_off atIndex:2];
        [enc setBytes:&tot length:sizeof tot atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_fit_exact_impl(
    bm_gpu_gp *eng, id<MTLCommandBuffer> cb, BmGpScratch *sc,
    const bm_gp_fit_desc *desc, id<MTLBuffer> x_b, size_t x_off,
    id<MTLBuffer> y_b, size_t y_off, id<MTLBuffer> ls_b, size_t ls_off,
    id<MTLBuffer> l_b, size_t l_off, id<MTLBuffer> alpha_b, size_t alpha_off,
    id<MTLBuffer> grad_b, size_t grad_off, id<MTLBuffer> sum_b, size_t sum_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_fit_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t n = desc->n, d = desc->d;
    const uint32_t ng = red_groups_for(n);
    const size_t nn_b = (size_t)n * n * sizeof(float);
    const size_t nd_b = (size_t)n * d * sizeof(float);
    const int want_grad = (grad_b != nil);

    if (!ensure_sh(sc, eng->dev, GP_SC_SH_STATE, sizeof(gpu_prep_state)) ||
        !ensure_priv(sc, eng->dev, GP_SC_INV_LS, (size_t)2u * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_XS, nd_b) ||
        !ensure_priv(sc, eng->dev, GP_SC_NX, (size_t)n * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX6, (size_t)ng * 3u * 8u) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX7, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (want_grad) {
        if (!ensure_priv(sc, eng->dev, GP_SC_AUX0, nn_b) ||
            !ensure_priv(sc, eng->dev, GP_SC_AUX1, nn_b) ||
            !ensure_priv(sc, eng->dev, GP_SC_AUX2, nn_b) ||
            !ensure_priv(sc, eng->dev, GP_SC_AUX3, nd_b) ||
            !ensure_priv(sc, eng->dev, GP_SC_AUX4, (size_t)n * 8u) ||
            !ensure_priv(sc, eng->dev, GP_SC_AUX5, (size_t)n * 8u)) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    gp_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[GP_SC_SH_STATE];
    id<MTLBuffer> dummy_w = sc->_priv[GP_SC_AUX7];
    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_prep_state) / sizeof(uint32_t)));
    enc_check_vec_finite(enc, c, y_b, y_off, st_b, n);

    const uint32_t tm = (n + 63u) / 64u;
    const uint32_t dir_g = (n + 31u) / 32u;
    enc_prep_xy(enc, c, sc, x_b, x_off, x_b, x_off, ls_b, ls_off, n, n, d,
                &desc->kernel, tm * tm, 1u, dir_g, dir_g, 0);

    // 1. Symmetric K_y = K(X, X) + sigma_n^2 I (+ optional Psi)
    uint32_t kflags = 1u | 8u | (want_grad ? 4u : 0u);
    enc_kernel_dispatch(enc, c, sc, x_b, x_off, x_b, x_off, l_b, l_off,
                        want_grad ? sc->_priv[GP_SC_AUX0] : nil, 0u, 0u, n, n,
                        n, d, 0u, &desc->kernel, kflags);

    // 2. Blocked lower Cholesky L = chol(K_y)
    enc_potrf_lower(enc, c, l_b, l_off, st_b, dummy_w, n);

    // 3. Solve L * L^T * alpha = y
    [enc setComputePipelineState:c->copy_f32];
    [enc setBuffer:y_b offset:y_off atIndex:0];
    [enc setBuffer:alpha_b offset:alpha_off atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&n length:sizeof n atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
    enc_trsv_lower(enc, c, l_b, l_off, alpha_b, alpha_off, st_b, n, 0u);
    enc_trsv_lower(enc, c, l_b, l_off, alpha_b, alpha_off, st_b, n, 1u);

    // 4. Exact 48-bit Knuth TwoSum LML, quad_form, logdet_half, ||alpha||^2
    uint32_t n_ng[2] = {n, ng};
    [enc setComputePipelineState:c->fit_lml_part];
    [enc setBuffer:l_b offset:l_off atIndex:0];
    [enc setBuffer:y_b offset:y_off atIndex:1];
    [enc setBuffer:alpha_b offset:alpha_off atIndex:2];
    [enc setBuffer:sc->_priv[GP_SC_AUX6] offset:0u atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:n_ng length:sizeof n_ng atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    uint32_t n_ng_has[3] = {n, ng, (!want_grad && sum_b != nil) ? 1u : 0u};
    [enc setComputePipelineState:c->fit_lml_fin];
    [enc setBuffer:sc->_priv[GP_SC_AUX6] offset:0u atIndex:0];
    [enc setBuffer:st_b offset:0u atIndex:1];
    [enc setBuffer:(sum_b != nil ? sum_b : dummy_w)
            offset:(sum_b != nil ? sum_off : 0u)
           atIndex:2];
    [enc setBytes:n_ng_has length:sizeof n_ng_has atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    // 5. Optional analytic gradients via L^{-1}, K^{-1} = L^{-T} L^{-1}, G, H
    if (want_grad) {
        id<MTLBuffer> psi_b = sc->_priv[GP_SC_AUX0];
        id<MTLBuffer> linv_b = sc->_priv[GP_SC_AUX1];
        id<MTLBuffer> kinv_b = sc->_priv[GP_SC_AUX2];
        id<MTLBuffer> h_b = sc->_priv[GP_SC_AUX3];
        id<MTLBuffer> grow_b = sc->_priv[GP_SC_AUX4];
        id<MTLBuffer> tr_b = sc->_priv[GP_SC_AUX5];

        [enc setComputePipelineState:c->set_identity];
        [enc setBuffer:linv_b offset:0u atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&n length:sizeof n atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n, n, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        enc_trsm_left_lower(enc, c, l_b, l_off, linv_b, 0u, st_b, dummy_w, n, n,
                            1);

        // LAUUM: K^{-1} = L^{-T} * L^{-1} (TA=1, TB=0, mode=3)
        enc_gemm_64x64(enc, c, 1u, 0u, 3u, n, n, n, linv_b, 0u, n, linv_b, 0u,
                       n, kinv_b, 0u, n, dummy_w, 0u, st_b, 0u, 0u);

        // G[i,j] = (alpha_i*alpha_j - Kinv_ij) * Psi_ij (in-place in psi_b)
        [enc setComputePipelineState:c->fit_form_g];
        [enc setBuffer:psi_b offset:0u atIndex:0];
        [enc setBuffer:kinv_b offset:0u atIndex:1];
        [enc setBuffer:alpha_b offset:alpha_off atIndex:2];
        [enc setBuffer:grow_b offset:0u atIndex:3];
        [enc setBuffer:tr_b offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&n length:sizeof n atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

        const float sn2 = desc->kernel.noise_std * desc->kernel.noise_std;
        [enc setComputePipelineState:c->fit_grad_sfsn];
        [enc setBuffer:tr_b offset:0u atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBuffer:grad_b offset:grad_off atIndex:2];
        [enc setBytes:&n length:sizeof n atIndex:3];
        [enc setBytes:&sn2 length:sizeof sn2 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

        if (n <= 512u) {
            uint32_t ndg[3] = {n, d, 0u};
            [enc setComputePipelineState:c->fit_grad_ell_direct];
            [enc setBuffer:psi_b offset:0u atIndex:0];
            [enc setBuffer:x_b offset:x_off atIndex:1];
            [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:2];
            [enc setBuffer:grad_b offset:grad_off atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:ndg length:sizeof ndg atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(d, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
        } else {
            // H = G * X_s [n x d]
            enc_gemm_64x64(enc, c, 0u, 0u, 0u, n, d, n, psi_b, 0u, n,
                           sc->_priv[GP_SC_XS], 0u, d, h_b, 0u, d, dummy_w, 0u,
                           st_b, 0u, 0u);
            uint32_t nd2[2] = {n, d};
            [enc setComputePipelineState:c->fit_grad_ell_fast];
            [enc setBuffer:sc->_priv[GP_SC_XS] offset:0u atIndex:0];
            [enc setBuffer:h_b offset:0u atIndex:1];
            [enc setBuffer:grow_b offset:0u atIndex:2];
            [enc setBuffer:grad_b offset:grad_off atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:nd2 length:sizeof nd2 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(d, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

            // Fallback if use_direct == 1 (e.g. Matern-1/2 or extreme norms)
            uint32_t ndg[3] = {n, d, 1u};
            [enc setComputePipelineState:c->fit_grad_ell_direct];
            [enc setBuffer:psi_b offset:0u atIndex:0];
            [enc setBuffer:x_b offset:x_off atIndex:1];
            [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:2];
            [enc setBuffer:grad_b offset:grad_off atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:ndg length:sizeof ndg atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(d, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
        }
        if (sum_b != nil) {
            uint32_t n_ng_sum[3] = {n, ng, 1u};
            [enc setComputePipelineState:c->fit_lml_fin];
            [enc setBuffer:sc->_priv[GP_SC_AUX6] offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBuffer:sum_b offset:sum_off atIndex:2];
            [enc setBytes:n_ng_sum length:sizeof n_ng_sum atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
        }
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_predict_impl(
    bm_gpu_gp *eng, id<MTLCommandBuffer> cb, BmGpScratch *sc,
    const bm_gp_predict_desc *desc, id<MTLBuffer> xtr_b, size_t xtr_off,
    id<MTLBuffer> l_b, size_t l_off, id<MTLBuffer> alpha_b, size_t alpha_off,
    id<MTLBuffer> xte_b, size_t xte_off, id<MTLBuffer> ls_b, size_t ls_off,
    id<MTLBuffer> mean_b, size_t mean_off, id<MTLBuffer> var_b, size_t var_off,
    id<MTLBuffer> cov_b, size_t cov_off, id<MTLBuffer> sum_b, size_t sum_off,
    uint32_t t_start, uint32_t t_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_predict_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t nt = desc->n_train;
    const uint32_t cur_test = t_end - t_start;
    const uint32_t d = desc->d;
    const int need_var = (var_b != nil || cov_b != nil);
    const size_t ks_b = (size_t)cur_test * nt * sizeof(float);

    if (!ensure_sh(sc, eng->dev, GP_SC_SH_STATE, sizeof(gpu_prep_state)) ||
        !ensure_priv(sc, eng->dev, GP_SC_INV_LS, (size_t)2u * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_XS,
                     (size_t)cur_test * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_NX, (size_t)cur_test * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_YS, (size_t)nt * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_NY, (size_t)nt * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX0, ks_b) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX7, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (need_var && !ensure_priv(sc, eng->dev, GP_SC_AUX1, ks_b)) {
        return BM_ERR_MEMORY;
    }
    if (cov_b != nil &&
        !ensure_priv(sc, eng->dev, GP_SC_AUX3,
                     (size_t)cur_test * cur_test * sizeof(float))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    gp_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[GP_SC_SH_STATE];
    id<MTLBuffer> dummy_w = sc->_priv[GP_SC_AUX7];
    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_prep_state) / sizeof(uint32_t)));
    enc_check_vec_finite(enc, c, alpha_b, alpha_off, st_b, nt);
    if (need_var) {
        enc_check_tri_lower(enc, c, l_b, l_off, st_b, nt);
    }

    const size_t xte_sub_off = xte_off + (size_t)t_start * d * sizeof(float);
    const size_t mean_sub_off = mean_off + (size_t)t_start * sizeof(float);
    const size_t var_sub_off =
        (var_b != nil) ? (var_off + (size_t)t_start * sizeof(float)) : 0u;

    const uint32_t sgm_gx = ((cur_test + 63u) / 64u) * ((nt + 63u) / 64u);
    const uint32_t dir_gx = (nt + 31u) / 32u;
    const uint32_t dir_gy = (cur_test + 31u) / 32u;
    enc_prep_xy(enc, c, sc, xte_b, xte_sub_off, xtr_b, xtr_off, ls_b, ls_off,
                cur_test, nt, d, &desc->kernel, sgm_gx, 1u, dir_gx, dir_gy, 0);

    // K_star = K(X_test[t_start..t_end], X_train) [cur_test x nt]
    enc_kernel_dispatch(enc, c, sc, xte_b, xte_sub_off, xtr_b, xtr_off,
                        sc->_priv[GP_SC_AUX0], 0u, nil, 0u, 0u, cur_test,
                        cur_test, nt, d, 0u, &desc->kernel, 0u);

    // mean = K_star * alpha
    uint32_t nm[2] = {cur_test, nt};
    [enc setComputePipelineState:c->matvec_row];
    [enc setBuffer:sc->_priv[GP_SC_AUX0] offset:0u atIndex:0];
    [enc setBuffer:alpha_b offset:alpha_off atIndex:1];
    [enc setBuffer:mean_b offset:mean_sub_off atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:nm length:sizeof nm atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(cur_test, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    if (need_var) {
        // V1 = L^{-1} * K_star^T [nt x cur_test]
        enc_transpose_f32(enc, c, sc->_priv[GP_SC_AUX0], 0u,
                          sc->_priv[GP_SC_AUX1], 0u, cur_test, nt);
        enc_trsm_left_lower(enc, c, l_b, l_off, sc->_priv[GP_SC_AUX1], 0u, st_b,
                            dummy_w, nt, cur_test, 0);

        const int obs_var = (desc->flags & BM_GP_PREDICT_OBS_VAR) != 0u;
        const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
        const float sn2_add =
            obs_var ? (desc->kernel.noise_std * desc->kernel.noise_std) : 0.0f;

        if (var_b != nil) {
            uint32_t dims[4] = {nt, cur_test, 0u, 0u};
            float sfsn[2] = {sf2, sn2_add};
            [enc setComputePipelineState:c->predict_var];
            [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:1];
            [enc setBuffer:var_b offset:var_sub_off atIndex:2];
            [enc setBuffer:st_b offset:0u atIndex:3];
            [enc setBytes:dims length:sizeof dims atIndex:4];
            [enc setBytes:sfsn length:sizeof sfsn atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cur_test, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
        }
        if (cov_b != nil) {
            // K_ss = K(X_test, X_test) + (obs_var ? sn^2 I : 0)
            bm_gp_kernel_params kp_ss = desc->kernel;
            if (!obs_var) kp_ss.noise_std = 0.0f;
            const uint32_t tm_ss = (cur_test + 63u) / 64u;
            const uint32_t dg_ss = (cur_test + 31u) / 32u;
            enc_prep_xy(enc, c, sc, xte_b, xte_sub_off, xte_b, xte_sub_off,
                        ls_b, ls_off, cur_test, cur_test, d, &kp_ss,
                        tm_ss * tm_ss, 1u, dg_ss, dg_ss, 0);
            enc_kernel_dispatch(enc, c, sc, xte_b, xte_sub_off, xte_b,
                                xte_sub_off, cov_b, cov_off, nil, 0u, 0u,
                                cur_test, cur_test, cur_test, d, 0u, &kp_ss,
                                1u | 8u);
            // VtV = V1^T * V1 [cur_test x cur_test]
            enc_gemm_64x64(enc, c, 1u, 0u, 0u, cur_test, cur_test, nt,
                           sc->_priv[GP_SC_AUX1], 0u, cur_test,
                           sc->_priv[GP_SC_AUX1], 0u, cur_test,
                           sc->_priv[GP_SC_AUX3], 0u, cur_test, dummy_w, 0u,
                           st_b, 0u, 0u);
            [enc setComputePipelineState:c->sym_sub_clamp];
            [enc setBuffer:cov_b offset:cov_off atIndex:0];
            [enc setBuffer:sc->_priv[GP_SC_AUX3] offset:0u atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBytes:&cur_test length:sizeof cur_test atIndex:3];
            [enc dispatchThreads:MTLSizeMake(cur_test, cur_test, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        }
    }

    if (sum_b != nil) {
        uint32_t nthv[2] = {cur_test, var_b != nil ? 1u : 0u};
        [enc setComputePipelineState:c->predict_summary];
        [enc setBuffer:mean_b offset:mean_sub_off atIndex:0];
        [enc setBuffer:(var_b != nil ? var_b : c->ro_dummy)
                offset:var_sub_off
               atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBuffer:sum_b offset:sum_off atIndex:3];
        [enc setBytes:nthv length:sizeof nthv atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

// Core SGPR tiled accumulation for rows [r_start, r_end) into sc->_sh[GP_SC_SH_A_DF],
// sc->_sh[GP_SC_SH_C_DF], and sc->_sh[GP_SC_SH_STATE].s0/s1/s2, given Lm_inv_t.
// When full_fit != 0, also computes K_mm -> Lm_out -> Lm_inv_t at the start and
// finalizes A -> La_out -> alpha_m_out -> ELBO at the end inside the same CB.
static bm_status encode_sgpr_fit_impl(
    bm_gpu_gp *eng, id<MTLCommandBuffer> cb, BmGpScratch *sc,
    const bm_gp_sgpr_desc *desc, id<MTLBuffer> x_b, size_t x_off,
    id<MTLBuffer> y_b, size_t y_off, id<MTLBuffer> z_b, size_t z_off,
    id<MTLBuffer> ls_b, size_t ls_off, id<MTLBuffer> lm_b, size_t lm_off,
    id<MTLBuffer> la_b, size_t la_off, id<MTLBuffer> am_b, size_t am_off,
    id<MTLBuffer> sum_b, size_t sum_off, uint32_t r_start, uint32_t r_end,
    id<MTLBuffer> precomp_lm_inv_t, int full_fit)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_sgpr_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t n_sub = r_end - r_start;
    const uint32_t m = desc->m, d = desc->d;
    const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
    const float sn2 = desc->kernel.noise_std * desc->kernel.noise_std;
    const float inv_sn = 1.0f / desc->kernel.noise_std;
    const float log_sn2 = logf(sn2);
    const uint32_t is_fitc = (desc->method == BM_GP_SGPR_FITC) ? 1u : 0u;
    const int use_vfe_raw =
        (is_fitc == 0u && desc->jitter >= 1e-6f * sf2 && m >= 64u) ? 1 : 0;
    uint32_t bn = use_vfe_raw
                      ? ((m <= 256u) ? 8192u : ((m <= 512u) ? 4096u : 2048u))
                      : ((m <= 256u) ? 4096u : ((m <= 512u) ? 2048u : 1024u));
    if (bn > n_sub) bn = n_sub;
    if (bn < 1u) bn = 1u;

    const size_t mm_b = (size_t)m * m * sizeof(float);
    const size_t tile_nm_b = (size_t)bn * m * sizeof(float);
    const uint32_t tm_up_m = (m + 63u) / 64u;
    const uint32_t n_up_tiles = (tm_up_m * (tm_up_m + 1u)) / 2u;
    const uint32_t k_splits_max =
        (use_vfe_raw && bn >= 512u)
            ? ((n_up_tiles <= 16u) ? 16u : ((n_up_tiles <= 40u) ? 8u : 4u))
            : 1u;
    const size_t aux1_b =
        use_vfe_raw ? ((size_t)k_splits_max * mm_b) : tile_nm_b;
    if (!ensure_sh(sc, eng->dev, GP_SC_SH_STATE, sizeof(gpu_prep_state)) ||
        !ensure_sh(sc, eng->dev, GP_SC_SH_A_DF, (size_t)m * m * 8u) ||
        !ensure_sh(sc, eng->dev, GP_SC_SH_C_DF, (size_t)m * 8u) ||
        !ensure_priv(sc, eng->dev, GP_SC_INV_LS, (size_t)2u * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_XS, (size_t)n_sub * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_NX, (size_t)n_sub * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_YS, (size_t)m * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_NY, (size_t)m * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX0, tile_nm_b) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX1, aux1_b) ||
        (!use_vfe_raw &&
         !ensure_priv(sc, eng->dev, GP_SC_AUX2, (size_t)bn * sizeof(float))) ||
        (!use_vfe_raw &&
         !ensure_priv(sc, eng->dev, GP_SC_AUX3, (size_t)bn * 3u * 8u)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX4, mm_b) ||
        (!use_vfe_raw && !ensure_priv(sc, eng->dev, GP_SC_AUX5, mm_b)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX7, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    gp_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[GP_SC_SH_STATE];
    id<MTLBuffer> a_df = sc->_sh[GP_SC_SH_A_DF];
    id<MTLBuffer> c_df = sc->_sh[GP_SC_SH_C_DF];
    id<MTLBuffer> dummy_w = sc->_priv[GP_SC_AUX7];

    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_prep_state) / sizeof(uint32_t)));
    enc_zero_u32(enc, c, a_df, 0u, m * m * 2u);
    enc_zero_u32(enc, c, c_df, 0u, m * 2u);
    enc_check_vec_finite(enc, c, y_b, y_off + (size_t)r_start * sizeof(float),
                         st_b, n_sub);

    id<MTLBuffer> lm_inv_t_b = precomp_lm_inv_t;
    if (full_fit) {
        // 1. K_mm = K(Z, Z) + jitter * I -> Lm_out = chol(K_mm)
        bm_gp_kernel_params kmm_kp = desc->kernel;
        kmm_kp.noise_std = sqrtf(desc->jitter);
        const uint32_t tm_m = (m + 63u) / 64u;
        const uint32_t dg_m = (m + 31u) / 32u;
        enc_prep_xy(enc, c, sc, z_b, z_off, z_b, z_off, ls_b, ls_off, m, m, d,
                    &kmm_kp, tm_m * tm_m, 1u, dg_m, dg_m, 0);
        enc_kernel_dispatch(enc, c, sc, z_b, z_off, z_b, z_off, lm_b, lm_off,
                            nil, 0u, 0u, m, m, m, d, 0u, &kmm_kp, 1u | 8u);
        enc_potrf_lower(enc, c, lm_b, lm_off, st_b, dummy_w, m);

        if (!use_vfe_raw) {
            [enc setComputePipelineState:c->set_identity];
            [enc setBuffer:sc->_priv[GP_SC_AUX4] offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&m length:sizeof m atIndex:2];
            [enc dispatchThreads:MTLSizeMake(m, m, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            enc_trsm_left_lower(enc, c, lm_b, lm_off, sc->_priv[GP_SC_AUX4], 0u,
                                st_b, dummy_w, m, m, 1);
            enc_transpose_f32(enc, c, sc->_priv[GP_SC_AUX4], 0u,
                              sc->_priv[GP_SC_AUX5], 0u, m, m);
            lm_inv_t_b = sc->_priv[GP_SC_AUX5];
        }
    }

    // 2. Prep X[r_start..r_end] and Z[0..m] once for tiled accumulation
    const size_t x_sub_off = x_off + (size_t)r_start * d * sizeof(float);
    const size_t y_sub_off = y_off + (size_t)r_start * sizeof(float);
    // Reset use_direct to 0 before scaling X_sub & Z (preserving err_flags!).
    enc_zero_u32(enc, c, st_b, 4u, 1u);
    const uint32_t tm_t = (bn + 63u) / 64u;
    const uint32_t tn_m = (m + 63u) / 64u;
    const uint32_t dg_x = (m + 31u) / 32u;
    const uint32_t dg_y = (bn + 31u) / 32u;
    enc_prep_xy(enc, c, sc, x_b, x_sub_off, z_b, z_off, ls_b, ls_off, n_sub, m,
                d, &desc->kernel, tm_t * tn_m, 1u, dg_x, dg_y, 0);

    if (use_vfe_raw) {
        gpu_sgpr_p sp_y = {desc->n, 0u,  n_sub, m,   d,      0u,
                           1u,      0u,  sf2,   sn2, inv_sn, log_sn2};
        [enc setComputePipelineState:c->sgpr_vfe_y_stats];
        [enc setBuffer:y_b offset:y_sub_off atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&sp_y length:sizeof sp_y atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
    }

    for (uint32_t lr = 0u; lr < n_sub; lr += bn) {
        const uint32_t cur_n = (lr + bn < n_sub) ? bn : (n_sub - lr);
        // Update ind_sgm / ind_dir if final partial tile has fewer blocks
        if (cur_n < bn) {
            gpu_prep_p pp_tail = {n_sub,
                                  m,
                                  d,
                                  (uint32_t)desc->kernel.type,
                                  ls_b != nil ? 1u : 0u,
                                  1u,
                                  ((cur_n + 63u) / 64u) * tn_m,
                                  1u,
                                  dg_x,
                                  (cur_n + 31u) / 32u,
                                  desc->kernel.lengthscale,
                                  0.0f};
            [enc setComputePipelineState:c->prep_dispatch];
            [enc setBuffer:st_b offset:0u atIndex:0];
            [enc setBytes:&pp_tail length:sizeof pp_tail atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
        }
        // K_tile [cur_n x m] from X_sub[lr..lr+cur_n] and Z[0..m]
        enc_kernel_dispatch(enc, c, sc, x_b, x_sub_off, z_b, z_off,
                            sc->_priv[GP_SC_AUX0], 0u, nil, 0u, lr, lr + cur_n,
                            n_sub, m, d, lr, &desc->kernel, 0u);
        if (use_vfe_raw) {
            // VFE raw fast path: coalesced g_df += K_tile^T * y, Split-K S_df += K_tile^T * K_tile
            uint32_t nm2[2] = {cur_n, m};
            [enc setComputePipelineState:c->sgpr_accum_c];
            [enc setBuffer:sc->_priv[GP_SC_AUX0] offset:0u atIndex:0];
            [enc setBuffer:y_b
                    offset:y_sub_off + (size_t)lr * sizeof(float)
                   atIndex:1];
            [enc setBuffer:c_df offset:0u atIndex:2];
            [enc setBuffer:st_b offset:0u atIndex:3];
            [enc setBytes:nm2 length:sizeof nm2 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((m + 31u) / 32u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

            const uint32_t ks = (cur_n >= 512u) ? k_splits_max : 1u;
            if (ks > 1u) {
                gpu_gemm_p sp_sk = {m,        m,   cur_n, m,  m,  m,  tm_up_m,
                                    tm_up_m,  0u,  0u,    1u, 0u, 4u, ks};
                [enc setComputePipelineState:c->sgpr_syrk_splitk];
                [enc setBuffer:sc->_priv[GP_SC_AUX0] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:1];
                [enc setBytes:&sp_sk length:sizeof sp_sk atIndex:2];
                [enc setBuffer:st_b offset:0u atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_up_tiles, ks, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                uint32_t m_ks[2] = {m, ks};
                [enc setComputePipelineState:c->sgpr_syrk_reduce];
                [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:0];
                [enc setBuffer:a_df offset:0u atIndex:1];
                [enc setBuffer:st_b offset:0u atIndex:2];
                [enc setBytes:m_ks length:sizeof m_ks atIndex:3];
                [enc dispatchThreads:MTLSizeMake(m, m, 1u)
                    threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            } else {
                enc_gemm_64x64(enc, c, 1u, 0u, 4u, m, m, cur_n,
                               sc->_priv[GP_SC_AUX0], 0u, m,
                               sc->_priv[GP_SC_AUX0], 0u, m, dummy_w, 0u, m,
                               a_df, 0u, st_b, 0u, 0u);
            }
        } else {
            // B_tile [cur_n x m] = K_tile * Lm_inv_t
            enc_gemm_64x64(enc, c, 0u, 0u, 0u, cur_n, m, m,
                           sc->_priv[GP_SC_AUX0], 0u, m, lm_inv_t_b, 0u, m,
                           sc->_priv[GP_SC_AUX1], 0u, m, dummy_w, 0u, st_b, 0u,
                           0u);
            // Row norms + scaling by d_i^{-1/2}
            gpu_sgpr_p sp = {desc->n, lr, cur_n, m,   d,      is_fitc,
                             1u,      0u, sf2,   sn2, inv_sn, log_sn2};
            [enc setComputePipelineState:c->sgpr_scale_rows];
            [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:0];
            [enc setBuffer:y_b offset:y_sub_off atIndex:1];
            [enc setBuffer:sc->_priv[GP_SC_AUX2] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[GP_SC_AUX3] offset:0u atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&sp length:sizeof sp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cur_n, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

            [enc setComputePipelineState:c->sgpr_accum_scalars];
            [enc setBuffer:sc->_priv[GP_SC_AUX3] offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&cur_n length:sizeof cur_n atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

            uint32_t nm2[2] = {cur_n, m};
            [enc setComputePipelineState:c->sgpr_accum_c];
            [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[GP_SC_AUX2] offset:0u atIndex:1];
            [enc setBuffer:c_df offset:0u atIndex:2];
            [enc setBuffer:st_b offset:0u atIndex:3];
            [enc setBytes:nm2 length:sizeof nm2 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((m + 31u) / 32u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

            // A_df += B_tile^T * B_tile (TA=1, TB=0, mode=4, 48-bit TwoSum!)
            enc_gemm_64x64(enc, c, 1u, 0u, 4u, m, m, cur_n,
                           sc->_priv[GP_SC_AUX1], 0u, m, sc->_priv[GP_SC_AUX1],
                           0u, m, dummy_w, 0u, m, a_df, 0u, st_b, 0u, 0u);
        }
    }

    if (full_fit) {
        if (use_vfe_raw) {
            const float inv_sn2 = 1.0f / sn2;
            [enc setComputePipelineState:c->sgpr_vfe_scale_s];
            [enc setBuffer:a_df offset:0u atIndex:0];
            [enc setBuffer:c_df offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[GP_SC_AUX4] offset:0u atIndex:2];
            [enc setBuffer:am_b offset:am_off atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&m length:sizeof m atIndex:5];
            [enc setBytes:&inv_sn2 length:sizeof inv_sn2 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(m, m, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            // T = L_m^{-1} * (S / sn^2) -> La = L_m^{-1} * T^T
            enc_trsm_left_lower(enc, c, lm_b, lm_off, sc->_priv[GP_SC_AUX4], 0u,
                                st_b, dummy_w, m, m, 0);
            enc_transpose_f32(enc, c, sc->_priv[GP_SC_AUX4], 0u, la_b, la_off,
                              m, m);
            enc_trsm_left_lower(enc, c, lm_b, lm_off, la_b, la_off, st_b,
                                dummy_w, m, m, 0);
            // c = L_m^{-1} * (g / sn^2)
            enc_trsv_lower(enc, c, lm_b, lm_off, am_b, am_off, st_b, m, 0u);
            // Symmetrize, add I_M, and record tr(Q) = sn^2 * tr(A - I_M)
            [enc setComputePipelineState:c->sgpr_vfe_fin_a];
            [enc setBuffer:la_b offset:la_off atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&m length:sizeof m atIndex:2];
            [enc setBytes:&sn2 length:sizeof sn2 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->sgpr_finalize_a];
            [enc setBuffer:a_df offset:0u atIndex:0];
            [enc setBuffer:c_df offset:0u atIndex:1];
            [enc setBuffer:la_b offset:la_off atIndex:2];
            [enc setBuffer:am_b offset:am_off atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&m length:sizeof m atIndex:5];
            [enc dispatchThreads:MTLSizeMake(m, m, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        }

        enc_potrf_lower(enc, c, la_b, la_off, st_b, dummy_w, m);
        // beta = La^{-1} * c_acc (stored in am_b)
        enc_trsv_lower(enc, c, la_b, la_off, am_b, am_off, st_b, m, 0u);

        gpu_sgpr_p sp_fin = {desc->n, 0u, n_sub, m,   d,      is_fitc,
                             1u,      0u, sf2,   sn2, inv_sn, log_sn2};
        uint32_t has_sum = (sum_b != nil) ? 1u : 0u;
        [enc setComputePipelineState:c->sgpr_elbo_fin];
        [enc setBuffer:la_b offset:la_off atIndex:0];
        [enc setBuffer:am_b offset:am_off atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBuffer:(sum_b != nil ? sum_b : dummy_w)
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:3];
        [enc setBytes:&sp_fin length:sizeof sp_fin atIndex:4];
        [enc setBytes:&has_sum length:sizeof has_sum atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

        // alpha_m = Lm^{-T} * La^{-T} * beta
        enc_trsv_lower(enc, c, la_b, la_off, am_b, am_off, st_b, m, 1u);
        enc_trsv_lower(enc, c, lm_b, lm_off, am_b, am_off, st_b, m, 1u);
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sgpr_predict_impl(
    bm_gpu_gp *eng, id<MTLCommandBuffer> cb, BmGpScratch *sc,
    const bm_gp_sgpr_predict_desc *desc, id<MTLBuffer> z_b, size_t z_off,
    id<MTLBuffer> lm_b, size_t lm_off, id<MTLBuffer> la_b, size_t la_off,
    id<MTLBuffer> am_b, size_t am_off, id<MTLBuffer> xte_b, size_t xte_off,
    id<MTLBuffer> ls_b, size_t ls_off, id<MTLBuffer> mean_b, size_t mean_off,
    id<MTLBuffer> var_b, size_t var_off, id<MTLBuffer> sum_b, size_t sum_off,
    uint32_t t_start, uint32_t t_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_predict_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t m = desc->m;
    const uint32_t cur_test = t_end - t_start;
    const uint32_t d = desc->d;
    const int need_var = (var_b != nil);
    const size_t ks_b = (size_t)cur_test * m * sizeof(float);

    if (!ensure_sh(sc, eng->dev, GP_SC_SH_STATE, sizeof(gpu_prep_state)) ||
        !ensure_priv(sc, eng->dev, GP_SC_INV_LS, (size_t)2u * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_XS,
                     (size_t)cur_test * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_NX, (size_t)cur_test * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_YS, (size_t)m * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_NY, (size_t)m * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX0, ks_b) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX7, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (need_var &&
        (!ensure_priv(sc, eng->dev, GP_SC_AUX1, ks_b) ||
         !ensure_priv(sc, eng->dev, GP_SC_AUX2, ks_b))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    gp_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[GP_SC_SH_STATE];
    id<MTLBuffer> dummy_w = sc->_priv[GP_SC_AUX7];
    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_prep_state) / sizeof(uint32_t)));
    enc_check_vec_finite(enc, c, am_b, am_off, st_b, m);
    if (need_var) {
        enc_check_tri_lower(enc, c, lm_b, lm_off, st_b, m);
        enc_check_tri_lower(enc, c, la_b, la_off, st_b, m);
    }

    const size_t xte_sub_off = xte_off + (size_t)t_start * d * sizeof(float);
    const size_t mean_sub_off = mean_off + (size_t)t_start * sizeof(float);
    const size_t var_sub_off =
        (var_b != nil) ? (var_off + (size_t)t_start * sizeof(float)) : 0u;

    const uint32_t sgm_gx = ((cur_test + 63u) / 64u) * ((m + 63u) / 64u);
    const uint32_t dir_gx = (m + 31u) / 32u;
    const uint32_t dir_gy = (cur_test + 31u) / 32u;
    enc_prep_xy(enc, c, sc, xte_b, xte_sub_off, z_b, z_off, ls_b, ls_off,
                cur_test, m, d, &desc->kernel, sgm_gx, 1u, dir_gx, dir_gy, 0);
    enc_kernel_dispatch(enc, c, sc, xte_b, xte_sub_off, z_b, z_off,
                        sc->_priv[GP_SC_AUX0], 0u, nil, 0u, 0u, cur_test,
                        cur_test, m, d, 0u, &desc->kernel, 0u);

    uint32_t nm[2] = {cur_test, m};
    [enc setComputePipelineState:c->matvec_row];
    [enc setBuffer:sc->_priv[GP_SC_AUX0] offset:0u atIndex:0];
    [enc setBuffer:am_b offset:am_off atIndex:1];
    [enc setBuffer:mean_b offset:mean_sub_off atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:nm length:sizeof nm atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(cur_test, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    if (need_var) {
        enc_transpose_f32(enc, c, sc->_priv[GP_SC_AUX0], 0u,
                          sc->_priv[GP_SC_AUX1], 0u, cur_test, m);
        enc_trsm_left_lower(enc, c, lm_b, lm_off, sc->_priv[GP_SC_AUX1], 0u,
                            st_b, dummy_w, m, cur_test, 0);

        uint32_t tot_km = cur_test * m;
        [enc setComputePipelineState:c->copy_f32];
        [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[GP_SC_AUX2] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&tot_km length:sizeof tot_km atIndex:3];
        [enc dispatchThreads:MTLSizeMake(tot_km, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

        enc_trsm_left_lower(enc, c, la_b, la_off, sc->_priv[GP_SC_AUX2], 0u,
                            st_b, dummy_w, m, cur_test, 0);

        const int obs_var = (desc->flags & BM_GP_PREDICT_OBS_VAR) != 0u;
        const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
        const float sn2_add =
            obs_var ? (desc->kernel.noise_std * desc->kernel.noise_std) : 0.0f;
        uint32_t dims[4] = {m, cur_test, 1u, 0u};
        float sfsn[2] = {sf2, sn2_add};
        [enc setComputePipelineState:c->predict_var];
        [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[GP_SC_AUX2] offset:0u atIndex:1];
        [enc setBuffer:var_b offset:var_sub_off atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:dims length:sizeof dims atIndex:4];
        [enc setBytes:sfsn length:sizeof sfsn atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(cur_test, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
    }

    if (sum_b != nil) {
        uint32_t nthv[2] = {cur_test, var_b != nil ? 1u : 0u};
        [enc setComputePipelineState:c->predict_summary];
        [enc setBuffer:mean_b offset:mean_sub_off atIndex:0];
        [enc setBuffer:(var_b != nil ? var_b : c->ro_dummy)
                offset:var_sub_off
               atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBuffer:sum_b offset:sum_off atIndex:3];
        [enc setBytes:nthv length:sizeof nthv atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_cg_solve_impl(
    bm_gpu_gp *eng, id<MTLCommandBuffer> cb, BmGpScratch *sc,
    const bm_gp_cg_desc *desc, id<MTLBuffer> x_b, size_t x_off,
    id<MTLBuffer> ls_b, size_t ls_off, id<MTLBuffer> b_b, size_t b_off,
    id<MTLBuffer> v_b, size_t v_off, id<MTLBuffer> sum_b, size_t sum_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_cg_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t n = desc->n, d = desc->d, rc = desc->r;
    const uint32_t max_iters =
        (desc->max_iters == 0u) ? GP_DEFAULT_CG_ITERS : desc->max_iters;
    const float tol = (desc->tol == 0.0f) ? GP_DEFAULT_CG_TOL : desc->tol;
    uint32_t req_rank = desc->precond_rank;
    if (req_rank > n) req_rank = n;
    const uint32_t ng_n = red_groups_for(n);
    const size_t nr_b = (size_t)n * rc * sizeof(float);
    const size_t lr_b =
        (req_rank > 0u) ? ((size_t)n * req_rank * sizeof(float)) : 64u;
    const size_t cr_b =
        (req_rank > 0u) ? ((size_t)req_rank * req_rank * sizeof(float)) : 64u;
    const size_t u_b =
        (req_rank > 0u) ? ((size_t)req_rank * rc * sizeof(float)) : 64u;
    const size_t part_b = (size_t)rc * ng_n * 8u;

    if (!ensure_sh(sc, eng->dev, GP_SC_SH_STATE, sizeof(gpu_cg_state)) ||
        !ensure_priv(sc, eng->dev, GP_SC_INV_LS, (size_t)2u * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_XS, (size_t)n * d * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_NX, (size_t)n * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX0, nr_b) ||  // R
        !ensure_priv(sc, eng->dev, GP_SC_AUX1, nr_b) ||  // Z
        !ensure_priv(sc, eng->dev, GP_SC_AUX2, nr_b) ||  // P
        !ensure_priv(sc, eng->dev, GP_SC_AUX3, nr_b) ||  // Q
        !ensure_priv(sc, eng->dev, GP_SC_AUX4, lr_b) ||  // Lr
        !ensure_priv(sc, eng->dev, GP_SC_AUX5,
                     (size_t)n * sizeof(float)) ||       // diag
        !ensure_priv(sc, eng->dev, GP_SC_AUX6, cr_b) ||  // Cr
        !ensure_priv(sc, eng->dev, GP_SC_YS, u_b) ||     // U/W
        !ensure_priv(sc, eng->dev, GP_SC_AUX7, part_b) ||// part_a / piv_v
        !ensure_priv(sc, eng->dev, GP_SC_AUX8, part_b) ||// part_b / piv_i
        !ensure_priv(sc, eng->dev, GP_SC_NY, 64u)) {     // dummy_write
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    gp_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[GP_SC_SH_STATE];
    id<MTLBuffer> r_buf = sc->_priv[GP_SC_AUX0];
    id<MTLBuffer> z_buf = sc->_priv[GP_SC_AUX1];
    id<MTLBuffer> p_buf = sc->_priv[GP_SC_AUX2];
    id<MTLBuffer> q_buf = sc->_priv[GP_SC_AUX3];
    id<MTLBuffer> lr_buf = sc->_priv[GP_SC_AUX4];
    id<MTLBuffer> diag_buf = sc->_priv[GP_SC_AUX5];
    id<MTLBuffer> cr_buf = sc->_priv[GP_SC_AUX6];
    id<MTLBuffer> u_buf = sc->_priv[GP_SC_YS];
    id<MTLBuffer> part_a = sc->_priv[GP_SC_AUX7];
    id<MTLBuffer> part_b_mtl = sc->_priv[GP_SC_AUX8];
    id<MTLBuffer> dummy_w = sc->_priv[GP_SC_NY];

    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_cg_state) / sizeof(uint32_t)));

    const float sf2 = desc->kernel.signal_std * desc->kernel.signal_std;
    const float sn2 = desc->kernel.noise_std * desc->kernel.noise_std;
    const float inv_sn2 = (sn2 > 0.0f) ? (1.0f / sn2) : 0.0f;
    const float inv_2a = (desc->kernel.type == BM_GP_KERNEL_RQ)
                             ? (0.5f / desc->kernel.rq_alpha)
                             : 0.0f;
    const uint32_t vec_tgs = (n * rc + GP_RED_TG - 1u) / GP_RED_TG;
    const uint32_t piv_tgs = (n + GP_RED_TG - 1u) / GP_RED_TG;
    const uint32_t sgm_gx = (n + 63u) / 64u;
    const uint32_t sgm_gy = (rc + 31u) / 32u;
    const uint32_t dir_gx = (n + 63u) / 64u;
    const uint32_t dir_gy = (rc + 15u) / 16u;

    gpu_cg_p cp = {n,          d,          rc,
                   (uint32_t)desc->kernel.type,
                   req_rank,   0u,         max_iters,
                   ng_n,       ng_n,       vec_tgs,
                   sgm_gx,     sgm_gy,     dir_gx,
                   dir_gy,     piv_tgs,    0u,
                   sf2,        sn2,        1.0f / (sf2 + sn2),
                   inv_sn2,    inv_sn2 * inv_sn2,
                   desc->kernel.rq_alpha,  inv_2a,
                   tol * tol};

    // 1. Validate lengthscales, scale X -> X_s/nx (writes err_flags/use_direct
    //    directly into CgState offsets 0 and 4!).
    gpu_prep_p pp = {n,  n,      d,      (uint32_t)desc->kernel.type,
                     ls_b != nil ? 1u : 0u,
                     0u, sgm_gx, sgm_gy, dir_gx,
                     dir_gy, desc->kernel.lengthscale, 0.0f};
    [enc setComputePipelineState:c->prep_ls];
    [enc setBuffer:(ls_b != nil ? ls_b : c->ro_dummy)
            offset:(ls_b != nil ? ls_off : 0u)
           atIndex:0];
    [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&pp length:sizeof pp atIndex:3];
    [enc dispatchThreads:MTLSizeMake(d, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    const size_t center_off = (size_t)d * sizeof(float);
    uint32_t nd[2] = {n, d};
    [enc setComputePipelineState:c->prep_center];
    [enc setBuffer:x_b offset:x_off atIndex:0];
    [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:center_off atIndex:1];
    [enc setBytes:nd length:sizeof nd atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(d, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->prep_scale];
    [enc setBuffer:x_b offset:x_off atIndex:0];
    [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:center_off atIndex:1];
    [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[GP_SC_XS] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[GP_SC_NX] offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBuffer:st_b offset:4u atIndex:6];
    [enc setBytes:nd length:sizeof nd atIndex:7];
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    // Initialize V = 0, R = B, diag = sf2, check B finiteness, arm ind_piv.
    [enc setComputePipelineState:c->cg_init_vecs];
    [enc setBuffer:b_b offset:b_off atIndex:0];
    [enc setBuffer:v_b offset:v_off atIndex:1];
    [enc setBuffer:r_buf offset:0u atIndex:2];
    [enc setBuffer:diag_buf offset:0u atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&cp length:sizeof cp atIndex:6];
    [enc dispatchThreads:MTLSizeMake(n * rc, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    // 2. Pivoted-Cholesky Woodbury preconditioner (if req_rank > 0)
    if (req_rank > 0u) {
        for (uint32_t k = 0u; k < req_rank; k++) {
            cp.cur_k = k;
            [enc setComputePipelineState:c->cg_piv_arg_part];
            [enc setBuffer:diag_buf offset:0u atIndex:0];
            [enc setBuffer:part_a offset:0u atIndex:1];
            [enc setBuffer:part_b_mtl offset:0u atIndex:2];
            [enc setBuffer:st_b offset:0u atIndex:3];
            [enc setBytes:&cp length:sizeof cp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ng_n, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

            [enc setComputePipelineState:c->cg_piv_arg_fin];
            [enc setBuffer:part_a offset:0u atIndex:0];
            [enc setBuffer:part_b_mtl offset:0u atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBytes:&cp length:sizeof cp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

            [enc setComputePipelineState:c->cg_piv_col];
            [enc setBuffer:x_b offset:x_off atIndex:0];
            [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:1];
            [enc setBuffer:lr_buf offset:0u atIndex:2];
            [enc setBuffer:diag_buf offset:0u atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&cp length:sizeof cp atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_cg_state,
                                                                 ind_piv)
                                  threadsPerThreadgroup:MTLSizeMake(GP_RED_TG,
                                                                    1u, 1u)];
        }
        [enc setComputePipelineState:c->cg_woodbury_m];
        [enc setBuffer:lr_buf offset:0u atIndex:0];
        [enc setBuffer:cr_buf offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(req_rank, req_rank, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

        [enc setComputePipelineState:c->cg_woodbury_chol];
        [enc setBuffer:cr_buf offset:0u atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }

    // 3. Initial preconditioner Z = P^{-1} R, P = Z, b2 = <B,B>, rz = <R,Z>
    if (req_rank > 0u) {
        [enc setComputePipelineState:c->cg_precond_u];
        [enc setBuffer:lr_buf offset:0u atIndex:0];
        [enc setBuffer:r_buf offset:0u atIndex:1];
        [enc setBuffer:u_buf offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&cp length:sizeof cp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rc, req_rank, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

        [enc setComputePipelineState:c->cg_precond_solve];
        [enc setBuffer:cr_buf offset:0u atIndex:0];
        [enc setBuffer:u_buf offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }
    uint32_t copy_p_yes = 1u, copy_p_no = 0u;
    [enc setComputePipelineState:c->cg_precond_apply];
    [enc setBuffer:lr_buf offset:0u atIndex:0];
    [enc setBuffer:u_buf offset:0u atIndex:1];
    [enc setBuffer:r_buf offset:0u atIndex:2];
    [enc setBuffer:z_buf offset:0u atIndex:3];
    [enc setBuffer:p_buf offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&cp length:sizeof cp atIndex:6];
    [enc setBytes:&copy_p_yes length:sizeof copy_p_yes atIndex:7];
    [enc dispatchThreads:MTLSizeMake(n * rc, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->cg_dot_part];
    [enc setBuffer:r_buf offset:0u atIndex:0];
    [enc setBuffer:r_buf offset:0u atIndex:1];
    [enc setBuffer:part_a offset:0u atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&cp length:sizeof cp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ng_n, rc, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->cg_dot_part];
    [enc setBuffer:r_buf offset:0u atIndex:0];
    [enc setBuffer:z_buf offset:0u atIndex:1];
    [enc setBuffer:part_b_mtl offset:0u atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&cp length:sizeof cp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ng_n, rc, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->cg_init_fin];
    [enc setBuffer:part_a offset:0u atIndex:0];
    [enc setBuffer:part_b_mtl offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&cp length:sizeof cp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    // 4. Unrolled Indirect-Dispatch PCG Loop (zero host syncs!)
    gpu_mvm_p mp = {0u, n, n,   d,   rc,   (uint32_t)desc->kernel.type,
                    0u, 0u, sf2, sn2, desc->kernel.rq_alpha, inv_2a};
    const size_t stop_word_off = offsetof(gpu_cg_state, converged);

    for (uint32_t it = 0u; it < max_iters; it++) {
        // Q = (K + sn^2 I) * P (indirect via ind_mvm_sgm / ind_mvm_dir)
        [enc setComputePipelineState:c->mvm_sgm];
        [enc setBuffer:sc->_priv[GP_SC_XS] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[GP_SC_NX] offset:0u atIndex:1];
        [enc setBuffer:p_buf offset:0u atIndex:2];
        [enc setBuffer:q_buf offset:0u atIndex:3];
        [enc setBytes:&mp length:sizeof mp atIndex:4];
        [enc setBuffer:st_b offset:stop_word_off atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_cg_state,
                                                             ind_mvm_sgm)
                              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        [enc setComputePipelineState:c->mvm_direct];
        [enc setBuffer:x_b offset:x_off atIndex:0];
        [enc setBuffer:sc->_priv[GP_SC_INV_LS] offset:0u atIndex:1];
        [enc setBuffer:p_buf offset:0u atIndex:2];
        [enc setBuffer:q_buf offset:0u atIndex:3];
        [enc setBytes:&mp length:sizeof mp atIndex:4];
        [enc setBuffer:st_b offset:stop_word_off atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_cg_state,
                                                             ind_mvm_dir)
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        // pq = <P, Q> -> step1_fin (alpha = rz / pq, breakdown guard!)
        [enc setComputePipelineState:c->cg_dot_part];
        [enc setBuffer:p_buf offset:0u atIndex:0];
        [enc setBuffer:q_buf offset:0u atIndex:1];
        [enc setBuffer:part_a offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&cp length:sizeof cp atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_cg_state,
                                                             ind_red)
                              threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u,
                                                                1u)];

        [enc setComputePipelineState:c->cg_step1_fin];
        [enc setBuffer:part_a offset:0u atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_cg_state,
                                                             ind_small)
                              threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        // V += alpha * P, R -= alpha * Q
        [enc setComputePipelineState:c->cg_upd_vr];
        [enc setBuffer:v_b offset:v_off atIndex:0];
        [enc setBuffer:r_buf offset:0u atIndex:1];
        [enc setBuffer:p_buf offset:0u atIndex:2];
        [enc setBuffer:q_buf offset:0u atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_cg_state,
                                                             ind_vec)
                              threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u,
                                                                1u)];

        // r2 = <R, R> -> step2_fin (early convergence check!)
        [enc setComputePipelineState:c->cg_dot_part];
        [enc setBuffer:r_buf offset:0u atIndex:0];
        [enc setBuffer:r_buf offset:0u atIndex:1];
        [enc setBuffer:part_a offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&cp length:sizeof cp atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_cg_state,
                                                             ind_red)
                              threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u,
                                                                1u)];

        [enc setComputePipelineState:c->cg_step2_fin];
        [enc setBuffer:part_a offset:0u atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_cg_state,
                                                             ind_small)
                              threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        if (it + 1u < max_iters) {
            if (req_rank > 0u) {
                [enc setComputePipelineState:c->cg_precond_u];
                [enc setBuffer:lr_buf offset:0u atIndex:0];
                [enc setBuffer:r_buf offset:0u atIndex:1];
                [enc setBuffer:u_buf offset:0u atIndex:2];
                [enc setBuffer:st_b offset:0u atIndex:3];
                [enc setBytes:&cp length:sizeof cp atIndex:4];
                [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                       indirectBufferOffset:offsetof(
                                                                gpu_cg_state,
                                                                ind_pre_u)
                                      threadsPerThreadgroup:MTLSizeMake(
                                                                GP_RED_TG, 1u,
                                                                1u)];

                [enc setComputePipelineState:c->cg_precond_solve];
                [enc setBuffer:cr_buf offset:0u atIndex:0];
                [enc setBuffer:u_buf offset:0u atIndex:1];
                [enc setBuffer:st_b offset:0u atIndex:2];
                [enc setBytes:&cp length:sizeof cp atIndex:3];
                [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                       indirectBufferOffset:offsetof(
                                                                gpu_cg_state,
                                                                ind_small)
                                      threadsPerThreadgroup:MTLSizeMake(
                                                                64u, 1u, 1u)];
            }
            [enc setComputePipelineState:c->cg_precond_apply];
            [enc setBuffer:lr_buf offset:0u atIndex:0];
            [enc setBuffer:u_buf offset:0u atIndex:1];
            [enc setBuffer:r_buf offset:0u atIndex:2];
            [enc setBuffer:z_buf offset:0u atIndex:3];
            [enc setBuffer:p_buf offset:0u atIndex:4];
            [enc setBuffer:st_b offset:0u atIndex:5];
            [enc setBytes:&cp length:sizeof cp atIndex:6];
            [enc setBytes:&copy_p_no length:sizeof copy_p_no atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_cg_state,
                                                                 ind_vec)
                                  threadsPerThreadgroup:MTLSizeMake(GP_RED_TG,
                                                                    1u, 1u)];

            [enc setComputePipelineState:c->cg_dot_part];
            [enc setBuffer:r_buf offset:0u atIndex:0];
            [enc setBuffer:z_buf offset:0u atIndex:1];
            [enc setBuffer:part_b_mtl offset:0u atIndex:2];
            [enc setBuffer:st_b offset:0u atIndex:3];
            [enc setBytes:&cp length:sizeof cp atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_cg_state,
                                                                 ind_red)
                                  threadsPerThreadgroup:MTLSizeMake(GP_RED_TG,
                                                                    1u, 1u)];

            [enc setComputePipelineState:c->cg_step3_fin];
            [enc setBuffer:part_b_mtl offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&cp length:sizeof cp atIndex:2];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_cg_state,
                                                                 ind_small)
                                  threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

            [enc setComputePipelineState:c->cg_upd_p];
            [enc setBuffer:p_buf offset:0u atIndex:0];
            [enc setBuffer:z_buf offset:0u atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBytes:&cp length:sizeof cp atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_cg_state,
                                                                 ind_vec)
                                  threadsPerThreadgroup:MTLSizeMake(GP_RED_TG,
                                                                    1u, 1u)];
        }
    }

    // 5. Direct summary dispatch (never shares a slot with compute!)
    uint32_t rc_hsum[2] = {rc, sum_b != nil ? 1u : 0u};
    [enc setComputePipelineState:c->cg_summary];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBuffer:(sum_b != nil ? sum_b : dummy_w)
            offset:(sum_b != nil ? sum_off : 0u)
           atIndex:1];
    [enc setBytes:rc_hsum length:sizeof rc_hsum atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_acq_impl(
    bm_gpu_gp *eng, id<MTLCommandBuffer> cb, BmGpScratch *sc,
    const bm_gp_acq_desc *desc, id<MTLBuffer> mean_b, size_t mean_off,
    id<MTLBuffer> cov_b, size_t cov_off, id<MTLBuffer> acq_b, size_t acq_off,
    id<MTLBuffer> bidx_b, size_t bidx_off, id<MTLBuffer> sum_b, size_t sum_off,
    uint32_t c_start, uint32_t c_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_acq_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t span = c_end - c_start;
    const uint32_t ng = red_groups_for(span);
    const uint32_t n_mc =
        (desc->type == BM_GP_ACQ_QEI)
            ? (desc->n_mc == 0u ? GP_DEFAULT_ACQ_MC : desc->n_mc)
            : 0u;
    const size_t z_bytes = (desc->type == BM_GP_ACQ_QEI)
                               ? ((size_t)n_mc * desc->q * sizeof(float))
                               : 64u;
    if (!ensure_sh(sc, eng->dev, GP_SC_SH_STATE, sizeof(gpu_prep_state)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX0, z_bytes) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX1, (size_t)ng * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX2, (size_t)ng * sizeof(uint32_t)) ||
        !ensure_priv(sc, eng->dev, GP_SC_AUX7, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    gp_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[GP_SC_SH_STATE];
    id<MTLBuffer> dummy_w = sc->_priv[GP_SC_AUX7];
    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_prep_state) / sizeof(uint32_t)));

    gpu_acq_p ap = {c_start,
                    c_end,
                    desc->q,
                    (uint32_t)desc->type,
                    n_mc,
                    (desc->flags & BM_GP_ACQ_MINIMIZE) != 0u ? 1u : 0u,
                    (uint32_t)(desc->seed & 0xFFFFFFFFull),
                    (uint32_t)(desc->seed >> 32),
                    ng,
                    bidx_b != nil ? 1u : 0u,
                    desc->f_best,
                    desc->xi,
                    desc->ucb_kappa,
                    0.0f};

    if (desc->type == BM_GP_ACQ_QEI) {
        const uint32_t half_mc = (n_mc + 1u) >> 1u;
        const uint32_t q4 = (desc->q + 3u) >> 2u;
        const uint32_t z_thr = half_mc * q4;
        [enc setComputePipelineState:c->acq_build_z];
        [enc setBuffer:sc->_priv[GP_SC_AUX0] offset:0u atIndex:0];
        [enc setBytes:&ap length:sizeof ap atIndex:1];
        [enc dispatchThreads:MTLSizeMake(z_thr, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

        [enc setComputePipelineState:c->acq_eval_qei];
        [enc setBuffer:mean_b offset:mean_off atIndex:0];
        [enc setBuffer:cov_b offset:cov_off atIndex:1];
        [enc setBuffer:sc->_priv[GP_SC_AUX0] offset:0u atIndex:2];
        [enc setBuffer:acq_b offset:acq_off atIndex:3];
        [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[GP_SC_AUX2] offset:0u atIndex:5];
        [enc setBuffer:st_b offset:0u atIndex:6];
        [enc setBytes:&ap length:sizeof ap atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->acq_eval_1d];
        [enc setBuffer:mean_b offset:mean_off atIndex:0];
        [enc setBuffer:cov_b offset:cov_off atIndex:1];
        [enc setBuffer:acq_b offset:acq_off atIndex:2];
        [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[GP_SC_AUX2] offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&ap length:sizeof ap atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];
    }

    uint32_t has_sum = (sum_b != nil) ? 1u : 0u;
    [enc setComputePipelineState:c->acq_argmax_fin];
    [enc setBuffer:sc->_priv[GP_SC_AUX1] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[GP_SC_AUX2] offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBuffer:(bidx_b != nil ? bidx_b : dummy_w)
            offset:(bidx_b != nil ? bidx_off : 0u)
           atIndex:3];
    [enc setBuffer:(sum_b != nil ? sum_b : dummy_w)
            offset:(sum_b != nil ? sum_off : 0u)
           atIndex:4];
    [enc setBytes:&ap length:sizeof ap atIndex:5];
    [enc setBytes:&has_sum length:sizeof has_sum atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(GP_RED_TG, 1u, 1u)];

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool,
// Zero Completion Handlers, Pre-Allocation Atomicity!)
// ---------------------------------------------------------------------------

static void finish_encode_scratch(bm_gpu_gp *ctx, id<MTLCommandBuffer> cb,
                                  BmGpScratch *sc, bm_status st)
{
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        sc.doneSig = next_sig;
    }
    [ctx->encode_pool recycle:sc];
}

bm_status bm_gpu_gp_kernel_f32_encode(
    bm_gpu_gp *ctx, void *cb_ptr, const bm_gp_kernel_desc *desc, void *x_buf,
    size_t x_off, void *y_buf, size_t y_off, void *ls_buf, size_t ls_off,
    void *k_out_buf, size_t k_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_kernel_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> kb = (__bridge id<MTLBuffer>)k_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const int sym = (desc->flags & BM_GP_KERNEL_SYMMETRIC) != 0u;
        if (sym && yb != nil && (yb != xb || y_off != x_off)) return BM_ERR_ARG;
        id<MTLBuffer> y_use = sym ? xb : yb;
        const size_t y_use_off = sym ? x_off : y_off;
        const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
        const size_t y_b = (size_t)desc->m * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t k_b = (size_t)desc->n * desc->m * sizeof(float);
        const size_t s_b = BM_GP_KERNEL_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(xb, x_off, x_b) ||
            !check_range4(y_use, y_use_off, y_b) ||
            !check_range4(kb, k_out_off, k_b) ||
            (lsb != nil && !check_range4(lsb, ls_off, ls_b)) ||
            (sb != nil && !check_range4(sb, summary_off, s_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{kb, k_out_off, k_b}, {sb, summary_off, s_b}};
        mtl_range ins[3] = {{xb, x_off, x_b},
                            {y_use, y_use_off, y_b},
                            {lsb, ls_off, lsb != nil ? ls_b : 0u}};
        if (check_mtl_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

        BmGpScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_kernel_impl(ctx, cb, sc, desc, xb, x_off, y_use, y_use_off,
                                lsb, ls_off, kb, k_out_off, sb, summary_off, 0u,
                                desc->n, 1);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_gp_kernel_mvm_f32_encode(
    bm_gpu_gp *ctx, void *cb_ptr, const bm_gp_mvm_desc *desc, void *x_buf,
    size_t x_off, void *ls_buf, size_t ls_off, void *v_buf, size_t v_off,
    void *y_out_buf, size_t y_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_mvm_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t nr_b = (size_t)desc->n * desc->r * sizeof(float);
        const size_t s_b = BM_GP_MVM_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(xb, x_off, x_b) || !check_range4(vb, v_off, nr_b) ||
            !check_range4(yb, y_out_off, nr_b) ||
            (lsb != nil && !check_range4(lsb, ls_off, ls_b)) ||
            (sb != nil && !check_range4(sb, summary_off, s_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{yb, y_out_off, nr_b}, {sb, summary_off, s_b}};
        mtl_range ins[3] = {{xb, x_off, x_b},
                            {lsb, ls_off, lsb != nil ? ls_b : 0u},
                            {vb, v_off, nr_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

        BmGpScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_mvm_impl(ctx, cb, sc, desc, xb, x_off, lsb, ls_off, vb,
                             v_off, yb, y_out_off, sb, summary_off, 0u,
                             desc->n);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_gp_fit_exact_f32_encode(
    bm_gpu_gp *ctx, void *cb_ptr, const bm_gp_fit_desc *desc, void *x_buf,
    size_t x_off, void *y_buf, size_t y_off, void *ls_buf, size_t ls_off,
    void *l_out_buf, size_t l_out_off, void *alpha_out_buf,
    size_t alpha_out_off, void *grad_out_buf, size_t grad_out_off,
    void *summary_buf, size_t summary_off, const bm_gp_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_fit_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)l_out_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)alpha_out_buf;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)grad_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
        const size_t y_b = (size_t)desc->n * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t l_b = (size_t)desc->n * desc->n * sizeof(float);
        const size_t g_b = (size_t)(2u + desc->d) * sizeof(float);
        const size_t s_b = BM_GP_FIT_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(xb, x_off, x_b) || !check_range4(yb, y_off, y_b) ||
            !check_range4(lb, l_out_off, l_b) ||
            !check_range4(ab, alpha_out_off, y_b) ||
            (lsb != nil && !check_range4(lsb, ls_off, ls_b)) ||
            (gb != nil && !check_range4(gb, grad_out_off, g_b)) ||
            (sb != nil && !check_range4(sb, summary_off, s_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[4] = {{lb, l_out_off, l_b},
                             {ab, alpha_out_off, y_b},
                             {gb, grad_out_off, gb != nil ? g_b : 0u},
                             {sb, summary_off, sb != nil ? s_b : 0u}};
        mtl_range ins[3] = {{xb, x_off, x_b},
                            {yb, y_off, y_b},
                            {lsb, ls_off, lsb != nil ? ls_b : 0u}};
        if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

        BmGpScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_fit_exact_impl(ctx, cb, sc, desc, xb, x_off, yb, y_off, lsb,
                                   ls_off, lb, l_out_off, ab, alpha_out_off, gb,
                                   grad_out_off, sb, summary_off);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_gp_predict_f32_encode(
    bm_gpu_gp *ctx, void *cb_ptr, const bm_gp_predict_desc *desc,
    void *x_train_buf, size_t x_train_off, void *l_buf, size_t l_off,
    void *alpha_buf, size_t alpha_off, void *x_test_buf, size_t x_test_off,
    void *ls_buf, size_t ls_off, void *mean_out_buf, size_t mean_out_off,
    void *var_out_buf, size_t var_out_off, void *cov_out_buf,
    size_t cov_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_predict_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xtr = (__bridge id<MTLBuffer>)x_train_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)l_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)alpha_buf;
        id<MTLBuffer> xte = (__bridge id<MTLBuffer>)x_test_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mean_out_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)var_out_buf;
        id<MTLBuffer> covb = (__bridge id<MTLBuffer>)cov_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const int need_l = (vb != nil || covb != nil);
        const size_t xtr_b = (size_t)desc->n_train * desc->d * sizeof(float);
        const size_t l_b =
            (size_t)desc->n_train * desc->n_train * sizeof(float);
        const size_t a_b = (size_t)desc->n_train * sizeof(float);
        const size_t xte_b = (size_t)desc->n_test * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t m_b = (size_t)desc->n_test * sizeof(float);
        size_t cov_b = 0u;
        if (covb != nil) {
            size_t tt = 0u;
            if (mul_ovf_sz(desc->n_test, desc->n_test, &tt) ||
                tt > ((size_t)1u << 30) ||
                mul_ovf_sz(tt, sizeof(float), &cov_b)) {
                return BM_ERR_RANGE;
            }
        }
        const size_t s_b = BM_GP_PREDICT_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(xtr, x_train_off, xtr_b) ||
            (need_l && !check_range4(lb, l_off, l_b)) ||
            !check_range4(ab, alpha_off, a_b) ||
            !check_range4(xte, x_test_off, xte_b) ||
            !check_range4(mb, mean_out_off, m_b) ||
            (lsb != nil && !check_range4(lsb, ls_off, ls_b)) ||
            (vb != nil && !check_range4(vb, var_out_off, m_b)) ||
            (covb != nil && !check_range4(covb, cov_out_off, cov_b)) ||
            (sb != nil && !check_range4(sb, summary_off, s_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[4] = {{mb, mean_out_off, m_b},
                             {vb, var_out_off, vb != nil ? m_b : 0u},
                             {covb, cov_out_off, covb != nil ? cov_b : 0u},
                             {sb, summary_off, sb != nil ? s_b : 0u}};
        mtl_range ins[5] = {{xtr, x_train_off, xtr_b},
                            {lb, l_off, need_l ? l_b : 0u},
                            {ab, alpha_off, a_b},
                            {xte, x_test_off, xte_b},
                            {lsb, ls_off, lsb != nil ? ls_b : 0u}};
        if (check_mtl_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

        BmGpScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_predict_impl(ctx, cb, sc, desc, xtr, x_train_off, lb, l_off,
                                 ab, alpha_off, xte, x_test_off, lsb, ls_off,
                                 mb, mean_out_off, vb, var_out_off, covb,
                                 cov_out_off, sb, summary_off, 0u,
                                 desc->n_test);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_gp_sgpr_fit_f32_encode(
    bm_gpu_gp *ctx, void *cb_ptr, const bm_gp_sgpr_desc *desc, void *x_buf,
    size_t x_off, void *y_buf, size_t y_off, void *z_buf, size_t z_off,
    void *ls_buf, size_t ls_off, void *lm_out_buf, size_t lm_out_off,
    void *la_out_buf, size_t la_out_off, void *alpha_m_out_buf,
    size_t alpha_m_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_sgpr_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> zb = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> lmb = (__bridge id<MTLBuffer>)lm_out_buf;
        id<MTLBuffer> lab = (__bridge id<MTLBuffer>)la_out_buf;
        id<MTLBuffer> amb = (__bridge id<MTLBuffer>)alpha_m_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
        const size_t y_b = (size_t)desc->n * sizeof(float);
        const size_t z_b = (size_t)desc->m * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t mm_b = (size_t)desc->m * desc->m * sizeof(float);
        const size_t am_b = (size_t)desc->m * sizeof(float);
        const size_t s_b = BM_GP_SGPR_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(xb, x_off, x_b) || !check_range4(yb, y_off, y_b) ||
            !check_range4(zb, z_off, z_b) ||
            !check_range4(lmb, lm_out_off, mm_b) ||
            !check_range4(lab, la_out_off, mm_b) ||
            !check_range4(amb, alpha_m_out_off, am_b) ||
            (lsb != nil && !check_range4(lsb, ls_off, ls_b)) ||
            (sb != nil && !check_range4(sb, summary_off, s_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[4] = {{lmb, lm_out_off, mm_b},
                             {lab, la_out_off, mm_b},
                             {amb, alpha_m_out_off, am_b},
                             {sb, summary_off, sb != nil ? s_b : 0u}};
        mtl_range ins[4] = {{xb, x_off, x_b},
                            {yb, y_off, y_b},
                            {zb, z_off, z_b},
                            {lsb, ls_off, lsb != nil ? ls_b : 0u}};
        if (check_mtl_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

        BmGpScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_sgpr_fit_impl(ctx, cb, sc, desc, xb, x_off, yb, y_off, zb,
                                  z_off, lsb, ls_off, lmb, lm_out_off, lab,
                                  la_out_off, amb, alpha_m_out_off, sb,
                                  summary_off, 0u, desc->n, nil, 1);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_gp_sgpr_predict_f32_encode(
    bm_gpu_gp *ctx, void *cb_ptr, const bm_gp_sgpr_predict_desc *desc,
    void *z_buf, size_t z_off, void *lm_buf, size_t lm_off, void *la_buf,
    size_t la_off, void *alpha_m_buf, size_t alpha_m_off, void *x_test_buf,
    size_t x_test_off, void *ls_buf, size_t ls_off, void *mean_out_buf,
    size_t mean_out_off, void *var_out_buf, size_t var_out_off,
    void *summary_buf, size_t summary_off, const bm_gp_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_sgpr_predict_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> zb = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> lmb = (__bridge id<MTLBuffer>)lm_buf;
        id<MTLBuffer> lab = (__bridge id<MTLBuffer>)la_buf;
        id<MTLBuffer> amb = (__bridge id<MTLBuffer>)alpha_m_buf;
        id<MTLBuffer> xte = (__bridge id<MTLBuffer>)x_test_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mean_out_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)var_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const int need_var = (vb != nil);
        const size_t z_b = (size_t)desc->m * desc->d * sizeof(float);
        const size_t mm_b = (size_t)desc->m * desc->m * sizeof(float);
        const size_t am_b = (size_t)desc->m * sizeof(float);
        const size_t xt_b = (size_t)desc->n_test * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t o_b = (size_t)desc->n_test * sizeof(float);
        const size_t s_b = BM_GP_PREDICT_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(zb, z_off, z_b) ||
            (need_var && !check_range4(lmb, lm_off, mm_b)) ||
            (need_var && !check_range4(lab, la_off, mm_b)) ||
            !check_range4(amb, alpha_m_off, am_b) ||
            !check_range4(xte, x_test_off, xt_b) ||
            !check_range4(mb, mean_out_off, o_b) ||
            (lsb != nil && !check_range4(lsb, ls_off, ls_b)) ||
            (vb != nil && !check_range4(vb, var_out_off, o_b)) ||
            (sb != nil && !check_range4(sb, summary_off, s_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[3] = {{mb, mean_out_off, o_b},
                             {vb, var_out_off, vb != nil ? o_b : 0u},
                             {sb, summary_off, sb != nil ? s_b : 0u}};
        mtl_range ins[6] = {{zb, z_off, z_b},
                            {lmb, lm_off, need_var ? mm_b : 0u},
                            {lab, la_off, need_var ? mm_b : 0u},
                            {amb, alpha_m_off, am_b},
                            {xte, x_test_off, xt_b},
                            {lsb, ls_off, lsb != nil ? ls_b : 0u}};
        if (check_mtl_overlaps(outs, 3u, ins, 6u)) return BM_ERR_ARG;

        BmGpScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_sgpr_predict_impl(ctx, cb, sc, desc, zb, z_off, lmb, lm_off,
                                      lab, la_off, amb, alpha_m_off, xte,
                                      x_test_off, lsb, ls_off, mb, mean_out_off,
                                      vb, var_out_off, sb, summary_off, 0u,
                                      desc->n_test);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_gp_cg_solve_f32_encode(
    bm_gpu_gp *ctx, void *cb_ptr, const bm_gp_cg_desc *desc, void *x_buf,
    size_t x_off, void *ls_buf, size_t ls_off, void *b_buf, size_t b_off,
    void *v_out_buf, size_t v_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_cg_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t nr_b = (size_t)desc->n * desc->r * sizeof(float);
        const size_t s_b = BM_GP_CG_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(xb, x_off, x_b) || !check_range4(bb, b_off, nr_b) ||
            !check_range4(vb, v_out_off, nr_b) ||
            (lsb != nil && !check_range4(lsb, ls_off, ls_b)) ||
            (sb != nil && !check_range4(sb, summary_off, s_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{vb, v_out_off, nr_b},
                             {sb, summary_off, sb != nil ? s_b : 0u}};
        mtl_range ins[3] = {{xb, x_off, x_b},
                            {lsb, ls_off, lsb != nil ? ls_b : 0u},
                            {bb, b_off, nr_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

        BmGpScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_cg_solve_impl(ctx, cb, sc, desc, xb, x_off, lsb, ls_off, bb,
                                  b_off, vb, v_out_off, sb, summary_off);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_gp_acq_f32_encode(
    bm_gpu_gp *ctx, void *cb_ptr, const bm_gp_acq_desc *desc, void *mean_buf,
    size_t mean_off, void *cov_or_var_buf, size_t cov_or_var_off,
    void *acq_out_buf, size_t acq_out_off, void *best_idx_out_buf,
    size_t best_idx_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_acq_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mean_buf;
        id<MTLBuffer> covb = (__bridge id<MTLBuffer>)cov_or_var_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)acq_out_buf;
        id<MTLBuffer> bib = (__bridge id<MTLBuffer>)best_idx_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t mean_b = (size_t)desc->n_cand * desc->q * sizeof(float);
        const size_t cov_b =
            (size_t)desc->n_cand * desc->q * desc->q * sizeof(float);
        const size_t out_b = (size_t)desc->n_cand * sizeof(float);
        const size_t bi_b = sizeof(uint32_t);
        const size_t s_b = BM_GP_ACQ_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(mb, mean_off, mean_b) ||
            !check_range4(covb, cov_or_var_off, cov_b) ||
            !check_range4(ab, acq_out_off, out_b) ||
            (bib != nil && !check_range4(bib, best_idx_out_off, bi_b)) ||
            (sb != nil && !check_range4(sb, summary_off, s_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[3] = {{ab, acq_out_off, out_b},
                             {bib, best_idx_out_off, bib != nil ? bi_b : 0u},
                             {sb, summary_off, sb != nil ? s_b : 0u}};
        mtl_range ins[2] = {{mb, mean_off, mean_b},
                            {covb, cov_or_var_off, cov_b}};
        if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

        BmGpScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_acq_impl(ctx, cb, sc, desc, mb, mean_off, covb,
                             cov_or_var_off, ab, acq_out_off, bib,
                             best_idx_out_off, sb, summary_off, 0u,
                             desc->n_cand);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Synchronous Mode Resolution & Private-Buffer Discipline
// ---------------------------------------------------------------------------

static bm_gp_mode resolve_sync_mode(bm_gp_mode cfg, int any_priv,
                                    uint64_t work_score, uint64_t gpu_thresh,
                                    uint64_t hetero_thresh)
{
    if (cfg == BM_GP_CPU) return BM_GP_CPU;
    if (cfg == BM_GP_GPU) return BM_GP_GPU;
    if (cfg == BM_GP_HETERO) return BM_GP_HETERO;
    // BM_GP_AUTO: never route private buffers to CPU or HETERO!
    if (any_priv) return BM_GP_GPU;
    if (hetero_thresh != UINT64_MAX && work_score >= hetero_thresh) {
        return BM_GP_HETERO;
    }
    if (work_score >= gpu_thresh) return BM_GP_GPU;
    return BM_GP_CPU;
}

static void mirror_upper_host(float *mat, uint32_t n)
{
    const uint32_t blk = 32u;
    for (uint32_t r0 = 0u; r0 < n; r0 += blk) {
        uint32_t r1 = r0 + blk < n ? r0 + blk : n;
        for (uint32_t c0 = r0; c0 < n; c0 += blk) {
            uint32_t c1 = c0 + blk < n ? c0 + blk : n;
            for (uint32_t r = r0; r < r1; r++) {
                uint32_t cs = (c0 > r + 1u) ? c0 : (r + 1u);
                const float *mr = mat + (size_t)r * n;
                for (uint32_t c = cs; c < c1; c++) {
                    mat[(size_t)c * n + r] = mr[c];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous APIs (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_gp_kernel_f32(bm_gpu_gp *ctx, const bm_gp_kernel_desc *desc,
                               void *x_buf, void *y_buf, void *ls_buf,
                               void *k_out_buf, const bm_gp_params *params,
                               bm_gp_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_kernel_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> kb = (__bridge id<MTLBuffer>)k_out_buf;
        const int sym = (desc->flags & BM_GP_KERNEL_SYMMETRIC) != 0u;
        const int upper_only = (desc->flags & BM_GP_KERNEL_UPPER_ONLY) != 0u;
        if (sym && yb != nil && yb != xb) return BM_ERR_ARG;
        id<MTLBuffer> y_use = sym ? xb : yb;
        const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
        const size_t y_b = (size_t)desc->m * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t k_b = (size_t)desc->n * desc->m * sizeof(float);
        if (!check_range4(xb, 0u, x_b) || !check_range4(y_use, 0u, y_b) ||
            !check_range4(kb, 0u, k_b) ||
            (lsb != nil && !check_range4(lsb, 0u, ls_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[1] = {{kb, 0u, k_b}};
        mtl_range ins[3] = {
            {xb, 0u, x_b}, {y_use, 0u, y_b}, {lsb, 0u, lsb != nil ? ls_b : 0u}};
        if (check_mtl_overlaps(outs, 1u, ins, 3u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(xb) || is_private_buf(y_use) ||
                             is_private_buf(lsb) || is_private_buf(kb);
        if ((ctx->mode == BM_GP_CPU || ctx->mode == BM_GP_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)desc->n * desc->m * desc->d;
        const bm_gp_mode eff =
            resolve_sync_mode(ctx->mode, any_priv, work, 2000000ull,
                              16000000ull);
        const uint32_t threads = (params != NULL) ? params->threads : 0u;

        if (eff == BM_GP_CPU) {
            return bm_cpu_gp_kernel_f32(
                desc, (const float *)xb.contents,
                sym ? NULL : (const float *)y_use.contents,
                lsb != nil ? (const float *)lsb.contents : NULL,
                (float *)kb.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmGpScratch *sc = ctx->sync_scratch;

        if (eff == BM_GP_HETERO) {
            const uint64_t row_bytes = (uint64_t)desc->m * sizeof(float);
            const uint64_t step = cacheline_step_u64(row_bytes);
            const uint64_t key =
                mix_key(desc->n, desc->m, desc->d,
                        ((uint64_t)desc->kernel.type << 8) | desc->flags);
            const double frac = hetero_choose_frac(
                ctx, GP_OP_KERNEL, key, (double)work, sym ? 0.60 : 0.82);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_gp_kernel_f32(
                    desc, (const float *)xb.contents,
                    sym ? NULL : (const float *)y_use.contents,
                    lsb != nil ? (const float *)lsb.contents : NULL,
                    (float *)kb.contents, params, info);
            }
            const uint32_t g_rows =
                choose_hetero_gpu_items(desc->n, frac, step, 1u);
            if (g_rows > 0u && g_rows < desc->n) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                // In symmetric mode, neither side mirrors during concurrent pass
                // so rows [0, g_rows) and [g_rows, n) remain 128B disjoint.
                st = encode_kernel_impl(ctx, cb, sc, desc, xb, 0u, y_use, 0u,
                                        lsb, 0u, kb, 0u, nil, 0u, 0u, g_rows,
                                        0);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, GP_OP_KERNEL, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_commit = host_uptime_ns();
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gp_kernel_range_f32(
                    desc, (const float *)xb.contents,
                    (const float *)y_use.contents,
                    lsb != nil ? (const float *)lsb.contents : NULL, g_rows,
                    desc->n, (float *)kb.contents, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                int gpu_early = 0;
                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();
                bm_status est = BM_OK;
                if (gst == BM_OK) {
                    const gpu_prep_state *pst =
                        (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(pst->err_flags);
                }
                if (gst == BM_OK && est == BM_OK && cst == BM_OK) {
                    if (sym && !upper_only) {
                        mirror_upper_host((float *)kb.contents, desc->n);
                    }
                    double gw = (double)g_rows * desc->m * desc->d;
                    double cw = (double)(desc->n - g_rows) * desc->m * desc->d;
                    if (sym) {
                        // Upper-triangle work proportional to rows * (2n - rows)
                        gw = (double)g_rows *
                             (double)(2u * desc->n - g_rows) * 0.5 * desc->d;
                        cw = (double)(desc->n - g_rows) *
                             (double)(desc->n - g_rows) * 0.5 * desc->d;
                    }
                    hetero_record(ctx, GP_OP_KERNEL, key, gw, cw, t_commit, cb,
                                  t_c1 - t_c0, t_g1 - t_c0, sig == 0ull,
                                  gpu_early);
                    if (info != NULL) info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (est != BM_OK) return est;
                return cst;
            }
        }

        // Pure GPU fallback (also used for BM_GP_GPU and private buffers).
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_kernel_impl(ctx, cb, sc, desc, xb, 0u, y_use, 0u, lsb, 0u,
                                kb, 0u, nil, 0u, 0u, desc->n, 1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_prep_state *pst =
                (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE].contents;
            est = state_err_to_status(pst->err_flags);
        }
        if (gst == BM_OK && est == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_gp_kernel_mvm_f32(bm_gpu_gp *ctx, const bm_gp_mvm_desc *desc,
                                   void *x_buf, void *ls_buf, void *v_buf,
                                   void *y_out_buf, const bm_gp_params *params,
                                   bm_gp_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_mvm_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_out_buf;
        const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t nr_b = (size_t)desc->n * desc->r * sizeof(float);
        if (!check_range4(xb, 0u, x_b) || !check_range4(vb, 0u, nr_b) ||
            !check_range4(yb, 0u, nr_b) ||
            (lsb != nil && !check_range4(lsb, 0u, ls_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[1] = {{yb, 0u, nr_b}};
        mtl_range ins[3] = {
            {xb, 0u, x_b}, {lsb, 0u, lsb != nil ? ls_b : 0u}, {vb, 0u, nr_b}};
        if (check_mtl_overlaps(outs, 1u, ins, 3u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(xb) || is_private_buf(lsb) ||
                             is_private_buf(vb) || is_private_buf(yb);
        if ((ctx->mode == BM_GP_CPU || ctx->mode == BM_GP_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)desc->n * desc->n * (desc->d + desc->r);
        const bm_gp_mode eff =
            resolve_sync_mode(ctx->mode, any_priv, work, 2000000ull,
                              32000000ull);
        const uint32_t threads = (params != NULL) ? params->threads : 0u;

        if (eff == BM_GP_CPU) {
            return bm_cpu_gp_kernel_mvm_f32(
                desc, (const float *)xb.contents,
                lsb != nil ? (const float *)lsb.contents : NULL,
                (const float *)vb.contents, (float *)yb.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmGpScratch *sc = ctx->sync_scratch;

        if (eff == BM_GP_HETERO) {
            const uint64_t row_bytes = (uint64_t)desc->r * sizeof(float);
            const uint64_t step = cacheline_step_u64(row_bytes);
            const uint64_t key =
                mix_key(desc->n, desc->d, desc->r, (uint64_t)desc->kernel.type);
            const double frac = hetero_choose_frac(ctx, GP_OP_MVM, key,
                                                   (double)work, 0.85);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_gp_kernel_mvm_f32(
                    desc, (const float *)xb.contents,
                    lsb != nil ? (const float *)lsb.contents : NULL,
                    (const float *)vb.contents, (float *)yb.contents, params,
                    info);
            }
            const uint32_t g_rows =
                choose_hetero_gpu_items(desc->n, frac, step, 1u);
            if (g_rows > 0u && g_rows < desc->n) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_mvm_impl(ctx, cb, sc, desc, xb, 0u, lsb, 0u, vb, 0u,
                                     yb, 0u, nil, 0u, 0u, g_rows);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait = want_hetero_cal_wait(ctx, GP_OP_MVM, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_commit = host_uptime_ns();
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gp_kernel_mvm_range_f32(
                    desc, (const float *)xb.contents,
                    lsb != nil ? (const float *)lsb.contents : NULL,
                    (const float *)vb.contents, g_rows, desc->n,
                    (float *)yb.contents, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                int gpu_early = 0;
                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();
                bm_status est = BM_OK;
                if (gst == BM_OK) {
                    const gpu_prep_state *pst =
                        (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(pst->err_flags);
                }
                if (gst == BM_OK && est == BM_OK && cst == BM_OK) {
                    double per_row =
                        (double)desc->n * (double)(desc->d + desc->r);
                    hetero_record(ctx, GP_OP_MVM, key, (double)g_rows * per_row,
                                  (double)(desc->n - g_rows) * per_row,
                                  t_commit, cb, t_c1 - t_c0, t_g1 - t_c0,
                                  sig == 0ull, gpu_early);
                    if (info != NULL) info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (est != BM_OK) return est;
                return cst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_mvm_impl(ctx, cb, sc, desc, xb, 0u, lsb, 0u, vb, 0u, yb, 0u,
                             nil, 0u, 0u, desc->n);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_prep_state *pst =
                (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE].contents;
            est = state_err_to_status(pst->err_flags);
        }
        if (gst == BM_OK && est == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_gp_fit_exact_f32(bm_gpu_gp *ctx, const bm_gp_fit_desc *desc,
                                  void *x_buf, void *y_buf, void *ls_buf,
                                  void *l_out_buf, void *alpha_out_buf,
                                  void *grad_out_buf,
                                  const bm_gp_params *params,
                                  bm_gp_fit_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_fit_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)l_out_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)alpha_out_buf;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)grad_out_buf;
        const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
        const size_t y_b = (size_t)desc->n * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t l_b = (size_t)desc->n * desc->n * sizeof(float);
        const size_t g_b = (size_t)(2u + desc->d) * sizeof(float);
        if (!check_range4(xb, 0u, x_b) || !check_range4(yb, 0u, y_b) ||
            !check_range4(lb, 0u, l_b) || !check_range4(ab, 0u, y_b) ||
            (lsb != nil && !check_range4(lsb, 0u, ls_b)) ||
            (gb != nil && !check_range4(gb, 0u, g_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[3] = {
            {lb, 0u, l_b}, {ab, 0u, y_b}, {gb, 0u, gb != nil ? g_b : 0u}};
        mtl_range ins[3] = {
            {xb, 0u, x_b}, {yb, 0u, y_b}, {lsb, 0u, lsb != nil ? ls_b : 0u}};
        if (check_mtl_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(xb) || is_private_buf(yb) ||
                             is_private_buf(lsb) || is_private_buf(lb) ||
                             is_private_buf(ab) || is_private_buf(gb);
        if ((ctx->mode == BM_GP_CPU || ctx->mode == BM_GP_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)desc->n * desc->n * desc->n;
        const bm_gp_mode eff = resolve_sync_mode(ctx->mode, any_priv, work,
                                                 100000000ull, UINT64_MAX);
        if (eff == BM_GP_CPU) {
            return bm_cpu_gp_fit_exact_f32(
                desc, (const float *)xb.contents, (const float *)yb.contents,
                lsb != nil ? (const float *)lsb.contents : NULL,
                (float *)lb.contents, (float *)ab.contents,
                gb != nil ? (float *)gb.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmGpScratch *sc = ctx->sync_scratch;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_fit_exact_impl(ctx, cb, sc, desc, xb, 0u, yb, 0u, lsb, 0u,
                                   lb, 0u, ab, 0u, gb, 0u, nil, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_prep_state *pst =
                (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE].contents;
            est = state_err_to_status(pst->err_flags);
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_ns = gpu_ns;
                info->spd_fail_row = pst->spd_fail;
                if (est == BM_OK) {
                    info->lml = (double)pst->s0_hi + (double)pst->s0_lo;
                    info->quad_form = (double)pst->s1_hi + (double)pst->s1_lo;
                    info->logdet_half = (double)pst->s2_hi + (double)pst->s2_lo;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_gp_predict_f32(bm_gpu_gp *ctx, const bm_gp_predict_desc *desc,
                                void *x_train_buf, void *l_buf, void *alpha_buf,
                                void *x_test_buf, void *ls_buf,
                                void *mean_out_buf, void *var_out_buf,
                                void *cov_out_buf, const bm_gp_params *params,
                                bm_gp_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_predict_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> xtr = (__bridge id<MTLBuffer>)x_train_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)l_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)alpha_buf;
        id<MTLBuffer> xte = (__bridge id<MTLBuffer>)x_test_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mean_out_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)var_out_buf;
        id<MTLBuffer> covb = (__bridge id<MTLBuffer>)cov_out_buf;
        const int need_l = (vb != nil || covb != nil);
        const size_t xtr_b = (size_t)desc->n_train * desc->d * sizeof(float);
        const size_t l_b =
            (size_t)desc->n_train * desc->n_train * sizeof(float);
        const size_t a_b = (size_t)desc->n_train * sizeof(float);
        const size_t xte_b = (size_t)desc->n_test * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t m_b = (size_t)desc->n_test * sizeof(float);
        size_t cov_b = 0u;
        if (covb != nil) {
            size_t tt = 0u;
            if (mul_ovf_sz(desc->n_test, desc->n_test, &tt) ||
                tt > ((size_t)1u << 30) ||
                mul_ovf_sz(tt, sizeof(float), &cov_b)) {
                return BM_ERR_RANGE;
            }
        }
        if (!check_range4(xtr, 0u, xtr_b) ||
            (need_l && !check_range4(lb, 0u, l_b)) ||
            !check_range4(ab, 0u, a_b) || !check_range4(xte, 0u, xte_b) ||
            !check_range4(mb, 0u, m_b) ||
            (lsb != nil && !check_range4(lsb, 0u, ls_b)) ||
            (vb != nil && !check_range4(vb, 0u, m_b)) ||
            (covb != nil && !check_range4(covb, 0u, cov_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[3] = {{mb, 0u, m_b},
                             {vb, 0u, vb != nil ? m_b : 0u},
                             {covb, 0u, covb != nil ? cov_b : 0u}};
        mtl_range ins[5] = {{xtr, 0u, xtr_b},
                            {lb, 0u, need_l ? l_b : 0u},
                            {ab, 0u, a_b},
                            {xte, 0u, xte_b},
                            {lsb, 0u, lsb != nil ? ls_b : 0u}};
        if (check_mtl_overlaps(outs, 3u, ins, 5u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(xtr) ||
                             (need_l && is_private_buf(lb)) ||
                             is_private_buf(ab) || is_private_buf(xte) ||
                             is_private_buf(lsb) || is_private_buf(mb) ||
                             is_private_buf(vb) || is_private_buf(covb);
        if ((ctx->mode == BM_GP_CPU || ctx->mode == BM_GP_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)desc->n_test * desc->n_train *
            (need_l ? (desc->d + desc->n_train) : desc->d);
        const bm_gp_mode eff =
            resolve_sync_mode(ctx->mode, any_priv, work, 4000000ull,
                              (covb == nil) ? 64000000ull : UINT64_MAX);
        const uint32_t threads = (params != NULL) ? params->threads : 0u;

        if (eff == BM_GP_CPU) {
            return bm_cpu_gp_predict_f32(
                desc, (const float *)xtr.contents,
                need_l ? (const float *)lb.contents : NULL,
                (const float *)ab.contents, (const float *)xte.contents,
                lsb != nil ? (const float *)lsb.contents : NULL,
                (float *)mb.contents, vb != nil ? (float *)vb.contents : NULL,
                covb != nil ? (float *)covb.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmGpScratch *sc = ctx->sync_scratch;

        if (eff == BM_GP_HETERO && covb == nil) {
            const uint64_t step = cacheline_step_u64(sizeof(float)); // 32 items
            const uint64_t key =
                mix_key(desc->n_train, desc->n_test, desc->d,
                        ((uint64_t)desc->kernel.type << 8) |
                            (vb != nil ? 1ull : 0ull));
            const double frac = hetero_choose_frac(ctx, GP_OP_PREDICT, key,
                                                   (double)work, 0.65);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_gp_predict_f32(
                    desc, (const float *)xtr.contents,
                    need_l ? (const float *)lb.contents : NULL,
                    (const float *)ab.contents, (const float *)xte.contents,
                    lsb != nil ? (const float *)lsb.contents : NULL,
                    (float *)mb.contents,
                    vb != nil ? (float *)vb.contents : NULL, NULL, params,
                    info);
            }
            const uint32_t g_test =
                choose_hetero_gpu_items(desc->n_test, frac, step, 1u);
            if (g_test > 0u && g_test < desc->n_test) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_predict_impl(ctx, cb, sc, desc, xtr, 0u, lb, 0u, ab,
                                         0u, xte, 0u, lsb, 0u, mb, 0u, vb, 0u,
                                         nil, 0u, nil, 0u, 0u, g_test);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, GP_OP_PREDICT, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_commit = host_uptime_ns();
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gp_predict_range_f32(
                    desc, (const float *)xtr.contents,
                    need_l ? (const float *)lb.contents : NULL,
                    (const float *)ab.contents, (const float *)xte.contents,
                    lsb != nil ? (const float *)lsb.contents : NULL, g_test,
                    desc->n_test, (float *)mb.contents,
                    vb != nil ? (float *)vb.contents : NULL, NULL, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                int gpu_early = 0;
                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();
                bm_status est = BM_OK;
                if (gst == BM_OK) {
                    const gpu_prep_state *pst =
                        (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(pst->err_flags);
                }
                if (gst == BM_OK && est == BM_OK && cst == BM_OK) {
                    double per = (double)work / (double)desc->n_test;
                    hetero_record(ctx, GP_OP_PREDICT, key, (double)g_test * per,
                                  (double)(desc->n_test - g_test) * per,
                                  t_commit, cb, t_c1 - t_c0, t_g1 - t_c0,
                                  sig == 0ull, gpu_early);
                    if (info != NULL) info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (est != BM_OK) return est;
                return cst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_predict_impl(ctx, cb, sc, desc, xtr, 0u, lb, 0u, ab, 0u,
                                 xte, 0u, lsb, 0u, mb, 0u, vb, 0u, covb, 0u,
                                 nil, 0u, 0u, desc->n_test);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_prep_state *pst =
                (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE].contents;
            est = state_err_to_status(pst->err_flags);
        }
        if (gst == BM_OK && est == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_gp_sgpr_fit_f32(bm_gpu_gp *ctx, const bm_gp_sgpr_desc *desc,
                                 void *x_buf, void *y_buf, void *z_buf,
                                 void *ls_buf, void *lm_out_buf,
                                 void *la_out_buf, void *alpha_m_out_buf,
                                 const bm_gp_params *params,
                                 bm_gp_sgpr_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_sgpr_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> zb = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> lmb = (__bridge id<MTLBuffer>)lm_out_buf;
        id<MTLBuffer> lab = (__bridge id<MTLBuffer>)la_out_buf;
        id<MTLBuffer> amb = (__bridge id<MTLBuffer>)alpha_m_out_buf;
        const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
        const size_t y_b = (size_t)desc->n * sizeof(float);
        const size_t z_b = (size_t)desc->m * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t mm_b = (size_t)desc->m * desc->m * sizeof(float);
        const size_t am_b = (size_t)desc->m * sizeof(float);
        if (!check_range4(xb, 0u, x_b) || !check_range4(yb, 0u, y_b) ||
            !check_range4(zb, 0u, z_b) || !check_range4(lmb, 0u, mm_b) ||
            !check_range4(lab, 0u, mm_b) || !check_range4(amb, 0u, am_b) ||
            (lsb != nil && !check_range4(lsb, 0u, ls_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[3] = {{lmb, 0u, mm_b}, {lab, 0u, mm_b}, {amb, 0u, am_b}};
        mtl_range ins[4] = {{xb, 0u, x_b},
                            {yb, 0u, y_b},
                            {zb, 0u, z_b},
                            {lsb, 0u, lsb != nil ? ls_b : 0u}};
        if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(xb) || is_private_buf(yb) ||
                             is_private_buf(zb) || is_private_buf(lsb) ||
                             is_private_buf(lmb) || is_private_buf(lab) ||
                             is_private_buf(amb);
        if ((ctx->mode == BM_GP_CPU || ctx->mode == BM_GP_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work =
            (uint64_t)desc->n * desc->m * (desc->m + desc->d);
        const bm_gp_mode eff =
            resolve_sync_mode(ctx->mode, any_priv, work, 8000000ull,
                              64000000ull);
        const uint32_t threads = (params != NULL) ? params->threads : 0u;

        if (eff == BM_GP_CPU) {
            return bm_cpu_gp_sgpr_fit_f32(
                desc, (const float *)xb.contents, (const float *)yb.contents,
                (const float *)zb.contents,
                lsb != nil ? (const float *)lsb.contents : NULL,
                (float *)lmb.contents, (float *)lab.contents,
                (float *)amb.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmGpScratch *sc = ctx->sync_scratch;

        if (eff == BM_GP_HETERO) {
            const uint32_t m = desc->m;
            const float sf2_f =
                desc->kernel.signal_std * desc->kernel.signal_std;
            const int use_vfe_raw =
                (desc->method == BM_GP_SGPR_VFE &&
                 desc->jitter >= 1e-6f * sf2_f && m >= 64u)
                    ? 1
                    : 0;
            const uint64_t key =
                mix_key(desc->n, desc->m, desc->d,
                        ((uint64_t)use_vfe_raw << 16) |
                            ((uint64_t)desc->kernel.type << 8) |
                            (uint64_t)desc->method);
            const double frac = hetero_choose_frac(ctx, GP_OP_SGPR_FIT, key,
                                                   (double)work, 0.85);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_gp_sgpr_fit_f32(
                    desc, (const float *)xb.contents,
                    (const float *)yb.contents, (const float *)zb.contents,
                    lsb != nil ? (const float *)lsb.contents : NULL,
                    (float *)lmb.contents, (float *)lab.contents,
                    (float *)amb.contents, params, info);
            }
            const uint32_t g_n =
                choose_hetero_gpu_items(desc->n, frac, 64ull, 1u);
            if (g_n > 0u && g_n < desc->n) {
                // Pre-allocate/reuse ALL host and shared GPU buffers BEFORE opening CB!
                const size_t mm = (size_t)m * m;
                if (ctx->het_a_cap < mm) {
                    double *p = (double *)realloc(ctx->het_a_cpu,
                                                  mm * sizeof(double));
                    if (p == NULL) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_MEMORY;
                    }
                    ctx->het_a_cpu = p;
                    ctx->het_a_cap = mm;
                }
                if (ctx->het_c_cap < (size_t)m) {
                    double *p = (double *)realloc(ctx->het_c_cpu,
                                                  (size_t)m * sizeof(double));
                    if (p == NULL) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_MEMORY;
                    }
                    ctx->het_c_cpu = p;
                    ctx->het_c_cap = (size_t)m;
                }
                if (!use_vfe_raw) {
                    if (ctx->het_lm_cap < mm) {
                        float *p = (float *)realloc(ctx->het_lm_inv,
                                                    mm * sizeof(float));
                        if (p == NULL) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_MEMORY;
                        }
                        ctx->het_lm_inv = p;
                        ctx->het_lm_cap = mm;
                    }
                    if (!ensure_sh(sc, ctx->dev, GP_SC_SH_LM_T, mm_b)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_MEMORY;
                    }
                    memset(ctx->het_lm_inv, 0, mm * sizeof(float));
                }
                float *lm_inv = use_vfe_raw ? NULL : ctx->het_lm_inv;
                double *a_cpu = ctx->het_a_cpu;
                double *c_cpu = ctx->het_c_cpu;
                // Step 1: K_mm -> Lm_out (and Lm_inv_t only if !use_vfe_raw)
                bm_gp_kernel_desc kmm_d = {m, m, desc->d, desc->kernel,
                                           BM_GP_KERNEL_SYMMETRIC};
                kmm_d.kernel.noise_std = sqrtf(desc->jitter);
                st = bm_cpu_gp_kernel_f32(
                    &kmm_d, (const float *)zb.contents, NULL,
                    lsb != nil ? (const float *)lsb.contents : NULL,
                    (float *)lmb.contents, params, NULL);
                if (st == BM_OK) {
                    int32_t cinfo = 0;
                    st = bm_cpu_spotrf(BM_LAPACK_LOWER, m,
                                       (float *)lmb.contents, m, &cinfo,
                                       threads);
                    if (st == BM_OK && cinfo > 0) {
                        if (info != NULL) {
                            memset(info, 0, sizeof *info);
                            info->spd_fail_row = (uint32_t)cinfo;
                        }
                        st = BM_ERR_RANGE;
                    }
                }
                if (st == BM_OK) {
                    float *lm = (float *)lmb.contents;
                    for (uint32_t r = 0u; r < m; r++) {
                        if (!isfinite(lm[(size_t)r * m + r])) {
                            st = BM_ERR_NONFINITE;
                            break;
                        }
                        if (lm[(size_t)r * m + r] <= 0.0f) {
                            if (info != NULL) {
                                memset(info, 0, sizeof *info);
                                info->spd_fail_row = r + 1u;
                            }
                            st = BM_ERR_RANGE;
                            break;
                        }
                        if (r + 1u < m) {
                            memset(lm + (size_t)r * m + r + 1u, 0,
                                   (size_t)(m - r - 1u) * sizeof(float));
                        }
                        if (!use_vfe_raw) {
                            lm_inv[(size_t)r * m + r] = 1.0f;
                        }
                    }
                }
                if (st == BM_OK && !use_vfe_raw) {
                    st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                      BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, m,
                                      m, 1.0f, (const float *)lmb.contents, m,
                                      lm_inv, m, threads);
                }
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                float *lm_inv_t = NULL;
                if (!use_vfe_raw) {
                    lm_inv_t = (float *)sc->_sh[GP_SC_SH_LM_T].contents;
                    for (uint32_t r = 0u; r < m; r++) {
                        for (uint32_t c = 0u; c < m; c++) {
                            lm_inv_t[(size_t)c * m + r] =
                                lm_inv[(size_t)r * m + c];
                        }
                    }
                }

                // Step 2: Concurrent GPU [0, g_n) + CPU [g_n, n) accumulation!
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_sgpr_fit_impl(
                    ctx, cb, sc, desc, xb, 0u, yb, 0u, zb, 0u, lsb, 0u, lmb, 0u,
                    lab, 0u, amb, 0u, nil, 0u, 0u, g_n,
                    use_vfe_raw ? nil : sc->_sh[GP_SC_SH_LM_T], 0);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, GP_OP_SGPR_FIT, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_commit = host_uptime_ns();
                [cb commit];

                double yd_c = 0.0, ldet_c = 0.0, trq_c = 0.0;
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gp_sgpr_accum_range_f32(
                    desc, (const float *)xb.contents,
                    (const float *)yb.contents, (const float *)zb.contents,
                    lsb != nil ? (const float *)lsb.contents : NULL, lm_inv_t,
                    g_n, desc->n, a_cpu, c_cpu, &yd_c, &ldet_c, &trq_c,
                    threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                int gpu_early = 0;
                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();
                bm_status est = BM_OK;
                double yd_tot = yd_c, ldet_tot = ldet_c, trq_tot = trq_c;
                if (gst == BM_OK) {
                    const gpu_prep_state *pst =
                        (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(pst->err_flags);
                    if (est == BM_OK && cst == BM_OK) {
                        yd_tot += (double)pst->s0_hi + (double)pst->s0_lo;
                        ldet_tot += (double)pst->s1_hi + (double)pst->s1_lo;
                        const float *a_gpu_df =
                            (const float *)sc->_sh[GP_SC_SH_A_DF].contents;
                        const float *c_gpu_df =
                            (const float *)sc->_sh[GP_SC_SH_C_DF].contents;
                        if (use_vfe_raw) {
                            for (uint32_t r = 0u; r < m; r++) {
                                c_cpu[r] += (double)c_gpu_df[2u * r] +
                                            (double)c_gpu_df[2u * r + 1u];
                                if (!isfinite(c_cpu[r])) est = BM_ERR_NONFINITE;
                                for (uint32_t c = r; c < m; c++) {
                                    size_t ij = (size_t)r * m + c;
                                    size_t ji = (size_t)c * m + r;
                                    double gv =
                                        (double)a_gpu_df[2u * ij] +
                                        (double)a_gpu_df[2u * ij + 1u];
                                    double cv = 0.5 * (a_cpu[ij] + a_cpu[ji]);
                                    double tv = gv + cv;
                                    if (!isfinite(tv)) est = BM_ERR_NONFINITE;
                                    a_cpu[ij] = tv;
                                    a_cpu[ji] = tv;
                                }
                            }
                            if (est == BM_OK) {
                                const double sn2_d =
                                    (double)desc->kernel.noise_std *
                                    (double)desc->kernel.noise_std;
                                est = bm_cpu_gp_vfe_congruence_f64(
                                    (const float *)lmb.contents, a_cpu, c_cpu,
                                    m, sn2_d, (float *)lab.contents,
                                    (float *)amb.contents, &trq_tot, threads);
                            }
                        } else {
                            trq_tot += (double)pst->s2_hi + (double)pst->s2_lo;
                            float *la = (float *)lab.contents;
                            float *am = (float *)amb.contents;
                            for (uint32_t r = 0u; r < m; r++) {
                                float amv =
                                    (float)(c_cpu[r] +
                                            (double)c_gpu_df[2u * r] +
                                            (double)c_gpu_df[2u * r + 1u]);
                                if (!isfinite(amv)) est = BM_ERR_NONFINITE;
                                am[r] = amv;
                                for (uint32_t c = r; c < m; c++) {
                                    size_t ij = (size_t)r * m + c;
                                    size_t ji = (size_t)c * m + r;
                                    double gv =
                                        (double)a_gpu_df[2u * ij] +
                                        (double)a_gpu_df[2u * ij + 1u];
                                    double cv = 0.5 * (a_cpu[ij] + a_cpu[ji]);
                                    float lv =
                                        (float)(gv + cv + ((r == c) ? 1.0 : 0.0));
                                    if (!isfinite(lv)) est = BM_ERR_NONFINITE;
                                    la[ij] = lv;
                                    la[ji] = lv;
                                }
                            }
                        }
                    }
                }

                if (gst != BM_OK || est != BM_OK || cst != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    if (gst != BM_OK) return gst;
                    if (est != BM_OK) return est;
                    return cst;
                }

                // Step 3: Final M x M Cholesky + solve + ELBO on CPU
                int32_t cinfo = 0;
                bm_status fst = bm_cpu_spotrf(
                    BM_LAPACK_LOWER, m, (float *)lab.contents, m, &cinfo,
                    threads);
                if (fst == BM_OK && cinfo > 0) {
                    if (info != NULL) {
                        memset(info, 0, sizeof *info);
                        info->spd_fail_row = (uint32_t)cinfo;
                    }
                    fst = BM_ERR_RANGE;
                }
                double logdet_la = 0.0;
                if (fst == BM_OK) {
                    float *la = (float *)lab.contents;
                    for (uint32_t r = 0u; r < m; r++) {
                        float dg = la[(size_t)r * m + r];
                        if (!isfinite(dg)) {
                            fst = BM_ERR_NONFINITE;
                            break;
                        }
                        if (dg <= 0.0f) {
                            if (info != NULL) {
                                memset(info, 0, sizeof *info);
                                info->spd_fail_row = r + 1u;
                            }
                            fst = BM_ERR_RANGE;
                            break;
                        }
                        logdet_la += log((double)dg);
                        if (r + 1u < m) {
                            memset(la + (size_t)r * m + r + 1u, 0,
                                   (size_t)(m - r - 1u) * sizeof(float));
                        }
                    }
                }
                double beta2 = 0.0;
                if (fst == BM_OK) {
                    fst = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                       BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT,
                                       m, 1u, 1.0f, (const float *)lab.contents,
                                       m, (float *)amb.contents, 1u, threads);
                }
                if (fst == BM_OK) {
                    const float *am = (const float *)amb.contents;
                    for (uint32_t i = 0u; i < m; i++) {
                        double bv = (double)am[i];
                        beta2 += bv * bv;
                    }
                    fst = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                       BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, m,
                                       1u, 1.0f, (const float *)lab.contents, m,
                                       (float *)amb.contents, 1u, threads);
                }
                if (fst == BM_OK) {
                    fst = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                       BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, m,
                                       1u, 1.0f, (const float *)lmb.contents, m,
                                       (float *)amb.contents, 1u, threads);
                }
                if (fst == BM_OK) {
                    const float *am = (const float *)amb.contents;
                    for (uint32_t i = 0u; i < m; i++) {
                        if (!isfinite(am[i])) {
                            fst = BM_ERR_NONFINITE;
                            break;
                        }
                    }
                }
                if (fst == BM_OK) {
                    const double sf2 = (double)desc->kernel.signal_std *
                                       (double)desc->kernel.signal_std;
                    const double sn2 = (double)desc->kernel.noise_std *
                                       (double)desc->kernel.noise_std;
                    double tpen = 0.0;
                    if (desc->method == BM_GP_SGPR_VFE) {
                        double diff = (double)desc->n * sf2 - trq_tot;
                        if (diff < 0.0) diff = 0.0;
                        tpen = 0.5 * diff / sn2;
                    }
                    double ldh = 0.5 * ldet_tot + logdet_la;
                    double elbo = -0.5 * (double)desc->n * GP_LOG_2PI_D - ldh -
                                  0.5 * (yd_tot - beta2) - tpen;
                    if (!isfinite(elbo) || !isfinite(tpen) || !isfinite(ldh)) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        const double per =
                            (double)desc->m * (double)(desc->m + desc->d);
                        hetero_record(ctx, GP_OP_SGPR_FIT, key,
                                      (double)g_n * per,
                                      (double)(desc->n - g_n) * per, t_commit,
                                      cb, t_c1 - t_c0, t_g1 - t_c0,
                                      sig == 0ull, gpu_early);
                        if (info != NULL) {
                            info->elbo = elbo;
                            info->trace_penalty = tpen;
                            info->logdet_half = ldh;
                            info->spd_fail_row = 0u;
                            info->gpu_ns = gpu_ns;
                        }
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        // Pure GPU single-CB SGPR fit
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_sgpr_fit_impl(ctx, cb, sc, desc, xb, 0u, yb, 0u, zb, 0u,
                                  lsb, 0u, lmb, 0u, lab, 0u, amb, 0u, nil, 0u,
                                  0u, desc->n, nil, 1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_prep_state *pst =
                (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE].contents;
            est = state_err_to_status(pst->err_flags);
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_ns = gpu_ns;
                info->spd_fail_row = pst->spd_fail;
                if (est == BM_OK) {
                    info->elbo = (double)pst->s0_hi + (double)pst->s0_lo;
                    info->trace_penalty =
                        (double)pst->s1_hi + (double)pst->s1_lo;
                    info->logdet_half = (double)pst->s2_hi + (double)pst->s2_lo;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_gp_sgpr_predict_f32(bm_gpu_gp *ctx,
                                     const bm_gp_sgpr_predict_desc *desc,
                                     void *z_buf, void *lm_buf, void *la_buf,
                                     void *alpha_m_buf, void *x_test_buf,
                                     void *ls_buf, void *mean_out_buf,
                                     void *var_out_buf,
                                     const bm_gp_params *params,
                                     bm_gp_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_sgpr_predict_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> zb = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> lmb = (__bridge id<MTLBuffer>)lm_buf;
        id<MTLBuffer> lab = (__bridge id<MTLBuffer>)la_buf;
        id<MTLBuffer> amb = (__bridge id<MTLBuffer>)alpha_m_buf;
        id<MTLBuffer> xte = (__bridge id<MTLBuffer>)x_test_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mean_out_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)var_out_buf;
        const int need_var = (vb != nil);
        const size_t z_b = (size_t)desc->m * desc->d * sizeof(float);
        const size_t mm_b = (size_t)desc->m * desc->m * sizeof(float);
        const size_t am_b = (size_t)desc->m * sizeof(float);
        const size_t xt_b = (size_t)desc->n_test * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t o_b = (size_t)desc->n_test * sizeof(float);
        if (!check_range4(zb, 0u, z_b) ||
            (need_var && !check_range4(lmb, 0u, mm_b)) ||
            (need_var && !check_range4(lab, 0u, mm_b)) ||
            !check_range4(amb, 0u, am_b) || !check_range4(xte, 0u, xt_b) ||
            !check_range4(mb, 0u, o_b) ||
            (lsb != nil && !check_range4(lsb, 0u, ls_b)) ||
            (vb != nil && !check_range4(vb, 0u, o_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{mb, 0u, o_b}, {vb, 0u, need_var ? o_b : 0u}};
        mtl_range ins[6] = {{zb, 0u, z_b},
                            {lmb, 0u, need_var ? mm_b : 0u},
                            {lab, 0u, need_var ? mm_b : 0u},
                            {amb, 0u, am_b},
                            {xte, 0u, xt_b},
                            {lsb, 0u, lsb != nil ? ls_b : 0u}};
        if (check_mtl_overlaps(outs, 2u, ins, 6u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(zb) ||
                             (need_var && is_private_buf(lmb)) ||
                             (need_var && is_private_buf(lab)) ||
                             is_private_buf(amb) || is_private_buf(xte) ||
                             is_private_buf(lsb) || is_private_buf(mb) ||
                             is_private_buf(vb);
        if ((ctx->mode == BM_GP_CPU || ctx->mode == BM_GP_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)desc->n_test * desc->m *
            (need_var ? (desc->d + 2u * desc->m) : desc->d);
        const bm_gp_mode eff =
            resolve_sync_mode(ctx->mode, any_priv, work, 4000000ull,
                              32000000ull);
        const uint32_t threads = (params != NULL) ? params->threads : 0u;

        if (eff == BM_GP_CPU) {
            return bm_cpu_gp_sgpr_predict_f32(
                desc, (const float *)zb.contents,
                need_var ? (const float *)lmb.contents : NULL,
                need_var ? (const float *)lab.contents : NULL,
                (const float *)amb.contents, (const float *)xte.contents,
                lsb != nil ? (const float *)lsb.contents : NULL,
                (float *)mb.contents, need_var ? (float *)vb.contents : NULL,
                params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmGpScratch *sc = ctx->sync_scratch;

        if (eff == BM_GP_HETERO) {
            const uint64_t step = cacheline_step_u64(sizeof(float)); // 32 items
            const uint64_t key =
                mix_key(desc->m, desc->n_test, desc->d,
                        ((uint64_t)desc->kernel.type << 8) |
                            (need_var ? 1ull : 0ull));
            const double frac = hetero_choose_frac(ctx, GP_OP_SGPR_PRED, key,
                                                   (double)work, 0.65);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_gp_sgpr_predict_f32(
                    desc, (const float *)zb.contents,
                    need_var ? (const float *)lmb.contents : NULL,
                    need_var ? (const float *)lab.contents : NULL,
                    (const float *)amb.contents, (const float *)xte.contents,
                    lsb != nil ? (const float *)lsb.contents : NULL,
                    (float *)mb.contents,
                    need_var ? (float *)vb.contents : NULL, params, info);
            }
            const uint32_t g_test =
                choose_hetero_gpu_items(desc->n_test, frac, step, 1u);
            if (g_test > 0u && g_test < desc->n_test) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_sgpr_predict_impl(ctx, cb, sc, desc, zb, 0u, lmb,
                                              0u, lab, 0u, amb, 0u, xte, 0u,
                                              lsb, 0u, mb, 0u, vb, 0u, nil, 0u,
                                              0u, g_test);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, GP_OP_SGPR_PRED, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_commit = host_uptime_ns();
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gp_sgpr_predict_range_f32(
                    desc, (const float *)zb.contents,
                    need_var ? (const float *)lmb.contents : NULL,
                    need_var ? (const float *)lab.contents : NULL,
                    (const float *)amb.contents, (const float *)xte.contents,
                    lsb != nil ? (const float *)lsb.contents : NULL, g_test,
                    desc->n_test, (float *)mb.contents,
                    need_var ? (float *)vb.contents : NULL, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                int gpu_early = 0;
                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();
                bm_status est = BM_OK;
                if (gst == BM_OK) {
                    const gpu_prep_state *pst =
                        (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(pst->err_flags);
                }
                if (gst == BM_OK && est == BM_OK && cst == BM_OK) {
                    double per = (double)work / (double)desc->n_test;
                    hetero_record(ctx, GP_OP_SGPR_PRED, key,
                                  (double)g_test * per,
                                  (double)(desc->n_test - g_test) * per,
                                  t_commit, cb, t_c1 - t_c0, t_g1 - t_c0,
                                  sig == 0ull, gpu_early);
                    if (info != NULL) info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (est != BM_OK) return est;
                return cst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_sgpr_predict_impl(ctx, cb, sc, desc, zb, 0u, lmb, 0u, lab,
                                      0u, amb, 0u, xte, 0u, lsb, 0u, mb, 0u, vb,
                                      0u, nil, 0u, 0u, desc->n_test);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_prep_state *pst =
                (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE].contents;
            est = state_err_to_status(pst->err_flags);
        }
        if (gst == BM_OK && est == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_gp_cg_solve_f32(bm_gpu_gp *ctx, const bm_gp_cg_desc *desc,
                                 void *x_buf, void *ls_buf, void *b_buf,
                                 void *v_out_buf, const bm_gp_params *params,
                                 bm_gp_cg_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_cg_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> lsb = (__bridge id<MTLBuffer>)ls_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_out_buf;
        const size_t x_b = (size_t)desc->n * desc->d * sizeof(float);
        const size_t ls_b = (size_t)desc->d * sizeof(float);
        const size_t nr_b = (size_t)desc->n * desc->r * sizeof(float);
        if (!check_range4(xb, 0u, x_b) || !check_range4(bb, 0u, nr_b) ||
            !check_range4(vb, 0u, nr_b) ||
            (lsb != nil && !check_range4(lsb, 0u, ls_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[1] = {{vb, 0u, nr_b}};
        mtl_range ins[3] = {
            {xb, 0u, x_b}, {lsb, 0u, lsb != nil ? ls_b : 0u}, {bb, 0u, nr_b}};
        if (check_mtl_overlaps(outs, 1u, ins, 3u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(xb) || is_private_buf(lsb) ||
                             is_private_buf(bb) || is_private_buf(vb);
        if ((ctx->mode == BM_GP_CPU || ctx->mode == BM_GP_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)desc->n * desc->n * (desc->d + desc->r);
        const bm_gp_mode eff = resolve_sync_mode(ctx->mode, any_priv, work,
                                                 2000000ull, UINT64_MAX);
        if (eff == BM_GP_CPU) {
            return bm_cpu_gp_cg_solve_f32(
                desc, (const float *)xb.contents,
                lsb != nil ? (const float *)lsb.contents : NULL,
                (const float *)bb.contents, (float *)vb.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmGpScratch *sc = ctx->sync_scratch;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_cg_solve_impl(ctx, cb, sc, desc, xb, 0u, lsb, 0u, bb, 0u,
                                  vb, 0u, nil, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_cg_state *cst =
                (const gpu_cg_state *)sc->_sh[GP_SC_SH_STATE].contents;
            est = state_err_to_status(cst->err_flags);
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->rel_residual = (double)cst->max_rel_res;
                info->iters_done = cst->iters_done;
                info->eff_precond_rank = cst->eff_rank;
                info->converged =
                    (cst->converged == 1u && cst->err_flags == 0u) ? 1 : 0;
                info->gpu_ns = gpu_ns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_gp_acq_f32(bm_gpu_gp *ctx, const bm_gp_acq_desc *desc,
                            void *mean_buf, void *cov_or_var_buf,
                            void *acq_out_buf, void *best_idx_out_buf,
                            const bm_gp_params *params, bm_gp_acq_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gp_acq_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gp_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mean_buf;
        id<MTLBuffer> covb = (__bridge id<MTLBuffer>)cov_or_var_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)acq_out_buf;
        id<MTLBuffer> bib = (__bridge id<MTLBuffer>)best_idx_out_buf;
        const size_t mean_b = (size_t)desc->n_cand * desc->q * sizeof(float);
        const size_t cov_b =
            (size_t)desc->n_cand * desc->q * desc->q * sizeof(float);
        const size_t out_b = (size_t)desc->n_cand * sizeof(float);
        const size_t bi_b = sizeof(uint32_t);
        if (!check_range4(mb, 0u, mean_b) || !check_range4(covb, 0u, cov_b) ||
            !check_range4(ab, 0u, out_b) ||
            (bib != nil && !check_range4(bib, 0u, bi_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{ab, 0u, out_b}, {bib, 0u, bib != nil ? bi_b : 0u}};
        mtl_range ins[2] = {{mb, 0u, mean_b}, {covb, 0u, cov_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(mb) || is_private_buf(covb) ||
                             is_private_buf(ab) || is_private_buf(bib);
        if ((ctx->mode == BM_GP_CPU || ctx->mode == BM_GP_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n_mc =
            (desc->type == BM_GP_ACQ_QEI)
                ? (desc->n_mc == 0u ? GP_DEFAULT_ACQ_MC : desc->n_mc)
                : 1u;
        const uint64_t work =
            (uint64_t)desc->n_cand * (uint64_t)desc->q * (uint64_t)n_mc;
        const bm_gp_mode eff =
            resolve_sync_mode(ctx->mode, any_priv, work, 65536ull, 262144ull);
        const uint32_t threads = (params != NULL) ? params->threads : 0u;

        if (eff == BM_GP_CPU) {
            return bm_cpu_gp_acq_f32(
                desc, (const float *)mb.contents, (const float *)covb.contents,
                (float *)ab.contents,
                bib != nil ? (uint32_t *)bib.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmGpScratch *sc = ctx->sync_scratch;

        if (eff == BM_GP_HETERO) {
            const uint64_t step = cacheline_step_u64(sizeof(float)); // 32 items
            const uint64_t key =
                mix_key(desc->n_cand, desc->q, n_mc,
                        ((uint64_t)desc->type << 8) | desc->flags);
            const double frac = hetero_choose_frac(
                ctx, GP_OP_ACQ, key, (double)work,
                (desc->type == BM_GP_ACQ_QEI) ? 0.72 : 0.60);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_gp_acq_f32(
                    desc, (const float *)mb.contents,
                    (const float *)covb.contents, (float *)ab.contents,
                    bib != nil ? (uint32_t *)bib.contents : NULL, params, info);
            }
            const uint32_t g_c =
                choose_hetero_gpu_items(desc->n_cand, frac, step, 1u);
            if (g_c > 0u && g_c < desc->n_cand) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                // Pass nil for bidx_b during GPU split; host merges final best_idx.
                st = encode_acq_impl(ctx, cb, sc, desc, mb, 0u, covb, 0u, ab,
                                     0u, nil, 0u, nil, 0u, 0u, g_c);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait = want_hetero_cal_wait(ctx, GP_OP_ACQ, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_commit = host_uptime_ns();
                [cb commit];

                float c_bv = -INFINITY;
                uint32_t c_bi = g_c;
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gp_acq_range_f32(
                    desc, (const float *)mb.contents,
                    (const float *)covb.contents, g_c, desc->n_cand,
                    (float *)ab.contents, &c_bv, &c_bi, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                int gpu_early = 0;
                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();
                bm_status est = BM_OK;
                float g_bv = -INFINITY;
                uint32_t g_bi = 0u;
                if (gst == BM_OK) {
                    const gpu_prep_state *pst =
                        (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(pst->err_flags);
                    g_bv = pst->s0_hi;
                    g_bi = pst->spd_fail;
                }
                if (gst == BM_OK && est == BM_OK && cst == BM_OK) {
                    float bv = g_bv;
                    uint32_t bi = g_bi;
                    if (c_bv > bv || (c_bv == bv && c_bi < bi)) {
                        bv = c_bv;
                        bi = c_bi;
                    }
                    if (bib != nil) {
                        *(uint32_t *)bib.contents = bi;
                    }
                    double per = (double)desc->q * (double)n_mc;
                    hetero_record(ctx, GP_OP_ACQ, key, (double)g_c * per,
                                  (double)(desc->n_cand - g_c) * per, t_commit,
                                  cb, t_c1 - t_c0, t_g1 - t_c0, sig == 0ull,
                                  gpu_early);
                    if (info != NULL) {
                        info->best_val = (double)bv;
                        info->best_idx = bi;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (est != BM_OK) return est;
                return cst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_acq_impl(ctx, cb, sc, desc, mb, 0u, covb, 0u, ab, 0u, bib,
                             0u, nil, 0u, 0u, desc->n_cand);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_prep_state *pst =
                (const gpu_prep_state *)sc->_sh[GP_SC_SH_STATE].contents;
            est = state_err_to_status(pst->err_flags);
            if (est == BM_OK && info != NULL) {
                info->best_val = (double)pst->s0_hi;
                info->best_idx = pst->spd_fail;
                info->gpu_ns = gpu_ns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}
