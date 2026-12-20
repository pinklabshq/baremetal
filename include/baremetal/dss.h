// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_DSS_H
#define BAREMETAL_DSS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Direct sparse linear solvers on a 10-core NEON + SME2 CPU, a runtime-compiled
// Metal GPU (MTLMathModeSafe) and both at once, with no Apple compute
// framework underneath:
//
//   1. Fill-reducing ordering and symbolic analysis (bm_dss_analyze_f32):
//      approximate minimum degree, nested dissection, reverse Cuthill-McKee,
//      natural or caller ordering; elimination tree, postorder, column counts,
//      relaxed supernodes, front row lists and the exact pattern of L.
//   2. Supernodal multifrontal Cholesky P A P^T = L L^T.
//   3. Symmetric indefinite P A P^T = L D L^T with 1x1 and 2x2 Bunch-Kaufman
//      pivots chosen inside each pivot panel, and the inertia of A.
//   4. Unsymmetric P_r P A P^T = L U with threshold partial pivoting among the
//      fully summed rows of each panel, on the pattern of A + A^T.
//   5. Supernodal triangular solves with many right-hand sides, in level
//      order on the GPU, with optional compensated (TwoSum) refinement.
//
// Matrices. The pattern is CSR with sorted, unique column indices per row.
// BM_DSS_KIND_SPD and BM_DSS_KIND_SYM read only the lower triangle including
// the diagonal (every column index <= its row); a diagonal entry may be
// absent, which makes it a structural zero. BM_DSS_KIND_UNSYM reads the full
// pattern. A batch of B matrices shares one pattern: values are [B][nnz].
//
// Factor storage. Every factor of a batch takes factor_floats floats (a
// multiple of 32, so each matrix starts on a 128-byte line) and piv_ints
// int32 entries, both read from bm_dss_symbolic_info. A factor is valid only
// for the symbolic analysis that sized it.
//
// Pivots. piv[k], k < n, describes column k of P A P^T: a 1x1 pivot holds
// the row (in the permuted order) swapped into position k, k itself when no
// swap was made; a 2x2 pivot on columns k and k + 1 holds -(r + 1) in both,
// r the row swapped into position k + 1. Entries n .. piv_ints - 1 are
// written as 0.
//
// Right-hand sides and solutions are [B][nrhs][n]: each right-hand side is
// one contiguous column of n floats in the caller's (unpermuted) order. The
// output never overlaps an input.
//
// Statuses. Every call validates before it writes. Non-finite values in A,
// in the shift or in a right-hand side, or a non-finite value produced while
// factoring, gives BM_ERR_NONFINITE; a pivot that is not positive (Cholesky)
// or exactly zero (LDL^T without BM_DSS_FLAG_ALLOW_SINGULAR, LU) gives
// BM_ERR_RANGE. Across a batch, and on every path, BM_ERR_NONFINITE outranks
// BM_ERR_RANGE whether or not info is passed. The factor of a matrix that
// failed is not usable.

#define BM_DSS_MAX_N 16777216u
#define BM_DSS_MAX_NNZ 2147483647u
#define BM_DSS_MAX_BATCH 65536u
#define BM_DSS_MAX_RHS 1024u
#define BM_DSS_MAX_REFINE 8u
#define BM_DSS_MAX_THREADS 16u
#define BM_DSS_PANEL 32u
#define BM_DSS_DEFAULT_RELAX 16u
#define BM_DSS_SUMMARY_FLOATS 4u
#define BM_DSS_DET_FLOATS 2u
#define BM_DSS_INERTIA_INTS 3u

// Where bm_gpu_dss runs a call.
typedef enum bm_dss_mode {
    BM_DSS_AUTO = 0,
    BM_DSS_GPU = 1,
    BM_DSS_CPU = 2,
    BM_DSS_HETERO = 3
} bm_dss_mode;

// What the numeric factorization of a symbolic analysis is.
typedef enum bm_dss_kind {
    BM_DSS_KIND_SPD = 0,   // Cholesky
    BM_DSS_KIND_SYM = 1,   // LDL^T
    BM_DSS_KIND_UNSYM = 2  // LU
} bm_dss_kind;

// Fill-reducing orderings.
typedef enum bm_dss_order {
    BM_DSS_ORDER_AMD = 0,
    BM_DSS_ORDER_ND = 1,
    BM_DSS_ORDER_RCM = 2,
    BM_DSS_ORDER_NATURAL = 3,
    BM_DSS_ORDER_USER = 4
} bm_dss_order;

// Triangle a bm_*_dss_trsv_f32 call solves with. L and L^T are the factor's
// lower triangle (ones on the diagonal for LDL^T and LU), U the upper factor
// of an LU.
typedef enum bm_dss_trsv_op {
    BM_DSS_TRSV_L = 0,
    BM_DSS_TRSV_LT = 1,
    BM_DSS_TRSV_U = 2
} bm_dss_trsv_op;

enum {
    // LDL^T: an exactly zero pivot is kept as D = 0 and counted in n_zero
    // instead of returning BM_ERR_RANGE; solves give 0 for its component.
    BM_DSS_FLAG_ALLOW_SINGULAR = 1u << 0,
    // trsv: treat a Cholesky or U diagonal as one.
    BM_DSS_FLAG_UNIT_DIAG = 1u << 1
};

// Threads (0 = every performance core) and flags for one call.
typedef struct bm_dss_params {
    uint32_t threads;
    uint32_t flags;
} bm_dss_params;

// - n:     1 .. BM_DSS_MAX_N
// - kind:  bm_dss_kind
// - order: bm_dss_order; BM_DSS_ORDER_USER reads user_perm
// - relax: most columns a relaxed supernode may grow to by taking in explicit
//          zeros; 0 picks BM_DSS_DEFAULT_RELAX, 1 keeps fundamental supernodes
// - flags: 0
typedef struct bm_dss_analyze_desc {
    uint32_t n;
    uint32_t kind;
    uint32_t order;
    uint32_t relax;
    uint32_t flags;
} bm_dss_analyze_desc;

typedef struct bm_dss_symbolic bm_dss_symbolic;

typedef struct bm_dss_symbolic_info {
    uint32_t n;
    uint32_t kind;
    uint32_t n_supernodes;
    uint32_t n_levels;       // height of the supernode tree
    uint32_t max_front;      // largest front order
    uint32_t n_pairs;        // structural zero diagonals paired for 2x2 pivots
    uint64_t nnz_a;          // stored entries of the input pattern
    uint64_t nnz_l;          // exact entries of L, diagonal included
    uint64_t nnz_l_stored;   // entries the supernodal L stores
    uint64_t factor_floats;  // per-matrix factor stride, a multiple of 32
    uint64_t piv_ints;       // per-matrix pivot stride (0 for SPD)
    double factor_flops;     // one numeric factorization
    double solve_flops;      // one forward and backward solve, one column
} bm_dss_symbolic_info;

// One numeric factorization of a batch.
// - batch: 1 .. BM_DSS_MAX_BATCH
// - shift: finite value added to every diagonal entry
// - pivot_tau: LU pivot threshold in (0, 1]; 0 picks 1 (partial pivoting).
//   A fully summed diagonal entry is kept while |a_kk| >= tau * max |a_ik|.
// - flags: BM_DSS_FLAG_ALLOW_SINGULAR (LDL^T only)
typedef struct bm_dss_factor_desc {
    uint32_t batch;
    float shift;
    float pivot_tau;
    uint32_t flags;
} bm_dss_factor_desc;

// Full solves A X = B.
// - batch:  1 .. BM_DSS_MAX_BATCH
// - nrhs:   1 .. BM_DSS_MAX_RHS
// - refine: 0 .. BM_DSS_MAX_REFINE iterative refinement steps, each with a
//           compensated residual b - A x; needs the matrix values
// - flags:  0
typedef struct bm_dss_solve_desc {
    uint32_t batch;
    uint32_t nrhs;
    uint32_t refine;
    uint32_t flags;
} bm_dss_solve_desc;

// One triangular solve in the permuted, pivoted space of the factor: no
// permutation is applied to B or X.
// - op:     bm_dss_trsv_op (BM_DSS_TRSV_U needs an LU factor; L and L^T a
//           Cholesky or LDL^T factor, L also an LU factor)
// - refine: 0 .. BM_DSS_MAX_REFINE compensated residual corrections
// - flags:  BM_DSS_FLAG_UNIT_DIAG
typedef struct bm_dss_trsv_desc {
    uint32_t batch;
    uint32_t nrhs;
    uint32_t op;
    uint32_t refine;
    uint32_t flags;
} bm_dss_trsv_desc;

typedef struct bm_dss_info {
    uint32_t gpu_items;  // matrices or right-hand sides the GPU took
    uint32_t cpu_items;
    double output_rms;   // RMS of the factor diagonal (factor) or of X (solve)
    double output_peak;  // largest magnitude of the same
    double aux_value;    // log|det| of matrix 0 (factor), worst relative
                         // residual of the last refinement step (solve)
    double gpu_ns;
    uint32_t n_pos;      // inertia of matrix 0 (LDL^T)
    uint32_t n_neg;
    uint32_t n_zero;
} bm_dss_info;

bm_status bm_dss_params_check(const bm_dss_params *params);
bm_status bm_dss_factor_desc_check(const bm_dss_factor_desc *desc);
bm_status bm_dss_solve_desc_check(const bm_dss_solve_desc *desc);
bm_status bm_dss_trsv_desc_check(const bm_dss_trsv_desc *desc);

// Orders and analyzes a pattern. rowptr has n + 1 entries starting at 0 and
// colidx rowptr[n] entries. user_perm (BM_DSS_ORDER_USER only, else NULL)
// is a permutation: user_perm[k] is the row eliminated k-th. Returns
// BM_ERR_ARG for null or invalid arguments, BM_ERR_FORMAT for a pattern that
// is unsorted, has duplicates, indices past n, or (symmetric kinds) an entry
// above the diagonal, BM_ERR_RANGE for sizes past the limits, BM_ERR_MEMORY.
bm_status bm_dss_analyze_f32(const bm_dss_analyze_desc *desc,
                             const uint32_t *rowptr, const uint32_t *colidx,
                             const uint32_t *user_perm,
                             bm_dss_symbolic **out);
void bm_dss_symbolic_free(bm_dss_symbolic *sym);

bm_status bm_dss_symbolic_get_info(const bm_dss_symbolic *sym,
                                   bm_dss_symbolic_info *info);
// perm[k] = original row eliminated k-th; iperm is its inverse. Either may be
// NULL.
bm_status bm_dss_symbolic_get_perm(const bm_dss_symbolic *sym, uint32_t *perm,
                                   uint32_t *iperm);
// Elimination tree of P A P^T (P (A + A^T) P^T for LU): parent[j] > j, or -1
// at a root. colcount[j] counts L(:, j) with its diagonal. Either may be
// NULL.
bm_status bm_dss_symbolic_get_etree(const bm_dss_symbolic *sym,
                                    int32_t *parent, uint32_t *colcount);
// Supernodes in postorder: supernode s holds columns
// sn_start[s] .. sn_start[s + 1] - 1 (n_supernodes + 1 entries), its parent
// is sn_parent[s] (-1 at a root) and its level in the tree is sn_level[s]
// (0 for leaves). Any pointer may be NULL.
bm_status bm_dss_symbolic_get_supernodes(const bm_dss_symbolic *sym,
                                         uint32_t *sn_start,
                                         int32_t *sn_parent,
                                         uint32_t *sn_level);
// The exact pattern of L as CSR: row i lists the columns j <= i with L(i, j)
// structurally nonzero, ascending; L_rowptr has n + 1 entries and L_colidx
// nnz_l.
bm_status bm_dss_symbolic_get_pattern(const bm_dss_symbolic *sym,
                                      uint32_t *L_rowptr, uint32_t *L_colidx);

// CPU numeric factorizations of a batch into factor ([B][factor_floats]) and
// piv ([B][piv_ints], NULL for Cholesky). det_out, if not NULL, receives
// [B][2] = {log|det A|, sign det A}; inertia_out (LDL^T, may be NULL)
// [B][3] = {n_pos, n_neg, n_zero}.
bm_status bm_cpu_dss_chol_factor_f32(const bm_dss_symbolic *sym,
                                     const bm_dss_factor_desc *desc,
                                     const float *values, float *factor,
                                     float *det_out,
                                     const bm_dss_params *params,
                                     bm_dss_info *info);
bm_status bm_cpu_dss_ldlt_factor_f32(const bm_dss_symbolic *sym,
                                     const bm_dss_factor_desc *desc,
                                     const float *values, float *factor,
                                     int32_t *piv, float *det_out,
                                     uint32_t *inertia_out,
                                     const bm_dss_params *params,
                                     bm_dss_info *info);
bm_status bm_cpu_dss_lu_factor_f32(const bm_dss_symbolic *sym,
                                   const bm_dss_factor_desc *desc,
                                   const float *values, float *factor,
                                   int32_t *piv, float *det_out,
                                   const bm_dss_params *params,
                                   bm_dss_info *info);

// CPU solves A X = B with a factor from the matching kind. values (the
// matrix the factor came from) is read only when desc->refine > 0.
bm_status bm_cpu_dss_chol_solve_f32(const bm_dss_symbolic *sym,
                                    const bm_dss_solve_desc *desc,
                                    const float *factor, const float *values,
                                    const float *b, float *x,
                                    const bm_dss_params *params,
                                    bm_dss_info *info);
bm_status bm_cpu_dss_ldlt_solve_f32(const bm_dss_symbolic *sym,
                                    const bm_dss_solve_desc *desc,
                                    const float *factor, const int32_t *piv,
                                    const float *values, const float *b,
                                    float *x, const bm_dss_params *params,
                                    bm_dss_info *info);
bm_status bm_cpu_dss_lu_solve_f32(const bm_dss_symbolic *sym,
                                  const bm_dss_solve_desc *desc,
                                  const float *factor, const int32_t *piv,
                                  const float *values, const float *b,
                                  float *x, const bm_dss_params *params,
                                  bm_dss_info *info);

// CPU triangular solve with one triangle of a factor (piv is read for
// LDL^T factors, whose 2x2 pivots occupy one sub-diagonal slot of L).
bm_status bm_cpu_dss_trsv_f32(const bm_dss_symbolic *sym,
                              const bm_dss_trsv_desc *desc,
                              const float *factor, const int32_t *piv,
                              const float *b, float *x,
                              const bm_dss_params *params, bm_dss_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine engine. void * takes a bridged id<MTLDevice>,
// id<MTLCommandQueue>, id<MTLCommandBuffer> or id<MTLBuffer>.
//
// Buffers hold the same layouts as the CPU arrays. BM_DSS_CPU and
// BM_DSS_HETERO need MTLStorageModeShared buffers and return BM_ERR_ARG for
// MTLStorageModePrivate ones; BM_DSS_GPU and BM_DSS_AUTO take either.
// BM_DSS_HETERO splits a batch between the GPU and the performance cores on
// 128-byte boundaries, a single factorization by subtrees (the GPU finishes
// the fronts above the CPU's) and a single solve by right-hand sides, and
// keeps the split calibrated from measured rates. For a single matrix,
// bm_dss_info counts one item on each side that took part.
// ---------------------------------------------------------------------------

typedef struct bm_gpu_dss bm_gpu_dss;

bm_status bm_gpu_dss_create(void *device, void *queue, bm_dss_mode mode,
                            bm_gpu_dss **out, char *message,
                            size_t message_size);
void bm_gpu_dss_free(bm_gpu_dss *ctx);

// Fixes the GPU share of BM_DSS_HETERO calls at gpu_frac in (0, 1), or
// returns to calibrated splits when gpu_frac is 0.
bm_status bm_gpu_dss_set_split(bm_gpu_dss *ctx, float gpu_frac);

bm_status bm_gpu_dss_chol_factor_f32(bm_gpu_dss *ctx,
                                     const bm_dss_symbolic *sym,
                                     const bm_dss_factor_desc *desc,
                                     void *values_buf, void *factor_buf,
                                     void *det_out_buf,
                                     const bm_dss_params *params,
                                     bm_dss_info *info);
bm_status bm_gpu_dss_ldlt_factor_f32(bm_gpu_dss *ctx,
                                     const bm_dss_symbolic *sym,
                                     const bm_dss_factor_desc *desc,
                                     void *values_buf, void *factor_buf,
                                     void *piv_buf, void *det_out_buf,
                                     void *inertia_out_buf,
                                     const bm_dss_params *params,
                                     bm_dss_info *info);
bm_status bm_gpu_dss_lu_factor_f32(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                   const bm_dss_factor_desc *desc,
                                   void *values_buf, void *factor_buf,
                                   void *piv_buf, void *det_out_buf,
                                   const bm_dss_params *params,
                                   bm_dss_info *info);
bm_status bm_gpu_dss_chol_solve_f32(bm_gpu_dss *ctx,
                                    const bm_dss_symbolic *sym,
                                    const bm_dss_solve_desc *desc,
                                    void *factor_buf, void *values_buf,
                                    void *b_buf, void *x_buf,
                                    const bm_dss_params *params,
                                    bm_dss_info *info);
bm_status bm_gpu_dss_ldlt_solve_f32(bm_gpu_dss *ctx,
                                    const bm_dss_symbolic *sym,
                                    const bm_dss_solve_desc *desc,
                                    void *factor_buf, void *piv_buf,
                                    void *values_buf, void *b_buf, void *x_buf,
                                    const bm_dss_params *params,
                                    bm_dss_info *info);
bm_status bm_gpu_dss_lu_solve_f32(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                  const bm_dss_solve_desc *desc,
                                  void *factor_buf, void *piv_buf,
                                  void *values_buf, void *b_buf, void *x_buf,
                                  const bm_dss_params *params,
                                  bm_dss_info *info);
bm_status bm_gpu_dss_trsv_f32(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                              const bm_dss_trsv_desc *desc, void *factor_buf,
                              void *piv_buf, void *b_buf, void *x_buf,
                              const bm_dss_params *params, bm_dss_info *info);

// Single-command-buffer encoders: everything is validated and all scratch
// set aside before the first encoder opens on cb; scratch comes back to a
// pool through a per-slot MTLSharedEvent. Offsets are byte offsets, any
// multiple of 4. summary_buf (16 bytes, may be NULL) receives
// BM_DSS_SUMMARY_FLOATS floats {rms, peak, aux, status} with status 0
// (BM_OK), 1 (BM_ERR_NONFINITE) or 2 (BM_ERR_RANGE); rms, peak and aux are
// those of bm_dss_info. A call writes nothing past these bytes of each
// output: factor B * factor_floats * 4, piv B * piv_ints * 4, det B * 8,
// inertia B * 12, x B * nrhs * n * 4, summary 16.
bm_status bm_gpu_dss_chol_factor_f32_encode(
    bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
    const bm_dss_factor_desc *desc, void *values_buf, size_t values_off,
    void *factor_buf, size_t factor_off, void *det_out_buf, size_t det_out_off,
    void *summary_buf, size_t summary_off, const bm_dss_params *params);
bm_status bm_gpu_dss_ldlt_factor_f32_encode(
    bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
    const bm_dss_factor_desc *desc, void *values_buf, size_t values_off,
    void *factor_buf, size_t factor_off, void *piv_buf, size_t piv_off,
    void *det_out_buf, size_t det_out_off, void *inertia_out_buf,
    size_t inertia_out_off, void *summary_buf, size_t summary_off,
    const bm_dss_params *params);
bm_status bm_gpu_dss_lu_factor_f32_encode(
    bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
    const bm_dss_factor_desc *desc, void *values_buf, size_t values_off,
    void *factor_buf, size_t factor_off, void *piv_buf, size_t piv_off,
    void *det_out_buf, size_t det_out_off, void *summary_buf,
    size_t summary_off, const bm_dss_params *params);
bm_status bm_gpu_dss_chol_solve_f32_encode(
    bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
    const bm_dss_solve_desc *desc, void *factor_buf, size_t factor_off,
    void *values_buf, size_t values_off, void *b_buf, size_t b_off,
    void *x_buf, size_t x_off, void *summary_buf, size_t summary_off,
    const bm_dss_params *params);
bm_status bm_gpu_dss_ldlt_solve_f32_encode(
    bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
    const bm_dss_solve_desc *desc, void *factor_buf, size_t factor_off,
    void *piv_buf, size_t piv_off, void *values_buf, size_t values_off,
    void *b_buf, size_t b_off, void *x_buf, size_t x_off, void *summary_buf,
    size_t summary_off, const bm_dss_params *params);
bm_status bm_gpu_dss_lu_solve_f32_encode(
    bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
    const bm_dss_solve_desc *desc, void *factor_buf, size_t factor_off,
    void *piv_buf, size_t piv_off, void *values_buf, size_t values_off,
    void *b_buf, size_t b_off, void *x_buf, size_t x_off, void *summary_buf,
    size_t summary_off, const bm_dss_params *params);
bm_status bm_gpu_dss_trsv_f32_encode(
    bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
    const bm_dss_trsv_desc *desc, void *factor_buf, size_t factor_off,
    void *piv_buf, size_t piv_off, void *b_buf, size_t b_off, void *x_buf,
    size_t x_off, void *summary_buf, size_t summary_off,
    const bm_dss_params *params);

#ifdef __cplusplus
}
#endif

#endif
