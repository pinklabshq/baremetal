// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SOLVER_H
#define BAREMETAL_SOLVER_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Iterative sparse linear solver engine for square CSR systems A * x = b:
//   - Preconditioned Conjugate Gradient (PCG) for symmetric positive-definite
//     (SPD) systems.
//   - Preconditioned BiCGSTAB for general non-symmetric systems.
//   - Right-preconditioned restarted GMRES(m) with reorthogonalization for
//     general non-symmetric systems.
//
// Execution backends:
//   - 10-core ARM64 NEON CPU with a single-epoch lock-free spin-barrier thread
//     pool and fused Krylov vector passes (FP32 and FP64).
//   - Metal GPU (MTLMathModeSafe) with single-command-buffer batched multi-
//     iteration execution and compensated dot-product reductions (FP32).
//   - Whole-machine heterogeneous execution combining exact FP64 CPU outer
//     residual refinement with batched FP32 Metal GPU inner solves (with
//     automatic CPU FP64 fallback on ill-conditioned stalls).

#define BM_SOLVER_MAX_RESTART 256u
#define BM_SOLVER_MAX_BATCH_K 64u

// Element precision of the sparse matrix values, right-hand side b, and
// solution vector x.
typedef enum bm_solver_dtype {
    BM_SOLVER_F32 = 0,
    BM_SOLVER_F64 = 1
} bm_solver_dtype;

// Execution placement for bm_gpu_solver.
typedef enum bm_solver_mode {
    BM_SOLVER_AUTO = 0,
    BM_SOLVER_GPU = 1,
    BM_SOLVER_CPU = 2,
    BM_SOLVER_HETERO = 3
} bm_solver_mode;

// Preconditioner choice applied during Krylov iterations.
//   - NONE:         identity preconditioner.
//   - JACOBI:       diagonal inverse M_inv[i] = 1 / A[i, i], with near-zero
//                   or missing diagonal entries guarded to 1.0.
//   - BLOCK_JACOBI: 2x2 or 4x4 diagonal block inverse when aligned, falling
//                   back to safeguarded scalar Jacobi on singular or trailing
//                   unaligned blocks.
typedef enum bm_solver_precond {
    BM_SOLVER_PRECOND_NONE = 0,
    BM_SOLVER_PRECOND_JACOBI = 1,
    BM_SOLVER_PRECOND_BLOCK_JACOBI = 2
} bm_solver_precond;

// CSR matrix triangle storage mode.
//   - FULL:            all non-zeros stored explicitly (general or SPD).
//   - SYMMETRIC_LOWER: only entries with col_idx <= row are stored.
//   - SYMMETRIC_UPPER: only entries with col_idx >= row are stored.
typedef enum bm_solver_storage {
    BM_SOLVER_STORAGE_FULL = 0,
    BM_SOLVER_STORAGE_SYMMETRIC_LOWER = 1,
    BM_SOLVER_STORAGE_SYMMETRIC_UPPER = 2
} bm_solver_storage;

// Matrix and preconditioner descriptor for an n x n CSR system.
// row_ptr has n + 1 entries; col_idx and values each have nnz entries.
// nnz == 0 is valid (represents the zero matrix).
typedef struct bm_solver_desc {
    bm_solver_dtype dtype;
    bm_solver_storage storage;
    bm_solver_precond precond;
    uint32_t n;
    uint32_t nnz;
    // Block size for BM_SOLVER_PRECOND_BLOCK_JACOBI: 0 (auto: 4 if aligned,
    // else 2 if aligned, else 1), 2, or 4. Must be 0 or 1 for NONE/JACOBI.
    uint32_t block_size;
} bm_solver_desc;

// Per-solve convergence and execution controls. Passing NULL selects defaults.
typedef struct bm_solver_params {
    // Relative true-residual target ||b - A*x||_2 / ||b||_2 <= rtol.
    // 0.0 selects 1e-5 for BM_SOLVER_F32 and 1e-10 for BM_SOLVER_F64.
    double rtol;
    // Optional absolute residual tolerance (>= 0.0). Stopping threshold is
    // ||b - A*x||_2 <= rtol * ||b||_2 + atol.
    double atol;
    // Maximum Krylov iterations (0 selects clamp(n, 200, 2000)).
    uint32_t max_iters;
    // GMRES restart dimension m (0 selects 30; max BM_SOLVER_MAX_RESTART).
    uint32_t restart_m;
    // GPU single-command-buffer batch depth K (0 selects auto; max
    // BM_SOLVER_MAX_BATCH_K).
    uint32_t batch_k;
    // Reserved flags (must be 0).
    uint32_t flags;
} bm_solver_params;

// Exact post-solve diagnostics returned by synchronous solver calls.
typedef struct bm_solver_info {
    uint32_t iters;
    double rel_residual;
    int converged;
    double gpu_ns;
} bm_solver_info;

// Validates desc enums, dimensions, block_size, and byte-length overflows.
// Returns BM_OK, BM_ERR_ARG, or BM_ERR_RANGE.
bm_status bm_solver_desc_check(const bm_solver_desc *desc);

// Validates desc and the CSR index structure: row_ptr[0] == 0, monotonic
// non-decreasing row_ptr, row_ptr[n] == nnz, col_idx[p] < n, and triangle
// bounds for SYMMETRIC_LOWER / SYMMETRIC_UPPER. col_idx may be NULL only when
// desc->nnz == 0.
bm_status bm_solver_structure_check(const bm_solver_desc *desc,
                                    const uint32_t *row_ptr,
                                    const uint32_t *col_idx);

// Validates per-solve parameters. Returns BM_OK or BM_ERR_ARG.
bm_status bm_solver_params_check(const bm_solver_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARM64 NEON, Single-Epoch Lock-Free Pool)
// ---------------------------------------------------------------------------

typedef struct bm_cpu_solver bm_cpu_solver;

// Builds a reusable CPU solver plan for (desc, row_ptr, col_idx, values).
// Validates structure and finiteness, expands symmetric storage if requested,
// precomputes the preconditioner, and computes NNZ-balanced thread partitions.
// Caller arrays need not outlive creation. threads == 0 selects all
// performance cores; threads past BM_SME_MAX_THREADS returns BM_ERR_RANGE.
// Leaves *out untouched on failure.
bm_status bm_cpu_solver_create(const bm_solver_desc *desc,
                               const uint32_t *row_ptr,
                               const uint32_t *col_idx, const void *values,
                               uint32_t threads, bm_cpu_solver **out);

// Releases a CPU solver plan. NULL is a no-op.
void bm_cpu_solver_free(bm_cpu_solver *plan);

// Solves SPD A * x = b using fused Preconditioned Conjugate Gradient on CPU.
// On entry, x holds the initial guess (zeros if none); on return, x holds the
// computed iterate. b and x must not overlap. Thread-safe across concurrent
// callers sharing plan.
bm_status bm_cpu_solver_pcg(bm_cpu_solver *plan, const void *b, void *x,
                            const bm_solver_params *params,
                            bm_solver_info *info);

// Solves general non-symmetric A * x = b using fused Preconditioned BiCGSTAB
// on CPU. b and x must not overlap. Thread-safe across concurrent callers.
bm_status bm_cpu_solver_bicgstab(bm_cpu_solver *plan, const void *b, void *x,
                                 const bm_solver_params *params,
                                 bm_solver_info *info);

// Solves general non-symmetric A * x = b using right-preconditioned restarted
// GMRES(m) with reorthogonalization on CPU. b and x must not overlap.
// Thread-safe across concurrent callers.
bm_status bm_cpu_solver_gmres(bm_cpu_solver *plan, const void *b, void *x,
                              const bm_solver_params *params,
                              bm_solver_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Solver Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_solver bm_gpu_solver;

// Creates a thread-safe Metal GPU / whole-machine solver plan. Either or both
// of device and queue may be NULL; passing both requires queue.device ==
// device. Compiles Metal shaders at runtime under MTLMathModeSafe, uploads the
// immutable FP32 CSR matrix and preconditioner into private GPU memory, and
// builds the paired CPU plan when needed by mode. Returns BM_ERR_UNSUPPORTED
// for BM_SOLVER_F64 with BM_SOLVER_GPU.
bm_status bm_gpu_solver_create(void *device, void *queue, bm_solver_mode mode,
                               const bm_solver_desc *desc,
                               const uint32_t *row_ptr,
                               const uint32_t *col_idx, const void *values,
                               bm_gpu_solver **out, char *message,
                               size_t message_size);

// Releases all resources owned by plan. NULL is a no-op.
void bm_gpu_solver_free(bm_gpu_solver *plan);

// Overrides the GPU single-command-buffer batch depth K (1..64), or restores
// automatic selection when batch_k == 0.
bm_status bm_gpu_solver_set_batch_k(bm_gpu_solver *plan, uint32_t batch_k);

// Composable zero-wait single-command-buffer Metal encoders (FP32 only;
// returns BM_ERR_UNSUPPORTED for BM_SOLVER_F64). Accept MTLStorageModePrivate
// and MTLStorageModeShared buffers with 4-byte-aligned byte offsets. Reject
// undersized, unaligned, wrong-device, or overlapping ranges with BM_ERR_ARG.
bm_status bm_gpu_solver_pcg_encode(bm_gpu_solver *plan, void *cb, void *b_buf,
                                   size_t b_off, void *x_buf, size_t x_off,
                                   const bm_solver_params *params);

bm_status bm_gpu_solver_bicgstab_encode(bm_gpu_solver *plan, void *cb,
                                        void *b_buf, size_t b_off, void *x_buf,
                                        size_t x_off,
                                        const bm_solver_params *params);

bm_status bm_gpu_solver_gmres_encode(bm_gpu_solver *plan, void *cb,
                                     void *b_buf, size_t b_off, void *x_buf,
                                     size_t x_off,
                                     const bm_solver_params *params);

// Synchronous solves honoring plan's configured bm_solver_mode (AUTO, GPU,
// CPU, or HETERO). Strictly rejects MTLStorageModePrivate on every active
// buffer slot under BM_SOLVER_CPU and BM_SOLVER_HETERO (BM_ERR_ARG);
// BM_SOLVER_AUTO falls back to GPU for private FP32 buffers and rejects
// private FP64 buffers with BM_ERR_ARG. Populates *info when non-NULL with
// exact true relative residual, iteration count, convergence flag, and pure
// GPU duration in nanoseconds. Thread-safe across concurrent callers.
bm_status bm_gpu_solver_pcg(bm_gpu_solver *plan, void *b_buf, void *x_buf,
                            const bm_solver_params *params,
                            bm_solver_info *info);

bm_status bm_gpu_solver_bicgstab(bm_gpu_solver *plan, void *b_buf, void *x_buf,
                                 const bm_solver_params *params,
                                 bm_solver_info *info);

bm_status bm_gpu_solver_gmres(bm_gpu_solver *plan, void *b_buf, void *x_buf,
                              const bm_solver_params *params,
                              bm_solver_info *info);

#ifdef __cplusplus
}
#endif

#endif
