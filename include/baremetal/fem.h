// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_FEM_H
#define BAREMETAL_FEM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal 3D Matrix-Free Tetrahedral Finite Element (Tet4) and
// Hyperelastic Solid Mechanics engine across 10-core normal-mode ARM64 NEON
// CPU, 20-core Metal GPU (MTLMathModeSafe), and unified-memory heterogeneous
// execution:
//   1. Rest-pose geometry & lumped-mass preparation: exact 3x3 inverse edge
//      shape matrices Dm_inv[N_t x 9] (Dm = [x1-x0, x2-x0, x3-x0]), signed rest
//      volumes vol[N_t] = det(Dm) / 6, and lumped vertex masses
//      mass[N_v] = sum_{e ni v} rho * vol_e / 4 with degenerate/inverted
//      element detection (vol <= 0 -> BM_ERR_FORMAT).
//   2. Matrix-free Stable Neo-Hookean hyperelastic nodal forces and strain
//      energy (inversion-safe for J <= 0, exact zero energy and stress at rest
//      F = I, and exact analytical Jacobian agreement with linear elasticity at
//      x = x0):
//        F = Ds * Dm_inv,  I_C = ||F||_F^2,  J = det(F),
//        lam_t = lambda + mu,  alpha = 1 + mu / lam_t,
//        Psi(F) = (mu / 2) * (I_C - 3) - mu * (J - 1) + (lam_t / 2) * (J - 1)^2
//               = (mu / 2) * (I_C - 3) + (lam_t / 2) * (J - alpha)^2
//                 - mu^2 / (2 * lam_t),
//        P(F) = dPsi/dF = mu * F + (lam_t * (J - 1) - mu) * cof(F),
//        H = -vol * P * Dm_inv^T,  f1,f2,f3 = cols(H),  f0 = -(f1 + f2 + f3).
//   3. Matrix-free linear elasticity operator y = (alpha_m * M + K) * u and
//      exact 3x3 symmetric vertex block-Jacobi inverse diag_inv[N_v x 9] =
//      (alpha_m * m_i * I_3 + K_ii)^{-1} without global sparse matrix assembly.
//   4. Single-command-buffer Matrix-Free 3x3 Block-Jacobi Preconditioned
//      Conjugate Gradient (PCG) solver for (alpha_m * M + K) * u = rhs with
//      exact Dirichlet fixed-vertex boundary conditions u_i = u_bc_i.
//   5. Single-command-buffer multi-step Symplectic Euler and Velocity-Verlet
//      explicit hyperelastic dynamics with gravity, external nodal forces,
//      exponential velocity damping, and Dirichlet clamping.
//
// Dense layout conventions:
//   - Vertex vectors (x, v, u, f, rhs, y): [N_v, 3] row-major float32
//   - Tetrahedral indices tets:            [N_t, 4] row-major uint32_t
//   - Inverse shape matrices dm_inv:       [N_t, 9] row-major 3x3 float32
//   - Vertex 3x3 block inverses diag_inv:  [N_v, 9] row-major 3x3 float32
//   - Optional per-tet Lame tet_lame:      [N_t, 2] interleaved (mu, lambda)
//   - Optional Dirichlet mask fixed:       [N_v] uint8_t (0 = free, != 0 fixed)

#define BM_FEM_MAX_THREADS 16u
#define BM_FEM_PREP_SUMMARY_U32 4u
#define BM_FEM_ENERGY_FLOATS 1u
#define BM_FEM_PCG_SUMMARY_FLOATS 4u
#define BM_FEM_EXPLICIT_SUMMARY_FLOATS 2u

// Execution placement for bm_gpu_fem.
typedef enum bm_fem_mode {
    BM_FEM_AUTO = 0,
    BM_FEM_GPU = 1,
    BM_FEM_CPU = 2,
    BM_FEM_HETERO = 3
} bm_fem_mode;

// Operation flags.
enum {
    // Accumulate forces or stiffness products into existing output instead of
    // zero-initializing output first.
    BM_FEM_FORCE_ACCUMULATE = 1u << 0,
    // Execute exact max_iters PCG iterations without early convergence exit.
    BM_FEM_PCG_FIXED_ITERS = 1u << 1,
    // Use 2nd-order kick-drift-kick Velocity-Verlet instead of Symplectic Euler
    // in explicit hyperelastic dynamics.
    BM_FEM_EXPLICIT_VERLET = 1u << 2
};

// Per-call threading and flags controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0).
typedef struct bm_fem_params {
    uint32_t threads;
    uint32_t flags;
} bm_fem_params;

// Global isotropic Lame elasticity parameters (mu > 0, lambda > 0).
typedef struct bm_fem_material {
    float mu;
    float lambda;
} bm_fem_material;

// Optional conflict-free element coloring partitioning tetrahedra into
// vertex-disjoint color batches so parallel accumulation requires zero atomics.
//   - color_offsets[n_colors + 1]: color c owns indices
//     [color_offsets[c], color_offsets[c + 1]).
//   - tet_order[n_tets]: permutation mapping colored position k -> original
//     tet index, or NULL when mesh arrays (tets, dm_inv, vol, tet_lame) have
//     already been reordered into contiguous color order via
//     bm_fem_tet_reorder_f32.
typedef struct bm_fem_tet_coloring {
    uint32_t n_verts;
    uint32_t n_tets;
    uint32_t n_colors;
    uint32_t *color_offsets;
    uint32_t *tet_order;
} bm_fem_tet_coloring;

// Optional diagnostics populated when info != NULL. Pass NULL on hot GPU paths
// to keep steady-state MTLSharedEvent spin waits without timestamp readbacks.
typedef struct bm_fem_prep_info {
    uint32_t degenerate_tets;
    uint32_t oob_tets;
    double total_volume;
    double total_mass;
    double gpu_ns;
} bm_fem_prep_info;

typedef struct bm_fem_neohookean_info {
    double elastic_energy;
    double gpu_ns;
} bm_fem_neohookean_info;

typedef struct bm_fem_stiffness_info {
    double gpu_ns;
} bm_fem_stiffness_info;

// Matrix-Free 3x3 Block-Jacobi PCG solver controls. Passing NULL selects
// defaults: mu = 1.0f, lambda = 1.0f, alpha_m = 0.0f, max_iters = 200u,
// rtol = 1e-5, threads = 0u, flags = 0u.
typedef struct bm_fem_pcg_params {
    float mu;
    float lambda;
    float alpha_m;
    uint32_t max_iters;
    double rtol;
    uint32_t threads;
    uint32_t flags;
} bm_fem_pcg_params;

typedef struct bm_fem_pcg_info {
    uint32_t iters;
    int converged;
    double rel_residual;
    double rhs_norm;
    double gpu_ns;
} bm_fem_pcg_info;

// Multi-step explicit hyperelastic dynamics controls. Passing NULL selects
// defaults: mu = 1.0f, lambda = 1.0f, dt = 1e-3f, damping = 0.0f,
// g = (0, 0, 0), n_steps = 1u, threads = 0u, flags = 0u.
typedef struct bm_fem_explicit_params {
    float mu;
    float lambda;
    float dt;
    float damping;
    float gx;
    float gy;
    float gz;
    uint32_t n_steps;
    uint32_t threads;
    uint32_t flags;
} bm_fem_explicit_params;

typedef struct bm_fem_explicit_info {
    double kinetic_energy;
    double elastic_energy;
    double gpu_ns;
} bm_fem_explicit_info;

// Pure parameter validators and conflict-free element coloring builders.
bm_status bm_fem_params_check(const bm_fem_params *params,
                              uint32_t allowed_flags);
bm_status bm_fem_material_check(const bm_fem_material *mat);
bm_status bm_fem_pcg_params_check(const bm_fem_pcg_params *params);
bm_status bm_fem_explicit_params_check(const bm_fem_explicit_params *params);

// Builds a greedy vertex-disjoint element coloring over tets[n_tets * 4].
bm_status bm_fem_tet_coloring_build(uint32_t n_verts, uint32_t n_tets,
                                    const uint32_t *tets,
                                    bm_fem_tet_coloring *out);

// Releases memory owned by coloring. Safe on zero-initialized or NULL pointers.
void bm_fem_tet_coloring_free(bm_fem_tet_coloring *coloring);

// Reorders mesh element arrays into contiguous color order using src_coloring.
// tet_lame_in/tet_lame_out may both be NULL when using global material.
// Optionally populates dst_coloring_out with identical color_offsets and
// tet_order = NULL (signaling contiguous coalesced color order).
bm_status bm_fem_tet_reorder_f32(const bm_fem_tet_coloring *src_coloring,
                                 const uint32_t *tets_in,
                                 const float *dm_inv_in, const float *vol_in,
                                 const float *tet_lame_in, uint32_t *tets_out,
                                 float *dm_inv_out, float *vol_out,
                                 float *tet_lame_out,
                                 bm_fem_tet_coloring *dst_coloring_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// Prepares rest-pose Dm_inv[n_tets * 9], signed rest volumes vol[n_tets], and
// per-vertex lumped mass[n_verts] from rest coordinates x0[n_verts * 3] and
// tetrahedra tets[n_tets * 4] with positive density rho. Returns BM_ERR_RANGE
// on out-of-range vertex indices and BM_ERR_FORMAT when any element is
// degenerate or inverted (vol <= 0).
bm_status bm_cpu_fem_tet_prep_f32(uint32_t n_verts, uint32_t n_tets,
                                  const float *x0, const uint32_t *tets,
                                  float rho, float *dm_inv_out, float *vol_out,
                                  float *mass_out, const bm_fem_params *params,
                                  bm_fem_prep_info *info);

// Evaluates 3D Stable Neo-Hookean internal nodal forces f_out[n_verts * 3] and
// optional total strain energy *energy_out. Pass tet_lame == NULL to use global
// *mat (mu, lambda), or pass tet_lame[n_tets * 2] for per-tet (mu, lambda).
// Pass coloring == NULL for direct parallel accumulation, or a valid coloring
// for conflict-free zero-atomic accumulation.
bm_status bm_cpu_fem_tet_neohookean_f32(
    uint32_t n_verts, uint32_t n_tets, const float *x, const uint32_t *tets,
    const float *dm_inv, const float *vol, const bm_fem_material *mat,
    const float *tet_lame, const bm_fem_tet_coloring *coloring, float *f_out,
    double *energy_out, const bm_fem_params *params,
    bm_fem_neohookean_info *info);

// Evaluates matrix-free linear elasticity product y_out = (alpha_m * M + K) * u
// without global sparse matrix materialization. mass may be NULL when
// alpha_m == 0.0f.
bm_status bm_cpu_fem_tet_stiffness_f32(
    uint32_t n_verts, uint32_t n_tets, const float *u, const uint32_t *tets,
    const float *dm_inv, const float *vol, const float *mass, float alpha_m,
    const bm_fem_material *mat, const float *tet_lame,
    const bm_fem_tet_coloring *coloring, float *y_out,
    const bm_fem_params *params, bm_fem_stiffness_info *info);

// Computes exact 3x3 symmetric vertex block-Jacobi inverse
// diag_inv_out[n_verts * 9] = (alpha_m * mass_i * I_3 + K_ii)^{-1}.
bm_status bm_cpu_fem_tet_diag_f32(
    uint32_t n_verts, uint32_t n_tets, const uint32_t *tets,
    const float *dm_inv, const float *vol, const float *mass, float alpha_m,
    const bm_fem_material *mat, const float *tet_lame,
    const bm_fem_tet_coloring *coloring, float *diag_inv_out,
    const bm_fem_params *params);

// Solves (alpha_m * M + K) * u = rhs with Dirichlet boundary conditions
// u_i = u_bc_i where fixed[i] != 0 using Matrix-Free 3x3 Block-Jacobi PCG.
// fixed, u_bc, tet_lame, diag_inv, coloring, params, and info are optional
// (u_bc == NULL implies homogeneous zero Dirichlet on fixed vertices;
// diag_inv == NULL computes exact 3x3 block-Jacobi inverse internally).
bm_status bm_cpu_fem_tet_pcg_solve_f32(
    uint32_t n_verts, uint32_t n_tets, const uint32_t *tets,
    const float *dm_inv, const float *vol, const float *mass,
    const float *tet_lame, const uint8_t *fixed, const float *u_bc,
    const float *rhs, const float *diag_inv,
    const bm_fem_tet_coloring *coloring, float *u_out,
    const bm_fem_pcg_params *params, bm_fem_pcg_info *info);

// Chains params->n_steps Symplectic Euler or Velocity-Verlet explicit
// hyperelastic dynamics substeps, updating x_io[n_verts * 3] and
// v_io[n_verts * 3] in place. tet_lame, fixed, f_ext, coloring, f_out, and info
// are optional.
bm_status bm_cpu_fem_tet_explicit_steps_f32(
    uint32_t n_verts, uint32_t n_tets, const uint32_t *tets,
    const float *dm_inv, const float *vol, const float *mass,
    const float *tet_lame, const uint8_t *fixed, const float *f_ext,
    const bm_fem_tet_coloring *coloring, float *x_io, float *v_io, float *f_out,
    const bm_fem_explicit_params *params, bm_fem_explicit_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) FEM Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_fem bm_gpu_fem;

// Creates a thread-safe Metal GPU / whole-machine tetrahedral FEM context.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles all Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_fem_create(void *device, void *queue, bm_fem_mode mode,
                            bm_gpu_fem **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_fem_free(bm_gpu_fem *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_FEM_HETERO
// splits, or restores automatic shape-key-aware adaptive calibration when
// gpu_frac == 0.0f.
bm_status bm_gpu_fem_set_split(bm_gpu_fem *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// float/uint32 offsets and 1-byte-aligned uint8 offsets. Validate all bounds,
// overlaps, and pipeline threadgroup limits and pre-allocate all scratch BEFORE
// opening any compute encoder on cb. Recycle temporary scratch via a per-slot
// MTLSharedEvent pool with zero completion handlers.
//
// Documented output byte lengths (for canary / range verification):
//   - tet_prep_f32_encode:           dm_inv_out (9*N_t*4), vol_out (N_t*4),
//                                    mass_out (N_v*4), optional summary (16 B)
//   - tet_neohookean_f32_encode:     f_out (3*N_v*4), optional energy (4 B)
//   - tet_stiffness_f32_encode:      y_out (3*N_v*4)
//   - tet_diag_f32_encode:           diag_inv_out (9*N_v*4)
//   - tet_pcg_solve_f32_encode:      u_out (3*N_v*4), optional summary (16 B)
//   - tet_explicit_steps_f32_encode: x_io (3*N_v*4), v_io (3*N_v*4),
//                                    optional f_out (3*N_v*4),
//                                    optional summary (8 B)

bm_status bm_gpu_fem_tet_prep_f32_encode(
    bm_gpu_fem *ctx, void *cb, uint32_t n_verts, uint32_t n_tets, void *x0_buf,
    size_t x0_off, void *tets_buf, size_t tets_off, float rho,
    void *dm_inv_buf, size_t dm_inv_off, void *vol_buf, size_t vol_off,
    void *mass_buf, size_t mass_off, void *summary_buf, size_t summary_off,
    const bm_fem_params *params);

bm_status bm_gpu_fem_tet_neohookean_f32_encode(
    bm_gpu_fem *ctx, void *cb, uint32_t n_verts, uint32_t n_tets, void *x_buf,
    size_t x_off, void *tets_buf, size_t tets_off, void *dm_inv_buf,
    size_t dm_inv_off, void *vol_buf, size_t vol_off,
    const bm_fem_material *mat, void *tet_lame_buf, size_t tet_lame_off,
    const bm_fem_tet_coloring *coloring, void *f_out_buf, size_t f_out_off,
    void *energy_buf, size_t energy_off, const bm_fem_params *params);

bm_status bm_gpu_fem_tet_stiffness_f32_encode(
    bm_gpu_fem *ctx, void *cb, uint32_t n_verts, uint32_t n_tets, void *u_buf,
    size_t u_off, void *tets_buf, size_t tets_off, void *dm_inv_buf,
    size_t dm_inv_off, void *vol_buf, size_t vol_off, void *mass_buf,
    size_t mass_off, float alpha_m, const bm_fem_material *mat,
    void *tet_lame_buf, size_t tet_lame_off,
    const bm_fem_tet_coloring *coloring, void *y_out_buf, size_t y_out_off,
    const bm_fem_params *params);

bm_status bm_gpu_fem_tet_diag_f32_encode(
    bm_gpu_fem *ctx, void *cb, uint32_t n_verts, uint32_t n_tets,
    void *tets_buf, size_t tets_off, void *dm_inv_buf, size_t dm_inv_off,
    void *vol_buf, size_t vol_off, void *mass_buf, size_t mass_off,
    float alpha_m, const bm_fem_material *mat, void *tet_lame_buf,
    size_t tet_lame_off, const bm_fem_tet_coloring *coloring,
    void *diag_inv_buf, size_t diag_inv_off, const bm_fem_params *params);

bm_status bm_gpu_fem_tet_pcg_solve_f32_encode(
    bm_gpu_fem *ctx, void *cb, uint32_t n_verts, uint32_t n_tets,
    void *tets_buf, size_t tets_off, void *dm_inv_buf, size_t dm_inv_off,
    void *vol_buf, size_t vol_off, void *mass_buf, size_t mass_off,
    void *tet_lame_buf, size_t tet_lame_off, void *fixed_buf, size_t fixed_off,
    void *u_bc_buf, size_t u_bc_off, void *rhs_buf, size_t rhs_off,
    void *diag_inv_buf, size_t diag_inv_off,
    const bm_fem_tet_coloring *coloring, void *u_out_buf, size_t u_out_off,
    void *summary_buf, size_t summary_off, const bm_fem_pcg_params *params);

bm_status bm_gpu_fem_tet_explicit_steps_f32_encode(
    bm_gpu_fem *ctx, void *cb, uint32_t n_verts, uint32_t n_tets,
    void *tets_buf, size_t tets_off, void *dm_inv_buf, size_t dm_inv_off,
    void *vol_buf, size_t vol_off, void *mass_buf, size_t mass_off,
    void *tet_lame_buf, size_t tet_lame_off, void *fixed_buf, size_t fixed_off,
    void *f_ext_buf, size_t f_ext_off, const bm_fem_tet_coloring *coloring,
    void *x_io_buf, size_t x_io_off, void *v_io_buf, size_t v_io_off,
    void *f_out_buf, size_t f_out_off, void *summary_buf, size_t summary_off,
    const bm_fem_explicit_params *params);

// Synchronous operations honoring ctx's configured bm_fem_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_FEM_CPU and BM_FEM_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_FEM_GPU and BM_FEM_AUTO (including
// N_t == 1). Thread-safe for concurrent callers sharing ctx.

bm_status bm_gpu_fem_tet_prep_f32(bm_gpu_fem *ctx, uint32_t n_verts,
                                  uint32_t n_tets, void *x0_buf, void *tets_buf,
                                  float rho, void *dm_inv_buf, void *vol_buf,
                                  void *mass_buf, const bm_fem_params *params,
                                  bm_fem_prep_info *info);

bm_status bm_gpu_fem_tet_neohookean_f32(
    bm_gpu_fem *ctx, uint32_t n_verts, uint32_t n_tets, void *x_buf,
    void *tets_buf, void *dm_inv_buf, void *vol_buf, const bm_fem_material *mat,
    void *tet_lame_buf, const bm_fem_tet_coloring *coloring, void *f_out_buf,
    double *energy_out, const bm_fem_params *params,
    bm_fem_neohookean_info *info);

bm_status bm_gpu_fem_tet_stiffness_f32(
    bm_gpu_fem *ctx, uint32_t n_verts, uint32_t n_tets, void *u_buf,
    void *tets_buf, void *dm_inv_buf, void *vol_buf, void *mass_buf,
    float alpha_m, const bm_fem_material *mat, void *tet_lame_buf,
    const bm_fem_tet_coloring *coloring, void *y_out_buf,
    const bm_fem_params *params, bm_fem_stiffness_info *info);

bm_status bm_gpu_fem_tet_diag_f32(
    bm_gpu_fem *ctx, uint32_t n_verts, uint32_t n_tets, void *tets_buf,
    void *dm_inv_buf, void *vol_buf, void *mass_buf, float alpha_m,
    const bm_fem_material *mat, void *tet_lame_buf,
    const bm_fem_tet_coloring *coloring, void *diag_inv_buf,
    const bm_fem_params *params);

bm_status bm_gpu_fem_tet_pcg_solve_f32(
    bm_gpu_fem *ctx, uint32_t n_verts, uint32_t n_tets, void *tets_buf,
    void *dm_inv_buf, void *vol_buf, void *mass_buf, void *tet_lame_buf,
    void *fixed_buf, void *u_bc_buf, void *rhs_buf, void *diag_inv_buf,
    const bm_fem_tet_coloring *coloring, void *u_out_buf,
    const bm_fem_pcg_params *params, bm_fem_pcg_info *info);

bm_status bm_gpu_fem_tet_explicit_steps_f32(
    bm_gpu_fem *ctx, uint32_t n_verts, uint32_t n_tets, void *tets_buf,
    void *dm_inv_buf, void *vol_buf, void *mass_buf, void *tet_lame_buf,
    void *fixed_buf, void *f_ext_buf, const bm_fem_tet_coloring *coloring,
    void *x_io_buf, void *v_io_buf, void *f_out_buf,
    const bm_fem_explicit_params *params, bm_fem_explicit_info *info);

#ifdef __cplusplus
}
#endif

#endif
