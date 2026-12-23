// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_MECH_H
#define BAREMETAL_MECH_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Structural Mechanics, 3D Timoshenko
// Space-Frames, Mindlin-Reissner Plates, Nonlinear Seismic Dynamics, Geometric
// Buckling Eigenanalysis, SIMP Topology Optimization & Seismic Response
// Spectrum Engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_mech.c), 20-core runtime-compiled Metal GPU kernels
// (src/gpu_mech.m, MTLMathModeSafe), and zero-copy unified-memory concurrent
// GPU + CPU execution (BM_MECH_HETERO), with zero Apple compute framework
// dependencies:
//
//   1. Batched 3D Timoshenko Beam-Column Space-Frame & Truss Solver
//      (bm_{cpu,gpu}_mech_frame3d_f32):
//      Assembles and solves batched 3D 12-DOF shear-deformable Timoshenko
//      space frames (Phi_y = 12 E Iz / (ky G A L^2), Phi_z = 12 E Iy /
//      (kz G A L^2), exact 3D direction-cosine T^T K_loc T, Dirichlet
//      supports, nodal reactions, local end forces [N, Vy, Vz, Tx, My, Mz],
//      and combined von Mises fiber stress).
//
//   2. Single-CB Mindlin-Reissner Shear-Deformable Plate Bending Solver
//      (bm_{cpu,gpu}_mech_plate_f32):
//      Solves 2D thick/thin Mindlin-Reissner plate bending (w, theta_x,
//      theta_y) with shear-locking-free MITC4 discretization under transverse
//      pressure q(x, y) and per-edge simply-supported / clamped / free
//      boundary conditions via matrix-free 3x3 block-Jacobi or geometric-
//      multigrid preconditioned CG, recovering moments (Mxx, Myy, Mxy) and
//      transverse shears (Qx, Qy).
//
//   3. Batched Nonlinear Seismic Dynamics (HHT-alpha / Newmark-beta +
//      Bouc-Wen Hysteresis, bm_{cpu,gpu}_mech_seismic_f32):
//      Integrates batched multi-story shear buildings under ground-motion
//      accelerograms with Rayleigh damping, unconditionally stable HHT-alpha /
//      Newmark-beta implicit time stepping, and smooth rate-independent
//      Bouc-Wen hysteretic yielding via consistent-tangent Newton-Raphson and
//      tridiagonal Thomas solves, outputting peak drift, base shear, ductility
//      demand, cumulative hysteretic energy, and exact energy balance.
//
//   4. Batched Structural Linear & Geometric Buckling Eigenanalysis
//      (bm_{cpu,gpu}_mech_buckling_f32):
//      Solves generalized symmetric eigenproblems Ke phi = lambda Kg phi
//      (geometric buckling with SPD Ke, or free-vibration modal K phi = w^2 M
//      phi with SPD M) via Cholesky reduction, Householder tridiagonalization,
//      and implicit Wilkinson-shift symmetric tridiagonal QR.
//
//   5. Single-CB 2D/3D SIMP Minimum-Compliance Topology Optimization Engine
//      (bm_{cpu,gpu}_mech_topopt_f32):
//      Executes Solid Isotropic Material with Penalization (E(rho) = Emin +
//      rho^p (E0 - Emin)) minimum-compliance optimization on 2D Q4 plane-stress
//      and 3D H8 elasticity meshes inside a single Metal command buffer:
//      matrix-free Jacobi-PCG state solve, exact adjoint compliance
//      sensitivity, cone sensitivity filter, and volume-preserving Optimality
//      Criteria (OC) bisection design update.
//
//   6. Batched Seismic Response-Spectrum & CQC/SRSS Modal Dynamics
//      (bm_{cpu,gpu}_mech_resp_spec_f32):
//      Evaluates batched elastic response spectra (Sa, Sv, Sd) via exact
//      cancellation-free Nigam-Jennings piecewise-linear Duhamel recurrence
//      and combines multi-mode structural peak responses via exact Der
//      Kiureghian CQC cross-correlation coefficients and SRSS.
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE, across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.

#define BM_MECH_MAX_THREADS 16u
#define BM_MECH_SUMMARY_WORDS 8u

// Pillar 1 limits (3D Timoshenko Beam-Column Space-Frame Solver)
#define BM_MECH_FRAME3D_MAX_BATCH 16384u
#define BM_MECH_FRAME3D_MIN_NODES 2u
#define BM_MECH_FRAME3D_MAX_NODES 64u
#define BM_MECH_FRAME3D_MAX_ELEMS 256u
#define BM_MECH_FRAME3D_PROP_STRIDE 12u
#define BM_MECH_FRAME3D_FLAG_SHARED_TOPO 1u

// Pillar 2 limits (Mindlin-Reissner MITC4 Plate Bending Solver)
#define BM_MECH_PLATE_MIN_N 5u
#define BM_MECH_PLATE_MAX_N 2048u
#define BM_MECH_PLATE_MAX_ITERS 4096u
#define BM_MECH_PLATE_FLAG_MG 1u
#define BM_MECH_PLATE_FLAG_FIXED_ITERS 2u

// Pillar 3 limits (Nonlinear Seismic HHT-alpha + Bouc-Wen Hysteresis)
#define BM_MECH_SEISMIC_MAX_BATCH 65536u
#define BM_MECH_SEISMIC_MAX_STORIES 32u
#define BM_MECH_SEISMIC_MAX_STEPS 16384u
#define BM_MECH_SEISMIC_MAX_NEWTON 32u
#define BM_MECH_SEISMIC_PROP_STRIDE 8u
#define BM_MECH_SEISMIC_SUMMARY_STRIDE 4u
#define BM_MECH_SEISMIC_ENERGY_STRIDE 5u
#define BM_MECH_SEISMIC_FLAG_SHARED_AG 1u
#define BM_MECH_SEISMIC_FLAG_FIXED_NEWTON 2u

// Pillar 4 limits (Linear & Geometric Buckling Eigenanalysis)
#define BM_MECH_BUCKLING_MAX_BATCH 16384u
#define BM_MECH_BUCKLING_MIN_DOFS 2u
#define BM_MECH_BUCKLING_MAX_DOFS 64u

// Pillar 5 limits (2D/3D SIMP Topology Optimization)
#define BM_MECH_TOPOPT_MIN_N 2u
#define BM_MECH_TOPOPT_MAX_N 1024u
#define BM_MECH_TOPOPT_MAX_NZ 64u
#define BM_MECH_TOPOPT_MAX_ITERS 256u
#define BM_MECH_TOPOPT_MAX_CG 4096u
#define BM_MECH_TOPOPT_FLAG_FIXED_CG 1u
#define BM_MECH_TOPOPT_FLAG_NO_UPDATE 2u

// Pillar 6 limits (Seismic Response-Spectrum & CQC/SRSS Modal Dynamics)
#define BM_MECH_RESP_SPEC_MAX_BATCH 16384u
#define BM_MECH_RESP_SPEC_MIN_STEPS 2u
#define BM_MECH_RESP_SPEC_MAX_STEPS 16384u
#define BM_MECH_RESP_SPEC_MAX_PERIODS 4096u
#define BM_MECH_RESP_SPEC_MAX_MODES 64u
#define BM_MECH_RESP_SPEC_FLAG_SHARED_MODES 1u

// Execution placement for bm_gpu_mech.
typedef enum bm_mech_mode {
    BM_MECH_AUTO = 0,
    BM_MECH_GPU = 1,
    BM_MECH_CPU = 2,
    BM_MECH_HETERO = 3
} bm_mech_mode;

// Per-edge boundary condition for Pillar 2 Mindlin-Reissner plates.
typedef enum bm_mech_plate_bc {
    BM_MECH_PLATE_BC_SIMPLY_SUPPORTED = 0,
    BM_MECH_PLATE_BC_CLAMPED = 1,
    BM_MECH_PLATE_BC_FREE = 2
} bm_mech_plate_bc;

// Eigenproblem mode for Pillar 4 structural buckling / modal analysis.
typedef enum bm_mech_buckling_mode {
    BM_MECH_BUCKLING_GEOMETRIC = 0,
    BM_MECH_BUCKLING_MODAL = 1
} bm_mech_buckling_mode;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_mech_buf {
    void *buf;
    size_t off;
} bm_mech_buf;

// 1. Batched 3D Timoshenko Beam-Column Space-Frame & Truss Solver.
// elem_props_in layout per element (stride 12):
//   [E, G, A, Iy, Iz, J, ky, kz, cy, cz, roll_rad, r_tors]
//   (ky == 0 or kz == 0 selects exact Euler-Bernoulli limit Phi == 0.)
// bc_mask_in: uint32_t per DOF (0 = free, 1 = fixed Dirichlet support).
// loads_in, disp_out, reactions_out: [B * 6 * n_nodes], 6 DOFs per node
//   [ux, uy, uz, tx, ty, tz] / [Fx, Fy, Fz, Mx, My, Mz].
// elem_forces_out: [B * n_elems * 12], local end forces
//   [N0, Vy0, Vz0, Tx0, My0, Mz0, N1, Vy1, Vz1, Tx1, My1, Mz1].
// elem_stress_out: [B * n_elems], max combined von Mises fiber stress.
typedef struct bm_mech_frame3d_params {
    uint32_t batch;   // B in [1, 16384]
    uint32_t n_nodes; // N in [2, 64] (D = 6 * N <= 384)
    uint32_t n_elems; // M in [1, 256]
    uint32_t threads; // 0 = auto, <= BM_MECH_MAX_THREADS
    uint32_t flags;   // bitmask of BM_MECH_FRAME3D_FLAG_*
} bm_mech_frame3d_params;

// 2. Mindlin-Reissner Shear-Deformable Plate Bending Solver (MITC4).
// Planar SoA layouts over ny * nx nodes:
//   pressure_in: [ny * nx] transverse load q(x, y)
//   disp_out:    [3 * ny * nx] planes: w, theta_x, theta_y
//   moments_out: [3 * ny * nx] planes: Mxx, Myy, Mxy
//   shears_out:  [2 * ny * nx] planes: Qx, Qy
// bc_edges[4]: [left (x=0), right (x=lx), bottom (y=0), top (y=ly)].
typedef struct bm_mech_plate_params {
    uint32_t nx;          // nodes in x, [5, 2048]
    uint32_t ny;          // nodes in y, [5, 2048]
    float lx;             // plate length in x, > 0
    float ly;             // plate length in y, > 0
    float thickness;      // plate thickness h, > 0
    float young_e;        // Young's modulus E, > 0
    float poisson_nu;     // Poisson's ratio nu, in [0, 0.499]
    float shear_kappa;    // 0 -> 5/6, > 0
    uint32_t bc_edges[4]; // bm_mech_plate_bc per edge [L, R, B, T]
    uint32_t max_iters;   // [1, 4096]
    float tol;            // 0 -> 1e-6f, >= 0
    uint32_t threads;     // 0 = auto, <= BM_MECH_MAX_THREADS
    uint32_t flags;       // bitmask of BM_MECH_PLATE_FLAG_*
} bm_mech_plate_params;

// 3. Batched Nonlinear Seismic Dynamics (HHT-alpha + Bouc-Wen Hysteresis).
// story_props_in layout per story (stride 8):
//   [m, k, alpha_bw, A_bw, beta_bw, gamma_bw, n_bw, uy]
// init_state_in (optional): [B * n_stories * 2] = (u0, v0) per story.
// summary_out: [B * 4] = (peak_drift, peak_base_shear, peak_ductility,
//                         total_hyst_energy).
// energy_out (optional): [B * 5] = (E_in, E_k, E_e, E_d, E_h).
typedef struct bm_mech_seismic_params {
    uint32_t batch;      // B in [1, 65536]
    uint32_t n_stories;  // Ns in [1, 32]
    uint32_t n_steps;    // Nt in [1, 16384]
    float dt;            // time step > 0
    float rayleigh_m;    // mass-proportional Rayleigh damping >= 0
    float rayleigh_k;    // stiffness-proportional Rayleigh damping >= 0
    float hht_alpha;     // HHT-alpha in [-1/3, 0] (0 = Newmark avg accel)
    uint32_t max_newton; // 0 -> 8, <= 32
    float newton_tol;    // 0 -> 1e-6f, >= 0
    uint32_t threads;    // 0 = auto, <= BM_MECH_MAX_THREADS
    uint32_t flags;      // bitmask of BM_MECH_SEISMIC_FLAG_*
} bm_mech_seismic_params;

// 4. Batched Structural Linear & Geometric Buckling Eigenanalysis.
// ke_in, kg_in: [B * N * N] row-major symmetric matrices.
//   GEOMETRIC mode: Ke phi = lambda Kg phi (Ke SPD, Kg symmetric).
//   MODAL mode:     K  phi = w^2    M  phi (K symmetric, M = kg_in SPD).
// lambda_out: [B * n_modes] sorted critical eigenvalues.
// modes_out (optional): [B * n_modes * N] Kg-orthonormal mode shapes.
// resid_out (optional): [B * n_modes] normalized eigenpair residuals.
typedef struct bm_mech_buckling_params {
    uint32_t batch;              // B in [1, 16384]
    uint32_t n_dofs;             // N in [2, 64]
    uint32_t n_modes;            // 0 -> n_dofs, in [1, n_dofs]
    bm_mech_buckling_mode mode;  // GEOMETRIC or MODAL
    uint32_t threads;            // 0 = auto, <= BM_MECH_MAX_THREADS
    uint32_t flags;              // must be 0
} bm_mech_buckling_params;

// 5. 2D/3D SIMP Minimum-Compliance Topology Optimization.
// Element count Ne = nx * ny * nz (nz == 1: 2D Q4 plane stress, dim = 2;
// nz >= 2: 3D H8 elasticity, dim = 3).
// Node count Nn = (nx + 1) * (ny + 1) * (nz == 1 ? 1 : nz + 1).
// Planar SoA DOF layouts [dim * Nn] for bc_mask_in, loads_in, disp_out.
// rho_init_in (optional), rho_out, sens_out: [Ne].
// comp_history_out (optional): [n_iters] compliance per SIMP iteration.
typedef struct bm_mech_topopt_params {
    uint32_t nx;       // elements in x, [2, 1024]
    uint32_t ny;       // elements in y, [2, 1024]
    uint32_t nz;       // 1 = 2D Q4, [2, 64] = 3D H8
    float young_e0;    // solid Young's modulus E0 > 0
    float young_emin;  // void Young's modulus 0 < Emin < E0
    float poisson_nu;  // Poisson's ratio in [0, 0.49]
    float penal;       // SIMP penalty p in [1, 10]
    float volfrac;     // target volume fraction in (rho_min, 1)
    float rho_min;     // 0 -> 1e-3f, in (0, 0.5]
    float r_min;       // cone filter radius >= 0 (0 = unfiltered)
    float move_limit;  // 0 -> 0.2f, in (0, 1]
    uint32_t n_iters;  // SIMP outer iterations, [1, 256]
    uint32_t cg_iters; // 0 -> 40, [1, 4096]
    float cg_tol;      // 0 -> 1e-5f, >= 0
    uint32_t threads;  // 0 = auto, <= BM_MECH_MAX_THREADS
    uint32_t flags;    // bitmask of BM_MECH_TOPOPT_FLAG_*
} bm_mech_topopt_params;

// 6. Batched Seismic Response-Spectrum & CQC/SRSS Modal Dynamics.
// ag_in: [B * n_steps] ground-motion accelerograms.
// periods_in: [n_periods] oscillator periods > 0.
// damping_in (optional): [n_periods] damping ratios in [0, 0.999].
// mode_idx_in (optional, used if n_modes > 0): [n_modes] indices < n_periods.
// mode_weights_in (optional, used if n_modes > 0): [n_modes] (SHARED_MODES)
//   or [B * n_modes]; NULL defaults to 1.0f.
// sa_out, sv_out (opt), sd_out (opt): [B * n_periods].
// cqc_rho_out (opt, n_modes > 0): [n_modes * n_modes] CQC correlation matrix.
// modal_comb_out (opt, n_modes > 0): [B * 2] = (cqc_peak, srss_peak).
typedef struct bm_mech_resp_spec_params {
    uint32_t batch;        // B in [1, 16384]
    uint32_t n_steps;      // Nt in [2, 16384]
    uint32_t n_periods;    // Np in [1, 4096]
    uint32_t n_modes;      // Nm in [0, 64], <= n_periods
    float dt;              // sample interval > 0
    float default_damping; // in [0, 0.999]
    uint32_t threads;      // 0 = auto, <= BM_MECH_MAX_THREADS
    uint32_t flags;        // bitmask of BM_MECH_RESP_SPEC_FLAG_*
} bm_mech_resp_spec_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback overhead.
typedef struct bm_mech_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_mech_info;

// ---------------------------------------------------------------------------
// Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_mech_frame3d_params_check(const bm_mech_frame3d_params *p);
bm_status bm_mech_plate_params_check(const bm_mech_plate_params *p);
bm_status bm_mech_seismic_params_check(const bm_mech_seismic_params *p);
bm_status bm_mech_buckling_params_check(const bm_mech_buckling_params *p);
bm_status bm_mech_topopt_params_check(const bm_mech_topopt_params *p);
bm_status bm_mech_resp_spec_params_check(const bm_mech_resp_spec_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_mech_frame3d_f32(
    const float *node_xyz_in, const uint32_t *elem_nodes_in,
    const float *elem_props_in, const uint32_t *bc_mask_in,
    const float *loads_in, float *disp_out, float *elem_forces_out,
    float *elem_stress_out, float *reactions_out,
    const bm_mech_frame3d_params *params, bm_mech_info *info);

bm_status bm_cpu_mech_plate_f32(
    const float *pressure_in, float *disp_out, float *moments_out,
    float *shears_out, const bm_mech_plate_params *params, bm_mech_info *info);

bm_status bm_cpu_mech_seismic_f32(
    const float *story_props_in, const float *ag_in, const float *init_state_in,
    float *summary_out, float *final_disp_out, float *final_vel_out,
    float *peak_story_drift_out, float *energy_out,
    const bm_mech_seismic_params *params, bm_mech_info *info);

bm_status bm_cpu_mech_buckling_f32(
    const float *ke_in, const float *kg_in, float *lambda_out, float *modes_out,
    float *resid_out, const bm_mech_buckling_params *params,
    bm_mech_info *info);

bm_status bm_cpu_mech_topopt_f32(
    const uint32_t *bc_mask_in, const float *loads_in, const float *rho_init_in,
    float *rho_out, float *disp_out, float *sens_out, float *comp_history_out,
    const bm_mech_topopt_params *params, bm_mech_info *info);

bm_status bm_cpu_mech_resp_spec_f32(
    const float *ag_in, const float *periods_in, const float *damping_in,
    const uint32_t *mode_idx_in, const float *mode_weights_in, float *sa_out,
    float *sv_out, float *sd_out, float *cqc_rho_out, float *modal_comb_out,
    const bm_mech_resp_spec_params *params, bm_mech_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_mech bm_gpu_mech;

bm_status bm_gpu_mech_create(void *device, void *queue, bm_mech_mode mode,
                             bm_gpu_mech **out, char *message,
                             size_t message_size);
void bm_gpu_mech_free(bm_gpu_mech *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_MECH_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_mech_set_split(bm_gpu_mech *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every slot, guarded against 32-bit offset
// wraparound). Pre-allocate ALL scratch (UINT32_MAX per-buffer, 4 GiB total)
// and validate ALL bounds, device matches, full overlaps, and exact PSO
// threadgroup / simdgroup limits BEFORE opening any compute encoder on cb.
//
// Optional summary buffer (BM_MECH_SUMMARY_WORDS 32-bit words = 32 bytes):
//   words[0..2] (float):    operation metrics (total / RMS / peak)
//   words[3]    (float):    status code: 0.0f = BM_OK,
//                           1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4]    (uint32_t): exact processed item count
//   words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//   words[6]    (uint32_t): max iterations used
//   words[7]    (uint32_t): auxiliary count

bm_status bm_gpu_mech_frame3d_f32_encode(
    bm_gpu_mech *ctx, void *cb, bm_mech_buf node_xyz_in,
    bm_mech_buf elem_nodes_in, bm_mech_buf elem_props_in,
    bm_mech_buf bc_mask_in, bm_mech_buf loads_in, bm_mech_buf disp_out,
    bm_mech_buf elem_forces_out, bm_mech_buf elem_stress_out,
    bm_mech_buf reactions_out, bm_mech_buf summary,
    const bm_mech_frame3d_params *params);

bm_status bm_gpu_mech_plate_f32_encode(
    bm_gpu_mech *ctx, void *cb, bm_mech_buf pressure_in, bm_mech_buf disp_out,
    bm_mech_buf moments_out, bm_mech_buf shears_out, bm_mech_buf summary,
    const bm_mech_plate_params *params);

bm_status bm_gpu_mech_seismic_f32_encode(
    bm_gpu_mech *ctx, void *cb, bm_mech_buf story_props_in, bm_mech_buf ag_in,
    bm_mech_buf init_state_in, bm_mech_buf summary_out,
    bm_mech_buf final_disp_out, bm_mech_buf final_vel_out,
    bm_mech_buf peak_story_drift_out, bm_mech_buf energy_out,
    bm_mech_buf summary, const bm_mech_seismic_params *params);

bm_status bm_gpu_mech_buckling_f32_encode(
    bm_gpu_mech *ctx, void *cb, bm_mech_buf ke_in, bm_mech_buf kg_in,
    bm_mech_buf lambda_out, bm_mech_buf modes_out, bm_mech_buf resid_out,
    bm_mech_buf summary, const bm_mech_buckling_params *params);

bm_status bm_gpu_mech_topopt_f32_encode(
    bm_gpu_mech *ctx, void *cb, bm_mech_buf bc_mask_in, bm_mech_buf loads_in,
    bm_mech_buf rho_init_in, bm_mech_buf rho_out, bm_mech_buf disp_out,
    bm_mech_buf sens_out, bm_mech_buf comp_history_out, bm_mech_buf summary,
    const bm_mech_topopt_params *params);

bm_status bm_gpu_mech_resp_spec_f32_encode(
    bm_gpu_mech *ctx, void *cb, bm_mech_buf ag_in, bm_mech_buf periods_in,
    bm_mech_buf damping_in, bm_mech_buf mode_idx_in,
    bm_mech_buf mode_weights_in, bm_mech_buf sa_out, bm_mech_buf sv_out,
    bm_mech_buf sd_out, bm_mech_buf cqc_rho_out, bm_mech_buf modal_comb_out,
    bm_mech_buf summary, const bm_mech_resp_spec_params *params);

// Synchronous operations honoring ctx's configured bm_mech_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_MECH_CPU and BM_MECH_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_MECH_GPU and BM_MECH_AUTO. Safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_mech_frame3d_f32(
    bm_gpu_mech *ctx, bm_mech_buf node_xyz_in, bm_mech_buf elem_nodes_in,
    bm_mech_buf elem_props_in, bm_mech_buf bc_mask_in, bm_mech_buf loads_in,
    bm_mech_buf disp_out, bm_mech_buf elem_forces_out,
    bm_mech_buf elem_stress_out, bm_mech_buf reactions_out,
    const bm_mech_frame3d_params *params, bm_mech_info *info);

bm_status bm_gpu_mech_plate_f32(
    bm_gpu_mech *ctx, bm_mech_buf pressure_in, bm_mech_buf disp_out,
    bm_mech_buf moments_out, bm_mech_buf shears_out,
    const bm_mech_plate_params *params, bm_mech_info *info);

bm_status bm_gpu_mech_seismic_f32(
    bm_gpu_mech *ctx, bm_mech_buf story_props_in, bm_mech_buf ag_in,
    bm_mech_buf init_state_in, bm_mech_buf summary_out,
    bm_mech_buf final_disp_out, bm_mech_buf final_vel_out,
    bm_mech_buf peak_story_drift_out, bm_mech_buf energy_out,
    const bm_mech_seismic_params *params, bm_mech_info *info);

bm_status bm_gpu_mech_buckling_f32(
    bm_gpu_mech *ctx, bm_mech_buf ke_in, bm_mech_buf kg_in,
    bm_mech_buf lambda_out, bm_mech_buf modes_out, bm_mech_buf resid_out,
    const bm_mech_buckling_params *params, bm_mech_info *info);

bm_status bm_gpu_mech_topopt_f32(
    bm_gpu_mech *ctx, bm_mech_buf bc_mask_in, bm_mech_buf loads_in,
    bm_mech_buf rho_init_in, bm_mech_buf rho_out, bm_mech_buf disp_out,
    bm_mech_buf sens_out, bm_mech_buf comp_history_out,
    const bm_mech_topopt_params *params, bm_mech_info *info);

bm_status bm_gpu_mech_resp_spec_f32(
    bm_gpu_mech *ctx, bm_mech_buf ag_in, bm_mech_buf periods_in,
    bm_mech_buf damping_in, bm_mech_buf mode_idx_in,
    bm_mech_buf mode_weights_in, bm_mech_buf sa_out, bm_mech_buf sv_out,
    bm_mech_buf sd_out, bm_mech_buf cqc_rho_out, bm_mech_buf modal_comb_out,
    const bm_mech_resp_spec_params *params, bm_mech_info *info);

#ifdef __cplusplus
}
#endif

#endif
