// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_FRACTURE_H
#define BAREMETAL_FRACTURE_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Fracture Mechanics, Phase-Field
// Cracks, Peridynamics, J-Integral LEFM, Fatigue RUL, Cohesive Zones & FFT
// Contact Engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_fracture.c), 20-core runtime-compiled Metal GPU kernels
// (src/gpu_fracture.m, MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution (BM_FRACTURE_HETERO), with zero Apple
// compute framework dependencies:
//
//   1. Single-CB 2D Phase-Field Brittle Fracture Engine
//      (bm_{cpu,gpu}_fracture_phasefield_f32):
//      Coupled staggered linear elasticity + Ambrosio-Tortorelli AT1/AT2
//      phase-field damage (u_x, u_y, d) on structured 2D Q4 grids with Miehe
//      spectral tension-compression decomposition, monotonic history field H,
//      matrix-free Jacobi-PCG displacement elasticity, and matrix-free
//      Helmholtz / box-projected damage solves inside a single command buffer.
//
//   2. Bond-Based & Ordinary State-Based 2D/3D Peridynamics Dynamic Fracture
//      (bm_{cpu,gpu}_fracture_peridyn_f32, bm_cpu_fracture_peridyn_build_bonds):
//      Evaluates non-local peridynamic bond forces, dilatation, deviatoric
//      and isotropic force states, irreversible critical-stretch bond breaking,
//      local damage index phi in [0, 1], and multi-step Velocity-Verlet
//      dynamic fracture propagation using CSR neighbor-list acceleration.
//
//   3. Batched LEFM Domain J-Integral & Interaction M-Integral SIF Engine
//      (bm_{cpu,gpu}_fracture_jintegral_f32):
//      Evaluates Li-Shih-Needleman equivalent domain J-integrals,
//      Stern-Soni-Shih Mode-I/II/III interaction M-integrals, and Kfouri
//      T-stress integrals across batched crack-front domains and nested
//      annular rings with smooth C2 plateau weight functions.
//
//   4. Batched Paris / Walker / NASGRO Fatigue Crack Growth & Wheeler RUL
//      (bm_{cpu,gpu}_fracture_fatigue_f32):
//      Integrates structural component / Monte-Carlo ensembles under constant
//      and variable-amplitude block spectra via adaptive RK4 with Paris,
//      Walker, Forman-NASGRO + Elber closure, and Wheeler plastic-zone
//      overload retardation, reporting final crack size, cycles to failure,
//      status flags, and exceedance probability.
//
//   5. Batched Cohesive-Zone Interface Traction-Separation Engine (CZM)
//      (bm_{cpu,gpu}_fracture_czm_f32):
//      Evaluates normal/tangential interface tractions (T_n, T_t1, T_t2),
//      exact 3x3 consistent algorithmic tangent moduli dT/ddelta, irreversible
//      scalar damage D in [0, 1], and dissipated fracture energy W_d for
//      bilinear Benzeggagh-Kenane mixed-mode delamination and Xu-Needleman
//      exponential cohesive laws with unilateral interpenetration penalty.
//
//   6. Single-CB 2D Half-Space FFT Boussinesq-Cerruti Elastic Contact Solver
//      (bm_{cpu,gpu}_fracture_contact_f32):
//      Solves unilateral Signorini elastic contact (p >= 0, g >= 0, p*g = 0)
//      on Nx x Ny grids inside a single Metal command buffer using custom
//      zero-padded 2D R2C FFT convolution with the exact Love rectangular-
//      patch Boussinesq kernel + Polonsky-Keer projected CG under either
//      total normal load F or fixed indentation delta, plus optional
//      subsurface Boussinesq stress invariants (von Mises and max shear).
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid
//     enum or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE, across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.

#define BM_FRACTURE_MAX_THREADS 16u
#define BM_FRACTURE_SUMMARY_WORDS 8u

// Pillar 1 limits (2D Phase-Field Brittle Fracture)
#define BM_FRACTURE_PF_MIN_N 4u
#define BM_FRACTURE_PF_MAX_N 1024u
#define BM_FRACTURE_PF_MAX_STAGGER 64u
#define BM_FRACTURE_PF_MAX_ITERS 512u
#define BM_FRACTURE_PF_FLAG_PLANE_STRESS 1u
#define BM_FRACTURE_PF_FLAG_FIXED_ITERS 2u

// Pillar 2 limits (2D/3D Peridynamics Dynamic Fracture)
#define BM_FRACTURE_PD_MAX_PARTICLES 262144u
#define BM_FRACTURE_PD_MAX_BONDS 16777216u
#define BM_FRACTURE_PD_MAX_STEPS 256u
#define BM_FRACTURE_PD_FLAG_PLANE_STRESS 1u
#define BM_FRACTURE_PD_FLAG_NO_BREAK 2u

// Pillar 3 limits (Batched LEFM Domain J-Integral & M-Integral SIFs)
#define BM_FRACTURE_JI_MAX_FRONTS 32768u
#define BM_FRACTURE_JI_MAX_PTS 16384u
#define BM_FRACTURE_JI_MAX_RINGS 8u
#define BM_FRACTURE_JI_FLAG_PLANE_STRESS 1u
#define BM_FRACTURE_JI_FLAG_SHARED_PTS 2u

// Pillar 4 limits (Batched Fatigue Crack Growth & Monte-Carlo RUL)
#define BM_FRACTURE_FAT_MAX_COMPS 131072u
#define BM_FRACTURE_FAT_MAX_BLOCKS 4096u
#define BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM 1u
#define BM_FRACTURE_FAT_FLAG_WHEELER 2u
#define BM_FRACTURE_FAT_FLAG_PLANE_STRAIN_PZ 4u

// Pillar 5 limits (Batched Cohesive-Zone Interface Traction-Separation)
#define BM_FRACTURE_CZM_MAX_POINTS 4194304u
#define BM_FRACTURE_CZM_FLAG_SHARED_MAT 1u

// Pillar 6 limits (2D Half-Space FFT Boussinesq-Cerruti Elastic Contact)
#define BM_FRACTURE_CNT_MIN_N 16u
#define BM_FRACTURE_CNT_MAX_N 1024u
#define BM_FRACTURE_CNT_MAX_ITERS 512u
#define BM_FRACTURE_CNT_FLAG_FIXED_ITERS 1u

// Execution placement for bm_gpu_fracture.
typedef enum bm_fracture_mode {
    BM_FRACTURE_AUTO = 0,
    BM_FRACTURE_GPU = 1,
    BM_FRACTURE_CPU = 2,
    BM_FRACTURE_HETERO = 3
} bm_fracture_mode;

// Phase-field crack energy regularization model.
typedef enum bm_fracture_pf_model {
    BM_FRACTURE_PF_AT2 = 0,
    BM_FRACTURE_PF_AT1 = 1
} bm_fracture_pf_model;

// Peridynamics constitutive formulation.
typedef enum bm_fracture_pd_model {
    BM_FRACTURE_PD_BOND = 0,
    BM_FRACTURE_PD_OSB = 1
} bm_fracture_pd_model;

// Fatigue crack-growth rate law.
typedef enum bm_fracture_fatigue_law {
    BM_FRACTURE_FATIGUE_PARIS = 0,
    BM_FRACTURE_FATIGUE_WALKER = 1,
    BM_FRACTURE_FATIGUE_NASGRO = 2
} bm_fracture_fatigue_law;

// Stress intensity factor geometry factor Y(a / W).
typedef enum bm_fracture_fatigue_geom {
    BM_FRACTURE_GEOM_CONST = 0,
    BM_FRACTURE_GEOM_CCT = 1,
    BM_FRACTURE_GEOM_SENT = 2
} bm_fracture_fatigue_geom;

// Cohesive-zone constitutive law.
typedef enum bm_fracture_czm_model {
    BM_FRACTURE_CZM_BILINEAR = 0,
    BM_FRACTURE_CZM_XU_NEEDLEMAN = 1
} bm_fracture_czm_model;

// Contact boundary control mode.
typedef enum bm_fracture_contact_control {
    BM_FRACTURE_CONTACT_LOAD = 0,
    BM_FRACTURE_CONTACT_INDENT = 1
} bm_fracture_contact_control;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_fracture_buf {
    void *buf;
    size_t off;
} bm_fracture_buf;

// 1. Single-CB 2D Phase-Field Brittle Fracture Engine.
// bc_mask_in:        [ny * nx] bitmask per node: bit 0 fixes u_x, bit 1 fixes
//                    u_y, bit 2 fixes d (prescribed values stay in u_io/d_io)
// force_in (opt):    [ny * nx * 2] external nodal forces {fx, fy}
// u_io:              [ny * nx * 2] nodal displacements {ux, uy}
// d_io:              [ny * nx] nodal phase-field damage d in [0, 1]
// h_io:              [ny * nx] nodal monotonic history field H >= 0
// stress_out (opt):  [ny * nx * 4] nodal averaged {sxx, syy, sxy, psi_plus}
typedef struct bm_fracture_phasefield_params {
    uint32_t nx;                  // [4, 1024]
    uint32_t ny;                  // [4, 1024]
    float dx;                     // grid spacing in x > 0
    float dy;                     // grid spacing in y > 0
    float young_mod;              // Young's modulus E > 0
    float poisson;                // Poisson's ratio in (-0.99, 0.499)
    float gc;                     // critical fracture energy G_c > 0
    float l0;                     // regularization length scale l_0 > 0
    float k_res;                  // residual stiffness >= 0 (typ. 1e-6)
    bm_fracture_pf_model model;   // AT2 or AT1
    uint32_t n_stagger;           // staggered iterations [1, 64]
    uint32_t disp_iters;          // displacement PCG iterations [1, 512]
    uint32_t dmg_iters;           // damage PCG/projected iterations [1, 512]
    float tol;                    // relative convergence tol (0 -> 1e-5f)
    uint32_t threads;             // 0 = auto, <= BM_FRACTURE_MAX_THREADS
    uint32_t flags;               // bitmask of BM_FRACTURE_PF_FLAG_*
} bm_fracture_phasefield_params;

// 2. Bond-Based & Ordinary State-Based 2D/3D Peridynamics Dynamic Fracture.
// x_ref_in:          [n_particles * 4] = {X, Y, Z, V_i (> 0)}
// u_io:              [n_particles * 4] = {u_x, u_y, u_z, fix_flag (>0.5 fixed)}
// v_io (opt if n_steps==0): [n_particles * 4] = {v_x, v_y, v_z, pad}
// b_force_in (opt):  [n_particles * 4] = {bx, by, bz, pad} body force density
// row_ptr_in:        [n_particles + 1] CSR offsets into col_idx_in
// col_idx_in:        [n_bonds] neighbor particle indices j != i
// bond_alive_io:     [n_bonds] 1 = intact bond, 0 = broken bond (updated)
// force_out:         [n_particles * 4] = {fx, fy, fz, W_i (strain energy dens)}
// damage_out:        [n_particles] local damage index phi_i in [0, 1]
typedef struct bm_fracture_peridyn_params {
    uint32_t n_particles;         // [2, 262144]
    uint32_t n_bonds;             // [1, 16777216]
    uint32_t dim;                 // 2 or 3
    bm_fracture_pd_model model;   // BOND or OSB
    float young_mod;              // E > 0
    float poisson;                // (-0.99, 0.499); for BOND: 1/4 (3D/PStrain)
                                  // or 1/3 (2D PStress) recommended
    float horizon;                // horizon radius delta > 0
    float thickness;              // 2D plate thickness h > 0 (ignored if dim=3)
    float s0;                     // critical bond stretch > 0 (0 = unbreakable)
    float density;                // mass density rho > 0 (used if n_steps > 0)
    float dt;                     // time step > 0 (required if n_steps > 0)
    float damping;                // viscous damping >= 0
    uint32_t n_steps;             // 0 = force & damage only; [1, 256] Verlet
    uint32_t threads;             // 0 = auto, <= BM_FRACTURE_MAX_THREADS
    uint32_t flags;               // bitmask of BM_FRACTURE_PD_FLAG_*
} bm_fracture_peridyn_params;

// 3. Batched LEFM Domain J-Integral & Interaction M-Integral SIF Engine.
// pts_in:    [(SHARED_PTS ? 1 : n_fronts) * n_pts * 4] = {x, y, area_w, pad}
// grad_u_in: [n_fronts * n_pts * 8] = {ux_x, ux_y, uy_x, uy_y, uz_x, uz_y, 0,0}
// rings_in:  [n_rings * 2] = {r_in, r_out} with 0 < r_in < r_out
// sif_out:   [n_fronts * n_rings * 8] = {J, K_I, K_II, K_III, G_irwin,
//                                        psi_rad, T_stress, pad}
typedef struct bm_fracture_jintegral_params {
    uint32_t n_fronts;            // [1, 32768]
    uint32_t n_pts;               // [1, 16384]
    uint32_t n_rings;             // [1, 8]
    float young_mod;              // E > 0
    float poisson;                // nu in (-0.99, 0.499)
    uint32_t threads;             // 0 = auto, <= BM_FRACTURE_MAX_THREADS
    uint32_t flags;               // bitmask of BM_FRACTURE_JI_FLAG_*
} bm_fracture_jintegral_params;

// 4. Batched Paris / Walker / NASGRO Fatigue Crack Growth & Wheeler RUL.
// comp_in:   [n_comps * 8] = {a0, a_crit, C, m, K_ic, dK_th, Y0, W_width}
// extra_in (opt): [n_comps * 4] = {p_nasgro, q_nasgro, gamma_or_f0, wheeler_g}
// blocks_in: [(SHARED_SPECTRUM ? 1 : n_comps) * n_blocks * 4] =
//            {dsigma (>=0), R in [0, 0.99], dN (>=0), sigma_y (>0 if Wheeler)}
// rul_out:   [n_comps * 4] = {a_final, N_final, status_f (0/1/2), K_max_final}
typedef struct bm_fracture_fatigue_params {
    uint32_t n_comps;             // [1, 131072]
    uint32_t n_blocks;            // [1, 4096]
    bm_fracture_fatigue_law law;  // PARIS, WALKER, or NASGRO
    bm_fracture_fatigue_geom geom;// CONST, CCT, or SENT
    uint32_t substeps;            // 0 -> 4, RK4 substeps per block [1, 64]
    uint32_t threads;             // 0 = auto, <= BM_FRACTURE_MAX_THREADS
    uint32_t flags;               // bitmask of BM_FRACTURE_FAT_FLAG_*
} bm_fracture_fatigue_params;

// 5. Batched Cohesive-Zone Interface Traction-Separation Engine (CZM).
// delta_in:         [n_points * 4] = {delta_n, delta_t1, delta_t2, pad}
// mat_in:           [(SHARED_MAT ? 1 : n_points) * 8] =
//                   {sigma_max, tau_max, G_Ic, G_IIc, K_n, K_t, eta_bk, K_pen}
// hist_io:          [n_points * 2] = {delta_max_or_xi (>=0), D in [0, 1]}
// traction_out:     [n_points * 4] = {T_n, T_t1, T_t2, W_d}
// tangent_out (opt):[n_points * 9] row-major 3x3 consistent tangent dT/ddelta
typedef struct bm_fracture_czm_params {
    uint32_t n_points;            // [1, 4194304]
    bm_fracture_czm_model model;  // BILINEAR or XU_NEEDLEMAN
    uint32_t threads;             // 0 = auto, <= BM_FRACTURE_MAX_THREADS
    uint32_t flags;               // bitmask of BM_FRACTURE_CZM_FLAG_*
} bm_fracture_czm_params;

// 6. Single-CB 2D Half-Space FFT Boussinesq-Cerruti Elastic Contact Solver.
// gap0_in:            [ny * nx] initial indenter separation h(x, y)
// p_io:               [ny * nx] contact pressure p(x, y) >= 0 (in/out)
// u_out:              [ny * nx] elastic normal surface displacement u_z(x, y)
// gap_out (opt):      [ny * nx] final surface gap g = u_z + h - delta >= 0
// subsurface_out (opt): [ny * nx * 2] = {sigma_vM, tau_max} at depth z_sub > 0
typedef struct bm_fracture_contact_params {
    uint32_t nx;                          // power of 2 in [16, 1024]
    uint32_t ny;                          // power of 2 in [16, 1024]
    float dx;                             // grid spacing in x > 0
    float dy;                             // grid spacing in y > 0
    float e_star;                         // composite elastic modulus E* > 0
    float poisson;                        // Poisson's ratio (-0.99, 0.499)
    bm_fracture_contact_control control;  // LOAD or INDENT
    float target_load;                    // F > 0 when control == LOAD
    float indentation;                    // delta when control == INDENT
    float z_sub;                          // depth > 0 if subsurface_out != NULL
    uint32_t max_iters;                   // [1, 512]
    float tol;                            // 0 -> 1e-5f, >= 0
    uint32_t threads;                     // 0 = auto, <= BM_FRACTURE_MAX_THREADS
    uint32_t flags;                       // bitmask of BM_FRACTURE_CNT_FLAG_*
} bm_fracture_contact_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback overhead.
typedef struct bm_fracture_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_fracture_info;

// ---------------------------------------------------------------------------
// Parameter Validators & Spatial-Hash Peridynamics Neighbor-List Builder
// ---------------------------------------------------------------------------

bm_status bm_fracture_phasefield_params_check(
    const bm_fracture_phasefield_params *p);
bm_status bm_fracture_peridyn_params_check(const bm_fracture_peridyn_params *p);
bm_status bm_fracture_jintegral_params_check(
    const bm_fracture_jintegral_params *p);
bm_status bm_fracture_fatigue_params_check(const bm_fracture_fatigue_params *p);
bm_status bm_fracture_czm_params_check(const bm_fracture_czm_params *p);
bm_status bm_fracture_contact_params_check(const bm_fracture_contact_params *p);

// Builds a symmetric CSR neighbor list within horizon delta using an O(N)
// uniform spatial-hash cell grid. Call with col_idx_out == NULL to query the
// required total bond count in *n_bonds_out.
bm_status bm_cpu_fracture_peridyn_build_bonds(
    const float *x_ref_in, uint32_t n_particles, uint32_t dim, float horizon,
    uint32_t *row_ptr_out, uint32_t *col_idx_out, uint32_t col_cap,
    uint32_t *n_bonds_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_fracture_phasefield_f32(
    const uint32_t *bc_mask_in, const float *force_in, float *u_io,
    float *d_io, float *h_io, float *stress_out,
    const bm_fracture_phasefield_params *params, bm_fracture_info *info);

bm_status bm_cpu_fracture_peridyn_f32(
    const float *x_ref_in, float *u_io, float *v_io, const float *b_force_in,
    const uint32_t *row_ptr_in, const uint32_t *col_idx_in,
    uint32_t *bond_alive_io, float *force_out, float *damage_out,
    const bm_fracture_peridyn_params *params, bm_fracture_info *info);

bm_status bm_cpu_fracture_jintegral_f32(
    const float *pts_in, const float *grad_u_in, const float *rings_in,
    float *sif_out, const bm_fracture_jintegral_params *params,
    bm_fracture_info *info);

bm_status bm_cpu_fracture_fatigue_f32(
    const float *comp_in, const float *extra_in, const float *blocks_in,
    float *rul_out, const bm_fracture_fatigue_params *params,
    bm_fracture_info *info);

bm_status bm_cpu_fracture_czm_f32(
    const float *delta_in, const float *mat_in, float *hist_io,
    float *traction_out, float *tangent_out,
    const bm_fracture_czm_params *params, bm_fracture_info *info);

bm_status bm_cpu_fracture_contact_f32(
    const float *gap0_in, float *p_io, float *u_out, float *gap_out,
    float *subsurface_out, const bm_fracture_contact_params *params,
    bm_fracture_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_fracture bm_gpu_fracture;

bm_status bm_gpu_fracture_create(void *device, void *queue,
                                 bm_fracture_mode mode, bm_gpu_fracture **out,
                                 char *message, size_t message_size);
void bm_gpu_fracture_free(bm_gpu_fracture *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_FRACTURE_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_fracture_set_split(bm_gpu_fracture *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every slot, guarded against 32-bit offset
// wraparound). Pre-allocate ALL scratch and validate ALL bounds, device
// matches, full overlaps, and exact PSO threadgroup / simdgroup limits BEFORE
// opening any compute encoder on cb.
//
// Optional summary buffer (BM_FRACTURE_SUMMARY_WORDS 32-bit words = 32 bytes):
//   words[0..2] (float):    operation metrics (total / RMS / peak)
//   words[3]    (float):    status code: 0.0f = BM_OK,
//                           1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4]    (uint32_t): exact processed item count
//   words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//   words[6]    (uint32_t): max iterations used
//   words[7]    (uint32_t): auxiliary count

bm_status bm_gpu_fracture_phasefield_f32_encode(
    bm_gpu_fracture *ctx, void *cb, bm_fracture_buf bc_mask_in,
    bm_fracture_buf force_in, bm_fracture_buf u_io, bm_fracture_buf d_io,
    bm_fracture_buf h_io, bm_fracture_buf stress_out, bm_fracture_buf summary,
    const bm_fracture_phasefield_params *params);

bm_status bm_gpu_fracture_peridyn_f32_encode(
    bm_gpu_fracture *ctx, void *cb, bm_fracture_buf x_ref_in,
    bm_fracture_buf u_io, bm_fracture_buf v_io, bm_fracture_buf b_force_in,
    bm_fracture_buf row_ptr_in, bm_fracture_buf col_idx_in,
    bm_fracture_buf bond_alive_io, bm_fracture_buf force_out,
    bm_fracture_buf damage_out, bm_fracture_buf summary,
    const bm_fracture_peridyn_params *params);

bm_status bm_gpu_fracture_jintegral_f32_encode(
    bm_gpu_fracture *ctx, void *cb, bm_fracture_buf pts_in,
    bm_fracture_buf grad_u_in, bm_fracture_buf rings_in,
    bm_fracture_buf sif_out, bm_fracture_buf summary,
    const bm_fracture_jintegral_params *params);

bm_status bm_gpu_fracture_fatigue_f32_encode(
    bm_gpu_fracture *ctx, void *cb, bm_fracture_buf comp_in,
    bm_fracture_buf extra_in, bm_fracture_buf blocks_in,
    bm_fracture_buf rul_out, bm_fracture_buf summary,
    const bm_fracture_fatigue_params *params);

bm_status bm_gpu_fracture_czm_f32_encode(
    bm_gpu_fracture *ctx, void *cb, bm_fracture_buf delta_in,
    bm_fracture_buf mat_in, bm_fracture_buf hist_io,
    bm_fracture_buf traction_out, bm_fracture_buf tangent_out,
    bm_fracture_buf summary, const bm_fracture_czm_params *params);

bm_status bm_gpu_fracture_contact_f32_encode(
    bm_gpu_fracture *ctx, void *cb, bm_fracture_buf gap0_in,
    bm_fracture_buf p_io, bm_fracture_buf u_out, bm_fracture_buf gap_out,
    bm_fracture_buf subsurface_out, bm_fracture_buf summary,
    const bm_fracture_contact_params *params);

// Synchronous operations honoring ctx's configured bm_fracture_mode (AUTO,
// GPU, CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_FRACTURE_CPU and BM_FRACTURE_HETERO with BM_ERR_ARG;
// accept MTLStorageModePrivate cleanly under BM_FRACTURE_GPU and
// BM_FRACTURE_AUTO. Safe for concurrent callers sharing ctx.

bm_status bm_gpu_fracture_phasefield_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf bc_mask_in, bm_fracture_buf force_in,
    bm_fracture_buf u_io, bm_fracture_buf d_io, bm_fracture_buf h_io,
    bm_fracture_buf stress_out, const bm_fracture_phasefield_params *params,
    bm_fracture_info *info);

bm_status bm_gpu_fracture_peridyn_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf x_ref_in, bm_fracture_buf u_io,
    bm_fracture_buf v_io, bm_fracture_buf b_force_in,
    bm_fracture_buf row_ptr_in, bm_fracture_buf col_idx_in,
    bm_fracture_buf bond_alive_io, bm_fracture_buf force_out,
    bm_fracture_buf damage_out, const bm_fracture_peridyn_params *params,
    bm_fracture_info *info);

bm_status bm_gpu_fracture_jintegral_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf pts_in, bm_fracture_buf grad_u_in,
    bm_fracture_buf rings_in, bm_fracture_buf sif_out,
    const bm_fracture_jintegral_params *params, bm_fracture_info *info);

bm_status bm_gpu_fracture_fatigue_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf comp_in, bm_fracture_buf extra_in,
    bm_fracture_buf blocks_in, bm_fracture_buf rul_out,
    const bm_fracture_fatigue_params *params, bm_fracture_info *info);

bm_status bm_gpu_fracture_czm_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf delta_in, bm_fracture_buf mat_in,
    bm_fracture_buf hist_io, bm_fracture_buf traction_out,
    bm_fracture_buf tangent_out, const bm_fracture_czm_params *params,
    bm_fracture_info *info);

bm_status bm_gpu_fracture_contact_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf gap0_in, bm_fracture_buf p_io,
    bm_fracture_buf u_out, bm_fracture_buf gap_out,
    bm_fracture_buf subsurface_out, const bm_fracture_contact_params *params,
    bm_fracture_info *info);

#ifdef __cplusplus
}
#endif

#endif
