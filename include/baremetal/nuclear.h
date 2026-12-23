// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_NUCLEAR_H
#define BAREMETAL_NUCLEAR_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Nuclear Reactor Core Physics & Neutronics Engine
// across 10-core pure normal-mode ARM64 NEON CPU (src/cpu_nuclear.c), 20-core
// runtime-compiled Metal GPU kernels (src/gpu_nuclear.m, MTLMathModeSafe), and
// zero-copy unified-memory concurrent GPU + CPU execution (BM_NUCLEAR_HETERO),
// with zero Apple compute framework dependencies:
//
//   1. Single-CB 3D Multi-Group Neutron Diffusion k_eff Eigenvalue Solver
//      (bm_{cpu,gpu}_nuclear_diff3d_f32):
//      Solves the 3D G-group (G in [1, 8]) coupled neutron diffusion
//      eigenvalue problem with harmonic face diffusion coefficients,
//      zero-flux / reflective / Marshak-vacuum / general-albedo boundary
//      conditions, Wielandt-shifted / Rayleigh-quotient outer power
//      iterations, and Galerkin piecewise-constant multigrid V-cycle +
//      Red-Black SOR inner solves inside a single Metal command buffer.
//
//   2. Batched CRAM-16 Bateman Nuclide Depletion & Burnup Engine
//      (bm_{cpu,gpu}_nuclear_deplete_f32):
//      Integrates batched stiff radioactive decay and neutron transmutation
//      chains dN/dt = A(phi) N across B fuel depletion zones and M <= 64
//      nuclides via the 16th-order Chebyshev Rational Approximation Method
//      (CRAM-16) with baremetal complex partial-fraction solves and
//      compensated double-float iterative refinement.
//
//   3. Batched Stiff Point & Multi-Zone Reactor Kinetics Engine
//      (bm_{cpu,gpu}_nuclear_kinetics_f32):
//      Integrates batched stiff coupled neutron-density, 6-group delayed
//      neutron precursor, and lumped adiabatic/Newton-cooling fuel temperature
//      ODEs with square-root Doppler reactivity feedback via L-stable TR-BDF2
//      startup + BDF2-Newton steps using exact analytical 8x8 arrowhead Schur
//      complement Jacobian solves.
//
//   4. Single-CB 3D Two-Group Nodal Expansion Method (NEM) Assembly Solver
//      (bm_{cpu,gpu}_nuclear_nem3d_f32):
//      Solves coarse-mesh 3D two-group reactor core neutronics using 4th-order
//      transverse-integrated Finnemann polynomial nodal expansion (f0..f4),
//      interface net currents, Assembly Discontinuity Factor (ADF) coupling,
//      quadratic transverse leakage, CMFD acceleration, assembly power peaking
//      factor F_q, and k_eff inside a single Metal command buffer.
//
//   5. Batched Coupled Thermal-Hydraulic Subchannel, Void Fraction, 5-Ring
//      Fuel Conduction, DNBR & Reactivity Feedback Engine
//      (bm_{cpu,gpu}_nuclear_subchannel_f32):
//      Marches batched axial fuel-channel coolant enthalpy, Darcy-Weisbach +
//      HEM two-phase + gravity pressure drop, thermodynamic quality,
//      Zuber-Findlay Drift-Flux void fraction, radial 5-ring fuel-pin
//      conduction (clad + gap + pellet), Tong W-3 DNBR, and Doppler +
//      moderator-density feedback.
//
//   6. Single-CB 3D Multi-Group Adjoint Neutron Importance & First-Order
//      Perturbation Reactivity Engine (bm_{cpu,gpu}_nuclear_adjoint_f32):
//      Solves the exact transposed 3D multi-group adjoint diffusion eigenvalue
//      system L^T phi^* = (1 / k_eff^*) F^T phi^* alongside exact first-order
//      perturbation reactivity worths Delta rho_p across batched control-rod
//      and cross-section perturbations, effective delayed neutron fraction
//      beta_eff, and effective prompt neutron generation time Lambda_eff.
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE, across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.

#define BM_NUCLEAR_MAX_THREADS 16u
#define BM_NUCLEAR_SUMMARY_WORDS 8u

// Pillar 1 & 6 limits (3D Multi-Group Diffusion & Adjoint Perturbation)
#define BM_NUCLEAR_DIFF_MIN_DIM 4u
#define BM_NUCLEAR_DIFF_MAX_DIM 256u
#define BM_NUCLEAR_DIFF_MAX_CELLS 2097152u
#define BM_NUCLEAR_DIFF_MAX_GROUPS 8u
#define BM_NUCLEAR_DIFF_MAX_OUTER 512u
#define BM_NUCLEAR_DIFF_MAX_INNER 64u
#define BM_NUCLEAR_DIFF_FLAG_NO_MG 1u
#define BM_NUCLEAR_DIFF_FLAG_FIXED_ITERS 2u
#define BM_NUCLEAR_ADJ_MAX_PERTURBS 1024u

// Pillar 2 limits (CRAM-16 Bateman Nuclide Depletion)
#define BM_NUCLEAR_DEPLETE_MAX_BATCH 262144u
#define BM_NUCLEAR_DEPLETE_MAX_NUCLIDES 64u
#define BM_NUCLEAR_DEPLETE_FLAG_CLAMP_NONNEG 1u

// Pillar 3 limits (Stiff 6-Group Delayed-Precursor Kinetics)
#define BM_NUCLEAR_KIN_STATE_STRIDE 8u
#define BM_NUCLEAR_KIN_RHO_STRIDE 4u
#define BM_NUCLEAR_KIN_MAX_BATCH 1048576u
#define BM_NUCLEAR_KIN_MAX_STEPS 65536u
#define BM_NUCLEAR_KIN_FLAG_INIT_EQUIL 1u

// Pillar 4 limits (3D Two-Group Nodal Expansion Method)
#define BM_NUCLEAR_NEM_MIN_DIM 4u
#define BM_NUCLEAR_NEM_MAX_DIM 128u
#define BM_NUCLEAR_NEM_MAX_NODES 524288u
#define BM_NUCLEAR_NEM_MAX_CYCLES 128u
#define BM_NUCLEAR_NEM_MAX_OUTER 64u
#define BM_NUCLEAR_NEM_MAX_INNER 32u
#define BM_NUCLEAR_NEM_FLAG_FIXED_ITERS 1u

// Pillar 5 limits (Coupled Thermal-Hydraulic Subchannel & 5-Ring Fuel Pin)
#define BM_NUCLEAR_SUB_MAX_BATCH 262144u
#define BM_NUCLEAR_SUB_MAX_NZ 1024u
#define BM_NUCLEAR_SUB_RINGS 5u
#define BM_NUCLEAR_SUB_CHAN_STRIDE 4u
#define BM_NUCLEAR_SUB_SUM_STRIDE 4u

// Execution placement for bm_gpu_nuclear.
typedef enum bm_nuclear_mode {
    BM_NUCLEAR_AUTO = 0,
    BM_NUCLEAR_GPU = 1,
    BM_NUCLEAR_CPU = 2,
    BM_NUCLEAR_HETERO = 3
} bm_nuclear_mode;

// Outer domain face boundary conditions for Pillars 1, 4, and 6.
// Face order in bc_type[6] and albedo[6]: 0=x-, 1=x+, 2=y-, 3=y+, 4=z-, 5=z+.
typedef enum bm_nuclear_bc {
    BM_NUCLEAR_BC_ZERO_FLUX = 0,
    BM_NUCLEAR_BC_REFLECTIVE = 1,
    BM_NUCLEAR_BC_VACUUM = 2,
    BM_NUCLEAR_BC_ALBEDO = 3
} bm_nuclear_bc;

// Transition matrix input layout for Pillar 2 CRAM-16 depletion.
typedef enum bm_nuclear_deplete_mode {
    BM_NUCLEAR_DEPLETE_BATCH_MAT = 0,
    BM_NUCLEAR_DEPLETE_FLUX_LIB = 1
} bm_nuclear_deplete_mode;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_nuclear_buf {
    void *buf;
    size_t off;
} bm_nuclear_buf;

// 1. 3D Multi-Group Neutron Diffusion k_eff Eigenvalue parameters.
// Spatial fields use group-major [G][Nz][Ny][Nx] layout.
// sigma_s_in uses [(g_from * G + g_to)][Nz][Ny][Nx] (diagonal ignored).
typedef struct bm_nuclear_diff3d_params {
    uint32_t nx;         // [4, 256]
    uint32_t ny;         // [4, 256]
    uint32_t nz;         // [4, 256], nx * ny * nz <= 2097152
    uint32_t n_groups;   // G in [1, 8]
    uint32_t max_outer;  // [1, 512]
    uint32_t n_inner;    // 0 -> 4, <= 64
    float dx;            // > 0 (cm)
    float dy;            // > 0 (cm)
    float dz;            // > 0 (cm)
    uint32_t bc_type[6]; // bm_nuclear_bc per face: x-, x+, y-, y+, z-, z+
    float albedo[6];     // in [0, 1] per face (used for BM_NUCLEAR_BC_ALBEDO)
    float omega;         // 0 -> 1.35f, in (0, 1.95]
    float wielandt_shift;// in [0, 0.75f] (0 disables Wielandt shift)
    float tol;           // 0 -> 1e-6f, >= 0
    uint32_t threads;    // 0 = auto, <= BM_NUCLEAR_MAX_THREADS
    uint32_t flags;      // bitmask of BM_NUCLEAR_DIFF_FLAG_*
} bm_nuclear_diff3d_params;

// 2. Batched CRAM-16 Bateman Nuclide Depletion parameters.
// Row-major transition matrices A[b][i * M + j] represent rate j -> i.
typedef struct bm_nuclear_deplete_params {
    uint32_t batch;               // B in [1, 262144]
    uint32_t n_nuclides;          // M in [1, 64]
    bm_nuclear_deplete_mode mode; // BATCH_MAT or FLUX_LIB
    float dt;                     // > 0 (burnup time step, s)
    uint32_t threads;             // 0 = auto, <= BM_NUCLEAR_MAX_THREADS
    uint32_t flags;               // 0 or BM_NUCLEAR_DEPLETE_FLAG_CLAMP_NONNEG
} bm_nuclear_deplete_params;

// 3. Batched Stiff 6-Group Reactor Kinetics parameters.
// y0_in / y_out layout: [B * 8] = (n, C1, C2, C3, C4, C5, C6, T).
// rho_in layout: [B * 4] = (rho_0, rho_ramp, t_ramp, source_s).
typedef struct bm_nuclear_kinetics_params {
    uint32_t batch;      // B in [1, 1048576]
    uint32_t n_steps;    // Nt in [1, 65536]
    float dt;            // > 0 (s)
    float lambda_gen;    // > 0 (prompt generation time Lambda, s)
    float alpha_doppler; // finite (Doppler coefficient, K^-1/2)
    float kappa_power;   // >= 0 (W per n)
    float heat_cap;      // > 0 (m * c_p, J/K)
    float h_cool;        // >= 0 (Newton cooling conductance, W/K)
    float t_ref;         // > 0 (reference fuel temperature T0, K)
    uint32_t threads;    // 0 = auto, <= BM_NUCLEAR_MAX_THREADS
    uint32_t flags;      // 0 or BM_NUCLEAR_KIN_FLAG_INIT_EQUIL
} bm_nuclear_kinetics_params;

// 4. 3D Two-Group Nodal Expansion Method (NEM) parameters.
// Optional adf_in layout: [2][6][Nz][Ny][Nx] (faces x-, x+, y-, y+, z-, z+).
// keff_fq_out layout: [4] = (keff, F_q peaking factor, balance_rel_err, iters).
typedef struct bm_nuclear_nem3d_params {
    uint32_t nx;           // [4, 128]
    uint32_t ny;           // [4, 128]
    uint32_t nz;           // [4, 128], nx * ny * nz <= 524288
    uint32_t n_cycles;     // [1, 128]
    uint32_t n_cmfd_outer; // 0 -> 6, <= 64
    uint32_t n_cmfd_inner; // 0 -> 4, <= 32
    float hx;              // > 0 (cm)
    float hy;              // > 0 (cm)
    float hz;              // > 0 (cm)
    uint32_t bc_type[6];   // bm_nuclear_bc per face
    float albedo[6];       // in [0, 1] per face
    float chi1;            // >= 0 (0 with chi2 == 0 -> chi1 = 1.0f)
    float chi2;            // >= 0
    float omega;           // 0 -> 1.30f, in (0, 1.90]
    float tol;             // 0 -> 1e-6f, >= 0
    uint32_t threads;      // 0 = auto, <= BM_NUCLEAR_MAX_THREADS
    uint32_t flags;        // 0 or BM_NUCLEAR_NEM_FLAG_FIXED_ITERS
} bm_nuclear_nem3d_params;

// 5. Batched Thermal-Hydraulic Subchannel & 5-Ring Fuel Conduction parameters.
// chan_in layout: [B * 4] = (m_dot, h_in, p_in, q_mult).
// t_fuel_out layout: [B * Nz * 5] = (T_centerline, T_r1, T_r2, T_r3, T_r4).
// chan_summary_out layout: [B * 4] = (h_exit, total_dp, min_dnbr, max_t_cl).
// Zero fields use standard 15.5 MPa PWR water / UO2-Zircaloy defaults where
// noted.
typedef struct bm_nuclear_subchannel_params {
    uint32_t batch;      // B in [1, 262144]
    uint32_t nz;         // Nz in [1, 1024]
    float dz;            // > 0 (m)
    float a_flow;        // > 0 (m^2)
    float d_hyd;         // > 0 (m)
    float r_fuel;        // > 0 (m)
    float t_gap;         // >= 0 (m)
    float t_clad;        // > 0 (m)
    float h_f;           // 0 -> 1.630e6f (J/kg)
    float h_fg;          // 0 -> 9.660e5f (J/kg)
    float t_sat;         // 0 -> 617.95f (K)
    float cp_l;          // 0 -> 8850.0f (J/(kg*K))
    float rho_f;         // 0 -> 594.4f (kg/m^3)
    float rho_g;         // 0 -> 101.9f (kg/m^3), must be < rho_f
    float mu_f;          // 0 -> 6.80e-5f (Pa*s)
    float mu_g;          // 0 -> 2.31e-5f (Pa*s)
    float k_l;           // 0 -> 0.459f (W/(m*K))
    float pr_l;          // 0 -> 1.31f
    float beta_l;        // >= 0 (K^-1, thermal expansion in subcooled liquid)
    float c0_drift;      // 0 -> 1.13f, >= 1.0f
    float v_gj;          // >= 0 (m/s, vapor drift velocity)
    float f_rough;       // >= 0 (relative wall roughness eps / D_h)
    float gravity;       // >= 0 (m/s^2)
    float k_fuel0;       // 0 -> 3.0f (W/(m*K))
    float k_fuel_t;      // >= 0 (K^-1, k_f(T) = k_fuel0 / (1 + k_fuel_t*(T-Tref)))
    float h_gap;         // 0 -> 5000.0f (W/(m^2*K))
    float k_clad;        // 0 -> 17.0f (W/(m*K))
    float t_fuel_ref;    // 0 -> 900.0f (K)
    float rho_mod_ref;   // 0 -> 700.0f (kg/m^3)
    float alpha_doppler; // finite (K^-1/2)
    float alpha_mod;     // finite (m^3/kg)
    uint32_t threads;    // 0 = auto, <= BM_NUCLEAR_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_nuclear_subchannel_params;

// 6. 3D Multi-Group Adjoint Importance & First-Order Perturbation parameters.
// kinetics_out layout: [4] = (keff_adj, beta_eff, lambda_eff, adj_rel_res).
typedef struct bm_nuclear_adjoint_params {
    uint32_t nx;         // [4, 256]
    uint32_t ny;         // [4, 256]
    uint32_t nz;         // [4, 256], nx * ny * nz <= 2097152
    uint32_t n_groups;   // G in [1, 8]
    uint32_t n_perturbs; // P in [0, 1024]
    uint32_t max_outer;  // [1, 512]
    uint32_t n_inner;    // 0 -> 4, <= 64
    float dx;            // > 0 (cm)
    float dy;            // > 0 (cm)
    float dz;            // > 0 (cm)
    uint32_t bc_type[6]; // bm_nuclear_bc per face
    float albedo[6];     // in [0, 1] per face
    float keff_fwd;      // >= 0 (0 -> use computed keff_adj)
    float beta_phys;     // >= 0 (physical delayed neutron fraction)
    float omega;         // 0 -> 1.35f, in (0, 1.95]
    float tol;           // 0 -> 1e-6f, >= 0
    uint32_t threads;    // 0 = auto, <= BM_NUCLEAR_MAX_THREADS
    uint32_t flags;      // bitmask of BM_NUCLEAR_DIFF_FLAG_*
} bm_nuclear_adjoint_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback overhead.
typedef struct bm_nuclear_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_nuclear_info;

// ---------------------------------------------------------------------------
// Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_nuclear_diff3d_params_check(const bm_nuclear_diff3d_params *p);
bm_status bm_nuclear_deplete_params_check(const bm_nuclear_deplete_params *p);
bm_status bm_nuclear_kinetics_params_check(const bm_nuclear_kinetics_params *p);
bm_status bm_nuclear_nem3d_params_check(const bm_nuclear_nem3d_params *p);
bm_status
bm_nuclear_subchannel_params_check(const bm_nuclear_subchannel_params *p);
bm_status bm_nuclear_adjoint_params_check(const bm_nuclear_adjoint_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_nuclear_diff3d_f32(
    const float *d_in, const float *sigma_r_in, const float *nu_sigma_f_in,
    const float *sigma_s_in, const float *chi_in, const float *phi_init,
    float *phi_out, float *power_out, float *keff_out, float *res_out,
    const bm_nuclear_diff3d_params *params, bm_nuclear_info *info);

bm_status bm_cpu_nuclear_deplete_f32(
    const float *n0_in, const float *a_in, const float *a_xs_in,
    const float *flux_in, float *n_out, float *total_atoms_out,
    const bm_nuclear_deplete_params *params, bm_nuclear_info *info);

bm_status bm_cpu_nuclear_kinetics_f32(
    const float *y0_in, const float *beta_in, const float *lambda_in,
    const float *rho_in, const float *rho_tab_in, float *y_out,
    float *peak_n_out, float *energy_out, float *trace_n_out,
    const bm_nuclear_kinetics_params *params, bm_nuclear_info *info);

bm_status bm_cpu_nuclear_nem3d_f32(
    const float *d_in, const float *sigma_r_in, const float *nu_sigma_f_in,
    const float *sigma_s12_in, const float *sigma_s21_in, const float *adf_in,
    float *phi_out, float *jx_out, float *jy_out, float *jz_out,
    float *power_out, float *keff_fq_out,
    const bm_nuclear_nem3d_params *params, bm_nuclear_info *info);

bm_status bm_cpu_nuclear_subchannel_f32(
    const float *q_lin_in, const float *chan_in, float *h_out, float *p_out,
    float *void_out, float *t_fuel_out, float *dnbr_out, float *feedback_out,
    float *chan_summary_out, const bm_nuclear_subchannel_params *params,
    bm_nuclear_info *info);

bm_status bm_cpu_nuclear_adjoint_f32(
    const float *d_in, const float *sigma_r_in, const float *nu_sigma_f_in,
    const float *sigma_s_in, const float *chi_in, const float *chi_d_in,
    const float *inv_v_in, const float *phi_fwd_in, const float *d_sr_in,
    const float *d_nsf_in, const float *d_diff_in, const float *d_scat_in,
    float *phi_adj_out, float *drho_out, float *kinetics_out,
    const bm_nuclear_adjoint_params *params, bm_nuclear_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_nuclear bm_gpu_nuclear;

bm_status bm_gpu_nuclear_create(void *device, void *queue,
                                bm_nuclear_mode mode, bm_gpu_nuclear **out,
                                char *message, size_t message_size);
void bm_gpu_nuclear_free(bm_gpu_nuclear *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_NUCLEAR_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_nuclear_set_split(bm_gpu_nuclear *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every slot, guarded against 32-bit offset
// wraparound). Pre-allocate ALL scratch (UINT32_MAX per-buffer, 4 GiB total)
// and validate ALL bounds, device matches, full M x M and M x N overlaps, and
// exact PSO threadgroup / simdgroup limits BEFORE opening any compute encoder
// on cb. Recycle scratch via a per-slot MTLSharedEvent pool with zero
// completion handlers.
//
// Optional summary buffer (BM_NUCLEAR_SUMMARY_WORDS 32-bit words = 32 bytes):
//   words[0..2] (float):    operation metrics (total / RMS / peak)
//   words[3]    (float):    status code: 0.0f = BM_OK,
//                           1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4]    (uint32_t): exact processed item count
//   words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//   words[6]    (uint32_t): max iterations used
//   words[7]    (uint32_t): auxiliary count

bm_status bm_gpu_nuclear_diff3d_f32_encode(
    bm_gpu_nuclear *ctx, void *cb, bm_nuclear_buf d_in,
    bm_nuclear_buf sigma_r_in, bm_nuclear_buf nu_sigma_f_in,
    bm_nuclear_buf sigma_s_in, bm_nuclear_buf chi_in, bm_nuclear_buf phi_init,
    bm_nuclear_buf phi_out, bm_nuclear_buf power_out, bm_nuclear_buf keff_out,
    bm_nuclear_buf res_out, bm_nuclear_buf summary,
    const bm_nuclear_diff3d_params *params);

bm_status bm_gpu_nuclear_deplete_f32_encode(
    bm_gpu_nuclear *ctx, void *cb, bm_nuclear_buf n0_in, bm_nuclear_buf a_in,
    bm_nuclear_buf a_xs_in, bm_nuclear_buf flux_in, bm_nuclear_buf n_out,
    bm_nuclear_buf total_atoms_out, bm_nuclear_buf summary,
    const bm_nuclear_deplete_params *params);

bm_status bm_gpu_nuclear_kinetics_f32_encode(
    bm_gpu_nuclear *ctx, void *cb, bm_nuclear_buf y0_in, bm_nuclear_buf beta_in,
    bm_nuclear_buf lambda_in, bm_nuclear_buf rho_in, bm_nuclear_buf rho_tab_in,
    bm_nuclear_buf y_out, bm_nuclear_buf peak_n_out, bm_nuclear_buf energy_out,
    bm_nuclear_buf trace_n_out, bm_nuclear_buf summary,
    const bm_nuclear_kinetics_params *params);

bm_status bm_gpu_nuclear_nem3d_f32_encode(
    bm_gpu_nuclear *ctx, void *cb, bm_nuclear_buf d_in,
    bm_nuclear_buf sigma_r_in, bm_nuclear_buf nu_sigma_f_in,
    bm_nuclear_buf sigma_s12_in, bm_nuclear_buf sigma_s21_in,
    bm_nuclear_buf adf_in, bm_nuclear_buf phi_out, bm_nuclear_buf jx_out,
    bm_nuclear_buf jy_out, bm_nuclear_buf jz_out, bm_nuclear_buf power_out,
    bm_nuclear_buf keff_fq_out, bm_nuclear_buf summary,
    const bm_nuclear_nem3d_params *params);

bm_status bm_gpu_nuclear_subchannel_f32_encode(
    bm_gpu_nuclear *ctx, void *cb, bm_nuclear_buf q_lin_in,
    bm_nuclear_buf chan_in, bm_nuclear_buf h_out, bm_nuclear_buf p_out,
    bm_nuclear_buf void_out, bm_nuclear_buf t_fuel_out, bm_nuclear_buf dnbr_out,
    bm_nuclear_buf feedback_out, bm_nuclear_buf chan_summary_out,
    bm_nuclear_buf summary, const bm_nuclear_subchannel_params *params);

bm_status bm_gpu_nuclear_adjoint_f32_encode(
    bm_gpu_nuclear *ctx, void *cb, bm_nuclear_buf d_in,
    bm_nuclear_buf sigma_r_in, bm_nuclear_buf nu_sigma_f_in,
    bm_nuclear_buf sigma_s_in, bm_nuclear_buf chi_in, bm_nuclear_buf chi_d_in,
    bm_nuclear_buf inv_v_in, bm_nuclear_buf phi_fwd_in, bm_nuclear_buf d_sr_in,
    bm_nuclear_buf d_nsf_in, bm_nuclear_buf d_diff_in, bm_nuclear_buf d_scat_in,
    bm_nuclear_buf phi_adj_out, bm_nuclear_buf drho_out,
    bm_nuclear_buf kinetics_out, bm_nuclear_buf summary,
    const bm_nuclear_adjoint_params *params);

// Synchronous operations honoring ctx's configured bm_nuclear_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_NUCLEAR_CPU and BM_NUCLEAR_HETERO with BM_ERR_ARG;
// accept MTLStorageModePrivate cleanly under BM_NUCLEAR_GPU and
// BM_NUCLEAR_AUTO (routing directly to GPU even for 1-item inputs). Safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_nuclear_diff3d_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf d_in, bm_nuclear_buf sigma_r_in,
    bm_nuclear_buf nu_sigma_f_in, bm_nuclear_buf sigma_s_in,
    bm_nuclear_buf chi_in, bm_nuclear_buf phi_init, bm_nuclear_buf phi_out,
    bm_nuclear_buf power_out, bm_nuclear_buf keff_out, bm_nuclear_buf res_out,
    const bm_nuclear_diff3d_params *params, bm_nuclear_info *info);

bm_status bm_gpu_nuclear_deplete_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf n0_in, bm_nuclear_buf a_in,
    bm_nuclear_buf a_xs_in, bm_nuclear_buf flux_in, bm_nuclear_buf n_out,
    bm_nuclear_buf total_atoms_out, const bm_nuclear_deplete_params *params,
    bm_nuclear_info *info);

bm_status bm_gpu_nuclear_kinetics_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf y0_in, bm_nuclear_buf beta_in,
    bm_nuclear_buf lambda_in, bm_nuclear_buf rho_in, bm_nuclear_buf rho_tab_in,
    bm_nuclear_buf y_out, bm_nuclear_buf peak_n_out, bm_nuclear_buf energy_out,
    bm_nuclear_buf trace_n_out, const bm_nuclear_kinetics_params *params,
    bm_nuclear_info *info);

bm_status bm_gpu_nuclear_nem3d_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf d_in, bm_nuclear_buf sigma_r_in,
    bm_nuclear_buf nu_sigma_f_in, bm_nuclear_buf sigma_s12_in,
    bm_nuclear_buf sigma_s21_in, bm_nuclear_buf adf_in, bm_nuclear_buf phi_out,
    bm_nuclear_buf jx_out, bm_nuclear_buf jy_out, bm_nuclear_buf jz_out,
    bm_nuclear_buf power_out, bm_nuclear_buf keff_fq_out,
    const bm_nuclear_nem3d_params *params, bm_nuclear_info *info);

bm_status bm_gpu_nuclear_subchannel_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf q_lin_in, bm_nuclear_buf chan_in,
    bm_nuclear_buf h_out, bm_nuclear_buf p_out, bm_nuclear_buf void_out,
    bm_nuclear_buf t_fuel_out, bm_nuclear_buf dnbr_out,
    bm_nuclear_buf feedback_out, bm_nuclear_buf chan_summary_out,
    const bm_nuclear_subchannel_params *params, bm_nuclear_info *info);

bm_status bm_gpu_nuclear_adjoint_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf d_in, bm_nuclear_buf sigma_r_in,
    bm_nuclear_buf nu_sigma_f_in, bm_nuclear_buf sigma_s_in,
    bm_nuclear_buf chi_in, bm_nuclear_buf chi_d_in, bm_nuclear_buf inv_v_in,
    bm_nuclear_buf phi_fwd_in, bm_nuclear_buf d_sr_in, bm_nuclear_buf d_nsf_in,
    bm_nuclear_buf d_diff_in, bm_nuclear_buf d_scat_in,
    bm_nuclear_buf phi_adj_out, bm_nuclear_buf drho_out,
    bm_nuclear_buf kinetics_out, const bm_nuclear_adjoint_params *params,
    bm_nuclear_info *info);

#ifdef __cplusplus
}
#endif

#endif
