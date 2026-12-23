// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_BIOMED_H
#define BAREMETAL_BIOMED_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Biomechanics, Cardiac
// Electrophysiology, Hemodynamics, Soft-Tissue HGO, PBPK/PD, Musculoskeletal
// Dynamics, and Pennes Bio-Heat engine across 10-core pure normal-mode ARM64
// NEON CPU (src/cpu_biomed.c), 20-core runtime-compiled Metal GPU
// (src/gpu_biomed.m, MTLMathModeSafe), and zero-copy unified-memory concurrent
// GPU + CPU execution (BM_BIOMED_HETERO), with zero Apple compute framework
// dependencies:
//   1. Single-CB 2D/3D Anisotropic Cardiac Electrophysiology Monodomain PDE
//      (Aliev-Panfilov and Mitchell-Schaeffer ionic models coupled to spatially
//      varying myocardial fiber diffusion D = D_par f f^T + D_perp (I - f f^T),
//      zero-flux Neumann boundaries, Rush-Larsen / RK2 integration, activation
//      times, and APD90 recording).
//   2. Single-CB 1D Nonlinear Arterial Pulse-Wave Hemodynamics & 3-Element RCR
//      Windkessel Outflow (elastic tube law P = P_ext + beta*(sqrt(A)-sqrt(A0)),
//      Poiseuille friction, exact Moens-Korteweg speed c(A), MUSCL-Rusanov
//      finite-volume fluxes, pulsatile inflow, and 3-element Windkessel ODE).
//   3. Whole-Machine Batched 3D Compressible Holzapfel-Gasser-Ogden (HGO)
//      Soft-Tissue Hyperelasticity (two dispersed tension-only collagen fiber
//      families, strain energy Psi, 1st/2nd Piola-Kirchhoff stresses, symmetric
//      Cauchy stress, and symmetric 6x6 Voigt consistent material tangent).
//   4. Whole-Machine Batched 8-Compartment Virtual-Patient Multi-Organ PBPK/PD
//      Pharmacokinetics & Saturable Michaelis-Menten Clearance (arterial,
//      venous, gut, liver, kidney, lung, adipose, rest-of-body + Hill E_max
//      effect compartment integrated via mass-conserving sparse Rosenbrock-2).
//   5. Whole-Machine Batched Musculoskeletal Hill-Type Muscle-Tendon Dynamics
//      & Box-Constrained Quadratic Static Redundancy Optimization (Gaussian
//      force-length, smooth Hill concentric/eccentric force-velocity,
//      exponential passive force, constant-volume pennation, and exact dual
//      semismooth Newton QP solver over a in [0, 1]^M).
//   6. Single-CB 3D Heterogeneous Pennes Bio-Heat Transfer, Vascular Perfusion
//      Shutdown, Arrhenius Thermal Necrosis, and Sapareto-Dewey CEM43 Dose.
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_BIOMED_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_BIOMED_MAX_THREADS 16u
#define BM_BIOMED_MAX_CARDIAC_XY 512u
#define BM_BIOMED_MAX_CARDIAC_Z 256u
#define BM_BIOMED_MAX_CARDIAC_STEPS 10000u
#define BM_BIOMED_MAX_HEMO_CELLS 4096u
#define BM_BIOMED_MAX_HEMO_STEPS 10000u
#define BM_BIOMED_MAX_PBPK_STEPS 16384u
#define BM_BIOMED_MAX_PBPK_DOSES 1024u
#define BM_BIOMED_MAX_MUSCLES 64u
#define BM_BIOMED_MAX_DOFS 16u
#define BM_BIOMED_MAX_MUSCLE_ITERS 128u
#define BM_BIOMED_MAX_BIOHEAT_DIM 256u
#define BM_BIOMED_MAX_BIOHEAT_STEPS 10000u
#define BM_BIOMED_SUMMARY_WORDS 12u

// Execution placement for bm_gpu_biomed.
typedef enum bm_biomed_mode {
    BM_BIOMED_AUTO = 0,
    BM_BIOMED_GPU = 1,
    BM_BIOMED_CPU = 2,
    BM_BIOMED_HETERO = 3
} bm_biomed_mode;

// Cardiac electrophysiology ionic membrane model.
typedef enum bm_biomed_ionic_model {
    BM_BIOMED_IONIC_ALIEV_PANFILOV = 0,
    BM_BIOMED_IONIC_MITCHELL_SCHAEFFER = 1
} bm_biomed_ionic_model;

// Outer boundary condition for 3D Pennes bio-heat transfer.
typedef enum bm_biomed_bioheat_bc {
    BM_BIOMED_BC_NEUMANN = 0,
    BM_BIOMED_BC_DIRICHLET = 1
} bm_biomed_bioheat_bc;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_biomed_buf {
    void *buf;
    size_t off;
} bm_biomed_buf;

// 1. 2D/3D Anisotropic Cardiac Electrophysiology Monodomain PDE parameters.
//    v_in, w_in, v_out, w_out: [nz, ny, nx] (nx fastest).
//    fibers_in (optional, NULL = uniform +x): SoA [3, nz, ny, nx] {fx, fy, fz}.
//    stim_in (optional, NULL = zero): [nz, ny, nx] stimulus current I_stim.
//    act_time_out (optional): [nz, ny, nx] activation time (-1.0f if unexcited).
//    apd90_out (optional): [nz, ny, nx] APD90 duration (0.0f if uncompleted).
typedef struct bm_biomed_cardiac_params {
    uint32_t nx;       // in [4, 512]
    uint32_t ny;       // in [4, 512]
    uint32_t nz;       // in [1, 256] (1 = 2D, >= 2 = 3D)
    uint32_t n_steps;  // in [1, 10000]
    bm_biomed_ionic_model ionic_model;
    float dx;          // grid spacing > 0
    float dy;          // grid spacing > 0
    float dz;          // grid spacing > 0
    float dt;          // time step > 0
    float d_par;       // longitudinal fiber diffusivity >= 0
    float d_perp;      // transverse diffusivity >= 0
    float k_ap;        // Aliev-Panfilov k > 0 (default 8.0)
    float a_ap;        // Aliev-Panfilov threshold a in (0, 1) (default 0.15)
    float eps0;        // Aliev-Panfilov eps_0 >= 0 (default 0.002)
    float mu1;         // Aliev-Panfilov mu_1 >= 0 (default 0.2)
    float mu2;         // Aliev-Panfilov mu_2 > 0 (default 0.3)
    float tau_in;      // Mitchell-Schaeffer tau_in > 0 (default 0.3)
    float tau_out;     // Mitchell-Schaeffer tau_out > 0 (default 6.0)
    float tau_open;    // Mitchell-Schaeffer tau_open > 0 (default 120.0)
    float tau_close;   // Mitchell-Schaeffer tau_close > 0 (default 150.0)
    float v_gate;      // Mitchell-Schaeffer v_gate in (0, 1) (default 0.13)
    float stim_start;  // stimulus onset >= 0
    float stim_end;    // stimulus offset >= stim_start
    float v_act_thresh;// activation crossing threshold in (v_rep, 1.5) (0.5)
    float v_rep_thresh;// repolarization crossing threshold in (0, v_act) (0.1)
    uint32_t threads;  // 0 = auto, <= BM_BIOMED_MAX_THREADS
    uint32_t flags;    // must be 0
} bm_biomed_cardiac_params;

// 2. 1D Nonlinear Arterial Pulse-Wave Hemodynamics & 3-Element Windkessel.
//    vessels_in: [n_vessels, 8] {A0, beta, R1, R2, Cw, P_out, Q_mean, Q_amp}.
//    area_in, flow_in, area_out, flow_out, pressure_out: [n_vessels, n_cells].
//    pw_in (optional, NULL = P_out): [n_vessels] initial Windkessel pressure.
//    qin_wave_in (optional, NULL = parametric systolic pulse): [n_vessels, n_steps].
//    pw_out (optional): [n_vessels] final Windkessel pressure.
//    metrics_out (optional): [n_vessels, 4] {V_init, V_final, V_net_flux, P_out_mean}.
typedef struct bm_biomed_hemodyn_params {
    uint32_t n_vessels; // B >= 1
    uint32_t n_cells;   // in [8, 4096]
    uint32_t n_steps;   // in [1, 10000]
    float dx;           // axial cell length > 0
    float dt;           // time step > 0
    float rho;          // blood mass density > 0 (default 1060.0 kg/m^3)
    float mu;           // blood dynamic viscosity >= 0 (default 0.004 Pa*s)
    float p_ext;        // external tissue pressure (default 0.0 Pa)
    float period;       // cardiac cycle period > 0 (default 0.8 s)
    float t_sys;        // systolic duration in (0, period] (default 0.3 s)
    uint32_t threads;   // 0 = auto, <= BM_BIOMED_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_biomed_hemodyn_params;

// 3. Batched 3D Anisotropic Soft-Tissue HGO Hyperelasticity parameters.
//    Voigt 6-component ordering: (0: xx, 1: yy, 2: zz, 3: xy, 4: xz, 5: yz).
//    f_in:        [n_points, 9] row-major 3x3 deformation gradient F.
//    fibers_in (optional, NULL = global a04, a06): [n_points, 6] {a04, a06}.
//    psi_out:     [n_points] strain energy density Psi.
//    cauchy_out:  [n_points, 6] symmetric Cauchy stress sigma.
//    pk1_out (optional):     [n_points, 9] 1st Piola-Kirchhoff stress P.
//    pk2_out (optional):     [n_points, 6] symmetric 2nd Piola-Kirchhoff stress.
//    tangent_out (optional): [n_points, 36] symmetric 6x6 Voigt tangent C.
typedef struct bm_biomed_hgo_params {
    uint32_t n_points; // N >= 1
    float mu;          // isotropic shear modulus >= 0
    float kappa_bulk;  // volumetric bulk modulus >= 0
    float k1;          // collagen stiffness >= 0
    float k2;          // collagen exponential parameter > 0
    float dispersion;  // fiber dispersion kappa in [0, 1/3]
    float a04[3];      // default family-4 fiber direction (nonzero norm)
    float a06[3];      // default family-6 fiber direction (nonzero norm)
    uint32_t threads;  // 0 = auto, <= BM_BIOMED_MAX_THREADS
    uint32_t flags;    // must be 0
} bm_biomed_hgo_params;

// 4. Batched 8-Compartment Virtual-Patient PBPK/PD & Saturable Clearance.
//    patients_in: [n_patients, 24]
//      [0..6]:   {V_art, V_ven, V_liv, V_kid, V_lun, V_adi, V_rob} (> 0)
//      [7..10]:  {Q_liv, Q_kid, Q_adi, Q_rob} (>= 0)
//      [11..15]: {Kp_liv, Kp_kid, Kp_lun, Kp_adi, Kp_rob} (> 0)
//      [16..19]: {ka, cl_lin, vmax, km} (ka,cl_lin,vmax >= 0; km > 0)
//      [20..23]: {cl_ren, ke0, ec50, hill_gamma} (cl_ren,ke0 >= 0; ec50,gamma > 0)
//    doses_in: [n_patients, 4] {iv_bolus, oral_dose, iv_rate, e_max} (>= 0).
//    init_state_in (optional, NULL = zero): [n_patients, 9] {A0..A7, Ce0} (>= 0).
//    state_out: [n_patients, 10]
//      {C_art, C_ven, A_gut, C_liv, C_kid, C_lun, C_adi, C_rob, C_e, A_cleared}.
//    pk_metrics_out: [n_patients, 8]
//      {C_art_max, t_max, AUC_art, E_final, E_peak, A_body_end, A_cl_end, A_dosed}.
//    c_art_traj_out (optional): [n_patients, n_steps] arterial C_art(t).
//    effect_traj_out (optional): [n_patients, n_steps] Hill PD effect E(t).
typedef struct bm_biomed_pbpk_params {
    uint32_t n_patients; // B >= 1
    uint32_t n_steps;    // in [1, 16384]
    uint32_t n_doses;    // number of periodic bolus doses in [1, 1024]
    float dt;            // step size > 0
    float dose_interval; // interval between repeated bolus doses > 0
    float e0;            // baseline pharmacodynamic effect E_0
    uint32_t threads;    // 0 = auto, <= BM_BIOMED_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_biomed_pbpk_params;

// 5. Batched Musculoskeletal Hill Muscle-Tendon Dynamics & Redundancy QP.
//    muscles_in: [n_muscles, 8]
//      {F0_max, l_opt, v_max, alpha0, w_fl, f_ecc, k_pe, eps_0m}.
//    weights_in (optional, NULL = 1.0): [n_muscles] effort weights w_m > 0.
//    kin_in:         [n_frames, n_muscles, 2] {l_m (> 0), v_m}.
//    moment_arms_in: [n_frames, n_dofs, n_muscles] row-major R_b.
//    torques_in:     [n_frames, n_dofs] target joint torques tau_b.
//    act_out:        [n_frames, n_muscles] optimal activations a in [0, 1].
//    forces_out:     [n_frames, n_muscles] total tendon forces F_m.
//    curves_out (optional):   [n_frames, n_muscles, 4] {f_L, f_V, f_PE, cos_a}.
//    residual_out (optional): [n_frames] torque residual ||R F - tau||_2.
typedef struct bm_biomed_muscle_params {
    uint32_t n_frames;  // B >= 1
    uint32_t n_muscles; // M in [2, 64]
    uint32_t n_dofs;    // D in [1, 16], D <= M
    uint32_t max_iters; // dual Newton iterations in [1, 128] (default 32)
    float hill_af;      // Hill concentric shape constant > 0 (default 0.25)
    float tol;          // KKT torque residual tolerance > 0 (default 1e-5)
    float reserve_reg;  // optional dual regularization >= 0 (default 0.0)
    uint32_t threads;   // 0 = auto, <= BM_BIOMED_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_biomed_muscle_params;

// 6. 3D Pennes Bio-Heat Transfer, Vascular Perfusion & Arrhenius/CEM43 Dose.
//    temp_in, temp_out, damage_out: [nz, ny, nx] (nx fastest).
//    k_in (optional, NULL = k_uniform):       [nz, ny, nx] conductivity > 0.
//    omega_in (optional, NULL = omega_b0):    [nz, ny, nx] perfusion >= 0.
//    q_ext_in (optional, NULL = 0.0):         [nz, ny, nx] external SAR heat.
//    damage_in (optional, NULL = 0.0):        [nz, ny, nx] initial Omega >= 0.
//    cem43_out (optional):                    [nz, ny, nx] CEM43 dose (min).
typedef struct bm_biomed_bioheat_params {
    uint32_t nx;       // in [4, 256]
    uint32_t ny;       // in [4, 256]
    uint32_t nz;       // in [4, 256]
    uint32_t n_steps;  // in [1, 10000]
    bm_biomed_bioheat_bc bc;
    float dx;          // voxel spacing > 0
    float dy;          // voxel spacing > 0
    float dz;          // voxel spacing > 0
    float dt;          // time step > 0
    float rho_c;       // tissue volumetric heat capacity rho*c > 0
    float rho_b_cb;    // blood volumetric heat capacity rho_b*c_b > 0
    float t_arterial;  // arterial blood temperature T_a (default 37.0 C)
    float q_met;       // baseline metabolic heat generation Q_met
    float k_uniform;   // fallback thermal conductivity k > 0 (default 0.5 W/mK)
    float omega_b0;    // fallback blood perfusion omega_b >= 0 (default 0.005/s)
    float stasis_beta; // vascular stasis decay exp(-beta*Omega) >= 0 (default 1.0)
    float arrh_a;      // Arrhenius frequency factor A >= 0
    float arrh_ea;     // Arrhenius activation energy E_a >= 0 (J/mol)
    float gas_r;       // universal gas constant R > 0 (default 8.3144626)
    float temp_kelvin_offset; // Kelvin offset (273.15 for C, 0.0 for K)
    uint32_t threads;  // 0 = auto, <= BM_BIOMED_MAX_THREADS
    uint32_t flags;    // must be 0
} bm_biomed_bioheat_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback and extra reduction passes.
typedef struct bm_biomed_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_biomed_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_biomed_cardiac_params bm_biomed_cardiac_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dx,
    float dt);

bm_biomed_hemodyn_params bm_biomed_hemodyn_params_default(
    uint32_t n_vessels, uint32_t n_cells, uint32_t n_steps, float dx, float dt);

bm_biomed_hgo_params bm_biomed_hgo_params_default(uint32_t n_points);

bm_biomed_pbpk_params bm_biomed_pbpk_params_default(
    uint32_t n_patients, uint32_t n_steps, float dt);

bm_biomed_muscle_params bm_biomed_muscle_params_default(
    uint32_t n_frames, uint32_t n_muscles, uint32_t n_dofs);

bm_biomed_bioheat_params bm_biomed_bioheat_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dx,
    float dt);

bm_status bm_biomed_cardiac_params_check(const bm_biomed_cardiac_params *p);
bm_status bm_biomed_hemodyn_params_check(const bm_biomed_hemodyn_params *p);
bm_status bm_biomed_hgo_params_check(const bm_biomed_hgo_params *p);
bm_status bm_biomed_pbpk_params_check(const bm_biomed_pbpk_params *p);
bm_status bm_biomed_muscle_params_check(const bm_biomed_muscle_params *p);
bm_status bm_biomed_bioheat_params_check(const bm_biomed_bioheat_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_biomed_cardiac_f32(
    const float *v_in, const float *w_in, const float *fibers_in,
    const float *stim_in, float *v_out, float *w_out, float *act_time_out,
    float *apd90_out, const bm_biomed_cardiac_params *params,
    bm_biomed_info *info);

bm_status bm_cpu_biomed_hemodyn_f32(
    const float *vessels_in, const float *area_in, const float *flow_in,
    const float *pw_in, const float *qin_wave_in, float *area_out,
    float *flow_out, float *pressure_out, float *pw_out, float *metrics_out,
    const bm_biomed_hemodyn_params *params, bm_biomed_info *info);

bm_status bm_cpu_biomed_hgo_f32(
    const float *f_in, const float *fibers_in, float *psi_out,
    float *cauchy_out, float *pk1_out, float *pk2_out, float *tangent_out,
    const bm_biomed_hgo_params *params, bm_biomed_info *info);

bm_status bm_cpu_biomed_pbpk_f32(
    const float *patients_in, const float *doses_in, const float *init_state_in,
    float *state_out, float *pk_metrics_out, float *c_art_traj_out,
    float *effect_traj_out, const bm_biomed_pbpk_params *params,
    bm_biomed_info *info);

bm_status bm_cpu_biomed_muscle_f32(
    const float *muscles_in, const float *weights_in, const float *kin_in,
    const float *moment_arms_in, const float *torques_in, float *act_out,
    float *forces_out, float *curves_out, float *residual_out,
    const bm_biomed_muscle_params *params, bm_biomed_info *info);

bm_status bm_cpu_biomed_bioheat_f32(
    const float *temp_in, const float *k_in, const float *omega_in,
    const float *q_ext_in, const float *damage_in, float *temp_out,
    float *damage_out, float *cem43_out,
    const bm_biomed_bioheat_params *params, bm_biomed_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Biomed Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_biomed bm_gpu_biomed;

bm_status bm_gpu_biomed_create(void *device, void *queue, bm_biomed_mode mode,
                               bm_gpu_biomed **out, char *message,
                               size_t message_size);
void bm_gpu_biomed_free(bm_gpu_biomed *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_BIOMED_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f.
bm_status bm_gpu_biomed_set_split(bm_gpu_biomed *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// overlaps, PSO invariants, and pre-allocate ALL scratch buffers BEFORE
// opening a compute encoder.

bm_status bm_gpu_biomed_cardiac_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf v_in, bm_biomed_buf w_in,
    bm_biomed_buf fibers_in, bm_biomed_buf stim_in, bm_biomed_buf v_out,
    bm_biomed_buf w_out, bm_biomed_buf act_time_out, bm_biomed_buf apd90_out,
    bm_biomed_buf summary, const bm_biomed_cardiac_params *params);

bm_status bm_gpu_biomed_hemodyn_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf vessels_in,
    bm_biomed_buf area_in, bm_biomed_buf flow_in, bm_biomed_buf pw_in,
    bm_biomed_buf qin_wave_in, bm_biomed_buf area_out, bm_biomed_buf flow_out,
    bm_biomed_buf pressure_out, bm_biomed_buf pw_out, bm_biomed_buf metrics_out,
    bm_biomed_buf summary, const bm_biomed_hemodyn_params *params);

bm_status bm_gpu_biomed_hgo_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf f_in, bm_biomed_buf fibers_in,
    bm_biomed_buf psi_out, bm_biomed_buf cauchy_out, bm_biomed_buf pk1_out,
    bm_biomed_buf pk2_out, bm_biomed_buf tangent_out, bm_biomed_buf summary,
    const bm_biomed_hgo_params *params);

bm_status bm_gpu_biomed_pbpk_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf patients_in,
    bm_biomed_buf doses_in, bm_biomed_buf init_state_in,
    bm_biomed_buf state_out, bm_biomed_buf pk_metrics_out,
    bm_biomed_buf c_art_traj_out, bm_biomed_buf effect_traj_out,
    bm_biomed_buf summary, const bm_biomed_pbpk_params *params);

bm_status bm_gpu_biomed_muscle_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf muscles_in,
    bm_biomed_buf weights_in, bm_biomed_buf kin_in,
    bm_biomed_buf moment_arms_in, bm_biomed_buf torques_in,
    bm_biomed_buf act_out, bm_biomed_buf forces_out, bm_biomed_buf curves_out,
    bm_biomed_buf residual_out, bm_biomed_buf summary,
    const bm_biomed_muscle_params *params);

bm_status bm_gpu_biomed_bioheat_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf temp_in, bm_biomed_buf k_in,
    bm_biomed_buf omega_in, bm_biomed_buf q_ext_in, bm_biomed_buf damage_in,
    bm_biomed_buf temp_out, bm_biomed_buf damage_out, bm_biomed_buf cem43_out,
    bm_biomed_buf summary, const bm_biomed_bioheat_params *params);

// Synchronous operations honoring ctx's configured bm_biomed_mode. Strictly
// reject MTLStorageModePrivate on EVERY active buffer slot under CPU and
// HETERO modes with BM_ERR_ARG; accept private buffers under GPU and AUTO.

bm_status bm_gpu_biomed_cardiac_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf v_in, bm_biomed_buf w_in,
    bm_biomed_buf fibers_in, bm_biomed_buf stim_in, bm_biomed_buf v_out,
    bm_biomed_buf w_out, bm_biomed_buf act_time_out, bm_biomed_buf apd90_out,
    const bm_biomed_cardiac_params *params, bm_biomed_info *info);

bm_status bm_gpu_biomed_hemodyn_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf vessels_in, bm_biomed_buf area_in,
    bm_biomed_buf flow_in, bm_biomed_buf pw_in, bm_biomed_buf qin_wave_in,
    bm_biomed_buf area_out, bm_biomed_buf flow_out, bm_biomed_buf pressure_out,
    bm_biomed_buf pw_out, bm_biomed_buf metrics_out,
    const bm_biomed_hemodyn_params *params, bm_biomed_info *info);

bm_status bm_gpu_biomed_hgo_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf f_in, bm_biomed_buf fibers_in,
    bm_biomed_buf psi_out, bm_biomed_buf cauchy_out, bm_biomed_buf pk1_out,
    bm_biomed_buf pk2_out, bm_biomed_buf tangent_out,
    const bm_biomed_hgo_params *params, bm_biomed_info *info);

bm_status bm_gpu_biomed_pbpk_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf patients_in, bm_biomed_buf doses_in,
    bm_biomed_buf init_state_in, bm_biomed_buf state_out,
    bm_biomed_buf pk_metrics_out, bm_biomed_buf c_art_traj_out,
    bm_biomed_buf effect_traj_out, const bm_biomed_pbpk_params *params,
    bm_biomed_info *info);

bm_status bm_gpu_biomed_muscle_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf muscles_in, bm_biomed_buf weights_in,
    bm_biomed_buf kin_in, bm_biomed_buf moment_arms_in,
    bm_biomed_buf torques_in, bm_biomed_buf act_out, bm_biomed_buf forces_out,
    bm_biomed_buf curves_out, bm_biomed_buf residual_out,
    const bm_biomed_muscle_params *params, bm_biomed_info *info);

bm_status bm_gpu_biomed_bioheat_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf temp_in, bm_biomed_buf k_in,
    bm_biomed_buf omega_in, bm_biomed_buf q_ext_in, bm_biomed_buf damage_in,
    bm_biomed_buf temp_out, bm_biomed_buf damage_out, bm_biomed_buf cem43_out,
    const bm_biomed_bioheat_params *params, bm_biomed_info *info);

#ifdef __cplusplus
}
#endif

#endif
