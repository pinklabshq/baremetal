// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_POLYMER_H
#define BAREMETAL_POLYMER_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Polymer Physics, Soft Matter &
// Viscoelastic Rheology engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_polymer.c), 20-core runtime-compiled Metal GPU (src/gpu_polymer.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (BM_POLYMER_HETERO), with zero Apple compute framework
// dependencies:
//   1. Batched Kremer-Grest Coarse-Grained Bead-Spring Polymer MD Engine
//      (FENE + optional harmonic bonds, periodic cell-list WCA excluded
//      volume, Kratky-Porod 3-bead bending stiffness, and Velocity-Verlet /
//      BAOAB Langevin thermostat with bit-identical Philox4x32-10 noise).
//   2. Single-CB 2D/3D Self-Consistent Field Theory (SCFT) AB-Diblock
//      Copolymer Microphase Self-Assembly Engine (custom Apple-free Radix-4/2
//      pseudo-spectral Baker-Campbell-Hausdorff operator splitting, exact
//      Simpson-rule densities, adjoint symmetry, and Anderson acceleration).
//   3. Batched Multicomponent Flory-Huggins Polymer Blend & Solution Phase-
//      Equilibrium Engine (free-energy density, exact chemical potentials,
//      osmotic pressure, reduced Hessian minimum eigenvalue spinodal, and
//      damped Newton two-phase binodal coexistence).
//   4. Batched Rouse, Pre-Averaged Oseen-Tensor Zimm & Doi-Edwards /
//      Likhtman-McLeish Entangled Tube Linear Viscoelasticity Engine
//      (G(t), G'(omega), G''(omega), |eta*(omega)|, eta_0, J_e^0).
//   5. Batched Semiflexible Worm-Like Chain (Marko-Siggia & Bouchiat 7th-
//      order extensible eWLC) & Inverse-Langevin FJC Force-Extension Engine
//      with Odijk-Skolnick-Fixman Persistence & Manning Condensation.
//   6. Batched Nonlinear Viscoelastic Polymer Melt Constitutive ODE Integrator
//      (Oldroyd-B, Giesekus, FENE-P & Rolie-Poly) via exact Fattal-Kupferman
//      Log-Conformation SPD Evolution (Psi = ln A) at arbitrarily high Wi.
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_POLYMER_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_POLYMER_MAX_THREADS 16u
#define BM_POLYMER_SUMMARY_WORDS 12u

#define BM_POLYMER_MIN_BEADS 2u
#define BM_POLYMER_MAX_BEADS 2048u
#define BM_POLYMER_MAX_MD_STEPS 4096u

#define BM_POLYMER_MIN_SCFT_N 8u
#define BM_POLYMER_MAX_SCFT_N 512u
#define BM_POLYMER_MAX_SCFT_NZ 64u
#define BM_POLYMER_MIN_SCFT_NS 4u
#define BM_POLYMER_MAX_SCFT_NS 512u
#define BM_POLYMER_MAX_SCFT_ITERS 1024u
#define BM_POLYMER_MAX_SCFT_ANDERSON 8u

#define BM_POLYMER_MIN_FLORY_COMP 2u
#define BM_POLYMER_MAX_FLORY_COMP 16u
#define BM_POLYMER_MAX_FLORY_ITERS 256u

#define BM_POLYMER_MAX_RHEO_FREQS 8192u
#define BM_POLYMER_MAX_RHEO_MODES 1024u

#define BM_POLYMER_MAX_CONST_STEPS 16384u

// Execution placement for bm_gpu_polymer.
typedef enum bm_polymer_mode {
    BM_POLYMER_AUTO = 0,
    BM_POLYMER_GPU = 1,
    BM_POLYMER_CPU = 2,
    BM_POLYMER_HETERO = 3
} bm_polymer_mode;

// Rheology constitutive spectrum models encoded in samples_in[s * 8 + 0].
typedef enum bm_polymer_rheo_model {
    BM_POLYMER_RHEO_ROUSE = 0,
    BM_POLYMER_RHEO_ZIMM = 1,
    BM_POLYMER_RHEO_TUBE = 2
} bm_polymer_rheo_model;

// Single-molecule force-extension models.
typedef enum bm_polymer_wlc_model {
    BM_POLYMER_WLC_MARKO_SIGGIA = 0,
    BM_POLYMER_WLC_BOUCHIAT_EWLC = 1,
    BM_POLYMER_WLC_FJC = 2
} bm_polymer_wlc_model;

// Nonlinear viscoelastic melt constitutive models encoded in mat_in[t * 8 + 0].
typedef enum bm_polymer_const_model {
    BM_POLYMER_CONST_OLDROYD_B = 0,
    BM_POLYMER_CONST_GIESEKUS = 1,
    BM_POLYMER_CONST_FENEP = 2,
    BM_POLYMER_CONST_ROLIE_POLY = 3
} bm_polymer_const_model;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_polymer_buf {
    void *buf;
    size_t off;
} bm_polymer_buf;

// 1. Batched Kremer-Grest Coarse-Grained Bead-Spring Polymer MD Engine.
//    pos_in:     [n_chains, n_beads, 3] float unwrapped initial positions.
//    vel_in:     [n_chains, n_beads, 3] float initial velocities.
//    pos_out:    [n_chains, n_beads, 3] float final unwrapped positions.
//    vel_out:    [n_chains, n_beads, 3] float final velocities.
//    obs_out:    [n_chains, 8] float per-chain observables:
//                  0: R_e^2 = ||r_{N-1} - r_0||^2
//                  1: R_g^2 = (1/N) sum_i ||r_i - r_cm||^2
//                  2: T_kin = 2 K / (3 N)
//                  3: U_pot (total potential energy: FENE + harm + WCA + bend)
//                  4: E_tot = K + U_pot
//                  5: P_vir = (2 K + tr(W)) / (3 V_eff)
//                  6: S_xy  = (sum m vx vy + W_xy) / V_eff
//                  7: U_bond (FENE + harmonic + bending potential energy)
//    stress_out (optional): [n_chains, 6] float symmetric stress tensor
//                           {S_xx, S_yy, S_zz, S_xy, S_xz, S_yz}.
typedef struct bm_polymer_beadspring_params {
    uint32_t n_chains;  // B >= 1
    uint32_t n_beads;   // N in [2, BM_POLYMER_MAX_BEADS]
    uint32_t n_steps;   // steps in [0, BM_POLYMER_MAX_MD_STEPS]
    float dt;           // timestep > 0
    float mass;         // bead mass > 0
    float k_fene;       // FENE spring stiffness >= 0 (0 disables FENE)
    float r0_fene;      // FENE max bond extension > 0 when k_fene > 0
    float k_harm;       // optional harmonic bond stiffness >= 0
    float r0_harm;      // optional harmonic bond rest length >= 0
    float eps_wca;      // WCA Lennard-Jones epsilon >= 0 (0 disables WCA)
    float sigma_wca;    // WCA diameter > 0 when eps_wca > 0
    float kappa_bend;   // Kratky-Porod 3-bead bending stiffness >= 0
    float gamma_lang;   // Langevin friction >= 0 (0 = exact Velocity-Verlet)
    float temp_kbt;     // thermal energy k_B T >= 0
    float box_len;      // periodic cubic box length >= 0 (0 = free space)
    uint64_t seed;      // 64-bit Philox4x32-10 thermostat key
    uint32_t threads;   // 0 = auto, <= BM_POLYMER_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_polymer_beadspring_params;

// 2. Single-CB 2D/3D Self-Consistent Field Theory (SCFT) AB-Diblock Copolymer.
//    wa_in, wb_in:         [nz, ny, nx] float initial chemical potentials.
//    wa_out, wb_out:       [nz, ny, nx] float updated chemical potentials.
//    phi_a_out, phi_b_out: [nz, ny, nx] float equilibrium volume fractions.
//    metrics_out (optional): [8] float:
//                  0: Q (single-chain partition function)
//                  1: F (free energy per chain in k_B T)
//                  2: max_incomp_err = max_r |phi_A + phi_B - 1|
//                  3: rms_saddle_err = rms(d_+, d_-)
//                  4: mean_phi_a = (1/V) int phi_A dV
//                  5: mean_phi_b = (1/V) int phi_B dV
//                  6: max_adjoint_err = max_k |Q_k - Q| / Q
//                  7: F_hom = chi_n * f_a * (1 - f_a)
typedef struct bm_polymer_scft_params {
    uint32_t nx;         // power of 2 in [8, 512]
    uint32_t ny;         // power of 2 in [8, 512]
    uint32_t nz;         // power of 2 in [1, 64] (1 = 2D)
    uint32_t n_s;        // even integer in [4, 512]
    uint32_t n_iters;    // saddle-point iterations in [1, 1024]
    uint32_t anderson_m; // Anderson history depth in [0, 8] (0 = Picard)
    float f_a;           // A-block volume fraction in (0, 1)
    float chi_n;         // Flory-Huggins segregation chi*N >= 0
    float rg2;           // diffusion coefficient b^2 N / 6 > 0
    float lx;            // box length along x > 0
    float ly;            // box length along y > 0
    float lz;            // box length along z > 0 (ignored when nz == 1)
    float mix_plus;      // pressure-field mixing parameter > 0
    float mix_minus;     // exchange-field mixing parameter in (0, 1]
    float tol;           // convergence tolerance >= 0 (0 runs all n_iters)
    uint32_t threads;    // 0 = auto, <= BM_POLYMER_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_polymer_scft_params;

// 3. Batched Multicomponent Flory-Huggins Phase-Equilibrium Engine.
//    phi_in:     [n_batches, n_comp] float feed volume fractions (> 0, sum=1).
//    n_chain_in: [n_batches, n_comp] float chain lengths N_i > 0.
//    chi_in:     [n_batches, n_comp, n_comp] float symmetric chi_{ij} (diag=0).
//    thermo_out: [n_batches, 6] float:
//                  0: f_1phase (homogeneous free-energy density)
//                  1: pi_osm (osmotic pressure -mu_{M-1} / N_{M-1})
//                  2: lambda_min (minimum eigenvalue of reduced Hessian H)
//                  3: f_2phase (equilibrium free-energy density <= f_1phase)
//                  4: theta_alpha (phase-alpha volume fraction in [0, 1])
//                  5: is_two_phase (1.0f if phase-separated, 0.0f otherwise)
//    mu_out:     [n_batches, n_comp] float per-segment chemical potentials
//                mu_i / N_i evaluated at phi_in.
//    phi_alpha_out (optional): [n_batches, n_comp] float phase-alpha fractions.
//    phi_beta_out  (optional): [n_batches, n_comp] float phase-beta fractions.
//    hess_out      (optional): [n_batches, (n_comp - 1) * (n_comp - 1)] float
//                              reduced simplex Hessian H = grad^2 f_red.
typedef struct bm_polymer_flory_params {
    uint32_t n_batches; // B >= 1
    uint32_t n_comp;    // M in [2, BM_POLYMER_MAX_FLORY_COMP]
    uint32_t max_iters; // Newton coexistence iterations in [1, 256]
    float tol;          // chemical-potential coexistence tolerance > 0
    uint32_t threads;   // 0 = auto, <= BM_POLYMER_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_polymer_flory_params;

// 4. Batched Rouse, Zimm & Doi-Edwards / Likhtman-McLeish Linear Rheology.
//    samples_in: [n_samples, 8] float per sample:
//                  0: model (0 = ROUSE, 1 = ZIMM, 2 = TUBE)
//                  1: g0 (Rouse/Zimm rho*R*T/M or Tube plateau G_e > 0)
//                  2: tau1 (Rouse tau_R, Zimm tau_Z, or Tube tau_d > 0)
//                  3: param_a (Zimm draining h* >= 0, or Tube entanglements Z >= 0)
//                  4: param_b (Zimm Flory nu in [0.5, 0.6], or Tube CR c_cr in [0, 1])
//                  5: tau_fast (optional Tube fast-Rouse tau_e >= 0)
//                  6: reserved (finite)
//                  7: reserved (finite)
//    omega_in:   [n_freqs] float angular frequencies omega > 0.
//    time_in:    [n_freqs] float relaxation times t >= 0.
//    gp_out:     [n_samples, n_freqs] float storage modulus G'(omega).
//    gpp_out:    [n_samples, n_freqs] float loss modulus G''(omega).
//    gt_out:     [n_samples, n_freqs] float relaxation modulus G(t).
//    eta_star_out (optional): [n_samples, n_freqs] float |eta*(omega)|.
//    props_out    (optional): [n_samples, 4] float {eta_0, J_e^0, G(0), tau_eff}.
typedef struct bm_polymer_rheology_params {
    uint32_t n_samples; // B >= 1
    uint32_t n_freqs;   // F in [1, BM_POLYMER_MAX_RHEO_FREQS]
    uint32_t n_modes;   // P in [1, BM_POLYMER_MAX_RHEO_MODES]
    uint32_t threads;   // 0 = auto, <= BM_POLYMER_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_polymer_rheology_params;

// 5. Batched Semiflexible WLC, Extensible Bouchiat eWLC & FJC Engine with
//    Odijk-Skolnick-Fixman Electrostatic Persistence & Manning Condensation.
//    query_x_in:      [n_points] float extension ratio z / L (>= 0; < 1 when
//                     inextensible).
//    query_f_in (optional, required if ext_inv_out != NULL):
//                     [n_points] float applied force f >= 0.
//    point_params_in (optional): [n_points, 4] float per-point overrides
//                     {l_p0, contour_L, k_stretch, kappa_d}; if NULL, uses
//                     uniform scalar parameters from bm_polymer_wlc_params.
//    force_out:       [n_points] float forward force f(z / L).
//    ext_inv_out    (optional): [n_points] float inverse extension z(f) / L.
//    compliance_out (optional): [n_points] float differential compliance dz/df.
//    work_out       (optional): [n_points] float work free energy int f dz.
//    lp_eff_out     (optional): [n_points] float OSF effective persistence l_p.
typedef struct bm_polymer_wlc_params {
    uint32_t n_points;     // N >= 1
    uint32_t model;        // bm_polymer_wlc_model (0=MS, 1=BOUCHIAT, 2=FJC)
    float kbt;             // thermal energy k_B T > 0
    float l_p0;            // bare persistence length > 0
    float contour_len;     // contour length L > 0
    float k_stretch;       // Odijk stretch modulus K_0 >= 0 (0 = inextensible)
    float l_bjerrum;       // Bjerrum length l_B >= 0 (0 disables OSF/Manning)
    float charge_spacing;  // bare charge spacing b > 0 when l_B > 0
    float kappa_debye;     // inverse Debye length kappa_D > 0 when l_B > 0
    uint32_t threads;      // 0 = auto, <= BM_POLYMER_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_polymer_wlc_params;

// 6. Batched Nonlinear Viscoelastic Melt Constitutive ODE Integrator
//    (Log-Conformation SPD Evolution: Oldroyd-B, Giesekus, FENE-P, Rolie-Poly).
//    a_init_in:  [n_traj, 6] float initial SPD conformation tensor
//                {A_xx, A_yy, A_zz, A_xy, A_xz, A_yz}.
//    flow_in:    [n_traj, 12] float velocity gradient & flow metadata:
//                  0..8: L row-major {Lxx,Lxy,Lxz, Lyx,Lyy,Lyz, Lzx,Lzy,Lzz}
//                  9:    omega_laos >= 0 (0 = steady flow; >0 multiplies L by
//                        cos(omega_laos * t))
//                 10:    gamma_dot_ref (shear viscosity divisor; 0 -> L_xy)
//                 11:    eps_dot_ref (extensional viscosity divisor; 0 -> L_xx)
//    mat_in:     [n_traj, 8] float constitutive parameters:
//                  0: model (0=OLDROYD_B, 1=GIESEKUS, 2=FENEP, 3=ROLIE_POLY)
//                  1: eta_p > 0 (polymer viscosity)
//                  2: lambda > 0 (primary relaxation / reptation time)
//                  3: alpha_g in [0, 1] (Giesekus mobility)
//                  4: lmax_sq (> 3 for FENE-P; 0 or > 3 for Rolie-Poly)
//                  5: lambda_r > 0 (Rolie-Poly stretch relaxation time)
//                  6: beta_ccr in [0, 1] (Rolie-Poly CCR parameter)
//                  7: delta_ccr (Rolie-Poly CCR exponent, typically -0.5)
//    a_out:      [n_traj, 6] float final SPD conformation tensor A(T).
//    stress_out: [n_traj, 6] float final extra stress tau_p(T).
//    obs_out     (optional): [n_traj, 6] float
//                {N_1, N_2, eta_plus, eta_E_plus, lambda_min(A), tr(A)}.
//    history_out (optional): [n_traj, n_steps + 1, 4] float transient
//                {tau_xy(t), N_1(t), N_2(t), tau_xx(t) - tau_yy(t)}.
typedef struct bm_polymer_constitutive_params {
    uint32_t n_traj;  // B >= 1
    uint32_t n_steps; // steps in [1, BM_POLYMER_MAX_CONST_STEPS]
    float dt;         // timestep > 0
    uint32_t threads; // 0 = auto, <= BM_POLYMER_MAX_THREADS
    uint32_t flags;   // must be 0
} bm_polymer_constitutive_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback and extra reduction passes.
typedef struct bm_polymer_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_polymer_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_polymer_beadspring_params bm_polymer_beadspring_params_default(
    uint32_t n_chains, uint32_t n_beads, uint32_t n_steps, float dt);

bm_polymer_scft_params bm_polymer_scft_params_default(uint32_t nx, uint32_t ny,
                                                      uint32_t n_s,
                                                      uint32_t n_iters,
                                                      float f_a, float chi_n);

bm_polymer_flory_params bm_polymer_flory_params_default(uint32_t n_batches,
                                                        uint32_t n_comp);

bm_polymer_rheology_params bm_polymer_rheology_params_default(
    uint32_t n_samples, uint32_t n_freqs, uint32_t n_modes);

bm_polymer_wlc_params bm_polymer_wlc_params_default(uint32_t n_points,
                                                    uint32_t model);

bm_polymer_constitutive_params bm_polymer_constitutive_params_default(
    uint32_t n_traj, uint32_t n_steps, float dt);

bm_status bm_polymer_beadspring_params_check(
    const bm_polymer_beadspring_params *p);
bm_status bm_polymer_scft_params_check(const bm_polymer_scft_params *p);
bm_status bm_polymer_flory_params_check(const bm_polymer_flory_params *p);
bm_status bm_polymer_rheology_params_check(
    const bm_polymer_rheology_params *p);
bm_status bm_polymer_wlc_params_check(const bm_polymer_wlc_params *p);
bm_status bm_polymer_constitutive_params_check(
    const bm_polymer_constitutive_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_polymer_beadspring_f32(
    const float *pos_in, const float *vel_in, float *pos_out, float *vel_out,
    float *obs_out, float *stress_out,
    const bm_polymer_beadspring_params *params, bm_polymer_info *info);

bm_status bm_cpu_polymer_scft_f32(const float *wa_in, const float *wb_in,
                                  float *wa_out, float *wb_out,
                                  float *phi_a_out, float *phi_b_out,
                                  float *metrics_out,
                                  const bm_polymer_scft_params *params,
                                  bm_polymer_info *info);

bm_status bm_cpu_polymer_flory_f32(const float *phi_in, const float *n_chain_in,
                                   const float *chi_in, float *thermo_out,
                                   float *mu_out, float *phi_alpha_out,
                                   float *phi_beta_out, float *hess_out,
                                   const bm_polymer_flory_params *params,
                                   bm_polymer_info *info);

bm_status bm_cpu_polymer_rheology_f32(const float *samples_in,
                                      const float *omega_in,
                                      const float *time_in, float *gp_out,
                                      float *gpp_out, float *gt_out,
                                      float *eta_star_out, float *props_out,
                                      const bm_polymer_rheology_params *params,
                                      bm_polymer_info *info);

bm_status bm_cpu_polymer_wlc_f32(const float *query_x_in,
                                 const float *query_f_in,
                                 const float *point_params_in, float *force_out,
                                 float *ext_inv_out, float *compliance_out,
                                 float *work_out, float *lp_eff_out,
                                 const bm_polymer_wlc_params *params,
                                 bm_polymer_info *info);

bm_status bm_cpu_polymer_constitutive_f32(
    const float *a_init_in, const float *flow_in, const float *mat_in,
    float *a_out, float *stress_out, float *obs_out, float *history_out,
    const bm_polymer_constitutive_params *params, bm_polymer_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Polymer Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_polymer bm_gpu_polymer;

bm_status bm_gpu_polymer_create(void *device, void *queue, bm_polymer_mode mode,
                                bm_gpu_polymer **out, char *message,
                                size_t message_size);
void bm_gpu_polymer_free(bm_gpu_polymer *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_POLYMER_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f.
bm_status bm_gpu_polymer_set_split(bm_gpu_polymer *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// overlaps, PSO invariants, and pre-allocate ALL scratch buffers BEFORE
// opening a compute encoder.

bm_status bm_gpu_polymer_beadspring_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf pos_in, bm_polymer_buf vel_in,
    bm_polymer_buf pos_out, bm_polymer_buf vel_out, bm_polymer_buf obs_out,
    bm_polymer_buf stress_out, bm_polymer_buf summary,
    const bm_polymer_beadspring_params *params);

bm_status bm_gpu_polymer_scft_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf wa_in, bm_polymer_buf wb_in,
    bm_polymer_buf wa_out, bm_polymer_buf wb_out, bm_polymer_buf phi_a_out,
    bm_polymer_buf phi_b_out, bm_polymer_buf metrics_out,
    bm_polymer_buf summary, const bm_polymer_scft_params *params);

bm_status bm_gpu_polymer_flory_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf phi_in,
    bm_polymer_buf n_chain_in, bm_polymer_buf chi_in, bm_polymer_buf thermo_out,
    bm_polymer_buf mu_out, bm_polymer_buf phi_alpha_out,
    bm_polymer_buf phi_beta_out, bm_polymer_buf hess_out,
    bm_polymer_buf summary, const bm_polymer_flory_params *params);

bm_status bm_gpu_polymer_rheology_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf samples_in,
    bm_polymer_buf omega_in, bm_polymer_buf time_in, bm_polymer_buf gp_out,
    bm_polymer_buf gpp_out, bm_polymer_buf gt_out, bm_polymer_buf eta_star_out,
    bm_polymer_buf props_out, bm_polymer_buf summary,
    const bm_polymer_rheology_params *params);

bm_status bm_gpu_polymer_wlc_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf query_x_in,
    bm_polymer_buf query_f_in, bm_polymer_buf point_params_in,
    bm_polymer_buf force_out, bm_polymer_buf ext_inv_out,
    bm_polymer_buf compliance_out, bm_polymer_buf work_out,
    bm_polymer_buf lp_eff_out, bm_polymer_buf summary,
    const bm_polymer_wlc_params *params);

bm_status bm_gpu_polymer_constitutive_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf a_init_in,
    bm_polymer_buf flow_in, bm_polymer_buf mat_in, bm_polymer_buf a_out,
    bm_polymer_buf stress_out, bm_polymer_buf obs_out,
    bm_polymer_buf history_out, bm_polymer_buf summary,
    const bm_polymer_constitutive_params *params);

// Synchronous operations honoring ctx's configured bm_polymer_mode. Strictly
// reject MTLStorageModePrivate on EVERY active buffer slot under CPU and
// HETERO modes with BM_ERR_ARG; accept private buffers under GPU and AUTO.

bm_status bm_gpu_polymer_beadspring_f32(
    bm_gpu_polymer *ctx, bm_polymer_buf pos_in, bm_polymer_buf vel_in,
    bm_polymer_buf pos_out, bm_polymer_buf vel_out, bm_polymer_buf obs_out,
    bm_polymer_buf stress_out, const bm_polymer_beadspring_params *params,
    bm_polymer_info *info);

bm_status bm_gpu_polymer_scft_f32(bm_gpu_polymer *ctx, bm_polymer_buf wa_in,
                                  bm_polymer_buf wb_in, bm_polymer_buf wa_out,
                                  bm_polymer_buf wb_out,
                                  bm_polymer_buf phi_a_out,
                                  bm_polymer_buf phi_b_out,
                                  bm_polymer_buf metrics_out,
                                  const bm_polymer_scft_params *params,
                                  bm_polymer_info *info);

bm_status bm_gpu_polymer_flory_f32(
    bm_gpu_polymer *ctx, bm_polymer_buf phi_in, bm_polymer_buf n_chain_in,
    bm_polymer_buf chi_in, bm_polymer_buf thermo_out, bm_polymer_buf mu_out,
    bm_polymer_buf phi_alpha_out, bm_polymer_buf phi_beta_out,
    bm_polymer_buf hess_out, const bm_polymer_flory_params *params,
    bm_polymer_info *info);

bm_status bm_gpu_polymer_rheology_f32(
    bm_gpu_polymer *ctx, bm_polymer_buf samples_in, bm_polymer_buf omega_in,
    bm_polymer_buf time_in, bm_polymer_buf gp_out, bm_polymer_buf gpp_out,
    bm_polymer_buf gt_out, bm_polymer_buf eta_star_out,
    bm_polymer_buf props_out, const bm_polymer_rheology_params *params,
    bm_polymer_info *info);

bm_status bm_gpu_polymer_wlc_f32(
    bm_gpu_polymer *ctx, bm_polymer_buf query_x_in, bm_polymer_buf query_f_in,
    bm_polymer_buf point_params_in, bm_polymer_buf force_out,
    bm_polymer_buf ext_inv_out, bm_polymer_buf compliance_out,
    bm_polymer_buf work_out, bm_polymer_buf lp_eff_out,
    const bm_polymer_wlc_params *params, bm_polymer_info *info);

bm_status bm_gpu_polymer_constitutive_f32(
    bm_gpu_polymer *ctx, bm_polymer_buf a_init_in, bm_polymer_buf flow_in,
    bm_polymer_buf mat_in, bm_polymer_buf a_out, bm_polymer_buf stress_out,
    bm_polymer_buf obs_out, bm_polymer_buf history_out,
    const bm_polymer_constitutive_params *params, bm_polymer_info *info);

#ifdef __cplusplus
}
#endif

#endif
