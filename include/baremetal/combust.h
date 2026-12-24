// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_COMBUST_H
#define BAREMETAL_COMBUST_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Combustion, Detailed Chemical Kinetics
// (NASA-7 / Arrhenius / Lindemann / Troe), Stiff Autoignition, Gibbs Free-
// Energy Equilibrium, 1D Laminar Premixed Flames & Peters Counterflow
// Flamelets, 1D Reactive Euler CJ/ZND Detonation, and Evaporating Fuel Spray /
// MOMIC Soot Engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_combust.c), 20-core runtime-compiled Metal GPU kernels
// (src/gpu_combust.m, MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution (BM_COMBUST_HETERO), with zero Apple compute
// framework dependencies:
//
//   1. Batched Detailed Gas-Phase Chemical Kinetics & NASA-7 Thermochemistry
//      (bm_{cpu,gpu}_combust_kinetics_f32):
//      Evaluates two-range NASA-7 polynomial species thermochemistry (Cp, H,
//      S, G), mixture molecular weight, density, specific heat, forward
//      Arrhenius rate constants, enhanced third-body concentrations, Lindemann
//      and Troe pressure-dependent falloff, detailed-balance equilibrium
//      reverse rates k_r = k_f / K_c(T), net molar production rates omega_k,
//      volumetric heat-release rate q_dot, and optional analytical chemical
//      Jacobian d(omega)/dC.
//
//   2. Batched Stiff 0D Constant-Pressure (HP) & Constant-Volume (UV)
//      Autoignition ODE Integrator (bm_{cpu,gpu}_combust_ignite_f32):
//      Integrates homogeneous reacting cells across radical induction, thermal
//      runaway, and post-flame equilibration via L-stable 2-stage Rosenbrock
//      (ROS2, Verwer positivity-friendly gamma = 1 + 1/sqrt(2)) implicit steps with exact analytical
//      chemical+thermal Jacobian LU factorization (register-resident
//      simdgroup-cooperative LU on Metal GPU), recording final (Y, T, P),
//      ignition delay tau_ign (peak dT/dt), peak heat release, and energy
//      conservation error.
//
//   3. Batched Gibbs Free-Energy Minimization Chemical Equilibrium & Adiabatic
//      Flame Temperature (bm_{cpu,gpu}_combust_equil_f32):
//      Solves constrained minimization of mixture Gibbs free energy subject to
//      elemental conservation in isothermal-isobaric (TP) or constant-enthalpy
//      adiabatic (HP) mode via the Gordon-McBride (NASA CEA) symmetric
//      element-potential Newton solver.
//
//   4. Single-CB Batched 1D Laminar Premixed Flames & Peters Counterflow
//      Diffusion Flamelets (bm_{cpu,gpu}_combust_flame1d_f32):
//      Evolves batched 1D reacting flames in mixture-fraction Z-space (Peters
//      flamelet equations) or physical x-space (conservative premixed flames)
//      inside a single Metal command buffer using Crank-Nicolson exact
//      tridiagonal diffusion (vectorized float4 parallel cyclic reduction in
//      threadgroup SRAM on GPU) Strang-split with unconditionally positive,
//      enthalpy-conserving implicit Arrhenius chemistry.
//
//   5. Single-CB 1D Reactive Compressible Euler Detonation & Analytical
//      CJ/ZND Structure Engine (bm_{cpu,gpu}_combust_detonation_f32):
//      Evolves batched 1D reactive Euler tubes (rho, rho*u, rho*E, rho*lambda)
//      with MUSCL-HLLC fluxes, SSP-RK2 integration, and Strang-split implicit
//      Arrhenius burn inside a single Metal command buffer (persistent
//      threadgroup-SRAM tier for n_cells <= 1024 plus global fallback), along
//      with exact analytical polytropic Chapman-Jouguet (D_CJ, Ma_CJ = 1),
//      Rankine-Hugoniot von Neumann spike, and ZND reaction-zone quadrature.
//
//   6. Batched Evaporating Fuel Spray Droplets & MOMIC Soot Moments
//      (bm_{cpu,gpu}_combust_spray_f32):
//      Integrates evaporating fuel spray droplets (Clausius-Clapeyron vapor
//      pressure, Spalding B_M/B_T transfer numbers, Ranz-Marshall Nu/Sh,
//      D^2 evaporation law, exponential Schiller-Naumann/Stokes aerodynamic
//      drag) coupled with Frenklach MOMIC soot moments (M0, M1, M2 nucleation,
//      exact Riccati Smoluchowski coagulation, HACA surface growth, and
//      O2/OH oxidation).
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.
//
// Optional _encode summary buffer (BM_COMBUST_SUMMARY_WORDS = 12 words = 48 B):
//   words[0..2]  (float):    {total_value, aux_value, output_peak}
//   words[3]     (float):    status code: 0.0f = BM_OK,
//                            1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4..7]  (uint32_t): {items_processed, aux_count, iters_used, 0}
//   words[8..9]  (float):    scaled sum-of-squares pair {ssq_sc, ssq_ss}
//   words[10]    (float):    output_rms
//   words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)

#define BM_COMBUST_MAX_THREADS 16u
#define BM_COMBUST_SUMMARY_WORDS 12u

// Shared thermochemical & reaction table strides
#define BM_COMBUST_NASA7_STRIDE 16u
#define BM_COMBUST_RXN_STRIDE 16u

// Pillar 1 (Detailed Chemical Kinetics & NASA-7 Thermochemistry)
#define BM_COMBUST_KIN_MAX_CELLS 1048576u
#define BM_COMBUST_KIN_MAX_SPECIES 64u
#define BM_COMBUST_KIN_MAX_RXNS 256u
#define BM_COMBUST_THERMO_STRIDE 4u
#define BM_COMBUST_SP_THERMO_STRIDE 4u

// Pillar 2 (Stiff 0D Autoignition ODE Integrator)
#define BM_COMBUST_IGN_MAX_CELLS 262144u
#define BM_COMBUST_IGN_MIN_SPECIES 2u
#define BM_COMBUST_IGN_MAX_SPECIES 24u
#define BM_COMBUST_IGN_MAX_RXNS 64u
#define BM_COMBUST_IGN_MAX_STEPS 4096u
#define BM_COMBUST_IGN_MAX_SUBSTEPS 64u
#define BM_COMBUST_IGN_DIAG_STRIDE 4u
#define BM_COMBUST_IGN_FLAG_ADAPTIVE 1u
#define BM_COMBUST_IGN_FLAG_ENERGY_PROJ 2u

// Pillar 3 (Gibbs Free-Energy Minimization Chemical Equilibrium)
#define BM_COMBUST_EQ_MAX_STATES 262144u
#define BM_COMBUST_EQ_MIN_SPECIES 2u
#define BM_COMBUST_EQ_MAX_SPECIES 32u
#define BM_COMBUST_EQ_MIN_ELEMS 1u
#define BM_COMBUST_EQ_MAX_ELEMS 8u
#define BM_COMBUST_EQ_MAX_ITERS 128u
#define BM_COMBUST_EQ_DIAG_STRIDE 4u
#define BM_COMBUST_EQ_FLAG_FIXED_ITERS 1u

// Pillar 4 (1D Laminar Premixed Flames & Peters Counterflow Flamelets)
#define BM_COMBUST_FLAME_MAX_FLAMES 65536u
#define BM_COMBUST_FLAME_MIN_CELLS 8u
#define BM_COMBUST_FLAME_MAX_CELLS 1024u
#define BM_COMBUST_FLAME_MAX_TOTAL 4194304u
#define BM_COMBUST_FLAME_MAX_STEPS 4096u
#define BM_COMBUST_FLAME_CFG_STRIDE 16u
#define BM_COMBUST_FLAME_STATS_STRIDE 8u
#define BM_COMBUST_FLAME_FLAG_UNIMOL 1u
#define BM_COMBUST_FLAME_FLAG_FROZEN 2u
#define BM_COMBUST_FLAME_FLAG_CONST_CHI 4u
#define BM_COMBUST_FLAME_FLAG_CONST_RHO 8u

// Pillar 5 (1D Reactive Compressible Euler Detonation & CJ/ZND Structure)
#define BM_COMBUST_DET_MAX_TUBES 65536u
#define BM_COMBUST_DET_MIN_CELLS 8u
#define BM_COMBUST_DET_MAX_CELLS 4096u
#define BM_COMBUST_DET_MAX_TOTAL 4194304u
#define BM_COMBUST_DET_MAX_STEPS 4096u
#define BM_COMBUST_DET_CFG_STRIDE 16u
#define BM_COMBUST_DET_CJ_STRIDE 16u
#define BM_COMBUST_DET_FLAG_FIRST_ORDER 1u
#define BM_COMBUST_DET_FLAG_VAN_LEER 2u
#define BM_COMBUST_DET_FLAG_ORDER2_RXN 4u

// Pillar 6 (Evaporating Fuel Spray Droplets & MOMIC Soot Moments)
#define BM_COMBUST_SPRAY_MAX_DROPS 524288u
#define BM_COMBUST_SPRAY_MAX_STEPS 4096u
#define BM_COMBUST_SPRAY_DROP_STRIDE 8u
#define BM_COMBUST_SPRAY_GAS_STRIDE 8u
#define BM_COMBUST_SPRAY_SOOT_STRIDE 4u
#define BM_COMBUST_SPRAY_FLAG_STOKES 1u
#define BM_COMBUST_SPRAY_FLAG_ISOTHERMAL 2u
#define BM_COMBUST_SPRAY_FLAG_NO_EVAP 4u

// Execution placement for bm_gpu_combust.
typedef enum bm_combust_mode {
    BM_COMBUST_AUTO = 0,
    BM_COMBUST_GPU = 1,
    BM_COMBUST_CPU = 2,
    BM_COMBUST_HETERO = 3
} bm_combust_mode;

// Reaction rate law type stored in rxn_cfg_in[r*16 + 10].
typedef enum bm_combust_rxn_type {
    BM_COMBUST_RXN_ELEMENTARY = 0,
    BM_COMBUST_RXN_THIRDBODY = 1,
    BM_COMBUST_RXN_LINDEMANN = 2,
    BM_COMBUST_RXN_TROE = 3
} bm_combust_rxn_type;

// 0D homogeneous reactor constraint mode for Pillar 2.
typedef enum bm_combust_ignite_mode {
    BM_COMBUST_IGNITE_HP = 0,
    BM_COMBUST_IGNITE_UV = 1
} bm_combust_ignite_mode;

// Thermodynamic constraint mode for Pillar 3.
typedef enum bm_combust_equil_mode {
    BM_COMBUST_EQUIL_TP = 0,
    BM_COMBUST_EQUIL_HP = 1
} bm_combust_equil_mode;

// Governing formulation for Pillar 4.
typedef enum bm_combust_flame1d_mode {
    BM_COMBUST_FLAME1D_FLAMELET = 0,
    BM_COMBUST_FLAME1D_PREMIXED = 1
} bm_combust_flame1d_mode;

// Boundary condition mode for Pillar 5.
typedef enum bm_combust_det_bc {
    BM_COMBUST_DET_BC_WALL = 0,
    BM_COMBUST_DET_BC_OUTFLOW = 1,
    BM_COMBUST_DET_BC_PERIODIC = 2
} bm_combust_det_bc;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_combust_buf {
    void *buf;
    size_t off;
} bm_combust_buf;

// 1. Batched Detailed Gas-Phase Chemical Kinetics & NASA-7 Thermochemistry.
//    nasa7_in[k*16 + 0..15] = [T_mid, W_k (kg/mol), a_low[0..6], a_high[0..6]].
//    rxn_cfg_in[r*16 + 0..15] = [A_inf, beta_inf, Ea_inf (J/mol),
//                                A_0, beta_0, Ea_0 (J/mol),
//                                alpha_troe, T3, T1, T2,
//                                rxn_type (0..3), reversible (0 or 1),
//                                0, 0, 0, 0].
//    nu_fwd_in, nu_rev_in, optional tb_eff_in use [n_rxns][n_species] layout.
//    y_in, omega_out use [n_cells][n_species] layout.
//    optional thermo_out[c*4 + 0..3] = [rho, W_mean, cp_mix, q_dot].
//    optional sp_thermo_out[(c*n_species + k)*4 + 0..3] = [Cp_k, H_k, S_k, G_k].
//    optional jac_out[(c*n_species + i)*n_species + j] = d(omega_i)/d(C_j).
typedef struct bm_combust_kinetics_params {
    uint32_t n_cells;   // [1, 1048576]
    uint32_t n_species; // [1, 64]
    uint32_t n_rxns;    // [1, 256]
    float p_ref;        // > 0 (Pa, 0 -> 101325.0f)
    uint32_t threads;   // 0 = auto, <= BM_COMBUST_MAX_THREADS
    uint32_t flags;     // reserved (must be 0)
} bm_combust_kinetics_params;

// 2. Batched Stiff 0D Constant-Pressure (HP) & Constant-Volume (UV)
//    Autoignition ODE Integrator (L-stable ROS2 with analytical Jacobian LU).
//    y_in, y_out use [n_cells][n_species] layout.
//    optional diag_out[c*4 + 0..3] = [tau_ign, dTdt_peak, q_dot_peak,
//                                     energy_rel_err].
typedef struct bm_combust_ignite_params {
    uint32_t n_cells;      // [1, 262144]
    uint32_t n_species;    // [2, 24]
    uint32_t n_rxns;       // [1, 64]
    uint32_t n_steps;      // [1, 4096]
    uint32_t max_substeps; // [0, 64] (0 -> 1 non-adaptive, 16 adaptive)
    float dt;              // > 0 (s, macro step size)
    float rtol;            // >= 0 (0 -> 1.0e-4f, used with FLAG_ADAPTIVE)
    float atol;            // >= 0 (0 -> 1.0e-8f, used with FLAG_ADAPTIVE)
    float p_ref;           // > 0 (Pa, 0 -> 101325.0f)
    uint32_t reactor_mode; // bm_combust_ignite_mode (HP=0, UV=1)
    uint32_t threads;      // 0 = auto, <= BM_COMBUST_MAX_THREADS
    uint32_t flags;        // bitmask of BM_COMBUST_IGN_FLAG_*
} bm_combust_ignite_params;

// 3. Batched Gibbs Free-Energy Minimization Chemical Equilibrium (NASA CEA).
//    n0_in, x_eq_out, optional n_eq_out use [n_states][n_species] layout.
//    elem_mat_in uses [n_elems][n_species] layout (non-negative atom counts).
//    optional diag_out[s*4 + 0..3] = [g_final, h_final, elem_err_inf,
//                                     iters_used].
typedef struct bm_combust_equil_params {
    uint32_t n_states;   // [1, 262144]
    uint32_t n_species;  // [2, 32]
    uint32_t n_elems;    // [1, 8], n_elems <= n_species
    uint32_t max_iters;  // [0, 128] (0 -> 40)
    float tol;           // >= 0 (0 -> 1.0e-6f)
    float p_ref;         // > 0 (Pa, 0 -> 101325.0f)
    float t_min;         // > 0 (K, 0 -> 150.0f)
    float t_max;         // > t_min (K, 0 -> 10000.0f)
    uint32_t equil_mode; // bm_combust_equil_mode (TP=0, HP=1)
    uint32_t threads;    // 0 = auto, <= BM_COMBUST_MAX_THREADS
    uint32_t flags;      // bitmask of BM_COMBUST_EQ_FLAG_*
} bm_combust_equil_params;

// 4. Batched 1D Laminar Premixed Flames & Peters Counterflow Flamelets.
//    yf_in, yo_in, yp_in, t_in, yf_out, yo_out, yp_out, t_out, and optional
//    chi_in use [n_flames][n_cells] layout.
//    flame_cfg_in[f*16 + 0..15] = [chi_st_or_mdot, D_diff, stoich_s, heat_q,
//                                  cp, A_pre, T_act, rho_ref,
//                                  YF_0, YO_0, YP_0, T_0,
//                                  YF_1, YO_1, YP_1, T_1].
//    optional flame_stats_out[f*8 + 0..7] = [T_max, pos_peak, S_L_or_int_q,
//                                            H_err_rel, elem_err_rel,
//                                            YF_mid, YO_mid, 0].
typedef struct bm_combust_flame1d_params {
    uint32_t n_flames;   // [1, 65536]
    uint32_t n_cells;    // [8, 1024], n_flames * n_cells <= 4194304
    uint32_t n_steps;    // [1, 4096]
    float dx;            // > 0 in premixed (m); 0 -> 1/(n_cells - 1) in flamelet
    float dt;            // > 0 (s)
    float lewis_f;       // > 0 (0 -> 1.0f)
    float lewis_o;       // > 0 (0 -> 1.0f)
    float lewis_p;       // > 0 (0 -> 1.0f)
    uint32_t flame_mode; // bm_combust_flame1d_mode
    uint32_t threads;    // 0 = auto, <= BM_COMBUST_MAX_THREADS
    uint32_t flags;      // bitmask of BM_COMBUST_FLAME_FLAG_*
} bm_combust_flame1d_params;

// 5. Batched 1D Reactive Compressible Euler Detonation & CJ/ZND Structure.
//    rho_in, u_in, p_in, lam_in and outputs use [n_tubes][n_cells] layout.
//    tube_cfg_in[b*16 + 0..15] = [gamma, q_heat, r_spec, k_arrh, t_act, t_ign,
//                                 rho0, p0, 0..0].
//    optional cj_znd_out[b*16 + 0..15] = [D_cj, M_cj, p_cj, rho_cj, u_cj,
//                                         T_cj, Ma_cj, p_vn, rho_vn, u_vn,
//                                         T_vn, L_ind, L_half, mass_rel_err,
//                                         mom_rel_err, eng_rel_err].
typedef struct bm_combust_detonation_params {
    uint32_t n_tubes; // [1, 65536]
    uint32_t n_cells; // [8, 4096], n_tubes * n_cells <= 4194304
    uint32_t n_steps; // [1, 4096]
    float dx;         // > 0 (m)
    float dt;         // > 0 (s)
    uint32_t bc_mode; // bm_combust_det_bc
    uint32_t threads; // 0 = auto, <= BM_COMBUST_MAX_THREADS
    uint32_t flags;   // bitmask of BM_COMBUST_DET_FLAG_*
} bm_combust_detonation_params;

// 6. Batched Evaporating Fuel Spray Droplets & MOMIC Soot Moments.
//    drop_in, drop_out[d*8 + 0..7] = [x, y, vx, vy, D, T_d, m_vap, q_gas].
//    gas_in[d*8 + 0..7] = [vg_x, vg_y, T_g, P_g, rho_g, mu_g, Y_v_inf,
//                          soot_src].
//    optional soot_in, soot_out[d*4 + 0..3] = [M0, M1, M2, 0].
typedef struct bm_combust_spray_params {
    uint32_t n_drops; // [1, 524288]
    uint32_t n_steps; // [1, 4096]
    float dt;         // > 0 (s)
    float rho_l;      // > 0 (kg/m^3, liquid fuel density)
    float cp_l;       // > 0 (J/(kg*K), liquid heat capacity)
    float lv_heat;    // > 0 (J/kg, latent heat of vaporization)
    float t_boil;     // > 0 (K, reference boiling temperature)
    float p_ref;      // > 0 (Pa, 0 -> 101325.0f)
    float w_vap;      // > 0 (kg/mol, fuel vapor molar mass)
    float w_gas;      // > 0 (kg/mol, carrier gas molar mass)
    float cp_vap;     // > 0 (J/(kg*K), vapor specific heat)
    float cp_gas;     // > 0 (J/(kg*K), carrier gas specific heat)
    float k_gas;      // > 0 (W/(m*K), carrier gas thermal conductivity)
    float schmidt;    // > 0 (gas Schmidt number)
    float prandtl;    // > 0 (gas Prandtl number)
    float beta_coag;  // >= 0 (m^3/s, Smoluchowski coagulation kernel)
    float k_nuc;      // >= 0 (soot nucleation rate scale)
    float m_nuc;      // >= 0 (> 0 when k_nuc > 0, incipient soot mass)
    float k_sg;       // >= 0 (HACA soot surface growth rate)
    float k_ox;       // >= 0 (O2/OH soot oxidation rate)
    uint32_t threads; // 0 = auto, <= BM_COMBUST_MAX_THREADS
    uint32_t flags;   // bitmask of BM_COMBUST_SPRAY_FLAG_*
} bm_combust_spray_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep zero-overhead MTLSharedEvent spin waits.
typedef struct bm_combust_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_combust_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_combust_kinetics_params
bm_combust_kinetics_params_default(uint32_t n_cells, uint32_t n_species,
                                   uint32_t n_rxns);
bm_combust_ignite_params
bm_combust_ignite_params_default(uint32_t n_cells, uint32_t n_species,
                                 uint32_t n_rxns, uint32_t n_steps, float dt);
bm_combust_equil_params bm_combust_equil_params_default(uint32_t n_states,
                                                        uint32_t n_species,
                                                        uint32_t n_elems);
bm_combust_flame1d_params
bm_combust_flame1d_params_default(uint32_t n_flames, uint32_t n_cells,
                                  uint32_t n_steps, float dx, float dt);
bm_combust_detonation_params
bm_combust_detonation_params_default(uint32_t n_tubes, uint32_t n_cells,
                                     uint32_t n_steps, float dx, float dt);
bm_combust_spray_params bm_combust_spray_params_default(uint32_t n_drops,
                                                        uint32_t n_steps,
                                                        float dt);

bm_status bm_combust_kinetics_params_check(const bm_combust_kinetics_params *p);
bm_status bm_combust_ignite_params_check(const bm_combust_ignite_params *p);
bm_status bm_combust_equil_params_check(const bm_combust_equil_params *p);
bm_status bm_combust_flame1d_params_check(const bm_combust_flame1d_params *p);
bm_status
bm_combust_detonation_params_check(const bm_combust_detonation_params *p);
bm_status bm_combust_spray_params_check(const bm_combust_spray_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_combust_kinetics_f32(
    const float *t_in, const float *p_in, const float *y_in,
    const float *nasa7_in, const float *rxn_cfg_in, const float *nu_fwd_in,
    const float *nu_rev_in, const float *tb_eff_in, float *omega_out,
    float *thermo_out, float *sp_thermo_out, float *jac_out,
    const bm_combust_kinetics_params *params, bm_combust_info *info);

bm_status bm_cpu_combust_ignite_f32(
    const float *t_in, const float *p_in, const float *y_in,
    const float *nasa7_in, const float *rxn_cfg_in, const float *nu_fwd_in,
    const float *nu_rev_in, const float *tb_eff_in, float *y_out, float *t_out,
    float *p_out, float *diag_out, const bm_combust_ignite_params *params,
    bm_combust_info *info);

bm_status bm_cpu_combust_equil_f32(const float *t_in, const float *p_in,
                                   const float *n0_in, const float *nasa7_in,
                                   const float *elem_mat_in, float *x_eq_out,
                                   float *t_eq_out, float *n_eq_out,
                                   float *diag_out,
                                   const bm_combust_equil_params *params,
                                   bm_combust_info *info);

bm_status bm_cpu_combust_flame1d_f32(
    const float *yf_in, const float *yo_in, const float *yp_in,
    const float *t_in, const float *flame_cfg_in, const float *chi_in,
    float *yf_out, float *yo_out, float *yp_out, float *t_out,
    float *flame_stats_out, const bm_combust_flame1d_params *params,
    bm_combust_info *info);

bm_status bm_cpu_combust_detonation_f32(
    const float *rho_in, const float *u_in, const float *p_in,
    const float *lam_in, const float *tube_cfg_in, float *rho_out,
    float *u_out, float *p_out, float *lam_out, float *cj_znd_out,
    const bm_combust_detonation_params *params, bm_combust_info *info);

bm_status bm_cpu_combust_spray_f32(const float *drop_in, const float *gas_in,
                                   const float *soot_in, float *drop_out,
                                   float *soot_out,
                                   const bm_combust_spray_params *params,
                                   bm_combust_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Combustion Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_combust bm_gpu_combust;

bm_status bm_gpu_combust_create(void *device, void *queue, bm_combust_mode mode,
                                bm_gpu_combust **out, char *message,
                                size_t message_size);
void bm_gpu_combust_free(bm_gpu_combust *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_COMBUST_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_combust_set_split(bm_gpu_combust *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Never inspect shared input contents on CPU so
// upstream GPU kernels in the same command buffer may safely produce inputs.
// Validate ALL arguments, device ownership, bounds, full M x M and M x N
// overlaps, PSO threadgroup/simdgroup invariants, and pre-allocate ALL scratch
// (UINT32_MAX per-buffer, 4 GiB total) BEFORE opening [cb computeCommandEncoder].

bm_status bm_gpu_combust_kinetics_f32_encode(
    bm_gpu_combust *ctx, void *cb, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf y_in, bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf omega_out,
    bm_combust_buf thermo_out, bm_combust_buf sp_thermo_out,
    bm_combust_buf jac_out, bm_combust_buf summary,
    const bm_combust_kinetics_params *params);

bm_status bm_gpu_combust_ignite_f32_encode(
    bm_gpu_combust *ctx, void *cb, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf y_in, bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf y_out, bm_combust_buf t_out,
    bm_combust_buf p_out, bm_combust_buf diag_out, bm_combust_buf summary,
    const bm_combust_ignite_params *params);

bm_status bm_gpu_combust_equil_f32_encode(
    bm_gpu_combust *ctx, void *cb, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf n0_in, bm_combust_buf nasa7_in, bm_combust_buf elem_mat_in,
    bm_combust_buf x_eq_out, bm_combust_buf t_eq_out, bm_combust_buf n_eq_out,
    bm_combust_buf diag_out, bm_combust_buf summary,
    const bm_combust_equil_params *params);

bm_status bm_gpu_combust_flame1d_f32_encode(
    bm_gpu_combust *ctx, void *cb, bm_combust_buf yf_in, bm_combust_buf yo_in,
    bm_combust_buf yp_in, bm_combust_buf t_in, bm_combust_buf flame_cfg_in,
    bm_combust_buf chi_in, bm_combust_buf yf_out, bm_combust_buf yo_out,
    bm_combust_buf yp_out, bm_combust_buf t_out, bm_combust_buf flame_stats_out,
    bm_combust_buf summary, const bm_combust_flame1d_params *params);

bm_status bm_gpu_combust_detonation_f32_encode(
    bm_gpu_combust *ctx, void *cb, bm_combust_buf rho_in, bm_combust_buf u_in,
    bm_combust_buf p_in, bm_combust_buf lam_in, bm_combust_buf tube_cfg_in,
    bm_combust_buf rho_out, bm_combust_buf u_out, bm_combust_buf p_out,
    bm_combust_buf lam_out, bm_combust_buf cj_znd_out, bm_combust_buf summary,
    const bm_combust_detonation_params *params);

bm_status bm_gpu_combust_spray_f32_encode(
    bm_gpu_combust *ctx, void *cb, bm_combust_buf drop_in,
    bm_combust_buf gas_in, bm_combust_buf soot_in, bm_combust_buf drop_out,
    bm_combust_buf soot_out, bm_combust_buf summary,
    const bm_combust_spray_params *params);

// Synchronous operations honoring ctx's configured bm_combust_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_COMBUST_CPU and BM_COMBUST_HETERO with BM_ERR_ARG;
// accept MTLStorageModePrivate cleanly under BM_COMBUST_GPU and
// BM_COMBUST_AUTO (routing to GPU whenever any buffer is private). Safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_combust_kinetics_f32(
    bm_gpu_combust *ctx, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf y_in, bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf omega_out,
    bm_combust_buf thermo_out, bm_combust_buf sp_thermo_out,
    bm_combust_buf jac_out, const bm_combust_kinetics_params *params,
    bm_combust_info *info);

bm_status bm_gpu_combust_ignite_f32(
    bm_gpu_combust *ctx, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf y_in, bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf y_out, bm_combust_buf t_out,
    bm_combust_buf p_out, bm_combust_buf diag_out,
    const bm_combust_ignite_params *params, bm_combust_info *info);

bm_status bm_gpu_combust_equil_f32(bm_gpu_combust *ctx, bm_combust_buf t_in,
                                   bm_combust_buf p_in, bm_combust_buf n0_in,
                                   bm_combust_buf nasa7_in,
                                   bm_combust_buf elem_mat_in,
                                   bm_combust_buf x_eq_out,
                                   bm_combust_buf t_eq_out,
                                   bm_combust_buf n_eq_out,
                                   bm_combust_buf diag_out,
                                   const bm_combust_equil_params *params,
                                   bm_combust_info *info);

bm_status bm_gpu_combust_flame1d_f32(
    bm_gpu_combust *ctx, bm_combust_buf yf_in, bm_combust_buf yo_in,
    bm_combust_buf yp_in, bm_combust_buf t_in, bm_combust_buf flame_cfg_in,
    bm_combust_buf chi_in, bm_combust_buf yf_out, bm_combust_buf yo_out,
    bm_combust_buf yp_out, bm_combust_buf t_out, bm_combust_buf flame_stats_out,
    const bm_combust_flame1d_params *params, bm_combust_info *info);

bm_status bm_gpu_combust_detonation_f32(
    bm_gpu_combust *ctx, bm_combust_buf rho_in, bm_combust_buf u_in,
    bm_combust_buf p_in, bm_combust_buf lam_in, bm_combust_buf tube_cfg_in,
    bm_combust_buf rho_out, bm_combust_buf u_out, bm_combust_buf p_out,
    bm_combust_buf lam_out, bm_combust_buf cj_znd_out,
    const bm_combust_detonation_params *params, bm_combust_info *info);

bm_status bm_gpu_combust_spray_f32(bm_gpu_combust *ctx, bm_combust_buf drop_in,
                                   bm_combust_buf gas_in,
                                   bm_combust_buf soot_in,
                                   bm_combust_buf drop_out,
                                   bm_combust_buf soot_out,
                                   const bm_combust_spray_params *params,
                                   bm_combust_info *info);

#ifdef __cplusplus
}
#endif

#endif
