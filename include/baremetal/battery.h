// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_BATTERY_H
#define BAREMETAL_BATTERY_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Electrochemical Energy Storage & Lithium-Ion Battery
// Physics Engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_battery.c), 20-core runtime-compiled Metal GPU kernels
// (src/gpu_battery.m, MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution (BM_BATTERY_HETERO), with zero Apple compute
// framework dependencies:
//
//   1. Batched Single-Particle Model with Electrolyte (SPMe,
//      bm_{cpu,gpu}_battery_spme_f32):
//      Conservative spherical finite-volume solid-phase Fickian diffusion
//      (exact shell volumes V_k = (4/3)*pi*(r_{k+1/2}^3 - r_{k-1/2}^3),
//      pre-factored Crank-Nicolson / Backward-Euler Thomas tridiagonal solve)
//      for anode & cathode particles + 1D conservative electrolyte diffusion +
//      exact Butler-Volmer asinh overpotential + MacInnes electrolyte voltage.
//
//   2. Doyle-Fuller-Newman Pseudo-2D Porous-Electrode Solver (DFN/P2D,
//      bm_{cpu,gpu}_battery_dfn_f32):
//      Coupled through-thickness 1D anode/separator/cathode electrolyte
//      concentration c_e(x,t), electrolyte potential phi_e(x,t), solid
//      potential phi_s(x,t), radial solid concentration c_s(x,r,t) via exact
//      radial Schur complement, and nonlinear Butler-Volmer pore-wall flux
//      j(x,t) solved via 2x2 block-tridiagonal damped Newton + conservative
//      salt-balance coupling inside a single Metal command buffer.
//
//   3. Batched Electrochemical Impedance Spectroscopy (EIS,
//      bm_{cpu,gpu}_battery_eis_f32):
//      Complex frequency-domain impedance Z(jw) = Z'(w) + j*Z''(w) for
//      Randles + CPE + Finite-Length/Blocking Warburg, de Levie porous-
//      electrode transmission line, and linearized P2D spherical solid-phase
//      intercalation diffusion, with Nyquist peak extraction and optional
//      Kramers-Kronig causality residual check.
//
//   4. Batched Calendar & Cycle Aging Engine (SEI Growth & Lithium Plating,
//      bm_{cpu,gpu}_battery_aging_f32):
//      Multi-thousand-cycle degradation with exact sub-step solvent-diffusion
//      SEI growth dL/dt = k_SEI(T, eta)/(L + L_lim), Arrhenius kinetics,
//      cold high-rate irreversible lithium plating (eta_pl < 0), LLI/LAM,
//      internal resistance growth, and End-of-Life (EoL) cycle prediction.
//
//   5. 3D Coupled Electro-Thermal Pack & 4-Stage Arrhenius Thermal-Runaway
//      Solver (bm_{cpu,gpu}_battery_thermal3d_f32):
//      Single-CB 3D anisotropic heat conduction (exact conservative 3-sweep
//      Thomas ADI) + Bernardi irreversible/entropic heating + 4-stage
//      Hatchard/Kim exothermic decomposition (SEI, anode-electrolyte,
//      cathode-electrolyte, electrolyte) with exact adiabatic energy balance.
//
//   6. Batched 2-RC Thevenin ECM + Joseph-Form EKF BMS SoC/SoH Estimator
//      (bm_{cpu,gpu}_battery_bms_ekf_f32):
//      Exact discrete exponential 2-RC state transition, smooth analytical or
//      tabulated OCV(SoC) + exact dU/dSoC Jacobian, symmetric PSD Joseph-form
//      covariance update P+ = (I-KH)P-(I-KH)^T + K R K^T, chi-square NIS fault
//      detection, and optional online R0/SoH tracking.
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.
//
// Optional _encode summary buffer (BM_BATTERY_SUMMARY_WORDS = 12 words = 48 B):
//   words[0..2]  (float):    {total_value, aux_value, output_peak}
//   words[3]     (float):    status code: 0.0f = BM_OK,
//                            1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4..7]  (uint32_t): {items_processed, aux_count, iters_used, 0}
//   words[8..9]  (float):    scaled sum-of-squares pair {ssq_sc, ssq_ss}
//   words[10]    (float):    output_rms
//   words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)

#define BM_BATTERY_MAX_THREADS 16u
#define BM_BATTERY_SUMMARY_WORDS 12u

// Pillar 1 (SPMe) limits & flags
#define BM_BATTERY_SPME_MAX_BATCH 262144u
#define BM_BATTERY_SPME_MAX_STEPS 65536u
#define BM_BATTERY_SPME_MIN_NR 4u
#define BM_BATTERY_SPME_MAX_NR 64u
#define BM_BATTERY_SPME_MIN_NE 3u
#define BM_BATTERY_SPME_MAX_NE 48u
#define BM_BATTERY_SPME_CFG_STRIDE 16u
#define BM_BATTERY_SPME_SUM_STRIDE 8u
#define BM_BATTERY_SPME_FLAG_BACKWARD_EULER 1u
#define BM_BATTERY_SPME_FLAG_SHARED_CURRENT 2u

// Pillar 2 (DFN P2D) limits & flags
#define BM_BATTERY_DFN_MAX_BATCH 4096u
#define BM_BATTERY_DFN_MAX_STEPS 4096u
#define BM_BATTERY_DFN_MIN_SEG 2u
#define BM_BATTERY_DFN_MAX_SEG 32u
#define BM_BATTERY_DFN_MAX_NX 64u
#define BM_BATTERY_DFN_MIN_NR 4u
#define BM_BATTERY_DFN_MAX_NR 16u
#define BM_BATTERY_DFN_MAX_NEWTON 40u
#define BM_BATTERY_DFN_CFG_STRIDE 16u
#define BM_BATTERY_DFN_SUM_STRIDE 8u
#define BM_BATTERY_DFN_FLAG_SHARED_CURRENT 1u
#define BM_BATTERY_DFN_FLAG_FIXED_ITERS 2u

// Pillar 3 (EIS) limits & flags
#define BM_BATTERY_EIS_MAX_BATCH 262144u
#define BM_BATTERY_EIS_MAX_FREQS 4096u
#define BM_BATTERY_EIS_CFG_STRIDE 8u
#define BM_BATTERY_EIS_FEAT_STRIDE 8u
#define BM_BATTERY_EIS_FLAG_BLOCKING_WARBURG 1u
#define BM_BATTERY_EIS_FLAG_KRAMERS_KRONIG 2u

// Pillar 4 (Aging) limits
#define BM_BATTERY_AGING_MAX_BATCH 262144u
#define BM_BATTERY_AGING_MAX_CYCLES 100000u
#define BM_BATTERY_AGING_CFG_STRIDE 12u
#define BM_BATTERY_AGING_STATE_STRIDE 8u

// Pillar 5 (3D Thermal Runaway) limits
#define BM_BATTERY_THERMAL_MIN_DIM 4u
#define BM_BATTERY_THERMAL_MAX_DIM 256u
#define BM_BATTERY_THERMAL_MAX_CELLS 4194304u
#define BM_BATTERY_THERMAL_MAX_STEPS 4096u
#define BM_BATTERY_THERMAL_STAGES 4u
#define BM_BATTERY_THERMAL_SUM_STRIDE 8u

// Pillar 6 (BMS EKF) limits
#define BM_BATTERY_EKF_MAX_BATCH 262144u
#define BM_BATTERY_EKF_MAX_STEPS 65536u
#define BM_BATTERY_EKF_MAX_OCV 256u
#define BM_BATTERY_EKF_CFG_STRIDE 12u
#define BM_BATTERY_EKF_STATE_STRIDE 12u

// Execution placement for bm_gpu_battery.
typedef enum bm_battery_mode {
    BM_BATTERY_AUTO = 0,
    BM_BATTERY_GPU = 1,
    BM_BATTERY_CPU = 2,
    BM_BATTERY_HETERO = 3
} bm_battery_mode;

// Complex frequency-domain impedance model for Pillar 3 (EIS).
typedef enum bm_battery_eis_model {
    BM_BATTERY_EIS_RANDLES = 0,       // Randles + CPE + Warburg
    BM_BATTERY_EIS_DE_LEVIE = 1,      // Porous de Levie TLM + CPE + Warburg
    BM_BATTERY_EIS_P2D_SPHERICAL = 2  // de Levie TLM + spherical intercalation
} bm_battery_eis_model;

// Outer pack face boundary conditions for Pillar 5 (3D Thermal Runaway).
// Face order in bc_type[6]: 0=x-, 1=x+, 2=y-, 3=y+, 4=z-, 5=z+.
typedef enum bm_battery_thermal_bc {
    BM_BATTERY_THERMAL_BC_ADIABATIC = 0,
    BM_BATTERY_THERMAL_BC_DIRICHLET = 1,
    BM_BATTERY_THERMAL_BC_CONVECTIVE = 2
} bm_battery_thermal_bc;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_battery_buf {
    void *buf;
    size_t off;
} bm_battery_buf;

// 1. Batched Single-Particle Model with Electrolyte (SPMe) parameters.
//    cell_cfg[b*16 + 0..15] = [cs_n0, cs_p0, ce0, temp_k, r_pn, r_pp, d_sn,
//                              d_sp, k_n, k_p, l_n, l_s, l_p, eps_sn, eps_sp,
//                              r_contact].
//    summary_out[b*8 + 0..7] = [v_final, x_surf, y_surf, x_avg, y_avg,
//                               eta_n_final, eta_p_final, ce_avg].
typedef struct bm_battery_spme_params {
    uint32_t batch;    // B in [1, BM_BATTERY_SPME_MAX_BATCH]
    uint32_t n_steps;  // Nt in [1, BM_BATTERY_SPME_MAX_STEPS]
    uint32_t n_r;      // Nr in [4, 64] (0 -> 16)
    uint32_t n_e;      // Ne in [3, 48] (0 -> 12)
    float dt;          // > 0 (s)
    float cs_n_max;    // > 0 (mol/m^3, 0 -> 30555.0f)
    float cs_p_max;    // > 0 (mol/m^3, 0 -> 51554.0f)
    float d_e;         // > 0 (m^2/s, 0 -> 7.5e-10f)
    float kappa_e;     // > 0 (S/m, 0 -> 1.1f)
    float t_plus;      // in (0, 1) (0 -> 0.363f)
    float eps_en;      // in (0, 1] (0 -> 0.30f)
    float eps_es;      // in (0, 1] (0 -> 0.40f)
    float eps_ep;      // in (0, 1] (0 -> 0.30f)
    uint32_t threads;  // 0 = auto, <= BM_BATTERY_MAX_THREADS
    uint32_t flags;    // bitmask of BM_BATTERY_SPME_FLAG_*
} bm_battery_spme_params;

// 2. Doyle-Fuller-Newman Pseudo-2D (DFN/P2D) Porous-Electrode parameters.
//    cell_cfg[b*16 + 0..15] uses the exact same 16-float layout as SPMe.
//    summary_out[b*8 + 0..7] = [v_final, q_neut_n_err, q_neut_p_err,
//                               ce_salt_err, x_avg, y_avg, max_res, avg_iters].
typedef struct bm_battery_dfn_params {
    uint32_t batch;      // B in [1, BM_BATTERY_DFN_MAX_BATCH]
    uint32_t n_steps;    // Nt in [1, BM_BATTERY_DFN_MAX_STEPS]
    uint32_t n_n;        // anode cells in [2, 32] (0 -> 10)
    uint32_t n_s;        // separator cells in [2, 32] (0 -> 6)
    uint32_t n_p;        // cathode cells in [2, 32] (0 -> 10), Nx <= 64
    uint32_t n_r;        // radial shells in [4, 16] (0 -> 8)
    uint32_t max_newton; // Newton outer iters per step (0 -> 12, <= 40)
    float dt;            // > 0 (s)
    float cs_n_max;      // > 0 (mol/m^3, 0 -> 30555.0f)
    float cs_p_max;      // > 0 (mol/m^3, 0 -> 51554.0f)
    float d_e;           // > 0 (m^2/s, 0 -> 7.5e-10f)
    float kappa_e;       // > 0 (S/m, 0 -> 1.1f)
    float t_plus;        // in (0, 1) (0 -> 0.363f)
    float eps_en;        // in (0, 1] (0 -> 0.30f)
    float eps_es;        // in (0, 1] (0 -> 0.40f)
    float eps_ep;        // in (0, 1] (0 -> 0.30f)
    float sigma_n;       // > 0 (S/m, 0 -> 100.0f)
    float sigma_p;       // > 0 (S/m, 0 -> 10.0f)
    float tol;           // >= 0 (0 -> 1e-5f)
    uint32_t threads;    // 0 = auto, <= BM_BATTERY_MAX_THREADS
    uint32_t flags;      // bitmask of BM_BATTERY_DFN_FLAG_*
} bm_battery_dfn_params;

// 3. Batched Electrochemical Impedance Spectroscopy (EIS) parameters.
//    cell_eis[b*8 + 0..7] = [r0, r_ct, q_dl, alpha_cpe, r_w, tau_w, r_ion,
//                            l_ind].
//    features_out[b*8 + 0..7] = [z_re_hf, z_re_lf, z_im_min, f_peak_hz,
//                                z_mag_max, phase_min_rad, r_pol_span,
//                                kk_rel_resid].
typedef struct bm_battery_eis_params {
    uint32_t batch;             // B in [1, BM_BATTERY_EIS_MAX_BATCH]
    uint32_t n_freqs;           // Nf in [1, BM_BATTERY_EIS_MAX_FREQS]
    bm_battery_eis_model model; // RANDLES, DE_LEVIE, or P2D_SPHERICAL
    uint32_t threads;           // 0 = auto, <= BM_BATTERY_MAX_THREADS
    uint32_t flags;             // bitmask of BM_BATTERY_EIS_FLAG_*
} bm_battery_eis_params;

// 4. Batched Calendar & Cycle Aging (SEI Growth + Lithium Plating) parameters.
//    cell_aging[b*12 + 0..11] = [l_sei0, q_cap0, r_int0, temp_k, c_rate_chg,
//                                c_rate_dis, dod, soc_avg, dt_cycle, l_lim,
//                                eta_sei, k_mult].
//    state_out[b*8 + 0..7] = [l_sei, soh, q_rem, r_int, lli, lam, q_plating,
//                             eol_cycle].
typedef struct bm_battery_aging_params {
    uint32_t batch;         // B in [1, BM_BATTERY_AGING_MAX_BATCH]
    uint32_t n_cycles;      // Nc in [1, BM_BATTERY_AGING_MAX_CYCLES]
    uint32_t sample_stride; // 0 = no trace, else [1, n_cycles]
    float k_sei_ref;        // >= 0 (m^2/s)
    float ea_sei;           // >= 0 (J/mol)
    float alpha_sei;        // in [0, 1]
    float k_pl_ref;         // >= 0 (Ah/s)
    float ea_pl;            // >= 0 (J/mol)
    float c_pl_crit;        // >= 0 (C-rate onset at t_ref)
    float k_lam;            // >= 0 (per-cycle mechanical LAM coefficient)
    float sei_cap_factor;   // >= 0 (Ah/m)
    float sei_res_factor;   // >= 0 (Ohm/m)
    float t_ref;            // > 0 (K, 0 -> 298.15f)
    float eol_soh;          // in (0, 1) (0 -> 0.80f)
    uint32_t threads;       // 0 = auto, <= BM_BATTERY_MAX_THREADS
    uint32_t flags;         // must be 0
} bm_battery_aging_params;

// 5. 3D Coupled Electro-Thermal Pack & 4-Stage Arrhenius Runaway parameters.
//    Spatial fields use z-major [Nz][Ny][Nx] layout (idx = (z*Ny + y)*Nx + x).
//    c_react_{in,out}[idx*4 + 0..3] = [c_sei, c_ne, c_pe, c_el] in [0, 1].
//    Optional elec_in[idx*4 + 0..3] = [i_vol, v_drop, dUdT, q_extra].
//    Optional pack_summary_out[8] = [t_mean, t_max, t_min, exo_j_per_kg,
//                                    therm_j_per_kg, runaway_frac,
//                                    runaway_count, max_q_exo].
typedef struct bm_battery_thermal3d_params {
    uint32_t nx;          // [4, 256]
    uint32_t ny;          // [4, 256]
    uint32_t nz;          // [4, 256], nx*ny*nz <= 4194304
    uint32_t n_steps;     // [1, 4096]
    float dt;             // > 0 (s)
    float dx;             // > 0 (m)
    float dy;             // > 0 (m)
    float dz;             // > 0 (m)
    float rho;            // > 0 (kg/m^3, 0 -> 2100.0f)
    float cp;             // > 0 (J/(kg*K), 0 -> 1000.0f)
    float kx;             // > 0 (W/(m*K), 0 -> 20.0f)
    float ky;             // > 0 (W/(m*K), 0 -> 20.0f)
    float kz;             // > 0 (W/(m*K), 0 -> 1.5f)
    float h_conv;         // >= 0 (volumetric cooling, W/(m^3*K))
    float h_face;         // >= 0 (face Robin convection, W/(m^2*K))
    float t_amb;          // > 0 (K, 0 -> 298.15f)
    float q_uniform;      // finite (uniform volumetric heating, W/m^3)
    uint32_t bc_type[6];  // bm_battery_thermal_bc per face
    float arrh_a[4];      // >= 0 (1/s)
    float arrh_ea[4];     // >= 0 (J/mol)
    float arrh_dh[4];     // >= 0 (J/kg, specific exothermic enthalpy)
    float t_runaway;      // > 0 (K, 0 -> 450.0f)
    uint32_t threads;     // 0 = auto, <= BM_BATTERY_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_battery_thermal3d_params;

// 6. Batched 2-RC Thevenin ECM + Joseph-Form EKF BMS Estimator parameters.
//    x0_in[b*3 + 0..2] = [soc0, v1_0, v2_0].
//    p0_in[b*6 + 0..5] = [P00, P01, P02, P11, P12, P22] (symmetric PSD).
//    ecm_cfg_in[b*12 + 0..11] = [q_nom_as, r0, r1, c1, r2, c2, q_soc, q_v1,
//                                q_v2, r_meas, eta_coul, soh_init].
//    state_out[b*12 + 0..11] = [soc, v1, v2, P00, P01, P02, P11, P12, P22,
//                               r0_est, soh_est, fault_count].
typedef struct bm_battery_bms_ekf_params {
    uint32_t batch;       // B in [1, BM_BATTERY_EKF_MAX_BATCH]
    uint32_t n_steps;     // Nt in [1, BM_BATTERY_EKF_MAX_STEPS]
    uint32_t n_ocv;       // 0 = analytical OCV, else [2, 256]
    float dt;             // > 0 (s)
    float nis_thresh;     // >= 0 (0 -> 9.0f)
    float r0_adapt_rate;  // >= 0 (online R0 tracking gain)
    float soh_adapt_rate; // >= 0 (online SoH tracking gain)
    float i_adapt_min;    // >= 0 (min |I| for adaptation, 0 -> 0.5f)
    uint32_t threads;     // 0 = auto, <= BM_BATTERY_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_battery_bms_ekf_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep zero-overhead MTLSharedEvent spin waits.
typedef struct bm_battery_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_battery_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_battery_spme_params bm_battery_spme_params_default(uint32_t batch,
                                                      uint32_t n_steps,
                                                      float dt);
bm_battery_dfn_params bm_battery_dfn_params_default(uint32_t batch,
                                                    uint32_t n_steps, float dt);
bm_battery_eis_params bm_battery_eis_params_default(uint32_t batch,
                                                    uint32_t n_freqs,
                                                    bm_battery_eis_model model);
bm_battery_aging_params bm_battery_aging_params_default(uint32_t batch,
                                                        uint32_t n_cycles);
bm_battery_thermal3d_params bm_battery_thermal3d_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dt);
bm_battery_bms_ekf_params bm_battery_bms_ekf_params_default(uint32_t batch,
                                                            uint32_t n_steps,
                                                            float dt);

bm_status bm_battery_spme_params_check(const bm_battery_spme_params *p);
bm_status bm_battery_dfn_params_check(const bm_battery_dfn_params *p);
bm_status bm_battery_eis_params_check(const bm_battery_eis_params *p);
bm_status bm_battery_aging_params_check(const bm_battery_aging_params *p);
bm_status
bm_battery_thermal3d_params_check(const bm_battery_thermal3d_params *p);
bm_status bm_battery_bms_ekf_params_check(const bm_battery_bms_ekf_params *p);

// Evaluates built-in analytical cathode U_p(y), anode U_n(x), and ECM OCV(z)
// curves and their exact derivatives (returns BM_ERR_NONFINITE / BM_ERR_RANGE
// on invalid stoichiometry).
bm_status bm_battery_ocv_cathode_f32(float y, float *u_out, float *du_out);
bm_status bm_battery_ocv_anode_f32(float x, float *u_out, float *du_out);
bm_status bm_battery_ocv_ecm_f32(float soc, float *u_out, float *du_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_battery_spme_f32(const float *cell_cfg, const float *i_app_in,
                                  float *v_out, float *cs_n_out,
                                  float *cs_p_out, float *ce_out,
                                  float *summary_out,
                                  const bm_battery_spme_params *params,
                                  bm_battery_info *info);

bm_status bm_cpu_battery_dfn_f32(const float *cell_cfg, const float *i_app_in,
                                 float *v_out, float *ce_out, float *phi_e_out,
                                 float *phi_s_out, float *j_out,
                                 float *cs_surf_out, float *summary_out,
                                 const bm_battery_dfn_params *params,
                                 bm_battery_info *info);

bm_status bm_cpu_battery_eis_f32(const float *cell_eis_in,
                                 const float *freq_hz_in, float *z_re_out,
                                 float *z_im_out, float *features_out,
                                 const bm_battery_eis_params *params,
                                 bm_battery_info *info);

bm_status bm_cpu_battery_aging_f32(const float *cell_aging_in, float *state_out,
                                   float *soh_trace_out,
                                   const bm_battery_aging_params *params,
                                   bm_battery_info *info);

bm_status bm_cpu_battery_thermal3d_f32(const float *t_in,
                                       const float *c_react_in,
                                       const float *elec_in, float *t_out,
                                       float *c_react_out, float *q_exo_out,
                                       float *pack_summary_out,
                                       const bm_battery_thermal3d_params *params,
                                       bm_battery_info *info);

bm_status bm_cpu_battery_bms_ekf_f32(const float *x0_in, const float *p0_in,
                                     const float *ecm_cfg_in,
                                     const float *i_meas_in,
                                     const float *v_meas_in,
                                     const float *ocv_table_in, float *soc_out,
                                     float *v_pred_out, float *nis_out,
                                     float *state_out,
                                     const bm_battery_bms_ekf_params *params,
                                     bm_battery_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Battery Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_battery bm_gpu_battery;

bm_status bm_gpu_battery_create(void *device, void *queue,
                                bm_battery_mode mode, bm_gpu_battery **out,
                                char *message, size_t message_size);
void bm_gpu_battery_free(bm_gpu_battery *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_BATTERY_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_battery_set_split(bm_gpu_battery *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// full M x M and M x N overlaps, PSO threadgroup/simdgroup invariants, and
// pre-allocate ALL scratch (UINT32_MAX per-buffer, 4 GiB total) BEFORE opening
// [cb computeCommandEncoder]. Recycle scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.

bm_status bm_gpu_battery_spme_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf cell_cfg,
    bm_battery_buf i_app_in, bm_battery_buf v_out, bm_battery_buf cs_n_out,
    bm_battery_buf cs_p_out, bm_battery_buf ce_out, bm_battery_buf summary_out,
    bm_battery_buf summary, const bm_battery_spme_params *params);

bm_status bm_gpu_battery_dfn_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf cell_cfg,
    bm_battery_buf i_app_in, bm_battery_buf v_out, bm_battery_buf ce_out,
    bm_battery_buf phi_e_out, bm_battery_buf phi_s_out, bm_battery_buf j_out,
    bm_battery_buf cs_surf_out, bm_battery_buf summary_out,
    bm_battery_buf summary, const bm_battery_dfn_params *params);

bm_status bm_gpu_battery_eis_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf cell_eis_in,
    bm_battery_buf freq_hz_in, bm_battery_buf z_re_out, bm_battery_buf z_im_out,
    bm_battery_buf features_out, bm_battery_buf summary,
    const bm_battery_eis_params *params);

bm_status bm_gpu_battery_aging_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf cell_aging_in,
    bm_battery_buf state_out, bm_battery_buf soh_trace_out,
    bm_battery_buf summary, const bm_battery_aging_params *params);

bm_status bm_gpu_battery_thermal3d_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf t_in,
    bm_battery_buf c_react_in, bm_battery_buf elec_in, bm_battery_buf t_out,
    bm_battery_buf c_react_out, bm_battery_buf q_exo_out,
    bm_battery_buf pack_summary_out, bm_battery_buf summary,
    const bm_battery_thermal3d_params *params);

bm_status bm_gpu_battery_bms_ekf_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf x0_in, bm_battery_buf p0_in,
    bm_battery_buf ecm_cfg_in, bm_battery_buf i_meas_in,
    bm_battery_buf v_meas_in, bm_battery_buf ocv_table_in,
    bm_battery_buf soc_out, bm_battery_buf v_pred_out, bm_battery_buf nis_out,
    bm_battery_buf state_out, bm_battery_buf summary,
    const bm_battery_bms_ekf_params *params);

// Synchronous operations honoring ctx's configured bm_battery_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_BATTERY_CPU and BM_BATTERY_HETERO with BM_ERR_ARG;
// accept MTLStorageModePrivate cleanly under BM_BATTERY_GPU and
// BM_BATTERY_AUTO (routing to GPU whenever any buffer is private). Safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_battery_spme_f32(bm_gpu_battery *ctx, bm_battery_buf cell_cfg,
                                  bm_battery_buf i_app_in, bm_battery_buf v_out,
                                  bm_battery_buf cs_n_out,
                                  bm_battery_buf cs_p_out,
                                  bm_battery_buf ce_out,
                                  bm_battery_buf summary_out,
                                  const bm_battery_spme_params *params,
                                  bm_battery_info *info);

bm_status bm_gpu_battery_dfn_f32(bm_gpu_battery *ctx, bm_battery_buf cell_cfg,
                                 bm_battery_buf i_app_in, bm_battery_buf v_out,
                                 bm_battery_buf ce_out,
                                 bm_battery_buf phi_e_out,
                                 bm_battery_buf phi_s_out, bm_battery_buf j_out,
                                 bm_battery_buf cs_surf_out,
                                 bm_battery_buf summary_out,
                                 const bm_battery_dfn_params *params,
                                 bm_battery_info *info);

bm_status bm_gpu_battery_eis_f32(bm_gpu_battery *ctx,
                                 bm_battery_buf cell_eis_in,
                                 bm_battery_buf freq_hz_in,
                                 bm_battery_buf z_re_out,
                                 bm_battery_buf z_im_out,
                                 bm_battery_buf features_out,
                                 const bm_battery_eis_params *params,
                                 bm_battery_info *info);

bm_status bm_gpu_battery_aging_f32(bm_gpu_battery *ctx,
                                   bm_battery_buf cell_aging_in,
                                   bm_battery_buf state_out,
                                   bm_battery_buf soh_trace_out,
                                   const bm_battery_aging_params *params,
                                   bm_battery_info *info);

bm_status bm_gpu_battery_thermal3d_f32(
    bm_gpu_battery *ctx, bm_battery_buf t_in, bm_battery_buf c_react_in,
    bm_battery_buf elec_in, bm_battery_buf t_out, bm_battery_buf c_react_out,
    bm_battery_buf q_exo_out, bm_battery_buf pack_summary_out,
    const bm_battery_thermal3d_params *params, bm_battery_info *info);

bm_status bm_gpu_battery_bms_ekf_f32(
    bm_gpu_battery *ctx, bm_battery_buf x0_in, bm_battery_buf p0_in,
    bm_battery_buf ecm_cfg_in, bm_battery_buf i_meas_in,
    bm_battery_buf v_meas_in, bm_battery_buf ocv_table_in,
    bm_battery_buf soc_out, bm_battery_buf v_pred_out, bm_battery_buf nis_out,
    bm_battery_buf state_out, const bm_battery_bms_ekf_params *params,
    bm_battery_info *info);

#ifdef __cplusplus
}
#endif

#endif
