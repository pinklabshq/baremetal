// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_AERO_H
#define BAREMETAL_AERO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Aerodynamics & Aeroelasticity engine
// across 10-core pure normal-mode ARM64 NEON CPU (src/cpu_aero.c), 20-core
// runtime-compiled Metal GPU (src/gpu_aero.m, MTLMathModeSafe), and zero-copy
// unified-memory concurrent GPU + CPU execution (BM_AERO_HETERO), with zero
// Apple compute framework dependencies:
//   1. 3D Horseshoe Vortex-Lattice Method (VLM): Biot-Savart AIC assembly with
//      Scully core regularization, batched multi-condition (alpha, beta,
//      p_hat, q_hat, r_hat, V_inf) no-penetration solve, Kutta-Joukowski
//      panel delta-Cp, lift/side/moment coefficients, and exact Trefftz-plane
//      induced drag & Oswald efficiency.
//   2. 2D Linear-Strength Airfoil Vortex-Panel Method: Lewis back-diagonal
//      second-kind nodal linear vortex sheet enforcing exact Kutta condition
//      (gamma_0 + gamma_N = 0), surface tangential velocity, incompressible /
//      Prandtl-Glauert / Karman-Tsien compressible Cp, circulation and
//      pressure-integrated Cl, pitching moment Cm_ref, and stagnation point.
//   3. Integral Viscous Boundary-Layer Solver: Blasius-calibrated Thwaites
//      laminar momentum quadrature, Michel transition criterion, RK4 coupled
//      Head turbulent entrainment ODEs with Ludwieg-Tillmann skin friction,
//      laminar/turbulent separation detection, and Squire-Young profile drag.
//   4. Nonlinear Prandtl Lifting-Line Wing Aerodynamics: Fourier-collocation
//      damped Newton-Raphson solver over cosine-clustered spanwise stations
//      with smooth stall roll-off or tabulated viscous section polars, exact
//      Glauert elliptic-wing limit, induced drag, viscous drag, and Oswald e.
//   5. Rotor, Propeller & Wind-Turbine Blade-Element Momentum Theory (BEMT):
//      Ning's globally convergent bracketed single-variable inflow residual
//      R(phi) = 0 solved via Dekker-Brent across wind-turbine (Buhl/Glauert
//      high-induction, Betz limit) and propeller/hover (V_inf >= 0, Figure of
//      Merit) regimes with Prandtl tip and hub loss factors.
//   6. Unsteady Theodorsen Aerodynamics & p-k Aeroelastic Flutter Solver:
//      phase-cancelled baremetal Bessel J0/J1/Y0/Y1 Theodorsen circulation
//      function C(k) = F(k) + i*G(k), Hassig p-k nonlinear aeroelastic
//      eigenvalue matching via Householder Hessenberg + Francis double-shift
//      QR and complex Rayleigh-Newton fixed-point refinement, and optional
//      multi-speed flutter boundary interpolation (U_f, omega_f).
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_AERO_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): max iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_AERO_MAX_THREADS 16u
#define BM_AERO_MAX_VLM_PANELS 4096u
#define BM_AERO_MAX_PANEL2D_N 512u
#define BM_AERO_MAX_BL_STATIONS 4096u
#define BM_AERO_MAX_LL_STATIONS 256u
#define BM_AERO_MAX_LL_POLAR 128u
#define BM_AERO_MAX_BEMT_STATIONS 512u
#define BM_AERO_MAX_FLUTTER_MODES 32u
#define BM_AERO_SUMMARY_WORDS 12u

// Execution placement for bm_gpu_aero.
typedef enum bm_aero_mode {
    BM_AERO_AUTO = 0,
    BM_AERO_GPU = 1,
    BM_AERO_CPU = 2,
    BM_AERO_HETERO = 3
} bm_aero_mode;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_aero_buf {
    void *buf;
    size_t off;
} bm_aero_buf;

// 1. 3D Horseshoe Vortex-Lattice Method (VLM) parameters.
//    Body axes: +x aft, +y starboard, +z up.
//    Bound vortex runs from v1_xyz[j] (port) to v2_xyz[j] (starboard) with
//    semi-infinite trailing filaments along +x.
//    cond[c*6 + 0..5] = [alpha_rad, beta_rad, p_hat, q_hat, r_hat, v_inf].
//    coeffs_out[c*8 + 0..7] = [CL, CDi, CY, Cl, Cm, Cn, e_oswald, lin_resid].
typedef struct bm_aero_vlm_params {
    uint32_t n_panels; // N in [1, BM_AERO_MAX_VLM_PANELS]
    uint32_t n_conds;  // C >= 1 flight conditions
    float s_ref;       // reference wing area > 0
    float b_ref;       // reference wingspan > 0
    float c_ref;       // reference mean aerodynamic chord > 0
    float x_ref;       // moment reference center x
    float y_ref;       // moment reference center y
    float z_ref;       // moment reference center z
    float core_rad;    // vortex core regularization >= 0 (0.0f -> 1e-5f)
    uint32_t threads;  // 0 = auto, <= BM_AERO_MAX_THREADS
    uint32_t flags;    // must be 0
} bm_aero_vlm_params;

// Compressibility correction law for 2D vortex-panel Cp.
typedef enum bm_aero_panel2d_comp {
    BM_AERO_COMP_INCOMP = 0,          // Incompressible Cp0 = 1 - (Vt/Vinf)^2
    BM_AERO_COMP_PRANDTL_GLAUERT = 1, // Cp = Cp0 / sqrt(1 - M^2)
    BM_AERO_COMP_KARMAN_TSIEN = 2     // Cp = Cp0 / (beta + M^2/(1+beta)*Cp0/2)
} bm_aero_panel2d_comp;

// Flag for bm_aero_panel2d_params: nodes_xy has shape [(n_panels + 1) * 2]
// shared across all batch cases instead of [batch * (n_panels + 1) * 2].
#define BM_AERO_PANEL2D_FLAG_SHARED_GEOM 1u

// 2. 2D Linear-Strength Airfoil Vortex-Panel parameters.
//    nodes_xy stores (x_k, y_k) ordered clockwise from lower TE -> LE ->
//    upper TE (N + 1 nodes forming N panels).
//    coeffs_out[b*8 + 0..7] = [cl_circ, cl_cp, cm_ref, x_stag, y_stag,
//                              kutta_err, lin_resid, chord].
typedef struct bm_aero_panel2d_params {
    uint32_t batch;            // B >= 1 airfoil cases
    uint32_t n_panels;         // N in [4, BM_AERO_MAX_PANEL2D_N]
    bm_aero_panel2d_comp comp; // INCOMP, PRANDTL_GLAUERT, or KARMAN_TSIEN
    float x_ref;               // pitching moment center x (default 0.25f)
    float y_ref;               // pitching moment center y (default 0.0f)
    uint32_t threads;          // 0 = auto, <= BM_AERO_MAX_THREADS
    uint32_t flags;            // 0 or BM_AERO_PANEL2D_FLAG_SHARED_GEOM
} bm_aero_panel2d_params;

// 3. Integral Viscous Boundary-Layer (Thwaites + Michel + Head RK4 +
//    Squire-Young) parameters.
//    s_arc[B, S] strictly increasing >= 0; ue[B, S] >= 0 (> 0 for k >= 1).
//    summary_out[b*8 + 0..7] = [cd_squire_young, s_tr, s_sep, cf_int,
//                               theta_te, h_te, regime_code, sep_flag].
typedef struct bm_aero_bl_params {
    uint32_t batch;      // B >= 1 surface marches
    uint32_t n_stations; // S in [2, BM_AERO_MAX_BL_STATIONS]
    float h_sep_turb;    // 0.0f -> 2.4f, else in [1.8f, 4.0f]
    float x_tr_forced;   // 0.0f = natural Michel transition; > 0 forced s_tr
    uint32_t threads;    // 0 = auto, <= BM_AERO_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_aero_bl_params;

// 4. Nonlinear Prandtl Lifting-Line Wing Aerodynamics parameters.
//    Cosine-clustered spanwise stations theta_k = (k + 1) * pi / (M + 1).
//    wing_cfg[b*8 + 0..7] = [span_b (>0), v_inf (>0), alpha_rad, a0 (>0),
//                            alpha_l0, stall_k (>=0), cd0 (>=0), cd2 (>=0)].
//    wing_out[b*8 + 0..7] = [CL, CDi, CD_visc, e_oswald, AR, S_ref,
//                            max_resid, iters].
typedef struct bm_aero_ll_params {
    uint32_t batch;      // B >= 1 wings
    uint32_t n_stations; // M in [4, BM_AERO_MAX_LL_STATIONS]
    uint32_t n_polar;    // 0 = analytic stall polar, else [2, MAX_LL_POLAR]
    uint32_t max_iters;  // 0 -> 40, <= 200
    float tol;           // 0.0f -> 1e-5f, in [0.0f, 0.1f]
    uint32_t threads;    // 0 = auto, <= BM_AERO_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_aero_ll_params;

// Operating regime for Blade-Element Momentum Theory (BEMT).
typedef enum bm_aero_bemt_regime {
    BM_AERO_BEMT_TURBINE = 0,  // Wind turbine extraction (Buhl/Glauert, Betz)
    BM_AERO_BEMT_PROPELLER = 1 // Propeller / hovering rotor (V_inf >= 0, FM)
} bm_aero_bemt_regime;

// Flag for bm_aero_bemt_params: omit Prandtl tip/hub loss (F = 1) to verify
// ideal actuator-disk Betz and hover Figure-of-Merit limits.
#define BM_AERO_BEMT_FLAG_NO_TIP_LOSS 1u

// 5. Rotor, Propeller & Wind-Turbine BEMT parameters.
//    blade[j*8 + 0..7] = [r, dr, chord, twist_rad, cl0, cla, cd0, cd2].
//    polar_stall (optional, 4 floats): [alpha_stall, width, cl_post, cd_post].
//    op[b*4 + 0..3] = [v_inf, omega (>0), pitch_rad, rho (>0)].
//    perf_out[b*8 + 0..7] = [T, Q, P, CT, CQ, CP, eta_or_fm, max_resid].
typedef struct bm_aero_bemt_params {
    uint32_t batch;             // B >= 1 operating conditions
    uint32_t n_stations;        // N_r in [2, BM_AERO_MAX_BEMT_STATIONS]
    uint32_t n_blades;          // N_b in [1, 32]
    bm_aero_bemt_regime regime; // TURBINE or PROPELLER
    float r_hub;                // hub radius >= 0, < r_tip
    float r_tip;                // tip radius > r_hub
    uint32_t max_iters;         // 0 -> 60, <= 200
    float tol;                  // 0.0f -> 1e-6f, in [0.0f, 1e-2f]
    uint32_t threads;           // 0 = auto, <= BM_AERO_MAX_THREADS
    uint32_t flags;             // 0 or BM_AERO_BEMT_FLAG_NO_TIP_LOSS
} bm_aero_bemt_params;

// Flag for bm_aero_flutter_params: structural and aerodynamic matrices
// (M, C, K, Q0, Q1, Q2, Qc, Qc1) have shape [n_modes * n_modes] shared across
// all batch items instead of [batch * n_modes * n_modes].
#define BM_AERO_FLUTTER_FLAG_SHARED_MATS 1u

// 6. Unsteady Theodorsen & p-k Aeroelastic Flutter parameters.
//    Q(k) = Q0 + i*k*Q1 - k^2*Q2 + C(k)*(Qc + i*k*Qc1).
//    flight[b*4 + 0..3] = [u_speed (>0), rho (>=0), semichord_b (>0), 0.0f].
//    flutter_out[(B / n_speeds)*4]:
//      n_speeds >= 2: [u_flutter (-1 if stable), omega_f, k_f, crit_mode]
//      n_speeds == 1: [g_max, omega_crit, k_crit, crit_mode]
typedef struct bm_aero_flutter_params {
    uint32_t batch;     // B >= 1 flight points (divisible by n_speeds)
    uint32_t n_modes;   // Nm in [1, BM_AERO_MAX_FLUTTER_MODES]
    uint32_t n_speeds;  // 0 -> 1; >= 2 groups consecutive speeds into sweeps
    uint32_t max_iters; // 0 -> 20, <= 100
    float tol;          // 0.0f -> 1e-5f, in [0.0f, 0.1f]
    uint32_t threads;   // 0 = auto, <= BM_AERO_MAX_THREADS
    uint32_t flags;     // 0 or BM_AERO_FLUTTER_FLAG_SHARED_MATS
} bm_aero_flutter_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep steady-state MTLSharedEvent spin waits without timestamp
// readback overhead.
typedef struct bm_aero_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_aero_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_aero_vlm_params bm_aero_vlm_params_default(uint32_t n_panels,
                                              uint32_t n_conds, float s_ref,
                                              float b_ref, float c_ref);
bm_aero_panel2d_params bm_aero_panel2d_params_default(
    uint32_t batch, uint32_t n_panels, bm_aero_panel2d_comp comp);
bm_aero_bl_params bm_aero_bl_params_default(uint32_t batch,
                                            uint32_t n_stations);
bm_aero_ll_params bm_aero_ll_params_default(uint32_t batch,
                                            uint32_t n_stations);
bm_aero_bemt_params bm_aero_bemt_params_default(uint32_t batch,
                                                uint32_t n_stations,
                                                uint32_t n_blades,
                                                bm_aero_bemt_regime regime,
                                                float r_hub, float r_tip);
bm_aero_flutter_params bm_aero_flutter_params_default(uint32_t batch,
                                                      uint32_t n_modes);

bm_status bm_aero_vlm_params_check(const bm_aero_vlm_params *p);
bm_status bm_aero_panel2d_params_check(const bm_aero_panel2d_params *p);
bm_status bm_aero_bl_params_check(const bm_aero_bl_params *p);
bm_status bm_aero_ll_params_check(const bm_aero_ll_params *p);
bm_status bm_aero_bemt_params_check(const bm_aero_bemt_params *p);
bm_status bm_aero_flutter_params_check(const bm_aero_flutter_params *p);

// Evaluates Theodorsen's circulation function C(k) = F(k) + i*G(k) in float32
// for reduced frequency k >= 0 (returns BM_ERR_NONFINITE / BM_ERR_RANGE on
// invalid k).
bm_status bm_aero_theodorsen_f32(float k, float *f_out, float *g_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_aero_vlm_f32(const float *v1_xyz, const float *v2_xyz,
                              const float *cp_xyz, const float *nrm_xyz,
                              const float *area, const float *cond,
                              float *gamma_out, float *dcp_out,
                              float *coeffs_out, float *aic_out,
                              const bm_aero_vlm_params *params,
                              bm_aero_info *info);

bm_status bm_cpu_aero_panel2d_f32(const float *nodes_xy, const float *alpha_rad,
                                  const float *mach, float *gamma_out,
                                  float *vt_out, float *cp_out,
                                  float *coeffs_out,
                                  const bm_aero_panel2d_params *params,
                                  bm_aero_info *info);

bm_status bm_cpu_aero_bl_f32(const float *s_arc, const float *ue,
                             const float *re_num, float *theta_out,
                             float *h_out, float *cf_out, float *summary_out,
                             const bm_aero_bl_params *params,
                             bm_aero_info *info);

bm_status bm_cpu_aero_lifting_line_f32(
    const float *chord, const float *twist, const float *wing_cfg,
    const float *polar_alpha, const float *polar_cl, const float *polar_cd,
    float *gamma_out, float *alpha_eff_out, float *cl_sec_out,
    float *cdi_sec_out, float *wing_out, const bm_aero_ll_params *params,
    bm_aero_info *info);

bm_status bm_cpu_aero_bemt_f32(const float *blade, const float *polar_stall,
                               const float *op, float *phi_out, float *a_out,
                               float *ap_out, float *dt_out, float *dq_out,
                               float *perf_out,
                               const bm_aero_bemt_params *params,
                               bm_aero_info *info);

bm_status bm_cpu_aero_flutter_pk_f32(
    const float *M, const float *C, const float *K, const float *Q0,
    const float *Q1, const float *Q2, const float *Qc, const float *Qc1,
    const float *flight, float *omega_out, float *damp_out, float *k_out,
    float *ck_out, float *flutter_out, const bm_aero_flutter_params *params,
    bm_aero_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Aero Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_aero bm_gpu_aero;

bm_status bm_gpu_aero_create(void *device, void *queue, bm_aero_mode mode,
                             bm_gpu_aero **out, char *message,
                             size_t message_size);
void bm_gpu_aero_free(bm_gpu_aero *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_AERO_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_aero_set_split(bm_gpu_aero *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// full M x M and M x N overlaps, PSO threadgroup/simdgroup invariants, and
// pre-allocate ALL scratch (enforcing UINT32_MAX per-buffer & 4 GiB total
// caps) BEFORE opening [cb computeCommandEncoder]. Recycle scratch via a
// per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries):
//   - vlm_f32_encode:          gamma_out (C*N*4 B), dcp_out (C*N*4 B, opt),
//                              coeffs_out (C*8*4 B), aic_out (N*N*4 B, opt),
//                              summary (48 B, opt)
//   - panel2d_f32_encode:      gamma_out (B*(N+1)*4 B), vt_out (B*N*4 B, opt),
//                              cp_out (B*N*4 B), coeffs_out (B*8*4 B),
//                              summary (48 B, opt)
//   - bl_f32_encode:           theta_out (B*S*4 B), h_out (B*S*4 B),
//                              cf_out (B*S*4 B), summary_out (B*8*4 B),
//                              summary (48 B, opt)
//   - lifting_line_f32_encode: gamma_out (B*M*4 B),
//                              alpha_eff_out (B*M*4 B, opt),
//                              cl_sec_out (B*M*4 B, opt),
//                              cdi_sec_out (B*M*4 B, opt),
//                              wing_out (B*8*4 B), summary (48 B, opt)
//   - bemt_f32_encode:         phi_out (B*Nr*4 B), a_out (B*Nr*4 B, opt),
//                              ap_out (B*Nr*4 B, opt), dt_out (B*Nr*4 B, opt),
//                              dq_out (B*Nr*4 B, opt), perf_out (B*8*4 B),
//                              summary (48 B, opt)
//   - flutter_pk_f32_encode:   omega_out (B*Nm*4 B), damp_out (B*Nm*4 B),
//                              k_out (B*Nm*4 B, opt), ck_out (B*Nm*2*4 B, opt),
//                              flutter_out ((B/n_speeds)*4*4 B, opt),
//                              summary (48 B, opt)

bm_status bm_gpu_aero_vlm_f32_encode(
    bm_gpu_aero *ctx, void *cb, bm_aero_buf v1_xyz, bm_aero_buf v2_xyz,
    bm_aero_buf cp_xyz, bm_aero_buf nrm_xyz, bm_aero_buf area, bm_aero_buf cond,
    bm_aero_buf gamma_out, bm_aero_buf dcp_out, bm_aero_buf coeffs_out,
    bm_aero_buf aic_out, bm_aero_buf summary, const bm_aero_vlm_params *params);

bm_status bm_gpu_aero_panel2d_f32_encode(
    bm_gpu_aero *ctx, void *cb, bm_aero_buf nodes_xy, bm_aero_buf alpha_rad,
    bm_aero_buf mach, bm_aero_buf gamma_out, bm_aero_buf vt_out,
    bm_aero_buf cp_out, bm_aero_buf coeffs_out, bm_aero_buf summary,
    const bm_aero_panel2d_params *params);

bm_status bm_gpu_aero_bl_f32_encode(bm_gpu_aero *ctx, void *cb,
                                    bm_aero_buf s_arc, bm_aero_buf ue,
                                    bm_aero_buf re_num, bm_aero_buf theta_out,
                                    bm_aero_buf h_out, bm_aero_buf cf_out,
                                    bm_aero_buf summary_out,
                                    bm_aero_buf summary,
                                    const bm_aero_bl_params *params);

bm_status bm_gpu_aero_lifting_line_f32_encode(
    bm_gpu_aero *ctx, void *cb, bm_aero_buf chord, bm_aero_buf twist,
    bm_aero_buf wing_cfg, bm_aero_buf polar_alpha, bm_aero_buf polar_cl,
    bm_aero_buf polar_cd, bm_aero_buf gamma_out, bm_aero_buf alpha_eff_out,
    bm_aero_buf cl_sec_out, bm_aero_buf cdi_sec_out, bm_aero_buf wing_out,
    bm_aero_buf summary, const bm_aero_ll_params *params);

bm_status bm_gpu_aero_bemt_f32_encode(
    bm_gpu_aero *ctx, void *cb, bm_aero_buf blade, bm_aero_buf polar_stall,
    bm_aero_buf op, bm_aero_buf phi_out, bm_aero_buf a_out, bm_aero_buf ap_out,
    bm_aero_buf dt_out, bm_aero_buf dq_out, bm_aero_buf perf_out,
    bm_aero_buf summary, const bm_aero_bemt_params *params);

bm_status bm_gpu_aero_flutter_pk_f32_encode(
    bm_gpu_aero *ctx, void *cb, bm_aero_buf M, bm_aero_buf C, bm_aero_buf K,
    bm_aero_buf Q0, bm_aero_buf Q1, bm_aero_buf Q2, bm_aero_buf Qc,
    bm_aero_buf Qc1, bm_aero_buf flight, bm_aero_buf omega_out,
    bm_aero_buf damp_out, bm_aero_buf k_out, bm_aero_buf ck_out,
    bm_aero_buf flutter_out, bm_aero_buf summary,
    const bm_aero_flutter_params *params);

// Synchronous operations honoring ctx's configured bm_aero_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_AERO_CPU and BM_AERO_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_AERO_GPU and BM_AERO_AUTO (routing to
// GPU whenever any buffer is private). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_aero_vlm_f32(bm_gpu_aero *ctx, bm_aero_buf v1_xyz,
                              bm_aero_buf v2_xyz, bm_aero_buf cp_xyz,
                              bm_aero_buf nrm_xyz, bm_aero_buf area,
                              bm_aero_buf cond, bm_aero_buf gamma_out,
                              bm_aero_buf dcp_out, bm_aero_buf coeffs_out,
                              bm_aero_buf aic_out,
                              const bm_aero_vlm_params *params,
                              bm_aero_info *info);

bm_status bm_gpu_aero_panel2d_f32(bm_gpu_aero *ctx, bm_aero_buf nodes_xy,
                                  bm_aero_buf alpha_rad, bm_aero_buf mach,
                                  bm_aero_buf gamma_out, bm_aero_buf vt_out,
                                  bm_aero_buf cp_out, bm_aero_buf coeffs_out,
                                  const bm_aero_panel2d_params *params,
                                  bm_aero_info *info);

bm_status bm_gpu_aero_bl_f32(bm_gpu_aero *ctx, bm_aero_buf s_arc,
                             bm_aero_buf ue, bm_aero_buf re_num,
                             bm_aero_buf theta_out, bm_aero_buf h_out,
                             bm_aero_buf cf_out, bm_aero_buf summary_out,
                             const bm_aero_bl_params *params,
                             bm_aero_info *info);

bm_status bm_gpu_aero_lifting_line_f32(
    bm_gpu_aero *ctx, bm_aero_buf chord, bm_aero_buf twist,
    bm_aero_buf wing_cfg, bm_aero_buf polar_alpha, bm_aero_buf polar_cl,
    bm_aero_buf polar_cd, bm_aero_buf gamma_out, bm_aero_buf alpha_eff_out,
    bm_aero_buf cl_sec_out, bm_aero_buf cdi_sec_out, bm_aero_buf wing_out,
    const bm_aero_ll_params *params, bm_aero_info *info);

bm_status bm_gpu_aero_bemt_f32(bm_gpu_aero *ctx, bm_aero_buf blade,
                               bm_aero_buf polar_stall, bm_aero_buf op,
                               bm_aero_buf phi_out, bm_aero_buf a_out,
                               bm_aero_buf ap_out, bm_aero_buf dt_out,
                               bm_aero_buf dq_out, bm_aero_buf perf_out,
                               const bm_aero_bemt_params *params,
                               bm_aero_info *info);

bm_status bm_gpu_aero_flutter_pk_f32(
    bm_gpu_aero *ctx, bm_aero_buf M, bm_aero_buf C, bm_aero_buf K,
    bm_aero_buf Q0, bm_aero_buf Q1, bm_aero_buf Q2, bm_aero_buf Qc,
    bm_aero_buf Qc1, bm_aero_buf flight, bm_aero_buf omega_out,
    bm_aero_buf damp_out, bm_aero_buf k_out, bm_aero_buf ck_out,
    bm_aero_buf flutter_out, const bm_aero_flutter_params *params,
    bm_aero_info *info);

#ifdef __cplusplus
}
#endif

#endif
