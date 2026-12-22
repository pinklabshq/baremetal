// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_THERMO_H
#define BAREMETAL_THERMO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal computational thermodynamics, phase-equilibrium
// flash, stiff chemical kinetics, mixture transport, Gibbs equilibrium, and
// gray diffuse enclosure radiosity engine across 10-core pure normal-mode
// ARM64 NEON CPU (src/cpu_thermo.c), 20-core runtime-compiled Metal GPU
// kernels (src/gpu_thermo.m, MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution, with zero Apple compute framework calls:
//   1. Batched Peng-Robinson (PR76) & Soave-Redlich-Kwong (SRK72) cubic EOS
//      isothermal-isobaric (T, P, z) VLE flash with exact trigonometric /
//      Cardano compressibility roots, minimum Gibbs root selection, Michelsen
//      tangent-plane stability test, and safeguarded Newton Rachford-Rice +
//      GDEM-accelerated successive substitution.
//   2. Batched two-range NASA-7 species thermochemistry (Cp/R, H/RT, S/R,
//      G/RT) and reversible elementary, three-body, and Troe-falloff chemical
//      production rates satisfying exact microscopic reversibility and
//      elemental mass balance.
//   3. Batched stiff 0D constant-pressure or constant-volume autoignition
//      chemical kinetics reactor integrator using L-stable 2-stage
//      Rosenbrock-2 (Verwer ROS2) with exact analytical chemical Jacobian,
//      pivoted LU solve, and First-Law enthalpy / internal-energy Newton
//      conservation polish inside a single MTLCommandBuffer.
//   4. Batched Chapman-Enskog kinetic-theory multi-component gas transport
//      properties (Neufeld-Janzen-Aziz collision integrals, Wilke mixture
//      viscosity, Mathur-Todon-Saxena / Wassiljewa thermal conductivity,
//      symmetric binary diffusion matrix, Hirschfelder-Curtiss mixture-
//      averaged diffusion, and zero-sum Stefan-Maxwell corrected mass flux).
//   5. Batched NASA CEA element-potential Gibbs free energy minimization
//      equilibrium solver (constant-(T, P) and constant-(H, P) adiabatic
//      flame) using safeguarded logarithmic Newton-Raphson on the reduced
//      (E + 1) x (E + 1) / (E + 2) x (E + 2) symmetric system.
//   6. Batched gray diffuse thermal radiation enclosure radiosity and coupled
//      radiative-convective heat-transfer equilibrium with Dirichlet
//      temperature, Neumann heat-flux, and nonlinear T^4 + h*(T - T_inf)
//      convective boundary conditions.
//
// Physical constants (SI):
//   R_u   = 8.31446261815324 J / (mol * K)
//   P_ref = 101325.0 Pa (1 atm default standard pressure)
//   sigma = 5.670374419e-8 W / (m^2 * K^4)

#define BM_THERMO_MAX_THREADS 16u
#define BM_THERMO_MAX_SPECIES 32u
#define BM_THERMO_MAX_RXNS 256u
#define BM_THERMO_MAX_ELEMS 12u
#define BM_THERMO_MAX_SURFACES 512u
#define BM_THERMO_MAX_ITERS 500u
#define BM_THERMO_MAX_SUBSTEPS 4096u
#define BM_THERMO_NASA7_STRIDE 15u
#define BM_THERMO_SUMMARY_WORDS 8u

// Execution placement for bm_gpu_thermo.
typedef enum bm_thermo_mode {
    BM_THERMO_AUTO = 0,
    BM_THERMO_GPU = 1,
    BM_THERMO_CPU = 2,
    BM_THERMO_HETERO = 3
} bm_thermo_mode;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_thermo_buf {
    void *buf;
    size_t off;
} bm_thermo_buf;

// Cubic equation of state for VLE flash.
typedef enum bm_thermo_eos {
    BM_THERMO_EOS_PR = 0,  // Peng-Robinson (1976)
    BM_THERMO_EOS_SRK = 1  // Soave-Redlich-Kwong (1972)
} bm_thermo_eos;

// 1. Batched isothermal-isobaric cubic EOS VLE flash parameters.
typedef struct bm_thermo_vle_params {
    uint32_t batch;     // B >= 1 flash states
    uint32_t n_comp;    // C in [1, BM_THERMO_MAX_SPECIES]
    bm_thermo_eos eos;  // PR or SRK
    uint32_t max_iters; // 0 -> 100, <= BM_THERMO_MAX_ITERS
    float tol;          // 0.0f -> 1e-5f, in [0.0f, 0.1f]
    uint32_t threads;   // 0 = auto, <= BM_THERMO_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_thermo_vle_params;

// Reaction rate formulation for chemical kinetics.
typedef enum bm_thermo_rxn_type {
    BM_THERMO_RXN_ELEM = 0,       // Elementary reversible Arrhenius
    BM_THERMO_RXN_THREE_BODY = 1, // Three-body enhanced Arrhenius
    BM_THERMO_RXN_TROE = 2        // Lindemann / Troe pressure falloff
} bm_thermo_rxn_type;

// 2. Batched NASA-7 thermochemistry & Arrhenius/Troe chemical rates parameters.
// nasa7 layout: [n_species * 15] = [T_mid, a_low[0..6], a_high[0..6]].
// arrh / arrh_low layout: [n_rxns * 3] = [A_r (>0), b_r, E_a / R_u (K)].
// troe layout: [n_rxns * 4] = [a_troe, T3 (K), T1 (K), T2 (K, 0 if unused)].
typedef struct bm_thermo_chem_params {
    uint32_t batch;     // B >= 1 gas states
    uint32_t n_species; // K in [1, BM_THERMO_MAX_SPECIES]
    uint32_t n_rxns;    // R in [1, BM_THERMO_MAX_RXNS]
    float p_ref;        // standard pressure Pa (0.0f -> 101325.0f)
    uint32_t threads;   // 0 = auto, <= BM_THERMO_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_thermo_chem_params;

// Thermodynamic constraint for 0D homogeneous chemical reactor.
typedef enum bm_thermo_reactor_mode {
    BM_THERMO_REACTOR_CONST_P = 0, // Isobaric adiabatic (constant P, H)
    BM_THERMO_REACTOR_CONST_V = 1  // Isochoric adiabatic (constant rho, U)
} bm_thermo_reactor_mode;

// Optional flag for bm_thermo_reactor_params: allow deterministic local
// step-halving when an ignition substep exceeds 150 K temperature jump.
#define BM_THERMO_REACTOR_FLAG_ADAPTIVE 1u

// 3. Batched stiff 0D implicit Rosenbrock-2 reactor integrator parameters.
typedef struct bm_thermo_reactor_params {
    uint32_t batch;              // B >= 1 independent 0D reactors
    uint32_t n_species;          // K in [1, BM_THERMO_MAX_SPECIES]
    uint32_t n_rxns;             // R in [1, BM_THERMO_MAX_RXNS]
    uint32_t n_sub;              // N_sub in [1, BM_THERMO_MAX_SUBSTEPS]
    bm_thermo_reactor_mode mode; // CONST_P or CONST_V
    float dt;                    // residence time > 0.0f (seconds)
    float p_ref;                 // standard pressure Pa (0.0f -> 101325.0f)
    uint32_t threads;            // 0 = auto, <= BM_THERMO_MAX_THREADS
    uint32_t flags;              // 0 or BM_THERMO_REACTOR_FLAG_ADAPTIVE
} bm_thermo_reactor_params;

// Mixing rule for mixture thermal conductivity.
typedef enum bm_thermo_cond_rule {
    BM_THERMO_COND_MATHUR = 0,    // Mathur-Todon-Saxena (1967)
    BM_THERMO_COND_WASSILJEWA = 1 // Wassiljewa / Mason-Saxena using Wilke Phi
} bm_thermo_cond_rule;

// 4. Batched Chapman-Enskog multi-component gas transport parameters.
// mw in kg/mol, sigma in Angstrom (1e-10 m), eps_kb in K, cp_over_r >= 1.5.
typedef struct bm_thermo_transport_params {
    uint32_t batch;                // B >= 1 gas states
    uint32_t n_species;            // K in [1, BM_THERMO_MAX_SPECIES]
    bm_thermo_cond_rule cond_rule; // MATHUR or WASSILJEWA
    uint32_t threads;              // 0 = auto, <= BM_THERMO_MAX_THREADS
    uint32_t flags;                // must be 0
} bm_thermo_transport_params;

// Constraint mode for Gibbs free energy minimization.
typedef enum bm_thermo_gibbs_mode {
    BM_THERMO_GIBBS_TP = 0, // Constant (T, P) chemical equilibrium
    BM_THERMO_GIBBS_HP = 1  // Constant (H, P) adiabatic flame equilibrium
} bm_thermo_gibbs_mode;

// 5. Batched NASA CEA element-potential Gibbs equilibrium solver parameters.
// h_target (for HP mode) specifies target total enthalpy H / R_u [mol * K].
typedef struct bm_thermo_gibbs_params {
    uint32_t batch;            // B >= 1 equilibrium states
    uint32_t n_species;        // K in [2, BM_THERMO_MAX_SPECIES]
    uint32_t n_elems;          // E in [1, min(K, BM_THERMO_MAX_ELEMS)]
    bm_thermo_gibbs_mode mode; // TP or HP
    uint32_t max_iters;        // 0 -> 80, <= BM_THERMO_MAX_ITERS
    float tol;                 // 0.0f -> 1e-5f, in [0.0f, 0.1f]
    float p_ref;               // standard pressure Pa (0.0f -> 101325.0f)
    uint32_t threads;          // 0 = auto, <= BM_THERMO_MAX_THREADS
    uint32_t flags;            // must be 0
} bm_thermo_gibbs_params;

// Surface boundary condition for gray diffuse radiation enclosure.
typedef enum bm_thermo_rad_bc {
    BM_THERMO_RAD_SPEC_T = 0, // Specified temperature T_i = bc_val[i] (K)
    BM_THERMO_RAD_SPEC_Q = 1, // Specified net radiative flux q_i = bc_val[i] (W/m^2)
    BM_THERMO_RAD_CONV = 2    // Coupled q_rad + h*(T - T_inf) = q_gen (bc_val)
} bm_thermo_rad_bc;

// Flag for bm_thermo_rad_params: view_factors has shape [n_surf * n_surf]
// shared across all B enclosures instead of [batch * n_surf * n_surf].
#define BM_THERMO_RAD_FLAG_SHARED_VF 1u

// 6. Batched gray diffuse enclosure radiosity parameters.
typedef struct bm_thermo_rad_params {
    uint32_t batch;     // B >= 1 enclosures
    uint32_t n_surf;    // N in [2, BM_THERMO_MAX_SURFACES]
    uint32_t max_iters; // 0 -> 40, <= 200 (nonlinear Newton iterations)
    float tol;          // 0.0f -> 1e-5f, in [0.0f, 0.1f]
    uint32_t threads;   // 0 = auto, <= BM_THERMO_MAX_THREADS
    uint32_t flags;     // 0 or BM_THERMO_RAD_FLAG_SHARED_VF
} bm_thermo_rad_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback overhead.
typedef struct bm_thermo_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_thermo_info;

// ---------------------------------------------------------------------------
// Strict Parameter Validators (NONFINITE > RANGE priority)
// ---------------------------------------------------------------------------

bm_status bm_thermo_vle_params_check(const bm_thermo_vle_params *p);
bm_status bm_thermo_chem_params_check(const bm_thermo_chem_params *p);
bm_status bm_thermo_reactor_params_check(const bm_thermo_reactor_params *p);
bm_status bm_thermo_transport_params_check(const bm_thermo_transport_params *p);
bm_status bm_thermo_gibbs_params_check(const bm_thermo_gibbs_params *p);
bm_status bm_thermo_rad_params_check(const bm_thermo_rad_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_thermo_vle_flash_f32(
    const float *tc, const float *pc, const float *omega, const float *kij,
    const float *temp, const float *pres, const float *z_feed, float *beta_out,
    float *x_out, float *y_out, float *z_l_out, float *z_v_out,
    float *fug_err_out, const bm_thermo_vle_params *params,
    bm_thermo_info *info);

bm_status bm_cpu_thermo_chem_rates_f32(
    const float *nasa7, const float *mw, const float *nu_fwd,
    const float *nu_rev, const float *arrh, const uint32_t *rxn_type,
    const float *tb_eff, const float *arrh_low, const float *troe,
    const float *temp, const float *pres, const float *y_mass, float *wdot_out,
    float *cp_out, float *h_out, float *s_out, float *g_out, float *qdot_out,
    const bm_thermo_chem_params *params, bm_thermo_info *info);

bm_status bm_cpu_thermo_reactor_f32(
    const float *nasa7, const float *mw, const float *nu_fwd,
    const float *nu_rev, const float *arrh, const uint32_t *rxn_type,
    const float *tb_eff, const float *arrh_low, const float *troe,
    const float *temp_in, const float *pres_in, const float *y_in,
    float *temp_out, float *pres_out, float *y_out, float *h_err_out,
    const bm_thermo_reactor_params *params, bm_thermo_info *info);

bm_status bm_cpu_thermo_transport_f32(
    const float *mw, const float *sigma, const float *eps_kb,
    const float *cp_over_r, const float *temp, const float *pres,
    const float *x_mole, const float *grad_x, float *mu_out, float *lambda_out,
    float *dkm_out, float *dij_out, float *flux_out,
    const bm_thermo_transport_params *params, bm_thermo_info *info);

bm_status bm_cpu_thermo_gibbs_eq_f32(
    const float *nasa7, const float *elem_mat, const float *temp_in,
    const float *pres, const float *b_elem, const float *h_target, float *n_out,
    float *temp_out, float *gibbs_out, float *pi_out, uint32_t *iters_out,
    const bm_thermo_gibbs_params *params, bm_thermo_info *info);

bm_status bm_cpu_thermo_radiosity_f32(
    const float *view_factors, const float *area, const float *emissivity,
    const uint32_t *bc_type, const float *bc_val, const float *h_conv,
    const float *t_inf, float *j_out, float *q_out, float *t_out, float *g_out,
    const bm_thermo_rad_params *params, bm_thermo_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Thermo Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_thermo bm_gpu_thermo;

bm_status bm_gpu_thermo_create(void *device, void *queue, bm_thermo_mode mode,
                               bm_gpu_thermo **out, char *message,
                               size_t message_size);
void bm_gpu_thermo_free(bm_gpu_thermo *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_THERMO_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_thermo_set_split(bm_gpu_thermo *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every slot, guarded against 32-bit offset
// wraparound). Pre-allocate ALL scratch (enforcing UINT32_MAX per-buffer and
// 4 GiB total caps) and validate ALL bounds, device matches, full M x M and
// M x N overlaps, and exact PSO threadgroup / simdgroup limits BEFORE opening
// any compute encoder on cb. Recycle scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.
//
// Optional summary buffer (BM_THERMO_SUMMARY_WORDS 32-bit words = 32 bytes):
//   words[0..2] (float):    operation metrics (total / RMS / peak)
//   words[3]    (float):    status code: 0.0f = BM_OK,
//                           1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4]    (uint32_t): exact processed item count
//   words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//   words[6..7] (uint32_t): auxiliary / reserved (0)

bm_status bm_gpu_thermo_vle_flash_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf tc, bm_thermo_buf pc,
    bm_thermo_buf omega, bm_thermo_buf kij, bm_thermo_buf temp,
    bm_thermo_buf pres, bm_thermo_buf z_feed, bm_thermo_buf beta_out,
    bm_thermo_buf x_out, bm_thermo_buf y_out, bm_thermo_buf z_l_out,
    bm_thermo_buf z_v_out, bm_thermo_buf fug_err_out, bm_thermo_buf summary,
    const bm_thermo_vle_params *params);

bm_status bm_gpu_thermo_chem_rates_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf nasa7, bm_thermo_buf mw,
    bm_thermo_buf nu_fwd, bm_thermo_buf nu_rev, bm_thermo_buf arrh,
    bm_thermo_buf rxn_type, bm_thermo_buf tb_eff, bm_thermo_buf arrh_low,
    bm_thermo_buf troe, bm_thermo_buf temp, bm_thermo_buf pres,
    bm_thermo_buf y_mass, bm_thermo_buf wdot_out, bm_thermo_buf cp_out,
    bm_thermo_buf h_out, bm_thermo_buf s_out, bm_thermo_buf g_out,
    bm_thermo_buf qdot_out, bm_thermo_buf summary,
    const bm_thermo_chem_params *params);

bm_status bm_gpu_thermo_reactor_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf nasa7, bm_thermo_buf mw,
    bm_thermo_buf nu_fwd, bm_thermo_buf nu_rev, bm_thermo_buf arrh,
    bm_thermo_buf rxn_type, bm_thermo_buf tb_eff, bm_thermo_buf arrh_low,
    bm_thermo_buf troe, bm_thermo_buf temp_in, bm_thermo_buf pres_in,
    bm_thermo_buf y_in, bm_thermo_buf temp_out, bm_thermo_buf pres_out,
    bm_thermo_buf y_out, bm_thermo_buf h_err_out, bm_thermo_buf summary,
    const bm_thermo_reactor_params *params);

bm_status bm_gpu_thermo_transport_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf mw, bm_thermo_buf sigma,
    bm_thermo_buf eps_kb, bm_thermo_buf cp_over_r, bm_thermo_buf temp,
    bm_thermo_buf pres, bm_thermo_buf x_mole, bm_thermo_buf grad_x,
    bm_thermo_buf mu_out, bm_thermo_buf lambda_out, bm_thermo_buf dkm_out,
    bm_thermo_buf dij_out, bm_thermo_buf flux_out, bm_thermo_buf summary,
    const bm_thermo_transport_params *params);

bm_status bm_gpu_thermo_gibbs_eq_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf nasa7, bm_thermo_buf elem_mat,
    bm_thermo_buf temp_in, bm_thermo_buf pres, bm_thermo_buf b_elem,
    bm_thermo_buf h_target, bm_thermo_buf n_out, bm_thermo_buf temp_out,
    bm_thermo_buf gibbs_out, bm_thermo_buf pi_out, bm_thermo_buf iters_out,
    bm_thermo_buf summary, const bm_thermo_gibbs_params *params);

bm_status bm_gpu_thermo_radiosity_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf view_factors,
    bm_thermo_buf area, bm_thermo_buf emissivity, bm_thermo_buf bc_type,
    bm_thermo_buf bc_val, bm_thermo_buf h_conv, bm_thermo_buf t_inf,
    bm_thermo_buf j_out, bm_thermo_buf q_out, bm_thermo_buf t_out,
    bm_thermo_buf g_out, bm_thermo_buf summary,
    const bm_thermo_rad_params *params);

// Synchronous operations honoring ctx's configured bm_thermo_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_THERMO_CPU and BM_THERMO_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_THERMO_GPU and BM_THERMO_AUTO
// (routing directly to GPU even for 1-item inputs). Safe for concurrent
// callers sharing ctx.

bm_status bm_gpu_thermo_vle_flash_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf tc, bm_thermo_buf pc,
    bm_thermo_buf omega, bm_thermo_buf kij, bm_thermo_buf temp,
    bm_thermo_buf pres, bm_thermo_buf z_feed, bm_thermo_buf beta_out,
    bm_thermo_buf x_out, bm_thermo_buf y_out, bm_thermo_buf z_l_out,
    bm_thermo_buf z_v_out, bm_thermo_buf fug_err_out,
    const bm_thermo_vle_params *params, bm_thermo_info *info);

bm_status bm_gpu_thermo_chem_rates_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf nasa7, bm_thermo_buf mw,
    bm_thermo_buf nu_fwd, bm_thermo_buf nu_rev, bm_thermo_buf arrh,
    bm_thermo_buf rxn_type, bm_thermo_buf tb_eff, bm_thermo_buf arrh_low,
    bm_thermo_buf troe, bm_thermo_buf temp, bm_thermo_buf pres,
    bm_thermo_buf y_mass, bm_thermo_buf wdot_out, bm_thermo_buf cp_out,
    bm_thermo_buf h_out, bm_thermo_buf s_out, bm_thermo_buf g_out,
    bm_thermo_buf qdot_out, const bm_thermo_chem_params *params,
    bm_thermo_info *info);

bm_status bm_gpu_thermo_reactor_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf nasa7, bm_thermo_buf mw,
    bm_thermo_buf nu_fwd, bm_thermo_buf nu_rev, bm_thermo_buf arrh,
    bm_thermo_buf rxn_type, bm_thermo_buf tb_eff, bm_thermo_buf arrh_low,
    bm_thermo_buf troe, bm_thermo_buf temp_in, bm_thermo_buf pres_in,
    bm_thermo_buf y_in, bm_thermo_buf temp_out, bm_thermo_buf pres_out,
    bm_thermo_buf y_out, bm_thermo_buf h_err_out,
    const bm_thermo_reactor_params *params, bm_thermo_info *info);

bm_status bm_gpu_thermo_transport_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf mw, bm_thermo_buf sigma,
    bm_thermo_buf eps_kb, bm_thermo_buf cp_over_r, bm_thermo_buf temp,
    bm_thermo_buf pres, bm_thermo_buf x_mole, bm_thermo_buf grad_x,
    bm_thermo_buf mu_out, bm_thermo_buf lambda_out, bm_thermo_buf dkm_out,
    bm_thermo_buf dij_out, bm_thermo_buf flux_out,
    const bm_thermo_transport_params *params, bm_thermo_info *info);

bm_status bm_gpu_thermo_gibbs_eq_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf nasa7, bm_thermo_buf elem_mat,
    bm_thermo_buf temp_in, bm_thermo_buf pres, bm_thermo_buf b_elem,
    bm_thermo_buf h_target, bm_thermo_buf n_out, bm_thermo_buf temp_out,
    bm_thermo_buf gibbs_out, bm_thermo_buf pi_out, bm_thermo_buf iters_out,
    const bm_thermo_gibbs_params *params, bm_thermo_info *info);

bm_status bm_gpu_thermo_radiosity_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf view_factors, bm_thermo_buf area,
    bm_thermo_buf emissivity, bm_thermo_buf bc_type, bm_thermo_buf bc_val,
    bm_thermo_buf h_conv, bm_thermo_buf t_inf, bm_thermo_buf j_out,
    bm_thermo_buf q_out, bm_thermo_buf t_out, bm_thermo_buf g_out,
    const bm_thermo_rad_params *params, bm_thermo_info *info);

#ifdef __cplusplus
}
#endif

#endif
