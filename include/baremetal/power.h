// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_POWER_H
#define BAREMETAL_POWER_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine bulk electric power systems and transmission grid simulation
// engine across 10-core pure normal-mode ARM64 NEON CPU, runtime-compiled
// Metal GPU (MTLMathModeSafe), and unified-memory concurrent execution
// (BM_POWER_HETERO), with zero Apple compute framework dependencies:
//
//   1. Exact Sparse Complex Bus Admittance (Y_bus) Assembly & Batched
//      Kirchhoff Power-Mismatch Evaluation (bm_{cpu,gpu}_power_ybus_mismatch_f32):
//      Assembles sparse CSR complex admittance Y_bus = G + jB from transmission
//      line pi-models (R, X, B_sh), off-nominal tap-changing phase-shifting
//      transformers (a * exp(j * phi)), and bus shunts (G_s + j B_s), and
//      evaluates batched complex power injections S_i = V_i * conj((Y_bus V)_i)
//      and exact PQ/PV/Slack active/reactive mismatches (dP_i, dQ_i) across B
//      operating scenarios in parallel.
//
//   2. Single-Command-Buffer Full Polar Newton-Raphson & Stott-Alsac
//      Fast-Decoupled (XB / BX) AC Power Flow (bm_{cpu,gpu}_power_acpf_f32):
//      Solves full nonlinear AC power flow with PV-to-PQ reactive-power limit
//      (Q_min / Q_max) switching, damped exact polar Newton-Raphson Jacobian
//      assembly and pivoted LU solve, and Stott-Alsac Fast-Decoupled Load Flow
//      (constant B' and B'' factors reused across iterations and scenarios)
//      across B stochastic operating scenarios inside one command buffer.
//
//   3. Whole-Machine Exact Sherman-Morrison-Woodbury N-1 Line-Outage
//      Contingency & LODF/PTDF Security Screening
//      (bm_{cpu,gpu}_power_contingency_n1_f32):
//      Screens K single-branch (N-1) outages across an N-bus, M-branch grid
//      and B base-case load scenarios, computing exact PTDF and LODF factors
//      with deterministic bridge-line islanding detection (|1 - PTDF_kk| < tol),
//      post-contingency branch flows, thermal loading ratios, overload counts,
//      and IEEE performance-index severity rankings.
//
//   4. Single-Command-Buffer Batched DC Optimal Power Flow (DC-OPF,
//      bm_{cpu,gpu}_power_dcopf_f32):
//      Solves quadratic- and linear-cost economic dispatch subject to exact
//      nodal DC power balance, per-scenario generator output/ramp bounds, and
//      transmission line thermal limits via scale-normalized pre-factored ADMM,
//      outputting optimal dispatch p_g*, bus phase angles theta*, branch flows,
//      congestion flags, exact Locational Marginal Prices (LMP), and KKT
//      primal/dual residuals.
//
//   5. Whole-Machine Batched Multi-Machine Electromechanical Generator
//      Swing-Equation Transient Stability
//      (bm_{cpu,gpu}_power_transient_swing_f32):
//      Integrates B fault/clearing contingency scenarios in parallel across G
//      synchronous generators with Kron-reduced pre-fault / during-fault /
//      post-fault network admittance switching at exact clearing time t_clear
//      via classical RK4 or symplectic Velocity-Verlet inside one command
//      buffer, outputting rotor angles, speeds, synchronism stability flags,
//      critical-clearing angle margins, and Hamiltonian transient energy.
//
//   6. Batched Symmetrical-Component 3-Phase & Single-Line-to-Ground (SLG)
//      Short-Circuit Fault Analysis (bm_{cpu,gpu}_power_short_circuit_f32):
//      Computes exact Thevenin bus sequence impedances, balanced 3-phase and
//      unbalanced SLG fault currents, Fortescue phase-domain post-fault bus
//      voltages, voltage-sag bus counts, minimum retained voltages, and peak
//      healthy-phase overvoltages across all N faulted buses in parallel.
//
// Status priority:
//   - Structural / NULL / alignment / bounds / overlap errors return
//     BM_ERR_ARG.
//   - Descriptor non-finite floats return BM_ERR_NONFINITE before checking
//     descriptor range bounds (BM_ERR_RANGE).
//   - Buffer data validation strictly prioritizes BM_ERR_NONFINITE over
//     BM_ERR_RANGE across all modes and whether info is NULL or non-NULL.

#define BM_POWER_MAX_THREADS 16u
#define BM_POWER_MAX_BUSES 65536u
#define BM_POWER_MAX_BRANCHES 262144u
#define BM_POWER_MAX_SCENARIOS 4096u
#define BM_POWER_MAX_ACPF_BUSES 512u
#define BM_POWER_MAX_ACPF_ITERS 128u
#define BM_POWER_MAX_DCOPF_BUSES 512u
#define BM_POWER_MAX_DCOPF_GENS 512u
#define BM_POWER_MAX_DCOPF_BRANCHES 2048u
#define BM_POWER_MAX_DCOPF_ITERS 2048u
#define BM_POWER_MAX_GENS 2048u
#define BM_POWER_MAX_SWING_STEPS 4096u
#define BM_POWER_MAX_SWING_BANKS 64u
#define BM_POWER_MAX_SC_BUSES 8192u
#define BM_POWER_SUMMARY_FLOATS 4u

// Enforces reactive-power limits [q_min, q_max] on PV buses (PV-to-PQ
// switching) during AC power flow.
#define BM_POWER_ACPF_ENFORCE_QLIM (1u << 0)

// Marks a generator as an infinite bus (fixed rotor angle and zero speed
// deviation) during transient stability integration.
#define BM_POWER_GEN_INFINITE (1u << 0)

typedef enum bm_power_mode {
    BM_POWER_AUTO = 0,
    BM_POWER_GPU = 1,
    BM_POWER_CPU = 2,
    BM_POWER_HETERO = 3
} bm_power_mode;

typedef enum bm_power_bus_type {
    BM_POWER_BUS_PQ = 0,
    BM_POWER_BUS_PV = 1,
    BM_POWER_BUS_SLACK = 2
} bm_power_bus_type;

typedef enum bm_power_acpf_algo {
    BM_POWER_ACPF_NR = 0,
    BM_POWER_ACPF_FDLF_XB = 1,
    BM_POWER_ACPF_FDLF_BX = 2
} bm_power_acpf_algo;

typedef enum bm_power_integ {
    BM_POWER_INTEG_RK4 = 0,
    BM_POWER_INTEG_VERLET = 1
} bm_power_integ;

typedef enum bm_power_fault_type {
    BM_POWER_FAULT_3PH = 0,
    BM_POWER_FAULT_SLG = 1,
    BM_POWER_FAULT_BOTH = 2
} bm_power_fault_type;

// Threads (0 = every performance core; > BM_POWER_MAX_THREADS -> BM_ERR_RANGE)
// and flags (must be 0). Passing NULL selects defaults.
typedef struct bm_power_params {
    uint32_t threads;
    uint32_t flags;
} bm_power_params;

// Synchronous diagnostics filled when info != NULL. Pass NULL in timed loops
// to avoid synchronous GPU timestamp waits.
typedef struct bm_power_info {
    uint64_t gpu_items;
    uint64_t cpu_items;
    double gpu_ns;
    double output_rms;
    double output_peak;
    double max_mismatch;
    uint32_t converged_count;
    uint32_t max_iters_used;
    uint32_t island_count;
    uint32_t overloaded_scenarios;
    double max_loading_ratio;
    double total_dispatch_cost;
    double max_primal_res;
    double max_dual_res;
    uint32_t stable_count;
    double max_angle_spread;
    double max_fault_current_3ph;
    double max_fault_current_slg;
} bm_power_info;

// One AC transmission line or off-nominal tap/phase-shifting transformer
// branch (32 bytes).
typedef struct bm_power_branch {
    uint32_t from_bus;
    uint32_t to_bus;
    float r;
    float x;
    float b_sh;
    float tap;
    float shift;
    float f_max;
} bm_power_branch;

// 1. Sparse CSR Y_bus assembly and batched Kirchhoff power-mismatch descriptor.
typedef struct bm_power_ybus_desc {
    uint32_t n_buses;
    uint32_t n_branches;
    uint32_t nnz;
    uint32_t n_scenarios;
    uint32_t flags;
} bm_power_ybus_desc;

// 2. Polar Newton-Raphson & Stott-Alsac Fast-Decoupled AC power flow descriptor.
typedef struct bm_power_acpf_desc {
    uint32_t n_buses;
    uint32_t n_branches;
    uint32_t nnz;
    uint32_t n_scenarios;
    bm_power_acpf_algo algo;
    uint32_t max_iters;
    float tol;
    float min_v;
    float max_v;
    uint32_t flags;
} bm_power_acpf_desc;

// 3. Sherman-Morrison-Woodbury N-1 contingency & LODF/PTDF screening descriptor.
typedef struct bm_power_cont_desc {
    uint32_t n_buses;
    uint32_t n_branches;
    uint32_t n_outages;
    uint32_t n_scenarios;
    uint32_t slack_bus;
    float island_tol;
    uint32_t flags;
} bm_power_cont_desc;

// 4. Batched DC Optimal Power Flow (DC-OPF) economic dispatch descriptor.
typedef struct bm_power_dcopf_desc {
    uint32_t n_buses;
    uint32_t n_branches;
    uint32_t n_gens;
    uint32_t n_scenarios;
    uint32_t slack_bus;
    uint32_t max_iters;
    float tol;
    float rho;
    float alpha;
    uint32_t flags;
} bm_power_dcopf_desc;

// 5. Batched multi-machine generator swing-equation transient stability
// descriptor.
typedef struct bm_power_swing_desc {
    uint32_t n_gens;
    uint32_t n_scenarios;
    uint32_t n_steps;
    uint32_t n_y_banks;
    bm_power_integ integ;
    float dt;
    uint32_t flags;
} bm_power_swing_desc;

// 6. Symmetrical-component 3-phase & SLG short-circuit fault descriptor.
typedef struct bm_power_sc_desc {
    uint32_t n_buses;
    bm_power_fault_type fault_type;
    float v_sag_thresh;
    uint32_t flags;
} bm_power_sc_desc;

// ---------------------------------------------------------------------------
// Validation & Deterministic Network Topology Helpers
// ---------------------------------------------------------------------------

bm_status bm_power_params_check(const bm_power_params *params);
bm_status bm_power_ybus_desc_check(const bm_power_ybus_desc *desc);
bm_status bm_power_acpf_desc_check(const bm_power_acpf_desc *desc);
bm_status bm_power_cont_desc_check(const bm_power_cont_desc *desc);
bm_status bm_power_dcopf_desc_check(const bm_power_dcopf_desc *desc);
bm_status bm_power_swing_desc_check(const bm_power_swing_desc *desc);
bm_status bm_power_sc_desc_check(const bm_power_sc_desc *desc);

// Builds deterministic sorted CSR sparsity pattern (row_ptr[n_buses+1],
// col_idx[nnz]) including every bus diagonal (i, i) and branch endpoints
// (from_bus, to_bus) / (to_bus, from_bus). When col_idx_out == NULL, computes
// row_ptr_out and *nnz_out only.
bm_status bm_power_ybus_pattern(uint32_t n_buses, uint32_t n_branches,
                                const bm_power_branch *branches,
                                uint32_t *row_ptr_out, uint32_t *col_idx_out,
                                uint32_t col_idx_cap, uint32_t *nnz_out);

// Computes the exact symmetric N x N DC bus sensitivity matrix
// X_bus = B_bus^{-1} (with slack_bus row and column zeroed) from branch
// susceptances b_l = 1 / x_l (using double-precision Cholesky / LU). Returns
// BM_ERR_RANGE if the network is disconnected or singular.
bm_status bm_power_build_dc_xbus_f32(uint32_t n_buses, uint32_t n_branches,
                                     const uint32_t *br_from,
                                     const uint32_t *br_to,
                                     const float *br_b, uint32_t slack_bus,
                                     float *x_bus_out);

// Inverts an N x N complex sequence admittance matrix Y = y_re + j y_im in
// double precision to produce the complex bus impedance matrix Z = Y^{-1}
// stored in fault-bus-major layout z[k * N + i] = Z_{ik}.
bm_status bm_power_build_zbus_f32(uint32_t n_buses, const float *y_re,
                                  const float *y_im, float *z_re_out,
                                  float *z_im_out);

// ---------------------------------------------------------------------------
// CPU Engine (10-Core Pure Normal-Mode ARM64 NEON)
// ---------------------------------------------------------------------------

// branches: [n_branches], bus_gs / bus_bs: [n_buses] or NULL,
// bus_type: [n_buses] uint32_t (0=PQ, 1=PV, 2=SLACK),
// row_ptr: [n_buses + 1], col_idx: [nnz] (sorted per row, contains diagonals),
// v_mag / v_ang / p_spec / q_spec: [n_scenarios * n_buses],
// y_g_out / y_b_out: [nnz] or NULL,
// p_calc_out / q_calc_out / dp_out / dq_out: [n_scenarios * n_buses],
// max_mis_out: [n_scenarios].
bm_status bm_cpu_power_ybus_mismatch_f32(
    const bm_power_ybus_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *v_mag,
    const float *v_ang, const float *p_spec, const float *q_spec,
    float *y_g_out, float *y_b_out, float *p_calc_out, float *q_calc_out,
    float *dp_out, float *dq_out, float *max_mis_out,
    const bm_power_params *params, bm_power_info *info);

// Solves B independent AC power flow scenarios via Polar Newton-Raphson or
// Stott-Alsac Fast-Decoupled Load Flow (XB / BX).
// q_min / q_max: [n_buses] (required when BM_POWER_ACPF_ENFORCE_QLIM is set,
// otherwise may be NULL).
// bus_type_out: [n_scenarios * n_buses] uint32_t or NULL.
bm_status bm_cpu_power_acpf_f32(
    const bm_power_acpf_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *v_mag_init,
    const float *v_ang_init, const float *p_spec, const float *q_spec,
    const float *q_min, const float *q_max, float *v_mag_out, float *v_ang_out,
    float *p_calc_out, float *q_calc_out, float *max_mis_out,
    uint32_t *iters_out, uint32_t *converged_out, uint32_t *bus_type_out,
    const bm_power_params *params, bm_power_info *info);

// Screens n_outages single-branch N-1 contingencies across n_scenarios base
// operating points via Sherman-Morrison-Woodbury PTDF / LODF screening.
// br_from / br_to / br_b / br_fmax: [n_branches],
// x_bus: [n_buses * n_buses] symmetric DC sensitivity matrix,
// outage_idx: [n_outages] branch indices, base_flow: [n_scenarios * n_branches],
// max_loading_out / severity_out: [n_scenarios * n_outages],
// worst_branch_out / overload_count_out: [n_scenarios * n_outages],
// is_island_out: [n_outages],
// lodf_out: [n_outages * n_branches] or NULL,
// post_flow_out: [n_scenarios * n_outages * n_branches] or NULL.
bm_status bm_cpu_power_contingency_n1_f32(
    const bm_power_cont_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *outage_idx, const float *base_flow,
    float *max_loading_out, uint32_t *worst_branch_out,
    uint32_t *overload_count_out, float *severity_out, uint32_t *is_island_out,
    float *lodf_out, float *post_flow_out, const bm_power_params *params,
    bm_power_info *info);

// Solves n_scenarios independent DC-OPF economic dispatch problems with
// generator bounds and branch thermal limits, outputting exact LMPs and KKT
// residuals.
// br_from / br_to / br_b / br_fmax: [n_branches],
// x_bus: [n_buses * n_buses],
// gen_bus: [n_gens], gen_c2 / gen_c1: [n_gens],
// p_min / p_max: [n_scenarios * n_gens], p_load: [n_scenarios * n_buses],
// pg_out: [n_scenarios * n_gens], theta_out: [n_scenarios * n_buses],
// flow_out: [n_scenarios * n_branches], lmp_out: [n_scenarios * n_buses],
// congested_out: [n_scenarios * n_branches] (0=free, 1=upper, 2=lower),
// obj_out / primal_res_out / dual_res_out / converged_out: [n_scenarios].
bm_status bm_cpu_power_dcopf_f32(
    const bm_power_dcopf_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *gen_bus, const float *gen_c2,
    const float *gen_c1, const float *p_min, const float *p_max,
    const float *p_load, float *pg_out, float *theta_out, float *flow_out,
    float *lmp_out, uint32_t *congested_out, float *obj_out,
    float *primal_res_out, float *dual_res_out, uint32_t *converged_out,
    const bm_power_params *params, bm_power_info *info);

// Integrates n_scenarios multi-machine generator swing-equation fault/clearing
// contingencies across n_steps using RK4 or symplectic Velocity-Verlet.
// m_inertia / d_damp / e_mag: [n_gens], gen_flags: [n_gens] or NULL,
// y_g_banks / y_b_banks: [n_y_banks * n_gens * n_gens],
// p_mech / delta0 / omega0: [n_scenarios * n_gens],
// t_fault / t_clear: [n_scenarios],
// pre_bank / fault_bank / post_bank: [n_scenarios],
// delta_out / omega_out: [n_scenarios * n_gens],
// delta_traj_out: [n_scenarios * n_steps * n_gens] or NULL,
// max_spread_out / cct_margin_out / energy_out / stable_out: [n_scenarios].
bm_status bm_cpu_power_transient_swing_f32(
    const bm_power_swing_desc *desc, const float *m_inertia,
    const float *d_damp, const float *e_mag, const uint32_t *gen_flags,
    const float *y_g_banks, const float *y_b_banks, const float *p_mech,
    const float *delta0, const float *omega0, const float *t_fault,
    const float *t_clear, const uint32_t *pre_bank, const uint32_t *fault_bank,
    const uint32_t *post_bank, float *delta_out, float *omega_out,
    float *delta_traj_out, float *max_spread_out, float *cct_margin_out,
    float *energy_out, uint32_t *stable_out, const bm_power_params *params,
    bm_power_info *info);

// Evaluates symmetrical-component 3-phase and SLG short-circuit fault currents
// and post-fault bus voltage profiles across all n_buses fault locations.
// z1_re / z1_im: [n_buses * n_buses] (required),
// z0_re / z0_im: [n_buses * n_buses] (required for SLG / BOTH),
// z2_re / z2_im: [n_buses * n_buses] or NULL (NULL uses Z2 == Z1),
// v_pre_re / v_pre_im: [n_buses], zf_re / zf_im: [n_buses] or NULL,
// v_post_3ph_re_out / v_post_3ph_im_out: [n_buses * n_buses] or NULL.
bm_status bm_cpu_power_short_circuit_f32(
    const bm_power_sc_desc *desc, const float *z0_re, const float *z0_im,
    const float *z1_re, const float *z1_im, const float *z2_re,
    const float *z2_im, const float *v_pre_re, const float *v_pre_im,
    const float *zf_re, const float *zf_im, float *if3_re_out,
    float *if3_im_out, float *if3_mag_out, float *if_slg_re_out,
    float *if_slg_im_out, float *if_slg_mag_out, float *v_min_3ph_out,
    uint32_t *v_sag_3ph_out, float *v_max_slg_out, uint32_t *v_sag_slg_out,
    float *v_post_3ph_re_out, float *v_post_3ph_im_out,
    const bm_power_params *params, bm_power_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and Whole-Machine HETERO Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
// id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------
//
// Buffer semantics:
//   - BM_POWER_CPU and BM_POWER_HETERO require MTLStorageModeShared buffers
//     and reject MTLStorageModePrivate buffers with BM_ERR_ARG.
//   - BM_POWER_GPU, BM_POWER_AUTO, and all composable _encode APIs accept both
//     MTLStorageModeShared and MTLStorageModePrivate buffers.
//   - All _encode byte offsets must be multiples of 4 and satisfy 32-bit range
//     bounds; all scratch is validated and reserved before opening any compute
//     encoder so a failed call leaves the caller's command buffer untouched.
//   - Optional 16-byte summary_buf on _encode receives 4 float32 values:
//     {rms, peak, primary_metric, status_code} where status_code is 0.0f
//     (BM_OK), 1.0f (BM_ERR_NONFINITE), or 2.0f (BM_ERR_RANGE).

typedef struct bm_gpu_power bm_gpu_power;

bm_status bm_gpu_power_create(void *device, void *queue, bm_power_mode mode,
                              bm_gpu_power **out, char *message,
                              size_t message_size);
void bm_gpu_power_free(bm_gpu_power *ctx);

// Fixes the GPU fraction of BM_POWER_HETERO calls at gpu_frac in (0, 1), or
// restores adaptive warm-clock calibration when gpu_frac == 0.0f.
bm_status bm_gpu_power_set_split(bm_gpu_power *ctx, float gpu_frac);

// Synchronous GPU / AUTO / CPU / HETERO entry points (buffers at offset 0).
bm_status bm_gpu_power_ybus_mismatch_f32(
    bm_gpu_power *ctx, const bm_power_ybus_desc *desc, void *branches_buf,
    void *bus_gs_buf, void *bus_bs_buf, void *bus_type_buf, void *row_ptr_buf,
    void *col_idx_buf, void *v_mag_buf, void *v_ang_buf, void *p_spec_buf,
    void *q_spec_buf, void *y_g_out_buf, void *y_b_out_buf,
    void *p_calc_out_buf, void *q_calc_out_buf, void *dp_out_buf,
    void *dq_out_buf, void *max_mis_out_buf, const bm_power_params *params,
    bm_power_info *info);

bm_status bm_gpu_power_acpf_f32(
    bm_gpu_power *ctx, const bm_power_acpf_desc *desc, void *branches_buf,
    void *bus_gs_buf, void *bus_bs_buf, void *bus_type_buf, void *row_ptr_buf,
    void *col_idx_buf, void *v_mag_init_buf, void *v_ang_init_buf,
    void *p_spec_buf, void *q_spec_buf, void *q_min_buf, void *q_max_buf,
    void *v_mag_out_buf, void *v_ang_out_buf, void *p_calc_out_buf,
    void *q_calc_out_buf, void *max_mis_out_buf, void *iters_out_buf,
    void *converged_out_buf, void *bus_type_out_buf,
    const bm_power_params *params, bm_power_info *info);

bm_status bm_gpu_power_contingency_n1_f32(
    bm_gpu_power *ctx, const bm_power_cont_desc *desc, void *br_from_buf,
    void *br_to_buf, void *br_b_buf, void *br_fmax_buf, void *x_bus_buf,
    void *outage_idx_buf, void *base_flow_buf, void *max_loading_out_buf,
    void *worst_branch_out_buf, void *overload_count_out_buf,
    void *severity_out_buf, void *is_island_out_buf, void *lodf_out_buf,
    void *post_flow_out_buf, const bm_power_params *params,
    bm_power_info *info);

bm_status bm_gpu_power_dcopf_f32(
    bm_gpu_power *ctx, const bm_power_dcopf_desc *desc, void *br_from_buf,
    void *br_to_buf, void *br_b_buf, void *br_fmax_buf, void *x_bus_buf,
    void *gen_bus_buf, void *gen_c2_buf, void *gen_c1_buf, void *p_min_buf,
    void *p_max_buf, void *p_load_buf, void *pg_out_buf, void *theta_out_buf,
    void *flow_out_buf, void *lmp_out_buf, void *congested_out_buf,
    void *obj_out_buf, void *primal_res_out_buf, void *dual_res_out_buf,
    void *converged_out_buf, const bm_power_params *params,
    bm_power_info *info);

bm_status bm_gpu_power_transient_swing_f32(
    bm_gpu_power *ctx, const bm_power_swing_desc *desc, void *m_inertia_buf,
    void *d_damp_buf, void *e_mag_buf, void *gen_flags_buf,
    void *y_g_banks_buf, void *y_b_banks_buf, void *p_mech_buf,
    void *delta0_buf, void *omega0_buf, void *t_fault_buf, void *t_clear_buf,
    void *pre_bank_buf, void *fault_bank_buf, void *post_bank_buf,
    void *delta_out_buf, void *omega_out_buf, void *delta_traj_out_buf,
    void *max_spread_out_buf, void *cct_margin_out_buf, void *energy_out_buf,
    void *stable_out_buf, const bm_power_params *params, bm_power_info *info);

bm_status bm_gpu_power_short_circuit_f32(
    bm_gpu_power *ctx, const bm_power_sc_desc *desc, void *z0_re_buf,
    void *z0_im_buf, void *z1_re_buf, void *z1_im_buf, void *z2_re_buf,
    void *z2_im_buf, void *v_pre_re_buf, void *v_pre_im_buf, void *zf_re_buf,
    void *zf_im_buf, void *if3_re_out_buf, void *if3_im_out_buf,
    void *if3_mag_out_buf, void *if_slg_re_out_buf, void *if_slg_im_out_buf,
    void *if_slg_mag_out_buf, void *v_min_3ph_out_buf, void *v_sag_3ph_out_buf,
    void *v_max_slg_out_buf, void *v_sag_slg_out_buf,
    void *v_post_3ph_re_out_buf, void *v_post_3ph_im_out_buf,
    const bm_power_params *params, bm_power_info *info);

// Single-command-buffer composable encoders (zero host waits, zero completion
// handlers, per-slot MTLSharedEvent scratch recycling, pre-encoder atomicity).
bm_status bm_gpu_power_ybus_mismatch_f32_encode(
    bm_gpu_power *ctx, void *cb, const bm_power_ybus_desc *desc,
    void *branches_buf, size_t branches_off, void *bus_gs_buf,
    size_t bus_gs_off, void *bus_bs_buf, size_t bus_bs_off, void *bus_type_buf,
    size_t bus_type_off, void *row_ptr_buf, size_t row_ptr_off,
    void *col_idx_buf, size_t col_idx_off, void *v_mag_buf, size_t v_mag_off,
    void *v_ang_buf, size_t v_ang_off, void *p_spec_buf, size_t p_spec_off,
    void *q_spec_buf, size_t q_spec_off, void *y_g_out_buf, size_t y_g_out_off,
    void *y_b_out_buf, size_t y_b_out_off, void *p_calc_out_buf,
    size_t p_calc_out_off, void *q_calc_out_buf, size_t q_calc_out_off,
    void *dp_out_buf, size_t dp_out_off, void *dq_out_buf, size_t dq_out_off,
    void *max_mis_out_buf, size_t max_mis_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_power_acpf_f32_encode(
    bm_gpu_power *ctx, void *cb, const bm_power_acpf_desc *desc,
    void *branches_buf, size_t branches_off, void *bus_gs_buf,
    size_t bus_gs_off, void *bus_bs_buf, size_t bus_bs_off, void *bus_type_buf,
    size_t bus_type_off, void *row_ptr_buf, size_t row_ptr_off,
    void *col_idx_buf, size_t col_idx_off, void *v_mag_init_buf,
    size_t v_mag_init_off, void *v_ang_init_buf, size_t v_ang_init_off,
    void *p_spec_buf, size_t p_spec_off, void *q_spec_buf, size_t q_spec_off,
    void *q_min_buf, size_t q_min_off, void *q_max_buf, size_t q_max_off,
    void *v_mag_out_buf, size_t v_mag_out_off, void *v_ang_out_buf,
    size_t v_ang_out_off, void *p_calc_out_buf, size_t p_calc_out_off,
    void *q_calc_out_buf, size_t q_calc_out_off, void *max_mis_out_buf,
    size_t max_mis_out_off, void *iters_out_buf, size_t iters_out_off,
    void *converged_out_buf, size_t converged_out_off, void *bus_type_out_buf,
    size_t bus_type_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_power_contingency_n1_f32_encode(
    bm_gpu_power *ctx, void *cb, const bm_power_cont_desc *desc,
    void *br_from_buf, size_t br_from_off, void *br_to_buf, size_t br_to_off,
    void *br_b_buf, size_t br_b_off, void *br_fmax_buf, size_t br_fmax_off,
    void *x_bus_buf, size_t x_bus_off, void *outage_idx_buf,
    size_t outage_idx_off, void *base_flow_buf, size_t base_flow_off,
    void *max_loading_out_buf, size_t max_loading_out_off,
    void *worst_branch_out_buf, size_t worst_branch_out_off,
    void *overload_count_out_buf, size_t overload_count_out_off,
    void *severity_out_buf, size_t severity_out_off, void *is_island_out_buf,
    size_t is_island_out_off, void *lodf_out_buf, size_t lodf_out_off,
    void *post_flow_out_buf, size_t post_flow_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_power_dcopf_f32_encode(
    bm_gpu_power *ctx, void *cb, const bm_power_dcopf_desc *desc,
    void *br_from_buf, size_t br_from_off, void *br_to_buf, size_t br_to_off,
    void *br_b_buf, size_t br_b_off, void *br_fmax_buf, size_t br_fmax_off,
    void *x_bus_buf, size_t x_bus_off, void *gen_bus_buf, size_t gen_bus_off,
    void *gen_c2_buf, size_t gen_c2_off, void *gen_c1_buf, size_t gen_c1_off,
    void *p_min_buf, size_t p_min_off, void *p_max_buf, size_t p_max_off,
    void *p_load_buf, size_t p_load_off, void *pg_out_buf, size_t pg_out_off,
    void *theta_out_buf, size_t theta_out_off, void *flow_out_buf,
    size_t flow_out_off, void *lmp_out_buf, size_t lmp_out_off,
    void *congested_out_buf, size_t congested_out_off, void *obj_out_buf,
    size_t obj_out_off, void *primal_res_out_buf, size_t primal_res_out_off,
    void *dual_res_out_buf, size_t dual_res_out_off, void *converged_out_buf,
    size_t converged_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_power_transient_swing_f32_encode(
    bm_gpu_power *ctx, void *cb, const bm_power_swing_desc *desc,
    void *m_inertia_buf, size_t m_inertia_off, void *d_damp_buf,
    size_t d_damp_off, void *e_mag_buf, size_t e_mag_off, void *gen_flags_buf,
    size_t gen_flags_off, void *y_g_banks_buf, size_t y_g_banks_off,
    void *y_b_banks_buf, size_t y_b_banks_off, void *p_mech_buf,
    size_t p_mech_off, void *delta0_buf, size_t delta0_off, void *omega0_buf,
    size_t omega0_off, void *t_fault_buf, size_t t_fault_off,
    void *t_clear_buf, size_t t_clear_off, void *pre_bank_buf,
    size_t pre_bank_off, void *fault_bank_buf, size_t fault_bank_off,
    void *post_bank_buf, size_t post_bank_off, void *delta_out_buf,
    size_t delta_out_off, void *omega_out_buf, size_t omega_out_off,
    void *delta_traj_out_buf, size_t delta_traj_out_off,
    void *max_spread_out_buf, size_t max_spread_out_off,
    void *cct_margin_out_buf, size_t cct_margin_out_off, void *energy_out_buf,
    size_t energy_out_off, void *stable_out_buf, size_t stable_out_off,
    void *summary_buf, size_t summary_off);

bm_status bm_gpu_power_short_circuit_f32_encode(
    bm_gpu_power *ctx, void *cb, const bm_power_sc_desc *desc, void *z0_re_buf,
    size_t z0_re_off, void *z0_im_buf, size_t z0_im_off, void *z1_re_buf,
    size_t z1_re_off, void *z1_im_buf, size_t z1_im_off, void *z2_re_buf,
    size_t z2_re_off, void *z2_im_buf, size_t z2_im_off, void *v_pre_re_buf,
    size_t v_pre_re_off, void *v_pre_im_buf, size_t v_pre_im_off,
    void *zf_re_buf, size_t zf_re_off, void *zf_im_buf, size_t zf_im_off,
    void *if3_re_out_buf, size_t if3_re_out_off, void *if3_im_out_buf,
    size_t if3_im_out_off, void *if3_mag_out_buf, size_t if3_mag_out_off,
    void *if_slg_re_out_buf, size_t if_slg_re_out_off,
    void *if_slg_im_out_buf, size_t if_slg_im_out_off,
    void *if_slg_mag_out_buf, size_t if_slg_mag_out_off,
    void *v_min_3ph_out_buf, size_t v_min_3ph_out_off, void *v_sag_3ph_out_buf,
    size_t v_sag_3ph_out_off, void *v_max_slg_out_buf,
    size_t v_max_slg_out_off, void *v_sag_slg_out_buf,
    size_t v_sag_slg_out_off, void *v_post_3ph_re_out_buf,
    size_t v_post_3ph_re_out_off, void *v_post_3ph_im_out_buf,
    size_t v_post_3ph_im_out_off, void *summary_buf, size_t summary_off);

#ifdef __cplusplus
}
#endif

#endif
