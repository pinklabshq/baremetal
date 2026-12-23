// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_HYDRO_H
#define BAREMETAL_HYDRO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Hydrology, 2D Well-Balanced
// Shallow-Water Flood Hydraulics, 1D Saint-Venant River Routing, Richards
// Vadose Infiltration, Aquifer Seepage, Watershed Runoff & Sediment Transport
// Engine across 10-core pure normal-mode ARM64 NEON CPU (src/cpu_hydro.c),
// 20-core runtime-compiled Metal GPU kernels (src/gpu_hydro.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (BM_HYDRO_HETERO), with zero Apple compute framework dependencies:
//
//   1. 2D Well-Balanced Shallow-Water Flood Hydraulics
//      (bm_{cpu,gpu}_hydro_swe2d_f32):
//      Evolves free-surface water depth h(x, y, t) >= 0 and depth-integrated
//      discharges (qx, qy) = (h*u, h*v) over arbitrary non-flat topography
//      zb(x, y) with spatially varying Manning roughness n(x, y) and rainfall/
//      infiltration source r(x, y) inside a single Metal command buffer via
//      Audusse-Bouchut hydrostatic interface reconstruction, positivity-
//      preserving HLLC/Rusanov Riemann fluxes, SSP-RK2 time integration, and
//      unconditionally stable semi-implicit Manning bottom friction.
//
//   2. 1D Batched Open-Channel Saint-Venant River Hydraulics
//      (bm_{cpu,gpu}_hydro_saint_venant_f32):
//      Evolves thousands of independent 1D open-channel river reaches with
//      trapezoidal cross-sections, bed slope S0(x), Manning roughness n(x),
//      bottom width b(x), side slope m, and hydrograph / supercritical / wall /
//      rating-curve boundary conditions inside a single Metal command buffer
//      (persistent threadgroup-SRAM tier for n_cells <= 1024 plus single-CB
//      global fallback) using MUSCL-HLLC/Rusanov finite volumes and exact
//      equilibrium-preserving semi-implicit Manning friction.
//
//   3. Batched 1D Vertical Richards Vadose-Zone Infiltration
//      (bm_{cpu,gpu}_hydro_richards_f32):
//      Solves the nonlinear mixed-form Richards PDE across thousands of
//      independent vertical soil columns using van Genuchten-Mualem
//      constitutive curves, arithmetic/geometric inter-cell conductivity,
//      Celia mass-conserving modified Picard linearization, and exact
//      tridiagonal Thomas / parallel cyclic reduction solves.
//
//   4. 2D Unconfined Dupuit-Boussinesq & Confined Aquifer Seepage Solver
//      (bm_{cpu,gpu}_hydro_aquifer_f32):
//      Solves 2D heterogeneous confined and nonlinear unconfined
//      Dupuit-Boussinesq groundwater flow with pumping wells, Dirichlet heads,
//      and river leakage inside a single Metal command buffer using min-scaled
//      harmonic face conductivity, arithmetic saturated thickness, and
//      matrix-free Jacobi-PCG or Red-Black SOR.
//
//   5. Batched Watershed Rainfall-Runoff, Snowmelt & Muskingum-Cunge Routing
//      (bm_{cpu,gpu}_hydro_runoff_f32):
//      Simulates thousands of sub-basin hydrographs across multi-storm
//      precipitation and temperature forcing series, combining degree-day snow
//      accumulation/melt, cumulative SCS Curve-Number excess runoff, linear/
//      nonlinear Nash cascade soil reservoirs, and non-negative-weight
//      Muskingum-Cunge channel routing.
//
//   6. 2D Depth-Averaged Solute Advection-Dispersion & Exner Bedload Sediment
//      Morphodynamics (bm_{cpu,gpu}_hydro_sediment_f32):
//      Evolves depth-averaged solute concentration C(x, y, t) with anisotropic
//      hydrodynamic dispersion (D_L, D_T) and first-order decay under
//      TVD-MUSCL + SSP-RK2, coupled with Meyer-Peter-Muller non-cohesive
//      bedload sediment flux and conservative Exner bed-elevation evolution
//      inside a single Metal command buffer.
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.
//
// Optional _encode summary buffer (BM_HYDRO_SUMMARY_WORDS = 12 words = 48 B):
//   words[0..2]  (float):    {total_value, aux_value, output_peak}
//   words[3]     (float):    status code: 0.0f = BM_OK,
//                            1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4..7]  (uint32_t): {items_processed, aux_count, iters_used, 0}
//   words[8..9]  (float):    scaled sum-of-squares pair {ssq_sc, ssq_ss}
//   words[10]    (float):    output_rms
//   words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)

#define BM_HYDRO_MAX_THREADS 16u
#define BM_HYDRO_SUMMARY_WORDS 12u

// Pillar 1 (2D Shallow-Water Flood Hydraulics) limits & flags
#define BM_HYDRO_SWE2D_MIN_DIM 4u
#define BM_HYDRO_SWE2D_MAX_DIM 2048u
#define BM_HYDRO_SWE2D_MAX_CELLS 4194304u
#define BM_HYDRO_SWE2D_MAX_STEPS 4096u
#define BM_HYDRO_SWE2D_SUM_STRIDE 8u
#define BM_HYDRO_SWE2D_FLAG_OUTFLOW 1u
#define BM_HYDRO_SWE2D_FLAG_PERIODIC 2u
#define BM_HYDRO_SWE2D_FLAG_RUSANOV 4u
#define BM_HYDRO_SWE2D_FLAG_FIRST_ORDER 8u

// Pillar 2 (1D Batched Saint-Venant River Hydraulics) limits & flags
#define BM_HYDRO_SV_MAX_REACHES 131072u
#define BM_HYDRO_SV_MIN_CELLS 4u
#define BM_HYDRO_SV_MAX_CELLS 4096u
#define BM_HYDRO_SV_MAX_TOTAL 4194304u
#define BM_HYDRO_SV_MAX_STEPS 4096u
#define BM_HYDRO_SV_CFG_STRIDE 8u
#define BM_HYDRO_SV_STATS_STRIDE 8u
#define BM_HYDRO_SV_FLAG_FIRST_ORDER 1u
#define BM_HYDRO_SV_FLAG_RUSANOV 2u

// Pillar 3 (Batched 1D Vertical Richards Infiltration) limits & flags
#define BM_HYDRO_RICHARDS_MAX_COLS 131072u
#define BM_HYDRO_RICHARDS_MIN_LAYERS 4u
#define BM_HYDRO_RICHARDS_MAX_LAYERS 2048u
#define BM_HYDRO_RICHARDS_MAX_TOTAL 4194304u
#define BM_HYDRO_RICHARDS_MAX_STEPS 4096u
#define BM_HYDRO_RICHARDS_MAX_PICARD 32u
#define BM_HYDRO_RICHARDS_CFG_STRIDE 8u
#define BM_HYDRO_RICHARDS_BAL_STRIDE 8u
#define BM_HYDRO_RICHARDS_FLAG_GEOM_MEAN 1u
#define BM_HYDRO_RICHARDS_FLAG_FIXED_PICARD 2u

// Pillar 4 (2D Unconfined/Confined Aquifer Seepage) limits & flags
#define BM_HYDRO_AQUIFER_MIN_DIM 4u
#define BM_HYDRO_AQUIFER_MAX_DIM 2048u
#define BM_HYDRO_AQUIFER_MAX_CELLS 4194304u
#define BM_HYDRO_AQUIFER_MAX_STEPS 1024u
#define BM_HYDRO_AQUIFER_MAX_ITERS 2048u
#define BM_HYDRO_AQUIFER_MAX_PICARD 32u
#define BM_HYDRO_AQUIFER_SUM_STRIDE 8u
#define BM_HYDRO_AQUIFER_FLAG_UNCONFINED 1u
#define BM_HYDRO_AQUIFER_FLAG_STEADY 2u
#define BM_HYDRO_AQUIFER_FLAG_RB_SOR 4u
#define BM_HYDRO_AQUIFER_FLAG_FIXED_ITERS 8u

// Pillar 5 (Batched Watershed Runoff, Snowmelt & Muskingum-Cunge) limits/flags
#define BM_HYDRO_RUNOFF_MAX_BASINS 131072u
#define BM_HYDRO_RUNOFF_MAX_STEPS 16384u
#define BM_HYDRO_RUNOFF_MAX_TOTAL 33554432u
#define BM_HYDRO_RUNOFF_MAX_NASH 8u
#define BM_HYDRO_RUNOFF_CFG_STRIDE 16u
#define BM_HYDRO_RUNOFF_STATS_STRIDE 8u
#define BM_HYDRO_RUNOFF_FLAG_VAR_MC 1u
#define BM_HYDRO_RUNOFF_FLAG_INST_RES 2u

// Pillar 6 (2D Solute Advection-Dispersion & Exner Sediment) limits & flags
#define BM_HYDRO_SED_MIN_DIM 4u
#define BM_HYDRO_SED_MAX_DIM 2048u
#define BM_HYDRO_SED_MAX_CELLS 4194304u
#define BM_HYDRO_SED_MAX_STEPS 4096u
#define BM_HYDRO_SED_SUM_STRIDE 8u
#define BM_HYDRO_SED_FLAG_PERIODIC 1u
#define BM_HYDRO_SED_FLAG_FIRST_ORDER 2u
#define BM_HYDRO_SED_FLAG_VAN_LEER 4u

// Execution placement for bm_gpu_hydro.
typedef enum bm_hydro_mode {
    BM_HYDRO_AUTO = 0,
    BM_HYDRO_GPU = 1,
    BM_HYDRO_CPU = 2,
    BM_HYDRO_HETERO = 3
} bm_hydro_mode;

// Boundary condition modes for Pillar 2 (1D Saint-Venant River Hydraulics).
typedef enum bm_hydro_sv_bc {
    BM_HYDRO_SV_BC_HYDROGRAPH = 0,
    BM_HYDRO_SV_BC_SUPERCRITICAL = 1,
    BM_HYDRO_SV_BC_WALL = 2,
    BM_HYDRO_SV_BC_RATING_CURVE = 3
} bm_hydro_sv_bc;

// Top boundary condition modes for Pillar 3 (Richards Infiltration).
typedef enum bm_hydro_richards_top_bc {
    BM_HYDRO_RICHARDS_TOP_DIRICHLET = 0,
    BM_HYDRO_RICHARDS_TOP_FLUX = 1
} bm_hydro_richards_top_bc;

// Bottom boundary condition modes for Pillar 3 (Richards Infiltration).
typedef enum bm_hydro_richards_bot_bc {
    BM_HYDRO_RICHARDS_BOT_DIRICHLET = 0,
    BM_HYDRO_RICHARDS_BOT_FREE_DRAINAGE = 1,
    BM_HYDRO_RICHARDS_BOT_ZERO_FLUX = 2
} bm_hydro_richards_bot_bc;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_hydro_buf {
    void *buf;
    size_t off;
} bm_hydro_buf;

// 1. 2D Well-Balanced Shallow-Water Flood Hydraulics parameters.
//    All 2D spatial arrays use row-major [ny][nx] layout.
//    swe_summary_out[8] = [vol_init, vol_final, vol_rain, vol_rel_err,
//                          h_max, speed_max, froude_max, wet_frac].
typedef struct bm_hydro_swe2d_params {
    uint32_t nx;         // [4, 2048]
    uint32_t ny;         // [4, 2048], nx * ny <= 4194304
    uint32_t n_steps;    // [1, 4096]
    float dx;            // > 0 (m)
    float dy;            // > 0 (m)
    float dt;            // > 0 (s)
    float gravity;       // > 0 (m/s^2, 0 -> 9.80665f)
    float manning_const; // >= 0 (s/m^(1/3), used when manning_in == NULL)
    float rain_const;    // finite (m/s, used when rain_in == NULL)
    float h_dry;         // >= 0 (m, 0 -> 1.0e-6f)
    uint32_t threads;    // 0 = auto, <= BM_HYDRO_MAX_THREADS
    uint32_t flags;      // bitmask of BM_HYDRO_SWE2D_FLAG_*
} bm_hydro_swe2d_params;

// 2. 1D Batched Open-Channel Saint-Venant River Hydraulics parameters.
//    y_in, q_in, y_out, q_out, and optional s0_in / manning_in / b_width_in
//    use [n_reaches][n_cells] layout.
//    optional q_up_series_in uses [n_reaches][n_steps] layout.
//    reach_cfg_in[r*8 + 0..7] = [b_width, side_slope, bed_slope, manning_n,
//                                q_upstream, y_downstream, q_lat, y_upstream].
//    reach_stats_out[r*8 + 0..7] = [vol_init, vol_final, q_end, y_max,
//                                   froude_max, wave_c_max, mass_rel_err, 0].
typedef struct bm_hydro_saint_venant_params {
    uint32_t n_reaches; // [1, 131072]
    uint32_t n_cells;   // [4, 4096], n_reaches * n_cells <= 4194304
    uint32_t n_steps;   // [1, 4096]
    float dx;           // > 0 (m)
    float dt;           // > 0 (s)
    float gravity;      // > 0 (m/s^2, 0 -> 9.80665f)
    float y_dry;        // >= 0 (m, 0 -> 1.0e-6f)
    uint32_t bc_mode;   // bm_hydro_sv_bc
    uint32_t threads;   // 0 = auto, <= BM_HYDRO_MAX_THREADS
    uint32_t flags;     // bitmask of BM_HYDRO_SV_FLAG_*
} bm_hydro_saint_venant_params;

// 3. Batched 1D Vertical Richards Equation (van Genuchten-Mualem + Celia).
//    Layer index k = 0 is column bottom z = 0.5*dz; k = n_layers - 1 is soil
//    surface z = (n_layers - 0.5)*dz (z points upward).
//    psi_in, psi_out, theta_out, and optional root_sink_in use
//    [n_cols][n_layers] layout.
//    soil_cfg_in[c*8 + 0..7] = [theta_r, theta_s, alpha, n_vg, k_sat,
//                               psi_top, psi_bot, q_top].
//    col_balance_out[c*8 + 0..7] = [stor_init, stor_final, cum_infil,
//                                   cum_drain, cum_root, mass_err,
//                                   mass_rel_err, picard_iters].
typedef struct bm_hydro_richards_params {
    uint32_t n_cols;     // [1, 131072]
    uint32_t n_layers;   // [4, 2048], n_cols * n_layers <= 4194304
    uint32_t n_steps;    // [1, 4096]
    uint32_t max_picard; // [1, 32] (0 -> 8)
    float dz;            // > 0 (m)
    float dt;            // > 0 (s)
    float tol;           // >= 0 (m, 0 -> 1.0e-5f)
    float storage_ss;    // >= 0 (1/m, elastic specific storage)
    uint32_t top_bc;     // bm_hydro_richards_top_bc
    uint32_t bot_bc;     // bm_hydro_richards_bot_bc
    uint32_t threads;    // 0 = auto, <= BM_HYDRO_MAX_THREADS
    uint32_t flags;      // bitmask of BM_HYDRO_RICHARDS_FLAG_*
} bm_hydro_richards_params;

// 4. 2D Unconfined Dupuit-Boussinesq & Confined Aquifer Seepage parameters.
//    All 2D arrays use row-major [ny][nx] layout.
//    trans_k_in holds transmissivity T (m^2/s) in confined mode, or hydraulic
//    conductivity K (m/s) in unconfined mode (both strictly > 0).
//    aq_summary_out[8] = [h_min, h_max, h_rms, flux_in, flux_out,
//                         mass_res_rel, iters_used, 0].
typedef struct bm_hydro_aquifer_params {
    uint32_t nx;       // [4, 2048]
    uint32_t ny;       // [4, 2048], nx * ny <= 4194304
    uint32_t n_steps;  // [1, 1024] (steady uses 1)
    uint32_t n_iters;  // linear solver max iters [1, 2048] (0 -> 128)
    uint32_t n_picard; // unconfined outer Picard iters [1, 32] (0 -> auto)
    float dx;          // > 0 (m)
    float dy;          // > 0 (m)
    float dt;          // > 0 when transient, >= 0 when steady (s)
    float storage_s;   // >= 0 (storativity S or specific yield Sy)
    float h_min_sat;   // >= 0 (m, 0 -> 1.0e-3f)
    float omega_sor;   // in (0, 2) (0 -> 1.65f, used with FLAG_RB_SOR)
    float tol;         // >= 0 (0 -> 1.0e-6f)
    uint32_t threads;  // 0 = auto, <= BM_HYDRO_MAX_THREADS
    uint32_t flags;    // bitmask of BM_HYDRO_AQUIFER_FLAG_*
} bm_hydro_aquifer_params;

// 5. Batched Watershed Rainfall-Runoff, Snowmelt & Muskingum-Cunge parameters.
//    precip_in, temp_in, q_out, and optional runoff_out / swe_out use
//    [n_basins][n_steps] layout.
//    basin_cfg_in[b*16 + 0..15] = [cn, ia_ratio, t_snow, t_melt, ddf,
//                                  swe_init, k_res, n_nash, res_exp, s_init,
//                                  mc_k, mc_x, q_init, area_km2, cn_scale,
//                                  q_ref0].
//    basin_stats_out[b*8 + 0..7] = [precip_tot, melt_tot, swe_final,
//                                   runoff_tot, q_vol_tot, q_peak, peak_step,
//                                   snow_bal_err].
typedef struct bm_hydro_runoff_params {
    uint32_t n_basins; // [1, 131072]
    uint32_t n_steps;  // [1, 16384], n_basins * n_steps <= 33554432
    float dt_hr;       // > 0 (hours)
    uint32_t threads;  // 0 = auto, <= BM_HYDRO_MAX_THREADS
    uint32_t flags;    // bitmask of BM_HYDRO_RUNOFF_FLAG_*
} bm_hydro_runoff_params;

// 6. 2D Depth-Averaged Solute Advection-Dispersion & Exner Sediment parameters.
//    All 2D spatial arrays use row-major [ny][nx] layout.
//    sed_summary_out[8] = [solute_mass_init, solute_mass_final,
//                          solute_rel_err, bed_vol_init, bed_vol_final,
//                          bed_rel_err, c_max, qb_max].
typedef struct bm_hydro_sediment_params {
    uint32_t nx;       // [4, 2048]
    uint32_t ny;       // [4, 2048], nx * ny <= 4194304
    uint32_t n_steps;  // [1, 4096]
    float dx;          // > 0 (m)
    float dy;          // > 0 (m)
    float dt;          // > 0 (s)
    float d_long;      // >= 0 (m^2/s, base longitudinal dispersion)
    float d_trans;     // >= 0 (m^2/s, base transverse dispersion)
    float alpha_l;     // >= 0 (m, velocity-scaled longitudinal dispersivity)
    float alpha_t;     // >= 0 (m, velocity-scaled transverse dispersivity)
    float k_decay;     // >= 0 (1/s, first-order solute decay)
    float gravity;     // > 0 (m/s^2, 0 -> 9.80665f)
    float rho_w;       // > 0 (kg/m^3, 0 -> 1000.0f)
    float rho_s;       // > rho_w (kg/m^3, 0 -> 2650.0f)
    float d50;         // > 0 (m, median grain size, 0 -> 1.0e-3f)
    float manning_n;   // >= 0 (s/m^(1/3))
    float theta_crit;  // >= 0 (Shields critical parameter)
    float mpm_coeff;   // >= 0 (Meyer-Peter-Muller coefficient)
    float porosity;    // in [0, 1) (bed porosity lambda_p)
    float beta_slope;  // >= 0 (downslope gravity bedload diffusion factor)
    float h_dry;       // >= 0 (m, 0 -> 1.0e-6f)
    uint32_t threads;  // 0 = auto, <= BM_HYDRO_MAX_THREADS
    uint32_t flags;    // bitmask of BM_HYDRO_SED_FLAG_*
} bm_hydro_sediment_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep zero-overhead MTLSharedEvent spin waits.
typedef struct bm_hydro_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_hydro_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_hydro_swe2d_params bm_hydro_swe2d_params_default(uint32_t nx, uint32_t ny,
                                                    uint32_t n_steps, float dx,
                                                    float dy, float dt);
bm_hydro_saint_venant_params
bm_hydro_saint_venant_params_default(uint32_t n_reaches, uint32_t n_cells,
                                     uint32_t n_steps, float dx, float dt);
bm_hydro_richards_params
bm_hydro_richards_params_default(uint32_t n_cols, uint32_t n_layers,
                                 uint32_t n_steps, float dz, float dt);
bm_hydro_aquifer_params bm_hydro_aquifer_params_default(uint32_t nx,
                                                        uint32_t ny,
                                                        uint32_t n_iters,
                                                        float dx, float dy,
                                                        float dt);
bm_hydro_runoff_params bm_hydro_runoff_params_default(uint32_t n_basins,
                                                      uint32_t n_steps,
                                                      float dt_hr);
bm_hydro_sediment_params bm_hydro_sediment_params_default(uint32_t nx,
                                                          uint32_t ny,
                                                          uint32_t n_steps,
                                                          float dx, float dy,
                                                          float dt);

bm_status bm_hydro_swe2d_params_check(const bm_hydro_swe2d_params *p);
bm_status
bm_hydro_saint_venant_params_check(const bm_hydro_saint_venant_params *p);
bm_status bm_hydro_richards_params_check(const bm_hydro_richards_params *p);
bm_status bm_hydro_aquifer_params_check(const bm_hydro_aquifer_params *p);
bm_status bm_hydro_runoff_params_check(const bm_hydro_runoff_params *p);
bm_status bm_hydro_sediment_params_check(const bm_hydro_sediment_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_hydro_swe2d_f32(const float *h_in, const float *qx_in,
                                 const float *qy_in, const float *zb_in,
                                 const float *manning_in, const float *rain_in,
                                 float *h_out, float *qx_out, float *qy_out,
                                 float *swe_summary_out,
                                 const bm_hydro_swe2d_params *params,
                                 bm_hydro_info *info);

bm_status bm_cpu_hydro_saint_venant_f32(
    const float *y_in, const float *q_in, const float *reach_cfg_in,
    const float *s0_in, const float *manning_in, const float *b_width_in,
    const float *q_up_series_in, float *y_out, float *q_out,
    float *reach_stats_out, const bm_hydro_saint_venant_params *params,
    bm_hydro_info *info);

bm_status bm_cpu_hydro_richards_f32(const float *psi_in,
                                    const float *soil_cfg_in,
                                    const float *root_sink_in, float *psi_out,
                                    float *theta_out, float *col_balance_out,
                                    const bm_hydro_richards_params *params,
                                    bm_hydro_info *info);

bm_status bm_cpu_hydro_aquifer_f32(
    const float *h_init_in, const float *trans_k_in, const float *zb_in,
    const float *source_w_in, const float *bc_mask_in, const float *riv_cond_in,
    const float *riv_stage_in, float *h_out, float *qx_out, float *qy_out,
    float *aq_summary_out, const bm_hydro_aquifer_params *params,
    bm_hydro_info *info);

bm_status bm_cpu_hydro_runoff_f32(const float *precip_in, const float *temp_in,
                                  const float *basin_cfg_in, float *q_out,
                                  float *runoff_out, float *swe_out,
                                  float *basin_stats_out,
                                  const bm_hydro_runoff_params *params,
                                  bm_hydro_info *info);

bm_status bm_cpu_hydro_sediment_f32(const float *h_in, const float *u_in,
                                    const float *v_in, const float *c_in,
                                    const float *zb_in, float *c_out,
                                    float *zb_out, float *qbx_out,
                                    float *qby_out, float *sed_summary_out,
                                    const bm_hydro_sediment_params *params,
                                    bm_hydro_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Hydrology Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_hydro bm_gpu_hydro;

bm_status bm_gpu_hydro_create(void *device, void *queue, bm_hydro_mode mode,
                              bm_gpu_hydro **out, char *message,
                              size_t message_size);
void bm_gpu_hydro_free(bm_gpu_hydro *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_HYDRO_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_hydro_set_split(bm_gpu_hydro *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// full M x M and M x N overlaps, PSO threadgroup/simdgroup invariants, and
// pre-allocate ALL scratch (UINT32_MAX per-buffer, 4 GiB total) BEFORE opening
// [cb computeCommandEncoder]. Recycle scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.

bm_status bm_gpu_hydro_swe2d_f32_encode(
    bm_gpu_hydro *ctx, void *cb, bm_hydro_buf h_in, bm_hydro_buf qx_in,
    bm_hydro_buf qy_in, bm_hydro_buf zb_in, bm_hydro_buf manning_in,
    bm_hydro_buf rain_in, bm_hydro_buf h_out, bm_hydro_buf qx_out,
    bm_hydro_buf qy_out, bm_hydro_buf swe_summary_out, bm_hydro_buf summary,
    const bm_hydro_swe2d_params *params);

bm_status bm_gpu_hydro_saint_venant_f32_encode(
    bm_gpu_hydro *ctx, void *cb, bm_hydro_buf y_in, bm_hydro_buf q_in,
    bm_hydro_buf reach_cfg_in, bm_hydro_buf s0_in, bm_hydro_buf manning_in,
    bm_hydro_buf b_width_in, bm_hydro_buf q_up_series_in, bm_hydro_buf y_out,
    bm_hydro_buf q_out, bm_hydro_buf reach_stats_out, bm_hydro_buf summary,
    const bm_hydro_saint_venant_params *params);

bm_status bm_gpu_hydro_richards_f32_encode(
    bm_gpu_hydro *ctx, void *cb, bm_hydro_buf psi_in, bm_hydro_buf soil_cfg_in,
    bm_hydro_buf root_sink_in, bm_hydro_buf psi_out, bm_hydro_buf theta_out,
    bm_hydro_buf col_balance_out, bm_hydro_buf summary,
    const bm_hydro_richards_params *params);

bm_status bm_gpu_hydro_aquifer_f32_encode(
    bm_gpu_hydro *ctx, void *cb, bm_hydro_buf h_init_in,
    bm_hydro_buf trans_k_in, bm_hydro_buf zb_in, bm_hydro_buf source_w_in,
    bm_hydro_buf bc_mask_in, bm_hydro_buf riv_cond_in,
    bm_hydro_buf riv_stage_in, bm_hydro_buf h_out, bm_hydro_buf qx_out,
    bm_hydro_buf qy_out, bm_hydro_buf aq_summary_out, bm_hydro_buf summary,
    const bm_hydro_aquifer_params *params);

bm_status bm_gpu_hydro_runoff_f32_encode(
    bm_gpu_hydro *ctx, void *cb, bm_hydro_buf precip_in, bm_hydro_buf temp_in,
    bm_hydro_buf basin_cfg_in, bm_hydro_buf q_out, bm_hydro_buf runoff_out,
    bm_hydro_buf swe_out, bm_hydro_buf basin_stats_out, bm_hydro_buf summary,
    const bm_hydro_runoff_params *params);

bm_status bm_gpu_hydro_sediment_f32_encode(
    bm_gpu_hydro *ctx, void *cb, bm_hydro_buf h_in, bm_hydro_buf u_in,
    bm_hydro_buf v_in, bm_hydro_buf c_in, bm_hydro_buf zb_in,
    bm_hydro_buf c_out, bm_hydro_buf zb_out, bm_hydro_buf qbx_out,
    bm_hydro_buf qby_out, bm_hydro_buf sed_summary_out, bm_hydro_buf summary,
    const bm_hydro_sediment_params *params);

// Synchronous operations honoring ctx's configured bm_hydro_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_HYDRO_CPU and BM_HYDRO_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_HYDRO_GPU and BM_HYDRO_AUTO (routing
// to GPU whenever any buffer is private). Safe for concurrent callers sharing
// ctx.

bm_status bm_gpu_hydro_swe2d_f32(bm_gpu_hydro *ctx, bm_hydro_buf h_in,
                                 bm_hydro_buf qx_in, bm_hydro_buf qy_in,
                                 bm_hydro_buf zb_in, bm_hydro_buf manning_in,
                                 bm_hydro_buf rain_in, bm_hydro_buf h_out,
                                 bm_hydro_buf qx_out, bm_hydro_buf qy_out,
                                 bm_hydro_buf swe_summary_out,
                                 const bm_hydro_swe2d_params *params,
                                 bm_hydro_info *info);

bm_status bm_gpu_hydro_saint_venant_f32(
    bm_gpu_hydro *ctx, bm_hydro_buf y_in, bm_hydro_buf q_in,
    bm_hydro_buf reach_cfg_in, bm_hydro_buf s0_in, bm_hydro_buf manning_in,
    bm_hydro_buf b_width_in, bm_hydro_buf q_up_series_in, bm_hydro_buf y_out,
    bm_hydro_buf q_out, bm_hydro_buf reach_stats_out,
    const bm_hydro_saint_venant_params *params, bm_hydro_info *info);

bm_status bm_gpu_hydro_richards_f32(bm_gpu_hydro *ctx, bm_hydro_buf psi_in,
                                    bm_hydro_buf soil_cfg_in,
                                    bm_hydro_buf root_sink_in,
                                    bm_hydro_buf psi_out,
                                    bm_hydro_buf theta_out,
                                    bm_hydro_buf col_balance_out,
                                    const bm_hydro_richards_params *params,
                                    bm_hydro_info *info);

bm_status bm_gpu_hydro_aquifer_f32(
    bm_gpu_hydro *ctx, bm_hydro_buf h_init_in, bm_hydro_buf trans_k_in,
    bm_hydro_buf zb_in, bm_hydro_buf source_w_in, bm_hydro_buf bc_mask_in,
    bm_hydro_buf riv_cond_in, bm_hydro_buf riv_stage_in, bm_hydro_buf h_out,
    bm_hydro_buf qx_out, bm_hydro_buf qy_out, bm_hydro_buf aq_summary_out,
    const bm_hydro_aquifer_params *params, bm_hydro_info *info);

bm_status bm_gpu_hydro_runoff_f32(bm_gpu_hydro *ctx, bm_hydro_buf precip_in,
                                  bm_hydro_buf temp_in,
                                  bm_hydro_buf basin_cfg_in, bm_hydro_buf q_out,
                                  bm_hydro_buf runoff_out, bm_hydro_buf swe_out,
                                  bm_hydro_buf basin_stats_out,
                                  const bm_hydro_runoff_params *params,
                                  bm_hydro_info *info);

bm_status bm_gpu_hydro_sediment_f32(bm_gpu_hydro *ctx, bm_hydro_buf h_in,
                                    bm_hydro_buf u_in, bm_hydro_buf v_in,
                                    bm_hydro_buf c_in, bm_hydro_buf zb_in,
                                    bm_hydro_buf c_out, bm_hydro_buf zb_out,
                                    bm_hydro_buf qbx_out, bm_hydro_buf qby_out,
                                    bm_hydro_buf sed_summary_out,
                                    const bm_hydro_sediment_params *params,
                                    bm_hydro_info *info);

#ifdef __cplusplus
}
#endif

#endif
