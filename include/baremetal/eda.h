// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_EDA_H
#define BAREMETAL_EDA_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine VLSI physical design and Electronic Design Automation (EDA)
// engine across 10-core pure normal-mode ARM64 NEON CPU, runtime-compiled
// Metal GPU (MTLMathModeSafe), and unified-memory concurrent execution
// (BM_EDA_HETERO), with zero Apple compute framework dependencies:
//
//   1. Exact Half-Perimeter Wirelength (HPWL) & Smooth Weighted-Average (WA) /
//      Log-Sum-Exp (LSE) Netlist Gradient (bm_{cpu,gpu}_eda_hpwl_grad_f32):
//      Evaluates exact weighted HPWL, overflow-proof max-shifted WA and LSE
//      smooth wirelength objectives, and exact per-cell gradients across CSR
//      hypergraphs (arbitrary fanout including giant clock nets) with 48-bit
//      Knuth double-float global reductions.
//
//   2. Single-Command-Buffer 2D Electrostatic Density Potential & Electric-
//      Field Force (ePlace / DREAMPlace, bm_{cpu,gpu}_eda_density_efield_f32):
//      Deposits exact C^1 area-conserving cell-to-bin density rho(u, v) on an
//      Mx x My grid (with optional fixed macro/dark-node density and overflow
//      metrics), solves the 2D discrete Neumann Poisson equation
//      -nabla_h^2 phi = rho - mean(rho) via self-contained 2D DCT-II / IDCT-II,
//      computes spectral electric fields E = (Ex, Ey) = -nabla phi via 2D
//      sine-cosine spectral transforms, and integrates exact variational cell
//      forces F_i = -nabla_{r_i} E_elec = iint_{cell_i} E(x, y) dx dy.
//
//   3. Single-Command-Buffer Multi-Step Nesterov ePlace Analytical Global
//      Placement (bm_{cpu,gpu}_eda_place_step_f32):
//      Fuses K Nesterov-accelerated Barzilai-Borwein / Lipschitz global
//      placement iterations inside one command buffer with zero host syncs:
//      WA/LSE wirelength gradient, 2D DCT electrostatic force, adaptive
//      density multiplier lambda_k, Lipschitz step estimation, and strict
//      die-boundary projection [0, W - w_i] x [0, H - h_i].
//
//   4. Parallel Optimal Row Legalization (Abacus Quadratic-Displacement
//      Legalizer, bm_{cpu,gpu}_eda_legalize_rows_f32):
//      Solves exact per-row quadratic-displacement legalization
//      min sum_{i in r} w_i (x_i - x_i^init)^2 subject to x_i + width_i <=
//      x_{i+1} and row bounds [x_min, x_max] (continuous exact tree-parallel
//      PAVA / Abacus or site-grid snapped), reporting L1, weighted quadratic,
//      and max displacement and rejecting capacity overflow with BM_ERR_RANGE.
//
//   5. Levelized Parallel Static Timing Analysis (STA,
//      bm_{cpu,gpu}_eda_sta_propagate_f32):
//      Propagates exact multi-corner Late/Early Arrival Times, Required Times,
//      Setup/Hold Slacks, WNS, and TNS across topological DAG levels with
//      Elmore RC interconnect wire delay and linear slew/load gate delay
//      inside one command buffer, detecting cyclic or invalid level tables
//      with BM_ERR_RANGE.
//
//   6. Parallel 2D/3D Pattern-Route & Congestion-Aware Global Routing
//      (bm_{cpu,gpu}_eda_global_route_u32):
//      Routes two-pin nets on a Gx x Gy G-cell grid across L metal layers
//      using O(1) prefix-sum L-shape, Z-shape, and bounded-maze C-detour
//      evaluation with deterministic multi-phase rip-up-and-reroute history
//      penalties, outputting exact per-edge wire usage, total wirelength,
//      total overflow, and compact Manhattan path segments.
//
// Status priority:
//   - Structural / NULL / alignment / bounds / overlap errors return
//     BM_ERR_ARG (descriptor out-of-range fields return BM_ERR_RANGE;
//     descriptor non-finite floats return BM_ERR_NONFINITE).
//   - Data validation errors inside buffers strictly prioritize
//     BM_ERR_NONFINITE over BM_ERR_RANGE across all modes and whether info is
//     NULL or non-NULL.

#define BM_EDA_MAX_THREADS 16u
#define BM_EDA_MAX_CELLS 2097152u
#define BM_EDA_MAX_NETS 2097152u
#define BM_EDA_MAX_PINS 16777216u
#define BM_EDA_MIN_GRID 8u
#define BM_EDA_MAX_GRID 2048u
#define BM_EDA_MAX_GRID_BINS 4194304u
#define BM_EDA_MAX_PLACE_ITERS 256u
#define BM_EDA_MAX_ROWS 65536u
#define BM_EDA_MAX_LEGALIZE_CELLS 4194304u
#define BM_EDA_MAX_STA_PINS 2097152u
#define BM_EDA_MAX_STA_EDGES 8388608u
#define BM_EDA_MAX_STA_CORNERS 64u
#define BM_EDA_MAX_ROUTE_NETS 2097152u
#define BM_EDA_MAX_ROUTE_GRID 2048u
#define BM_EDA_MAX_ROUTE_CELLS 4194304u
#define BM_EDA_MAX_ROUTE_LAYERS 8u
#define BM_EDA_MAX_ROUTE_ITERS 32u
#define BM_EDA_MAX_ROUTE_DETOUR 16u
#define BM_EDA_MAX_ROUTE_Z_SAMPLES 64u
#define BM_EDA_SUMMARY_FLOATS 4u

// Allows signed values in fixed_density (useful for pure Neumann Poisson
// eigenmode verification). By default fixed_density must be >= 0.0f.
#define BM_EDA_DENSITY_SIGNED_FIXED (1u << 0)

typedef enum bm_eda_mode {
    BM_EDA_AUTO = 0,
    BM_EDA_GPU = 1,
    BM_EDA_CPU = 2,
    BM_EDA_HETERO = 3
} bm_eda_mode;

typedef enum bm_eda_wl_model {
    BM_EDA_WL_WA = 0,
    BM_EDA_WL_LSE = 1
} bm_eda_wl_model;

typedef enum bm_eda_route_kind {
    BM_EDA_ROUTE_TRIVIAL = 0,
    BM_EDA_ROUTE_L_HV = 1,
    BM_EDA_ROUTE_L_VH = 2,
    BM_EDA_ROUTE_Z_HVH = 3,
    BM_EDA_ROUTE_Z_VHV = 4,
    BM_EDA_ROUTE_C_HVH = 5,
    BM_EDA_ROUTE_C_VHV = 6
} bm_eda_route_kind;

// Threads (0 = every performance core; > BM_EDA_MAX_THREADS -> BM_ERR_RANGE)
// and flags (must be 0). Passing NULL selects defaults.
typedef struct bm_eda_params {
    uint32_t threads;
    uint32_t flags;
} bm_eda_params;

// Synchronous diagnostics filled when info != NULL. Pass NULL in timed loops
// to avoid synchronous GPU timestamp waits.
typedef struct bm_eda_info {
    uint64_t gpu_items;
    uint64_t cpu_items;
    double gpu_ns;
    double output_rms;
    double output_peak;
    double total_hpwl;
    double total_smooth_wl;
    double elec_energy;
    double overflow_ratio;
    double total_disp;
    double max_disp;
    double worst_setup_slack;
    double total_setup_tns;
    double worst_hold_slack;
    double total_hold_tns;
    uint64_t route_wirelength;
    uint64_t route_overflow;
} bm_eda_info;

// 1. Half-perimeter and smooth WA/LSE wirelength + gradient descriptor.
typedef struct bm_eda_hpwl_desc {
    uint32_t n_cells;
    uint32_t n_nets;
    uint32_t n_pins;
    bm_eda_wl_model model;
    float gamma;
    uint32_t flags;
} bm_eda_hpwl_desc;

// 2. 2D electrostatic density, Neumann Poisson potential & eField descriptor.
// mx and my must be powers of two in [BM_EDA_MIN_GRID, BM_EDA_MAX_GRID].
typedef struct bm_eda_density_desc {
    uint32_t n_cells;
    uint32_t mx;
    uint32_t my;
    float die_w;
    float die_h;
    float target_density;
    uint32_t flags;
} bm_eda_density_desc;

// 3. Multi-step Nesterov ePlace global placement descriptor.
typedef struct bm_eda_place_desc {
    uint32_t n_cells;
    uint32_t n_nets;
    uint32_t n_pins;
    uint32_t mx;
    uint32_t my;
    uint32_t n_iters;
    bm_eda_wl_model model;
    float die_w;
    float die_h;
    float gamma;
    float target_density;
    float init_lambda;
    float lambda_mult;
    float init_step;
    float min_step;
    float max_step;
    uint32_t flags;
} bm_eda_place_desc;

// 4. Optimal quadratic-displacement Abacus row legalization descriptor.
// site_width == 0.0f selects exact continuous quadratic legalization;
// site_width > 0.0f snaps each cluster origin to the site grid.
typedef struct bm_eda_legalize_desc {
    uint32_t n_rows;
    uint32_t n_cells;
    float x_min;
    float x_max;
    float site_width;
    uint32_t flags;
} bm_eda_legalize_desc;

// 5. Levelized multi-corner Static Timing Analysis (STA) structures.
// One directed timing arc u -> v (32 bytes).
typedef struct bm_eda_sta_arc {
    float d0;
    float k_slew;
    float k_cap;
    float c_load;
    float r_drv;
    float c_wire;
    float rc_pi;
    float early_ratio;
} bm_eda_sta_arc;

// One PVT timing corner / scenario (32 bytes).
typedef struct bm_eda_sta_corner {
    float delay_scale_late;
    float delay_scale_early;
    float rc_scale_late;
    float rc_scale_early;
    float slew_scale;
    float clock_period;
    float setup_margin;
    float hold_margin;
} bm_eda_sta_corner;

typedef struct bm_eda_sta_desc {
    uint32_t n_pins;
    uint32_t n_edges;
    uint32_t n_levels;
    uint32_t n_corners;
    uint32_t flags;
} bm_eda_sta_desc;

// 6. Congestion-aware 2D/3D global routing structures.
// One two-pin net (16 bytes): connects G-cell (x0, y0) to (x1, y1).
typedef struct bm_eda_route_net {
    uint32_t x0;
    uint32_t y0;
    uint32_t x1;
    uint32_t y1;
} bm_eda_route_net;

// One routed Manhattan path (32 bytes):
//   TRIVIAL: (x0, y0) == (x1, y1), length = 0
//   L_HV:    (x0, y0) -> (x1, y0) -> (x1, y1)
//   L_VH:    (x0, y0) -> (x0, y1) -> (x1, y1)
//   Z_HVH / C_HVH: (x0, y0) -> (bend_x, y0) -> (bend_x, y1) -> (x1, y1)
//   Z_VHV / C_VHV: (x0, y0) -> (x0, bend_y) -> (x1, bend_y) -> (x1, y1)
typedef struct bm_eda_route_path {
    uint32_t kind;
    uint32_t bend_x;
    uint32_t bend_y;
    uint32_t length;
    uint32_t layer_h;
    uint32_t layer_v;
    uint32_t via_count;
    uint32_t cost_lo;
} bm_eda_route_path;

typedef struct bm_eda_route_desc {
    uint32_t gx;
    uint32_t gy;
    uint32_t n_layers;
    uint32_t n_nets;
    uint32_t n_iters;
    uint32_t detour_radius;
    uint32_t max_z_samples;
    uint32_t via_cost;
    uint32_t penalty;
    uint32_t hist_step;
    uint32_t flags;
} bm_eda_route_desc;

// ---------------------------------------------------------------------------
// Validation & Pure Graph Helpers
// ---------------------------------------------------------------------------

bm_status bm_eda_params_check(const bm_eda_params *params);
bm_status bm_eda_hpwl_desc_check(const bm_eda_hpwl_desc *desc);
bm_status bm_eda_density_desc_check(const bm_eda_density_desc *desc);
bm_status bm_eda_place_desc_check(const bm_eda_place_desc *desc);
bm_status bm_eda_legalize_desc_check(const bm_eda_legalize_desc *desc);
bm_status bm_eda_sta_desc_check(const bm_eda_sta_desc *desc);
bm_status bm_eda_route_desc_check(const bm_eda_route_desc *desc);

// Builds outgoing-arc CSR (out_ptr[n_pins+1], out_dst[n_edges],
// out_eid[n_edges]) from incoming-arc CSR (in_ptr[n_pins+1], in_src[n_edges]).
bm_status bm_eda_sta_build_rev_csr(uint32_t n_pins, uint32_t n_edges,
                                   const uint32_t *in_ptr,
                                   const uint32_t *in_src, uint32_t *out_ptr,
                                   uint32_t *out_dst, uint32_t *out_eid);

// Computes deterministic topological level sets via Kahn's algorithm.
// Writes level count to *n_levels_out, offsets to level_ptr_out[n_pins+1]
// (valid through *n_levels_out), and pin permutation to level_pins_out[n_pins].
// Returns BM_ERR_RANGE if the graph contains a cycle or invalid pin indices.
bm_status bm_eda_sta_toposort_levels(uint32_t n_pins, uint32_t n_edges,
                                     const uint32_t *in_ptr,
                                     const uint32_t *in_src,
                                     uint32_t *n_levels_out,
                                     uint32_t *level_ptr_out,
                                     uint32_t *level_pins_out);

// ---------------------------------------------------------------------------
// CPU Engine (10-Core Pure Normal-Mode ARM64 NEON)
// ---------------------------------------------------------------------------

// net_ptr: [n_nets + 1], pin_cell: [n_pins],
// pin_ox / pin_oy: [n_pins] or NULL, net_weight: [n_nets] or NULL,
// cell_x / cell_y: [n_cells],
// grad_x_out / grad_y_out: [n_cells] (required),
// net_hpwl_out / net_smooth_out: [n_nets] or NULL,
// totals_out: [2] float {total_hpwl, total_smooth_wl} (required).
bm_status bm_cpu_eda_hpwl_grad_f32(
    const bm_eda_hpwl_desc *desc, const uint32_t *net_ptr,
    const uint32_t *pin_cell, const float *pin_ox, const float *pin_oy,
    const float *net_weight, const float *cell_x, const float *cell_y,
    float *grad_x_out, float *grad_y_out, float *net_hpwl_out,
    float *net_smooth_out, float *totals_out, const bm_eda_params *params,
    bm_eda_info *info);

// cell_x / cell_y / cell_w / cell_h: [n_cells] (may be NULL if n_cells == 0),
// fixed_density: [my * mx] or NULL (required if n_cells == 0),
// density_out / phi_out / ex_out / ey_out: [my * mx] (all optional except at
// least one of phi_out or force_x_out/force_y_out; NULL allowed for unused),
// force_x_out / force_y_out: [n_cells] (required when n_cells > 0),
// totals_out: [4] float {elec_energy, overflow_area, overflow_ratio, max_rho}
// (required).
bm_status bm_cpu_eda_density_efield_f32(
    const bm_eda_density_desc *desc, const float *cell_x, const float *cell_y,
    const float *cell_w, const float *cell_h, const float *fixed_density,
    float *density_out, float *phi_out, float *ex_out, float *ey_out,
    float *force_x_out, float *force_y_out, float *totals_out,
    const bm_eda_params *params, bm_eda_info *info);

// Runs desc->n_iters Nesterov ePlace global placement steps.
// cell_x_out / cell_y_out: [n_cells] (required, must not overlap inputs),
// metrics_out: [4] float {final_hpwl, final_smooth_wl, final_overflow_ratio,
// final_lambda} (required).
bm_status bm_cpu_eda_place_step_f32(
    const bm_eda_place_desc *desc, const uint32_t *net_ptr,
    const uint32_t *pin_cell, const float *pin_ox, const float *pin_oy,
    const float *net_weight, const float *cell_x_in, const float *cell_y_in,
    const float *cell_w, const float *cell_h, const float *fixed_density,
    float *cell_x_out, float *cell_y_out, float *metrics_out,
    const bm_eda_params *params, bm_eda_info *info);

// row_ptr: [n_rows + 1], row_bounds: [n_rows, 2] {xmin, xmax} or NULL,
// cell_x_init / cell_w: [n_cells], cell_weight: [n_cells] or NULL,
// cell_x_out: [n_cells] (required),
// totals_out: [3] float {total_l1_disp, total_quad_cost, max_disp} (required).
bm_status bm_cpu_eda_legalize_rows_f32(
    const bm_eda_legalize_desc *desc, const uint32_t *row_ptr,
    const float *row_bounds, const float *cell_x_init, const float *cell_w,
    const float *cell_weight, float *cell_x_out, float *totals_out,
    const bm_eda_params *params, bm_eda_info *info);

// level_ptr: [n_levels + 1], level_pins: [n_pins],
// in_ptr: [n_pins + 1], in_src: [n_edges],
// out_ptr: [n_pins + 1], out_dst: [n_edges], out_eid: [n_edges],
// arcs: [n_edges] bm_eda_sta_arc, corners: [n_corners] bm_eda_sta_corner,
// pin_slew: [n_pins] or NULL,
// pi_arr_late / pi_arr_early / po_req_offset / po_hold_offset: [n_pins] or NULL,
// arr_late_out / arr_early_out / req_late_out / req_early_out:
//     [n_corners * n_pins] or NULL,
// slack_setup_out / slack_hold_out: [n_corners * n_pins] (required),
// corner_metrics_out: [n_corners * 4] float
//     {min_setup_slack, tns_setup, min_hold_slack, tns_hold} (required).
bm_status bm_cpu_eda_sta_propagate_f32(
    const bm_eda_sta_desc *desc, const uint32_t *level_ptr,
    const uint32_t *level_pins, const uint32_t *in_ptr, const uint32_t *in_src,
    const uint32_t *out_ptr, const uint32_t *out_dst, const uint32_t *out_eid,
    const bm_eda_sta_arc *arcs, const bm_eda_sta_corner *corners,
    const float *pin_slew, const float *pi_arr_late, const float *pi_arr_early,
    const float *po_req_offset, const float *po_hold_offset,
    float *arr_late_out, float *arr_early_out, float *req_late_out,
    float *req_early_out, float *slack_setup_out, float *slack_hold_out,
    float *corner_metrics_out, const bm_eda_params *params, bm_eda_info *info);

// nets: [n_nets] bm_eda_route_net,
// h_cap: [gy * (gx - 1)], v_cap: [(gy - 1) * gx],
// h_usage_out: [gy * (gx - 1)] (required),
// v_usage_out: [(gy - 1) * gx] (required),
// paths_out: [n_nets] bm_eda_route_path (required),
// totals_out: [4] uint32_t {wl_lo, wl_hi, ovf_lo, ovf_hi} (required).
bm_status bm_cpu_eda_global_route_u32(
    const bm_eda_route_desc *desc, const bm_eda_route_net *nets,
    const uint32_t *h_cap, const uint32_t *v_cap, uint32_t *h_usage_out,
    uint32_t *v_usage_out, bm_eda_route_path *paths_out, uint32_t *totals_out,
    const bm_eda_params *params, bm_eda_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and Whole-Machine HETERO Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
// id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------
//
// Buffer semantics:
//   - BM_EDA_CPU and BM_EDA_HETERO require MTLStorageModeShared buffers and
//     reject MTLStorageModePrivate buffers with BM_ERR_ARG.
//   - BM_EDA_GPU, BM_EDA_AUTO, and all composable _encode APIs accept both
//     MTLStorageModeShared and MTLStorageModePrivate buffers.
//   - All _encode byte offsets must be multiples of 4 and satisfy 32-bit range
//     bounds; all scratch is validated and reserved before opening any compute
//     encoder so a failed call leaves the caller's command buffer untouched.
//   - Optional 16-byte summary_buf on _encode receives 4 float32 values:
//     {rms, peak, primary_metric, status_code} where status_code is 0.0f
//     (BM_OK), 1.0f (BM_ERR_NONFINITE), or 2.0f (BM_ERR_RANGE).

typedef struct bm_gpu_eda bm_gpu_eda;

bm_status bm_gpu_eda_create(void *device, void *queue, bm_eda_mode mode,
                            bm_gpu_eda **out, char *message,
                            size_t message_size);
void bm_gpu_eda_free(bm_gpu_eda *ctx);

// Fixes the GPU fraction of BM_EDA_HETERO calls at gpu_frac in (0, 1), or
// restores adaptive warm-clock calibration when gpu_frac == 0.0f.
bm_status bm_gpu_eda_set_split(bm_gpu_eda *ctx, float gpu_frac);

// Synchronous GPU / AUTO / CPU / HETERO entry points (buffers at offset 0).
bm_status bm_gpu_eda_hpwl_grad_f32(
    bm_gpu_eda *ctx, const bm_eda_hpwl_desc *desc, void *net_ptr_buf,
    void *pin_cell_buf, void *pin_ox_buf, void *pin_oy_buf,
    void *net_weight_buf, void *cell_x_buf, void *cell_y_buf,
    void *grad_x_out_buf, void *grad_y_out_buf, void *net_hpwl_out_buf,
    void *net_smooth_out_buf, void *totals_out_buf,
    const bm_eda_params *params, bm_eda_info *info);

bm_status bm_gpu_eda_density_efield_f32(
    bm_gpu_eda *ctx, const bm_eda_density_desc *desc, void *cell_x_buf,
    void *cell_y_buf, void *cell_w_buf, void *cell_h_buf,
    void *fixed_density_buf, void *density_out_buf, void *phi_out_buf,
    void *ex_out_buf, void *ey_out_buf, void *force_x_out_buf,
    void *force_y_out_buf, void *totals_out_buf, const bm_eda_params *params,
    bm_eda_info *info);

bm_status bm_gpu_eda_place_step_f32(
    bm_gpu_eda *ctx, const bm_eda_place_desc *desc, void *net_ptr_buf,
    void *pin_cell_buf, void *pin_ox_buf, void *pin_oy_buf,
    void *net_weight_buf, void *cell_x_in_buf, void *cell_y_in_buf,
    void *cell_w_buf, void *cell_h_buf, void *fixed_density_buf,
    void *cell_x_out_buf, void *cell_y_out_buf, void *metrics_out_buf,
    const bm_eda_params *params, bm_eda_info *info);

bm_status bm_gpu_eda_legalize_rows_f32(
    bm_gpu_eda *ctx, const bm_eda_legalize_desc *desc, void *row_ptr_buf,
    void *row_bounds_buf, void *cell_x_init_buf, void *cell_w_buf,
    void *cell_weight_buf, void *cell_x_out_buf, void *totals_out_buf,
    const bm_eda_params *params, bm_eda_info *info);

bm_status bm_gpu_eda_sta_propagate_f32(
    bm_gpu_eda *ctx, const bm_eda_sta_desc *desc, void *level_ptr_buf,
    void *level_pins_buf, void *in_ptr_buf, void *in_src_buf,
    void *out_ptr_buf, void *out_dst_buf, void *out_eid_buf, void *arcs_buf,
    void *corners_buf, void *pin_slew_buf, void *pi_arr_late_buf,
    void *pi_arr_early_buf, void *po_req_offset_buf, void *po_hold_offset_buf,
    void *arr_late_out_buf, void *arr_early_out_buf, void *req_late_out_buf,
    void *req_early_out_buf, void *slack_setup_out_buf,
    void *slack_hold_out_buf, void *corner_metrics_out_buf,
    const bm_eda_params *params, bm_eda_info *info);

bm_status bm_gpu_eda_global_route_u32(
    bm_gpu_eda *ctx, const bm_eda_route_desc *desc, void *nets_buf,
    void *h_cap_buf, void *v_cap_buf, void *h_usage_out_buf,
    void *v_usage_out_buf, void *paths_out_buf, void *totals_out_buf,
    const bm_eda_params *params, bm_eda_info *info);

// Single-command-buffer composable encoders (zero host waits, zero completion
// handlers, per-slot MTLSharedEvent scratch recycling, pre-encoder atomicity).
bm_status bm_gpu_eda_hpwl_grad_f32_encode(
    bm_gpu_eda *ctx, void *cb, const bm_eda_hpwl_desc *desc, void *net_ptr_buf,
    size_t net_ptr_off, void *pin_cell_buf, size_t pin_cell_off,
    void *pin_ox_buf, size_t pin_ox_off, void *pin_oy_buf, size_t pin_oy_off,
    void *net_weight_buf, size_t net_weight_off, void *cell_x_buf,
    size_t cell_x_off, void *cell_y_buf, size_t cell_y_off,
    void *grad_x_out_buf, size_t grad_x_out_off, void *grad_y_out_buf,
    size_t grad_y_out_off, void *net_hpwl_out_buf, size_t net_hpwl_out_off,
    void *net_smooth_out_buf, size_t net_smooth_out_off, void *totals_out_buf,
    size_t totals_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_eda_density_efield_f32_encode(
    bm_gpu_eda *ctx, void *cb, const bm_eda_density_desc *desc,
    void *cell_x_buf, size_t cell_x_off, void *cell_y_buf, size_t cell_y_off,
    void *cell_w_buf, size_t cell_w_off, void *cell_h_buf, size_t cell_h_off,
    void *fixed_density_buf, size_t fixed_density_off, void *density_out_buf,
    size_t density_out_off, void *phi_out_buf, size_t phi_out_off,
    void *ex_out_buf, size_t ex_out_off, void *ey_out_buf, size_t ey_out_off,
    void *force_x_out_buf, size_t force_x_out_off, void *force_y_out_buf,
    size_t force_y_out_off, void *totals_out_buf, size_t totals_out_off,
    void *summary_buf, size_t summary_off);

bm_status bm_gpu_eda_place_step_f32_encode(
    bm_gpu_eda *ctx, void *cb, const bm_eda_place_desc *desc,
    void *net_ptr_buf, size_t net_ptr_off, void *pin_cell_buf,
    size_t pin_cell_off, void *pin_ox_buf, size_t pin_ox_off, void *pin_oy_buf,
    size_t pin_oy_off, void *net_weight_buf, size_t net_weight_off,
    void *cell_x_in_buf, size_t cell_x_in_off, void *cell_y_in_buf,
    size_t cell_y_in_off, void *cell_w_buf, size_t cell_w_off,
    void *cell_h_buf, size_t cell_h_off, void *fixed_density_buf,
    size_t fixed_density_off, void *cell_x_out_buf, size_t cell_x_out_off,
    void *cell_y_out_buf, size_t cell_y_out_off, void *metrics_out_buf,
    size_t metrics_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_eda_legalize_rows_f32_encode(
    bm_gpu_eda *ctx, void *cb, const bm_eda_legalize_desc *desc,
    void *row_ptr_buf, size_t row_ptr_off, void *row_bounds_buf,
    size_t row_bounds_off, void *cell_x_init_buf, size_t cell_x_init_off,
    void *cell_w_buf, size_t cell_w_off, void *cell_weight_buf,
    size_t cell_weight_off, void *cell_x_out_buf, size_t cell_x_out_off,
    void *totals_out_buf, size_t totals_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_eda_sta_propagate_f32_encode(
    bm_gpu_eda *ctx, void *cb, const bm_eda_sta_desc *desc,
    void *level_ptr_buf, size_t level_ptr_off, void *level_pins_buf,
    size_t level_pins_off, void *in_ptr_buf, size_t in_ptr_off,
    void *in_src_buf, size_t in_src_off, void *out_ptr_buf, size_t out_ptr_off,
    void *out_dst_buf, size_t out_dst_off, void *out_eid_buf,
    size_t out_eid_off, void *arcs_buf, size_t arcs_off, void *corners_buf,
    size_t corners_off, void *pin_slew_buf, size_t pin_slew_off,
    void *pi_arr_late_buf, size_t pi_arr_late_off, void *pi_arr_early_buf,
    size_t pi_arr_early_off, void *po_req_offset_buf,
    size_t po_req_offset_off, void *po_hold_offset_buf,
    size_t po_hold_offset_off, void *arr_late_out_buf, size_t arr_late_out_off,
    void *arr_early_out_buf, size_t arr_early_out_off, void *req_late_out_buf,
    size_t req_late_out_off, void *req_early_out_buf, size_t req_early_out_off,
    void *slack_setup_out_buf, size_t slack_setup_out_off,
    void *slack_hold_out_buf, size_t slack_hold_out_off,
    void *corner_metrics_out_buf, size_t corner_metrics_out_off,
    void *summary_buf, size_t summary_off);

bm_status bm_gpu_eda_global_route_u32_encode(
    bm_gpu_eda *ctx, void *cb, const bm_eda_route_desc *desc, void *nets_buf,
    size_t nets_off, void *h_cap_buf, size_t h_cap_off, void *v_cap_buf,
    size_t v_cap_off, void *h_usage_out_buf, size_t h_usage_out_off,
    void *v_usage_out_buf, size_t v_usage_out_off, void *paths_out_buf,
    size_t paths_out_off, void *totals_out_buf, size_t totals_out_off,
    void *summary_buf, size_t summary_off);

#ifdef __cplusplus
}
#endif

#endif
