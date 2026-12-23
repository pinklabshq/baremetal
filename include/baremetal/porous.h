// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_POROUS_H
#define BAREMETAL_POROUS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal subsurface reservoir simulation, multiphase
// Darcy/Buckley-Leverett flow, coupled Biot poroelasticity, Warren-Root
// dual-porosity/dual-permeability transients, reactive advection-dispersion-
// sorption transport, and ES-MDA history-matching engine across 10-core pure
// normal-mode ARM64 NEON CPU, runtime-compiled Metal 3.1 GPU
// (MTLMathModeSafe), and unified-memory concurrent execution
// (BM_POROUS_HETERO), with zero Apple compute framework dependencies:
//
//   1. 3D Heterogeneous Permeability TPFA Darcy Elliptic Pressure &
//      Conservative Face-Flux Solver (bm_{cpu,gpu}_porous_darcy3d_f32):
//      Solves -div(K(x)/mu grad p) + w(x)(p - p_wf(x)) = q(x) on an
//      nx x ny x nz cell-centered grid using exact Galerkin cell-centered
//      geometric multigrid preconditioned Conjugate Gradient (MG-PCG) with
//      scale-free harmonic face transmissibilities and hardware indirect
//      convergence exit inside a single MTLCommandBuffer, outputting cell
//      pressures p and strictly conservative face Darcy fluxes (ux, uy, uz).
//
//   2. Two-Phase Immiscible Oil-Water IMPES & Upstream-Weighted
//      Buckley-Leverett Simulator (bm_{cpu,gpu}_porous_impes_f32):
//      Advances 2D/3D two-phase water-oil flow with Corey relative
//      permeabilities krw(Sw), kro(Sw), power-law capillary pressure pc(Sw),
//      harmonic total-mobility pressure solves, and substepped upstream-
//      weighted conservative saturation transport over T timesteps inside a
//      single MTLCommandBuffer.
//
//   3. Coupled Biot Poroelastic Consolidation Solver
//      (bm_{cpu,gpu}_porous_biot_f32):
//      Advances coupled 2D plane-strain or 3D linear isotropic Biot
//      poroelasticity via unconditionally stable fixed-stress splitting
//      iterations on a locking-free staggered MAC grid with symmetric
//      Chebyshev-smoothed MG-PCG inside a single MTLCommandBuffer, outputting
//      solid displacements u, pore pressure p, and total/effective Cauchy
//      stress tensors.
//
//   4. Batched Warren-Root Dual-Porosity / Dual-Permeability Naturally
//      Fractured Reservoir Transient Solver
//      (bm_{cpu,gpu}_porous_dual_poro_f32):
//      Simulates B independent 1D or 2D coupled fracture-matrix dual-porosity
//      (and optional dual-permeability) systems via exact Schur-complement
//      block-implicit / Crank-Nicolson stepping across T timesteps, using
//      4-batch NEON Thomas on CPU and threadgroup-SRAM Parallel Cyclic
//      Reduction on GPU.
//
//   5. 3D Advection-Dispersion-Reaction (ADR) Reactive Solute Plume Transport
//      with TVD Limiters & Equilibrium Sorption
//      (bm_{cpu,gpu}_porous_transport_f32):
//      Advances 3D solute concentration R(c) d_t c + div(v c - D grad c) =
//      -lambda_d c + s with ratio-free Van Leer / Superbee / Upwind TVD
//      advection, anisotropic Scheidegger mechanical dispersion, conservative
//      linear or Langmuir sorption inversion, and first-order decay over T
//      timesteps inside a single MTLCommandBuffer.
//
//   6. Batched Peaceman Wellbore Productivity & ES-MDA History Matching
//      (bm_{cpu,gpu}_porous_esmda_f32):
//      Evaluates anisotropic Peaceman equivalent well radius r0 and well
//      rates (or dense linear observation operator H) across B batches of Ne
//      geological log-permeability realizations (M parameters, Nd
//      observations) and executes Na inflation-scheduled ES-MDA Kalman
//      analysis updates with bit-identical Philox4x32-10 observation
//      perturbations and baremetal Cholesky solve.
//
// Status priority:
//   - Structural / NULL / alignment / bounds / overlap / invalid enum or flag
//     errors return BM_ERR_ARG.
//   - Descriptor non-finite floats return BM_ERR_NONFINITE before checking
//     descriptor range bounds (BM_ERR_RANGE).
//   - Buffer data validation strictly prioritizes BM_ERR_NONFINITE over
//     BM_ERR_RANGE across all modes and whether info is NULL or non-NULL.

#define BM_POROUS_MAX_THREADS 16u
#define BM_POROUS_MAX_BATCH 4096u
#define BM_POROUS_MAX_DIM 1024u
#define BM_POROUS_MAX_GRID_CELLS 8388608u
#define BM_POROUS_MAX_STEPS 8192u
#define BM_POROUS_MAX_ITERS 1024u
#define BM_POROUS_MAX_SUBSTEPS 64u
#define BM_POROUS_MAX_DP_CELLS 65536u
#define BM_POROUS_MAX_ESMDA_PARAMS 262144u
#define BM_POROUS_MAX_ESMDA_ENS 4096u
#define BM_POROUS_MAX_ESMDA_OBS 256u
#define BM_POROUS_MAX_ESMDA_ASSIM 64u
#define BM_POROUS_WELL_GEOM_STRIDE 7u
#define BM_POROUS_SUMMARY_FLOATS 4u

// Transport flag: when set, advance each timestep with 2-stage SSP-RK2
// instead of 1-stage explicit Euler.
#define BM_POROUS_TRANS_SSPRK2 (1u << 0)

// ES-MDA flag: when set, center, orthogonalize against ensemble anomalies
// (when n_params + n_obs + 1 < n_ens), and whiten Philox4x32-10 observation
// perturbations to exact zero mean and identity sample covariance.
#define BM_POROUS_ESMDA_EXACT_COV (1u << 0)

typedef enum bm_porous_mode {
    BM_POROUS_AUTO = 0,
    BM_POROUS_GPU = 1,
    BM_POROUS_CPU = 2,
    BM_POROUS_HETERO = 3
} bm_porous_mode;

typedef enum bm_porous_darcy_bc {
    BM_POROUS_DARCY_DIRICHLET_X = 0,
    BM_POROUS_DARCY_DIRICHLET_ALL = 1,
    BM_POROUS_DARCY_NEUMANN_WELLS = 2
} bm_porous_darcy_bc;

typedef enum bm_porous_impes_bc {
    BM_POROUS_IMPES_FLUX_X = 0,
    BM_POROUS_IMPES_WELLS = 1
} bm_porous_impes_bc;

typedef enum bm_porous_biot_bc {
    BM_POROUS_BIOT_CONSOLIDATION = 0,
    BM_POROUS_BIOT_UNDRAINED = 1
} bm_porous_biot_bc;

typedef enum bm_porous_dp_bc {
    BM_POROUS_DP_NEUMANN = 0,
    BM_POROUS_DP_DIRICHLET_RIGHT = 1,
    BM_POROUS_DP_DIRICHLET_BOTH = 2
} bm_porous_dp_bc;

typedef enum bm_porous_tvd_limiter {
    BM_POROUS_TVD_VAN_LEER = 0,
    BM_POROUS_TVD_SUPERBEE = 1,
    BM_POROUS_TVD_UPWIND = 2
} bm_porous_tvd_limiter;

typedef enum bm_porous_sorption {
    BM_POROUS_SORP_LINEAR = 0,
    BM_POROUS_SORP_LANGMUIR = 1
} bm_porous_sorption;

typedef enum bm_porous_trans_bc {
    BM_POROUS_TRANS_INLET_X = 0,
    BM_POROUS_TRANS_CLOSED = 1,
    BM_POROUS_TRANS_PERIODIC = 2
} bm_porous_trans_bc;

typedef enum bm_porous_esmda_obs {
    BM_POROUS_ESMDA_PEACEMAN = 0,
    BM_POROUS_ESMDA_LINEAR = 1
} bm_porous_esmda_obs;

// Threads (0 = every performance core; > BM_POROUS_MAX_THREADS -> BM_ERR_RANGE)
// and flags (must be 0 -> else BM_ERR_ARG). Passing NULL selects defaults.
typedef struct bm_porous_params {
    uint32_t threads;
    uint32_t flags;
} bm_porous_params;

// Synchronous diagnostics filled when info != NULL. Pass NULL in timed loops
// to avoid synchronous GPU timestamp waits.
typedef struct bm_porous_info {
    uint64_t gpu_items;
    uint64_t cpu_items;
    double gpu_ns;
    double output_rms;
    double output_peak;
    double rel_residual;
    double max_div_err;
    double eff_perm_x;
    double water_vol_init;
    double water_vol_final;
    double water_vol_net_flux;
    double min_sw;
    double max_sw;
    double surface_settlement;
    double mean_pore_pressure;
    double total_fluid_mass;
    double mean_dp_fm;
    double solute_mass_total;
    double min_conc;
    double max_conc;
    double prior_misfit;
    double posterior_misfit;
    uint32_t iters_used;
} bm_porous_info;

// 1. 3D heterogeneous permeability TPFA Darcy elliptic pressure descriptor.
typedef struct bm_porous_darcy3d_desc {
    uint32_t batch;
    uint32_t nz;
    uint32_t ny;
    uint32_t nx;
    uint32_t max_iters;
    bm_porous_darcy_bc bc;
    float tol;
    float mu;
    float dx;
    float dy;
    float dz;
    float p_left;
    float p_right;
    uint32_t flags;
} bm_porous_darcy3d_desc;

// 2. Two-phase oil-water IMPES + Buckley-Leverett reservoir descriptor.
typedef struct bm_porous_impes_desc {
    uint32_t nz;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_steps;
    uint32_t n_substeps;
    uint32_t p_iters;
    bm_porous_impes_bc bc;
    float dt;
    float dx;
    float dy;
    float dz;
    float mu_w;
    float mu_o;
    float swr;
    float sor;
    float krw_max;
    float kro_max;
    float nw;
    float no;
    float pc_entry;
    float nc;
    float u_inj;
    float p_out;
    float p_tol;
    uint32_t flags;
} bm_porous_impes_desc;

// 3. Coupled Biot poroelastic consolidation fixed-stress split descriptor.
// In 2D (nz == 1), y is the vertical consolidation axis (j = 0 fixed base,
// j = ny - 1 loaded top surface); in 3D (nz > 1), z is vertical.
typedef struct bm_porous_biot_desc {
    uint32_t nz;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_steps;
    uint32_t n_fs_iters;
    uint32_t lin_iters;
    bm_porous_biot_bc bc;
    float dt;
    float dx;
    float dy;
    float dz;
    float lame_lambda;
    float lame_mu;
    float alpha;
    float biot_m;
    float kappa;
    float sigma_top;
    float p_top;
    float tol;
    uint32_t flags;
} bm_porous_biot_desc;

// 4. Batched Warren-Root dual-porosity / dual-permeability transient
// descriptor. Field layout: [batch, ny, nx] row-major float32. Setting
// k_mat_flow == 0.0f selects pure Warren-Root dual-porosity; k_mat_flow > 0.0f
// enables matrix-to-matrix dual-permeability flow.
typedef struct bm_porous_dual_poro_desc {
    uint32_t batch;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_steps;
    bm_porous_dp_bc bc;
    float dt;
    float dx;
    float dy;
    float theta;
    float mu;
    float sigma;
    float km;
    float k_mat_flow;
    float p_bc;
    uint32_t flags;
} bm_porous_dual_poro_desc;

// 5. 3D advection-dispersion-reaction (ADR) reactive solute plume transport
// descriptor.
typedef struct bm_porous_transport_desc {
    uint32_t nz;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_steps;
    bm_porous_tvd_limiter limiter;
    bm_porous_sorption sorption;
    bm_porous_trans_bc bc;
    float dt;
    float dx;
    float dy;
    float dz;
    float vx0;
    float vy0;
    float vz0;
    float d_mol;
    float alpha_l;
    float alpha_t;
    float kd_linear;
    float q_max;
    float k_langmuir;
    float decay_lambda;
    float c_inlet;
    uint32_t flags;
} bm_porous_transport_desc;

// 6. Batched Peaceman wellbore productivity & ES-MDA history-matching
// descriptor.
// Ensemble layout: m_in / m_out [batch, n_params, n_ens] row-major float32.
// well_geom layout (PEACEMAN mode): [n_obs, 7] storing
//   (dx_w, dy_w, dz_w, aniso_ky_over_kx, r_w, skin, drawdown_dp).
typedef struct bm_porous_esmda_desc {
    uint32_t batch;
    uint32_t n_params;
    uint32_t n_ens;
    uint32_t n_obs;
    uint32_t n_assim;
    bm_porous_esmda_obs obs_mode;
    float k_ref;
    float mu;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t flags;
} bm_porous_esmda_desc;

// ---------------------------------------------------------------------------
// Descriptor Defaults and Validation Helpers
// ---------------------------------------------------------------------------

bm_porous_darcy3d_desc bm_porous_darcy3d_desc_default(uint32_t batch,
                                                      uint32_t nz, uint32_t ny,
                                                      uint32_t nx,
                                                      bm_porous_darcy_bc bc);

bm_porous_impes_desc bm_porous_impes_desc_default(uint32_t nz, uint32_t ny,
                                                  uint32_t nx,
                                                  uint32_t n_steps,
                                                  bm_porous_impes_bc bc);

bm_porous_biot_desc bm_porous_biot_desc_default(uint32_t nz, uint32_t ny,
                                                uint32_t nx, uint32_t n_steps,
                                                bm_porous_biot_bc bc);

bm_porous_dual_poro_desc bm_porous_dual_poro_desc_default(
    uint32_t batch, uint32_t ny, uint32_t nx, uint32_t n_steps,
    bm_porous_dp_bc bc);

bm_porous_transport_desc bm_porous_transport_desc_default(
    uint32_t nz, uint32_t ny, uint32_t nx, uint32_t n_steps,
    bm_porous_tvd_limiter limiter, bm_porous_sorption sorption,
    bm_porous_trans_bc bc);

bm_porous_esmda_desc bm_porous_esmda_desc_default(uint32_t batch,
                                                  uint32_t n_params,
                                                  uint32_t n_ens,
                                                  uint32_t n_obs,
                                                  uint32_t n_assim,
                                                  bm_porous_esmda_obs obs_mode);

bm_status bm_porous_params_check(const bm_porous_params *params);
bm_status bm_porous_darcy3d_desc_check(const bm_porous_darcy3d_desc *desc);
bm_status bm_porous_impes_desc_check(const bm_porous_impes_desc *desc);
bm_status bm_porous_biot_desc_check(const bm_porous_biot_desc *desc);
bm_status bm_porous_dual_poro_desc_check(const bm_porous_dual_poro_desc *desc);
bm_status bm_porous_transport_desc_check(const bm_porous_transport_desc *desc);
bm_status bm_porous_esmda_desc_check(const bm_porous_esmda_desc *desc);

// ---------------------------------------------------------------------------
// CPU Engine (10-Core Pure Normal-Mode ARM64 NEON)
// ---------------------------------------------------------------------------

// Solves 3D heterogeneous TPFA Darcy pressure and conservative face fluxes:
//   perm:     [batch, nz, ny, nx] strictly positive permeability
//   rhs:      [batch, nz, ny, nx] volumetric source density q
//   well_idx: optional [batch, nz, ny, nx] non-negative well productivity/vol
//             (must be paired with well_bhp; required for NEUMANN_WELLS)
//   well_bhp: optional [batch, nz, ny, nx] bottom-hole pressures
//   p_out:    [batch, nz, ny, nx] solved cell pressures
//   ux_out:   optional [batch, nz, ny, nx + 1] x-face Darcy fluxes
//   uy_out:   optional [batch, nz, ny + 1, nx] y-face Darcy fluxes
//   uz_out:   optional [batch, nz + 1, ny, nx] z-face Darcy fluxes
bm_status bm_cpu_porous_darcy3d_f32(
    const bm_porous_darcy3d_desc *desc, const float *perm, const float *rhs,
    const float *well_idx, const float *well_bhp, float *p_out, float *ux_out,
    float *uy_out, float *uz_out, const bm_porous_params *params,
    bm_porous_info *info);

// Advances 2D/3D two-phase immiscible water-oil IMPES flow over n_steps:
//   perm:   [nz, ny, nx] strictly positive absolute permeability
//   phi:    [nz, ny, nx] porosity in (0, 1]
//   sw_in:  [nz, ny, nx] initial water saturation in [swr, 1 - sor]
//   q_rate: optional [nz, ny, nx] volumetric rate (>0 injector, <0 producer)
//   p_out:  [nz, ny, nx] final oil-phase pressure
//   sw_out: [nz, ny, nx] final water saturation
bm_status bm_cpu_porous_impes_f32(const bm_porous_impes_desc *desc,
                                  const float *perm, const float *phi,
                                  const float *sw_in, const float *q_rate,
                                  float *p_out, float *sw_out,
                                  const bm_porous_params *params,
                                  bm_porous_info *info);

// Advances coupled linear isotropic Biot poroelasticity over n_steps:
//   p_in:           [nz, ny, nx] initial pore pressure
//   u_in:           optional [d, nz, ny, nx] initial staggered displacements
//                   (d = 2 for nz == 1, d = 3 for nz > 1; NULL = zero)
//   body_f:         optional [d, nz, ny, nx] solid body force (NULL = zero)
//   fluid_g:        optional [nz, ny, nx] fluid mass source (NULL = zero)
//   u_out:          [d, nz, ny, nx] final staggered solid displacements
//   p_out:          [nz, ny, nx] final pore pressure
//   tot_stress_out: optional [n_s, nz, ny, nx] total Cauchy stress
//                   (n_s = 3: xx,yy,xy in 2D; n_s = 6: xx,yy,zz,yz,xz,xy in 3D)
//   eff_stress_out: optional [n_s, nz, ny, nx] effective Cauchy stress
bm_status bm_cpu_porous_biot_f32(
    const bm_porous_biot_desc *desc, const float *p_in, const float *u_in,
    const float *body_f, const float *fluid_g, float *u_out, float *p_out,
    float *tot_stress_out, float *eff_stress_out,
    const bm_porous_params *params, bm_porous_info *info);

// Simulates B coupled Warren-Root dual-porosity / dual-permeability systems:
//   pf_in, pm_in:   [batch, ny, nx] initial fracture and matrix pressures
//   kf:             [batch, ny, nx] strictly positive fracture permeability
//   sf, sm:         [batch, ny, nx] strictly positive fracture & matrix
//                   storativities (phi_f * c_f, phi_m * c_m)
//   q_src:          optional [batch, ny, nx] fracture volumetric source
//   pf_out, pm_out: [batch, ny, nx] final fracture and matrix pressures
bm_status bm_cpu_porous_dual_poro_f32(
    const bm_porous_dual_poro_desc *desc, const float *pf_in,
    const float *pm_in, const float *kf, const float *sf, const float *sm,
    const float *q_src, float *pf_out, float *pm_out,
    const bm_porous_params *params, bm_porous_info *info);

// Advances 3D TVD reactive advection-dispersion-sorption solute transport:
//   c_in:              [nz, ny, nx] non-negative initial solute concentration
//   vx_in, vy_in, vz_in: optional [nz, ny, nx] velocity components (all NULL
//                      to use uniform descriptor vx0, vy0, vz0, or all non-NULL)
//   src_in:            optional [nz, ny, nx] non-negative solute source
//   c_out:             [nz, ny, nx] final solute concentration
bm_status bm_cpu_porous_transport_f32(
    const bm_porous_transport_desc *desc, const float *c_in, const float *vx_in,
    const float *vy_in, const float *vz_in, const float *src_in, float *c_out,
    const bm_porous_params *params, bm_porous_info *info);

// Evaluates batched Peaceman well productivity (or linear operator H) and
// executes Na inflation-scheduled ES-MDA Kalman updates:
//   m_in:       [batch, n_params, n_ens] prior log-permeability ensemble
//   d_obs:      [batch, n_obs] observed well production data
//   obs_std:    [batch, n_obs] strictly positive observation noise std devs
//   alpha:      optional [n_assim] positive inflation factors (NULL -> Na)
//   well_cell:  [n_obs] parameter indices in [0, n_params) (PEACEMAN mode)
//   well_geom:  [n_obs * 7] well geometry parameters (PEACEMAN mode)
//   obs_mat:    [n_obs, n_params] observation matrix H (LINEAR mode)
//   m_out:      [batch, n_params, n_ens] posterior ensemble
//   d_out:      optional [batch, n_obs, n_ens] posterior simulated data
//   r0_out:     optional [n_obs] Peaceman equivalent well radii
//   misfit_out: optional [batch, n_assim + 1] normalized mean misfit history
bm_status bm_cpu_porous_esmda_f32(
    const bm_porous_esmda_desc *desc, const float *m_in, const float *d_obs,
    const float *obs_std, const float *alpha, const uint32_t *well_cell,
    const float *well_geom, const float *obs_mat, float *m_out, float *d_out,
    float *r0_out, float *misfit_out, const bm_porous_params *params,
    bm_porous_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and Whole-Machine HETERO Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
// id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------
//
// Buffer semantics:
//   - BM_POROUS_CPU and BM_POROUS_HETERO require MTLStorageModeShared buffers
//     and reject MTLStorageModePrivate buffers with BM_ERR_ARG.
//   - BM_POROUS_GPU, BM_POROUS_AUTO, and all composable _encode APIs accept
//     both MTLStorageModeShared and MTLStorageModePrivate buffers.
//   - All _encode byte offsets must be multiples of 4 and satisfy 32-bit range
//     bounds; all scratch is validated and reserved before opening any compute
//     encoder so a failed call leaves the caller's command buffer untouched.
//   - Optional 16-byte summary_buf on _encode receives 4 float32 values:
//     {rms, peak, primary_metric, status_code} where status_code is 0.0f
//     (BM_OK), 1.0f (BM_ERR_NONFINITE), or 2.0f (BM_ERR_RANGE).

typedef struct bm_gpu_porous bm_gpu_porous;

bm_status bm_gpu_porous_create(void *device, void *queue, bm_porous_mode mode,
                               bm_gpu_porous **out, char *message,
                               size_t message_size);
void bm_gpu_porous_free(bm_gpu_porous *ctx);

// Fixes the GPU fraction of BM_POROUS_HETERO calls at gpu_frac in (0, 1), or
// restores adaptive warm-clock calibration when gpu_frac == 0.0f.
bm_status bm_gpu_porous_set_split(bm_gpu_porous *ctx, float gpu_frac);

// Synchronous GPU / AUTO / CPU / HETERO entry points (buffers at offset 0).
bm_status bm_gpu_porous_darcy3d_f32(
    bm_gpu_porous *ctx, const bm_porous_darcy3d_desc *desc, void *perm_buf,
    void *rhs_buf, void *well_idx_buf, void *well_bhp_buf, void *p_out_buf,
    void *ux_out_buf, void *uy_out_buf, void *uz_out_buf,
    const bm_porous_params *params, bm_porous_info *info);

bm_status bm_gpu_porous_impes_f32(bm_gpu_porous *ctx,
                                  const bm_porous_impes_desc *desc,
                                  void *perm_buf, void *phi_buf,
                                  void *sw_in_buf, void *q_rate_buf,
                                  void *p_out_buf, void *sw_out_buf,
                                  const bm_porous_params *params,
                                  bm_porous_info *info);

bm_status bm_gpu_porous_biot_f32(
    bm_gpu_porous *ctx, const bm_porous_biot_desc *desc, void *p_in_buf,
    void *u_in_buf, void *body_f_buf, void *fluid_g_buf, void *u_out_buf,
    void *p_out_buf, void *tot_stress_out_buf, void *eff_stress_out_buf,
    const bm_porous_params *params, bm_porous_info *info);

bm_status bm_gpu_porous_dual_poro_f32(
    bm_gpu_porous *ctx, const bm_porous_dual_poro_desc *desc, void *pf_in_buf,
    void *pm_in_buf, void *kf_buf, void *sf_buf, void *sm_buf, void *q_src_buf,
    void *pf_out_buf, void *pm_out_buf, const bm_porous_params *params,
    bm_porous_info *info);

bm_status bm_gpu_porous_transport_f32(
    bm_gpu_porous *ctx, const bm_porous_transport_desc *desc, void *c_in_buf,
    void *vx_in_buf, void *vy_in_buf, void *vz_in_buf, void *src_in_buf,
    void *c_out_buf, const bm_porous_params *params, bm_porous_info *info);

bm_status bm_gpu_porous_esmda_f32(
    bm_gpu_porous *ctx, const bm_porous_esmda_desc *desc, void *m_in_buf,
    void *d_obs_buf, void *obs_std_buf, void *alpha_buf, void *well_cell_buf,
    void *well_geom_buf, void *obs_mat_buf, void *m_out_buf, void *d_out_buf,
    void *r0_out_buf, void *misfit_out_buf, const bm_porous_params *params,
    bm_porous_info *info);

// Single-command-buffer composable encoders (zero host waits, zero completion
// handlers, per-slot MTLSharedEvent scratch recycling, pre-encoder atomicity).
bm_status bm_gpu_porous_darcy3d_f32_encode(
    bm_gpu_porous *ctx, void *cb, const bm_porous_darcy3d_desc *desc,
    void *perm_buf, size_t perm_off, void *rhs_buf, size_t rhs_off,
    void *well_idx_buf, size_t well_idx_off, void *well_bhp_buf,
    size_t well_bhp_off, void *p_out_buf, size_t p_out_off, void *ux_out_buf,
    size_t ux_out_off, void *uy_out_buf, size_t uy_out_off, void *uz_out_buf,
    size_t uz_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_porous_impes_f32_encode(
    bm_gpu_porous *ctx, void *cb, const bm_porous_impes_desc *desc,
    void *perm_buf, size_t perm_off, void *phi_buf, size_t phi_off,
    void *sw_in_buf, size_t sw_in_off, void *q_rate_buf, size_t q_rate_off,
    void *p_out_buf, size_t p_out_off, void *sw_out_buf, size_t sw_out_off,
    void *summary_buf, size_t summary_off);

bm_status bm_gpu_porous_biot_f32_encode(
    bm_gpu_porous *ctx, void *cb, const bm_porous_biot_desc *desc,
    void *p_in_buf, size_t p_in_off, void *u_in_buf, size_t u_in_off,
    void *body_f_buf, size_t body_f_off, void *fluid_g_buf, size_t fluid_g_off,
    void *u_out_buf, size_t u_out_off, void *p_out_buf, size_t p_out_off,
    void *tot_stress_out_buf, size_t tot_stress_out_off,
    void *eff_stress_out_buf, size_t eff_stress_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_porous_dual_poro_f32_encode(
    bm_gpu_porous *ctx, void *cb, const bm_porous_dual_poro_desc *desc,
    void *pf_in_buf, size_t pf_in_off, void *pm_in_buf, size_t pm_in_off,
    void *kf_buf, size_t kf_off, void *sf_buf, size_t sf_off, void *sm_buf,
    size_t sm_off, void *q_src_buf, size_t q_src_off, void *pf_out_buf,
    size_t pf_out_off, void *pm_out_buf, size_t pm_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_porous_transport_f32_encode(
    bm_gpu_porous *ctx, void *cb, const bm_porous_transport_desc *desc,
    void *c_in_buf, size_t c_in_off, void *vx_in_buf, size_t vx_in_off,
    void *vy_in_buf, size_t vy_in_off, void *vz_in_buf, size_t vz_in_off,
    void *src_in_buf, size_t src_in_off, void *c_out_buf, size_t c_out_off,
    void *summary_buf, size_t summary_off);

bm_status bm_gpu_porous_esmda_f32_encode(
    bm_gpu_porous *ctx, void *cb, const bm_porous_esmda_desc *desc,
    void *m_in_buf, size_t m_in_off, void *d_obs_buf, size_t d_obs_off,
    void *obs_std_buf, size_t obs_std_off, void *alpha_buf, size_t alpha_off,
    void *well_cell_buf, size_t well_cell_off, void *well_geom_buf,
    size_t well_geom_off, void *obs_mat_buf, size_t obs_mat_off,
    void *m_out_buf, size_t m_out_off, void *d_out_buf, size_t d_out_off,
    void *r0_out_buf, size_t r0_out_off, void *misfit_out_buf,
    size_t misfit_out_off, void *summary_buf, size_t summary_off);

#ifdef __cplusplus
}
#endif

#endif
