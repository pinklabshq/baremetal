// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GEODYN_H
#define BAREMETAL_GEODYN_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Geodynamics, Tectonics & Planetary
// Mantle Physics Engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_geodyn.c), 20-core runtime-compiled Metal GPU kernels
// (src/gpu_geodyn.m, MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution (BM_GEODYN_HETERO), with zero Apple compute
// framework dependencies:
//
//   1. 2D/3D Variable-Viscosity Mantle Stokes Convection Solver
//      (bm_{cpu,gpu}_geodyn_stokes_f32):
//      Solves incompressible variable-viscosity creeping mantle flow
//      -div[eta(x)*(grad u + grad u^T)] + grad p = f + buoy*T*e_y, div u = 0
//      on staggered MAC grids inside a single Metal command buffer via
//      geometric multigrid V-cycles with local-Schur-scaled Uzawa smoothing
//      and optional thermal advection-diffusion buoyancy coupling.
//
//   2. Exact Okada (1985/1992) Rectangular Fault Elastic Dislocation &
//      Coulomb Stress Change Engine (bm_{cpu,gpu}_geodyn_okada_f32):
//      Evaluates batched 3D elastic half-space surface and subsurface (z <= 0)
//      displacements (ux, uy, uz), full analytical displacement gradients
//      grad u, Hookean stress tensor sigma, and static Coulomb failure stress
//      change dCFS = dtau + mu' * dsigma_n across N_f rectangular strike-slip,
//      dip-slip, and tensile dislocation patches and N_o observation stations
//      with exact singularity-safe vertical-dip and free-surface limits.
//
//   3. 2D Thin-Plate Lithospheric Flexure & Elastic-Plastic Isostatic
//      Compensation Solver (bm_{cpu,gpu}_geodyn_flexure_f32):
//      Solves heterogeneous-rigidity biharmonic lithospheric flexure
//      lap(D(x,y) * lap(w)) + (rho_m - rho_i)*g*w = q(x,y) inside a single
//      Metal command buffer via exact 2D spectral FFT (constant rigidity) or
//      fused 13-point biharmonic preconditioned CG (variable rigidity), plus
//      bending moments (Mxx, Myy, Mxy) and von Mises surface fiber stress.
//
//   4. 2D Subduction-Zone Thermal-Mechanical Slab Advection-Diffusion &
//      Corner-Flow Engine (bm_{cpu,gpu}_geodyn_subduction_f32):
//      Computes analytical Batchelor mantle-wedge corner flow coupled with
//      slab shear heating, radiogenic heat production, and unconditionally
//      stable implicit upwind-ADI advection-diffusion inside a single Metal
//      command buffer, outputting T(x,z), velocity, surface heat flux, and
//      slab-surface geotherm.
//
//   5. Batched Maxwell/Burgers Viscoelastic Post-Seismic Relaxation &
//      Rate-and-State Fault Friction Engine
//      (bm_{cpu,gpu}_geodyn_viscoelastic_f32):
//      Integrates exponentially exact hereditary Maxwell and 4-element Burgers
//      Prony relaxation / creep models coupled with Dieterich aging-law and
//      Ruina slip-law rate-and-state fault friction via stiff L-stable SDIRK
//      stepping across thousands of independent fault patches.
//
//   6. Spectral Glacial Isostatic Adjustment (GIA) & Viscoelastic Sea-Level
//      Equation Solver (bm_{cpu,gpu}_geodyn_gia_f32):
//      Computes multi-mode Maxwell viscoelastic Earth surface uplift,
//      horizontal displacement, self-gravitating geoid perturbation, and
//      gravitationally self-consistent mass-conserving relative sea-level
//      response inside a single Metal command buffer via 2D baremetal FFT.
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.
//
// Optional _encode summary buffer (BM_GEODYN_SUMMARY_WORDS = 12 words = 48 B):
//   words[0..2]  (float):    {total_value, aux_value, output_peak}
//   words[3]     (float):    status code: 0.0f = BM_OK,
//                            1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4..7]  (uint32_t): {items_processed, aux_count, iters_used, 0}
//   words[8..9]  (float):    scaled sum-of-squares pair {ssq_sc, ssq_ss}
//   words[10]    (float):    output_rms
//   words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)

#define BM_GEODYN_MAX_THREADS 16u
#define BM_GEODYN_SUMMARY_WORDS 12u

// Pillar 1 (Mantle Stokes Convection) limits & flags
#define BM_GEODYN_STOKES_MIN_DIM 4u
#define BM_GEODYN_STOKES_MAX_DIM 2048u
#define BM_GEODYN_STOKES_MAX_NZ 64u
#define BM_GEODYN_STOKES_MAX_CELLS 4194304u
#define BM_GEODYN_STOKES_MAX_ITERS 512u
#define BM_GEODYN_STOKES_SUM_STRIDE 8u
#define BM_GEODYN_STOKES_FLAG_NOSLIP 1u
#define BM_GEODYN_STOKES_FLAG_THERMAL_STEP 2u
#define BM_GEODYN_STOKES_FLAG_FIXED_ITERS 4u

// Pillar 2 (Okada Fault Dislocation + dCFS) limits
#define BM_GEODYN_OKADA_MAX_OBS 1048576u
#define BM_GEODYN_OKADA_MAX_FAULTS 4096u
#define BM_GEODYN_OKADA_FAULT_STRIDE 12u

// Pillar 3 (2D Lithospheric Flexure) limits & flags
#define BM_GEODYN_FLEX_MIN_DIM 8u
#define BM_GEODYN_FLEX_MAX_DIM 2048u
#define BM_GEODYN_FLEX_MAX_CELLS 4194304u
#define BM_GEODYN_FLEX_MAX_ITERS 2048u
#define BM_GEODYN_FLEX_SUM_STRIDE 8u
#define BM_GEODYN_FLEX_FLAG_SPECTRAL 1u
#define BM_GEODYN_FLEX_FLAG_FIXED_ITERS 2u
#define BM_GEODYN_FLEX_FLAG_CLAMPED_BC 4u

// Pillar 4 (2D Subduction Thermal-Mechanical) limits & flags
#define BM_GEODYN_SUB_MIN_DIM 8u
#define BM_GEODYN_SUB_MAX_DIM 2048u
#define BM_GEODYN_SUB_MAX_CELLS 2097152u
#define BM_GEODYN_SUB_MAX_STEPS 4096u
#define BM_GEODYN_SUB_SUM_STRIDE 8u
#define BM_GEODYN_SUB_FLAG_CUSTOM_VEL 1u
#define BM_GEODYN_SUB_FLAG_ZERO_VEL 2u

// Pillar 5 (Maxwell/Burgers Viscoelastic + Rate-and-State) limits & flags
#define BM_GEODYN_VISCO_MAX_BATCH 262144u
#define BM_GEODYN_VISCO_MAX_STEPS 65536u
#define BM_GEODYN_VISCO_CFG_STRIDE 16u
#define BM_GEODYN_VISCO_STATE_STRIDE 8u
#define BM_GEODYN_VISCO_FLAG_SLIP_LAW 1u
#define BM_GEODYN_VISCO_FLAG_CREEP 2u
#define BM_GEODYN_VISCO_FLAG_ELASTIC 4u

// Pillar 6 (Spectral GIA + Sea-Level Equation) limits & flags
#define BM_GEODYN_GIA_MIN_DIM 8u
#define BM_GEODYN_GIA_MAX_DIM 2048u
#define BM_GEODYN_GIA_MAX_CELLS 4194304u
#define BM_GEODYN_GIA_MAX_STEPS 4096u
#define BM_GEODYN_GIA_SUM_STRIDE 8u
#define BM_GEODYN_GIA_FLAG_TIME_VARYING_ICE 1u
#define BM_GEODYN_GIA_FLAG_UNIFORM_TAU 2u

// Execution placement for bm_gpu_geodyn.
typedef enum bm_geodyn_mode {
    BM_GEODYN_AUTO = 0,
    BM_GEODYN_GPU = 1,
    BM_GEODYN_CPU = 2,
    BM_GEODYN_HETERO = 3
} bm_geodyn_mode;

// Wall thermal boundary condition for Pillar 4 (Subduction).
// Face order in bc_type[4]: 0=left(x=0), 1=right(x=Lx), 2=top(z=0), 3=bot(z=Lz).
typedef enum bm_geodyn_sub_bc {
    BM_GEODYN_SUB_BC_DIRICHLET = 0,
    BM_GEODYN_SUB_BC_ADIABATIC = 1
} bm_geodyn_sub_bc;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_geodyn_buf {
    void *buf;
    size_t off;
} bm_geodyn_buf;

// 1. Variable-Viscosity Mantle Stokes Convection parameters.
//    Cell-centered arrays: eta_in, fx_in, fy_in, fz_in, temp_in, p_out,
//    temp_out use z-major [nz][ny][nx] layout.
//    Staggered MAC face arrays:
//      ux_out: [nz][ny][nx + 1]
//      uy_out: [nz][ny + 1][nx]
//      uz_out: [nz + 1][ny][nx] (required when nz > 1, optional NULL when nz == 1)
//    stokes_summary_out[8] = [mom_res_rel, max_div, u_rms, u_peak, p_rms,
//                             ke_mean, iters_used, 0].
typedef struct bm_geodyn_stokes_params {
    uint32_t nx;          // [4, 2048]
    uint32_t ny;          // [4, 2048]
    uint32_t nz;          // [1, 64] (0 -> 1), nx*ny*nz <= 4194304
    uint32_t n_iters;     // V-cycle outer iterations [1, 512] (0 -> 24)
    uint32_t pre_smooth;  // pre-smoothing sweeps [1, 8] (0 -> 2)
    uint32_t post_smooth; // post-smoothing sweeps [1, 8] (0 -> 2)
    float lx;             // > 0 (0 -> 1.0f)
    float ly;             // > 0 (0 -> 1.0f)
    float lz;             // > 0 (0 -> 1.0f)
    float omega_u;        // in (0, 1.5] (0 -> 0.65f)
    float omega_p;        // in (0, 1.5] (0 -> 0.80f)
    float tol;            // >= 0 (0 -> 1e-6f)
    float buoy_coeff;     // rho0 * alpha_T * g (finite, 0 = disabled)
    float t_ref;          // reference temperature for buoyancy (finite)
    float kappa_t;        // >= 0 thermal diffusivity for optional thermal step
    float dt;             // >= 0 timestep for optional thermal step
    uint32_t threads;     // 0 = auto, <= BM_GEODYN_MAX_THREADS
    uint32_t flags;       // bitmask of BM_GEODYN_STOKES_FLAG_*
} bm_geodyn_stokes_params;

// 2. Exact Okada (1985/1992) Rectangular Fault Elastic Dislocation parameters.
//    obs_xyz_in[o*3 + 0..2] = [x, y, z] with z <= 0 (z = 0 free surface).
//    faults_in[f*12 + 0..11] = [xf, yf, depth_c, length, width, strike_rad,
//                               dip_rad, slip_strike, slip_dip, slip_tensile,
//                               reserved0, reserved1].
//      strike_rad is CW from +y (North): e1 = (sin(phi), cos(phi), 0),
//      e2 = (-cos(phi), sin(phi), 0). depth_c > 0 is patch center depth with
//      top edge depth_c - 0.5*width*sin(dip) >= 0. dip_rad in (0, pi/2].
//    disp_out[o*3 + 0..2]   = [ux, uy, uz].
//    grad_out[o*9 + 0..8]   = [dux/dx, dux/dy, dux/dz, duy/dx, duy/dy, duy/dz,
//                              duz/dx, duz/dy, duz/dz].
//    stress_out[o*6 + 0..5] = [sxx, syy, szz, sxy, sxz, syz].
//    cfs_out[o]             = dtau + friction_mu * dsigma_n.
typedef struct bm_geodyn_okada_params {
    uint32_t n_obs;        // [1, BM_GEODYN_OKADA_MAX_OBS]
    uint32_t n_faults;     // [1, BM_GEODYN_OKADA_MAX_FAULTS]
    float lame_lambda;     // >= 0 (0 -> 3.0e10f Pa)
    float shear_mu;        // > 0  (0 -> 3.0e10f Pa)
    float recv_strike_rad; // receiver fault strike CW from +y (finite)
    float recv_dip_rad;    // receiver fault dip in (0, pi/2] (0 -> pi/2)
    float recv_rake_rad;   // receiver fault rake in fault plane (finite)
    float friction_mu;     // >= 0 effective friction mu'
    float softening;       // >= 0 distance guard (0 -> 1e-6f)
    uint32_t threads;      // 0 = auto, <= BM_GEODYN_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_geodyn_okada_params;

// 3. 2D Thin-Plate Lithospheric Flexure parameters.
//    Spatial arrays use row-major [ny][nx] layout.
//    moment_out[idx*3 + 0..2] = [Mxx, Myy, Mxy].
//    flex_summary_out[8] = [w_max, w_min, load_int, buoy_int, rel_buoy_err,
//                           stress_max, rel_resid, iters_used].
typedef struct bm_geodyn_flexure_params {
    uint32_t nx;         // [8, 2048] (power of 2 for FLAG_SPECTRAL)
    uint32_t ny;         // [8, 2048] (power of 2 for FLAG_SPECTRAL)
    uint32_t n_iters;    // PCG max iters [1, 2048] (0 -> 128)
    float dx;            // > 0 (m)
    float dy;            // > 0 (m)
    float delta_rho;     // > 0 (kg/m^3, 0 -> 2300.0f)
    float gravity;       // > 0 (m/s^2, 0 -> 9.81f)
    float d_const;       // >= 0 (N*m, fallback when d_in == NULL or SPECTRAL)
    float poisson;       // in [0, 0.5) (0 -> 0.25f)
    float young_e;       // > 0 (Pa, 0 -> 7.0e10f)
    float yield_stress;  // >= 0 (Pa, 0 = pure elastic)
    float tol;           // >= 0 (0 -> 1e-6f)
    uint32_t threads;    // 0 = auto, <= BM_GEODYN_MAX_THREADS
    uint32_t flags;      // bitmask of BM_GEODYN_FLEX_FLAG_*
} bm_geodyn_flexure_params;

// 4. 2D Subduction-Zone Thermal-Mechanical Slab Advection-Diffusion parameters.
//    Spatial arrays use row-major [ny][nx] layout with j=0 surface (z=0) and
//    j=ny-1 mantle base (z=(ny-1)*dz).
//    sub_summary_out[8] = [t_mean, t_max, t_min, q_surf_mean, q_surf_max,
//                          energy_init, energy_final, energy_source].
typedef struct bm_geodyn_subduction_params {
    uint32_t nx;          // [8, 2048]
    uint32_t ny;          // [8, 2048], nx*ny <= 2097152
    uint32_t n_steps;     // [1, 4096]
    float dx;             // > 0 (m)
    float dz;             // > 0 (m)
    float dt;             // > 0 (s)
    float rho;            // > 0 (kg/m^3, 0 -> 3300.0f)
    float cp;             // > 0 (J/(kg*K), 0 -> 1250.0f)
    float k_cond;         // > 0 (W/(m*K), 0 -> 3.0f)
    float dip_rad;        // in (0, pi/2) (0 -> pi/4)
    float v_slab;         // >= 0 (m/s)
    float h_override;     // >= 0 (m, rigid overriding plate thickness)
    float shear_tau;      // >= 0 (Pa, slab-interface shear stress)
    float shear_width;    // > 0 (m, 0 -> 2.0f * dz)
    float h_rad_uniform;  // >= 0 (W/m^3, uniform radiogenic heating)
    float t_surf;         // finite (K, 0 -> 273.15f)
    float t_mantle;       // finite (K, 0 -> 1623.15f)
    uint32_t bc_type[4];  // bm_geodyn_sub_bc for [left, right, top, bottom]
    uint32_t threads;     // 0 = auto, <= BM_GEODYN_MAX_THREADS
    uint32_t flags;       // bitmask of BM_GEODYN_SUB_FLAG_*
} bm_geodyn_subduction_params;

// 5. Batched Maxwell/Burgers Viscoelastic Relaxation & Rate-and-State Friction.
//    patch_cfg_in[b*16 + 0..15] = [G_M, eta_M, G_K, eta_K, sigma_0, eps_dot_bg,
//                                  sigma_n, mu_0, a, b, D_c, V_0, V_init,
//                                  theta_init, k_spring, V_plate].
//    state_out[b*8 + 0..7] = [sigma_final, eps_final, mu_final, vel_final,
//                             theta_final, slip_final, tau_peak, vel_peak].
typedef struct bm_geodyn_viscoelastic_params {
    uint32_t batch;      // B in [1, BM_GEODYN_VISCO_MAX_BATCH]
    uint32_t n_steps;    // Nt in [1, BM_GEODYN_VISCO_MAX_STEPS]
    float dt;            // > 0 (s)
    float rad_damping;   // >= 0 (Pa*s/m, 0 -> 5.0e6f)
    uint32_t max_newton; // SDIRK Newton iters per stage [1, 24] (0 -> 6)
    uint32_t threads;    // 0 = auto, <= BM_GEODYN_MAX_THREADS
    uint32_t flags;      // bitmask of BM_GEODYN_VISCO_FLAG_*
} bm_geodyn_viscoelastic_params;

// 6. Spectral Glacial Isostatic Adjustment (GIA) & Viscoelastic Sea-Level Eq.
//    Spatial arrays use row-major [ny][nx] layout with power-of-2 nx, ny.
//    gia_summary_out[8] = [uplift_min, uplift_max, geoid_rms, rsl_eustatic,
//                          ice_mass_chg, water_mass_chg, mass_rel_err,
//                          ocean_area_frac].
typedef struct bm_geodyn_gia_params {
    uint32_t nx;          // power of 2 in [8, 2048]
    uint32_t ny;          // power of 2 in [8, 2048], nx*ny <= 4194304
    uint32_t n_steps;     // [1, 4096]
    uint32_t n_sle_iters; // Picard SLE iterations per step [1, 8] (0 -> 1)
    float lx;             // > 0 (m)
    float ly;             // > 0 (m)
    float dt;             // > 0 (s)
    float rho_ice;        // > 0 (kg/m^3, 0 -> 917.0f)
    float rho_water;      // > 0 (kg/m^3, 0 -> 1025.0f)
    float rho_mantle;     // > 0 (kg/m^3, 0 -> 3300.0f)
    float gravity;        // > 0 (m/s^2, 0 -> 9.81f)
    float grav_G;         // > 0 (m^3/(kg*s^2), 0 -> 6.67430e-11f)
    float rigidity_d;     // >= 0 (N*m, 0 = fluid / Airy Earth)
    float eta_1;          // > 0 (Pa*s, 0 -> 1.0e21f)
    float eta_2;          // >= 0 (Pa*s, 0 = single-mode Maxwell)
    float mode_w1;        // in (0, 1] (0 -> 1.0f; mode 2 weight = 1 - mode_w1)
    float tau_const;      // > 0 when FLAG_UNIFORM_TAU is set (s)
    float h_elastic;      // >= 0 instantaneous elastic fraction
    float l_horiz_ratio;  // >= 0 horizontal-to-vertical Love ratio (0 -> 0.3f)
    uint32_t threads;     // 0 = auto, <= BM_GEODYN_MAX_THREADS
    uint32_t flags;       // bitmask of BM_GEODYN_GIA_FLAG_*
} bm_geodyn_gia_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep zero-overhead MTLSharedEvent spin waits.
typedef struct bm_geodyn_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_geodyn_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_geodyn_stokes_params bm_geodyn_stokes_params_default(uint32_t nx,
                                                        uint32_t ny,
                                                        uint32_t nz,
                                                        uint32_t n_iters);
bm_geodyn_okada_params bm_geodyn_okada_params_default(uint32_t n_obs,
                                                      uint32_t n_faults);
bm_geodyn_flexure_params bm_geodyn_flexure_params_default(uint32_t nx,
                                                          uint32_t ny,
                                                          uint32_t n_iters,
                                                          float dx, float dy);
bm_geodyn_subduction_params bm_geodyn_subduction_params_default(
    uint32_t nx, uint32_t ny, uint32_t n_steps, float dx, float dz, float dt);
bm_geodyn_viscoelastic_params bm_geodyn_viscoelastic_params_default(
    uint32_t batch, uint32_t n_steps, float dt);
bm_geodyn_gia_params bm_geodyn_gia_params_default(uint32_t nx, uint32_t ny,
                                                  uint32_t n_steps, float lx,
                                                  float ly, float dt);

bm_status bm_geodyn_stokes_params_check(const bm_geodyn_stokes_params *p);
bm_status bm_geodyn_okada_params_check(const bm_geodyn_okada_params *p);
bm_status bm_geodyn_flexure_params_check(const bm_geodyn_flexure_params *p);
bm_status
bm_geodyn_subduction_params_check(const bm_geodyn_subduction_params *p);
bm_status
bm_geodyn_viscoelastic_params_check(const bm_geodyn_viscoelastic_params *p);
bm_status bm_geodyn_gia_params_check(const bm_geodyn_gia_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_geodyn_stokes_f32(const float *eta_in, const float *fx_in,
                                   const float *fy_in, const float *fz_in,
                                   const float *temp_in, float *ux_out,
                                   float *uy_out, float *uz_out, float *p_out,
                                   float *temp_out, float *stokes_summary_out,
                                   const bm_geodyn_stokes_params *params,
                                   bm_geodyn_info *info);

bm_status bm_cpu_geodyn_okada_f32(const float *obs_xyz_in,
                                  const float *faults_in, float *disp_out,
                                  float *grad_out, float *stress_out,
                                  float *cfs_out,
                                  const bm_geodyn_okada_params *params,
                                  bm_geodyn_info *info);

bm_status bm_cpu_geodyn_flexure_f32(const float *load_in, const float *d_in,
                                    float *w_out, float *moment_out,
                                    float *stress_out, float *flex_summary_out,
                                    const bm_geodyn_flexure_params *params,
                                    bm_geodyn_info *info);

bm_status bm_cpu_geodyn_subduction_f32(const float *temp_in,
                                       const float *h_rad_in,
                                       const float *vx_in, const float *vz_in,
                                       float *temp_out, float *vx_out,
                                       float *vz_out, float *heat_flux_out,
                                       float *slab_geotherm_out,
                                       float *sub_summary_out,
                                       const bm_geodyn_subduction_params *params,
                                       bm_geodyn_info *info);

bm_status bm_cpu_geodyn_viscoelastic_f32(
    const float *patch_cfg_in, const float *strain_rate_in, float *stress_out,
    float *mu_out, float *vel_out, float *state_out,
    const bm_geodyn_viscoelastic_params *params, bm_geodyn_info *info);

bm_status bm_cpu_geodyn_gia_f32(const float *ice_load_in,
                                const float *ice_scale_in,
                                const float *ocean_mask_in, float *uplift_out,
                                float *geoid_out, float *rsl_out,
                                float *horiz_u_out, float *horiz_v_out,
                                float *gia_summary_out,
                                const bm_geodyn_gia_params *params,
                                bm_geodyn_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Geodynamics Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_geodyn bm_gpu_geodyn;

bm_status bm_gpu_geodyn_create(void *device, void *queue, bm_geodyn_mode mode,
                               bm_gpu_geodyn **out, char *message,
                               size_t message_size);
void bm_gpu_geodyn_free(bm_gpu_geodyn *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_GEODYN_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_geodyn_set_split(bm_gpu_geodyn *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// full M x M and M x N overlaps, PSO threadgroup/simdgroup invariants, and
// pre-allocate ALL scratch (UINT32_MAX per-buffer, 4 GiB total) BEFORE opening
// [cb computeCommandEncoder]. Recycle scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.

bm_status bm_gpu_geodyn_stokes_f32_encode(
    bm_gpu_geodyn *ctx, void *cb, bm_geodyn_buf eta_in, bm_geodyn_buf fx_in,
    bm_geodyn_buf fy_in, bm_geodyn_buf fz_in, bm_geodyn_buf temp_in,
    bm_geodyn_buf ux_out, bm_geodyn_buf uy_out, bm_geodyn_buf uz_out,
    bm_geodyn_buf p_out, bm_geodyn_buf temp_out,
    bm_geodyn_buf stokes_summary_out, bm_geodyn_buf summary,
    const bm_geodyn_stokes_params *params);

bm_status bm_gpu_geodyn_okada_f32_encode(
    bm_gpu_geodyn *ctx, void *cb, bm_geodyn_buf obs_xyz_in,
    bm_geodyn_buf faults_in, bm_geodyn_buf disp_out, bm_geodyn_buf grad_out,
    bm_geodyn_buf stress_out, bm_geodyn_buf cfs_out, bm_geodyn_buf summary,
    const bm_geodyn_okada_params *params);

bm_status bm_gpu_geodyn_flexure_f32_encode(
    bm_gpu_geodyn *ctx, void *cb, bm_geodyn_buf load_in, bm_geodyn_buf d_in,
    bm_geodyn_buf w_out, bm_geodyn_buf moment_out, bm_geodyn_buf stress_out,
    bm_geodyn_buf flex_summary_out, bm_geodyn_buf summary,
    const bm_geodyn_flexure_params *params);

bm_status bm_gpu_geodyn_subduction_f32_encode(
    bm_gpu_geodyn *ctx, void *cb, bm_geodyn_buf temp_in, bm_geodyn_buf h_rad_in,
    bm_geodyn_buf vx_in, bm_geodyn_buf vz_in, bm_geodyn_buf temp_out,
    bm_geodyn_buf vx_out, bm_geodyn_buf vz_out, bm_geodyn_buf heat_flux_out,
    bm_geodyn_buf slab_geotherm_out, bm_geodyn_buf sub_summary_out,
    bm_geodyn_buf summary, const bm_geodyn_subduction_params *params);

bm_status bm_gpu_geodyn_viscoelastic_f32_encode(
    bm_gpu_geodyn *ctx, void *cb, bm_geodyn_buf patch_cfg_in,
    bm_geodyn_buf strain_rate_in, bm_geodyn_buf stress_out,
    bm_geodyn_buf mu_out, bm_geodyn_buf vel_out, bm_geodyn_buf state_out,
    bm_geodyn_buf summary, const bm_geodyn_viscoelastic_params *params);

bm_status bm_gpu_geodyn_gia_f32_encode(
    bm_gpu_geodyn *ctx, void *cb, bm_geodyn_buf ice_load_in,
    bm_geodyn_buf ice_scale_in, bm_geodyn_buf ocean_mask_in,
    bm_geodyn_buf uplift_out, bm_geodyn_buf geoid_out, bm_geodyn_buf rsl_out,
    bm_geodyn_buf horiz_u_out, bm_geodyn_buf horiz_v_out,
    bm_geodyn_buf gia_summary_out, bm_geodyn_buf summary,
    const bm_geodyn_gia_params *params);

// Synchronous operations honoring ctx's configured bm_geodyn_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_GEODYN_CPU and BM_GEODYN_HETERO with BM_ERR_ARG;
// accept MTLStorageModePrivate cleanly under BM_GEODYN_GPU and BM_GEODYN_AUTO
// (routing to GPU whenever any buffer is private). Safe for concurrent callers
// sharing ctx.

bm_status bm_gpu_geodyn_stokes_f32(bm_gpu_geodyn *ctx, bm_geodyn_buf eta_in,
                                   bm_geodyn_buf fx_in, bm_geodyn_buf fy_in,
                                   bm_geodyn_buf fz_in, bm_geodyn_buf temp_in,
                                   bm_geodyn_buf ux_out, bm_geodyn_buf uy_out,
                                   bm_geodyn_buf uz_out, bm_geodyn_buf p_out,
                                   bm_geodyn_buf temp_out,
                                   bm_geodyn_buf stokes_summary_out,
                                   const bm_geodyn_stokes_params *params,
                                   bm_geodyn_info *info);

bm_status bm_gpu_geodyn_okada_f32(bm_gpu_geodyn *ctx, bm_geodyn_buf obs_xyz_in,
                                  bm_geodyn_buf faults_in,
                                  bm_geodyn_buf disp_out,
                                  bm_geodyn_buf grad_out,
                                  bm_geodyn_buf stress_out,
                                  bm_geodyn_buf cfs_out,
                                  const bm_geodyn_okada_params *params,
                                  bm_geodyn_info *info);

bm_status bm_gpu_geodyn_flexure_f32(bm_gpu_geodyn *ctx, bm_geodyn_buf load_in,
                                    bm_geodyn_buf d_in, bm_geodyn_buf w_out,
                                    bm_geodyn_buf moment_out,
                                    bm_geodyn_buf stress_out,
                                    bm_geodyn_buf flex_summary_out,
                                    const bm_geodyn_flexure_params *params,
                                    bm_geodyn_info *info);

bm_status bm_gpu_geodyn_subduction_f32(
    bm_gpu_geodyn *ctx, bm_geodyn_buf temp_in, bm_geodyn_buf h_rad_in,
    bm_geodyn_buf vx_in, bm_geodyn_buf vz_in, bm_geodyn_buf temp_out,
    bm_geodyn_buf vx_out, bm_geodyn_buf vz_out, bm_geodyn_buf heat_flux_out,
    bm_geodyn_buf slab_geotherm_out, bm_geodyn_buf sub_summary_out,
    const bm_geodyn_subduction_params *params, bm_geodyn_info *info);

bm_status bm_gpu_geodyn_viscoelastic_f32(
    bm_gpu_geodyn *ctx, bm_geodyn_buf patch_cfg_in,
    bm_geodyn_buf strain_rate_in, bm_geodyn_buf stress_out,
    bm_geodyn_buf mu_out, bm_geodyn_buf vel_out, bm_geodyn_buf state_out,
    const bm_geodyn_viscoelastic_params *params, bm_geodyn_info *info);

bm_status bm_gpu_geodyn_gia_f32(bm_gpu_geodyn *ctx, bm_geodyn_buf ice_load_in,
                                bm_geodyn_buf ice_scale_in,
                                bm_geodyn_buf ocean_mask_in,
                                bm_geodyn_buf uplift_out,
                                bm_geodyn_buf geoid_out, bm_geodyn_buf rsl_out,
                                bm_geodyn_buf horiz_u_out,
                                bm_geodyn_buf horiz_v_out,
                                bm_geodyn_buf gia_summary_out,
                                const bm_geodyn_gia_params *params,
                                bm_geodyn_info *info);

#ifdef __cplusplus
}
#endif

#endif
