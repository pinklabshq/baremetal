// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GFD_H
#define BAREMETAL_GFD_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Atmospheric & Ocean Geophysical Fluid Dynamics
// Engine across 10-core normal-mode ARM64 NEON CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (zero Apple compute framework dependencies):
//
//   1. Exact Normalized Associated-Legendre Spherical-Harmonic Transforms
//      (bm_{cpu,gpu}_gfd_sht_fwd_f32, bm_{cpu,gpu}_gfd_sht_inv_f32, + _encode):
//        - Forward (f(theta_j, phi_k) -> a_{l,m}) and inverse (a_{l,m} ->
//          f(theta_j, phi_k)) real scalar spherical-harmonic transforms on
//          Gauss-Legendre latitudes (N_lat >= L + 1, L <= 1023) and power-of-
//          two longitudes (N_lon >= 2L + 1).
//        - Exploits exact equatorial parity symmetry P_l^m(-mu) =
//          (-1)^(l-m) P_l^m(mu) with packed North/South longitude FFTs and
//          exponent-rescaled 3-term normalized recurrence (zero underflow up
//          to L = 1023) inside one MTLCommandBuffer.
//
//   2. Pseudospectral Shallow-Water Equations on the Rotating Sphere (SWE)
//      (bm_{cpu,gpu}_gfd_swe_step_f32, + _encode):
//        - Advances multi-step vorticity-divergence-geopotential (zeta, delta,
//          Phi) on a rotating sphere (radius R, rotation rate Omega, mean
//          geopotential Phi_bar, optional biharmonic hyperdiffusion -nu grad^4)
//          using explicit RK4 (with exact hyperdiffusion integrating factor) or
//          semi-implicit Helmholtz spectral stepping inside one MTLCommandBuffer.
//
//   3. Unconditionally Stable 3D Semi-Lagrangian Tricubic Advection
//      (bm_{cpu,gpu}_gfd_semilag_f32, + _encode):
//        - Multi-step 3D passive-tracer transport on (nz, ny, nx) grids with
//          per-axis periodic/clamped BCs, 2-iteration midpoint departure-point
//          finding (CFL >> 1), Catmull-Rom tricubic interpolation, and optional
//          Bermejo-Staniforth quasi-monotone clipping inside one
//          MTLCommandBuffer.
//
//   4. 3D Hydrostatic Baroclinic Primitive-Equation Stepper
//      (bm_{cpu,gpu}_gfd_baroclinic_step_f32, + _encode):
//        - Advances 3D layered hydrostatic primitive equations (u, v, T, eta)
//          on a periodic horizontal Arakawa C-grid with downward hydrostatic
//          geopotential integration, forward-backward free-surface divergence,
//          conservative flux-form tracer advection, Coriolis + horizontal
//          diffusion, and exact batched vertical Thomas tridiagonal implicit
//          viscosity/diffusion solve inside one MTLCommandBuffer.
//
//   5. Massive Parallel Local Ensemble Transform Kalman Filter (LETKF)
//      (bm_{cpu,gpu}_gfd_letkf_f32, + _encode):
//        - Assimilates localized observations into an ensemble of K in [4, 64]
//          states across N_grid local analysis columns with optional Gaspari-
//          Cohn localization and multiplicative covariance inflation >= 1 using
//          exact symmetric cyclic Jacobi eigendecomposition in threadgroup SRAM
//          inside one MTLCommandBuffer.
//
//   6. Whole-Machine Unified-Memory BM_GFD_HETERO:
//        - Splits independent fields (sht_fwd, sht_inv), 3D z/y slabs
//          (semilag, baroclinic_step), and local analysis columns (letkf)
//          across 20-core Metal GPU and 10-core NEON CPU on strict 128-byte
//          cache-line-disjoint boundaries with adaptive EMA calibration,
//          frac <= 0.0 CPU fallback, and 64-call periodic recalibration.
//
// Buffer, layout & status conventions:
//   - Spherical harmonic coefficients alm use m-major packed triangular
//     interleaved {re, im} float32 pairs (8 bytes/mode) for 0 <= m <= l <= L:
//       n_spec = (L + 1) * (L + 2) / 2
//       idx(l, m) = m * (L + 1) - m * (m - 1) / 2 + (l - m).
//     Orthonormal basis: int_{-1}^{1} int_0^{2*pi} |Y_l^m|^2 dmu dphi = 1,
//     positive sectorial seed P_m^m(mu) >= 0 (no Condon-Shortley phase).
//   - Gauss-Legendre latitudes are ordered North-to-South (mu_0 > ... > mu_{N-1}).
//   - Every _encode buffer offset must be 4-byte aligned (off = 4u supported
//     on every buffer slot).
//   - Optional 16-byte summary_buf (4 floats) reports status at summary[3]:
//       0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.
//   - BM_ERR_NONFINITE strictly outranks BM_ERR_RANGE on every execution path.

#define BM_GFD_MAX_THREADS 16u
#define BM_GFD_MIN_LMAX 4u
#define BM_GFD_MAX_LMAX 1023u
#define BM_GFD_MAX_NLAT 1024u
#define BM_GFD_MIN_NLON 16u
#define BM_GFD_MAX_NLON 4096u
#define BM_GFD_MAX_BATCH 4096u
#define BM_GFD_MAX_STEPS 4096u
#define BM_GFD_MIN_DIM3D 4u
#define BM_GFD_MAX_DIM3D 1024u
#define BM_GFD_MIN_BARO_NZ 2u
#define BM_GFD_MAX_BARO_NZ 256u
#define BM_GFD_MAX_CELLS (1u << 26)
#define BM_GFD_MAX_LETKF_GRID (1u << 20)
#define BM_GFD_MAX_LETKF_STATE 64u
#define BM_GFD_MIN_LETKF_K 4u
#define BM_GFD_MAX_LETKF_K 64u
#define BM_GFD_MAX_LETKF_OBS 256u
#define BM_GFD_SUMMARY_FLOATS 4u

// Execution placement for bm_gpu_gfd.
typedef enum bm_gfd_mode {
    BM_GFD_AUTO = 0,
    BM_GFD_GPU = 1,
    BM_GFD_CPU = 2,
    BM_GFD_HETERO = 3
} bm_gfd_mode;

// Time integration scheme for rotating-sphere shallow-water equations.
typedef enum bm_gfd_swe_scheme {
    BM_GFD_SWE_RK4 = 0,
    BM_GFD_SWE_SEMI_IMPLICIT = 1
} bm_gfd_swe_scheme;

// Per-axis boundary condition for 3D semi-Lagrangian advection.
typedef enum bm_gfd_bc {
    BM_GFD_BC_PERIODIC = 0,
    BM_GFD_BC_CLAMP = 1
} bm_gfd_bc;

// Operation flags (validated per descriptor; unknown bits return BM_ERR_ARG).
enum {
    // semilag: apply Bermejo-Staniforth quasi-monotone local-cell clipping.
    BM_GFD_FLAG_QUASIMONOTONE = 1u << 0,

    // baroclinic_step: disable nonlinear advection terms (linear primitive eqs).
    BM_GFD_FLAG_BARO_LINEAR = 1u << 0
};

// Per-call threading controls. NULL selects defaults (threads = 0 uses all
// performance cores, flags = 0).
typedef struct bm_gfd_params {
    uint32_t threads;
    uint32_t flags;
} bm_gfd_params;

// ---------------------------------------------------------------------------
// Operation Descriptors
// ---------------------------------------------------------------------------

// 1. Real scalar Spherical-Harmonic Transform (forward or inverse).
// - batch: 1 .. BM_GFD_MAX_BATCH (number of independent scalar fields).
// - l_max: BM_GFD_MIN_LMAX .. BM_GFD_MAX_LMAX (spectral truncation L).
// - n_lat: l_max + 1 .. BM_GFD_MAX_NLAT (Gauss-Legendre latitude count).
// - n_lon: power of two in [16, 4096] with n_lon >= 2 * l_max + 1.
// - flags: must be 0.
typedef struct bm_gfd_sht_desc {
    uint32_t batch;
    uint32_t l_max;
    uint32_t n_lat;
    uint32_t n_lon;
    uint32_t flags;
} bm_gfd_sht_desc;

// 2. Pseudospectral Shallow-Water Equations on the rotating sphere.
// - l_max:   BM_GFD_MIN_LMAX .. BM_GFD_MAX_LMAX.
// - n_lat:   l_max + 1 .. BM_GFD_MAX_NLAT (even or odd; l_max <= (2*n_lat-1)/3
//            for exact alias-free quadratic products).
// - n_lon:   power of two in [16, 4096] with n_lon >= 2 * l_max + 1.
// - n_steps: 1 .. BM_GFD_MAX_STEPS.
// - scheme:  BM_GFD_SWE_RK4 or BM_GFD_SWE_SEMI_IMPLICIT.
// - dt > 0, radius > 0, omega finite, phi_bar > 0, hyperdiff_nu >= 0.
// - flags:   must be 0.
typedef struct bm_gfd_swe_desc {
    uint32_t l_max;
    uint32_t n_lat;
    uint32_t n_lon;
    uint32_t n_steps;
    bm_gfd_swe_scheme scheme;
    float dt;
    float radius;
    float omega;
    float phi_bar;
    float hyperdiff_nu;
    uint32_t flags;
} bm_gfd_swe_desc;

// 3. 3D Semi-Lagrangian Tricubic Advection (2-iter midpoint + Catmull-Rom).
// - nz, ny, nx: each in [4, 1024], nz * ny * nx <= BM_GFD_MAX_CELLS.
// - n_steps:    1 .. BM_GFD_MAX_STEPS.
// - dt > 0, dx > 0, dy > 0, dz > 0.
// - bc_x, bc_y, bc_z: BM_GFD_BC_PERIODIC or BM_GFD_BC_CLAMP.
// - flags:      0 or BM_GFD_FLAG_QUASIMONOTONE.
typedef struct bm_gfd_semilag_desc {
    uint32_t nz;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_steps;
    float dt;
    float dx;
    float dy;
    float dz;
    bm_gfd_bc bc_x;
    bm_gfd_bc bc_y;
    bm_gfd_bc bc_z;
    uint32_t flags;
} bm_gfd_semilag_desc;

// 4. 3D Hydrostatic Baroclinic Primitive-Equation Stepper (Arakawa C-grid).
// - nz:      2 .. BM_GFD_MAX_BARO_NZ (layer 0 = surface, nz - 1 = bottom).
// - ny, nx:  each in [4, 1024], nz * ny * nx <= BM_GFD_MAX_CELLS.
// - n_steps: 1 .. BM_GFD_MAX_STEPS.
// - dt > 0, dx > 0, dy > 0, dz > 0, gravity > 0.
// - f0, beta: finite Coriolis parameters f(j) = f0 + beta * (j - 0.5*(ny-1)) * dy.
// - alpha_t >= 0: Boussinesq thermal expansion (buoyancy b = g * alpha_t * T).
// - nu_h >= 0, nu_v >= 0, kappa_v >= 0.
// - flags:   0 or BM_GFD_FLAG_BARO_LINEAR.
typedef struct bm_gfd_baroclinic_desc {
    uint32_t nz;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_steps;
    float dt;
    float dx;
    float dy;
    float dz;
    float gravity;
    float f0;
    float beta;
    float alpha_t;
    float nu_h;
    float nu_v;
    float kappa_v;
    uint32_t flags;
} bm_gfd_baroclinic_desc;

// 5. Massive Parallel Local Ensemble Transform Kalman Filter (LETKF).
// - n_grid:     1 .. BM_GFD_MAX_LETKF_GRID.
// - n_state:    1 .. BM_GFD_MAX_LETKF_STATE.
// - k_ens:      BM_GFD_MIN_LETKF_K .. BM_GFD_MAX_LETKF_K (4 .. 64).
// - n_obs:      1 .. BM_GFD_MAX_LETKF_OBS (1 .. 256).
// - inflation:  finite >= 1.0f (multiplicative covariance inflation rho_inf).
// - loc_radius: finite >= 0.0f (Gaspari-Cohn half-width c; > 0 when obs_dist != NULL).
// - flags:      must be 0.
typedef struct bm_gfd_letkf_desc {
    uint32_t n_grid;
    uint32_t n_state;
    uint32_t k_ens;
    uint32_t n_obs;
    float inflation;
    float loc_radius;
    uint32_t flags;
} bm_gfd_letkf_desc;

// ---------------------------------------------------------------------------
// Optional Diagnostics (pass NULL in timed loops to avoid timestamp sync)
// ---------------------------------------------------------------------------

typedef struct bm_gfd_sht_info {
    double energy_s2; // mean spherical L2 energy across batch fields
    double max_abs;   // max absolute output value (complex mag for fwd)
    double gpu_ns;
} bm_gfd_sht_info;

typedef struct bm_gfd_swe_info {
    double total_mass;   // int_{S^2} Phi dOmega (normalized-sphere solid angle)
    double total_energy; // int_{S^2} (0.5 * Phi * (u^2 + v^2) + 0.5 * Phi^2) dOmega
    double enstrophy;    // 0.5 * int_{S^2} zeta^2 dOmega
    double max_speed;    // max sqrt(u^2 + v^2)
    double gpu_ns;
} bm_gfd_swe_info;

typedef struct bm_gfd_semilag_info {
    double min_val;
    double max_val;
    double sum_val;
    double l2_norm;
    double gpu_ns;
} bm_gfd_semilag_info;

typedef struct bm_gfd_baroclinic_info {
    double kinetic_energy;
    double tracer_sum;
    double max_speed;
    double max_abs_eta;
    double gpu_ns;
} bm_gfd_baroclinic_info;

typedef struct bm_gfd_letkf_info {
    double mean_bg_var;   // mean background ensemble variance tr(P_b)
    double mean_an_var;   // mean analysis ensemble variance tr(P_a)
    double max_abs_state; // max |xa_out|
    double gpu_ns;
} bm_gfd_letkf_info;

// ---------------------------------------------------------------------------
// Pure Validators & Mathematical Helpers
// ---------------------------------------------------------------------------

bm_status bm_gfd_params_check(const bm_gfd_params *params);
bm_status bm_gfd_sht_desc_check(const bm_gfd_sht_desc *desc);
bm_status bm_gfd_swe_desc_check(const bm_gfd_swe_desc *desc);
bm_status bm_gfd_semilag_desc_check(const bm_gfd_semilag_desc *desc);
bm_status bm_gfd_baroclinic_desc_check(const bm_gfd_baroclinic_desc *desc);
bm_status bm_gfd_letkf_desc_check(const bm_gfd_letkf_desc *desc);

// Number of packed complex spectral modes (l_max + 1) * (l_max + 2) / 2.
uint64_t bm_gfd_sht_n_spec(uint32_t l_max);

// m-major packed spectral index for 0 <= m <= l <= l_max.
uint64_t bm_gfd_sht_idx(uint32_t l_max, uint32_t l, uint32_t m);

// Exact Gauss-Legendre quadrature nodes mu_j = cos(theta_j) (North-to-South,
// mu_0 > ... > mu_{n_lat-1}) and weights w_j (sum w_j = 2) on [-1, 1].
bm_status bm_gfd_gauss_legendre_f64(uint32_t n_lat, double *mu_out,
                                    double *weights_out);
bm_status bm_gfd_gauss_legendre_f32(uint32_t n_lat, float *mu_out,
                                    float *weights_out);

// Gaspari-Cohn (1999) 5th-order piecewise rational localization function C_0(r)
// with r = |d| / c: C_0(0) = 1, compactly supported on r in [0, 2], 0 for r >= 2.
float bm_gfd_gaspari_cohn_f32(float r);
double bm_gfd_gaspari_cohn_f64(double r);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// 1a. Forward real scalar Spherical-Harmonic Transform: grid -> alm.
// - grid_in: [batch * n_lat * n_lon] float32.
// - alm_out: [batch * n_spec * 2] interleaved {re, im} float32 (disjoint).
bm_status bm_cpu_gfd_sht_fwd_f32(const bm_gfd_sht_desc *desc,
                                 const float *grid_in, float *alm_out,
                                 const bm_gfd_params *params,
                                 bm_gfd_sht_info *info);

// 1b. Inverse real scalar Spherical-Harmonic Transform: alm -> grid.
// - alm_in:   [batch * n_spec * 2] interleaved {re, im} float32.
// - grid_out: [batch * n_lat * n_lon] float32 (disjoint).
bm_status bm_cpu_gfd_sht_inv_f32(const bm_gfd_sht_desc *desc,
                                 const float *alm_in, float *grid_out,
                                 const bm_gfd_params *params,
                                 bm_gfd_sht_info *info);

// 2. Rotating-sphere pseudospectral Shallow-Water Equations multi-step solver.
// - zeta_in, div_in, phi_in:    [n_lat * n_lon] float32 initial fields.
// - zeta_out, div_out, phi_out: [n_lat * n_lon] float32 final fields (disjoint).
// - u_out, v_out:               optional [n_lat * n_lon] float32 physical
//                               velocities (both NULL or both non-NULL).
bm_status bm_cpu_gfd_swe_step_f32(const bm_gfd_swe_desc *desc,
                                  const float *zeta_in, const float *div_in,
                                  const float *phi_in, float *zeta_out,
                                  float *div_out, float *phi_out, float *u_out,
                                  float *v_out, const bm_gfd_params *params,
                                  bm_gfd_swe_info *info);

// 3. 3D Semi-Lagrangian Tricubic Advection (multi-step).
// - q_in, u, v, w: [nz * ny * nx] float32.
// - q_out:         [nz * ny * nx] float32 (disjoint from all inputs).
bm_status bm_cpu_gfd_semilag_f32(const bm_gfd_semilag_desc *desc,
                                 const float *q_in, const float *u,
                                 const float *v, const float *w, float *q_out,
                                 const bm_gfd_params *params,
                                 bm_gfd_semilag_info *info);

// 4. 3D Hydrostatic Baroclinic Primitive-Equation Stepper (Arakawa C-grid).
// - u_in, v_in, t_in:    [nz * ny * nx] float32.
// - eta_in:              [ny * nx] float32.
// - u_out, v_out, t_out: [nz * ny * nx] float32 (disjoint).
// - eta_out:             [ny * nx] float32 (disjoint).
bm_status bm_cpu_gfd_baroclinic_step_f32(
    const bm_gfd_baroclinic_desc *desc, const float *u_in, const float *v_in,
    const float *t_in, const float *eta_in, float *u_out, float *v_out,
    float *t_out, float *eta_out, const bm_gfd_params *params,
    bm_gfd_baroclinic_info *info);

// 5. Local Ensemble Transform Kalman Filter (LETKF) Data Assimilation.
// - xb_in:       [n_grid * n_state * k_ens] float32 background ensemble.
// - yb_in:       [n_grid * n_obs * k_ens] float32 obs-space ensemble H(xb).
// - y_obs:       [n_grid * n_obs] float32 observations.
// - r_var:       [n_grid * n_obs] float32 observation error variances (> 0).
// - obs_dist:    optional [n_grid * n_obs] float32 distances >= 0 (NULL -> rho=1).
// - xa_out:      [n_grid * n_state * k_ens] float32 analysis ensemble (disjoint).
// - xa_mean_out: optional [n_grid * n_state] float32 analysis mean (disjoint).
bm_status bm_cpu_gfd_letkf_f32(const bm_gfd_letkf_desc *desc,
                               const float *xb_in, const float *yb_in,
                               const float *y_obs, const float *r_var,
                               const float *obs_dist, float *xa_out,
                               float *xa_mean_out, const bm_gfd_params *params,
                               bm_gfd_letkf_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_gfd bm_gpu_gfd;

bm_status bm_gpu_gfd_create(void *device, void *queue, bm_gfd_mode mode,
                            bm_gpu_gfd **out, char *message,
                            size_t message_size);
void bm_gpu_gfd_free(bm_gpu_gfd *ctx);

// Fixes the GPU workload fraction for BM_GFD_HETERO to gpu_frac in (0, 1), or
// restores shape-keyed adaptive calibration when gpu_frac == 0.0f.
bm_status bm_gpu_gfd_set_split(bm_gpu_gfd *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with any 4-byte-
// aligned offset (including off = 4u). Validate bounds, overlaps, descriptors,
// and pipeline limits and pre-allocate scratch BEFORE opening any compute
// encoder on cb. Scratch is recycled through a per-slot MTLSharedEvent pool
// (zero completion handlers).
//
// Exact output byte lengths (verified with 0xA5 guard canaries):
//   - sht_fwd_f32_encode:         alm_out (batch*n_spec*8), summary (16)
//   - sht_inv_f32_encode:         grid_out (batch*n_lat*n_lon*4), summary (16)
//   - swe_step_f32_encode:        zeta_out/div_out/phi_out (n_lat*n_lon*4),
//                                 u_out/v_out (opt pair: n_lat*n_lon*4), summary (16)
//   - semilag_f32_encode:         q_out (nz*ny*nx*4), summary (16)
//   - baroclinic_step_f32_encode: u_out/v_out/t_out (nz*ny*nx*4),
//                                 eta_out (ny*nx*4), summary (16)
//   - letkf_f32_encode:           xa_out (n_grid*n_state*k_ens*4),
//                                 xa_mean_out (opt: n_grid*n_state*4), summary (16)

bm_status bm_gpu_gfd_sht_fwd_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_sht_desc *desc, void *grid_in_buf,
    size_t grid_in_off, void *alm_out_buf, size_t alm_out_off,
    void *summary_buf, size_t summary_off, const bm_gfd_params *params);

bm_status bm_gpu_gfd_sht_inv_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_sht_desc *desc, void *alm_in_buf,
    size_t alm_in_off, void *grid_out_buf, size_t grid_out_off,
    void *summary_buf, size_t summary_off, const bm_gfd_params *params);

bm_status bm_gpu_gfd_swe_step_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_swe_desc *desc, void *zeta_in_buf,
    size_t zeta_in_off, void *div_in_buf, size_t div_in_off, void *phi_in_buf,
    size_t phi_in_off, void *zeta_out_buf, size_t zeta_out_off,
    void *div_out_buf, size_t div_out_off, void *phi_out_buf,
    size_t phi_out_off, void *u_out_buf, size_t u_out_off, void *v_out_buf,
    size_t v_out_off, void *summary_buf, size_t summary_off,
    const bm_gfd_params *params);

bm_status bm_gpu_gfd_semilag_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_semilag_desc *desc, void *q_in_buf,
    size_t q_in_off, void *u_buf, size_t u_off, void *v_buf, size_t v_off,
    void *w_buf, size_t w_off, void *q_out_buf, size_t q_out_off,
    void *summary_buf, size_t summary_off, const bm_gfd_params *params);

bm_status bm_gpu_gfd_baroclinic_step_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_baroclinic_desc *desc,
    void *u_in_buf, size_t u_in_off, void *v_in_buf, size_t v_in_off,
    void *t_in_buf, size_t t_in_off, void *eta_in_buf, size_t eta_in_off,
    void *u_out_buf, size_t u_out_off, void *v_out_buf, size_t v_out_off,
    void *t_out_buf, size_t t_out_off, void *eta_out_buf, size_t eta_out_off,
    void *summary_buf, size_t summary_off, const bm_gfd_params *params);

bm_status bm_gpu_gfd_letkf_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_letkf_desc *desc, void *xb_in_buf,
    size_t xb_in_off, void *yb_in_buf, size_t yb_in_off, void *y_obs_buf,
    size_t y_obs_off, void *r_var_buf, size_t r_var_off, void *obs_dist_buf,
    size_t obs_dist_off, void *xa_out_buf, size_t xa_out_off,
    void *xa_mean_out_buf, size_t xa_mean_out_off, void *summary_buf,
    size_t summary_off, const bm_gfd_params *params);

// Synchronous operations honoring ctx's configured bm_gfd_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_GFD_CPU and BM_GFD_HETERO with BM_ERR_ARG; execute
// MTLStorageModePrivate buffers cleanly on-device under BM_GFD_GPU and
// BM_GFD_AUTO (including minimal 1-item shapes without CPU shortcutting).
// Thread-safe for concurrent callers sharing ctx.

bm_status bm_gpu_gfd_sht_fwd_f32(bm_gpu_gfd *ctx, const bm_gfd_sht_desc *desc,
                                 void *grid_in_buf, void *alm_out_buf,
                                 const bm_gfd_params *params,
                                 bm_gfd_sht_info *info);

bm_status bm_gpu_gfd_sht_inv_f32(bm_gpu_gfd *ctx, const bm_gfd_sht_desc *desc,
                                 void *alm_in_buf, void *grid_out_buf,
                                 const bm_gfd_params *params,
                                 bm_gfd_sht_info *info);

bm_status bm_gpu_gfd_swe_step_f32(bm_gpu_gfd *ctx, const bm_gfd_swe_desc *desc,
                                  void *zeta_in_buf, void *div_in_buf,
                                  void *phi_in_buf, void *zeta_out_buf,
                                  void *div_out_buf, void *phi_out_buf,
                                  void *u_out_buf, void *v_out_buf,
                                  const bm_gfd_params *params,
                                  bm_gfd_swe_info *info);

bm_status bm_gpu_gfd_semilag_f32(bm_gpu_gfd *ctx,
                                 const bm_gfd_semilag_desc *desc,
                                 void *q_in_buf, void *u_buf, void *v_buf,
                                 void *w_buf, void *q_out_buf,
                                 const bm_gfd_params *params,
                                 bm_gfd_semilag_info *info);

bm_status bm_gpu_gfd_baroclinic_step_f32(
    bm_gpu_gfd *ctx, const bm_gfd_baroclinic_desc *desc, void *u_in_buf,
    void *v_in_buf, void *t_in_buf, void *eta_in_buf, void *u_out_buf,
    void *v_out_buf, void *t_out_buf, void *eta_out_buf,
    const bm_gfd_params *params, bm_gfd_baroclinic_info *info);

bm_status bm_gpu_gfd_letkf_f32(bm_gpu_gfd *ctx, const bm_gfd_letkf_desc *desc,
                               void *xb_in_buf, void *yb_in_buf,
                               void *y_obs_buf, void *r_var_buf,
                               void *obs_dist_buf, void *xa_out_buf,
                               void *xa_mean_out_buf,
                               const bm_gfd_params *params,
                               bm_gfd_letkf_info *info);

#ifdef __cplusplus
}
#endif

#endif
