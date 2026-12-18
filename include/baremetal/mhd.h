// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_MHD_H
#define BAREMETAL_MHD_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine 3D compressible Euler and ideal magnetohydrodynamics (MHD)
// finite-volume shock-capturing engine across 10-core normal-mode ARM64 CPU,
// runtime-compiled Metal GPU (MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution:
//   1. Batched Riemann fluxes: Toro HLLC for the Euler equations (5 conserved
//      variables) and Miyoshi-Kusano five-state HLLD for ideal MHD (8
//      conserved variables), with Davis or Einfeldt / Miyoshi-Kusano wave
//      speed bounds and the Batten contact speed.
//   2. Interface reconstruction along x, y or z: fifth-order Borges WENO5-Z
//      (tau5 = |beta0 - beta2|) and second-order TVD MUSCL with MC, minmod or
//      van Leer slope limiters.
//   3. Multi-step 3D compressible Euler solver: dimensionally unsplit
//      finite-volume WENO5-Z / MUSCL + HLLC fluxes + third-order strong-
//      stability-preserving Runge-Kutta (SSPRK3), periodic / outflow /
//      reflecting boundaries per axis, fixed or adaptive CFL time steps, and
//      independent batched grids. One Metal command buffer holds every step.
//   4. Multi-step 3D ideal MHD solver with staggered face-centred magnetic
//      fluxes and Gardiner-Stone upwind constrained transport (CT): edge
//      electric fields keep the discrete divergence of B at machine precision.
//   5. BM_MHD_HETERO: Riemann batches, reconstruction faces and batched grids
//      split between the GPU and the CPU on 128-byte cache-line-disjoint
//      boundaries with adaptive calibration and periodic recalibration.
//
// Scaling: the magnetic field absorbs 1/sqrt(4 pi), so total energy is
//   E = p / (gamma - 1) + rho |v|^2 / 2 + |B|^2 / 2.
//
// Buffer conventions (strictly flat, every slot 4-byte-offset safe):
//   - Conserved states are interleaved per cell or interface:
//       Euler (5 floats): rho, rho*u, rho*v, rho*w, E
//       MHD   (8 floats): rho, rho*u, rho*v, rho*w, E, Bx, By, Bz
//   - Riemann interfaces have normal x. The flux of Bx is always 0, and the
//     HLLD solver uses Bn = (Bx_L + Bx_R) / 2 on both sides.
//   - Grid cell (i, j, k) has index (k * ny + j) * nx + i; batched grids are
//     packed back to back.
//   - MHD face fields of one grid are one buffer of
//       bm_mhd_face_count(nx, ny, nz) = (nx+1)*ny*nz + nx*(ny+1)*nz
//                                       + nx*ny*(nz+1) floats:
//       Bx at x-face (i, j, k), i in [0, nx]: (k * ny + j) * (nx + 1) + i
//       By at y-face (i, j, k), j in [0, ny]: Ox + (k * (ny + 1) + j) * nx + i
//       Bz at z-face (i, j, k), k in [0, nz]: Oy + (k * ny + j) * nx + i
//     with Ox = (nx+1)*ny*nz and Oy = Ox + nx*(ny+1)*nz. On a periodic axis
//     the upper face n duplicates face 0: inputs read face 0 and outputs
//     write both.
//   - Reconstruction inputs hold n_var interleaved floats per cell; outputs
//     hold n_var interleaved floats per face, with faces along the chosen axis
//     numbered like the face fields above (axis extent + 1). ql at face f is
//     the state extrapolated from the cell below f, qr the state from the cell
//     above f.
//   - Every _encode API accepts an optional 16-byte summary (4 floats):
//       riemann:      {max |signal speed|, 0, 0, status}
//       reconstruct:  {0, 0, 0, status}
//       euler / mhd:  {elapsed time of grid 0, last dt of grid 0,
//                      normalized max |div B| (MHD; 0 for Euler), status}
//     with status 0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.
//     BM_ERR_NONFINITE takes priority over BM_ERR_RANGE everywhere.
//
// Error rules: a non-finite input value gives BM_ERR_NONFINITE. A finite
// state with rho <= 0 or gas pressure p <= 0, a finite input whose fluxes or
// wave speeds overflow, and a step whose time step is not finite and positive
// give BM_ERR_RANGE. Steppers validate every state that enters and leaves a
// Runge-Kutta stage and stop at the first stage that fails; output contents
// are unspecified after an error.
//
// Normalized divergence: max over cells of |div_h B| * h / max_faces |B|,
// with h = min(dx, dy, dz), evaluated without overflow for any finite field.

#define BM_MHD_MAX_THREADS 16u
#define BM_MHD_SUMMARY_FLOATS 4u
#define BM_MHD_EULER_VARS 5u
#define BM_MHD_MHD_VARS 8u
#define BM_MHD_MAX_VARS 8u
#define BM_MHD_MAX_N (1u << 27)
#define BM_MHD_MAX_DIM 4096u
#define BM_MHD_MAX_CELLS (1u << 27)
#define BM_MHD_MAX_BATCH 4096u
#define BM_MHD_MAX_STEPS 65536u
#define BM_MHD_DEFAULT_CFL 0.4f

// Execution placement for bm_gpu_mhd.
typedef enum bm_mhd_mode {
    BM_MHD_AUTO = 0,
    BM_MHD_GPU = 1,
    BM_MHD_CPU = 2,
    BM_MHD_HETERO = 3
} bm_mhd_mode;

// Riemann solver: HLLC (Euler, 5 variables) or HLLD (ideal MHD, 8 variables).
typedef enum bm_mhd_solver { BM_MHD_HLLC = 0, BM_MHD_HLLD = 1 } bm_mhd_solver;

// Outer wave speed bounds:
//   BM_MHD_WAVE_EINFELDT: HLLC takes Einfeldt's Roe-averaged bounds
//     min(uL - cL, u~ - c~), max(uR + cR, u~ + c~); HLLD takes the
//     Miyoshi-Kusano bounds min(uL, uR) -/+ max(cfL, cfR).
//   BM_MHD_WAVE_DAVIS: Davis bounds min(uL - cL, uR - cR), max(uL + cL,
//     uR + cR) with the fast magnetosonic speed for HLLD.
// Both solvers take the Batten contact speed between the bounds.
typedef enum bm_mhd_wave_speed {
    BM_MHD_WAVE_EINFELDT = 0,
    BM_MHD_WAVE_DAVIS = 1
} bm_mhd_wave_speed;

// Interface reconstruction.
typedef enum bm_mhd_recon {
    BM_MHD_RECON_WENO5Z = 0,
    BM_MHD_RECON_MUSCL_MC = 1,
    BM_MHD_RECON_MUSCL_MINMOD = 2,
    BM_MHD_RECON_MUSCL_VANLEER = 3
} bm_mhd_recon;

// Boundary rule along one axis. Outflow copies the edge cell; reflect mirrors
// cells and negates the normal velocity (Euler) or the odd variables
// (reconstruction). The MHD stepper takes periodic and outflow axes only.
typedef enum bm_mhd_bc {
    BM_MHD_BC_PERIODIC = 0,
    BM_MHD_BC_OUTFLOW = 1,
    BM_MHD_BC_REFLECT = 2
} bm_mhd_bc;

// 1. Batched Riemann fluxes.
typedef struct bm_mhd_riemann_params {
    uint32_t n; // interfaces, 1 .. BM_MHD_MAX_N
    bm_mhd_solver solver;
    bm_mhd_wave_speed wave_speed;
    float gamma; // (1, 5]
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_mhd_riemann_params;

// 2. Interface reconstruction along one axis.
typedef struct bm_mhd_reconstruct_params {
    uint32_t nx, ny, nz; // 1 .. BM_MHD_MAX_DIM, nx*ny*nz <= BM_MHD_MAX_CELLS
    uint32_t n_var;      // 1 .. BM_MHD_MAX_VARS
    uint32_t axis;       // 0 = x, 1 = y, 2 = z
    bm_mhd_recon method;
    bm_mhd_bc bc;           // boundary rule along axis
    uint32_t odd_var_mask;  // variables negated in reflected cells
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_mhd_reconstruct_params;

// Grid shared by the Euler and MHD steppers.
typedef struct bm_mhd_grid {
    uint32_t nx, ny, nz; // 1 .. BM_MHD_MAX_DIM
    uint32_t n_batch;    // 1 .. BM_MHD_MAX_BATCH; n_batch*nx*ny*nz <= MAX_CELLS
    float dx, dy, dz;    // finite, > 0
    bm_mhd_bc bc_x, bc_y, bc_z;
} bm_mhd_grid;

// 3. and 4. Multi-step Euler and ideal MHD solvers.
typedef struct bm_mhd_step_params {
    bm_mhd_grid grid;
    bm_mhd_recon recon;
    bm_mhd_wave_speed wave_speed;
    float gamma;      // (1, 5]
    float cfl;        // 0 -> BM_MHD_DEFAULT_CFL; else (0, 1]; adaptive dt only
    float dt;         // 0 -> adaptive dt = cfl / max sum_a (|v_a| + c_a) / d_a
                      // per step and grid; > 0 fixed step
    uint32_t n_steps; // 1 .. BM_MHD_MAX_STEPS
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_mhd_step_params;

// Optional diagnostics, populated when info != NULL. Pass NULL inside timed
// loops: a non-NULL info makes the GPU paths wait for timestamps.
typedef struct bm_mhd_info {
    uint32_t gpu_items; // interfaces, faces or grids run on the GPU
    uint32_t cpu_items;
    uint32_t steps;     // completed steps per grid
    uint32_t reserved;
    double t_elapsed;   // simulated time advanced by grid 0
    double dt_last;     // last time step of grid 0
    double max_speed;   // riemann: max |signal speed|
    double div_b;       // MHD: normalized max |div B| of the final state
    double gpu_ns;
} bm_mhd_info;

// ---------------------------------------------------------------------------
// Pure helpers and parameter validators
// ---------------------------------------------------------------------------

// Conserved variables per state: 5 for HLLC, 8 for HLLD, 0 otherwise.
uint32_t bm_mhd_solver_nvars(bm_mhd_solver solver);

// Face-field floats of one grid, 0 on overflow past UINT32_MAX.
uint64_t bm_mhd_face_count(uint32_t nx, uint32_t ny, uint32_t nz);

// Faces along p->axis: (n_axis + 1) * product of the other two extents, or 0
// for an invalid descriptor.
uint64_t bm_mhd_recon_face_count(const bm_mhd_reconstruct_params *p);

bm_status bm_mhd_riemann_params_check(const bm_mhd_riemann_params *p);
bm_status bm_mhd_reconstruct_params_check(const bm_mhd_reconstruct_params *p);
// is_mhd != 0 also rejects BM_MHD_BC_REFLECT with BM_ERR_UNSUPPORTED.
bm_status bm_mhd_step_params_check(const bm_mhd_step_params *p, int is_mhd);

// Normalized and absolute divergence of one grid's face fields (CPU, any
// thread). div_abs_out receives max |div_h B| and may be NULL.
bm_status bm_mhd_div_b_f32(const float *b_face, const bm_mhd_grid *grid,
                           double *div_norm_out, double *div_abs_out);

// ---------------------------------------------------------------------------
// Direct CPU API (10-core normal-mode ARM64). Thread-safe for concurrent
// callers with disjoint outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_mhd_riemann_f32(const float *u_left, const float *u_right,
                                 float *flux_out,
                                 const bm_mhd_riemann_params *params,
                                 bm_mhd_info *info);

bm_status bm_cpu_mhd_reconstruct_f32(const float *q, float *q_left,
                                     float *q_right,
                                     const bm_mhd_reconstruct_params *params,
                                     bm_mhd_info *info);

// u_in and u_out hold n_batch grids of 5 floats per cell and may alias.
bm_status bm_cpu_mhd_euler_step_f32(const float *u_in, float *u_out,
                                    const bm_mhd_step_params *params,
                                    bm_mhd_info *info);

// u_in / u_out hold 5 floats per cell, b_in / b_out the face fields of every
// grid; each in/out pair may alias.
bm_status bm_cpu_mhd_step_f32(const float *u_in, const float *b_in,
                              float *u_out, float *b_out,
                              const bm_mhd_step_params *params,
                              bm_mhd_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine engine (void * takes bridged id<MTLDevice>,
// id<MTLCommandQueue>, id<MTLCommandBuffer> and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_mhd bm_gpu_mhd;

bm_status bm_gpu_mhd_create(void *device, void *queue, bm_mhd_mode mode,
                            bm_gpu_mhd **out, char *message,
                            size_t message_size);
void bm_gpu_mhd_free(bm_gpu_mhd *ctx);

// Fixes the GPU share of BM_MHD_HETERO splits to gpu_frac in (0, 1), or
// restores adaptive shape-keyed calibration when gpu_frac == 0.
bm_status bm_gpu_mhd_set_split(bm_gpu_mhd *ctx, float gpu_frac);

// Composable single-command-buffer encoders. Every buffer may be private or
// shared and take any 4-byte-aligned offset. All bounds, overlaps and
// pipeline limits are checked and all scratch is allocated before the first
// compute encoder opens on cb; scratch is recycled through per-slot
// MTLSharedEvent signals, never completion handlers.
//
// Exact output bytes (the next byte is never written):
//   riemann_f32_encode:     flux (n * nvars * 4), summary (16)
//   reconstruct_f32_encode: q_left, q_right (faces * n_var * 4 each),
//                           summary (16)
//   euler_step_f32_encode:  u_out (n_batch * cells * 20), summary (16)
//   mhd_step_f32_encode:    u_out (n_batch * cells * 20),
//                           b_out (n_batch * face_count * 4), summary (16)
// Outputs may not overlap any input except an exact u_in == u_out or
// b_in == b_out alias in the steppers.

bm_status bm_gpu_mhd_riemann_f32_encode(
    bm_gpu_mhd *ctx, void *cb, void *u_left_buf, size_t u_left_off,
    void *u_right_buf, size_t u_right_off, void *flux_buf, size_t flux_off,
    void *summary_buf, size_t summary_off,
    const bm_mhd_riemann_params *params);

bm_status bm_gpu_mhd_reconstruct_f32_encode(
    bm_gpu_mhd *ctx, void *cb, void *q_buf, size_t q_off, void *q_left_buf,
    size_t q_left_off, void *q_right_buf, size_t q_right_off,
    void *summary_buf, size_t summary_off,
    const bm_mhd_reconstruct_params *params);

bm_status bm_gpu_mhd_euler_step_f32_encode(
    bm_gpu_mhd *ctx, void *cb, void *u_in_buf, size_t u_in_off,
    void *u_out_buf, size_t u_out_off, void *summary_buf, size_t summary_off,
    const bm_mhd_step_params *params);

bm_status bm_gpu_mhd_step_f32_encode(
    bm_gpu_mhd *ctx, void *cb, void *u_in_buf, size_t u_in_off,
    void *b_in_buf, size_t b_in_off, void *u_out_buf, size_t u_out_off,
    void *b_out_buf, size_t b_out_off, void *summary_buf, size_t summary_off,
    const bm_mhd_step_params *params);

// Synchronous operations in ctx's mode. BM_MHD_CPU and BM_MHD_HETERO reject a
// private buffer in any slot with BM_ERR_ARG; BM_MHD_GPU and BM_MHD_AUTO run
// private buffers on the GPU. BM_MHD_HETERO splits steppers by grid and runs a
// single grid on the GPU. Safe for concurrent callers sharing ctx.

bm_status bm_gpu_mhd_riemann_f32(bm_gpu_mhd *ctx, void *u_left_buf,
                                 void *u_right_buf, void *flux_buf,
                                 const bm_mhd_riemann_params *params,
                                 bm_mhd_info *info);

bm_status bm_gpu_mhd_reconstruct_f32(bm_gpu_mhd *ctx, void *q_buf,
                                     void *q_left_buf, void *q_right_buf,
                                     const bm_mhd_reconstruct_params *params,
                                     bm_mhd_info *info);

bm_status bm_gpu_mhd_euler_step_f32(bm_gpu_mhd *ctx, void *u_in_buf,
                                    void *u_out_buf,
                                    const bm_mhd_step_params *params,
                                    bm_mhd_info *info);

bm_status bm_gpu_mhd_step_f32(bm_gpu_mhd *ctx, void *u_in_buf, void *b_in_buf,
                              void *u_out_buf, void *b_out_buf,
                              const bm_mhd_step_params *params,
                              bm_mhd_info *info);

#ifdef __cplusplus
}
#endif

#endif
