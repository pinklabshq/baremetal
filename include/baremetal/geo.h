// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GEO_H
#define BAREMETAL_GEO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal computational seismology, 3D high-order acoustic and
// elastic FDTD, Reverse-Time Migration (RTM), 3D Eikonal first-arrival travel
// times, and 3D Kirchhoff Pre-Stack Depth Migration (PSDM) across the 10-core
// normal-mode ARM64 NEON CPU, runtime-compiled Metal GPU (MTLMathModeSafe),
// and zero-copy unified-memory concurrent GPU + CPU execution (zero Apple
// compute framework dependencies):
//
//   1. 8th-order 3D acoustic wave FDTD with face-compact CFS-CPML
//      (bm_{cpu,gpu}_geo_acoustic_fdtd_f32):
//      Evolves d2u/dt2 = vp(x)^2 * Lap(u) + f(x, t) across n_shots >= 1 shots
//      sharing vp(x), with 8th-order central spatial stencils, 2nd-order
//      leapfrog time stepping, Pasalic-McGarry CFS-CPML absorbing slabs,
//      source injection, and receiver trace extraction in one command buffer.
//   2. 3D Virieux staggered-grid elastic velocity-stress FDTD
//      (bm_{cpu,gpu}_geo_elastic_fdtd_f32):
//      Evolves the 9-field isotropic elastic PDE (vx, vy, vz, sxx, syy, szz,
//      sxy, sxz, syz) with 4th-order Levander staggered differences, Lame
//      (lambda, mu) + buoyancy (1 / rho) heterogeneous media, optional z == 0
//      free surface, and face-compact CPML in one command buffer.
//   3. Boundary-reconstructed Reverse-Time Migration & FWI adjoint imaging
//      (bm_{cpu,gpu}_geo_rtm_f32):
//      Propagates the forward source wavefield while saving only 4-cell face
//      boundary strips around the interior, reconstructs the source wavefield
//      backward in time alongside receiver adjoint propagation, and forms the
//      zero-lag cross-correlation (normalized by source illumination, raw
//      exact discrete adjoint, or FWI gradient) in one command buffer.
//   4. 3D upwind Godunov Eikonal first-arrival travel-time solver
//      (bm_{cpu,gpu}_geo_eikonal3d_f32):
//      Solves |grad T(x)| = s(x) via block-plane parallel 8-octant Fast
//      Sweeping on CPU and 3D red-black 8x8x8 TG-SRAM brick-active Block-FIM
//      with indirect-dispatch convergence exit on GPU in one command buffer.
//   5. Whole-machine 3D Kirchhoff Pre-Stack Depth Migration
//      (bm_{cpu,gpu}_geo_kirchhoff_f32):
//      Accumulates diffraction-stack depth images from multi-trace seismic
//      gathers using straight-ray RMS velocity or precomputed travel-time
//      tables, linear or Catmull-Rom cubic trace interpolation, obliquity and
//      3D geometric spreading weights, and cosine aperture tapering.
//
// Indexing and layout conventions:
//   - N_cells = nx * ny * nz
//   - idx(x, y, z) = ((size_t)z * ny + y) * nx + x  (x fastest, z outermost)
//   - Multi-component fields are Structure-of-Arrays (SoA) float32:
//       * Elastic media:  [3, nz, ny, nx] (0: lam, 1: mu, 2: buoy = 1/rho)
//       * Elastic vel:    [3, nz, ny, nx] (0: vx, 1: vy, 2: vz)
//       * Elastic stress: [6, nz, ny, nx] (0: sxx, 1: syy, 2: szz,
//                                          3: sxy, 4: sxz, 5: syz)
//   - Every _encode buffer offset must be 4-byte aligned (off = 4 works on
//     every slot). _encode APIs accept both MTLStorageModePrivate and Shared
//     buffers and take an optional 16-byte summary buffer (4 floats) whose
//     element [3] encodes 0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE,
//     2.0f = BM_ERR_RANGE (non-finite strictly outranks range).

#define BM_GEO_MAX_THREADS 16u
#define BM_GEO_MAX_DIM 1024u
#define BM_GEO_MAX_CELLS (1u << 26)
#define BM_GEO_MAX_STEPS (1u << 16)
#define BM_GEO_MAX_SHOTS 256u
#define BM_GEO_MAX_REC 65536u
#define BM_GEO_MAX_TRACES (1u << 20)
#define BM_GEO_MAX_SAMPLES (1u << 16)
#define BM_GEO_MAX_TT_TABLES 4096u
#define BM_GEO_MAX_EIKONAL_ITERS 4096u
#define BM_GEO_SUMMARY_FLOATS 4u

typedef enum bm_geo_mode {
    BM_GEO_AUTO = 0,
    BM_GEO_GPU = 1,
    BM_GEO_CPU = 2,
    BM_GEO_HETERO = 3
} bm_geo_mode;

typedef enum bm_geo_elastic_src {
    BM_GEO_SRC_EXPLOSIVE = 0,
    BM_GEO_SRC_FORCE_X = 1,
    BM_GEO_SRC_FORCE_Y = 2,
    BM_GEO_SRC_FORCE_Z = 3
} bm_geo_elastic_src;

typedef enum bm_geo_tt_mode {
    BM_GEO_TT_STRAIGHT_RAY = 0,
    BM_GEO_TT_TABLES = 1
} bm_geo_tt_mode;

typedef enum bm_geo_interp {
    BM_GEO_INTERP_LINEAR = 0,
    BM_GEO_INTERP_CUBIC = 1
} bm_geo_interp;

// Operation flags (unknown bits return BM_ERR_ARG).
enum {
    // Elastic FDTD: enforce zero-traction free surface at z == 0 (skips z-
    // CPML slab when pml_z > 0).
    BM_GEO_ELASTIC_FREE_SURFACE_TOP = 1u << 0,

    // RTM: omit source-illumination division to return raw sum_t (src * rec)
    // (exact discrete adjoint of the linearized Born operator when pml == 0).
    BM_GEO_RTM_UNNORMALIZED = 1u << 0,
    // RTM: accumulate FWI sensitivity -sum_t (d2src/dt2 * rec) instead of
    // zero-lag sum_t (src * rec).
    BM_GEO_RTM_FWI_GRAD = 1u << 1,

    // Eikonal: pin the 3x3x3 neighborhood of each source cell to exact local
    // Euclidean distance ||x - x_s|| * 0.5 * (s(x) + s(x_s)).
    BM_GEO_EIKONAL_INIT_NEIGHBORHOOD = 1u << 0,

    // Kirchhoff: disable obliquity and 3D geometric spreading factors (weight
    // equals aperture taper only).
    BM_GEO_KIRCHHOFF_NO_WEIGHTS = 1u << 0
};

// Per-call CPU threading / flags controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0).
typedef struct bm_geo_params {
    uint32_t threads;
    uint32_t flags;
} bm_geo_params;

// ---------------------------------------------------------------------------
// 1. 8th-Order 3D Acoustic Wave FDTD with CFS-CPML
// ---------------------------------------------------------------------------
// Discrete leapfrog step for shot s in [0, n_shots), step t in [0, n_steps):
//   u_next = 2 * u_curr - u_prev + dt^2 * vp^2 * Lap_cpml(u_curr)
//            + (dt^2 / (dx * dy * dz)) * src_wavelet[s, t] * delta(x, src[s])
// Outer grid faces satisfy zero Dirichlet conditions. When any pml_a > 0,
// requires 2 * pml_a + 2 <= n_a and vp_ref > 0.
typedef struct bm_geo_acoustic_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_steps;
    uint32_t n_shots;
    uint32_t n_rec;
    uint32_t pml_x;
    uint32_t pml_y;
    uint32_t pml_z;
    uint32_t flags;
    float dx;
    float dy;
    float dz;
    float dt;
    float vp_ref;
    float pml_r0;
    float pml_alpha_max;
    float pml_poly_m;
} bm_geo_acoustic_desc;

// ---------------------------------------------------------------------------
// 2. 3D Virieux Staggered-Grid Elastic Velocity-Stress FDTD
// ---------------------------------------------------------------------------
// 4th-order Levander staggered differences on (vx, vy, vz) and
// (sxx, syy, szz, sxy, sxz, syz). Requires lam >= 0, mu >= 0, buoy > 0, and
// lam + 2 * mu > 0 at every cell (mu == 0 gives the exact acoustic limit).
typedef struct bm_geo_elastic_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_steps;
    uint32_t n_rec;
    uint32_t pml_x;
    uint32_t pml_y;
    uint32_t pml_z;
    bm_geo_elastic_src src_kind;
    uint32_t src_x;
    uint32_t src_y;
    uint32_t src_z;
    uint32_t flags;
    float dx;
    float dy;
    float dz;
    float dt;
    float vp_ref;
    float pml_r0;
    float pml_alpha_max;
    float pml_poly_m;
} bm_geo_elastic_desc;

// ---------------------------------------------------------------------------
// 3. Reverse-Time Migration (RTM) & Adjoint-State FWI Imaging
// ---------------------------------------------------------------------------
// Forward propagation saves 4-cell face boundary strips around the interior
// [pml_x, nx - pml_x) x [pml_y, ny - pml_y) x [pml_z, nz - pml_z) when any
// pml > 0. Backward propagation injects rec_data scaled by dt^2 * vp^2 into
// the receiver adjoint wavefield and correlates with the time-reversed source
// wavefield.
typedef struct bm_geo_rtm_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_steps;
    uint32_t n_rec;
    uint32_t src_x;
    uint32_t src_y;
    uint32_t src_z;
    uint32_t pml_x;
    uint32_t pml_y;
    uint32_t pml_z;
    uint32_t flags;
    float dx;
    float dy;
    float dz;
    float dt;
    float illum_eps;
    float vp_ref;
    float pml_r0;
    float pml_alpha_max;
    float pml_poly_m;
} bm_geo_rtm_desc;

// ---------------------------------------------------------------------------
// 4. 3D Upwind Godunov Eikonal First-Arrival Travel-Time Solver
// ---------------------------------------------------------------------------
// Solves |grad T| = slowness (slowness > 0) with source cells pinned at
// src_t0 (>= 0, or 0 when src_t0 == NULL).
typedef struct bm_geo_eikonal_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_src;
    uint32_t max_iters;
    uint32_t flags;
    float dx;
    float dy;
    float dz;
    float tol;
} bm_geo_eikonal_desc;

// ---------------------------------------------------------------------------
// 5. 3D Kirchhoff Pre-Stack Depth Migration (PSDM)
// ---------------------------------------------------------------------------
// Diffraction-stack migration over image grid (ox + i*dx, oy + j*dy, oz + k*dz)
// from n_traces seismic traces of length n_samples starting at t0 with step dt.
typedef struct bm_geo_kirchhoff_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_traces;
    uint32_t n_samples;
    uint32_t n_tt_tables;
    bm_geo_tt_mode tt_mode;
    bm_geo_interp interp;
    uint32_t flags;
    float ox;
    float oy;
    float oz;
    float dx;
    float dy;
    float dz;
    float t0;
    float dt;
    float v_const;
    float r_min;
    float aperture_max;
    float aperture_taper;
} bm_geo_kirchhoff_desc;

// ---------------------------------------------------------------------------
// Optional diagnostics (pass NULL in hot GPU loops: non-NULL info waits on
// command-buffer timestamps instead of using the fast shared-event spin wait)
// ---------------------------------------------------------------------------

typedef struct bm_geo_acoustic_info {
    double max_abs_u;
    double l2_energy;
    double gpu_ns;
} bm_geo_acoustic_info;

typedef struct bm_geo_elastic_info {
    double max_abs_vel;
    double max_abs_stress;
    double l2_energy;
    double gpu_ns;
} bm_geo_elastic_info;

typedef struct bm_geo_rtm_info {
    double max_abs_image;
    double l2_image;
    double max_illum;
    double gpu_ns;
} bm_geo_rtm_info;

typedef struct bm_geo_eikonal_info {
    double max_time;
    double final_delta;
    uint32_t iterations;
    uint32_t converged;
    double gpu_ns;
} bm_geo_eikonal_info;

typedef struct bm_geo_kirchhoff_info {
    double max_abs_image;
    double l2_image;
    double gpu_ns;
} bm_geo_kirchhoff_info;

// ---------------------------------------------------------------------------
// Validators, Sizing, and Physics Helpers
// ---------------------------------------------------------------------------

bm_status bm_geo_params_check(const bm_geo_params *params);
bm_status bm_geo_acoustic_desc_check(const bm_geo_acoustic_desc *desc);
bm_status bm_geo_elastic_desc_check(const bm_geo_elastic_desc *desc);
bm_status bm_geo_rtm_desc_check(const bm_geo_rtm_desc *desc);
bm_status bm_geo_eikonal_desc_check(const bm_geo_eikonal_desc *desc);
bm_status bm_geo_kirchhoff_desc_check(const bm_geo_kirchhoff_desc *desc);

size_t bm_geo_acoustic_cpml_bytes(const bm_geo_acoustic_desc *desc);
size_t bm_geo_elastic_cpml_bytes(const bm_geo_elastic_desc *desc);
size_t bm_geo_rtm_boundary_bytes(const bm_geo_rtm_desc *desc);

float bm_geo_acoustic_cfl_dt(float dx, float dy, float dz, float vp_max);
float bm_geo_elastic_cfl_dt(float dx, float dy, float dz, float vp_max);
float bm_geo_ricker_sample(float t, float f0, float t0);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint outputs. Inputs and outputs
// must not overlap.
// ---------------------------------------------------------------------------

bm_status bm_cpu_geo_acoustic_fdtd_f32(const bm_geo_acoustic_desc *desc,
                                       const float *vp, float *u_prev_io,
                                       float *u_curr_io,
                                       const uint32_t *src_xyz,
                                       const float *src_wavelet,
                                       const uint32_t *rec_xyz,
                                       float *traces_out, float *cpml_state_io,
                                       const bm_geo_params *params,
                                       bm_geo_acoustic_info *info);

bm_status bm_cpu_geo_elastic_fdtd_f32(const bm_geo_elastic_desc *desc,
                                      const float *media, float *vel_io,
                                      float *stress_io,
                                      const float *src_wavelet,
                                      const uint32_t *rec_xyz,
                                      float *traces_out, float *cpml_state_io,
                                      const bm_geo_params *params,
                                      bm_geo_elastic_info *info);

bm_status bm_cpu_geo_rtm_f32(const bm_geo_rtm_desc *desc, const float *vp,
                             const float *src_wavelet, const uint32_t *rec_xyz,
                             const float *rec_data, float *image_out,
                             float *illum_out, const bm_geo_params *params,
                             bm_geo_rtm_info *info);

bm_status bm_cpu_geo_eikonal3d_f32(const bm_geo_eikonal_desc *desc,
                                   const float *slowness,
                                   const uint32_t *src_xyz,
                                   const float *src_t0, float *time_out,
                                   const bm_geo_params *params,
                                   bm_geo_eikonal_info *info);

bm_status bm_cpu_geo_kirchhoff_f32(const bm_geo_kirchhoff_desc *desc,
                                   const float *traces, const float *src_pos,
                                   const float *rec_pos, const float *v_rms,
                                   const float *tt_tables,
                                   const uint32_t *trace_tt_idx,
                                   float *image_out,
                                   const bm_geo_params *params,
                                   bm_geo_kirchhoff_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Seismology Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_geo bm_gpu_geo;

// Creates a thread-safe Metal GPU / whole-machine seismology engine.
// device and queue may each be NULL; when both are supplied, queue.device
// must equal device. Shaders compile at runtime under MTLMathModeSafe into a
// per-device cached MTLLibrary.
bm_status bm_gpu_geo_create(void *device, void *queue, bm_geo_mode mode,
                            bm_gpu_geo **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. Accepts NULL.
void bm_gpu_geo_free(bm_gpu_geo *ctx);

// Configures the GPU share for BM_GEO_HETERO: gpu_frac in (0.0f, 1.0f) pins
// the split fraction, gpu_frac == 0.0f restores adaptive per-shape calibration,
// and any non-finite or out-of-range value returns BM_ERR_ARG.
bm_status bm_gpu_geo_set_split(bm_gpu_geo *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets on every slot. Validate all bounds, overlaps, and threadgroup limits
// and acquire scratch before opening any compute encoder; recycle temporary
// scratch via a per-slot MTLSharedEvent pool with zero completion handlers.
//
// Exact documented output byte lengths (verified with 0xA5 guard canaries):
//   - acoustic_fdtd: u_prev, u_curr each n_shots * N * 4;
//                    traces_out (if n_rec > 0) n_shots * n_rec * n_steps * 4;
//                    cpml_state (opt, if pml > 0) bm_geo_acoustic_cpml_bytes
//   - elastic_fdtd:  vel 3 * N * 4; stress 6 * N * 4;
//                    traces_out (if n_rec > 0) 3 * n_rec * n_steps * 4;
//                    cpml_state (opt, if pml > 0) bm_geo_elastic_cpml_bytes
//   - rtm:           image_out N * 4; illum_out (opt) N * 4
//   - eikonal3d:     time_out N * 4
//   - kirchhoff:     image_out N * 4
//   - summary (opt, every op): 16 bytes (4 floats; [3] = 0 OK, 1 NF, 2 RANGE)

bm_status bm_gpu_geo_acoustic_fdtd_f32_encode(
    bm_gpu_geo *ctx, void *cb, const bm_geo_acoustic_desc *desc, void *vp_buf,
    size_t vp_off, void *u_prev_buf, size_t u_prev_off, void *u_curr_buf,
    size_t u_curr_off, void *src_xyz_buf, size_t src_xyz_off,
    void *src_wavelet_buf, size_t src_wavelet_off, void *rec_xyz_buf,
    size_t rec_xyz_off, void *traces_out_buf, size_t traces_out_off,
    void *cpml_state_buf, size_t cpml_state_off, void *summary_buf,
    size_t summary_off, const bm_geo_params *params);

bm_status bm_gpu_geo_elastic_fdtd_f32_encode(
    bm_gpu_geo *ctx, void *cb, const bm_geo_elastic_desc *desc,
    void *media_buf, size_t media_off, void *vel_buf, size_t vel_off,
    void *stress_buf, size_t stress_off, void *src_wavelet_buf,
    size_t src_wavelet_off, void *rec_xyz_buf, size_t rec_xyz_off,
    void *traces_out_buf, size_t traces_out_off, void *cpml_state_buf,
    size_t cpml_state_off, void *summary_buf, size_t summary_off,
    const bm_geo_params *params);

bm_status bm_gpu_geo_rtm_f32_encode(
    bm_gpu_geo *ctx, void *cb, const bm_geo_rtm_desc *desc, void *vp_buf,
    size_t vp_off, void *src_wavelet_buf, size_t src_wavelet_off,
    void *rec_xyz_buf, size_t rec_xyz_off, void *rec_data_buf,
    size_t rec_data_off, void *image_out_buf, size_t image_out_off,
    void *illum_out_buf, size_t illum_out_off, void *summary_buf,
    size_t summary_off, const bm_geo_params *params);

bm_status bm_gpu_geo_eikonal3d_f32_encode(
    bm_gpu_geo *ctx, void *cb, const bm_geo_eikonal_desc *desc,
    void *slowness_buf, size_t slowness_off, void *src_xyz_buf,
    size_t src_xyz_off, void *src_t0_buf, size_t src_t0_off,
    void *time_out_buf, size_t time_out_off, void *summary_buf,
    size_t summary_off, const bm_geo_params *params);

bm_status bm_gpu_geo_kirchhoff_f32_encode(
    bm_gpu_geo *ctx, void *cb, const bm_geo_kirchhoff_desc *desc,
    void *traces_buf, size_t traces_off, void *src_pos_buf, size_t src_pos_off,
    void *rec_pos_buf, size_t rec_pos_off, void *v_rms_buf, size_t v_rms_off,
    void *tt_tables_buf, size_t tt_tables_off, void *trace_tt_idx_buf,
    size_t trace_tt_idx_off, void *image_out_buf, size_t image_out_off,
    void *summary_buf, size_t summary_off, const bm_geo_params *params);

// Synchronous operations honoring ctx's configured bm_geo_mode. Strictly
// reject MTLStorageModePrivate on every active buffer slot under BM_GEO_CPU
// and BM_GEO_HETERO with BM_ERR_ARG; accept MTLStorageModePrivate cleanly
// under BM_GEO_GPU and BM_GEO_AUTO at every grid size. Thread-safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_geo_acoustic_fdtd_f32(
    bm_gpu_geo *ctx, const bm_geo_acoustic_desc *desc, void *vp_buf,
    void *u_prev_buf, void *u_curr_buf, void *src_xyz_buf,
    void *src_wavelet_buf, void *rec_xyz_buf, void *traces_out_buf,
    void *cpml_state_buf, const bm_geo_params *params,
    bm_geo_acoustic_info *info);

bm_status bm_gpu_geo_elastic_fdtd_f32(
    bm_gpu_geo *ctx, const bm_geo_elastic_desc *desc, void *media_buf,
    void *vel_buf, void *stress_buf, void *src_wavelet_buf, void *rec_xyz_buf,
    void *traces_out_buf, void *cpml_state_buf, const bm_geo_params *params,
    bm_geo_elastic_info *info);

bm_status bm_gpu_geo_rtm_f32(bm_gpu_geo *ctx, const bm_geo_rtm_desc *desc,
                             void *vp_buf, void *src_wavelet_buf,
                             void *rec_xyz_buf, void *rec_data_buf,
                             void *image_out_buf, void *illum_out_buf,
                             const bm_geo_params *params,
                             bm_geo_rtm_info *info);

bm_status bm_gpu_geo_eikonal3d_f32(bm_gpu_geo *ctx,
                                   const bm_geo_eikonal_desc *desc,
                                   void *slowness_buf, void *src_xyz_buf,
                                   void *src_t0_buf, void *time_out_buf,
                                   const bm_geo_params *params,
                                   bm_geo_eikonal_info *info);

bm_status bm_gpu_geo_kirchhoff_f32(
    bm_gpu_geo *ctx, const bm_geo_kirchhoff_desc *desc, void *traces_buf,
    void *src_pos_buf, void *rec_pos_buf, void *v_rms_buf, void *tt_tables_buf,
    void *trace_tt_idx_buf, void *image_out_buf, const bm_geo_params *params,
    bm_geo_kirchhoff_info *info);

#ifdef __cplusplus
}
#endif

#endif
