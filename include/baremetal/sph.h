// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SPH_H
#define BAREMETAL_SPH_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Smoothed Particle Hydrodynamics (WCSPH and
// Divergence-Free DFSPH) Free-Surface Fluid Engine across 10-core pure
// normal-mode ARM64 NEON CPU, runtime-compiled Metal GPU (MTLMathModeSafe),
// and zero-copy unified-memory concurrent GPU + CPU execution (zero Apple
// compute framework dependencies):
//   1. Deterministic 3D Spatial Uniform-Grid Hash & Z-Order Morton Particle
//      Reordering: computes 30-bit Z-order Morton keys (up to 1024^3 cells),
//      stably radix-sorts particles by Morton key, builds exact O(1) cell
//      [start, end) ranges, and reorders particle attributes (pos_mass, vel,
//      orig_id) for cache-coherent 27-neighbor traversal.
//   2. Exact 3D Wendland-C2 and Cubic B-Spline Kernel Density (compact support
//      radius h, q = r / h in [0, 1]) & Tait Equation-of-State Pressure.
//   3. Symmetric Monaghan Pressure Gradient, Exact Antisymmetric Morris
//      Laminar Viscosity, Monaghan Artificial Viscosity, and Optional Akinci
//      Cohesion + Curvature Surface Tension Forces (exact pairwise Newton
//      3rd-law momentum conservation).
//   4. Single-Command-Buffer Multi-Substep Weakly Compressible SPH (WCSPH)
//      Symplectic Euler Dam-Break / Tank Integrator with box, solid sphere,
//      and half-space plane boundary collisions.
//   5. Single-Command-Buffer Divergence-Free Incompressible SPH (DFSPH,
//      Bender & Koschier) Pressure Solver computing exact stiffness factors
//      alpha_i and solving constant-density (rho* <= rho_0) and
//      divergence-free (D rho / Dt = 0) Jacobi projections with GPU
//      indirect-dispatch early termination.
//   6. Whole-Machine Fixed-Radius 3D SPH Neighbor Interpolation, Shepard
//      Normalization, and Monaghan XSPH Multi-Channel Smoothing across
//      128B cache-line-disjoint GPU + CPU boundaries.
//
// Buffer & composable Metal _encode conventions:
//   - pos_mass arrays store 4 float32 values per particle: {x, y, z, mass}
//     (16 bytes per particle).
//   - vel and acc arrays store 4 float32 values per particle: {x, y, z, 0}
//     (16 bytes per particle).
//   - cell_ranges arrays store 2 uint32_t values per cell: {start, end}
//     indexed by linear cell id cid = (cz * ny + cy) * nx + cx
//     (8 * nx * ny * nz bytes total). Empty cells satisfy start == end == 0.
//   - All float and uint32_t buffer byte offsets passed to _encode APIs must
//     be 4-byte aligned (off4 = 4u is supported on every buffer slot).
//   - Every _encode API accepts an optional summary_buf (16 bytes, 4 floats)
//     reporting distinct status codes in summary_out[3]:
//       0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.

#define BM_SPH_MAX_THREADS 16u
#define BM_SPH_SUMMARY_FLOATS 4u
#define BM_SPH_MAX_GRID_AXIS 1024u
#define BM_SPH_MAX_CELLS (1u << 24)
#define BM_SPH_MAX_SUBSTEPS 256u
#define BM_SPH_MAX_DFSPH_ITERS 256u
#define BM_SPH_MAX_QUERY_CHANNELS 1024u

// Operation flag bits (validated per operation; unknown bits return BM_ERR_ARG).
#define BM_SPH_FLAG_ALLOW_NEG_PRESSURE (1u << 0)
#define BM_SPH_FLAG_KEEP_SORTED (1u << 1)
#define BM_SPH_FLAG_DFSPH_FIXED_ITERS (1u << 2)

// Execution placement for bm_gpu_sph.
typedef enum bm_sph_mode {
    BM_SPH_AUTO = 0,
    BM_SPH_GPU = 1,
    BM_SPH_CPU = 2,
    BM_SPH_HETERO = 3
} bm_sph_mode;

// 3D compact-support smoothing kernel on q = r / h in [0, 1].
//   BM_SPH_KERNEL_WENDLAND_C2:  W(r,h) = (21 / (2*pi*h^3)) (1-q)^4 (4q + 1)
//   BM_SPH_KERNEL_CUBIC_SPLINE: W(r,h) = (8 / (pi*h^3)) * {6(q^3-q^2)+1 for
//                               q <= 0.5; 2(1-q)^3 for 0.5 < q <= 1}
typedef enum bm_sph_kernel {
    BM_SPH_KERNEL_WENDLAND_C2 = 0,
    BM_SPH_KERNEL_CUBIC_SPLINE = 1
} bm_sph_kernel;

// Fixed-radius multi-channel SPH neighbor interpolation / smoothing mode.
//   BM_SPH_QUERY_INTERP:  out[i] = sum_j (m_j / rho_j) W_ij attr[j]
//   BM_SPH_QUERY_SHEPARD: out[i] = (sum_j (m_j / rho_j) W_ij attr[j]) /
//                                  (sum_j (m_j / rho_j) W_ij)
//   BM_SPH_QUERY_XSPH:    out[i] = attr[i] + xsph_eps * sum_{j != i}
//                                  (2 m_j / (rho_i + rho_j)) W_ij (attr[j]-attr[i])
typedef enum bm_sph_query_mode {
    BM_SPH_QUERY_INTERP = 0,
    BM_SPH_QUERY_SHEPARD = 1,
    BM_SPH_QUERY_XSPH = 2
} bm_sph_query_mode;

// 3D uniform spatial grid geometry. Cell size must be >= h for exact 100%
// recall across the 27-cell stencil. Passing cell_size == 0.0f in density,
// forces, step, or query parameters selects cell_size = h automatically.
typedef struct bm_sph_grid_desc {
    float origin_x;
    float origin_y;
    float origin_z;
    float cell_size;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
} bm_sph_grid_desc;

// Domain collision geometry for WCSPH and DFSPH integrators.
//   - Axis-aligned tank box [min, max] with restitution in [0, 1] and
//     tangential wall_friction in [0, 1].
//   - Optional solid sphere obstacle (active when sphere_radius > 0.0f).
//   - Optional half-space plane n . x + plane_d >= 0 (active when
//     plane_nx^2 + plane_ny^2 + plane_nz^2 > 0.0f).
typedef struct bm_sph_bounds {
    float min_x;
    float min_y;
    float min_z;
    float max_x;
    float max_y;
    float max_z;
    float restitution;
    float wall_friction;
    float sphere_x;
    float sphere_y;
    float sphere_z;
    float sphere_radius;
    float plane_nx;
    float plane_ny;
    float plane_nz;
    float plane_d;
} bm_sph_bounds;

// 1. Spatial uniform-grid Morton hash, radix sort, and attribute reorder.
typedef struct bm_sph_build_grid_params {
    uint32_t n;
    bm_sph_grid_desc grid;
    uint32_t threads;
    uint32_t flags;
} bm_sph_build_grid_params;

// 2. 27-neighbor SPH density and Tait EOS pressure parameters.
typedef struct bm_sph_density_params {
    uint32_t n;
    bm_sph_grid_desc grid;
    bm_sph_kernel kernel;
    float h;
    float rest_density;
    float sound_speed;
    float gamma; // >= 1.0f; 0.0f selects default 7.0f
    uint32_t threads;
    uint32_t flags; // 0 or BM_SPH_FLAG_ALLOW_NEG_PRESSURE
} bm_sph_density_params;

// 3. 27-neighbor symmetric pressure, viscosity, and Akinci surface tension.
typedef struct bm_sph_forces_params {
    uint32_t n;
    bm_sph_grid_desc grid;
    bm_sph_kernel kernel;
    float h;
    float rest_density;
    float sound_speed;
    float viscosity;       // symmetric Morris kinematic viscosity >= 0
    float alpha_visc;      // Monaghan artificial viscosity >= 0
    float surface_tension; // Akinci cohesion/curvature >= 0
    float gx;
    float gy;
    float gz;
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_sph_forces_params;

// 4. Multi-substep WCSPH symplectic integrator parameters.
typedef struct bm_sph_wcsph_params {
    uint32_t n;
    uint32_t n_substeps; // 1 .. BM_SPH_MAX_SUBSTEPS
    bm_sph_grid_desc grid;
    bm_sph_bounds bounds;
    bm_sph_kernel kernel;
    float h;
    float dt;
    float rest_density;
    float sound_speed;
    float gamma; // >= 1.0f; 0.0f -> 7.0f
    float viscosity;
    float alpha_visc;
    float surface_tension;
    float gx;
    float gy;
    float gz;
    uint32_t threads;
    uint32_t flags; // ALLOW_NEG_PRESSURE | KEEP_SORTED
} bm_sph_wcsph_params;

// 5. Multi-substep DFSPH incompressible fluid solver parameters.
typedef struct bm_sph_dfsph_params {
    uint32_t n;
    uint32_t n_substeps; // 1 .. BM_SPH_MAX_SUBSTEPS
    bm_sph_grid_desc grid;
    bm_sph_bounds bounds;
    bm_sph_kernel kernel;
    float h;
    float dt;
    float rest_density;
    float viscosity;
    float surface_tension;
    float gx;
    float gy;
    float gz;
    float omega;             // Jacobi relaxation in (0, 1]; 0.0f -> 0.5f
    float eta_density;       // max relative compression tol; 0.0f -> 1e-3f
    float eta_div;           // max relative divergence tol; 0.0f -> 1e-3f
    uint32_t max_dens_iters; // 0 -> 20u; max BM_SPH_MAX_DFSPH_ITERS
    uint32_t max_div_iters;  // 0 -> 15u; max BM_SPH_MAX_DFSPH_ITERS
    uint32_t threads;
    uint32_t flags; // KEEP_SORTED | DFSPH_FIXED_ITERS
} bm_sph_dfsph_params;

// 6. Fixed-radius multi-channel SPH neighbor interpolation / XSPH smoothing.
typedef struct bm_sph_query_params {
    uint32_t n;
    uint32_t n_channels; // K in [1, BM_SPH_MAX_QUERY_CHANNELS]
    bm_sph_grid_desc grid;
    bm_sph_kernel kernel;
    bm_sph_query_mode mode;
    float h;
    float xsph_eps; // used in BM_SPH_QUERY_XSPH; finite in [0, 1]
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_sph_query_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep steady-state MTLSharedEvent spin-wait without GPU
// timestamp readback.
typedef struct bm_sph_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t dens_iters;
    uint32_t div_iters;
    int dens_converged;
    int div_converged;
    double max_dens_err;
    double max_div_err;
    double gpu_ns;
} bm_sph_info;

// ---------------------------------------------------------------------------
// Pure Helpers & Parameter Validators
// ---------------------------------------------------------------------------

uint32_t bm_sph_morton3d_encode(uint32_t x, uint32_t y, uint32_t z);
void bm_sph_morton3d_decode(uint32_t code, uint32_t *x, uint32_t *y,
                            uint32_t *z);

float bm_sph_kernel_w_f32(float r, float h, bm_sph_kernel kernel);
float bm_sph_kernel_dw_dr_over_r_f32(float r, float h, bm_sph_kernel kernel);

bm_status bm_sph_grid_desc_check(const bm_sph_grid_desc *grid);
bm_status bm_sph_bounds_check(const bm_sph_bounds *bounds);
bm_status bm_sph_build_grid_params_check(const bm_sph_build_grid_params *p);
bm_status bm_sph_density_params_check(const bm_sph_density_params *p);
bm_status bm_sph_forces_params_check(const bm_sph_forces_params *p);
bm_status bm_sph_wcsph_params_check(const bm_sph_wcsph_params *p);
bm_status bm_sph_dfsph_params_check(const bm_sph_dfsph_params *p);
bm_status bm_sph_query_params_check(const bm_sph_query_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_sph_build_grid_f32(const float *pos_mass_in,
                                    const float *vel_in,
                                    const uint32_t *orig_id_in,
                                    float *pos_mass_out, float *vel_out,
                                    uint32_t *orig_id_out,
                                    uint32_t *cell_ranges_out,
                                    const bm_sph_build_grid_params *params,
                                    bm_sph_info *info);

bm_status bm_cpu_sph_density_pressure_f32(
    const float *pos_mass, const uint32_t *cell_ranges, float *rho_out,
    float *pressure_out, const bm_sph_density_params *params,
    bm_sph_info *info);

bm_status bm_cpu_sph_forces_f32(const float *pos_mass, const float *vel,
                                const float *rho, const float *pressure,
                                const uint32_t *cell_ranges, float *acc_out,
                                const bm_sph_forces_params *params,
                                bm_sph_info *info);

bm_status bm_cpu_sph_wcsph_step_f32(const float *pos_mass_in,
                                    const float *vel_in, float *pos_mass_out,
                                    float *vel_out, float *rho_out,
                                    uint32_t *orig_id_out,
                                    const bm_sph_wcsph_params *params,
                                    bm_sph_info *info);

bm_status bm_cpu_sph_dfsph_step_f32(const float *pos_mass_in,
                                    const float *vel_in, float *pos_mass_out,
                                    float *vel_out, float *rho_out,
                                    uint32_t *orig_id_out,
                                    const bm_sph_dfsph_params *params,
                                    bm_sph_info *info);

bm_status bm_cpu_sph_neighbor_query_f32(
    const float *pos_mass, const float *rho, const float *attr_in,
    const uint32_t *cell_ranges, float *attr_out, uint32_t *neighbor_count_out,
    const bm_sph_query_params *params, bm_sph_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) SPH Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_sph bm_gpu_sph;

bm_status bm_gpu_sph_create(void *device, void *queue, bm_sph_mode mode,
                            bm_gpu_sph **out, char *message,
                            size_t message_size);
void bm_gpu_sph_free(bm_gpu_sph *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_SPH_HETERO splits, or restores
// adaptive shape-keyed calibration when gpu_frac == 0.0f.
bm_status bm_gpu_sph_set_split(bm_gpu_sph *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off4 = 4u supported on every buffer slot). Pre-allocate ALL
// scratch and validate ALL bounds, full M x M and M x N overlaps, and exact
// PSO threadgroup limits BEFORE opening any compute encoder on cb. Recycle
// scratch via a per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - build_grid_f32_encode:       pos_mass_out (N * 16 B),
//                                  optional vel_out (N * 16 B),
//                                  orig_id_out (N * 4 B),
//                                  cell_ranges_out (nx * ny * nz * 8 B),
//                                  optional summary (16 B)
//   - density_pressure_f32_encode: rho_out (N * 4 B),
//                                  optional pressure_out (N * 4 B),
//                                  optional summary (16 B)
//   - forces_f32_encode:           acc_out (N * 16 B),
//                                  optional summary (16 B)
//   - wcsph_step_f32_encode:       pos_mass_out (N * 16 B),
//                                  vel_out (N * 16 B),
//                                  optional rho_out (N * 4 B),
//                                  optional orig_id_out (N * 4 B),
//                                  optional summary (16 B)
//   - dfsph_step_f32_encode:       pos_mass_out (N * 16 B),
//                                  vel_out (N * 16 B),
//                                  optional rho_out (N * 4 B),
//                                  optional orig_id_out (N * 4 B),
//                                  optional summary (16 B)
//   - neighbor_query_f32_encode:   attr_out (N * K * 4 B),
//                                  optional neighbor_count_out (N * 4 B),
//                                  optional summary (16 B)

bm_status bm_gpu_sph_build_grid_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_in_buf, size_t pos_mass_in_off,
    void *vel_in_buf, size_t vel_in_off, void *orig_id_in_buf,
    size_t orig_id_in_off, void *pos_mass_out_buf, size_t pos_mass_out_off,
    void *vel_out_buf, size_t vel_out_off, void *orig_id_out_buf,
    size_t orig_id_out_off, void *cell_ranges_out_buf,
    size_t cell_ranges_out_off, void *summary_buf, size_t summary_off,
    const bm_sph_build_grid_params *params);

bm_status bm_gpu_sph_density_pressure_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_buf, size_t pos_mass_off,
    void *cell_ranges_buf, size_t cell_ranges_off, void *rho_out_buf,
    size_t rho_out_off, void *pressure_out_buf, size_t pressure_out_off,
    void *summary_buf, size_t summary_off, const bm_sph_density_params *params);

bm_status bm_gpu_sph_forces_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_buf, size_t pos_mass_off,
    void *vel_buf, size_t vel_off, void *rho_buf, size_t rho_off,
    void *pressure_buf, size_t pressure_off, void *cell_ranges_buf,
    size_t cell_ranges_off, void *acc_out_buf, size_t acc_out_off,
    void *summary_buf, size_t summary_off, const bm_sph_forces_params *params);

bm_status bm_gpu_sph_wcsph_step_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_in_buf, size_t pos_mass_in_off,
    void *vel_in_buf, size_t vel_in_off, void *pos_mass_out_buf,
    size_t pos_mass_out_off, void *vel_out_buf, size_t vel_out_off,
    void *rho_out_buf, size_t rho_out_off, void *orig_id_out_buf,
    size_t orig_id_out_off, void *summary_buf, size_t summary_off,
    const bm_sph_wcsph_params *params);

bm_status bm_gpu_sph_dfsph_step_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_in_buf, size_t pos_mass_in_off,
    void *vel_in_buf, size_t vel_in_off, void *pos_mass_out_buf,
    size_t pos_mass_out_off, void *vel_out_buf, size_t vel_out_off,
    void *rho_out_buf, size_t rho_out_off, void *orig_id_out_buf,
    size_t orig_id_out_off, void *summary_buf, size_t summary_off,
    const bm_sph_dfsph_params *params);

bm_status bm_gpu_sph_neighbor_query_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_buf, size_t pos_mass_off,
    void *rho_buf, size_t rho_off, void *attr_in_buf, size_t attr_in_off,
    void *cell_ranges_buf, size_t cell_ranges_off, void *attr_out_buf,
    size_t attr_out_off, void *neighbor_count_out_buf,
    size_t neighbor_count_out_off, void *summary_buf, size_t summary_off,
    const bm_sph_query_params *params);

// Synchronous operations honoring ctx's configured bm_sph_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_SPH_CPU and BM_SPH_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_SPH_GPU and BM_SPH_AUTO (including
// minimal 1-particle edge cases). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_sph_build_grid_f32(bm_gpu_sph *ctx, void *pos_mass_in_buf,
                                    void *vel_in_buf, void *orig_id_in_buf,
                                    void *pos_mass_out_buf, void *vel_out_buf,
                                    void *orig_id_out_buf,
                                    void *cell_ranges_out_buf,
                                    const bm_sph_build_grid_params *params,
                                    bm_sph_info *info);

bm_status bm_gpu_sph_density_pressure_f32(bm_gpu_sph *ctx, void *pos_mass_buf,
                                          void *cell_ranges_buf,
                                          void *rho_out_buf,
                                          void *pressure_out_buf,
                                          const bm_sph_density_params *params,
                                          bm_sph_info *info);

bm_status bm_gpu_sph_forces_f32(bm_gpu_sph *ctx, void *pos_mass_buf,
                                void *vel_buf, void *rho_buf,
                                void *pressure_buf, void *cell_ranges_buf,
                                void *acc_out_buf,
                                const bm_sph_forces_params *params,
                                bm_sph_info *info);

bm_status bm_gpu_sph_wcsph_step_f32(bm_gpu_sph *ctx, void *pos_mass_in_buf,
                                    void *vel_in_buf, void *pos_mass_out_buf,
                                    void *vel_out_buf, void *rho_out_buf,
                                    void *orig_id_out_buf,
                                    const bm_sph_wcsph_params *params,
                                    bm_sph_info *info);

bm_status bm_gpu_sph_dfsph_step_f32(bm_gpu_sph *ctx, void *pos_mass_in_buf,
                                    void *vel_in_buf, void *pos_mass_out_buf,
                                    void *vel_out_buf, void *rho_out_buf,
                                    void *orig_id_out_buf,
                                    const bm_sph_dfsph_params *params,
                                    bm_sph_info *info);

bm_status bm_gpu_sph_neighbor_query_f32(bm_gpu_sph *ctx, void *pos_mass_buf,
                                        void *rho_buf, void *attr_in_buf,
                                        void *cell_ranges_buf,
                                        void *attr_out_buf,
                                        void *neighbor_count_out_buf,
                                        const bm_sph_query_params *params,
                                        bm_sph_info *info);

#ifdef __cplusplus
}
#endif

#endif
