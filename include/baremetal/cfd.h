// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CFD_H
#define BAREMETAL_CFD_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal 3D Computational Fluid Dynamics (CFD) engine across
// 10-core normal-mode ARM64 NEON CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and unified-memory whole-machine execution:
//   1. 3D D3Q19 Lattice-Boltzmann BGK fused pull-collide-stream (SoA 19 x N),
//      periodic boundaries, half-way bounce-back on solid obstacles, and
//      constant body force (fx, fy, fz) with multi-step ping-pong.
//   2. 3D Semi-Lagrangian and bounded MacCormack second-order advection on
//      scalar (C = 1) and 3D velocity (C = 3, SoA) fields.
//   3. 3D Geometric Multigrid V-Cycle 7-point pressure Poisson solver with
//      Red-Black Gauss-Seidel smoothing, cell-centered full-weighting
//      restriction, exact coarse solve, and trilinear prolongation.
//   4. 3D Incompressible Navier-Stokes Chorin projection (central-difference
//      divergence, pressure-gradient projection, and single-CB full step with
//      optional implicit viscous diffusion).
//
// Indexing convention across all 3D fields:
//   N_cells = nx * ny * nz
//   idx(x, y, z) = (z * ny + y) * nx + x    (x fastest, z outermost)
// Multi-plane SoA layouts:
//   - D3Q19 populations f:  [19, nz, ny, nx] float32 (plane q at q * N_cells)
//   - 3D velocity u:        [ 3, nz, ny, nx] float32 (ux, uy, uz planes)
//   - Scalar fields (rho, p, rhs, div): [nz, ny, nx] float32
//   - Obstacle mask solid:  [nz, ny, nx] uint8_t (0 = fluid, non-zero = solid)
//
// D3Q19 discrete velocities c_q = (cx, cy, cz), weights w_q, opposites opp_q:
//    0: ( 0, 0, 0) w=1/3  opp= 0
//    1: (+1, 0, 0) w=1/18 opp= 2    2: (-1, 0, 0) w=1/18 opp= 1
//    3: ( 0,+1, 0) w=1/18 opp= 4    4: ( 0,-1, 0) w=1/18 opp= 3
//    5: ( 0, 0,+1) w=1/18 opp= 6    6: ( 0, 0,-1) w=1/18 opp= 5
//    7: (+1,+1, 0) w=1/36 opp= 8    8: (-1,-1, 0) w=1/36 opp= 7
//    9: (+1,-1, 0) w=1/36 opp=10   10: (-1,+1, 0) w=1/36 opp= 9
//   11: (+1, 0,+1) w=1/36 opp=12   12: (-1, 0,-1) w=1/36 opp=11
//   13: (+1, 0,-1) w=1/36 opp=14   14: (-1, 0,+1) w=1/36 opp=13
//   15: ( 0,+1,+1) w=1/36 opp=16   16: ( 0,-1,-1) w=1/36 opp=15
//   17: ( 0,+1,-1) w=1/36 opp=18   18: ( 0,-1,+1) w=1/36 opp=17

#define BM_CFD_MAX_THREADS 16u
#define BM_CFD_LBM_Q 19u
#define BM_CFD_MG_MAX_LEVELS 10u

// Execution placement for bm_gpu_cfd.
typedef enum bm_cfd_mode {
    BM_CFD_AUTO = 0,
    BM_CFD_GPU = 1,
    BM_CFD_CPU = 2,
    BM_CFD_HETERO = 3
} bm_cfd_mode;

// Domain boundary condition for advection, Poisson, divergence, and NS.
typedef enum bm_cfd_bc {
    BM_CFD_BC_DIRICHLET = 0, // zero outside [0, N)
    BM_CFD_BC_NEUMANN = 1,   // zero-gradient / zero-flux clamp to [0, N - 1]
    BM_CFD_BC_PERIODIC = 2   // toroidal modulo wrap into [0, N)
} bm_cfd_bc;

// Advection scheme.
typedef enum bm_cfd_advect_method {
    BM_CFD_ADVECT_SEMI_LAGRANGIAN = 0,
    BM_CFD_ADVECT_MACCORMACK = 1
} bm_cfd_advect_method;

// Per-call CPU threading / flags controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0). threads > BM_CFD_MAX_THREADS
// returns BM_ERR_RANGE.
typedef struct bm_cfd_params {
    uint32_t threads;
    uint32_t flags;
} bm_cfd_params;

// Optional diagnostics populated by synchronous bm_gpu_cfd_* calls when
// info != NULL. Pass NULL on hot GPU paths to keep steady-state shared-event
// spin waits without timestamp readbacks.
typedef struct bm_cfd_info {
    double gpu_ns;
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_cfd_info;

// ---------------------------------------------------------------------------
// 1. 3D D3Q19 Lattice-Boltzmann BGK Descriptor
// ---------------------------------------------------------------------------
// Relaxation rate omega = 1 / tau must satisfy 0.0f < omega < 2.0f.
// Equilibrium: f_q^eq(rho, u) = w_q * rho * (1 + 3*(c_q.u) + 4.5*(c_q.u)^2 -
// 1.5*|u|^2). Body force term: 3 * w_q * (c_q . (fx, fy, fz)).
// Multi-step ping-pong: n_steps >= 1 alternates f_a -> f_b -> f_a -> ...;
// final populations live in f_b when n_steps is odd and in f_a when even.

typedef struct bm_cfd_lbm_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_steps;
    float omega;
    float fx;
    float fy;
    float fz;
} bm_cfd_lbm_desc;

// ---------------------------------------------------------------------------
// 2. 3D Semi-Lagrangian / MacCormack Advection Descriptor
// ---------------------------------------------------------------------------
// Backtraces p = (x, y, z) - (dt / h) * u(x, y, z) with trilinear
// interpolation. channels must be 1 (scalar) or 3 (3D velocity SoA).

typedef struct bm_cfd_advect_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t channels;
    float dt;
    float h;
    bm_cfd_advect_method method;
    bm_cfd_bc bc;
} bm_cfd_advect_desc;

// ---------------------------------------------------------------------------
// 3. 3D Geometric Multigrid V-Cycle Pressure Poisson Descriptor
// ---------------------------------------------------------------------------
// Solves (-Delta_h p)(x, y, z) = (6*p - sum_6_neighbors) / h^2 = rhs(x, y, z)
// via n_vcycles >= 1 Geometric Multigrid V-cycles. Coarsens by 2x per axis
// while all three dimensions remain even and >= 8 (producing levels down to
// >= 4 per axis), falling back cleanly to exact RBGS at the coarsest level.

typedef struct bm_cfd_poisson_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    float h;
    bm_cfd_bc bc;
    uint32_t n_vcycles;
    uint32_t nu_pre;
    uint32_t nu_post;
    uint32_t coarse_iters;
} bm_cfd_poisson_desc;

// ---------------------------------------------------------------------------
// 4. 3D Divergence, Pressure-Gradient Projection, & Full Navier-Stokes Step
// ---------------------------------------------------------------------------
// Divergence: div_out = (scale / (2*h)) * ((ux[x+1]-ux[x-1]) +
//             (uy[y+1]-uy[y-1]) + (uz[z+1]-uz[z-1])).
// Project:    u_out = u_in - (scale / (2*h)) * grad_central(p), where scale
//             is the timestep dt.
// Full NS step: advect(u) -> optional implicit viscous diffusion (when nu > 0
//               and diffuse_iters > 0) -> divergence (-1/dt) -> Multigrid
//               Poisson V-cycles -> project (dt).

typedef struct bm_cfd_proj_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    float h;
    float scale;
    bm_cfd_bc bc;
} bm_cfd_proj_desc;

typedef struct bm_cfd_ns_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    float dt;
    float h;
    float nu;
    uint32_t diffuse_iters;
    bm_cfd_advect_method advect_method;
    bm_cfd_bc bc;
    uint32_t n_vcycles;
    uint32_t nu_pre;
    uint32_t nu_post;
    uint32_t coarse_iters;
    uint32_t warm_start;
} bm_cfd_ns_desc;

// Pure descriptor, sizing, and hierarchy helpers.
bm_status bm_cfd_params_check(const bm_cfd_params *params);
bm_status bm_cfd_lbm_desc_check(const bm_cfd_lbm_desc *desc);
bm_status bm_cfd_advect_desc_check(const bm_cfd_advect_desc *desc);
bm_status bm_cfd_poisson_desc_check(const bm_cfd_poisson_desc *desc);
bm_status bm_cfd_proj_desc_check(const bm_cfd_proj_desc *desc);
bm_status bm_cfd_ns_desc_check(const bm_cfd_ns_desc *desc);
size_t bm_cfd_lbm_pop_bytes(const bm_cfd_lbm_desc *desc);
size_t bm_cfd_field_bytes(uint32_t nx, uint32_t ny, uint32_t nz,
                          uint32_t channels);
uint32_t bm_cfd_mg_level_count(uint32_t nx, uint32_t ny, uint32_t nz);
int bm_cfd_lbm_result_is_b(uint32_t n_steps);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Safe for concurrent callers sharing no mutable output ranges.
// ---------------------------------------------------------------------------

// Initializes D3Q19 populations f_out[19 * N] to Maxwell-Boltzmann equilibrium
// for rho[N] and u[3 * N] on fluid cells, and 0.0f on solid cells. solid may
// be NULL (all fluid).
bm_status bm_cpu_cfd_lbm_d3q19_init_f32(const bm_cfd_lbm_desc *desc,
                                        const float *rho, const float *u,
                                        const uint8_t *solid, float *f_out,
                                        const bm_cfd_params *params);

// Advances D3Q19 populations by desc->n_steps ping-pong pull-collide-stream
// iterations between disjoint f_a[19 * N] and f_b[19 * N]. Final populations
// reside in f_b when n_steps is odd and in f_a when n_steps is even. When
// n_steps == 1, f_a is read-only. solid may be NULL (all fluid).
bm_status bm_cpu_cfd_lbm_d3q19_step_f32(const bm_cfd_lbm_desc *desc, float *f_a,
                                        float *f_b, const uint8_t *solid,
                                        const bm_cfd_params *params);

// Computes macroscopic density rho_out[N] and velocity u_out[3 * N] from
// populations f[19 * N]. Solid cells receive rho = 0.0f and u = (0, 0, 0).
// solid may be NULL (all fluid).
bm_status bm_cpu_cfd_lbm_d3q19_macro_f32(const bm_cfd_lbm_desc *desc,
                                         const float *f, const uint8_t *solid,
                                         float *rho_out, float *u_out,
                                         const bm_cfd_params *params);

// 3D Semi-Lagrangian or bounded MacCormack advection of phi_in[C * N] by
// velocity u[3 * N] into phi_out[C * N]. phi_in may alias u (when C == 3),
// while phi_out must be disjoint from both phi_in and u.
bm_status bm_cpu_cfd_advect_f32(const bm_cfd_advect_desc *desc,
                                const float *phi_in, const float *u,
                                float *phi_out, const bm_cfd_params *params);

// 3D Geometric Multigrid V-Cycle solver refining p_io[N] for -Delta_h p = rhs.
// p_io and rhs must be disjoint.
bm_status bm_cpu_cfd_poisson_mg_f32(const bm_cfd_poisson_desc *desc,
                                    const float *rhs, float *p_io,
                                    const bm_cfd_params *params);

// 3D central-difference divergence div_out[N] = desc->scale * div(u[3 * N]).
bm_status bm_cpu_cfd_divergence_f32(const bm_cfd_proj_desc *desc,
                                    const float *u, float *div_out,
                                    const bm_cfd_params *params);

// 3D pressure-gradient projection u_out = u_in - desc->scale * grad(p).
// Supports exact in-place (u_out == u_in) or disjoint buffers; u_out must be
// disjoint from p.
bm_status bm_cpu_cfd_project_f32(const bm_cfd_proj_desc *desc,
                                 const float *u_in, const float *p,
                                 float *u_out, const bm_cfd_params *params);

// Complete 3D incompressible Navier-Stokes Chorin projection step advancing
// u_in[3 * N] -> u_out[3 * N] and writing pressure p_io[N]. Supports exact
// in-place (u_out == u_in) or disjoint velocity buffers; p_io must be disjoint.
bm_status bm_cpu_cfd_ns_step_f32(const bm_cfd_ns_desc *desc, const float *u_in,
                                 float *u_out, float *p_io,
                                 const bm_cfd_params *params);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) CFD Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_cfd bm_gpu_cfd;

// Creates a thread-safe Metal GPU / whole-machine CFD engine. Either or both
// of device and queue may be NULL; passing both requires queue.device ==
// device. Compiles Metal shaders at runtime under MTLMathModeSafe into a
// per-device cached MTLLibrary.
bm_status bm_gpu_cfd_create(void *device, void *queue, bm_cfd_mode mode,
                            bm_gpu_cfd **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. Accepts NULL.
void bm_gpu_cfd_free(bm_gpu_cfd *ctx);

// Configures the GPU work fraction for BM_CFD_HETERO: gpu_frac in (0.0f, 1.0f)
// pins the split ratio, gpu_frac == 0.0f restores automatic adaptive
// balancing, and any non-finite or out-of-range value returns BM_ERR_ARG.
bm_status bm_gpu_cfd_set_split(bm_gpu_cfd *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets for float32 buffers and 1-byte-aligned offsets for uint8_t
// solid masks. Validate all bounds and pre-allocate all scratch BEFORE opening
// any compute encoder; recycle temporary scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.
//
// Documented output byte lengths (for canary / range verification):
//   - lbm_d3q19_init_f32_encode:   19 * N * 4 at f_out_off
//   - lbm_d3q19_step_f32_encode:   19 * N * 4 at f_b_off (and f_a_off if
//                                  n_steps >= 2)
//   - lbm_d3q19_macro_f32_encode:  N * 4 at rho_out_off, 3 * N * 4 at u_out_off
//   - advect_f32_encode:           channels * N * 4 at phi_out_off
//   - poisson_mg_f32_encode:       N * 4 at p_io_off
//   - divergence_f32_encode:       N * 4 at div_out_off
//   - project_f32_encode:          3 * N * 4 at u_out_off
//   - ns_step_f32_encode:          3 * N * 4 at u_out_off, N * 4 at p_io_off

bm_status bm_gpu_cfd_lbm_d3q19_init_f32_encode(
    bm_gpu_cfd *ctx, void *cb, const bm_cfd_lbm_desc *desc, void *rho_buf,
    size_t rho_off, void *u_buf, size_t u_off, void *solid_buf,
    size_t solid_off, void *f_out_buf, size_t f_out_off);

bm_status bm_gpu_cfd_lbm_d3q19_step_f32_encode(
    bm_gpu_cfd *ctx, void *cb, const bm_cfd_lbm_desc *desc, void *f_a_buf,
    size_t f_a_off, void *f_b_buf, size_t f_b_off, void *solid_buf,
    size_t solid_off);

bm_status bm_gpu_cfd_lbm_d3q19_macro_f32_encode(
    bm_gpu_cfd *ctx, void *cb, const bm_cfd_lbm_desc *desc, void *f_buf,
    size_t f_off, void *solid_buf, size_t solid_off, void *rho_out_buf,
    size_t rho_out_off, void *u_out_buf, size_t u_out_off);

bm_status bm_gpu_cfd_advect_f32_encode(
    bm_gpu_cfd *ctx, void *cb, const bm_cfd_advect_desc *desc, void *phi_in_buf,
    size_t phi_in_off, void *u_buf, size_t u_off, void *phi_out_buf,
    size_t phi_out_off);

bm_status bm_gpu_cfd_poisson_mg_f32_encode(bm_gpu_cfd *ctx, void *cb,
                                           const bm_cfd_poisson_desc *desc,
                                           void *rhs_buf, size_t rhs_off,
                                           void *p_io_buf, size_t p_io_off);

bm_status bm_gpu_cfd_divergence_f32_encode(bm_gpu_cfd *ctx, void *cb,
                                           const bm_cfd_proj_desc *desc,
                                           void *u_buf, size_t u_off,
                                           void *div_out_buf,
                                           size_t div_out_off);

bm_status bm_gpu_cfd_project_f32_encode(bm_gpu_cfd *ctx, void *cb,
                                        const bm_cfd_proj_desc *desc,
                                        void *u_in_buf, size_t u_in_off,
                                        void *p_buf, size_t p_off,
                                        void *u_out_buf, size_t u_out_off);

bm_status bm_gpu_cfd_ns_step_f32_encode(bm_gpu_cfd *ctx, void *cb,
                                        const bm_cfd_ns_desc *desc,
                                        void *u_in_buf, size_t u_in_off,
                                        void *u_out_buf, size_t u_out_off,
                                        void *p_io_buf, size_t p_io_off);

// Synchronous operations honoring ctx's configured bm_cfd_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_CFD_CPU and BM_CFD_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_CFD_GPU and BM_CFD_AUTO (routing to
// GPU). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_cfd_lbm_d3q19_init_f32(bm_gpu_cfd *ctx,
                                        const bm_cfd_lbm_desc *desc,
                                        void *rho_buf, void *u_buf,
                                        void *solid_buf, void *f_out_buf,
                                        const bm_cfd_params *params,
                                        bm_cfd_info *info);

bm_status bm_gpu_cfd_lbm_d3q19_step_f32(bm_gpu_cfd *ctx,
                                        const bm_cfd_lbm_desc *desc,
                                        void *f_a_buf, void *f_b_buf,
                                        void *solid_buf,
                                        const bm_cfd_params *params,
                                        bm_cfd_info *info);

bm_status bm_gpu_cfd_lbm_d3q19_macro_f32(bm_gpu_cfd *ctx,
                                         const bm_cfd_lbm_desc *desc,
                                         void *f_buf, void *solid_buf,
                                         void *rho_out_buf, void *u_out_buf,
                                         const bm_cfd_params *params,
                                         bm_cfd_info *info);

bm_status bm_gpu_cfd_advect_f32(bm_gpu_cfd *ctx, const bm_cfd_advect_desc *desc,
                                void *phi_in_buf, void *u_buf,
                                void *phi_out_buf, const bm_cfd_params *params,
                                bm_cfd_info *info);

bm_status bm_gpu_cfd_poisson_mg_f32(bm_gpu_cfd *ctx,
                                    const bm_cfd_poisson_desc *desc,
                                    void *rhs_buf, void *p_io_buf,
                                    const bm_cfd_params *params,
                                    bm_cfd_info *info);

bm_status bm_gpu_cfd_divergence_f32(bm_gpu_cfd *ctx,
                                    const bm_cfd_proj_desc *desc, void *u_buf,
                                    void *div_out_buf,
                                    const bm_cfd_params *params,
                                    bm_cfd_info *info);

bm_status bm_gpu_cfd_project_f32(bm_gpu_cfd *ctx, const bm_cfd_proj_desc *desc,
                                 void *u_in_buf, void *p_buf, void *u_out_buf,
                                 const bm_cfd_params *params,
                                 bm_cfd_info *info);

bm_status bm_gpu_cfd_ns_step_f32(bm_gpu_cfd *ctx, const bm_cfd_ns_desc *desc,
                                 void *u_in_buf, void *u_out_buf,
                                 void *p_io_buf, const bm_cfd_params *params,
                                 bm_cfd_info *info);

#ifdef __cplusplus
}
#endif

#endif
