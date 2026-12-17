// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_MPM_H
#define BAREMETAL_MPM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine 3D MLS-MPM (moving least squares material point method)
// engine across the 10-core normal-mode NEON CPU, the runtime-compiled Metal
// GPU (MTLMathModeSafe), and concurrent unified-memory GPU + CPU execution,
// with no Apple compute framework underneath:
//   1. Constitutive models with an exact 3x3 polar SVD and plastic return
//      mapping: fixed-corotated elasticity, Stomakhin snow, Drucker-Prager
//      sand (Hencky strain), and a weakly compressible Tait fluid.
//   2. Quadratic B-spline particle-to-grid transfer (P2G) of mass, APIC
//      momentum, and MLS stress.
//   3. Grid update: momentum to velocity, gravity, damping, domain walls, and
//      analytical rigid colliders, with a max-speed (CFL) diagnostic.
//   4. Grid-to-particle transfer (G2P): velocity, APIC affine matrix,
//      deformation gradient update, and clamped advection.
//   5. A multi-substep solver that runs every substep inside one command
//      buffer.
//
// Layouts. Particle arrays are dense row-major float32: x, v [n, 3],
// C, F, tau [n, 9] (3x3 row-major, element (r, c) at r * 3 + c), and the
// plastic state [n]. The grid has nx * ny * nz nodes; node (i, j, k) sits at
// (i dx, j dx, k dx), has index (k ny + j) nx + i, and holds 4 floats:
// (momentum or velocity x, y, z, mass).
//
// Weights. A particle at x has base node b = floor(x / dx - 0.5) per axis and
// fx = x / dx - b; the quadratic B-spline weights of nodes b, b + 1, b + 2 are
// 0.5 (1.5 - fx)^2, 0.75 - (fx - 1)^2, 0.5 (fx - 0.5)^2. P2G needs every
// particle inside the stencil domain 0 <= b <= n - 3 on each axis, i.e.
// 0.5 dx <= x < (n - 1.5) dx (BM_ERR_RANGE otherwise).
//
// Transfers (D = dx^2 / 4 for the quadratic spline):
//   P2G:  A = m C - dt V0 (4 / dx^2) tau,
//         m_g += w m,  p_g += w (m v + A (x_g - x_p)).
//   G2P:  v = sum w v_g,  C = (4 / dx^2) sum w v_g (x_g - x_p)^T,
//         F' = (I + dt C) F,  x' = clamp(x + dt v) into
//         [pad dx, (n - 1 - pad) dx] per axis.
//
// Constitutive models act on the SVD F = U diag(s) V^T with rotations U and
// V (det = +1; the last singular value carries the sign of det F) and return
// the Kirchhoff stress tau = P F^T = J sigma (sigma is the Cauchy stress):
//   FIXED_COROTATED: tau = U diag(2 mu (s^2 - s) + la (J - 1) J) U^T,
//     J = s0 s1 s2; F and the plastic state pass through.
//   SNOW: s is clamped into [1 - theta_c, 1 + theta_s], the plastic state Jp
//     is multiplied by prod(s) / prod(clamped s), F becomes U diag(clamped
//     s) V^T, and the fixed-corotated stress uses mu and la times
//     h = exp(clamp(hardening (1 - Jp), -cap, cap)), cap = BM_MPM_HARDEN_CAP.
//   SAND: Hencky strain e = log(max(s, BM_MPM_SAND_MIN_SV)); tr = sum e,
//     e_hat = e - tr / 3. tr >= 0 projects to the cone tip (e = 0); else
//     dg = |e_hat| + (3 la + 2 mu) / (2 mu) alpha tr with
//     alpha = sqrt(2 / 3) 2 sin(phi) / (3 - sin(phi)), and dg > 0 moves e to
//     e - dg e_hat / |e_hat|. F becomes U diag(exp(e)) V^T, the plastic
//     state accumulates the plastic strain |e_old - e|, and
//     tau = U diag(2 mu e + la tr(e)) U^T.
//   FLUID: J = max(det F, BM_MPM_FLUID_MIN_J), p = bulk (J^-gamma - 1),
//     tau = -J p I, F becomes J^(1/3) I, and the plastic state (if given)
//     becomes J.
//
// Every input value must be finite (BM_ERR_NONFINITE otherwise) and at most
// BM_MPM_MAX_ABS in magnitude (BM_ERR_RANGE otherwise); a result that
// overflows to a non-finite value returns BM_ERR_NONFINITE.

#define BM_MPM_MAX_THREADS 16u
#define BM_MPM_MAX_PARTICLES (1u << 26)
#define BM_MPM_MIN_GRID_DIM 4u
#define BM_MPM_MAX_GRID_DIM 1024u
#define BM_MPM_MAX_NODES (1u << 27)
#define BM_MPM_MAX_SUBSTEPS 4096u
#define BM_MPM_MAX_COLLIDERS 8u
#define BM_MPM_MAX_ABS 1.0e6f
#define BM_MPM_MIN_DX 1.0e-6f
#define BM_MPM_MAX_DX 1.0e6f
#define BM_MPM_MAX_DT 1.0e3f
#define BM_MPM_MAX_MODULUS 1.0e12f
#define BM_MPM_HARDEN_CAP 10.0f
#define BM_MPM_SAND_MIN_SV 1.0e-6f
#define BM_MPM_FLUID_MIN_J 1.0e-6f
#define BM_MPM_SUMMARY_WORDS 4u

// The GPU bins particles into bricks of BM_MPM_BRICK^3 base cells.
#define BM_MPM_BRICK 4u

typedef enum bm_mpm_mode {
    BM_MPM_AUTO = 0,
    BM_MPM_GPU = 1,
    BM_MPM_CPU = 2,
    BM_MPM_HETERO = 3
} bm_mpm_mode;

typedef enum bm_mpm_model {
    BM_MPM_FIXED_COROTATED = 0,
    BM_MPM_SNOW = 1,
    BM_MPM_SAND = 2,
    BM_MPM_FLUID = 3
} bm_mpm_model;

// Boundary response of a wall or collider at a node inside it, with outward
// normal n and relative velocity v (vn = v . n):
//   STICKY:   v = 0.
//   SLIP:     vn < 0 removes the normal part.
//   FRICTION: vn < 0 removes the normal part and shrinks the tangential part
//             vt by friction * |vn| (Coulomb), to zero at most.
typedef enum bm_mpm_boundary {
    BM_MPM_BC_STICKY = 0,
    BM_MPM_BC_SLIP = 1,
    BM_MPM_BC_FRICTION = 2
} bm_mpm_boundary;

typedef enum bm_mpm_collider_kind {
    BM_MPM_COLLIDER_SPHERE = 0, // |x - center| < radius
    BM_MPM_COLLIDER_BOX = 1,    // |x - center|_a < half_a on every axis
    BM_MPM_COLLIDER_PLANE = 2   // (x - center) . normal < 0, |normal| = 1
} bm_mpm_collider_kind;

typedef struct bm_mpm_material {
    bm_mpm_model model;
    float mu;           // shear modulus, 0 <= mu <= BM_MPM_MAX_MODULUS
    float lambda;       // first Lame parameter, same range
    float theta_c;      // SNOW: 0 < theta_c < 1
    float theta_s;      // SNOW: 0 < theta_s <= 10
    float hardening;    // SNOW: 0 <= hardening <= 100
    float friction_deg; // SAND: 0 <= phi < 90 degrees; SAND needs mu > 0
    float bulk;         // FLUID: 0 <= bulk <= BM_MPM_MAX_MODULUS
    float gamma;        // FLUID: 1 <= gamma <= 16
} bm_mpm_material;

typedef struct bm_mpm_grid {
    uint32_t nx, ny, nz; // each in [BM_MPM_MIN_GRID_DIM, BM_MPM_MAX_GRID_DIM]
    float dx;            // in [BM_MPM_MIN_DX, BM_MPM_MAX_DX]
} bm_mpm_grid;

typedef struct bm_mpm_collider {
    bm_mpm_collider_kind kind;
    bm_mpm_boundary boundary;
    float center[3];   // sphere and box center, a point on the plane
    float radius;      // sphere
    float half[3];     // box half extents
    float normal[3];   // plane outward normal (length 1 within 1e-3)
    float velocity[3]; // rigid translation velocity
    float friction;    // 0 <= friction <= 100
} bm_mpm_collider;

// Constitutive update of n particles: F_out[n, 9], tau[n, 9], and the
// plastic state. plastic_in and plastic_out are required for SNOW and SAND,
// optional for the others (FIXED_COROTATED copies plastic_in to plastic_out
// when both are given, FLUID writes J to plastic_out).
typedef struct bm_mpm_constitutive_params {
    bm_mpm_material mat;
    uint32_t threads; // CPU threads, 0 -> all performance cores
    uint32_t flags;   // must be 0
} bm_mpm_constitutive_params;

// P2G of n particles onto a cleared grid. tau is optional (no stress).
typedef struct bm_mpm_p2g_params {
    bm_mpm_grid grid;
    float p_mass; // > 0, finite
    float p_vol;  // > 0, finite (initial volume V0)
    float dt;     // 0 < dt <= BM_MPM_MAX_DT
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_mpm_p2g_params;

// Grid update. A node with mass 0 becomes (0, 0, 0, 0); a node with mass
// m > 0 gets v = (p / m + dt gravity) exp(-damping dt), then the walls (nodes
// within pad of a face, axes x, y, z in order, normal pointing into the
// domain) and the colliders in order, and keeps its mass. A negative mass is
// BM_ERR_RANGE.
typedef struct bm_mpm_grid_params {
    bm_mpm_grid grid;
    float dt;
    float gravity[3];
    float damping;        // >= 0
    uint32_t pad;         // wall thickness in nodes, 0 <= 2 pad < min(n)
    bm_mpm_boundary wall; // response of the domain walls
    float wall_friction;  // 0 <= wall_friction <= 100
    uint32_t n_colliders; // <= BM_MPM_MAX_COLLIDERS
    bm_mpm_collider colliders[BM_MPM_MAX_COLLIDERS];
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_mpm_grid_params;

// G2P flags.
#define BM_MPM_G2P_PROJECT (1u << 0) // apply mat's return mapping to F_out

// G2P of n particles from a grid of velocities. pad >= 1 bounds the clamp
// (see the transfers above). With BM_MPM_G2P_PROJECT, F_out also passes the
// return mapping of mat (plastic_in / plastic_out as for the constitutive
// update); without it the plastic arrays must be NULL.
typedef struct bm_mpm_g2p_params {
    bm_mpm_grid grid;
    float dt;
    uint32_t pad;
    bm_mpm_material mat;
    uint32_t threads;
    uint32_t flags;
} bm_mpm_g2p_params;

// n_substeps full cycles of: constitutive update and P2G (fused, stress and
// return mapping of mat), grid update (grid_op), and G2P with advection. The
// particle arrays update in place; the grid buffer is scratch that ends with
// the last substep's grid velocities. grid_op.grid and grid_op.dt are used by
// every stage; grid_op.pad >= 1 bounds the G2P clamp.
typedef struct bm_mpm_step_params {
    bm_mpm_material mat;
    bm_mpm_grid_params grid_op;
    float p_mass;
    float p_vol;
    uint32_t n_substeps; // 1..BM_MPM_MAX_SUBSTEPS
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_mpm_step_params;

// Optional diagnostics from the synchronous calls. Pass NULL in hot loops.
// max_speed is the largest |v| over nodes with mass after the grid update
// (the largest over all substeps of a step), and cfl = max_speed dt / dx.
typedef struct bm_mpm_info {
    uint32_t gpu_items; // particles, or nodes for the grid update
    uint32_t cpu_items;
    float max_speed;
    float cfl;
    double gpu_ns;
} bm_mpm_info;

// Pure validators.
bm_status bm_mpm_material_check(const bm_mpm_material *mat);
bm_status bm_mpm_grid_check(const bm_mpm_grid *grid);
bm_status bm_mpm_constitutive_params_check(
    const bm_mpm_constitutive_params *params);
bm_status bm_mpm_p2g_params_check(const bm_mpm_p2g_params *params);
bm_status bm_mpm_grid_params_check(const bm_mpm_grid_params *params);
bm_status bm_mpm_g2p_params_check(const bm_mpm_g2p_params *params);
bm_status bm_mpm_step_params_check(const bm_mpm_step_params *params);

// The SVD every model uses: F = U diag(sigma) V^T with U and V rotations
// (det = +1), sigma[0] >= sigma[1] >= |sigma[2]|, and sigma[2] negative when
// det F < 0. All arrays are row-major; F must be finite.
bm_status bm_mpm_svd3_f32(const float f[9], float u[9], float sigma[3],
                          float v[9]);

// ---------------------------------------------------------------------------
// CPU API (10 P-cores, normal-mode NEON). Safe for concurrent callers sharing
// no output ranges. Outputs may not overlap inputs or each other, except the
// exact in-place F_out == F_in, plastic_out == plastic_in, x_out == x_in, and
// grid_out == grid_in that the signatures name.
// ---------------------------------------------------------------------------

bm_status bm_cpu_mpm_constitutive_f32(uint32_t n, const float *f,
                                      const float *plastic_in, float *f_out,
                                      float *plastic_out, float *tau,
                                      const bm_mpm_constitutive_params *params);

bm_status bm_cpu_mpm_p2g_f32(uint32_t n, const float *x, const float *v,
                             const float *c, const float *tau, float *grid,
                             const bm_mpm_p2g_params *params);

// grid_out may equal grid_in. info is optional (items and max_speed).
bm_status bm_cpu_mpm_grid_op_f32(const float *grid_in, float *grid_out,
                                 const bm_mpm_grid_params *params,
                                 bm_mpm_info *info);

bm_status bm_cpu_mpm_g2p_f32(uint32_t n, const float *grid, const float *x,
                             const float *f, const float *plastic_in,
                             float *x_out, float *v_out, float *c_out,
                             float *f_out, float *plastic_out,
                             const bm_mpm_g2p_params *params);

// plastic is required for SNOW and SAND and optional for the others.
bm_status bm_cpu_mpm_step_f32(uint32_t n, float *x, float *v, float *c,
                              float *f, float *plastic, float *grid,
                              const bm_mpm_step_params *params,
                              bm_mpm_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine API
// (void * takes bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_mpm bm_gpu_mpm;

// Creates a thread-safe engine. device and queue may be NULL; both given
// requires queue.device == device. Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached library.
bm_status bm_gpu_mpm_create(void *device, void *queue, bm_mpm_mode mode,
                            bm_gpu_mpm **out, char *message,
                            size_t message_size);

void bm_gpu_mpm_free(bm_gpu_mpm *ctx);

// Fixes the BM_MPM_HETERO GPU share of the work in (0, 1), or restores the
// adaptive per-shape split when gpu_frac == 0. The adaptive mode also times
// the GPU alone, and the CPU alone when its measured rate makes it a
// contender, and runs whichever of the three plans is fastest.
bm_status bm_gpu_mpm_set_split(bm_gpu_mpm *ctx, float gpu_frac);

// Composable encoders onto the caller's command buffer. Buffers may be
// private or shared; offsets are 4-byte aligned. Bounds, overlaps, and
// pipeline threadgroup limits are checked and all scratch is allocated
// before any encoder opens, and scratch recycles through a per-slot
// MTLSharedEvent pool with no completion handlers. Optional buffers take
// nil. summary_buf (optional, BM_MPM_SUMMARY_WORDS uint32_t words) receives
//   [0] particles (nodes for the grid update), [1] non-finite outputs seen,
//   [2] the float bits of max_speed (grid update and step, else 0),
//   [3] 0 = BM_OK, 1 = BM_ERR_NONFINITE, 2 = BM_ERR_RANGE.
// Exact output bytes written (nothing past off + bytes is touched):
//   constitutive: f_out and tau n*36, plastic_out n*4
//   p2g:          grid nodes*16
//   grid_op:      grid_out nodes*16
//   g2p:          x_out and v_out n*12, c_out and f_out n*36, plastic_out n*4
//   step:         x and v n*12, c and f n*36, plastic n*4, grid nodes*16

bm_status bm_gpu_mpm_constitutive_f32_encode(
    bm_gpu_mpm *ctx, void *cb, uint32_t n, void *f_buf, size_t f_off,
    void *pin_buf, size_t pin_off, void *fo_buf, size_t fo_off, void *pout_buf,
    size_t pout_off, void *tau_buf, size_t tau_off, void *summary_buf,
    size_t summary_off, const bm_mpm_constitutive_params *params);

bm_status bm_gpu_mpm_p2g_f32_encode(bm_gpu_mpm *ctx, void *cb, uint32_t n,
                                    void *x_buf, size_t x_off, void *v_buf,
                                    size_t v_off, void *c_buf, size_t c_off,
                                    void *tau_buf, size_t tau_off,
                                    void *grid_buf, size_t grid_off,
                                    void *summary_buf, size_t summary_off,
                                    const bm_mpm_p2g_params *params);

bm_status bm_gpu_mpm_grid_op_f32_encode(bm_gpu_mpm *ctx, void *cb,
                                        void *gin_buf, size_t gin_off,
                                        void *gout_buf, size_t gout_off,
                                        void *summary_buf, size_t summary_off,
                                        const bm_mpm_grid_params *params);

bm_status bm_gpu_mpm_g2p_f32_encode(
    bm_gpu_mpm *ctx, void *cb, uint32_t n, void *grid_buf, size_t grid_off,
    void *x_buf, size_t x_off, void *f_buf, size_t f_off, void *pin_buf,
    size_t pin_off, void *xo_buf, size_t xo_off, void *vo_buf, size_t vo_off,
    void *co_buf, size_t co_off, void *fo_buf, size_t fo_off, void *pout_buf,
    size_t pout_off, void *summary_buf, size_t summary_off,
    const bm_mpm_g2p_params *params);

bm_status bm_gpu_mpm_step_f32_encode(
    bm_gpu_mpm *ctx, void *cb, uint32_t n, void *x_buf, size_t x_off,
    void *v_buf, size_t v_off, void *c_buf, size_t c_off, void *f_buf,
    size_t f_off, void *pl_buf, size_t pl_off, void *grid_buf, size_t grid_off,
    void *summary_buf, size_t summary_off, const bm_mpm_step_params *params);

// Synchronous calls in ctx's mode. BM_MPM_CPU and BM_MPM_HETERO reject a
// private buffer in any active slot with BM_ERR_ARG; BM_MPM_GPU and
// BM_MPM_AUTO run private buffers on the GPU at every shape. BM_MPM_HETERO
// splits particles (constitutive, G2P), grid z-slabs (grid update), or the
// particles' base z-planes (P2G, which merges a two-plane CPU halo) at points
// aligned so GPU and CPU outputs share no 128-byte line; a step under
// BM_MPM_HETERO runs on the GPU in one command buffer.

bm_status bm_gpu_mpm_constitutive_f32(bm_gpu_mpm *ctx, uint32_t n,
                                      void *f_buf, void *pin_buf,
                                      void *fo_buf, void *pout_buf,
                                      void *tau_buf,
                                      const bm_mpm_constitutive_params *params,
                                      bm_mpm_info *info);

bm_status bm_gpu_mpm_p2g_f32(bm_gpu_mpm *ctx, uint32_t n, void *x_buf,
                             void *v_buf, void *c_buf, void *tau_buf,
                             void *grid_buf, const bm_mpm_p2g_params *params,
                             bm_mpm_info *info);

bm_status bm_gpu_mpm_grid_op_f32(bm_gpu_mpm *ctx, void *gin_buf,
                                 void *gout_buf,
                                 const bm_mpm_grid_params *params,
                                 bm_mpm_info *info);

bm_status bm_gpu_mpm_g2p_f32(bm_gpu_mpm *ctx, uint32_t n, void *grid_buf,
                             void *x_buf, void *f_buf, void *pin_buf,
                             void *xo_buf, void *vo_buf, void *co_buf,
                             void *fo_buf, void *pout_buf,
                             const bm_mpm_g2p_params *params,
                             bm_mpm_info *info);

bm_status bm_gpu_mpm_step_f32(bm_gpu_mpm *ctx, uint32_t n, void *x_buf,
                              void *v_buf, void *c_buf, void *f_buf,
                              void *pl_buf, void *grid_buf,
                              const bm_mpm_step_params *params,
                              bm_mpm_info *info);

#ifdef __cplusplus
}
#endif

#endif
