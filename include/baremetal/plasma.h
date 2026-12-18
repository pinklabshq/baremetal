// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_PLASMA_H
#define BAREMETAL_PLASMA_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine 3D particle-in-cell (PIC) plasma engine across the 10-core
// normal-mode NEON CPU, the runtime-compiled Metal GPU (MTLMathModeSafe), and
// concurrent unified-memory GPU + CPU execution, with no Apple compute
// framework underneath:
//   1. Field gather from a staggered Yee grid with CIC or TSC weights.
//   2. Boris and Vay particle pushers, classical or relativistic, with a
//      fused field gather or pre-gathered fields.
//   3. CIC/TSC charge deposition and charge-conserving Esirkepov current
//      deposition.
//   4. A multi-substep electromagnetic PIC step (Yee Maxwell solver).
//   5. A multi-substep electrostatic PIC step (periodic FFT Poisson solve).
//   6. A Takizuka-Abe binary Coulomb collision operator.
//
// Grid. nx * ny * nz cells of size dx * dy * dz; the domain is
// [0, nx dx] x [0, ny dy] x [0, nz dz]. Every grid array is float32 with
// index (k ny + j) nx + i; a vector field is three such arrays back to back
// (component-major, [3, cells]). Yee staggering, in cells:
//   rho, phi       (i,       j,       k)
//   Ex, Jx         (i + 1/2, j,       k)
//   Ey, Jy         (i,       j + 1/2, k)
//   Ez, Jz         (i,       j,       k + 1/2)
//   Bx             (i,       j + 1/2, k + 1/2)
//   By             (i + 1/2, j,       k + 1/2)
//   Bz             (i + 1/2, j + 1/2, k)
//
// Particles. x and u are dense row-major float32 [n, 3]: position and
// proper velocity u = gamma v, gamma = sqrt(1 + |u|^2 / c^2). With c = 0 the
// motion is classical (gamma = 1, u = v). Every particle of a call has the
// species charge q and mass m.
//
// Shapes. A quantity at grid coordinate s (position over cell size, minus
// 1/2 on a staggered axis) has 1D weights
//   CIC: nodes b, b + 1 with b = floor(s), f = s - b: 1 - f, f.
//   TSC: nodes r - 1, r, r + 1 with r = floor(s + 1/2), f = s - r:
//        (1/2 - f)^2 / 2, 3/4 - f^2, (1/2 + f)^2 / 2.
// and 3D weights are products. Both sum to 1 and reproduce linear fields.
//
// Boundaries. PERIODIC wraps grid indices and positions. REFLECT clamps grid
// indices into the grid (a zero-gradient field) and reflects a particle that
// leaves the domain: its position mirrors in the wall and its normal proper
// velocity changes sign. Deposition and the PIC steps are periodic only.
//
// Values. Every particle and parameter value must be finite
// (BM_ERR_NONFINITE otherwise), particle values at most BM_PLASMA_MAX_ABS in
// magnitude and every position inside the domain, walls included
// (BM_ERR_RANGE otherwise). A grid value reaches a result only where a
// particle's stencil touches it; a result that is not finite returns
// BM_ERR_NONFINITE. BM_ERR_NONFINITE takes priority over BM_ERR_RANGE on
// every path. A failing call leaves the outputs of the offending particles
// unwritten and other outputs unspecified.

#define BM_PLASMA_MAX_THREADS 16u
#define BM_PLASMA_MAX_PARTICLES (1u << 26)
#define BM_PLASMA_MIN_GRID_DIM 4u
#define BM_PLASMA_MAX_GRID_DIM 1024u
#define BM_PLASMA_MAX_CELLS (1u << 27)
#define BM_PLASMA_MAX_SUBSTEPS 4096u
#define BM_PLASMA_MAX_ABS 1.0e18f
#define BM_PLASMA_MIN_CELL 1.0e-12f
#define BM_PLASMA_MAX_CELL 1.0e12f
#define BM_PLASMA_ES_MAX_DIM 512u
#define BM_PLASMA_MIN_COULOMB_LOG 2.0f
#define BM_PLASMA_SUMMARY_WORDS 6u

// The GPU bins particles for deposition into bricks of BM_PLASMA_BRICK^3
// cells.
#define BM_PLASMA_BRICK 4u

typedef enum bm_plasma_mode {
    BM_PLASMA_AUTO = 0,
    BM_PLASMA_GPU = 1,
    BM_PLASMA_CPU = 2,
    BM_PLASMA_HETERO = 3
} bm_plasma_mode;

typedef enum bm_plasma_shape {
    BM_PLASMA_CIC = 1,
    BM_PLASMA_TSC = 2
} bm_plasma_shape;

typedef enum bm_plasma_bc {
    BM_PLASMA_PERIODIC = 0,
    BM_PLASMA_REFLECT = 1
} bm_plasma_bc;

// Pushers advance (x^n, u^(n-1/2)) to (x^(n+1), u^(n+1/2)) with h = q dt / m:
//   BORIS: u- = u + h E / 2, t = h B / (2 gamma(u-)), s = 2 t / (1 + |t|^2),
//          u+ = u- + (u- + u- x t) x s, u' = u+ + h E / 2.
//   VAY:   w = u + h (E + (u / gamma(u)) x B / 2), tau = h B / 2,
//          sigma = gamma(w)^2 - |tau|^2,
//          gamma' = sqrt((sigma + sqrt(sigma^2 + 4 (|tau|^2 +
//                   (w . tau)^2 / c^2))) / 2), t = tau / gamma',
//          u' = (w + (w . t) t + w x t) / (1 + |t|^2)
//          (classical: gamma' = 1). Vay moves a particle in crossed fields
//          with E + v x B = 0 in a straight line at any speed.
// then x' = x + dt u' / gamma(u'), followed by the boundary.
typedef enum bm_plasma_pusher {
    BM_PLASMA_BORIS = 0,
    BM_PLASMA_VAY = 1
} bm_plasma_pusher;

typedef struct bm_plasma_grid {
    uint32_t nx, ny, nz; // each in [BM_PLASMA_MIN_GRID_DIM, MAX_GRID_DIM]
    float dx, dy, dz;    // each in [BM_PLASMA_MIN_CELL, BM_PLASMA_MAX_CELL]
    bm_plasma_bc bc;
} bm_plasma_grid;

// Gather of E and B at n particles into e_p and b_p [n, 3].
typedef struct bm_plasma_gather_params {
    bm_plasma_grid grid;
    bm_plasma_shape shape;
    uint32_t threads; // CPU threads, 0 -> all performance cores
    uint32_t flags;   // must be 0
} bm_plasma_gather_params;

// Push flags.
#define BM_PLASMA_PUSH_GATHER (1u << 0) // e and b are Yee grids, not [n, 3]

// One push of n particles. Without BM_PLASMA_PUSH_GATHER, e and b hold each
// particle's fields [n, 3]; with it they are the Yee grids [3, cells] and
// the push gathers them with shape.
typedef struct bm_plasma_push_params {
    bm_plasma_grid grid;
    bm_plasma_shape shape;
    bm_plasma_pusher pusher;
    float q;  // |q| <= BM_PLASMA_MAX_ABS
    float m;  // > 0
    float dt; // > 0
    float c;  // 0 (classical) or > 0
    uint32_t threads;
    uint32_t flags;
} bm_plasma_push_params;

// Charge density at x_new and the Esirkepov current of the move from x_old
// to x_new:
//   rho = q / (dx dy dz) sum_p S(x_new),
//   Jx(i + 1/2) = -q / (dy dz dt) sum_p P_x(i) A_yz(j, k), likewise Jy, Jz,
// where P_x(i) = sum_(i' <= i) (Snew_x - Sold_x)(i') along the particle's
// stencil and A_yz = Sold_y Sold_z + (dSy Sold_z + Sold_y dSz) / 2
// + dSy dSz / 3, with dS = Snew - Sold.
// These satisfy (rho_new - rho_old) / dt + div_h J = 0 at every node, with
// div_h J = (Jx(i + 1/2) - Jx(i - 1/2)) / dx + (y) + (z). Each particle may
// move less than one cell per axis (minimum image; BM_ERR_RANGE otherwise).
// The grid must be periodic. rho and j are optional (at least one given) and
// overwritten; x_old is required when j is given.
typedef struct bm_plasma_deposit_params {
    bm_plasma_grid grid;
    bm_plasma_shape shape;
    float q;
    float dt; // > 0
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_plasma_deposit_params;

// n_substeps electromagnetic PIC cycles on a periodic grid, each
//   1. gather of (E^n, B^n) at x^n and the push to (x^(n+1), u^(n+1/2)),
//   2. Esirkepov current J^(n+1/2) from x^n to x^(n+1),
//   3. B^(n+1/2) = B^n - (dt / 2) curl_h E^n,
//   4. E^(n+1) = E^n + dt (c^2 curl_h B^(n+1/2) - J^(n+1/2) / eps0),
//   5. B^(n+1) = B^(n+1/2) - (dt / 2) curl_h E^(n+1),
// with the Yee curls. div_h B and div_h E - rho / eps0 stay at their initial
// values. c > 0 and c dt sqrt(1/dx^2 + 1/dy^2 + 1/dz^2) < 1 (BM_ERR_RANGE
// otherwise). x, u, e, b update in place; j ends with the last substep's
// current.
typedef struct bm_plasma_em_params {
    bm_plasma_grid grid;
    bm_plasma_shape shape;
    bm_plasma_pusher pusher;
    float q, m, dt, c;
    float eps0;          // > 0
    uint32_t n_substeps; // 1..BM_PLASMA_MAX_SUBSTEPS
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_plasma_em_params;

// n_substeps electrostatic PIC cycles on a periodic grid whose dimensions are
// powers of two up to BM_PLASMA_ES_MAX_DIM, each
//   1. charge density rho at x^n,
//   2. -lap_h phi = (rho - mean(rho)) / eps0 by 3D FFT with the 7-point
//      eigenvalues sum_a (2 sin(pi k_a / n_a) / d_a)^2 and phi(k = 0) = 0,
//   3. E = -grad_h phi on the Yee edges (Ex(i + 1/2) = -(phi(i + 1) -
//      phi(i)) / dx), so div_h E = (rho - mean(rho)) / eps0 exactly,
//   4. gather of E and the uniform external field b_ext at x^n, and the push.
// x and u update in place; rho, phi, and e end with the last substep's
// fields. The mean of rho stands for a uniform neutralizing background.
typedef struct bm_plasma_es_params {
    bm_plasma_grid grid;
    bm_plasma_shape shape;
    bm_plasma_pusher pusher;
    float q, m, dt, c;
    float eps0;
    float b_ext[3];
    uint32_t n_substeps;
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_plasma_es_params;

// Takizuka-Abe binary collisions of one species, classical (u is the
// velocity). Particles must be sorted by cell (non-decreasing
// (k ny + j) nx + i with i = min(floor(x / dx), nx - 1); BM_ERR_RANGE
// otherwise). In a cell with N particles of density n_c = N weight / dV the
// i-th particle in cell order takes rank perm(i) = (a i + b) mod N, with a
// coprime to N and b drawn per cell by Philox-4x32-10 keyed by seed and
// countered by (cell, step); ranks 2r and 2r + 1 collide (an odd N >= 3
// first collides ranks 0-1, 1-2, 2-0 at half weight). A pair with relative
// velocity g scatters by tan(theta / 2) = delta, delta normal with variance
//   q^4 n_c lnL dt / (2 pi eps0^2 m^2 |g|^3),
// and phi uniform, g' = R(theta, phi) g, u1 += (g' - g) / 2, u2 -= (g' - g)
// / 2, conserving the pair's momentum and energy. coulomb_log > 0 fixes lnL;
// 0 takes the Debye-screened per-cell value
//   lnL = max(BM_PLASMA_MIN_COULOMB_LOG, ln(lambda_D / b0)),
//   lambda_D^2 = eps0 T / (n_c q^2), b0 = q^2 / (12 pi eps0 T),
// with T = m <|u - <u>|^2> / 3 over the cell.
typedef struct bm_plasma_collide_params {
    bm_plasma_grid grid; // collision cells; bc is not used
    float q, m;
    float weight;      // real particles per macro-particle, > 0
    float dt, eps0;
    float coulomb_log; // 0 or in [BM_PLASMA_MIN_COULOMB_LOG, 1e3]
    uint64_t seed;
    uint32_t step;
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_plasma_collide_params;

// Optional diagnostics from the synchronous calls. Pass NULL in hot loops.
//   max_u: largest |u| after a push, step, or collision.
//   max_e, max_b: largest |E| and |B| gathered (gather) or on the grid after
//     a step (|b_ext| for the electrostatic step).
//   kinetic_energy: sum m |u|^2 / (gamma + 1) = m c^2 (gamma - 1) after a
//     step or collision.
//   field_energy: (eps0 / 2) sum (|E|^2 + c^2 |B|^2) dx dy dz after a step.
typedef struct bm_plasma_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    float max_u;
    float max_e;
    float max_b;
    double kinetic_energy;
    double field_energy;
    double gpu_ns;
} bm_plasma_info;

// Pure validators.
bm_status bm_plasma_grid_check(const bm_plasma_grid *grid);
bm_status bm_plasma_gather_params_check(const bm_plasma_gather_params *params);
bm_status bm_plasma_push_params_check(const bm_plasma_push_params *params);
bm_status bm_plasma_deposit_params_check(
    const bm_plasma_deposit_params *params);
bm_status bm_plasma_em_params_check(const bm_plasma_em_params *params);
bm_status bm_plasma_es_params_check(const bm_plasma_es_params *params);
bm_status bm_plasma_collide_params_check(
    const bm_plasma_collide_params *params);

// ---------------------------------------------------------------------------
// CPU API (10 P-cores, normal-mode NEON). Safe for concurrent callers sharing
// no output ranges. Outputs may not overlap inputs or each other, except the
// exact in-place x_out == x and u_out == u the push and collision name.
// ---------------------------------------------------------------------------

bm_status bm_cpu_plasma_gather_fields_f32(
    uint32_t n, const float *x, const float *e, const float *b, float *e_p,
    float *b_p, const bm_plasma_gather_params *params, bm_plasma_info *info);

bm_status bm_cpu_plasma_boris_push_f32(uint32_t n, const float *x,
                                       const float *u, const float *e,
                                       const float *b, float *x_out,
                                       float *u_out,
                                       const bm_plasma_push_params *params,
                                       bm_plasma_info *info);

bm_status bm_cpu_plasma_deposit_f32(uint32_t n, const float *x_old,
                                    const float *x_new, float *rho, float *j,
                                    const bm_plasma_deposit_params *params);

bm_status bm_cpu_plasma_em_pic_step_f32(uint32_t n, float *x, float *u,
                                        float *e, float *b, float *j,
                                        const bm_plasma_em_params *params,
                                        bm_plasma_info *info);

bm_status bm_cpu_plasma_es_pic_step_f32(uint32_t n, float *x, float *u,
                                        float *rho, float *phi, float *e,
                                        const bm_plasma_es_params *params,
                                        bm_plasma_info *info);

bm_status bm_cpu_plasma_coulomb_collide_f32(
    uint32_t n, const float *x, const float *u, float *u_out,
    const bm_plasma_collide_params *params, bm_plasma_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine API
// (void * takes bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_plasma bm_gpu_plasma;

// Creates a thread-safe engine. device and queue may be NULL; both given
// requires queue.device == device. Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached library.
bm_status bm_gpu_plasma_create(void *device, void *queue, bm_plasma_mode mode,
                               bm_gpu_plasma **out, char *message,
                               size_t message_size);

void bm_gpu_plasma_free(bm_gpu_plasma *ctx);

// Fixes the BM_PLASMA_HETERO GPU share of the work in (0, 1), or restores
// the adaptive per-shape split when gpu_frac == 0. The adaptive mode refits
// the split from measured GPU and CPU rates, times the GPU alone and the CPU
// alone against it, and recalibrates every 64 calls.
bm_status bm_gpu_plasma_set_split(bm_gpu_plasma *ctx, float gpu_frac);

// Composable encoders onto the caller's command buffer. Buffers may be
// private or shared; offsets are 4-byte aligned. Bounds, overlaps, and
// pipeline threadgroup limits are checked and all scratch is allocated
// before any encoder opens, and scratch recycles through a per-slot
// MTLSharedEvent pool with no completion handlers. Optional buffers take
// nil. The electrostatic step needs a command buffer that retains its
// references. summary_buf (optional, BM_PLASMA_SUMMARY_WORDS uint32_t words)
// receives
//   [0] particles, [1] non-finite outputs seen,
//   [2] float bits of max |u| (push, steps, collision; else 0),
//   [3] 0 = BM_OK, 1 = BM_ERR_NONFINITE, 2 = BM_ERR_RANGE,
//   [4], [5] float bits of max |E| and max |B| (gather and steps; else 0).
// Exact output bytes written (nothing past off + bytes is touched):
//   gather:  e_p and b_p n*12
//   push:    x_out and u_out n*12
//   deposit: rho cells*4, j cells*12
//   em step: x and u n*12, e, b, and j cells*12
//   es step: x and u n*12, rho and phi cells*4, e cells*12
//   collide: u_out n*12

bm_status bm_gpu_plasma_gather_fields_f32_encode(
    bm_gpu_plasma *ctx, void *cb, uint32_t n, void *x_buf, size_t x_off,
    void *e_buf, size_t e_off, void *b_buf, size_t b_off, void *ep_buf,
    size_t ep_off, void *bp_buf, size_t bp_off, void *summary_buf,
    size_t summary_off, const bm_plasma_gather_params *params);

bm_status bm_gpu_plasma_boris_push_f32_encode(
    bm_gpu_plasma *ctx, void *cb, uint32_t n, void *x_buf, size_t x_off,
    void *u_buf, size_t u_off, void *e_buf, size_t e_off, void *b_buf,
    size_t b_off, void *xo_buf, size_t xo_off, void *uo_buf, size_t uo_off,
    void *summary_buf, size_t summary_off,
    const bm_plasma_push_params *params);

bm_status bm_gpu_plasma_deposit_f32_encode(
    bm_gpu_plasma *ctx, void *cb, uint32_t n, void *xo_buf, size_t xo_off,
    void *xn_buf, size_t xn_off, void *rho_buf, size_t rho_off, void *j_buf,
    size_t j_off, void *summary_buf, size_t summary_off,
    const bm_plasma_deposit_params *params);

bm_status bm_gpu_plasma_em_pic_step_f32_encode(
    bm_gpu_plasma *ctx, void *cb, uint32_t n, void *x_buf, size_t x_off,
    void *u_buf, size_t u_off, void *e_buf, size_t e_off, void *b_buf,
    size_t b_off, void *j_buf, size_t j_off, void *summary_buf,
    size_t summary_off, const bm_plasma_em_params *params);

bm_status bm_gpu_plasma_es_pic_step_f32_encode(
    bm_gpu_plasma *ctx, void *cb, uint32_t n, void *x_buf, size_t x_off,
    void *u_buf, size_t u_off, void *rho_buf, size_t rho_off, void *phi_buf,
    size_t phi_off, void *e_buf, size_t e_off, void *summary_buf,
    size_t summary_off, const bm_plasma_es_params *params);

bm_status bm_gpu_plasma_coulomb_collide_f32_encode(
    bm_gpu_plasma *ctx, void *cb, uint32_t n, void *x_buf, size_t x_off,
    void *u_buf, size_t u_off, void *uo_buf, size_t uo_off,
    void *summary_buf, size_t summary_off,
    const bm_plasma_collide_params *params);

// Synchronous calls in ctx's mode. BM_PLASMA_CPU and BM_PLASMA_HETERO reject
// a private buffer in any active slot with BM_ERR_ARG; BM_PLASMA_GPU and
// BM_PLASMA_AUTO run private buffers on the GPU at every shape.
// BM_PLASMA_HETERO splits the gather, the push, and the collision by
// particle at points aligned so GPU and CPU outputs share no 128-byte line
// (the collision's one cell that spans the split runs on the CPU after both
// finish); deposition and the PIC steps run on the GPU in one command
// buffer under BM_PLASMA_HETERO.

bm_status bm_gpu_plasma_gather_fields_f32(
    bm_gpu_plasma *ctx, uint32_t n, void *x_buf, void *e_buf, void *b_buf,
    void *ep_buf, void *bp_buf, const bm_plasma_gather_params *params,
    bm_plasma_info *info);

bm_status bm_gpu_plasma_boris_push_f32(bm_gpu_plasma *ctx, uint32_t n,
                                       void *x_buf, void *u_buf, void *e_buf,
                                       void *b_buf, void *xo_buf,
                                       void *uo_buf,
                                       const bm_plasma_push_params *params,
                                       bm_plasma_info *info);

bm_status bm_gpu_plasma_deposit_f32(bm_gpu_plasma *ctx, uint32_t n,
                                    void *xo_buf, void *xn_buf, void *rho_buf,
                                    void *j_buf,
                                    const bm_plasma_deposit_params *params,
                                    bm_plasma_info *info);

bm_status bm_gpu_plasma_em_pic_step_f32(bm_gpu_plasma *ctx, uint32_t n,
                                        void *x_buf, void *u_buf, void *e_buf,
                                        void *b_buf, void *j_buf,
                                        const bm_plasma_em_params *params,
                                        bm_plasma_info *info);

bm_status bm_gpu_plasma_es_pic_step_f32(bm_gpu_plasma *ctx, uint32_t n,
                                        void *x_buf, void *u_buf,
                                        void *rho_buf, void *phi_buf,
                                        void *e_buf,
                                        const bm_plasma_es_params *params,
                                        bm_plasma_info *info);

bm_status bm_gpu_plasma_coulomb_collide_f32(
    bm_gpu_plasma *ctx, uint32_t n, void *x_buf, void *u_buf, void *uo_buf,
    const bm_plasma_collide_params *params, bm_plasma_info *info);

#ifdef __cplusplus
}
#endif

#endif
