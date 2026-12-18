// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TRANSPORT_H
#define BAREMETAL_TRANSPORT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine 3D radiation and neutron transport across the 10-core
// normal-mode NEON CPU, the runtime-compiled Metal GPU (MTLMathModeSafe), and
// concurrent unified-memory GPU + CPU execution, with no Apple compute
// framework underneath:
//   1. Optical depth of rays through a voxel grid (Amanatides-Woo DDA) with
//      Woodcock delta tracking and ratio tracking.
//   2. Monte Carlo photon transport: Woodcock delta tracking, implicit
//      capture, Henyey-Greenstein scattering, Russian roulette, track-length
//      flux tallies and a next-event point detector.
//   3. Multi-group Monte Carlo k-eigenvalue power iteration.
//   4. Discrete-ordinates (S_N) transport sweeps with source iteration.
//   5. Multi-group flux-limited radiative diffusion, implicit in time.
//
// Grid. nx * ny * nz cells of size dx * dy * dz on the box
// [0, nx dx] x [0, ny dy] x [0, nz dz]. Every cell array is float32 with
// index (k ny + j) nx + i; a multi-group array is one such array per group,
// back to back ([G, cells]). A position on a cell face belongs to the cell
// on its high side, except on the box's high walls.
//
// Random numbers. Every Monte Carlo history draws from its own
// Philox-4x32-10 stream keyed by the seed and countered by the history's
// index (and the generation), so a result does not depend on how the work is
// split. CPU and GPU evaluate the same arithmetic with different rounding of
// log, exp, sin and cos, so their histories agree one for one until a
// rounding difference changes a decision; tallies then agree within their
// statistical error.
//
// Values. Every input must be finite (BM_ERR_NONFINITE otherwise) and inside
// the range its operation states (BM_ERR_RANGE otherwise). Cell arrays are
// checked in full, whichever cells the work reaches, so the status is the
// same in every mode. Parameters are checked first; across array values
// BM_ERR_NONFINITE takes priority over BM_ERR_RANGE on every path. A failing
// call leaves its outputs unspecified.

#define BM_TRANSPORT_MAX_THREADS 16u
#define BM_TRANSPORT_MAX_ITEMS (1u << 26)
#define BM_TRANSPORT_MAX_GRID_DIM 1024u
#define BM_TRANSPORT_MAX_CELLS (1u << 27)
#define BM_TRANSPORT_MIN_CELL 1.0e-4f
#define BM_TRANSPORT_MAX_CELL 1.0e4f
#define BM_TRANSPORT_MAX_ABS 1.0e9f
#define BM_TRANSPORT_MAX_SIGMA 1.0e6f
#define BM_TRANSPORT_MAX_VALUE 1.0e18f
#define BM_TRANSPORT_MAX_MEAN_EVENTS 65536.0f
#define BM_TRANSPORT_MAX_EVENTS 65536u
#define BM_TRANSPORT_MAX_GROUPS 8u
#define BM_TRANSPORT_MAX_MATERIALS 256u
#define BM_TRANSPORT_MAX_GENERATIONS 1024u
#define BM_TRANSPORT_MAX_ANGLES 80u
#define BM_TRANSPORT_SN_MAX_ENTRIES (1u << 31)  // cells * n_angles
#define BM_TRANSPORT_FLD_MAX_ENTRIES (1u << 28) // cells * n_groups
#define BM_TRANSPORT_MAX_ITERS 1024u
#define BM_TRANSPORT_MAX_STEPS 4096u
#define BM_TRANSPORT_FLD_MAX_KAPPA 1.0e12f
#define BM_TRANSPORT_SUMMARY_WORDS 6u
#define BM_TRANSPORT_TALLY_FLOATS 16u
#define BM_TRANSPORT_KEFF_COLUMNS 4u
#define BM_TRANSPORT_ENTROPY_BINS 8u

typedef enum bm_transport_mode {
    BM_TRANSPORT_AUTO = 0,
    BM_TRANSPORT_GPU = 1,
    BM_TRANSPORT_CPU = 2,
    BM_TRANSPORT_HETERO = 3
} bm_transport_mode;

typedef enum bm_transport_bc {
    BM_TRANSPORT_VACUUM = 0,   // particles leave; no flux enters
    BM_TRANSPORT_REFLECT = 1,  // specular walls; zero diffusive flux
    BM_TRANSPORT_PERIODIC = 2  // diffusion only
} bm_transport_bc;

typedef struct bm_transport_grid {
    uint32_t nx, ny, nz; // each in [1, BM_TRANSPORT_MAX_GRID_DIM]
    float dx, dy, dz;    // each in [BM_TRANSPORT_MIN_CELL, MAX_CELL]
} bm_transport_grid;

// ---------------------------------------------------------------------------
// 1. Ray optical depth
//
// rays [n, 8] = (ox, oy, oz, t_min, dx, dy, dz, t_max): the segment
// o + t d / |d|, t_min <= t <= t_max (|o| components and t_max at most
// BM_TRANSPORT_MAX_ABS, 0 <= t_min <= t_max, |d| > 0). sigma_t [cells] is the
// extinction coefficient, 0 <= sigma_t <= BM_TRANSPORT_MAX_SIGMA; it is zero
// outside the box. out [n, 4] receives
//   [0] tau = integral of sigma_t along the segment, by an Amanatides-Woo
//       walk through the voxels,
//   [1] T = exp(-tau),
//   [2] the ratio-tracking estimate of T: the product of 1 - sigma_t /
//       sigma_major over tentative collisions spaced Exp(sigma_major),
//   [3] the arc length t of the first real collision of Woodcock delta
//       tracking (a tentative collision at x is real with probability
//       sigma_t(x) / sigma_major), or -1 when the ray leaves the segment
//       first, so P(out[3] < 0) = T.
// Without BM_TRANSPORT_RAY_TRACK, [2] = T and [3] = -1. With it, sigma_major
// > 0 must bound every sigma_t and sigma_major times the box diagonal must
// be at most BM_TRANSPORT_MAX_MEAN_EVENTS.
// ---------------------------------------------------------------------------

#define BM_TRANSPORT_RAY_TRACK (1u << 0)

typedef struct bm_transport_ray_params {
    bm_transport_grid grid;
    float sigma_major;
    uint64_t seed;
    uint32_t threads; // CPU threads, 0 -> all performance cores
    uint32_t flags;
} bm_transport_ray_params;

// ---------------------------------------------------------------------------
// 2. Monte Carlo photon transport
//
// medium [cells, 4] = (sigma_a, sigma_s, g, eta): absorption and scattering
// coefficients (sigma_a + sigma_s <= sigma_major), the Henyey-Greenstein
// asymmetry |g| <= 0.99 and the emission density eta >= 0. n photon
// packets of weight w0 = power / n start from the source:
//   POINT  at source, isotropic,
//   BEAM   at source along beam_dir (inside the box or on its wall),
//   VOLUME in cell c with probability proportional to eta_c (resolved to
//          2^-20 of the brightest cell), uniform in the cell, isotropic,
//          by systematic sampling over the photon index.
// A packet flies Exp(sigma_major) between tentative collisions; one at x is
// real with probability (sigma_a + sigma_s)(x) / sigma_major. At a real
// collision the packet keeps w sigma_s / (sigma_a + sigma_s) (implicit
// capture; the rest is absorbed) and scatters by Henyey-Greenstein:
//   cos(theta) = (1 + g^2 - ((1 - g^2) / (1 - g + 2 g xi))^2) / (2 g).
// With rr_weight > 0 a packet whose weight falls below rr_weight w0 survives
// with probability w / (rr_weight w0) at weight rr_weight w0. A packet that
// leaves the box escapes; one alive after max_events real collisions
// survives. The walls are vacuum.
//
// flux [cells] receives the track-length estimate of the scalar flux, the
// sum of w * (path length in the cell) / (cell volume). tally [16] receives
// eight (hi, lo) float pairs, hi + lo the value:
//   [0] emitted, [2] absorbed, [4] escaped, [6] survived,
//   [8] roulette gain minus loss, so emitted + roulette = absorbed +
//       escaped + survived,
//   [10] the next-event estimate of the flux at the point detector: at the
//        source (POINT, VOLUME) and at each real collision, w p(Omega_det)
//        exp(-tau(x, det)) / max(|x - det|, h / 2)^2, h the smallest cell
//        side, p the emission (1 / 4 pi) or scattering phase function,
//   [12] the sum of the scattering cosines, [14] scatterings.
// With BM_TRANSPORT_MC_NEE clear, [10] is 0.
// ---------------------------------------------------------------------------

#define BM_TRANSPORT_MC_NEE (1u << 0)

typedef enum bm_transport_source {
    BM_TRANSPORT_SOURCE_POINT = 0,
    BM_TRANSPORT_SOURCE_BEAM = 1,
    BM_TRANSPORT_SOURCE_VOLUME = 2
} bm_transport_source;

typedef struct bm_transport_mc_params {
    bm_transport_grid grid;
    bm_transport_source source_kind;
    float source[3];   // POINT and BEAM: inside the box, walls included
    float beam_dir[3]; // BEAM: |beam_dir| > 0
    float detector[3]; // with BM_TRANSPORT_MC_NEE
    float power;       // in [1e-12, 1e12]
    float sigma_major; // > 0, times the box diagonal <= MAX_MEAN_EVENTS
    float rr_weight;   // 0 or in [1e-6, 1)
    uint32_t max_events; // 1..BM_TRANSPORT_MAX_EVENTS
    uint64_t seed;
    uint32_t threads;
    uint32_t flags;
} bm_transport_mc_params;

// ---------------------------------------------------------------------------
// 3. Monte Carlo k-eigenvalue power iteration
//
// mat [cells] (uint32_t) holds material indices below n_materials. xs
// [n_materials, 3 G + G^2] holds for each material, G = n_groups:
//   sigma_t[G], nu_sigma_f[G], chi[G], sigma_s[G][G] (row g: from g to g').
// sigma_s row sums must not exceed sigma_t (absorption sigma_a = sigma_t -
// row sum); chi >= 0 is normalized per material, and a material whose chi
// sums to 0 emits in group 0; every group needs some material with sigma_t >
// 0. Scattering is isotropic.
//
// src [n, 3] holds the source sites of the first generation. Each of n_gen
// generations runs n histories: history i starts at site i in a group drawn
// from chi of the material there and flies by Woodcock delta tracking with
// the group majorant (the largest sigma_t of the group) until it is absorbed
// or leaks (VACUUM) or after BM_TRANSPORT_MAX_EVENTS real collisions; REFLECT
// mirrors it at the walls. At each collision it scores f = nu_sigma_f /
// sigma_t. Its fission weight W_i is the sum of its f, and its site is one
// of its collisions picked with probability f / W_i. The next generation's
// sites are n draws from these sites by systematic sampling over integer
// weights q_i = floor(1024 W_i + xi_i) and exact 64-bit prefix sums.
// gen_out [n_gen, 4] receives per generation
//   [0] k collision estimate (sum W_i / n),
//   [1] k track-length estimate (sum nu_sigma_f * path / n),
//   [2] Shannon entropy (bits) of the generation's sites on a mesh of
//       min(n_axis, BM_TRANSPORT_ENTROPY_BINS) boxes per axis,
//   [3] the fraction of histories that leaked.
// src ends holding the sites for the generation after the last. A
// generation with no fission returns BM_ERR_RANGE.
// ---------------------------------------------------------------------------

typedef struct bm_transport_keff_params {
    bm_transport_grid grid;
    uint32_t n_groups;    // 1..BM_TRANSPORT_MAX_GROUPS
    uint32_t n_materials; // 1..BM_TRANSPORT_MAX_MATERIALS
    uint32_t n_gen;       // 1..BM_TRANSPORT_MAX_GENERATIONS
    bm_transport_bc bc;   // VACUUM or REFLECT
    uint64_t seed;
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_transport_keff_params;

// ---------------------------------------------------------------------------
// 4. Discrete ordinates
//
// One-group transport with isotropic scattering,
//   mu d psi/dx + eta d psi/dy + xi d psi/dz + sigma_t psi = sigma_s phi + Q,
//   phi = sum_m w_m psi_m, sum_m w_m = 1,
// on the level-symmetric S_N quadrature of the given order (2, 4, 6, 8:
// 8, 24, 48, 80 directions; bm_transport_sn_quadrature lists them, octant
// by octant, octant bits 0, 1, 2 the signs of mu, eta, xi). Each cell
// balance is closed by diamond difference (psi_out = 2 psi - psi_in) or step
// differencing (psi_out = psi):
//   psi = (Q_m + sum_a c_a |Omega_a| psi_in,a / d_a) /
//         (sigma_t + sum_a c_a |Omega_a| / d_a), c = 2 (DD) or 1 (step).
// The walls are vacuum. Each source iteration sweeps all directions from
// phi of the previous one, cells in hyperplanes i + j + k = p in each
// octant's sweep order. phi holds the initial guess and ends with the last
// iterate. Iteration stops after n_iters sweeps, or once
// max |phi_new - phi_old| <= tol max |phi_new| (tol > 0).
// sigma_t [cells], sigma_s [cells] with 0 <= sigma_s <= sigma_t <=
// BM_TRANSPORT_MAX_SIGMA. q [cells], or [n_angles, cells] with
// BM_TRANSPORT_SN_ANISO, and phi bounded by BM_TRANSPORT_MAX_VALUE. psi
// (optional) receives the cell-average angular flux of the last sweep,
// [n_angles, cells]. cells * n_angles is at most BM_TRANSPORT_SN_MAX_ENTRIES.
// ---------------------------------------------------------------------------

#define BM_TRANSPORT_SN_ANISO (1u << 0)

typedef enum bm_transport_sn_scheme {
    BM_TRANSPORT_SN_DD = 0,
    BM_TRANSPORT_SN_STEP = 1
} bm_transport_sn_scheme;

typedef struct bm_transport_sn_params {
    bm_transport_grid grid;
    uint32_t order; // 2, 4, 6 or 8
    bm_transport_sn_scheme scheme;
    uint32_t n_iters; // 1..BM_TRANSPORT_MAX_ITERS
    float tol;        // 0 (run n_iters) or in (0, 1)
    uint32_t threads;
    uint32_t flags;
} bm_transport_sn_params;

// Fills dirs [n_angles, 4] with (mu, eta, xi, w) and *n_angles; dirs may be
// NULL to get the count.
bm_status bm_transport_sn_quadrature(uint32_t order, float *dirs,
                                     uint32_t *n_angles);

// ---------------------------------------------------------------------------
// 5. Flux-limited diffusion
//
// n_steps backward-Euler steps of
//   dE/dt - div(D grad E) + c sigma_a E = q
// for each of G independent groups (the caller folds emission, for example
// c sigma_a a T^4 b_g, into q). D on the face between neighboring cells is
// c lambda(R) / sigma with sigma and E the face means, R = |dE| / (h sigma
// E) and the limiter
//   NONE:  lambda = 1/3,
//   LP:    lambda = (coth R - 1/R) / R    (Levermore-Pomraning),
//   LARSEN: lambda = 1 / sqrt(9 + R^2),
// evaluated from E at the start of the step, so |F| = D |dE| / h <= c E on
// every face. Each step solves the 7-point system by Jacobi-preconditioned
// conjugate gradients to a relative residual tol (at most max_iters
// iterations) and clamps E at 0. An encoded step dispatches max_iters
// iterations whose work drops to nothing once every group converges; a
// synchronous call encodes about the iterations the last call of the same
// shape needed and runs again with max_iters if a step falls short, so both
// give the same E. kappa = dt D / h^2 and dt c sigma_a must be at most
// BM_TRANSPORT_FLD_MAX_KAPPA. REFLECT walls carry no flux; PERIODIC wraps.
// e [G, cells] in place, 0 <= e <= BM_TRANSPORT_MAX_VALUE. sigma_a and
// sigma_t [G, cells] with 0 <= sigma_a <= sigma_t, 1e-6 <= sigma_t <=
// BM_TRANSPORT_MAX_SIGMA, and G * cells at most
// BM_TRANSPORT_FLD_MAX_ENTRIES. q [G, cells] optional, 0 <= q <=
// BM_TRANSPORT_MAX_VALUE. flux (optional) [G, 3, cells] receives F on the
// +x, +y and +z faces of each cell from the final E.
// ---------------------------------------------------------------------------

typedef enum bm_transport_limiter {
    BM_TRANSPORT_LIMITER_NONE = 0,
    BM_TRANSPORT_LIMITER_LP = 1,
    BM_TRANSPORT_LIMITER_LARSEN = 2
} bm_transport_limiter;

typedef struct bm_transport_fld_params {
    bm_transport_grid grid;
    uint32_t n_groups;  // 1..BM_TRANSPORT_MAX_GROUPS
    uint32_t n_steps;   // 1..BM_TRANSPORT_MAX_STEPS
    uint32_t max_iters; // 1..BM_TRANSPORT_MAX_ITERS
    bm_transport_limiter limiter;
    bm_transport_bc bc; // REFLECT or PERIODIC
    float c;            // in (0, 1e12]
    float dt;           // in (0, 1e12]
    float tol;          // in [1e-7, 1)
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_transport_fld_params;

// Optional diagnostics from the synchronous calls. Pass NULL in hot loops.
//   gpu_items, cpu_items: the work each side ran: rays, photons, histories
//     per generation, S_N directions, or diffusion cells.
//   iterations: S_N sweeps run, PCG iterations (per step the most of any
//     group, summed), or generations.
//   events: rays with a real collision; photons that survived (stopped
//     alive at max_events or at 2^20 tentative collisions); histories
//     stopped at BM_TRANSPORT_MAX_EVENTS real or 2^20 tentative
//     collisions; diffusion steps whose PCG reached max_iters before
//     converging.
//   residual: the last S_N relative change, or the largest final PCG
//     relative residual.
//   totals:
//     ray:  [0] sum tau, [1] sum T, [2] sum ratio estimates.
//     mc:   the tally values [0] emitted .. [7] scatterings (pairs summed).
//     keff: [0..3] the last generation's row, [4] and [5] the mean k
//           collision and track-length estimates over the generations.
//     sn:   [0] leakage through the walls, [1] absorption sum (sigma_t -
//           sigma_s) phi V, [2] source sum Q V (sum_m w_m Q_m for ANISO),
//           [3] sum sigma_s (phi_prev - phi) V, phi_prev the iterate the
//           last sweep scattered from; [0] + [1] = [2] + [3].
//     fld:  [0] sum E V after, [1] before.
typedef struct bm_transport_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t events;
    float residual;
    double totals[8];
    double gpu_ns;
} bm_transport_info;

// Pure validators.
bm_status bm_transport_grid_check(const bm_transport_grid *grid);
bm_status bm_transport_ray_params_check(const bm_transport_ray_params *p);
bm_status bm_transport_mc_params_check(const bm_transport_mc_params *p);
bm_status bm_transport_keff_params_check(const bm_transport_keff_params *p);
bm_status bm_transport_sn_params_check(const bm_transport_sn_params *p);
bm_status bm_transport_fld_params_check(const bm_transport_fld_params *p);

// ---------------------------------------------------------------------------
// CPU API (performance cores, normal-mode NEON). Safe for concurrent callers
// sharing no outputs. Outputs may not overlap inputs or each other, except
// the in-place src, phi and e.
// ---------------------------------------------------------------------------

bm_status bm_cpu_transport_ray_tau_f32(uint32_t n, const float *rays,
                                       const float *sigma_t, float *out,
                                       const bm_transport_ray_params *params,
                                       bm_transport_info *info);

bm_status bm_cpu_transport_mc_radiative_f32(
    uint32_t n, const float *medium, float *flux, float *tally,
    const bm_transport_mc_params *params, bm_transport_info *info);

bm_status bm_cpu_transport_mc_keff_f32(uint32_t n, const uint32_t *mat,
                                       const float *xs, float *src,
                                       float *gen_out,
                                       const bm_transport_keff_params *params,
                                       bm_transport_info *info);

bm_status bm_cpu_transport_sn_sweep_f32(const float *sigma_t,
                                        const float *sigma_s, const float *q,
                                        float *phi, float *psi,
                                        const bm_transport_sn_params *params,
                                        bm_transport_info *info);

bm_status bm_cpu_transport_fld_step_f32(float *e, const float *sigma_a,
                                        const float *sigma_t, const float *q,
                                        float *flux,
                                        const bm_transport_fld_params *params,
                                        bm_transport_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine API
// (void * takes bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_transport bm_gpu_transport;

// Creates a thread-safe engine. device and queue may be NULL; both given
// requires queue.device == device. Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached library.
bm_status bm_gpu_transport_create(void *device, void *queue,
                                  bm_transport_mode mode,
                                  bm_gpu_transport **out, char *message,
                                  size_t message_size);

void bm_gpu_transport_free(bm_gpu_transport *ctx);

// Fixes the BM_TRANSPORT_HETERO GPU share of the work in (0, 1), or
// restores the adaptive per-shape split when gpu_frac == 0. The adaptive
// mode refits the split from measured GPU and CPU rates, times the GPU alone
// and the CPU alone against it, and recalibrates every 64 calls.
bm_status bm_gpu_transport_set_split(bm_gpu_transport *ctx, float gpu_frac);

// Composable encoders onto the caller's command buffer. Buffers may be
// private or shared; offsets are 4-byte aligned. Bounds, overlaps, and
// pipeline threadgroup limits are checked and all scratch is allocated
// before any encoder opens, and scratch recycles through a per-slot
// MTLSharedEvent pool with no completion handlers. Optional buffers take
// nil. summary_buf (optional, BM_TRANSPORT_SUMMARY_WORDS uint32_t words)
// receives
//   [0] items (rays, photons, histories per generation, or cells),
//   [1] non-finite values seen,
//   [2] 0 = BM_OK, 1 = BM_ERR_NONFINITE, 2 = BM_ERR_RANGE,
//   [3] iterations, [4] float bits of the residual, [5] events,
// as bm_transport_info describes them. Exact output bytes written (nothing
// past off + bytes is touched):
//   ray:  out n*16
//   mc:   flux cells*4, tally 64
//   keff: src n*12, gen_out n_gen*16
//   sn:   phi cells*4, psi n_angles*cells*4
//   fld:  e G*cells*4, flux G*cells*12

bm_status bm_gpu_transport_ray_tau_f32_encode(
    bm_gpu_transport *ctx, void *cb, uint32_t n, void *rays_buf,
    size_t rays_off, void *sigma_buf, size_t sigma_off, void *out_buf,
    size_t out_off, void *summary_buf, size_t summary_off,
    const bm_transport_ray_params *params);

bm_status bm_gpu_transport_mc_radiative_f32_encode(
    bm_gpu_transport *ctx, void *cb, uint32_t n, void *medium_buf,
    size_t medium_off, void *flux_buf, size_t flux_off, void *tally_buf,
    size_t tally_off, void *summary_buf, size_t summary_off,
    const bm_transport_mc_params *params);

bm_status bm_gpu_transport_mc_keff_f32_encode(
    bm_gpu_transport *ctx, void *cb, uint32_t n, void *mat_buf,
    size_t mat_off, void *xs_buf, size_t xs_off, void *src_buf,
    size_t src_off, void *gen_buf, size_t gen_off, void *summary_buf,
    size_t summary_off, const bm_transport_keff_params *params);

bm_status bm_gpu_transport_sn_sweep_f32_encode(
    bm_gpu_transport *ctx, void *cb, void *sigt_buf, size_t sigt_off,
    void *sigs_buf, size_t sigs_off, void *q_buf, size_t q_off,
    void *phi_buf, size_t phi_off, void *psi_buf, size_t psi_off,
    void *summary_buf, size_t summary_off,
    const bm_transport_sn_params *params);

bm_status bm_gpu_transport_fld_step_f32_encode(
    bm_gpu_transport *ctx, void *cb, void *e_buf, size_t e_off,
    void *siga_buf, size_t siga_off, void *sigt_buf, size_t sigt_off,
    void *q_buf, size_t q_off, void *flux_buf, size_t flux_off,
    void *summary_buf, size_t summary_off,
    const bm_transport_fld_params *params);

// Synchronous calls in ctx's mode. BM_TRANSPORT_CPU and BM_TRANSPORT_HETERO
// reject a private buffer in any active slot with BM_ERR_ARG;
// BM_TRANSPORT_GPU and BM_TRANSPORT_AUTO run private buffers on the GPU.
// BM_TRANSPORT_HETERO splits rays and photons by index at points that keep
// GPU and CPU outputs off shared 128-byte lines (the CPU adds its flux
// tally into flux after the GPU finishes) and S_N sweeps by direction (each
// side sums its own scalar flux; the CPU merges them after every sweep, and
// a call with psi runs on the GPU alone); k-eigenvalue and diffusion run on
// the GPU in one command buffer under BM_TRANSPORT_HETERO.

bm_status bm_gpu_transport_ray_tau_f32(bm_gpu_transport *ctx, uint32_t n,
                                       void *rays_buf, void *sigma_buf,
                                       void *out_buf,
                                       const bm_transport_ray_params *params,
                                       bm_transport_info *info);

bm_status bm_gpu_transport_mc_radiative_f32(
    bm_gpu_transport *ctx, uint32_t n, void *medium_buf, void *flux_buf,
    void *tally_buf, const bm_transport_mc_params *params,
    bm_transport_info *info);

bm_status bm_gpu_transport_mc_keff_f32(bm_gpu_transport *ctx, uint32_t n,
                                       void *mat_buf, void *xs_buf,
                                       void *src_buf, void *gen_buf,
                                       const bm_transport_keff_params *params,
                                       bm_transport_info *info);

bm_status bm_gpu_transport_sn_sweep_f32(bm_gpu_transport *ctx,
                                        void *sigt_buf, void *sigs_buf,
                                        void *q_buf, void *phi_buf,
                                        void *psi_buf,
                                        const bm_transport_sn_params *params,
                                        bm_transport_info *info);

bm_status bm_gpu_transport_fld_step_f32(bm_gpu_transport *ctx, void *e_buf,
                                        void *siga_buf, void *sigt_buf,
                                        void *q_buf, void *flux_buf,
                                        const bm_transport_fld_params *params,
                                        bm_transport_info *info);

#ifdef __cplusplus
}
#endif

#endif
