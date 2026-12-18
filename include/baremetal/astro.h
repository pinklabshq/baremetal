// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_ASTRO_H
#define BAREMETAL_ASTRO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Satellite astrodynamics on the 10-core NEON CPU, the runtime-compiled Metal
// GPU (MTLMathModeSafe), and both at once over unified memory, with no Apple
// compute framework underneath:
//
//   1. Universal-variable Kepler propagation (bm_{cpu,gpu}_astro_kepler_f32):
//      two-body (r0, v0, dt) -> (r1, v1) for elliptic, parabolic, and
//      hyperbolic orbits by Laguerre-Conway iteration on Stumpff functions and
//      Lagrange f, g, fdot, gdot coefficients, with an optional analytic 6x6
//      state transition matrix d(r1, v1) / d(r0, v0).
//   2. Gravity-field propagation (bm_{cpu,gpu}_astro_propagate_f32): central
//      gravity + J2/J3/J4 zonal + c22/s22 tesseral harmonics + exponential
//      atmospheric drag, fixed-step 4th-order Yoshida symplectic or RK4, with
//      compensated (hi + lo float pairs) position and velocity accumulation.
//   3. Izzo (2015) Lambert targeting (bm_{cpu,gpu}_astro_lambert_f32):
//      (r1, r2, tof) -> (v1, v2), prograde or retrograde, zero or multiple
//      revolutions, by third-order Householder iteration on Izzo's x.
//   4. Conjunction screening (bm_{cpu,gpu}_astro_conjunction_f32): every
//      primary x catalog pair over [0, t_window], apogee/perigee and
//      per-interval convex-hull filters, cubic Hermite closest approach (time
//      and miss distance), and the isotropic 2D B-plane collision probability
//      (Foster's radial integral by Gauss-Legendre quadrature).
//   5. Batch orbit determination (bm_{cpu,gpu}_astro_batch_od_f32):
//      Levenberg-Marquardt least squares for the epoch state of each satellite
//      from ground-station range, range-rate, azimuth, and elevation, with
//      measurement Jacobians through the analytic state transition matrix,
//      and the 6x6 epoch covariance.
//
// BM_ASTRO_HETERO splits Kepler, gravity-field propagation, Lambert, and batch
// orbit determination between the GPU and the CPU on 128-byte cache-line
// boundaries of every output, at a GPU share calibrated per shape. A call
// whose balanced GPU share is below 10% runs on the CPU and one above 92% on
// the GPU. Calibration also times the faster side alone, and a split is used
// only when it is at least 15% faster than that side on adjacent calls. The
// path not in use is probed every 16th call (the single side) or every 64th
// (the split). Conjunction screening runs on the GPU in that mode.
//
// Layout and conventions:
//   - A state is 6 float32: x, y, z, vx, vy, vz (AoS, 24 bytes per item); a
//     position is 3 float32 (12 bytes per item). Any consistent length and
//     time scale works (km, km/s, s with mu in km^3/s^2, or canonical).
//   - The z axis is the body's rotation and symmetry axis; theta0 + omega * t
//     is the angle of the body-fixed x axis at time t.
//   - Every _encode buffer offset must be 4-byte aligned (off = 4 works on
//     every slot). Buffers may be MTLStorageModePrivate or Shared.
//   - Every _encode API takes an optional 16-byte summary buffer (4 floats);
//     summary_out[3] is 0.0f for BM_OK, 1.0f for BM_ERR_NONFINITE, and 2.0f
//     for BM_ERR_RANGE. A non-finite input or result outranks a range error.

#define BM_ASTRO_MAX_THREADS 16u
#define BM_ASTRO_MAX_ITEMS (1u << 24)
#define BM_ASTRO_MAX_STEPS (1u << 20)
#define BM_ASTRO_MAX_REVS 32u
#define BM_ASTRO_MAX_OBJECTS (1u << 22)
#define BM_ASTRO_MAX_INTERVALS 256u
#define BM_ASTRO_MAX_EVENTS 1024u
#define BM_ASTRO_MAX_OBS 1024u
#define BM_ASTRO_MAX_STATIONS 256u
#define BM_ASTRO_MAX_OD_ITERS 64u
#define BM_ASTRO_STATE_FLOATS 6u
#define BM_ASTRO_STM_FLOATS 36u
#define BM_ASTRO_OBS_FLOATS 6u
#define BM_ASTRO_EVENT_FLOATS 4u
#define BM_ASTRO_OD_STATS_FLOATS 4u
#define BM_ASTRO_SUMMARY_FLOATS 4u

// Execution placement for bm_gpu_astro. BM_ASTRO_AUTO runs a call on the CPU
// when its estimated work is small and no buffer is MTLStorageModePrivate,
// and on the GPU otherwise; it never splits a call.
typedef enum bm_astro_mode {
    BM_ASTRO_AUTO = 0,
    BM_ASTRO_GPU = 1,
    BM_ASTRO_CPU = 2,
    BM_ASTRO_HETERO = 3
} bm_astro_mode;

// Integrator for bm_*_astro_propagate_f32. AUTO picks RK4 when drag is on
// (rho0 > 0) and Yoshida otherwise; YOSHIDA4 with drag is BM_ERR_ARG.
typedef enum bm_astro_integrator {
    BM_ASTRO_INTEG_AUTO = 0,
    BM_ASTRO_INTEG_YOSHIDA4 = 1,
    BM_ASTRO_INTEG_RK4 = 2
} bm_astro_integrator;

// Operation flags (unknown bits return BM_ERR_ARG).
enum {
    // lambert: clockwise transfer about +z.
    BM_ASTRO_LAMBERT_RETROGRADE = 1u << 0,
    // lambert, revs > 0: the right-branch solution (Izzo's naming).
    BM_ASTRO_LAMBERT_RIGHT_BRANCH = 1u << 1,

    // batch_od measurement types; 0 selects all three.
    BM_ASTRO_OD_RANGE = 1u << 0,
    BM_ASTRO_OD_RANGE_RATE = 1u << 1,
    BM_ASTRO_OD_ANGLES = 1u << 2
};

// Per-call controls. NULL selects defaults (threads = 0 uses every
// performance core; flags must be 0).
typedef struct bm_astro_params {
    uint32_t threads;
    uint32_t flags;
} bm_astro_params;

// ---------------------------------------------------------------------------
// Operation descriptors
// ---------------------------------------------------------------------------

// Two-body propagation of n states over per-item dt (any sign).
// - n in [1, BM_ASTRO_MAX_ITEMS]; mu > 0 and finite; flags = 0.
typedef struct bm_astro_kepler_desc {
    uint32_t n;
    uint32_t flags;
    float mu;
} bm_astro_kepler_desc;

// Gravity-field propagation of n states over n_steps fixed steps of dt.
// - n in [1, BM_ASTRO_MAX_ITEMS]; n_steps in [1, BM_ASTRO_MAX_STEPS].
// - dt, mu, r_eq finite with dt != 0, mu > 0, r_eq > 0; j2, j3, j4, c22, s22,
//   omega, theta0, h0 finite; rho0 >= 0 (0 disables drag); scale_h > 0 when
//   rho0 > 0. Drag reads a per-item ballistic coefficient Cd * A / m >= 0 and
//   acts on the velocity relative to an atmosphere co-rotating at omega.
// - Results are BM_ERR_RANGE when a satellite comes within r_eq / 2 of the
//   centre.
typedef struct bm_astro_propagate_desc {
    uint32_t n;
    uint32_t n_steps;
    bm_astro_integrator integrator;
    uint32_t flags;
    float dt;
    float mu;
    float r_eq;
    float j2;
    float j3;
    float j4;
    float c22;
    float s22;
    float omega;
    float theta0;
    float rho0;
    float h0;
    float scale_h;
} bm_astro_propagate_desc;

// Lambert transfers r1 -> r2 in tof > 0 with revs complete revolutions.
// - n in [1, BM_ASTRO_MAX_ITEMS]; revs in [0, BM_ASTRO_MAX_REVS]; mu > 0.
// - flags: BM_ASTRO_LAMBERT_RETROGRADE, BM_ASTRO_LAMBERT_RIGHT_BRANCH (the
//   latter only with revs > 0).
// - An item with collinear r1, r2, tof <= 0, or tof below the minimum for revs
//   makes the call BM_ERR_RANGE and gets zero velocities.
typedef struct bm_astro_lambert_desc {
    uint32_t n;
    uint32_t revs;
    uint32_t flags;
    float mu;
} bm_astro_lambert_desc;

// Conjunction screening of n_primary x n_catalog pairs over [0, t_window]:
// both sets are propagated as two-body orbits and sampled at n_intervals + 1
// equally spaced times; each interval is a cubic Hermite segment. A pair is an
// event when its closest approach over the window is below threshold.
// - n_primary, n_catalog in [1, BM_ASTRO_MAX_OBJECTS]; n_intervals in
//   [1, BM_ASTRO_MAX_INTERVALS]; max_events in [1, BM_ASTRO_MAX_EVENTS].
// - mu, t_window, threshold > 0; hard_body_radius >= 0; sigma > 0 (the 1-sigma
//   isotropic position uncertainty of an object without its own sigma).
// - The sampled ephemerides need (n_primary + n_catalog) * (n_intervals + 1) *
//   48 bytes of scratch, at most 1 GiB, and n_primary * max_events is at most
//   2^28 (BM_ERR_RANGE beyond either).
typedef struct bm_astro_conjunction_desc {
    uint32_t n_primary;
    uint32_t n_catalog;
    uint32_t n_intervals;
    uint32_t max_events;
    uint32_t flags;
    float mu;
    float t_window;
    float threshold;
    float hard_body_radius;
    float sigma;
} bm_astro_conjunction_desc;

// Batch orbit determination of n_batch epoch states (t = 0) from n_obs
// observations each.
// - n_batch in [1, BM_ASTRO_MAX_ITEMS]; n_obs in [2, BM_ASTRO_MAX_OBS];
//   n_stations in [1, BM_ASTRO_MAX_STATIONS]; max_iter in
//   [1, BM_ASTRO_MAX_OD_ITERS].
// - flags: any of BM_ASTRO_OD_RANGE, BM_ASTRO_OD_RANGE_RATE,
//   BM_ASTRO_OD_ANGLES (0 = all); the selected types must give at least 6
//   measurements per satellite.
// - mu > 0; omega, theta0 finite; each sigma > 0; lambda0 >= 0 (0 picks
//   1e-3); tol >= 0 stops when the accepted cost falls by less than
//   tol * cost, or a rejected step raises it by no more than rounding. The
//   float32 GPU path uses max(tol, 1e-6).
typedef struct bm_astro_od_desc {
    uint32_t n_batch;
    uint32_t n_obs;
    uint32_t n_stations;
    uint32_t max_iter;
    uint32_t flags;
    float mu;
    float omega;
    float theta0;
    float sigma_range;
    float sigma_range_rate;
    float sigma_angle;
    float lambda0;
    float tol;
} bm_astro_od_desc;

// ---------------------------------------------------------------------------
// Optional diagnostics (pass NULL in hot GPU loops: info forces a wait on the
// command buffer to read its timestamps)
// ---------------------------------------------------------------------------

typedef struct bm_astro_kepler_info {
    double max_lagrange_residual; // max |f * gdot - fdot * g - 1|
    double max_energy_drift;      // max |E1 - E0| / |E0|
    double max_momentum_drift;    // max |h1 - h0| / |h0|
    uint32_t max_iterations;
    uint32_t pad0;
    double gpu_ns;
} bm_astro_kepler_info;

typedef struct bm_astro_propagate_info {
    double max_energy_drift; // max relative drift of E - omega * h_z
    double max_hz_drift;     // max |h_z1 - h_z0| / |h0|
    double min_radius;
    double gpu_ns;
} bm_astro_propagate_info;

typedef struct bm_astro_lambert_info {
    uint32_t max_iterations;
    uint32_t failed;
    double max_v1;
    double max_v2;
    double gpu_ns;
} bm_astro_lambert_info;

typedef struct bm_astro_conjunction_info {
    uint64_t events;   // pairs below threshold (stored or not)
    uint32_t overflow; // primaries with more events than max_events
    uint32_t pad0;
    double min_miss;   // smallest miss distance found (INFINITY if none)
    double max_pc;
    double gpu_ns;
} bm_astro_conjunction_info;

typedef struct bm_astro_od_info {
    double max_initial_cost;
    double max_final_cost; // cost = sum of squared normalised residuals
    uint32_t max_iterations;
    uint32_t not_converged;
    double gpu_ns;
} bm_astro_od_info;

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

bm_status bm_astro_params_check(const bm_astro_params *params);
bm_status bm_astro_kepler_desc_check(const bm_astro_kepler_desc *desc);
bm_status bm_astro_propagate_desc_check(const bm_astro_propagate_desc *desc);
bm_status bm_astro_lambert_desc_check(const bm_astro_lambert_desc *desc);
bm_status
bm_astro_conjunction_desc_check(const bm_astro_conjunction_desc *desc);
bm_status bm_astro_od_desc_check(const bm_astro_od_desc *desc);

// ---------------------------------------------------------------------------
// CPU API (10 performance cores). Thread-safe for callers with disjoint
// outputs. Inputs and outputs must not overlap.
// ---------------------------------------------------------------------------

// - state_in, state_out: [n * 6]; dt: [n].
// - stm_out: optional [n * 36] row-major d(r1, v1) / d(r0, v0).
bm_status bm_cpu_astro_kepler_f32(const bm_astro_kepler_desc *desc,
                                  const float *state_in, const float *dt,
                                  float *state_out, float *stm_out,
                                  const bm_astro_params *params,
                                  bm_astro_kepler_info *info);

// - state_in, state_out: [n * 6]; bc: [n] ballistic coefficients, required
//   when rho0 > 0 and ignored otherwise.
bm_status bm_cpu_astro_propagate_f32(const bm_astro_propagate_desc *desc,
                                     const float *state_in, const float *bc,
                                     float *state_out,
                                     const bm_astro_params *params,
                                     bm_astro_propagate_info *info);

// - r1, r2, v1_out, v2_out: [n * 3]; tof: [n].
bm_status bm_cpu_astro_lambert_f32(const bm_astro_lambert_desc *desc,
                                   const float *r1, const float *r2,
                                   const float *tof, float *v1_out,
                                   float *v2_out,
                                   const bm_astro_params *params,
                                   bm_astro_lambert_info *info);

// - primary: [n_primary * 6]; catalog: [n_catalog * 6] epoch states.
// - primary_sigma, catalog_sigma: optional [n] 1-sigma position
//   uncertainties (> 0); NULL uses desc->sigma.
// - event_count: [n_primary] events of each primary (may exceed max_events:
//   the call is then BM_ERR_RANGE and the stored events are an unspecified
//   subset).
// - event_index: [n_primary * max_events] catalog indices in ascending order,
//   0xFFFFFFFF in unused slots.
// - event_data: [n_primary * max_events * 4] tca, miss distance, collision
//   probability, relative speed (zeros in unused slots).
bm_status bm_cpu_astro_conjunction_f32(
    const bm_astro_conjunction_desc *desc, const float *primary,
    const float *catalog, const float *primary_sigma,
    const float *catalog_sigma, uint32_t *event_count, uint32_t *event_index,
    float *event_data, const bm_astro_params *params,
    bm_astro_conjunction_info *info);

// - x0_guess, x0_out: [n_batch * 6] epoch states.
// - obs: [n_batch * n_obs * 6]: t, station index (an exact integer below
//   n_stations), range, range rate, azimuth (atan2(east, north)), elevation.
// - stations: [n_stations * 3] body-fixed station positions.
// - cov_out: optional [n_batch * 36] epoch covariance (row-major).
// - stats_out: optional [n_batch * 4]: initial cost, final cost, iterations,
//   converged (1.0f when the cost change fell below tol, else 0.0f).
bm_status bm_cpu_astro_batch_od_f32(const bm_astro_od_desc *desc,
                                    const float *x0_guess, const float *obs,
                                    const float *stations, float *x0_out,
                                    float *cov_out, float *stats_out,
                                    const bm_astro_params *params,
                                    bm_astro_od_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine API (void * takes bridged id<MTLDevice>,
// id<MTLCommandQueue>, id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_astro bm_gpu_astro;

// Creates a thread-safe context. device and queue may each be NULL; when both
// are given queue.device must be device. Shaders compile once per device.
bm_status bm_gpu_astro_create(void *device, void *queue, bm_astro_mode mode,
                              bm_gpu_astro **out, char *message,
                              size_t message_size);

// Releases ctx. NULL is a no-op.
void bm_gpu_astro_free(bm_gpu_astro *ctx);

// BM_ASTRO_HETERO split: gpu_frac in (0, 1) pins the GPU share, 0 restores
// adaptive per-shape calibration; anything else is BM_ERR_ARG.
bm_status bm_gpu_astro_set_split(bm_gpu_astro *ctx, float gpu_frac);

// Composable encoders. They validate everything and take their scratch
// before opening an encoder on cb, never commit it, and recycle scratch
// through per-slot MTLSharedEvents (no completion handlers). Output bytes:
//   kepler:      state_out n * 24, stm_out (opt) n * 144
//   propagate:   state_out n * 24
//   lambert:     v1_out, v2_out n * 12 each
//   conjunction: event_count n_primary * 4, event_index n_primary *
//                max_events * 4, event_data n_primary * max_events * 16
//   batch_od:    x0_out n_batch * 24, cov_out (opt) n_batch * 144,
//                stats_out (opt) n_batch * 16
//   summary (opt, every op): 16
// Summary floats 0..2: kepler max |f gdot - fdot g - 1|, max energy drift,
// max iterations; propagate max energy drift, max h_z drift, min radius;
// lambert max iterations, max |v1|, failed items; conjunction events, min
// miss distance, max probability; batch_od max final cost, max iterations,
// non-converged satellites.

bm_status bm_gpu_astro_kepler_f32_encode(
    bm_gpu_astro *ctx, void *cb, const bm_astro_kepler_desc *desc,
    void *state_in_buf, size_t state_in_off, void *dt_buf, size_t dt_off,
    void *state_out_buf, size_t state_out_off, void *stm_out_buf,
    size_t stm_out_off, void *summary_buf, size_t summary_off,
    const bm_astro_params *params);

bm_status bm_gpu_astro_propagate_f32_encode(
    bm_gpu_astro *ctx, void *cb, const bm_astro_propagate_desc *desc,
    void *state_in_buf, size_t state_in_off, void *bc_buf, size_t bc_off,
    void *state_out_buf, size_t state_out_off, void *summary_buf,
    size_t summary_off, const bm_astro_params *params);

bm_status bm_gpu_astro_lambert_f32_encode(
    bm_gpu_astro *ctx, void *cb, const bm_astro_lambert_desc *desc,
    void *r1_buf, size_t r1_off, void *r2_buf, size_t r2_off, void *tof_buf,
    size_t tof_off, void *v1_out_buf, size_t v1_out_off, void *v2_out_buf,
    size_t v2_out_off, void *summary_buf, size_t summary_off,
    const bm_astro_params *params);

bm_status bm_gpu_astro_conjunction_f32_encode(
    bm_gpu_astro *ctx, void *cb, const bm_astro_conjunction_desc *desc,
    void *primary_buf, size_t primary_off, void *catalog_buf,
    size_t catalog_off, void *primary_sigma_buf, size_t primary_sigma_off,
    void *catalog_sigma_buf, size_t catalog_sigma_off, void *event_count_buf,
    size_t event_count_off, void *event_index_buf, size_t event_index_off,
    void *event_data_buf, size_t event_data_off, void *summary_buf,
    size_t summary_off, const bm_astro_params *params);

bm_status bm_gpu_astro_batch_od_f32_encode(
    bm_gpu_astro *ctx, void *cb, const bm_astro_od_desc *desc,
    void *x0_guess_buf, size_t x0_guess_off, void *obs_buf, size_t obs_off,
    void *stations_buf, size_t stations_off, void *x0_out_buf,
    size_t x0_out_off, void *cov_out_buf, size_t cov_out_off,
    void *stats_out_buf, size_t stats_out_off, void *summary_buf,
    size_t summary_off, const bm_astro_params *params);

// Synchronous operations in ctx's mode. BM_ASTRO_CPU and BM_ASTRO_HETERO
// reject an MTLStorageModePrivate buffer in any slot with BM_ERR_ARG;
// BM_ASTRO_GPU and BM_ASTRO_AUTO run private buffers on the GPU at every
// size. Thread-safe for callers sharing ctx.

bm_status bm_gpu_astro_kepler_f32(bm_gpu_astro *ctx,
                                  const bm_astro_kepler_desc *desc,
                                  void *state_in_buf, void *dt_buf,
                                  void *state_out_buf, void *stm_out_buf,
                                  const bm_astro_params *params,
                                  bm_astro_kepler_info *info);

bm_status bm_gpu_astro_propagate_f32(bm_gpu_astro *ctx,
                                     const bm_astro_propagate_desc *desc,
                                     void *state_in_buf, void *bc_buf,
                                     void *state_out_buf,
                                     const bm_astro_params *params,
                                     bm_astro_propagate_info *info);

bm_status bm_gpu_astro_lambert_f32(bm_gpu_astro *ctx,
                                   const bm_astro_lambert_desc *desc,
                                   void *r1_buf, void *r2_buf, void *tof_buf,
                                   void *v1_out_buf, void *v2_out_buf,
                                   const bm_astro_params *params,
                                   bm_astro_lambert_info *info);

bm_status bm_gpu_astro_conjunction_f32(
    bm_gpu_astro *ctx, const bm_astro_conjunction_desc *desc,
    void *primary_buf, void *catalog_buf, void *primary_sigma_buf,
    void *catalog_sigma_buf, void *event_count_buf, void *event_index_buf,
    void *event_data_buf, const bm_astro_params *params,
    bm_astro_conjunction_info *info);

bm_status bm_gpu_astro_batch_od_f32(bm_gpu_astro *ctx,
                                    const bm_astro_od_desc *desc,
                                    void *x0_guess_buf, void *obs_buf,
                                    void *stations_buf, void *x0_out_buf,
                                    void *cov_out_buf, void *stats_out_buf,
                                    const bm_astro_params *params,
                                    bm_astro_od_info *info);

#ifdef __cplusplus
}
#endif

#endif
