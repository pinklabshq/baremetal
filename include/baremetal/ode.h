// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_ODE_H
#define BAREMETAL_ODE_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Stiff/Non-Stiff Batched ODE, Continuous Adjoint
// Neural-ODE & SDE Integrator Engine across 10-core pure normal-mode ARM64
// NEON CPU, runtime-compiled Metal GPU (MTLMathModeSafe), and unified-memory
// concurrent GPU + CPU execution (zero Apple compute framework dependencies):
//   1. Single-CB batched adaptive explicit Dormand-Prince RK45 / Tsitouras
//      5(4) (FSAL, PI step-size control) across harmonic oscillators, 2-body
//      Kepler orbits, Lorenz-63, FitzHugh-Nagumo, Lotka-Volterra, and 2-layer
//      MLP continuous-time velocity fields.
//   2. Single-CB batched stiff implicit L-stable 4-stage Rosenbrock (ROS4) and
//      L-stable 3-stage SDIRK (SDIRK34) with fused register/simdgroup pivoted
//      D x D LU across Robertson chemical kinetics, stiff Van der Pol,
//      Oregonator, and dense stiff diffusion-reaction chains (analytical or
//      central finite-difference Jacobian).
//   3. Single-CB continuous-depth Neural-ODE / Flow-Matching forward pass and
//      O(1)-activation-memory adjoint-state backpropagation (RK4 or midpoint)
//      with 48-bit Knuth TwoSum parameter-gradient accumulation across batches.
//   4. Whole-machine zero-materialization batched antithetic Milstein and
//      Euler-Maruyama SDE ensemble simulator (GBM, Ornstein-Uhlenbeck, Feller-
//      safe CIR, double-well Langevin, reverse-time diffusion Flow-SDE) using
//      bit-identical Philox4x32-10 + Box-Muller increments and 48-bit Knuth
//      TwoSum terminal mean and covariance statistics.
//
// Composable Metal _encode API conventions:
//   - All float and uint32_t buffer byte offsets must be 4-byte aligned.
//   - Every _encode API accepts optional summary_buf (16 bytes, 4 floats) with
//     distinct error codes in summary_out[3]:
//       0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.
//   - Packed 2-layer MLP velocity weights layout (length 2*H*D + 2*H + D):
//       W1[H, D] row-major, wt[H], b1[H], W2[D, H] row-major, b2[D].

#define BM_ODE_MAX_THREADS 16u
#define BM_ODE_RK45_MAX_DIM 32u
#define BM_ODE_STIFF_MAX_DIM 32u
#define BM_ODE_ADJOINT_MAX_DIM 256u
#define BM_ODE_ADJOINT_MAX_HIDDEN 256u
#define BM_ODE_ADJOINT_MAX_STEPS 4096u
#define BM_ODE_SDE_MAX_DIM 16u
#define BM_ODE_SDE_MAX_STEPS 100000u
#define BM_ODE_MAX_ADAPTIVE_STEPS 1000000u
#define BM_ODE_SYS_PARAM_STRIDE 4u
#define BM_ODE_SUMMARY_FLOATS 4u

// Operation flag bits (validated per operation; unknown bits return BM_ERR_ARG).
#define BM_ODE_FLAG_FD_JACOBIAN (1u << 0)
#define BM_ODE_FLAG_SHARED_PARAMS (1u << 1)
#define BM_ODE_FLAG_ANTITHETIC (1u << 2)

// Execution placement for bm_gpu_ode.
typedef enum bm_ode_mode {
    BM_ODE_AUTO = 0,
    BM_ODE_GPU = 1,
    BM_ODE_CPU = 2,
    BM_ODE_HETERO = 3
} bm_ode_mode;

// Per-trajectory status codes written to optional status_out[B].
typedef enum bm_ode_traj_status {
    BM_ODE_STATUS_OK = 0,
    BM_ODE_STATUS_MAX_STEPS = 1,
    BM_ODE_STATUS_STEP_UNDERFLOW = 2,
    BM_ODE_STATUS_NONFINITE = 3,
    BM_ODE_STATUS_SINGULAR = 4
} bm_ode_traj_status;

// Explicit adaptive Runge-Kutta methods.
typedef enum bm_ode_explicit_method {
    BM_ODE_RK45_DOPRI5 = 0,
    BM_ODE_RK45_TSIT5 = 1
} bm_ode_explicit_method;

// Built-in explicit dynamical systems.
//   HARMONIC:       dim even in [2, 32], p = [omega, k_couple, damping, decay]
//   KEPLER:         dim 4 (2D) or 6 (3D), p = [mu, eps_soft, j2, drag]
//   LORENZ:         dim 3, p = [sigma, rho, beta, forcing]
//   FITZHUGH:       dim 2, p = [a, b, tau, i_ext]
//   LOTKA_VOLTERRA: dim 2, p = [alpha, beta, gamma, delta]
//   MLP_FLOW:       dim in [1, 32], mlp_hidden in [1, 32], uses mlp_weights
typedef enum bm_ode_explicit_system {
    BM_ODE_SYS_HARMONIC = 0,
    BM_ODE_SYS_KEPLER = 1,
    BM_ODE_SYS_LORENZ = 2,
    BM_ODE_SYS_FITZHUGH = 3,
    BM_ODE_SYS_LOTKA_VOLTERRA = 4,
    BM_ODE_SYS_MLP_FLOW = 5
} bm_ode_explicit_system;

// Stiff implicit integration methods.
typedef enum bm_ode_stiff_method {
    BM_ODE_STIFF_ROS4 = 0,
    BM_ODE_STIFF_SDIRK34 = 1
} bm_ode_stiff_method;

// Built-in stiff dynamical systems.
//   ROBERTSON:  dim 3, p = [k1, k2, k3, 0]
//   VANDERPOL:  dim 2, p = [mu, 0, 0, 0]
//   OREGONATOR: dim 3, p = [s, w, q, 0]
//   CHAIN:      dim in [2, 32], p = [alpha_diff, lambda_stiff, beta_nl, force]
typedef enum bm_ode_stiff_system {
    BM_ODE_STIFF_ROBERTSON = 0,
    BM_ODE_STIFF_VANDERPOL = 1,
    BM_ODE_STIFF_OREGONATOR = 2,
    BM_ODE_STIFF_CHAIN = 3
} bm_ode_stiff_system;

// Fixed-step continuous-depth Neural-ODE adjoint schemes.
typedef enum bm_ode_adjoint_scheme {
    BM_ODE_ADJOINT_RK4 = 0,
    BM_ODE_ADJOINT_MIDPOINT = 1
} bm_ode_adjoint_scheme;

// SDE discretization schemes.
typedef enum bm_ode_sde_scheme {
    BM_ODE_SDE_EULER_MARUYAMA = 0,
    BM_ODE_SDE_MILSTEIN = 1
} bm_ode_sde_scheme;

// Built-in multi-dimensional coupled SDE systems (1 <= dim <= 16).
//   GBM:      p = [mu, sigma, kappa_c, 0]
//   OU:       p = [theta, mu_bar, sigma, kappa_c]
//   CIR:      p = [kappa, theta, sigma, kappa_c]
//   LANGEVIN: p = [a_well, gamma_fric, sigma, kappa_c]
//   FLOW_SDE: p = [beta_min, beta_max, m_target, sigma_target]
typedef enum bm_ode_sde_system {
    BM_ODE_SDE_GBM = 0,
    BM_ODE_SDE_OU = 1,
    BM_ODE_SDE_CIR = 2,
    BM_ODE_SDE_LANGEVIN = 3,
    BM_ODE_SDE_FLOW_SDE = 4
} bm_ode_sde_system;

typedef struct bm_ode_rk45_params {
    uint32_t batch;
    uint32_t dim;
    bm_ode_explicit_method method;
    bm_ode_explicit_system system;
    uint32_t mlp_hidden;
    uint32_t max_steps;
    float t0;
    float t1;
    float h_init; // 0.0f -> automatic initial step size
    float h_min;
    float h_max;
    float rtol;
    float atol;
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // 0 or BM_ODE_FLAG_SHARED_PARAMS
} bm_ode_rk45_params;

typedef struct bm_ode_stiff_params {
    uint32_t batch;
    uint32_t dim;
    bm_ode_stiff_method method;
    bm_ode_stiff_system system;
    uint32_t max_steps;
    uint32_t newton_iters; // 0 -> default 6 (1..16, used by SDIRK34)
    float t0;
    float t1;
    float h_init; // 0.0f -> automatic initial step size
    float h_min;
    float h_max;
    float rtol;
    float atol;
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // BM_ODE_FLAG_FD_JACOBIAN | BM_ODE_FLAG_SHARED_PARAMS
} bm_ode_stiff_params;

typedef struct bm_ode_adjoint_params {
    uint32_t batch;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_steps;
    bm_ode_adjoint_scheme scheme;
    float t0;
    float t1;
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // must be 0
} bm_ode_adjoint_params;

typedef struct bm_ode_sde_params {
    uint32_t n_paths;
    uint32_t dim;
    uint32_t n_steps;
    bm_ode_sde_scheme scheme;
    bm_ode_sde_system system;
    float t0;
    float t1;
    uint64_t seed;
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // 0 or BM_ODE_FLAG_ANTITHETIC
} bm_ode_sde_params;

// Optional execution diagnostics returned by synchronous CPU/GPU calls.
// Pass NULL on hot GPU loops to stay on shared-event spin-wait without
// timestamp readback overhead.
typedef struct bm_ode_info {
    uint32_t gpu_batch;
    uint32_t cpu_batch;
    uint64_t total_steps;
    uint64_t total_rejects;
    uint32_t converged_count;
    uint32_t max_steps_count;
    double mean_loss;
    double gpu_ns;
} bm_ode_info;

// Pure parameter validators and packed MLP weight count helper.
size_t bm_ode_mlp_weight_count(uint32_t dim, uint32_t hidden_dim);
bm_status bm_ode_rk45_params_check(const bm_ode_rk45_params *params);
bm_status bm_ode_stiff_params_check(const bm_ode_stiff_params *params);
bm_status bm_ode_adjoint_params_check(const bm_ode_adjoint_params *params);
bm_status bm_ode_sde_params_check(const bm_ode_sde_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Safe for concurrent callers sharing no mutable output ranges.
// ---------------------------------------------------------------------------

// Batched adaptive explicit DOPRI5 / Tsit5 integrator.
// sys_params[B*4] (or [4] if BM_ODE_FLAG_SHARED_PARAMS) is required unless
// system == BM_ODE_SYS_MLP_FLOW; mlp_weights is required iff MLP_FLOW.
// Supports exact in-place y1_out == y0. steps_out, rejects_out, status_out,
// and info are optional.
bm_status bm_cpu_ode_rk45_f32(const float *y0, const float *sys_params,
                              const float *mlp_weights, float *y1_out,
                              uint32_t *steps_out, uint32_t *rejects_out,
                              uint32_t *status_out,
                              const bm_ode_rk45_params *params,
                              bm_ode_info *info);

// Batched adaptive stiff implicit Rosenbrock4 / SDIRK34 integrator with
// pivoted D x D LU. Supports exact in-place y1_out == y0. steps_out,
// rejects_out, status_out, and info are optional.
bm_status bm_cpu_ode_stiff_f32(const float *y0, const float *sys_params,
                               float *y1_out, uint32_t *steps_out,
                               uint32_t *rejects_out, uint32_t *status_out,
                               const bm_ode_stiff_params *params,
                               bm_ode_info *info);

// Continuous-depth Neural-ODE forward pass and O(1)-memory adjoint-state
// backpropagation for MSE loss L = (1 / (2*B*D)) * sum (z(t1) - target)^2.
// dz0_out, loss_out, and info are optional.
bm_status bm_cpu_ode_adjoint_f32(const float *z0, const float *target,
                                 const float *weights, float *z1_out,
                                 float *dz0_out, float *dweights_out,
                                 float *loss_out,
                                 const bm_ode_adjoint_params *params,
                                 bm_ode_info *info);

// Zero-materialization batched antithetic Milstein / Euler-Maruyama SDE
// ensemble simulator with 48-bit compensated terminal mean and covariance.
// x_out (optional terminal states [n_paths, dim]), cov_out (optional [dim,
// dim]), and info may be NULL.
bm_status bm_cpu_ode_sde_f32(const float *x0, const float *sys_params,
                             float *x_out, float *mean_out, float *cov_out,
                             const bm_ode_sde_params *params,
                             bm_ode_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) ODE Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_ode bm_gpu_ode;

// Creates a thread-safe Metal GPU / whole-machine ODE, Adjoint, and SDE
// engine. Either or both of device and queue may be NULL; passing both
// requires queue.device == device. Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_ode_create(void *device, void *queue, bm_ode_mode mode,
                            bm_gpu_ode **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_ode_free(bm_gpu_ode *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_ODE_HETERO
// splits, or restores shape-key-aware adaptive calibration when
// gpu_frac == 0.0f.
bm_status bm_gpu_ode_set_split(bm_gpu_ode *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets. Validate all bounds, overlaps (M x M and M x N), and pipeline
// threadgroup limits, and pre-allocate ALL scratch BEFORE opening any compute
// encoder on cb. Recycle scratch via a per-slot MTLSharedEvent pool with zero
// completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - rk45_f32_encode:    y1_out (B*D*4 B), optional steps_out (B*4 B),
//                         optional rejects_out (B*4 B),
//                         optional status_out (B*4 B),
//                         optional summary_out (16 B)
//   - stiff_f32_encode:   y1_out (B*D*4 B), optional steps_out (B*4 B),
//                         optional rejects_out (B*4 B),
//                         optional status_out (B*4 B),
//                         optional summary_out (16 B)
//   - adjoint_f32_encode: z1_out (B*D*4 B), optional dz0_out (B*D*4 B),
//                         dweights_out (P*4 B), optional loss_out (4 B),
//                         optional summary_out (16 B)
//   - sde_f32_encode:     optional x_out (N_paths*D*4 B),
//                         mean_out (D*4 B), optional cov_out (D*D*4 B),
//                         optional summary_out (16 B)

bm_status bm_gpu_ode_rk45_f32_encode(
    bm_gpu_ode *ctx, void *cb, void *y0_buf, size_t y0_off, void *sys_p_buf,
    size_t sys_p_off, void *mlp_w_buf, size_t mlp_w_off, void *y1_buf,
    size_t y1_off, void *steps_buf, size_t steps_off, void *rejects_buf,
    size_t rejects_off, void *status_buf, size_t status_off, void *summary_buf,
    size_t summary_off, const bm_ode_rk45_params *params);

bm_status bm_gpu_ode_stiff_f32_encode(
    bm_gpu_ode *ctx, void *cb, void *y0_buf, size_t y0_off, void *sys_p_buf,
    size_t sys_p_off, void *y1_buf, size_t y1_off, void *steps_buf,
    size_t steps_off, void *rejects_buf, size_t rejects_off, void *status_buf,
    size_t status_off, void *summary_buf, size_t summary_off,
    const bm_ode_stiff_params *params);

bm_status bm_gpu_ode_adjoint_f32_encode(
    bm_gpu_ode *ctx, void *cb, void *z0_buf, size_t z0_off, void *target_buf,
    size_t target_off, void *weights_buf, size_t weights_off, void *z1_buf,
    size_t z1_off, void *dz0_buf, size_t dz0_off, void *dweights_buf,
    size_t dweights_off, void *loss_buf, size_t loss_off, void *summary_buf,
    size_t summary_off, const bm_ode_adjoint_params *params);

bm_status bm_gpu_ode_sde_f32_encode(
    bm_gpu_ode *ctx, void *cb, void *x0_buf, size_t x0_off, void *sys_p_buf,
    size_t sys_p_off, void *x_out_buf, size_t x_out_off, void *mean_buf,
    size_t mean_off, void *cov_buf, size_t cov_off, void *summary_buf,
    size_t summary_off, const bm_ode_sde_params *params);

// Synchronous operations honoring ctx's configured bm_ode_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_ODE_CPU and BM_ODE_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_ODE_GPU and BM_ODE_AUTO (including
// minimal 1-trajectory shapes). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_ode_rk45_f32(bm_gpu_ode *ctx, void *y0_buf, void *sys_p_buf,
                              void *mlp_w_buf, void *y1_buf, void *steps_buf,
                              void *rejects_buf, void *status_buf,
                              const bm_ode_rk45_params *params,
                              bm_ode_info *info);

bm_status bm_gpu_ode_stiff_f32(bm_gpu_ode *ctx, void *y0_buf, void *sys_p_buf,
                               void *y1_buf, void *steps_buf, void *rejects_buf,
                               void *status_buf,
                               const bm_ode_stiff_params *params,
                               bm_ode_info *info);

bm_status bm_gpu_ode_adjoint_f32(bm_gpu_ode *ctx, void *z0_buf,
                                 void *target_buf, void *weights_buf,
                                 void *z1_buf, void *dz0_buf,
                                 void *dweights_buf, void *loss_buf,
                                 const bm_ode_adjoint_params *params,
                                 bm_ode_info *info);

bm_status bm_gpu_ode_sde_f32(bm_gpu_ode *ctx, void *x0_buf, void *sys_p_buf,
                             void *x_out_buf, void *mean_buf, void *cov_buf,
                             const bm_ode_sde_params *params,
                             bm_ode_info *info);

#ifdef __cplusplus
}
#endif

#endif
