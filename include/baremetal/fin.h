// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_FIN_H
#define BAREMETAL_FIN_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Quantitative Finance, PDE Option Pricing,
// Stochastic-Volatility ADI, Longstaff-Schwartz American Monte Carlo, and
// Portfolio Risk Engine across 10-core normal-mode ARM64 NEON CPU, runtime-
// compiled Metal GPU (MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution (zero Apple compute framework dependencies):
//   1. Batched analytic Black-Scholes-Merton pricing, all five exact Greeks
//      (Delta, Gamma, Vega, Theta, Rho), and safeguarded Halley/log-price
//      implied-volatility inversion using <= 1 ULP DAZ/FTZ-safe erf/exp/log.
//   2. Batched 1D Black-Scholes Crank-Nicolson + Rannacher-smoothed PDE solver
//      supporting European, American (exact Brennan-Schwartz / Howard active-
//      set LCP), and continuous knock-out Barrier (DOWN_OUT / UP_OUT) options.
//   3. Batched 2D Heston stochastic-volatility PDE solver on sinh-clustered
//      (log-spot, variance) grids via Craig-Sneyd ADI splitting with
//      Ikonen-Toivanen operator splitting for American exercise.
//   4. Counter-based Philox4x32-10 Longstaff-Schwartz Least-Squares Monte
//      Carlo (LSM) American and Bermudan pricer with degree-3 Laguerre basis,
//      48-bit Knuth TwoSum compensated normal equations, and regularized 4x4
//      Cholesky solve.
//   5. Zero-materialization correlated Cholesky Portfolio Value-at-Risk (VaR),
//      Expected Shortfall (CVaR), and full-revaluation (linear Delta +
//      quadratic Gamma + exact BSM option repricing) scenario engine with
//      O(N) radix histogram selection and 48-bit compensated reductions.
//
// Greek conventions (continuous dividend yield q, time-to-maturity T):
//   out[0 * n + i] = Price
//   out[1 * n + i] = Delta = dV / dS
//   out[2 * n + i] = Gamma = d^2V / dS^2
//   out[3 * n + i] = Vega  = dV / d(sigma)
//   out[4 * n + i] = Theta = -dV / dT (calendar time decay per year)
//   out[5 * n + i] = Rho   = dV / dr

#define BM_FIN_MAX_THREADS 16u
#define BM_FIN_F32_BYTES 4u
#define BM_FIN_BSM_COMPONENTS 6u
#define BM_FIN_PDE1D_MAX_NS 4096u
#define BM_FIN_PDE1D_MAX_NT 16384u
#define BM_FIN_HESTON_MAX_NS 1024u
#define BM_FIN_HESTON_MAX_NV 256u
#define BM_FIN_HESTON_MAX_NT 4096u
#define BM_FIN_LSM_BASIS 4u
#define BM_FIN_LSM_MAX_STEPS 1024u
#define BM_FIN_LSM_SUMMARY_FLOATS 4u
#define BM_FIN_VAR_MAX_ASSETS 256u
#define BM_FIN_VAR_MAX_OPTIONS 1024u
#define BM_FIN_VAR_SUMMARY_FLOATS 4u

#define BM_FIN_LSM_ANTITHETIC 1u
#define BM_FIN_VAR_ANTITHETIC 1u

typedef enum bm_fin_mode {
    BM_FIN_AUTO = 0,
    BM_FIN_GPU = 1,
    BM_FIN_CPU = 2,
    BM_FIN_HETERO = 3
} bm_fin_mode;

typedef enum bm_fin_opt_type {
    BM_FIN_CALL = 0,
    BM_FIN_PUT = 1
} bm_fin_opt_type;

typedef enum bm_fin_exercise {
    BM_FIN_EUROPEAN = 0,
    BM_FIN_AMERICAN = 1
} bm_fin_exercise;

typedef enum bm_fin_barrier_type {
    BM_FIN_BARRIER_NONE = 0,
    BM_FIN_BARRIER_DOWN_OUT = 1,
    BM_FIN_BARRIER_UP_OUT = 2
} bm_fin_barrier_type;

typedef enum bm_fin_iv_status {
    BM_FIN_IV_CONVERGED = 0,
    BM_FIN_IV_OUT_OF_BOUNDS = 1,
    BM_FIN_IV_NON_FINITE = 2
} bm_fin_iv_status;

// Per-call CPU threading / flags controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0). threads > BM_FIN_MAX_THREADS
// returns BM_ERR_RANGE.
typedef struct bm_fin_params {
    uint32_t threads;
    uint32_t flags;
} bm_fin_params;

// Optional diagnostics populated by synchronous bm_gpu_fin_* calls when
// info != NULL. Pass NULL on hot GPU paths to keep steady-state shared-event
// spin waits without timestamp readbacks.
typedef struct bm_fin_info {
    double gpu_ns;
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_fin_info;

// ---------------------------------------------------------------------------
// 1. Batched Analytic BSM + Exact Greeks & Implied Volatility Descriptors
// ---------------------------------------------------------------------------

typedef struct bm_fin_bsm_desc {
    uint32_t n;
    uint32_t flags;
} bm_fin_bsm_desc;

typedef struct bm_fin_iv_desc {
    uint32_t n;
    uint32_t max_iters; // 0 -> default 32 (max 128)
    float tol;          // 0 -> default 1e-6f; valid (0, 1e-1]
    float vol_min;      // 0 -> default 1e-4f
    float vol_max;      // 0 -> default 10.0f; must satisfy 0 < vol_min < vol_max <= 100
} bm_fin_iv_desc;

// ---------------------------------------------------------------------------
// 2. Batched 1D Black-Scholes Crank-Nicolson + Rannacher PDE Descriptors
// ---------------------------------------------------------------------------
// First time interval is split into 2 fully-implicit Rannacher half-steps of
// dt/2, followed by (n_t - 1) Crank-Nicolson (theta = 0.5) steps of dt.
// For DOWN_OUT barriers, x_min = ln(barrier); for UP_OUT, x_max = ln(barrier).

typedef struct bm_fin_pde1d_contract {
    float spot;
    float strike;
    float rate;
    float div_yield;
    float vol;
    float maturity;
    float barrier;
    float s_min; // 0.0f -> auto log-spot lower bound
    float s_max; // 0.0f -> auto log-spot upper bound
    uint32_t is_put;
    uint32_t exercise;
    uint32_t barrier_type;
} bm_fin_pde1d_contract;

typedef struct bm_fin_pde1d_desc {
    uint32_t batch;
    uint32_t n_s; // 16 <= n_s <= BM_FIN_PDE1D_MAX_NS
    uint32_t n_t; // 2 <= n_t <= BM_FIN_PDE1D_MAX_NT
    uint32_t flags;
} bm_fin_pde1d_desc;

// ---------------------------------------------------------------------------
// 3. 2D Heston Stochastic-Volatility Craig-Sneyd ADI PDE Descriptors
// ---------------------------------------------------------------------------
// Non-uniform sinh-clustered (log-spot x, variance v) grids with Craig-Sneyd
// ADI splitting (theta = 0.5 default) and Ikonen-Toivanen operator splitting
// for American exercise.

typedef struct bm_fin_heston_contract {
    float spot;
    float strike;
    float rate;
    float div_yield;
    float v0;
    float kappa;
    float eta;
    float sigma_v;
    float rho;
    float maturity;
    float v_max;  // 0.0f -> auto max(10*v0, 10*eta, 5.0f)
    float s_span; // 0.0f -> auto log-spot half-width
    uint32_t is_put;
    uint32_t exercise;
    uint32_t pad0;
    uint32_t pad1;
} bm_fin_heston_contract;

typedef struct bm_fin_heston_desc {
    uint32_t batch;
    uint32_t n_s; // 16 <= n_s <= BM_FIN_HESTON_MAX_NS
    uint32_t n_v; // 8 <= n_v <= BM_FIN_HESTON_MAX_NV
    uint32_t n_t; // 2 <= n_t <= BM_FIN_HESTON_MAX_NT
    float theta;  // 0.0f -> default 0.5f; valid [0.5f, 1.0f]
    uint32_t flags;
} bm_fin_heston_desc;

// ---------------------------------------------------------------------------
// 4. Longstaff-Schwartz Least-Squares Monte Carlo (LSM) Descriptor
// ---------------------------------------------------------------------------
// summary_out[4]:
//   [0] price              (discounted option value >= immediate exercise)
//   [1] std_err            (Monte Carlo standard error)
//   [2] exercise_frac      (fraction of paths exercised before or at maturity)
//   [3] mean_exercise_time (average stopping time in years among exercised paths)

typedef struct bm_fin_lsm_desc {
    uint32_t n_paths;
    uint32_t n_steps;
    uint32_t exercise_stride; // 0 or 1 -> American (every step); >1 -> Bermudan
    uint32_t is_put;
    float spot;
    float strike;
    float rate;
    float div_yield;
    float vol;
    float maturity;
    uint64_t seed;
    uint32_t flags; // 0 or BM_FIN_LSM_ANTITHETIC
    uint32_t pad0;
} bm_fin_lsm_desc;

// ---------------------------------------------------------------------------
// 5. Correlated Portfolio VaR / CVaR & Full-Revaluation Descriptors
// ---------------------------------------------------------------------------
// For each scenario s:
//   g ~ N(0, I_M) via Philox4x32-10 + Box-Muller, z = L * g (lower-triangular
//   chol_l[M, M]), r_i = mu[i] + z_i,
//   PnL[s] = sum_i (delta[i] * r_i + 0.5 * gamma[i] * r_i^2)
//          + sum_k opt[k].position * (BSM(opt[k].spot * exp(r_{a_k})) - base_price).
// Empirical positive-loss convention Loss[s] = -PnL[s], sorted ascending
// L_(0) <= ... <= L_(N-1), k = floor(alpha * (N - 1)):
//   summary_out[0] = VaR  = L_(k)
//   summary_out[1] = CVaR = (1 / (N - k)) * sum_{j = k}^{N - 1} L_(j)  (>= VaR)
//   summary_out[2] = mean_pnl
//   summary_out[3] = std_pnl

typedef struct bm_fin_var_option {
    uint32_t asset_idx;
    uint32_t is_put;
    float position;
    float spot;
    float strike;
    float rate;
    float div_yield;
    float vol;
    float maturity;
    float base_price;
} bm_fin_var_option;

typedef struct bm_fin_var_desc {
    uint32_t n_scen;
    uint32_t n_assets;
    uint32_t n_options;
    float alpha; // (0.5f, 1.0f), e.g. 0.95f or 0.99f
    uint64_t seed;
    uint32_t flags; // 0 or BM_FIN_VAR_ANTITHETIC
    uint32_t pad0;
} bm_fin_var_desc;

// Pure descriptor, contract, and byte-sizing helpers.
bm_status bm_fin_params_check(const bm_fin_params *params);
bm_status bm_fin_bsm_desc_check(const bm_fin_bsm_desc *desc);
bm_status bm_fin_iv_desc_check(const bm_fin_iv_desc *desc);
bm_status bm_fin_pde1d_desc_check(const bm_fin_pde1d_desc *desc);
bm_status bm_fin_pde1d_contract_check(const bm_fin_pde1d_contract *c,
                                      uint32_t n_s, uint32_t n_t);
bm_status bm_fin_heston_desc_check(const bm_fin_heston_desc *desc);
bm_status bm_fin_heston_contract_check(const bm_fin_heston_contract *c,
                                       const bm_fin_heston_desc *desc);
bm_status bm_fin_lsm_desc_check(const bm_fin_lsm_desc *desc);
bm_status bm_fin_var_desc_check(const bm_fin_var_desc *desc);
bm_status bm_fin_var_option_check(const bm_fin_var_option *opt,
                                  uint32_t n_assets);

size_t bm_fin_bsm_out_bytes(uint32_t n);
size_t bm_fin_var_chol_bytes(uint32_t n_assets);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Safe for concurrent callers sharing no mutable output ranges.
// ---------------------------------------------------------------------------

// Evaluates batched BSM Price + 5 exact Greeks into SoA out[6, n].
// div_yield and is_put may be NULL (defaults: q = 0.0f, all Calls).
bm_status bm_cpu_fin_bsm_greeks_f32(
    const bm_fin_bsm_desc *desc, const float *spot, const float *strike,
    const float *rate, const float *div_yield, const float *vol,
    const float *maturity, const uint8_t *is_put, float *out,
    const bm_fin_params *params);

// Inverts batched European BSM prices to implied volatility into iv_out[n]
// and optional status_out[n] (bm_fin_iv_status). div_yield, is_put, and
// status_out may be NULL.
bm_status bm_cpu_fin_implied_vol_f32(
    const bm_fin_iv_desc *desc, const float *price, const float *spot,
    const float *strike, const float *rate, const float *div_yield,
    const float *maturity, const uint8_t *is_put, float *iv_out,
    uint8_t *status_out, const bm_fin_params *params);

// Solves batch 1D Black-Scholes Crank-Nicolson + Rannacher PDEs into
// price_out[B] and optional delta_out[B], gamma_out[B].
bm_status bm_cpu_fin_pde_1d_f32(
    const bm_fin_pde1d_desc *desc, const bm_fin_pde1d_contract *contracts,
    float *price_out, float *delta_out, float *gamma_out,
    const bm_fin_params *params);

// Solves batch 2D Heston stochastic-volatility PDEs via Craig-Sneyd ADI into
// price_out[B].
bm_status bm_cpu_fin_heston_adi_f32(
    const bm_fin_heston_desc *desc, const bm_fin_heston_contract *contracts,
    float *price_out, const bm_fin_params *params);

// Prices an American or Bermudan option via counter-based Philox4x32-10
// Longstaff-Schwartz Monte Carlo into summary_out[4].
bm_status bm_cpu_fin_lsm_american_f32(const bm_fin_lsm_desc *desc,
                                      float *summary_out,
                                      const bm_fin_params *params);

// Evaluates correlated Cholesky Portfolio VaR, CVaR, mean, and stddev into
// summary_out[4] and optional per-scenario pnl_out[n_scen]. mu, gamma,
// options (when n_options == 0), and pnl_out may be NULL.
bm_status bm_cpu_fin_portfolio_var_f32(
    const bm_fin_var_desc *desc, const float *chol_l, const float *mu,
    const float *delta, const float *gamma, const bm_fin_var_option *options,
    float *pnl_out, float *summary_out, const bm_fin_params *params);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Finance Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_fin bm_gpu_fin;

// Creates a thread-safe Metal GPU / whole-machine quantitative finance engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_fin_create(void *device, void *queue, bm_fin_mode mode,
                            bm_gpu_fin **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. Accepts NULL.
void bm_gpu_fin_free(bm_gpu_fin *ctx);

// Configures the GPU work fraction for BM_FIN_HETERO: gpu_frac in (0.0f, 1.0f)
// pins the split ratio, gpu_frac == 0.0f restores automatic adaptive balancing,
// and any non-finite or out-of-range value returns BM_ERR_ARG.
bm_status bm_gpu_fin_set_split(bm_gpu_fin *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets for float32/struct buffers and 1-byte-aligned offsets for uint8_t
// buffers. Validate all bounds, overlaps, threadgroup limits, and pre-allocate
// all scratch BEFORE opening any compute encoder; recycle temporary scratch via
// a per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - bsm_greeks_f32_encode:   6 * desc->n * 4 at out_off
//   - implied_vol_f32_encode:  desc->n * 4 at iv_out_off,
//                              desc->n * 1 at status_out_off (when non-NULL)
//   - pde_1d_f32_encode:       desc->batch * 4 at price_out_off (and optional
//                              delta_out_off, gamma_out_off)
//   - heston_adi_f32_encode:   desc->batch * 4 at price_out_off
//   - lsm_american_f32_encode: BM_FIN_LSM_SUMMARY_FLOATS * 4 (16 B) at
//                              summary_out_off
//   - portfolio_var_f32_encode:desc->n_scen * 4 at pnl_out_off (when non-NULL),
//                              BM_FIN_VAR_SUMMARY_FLOATS * 4 (16 B) at
//                              summary_out_off

bm_status bm_gpu_fin_bsm_greeks_f32_encode(
    bm_gpu_fin *ctx, void *cb, const bm_fin_bsm_desc *desc, void *spot_buf,
    size_t spot_off, void *strike_buf, size_t strike_off, void *rate_buf,
    size_t rate_off, void *div_buf, size_t div_off, void *vol_buf,
    size_t vol_off, void *mat_buf, size_t mat_off, void *is_put_buf,
    size_t is_put_off, void *out_buf, size_t out_off);

bm_status bm_gpu_fin_implied_vol_f32_encode(
    bm_gpu_fin *ctx, void *cb, const bm_fin_iv_desc *desc, void *price_buf,
    size_t price_off, void *spot_buf, size_t spot_off, void *strike_buf,
    size_t strike_off, void *rate_buf, size_t rate_off, void *div_buf,
    size_t div_off, void *mat_buf, size_t mat_off, void *is_put_buf,
    size_t is_put_off, void *iv_out_buf, size_t iv_out_off,
    void *status_out_buf, size_t status_out_off);

bm_status bm_gpu_fin_pde_1d_f32_encode(
    bm_gpu_fin *ctx, void *cb, const bm_fin_pde1d_desc *desc,
    void *contracts_buf, size_t contracts_off, void *price_out_buf,
    size_t price_out_off, void *delta_out_buf, size_t delta_out_off,
    void *gamma_out_buf, size_t gamma_out_off);

bm_status bm_gpu_fin_heston_adi_f32_encode(
    bm_gpu_fin *ctx, void *cb, const bm_fin_heston_desc *desc,
    void *contracts_buf, size_t contracts_off, void *price_out_buf,
    size_t price_out_off);

bm_status bm_gpu_fin_lsm_american_f32_encode(
    bm_gpu_fin *ctx, void *cb, const bm_fin_lsm_desc *desc,
    void *summary_out_buf, size_t summary_out_off);

bm_status bm_gpu_fin_portfolio_var_f32_encode(
    bm_gpu_fin *ctx, void *cb, const bm_fin_var_desc *desc, void *chol_l_buf,
    size_t chol_l_off, void *mu_buf, size_t mu_off, void *delta_buf,
    size_t delta_off, void *gamma_buf, size_t gamma_off, void *options_buf,
    size_t options_off, void *pnl_out_buf, size_t pnl_out_off,
    void *summary_out_buf, size_t summary_out_off);

// Synchronous operations honoring ctx's configured bm_fin_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_FIN_CPU and BM_FIN_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_FIN_GPU and BM_FIN_AUTO (including
// minimal N=1 and B=1 shapes). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_fin_bsm_greeks_f32(
    bm_gpu_fin *ctx, const bm_fin_bsm_desc *desc, void *spot_buf,
    void *strike_buf, void *rate_buf, void *div_buf, void *vol_buf,
    void *mat_buf, void *is_put_buf, void *out_buf, const bm_fin_params *params,
    bm_fin_info *info);

bm_status bm_gpu_fin_implied_vol_f32(
    bm_gpu_fin *ctx, const bm_fin_iv_desc *desc, void *price_buf,
    void *spot_buf, void *strike_buf, void *rate_buf, void *div_buf,
    void *mat_buf, void *is_put_buf, void *iv_out_buf, void *status_out_buf,
    const bm_fin_params *params, bm_fin_info *info);

bm_status bm_gpu_fin_pde_1d_f32(
    bm_gpu_fin *ctx, const bm_fin_pde1d_desc *desc, void *contracts_buf,
    void *price_out_buf, void *delta_out_buf, void *gamma_out_buf,
    const bm_fin_params *params, bm_fin_info *info);

bm_status bm_gpu_fin_heston_adi_f32(
    bm_gpu_fin *ctx, const bm_fin_heston_desc *desc, void *contracts_buf,
    void *price_out_buf, const bm_fin_params *params, bm_fin_info *info);

bm_status bm_gpu_fin_lsm_american_f32(
    bm_gpu_fin *ctx, const bm_fin_lsm_desc *desc, void *summary_out_buf,
    const bm_fin_params *params, bm_fin_info *info);

bm_status bm_gpu_fin_portfolio_var_f32(
    bm_gpu_fin *ctx, const bm_fin_var_desc *desc, void *chol_l_buf,
    void *mu_buf, void *delta_buf, void *gamma_buf, void *options_buf,
    void *pnl_out_buf, void *summary_out_buf, const bm_fin_params *params,
    bm_fin_info *info);

#ifdef __cplusplus
}
#endif

#endif
