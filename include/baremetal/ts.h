// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TS_H
#define BAREMETAL_TS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal time-series analytics and forecasting engine across
// 10-core pure normal-mode ARM64 NEON CPU (src/cpu_ts.c), 20-core runtime-
// compiled Metal GPU kernels (src/gpu_ts.m, MTLMathModeSafe), and zero-copy
// unified-memory concurrent GPU + CPU execution, with zero Apple compute
// framework dependencies:
//   1. Exact Z-normalized Matrix Profile (STOMP / SCAMP self-join and
//      cross-series AB-join, with optional directed left/right profiles,
//      smallest-index tie-breaking, and flat-subsequence guards).
//   2. Batched exact PELT (Pruned Exact Linear Time) and Optimal Partitioning
//      multi-changepoint detection under L2 mean-shift, Gaussian mean+variance,
//      and Poisson rate-shift cost models with delayed-prune exactness for any
//      minimum segment length.
//   3. Unevenly-sampled generalized floating-mean (Zechmeister-Kurster) and
//      classical Scargle Lomb-Scargle periodogram with direct tiled evaluation,
//      Press-Rybicki extirpolated FFT fast path, peak frequency extraction, and
//      Baluev false-alarm probability upper bound.
//   4. Single-command-buffer batched exact Dynamic Mode Decomposition (DMD) and
//      delay-embedded Hankel Singular Spectrum Analysis (SSA) via condition-
//      preserving LQ/QR + Jacobi SVD + Francis Real Schur decomposition,
//      complex eigenvalues, continuous growth/frequency rates, mode amplitudes,
//      and H-step linear Koopman forecasting.
//   5. Batched Hyndman innovations state-space Exponential Smoothing (ETS /
//      Holt-Winters: ANN, AAN, AAdN, AAA, AAdA, AAdM) with fixed-parameter
//      evaluation or parallel grid + Nelder-Mead AICc/SSE optimization, fitted
//      residuals, H-step point forecasts, and analytical prediction-interval
//      variances.
//   6. Batched multi-lag autocorrelation (ACF), Durbin-Levinson partial
//      autocorrelation (PACF), cross-correlation (CCF), and robust locally
//      weighted polynomial Seasonal-Trend-Remainder (STL / Loess)
//      decomposition.

#define BM_TS_MAX_THREADS 16u
#define BM_TS_MAX_SERIES_LEN 131072u
#define BM_TS_MAX_DMD_DIM 256u
#define BM_TS_MAX_DMD_RANK 128u
#define BM_TS_MAX_ETS_SEASON 64u
#define BM_TS_MAX_ETS_GRID 512u
#define BM_TS_MAX_ETS_NM_ITERS 64u
#define BM_TS_MAX_STL_DEGREE 2u
#define BM_TS_MAX_STL_ITERS 16u
#define BM_TS_SUMMARY_WORDS 8u

// Execution placement for bm_gpu_ts.
typedef enum bm_ts_mode {
    BM_TS_AUTO = 0,
    BM_TS_GPU = 1,
    BM_TS_CPU = 2,
    BM_TS_HETERO = 3
} bm_ts_mode;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_ts_buf {
    void *buf;
    size_t off;
} bm_ts_buf;

// Flag for bm_ts_mp_params: honor excl_zone verbatim (including 0 on self-join)
// rather than substituting floor(window / 4) when excl_zone == 0.
#define BM_TS_MP_FLAG_EXACT_EXCL 1u

// 1. Exact Z-normalized Matrix Profile (STOMP / SCAMP) parameters.
typedef struct bm_ts_mp_params {
    uint32_t batch;     // B >= 1 independent series
    uint32_t len_a;     // N_a in [4, BM_TS_MAX_SERIES_LEN]
    uint32_t len_b;     // 0 (self-join: N_b = N_a) or [window, MAX_SERIES_LEN]
    uint32_t window;    // subsequence length m in [4, len_a]
    uint32_t excl_zone; // self-join exclusion radius (0 -> m/4 unless EXACT_EXCL)
    uint32_t threads;   // 0 = auto, <= BM_TS_MAX_THREADS
    uint32_t flags;     // 0 or BM_TS_MP_FLAG_EXACT_EXCL
} bm_ts_mp_params;

// Cost model for exact PELT changepoint detection.
typedef enum bm_ts_pelt_cost {
    BM_TS_PELT_L2 = 0,       // L2 mean-shift sum of squared residuals
    BM_TS_PELT_GAUSSIAN = 1, // Gaussian mean + variance n * log(var + var_floor)
    BM_TS_PELT_POISSON = 2   // Poisson rate-shift (requires series >= 0)
} bm_ts_pelt_cost;

// 2. Batched exact PELT changepoint detection parameters.
typedef struct bm_ts_pelt_params {
    uint32_t batch;       // B >= 1 independent series
    uint32_t len;         // N in [2, BM_TS_MAX_SERIES_LEN]
    bm_ts_pelt_cost cost; // L2, GAUSSIAN, or POISSON
    uint32_t min_seg_len; // L_min >= 1 (>= 2 for GAUSSIAN, <= len)
    uint32_t max_cps;     // capacity per series in cp_out (>= 1 when cp_out set)
    float penalty;        // beta >= 0.0f
    float var_floor;      // Gaussian variance floor > 0 (0.0f -> 1e-6f)
    uint32_t threads;     // 0 = auto, <= BM_TS_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_ts_pelt_params;

// Normalization convention for Lomb-Scargle periodogram.
typedef enum bm_ts_ls_norm {
    BM_TS_LS_GENERALIZED = 0, // Zechmeister-Kurster floating-mean
    BM_TS_LS_STANDARD = 1     // Classical Scargle fixed-mean
} bm_ts_ls_norm;

// Evaluation algorithm for Lomb-Scargle periodogram.
typedef enum bm_ts_ls_algo {
    BM_TS_LS_ALGO_AUTO = 0,
    BM_TS_LS_ALGO_DIRECT = 1, // Exact tiled sin/cos for arbitrary freqs
    BM_TS_LS_ALGO_FFT = 2     // Press-Rybicki extirpolated FFT (uniform grid)
} bm_ts_ls_algo;

// Flag for bm_ts_ls_params: times has shape [len] shared across all B series.
#define BM_TS_LS_FLAG_SHARED_TIMES 1u

// 3. Unevenly-sampled Lomb-Scargle periodogram parameters.
typedef struct bm_ts_ls_params {
    uint32_t batch;      // B >= 1 observation streams
    uint32_t len;        // N >= 4 (GENERALIZED) or >= 3 (STANDARD)
    uint32_t n_freqs;    // F >= 1 angular frequencies omega_k
    bm_ts_ls_norm norm;  // GENERALIZED or STANDARD
    bm_ts_ls_algo algo;  // AUTO, DIRECT, or FFT
    uint32_t oversample; // FFT oversampling factor (0 -> 4, in [2, 8])
    uint32_t threads;    // 0 = auto, <= BM_TS_MAX_THREADS
    uint32_t flags;      // 0 or BM_TS_LS_FLAG_SHARED_TIMES
} bm_ts_ls_params;

// Snapshot mode for Dynamic Mode Decomposition / Singular Spectrum Analysis.
typedef enum bm_ts_dmd_mode {
    BM_TS_DMD_EXACT = 0,     // Direct D x T snapshot DMD
    BM_TS_DMD_HANKEL_SSA = 1 // Delay-embedded Hankel SSA + DMD
} bm_ts_dmd_mode;

// 4. Batched exact Dynamic Mode Decomposition & Hankel SSA parameters.
typedef struct bm_ts_dmd_params {
    uint32_t batch;       // B >= 1 trajectory matrices [B, dim, len]
    uint32_t dim;         // D >= 1 state channels (D * delay_L <= MAX_DMD_DIM)
    uint32_t len;         // T >= 3 (>= delay_len + 2 for HANKEL_SSA)
    uint32_t rank;        // r in [1, min(D_eff, M, BM_TS_MAX_DMD_RANK)]
    uint32_t horizon;     // H >= 0 future Koopman forecast steps
    bm_ts_dmd_mode mode;  // EXACT or HANKEL_SSA
    uint32_t delay_len;   // Hankel window L (0 or 1 for EXACT; >= 2 for SSA)
    float dt;             // sample step > 0 (0.0f -> 1.0f)
    float sv_tol;         // relative singular-value cutoff >= 0 (0.0f -> 1e-6f)
    uint32_t threads;     // 0 = auto, <= BM_TS_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_ts_dmd_params;

// Innovations state-space Exponential Smoothing (ETS) model family.
typedef enum bm_ts_ets_model {
    BM_TS_ETS_ANN = 0,  // (A, N, N) simple exponential smoothing
    BM_TS_ETS_AAN = 1,  // (A, A, N) Holt linear trend
    BM_TS_ETS_AAdN = 2, // (A, Ad, N) damped Holt trend
    BM_TS_ETS_AAA = 3,  // (A, A, A) additive Holt-Winters
    BM_TS_ETS_AAdA = 4, // (A, Ad, A) damped additive Holt-Winters
    BM_TS_ETS_AAdM = 5  // (A, Ad, M) damped multiplicative-seasonal Holt-Winters
} bm_ts_ets_model;

// 5. Batched state-space ETS estimation & forecasting parameters.
typedef struct bm_ts_ets_params {
    uint32_t batch;        // B >= 1 series [B, len]
    uint32_t len;          // T >= 4 (>= 2 * season_len for seasonal models)
    uint32_t horizon;      // H >= 0 forecast horizon
    uint32_t season_len;   // 1 (non-seasonal) or [2, BM_TS_MAX_ETS_SEASON]
    bm_ts_ets_model model; // ANN, AAN, AAdN, AAA, AAdA, AAdM
    uint32_t optimize;     // 0 = fixed hyperparameters, 1 = grid (+ optional NM)
    uint32_t grid_size;    // candidate count when optimize==1 (0 -> 128, <= 512)
    uint32_t nm_iters;     // Nelder-Mead polish iterations when optimize==1 (<= 64)
    float alpha;           // fixed level smoothing in (0, 1) when optimize==0
    float beta;            // fixed trend smoothing in [0, alpha]
    float gamma;           // fixed seasonal smoothing in [0, 1 - alpha]
    float phi;             // fixed damping in (0, 1] (0.0f -> 1.0f)
    uint32_t threads;      // 0 = auto, <= BM_TS_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_ts_ets_params;

// 6. Batched ACF, PACF (Durbin-Levinson), CCF, and robust STL parameters.
typedef struct bm_ts_acf_stl_params {
    uint32_t batch;           // B >= 1 series [B, len]
    uint32_t len;             // N >= 4
    uint32_t max_lag;         // L in [0, len - 1]
    uint32_t unbiased;        // 0 = biased (PSD), 1 = unbiased N / (N - |k|)
    uint32_t period;          // STL seasonal period (0 or 1 = trend-only, >= 2 = seasonal)
    uint32_t trend_window;    // odd >= 3 (0 -> auto)
    uint32_t seasonal_window; // odd >= 3 (0 -> 7)
    uint32_t loess_degree;    // 0, 1, or 2
    uint32_t inner_iters;     // STL inner iterations (0 -> 2, <= BM_TS_MAX_STL_ITERS)
    uint32_t outer_iters;     // STL robustness outer iterations (0 = non-robust, <= 16)
    uint32_t threads;         // 0 = auto, <= BM_TS_MAX_THREADS
    uint32_t flags;           // must be 0
} bm_ts_acf_stl_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback overhead.
typedef struct bm_ts_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_ts_info;

// ---------------------------------------------------------------------------
// Strict Parameter Validators (NONFINITE > RANGE priority)
// ---------------------------------------------------------------------------

bm_status bm_ts_mp_params_check(const bm_ts_mp_params *p);
bm_status bm_ts_pelt_params_check(const bm_ts_pelt_params *p);
bm_status bm_ts_ls_params_check(const bm_ts_ls_params *p);
bm_status bm_ts_dmd_params_check(const bm_ts_dmd_params *p);
bm_status bm_ts_ets_params_check(const bm_ts_ets_params *p);
bm_status bm_ts_acf_stl_params_check(const bm_ts_acf_stl_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_ts_matrix_profile_f32(
    const float *series_a, const float *series_b, float *profile_out,
    uint32_t *index_out, float *left_profile_out, float *right_profile_out,
    const bm_ts_mp_params *params, bm_ts_info *info);

bm_status bm_cpu_ts_pelt_f32(const float *series, uint32_t *cp_out,
                             uint32_t *n_cp_out, float *cost_out,
                             const bm_ts_pelt_params *params,
                             bm_ts_info *info);

bm_status bm_cpu_ts_lomb_scargle_f32(
    const float *times, const float *values, const float *weights,
    const float *freqs, float *power_out, float *peak_freq_out,
    float *peak_power_out, float *fap_out, const bm_ts_ls_params *params,
    bm_ts_info *info);

bm_status bm_cpu_ts_dmd_f32(const float *snapshots, float *eig_re_out,
                            float *eig_im_out, float *rate_re_out,
                            float *rate_im_out, float *amp_out,
                            float *forecast_out, float *recon_out,
                            const bm_ts_dmd_params *params, bm_ts_info *info);

bm_status bm_cpu_ts_ets_f32(const float *series, const float *init_states,
                            float *params_out, float *sse_out, float *aicc_out,
                            float *forecast_out, float *var_out,
                            float *resid_out, float *states_out,
                            const bm_ts_ets_params *params, bm_ts_info *info);

bm_status bm_cpu_ts_acf_stl_f32(const float *series_x, const float *series_y,
                                float *acf_out, float *pacf_out, float *ccf_out,
                                float *trend_out, float *seasonal_out,
                                float *remainder_out,
                                const bm_ts_acf_stl_params *params,
                                bm_ts_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Time-Series Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_ts bm_gpu_ts;

bm_status bm_gpu_ts_create(void *device, void *queue, bm_ts_mode mode,
                           bm_gpu_ts **out, char *message, size_t message_size);
void bm_gpu_ts_free(bm_gpu_ts *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_TS_HETERO splits, or restores
// adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite values
// return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return BM_ERR_RANGE.
bm_status bm_gpu_ts_set_split(bm_gpu_ts *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every slot, guarded against 32-bit offset
// wraparound). Pre-allocate ALL scratch (enforcing UINT32_MAX per-buffer and
// 4 GiB total caps) and validate ALL bounds, full M x M and M x N overlaps,
// and exact PSO threadgroup / simdgroup limits BEFORE opening any compute
// encoder on cb. Recycle scratch via a per-slot MTLSharedEvent pool with zero
// completion handlers.
//
// Optional summary buffer (BM_TS_SUMMARY_WORDS 32-bit words = 32 bytes):
//   words[0..2] (float):    operation metrics (total / RMS / peak)
//   words[3]    (float):    status code: 0.0f = BM_OK,
//                           1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4]    (uint32_t): exact processed item count
//   words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//   words[6..7] (uint32_t): auxiliary / reserved (0)

bm_status bm_gpu_ts_matrix_profile_f32_encode(
    bm_gpu_ts *ctx, void *cb, bm_ts_buf series_a, bm_ts_buf series_b,
    bm_ts_buf profile_out, bm_ts_buf index_out, bm_ts_buf left_profile_out,
    bm_ts_buf right_profile_out, bm_ts_buf summary,
    const bm_ts_mp_params *params);

bm_status bm_gpu_ts_pelt_f32_encode(bm_gpu_ts *ctx, void *cb, bm_ts_buf series,
                                    bm_ts_buf cp_out, bm_ts_buf n_cp_out,
                                    bm_ts_buf cost_out, bm_ts_buf summary,
                                    const bm_ts_pelt_params *params);

bm_status bm_gpu_ts_lomb_scargle_f32_encode(
    bm_gpu_ts *ctx, void *cb, bm_ts_buf times, bm_ts_buf values,
    bm_ts_buf weights, bm_ts_buf freqs, bm_ts_buf power_out,
    bm_ts_buf peak_freq_out, bm_ts_buf peak_power_out, bm_ts_buf fap_out,
    bm_ts_buf summary, const bm_ts_ls_params *params);

bm_status bm_gpu_ts_dmd_f32_encode(bm_gpu_ts *ctx, void *cb,
                                   bm_ts_buf snapshots, bm_ts_buf eig_re_out,
                                   bm_ts_buf eig_im_out, bm_ts_buf rate_re_out,
                                   bm_ts_buf rate_im_out, bm_ts_buf amp_out,
                                   bm_ts_buf forecast_out, bm_ts_buf recon_out,
                                   bm_ts_buf summary,
                                   const bm_ts_dmd_params *params);

bm_status bm_gpu_ts_ets_f32_encode(bm_gpu_ts *ctx, void *cb, bm_ts_buf series,
                                   bm_ts_buf init_states, bm_ts_buf params_out,
                                   bm_ts_buf sse_out, bm_ts_buf aicc_out,
                                   bm_ts_buf forecast_out, bm_ts_buf var_out,
                                   bm_ts_buf resid_out, bm_ts_buf states_out,
                                   bm_ts_buf summary,
                                   const bm_ts_ets_params *params);

bm_status bm_gpu_ts_acf_stl_f32_encode(
    bm_gpu_ts *ctx, void *cb, bm_ts_buf series_x, bm_ts_buf series_y,
    bm_ts_buf acf_out, bm_ts_buf pacf_out, bm_ts_buf ccf_out,
    bm_ts_buf trend_out, bm_ts_buf seasonal_out, bm_ts_buf remainder_out,
    bm_ts_buf summary, const bm_ts_acf_stl_params *params);

// Synchronous operations honoring ctx's configured bm_ts_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_TS_CPU and BM_TS_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_TS_GPU and BM_TS_AUTO (routing
// directly to GPU even for 1-item inputs). Safe for concurrent callers sharing
// ctx.

bm_status bm_gpu_ts_matrix_profile_f32(
    bm_gpu_ts *ctx, bm_ts_buf series_a, bm_ts_buf series_b,
    bm_ts_buf profile_out, bm_ts_buf index_out, bm_ts_buf left_profile_out,
    bm_ts_buf right_profile_out, const bm_ts_mp_params *params,
    bm_ts_info *info);

bm_status bm_gpu_ts_pelt_f32(bm_gpu_ts *ctx, bm_ts_buf series, bm_ts_buf cp_out,
                             bm_ts_buf n_cp_out, bm_ts_buf cost_out,
                             const bm_ts_pelt_params *params, bm_ts_info *info);

bm_status bm_gpu_ts_lomb_scargle_f32(
    bm_gpu_ts *ctx, bm_ts_buf times, bm_ts_buf values, bm_ts_buf weights,
    bm_ts_buf freqs, bm_ts_buf power_out, bm_ts_buf peak_freq_out,
    bm_ts_buf peak_power_out, bm_ts_buf fap_out, const bm_ts_ls_params *params,
    bm_ts_info *info);

bm_status bm_gpu_ts_dmd_f32(bm_gpu_ts *ctx, bm_ts_buf snapshots,
                            bm_ts_buf eig_re_out, bm_ts_buf eig_im_out,
                            bm_ts_buf rate_re_out, bm_ts_buf rate_im_out,
                            bm_ts_buf amp_out, bm_ts_buf forecast_out,
                            bm_ts_buf recon_out, const bm_ts_dmd_params *params,
                            bm_ts_info *info);

bm_status bm_gpu_ts_ets_f32(bm_gpu_ts *ctx, bm_ts_buf series,
                            bm_ts_buf init_states, bm_ts_buf params_out,
                            bm_ts_buf sse_out, bm_ts_buf aicc_out,
                            bm_ts_buf forecast_out, bm_ts_buf var_out,
                            bm_ts_buf resid_out, bm_ts_buf states_out,
                            const bm_ts_ets_params *params, bm_ts_info *info);

bm_status bm_gpu_ts_acf_stl_f32(bm_gpu_ts *ctx, bm_ts_buf series_x,
                                bm_ts_buf series_y, bm_ts_buf acf_out,
                                bm_ts_buf pacf_out, bm_ts_buf ccf_out,
                                bm_ts_buf trend_out, bm_ts_buf seasonal_out,
                                bm_ts_buf remainder_out,
                                const bm_ts_acf_stl_params *params,
                                bm_ts_info *info);

#ifdef __cplusplus
}
#endif

#endif
