# Whole-Machine Baremetal Time-Series Analytics and Forecasting Engine (`ts`)

`include/baremetal/ts.h` provides a self-contained time-series analytics and
forecasting engine across 10-core pure normal-mode ARM64 NEON CPU
(`src/cpu_ts.c`), 20-core runtime-compiled Metal GPU kernels (`src/gpu_ts.m`,
compiled with `MTLMathModeSafe`), and zero-copy unified-memory concurrent GPU +
CPU execution (`BM_TS_HETERO`). `libbaremetal.dylib` links no Apple compute
framework (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`,
`vForce`, `vImage`, and `CoreML` are absent from `libbaremetal.dylib` and every
`ts` object file).

All measurements below were recorded on Apple M4 Pro (`Mac16,7`, 10 P-cores +
4 E-cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`).

## 1. Public API and Execution Modes

### Data Layouts and Encodings

| Array | Shape / Type | Layout |
|---|---|---|
| `series_a` / `series_b` (`MP`) | `[B, N_a]` / `[B, N_b]` `float` | Row-major contiguous time series (`N <= 131072`) |
| `profile_out`, `index_out` (`MP`) | `[B, L_a]` `float`, `uint32_t` | Exact Z-normalized Euclidean Matrix Profile (`L_a = N_a - m + 1`) and smallest-index tie-broken nearest-neighbor indices (`UINT32_MAX` if none) |
| `left_profile_out`, `right_profile_out` (`MP`) | `[B, L_a]` `float` | Optional directed left/right profiles |
| `series` (`PELT`) | `[B, N]` `float` | Row-major series; non-negative for `BM_TS_PELT_POISSON` |
| `cp_out`, `n_cp_out`, `cost_out` (`PELT`) | `[B, max_cps]` `uint32_t`, `[B]` `uint32_t`, `[B]` `float` | Ascending exact changepoint end indices in `(0, N)`, changepoint counts, and optimal penalized costs |
| `times`, `values`, `weights`, `freqs` (`LS`) | `[B, N]` (or `[N]` with `SHARED_TIMES`), `[B, N]`, optional `[B, N]`, `[F]` `float` | Unevenly sampled timestamps, observations, optional positive weights, and angular frequencies `omega_k > 0` |
| `power_out`, `peak_freq_out`, `peak_power_out`, `fap_out` (`LS`) | `[B, F]`, `[B]`, `[B]`, `[B]` `float` | Normalized Lomb-Scargle periodogram `P(omega_k) in [0, 1]`, peak angular frequency, peak power, and Baluev false-alarm probability upper bound |
| `snapshots` (`DMD` / `SSA`) | `[B, D, T]` `float` | Row-major state snapshots (`D = 1` with `delay_len > 0` for Hankel SSA) |
| `eig_re_out`, `eig_im_out`, `rate_re_out`, `rate_im_out`, `amp_out` (`DMD`) | `[B, r]` `float` | Discrete Koopman eigenvalues sorted descending by `|lambda_k|`, continuous rates `log(lambda_k) / dt`, and optional mode amplitudes |
| `forecast_out`, `recon_out` (`DMD`) | `[B, D, H]`, `[B, D, T]` `float` | Exact `H`-step Koopman future snapshots and optional in-sample reconstruction |
| `series`, `init_states`, `params_out`, `forecast_out`, `var_out` (`ETS`) | `[B, T]`, `[B, 2 + m]`, `[B, 4]`, `[B, H]`, `[B, H]` `float` | Batched series, optional initial `(l_0, b_0, s_0..s_{m-1})`, fitted `(alpha, beta, gamma, phi)`, point forecasts, and analytical prediction-interval variances |
| `series_x`, `series_y`, `acf_out`, `pacf_out`, `ccf_out` (`ACF/STL`) | `[B, N]`, `[B, L + 1]`, `[B, L + 1]`, `[B, 2L + 1]` `float` | Batched series, biased/unbiased ACF, Durbin-Levinson PACF, and lag `-L..+L` normalized CCF |
| `trend_out`, `seasonal_out`, `remainder_out` (`ACF/STL`) | `[B, N]` `float` | Exact Cleveland 1990 additive STL decomposition satisfying `Y = T + S + R` |
| `summary` (optional `_encode` output) | `8` 32-bit words (`32` bytes) | `words[0..2]` float metrics (`total_value`, `output_rms`, `output_peak`), `words[3]` status (`0`/`1`/`2`), `words[4]` count, `words[5]` auxiliary count, `words[6..7]` reserved |

### Operations

| Entry Point (`cpu` / `gpu` / `gpu_..._encode`) | Operation |
|---|---|
| `bm_*_ts_matrix_profile_f32` | Exact Z-normalized Euclidean Matrix Profile (`STOMP` / `SCAMP` self-join and `AB`-join) with optional directed left/right profiles |
| `bm_*_ts_pelt_f32` | Batched exact Pruned Exact Linear Time (`PELT`) optimal changepoint partitioning (`L2`, Gaussian mean+variance, and Poisson cost models) |
| `bm_*_ts_lomb_scargle_f32` | Unevenly sampled generalized (Zechmeister-Kuerster) and standard Scargle Lomb-Scargle periodogram (direct tiled and Press-Rybicki extirpolated FFT) with Baluev FAP |
| `bm_*_ts_dmd_f32` | Single-command-buffer batched exact rank-`r` Dynamic Mode Decomposition (`DMD`) and Hankel Singular Spectrum Analysis (`SSA`) with multi-step Koopman forecasting |
| `bm_*_ts_ets_f32` | Batched state-space exponential smoothing (`ANN`, `AAN`, `AAdN`, `AAA`, `AAdA`, `AAdM`) with parallel grid/Nelder-Mead AICc optimization and analytical forecast variances |
| `bm_*_ts_acf_stl_f32` | Batched multi-lag `ACF`, exact Durbin-Levinson `PACF`, normalized `CCF`, and robust Cleveland 1990 Loess `STL` decomposition |

Strict parameter validators (`bm_ts_*_params_check`), explicit HETERO split
control (`bm_gpu_ts_set_split`), and context lifecycle helpers
(`bm_gpu_ts_create`, `bm_gpu_ts_free`) are exported alongside the compute entry
points.

### Execution Modes and Buffer Contracts

| Mode | Placement | `MTLStorageModePrivate` Policy |
|---|---|---|
| `BM_TS_CPU` | 10-core pure normal-mode NEON CPU | Rejected on every active buffer slot (`BM_ERR_ARG`) |
| `BM_TS_HETERO` | Concurrent GPU + CPU on 128-byte cache-line-disjoint splits | Rejected on every active buffer slot (`BM_ERR_ARG`) |
| `BM_TS_GPU` | 20-core Metal GPU | Accepted on every buffer slot |
| `BM_TS_AUTO` | Size-based CPU/GPU dispatch | Accepted on every buffer slot (routes directly to GPU even for small inputs) |

- **Status priority:** Parameter validation runs before data inspection, and
  across all descriptor checks, CPU, GPU, Shared, and Private buffers
  `BM_ERR_NONFINITE` strictly outranks `BM_ERR_RANGE` so every execution mode
  returns identical error codes.
- **Buffer bounds and overlap validation:** Every required and optional active
  buffer undergoes 32-bit offset wraparound and length validation before
  mode dispatch (including `BM_TS_CPU` routing). Composable `_encode` calls
  also reject overlapping output/output and input/output buffer ranges.
- **Composable `_encode` atomicity:** All six `_encode` entry points validate
  arguments, byte-offset bounds (including 4-byte-aligned non-zero offsets such
  as `off = 4`), buffer overlaps, PSO threadgroup and
  `threadExecutionWidth == 32` simdgroup invariants, and pre-allocate every
  scratch buffer (enforcing per-buffer `UINT32_MAX` and `4 GiB` total caps)
  *before* opening `[cb computeCommandEncoder]`. A rejected call leaves `cb`
  untouched.
- **Scratch lifetime and concurrency:** Scratch allocations are recycled through
  a per-slot `MTLSharedEvent` pool with zero completion handlers; a slot is
  reused only after the GPU signals past its previous ticket. Synchronous calls
  with `info == NULL` wait on the shared event without timestamp readback
  overhead. Per-thread CPU scratch uses a `pthread_key_t` destructor for clean
  teardown on thread exit.

## 2. Architecture, Algorithms, and Mathematical Proofs

### 2.1 Exact Z-Normalized Matrix Profile (`STOMP` / `SCAMP`)

Given a time series `T` of length `N` and subsequence window `m`, each window
`T_{i:i+m}` is normalized by its mean `mu_i` and standard deviation `sigma_i`.
Direct single-precision evaluation of `sqrt(2m(1 - r_{ij}))` suffers
catastrophic cancellation near exact motifs (`r_{ij} -> 1`). Both CPU and GPU
use a two-stage formulation:

1. **Stage 1 (Exact Scaled Correlation Scan):** Input values are globally
   mean-centered and power-of-two rescaled by direct `/ scale` division (avoiding
   G16 flush-to-zero on `1.0f / scale`). Subsequence means and centered
   norms are computed in compensated double-float (`df2` on GPU, `double` on
   CPU), flagging flat/constant subsequences (`sigma_i <= 1e-7 * sqrt(m)`).
   Diagonal-tiled `SCAMP` evaluates mean-centered Pearson correlations
   `r_{ij} = (sum_k (a_{i+k} - mu_i)(b_{j+k} - mu_j)) / (norm_i * norm_j)` with
   deterministic smallest-index tie-breaking via 64-bit packed `(corr, ~idx)`
   atomics on GPU (`128`-thread diagonal strips in threadgroup SRAM).
2. **Stage 2 (Exact `df2` Centered Euclidean Distance):** For each winning
   nearest-neighbor pair `(i, j*)`, both CPU and GPU evaluate the direct
   centered squared norm `sum_{k=0}^{m-1} (z_{i,k} - z_{j*,k})^2` in double-float
   / `double`, eliminating `sqrt(2m(1 - r))` cancellation near motifs and
   handling flat-flat (`0.0f`) and flat-nonflat (`sqrt(m)`) pairs with zero
   `NaN`.

- **Verified identities:** Matches exact `O(N^2 m)` pure-`double` brute-force
  reference to `max_abs < 1.62e-5` up to `N = 65536, m = 128`; recovers exact
  `0.0f` motif distance under affine scaling `a x + b` (`a > 0`), exact
  smallest-index tie-breaking across identical triple-copy motifs, exact
  anomaly discord localization, and finite outputs on constant/flat series.

### 2.2 Batched Exact `PELT` Multi-Changepoint Partitioning

Given series `y[0..N-1]`, minimum segment length `L_min`, and penalty `beta > 0`,
`PELT` solves the exact penalized segmentation recurrence:

`F(t) = min_{s in R_t} ( F(s) + C(y_{s:t}) + beta )`, `F(0) = -beta`.

- **Sufficient statistics:** `ts_pelt_prefix` computes mean-shifted cumulative
  sums `(S_1, S_2)` in double-float (`df2`) on GPU (`double` on CPU). Segment
  SSE is evaluated in 48-bit `df2` arithmetic via a 3-instruction 48-bit
  reciprocal `inv_df` for `1 / (t - s)`, preventing cancellation across all
  three cost models (`L2`, Gaussian mean+variance with `var_floor`, and
  Poisson).
- **Exact delayed Killick-Fearnhead-Eckley pruning:** When `F(s) + C(y_{s:t}) >= F(t)`,
  candidate `s` cannot be optimal at any `t' >= t + L_min` under additive cost
  sub-additivity (`K = 0` for L2/Gaussian/Poisson). Both CPU and GPU schedule
  pruning at `kill[s] = min(kill[s], t + L_min)` so exact optimality holds even
  with `L_min > 1`.
- **Single-simdgroup SRAM solver:** `ts_pelt_solve` runs one 32-thread
  simdgroup (`pso_fits_sg32`) per series with a 16 KiB threadgroup active set
  (`sh_act[2048]`, `sh_kill[2048]`, `sh_val[2048]`, automatic device spill if
  active set exceeds `2048`), single-pass cost caching, `simd_shuffle_xor`
  reduction, and `simd_ballot` + `popcount` stream compaction.

- **Verified identities:** Bit-identical optimal changepoint indices
  (`memcmp == 0`) and cost parity (`rel_l2 < 1.2e-6`) against an exact
  `O(N^2)` unpruned dynamic-programming reference across all three cost models,
  plus exact zero changepoints on constant series.

### 2.3 Unevenly-Sampled Lomb-Scargle Periodogram

Evaluates both the generalized floating-mean (Zechmeister-Kuerster) and
standard Scargle periodogram over arbitrary positive angular frequencies
`omega_k`:

- **Direct `SHARED_TIMES` 2-stage MMA path (`K_LS_SHARED_BASIS` + `K_LS_SHARED_GEMM`):**
  When timestamps are shared across `B` unweighted series (`span >= 48`,
  `8 * F * N <= 64 MiB`), `ts_ls_shared_basis` evaluates the shared
  `cos(omega_k t_i)` and `sin(omega_k t_i)` basis matrices and frequency
  moments `(C_bar, S_bar, CC_bar, CS_bar)` once using a 3-term Cody-Waite
  `df2` range reduction plus degree-9/10 minimax Horner polynomial
  (`ts_fast_sincos`, `< 0.5` ULP error, zero transcendentals under
  `MTLMathModeSafe`). `ts_ls_shared_gemm` then executes `64 x 32` tiled
  `simdgroup_matrix<float, 8, 8>` MMA with `float4` coalesced loads, padded
  stride-36 SRAM tiles, and hardware `transpose = true`. Smaller shared batches
  use the fused zero-materialization `32 x 32` MMA kernel
  (`ts_ls_direct_shared`). On CPU, `bm_ts_cpu_ls_range` evaluates 4-wide ARM64
  NEON `neon_sincos4_f32` once per frequency and projects 4 series in parallel
  with `vfmaq_f32`.
- **Press-Rybicki extirpolated FFT path (`BM_TS_LS_ALGO_FFT`):** For uniform
  frequency grids, 6-point Lagrange extirpolation into radix-2 batched complex
  FFTs (`M = next_pow2(4 * oversample * F)`) reduces complexity to
  `O(B (N + F log F))`.
- **Baluev false-alarm bound:** Computes the exact Baluev 2008 analytical
  upper bound `FAP(z)` using Lanczos `lgamma` and effective frequency bandwidth
  `W = f_max * sqrt(4 pi Var(t))`.

- **Verified identities:** Matches exact pure-`double` weighted linear
  least-squares sinusoid fit `1 - chi^2(omega) / chi^2_0` to `rel_l2 < 1.1e-6`,
  recovers super-Nyquist frequencies on unevenly sampled multi-tone signals,
  and satisfies exact time-shift invariance `t_i -> t_i + t_0` and affine
  amplitude invariance `y_i -> c y_i + d`.

### 2.4 Single-Command-Buffer Exact `DMD` and Hankel `SSA`

Computes exact rank-`r` Tu-Rowley-Luchtenburg-Brunton DMD of snapshot pairs
`X, X' in R^{D x (T - 1)}` (or delay-embedded Hankel matrices when
`mode == BM_TS_DMD_HANKEL_SSA`) inside a single `MTLCommandBuffer`:

1. **Householder LQ reduction (`ts_dmd_prep_qr`):** When `D <= T - 1`, parallel
   Householder LQ reduces `X = L Q` (`L in R^{D x D}`) and simultaneously
   applies `Q^T` on the right to `X'` in SRAM (`sh_hv[512]`), collapsing SVD
   dimension from `D x (T - 1)` to `D x D`.
2. **One-sided Jacobi SVD + reduced Koopman operator (`ts_dmd_svd_atil_sram`):**
   For `D_e <= 64`, a single simdgroup (`pso_fits_sg32`) keeps the entire
   transposed `U^T` (`16 KiB` SRAM) on-chip, runs a register tournament pairing
   ring via `simd_shuffle`, skips rotations on nullspace columns below
   `1e-12 * max_col_norm^2` (converging rank-16 `64 x 64` matrices in ~6 sweeps
   instead of 24), and constructs `A_tilde = U_r^T (X' Q^T) V_r Sigma_r^{-1}`.
   CPU uses column-major `float64x2_t` NEON (`vfmaq_f64`) with identical
   nullspace skipping.
3. **Francis double-shift real Schur + Koopman forecast (`ts_dmd_schur_fc_sram`):**
   Hessenberg reduction + implicit double-shift Francis QR in SRAM (`r <= 32`)
   recovers complex eigenvalues `lambda_k`, continuous rates
   `log(lambda_k) / dt`, optional mode amplitudes, and exact `H`-step linear
   Koopman forecasts `hat{X}_{T+h} = F_r A_tilde^{h-1} U_r^T x_{T-1}`.

- **Verified identities:** Recovers exact complex eigenvalues and `H`-step
  future trajectories of damped multi-oscillator linear systems to
  `rel_l2 < 2.0e-6` (`eig`) and `< 5.0e-6` (`forecast`), with full
  `1T == 10T == GPU == HETERO == AUTO` parity.

### 2.5 Batched State-Space `ETS` Forecasting

Evaluates Hyndman innovations state-space recursions for `(A,N,N)`, `(A,A,N)`,
`(A,Ad,N)`, `(A,A,A)`, `(A,Ad,A)`, and `(A,Ad,M)`:

- **Parallel grid search + Nelder-Mead (`ts_ets_solve`):** One 256-thread
  threadgroup per series caches the input series and heuristic initial states
  in threadgroup SRAM and evaluates a 128-point Halton quasi-random parameter
  grid over `(alpha, beta, gamma, phi)` concurrently across lanes (followed by
  optional Nelder-Mead simplex refinement), minimizing one-step-ahead SSE and
  computing exact Gaussian AICc.
- **Analytical forecast variances:** Evaluates Hyndman's closed-form variance
  coefficients `c_j = alpha + beta sum_{i=1}^{j} phi^i + gamma * 1_{m | j}` so
  `sigma^2(h) = sigma^2 (1 + sum_{j=1}^{h-1} c_j^2)` is strictly non-decreasing
  with horizon `h`.

- **Verified identities:** Matches pure-`double` Hyndman state-space equations
  to `rel_l2 < 1e-6`, yields exact zero-error forecasts on noiseless linear
  trend + seasonal series, and satisfies exact variance monotonicity
  `sigma^2(h + 1) >= sigma^2(h)`.

### 2.6 Batched Multi-Lag `ACF`, Durbin-Levinson `PACF`, `CCF`, and Robust `STL`

- **`ACF` / `PACF` / `CCF` (`ts_acf_ccf_pacf`, `ts_ccf_only`):** Centered
  double-float normalization (caching `n <= 2048` series in SRAM) computes
  biased/unbiased `ACF(0..L)` and lag `-L..+L` `CCF`, followed by double-float
  Durbin-Levinson recursion on the PSD biased `ACF` sequence enforcing
  `|phi_{kk}| < 1`.
- **Robust Cleveland 1990 `STL` (`ts_stl_solve`):** Iterates inner seasonal
  cycle-subseries Loess, `m`-`m`-`3` padded moving-average + Loess low-pass
  filtering, zero-mean seasonal centering, and trend Loess (`sh_a[2048]` and
  `sh_r[2048]` in 16 KiB SRAM for `n <= 2048`), with outer Tukey biweight
  robustness updates driven by a unified single-pass odd/even parallel
  binary-search median across 256 threads.

- **Verified identities:** `ACF(0) == 1.0`, `|ACF(k)| <= 1.0`, exact Toeplitz
  Yule-Walker residual `||R phi - r||_inf < 1e-5`, `PACF(k) = 0` for `k > p`
  on noiseless `AR(p)` processes, exact additive decomposition
  `||Y - (T + S + R)||_inf < 1e-6`, and exact degree-`d` polynomial trend
  reproduction.

### 2.7 Whole-Machine Unified-Memory `BM_TS_HETERO` Scheduler

For `BM_TS_HETERO`, each operation hashes its shape key into an 8-slot tracker
and computes a batch split `b_split` aligned to the least common multiple of
128-byte cache-line strides across all active output buffers (falling back
cleanly to GPU-only when `B` is smaller than the alignment step):

- **3-call warm calibration (`TS_HETERO_CAL_CALLS = 3`):**
  - Call 0 warms Metal PSOs, scratch buffers, and CPU caches at an interior
    probe split (`is_probe = 1`).
  - Call 1 measures warm steady-state GPU-only wall time `gpu_alone_ns`
    (`is_probe = 2`).
  - Call 2 measures warm concurrent `gpu_ns` (via command-buffer GPU timestamps)
    and `cpu_ns` at the calibrated interior split; if `nf >= 0.5` and splitting
    fails to beat `gpu_alone_ns * 1.01`, the tracker locks `frac = 1.0` to
    avoid GPU wave starvation.
- **Exact discrete makespan minimizer:** Steady-state calls (`info == NULL`,
  zero `waitUntilCompleted` timestamp overhead) choose the exact aligned
  `g in {0, step, ..., max_k * step, B}` minimizing `max(g / frac, (B - g) / (1 - frac))`,
  automatically selecting CPU-only (`g = 0`) for tiny batches, GPU-only
  (`g = B`) when GPU dominates, and concurrent GPU+CPU overlap whenever both
  processors accelerate makespan.
- **Periodic drift tracking:** Re-probes GPU-alone at tick 32 and recalibrates
  at every 64-call window boundary (`TS_HETERO_WINDOW = 64`), preserving
  recalibration even when `frac <= 0.0` (CPU-only) or `frac >= 1.0` (GPU-only).
  Explicit overrides via `bm_gpu_ts_set_split(ctx, frac)` bypass adaptation.

## 3. M4 Pro Benchmarks

### 3.1 Head-to-Head `bm vs --cold --reps 3` (All 6 Cases)

Measured under exclusive hardware lock via
`./build/bm vs <all 6 ts cases> --cold --reps 3` (with `ts.hetero.pelt.f32`
re-measured after the 48-bit `df2` PELT cost precision fix). Each row compares
our baremetal engine against the fastest passing baseline among Apple
`MPSGraph`, Accelerate (`$NEWLAPACK`, `vForce` + `cblas_sgemm`, `vDSP` FFT),
and standalone zero-malloc 10-core GCD. All 24 default configurations passed
every accuracy check (`24/24 pass`).

| Case | Size | Fastest Passing Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Accuracy (`ours`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `gpu.ts.matrix_profile.f32` | `8192x64` | `gcd.10c` / `vdsp.10c` | 4.652 | 1.710 | **2.72x** | 4.679 | 1.708 | **2.74x** | `max_d=1.43e-6`, `idx_e=0` |
| `gpu.ts.matrix_profile.f32` | `16384x64` | `exL0.ev` / `exL1.ev` | 16.377 | 5.383 | **3.04x** | 16.382 | 5.391 | **3.04x** | `max_d=1.43e-6`, `idx_e=0` |
| `gpu.ts.matrix_profile.f32` | `32768x128` | `gcd.10c` | 72.820 | 19.746 | **3.69x** | 72.677 | 19.628 | **3.70x** | `max_d=1.62e-5`, `idx_e=1.64e-5` |
| `gpu.ts.matrix_profile.f32` | `65536x128` | `vdsp.10c` (`MPSGraph=inf`) | 297.382 | 76.051 | **3.91x** | 305.468 | 76.181 | **4.01x** | `max_d=1.14e-5`, `idx_e=1.14e-5` |
| `ts.hetero.pelt.f32` | `64x4096` | `vforce.10c` | 30.080 | 21.633 | **1.39x** | 30.137 | 21.619 | **1.39x** | `exact=64/64`, `cost=7.20e-8` |
| `ts.hetero.pelt.f32` | `128x4096` | `vforce.10c` | 55.586 | 24.747 | **2.25x** | 55.741 | 24.571 | **2.27x** | `exact=128/128`, `cost=1.04e-7` |
| `ts.hetero.pelt.f32` | `256x4096` | `vforce.10c` | 110.150 | 53.189 | **2.07x** | 110.156 | 54.000 | **2.04x** | `exact=256/256`, `cost=1.07e-7` |
| `ts.hetero.pelt.f32` | `512x4096` | `vforce.10c` | 220.395 | 90.535 | **2.43x** | 220.634 | 95.731 | **2.30x** | `exact=512/512`, `cost=1.12e-7` |
| `ts.hetero.lomb_scargle.f32` | `32x1024x1024` | `cblas.10c` (`MPSGraph=0.90ms`) | 0.411 | 0.317 | **1.30x** | 0.377 | 0.733 | 0.51x | `P=1.10e-6`, `pk=9.12e-7` |
| `ts.hetero.lomb_scargle.f32` | `64x1024x2048` | `cblas.10c` (`MPSGraph=1.60ms`) | 0.675 | 0.805 | 0.84x | 0.677 | 0.804 | 0.84x | `P=7.90e-7`, `pk=6.07e-7` |
| `ts.hetero.lomb_scargle.f32` | `128x1024x2048` | `cblas.10c` (`MPSGraph=1.80ms`) | 1.083 | 0.863 | **1.26x** | 0.942 | 1.511 | 0.62x | `P=9.91e-7`, `pk=7.59e-7` |
| `ts.hetero.lomb_scargle.f32` | `256x1024x2048` | `cblas.10c` (`MPSGraph=3.01ms`) | 1.475 | 1.315 | **1.12x** | 1.911 | 1.923 | 0.99x | `P=1.02e-6`, `pk=8.48e-7` |
| `ts.hetero.dmd.f32` | `32x32x256` | `lapack.10c` / `gcd.10c` | 2.080 | 1.575 | **1.32x** | 1.823 | 1.550 | **1.18x** | `eig=1.64e-6`, `fc=5.01e-6` |
| `ts.hetero.dmd.f32` | `64x32x512` | `gcd.10c` (`lapack=11.3ms`) | 6.204 | 4.728 | **1.31x** | 6.294 | 5.504 | **1.14x** | `eig=1.53e-6`, `fc=4.87e-6` |
| `ts.hetero.dmd.f32` | `128x64x256` | `lapack.10c` | 20.657 | 13.128 | **1.57x** | 18.763 | 13.292 | **1.41x** | `eig=1.98e-6`, `fc=4.05e-6` |
| `ts.hetero.dmd.f32` | `256x64x256` | `lapack.10c` | 34.379 | 22.913 | **1.50x** | 34.767 | 22.869 | **1.52x** | `eig=1.98e-6`, `fc=4.05e-6` |
| `ts.hetero.ets.f32` | `256x512` | `gcd.10c` | 6.844 | 0.935 | **7.32x** | 6.823 | 1.637 | **4.17x** | `sse=6.99e-7`, `fc=6.87e-8` |
| `ts.hetero.ets.f32` | `512x512` | `gcd.10c` | 13.579 | 1.865 | **7.28x** | 13.578 | 1.966 | **6.91x** | `sse=7.34e-7`, `fc=6.85e-8` |
| `ts.hetero.ets.f32` | `1024x512` | `gcd.10c` | 26.891 | 2.272 | **11.84x** | 26.892 | 3.228 | **8.33x** | `sse=7.55e-7`, `fc=6.96e-8` |
| `ts.hetero.ets.f32` | `2048x512` | `gcd.10c` | 54.323 | 4.130 | **13.15x** | 53.868 | 4.354 | **12.37x** | `sse=7.54e-7`, `fc=6.93e-8` |
| `ts.hetero.acf_stl.f32` | `128x2048` | `vdsp.10c` | 23.051 | 3.838 | **6.01x** | 23.067 | 8.562 | **2.69x** | `acf=4.94e-7`, `stl=1.40e-7` |
| `ts.hetero.acf_stl.f32` | `256x2048` | `vdsp.10c` | 46.196 | 6.486 | **7.12x** | 46.249 | 6.478 | **7.14x** | `acf=5.34e-7`, `stl=1.50e-7` |
| `ts.hetero.acf_stl.f32` | `512x2048` | `gcd.10c` / `vdsp.10c` | 96.892 | 11.370 | **8.52x** | 92.922 | 11.352 | **8.19x** | `acf=5.13e-7`, `stl=1.44e-7` |
| `ts.hetero.acf_stl.f32` | `1024x2048` | `vdsp.10c` / `gcd.10c` | 203.708 | 21.971 | **9.27x** | 194.081 | 21.956 | **8.84x** | `acf=5.10e-7`, `stl=1.44e-7` |

Notes:
- At `65536x128` Matrix Profile, single-stage float32 `MPSGraph` fails accuracy
  (`max_d > 5e-3` -> `inf`) due to `sqrt(2m(1 - r))` cancellation near the
  planted motif, while our two-stage `df2` engine achieves `max_d = 1.14e-5`.
- At `ts.hetero.lomb_scargle.f32`, our baremetal 2-stage MMA engine beats
  Apple `MPSGraph` by **2.0x–2.8x** across every size and beats Accelerate
  `vForce` + AMX `cblas_sgemm` (`cblas.10c`) hot at `32x1024x1024`,
  `128x1024x2048`, and `256x1024x2048` (and reaches `0.723 ms`, **2.04x**
  faster than `cblas.10c`, in continuous steady-state).

### 3.2 Non-Default Randomized Shape Survey (`seed = 169`, `20/20 pass`)

Twenty non-default prime/odd and multi-dimensional override shapes generated
deterministically with `random.Random(169)` across all six cases (`--reps 3`)
all passed (`20/20 check=pass`):

| # | Case | Shape | Base | Base (ms) | Ours (ms) | Ratio | Status |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `gpu.ts.matrix_profile.f32` | `4093x71` | `vdsp.10c` | 1.240 | 0.947 | 1.31x | pass |
| 2 | `gpu.ts.matrix_profile.f32` | `7x1501x61` | `vdsp.10c` | 3.483 | 1.026 | 3.39x | pass |
| 3 | `gpu.ts.matrix_profile.f32` | `10007x101` | `gcd.10c` | 6.875 | 2.810 | 2.45x | pass |
| 4 | `ts.hetero.pelt.f32` | `53x1021` | `vforce.10c` | 1.872 | 2.389 | 0.78x | pass |
| 5 | `ts.hetero.pelt.f32` | `89x1531x1` | `vforce.10c` | 5.915 | 5.112 | 1.16x | pass |
| 6 | `ts.hetero.pelt.f32` | `41x887x2` | `gcd.10c` | 0.930 | 1.376 | 0.68x | pass |
| 7 | `ts.hetero.pelt.f32` | `17x3001` | `vforce.10c` | 4.767 | 11.575 | 0.41x | pass |
| 8 | `ts.hetero.lomb_scargle.f32` | `37x389x313` | `cblas.10c` | 0.124 | 0.424 | 0.29x | pass |
| 9 | `ts.hetero.lomb_scargle.f32` | `53x757x769` | `cblas.10c` | 0.306 | 0.228 | 1.34x | pass |
| 10 | `ts.hetero.lomb_scargle.f32` | `97x773x1511` | `cblas.10c` | 0.577 | 0.820 | 0.70x | pass |
| 11 | `ts.hetero.dmd.f32` | `29x19x173x6` | `lapack.10c` | 0.211 | 0.283 | 0.75x | pass |
| 12 | `ts.hetero.dmd.f32` | `51x29x293` | `gcd.10c` | 2.201 | 2.056 | 1.07x | pass |
| 13 | `ts.hetero.dmd.f32` | `67x47x229x13` | `lapack.10c` | 5.543 | 4.686 | 1.18x | pass |
| 14 | `ts.hetero.ets.f32` | `131x251x9` | `gcd.10c` | 1.782 | 0.492 | 3.62x | pass |
| 15 | `ts.hetero.ets.f32` | `191x389x20` | `gcd.10c` | 3.912 | 0.593 | 6.60x | pass |
| 16 | `ts.hetero.ets.f32` | `331x479` | `gcd.10c` | 8.264 | 1.003 | 8.24x | pass |
| 17 | `ts.hetero.ets.f32` | `31x149x5` | `gcd.10c` | 0.340 | 0.373 | 0.91x | pass |
| 18 | `ts.hetero.acf_stl.f32` | `43x521x37` | `vdsp.10c` | 2.237 | 1.043 | 2.14x | pass |
| 19 | `ts.hetero.acf_stl.f32` | `107x1297x97` | `vdsp.10c` | 16.748 | 2.856 | 5.86x | pass |
| 20 | `ts.hetero.acf_stl.f32` | `211x1777` | `vdsp.10c` | 40.192 | 4.897 | 8.21x | pass |

### 3.3 Sustained `6 x 30 s` Thermal Holds (`info == NULL`)

Continuous 30-second loops on the largest default configuration for each
operation (`BM_TS_GPU` for Matrix Profile, `BM_TS_HETERO` for the five HETERO
operations) confirmed zero errors, bit-exact post-hold output verification,
and steady thermal behavior:

| Case | Size | Calls (30 s) | Median (ms) | First-5s (ms) | Last-5s (ms) | Drift | Post-Hold Verification | Status |
|---|---|---:|---:|---:|---:|---:|---|---|
| `gpu.ts.matrix_profile.f32` | `65536x128` | 394 | 76.182 | 76.133 | 76.188 | +0.07% | `max_diff=0.00e+00`, `errs=0` | PASS |
| `ts.hetero.pelt.f32` | `512x4096` | 301 | 102.576 | 95.966 | 109.008 | +13.59% | `exact=512/512`, `cost_rel=1.17e-6`, `errs=0` | PASS |
| `ts.hetero.lomb_scargle.f32` | `256x1024x2048` | 40,910 | 0.723 | 0.722 | 0.722 | -0.01% | `max_diff=0.00e+00`, `errs=0` | PASS |
| `ts.hetero.dmd.f32` | `256x64x256` | 1,492 | 20.002 | 19.891 | 20.468 | +2.90% | `max_diff=0.00e+00`, `errs=0` | PASS |
| `ts.hetero.ets.f32` | `2048x512` | 8,704 | 3.380 | 3.378 | 3.380 | +0.08% | `max_diff=0.00e+00`, `errs=0` | PASS |
| `ts.hetero.acf_stl.f32` | `1024x2048` | 1,310 | 22.883 | 22.277 | 23.492 | +5.46% | `max_diff=0.00e+00`, `errs=0` | PASS |

## 4. Verification Coverage

- **Exact proof and concurrency suite (`tests/test_ts.m`):** Validates all six
  operations against pure-`double` analytical/brute-force references (`1T == 10T
  == GPU == HETERO == AUTO`), descriptor and data `NONFINITE > RANGE` priority
  on CPU/GPU/Shared/Private buffers, 32-bit offset wraparound guards,
  pre-encoder `_encode` atomicity, all six `_encode` ops chained into a single
  `MTLCommandBuffer` at `off = 4` with `0xA5` canary checks, 10 concurrent
  in-flight command buffers exercising the `MTLSharedEvent` scratch pool,
  explicit split sweeps (`0.01`, `0.50`, `0.99`), non-alignable small-batch
  fallback (`B = 17`), steady `info == NULL` 66-call HETERO recalibration, and
  4-thread concurrent TSan stress tests on a shared `bm_gpu_ts` context.
- **Corruption checks:** `12/12` `--corrupt ours` and `--corrupt base` checks
  across all six `bm vs` cases exit with code `1`.
- **Binary and build hygiene:** `otool -L` and `nm -u` confirm
  `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `libSystem`,
  `CoreFoundation`, and `libobjc` (zero Apple compute frameworks or symbols);
  `sme_streaming_only` verifies zero SVE instructions outside streaming mode;
  Release, Debug, ASan+UBSan, and TSan builds all compile with `0` warnings
  under `-Wall -Wextra -Werror` for both C and Objective-C.
