# Computational Game Theory Engine (`game`)

`include/baremetal/game.h` implements six batched computational game theory,
multi-agent equilibrium, and cooperative allocation solvers: zero-sum matrix
games (`OMWU` / alternating predictive `RM+`), extensive-form imperfect-information
trees (`CFR+` / `DCFR`), general-sum bimatrix logit Quantal Response Equilibrium
(`QRE`) continuation, Correlated and Coarse Correlated Equilibria (`CE` / `CCE`),
evolutionary replicator-mutator ODE dynamics, and exact hypercube plus antithetic
Monte Carlo Shapley values and Banzhaf power indices. Every solver runs on the
CPU (10-core pure normal-mode ARM64 NEON), on the Metal GPU (20 runtime-compiled
compute pipelines under `MTLMathModeSafe`), or concurrently across both via
unified memory (`BM_GAME_HETERO`). `libbaremetal.dylib` links no Apple compute
frameworks (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`,
`vForce`, `vImage`, or `CoreML`).

All measurements below were recorded on Apple M4 Pro (`Mac16,7`), 10 performance
and 4 efficiency cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, against
streaming references of 229 GB/s (CPU, `bm mem`, 10 threads) and 247 GB/s (GPU).

## 1. Public API and Data Layout

Every input and output array is dense `float32`, except structural extensive-form
tree index arrays (`uint32_t`). Multi-game batches are contiguous in game-major
order (`game 0`, `game 1`, ..., `game n_games - 1`). Optional diagnostic buffers
`diag_out` use stride `BM_GAME_DIAG_STRIDE = 4` floats per game.

| Solver | Inputs | Outputs | Optional `diag_out[g*4 + 0..3]` | Entry Points |
|---|---|---|---|---|
| Zero-Sum (`zerosum`) | `a_in [G, M, N]` | `x_out [G, M]`, `y_out [G, N]` | `[v_game, v_low, v_high, duality_gap]` | `bm_{cpu,gpu}_game_zerosum_f32[_encode]` |
| Extensive-Form (`cfr`) | `node_meta [V, 4]`, `edge_child [E]`, `edge_prob [E]`, `level_off [L+1]`, `infoset_meta [I, 4]`, `payoffs [G, V]` | `strat_out [G, A]` | `[v1_avg, v1_br, v2_br_u1, exploitability]` | `bm_{cpu,gpu}_game_cfr_f32[_encode]` |
| Logit QRE (`qre`) | `a_in [G, M, N]`, `b_in [G, M, N]` | `x_out [G, M]`, `y_out [G, N]` | `[qre_res_inf, nash_eps, u1, u2]` | `bm_{cpu,gpu}_game_qre_f32[_encode]` |
| Correlated Eq. (`ce`) | `a_in [G, M, N]`, `b_in [G, M, N]` | `mu_out [G, M, N]` | `[max_regret, u1, u2, welfare]` | `bm_{cpu,gpu}_game_ce_f32[_encode]` |
| Replicator (`replicator`) | `a_in [G, M, N]`, `x0_in [G, M]`; asymmetric: `b_in [G, M, N]`, `y0_in [G, N]`; optional `q1_in [G, M, M]`, `q2_in [G, N, N]` | `x_out [G, M]`, optional `y_out [G, N]` | `[mean_fit, max_inv_adv, entropy, speed_l1]` | `bm_{cpu,gpu}_game_replicator_f32[_encode]` |
| Shapley & Banzhaf (`shapley`) | `EXACT`: `data_in [G, 2^n]`; `MC_*`: `data_in [G, n]`, optional `aux_in [G]` | `phi_out [G, n]`, optional `banzhaf_out [G, n]` | `[grand_v, phi_sum, eff_err, banzhaf_sum]` | `bm_{cpu,gpu}_game_shapley_f32[_encode]` |

### Parameter Caps and Defaults

Each solver exposes `bm_game_<op>_params_default(...)` and
`bm_game_<op>_params_check(const bm_game_<op>_params *)`:

- **Zero-Sum:** `n_games in [1, 262144]`, `m, n in [2, 64]`,
  `n_iters in [1, 8192]`, `algo in {BM_GAME_ZEROSUM_OMWU, BM_GAME_ZEROSUM_RM_PLUS}`,
  `step_size >= 0` (`0 -> 0.5f` on affine-normalized payoff), `tol >= 0`,
  flags `BM_GAME_ZS_FLAG_{LAST_ITER,UNIFORM_AVG,FIXED_ITERS}`.
- **CFR:** `n_games in [1, 65536]`, `n_nodes in [3, 512]`,
  `n_edges == n_nodes - 1`, `n_levels in [2, 32]`, `n_infosets in [1, 256]`,
  `total_actions in [2, 512]`, `n_iters in [1, 8192]`,
  `algo in {BM_GAME_CFR_PLUS, BM_GAME_CFR_DCFR}`,
  `dcfr_alpha, dcfr_gamma in [0, 10]`, `dcfr_beta in [-10, 10]`,
  flag `BM_GAME_CFR_FLAG_SKIP_EXPLOIT`.
- **Logit QRE:** `n_games in [1, 262144]`, `m, n in [2, 64]`,
  `n_steps in [1, 256]`, `max_newton in [0, 32]` (`0 -> 6`),
  `lambda_max >= 0`, `tol >= 0` (`0 -> 1e-6f`), `damping >= 0` (`0 -> 1e-6f`),
  flags `BM_GAME_QRE_FLAG_{FIXED_NEWTON,NO_PREDICTOR}`.
- **Correlated Equilibrium:** `n_games in [1, 65536]`, `m, n in [2, 32]`,
  `n_iters in [1, 8192]`, `welfare_weight >= 0`, `tol >= 0` (`0 -> 1e-5f`),
  `step_scale >= 0` (`0 -> 1.0f`),
  `algo in {BM_GAME_CE_PDHG, BM_GAME_CE_CCE_PDHG, BM_GAME_CE_SWAP_RM}`,
  flag `BM_GAME_CE_FLAG_FIXED_ITERS`.
- **Replicator:** `n_games in [1, 262144]`, `m, n in [2, 64]` (`n == m` in
  `BM_GAME_REP_SYMMETRIC`), `n_steps in [1, 8192]`, `dt >= FLT_MIN`,
  `mut_rate in [0, 1]`, `rep_mode in {BM_GAME_REP_SYMMETRIC, BM_GAME_REP_ASYMMETRIC}`.
- **Shapley / Banzhaf:** `n_games in [1, 65536]`,
  `n_players in [1, 20]` (`BM_GAME_SHAPLEY_EXACT`, capped at
  `n_games * 2^n_players <= 67108864`), or `n_players in [1, 512]` and
  `n_samples in [1, 65536]` antithetic permutation pairs for
  `BM_GAME_SHAPLEY_MC_{AIRPORT,VOTING,SYNERGY}` keyed by `uint64_t seed`.

### Execution Modes, `_encode`, and Diagnostics

`bm_gpu_game_create(device, queue, mode, &ctx, msg, msg_sz)` accepts
`BM_GAME_AUTO`, `BM_GAME_GPU`, `BM_GAME_CPU`, and `BM_GAME_HETERO`:

- Synchronous entry points take `bm_game_buf { void *buf; size_t off; }`
  (4-byte-aligned byte offsets). Under `BM_GAME_CPU` and `BM_GAME_HETERO`, any
  active `MTLStorageModePrivate` buffer is rejected with `BM_ERR_ARG`; under
  `BM_GAME_GPU` and `BM_GAME_AUTO`, private buffers run directly on the GPU.
- Pass `info == NULL` inside timed loops to avoid metric reduction overhead and
  use direct `MTLSharedEvent` spin waits. Passing non-NULL `bm_game_info *info`
  populates `gpu_items`, `cpu_items`, `iters_used`, `aux_count`, `total_value`,
  `aux_value`, `output_rms`, `output_peak`, and `gpu_ns`.
- Every `_encode` entry point appends compute dispatches onto a caller-owned
  `id<MTLCommandBuffer>` without waiting or inspecting shared input contents on
  the host, allowing multiple solvers to compose inside a single command buffer.
  An optional 48-byte `summary` buffer (`BM_GAME_SUMMARY_WORDS = 12`) receives
  the aggregate values, status (`0.0f = BM_OK`, `1.0f = BM_ERR_NONFINITE`,
  `2.0f = BM_ERR_RANGE`), counts, scaled sum-of-squares pair, output RMS, and
  raw status bitmask.

## 2. Algorithms and Analytical Identities

### 2.1 Zero-Sum Matrix Games (`zerosum`)

Given $A \in \mathbb{R}^{M \times N}$, the solver normalizes
$\tilde{A} = (A - c) / s$ with $c = \frac{1}{2}(\max A + \min A)$ and
$s = \frac{1}{2}(\max A - \min A)$ (degenerate matrices with $s < \text{FLT\_MIN}$
immediately return uniform strategies, preserving exact affine equivariance
$v(\alpha A + \beta \mathbf{1}\mathbf{1}^T) = \alpha v(A) + \beta$ for $\alpha > 0$):

- **`OMWU`:** Optimistic Multiplicative Weights Update in stabilized log-space
  ($u_{t+1} = u_t - \eta(2 \tilde{A} y_t - \tilde{A} y_{t-1})$,
  $w_{t+1} = w_t + \eta(2 \tilde{A}^T x_t - \tilde{A}^T x_{t-1})$) with linear
  time-averaging weights $w_t = t + 1$ (or uniform average / last iterate via
  flags) and max-shifted log clamping (`>= -60.0f`).
- **`RM_PLUS`:** Alternating Predictive Regret Matching+ (`PRM+`), updating
  player 1 with current predictive regrets, re-evaluating player 2 against the
  updated $x_{t+1}$, flooring cumulative regrets at zero, and applying linear
  iterate averaging.
- **Certificate:** Reports $v = x^T A y$, $\underline{v} = \min_i (A y)_i$,
  $\overline{v} = \max_j (x^T A)_j$, and exact Von Neumann duality gap
  $\delta = \overline{v} - \underline{v} \ge 0$.

### 2.2 Extensive-Form Imperfect-Information Games (`cfr`)

Trees are encoded in level-order CSR form (`level_off[0..n_levels]` partitioning
nodes by depth so children of level $\ell$ reside strictly in level $\ell + 1$):

- **Top-down reach pass:** Propagates player-1 and player-2 reach probabilities
  $(r_1(v), r_2(v))$ from root to leaves, scaling both by chance probabilities at
  `CHANCE` nodes.
- **Bottom-up counterfactual value pass:** Evaluates terminal payoffs and
  aggregates node values upward by level; accumulates counterfactual regrets for
  the active player at each information set and applies either `CFR+` (alternating
  zero-floored regrets with linear strategy weighting $w_t = t + 1$) or `DCFR`
  (simultaneous discounting $t^\alpha / (t^\alpha + 1)$ on positive regrets,
  $t^\beta / (t^\beta + 1)$ on negative regrets, and $(t / (t + 1))^\gamma$ on
  strategy sums).
- **Exploitability certificate:** Computes exact best-response values
  $v_1^{\text{BR}}(\bar{\sigma}_2)$ and $v_2^{\text{BR}}(\bar{\sigma}_1)$ over
  the information-set tree and reports
  $\operatorname{Exploit}(\bar{\sigma}) = \frac{1}{2}(v_1^{\text{BR}} - v_2^{\text{BR}, u_1})$.
  On Kuhn Poker, `CFR+` converges to the analytical Nash value $v_1^* = -1/18$
  with exploitability $< 10^{-3}$.

### 2.3 General-Sum Logit QRE Continuation (`qre`)

Tracks the smooth principal branch of the logit Quantal Response Equilibrium
fixed point
$$x = \operatorname{softmax}(\lambda A y), \qquad y = \operatorname{softmax}(\lambda B^T x)$$
from $\lambda_0 = 0$ (uniform centroid) to $\lambda_{\max}$ in `n_steps` uniform
steps:

- **Reduced Schur-complement Jacobian:** Differentiating the fixed-point
  residual $F(x, y; \lambda) = 0$ yields a $2 \times 2$ block system with
  off-diagonal Jacobians $J_{12} = \lambda (\operatorname{diag}(x) - x x^T) A$
  and $J_{21} = \lambda (\operatorname{diag}(y) - y y^T) B^T$. Eliminating the
  larger block reduces each tangent predictor and Newton corrector step to a
  single $\min(M, N) \times \min(M, N)$ dense LU solve with partial pivoting and
  Levenberg-Marquardt damping (`damping` on the diagonal).
- **Backtracking line search & certificate:** Applies damped backtracking to
  monotonically reduce $\|F\|_\infty$, then outputs the exact logit residual
  $\max(\|x - \operatorname{softmax}(\lambda A y)\|_\infty, \|y - \operatorname{softmax}(\lambda B^T x)\|_\infty)$,
  Nash exploitability $\max(\max_i (A y)_i - x^T A y, \max_j (x^T B)_j - x^T B y)$,
  and expected utilities $(u_1, u_2)$.

### 2.4 Correlated and Coarse Correlated Equilibrium (`ce`)

Given bimatrix payoffs $(A, B) \in \mathbb{R}^{M \times N}$ normalized jointly by
their shared half-span:

- **`BM_GAME_CE_PDHG`:** Restarted Chambolle-Pock Primal-Dual Hybrid Gradient on
  the joint probability simplex $\mu \in \Delta_{M \times N}$ with $M^2 + N^2$
  non-negative swap-regret dual multipliers $(\alpha, \beta)$ and optional
  utilitarian welfare term $-w_{\text{obj}}(A + B)$. Primal updates project onto
  $\Delta_{M \times N}$ via exact 12-iteration safeguarded Newton root-finding on
  $\sum_{k} \max(v_k - \tau, 0) = 1$, with periodic 32-iteration ergodic restarts
  and unified ergodic tail averaging when `n_iters` is not a multiple of 32.
- **`BM_GAME_CE_CCE_PDHG`:** Coarse Correlated Equilibrium PDHG with $M + N$
  external-regret dual multipliers.
- **`BM_GAME_CE_SWAP_RM`:** Smooth Hart-Mas-Colell / Blum-Mansour Swap-Regret
  Matching+ using transition denominator $\sum_{j \ne i} R_{ij}^+ + 2$ and
  stationary distribution solves on $\Delta_M$ and $\Delta_N$.
- **Certificate:** Reports exact unnormalized maximum internal (CE) or external
  (CCE) regret, expected payoffs $(u_1, u_2)$, and utilitarian welfare $u_1 + u_2$.

### 2.5 Evolutionary Replicator-Mutator Dynamics (`replicator`)

Integrates continuous-time replicator-mutator ODEs on $\Delta_M$ (symmetric) or
$\Delta_M \times \Delta_N$ (asymmetric) over `n_steps` steps of size `dt`:

- **Strang splitting:** Wraps a positivity-preserving geometric log-simplex RK4
  replicator step ($\dot{z}_i = (A x)_i$ with $x = \operatorname{softmax}(z)$)
  between two half-step mutation flows: exact analytical exponential relaxation
  $x \leftarrow e^{-\mu \Delta t / 2} x + (1 - e^{-\mu \Delta t / 2}) / M$ for
  uniform mutation `mut_rate`, or truncated Poisson-Taylor matrix exponential
  $e^{(\Delta t / 2)(Q^T - I)} x$ for general row-stochastic mutation matrices
  $(Q_1, Q_2)$.
- **Invariants:** Strictly preserves $x_i(t) > 0$ and $\sum_i x_i(t) = 1$,
  boundary faces when mutation is zero, the Rock-Paper-Scissors Hamiltonian
  $H(x) = x_1 x_2 x_3$ to $< 10^{-5}$, and analytical 2-strategy Hawk-Dove
  interior ESS convergence $x^* = V / C$.

### 2.6 Cooperative Shapley Values and Banzhaf Power Indices (`shapley`)

- **`BM_GAME_SHAPLEY_EXACT` ($n \le 20$):** Precomputes the exact combinatorial
  weights $w_k = k!(n - k - 1)! / n!$ in `double` and evaluates both Shapley
  values $\phi_i(v)$ and Banzhaf indices $\beta_i(v)$ in a single fused sweep
  over the $2^n$ characteristic-function hypercube using compensated TwoSum
  accumulation. On CPU, a 4-bit block sweep processes 16-coalition tiles in NEON
  registers; on GPU, `k_shap_exact` dispatches 32 threads for $n < 5$ and a
  5-bit block sweep (`32`-coalition tiles, 256 threads / 8 simdgroups per
  threadgroup) for $5 \le n \le 20$ to coalesce global reads and accumulate
  per-player sums in threadgroup registers. Satisfies exact efficiency ($\sum_i \phi_i = v(N) - v(\emptyset)$),
  symmetry, null-player, and additivity axioms.
- **`BM_GAME_SHAPLEY_MC_{AIRPORT,VOTING,SYNERGY}` ($n \le 512$):** Uses
  deterministic Philox-4x32-10 keyed by `(seed, game, sample)` to draw
  Fisher-Yates permutations and their exact reverse antithetic twins, evaluating
  marginal contributions with explicit `fmaf` (CPU) and `fma` (GPU) so CPU and
  GPU outputs are bit-identical (`memcmp == 0`).

## 3. Architecture and Whole-Machine Execution

### CPU (`src/cpu_game.c`)

- Compiled with pure normal-mode ARM64 NEON (`0` SME/SVE instructions, verified
  by `sme_streaming_only`) and `#pragma STDC FP_CONTRACT OFF` for exact cross-tier
  numerical parity.
- Custom branchless NEON `expf` / `logf` helpers preserve IEEE `NaN`, `±Inf`,
  zero, and overflow semantics via pre-clamp `vceqq_f32` finiteness masks and
  `vbslq_f32` selection (avoiding silent `NaN` absorption by `vminq_f32` /
  `vmaxq_f32`).
- Independent games partition dynamically across up to 10 performance cores via
  a lock-free work pool with SoA 4-game NEON vectorization in CFR+ and 4-bit
  hypercube blocking in exact Shapley.

### GPU (`src/gpu_game.m`)

Twenty runtime-compiled Metal compute pipelines (`MTLMathModeSafe`), organized by
problem dimension for Apple G16 occupancy and threadgroup SRAM residency:

| Pillar | Metal Kernels | Dispatch & Residency Strategy |
|---|---|---|
| Zero-Sum | `k_zs_sg16`, `k_zs_sg32`, `k_zs_tg64` | 1 simdgroup (32 threads) per game for $\max(M, N) \le 16$ / $\le 32$; 64 threads for $\le 64$; 100% TG-SRAM resident |
| CFR | `k_cfr_prep_topo`, `k_cfr_solve_128`, `k_cfr_solve_512` | Upfront tree validator & topology builder + 32-thread TG-SRAM solvers for $V \le 128$ and $V \le 512$ |
| QRE | `k_qre_sg16`, `k_qre_sg32`, `k_qre_tg64` | 1-SG 4.3 KiB TG-SRAM solver for $\le 16$; 1-SG solver for $\le 32$; 64-thread Schur-LU solver for $\le 64$ |
| CE / CCE | `k_ce_pdhg_16`, `k_ce_pdhg_24`, `k_ce_gen` | 1-SG 6.25 KiB TG-SRAM solver with register-resident ergodic accumulators & zero-barrier `simd_sum` projection for $\le 16$; 64-thread 13.9 KiB TG-SRAM solver for $\le 24$; device-scratch general solver for $\le 32$ / `CCE` / `SWAP_RM` |
| Replicator | `k_rep_sym_sg16`, `k_rep_sym_sg32`, `k_rep_gen` | 2-games/SG (16-thread) & 1-SG (32-thread) symmetric TG-SRAM solvers for $M \le 16$ / $\le 32$; 64-thread asymmetric/mutation solver for $\le 64$ |
| Shapley | `k_shap_exact`, `k_shap_mc` | Single-simdgroup ($n < 5$) & 256-thread 5-bit 32-coalition tiled coalesced exact kernel ($5 \le n \le 20$); Philox-4x32-10 antithetic MC kernel ($n \le 512$) |
| Reduction | `k_zero_u32`, `k_reduce_batch_met`, `k_write_summary` | Atomic stats zeroing, fused per-game metric reduction, and 48-byte `_encode` summary writer |

All multi-simdgroup reductions (`tg64_sum`, `tg64_max`, `tg64_min`, `tg64_any`,
`tg64_simplex_proj_*`, `tg64_lu_solve_dev`) include post-read threadgroup
barriers to prevent write-after-read hazards on shared 2-element scratch slots,
and cross-simdgroup device-memory accesses synchronize with
`threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)`.

### Whole-Machine `BM_GAME_HETERO`

- **128B cache-line-disjoint splits:** Interior GPU/CPU game partitions are
  aligned so every writable output slice begins on a 128-byte cache-line boundary
  (and require `((buf.off & 127u) == 0u)` for all active writable outputs,
  falling back cleanly to GPU-only when an output buffer offset is unaligned such
  as `off = 4u`).
- **DVFS-ramp-aware shape-keyed calibration:** Tracks `(op, key0, key1, key2)`
  entries under `ctx->cal_lock`. Call 0 warms both engines at `0.75` GPU share;
  call 1 keeps `>= 0.65` GPU share to ramp G16 clocks past cold idle while
  measuring warm CPU throughput; call 2 probes warm GPU-alone; call 3 executes
  the calibrated split; call 4 probes CPU-alone only when
  `cpu_rate >= 3.0 * gpu_rate && gpu_frac <= 0.25`. Upward DVFS snaps (`> 1.25x`)
  bypass hysteresis, GPU-only lock is gated at `gpu_frac >= 0.85`, CPU-only lock
  at `gpu_frac <= 0.25` (preserving 64-call periodic recalibration), and
  `bm_gpu_game_set_split(ctx, gpu_frac)` reads and writes strictly under
  `ctx->cal_lock`.

## 4. Safety and Hardening Contract

- **Status priority (`ARG -> NONFINITE -> RANGE`):** Structural, NULL, alignment,
  device-ownership (`buf.device == ctx->dev`, `cb.device == ctx->dev`), 32-bit
  byte-offset wraparound, pairwise buffer overlap (`M x M` and `M x N`), and
  enum/flag checks return `BM_ERR_ARG` before opening any compute encoder or
  dispatching CPU fallback. Non-finite inputs return `BM_ERR_NONFINITE` strictly
  ahead of `BM_ERR_RANGE` across CPU, GPU, HETERO, and `_encode` paths.
- **Cross-hardware numerical parity:** Positive parameter and derived-product
  thresholds enforce `v >= FLT_MIN` (`1.17549435e-38f`) identically on CPU and
  GPU to eliminate G16 FP32 subnormal flush-to-zero divergence. Divisions execute
  directly (`/ x`), never via reciprocal multiplication.
- **Zero-overrun bounds:** Every `_encode` call validates all buffer bounds and
  pre-allocates scratch (`UINT32_MAX` per buffer, `4 GiB` aggregate cap) before
  encoding; `off = 4u` tests with `0xA5` guard bytes verify zero out-of-bounds
  writes across all six solvers composed in a single command buffer.

## 5. Verification Summary

- **Test suite (`test_game` / `game_hw`):** 184 CPU checks and 1,445 Metal GPU +
  HETERO checks (`0` failures), verified across Release, Debug, ASan+UBSan, and
  TSan (`0` warnings under `-Wall -Wextra -Werror`, `0` sanitizer errors, `0`
  data races).
- **Analytical proofs verified:** Von Neumann minimax duality gap $< 10^{-4}$,
  exact Matching Pennies / RPS / asymmetric $2 \times 2$ equilibria, dominated
  strategy elimination, affine payoff equivariance; Kuhn Poker exact value
  $-1/18$ and exploitability $< 10^{-3}$; logit QRE fixed-point residual
  $< 10^{-5}$, Prisoner's Dilemma, Battle-of-the-Sexes, Stag-Hunt; Chicken /
  Hawk-Dove utilitarian CE, Nash-product embedding, zero-sum CE minimax value;
  RPS Hamiltonian $x_1 x_2 x_3$ conservation $< 10^{-5}$ and Hawk-Dove ESS
  $x^* = V/C$; Shapley efficiency, symmetry, null-player, additivity, exact
  airport and weighted-voting Banzhaf closed forms, and bit-identical
  (`memcmp == 0`) CPU == GPU Philox-4x32-10 MC parity.
- **Apple-compute-free & streaming checks:** `otool -L` and `nm -u` confirm
  zero Apple compute symbols in `libbaremetal.dylib`; `sme_streaming_only`
  confirms `0` SVE instructions outside streaming mode.
- **Benchmark verification integrity:** `12/12` `bm vs --corrupt ours|base`
  probes exit `1` across all six cases.

## 6. M4 Pro Benchmarks

### 6.1 Head-to-Head `bm vs --cold --reps 3` (Default Shapes)

Every case pits `BM_GAME_HETERO` (`ours`) against the fastest passing Apple
baseline on identical inputs (`MPSGraph` `exL1`/`exL0`/`L1`/`L0` with
`MTLSharedEvent` spin waits where applicable, Accelerate `vForce` / `vDSP` /
`$NEWLAPACK sgesv_` + 10-core GCD, and zero-malloc 10-core GCD). Ratios above
`1.00x` indicate `ours` is faster. All 48 default rows (24 hot + 24 cold) pass
verification and outperform the fastest Apple baseline (`1.24x - 11.94x` hot,
`1.25x - 5.67x` cold).

| Case | Size | Fastest Base (Hot) | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Cold Ratio | Ours Error |
|---|---|---|---:|---:|---:|---:|---|
| `game.hetero.zerosum.f32` | `1024x16x128` | `vforce.10c` | 2.325 | 0.562 | **4.14x** | **1.61x** | `max_abs=1.79e-7` |
| `game.hetero.zerosum.f32` | `2048x16x128` | `vforce.10c` | 4.546 | 1.027 | **4.43x** | **3.58x** | `max_abs=1.79e-7` |
| `game.hetero.zerosum.f32` | `1024x32x128` | `vforce.10c` | 4.545 | 1.685 | **2.70x** | **3.74x** | `max_abs=1.04e-7` |
| `game.hetero.zerosum.f32` | `2048x32x128` | `vforce.10c` | 14.859 | 3.174 | **4.68x** | **2.34x** | `max_abs=1.19e-7` |
| `game.hetero.cfr.f32` | `1024x64x128` | `vforce.10c` | 6.883 | 1.639 | **4.20x** | **4.19x** | `rel_l2=0.00e+0` |
| `game.hetero.cfr.f32` | `2048x64x128` | `gcd.10c` | 14.342 | 3.989 | **3.60x** | **5.67x** | `rel_l2=0.00e+0` |
| `game.hetero.cfr.f32` | `2048x128x128` | `gcd.10c` | 18.205 | 3.303 | **5.51x** | **4.33x** | `rel_l2=0.00e+0` |
| `game.hetero.cfr.f32` | `4096x128x128` | `vforce.10c` | 37.966 | 7.147 | **5.31x** | **5.44x** | `rel_l2=0.00e+0` |
| `game.hetero.qre.f32` | `1024x16x32` | `gcd.10c` | 18.192 | 4.820 | **3.77x** | **2.95x** | `max_abs=3.28e-7` |
| `game.hetero.qre.f32` | `2048x16x32` | `gcd.10c` | 35.841 | 10.860 | **3.30x** | **3.68x** | `max_abs=3.96e-5` |
| `game.hetero.qre.f32` | `1024x32x32` | `gcd.10c` | 96.842 | 46.884 | **2.07x** | **2.05x** | `max_abs=5.22e-8` |
| `game.hetero.qre.f32` | `2048x32x32` | `gcd.10c` | 200.564 | 86.413 | **2.32x** | **2.29x** | `max_abs=7.45e-8` |
| `game.hetero.ce.f32` | `1024x16x128` | `mpsg.exl1` | 46.014 | 19.715 | **2.33x** | **2.36x** | `max_abs=5.59e-8` |
| `game.hetero.ce.f32` | `2048x16x128` | `mpsg.l1.ev` | 86.319 | 33.414 | **2.58x** | **2.61x** | `max_abs=6.52e-8` |
| `game.hetero.ce.f32` | `1024x24x128` | `mpsg.l0.ev` | 71.607 | 54.802 | **1.31x** | **1.32x** | `max_abs=3.12e-8` |
| `game.hetero.ce.f32` | `2048x24x128` | `mpsg.l1.ev` | 134.145 | 108.381 | **1.24x** | **1.25x** | `max_abs=3.26e-8` |
| `game.hetero.replicator.f32` | `2048x16x128` | `vforce.10c` | 8.427 | 1.642 | **5.13x** | **2.02x** | `max_abs=2.98e-6` |
| `game.hetero.replicator.f32` | `4096x16x128` | `vforce.10c` | 16.829 | 2.607 | **6.45x** | **4.92x** | `max_abs=3.28e-6` |
| `game.hetero.replicator.f32` | `2048x32x128` | `vforce.10c` | 13.808 | 5.160 | **2.68x** | **2.68x** | `max_abs=1.86e-6` |
| `game.hetero.replicator.f32` | `4096x32x128` | `vforce.10c` | 28.192 | 9.689 | **2.91x** | **2.84x** | `max_abs=1.91e-6` |
| `game.hetero.shapley.f32` | `64x14` | `vdsp.10c` | 1.167 | 0.287 | **4.07x** | **4.53x** | `rel_l2=7.27e-8` |
| `game.hetero.shapley.f32` | `128x14` | `vdsp.10c` | 2.157 | 0.441 | **4.89x** | **5.09x** | `rel_l2=7.50e-8` |
| `game.hetero.shapley.f32` | `64x16` | `vdsp.10c` | 4.943 | 0.588 | **8.41x** | **5.09x** | `rel_l2=6.40e-8` |
| `game.hetero.shapley.f32` | `128x16` | `vdsp.10c` | 9.117 | 0.764 | **11.94x** | **5.40x** | `rel_l2=6.92e-8` |

### 6.2 20-Shape Non-Default Prime / Odd / Boundary Survey

Twenty non-default prime, odd, and kernel-tier boundary shapes (`--reps 1`) across
all six cases passed verification (`20/20`) and outperformed Apple (`1.51x - 10.28x`):

| Case | Shape | Base | Base (ms) | Ours (ms) | Ratio | Ours Error |
|---|---|---|---:|---:|---:|---|
| `game.hetero.zerosum.f32` | `777x13x97` | `gcd.10c` | 2.066 | 1.274 | **1.62x** | `max_abs=1.79e-7` |
| `game.hetero.zerosum.f32` | `1511x23x113` | `vforce.10c` | 7.428 | 1.758 | **4.22x** | `max_abs=1.19e-7` |
| `game.hetero.zerosum.f32` | `509x37x89` | `vforce.10c` | 9.604 | 5.954 | **1.61x** | `max_abs=8.94e-8` |
| `game.hetero.zerosum.f32` | `331x53x67` | `vforce.10c` | 3.885 | 2.168 | **1.79x** | `max_abs=5.22e-8` |
| `game.hetero.cfr.f32` | `769x37x97` | `gcd.10c` | 3.541 | 0.990 | **3.58x** | `rel_l2=0.00e+0` |
| `game.hetero.cfr.f32` | `1237x97x113` | `vforce.10c` | 19.503 | 3.814 | **5.11x** | `rel_l2=0.00e+0` |
| `game.hetero.cfr.f32` | `641x163x83` | `vforce.10c` | 19.145 | 2.327 | **8.23x** | `rel_l2=0.00e+0` |
| `game.hetero.cfr.f32` | `389x257x71` | `gcd.10c` | 6.438 | 1.545 | **4.17x** | `rel_l2=0.00e+0` |
| `game.hetero.qre.f32` | `751x11x29` | `gcd.10c` | 7.699 | 2.461 | **3.13x** | `max_abs=2.38e-7` |
| `game.hetero.qre.f32` | `1103x19x23` | `gcd.10c` | 43.215 | 14.362 | **3.01x** | `max_abs=2.09e-7` |
| `game.hetero.qre.f32` | `257x37x19` | `gcd.10c` | 32.903 | 9.385 | **3.51x** | `max_abs=3.73e-8` |
| `game.hetero.ce.f32` | `733x13x97` | `vdsp.10c` | 35.765 | 11.836 | **3.02x** | `max_abs=5.59e-8` |
| `game.hetero.ce.f32` | `521x19x101` | `mpsg.exl0` | 27.011 | 17.833 | **1.51x** | `max_abs=3.07e-8` |
| `game.hetero.ce.f32` | `257x27x83` | `mpsg.exl0` | 26.140 | 13.094 | **2.00x** | `max_abs=1.49e-8` |
| `game.hetero.replicator.f32` | `1777x13x97` | `gcd.10c` | 17.410 | 1.693 | **10.28x** | `max_abs=2.09e-6` |
| `game.hetero.replicator.f32` | `2503x23x101` | `vforce.10c` | 22.856 | 4.333 | **5.27x** | `max_abs=1.77e-6` |
| `game.hetero.replicator.f32` | `1009x41x89` | `vforce.10c` | 14.567 | 5.144 | **2.83x** | `max_abs=5.22e-7` |
| `game.hetero.shapley.f32` | `47x11` | `gcd.10c` | 0.482 | 0.268 | **1.80x** | `rel_l2=8.20e-8` |
| `game.hetero.shapley.f32` | `83x13` | `vdsp.10c` | 1.432 | 0.343 | **4.17x** | `rel_l2=8.59e-8` |
| `game.hetero.shapley.f32` | `53x15` | `vdsp.10c` | 3.424 | 0.542 | **6.32x** | `rel_l2=6.76e-8` |

### 6.3 Sustained Thermal Stability Holds (`6 x 30s`, `BM_GAME_HETERO`, `info == NULL`)

Continuous 30-second execution at the largest default shape of each solver
completed 64,287 total HETERO dispatches over 180.15 s with zero errors and zero
non-finite outputs:

| Workload | Wall (s) | Dispatches | Early 0–5s Median (ms) | Late 25–30s Median (ms) | All Median (ms) | Late/Early Retention | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zerosum 2048x32x128` | 30.00 | 9,100 | 3.272 | 2.707 | 3.247 | 120.9% | 0 |
| `cfr 4096x128x128` | 30.01 | 2,674 | 13.407 | 9.208 | 9.512 | 145.6% | 0 |
| `qre 2048x32x32` | 30.01 | 248 | 102.249 | 117.706 | 117.821 | 86.9% | 0 |
| `ce 2048x24x128` | 30.11 | 221 | 137.356 | 120.812 | 123.893 | 113.7% | 0 |
| `replicator 4096x32x128` | 30.01 | 2,623 | 11.424 | 10.835 | 11.054 | 105.4% | 0 |
| `shapley 128x16` | 30.00 | 49,421 | 0.604 | 0.603 | 0.603 | 100.2% | 0 |
