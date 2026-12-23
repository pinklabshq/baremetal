# Computational Macroeconomics, Dynamic Programming & Heterogeneous-Agent Engine (`econ`)

`baremetal` provides a self-contained computational macroeconomics, stochastic dynamic programming, endogenous grid Euler, heterogeneous-agent Aiyagari/HANK general equilibrium, rational-expectations DSGE Klein generalized Schur (`QZ`), continuous-time Achdou-Moll Mean-Field Game (`HJB` + adjoint `KFE`), and Arrow-Debreu Walrasian general-equilibrium engine in `include/baremetal/econ.h`, `src/cpu_econ.c`, and `src/gpu_econ.m`.

All CPU kernels execute in pure normal-mode ARM64 NEON across the performance-core pool; all GPU kernels compile at runtime to Metal compute shaders under `MTLMathModeSafe` with a per-slot `MTLSharedEvent` scratch pool and zero completion handlers. `libbaremetal.dylib` has zero Apple compute framework dependencies (no `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`).

## Execution Modes and Unified-Memory `BM_ECON_HETERO`

A Metal context (`bm_gpu_econ_create`) runs in one of four modes:

- `BM_ECON_GPU`: executes on the 20-core Metal GPU and accepts both `MTLStorageModeShared` and `MTLStorageModePrivate` buffers.
- `BM_ECON_CPU`: executes directly on the multi-threaded ARM64 NEON CPU engine on shared buffers (strictly rejecting `MTLStorageModePrivate` on every active buffer slot with `BM_ERR_ARG`).
- `BM_ECON_HETERO`: partitions independent economy and parameter-sweep batches concurrently across the 20-core Metal GPU and 10-core NEON CPU on strict 128-byte cache-line-disjoint output boundaries (`lcm` of per-output alignment steps), falling back cleanly when no aligned interior cut exists.
- `BM_ECON_AUTO`: routes private buffers directly to the GPU and selects `BM_ECON_CPU`, `BM_ECON_GPU`, or `BM_ECON_HETERO` on shared buffers from problem geometry.

`BM_ECON_HETERO` maintains a shape-keyed warm-clock EMA calibration table guarded by a per-context mutex (`cal_lock`, also protecting `split_override` reads). Warm-up probes measure interior split throughput, trigger a GPU-alone probe on call 3 whenever `frac >= 0.50` to capture coarse 128B-aligned batches, rate-gate solo CPU probes (`cpu_rate >= 0.35 * gpu_rate` and `gpu_frac < 0.70`), and run periodic recalibration every 64 calls (including when `frac <= 0.0` routes to the CPU). `bm_gpu_econ_set_split` lets callers pin an explicit GPU share in `(0.0f, 1.0f)` or restore adaptive calibration with `0.0f`.

All six pillars also expose composable `bm_gpu_econ_*_f32_encode` entry points that pre-validate all descriptors, Metal device matches, full buffer bounds, overlaps, and exact PSO threadgroup/simdgroup limits, pre-allocate all pooled scratch before opening any compute encoder on the caller's `MTLCommandBuffer`, and accept arbitrary 4-byte-aligned buffer offsets (`off = 4` supported on every slot) plus an optional 8-word (`32`-byte) device summary buffer.

## Error Priority and Safety Contract

Every CPU, synchronous GPU, and `_encode` entry point enforces one deterministic status hierarchy:

1. `BM_ERR_ARG`: null required pointers, out-of-bounds dimensions/enums/flags, non-4-byte buffer offsets, Metal device mismatches (`buf.device != ctx->dev`, `cb.device != ctx->dev`), 32-bit offset wraparound or buffer range overruns (validated on required and active optional buffers before any CPU dispatch), input/output overlap, and private buffers under `BM_ECON_CPU` or `BM_ECON_HETERO`.
2. `BM_ERR_NONFINITE`: any NaN or Inf in parameters or input arrays, strictly taking precedence over range errors across CPU, shared GPU, and `MTLStorageModePrivate` buffers even when `info == NULL`.
3. `BM_ERR_RANGE`: out-of-domain finite values (non-monotone asset/capital grids, non-stochastic transition matrices, invalid CTMC generators, out-of-domain preferences or technology parameters, zero endowments, or derived overflow/underflow). Downstream GPU compute kernels read the shared status word uniformly into threadgroup memory before any barrier and exit immediately whenever validation flags `ST_NONFINITE | ST_RANGE`.

Numerical kernels guard `!isfinite` explicitly before every Metal `fmax`/`clamp` and ARM64 NEON `vminq`/`vmaxq` (`vceqq_f32` pre-check), divide directly with `/ x` rather than flush-to-zero reciprocal multiplies on G16, align any threadgroup array cast to `float4 *` with `alignas(16)`, and gate any `device float4 *` vector load/store on `((buf_off & 15u) == 0u)`.

## The Six Macroeconomics Pillars

### 1. Batched Stochastic Dynamic Programming `VFI` + Howard Policy Iteration (`bm_{cpu,gpu}_econ_vfi_f32`)

Solves $B$ batched infinite-horizon stochastic neoclassical growth Bellman equations over capital grid $k \in \mathbb{R}_+^{N_k}$ and Markov productivity states $z \in \mathbb{R}_+^{N_z}$ with transition matrix $\Pi$:

$$V(k, z) = \max_{k' \in \Gamma(k, z)} \left\{ u\bigl(z k^\alpha + (1 - \delta)k - k'\bigr) + \beta \sum_{z'=1}^{N_z} \Pi(z, z') V(k', z') \right\}$$

with CRRA utility $u(c) = \frac{c^{1-\gamma} - 1}{1-\gamma}$ (and $\ln c$ as $\gamma \to 1$, using a smooth Taylor expansion near $|\gamma - 1| < 10^{-3}$). Both CPU and GPU accelerate the inner maximization via Topkis concavity-monotone policy search (narrowing candidate capital indices across monotone $k$) coupled with $H$ Howard policy-evaluation sweeps per Bellman improvement step. On Metal GPU, persistent threadgroup SRAM (`k_vfi_sram`) holds the capital grid, transition matrix, and value table for $N_k \le 512, N_z \le 8$, dispatching one threadgroup per economy.

**Verified proofs:**
- Analytical Brock-Mirman log-utility full-depreciation closed form ($\gamma = 1, \delta = 1 \implies k' = \alpha\beta z k^\alpha$ and closed-form $V^*(k, z)$) matches to $< 10^{-3}$ on fine grids.
- Contraction-mapping monotonicity $\|TV_{t+1} - TV_t\|_\infty \le \beta \|V_{t+1} - V_t\|_\infty$ holds on every Bellman update.
- Converged Bellman residual $\|TV - V\|_\infty < 10^{-5}$ and $< 10^{-5}$ parity across pure-`double`, 1T, 10T, GPU, HETERO, and AUTO.

### 2. Batched Carroll Endogenous Grid Method (`EGM`) Euler Solver (`bm_{cpu,gpu}_econ_egm_f32`)

Solves $B$ batched incomplete-markets Bewley-Huggett-Aiyagari household consumption-savings problems with borrowing constraint $a' \ge \underline{a}$:

$$c(a, z)^{-\gamma} = \beta(1 + r)\sum_{z'=1}^{N_z} \Pi(z, z')\,c\bigl(a'(a, z), z'\bigr)^{-\gamma}, \qquad a' = (1 + r)a + w z - c(a, z) \ge \underline{a}$$

Each iteration evaluates expected next-period marginal utility directly on the exogenous post-decision grid $a'$, inverts $u'$ analytically to obtain endogenous consumption $c_{\mathrm{end}}(a', z)$ and endogenous current assets $a_{\mathrm{end}}(a', z) = (c_{\mathrm{end}} + a' - w z) / (1 + r)$, applies the exact corner policy $c(a, z) = (1 + r)a + w z - \underline{a}$ wherever $a \le a_{\mathrm{end}}(\underline{a}, z)$, and linearly interpolates back onto the exogenous grid. On Metal GPU, `k_egm_sram` keeps grids, transition probabilities, and endogenous curves in threadgroup SRAM with zero DRAM spills across all iterations.

**Verified proofs:**
- Unconstrained interior Euler residual $|1 - [\beta(1+r)\mathbb{E}[c(a', z')^{-\gamma}]]^{-1/\gamma} / c(a, z)| < 10^{-5}$.
- Exact permanent-income certainty limit ($\beta(1 + r) = 1$, degenerate income) recovers flat consumption $c(a, z) = r a + w z$ to $< 10^{-5}$.
- Strict borrowing-constraint satisfaction ($a' \ge \underline{a}$, $c > 0$) and $< 10^{-5}$ parity across pure-`double`, 1T, 10T, GPU, HETERO, and AUTO.

### 3. Young Lottery Histogram Stationary Distribution & Aiyagari General Equilibrium (`bm_{cpu,gpu}_econ_aiyagari_f32`)

Supports two modes:
- **Stationary distribution mode (`ap_in != NULL`)**: computes the invariant wealth-income histogram $g(a, z) = T^* g(a, z)$ induced by policy $a'(a, z)$ and Markov matrix $\Pi$ using Young's non-stochastic 2-point linear lottery operator, preserving exact probability mass and positivity.
- **General-equilibrium mode (`ap_in == NULL`)**: solves aggregate capital market clearing $K^s(r^*) = K^d(r^*)$ across $B$ heterogeneous economies via safeguarded bracketed Brent/secant root-finding coupled with inner EGM and Young distribution iteration, returning stationary distributions, equilibrium $(r^*, w^*, K^*, \text{Gini})$, and optional policies/residuals.

On Metal GPU, `k_aiy_sram` packs each state's lottery bracket index and 23-bit fixed-point weight `(jlo << 23) | whi_23` directly into dynamic threadgroup SRAM so all 600 Young forward iterations execute with zero DRAM reads.

**Verified proofs:**
- Exact probability conservation $\sum_{a,z} g(a, z) = 1$ and $g \ge 0$ to $< 10^{-6}$, with stationary residual $\|T^* g - g\|_1 < 10^{-5}$.
- Complete-markets limit ($r^* \to 1/\beta - 1$ as income variance $\to 0$) and Aiyagari's Precautionary Savings Theorem ($r^* < 1/\beta - 1$ under uninsurable idiosyncratic risk).
- Exact Gini bounds $0 \le \text{Gini} \le 1$ and $< 10^{-5}$ parity across pure-`double`, 1T, 10T, GPU, HETERO, and AUTO.

### 4. Linear Rational-Expectations `DSGE` Klein Generalized Schur (`QZ`) Solver (`bm_{cpu,gpu}_econ_dsge_qz_f32`)

Solves $B$ batched linear rational-expectations macroeconomic pencils $A \mathbb{E}_t[x_{t+1}] = B x_t + C \varepsilon_t$ for $N \le 32$ variables ($n_1$ predetermined) and $n_s$ shocks:

1. Reduces $(A, B)$ to upper Hessenberg-triangular form $(H, T)$ via orthogonal Givens/Householder sweeps.
2. Applies Francis implicit single- and double-shift `QZ` iterations to reach real generalized Schur form $(S, T) = Q^H (A, B) Z$ with $1 \times 1$ real and $2 \times 2$ complex-conjugate diagonal blocks.
3. Reorders stable generalized eigenvalues ($|\lambda_i| < \text{cutoff}$) to the top-left $n_1 \times n_1$ block using exact $1 \times 1$, $1 \times 2$, $2 \times 1$, and $2 \times 2$ Kagstrom-Poromaa Sylvester swaps.
4. Classifies Blanchard-Kahn determinacy (`DETERMINATE`, `INDETERMINATE`, `EXPLOSIVE`), extracts Klein policy matrices $(P, Q)$ satisfying $x_{t+1} = P x_t + Q \varepsilon_{t+1}$, computes $H$-period impulse responses (`IRF`), and solves the discrete Lyapunov equation $\Sigma = P \Sigma P^T + Q Q^T$ via Smith doubling.

On Metal GPU, `k_dsge_qz_sg20` runs 4 economies per 128-thread threadgroup (1 simdgroup per economy) completely inside dynamic threadgroup SRAM in compensated double-float (`df2`) precision with zero device scratch; `k_dsge_qz_sg32` extends cleanly to $21 \le N \le 32$.

**Verified proofs:**
- Analytical 3-equation New Keynesian Taylor-principle determinacy boundary ($\phi_\pi + \frac{1-\beta}{\kappa}\phi_y > 1$) classifies determinate vs indeterminate parameterizations exactly.
- Rational-expectations policy residual $\|A P^2 - B P\|_\infty$ and discrete Lyapunov residual $\|\Sigma - P\Sigma P^T - Q Q^T\|_\infty$ hold to $< 10^{-5}$.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to $< 10^{-5}$ across all outputs.

### 5. Single-Command-Buffer Achdou-Moll Mean-Field Game (`HJB` + Adjoint `KFE`, `bm_{cpu,gpu}_econ_mfg_hjb_f32`)

Solves $B$ coupled continuous-time heterogeneous-agent Mean-Field Games on asset-productivity grids $(a_i, z_j)$ with CTMC generator $\mathcal{L}_z$:

$$\rho v(a, z) = \max_{c > 0} \bigl\{ u(c) + (r a + w z - c)\partial_a v(a, z) \bigr\} + \mathcal{L}_z v(a, z), \qquad \mathcal{A}^T g = 0, \quad \sum_{i,j} g_{ij} = 1$$

The HJB equation uses implicit upwind finite-difference time steps $(\rho + \Delta t_{\mathrm{HJB}}^{-1} - \mathcal{A}) v^{n+1} = u(c^n) + \Delta t_{\mathrm{HJB}}^{-1} v^n$ preserving the M-matrix monotonicity property, paired with the exact discrete adjoint Kolmogorov Forward Equation $(I - \Delta t_{\mathrm{KFE}} \mathcal{A}^T) g^{k+1} = g^k$ whose column sums vanish identically ($\mathbf{1}^T \mathcal{A}^T = \mathbf{0}^T$).

On Metal GPU (`na <= 512, nz <= 4`), a two-kernel single-command-buffer 8-subdomain Block-SPIKE solver (`k_mfg_hjb_sram` + `k_mfg_kfe_sram`) maps one 32-thread simdgroup per economy (`8` subdomains $\times$ `4` shocks), cutting the serial grid dependency chain by $8\times$, communicating across all 8 subdomain interfaces via pure register `simd_shuffle` with zero barriers, maintaining full `df2` precision through HJB and KFE pre-factorization, and executing all KFE sweeps in non-negative division-free `float32` FMA over 128-byte coalesced scratch.

**Verified proofs:**
- Exact discrete adjoint probability conservation $\sum g = 1$, $g \ge 0$, and KFE residual $\|\mathcal{A}^T g\|_1 < 10^{-5}$.
- Upwind M-matrix monotonicity preserving concavity and monotonicity of $v(a, z)$.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to $< 10^{-5}$ (`V rel_l2 ~= 2e-8`, `g rel_l2 ~= 6e-6..1.8e-5` on `512`-point curved asset grids).

### 6. Arrow-Debreu Walrasian Pure-Exchange General Equilibrium (`bm_{cpu,gpu}_econ_walras_f32`)

Solves $B$ batched $N$-good, $H$-household CES/Cobb-Douglas pure-exchange economies for simplex equilibrium prices $\mathbf{p}^* \in \Delta^{N-1}$ satisfying zero excess demand $\mathbf{Z}(\mathbf{p}^*) = \mathbf{0}$:

$$Z_j(\mathbf{p}) = \sum_{h=1}^{H} \frac{\alpha_{hj} p_j^{-\sigma_h}}{\sum_{k=1}^{N} \alpha_{hk} p_k^{1-\sigma_h}} (\mathbf{p} \cdot \mathbf{e}_h) - \sum_{h=1}^{H} e_{hj}$$

Formulated in log-prices $q_j = \ln(p_j / p_N)$ ($q_N \equiv 0$) with value excess demand $G_j(\mathbf{q}) = p_j Z_j(\mathbf{p})$ (accumulated in `df2` on GPU and `double` on CPU), each Newton step assembles the exact analytical $(N-1) \times (N-1)$ Jacobian $J_{jk} = \partial G_j / \partial q_k$, solves $J \Delta \mathbf{q} = -\mathbf{G}$ with partial pivoting, and applies Armijo backtracking line search with safeguarded tatonnement fallback. On Metal GPU, `k_wal_sg32` keeps the entire Jacobian row and partial-pivoting LU solve in per-thread registers across 1 simdgroup per economy (`4` economies per 128-thread threadgroup, zero threadgroup spill for $N \le 32$).

**Verified proofs:**
- Exact Walras's Law $|\mathbf{p} \cdot \mathbf{Z}(\mathbf{p})| < 10^{-6}$ at every price vector.
- Exact homogeneity of degree zero $\mathbf{Z}(\lambda \mathbf{p}) = \mathbf{Z}(\mathbf{p})$ for arbitrary $\lambda > 0$.
- Analytical Cobb-Douglas Perron-Frobenius closed-form price eigenvector matches to $< 10^{-5}$, and market-clearing residual $\|\mathbf{Z}(\mathbf{p}^*)\|_\infty < 10^{-5}$ across all execution modes.

## Apple M4 Pro Benchmark Results (`bm vs --cold --reps 3`)

Measured on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`) against the fastest verified Apple baseline (`MPSGraph` `ex1/ex0/l1/l0 + .ev`, Accelerate `vForce` / `vDSP` / `$NEWLAPACK sgges_` / `sgesv_` + 10-core GCD, and zero-malloc 10-core GCD). Every row verified `check=pass`.

| Case | Size | Fastest Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Accuracy (`ours`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `econ.hetero.vfi.f32` | `64x256x7` | `gcd10` | 5.681 | 4.138 | **1.37x** | **1.36x** | `V rel_l2=1.60e-7` |
| `econ.hetero.vfi.f32` | `128x256x7` | `gcd10` | 10.589 | 7.517 | **1.41x** | **1.42x** | `V rel_l2=1.61e-7` |
| `econ.hetero.vfi.f32` | `128x512x7` | `gcd10` | 24.762 | 17.653 | **1.40x** | **1.46x** | `V rel_l2=1.54e-7` |
| `econ.hetero.vfi.f32` | `256x512x7` | `gcd10` | 51.760 | 29.545 | **1.75x** | **1.76x** | `V rel_l2=1.55e-7` |
| `econ.hetero.egm.f32` | `512x256x7` | `gcd10` | 21.007 | 7.614 | **2.76x** | **2.71x** | `C rel_l2=1.05e-7` |
| `econ.hetero.egm.f32` | `1024x256x7` | `gcd10` | 41.355 | 14.827 | **2.79x** | **2.75x** | `C rel_l2=1.05e-7` |
| `econ.hetero.egm.f32` | `1024x512x7` | `gcd10` | 82.141 | 30.158 | **2.72x** | **2.72x** | `C rel_l2=1.03e-7` |
| `econ.hetero.egm.f32` | `2048x512x7` | `gcd10` | 161.105 | 59.172 | **2.72x** | **4.18x** | `C rel_l2=1.03e-7` |
| `econ.hetero.aiyagari.f32` | `128x256x7` | `vforce` | 618.664 | 140.664 | **4.40x** | **4.10x** | `g=5.56e-5 eq=5.69e-5` |
| `econ.hetero.aiyagari.f32` | `256x256x7` | `vforce` | 1295.330 | 316.540 | **4.09x** | **3.43x** | `g=5.39e-5 eq=5.51e-5` |
| `econ.hetero.aiyagari.f32` | `256x512x7` | `vforce` | 2533.735 | 679.146 | **3.73x** | **3.50x** | `g=5.27e-5 eq=5.23e-5` |
| `econ.hetero.aiyagari.f32` | `512x512x7` | `vforce` | 4624.324 | 1274.054 | **3.63x** | **3.61x** | `g=5.34e-5 eq=5.30e-5` |
| `econ.hetero.dsge_qz.f32` | `1024x12` | `gcd10` | 2.388 | 1.797 | **1.33x** | **1.27x** | `P=3.29e-7 Q=7.05e-7` |
| `econ.hetero.dsge_qz.f32` | `2048x12` | `gcd10` | 4.694 | 3.675 | **1.28x** | **1.11x** | `P=3.33e-7 Q=7.06e-7` |
| `econ.hetero.dsge_qz.f32` | `1024x20` | `gcd10` | 8.132 | 7.274 | **1.12x** | **1.16x** | `P=4.46e-7 Q=9.71e-7` |
| `econ.hetero.dsge_qz.f32` | `2048x20` | `gcd10` | 16.079 | 13.860 | **1.16x** | **1.17x** | `P=4.48e-7 Q=9.71e-7` |
| `gpu.econ.mfg_hjb.f32` | `256x256x4` | `vdsp` | 19.419 | 13.848 | **1.40x** | **1.39x** | `V=2.12e-8 g=6.14e-6` |
| `gpu.econ.mfg_hjb.f32` | `512x256x4` | `vdsp` | 38.516 | 27.897 | **1.38x** | **1.42x** | `V=2.12e-8 g=6.14e-6` |
| `gpu.econ.mfg_hjb.f32` | `512x512x4` | `vdsp` | 78.069 | 57.064 | **1.37x** | **1.37x** | `V=2.01e-8 g=1.78e-5` |
| `gpu.econ.mfg_hjb.f32` | `1024x512x4` | `vdsp` | 154.506 | 115.752 | **1.33x** | **1.34x** | `V=2.01e-8 g=1.78e-5` |
| `econ.hetero.walras.f32` | `1024x16x32` | `lapack` | 52.486 | 3.625 | **14.48x** | **15.12x** | `p=5.37e-8 \|Z\|=8.94e-6` |
| `econ.hetero.walras.f32` | `2048x16x32` | `lapack` | 116.114 | 7.689 | **15.10x** | **16.25x** | `p=5.39e-8 \|Z\|=1.02e-5` |
| `econ.hetero.walras.f32` | `1024x32x64` | `lapack` | 236.876 | 15.855 | **14.94x** | **14.70x** | `p=5.33e-8 \|Z\|=2.29e-5` |
| `econ.hetero.walras.f32` | `2048x32x64` | `lapack` | 463.480 | 27.970 | **16.57x** | **16.99x** | `p=5.33e-8 \|Z\|=2.29e-5` |

Direct ratios against Apple `MPSGraph` and Accelerate `$NEWLAPACK` from the same runs: `vfi` **26.5x – 73.0x** vs `MPSGraph`, `egm` **21.5x – 27.5x** vs `MPSGraph`, `dsge_qz` **2.28x – 2.69x** vs `$NEWLAPACK sgges_`, and `mfg_hjb` **19.0x – 20.4x** vs `MPSGraph` (note: float32 `MPSGraph` diverges on the 512-point curved MFG grid where `da_min = 0.0032`, while `k_mfg_hjb_sram` preserves `2.01e-8` `V` accuracy via `df2` Block-SPIKE).

**Non-default shape behavior:** Across a 20-shape prime/odd survey (`47x193x5` up to `1511x29x47`), all 20/20 shapes pass parity (`18/20` wins). Two small non-default regimes favor the CPU baseline: `gpu.econ.mfg_hjb.f32` at `nz = 3` (`193x197x3`, `0.79x` vs `vdsp`) where 1 of 4 SIMD shock slots is masked idle in the 4-wide Block-SPIKE quad, and sub-2ms `dsge_qz` batches (`757x11`, `0.98x` vs 10-core `gcd10`, `2.54x` vs `$NEWLAPACK sgges_`). `BM_ECON_AUTO` routes tiny batches directly to `BM_ECON_CPU`.
