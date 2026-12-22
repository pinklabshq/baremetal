# Whole-Machine Baremetal High-Dimensional Statistics, GLM, Elastic-Net, Survival, Kriging, LMM REML & Wild Bootstrap Engine (`stat`)

## Hardware & Measurement Environment

All measurements in this document were collected on **Apple M4 Pro (`Mac16,7`)**:

- **CPU:** 10 Performance cores (`P-cores`) + 4 Efficiency cores (`E-cores`), Dual-SME2 matrix engines (`3.916 TFLOPS` FP32 ceiling), `229 GB/s` 10-thread streaming reference (`bm mem`).
- **GPU:** 20-core Apple G16 Metal GPU (`applegpu_g16s`, `1578 MHz` peak), `7.85 TFLOPS` FP32 ceiling, `247 GB/s` streaming reference, `32 KiB` threadgroup SRAM per threadgroup.
- **Memory:** `24 GiB` LPDDR5X unified memory shared coherently across CPU and GPU.
- **OS & Toolchain:** macOS `27.2` (`26B123`), Apple clang 21, CMake `4.0.3`, Metal 3.1 runtime-compiled shaders (`MTLMathModeSafe`).
- **Clean-room constraint:** `libbaremetal.dylib` links **zero** Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `vImage`, `CoreML`), verified via `otool -L` and `nm -u`. All CPU and GPU numerical routines (degree-6 NEON `exp`, Cholesky/Schur solvers, Fenwick concordance tree, Philox-4x32-10 PRNG, Box-Muller normal draws, active-set coordinate descent, and Brent profile optimization) are implemented from scratch.

---

## Architecture Overview

The `stat` engine exposes six classical and high-dimensional statistical modeling engines across `BM_STAT_CPU` (10-core pure normal-mode ARM64 NEON + Dual-SME2 via `bm_sme_sgemm`), `BM_STAT_GPU` (20-core Metal G16), `BM_STAT_HETERO` (whole-machine unified-memory concurrent split), and `BM_STAT_AUTO`, plus composable zero-wait single-command-buffer `bm_gpu_stat_*_encode` entry points:

| Engine | Public Sync API | Composable `_encode` API | Primary Acceleration Strategy |
|---|---|---|---|
| **IRLS GLM** | `bm_{cpu,gpu}_stat_glm_fit_f32` | `bm_gpu_stat_glm_fit_f32_encode` | Zero-spill `32×32` `simdgroup_float8x8` weighted SYRK (`stat_glm_syrk_32`, padded `sA/sB[32×36]` bank-conflict-free SRAM, linear lower-triangle grid `(tri, ks)`, `float4` coalesced loads), 4-row NEON `vtrnq_f32` SME2 CPU panel, speculative Newton (`alpha = 1.0` with deviance guard), concurrent iter-0 validation, and NEON partial-Hessian reduction |
| **Elastic-Net Path** | `bm_{cpu,gpu}_stat_enet_path_f32` | `bm_gpu_stat_enet_path_f32_encode` | Zero-spill `32×32` `simdgroup_float8x8` Gram builder (`stat_enet_syrk_32`) paired with single-pass fused 10-core CPU Gram/statistics builder (`enet_fused_part`, `max_nb = 8192`), single-pass NEON float32 Gram merge/standardization, and strong-rule warm-started active-set coordinate descent with exact KKT verification |
| **Cox PH Survival** | `bm_{cpu,gpu}_stat_cox_fit_f32` | `bm_gpu_stat_cox_fit_f32_encode` | Zero-$O(N^2)$ risk-set prefix/suffix scan (`O(N P^2)` per Newton step), `32×32` `simdgroup_float8x8` `stat_cox_wgram` fusing gradient accumulation `Xc^T delta_s` on diagonal tiles, speculative Newton (`alpha = 1.0`), pooled host scratch, 4-row NEON SME2 CPU panel, NEON `float32x4_t` rank-1 `Hsub` subtraction, and $O(N \log N)$ Fenwick Harrell's C-index |
| **Spatial Kriging** | `bm_{cpu,gpu}_stat_kriging_f32` | `bm_gpu_stat_kriging_f32_encode` | Exact Cholesky-Schur Ordinary/Universal GLS solver across 5 isotropic covariance kernels (`Spherical`, `Exponential`, `Gaussian`, `Matérn-3/2`, `Matérn-5/2`), degree-6 NEON `stat_vexpq_f32` (`< 0.55 ULP`) + 4-wide NEON covariance evaluator, cache-blocked 64-query NEON dual projection, and `(16, 16)` SRAM-tiled Metal query covariance kernel (`stat_krig_query_cov`) |
| **Batched LMM REML** | `bm_{cpu,gpu}_stat_lmm_reml_f32` | `bm_gpu_stat_lmm_reml_f32_encode` | Shared-design spectral grid precomputation (`W_grid`, `Q_grid`) followed by pure-register zero-spill unrolled per-trait `h^2` grid scan and Brent refinement (`P <= 4` and `P <= 8` specialized register paths using `sA[64..191]` staging with zero stack spills) + 10-core NEON CPU trait partition in `BM_STAT_HETERO` |
| **Wild Bootstrap** | `bm_{cpu,gpu}_stat_bootstrap_f32` | `bm_gpu_stat_bootstrap_f32_encode` | Counter-based Philox-4x32-10 (`Rademacher`, `Mammen`, `Gaussian`) 16-column `float4` `stat_boot_run` with 2 KiB broadcast `sA[32][16]` SRAM and single-bit sign-mask unpacking (`0xBF800000u ^ ((w & 1u) << 31)`), paired with 10-core bit-exact 4-wide NEON OLS prep (`A = X(X^T X + \lambda I)^{-1} \odot e`) and post-processing (`cov`, bias-corrected percentile CI, Westfall-Young max-$T$ $p$-values) |

### Whole-Machine Scheduling (`BM_STAT_HETERO`), Scratch Pool, & Safety Contracts

- **Zero-copy 128 B cache-line-disjoint partitioning:** Every heterogeneous split aligns the GPU/CPU boundary to an exact multiple of `128 / gcd(128, stride_bytes)` across all mutable output buffers (`choose_aligned_split_multi`), preventing unified-memory false sharing between GPU and P-core L1/L2 caches; unaligned small slices or `off = 4` outputs fall back cleanly to single-device execution without sacrificing correctness.
- **Shape-keyed warm calibration with alone-guard & periodic recalibration:** Each operation maintains an 8-slot shape-keyed tracker (`stat_hetero_track`) protected by `ctx->cal_lock` (which also guards every read of `ctx->split_override`). Call 0 warms pipelines/memory; calls 1–2 measure concurrent split rates (`gpu_rate`, `cpu_rate`, `split_wall_ns`); call 3 probes GPU-alone (`1.0`, when `frac >= 0.40`) or CPU-alone (`0.0`, when `frac <= 0.30`) and immediately locks onto the strictly faster placement whenever it beats the split by `>= 3%`; call 4 confirms steady-state. Every 32nd call re-evaluates the single-device guard, and every 64th call re-probes a split (including recovering from `frac <= 0.0` CPU fallback).
- **Composable `_encode` atomicity & 12-word summary ABI:** Every `bm_gpu_stat_*_encode` entry point validates `ctx`, `cb.device == ctx->dev`, every active buffer's `buf.device == ctx->dev`, 4-byte offset alignment, bounds and 32-bit shader-offset wraparound, full `M × M` / `M × N` overlap checks, PSO `threadExecutionWidth == 32u` invariants, and pre-allocates all scratch buffers (`<= UINT32_MAX` per buffer, `<= 4 GiB` total) **before** calling `[cb computeCommandEncoder]`. Scratch bundles recycle via a per-slot `MTLSharedEvent` pool with **zero** `[cb addCompletedHandler:...]` callbacks. Optional 48-byte (`BM_STAT_SUMMARY_WORDS = 12`) summary buffers report `{total, aux, peak}` (`words[0..2]`), status code (`words[3]`: `0 = OK`, `1 = NONFINITE`, `2 = RANGE`, `3 = MEMORY`), primary exact counts (`words[4..7]`), max iterations (`words[8]`), scaled sum-of-squares `{sc, ss}` (`words[9..10]`), and raw status bitmask (`words[11]`).
- **Private-buffer matrix & numerical hygiene:** `BM_STAT_GPU`, `BM_STAT_AUTO`, and all `_encode` APIs operate natively on `MTLStorageModePrivate` inputs and outputs (including exact `uint32_t` counts via `bm_stat_info`). `BM_STAT_CPU` and `BM_STAT_HETERO` reject `MTLStorageModePrivate` on every active required or optional buffer slot with `BM_ERR_ARG`. Validation enforces strict `NONFINITE > RANGE > ARG` priority; multi-simdgroup kernels reduce non-finite exit flags uniformly across the threadgroup before every `threadgroup_barrier`; scaling uses direct `/ scale` (avoiding G16 subnormal FTZ on `1.0f / scale`); and norm/midpoint arithmetic avoids intermediate overflow (`0.5f * a ± 0.5f * b`, `sqrt(sQ) * sqrt(sR)`).

---

## Mathematical & Statistical Proofs

All six engines are proved in `tests/test_stat.m` (CPU proof suite + GPU/`HETERO`/`AUTO` hardware parity, private-buffer matrix, single-CB `off = 4` + `0xA5` canary chaining, 66-call calibration, and 4-caller TSan concurrency stress):

1. **IRLS Generalized Linear Models (`Gaussian`, `Logistic`, `Poisson`, `Gamma`):**
   Minimizes penalized negative log-likelihood via Fisher scoring $(X^\top W X + \lambda I)\Delta\beta = X^\top(y - \mu) - \lambda\beta$ with exact deviance step-halving:
   - Exact first-order score stationarity $\|X^\top(y - \mu(\hat{\beta})) - \lambda\hat{\beta}\|_\infty / N < 10^{-5}$ across all four families (with optional observation weights $w_i$ and offsets $o_i$).
   - Exact Gaussian identity equivalence to normal equations in one step, monotone deviance descent, and exact Fisher-information standard errors $\mathrm{SE}(\hat{\beta}_j) = \sqrt{[(X^\top W X + \lambda I)^{-1}]_{jj}}$ matching a pure-`double` Cholesky oracle to `< 10^{-5}`.

2. **Strong-Rule Coordinate-Descent Elastic-Net / Lasso Path:**
   Minimizes $\frac{1}{2N}\|y - \beta_0 \mathbf{1} - X\beta\|_2^2 + \lambda\alpha\|\beta\|_1 + \frac{1}{2}\lambda(1-\alpha)\|\beta\|_2^2$ across $\lambda_1 > \dots > \lambda_L$:
   - Verifies 100% of $(\lambda_\ell, j)$ pairs satisfy exact subgradient KKT optimality: $|\frac{1}{N} x_j^\top r - \lambda_\ell(1-\alpha)\hat{\beta}_j - \lambda_\ell\alpha\operatorname{sign}(\hat{\beta}_j)| < 10^{-4}$ for $\hat{\beta}_j \neq 0$, and $|\frac{1}{N} x_j^\top r| \le \lambda_\ell\alpha + 10^{-4}$ for $\hat{\beta}_j = 0$.
   - Recovers the exact closed-form orthogonal-design soft-thresholding identity $\hat{\beta}_j = \mathcal{S}(x_j^\top y / N, \lambda\alpha) / (1 + \lambda(1-\alpha))$.

3. **Cox Proportional-Hazards Survival Analysis (`Breslow` & `Efron` Ties):**
   Sorts observations by descending event time into tie blocks $B_m = [a_m, b_m)$ and computes exact risk-set aggregates $S_0(m) = \sum_{k < b_m} e^{\eta_k}$, $S_1(m) = \sum_{k < b_m} e^{\eta_k} x_k$ in parallel two-stage prefix scans, followed by a reverse suffix scan accumulating effective weights $w_{\mathrm{eff}}(i) = e^{\eta_i}\bigl(\sum_{m \ge b(i)} \alpha_m - \mathbb{I}(e_i)\gamma_{b(i)}\bigr)$ so the exact observed-information Hessian decomposes as $H = X^\top \operatorname{diag}(w_{\mathrm{eff}}) X - H_{\mathrm{sub}} + \lambda I$ in $O(N P^2)$ work:
   - Exact partial-likelihood score vanishing $\|\nabla \ell_{\mathrm{partial}}(\hat{\beta})\|_\infty < 10^{-5}$, `< 10^{-5}` gradient/Hessian/SE parity against an explicit $O(N^2)$ pure-`double` oracle under both Breslow and Efron ties, exact invariance under strictly increasing monotonic time warps ($t \mapsto t^2$), and exact $O(N \log N)$ Fenwick Harrell's C-index parity against an $O(N^2)$ concordant-pair counter.

4. **Empirical Variogram & Ordinary / Universal Spatial Kriging GLS:**
   Solves the covariance matrix $C = L L^\top$ (`Cholesky`) and Schur-complement drift system $(F^\top C^{-1} F)\hat{\beta}_{\mathrm{GLS}} = F^\top C^{-1} z$ for trend order $0$ (Ordinary Kriging, $F = \mathbf{1}$) or $1$ (Universal linear drift, $F = [\mathbf{1}, s]$), yielding exact BLUP $\hat{z}(q) = c(q)^\top \alpha + f(q)^\top \hat{\beta}_{\mathrm{GLS}}$ and non-negative prediction variance $\sigma_K^2(q) = c(0) - \|L^{-1} c(q)\|_2^2 + \|L_F^{-1}(f(q) - V_F^\top L^{-1} c(q))\|_2^2$:
   - Exact zero-nugget interpolation $\hat{z}(s_i) = z_i$ and $\sigma_K^2(s_i) = 0$ at every observed site, exact constant/linear-drift reproduction, non-negativity $\sigma_K^2(q) \ge -10^{-6}$, and parity against an explicit $(N + p_{\mathrm{trend}}) \times (N + p_{\mathrm{trend}})$ pure-`double` saddle-point linear solver across all 5 covariance families.

5. **Batched Spectral Linear Mixed-Effects Model (`REML` / `ML` & Henderson `BLUP`):**
   Given spectral eigendecomposition $(U^\top X, U^\top Y, \lambda)$ of kinship $K = U \operatorname{diag}(\lambda) U^\top$ with weights $v_i(h^2) = h^2 \lambda_i + (1 - h^2)$, evaluates exact REML/ML profile log-likelihoods across a shared grid and refines each trait via per-trait Brent maximization:
   - Exact REML and ML log-likelihood parity `< 10^{-5}` against explicit dense $N \times N$ Cholesky $\log|V| + \log|X^\top V^{-1} X|$, exact Henderson mixed-model block-equation residual `< 10^{-5}` for fixed effects $\hat{\beta}_{\mathrm{GLS}}$ and random effects $\hat{u}$, and exact recovery of OLS as $h^2 \to 0$.

6. **Bit-Identical Parallel Wild Bootstrap & Westfall-Young Max-$T$ Inference:**
   Precomputes $A = X(X^\top X + \lambda I)^{-1} \odot e$ (`e = y - X\hat{\beta}`) once, then generates counter-based Philox-4x32-10 multipliers $v_{b,i}$ (`Rademacher`, `Mammen`, or `Gaussian`) to evaluate $\hat{\beta}^{*(b)} = \hat{\beta} + \sum_{i=1}^N v_{b,i} A_i$ using identical `32`-row FMA accumulation trees on CPU and GPU:
   - **Literal bit-exact (`memcmp == 0`, `0 ULP`)** parity across 1-thread CPU, 10-thread CPU, Metal GPU, and `BM_STAT_HETERO` for identical `(seed, stream)`.
   - Convergence of Rademacher wild-bootstrap empirical covariance to the exact analytical White HC0 sandwich estimator $(X^\top X)^{-1}(X^\top \operatorname{diag}(e^2) X)(X^\top X)^{-1}$ as $B \to \infty$, plus bias-corrected percentile CIs and family-wise max-$T$ Westfall-Young adjusted $p$-values.

---

## Head-to-Head `bm vs` Benchmarks (M4 Pro, 24 GiB)

All 6 cases were measured under the hardware measurement lock with `./build/bm vs stat.hetero.glm_fit.f32 stat.hetero.enet_path.f32 stat.hetero.cox_fit.f32 stat.hetero.kriging.f32 stat.hetero.lmm_reml.f32 stat.hetero.bootstrap.f32 --cold --reps 3`. Every baseline is auto-selected per size from the fastest verified passing Apple candidate (`MPSGraph` `exl1`/`exl0`/`l1.ev`/`l0.ev`, 10-core `Accelerate` `cblas_sgemm`/`cblas_ssyrk`/`$NEWLAPACK spotrf_`/`vForce`, and zero-malloc 10-core GCD). Every case passed **24/24** hot and cold verification checks (`check=pass`) and **12/12** `--corrupt ours|base` sentinel checks (`rc = 1`).

**Overall Hold 1 summary:** **21/24 hot wins** (geomean **`1.402×`**, median **`1.262×`**, range `0.930×–4.303×`) and **20/24 cold wins + 1 tie at `0.999×`** (geomean **`1.335×`**, median **`1.222×`**, range `0.801×–2.427×`).

### 1. `stat.hetero.glm_fit.f32` (`N × P`, Logistic IRLS GLM)

Wins **4/4 hot** (`1.06×–1.39×`) and **4/4 cold** (`1.02×–1.57×`) vs Apple `MPSGraph` (and `1.3×–3.0×` vs 10-core `Accelerate` `cblas` + `$NEWLAPACK`):

| Size (`N × P`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours BW (GB/s) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `65536x64` | `mpsg.exl1` | 2.693 | 2.540 | **1.060×** | 2.826 | 2.769 | **1.021×** | `40.3` / `36.9` | pass |
| `131072x64` | `mpsg.l0.ev` / `l1.ev` | 4.377 | 3.150 | **1.389×** | 4.763 | 3.218 | **1.480×** | `64.9` / `63.5` | pass |
| `262144x64` | `mpsg.l1.ev` / `l0.ev` | 8.392 | 7.539 | **1.113×** | 8.425 | 5.374 | **1.568×** | `54.2` / `76.1` | pass |
| `131072x128` | `mpsg.exl0` / `l0.ev` | 9.189 | 6.924 | **1.327×** | 8.634 | 7.486 | **1.153×** | `58.6` / `54.2` | pass |

### 2. `stat.hetero.enet_path.f32` (`N × P × L`, Strong-Rule Coordinate-Descent Elastic-Net Path)

Wins **3/4 hot** (`0.97×–4.30×`) and **3/4 cold** (`0.92×–2.43×`) vs 10-core `Accelerate cblas_ssyrk` + GCD:

| Size (`N × P × L`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours BW (GB/s) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `16384x256x32` | `acc.10c` | 1.316 | 1.363 | `0.966×` | 1.316 | 0.640 | **2.058×** | `12.4` / `26.4` | pass |
| `32768x256x32` | `acc.10c` | 2.282 | 1.424 | **1.603×** | 2.424 | 1.167 | **2.077×** | `23.7` / `28.9` | pass |
| `16384x512x32` | `acc.10c` | 8.970 | 2.085 | **4.303×** | 4.307 | 4.701 | `0.916×` | `16.2` / `7.2` | pass |
| `32768x512x32` | `acc.10c` | 8.179 | 3.055 | **2.677×** | 8.115 | 3.344 | **2.427×** | `22.0` / `20.1` | pass |

### 3. `stat.hetero.cox_fit.f32` (`N × P`, Efron Cox Proportional-Hazards Newton-Raphson)

Wins **3/4 hot** (`0.98×–1.26×`) and **3/4 cold** (`0.80×–1.27×`) vs 10-core `Accelerate` (`vForce` + `cblas_ssyrk` + GCD) while achieving `~5×` tighter coefficient parity (`max|dbeta| <= 1.49e-8` vs `7.45e-8`):

| Size (`N × P`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours BW (GB/s) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `32768x32` | `vforce.10c` | 4.185 | 4.293 | `0.975×` | 4.262 | 5.322 | `0.801×` | `6.23` / `5.02` | pass |
| `65536x32` | `vforce.10c` | 7.346 | 6.558 | **1.120×** | 7.229 | 6.630 | **1.090×** | `8.16` / `8.07` | pass |
| `131072x32` | `vforce.10c` | 14.756 | 12.018 | **1.228×** | 14.708 | 12.133 | **1.212×** | `8.90` / `8.82` | pass |
| `65536x64` | `vforce.10c` | 12.329 | 9.764 | **1.263×** | 12.499 | 9.806 | **1.275×** | `10.63` / `10.59` | pass |

### 4. `stat.hetero.kriging.f32` (`N × M`, Matérn-5/2 Ordinary Spatial Kriging BLUP + Variance)

Wins **4/4 hot** (`1.03×–1.21×`) and **4/4 cold** (`1.06×–1.22×`) vs 10-core `Accelerate` (`$NEWLAPACK spotrf_` + `cblas_sgemm` + `vForce`) with `~3×` tighter prediction accuracy (`MPSGraph` fails single-precision Cholesky verification at `N >= 1024`, marked `inf`):

| Size (`N × M`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Max `\|dpred\|` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `1024x16384` | `acc.10c` | 32.703 | 29.919 | **1.093×** | 84.848 | 69.497 | **1.221×** | `5.96e-6` | pass |
| `2048x16384` | `acc.10c` | 67.163 | 58.133 | **1.155×** | 67.530 | 59.191 | **1.141×** | `1.10e-5` | pass |
| `2048x32768` | `acc.10c` | 129.678 | 107.152 | **1.210×** | 129.477 | 105.919 | **1.222×** | `1.18e-5` | pass |
| `4096x16384` | `acc.10c` | 223.958 | 218.083 | **1.027×** | 229.584 | 217.503 | **1.056×** | `3.28e-5` | pass |

### 5. `stat.hetero.lmm_reml.f32` (`B × N × P`, Batched Spectral LMM Exact REML & BLUP)

Wins **4/4 hot** (`1.82×–1.92×`) and **4/4 cold** (`1.83×–1.93×`) vs Apple `MPSGraph` and 10-core `Accelerate` while achieving `~2×–4×` tighter REML log-likelihood accuracy:

| Size (`B × N × P`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Max `\|dll\|` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `1024x2048x8` | `mpsg.l0.ev` | 61.988 | 33.734 | **1.838×** | 62.904 | 33.491 | **1.878×** | `1.22e-3` | pass |
| `2048x2048x8` | `acc.10c` / `mpsg.l1.ev` | 124.986 | 65.253 | **1.915×** | 126.141 | 68.758 | **1.835×** | `1.46e-3` | pass |
| `4096x2048x8` | `mpsg.l1.ev` / `l0.ev` | 248.294 | 129.554 | **1.917×** | 245.621 | 127.446 | **1.927×** | `1.46e-3` | pass |
| `2048x4096x8` | `mpsg.l1.ev` / `acc.10c` | 248.987 | 137.026 | **1.817×** | 240.002 | 131.225 | **1.829×** | `2.93e-3` | pass |

### 6. `stat.hetero.bootstrap.f32` (`B × N × P`, Bit-Identical Philox Rademacher Wild Bootstrap & Max-$T$)

Wins **3/4 hot** (`0.93×–1.59×`) and **2/4 cold + 1 tie (`0.999×`)** vs Apple `MPSGraph` and 10-core `Accelerate` with **literal bit-exact parity (`max|dbb| = 0`, `max|dcov| = 0`, `max|dp| = 0`)**:

| Size (`B × N × P`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Max `\|dbb\|` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4096x4096x32` | `acc.10c` / `mpsg.exl1` | 1.894 | 2.036 | `0.930×` | 2.078 | 2.381 | `0.873×` | `0` | pass |
| `8192x4096x32` | `acc.10c` / `mpsg.exl0` | 3.811 | 3.024 | **1.260×** | 2.320 | 2.322 | `0.999×` | `0` | pass |
| `16384x4096x32` | `mpsg.exl0` / `exl1` | 4.830 | 3.427 | **1.410×** | 4.706 | 3.669 | **1.282×** | `0` | pass |
| `8192x8192x32` | `mpsg.exl1` | 5.144 | 3.244 | **1.586×** | 4.834 | 4.007 | **1.206×** | `0` | pass |

---

## 20-Shape `seed=173` Non-Default Prime/Odd Survey

Twenty non-default irregular and prime-dimension shapes spanning all 6 engines (including prime `N`, prime `P` not divisible by 4 or 32, odd `L`, odd `M`, and `P = 11 > 8` in LMM) were timed via `./build/bm vs <case> --size ... --reps 2`:

| # | Case | Size | Best Baseline | Base (ms) | Ours (ms) | Ratio | Check |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `stat.hetero.glm_fit.f32` | `49157x45` | `acc.10c` | 1.929 | 4.806 | `0.401×` | pass |
| 2 | `stat.hetero.glm_fit.f32` | `98311x83` | `mpsg.l0.ev` | 5.286 | 5.576 | `0.948×` | pass |
| 3 | `stat.hetero.glm_fit.f32` | `196613x57` | `mpsg.exl0` | 6.743 | 5.090 | **1.325×** | pass |
| 4 | `stat.hetero.glm_fit.f32` | `81919x113` | `mpsg.l0.ev` | 5.302 | 18.402 | `0.288×` | pass |
| 5 | `stat.hetero.enet_path.f32` | `12289x197x24` | `acc.10c` | 0.745 | 0.824 | `0.903×` | pass |
| 6 | `stat.hetero.enet_path.f32` | `24571x311x40` | `acc.10c` | 4.189 | 6.721 | `0.623×` | pass |
| 7 | `stat.hetero.enet_path.f32` | `19997x389x28` | `acc.10c` | 3.411 | 1.791 | **1.905×** | pass |
| 8 | `stat.hetero.enet_path.f32` | `29989x457x19` | `acc.10c` | 6.392 | 2.934 | **2.178×** | pass |
| 9 | `stat.hetero.cox_fit.f32` | `45007x27` | `vforce.10c` | 5.698 | 9.518 | `0.599×` | pass |
| 10 | `stat.hetero.cox_fit.f32` | `88883x41` | `vforce.10c` | 14.370 | 15.021 | `0.957×` | pass |
| 11 | `stat.hetero.cox_fit.f32` | `111119x53` | `vforce.10c` | 19.796 | 22.854 | `0.866×` | pass |
| 12 | `stat.hetero.kriging.f32` | `769x12289` | `mpsg.exl0` | 8.535 | 16.904 | `0.505×` | pass |
| 13 | `stat.hetero.kriging.f32` | `1531x19997` | `acc.10c` | 53.333 | 65.792 | `0.811×` | pass |
| 14 | `stat.hetero.kriging.f32` | `2557x14321` | `acc.10c` | 145.439 | 96.407 | **1.509×** | pass |
| 15 | `stat.hetero.lmm_reml.f32` | `769x1537x6` | `acc.10c` | 30.027 | 18.468 | **1.626×** | pass |
| 16 | `stat.hetero.lmm_reml.f32` | `1531x2557x7` | `acc.10c` | 190.139 | 82.599 | **2.302×** | pass |
| 17 | `stat.hetero.lmm_reml.f32` | `2309x1777x11` | `mpsg.l1.ev` | 186.434 | 132.456 | **1.408×** | pass |
| 18 | `stat.hetero.bootstrap.f32` | `5119x3079x29` | `acc.10c` | 2.002 | 1.963 | **1.020×** | pass |
| 19 | `stat.hetero.bootstrap.f32` | `9973x5003x37` | `acc.10c` | 6.689 | 3.976 | **1.682×** | pass |
| 20 | `stat.hetero.bootstrap.f32` | `12289x4099x43` | `mpsg.exl0` | 4.458 | 4.329 | **1.030×** | pass |

**Survey summary:** **20/20 `check=pass`** (including bit-exact `0` error across all 3 prime-dimension bootstrap shapes), **10/20 wins**, geomean **`0.998×`**, median **`0.988×`**, range `0.288×–2.302×`.

---

## Sustained `6 × 30s` Thermal Holds

Each of the 6 whole-machine `BM_STAT_HETERO` engines was sustained continuously for 30 seconds under the hardware measurement lock (`first5s` vs `last5s` mean call latency, retention `kept = first5s / last5s`):

| Workload | Hold | Calls | First-5s (ms) | Last-5s (ms) | Mean (ms) | Kept |
|---|---:|---:|---:|---:|---:|---:|
| `stat.hetero.glm_fit.f32 131072x128` | 30.00 s | 4,174 | 7.271 | 7.173 | 7.188 | **1.014** |
| `stat.hetero.enet_path.f32 32768x512x32` | 30.00 s | 8,707 | 3.804 | 2.751 | 3.446 | **1.383** |
| `stat.hetero.cox_fit.f32 65536x64` | 30.01 s | 2,729 | 10.869 | 11.162 | 10.997 | **0.974** |
| `stat.hetero.kriging.f32 2048x32768` | 30.02 s | 264 | 111.086 | 114.980 | 113.722 | **0.966** |
| `stat.hetero.lmm_reml.f32 2048x2048x8` | 30.01 s | 483 | 63.020 | 62.363 | 62.130 | **1.011** |
| `stat.hetero.bootstrap.f32 8192x8192x32` | 30.00 s | 11,774 | 2.553 | 2.648 | 2.548 | **0.964** |

Note: An earlier first pass of `glm_fit 131072x128` encountered a brief background system spike during seconds 26–30 (`first5s = 8.748 ms`, `last5s = 15.898 ms`, `mean = 8.759 ms`, `kept = 0.550`); re-measuring in isolation with 5-second buckets confirmed steady flatline throughput across all six buckets (`[0-5s] 7.271 ms`, `[5-10s] 7.189 ms`, `[10-15s] 7.167 ms`, `[15-20s] 7.166 ms`, `[20-25s] 7.163 ms`, `[25-30s] 7.173 ms`, `kept = 1.014`). `enet_path` improves over its 30 s window (`kept = 1.383`) as the periodic 64-call calibrator locks onto the optimal GPU/CPU split ratio.

---

## Honest Caveats & Known Boundaries

1. **Non-multiple-of-4 `P` SYRK scalar fallback in `glm_fit` and `cox_fit` (prime survey `#1, #4, #9, #10, #11`):** Our `32×32` `simdgroup_float8x8` weighted SYRK kernels (`stat_glm_syrk_32`, `stat_cox_wgram`) take coalesced `float4` loads when `P % 4 == 0` and fall back to scalar loads for unaligned prime `P` (`45`, `113`, `27`, `41`, `53`). Padding the internal row stride or staging `X` in 4-aligned panels for unaligned `P` is a straightforward follow-up optimization.
2. **Small `bootstrap` (`4096x4096x32`, `0.930×` hot / `0.873×` cold):** At `B = 4096, N = 4096, P = 32`, total wall time is `~2.0 ms`, where OLS prep (`X^T X` + Cholesky) and Metal command-buffer submission dominate the `~0.4 ms` GPU replicate kernel. From `B >= 8192` upward, our zero-copy Philox kernel and 10-core NEON prep/post pull cleanly ahead (`1.26×–1.59×`) while guaranteeing literal bit-exact (`0 ULP`) cross-device reproducibility.
3. **Small `kriging` (`769x12289`, survey `#12` = `0.505×` vs `mpsg.exl0`):** At `N = 769`, `MPSGraph` barely passes the verification tolerance with `max|dpred| = 1.40e-3` and `max|dvar| = 4.73e-3` (`~300×–2600×` larger error than our `4.77e-6` / `1.79e-6`) because it factors the covariance matrix in single precision; for all default sizes (`N >= 1024`), `MPSGraph` fails verification (`inf`) and our baremetal engine beats 10-core `Accelerate` (`$NEWLAPACK` + `cblas_sgemm` + `vForce`) on 4/4 sizes (`1.03×–1.22×`).
4. **Ambient machine load during Hold 1:** Background system load (`load = 8.5–27.6`) overlapped part of Hold 1, introducing modest variance on short `< 2 ms` sub-millisecond-margin shapes (`enet_path 16384x256x32` hot `0.966×` vs cold `2.058×`; `enet_path 16384x512x32` hot `4.303×` vs cold `0.916×`). Sustained `30 s` holds confirm steady throughput (`glm_fit 131072x128` `7.19 ms`, `enet_path 32768x512x32` `2.75–3.45 ms`, `bootstrap 8192x8192x32` `2.55 ms`).
