# Whole-Machine Baremetal Bayesian Inference & MCMC Engine (`mcmc`)

## Hardware & Measurement Environment

All measurements in this document were collected on **Apple M4 Pro (`Mac16,7`)**:

- **CPU:** 10 Performance cores (`P-cores`) + 4 Efficiency cores (`E-cores`), Dual-SME2 matrix engines (`3.916 TFLOPS` FP32 ceiling), `229 GB/s` 10-thread streaming reference (`bm mem`).
- **GPU:** 20-core Apple G16 Metal GPU (`applegpu_g16s`, `1578 MHz` peak), `7.85 TFLOPS` FP32 ceiling, `247 GB/s` streaming reference, `32 KiB` threadgroup SRAM per threadgroup.
- **Memory:** `24 GiB` LPDDR5X unified memory shared coherently across CPU and GPU.
- **OS & Toolchain:** macOS `27.2` (`26B123`), Apple clang 21, CMake `4.0.3`, Metal 3.1 runtime-compiled shaders (`MTLMathModeSafe`).
- **Clean-room constraint:** `libbaremetal.dylib` links **zero** Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `CoreML`), verified via `otool -L` and `nm -u`. All CPU and GPU math (`exp`, `log`, `log1p`, `sincos`, Philox-4x32-10, Box-Muller, radix-4/2 FFT, Dekker-Knuth double-float summation) is implemented from scratch.

---

## Architecture Overview

The `mcmc` engine exposes five Bayesian inference and convergence-diagnostics primitives across `BM_MCMC_CPU` (10-core NEON + Dual-SME2), `BM_MCMC_GPU` (20-core Metal G16), `BM_MCMC_HETERO` (whole-machine unified-memory split), and `BM_MCMC_AUTO`, plus composable single-command-buffer `bm_gpu_mcmc_*_encode` entry points:

| Primitive | Public Sync API | Composable `_encode` API | Primary Acceleration Strategy |
|---|---|---|---|
| **HMC** | `bm_{cpu,gpu}_mcmc_hmc_f32` | `bm_gpu_mcmc_hmc_f32_encode` | Single-dispatch TG-SRAM `simdgroup_matrix` MVN (`D <= 64`, `D <= 128`); batched `bm_gemm_encode_split` + fused `logreg_prior_lf` + 48-bit `float2` potential (with zero-materialization Flash-LogReg fallback when `C·N·4 > 64 MiB` or `C < 32`) + Dual-SME2 `bm_sme_sgemm` CPU half in `BM_MCMC_HETERO` |
| **NUTS** | `bm_{cpu,gpu}_mcmc_nuts_f32` | `bm_gpu_mcmc_nuts_f32_encode` | Stack-free iterative binary trajectory doubling (`max_depth <= 10`) with `O(max_depth · D)` checkpoint stack; register/TG-SRAM fast path (`D <= 128, max_depth <= 6`) + 10-core NEON CPU half in `BM_MCMC_HETERO` |
| **SVGD** | `bm_{cpu,gpu}_mcmc_svgd_f32` | `bm_gpu_mcmc_svgd_f32_encode` | Zero-materialization Direct-L1 `simdgroup_matrix` Flash-SVGD (`0 MiB` `M × M` matrix vs `256 MiB` in `MPSGraph` at `M = 8192`): `BM=32, BN=16, NSG=2` (`4,224 B` TG SRAM, 0 TG barriers) for `D = 64` and `BM=64, BN=32, NSG=8, TM=2, SG_D=2` (`28,672 B`) for `D = 128`; multi-TG `svgd_med_d2` + zero-atomic 2-bit `simd_sum` radix-select median heuristic; fused SGD/AdaGrad/RMSProp in ONE `MTLCommandBuffer` |
| **PT-MALA** | `bm_{cpu,gpu}_mcmc_pt_mala_f32` | `bm_gpu_mcmc_pt_mala_f32_encode` | Single-TG fused replica-exchange kernel (`1 TG = 1 ensemble`, `R` simdgroups, zero-copy temperature-label indirection `s2t`/`t2s`, TG-cached GMM means) + multi-dispatch fallback for `R > 32` or `D > 128` |
| **Diagnostics** | `bm_{cpu,gpu}_mcmc_diagnostics_f32` | `bm_gpu_mcmc_diagnostics_f32_encode` | Dekker-Knuth double-float (`float2`) Split-$\hat{R}$ + baremetal radix-4/2 power-of-2 FFT autocovariance (`<= 4K` 2-for-1 real FFT, `8K` packed R2C 4096-complex FFT in exact `32 KiB` TG SRAM, `> 8K` global radix-2 FFT) + Geyer IPS ESS across GPU + 10-core NEON in `BM_MCMC_HETERO` |

### Built-In Target Posteriors (`bm_mcmc_model_kind`)

All samplers share six deterministic target posteriors with bit-matched Philox-4x32-10 PRNG streams across CPU and GPU:

1. `BM_MCMC_MODEL_MVN_DIAG`: Diagonal Multivariate Normal $U(q) = \tfrac{1}{2}\sum_j \tau_j (q_j - \mu_j)^2$.
2. `BM_MCMC_MODEL_MVN_PREC`: Correlated Dense-Precision Multivariate Normal $U(q) = \tfrac{1}{2}(q - \mu)^\top P (q - \mu)$, $\nabla U(q) = P (q - \mu)$.
3. `BM_MCMC_MODEL_BAYES_LOGREG`: Bayesian Logistic Regression with isotropic L2 prior precision $\lambda$:
   $$U(q) = \frac{\lambda}{2}\|q\|_2^2 + \sum_{i=1}^N \left[\operatorname{softplus}(x_i^\top q) - y_i (x_i^\top q)\right], \qquad \nabla U(q) = \lambda q + X^\top(\sigma(Xq) - y).$$
4. `BM_MCMC_MODEL_ROSENBROCK`: Paired Rosenbrock banana $U(q) = \sum_k \left[\tfrac{a}{2}(q_{2k} - c)^2 + \tfrac{b}{2}(q_{2k+1} - q_{2k}^2)^2\right]$.
5. `BM_MCMC_MODEL_FUNNEL`: Neal's Funnel ($v = q_0 \sim \mathcal{N}(0, \sigma_v^2)$, $q_{j \ge 1} \mid v \sim \mathcal{N}(0, e^v)$):
   $$U(q) = \frac{v^2}{2\sigma_v^2} + \frac{D-1}{2} v + \frac{1}{2} e^{-v} \sum_{j=1}^{D-1} q_j^2.$$
6. `BM_MCMC_MODEL_GMM`: Multi-modal isotropic Gaussian Mixture with log-sum-exp stabilization:
   $$U(q) = -\log \sum_{k=1}^K \exp\!\left(w_k + \frac{D}{2}\log \tau_k - \frac{\tau_k}{2}\|q - \mu_k\|_2^2\right).$$

### Whole-Machine Scheduling (`BM_MCMC_HETERO`), Scratch Pool, & Buffer Contracts

- **Zero-copy 128 B cache-line-disjoint partitioning:** Every heterogeneous split aligns the GPU/CPU boundary to an exact multiple of `cacheline_step_u64(stride_bytes) = 128 / gcd(128, stride_bytes)` across all output tensors (`lcm_u64` of per-output steps, and `lcm(step, 64)` for GPU GEMM logistic regression when `C >= 128`), preventing unified-memory false sharing between GPU and P-core caches.
- **Shape-key-aware adaptive calibration:** Each op tracks `(gpu_rate, cpu_rate, gpu_launch_ns)` keyed by a 64-bit hash of the exact problem dimensions (`tr->key != key || tr->calls < 4u || tr->recal`), waiting on the first 4 calls per shape to lock onto steady-state GPU/CPU completion rates and snapping cleanly across P-state transitions.
- **Zero completion handlers (`MTLSharedEvent` scratch pool):** Composable `_encode` APIs borrow per-slot `BmMcmcScratch` bundles from a mutex-guarded pool and signal each slot's private `MTLSharedEvent` on the caller's `MTLCommandBuffer` — avoiding `[cb addCompletedHandler:...]` entirely and preserving TSan race-freedom under concurrent callers.
- **Pre-validation & private-buffer contract:** All dimensions, byte-offset bounds, cross-array overlap checks, and scratch allocations complete strictly BEFORE opening any `MTLComputeCommandEncoder`. `BM_MCMC_GPU`, `BM_MCMC_AUTO`, and all `_encode` entry points execute cleanly on `MTLStorageModePrivate` inputs and outputs (including `C = 1`, `M = 1`, `D = 1`, `R = 1`, `S = 4` edge cases with zero CPU shortcuts). `BM_MCMC_CPU` and `BM_MCMC_HETERO` strictly reject `MTLStorageModePrivate` on every active buffer slot with `BM_ERR_ARG`.

---

## Mathematical Proofs & Numerical Verification

### 1. Velocity-Verlet Symplectic Reversibility & $O(\Delta t^2)$ Energy Conservation

Each HMC leapfrog step composes three volume-preserving shear maps on phase space $(q, p) \in \mathbb{R}^{2D}$ with diagonal inverse mass $M^{-1}$:
$$\Phi_{\Delta t} = \Psi_{p,\Delta t/2} \circ \Psi_{q,\Delta t} \circ \Psi_{p,\Delta t/2},$$
where $\Psi_{p,h}(q, p) = (q, p - h \nabla U(q))$ and $\Psi_{q,h}(q, p) = (q + h M^{-1} p, p)$. Each shear has a triangular Jacobian with ones on the diagonal ($\det D\Psi = 1$), so $\det D(\Phi_{\Delta t}^L) = 1$ (exact Liouville volume preservation). With momentum flip $R(q, p) = (q, -p)$, symmetry yields $R \circ \Phi_{\Delta t}^L \circ R \circ \Phi_{\Delta t}^L = \mathrm{Id}$.

In `tests/test_mcmc.m`:
- Forward $L = 12$ steps + momentum flip + forward $L = 12$ steps recovers $(q_0, -p_0)$ to `rel_l2 < 2e-6` on correlated MVN and Rosenbrock posteriors.
- Halving $\Delta t$ across $\{0.16, 0.08, 0.04, 0.02\}$ at fixed total integration time $T = L \Delta t = 1.6$ reduces mean $|\Delta H|$ by `~4.0×` per halving ($O(\Delta t^2)$ global energy error).
- Exact Metropolis-Hastings acceptance $\alpha = \min(1, e^{-(H(q', p') - H(q, p))})$ preserves $\pi(q, p) \propto e^{-U(q) - \frac{1}{2} p^\top M^{-1} p}$.

### 2. Stack-Free Iterative Binary-Tree NUTS Checkpointing

To avoid recursive call stacks in Metal shaders, iterative NUTS marches linearly along the $2^d$ leaves $k = 0, \dots, 2^d - 1$ of each subtree using a fixed checkpoint buffer of `max_depth` `(q, p)` pairs:
- At every even leaf $k$, the boundary state is stored in slot `popcount(k)`.
- At every odd leaf $k$, the number of completed dyadic subtrees ending at $k$ is `trailing = ctz(~k)` (always guarded on `~k != 0u`). For each completed level $m = 1, \dots, \text{trailing}$, the left boundary lies in slot `popcount(k) - m`, where the generalized U-turn check $(q_+ - q_-) \cdot (M^{-1} p_-) < 0 \lor (q_+ - q_-) \cdot (M^{-1} p_+) < 0$ is evaluated in exact post-order.
- Multinomial trajectory selection uses progressive log-sum-exp weights $w = e^{-\Delta H}$, achieving **0 tree-depth mismatches** (`dep_mis = 0`) against the pure-`double` reference across CPU, GPU, and `BM_MCMC_HETERO`, and recovering correlated MVN moments and Neal's Funnel marginal variance $\operatorname{Var}(v) = \sigma_v^2$.

### 3. Zero-Materialization Direct-L1 Flash-SVGD Decomposition

For RBF kernel $k(x_j, x_i) = \exp(-\|x_j - x_i\|_2^2 / h)$, the repulsive gradient $\nabla_{x_j} k(x_j, x_i) = \frac{2}{h}(x_i - x_j) k(x_j, x_i)$ separates the Stein velocity into:
$$\phi^*(x_i) = \frac{1}{M}\left[\sum_{j=1}^M k(x_j, x_i)\underbrace{\left(-\nabla U(x_j) - \frac{2}{h} x_j\right)}_{v_j} + \frac{2}{h}\left(\sum_{j=1}^M k(x_j, x_i)\right) x_i\right].$$
Centering coordinates as $\hat{x}_i = x_i - \bar{x}$ evaluates $\|x_i - x_j\|_2^2 = \|\hat{x}_i\|_2^2 + \|\hat{x}_j\|_2^2 - 2 \hat{x}_i^\top \hat{x}_j$ without catastrophic cancellation far from the origin.
- **Median heuristic without atomics or stack spills:** A multi-TG pre-pass (`mcmc_svgd_med_d2_f32`) computes the deterministic `P = min(M, 128)` strided pairwise squared distances (`<= 8,128` pairs) into L2-cached scratch, followed by a zero-atomic 2-bit `simd_sum` MSB radix selection (`mcmc_svgd_h_and_mean_f32`) extracting the exact median bandwidth $h = \text{med}(d^2) / \log(M + 1)$.
- **Direct-L1 tiled operator:** For `D = 64` (`BM=32, BN=16, NSG=2`, 64 threads, `4,224 B` TG SRAM), each simdgroup holds its `q_reg_T[2][8]` and `o_acc[2][8]` tiles in registers, loads `X_hat` and `V` directly from L1 via `simdgroup_load`, evaluates `exp(-sq / h)` in private per-simdgroup TG scratch (`0` `threadgroup_barrier`s across the entire $M$-key loop!), and fuses the SGD/AdaGrad/RMSProp update — allocating **`0 MiB`** of global $M \times M$ memory (vs `256 MiB` in `MPSGraph` at `M = 8192`). For `D = 128` (`BM=64, BN=32, NSG=8`), a `4×2` simdgroup layout (`TM=2, SG_D=2`, `28,672 B < 32 KiB`) executes with only 2 TG barriers per 32-key tile.

### 4. Parallel-Tempering MALA Detailed Balance & Zero-Copy Swaps

At inverse temperature $\beta_r \in (0, 1]$ and step size $\varepsilon_r$, MALA proposes $q' = q - \tfrac{1}{2}\varepsilon_r^2 \beta_r \nabla U(q) + \varepsilon_r z$ ($z \sim \mathcal{N}(0, I)$) with exact log acceptance ratio:
$$\log \alpha = \beta_r\bigl(U(q) - U(q')\bigr) + \frac{1}{2}\|z\|_2^2 - \frac{1}{2\varepsilon_r^2}\left\|\frac{1}{2}\varepsilon_r^2 \beta_r (\nabla U(q) + \nabla U(q')) - \varepsilon_r z\right\|_2^2.$$
Alternating even/odd adjacent pairs $(r, r+1)$ swap with probability $\min\bigl(1, \exp((\beta_r - \beta_{r+1})(U(q_r) - U(q_{r+1})))\bigr)$. On GPU (`R <= 32, D <= 128`), all $R$ replicas of an ensemble execute inside one threadgroup (`R` simdgroups) and swap only 4-byte labels in `tg_t2s`/`tg_s2t` without copying $D$-dimensional state vectors.

### 5. Exact Split-$\hat{R}$, 2-for-1 / R2C Baremetal FFT, & Geyer IPS ESS

Each of $C$ chains of length $S$ is split into two halves of length $N = \lfloor S/2 \rfloor$ ($M = 2C$ split chains, dropping the middle draw if $S$ is odd) and zero-padded to $L = 2^{\lceil \log_2(2N) \rceil}$:
- For $L \le 4096$: both centered halves $a[n], b[n]$ of a chain are packed as $w[n] = a[n] + i b[n]$, recovering $|A[k]|^2 + |B[k]|^2 = \tfrac{1}{2}(|W[k]|^2 + |W[(L-k) \bmod L]|^2)$ in one radix-4/2 complex FFT.
- For $L = 8192$ ($4098 \le S \le 8192$): each real half is packed into a 4096-point complex FFT ($z[n] = x[2n] + i x[2n+1]$), keeping the entire 8192-point R2C forward and inverse transforms inside **`32,768 B` exact** of threadgroup SRAM.
- Within-chain variance $W$, between-chain variance $B$, $\widehat{\operatorname{var}}^+ = \frac{N-1}{N} W + \frac{B}{N}$, Split-$\hat{R} = \sqrt{\widehat{\operatorname{var}}^+ / W}$, and Geyer Initial-Positive-Sequence truncation $\hat{\tau} = -1 + 2\sum_{k=0}^{K-1} (\hat{\rho}_{2k} + \hat{\rho}_{2k+1})$ (stopping at the first non-positive pair sum) match the pure-`double` reference to `rel_l2 < 5e-8` on $\hat{R}$ and `< 3e-7` on $\mathrm{ESS}$ in `bm vs`.

---

## Head-to-Head `bm vs` Benchmarks (M4 Pro, 24 GiB)

All 6 cases were run with `./build/bm vs <case> --sweeps 2 --reps 10 --cold` under the live measurement lock. Every baseline candidate is auto-selected per size from `MPSGraph` (`L1`, `L0`, `exL1`, `exL0` with `MTLSharedEvent` `.ev`), 10-core `Accelerate` (`cblas_sgemm` / `cblas_sgemv` / `vDSP_fft` / `vForce`), and zero-malloc 10-core GCD references, with 100%-element pure-`double` strict `&&` verification (`check=pass` on **24/24** default sizes, hot and cold) and **12/12** `--corrupt ours|base` sentinel failures (`rc=1`).

### 1. `gpu.mcmc.hmc_mvn.f32` (`C×D×draws×L`, Correlated Dense-Precision MVN HMC)

Wins **4/4** sizes vs `MPSGraph` (`1.08×–2.18×`) and **2.6×–9.7×** vs 10-core `Accelerate cblas_sgemm`:

| Size (`C×D×draws×L`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio (Sweep Range) | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Throughput | Check |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `2048x64x32x16` | `mpsg_ex_l0.ev` | 9.720 | 5.225 | **1.86×** (`1.857–1.862`) | 9.706 | 5.230 | **1.86×** | `200.7 M-lf/s` | pass |
| `4096x64x32x16` | `mpsg_ex_l1.ev` | 17.253 | 7.915 | **2.18×** (`2.175–2.184`) | 17.209 | 7.918 | **2.17×** | `265.0 M-lf/s` | pass |
| `4096x128x32x16` | `mpsg_ex_l0.ev` | 41.120 | 38.176 | **1.08×** (`1.076–1.079`) | 41.092 | 38.161 | **1.08×** | `54.9 M-lf/s` | pass |
| `8192x128x32x16` | `mpsg_ex_l1.ev` | 86.013 | 67.137 | **1.28×** (`1.281–1.283`) | 86.083 | 67.117 | **1.28×** | `62.5 M-lf/s` | pass |

### 2. `mcmc.hetero.hmc_logreg.f32` (`C×D×N_data×L`, `draws=2`, Whole-Machine Bayesian LogReg HMC)

Wins **3/4** sizes vs `MPSGraph` (`0.94×–1.12×`) and **5.2×–6.4×** vs 10-core `Accelerate cblas+vForce` while matching pure-`double` more closely (`ours a_rel=2.23e-6` vs `MPSGraph 2.47e-6`):

| Size (`C×D×N×L`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio (Sweep Range) | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Throughput | Check |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `512x64x4096x10` | `mpsg_l0.ev` | 3.598 | 3.838 | `0.94×` (`0.937–0.939`) | 3.588 | 3.813 | `0.94×` | `11.48 G-row-grad/s` (`2.94 TFLOP/s`) | pass |
| `1024x64x4096x10` | `mpsg_l1.ev` | 6.381 | 5.895 | **1.08×** (`1.078–1.093`) | 6.393 | 5.884 | **1.09×** | `14.94 G-row-grad/s` (`3.82 TFLOP/s`) | pass |
| `1024x128x4096x10` | `mpsg_ex_l0.ev` | 9.829 | 9.186 | **1.07×** (`1.068–1.070`) | 9.843 | 8.817 | **1.12×** | `9.59 G-row-grad/s` (`4.91 TFLOP/s`) | pass |
| `2048x128x4096x10` | `mpsg_l0.ev` | 19.751 | 17.588 | **1.12×** (`1.122–1.141`) | 19.775 | 17.620 | **1.12×** | `10.02 G-row-grad/s` (`5.13 TFLOP/s`) | pass |

### 3. `mcmc.hetero.nuts.f32` (`C×D×draws×max_depth`, Whole-Machine Iterative Multi-Chain NUTS)

Wins **4/4** sizes vs 10-core `Accelerate cblas_sgemv` NUTS (`1.55×–3.87×`) with **0** tree-depth mismatches (`dep_mis=0`) on every chain and draw:

| Size (`C×D×draws×depth`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio (Sweep Range) | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Draw Rate | Check |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `1024x32x16x6` | `acc_sgemv_10c` | 6.209 | 4.005 | **1.55×** (`1.573–1.607`) | 6.236 | 3.858 | **1.62×** | `4.09 M-draws/s` | pass |
| `2048x64x16x6` | `acc_sgemv_10c` | 79.641 | 23.219 | **3.43×** (`3.443–3.449`) | 79.688 | 23.151 | **3.44×** | `1.41 M-draws/s` | pass |
| `4096x64x16x6` | `acc_sgemv_10c` | 164.341 | 42.516 | **3.87×** (`3.716–3.889`) | 163.241 | 42.042 | **3.88×** | `1.54 M-draws/s` | pass |
| `4096x128x16x6` | `acc_sgemv_10c` | 345.936 | 143.055 | **2.42×** (`2.374–2.422`) | 344.891 | 141.519 | **2.44×** | `0.46 M-draws/s` | pass |

### 4. `gpu.mcmc.svgd.f32` (`M×D×iters`, Zero-Materialization Direct-L1 Flash-SVGD)

Uses **`0 MiB`** of global $M \times M$ kernel memory (vs `16–256 MiB` in `MPSGraph`), wins **2/4** sizes outright (`1.20×–1.36×` at `M = 4096, 8192`, `D = 64`), runs within `2.3%` at `8192x128x15` (`0.98×`, `4.62 TFLOP/s`), and beats 10-core `Accelerate cblas+vForce` by **20×–50×**:

| Size (`M×D×iters`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio (Sweep Range) | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Compute / `M×M` RAM | Check |
|---|---|---:|---:|---|---:|---:|---:|---|---:|
| `2048x64x20` | `mpsg_l0.ev` | 8.230 | 8.960 | `0.92×` (`0.917–0.918`) | 8.182 | 8.958 | `0.91×` | `2.43 TFLOP/s` (`0` vs `16 MiB`) | pass |
| `4096x64x20` | `mpsg_ex_l0.ev` | 26.704 | 22.266 | **1.20×** (`1.198–1.203`) | 26.587 | 22.256 | **1.20×** | `3.89 TFLOP/s` (`0` vs `64 MiB`) | pass |
| `8192x64x15` | `mpsg_l1.ev` | 72.431 | 53.455 | **1.36×** (`1.354–1.355`) | 71.914 | 53.445 | **1.35×** | `4.84 TFLOP/s` (`0` vs `256 MiB`) | pass |
| `8192x128x15` | `mpsg_l1.ev` | 109.852 | 112.440 | `0.98×` (`0.977–0.977`) | 109.928 | 112.428 | `0.98×` | `4.62 TFLOP/s` (`0` vs `256 MiB`) | pass |

### 5. `gpu.mcmc.pt_mala.f32` (`C×R×D×steps`, Single-CB Parallel-Tempering MALA on 4-Mode GMM)

Wins **4/4** sizes vs `MPSGraph` (`1.31×–3.36×`) and **4.7×–6.9×** vs 10-core GCD:

| Size (`C×R×D×steps`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio (Sweep Range) | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Step Rate | Check |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `256x16x64x64` | `mpsg_ex_l0.ev` | 15.680 | 4.664 | **3.36×** (`3.213–3.404`) | 16.101 | 4.673 | **3.45×** | `56.2 M-step/s` | pass |
| `512x16x64x64` | `mpsg_ex_l1.ev` | 16.020 | 9.225 | **1.74×** (`1.736–1.748`) | 15.897 | 9.215 | **1.73×** | `56.8 M-step/s` | pass |
| `512x32x64x64` | `mpsg_ex_l1.ev` | 25.322 | 19.411 | **1.31×** (`1.303–1.306`) | 25.254 | 19.405 | **1.30×** | `54.0 M-step/s` | pass |
| `1024x16x128x64` | `mpsg_ex_l0.ev` | 52.590 | 25.778 | **2.04×** (`2.039–2.040`) | 52.606 | 25.765 | **2.04×** | `40.7 M-step/s` | pass |

### 6. `mcmc.hetero.diagnostics.f32` (`C×S×D`, Whole-Machine Split-$\hat{R}$ & Geyer IPS FFT ESS)

Wins **4/4** sizes vs `MPSGraph` (`1.16×–3.27×`) and **3.0×–7.7×** vs 10-core `vDSP_fft`:

| Size (`C×S×D`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio (Sweep Range) | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ideal Stream BW | Check |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `64x4096x64` | `mpsg_ex_l0.ev` | 4.824 | 4.169 | **1.16×** (`1.149–1.169`) | 4.844 | 4.153 | **1.17×** | `16.1 GB/s` | pass |
| `64x4096x256` | `mpsg_l0.ev` | 19.522 | 6.909 | **2.83×** (`2.814–2.831`) | 19.486 | 7.014 | **2.78×** | `38.9 GB/s` | pass |
| `128x4096x256` | `mpsg_l0.ev` | 39.136 | 13.889 | **2.82×** (`2.808–2.830`) | 39.130 | 13.711 | **2.85×** | `38.7 GB/s` | pass |
| `128x8192x256` | `mpsg_l1.ev` | 113.379 | 34.665 | **3.27×** (`3.135–3.319`) | 112.773 | 34.327 | **3.29×** | `31.0 GB/s` | pass |

---

## 20-Shape `seed=120` Random Survey

Twenty non-default shapes spanning all 6 cases (including odd dimensions such as `D=57`, `D=24`, `R=12`, `S=3000`, `S=6000`) were sampled deterministically with `seed=120` and timed via `bm vs --sweeps 1 --reps 5`:

| # | Case | Size | Best Baseline | Base (ms) | Ours (ms) | Ratio | Check |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `gpu.mcmc.hmc_mvn.f32` | `3072x57x12x16` | `mpsg_ex_l0.ev` | 5.159 | 2.142 | **2.41×** | pass |
| 2 | `gpu.mcmc.hmc_mvn.f32` | `512x80x12x10` | `mpsg_ex_l0.ev` | 2.385 | 1.697 | **1.41×** | pass |
| 3 | `gpu.mcmc.hmc_mvn.f32` | `6144x64x16x12` | `mpsg_l0.ev` | 9.938 | 4.183 | **2.38×** | pass |
| 4 | `gpu.mcmc.hmc_mvn.f32` | `4096x48x8x12` | `mpsg_ex_l1.ev` | 2.943 | 1.483 | **1.98×** | pass |
| 5 | `mcmc.hetero.hmc_logreg.f32` | `512x48x3072x8` | `mpsg_ex_l1.ev` | 2.327 | 1.882 | **1.24×** | pass |
| 6 | `mcmc.hetero.hmc_logreg.f32` | `512x48x2048x10` | `mpsg_l0.ev` | 2.032 | 1.738 | **1.17×** | pass |
| 7 | `mcmc.hetero.hmc_logreg.f32` | `1024x32x4096x6` | `mpsg_l1.ev` | 3.048 | 2.945 | **1.04×** | pass |
| 8 | `mcmc.hetero.nuts.f32` | `1024x128x8x4` | `acc_sgemv_10c` | 21.515 | 11.046 | **1.95×** | pass |
| 9 | `mcmc.hetero.nuts.f32` | `512x64x12x5` | `acc_sgemv_10c` | 14.974 | 4.665 | **3.21×** | pass |
| 10 | `mcmc.hetero.nuts.f32` | `3072x64x12x6` | `acc_sgemv_10c` | 90.467 | 22.679 | **3.99×** | pass |
| 11 | `gpu.mcmc.svgd.f32` | `6144x64x8` | `mpsg_ex_l1.ev` | 22.072 | 16.783 | **1.32×** | pass |
| 12 | `gpu.mcmc.svgd.f32` | `1024x24x15` | `mpsg_ex_l1.ev` | 2.598 | 8.872 | `0.29×` | pass |
| 13 | `gpu.mcmc.svgd.f32` | `2048x128x12` | `mpsg_ex_l1.ev` | 7.505 | 9.001 | `0.83×` | pass |
| 14 | `gpu.mcmc.pt_mala.f32` | `512x12x48x64` | `mpsg_ex_l1.ev` | 15.917 | 6.272 | **2.54×** | pass |
| 15 | `gpu.mcmc.pt_mala.f32` | `384x16x96x48` | `mpsg_ex_l0.ev` | 11.711 | 6.442 | **1.82×** | pass |
| 16 | `gpu.mcmc.pt_mala.f32` | `256x24x64x48` | `mpsg_ex_l1.ev` | 11.892 | 5.446 | **2.18×** | pass |
| 17 | `mcmc.hetero.diagnostics.f32` | `96x3000x192` | `mpsg_ex_l0.ev` | 18.260 | 12.179 | **1.50×** | pass |
| 18 | `mcmc.hetero.diagnostics.f32` | `128x3000x64` | `mpsg_ex_l1.ev` | 8.057 | 7.154 | **1.13×** | pass |
| 19 | `mcmc.hetero.diagnostics.f32` | `64x6000x96` | `mpsg_ex_l1.ev` | 18.435 | 10.324 | **1.79×** | pass |
| 20 | `mcmc.hetero.diagnostics.f32` | `128x2048x128` | `mpsg_ex_l1.ev` | 9.410 | 4.516 | **2.08×** | pass |

**Survey summary:** **20/20** `check=pass`, **18/20** wins (`> 1.0×`), geomean **`1.60×`**, median **`1.80×`**, min `0.29×`, max **`3.99×`**.

---

## Sustained 30-Second Thermal Holds

Three back-to-back 30-second holds exercised GPU-only HMC, whole-machine heterogeneous Bayesian logistic regression, and whole-machine heterogeneous convergence diagnostics under sustained load:

| Workload | Hold | Calls | First-5s | Last-5s | Mean | First-5s Rate | Last-5s Rate | Kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpu.mcmc.hmc_mvn.f32 4096x128x32x16` | 30.01 s | 802 | 37.402 ms | 37.421 ms | 37.415 ms | `56.07 M-lf/s` | `56.04 M-lf/s` | **1.000** |
| `mcmc.hetero.hmc_logreg.f32 2048x128x4096x10` | 30.00 s | 1,734 | 17.123 ms | 17.486 ms | 17.303 ms | `10.29 G-row-grad/s` | `10.07 G-row-grad/s` | **0.979** |
| `mcmc.hetero.diagnostics.f32 128x8192x256` | 30.00 s | 699 | 44.683 ms | 40.711 ms | 42.924 ms | `24.03 GB/s` | `26.37 GB/s` | **1.098** |

Note on Hold 3: `mcmc.hetero.diagnostics.f32` settles faster over the 30 s window (`Kept = 1.098`) as adaptive whole-machine calibration refines the GPU/CPU split on the `1 GiB` draw tensor; the standalone thermal harness uses a deterministic periodic sequence (`i % 17`), whereas `bm vs` uses AR(1) Gaussian draws (`31.0 GB/s` hot / `31.3 GB/s` cold).

---

## Honest Caveats & Known Boundaries

1. **`mcmc.hetero.hmc_logreg.f32` at small batch `512x64x4096x10` (`0.94×` vs `MPSGraph`):** At `C = 512`, `bm_gemm_encode_split` dispatches 42 GEMMs inside the single command buffer alongside the CPU half, and per-dispatch kernel-launch + split-K reduction overhead leaves a `0.24 ms` gap behind `MPSGraph`'s fused graph compiler (`3.838 ms` vs `3.598 ms`). At `C >= 1024`, our baremetal GEMM + Dual-SME2 hetero engine pulls cleanly ahead (`1.07×–1.12×`) with tighter numerical accuracy (`ours a_rel = 2.23e-6` vs `MPSGraph 2.47e-6`).
2. **`gpu.mcmc.svgd.f32` at small `M = 2048` (`0.92×` at `D = 64`, `0.83×` at `D = 128`) and `8192x128x15` (`0.98×`):** When the full $M \times M$ matrix fits comfortably in L2/SLC (`16 MiB` at `M = 2048`), `MPSGraph`'s vendor GEMM pipelines saturate G16 tensor ops with less kernel-launch overhead per iteration. At `M = 4096–8192, D = 64`, avoiding the `64–256 MiB` $M \times M$ DRAM traffic gives Flash-SVGD a decisive **`1.20×–1.36×`** win; at `8192x128x15`, Flash-SVGD stays within `2.3%` (`112.4 ms` vs `109.9 ms`, `4.62 TFLOP/s`) while saving `256 MiB` of peak VRAM and achieving `1.43×` lower `rel_l2` error (`4.94e-6` vs `7.07e-6`).
3. **`gpu.mcmc.svgd.f32` non-multiple-of-64 dimensions (survey `#12`: `1024x24x15` = `0.29×`):** The zero-barrier Direct-L1 `simdgroup_load` fast path currently specializes `D == 64` and `D == 128`; arbitrary `D < 64` (such as `D = 24`) falls back to the general TG-staged `8×8` tile path. Specializing `D <= 32` (`4` register tiles) is a clean future optimization.
4. **Large-memory `BM_MCMC_MODEL_BAYES_LOGREG` shapes:** When `C · N · 4 > 64 MiB` (or non-zero `x_off` / `C < 32`), the GPU path automatically switches from materialized `Z/R` GEMM buffers to the zero-materialization Flash-LogReg kernel so peak VRAM remains strictly bounded within the 24 GiB unified memory budget.
