# Baremetal Gaussian Processes & Bayesian Optimization (`gp`)

`baremetal` provides a self-contained C11, NEON, SME2, and Metal G16 engine for exact and inducing-point Gaussian process (GP) inference, hyperparameter marginal-likelihood gradients, matrix-free preconditioned conjugate gradient (PCG) linear solves, and batched Bayesian optimization acquisition functions on Apple Silicon. `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem`, with zero dependence on Accelerate, MPS, MPSGraph, BNNS, vDSP, vForce, or CoreML.

All measurements below were recorded on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU `applegpu_g16s`, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`; streaming references `229 GB/s` CPU / `247 GB/s` GPU).

## Public API Overview

Header: `include/baremetal/gp.h` (included by `include/baremetal/baremetal.h`).

Eight operations are exposed across three execution layers:
- **CPU (`bm_cpu_gp_*`):** 10-core NEON + Dual-SME2 tiled kernels with 53-bit `double` scalar/sufficient-statistic reductions and bounded (`<= 32 MiB`) thread-safe scratch reuse.
- **Synchronous Metal / Whole-Machine (`bm_gpu_gp_*`):** supports `BM_GP_AUTO`, `BM_GP_CPU`, `BM_GP_GPU`, and `BM_GP_HETERO` (shape-key-aware adaptive CPU+GPU splitting with `128 B` cache-line-aligned row/candidate partitions and `MTLSharedEvent` synchronization). `MTLStorageModePrivate` buffers are rejected with `BM_ERR_ARG` under `BM_GP_CPU` and `BM_GP_HETERO` and routed cleanly on-device under `BM_GP_GPU` and `BM_GP_AUTO` (including minimal 1-item shapes).
- **Composable Single-Command-Buffer Encode (`bm_gpu_gp_*_encode`):** encodes any of the eight operations into a caller-owned `id<MTLCommandBuffer>` using a per-slot `MTLSharedEvent`-gated scratch pool (zero completion handlers, zero host stalls, TSan-clean) and optional 4-float `summary_out` buffers (`summary_out[3] == 0.0f` OK, `1.0f` non-finite, `2.0f` range/SPD/breakdown).

| Pillar | Operations | Supported Kernels / Modes |
| --- | --- | --- |
| 1A. Dense Stationary Kernel | `kernel_f32` | RBF, Matérn-1/2, Matérn-3/2, Matérn-5/2, Rational Quadratic (isotropic or ARD, symmetric or rectangular, optional upper-only) |
| 1B. Flash-GP Kernel MVM | `kernel_mvm_f32` | Zero-$O(N^2)$ matrix-free $(K + \sigma_n^2 I)V$ for $R \le 64$ RHS columns |
| 2. Exact GP Fit & Predict | `fit_exact_f32`, `predict_exact_f32` | Blocked lower Cholesky, 48-bit Knuth TwoSum LML, analytic $\partial\text{LML}/\partial\log\{\sigma_f, \sigma_n, \ell_d\}$, posterior mean/variance/covariance |
| 3. Sparse Inducing-Point GP | `sgpr_fit_f32`, `sgpr_predict_f32` | Titsias VFE and Snelson-Ghahramani FITC ELBO, $L_m$, $L_A$, $\alpha_m$, and $O(N_{\text{test}} M^2)$ predictive mean/variance |
| 4. Matrix-Free PCG Solver | `cg_solve_f32` | Single-CB indirect-dispatch multi-RHS PCG with pivoted-Cholesky low-rank Woodbury preconditioner ($k \le 64$) and GPU early exit |
| 5. Batched BO Acquisition | `acq_f32` | Analytic EI, asymptotically exact LogEI, UCB, PI ($q = 1$), and antithetic Philox-4x32-10 Monte Carlo `qEI` ($q \le 16$) |

## Architecture & Numerical Guarantees

### 1. Midpoint-Centered Distance Expansion & Cancellation-Free Fallback
Evaluating $r^2 = \|\tilde{x}_i - \tilde{y}_j\|_2^2$ via $\|\tilde{x}_i\|^2 + \|\tilde{y}_j\|^2 - 2\tilde{x}_i^\top \tilde{y}_j$ feeds Dual-SME2 `bm_sme_sgemm` on CPU and 64x64 `simdgroup_matrix` MMA tiles (`9.5 KiB` single-buffered TG SRAM, 3 TGs/core on Apple G16) on GPU. To prevent catastrophic cancellation on shifted coordinates:
- Inputs are centered around the coordinate-wise midpoint $c_d = \tfrac{1}{2}(\min_i X_{id} + \max_i X_{id})$ before scaling by $\ell_d^{-1}$ (`gp_prep_center` on GPU, `prepare_scaled_xy` on CPU).
- Whenever $\max_i \|\tilde{x}_i\|_2^2 > 1024$, $D < 16$, or the non-smooth Matérn-1/2 kernel is requested, execution automatically switches via indirect dispatch (`ind_sgm` vs `ind_dir`) to the direct pairwise difference kernel with zero cancellation.

### 2. Zero-Materialization Flash-GP Kernel MVM
`gp_mvm_sgm_f32` fuses the $64 \times 64$ distance GEMM, Matérn/RBF/RQ evaluation, and $K_{ij} V_j$ multiplication inside `15,872 B` (`< 16 KiB`, 2 TGs/core) of aliased TG SRAM with `BR = 32` RHS columns per threadgroup (`if (br_active > 8)` and `if (br_active > 16)` gating so small-$R$ CG solves pay zero extra MMA work). Total memory footprint is $O(N(D + R))$ with zero $O(N^2)$ materialization.

### 3. Exact GP Cholesky, LML, and Analytic Hyperparameter Gradients
All five stationary kernels satisfy $\partial K_{ij}/\partial \log \ell_d = \psi(r_{ij}^2)\, ((x_{id} - x_{jd}) / \ell_d)^2$ where $\psi(r^2) = -2\,\mathrm{d}k/\mathrm{d}(r^2)$:
- RBF: $\psi = k$
- Matérn-1/2: $\psi = k / r$ ($r > 0$)
- Matérn-3/2: $\psi = 3\sigma_f^2 e^{-\sqrt{3}r}$
- Matérn-5/2: $\psi = \tfrac{5}{3}\sigma_f^2 (1 + \sqrt{5}r) e^{-\sqrt{5}r}$
- Rational Quadratic: $\psi = k / (1 + r^2 / (2\alpha))$

Let $G_{ij} = (\alpha_i \alpha_j - (K_y^{-1})_{ij})\,\psi(r_{ij}^2)$ (zero diagonal). Then:
$$\frac{\partial \mathcal{L}}{\partial \log \sigma_n} = \sigma_n^2\left(\|\alpha\|_2^2 - \operatorname{tr}(K_y^{-1})\right), \quad
\frac{\partial \mathcal{L}}{\partial \log \sigma_f} = y^\top\alpha - N - \frac{\partial \mathcal{L}}{\partial \log \sigma_n},$$
$$\frac{\partial \mathcal{L}}{\partial \log \ell_d} = \frac{1}{2}\sum_{i,j} G_{ij}(\tilde{x}_{id} - \tilde{x}_{jd})^2 = \sum_i \tilde{x}_{id}\left(\tilde{x}_{id}\sum_j G_{ij} - (G\tilde{X})_{id}\right).$$
For $N > 512$ on well-centered inputs, computing $H = G\tilde{X}$ via a single $[N \times N] \times [N \times D]$ GEMM reduces all $D$ ARD gradients from $O(N^2 D)$ to $O(N^2)$ plus one fast GEMM. On GPU, `enc_potrf_lower` (64x64 blocked Cholesky with 128-thread `16 KiB` TRSM panels), `LAUUM` ($K_y^{-1} = L^{-\top} L^{-1}$ upper-triangle GEMM), and 48-bit Knuth TwoSum reductions execute inside a single command buffer.

### 4. Inducing-Point VFE / FITC SGPR with Split-K Congruence
For Titsias VFE with constant noise variance $D = \sigma_n^2 I$ and $\text{jitter} \ge 10^{-6}\sigma_f^2$, $L_m^{-1}$ factors completely outside the $N$-row tile loop:
- Each tile ($B_N \in \{2048, 4096, 8192\}$) computes $K_{\text{tile}}$ once and accumulates only the symmetric upper triangle $W = \sum K_{\text{tile}}^\top K_{\text{tile}}$ via Split-K 64x64 MMA (`gp_syrk_tn_splitk` + `gp_syrk_reduce` in 48-bit TwoSum, saturating all 20 GPU cores even at $M = 256$) and coalesced $g = \sum K_{\text{tile}}^\top y$.
- A single $O(M^3)$ congruence forms $A = I_M + \sigma_n^{-2} L_m^{-1} W L_m^{-\top}$ and $c = \sigma_n^{-2} L_m^{-1} g$ (in 53-bit `double` on CPU/HETERO, and via `trsm_left_panel` + `gp_sgpr_vfe_fin_a` on GPU), with $\operatorname{tr}(Q_{ff}) = \sigma_n^2 \operatorname{tr}(A - I_M)$ directly.
- When $Z = X$ ($M = N$, $\text{jitter} = 0$), both VFE and FITC reduce algebraically to the exact GP log marginal likelihood.

### 5. Single-CB Indirect-Dispatch Preconditioned CG
`encode_cg_solve_impl` builds a rank-$k$ pivoted-Cholesky Woodbury preconditioner $P^{-1} = \sigma_n^{-2}(I - \sigma_n^{-2} U (I_k + \sigma_n^{-2} U^\top U)^{-1} U^\top)$ and runs up to `max_iters` PCG steps in one Metal command buffer using dedicated indirect-dispatch slots (`ind_mvm_sgm`, `ind_mvm_dir`, `ind_vec`, `ind_red`, `ind_small`, `ind_pre_u`, `ind_pre_s`). Once every RHS column reaches $\|r_c\|_2 \le \text{tol}\,\|b_c\|_2$ (or breakdown occurs), `cg_step3_fin` zeroes all indirect-dispatch grids so remaining iterations execute in zero GPU cycles.

### 6. Asymptotically Exact LogEI & Antithetic Philox-4x32-10 `qEI`
- For `BM_GP_ACQ_LOG_EI`, standard $\log(\sigma(\phi(z) + z\Phi(z)))$ underflows to $-\infty$ for $z < -8$. For $z \le -3$, `gp_log_h` evaluates the exact asymptotic identity $\log(\phi(z) + z\Phi(z)) = -\tfrac{1}{2}t^2 - \tfrac{1}{2}\log(2\pi) - \log(1 + t\,\mathrm{CF}(t))$ where $t = -z$ and $\mathrm{CF}(t)$ is Laplace's continued fraction for the inverse Mill's ratio, maintaining $< 10^{-6}$ relative accuracy down to $z = -500$.
- For batched `BM_GP_ACQ_QEI` ($1 \le q \le 16$), shared standard-normal draws are generated deterministically via Philox-4x32-10 + Box-Muller in antithetic pairs $(z_{2s}, -z_{2s})$ (`Z[N_mc x q]`), streamed in `64 x q` TG SRAM slabs across candidate Cholesky factors $L_i = \operatorname{chol}(\Sigma_i)$ so CPU, GPU, and HETERO match bit-for-bit up to floating-point associativity.

## Head-to-Head Shootouts (`bm vs --cold --reps 3`)

All 6 cases verify 100% of output elements against independent pure-`double` references (`24/24` default shapes `check=pass`; `12/12` `--corrupt ours|base` probes fail with `rc=1`).

### Case 1: `gp.hetero.kernel_matern52.f32` (Whole-Machine Dense ARD Matérn-5/2)
Baselines competed: `MPSGraph` (`L0`/`L1`/`exL0`/`exL1`, sync and `.ev`), Accelerate `cblas_sgemm` + `vForce`, 10-core GCD.

| Shape (`N x M x D`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s (Hot / Cold) | `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2048x2048x32` | `mpsg.exL1/exL0.ev` | 0.676 | 0.427 | **1.58x** | 0.290 | 0.253 | **1.15x** | 40.5 / 68.4 | `6.37e-7` |
| `4096x4096x32` | `mpsg.exL1/exL0.ev` | 0.740 | 0.667 | **1.11x** | 1.787 | 1.116 | **1.60x** | 102.2 / 61.1 | `7.07e-7` |
| `8192x8192x32` | `mpsg.exL0.ev` | 1.777 | 1.526 | **1.16x** | 1.784 | 1.559 | **1.14x** | **177.3 / 173.5** | `6.31e-7` |
| `8192x8192x64` | `mpsg.exL1/exL0.ev` | 2.152 | 2.156 | 1.00x | 2.161 | 2.092 | **1.03x** | 126.5 / 130.3 | `1.12e-6` |

### Case 2: `gp.hetero.kernel_mvm.f32` (Whole-Machine Zero-Materialization Flash-GP MVM)
Baselines competed: Tiled `MPSGraph` (`L0`/`L1`/`exL0`/`exL1`, sync and `.ev`), Accelerate tiled `cblas_sgemm` + `vForce`.

| Shape (`N x D x R`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16384x32x16` | `mpsg.tiled.exL0.ev` | 14.030 | 9.859 | **1.42x** | 14.000 | 11.244 | **1.25x** | `2.33e-6` |
| `32768x32x16` | `mpsg.tiled.exL0.ev` | 48.596 | 40.171 | **1.21x** | 49.152 | 40.298 | **1.22x** | `3.27e-6` |
| `65536x32x16` | `mpsg.tiled.exL1.ev` | 348.446 | 159.381 | **2.19x** | 349.462 | 157.312 | **2.22x** | `4.44e-6` |
| `32768x64x32` | `mpsg.tiled.L1/exL1.ev` | 61.581 | 61.915 | 0.99x | 61.587 | 57.123 | **1.08x** | `3.31e-6` |

### Case 3: `gpu.gp.fit_exact_lml.f32` (Single-CB Exact GP Fit, LML & ARD Gradients)
Baselines competed: Accelerate `$NEWLAPACK` (`spotrf_`/`spotrs_`/`spotri_`/`cblas_sgemm`) and `MPSMatrixDecompositionCholesky` (`L0`/`L1`/`exL0`/`exL1`).

| Shape (`N x D`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | vs `mps.chol` | Ours CPU (ms) | `L` / `LML` err (Ours vs Base) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1024x16` | `accel.newlapack` | 4.646 | 11.887 | 0.39x | 0.40x | **3.55x** | 0.14 | `1.55e-7 / 3.97e-9` vs `5.07e-7 / 1.23e-7` |
| `2048x32` | `accel.newlapack` | 22.644 | 26.743 | 0.85x | 0.85x | **5.98x** | 0.14 | `8.02e-8 / 1.51e-8` vs `1.43e-6 / 4.86e-7` |
| `4096x32` | `accel.newlapack` | 151.191 | 73.719 | **2.05x** | **2.06x** | **9.68x** | 0.21 | `8.84e-8 / 8.10e-9` vs `3.07e-6 / 1.01e-6` |
| `6144x32` | `accel.newlapack` | 441.770 | 168.928 | **2.62x** | **2.62x** | **11.11x** | 0.25 | `1.18e-7 / 1.50e-8` vs `6.41e-6 / 2.07e-6` |

At `6144x32`, single-CB Metal execution is `2.62x` faster than `$NEWLAPACK`, `11.1x` faster than Apple's MPS Cholesky pipeline, uses `4,516x` less CPU time (`0.25 ms` vs `1,144 ms`), and delivers `54x` tighter Cholesky factor error and `138x` tighter LML accuracy via 48-bit Knuth TwoSum accumulation.

### Case 4: `gp.hetero.sgpr_fit.f32` (Whole-Machine Inducing-Point VFE SGPR)
Baselines competed: Tiled `MPSGraph` (`L0`/`L1`/`exL0`/`exL1`, sync and `.ev`) + `$NEWLAPACK`, Accelerate tiled `cblas_sgemm` + `vForce` + `$NEWLAPACK`.

| Shape (`N x M x D`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | `La` / `am` / `ELBO` err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `65536x256x16` | `mpsg.tiled.exL0.ev` | 8.097 | 8.989 | 0.90x | 8.459 | 7.777 | **1.09x** | `1.26e-6 / 4.56e-6 / 1.53e-8` |
| `131072x256x32` | `mpsg.tiled.exL1/exL0` | 13.079 | 10.246 | **1.28x** | 13.369 | 9.852 | **1.36x** | `2.34e-6 / 4.17e-6 / 1.42e-8` |
| `262144x256x32` | `mpsg.tiled.exL0(.ev)` | 25.233 | 22.212 | **1.14x** | 23.334 | 17.515 | **1.33x** | `2.03e-6 / 3.55e-6 / 1.24e-8` |
| `262144x512x16` | `mpsg.tiled.L0.ev` | 59.516 | 53.358 | **1.12x** | 59.392 | 52.017 | **1.14x** | `1.21e-6 / 5.71e-6 / 1.46e-8` |

In steady-state multi-turn execution (`n = 30`), adaptive HETERO reaches `16.12 ms` (`1.60x`) on `262144x256x32` with `3.3x`–`3.8x` tighter `La` and `alpha_m` error than `MPSGraph`.

### Case 5: `gpu.gp.cg_solve.f32` (Single-CB Indirect-Dispatch Preconditioned CG)
Baselines competed: `MPSGraph` tiled/untiled PCG (`L0`/`L1`/`exL0`/`exL1`, sync and `.ev`), Accelerate tiled PCG.

| Shape (`N x D x R`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours CPU (ms) | Iters / Max Rel Res |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `8192x32x8` | `mpsg.pcg.exL0/L0.ev` | 54.151 | 39.035 | **1.39x** | 54.692 | 38.884 | **1.41x** | 0.25 | `12 / 6.64e-5` |
| `16384x32x8` | `mpsg.tiled.pcg.exL1/exL0.ev` | 284.502 | 157.085 | **1.81x** | 327.745 | 239.592 | **1.37x** | 0.31 | `16 / 5.61e-5` |
| `32768x32x8` | `mpsg.tiled.pcg.exL0.ev` | 1288.936 | 733.151 | **1.76x** | 1283.079 | 731.759 | **1.75x** | 0.37 | `20 / 6.09e-5` |
| `32768x64x4` | `mpsg.tiled.pcg.L0/L1.ev` | 300.246 | 210.575 | **1.43x** | 308.032 | 212.925 | **1.45x** | 0.29 | `4 / 1.59e-5` |

Single-CB GPU early exit eliminates all per-iteration host synchronization, reducing CPU time at `32768x32x8` from `1,342 ms` to `0.37 ms` (`3,635x` lower host overhead).

### Case 6: `gp.hetero.acq_ei.f32` (Whole-Machine LogEI & Batched `qEI`)
Baselines competed: `MPSGraph` (`L0`/`L1`/`exL0`/`exL1`, sync and `.ev`), 10-core GCD + `vForce`.

| Shape (`N_cand x q`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s (Hot / Cold) | `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `524288x1` (LogEI) | `mpsg.L0/L1.ev` | 0.486 | 0.258 | **1.88x** | 0.614 | 0.292 | **2.10x** | 24.4 / 21.6 | `8.77e-8` |
| `2097152x1` (LogEI) | `mpsg.exL0.ev` | 1.600 | 0.586 | **2.73x** | 1.536 | 0.517 | **2.97x** | 43.0 / 48.7 | `8.74e-8` |
| `65536x8` (`qEI`) | `mpsg.exL1/L0.ev` | 4.397 | 2.569 | **1.71x** | 4.489 | 2.564 | **1.75x** | 7.45 / 7.46 | `2.55e-8` |
| `262144x8` (`qEI`) | `gcd.10c` | 41.926 | 6.089 | **6.89x** | 42.026 | 6.103 | **6.89x** | 12.6 / 12.5 | `2.54e-8` |

## 20-Shape `seed=128` Random Survey

Twenty deterministic non-canonical and odd/prime shapes generated from `random.Random(128)` across all 6 cases (`20/20` `check=pass`, `15/20` faster than Apple's fastest baseline; all 3 small exact-fit shapes `4.4x`–`15.9x` faster than `mps.chol`):

| # | Case | Shape | Fastest Base | Base (ms) | Ours (ms) | Ratio | Accuracy | Check |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | `gp.hetero.kernel_matern52.f32` | `2965x4352x37` | `mpsg.exL0.ev` | 0.732 | 0.609 | **1.20x** | `rel=8.31e-7` | pass |
| 2 | `gp.hetero.kernel_matern52.f32` | `4008x2127x25` | `mpsg.exL0.ev` | 0.492 | 0.526 | 0.94x | `rel=5.46e-7` | pass |
| 3 | `gp.hetero.kernel_matern52.f32` | `1262x2292x19` | `mpsg.exL0.ev` | 0.489 | 0.358 | **1.36x** | `rel=4.70e-7` | pass |
| 4 | `gp.hetero.kernel_matern52.f32` | `5446x3090x45` | `mpsg.exL1.ev` | 0.871 | 0.820 | **1.06x** | `rel=8.88e-7` | pass |
| 5 | `gp.hetero.kernel_mvm.f32` | `15046x48x25` | `mpsg.tiled.exL0.ev` | 14.648 | 13.395 | **1.09x** | `rel=2.25e-6` | pass |
| 6 | `gp.hetero.kernel_mvm.f32` | `9022x17x3` | `mpsg.tiled.exL0.ev` | 5.675 | 3.675 | **1.54x** | `rel=1.73e-6` | pass |
| 7 | `gp.hetero.kernel_mvm.f32` | `4583x29x11` | `accel.tiled` | 3.254 | 1.683 | **1.93x** | `rel=1.23e-6` | pass |
| 8 | `gpu.gp.fit_exact_lml.f32` | `1018x27` | `accel.newlapack` | 2.929 | 12.019 | 0.24x | `L=8.64e-8 lml=9.53e-9` | pass |
| 9 | `gpu.gp.fit_exact_lml.f32` | `1193x27` | `accel.newlapack` | 4.253 | 14.406 | 0.30x | `L=8.71e-8 lml=9.72e-9` | pass |
| 10 | `gpu.gp.fit_exact_lml.f32` | `2645x19` | `accel.newlapack` | 25.091 | 38.802 | 0.65x | `L=1.84e-7 lml=5.26e-10` | pass |
| 11 | `gp.hetero.sgpr_fit.f32` | `139704x193x35` | `mpsg.tiled.exL1.ev` | 14.895 | 8.940 | **1.67x** | `La=1.53e-6 elbo=1.22e-8` | pass |
| 12 | `gp.hetero.sgpr_fit.f32` | `100416x337x23` | `mpsg.tiled.L1.ev` | 15.565 | 12.506 | **1.24x** | `La=6.48e-7 elbo=1.41e-8` | pass |
| 13 | `gp.hetero.sgpr_fit.f32` | `124742x193x23` | `mpsg.tiled.exL1.ev` | 13.162 | 7.238 | **1.82x** | `La=5.66e-7 elbo=1.21e-8` | pass |
| 14 | `gp.hetero.sgpr_fit.f32` | `68123x337x9` | `mpsg.tiled.exL0.ev` | 10.534 | 9.089 | **1.16x** | `La=1.20e-5 elbo=2.34e-8` | pass |
| 15 | `gpu.gp.cg_solve.f32` | `3210x23x3` | `mpsg.pcg.L0` | 10.826 | 11.348 | 0.95x | `res=5.71e-5 it=14` | pass |
| 16 | `gpu.gp.cg_solve.f32` | `2671x41x7` | `mpsg.pcg.L0` | 5.115 | 4.674 | **1.09x** | `res=6.67e-5 it=4` | pass |
| 17 | `gpu.gp.cg_solve.f32` | `5701x41x7` | `mpsg.pcg.exL0.ev` | 15.765 | 12.590 | **1.25x** | `res=3.86e-5 it=6` | pass |
| 18 | `gp.hetero.acq_ei.f32` | `61090x7` | `mpsg.L0.ev` | 3.295 | 2.081 | **1.58x** | `rel=2.58e-8` | pass |
| 19 | `gp.hetero.acq_ei.f32` | `522270x1` | `mpsg.exL0.ev` | 0.530 | 0.270 | **1.96x** | `rel=8.77e-8` | pass |
| 20 | `gp.hetero.acq_ei.f32` | `75762x3` | `gcd.10c` | 2.865 | 0.793 | **3.61x** | `rel=2.74e-8` | pass |

## 30-Second Sustained Thermal Holds

Continuous back-to-back execution for 30.00 seconds across four flagship whole-machine and single-CB GPU workloads (`19,975` total dispatches, `0` errors):

| Workload | Duration | Calls | Errors | Avg GB/s | Avg GFLOP/s | p50 (ms) | p95 (ms) | 5s Windows (`w0..w5` GB/s) | Kept (`w5/w0`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `hetero.kernel_matern52 8192x8192x32` | 30.00 s | 13,407 | 0 | 120.89 | 2,339.1 | 2.060 | 3.227 | `118.17, 132.67, 130.50, 115.73, 114.65, 113.62` | `0.9615` (`-3.85%`) |
| `hetero.sgpr_fit 262144x256x32` | 30.00 s | 1,295 | 0 | 1.52 | 3,192.8 | 20.148 | 41.887 | `1.29, 1.15, 1.19, 1.38, 1.92, 2.17` | `1.6739` (`+67.39%`) |
| `gpu.fit_exact_lml 4096x32` | 30.01 s | 416 | 0 | 0.94 | 2,573.3 | 72.116 | 72.283 | `0.93, 0.93, 0.93, 0.95, 0.93, 0.93` | `1.0000` (`+0.00%`) |
| `hetero.acq_qei 262144x8` | 30.01 s | 4,857 | 0 | 12.39 | 354.9 | 6.098 | 6.714 | `12.39, 12.43, 12.40, 12.34, 12.40, 12.39` | `1.0000` (`+0.00%`) |
