# Baremetal Control Theory, Algebraic Riccati, MPC, MOR, Reachability & MPPI Engine (`ctrl`)

A whole-machine Apple Silicon (M4 Pro: 10-core pure normal-mode ARM64 NEON CPU + 20-core runtime-compiled Metal GPU) batched control systems, algebraic Riccati synthesis, receding-horizon linear MPC, balanced model order reduction, zonotope reachability, and stochastic optimal control engine in `libbaremetal.dylib`.

Every kernel inside `libbaremetal.dylib` is written from scratch in C11/NEON and Metal Shading Language with **zero** Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `vDSP`, `vForce`, `vImage`, `BNNS`, `BLAS`, `LAPACK`, `CoreML` are absent from `otool -L` and `nm -u`) and **zero** SVE instructions outside SME streaming mode (`sme_streaming_only` passes with `0` stray SVE instructions).

---

## Architecture & Public API

Public header: `include/baremetal/ctrl.h` (included from `include/baremetal/baremetal.h`). Every operation provides:

- A standalone CPU entry point (`bm_cpu_ctrl_*_f32`) with pthread parallelization across M4 Pro performance cores (`BM_CTRL_MAX_THREADS = 16`) and `pthread_key_t` destructor-managed per-thread scratch.
- A synchronous GPU / whole-machine entry point (`bm_gpu_ctrl_*_f32`) supporting `BM_CTRL_AUTO`, `BM_CTRL_CPU`, `BM_CTRL_GPU`, and `BM_CTRL_HETERO`.
- A composable single-command-buffer encoder (`bm_gpu_ctrl_*_f32_encode`) writing an optional 12-word (`48`-byte) on-device summary buffer so callers can chain all six control operators inside one `MTLCommandBuffer`.

### Six Core Operations

1. **Batched Discrete & Continuous Algebraic Riccati Solver (`riccati_f32`)**
   - Solves batched infinite-horizon `DARE` ($P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q$) and `CARE` ($A^T P + P A - P B R^{-1} B^T P + Q = 0$, mapped exactly via the Cayley transform $(A_\gamma, G_\gamma, H_\gamma)$ with automatic $\gamma$ selection and retry schedule) for $n \le 32$, $m \le 16$.
   - Uses quadratic-convergence Structure-Preserving Doubling (`SDA`) with Frobenius balancing ($p_{\text{scale}} = \sqrt{\|Q\|_F / \|G\|_F}$ for scale immunity across $[10^{-12}, 10^{12}]$), scaled lower-triangular Cholesky validation of $Q \succeq 0$ and $R \succ 0$, fused two-RHS partial-pivoting LU solves ($M^{-1}[A_k, G_k]$), optimal LQR gain extraction $K$, and exact Householder Hessenberg + Francis double-shift Real Schur closed-loop stability analysis ($\rho(A - B K) < 1$ discrete, $\max \Re\lambda(A - B K) < 0$ continuous).
   - **CPU (`src/cpu_ctrl.c`):** 4x8 register-blocked normal-mode NEON GEMM microkernel (`neon_gemm_nn`, with stack-transposed `nt`/`tn`) and 8-wide NEON `vfmaq_f32` / `vdivq_f32` LU & triangular solves (direct division, never `1/diag`, eliminating G16/NEON FTZ zeroing).
   - **GPU (`src/gpu_ctrl.m`):** `simdgroup_float8x8` hardware MMA threadgroup kernels (`ctrl_riccati_16` `TG=32`, `ctrl_riccati_24` `TG=32` at `16,328 B <= 16 KiB` SRAM for 2x occupancy, `ctrl_riccati_32` `TG=128`), compiled under `MTLMathModeSafe`.
   - **Mathematical Guarantee:** Relative Riccati residual $\|R(P)\|_F / (\|Q\|_F + \|P\|_F) < 10^{-5}$ (`~8.6e-8` typical), symmetry $P = P^T$, PSD $\lambda_{\min}(P) \ge -10^{-5}$, and exact stabilizing closed-loop spectrum.

2. **Batched Discrete/Continuous Lyapunov & General Sylvester Solver (`lyapunov_f32`)**
   - Solves batched discrete Lyapunov ($A X A^T - X + Q = 0$), continuous Lyapunov ($A X + X A^T + Q = 0$), and general rectangular Sylvester ($A X + X B + C = 0$, $n, m \le 32$).
   - Runs an ultra-lean 4-matrix discrete Smith doubling fast path (`ctrl_lyap_disc_{16,24,32}`, using `4 KiB` / `9 KiB` / `16 KiB` SRAM) with a conditional on-device Bartels-Stewart Hessenberg-Schur fallback (`dev_real_schur` + exact `1x1`/`2x2`/`4x4` complete-pivoting quasi-triangular back-substitution) for indefinite, non-Schur, non-Hurwitz, or general Sylvester inputs.
   - **Mathematical Guarantee:** Relative equation residual $< 10^{-5}$ (`~8.0e-8` typical), exact SPD Gramians for stable controllable/observable pairs, and full cross-device parity.

3. **Stage-Wise Riccati-Factorized Receding-Horizon Linear MPC (`mpc_solve_f32`)**
   - Solves batched constrained finite-horizon Linear-Quadratic MPC over horizon $T \le 512$ with affine dynamics $x_{k+1} = A x_k + B u_k + c_k$, stage/terminal quadratic + linear costs $(Q, R, Q_f, q_k, r_k, q_f)$, and optional state/input box constraints $x_{\min} \le x_k \le x_{\max}$, $u_{\min} \le u_k \le u_{\max}$.
   - Factors the stage-wise KKT system **once per solve** via $O(T(n^3 + m^3))$ backward Riccati recursion (`K_k`, Cholesky `L_k`, `P c_k`), then reuses the factorized gains across over-relaxed ADMM iterations (`alpha = 1.6`, 1 exact pass when unconstrained).
   - **CPU:** Contiguous 4-wide NEON backward/forward GEMV passes across horizon stages.
   - **GPU:** `ctrl_mpc_12` (`NMAX=12, MMAX=4, TG=32`, `3.5 KiB` static SRAM for 8-9 TGs/core), `ctrl_mpc_sram` (`NMAX=16, MMAX=8, TG=32`, `7.0 KiB` SRAM), and `ctrl_mpc_general` (`NMAX=32, MMAX=16, TG=64`), with L2-cached private per-batch trajectory scratch and zero-barrier `simd_shuffle` register-resident ADMM loops on `TG=32`.
   - **Mathematical Guarantee:** Primal dynamics residual $\|x_{k+1} - A x_k - B u_k - c_k\|_\infty < 10^{-4}$ (`~6e-8` typical), box feasibility within `10^{-4}`, KKT stationarity + complementary slackness `< 10^{-3}`, and `< 10^{-5}` agreement with analytical unconstrained dynamic-programming Riccati feedback.

4. **Batched Balanced Truncation Model Order Reduction (`balred_f32`)**
   - Given stable state-space realizations $(A, B_m, C_m)$ ($n \le 32$, $1 \le r \le n$), computes controllability and observability Gramians $(W_c, W_o)$ via Smith/Cayley doubling, PSD square-root factors $(L_c, L_o)$ (scaled Cholesky fast path + parallel cyclic two-sided symmetric Jacobi fallback for rank-deficient Gramians), one-sided Hestenes-Jacobi SVD $L_o^T L_c = U \Sigma V^T$ yielding Hankel singular values $\sigma_1 \ge \dots \ge \sigma_n \ge 0$, balancing projectors $T_L = \Sigma_r^{-1/2} U_r^T L_o^T$ and $T_R = L_c V_r \Sigma_r^{-1/2}$, and reduced order-$r$ realization $(A_r, B_r, C_r)$ inside one command buffer.
   - **CPU:** 4x8 NEON GEMMs and transposed row-major 4-wide NEON one-sided Jacobi SVD.
   - **GPU:** `ctrl_balred_{16,24,32}` with `simdgroup_float8x8` MMA and cyclic parallel pairing across `half_p = ceil(n/2)` threads (`ctrl_balred_24` fits in `16,328 B <= 16 KiB` SRAM).
   - **Mathematical Guarantee:** Hankel singular value relative error `< 10^{-5}` vs pure-`double` reference (`~1.1e-6` typical), balanced Gramian identity $W_{c,\text{bal}} = W_{o,\text{bal}} = \operatorname{diag}(\sigma_1, \dots, \sigma_n)$, and strict compliance with the Enns-Glover $H_\infty$ bound $\sup_\omega \|G(e^{i\omega}) - G_r(e^{i\omega})\|_2 \le 2 \sum_{k=r+1}^n \sigma_k$.

5. **Batched Zonotope Reachability & Polytopic Safety Tube Propagation (`zonotope_reach_f32`)**
   - Propagates batched zonotopes $\mathcal{Z}_k = \langle c_k, G_k \rangle$ ($G_k \in \mathbb{R}^{n \times g}$) through $\mathcal{Z}_{k+1} = A \mathcal{Z}_k \oplus B \mathcal{U}_k \oplus \mathcal{W}_k$ over $T \le 256$ steps with deterministic Girard order reduction (strict total order on `(||g||_1 - ||g||_inf, ||g||_1, index)` keeping the `max_gens - n` highest-score generators and wrapping the remainder into an exact axis-aligned interval-hull diagonal block) and exact halfspace support-function safety margins $m_{k,r} = h_r - (H_r c_k + \|G_k^T H_r^T\|_1)$.
   - **GPU:** `ctrl_zono_sram_fast` (`TG=32, NMAX=16, GMAX=64`, `2.1 KiB` static SRAM, coalesced `simd_sum` margin reductions, parallel bitonic sort Girard reduction), `ctrl_zono_sram` (`TG=64`), and `ctrl_zono_general` (private scratch for wide generator matrices).
   - **Mathematical Guarantee:** Exact soundness / enclosure ($d^T x_k \le \rho_{\mathcal{Z}_k}(d) + 10^{-5}$ for every sampled vertex trajectory across all horizons and Girard reductions) and exact Minkowski-sum center & support-function parity vs pure-`double` reference (`c_err = 0.00e+00`, `smis = 0`).

6. **Bit-Identical Whole-Machine Batched MPPI Stochastic Optimal Control (`mppi_f32`)**
   - Runs $B$ independent Model Predictive Path Integral problems in parallel, each rolling out $K \le 65536$ trajectories over horizon $T \le 256$ with shared op-for-op `Philox4x32-10` counter-based PRNG, identical minimax `logf` / `sincos_turn` Box-Muller Gaussian sampling, exact Cholesky LQR-matched covariance $\Sigma = \lambda R^{-1}$ (when `noise_std == 0`) or isotropic $\sigma I$ (when `noise_std > 0`), box input clamping, circular obstacle barrier penalties, canonical 64-sample binary-tree log-sum-exp importance weighting, and deterministic sequential chunk accumulation.
   - **GPU:** `ctrl_mppi_prep` -> `n_iters` loops of (`ctrl_mppi_rollout_16` register-resident zero-DRAM-spill / `ctrl_mppi_rollout`, `ctrl_mppi_weight_chunk` with `simd_shuffle_down` bit-exact 64-slot tree, `ctrl_mppi_update`) -> optional `ctrl_mppi_finalize` -> optional `ctrl_mppi_summary`, all compiled with `#pragma clang fp contract(off)` and `precise::sqrt` under `MTLMathModeSafe`.
   - **Mathematical Guarantee:** Literal bitwise cross-device determinism (`memcmp == 0`, `u_err = 0.00e+00`, `cost_rel = 0.00e+00`) across 1-thread CPU, 10-thread CPU, Metal GPU, `BM_CTRL_HETERO`, and `BM_CTRL_AUTO`; analytical convergence to exact finite-horizon LQR control as $K \to \infty$; and strict obstacle-cost descent.

---

## Execution Modes, Safety & Hardening Contract

- **Strict Error Priority (`NONFINITE > RANGE > ARG`):** Every descriptor validator and every CPU/GPU data validator inspects all active inputs and surfaces `BM_ERR_NONFINITE` ahead of `BM_ERR_RANGE` whenever both defects coexist (including across `MTLStorageModePrivate` buffers and on-device summary words).
- **`MTLStorageModePrivate` Acceptance Matrix:**
  - `BM_CTRL_CPU` and `BM_CTRL_HETERO` reject any `MTLStorageModePrivate` buffer with `BM_ERR_ARG` before dispatching work.
  - `BM_CTRL_GPU` and `BM_CTRL_AUTO` accept `MTLStorageModePrivate` buffers and execute wholly on-device.
- **Pre-Encoder Atomicity & Bounds Safety:** Every synchronous and `_encode` function validates 4-byte alignment, 32-bit offset wraparound (`need > UINT32_MAX || off > UINT32_MAX - need`), complete `M x M` output-output and `M x N` output-input alias overlap across all required and optional buffers (before `eff == BM_CTRL_CPU` dispatch), PSO `maxTotalThreadsPerThreadgroup` and `threadExecutionWidth == 32u` requirements, and scratch pool caps (`UINT32_MAX` per buffer, `4 GiB` total) **before** calling `[cb computeCommandEncoder]`.
- **Zero-Callback Scratch Pool & Concurrency:** GPU scratch uses a per-slot `MTLSharedEvent` pool (`encodeSignalEvent` / `signaledValue >= doneSig`) with zero `addCompletedHandler` callbacks, verified under 10 concurrent in-flight command buffers and 4-thread shared-context ThreadSanitizer stress.
- **Adaptive `BM_CTRL_HETERO` Scheduler:** Aligns every GPU/CPU batch partition to 128-byte cacheline-disjoint boundaries across all primary output buffers, calibrates per-shape GPU/CPU throughput EMAs across calls `1..4` with a dominant alone-guard check (at call `3` and every `32` modulo `64`), preserves periodic 64-call recalibration even from `frac <= 0.0` (CPU-only) or `frac >= 1.0` (GPU-only) when `info == NULL`, and honors explicit `bm_gpu_ctrl_set_split` overrides.

---

## M4 Pro Benchmarks

Hardware: Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming roofs, macOS 27.2 `26B123`). Every row passed independent pure-`double` / exact-reference verification (`check=pass`), and all `12/12` `--corrupt ours|base` probes exited with status `1`.

### 1. Default 24-Size Hot & Cold Matrix (`bm vs --cold --reps 3`, 48 Measurements)

Each case races Apple's fastest applicable public APIs (`MPSGraph` `exL1/exL0/L1/L0` with `MTLSharedEvent`, `Accelerate` `cblas_sgemm` / `$NEWLAPACK` / `vForce` on 10-core GCD, and zero-malloc 10-core GCD) and retains the fastest verified baseline per size.

| Case | Size | Winning Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours GB/s | Check |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `ctrl.hetero.riccati.f32` | `256x16x8` | `acc.10c` | 0.560 | 0.624 | 0.90x | 0.645 | 0.717 | 0.90x | 1.79 | `pass` |
| `ctrl.hetero.riccati.f32` | `512x16x8` | `acc.10c` | 1.264 | 1.158 | **1.09x** | 1.251 | 1.172 | **1.07x** | 1.92 | `pass` |
| `ctrl.hetero.riccati.f32` | `1024x16x8` | `acc.10c` | 2.425 | 1.253 | **1.94x** | 2.450 | 1.794 | **1.37x** | 3.56 | `pass` |
| `ctrl.hetero.riccati.f32` | `512x24x8` | `acc.10c` | 2.853 | 2.273 | **1.26x** | 2.452 | 2.337 | **1.05x** | 1.96 | `pass` |
| `ctrl.hetero.lyapunov.f32` | `512x16` | `acc.10c` | 0.473 | 0.123 | **3.84x** | 0.501 | 0.145 | **3.45x** | 12.77 | `pass` |
| `ctrl.hetero.lyapunov.f32` | `1024x16` | `mpsg.l0.ev` | 0.963 | 0.140 | **6.85x** | 0.949 | 0.157 | **6.03x** | 22.40 | `pass` |
| `ctrl.hetero.lyapunov.f32` | `2048x16` | `mpsg.exl0` | 1.882 | 0.228 | **8.27x** | 1.688 | 0.238 | **7.10x** | **27.63** | `pass` |
| `ctrl.hetero.lyapunov.f32` | `1024x24` | `mpsg.exl0` | 0.742 | 0.728 | **1.02x** | 1.050 | 0.731 | **1.44x** | 9.73 | `pass` |
| `ctrl.hetero.mpc_solve.f32` | `64x32x8x4` | `gcd.10c` | 0.700 | 0.629 | **1.11x** | 0.679 | 0.594 | **1.14x** | 0.53 | `pass` |
| `ctrl.hetero.mpc_solve.f32` | `128x32x8x4` | `acc.10c` | 1.258 | 1.117 | **1.13x** | 1.264 | 1.106 | **1.14x** | 0.60 | `pass` |
| `ctrl.hetero.mpc_solve.f32` | `256x32x12x4` | `acc.10c` | 4.040 | 3.342 | **1.21x** | 3.961 | 3.260 | **1.22x** | 0.60 | `pass` |
| `ctrl.hetero.mpc_solve.f32` | `512x32x12x4` | `acc.10c` | 7.896 | 6.012 | **1.31x** | 7.850 | 6.026 | **1.30x** | 0.67 | `pass` |
| `ctrl.hetero.balred.f32` | `128x16x8` | `lap.10c` | 0.508 | 0.513 | 0.99x | 0.515 | 0.810 | 0.64x | 0.53 | `pass` |
| `ctrl.hetero.balred.f32` | `256x16x8` | `lap.10c` | 1.008 | 0.543 | **1.86x** | 0.974 | 0.863 | **1.13x** | 1.00 | `pass` |
| `ctrl.hetero.balred.f32` | `512x16x8` | `lap.10c` | 1.903 | 1.321 | **1.44x** | 1.870 | 1.561 | **1.20x** | 0.82 | `pass` |
| `ctrl.hetero.balred.f32` | `256x24x12` | `lap.10c` | 1.952 | 2.003 | 0.97x | 1.947 | 2.292 | 0.85x | 0.53 | `pass` |
| `ctrl.hetero.zonotope_reach.f32` | `256x32x8x32` | `acc.10c` | 2.050 | 1.398 | **1.47x** | 2.026 | 1.554 | **1.30x** | 7.03 | `pass` |
| `ctrl.hetero.zonotope_reach.f32` | `512x32x8x32` | `acc.10c` | 4.049 | 1.806 | **2.24x** | 4.064 | 1.901 | **2.14x** | 10.88 | `pass` |
| `ctrl.hetero.zonotope_reach.f32` | `1024x32x12x48` | `acc.10c` | 14.431 | 8.019 | **1.80x** | 14.455 | 8.037 | **1.80x** | 10.71 | `pass` |
| `ctrl.hetero.zonotope_reach.f32` | `2048x32x12x48` | `acc.10c` | 28.723 | 16.014 | **1.79x** | 28.800 | 15.863 | **1.82x** | 10.72 | `pass` |
| `ctrl.hetero.mppi.f32` | `16x1024x32x8` | `vforce.10c` | 9.122 | 2.637 | **3.46x** | 9.018 | 2.655 | **3.40x** | 0.014 | `pass` |
| `ctrl.hetero.mppi.f32` | `32x1024x32x8` | `vforce.10c` | 17.697 | 4.291 | **4.12x** | 17.608 | 7.474 | **2.36x** | 0.018 | `pass` |
| `ctrl.hetero.mppi.f32` | `64x1024x32x8` | `vforce.10c` | 31.805 | 7.768 | **4.09x** | 31.512 | 7.892 | **3.99x** | 0.020 | `pass` |
| `ctrl.hetero.mppi.f32` | `32x2048x32x12` | `vforce.10c` | 48.041 | 13.504 | **3.56x** | 48.482 | 13.504 | **3.59x** | 0.009 | `pass` |

> On `ctrl.hetero.riccati.f32`, Apple's `MPSGraph` batched `solveTriangular` / matrix-inverse doubling graph takes `467–1,831 ms` (`611x–1,456x` slower than our `BM_CTRL_HETERO` solver). On `ctrl.hetero.zonotope_reach.f32`, `MPSGraph` exceeds the `6 GiB` cap at `1024x32x12x48` and `2048x32x12x48` (`inf`), while at `256`/`512` it takes `10.1–17.3 ms` (`7.2x–9.6x` slower than ours). On `ctrl.hetero.mppi.f32`, all four default sizes achieve exact bitwise parity (`u_err=0.00e+00`, `cost_rel=0.00e+00`).

### 2. Non-Default 20-Shape Irregular Survey (`seed=170`, `--reps 2`)

All 20 prime/odd irregular shapes across `LD=16`, `LD=24`, `LD=32`, `ctrl_mpc_12`, `ctrl_mpc_sram`, `ctrl_zono_sram_fast`, and `ctrl_mppi_rollout_16` passed verification (`20/20 pass`, `16/20` wins):

| Case | Shape | Winning Base | Base (ms) | Ours (ms) | Ratio | Check |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `ctrl.hetero.riccati.f32` | `137x11x5` | `acc.10c` | 0.351 | 0.384 | 0.92x | `pass` |
| `ctrl.hetero.riccati.f32` | `311x19x7` | `acc.10c` | 1.793 | 1.680 | **1.07x** | `pass` |
| `ctrl.hetero.riccati.f32` | `419x27x9` | `acc.10c` | 2.336 | 2.729 | 0.86x | `pass` |
| `ctrl.hetero.riccati.f32` | `613x15x6` | `acc.10c` | 1.888 | 1.278 | **1.48x** | `pass` |
| `ctrl.hetero.lyapunov.f32` | `353x13` | `acc.10c` | 0.249 | 0.196 | **1.27x** | `pass` |
| `ctrl.hetero.lyapunov.f32` | `773x19` | `mpsg.exl0` | 0.851 | 0.357 | **2.38x** | `pass` |
| `ctrl.hetero.lyapunov.f32` | `1217x29` | `mpsg.l1.ev` | 1.319 | 0.871 | **1.51x** | `pass` |
| `ctrl.hetero.mpc_solve.f32` | `73x25x7x3` | `gcd.10c` | 0.531 | 0.515 | **1.03x** | `pass` |
| `ctrl.hetero.mpc_solve.f32` | `149x41x11x4` | `gcd.10c` | 2.981 | 2.628 | **1.13x** | `pass` |
| `ctrl.hetero.mpc_solve.f32` | `227x29x15x5` | `gcd.10c` | 6.011 | 4.800 | **1.25x** | `pass` |
| `ctrl.hetero.balred.f32` | `113x13x5` | `lap.10c` | 0.336 | 0.268 | **1.25x** | `pass` |
| `ctrl.hetero.balred.f32` | `197x19x9` | `lap.10c` | 1.196 | 1.193 | **1.00x** | `pass` |
| `ctrl.hetero.balred.f32` | `211x27x11` | `lap.10c` | 1.982 | 2.652 | 0.75x | `pass` |
| `ctrl.hetero.zonotope_reach.f32` | `191x23x7x25` | `acc.10c` | 0.695 | 0.735 | 0.95x | `pass` |
| `ctrl.hetero.zonotope_reach.f32` | `431x37x11x41` | `acc.10c` | 6.669 | 2.926 | **2.28x** | `pass` |
| `ctrl.hetero.zonotope_reach.f32` | `677x19x15x53` | `acc.10c` | 8.557 | 5.161 | **1.66x** | `pass` |
| `ctrl.hetero.zonotope_reach.f32` | `881x27x9x37` | `acc.10c` | 8.276 | 3.678 | **2.25x** | `pass` |
| `ctrl.hetero.mppi.f32` | `19x769x25x7` | `vforce.10c` | 5.316 | 1.814 | **2.93x** | `pass` |
| `ctrl.hetero.mppi.f32` | `29x1333x29x11` | `vforce.10c` | 22.753 | 6.938 | **3.28x** | `pass` |
| `ctrl.hetero.mppi.f32` | `23x1543x19x15` | `vforce.10c` | 25.042 | 7.067 | **3.54x** | `pass` |

### 3. Sustained `6 x 30s` Whole-Machine Thermal Holds

Continuous back-to-back `BM_CTRL_HETERO` execution (`info = NULL`) at each operator's largest default size (`102,622` total batched solves, **`0` errors**):

| Operator | Size | Calls (30s) | Initial 5s (calls/s) | Final 5s (calls/s) | Retention | Median (ms) | p95 (ms) | Errors |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctrl.hetero.riccati.f32` | `512x24x8` | 13,974 | 480.3 | 458.7 | 95.5% | 2.204 | 2.230 | 0 |
| `ctrl.hetero.lyapunov.f32` | `2048x16` | 65,460 | 2,699.4 | 2,067.5 | 76.6% | 0.481 | 0.560 | 0 |
| `ctrl.hetero.mpc_solve.f32` | `512x32x12x4` | 10,351 | 351.6 | 342.9 | 97.5% | 2.746 | 2.886 | 0 |
| `ctrl.hetero.balred.f32` | `256x24x12` | 7,280 | 238.0 | 244.0 | 102.5% | 4.565 | 4.639 | 0 |
| `ctrl.hetero.zonotope_reach.f32` | `2048x32x12x48` | 3,360 | 117.3 | 109.9 | 93.7% | 9.000 | 9.376 | 0 |
| `ctrl.hetero.mppi.f32` | `32x2048x32x12` | 2,197 | 72.4 | 73.3 | 101.3% | 13.460 | 14.139 | 0 |
