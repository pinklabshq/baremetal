# Baremetal Numerical Optimization, Kalman Filtering & Quadratic Programming (`opt`)

Pure C11, Objective-C, and Metal numerical optimization, state-space filtering, and convex quadratic programming engine for Apple M4 Pro (`Mac16,7`: 10 P-cores + 4 E-cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU and `247 GB/s` GPU streaming references, macOS 27.2 `26B123`). `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, or `LAPACK` symbols.

Public C11 header: `include/baremetal/opt.h` (clean under `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers). Implementations: `src/cpu_opt.c` and `src/gpu_opt.m`. Tests: `tests/test_opt.m`. Benchmarks: `tools/bm/vs_opt.m`.

## Architecture

### 1. Single-CB Batched Convex Quadratic Programming (`bm_{cpu,gpu}_opt_qp_admm`, + `_encode`)

Solves `min 0.5 x^T P x + q^T x` subject to `l <= A x <= u` and optional box bounds `lb <= x <= ub` for batched QPs `[B, n, n]` and single large dense QPs (`n <= 4096`) via operator-splitting ADMM with over-relaxation (`alpha in (1.0, 1.8)`), scale-invariant default penalty (`rho = clamp((tr(P) / n) / max(||A||_F^2 / m, 0.05), 0.1, 1000.0)`), optional adaptive `rho` rebalancing, and exact primal/dual/complementarity KKT residual checks.

- **CPU (`src/cpu_opt.c`, FP32 & FP64):** Pre-factors `M = P + sigma I + rho A^T A` once via blocked Cholesky (`chol_syrk_sub_f64_sme` Dual-SME2 FP64 trailing SYRK for large `n`, L1-tiled NEON packed Cholesky for batched QPs) and dispatches batches over the persistent 10-core pool with zero per-iteration synchronization.
- **Metal GPU (`src/gpu_opt.m`, `MTLMathModeSafe`, FP32):** Executes factorization and all ADMM iterations inside **one Metal command buffer** with zero host synchronization per iteration:
  - `qp_admm_reg32` (`n <= 32, 0 < m <= 64`, 128 threads / 4 simdgroups, `5.3 KiB` TG RAM): holds each problem's `A` matrix persistently in registers (`16` floats/thread), eliminating DRAM re-reads of `A` inside the ADMM loop, with 4-simdgroup split `sW0` reduction.
  - `qp_admm_reg64` (`32 < n <= 64, 0 < m <= 128`, 256 threads / 8 simdgroups, `10.75 KiB` TG RAM): holds `A` persistently in registers (`16` `float2`s/thread) with cross-simdgroup barrier-synchronized packed Cholesky (`sVec[0]` pivot broadcast) and zero DRAM traffic during ADMM iterations.
  - `qp_admm_sg32` (`n <= 32`, `m == 0` or `m > 64`, 32 threads / 1 simdgroup), `qp_admm_sg64` (`32 < n <= 64`, general `m > 128` fallback, 64 threads / 2 simdgroups), and `qp_admm_tg128` (`64 < n <= 4096`, 128 threads / 4 simdgroups, using explicit `M^{-1}` for `n <= 256` and L2-resident Cholesky triangular solves for `n > 256`).
- **Whole-machine `BM_OPT_HETERO`:** Zero-merge 128-byte cache-line-disjoint batch partition across the 20-core Metal GPU and 10-core CPU (`cacheline_step_u64` + aligned `[min_g, max_g]` clamping, shape-key-aware `cal_wait` on calls `0..5`), sustaining **`95.7%–98.9%`** of additive single-device throughput (`2.11–2.18×` fastest Apple baseline on `64×128`).

### 2. Batched Kalman Filter & RTS Smoother (`bm_{cpu,gpu}_opt_kalman_{filter,smooth}`, + `_encode`)

Runs `B` independent discrete-time state-space trajectories of length `T` (`state_dim = n`, `meas_dim = m`, `ctrl_dim = p`, optional Joseph-form covariance update `P = (I - K H) P (I - K H)^T + K R K^T` guaranteeing symmetric positive semi-definiteness, log-likelihood accumulation, and backward Rauch-Tung-Striebel smoothing).

- **Metal GPU (`src/gpu_opt.m`, `MTLMathModeSafe`, FP32):** Holds `F, H, Q, R, x, P, S` in registers and threadgroup memory for the entire `T`-step trajectory inside **one Metal command buffer**, eliminating 100% of intermediate per-timestep DRAM traffic (`120–456×` faster than `MPSGraph` step-by-step graphs and up to `14.5×` faster than 10-core `Accelerate`!):
  - `kalman_filter_tg16_m8` (`n <= 16, m <= 8`, `p == 0`, 32 threads / 1 simdgroup per trajectory) using `simdgroup_float8x8` hardware MMA tiles for `F P F^T`, `P H^T`, `H P H^T`, and Joseph updates.
  - `kalman_filter_tg32_m16` (`16 < n <= 32, m <= 16`, `p == 0`, 128 threads / 4 simdgroups) with coalesced `Q` addition before symmetrization and 4-simdgroup hardware MMA Kalman gain `K = (P H^T U^T) U` where SG0 computes `U = L^{-1}` in-place, removing serial triangular solves.
  - `kalman_gen` (general `n <= 64, m <= 32, p <= 32` filter and backward RTS smoother, 64 threads / 2 simdgroups per trajectory).
- **Whole-machine `BM_OPT_HETERO`:** 128-byte cache-line-disjoint batch split across GPU + 10-core NEON CPU (`1.91–11.34×` fastest Apple baseline, using `1.9–10.4×` less CPU time).

### 3. Multi-RHS Non-Negative Least Squares (`bm_{cpu,gpu}_opt_nnls`, + `_encode`)

Solves `min_{x >= 0} 0.5 ||A x - b||_2^2` for single and multi-RHS `[M, N, K]` problems with exact KKT verification (`x_i >= 0`, `g_i >= -tol`, `|x_i g_i| <= tol`).

- **CPU (`src/cpu_opt.c`, FP64 & FP32):** Computes `G = A^T A` and `C = A^T B` via a single-pass shared-pack Dual-SME2 `FMOPA.D` / `FMOPA.S` kernel (`syrk_atb_f64_worker` / `syrk_atb_f32_worker`, `0` SVE outside streaming mode), then solves all `K` right-hand sides in parallel across 10 P-cores via Block Principal Pivoting (BPP) with cached packed Cholesky factorization on passive sets, Murty single-index tie-breaking, and adaptive-restart FISTA fallback on degenerate steps.
- **Metal GPU (`src/gpu_opt.m`, FP32):** Single-CB precomputed Gram (`simdgroup_float8x8`) + Nesterov-accelerated projected gradient with adaptive gradient restart and exact KKT convergence check.

### 4. Box-Constrained L-BFGS-B (`bm_{cpu,gpu}_opt_lbfgsb`, + `_encode`)

Solves `min_{lb <= x <= ub} f(x)` for built-in fused objectives (Ridge, Huber, Logistic, Softplus `[N, D]`, plus quadratic and Rosenbrock) using generalized Cauchy point, limited-memory two-loop recursion (`m = 5..20`), and projected Armijo backtracking line search.

- **Metal GPU (`src/gpu_opt.m`, FP32):** Single-CB fused objective+gradient (`lbfgsb_og_d256` with `float4` coalesced loads for `D % 4 == 0` and scalar fallback for odd `D`, register-resident `D <= 256` two-loop recursion inside `lbfgsb_step`, fused `tg_sum4_256` multi-scalar reduction) plus per-handle shape-key-aware `lbfgsb_slot_hint` predicting the exact inner-slot budget to eliminate wasted post-convergence dispatches. Sustains **`225.8 GB/s`** (`98.6%` of `229 GB/s` STREAM) in `bm vs` and **`227.6 -> 225.3 GB/s`** (`98.9%` kept) over a 30-second thermal hold.

### Safety & Resource Hygiene

- **Composable `_encode` APIs:** Per-slot `MTLSharedEvent` scratch pool (`doneEvent` / `doneSig`, zero `[cb addCompletedHandler:...]`), verified `0` TSan races under 4 concurrent GPU/HETERO callers. Every spin-wait checks `cb.status == MTLCommandBufferStatusError`.
- **Private buffers (`MTLStorageModePrivate`):** Rejected with `BM_ERR_ARG` on every active buffer slot under `BM_OPT_CPU` and `BM_OPT_HETERO`; supported cleanly on every slot under `BM_OPT_GPU`, `BM_OPT_AUTO` (routes to GPU), and all `bm_gpu_opt_*_encode` APIs.
- **Host caches & bounds:** CPU scratch pool capped `<= 32 MiB` with `__attribute__((destructor))` cleanup; GPU PSO init rolls back cleanly on partial failure; every dynamic threadgroup size clamps against `pso.maxTotalThreadsPerThreadgroup`; multi-grid scratch buffers allocate `max(grid_a, grid_b)`.

## Head-to-Head `bm vs` Benchmarks (M4 Pro, `--reps 15 --cold`)

Every case pre-builds all baremetal and Apple plans strictly outside timing, races Apple's fastest verified `Accelerate` (`$NEWLAPACK`, `cblas`, `vDSP`, `vForce`) and `MPSGraph` (`L1/L0/exL1/exL0 + .ev` symmetric `MTLSharedEvent` spin-wait) candidates, verifies 100% of outputs on both sides against pure-`double` KKT / state references (`check=pass`), and fails (`rc=1`) on `12/12` `--corrupt ours|base` probes.

| Case | Size | Fastest Apple Base | Base Hot | Ours Hot | Hot Ratio | Cold Ratio | CPU Time (Base / Ours) | Accuracy (`ours`) |
|---|---|---|---|---|---|---|---|---|
| `gpu.opt.kalman.f32` | `256x16x8x128` | `accel.cblas` | `11.05 ms` | `1.76 ms` | **`6.28×`** | **`5.95×`** | `101.4 / 1.81 ms` (`56×` less) | `max_x=2.64e-7`, `max_P=8.57e-7` |
| `gpu.opt.kalman.f32` | `1024x16x8x128` | `accel.vdsp` | `40.74 ms` | `5.13 ms` | **`7.94×`** | **`8.70×`** | `386.1 / 5.19 ms` (`74×` less) | `max_x=3.17e-7`, `max_P=8.57e-7` |
| `gpu.opt.kalman.f32` | `2048x16x8x256` | `accel.vdsp` | `164.08 ms` | `17.60 ms` | **`9.32×`** | **`9.37×`** | `1550.8 / 17.68 ms` (`88×` less) | `max_x=3.40e-7`, `max_P=8.57e-7` |
| `gpu.opt.kalman.f32` | `1024x32x16x128` | `accel.cblas` | `82.31 ms` | `46.38 ms` | **`1.77×`** | **`1.69×`** | `762.8 / 46.68 ms` (`16×` less) | `max_x=4.47e-7`, `max_P=1.21e-6` |
| `opt.hetero.kalman.f32` | `1024x16x8x256` | `accel.cblas` | `89.18 ms` | `10.01 ms` | **`8.91×`** | **`8.89×`** | `830.3 / 93.82 ms` (`8.9×` less) | `max_x=3.34e-7`, `max_P=8.57e-7` |
| `opt.hetero.kalman.f32` | `4096x16x8x256` | `accel.cblas` | `356.75 ms` | `31.47 ms` | **`11.34×`** | **`9.84×`** | `3233.9 / 311.2 ms` (`10.4×` less) | `max_x=3.40e-7`, `max_P=1.13e-6` |
| `opt.hetero.kalman.f32` | `2048x32x16x128` | `accel.cblas` | `160.88 ms` | `76.38 ms` | **`2.11×`** | **`2.11×`** | `1508.4 / 760.8 ms` (`2.0×` less) | `max_x=4.47e-7`, `max_P=1.42e-6` |
| `opt.hetero.kalman.f32` | `4096x32x16x128` | `accel.vdsp` | `301.43 ms` | `157.42 ms` | **`1.91×`** | **`2.04×`** | `2949.5 / 1556.7 ms` (`1.9×` less) | `max_x=4.47e-7`, `max_P=1.43e-6` |
| `gpu.opt.qp.f32` | `256x32x64` | `accel.spotrs` | `1.05 ms` | `0.87 ms` | **`1.20×`** | **`1.09×`** | `9.12 / 0.92 ms` (`9.9×` less) | `p=1.22e-4 d=1.90e-4 c=4.14e-4` |
| `gpu.opt.qp.f32` | `1024x32x64` | `accel.spotrs` | `4.95 ms` | `2.80 ms` | **`1.77×`** | **`1.36×`** | `37.72 / 2.87 ms` (`13.2×` less) | `p=1.56e-4 d=2.07e-4 c=6.10e-4` |
| `gpu.opt.qp.f32` | `1024x64x128` | `accel.spotrs` | `18.22 ms` | `14.17 ms` | **`1.29×`** | **`1.31×`** | `173.8 / 14.42 ms` (`12.0×` less) | `p=1.75e-4 d=2.02e-4 c=3.82e-4` |
| `gpu.opt.qp.f32` | `2048x64x128` | `accel.spotrs` | `35.76 ms` | `27.53 ms` | **`1.30×`** | **`1.31×`** | `350.1 / 27.94 ms` (`12.5×` less) | `p=1.75e-4 d=2.02e-4 c=3.82e-4` |
| `opt.hetero.qp.f32` | `1024x64x128` | `accel.spotrs` | `18.28 ms` | `8.55 ms` | **`2.14×`** | **`2.14×`** | `174.3 / 85.58 ms` (`2.0×` less) | `p=1.75e-4 d=2.02e-4 c=3.82e-4` |
| `opt.hetero.qp.f32` | `2048x64x128` | `accel.spotrs` | `35.79 ms` | `16.94 ms` | **`2.11×`** | **`2.13×`** | `350.1 / 160.6 ms` (`2.2×` less) | `p=1.75e-4 d=2.02e-4 c=3.82e-4` |
| `opt.hetero.qp.f32` | `4096x64x128` | `accel.spotrs` | `71.63 ms` | `32.92 ms` | **`2.18×`** | **`2.17×`** | `702.0 / 326.5 ms` (`2.1×` less) | `p=1.75e-4 d=2.09e-4 c=4.50e-4` |
| `opt.hetero.qp.f32` | `1024x128x256` | `accel.strsv` | `50.79 ms` | `39.36 ms` | **`1.29×`** | **`1.29×`** | `388.5 / 382.0 ms` (`1.0×`) | `p=1.52e-4 d=2.06e-4 c=4.61e-4` |
| `cpu.opt.nnls.f64` | `512x128x16` | `accel.bpp.potrf` | `0.326 ms` | `0.184 ms` | **`1.77×`** | **`1.58×`** | `1.48 / 1.77 ms` | `p=0 d=1.81e-15 c=1.81e-15` |
| `cpu.opt.nnls.f64` | `1024x256x32` | `accel.bpp.potrf` | `1.95 ms` | `1.31 ms` | **`1.49×`** | **`1.51×`** | `11.86 / 11.81 ms` | `p=0 d=2.16e-15 c=2.55e-15` |
| `cpu.opt.nnls.f64` | `2048x512x32` | `accel.bpp.potrf` | `8.92 ms` | `6.78 ms` | **`1.31×`** | **`1.26×`** | `50.13 / 56.86 ms` | `p=0 d=2.83e-15 c=3.77e-15` |
| `cpu.opt.nnls.f64` | `4096x512x16` | `accel.bpp.potrf` | `6.03 ms` | `4.57 ms` | **`1.32×`** | **`1.33×`** | `25.53 / 36.38 ms` | `p=0 d=3.74e-15 c=3.71e-15` |
| `gpu.opt.lbfgsb.f32` | `16384x128` | `accel.vforce.gcd` | `0.208 ms` | `0.361 ms` | `0.58×` | `0.84×` | `0.88 / 0.44 ms` (`2.0×` less) | `pg=7.51e-8 df=1.40e-12` (`70.2 GB/s`; `8 MiB` in P-core L2) |
| `gpu.opt.lbfgsb.f32` | `65536x128` | `accel.vforce.gcd` | `0.861 ms` | `0.610 ms` | **`1.41×`** | **`1.48×`** | `4.58 / 0.72 ms` (`6.4×` less) | `pg=4.79e-8 df=7.80e-13` (`166.3 GB/s`) |
| `gpu.opt.lbfgsb.f32` | `65536x256` | `accel.vforce.gcd` | `1.824 ms` | `1.013 ms` | **`1.80×`** | **`1.45×`** | `13.42 / 1.20 ms` (`11.2×` less) | `pg=3.28e-8 df=6.92e-13` (`199.7 GB/s`) |
| `gpu.opt.lbfgsb.f32` | `131072x256` | `accel.vforce.gcd` | `3.607 ms` | `1.835 ms` | **`1.97×`** | **`1.98×`** | `28.27 / 1.97 ms` (`14.4×` less) | `pg=3.43e-8 df=7.53e-13` (`220.4 GB/s`, `96.2%` of `229`) |

**23/24 hot wins** and **23/24 cold wins** across all 6 cases (`100% check=pass`). The lone exception is `gpu.opt.lbfgsb.f32` at `16384x128` (`8 MiB` design matrix), which stays hot inside M4 Pro's `16 MiB` P-core L2 cache where 10-core `accel.vforce.gcd` avoids Metal command-buffer launch latency (`0.208 ms` vs `0.361 ms` hot, `0.222 ms` vs `0.265 ms` cold; `bm_gpu_opt_lbfgsb` still beats `MPSGraph` by `2.0–2.4×` and single-threaded `accel.vforce`). Once `X` spills L2 (`32–128 MiB`), single-pass GPU fusion reads `X` once instead of twice (`cblas_sgemv(NoTrans)` + `cblas_sgemv(Trans)`), winning **`1.41–1.97×`** hot and **`1.45–1.98×`** cold while using `6.4–14.4×` less CPU time. On macOS 27.2, `MPSGraph` step-by-step Kalman filtering takes `2.57–21.16 s` (`456–2000×` slower than our threadgroup-resident kernel) and `MPSGraph` batched ADMM QP takes `107–1519 ms` (`55–150×` slower than our register-resident kernel); Apple's 10-core `Accelerate` baselines win every Kalman/QP candidate race and are beaten across all 16 shapes.

## Dual-SME2 FP64 NNLS Thread Scaling & Whole-Machine Shootouts

### FP64 Multi-RHS NNLS Scaling (`2048x512x32`, median of 7 runs)

| Threads | Median Latency | Speedup vs 1T |
|---|---|---|
| 1 | `38.325 ms` | `1.00×` |
| 2 | `22.092 ms` | `1.73×` |
| 4 | `12.437 ms` | `3.08×` |
| 6 | `9.251 ms` | `4.14×` |
| 8 | `7.879 ms` | `4.86×` |
| 10 | `6.903 ms` | **`5.55×`** |

### CPU vs GPU vs `BM_OPT_HETERO` Shootouts (median of 5 runs after calibration)

| Workload | Shape | CPU (`BM_OPT_CPU`) | GPU (`BM_OPT_GPU`) | Whole-Machine (`BM_OPT_HETERO`) | Hetero vs GPU | Hetero vs CPU |
|---|---|---|---|---|---|---|
| Kalman FP32 | `1024x16x8x256` | `77.72 ms` | `10.19 ms` | **`10.04 ms`** | `1.02×` | `7.74×` |
| Kalman FP32 | `4096x16x8x256` | `316.44 ms` | `34.35 ms` | **`32.62 ms`** | `1.05×` | `9.70×` |
| Kalman FP32 | `2048x32x16x128` | `438.88 ms` | `89.49 ms` | **`79.67 ms`** | `1.12×` | `5.51×` |
| Kalman FP32 | `4096x32x16x128` | `874.77 ms` | `176.33 ms` | **`155.62 ms`** | `1.13×` | `5.62×` |
| ADMM QP FP32 | `1024x64x128` | `21.18 ms` | `14.11 ms` | **`8.70 ms`** | **`1.62×`** | `2.43×` |
| ADMM QP FP32 | `2048x64x128` | `42.34 ms` | `27.54 ms` | **`16.88 ms`** | **`1.63×`** | `2.51×` |
| ADMM QP FP32 | `4096x64x128` | `84.51 ms` | `54.09 ms` | **`34.30 ms`** | **`1.58×`** | `2.46×` |
| ADMM QP FP32 | `1024x128x256` | `83.87 ms` | `70.36 ms` | **`40.05 ms`** | **`1.76×`** | `2.09×` |

## 20-Shape `seed=105` Random Survey (`--reps 5`)

Twenty distinct prime/odd/non-power-of-two shapes drawn deterministically with `random.Random(105)` across all 6 cases (L-BFGS-B rows 18–20 captured against `MPSGraph` and single-threaded `Accelerate` prior to adding 10-core `accel.vforce.gcd`): **`20/20 check=pass`**, **`19/20` wins**, geomean **`2.097×`**, median **`1.919×`** (`0.936×–14.503×`).

| # | Case | Shape | Fastest Base | Base | Ours | Ratio | Check |
|---|---|---|---|---|---|---|---|
| 1 | `gpu.opt.kalman.f32` | `1021x15x7x211` | `accel.cblas` | `104.84 ms` | `7.23 ms` | **`14.50×`** | `pass` |
| 2 | `gpu.opt.kalman.f32` | `193x8x4x131` | `accel.cblas` | `1.83 ms` | `0.86 ms` | **`2.13×`** | `pass` |
| 3 | `gpu.opt.kalman.f32` | `1021x32x16x211` | `accel.vdsp` | `136.99 ms` | `76.28 ms` | **`1.80×`** | `pass` |
| 4 | `gpu.opt.kalman.f32` | `509x15x7x97` | `accel.vdsp` | `23.80 ms` | `2.22 ms` | **`10.73×`** | `pass` |
| 5 | `opt.hetero.kalman.f32` | `2503x20x10x131` | `accel.vdsp` | `217.22 ms` | `50.92 ms` | **`4.27×`** | `pass` |
| 6 | `opt.hetero.kalman.f32` | `1277x32x16x179` | `accel.vdsp` | `149.22 ms` | `71.47 ms` | **`2.09×`** | `pass` |
| 7 | `opt.hetero.kalman.f32` | `1789x32x16x223` | `accel.cblas` | `258.73 ms` | `116.93 ms` | **`2.21×`** | `pass` |
| 8 | `gpu.opt.qp.f32` | `887x32x64` | `accel.spotrs` | `3.32 ms` | `2.41 ms` | **`1.38×`** | `pass` |
| 9 | `gpu.opt.qp.f32` | `389x53x109` | `accel.spotrs` | `5.97 ms` | `4.74 ms` | **`1.26×`** | `pass` |
| 10 | `gpu.opt.qp.f32` | `389x48x96` | `accel.spotrs` | `5.48 ms` | `4.11 ms` | **`1.33×`** | `pass` |
| 11 | `gpu.opt.qp.f32` | `641x64x128` | `accel.spotrs` | `11.52 ms` | `9.02 ms` | **`1.28×`** | `pass` |
| 12 | `opt.hetero.qp.f32` | `1789x32x64` | `accel.spotrs` | `6.49 ms` | `3.39 ms` | **`1.91×`** | `pass` |
| 13 | `opt.hetero.qp.f32` | `1789x96x192` | `accel.strsv` | `71.17 ms` | `36.99 ms` | **`1.92×`** | `pass` |
| 14 | `opt.hetero.qp.f32` | `769x64x128` | `accel.spotrs` | `13.75 ms` | `6.62 ms` | **`2.08×`** | `pass` |
| 15 | `cpu.opt.nnls.f64` | `2111x193x29` | `accel.bpp.potrf` | `1.09 ms` | `0.74 ms` | **`1.46×`** | `pass` |
| 16 | `cpu.opt.nnls.f64` | `2801x449x29` | `accel.bpp.potrf` | `5.58 ms` | `4.93 ms` | **`1.13×`** | `pass` |
| 17 | `cpu.opt.nnls.f64` | `1489x449x11` | `accel.bpp.potrf` | `3.09 ms` | `2.48 ms` | **`1.25×`** | `pass` |
| 18 | `gpu.opt.lbfgsb.f32` | `110017x193` | `mpsg.man.exL0.ev` | `2.45 ms` | `2.62 ms` | `0.94×` | `pass` |
| 19 | `gpu.opt.lbfgsb.f32` | `55001x160` | `mpsg.man.exL0` | `1.48 ms` | `0.62 ms` | **`2.38×`** | `pass` |
| 20 | `gpu.opt.lbfgsb.f32` | `55001x224` | `mpsg.man.exL0.ev` | `1.86 ms` | `0.84 ms` | **`2.22×`** | `pass` |

Note on `#18 (110017x193)`: when `D % 4 != 0`, `lbfgsb_og_d256` falls back from `float4` loads to scalar `float` loads (`97.8 GB/s` vs `171.7–225.8 GB/s` for multiples of 4), while `mpsg.man.L1` on the same odd shape degrades to `542.9 ms` (`207×` slower than ours; `mpsg.man.exL0.ev` takes `2.45 ms`).

## 30-Second Sustained Thermal Holds

Mean per-call latency in the first 5 seconds vs final 5 seconds of continuous 30-second loops:

| Workload | Shape | Calls | First 5s Mean | Final 5s Mean | Throughput Kept |
|---|---|---|---|---|---|
| `opt.hetero.kalman.f32` | `4096x16x8x256` | `823` | `34.925 ms` | `37.200 ms` | **`93.9%`** |
| `opt.hetero.qp.f32` | `2048x64x128` | `1,560` | `18.568 ms` | `20.199 ms` | **`91.9%`** |
| `cpu.opt.nnls.f64` | `2048x512x32` | `4,508` | `6.858 ms` | `6.635 ms` | **`103.4%`** |
| `gpu.opt.lbfgsb.f32` | `131072x256` | `16,724` | `1.776 ms` (`227.6 GB/s`) | `1.795 ms` (`225.3 GB/s`) | **`98.9%`** |

## Verification

- `test_opt` & `opt_hw` pass across Release, Debug, ASan+UBSan (`halt_on_error=1`), and TSan (`halt_on_error=1`, `0` races) with `0` warnings under `-Wall -Wextra -Werror`.
- `sh tests/check_streaming.sh build/libbaremetal.dylib build/bm build/tests/test_opt`: `0` SVE instructions outside streaming mode.
- `otool -L build/libbaremetal.dylib`: zero Apple compute frameworks.
- `12/12` `--corrupt ours|base` probes across all 6 `bm vs` cases exit `1`.
