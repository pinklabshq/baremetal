# Whole-Machine Baremetal Clustering & Statistical ML (`cluster`)

`baremetal` provides a 100% Apple-compute-free clustering and statistical machine learning engine in `include/baremetal/cluster.h`, implemented across Dual-SME2 + 10-core ARM64 NEON CPU (`src/cpu_cluster.c`), runtime-compiled Metal GPU (`src/gpu_cluster.m`, compiled strictly under `MTLMathModeSafe`), and unified-memory whole-machine heterogeneous execution (`BM_CLUSTER_HETERO`).

All measurements below were taken on an **Apple M4 Pro (`Mac16,7`)**: 10 P-cores + 4 E-cores (Dual-SME2), 20-core G16 Metal GPU, **24 GiB** LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references), macOS 27.2 (`26B123`).

## Algorithms & Numerical Guarantees

1. **Zero-Materialization Fused K-Means Assignment & Multi-Step Lloyd's EM** (`bm_{cpu,gpu}_cluster_kmeans_assign`, `bm_{cpu,gpu}_cluster_kmeans_fit`, plus single-command-buffer `_encode` variants)
   - Computes exact Euclidean squared-distance assignments (`labels[i] = argmin_k ||x_i - c_k||_2^2`) with deterministic lowest-index tie-breaking and exact `float64` inertia (`sum_i ||x_i - c_{labels[i]}||_2^2`) in `FP32` (CPU, GPU, HETERO) and `FP64` (Dual-SME2 CPU).
   - **Zero `[N, K]` distance matrix allocation:** fuses `||x||^2 + ||c||^2 - 2 x . c` directly inside `simdgroup_float8x8` (GPU) and SME2 `FMOPA` (CPU) register tiles, updating running `(min_dist, best_k)` online.
   - **Cancellation-safe exact refinement:** tracks an analytic error interval `(best_k, k1, lb2)` around the quadratic expansion; any sample whose interval overlaps (including large-offset `1e5 + O(1)` inputs or near-ties) automatically falls back to direct `sum_d (x - c)^2` (`km_refine_direct_f32` via GPU indirect dispatch; `cl_km_direct_row_{f32,f64}` on CPU).
   - **Deterministic empty-cluster recovery:** empty clusters are re-seeded in ascending cluster index from distinct farthest-point samples (`argmax_i min_dist_sq[i]`, lowest index on ties), with a final assignment pass whenever centroids move so `labels`, `min_dist_sq`, and `info->inertia` strictly match `c_out`.
   - **Zero-atomic GPU M-step:** 2D-tiled partitioned accumulation (`km_accum_part_f32` with threadgroup count histograms for `K <= 1024`) followed by Knuth `TwoSum` compensated partition reduction (`km_mstep_reduce_f32`), running full multi-step Lloyd's EM in **one command buffer**.

2. **Deterministic K-Means++ Initialization** (`bm_{cpu,gpu}_cluster_kmeans_pp`)
   - Seeded and greedy (`n_local_trials = 1..64`) `D^2`-weighted center selection driven by built-in Philox-4x32-10 (zero `rand()` calls).
   - Maintains running `min_dist_sq[0..N-1]` across selections in `O(N * D)` work per chosen center instead of `O(N * K * D)`.

3. **Zero-Materialization Fused Diagonal Gaussian Mixture Model EM** (`bm_{cpu,gpu}_cluster_gmm_em`, plus `_encode`)
   - Fuses diagonal E-step (`log p(x_i | k)` + LogSumExp + softmax) and M-step sufficient statistics (`N_k`, first moment, second moment) without ever materializing an `[N, K]` responsibility buffer or `[N, K, D]` intermediate.
   - Mean-shifts coordinates around the global weighted mean `mu_g` (`x' = x - mu_g`) and automatically switches to exact direct distance evaluation (`gmm_em_direct_f32` via indirect dispatch; `cl_gmm_f32_direct_block` and `cl_gmm_f64_worker` on CPU) whenever component separation risks quadratic cancellation, enforcing exact variance flooring (`reg_covar >= 1e-6`).
   - On Metal GPU, 256-thread (`8`-simdgroup) kernels (`gmm_em_fused_64_f32` for `K <= 64`, `gmm_em_fused_128_f32` for `65 <= K <= 128`) keep both first- and second-moment `simdgroup_float8x8` accumulators **100% persistent in registers** across the entire sample partition when `D <= 64`, eliminating per-slab DRAM read-modify-write traffic and reading `X` once for both moments.

4. **Single-Pass Fused L2 Binary Logistic Regression & L-BFGS Solver** (`bm_{cpu,gpu}_cluster_logreg_grad`, `bm_{cpu,gpu}_cluster_logreg_fit`, plus `_encode`)
   - Computes overflow-free softplus binary cross-entropy loss (`max(z, 0) + log1p(exp(-|z|)) - y * z + 0.5 * lambda * ||w||^2`) and analytic gradient (`(1/N) X^T (sigmoid(X w + b) - y) + lambda * w`).
   - For `D <= 512` (`D % 4 == 0`), `lr_fused_f4_256` and `lr_fused_f4_512` hold `w` and partial `grad_w` strictly in registers and threadgroup memory, computing both forward logits `z = X w + b` and backward gradient `X^T (p - y)` in **one single DRAM read of `X`** (`226–232 GB/s` sustained = `91–94%` of the `247 GB/s` GPU streaming ceiling).
   - `bm_{cpu,gpu}_cluster_logreg_fit` drives two-loop L-BFGS (`lbfgs_m = 1..32`) with Armijo backtracking line search.

5. **Whole-Machine Unified-Memory Execution (`BM_CLUSTER_HETERO`) & Composable Safety**
   - Splits samples `[0, g_n)` on Metal GPU and `[g_n, N)` on Dual-SME2 / 10-core NEON CPU over `MTLStorageModeShared` buffers with strict 128-byte cache-line disjointness (`cacheline_step_u64` + `lcm_u64` alignment) so GPU and CPU never share a cache line on writable outputs.
   - Merges only tiny `O(K * D)` / `O(D)` sufficient statistics in `float64` on the host. Adaptive split calibration uses GPU hardware timestamps on calls `0..3`, then switches to zero-syscall `MTLSharedEvent` spin waits in steady state (`info == NULL`) with `cb.status == MTLCommandBufferStatusError` checked after every wait.
   - Composable `bm_gpu_cluster_*_encode` APIs use a per-slot `MTLSharedEvent` scratch pool (`BmClusterScratchPool`) with zero completion handlers and support both `MTLStorageModePrivate` and `MTLStorageModeShared` buffers with 4-byte-aligned non-zero offsets. `BM_CLUSTER_CPU` and `BM_CLUSTER_HETERO` strictly reject `MTLStorageModePrivate` on every active buffer slot with `BM_ERR_ARG`.

## Head-to-Head `bm vs` Results vs Apple `MPSGraph` & `Accelerate`

All 6 cases pre-build every Apple `MPSGraph` (`L1`, `L0`, `exL1`, `exL0`, plus symmetric `MTLSharedEvent` `.ev` spin-wait) and `Accelerate` (`cblas_sgemm` / `cblas_dgemm` / `cblas_sgemv` + `vDSP` + `vForce`, both single-call and 10-core GCD / L2-chunked) plan and scratch buffer strictly outside timing, verify 100% of outputs against pure `double` (`bound=acc_f32` / `bound=acc_f64`), and verify `12/12` `--corrupt ours|base` fault-injection exits (`rc=1`).

Measured via `bm vs <cases> --reps 15 --cold`:

| Case | Shape | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `gpu.cluster.kmeans_assign.f32` | `65536x256x128` | `mpsg.L1` / `mpsg.exL1` | 2.892 | 1.037 | **2.79x** | 2.866 | 1.055 | **2.72x** | pass |
| `gpu.cluster.kmeans_assign.f32` | `131072x256x128` | `mpsg.exL1` / `mpsg.L0.ev` | 5.551 | 1.948 | **2.85x** | 5.301 | 1.958 | **2.71x** | pass |
| `gpu.cluster.kmeans_assign.f32` | `262144x512x128` | `mpsg.L0.ev` / `mpsg.exL1.ev` | 19.729 | 6.895 | **2.86x** | 19.715 | 6.898 | **2.86x** | pass |
| `gpu.cluster.kmeans_assign.f32` | `131072x1024x128` | `mpsg.exL1.ev` / `mpsg.exL0.ev` | 20.471 | 6.689 | **3.06x** | 20.467 | 6.697 | **3.06x** | pass |
| `cluster.hetero.kmeans_fit.f32` | `65536x256x128` | `mpsg.exL0.ev` / `mpsg.exL1.ev` | 33.131 | 10.216 | **3.24x** | 33.018 | 10.142 | **3.26x** | pass |
| `cluster.hetero.kmeans_fit.f32` | `131072x256x128` | `mpsg.exL0.ev` / `mpsg.L0.ev` | 65.732 | 18.511 | **3.55x** | 65.678 | 18.375 | **3.57x** | pass |
| `cluster.hetero.kmeans_fit.f32` | `262144x256x128` | `mpsg.L1.ev` / `mpsg.exL1.ev` | 130.863 | 35.125 | **3.73x** | 130.910 | 34.736 | **3.77x** | pass |
| `cluster.hetero.kmeans_fit.f32` | `131072x512x128` | `mpsg.L1.ev` / `mpsg.exL1` | 117.559 | 30.068 | **3.91x** | 118.525 | 30.523 | **3.88x** | pass |
| `cpu.cluster.kmeans_assign.f64` | `16384x128x64` | `acc.full` | 0.983 | 0.528 | **1.86x** | 0.989 | 0.566 | **1.75x** | pass |
| `cpu.cluster.kmeans_assign.f64` | `32768x256x64` | `acc.full` | 3.655 | 1.923 | **1.90x** | 3.638 | 1.935 | **1.88x** | pass |
| `cpu.cluster.kmeans_assign.f64` | `65536x256x64` | `acc.full` | 7.271 | 3.794 | **1.92x** | 7.407 | 3.803 | **1.95x** | pass |
| `cpu.cluster.kmeans_assign.f64` | `32768x256x128` | `acc.full` | 5.000 | 2.997 | **1.67x** | 5.074 | 3.024 | **1.68x** | pass |
| `gpu.cluster.gmm_em.f32` | `65536x64x64` | `mpsg.exL1.ev` / `mpsg.L1.ev` | 1.802 | 0.928 | **1.94x** | 1.812 | 0.885 | **2.05x** | pass |
| `gpu.cluster.gmm_em.f32` | `131072x64x64` | `mpsg.exL0.ev` / `mpsg.L1.ev` | 3.635 | 1.549 | **2.35x** | 3.632 | 1.559 | **2.33x** | pass |
| `gpu.cluster.gmm_em.f32` | `131072x128x64` | `mpsg.exL1.ev` | 5.486 | 3.241 | **1.69x** | 5.493 | 3.258 | **1.69x** | pass |
| `gpu.cluster.gmm_em.f32` | `262144x64x64` | `mpsg.exL1.ev` / `mpsg.exL0.ev` | 7.307 | 2.885 | **2.53x** | 7.303 | 2.893 | **2.52x** | pass |
| `cluster.hetero.gmm_em.f32` | `131072x64x64` | `mpsg.L0` / `mpsg.L1.ev` | 3.966 | 1.285 | **3.09x** | 3.650 | 1.261 | **2.90x** | pass |
| `cluster.hetero.gmm_em.f32` | `262144x64x64` | `mpsg.exL0.ev` / `mpsg.L0.ev` | 7.298 | 2.316 | **3.15x** | 7.293 | 2.318 | **3.15x** | pass |
| `cluster.hetero.gmm_em.f32` | `262144x128x64` | `mpsg.L0.ev` / `mpsg.L1.ev` | 10.650 | 4.655 | **2.29x** | 10.693 | 4.649 | **2.30x** | pass |
| `cluster.hetero.gmm_em.f32` | `524288x64x64` | `mpsg.exL1.ev` / `mpsg.L0.ev` | 14.581 | 4.621 | **3.16x** | 14.548 | 4.622 | **3.15x** | pass |
| `gpu.cluster.logreg.f32` | `65536x256` | `acc.gcd` | 0.598 | 0.397 | **1.51x** | 0.586 | 0.418 | **1.40x** | pass |
| `gpu.cluster.logreg.f32` | `131072x256` | `acc.gcd` / `mpsg.exL0.ev` | 1.178 | 0.665 | **1.77x** | 1.312 | 0.677 | **1.94x** | pass |
| `gpu.cluster.logreg.f32` | `262144x256` | `mpsg.exL1.ev` | 2.498 | 1.190 | **2.10x** | 2.527 | 1.197 | **2.11x** | pass |
| `gpu.cluster.logreg.f32` | `131072x512` | `mpsg.exL1` / `mpsg.L0.ev` | 2.485 | 1.237 | **2.01x** | 2.402 | 1.273 | **1.89x** | pass |

**Summary:** **24/24 hot wins** (`1.51x – 3.91x`) and **24/24 cold wins** (`1.40x – 3.88x`), with `gpu.cluster.logreg.f32` reaching `226.4 GB/s` (`98.9%` of the `229 GB/s` CPU reference, `91.7%` of the `247 GB/s` GPU reference).

## Dual-SME2 Thread Scaling & CPU vs GPU vs Whole-Machine Shootouts

### FP64 Dual-SME2 Thread Scaling (`cpu.cluster.kmeans_assign.f64`, `65536x256x64`)

Fused K-Means alternates between streaming SME2 `FMOPA.D` panels (`MC = 64`, `16x32` 8-tile blocks) and normal-mode NEON packing, norm-squared, and 2x-unrolled interval argmin. Launching all 10 P-cores spans both 5-core SME2 clusters symmetrically so neither SME2 engine stalls while other threads perform NEON epilogues:

| Threads | Median (ms) | Effective FP64 GFLOP/s | Speedup vs 1T |
| ---: | ---: | ---: | ---: |
| 1 | 17.993 | 119.4 | 1.00x |
| 2 | 9.293 | 231.1 | 1.94x |
| 4 | 6.184 | 347.2 | 2.91x |
| 6 | 4.895 | 438.7 | 3.68x |
| 8 | 4.064 | 528.4 | 4.43x |
| 10 | **3.744** | **573.6** | **4.80x** |

### Whole-Machine Shootout (`BM_CLUSTER_CPU` vs `BM_CLUSTER_GPU` vs `BM_CLUSTER_HETERO`)

| Workload | Shape | CPU Only (ms) | GPU Only (ms) | Whole-Machine HETERO (ms) | HETERO vs GPU | HETERO vs CPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| K-Means Fit (10 iters) | `65536x256x128` | 23.32 | 15.70 | **10.28** | **1.53x** | **2.27x** |
| K-Means Fit (10 iters) | `131072x256x128` | 43.46 | 30.13 | **19.69** | **1.53x** | **2.21x** |
| K-Means Fit (10 iters) | `262144x256x128` | 85.56 | 58.90 | **35.09** | **1.68x** | **2.44x** |
| K-Means Fit (10 iters) | `131072x512x128` | 72.88 | 48.45 | **31.33** | **1.55x** | **2.33x** |
| Diagonal GMM EM (1 step) | `131072x64x64` | 5.05 | 2.08 | **1.27** | **1.64x** | **3.98x** |
| Diagonal GMM EM (1 step) | `262144x64x64` | 9.96 | 2.86 | **2.32** | **1.23x** | **4.29x** |
| Diagonal GMM EM (1 step) | `262144x128x64` | 17.16 | 6.22 | **4.67** | **1.33x** | **3.67x** |
| Diagonal GMM EM (1 step) | `524288x64x64` | 19.77 | 5.53 | **4.44** | **1.25x** | **4.45x** |

## 20-Shape `seed=104` Random Survey

Deterministic `seed=104` survey spanning odd, prime, and rectangular `(N, K, D)` shapes across all 6 cases (`--reps 5`, 100% pure-`double` verification):

| # | Case | Shape | Fastest Apple Base | Base (ms) | Ours (ms) | Ratio | Check |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| 1 | `gpu.cluster.kmeans_assign.f32` | `32768x384x101` | `mpsg.exL0` | 1.306 | 0.711 | **1.838x** | pass |
| 2 | `gpu.cluster.kmeans_assign.f32` | `65536x128x64` | `acc.full` | 1.690 | 0.560 | **3.016x** | pass |
| 3 | `gpu.cluster.kmeans_assign.f32` | `65536x192x64` | `mpsg.L0` | 1.812 | 0.528 | **3.434x** | pass |
| 4 | `gpu.cluster.kmeans_assign.f32` | `131079x160x51` | `mpsg.exL0` | 2.867 | 0.901 | **3.183x** | pass |
| 5 | `cluster.hetero.kmeans_fit.f32` | `98317x256x128` | `mpsg.L1.ev` | 49.398 | 14.106 | **3.502x** | pass |
| 6 | `cluster.hetero.kmeans_fit.f32` | `98333x135x96` | `mpsg.exL0.ev` | 29.225 | 8.378 | **3.488x** | pass |
| 7 | `cluster.hetero.kmeans_fit.f32` | `65536x128x64` | `mpsg.L1.ev` | 15.665 | 4.192 | **3.737x** | pass |
| 8 | `cpu.cluster.kmeans_assign.f64` | `8192x256x51` | `acc.full` | 0.767 | 0.479 | **1.602x** | pass |
| 9 | `cpu.cluster.kmeans_assign.f64` | `49163x128x96` | `acc.full` | 2.909 | 1.925 | **1.511x** | pass |
| 10 | `cpu.cluster.kmeans_assign.f64` | `49152x256x64` | `acc.full` | 4.907 | 2.815 | **1.743x** | pass |
| 11 | `gpu.cluster.gmm_em.f32` | `32781x67x64` | `mpsg.exL0.ev` | 1.268 | 1.010 | **1.255x** | pass |
| 12 | `gpu.cluster.gmm_em.f32` | `65536x64x32` | `mpsg.exL0` | 1.841 | 0.730 | **2.523x** | pass |
| 13 | `gpu.cluster.gmm_em.f32` | `196608x128x48` | `mpsg.L1.ev` | 7.770 | 4.184 | **1.857x** | pass |
| 14 | `cluster.hetero.gmm_em.f32` | `98321x32x64` | `mpsg.exL0.ev` | 1.815 | 0.849 | **2.139x** | pass |
| 15 | `cluster.hetero.gmm_em.f32` | `196608x48x32` | `mpsg.L0.ev` | 4.427 | 1.408 | **3.143x** | pass |
| 16 | `cluster.hetero.gmm_em.f32` | `131072x32x48` | `mpsg.exL1.ev` | 2.386 | 0.969 | **2.462x** | pass |
| 17 | `gpu.cluster.logreg.f32` | `32768x160` | `acc.gcd` | 0.091 | 0.457 | 0.198x | pass |
| 18 | `gpu.cluster.logreg.f32` | `196637x512` | `mpsg.exL0.ev` | 3.367 | 1.739 | **1.936x** | pass |
| 19 | `gpu.cluster.logreg.f32` | `65553x384` | `acc.gcd` | 0.884 | 0.562 | **1.573x** | pass |
| 20 | `gpu.cluster.logreg.f32` | `49152x300` | `acc.gcd` | 0.531 | 0.421 | **1.262x** | pass |

**Survey summary:** **19/20 wins**, **`1.981x` geometric mean** (`20/20` `check=pass`). The single loss (`32768x160`, `20.9 MiB`) is forced-GPU `BM_CLUSTER_GPU` against 10-core CPU reading out of hot L2 cache (`230 GB/s`); `BM_CLUSTER_AUTO` routes small L2-resident inputs directly to the CPU path.

## 30-Second Sustained Thermal Holds

Continuous 30-second back-to-back execution comparing the first 5 seconds (`start`) against the final 5 seconds (`end`):

| Workload | Shape | Total Calls | Start (ms) | End (ms) | Sustained Throughput | Retained (`kept`) |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `cluster.hetero.kmeans_fit.f32` (10 iters) | `131072x256x128` | 1,603 | 18.83 | 18.44 | `5.02 -> 5.12 TF/s` | **102.1%** |
| `cluster.hetero.gmm_em.f32` (1 step) | `262144x64x64` | 12,901 | 2.329 | 2.324 | `3.69 -> 3.70 TF/s` | **100.2%** |
| `gpu.cluster.logreg.f32` | `262144x256` | 25,668 | 1.160 | 1.173 | `232.4 -> 229.8 GB/s` | **98.9%** |
