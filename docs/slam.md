# Baremetal Visual-Inertial Odometry, Sparse Bundle Adjustment & SE(3) Pose-Graph SLAM (`slam`)

`slam` provides a self-contained, Apple-compute-free (`0` symbols from `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML` inside `libbaremetal.dylib`) visual-inertial odometry, sparse bundle adjustment, and `SE(3)` pose-graph optimization engine across 10-core ARM64 NEON CPU (`src/cpu_slam.c`), 20-core Metal GPU (`src/gpu_slam.m`, runtime-compiled Metal 3.1 `MTLMathModeSafe`), and whole-machine unified-memory `BM_SLAM_HETERO`.

All measurements below were recorded on an Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming references, macOS 27.2 `26B123`).

---

## Architecture

### 1. Exact `SO(3)` / `SE(3)` Lie Algebra & Batched Forster IMU Preintegration
- **APIs:** `bm_cpu_slam_imu_preint_f32`, `bm_gpu_slam_imu_preint_f32`, `bm_gpu_slam_imu_preint_f32_encode`.
- **Lie-group numerics:** Both NEON CPU and Metal GPU implement matching Rodrigues `Exp`/`Log`, right Jacobian `J_r(phi)`, and inverse right Jacobian `J_r^{-1}(phi)` using a 4-term Taylor branch for `theta^2 < 4e-2` alongside the half-angle identity `1 - cos(theta) = 2 sin^2(theta/2)` to eliminate FP32 catastrophic cancellation across `[0, pi]`, plus a dedicated `theta -> pi` branch for `SO(3)` `Log`.
- **On-manifold preintegration:** Integrates `B` keyframe intervals of `N_samples` gyroscope/accelerometer measurements simultaneously into `(Delta_R, Delta_v, Delta_p)`, propagating the `9 x 9` error-state covariance (`Sigma`, continuous-time Forster noise model) and the `45`-float bias Jacobians (`dDelta_R/db_g`, `dDelta_v/db_g`, `dDelta_v/db_a`, `dDelta_p/db_g`, `dDelta_p/db_a`).
- **Whole-machine execution (`BM_SLAM_HETERO`):** Partitions the `B` keyframe intervals along 128B cache-line-disjoint boundaries across the 20-core GPU and 10-core NEON CPU concurrently with online split calibration.

### 2. Batched Brown-Conrady Reprojection, Robust IRLS & Analytic Jacobians
- **APIs:** `bm_cpu_slam_reproj_jac_f32`, `bm_gpu_slam_reproj_jac_f32`, `bm_gpu_slam_reproj_jac_f32_encode`.
- Evaluates `N_obs` camera-landmark observations `(cam_idx, pt_idx, u_obs, v_obs)` under `SE(3)` poses `T_cw = (R, t)` and Brown-Conrady radial-tangential distortion `(fx, fy, cx, cy, k1, k2, p1, p2)` with `L2`, `Huber`, or `Cauchy` IRLS robust weights (`w = sqrt(rho'(e^2))`).
- Emits weighted 2D residuals, `2 x 6` left-perturbation camera tangent Jacobians (`T_cw' = Exp(delta_xi) * T_cw`), and `2 x 3` landmark Jacobians in a single fused pass with zero intermediate DRAM traffic.

### 3. Single-CB Matrix-Free Schur-Complement Levenberg-Marquardt Bundle Adjustment
- **APIs:** `bm_cpu_slam_ba_lm_f32`, `bm_gpu_slam_ba_lm_f32`, `bm_gpu_slam_ba_lm_f32_encode`.
- Solves Sparse Bundle Adjustment (`N_cams`, `N_pts`, `N_obs`) inside **one `MTLCommandBuffer`** without forming the `O(N_cams^2)` dense reduced camera matrix:
  1. Builds point-sorted and camera-sorted CSR observation lists in device scratch, caching compact 32B per-observation projection/Jacobian records (`obs_jac`).
  2. Assembles block-diagonal `6 x 6` camera blocks `U_i`, `3 x 3` point blocks `V_j` (inverted analytically with LM damping `lambda` via exact `3 x 3` Cholesky/adjugate), and reduced camera RHS `b_c = g_c - W V^{-1} g_p`.
  3. Solves `(U - W V^{-1} W^T) delta_c = b_c` using matrix-free `6 x 6` Block-Jacobi Preconditioned Conjugate Gradient (`PCG`) driven by indirect-dispatch control flags (`converged = 2` on numerical breakdown).
  4. Back-substitutes `delta_p = V^{-1}(g_p - W^T delta_c)`, computes the exact LM gain ratio `rho_LM = (cost_old - cost_new) / pred_red`, retracts free camera poses via `Exp(delta_xi) * T_cw` (leaving fixed anchor cameras bit-identical), and updates `lambda` adaptively.
- **Whole-machine `BM_SLAM_HETERO` crossover:** Under `BM_SLAM_HETERO`, partitioning landmarks `(0 .. split-1)` on GPU and `(split .. N_pts-1)` on 10-core NEON CPU splits the additive Schur complement `S = S_gpu + S_cpu` while overlapping in-place GPU CSR construction with parallel 10-core CPU CSR construction using persistent cached host scratch. Because each multi-CB PCG iteration requires host-GPU `MTLSharedEvent` synchronization (~116 fences per 5-LM-step solve, ~10 ms total sync overhead), adaptive `BM_SLAM_HETERO` (`user_split_frac == 0`) dispatches directly to the zero-fence single-CB GPU path for `N_obs < 1,500,000` and engages concurrent GPU+CPU additive-Schur PCG for `N_obs >= 1,500,000` (where concurrent execution beats both single-CB GPU and 10-core CPU). Setting an explicit split via `bm_gpu_slam_set_split(ctx, frac)` forces concurrent GPU+CPU execution at any problem size with `N_pts >= 64`.

### 4. Single-CB Batched `SE(3)` Pose-Graph Optimization (`PGO`)
- **APIs:** `bm_cpu_slam_pgo_lm_f32`, `bm_gpu_slam_pgo_lm_f32`, `bm_gpu_slam_pgo_lm_f32_encode`.
- Solves 3D `SE(3)` pose graphs (`N_poses`, `N_edges`) inside **one `MTLCommandBuffer`** via on-manifold Lie-algebra edge residuals `e_ij = Log(T_ij_meas^{-1} * T_i^{-1} * T_j)`, exact right-Jacobian inverses `J_r^{-1}(e_ij)`, `6 x 6` upper-triangular information matrices `Omega_ij`, gauge-fixing anchor pose invariance (`0 .. n_fixed_poses - 1`), matrix-free `6 x 6` Block-Jacobi PCG over the sparse graph Hessian, and on-manifold retraction `T_i <- T_i * Exp(delta_xi_i)`.

### Resource, Composable Encoding, & Memory-Mode Guarantees
- **Composable `_encode` APIs:** All four pillars provide `_f32_encode` entry points backed by a per-slot `MTLSharedEvent` scratch pool with zero `[cb addCompletedHandler:...]` callbacks, enabling multi-pillar chaining inside one caller-owned `MTLCommandBuffer`.
- **`MTLStorageModePrivate` safety:** `BM_SLAM_CPU` and `BM_SLAM_HETERO` reject `MTLStorageModePrivate` with `BM_ERR_ARG` on every active buffer slot. `BM_SLAM_GPU`, `BM_SLAM_AUTO`, and all `_f32_encode` APIs operate directly on `MTLStorageModePrivate` buffers at every shape down to `1` element without falling back to CPU.
- **Strict boundary validation:** Non-positive focal lengths, depths, or damping, invalid indices, aliased output-output / output-input buffers, and extreme FP32 ratios return `BM_ERR_RANGE` / `BM_ERR_ARG` before any command buffer is created. Non-finite or breakdown solver terminations report distinct `summary_out[3]` status codes (`1.0f` -> `BM_ERR_NONFINITE`, `2.0f` -> `BM_ERR_RANGE`).

---

## Verification & Analytical Proofs

All checks below pass across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`, `halt_on_error=1`), and TSan (`-DBM_SANITIZE=thread`, `halt_on_error=1`, `0` data races):

| Proof / Check | Scope | Result |
| --- | --- | --- |
| Strict C11 public header | `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only -Iinclude include/baremetal/slam.h` | Pass (no ObjC/Metal headers required) |
| Apple-compute-free binary | `otool -L` and `nm -u` on `build/libbaremetal.dylib` | `0` Accelerate / MPS / MPSGraph / BNNS / vDSP / vForce / CoreML symbols |
| Streaming-only SVE safety | `sh tests/check_streaming.sh build/libbaremetal.dylib build/bm build/tests/test_slam` | `0` SVE instructions outside streaming mode |
| `SO(3)` / `SE(3)` Lie algebra | `Log(Exp(w)) == w`, `Exp(Log(R)) == R`, `J_r * J_r^{-1} == I` across `[0, pi]` including `theta = 1e-7..1e-2` and `theta -> pi` | Max error `< 1e-6` |
| Forster IMU preintegration | Pure-`double` parity (`rel_l2 < 1e-5`), closed-form constant-turn/acceleration, `SO(3)` orthogonality, SPD `9x9` covariance, central-FD bias Jacobians (`h = 1e-5`) | Pass across CPU, GPU, AUTO, HETERO |
| Brown-Conrady Reproj + IRLS | Pure-`double` parity (`rel_l2 < 1e-5`) + central-FD `2x6` `SE(3)` left-perturbation and `2x3` point Jacobians (`h = 1e-6`) | Pass across CPU, GPU, AUTO, HETERO |
| Matrix-free vs dense Schur BA | Algebraic equivalence `(U - W V^{-1} W^T) x` vs explicit dense `S x` (`rel_l2 < 1e-5`) + synthetic camera/landmark GT recovery | `reproj_rmse < 1e-3 px`, GT pose/point error `< 1e-4` |
| `SE(3)` Pose-Graph Optimization | Pure-`double` parity, noiseless loop-closed zero-residual fixed point, noisy 3D loop-closure monotonic cost reduction, anchor invariance | `orth < 1e-6`, anchor bit-identical |
| Negative & private-buffer matrix | Extreme float ratios, non-finite breakdown, 1-element & full-slot `MTLStorageModePrivate` matrix, extreme `0.01`/`0.99` hetero splits | Pass |
| Single-CB `_encode` + canaries | All 4 pillars chained in 1 `MTLCommandBuffer` with `0xA5` trailing canaries at `off = 0` and `off = 4` bytes | All 11 canaries intact |
| Concurrency stress (TSan) | 4-thread CPU + 4-caller shared-handle GPU/HETERO concurrent stress | `0` data races |
| `--corrupt ours\|base` checks | All 6 `bm vs` cases, both sides corrupted with `NaN` | `12/12` fail cleanly (`rc = 1`) |

---

## Single-Device vs Whole-Machine Shootout

Direct comparison of our 10-core NEON CPU (`BM_SLAM_CPU`), 20-core Metal GPU (`BM_SLAM_GPU`), and whole-machine unified-memory `BM_SLAM_HETERO` (median of 15 timed calls after warmup):

| Workload | Shape | 10-Core NEON CPU | 20-Core Metal GPU | Whole-Machine HETERO | HET / GPU | HET / CPU | Peak Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IMU Preintegration | `4096x50` | 1.432 ms | 0.712 ms | **0.477 ms** | 1.49x | 3.00x | 429.4 M-samp/s |
| IMU Preintegration | `8192x100` | 5.705 ms | 2.158 ms | **1.672 ms** | 1.29x | 3.41x | 489.9 M-samp/s |
| IMU Preintegration | `16384x100` | 11.395 ms | 4.282 ms | **3.613 ms** | 1.19x | 3.15x | 453.5 M-samp/s |
| IMU Preintegration | `32768x100` | 22.770 ms | 7.859 ms | **6.420 ms** | 1.22x | 3.55x | **510.4 M-samp/s** |
| Reproj + Jacobians | `262144` | 0.370 ms | **0.157 ms** | 0.160 ms | 0.98x | 2.31x | 1,636.7 M-obs/s (186.7 GB/s) |
| Reproj + Jacobians | `1048576` | 1.417 ms | 0.609 ms | **0.515 ms** | 1.18x | 2.75x | **2,034.3 M-obs/s (232.1 GB/s)** |
| Reproj + Jacobians | `2097152` | 2.848 ms | 1.198 ms | **1.198 ms** | 1.00x | 2.38x | 1,750.6 M-obs/s (199.7 GB/s) |
| Reproj + Jacobians | `4194304` | 5.661 ms | **2.382 ms** | 2.502 ms | 0.95x | 2.26x | 1,676.7 M-obs/s (191.2 GB/s) |
| Schur BA (5 LM, 20 PCG) | `128x8192x131072` | 9.01 ms | **4.86 ms** | 4.87 ms *(split 0.72: 11.94 ms)* | 1.00x | 1.85x | 185 GB/s |
| Schur BA (5 LM, 20 PCG) | `256x16384x262144` | 18.10 ms | 7.68 ms | **7.67 ms** *(split 0.72: 14.86 ms)* | 1.00x | 2.36x | **229.8 GB/s** |
| Schur BA (5 LM, 20 PCG) | `512x32768x524288` | 35.63 ms | 16.95 ms | **16.90 ms** *(split 0.72: 20.79 ms)* | 1.00x | 2.11x | 209.2 GB/s |
| Schur BA (5 LM, 20 PCG) | `1024x65536x1048576` | 73.49 ms | **36.79 ms** | 36.82 ms *(split 0.72: 37.08 ms)* | 1.00x | 2.00x | 187.6 GB/s |
| Schur BA (5 LM, 20 PCG) | `2048x131072x2097152` | 154.79 ms | 78.66 ms | **66.04 ms** *(split 0.72: 69.45 ms)* | **1.19x** | **2.34x** | 193.6 GB/s |
| `SE(3)` PGO (5 LM, 24 PCG) | `2048x8192` | 6.23 ms | **3.02 ms** | — | — | 2.06x *(GPU/CPU)* | 71.1 GB/s |
| `SE(3)` PGO (5 LM, 24 PCG) | `8192x32768` | 26.86 ms | **7.29 ms** | — | — | 3.69x *(GPU/CPU)* | 116.7 GB/s |
| `SE(3)` PGO (5 LM, 24 PCG) | `16384x65536` | 50.48 ms | **12.93 ms** | — | — | 3.91x *(GPU/CPU)* | 130.2 GB/s |
| `SE(3)` PGO (5 LM, 24 PCG) | `32768x131072` | 98.89 ms | **26.08 ms** | — | — | 3.79x *(GPU/CPU)* | **131.8 GB/s** |

**Crossover observations:**
- **IMU Preintegration** is compute-dense (`9 x 9` covariance + `45`-float bias Jacobian propagation per sample), so GPU and 10-core NEON add nearly linearly (`1.19x–1.49x` over GPU, `3.00x–3.55x` over CPU).
- **Reprojection + Jacobians** is memory-bandwidth-bound (`114 B/obs` streamed). At `1M` observations (fitting in SLC + LPDDR5X combined), HETERO hits `232.1 GB/s` (`1.18x` over GPU). At `4M` observations (`456 MB` working set), LPDDR5X DRAM bandwidth saturates near `190–200 GB/s`, so GPU alone and GPU+CPU perform within `5%`.
- **Sparse Bundle Adjustment** crosses over cleanly right above `1M` observations: below `1.5M` observations, the ~10 ms host-GPU `MTLSharedEvent` synchronization cost across ~116 PCG/LM fences exceeds CPU compute savings, so adaptive `BM_SLAM_HETERO` uses the single-CB GPU solver; at `2048x131072x2097152`, concurrent GPU+CPU additive-Schur PCG (`66.04 ms`) beats both single-CB GPU (`78.66 ms`, `1.19x`) and 10-core NEON CPU (`154.79 ms`, `2.34x`).

---

## Head-to-Head `bm vs --cold` Results

All 6 cases verify 100% of output elements on both sides against pure-`double` references using strict `&&` (`rel_l2` and scale-aware `max_abs`) tolerances. Every default row (`24/24`) passed with `check=pass`.

### `slam.hetero.imu_preint.f32` (vs 10-core GCD & `MPSGraph` `L1/L0/exL1/exL0 + .ev`)
| Size (`B x N`) | Fastest Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Fastest `MPSGraph` Trial (ms) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `4096x50` | `gcd.imu.10c` | 3.857 | **1.325** | **2.91x** | 3.888 | **1.574** | **2.47x** | 30.76 | pass |
| `8192x100` | `gcd.imu.10c` | 10.683 | **2.208** | **4.84x** | 24.582 | **5.470** | **4.49x** | 110.40 | pass |
| `16384x100` | `gcd.imu.10c` | 18.947 | **3.624** | **5.23x** | 18.923 | **3.609** | **5.24x** | 209.90 | pass |
| `32768x100` | `gcd.imu.10c` | 28.474 | **6.466** | **4.40x** | 28.882 | **6.428** | **4.49x** | 430.50 | pass |

### `gpu.slam.reproj_jac.f32` (vs 10-core GCD & `MPSGraph` `L1/L0/exL1/exL0 + .ev`)
| Size (`N_obs`) | Fastest Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s (Hot / Cold) | Fastest `MPSGraph` Trial (ms) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `262144` | `gcd.reproj.10c` | 0.286 | **0.220** | **1.30x** | 0.286 | **0.166** | **1.73x** | 135.8 / 180.5 | 3.48 | pass |
| `1048576` | `gcd.reproj.10c` | 1.064 | **0.613** | **1.74x** | 1.063 | **0.619** | **1.72x** | 195.1 / 193.4 | 17.41 | pass |
| `2097152` | `gcd.reproj.10c` | 3.756 | **1.219** | **3.08x** | 4.890 | **1.444** | **3.39x** | **196.2** / 165.6 | 37.06 | pass |
| `4194304` | `gcd.reproj.10c` | 13.575 | **2.689** | **5.05x** | 8.044 | **2.609** | **3.08x** | 177.9 / 183.3 | 83.16 | pass |

### `slam.hetero.reproj_jac.f32` (vs fastest single-device baseline)
| Size (`N_obs`) | Fastest Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s (Hot / Cold) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `524288` | `gcd.reproj.10c` | 1.911 | **0.436** | **4.38x** | 1.655 | **0.520** | **3.18x** | 137.1 / 114.9 | pass |
| `1048576` | `gcd.reproj.10c` | 3.636 | **0.925** | **3.93x** | 3.493 | **0.850** | **4.11x** | 129.4 / 140.8 | pass |
| `2097152` | `gcd.reproj.10c` | 4.189 | **1.383** | **3.03x** | 3.773 | **1.251** | **3.02x** | 172.9 / **191.2** | pass |
| `4194304` | `gcd.reproj.10c` | 4.473 | **2.551** | **1.75x** | 7.467 | **2.546** | **2.93x** | 187.5 / 187.8 | pass |

### `gpu.slam.ba_schur_lm.f32` (vs 10-core `Accelerate $NEWLAPACK` dense Schur & 10-core GCD matrix-free PCG)
| Size (`N_c x N_p x N_o`) | Fastest Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s | `acc.schur.dense` Trial (ms) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `128x8192x131072` | `gcd.ba_pcg.10c` | 19.703 | **4.761** | **4.14x** | 18.991 | **4.822** | **3.94x** | 185.0 | 21.72 | pass |
| `256x16384x262144` | `gcd.ba_pcg.10c` | 33.676 | **7.706** | **4.37x** | 34.131 | **7.707** | **4.43x** | **228.6** | 48.06 | pass |
| `512x32768x524288` | `gcd.ba_pcg.10c` | 59.918 | **17.595** | **3.41x** | 61.668 | **17.702** | **3.48x** | 200.2 | 125.20 | pass |
| `1024x65536x1048576` | `gcd.ba_pcg.10c` | 239.745 | **44.430** | **5.40x** | 108.463 | **37.568** | **2.89x** | 187.6 | 515.00 | pass |

### `slam.hetero.ba_schur_lm.f32` (vs fastest single-device baseline)
| Size (`N_c x N_p x N_o`) | Fastest Base (Hot / Cold) | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s (Hot / Cold) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `256x16384x262144` | `acc.schur.dense` / `gcd.ba_pcg.10c` | 48.209 | **7.667** | **6.29x** | 33.300 | **7.738** | **4.30x** | **229.8** / 227.7 | pass |
| `512x32768x524288` | `gcd.ba_pcg.10c` | 44.831 | **17.749** | **2.53x** | 38.868 | **16.841** | **2.31x** | 198.5 / 209.2 | pass |
| `1024x65536x1048576` | `gcd.ba_pcg.10c` | 118.353 | **38.533** | **3.07x** | 127.794 | **39.502** | **3.24x** | 182.9 / 178.4 | pass |
| `2048x131072x2097152` | `gcd.ba_pcg.10c` | 238.117 | **72.789** | **3.27x** | 233.175 | **73.895** | **3.16x** | 193.6 / 190.7 | pass |

### `gpu.slam.pgo_se3.f32` (vs 10-core `Accelerate SparseSolve` & 10-core GCD `SE(3)` PGO)
| Size (`N_poses x N_edges`) | Fastest Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s | `acc.sparse.cg` Trial (ms) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `2048x8192` | `gcd.pgo.10c` | 15.063 | **2.930** | **5.14x** | 14.857 | **2.919** | **5.09x** | 71.1 | 142.6 | pass |
| `8192x32768` | `gcd.pgo.10c` | 40.048 | **7.113** | **5.63x** | 39.319 | **7.127** | **5.52x** | 116.7 | 560.0 | pass |
| `16384x65536` | `gcd.pgo.10c` | 68.740 | **12.795** | **5.37x** | 57.498 | **12.754** | **4.51x** | 130.2 | 1,110.0 | pass |
| `32768x131072` | `gcd.pgo.10c` | 197.722 | **27.425** | **7.21x** | 137.377 | **25.194** | **5.45x** | **131.8** | 2,460.0 | pass |

---

## 20-Shape Random Survey (`seed=125`, `--reps 3`)

Deterministic non-power-of-two, odd, and asymmetric shapes sampled with `random.Random(125)` across all 6 `bm vs` cases (`20/20` `check=pass`, `min = 1.06x`, `median = 2.47x`, `geomean = 2.51x`, `max = 5.10x`):

| # | Case | Shape | Fastest Base | Base (ms) | Ours (ms) | Ratio | Ours GB/s | Check |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | :---: |
| 1 | `slam.hetero.imu_preint.f32` | `9457x53` | `gcd.imu.10c` | 4.167 | 1.207 | 3.45x | 14.6 | pass |
| 2 | `slam.hetero.imu_preint.f32` | `11361x97` | `gcd.imu.10c` | 9.116 | 2.142 | 4.26x | 15.5 | pass |
| 3 | `slam.hetero.imu_preint.f32` | `7443x69` | `gcd.imu.10c` | 4.258 | 1.278 | 3.33x | 13.1 | pass |
| 4 | `slam.hetero.imu_preint.f32` | `6441x103` | `gcd.imu.10c` | 5.488 | 1.501 | 3.66x | 13.1 | pass |
| 5 | `gpu.slam.reproj_jac.f32` | `1463577` | `gcd.reproj.10c` | 1.488 | 0.827 | 1.80x | 201.9 | pass |
| 6 | `gpu.slam.reproj_jac.f32` | `197869` | `gcd.reproj.10c` | 0.222 | 0.210 | 1.06x | 107.4 | pass |
| 7 | `gpu.slam.reproj_jac.f32` | `496073` | `gcd.reproj.10c` | 0.530 | 0.345 | 1.54x | 163.8 | pass |
| 8 | `slam.hetero.reproj_jac.f32` | `999161` | `gcd.reproj.10c` | 1.023 | 0.574 | 1.78x | 198.5 | pass |
| 9 | `slam.hetero.reproj_jac.f32` | `2319373` | `gcd.reproj.10c` | 2.341 | 1.365 | 1.71x | 193.7 | pass |
| 10 | `slam.hetero.reproj_jac.f32` | `2465667` | `gcd.reproj.10c` | 2.495 | 1.437 | 1.74x | 195.7 | pass |
| 11 | `gpu.slam.ba_schur_lm.f32` | `387x16159x113138` | `gcd.ba_pcg.10c` | 12.871 | 5.178 | 2.49x | 146.8 | pass |
| 12 | `gpu.slam.ba_schur_lm.f32` | `177x12121x96984` | `gcd.ba_pcg.10c` | 10.291 | 4.493 | 2.29x | 145.1 | pass |
| 13 | `gpu.slam.ba_schur_lm.f32` | `141x18569x148581` | `acc.schur.dense` | 14.364 | 5.816 | 2.47x | 171.7 | pass |
| 14 | `gpu.slam.ba_schur_lm.f32` | `71x11603x162470` | `gcd.ba_pcg.10c` | 13.404 | 5.522 | 2.43x | 197.7 | pass |
| 15 | `slam.hetero.ba_schur_lm.f32` | `535x5911x59165` | `gcd.ba_pcg.10c` | 8.636 | 3.840 | 2.25x | 103.5 | pass |
| 16 | `slam.hetero.ba_schur_lm.f32` | `259x7069x56580` | `gcd.ba_pcg.10c` | 9.783 | 3.501 | 2.79x | 108.6 | pass |
| 17 | `slam.hetero.ba_schur_lm.f32` | `1501x114455x1831292` | `gcd.ba_pcg.10c` | 133.681 | 77.552 | 1.72x | 158.7 | pass |
| 18 | `gpu.slam.pgo_se3.f32` | `13239x53038` | `gcd.pgo.10c` | 46.781 | 10.622 | 4.40x | 126.5 | pass |
| 19 | `gpu.slam.pgo_se3.f32` | `17995x54047` | `gcd.pgo.10c` | 57.029 | 11.178 | 5.10x | 122.5 | pass |
| 20 | `gpu.slam.pgo_se3.f32` | `7351x36770` | `gcd.pgo.10c` | 30.993 | 7.288 | 4.25x | 127.9 | pass |

---

## 30-Second Sustained Thermal Holds

Continuous back-to-back execution partitioned into six consecutive 5-second windows (`w1`–`w6`). Zero thermal throttling observed across all four pillars:

| Workload | Shape | `w1` (0–5 s) | `w2` (5–10 s) | `w3` (10–15 s) | `w4` (15–20 s) | `w5` (20–25 s) | `w6` (25–30 s) | Drift (`w6` vs `w1`) |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| `IMU` (`BM_SLAM_HETERO`) | `16384x100` | 3.61 ms (454 M/s) | 3.58 ms (458 M/s) | 3.58 ms (458 M/s) | 3.58 ms (458 M/s) | 3.56 ms (460 M/s) | 3.55 ms (461 M/s) | `-1.7%` |
| `Reproj` (`BM_SLAM_HETERO`) | `1048576` | 0.537 ms (222.8 GB/s) | 0.541 ms (221.1 GB/s) | 0.536 ms (223.1 GB/s) | 0.534 ms (224.1 GB/s) | 0.538 ms (222.5 GB/s) | 0.533 ms (224.3 GB/s) | `-0.7%` |
| `BA Schur` (`BM_SLAM_GPU`) | `512x32768x524288` | 17.30 ms (57.8 Hz) | 17.30 ms (57.8 Hz) | 17.34 ms (57.7 Hz) | 17.30 ms (57.8 Hz) | 17.37 ms (57.6 Hz) | 17.32 ms (57.7 Hz) | `+0.1%` |
| `SE(3) PGO` (`BM_SLAM_GPU`) | `16384x65536` | 12.78 ms (78.2 Hz) | 12.78 ms (78.2 Hz) | 12.78 ms (78.3 Hz) | 12.78 ms (78.2 Hz) | 12.78 ms (78.3 Hz) | 12.78 ms (78.3 Hz) | `0.0%` |
