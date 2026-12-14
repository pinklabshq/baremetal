# Symmetric Eigensolver, Exact SVD & Randomized SVD (`SYEVD`, `GESVD`, & `RSVD`)

`libbaremetal` provides 100% Apple-compute-free, strictly backward-stable eigenvalue and singular value decompositions in row-major layout across `FP64` (CPU Dual-SME2 `FMOPA.D` + 10-core NEON) and `FP32` (CPU Dual-SME2 `FMOPA` + NEON, pure 20-core Metal GPU, and zero-copy Unified-Memory whole-machine `BM_EIGEN_HETERO`):

- **Symmetric Eigendecomposition (`SYEVD`: `A = Q * diag(w) * Q^T`):** `bm_cpu_eigen_dsyevd`, `bm_cpu_eigen_ssyevd`, and `bm_gpu_eigen_ssyevd` compute ascending eigenvalues `w[0] <= ... <= w[n-1]` (`BM_EIGEN_VALUES_ONLY`) or ascending eigenvalues plus orthonormal column eigenvectors stored in-place in `A` (`BM_EIGEN_VECTORS`), reading strictly the active `BM_EIGEN_LOWER` or `BM_EIGEN_UPPER` input triangle.
- **Exact Dense Singular Value Decomposition (`GESVD`: `A = U * diag(s) * V^T`):** `bm_cpu_eigen_dgesvd`, `bm_cpu_eigen_sgesvd`, and `bm_gpu_eigen_sgesvd` factor arbitrary `M x N` matrices (`M >= N` and `M < N` via automatic transpose) into descending non-negative singular values `s[0] >= ... >= s[k-1] >= 0` (`k = min(M, N)`) and thin orthonormal factors `U` (`M x k`) and `V^T` (`k x N`) without ever squaring the condition number via `A^T A`.
- **Randomized Low-Rank SVD (`RSVD`: `A ~ U_r * diag(s_r) * V_r^T`):** `bm_cpu_eigen_drsvd`, `bm_cpu_eigen_srsvd`, and `bm_gpu_eigen_srsvd` implement Halko-Martinsson-Tropp (2011) subspace iteration with deterministic SplitMix64 Box-Muller Gaussian test matrix `Omega` (`N x ell`, `ell = min(rank + oversample, min(M, N))`), stabilized orthogonal power iterations (`power_iters`), exact projected SVD on `B = Q^T A`, and truncation to the top `rank` singular triplets.

The public header [`include/baremetal/eigen.h`](../include/baremetal/eigen.h) is strict C11 with zero Objective-C or Metal header dependencies (`void *` handles for Metal device, command queue, and buffers) and compiles cleanly under `clang -std=c11 -Wall -Wextra -Werror -pedantic`. `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libSystem`, and `libobjc` — zero `Accelerate`, `MetalPerformanceShaders`, `MPSGraph`, `vDSP`, `BLAS`, `LAPACK`, or `BNNS`.

---

## macOS 27.2 Apple SDK Survey (Apple M4 Pro, `Mac16,7`)

Probing every public Apple linear-algebra entry point on macOS 27.2 (`26B123`) before kernel design established three structural facts that shape the head-to-head baselines in `tools/bm/vs_eigen.m`:

1. **Zero Public GPU Eigensolver or SVD in `MPS` / `MPSGraph`:** Scanning `MetalPerformanceShaders` (`MPSMatrixDecomposition.h`) and `MetalPerformanceShadersGraph` SDK headers confirms that Apple exposes GPU Cholesky and LU decompositions only; there is no public GPU symmetric eigensolver or dense SVD operator.
2. **2-Stage `$NEWLAPACK` Eigensolvers Reject Eigenvectors (`INFO = -1`):** Under `#define ACCELERATE_NEW_LAPACK`, calling `dsyevd_2stage_`, `ssyevd_2stage_`, or `dsyevr_2stage_` with `JOBZ = 'V'` returns `INFO = -1` (Apple ships the 2-stage band reduction for `JOBZ = 'N'` only). Consequently, every Apple symmetric eigenvector path (`dsyevd$NEW`, `ssyevd$NEW`, `dsyevr$NEW`, `dsyev$NEW`, and legacy `dsyevd_`/`ssyevd_`) is trapped on 1-stage `SYTRD`, which spends half of its reduction FLOPs in DRAM-bound Level-2 `SYMV`.
3. **Legacy vs. `$NEWLAPACK` Performance Split:** Probing `dlsym(RTLD_DEFAULT, ...)` against `#define ACCELERATE_NEW_LAPACK` shows that legacy Accelerate `dsyevd_`, `ssyevd_`, `dgesdd_`, and `sgesdd_` are frequently `1–3%` faster than their `$NEWLAPACK` wrappers (`dsyevd_leg` beats `dsyevd$NEW` across `512..3072`, while `dgesdd$NEW` wins at `2048x2048` and `4096x1024`). Every `bm vs` case races **all** verified public candidates per shape (plus `MPSMatrixMultiplication` with wait-until-completed, `MTLSharedEvent` pipelining, and `cblas_sgemm` for HMT `RSVD`) and benchmarks against the fastest verified winner.

---

## Hardware Ceilings & Stage-1 Band-Width Shootout

| Resource | Configuration | Measured / Theoretical Ceiling |
|---|---|---|
| CPU SME2 `FP64` (`FMOPA.D`) | 2 × 5-core P-clusters (2 SME2 engines) | **1,003 GFLOPS** (`502 GF` per cluster) |
| CPU SME2 `FP32` (`FMOPA`) | 2 × 5-core P-clusters (2 SME2 engines) | **3.92 TFLOPS** (`1.96 TF` per cluster) |
| Metal GPU `FP32` (`simdgroup_matrix`) | 20-core G16 (`1578 MHz` peak) | **7.85 TFLOPS** peak (`6.82 TF` `64×64×16` GEMM) |
| Combined Whole-Machine `FP32` | Metal G16 + Dual CPU SME2 | **~11.8 TFLOPS** peak (`10.74 TF` GEMM) |
| Unified Memory Bandwidth | 10 P-cores / 20 GPU cores | **273 GB/s** nominal (**229 GB/s** CPU / **247 GB/s** GPU STREAM) |

### Stage-1 Band Width `nb` Shootout (`FP64` CPU `SYEVD`, `BM_EIGEN_VECTORS`)

Choosing Stage-1 band width `nb` and Stage-4 bulge accumulation group `g` balances Stage-1 Level-3 `GEMM`/`SYR2K` efficiency against Stage-2 bulge chasing (`O(N^2 * nb)`) and Stage-4 bulge back-transformation (`2 * N^3` FLOPs):

| Configuration | `n = 2048` (`ms`) | `n = 3072` (`ms`) | Notes |
|---|---:|---:|---|
| `nb = 32, g = 32` | `181.44` | `490.18` | Strong Stage-1/Stage-2 balance |
| `nb = 48, g = 32` | `188.24` | `507.62` | Higher Stage-2 bulge cost |
| `nb = 64, g = 32` | `205.52` | `531.44` | Stage-2/Stage-4 bulge traffic grows linearly with `nb` |
| `nb = 96, g = 32` | `269.73` | `584.59` | Band-to-tridiagonal exceeds L2 capacity |
| `nb = 128, g = 32` | `319.51` | `664.70` | Dominated by Stage-2 bulge chasing |
| `nb = 48, g = 16` | `177.84` | `487.20` | Tighter Stage-4 WY group helps |
| `nb = 64, g = 16` | `199.02` | `517.91` | Still slower than `nb = 32` |
| **`nb = 32, g = 16` (final)** | **`170.16`** | **`458.22`** | + zero-pack streaming Stage 4, NEON `16×16` mirror, 256-MiB scratch cache |

---

## Architecture

### 1. 2-Stage Symmetric Eigensolver (`SYEVD`)

1. **Active-Triangle Normalization & Safe Scaling:** Only the caller's active triangle (`BM_EIGEN_LOWER` or `BM_EIGEN_UPPER`) is read and mirrored via blocked `16×16` NEON transposes (verified by poisoning the unread opposite triangle with `NaN` in `tests/test_eigen.m`). Extreme input scales (`1e±120` in `FP64`, `1e±15` in `FP32`) are safely rescaled using `safmin = DBL_MIN / DBL_EPSILON` (`FLT_MIN / FLT_EPSILON`) before reduction and rescaled back after eigenvalue computation, preventing intermediate overflow/underflow.
2. **Stage 1 — Full-to-Band Reduction (`SBR`, width `nb = 32` CPU / `32`–`64` GPU):** Converts the full symmetric matrix to symmetric band width `nb` using blocked Householder QR panels + Compact-WY `T` + 100% Level-3 symmetric trailing updates (`W = A_{22} V T`, `X = W - 0.5 V (V^T W)`, `A_{22} <- A_{22} - V X^T - X V^T`), eliminating the Level-2 `SYMV` bottleneck of 1-stage `SYTRD`.
3. **Stage 2 — Cache-Resident Pipelined Bulge Chasing (Band `nb` -> Tridiagonal):** Chases off-band bulges down the compact band array inside L1/L2 cache with wavefront parallelism across P-cores, recording compact Householder bulge reflectors (`V_bulge, tau_bulge`) in tiled blocks so Stage 4 replays them via Level-3 GEMM.
4. **Stage 3 — Tridiagonal Divide-and-Conquer (`STEDC`):** Gu-Eisenstat / Cuppen recursive tree with strict deflation tolerances (`8 * eps * max(|d_i|, |d_j|, ||T||)`), rational secular-equation root finding in extended precision (`double` accumulation even for `FP32`), and **exact Loewner eigenvector reconstruction**:
   ```
   z_hat_i = sign(z_i) * sqrt( prod_j (d_i - lambda_j) / prod_{k != i} (d_i - d_k) )
   ```
   preserving `||Q^T Q - I||_F / (N * eps) < 1.0` even on Wilkinson `W_65`, clustered spectra differing by `1e-12`/`1e-5`, and `4×` repeated degenerate eigenvalues. Tree eigenvector merges dispatch directly to Dual-SME2 `FP64`/`FP32` GEMM (CPU) or Metal `simdgroup_matrix` GEMM (GPU/HETERO).
5. **Stage 4 — Blocked Level-3 Wavefront Back-Transformation (`BM_EIGEN_VECTORS`):** Applies Stage-2 bulge reflector tiles via blocked Level-3 Compact-WY sweeps (`g = 16`), then applies Stage-1 panel reflectors (`Q_1 Z`) in reverse order via Level-3 Compact-WY `ORMQR` using zero-pack streaming SME2 kernels on CPU and whole-machine 128-byte-aligned column splits (`72%` GPU / `28%` Dual-SME2 for `n >= 2560`) in `BM_EIGEN_HETERO`.

### 2. Exact Dense Singular Value Decomposition (`GESVD`)

- **Tall-Skinny & Wide QR-First Path (`M >= 1.6 N` or `N >= 1.6 M`):** Automatically transposes wide matrices (`M < N`), factors `A = Q R` via baremetal blocked Householder `GEQRF`, runs exact `N x N` SVD on upper-triangular `R`, and forms `U = Q U_R` via Level-3 `ORMQR`.
- **Square / Near-Square Exact Path:** Reduces `A` to upper bidiagonal form via 2-stage bidiagonalization (Level-3 full-to-band reduction followed by L1/L2 bulge chasing), solves the bidiagonal SVD via divide-and-conquer (`BDSDC`) / implicit-shift Golub-Kahan QR (`BDSQR`) without ever forming `A^T A`, and back-transforms left and right singular vectors with blocked Level-3 WY updates. Preserves full relative accuracy on small singular values down to `kappa(A) = 10^10` (`FP64`) and `10^5` (`FP32`).

### 3. Whole-Machine Randomized Low-Rank SVD (`RSVD`)

- **Deterministic Sketching (`Omega`):** Fills `Omega` (`N x ell`, `ell = min(rank + oversample, min(M, N))`) in parallel across CPU P-cores using SplitMix64 + Box-Muller Gaussian pairs seeded solely by `seed`, guaranteeing bit-reproducible output across calls.
- **8-Core 2-Stage Householder `TSQR`:** Each orthonormalization step (`Q = QR(Y)` and `Z = QR(A^T Q)`) partitions the tall-skinny `M x ell` (or `N x ell`) sketch across 8 P-core strips, runs local L2-resident Householder QR + explicit thin-`Q` formation in parallel, merges the `8` small `ell x ell` triangular factors via a compact top-level QR, and multiplies the leaf `Q_p` factors by the merged slices in parallel — cutting 5× QR wall time from `21 ms` to `< 3 ms`.
- **Whole-Machine GPU + Dual-SME2 Sketching & Projection:** Splits `Y = A Omega`, `Z = A^T Q`, and `B = Q^T A` across disjoint row/column strips of shared Unified Memory (`rsvd_frac_nn = 0.56`, `rsvd_frac_tn = 0.65`), running 20-core Metal GPU GEMM (with 64-column padded fast-path buffers to eliminate ragged `ell = 80 / 144` edge tails) concurrently with Dual-SME2 `bm_sme_sgemm` on CPU, backed by pooled per-engine Metal scratch buffers and vectorized `float4` finite/max-abs scans.

### 4. Metal GPU Engine (`src/gpu_eigen.m`) & Streaming-Mode Safety

- **14 Spill-Free Named-Scalar `simdgroup_matrix` Kernels:** Every Metal GEMM, `SYR2K`, masked-`V`, and split-K reduction kernel (`eig_gemm_64_nn`, `eig_gemm_64_tn`, `eig_gemm_64_nt`, `eig_syr2k_64`, `eig_vmask_tn`, `eig_vmask_nn`, `eig_reduce_splitk`, etc.) declares explicit named scalar `simdgroup_matrix<float, 8, 8>` accumulators (never indexed `acc[][]` arrays), compiles at runtime with `MTLMathModeSafe`, and caches its `MTLLibrary` and PSOs per `MTLDevice`.
- **Buffer & Handle Discipline:** `bm_gpu_eigen_create` derives `dev = q.device` when `device == NULL && queue != NULL` and rejects mismatched `device != NULL && queue != NULL && q.device != dev` with `BM_ERR_ARG`. `MTLStorageModePrivate` buffers execute cleanly on `BM_EIGEN_GPU` and `BM_EIGEN_AUTO` and are rejected with `BM_ERR_ARG` across every active buffer slot on `BM_EIGEN_CPU` and `BM_EIGEN_HETERO`. A per-engine `pthread_mutex_t` serializes shared-handle concurrency with zero data races under TSan.
- **Streaming-Mode Safety:** Only `src/cpu_eigen.c` receives `-mcpu=apple-m4` in `CMakeLists.txt`. `tests/check_streaming.sh` verifies `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `tests/test_eigen`.

---

## Head-to-Head Benchmarks (`bm vs --reps 12 --sweeps 5 --cold`)

Measured on Apple M4 Pro (`Mac16,7`, macOS 27.2 `26B123`) with fresh input copies outside timing, zero layout tax (row-major `baremetal` vs column-major Accelerate/MPS), and 100%-element pure-double backward-stability verification on both sides. All **30 / 30** shapes pass verification (`check=pass`) and beat Apple both hot and cold.

### 1. `cpu.syevd.f64` (CPU Dual-SME2 + 10-Core NEON `FP64` `SYEVD`, `BM_EIGEN_VECTORS`)

| Size (`N`) | Fastest Apple Base | Apple Hot (`ms`) | Ours Hot (`ms`) | Hot Ratio | Sweep Range | Apple Cold (`ms`) | Ours Cold (`ms`) | Cold Ratio | Check |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| `512` | `dsyevd_leg` | `11.74` | **`8.98`** | **`1.308×`** | `1.290–1.617` | `11.73` | **`8.90`** | **`1.317×`** | `pass` |
| `1024` | `dsyevd_leg` | `59.90` | **`34.58`** | **`1.732×`** | `1.691–1.805` | `59.43` | **`34.51`** | **`1.722×`** | `pass` |
| `1536` | `dsyevd_leg` | `165.97` | **`84.97`** | **`1.953×`** | `1.921–2.046` | `165.20` | **`84.66`** | **`1.951×`** | `pass` |
| `2048` | `dsyevd_leg` | `518.24` | **`170.16`** | **`3.046×`** | `3.009–3.063` | `517.53` | **`169.35`** | **`3.056×`** | `pass` |
| `3072` | `dsyevd_leg` | `1733.69` | **`458.22`** | **`3.784×`** | `3.766–3.840` | `1732.27` | **`458.05`** | **`3.782×`** | `pass` |

### 2. `cpu.gesvd.f64` (CPU Dual-SME2 + 10-Core NEON `FP64` Thin `GESVD`)

| Size (`M×N`) | Fastest Apple Base | Apple Hot (`ms`) | Ours Hot (`ms`) | Hot Ratio | Sweep Range | Apple Cold (`ms`) | Ours Cold (`ms`) | Cold Ratio | Check |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| `512×512` | `dgesdd_leg` | `27.76` | **`18.24`** | **`1.522×`** | `1.107–1.569` | `20.95` | **`18.16`** | **`1.154×`** | `pass` |
| `1024×1024` | `dgesdd_leg` | `103.21` | **`76.36`** | **`1.352×`** | `1.313–1.385` | `103.29` | **`75.66`** | **`1.365×`** | `pass` |
| `2048×2048` | `dgesdd$NEW` | `796.11` | **`364.46`** | **`2.184×`** | `2.131–2.240` | `797.91` | **`367.03`** | **`2.174×`** | `pass` |
| `4096×1024` | `dgesdd$NEW` | `212.66` | **`142.91`** | **`1.488×`** | `1.465–1.517` | `212.55` | **`142.38`** | **`1.493×`** | `pass` |
| `8192×512` | `dgesdd_leg` | `80.19` | **`69.23`** | **`1.158×`** | `1.149–1.165` | `80.07` | **`68.87`** | **`1.163×`** | `pass` |

### 3. `gpu.syevd.f32` (Pure 20-Core Metal GPU `FP32` `SYEVD`, `BM_EIGEN_VECTORS`)

| Size (`N`) | Fastest Apple Base | Apple Hot (`ms`) | Ours Hot (`ms`) | Hot Ratio | Sweep Range | Apple Cold (`ms`) | Ours Cold (`ms`) | Cold Ratio | Check |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| `1024` | `ssyevd_leg` | `43.06` | **`27.19`** | **`1.584×`** | `1.484–1.634` | `42.99` | **`26.34`** | **`1.633×`** | `pass` |
| `2048` | `ssyevd_leg` | `243.51` | **`83.88`** | **`2.903×`** | `2.480–2.949` | `243.11` | **`83.44`** | **`2.914×`** | `pass` |
| `3072` | `ssyevd_leg` | `668.27` | **`207.88`** | **`3.215×`** | `2.795–3.233` | `674.80` | **`207.99`** | **`3.244×`** | `pass` |
| `4096` | `ssyevd_leg` | `2320.37` | **`437.82`** | **`5.300×`** | `5.260–5.316` | `2327.88` | **`438.93`** | **`5.304×`** | `pass` |

### 4. `eigen.hetero.syevd.f32` (Whole-Machine Metal GPU + Dual-SME2 `FP32` `SYEVD`)

| Size (`N`) | Fastest Apple Base | Apple Hot (`ms`) | Ours Hot (`ms`) | Hot Ratio | Sweep Range | Apple Cold (`ms`) | Ours Cold (`ms`) | Cold Ratio | Check |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| `1024` | `ssyevd_leg` | `42.56` | **`27.02`** | **`1.575×`** | `1.520–1.648` | `42.81` | **`26.75`** | **`1.600×`** | `pass` |
| `2048` | `ssyevd_leg` | `242.98` | **`84.70`** | **`2.869×`** | `2.727–2.903` | `239.40` | **`85.00`** | **`2.816×`** | `pass` |
| `3072` | `ssyevd_leg` | `669.77` | **`245.67`** | **`2.726×`** | `2.530–2.816` | `666.06` | **`243.46`** | **`2.736×`** | `pass` |
| `4096` | `ssyevd_leg` | `2324.46` | **`412.06`** | **`5.641×`** | `5.565–5.681` | `2321.87` | **`407.79`** | **`5.694×`** | `pass` |
| `5120` | `ssyevd_leg` | `4115.72` | **`702.04`** | **`5.863×`** | `5.803–5.899` | `4120.82` | **`706.60`** | **`5.832×`** | `pass` |

At `4096`, whole-machine `BM_EIGEN_HETERO` (`412.06 ms` hot / `407.79 ms` cold) outperforms pure Metal GPU (`437.82 ms` / `438.93 ms`) by `26–31 ms` by overlapping Dual-SME2 with the 20-core GPU during Stage-4 back-transformation.

### 5. `eigen.hetero.gesvd.f32` (Whole-Machine Metal GPU + Dual-SME2 `FP32` Thin `GESVD`)

| Size (`M×N`) | Fastest Apple Base | Apple Hot (`ms`) | Ours Hot (`ms`) | Hot Ratio | Sweep Range | Apple Cold (`ms`) | Ours Cold (`ms`) | Cold Ratio | Check |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| `1024×1024` | `sgesdd_leg` | `78.80` | **`42.72`** | **`1.845×`** | `1.770–1.916` | `77.81` | **`42.65`** | **`1.824×`** | `pass` |
| `2048×2048` | `sgesdd_leg` | `433.99` | **`151.86`** | **`2.858×`** | `2.811–2.898` | `433.20` | **`152.01`** | **`2.850×`** | `pass` |
| `3072×3072` | `sgesdd_leg` | `1103.38` | **`427.36`** | **`2.582×`** | `2.546–2.645` | `1096.33` | **`426.23`** | **`2.572×`** | `pass` |
| `4096×1024` | `sgesdd_leg` | `145.24` | **`65.91`** | **`2.204×`** | `2.160–2.420` | `146.17` | **`61.28`** | **`2.385×`** | `pass` |
| `8192×1024` | `sgesdd_leg` | `194.82` | **`86.84`** | **`2.243×`** | `2.220–2.255` | `195.49` | **`88.65`** | **`2.205×`** | `pass` |

### 6. `eigen.hetero.rsvd.f32` (Whole-Machine HMT `RSVD`, `p = 16, q = 2`, vs. Apple Running Exact Same HMT `RSVD`)

| Size (`M×N×r`) | Fastest Apple HMT Base | Apple Hot (`ms`) | Ours Hot (`ms`) | Hot Ratio | Sweep Range | Apple Cold (`ms`) | Ours Cold (`ms`) | Cold Ratio | Check |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| `2048×2048×64` | `cblas+lapack` | `9.72` | **`8.95`** | **`1.086×`** | `1.034–1.141` | `9.70` | **`8.91`** | **`1.089×`** | `pass` |
| `4096×4096×64` | `mps.wait/cblas+lapack` | `22.64` | **`20.92`** | **`1.082×`** | `1.001–1.114` | `23.22` | **`20.86`** | **`1.113×`** | `pass` |
| `4096×4096×128` | `cblas+lapack` | `43.13` | **`38.37`** | **`1.124×`** | `1.075–1.178` | `42.97` | **`38.33`** | **`1.121×`** | `pass` |
| `8192×4096×64` | `mps.wait/cblas+lapack` | `31.30` | **`28.22`** | **`1.109×`** | `1.056–1.297` | `38.80` | **`26.88`** | **`1.443×`** | `pass` |
| `8192×8192×128` | `mps.wait/mps.ev+lapack` | `85.23` | **`63.79`** | **`1.336×`** | `1.307–1.662` | `85.06` | **`64.83`** | **`1.312×`** | `pass` |

---

## 20-Shape Random Survey (`seed = 94`, `--reps 3 --sweeps 1`)

To confirm performance generalizes across arbitrary odd, non-power-of-2, tall, wide, and rectangular shapes with zero tuning bias, 20 shapes drawn deterministically from Python `random.Random(94)` across all 6 cases achieved **20 / 20 wins**, **20 / 20 `check=pass`**, and a **`1.434×` geometric mean** (`1.058×` min to `2.164×` max):

| # | Case | Shape | Apple Base | Apple (`ms`) | Ours (`ms`) | Ratio | Ours Check |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `cpu.syevd.f64` | `1519` | `dsyevd_leg` | `133.91` | `83.35` | **`1.607×`** | `recon=0.021 orth=0.85` |
| 2 | `cpu.syevd.f64` | `773` | `dsyevd_leg` | `27.14` | `19.58` | **`1.386×`** | `recon=0.030 orth=0.88` |
| 3 | `cpu.syevd.f64` | `654` | `dsyevd_leg` | `17.33` | `14.60` | **`1.187×`** | `recon=0.033 orth=0.87` |
| 4 | `cpu.syevd.f64` | `973` | `dsyevd_leg` | `44.11` | `30.51` | **`1.446×`** | `recon=0.026 orth=0.86` |
| 5 | `cpu.gesvd.f64` | `759×759` | `dgesdd_leg` | `39.97` | `36.42` | **`1.097×`** | `recon=0.037 orth=0.91` |
| 6 | `cpu.gesvd.f64` | `2382×834` | `dgesdd_leg` | `85.95` | `75.02` | **`1.146×`** | `recon=0.015 orth=0.46` |
| 7 | `cpu.gesvd.f64` | `408×2907` | `dgesdd$NEW` | `36.44` | `27.66` | **`1.317×`** | `recon=0.011 orth=0.25` |
| 8 | `cpu.gesvd.f64` | `1110×879` | `dgesdd_leg` | `63.23` | `51.56` | **`1.226×`** | `recon=0.028 orth=0.75` |
| 9 | `gpu.syevd.f32` | `1325` | `ssyevd$NEW` | `61.19` | `45.73` | **`1.338×`** | `recon=0.017 orth=0.62` |
| 10 | `gpu.syevd.f32` | `1577` | `ssyevd_leg` | `90.52` | `51.49` | **`1.758×`** | `recon=0.015 orth=0.58` |
| 11 | `gpu.syevd.f32` | `1918` | `ssyevd_leg` | `150.86` | `74.93` | **`2.013×`** | `recon=0.014 orth=0.59` |
| 12 | `eigen.hetero.syevd.f32` | `2508` | `ssyevd_leg` | `290.76` | `134.33` | **`2.164×`** | `recon=0.012 orth=0.59` |
| 13 | `eigen.hetero.syevd.f32` | `1361` | `ssyevd_leg` | `64.16` | `39.36` | **`1.630×`** | `recon=0.017 orth=0.62` |
| 14 | `eigen.hetero.syevd.f32` | `2766` | `ssyevd_leg` | `383.23` | `205.87` | **`1.861×`** | `recon=0.012 orth=0.61` |
| 15 | `eigen.hetero.gesvd.f32` | `1350×1350` | `sgesdd$NEW` | `100.28` | `68.68` | **`1.460×`** | `recon=0.019 orth=0.62` |
| 16 | `eigen.hetero.gesvd.f32` | `2083×822` | `sgesdd_leg` | `51.61` | `41.01` | **`1.258×`** | `recon=0.011 orth=0.29` |
| 17 | `eigen.hetero.gesvd.f32` | `606×3785` | `sgesdd$NEW` | `70.35` | `32.87` | **`2.140×`** | `recon=0.0066 orth=0.18` |
| 18 | `eigen.hetero.rsvd.f32` | `3462×5931×96` | `cblas+lapack` | `34.41` | `27.29` | **`1.261×`** | `recon=0.0022 orth=0.015` |
| 19 | `eigen.hetero.rsvd.f32` | `3435×5267×56` | `cblas+lapack` | `20.92` | `19.54` | **`1.071×`** | `recon=0.0023 orth=0.0096` |
| 20 | `eigen.hetero.rsvd.f32` | `4750×4961×40` | `cblas+lapack` | `16.82` | `15.90` | **`1.058×`** | `recon=0.0022 orth=0.0017` |

---

## 30-Second Sustained Thermal Holds

Continuous 30-second execution loops (fresh input copy outside timing on every iteration, pure-double backward-stability verification after the final iteration) show zero thermal throttling regression:

| Workload | Iterations (`30s`) | Early `0–10s` (`ms`) | Mid `10–20s` (`ms`) | Late `20–30s` (`ms`) | Overall Median (`ms`) | Drift (`late vs early`) | Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `cpu.syevd.f64 2048` | `177` | `168.60` | `168.30` | `169.83` | `168.85` | **`+0.73%`** | `pass` |
| `eigen.hetero.syevd.f32 3072` | `135` | `238.45` | `224.53` | `218.49` | `223.65` | **`-8.37%`** | `pass` |
| `eigen.hetero.rsvd.f32 4096×4096×128` | `827` | `36.38` | `36.16` | `36.20` | `36.24` | **`-0.49%`** | `pass` |

---

## Verification & Numerical Stability (`tests/test_eigen.m`)

- **API & Boundary Validation:** Null pointers, zero dimensions, invalid `rank`, invalid enums, undersized `lda`/`ldu`/`ldvt`, `threads > BM_SME_MAX_THREADS`, `size_t` overflow guards, `u/vt == NULL` permitted for `BM_EIGEN_VALUES_ONLY` and rejected for `BM_EIGEN_VECTORS`, `device == NULL && queue != NULL` deriving `q.device`, mismatched `q.device != dev` returning `BM_ERR_ARG`, undersized `MTLBuffer` rejection, and `MTLStorageModePrivate` acceptance on `GPU`/`AUTO` with strict `BM_ERR_ARG` rejection across every active buffer slot on `CPU`/`HETERO`.
- **Adversarial & Backward-Stability Coverage (`n = 1..513`):** Pure-double 100%-element residual (`<= 10`) and orthogonality (`<= 10`) checks across `FP64`/`FP32`, `LOWER`/`UPPER` (with unread opposite triangle poisoned with `NaN`), identity, zero, diagonal, rank-1, Wilkinson `W_65`, clustered (`1e-12`/`1e-5`), `4×` repeated degenerate eigenvalues, extreme scaling (`1e±120` `FP64`, `1e±15` `FP32`), ill-conditioned `GESVD` (`kappa = 10^10` `FP64`, `10^5` `FP32`) matching `$NEWLAPACK` `dgesdd$`/`sgesdd$`, exact rank-`r` and `<= 1.05 * sigma_{r+1}` spectral-decay `RSVD`, GPU/HETERO parity up to `1024×1024` with odd `lda`, and 4-thread CPU + 4-caller shared-handle TSan concurrency stress (**0 races**).
- **Verifier Integrity:** All `12 / 12` `--corrupt ours|base` probes across the 6 `bm vs` cases exit with `rc = 1`.
