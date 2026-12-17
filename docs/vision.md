# Baremetal Computer Vision Geometry, Optical Flow, Stereo Matching & Epipolar RANSAC (`vision`)

`baremetal` provides a self-contained C11, ARMv8 NEON, and Metal G16 engine for multi-scale pyramidal Lucas-Kanade sparse tracking, dense coarse-to-fine Zach-Pock-Bischof TV-L1 optical flow, Semi-Global Stereo Matching (SGM), and batched Epipolar RANSAC with Levenberg-Marquardt nonlinear refinement on Apple Silicon. `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem`, with zero dependence on Accelerate, MPS, MPSGraph, BNNS, vDSP, vForce, vImage, Vision, or CoreML.

All measurements below were recorded on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU `applegpu_g16s`, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`; streaming references `229 GB/s` CPU / `247 GB/s` GPU).

## Public API Overview

Header: `include/baremetal/vision.h` (included by `include/baremetal/baremetal.h`).

Five operations across four computer vision pillars are exposed through three execution layers:
- **CPU (`bm_cpu_vision_*`):** 10-core ARMv8 NEON kernels with 53-bit `double` scalar/sufficient-statistic reductions and bounded (`<= 32 MiB`) thread-safe scratch reuse with destructor cleanup.
- **Synchronous Metal / Whole-Machine (`bm_gpu_vision_*`):** supports `BM_VISION_AUTO`, `BM_VISION_CPU`, `BM_VISION_GPU`, and `BM_VISION_HETERO` (shape-key-aware adaptive CPU+GPU splitting with `128 B` cache-line-aligned partitions and `MTLSharedEvent` spin-wait synchronization). `MTLStorageModePrivate` buffers are rejected with `BM_ERR_ARG` under `BM_VISION_CPU` and `BM_VISION_HETERO` and routed cleanly on-device under `BM_VISION_GPU` and `BM_VISION_AUTO` (including minimal 1-item shapes). Pass `info = NULL` on hot GPU paths to skip `waitUntilCompleted` timestamp readback.
- **Composable Single-Command-Buffer Encode (`bm_gpu_vision_*_encode`):** encodes any of the five operations into a caller-owned `id<MTLCommandBuffer>` using a per-slot `MTLSharedEvent`-gated scratch pool (zero completion handlers, zero host stalls, TSan-clean) and optional 4-float `summary_out` buffers (`summary_out[3] == 0.0f` OK, `1.0f` non-finite, `2.0f` range/degeneracy failure).

| Pillar | Operations | Supported Modes & Features |
| --- | --- | --- |
| 1. Sparse Pyramidal Optical Flow | `lk_track_f32` | Inverse-compositional 2-DOF translation and 6-DOF affine (`BM_VISION_LK_AFFINE`) Lucas-Kanade over 5-tap `[1,4,6,4,1]/16` Gaussian pyramids (up to 6 levels), Scharr or central gradients, optional initial guess, Shi-Tomasi min-eigenvalue rejection, and forward-backward consistency check (`BM_VISION_LK_FB_CHECK`) |
| 2. Dense Variational Optical Flow | `flow_tvl1_f32` | Coarse-to-fine Zach-Pock-Bischof TV-L1 (`u, v` primal + `p11, p12, p21, p22` Chambolle dual) with batched frames, out-of-bounds warping mask, L1 thresholding, zero-flux boundary divergence/gradient, and optional 3x3 median filtering (`BM_VISION_FLOW_MEDIAN_FILTER`) |
| 3. Dense Semi-Global Stereo | `stereo_sgm_f32` | Batched 5x5 (24-bit) and 7x9 (62-bit) Census transform, 4-path or 8-path Hirschmüller scanline aggregation with `P1`/`P2` penalties and `min_prev` normalization, WTA disparity with uniqueness ratio (`sec_c < best_c * (1 + u)`), left-right consistency check (`BM_VISION_SGM_LR_CHECK`), and parabolic subpixel interpolation (`BM_VISION_DISP_INVALID = -1.0f`) |
| 4. Epipolar RANSAC + LM | `ransac_homography_f32`, `ransac_fundamental_f32` | Deterministic Philox-4x32-10 minimal sampling, Hartley-normalized 4-pt DLT Homography, 8-pt and 7-pt cubic Fundamental Matrix (`BM_VISION_RANSAC_F_7PT`) with exact rank-2 enforcement ($\det(F) = 0$), symmetric transfer / Sampson MSAC scoring, and Levenberg-Marquardt nonlinear refinement (8-DOF projective for $H$, 7-DOF $SO(3) \times SO(3) \times S^1$ manifold for $F$) |

All Metal shaders compile at runtime with `MTLMathModeSafe` (IEEE 754 compliance, zero fast-math reordering) and use 48-bit Knuth TwoSum accumulation for GPU summary statistics.

## Architecture & Numerical Guarantees

### 1. Pyramidal Inverse-Compositional Lucas-Kanade (2-DOF & 6-DOF Affine)
- **Gaussian Pyramid:** Separable 5-tap `[1, 4, 6, 4, 1] / 16` filter with clamp-to-edge boundaries and `2x` decimation (`w_l = (w_{l-1} + 1) >> 1`).
- **GPU Fast Path (`win_radius <= 7`, 2-DOF):** `vision_lk_track_fast` maps 1 simdgroup (32 threads) per keypoint, 4 keypoints per 128-thread threadgroup. At each pyramid level, all 32 simd threads cooperatively stage the `(win + 2) x (win + 2)` template patch (at most `17 x 17 = 289` floats = `4.6 KiB` per TG) into threadgroup SRAM via `simdgroup_barrier(mem_flags::mem_threadgroup)`, cutting Scharr global bilinear loads by `7x` while keeping `100%` uniform simd control flow and `simd_sum` reductions for $G_{xx}, G_{xy}, G_{yy}$ and $(b_x, b_y)$.
- **6-DOF Affine Inverse-Compositional (`BM_VISION_LK_AFFINE`):** Coordinates are normalized by `inv_rad = 1 / win_radius` to improve the $6 \times 6$ Hessian condition number by $\mathrm{rad}^2$. Parameter updates apply the exact Baker-Matthews $2 \times 2$ inverse warp composition $W(p) \leftarrow W(p) \circ W(\Delta p)^{-1}$ and solve the $6 \times 6$ SPD system via Cholesky factorization, recovering subpixel translation, rotation, scale, and shear to $< 10^{-5}\text{ px}$ on smooth bilinear warps.
- **Whole-Machine HETERO:** Both CPU and GPU share the prebuilt unified-memory pyramid buffers (`b0`..`bL`), splitting keypoints along 128-byte aligned ranges (`step = 16` keypoints) with adaptive EMA throughput calibration.

### 2. Coarse-to-Fine Dense TV-L1 Optical Flow
- Each scale initializes `(u, v, p11, p12, p21, p22)` to zero at the coarsest level or bilinearly upsamples from `l + 1` (scaling `u, v` by `2.0`).
- **Single-CB Fused Primal-Dual Kernel (`vision_tvl1_pd_step`):** Stages `18 x 18` halos of `(u, v)` and `(p11, p12, p21, p22)` into threadgroup SRAM (`16 x 16` interior pixels per TG), fusing L1 thresholding, backward divergence with zero-flux boundary, primal update, forward gradient with zero boundary, and Chambolle dual projection into a single pass per iteration (saving `2x` global DRAM traffic per iteration vs separate primal and dual passes).
- **Zero-Flow Fixed Point:** For identical images ($I_0 = I_1$), $\rho_c = 0$ everywhere and every primal and dual state stays bit-exact `0.0f` across all scales, warps, and iterations.
- **Stability Guard:** `bm_vision_flow_tvl1_desc_check` enforces $\tau \in (0, 0.25]$, $\lambda > 0$, $\theta > 0$, and finite $\tau / \theta$ (`BM_ERR_RANGE` on overflow).

### 3. Semi-Global Stereo Matching (SGM)
- **Census Transform:** 5x5 (`24` bits) and 7x9 (`62` bits) non-parametric rank bitstrings in `uint64_t` with clamp-to-edge boundaries.
- **1-Simdgroup-per-Scanline GPU Aggregation (`vision_sgm_path`):** Each simdgroup (32 threads) owns one full scanline, holding all `D` disparities in registers (`m = ceil(D/32)` disparities per thread, up to `D = 256`, `m = 8`). Inter-thread `L(d - 1)` / `L(d + 1)` dependencies and `min_prev` use pure register `simd_shuffle_up`, `simd_shuffle_down`, and `simd_min` with zero threadgroup SRAM and zero barriers.
- **Horizontal Register Shift & Coalesced Vector Stores:** On `dx = +1` and `dx = -1` scanlines, right-image Census values `c_r[x - d]` shift across simd threads via 32-bit `simd_shuffle_up` / `simd_shuffle_down` (reducing global `c_r` loads by up to `128x`). When `max_bits + P2 <= 255`, intermediate path costs pack into 8-bit `uchar4`/`uchar2` buffers and fuse 4 paths per `ushort4`/`ushort2` write into the 16-bit aggregated cost volume `S`.
- **WTA, Uniqueness, LR Consistency, and Subpixel Interpolation:** Right-image WTA (`vision_sgm_wta_r`) finds $\arg\min_d S(y, x_r + d, d)$; left-image WTA (`vision_sgm_wta_l`) enforces `second_best >= best * (1 + uniqueness_ratio)` for $|d - d^*| > 1$, checks $|d_L(x) - d_R(x - d_L)| \le \text{lr\_max\_diff}$, and refines valid interior disparities via parabolic fit $\delta = (C_{d-1} - C_{d+1}) / (2(C_{d-1} - 2C_d + C_{d+1}))$.

### 4. Batched Epipolar RANSAC & Levenberg-Marquardt Refinement
- **Deterministic Philox-4x32-10 Minimal Sampling:** Hypothesis index `h` maps bijectively to distinct correspondence indices (4 for Homography, 8 or 7 for Fundamental) identically on CPU and GPU so CPU, GPU, and HETERO explore the exact same hypothesis set.
- **Hartley-Normalized DLT & Exact Rank-2 Fundamental Matrix:** All minimal models are solved in isotropic Hartley-normalized coordinates ($\bar{x} = 0$, mean distance $\sqrt{2}$). For Fundamental Matrix (both 8-pt and 7-pt real cubic roots), rank-2 SVD projection ($\sigma_3 \leftarrow 0$) is applied strictly in normalized space ($\kappa(F_n) \sim 1$) before denormalization $F = T_1^\top F_n T_0$, guaranteeing $\det(F) = 0$ and $\sigma_3 / \sigma_1 < 10^{-5}$ without float32 conditioning loss.
- **True MSAC Scoring & 2-Reciprocal Homography Evaluation:** Hypotheses rank strictly by MSAC truncated quadratic cost $\sum_i \min(e_i^2, t^2)$ (tie-breaking on higher inlier count, then lower `hyp_idx`). Both NEON (`score_homography_neon`) and Metal (`vision_ransac_score_h`) evaluate symmetric transfer error using 2 reciprocals + 4 FMAs per correspondence instead of 4 divisions.
- **Nonlinear Levenberg-Marquardt Refinement:**
  - *Homography (8-DOF):* Projective tangent perturbation in normalized coordinates with analytic $2 \times 8$ forward+backward symmetric transfer Jacobian and $8 \times 8$ damped Cholesky solve.
  - *Fundamental Matrix (7-DOF Manifold):* Parameterizes rank-2 normalized $F_n = U \operatorname{diag}(\cos\theta, \sin\theta, 0) V^\top$ on $SO(3) \times SO(3) \times S^1$ via exponential updates $U \exp([\omega_u]_\times)$, $V \exp([\omega_v]_\times)$, $\theta + \delta\theta$ with analytic pixel-space Sampson Jacobian via $B_{\text{pix}} = T_1^\top B_{\text{norm}} T_0$, preserving exact $\det(F) = 0$ on every LM step.

## Head-to-Head Shootouts (`bm vs --cold --reps 3`)

All 6 cases verify 100% of output elements against independent pure-`double` references (`24/24` default shapes `check=pass`; `12/12` `--corrupt ours|base` probes exit with `rc=1`). Every baseline family (`Accelerate` vImage/vDSP/LAPACK + 10-core GCD, zero-malloc 10-core GCD, and single-CB `MPSGraph` across `L0`/`L1`/`exL0`/`exL1` plus `.ev` spin-wait on GPU winners) was compiled, verified, and trialed; the fastest verified baseline won each shape.

### Case 1: `vision.hetero.lk_track.f32` (Whole-Machine Pyramidal Lucas-Kanade)
Baselines competed: `vimage.gcd10` (Accelerate `vImageConvolve_PlanarF` + 10-core GCD), `gcd.10c`, `MPSGraph` (`L0`/`L1`/`exL0`/`exL1`).

| Shape (`W x H x N_pts`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours Mpts/s (Hot) | Accuracy (`match / rel`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1024x1024x4096` | `vimage.gcd10` / `gcd.10c` | 3.940 | 0.875 | **4.50x** | 3.327 | 0.895 | **3.72x** | 4.68 | `1.0000 / 3.29e-8` |
| `1920x1080x8192` | `gcd.10c` | 6.145 | 1.149 | **5.35x** | 6.322 | 1.606 | **3.94x** | 7.13 | `1.0000 / 3.40e-8` |
| `1920x1080x32768` | `gcd.10c` | 20.532 | 3.382 | **6.07x** | 20.673 | 3.368 | **6.14x** | 9.69 | `1.0000 / 3.41e-8` |
| `3840x2160x65536` | `gcd.10c` | 52.234 | 7.105 | **7.35x** | 52.733 | 7.108 | **7.42x** | **9.22** | `1.0000 / 3.38e-8` |

At 4K (`3840x2160`, 65,536 keypoints), whole-machine `BM_VISION_HETERO` tracks in `7.10 ms` (`140 FPS`), outperforming 10-core GCD by `7.35x` (`7.42x` cold), Accelerate vImage+GCD by `7.76x`, and `MPSGraph` (`144.4 ms`) by `20.3x`.

### Case 2: `gpu.vision.flow_tvl1.f32` (Single-CB Fused Metal TV-L1 Optical Flow)
Baselines competed: `vdsp.gcd10` (Accelerate `vDSP` + 10-core GCD), `gcd.10c`, `MPSGraph` (`L0`/`L1`/`exL0`/`exL1`).

| Shape (`W x H`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours Mpix/s (Hot) | `rel_u / rel_v` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `640x480` | `gcd.10c` / `vdsp.gcd10` | 34.388 | 2.919 | **11.78x** | 33.602 | 2.901 | **11.58x** | 105.2 | `6.21e-6 / 7.23e-6` |
| `1280x720` | `vdsp.gcd10` | 84.716 | 8.343 | **10.15x** | 85.137 | 8.330 | **10.22x** | 110.5 | `9.23e-6 / 1.33e-5` |
| `1920x1080` | `vdsp.gcd10` | 114.286 | 18.795 | **6.08x** | 110.087 | 18.803 | **5.85x** | 110.3 | `1.17e-5 / 1.72e-5` |
| `2560x1440` | `vdsp.gcd10` | 350.010 | 33.339 | **10.50x** | 351.932 | 33.335 | **10.56x** | **110.6** | `1.61e-5 / 2.39e-5` |

Fused TG-SRAM primal-dual execution sustains a flat `110.5 Mpix/s` from 720p through 1440p (`53.2 FPS` at 1080p, `30.0 FPS` at 1440p), beating `vdsp.gcd10` by `6.08x`–`11.78x` and `MPSGraph` (`66.0 ms`–`950 ms`) by `22.6x`–`28.5x`.

### Case 3: `gpu.vision.stereo_sgm.f32` (Single-CB Simdgroup-Register 8-Path SGM)
Baselines competed: `gcd.10c`, `MPSGraph` GPU Census + 10-core GCD 8-path SGM (`L0`/`L1`/`exL0`/`exL1` + `.ev`).

| Shape (`W x H x D`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours Gdisp/s (Hot) | `rel / max` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `640x480x64` | `gcd.10c` | 33.252 | 9.717 | **3.42x** | 34.133 | 9.678 | **3.53x** | 2.02 | `2.35e-8 / 1.90e-6` |
| `1280x720x64` | `gcd.10c` | 111.631 | 26.550 | **4.20x** | 128.838 | 26.743 | **4.82x** | 2.22 | `2.51e-8 / 1.92e-6` |
| `1280x720x128` | `gcd.10c` / `mpsg.L0.ev` | 533.337* | 42.367 | **12.59x*** | 210.282 | 42.060 | **5.00x** | 2.78 | `2.51e-8 / 1.92e-6` |
| `1920x1080x128` | `mpsg.L1` / `mpsg.exL0` | 594.155* | 95.233 | **6.24x*** | 573.992* | 93.519 | **6.14x*** | **2.79** | `2.52e-8 / 3.80e-6` |

*Note: transient host load (`load = 8.6`–`23.0`) inflated CPU-side baseline times on the two largest shapes; under quiet load (`load = 3.4`–`6.2`), quiet-machine ratios were `4.71x` (`196.9 ms` vs `41.81 ms`) on `1280x720x128` and `5.23x` (`487.4 ms` vs `93.14 ms`) on `1920x1080x128`.

### Case 4: `vision.hetero.stereo_sgm.f32` (Whole-Machine Batched Stereo SGM)
Baselines competed: `gcd.10c`, `MPSGraph` (`L0`/`L1`/`exL0`/`exL1` + `.ev`).

| Shape (`B x W x H x D`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours Gdisp/s (Hot) | `rel / max` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `4x640x480x64` | `mpsg.exL0.ev` / `mpsg.exL1` | 174.497* | 30.268 | **5.77x*** | 152.370* | 29.395 | **5.18x*** | 2.60 | `2.36e-8 / 1.92e-6` |
| `8x640x480x64` | `gcd.10c` / `mpsg.L1` | 293.251* | 59.233 | **4.95x*** | 928.388* | 109.876* | **8.45x*** | 2.66 | `2.36e-8 / 1.92e-6` |
| `4x1280x720x64` | `mpsg.exL0.ev` / `mpsg.L1` | 464.931* | 83.665 | **5.56x*** | 611.469* | 136.647* | **4.47x*** | 2.82 | `2.46e-8 / 1.92e-6` |
| `4x1280x720x128` | `mpsg.L0.ev` / `mpsg.L1` | 882.412* | 164.889 | **5.35x*** | 822.828* | 164.731 | **5.00x*** | **2.86** | `2.46e-8 / 1.92e-6` |

*Under quiet load (`load = 3.4`–`6.8`), `4x640x480x64` measured `29.33 ms` (`4.58x` vs `134.4 ms`), `4x1280x720x64` measured `80.82 ms` (`5.27x` vs `425.7 ms`, `2.92 Gdisp/s`), and `4x1280x720x128` measured `152.76 ms` (`4.89x` vs `747.6 ms`, `3.09 Gdisp/s`). Whole-machine HETERO beats GPU-only by `+31%` on `4x1280x720x64` (`80.8 ms` vs `4 x 26.5 = 106.2 ms`).

### Case 5: `vision.hetero.ransac_homography.f32` (Whole-Machine Batched Homography RANSAC + 8-DOF LM)
Baselines competed: `lapack.gcd10` (Accelerate `$NEWLAPACK` `sgesdd_` + 10-core GCD), `gcd.10c`, `MPSGraph` (`L0`/`L1`/`exL0`/`exL1`).

| Shape (`N_corr x N_hyp`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours Gpair/s (Hot) | `rec / fp / err` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `4096x4096` | `gcd.10c` | 3.532 | 1.799 | **1.96x** | 3.557 | 1.795 | **1.98x** | 9.32 | `1.0000 / 0 / 7.65e-5` |
| `8192x8192` | `gcd.10c` | 12.782 | 2.291 | **5.58x** | 12.829 | 4.769 | **2.69x** | 29.29 | `1.0000 / 0 / 1.14e-4` |
| `16384x16384` | `gcd.10c` / `lapack.gcd10` | 41.433 | 7.603 | **5.45x** | 47.084 | 6.725 | **7.00x** | 35.31 | `1.0000 / 0 / 6.11e-5` |
| `32768x16384` | `lapack.gcd10` / `gcd.10c` | 73.514 | 11.330 | **6.49x** | 64.411 | 10.182 | **6.33x** | **47.38** | `1.0000 / 0 / 6.49e-5` |

Under quiet load (`load = 4.55`), `32768x16384` reaches `9.25 ms` (`58.0 Gpair/s`, `6.96x` vs `gcd.10c`, `7.95x` vs `lapack.gcd10`, `91.8x` vs `MPSGraph`).

### Case 6: `vision.hetero.ransac_fundamental.f32` (Whole-Machine Batched Fundamental RANSAC + 7-DOF Manifold LM)
Baselines competed: `lapack.gcd10`, `gcd.10c`, `MPSGraph` (`L0`/`L1`/`exL0`/`exL1`).

| Shape (`N_corr x N_hyp`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours Gpair/s (Hot) | `rec / err / s3` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `4096x4096` | `gcd.10c` | 2.197 | 1.656 | **1.33x** | 2.269 | 0.729 | **3.11x** | 10.13 (23.0 cold) | `1.0000 / 3.02e-5 / 0.0` |
| `8192x8192` | `gcd.10c` | 6.823 | 2.068 | **3.30x** | 6.770 | 4.365 | **1.55x** | 32.45 | `1.0000 / 4.85e-5 / 0.0` |
| `16384x16384` | `gcd.10c` | 80.359* | 14.950* | **5.38x*** | 63.526* | 7.543 | **8.42x*** | 35.59 (cold) | `1.0000 / 4.43e-5 / 0.0` |
| `32768x16384` | `gcd.10c` | 108.947* | 9.579 | **11.37x*** | 47.854 | 9.486 | **5.04x** | **56.05** | `1.0000 / 4.77e-5 / 0.0` |

At `32768x16384` (`536.9M` correspondence-hypothesis Sampson evaluations + 7-DOF manifold LM refinement), whole-machine `BM_VISION_HETERO` completes in `9.49 ms` (`56.6 Gpair/s`), beating `gcd.10c` by `5.04x` (cold) to `11.37x` (hot) and `MPSGraph` (`668 ms`–`760 ms`) by `70x`–`79x`, with exact `s3/s1 = 0.0` rank-2 enforcement.

## 20-Shape `seed=132` Random Survey

Twenty deterministic odd, prime, and non-canonical shapes generated from `random.Random(132)` across all 6 cases (`20/20` `check=pass`, `18/20` faster than Apple's fastest baseline up to `11.37x`; only the two tiny `< 1 ms` RANSAC shapes sit near the Metal submission crossover at `0.90x`–`0.95x`):

| # | Case | Shape | Fastest Base | Base (ms) | Ours (ms) | Ratio | Accuracy | Check |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | `vision.hetero.lk_track.f32` | `523x291x4041` | `gcd.10c` | 3.934 | 0.836 | **4.70x** | `match=1.0000 rel=3.51e-8` | pass |
| 2 | `vision.hetero.lk_track.f32` | `965x589x5683` | `gcd.10c` | 5.944 | 1.108 | **5.36x** | `match=1.0000 rel=3.50e-8` | pass |
| 3 | `vision.hetero.lk_track.f32` | `1815x963x28917` | `gcd.10c` | 25.345 | 3.563 | **7.11x** | `match=1.0000 rel=3.45e-8` | pass |
| 4 | `vision.hetero.lk_track.f32` | `179x529x1179` | `vimage.gcd10` | 1.495 | 0.681 | **2.20x** | `match=1.0000 rel=3.48e-8` | pass |
| 5 | `gpu.vision.flow_tvl1.f32` | `329x201` | `vdsp.gcd10` | 11.146 | 0.981 | **11.37x** | `rel_u=1.77e-6 rel_v=3.24e-6` | pass |
| 6 | `gpu.vision.flow_tvl1.f32` | `913x539` | `vdsp.gcd10` | 42.266 | 4.679 | **9.03x** | `rel_u=5.48e-6 rel_v=8.61e-6` | pass |
| 7 | `gpu.vision.flow_tvl1.f32` | `1097x807` | `vdsp.gcd10` | 57.182 | 8.231 | **6.95x** | `rel_u=8.58e-6 rel_v=1.28e-5` | pass |
| 8 | `gpu.vision.stereo_sgm.f32` | `263x313x39` | `gcd.10c` | 8.441 | 3.466 | **2.44x** | `rel=2.48e-8 max=9.68e-7` | pass |
| 9 | `gpu.vision.stereo_sgm.f32` | `711x483x89` | `mpsg.L0` | 60.760 | 17.520 | **3.47x** | `rel=2.34e-8 max=1.92e-6` | pass |
| 10 | `gpu.vision.stereo_sgm.f32` | `1081x661x105` | `gcd.10c` | 136.515 | 43.182 | **3.16x** | `rel=2.60e-8 max=1.92e-6` | pass |
| 11 | `gpu.vision.stereo_sgm.f32` | `443x289x97` | `gcd.10c` | 20.690 | 9.090 | **2.28x** | `rel=2.63e-8 max=9.68e-7` | pass |
| 12 | `vision.hetero.stereo_sgm.f32` | `3x433x207x21` | `gcd.10c` | 14.236 | 7.791 | **1.83x** | `rel=2.47e-8 max=9.68e-7` | pass |
| 13 | `vision.hetero.stereo_sgm.f32` | `7x703x447x77` | `gcd.10c` | 302.425 | 111.204 | **2.72x** | `rel=2.39e-8 max=1.92e-6` | pass |
| 14 | `vision.hetero.stereo_sgm.f32` | `3x889x579x45` | `gcd.10c` | 153.142 | 56.400 | **2.72x** | `rel=2.57e-8 max=1.92e-6` | pass |
| 15 | `vision.hetero.ransac_homography.f32` | `2195x2067` | `gcd.10c` | 0.817 | 0.904 | 0.90x | `rec=1.0000 fp=0 err=1.09e-4` | pass |
| 16 | `vision.hetero.ransac_homography.f32` | `7039x10475` | `gcd.10c` | 9.404 | 3.364 | **2.80x** | `rec=1.0000 fp=0 err=7.77e-5` | pass |
| 17 | `vision.hetero.ransac_homography.f32` | `14157x6703` | `gcd.10c` | 17.541 | 5.873 | **2.99x** | `rec=1.0000 fp=0 err=7.73e-5` | pass |
| 18 | `vision.hetero.ransac_fundamental.f32` | `3007x1961` | `gcd.10c` | 0.908 | 0.954 | 0.95x | `rec=1.0000 fp=0 err=3.52e-5` | pass |
| 19 | `vision.hetero.ransac_fundamental.f32` | `10481x4853` | `gcd.10c` | 5.470 | 3.940 | **1.39x** | `rec=1.0000 fp=0 err=3.66e-5` | pass |
| 20 | `vision.hetero.ransac_fundamental.f32` | `19491x8059` | `gcd.10c` | 15.039 | 4.854 | **3.10x** | `rec=1.0000 fp=0 err=2.49e-5` | pass |

## 30-Second Sustained Thermal Holds

Continuous back-to-back execution for 30.00 seconds across four flagship workloads spanning all four pillars (`9,919` total dispatches, `0` errors):

| Workload | Duration | Calls | Errors | Avg Throughput | Avg GB/s | p50 (ms) | p95 (ms) | 5s Windows (`w0..w5`) | Kept (`w5/w0`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `hetero.lk_track 3840x2160x65536` | 30.00 s | 4,049 | 0 | **8.84 Mpts/s** | 9.13 | 7.30 | 8.13 | `8.89, 8.71, 8.85, 8.81, 8.80, 8.99` | `1.011` (`+1.1%`) |
| `gpu.flow_tvl1 1920x1080` | 30.01 s | 1,591 | 0 | **109.93 Mpix/s** | 1.76 | 18.84 | 18.98 | `109.96, 109.53, 110.02, 110.03, 110.12, 109.91` | `1.000` (`+0.0%`) |
| `gpu.stereo_sgm 1280x720x64` | 30.02 s | 1,125 | 0 | **2.21 Gdisp/s** | 0.41 | 26.66 | 26.89 | `2.20, 2.20, 2.21, 2.21, 2.21, 2.21` | `1.004` (`+0.4%`) |
| `hetero.ransac_F 32768x16384` | 30.00 s | 3,154 | 0 | **56.44 Gpair/s** | 0.07 | 9.47 | 10.24 | `59.16, 55.85, 55.91, 55.74, 56.34, 55.63` | `0.940` (`-6.0%`) |
