# Whole-Machine Baremetal Wavelet Lifting & CS-MRI Reconstruction Engine (`wavelet`)

`libbaremetal` provides a self-contained, Apple-compute-free multi-level lifting-scheme 1D/2D/3D Discrete Wavelet Transform (DWT/IDWT), single-command-buffer 2D wavelet denoiser, and single-command-buffer FISTA compressive-sensing MRI (CS-MRI) reconstruction engine across all compute resources of Apple Silicon.

## Hardware Target & Linkage Guarantees

- **Reference machine:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core G16 Metal GPU (`applegpu_g16s`), 24 GiB LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references).
- **Zero Apple compute dependencies in `libbaremetal.dylib`:** `otool -L` and `nm -u` link only `Foundation`, `Metal`, `IOKit`, and `libSystem` — zero calls to `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML`.
- **Streaming-mode safety:** CPU routines run in normal-mode ARM64 NEON (`vld2q_f32`/`vst2q_f32` deinterleave/interleave lifting and cache-blocked vertical strips); `tests/check_streaming.sh` verifies zero SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `test_wavelet`.
- **Metal 3.1 safe math:** All 49 GPU kernels compile at runtime with `MTLLanguageVersion3_1` and `MTLMathModeSafe`, pre-check exact `pso.maxTotalThreadsPerThreadgroup` limits before encoding, and pre-allocate all host and GPU scratch before opening any `MTLCommandBuffer`.

## Supported Transforms & Mathematical Proofs

| Family | Filter / Lifting Structure | Scaling | Vanishing Moments | Boundary Modes |
| --- | --- | --- | --- | --- |
| `BM_WAVELET_HAAR` | Orthonormal 2-tap lifting (`1/sqrt(2)`, odd tail preserved) | `1/sqrt(2)` | 1 (deg 0) | `SYMMETRIC`, `PERIODIC` |
| `BM_WAVELET_CDF53` | JPEG 2000 symmetric biorthogonal (`alpha = -0.5`, `beta = 0.25`) | `1.0` | 2 (deg 0–1) | `SYMMETRIC`, `PERIODIC` |
| `BM_WAVELET_CDF97` | Daubechies-Sweldens 4-step lifting (`alpha=-1.58613434`, `beta=-0.05298012`, `gamma=0.88291108`, `delta=0.44350685`) | `K_L = 1.14960440`, `K_H = 0.86986445` | 4 (deg 0–3) | `SYMMETRIC`, `PERIODIC` |
| `BM_WAVELET_DB4` | Orthogonal 3-step Daubechies-4 lifting (`c0=sqrt(3)`, `c1=sqrt(3)/4`, `c2=(sqrt(3)-2)/4`) | `K_L = (sqrt(3)-1)/sqrt(2)`, `K_H = (sqrt(3)+1)/sqrt(2)` | 2 (deg 0–1) | `SYMMETRIC`, `PERIODIC` |

Verified by `test_wavelet` (CPU) and `wavelet_hw` (GPU/HETERO/`_encode`):
- **Pure-`double` parity:** `rel_l2 < 1e-5` on 1D, 2D, and 3D transforms across all 4 families, both boundary modes, arbitrary `levels >= 1`, odd/prime lengths, and exact in-place buffers.
- **Exact perfect reconstruction:** `IDWT(DWT(x)) == x` to `rel_l2 < 1e-5` across 1D, 2D, and 3D transforms (both out-of-place and exact in-place).
- **Parseval energy conservation:** `| ||DWT(x)||_2^2 - ||x||_2^2 | / ||x||_2^2 < 1e-5` for orthogonal Haar (even and odd lengths) and DB4 (`PERIODIC`).
- **Vanishing-moment annihilation:** Detail coefficients vanish (`< 1e-4`) on degree-0 polynomials for all 4 families, degree-1 interior polynomials for CDF 5/3, CDF 9/7, and DB4, and degree-3 interior polynomials for CDF 9/7.
- **Denoising accuracy & PSNR proof:** Exact 3-pass IEEE-754 radix-select MAD estimator `sigma = median(|HH1|) / 0.6745` matches pure-`double` `qsort` median to `< 1e-4`; BayesShrink + Soft improves noisy phantom PSNR by `> +3.0 dB` across all 12 `(rule x thresh_mode)` combinations (`FIXED`, `VISUSHRINK`, `BAYESSHRINK`, `SURESHRINK` x `SOFT`, `HARD`, `GARROTE`).
- **CS-MRI reconstruction & KKT proof:** Single-command-buffer FISTA solves `min_x 0.5 ||M F x - y||_2^2 + lambda_w ||W x||_1 + lambda_tv TV(x)` matching pure-`double` FISTA to `rel_l2 < 1e-4`, decreasing the objective monotonically (`obj_final < obj_init`), recovering 4x variable-density undersampled phantoms to `PSNR > 30 dB` (`NMSE < 0.01`), and satisfying exact KKT subgradient optimality (`max_kkt < 1e-3`) on orthogonal DB4.

## Engine Architecture

1. **1D Multi-Level Lifting (`bm_{cpu,gpu}_wavelet_{dwt,idwt}_1d_f32`):**
   - **GPU Tier A (`cur_n <= 4096`):** Single threadgroup loads the signal into `16 KiB` SRAM and executes all decomposition levels in-SRAM, reading and writing DRAM once.
   - **GPU Tier B (`cur_n > 4096`):** Halo-extended (`HALO=4`) `1024`-sample tiled lifting with coalesced subband scatter.
   - **GPU Tier C (fallback):** Global polyphase lifting for arbitrary odd-periodic and symmetric-DB4 shapes.
   - **CPU:** 10-core normal-mode NEON `vld2q_f32`/`vst2q_f32` lifting with a bounded `<= 32 MiB` 4-slot scratch cache cleaned up at exit via `__attribute__((destructor))`.
2. **Fused Single-Pass 2D Tile Lifting (`bm_{cpu,gpu}_wavelet_{dwt,idwt}_2d_f32`):**
   - `32x64` output tile with 4-sample halo (`40x73` padded SRAM = `11.4 KiB` bank-conflict-free) executes horizontal lifting followed immediately by vertical lifting in threadgroup memory, eliminating intermediate row-to-column DRAM traffic.
   - Inverse tiles fuse on-the-fly subband shrinkage and zero-counting during tile loads for zero-pass-overhead denoising and CS-MRI proximal steps.
3. **3D Volumetric Lifting (`bm_{cpu,gpu}_wavelet_{dwt,idwt}_3d_f32`):**
   - Fuses XY slice lifting with coalesced `32Z x 32X` Z-pencil tiles (`40x33` SRAM = `5.2 KiB`) inside one command buffer.
   - Single-volume `BM_WAVELET_HETERO` splits Level-0 XY by 128B-disjoint Z-slabs and Level-0 Z by 128B-disjoint Y-slabs across the 20-core GPU and 10 P-cores.
4. **Single-CB Wavelet Denoiser (`bm_{cpu,gpu}_wavelet_denoise_2d_f32`):**
   - Chains multi-level 2D DWT, 3-pass exact radix-select `median(|HH1|)` (no sorting of `HH1` needed), Knuth double-float (`df_from_u32`) BayesShrink variance or 256-bin SureShrink risk minimization, and shrinkage-fused multi-level 2D IDWT in one `MTLCommandBuffer`.
5. **Single-CB FISTA CS-MRI (`bm_{cpu,gpu}_wavelet_cs_mri_f32`):**
   - Chains baremetal in-threadgroup radix-4/2 Cooley-Tukey 1D FFTs (dynamic `N*8` B threadgroup SRAM, width `clamp(N/4, 32, 256)`), `16x16` tiled transposes, fused `Col-FFT + Mask Residual + Col-IFFT`, fused `Row-IFFT + Gradient`, 3-level CDF-9/7 wavelet L1 proximal, optional Chambolle isotropic TV dual projection, and Nesterov momentum inside one `MTLCommandBuffer` with zero host synchronizations per iteration.
6. **Composable `_encode` APIs & Unified-Memory `BM_WAVELET_HETERO`:**
   - All 8 public `_encode` functions borrow per-slot `MTLSharedEvent`-fenced scratch buffers (zero `[cb addCompletedHandler:...]`), write 4-float summaries with distinct error codes (`1.0f` non-finite, `2.0f` range), and support `MTLStorageModePrivate` on `GPU`, `AUTO`, and `_encode` while rejecting `MTLStorageModePrivate` on `CPU` and `HETERO`.
   - `BM_WAVELET_HETERO` partitions work on strict 128B cache-line boundaries (`cacheline_step_u64`), runs shape-key-aware calibration (`cal_wait`), and routes small work onto CPU when adaptive `frac <= 0.0`.

## Head-to-Head `bm vs --cold` Benchmarks (Apple M4 Pro)

Every benchmark pre-allocates all inputs, outputs, and scratch outside timing, verifies 100% of elements on both sides against an independent pure-`double` reference (`check=pass`), and races against the fastest passing Apple baseline across `MPSGraph` (`L1`, `L0`, `exL1`, `exL0` with `.ev` shared-event spin-wait) and 10-core pre-allocated `Accelerate vDSP` / GCD. All 12 `--corrupt ours|base` checks exit `1` (`12/12`).

### 1. `wavelet.hetero.dwt1d_cdf97.f32` (4-Level Batched 1D CDF-9/7, Whole-Machine HETERO)

| Shape (`B x N`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Speedup | Cold Base (ms) | Cold Ours (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096x4096` | `10c.vDSP` (`MPSG`: `7.83 ms`) | 1.207 | 0.705 | **1.71x** | 1.222 | 0.697 | **1.75x** | **190.3 / 192.6** | `1.61e-7` |
| `8192x4096` | `10c.vDSP` (`MPSG`: `16.5 ms`) | 2.432 | 1.417 | **1.72x** | 2.436 | 1.590 | **1.53x** | **189.5 / 168.8** | `1.61e-7` |
| `16384x4096` | `10c.vDSP` (`MPSG`: `34.8 ms`) | 4.929 | 2.792 | **1.77x** | 4.934 | 2.841 | **1.74x** | **192.3 / 189.0** | `1.61e-7` |
| `4096x16384` | `10c.vDSP` (`MPSG`: `35.1 ms`) | 5.267 | 4.433 | **1.19x** | 5.279 | 4.389 | **1.20x** | **121.1 / 122.3** | `1.61e-7` |

### 2. `gpu.wavelet.dwt2d_cdf97.f32` (4-Level Fused-Tile 2D CDF-9/7, GPU)

| Shape (`H x W`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Speedup | Cold Base (ms) | Cold Ours (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024x1024` | `MPSG.L0/exL0.ev` | 1.015 | 0.355 | **2.86x** | 1.724 | 0.603 | **2.86x** | **23.6 / 13.9** | `1.93e-7` |
| `2048x2048` | `MPSG.L0/exL0.ev` | 2.356 | 0.441 | **5.34x** | 2.368 | 0.455 | **5.21x** | **76.0 / 73.8** | `1.92e-7` |
| `4096x4096` | `MPSG.exL0.ev` | 11.180 | 1.439 | **7.77x** | 11.093 | 1.452 | **7.64x** | **93.2 / 92.4** | `1.92e-7` |
| `8192x4096` | `MPSG.exL1/L0.ev` | 23.612 | 2.817 | **8.38x** | 23.596 | 2.822 | **8.36x** | **95.3 / 95.1** | `1.92e-7` |

### 3. `wavelet.hetero.dwt2d_batch.f32` (4-Level Batched 2D CDF-9/7, Whole-Machine HETERO)

| Shape (`B x H x W`) | Fastest Single-Device Base | Hot Base (ms) | Hot Ours (ms) | Hot Speedup | Cold Base (ms) | Cold Ours (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16x1024x1024` | `MPSG.exL0/exL1.ev` | 11.183 | 1.157 | **9.66x** | 11.156 | 1.127 | **9.90x** | **116.0 / 119.1** | `1.92e-7` |
| `32x1024x1024` | `MPSG.L0/exL1.ev` | 23.515 | 2.468 | **9.53x** | 23.538 | 2.462 | **9.56x** | **108.8 / 109.0** | `1.92e-7` |
| `64x1024x1024` | `MPSG.L1/L0.ev` | 48.568 | 5.118 | **9.49x** | 48.494 | 5.125 | **9.46x** | **104.9 / 104.8** | `1.92e-7` |
| `16x2048x2048` | `MPSG.exL1.ev` | 48.669 | 4.968 | **9.80x** | 48.662 | 4.966 | **9.80x** | **108.1 / 108.1** | `1.92e-7` |

### 4. `wavelet.hetero.dwt3d_cdf53.f32` (3-Level 3D Volumetric CDF-5/3, Whole-Machine HETERO)

| Shape (`D x H x W`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Speedup | Cold Base (ms) | Cold Ours (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `128x128x128` | `MPSG.exL0/L1.ev` | 1.160 | 0.467 | **2.48x** | 1.588 | 0.606 | **2.62x** | **35.9 / 27.7** | `5.75e-8` |
| `256x256x128` | `MPSG.L0/exL1.ev` | 4.874 | 0.962 | **5.06x** | 4.878 | 0.949 | **5.14x** | **69.7 / 70.7** | `5.75e-8` |
| `256x256x256` | `MPSG.L1/L0.ev` | 9.949 | 1.809 | **5.50x** | 9.964 | 1.796 | **5.55x** | **74.2 / 74.7** | `5.76e-8` |
| `512x256x256` | `MPSG.L0/L1.ev` | 20.484 | 3.476 | **5.89x** | 20.409 | 3.509 | **5.82x** | **77.2 / 76.5** | `5.76e-8` |

### 5. `gpu.wavelet.denoise2d.f32` (Single-CB 4-Level CDF-9/7 + Radix-MAD + VisuShrink, GPU)

| Shape (`H x W`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Speedup | Cold Base (ms) | Cold Ours (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024x1024` | `MPSG.L0/exL0.ev` | 1.749 | 0.710 | **2.46x** | 1.929 | 0.957 | **2.02x** | **11.8 / 8.8** | `5.47e-7` |
| `2048x2048` | `MPSG.exL1.ev` | 6.515 | 1.380 | **4.72x** | 6.471 | 1.369 | **4.73x** | **24.3 / 24.5** | `5.42e-7` |
| `4096x4096` | `MPSG.L1.ev` | 31.888 | 4.357 | **7.32x** | 31.812 | 4.368 | **7.28x** | **30.8 / 30.7** | `5.42e-7` |
| `8192x4096` | `MPSG.L1.ev` | 74.948 | 8.540 | **8.78x** | 74.728 | 8.545 | **8.75x** | **31.4 / 31.4** | `5.41e-7` |

### 6. `gpu.wavelet.cs_mri.f32` (Single-CB FISTA CS-MRI: 2D FFT + 3-Level CDF-9/7 L1 Proximal, GPU)

| Shape (`[B x] H x W x iters`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Speedup | Cold Base (ms) | Cold Ours (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256x256x40` | `MPSG.exL0.ev` | 28.869 | 3.870 | **7.46x** | 29.058 | 3.872 | **7.50x** | **16.3 / 16.3** | `8.94e-7` |
| `512x512x40` | `MPSG.exL0/exL1.ev` | 40.036 | 7.842 | **5.11x** | 40.261 | 7.790 | **5.17x** | **32.1 / 32.3** | `6.13e-7` |
| `1024x1024x30` | `MPSG.exL1/exL0.ev` | 45.048 | 20.017 | **2.25x** | 45.215 | 20.068 | **2.25x** | **37.7 / 37.6** | `5.58e-7` |
| `16x256x256x30` | `MPSG.L0/exL0.ev` | 45.455 | 17.939 | **2.53x** | 45.607 | 17.885 | **2.55x** | **42.1 / 42.2** | `8.78e-7` |

## 20-Shape `seed=127` Random Survey

Twenty deterministic non-canonical and odd shapes generated from `random.Random(127)` across all 6 cases (`20/20` `check=pass`, `20/20` faster than Apple's fastest baseline):

| # | Case | Shape | Fastest Base | Base (ms) | Ours (ms) | Speedup | Ours GB/s | `rel_l2` | Check |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `wavelet.hetero.dwt1d_cdf97.f32` | `1865x5811` | `10c.vDSP` | 0.896 | 0.679 | **1.32x** | 127.8 | `1.61e-7` | pass |
| 2 | `wavelet.hetero.dwt1d_cdf97.f32` | `6255x5320` | `10c.vDSP` | 2.431 | 1.939 | **1.25x** | 137.3 | `1.61e-7` | pass |
| 3 | `wavelet.hetero.dwt1d_cdf97.f32` | `8237x1503` | `10c.vDSP` | 1.027 | 0.642 | **1.60x** | 154.2 | `1.61e-7` | pass |
| 4 | `wavelet.hetero.dwt1d_cdf97.f32` | `1693x944` | `10c.vDSP` | 0.157 | 0.132 | **1.19x** | 96.8 | `1.61e-7` | pass |
| 5 | `gpu.wavelet.dwt2d_cdf97.f32` | `1798x1531` | `10c.vDSP` | 1.196 | 0.479 | **2.50x** | 46.0 | `1.93e-7` | pass |
| 6 | `gpu.wavelet.dwt2d_cdf97.f32` | `2371x1628` | `10c.vDSP` | 1.834 | 0.601 | **3.05x** | 51.4 | `1.92e-7` | pass |
| 7 | `gpu.wavelet.dwt2d_cdf97.f32` | `1925x3463` | `10c.vDSP` | 2.403 | 0.652 | **3.68x** | 81.8 | `1.92e-7` | pass |
| 8 | `gpu.wavelet.dwt2d_cdf97.f32` | `3435x1970` | `10c.vDSP` | 2.166 | 0.651 | **3.33x** | 83.1 | `1.92e-7` | pass |
| 9 | `wavelet.hetero.dwt2d_batch.f32` | `20x576x833` | `10c.vDSP` | 2.395 | 1.622 | **1.48x** | 47.3 | `1.93e-7` | pass |
| 10 | `wavelet.hetero.dwt2d_batch.f32` | `17x1059x1235` | `10c.vDSP` | 6.432 | 2.088 | **3.08x** | 85.2 | `1.93e-7` | pass |
| 11 | `wavelet.hetero.dwt2d_batch.f32` | `34x640x900` | `10c.vDSP` | 5.610 | 1.684 | **3.33x** | 93.0 | `1.93e-7` | pass |
| 12 | `wavelet.hetero.dwt3d_cdf53.f32` | `123x119x190` | `10c.vDSP` | 1.121 | 1.015 | **1.10x** | 21.9 | `5.76e-8` | pass |
| 13 | `wavelet.hetero.dwt3d_cdf53.f32` | `185x101x217` | `10c.vDSP` | 1.722 | 1.427 | **1.21x** | 22.7 | `5.77e-8` | pass |
| 14 | `wavelet.hetero.dwt3d_cdf53.f32` | `141x191x192` | `10c.vDSP` | 1.869 | 1.363 | **1.37x** | 30.4 | `5.76e-8` | pass |
| 15 | `gpu.wavelet.denoise2d.f32` | `1926x1240` | `MPSG.exL1.ev` | 3.418 | 0.967 | **3.53x** | 19.8 | `5.47e-7` | pass |
| 16 | `gpu.wavelet.denoise2d.f32` | `2839x1266` | `MPSG.exL0.ev` | 5.905 | 1.365 | **4.32x** | 21.1 | `5.43e-7` | pass |
| 17 | `gpu.wavelet.denoise2d.f32` | `1814x1164` | `MPSG.exL0.ev` | 3.031 | 1.022 | **2.97x** | 16.5 | `5.47e-7` | pass |
| 18 | `gpu.wavelet.cs_mri.f32` | `4x256x512x16` | `MPSG.exL0.ev` | 19.329 | 5.148 | **3.75x** | 39.1 | `8.08e-7` | pass |
| 19 | `gpu.wavelet.cs_mri.f32` | `4x512x512x21` | `MPSG.exL0.ev` | 31.488 | 13.565 | **2.32x** | 39.0 | `6.18e-7` | pass |
| 20 | `gpu.wavelet.cs_mri.f32` | `8x256x512x28` | `MPSG.exL0.ev` | 42.434 | 17.210 | **2.47x** | 40.9 | `7.39e-7` | pass |

## 30-Second Sustained Thermal Holds

Continuous back-to-back execution for 30.00 seconds across GPU 2D DWT, whole-machine 1D HETERO DWT, and single-CB FISTA CS-MRI (zero errors across 45,547 total dispatches):

| Workload | Duration | Calls | Errors | Avg GB/s | p50 (ms) | p95 (ms) | 5s Windows (`w0..w5` GB/s) | Drift (`w5` vs `w0`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `gpu.dwt2d_cdf97 4096x4096` | 30.00 s | 20,822 | 0 | **93.2** | 1.439 | 1.452 | `93.0, 93.2, 93.2, 93.2, 93.1, 93.1` | `+0.09%` |
| `hetero.dwt1d_cdf97 8192x4096` | 30.00 s | 20,889 | 0 | **186.9** | 1.428 | 1.505 | `189.5, 188.9, 187.6, 186.1, 184.4, 185.0` | `-2.36%` |
| `gpu.cs_mri 512x512x40` | 30.00 s | 3,836 | 0 | **32.2** | 7.826 | 7.843 | `32.2, 32.2, 32.2, 32.1, 32.2, 32.2` | `+0.16%` |
