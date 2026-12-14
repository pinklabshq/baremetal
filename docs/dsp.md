# Audio and Digital Signal Processing (`dsp`)

Whole-machine audio and digital signal processing engine for Apple Silicon
(`Mac16,7`, M4 Pro: 10 performance + 4 efficiency CPU cores, 20-core G16 Metal
GPU, 24 GiB unified memory, macOS 27.2 `26B123`). All code in
`libbaremetal.dylib` is self-contained with zero links to Accelerate, vDSP,
vForce, MPS, MPSGraph, BNNS, BLAS, or LAPACK.

## Architecture and Public API

The strict C11 header [`include/baremetal/dsp.h`](../include/baremetal/dsp.h)
exposes four subsystems across three execution tiers: 10-core ARM64 NEON +
Dual-SME2 CPU (`src/cpu_dsp.c`), Metal GPU compiled at runtime under
`MTLMathModeSafe` (`src/gpu_dsp.m`), and zero-copy unified-memory whole-machine
execution (`BM_DSP_HETERO`):

1. **Multi-Channel 1D FIR & Overlap-Save Long Convolution (`bm_cpu_dsp_fir`, `bm_gpu_dsp_fir`, `bm_gpu_dsp_fir_encode`):**
   - Supports `BM_DSP_CONV_CAUSAL`, `BM_DSP_CONV_VALID`, and `BM_DSP_CONV_SAME`,
     shared or per-batch filters (`BM_DSP_FIR_PER_BATCH_FILTER`), and `BM_DSP_F32`
     / `BM_DSP_F16` inputs with strict `float32` accumulation.
   - **CPU:** 10-core NEON 4-sample × 4-tap unrolled direct convolution for
     `K <= 64`, switching to exact overlap-save FFT convolution via
     `baremetal/fft.h` for `K > 64`.
   - **GPU:** Three-tier dispatch — threadgroup-halo direct kernel (`K <= 48`),
     zero-materialization single-kernel fused overlap-save (`48 < K <= 4096`,
     using simdgroup-only `ols_fused_512` for `K <= 128` and Stockham
     `ols_fused_{2048,4096,8192}` up to `K = 4096`), and ultra-long overlap-save
     composing per-slot `bm_gpu_fft` (`4096 < K <= 65536`).
   - **Whole-Machine (`BM_DSP_HETERO`):** Splits across batch channels when
     `B >= 2` or performs a 128-byte-aligned output time split on `B == 1` with
     read-only `K - 1` halo on `x`.

2. **Parallel Affine Prefix-Scan Cascaded Biquad IIR (`bm_cpu_dsp_biquad`, `bm_gpu_dsp_biquad`, `bm_gpu_dsp_biquad_encode`):**
   - Direct-Form II Transposed cascades (`S = 1..16`, `b0, b1, b2, a1, a2` in
     `float32`) with optional persistent `state_in`/`state_out` (including
     in-place `state_out == state_in` for streaming equivalence
     `biquad(L1) -> biquad(L2) == biquad(L1 + L2)`).
   - Expressing up to 4 cascaded sections as a coupled 8-state lower-triangular
     linear recurrence `s_t = M * s_{t-1} + u_t` unlocks full parallel execution
     over time blocks:
     - **CPU:** 8-block (`2 x float32x4_t`, 4×4 transpose) fused NEON Pass 1,
       exact `double` prefix scan across block summaries (automatically reducing
       group width when conditioning exceeds `1000`), and 8-block NEON
       Zero-Input Response (ZIR) Pass 3 with relative early exit.
     - **GPU:** Spill-free 8-thread parallel table builder (`bq4_build_tables`,
       `MTLStorageModePrivate`-safe), 4-simdgroup (`128T`, `8 KiB` smem via
       4×16 sub-chunk transpose) Pass 1 (`bq4_pass1_64`), 3-level parallel
       affine scan (`bq4_scan_l1` with `shP[64]`, spill-free 8-thread
       `simd_shuffle` `bq4_scan_l2_par`, and `bq4_scan_l3` writing exact
       `state_out`), and coalesced `float4` zero-recurrence Pass 3
       (`bq4_pass3_zir64`).

3. **Fused Zero-Materialization STFT, ISTFT (OLA), & Whisper Log-Mel (`bm_{cpu,gpu}_dsp_{stft,istft,logmel}` + `_encode`):**
   - Supports power-of-two `n_fft` in `[64, 4096]`, periodic `{RECT, HANN, HAMMING}`
     windows (`win_len <= n_fft` centered), and `{NONE, ZERO, REFLECT}` center
     padding.
   - **GPU STFT:** Directly gathers windowed samples from raw audio `x` into
     swizzled threadgroup RAM and runs in-threadgroup Stockham R2C FFT (with a
     specialized 8-frame/TG `stft_512` using `simdgroup_barrier` only), never
     materializing an intermediate `[B*F, n_fft]` framed matrix in DRAM.
   - **GPU Log-Mel:** Writes padded power spectra `|X|^2` directly from the STFT
     kernel into a single scratch buffer (macro-chunked only above `128 MiB`),
     followed by named-scalar `simdgroup_matrix<float,8,8>` Mel GEMM fused with
     a DAZ-proof `<= 1 ULP` `ln` / `log10` epilogue (`mel_gemm_log_32x64` for
     high occupancy at small frame counts, 2-stage double-buffered `float4`
     `mel_gemm_log_64x64` for large batches).
   - **Whole-Machine (`BM_DSP_HETERO`):** Splits frames `[0, gpu_f)` on GPU and
     `[gpu_f, total_f)` on CPU (capped at 8 P-cores to avoid Metal driver
     starvation, using cached immutable `bm_cpu_fft` plans, a 4-slot scratch
     pool, and `bm_sme_sgemm`), with adaptive calibration on `GPUStartTime` /
     `GPUEndTime`.
   - **ISTFT:** Fused C2R + synthesis window followed by atomic-free gather
     overlap-add with `sum(w^2)` normalization achieving exact COLA
     invertibility (`||istft(stft(x)) - x||_inf < 1e-5`).

4. **Multi-Channel 1D Cross-Correlation & Auto-Correlation (`bm_{cpu,gpu}_dsp_xcorr` + `_encode`):**
   - Computes `r[b, lag] = sum_{t=0}^{L-1-lag} x[b, t+lag] * y[b, t]` (with
     `y == NULL` or `y == x` for auto-correlation) using 2-stage deterministic
     direct reduction (`max_lag <= 128`, zero atomics) or exact single-/blocked-
     FFT correlation via `baremetal/fft.h` (`max_lag > 128`).

### Thread-Safety & Composable Encoding

All six `bm_gpu_dsp_*_encode` functions append onto a caller-owned
`MTLCommandBuffer` without committing or waiting, accept `MTLStorageModePrivate`
and `MTLStorageModeShared` buffers at any 4-byte-aligned offset, and borrow
scratch buffers and per-slot `bm_gpu_fft` plans from an `MTLSharedEvent`-fenced
pool (`BmDspScratchPool`) with zero Objective-C completion callbacks and zero
TSan data races. Synchronous `bm_gpu_dsp_*` calls strictly reject
`MTLStorageModePrivate` on every active buffer slot under `BM_DSP_CPU` and
`BM_DSP_HETERO` (`BM_ERR_ARG`) and fall back to GPU under `BM_DSP_AUTO`.

## Step 0 Kernel Shootouts (M4 Pro)

### 1. Direct vs Zero-Materialization Fused Overlap-Save FIR Crossover

Measured median latency (ms) on causal FP32 FIR before implementation:

| Shape (`BxLxK`) | CPU Direct | GPU TG-Halo | GPU Fused OLS | `vDSP_conv` (1T) | `vDSP_conv` (GCD) | `MPSGraph` `.ev` |
|---|---:|---:|---:|---:|---:|---:|
| `1x1048576x16` | **0.087** | 0.236 | 0.323 | 0.287 | 0.075 | — |
| `1x1048576x32` | **0.164** | 0.319 | 0.317 | 0.557 | 0.103 | — |
| `1x1048576x64` | 0.320 | 0.471 | **0.311** | 1.134 | 0.165 | 1.132 |
| `1x1048576x128` | 0.662 | 0.336 | **0.157** | 2.386 | 0.355 | — |
| `1x1048576x256` | — | — | **0.173** | — | 0.629 | — |
| `1x1048576x512` | — | — | **0.214** | — | 1.298 | — |
| `1x1048576x1024` | — | — | **0.369** | 22.385 | 2.652 | 4.174 |
| `8x262144x64` | — | 0.240 | **0.190** | 2.305 | 0.364 | 0.605 |
| `8x262144x1024` | — | — | **0.631** | 45.540 | 6.667 | 8.657 |

Takeaway: GPU TG-halo direct is used for `K <= 48`, switching at `K = 49` to
single-kernel fused overlap-save (`ols_fused_512` for `K <= 128`,
`ols_fused_{2048,4096,8192}` up to `K = 4096`).

### 2. Parallel Affine Prefix-Scan Biquad (`Q = 10, r = 0.995` Resonant Poles)

Initial shootout vs final upgraded kernels (8-wide NEON Pass 1 + Pass 3 ZIR on
CPU; 4-simdgroup 128T Pass 1 + spill-free 8-thread `simd_shuffle` L2 scan on
GPU):

| Shape (`BxLxS`) | Step 0 CPU | Final CPU | Step 0 GPU | Final GPU | `vDSP_biquad` (1T) | `vDSP_bq.gcd` |
|---|---:|---:|---:|---:|---:|---:|
| `1x1048576x4` | 0.614 ms | **0.486 ms** | 1.251 ms | **0.591 ms** | 2.877 ms | 2.877 ms |
| `2x1048576x8` | 1.665 ms | **0.693 ms** | 3.960 ms | **1.165 ms** | 11.640 ms | 5.905 ms |
| `8x262144x4` | 0.842 ms | **0.342 ms** | 1.132 ms | — | 6.109 ms | 0.823 ms |
| `8x262144x8` | — | — | — | **1.127 ms** | 11.620 ms | 1.621 ms |
| `16x262144x8` | 2.518 ms | **0.891 ms** | 2.312 ms | — | 24.410 ms | 3.203 ms |
| `32x262144x4` | 2.107 ms | — | 1.618 ms | **1.133 ms** | 23.520 ms | 2.425 ms |

### 3. Whisper Log-Mel (`n_fft = 512, hop = 160`) 2-Pass vs 1-Pass Shootout

On `32x480000x512x128`, 1-pass fused STFT+Mel took `5.605 ms` due to repeated
`Mel` weight streaming per frame, whereas 2-pass (`stft_512` power ->
`simdgroup_matrix` `mel_gemm_log_64x64`) ran in `2.225 ms` (2.52× faster),
outperforming even pre-framed `MPSGraph` (`3.717 ms`) and GCD `vDSP+sgemm`
(`14.507 ms`).

## Head-to-Head `bm vs` Results (M4 Pro, Hot Mode)

Every case checks 100% of output elements against an independent `float64`
reference (`bound=acc_f32`) on both sides and fails under `--corrupt ours` and
`--corrupt base` (`rc = 1`). All Apple baselines use pre-allocated setups and
pre-padded / pre-transposed buffers outside timing (zero layout tax).

| Case | Shape | Winning Apple Base | Base (ms) | Ours (ms) | Ratio | Ours GB/s | Ours Rel Err |
|---|---|---|---:|---:|---:|---:|---:|
| `cpu.dsp.biquad.f32` | `1x1048576x4` | `vDSP_biquad` | 3.202 | 0.546 | **5.87×** | 15.4 | `4.94e-6` |
| `cpu.dsp.biquad.f32` | `2x1048576x8` | `vDSP_bq.gcd` | 6.352 | 1.030 | **6.17×** | 16.3 | `1.45e-5` |
| `cpu.dsp.biquad.f32` | `8x262144x4` | `vDSP_bq.gcd` | 1.110 | 0.500 | **2.22×** | 33.5 | `4.90e-6` |
| `cpu.dsp.biquad.f32` | `16x262144x8` | `vDSP_bq.gcd` | 3.203 | 0.886 | **3.62×** | 37.9 | `1.58e-5` |
| `gpu.dsp.biquad.f32` | `1x1048576x4` | `vDSP_biquad` | 2.877 | 0.591 | **4.87×** | 14.2 | `7.21e-6` |
| `gpu.dsp.biquad.f32` | `2x1048576x8` | `vDSP_bq.gcd` | 5.905 | 1.165 | **5.07×** | 14.4 | `6.20e-5` |
| `gpu.dsp.biquad.f32` | `8x262144x8` | `vDSP_bq.gcd` | 1.621 | 1.127 | **1.44×** | 14.9 | `6.20e-5` |
| `gpu.dsp.biquad.f32` | `32x262144x4` | `vDSP_bq.gcd` | 2.425 | 1.133 | **2.14×** | 59.2 | `7.10e-6` |
| `gpu.dsp.fir.f32` | `1x1048576x64` | `vDSP_conv.gcd` | 0.355 | 0.286 | **1.24×** | 29.3 | `2.10e-7` |
| `gpu.dsp.fir.f32` | `8x262144x64` | `vDSP_conv.gcd` | 0.495 | 0.365 | **1.36×** | 46.0 | `2.08e-7` |
| `gpu.dsp.fir.f32` | `1x1048576x1024` | `vDSP_ols.gcd` | 0.691 | 0.586 | **1.18×** | 14.3 | `2.61e-7` |
| `gpu.dsp.fir.f32` | `8x262144x1024` | `vDSP_ols.gcd` | 0.882 | 0.364 | **2.43×** | 46.1 | `2.52e-7` |
| `gpu.dsp.stft.f32` | `1x480000x512x160` | `vDSP_stft` | 0.368 | 0.282 | **1.30×** | 28.7 | `1.58e-7` |
| `gpu.dsp.stft.f32` | `16x480000x512x160` | `vDSP_stft` | 3.822 | 0.783 | **4.88×** | 165.4 | `1.66e-7` |
| `gpu.dsp.stft.f32` | `8x480000x2048x512` | `mpsg.exL0.ev` | 2.823 | 0.556 | **5.07×** | 138.2 | `1.87e-7` |
| `gpu.dsp.stft.f32` | `32x480000x512x160` | `vDSP_stft` | 10.063 | 1.541 | **6.53×** | 168.0 | `1.83e-7` |
| `gpu.dsp.logmel.f32` | `1x480000x512x128` | `mpsg.exL1.ev` | 0.637 | 0.313 | **2.04×** | 11.5 | `1.93e-7` |
| `gpu.dsp.logmel.f32` | `16x480000x512x128` | `mpsg.exL0.ev` | 4.884 | 1.289 | **3.79×** | 43.0 | `2.01e-7` |
| `gpu.dsp.logmel.f32` | `32x480000x512x128` | `mpsg.L0` | 10.069 | 2.528 | **3.98×** | 43.8 | `2.02e-7` |
| `gpu.dsp.logmel.f32` | `64x480000x512x80` | `mpsg.L0` | 19.360 | 4.858 | **3.99×** | 38.0 | `2.02e-7` |
| `dsp.hetero.logmel.f32` | `16x480000x512x128` | `mpsg.exL0.ev` | 4.821 | 1.135 | **4.25×** | 48.9 | `2.01e-7` |
| `dsp.hetero.logmel.f32` | `32x480000x512x128` | `mpsg.exL1.ev` | 9.510 | 2.037 | **4.67×** | 54.4 | `2.02e-7` |
| `dsp.hetero.logmel.f32` | `64x480000x512x128` | `mpsg.L0.ev` | 18.813 | 4.007 | **4.70×** | 55.2 | `2.02e-7` |
| `dsp.hetero.logmel.f32` | `16x1440000x1024x128` | `mpsg.L0.ev` | 28.598 | 5.656 | **5.06×** | 29.4 | `2.35e-7` |

On quiet hardware (`load ~ 2–4`), `gpu.dsp.stft.f32` sustains `181.9–193.5 GB/s`
(79.4–84.5% of M4 Pro's `229 GB/s` DRAM ceiling) on `16x480000x512x160` and
`32x480000x512x160`. Whole-machine `dsp.hetero.logmel.f32` outperforms our pure
GPU Log-Mel by 14–21% on `16x..64x` Whisper batches and beats Apple's fastest
single-device `MPSGraph` baseline by **4.25×–5.06×**.

## 20-Shape Random Survey (`seed=97`)

Twenty deterministically generated odd/non-power-of-two shapes spanning FIR,
resonant `Q = 10, r = 0.995` Biquad IIR, GPU/Hetero Log-Mel, and direct/FFT
Cross-Correlation against GCD-parallel Apple `vDSP` / `cblas_sgemm`:

| # | Op | Shape | Apple Base | Base (ms) | Ours (ms) | Ratio | Rel Err | Check |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `gpu.fir` | `2x135517x129` | `vDSP_conv.gcd` | 0.933 | 0.252 | **3.70×** | `2.76e-7` | PASS |
| 2 | `gpu.fir` | `7x175093x118` | `vDSP_conv.gcd` | 1.145 | 0.316 | **3.62×** | `2.63e-7` | PASS |
| 3 | `gpu.fir` | `5x221205x1979` | `vDSP_conv.gcd` | 16.032 | 0.601 | **26.68×** | `7.30e-7` | PASS |
| 4 | `gpu.fir` | `15x203815x893` | `vDSP_conv.gcd` | 11.525 | 1.155 | **9.98×** | `5.04e-7` | PASS |
| 5 | `gpu.fir` | `15x135595x414` | `vDSP_conv.gcd` | 4.727 | 0.789 | **5.99×** | `4.08e-7` | PASS |
| 6 | `cpu.biquad` | `1x311503x4` | `vDSP_bq.gcd` | 0.948 | 0.405 | **2.34×** | `2.22e-5` | PASS |
| 7 | `cpu.biquad` | `1x406021x4` | `vDSP_bq.gcd` | 1.236 | 0.340 | **3.64×** | `2.30e-5` | PASS |
| 8 | `cpu.biquad` | `9x233409x2` | `vDSP_bq.gcd` | 0.678 | 0.437 | **1.55×** | `2.32e-5` | PASS |
| 9 | `cpu.biquad` | `20x254603x10` | `vDSP_bq.gcd` | 8.659 | 3.741 | **2.31×** | `4.37e-5` | PASS |
| 10 | `cpu.biquad` | `4x189657x10` | `vDSP_bq.gcd` | 2.246 | 1.289 | **1.74×** | `4.45e-5` | PASS |
| 11 | `gpu.logmel` | `12x440335x512x130` | `vDSP+sgemm` | 8.106 | 1.563 | **5.18×** | `1.84e-7` | PASS |
| 12 | `gpu.logmel` | `14x221397x2048x83` | `vDSP+sgemm` | 4.698 | 0.806 | **5.83×** | `9.23e-8` | PASS |
| 13 | `gpu.logmel` | `12x456403x1024x114` | `vDSP+sgemm` | 9.114 | 1.634 | **5.58×** | `2.11e-7` | PASS |
| 14 | `het.logmel` | `10x363841x512x97` | `vDSP+sgemm` | 4.530 | 1.500 | **3.02×** | `1.23e-7` | PASS |
| 15 | `het.logmel` | `16x328461x512x120` | `vDSP+sgemm` | 5.825 | 2.293 | **2.54×** | `1.85e-7` | PASS |
| 16 | `gpu.xcorr` | `11x45395x78` | `vDSP_conv.gcd` | 0.423 | 0.654 | 0.65× | `2.07e-6` | PASS |
| 17 | `gpu.xcorr` | `5x67223x118` | `vDSP_conv.gcd` | 0.435 | 0.496 | 0.88× | `3.15e-6` | PASS |
| 18 | `gpu.xcorr` | `16x111175x1117` | `vDSP_conv.gcd` | 6.878 | 1.491 | **4.61×** | `5.60e-6` | PASS |
| 19 | `gpu.xcorr` | `10x33649x1441` | `vDSP_conv.gcd` | 2.585 | 0.795 | **3.25×** | `2.53e-6` | PASS |
| 20 | `gpu.xcorr` | `11x35023x674` | `vDSP_conv.gcd` | 1.858 | 0.785 | **2.37×** | `2.29e-6` | PASS |

Summary: **20/20 PASS**, **18/20 faster**, **3.34× geometric mean speedup**
(small direct-lag `gpu.xcorr` shapes #16–#17 sit below the Metal launch-cost
crossover where `BM_DSP_AUTO` selects CPU NEON).

## 30-Second Sustained Thermal Holds

| Workload | Shape | Total Calls | First 5s Median | Last 5s Median | Drift | Sustained BW |
|---|---|---:|---:|---:|---:|---:|
| `dsp.hetero.logmel.f32` | `32x480000x512x128` | 10,134 | 3.016 ms | 2.842 ms | `-5.79%` | 39.0 GB/s |
| `gpu.dsp.fir.f32` | `8x262144x1024` | 64,116 | 0.546 ms | 0.413 ms | `-24.35%` | 40.7 GB/s |

Both 30-second holds sustained steady throughput with zero thermal throttling
(negative drift reflects GPU clock ramp and adaptive whole-machine split
convergence).
